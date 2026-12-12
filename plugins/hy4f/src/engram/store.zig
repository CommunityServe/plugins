//! The Engram row store: the token map and hash, the SSD tables, the engine-owned LRU of rows (`default_mb` MiB) and a
//! fixed pool of `pool_threads` pread threads. A forward's rows are read ahead: `prefetch` hashes the chunk's tokens
//! for one Engram layer at a time (the ids are known before the forward reaches layer 1), coalesces the duplicate rows
//! of that layer, copies the rows the LRU holds and queues the misses on the pool, then the next layer (so the first
//! Engram layer's reads start before the other layers are hashed; where the LRU could evict a row of the forward,
//! every layer is looked up before any read instead), and returns; the GPU work goes on while they are read.
//! `wait(layer)` blocks only until that layer's rows are in.
//! Every row a read brings in goes into the LRU, which evicts its least recently used rows past its size.
//! A `Batch` keeps its own copy of its distinct rows (its working set, 98 B a distinct row a layer and its hash head),
//! so what the forward reads never depends on the LRU's size.
//! The read-ahead (`readAhead`, the caller's `Config.engram_ahead`): a later forward's rows the LRU lacks are read into
//! the LRU on the same pool, after the jobs already queued, while the current forward runs; that forward's `prefetch`
//! waits for them first and then finds them in the LRU. The same table rows, the same bytes: no value read changes.
//! `Options.adopt` (with the read-ahead): the read-ahead is built on the store's helper thread, not the caller's: it
//! hashes and coalesces the later forward's rows, copies those the LRU holds into its own batch (the LRU's lock held
//! for a slice of rows at a time) and queues the rest; that forward's `prefetch` adopts the batch when its one segment
//! is the read-ahead's (the same ids, the same last history ids) instead of hashing, sorting and copying again, and a
//! touch pass on the helper thread then makes its rows the LRU's most recent, as the copy `prefetch` skips would have.
//! Any other forward rebuilds its rows after the read-ahead's reads are in, as under the read-ahead alone. The same
//! rows from the same table offsets go into the LRU; the batch holds the bytes the table and the LRU hold.
//! `Options.readers` (the server's: `pool_threads`) is the pool's threads, the forward's own reads in flight;
//! `Options.ahead_readers` (the server's: `pool_threads`, at most the readers) the read-ahead's reads in flight at once:
//! its jobs wait in their own queue behind the forward's own. Which thread reads a row moves no value.
//! `Options.warm_us` (the server's: `warm_idle_us`, unless `HY4F_ENGRAM_WARM=0`; the store's own default 0, off): the keep-warm read. The
//! SSD idles between a decode's rounds; a forward's first reads after about 50 ms of idle wait about 3 ms for it to
//! wake (CONTROL-T1's ABBA: rows that follow one idle round are slow in 80 % of forwards, at a 44 ms round 1 %, at a
//! 56 ms round 62 %). While a forward ran in the last `warm_active_ms`, the warm thread reads one table row into its
//! own buffer whenever no read has ended for `warm_us`. What it reads reaches no batch and no LRU: no value moves.
//! copied_from: src/plugins/deepseek_v41/decode/engram_decode.zig@c60de411 (`Lock` 70-79, `take`
//! 249-262 and `putMisses` 264-275 as `prefetch`'s hit copy and the workers' put; `Job` 279-296 as the queue's item)
//! and src/plugins/deepseek_v41/engram.zig@c60de411 (`readDistinct` 535-571 as the coalescing; `Prefetch` 819: a
//! forward's reads issued ahead in the order the layers ask for them). Edits: one pool of pthreads on a condition
//! variable instead of GCD, the counters and the log line, Hy4's mask id (the pad), no early (bonus-token) reads, an LSD
//! radix sort for the coalescing, the read-ahead's queue and helper thread, each distinct row's hash head.

const std = @import("std");
const kit = @import("mlx_serve");
const hash_mod = @import("hash.zig");
const table_mod = @import("table.zig");
const trellis = @import("trellis.zig");
const Lru = @import("lru.zig").Lru;

pub const Hash = hash_mod.Hash;
pub const TokenMap = hash_mod.TokenMap;
pub const Tables = table_mod.Tables;
const MAX_LAYERS = hash_mod.MAX_LAYERS;
/// The history ids a segment's rows read: the n-grams' lookbacks.
const MAX_HIST = hash_mod.MAX_NGRAM - 1;

/// The LRU's size in MiB.
pub const default_mb: u32 = 256;
/// The pread threads, and the read-ahead's reads in flight.
pub const pool_threads = 64;
/// The most rows one queued job reads.
const job_rows_max = 256;
/// The rows one hold of the lock covers in the helper thread's LRU passes.
const lock_slice = 4096;
pub const Error = error{ EngramLruSetting, EngramRead };
/// A table row's bytes (trellis.zig).
pub const row_bytes = trellis.row_bytes;
/// `Options.warm_us` as served (unless `HY4F_ENGRAM_WARM=0`): well under the about 50 ms of idle after which the SSD's next read
/// waits about 3 ms (module doc).
pub const warm_idle_us: u32 = 20_000;

/// The pool and the read-ahead's form.
pub const Options = struct {
    /// Pread threads: the forward's own reads in flight.
    readers: u32 = pool_threads,
    /// The read-ahead's reads in flight at once (at most `readers`).
    ahead_readers: u32 = pool_threads,
    /// The next chunk's read-ahead built on the helper thread and adopted by that chunk (the caller's option, with the
    /// read-ahead).
    adopt: bool = false,
    /// The keep-warm read (module doc): one row read once no read has ended for this long, while a forward ran in the
    /// last `warm_active_ms`; 0: off (no warm thread).
    warm_us: u32 = 0,
    warm_active_ms: u32 = 1000,
};

/// Counters. Row counts are per (layer, row).
pub const Stats = struct {
    forwards: u64 = 0,
    tokens: u64 = 0,
    /// Distinct rows looked up in the LRU.
    lookups: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    /// Token rows served by a duplicate in the same forward (coalesced before the lookup).
    coalesced: u64 = 0,
    /// Rows read from SSD into the store.
    swap_ins: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    /// pread time summed over the pool's threads.
    read_ns: u64 = 0,
    /// Time `wait` blocked the forward (rows not in yet).
    wait_ns: u64 = 0,
    /// `readAhead`: rows it read into the LRU, and the time a `prefetch` waited for one still reading (under
    /// `Options.adopt`, for its build).
    ahead_rows: u64 = 0,
    ahead_wait_ns: u64 = 0,
    /// `Options.adopt`: forwards that adopted a read-ahead's batch.
    adopted: u64 = 0,

    fn add(a: *Stats, b: Stats) void {
        inline for (@typeInfo(Stats).@"struct".field_names) |n| @field(a, n) += @field(b, n);
    }
};

/// One sequence's part of a forward: its new token ids and the ids before them (only the last 2 are read; fewer means
/// the sequence starts within them).
pub const Segment = struct {
    ids: []const u32,
    history: []const u32,
};

/// The mask: positions holding the pad token (`engram_pad_id`, the raw id) get no Engram update (exllamav3 dev
/// `PLELayer.forward`'s `off_token_id`; its image gate covers only multimodal alias ids, which a text forward never holds).
pub const MaskIds = struct {
    pad: u32,

    pub fn keeps(m: MaskIds, t: u32) bool {
        return t != m.pad;
    }
};

/// One Engram layer's rows of a forward.
pub const LayerRows = struct {
    /// Distinct global rows, ascending.
    uniq: []u32 = &.{},
    /// `[tokens][cols]`: each token row's index in `uniq`.
    slot: []u32 = &.{},
    /// `[uniq.len][98]` the rows as the table holds them (trellis.zig) and `[uniq.len]` each row's hash head.
    rows: []u8 = &.{},
    heads: []u8 = &.{},
    /// Indices in `uniq` read from SSD: the first `n_miss` (allocated `uniq.len`).
    miss: []u32 = &.{},
    n_miss: u32 = 0,
    /// Jobs not done yet (under the store's lock).
    pending: u32 = 0,
    failed: bool = false,
};

/// A forward's rows, read ahead. Made by `prefetch`, freed by `finish`.
pub const Batch = struct {
    store: *Store,
    tokens: u32,
    /// `[tokens]` 1 where the position takes the Engram update, 0 where masked.
    keep: []f32,
    layers: [MAX_LAYERS]LayerRows = @splat(.{}),
    stats: Stats = .{},
    t_start: i128 = 0,
    /// `readAhead`'s: the store owns it (and frees it when the last of its `left` jobs is done, or, adoptable, when
    /// the next forward drops it).
    ahead: bool = false,
    left: u32 = 0,
    /// The fault `.ahead_stale` only: per layer, the table row each row of `uniq` is read from (empty: its own).
    src: [MAX_LAYERS][]u32 = @splat(&.{}),
    /// A read-ahead's: its reads count in the totals' `ahead_rows` as they finish, adopted or not.
    from_ahead: bool = false,
    /// `Options.adopt`: the next forward may adopt it; its build on the helper thread done (`built`) or failed.
    adoptable: bool = false,
    built: bool = true,
    build_failed: bool = false,
    /// Adopted: its jobs not yet reading are the forward's own (no read-ahead bound).
    urgent: bool = false,
    /// The touch pass over its rows still to run (`finish` waits for it).
    touching: bool = false,
    /// An adoptable batch's segment (adoption compares it): its ids and the last ids of its history.
    seg_ids: []u32 = &.{},
    seg_hist: [MAX_HIST]u32 = @splat(0),
    seg_hn: u32 = 0,
    /// The fault `.ahead_stale` on an adoptable batch: the forward before's rows per layer, copied at the call.
    stale: [MAX_LAYERS][]u32 = @splat(&.{}),

    /// `segs` is one segment with the batch's ids and the same last `max_hist` ids of history.
    fn matches(b: *const Batch, segs: []const Segment, max_hist: usize) bool {
        if (segs.len != 1) return false;
        const sg = segs[0];
        if (!std.mem.eql(u32, sg.ids, b.seg_ids)) return false;
        const hn = @min(sg.history.len, max_hist);
        return hn == b.seg_hn and std.mem.eql(u32, sg.history[sg.history.len - hn ..], b.seg_hist[0..hn]);
    }
};

/// The planted defects the tests must catch (never set outside them): `.ahead_stale` makes `readAhead` read, under
/// each later row's key, a row of the forward before it (`stale`), as if one chunk's rows were served to the next;
/// `.adopt_unchecked` makes `prefetch` adopt a read-ahead without comparing its segment; `.radix_short` makes the radix
/// sort skip its last needed pass; `.warm_clobber` makes each keep-warm read write its row into every LRU slot, as a
/// warm read that reached the LRU would.
pub const Fault = enum { none, ahead_stale, adopt_unchecked, radix_short, warm_clobber };
pub var fault: Fault = .none;

const Job = struct {
    batch: *Batch,
    layer: u32,
    first: u32,
    last: u32,
    /// Taken from the read-ahead's queue (counted in its readers in flight).
    capped: bool = false,
};

/// The helper thread's work (`Options.adopt`): a read-ahead's build, an adopted batch's touch pass.
const Task = struct {
    batch: *Batch,
    kind: enum { build, touch },
};

const Lock = struct {
    m: std.c.pthread_mutex_t = .{},
    fn lock(l: *Lock) void {
        _ = std.c.pthread_mutex_lock(&l.m);
    }
    fn unlock(l: *Lock) void {
        _ = std.c.pthread_mutex_unlock(&l.m);
    }
};

fn broadcast(c: *std.c.pthread_cond_t) void {
    _ = std.c.pthread_cond_broadcast(c);
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

fn since(t0: i128) u64 {
    return @intCast(nowNs() - t0);
}

/// A layer's build scratch: its hash rows, the (row, position) keys and the radix sort's other buffer.
const Work = struct {
    rows: []u32 = &.{},
    pairs: []u64 = &.{},
    tmp: []u64 = &.{},
    comp: std.ArrayList(u32) = .empty,

    fn init(gpa: std.mem.Allocator, n: usize) !Work {
        var w: Work = .{};
        errdefer w.deinit(gpa);
        w.rows = try gpa.alloc(u32, n);
        w.pairs = try gpa.alloc(u64, n);
        w.tmp = try gpa.alloc(u64, n);
        return w;
    }

    fn deinit(w: *Work, gpa: std.mem.Allocator) void {
        gpa.free(w.rows);
        gpa.free(w.pairs);
        gpa.free(w.tmp);
        w.comp.deinit(gpa);
    }
};

/// `keys` ascending, in place (`tmp` at least as long): an LSD radix sort on 8-bit digits that skips a digit every key
/// shares. Stable, so the order `std.mem.sort` gives (the coalescing's keys are distinct: a row and its position).
pub fn sortKeys(keys: []u64, tmp: []u64) void {
    std.debug.assert(tmp.len >= keys.len);
    if (keys.len < 2) return;
    var counts: [8][256]usize = @splat(@splat(0));
    for (keys) |k| {
        inline for (0..8) |d| counts[d][@as(u8, @truncate(k >> (8 * d)))] += 1;
    }
    var need: [8]bool = undefined;
    var last: usize = 0;
    for (0..8) |d| {
        const shift: u6 = @intCast(8 * d);
        need[d] = counts[d][@as(u8, @truncate(keys[0] >> shift))] != keys.len;
        if (need[d]) last = d;
    }
    if (fault == .radix_short) need[last] = false;
    var src = keys;
    var dst = tmp[0..keys.len];
    for (0..8) |d| {
        if (!need[d]) continue;
        const shift: u6 = @intCast(8 * d);
        var off: [256]usize = undefined;
        var sum: usize = 0;
        for (&off, counts[d]) |*o, c| {
            o.* = sum;
            sum += c;
        }
        for (src) |k| {
            const bk: u8 = @truncate(k >> shift);
            dst[off[bk]] = k;
            off[bk] += 1;
        }
        const t = src;
        src = dst;
        dst = t;
    }
    if (src.ptr != keys.ptr) @memcpy(keys, src);
}

/// How a layer's rows the LRU holds are taken: copied in (the order of use moved), copied in without moving it, or
/// only counted.
const Take = enum { copy, peek, count };

pub const Store = struct {
    gpa: std.mem.Allocator,
    hash: Hash,
    tmap: TokenMap,
    mask: MaskIds,
    tables: Tables,
    lru_mb: u32,
    lru: Lru,
    lock: Lock = .{},
    /// Jobs queued (signalled to the pool) and jobs done (signalled to `wait`).
    work: std.c.pthread_cond_t = .{},
    done: std.c.pthread_cond_t = .{},
    /// The forward's own read jobs, then the read-ahead's (at most `ahead_cap` of them reading at once).
    queue: std.ArrayList(Job) = .empty,
    queue_head: usize = 0,
    aqueue: std.ArrayList(Job) = .empty,
    aqueue_head: usize = 0,
    readers: u32,
    ahead_cap: u32,
    /// Jobs reading now from each queue, and the most at once (the tests' bound).
    own_busy: u32 = 0,
    ahead_busy: u32 = 0,
    own_busy_max: u32 = 0,
    ahead_busy_max: u32 = 0,
    stop: bool = false,
    threads: []std.Thread = &.{},
    /// `Options.adopt`: the helper thread and its tasks.
    adopt: bool = false,
    helper: ?std.Thread = null,
    htask: std.c.pthread_cond_t = .{},
    tasks: std.ArrayList(Task) = .empty,
    task_head: usize = 0,
    hstop: bool = false,
    total: Stats = .{},
    /// The `readAhead` still reading or, adoptable, not yet taken (at most one), and the most bytes one held.
    ahead: ?*Batch = null,
    ahead_peak: u64 = 0,
    /// Preads issued per Engram layer since the open (the forward's and the read-ahead's).
    preads: [MAX_LAYERS]u64 = @splat(0),
    /// Log a line per `finish` (kit.log.info).
    log_lines: bool = true,
    /// `Options.warm_us` and `Options.warm_active_ms` in ns (0: off), the warm thread (null: off, or its spawn
    /// failed), its wake and its stop.
    warm_ns: u64 = 0,
    warm_active_ns: u64 = 0,
    warm: ?std.Thread = null,
    wcond: std.c.pthread_cond_t = .{},
    wstop: bool = false,
    /// Under the lock, with the warm thread: when the last read ended and the last forward began (monotonic ns), and
    /// the keep-warm reads done.
    last_io_ns: i128 = 0,
    last_fwd_ns: i128 = 0,
    warm_reads: u64 = 0,
    /// Under the lock: the times the warm thread has parked to wait for a forward (the tests see the window's end by it).
    warm_parks: u64 = 0,

    /// Takes `tmap` and `tables`. An LRU of `lru_bytes` and the pool's form `opts` (`Options{}` in the server:
    /// `pool_threads` readers).
    pub fn initWith(gpa: std.mem.Allocator, hash: Hash, tmap: TokenMap, mask: MaskIds, tables: Tables, lru_bytes: u64, opts: Options) !*Store {
        const readers = @max(opts.readers, 1);
        const s = try gpa.create(Store);
        errdefer gpa.destroy(s);
        s.* = .{
            .gpa = gpa,
            .hash = hash,
            .tmap = tmap,
            .mask = mask,
            .tables = tables,
            .lru_mb = @intCast(lru_bytes >> 20),
            .lru = try Lru.init(gpa, lru_bytes, row_bytes),
            .readers = readers,
            .ahead_cap = std.math.clamp(opts.ahead_readers, 1, readers),
            .adopt = opts.adopt,
            .warm_ns = @as(u64, opts.warm_us) * 1000,
            .warm_active_ns = @as(u64, opts.warm_active_ms) * 1_000_000,
        };
        errdefer s.lru.deinit();
        s.threads = try gpa.alloc(std.Thread, readers);
        var made: usize = 0;
        errdefer {
            s.lock.lock();
            s.stop = true;
            broadcast(&s.work);
            s.lock.unlock();
            for (s.threads[0..made]) |t| t.join();
            gpa.free(s.threads);
        }
        for (s.threads) |*t| {
            t.* = try std.Thread.spawn(.{}, worker, .{s});
            made += 1;
        }
        if (opts.adopt) s.helper = try std.Thread.spawn(.{}, helperLoop, .{s});
        // a store without its warm thread reads as it would with the switch off (`warm` null: no engagement line)
        if (s.warm_ns > 0) s.warm = std.Thread.spawn(.{ .stack_size = 64 << 10 }, warmLoop, .{s}) catch null;
        return s;
    }

    /// Stops the helper and the pool (each finishes the work queued) and frees everything (no batch may be live but an
    /// adoptable read-ahead), the token map and the tables included.
    pub fn deinit(s: *Store) void {
        if (s.warm) |t| {
            s.lock.lock();
            s.wstop = true;
            broadcast(&s.wcond);
            s.lock.unlock();
            t.join();
        }
        s.lock.lock();
        s.hstop = true;
        broadcast(&s.htask);
        s.lock.unlock();
        if (s.helper) |h| h.join();
        s.lock.lock();
        s.stop = true;
        broadcast(&s.work);
        s.lock.unlock();
        for (s.threads) |t| t.join();
        s.gpa.free(s.threads);
        // the readers drained both queues: a read-ahead left is an adoptable one no forward took
        if (s.ahead) |a| freeBatch(a);
        s.queue.deinit(s.gpa);
        s.aqueue.deinit(s.gpa);
        s.tasks.deinit(s.gpa);
        s.lru.deinit();
        s.tables.close();
        s.tmap.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    pub fn stats(s: *Store) Stats {
        s.lock.lock();
        defer s.lock.unlock();
        return s.total;
    }

    /// LRU slots in use and in all.
    pub fn lruRows(s: *Store) [2]u32 {
        s.lock.lock();
        defer s.lock.unlock();
        return .{ s.lru.used, s.lru.cap };
    }

    /// Under the lock: the next job, the forward's own first; a read-ahead's while fewer than `ahead_cap` of them read
    /// (an adopted batch's and, at the stop, any without the bound).
    fn take(s: *Store) ?Job {
        if (s.queue_head < s.queue.items.len) {
            const j = popJob(&s.queue, &s.queue_head);
            s.own_busy += 1;
            s.own_busy_max = @max(s.own_busy_max, s.own_busy);
            return j;
        }
        if (s.aqueue_head == s.aqueue.items.len) return null;
        // an adopted batch's jobs are the forward's own
        const urgent = s.aqueue.items[s.aqueue_head].batch.urgent;
        if (!urgent and s.ahead_busy >= s.ahead_cap and !s.stop) return null;
        var j = popJob(&s.aqueue, &s.aqueue_head);
        if (urgent) {
            s.own_busy += 1;
            s.own_busy_max = @max(s.own_busy_max, s.own_busy);
        } else {
            j.capped = true;
            s.ahead_busy += 1;
            s.ahead_busy_max = @max(s.ahead_busy_max, s.ahead_busy);
        }
        return j;
    }

    fn worker(s: *Store) void {
        s.lock.lock();
        while (true) {
            const j = s.take() orelse {
                if (s.stop and s.queue_head == s.queue.items.len and s.aqueue_head == s.aqueue.items.len) break;
                _ = std.c.pthread_cond_wait(&s.work, &s.lock.m);
                continue;
            };
            s.lock.unlock();
            const lr = &j.batch.layers[j.layer];
            const t0 = nowNs();
            var bad = false;
            const src = j.batch.src[j.layer];
            for (lr.miss[j.first..j.last]) |u| {
                const row = if (src.len > 0) src[u] else lr.uniq[u];
                s.tables.readRow(j.layer, row, lr.rows[@as(usize, u) * row_bytes ..][0..row_bytes]) catch {
                    bad = true;
                    break;
                };
            }
            const dt = since(t0);
            s.lock.lock();
            s.jobDone(j, dt, bad);
        }
        s.lock.unlock();
    }

    /// Under the lock: job `j`'s rows into the LRU and its counts (a read-ahead's into the totals' `ahead_rows`), its
    /// layer's waits woken when it was the last.
    fn jobDone(s: *Store, j: Job, dt: u64, bad: bool) void {
        const b = j.batch;
        const lr = &b.layers[j.layer];
        var ev: u64 = 0;
        if (bad) {
            lr.failed = true;
        } else for (lr.miss[j.first..j.last]) |u| {
            if (s.lru.put(Lru.keyOf(j.layer, lr.uniq[u]), lr.rows[@as(usize, u) * row_bytes ..][0..row_bytes])) ev += 1;
        }
        const n: u64 = if (bad) 0 else j.last - j.first;
        // one pread a row: its 98 bytes, the scale among them
        s.preads[j.layer] += n;
        if (s.warm_ns > 0) s.last_io_ns = nowNs();
        if (b.from_ahead) {
            s.total.ahead_rows += n;
            s.total.evictions += ev;
            s.total.read_ns += dt;
        } else {
            const st = &b.stats;
            st.read_ns += dt;
            st.swap_ins += n;
            st.bytes_read += n * row_bytes;
            st.evictions += ev;
        }
        if (j.capped) {
            s.ahead_busy -= 1;
            if (s.aqueue_head < s.aqueue.items.len) broadcast(&s.work);
        } else s.own_busy -= 1;
        lr.pending -= 1;
        if (lr.pending == 0) broadcast(&s.done);
        if (b.ahead) {
            b.left -= 1;
            if (b.left == 0 and b.built) s.endAhead(b);
        }
    }

    /// A `readAhead`'s last read is in (under the lock): its staging freed (an adoptable one is kept for the next
    /// forward), a `prefetch` waiting for it woken.
    fn endAhead(s: *Store, b: *Batch) void {
        if (!b.adoptable) {
            if (s.ahead == b) s.ahead = null;
            freeBatch(b);
        }
        broadcast(&s.done);
    }

    /// Hashes `segs` (one forward's tokens, in order) one Engram layer at a time, takes what the LRU holds and queues
    /// the rest, layer by layer. Returns at once; `wait` before reading a layer's rows, `finish` at the end of the
    /// forward. A `readAhead` still reading is waited for first (its rows then come from the LRU, each read once);
    /// under `Options.adopt` one built from this forward's segment is adopted instead.
    pub fn prefetch(s: *Store, segs: []const Segment) !*Batch {
        if (s.warm != null) {
            s.lock.lock();
            s.last_fwd_ns = nowNs();
            broadcast(&s.wcond);
            s.lock.unlock();
        }
        var waited: u64 = 0;
        if (s.adopt) if (s.takeAhead(segs, &waited)) |a| return a;
        const b = try s.newBatch(segs);
        b.stats.ahead_wait_ns += waited;
        var w = Work.init(s.gpa, @as(usize, b.tokens) * s.hash.cols()) catch |e| {
            freeBatch(b);
            return e;
        };
        defer w.deinit(s.gpa);
        const nl = s.hash.n_layers;
        s.buildLayer(b, segs, 0, &w) catch |e| {
            freeBatch(b);
            return e;
        };
        s.lock.lock();
        if (s.ahead != null) {
            const t0 = nowNs();
            while (s.ahead != null) _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
            b.stats.ahead_wait_ns += since(t0);
        }
        // A layer's reads go into the LRU while the next layer is built and looked up. That changes no lookup only
        // where no row can be evicted: with room for every row this forward can add, each layer's reads start before
        // the next layer is hashed; otherwise every layer is looked up before any read (as before).
        const bound = @as(u64, b.tokens) * s.hash.cols() * nl;
        const room = s.lru.cap - s.lru.used >= bound;
        if (!room) {
            s.lock.unlock();
            for (1..nl) |l| s.buildLayer(b, segs, l, &w) catch |e| {
                freeBatch(b);
                return e;
            };
            s.lock.lock();
            defer s.lock.unlock();
            for (0..nl) |l| s.classify(b, l, 0, b.layers[l].uniq.len, .copy);
            _ = s.enqueue(b, 0, nl, false) catch |e| {
                freeBatch(b);
                return e;
            };
        } else {
            var queued = false;
            for (0..nl) |l| {
                if (l > 0) {
                    s.buildLayer(b, segs, l, &w) catch |e| {
                        s.abandon(b, queued);
                        return e;
                    };
                    s.lock.lock();
                }
                s.classify(b, l, 0, b.layers[l].uniq.len, .copy);
                const jobs = s.enqueue(b, l, l + 1, false) catch |e| {
                    s.lock.unlock();
                    s.abandon(b, queued);
                    return e;
                };
                s.lock.unlock();
                queued = queued or jobs > 0;
            }
        }
        b.stats.forwards = 1;
        b.stats.tokens = b.tokens;
        return b;
    }

    /// A batch whose build failed after some of its reads were queued: freed once they are done.
    fn abandon(s: *Store, b: *Batch, queued: bool) void {
        if (queued) s.waitAll(b) catch {};
        freeBatch(b);
    }

    /// `Options.adopt`: the read-ahead's batch when `segs` is its segment, now this forward's (its reads not yet
    /// started are the forward's own, its rows made the LRU's most recent on the helper thread); else null, any
    /// read-ahead's reads in and its batch freed (a read-ahead without adopt is left to `prefetch`'s wait). `waited`: the time
    /// spent waiting for its build or its reads.
    fn takeAhead(s: *Store, segs: []const Segment, waited: *u64) ?*Batch {
        s.lock.lock();
        defer s.lock.unlock();
        const a = s.ahead orelse return null;
        if (!a.adoptable) return null;
        const t0 = nowNs();
        while (!a.built) _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
        var failed = a.build_failed;
        for (a.layers[0..s.hash.n_layers]) |lr| failed = failed or lr.failed;
        if (failed or (fault != .adopt_unchecked and !a.matches(segs, MAX_HIST))) {
            // as under the read-ahead alone: the read-ahead's rows in the LRU before this forward looks
            while (a.left > 0) _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
            s.ahead = null;
            freeBatch(a);
            waited.* += since(t0);
            return null;
        }
        s.ahead = null;
        a.ahead = false;
        a.urgent = true;
        broadcast(&s.work);
        var lookups: u64 = 0;
        for (a.layers[0..s.hash.n_layers]) |lr| lookups += lr.uniq.len;
        // the forward's line as under the read-ahead alone: every row taken, none read by the forward itself
        const coalesced = a.stats.coalesced;
        a.stats = .{ .forwards = 1, .tokens = a.tokens, .lookups = lookups, .hits = lookups, .coalesced = coalesced, .adopted = 1, .ahead_wait_ns = since(t0) };
        a.t_start = nowNs();
        // the touch moves only the order of use: a batch it cannot be queued for keeps its rows as they are
        s.tasks.append(s.gpa, .{ .batch = a, .kind = .touch }) catch return a;
        a.touching = true;
        broadcast(&s.htask);
        return a;
    }

    /// The read-ahead: the rows of a later forward's `segs` the LRU lacks, read into the LRU on the pool after
    /// the jobs queued before them; returns at once. At most one runs: false (nothing queued) while one does. The store
    /// owns its staging (the batch `prefetch` would make of `segs`, `batchBytes`) and frees it when its last read is
    /// in; the next `prefetch` waits for it. `stale`: the forward before (`fault == .ahead_stale` only reads its rows).
    /// Under `Options.adopt` (one segment) the batch is built on the helper thread and kept for the next forward.
    pub fn readAhead(s: *Store, segs: []const Segment, stale: ?*const Batch) !bool {
        {
            s.lock.lock();
            defer s.lock.unlock();
            if (s.ahead != null) return false;
        }
        if (s.adopt and segs.len == 1) return s.readAheadAsync(segs[0], stale);
        const b = try s.newBatch(segs);
        b.ahead = true;
        b.from_ahead = true;
        {
            var w = Work.init(s.gpa, @as(usize, b.tokens) * s.hash.cols()) catch |e| {
                freeBatch(b);
                return e;
            };
            defer w.deinit(s.gpa);
            for (0..s.hash.n_layers) |l| s.buildLayer(b, segs, l, &w) catch |e| {
                freeBatch(b);
                return e;
            };
        }
        if (fault == .ahead_stale) if (stale) |st| for (0..s.hash.n_layers) |l| {
            s.staleRows(b, l, st.layers[l].uniq) catch |e| {
                freeBatch(b);
                return e;
            };
        };
        s.lock.lock();
        defer s.lock.unlock();
        for (0..s.hash.n_layers) |l| s.classify(b, l, 0, b.layers[l].uniq.len, .count);
        const jobs = s.enqueue(b, 0, s.hash.n_layers, true) catch |e| {
            freeBatch(b);
            return e;
        };
        s.ahead_peak = @max(s.ahead_peak, batchBytes(b));
        if (jobs == 0) {
            freeBatch(b);
            return true;
        }
        s.ahead = b;
        return true;
    }

    /// `readAhead` under `Options.adopt`: the segment copied into a new adoptable batch and its build handed to the
    /// helper thread; nothing is hashed here.
    fn readAheadAsync(s: *Store, seg: Segment, stale: ?*const Batch) !bool {
        const gpa = s.gpa;
        const b = try gpa.create(Batch);
        b.* = .{ .store = s, .tokens = @intCast(seg.ids.len), .keep = &.{}, .t_start = nowNs(), .ahead = true, .from_ahead = true, .adoptable = true, .built = false };
        errdefer freeBatch(b);
        b.seg_ids = try gpa.dupe(u32, seg.ids);
        const hn: usize = @min(seg.history.len, MAX_HIST);
        b.seg_hn = @intCast(hn);
        @memcpy(b.seg_hist[0..hn], seg.history[seg.history.len - hn ..]);
        if (fault == .ahead_stale) if (stale) |st| for (0..s.hash.n_layers) |l| {
            b.stale[l] = try gpa.dupe(u32, st.layers[l].uniq);
        };
        s.lock.lock();
        defer s.lock.unlock();
        // room for this build and the touch of its adoption
        try s.tasks.ensureUnusedCapacity(gpa, 2);
        s.tasks.appendAssumeCapacity(.{ .batch = b, .kind = .build });
        s.ahead = b;
        broadcast(&s.htask);
        return true;
    }

    fn helperLoop(s: *Store) void {
        s.lock.lock();
        while (true) {
            while (s.task_head == s.tasks.items.len and !s.hstop) _ = std.c.pthread_cond_wait(&s.htask, &s.lock.m);
            if (s.task_head == s.tasks.items.len) break;
            const t = s.tasks.items[s.task_head];
            s.task_head += 1;
            if (s.task_head == s.tasks.items.len) {
                s.tasks.clearRetainingCapacity();
                s.task_head = 0;
            }
            s.lock.unlock();
            switch (t.kind) {
                .build => s.runBuild(t.batch),
                .touch => s.runTouch(t.batch),
            }
            s.lock.lock();
        }
        s.lock.unlock();
    }

    /// The helper thread's build of an adoptable read-ahead: each layer hashed and coalesced, the rows the LRU holds
    /// copied in a slice of rows a lock hold (the order of use left), the rest queued behind the forward's own.
    fn runBuild(s: *Store, b: *Batch) void {
        const ok = s.buildAhead(b);
        s.lock.lock();
        defer s.lock.unlock();
        if (!ok) b.build_failed = true;
        b.built = true;
        broadcast(&s.done);
    }

    fn buildAhead(s: *Store, b: *Batch) bool {
        const segs = [_]Segment{.{ .ids = b.seg_ids, .history = b.seg_hist[0..b.seg_hn] }};
        s.fillKeep(b, &segs) catch return false;
        var w = Work.init(s.gpa, @as(usize, b.tokens) * s.hash.cols()) catch return false;
        defer w.deinit(s.gpa);
        const nl = s.hash.n_layers;
        for (0..nl) |l| {
            s.buildLayer(b, &segs, l, &w) catch return false;
            if (b.stale[l].len > 0) s.staleRows(b, l, b.stale[l]) catch return false;
        }
        // every layer looked up before any of its reads (as `readAhead`'s own), so its reads evict none of its rows
        for (0..nl) |l| {
            const n = b.layers[l].uniq.len;
            var u: usize = 0;
            while (u < n) : (u += lock_slice) {
                s.lock.lock();
                s.classify(b, l, u, @min(n, u + lock_slice), .peek);
                s.lock.unlock();
            }
        }
        s.lock.lock();
        defer s.lock.unlock();
        s.ahead_peak = @max(s.ahead_peak, batchBytes(b));
        _ = s.enqueue(b, 0, nl, true) catch return false;
        return true;
    }

    /// An adopted batch's rows made the LRU's most recent, layer by layer in `uniq`'s order (the order of `prefetch`'s
    /// copy), a slice of rows a lock hold.
    fn runTouch(s: *Store, b: *Batch) void {
        for (0..s.hash.n_layers) |l| {
            const uniq = b.layers[l].uniq;
            var u: usize = 0;
            while (u < uniq.len) : (u += lock_slice) {
                s.lock.lock();
                for (uniq[u..@min(uniq.len, u + lock_slice)]) |row| _ = s.lru.touchKey(Lru.keyOf(l, row));
                s.lock.unlock();
            }
        }
        s.lock.lock();
        b.touching = false;
        broadcast(&s.done);
        s.lock.unlock();
    }

    /// The keep-warm thread (`Options.warm_us`): while a forward began in the last `warm_active_ns`, one table row read
    /// into its own buffer whenever no read has ended for `warm_ns` (rows spread over the tables, so each read reaches
    /// the device); parked on `wcond` while no forward runs. Nothing it reads reaches a batch or the LRU (the fault
    /// `.warm_clobber` writes it into every LRU slot).
    fn warmLoop(s: *Store) void {
        var buf: [row_bytes]u8 = undefined;
        var k: u64 = 0;
        s.lock.lock();
        while (!s.wstop) {
            const now = nowNs();
            if (s.last_fwd_ns == 0 or now - s.last_fwd_ns >= @as(i128, s.warm_active_ns)) {
                s.warm_parks += 1;
                _ = std.c.pthread_cond_wait(&s.wcond, &s.lock.m);
                continue;
            }
            const due = s.last_io_ns + @as(i128, s.warm_ns);
            if (now < due) {
                s.waitUntil(due);
                continue;
            }
            const layer: usize = @intCast(k % s.tables.n);
            const row = (k *% 0x9E3779B97F4A7C15) % s.tables.rows[layer];
            k += 1;
            s.lock.unlock();
            const ok = blk: {
                s.tables.readRow(layer, row, &buf) catch break :blk false;
                break :blk true;
            };
            s.lock.lock();
            s.last_io_ns = nowNs();
            if (ok) {
                s.warm_reads += 1;
                if (fault == .warm_clobber) for (0..s.lru.used) |x| @memcpy(s.lru.data[x * row_bytes ..][0..row_bytes], &buf);
            }
        }
        s.lock.unlock();
    }

    /// Under the lock: `wcond` waited on until monotonic time `due`, or a signal.
    fn waitUntil(s: *Store, due: i128) void {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(.REALTIME, &ts);
        const delay_ns: i128 = @max(due - nowNs(), 0);
        const at: i128 = @as(i128, ts.sec) * 1_000_000_000 + ts.nsec + delay_ns;
        const abs: std.c.timespec = .{ .sec = @intCast(@divFloor(at, 1_000_000_000)), .nsec = @intCast(@mod(at, 1_000_000_000)) };
        _ = std.c.pthread_cond_timedwait(&s.wcond, &s.lock.m, &abs);
    }

    /// The keep-warm reads done since the open.
    pub fn warmReads(s: *Store) u64 {
        s.lock.lock();
        defer s.lock.unlock();
        return s.warm_reads;
    }

    /// Preads issued for Engram layer `l` since the open.
    pub fn preadsOf(s: *Store, l: usize) u64 {
        s.lock.lock();
        defer s.lock.unlock();
        return s.preads[l];
    }

    /// The most bytes one `readAhead` held.
    pub fn aheadPeak(s: *Store) u64 {
        s.lock.lock();
        defer s.lock.unlock();
        return s.ahead_peak;
    }

    /// A batch of `segs`' tokens with their mask; no layer built.
    fn newBatch(s: *Store, segs: []const Segment) !*Batch {
        var n_tok: usize = 0;
        for (segs) |sg| n_tok += sg.ids.len;
        const b = try s.gpa.create(Batch);
        b.* = .{ .store = s, .tokens = @intCast(n_tok), .keep = &.{}, .t_start = nowNs() };
        errdefer freeBatch(b);
        try s.fillKeep(b, segs);
        return b;
    }

    fn fillKeep(s: *Store, b: *Batch, segs: []const Segment) !void {
        b.keep = try s.gpa.alloc(f32, b.tokens);
        var at: usize = 0;
        for (segs) |sg| {
            for (sg.ids, 0..) |t, i| b.keep[at + i] = if (s.mask.keeps(t)) 1 else 0;
            at += sg.ids.len;
        }
    }

    /// Layer `l` of `segs`' batch: the rows its token columns name, coalesced (`uniq` ascending, `slot`); nothing read.
    fn buildLayer(s: *Store, b: *Batch, segs: []const Segment, l: usize, w: *Work) !void {
        const gpa = s.gpa;
        const nc = s.hash.cols();
        const n_tok: usize = b.tokens;
        var at: usize = 0;
        for (segs) |sg| {
            const hn = @min(sg.history.len, s.hash.max_ngram - 1);
            w.comp.clearRetainingCapacity();
            for (sg.history[sg.history.len - hn ..]) |t| try w.comp.append(gpa, s.tmap.of(t));
            for (sg.ids) |t| try w.comp.append(gpa, s.tmap.of(t));
            s.hash.rowsLayer(w.comp.items[0..hn], w.comp.items[hn..], l, w.rows[at * nc ..][0 .. sg.ids.len * nc]);
            at += sg.ids.len;
        }
        // Coalesce the layer's rows: sort (row, position) pairs.
        const pairs = w.pairs[0 .. n_tok * nc];
        for (pairs, 0..) |*pr, p| pr.* = (@as(u64, w.rows[p]) << 32) | p;
        sortKeys(pairs, w.tmp[0..pairs.len]);
        const lr = &b.layers[l];
        lr.slot = try gpa.alloc(u32, n_tok * nc);
        var nu: usize = 0;
        var prev: ?u32 = null;
        for (pairs) |pr| {
            const row: u32 = @intCast(pr >> 32);
            if (prev == null or prev.? != row) nu += 1;
            prev = row;
        }
        lr.uniq = try gpa.alloc(u32, nu);
        lr.rows = try gpa.alloc(u8, nu * row_bytes);
        lr.heads = try gpa.alloc(u8, nu);
        lr.miss = try gpa.alloc(u32, nu);
        var k: usize = 0;
        prev = null;
        for (pairs) |pr| {
            const row: u32 = @intCast(pr >> 32);
            if (prev == null or prev.? != row) {
                lr.uniq[k] = row;
                k += 1;
            }
            prev = row;
            lr.slot[@as(u32, @truncate(pr))] = @intCast(k - 1);
        }
        // Each distinct row's hash head: the last head whose first row is at or before it (exllamav3's upper_bound over
        // the offsets, the heads' ranges disjoint and ascending); `uniq` ascends, so one sweep.
        const offs = s.hash.offsets[l][0..nc];
        var hh: usize = 0;
        for (lr.uniq, lr.heads) |row, *hd| {
            while (hh + 1 < nc and offs[hh + 1] <= row) hh += 1;
            hd.* = @intCast(hh);
        }
        b.stats.coalesced += n_tok * nc - nu;
    }

    /// The fault `.ahead_stale`: layer `l`'s rows read from `from`'s rows (cycled) under their own keys.
    fn staleRows(s: *Store, b: *Batch, l: usize, from: []const u32) !void {
        if (from.len == 0) return;
        b.src[l] = try s.gpa.alloc(u32, b.layers[l].uniq.len);
        for (b.src[l], 0..) |*r, u| r.* = from[u % from.len];
    }

    /// Under the lock: layer `l`'s rows `lo .. hi` the LRU holds taken (`how`), the rest added to its misses.
    fn classify(s: *Store, b: *Batch, l: usize, lo: usize, hi: usize, how: Take) void {
        const lr = &b.layers[l];
        const m0 = lr.n_miss;
        for (lr.uniq[lo..hi], lo..) |row, u| {
            const key = Lru.keyOf(l, row);
            switch (how) {
                .copy => if (s.lru.get(key, lr.rows[u * row_bytes ..][0..row_bytes])) continue,
                .peek => if (s.lru.peek(key, lr.rows[u * row_bytes ..][0..row_bytes])) continue,
                .count => if (s.lru.contains(key)) continue,
            }
            lr.miss[lr.n_miss] = @intCast(u);
            lr.n_miss += 1;
        }
        const nm = lr.n_miss - m0;
        b.stats.lookups += hi - lo;
        b.stats.hits += (hi - lo) - nm;
        b.stats.misses += nm;
    }

    /// Under the lock: layers `from .. to`'s misses queued, layer by layer (the first Engram layer waits on its rows
    /// first), on the read-ahead's queue where `capped`. Nothing is queued unless every job is. Returns the jobs
    /// queued.
    fn enqueue(s: *Store, b: *Batch, from: usize, to: usize, capped: bool) !usize {
        const rd: usize = if (capped) s.ahead_cap else s.readers;
        var per: [MAX_LAYERS]usize = @splat(1);
        var jobs: usize = 0;
        for (from..to) |l| {
            const nm = b.layers[l].n_miss;
            per[l] = std.math.clamp(nm / (rd * 2), 1, job_rows_max);
            jobs += (nm + per[l] - 1) / per[l];
        }
        const q = if (capped) &s.aqueue else &s.queue;
        try q.ensureUnusedCapacity(s.gpa, jobs);
        for (from..to) |l| {
            const lr = &b.layers[l];
            var first: usize = 0;
            while (first < lr.n_miss) : (first += per[l]) {
                const last = @min(first + per[l], lr.n_miss);
                q.appendAssumeCapacity(.{ .batch = b, .layer = @intCast(l), .first = @intCast(first), .last = @intCast(last) });
                lr.pending += 1;
            }
        }
        if (b.ahead) b.left += @intCast(jobs);
        if (jobs > 0) broadcast(&s.work);
        return jobs;
    }

    /// Blocks until engram layer `l`'s rows (index among the Engram layers) are in `b`.
    pub fn wait(s: *Store, b: *Batch, l: usize) Error!void {
        s.lock.lock();
        defer s.lock.unlock();
        const lr = &b.layers[l];
        if (lr.pending > 0) {
            const t0 = nowNs();
            while (lr.pending > 0) _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
            b.stats.wait_ns += since(t0);
        }
        if (lr.failed) return error.EngramRead;
    }

    fn waitAll(s: *Store, b: *Batch) Error!void {
        var bad = false;
        for (0..s.hash.n_layers) |l| s.wait(b, l) catch {
            bad = true;
        };
        if (bad) return error.EngramRead;
    }

    /// The forward is done with `b`: waits for any read still running (and an adopted batch's touch pass), adds its
    /// counters to the totals, logs its line and frees it.
    pub fn finish(s: *Store, b: *Batch) void {
        s.waitAll(b) catch {};
        var buf: [640]u8 = undefined;
        s.lock.lock();
        while (b.touching) _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
        s.total.add(b.stats);
        var line = logLine(&buf, b.stats, s.total, s.lru.used, s.lru.cap, s.lru_mb);
        // the keep-warm reads, where its thread runs (the line is the switch off's otherwise)
        if (s.warm != null) {
            const tail = std.fmt.bufPrint(buf[line.len..], " total_warm_reads={d}", .{s.warm_reads}) catch "";
            line = buf[0 .. line.len + tail.len];
        }
        s.lock.unlock();
        if (s.log_lines) kit.log.info("{s}\n", .{line});
        freeBatch(b);
    }
};

fn popJob(q: *std.ArrayList(Job), head: *usize) Job {
    const j = q.items[head.*];
    head.* += 1;
    if (head.* == q.items.len) {
        q.clearRetainingCapacity();
        head.* = 0;
    }
    return j;
}

fn freeBatch(b: *Batch) void {
    const gpa = b.store.gpa;
    for (&b.layers, b.src, b.stale) |*lr, src, st| {
        gpa.free(lr.uniq);
        gpa.free(lr.slot);
        gpa.free(lr.rows);
        gpa.free(lr.heads);
        gpa.free(lr.miss);
        gpa.free(src);
        gpa.free(st);
    }
    gpa.free(b.seg_ids);
    gpa.free(b.keep);
    gpa.destroy(b);
}

/// The bytes `b` holds (its staging).
pub fn batchBytes(b: *const Batch) u64 {
    var n: u64 = b.keep.len * 4;
    for (b.layers, b.src) |lr, src| n += (lr.uniq.len + lr.slot.len + lr.miss.len + src.len) * 4 + lr.rows.len + lr.heads.len;
    return n;
}

/// One forward's line, then the totals: `[hy4f-engram] tokens=.. lookups=.. hits=.. misses=.. coalesced=..
/// swap_ins=.. evictions=.. bytes_read=.. read_ms=.. wait_ms=.. lru_rows=used/cap lru_mb=.. total_lookups=..
/// total_hits=.. total_swap_ins=.. total_evictions=.. total_bytes_read=.. total_wait_ms=.. ahead_wait_ms=..
/// total_ahead_rows=..` (the last two the read-ahead's: this forward's wait for a read-ahead, the rows read
/// ahead).
pub fn logLine(buf: []u8, b: Stats, t: Stats, used: u32, cap: u32, mb: u32) []const u8 {
    const ms = struct {
        fn f(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1e6;
        }
    }.f;
    return std.fmt.bufPrint(buf, "[hy4f-engram] tokens={d} lookups={d} hits={d} misses={d} coalesced={d} swap_ins={d} evictions={d} bytes_read={d} read_ms={d:.3} wait_ms={d:.3} lru_rows={d}/{d} lru_mb={d} total_lookups={d} total_hits={d} total_swap_ins={d} total_evictions={d} total_bytes_read={d} total_wait_ms={d:.3} ahead_wait_ms={d:.3} total_ahead_rows={d}", .{
        b.tokens,    b.lookups,      b.hits,      b.misses, b.coalesced, b.swap_ins, b.evictions,  b.bytes_read, ms(b.read_ns), ms(b.wait_ns),
        used,        cap,            mb,          t.lookups, t.hits,     t.swap_ins, t.evictions, t.bytes_read, ms(t.wait_ns),
        ms(b.ahead_wait_ns), t.ahead_rows,
    }) catch buf[0..0];
}

// ── tests ──

const testing = std.testing;
const Fixture = table_mod.Fixture;

/// A small store: 2 Engram layers (decoder 1 and 11), 2 heads an order (4 cols), moduli of 13..37, a 10-id token map
/// (pad id 9 -> compressed 7; ids 2 and 3 share 2), the table file written by `Fixture`.
const Small = struct {
    fx: Fixture,
    s: *Store,

    const moduli = [2][4]u64{ .{ 13, 17, 19, 23 }, .{ 29, 31, 37, 11 } };
    const layers = [_]u32{ 1, 11 };

    fn open(tag: []const u8, lru_bytes: u64) !Small {
        return openWith(tag, lru_bytes, .{ .readers = 4, .ahead_readers = 4 });
    }

    fn openWith(tag: []const u8, lru_bytes: u64, opts: Options) !Small {
        const m = [_][]const u64{ &moduli[0], &moduli[1] };
        var tm = try TokenMap.init(testing.allocator, &.{ 0, 1, 2, 2, 3, 4, 5, 6, 8, 7 }, 9);
        errdefer tm.deinit(testing.allocator);
        const h = try Hash.init(&.{ 2, 12 }, &m, 3, 2, 0, tm.compressed_vocab, tm.pad());
        const fx = try Fixture.write(testing.allocator, tag, &layers, &h);
        errdefer fx.remove();
        var t = try Tables.open(testing.allocator, fx.path(), &layers, h.table_rows[0..2], 4, 3);
        errdefer t.close();
        const s = try Store.initWith(testing.allocator, h, tm, .{ .pad = 9 }, t, lru_bytes, opts);
        s.log_lines = false;
        return .{ .fx = fx, .s = s };
    }

    fn close(sm: *Small) void {
        sm.s.deinit();
        sm.fx.remove();
    }
};

/// Whether distinct row `u` of layer `l` in `lr` holds table row `row`'s bytes and the head `c`.
fn rowIs(lr: *const LayerRows, l: usize, u: usize, row: u32, c: usize) bool {
    if (lr.uniq[u] != row or lr.heads[u] != c) return false;
    const want = Fixture.row(l, row);
    return std.mem.eql(u16, &want, &table_mod.wordsOf(lr.rows[u * row_bytes ..][0..row_bytes]));
}

/// The token rows of `b` that do not hold the table's row the hash names for `segs` (its bytes or head), and the mask
/// positions that are not the ids'.
fn rowsOff(s: *Store, b: *Batch, segs: []const Segment) !usize {
    const nc = s.hash.cols();
    var off: usize = 0;
    var at: usize = 0;
    for (segs) |sg| {
        var comp: [64]u32 = undefined;
        const hn: usize = @min(sg.history.len, 2);
        for (sg.history[sg.history.len - hn ..], 0..) |t, i| comp[i] = s.tmap.of(t);
        for (sg.ids, 0..) |t, i| comp[hn + i] = s.tmap.of(t);
        var want: [64 * 2 * 4]u32 = undefined;
        s.hash.rows(comp[0..hn], comp[hn .. hn + sg.ids.len], want[0 .. sg.ids.len * 2 * nc]);
        for (0..sg.ids.len) |i| {
            if (b.keep[at + i] != @as(f32, if (s.mask.keeps(sg.ids[i])) 1 else 0)) off += 1;
            for (0..2) |l| {
                try s.wait(b, l);
                const lr = &b.layers[l];
                for (0..nc) |c| {
                    const u = lr.slot[(at + i) * nc + c];
                    const row = want[(i * 2 + l) * nc + c];
                    if (!rowIs(lr, l, u, row, c)) off += 1;
                }
            }
        }
        at += sg.ids.len;
    }
    return off;
}

/// Every token row of `b` holds the table's row the hash names (its bytes, its head: the token row's column), and the
/// mask is the ids'.
fn expectRows(s: *Store, b: *Batch, segs: []const Segment) !void {
    const nc = s.hash.cols();
    var at: usize = 0;
    for (segs) |sg| {
        var comp: [64]u32 = undefined;
        const hn: usize = @min(sg.history.len, 2);
        for (sg.history[sg.history.len - hn ..], 0..) |t, i| comp[i] = s.tmap.of(t);
        for (sg.ids, 0..) |t, i| comp[hn + i] = s.tmap.of(t);
        var want: [64 * 2 * 4]u32 = undefined;
        s.hash.rows(comp[0..hn], comp[hn .. hn + sg.ids.len], want[0 .. sg.ids.len * 2 * nc]);
        for (0..sg.ids.len) |i| {
            try testing.expectEqual(@as(f32, if (s.mask.keeps(sg.ids[i])) 1 else 0), b.keep[at + i]);
            for (0..2) |l| {
                try s.wait(b, l);
                const lr = &b.layers[l];
                for (0..nc) |c| {
                    const u = lr.slot[(at + i) * nc + c];
                    const row = want[(i * 2 + l) * nc + c];
                    try testing.expectEqual(row, lr.uniq[u]);
                    try testing.expectEqual(@as(u8, @intCast(c)), lr.heads[u]);
                    try testing.expectEqualSlices(u16, &Fixture.row(l, row), &table_mod.wordsOf(lr.rows[u * row_bytes ..][0..row_bytes]));
                }
            }
        }
        at += sg.ids.len;
    }
}

/// The two stores' LRUs hold the same rows with the same bytes.
/// Blocks until the read-ahead's reads are all in (under `Options.adopt`, its build done too); no forward adopts it.
fn waitAheadReads(s: *Store) void {
    s.lock.lock();
    defer s.lock.unlock();
    while (s.ahead) |a| {
        if (a.built and a.left == 0) break;
        _ = std.c.pthread_cond_wait(&s.done, &s.lock.m);
    }
}

fn expectSameLru(x: *Store, y: *Store) !void {
    try testing.expectEqual(x.lru.used, y.lru.used);
    var wx: [row_bytes]u8 = undefined;
    var wy: [row_bytes]u8 = undefined;
    for (x.lru.keys[0..x.lru.used]) |k| {
        try testing.expect(x.lru.peek(k, &wx));
        if (!y.lru.peek(k, &wy)) return error.TestExpectedEqual;
        try testing.expectEqualSlices(u8, &wx, &wy);
    }
}

test "hy4f engram store: a forward's rows come from the table, coalesced, then from the LRU" {
    var sm = try Small.open("store", 1 << 20);
    defer sm.close();
    const s = sm.s;
    // Two sequences; the second repeats a bigram, so rows repeat within the forward.
    const segs = [_]Segment{
        .{ .ids = &.{ 4, 5, 6, 4, 5, 6, 9, 1 }, .history = &.{} },
        .{ .ids = &.{ 2, 3, 8 }, .history = &.{ 7, 7, 0, 1 } },
    };
    const b = try s.prefetch(&segs);
    try expectRows(s, b, &segs);
    const st = b.stats;
    try testing.expectEqual(@as(u64, 11), st.tokens);
    try testing.expectEqual(st.lookups, st.misses);
    try testing.expectEqual(@as(u64, 0), st.hits);
    try testing.expectEqual(st.misses, st.swap_ins);
    try testing.expectEqual(st.swap_ins * row_bytes, st.bytes_read);
    try testing.expectEqual(@as(u64, 11 * 4 * 2), st.lookups + st.coalesced);
    try testing.expect(st.coalesced > 0);
    var distinct: u64 = 0;
    for (b.layers[0..2]) |lr| distinct += lr.uniq.len;
    try testing.expectEqual(distinct, st.lookups);
    s.finish(b);
    // The same forward again: every row from the LRU, nothing read.
    const b2 = try s.prefetch(&segs);
    try expectRows(s, b2, &segs);
    try testing.expectEqual(b2.stats.lookups, b2.stats.hits);
    try testing.expectEqual(@as(u64, 0), b2.stats.swap_ins);
    s.finish(b2);
    const tot = s.stats();
    try testing.expectEqual(@as(u64, 2), tot.forwards);
    try testing.expectEqual(st.swap_ins, tot.swap_ins);
    try testing.expectEqual(@as(u64, 0), tot.evictions);
    // The split forward (a chunk boundary inside a sequence) reads the same rows as the whole one.
    const halves = [_]Segment{ .{ .ids = segs[0].ids[0..3], .history = &.{} }, .{ .ids = segs[0].ids[3..], .history = segs[0].ids[0..3] } };
    const b3 = try s.prefetch(&halves);
    try expectRows(s, b3, &halves);
    try testing.expectEqual(b3.stats.lookups, b3.stats.hits);
    s.finish(b3);
}

test "hy4f engram store: a small LRU evicts and counts, and the forward's rows stay right (every layer looked up before any read there)" {
    // 40 slots (budget for 40 rows of 98 B with their index).
    var sm = try Small.open("evict", 40 * (row_bytes + Lru.overhead));
    defer sm.close();
    const s = sm.s;
    try testing.expectEqual(@as(u32, 40), s.lruRows()[1]);
    var ids: [48]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 9);
    const segs = [_]Segment{.{ .ids = &ids, .history = &.{} }};
    const b = try s.prefetch(&segs);
    try expectRows(s, b, &segs);
    const st = b.stats;
    try testing.expect(st.misses > 40);
    try testing.expectEqual(st.misses - 40, st.evictions);
    s.finish(b);
    try testing.expectEqual(@as(u32, 40), s.lruRows()[0]);
    const b2 = try s.prefetch(&segs);
    try expectRows(s, b2, &segs);
    try testing.expectEqual(@as(u64, 40), b2.stats.hits);
    try testing.expectEqual(b2.stats.lookups - 40, b2.stats.swap_ins);
    s.finish(b2);
}

/// The read-ahead's two chunks of one prompt: the first's ids from {0, 1, 2}, the next's from {4, 5, 6, 7}, so
/// most of the next chunk's rows are not the first's.
const ahead_first = [_]u32{ 0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 1, 2 };
const ahead_next = [_]u32{ 4, 5, 6, 7, 5, 4, 7, 6, 4, 6, 5, 7 };
/// A third chunk (`Options.adopt`'s three-chunk prompt), from {1, 3, 6, 8}, and the next chunk's ids reversed (the
/// same length, other ids).
const ahead_third = [_]u32{ 3, 8, 1, 6, 6, 3, 8, 8, 1, 3, 6, 1 };
const ahead_next_other = [_]u32{ 7, 5, 6, 4, 6, 7, 4, 5, 7, 6, 5, 4 };

/// The bytes of the next chunk's batch on a cold store (the staging one chunk holds).
fn coldNextBytes(tag: []const u8) !u64 {
    var sm = try Small.open(tag, 1 << 20);
    defer sm.close();
    const b = try sm.s.prefetch(&.{.{ .ids = &ahead_next, .history = &ahead_first }});
    defer sm.s.finish(b);
    return batchBytes(b);
}

test "hy4f engram store: the read-ahead puts the next chunk's rows in the LRU: that chunk reads none, its rows the table's; one chunk's staging; the stale fault serves the chunk before's rows" {
    const cold_bytes = try coldNextBytes("ahead0");
    for ([_]Fault{ .none, .ahead_stale }) |f| {
        var sm = try Small.open(if (f == .none) "ahead1" else "ahead2", 1 << 20);
        defer sm.close();
        const s = sm.s;
        const first = [_]Segment{.{ .ids = &ahead_first, .history = &.{} }};
        const next = [_]Segment{.{ .ids = &ahead_next, .history = &ahead_first }};
        const b1 = try s.prefetch(&first);
        fault = f;
        const started = s.readAhead(&next, b1);
        fault = .none;
        try testing.expect(try started);
        try expectRows(s, b1, &first);
        s.finish(b1);
        const b2 = try s.prefetch(&next);
        defer s.finish(b2);
        // the prefetch waited for the read-ahead: every row of the chunk in the LRU, nothing read for it
        try testing.expectEqual(@as(u64, 0), b2.stats.misses);
        try testing.expectEqual(@as(u64, 0), b2.stats.swap_ins);
        // the read-ahead read the chunk's rows the first chunk had not brought in
        try testing.expect(s.stats().ahead_rows > 0);
        if (f == .none) {
            try expectRows(s, b2, &next);
            // its staging: the batch the chunk's own prefetch makes
            try testing.expectEqual(cold_bytes, s.aheadPeak());
        } else {
            var differ: usize = 0;
            for (0..2) |l| {
                try s.wait(b2, l);
                const lr = &b2.layers[l];
                for (lr.uniq, 0..) |row, u| {
                    differ += @intFromBool(!std.mem.eql(u16, &Fixture.row(l, row), &table_mod.wordsOf(lr.rows[u * row_bytes ..][0..row_bytes])));
                }
            }
            try testing.expect(differ > 0);
        }
    }
}

test "hy4f engram store: the read-ahead runs one read-ahead at a time and queues nothing for rows the LRU holds" {
    var sm = try Small.open("ahead3", 1 << 20);
    defer sm.close();
    const s = sm.s;
    const segs = [_]Segment{.{ .ids = &ahead_first, .history = &.{} }};
    const b = try s.prefetch(&segs);
    s.finish(b);
    // every row in the LRU: no job, no staging kept
    try testing.expect(try s.readAhead(&segs, null));
    try testing.expect(s.ahead == null);
    // one still reading: a second is refused (held by hand: the pool cannot finish it first)
    s.lock.lock();
    var fake: Batch = .{ .store = s, .tokens = 0, .keep = &.{} };
    s.ahead = &fake;
    s.lock.unlock();
    const second = s.readAhead(&.{.{ .ids = &ahead_next, .history = &.{} }}, null);
    s.lock.lock();
    s.ahead = null;
    s.lock.unlock();
    try testing.expect(!(try second));
}

/// A three-chunk prompt through the store as the engine runs it under the read-ahead: each chunk's prefetch,
/// its reads in (so the read-ahead's look at the LRU is the same in any arm), the next chunk's read-ahead, its rows
/// checked, its finish. The rows each chunk after the first read itself.
fn aheadPrompt(s: *Store) ![2]u64 {
    const prompt = ahead_first ++ ahead_next ++ ahead_third;
    const n = ahead_first.len;
    var own: [2]u64 = undefined;
    for (0..3) |i| {
        const segs = [_]Segment{.{ .ids = prompt[i * n ..][0..n], .history = prompt[0 .. i * n] }};
        const b = try s.prefetch(&segs);
        try s.waitAll(b);
        if (i + 1 < 3) try testing.expect(try s.readAhead(&.{.{ .ids = prompt[(i + 1) * n ..][0..n], .history = prompt[0 .. (i + 1) * n] }}, b));
        try expectRows(s, b, &segs);
        if (i > 0) own[i - 1] = b.stats.misses + b.stats.swap_ins;
        s.finish(b);
    }
    return own;
}

test "hy4f engram store: adopt takes the read-ahead's batch: each chunk's rows the table's, none read by the chunk itself, and the LRU's rows, the rows read and the rows read ahead those of the read-ahead alone" {
    var solo = try Small.open("adopt0", 1 << 20);
    defer solo.close();
    var ad = try Small.openWith("adopt1", 1 << 20, .{ .readers = 4, .ahead_readers = 4, .adopt = true });
    defer ad.close();
    try testing.expect(ad.s.helper != null and solo.s.helper == null);
    const own_solo = try aheadPrompt(solo.s);
    const own_ad = try aheadPrompt(ad.s);
    try testing.expectEqual([2]u64{ 0, 0 }, own_solo);
    try testing.expectEqual([2]u64{ 0, 0 }, own_ad);
    const te = solo.s.stats();
    const ta = ad.s.stats();
    try testing.expectEqual(@as(u64, 0), te.adopted);
    try testing.expectEqual(@as(u64, 2), ta.adopted);
    try testing.expect(ta.ahead_rows > 0);
    try testing.expectEqual(te.ahead_rows, ta.ahead_rows);
    try testing.expectEqual(te.swap_ins, ta.swap_ins);
    try testing.expectEqual(te.bytes_read, ta.bytes_read);
    try testing.expectEqual(te.lookups, ta.lookups);
    try testing.expectEqual(te.hits, ta.hits);
    try testing.expectEqual(te.coalesced, ta.coalesced);
    try expectSameLru(solo.s, ad.s);
    try expectSameLru(ad.s, solo.s);
    // the adopted read-ahead's staging: the batch its chunk's prefetch would make, as the read-ahead alone's
    try testing.expectEqual(solo.s.aheadPeak(), ad.s.aheadPeak());
}

test "hy4f engram store: adopt rebuilds a forward whose ids or history ids are not the read-ahead's; adopted unchecked, it serves the read-ahead's rows (red)" {
    const planned = Segment{ .ids = &ahead_next, .history = &ahead_first };
    const cases = [_]Segment{
        // other ids, the same length
        .{ .ids = &ahead_next_other, .history = &ahead_first },
        // the same ids after other last history ids
        .{ .ids = &ahead_next, .history = &.{ 0, 1, 2, 1, 0, 2, 2, 1, 0, 0, 6, 3 } },
    };
    for (cases, 0..) |actual, ci| {
        for ([_]Fault{ .none, .adopt_unchecked }) |f| {
            var nb: [32]u8 = undefined;
            var sm = try Small.openWith(try std.fmt.bufPrint(&nb, "adopt-m{d}-{s}", .{ ci, @tagName(f) }), 1 << 20, .{ .readers = 4, .ahead_readers = 4, .adopt = true });
            defer sm.close();
            const s = sm.s;
            const first = [_]Segment{.{ .ids = &ahead_first, .history = &.{} }};
            const b1 = try s.prefetch(&first);
            try s.waitAll(b1);
            try testing.expect(try s.readAhead(&.{planned}, b1));
            s.finish(b1);
            fault = f;
            const got = s.prefetch(&.{actual});
            fault = .none;
            const b2 = try got;
            defer s.finish(b2);
            const off = try rowsOff(s, b2, &.{actual});
            if (f == .none) {
                try testing.expectEqual(@as(usize, 0), off);
                try testing.expectEqual(@as(u64, 0), b2.stats.adopted);
                // the read-ahead's reads were in before this forward looked: its rows from the LRU
                try testing.expect(b2.stats.hits > 0);
            } else {
                try testing.expectEqual(@as(u64, 1), b2.stats.adopted);
                try testing.expect(off > 0);
            }
        }
    }
}

test "hy4f engram store: ahead_readers bounds the read-ahead's reads in flight; the same rows go into the LRU at any count of readers" {
    var ids: [48]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 9);
    var more: [48]u32 = undefined;
    for (&more, 0..) |*t, i| t.* = @intCast((i * 5 + i / 3 + 4) % 9);
    const arms = [_]Options{ .{ .readers = 4, .ahead_readers = 4 }, .{ .readers = 8, .ahead_readers = 2 }, .{ .readers = 8, .ahead_readers = 2, .adopt = true } };
    var sms: [arms.len]Small = undefined;
    var opened: usize = 0;
    defer for (sms[0..opened]) |*sm| sm.close();
    for (arms, 0..) |o, ai| {
        var nb: [32]u8 = undefined;
        sms[ai] = try Small.openWith(try std.fmt.bufPrint(&nb, "readers{d}", .{ai}), 1 << 20, o);
        opened += 1;
        const s = sms[ai].s;
        try testing.expectEqual(o.readers, @as(u32, @intCast(s.threads.len)));
        const first = [_]Segment{.{ .ids = &ids, .history = &.{} }};
        const next = [_]Segment{.{ .ids = &more, .history = &ids }};
        const b1 = try s.prefetch(&first);
        try testing.expect(try s.readAhead(&next, b1));
        try expectRows(s, b1, &first);
        s.finish(b1);
        // An adopted read-ahead's reads not yet started become the forward's own (`Batch.urgent`), so the bound is
        // seen only on reads done before the adoption: wait for them all, or the next forward can take every one
        // before a reader starts and `ahead_busy_max` stays 0.
        waitAheadReads(s);
        const b2 = try s.prefetch(&next);
        try expectRows(s, b2, &next);
        s.finish(b2);
        try testing.expect(s.stats().ahead_rows > 0);
        try testing.expect(s.ahead_busy_max >= 1 and s.ahead_busy_max <= o.ahead_readers);
        try testing.expect(s.own_busy_max <= o.readers);
        if (ai > 0) try expectSameLru(sms[0].s, s);
    }
}

test "hy4f engram store: the radix sort orders keys as std.mem.sort does; a skipped pass is caught" {
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const lens = [_]usize{ 0, 1, 2, 3, 255, 256, 257, 1000, 57344 };
    for (lens) |n| for (0..2) |shape| {
        const keys = try testing.allocator.alloc(u64, n);
        defer testing.allocator.free(keys);
        const want = try testing.allocator.alloc(u64, n);
        defer testing.allocator.free(want);
        const tmp = try testing.allocator.alloc(u64, n);
        defer testing.allocator.free(tmp);
        // the coalescing's keys (a table row, then a unique position), or any 64-bit keys
        for (keys, 0..) |*k, p| k.* = if (shape == 0) (@as(u64, r.uintLessThan(u32, 165_000_000)) << 32) | p else r.int(u64);
        @memcpy(want, keys);
        std.mem.sort(u64, want, {}, std.sort.asc(u64));
        sortKeys(keys, tmp);
        try testing.expectEqualSlices(u64, want, keys);
    };
    // red: the last needed pass skipped leaves the keys out of order
    var keys: [1000]u64 = undefined;
    var tmp: [1000]u64 = undefined;
    for (&keys, 0..) |*k, p| k.* = (@as(u64, r.uintLessThan(u32, 165_000_000)) << 32) | p;
    fault = .radix_short;
    sortKeys(&keys, &tmp);
    fault = .none;
    try testing.expect(!std.sort.isSorted(u64, &keys, {}, std.sort.asc(u64)));
}

test "hy4f engram store: a forward's rows per layer are the distinct rows its hash names, ascending (the radix sort and the layer-first queue change no row and no order)" {
    var sm = try Small.open("uniq", 1 << 20);
    defer sm.close();
    const s = sm.s;
    var ids: [40]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 3 + i / 4) % 10);
    const hist = [_]u32{ 5, 2 };
    const segs = [_]Segment{.{ .ids = &ids, .history = &hist }};
    const b = try s.prefetch(&segs);
    defer s.finish(b);
    try expectRows(s, b, &segs);
    var comp: [42]u32 = undefined;
    for (hist, 0..) |t, i| comp[i] = s.tmap.of(t);
    for (ids, 0..) |t, i| comp[2 + i] = s.tmap.of(t);
    var all: [40 * 2 * 4]u32 = undefined;
    s.hash.rows(comp[0..2], comp[2..], &all);
    for (0..2) |l| {
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(testing.allocator);
        for (0..40) |i| try want.appendSlice(testing.allocator, all[(i * 2 + l) * 4 ..][0..4]);
        std.mem.sort(u32, want.items, {}, std.sort.asc(u32));
        var k: usize = 0;
        for (want.items) |x| if (k == 0 or want.items[k - 1] != x) {
            want.items[k] = x;
            k += 1;
        };
        try testing.expectEqualSlices(u32, want.items[0..k], b.layers[l].uniq);
    }
}

fn sleepMs(ms: u64) void {
    const ts: std.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * 1_000_000) };
    _ = std.c.nanosleep(&ts, null);
}

/// The active window of the keep-warm tests' stores: longer than any of their waits, so no CPU load closes it before
/// the test does (`closeWarmWindow`).
const warm_test_active_ms: u32 = 600_000;

/// Waits until `s` has done `n` keep-warm reads. Its stores' window stays open, so the bound (60000 polls of 1 ms, a
/// minute or more) only stops a warm thread that never reads.
fn waitWarm(s: *Store, n: u64) !void {
    var i: usize = 0;
    while (s.warmReads() < n) : (i += 1) {
        if (i == 60_000) return error.TestNoWarmRead;
        sleepMs(1);
    }
}

/// Waits until `s`'s warm thread has parked more than `parks` times. The bound (as `waitWarm`'s) only stops a warm
/// thread that never parks.
fn waitParked(s: *Store, parks: u64) !void {
    var i: usize = 0;
    while (true) : (i += 1) {
        s.lock.lock();
        const parked = s.warm_parks > parks;
        s.lock.unlock();
        if (parked) return;
        if (i == 60_000) return error.TestWarmNotParked;
        sleepMs(1);
    }
}

/// Ends `s`'s active window now (its last forward moved back by the window, so the warm thread's own test finds the
/// window passed) and waits until the warm thread parks; then wakes it with no forward and waits until it parks again.
/// Returns the keep-warm reads done past the window's end (at most the one it had begun); a read after it parked is
/// an error.
fn closeWarmWindow(s: *Store) !u64 {
    s.lock.lock();
    s.last_fwd_ns -= @as(i128, s.warm_active_ns);
    const reads = s.warm_reads;
    const parks = s.warm_parks;
    broadcast(&s.wcond);
    s.lock.unlock();
    try waitParked(s, parks);
    s.lock.lock();
    const parked = s.warm_reads;
    const again = s.warm_parks;
    broadcast(&s.wcond);
    s.lock.unlock();
    try waitParked(s, again);
    if (s.warmReads() != parked) return error.TestWarmReadPastWindow;
    return parked - reads;
}

test "hy4f engram store: keep-warm: rows read while the store idles after a forward, none into a batch or the LRU (the forwards' rows, counts, preads and LRU those of the store without it); none past the active window; a warm read written into the LRU is caught" {
    var ids: [48]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5) % 9);
    const segs = [_]Segment{.{ .ids = &ids, .history = &.{} }};
    var off = try Small.open("warm-off", 1 << 20);
    defer off.close();
    var on = try Small.openWith("warm-on", 1 << 20, .{ .readers = 4, .ahead_readers = 4, .warm_us = 200, .warm_active_ms = warm_test_active_ms });
    defer on.close();
    try testing.expect(on.s.warm != null and off.s.warm == null);
    // two forwards of the same segment (the second all hits), the warm thread reading while the store idles after each
    var warm: u64 = 0;
    for (0..2) |_| {
        for ([_]*Store{ off.s, on.s }) |s| {
            const b = try s.prefetch(&segs);
            try expectRows(s, b, &segs);
            s.finish(b);
        }
        try waitWarm(on.s, warm + 3);
        warm = on.s.warmReads();
    }
    try testing.expectEqual(@as(u64, 0), off.s.warmReads());
    const so = off.s.stats();
    const sn = on.s.stats();
    inline for (.{ "forwards", "tokens", "lookups", "hits", "misses", "coalesced", "swap_ins", "evictions", "bytes_read" }) |f| {
        try testing.expectEqual(@field(so, f), @field(sn, f));
    }
    for (0..2) |l| try testing.expectEqual(off.s.preadsOf(l), on.s.preadsOf(l));
    try expectSameLru(off.s, on.s);
    // past the active window the warm thread parks (and reads no more until a forward): at most the read it had begun
    // lands after the window's end
    try testing.expect(try closeWarmWindow(on.s) <= 1);
    // red: a warm read written into the LRU (every slot) serves wrong rows to the next forward
    var red = try Small.openWith("warm-red", 1 << 20, .{ .readers = 4, .ahead_readers = 4, .warm_us = 200, .warm_active_ms = warm_test_active_ms });
    defer red.close();
    {
        const b = try red.s.prefetch(&segs);
        try expectRows(red.s, b, &segs);
        red.s.finish(b);
    }
    fault = .warm_clobber;
    const clobbered = waitWarm(red.s, red.s.warmReads() + 1);
    fault = .none;
    try clobbered;
    const b = try red.s.prefetch(&segs);
    defer red.s.finish(b);
    try testing.expect(try rowsOff(red.s, b, &segs) > 0);
}

test "hy4f engram store: red check, a neighbouring row is not the row" {
    var sm = try Small.open("red", 1 << 20);
    defer sm.close();
    const s = sm.s;
    const segs = [_]Segment{.{ .ids = &.{ 1, 2, 3, 4 }, .history = &.{} }};
    const b = try s.prefetch(&segs);
    defer s.finish(b);
    try s.wait(b, 0);
    const lr = &b.layers[0];
    var differs = false;
    for (lr.uniq, 0..) |row, u| {
        differs = differs or !std.mem.eql(u16, &Fixture.row(0, row + 1), &table_mod.wordsOf(lr.rows[u * row_bytes ..][0..row_bytes]));
    }
    try testing.expect(differs);
}

test "hy4f engram store: the pool's form and the log line" {
    const d: Options = .{};
    try testing.expectEqual(@as(u32, pool_threads), d.readers);
    try testing.expectEqual(@as(u32, pool_threads), d.ahead_readers);
    var buf: [512]u8 = undefined;
    const line = logLine(&buf, .{ .tokens = 3, .lookups = 10, .hits = 4, .misses = 6, .swap_ins = 6, .bytes_read = 600, .read_ns = 1_500_000 }, .{ .lookups = 30, .hits = 9 }, 7, 100, 256);
    try testing.expect(std.mem.startsWith(u8, line, "[hy4f-engram] tokens=3 lookups=10 hits=4 misses=6 coalesced=0 swap_ins=6 evictions=0 bytes_read=600 read_ms=1.500 wait_ms=0.000 lru_rows=7/100 lru_mb=256 total_lookups=30 total_hits=9 "));
}
