//! Engram rows kept across a conversation's turns in one LRU over the tables (keyed by table and id), and a decode read's
//! misses read at high parallelism: it takes every id the LRU holds and reads the others on a pool of `pool_threads`
//! threads, each read (a repacked table's record, else a row's codes or its scales) a work item, then puts them in. Each
//! rank reads its own rows into its own LRU. Exact: a row's bytes are the table's whichever way they come.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/engram_decode.zig at 60ae12c3 (trimmed).

const std = @import("std");
const builtin = @import("builtin");

/// This file's process state.
const State = struct {
    lru: Lru = .{},
    mutex: Lock = .{},
    pool: Pool = .{},
};
pub const shared_state = @import("../../cell.zig").Cell(State, .{});
pub inline fn ps() *State {
    return shared_state.get();
}
/// The LRU's bytes, its index included, which the load bills (`residentDiskBytes`).
pub const lru_bytes: u64 = 256 << 20;
/// The decode reads' pool (the caller reads beside it).
pub const pool_threads = 64;

/// A pthread mutex: the LRU's users are the prefetch threads, GCD workers and the model's thread, with no `Io` among them.
/// None on Windows, which opens no Engram table (`engram.Table.openFor`).
const Lock = struct {
    m: if (windows) struct {} else std.c.pthread_mutex_t = .{},
    const windows = builtin.os.tag == .windows;
    fn lock(l: *Lock) void {
        if (comptime !windows) _ = std.c.pthread_mutex_lock(&l.m);
    }
    fn unlock(l: *Lock) void {
        if (comptime !windows) _ = std.c.pthread_mutex_unlock(&l.m);
    }
};

const alloc = std.heap.c_allocator;
const nil: u32 = std.math.maxInt(u32);

/// The LRU: `cap` slots of a row each (codes, scales, biases: `wlen + slen + blen` B, the geometry of the first table it
/// serves; a table of another geometry is read as before), found by key through chained buckets, ordered by use in a
/// list (head: the most recent). Its arrays come to at most `lru_bytes`.
const Lru = struct {
    ready: bool = false,
    wlen: usize = 0,
    slen: usize = 0,
    blen: usize = 0,
    row: usize = 0,
    cap: u32 = 0,
    used: u32 = 0,
    keys: []u64 = &.{},
    data: []u8 = &.{},
    hnext: []u32 = &.{},
    prev: []u32 = &.{},
    next: []u32 = &.{},
    buckets: []u32 = &.{},
    shift: u6 = 0,
    head: u32 = nil,
    tail: u32 = nil,

    /// The arrays for `budget` B at this geometry: `cap` rows of `row + 20` B and a bucket for each (rounded up to a
    /// power of two: at most 8 B a row more). False (nothing kept) where they cannot be had.
    fn init(l: *Lru, budget: u64, wlen: usize, slen: usize, blen: usize) bool {
        const row = wlen + slen + blen;
        const n64 = budget / (row + 28);
        if (row == 0 or n64 < 2) return false;
        const n: u32 = @intCast(@min(n64, nil - 1));
        var nb: u64 = 2;
        var bits: u6 = 1;
        while (nb < n) {
            nb <<= 1;
            bits += 1;
        }
        l.* = .{ .wlen = wlen, .slen = slen, .blen = blen, .row = row, .cap = n, .shift = @intCast(64 - @as(u7, bits)) };
        l.keys = alloc.alloc(u64, n) catch return l.drop();
        l.data = alloc.alloc(u8, @as(usize, n) * row) catch return l.drop();
        l.hnext = alloc.alloc(u32, n) catch return l.drop();
        l.prev = alloc.alloc(u32, n) catch return l.drop();
        l.next = alloc.alloc(u32, n) catch return l.drop();
        l.buckets = alloc.alloc(u32, @intCast(nb)) catch return l.drop();
        @memset(l.buckets, nil);
        l.ready = true;
        return true;
    }

    /// Everything let go of; false.
    fn drop(l: *Lru) bool {
        alloc.free(l.keys);
        alloc.free(l.data);
        alloc.free(l.hnext);
        alloc.free(l.prev);
        alloc.free(l.next);
        alloc.free(l.buckets);
        l.* = .{};
        return false;
    }

    fn fits(l: *const Lru, wlen: usize, slen: usize, blen: usize) bool {
        return l.ready and l.wlen == wlen and l.slen == slen and l.blen == blen;
    }

    fn bucketOf(l: *const Lru, key: u64) usize {
        return @intCast((key *% 0x9E3779B97F4A7C15) >> l.shift);
    }

    fn find(l: *const Lru, key: u64) ?u32 {
        var s = l.buckets[l.bucketOf(key)];
        while (s != nil) : (s = l.hnext[s]) {
            if (l.keys[s] == key) return s;
        }
        return null;
    }

    fn unlinkList(l: *Lru, s: u32) void {
        const p = l.prev[s];
        const n = l.next[s];
        if (p != nil) l.next[p] = n else l.head = n;
        if (n != nil) l.prev[n] = p else l.tail = p;
    }

    fn pushFront(l: *Lru, s: u32) void {
        l.prev[s] = nil;
        l.next[s] = l.head;
        if (l.head != nil) l.prev[l.head] = s;
        l.head = s;
        if (l.tail == nil) l.tail = s;
    }

    fn touch(l: *Lru, s: u32) void {
        if (l.head == s) return;
        l.unlinkList(s);
        l.pushFront(s);
    }

    fn unlinkHash(l: *Lru, s: u32) void {
        const bk = l.bucketOf(l.keys[s]);
        var p: u32 = nil;
        var x = l.buckets[bk];
        while (x != nil and x != s) : (x = l.hnext[x]) p = x;
        if (x == nil) return;
        if (p == nil) l.buckets[bk] = l.hnext[s] else l.hnext[p] = l.hnext[s];
    }

    /// Row `key`'s bytes in: an id already held only made the most recent (its bytes are the table's either way), a new
    /// one in a free slot or the least recently used one's.
    fn put(l: *Lru, key: u64, w: []const u8, s: []const u8, b: []const u8) void {
        if (l.find(key)) |x| {
            l.touch(x);
            return;
        }
        var x: u32 = undefined;
        if (l.used < l.cap) {
            x = l.used;
            l.used += 1;
        } else {
            x = l.tail;
            l.unlinkList(x);
            l.unlinkHash(x);
        }
        l.keys[x] = key;
        const bk = l.bucketOf(key);
        l.hnext[x] = l.buckets[bk];
        l.buckets[bk] = x;
        l.pushFront(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(d[0..l.wlen], w);
        @memcpy(d[l.wlen..][0..l.slen], s);
        @memcpy(d[l.wlen + l.slen ..][0..l.blen], b);
    }

    /// Row `key`'s bytes copied out when held (it made the most recent).
    fn get(l: *Lru, key: u64, w: []u8, s: []u8, b: []u8) bool {
        const x = l.find(key) orelse return false;
        l.touch(x);
        const d = l.data[@as(usize, x) * l.row ..][0..l.row];
        @memcpy(w, d[0..l.wlen]);
        @memcpy(s, d[l.wlen..][0..l.slen]);
        @memcpy(b, d[l.wlen + l.slen ..][0..l.blen]);
        return true;
    }
};

fn keyOf(fd: c_int, id: u32) u64 {
    return (@as(u64, @as(u32, @bitCast(fd))) << 32) | id;
}

/// The LRU at this geometry: made at its first use (`lru_bytes`), null where it serves another geometry or cannot be
/// had. Under the mutex.
fn lruFor(wlen: usize, slen: usize, blen: usize) ?*Lru {
    if (!ps().lru.ready and !ps().lru.init(lru_bytes, wlen, slen, blen)) return null;
    return if (ps().lru.fits(wlen, slen, blen)) &ps().lru else null;
}

/// A decode read of table `fd`'s `ids`: each one the LRU holds copied into its place in `w`, `s` and `b` (rows of `wlen`,
/// `slen`, `blen` B), `held` saying which; the count held.
pub fn take(fd: c_int, ids: []const u32, wlen: usize, slen: usize, blen: usize, w: []u8, s: []u8, b: []u8, held: []bool) usize {
    @memset(held, false);
    ps().mutex.lock();
    defer ps().mutex.unlock();
    const l = lruFor(wlen, slen, blen) orelse return 0;
    var n: usize = 0;
    for (ids, 0..) |id, i| {
        if (!l.get(keyOf(fd, id), w[i * wlen ..][0..wlen], s[i * slen ..][0..slen], b[i * blen ..][0..blen])) continue;
        held[i] = true;
        n += 1;
    }
    return n;
}

/// The rows a decode read read (those `held` does not mark) into the LRU.
pub fn putMisses(fd: c_int, ids: []const u32, held: []const bool, wlen: usize, slen: usize, blen: usize, w: []const u8, s: []const u8, b: []const u8) void {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    const l = lruFor(wlen, slen, blen) orelse return;
    for (ids, 0..) |id, i| {
        if (i < held.len and held[i]) continue;
        l.put(keyOf(fd, id), w[i * wlen ..][0..wlen], s[i * slen ..][0..slen], b[i * blen ..][0..blen]);
    }
}

// ── the decode reads' pool ──

/// One parallel job: `f(ctx, i)` for each `i` below `n`, claimed one at a time.
const Job = struct {
    ctx: *const anyopaque,
    f: *const fn (ctx: *const anyopaque, i: usize) void,
    n: usize,
    claim: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),

    fn drain(j: *Job) void {
        while (true) {
            const i = j.claim.fetchAdd(1, .monotonic);
            if (i >= j.n) return;
            j.f(j.ctx, i);
            _ = j.done.fetchAdd(1, .release);
        }
    }
};

/// `pool_threads` threads parked on a GCD semaphore; the job they help with (`current`, on its caller's stack), and how
/// many of them are looking at it (the caller lets it go only when none is).
const Pool = struct {
    started: bool = false,
    width: usize = 0,
    wake: ?*anyopaque = null,
    current: std.atomic.Value(?*Job) = .init(null),
    inside: std.atomic.Value(u32) = .init(0),
    gate: Lock = .{},
};

const dispatch_time_forever: u64 = std.math.maxInt(u64);
extern "c" fn dispatch_semaphore_create(value: isize) ?*anyopaque;
extern "c" fn dispatch_semaphore_wait(dsema: ?*anyopaque, timeout: u64) isize;
extern "c" fn dispatch_semaphore_signal(dsema: ?*anyopaque) isize;

fn worker() void {
    while (true) {
        _ = dispatch_semaphore_wait(ps().pool.wake, dispatch_time_forever);
        _ = ps().pool.inside.fetchAdd(1, .seq_cst);
        if (ps().pool.current.load(.seq_cst)) |j| j.drain();
        _ = ps().pool.inside.fetchSub(1, .seq_cst);
    }
}

/// The pool's threads, at its first job (as many as start; none: the caller reads alone). Under `pool.gate`.
fn startPool() void {
    ps().pool.started = true;
    if (comptime !builtin.os.tag.isDarwin()) return;
    ps().pool.wake = dispatch_semaphore_create(0) orelse return;
    for (0..pool_threads) |_| {
        const t = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, worker, .{}) catch break;
        t.detach();
        ps().pool.width += 1;
    }
}

/// `f(ctx, i)` for every `i` below `n`, on up to `helpers` of the pool's threads and the caller's; returns when all are
/// done. One job at a time.
pub fn parallel(ctx: *const anyopaque, n: usize, helpers: usize, f: *const fn (ctx: *const anyopaque, i: usize) void) void {
    if (n == 0) return;
    ps().pool.gate.lock();
    defer ps().pool.gate.unlock();
    if (!ps().pool.started) startPool();
    var job: Job = .{ .ctx = ctx, .f = f, .n = n };
    const lim = @min(ps().pool.width, helpers);
    const k = if (comptime builtin.os.tag.isDarwin()) @min(n - 1, lim) else 0;
    if (k > 0) {
        ps().pool.current.store(&job, .seq_cst);
        for (0..k) |_| _ = dispatch_semaphore_signal(ps().pool.wake);
    }
    job.drain();
    while (job.done.load(.acquire) < n) std.atomic.spinLoopHint();
    if (k > 0) {
        ps().pool.current.store(null, .seq_cst);
        while (ps().pool.inside.load(.seq_cst) != 0) std.atomic.spinLoopHint();
    }
}

/// At a table's close: the LRU let go of (the next load makes a new one; a later table may take the same descriptor).
pub fn forget() void {
    ps().mutex.lock();
    defer ps().mutex.unlock();
    if (ps().lru.ready) _ = ps().lru.drop();
}
