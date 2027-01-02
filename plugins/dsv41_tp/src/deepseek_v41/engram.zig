//! DeepSeek-V4.1 Engram: the n-gram hash of DeepSeek's `inference/engram.py`,
//! the on-disk tables it indexes, and the gated add into the residual stream.
//! The codes stay on disk. A split MXFP8 table can keep its scales in RAM for prompt reads.
//! copied_from: mlx-serve src/plugins/deepseek_v41/engram.zig at 60ae12c3 (trimmed).
const std = @import("std");
const trial = @import("trial.zig");
const builtin = @import("builtin");
const round_gaps = @import("round_gaps.zig");
const row_steps = @import("row_steps.zig");
const log = @import("mlx_serve").log;
const crt = @import("mlx_serve").util.crt;
const system = @import("mlx_serve").system;
const table_back = @import("table_back.zig");
const mlx = @import("mlx_serve").mlx;
const Shard = shard_mod.Shard;
const Config = @import("config.zig").Config;
const shard_mod = @import("mlx_serve").weights.shard;
const table_files = @import("../engram_table.zig");
const QuantMode = @import("mlx_serve").quant.params.QuantMode;
const eg_read = @import("prompt/engram_read.zig");
const edir = @import("prompt/engram_direct.zig");
const edec = @import("decode/engram_decode.zig");
const held_rows = @import("prompt/held_rows.zig");

pub const Positions = [2][2]usize;

pub const MAX_LAYERS = 4;
pub const MAX_NGRAM = 8;
pub const MAX_HEADS = 16;
pub const MAX_COLS = (MAX_NGRAM - 1) * MAX_HEADS;

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64
/// (XSL-RR), and `integers()`'s Lemire draw. The hash multipliers come from it;
/// any other generator rehashes the whole table.
pub const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    pub fn init(seed: u32) NumpyRng {
        const INIT_A: u32 = 0x43b0d7e5;
        const MULT_A: u32 = 0x931e8875;
        const INIT_B: u32 = 0x8b51f9dd;
        const MULT_B: u32 = 0x58f38ded;
        const hashmix = struct {
            fn f(value: u32, hash_const: *u32) u32 {
                var v = value ^ hash_const.*;
                hash_const.* *%= MULT_A;
                v *%= hash_const.*;
                return v ^ (v >> 16);
            }
        }.f;
        const mix = struct {
            fn f(x: u32, y: u32) u32 {
                const r = 0xca01f9dd *% x -% 0x4973f715 *% y;
                return r ^ (r >> 16);
            }
        }.f;
        var pool: [4]u32 = undefined;
        var hc = INIT_A;
        for (&pool, 0..) |*p, i| p.* = hashmix(if (i == 0) seed else 0, &hc);
        for (0..4) |src| for (0..4) |dst| {
            if (src != dst) pool[dst] = mix(pool[dst], hashmix(pool[src], &hc));
        };
        var words: [8]u32 = undefined;
        var hb = INIT_B;
        for (&words, 0..) |*w, i| {
            var v = pool[i % 4] ^ hb;
            hb *%= MULT_B;
            v *%= hb;
            w.* = v ^ (v >> 16);
        }
        var u: [4]u64 = undefined;
        for (&u, 0..) |*x, k| x.* = @as(u64, words[2 * k]) | (@as(u64, words[2 * k + 1]) << 32);
        var r: NumpyRng = .{ .state = 0, .inc = ((@as(u128, u[2]) << 64 | u[3]) << 1) | 1 };
        r.step();
        r.state +%= @as(u128, u[0]) << 64 | u[1];
        r.step();
        return r;
    }

    fn step(self: *NumpyRng) void {
        self.state = self.state *% MULT +% self.inc;
    }

    fn next64(self: *NumpyRng) u64 {
        self.step();
        const x: u64 = @truncate((self.state >> 64) ^ self.state);
        return std.math.rotr(u64, x, @as(u32, @truncate(self.state >> 122)));
    }

    /// A draw in [0, n): numpy's 64-bit Lemire arm, the one `integers` takes
    /// for any range wider than 32 bits.
    pub fn below(self: *NumpyRng, n: u64) u64 {
        std.debug.assert(n > 1 << 32);
        var m: u128 = @as(u128, self.next64()) * n;
        var leftover: u64 = @truncate(m);
        if (leftover < n) {
            const threshold = (std.math.maxInt(u64) - (n - 1)) % n;
            while (leftover < threshold) {
                m = @as(u128, self.next64()) * n;
                leftover = @truncate(m);
            }
        }
        return @intCast(m >> 64);
    }
};

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var i: u64 = 3;
    while (i * i <= n) : (i += 2) {
        if (n % i == 0) return false;
    }
    return true;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime
/// bucket per (n-gram size, head), and each bucket's first row.
pub const Hash = struct {
    /// The compressed id of a token that takes no part in an n-gram (an image span's): every n-gram
    /// reaching back to or past it hashes as all-pad, as the release's `engram_hash` blocks them.
    pub const DEAD: u32 = std.math.maxInt(u32);

    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    pad: u32,
    mult: [MAX_LAYERS][MAX_NGRAM]u64 = @splat(@splat(0)),
    primes: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    offsets: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),

    /// `pad` is the compressed id of the config's pad token. Refuses a config
    /// whose prime buckets do not add up to its declared table rows.
    pub fn init(cfg: *const Config, pad: u32) !Hash {
        const n_layers = cfg.dsv41_n_engram_layers;
        var h: Hash = .{ .n_layers = n_layers, .max_ngram = cfg.dsv41_engram_max_ngram, .heads = cfg.dsv41_engram_n_heads, .pad = pad };
        if (n_layers > MAX_LAYERS or h.max_ngram < 2 or h.max_ngram > MAX_NGRAM or h.heads == 0 or h.heads > MAX_HEADS) return error.EngramGeometry;
        const bound = (@as(u64, std.math.maxInt(i64)) / cfg.dsv41_engram_compressed_vocab) / 2;
        if (bound <= 1 << 32) return error.EngramGeometry;
        var p = cfg.dsv41_engram_vocab_size - 1;
        for (0..n_layers) |l| {
            var rng = NumpyRng.init(10007 * @as(u32, cfg.dsv41_engram_layers[l]));
            for (0..h.max_ngram) |k| h.mult[l][k] = rng.below(bound) * 2 + 1;
            var off: u64 = 0;
            for (0..h.cols()) |c| {
                p += 1;
                while (!isPrime(p)) p += 1;
                h.primes[l][c] = p;
                h.offsets[l][c] = off;
                off += p;
            }
            if (off != cfg.dsv41_engram_rows[l]) return error.EngramTableRows;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    /// Row ids of the n-grams ending at each of `ids`, which follow `hist` (the
    /// request's earlier compressed ids). `out` is `[ids.len][n_layers][cols]`.
    /// Look-back stops at the sequence start, where the slots read `pad`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * self.n_layers * nc);
        for (ids, 0..) |_, i| {
            const pos = hist.len + i;
            var toks: [MAX_NGRAM]u64 = undefined;
            var blocked = false;
            for (0..self.max_ngram) |s| {
                const t: u32 = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
                blocked = blocked or t == DEAD;
                toks[s] = if (blocked) self.pad else t;
            }
            for (0..self.n_layers) |l| {
                const dst = out[(i * self.n_layers + l) * nc ..][0..nc];
                var rolling = toks[0] *% self.mult[l][0];
                for (1..self.max_ngram) |k| {
                    rolling ^= toks[k] *% self.mult[l][k];
                    for (0..self.heads) |hd| {
                        const c = (k - 1) * self.heads + hd;
                        dst[c] = @intCast(rolling % self.primes[l][c] + self.offsets[l][c]);
                    }
                }
            }
        }
    }
};

/// Token id to compressed id: raw little-endian u32s (`engram-token-map.u32`,
/// the repack), a JSON list (`engram_token_map.json`, pipenetwork packs), or,
/// for a pack that ships none (oMLX's), the one DeepSeek's `engram.py` derives
/// from V4.1's tokenizer.
pub fn loadTokenMap(gpa: std.mem.Allocator, dir_path: []const u8, vocab: u32, compressed: u32) ![]u32 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    const map = try gpa.alloc(u32, vocab);
    errdefer gpa.free(map);
    if (dir.readFileAlloc(io, "engram-token-map.u32", gpa, .limited(64 << 20))) |raw| {
        defer gpa.free(raw);
        if (raw.len != @as(usize, vocab) * 4) return error.EngramTokenMap;
        for (map, 0..) |*v, i| v.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    } else |_| {
        if (dir.readFileAlloc(io, "engram_token_map.json", gpa, .limited(64 << 20))) |raw| {
            defer gpa.free(raw);
            const parsed = std.json.parseFromSlice([]const u32, gpa, raw, .{}) catch return error.EngramTokenMap;
            defer parsed.deinit();
            if (parsed.value.len != vocab) return error.EngramTokenMap;
            @memcpy(map, parsed.value);
        } else |_| {
            unpackTokenMap(map, v41_token_map) catch return error.EngramTokenMapMissing;
            if (std.mem.max(u32, map) + 1 != compressed) return error.EngramTokenMapMissing;
        }
    }
    var hi: u32 = 0;
    for (map) |v| hi = @max(hi, v);
    // Every multiplier derives from the compressed vocab: a map built for
    // another tokenizer would silently rehash the whole table.
    if (hi + 1 != compressed) return error.EngramTokenMap;
    return map;
}

/// V4.1's map: one bit per token id, set where
/// the token opens the next compressed id, then every other token's id as a u32.
const v41_token_map = @embedFile("../fixtures/dsv41_engram_token_map.bin");

fn unpackTokenMap(map: []u32, raw: []const u8) !void {
    const bits = (map.len + 7) / 8;
    if (raw.len < bits) return error.EngramTokenMap;
    var next: u32 = 0;
    var at = bits;
    for (map, 0..) |*v, t| {
        if ((raw[t / 8] >> @intCast(t % 8)) & 1 != 0) {
            v.* = next;
            next += 1;
        } else {
            if (at + 4 > raw.len) return error.EngramTokenMap;
            v.* = std.mem.readInt(u32, raw[at..][0..4], .little);
            at += 4;
        }
    }
    if (at != raw.len) return error.EngramTokenMap;
}

/// One layer's table, read per lookup from disk: the repack's flat mxfp8
/// records (code bytes, then one e8m0 scale per 32), or an MLX affine
/// table inside a safetensors shard (weight / scales / biases tensors).
pub const Table = struct {
    split: ?Shard = null,
    /// Global interval stored on disk, null for a whole table (including a whole file on a split rank).
    file_rows: ?[2]u64 = null,
    fd: c_int,
    rows: u64,
    head_dim: u32,
    mode: QuantMode,
    bits: u32,
    group_size: u32,
    w_off: u64,
    w_stride: u64,
    wlen: usize,
    s_off: u64,
    s_stride: u64,
    slen: usize,
    b_off: u64 = 0,
    /// The table sits in a shard the server's preflight bills, so `shardBytes` takes it back out.
    in_shards: bool = false,
    /// The codes' own descriptor, which reads past the page cache (`openCodes`); -1: none.
    cfd: c_int = -1,
    /// Set while the page cache has no room for the codes (`pastCache`): they are read through `cfd`.
    past_cache: std.atomic.Value(bool) = .init(false),
    /// The thread that brings the codes into the page cache (`holdCodes`), and whether they were all read.
    holder: ?std.Thread = null,
    hold_stop: std.atomic.Value(bool) = .init(false),
    held: std.atomic.Value(bool) = .init(false),
    scales: []const u8 = &.{},
    /// The first table's optional pageable view, owned from load until all readers join at unload.
    first_mapping: ?eg_read.Mapping = null,
    pages: table_back.Pages = .{},

    pub fn range(self: *const Table) [2]u64 {
        const tp = self.split orelse return .{ 0, self.rows };
        return table_files.rowRange(tp, self.rows);
    }

    fn fileRow(self: *const Table, row: u64) u64 {
        return row - (if (self.file_rows) |bounds| bounds[0] else 0);
    }

    fn codesAt(self: *const Table, row: u64) u64 {
        return self.w_off + self.fileRow(row) * self.w_stride;
    }

    fn scalesAt(self: *const Table, row: u64) u64 {
        return self.s_off + self.fileRow(row) * self.s_stride;
    }

    fn biasesAt(self: *const Table, row: u64) u64 {
        return self.b_off + self.fileRow(row) * self.s_stride;
    }

    pub fn owns(self: *const Table, row: u64) bool {
        const lo, const hi = self.range();
        return row >= lo and row < hi;
    }

    pub fn mapFirstCodes(self: *Table) void {
        if (self.first_mapping == null)
            self.first_mapping = eg_read.Mapping.open(self.fd, @intCast(fileSize(self.fd)));
    }

    /// A second descriptor for the codes of a resident pack's table, read past the page cache while `pastCache` says
    /// so; the scales stay on `fd`. A row's codes sit in a table far larger than memory and are seldom read twice,
    /// its scales a page of a few thousand that every chunk reads again: with no memory to spare the cache evicted
    /// the scales to hold the codes, and every row cost two reads.
    pub fn openCodes(self: *Table) void {
        if (comptime !builtin.os.tag.isDarwin()) return;
        if (self.records() or self.cfd >= 0) return;
        var path: [std.c.PATH_MAX]u8 = undefined;
        if (std.c.fcntl(self.fd, std.c.F.GETPATH, &path) == -1) return;
        const fd = crt.openRead(@ptrCast(&path));
        if (fd < 0) return;
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
        edir.register(fd);
        self.cfd = fd;
    }

    pub fn pastCache(self: *Table, on: bool) void {
        self.past_cache.store(on and self.cfd >= 0, .release);
    }

    /// Reads this rank's codes in file order on a thread of its own, so that the page cache holds them. The cache keeps
    /// them only while nothing else needs the memory. `self` must not move until `close`.
    pub fn holdCodes(self: *Table) void {
        if (comptime builtin.os.tag == .windows) return;
        if (self.holder != null) return;
        _ = table_back.asked();
        table_back.resetRequest();
        self.holder = std.Thread.spawn(.{}, holdAndWatch, .{self}) catch null;
    }

    fn holdAndWatch(self: *Table) void {
        self.readCodesThrough();
        if (self.held.load(.acquire)) self.watchCodes();
    }

    /// The initial pass releases its buffer before the watcher starts.
    fn readCodesThrough(self: *Table) void {
        const buf = std.heap.page_allocator.alloc(u8, 8 << 20) catch return;
        defer std.heap.page_allocator.free(buf);
        const start = crt.monotonicMs();
        const lo, const hi = self.range();
        var at = self.codesAt(lo);
        const end = at + (hi - lo) * self.w_stride;
        while (at < end) {
            if (self.hold_stop.load(.acquire)) return;
            const n: usize = @intCast(@min(buf.len, end - at));
            const got = crt.pread(self.fd, buf.ptr, n, @intCast(at));
            if (got <= 0) return log.warn("[dsv41-engram] the first table's codes could not be read ahead: they are read as prompts need them\n", .{});
            at += @intCast(got);
        }
        self.held.store(true, .release);
        log.info("[dsv41-engram] first table in the page cache: {d} MB in {d} ms\n", .{ (hi - lo) * self.w_stride / 1_000_000, crt.monotonicMs() - start });
    }

    /// Stays until `close`: when a reader found rows gone, what the page cache lost of the codes is read again (table_back.zig).
    fn watchCodes(self: *Table) void {
        var pause = table_back.least_ms;
        var looked: ?i64 = null;
        var scanned: ?i64 = null;
        while (!self.hold_stop.load(.acquire)) {
            crt.sleepMs(if (self.pages.at == 0) 100 else 1);
            if (self.hold_stop.load(.acquire)) return;
            const now = crt.monotonicMs();
            if (self.first_mapping) |codes| {
                if (table_back.scanDue(scanned, now, self.pages.at != 0)) {
                    const lo, const hi = self.range();
                    if (self.pages.step(self.fd, codes, self.codesAt(lo), self.codesAt(hi)) catch true) scanned = now;
                }
            }
            if (looked) |at| if (now - at < pause) continue;
            if (!table_back.asked()) continue;
            if (looked) |at| pause = table_back.pause(pause, now - at);
            looked = now;
            const total = system.getTotalMemBytes();
            const back = self.bringBack(total) orelse continue;
            // What readers found while the pages came back is settled with them.
            _ = table_back.asked();
            log.info("[dsv41-engram] first table: {d} MB gone from the page cache, {d} MB read again{s} in {d} ms; {d} of {d} MB of RAM in use without files\n", .{
                back.gone / 1_000_000, back.read / 1_000_000, if (back.short) ", then no room" else "", crt.monotonicMs() - now, system.getNonFileMemBytes() / 1_000_000, total / 1_000_000,
            });
        }
    }

    const Back = struct { gone: u64 = 0, read: u64 = 0, short: bool = false };
    /// The most one call reads: a round that starts meanwhile waits for no more than that beside its own reads.
    const back_block = 2 << 20;

    /// Asks the kernel block by block which pages of this rank's codes the page cache holds and reads the others, runs of them with up to three held
    /// pages between in one call, never beside a reader. Before each call the table must have room in `total` bytes of RAM beside the memory in use
    /// (`table_back.fits`); from the first time it has none the rest is only counted. Null when the kernel cannot be asked, a read fails or `close` waits.
    fn bringBack(self: *const Table, total: u64) ?Back {
        if (comptime builtin.os.tag == .windows) return null;
        const page = std.heap.pageSize();
        const lo, const hi = self.range();
        const from = self.codesAt(lo) / page * page;
        const len = std.math.cast(usize, self.codesAt(lo) + (hi - lo) * self.w_stride - from) orelse return null;
        if (len == 0) return null;
        const map = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, self.fd, @intCast(from));
        if (map == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(map));
        defer _ = std.c.munmap(base, len);
        const buf = std.heap.page_allocator.alloc(u8, back_block) catch return null;
        defer std.heap.page_allocator.free(buf);
        var back: Back = .{};
        var at: usize = 0;
        while (at < len) : (at += back_block) {
            if (self.hold_stop.load(.acquire)) return null;
            const n = @min(back_block, len - at);
            const pages = (n + page - 1) / page;
            var in: [back_block / std.heap.page_size_min]u8 = undefined;
            const block: [*]align(std.heap.page_size_min) u8 = @alignCast(base + at);
            if (std.c.mincore(block, n, &in) != 0) return null;
            var p: usize = 0;
            while (p < pages) {
                if (in[p] & 1 != 0) {
                    p += 1;
                    continue;
                }
                const first = p;
                var last = p;
                while (p < pages and p - last <= 4) : (p += 1) if (in[p] & 1 == 0) {
                    last = p;
                    back.gone += page;
                };
                p = last + 1;
                back.short = back.short or !table_back.fits(len, system.getNonFileMemBytes(), total);
                if (back.short) continue;
                while (table_back.reading()) {
                    if (self.hold_stop.load(.acquire)) return null;
                    crt.sleepMs(1);
                }
                const want = @min((last + 1) * page, n) - first * page;
                if (crt.pread(self.fd, buf.ptr, want, @intCast(from + at + first * page)) != want) return null;
                back.read += want;
            }
        }
        return back;
    }

    /// The descriptor the codes are read through: past the page cache while it has no room for them, or where the reader says `past`.
    fn codesFd(self: *const Table, past: bool) c_int {
        return if (self.cfd >= 0 and (past or self.past_cache.load(.acquire))) self.cfd else self.fd;
    }

    /// Only split MXFP8 has a separate contiguous scale tensor and no biases.
    pub fn scaleBytes(self: *const Table) usize {
        if (self.mode != .mxfp8 or self.slen == 0 or self.s_stride != self.slen or self.records()) return 0;
        const lo, const hi = self.range();
        return std.math.cast(usize, std.math.mul(u64, hi - lo, self.slen) catch return 0) orelse 0;
    }

    pub fn keepScales(self: *Table) !void {
        if (comptime builtin.os.tag == .windows) return;
        const n = self.scaleBytes();
        if (n == 0 or self.scales.len != 0) return;
        const buf = try std.heap.page_allocator.alloc(u8, n);
        errdefer std.heap.page_allocator.free(buf);
        const file: std.Io.File = .{ .handle = self.fd, .flags = .{ .nonblocking = false } };
        const io = std.Io.Threaded.global_single_threaded.io();
        const base = self.scalesAt(self.range()[0]);
        var pos: usize = 0;
        while (pos < n) {
            const len = @min(n - pos, 8 << 20);
            if (try file.readPositionalAll(io, buf[pos..][0..len], base + pos) != len) return error.EngramRead;
            pos += len;
        }
        self.scales = buf;
    }

    /// A decode read's work items a row (`readHeld`): one where the row is one read (a repacked table's record, or its
    /// codes beside scales held in RAM), else its codes, its scales and an affine table's biases apart.
    fn rowReads(self: *const Table) usize {
        if (self.records() or self.scales.len > 0) return 1;
        return if (self.mode == .affine) 3 else 2;
    }

    /// Row `row`'s scales from the copy `keepScales` holds; false past its end.
    fn heldScales(self: *const Table, dst: []u8, row: u64) bool {
        const off = (row - self.range()[0]) * self.s_stride;
        if (off + dst.len > self.scales.len) return false;
        @memcpy(dst, self.scales[@intCast(off)..][0..dst.len]);
        return true;
    }

    fn readScales(self: *const Table, block: *edir.Block, dst: []u8, row: u64) bool {
        if (self.scales.len != 0) return self.heldScales(dst, row);
        return block.read(self.fd, dst, self.scalesAt(row));
    }

    pub fn close(self: *Table) void {
        self.hold_stop.store(true, .release);
        if (self.holder) |t| t.join();
        edec.forget();
        self.pages.deinit();
        if (self.first_mapping) |m| m.close();
        std.heap.page_allocator.free(self.scales);
        // The direct Engram reads: the descriptor's block registration dropped with it.
        edir.unregister(self.fd);
        crt.close(self.fd);
        if (self.cfd >= 0) {
            edir.unregister(self.cfd);
            crt.close(self.cfd);
        }
    }

    /// A repacked table (`engram/engram-manifest.json`): a row's codes then its scales, one record a row, read with
    /// one call (`edir.readRecord`).
    pub fn records(self: *const Table) bool {
        return self.mode != .affine and self.w_stride == self.s_stride and self.s_off == self.w_off + self.wlen and
            self.wlen + self.slen <= edir.max_record;
    }
    /// Bytes this table occupies inside the pack's billed safetensors shards (read by
    /// pread, never resident); a repack table lives outside them.
    pub fn shardBytes(self: *const Table) u64 {
        if (!self.in_shards) return 0;
        return self.rows * (self.w_stride + self.s_stride * @as(u64, if (self.mode == .affine) 2 else 1));
    }

    /// Layer `layer`'s table in `dir_path`. A table cut for a rank opens only as that rank's.
    pub fn openFor(gpa: std.mem.Allocator, dir_path: []const u8, layer: usize, rows: u64, head_dim: u32, split: ?Shard) !Table {
        var t = try openStored(gpa, dir_path, layer, rows, head_dim);
        errdefer t.close();
        if (t.split) |part| {
            const tp = split orelse return error.EngramCutRequiresSplit;
            if (part.rank != tp.rank or part.size != tp.size) return error.EngramCutPartMismatch;
        }
        t.split = split;
        return t;
    }

    /// The preflight precedes the load plan. Both the shard subtraction and the scale bill use whole-group bytes.
    pub fn bill(gpa: std.mem.Allocator, dir_path: []const u8, layer: usize, rows: u64, head_dim: u32) !struct { shard: u64, scales: usize } {
        var t = try openStored(gpa, dir_path, layer, rows, head_dim);
        defer t.close();
        t.split = null;
        return .{ .shard = t.shardBytes(), .scales = t.scaleBytes() };
    }

    fn openStored(gpa: std.mem.Allocator, dir_path: []const u8, layer: usize, rows: u64, head_dim: u32) !Table {
        if (comptime builtin.os.tag == .windows) return error.EngramUnsupportedOnWindows; // its tables open through std.c.open
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
        defer dir.close(io);
        if (dir.readFileAlloc(io, "engram/engram-manifest.json", a, .limited(16 << 20))) |raw| {
            const Layer = struct { layer_id: u32, file: []const u8, rows: u64, record_bytes: u32, quant: struct { bits: u32, group_size: u32, mode: []const u8, head_dim: u32 } };
            const M = struct { layers: []const Layer };
            const man = std.json.parseFromSliceLeaky(M, a, raw, .{ .ignore_unknown_fields = true }) catch return error.EngramManifest;
            for (man.layers) |ly| {
                if (ly.layer_id != layer) continue;
                const rec: u32 = head_dim + head_dim / 32;
                if (ly.rows != rows or ly.record_bytes != rec or ly.quant.bits != 8 or ly.quant.group_size != 32 or
                    !std.mem.eql(u8, ly.quant.mode, "mxfp8") or ly.quant.head_dim != head_dim) return error.EngramManifest;
                if (std.mem.indexOfAny(u8, ly.file, "/\\") != null) return error.EngramManifest;
                const path = try std.fmt.allocPrint(a, "engram/{s}", .{ly.file});
                const fd = try openAt(a, dir_path, path);
                errdefer crt.close(fd);
                if (fileSize(fd) != rows * rec) return error.EngramTableSize;
                return mxfp8Records(fd, rows, head_dim, 0);
            }
            return error.EngramManifest;
        } else |_| {}
        const spec = for (try table_files.discover(a, io, dir, null)) |spec| {
            if (spec.layer == layer) break spec;
        } else return error.EngramTableMissing;
        const fd = try openAt(a, dir_path, spec.file);
        errdefer crt.close(fd);
        var hl: [8]u8 = undefined;
        if (crt.pread(fd, &hl, 8, 0) != 8) return error.EngramTableHeader;
        const hlen = std.mem.readInt(u64, &hl, .little);
        if (hlen > 16 << 20) return error.EngramTableHeader;
        const hbuf = try a.alloc(u8, @intCast(hlen));
        if (crt.pread(fd, hbuf.ptr, hbuf.len, 8) != @as(isize, @intCast(hlen))) return error.EngramTableHeader;
        const hdr = std.json.parseFromSliceLeaky(std.json.Value, a, hbuf, .{}) catch return error.EngramTableHeader;
        if (hdr != .object) return error.EngramTableHeader;
        const meta = hdr.object.get("__metadata__") orelse std.json.Value{ .object = .empty };
        const cut = try table_files.cutOf(a, meta);
        const base = 8 + hlen;
        const layout = try spec.layout(a, hdr, meta, cut, fileSize(fd) -| base);
        if (layout.rows != rows) return error.EngramTableSize;
        const affine = spec.affine();
        const wcols, const scols, _ = layout.cols;
        if (affine) {
            if (head_dim == 0 or head_dim % scols != 0 or (wcols * 32) % head_dim != 0) return error.EngramTableGeometry;
        } else if (wcols != head_dim) return error.EngramTableGeometry;
        const wlen = wcols * @as(usize, if (affine) 4 else 1);
        const slen = scols * @as(usize, if (affine) 2 else 1);
        return .{
            .fd = fd,
            .split = layout.part,
            .file_rows = if (layout.part) |tp| table_files.rowRange(tp, rows) else null,
            .rows = rows,
            .head_dim = head_dim,
            .mode = if (affine) .affine else .mxfp8,
            .bits = if (affine) std.math.cast(u32, wcols * 32 / head_dim) orelse return error.EngramTableGeometry else 8,
            .group_size = @intCast(head_dim / scols),
            .w_off = base + layout.starts[0],
            .w_stride = wlen,
            .wlen = @intCast(wlen),
            .s_off = base + layout.starts[1],
            .s_stride = slen,
            .slen = @intCast(slen),
            .b_off = if (affine) base + layout.starts[2] else 0,
            .in_shards = spec.billed,
        };
    }

    /// `rows` mxfp8 records from `base`: `head_dim` e4m3 codes, then one e8m0 scale per 32.
    fn mxfp8Records(fd: c_int, rows: u64, head_dim: u32, base: u64) Table {
        const rec: u64 = head_dim + head_dim / 32;
        return .{ .fd = fd, .rows = rows, .head_dim = head_dim, .mode = .mxfp8, .bits = 8, .group_size = 32, .w_off = base, .w_stride = rec, .wlen = head_dim, .s_off = base + head_dim, .s_stride = rec, .slen = head_dim / 32 };
    }

    /// Rows `ids` as they sit on disk (host only, any thread).
    pub const Raw = struct {
        w: []align(4) u8,
        s: []align(4) u8,
        b: []align(4) u8,

        pub fn deinit(self: Raw, gpa: std.mem.Allocator) void {
            gpa.free(self.w);
            gpa.free(self.s);
            gpa.free(self.b);
        }
    };

    pub fn recordBytes(self: *const Table) usize {
        return self.wlen + self.slen + (if (self.mode == .affine) self.slen else 0);
    }

    fn allocRaw(self: *const Table, gpa: std.mem.Allocator, n: usize) !Raw {
        const w = try gpa.alignedAlloc(u8, .@"4", n * self.wlen);
        errdefer gpa.free(w);
        const s = try gpa.alignedAlloc(u8, .@"4", n * self.slen);
        errdefer gpa.free(s);
        const b = try gpa.alignedAlloc(u8, .@"4", if (self.mode == .affine) n * self.slen else 0);
        return .{ .w = w, .s = s, .b = b };
    }

    fn copyRow(self: *const Table, dst: Raw, to: usize, src: Raw, from: usize) void {
        @memcpy(dst.w[to * self.wlen ..][0..self.wlen], src.w[from * self.wlen ..][0..self.wlen]);
        @memcpy(dst.s[to * self.slen ..][0..self.slen], src.s[from * self.slen ..][0..self.slen]);
        if (dst.b.len > 0) @memcpy(dst.b[to * self.slen ..][0..self.slen], src.b[from * self.slen ..][0..self.slen]);
    }

    pub fn read(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        // A prompt's spans repeat rows (common n-grams): each distinct row is read once.
        if (ids.len > GCD_ROWS) if (try self.readDistinct(gpa, ids)) |r| return r;
        return self.readAll(gpa, ids);
    }

    /// `read` of the distinct ids, copied out to every position; null when no id repeats.
    fn readDistinct(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !?Raw {
        const n = ids.len;
        const order = try gpa.alloc(u64, n);
        defer gpa.free(order);
        for (order, ids, 0..) |*o, id, i| o.* = (@as(u64, id) << 32) | i;
        radixSortAsc(u64, 32, gpa, order);
        const uniq = try gpa.alloc(u32, n);
        defer gpa.free(uniq);
        const slot = try gpa.alloc(u32, n);
        defer gpa.free(slot);
        var nu: usize = 0;
        for (order) |o| {
            const id: u32 = @intCast(o >> 32);
            if (nu == 0 or uniq[nu - 1] != id) {
                uniq[nu] = id;
                nu += 1;
            }
            slot[@as(u32, @truncate(o))] = @intCast(nu - 1);
        }
        if (nu == n) return null;
        const u = try self.readAll(gpa, uniq[0..nu]);
        defer u.deinit(gpa);
        const raw = try self.allocRaw(gpa, n);
        for (slot, 0..) |k, i| self.copyRow(raw, i, u, k);
        return raw;
    }

    /// Reuse dispatch workers for the first grid. A missed thread's work runs on the caller.
    fn ranges(comptime T: type, worker: *T, n: usize, parts: usize, pooled: bool) void {
        if (builtin.os.tag.isDarwin() and parts > 1 and pooled) {
            const Dispatch = struct {
                worker: *T,
                n: usize,
                parts: usize,
                fn part(ctx: ?*anyopaque, k: usize) callconv(.c) void {
                    const d: *const @This() = @ptrCast(@alignCast(ctx.?));
                    d.worker.go(k * d.n / d.parts, (k + 1) * d.n / d.parts);
                }
            };
            var d: Dispatch = .{ .worker = worker, .n = n, .parts = parts };
            dispatch_apply_f(parts, dispatch_get_global_queue(qos_user_initiated, 0), &d, Dispatch.part);
            return;
        }
        var threads: [PAR_THREADS]?std.Thread = @splat(null);
        for (threads[1..parts], 1..) |*slot, k| slot.* = std.Thread.spawn(.{}, T.go, .{ worker, k * n / parts, (k + 1) * n / parts }) catch null;
        worker.go(0, n / parts);
        for (threads[1..parts], 1..) |th, k| {
            if (th) |thread| thread.join() else worker.go(k * n / parts, (k + 1) * n / parts);
        }
    }

    /// One queue for the held table. Claim a pread at a time across all readers,
    /// then take runs of copies as each reader finishes its last pread.
    const Mixed = struct {
        copies: Job.Copies,
        file: []const u32,
        next: std.atomic.Value(usize) = .init(0),

        fn order(job: *Job, codes: eg_read.Mapping, pos: []u32, hits: []const bool) Mixed {
            var head: usize = 0;
            var tail = pos.len;
            for (hits, job.ids, 0..) |hit, id, i| {
                if (hit) continue;
                if (!job.t.pages.has(job.t.codesAt(id), job.t.wlen)) {
                    pos[head] = @intCast(i);
                    head += 1;
                } else {
                    tail -= 1;
                    pos[tail] = @intCast(i);
                }
            }
            std.debug.assert(head == tail);
            return .{ .file = pos[0..head], .copies = .{ .job = job, .codes = codes, .pos = pos[tail..] } };
        }

        fn go(m: *Mixed, _: usize, _: usize) void {
            const j = m.copies.job;
            while (true) {
                const i = m.next.fetchAdd(1, .monotonic);
                if (i < m.file.len) {
                    const k = m.file[i];
                    if (!Job.Parts.readPart(j.t, j, k, j.ids[k], 0)) return j.bad.store(true, .release);
                } else {
                    const batch = i - m.file.len;
                    if (batch * Job.Copies.rows >= m.copies.pos.len) return;
                    Job.Copies.some(&m.copies, batch);
                }
            }
        }
    };

    const Read = struct { filed: usize = 0, by_row: bool = false };
    const Source = union(enum) { file, mapped: eg_read.Mapping, by_row: eg_read.Mapping };

    /// The sorted `ids`' rows through the LRU, the misses on up to `cap` threads a run of file offsets each; `pooled` on
    /// dispatch workers. A held table can use the mapping for all rows or only for those in memory. `past`: the codes read past the page cache.
    fn readSorted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize, pooled: bool, source: Source, past: bool, stats: *Read) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        if (n == 0) return raw;
        if (!self.owns(ids[0]) or !self.owns(ids[n - 1])) return error.EngramRead;
        const ok = try gpa.alloc(bool, n);
        defer gpa.free(ok);
        const hits = edec.take(self.fd, ids, self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, raw.w, raw.s, raw.b, ok);
        if (hits == n) return raw;
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, cap);
        if (source == .by_row) {
            const pos = try gpa.alloc(u32, n - hits);
            defer gpa.free(pos);
            var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
            var mixed = Mixed.order(&job, source.by_row, pos, ok);
            ranges(Mixed, &mixed, n, parts, pooled);
            stats.* = .{ .filed = mixed.file.len, .by_row = true };
            if (job.bad.load(.acquire)) return error.EngramRead;
            return raw;
        }
        stats.filed = if (source == .file) n - hits else 0;
        const Runs = struct {
            t: *const Table,
            ids: []const u32,
            raw: Raw,
            ok: []const bool,
            bad: std.atomic.Value(bool) = .init(false),
            mapped: ?eg_read.Mapping,
            codes_fd: c_int,
            fn go(r: *@This(), first: usize, last: usize) void {
                var sb: edir.Block = .{};
                var bb: edir.Block = .{};
                const tb = r.t;
                const rec = tb.records();
                const len = tb.wlen + (if (rec) tb.slen else 0);
                for (first..last) |i| {
                    if (r.ok[i]) continue;
                    const row: u64 = r.ids[i];
                    const w = r.raw.w[i * tb.wlen ..][0..tb.wlen];
                    const s = r.raw.s[i * tb.slen ..][0..tb.slen];
                    const good = tb.owns(row) and blk: {
                        const off = tb.codesAt(row);
                        const src = if (r.mapped) |m| m.row(off, len) else null;
                        if (src) |bytes| {
                            @memcpy(w, bytes[0..w.len]);
                            if (rec) {
                                @memcpy(s, bytes[w.len..]);
                                break :blk true;
                            }
                        } else if (rec) {
                            break :blk edir.readRecord(tb.fd, w, s, off);
                        } else if (!edir.readRow(r.codes_fd, w, off)) break :blk false;
                        break :blk tb.readScales(&sb, s, row) and
                            (tb.mode != .affine or bb.read(tb.fd, r.raw.b[i * tb.slen ..][0..tb.slen], tb.biasesAt(row)));
                    };
                    if (!good) {
                        r.bad.store(true, .release);
                        return;
                    }
                }
            }
        };
        const mapping = if (source == .mapped) source.mapped else null;
        var runs: Runs = .{ .t = self, .ids = ids, .raw = raw, .ok = ok, .mapped = mapping, .codes_fd = self.codesFd(past) };
        ranges(Runs, &runs, n, parts, pooled);
        if (runs.bad.load(.acquire)) return error.EngramRead;
        return raw;
    }
    fn readAll(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        if (builtin.os.tag.isDarwin() and n <= GCD_ROWS) {
            // A decode token's rows wait at the first Engram layer while the GPU idles: the
            // rows the LRU holds copied out of it, the others read on its pool.
            try self.readHeld(&job);
            return raw;
        }
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, PAR_THREADS);
        if (parts > 1) {
            var threads: [PAR_THREADS]?std.Thread = @splat(null);
            for (threads[1..parts], 1..) |*t, k| t.* = std.Thread.spawn(.{}, Job.runVoid, .{ &job, k, parts }) catch null;
            var failed = !job.run(0, parts);
            for (threads[1..parts], 1..) |t, k| {
                if (t) |th| th.join() else failed = !job.run(k, parts) or failed;
            }
            if (failed or job.bad.load(.acquire)) return error.EngramRead;
        } else if (!job.run(0, 1)) return error.EngramRead;
        return raw;
    }

    /// A decode step's read through the LRU (`readHeld`); past `HELD_ROWS` ids, `read`.
    fn readDecode(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, past: bool) !Raw {
        if (ids.len > HELD_ROWS) return self.read(gpa, ids);
        const raw = try self.allocRaw(gpa, ids.len);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b, .past = past };
        try self.readHeld(&job);
        return raw;
    }

    /// The mapping a decode read copies its codes from: the first table's, once the page cache was filled with it
    /// (`holdCodes`) and the scales are in RAM. A `pread` takes the file's lock in the kernel for itself, twice a row, so
    /// more threads only wait for each other.
    fn heldMapping(self: *const Table) ?eg_read.Mapping {
        if (self.scales.len == 0 or !self.held.load(.acquire) or self.past_cache.load(.acquire)) return null;
        return self.first_mapping;
    }

    /// `heldMapping` where it is the quicker way for the `ids` at `pos`: many rows, and at most 3 of a sample of 64 not in
    /// the page cache. A row that is not there is read by its fault, the same bytes, but that is dearer than a `pread`.
    /// No `pos`: all of them.
    fn quickMapping(self: *const Table, ids: []const u32, pos: ?[]const u32) ?eg_read.Mapping {
        const source = self.choose(ids, pos, false);
        return if (source == .mapped) source.mapped else null;
    }

    /// Keep the all-hot decision first. Only the prompt trial can split a cold
    /// read. Check the watcher's prediction against the very same 64 answers.
    fn choose(self: *const Table, ids: []const u32, pos: ?[]const u32, by_row: bool) Source {
        var sample: [64]u32 = undefined;
        const n = if (pos) |p| p.len else ids.len;
        if (n < 4 * sample.len) return .file;
        const map = self.heldMapping() orelse return .file;
        for (&sample, 0..) |*id, i| id.* = ids[if (pos) |p| p[i * n / sample.len] else i * n / sample.len];
        var present: [sample.len]bool = undefined;
        const held = self.cachedRows(&sample, if (by_row) &present else null);
        if ((held orelse 0) + 3 >= sample.len) return .{ .mapped = map };
        table_back.note();
        if (!by_row or held == null) return .file;
        return self.coldSource(map, &sample, &present);
    }

    fn coldSource(self: *const Table, map: eg_read.Mapping, sample: []const u32, present: []const bool) Source {
        if (!self.pages.matches(self.fd, map)) return .file;
        var wrong: usize = 0;
        for (sample, present) |id, here| {
            if (!here and self.pages.has(self.codesAt(id), self.wlen)) wrong += 1;
        }
        if (wrong > 3) {
            table_back.request(true);
            return .file;
        }
        return .{ .by_row = map };
    }

    /// The `ids`' rows out of the held table's mapping, past the LRU: a row there is no nearer than here.
    fn readMapped(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, codes: eg_read.Mapping) !Raw {
        const raw = try self.allocRaw(gpa, ids.len);
        errdefer raw.deinit(gpa);
        const pos = try gpa.alloc(u32, ids.len);
        defer gpa.free(pos);
        for (pos, 0..) |*p, i| p.* = @intCast(i);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        const copies: Job.Copies = .{ .job = &job, .pos = pos, .codes = codes };
        edec.parallel(&copies, std.math.divCeil(usize, ids.len, Job.Copies.rows) catch unreachable, Job.Copies.helpers, Job.Copies.some);
        if (job.bad.load(.acquire)) return error.EngramRead;
        return raw;
    }

    /// `job`'s rows (at most `HELD_ROWS`) the LRU holds copied out of it, the others read on the LRU's pool: from the
    /// held table's mapping a run of rows a work item, else each read (a repacked table's record, else a row's codes,
    /// scales or biases) one. Then they are put in the LRU.
    fn readHeld(self: *const Table, job: *Job) !void {
        const n = job.ids.len;
        if (self.split != null) for (job.ids) |id| {
            if (!self.owns(id)) return error.EngramRead;
        };
        const bl: usize = if (self.mode == .affine) self.slen else 0;
        const parts = self.rowReads();
        var held: [HELD_ROWS]bool = undefined;
        var pos: [HELD_ROWS]u32 = undefined;
        var np: usize = 0;
        const nh = edec.take(self.fd, job.ids, self.wlen, self.slen, bl, job.w, job.s, job.b, held[0..n]);
        if (nh == n) return;
        for (held[0..n], 0..) |h, i| if (!h) {
            pos[np] = @intCast(i);
            np += 1;
        };
        if (self.quickMapping(job.ids, pos[0..np])) |codes| {
            const copies: Job.Copies = .{ .job = job, .pos = pos[0..np], .codes = codes };
            edec.parallel(&copies, std.math.divCeil(usize, np, Job.Copies.rows) catch unreachable, Job.Copies.helpers, Job.Copies.some);
        } else {
            const rest: Job.Parts = .{ .job = job, .pos = pos[0..np], .parts = parts };
            edec.parallel(&rest, np * parts, edec.pool_threads, Job.Parts.one);
        }
        if (job.bad.load(.acquire)) return error.EngramRead;
        edec.putMisses(self.fd, job.ids, held[0..n], self.wlen, self.slen, bl, job.w, job.s, job.b);
    }

    /// The first `n` rows of `raw` dequantized: f32 `[n, head_dim]` (caller frees).
    pub fn dequant(self: *const Table, raw: Raw, n: usize, s: mlx.mlx_stream) !mlx.mlx_array {
        const wcols: c_int = @intCast(self.wlen / 4);
        const scols: c_int = @intCast(if (self.mode == .affine) self.slen / 2 else self.slen);
        const rows: c_int = @intCast(n);
        const wa = mlx.mlx_array_new_data(raw.w.ptr, &[_]c_int{ rows, wcols }, 2, .uint32);
        defer _ = mlx.mlx_array_free(wa);
        const sdt: mlx.mlx_dtype = if (self.mode == .affine) .bfloat16 else .uint8;
        const sa = mlx.mlx_array_new_data(raw.s.ptr, &[_]c_int{ rows, scols }, 2, sdt);
        defer _ = mlx.mlx_array_free(sa);
        const ba: mlx.mlx_array = if (self.mode == .affine) mlx.mlx_array_new_data(raw.b.ptr, &[_]c_int{ rows, scols }, 2, .bfloat16) else .{ .ctx = null };
        defer if (ba.ctx != null) {
            _ = mlx.mlx_array_free(ba);
        };
        return self.dequantArrays(wa, sa, ba, s);
    }

    /// The rows of the codes, scales and biases `wa`, `sa` and `ba` (affine tables only).
    pub fn dequantArrays(self: *const Table, wa: mlx.mlx_array, sa: mlx.mlx_array, ba: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(&out, wa, sa, ba, mlx.mlx_optional_int.some(@intCast(self.group_size)), mlx.mlx_optional_int.some(@intCast(self.bits)), self.mode.cstr(), .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
        return out;
    }

    /// How many of `ids`' code rows the page cache holds, asked of the kernel (`mincore` over a mapping of the codes):
    /// nothing is read and no page is brought in. A table read past the cache holds none. Null when the kernel
    /// cannot be asked.
    pub fn cached(self: *const Table, ids: []const u32) ?usize {
        return self.cachedRows(ids, null);
    }

    fn cachedRows(self: *const Table, ids: []const u32, present: ?[]bool) ?usize {
        if (comptime builtin.os.tag == .windows) return null;
        if (present) |out| @memset(out, false);
        if (self.past_cache.load(.acquire)) return 0;
        const page = std.heap.pageSize();
        const lo = self.w_off / page * page;
        const len = std.math.cast(usize, self.codesAt(if (self.file_rows) |bounds| bounds[1] else self.rows) - lo) orelse return null;
        if (len == 0) return 0;
        const map = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .SHARED }, self.fd, @intCast(lo));
        if (map == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(map));
        defer _ = std.c.munmap(base, len);
        var held: usize = 0;
        for (ids, 0..) |id, i| {
            if (!self.owns(id)) continue;
            const at: usize = @intCast(self.codesAt(id) - lo);
            const first = at / page * page;
            // A row's codes can lie across a page boundary.
            var in: [8]u8 = @splat(0);
            const pages = (at + self.wlen - first + page - 1) / page;
            if (pages > in.len) continue;
            const from: [*]align(std.heap.page_size_min) u8 = @alignCast(base + first);
            if (std.c.mincore(from, pages * page, &in) != 0) return null;
            var all = true;
            for (in[0..pages]) |p| all = all and p & 1 != 0;
            if (present) |out| out[i] = all;
            held += @intFromBool(all);
        }
        return held;
    }

    const Job = struct {
        t: *const Table,
        ids: []const u32,
        w: []u8,
        s: []u8,
        b: []u8,
        /// As `codesFd`'s.
        past: bool = false,
        bad: std.atomic.Value(bool) = .init(false),

        fn runVoid(self: *Job, first: usize, stride: usize) void {
            _ = self.run(first, stride);
        }
        /// one read of the job's rows at `pos`, a work item of the LRU's pool: item `i` is
        /// row `pos[i / parts]`'s record (a repacked table, `parts` 1), else its codes, scales or biases (`i % parts`).
        const Parts = struct {
            job: *Job,
            pos: []const u32,
            parts: usize,
            fn one(ctx: *const anyopaque, i: usize) void {
                const p: *const Parts = @ptrCast(@alignCast(ctx));
                const j = p.job;
                const t = j.t;
                const k: usize = p.pos[i / p.parts];
                const r: u64 = j.ids[k];
                const part = i % p.parts;
                if (!(t.owns(r) and readPart(t, j, k, r, part))) j.bad.store(true, .release);
            }
            /// Row `r`'s read `part` into the job's row `k`: a repacked table's record (`records`), its codes then its
            /// scales, in one read; else its codes (and its scales from the copy in RAM, `keepScales`), scales or
            /// biases.
            fn readPart(t: *const Table, j: *const Job, k: usize, r: u64, part: usize) bool {
                if (t.records()) return edir.readRecord(t.fd, j.w[k * t.wlen ..][0..t.wlen], j.s[k * t.slen ..][0..t.slen], t.codesAt(r));
                return switch (part) {
                    0 => edir.readRow(t.codesFd(j.past), j.w[k * t.wlen ..][0..t.wlen], t.codesAt(r)) and
                        (t.scales.len == 0 or t.heldScales(j.s[k * t.slen ..][0..t.slen], r)),
                    1 => edir.readRow(t.fd, j.s[k * t.slen ..][0..t.slen], t.scalesAt(r)),
                    else => edir.readRow(t.fd, j.b[k * t.slen ..][0..t.slen], t.biasesAt(r)),
                };
            }
        };
        /// The job's rows at `pos` out of the held table's mapping and its scales in RAM, a run of `rows` a work item.
        const Copies = struct {
            job: *Job,
            pos: []const u32,
            codes: eg_read.Mapping,
            const rows = 32;
            /// With the caller 16 threads. macOS lets 16 page-ins of a file run at a time (`vm_object_pagein_throttle`); a
            /// thread over that drops its fault, sleeps and starts it again. 64 threads took 6 times as long on cold rows.
            const helpers = 15;
            fn some(ctx: *const anyopaque, i: usize) void {
                const c: *const Copies = @ptrCast(@alignCast(ctx));
                const j = c.job;
                const t = j.t;
                for (c.pos[i * rows .. @min((i + 1) * rows, c.pos.len)]) |k| {
                    const r: u64 = j.ids[k];
                    const codes = if (t.owns(r)) c.codes.row(t.codesAt(r), t.wlen) else null;
                    if (codes) |bytes| {
                        @memcpy(j.w[k * t.wlen ..][0..t.wlen], bytes);
                        if (t.heldScales(j.s[k * t.slen ..][0..t.slen], r)) continue;
                    }
                    return j.bad.store(true, .release);
                }
            }
        };
        /// Every `stride`-th row from `first`, read past the page cache: preads run in parallel where faults on one
        /// mapping would serialize.
        fn run(self: *Job, first: usize, stride: usize) bool {
            const t = self.t;
            const parts = t.rowReads();
            var i = first;
            while (i < self.ids.len) : (i += stride) {
                const r: u64 = self.ids[i];
                const good = t.owns(r) and for (0..parts) |part| {
                    if (!Parts.readPart(t, self, i, r, part)) break false;
                } else true;
                if (good) continue;
                self.bad.store(true, .release);
                return false;
            }
            return true;
        }
    };
};

/// Whether the page cache has no room for a prompt's Engram codes: under an eighth of RAM free or reclaimable, a
/// chunk's code pages (16 KiB a row read) push the tables' scales out of it.
pub fn cacheTight(available: u64, total: u64) bool {
    return available < total / 8;
}

/// Whether `bytes` more of RAM leave an eighth of it available.
pub fn scaleCopyFits(bytes: u64, available: u64, total: u64) bool {
    return bytes != 0 and total != 0 and available >= bytes and !cacheTight(available - bytes, total);
}

/// Engram rows read ahead on a thread of its own: per grid (a run of `len` tokens from position `at`),
/// layer by layer and span by span, the order the forward asks for them, so the SSD reads hide behind
/// the GPU work of the spans, layers and chunks before.
pub const Prefetch = struct {
    gpa: std.mem.Allocator,
    tables: []const *const Table,
    grids: []Grid,
    span: usize,
    nc: usize,
    stop: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    /// `true`: a decode prefetch runs as a GCD work item, which signals this semaphore at its end.
    gcd_end: ?*anyopaque = null,
    /// A prompt's first grid reads a table whose sampled rows are cached whole on one thread, and once its reads are done
    /// touches its first table's rows through the table's kept mapping (`warmFirstMapping`).
    first_read: bool = false,
    /// A prompt's grids behind position 0 read the held first table through its mapping (held_rows.zig).
    from_held: bool = false,
    /// Snapshot the trial on the inference thread before the reader starts.
    by_row: bool = false,
    measure: bool = false,
    skip_warm: bool = false,
    /// The thread is through with the tables.
    ended: std.atomic.Value(bool) = .init(false),
    /// The next in `parked`.
    next: ?*Prefetch = null,
    /// The prefetches whose threads may still read a table, and those let go while they did (`leave`).
    var running: std.atomic.Value(u32) = .init(0);
    var parked: std.atomic.Value(?*Prefetch) = .init(null);
    /// A split grid keeps the full chunk's [token][table][column] hashes. Its runs select len local positions.
    pub const Spec = struct { at: usize, len: usize, ids: []const u32, runs: ?Positions = null, prompt_rank: ?u32 = null, first: bool = false };

    const Grid = struct {
        at: usize,
        len: usize,
        ids: []u32,
        /// A table's spans, each its received rows until `take` hands them over.
        items: []?Table.Raw,
        runs: ?Positions,
        transfers: []Transfer,
        prompt_rank: ?u32,
        first: bool,
    };
    const pending = 0;
    const done = 1;
    const failed = 2;
    const consumed = 3;

    /// Reads `specs` in order. Copies what it is given; the returned value must not move (the thread holds it).
    pub fn start(gpa: std.mem.Allocator, tables: []const *const Table, specs: []const Spec, nc: usize, span: usize) !*Prefetch {
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const own_tables = try gpa.dupe(*const Table, tables);
        errdefer gpa.free(own_tables);
        const grids = try gpa.alloc(Grid, specs.len);
        var made: usize = 0;
        errdefer {
            for (grids[0..made]) |g| freeGrid(gpa, g);
            gpa.free(grids);
        }
        var prompt = false;
        for (specs, grids) |sp, *g| {
            prompt = prompt or sp.prompt_rank != null;
            const ids = try gpa.dupe(u32, sp.ids);
            errdefer gpa.free(ids);
            const items = try gpa.alloc(?Table.Raw, tables.len * ((sp.len + span - 1) / span));
            @memset(items, null);
            errdefer gpa.free(items);
            g.* = .{ .at = sp.at, .len = sp.len, .ids = ids, .items = items, .runs = sp.runs, .prompt_rank = sp.prompt_rank, .first = sp.first, .transfers = try gpa.alloc(Transfer, tables.len) };
            @memset(g.transfers, .{});
            made += 1;
        }
        self.* = .{
            .gpa = gpa,
            .tables = own_tables,
            .grids = grids,
            .span = span,
            .nc = nc,
            .first_read = prompt and specs[0].at == 0,
            .from_held = prompt,
            .by_row = prompt and trial.enabled(.table_rows, false),
            .measure = prompt and trial.listens(),
        };
        _ = running.fetchAdd(1, .monotonic);
        errdefer _ = running.fetchSub(1, .release);
        if (comptime builtin.os.tag.isDarwin()) if (!prompt) if (dispatch_semaphore_create(0)) |sem| {
            self.gcd_end = sem;
            dispatch_async_f(dispatch_get_global_queue(qos_user_initiated, 0), self, runItem);
            return self;
        };
        self.thread = try std.Thread.spawn(.{}, run, .{self});
        return self;
    }

    fn runItem(ctx: ?*anyopaque) callconv(.c) void {
        const self: *Prefetch = @ptrCast(@alignCast(ctx.?));
        self.run();
        _ = dispatch_semaphore_signal(self.gcd_end);
    }

    fn freeGrid(gpa: std.mem.Allocator, g: Grid) void {
        for (g.items) |*item| if (item.*) |raw| raw.deinit(gpa);
        for (g.transfers) |*x| x.deinit(gpa);
        gpa.free(g.transfers);
        gpa.free(g.items);
        gpa.free(g.ids);
    }

    fn run(self: *Prefetch) void {
        defer {
            self.ended.store(true, .release);
            _ = running.fetchSub(1, .release);
        }
        for (self.grids) |*g| for (g.transfers, 0..) |*x, layer| {
            if (self.stop.load(.acquire)) return;
            const cold = if (layer == 1 and round_gaps.counting()) self.coldShare(g, layer) else null;
            const ok = if (self.prepare(g, layer, x)) |_| true else |_| false;
            if (layer < 2) round_gaps.tableRead(layer, cold);
            x.state.store(if (ok) done else failed, .release);
        };
        if (self.first_read and !self.skip_warm) self.warmFirstMapping();
    }

    /// Of a sample of the rows this rank is about to read of table `layer`, how many in a hundred the page cache lacks.
    fn coldShare(self: *const Prefetch, g: *const Grid, layer: usize) ?u32 {
        const t = self.tables[layer];
        var sample: [64]u32 = undefined;
        var n: usize = 0;
        const stride = self.nc * self.tables.len;
        const toks = g.ids.len / stride;
        for (0..4 * sample.len) |i| {
            // Another column at each step, over all tokens.
            const id = g.ids[(i * toks / (4 * sample.len)) * stride + layer * self.nc + i * 7 % self.nc];
            if (!t.owns(id)) continue;
            sample[n] = id;
            n += 1;
            if (n == sample.len) break;
        }
        if (n == 0) return null;
        return @intCast(100 * (n - (t.cached(sample[0..n]) orelse return null)) / n);
    }

    /// Each rank sorts the same hashes. A slot names either a local read or a record in its owner's segment.
    pub const Slot = packed struct(u32) { owner: u4, index: u28 };
    pub const Transfer = struct {
        state: std.atomic.Value(u8) = .init(pending),
        local: ?Table.Raw = null,
        read: Table.Read = .{},
        slots: []Slot = &.{},
        bytes: []u8 = &.{},

        fn deinit(x: *Transfer, a: std.mem.Allocator) void {
            if (x.local) |raw| raw.deinit(a);
            a.free(x.slots);
            a.free(x.bytes);
            x.* = .{ .state = .init(consumed) };
        }
    };

    fn prepare(self: *Prefetch, g: *Grid, layer: usize, x: *Transfer) !void {
        const a = self.gpa;
        const t = self.tables[layer];
        const tp = t.split.?;
        const total = g.ids.len / self.tables.len;
        const local = g.len * self.nc;
        const refs = try a.alloc(u64, total);
        defer a.free(refs);
        x.slots = try a.alloc(Slot, local);
        const remote = std.math.maxInt(u32);
        var at: usize = 0;
        var dst: usize = 0;
        const stride = self.nc * self.tables.len;
        for (0..g.ids.len / stride) |tok| {
            const mine = if (g.runs) |runs| for (runs) |r| {
                if (tok >= r[0] and tok < r[1]) break true;
            } else false else true;
            for (g.ids[tok * stride + layer * self.nc ..][0..self.nc]) |id| {
                refs[at] = (@as(u64, id) << 32) | (if (mine) dst else remote);
                at += 1;
                dst += @intFromBool(mine);
            }
        }
        std.debug.assert(dst == local);
        radixSortAsc(u64, 32, a, refs);
        const ids = try a.alloc(u32, total);
        defer a.free(ids);
        const send = try a.alloc(u32, total);
        defer a.free(send);
        var counts: [8]usize = @splat(0);
        var n: usize = 0;
        var i: usize = 0;
        while (i < total) {
            const id = refs[i] >> 32;
            if (id >= t.rows) return error.EngramRead;
            // Invert the floor boundaries, including a cut through a head's prime bucket.
            const owner = ((id + 1) * tp.size - 1) / t.rows;
            const own = owner == tp.rank;
            var crosses = g.runs == null;
            while (i < total and refs[i] >> 32 == id) : (i += 1) {
                const pos: u32 = @truncate(refs[i]);
                if (pos != remote) x.slots[pos] = .{ .owner = @intCast(owner), .index = @intCast(if (own) n else counts[owner]) };
                // On a sequence pair the owner sends iff at least one consumer is on the other rank.
                if (own != (pos != remote)) crosses = true;
            }
            if (own) {
                ids[n] = @intCast(id);
                if (crosses) send[counts[owner]] = @intCast(n);
                n += 1;
            }
            if (crosses) counts[owner] += 1;
        }
        // A failed read still joins the same gather. Its status byte fails the layer on every rank. The three behind it are free (row_steps.zig).
        const width = t.recordBytes();
        x.bytes = try a.alloc(u8, 4 + std.mem.alignForward(usize, std.mem.max(usize, &counts) * width, 4));
        @memset(x.bytes, 0);
        x.local = self.readOwned(layer, g, ids[0..n], &x.read) catch {
            x.bytes[0] = 1;
            return;
        };
        const raw = x.local.?;
        for (send[0..counts[tp.rank]], 0..) |src, j| {
            const row = x.bytes[4 + j * width ..][0..width];
            @memcpy(row[0..t.wlen], raw.w[src * t.wlen ..][0..t.wlen]);
            @memcpy(row[t.wlen..][0..t.slen], raw.s[src * t.slen ..][0..t.slen]);
            if (raw.b.len > 0) @memcpy(row[t.wlen + t.slen ..], raw.b[src * t.slen ..][0..t.slen]);
        }
    }

    fn readOwned(self: *Prefetch, layer: usize, g: *Grid, ids: []const u32, read: *Table.Read) !Table.Raw {
        const t = self.tables[layer];
        // A later table's rows, a round's as well as a prompt's, would push the first table out of the page cache a page of 16 KB a row. The layers
        // before theirs hide the drive. Asked of the load, not of what the cache still holds: read through it once a part is gone, they push out the rest.
        const past = t != self.tables[0] and self.tables[0].held.load(.acquire);
        table_back.enter();
        defer table_back.leave();
        if (g.prompt_rank == null) return t.readDecode(self.gpa, ids, past);
        const from = if (self.measure) round_gaps.now() else 0;
        defer if (self.measure) table_back.count(layer, @intCast(round_gaps.now() - from), ids.len - read.filed, read.filed);
        const by_row = self.by_row and layer == 0;
        if (by_row) table_back.request(false);
        var sample: [32]u32 = undefined;
        const n = @min(ids.len, sample.len);
        for (sample[0..n], 0..) |*id, i| id.* = ids[i * ids.len / n];
        const warm = self.first_read and g.at == 0 and n > 0 and (t.cached(sample[0..n]) orelse 0) == n;
        const map = if (warm) t.first_mapping else null;
        if (self.from_held and !warm) switch (t.choose(ids, null, by_row)) {
            .mapped => |codes| {
                held_rows.note(ids.len);
                return t.readMapped(self.gpa, ids, codes);
            },
            .by_row => |codes| {
                // A later warmFirstMapping would fault in the pages just routed to the file.
                if (g.at == 0) self.skip_warm = true;
                return t.readSorted(self.gpa, ids, PAR_THREADS, g.first, .{ .by_row = codes }, false, read);
            },
            .file => {},
        };
        const source: Table.Source = if (map) |codes| .{ .mapped = codes } else .file;
        return t.readSorted(self.gpa, ids, if (warm) 1 else PAR_THREADS, g.first, source, past, read);
    }

    fn group(self: *Prefetch, at: usize) !*Grid {
        for (self.grids) |*g| if (g.at == at) return g;
        return error.EngramRead;
    }

    pub fn packet(self: *Prefetch, at: usize, layer: usize) ![]u8 {
        const x = &(try self.group(at)).transfers[layer];
        const timed = trial.listens() and trial.observed.rows > 1 and layer < trial.observed.waited.len;
        const from = if (timed) round_gaps.now() else 0;
        while (x.state.load(.acquire) == pending) std.Thread.yield() catch {};
        if (timed) trial.observed.waited[layer] += round_gaps.now() - from;
        if (x.state.load(.acquire) != done) return error.EngramRead;
        if (x.read.by_row) trial.note(.table_rows);
        return x.bytes;
    }

    /// Table `layer`'s rows at `at`. `error.TooLate`: they are not there at `end` (`round_gaps.now`), or when `off` turns true.
    pub fn by(self: *Prefetch, at: usize, layer: usize, end: i64, off: *const std.atomic.Value(bool)) !*const Transfer {
        const x = &(try self.group(at)).transfers[layer];
        while (x.state.load(.acquire) == pending) {
            if (off.load(.acquire) or round_gaps.now() > end) return error.TooLate;
            std.Thread.yield() catch {};
        }
        return if (x.state.load(.acquire) == done) x else error.EngramRead;
    }

    /// `finish` for a caller who must not wait for the drive: a read still under way is freed by a later `reap`.
    pub fn leave(self: *Prefetch) void {
        self.stop.store(true, .release);
        if (self.ended.load(.acquire)) return self.finish();
        self.next = parked.load(.monotonic);
        while (parked.cmpxchgWeak(self.next, self, .release, .monotonic)) |head| self.next = head;
    }

    /// Frees what `leave` left behind and has ended.
    pub fn reap() void {
        if (parked.load(.monotonic) == null) return;
        var it = parked.swap(null, .acquire);
        while (it) |pf| {
            it = pf.next;
            pf.leave();
        }
    }

    /// Waits until no prefetch reads a table: before the tables close. Nobody may start one meanwhile.
    pub fn quiet() void {
        while (running.load(.acquire) != 0) std.Thread.yield() catch {};
        reap();
    }

    pub fn receive(self: *Prefetch, at: usize, layer: usize, wire: []const u8) !void {
        const g = try self.group(at);
        const x = &g.transfers[layer];
        defer x.deinit(self.gpa);
        const t = self.tables[layer];
        const tp = t.split.?;
        const segment = x.bytes.len;
        if (segment == 0 or wire.len != segment * tp.size) return error.EngramRead;
        for (0..tp.size) |r| if (wire[r * segment] != 0) return error.EngramRead;
        const width = t.recordBytes();
        var pos: usize = 0;
        const spans = g.items.len / self.tables.len;
        for (g.items[layer * spans ..][0..spans], 0..) |*item, k| {
            const count = @min(self.span, g.len - k * self.span) * self.nc;
            const raw = try t.allocRaw(self.gpa, count);
            item.* = raw;
            for (x.slots[pos..][0..count], 0..) |sl, j| {
                if (sl.owner == tp.rank) {
                    t.copyRow(raw, j, x.local.?, sl.index);
                    continue;
                }
                const row = wire[sl.owner * segment + 4 + sl.index * width ..][0..width];
                @memcpy(raw.w[j * t.wlen ..][0..t.wlen], row[0..t.wlen]);
                @memcpy(raw.s[j * t.slen ..][0..t.slen], row[t.wlen..][0..t.slen]);
                if (raw.b.len > 0) @memcpy(raw.b[j * t.slen ..][0..t.slen], row[t.wlen + t.slen ..]);
            }
            pos += count;
        }
    }

    /// Touches the first table's code pages of the first grid's rows through the kept mapping, behind the descriptor's
    /// read: a page's first touch through a mapping faults, so a prompt that starts with these rows again then reads
    /// them through the mapping without faults. Nothing is copied: the forward's rows are the reads' own.
    fn warmFirstMapping(self: *Prefetch) void {
        if (self.grids.len == 0 or self.tables.len == 0) return;
        const g = &self.grids[0];
        const t = self.tables[0];
        const map = t.first_mapping orelse return;
        // Codes read past the page cache stay out of the mapping too.
        if (g.at != 0 or t.past_cache.load(.acquire)) return;
        const len = t.wlen + (if (t.records()) t.slen else 0);
        if (len == 0) return;
        const stride = self.tables.len * self.nc;
        var seen: u8 = 0;
        for (0..g.ids.len / stride) |tok| {
            if (self.stop.load(.acquire)) break;
            for (g.ids[tok * stride ..][0..self.nc]) |id| {
                if (!t.owns(id)) continue;
                const bytes = map.row(t.codesAt(id), len) orelse continue;
                seen +%= bytes[0] +% bytes[len - 1];
            }
        }
        std.mem.doNotOptimizeAway(seen);
    }

    /// Does a grid start at `at` and cover `len` tokens? A position check only: `matches` decides what is handed over.
    pub fn covers(self: *const Prefetch, at: usize, len: usize) bool {
        for (self.grids) |*g| if (g.at == at and g.len >= len) return true;
        return false;
    }

    /// All ranks must derive the same packet size, even if only one adopted a speculative grid.
    pub fn matchesSpec(self: *const Prefetch, spec: Spec, span: usize) bool {
        for (self.grids) |*g| if (g.at == spec.at) {
            for (g.transfers) |*x| if (x.state.load(.acquire) == consumed) return false;
            return self.span == span and g.len == spec.len and std.meta.eql(g.runs, spec.runs) and std.mem.eql(u32, g.ids, spec.ids);
        };
        return false;
    }

    /// Whether `layer`'s exchange of the grid at `at` has handed its rows over (`receive`).
    pub fn received(self: *Prefetch, at: usize, layer: usize) !bool {
        return (try self.group(at)).transfers[layer].state.load(.acquire) == consumed;
    }

    /// The rows of `layer`'s span `k` of the grid at `at`, once received (the caller frees them).
    pub fn take(self: *Prefetch, at: usize, layer: usize, k: usize) !Table.Raw {
        const g = try self.group(at);
        const item = &g.items[layer * (g.items.len / self.tables.len) + k];
        const raw = item.* orelse return error.EngramRead;
        item.* = null;
        return raw;
    }

    /// Stops the thread, frees what was never taken and the prefetch itself.
    pub fn finish(self: *Prefetch) void {
        self.stop.store(true, .release);
        if (self.thread) |t| t.join();
        if (comptime builtin.os.tag.isDarwin()) if (self.gcd_end) |sem| {
            _ = dispatch_semaphore_wait(sem, std.math.maxInt(u64));
            dispatch_release(sem);
        };
        for (self.grids) |*g| {
            freeGrid(self.gpa, g.*);
        }
        self.gpa.free(self.grids);
        self.gpa.free(self.tables);
        self.gpa.destroy(self);
    }
};

/// The most rows read a row a GCD work item (`Table.read`).
const GCD_ROWS = 512;
/// The most ids a decode read takes through the LRU (`Table.readHeld`): the widest round's 384 rows at up to 32 columns
/// (the release: 24); `batch.zig` checks it against that round.
pub const HELD_ROWS = 384 * 32;
comptime {
    if (HELD_ROWS < GCD_ROWS) @compileError("HELD_ROWS below GCD_ROWS");
}

/// Below this length the 2048-bucket histogram passes cost more than `std.mem.sort`.
const RADIX_MIN_LEN: usize = 512;

/// 11-bit LSD radix sort ascending on the upper bits starting at `start_shift` (stable for lower bits).
fn radixSortAsc(comptime T: type, comptime start_shift: u7, gpa: std.mem.Allocator, items: []T) void {
    if (items.len < RADIX_MIN_LEN) return std.mem.sort(T, items, {}, std.sort.asc(T));
    const buf = gpa.alloc(T, items.len) catch return std.mem.sort(T, items, {}, std.sort.asc(T));
    defer gpa.free(buf);
    const bits = 11;
    const mask: T = (1 << bits) - 1;
    var max_key: u32 = 0;
    for (items) |v| max_key = @max(max_key, @as(u32, @truncate(v >> start_shift)));
    if (max_key == 0) return;
    var src: []T = items;
    var dst: []T = buf;
    var shift: u7 = start_shift;
    while (shift < @bitSizeOf(T) and (max_key >> @intCast(shift - start_shift)) != 0) : (shift += bits) {
        var count: [1 << bits]u32 = @splat(0);
        for (src) |v| count[@intCast((v >> @intCast(shift)) & mask)] += 1;
        var sum: u32 = 0;
        for (&count) |*c| {
            const k = c.*;
            c.* = sum;
            sum += k;
        }
        for (src) |v| {
            const d: usize = @intCast((v >> @intCast(shift)) & mask);
            dst[count[d]] = v;
            count[d] += 1;
        }
        std.mem.swap([]T, &src, &dst);
    }
    if (src.ptr != items.ptr) @memcpy(items, src);
}
const qos_user_initiated: isize = 0x19;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn dispatch_async_f(queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque) callconv(.c) void) void;
extern "c" fn dispatch_semaphore_create(value: isize) ?*anyopaque;
extern "c" fn dispatch_semaphore_wait(dsema: ?*anyopaque, timeout: u64) isize;
extern "c" fn dispatch_semaphore_signal(dsema: ?*anyopaque) isize;
extern "c" fn dispatch_release(object: ?*anyopaque) void;
extern "c" fn dispatch_apply_f(iterations: usize, queue: ?*anyopaque, context: ?*anyopaque, work: *const fn (?*anyopaque, usize) callconv(.c) void) void;

const PAR_ROWS_PER_THREAD = 16;
const PAR_THREADS = 32;

fn fileSize(fd: c_int) u64 {
    return @intCast(@max(crt.seekEnd(fd), 0));
}

fn openAt(a: std.mem.Allocator, dir_path: []const u8, name: []const u8) !c_int {
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir_path, name }, 0);
    const fd = crt.openRead(path);
    if (fd < 0) return error.FileNotFound;
    // Rows are read at random: read-ahead would pull their neighbours in.
    if (comptime builtin.os.tag.isDarwin()) _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    return fd;
}

// ── tests ──

const testing = std.testing;

test "dsv41 engram: row ids match DeepSeek's NgramHashState across prefill and decode" {
    var cfg: Config = .{};
    cfg.dsv41_n_engram_layers = 2;
    cfg.dsv41_engram_layers[0..2].* = .{ 1, 14 };
    cfg.dsv41_engram_rows[0..2].* = .{ 384006168, 384016682 };
    cfg.dsv41_engram_max_ngram = 4;
    cfg.dsv41_engram_vocab_size = 16000000;
    cfg.dsv41_engram_n_heads = 8;
    cfg.dsv41_engram_compressed_vocab = 99092;
    const h = try Hash.init(&cfg, 2);
    const prompt = [_]u32{ 3, 99091, 2, 77, 77, 1024 };
    var pre: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, &prompt, &pre);
    try testing.expectEqualSlices(u32, &.{ 7010988, 29651738, 47710115, 48176674, 72877570, 81111450, 101228567, 120693201, 143450283, 146576661, 168605081, 191902092, 196072724, 214158605, 233287660, 246388310, 261549600, 286523983, 293659617, 313227845, 320939872, 340508126, 357771274, 372619255 }, pre[0..24]);
    try testing.expectEqualSlices(u32, &.{ 11344931, 28156158, 45201617, 61942444, 78326219, 85383927, 106445668, 125242217, 129707946, 158452422, 167536917, 177080926, 202551179, 221735906, 238090062, 254314270, 259798390, 277434364, 301936998, 307898224, 335252679, 339837629, 352557585, 368186488 }, pre[(5 * 2 + 1) * 24 ..][0..24]);
    var dec: [2 * 24]u32 = undefined;
    h.rows(&prompt, &.{5}, &dec);
    try testing.expectEqualSlices(u32, &.{ 14359625, 17064925, 34766379, 48382691, 68824895, 91643820, 111054239, 121732398, 132594636, 146910113, 174982973, 181797503, 206306954, 210573457, 224988242, 243323351, 267856496, 279543941, 298892988, 316569280, 333687525, 351365567, 362014820, 382511691 }, dec[0..24]);
    // A chunk boundary anywhere hashes the same rows.
    var split: [6 * 2 * 24]u32 = undefined;
    h.rows(&.{}, prompt[0..2], split[0 .. 2 * 48]);
    h.rows(prompt[0..2], prompt[2..], split[2 * 48 ..]);
    try testing.expectEqualSlices(u32, &pre, &split);
}

const test_rows = 5;
const test_dim = 64;

/// A pack directory holding one raw fp8 table of `test_rows` rows: whole, or `part`'s rows of it as `dist-cut` leaves
/// them (the rank part, the cut names and the whole row count in the header).
fn writeTable(io: std.Io, dir: std.Io.Dir, part: ?Shard) !void {
    return writeRows(io, dir, part, test_rows);
}

/// A test row's code byte `c`, and its scale byte `c`: together they name the row among 60,000.
fn testCode(row: u64, c: usize) u8 {
    return @intCast((row * 40 + c) % 251);
}
fn testScale(row: u64, c: usize) u8 {
    return @truncate(120 + row * 2 + c + 3 * (row / 251));
}

fn writeRows(io: std.Io, dir: std.Io.Dir, part: ?Shard, comptime rows: u64) !void {
    const lo, const hi = if (part) |sh| table_files.rowRange(sh, rows) else [2]u64{ 0, rows };
    const n: usize = @intCast(hi - lo);
    var meta_buf: [256]u8 = undefined;
    const meta = if (part) |sh| try std.fmt.bufPrint(&meta_buf, "\"__metadata__\":{{\"mlx_serve.tensor_part\":\"{d}/{d}\",\"mlx_serve.tensor_cut\":\"t.weight,t.scale\",\"mlx_serve.engram_rows.t.weight\":\"{d}\"}},", .{ sh.rank, sh.size, rows }) else "";
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{{s}\"t.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},64],\"data_offsets\":[0,{d}]}},\"t.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}}}", .{ meta, n, n * 64, n, n * 64, n * 66 });
    const file = try testing.allocator.alloc(u8, 8 + 512 + rows * 66);
    defer testing.allocator.free(file);
    std.mem.writeInt(u64, file[0..8], hdr.len, .little);
    @memcpy(file[8..][0..hdr.len], hdr);
    const data = file[8 + hdr.len ..][0 .. n * 66];
    // Every byte names its row and place, so a row taken from another offset shows.
    for (0..n) |i| {
        const row = lo + i;
        for (data[i * 64 ..][0..64], 0..) |*b, c| b.* = testCode(row, c);
        for (data[n * 64 + i * 2 ..][0..2], 0..) |*b, c| b.* = testScale(row, c);
    }
    try dir.createDirPath(io, "engram");
    try dir.writeFile(io, .{ .sub_path = "engram/t.safetensors", .data = file[0 .. 8 + hdr.len + data.len] });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{}}" });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"omlx_deepseek_v41\":{\"engram_tables\":{\"language_model.layers.1.engram.embed\":" ++
        "{\"weight_key\":\"t.weight\",\"weight_file\":\"engram/t.safetensors\",\"scale_key\":\"t.scale\",\"scale_file\":\"engram/t.safetensors\",\"bits\":null}}}}" });
}

pub fn openTest(part: ?Shard, rank: Shard) !Table {
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeTable(testing.io, td.dir, part);
    var path: [std.fs.max_path_bytes]u8 = undefined;
    return Table.openFor(testing.allocator, path[0..try td.dir.realPath(testing.io, &path)], 1, test_rows, test_dim, rank);
}

test "dsv41_tp engram split: each rank's exchanged rows are a whole table's, from whole files and from cut ones" {
    const a = testing.allocator;
    // One token's hashes a column pair; a row both ranks want, rows one wants from the other, and a repeat.
    const ids = [_]u32{ 0, 4, 1, 2, 1, 3, 4, 2 };
    var whole = try openTest(null, .{ .rank = 0, .size = 2 });
    defer whole.close();
    whole.split = null;
    for ([_]bool{ false, true }) |cut| for ([_]bool{ true, false }) |prompt| {
        var tables: [2]Table = undefined;
        var opened: usize = 0;
        defer for (tables[0..opened]) |*t| t.close();
        var readers: [2]*Prefetch = undefined;
        var made: usize = 0;
        defer for (readers[0..made]) |pf| pf.finish();
        var packets: [2][]u8 = undefined;
        for (&tables, 0..) |*t, r| {
            const sh: Shard = .{ .rank = @intCast(r), .size = 2 };
            t.* = try openTest(if (cut) sh else null, sh);
            opened += 1;
        }
        for (&tables, &readers, &packets, 0..) |*t, *pf, *packet, r| {
            // A prompt's rank takes its own half of the tokens, a step's both ranks all of them.
            pf.* = try Prefetch.start(a, &.{t}, &.{if (prompt)
                .{ .at = 7, .len = 2, .ids = &ids, .prompt_rank = @intCast(r), .runs = .{ .{ 2 * r, 2 * r + 2 }, .{ 0, 0 } } }
            else
                .{ .at = 7, .len = 4, .ids = &ids }}, 2, 4);
            made += 1;
            packet.* = try pf.*.packet(7, 0);
        }
        // The time of a round before crosses in the same packets, and the rows stay what they are.
        var prices: [2]row_steps.Price = @splat(.{});
        for (&prices, packets, 0..) |*p, packet, r| {
            p.ran(28, 97, @intCast((120 + 7 * r) * std.time.ns_per_ms));
            p.tell(packet);
        }
        const wire = try std.mem.concat(a, u8, &packets);
        defer a.free(wire);
        for (readers, &prices, 0..) |pf, *p, r| {
            p.told(wire);
            try testing.expectEqual(120, p.at[0]);
            try pf.receive(7, 0, wire);
            try testing.expect(try pf.received(7, 0));
            const got = try pf.take(7, 0, 0);
            defer got.deinit(a);
            const want = try whole.read(a, if (prompt) ids[r * 4 ..][0..4] else &ids);
            defer want.deinit(a);
            try testing.expectEqualSlices(u8, want.w, got.w);
            try testing.expectEqualSlices(u8, want.s, got.s);
        }
    };
}

/// The requests of a run of rounds, as the server drives them: each round copied drafts, early ones, late ones or none,
/// cut to the round's rows; a prefix is kept, the rest leaves no trace; now and then one ends and another takes its slot.
const Rounds = struct {
    const table_rows = 24_000;
    const nc = 24;
    const most = 384;
    r: std.Random,
    /// A request's last two committed tokens: a row's ids hash them with the row's own.
    last: [32][2]u32 = undefined,

    fn fresh(q: *Rounds) [2]u32 {
        return .{ q.r.uintLessThan(u32, 40), q.r.uintLessThan(u32, 40) };
    }

    /// The round's rows, their ids in `ids`, and each request's state after it.
    fn next(q: *Rounds, users: usize, ids: []u32) usize {
        var n: usize = 0;
        for (q.last[0..users], 0..) |*last, u| {
            if (q.r.uintLessThan(u32, 12) == 0) last.* = q.fresh();
            const drafts: usize = switch (q.r.uintLessThan(u32, 8)) {
                0 => 0,
                1, 2 => 5,
                else => 15,
            };
            // Every request after this one still gets its committed token's row.
            const rows = @min(1 + drafts, most - n - (users - u - 1));
            const kept = 1 + q.r.uintLessThan(usize, rows);
            var seen = last.*;
            for (0..rows) |k| {
                const tok = q.r.uintLessThan(u32, 40);
                for (ids[(n + k) * nc ..][0..nc], 0..) |*id, c| {
                    const h = std.hash.Wyhash.hash(c, std.mem.asBytes(&[3]u32{ seen[0], seen[1], tok }));
                    id.* = @intCast(h % table_rows);
                }
                seen = .{ seen[1], tok };
                if (k + 1 == kept) last.* = seen;
            }
            n += rows;
        }
        return n;
    }
};

test "dsv41_tp engram rounds: every round's rows are the table's own, through the LRU at every width" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRows(testing.io, td.dir, null, Rounds.table_rows);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try td.dir.realPath(testing.io, &buf)];
    const ids = try a.alloc(u32, Rounds.most * Rounds.nc);
    defer a.free(ids);
    for ([_]enum { file, scales, mapped }{ .file, .scales, .mapped }) |from| for ([_]usize{ 1, 2, 16, 32 }) |users| {
        edec.forget();
        var tables: [2]Table = undefined;
        for (&tables, 0..) |*t, r| t.* = try Table.openFor(a, path, 1, Rounds.table_rows, test_dim, .{ .rank = @intCast(r), .size = 2 });
        defer for (&tables) |*t| t.close();
        for (&tables) |*t| {
            if (from != .file) try t.keepScales();
            if (from == .mapped) {
                t.mapFirstCodes();
                try testing.expect(t.heldMapping() == null);
                t.readCodesThrough();
            }
            try testing.expect((t.heldMapping() != null) == (from == .mapped));
        }
        var prng: std.Random.DefaultPrng = .init(users);
        var q: Rounds = .{ .r = prng.random() };
        for (&q.last) |*l| l.* = q.fresh();
        var widest: usize = 0;
        for (0..12) |_| {
            const n = q.next(users, ids);
            widest = @max(widest, n);
            const want = ids[0 .. n * Rounds.nc];
            var readers: [2]*Prefetch = undefined;
            var made: usize = 0;
            defer for (readers[0..made]) |pf| pf.finish();
            for (&tables, &readers) |*t, *pf| {
                pf.* = try .start(a, &.{t}, &.{.{ .at = 0, .len = n, .ids = want }}, Rounds.nc, n);
                made += 1;
            }
            const wire = try std.mem.concat(a, u8, &.{ try readers[0].packet(0, 0), try readers[1].packet(0, 0) });
            defer a.free(wire);
            for (readers) |pf| {
                try pf.receive(0, 0, wire);
                const got = try pf.take(0, 0, 0);
                defer got.deinit(a);
                try expectRows(want, got);
            }
            // The round's rows are in the LRU: the next round finds them there.
            var own: std.ArrayList(u32) = .empty;
            defer own.deinit(a);
            for (want) |row| if (tables[0].owns(row)) try own.append(a, row);
            const raw = try tables[0].allocRaw(a, own.items.len);
            defer raw.deinit(a);
            const held = try a.alloc(bool, own.items.len);
            defer a.free(held);
            try testing.expectEqual(own.items.len, edec.take(tables[0].fd, own.items, tables[0].wlen, tables[0].slen, 0, raw.w, raw.s, raw.b, held));
        }
        if (users == 32) try testing.expectEqual(Rounds.most, widest);
        // With no memory to spare the codes are read past the cache, not through the mapping.
        for (&tables) |*t| {
            t.cfd = t.fd;
            t.pastCache(true);
            const tight = t.heldMapping() == null;
            t.pastCache(false);
            t.cfd = -1;
            try testing.expect(tight);
        }
    };
}

fn expectRows(ids: []const u32, got: Table.Raw) !void {
    for (ids, 0..) |row, i| {
        for (got.w[i * 64 ..][0..64], 0..) |b, c| if (b != testCode(row, c)) return error.WrongCodes;
        for (got.s[i * 2 ..][0..2], 0..) |b, c| if (b != testScale(row, c)) return error.WrongScales;
    }
}

test "dsv41_tp held rows: a kept chat's next prompt gets the same rows out of the held table, and a pread where it is not held" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRows(testing.io, td.dir, null, Rounds.table_rows);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try td.dir.realPath(testing.io, &buf)];
    defer held_rows.ran.store(0, .monotonic);
    const nc = Rounds.nc;
    const ids = try a.alloc(u32, 900 * nc);
    defer a.free(ids);
    // With repeats, as a text has them.
    for (ids, 0..) |*id, i| id.* = @intCast((i % 17_000) * 7919 % Rounds.table_rows);
    var tables: [2]Table = undefined;
    for (&tables, 0..) |*t, r| t.* = try Table.openFor(a, path, 1, Rounds.table_rows, test_dim, .{ .rank = @intCast(r), .size = 2 });
    defer for (&tables) |*t| t.close();
    const State = enum { file, held, tight };
    for ([_]State{ .file, .held, .tight }) |state| {
        for (&tables) |*t| switch (state) {
            .file => {},
            .held => {
                try t.keepScales();
                t.mapFirstCodes();
                t.readCodesThrough();
            },
            .tight => {
                t.cfd = t.fd;
                t.pastCache(true);
            },
        };
        defer if (state == .tight) for (&tables) |*t| {
            t.pastCache(false);
            t.cfd = -1;
        };
        for ([_]usize{ 0, 58_000 }) |at| for ([_]usize{ 17, 30, 900 }) |len| {
            // Neither reads what the other left in the LRU.
            edec.forget();
            held_rows.ran.store(0, .monotonic);
            const want = ids[0 .. len * nc];
            var readers: [2]*Prefetch = undefined;
            var made: usize = 0;
            defer for (readers[0..made]) |pf| pf.finish();
            // Half the tokens a rank, as a split chunk; the shorter ones whole.
            const half = len / 2;
            for (&tables, &readers, 0..) |*t, *pf, r| {
                const runs: Positions = .{ .{ r * half, half + r * (len - half) }, .{ 0, 0 } };
                pf.* = try .start(a, &.{t}, &.{.{ .at = at, .len = if (len < 900) len else half, .ids = want, .runs = if (len < 900) null else runs, .prompt_rank = @intCast(r) }}, nc, len);
                made += 1;
            }
            const wire = try std.mem.concat(a, u8, &.{ try readers[0].packet(at, 0), try readers[1].packet(at, 0) });
            defer a.free(wire);
            for (readers, 0..) |pf, r| {
                try pf.receive(at, 0, wire);
                const got = try pf.take(at, 0, 0);
                defer got.deinit(a);
                try expectRows(if (len < 900) want else want[r * half * nc ..][0 .. half * nc], got);
            }
            // 17 tokens leave a rank fewer rows than a sample of the page cache is worth. A prompt from position 0 has its own way.
            errdefer std.debug.print("held rows: {t}, at {d}, {d} tokens, {d} reads\n", .{ state, at, len, held_rows.ran.load(.monotonic) });
            const takes = state == .held and at > 0 and len > 17;
            try testing.expectEqual(@as(u32, if (takes) 2 else 0), held_rows.ran.load(.monotonic));
        };
    }
}

test "dsv41_tp engram rounds: a read too wide for the LRU gives the same rows, the scales from RAM or the file" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRows(testing.io, td.dir, null, Rounds.table_rows);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var t = try Table.openFor(a, buf[0..try td.dir.realPath(testing.io, &buf)], 1, Rounds.table_rows, test_dim, null);
    defer t.close();
    const ids = try a.alloc(u32, HELD_ROWS + 1);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i * 7 % Rounds.table_rows);
    for ([_]bool{ false, true }) |resident| {
        if (resident) try t.keepScales();
        const got = try t.readDecode(a, ids, false);
        defer got.deinit(a);
        try expectRows(ids, got);
    }
}

test "dsv41_tp engram split: a rank's failed read fails the exchange on both ranks" {
    const a = testing.allocator;
    var tables: [2]Table = undefined;
    for (&tables, 0..) |*t, r| t.* = try openTest(null, .{ .rank = @intCast(r), .size = 2 });
    defer for (&tables) |*t| t.close();
    // Rank 1 loses its file under the read.
    tables[1].w_off = 1 << 40;
    var readers: [2]*Prefetch = undefined;
    for (&tables, &readers) |*t, *pf| pf.* = try Prefetch.start(a, &.{t}, &.{.{ .at = 0, .len = 1, .ids = &.{ 0, 4 } }}, 2, 4);
    defer for (readers) |pf| pf.finish();
    const wire = try std.mem.concat(a, u8, &.{ try readers[0].packet(0, 0), try readers[1].packet(0, 0) });
    defer a.free(wire);
    for (readers) |pf| try testing.expectError(error.EngramRead, pf.receive(0, 0, wire));
}

test "dsv41_tp engram cut: a table cut for another rank is refused, its own rank's opens on its interval" {
    const one: Shard = .{ .rank = 1, .size = 2 };
    try testing.expectError(error.EngramCutPartMismatch, openTest(one, .{ .rank = 0, .size = 2 }));
    var t = try openTest(one, one);
    defer t.close();
    try testing.expectEqual([2]u64{ 2, 5 }, t.range());
    try testing.expectEqual([2]u64{ 2, 5 }, t.file_rows.?);
}

/// Rows of `openShared`'s table: 3,000 pages of 4 KB, 750 of 16.
pub const shared_rows = 192_000;

/// For tests: a table whose share in the page cache `shareOf` sets, in a file of its own.
pub fn openShared(rank: Shard) !Table {
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    try writeRows(testing.io, td.dir, null, shared_rows);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const t: Table = try .openFor(testing.allocator, buf[0..try td.dir.realPath(testing.io, &buf)], 1, shared_rows, test_dim, rank);
    // Linux caches a file read in a row in blocks of many pages, which only go as a whole. Read as random access it takes page by page.
    if (builtin.os.tag == .linux) for ([_]usize{ std.os.linux.POSIX_FADV.DONTNEED, std.os.linux.POSIX_FADV.RANDOM }) |how| {
        if (std.c.fsync(t.fd) != 0 or std.os.linux.fadvise(t.fd, 0, 0, how) != 0) return error.SkipZigTest;
    };
    return t;
}

/// For tests: takes pages of `fd` out of the page cache until about `share` in 100 are left. False: they cannot be taken out here.
fn dropPages(fd: c_int, share: usize) bool {
    // A page that is not on the drive yet cannot be dropped.
    if (std.c.fsync(fd) != 0) return false;
    const page = std.heap.pageSize();
    const len = fileSize(fd);
    const map = std.c.mmap(null, @intCast(len), .{ .READ = true }, .{ .TYPE = .SHARED }, fd, 0);
    if (map == std.c.MAP_FAILED) return false;
    const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(map));
    defer _ = std.c.munmap(base, @intCast(len));
    var rng = std.Random.DefaultPrng.init(share);
    var at: usize = 0;
    while (at < len) : (at += page) {
        if (rng.random().uintLessThan(usize, 100) < share) continue;
        const gone = switch (builtin.os.tag) {
            .linux => std.os.linux.fadvise(fd, @intCast(at), @intCast(page), std.os.linux.POSIX_FADV.DONTNEED) == 0,
            else => std.c.msync(@ptrCast(@alignCast(base + at)), page, std.c.MSF.INVALIDATE) == 0,
        };
        if (!gone) return false;
    }
    return true;
}

/// Reads `t`'s codes into the page cache as a load does, then takes pages out until `share` in 100 are left. False: they cannot be taken out here.
pub fn shareOf(t: *Table, share: usize) !bool {
    t.held.store(false, .release);
    t.readCodesThrough();
    try testing.expect(t.held.load(.acquire));
    if (!dropPages(t.fd, share)) return false;
    var ids: [shared_rows / 64]u32 = undefined;
    const lo, const hi = t.range();
    for (&ids, 0..) |*id, i| id.* = @intCast(lo + i * (hi - lo) / ids.len);
    const held = 100 * (t.cached(&ids) orelse return false) / ids.len;
    return held + 6 >= share and held <= share + 6;
}

fn scanTestPages(t: *Table) !eg_read.Mapping {
    const map = t.heldMapping() orelse return error.EngramRead;
    const lo, const hi = t.range();
    while (!try t.pages.step(t.fd, map, t.codesAt(lo), t.codesAt(hi))) {}
    try testing.expect(t.pages.matches(t.fd, map));
    try testing.expect(!t.pages.matches(t.fd + 1, map));
    return map;
}

test "dsv41_tp table rows: mixed copies and preads match file rows at 0, 6, 20, 48 and 100 percent missing, including an LRU hit" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    const part: Shard = .{ .rank = 1, .size = 2 };
    const rows = 65_536;
    try writeRows(testing.io, td.dir, part, rows);
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    var t = try Table.openFor(a, buf[0..try td.dir.realPath(testing.io, &buf)], 1, rows, test_dim, part);
    defer t.close();
    try t.keepScales();
    t.mapFirstCodes();
    t.readCodesThrough();
    const map = try scanTestPages(&t);
    // Sixteen rows wholly inside each of 100 pages. Set the marks directly so
    // this exercises the queue even on a host which cannot evict a test file.
    var ids: [1600]u32 = undefined;
    const page = std.heap.pageSize();
    for (&ids, 0..) |*id, i| {
        const offset = (1 + i / 16) * page;
        id.* = @intCast(t.range()[0] + (offset - t.w_off + t.wlen - 1) / t.wlen + i % 16);
    }
    edec.forget();
    var old: Table.Read = .{};
    const want = try t.readSorted(a, &ids, PAR_THREADS, false, .file, false, &old);
    defer want.deinit(a);
    try expectRows(&ids, want);
    try testing.expectEqual(ids.len, old.filed);
    for ([_]usize{ 0, 6, 20, 48, 100 }) |gone| {
        for (t.pages.words) |*w| w.store(std.math.maxInt(u64), .monotonic);
        for (0..100) |i| {
            if (i * 37 % 100 >= gone) continue;
            const bit = i + 1;
            _ = t.pages.words[bit / 64].fetchAnd(~(@as(u64, 1) << @intCast(bit % 64)), .monotonic);
        }
        if (gone == 20) {
            // The first page is marked absent, the second present. Only
            // false positives count against the limit, even with no real drops.
            const sample = [_]u32{ ids[0], ids[16], ids[17], ids[18], ids[19] };
            table_back.resetRequest();
            try testing.expect(t.coldSource(map, &sample, &.{ false, false, false, false, true }) == .by_row);
            try testing.expect(!table_back.scanDue(0, 1, false));
            try testing.expect(t.coldSource(map, &sample, &.{ false, false, false, false, false }) == .file);
            try testing.expect(table_back.scanDue(0, 1, false));
        }
        var stats: Table.Read = .{};
        const got = try t.readSorted(a, &ids, PAR_THREADS, true, .{ .by_row = map }, false, &stats);
        defer got.deinit(a);
        try testing.expect(stats.by_row);
        try testing.expectEqual(gone * 16, stats.filed);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
    edec.putMisses(t.fd, ids[0..1], &.{false}, t.wlen, t.slen, 0, want.w[0..t.wlen], want.s[0..t.slen], &.{});
    var stats: Table.Read = .{};
    const got = try t.readSorted(a, &ids, PAR_THREADS, false, .{ .by_row = map }, false, &stats);
    defer got.deinit(a);
    try testing.expectEqual(ids.len - 1, stats.filed);
    try expectRows(&ids, got);
}

fn trialRows() !void {
    const Compare = struct {
        fn same(_: trial.Words) anyerror!void {}
    };
    _ = trial.begin("1");
    try trial.begins(&.{ 1, trial.magic[0], trial.magic[1], 0, 0, 1, 5 }, 0, Compare.same);
    try trial.begins(&.{ 31, 41 }, 0, Compare.same);
    _ = table_back.taken(0);
    _ = table_back.asked();
}

test "dsv41_tp table rows: a warm trial prompt keeps the fast path and the watcher publishes only after it ends" {
    const a = testing.allocator;
    var t = try openShared(.{ .rank = 0, .size = 1 });
    defer t.close();
    try t.keepScales();
    t.mapFirstCodes();
    const map = t.first_mapping orelse return error.EngramRead;
    defer _ = trial.begin(null);
    defer table_back.resetRequest();
    try trialRows();
    {
        table_back.promptEnter();
        defer table_back.promptLeave();
        t.holdCodes();
        const limit = crt.monotonicMs() + 10_000;
        while (!t.held.load(.acquire) and crt.monotonicMs() < limit) crt.sleepMs(10);
        try testing.expect(t.held.load(.acquire));
        var ids: [1024]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(i * t.rows / ids.len);
        const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = 71, .len = ids.len, .ids = &ids, .prompt_rank = 0 }}, 1, ids.len);
        defer pf.finish();
        const packet = try pf.packet(71, 0);
        try testing.expectEqual(0, packet[0]);
        try expectRows(&ids, pf.grids[0].transfers[0].local.?);
        try testing.expectEqual(0, trial.observed.took);
        const stats = table_back.taken(0);
        try testing.expectEqual(ids.len, stats.held);
        try testing.expectEqual(0, stats.filed);
        crt.sleepMs(220);
        try testing.expect(!t.pages.matches(t.fd, map));
    }
    const limit = crt.monotonicMs() + 10_000;
    while (!t.pages.matches(t.fd, map) and crt.monotonicMs() < limit) crt.sleepMs(10);
    try testing.expect(t.pages.matches(t.fd, map));
    try testing.expect(t.pages.has(t.codesAt(0), t.wlen));
    try testing.expect(t.pages.has(t.codesAt(t.rows - 1), t.wlen));
}

test "dsv41_tp table rows: a prompt after real drops at 0, 6, 20, 48 and 100 percent uses the sample then the map and counts every row" {
    const a = testing.allocator;
    defer _ = trial.begin(null);
    defer table_back.resetRequest();
    defer _ = table_back.asked();
    for ([_]usize{ 0, 6, 20, 48, 100 }) |gone| {
        var t = try openShared(.{ .rank = 1, .size = 2 });
        defer t.close();
        try t.keepScales();
        t.mapFirstCodes();
        if (!try shareOf(&t, 100 - gone)) return error.SkipZigTest;
        const lo, const hi = t.range();
        var ids: [4096]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(lo + i * (hi - lo) / ids.len);
        var present: [ids.len]bool = undefined;
        const cached = t.cachedRows(&ids, &present) orelse return error.SkipZigTest;
        if (gone != 0 and cached == ids.len) return error.SkipZigTest;
        var misses: usize = 0;
        for (0..64) |i| misses += @intFromBool(!present[i * ids.len / 64]);
        if (misses > 3) try testing.expect(t.choose(&ids, null, true) == .file);
        _ = try scanTestPages(&t);
        for (ids, present) |id, here| try testing.expectEqual(here, t.pages.has(t.codesAt(id), t.wlen));
        try trialRows();
        const at = 58_000;
        const pf = try Prefetch.start(a, &.{&t}, &.{.{ .at = at, .len = ids.len, .ids = &ids, .prompt_rank = 1 }}, 1, ids.len);
        defer pf.finish();
        const packet = try pf.packet(at, 0);
        try testing.expectEqual(0, packet[0]);
        const got = pf.grids[0].transfers[0].local.?;
        try expectRows(&ids, got);
        const stats = table_back.taken(0);
        try testing.expectEqual(ids.len, stats.filed + stats.held);
        try testing.expectEqual(if (misses > 3) ids.len - cached else 0, stats.filed);
        try testing.expectEqual(misses > 3, trial.observed.took == 4);
        try testing.expectEqual(misses > 3, table_back.asked());
        var old: Table.Read = .{};
        const want = try t.readSorted(a, &ids, PAR_THREADS, false, .file, false, &old);
        defer want.deinit(a);
        try testing.expectEqualSlices(u8, want.w, got.w);
        try testing.expectEqualSlices(u8, want.s, got.s);
    }
}

test "dsv41_tp table rows: pages lost between the sample and copy give the same bytes and a stale sample asks again" {
    const a = testing.allocator;
    var t = try openShared(.{ .rank = 0, .size = 2 });
    defer t.close();
    defer table_back.resetRequest();
    defer _ = table_back.asked();
    try t.keepScales();
    t.mapFirstCodes();
    if (!try shareOf(&t, 100)) return error.SkipZigTest;
    const map = try scanTestPages(&t);
    var ids: [1024]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * t.range()[1] / ids.len);
    try testing.expect(t.choose(&ids, null, true) == .mapped);
    if (!dropPages(t.fd, 0) or (t.cached(&ids) orelse ids.len) > ids.len / 10) return error.SkipZigTest;
    table_back.resetRequest();
    try testing.expect(t.choose(&ids, null, true) == .file);
    try testing.expect(table_back.scanDue(0, 1, false));
    // The earlier choice is already in flight. Its marked pages now fault.
    var stats: Table.Read = .{};
    const got = try t.readSorted(a, &ids, PAR_THREADS, false, .{ .by_row = map }, false, &stats);
    defer got.deinit(a);
    try testing.expectEqual(0, stats.filed);
    try expectRows(&ids, got);
}

test "dsv41_tp table back: only the lost pages of the rank's own codes are read again, only with room, and a reader that finds rows gone wakes the thread" {
    var t = try openShared(.{ .rank = 1, .size = 2 });
    defer t.close();
    const lo, const hi = t.range();
    const own = (hi - lo) * t.w_stride;
    const room = std.math.maxInt(u64);
    if (!try shareOf(&t, 100)) return error.SkipZigTest;
    try testing.expectEqual(Table.Back{}, t.bringBack(room).?);
    for ([_]usize{ 93, 40 }) |share| {
        if (!try shareOf(&t, share)) return error.SkipZigTest;
        const seen = t.bringBack(0).?;
        // The other rank's half of the file lost as much: it does not count.
        errdefer std.debug.print("table back: {d} in 100 kept, {d} of {d} bytes gone\n", .{ share, seen.gone, own });
        const kept = 100 - 100 * seen.gone / own;
        try testing.expect(kept + 6 >= share and kept <= share + 6);
        try testing.expect(seen.read == 0 and seen.short);
        const back = t.bringBack(room).?;
        try testing.expect(back.gone == seen.gone and !back.short);
        try testing.expect(back.read + std.heap.pageSize() > back.gone and back.read <= own + std.heap.pageSize());
        try testing.expectEqual(Table.Back{}, t.bringBack(room).?);
    }
    if (!table_back.fits(own, system.getNonFileMemBytes(), system.getTotalMemBytes())) return error.SkipZigTest;
    try t.keepScales();
    t.mapFirstCodes();
    t.held.store(false, .release);
    t.holdCodes();
    const Wait = struct {
        fn whole(table: *Table, ms: i64) bool {
            const until = crt.monotonicMs() + ms;
            while (crt.monotonicMs() < until) : (crt.sleepMs(20))
                if (table.held.load(.acquire) and (table.bringBack(0) orelse Table.Back{ .gone = 1 }).gone == 0) return true;
            return false;
        }
    };
    try testing.expect(Wait.whole(&t, 20_000));
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(lo + i * (hi - lo) / ids.len);
    try testing.expect(t.quickMapping(&ids, null) != null);
    if (!dropPages(t.fd, 50)) return error.SkipZigTest;
    // Nobody has asked for rows yet.
    try testing.expect(!Wait.whole(&t, 300));
    // A reader at work holds the thread up, however long it takes.
    table_back.enter();
    {
        defer table_back.leave();
        try testing.expect(t.quickMapping(&ids, null) == null);
        try testing.expect(!Wait.whole(&t, 300));
    }
    try testing.expect(Wait.whole(&t, 20_000));
    try testing.expect(t.quickMapping(&ids, null) != null);
}

/// Two tables of one rank, whose rows a prompt's or a round's reader hands over.
const HoldTest = struct {
    tables: [2]Table,

    fn open(h: *HoldTest) !void {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        try writeTable(testing.io, td.dir, null);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = buf[0..try td.dir.realPath(testing.io, &buf)];
        const sh: Shard = .{ .rank = 0, .size = 1 };
        h.tables[0] = try .openFor(testing.allocator, path, 1, test_rows, test_dim, sh);
        errdefer h.tables[0].close();
        h.tables[1] = try .openFor(testing.allocator, path, 1, test_rows, test_dim, sh);
        for (&h.tables) |*t| {
            t.openCodes();
            // Outside macOS a table opens no descriptor past the cache: a second one of its file stands in.
            if (t.cfd < 0 and !builtin.os.tag.isDarwin()) t.cfd = std.c.dup(t.fd);
        }
    }

    fn close(h: *HoldTest) void {
        for (&h.tables) |*t| t.close();
    }

    /// The first table read into the page cache to its end.
    fn hold(h: *HoldTest) void {
        h.tables[0].readCodesThrough();
    }

    const Reader = enum { prompt, round };

    fn start(h: *HoldTest, by: Reader) !*Prefetch {
        // Two tokens of two columns a table, with a repeat and out of order.
        return .start(testing.allocator, &.{ &h.tables[0], &h.tables[1] }, &.{.{ .at = 0, .len = 2, .ids = &.{ 4, 0, 3, 3, 2, 4, 1, 0 }, .prompt_rank = if (by == .prompt) 0 else null }}, 2, 256);
    }

    /// Table `layer`'s rows from the file: a read before this one can have left them in the LRU, which would hide it.
    fn rows(h: *HoldTest, layer: usize, by: Reader) !Table.Raw {
        edec.forget();
        const pf = try h.start(by);
        defer pf.finish();
        try pf.receive(0, layer, try pf.packet(0, layer));
        return pf.take(0, layer, 0);
    }

    fn reads(h: *HoldTest, layer: usize, by: Reader) !bool {
        const got = h.rows(layer, by) catch |e| return if (e == error.EngramRead) false else e;
        got.deinit(testing.allocator);
        return true;
    }

    fn expect(ok: bool, comptime what: []const u8, args: anytype) !void {
        if (ok) return;
        std.debug.print("engram hold, NOT TRUE: " ++ what ++ "\n", args);
        return error.TestUnexpectedResult;
    }
};

test "dsv41_tp engram hold: with the first table held a prompt gets the same rows in the same order, the later table's past the cache" {
    const a = testing.allocator;
    var h: HoldTest = undefined;
    try h.open();
    defer h.close();
    for (&h.tables, 0..) |*t, i| try HoldTest.expect(t.cfd >= 0, "table {d} has a descriptor past the cache", .{i});
    const want = [2][4]u32{ .{ 4, 0, 2, 4 }, .{ 3, 3, 1, 0 } };
    for ([_]bool{ false, true }) |held| {
        if (held) h.hold();
        for ([_]HoldTest.Reader{ .prompt, .round }) |by| for (want, 0..) |ids, layer| {
            const got = try h.rows(layer, by);
            defer got.deinit(a);
            const plain = try h.tables[layer].read(a, &ids);
            defer plain.deinit(a);
            try HoldTest.expect(std.mem.eql(u8, plain.w, got.w), "table {d}'s codes are the file's, held {}", .{ layer, held });
            try HoldTest.expect(std.mem.eql(u8, plain.s, got.s), "table {d}'s scales are the file's, held {}", .{ layer, held });
            // `writeTable`: a row's first code names the row.
            for (ids, 0..) |id, i| try HoldTest.expect(got.w[i * test_dim] == id * 40 % 251, "table {d}'s place {d} holds row {d}, held {}", .{ layer, i, id, held });
        };
    }
    // Only the later table reads through the descriptor past the cache: with an empty file there, that table alone fails.
    const cfds = [2]c_int{ h.tables[0].cfd, h.tables[1].cfd };
    const empty = crt.openRead("/dev/null");
    defer crt.close(empty);
    for (&h.tables) |*t| t.cfd = empty;
    defer for (&h.tables, cfds) |*t, fd| {
        t.cfd = fd;
    };
    // The same once other memory has pushed the first table out: read through the cache then, the later one would take its place for good.
    for ([_]bool{ false, true }) |pushed| {
        if (pushed and !(dropPages(h.tables[0].fd, 0) and h.tables[0].cached(&.{ 0, 4 }) == 0)) return error.SkipZigTest;
        for ([_]HoldTest.Reader{ .prompt, .round }) |by| {
            try HoldTest.expect(!try h.reads(1, by), "the later table reads past the cache for a {t}, pushed out {}, and a short read fails", .{ by, pushed });
            try HoldTest.expect(try h.reads(0, by), "the first table reads through the page cache for a {t}, pushed out {}", .{ by, pushed });
        }
    }
}

test "dsv41_tp engram hold: a first table that could not be read is not held, and prompts read as before" {
    var h: HoldTest = undefined;
    try h.open();
    defer h.close();
    const at = h.tables[0].w_off;
    h.tables[0].w_off = 1 << 40;
    h.hold();
    h.tables[0].w_off = at;
    try HoldTest.expect(!h.tables[0].held.load(.acquire), "a table that was not read is not held", .{});
    const cfd = h.tables[1].cfd;
    const empty = crt.openRead("/dev/null");
    defer crt.close(empty);
    h.tables[1].cfd = empty;
    defer h.tables[1].cfd = cfd;
    for (0..2) |layer| for ([_]HoldTest.Reader{ .prompt, .round }) |by| try HoldTest.expect(try h.reads(layer, by), "table {d} reads as before for a {t}", .{ layer, by });
}

test "dsv41_tp engram hold: a prompt cancelled under its reads and a model unloaded under the hold leave nothing behind" {
    var h: HoldTest = undefined;
    try h.open();
    defer h.close();
    h.tables[0].holdCodes();
    const pf = try h.start(.prompt);
    pf.finish();
}

/// An int32 that MLX is still making until `open`, on a stream of its own.
const Gate = struct {
    open: std.atomic.Value(bool) = .init(false),
    word: i32 = 0,
    stream: mlx.mlx_stream = undefined,

    fn pick(g: *Gate, id: i32) !mlx.mlx_array {
        g.word = id;
        g.stream = mlx.mlx_stream_new_device(mlx.mlx_device_new_type(.cpu, 0));
        const raw = try @import("late_array.zig").bytes(.{ .ctx = g, .fill = &fill, .free = &free }, @sizeOf(i32), g.stream);
        defer _ = mlx.mlx_array_free(raw);
        var x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_view(&x, raw, .int32, g.stream));
        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{x}, 1);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_async_eval(vec));
        return x;
    }

    fn close(g: *Gate) void {
        g.open.store(true, .release);
        _ = mlx.mlx_synchronize(g.stream);
        _ = mlx.mlx_stream_free(g.stream);
    }

    fn fill(ctx: *anyopaque, out: []u8) void {
        const g: *Gate = @ptrCast(@alignCast(ctx));
        while (!g.open.load(.acquire)) std.Thread.yield() catch {};
        @memcpy(out, std.mem.asBytes(&g.word));
    }

    fn free(_: *anyopaque) void {}
};

test "dsv41_tp ahead: both tables' rows of a pick made after their graph was submitted come without the host, a refusal reaches both ranks" {
    const late = @import("late_rows.zig");
    const a = testing.allocator;
    const nc = 8;
    // Each table's rows of the token.
    const ids = [2][nc]u32{ .{ 0, 4, 1, 2, 1, 3, 4, 2 }, .{ 3, 3, 0, 1, 4, 2, 0, 1 } };
    const Wire = struct {
        /// The other rank's part, and this rank's place.
        var other: mlx.mlx_array = undefined;
        var rank: usize = 0;

        fn gather(x: mlx.mlx_array) !mlx.mlx_array {
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            const two = mlx.mlx_vector_array_new_data(&if (rank == 0) [2]mlx.mlx_array{ x, other } else [2]mlx.mlx_array{ other, x }, 2);
            defer _ = mlx.mlx_vector_array_free(two);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, two, 0, s));
            return o;
        }
    };
    var whole = try openTest(null, .{ .rank = 0, .size = 2 });
    defer whole.close();
    whole.split = null;
    // A token's read as the plugin's `startRow` does it.
    const Read = struct {
        fn of(tables: *[2]Table, at: usize) !*Prefetch {
            return .start(std.heap.c_allocator, &.{ &tables[0], &tables[1] }, &.{.{ .at = at, .len = 1, .ids = @ptrCast(&ids) }}, nc, 32);
        }
        fn start(s: *const late.Source, picked: []const u32) !*Prefetch {
            try testing.expectEqualSlices(u32, &.{5}, picked);
            return of(@ptrCast(@alignCast(s.ctx)), s.at);
        }
    };
    defer late.planted = .none;
    // `host`: the host saw the pick first. `alone`: it never says anything, as when MLX holds it in a submission. `unread`: the
    // second table's rows cannot be read. `slow`: rows come 20 ms late.
    // `alone` often: each time two of MLX's threads look for the pick at once.
    const End = enum { alone, host, unread, dropped, slow };
    const ends = @as([40]End, @splat(.alone)) ++ [_]End{ .host, .unread, .dropped, .slow };
    for (0..2) |r| for (ends) |end| {
        // Opened anew: rows read before come from the cache of decode rows, whatever the file says.
        var tables: [2][2]Table = undefined;
        for (&tables, 0..) |*pair, k| for (pair) |*t| {
            t.* = try openTest(null, .{ .rank = @intCast(k), .size = 2 });
        };
        defer for (&tables) |*pair| for (pair) |*t| t.close();
        defer Prefetch.quiet();
        const z = late.Shape.of(&tables[0][0], nc).?;
        const peer = try Read.of(&tables[1 - r], 7);
        defer peer.finish();
        Wire.rank = r;
        if (end == .unread) tables[r][1].w_off = 1 << 40;
        late.planted = if (end == .slow) .slow else .none;

        // The pick hangs on a read that ends when the test says so.
        var gate: Gate = .{};
        const l = try late.Late.open(std.heap.c_allocator, &.{ z, z }, .{ .ctx = &tables[r], .start = &Read.start, .at = 7 }, try gate.pick(5));
        defer gate.close();
        var held: [2][3]mlx.mlx_array = undefined;
        for (&held, 0..) |*h, ek| {
            _ = try peer.packet(7, ek);
            const bytes = try a.alloc(u8, z.part());
            defer a.free(bytes);
            z.fillPart(&peer.grids[0].transfers[ek], bytes);
            Wire.other = mlx.mlx_array_new_data(bytes.ptr, &[_]c_int{@intCast(bytes.len)}, 1, .uint8);
            defer _ = mlx.mlx_array_free(Wire.other);
            try l.send(ek, &Wire.gather);
            for (h, [_]mlx.mlx_array{ l.rows[ek].w, l.rows[ek].s, l.rows[ek].told }) |*to, x| {
                to.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(to, x));
            }
        }
        defer for (held) |h| for (h) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const vec = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{ held[0][0], held[0][1], held[1][0], held[1][1] }, 4);
        defer _ = mlx.mlx_vector_array_free(vec);
        // Runs on MLX's threads, and waits there.
        try mlx.check(mlx.mlx_async_eval(vec));
        for (held) |h| {
            var there = true;
            try mlx.check(mlx._mlx_array_is_available(&there, h[0]));
            try testing.expect(!there);
        }
        switch (end) {
            .alone, .unread, .slow => gate.open.store(true, .release),
            .host => l.settle(&.{5}),
            .dropped => {},
        }
        if (end != .dropped and end != .host) for (held) |h| try mlx.check(mlx.mlx_array_eval(h[2]));
        l.taken = end != .dropped;
        l.close();
        gate.open.store(true, .release);
        for (held, ids, 0..) |h, of, ek| {
            if (end == .dropped or (end == .unread and ek == 1)) {
                var told: [2]late.Status = @splat(.there);
                told[r] = .failed;
                try testing.expectEqual(told, try late.Late.said(&.{h[2]}));
                continue;
            }
            const want = try whole.read(a, &of);
            defer want.deinit(a);
            try testing.expectEqual([2]late.Status{ .there, .there }, try late.Late.said(&.{h[2]}));
            for (h[0..2]) |x| try mlx.check(mlx.mlx_array_eval(x));
            try testing.expectEqualSlices(c_int, &.{ nc, test_dim / 4 }, mlx.getShape(h[0]));
            try testing.expectEqualSlices(u8, want.w, mlx.mlx_array_data_uint8(h[0]).?[0..want.w.len]);
            try testing.expectEqualSlices(u8, want.s, mlx.mlx_array_data_uint8(h[1]).?[0..want.s.len]);
        }
    };
}

test "dsv41_tp ahead: the places name each row's codes, scales and biases in the rank's part that holds them" {
    const late = @import("late_rows.zig");
    for ([_]bool{ false, true }) |affine| {
        const z: late.Shape = .{ .nc = 3, .wlen = 8, .slen = 2, .affine = affine };
        const rec: usize = if (affine) 12 else 10;
        var bytes: [2][40]u8 = @splat(@splat(0));
        // Rank r's row k holds r, k and the byte's number in one.
        for (&bytes, 0..) |*b, r| for (0..3) |k| for (0..rec) |c| {
            b[4 + k * rec + c] = @intCast(1 + r * 100 + k * 20 + c);
        };
        const Slot = Prefetch.Slot;
        var slots = [_]Slot{ .{ .owner = 1, .index = 2 }, .{ .owner = 0, .index = 1 }, .{ .owner = 1, .index = 0 } };
        var parts: [128]u8 = undefined;
        const n = z.part();
        for (&bytes, 0..) |*b, r| {
            const x: Prefetch.Transfer = .{ .bytes = b[0 .. 4 + 3 * rec] };
            z.fillPart(&x, parts[r * n ..][0..n]);
        }
        var places: [64]i32 = undefined;
        z.fillPlaces(&.{ .slots = &slots }, &places);
        for (slots, 0..) |sl, j| for (0..rec) |c| {
            const at: usize = if (c < 8)
                4 * @as(usize, @intCast(places[j * 2 + c / 4])) + c % 4
            else if (c < 10)
                @intCast(places[6 + j * 2 + c - 8])
            else
                @intCast(places[12 + j * 2 + c - 10]);
            try testing.expectEqual(1 + @as(usize, sl.owner) * 100 + sl.index * 20 + c, parts[at]);
        };
    }
}

test "dsv41_tp ahead: a row the drive hands over too late is told to both ranks when the wait ends, and nobody waits for its read" {
    const late = @import("late_rows.zig");
    const nc = 8;
    const ids = [nc]u32{ 0, 4, 1, 2, 1, 3, 4, 2 };
    const Slow = struct {
        /// The drive hands the rows over.
        var ready: std.atomic.Value(bool) = .init(false);
        var other: mlx.mlx_array = undefined;
        var place: usize = 0;

        /// A read under way until `ready`.
        fn start(s: *const late.Source, _: []const u32) !*Prefetch {
            const t: *Table = @ptrCast(@alignCast(s.ctx));
            const pf = try Prefetch.start(std.heap.c_allocator, &.{t}, &.{.{ .at = 7, .len = 1, .ids = &ids }}, nc, 32);
            _ = try pf.packet(7, 0);
            while (!pf.ended.load(.acquire)) std.Thread.yield() catch {};
            pf.ended.store(false, .release);
            _ = Prefetch.running.fetchAdd(1, .monotonic);
            pf.grids[0].transfers[0].state.store(Prefetch.pending, .release);
            const thread = try std.Thread.spawn(.{}, struct {
                fn f(to: *Prefetch) void {
                    while (!ready.load(.acquire)) std.Thread.yield() catch {};
                    to.grids[0].transfers[0].state.store(Prefetch.done, .release);
                    to.ended.store(true, .release);
                    _ = Prefetch.running.fetchSub(1, .release);
                }
            }.f, .{pf});
            thread.detach();
            return pf;
        }
        fn gather(x: mlx.mlx_array) !mlx.mlx_array {
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            const two = mlx.mlx_vector_array_new_data(&if (place == 0) [2]mlx.mlx_array{ x, other } else [2]mlx.mlx_array{ other, x }, 2);
            defer _ = mlx.mlx_vector_array_free(two);
            var o = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&o, two, 0, s));
            return o;
        }
    };
    var tables: [2]Table = undefined;
    for (&tables, 0..) |*t, k| t.* = try openTest(null, .{ .rank = @intCast(k), .size = 2 });
    defer for (&tables) |*t| t.close();
    const z = late.Shape.of(&tables[0], nc).?;
    // The step that runs again reads as every other step does: it waits past that limit, and has its rows.
    {
        Slow.ready.store(false, .release);
        const src: late.Source = .{ .ctx = &tables[0], .start = &Slow.start, .at = 7 };
        const t0 = round_gaps.now();
        const pf = try Slow.start(&src, &.{5});
        const drive = try std.Thread.spawn(.{}, struct {
            fn f() void {
                _ = std.c.nanosleep(&.{ .sec = 0, .nsec = late.Late.most_ns + 100 * std.time.ns_per_ms }, null);
                Slow.ready.store(true, .release);
            }
        }.f, .{});
        defer drive.join();
        const sent = try pf.packet(7, 0);
        try testing.expect(round_gaps.now() - t0 > late.Late.most_ns);
        try testing.expect(sent.len > 4 and sent[0] == 0);
        while (!pf.ended.load(.acquire)) std.Thread.yield() catch {};
        pf.finish();
    }
    // A step runs on the rows, or the layers begun on them are thrown away: then not even the wait's end is waited for.
    for (0..2) |r| for ([_]bool{ true, false }) |taken| {
        Slow.ready.store(false, .release);
        Slow.place = r;
        const there = try testing.allocator.alloc(u8, z.part());
        defer testing.allocator.free(there);
        @memset(there, 0);
        Slow.other = mlx.mlx_array_new_data(there.ptr, &[_]c_int{@intCast(there.len)}, 1, .uint8);
        defer _ = mlx.mlx_array_free(Slow.other);
        var gate: Gate = .{};
        const l = try late.Late.open(std.heap.c_allocator, &.{z}, .{ .ctx = &tables[r], .start = &Slow.start, .at = 7 }, try gate.pick(5));
        defer gate.close();
        try l.send(0, &Slow.gather);
        var told = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(told);
        try mlx.check(mlx.mlx_array_set(&told, l.rows[0].told));
        gate.open.store(true, .release);
        l.settle(&.{5});
        const t0 = round_gaps.now();
        l.taken = taken;
        l.close();
        const closed = round_gaps.now() - t0;
        var want: [2]late.Status = @splat(.there);
        want[r] = .slow;
        try testing.expectEqual(want, try late.Late.said(&.{ .{ .ctx = null }, told }));
        const waited = round_gaps.now() - t0;
        const most = late.Late.most_ns;
        try testing.expect(closed < most / 2);
        try testing.expect(if (taken) waited > most / 2 and waited < 4 * most else waited < most / 2);
        // The read is still under way: it is kept, and freed once it has ended.
        Prefetch.reap();
        try testing.expect(Prefetch.running.load(.acquire) == 1);
        Slow.ready.store(true, .release);
        Prefetch.quiet();
        try testing.expect(Prefetch.parked.load(.acquire) == null);
    };
}
