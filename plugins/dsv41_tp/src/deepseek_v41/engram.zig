//! DeepSeek-V4.1 Engram: the n-gram hash of DeepSeek's `inference/engram.py`,
//! the on-disk tables it indexes, and the gated add into the residual stream.
//! The codes stay on disk. A split MXFP8 table can keep its scales in RAM for prompt reads.
//! copied_from: mlx-serve src/plugins/deepseek_v41/engram.zig at 60ae12c3 (trimmed).
const std = @import("std");
const builtin = @import("builtin");
const log = @import("mlx_serve").log;
const crt = @import("mlx_serve").util.crt;
const mlx = @import("mlx_serve").mlx;
const Shard = shard_mod.Shard;
const Config = @import("config.zig").Config;
const shard_mod = @import("mlx_serve").weights.shard;
const table_files = @import("../engram_table.zig");
const QuantMode = @import("mlx_serve").quant.params.QuantMode;
const eg_read = @import("prompt/engram_read.zig");
const edir = @import("prompt/engram_direct.zig");
const edec = @import("decode/engram_decode.zig");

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
    scales: []const u8 = &.{},
    /// The first table's optional pageable view, owned from load until all readers join at unload.
    first_mapping: ?eg_read.Mapping = null,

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

    fn wfd(self: *const Table) c_int {
        return if (self.past_cache.load(.acquire)) self.cfd else self.fd;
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
        edec.forget();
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

    fn recordBytes(self: *const Table) usize {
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

    /// The sorted `ids`' rows through the LRU, the misses on up to `cap` threads a run of file offsets each; `pooled` on
    /// dispatch workers. `mapping`: the codes copied from the table's kept mapping.
    fn readSorted(self: *const Table, gpa: std.mem.Allocator, ids: []const u32, cap: usize, pooled: bool, mapping: ?eg_read.Mapping) !Raw {
        const n = ids.len;
        const raw = try self.allocRaw(gpa, n);
        errdefer raw.deinit(gpa);
        if (n == 0) return raw;
        if (!self.owns(ids[0]) or !self.owns(ids[n - 1])) return error.EngramRead;
        const ok = try gpa.alloc(bool, n);
        defer gpa.free(ok);
        const hits = edec.take(self.fd, ids, self.wlen, self.slen, if (self.mode == .affine) self.slen else 0, raw.w, raw.s, raw.b, ok);
        if (hits == n) return raw;
        const Runs = struct {
            t: *const Table,
            ids: []const u32,
            raw: Raw,
            ok: []const bool,
            bad: std.atomic.Value(bool) = .init(false),
            parts: usize,
            mapped: ?eg_read.Mapping,
            fn part(ctx: ?*anyopaque, k: usize) callconv(.c) void {
                const r: *@This() = @ptrCast(@alignCast(ctx.?));
                r.go(k * r.ids.len / r.parts, (k + 1) * r.ids.len / r.parts);
            }
            fn go(r: *@This(), first: usize, last: usize) void {
                var sb: edir.Block = .{};
                var bb: edir.Block = .{};
                const tb = r.t;
                const rec = tb.records();
                const codes_fd = tb.wfd();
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
                        } else if (!edir.readRow(codes_fd, w, off)) break :blk false;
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
        const parts = std.math.clamp(n / PAR_ROWS_PER_THREAD, 1, cap);
        var runs: Runs = .{ .t = self, .ids = ids, .raw = raw, .ok = ok, .parts = parts, .mapped = mapping };
        // Reuse dispatch workers for the first table's short deadlines. Each run owns its row status and bytes.
        if (builtin.os.tag.isDarwin() and parts > 1 and pooled) {
            dispatch_apply_f(parts, dispatch_get_global_queue(qos_user_initiated, 0), &runs, Runs.part);
            if (runs.bad.load(.acquire)) return error.EngramRead;
            return raw;
        }
        var threads: [PAR_THREADS]?std.Thread = @splat(null);
        for (threads[1..parts], 1..) |*slot, k| slot.* = std.Thread.spawn(.{}, Runs.go, .{ &runs, k * n / parts, (k + 1) * n / parts }) catch null;
        runs.go(0, n / parts);
        for (threads[1..parts], 1..) |th, k| {
            if (th) |thread| thread.join() else runs.go(k * n / parts, (k + 1) * n / parts);
        }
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
    fn readDecode(self: *const Table, gpa: std.mem.Allocator, ids: []const u32) !Raw {
        if (ids.len > HELD_ROWS) return self.read(gpa, ids);
        const raw = try self.allocRaw(gpa, ids.len);
        errdefer raw.deinit(gpa);
        var job: Job = .{ .t = self, .ids = ids, .w = raw.w, .s = raw.s, .b = raw.b };
        try self.readHeld(&job);
        return raw;
    }

    /// `job`'s rows (at most `HELD_ROWS`) the LRU holds copied out of it, the others read on the LRU's
    /// pool, each read (a repacked table's record, else a row's codes, scales or biases) a work item, then put in the LRU.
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
        const rest: Job.Parts = .{ .job = job, .pos = pos[0..np], .parts = parts };
        edec.parallel(&rest, np * parts, Job.Parts.one);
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
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(&out, wa, sa, ba, mlx.mlx_optional_int.some(@intCast(self.group_size)), mlx.mlx_optional_int.some(@intCast(self.bits)), self.mode.cstr(), .{ .ctx = null }, .{ .value = .float32, .has_value = true }, s));
        return out;
    }

    /// How many of `ids`' code rows the page cache holds, asked of the kernel (`mincore` over a mapping of the codes):
    /// nothing is read and no page is brought in. A table read past the cache holds none. Null when the kernel
    /// cannot be asked.
    pub fn cached(self: *const Table, ids: []const u32) ?usize {
        if (comptime builtin.os.tag == .windows) return null;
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
        for (ids) |id| {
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
                    0 => edir.readRow(t.wfd(), j.w[k * t.wlen ..][0..t.wlen], t.codesAt(r)) and
                        (t.scales.len == 0 or t.heldScales(j.s[k * t.slen ..][0..t.slen], r)),
                    1 => edir.readRow(t.fd, j.s[k * t.slen ..][0..t.slen], t.scalesAt(r)),
                    else => edir.readRow(t.fd, j.b[k * t.slen ..][0..t.slen], t.biasesAt(r)),
                };
            }
        };
        /// Every `stride`-th row from `first`, read past the page cache: preads run in parallel where faults on one
        /// mapping would serialize.
        fn run(self: *Job, first: usize, stride: usize) bool {
            const t = self.t;
            const rec = t.records();
            var i = first;
            while (i < self.ids.len) : (i += stride) {
                const r: u64 = self.ids[i];
                if (rec) {
                    // a repacked table: the row's record, its codes then its scales, in one read
                    if (!t.owns(r) or !edir.readRecord(t.fd, self.w[i * t.wlen ..][0..t.wlen], self.s[i * t.slen ..][0..t.slen], t.codesAt(r))) {
                        self.bad.store(true, .release);
                        return false;
                    }
                    continue;
                }
                if (!t.owns(r) or
                    !edir.readRow(t.wfd(), self.w[i * t.wlen ..][0..t.wlen], t.codesAt(r)) or
                    !edir.readRow(t.fd, self.s[i * t.slen ..][0..t.slen], t.scalesAt(r)) or
                    (t.mode == .affine and !edir.readRow(t.fd, self.b[i * t.slen ..][0..t.slen], t.biasesAt(r))))
                {
                    self.bad.store(true, .release);
                    return false;
                }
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
        };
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
        for (self.grids) |*g| for (g.transfers, 0..) |*x, layer| {
            if (self.stop.load(.acquire)) return;
            const ok = if (self.prepare(g, layer, x)) |_| true else |_| false;
            x.state.store(if (ok) done else failed, .release);
        };
        if (self.first_read) self.warmFirstMapping();
    }

    /// Each rank sorts the same hashes. A slot names either a local read or a record in its owner's segment.
    const Slot = packed struct(u32) { owner: u4, index: u28 };
    const Transfer = struct {
        state: std.atomic.Value(u8) = .init(pending),
        local: ?Table.Raw = null,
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
        // A failed read still joins the same gather. Its status word fails the layer on every rank.
        const width = t.recordBytes();
        x.bytes = try a.alloc(u8, 4 + std.mem.alignForward(usize, std.mem.max(usize, &counts) * width, 4));
        @memset(x.bytes, 0);
        x.local = self.readOwned(t, g, ids[0..n]) catch {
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

    fn readOwned(self: *Prefetch, t: *const Table, g: *Grid, ids: []const u32) !Table.Raw {
        if (g.prompt_rank == null) return t.readDecode(self.gpa, ids);
        var sample: [32]u32 = undefined;
        const n = @min(ids.len, sample.len);
        for (sample[0..n], 0..) |*id, i| id.* = ids[i * ids.len / n];
        const warm = self.first_read and g.at == 0 and n > 0 and (t.cached(sample[0..n]) orelse 0) == n;
        const map = if (warm) t.first_mapping else null;
        return t.readSorted(self.gpa, ids, if (warm) 1 else PAR_THREADS, g.first, map);
    }

    fn group(self: *Prefetch, at: usize) !*Grid {
        for (self.grids) |*g| if (g.at == at) return g;
        return error.EngramRead;
    }

    pub fn packet(self: *Prefetch, at: usize, layer: usize) ![]const u8 {
        const x = &(try self.group(at)).transfers[layer];
        while (x.state.load(.acquire) == pending) std.Thread.yield() catch {};
        if (x.state.load(.acquire) != done) return error.EngramRead;
        return x.bytes;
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
/// The most ids a decode read takes through the LRU (`Table.readHeld`): 64 rows at up to 32 columns (the release: 24).
const HELD_ROWS = 64 * 32;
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
    const lo, const hi = if (part) |sh| table_files.rowRange(sh, test_rows) else [2]u64{ 0, test_rows };
    const n: usize = @intCast(hi - lo);
    var meta_buf: [256]u8 = undefined;
    const meta = if (part) |sh| try std.fmt.bufPrint(&meta_buf, "\"__metadata__\":{{\"mlx_serve.tensor_part\":\"{d}/{d}\",\"mlx_serve.tensor_cut\":\"t.weight,t.scale\",\"mlx_serve.engram_rows.t.weight\":\"{d}\"}},", .{ sh.rank, sh.size, test_rows }) else "";
    var hdr_buf: [512]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "{{{s}\"t.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},64],\"data_offsets\":[0,{d}]}},\"t.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},2],\"data_offsets\":[{d},{d}]}}}}", .{ meta, n, n * 64, n, n * 64, n * 66 });
    var file: [8 + 512 + test_rows * 66]u8 = undefined;
    std.mem.writeInt(u64, file[0..8], hdr.len, .little);
    @memcpy(file[8..][0..hdr.len], hdr);
    const data = file[8 + hdr.len ..][0 .. n * 66];
    // Every byte names its row and place, so a row taken from another offset shows.
    for (0..n) |i| {
        const row = lo + i;
        for (data[i * 64 ..][0..64], 0..) |*b, c| b.* = @intCast((row * 40 + c) % 251);
        for (data[n * 64 + i * 2 ..][0..2], 0..) |*b, c| b.* = @intCast(120 + row * 2 + c);
    }
    try dir.createDirPath(io, "engram");
    try dir.writeFile(io, .{ .sub_path = "engram/t.safetensors", .data = file[0 .. 8 + hdr.len + data.len] });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{}}" });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"omlx_deepseek_v41\":{\"engram_tables\":{\"language_model.layers.1.engram.embed\":" ++
        "{\"weight_key\":\"t.weight\",\"weight_file\":\"engram/t.safetensors\",\"scale_key\":\"t.scale\",\"scale_file\":\"engram/t.safetensors\",\"bits\":null}}}}" });
}

fn openTest(part: ?Shard, rank: Shard) !Table {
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
        var packets: [2][]const u8 = undefined;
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
        const wire = try std.mem.concat(a, u8, &packets);
        defer a.free(wire);
        for (readers, 0..) |pf, r| {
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
