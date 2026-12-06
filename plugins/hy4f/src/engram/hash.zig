//! Hy4-flash Engram hash: token ids to the 16 table rows per token (2-grams and 3-grams, 8 heads each).
//! Reference: transformers `HYV4FlashEngramLayer.draw_hash_multipliers`, `hash_ngrams` and
//! `HYV4FlashTextModel.build_ngram_tokens`; exllamav3 dev 2d79ab55 `engram_multipliers` and `ngram_hash_cpu` (the
//! parity oracle; Hy4 builds its tables with `ngram_segment = False`: the boundary id is -1, which no token carries, so an
//! n-gram spans a literal pad token as transformers' does; positions before the sequence read the pad's compressed id).
//! copied_from: src/plugins/deepseek_v41/engram.zig@c60de411 (NumpyRng 26-112 unchanged; Hash 116-190)
//! Edits to Hash: the prime moduli come from the config (`engram_layer_head_vocab_sizes`), not a prime search; the
//! multipliers are drawn with `seed + 10007 * layer_id` (one-based id); no DEAD image block.

const std = @import("std");

pub const MAX_LAYERS = 4;
pub const MAX_NGRAM = 3;
pub const MAX_HEADS = 8;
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

/// `draw_hash_multipliers`: `default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=n) * 2 + 1` with
/// `half_bound = int64max // compressed_vocab // 2` (the `_init_weights` rule: the compressed vocab is the loaded
/// `lookup_table`'s max + 1; exllamav3 draws with the same `cvs`).
pub fn multipliers(seed: u32, layer_id: u32, compressed_vocab: u64, out: []u64) !void {
    const half_bound = @max(1, (@as(u64, std.math.maxInt(i64)) / compressed_vocab) / 2);
    // numpy takes its 32-bit arms below this; Hy4's vocab (92,620) keeps every layer above it.
    if (half_bound <= 1 << 32) return error.EngramGeometry;
    var rng = NumpyRng.init(seed + 10007 * layer_id);
    for (out) |*m| m.* = rng.below(half_bound) * 2 + 1;
}

/// The per-layer hash constants: one odd multiplier per lookback, one prime modulus per (n-gram order, head), and each
/// head's first row in the layer's table (n-gram-major, the order `hash_ngrams` concatenates the heads in).
pub const Hash = struct {
    n_layers: u32,
    max_ngram: u32,
    heads: u32,
    /// The pad token's compressed id: what positions before the sequence start read.
    pad: u32,
    mult: [MAX_LAYERS][MAX_NGRAM]u64 = @splat(@splat(0)),
    moduli: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    offsets: [MAX_LAYERS][MAX_COLS]u64 = @splat(@splat(0)),
    /// Rows of each layer's table: the sum of its moduli.
    table_rows: [MAX_LAYERS]u64 = @splat(0),

    /// `layer_ids` one-based (config `engram_layer_ids`); `moduli[l]` the layer's `max_ngram - 1` orders of `heads`
    /// sizes, flattened n-gram-major.
    pub fn init(layer_ids: []const u32, moduli: []const []const u64, max_ngram: u32, heads: u32, seed: u32, compressed_vocab: u64, pad: u32) !Hash {
        if (layer_ids.len == 0 or layer_ids.len > MAX_LAYERS or moduli.len != layer_ids.len) return error.EngramGeometry;
        if (max_ngram < 2 or max_ngram > MAX_NGRAM or heads == 0 or heads > MAX_HEADS) return error.EngramGeometry;
        if (pad >= compressed_vocab) return error.EngramGeometry;
        var h: Hash = .{ .n_layers = @intCast(layer_ids.len), .max_ngram = max_ngram, .heads = heads, .pad = pad };
        const nc = h.cols();
        for (layer_ids, moduli, 0..) |id, mods, l| {
            if (mods.len != nc) return error.EngramGeometry;
            try multipliers(seed, id, compressed_vocab, h.mult[l][0..max_ngram]);
            var off: u64 = 0;
            for (mods, 0..) |p, c| {
                if (p < 2 or p > std.math.maxInt(u32)) return error.EngramGeometry;
                h.moduli[l][c] = p;
                h.offsets[l][c] = off;
                off += p;
            }
            if (off > std.math.maxInt(u32)) return error.EngramGeometry;
            h.table_rows[l] = off;
        }
        return h;
    }

    pub fn cols(self: *const Hash) u32 {
        return (self.max_ngram - 1) * self.heads;
    }

    /// Global table rows of the n-grams ending at each of `ids` (compressed), which follow `hist` (the sequence's
    /// earlier compressed ids; only its last `max_ngram - 1` matter, and `hist.len` short of that means the sequence
    /// starts there). `out` is `[ids.len][n_layers][cols]`.
    pub fn rows(self: *const Hash, hist: []const u32, ids: []const u32, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * self.n_layers * nc);
        for (ids, 0..) |_, i| {
            const toks = self.window(hist, ids, i);
            for (0..self.n_layers) |l| self.fill(l, &toks, out[(i * self.n_layers + l) * nc ..][0..nc]);
        }
    }

    /// `rows` for Engram layer `l` alone: `out` `[ids.len][cols]`, the values `rows` writes at that layer (the same
    /// window and arithmetic), so a forward's first layer is hashed, and its reads queued, before the others.
    pub fn rowsLayer(self: *const Hash, hist: []const u32, ids: []const u32, l: usize, out: []u32) void {
        const nc = self.cols();
        std.debug.assert(out.len == ids.len * nc);
        for (ids, 0..) |_, i| {
            const toks = self.window(hist, ids, i);
            self.fill(l, &toks, out[i * nc ..][0..nc]);
        }
    }

    /// The n-gram window ending at `ids[i]`: the current token first, then its lookbacks.
    fn window(self: *const Hash, hist: []const u32, ids: []const u32, i: usize) [MAX_NGRAM]u64 {
        const pos = hist.len + i;
        var toks: [MAX_NGRAM]u64 = undefined;
        for (0..self.max_ngram) |s| {
            toks[s] = if (pos < s) self.pad else if (pos - s >= hist.len) ids[pos - s - hist.len] else hist[pos - s];
        }
        return toks;
    }

    /// Layer `l`'s `cols` rows of one window into `dst`.
    fn fill(self: *const Hash, l: usize, toks: *const [MAX_NGRAM]u64, dst: []u32) void {
        var rolling = toks[0] *% self.mult[l][0];
        for (1..self.max_ngram) |k| {
            rolling ^= toks[k] *% self.mult[l][k];
            for (0..self.heads) |hd| {
                const c = (k - 1) * self.heads + hd;
                dst[c] = @intCast(rolling % self.moduli[l][c] + self.offsets[l][c]);
            }
        }
    }
};

/// The frozen normalized-vocabulary map (`lookup_table`, I32): token id to compressed id. Ids outside the map read as
/// the pad token (`hash_ngrams`: `where(tokens < table_size, table[tokens], table[pad_id])`; exllamav3 `_prepare_ids`).
pub const TokenMap = struct {
    map: []const u32,
    pad_id: u32,
    /// The compressed vocab (`max(map) + 1`) the multipliers are drawn from.
    compressed_vocab: u64,

    /// `table` is borrowed. Refuses a map that does not cover the pad id or holds a negative id.
    pub fn init(gpa: std.mem.Allocator, table: []const i32, pad_id: u32) !TokenMap {
        if (pad_id >= table.len) return error.EngramTokenMap;
        const m = try gpa.alloc(u32, table.len);
        var hi: u32 = 0;
        for (m, table) |*d, v| {
            if (v < 0) {
                gpa.free(m);
                return error.EngramTokenMap;
            }
            d.* = @intCast(v);
            hi = @max(hi, d.*);
        }
        return .{ .map = m, .pad_id = pad_id, .compressed_vocab = @as(u64, hi) + 1 };
    }

    pub fn deinit(self: *TokenMap, gpa: std.mem.Allocator) void {
        gpa.free(self.map);
    }

    pub fn pad(self: *const TokenMap) u32 {
        return self.map[self.pad_id];
    }

    pub fn of(self: *const TokenMap, token: i64) u32 {
        if (token < 0 or token >= self.map.len) return self.map[self.pad_id];
        return self.map[@intCast(token)];
    }
};

// ── tests ──
// The vectors (testdata/hash_vectors.json) come from testdata/gen_hash_vectors.py: NumPy running the
// transformers rule (hf_*, exllamav3 dev's: no segment at the pad) and our earlier exllamav3 fork's (exl3_*: the pad
// ends a segment) on the 2.25bpw pack's own lookup_table, multipliers and moduli.

const testing = std.testing;

const Vectors = struct {
    cvs: u64,
    pad_id: u32,
    pad_c: u32,
    seed: u32,
    mults: std.json.Value,
    mults_extra: std.json.Value,
    vectors: std.json.Value,
    moduli: std.json.Value,
};

fn loadVectors(a: std.mem.Allocator) !Vectors {
    return std.json.parseFromSliceLeaky(Vectors, a, @embedFile("testdata/hash_vectors.json"), .{ .ignore_unknown_fields = true });
}

fn u64sOf(a: std.mem.Allocator, v: std.json.Value) ![]u64 {
    const out = try a.alloc(u64, v.array.items.len);
    for (out, v.array.items) |*o, x| o.* = @intCast(x.integer);
    return out;
}

fn u32sOf(a: std.mem.Allocator, v: std.json.Value) ![]u32 {
    const out = try a.alloc(u32, v.array.items.len);
    for (out, v.array.items) |*o, x| o.* = @intCast(x.integer);
    return out;
}

/// The hash of layer ids 2 and 32 (Hy4's first and last Engram layers) with the pack's moduli.
fn hashOf(a: std.mem.Allocator, v: Vectors, seed: u32) !Hash {
    const m = [_][]const u64{ try u64sOf(a, v.moduli.object.get("2").?), try u64sOf(a, v.moduli.object.get("32").?) };
    return Hash.init(&.{ 2, 32 }, &m, 3, 8, seed, v.cvs, v.pad_c);
}

/// `got` equals the vector rows `want` (`[len][16]`) of layer `l` (0: id 2, 1: id 32).
fn rowsMatch(got: []const u32, want: std.json.Value, l: usize) bool {
    for (want.array.items, 0..) |r, i| for (r.array.items, 0..) |x, c| {
        if (got[(i * 2 + l) * 16 + c] != @as(u32, @intCast(x.integer))) return false;
    };
    return true;
}

test "hy4f engram hash: multipliers equal numpy default_rng integers()" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try loadVectors(a);
    for ([_]u32{ 2, 12, 22, 32 }) |id| {
        var buf: [3]u64 = undefined;
        var nb: [8]u8 = undefined;
        try multipliers(v.seed, id, v.cvs, &buf);
        try testing.expectEqualSlices(u64, try u64sOf(a, v.mults.object.get(try std.fmt.bufPrint(&nb, "{d}", .{id})).?), &buf);
    }
    var m1: [3]u64 = undefined;
    try multipliers(0, 1, 129280, &m1);
    try testing.expectEqualSlices(u64, try u64sOf(a, v.mults_extra.object.get("seed0_layer1_cvs129280").?), &m1);
    var m2: [4]u64 = undefined;
    try multipliers(7, 3, 1000, &m2);
    try testing.expectEqualSlices(u64, try u64sOf(a, v.mults_extra.object.get("seed7_layer3_cvs1000").?), &m2);
    // red: the seed term without the layer (or with the zero-based id) is another generator stream.
    var bad: [3]u64 = undefined;
    try multipliers(v.seed, 1, v.cvs, &bad);
    try testing.expect(!std.mem.eql(u64, try u64sOf(a, v.mults.object.get("2").?), &bad));
}

test "hy4f engram hash: rows equal the numpy vectors (exllamav3 dev's rule, transformers'); the earlier fork's segment at the pad is not ours" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try loadVectors(a);
    var it = v.vectors.object.iterator();
    var n: usize = 0;
    while (it.next()) |e| {
        const comp = try u32sOf(a, e.value_ptr.object.get("comp").?);
        const h = try hashOf(a, v, v.seed);
        const out = try a.alloc(u32, comp.len * 2 * 16);
        h.rows(&.{}, comp, out);
        try testing.expect(rowsMatch(out, e.value_ptr.object.get("hf_2").?, 0));
        try testing.expect(rowsMatch(out, e.value_ptr.object.get("hf_32").?, 1));
        // A chunk split anywhere hashes the same as the whole sequence (the history carries the lookback).
        for (1..comp.len) |cut| {
            const part = try a.alloc(u32, (comp.len - cut) * 2 * 16);
            h.rows(comp[0..cut], comp[cut..], part);
            try testing.expectEqualSlices(u32, out[cut * 2 * 16 ..], part);
        }
        n += 1;
    }
    try testing.expectEqual(@as(usize, 3), n);
    // red: the earlier fork's rule (the pad ends a segment) differs right after the pad (pad_mid position 3)
    const pm = v.vectors.object.get("pad_mid").?.object;
    const pm_comp = try u32sOf(a, pm.get("comp").?);
    const pm_out = try a.alloc(u32, pm_comp.len * 2 * 16);
    (try hashOf(a, v, v.seed)).rows(&.{}, pm_comp, pm_out);
    try testing.expect(rowsMatch(pm_out, pm.get("hf_2").?, 0));
    try testing.expect(!rowsMatch(pm_out, pm.get("exl3_2").?, 0));
}

test "hy4f engram hash: red checks (wrong multiplier, off-by-one offset) miss the vectors" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try loadVectors(a);
    const e = v.vectors.object.get("plain").?.object;
    const comp = try u32sOf(a, e.get("comp").?);
    const out = try a.alloc(u32, comp.len * 2 * 16);
    var h = try hashOf(a, v, v.seed);
    h.rows(&.{}, comp, out);
    try testing.expect(rowsMatch(out, e.get("hf_2").?, 0));
    var wrong_mult = h;
    wrong_mult.mult[0][1] += 2;
    wrong_mult.rows(&.{}, comp, out);
    try testing.expect(!rowsMatch(out, e.get("hf_2").?, 0));
    var wrong_off = h;
    for (wrong_off.offsets[0][1..]) |*o| o.* += 1;
    wrong_off.rows(&.{}, comp, out);
    try testing.expect(!rowsMatch(out, e.get("hf_2").?, 0));
    // the zero-based layer id (the decoder index) as the seed term
    const m = [_][]const u64{ try u64sOf(a, v.moduli.object.get("2").?), try u64sOf(a, v.moduli.object.get("32").?) };
    const zero_based = try Hash.init(&.{ 1, 31 }, &m, 3, 8, v.seed, v.cvs, v.pad_c);
    zero_based.rows(&.{}, comp, out);
    try testing.expect(!rowsMatch(out, e.get("hf_2").?, 0));
}

test "hy4f engram hash: token map reads ids past it, and negatives, as the pad" {
    // A hand-made map: 6 ids, the pad id 4 compresses to 2, ids 1 and 3 share 1.
    var tm = try TokenMap.init(testing.allocator, &.{ 0, 1, 3, 1, 2, 4 }, 4);
    defer tm.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 5), tm.compressed_vocab);
    try testing.expectEqual(@as(u32, 2), tm.pad());
    try testing.expectEqual(@as(u32, 1), tm.of(3));
    try testing.expectEqual(@as(u32, 4), tm.of(5));
    try testing.expectEqual(@as(u32, 2), tm.of(6));
    try testing.expectEqual(@as(u32, 2), tm.of(120000));
    try testing.expectEqual(@as(u32, 2), tm.of(-1));
    try testing.expectError(error.EngramTokenMap, TokenMap.init(testing.allocator, &.{ 0, 1 }, 4));
    try testing.expectError(error.EngramTokenMap, TokenMap.init(testing.allocator, &.{ 0, -1, 2, 3, 4 }, 4));
}

test "hy4f engram hash: rowsLayer writes each layer's rows as rows does, history and pads included" {
    var h: Hash = .{ .n_layers = 3, .max_ngram = 3, .heads = 2, .pad = 0 };
    for (0..3) |l| {
        h.mult[l] = .{ 3 + 2 * l, 5 + 4 * l, 9 + 6 * l };
        h.moduli[l][0..4].* = .{ 7 + l, 11 + l, 13 + l, 17 + l };
        h.offsets[l][0..4].* = .{ 0, 7 + l, 18 + 2 * l, 31 + 3 * l };
    }
    const hist = [_]u32{ 5, 0 };
    const ids = [_]u32{ 4, 6, 0, 2, 9, 9, 1 };
    var all: [ids.len * 3 * 4]u32 = undefined;
    h.rows(&hist, &ids, &all);
    var one: [ids.len * 4]u32 = undefined;
    for (0..3) |l| {
        h.rowsLayer(&hist, &ids, l, &one);
        for (0..ids.len) |i| try testing.expectEqualSlices(u32, all[(i * 3 + l) * 4 ..][0..4], one[i * 4 ..][0..4]);
    }
    // red: another layer's rows are not this one's
    h.rowsLayer(&hist, &ids, 1, &one);
    var same = true;
    for (0..ids.len) |i| same = same and std.mem.eql(u32, all[(i * 3) * 4 ..][0..4], one[i * 4 ..][0..4]);
    try testing.expect(!same);
}

test "hy4f engram hash: a hand-computed 2-gram and 3-gram" {
    // Moduli 7, 11 (2-gram heads), 13, 17 (3-gram heads); multipliers set by hand: m = 3, 5, 9; pad 0.
    var h: Hash = .{ .n_layers = 1, .max_ngram = 3, .heads = 2, .pad = 0 };
    h.mult[0] = .{ 3, 5, 9 };
    h.moduli[0][0..4].* = .{ 7, 11, 13, 17 };
    h.offsets[0][0..4].* = .{ 0, 7, 18, 31 };
    var out: [3 * 4]u32 = undefined;
    h.rows(&.{}, &.{ 4, 6, 2 }, &out);
    // t0: toks 4,0,0: 2-gram 12^0 = 12; 3-gram 12. t1: 6,4,0: 18^20 = 6; 6^0 = 6. t2: 2,6,4: 6^30 = 24; 24^36 = 60.
    try testing.expectEqualSlices(u32, &.{ 12 % 7, 7 + 12 % 11, 18 + 12 % 13, 31 + 12 % 17, 6 % 7, 7 + 6 % 11, 18 + 6 % 13, 31 + 6 % 17, 24 % 7, 7 + 24 % 11, 18 + 60 % 13, 31 + 60 % 17 }, &out);
    // a literal pad mid-sequence: t2's 3-gram still reads t0 (exllamav3 dev, transformers): 6 ^ 0 ^ 36 = 34
    h.rows(&.{}, &.{ 4, 0, 2 }, &out);
    try testing.expectEqual(@as(u32, 18 + 34 % 13), out[8 + 2]);
}
