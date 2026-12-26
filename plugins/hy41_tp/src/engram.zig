//! Engram: before some layers, vectors looked up by the last two and the last three tokens are added to the streams. The tables hold an FP8
//! byte a number and a BF16 scale a row, which is what the model rounds its rows to. A rank of a pair holds the rows of half the hash heads,
//! so all tables are read at the start of a forward and exchanged once.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const kv = kit.bases.kv;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;

/// The epsilon of the norms here, at any type; the rest of the model has its own.
const eps = std.math.floatEps(f32);
/// Tokens an n-gram reaches back.
const back = 2;

/// One table and what turns its rows into an addition to the streams of the layer `at`.
pub const Table = struct {
    at: usize,
    /// The id each token counts as in the hashes; the entry past the last is the pad token's, for every token the release's map lacks.
    names: A,
    odd: [back + 1]A,
    /// Each hash head's rows, and the first of them in this rank's part where it holds the head.
    sizes: A,
    starts: A,
    codes: A,
    scales: A,
    head_norms: A,
    value: Biased,
    gamma: A,
    streams: []const Stream,

    const Stream = struct { key: Biased, key_norm: A, query_norm: A, scale: A };

    pub fn read(a: std.mem.Allocator, r: *const Reader, id: u32) !Table {
        const cfg = r.cfg;
        const at = "model.layers.{d}.engram_layer.";
        const i = id - 1;
        var g = r.g.scope();
        defer g.deinit();
        // What the table holds in another form.
        var parts = r.*;
        parts.g = &g;
        const map = try parts.get(at ++ "lookup_table", .{i});
        const count = shape(map)[0];
        const pad: c_int = @intCast(cfg.engram_pad_id);
        if (pad >= count) return error.WeightLayout;
        const names = try r.own(try g.concat(&.{ map, try g.sliceAxis(map, 0, pad, pad + 1) }, 0));
        const last = try g.astype(try g.max(map, 0, false), .int32);
        try kit.mlx_ops.eval(last);
        var most: i32 = undefined;
        try mlx.check(mlx.mlx_array_item_int32(&most, last));

        const heads = cfg.hashHeads();
        const sizes = try a.alloc(i64, heads);
        const starts = try a.alloc(i64, heads);
        var rows: i64 = 0;
        for (cfg.hashSizes(id).?, 0..) |order, o| for (order, 0..) |n, h| {
            sizes[o * order.len + h] = n;
            starts[o * order.len + h] = rows;
            rows += n;
        };
        const own = ownHeads(r.tp, heads);
        const first = starts[own[0]];
        const held = (if (own[1] == heads) rows else starts[own[1]]) - first;
        for (starts) |*s| s.* -= first;
        const norms = try a.alloc(A, heads);
        for (norms, 0..) |*x, h| x.* = try g.expandDims(try parts.get(at ++ "lookup_per_head_norms.{d}.weight", .{ i, h }), 0);
        const streams = try a.alloc(Stream, cfg.hc_mult);
        for (streams, 0..) |*s, k| s.* = .{
            .key = try .read(r, at ++ "key_projs.{d}", .{ i, k }),
            .key_norm = try r.get(at ++ "norm_key.{d}.weight", .{ i, k }),
            .query_norm = try r.get(at ++ "norm_query.{d}.weight", .{ i, k }),
            .scale = try r.get(at ++ "unified_per_hc_scales.{d}", .{ i, k }),
        };
        var t: Table = .{
            .at = i,
            .names = names,
            .odd = undefined,
            .sizes = try longs(r.g, sizes),
            .starts = try longs(r.g, starts),
            .codes = try r.get(at ++ "multi_head_embedding.embedding.weight", .{i}),
            .scales = try r.get(at ++ "multi_head_embedding.embedding.scales", .{i}),
            .head_norms = try r.own(try g.concat(norms, 0)),
            .value = try .read(r, at ++ "value_proj", .{i}),
            .gamma = try r.get(at ++ "unified_pre_gamma", .{i}),
            .streams = streams,
        };
        for (&t.odd, multipliers(cfg.engram_seed, id, @intCast(most))) |*x, m| x.* = try longs(r.g, &.{m});
        if (kit.mlx_ops.dtype(t.codes) != .uint8 or kit.mlx_ops.dtype(t.scales) != .bfloat16 or shape(t.codes)[0] != held or shape(t.scales)[0] != held) {
            kit.log.err("hy41_tp: layer {d}'s Engram table is not stored as this plugin reads it, or has not the rows the config names\n", .{i});
            return error.WeightLayout;
        }
        return t;
    }
};

const Biased = struct {
    m: Matrix,
    bias: A,

    fn read(r: *const Reader, comptime stem: []const u8, args: anytype) !Biased {
        return .{ .m = try r.matrix(stem, args), .bias = try r.get(stem ++ ".bias", args) };
    }

    fn times(b: *const Biased, g: *Graph, x: A) !A {
        return g.add(try b.m.times(g, x), b.bias);
    }
};

/// The hash heads `[from, to)` whose rows a rank holds.
fn ownHeads(tp: weights.Tp, heads: u32) [2]u32 {
    const n = heads / tp.world_size;
    return .{ tp.rank * n, (tp.rank + 1) * n };
}

fn longs(g: *Graph, x: []const i64) !A {
    return g.adopt(mlx.mlx_array_new_data(x.ptr, &.{@intCast(x.len)}, 1, .int64));
}

/// The odd factors layer `id`'s hashes multiply its last tokens with; `most` is the largest entry of its token map.
fn multipliers(seed: u32, id: u32, most: u32) [back + 1]i64 {
    const bound = @as(u64, std.math.maxInt(i64)) / (most + 1) / 2;
    var rng: NumpyRng = .init(seed + 10007 * id);
    var out: [back + 1]i64 = undefined;
    for (&out) |*m| m.* = @intCast(rng.below(bound) * 2 + 1);
    return out;
}

/// The ids `[rows]` as a window layer caches them, `[rows, digits]` in the type `dt`.
pub fn digits(g: *Graph, ids: A, dt: kit.mlx_ops.Dtype) !A {
    var out: [config.id_digits]A = undefined;
    const base = try g.fromSlice(i32, &.{config.id_base}, &.{1});
    var rest = try g.astype(ids, .int32);
    for (&out) |*d| {
        d.* = try g.expandDims(try g.call(mlx.mlx_remainder, .{ rest, base }), 1);
        rest = try g.call(mlx.mlx_floor_divide, .{ rest, base });
    }
    return g.astype(try g.concat(&out, 1), dt);
}

/// The ids `[1, rows]` of the cached rows `x` `[1, 1, rows, ..]`, which begin with what `digits` made.
fn idsOf(g: *Graph, x: A) !A {
    var place: [config.id_digits]i32 = undefined;
    for (&place, 0..) |*p, i| p.* = std.math.pow(i32, config.id_base, @intCast(i));
    const each = try g.mul(try g.astype(try g.sliceAxis(x, 3, 0, place.len), .int32), try g.fromSlice(i32, &place, &.{place.len}));
    return g.reshape(try g.sum(each, 3, false), &.{ 1, shape(x)[2] });
}

/// User `u`'s ids of this forward behind those of the two tokens before it, `[1, back + rows]`: the cached ones, or the pad token at the start.
fn withHistory(g: *Graph, cfg: *const Config, c: *const Ctx, u: usize, ids: A) !A {
    const known: c_int = @intCast(@min(back, c.positions[u]));
    var parts: [3]A = undefined;
    var n: usize = 0;
    if (known < back) {
        const pads: [back]i32 = @splat(@intCast(cfg.engram_pad_id));
        parts[n] = try g.fromSlice(i32, pads[0..@intCast(back - known)], &.{ 1, back - known });
        n += 1;
    }
    if (known > 0) {
        var view = try kv.view(c, c.caches[u], cfg.firstWindow().?);
        defer kv.release(c, &view);
        // A slice that outlives this keeps the layer's append from writing in place.
        var lg = g.scope();
        defer lg.deinit();
        const cached: A = .{ .ctx = view.v.ctx };
        const end = shape(cached)[2];
        parts[n] = try g.keep(try idsOf(&lg, try lg.sliceAxis(cached, 2, end - known, end)));
        n += 1;
    }
    parts[n] = try g.reshape(ids, &.{ 1, -1 });
    return g.concat(parts[0 .. n + 1], 1);
}

/// The row of table `t` each hash head reads for each token, `[rows, heads]`; each user's `ids` start `back` tokens early.
fn hashed(g: *Graph, t: *const Table, ids: A) !A {
    const all = shape(ids)[1];
    const names = try g.astype(try g.take(t.names, try g.minimum(ids, try g.fromSlice(i32, &.{shape(t.names)[0] - 1}, &.{1})), 0), .int64);
    const half = @divExact(shape(t.sizes)[0], back);
    var mix: A = undefined;
    var orders: [back]A = undefined;
    for (t.odd, 0..) |m, i| {
        const lag: c_int = @intCast(i);
        const own = try g.mul(try g.sliceAxis(names, 1, back - lag, all - lag), m);
        mix = if (i == 0) own else try g.call(mlx.mlx_bitwise_xor, .{ mix, own });
        if (i > 0) orders[i - 1] = try g.call(mlx.mlx_remainder, .{ try g.expandDims(mix, 2), try g.sliceAxis(t.sizes, 0, (lag - 1) * half, lag * half) });
    }
    return g.reshape(try g.astype(try g.add(try g.concat(&orders, 2), t.starts), .int32), &.{ -1, shape(t.starts)[0] });
}

/// Every table's vectors for the tokens `ids` `[users, each]`, or for `held` of them alone (`Rows.within`), `[tables, rows, heads, width]` in F32.
pub fn lookup(g: *Graph, cfg: *const Config, c: *const Ctx, tables: []const Table, ids: A, held: ?A) !A {
    const lines = try g.a.alloc(A, @intCast(shape(ids)[0]));
    defer g.a.free(lines);
    for (lines, 0..) |*l, u| l.* = try withHistory(g, cfg, c, u, try g.sliceAxis(ids, 0, @intCast(u), @intCast(u + 1)));
    const all = try g.concat(lines, 0);
    const heads = ownHeads(c.tp, cfg.hashHeads());
    const read = try g.a.alloc(A, tables.len);
    defer g.a.free(read);
    for (tables, read) |*t, *x| {
        const every = try g.sliceAxis(try hashed(g, t, all), 1, @intCast(heads[0]), @intCast(heads[1]));
        const row = try g.expandDims(if (held) |h| try g.take(every, h, 0) else every, 0);
        // Codes and scale travel as one row of bytes.
        const scale = try g.call(mlx.mlx_view, .{ try g.take(t.scales, row, 0), .uint8 });
        x.* = try g.concat(&.{ try g.take(t.codes, row, 0), scale }, 3);
    }
    const found = try weights.gathered(g, c.tp, try g.concat(read, 0), 2);
    const width: c_int = @intCast(cfg.hashWidth());
    const scale = try g.call(mlx.mlx_view, .{ try g.contiguous(try g.sliceAxis(found, 3, width, width + 2)), .bfloat16 });
    const codes = try g.call(mlx.mlx_from_fp8, .{ try g.sliceAxis(found, 3, 0, width), .bfloat16 });
    // The product is rounded to BF16, as the model's is.
    return g.astype(try g.mul(codes, scale), .float32);
}

/// The streams `x` `[rows, streams, hidden]` with table `t`'s vectors `e` `[rows, heads, width]` added, except at the tokens `silent`. `dt` is
/// the type of the rows a matrix reads.
pub fn addedTo(g: *Graph, t: *const Table, x: A, e: A, silent: A, dt: kit.mlx_ops.Dtype) !A {
    const sh = shape(x);
    const row = try g.astype(try g.reshape(try g.mul(try g.rmsNorm(e, .{}, eps), t.head_norms), &.{ sh[0], -1 }), dt);
    const main = try g.astype(try g.mul(try g.rmsNorm(try t.value.times(g, row), .{}, eps), t.gamma), .float32);
    const adds = try g.a.alloc(A, t.streams.len);
    defer g.a.free(adds);
    for (t.streams, adds, 0..) |*s, *y, i| {
        const k: c_int = @intCast(i);
        const key = try g.rmsNorm(try s.key.times(g, row), s.key_norm, eps);
        const query = try g.rmsNorm(try g.reshape(try g.sliceAxis(x, 1, k, k + 1), &.{ sh[0], sh[2] }), s.query_norm, eps);
        const dot = try g.mulScalar(try g.sum(try g.mul(try g.astype(key, .float32), query), 1, true), 1 / @sqrt(@as(f32, @floatFromInt(sh[2]))));
        const root = try g.sqrt(try g.maximum(try g.abs(dot), try g.scalar(1e-6, .float32)));
        const gate = try g.sigmoid(try g.mul(root, try g.call(mlx.mlx_sign, .{dot})));
        y.* = try g.expandDims(try g.mul(main, try g.add(gate, s.scale)), 1);
    }
    return g.add(x, try g.where(try g.reshape(silent, &.{ sh[0], 1, 1 }), try g.scalar(0, .float32), try g.concat(adds, 1)));
}

/// `[rows]`, true at the tokens `quiet`.
pub fn silentRows(g: *Graph, ids: A, quiet: []const u32) !A {
    var any = try g.equal(ids, try g.fromSlice(i32, &.{@intCast(quiet[0])}, &.{1}));
    for (quiet[1..]) |q| any = try g.call(mlx.mlx_logical_or, .{ any, try g.equal(ids, try g.fromSlice(i32, &.{@intCast(q)}, &.{1})) });
    return any;
}

/// numpy's `default_rng(seed)`: SeedSequence entropy mixing feeding PCG64
/// (XSL-RR), and `integers()`'s Lemire draw. The hash multipliers come from it;
/// any other generator rehashes the whole table.
const NumpyRng = struct {
    state: u128,
    inc: u128,

    const MULT: u128 = (@as(u128, 2549297995355413924) << 64) | 4865540595714422341;

    fn init(seed: u32) NumpyRng {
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
    fn below(self: *NumpyRng, n: u64) u64 {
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

// ── tests ──

test "hy41_tp: the hash factors are the ones NumPy draws for the released maps and the tiny one" {
    const largest = 92619;
    for ([_]struct { u32, u32, [3]i64 }{
        .{ 2, largest, .{ 81853575799317, 39690085502883, 24229915018165 } },
        .{ 12, largest, .{ 19457948045719, 44729556510419, 84779352922315 } },
        .{ 22, largest, .{ 72974230057307, 21530602121221, 55998057243097 } },
        .{ 32, largest, .{ 29128509562787, 16745155128523, 22474588302733 } },
        .{ 2, 192, .{ 39281234147838277, 19047128079156037, 11627848336696367 } },
        .{ 5, 192, .{ 18689702725030107, 15891122139055445, 10456812270681343 } },
    }) |k| try std.testing.expectEqual(k[2], multipliers(0, k[0], k[1]));
}

test "hy41_tp: every token id comes back from the BF16 numbers it is cached as" {
    var g: Graph = .init(std.testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer g.deinit();
    const ids = [_]i32{ 0, 127, 128, 16383, 16384, 120002, 120831, (1 << 20) - 1 };
    const kept = try digits(&g, try g.fromSlice(i32, &ids, &.{ids.len}), .bfloat16);
    const back_again = try idsOf(&g, try g.reshape(kept, &.{ 1, 1, ids.len, config.id_digits }));
    try kit.mlx_ops.eval(back_again);
    try std.testing.expectEqualSlices(i32, &ids, mlx.mlx_array_data_int32(back_again).?[0..ids.len]);
}
