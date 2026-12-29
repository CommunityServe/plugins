//! Which tokens a row of an indexed layer reads: its own group of four up to itself, and the groups before it with the best scores, 2,048
//! tokens in all. A finished group is scored by one key pooled from its tokens' keys.
//!
//! The index rows in the cache, one a token: the token's own key, but at a group's last token the group's key. So the open group's token
//! keys are always there, also after rows are cut back, and the groups' keys lie four rows apart.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const config = @import("../config.zig");
const Config = config.Config;

const mlx = kit.mlx;
const kv = kit.bases.kv;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = kit.bases.block.Ctx;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const Rows = facts.Rows;
const Token = facts.Token;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const pool = config.pool;

pub const Indexer = struct {
    query: Matrix,
    key: Matrix,
    heads: Matrix,
    pooling: fast.indexer.Weights,

    pub fn read(r: *const Reader, i: usize) !Indexer {
        const at = "model.layers.{d}.self_attn.compressed_indexer.";
        return .{
            .query = try r.matrix(at ++ "query_projection", .{i}),
            .key = try r.matrix(at ++ "token_key_projection", .{i}),
            .heads = try r.matrix(at ++ "head_weight_projection", .{i}),
            .pooling = .{
                .key_norm = try r.get(at ++ "token_key_norm.weight", .{i}),
                .value = try r.get(at ++ "key_value_projection.weight", .{i}),
                .gate = try r.get(at ++ "key_gate_projection.weight", .{i}),
                .place = try r.get(at ++ "intra_group_ape", .{i}),
                .group_norm = try r.get(at ++ "key_norm.weight", .{i}),
            },
        };
    }
};

/// Whether `n` rows from token `at` on finish a group that was open.
pub fn finishes(at: u32, n: u32) bool {
    return at % pool != 0 and at % pool + n >= pool;
}

/// For each layer, for each user, the first index rows `[before, width]` of the group that was open and that the user's rows finish; nothing
/// where they finish none. They are copies, for a forward to make before its first append: MLX writes a cache in place only once every read of
/// it has ended, and the append comes many layers later. The slice is the graph's allocator's.
pub fn openRows(cfg: *const Config, c: *const Ctx, rows: *const Rows) ![]A {
    const g = c.g;
    const out = try g.a.alloc(A, cfg.num_hidden_layers * rows.users);
    errdefer g.a.free(out);
    @memset(out, .{});
    var lg = g.scope();
    defer lg.deinit();
    const width: c_int = @intCast(cfg.index_head_dim);
    for (c.caches[0..rows.users], c.positions, 0..) |cache, at, u| {
        const before: c_int = @intCast(at % pool);
        if (!finishes(at, rows.count(u))) continue;
        for (0..cfg.num_hidden_layers) |i| if (cfg.indexed(i)) {
            var view = try kv.view(c, cache, @intCast(cfg.keeper(i)));
            defer kv.release(c, &view);
            const held: A = .{ .ctx = view.v.ctx };
            const sh = shape(held);
            const last = try lg.reshape(try lg.slice(held, &.{ 0, 0, sh[2] - before, sh[3] - width }, sh), &.{ before, width });
            out[i * rows.users + u] = try g.keep(try lg.contiguous(last));
        };
    }
    return out;
}

/// The index rows `[rows, width]` from `key`'s product `raw` of the layer input; `open` is this layer's part of `openRows`. The launch waits for
/// `behind`.
pub fn indexRows(cfg: *const Config, m: *const Indexer, c: *const Ctx, rows: *const Rows, open: []const A, raw: A, behind: ?A) !A {
    const g = c.g;
    // A row's place counts from the first token of the group its user's rows begin in.
    const tokens = try rows.seated(g);
    defer g.a.free(tokens);
    for (tokens, rows.tokens) |*t, whose| t.at -= c.positions[whose.user] / pool * pool;
    const out = try g.a.alloc(A, rows.parts());
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const p = rows.part(i);
        const own, const opened, const some, const angles = .{ try p.of(g, raw), open[p.first..p.last], tokens[p.from..p.to], try p.of(g, rows.group) };
        o.* = try fast.indexer.rows(g, &m.pooling, own, opened, some, angles, cfg.rms_norm_eps, behind) orelse plain: {
            declined.note(.index_rows, fast.indexer.rowsRefusal(g.s, &m.pooling, own, opened, some, angles));
            const each = try g.a.alloc(A, opened.len);
            defer g.a.free(each);
            for (each, opened, p.first..) |*e, before, u| e.* = try pooled(g, &m.pooling, try rows.of(g, raw, u), before, try rows.of(g, rows.group, u), cfg.rms_norm_eps);
            break :plain try g.concat(each, 0);
        };
    }
    return g.concat(out, 0);
}

/// One user's index rows from the raw keys `x`; `open` is the group before them, or nothing where they do not finish it.
fn pooled(g: *Graph, w: *const fast.indexer.Weights, x: A, open: A, angles: A, eps: f32) !A {
    var own = try g.astype(try g.rmsNorm(x, w.key_norm, eps), dtype(x));
    const before = if (open.ctx != null) shape(open)[0] else 0;
    if (before > 0) own = try g.concat(&.{ open, own }, 0);
    const all = shape(own)[0];
    const width = shape(own)[1];
    const groups = @divFloor(all, pool);
    if (groups == 0) return own;
    const tokens = try g.reshape(try g.sliceAxis(own, 0, 0, groups * pool), &.{ groups, pool, width });
    const wide = try g.astype(tokens, .float32);
    const share = try g.softmax(try g.add(try g.matmul(wide, try g.transpose(w.gate, &.{ 1, 0 })), w.place), 1, true);
    const sum = try g.sum(try g.mul(try g.matmul(wide, try g.transpose(w.value, &.{ 1, 0 })), share), 1, false);
    const last = try g.call(mlx.mlx_slice, .{ angles, &[_]c_int{ pool - 1 - before, 0 }, 2, shape(angles).ptr, 2, &[_]c_int{ pool, 1 }, 2 });
    const key = try facts.turned(g, try g.astype(try g.rmsNorm(sum, w.group_norm, eps), dtype(x)), last);
    const done = try g.concat(&.{ try g.sliceAxis(tokens, 1, 0, pool - 1), try g.expandDims(key, 1) }, 1);
    const joined = try g.concat(&.{ try g.reshape(done, &.{ groups * pool, width }), try g.sliceAxis(own, 0, groups * pool, all) }, 0);
    return g.sliceAxis(joined, 0, before, all);
}

/// The groups each row reads beside its own, i32 `[rows, best]`, ascending, -1 behind them where it has fewer; null while no row has more than
/// it may read. `caches` hold the users' index rows, `q_low` the attention's normed query latents. `behind`: of one
/// user, whose cache is read behind the two products, so that its append runs beside them (`attention.Long`).
pub fn picks(cfg: *const Config, m: *const Indexer, g: *Graph, rows: *const Rows, caches: []const A, x: A, q_low: A, behind: bool) !?A {
    const best = cfg.index_topk / pool - 1;
    if (!picking(cfg, rows)) return null;
    const q = try m.query.times(g, q_low);
    const share = try m.heads.times(g, x);
    const tied = [1]A{if (behind) try facts.after(g, caches[0], &.{ q, share }) else .{}};
    const index = if (behind) &tied else caches;
    const tokens = try rows.seated(g);
    defer g.a.free(tokens);
    const out = try g.a.alloc(A, rows.parts());
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const p = rows.part(i);
        const own_q, const own_share, const held, const some, const angles = .{ try p.of(g, q), try p.of(g, share), index[p.first..p.last], tokens[p.from..p.to], try p.of(g, rows.indexed) };
        if (!fast.indexer.needed(some, best)) {
            o.* = try every(g, some, best);
            continue;
        }
        if (best == fast.indexer.best) {
            if (try fast.indexer.picks(g, own_q, own_share, held, some, angles)) |y| {
                o.* = y;
                continue;
            }
            declined.note(.picks, fast.indexer.picksRefusal(g.s, own_q, own_share, held, some, angles));
        }
        const each = try g.a.alloc(A, held.len);
        defer g.a.free(each);
        for (each, held, p.first..) |*e, keys, u| e.* = try chosen(g, try rows.of(g, q, u), try rows.of(g, share, u), keys, rows.tokens[rows.starts[u]..rows.starts[u + 1]], try rows.of(g, rows.indexed, u), best);
        o.* = try g.concat(each, 0);
    }
    return try g.concat(out, 0);
}

/// Whether `picks` makes any for `rows`.
pub fn picking(cfg: *const Config, rows: *const Rows) bool {
    return fast.indexer.needed(rows.tokens, cfg.index_topk / pool - 1);
}

/// The picks of `tokens` that may read every group before their own.
fn every(g: *Graph, tokens: []const Token, best: usize) !A {
    const out = try g.a.alloc(i32, tokens.len * best);
    defer g.a.free(out);
    for (tokens, 0..) |t, i| for (out[i * best ..][0..best], 0..) |*o, k| {
        o.* = if (k < t.at / pool) @intCast(k) else -1;
    };
    return g.fromSlice(i32, out, &.{ @intCast(tokens.len), @intCast(best) });
}

/// One user's picks.
fn chosen(g: *Graph, q: A, share: A, held: A, tokens: []const Token, angles: A, most: usize) !A {
    if (!fast.indexer.needed(tokens, most)) return every(g, tokens, most);
    const n: c_int = @intCast(tokens.len);
    const best: c_int = @intCast(most);
    const groups: c_int = @intCast(tokens[tokens.len - 1].at / pool);
    const width = shape(held)[3];
    const heads = shape(share)[1];
    const keys = try g.reshape(try g.call(mlx.mlx_slice, .{ held, &[_]c_int{ 0, 0, pool - 1, 0 }, 4, &[_]c_int{ 1, 1, groups * pool, width }, 4, &[_]c_int{ 1, 1, pool, 1 }, 4 }), &.{ groups, width });
    const wide = try facts.turned(g, try g.astype(try g.transpose(try g.reshape(q, &.{ n, heads, width }), &.{ 1, 0, 2 }), .float32), angles);
    const dots = try g.matmul(wide, try g.transpose(try g.astype(keys, .float32), &.{ 1, 0 }));
    const near = try g.mul(try g.maximum(dots, try g.scalar(0, .float32)), try g.expandDims(try g.transpose(share, &.{ 1, 0 }), 2));
    // The heads' common factor does not change the order, so it is left out.
    const scores = try g.sum(near, 0, false);

    const own = try g.a.alloc(i32, tokens.len);
    defer g.a.free(own);
    for (own, tokens) |*o, t| o.* = @intCast(t.at / pool);
    const all = try g.arange(0, @floatFromInt(groups), 1, .int32);
    const never = try g.scalar(std.math.inf(f32), .float32);
    const cost = try g.where(try g.less(all, try g.fromSlice(i32, own, &.{ n, 1 })), try g.neg(scores), never);
    const top = try g.astype(try g.sliceAxis(try g.argpartition(cost, best - 1, 1), 1, 0, best), .int32);
    // Those of later groups sort behind all others.
    const last = try g.fromSlice(i32, &.{groups}, &.{1});
    const sorted = try g.call(mlx.mlx_sort_axis, .{ try g.where(try g.less(try g.takeAlong(cost, top, 1), never), top, last), 1 });
    return g.where(try g.less(sorted, last), sorted, try g.fromSlice(i32, &.{-1}, &.{1}));
}
