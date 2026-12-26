//! Attention over a cache of latent rows. `kv_b` would turn a latent into every head's key and value; here it is applied to the queries and
//! to the weighted sums of latents instead, which is the same product and needs nothing per head and cached token but a score.
//! `rowsOf` and `attend` take what the kernels of the same work take, and serve where those do not.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const weights = @import("weights.zig");
const indexer = @import("indexer.zig");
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
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;

pub const Attention = struct {
    q_a: Matrix,
    q_norm: A,
    q_b: Matrix,
    kv_a: Matrix,
    kv_norm: A,
    /// Of each of this rank's heads the rows from a latent to its key, then those to its value.
    kv_b: Matrix,
    gate: Matrix,
    /// A head's score of a key that every row has and whose value is zero.
    sinks: A,
    out: Matrix,
    index: ?indexer.Indexer,

    pub fn read(r: *const Reader, i: usize) !Attention {
        const at = "model.layers.{d}.self_attn.";
        return .{
            .q_a = try r.matrix(at ++ "q_a_proj", .{i}),
            .q_norm = try r.get(at ++ "q_a_layernorm.weight", .{i}),
            .q_b = try r.matrix(at ++ "q_b_proj", .{i}),
            .kv_a = try r.matrix(at ++ "kv_a_proj_with_mqa", .{i}),
            .kv_norm = try r.get(at ++ "kv_a_layernorm.weight", .{i}),
            .kv_b = try r.matrix(at ++ "kv_b_proj", .{i}),
            .gate = try r.matrix(at ++ "linear_gate", .{i}),
            .sinks = try r.get(at ++ "learnable_sink_param", .{i}),
            .out = try r.matrix(at ++ "o_proj", .{i}),
            .index = if (r.cfg.indexed(i)) try .read(r, i) else null,
        };
    }

    /// What a layer multiplies by first.
    pub fn next(m: *const Attention) [3]A {
        return .{ m.q_a.w, m.kv_a.w, m.gate.w };
    }
};

/// What the layers cache beside the KV rows: every row's token id, and the index rows of the indexed layers so far.
pub const Beside = struct { ids: A, index: []A };

/// The users' caches with a forward's rows in them.
pub const Held = struct {
    c: *const Ctx,
    views: []kit.abi.plugin.KvView,
    /// Each user's KV rows, then what each caches beside them.
    kept: []A,

    pub fn deinit(h: *const Held) void {
        for (h.views) |*v| kv.release(h.c, v);
        h.c.g.a.free(h.views);
        h.c.g.a.free(h.kept);
    }
};

/// Appends to the caches what they keep of the rows `x` `[rows, hidden]`. The result lives no longer than `c`'s graph.
pub fn append(cfg: *const Config, m: *const Attention, c: *const Ctx, rows: *const facts.Rows, beside: *const Beside, x: A) !Held {
    const g = c.g;
    const angles = if (m.index != null) rows.indexed else rows.window;
    const own = try rowsOf(g, try m.kv_a.times(g, x), m.kv_norm, angles, cfg.rms_norm_eps);
    const extra = if (cfg.guest(c.layer)) |i| try g.concat(&.{ beside.ids, beside.index[i] }, 1) else if (m.index != null) beside.index[c.layer] else beside.ids;

    const views = try g.a.alloc(kit.abi.plugin.KvView, rows.users);
    @memset(views, .{});
    errdefer {
        for (views) |*v| kv.release(c, v);
        g.a.free(views);
    }
    const kept = try g.a.alloc(A, 2 * rows.users);
    errdefer g.a.free(kept);
    const window: u32 = if (m.index != null) 0 else cfg.sliding_window;
    const ring = if (m.index != null) 0 else kit.config.sliding_ring.rows(window);
    for (views, c.caches, 0..) |*v, cache, u| {
        const k = try lone(g, try rows.of(g, own, u));
        const newest = if (m.index != null) 0 else @min(c.positions[u] + rows.count(u), window + rows.count(u) - 1);
        v.* = try kv.appendSliding(c, cache, k, try lone(g, try rows.of(g, extra, u)), newest, window, ring);
        kept[u] = .{ .ctx = v.k.ctx };
        kept[rows.users + u] = .{ .ctx = v.v.ctx };
    }
    return .{ .c = c, .views = views, .kept = kept };
}

/// This rank's part of the attention over the rows `x` `[rows, hidden]`, before the ranks' sum. They are the newest of what `held` holds.
/// `picked` takes the rows' `indexer.picks`.
pub fn attention(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, held: *const Held, x: A, picked: *?A) !A {
    const angles = if (m.index != null) rows.indexed else rows.window;
    const keys = held.kept[0..rows.users];
    const beside = held.kept[rows.users..];
    const window = cfg.sliding_window;
    const q_low = try g.astype(try g.rmsNorm(try m.q_a.times(g, x), m.q_norm, cfg.rms_norm_eps), dtype(x));
    const picks = if (m.index) |*i| try indexer.picks(cfg, i, g, rows, beside, x, q_low) else null;
    picked.* = picks;
    const reads = try g.a.alloc(fast.attn.Row, rows.tokens.len);
    defer g.a.free(reads);
    for (reads, rows.tokens, 0..) |*r, t, i| {
        const cap: u32 = @intCast(shape(keys[t.user])[2]);
        if (m.index != null) r.* = fast.indexer.run(t, picks != null, cap) else {
            const end = cap - (rows.starts[t.user + 1] - @as(u32, @intCast(i))) + 1;
            r.* = .{ .user = t.user, .first = end -| window, .count = @min(end, window), .cap = cap };
        }
    }
    const q = try m.q_b.times(g, q_low);
    const gate = try m.gate.times(g, x);
    const out = try g.a.alloc(A, rows.parts());
    defer g.a.free(out);
    for (out, 0..) |*o, i| {
        const p = rows.part(i);
        for (reads[p.from..p.to]) |*r| r.user -= @intCast(p.first);
        o.* = try attend(cfg, g, &.{
            .q = try p.of(g, q),
            .angles = try p.of(g, angles),
            .kv_b = m.kv_b.codes(),
            .kv = keys[p.first..p.last],
            .rows = reads[p.from..p.to],
            .picks = if (picks) |all| try p.of(g, all) else null,
            .sinks = m.sinks,
            .gate = try p.of(g, gate),
        }, m.kv_b.bits);
    }
    const values = try g.concat(out, 0);
    // A cached row that no layer of this forward reads would wait, with all it is made of, until one does.
    return facts.after(g, try m.out.times(g, values), beside);
}

/// One user's rows as a cache takes them.
fn lone(g: *Graph, x: A) !A {
    return g.reshape(x, &.{ 1, 1, shape(x)[0], shape(x)[1] });
}

/// The rows the cache keeps, from kv_a's product `x`: the latent normed, the rotary part turned.
pub fn rowsOf(g: *Graph, x: A, norm: A, angles: A, eps: f32) !A {
    if (try fast.attn.kvRows(g, x, norm, angles, eps)) |y| return y;
    declined.note(.kv_rows, fast.attn.kvRowsRefusal(g.s, x, norm, angles));
    const rank = shape(norm)[0];
    const latent = try g.astype(try g.rmsNorm(try g.sliceAxis(x, 1, 0, rank), norm, eps), dtype(x));
    return g.concat(&.{ latent, try facts.turned(g, try g.sliceAxis(x, 1, rank, shape(x)[1]), angles) }, 1);
}

/// o_proj's input: every head's values times its gate. `bits` is zero for a `kv_b` of floats.
pub fn attend(cfg: *const Config, g: *Graph, c: *const fast.attn.Call, bits: c_int) !A {
    if (try fast.attn.attend(g, c)) |y| return y;
    declined.note(.attention, fast.attn.refusal(g.s, c));
    const heads = shape(c.sinks)[0];
    const nope: c_int = @intCast(cfg.qk_nope_head_dim);
    const rope: c_int = @intCast(cfg.qk_rope_head_dim);
    const wide: c_int = @intCast(cfg.v_head_dim);
    const kv_b: Matrix = .{ .w = c.kv_b.w, .s = c.kv_b.scales, .b = c.kv_b.biases, .bits = bits };
    const each = try kv_b.as(g, &.{ heads, nope + wide });
    const to_keys = try each.rows(g, 0, nope);
    const to_values = try each.rows(g, nope, nope + wide);
    const sinks = try g.reshape(c.sinks, &.{ heads, 1, 1 });
    const out = try g.a.alloc(A, c.kv.len);
    defer g.a.free(out);
    var from: usize = 0;
    for (c.kv, out, 0..) |held, *o, u| {
        var to = from;
        while (to < c.rows.len and c.rows[to].user == u) to += 1;
        const n: c_int = @intCast(to - from);
        const cut = [2]c_int{ @intCast(from), @intCast(to) };
        const cached = try g.astype(try g.reshape(held, &.{ -1, shape(held)[3] }), .float32);
        const split = try g.reshape(try g.sliceAxis(c.q, 0, cut[0], cut[1]), &.{ n, heads, nope + rope });
        const q = try g.mulScalar(try g.astype(try g.transpose(split, &.{ 1, 0, 2 }), .float32), 1 / @sqrt(@as(f32, @floatFromInt(nope + rope))));
        const turned = try facts.turned(g, try g.sliceAxis(q, 2, nope, nope + rope), try g.sliceAxis(c.angles, 0, cut[0], cut[1]));
        const row = try g.concat(&.{ try to_keys.back(g, try g.sliceAxis(q, 2, 0, nope)), turned }, 2);
        const reads = try mask(g, c.rows[from..to], if (c.picks) |p| try g.sliceAxis(p, 0, cut[0], cut[1]) else null, shape(cached)[0]);
        const summed = try read(g, row, cached, reads, sinks, @intCast(cfg.kv_lora_rank));
        o.* = try g.reshape(try g.transpose(try to_values.each(g, summed), &.{ 1, 0, 2 }), &.{ n, heads * wide });
        from = to;
    }
    return g.astype(try g.mul(try g.concat(out, 0), try g.sigmoid(c.gate)), dtype(c.q));
}

/// `[rows, tokens]`, true where a row reads a token of its user's cache: its run, and the groups it picked.
fn mask(g: *Graph, rows: []const fast.attn.Row, picks: ?A, tokens: c_int) !A {
    const n: c_int = @intCast(rows.len);
    const ends = try g.a.alloc(i32, 2 * rows.len);
    defer g.a.free(ends);
    for (rows, ends[0..rows.len], ends[rows.len..]) |r, *a, *b| {
        a.* = @intCast(r.first);
        b.* = @intCast(r.first + r.count);
    }
    const token = try g.arange(0, @floatFromInt(tokens), 1, .int32);
    const from = try g.fromSlice(i32, ends[0..rows.len], &.{ n, 1 });
    const to = try g.fromSlice(i32, ends[rows.len..], &.{ n, 1 });
    const own = try g.call(mlx.mlx_logical_and, .{ try g.call(mlx.mlx_greater_equal, .{ token, from }), try g.less(token, to) });
    const p = picks orelse return own;
    const groups = @divFloor(tokens + config.pool - 1, config.pool);
    // The picks below zero go to a group behind the last.
    const none = try g.fromSlice(i32, &.{0}, &.{1});
    const at = try g.where(try g.less(p, none), try g.fromSlice(i32, &.{groups}, &.{1}), p);
    const hit = try g.call(mlx.mlx_put_along_axis, .{ try g.zeros(&.{ n, groups + 1 }, .bool_), at, try g.ones(&.{1}, .bool_), 1 });
    return g.call(mlx.mlx_logical_or, .{ own, try g.sliceAxis(try g.repeat(hit, config.pool, 1), 1, 0, tokens) });
}

/// Each head's and row's sum of the latents it reads, `[heads, rows, rank]`. The sink is one more key in the softmax, with a value of zero:
/// the sum over the others shrinks by the share it takes.
fn read(g: *Graph, q: A, cached: A, reads: A, sinks: A, rank: c_int) !A {
    const all = try g.matmul(q, try g.transpose(cached, &.{ 1, 0 }));
    const scores = try g.where(reads, all, try g.scalar(-std.math.inf(f32), .float32));
    const kept = try g.sigmoid(try g.sub(try g.call(mlx.mlx_logsumexp_axis, .{ scores, 2, true }), sinks));
    return g.mul(try g.matmul(try g.softmax(scores, 2, true), try g.sliceAxis(cached, 1, 0, rank)), kept);
}
