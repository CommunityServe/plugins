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
    /// What went into the caches of all rows.
    row: [2]A,
    /// q_b's product of the rows, where the append waits for it or it came from `Early`.
    q: ?A = null,
    /// `absorbed` of `q`.
    absorbed: ?A = null,
    /// `Long.low`.
    low: ?A = null,

    pub fn deinit(h: *const Held) void {
        for (h.views) |*v| kv.release(h.c, v);
        h.c.g.a.free(h.views);
        h.c.g.a.free(h.kept);
    }
};

/// The beginning of a layer that reads one row (`fast/five.zig`): what the four launches read, and what the first of them made.
pub const Early = struct { call: fast.five.Call, first: fast.five.First };

/// Enters a layer with q_a's and kv_a's products beside the launch that makes their input. Null where they come behind that launch: more
/// rows than one, picks, which read the normed query and wait for `x`'s index row anyway, or weights that the kernels do not take.
pub fn begin(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, x: fast.hc.Streams, site: *const fast.hc.Site, eps: fast.hc.Eps) !?Early {
    if (rows.tokens.len != 1 or (m.index != null and indexer.picking(cfg, rows))) return null;
    const call: fast.five.Call = .{ .x = x, .site = site, .q_a = m.q_a.codes(), .q_norm = m.q_norm, .q_b = m.q_b.codes(), .kv_a = m.kv_a.codes(), .kv_norm = m.kv_norm, .angles = if (m.index != null) rows.indexed else rows.window, .eps = eps };
    return .{ .call = call, .first = try fast.five.steps.enter(g, &call) orelse return null };
}

/// q_b's product of one row, which goes before the append, or of the rows of `early`. Null where the attention makes it.
pub fn firstQuery(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, x: A, early: ?*const Early) !?A {
    if (early) |e| return try fast.five.steps.query(g, &e.call, &e.first);
    return if (rows.tokens.len == 1) try query(cfg, m, g, rows, x) else null;
}

/// What an indexed layer that picks groups for one row makes before its index row.
///
/// The scores read the cache behind its append, so they wait for `x`'s index row, whose chain is three launches long: key, row, append. MLX encodes a
/// launch as late as its readers allow and gave each of the three a barrier of its own, between those of the query's chain. Each goes behind the
/// launches that can run beside the one before it, and so beside the query's.
pub const Long = struct {
    /// The products of q_a and kv_a, beside which the index row's key is made.
    raw: [2]A,
    /// The normed query, and the row the KV keeps: beside them the index row is made.
    low: A,
    own: A,

    /// Null for any other layer, and for more rows.
    pub fn of(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, x: A) !?Long {
        if (!ties or m.index == null or rows.tokens.len != 1 or !indexer.picking(cfg, rows)) return null;
        tied += 1;
        const raw = .{ try m.q_a.times(g, x), try m.kv_a.times(g, x) };
        return .{ .raw = raw, .low = try normed(cfg, m, g, raw[0], x), .own = try rowsOf(g, raw[1], m.kv_norm, rows.indexed, cfg.rms_norm_eps) };
    }
};
/// For tests: whether layers take `Long`, and how many did.
pub var ties = true;
pub var tied: usize = 0;

/// One row's `absorb` of the query `q`, for the layer's index row to wait for: that then runs beside the longer reads of the cache. Its key's product
/// `raw` stays beside `q`'s.
pub fn absorbed(m: *const Attention, g: *Graph, rows: *const facts.Rows, q: A, raw: A) !?A {
    return if (rows.tokens.len == 1) fast.attn.absorbed(g, try facts.after(g, q, &.{raw}), rows.indexed, m.kv_b.codes(), m.sinks) else null;
}

/// Appends to the caches what they keep of the rows `x` `[rows, hidden]`, from `early`'s products if the layer began so. `q` is `firstQuery`'s. The
/// `long` is `Long.of`'s. The result lives no longer than `c`'s graph.
pub fn append(cfg: *const Config, m: *const Attention, c: *const Ctx, rows: *const facts.Rows, beside: *const Beside, x: A, early: ?*const Early, q: ?A, long: ?*const Long) !Held {
    const g = c.g;
    const angles = if (m.index != null) rows.indexed else rows.window;
    var own = if (long) |s| s.own else if (early) |e| try fast.five.steps.cacheRow(g, &e.call, &e.first) else try rowsOf(g, try m.kv_a.times(g, x), m.kv_norm, angles, cfg.rms_norm_eps);
    // The query's product before the append, which then runs beside `absorb`: a barrier less. MLX encodes a launch as late as its readers allow,
    // and gave kv_a, or of the five rows' products q_a's, a level of its own.
    if (q) |first| own = try facts.after(g, own, &.{first});
    const extra = if (cfg.guest(c.layer)) |i| try g.concat(&.{ beside.ids, beside.index[i] }, 1) else if (m.index != null) beside.index[c.layer] else beside.ids;

    const views = try g.a.alloc(kit.abi.plugin.KvView, rows.users);
    @memset(views, .{});
    errdefer {
        for (views) |*v| kv.release(c, v);
        g.a.free(views);
    }
    const kept = try g.a.alloc(A, 2 * rows.users);
    errdefer g.a.free(kept);
    for (views, c.caches, 0..) |*v, cache, u| {
        v.* = try put(cfg, m, c, cache, c.positions[u], try rows.of(g, own, u), try rows.of(g, extra, u));
        kept[u] = .{ .ctx = v.k.ctx };
        kept[rows.users + u] = .{ .ctx = v.v.ctx };
    }
    return .{ .c = c, .views = views, .kept = kept, .row = .{ own, extra }, .q = q, .low = if (long) |s| s.low else null };
}

/// q_b's product of the rows `x`. Null for an indexed layer with more rows than one, or whose picks read the normed query too.
fn query(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, x: A) !?A {
    if (m.index != null and (rows.tokens.len != 1 or indexer.picking(cfg, rows))) return null;
    const low = try m.q_a.times(g, x);
    if (shape(x)[0] == 1 and m.q_b.bits == 8) if (try fast.attn.normedProduct(g, low, m.q_norm, m.q_b.codes(), cfg.rms_norm_eps)) |q| return q;
    return try m.q_b.times(g, try normed(cfg, m, g, low, x));
}

fn normed(cfg: *const Config, m: *const Attention, g: *Graph, low: A, x: A) !A {
    return g.astype(try g.rmsNorm(low, m.q_norm, cfg.rms_norm_eps), dtype(x));
}

/// Writes one user's rows behind the `at` that `cache` holds of layer `c.layer`. The caller releases the view.
pub fn put(cfg: *const Config, m: *const Attention, c: *const Ctx, cache: kit.abi.plugin.Handle, at: u32, own: A, extra: A) !kit.abi.plugin.KvView {
    const n: u32 = @intCast(shape(own)[0]);
    const window: u32 = if (m.index != null) 0 else cfg.sliding_window;
    const ring = if (m.index != null) 0 else kit.config.sliding_ring.rows(window);
    const newest = if (m.index != null) 0 else @min(at + n, window + n - 1);
    return kv.appendSliding(c, cache, try lone(c.g, own), try lone(c.g, extra), newest, window, ring);
}

/// This rank's part of the attention over the rows `x` `[rows, hidden]`, before the ranks' sum. They are the newest of what `held` holds.
/// `picked` takes the rows' `indexer.picks`.
pub fn attention(cfg: *const Config, m: *const Attention, g: *Graph, rows: *const facts.Rows, held: *const Held, x: A, picked: *?A) !A {
    const angles = if (m.index != null) rows.indexed else rows.window;
    const keys = held.kept[0..rows.users];
    const beside = held.kept[rows.users..];
    const window = cfg.sliding_window;
    const ready = held.q orelse try query(cfg, m, g, rows, x);
    const q_low = held.low orelse if (ready == null) try normed(cfg, m, g, try m.q_a.times(g, x), x) else x;
    // Without picks nothing reads the query here.
    const picks = if (m.index) |*i| try indexer.picks(cfg, i, g, rows, beside, x, q_low, held.low != null) else null;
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
    const q = ready orelse try m.q_b.times(g, q_low);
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
            .alone = rows.tokens.len == 1,
            .absorbed = held.absorbed,
        }, m.kv_b.bits);
    }
    const values = try g.concat(out, 0);
    // The cached rows are tied before this product: behind it the CPU would read their node and not the kernel's array.
    if (rows.tokens.len == 1 and m.out.bits == 8) if (try m.out.codes().ringing(g, try facts.after(g, values, beside))) |y| return y;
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
    var gate = c.gate;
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
        const less = if (c.less) |x| try g.sliceAxis(x, 0, @intCast(u), @intCast(u + 1)) else null;
        const reads = try mask(g, c.rows[from..to], less, if (c.picks) |p| try g.sliceAxis(p, 0, cut[0], cut[1]) else null, shape(cached)[0]);
        const summed = try read(g, row, cached, reads, sinks, @intCast(cfg.kv_lora_rank));
        if (c.alone) gate = try fast.attn.gateBehind(g, gate, summed);
        o.* = try g.reshape(try g.transpose(try to_values.each(g, summed), &.{ 1, 0, 2 }), &.{ n, heads * wide });
        from = to;
    }
    return g.astype(try g.mul(try g.concat(out, 0), try g.sigmoid(gate)), dtype(c.q));
}

/// `[rows, tokens]`, true where a row reads a token of its user's cache: its run, and the groups it picked.
fn mask(g: *Graph, rows: []const fast.attn.Row, less: ?A, picks: ?A, tokens: c_int) !A {
    const n: c_int = @intCast(rows.len);
    const ends = try g.a.alloc(i32, 2 * rows.len);
    defer g.a.free(ends);
    for (rows, ends[0..rows.len], ends[rows.len..]) |r, *a, *b| {
        a.* = @intCast(r.first);
        b.* = @intCast(r.first + r.count);
    }
    const token = try g.arange(0, @floatFromInt(tokens), 1, .int32);
    const from = try g.fromSlice(i32, ends[0..rows.len], &.{ n, 1 });
    var to = try g.fromSlice(i32, ends[rows.len..], &.{ n, 1 });
    if (less) |x| to = try g.add(to, x);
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
