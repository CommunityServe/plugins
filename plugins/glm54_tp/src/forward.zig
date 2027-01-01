//! GLM-5.4's text forward on one rank: prelude, the loop's passes, coda. The ranks run it on the same ids and meet only
//! in the sum after each attention output and each MLP, and in the gather of the logits, one after another.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const load = @import("load.zig");
const q4k = @import("q4k.zig");
const sparse = @import("sparse.zig");
const config = @import("../config.zig");
const Config = config.Config;
const sliding_ring = kit.config.sliding_ring;
const Kernel = @import("launch.zig").Kernel;
const launch = @import("launch.zig").launch;

const Array = mlx.mlx_array;
const shapeOf = mlx.getShape;

/// The most numbers one launch of a prompt holds. A prompt's rows are taken in as many parts as that needs. MLX drops its
/// spare buffers once all memory in use passes 95% of the GPU's limit, and the released weights leave 1 to 5 GB below
/// that: larger launches then wait for new memory. With 1 GB to spare, a pass of 1,024 rows after 8,192 took 624 ms
/// at four times the last two limits and 452 at these; with 8 GB, 404 and 430 (M5 Ultra, 8 real layers).
pub const Limits = struct {
    /// Attention scores over every token: heads x rows x tokens.
    attention: usize = 1 << 29,
    /// The indexer's scores: its heads x rows x tokens.
    index: usize = 1 << 24,
    /// The indexer's scores where its own launch sums the heads: rows x tokens.
    sums: usize = 1 << 26,
    /// Fetched keys: rows x tokens read x key width.
    picked: usize = 1 << 25,
    /// From this many tokens held, a prompt's rows fetch the keys they read. Below it, scoring every token and masking
    /// is faster: 604 against 481 tok/s at 4,573 tokens, level at 11,295 (two M5 Ultras). The sparse launch reads only
    /// the picks as soon as there are any.
    fetch: c_int = 9216,
    /// Up to this many rows (a token and its drafts) fetch their keys however few tokens are held.
    few: c_int = 8,
    /// From this many picks (rows x experts) in a call, the experts are computed in their own order. For eight rows
    /// and fewer the ordering costs more than it saves: 793 against 706 us a layer at four rows (M5 Ultra).
    sorted: c_int = 72,
    /// The routed layer of up to `few` rows in the kit's combined launches.
    combined: bool = true,
    /// One row's picks are read where the cache has them, as a few rows' are.
    single: bool = false,
    /// The selection and the attention over it in the launches of `sparse.zig`, where the GPU has matrix units.
    sparse: bool = true,
    /// From this many rows, a prompt's sums between two ranks are made in halves where the host offers it
    /// (`DistOps.prefill_halves`): a rank computes the second half while the first is on the wire. Each half reads every
    /// expert, 2.6 GB a visit, so it only pays in wide passes: 826 against 889 tok/s at 2,048 rows, level at 4,096, 1,039
    /// against 1,009 at 8,192 (39,266 tokens, two M5 Ultras).
    halves: c_int = 6144,
    /// From this many tokens held, two ranks each score half of a prompt's rows and hand each other the picks. A row's
    /// picks take 8 KB on the wire however long the text is; scoring it takes longer the longer the text.
    share: c_int = 32768,
    /// And from this many rows.
    share_rows: c_int = 128,
    /// A prompt's experts are added up where they lie, in one launch.
    weighed: bool = true,
    /// Every activation in F32, to judge rounding by.
    exact: bool = false,
};

/// Whether the indexer's scores and picks come from the launches of `sparse.zig`.
pub fn summed(c: *const Config) bool {
    return (Limits{}).sparse and kit.mlx_device.naxAvailable() and c.index_heads == 32 and c.index_dim == 128;
}

/// Whether a prompt's attention does. The draft layer's never does.
pub fn attended(c: *const Config) bool {
    return (Limits{}).sparse and kit.mlx_device.naxAvailable() and c.latent == 512 and c.rope == 64 and @rem(c.heads, 64) == 0 and
        !c.drafts;
}

pub const Model = struct {
    c: *const Config,
    w: load.Bound,
    s: mlx.mlx_stream,
    shard: load.Shard = .{},
    /// Null when this rank holds the whole model.
    dist: ?abi.DistOps = null,
    limits: Limits = .{},

    pub fn heads(m: *const Model) c_int {
        return @intCast(m.c.heads / m.shard.size);
    }

    pub fn collective(m: *const Model, g: *Graph, x: Array, comptime which: enum { sum, gather }) !Array {
        const d = m.dist orelse return x;
        var out: abi.Array = .{};
        const v = (if (which == .sum) d.all_sum else d.all_gather)(d.ctx, .{ .ctx = x.ctx }, &out);
        if (!v.isOk() or out.ctx == null) {
            std.log.err("glm54_tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
            return error.Glm54TpCollective;
        }
        return g.adopt(.{ .ctx = out.ctx });
    }
};

/// One slot's call: `rows` tokens after the `at` its cache holds.
pub const Step = struct {
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    at: u32,
    rows: u32,
    eval_every: u32 = 0,

    pub fn held(st: *const Step) c_int {
        return @intCast(st.at + st.rows);
    }
};

/// What a visit's entry holds: `[tokens, latent + rope]` where the visit selects, else the compressed rows and their
/// rope keys apart.
const Keys = union(enum) {
    whole: Array,
    parts: [2]Array,

    /// The rows `pick` names, `[tokens, latent + rope]`. Rows are fetched before parts are joined, or every token held
    /// would be copied.
    fn read(k: Keys, g: *Graph, pick: Pick) !Array {
        const ids = switch (pick) {
            .all => null,
            .tokens => |t| try g.reshape(t, &.{-1}),
        };
        switch (k) {
            .whole => |x| return if (ids) |i| g.take(x, i, 0) else x,
            .parts => |xs| return g.concat(&(if (ids) |i| [2]Array{ try g.take(xs[0], i, 0), try g.take(xs[1], i, 0) } else xs), 1),
        }
    }

    /// The rows `ids` `[rows, reads]` names, `[rows, reads, latent + rope]`.
    fn fetch(k: Keys, g: *Graph, ids: Array) !Array {
        return switch (k) {
            .whole => |x| g.take(x, ids, 0),
            .parts => |xs| g.concat(&.{ try g.take(xs[0], ids, 0), try g.take(xs[1], ids, 0) }, 2),
        };
    }

    fn kept(k: Keys, keep: *Graph) !Keys {
        return switch (k) {
            .whole => |x| .{ .whole = try keep.keep(x) },
            .parts => |xs| .{ .parts = .{ try keep.keep(xs[0]), try keep.keep(xs[1]) } },
        };
    }
};

/// The tokens each query row may read: every one up to itself, or those of its `[rows, topk]` picks. A prompt's picks
/// stay as they are until a launch needs its mask: a mask of every row and token is 0.6 GB at 300,000 tokens, and the
/// loop's first pass leaves one a layer for the second.
const Pick = union(enum) { all, tokens: Array };

/// A chain of guesses. They all read what the first one picked, as the checkpoint asks for
/// (`index_share_for_mtp_iteration`), and each other.
pub const Aside = struct {
    /// Every guess so far but the first, `[guesses, latent + rope]`.
    rows: Array = .{},
    /// The first guess's picks `[1, topk]`; null where it read every token held.
    picks: ?Array = null,
};

/// What the visits hand on. The draft layer runs by itself, as a run of one visit.
pub const Run = struct {
    m: *const Model,
    st: Step,
    /// Tokens before this one are never read. The draft layer's row for token 0 stands for no pair.
    first: c_int = 0,
    /// Set for a guess after another, whose row stays out of the cache.
    aside: ?*Aside = null,
    /// The rows a visit of the draft layer put into the cache, `[1, 1, rows, latent + rope]` and `[1, 1, rows, index]`.
    fresh: ?[2]Array = null,
    /// The last selection made, and whether a later pass of the loop reads it again.
    pick: Pick = .all,
    pick_again: bool = false,
    /// What the loop's first pass read, a layer each; the later passes read it again.
    anchors: []Anchor,
    /// `[rows, rows held]` over a repeated visit's own rows, the same for every one of them; null for one row.
    window: ?Array = null,
    /// Selection keys stored but not read, because everything held is still read. The output is made to depend on them:
    /// a conversation shorter than `topk` would otherwise carry each token's store uncomputed to the first selection.
    unread: [config.max_layers]Array = undefined,
    unread_len: usize = 0,

    /// `keys`: every token held for `pick` to choose from, as the cache stores them (joining their parts would copy the
    /// text, a layer after another: 7 GB at 300,000 tokens), or a single row's picks themselves. `fetched`: each row's
    /// picks, `[rows, topk, latent + rope]`.
    const Anchor = struct { pick: Pick, keys: Keys, fetched: bool = false };
};

fn dim(x: Array, axis: usize) c_int {
    return shapeOf(x)[axis];
}

fn call(g: *Graph, comptime f: anytype, args: anytype) !Array {
    return g.call(f, args);
}

/// `[tokens, ...]` positions `from..to`.
fn positions(g: *Graph, from: c_int, to: c_int) !Array {
    return g.arange(@floatFromInt(from), @floatFromInt(to), 1, .int32);
}

/// Whether rows `lo..hi` of the call come at or after each token held, `[rows, tokens]`.
fn causal(g: *Graph, st: *const Step, lo: c_int, hi: c_int) !Array {
    const at: c_int = @intCast(st.at);
    const rows = try g.expandDims(try positions(g, at + lo, at + hi), 1);
    return call(g, mlx.mlx_greater_equal, .{ rows, try g.expandDims(try positions(g, 0, st.held()), 0) });
}

/// The rope over adjacent pairs of `x` `[..., rows, rope]`, whose first row is token `at`. Text gives GLM-5.4's three
/// position axes the same value, which makes its interleaved sections this plain rope.
fn rope(g: *Graph, m: *const Model, x: Array, at: u32) !Array {
    return call(g, mlx.mlx_fast_rope, .{ x, dim(x, shapeOf(x).len - 1), true, mlx.mlx_optional_float.some(m.c.theta), 1.0, @as(c_int, @intCast(at)), Array{} });
}

/// `scores` below the best `k` of a row are left out: the columns of the best `k`, in no order.
pub fn best(g: *Graph, scores: Array, k: c_int) !Array {
    const axis: usize = shapeOf(scores).len - 1;
    return g.sliceAxis(try g.argpartition(try g.neg(scores), k - 1, @intCast(axis)), axis, 0, k);
}

/// The rows of `x`, at most `limit / each` at a time, through `part`, joined on `axis`. Each part is computed before
/// the next is built, or MLX would hold the scores of many at once. Every rank cuts the same parts.
fn inParts(g: *Graph, rows: c_int, each: usize, limit: usize, axis: c_int, ctx: anytype, comptime part: anytype) !Array {
    const most: c_int = @intCast(std.math.clamp(limit / @max(each, 1), 1, @as(usize, @intCast(rows))));
    if (most == rows) return part(ctx, g, 0, rows);
    var done: std.ArrayList(Array) = .empty;
    defer done.deinit(g.a);
    var at: c_int = 0;
    while (at < rows) : (at += most) {
        var c = g.scope();
        defer c.deinit();
        const y = try g.keep(try part(ctx, &c, at, @min(rows, at + most)));
        try mlx.check(mlx.mlx_array_eval(y));
        try done.append(g.a, y);
    }
    return g.concat(done.items, axis);
}

/// A selecting layer's own look at every token held.
const Select = struct {
    m: *const Model,
    l: *const load.Indexer,
    st: *const Step,
    /// `[heads, rows, dim]`, `[rows, heads]` in F32 and every token's key `[tokens, dim]`.
    q: Array,
    weights: Array,
    keys: Array,
    k: c_int,
    /// The first token that may be picked.
    first: c_int,

    /// This visit's keys `[1, 1, rows, dim]`. The reference turns keys and queries by the same orthonormal Hadamard
    /// matrix before it stores and multiplies them. That leaves every product as it was, so it is not done here. In BF16
    /// the reference also rounds the turned values, which moves a product by the size of BF16's own rounding.
    fn newKeys(g: *Graph, m: *const Model, l: *const load.Indexer, raw: Array, at: u32) !Array {
        const k = try g.astype(try g.layerNorm(try g.astype(raw, .float32), l.k_norm, l.k_bias, 1e-6), kit.mlx_ops.dtype(raw));
        return g.reshape(try turned(g, m, k, at), &.{ 1, 1, dim(raw, 1), @intCast(m.c.index_dim) });
    }

    /// The rope on the first `rope` values, the rest as they are.
    fn turned(g: *Graph, m: *const Model, x: Array, at: u32) !Array {
        const axis = shapeOf(x).len - 1;
        const r: c_int = @intCast(m.c.rope);
        const head = try rope(g, m, try g.sliceAxis(x, axis, 0, r), at);
        return if (dim(x, axis) == r) head else g.concat(&.{ head, try g.sliceAxis(x, axis, r, dim(x, axis)) }, @intCast(axis));
    }

    fn open(g: *Graph, m: *const Model, l: *const load.Indexer, st: *const Step, x: Array, q_low: Array, keys: Array, first: c_int) !Select {
        const n: c_int = @intCast(m.c.index_heads);
        const d: c_int = @intCast(m.c.index_dim);
        const q = try g.transpose(try g.reshape(try l.q.forward(g, q_low), &.{ -1, n, d }), &.{ 1, 0, 2 });
        const w = try l.weights.forward(g, try g.astype(try g.reshape(x, &.{ -1, dim(x, 2) }), .float32));
        return .{
            .m = m,
            .l = l,
            .st = st,
            .q = try turned(g, m, q, st.at),
            .weights = try g.mulScalar(w, 1 / @sqrt(@as(f32, @floatFromInt(n)))),
            .keys = if (first > 0) try g.sliceAxis(keys, 0, first, dim(keys, 0)) else keys,
            .k = @intCast(m.c.index_topk),
            .first = first,
        };
    }

    /// `rows` in the launches of `sparse.zig`, the picks in order; null where they do not serve the model.
    fn summed(p: Select, g: *Graph, lo: c_int, hi: c_int) !?Array {
        const q = try g.contiguous(try g.transpose(try g.sliceAxis(p.q, 1, lo, hi), &.{ 1, 0, 2 }));
        const w = try g.mulScalar(try g.sliceAxis(p.weights, 0, lo, hi), 1 / @sqrt(@as(f32, @floatFromInt(dim(p.q, 2)))));
        const at: c_int = @as(c_int, @intCast(p.st.at)) - p.first;
        const scores = try sparse.scores(g, q, try g.astype(try g.contiguous(w), .float32), p.keys, at + lo) orelse return null;
        const picks = try sparse.top(g, scores, try positions(g, at + lo + 1, at + hi + 1), p.k);
        // A row with fewer tokens before it than `topk` names the last one held for the rest, which it does not read.
        const known = try g.minimum(picks, try g.adopt(mlx.mlx_array_new_int(dim(p.keys, 0) - 1)));
        return if (p.first > 0) try g.add(known, try g.adopt(mlx.mlx_array_new_int(p.first))) else known;
    }

    fn sums(p: Select, g: *Graph, lo: c_int, hi: c_int) !Array {
        return try p.summed(g, lo, hi) orelse p.rows(g, lo, hi);
    }

    /// Whether `summed` serves the model.
    fn whole(p: Select) bool {
        return p.m.limits.sparse and kit.mlx_device.naxAvailable() and dim(p.q, 0) == 32 and dim(p.q, 2) == 128 and
            dim(p.keys, 0) >= 8 and dim(p.keys, 1) == 128 and kit.mlx_ops.dtype(p.q) == .bfloat16 and kit.mlx_ops.dtype(p.keys) == .bfloat16;
    }

    /// The tokens rows `lo..hi` pick, `[rows, topk]`.
    fn rows(p: Select, g: *Graph, lo: c_int, hi: c_int) !Array {
        const n = dim(p.q, 0);
        const held = dim(p.keys, 0);
        const q = try g.astype(try g.reshape(try g.sliceAxis(p.q, 1, lo, hi), &.{ n * (hi - lo), dim(p.q, 2) }), .float32);
        const products = try g.mulScalar(try g.matmul(q, try g.transpose(try g.astype(p.keys, .float32), &.{ 1, 0 })), 1 / @sqrt(@as(f32, @floatFromInt(dim(p.q, 2)))));
        const seen = try g.transpose(try g.reshape(try g.maximum(products, try g.scalar(0, .float32)), &.{ n, hi - lo, held }), &.{ 1, 0, 2 });
        const w = try g.expandDims(try g.sliceAxis(p.weights, 0, lo, hi), 1);
        var scores = try g.reshape(try g.matmul(w, seen), &.{ hi - lo, held });
        if (p.st.rows > 1) {
            const reads = try causal(g, p.st, lo, hi);
            scores = try g.where(if (p.first > 0) try g.sliceAxis(reads, 1, p.first, p.st.held()) else reads, scores, try g.scalar(-std.math.inf(f32), .float32));
        }
        const picks = try best(g, scores, p.k);
        // A slice of the partition alone would hold on to a position for every token.
        return g.contiguous(if (p.first > 0) try g.add(picks, try g.astype(try g.adopt(mlx.mlx_array_new_int(p.first)), kit.mlx_ops.dtype(picks))) else picks);
    }

    fn pick(p: Select, g: *Graph) !Pick {
        const n: c_int = @intCast(p.st.rows);
        const lim = &p.m.limits;
        if (p.m.dist == null or p.m.shard.size != 2 or n < @max(lim.share_rows, 2) or p.st.held() < lim.share) return .{ .tokens = try p.some(g, 0, n) };
        // Each rank takes as many rows. Of an odd number, both take the middle one, and the second rank's is dropped.
        const each = @divTrunc(n + 1, 2);
        const from = if (p.m.shard.rank == 0) 0 else n - each;
        const mine = try g.contiguous(try g.astype(try p.some(g, from, from + each), .int32));
        const all = try p.m.collective(g, mine, .gather);
        if (@rem(n, 2) == 0) return .{ .tokens = all };
        return .{ .tokens = try g.concat(&.{ try g.sliceAxis(all, 0, 0, each), try g.sliceAxis(all, 0, each + 1, 2 * each) }, 0) };
    }

    /// The tokens rows `from..to` pick, in as many parts as their scores need.
    fn some(p: Select, g: *Graph, from: c_int, to: c_int) !Array {
        const held: usize = @intCast(p.st.held());
        const part: Part = .{ .p = p, .from = from };
        // The scores go as soon as the picks are made, not with the visit.
        var c = g.scope();
        defer c.deinit();
        if (p.whole()) return g.keep(try inParts(&c, to - from, held, p.m.limits.sums, 0, part, Part.sums));
        return g.keep(try inParts(&c, to - from, held * p.m.c.index_heads, p.m.limits.index, 0, part, Part.rows));
    }

    const Part = struct {
        p: Select,
        from: c_int,

        fn sums(x: Part, g: *Graph, lo: c_int, hi: c_int) !Array {
            return x.p.sums(g, x.from + lo, x.from + hi);
        }

        fn rows(x: Part, g: *Graph, lo: c_int, hi: c_int) !Array {
            return x.p.rows(g, x.from + lo, x.from + hi);
        }
    };
};

/// Attention over compressed rows: a query is taken into the latent space once, so no token is expanded to every head.
const Attend = struct {
    /// `[heads, rows, latent + rope]`.
    q: Array,
    /// `[tokens, latent + rope]` and `[tokens, latent]`.
    keys: Array,
    values: Array,
    scale: f32,
    st: *const Step,
    /// What the rows read of the first `st.held()` keys.
    pick: Pick,
    /// `[rows, tokens]` over the keys after those.
    window: ?Array,
    /// The first token a row reads where it reads all of them.
    first: c_int = 0,

    /// What rows `lo..hi` read, `[rows, tokens]`; null when that is every key.
    fn mask(p: Attend, g: *Graph, lo: c_int, hi: c_int) !?Array {
        if (p.st.rows == 1) return null;
        var y = try causal(g, p.st, lo, hi);
        switch (p.pick) {
            .all => if (p.first > 0) {
                const token = try g.expandDims(try positions(g, 0, p.st.held()), 0);
                y = try call(g, mlx.mlx_logical_and, .{ y, try call(g, mlx.mlx_greater_equal, .{ token, try g.adopt(mlx.mlx_array_new_int(p.first)) }) });
            },
            .tokens => |ids| {
                const none = try g.zeros(&.{ hi - lo, p.st.held() }, .bool_);
                const marked = try call(g, mlx.mlx_put_along_axis, .{ none, try g.sliceAxis(ids, 0, lo, hi), try g.ones(&.{ 1, 1 }, .bool_), 1 });
                // A row with fewer tokens before it than `topk` also picked some after it.
                y = try call(g, mlx.mlx_logical_and, .{ marked, y });
            },
        }
        return if (p.window) |w| try g.concat(&.{ y, try g.sliceAxis(w, 0, lo, hi) }, 1) else y;
    }

    /// Rows `lo..hi` in the latent space, `[heads, rows, latent]`.
    fn rows(p: Attend, g: *Graph, lo: c_int, hi: c_int) !Array {
        const h = dim(p.q, 0);
        const n = hi - lo;
        const held = dim(p.keys, 0);
        const q = try g.reshape(try g.sliceAxis(p.q, 1, lo, hi), &.{ h * n, dim(p.q, 2) });
        var scores = try g.reshape(try g.mulScalar(try g.matmul(q, try g.transpose(p.keys, &.{ 1, 0 })), p.scale), &.{ h, n, held });
        if (try p.mask(g, lo, hi)) |reads| scores = try g.where(reads, scores, try g.scalarLike(scores, -std.math.inf(f32)));
        const share = try g.reshape(try g.softmax(scores, 2, true), &.{ h * n, held });
        return g.reshape(try g.matmul(share, p.values), &.{ h, n, dim(p.values, 1) });
    }
};

/// Attention of a prompt's rows over the tokens each one reads, fetched a row at a time. What it holds does not grow
/// with the tokens held, so MLX can use the same buffers again: scores over every token are new sizes in each call.
const AttendPicked = struct {
    /// `[rows, heads, latent + rope]`.
    q: Array,
    /// The tokens held, of which each row reads `ids` `[rows, topk]`. Where `ids` is null, each row's picks already,
    /// `[rows, topk, latent + rope]`.
    keys: Keys,
    ids: ?Array,
    /// This pass's own last rows `[own, latent + rope]` in a repeated visit, and the ones each row reads of them,
    /// `[rows, window]`.
    last: ?[2]Array,
    /// Whether each row reads each of its picks, then of its window, `[rows, reads]`.
    reads: Array,
    latent: c_int,
    scale: f32,

    /// Rows `lo..hi` in the latent space, `[heads, rows, latent]`.
    fn rows(p: AttendPicked, g: *Graph, lo: c_int, hi: c_int) !Array {
        var keys = if (p.ids) |x| try p.keys.fetch(g, try g.sliceAxis(x, 0, lo, hi)) else try g.sliceAxis(p.keys.whole, 0, lo, hi);
        if (p.last) |l| keys = try g.concat(&.{ keys, try g.take(l[0], try g.sliceAxis(l[1], 0, lo, hi), 0) }, 1);
        const q = try g.sliceAxis(p.q, 0, lo, hi);
        const scores = try g.mulScalar(try g.matmul(q, try g.transpose(keys, &.{ 0, 2, 1 })), p.scale);
        const reads = try g.expandDims(try g.sliceAxis(p.reads, 0, lo, hi), 1);
        const share = try g.softmax(try g.where(reads, scores, try g.scalarLike(scores, -std.math.inf(f32))), 2, true);
        return g.transpose(try g.matmul(share, try g.sliceAxis(keys, 2, 0, p.latent)), &.{ 1, 0, 2 });
    }

    /// All rows at once, which read the tokens where the cache has them: `rows` in a launch of `sparse.zig`.
    fn whole(p: AttendPicked, g: *Graph, q: Array) !Array {
        const held: sparse.Store = switch (p.keys) {
            .whole => |x| .{ .latent = x, .rot = null },
            .parts => |xs| .{ .latent = xs[0], .rot = xs[1] },
        };
        var ids = p.ids.?;
        var own: ?sparse.Store = null;
        if (p.last) |l| {
            own = .{ .latent = try g.contiguous(try g.sliceAxis(l[0], 1, 0, p.latent)), .rot = try g.contiguous(try g.sliceAxis(l[0], 1, p.latent, dim(l[0], 1))) };
            const past = try g.adopt(mlx.mlx_array_new_int(dim(held.latent, 0)));
            ids = try g.concat(&.{ ids, try g.astype(try g.add(l[1], past), .int32) }, 1);
        }
        const unread = try g.adopt(mlx.mlx_array_new_int(-1));
        return sparse.attend(g, q, held, own, try g.where(p.reads, ids, unread), p.scale);
    }

    /// `picks` `[rows, topk]` among the first `st.held()` tokens. `last` holds this pass's newest tokens, of which a row
    /// reads itself and the `window - 1` before it. `fetched`: `keys` are the picks' rows already.
    fn open(g: *Graph, st: *const Step, q: Array, scale: f32, keys: Keys, picks: Array, fetched: bool, last: ?Array, window: c_int, latent: c_int) !AttendPicked {
        const at: c_int = @intCast(st.at);
        const row = try g.expandDims(try positions(g, at, st.held()), 1);
        const ids = try g.astype(picks, .int32);
        // A row with fewer tokens before it than `topk` also picked some after it.
        var reads = try call(g, mlx.mlx_greater_equal, .{ row, ids });
        var newest: ?[2]Array = null;
        if (last) |x| {
            const token = try g.sub(row, try g.expandDims(try positions(g, 0, window), 0));
            const first = try g.adopt(mlx.mlx_array_new_int(st.held() - dim(x, 0)));
            reads = try g.concat(&.{ reads, try call(g, mlx.mlx_greater_equal, .{ token, first }) }, 1);
            newest = .{ x, try g.maximum(try g.sub(token, first), try g.adopt(mlx.mlx_array_new_int(0))) };
        }
        return .{ .q = try g.transpose(q, &.{ 1, 0, 2 }), .keys = keys, .ids = if (fetched) null else ids, .last = newest, .reads = reads, .latent = latent, .scale = scale };
    }
};

/// Hands this visit's rows to its cache entry and reads back what the entry holds.
pub fn append(g: *Graph, r: *const Run, entry: u32, cycle: u32, k: Array, v: Array) !struct { Array, Array } {
    return file(g, &r.st, entry, if (cycle == 0) 0 else r.m.c.window, k, v);
}

/// The same for an entry whose rows are read through `window`; 0 where it keeps every row.
pub fn file(g: *Graph, st: *const Step, entry: u32, window: u32, k: Array, v: Array) !struct { Array, Array } {
    const have = st.ops.len(st.cache, entry);
    if (have != st.at) {
        std.log.err("glm54_tp: cache entry {d} holds {d} tokens at position {d}", .{ entry, have, st.at });
        return error.Glm54TpCachePosition;
    }
    var view: abi.KvView = .{};
    const s: abi.Stream = .{ .ctx = g.s.ctx };
    const verdict = if (window == 0)
        st.ops.append(st.cache, entry, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, s, &view)
    else
        st.ops.append_ring(st.cache, entry, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, window - 1 + st.rows, window, sliding_ring.rows(window), s, &view);
    if (!verdict.isOk()) {
        std.log.err("glm54_tp: the cache refused entry {d}: {s}", .{ entry, verdict.why.slice() });
        return error.Glm54TpCache;
    }
    defer st.ops.release(&view);
    return rowsOf(g, &view);
}

/// What the cache entry `entry` holds.
pub fn stored(g: *Graph, st: *const Step, entry: u32) !struct { Array, Array } {
    var view: abi.KvView = .{};
    const verdict = st.ops.view(st.cache, entry, .{ .ctx = g.s.ctx }, &view);
    if (!verdict.isOk()) {
        std.log.err("glm54_tp: the cache has no entry {d}: {s}", .{ entry, verdict.why.slice() });
        return error.Glm54TpCache;
    }
    defer st.ops.release(&view);
    return rowsOf(g, &view);
}

fn rowsOf(g: *Graph, view: *const abi.KvView) !struct { Array, Array } {
    if (view.bits != 0 or view.k.ctx == null or view.v.ctx == null) return error.Glm54TpQuantizedCache;
    const rows: Array = .{ .ctx = view.k.ctx };
    const others: Array = .{ .ctx = view.v.ctx };
    return .{ try g.reshape(rows, &.{ -1, dim(rows, 3) }), try g.reshape(others, &.{ -1, dim(others, 3) }) };
}

/// What the attention's input `x` `[1, rows, hidden]` is projected to first.
const Low = struct {
    /// The query's low projection `[1, rows, q_lora]`.
    q: Array,
    /// The compressed rows `[1, 1, rows, latent]` and their rope keys `[1, 1, rows, rope]`.
    latent: Array,
    rot: Array,
    /// The selection keys' projection, where the layer selects.
    index: Array,

    fn of(g: *Graph, m: *const Model, l: *const load.Layer, x: Array, at: u32) !Low {
        const c = m.c;
        const n = dim(x, 1);
        const d: c_int = @intCast(c.latent);
        const low: ?Array = if (l.low.w.ctx != null) try l.low.forward(g, x) else null;
        const lora: c_int = @intCast(c.q_lora);
        const rows_end = lora + d + @as(c_int, @intCast(c.rope));
        const kv = if (low) |y| try g.sliceAxis(y, 2, lora, rows_end) else try l.kv_a.forward(g, x);
        return .{
            .q = try g.rmsNorm(if (low) |y| try g.sliceAxis(y, 2, 0, lora) else try l.q_a.forward(g, x), l.q_norm, c.eps),
            .latent = try g.reshape(try g.rmsNorm(try g.sliceAxis(kv, 2, 0, d), l.kv_norm, c.eps), &.{ 1, 1, n, d }),
            .rot = try g.reshape(try rope(g, m, try g.sliceAxis(kv, 2, d, dim(kv, 2)), at), &.{ 1, 1, n, -1 }),
            .index = if (low) |y| try g.sliceAxis(y, 2, rows_end, dim(y, 2)) else if (l.indexer.k.w.ctx != null) try l.indexer.k.forward(g, x) else .{},
        };
    }
};

/// The rows a selecting layer keeps of its normed input `x` `[1, rows, hidden]`, whose first row is token `at`: `[1, 1,
/// rows, latent + rope]` and the selection keys `[1, 1, rows, index]`.
pub fn compressed(g: *Graph, m: *const Model, l: *const load.Layer, x: Array, at: u32) ![2]Array {
    const low = try Low.of(g, m, l, x, at);
    return .{ try g.concat(&.{ low.latent, low.rot }, 3), try Select.newKeys(g, m, &l.indexer, low.index, at) };
}

/// The attention output of visit `entry` over the normed `x` `[1, rows, hidden]`. `keep` outlives the visit: selections
/// and the loop's anchors go there.
pub fn attention(g: *Graph, keep: *Graph, r: *Run, l: *const load.Layer, entry: u32, visit: Config.Visit, x: Array) !Array {
    return r.m.collective(g, try l.o.forward(g, try headsOf(g, keep, r, l, entry, visit, x)), .sum);
}

/// The same before the output projection: this rank's heads side by side, `[1, rows, heads x value]`.
fn headsOf(g: *Graph, keep: *Graph, r: *Run, l: *const load.Layer, entry: u32, visit: Config.Visit, x: Array) !Array {
    const m = r.m;
    const c = m.c;
    const n: c_int = @intCast(r.st.rows);
    const nope: c_int = @intCast(c.nope);
    const d: c_int = @intCast(c.latent);

    const low = try Low.of(g, m, l, x, r.st.at);
    const q = try g.transpose(try g.reshape(try l.q_b.forward(g, low.q), &.{ n, m.heads(), -1 }), &.{ 1, 0, 2 });
    const q_rot = try rope(g, m, try g.sliceAxis(q, 2, nope, dim(q, 2)), r.st.at);
    const query = try g.concat(&.{ try l.k.backward(g, try g.sliceAxis(q, 2, 0, nope)), q_rot }, 2);

    var own: Keys = undefined;
    if (r.aside) |chain| {
        const held = (try stored(g, &r.st, entry))[0];
        const row = try g.reshape(try g.concat(&.{ low.latent, low.rot }, 3), &.{ 1, -1 });
        const others = if (chain.rows.ctx == null) row else try g.concat(&.{ chain.rows, row }, 0);
        chain.rows = try keep.keep(others);
        const chosen = if (chain.picks) |p| try (Keys{ .whole = held }).read(g, .{ .tokens = p }) else try g.sliceAxis(held, 0, r.first, dim(held, 0));
        own = .{ .whole = try g.concat(&.{ chosen, others }, 0) };
        r.pick = .all;
    } else if (c.picks(visit)) {
        const new = [2]Array{ try g.concat(&.{ low.latent, low.rot }, 3), try Select.newKeys(g, m, &l.indexer, low.index, r.st.at) };
        if (visit.layer >= c.layers) r.fresh = .{ try keep.keep(new[0]), try keep.keep(new[1]) };
        const held, const index = try append(g, r, entry, 0, new[0], new[1]);
        own = .{ .whole = held };
        const before = r.pick;
        if (r.st.held() - r.first > c.index_topk) {
            r.pick = try (try Select.open(g, m, &l.indexer, &r.st, x, low.q, index, r.first)).pick(g);
        } else {
            r.pick = .all;
            r.unread[r.unread_len] = try keep.keep(index);
            r.unread_len += 1;
        }
        switch (r.pick) {
            .all => {},
            .tokens => |*y| y.* = try keep.keep(y.*),
        }
        // A prompt's picks take 67 MB a selecting layer at 8,192 rows.
        if (before == .tokens and !r.pick_again) keep.drop(before.tokens);
        r.pick_again = false;
    } else {
        const a, const b = try append(g, r, entry, visit.cycle, low.latent, low.rot);
        own = .{ .parts = .{ a, b } };
    }

    // One row reads its picks and nothing else, so they are fetched here; the loop's later pass reads the same ones.
    var pick = r.pick;
    var keys = own;
    // A few rows of a long text read few of its tokens. Those are fetched first too.
    var fetched = false;
    // The sparse launch fetches nothing.
    const direct = (n > 1 or (m.limits.single and pick == .tokens)) and m.limits.sparse and c.latent == 512 and c.rope == 64 and r.aside == null and r.first == 0 and sparse.serves(query);
    var last: ?Array = null;
    if (visit.cycle == 0) {
        if (!direct and n > 1 and n <= m.limits.few and pick == .tokens and r.aside == null and r.first == 0 and r.st.held() > n * dim(pick.tokens, 1)) {
            fetched = true;
            keys = .{ .whole = try g.reshape(try own.read(g, pick), &.{ n, dim(pick.tokens, 1), -1 }) };
        } else if (n == 1 and !direct) {
            const from = try own.read(g, pick);
            keys = .{ .whole = if (pick == .all and r.first > 0 and r.aside == null) try g.sliceAxis(from, 0, r.first, dim(from, 0)) else from };
            pick = .all;
        }
        const looped = visit.layer >= c.prelude and visit.layer < c.prelude + c.loop;
        if (looped and c.cycles > 1) {
            r.anchors[visit.layer - c.prelude] = .{ .pick = pick, .keys = try keys.kept(keep), .fetched = fetched };
            r.pick_again = true;
        }
    } else {
        // One softmax over what the first pass read and this pass's own last rows; a token in both counts twice.
        const anchor = r.anchors[visit.layer - c.prelude];
        last = try own.read(g, .all);
        pick = anchor.pick;
        keys = anchor.keys;
        fetched = anchor.fetched;
    }
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(c.nope + c.rope)));
    const seen = if ((n > 1 or direct) and pick == .tokens and (direct or r.st.held() >= m.limits.fetch or n <= m.limits.few)) y: {
        const picked = try AttendPicked.open(g, &r.st, query, scale, keys, pick.tokens, fetched, last, @intCast(c.window), d);
        if (direct) break :y try picked.whole(g, query);
        const each = @as(usize, @intCast(dim(picked.reads, 1))) * @as(usize, @intCast(c.latent + c.rope));
        break :y try inParts(g, n, each, m.limits.picked, 1, picked, AttendPicked.rows);
    } else y: {
        const held = try keys.read(g, .all);
        const from = if (last) |own_rows| try g.concat(&.{ held, own_rows }, 0) else held;
        if (last) |own_rows| if (n > 1 and r.window == null) {
            r.window = try keep.keep(try windowOf(g, &r.st, c.window, dim(own_rows, 0)));
        };
        const look: Attend = .{
            .q = query,
            .keys = from,
            .values = try g.sliceAxis(from, 1, 0, d),
            .st = &r.st,
            .pick = pick,
            .window = if (visit.cycle > 0) r.window else null,
            .first = r.first,
            .scale = scale,
        };
        const each = @as(usize, @intCast(m.heads())) * @as(usize, @intCast(dim(from, 0)));
        break :y try inParts(g, n, each, m.limits.attention, 1, look, Attend.rows);
    };
    const values = try g.transpose(try l.v.forward(g, seen), &.{ 1, 0, 2 });
    return g.reshape(values, &.{ 1, n, -1 });
}

/// `[rows, held]` over the newest `held` tokens: a row reads itself and the `window - 1` before it.
fn windowOf(g: *Graph, st: *const Step, window: u32, held: c_int) !Array {
    const row = try g.expandDims(try positions(g, @intCast(st.at), st.held()), 1);
    const token = try g.expandDims(try positions(g, st.held() - held, st.held()), 0);
    const back = try g.sub(row, token);
    const near = try g.less(back, try g.adopt(mlx.mlx_array_new_int(@intCast(window))));
    return call(g, mlx.mlx_logical_and, .{ near, try call(g, mlx.mlx_greater_equal, .{ back, try g.adopt(mlx.mlx_array_new_int(0)) }) });
}

pub fn swiglu(g: *Graph, w: *const load.Mlp, x: Array) !Array {
    return w.down.forward(g, try g.mul(try g.silu(try w.gate.forward(g, x)), try w.up.forward(g, x)));
}

/// Each picked expert's output `[1, rows, picked, hidden]`, computed a row at a time.
pub fn unsorted(g: *Graph, e: *const load.Mlp, x: Array, picks: Array) !Array {
    const row = try g.reshape(x, &.{ 1, dim(x, 1), 1, 1, dim(x, 2) });
    const mid = try g.mul(try g.silu(try e.gate.gather(g, row, picks)), try e.up.gather(g, row, picks));
    return g.reshape(try e.down.gather(g, mid, picks), &.{ 1, dim(x, 1), dim(picks, 2), dim(x, 2) });
}

/// The same, computed an expert at a time.
pub fn sorted(g: *Graph, e: *const load.Mlp, x: Array, picks: Array) !Array {
    const y, const place = try inOrder(g, e, x, picks);
    return g.reshape(try g.take(y, place, 0), &.{ 1, -1, dim(picks, 2), dim(x, 2) });
}

/// The same as they are computed, `[rows x picked, 1, hidden]`, and where among them each row's picks lie.
fn inOrder(g: *Graph, e: *const load.Mlp, x: Array, picks: Array) !struct { Array, Array } {
    const k = dim(picks, 2);
    const flat = try g.astype(try g.reshape(picks, &.{-1}), .uint32);
    const order = try g.argsort(flat, 0);
    const ids = try g.take(flat, order, 0);
    const map = try g.astype(try call(g, mlx.mlx_floor_divide, .{ order, try g.scalar(@floatFromInt(k), .uint32) }), .uint32);
    const rows = try g.reshape(x, &.{ -1, 1, dim(x, 2) });
    const mid = try both(g, e, rows, map, ids) orelse try g.mul(try g.silu(try e.gate.gatherSorted(g, rows, map, ids)), try e.up.gatherSorted(g, rows, map, ids));
    return .{ try e.down.gatherSorted(g, mid, null, ids), try g.argsort(order, 0) };
}

var weighed_kernel: Kernel = .{
    .name = "glm54_weighed",
    .ins = &.{ "down", "place", "share" },
    .source = @embedFile("kernels/weighed.metal"),
    .header = "",
};

/// The picked experts of a prompt's rows, each times its `share` `[1, rows, picked, 1]` in F32, added up:
/// `[1, rows, hidden]`. MLX's own steps put them back in the rows' order, widen them and multiply before they add,
/// which reads and writes some 2 GB for 2,048 rows.
pub fn weighed(g: *Graph, e: *const load.Mlp, x: Array, picks: Array, share: Array) !Array {
    const n = dim(x, 1);
    const hidden_ = dim(x, 2);
    const y, const place = try inOrder(g, e, x, picks);
    return launch(g, &weighed_kernel, &.{ y, place, share }, &.{ 1, n, hidden_ }, kit.mlx_ops.dtype(y), .{ @divExact(hidden_, 4), n, 1 }, .{ @min(256, @divExact(hidden_, 4)), 1, 1 }, &.{ .{ "K", dim(picks, 2) }, .{ "H", hidden_ } });
}

/// `silu(gate) * up` of a prompt's rows in one launch, where the banks are in Q4_K blocks.
fn both(g: *Graph, e: *const load.Mlp, rows: Array, map: Array, ids: Array) !?Array {
    if (!paired or e.gate.h.ctx == null or kit.mlx_ops.dtype(rows) != .bfloat16) return null;
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, .bfloat16, std.heap.c_allocator);
    return q4k.sorted(g, rows, map, e.gate.blocks(), .{ e.up.blocks(), table }, ids);
}
pub var paired = true;

/// The dense layer, or the shared expert and the picked ones, this rank's part of both in one sum.
pub fn mlp(g: *Graph, m: *const Model, l: *const load.Layer, x: Array) !Array {
    return m.collective(g, try mlpPart(g, m, l, x), .sum);
}

/// This rank's part of it.
fn mlpPart(g: *Graph, m: *const Model, l: *const load.Layer, x: Array) !Array {
    if (try combined(g, m, l, x)) |y| return y;
    const dense = try swiglu(g, &l.mlp, x);
    if (l.router.w.ctx == null) return dense;
    const picks, const share = try route(g, m, l, x);
    const dt = kit.mlx_ops.dtype(dense);
    const in_order = dim(x, 1) * dim(picks, 2) >= m.limits.sorted;
    if (in_order and m.limits.weighed and dt == .bfloat16 and @rem(dim(x, 2), 4) == 0) {
        return g.add(try g.astype(try weighed(g, &l.experts, x, picks, share), dt), dense);
    }
    const each = try (if (in_order) sorted(g, &l.experts, x, picks) else unsorted(g, &l.experts, x, picks));
    const routed = try g.sum(try g.mul(try g.astype(each, .float32), share), 2, false);
    return g.add(try g.astype(routed, dt), dense);
}

/// The routed layer of a few rows (a token, or one and its drafts) in the kit's combined launches: the choice, every
/// picked gate and up, every down with the weighed sum. The shared expert is part of the last two, but for affine banks only a single row's. Null
/// where the kit's kernels do not take the pack's tensors.
pub fn combined(g: *Graph, m: *const Model, l: *const load.Layer, x: Array) !?Array {
    const n = dim(x, 1);
    const e = &l.experts;
    const blocks = e.gate.h.ctx != null;
    if (!m.limits.combined or l.router.w.ctx == null or n > m.limits.few or (e.gate.s.ctx == null and !blocks) or l.mlp.gate.s.ctx == null) return null;
    const moe = kit.blocks.moe;
    const dt = kit.mlx_ops.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;
    const k: c_int = @intCast(m.c.picked);
    const group: u32 = @intCast(e.gate.group);
    const logits_ = try routerRows(g, l, try g.astype(x, .float32), n);
    const chosen = try moe.router_kernel.moeRouterTopK(g.s, logits_, l.router_bias, k, .sigmoid_bias, true, m.c.routed_scale, dt, 0, 0, null) orelse return null;
    const picks = try g.adopt(chosen.inds);
    const share = try g.adopt(chosen.norm_scores);
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(g.s, dt, std.heap.c_allocator);
    const rows = try g.reshape(x, &.{ n, -1 });
    if (n > 1) {
        if (blocks) {
            const shared = sharedOf(&l.mlp, dt);
            // The shared expert joins the launches where they can read it, and is added after them otherwise.
            for ([_]?q4k.Shared{ shared, null }) |own| {
                const y = try q4k.once(g, rows, e.gate.blocks(), e.up.blocks(), e.down.blocks(), own, picks, share, table) orelse continue;
                const each = try g.reshape(y, &.{ 1, n, -1 });
                return if (own == null) try g.add(each, try swiglu(g, &l.mlp, x)) else each;
            }
            return null;
        }
        const act = try g.adopt(try moe.moe_affine4.gateupRows(g.s, rows, bank(&e.gate), bank(&e.up), null, picks, table, group) orelse return null);
        const routed = try g.adopt(try moe.down_reduce.gatherQmvDownReduceRows(g.s, act, e.down.w, e.down.s, e.down.b, picks, share, @intCast(e.down.bits), group, .affine, null) orelse return null);
        return try g.add(try g.reshape(routed, &.{ 1, n, -1 }), try swiglu(g, &l.mlp, x));
    }
    if (blocks) {
        const shared = sharedOf(&l.mlp, dt) orelse return null;
        const y = try q4k.decode(g, try g.reshape(x, &.{-1}), e.gate.blocks(), e.up.blocks(), e.down.blocks(), shared, try g.reshape(picks, &.{k}), try g.reshape(share, &.{k}), table) orelse return null;
        return try g.reshape(y, &.{ 1, 1, -1 });
    }
    // The kernels take a shared expert stored at other bits than the banks only behind a gate. This one's gate is
    // sigmoid(40), which is 1.
    const open_gate = try g.reshape(try g.astype(try g.scalar(40, .float32), dt), &.{1});
    const fold = moe.moe_affine4.sharedFold(bank(&l.mlp.gate), bank(&l.mlp.up), bank(&l.mlp.down), open_gate, @intCast(m.c.hidden), dim(e.gate.w, 1), dt) orelse return null;
    const y = try moe.moe_affine4.decode(g.s, try g.reshape(x, &.{-1}), bank(&e.gate), bank(&e.up), bank(&e.down), null, null, fold, null, try g.reshape(picks, &.{k}), try g.reshape(share, &.{k}), table, group) orelse return null;
    return try g.reshape(try g.adopt(y), &.{ 1, 1, -1 });
}

/// The shared expert as the Q4_K launches take it, or null: one width, one group and the hidden states' own type.
fn sharedOf(sh: *const load.Mlp, dt: mlx.mlx_dtype) ?q4k.Shared {
    for ([_]*const load.Linear{ &sh.gate, &sh.up, &sh.down }) |y| {
        if (y.s.ctx == null or y.bits != sh.gate.bits or y.group != sh.gate.group or kit.mlx_ops.dtype(y.s) != dt) return null;
    }
    return .{ .gate = bank(&sh.gate), .up = bank(&sh.up), .down = bank(&sh.down), .out = dim(sh.gate.w, 0), .bits = sh.gate.bits, .group = sh.gate.group };
}

/// The router's scores `[rows, experts]`. A row at a time: MLX's product of one row is twice as fast as its product of
/// two to six (58 against 106 us with the choice, M5 Ultra).
fn routerRows(g: *Graph, l: *const load.Layer, x: Array, n: c_int) !Array {
    if (n == 1) return g.reshape(try l.router.forward(g, x), &.{ 1, -1 });
    var rows: [8]Array = undefined;
    if (n > rows.len) return g.reshape(try l.router.forward(g, x), &.{ n, -1 });
    for (rows[0..@intCast(n)], 0..) |*y, i| {
        const at: c_int = @intCast(i);
        y.* = try g.reshape(try l.router.forward(g, try g.sliceAxis(x, 1, at, at + 1)), &.{ 1, -1 });
    }
    return g.concat(rows[0..@intCast(n)], 0);
}

fn bank(y: *const load.Linear) kit.blocks.moe.moe_affine4.Bank {
    return .{ .w = y.w, .s = y.s, .b = y.b };
}

/// The experts each row picks `[1, rows, picked]` and how much each counts `[1, rows, picked, 1]`.
pub fn route(g: *Graph, m: *const Model, l: *const load.Layer, x: Array) !struct { Array, Array } {
    const k: c_int = @intCast(m.c.picked);
    const scores = try g.sigmoid(try l.router.forward(g, try g.astype(x, .float32)));
    const picks = try best(g, try g.add(scores, try g.astype(l.router_bias, .float32)), k);
    const raw = try g.takeAlong(scores, picks, 2);
    const total = try g.addScalar(try g.sum(raw, 2, true), 1e-20);
    return .{ picks, try g.expandDims(try g.mulScalar(try g.div(raw, total), m.c.routed_scale), 3) };
}

fn layer(g: *Graph, keep: *Graph, r: *Run, entry: u32, visit: Config.Visit, x: Array) !Array {
    const l = &r.m.w.layers[visit.layer];
    const eps = r.m.c.eps;
    const normed = try g.rmsNorm(x, l.norm, eps);
    if (r.m.dist) |*d| if (d.prefill_halves != null and dim(x, 1) >= @max(r.m.limits.halves, 2)) {
        var p: Halves = .{ .g = g, .m = r.m, .l = l, .x = x, .heads = try headsOf(g, keep, r, l, entry, visit, normed) };
        const seen = try p.sums(d);
        for (&p.mid, seen, 0..) |*y, part, i| y.* = try g.add(try p.half(x, i), part);
        p.routed = true;
        const out = try p.sums(d);
        return g.concat(&.{ try g.add(p.mid[0], out[0]), try g.add(p.mid[1], out[1]) }, 1);
    };
    const h = try g.add(x, try attention(g, keep, r, l, entry, visit, normed));
    return g.add(h, try mlp(g, r.m, l, try g.rmsNorm(h, l.mlp_norm, eps)));
}

/// A visit whose sums are made half a prompt's rows at a time. The host sends each half off before it asks for the next,
/// so the second is computed while the first travels, and the first half's experts while the second half's attention does.
const Halves = struct {
    g: *Graph,
    m: *const Model,
    l: *const load.Layer,
    /// The visit's input and its heads' values, all rows.
    x: Array,
    heads: Array,
    /// Each half after the attention.
    mid: [2]Array = undefined,
    /// Whether the experts are being summed, and not the attention.
    routed: bool = false,

    /// Half `i` of `y` `[1, rows, ...]`, cut where the host cuts.
    fn half(p: *const Halves, y: Array, i: usize) !Array {
        const n = dim(p.x, 1);
        const cut = @divTrunc(n, 2);
        return p.g.sliceAxis(y, 1, if (i == 0) 0 else cut, if (i == 0) cut else n);
    }

    fn sums(p: *Halves, d: *const abi.DistOps) ![2]Array {
        var out: [2]abi.Array = @splat(.{});
        const v = d.prefill_halves.?(d, .{ .ctx = p.g.s.ctx }, @intCast(dim(p.x, 1)), p, &produce, &out);
        if (!v.isOk() or out[0].ctx == null or out[1].ctx == null) {
            for (out) |y| if (y.ctx != null) {
                _ = mlx.mlx_array_free(.{ .ctx = y.ctx });
            };
            std.log.err("glm54_tp: a prompt's sum in halves failed: {s}", .{v.why.slice()});
            return error.Glm54TpCollective;
        }
        const first = p.g.adopt(.{ .ctx = out[0].ctx }) catch |e| {
            _ = mlx.mlx_array_free(.{ .ctx = out[1].ctx });
            return e;
        };
        return .{ first, try p.g.adopt(.{ .ctx = out[1].ctx }) };
    }

    fn produce(ctx: *anyopaque, lo: u32, _: u32, out: *abi.Array) callconv(.c) abi.Verdict {
        const p: *Halves = @ptrCast(@alignCast(ctx));
        const y = p.part(@intFromBool(lo != 0)) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn part(p: *Halves, i: usize) !Array {
        if (!p.routed) return p.l.o.forward(p.g, try p.half(p.heads, i));
        return mlpPart(p.g, p.m, p.l, try p.g.rmsNorm(p.mid[i], p.l.mlp_norm, p.m.c.eps));
    }
};

/// How far a pass of the loop may move its input, from that input: `[1, rows, 1]`.
fn damp(g: *Graph, gate: *const load.Gate, x: Array) !Array {
    const y = try g.rmsNorm(x, .{}, std.math.floatEps(f32));
    // A pack may keep the bias in F32, which would widen every later row.
    return g.astype(try g.sigmoid(try g.add(try gate.w.forward(g, y), gate.bias)), kit.mlx_ops.dtype(x));
}

pub fn embedded(g: *Graph, e: *const load.Linear, ids: Array) !Array {
    const w = try g.take(e.w, ids, 0);
    if (e.s.ctx == null) return w;
    const dt: mlx.mlx_optional_dtype = .{ .value = kit.mlx_ops.dtype(e.s), .has_value = true };
    return call(g, mlx.mlx_dequantize, .{ w, try g.take(e.s, ids, 0), try g.take(e.b, ids, 0), mlx.mlx_optional_int.some(e.group), mlx.mlx_optional_int.some(e.bits), "affine", Array{}, dt });
}

/// The rows `[1, rows, hidden]` after some of the visits, before any norm.
pub const Taps = struct {
    /// After how many visits, in order.
    want: []const u32,
    got: [config.Block.max_taps]Array = @splat(.{}),
    len: usize = 0,

    pub fn deinit(t: *Taps) void {
        for (t.got[0..t.len]) |x| _ = mlx.mlx_array_free(x);
        t.len = 0;
    }

    fn see(t: *Taps, visits: usize, x: Array) !void {
        if (t.len == t.want.len or t.want[t.len] != visits) return;
        t.got[t.len] = mlx.mlx_array_new();
        t.len += 1;
        try mlx.check(mlx.mlx_array_set(&t.got[t.len - 1], x));
    }
};

/// The final-normed rows `[1, rows, hidden]` of `ids` `[1, rows]`: a new reference. `taps` gets the rows it asks for.
pub fn hidden(m: *const Model, st: Step, ids: Array, taps: ?*Taps) !Array {
    const c = m.c;
    var keep = Graph.init(std.heap.c_allocator, m.s);
    defer keep.deinit();
    var anchors: [config.max_layers]Run.Anchor = undefined;
    var r: Run = .{ .m = m, .st = st, .anchors = anchors[0..c.loop] };
    // Kept one at a time, so a prompt's intermediate rows go as soon as the next visit has read them.
    var x = try keep.keep(try embedded(&keep, &m.w.embed, ids));
    if (m.limits.exact) x = try keep.keep(try keep.astype(x, .float32));
    var start: Array = .{};
    var beta: Array = .{};
    for (0..c.visits()) |i| {
        const v = c.visit(@intCast(i));
        const looped = v.layer >= c.prelude and v.layer < c.prelude + c.loop;
        if (looped and v.layer == c.prelude) {
            start = try keep.keep(x);
            var g = keep.scope();
            defer g.deinit();
            beta = try keep.keep(try damp(&g, &m.w.gates[v.cycle], x));
        }
        var g = keep.scope();
        defer g.deinit();
        var y = try layer(&g, &keep, &r, @intCast(i), v, x);
        if (looped and v.layer + 1 == c.prelude + c.loop) {
            y = try g.add(start, try g.mul(beta, try g.sub(y, start)));
            keep.drop(start);
            keep.drop(beta);
        }
        const next = try keep.keep(y);
        keep.drop(x);
        x = next;
        if (taps) |t| try t.see(i + 1, x);
        if (st.eval_every != 0 and ((i + 1) % st.eval_every == 0 or i + 1 == c.visits())) {
            const y2 = try keep.adopt(try after(x, r.unread[0..r.unread_len]));
            r.unread_len = 0;
            // Kept, it would hold on to every visit's rows until the pass ends: 2.5 GB at 2,048 rows.
            defer keep.drop(y2);
            try mlx.check(mlx.mlx_array_eval(y2));
        }
    }
    return after(try keep.rmsNorm(x, m.w.norm, c.eps), r.unread[0..r.unread_len]);
}

/// A new reference on `x` that is computed only once `others` are.
pub fn after(x: Array, others: []const Array) !Array {
    var one = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(one);
    if (others.len == 0) {
        try mlx.check(mlx.mlx_array_set(&one, x));
        return one;
    }
    const in = mlx.mlx_vector_array_new_data(&[_]Array{x}, 1);
    defer _ = mlx.mlx_vector_array_free(in);
    const on = mlx.mlx_vector_array_new_data(others.ptr, others.len);
    defer _ = mlx.mlx_vector_array_free(on);
    var out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out);
    try mlx.check(mlx.mlx_depends(&out, in, on));
    try mlx.check(mlx.mlx_vector_array_get(&one, out, 0));
    return one;
}

/// The logits `[rows, vocab]` of the final-normed `h` `[1, rows, hidden]`: a new reference.
pub fn logits(m: *const Model, h: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const mine = try m.w.head.forward(&g, try g.reshape(h, &.{ -1, dim(h, 2) }));
    if (m.dist == null) return g.escape(mine);
    const columns = try g.contiguous(try g.transpose(mine, &.{ 1, 0 }));
    return g.escape(try g.contiguous(try g.transpose(try m.collective(&g, columns, .gather), &.{ 1, 0 })));
}
