//! GLM-5.3-Flash's layer loop for one tensor rank: the [1, S, hc, D] hyper-connection stream through KDA and sparse
//! attention sublayers and the feed-forward ones. Each sublayer runs this rank's half and joins the halves (`rank.zig`)
//! before it expands the stream; the slot's KV and recurrent state go through `CacheOps`.
//! copied_from: mlx-serve src/plugins/glm5_next/table_forward.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const glm5 = @import("glm5_next.zig");
const kda = @import("kda.zig");
const kda_tail = @import("kda_tail.zig");
const block = @import("rows.zig");
const ranks = @import("../rank.zig");
const Config = @import("../../config.zig").Config;
const slots_mod = kit.bases.kda_hybrid.slots;
const trunk = kit.bases.kda_hybrid.trunk;

const Array = mlx.mlx_array;
const Slots = slots_mod.Slots;
const Rank = ranks.Rank;
const Layer = trunk.Layer;

/// Per-head projection over the dense `w` `[H, out, in]`: `x @ w^T` when `transpose`, else `x @ w`.
fn headMm(s: mlx.mlx_stream, x: Array, w: Array, transpose: bool) !Array {
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    if (transpose) try mlx.check(mlx.mlx_swapaxes(&wt, w, -1, -2, s)) else try mlx.check(mlx.mlx_array_set(&wt, w));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
    return out;
}

pub const Step = struct {
    /// One slot, or up to `ranks.max_slots` of them.
    slots: Slots,
    /// The rows of each, one slot after the other: a prompt's of one slot alone, else at most `ranks.few_rows` a slot.
    counts: []const c_int,
    /// How often a wide call bounds its memory: every this many layers, 0 at its end.
    eval_every: u32 = 0,
    /// Rows a caller may take back: every KDA layer also files the state after each (`rewind`).
    verify: bool = false,
    /// Takes the states a prompt passes on its way.
    files: ?*Filed = null,
};

/// One slot's recurrent states after its first `at` rows, taken from inside a call that reads past them.
pub const Filed = struct {
    at: u32,
    /// By layer; the arrays are `g`'s.
    states: []abi.LayerState,
    g: Graph,

    pub fn init(at: u32, layers: usize, s: mlx.mlx_stream) !Filed {
        const states = try std.heap.c_allocator.alloc(abi.LayerState, layers);
        for (states, 0..) |*x, i| x.* = .{ .layer = @intCast(i) };
        return .{ .at = at, .states = states, .g = .init(std.heap.c_allocator, s) };
    }

    pub fn deinit(f: *Filed) void {
        f.g.deinit();
        std.heap.c_allocator.free(f.states);
    }

    /// How many of the `rows` behind position `from` come before `at`, where it is behind one of them.
    pub fn before(f: *const Filed, from: u32, rows: c_int) ?c_int {
        return if (f.at > from and f.at - from <= rows) @intCast(f.at - from) else null;
    }

    pub fn keep(f: *Filed, layer: u32, which: enum { conv, ssm }, x: Array) !void {
        const held: abi.Array = .{ .ctx = (try f.g.keep(x)).ctx };
        switch (which) {
            .conv => f.states[layer].conv = held,
            .ssm => f.states[layer].ssm = held,
        }
    }
};

/// A run of a call's rows. A prompt's two spans go through each sublayer one after the other, so one's kernels run
/// while the other's sum is on the wire.
const Span = struct {
    /// `[1, S, hc, H]`.
    stream: Array,
    /// The position of its first row.
    at: u32,
    /// The next sublayer's mixes, where the expand made them too.
    mixes: Array = .{},

    fn deinit(p: *Span) void {
        for ([_]Array{ p.stream, p.mixes }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
    }
};

/// The narrowest prompt cut in two spans. Each span reads nearly every expert's weights, so a short prompt goes whole:
/// the second read takes longer than the sums it hides.
pub const split_rows = 2048;

/// The final-normed hidden rows of `token_ids` `[1, S]`, S at most one prompt launch's rows; for the last row's logits
/// those the head reads (`ranks.tail_rows`), and the head is the caller's. Null when `want` names none: the rows and the
/// state they leave are evaluated then.
pub fn hidden(r: *const Rank, st: *const Step, token_ids: Array, want: abi.Logits) !?Array {
    const m = r.trunk;
    const n = m.layers.len;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const emb = try g.adopt(try m.embedding(token_ids));
    const rows = mlx.getShape(emb)[1];
    const wide = rows > ranks.few_rows;
    const prompt = wide and st.slots.len() == 1;
    m.serial_rows = !wide;
    const all = try g.broadcast(try g.expandDims(emb, 2), &.{ 1, rows, glm5.HC, mlx.getShape(emb)[2] });
    const first = if (prompt and rows >= split_rows) @divTrunc(rows, 2) else rows;
    const at = st.slots.positions[0];
    var pair: [2]Span = .{ .{ .stream = g.escape(try g.sliceAxis(all, 1, 0, first)), .at = at }, .{ .stream = .{}, .at = at + @as(u32, @intCast(first)) } };
    defer for (&pair) |*p| p.deinit();
    if (first < rows) pair[1].stream = g.escape(try g.sliceAxis(all, 1, first, rows));
    const spans = pair[0..if (first < rows) 2 else 1];

    var deferred: ?glm5.Deferred = null;
    defer if (deferred) |*df| df.deinit();
    var bounds: Bounds = .{};
    defer bounds.deinit();
    var from: usize = 0;
    for (m.layers, 0..) |*lw, li| {
        for ([_]bool{ true, false }) |attn| {
            for (spans) |*p| try sublayer(r, st, p, &deferred, lw, attn, @intCast(li));
        }
        const last = li + 1 == n;
        if (prompt and (last or (st.eval_every > 0 and (li + 1) % st.eval_every == 0))) {
            try bounds.push(try reached(m, st.slots, from, li + 1, spans), if (last) spans else null);
            from = li + 1;
        }
        if (!prompt) try early(m, st.slots, &pair[0], deferred, @intCast(li));
    }
    try bounds.finish();
    const end = &spans[spans.len - 1];
    if (deferred) |*df| {
        _ = mlx.mlx_array_free(end.stream);
        end.stream = .{};
        end.stream = try df.materialize(m.s);
    }
    if (want == .none) {
        if (!prompt) try st.slots.evalWith(end.stream, @intCast(n));
        return null;
    }
    const s = mlx.getShape(end.stream)[1];
    const read = if (want == .last_row)
        try g.sliceAxis(end.stream, 1, @max(0, s - ranks.tail_rows), s)
    else if (spans.len == 2) try g.concat(&.{ spans[0].stream, spans[1].stream }, 1) else end.stream;
    return try m.rmsNorm(try g.mean(read, 2, false), m.final_norm);
}

/// Hands layer `li` of a decoding call to the GPU while the next is being built: its stream and the state it leaves.
fn early(m: *const trunk.Model, sl: Slots, p: *const Span, deferred: ?glm5.Deferred, li: u32) !void {
    var roots: [4 + 2 * ranks.max_slots]Array = undefined;
    var n: usize = 1;
    roots[0] = p.stream;
    if (deferred) |d| {
        // The stream is stale while its expand is deferred.
        roots[0..4].* = .{ d.y, d.post, d.comb, d.h };
        n = 4;
    }
    for (0..sl.len()) |i| for (left(m, li)) |which| {
        roots[n] = sl.state(i, li, which);
        n += 1;
    };
    try kit.mlx_ops.asyncMany(roots[0..n]);
}

/// The recurrent states a call leaves in layer `li`. A sparse attention layer's is `Kept.tail`, and its other entry is the
/// draft layer's.
fn left(m: *const trunk.Model, li: usize) []const abi.StateSlot {
    return if (m.layers[li].mixer == .kda) &.{ .conv, .ssm } else &.{.conv};
}

/// Takes the states back to the first `keep[i]` of the `counts[i]` rows the last `Step.verify` call read of slot i.
pub fn rewind(m: *const trunk.Model, sl: Slots, counts: []const c_int, keep: []const c_int) !void {
    var all: c_int = 0;
    for (counts) |rows| all += rows;
    // A slice of a kit launch's states holds those after every row until the next call: too many of a wide one.
    const copy = all > ranks.few_rows;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    var copies: std.ArrayList(Array) = .empty;
    defer copies.deinit(std.heap.c_allocator);
    for (m.layers, 0..) |*lw, layer| for (counts, keep, 0..) |rows, end, i| {
        if (rows == 1) continue;
        const li: u32 = @intCast(layer);
        if (end < rows) {
            const window = try g.sliceAxis(sl.state(i, li, .conv_input), 1, end, end + mlx.getShape(sl.state(i, li, .conv))[1]);
            try sl.setState(i, li, .conv, window);
        }
        const filed = if (lw.mixer == .kda) sl.state(i, li, .state_seq) else Array{};
        if (filed.ctx != null and mlx.getShape(filed).len == 1) {
            const heads: c_int = @intCast(m.c.linear_num_value_heads);
            const la = &lw.mixer.kda;
            const state = if (end == rows) try kda_tail.lastState(&g, heads, filed) else try kda_tail.back(&g, &.{
                .conv_w = la.conv_w,
                .a2 = try g.transpose(la.a2.w, &.{ 1, 0 }),
                .A_log = la.a_log_h,
                .dt_bias = la.dt_f32,
            }, heads, sl.state(i, li, .ssm), sl.state(i, li, .conv_input), filed, end, m.c.kda_gate_lower_bound);
            try copies.append(std.heap.c_allocator, state);
            try sl.setState(i, li, .ssm, state);
        } else if (lw.mixer == .kda and (copy or end < rows)) {
            const now = mlx.getShape(sl.state(i, li, .ssm));
            var state = try g.reshape(try g.sliceAxis(sl.state(i, li, .state_seq), 0, end - 1, end), now);
            if (copy) {
                state = try g.adopt(try kit.mlx_array.materializedOwnedCopy(g.s, state));
                try copies.append(std.heap.c_allocator, state);
            }
            try sl.setState(i, li, .ssm, state);
        }
        for ([_]abi.StateSlot{ .conv_input, .state_seq }) |which| try sl.setState(i, li, which, .{});
    };
    if (copy) try kit.mlx_ops.asyncMany(copies.items);
}

/// What the layers from `from` to `end` left: the spans' streams and those layers' recurrent states.
fn reached(m: *const trunk.Model, sl: Slots, from: usize, end: usize, spans: []const Span) !mlx.mlx_vector_array {
    const v = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(v);
    for (spans) |p| try mlx.check(mlx.mlx_vector_array_append_value(v, p.stream));
    for (from..end) |li| for (left(m, li)) |which| {
        const state = sl.state(0, @intCast(li), which);
        if (state.ctx != null) try mlx.check(mlx.mlx_vector_array_append_value(v, state));
    };
    return v;
}

/// Bounds a prompt's memory without draining its pipeline: a batch is waited for only when the next one is built.
const Bounds = struct {
    pending: ?mlx.mlx_vector_array = null,

    /// Takes `next`. The call's end submits it, the first span alone before the rest: one batch would let MLX encode
    /// the second span first, behind a sum that is still to come.
    fn push(b: *Bounds, next: mlx.mlx_vector_array, ends: ?[]const Span) !void {
        const before = b.pending;
        b.pending = next;
        defer if (before) |v| {
            _ = mlx.mlx_vector_array_free(v);
        };
        if (ends) |spans| {
            if (spans.len == 2) try kit.mlx_ops.asyncMany(&.{spans[0].stream});
            try mlx.check(mlx.mlx_async_eval(next));
        }
        if (before) |v| try mlx.check(mlx.mlx_eval(v));
    }

    fn finish(b: *Bounds) !void {
        if (b.pending) |v| try mlx.check(mlx.mlx_eval(v));
        if (mlx.errorPending()) try mlx.checkError();
    }

    fn deinit(b: *Bounds) void {
        if (b.pending) |v| _ = mlx.mlx_vector_array_free(v);
    }
};

/// The narrowest span whose expand also makes the next sublayer's mixes: a launch per 8 rows reads the whole of `fn`.
const fused_rows = 4096;

/// One sublayer (attention when `attn`, else the feed-forward) of a span inside its hyper-connection. For a narrow call
/// the expand stays in `deferred` (then the stream is stale until the forward materializes it).
fn sublayer(r: *const Rank, st: *const Step, p: *Span, deferred: *?glm5.Deferred, lw: *const Layer, attn: bool, li: u32) !void {
    const m = r.trunk;
    const cfg = m.c;
    const w = if (attn) lw.attn_hc.? else lw.ffn_hc.?;
    const norm_w = if (attn) lw.input_norm else lw.post_norm;
    const iters = cfg.dsv4_hc_sinkhorn_iters;
    const eps = cfg.rms_norm_eps;
    if (glm5.hcRowsServes(m.s, mlx.getShape(p.stream), mlx.mlx_array_dtype(p.stream), w.fn_rows, norm_w)) {
        var pre = try glm5.hcPre(m.s, if (deferred.* == null) p.stream else null, if (deferred.*) |*df| df else null, w.fn_rows, w.scale, w.base, norm_w, iters, cfg.dsv4_hc_eps, eps, eps);
        defer pre.deinit();
        const out = try branch(r, st, p.at, pre.normed, lw, attn, li);
        defer _ = mlx.mlx_array_free(out);
        if (deferred.*) |*df| {
            _ = mlx.mlx_array_set(&p.stream, pre.h);
            df.deinit();
        }
        deferred.* = pre.defer_(out, p.stream);
        return;
    }
    if (deferred.*) |*df| {
        const now = try df.materialize(m.s);
        _ = mlx.mlx_array_free(p.stream);
        p.stream = now;
        df.deinit();
        deferred.* = null;
    }
    var c = if (p.mixes.ctx != null)
        try glm5.collapseMixed(m.s, p.stream, p.mixes, w.scale, w.base, iters, cfg.dsv4_hc_eps)
    else
        try glm5.collapse(m.s, p.stream, w.fn_rows, w.scale, w.base, iters, cfg.dsv4_hc_eps, eps);
    defer c.deinit();
    const normed = try m.rmsNorm(c.x, norm_w);
    defer _ = mlx.mlx_array_free(normed);
    const out = try branch(r, st, p.at, normed, lw, attn, li);
    defer _ = mlx.mlx_array_free(out);
    const next = if (attn) lw.ffn_hc else if (li + 1 < m.layers.len) m.layers[li + 1].attn_hc else null;
    var now: Span = .{ .stream = .{}, .at = p.at };
    if (next != null and mlx.getShape(out)[1] >= fused_rows and mlx.streamIsGpu(m.s)) {
        const both = try glm5.expandMixes(m.s, out, p.stream, &c, next.?.fn_rows, eps);
        now.stream = both.stream;
        now.mixes = both.mixes;
    } else now.stream = try glm5.expand(m.s, out, p.stream, &c);
    p.deinit();
    p.* = now;
}

/// The sublayer's output, joined from the ranks' halves.
fn branch(r: *const Rank, st: *const Step, at: u32, normed: Array, lw: *const Layer, attn: bool, li: u32) !Array {
    if (!attn) return ranks.feedForward(r, lw, li, normed);
    const rows = mlx.getShape(normed)[1];
    var sl = st.slots;
    var counts = st.counts;
    if (sl.len() == 1) {
        // A span is a part of the slot's rows.
        sl.positions = &.{at};
        counts = &.{rows};
    }
    const part = switch (lw.mixer) {
        .kda => |*la| blk: {
            const f = st.files orelse break :blk try recurrent(r, st, sl, counts, normed, la, li);
            const n = f.before(at, rows) orelse break :blk try recurrent(r, st, sl, counts, normed, la, li);
            // Only the recurrence stops there: the layer's experts read the span's rows at once.
            var g = Graph.init(std.heap.c_allocator, r.s());
            defer g.deinit();
            const first = try g.adopt(try recurrent(r, st, sl, &.{n}, try g.sliceAxis(normed, 1, 0, n), la, li));
            try f.keep(li, .conv, sl.state(0, li, .conv));
            try f.keep(li, .ssm, sl.state(0, li, .ssm));
            if (n == rows) break :blk g.escape(first);
            sl.positions = &.{f.at};
            const rest = try g.adopt(try recurrent(r, st, sl, &.{rows - n}, try g.sliceAxis(normed, 1, n, rows), la, li));
            break :blk g.escape(try g.concat(&.{ first, rest }, 1));
        },
        .dsa => |*d| blk: {
            var kept: [ranks.max_slots]Kept = undefined;
            for (kept[0..sl.len()], 0..) |*k, i| k.* = .{ .slots = sl, .index = i, .layer = li, .verify = st.verify, .files = st.files };
            break :blk try dsaAttn(r, kept[0..sl.len()], counts, normed, d);
        },
        .mla => return error.GlmLayerIsMla,
    };
    defer _ = mlx.mlx_array_free(part);
    return ranks.join(r, part);
}

/// This rank's part of a KDA layer over the rows `x` `[1, S, H]`, the next `counts[i]` of each slot in turn.
fn recurrent(r: *const Rank, st: *const Step, sl: Slots, counts: []const c_int, x: Array, la: *const trunk.Kda, li: u32) !Array {
    const rows = mlx.getShape(x)[1];
    if (rows > ranks.few_rows and sl.len() == 1) if (r.kda_plan) |plan| if (try kda.span(r.trunk, sl, li, la, x, plan)) |y| return y;
    const steps = rows == sl.len() or st.verify;
    if (steps and r.kda_tail) if (try kda_tail.step(r, sl, counts, li, la, x)) |y| return y;
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var parts: [ranks.max_slots]Array = undefined;
    var from: c_int = 0;
    for (parts[0..sl.len()], counts, 0..) |*y, n, i| {
        y.* = try g.adopt(try slots_mod.kda(r.trunk, sl, i, try g.sliceAxis(x, 1, from, from + n), la, li, 1, n, !steps, st.verify and n > 1));
        from += n;
    }
    return g.escape(try g.concat(parts[0..sl.len()], 1));
}

/// One sparse attention layer's rows in a slot's KV cache.
const Kept = struct {
    slots: Slots,
    index: usize,
    layer: u32,
    /// The rows may be taken back (`rewind`).
    verify: bool,
    files: ?*Filed,

    pub const View = slots_mod.View;

    fn len(k: *const Kept) u32 {
        return k.slots.positions[k.index];
    }

    /// The last index rows, filed by `follow` as a recurrent state: to read them back from the KV rows would make MLX
    /// copy those whole at the append.
    fn tail(k: *const Kept) !Array {
        const x = k.slots.state(k.index, k.layer, .conv);
        return if (x.ctx == null) error.NoIndexRows else x;
    }

    /// `window`: the tail and the `rows` index rows behind it.
    fn follow(k: *const Kept, g: *Graph, window: Array, rows: c_int) !void {
        if (k.verify and rows > 1) try k.slots.setState(k.index, k.layer, .conv_input, window);
        try k.slots.setState(k.index, k.layer, .conv, try g.sliceAxis(window, 1, rows, mlx.getShape(window)[1]));
    }

    fn append(k: *const Kept, latent: Array, index: Array, s: mlx.mlx_stream) !View {
        return k.slots.append(k.index, k.layer, latent, index, s);
    }
};

fn indexer(c: *const Config) glm5.Indexer {
    return .{ .topk = @intCast(c.dsa_index_topk), .kpool = @intCast(c.dsa_index_kpool), .heads = @intCast(c.dsa_index_heads), .head_dim = @intCast(c.dsa_index_head_dim) };
}

/// Appends what later queries read of the next rows `x` `[1, S, H]` to `cache`: per token the latent
/// (`k`, from its projection `kv_a`) and the indexer's key and pool gate (`v`). The view holds every row.
pub fn dsaRows(rank: *const Rank, cache: anytype, x: Array, kv_a: Array, d: *const trunk.Dsa) !@TypeOf(cache.*).View {
    const m = rank.trunk;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const ix = indexer(m.c);
    const rows = mlx.getShape(x)[1];
    const at: c_int = @intCast(cache.len());
    const latent = try g.reshape(try g.adopt(try m.rmsNorm(kv_a, d.kv_a_norm)), &.{ 1, 1, rows, -1 });
    // Indexer key (LayerNorm) and pool gate (f32 projection, stored in the key's dtype).
    const key = try g.layerNorm(try g.adopt(try m.mm(&d.idx_wk, x)), d.idx_k_norm_w, d.idx_k_norm_b, 1e-6);
    const gate = try g.adopt(try m.mm(&.{ .w = d.idx_gate_t }, try g.astype(x, .float32)));
    const fresh = try g.concat(&.{ key, try g.astype(gate, mlx.mlx_array_dtype(key)) }, -1);
    // A row that completes a pool stores the pool's key (`glm5.withPooledKeys`), from the rows its pool began with.
    const before = ix.kpool - 1;
    const tail = if (at > 0) try cache.tail() else try g.zeros(&.{ 1, before, mlx.getShape(fresh)[2] }, mlx.mlx_array_dtype(fresh));
    const prev = try g.sliceAxis(tail, 1, before - std.math.clamp(at, 1, before), before);
    const pooled = try g.adopt(try glm5.withPooledKeys(g.s, prev, fresh, d.idx_ape, at, ix));
    if (@TypeOf(cache.*) == Kept) if (cache.files) |f| if (f.before(cache.len(), rows)) |n| {
        const window = try g.concat(&.{ tail, try g.sliceAxis(pooled, 1, @max(0, n - before), n) }, 1);
        const end = mlx.getShape(window)[1];
        try f.keep(cache.layer, .conv, try g.sliceAxis(window, 1, end - before, end));
    };
    const recent = @min(rows, ranks.few_rows);
    try cache.follow(&g, try g.concat(&.{ tail, try g.sliceAxis(pooled, 1, rows - recent, rows) }, 1), recent);
    return cache.append(latent, try g.reshape(pooled, &.{ 1, 1, rows, -1 }), g.s);
}

/// This rank's part of a DeepSeek sparse attention over the rows `x` `[1, S, H]`, the next `counts[i]` of each of
/// `caches` in turn: its heads' output projection. Queries attend in the latent (absorbed MLA) over the tokens the indexer picks; where
/// every query picks every earlier token the attention is plain causal.
pub fn dsaAttn(rank: *const Rank, caches: anytype, counts: []const c_int, x: Array, d: *const trunk.Dsa) !Array {
    const m = rank.trunk;
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const kv_a = try g.adopt(try ranks.project(rank, &d.kv_a, x));
    const low = try g.adopt(try m.rmsNorm(try g.adopt(try ranks.project(rank, &d.q_a, x)), d.q_a_norm));
    const q = try g.adopt(try ranks.project(rank, &d.q_b, low));
    var views: [ranks.max_slots]std.meta.Elem(@TypeOf(caches)).View = undefined;
    var held: usize = 0;
    defer for (views[0..held]) |*v| v.deinit();
    var ks: [ranks.max_slots]Array = undefined;
    var vs: [ranks.max_slots]Array = undefined;
    var ats: [ranks.max_slots]c_int = undefined;
    var from: c_int = 0;
    for (caches, counts, 0..) |*cache, n, i| {
        ats[i] = @intCast(cache.len());
        views[i] = try dsaRows(rank, cache, try g.sliceAxis(x, 1, from, from + n), try g.sliceAxis(kv_a, 1, from, from + n), d);
        from += n;
        held += 1;
        ks[i] = views[i].k;
        vs[i] = views[i].v;
    }
    const reads: Rows = .{ .rank = rank, .d = d, .k = ks[0..held], .v = vs[0..held], .at = ats[0..held], .counts = counts, .x = x, .low = low, .q = q };
    const heads = if (from > ranks.few_rows and held == 1) try reads.prompt(&g) else try reads.few(&g);
    return ranks.attentionOut(rank, &d.o, try g.adopt(try glm5.withDependency(heads, vs[0..held])));
}

/// The queries of a call and what they read: each slot's cached rows up to its last query.
const Rows = struct {
    rank: *const Rank,
    d: *const trunk.Dsa,
    /// Per slot `[1, 1, T, r]` latents, `[1, 1, T, 2 * dh]` index rows and its first query's position.
    k: []const Array,
    v: []const Array,
    at: []const c_int,
    /// The queries of each.
    counts: []const c_int,
    /// The layer's input, the normed low-rank query and the heads' queries, `[1, S, ..]`, slot after slot.
    x: Array,
    low: Array,
    q: Array,

    /// How many of a slot's queries read every earlier token, all pools fitting the budget; they come first.
    fn causal(c: *const Rows, slot: usize) c_int {
        const ix = indexer(c.rank.trunk.c);
        const end = (@divTrunc(ix.topk, ix.kpool) + 1) * ix.kpool - 1;
        return std.math.clamp(end - c.at[slot], 0, c.counts[slot]);
    }

    fn scale(c: *const Rows) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(c.rank.trunk.c.dsa_head_dim)));
    }

    const Indexed = struct { q: Array, w: Array };

    /// The indexer's queries and head weights for the rows from `from` on.
    fn indexed(c: *const Rows, g: *Graph, from: c_int) !Indexed {
        const m = c.rank.trunk;
        const ix = indexer(m.c);
        const end = mlx.getShape(c.x)[1];
        const low = try g.sliceAxis(c.low, 1, from, end);
        const wide: ranks.Project = .{ .r = c.rank, .l = &c.d.idx_wq_b };
        const q = try g.adopt(if (c.counts.len > 1) try ranks.thin(g.s, low, wide) else try wide.run(low));
        const w = try g.astype(try g.adopt(try m.mm(&c.d.idx_wproj, try g.sliceAxis(c.x, 1, from, end))), .float32);
        return .{ .q = try g.reshape(q, &.{ 1, end - from, ix.heads, ix.head_dim }), .w = try g.mulScalar(w, 1.0 / @sqrt(@as(f32, @floatFromInt(ix.heads)))) };
    }

    /// A slot's index rows `[1, T, 2 * dh]`.
    fn index(c: *const Rows, g: *Graph, slot: usize) !Array {
        return g.reshape(c.v[slot], &.{ 1, mlx.getShape(c.v[slot])[2], -1 });
    }

    /// One slot's prompt rows, `[1, S, h * d]`: the causal ones on lifted keys, the others in the latent.
    fn prompt(c: *const Rows, g: *Graph) !Array {
        const cfg = c.rank.trunk.c;
        const heads: c_int = @intCast(cfg.num_attention_heads);
        const rows = c.counts[0];
        const q = try g.transpose(try g.reshape(c.q, &.{ 1, rows, heads, -1 }), &.{ 0, 2, 1, 3 });
        const dense = c.causal(0);
        var parts: [2]Array = undefined;
        var n: usize = 0;
        if (dense > 0) {
            const kept = try g.sliceAxis(c.k[0], 2, 0, c.at[0] + dense);
            const keys = try g.adopt(try headMm(g.s, kept, c.d.embed_q.w, false));
            const values = try g.adopt(try headMm(g.s, kept, c.d.unembed.w, true));
            parts[n] = try g.sdpa(try g.sliceAxis(q, 2, 0, dense), keys, values, c.scale(), .causal);
            n += 1;
        }
        if (dense < rows) {
            const lifted = try g.adopt(try headMm(g.s, try g.sliceAxis(q, 2, dense, rows), c.d.embed_q.w, true));
            const by = try c.indexed(g, dense);
            const picked = try g.adopt(try glm5.selectTokens(g.s, by.q, by.w, try c.index(g, 0), indexer(cfg)));
            const nax = if (rows - dense > 8) try glm5.sparseLatentNax(g.s, lifted, c.k[0], picked, c.scale()) else null;
            const attended = try g.adopt(nax orelse try glm5.sparseLatentAttention(g.s, lifted, c.k[0], picked, c.scale(), 64));
            parts[n] = try g.adopt(try headMm(g.s, attended, c.d.unembed.w, true));
            n += 1;
        }
        const o = if (n == 1) parts[0] else try g.concat(parts[0..n], 2);
        return g.reshape(try g.transpose(o, &.{ 0, 2, 1, 3 }), &.{ 1, rows, -1 });
    }

    /// `prompt` for the slots' tokens or a verified block, each row as the token it is alone: in the latent, over the
    /// rows up to its own.
    fn few(c: *const Rows, g: *Graph) !Array {
        const rows = mlx.getShape(c.x)[1];
        const heads: c_int = @intCast(c.rank.trunk.c.num_attention_heads);
        const q = try block.heads(g, try g.reshape(c.q, &.{ rows, heads, -1 }), c.d.embed_q.w);
        var by: ?Indexed = null;
        var parts: [2 * ranks.max_slots]Array = undefined;
        var n: usize = 0;
        var from: c_int = 0;
        for (c.k, c.at, c.counts, 0..) |k, at, count, slot| {
            const cut = from + c.causal(slot);
            const end = from + count;
            if (from < cut) {
                const seen = at + cut - from;
                parts[n] = try block.attend(g, try g.sliceAxis(q, 0, from, cut), try g.reshape(try g.sliceAxis(k, 2, 0, seen), &.{ 1, seen, -1 }), c.scale());
                n += 1;
            }
            if (cut < end) {
                if (by == null) by = try c.indexed(g, 0);
                const picked = try glm5.selectEach(g, try g.sliceAxis(by.?.q, 1, cut, end), try g.sliceAxis(by.?.w, 1, cut, end), try c.index(g, slot), indexer(c.rank.trunk.c));
                parts[n] = try block.attendPicked(g, try g.sliceAxis(q, 0, cut, end), k, picked, c.scale());
                n += 1;
            }
            from = end;
        }
        const attended = if (n == 1) parts[0] else try g.concat(parts[0..n], 0);
        return g.reshape(try block.heads(g, attended, c.d.unembed.w), &.{ 1, rows, -1 });
    }
};

test "glm53_tp: a prompt's state is filed inside the one run of rows that reaches its place" {
    const t = std.testing;
    var f: Filed = .{ .at = 100, .states = &.{}, .g = undefined };
    // Runs that end before the place, at it and past it, and one that begins there.
    try t.expectEqual(null, f.before(0, 99));
    try t.expectEqual(100, f.before(0, 100).?);
    try t.expectEqual(1, f.before(99, 50).?);
    try t.expectEqual(null, f.before(100, 50));
    f.at = 40_969;
    try t.expectEqual(169, f.before(40_800, 200).?);
}
