//! GLM-5.3-Flash's draft layer on one tensor rank. Row p reads the trunk's output at p beside token p + 1 and guesses
//! token p + 2, through one plain block of sparse attention and routed experts; a deeper guess reads the layer's own
//! output in the trunk's place.
//! copied_from: mlx-serve src/plugins/glm5_next/head.zig and src/plugins/glm5_next/mtp_live.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const verify_qmm = kit.blocks.linear.verify_qmm;
const Config = @import("../../config.zig").Config;
const ranks = @import("../rank.zig");
const forward = @import("forward.zig");

const Array = mlx.mlx_array;
const Rank = ranks.Rank;

pub const Draft = struct {
    enorm: Array,
    hnorm: Array,
    norm: Array,
    eh_proj: trunk.Linear,
    /// Without hyper-connections.
    layer: trunk.Layer,
    /// This rank's vocabulary rows, their scales and their biases at `bits`: a guess need not be the trunk's word.
    head: [3]Array,

    pub const bits = 4;
    pub const group = 64;
};

/// What a slot keeps for the layer: the attention rows of the first `rows` pairs, the last index rows among them and the
/// trunk's last output. They live in the recurrent entries of the trunk's first four sparse attention layers, one in
/// each, which those leave empty, so the host keeps and restores them with the trunk's own states. A slot at position p
/// has read p - 1 pairs, which is what says how many rows are true: rows past them are guesses.
pub const History = struct {
    slots: Slots,
    every: u32,
    rows: u32,
    /// Holds `window`.
    g: *Graph,
    /// The index rows before the last call and the last `fresh` it read, `[1, 3 + fresh, W]`; null: none was read since
    /// the slot's own.
    window: ?Array = null,
    fresh: c_int = 0,

    const Kept = enum { k, v, tail, output };

    pub fn at(g: *Graph, c: *const Config, sl: Slots, position: u32) History {
        return .{ .slots = sl, .every = c.full_attention_interval, .rows = position -| 1, .g = g };
    }

    fn state(h: *const History, which: Kept) Array {
        return h.slots.state(0, h.every * (@as(u32, @backingInt(which)) + 1) - 1, .ssm);
    }

    fn setState(h: *const History, which: Kept, x: Array) !void {
        try h.slots.setState(0, h.every * (@as(u32, @backingInt(which)) + 1) - 1, .ssm, x);
    }

    pub fn len(h: *const History) u32 {
        return h.rows;
    }

    pub fn tail(h: *const History) !Array {
        if (h.window != null) return h.before(0);
        const x = h.state(.tail);
        return if (x.ctx == null) error.NoDraftHistory else x;
    }

    /// The tail where the last `dropped` pairs of the last call do not stay.
    pub fn before(h: *const History, dropped: c_int) !Array {
        const w = h.window.?;
        return h.g.sliceAxis(w, 1, h.fresh - dropped, mlx.getShape(w)[1] - dropped);
    }

    pub fn follow(h: *History, _: *Graph, window: Array, rows: c_int) !void {
        h.window = try h.g.keep(window);
        h.fresh = rows;
    }

    /// The trunk's output at the last position, `[1, 1, H]`, borrowed.
    pub fn last(h: *const History) !Array {
        const x = h.state(.output);
        return if (x.ctx == null) error.NoDraftHistory else x;
    }

    /// Files where the slot stands: the last `dropped` pairs of the last call do not stay, and the last row of `output`
    /// `[1, S, H]` is the trunk's. Copies: a slice would keep every row of the call alive.
    pub fn settle(h: *const History, dropped: c_int, output: Array) !void {
        const n = mlx.getShape(output)[1];
        try h.file(.output, try h.g.sliceAxis(output, 1, n - 1, n));
        if (h.window != null) try h.file(.tail, try h.before(dropped));
    }

    fn file(h: *const History, which: Kept, x: Array) !void {
        try h.setState(which, try h.g.adopt(try kit.mlx_array.materializedOwnedCopy(h.g.s, x)));
    }

    pub const View = struct {
        k: Array,
        v: Array,

        pub fn deinit(v: *View) void {
            _ = mlx.mlx_array_free(v.k);
            _ = mlx.mlx_array_free(v.v);
        }
    };

    pub fn view(h: *const History, s: mlx.mlx_stream) !View {
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        var both: [2]Array = undefined;
        for (&both, [_]Kept{ .k, .v }) |*out, which| {
            const held = h.state(which);
            if (held.ctx == null) return error.NoDraftHistory;
            out.* = try g.sliceAxis(held, 2, 0, @intCast(h.rows));
        }
        return .{ .k = g.escape(both[0]), .v = g.escape(both[1]) };
    }

    /// Writes `k` and `v` `[1, 1, n, W]` after the first `rows`; the view holds all.
    pub fn append(h: *History, k: Array, v: Array, s: mlx.mlx_stream) !View {
        const n = mlx.getShape(k)[2];
        for ([_]Array{ k, v }, [_]Kept{ .k, .v }) |x, which| try h.write(which, x, s);
        h.rows += @intCast(n);
        return h.view(s);
    }

    fn write(h: *const History, which: Kept, x: Array, s: mlx.mlx_stream) !void {
        // Freed before the write is evaluated: a buffer nobody else holds is then written in place.
        var g = Graph.init(std.heap.c_allocator, s);
        defer g.deinit();
        const sh = mlx.getShape(x);
        const from: c_int = @intCast(h.rows);
        const end = from + sh[2];
        const held = h.state(which);
        var into = held;
        if (held.ctx == null or mlx.getShape(held)[2] < end) {
            into = try g.zeros(&.{ 1, 1, capacity(end), sh[3] }, mlx.mlx_array_dtype(x));
            if (from > 0) into = try g.sliceUpdate(into, try g.sliceAxis(held, 2, 0, from), &.{ 0, 0, 0, 0 }, &.{ 1, 1, from, sh[3] });
        }
        try h.setState(which, try g.sliceUpdate(into, x, &.{ 0, 0, from, 0 }, &.{ 1, 1, end, sh[3] }));
    }

    /// A growing buffer is copied, so it grows by a share of itself.
    fn capacity(rows: c_int) c_int {
        return @divTrunc(rows + @divTrunc(rows, 4) + 511, 256) * 256;
    }

    /// Files what the slot keeps now, which stands at `f.at`.
    fn fileInto(h: *const History, f: *forward.Filed) !void {
        for (std.enums.values(Kept)) |which| {
            const x = h.state(which);
            if (x.ctx != null) try f.keep(h.every * (@as(u32, @backingInt(which)) + 1) - 1, .ssm, x);
        }
    }

    /// Hands what `all` keep to the GPU.
    pub fn submit(all: []const History) !void {
        var roots: [4 * ranks.max_slots]Array = undefined;
        var n: usize = 0;
        for (all) |*h| for (std.enums.values(Kept)) |which| {
            const x = h.state(which);
            if (x.ctx == null) continue;
            roots[n] = x;
            n += 1;
        };
        try kit.mlx_ops.asyncMany(roots[0..n]);
    }
};

/// The layer's input for `ids` `[1, S]`, each beside the output `[1, S, H]` one position before it.
fn paired(r: *const Rank, g: *Graph, ids: Array, before: Array) !Array {
    const m = r.trunk;
    const d = &r.draft.?;
    m.serial_rows = mlx.getShape(ids)[1] <= ranks.few_rows;
    const token = try g.adopt(try m.rmsNorm(try g.adopt(try m.embedding(ids)), d.enorm));
    const output = try g.adopt(try m.rmsNorm(before, d.hnorm));
    return g.adopt(try ranks.project(r, &d.eh_proj, try g.concat(&.{ token, output }, 2)));
}

/// Adds the pairs of `ids` `[1, S]`, each beside the output `[1, S, H]` one position before it, to `hs`: `counts[i]` to
/// history i.
pub fn read(r: *const Rank, g: *Graph, hs: []History, counts: []const c_int, ids: Array, before: Array) !void {
    const l = &r.draft.?.layer;
    const x = try g.adopt(try r.trunk.rmsNorm(try paired(r, g, ids, before), l.input_norm));
    const latent = try g.adopt(try ranks.project(r, &l.mixer.dsa.kv_a, x));
    var from: c_int = 0;
    for (hs, counts) |*h, n| {
        if (n == 0) continue;
        var kept = try forward.dsaRows(r, h, try g.sliceAxis(x, 1, from, from + n), try g.sliceAxis(latent, 1, from, from + n), &l.mixer.dsa);
        kept.deinit();
        from += n;
    }
}

/// Adds the pairs a call of the trunk completed: `ids` `[1, S]`, the next `counts[i]` rows of each slot in turn, and the
/// trunk's output `[1, S, H]` for them.
pub fn remember(r: *const Rank, sl: Slots, counts: []const c_int, ids: Array, output: Array) !void {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var all: [ranks.max_slots]History = undefined;
    const hs = all[0..sl.len()];
    var pairs: [ranks.max_slots]c_int = undefined;
    var second: [ranks.max_slots]Array = undefined;
    var before: [2 * ranks.max_slots]Array = undefined;
    var read_by: usize = 0;
    var n: usize = 0;
    var from: c_int = 0;
    for (hs, pairs[0..hs.len], counts, sl.positions, 0..) |*h, *own, rows, position, i| {
        h.* = .at(&g, r.trunk.c, .{ .ops = sl.ops, .caches = sl.caches[i..][0..1], .positions = sl.positions[i..][0..1] }, position);
        const end = from + rows;
        // A prompt's first token completes no pair.
        own.* = rows - @intFromBool(position == 0);
        if (own.* > 0) {
            second[read_by] = try g.sliceAxis(ids, 1, end - own.*, end);
            read_by += 1;
        }
        if (position > 0) {
            before[n] = try h.last();
            n += 1;
        }
        if (rows > 1) {
            before[n] = try g.sliceAxis(output, 1, from, end - 1);
            n += 1;
        }
        from = end;
    }
    if (n > 0) try read(r, &g, hs, pairs[0..hs.len], try g.concat(second[0..read_by], 1), try g.concat(before[0..n], 1));
    from = 0;
    for (hs, counts) |*h, rows| {
        from += rows;
        try h.settle(0, try g.sliceAxis(output, 1, from - 1, from));
    }
    try History.submit(hs);
}

/// `remember` for one slot's prompt rows, and files what the layer keeps at `f.at` where that is among them.
pub fn rememberPast(r: *const Rank, sl: Slots, f: *forward.Filed, ids: Array, output: Array) !void {
    const rows = mlx.getShape(output)[1];
    const n = f.before(sl.positions[0], rows) orelse return remember(r, sl, &.{rows}, ids, output);
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    try remember(r, sl, &.{n}, try g.sliceAxis(ids, 1, 0, n), try g.sliceAxis(output, 1, 0, n));
    try History.at(&g, r.trunk.c, sl, f.at).fileInto(f);
    if (n == rows) return;
    const rest: Slots = .{ .ops = sl.ops, .caches = sl.caches, .positions = &.{f.at} };
    try remember(r, rest, &.{rows - n}, try g.sliceAxis(ids, 1, n, rows), try g.sliceAxis(output, 1, n, rows));
}

/// The layer's outputs `[1, S, H]` for the pairs of `ids` `[1, S]` and `before` `[1, S, H]`, whose attention rows join
/// `hs`, as many each.
pub fn next(r: *const Rank, g: *Graph, hs: []History, ids: Array, before: Array) !Array {
    const m = r.trunk;
    const d = &r.draft.?;
    const x = try paired(r, g, ids, before);
    const counts: [ranks.max_slots]c_int = @splat(@divExact(mlx.getShape(ids)[1], @as(c_int, @intCast(hs.len))));
    const part = try g.adopt(try forward.dsaAttn(r, hs, counts[0..hs.len], try g.adopt(try m.rmsNorm(x, d.layer.input_norm)), &d.layer.mixer.dsa));
    const attended = try g.add(x, try g.adopt(try ranks.join(r, part)));
    const fed = try ranks.feedForward(r, &d.layer, @intCast(m.layers.len), try g.adopt(try m.rmsNorm(attended, d.layer.post_norm)));
    return g.adopt(try m.rmsNorm(try g.add(attended, try g.adopt(fed)), d.norm));
}

/// The layer's logits `[S, V]` for its outputs `[1, S, H]`.
pub fn logits(r: *const Rank, g: *Graph, output: Array) !Array {
    const w = r.draft.?.head;
    const part = if (try verify_qmm.verifyQmm(g.s, output, w[0], w[1], w[2], Draft.bits, Draft.group)) |y|
        try g.adopt(y)
    else
        try g.qmm(output, w[0], w[1], w[2], Draft.group, Draft.bits);
    return ranks.vocabulary(r, g, part);
}
