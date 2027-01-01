//! GLM-5.4's draft layer on one rank: one more layer with token selection and routed experts, which guesses the token
//! after the next one. Its input is a pair: a token's embedding beside the trunk's final-normed output one token before
//! it, each normed, projected to one row. A deeper guess has the layer's own normed output in the trunk's place. The
//! embedding table and the head are the trunk's.
//!
//! The row of token j is the pair (output j - 1, token j), so the layer's cache entry grows with the trunk's own, a row
//! a token, and the host cuts, keeps and restores it like the others. Token 0 has no pair: its row is never read. A
//! second entry keeps the trunk's last outputs, which the next pairs need.
//! The pairing follows TensorFold's zig/src/families/glm_loop/mtp.zig (Apache-2.0) and vLLM's glm_loop/nvidia/mtp.py
//! (Apache-2.0).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const fwd = @import("forward.zig");

const Array = mlx.mlx_array;
const Model = fwd.Model;
const Step = fwd.Step;

fn rows(x: Array) c_int {
    return mlx.getShape(x)[1];
}

/// The trunk's rows for `ids`, with their outputs filed: `pairs` also adds the pairs they complete to the layer's
/// entry. Without it, a round adds the pairs of the rows it keeps. A new reference.
pub fn trunk(m: *const Model, st: Step, ids: Array, pairs: bool) !Array {
    const h = try fwd.hidden(m, st, ids, null);
    defer _ = mlx.mlx_array_free(h);
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const half = @divExact(mlx.getShape(h)[2], 2);
    const n = rows(h);
    const flat = try g.reshape(h, &.{ 1, 1, n, 2 * half });
    // The entry's window is the loop's, so what is read here is taken off the end of it.
    const a, const b = try fwd.append(&g, &.{ .m = m, .st = st, .anchors = &.{} }, m.c.outputEntry(), 1, try g.sliceAxis(flat, 3, 0, half), try g.sliceAxis(flat, 3, half, 2 * half));
    var stored: [4]Array = .{ a, b, undefined, undefined };
    if (!pairs) return fwd.after(h, stored[0..2]);
    const held = mlx.getShape(a)[0];
    const last = n + @intFromBool(st.at > 0);
    if (held < last) return error.Glm54TpDraftOutputs;
    const said = try g.concat(&.{ try g.sliceAxis(a, 0, held - last, held - 1), try g.sliceAxis(b, 0, held - last, held - 1) }, 1);
    // Token 0 has no output before it.
    const before = if (st.at > 0) said else try g.concat(&.{ try g.zeros(&.{ 1, 2 * half }, kit.mlx_ops.dtype(h)), said }, 0);
    stored[2], stored[3] = try add(&g, m, st, ids, try g.reshape(before, &.{ 1, n, 2 * half }));
    return fwd.after(h, &stored);
}

/// The trunk's output for the last token before `st.at`, `[1, 1, hidden]`.
pub fn lastOutput(g: *Graph, st: *const Step, entry: u32) !Array {
    const a, const b = try fwd.stored(g, st, entry);
    const n = mlx.getShape(a)[0];
    return g.reshape(try g.concat(&.{ try g.sliceAxis(a, 0, n - 1, n), try g.sliceAxis(b, 0, n - 1, n) }, 1), &.{ 1, 1, -1 });
}

/// The layer's input for `ids` `[1, rows]`, each beside the output `[1, rows, hidden]` one token before it.
fn paired(g: *Graph, m: *const Model, ids: Array, before: Array) !Array {
    const d = &m.w.draft;
    const token = try g.rmsNorm(try fwd.embedded(g, &m.w.embed, ids), d.token_norm, m.c.eps);
    const output = try g.rmsNorm(before, d.output_norm, m.c.eps);
    return d.pair.forward(g, try g.concat(&.{ token, output }, 2));
}

/// Adds the pairs of `ids` to the layer's entry without a guess, and returns what the entry holds then.
pub fn add(g: *Graph, m: *const Model, st: Step, ids: Array, before: Array) ![2]Array {
    const l = &m.w.layers[m.c.layers];
    const k, const v = try fwd.compressed(g, m, l, try g.rmsNorm(try paired(g, m, ids, before), l.norm, m.c.eps), st.at);
    return put(g, m, st, k, v);
}

/// Adds rows made before to the layer's entry, and returns what the entry holds then.
pub fn put(g: *Graph, m: *const Model, st: Step, k: Array, v: Array) ![2]Array {
    const a, const b = try fwd.append(g, &.{ .m = m, .st = st, .anchors = &.{} }, m.c.draftEntry(), 0, k, v);
    return .{ a, b };
}

pub const Guess = struct {
    /// The layer's normed output `[1, rows, hidden]`.
    output: Array,
    /// What the layer added to its entry, a row a token; null for a guess kept aside.
    fresh: ?[2]Array,
    /// Selection keys added but not read yet; null when they were.
    unread: ?Array,
    /// The tokens each pair read, `[rows, topk]`; null where all were read, and for a guess kept aside.
    picks: ?Array,

    /// How each pair is followed: the logits `[rows, vocab]`.
    pub fn logits(y: *const Guess, g: *Graph, m: *const Model) !Array {
        return g.adopt(try fwd.logits(m, y.output));
    }
};

/// The layer's outputs for the pairs of `ids` `[1, rows]` and `before` `[1, rows, hidden]`. With `aside`, the one pair
/// is a guess after another: its row joins `aside`, not the cache, and it reads `aside`'s picks.
pub fn guess(g: *Graph, m: *const Model, st: Step, ids: Array, before: Array, aside: ?*fwd.Aside) !Guess {
    const c = m.c;
    const l = &m.w.layers[c.layers];
    var r: fwd.Run = .{ .m = m, .st = st, .first = 1, .aside = aside, .anchors = &.{} };
    const x = try paired(g, m, ids, before);
    const h = try g.add(x, try fwd.attention(g, g, &r, l, c.draftEntry(), .{ .layer = c.layers, .cycle = 0 }, try g.rmsNorm(x, l.norm, c.eps)));
    const y = try g.add(h, try fwd.mlp(g, m, l, try g.rmsNorm(h, l.mlp_norm, c.eps)));
    return .{
        .output = try g.rmsNorm(y, m.w.draft.norm, c.eps),
        .fresh = r.fresh,
        .unread = if (r.unread_len > 0) r.unread[0] else null,
        .picks = switch (r.pick) {
            .all => null,
            .tokens => |t| t,
        },
    };
}
