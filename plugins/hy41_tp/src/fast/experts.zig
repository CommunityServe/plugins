//! The feed-forward block of a call's rows on one rank: routed experts in the latent space, each read once for all the rows that picked it,
//! and the shared expert beside them. One product ends the block, so the ranks add one array. `refusal` names what is not served.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const Array = l.Array;
const Graph = l.Graph;
const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

pub const max_rows = @import("attn.zig").max_rows;
/// Up to so many rows a plan keeps the picks in the threadgroup's memory, and every number of bits has kernels.
pub const decode_rows = 192;
/// Calls of up to so many rows go through a plan, a prompt's too: `decode_rows`, or up to 384. More go through the kit's sorted gathers, whose
/// tiles share a read among more slots of an expert than a pass here takes. The timing group `crowd` says from where on they are quicker.
pub const round_plan_rows = 384;
/// What `half` goes by. Only a timing or a test moves it.
pub var planned: c_int = round_plan_rows;
/// Up to so many rows go through the kit's vector kernels, which need no plan and fill no tile. They read an expert again for each of its slots:
/// among 8 rows of one request enough share one for the tiles to win. And they round within the activation: such a row has other last bits
/// than among more.
pub const vector_rows = 4;
/// The same where no two rows are one request's, which share few experts: as many as the kernels take in a call.
const vector_requests = 8;
pub const topk = 16;
/// The matrix unit's tile: slots of an expert a pass takes. Few slots share an expert in decode, and the unit works for a whole tile.
pub const span = 8;
/// Groups of 64 inputs that a simdgroup multiplies one after the other. With more of them the few passes of one row wait for their loads.
const depth = 6;
const max_experts = 1024;
const plan_threads = 256;

/// A layer's weights as a rank holds them: `n` of the experts' and of the shared expert's inner numbers, `k` latent ones, `hidden` of the stream.
pub const Weights = struct {
    /// `routed_expert_down_proj`, `[k, hidden]`, 8-bit.
    latent: l.Packed,
    /// The shared expert's `gate_proj` rows, then its `up_proj` rows: `[2 n, hidden]`, 8-bit.
    shared: l.Packed,
    /// `routed_expert_up_proj` and the shared `down_proj` joined along their inputs: `[hidden, k + n]`, 8-bit.
    close: l.Packed,
    /// `[experts, 2, n, k]` at `bits`: an expert's gate rows, then its up rows.
    gate_up: l.Packed,
    /// `[experts, k, n]` at `bits`.
    down: l.Packed,
    /// 4, 5, 6 or 8.
    bits: c_int,
    /// `swiglu_limit`: the experts' gate is held below it, their up within it.
    limit: f32,
    /// The two banks once more, for `expert_kernel`.
    blocks: ?Blocks = null,
};

/// `gate_up` and `down` at 4 bits as `inBlocks` lays them out, in the same shapes. The matrix unit takes a tile of 32 rows, 64 inputs a step: in
/// rows that is 32 pieces of 32 bytes, 384 or 768 apart, here one run. On an M5 Ultra both products took 12 to 15 % less time at 16 to 128 rows, 10 % at 8.
pub const Blocks = struct { gate_up: l.Packed, down: l.Packed };

/// The rows of a tile, and so of a block.
pub const block_rows = 32;

/// `p` `[.., n, k]` at 4 bits, the rows of all its matrices taken together in blocks of 32 rows and 64 inputs: the codes row after row, 32 bytes
/// each; of the scales and the biases, the 32 of a block. Every word is there once, so it is the same matrix in another order. `n` is a multiple of 32.
pub fn inBlocks(g: *Graph, p: l.Packed) !l.Packed {
    return .{ .w = try blocked(g, p.w, 8), .scales = try blocked(g, p.scales, 1), .biases = try blocked(g, p.biases, 1) };
}

/// `each`: the numbers of `x` for a row's 64 inputs.
fn blocked(g: *Graph, x: Array, each: c_int) !Array {
    const sh = kit.mlx_ops.shape(x);
    const seen = try g.reshape(x, &.{ -1, block_rows, @divExact(sh[sh.len - 1], each), each });
    return g.reshape(try g.transpose(seen, &.{ 0, 2, 1, 3 }), sh);
}

/// The rows a plan's text is made for.
fn planRows(rows: c_int) c_int {
    return if (rows <= 128) 128 else if (rows <= decode_rows) decode_rows else 384;
}

/// Whether the plan fits the threadgroup's 32 KB: a bit a row and a place for each expert, and up to `decode_rows` rows the picks.
fn planFits(rows: c_int, bank: c_int) bool {
    const made = planRows(rows);
    const kept = if (made <= decode_rows) made * topk else 0;
    return rows <= made and 4 * (kept + bank * (1 + @divExact(made, 32)) + 2 * plan_threads / 32) <= 32 * 1024;
}

/// Whether more than `decode_rows` rows of such experts have kernels: the kit's sorted gathers.
pub fn anyRows(bits: c_int, limit: f32) bool {
    return (bits == 4 or bits == 8) and whole(limit);
}

pub const Refusal = enum { no_gpu, no_matrix_unit, rows, bits, formats };

/// Each slot's part of the routed sum, `[R * 16, k]`, by slot or where `place` says.
const Parts = struct { parts: Array, place: ?Array = null };

const Shape = struct { r: c_int, k: c_int, n: c_int, experts: c_int };

fn shapeOf(w: *const Weights, h: Array) ?Shape {
    const sh = kit.mlx_ops.shape;
    const d = sh(w.gate_up.w);
    return if (d.len == 4 and sh(h).len == 2) .{ .r = sh(h)[0], .k = @divTrunc(d[3] * 32, w.bits), .n = d[2], .experts = d[0] } else null;
}

/// The kit's kernels know no other limits.
fn whole(limit: f32) bool {
    return limit >= 1 and limit == @floor(limit);
}

pub fn refusal(s: kit.mlx_ops.Stream, w: *const Weights, h: Array, ids: Array, weights: Array) ?Refusal {
    if (std.mem.indexOfScalar(c_int, &.{ 4, 5, 6, 8 }, w.bits) == null) return .bits;
    const d = shapeOf(w, h) orelse return .formats;
    if (d.r < 1 or d.r > max_rows) return .rows;
    // The kit's sorted gathers know no others.
    if (d.r > decode_rows and !anyRows(w.bits, w.limit)) return .bits;
    const hidden = kit.mlx_ops.shape(h)[1];
    const fits = d.experts > topk and d.experts <= max_experts and l.is(h, .bfloat16, &.{ d.r, hidden }) and
        l.is(ids, .uint32, &.{ d.r, topk }) and l.is(weights, .float32, &.{ d.r, topk }) and
        w.gate_up.has(&.{ d.experts, 2, d.n }, d.k, w.bits) and w.down.has(&.{ d.experts, d.k }, d.n, w.bits) and
        w.latent.has(&.{d.k}, hidden, 8) and w.shared.has(&.{2 * d.n}, hidden, 8) and w.close.has(&.{hidden}, d.k + d.n, 8);
    if (!fits) return .formats;
    if (d.r <= decode_rows and !planFits(d.r, d.experts)) return .formats;
    if (w.blocks) |b| if (w.bits != 4 or !b.gate_up.has(&.{ d.experts, 2, d.n }, d.k, 4) or !b.down.has(&.{ d.experts, d.k }, d.n, 4)) return .formats;
    return if (l.ready(s)) null else .no_matrix_unit;
}

pub const Route = struct { ids: Array, weights: Array };

pub fn routeRefusal(s: kit.mlx_ops.Stream, logits: Array, bias: Array) ?Refusal {
    const sh = kit.mlx_ops.shape(logits);
    if (sh.len != 2 or sh[1] <= topk or sh[1] > max_experts or !l.is(logits, .float32, sh) or !l.is(bias, .float32, sh[1..])) return .formats;
    return if (kit.mlx.streamIsGpu(s)) null else .no_gpu;
}

/// Each row's 16 experts and their weights as `half` takes them: the sigmoids plus `bias` pick, the sigmoids over their sum times `scale`
/// weigh. `logits` F32 `[R, experts]`, any number of rows. Null where `routeRefusal` names a reason, or where the kit's kernel has one of its own.
pub fn route(g: *Graph, logits: Array, bias: Array, scale: f32) !?Route {
    if (routeRefusal(g.s, logits, bias) != null) return null;
    const r = (try kit.blocks.moe.router_kernel.moeRouterTopK(g.s, logits, bias, topk, .sigmoid_bias, true, scale, .float32, 0, 0, null)) orelse return null;
    return .{ .ids = try g.adopt(r.inds), .weights = try g.adopt(r.norm_scores) };
}

var plan_kernel: l.Kernel = .{
    .name = "hy41tp_expert_plan",
    .inputs = &.{"ids"},
    .outputs = &.{"plan"},
    .body = @embedFile("kernels/expert_plan.metal"),
};

pub fn plan(g: *Graph, ids: Array, rows: c_int, experts: c_int) !Array {
    const out = try l.launch(g, &plan_kernel, &.{ids}, .{ .grid = .{ plan_threads, 1, 1 }, .group = plan_threads }, &.{
        .{ "E", experts }, .{ "TOPK", topk }, .{ "SPAN", span }, .{ "TPG", plan_threads }, .{ "ROWS", planRows(rows) },
    }, 1, .{.{ &.{2 + 2 * rows * topk}, .uint32 }});
    return out[0];
}

pub const expert_inputs = [_][*:0]const u8{ "x", "w", "s", "b", "ids", "lim", "plan" };
pub var expert_kernel: l.Kernel = .{
    .name = "hy41tp_expert",
    .inputs = &expert_inputs,
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert.metal"),
    .header = nax_header,
};

/// Simdgroups that share the `inputs` of an item: by the weights' shape alone, because a row's words hang on the number of parts.
pub fn partsOf(inputs: c_int) c_int {
    return @max(1, @divTrunc(inputs, l.Packed.group * depth));
}

/// The most items `d`'s picks can make, a pass and 32 outputs each: the plan is not read before the launch.
pub fn itemsOf(d: Shape, outputs: c_int) c_int {
    const slots = d.r * topk;
    return @min(slots, d.experts + @divTrunc(slots, span)) * @divExact(outputs, 32);
}

const Product = struct { x: Array, w: l.Packed, inputs: c_int, outputs: c_int, gated: bool, blocked: bool };

fn product(g: *Graph, kernel: *l.Kernel, w: *const Weights, d: Shape, p: Product, ids: Array, lim: Array, by: Array) !Array {
    // The trial form has a simdgroup an item.
    const parts = if (kernel == &expert_kernel) partsOf(p.inputs) else 1;
    const args = [_]Array{ p.x, p.w.w, p.w.scales, p.w.biases, ids, lim, by };
    const out = try l.launch(g, kernel, &args, .{ .grid = .{ itemsOf(d, p.outputs) * parts * 32, 1, 1 }, .group = parts * 32 }, &.{
        .{ "BITS", w.bits },                     .{ "K", p.inputs }, .{ "N", p.outputs }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(p.gated) }, .{ "PARTS", parts },
        .{ "BLOCKED", @intFromBool(p.blocked) },
    }, 1, .{.{ &.{ d.r * topk, p.outputs }, .bfloat16 }});
    return out[0];
}

var sum_kernel: l.Kernel = .{
    .name = "hy41tp_expert_sum",
    .inputs = &.{ "parts", "wts", "sh", "place" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert_sum.metal"),
};

/// Both products over the latent rows `x` BF16 `[R, k]` by the plan `by`: each slot's part, `[R * 16, k]`. `half` gives `expert_kernel`.
pub fn passes(g: *Graph, kernel: *l.Kernel, w: *const Weights, x: Array, ids: Array, by: Array) !Array {
    const d = shapeOf(w, x).?;
    const lim = try g.fromSlice(f32, &.{w.limit}, &.{1});
    const blocks = kernel == &expert_kernel and w.blocks != null;
    const bank: Blocks = if (blocks) w.blocks.? else .{ .gate_up = w.gate_up, .down = w.down };
    const act = try product(g, kernel, w, d, .{ .x = x, .w = bank.gate_up, .inputs = d.k, .outputs = d.n, .gated = true, .blocked = blocks }, ids, lim, by);
    return product(g, kernel, w, d, .{ .x = act, .w = bank.down, .inputs = d.n, .outputs = d.k, .gated = false, .blocked = blocks }, ids, lim, by);
}

/// What `passes` gives, by the kit's vector kernels: at most 8 rows. Null where they do not serve a call.
pub fn vectors(g: *Graph, w: *const Weights, x: Array, ids: Array) !?Array {
    if (!whole(w.limit)) return null;
    const d = shapeOf(w, x).?;
    const moe = kit.blocks.moe;
    const bits: u32 = @intCast(w.bits);
    const group = l.Packed.group;
    // An expert's up rows lie behind its gate rows, so both banks are the same matrices, one of them from the second on.
    var banks: [2][3]Array = undefined;
    for ([_]Array{ w.gate_up.w, w.gate_up.scales, w.gate_up.biases }, 0..) |a, i| {
        const all = try g.reshape(a, &.{ 2 * d.experts, d.n, -1 });
        for (&banks, 0..) |*b, from| b[i] = try g.sliceAxis(all, 0, @intCast(from), 2 * d.experts - 1 + @as(c_int, @intCast(from)));
    }
    const gate, const up = banks;
    const act = (try moe.gather_qmv_rows.gatherQmvGateUpRowsScaled(g.s, x, gate[0], gate[1], gate[2], up[0], up[1], up[2], try g.add(ids, ids), bits, group, .affine, .{ .clamp = @intFromFloat(w.limit) })) orelse return null;
    const parts = (try moe.gather_qmv.gatherQmv(g.s, try g.adopt(act), w.down.w, w.down.scales, w.down.biases, try g.reshape(ids, &.{d.r * topk}), bits, group, .affine, true)) orelse return null;
    return try g.adopt(parts);
}

/// A prompt's, expert by expert. Null where one of the kit's kernels does not hold what it checks on its first use.
fn sorted(g: *Graph, w: *const Weights, d: Shape, x: Array, ids: Array) !?Parts {
    const moe = kit.blocks.moe;
    const bits: u32 = @intCast(w.bits);
    const sort = (try moe.verify_kernels.moePrefillRoutePack(g.s, try g.reshape(ids, &.{d.r * topk}), topk, d.experts)) orelse return null;
    const place = try g.adopt(sort.inverse);
    const by = try g.adopt(sort.sorted);
    const row = try g.adopt(sort.lhs);
    var bank: [3]Array = undefined;
    for ([_]Array{ w.gate_up.w, w.gate_up.scales, w.gate_up.biases }, &bank) |a, *o| o.* = try g.reshape(a, &.{ d.experts, 2 * d.n, -1 });
    const table = try kit.blocks.hc.hc_prefill.sigmoidTable(g.s);
    const act = (try moe.gather_qmm_nax.sortedGateUpFused(try g.reshape(x, &.{ d.r, 1, d.k }), row, bank[0], bank[1], bank[2], by, table, @intFromFloat(w.limit), bits, l.Packed.group, false, true, g.s)) orelse return null;
    const parts = (try moe.gather_qmm_nax.sortedGatherPrompt(try g.adopt(act), w.down.w, w.down.scales, w.down.biases, by, bits, l.Packed.group, false, true, g.s)) orelse return null;
    return .{ .parts = try g.adopt(parts), .place = place };
}

fn partsOfRows(g: *Graph, w: *const Weights, d: Shape, x: Array, ids: Array, apart: bool) !?Parts {
    if (d.r > decode_rows and (d.r > planned or !planFits(d.r, d.experts))) return sorted(g, w, d, x, ids);
    if (d.r <= @as(c_int, if (apart) vector_requests else vector_rows)) if (try vectors(g, w, x, ids)) |parts| return .{ .parts = parts };
    return .{ .parts = try passes(g, &expert_kernel, w, x, ids, try plan(g, ids, d.r, d.experts)) };
}

/// What `close` multiplies, BF16 `[R, k + n]`: the routed sum of the latent rows `x` and the shared expert's inner numbers from the product
/// `beside`. Up to `decode_rows` rows, but for the vector kernels' few, a row's words do not hang on how many are read with it.
pub fn joined(g: *Graph, w: *const Weights, x: Array, beside: Array, ids: Array, weights: Array, apart: bool) !?Array {
    const d = shapeOf(w, x).?;
    const p = (try partsOfRows(g, w, d, x, ids, apart)) orelse return null;
    const out = try l.launch(g, &sum_kernel, &.{ p.parts, weights, beside, p.place orelse ids }, .{ .grid = .{ @divExact(d.k + d.n, 4), d.r, 1 }, .group = 32 }, &.{
        .{ "N", d.k }, .{ "NS", d.n }, .{ "TOPK", topk }, .{ "SORTED", @intFromBool(p.place != null) },
    }, 1, .{.{ &.{ d.r, d.k + d.n }, .bfloat16 }});
    return out[0];
}

/// This rank's part of the block's output before its norm, BF16 `[R, hidden]`; the ranks' parts add up to it. `h` BF16 `[R, hidden]`, `ids`
/// u32 and `weights` F32 `[R, 16]` the router's picks, no expert twice in a row. `apart`: each row is another request's. Null where `refusal`
/// names a reason.
pub fn half(g: *Graph, w: *const Weights, h: Array, ids: Array, weights: Array, apart: bool) !?Array {
    if (refusal(g.s, w, h, ids, weights) != null) return null;
    const sum = (try joined(g, w, try w.latent.times(g, h, 8), try w.shared.times(g, h, 8), ids, weights, apart)) orelse return null;
    return try w.close.times(g, sum, 8);
}
