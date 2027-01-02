//! The feed-forward block of a call's rows on one rank: routed experts in the latent space, each read once for all the rows that picked it,
//! and the shared expert beside them. One product ends the block, so the ranks add one array. `refusal` names what is not served.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const single = @import("expert_blocks.zig");
const short = @import("short.zig");
const after = @import("../rows.zig").after;
const forms = @import("../forms.zig");

const Array = l.Array;
const Graph = l.Graph;
const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

pub var test_one: ?bool = null;
/// Tests of the two ranks count a short pass only after both gathers succeeded.
pub var short_calls: [2]usize = .{ 0, 0 };

/// Whether a load holds the experts only as blocks. `HY41TP_ONE_EXPERTS=0` holds them as rows too, where there is room.
pub fn oneExperts() bool {
    if (@import("builtin").is_test) if (test_one) |one| return one;
    return enabled(if (std.c.getenv("HY41TP_ONE_EXPERTS")) |v| std.mem.span(v) else null);
}

pub const max_rows = @import("attn.zig").max_rows;
/// Up to so many rows a plan keeps the picks in the threadgroup's memory, and every number of bits has kernels.
pub const decode_rows = 192;
/// A round's plan handles up to 384 rows. Short single-user prompts can already sort at 129.
/// Longer prompts go through the kit's sorted gathers, whose
/// tiles share a read among more slots of an expert than a pass here takes. The timing group `crowd` says from where on they are quicker.
pub const round_plan_rows = 384;
/// What `half` goes by. Only a timing or a test moves it.
pub var planned: c_int = round_plan_rows;
/// Up to so many rows go through the kit's vector kernels, which need no plan and fill no tile. They read an expert again for each of its slots:
/// among 8 rows of one request enough share one for the tiles to win. And they round within the activation: such a row has other last bits
/// than among more.
pub const vector_rows = 4;
/// The same where no two rows are one request's, which share few experts: as many as the kernels take in a call.
pub const vector_requests = 8;
pub const topk = 16;
/// The matrix unit's tile: slots of an expert a pass takes. Few slots share an expert in decode, and the unit works for a whole tile.
pub const span = 8;
/// Groups of 64 inputs that a simdgroup multiplies one after the other. With more of them the few passes of one row wait for their loads.
const depth = 6;
pub const max_experts = 1024;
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
    /// The primary banks themselves are blocked. No second buffers.
    blocks_only: bool = false,
    /// Only set for a single user's whole prompt pass.
    prompt_rank: ?u32 = null,
};

/// `gate_up` and `down` at 4 bits as `inBlocks` lays them out, in the same shapes. The matrix unit takes a tile of 32 rows, 64 inputs a step: in
/// rows that is 32 pieces of 32 bytes, 384 or 768 apart, here one run. On an M5 Ultra both products took 12 to 15 % less time at 16 to 128 rows, 10 % at 8.
pub const Blocks = struct { gate_up: l.Packed, down: l.Packed };

/// The rows of a tile, and so of a block.
pub const block_rows = 32;

/// `p` `[.., n, k]` at 4 bits, the rows of all its matrices taken together in blocks of 32 rows and 64 inputs: the codes row after row, 32 bytes
/// each; of the scales and the biases, the 32 of a block. Every word is there once, so it is the same matrix in another order. `n` is a multiple of 32.
pub fn inBlocks(g: *Graph, p: l.Packed) !l.Packed {
    return layout(g, p, 1);
}

pub fn onlyBlocks(g: *Graph, p: l.Packed) !l.Packed {
    return layout(g, p, blockGroups(p));
}

fn layout(g: *Graph, p: l.Packed, tb: c_int) !l.Packed {
    return .{ .w = try blocked(g, p.w, 8 * tb), .scales = try blocked(g, p.scales, tb), .biases = try blocked(g, p.biases, tb) };
}

fn blockGroups(p: l.Packed) c_int {
    const sh = kit.mlx_ops.shape(p.scales);
    return single.groups(sh[sh.len - 1] * 64);
}

/// `each`: the numbers of `x` for one row of a block.
fn blocked(g: *Graph, x: Array, each: c_int) !Array {
    const sh = kit.mlx_ops.shape(x);
    const seen = try g.reshape(x, &.{ -1, block_rows, @divExact(sh[sh.len - 1], each), each });
    return g.reshape(try g.transpose(seen, &.{ 0, 2, 1, 3 }), sh);
}

pub fn inRows(g: *Graph, p: l.Packed) !l.Packed {
    const tb = blockGroups(p);
    return .{ .w = try unblocked(g, p.w, 8 * tb), .scales = try unblocked(g, p.scales, tb), .biases = try unblocked(g, p.biases, tb) };
}

fn unblocked(g: *Graph, x: Array, each: c_int) !Array {
    const sh = kit.mlx_ops.shape(x);
    const seen = try g.reshape(x, &.{ -1, @divExact(sh[sh.len - 1], each), block_rows, each });
    return g.contiguous(try g.reshape(try g.transpose(seen, &.{ 0, 2, 1, 3 }), sh));
}

/// The rows a plan's text is made for.
fn planRows(rows: c_int) c_int {
    return if (rows <= 128) 128 else if (rows <= decode_rows) decode_rows else 384;
}

/// Whether the plan fits the threadgroup's 32 KB: a bit a row and a place for each expert, and up to `decode_rows` rows the picks.
pub fn planFits(rows: c_int, bank: c_int) bool {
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
pub const Parts = struct { parts: Array, place: ?Array = null };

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
    if (!coded(w.bits)) return .bits;
    const d = shapeOf(w, h) orelse return .formats;
    const hidden = kit.mlx_ops.shape(h)[1];
    if (misfit(w, d, hidden)) |why| return why;
    if (!l.is(h, .bfloat16, &.{ d.r, hidden }) or !l.is(ids, .uint32, &.{ d.r, topk }) or !l.is(weights, .float32, &.{ d.r, topk })) return .formats;
    return if (l.ready(s)) null else .no_matrix_unit;
}

fn coded(bits: c_int) bool {
    return std.mem.indexOfScalar(c_int, &.{ 4, 5, 6, 8 }, bits) != null;
}

/// What of the weights alone does not serve `d.r` rows of `hidden` numbers.
fn misfit(w: *const Weights, d: Shape, hidden: c_int) ?Refusal {
    if (d.r < 1 or d.r > max_rows) return .rows;
    // The kit's sorted gathers know no others.
    if (d.r > decode_rows and !anyRows(w.bits, w.limit)) return .bits;
    const fits = d.experts > topk and d.experts <= max_experts and
        w.gate_up.has(&.{ d.experts, 2, d.n }, d.k, w.bits) and w.down.has(&.{ d.experts, d.k }, d.n, w.bits) and
        w.latent.has(&.{d.k}, hidden, 8) and w.shared.has(&.{2 * d.n}, hidden, 8) and w.close.has(&.{hidden}, d.k + d.n, 8);
    if (!fits) return .formats;
    if (d.r <= decode_rows and !planFits(d.r, d.experts)) return .formats;
    if (w.blocks_only and (w.bits != 4 or w.blocks != null)) return .formats;
    if (w.blocks) |b| if (w.bits != 4 or !b.gate_up.has(&.{ d.experts, 2, d.n }, d.k, 4) or !b.down.has(&.{ d.experts, d.k }, d.n, 4)) return .formats;
    return null;
}

/// The router's picks, u32 and F32 `[R, 16]`. `twice`: the ids doubled, where the router made them too.
pub const Route = struct { ids: Array, weights: Array, twice: ?Array = null };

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

pub var row_route_kernel: l.Kernel = .{
    .name = "hy41tp_route_row",
    .inputs = &.{ "x", "w", "bias", "counter" },
    .outputs = &.{ "ids", "sigmoids", "twice", "logits" },
    .body = @embedFile("kernels/route_row.metal"),
};

/// The same for a few rows, a row of threadgroups each, with `route_weights` behind the pick: no launch between the two could run beside the
/// experts, whose plan waits for all ids.
pub var rows_route_kernel: l.Kernel = .{
    .name = "hy41tp_route_rows",
    .inputs = &.{ "x", "w", "bias", "counter", "scale" },
    .outputs = &.{ "ids", "weights", "twice", "logits" },
    .body = body: {
        @setEvalBranchQuota(4_000_000);
        var text: [:0]const u8 = @embedFile("kernels/route_row.metal");
        for ([_][2][]const u8{
            .{ "const int e0 =", "const int row = int(threadgroup_position_in_grid.y);\nconst int e0 =" },
            .{ "(const device bfloat4*)x + lane;", "(const device bfloat4*)x + row * (D / 4) + lane;" },
            .{ "logits + e0 + r, s", "logits + row * E + e0 + r, s" },
            .{ "counter, 1u", "counter + row, 1u" },
            .{ "logits + e, memory", "logits + row * E + e, memory" },
            .{ "ids[lane] = pick;", "ids[row * PICKS + lane] = pick;" },
            .{ "twice[lane] =", "twice[row * PICKS + lane] =" },
            .{ "  sigmoids[lane] = raw[pick];\n", "" },
        }) |e| text = l.edited(text, e[0], e[1]);
        var weights: [:0]const u8 = @embedFile("kernels/route_weights.metal");
        for ([_][2][]const u8{
            .{ "#pragma METAL fp contract(off)\nconstexpr int PICKS = 16;\nconst int lane = int(thread_index_in_simdgroup);\n", "" },
            .{ "sigmoids[lane]", "raw[pick]" },
            .{ "weights[lane]", "weights[row * PICKS + lane]" },
        }) |e| weights = l.edited(weights, e[0], e[1]);
        break :body text ++ weights;
    },
};

pub var route_weights_kernel: l.Kernel = .{
    .name = "hy41tp_route_weights",
    .inputs = &.{ "sigmoids", "scale" },
    .outputs = &.{"weights"},
    .body = @embedFile("kernels/route_weights.metal"),
};

/// `route` of the logits `x @ router.T` in one launch and a small one for the weights, for one row `x` BF16 `[1, D]` and a `router` in BF16 `[512, D]`, as the release has it: the
/// words of MLX's F32 product and of the kit's kernel behind it. Null where it does not serve the call.
pub fn routeRow(g: *Graph, router: Array, x: Array, bias: Array, scale: f32) !?Route {
    if (!routes(g, router, x, bias, 1)) return null;
    const sh = kit.mlx_ops.shape(router);
    const counter = try routeCounter(g, 1);
    const picks: [2]c_int = .{ 1, topk };
    const out = try l.launch(g, &row_route_kernel, &.{ x, router, bias, counter }, .{ .grid = .{ sh[0] * 16, 1, 1 }, .group = 128 }, &.{ .{ "E", sh[0] }, .{ "D", sh[1] } }, 4, .{
        .{ &picks, .uint32 }, .{ &picks, .float32 }, .{ &picks, .uint32 }, .{ sh[0..1], .float32 },
    });
    const weights = try l.launch(g, &route_weights_kernel, &.{ out[1], try g.fromSlice(f32, &.{scale}, &.{1}) }, .{ .grid = .{ 32, 1, 1 }, .group = 32 }, &.{}, 1, .{.{ &picks, .float32 }});
    return .{ .ids = out[0], .weights = weights[0], .twice = out[2] };
}

/// Whether the launches of `routeRow` and `routeRows` serve a call of `rows`.
fn routes(g: *Graph, router: Array, x: Array, bias: Array, rows: c_int) bool {
    const sh = kit.mlx_ops.shape(router);
    if (sh.len != 2 or sh[0] != 512 or @rem(sh[1], 512) != 0) return false;
    // From these on MLX cuts its product otherwise.
    if (sh[1] >= 16 * sh[0]) return false;
    return l.is(router, .bfloat16, sh) and l.is(x, .bfloat16, &.{ rows, sh[1] }) and l.is(bias, .float32, sh[0..1]) and kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(g.s);
}

/// All routers support this many rows. One launch also warms the wider calls.
pub const route_rows = forms.most_rows;

/// The last width faster in the joined launch than on the matrix units.
pub const route_limit = 21;

pub fn joinedRoute(rows: usize) bool {
    return rows > route_rows and rows <= route_limit and forms.enabled(.route);
}

/// The threadgroups of each row count themselves in here, so each launch needs its own. Under 8 numbers MLX would hand them over by value.
fn routeCounter(g: *Graph, rows: c_int) !Array {
    if (rows > forms.tile_rows) return g.fromSlice(u32, &@as([route_limit]u32, @splat(0)), &.{route_limit});
    if (rows > route_rows) return g.fromSlice(u32, &@as([forms.tile_rows]u32, @splat(0)), &.{forms.tile_rows});
    return g.fromSlice(u32, &@as([route_rows]u32, @splat(0)), &.{route_rows});
}

/// `routeRow` for 2 to 8 rows (through 21 at D = 3072) `x` BF16 `[R, D]`, all in one launch. Each row has the words it has alone. Null where it does not serve the call.
pub fn routeRows(g: *Graph, router: Array, x: Array, bias: Array, scale: f32) !?Route {
    const r = kit.mlx_ops.shape(x)[0];
    if (r < 2 or (r > route_rows and !joinedRoute(@intCast(r))) or !routes(g, router, x, bias, r)) return null;
    if (r > route_rows and kit.mlx_ops.shape(router)[1] != 3072) return null;
    const sh = kit.mlx_ops.shape(router);
    const picks: [2]c_int = .{ r, topk };
    const out = try l.launch(g, &rows_route_kernel, &.{ x, router, bias, try routeCounter(g, r), try g.fromSlice(f32, &.{scale}, &.{1}) }, .{ .grid = .{ sh[0] * 16, r, 1 }, .group = 128 }, &.{ .{ "E", sh[0] }, .{ "D", sh[1] } }, 4, .{
        .{ &picks, .uint32 }, .{ &picks, .float32 }, .{ &picks, .uint32 }, .{ &.{ r, sh[0] }, .float32 },
    });
    if (r > route_rows) forms.launched(.route);
    return .{ .ids = out[0], .weights = out[1], .twice = out[2] };
}

/// Has Metal compile `routeRows`' text, on a layer's own router: one first launched in a reply would stop it. How many it made.
pub fn makeRoute(g: *Graph, router: Array, bias: Array) !usize {
    const to = (try routeRows(g, router, try g.zeros(&.{ route_rows, kit.mlx_ops.shape(router)[1] }, .bfloat16), bias, 1)) orelse return 0;
    try kit.mlx_ops.eval(to.ids);
    return 1;
}

var plan_kernel: l.Kernel = .{
    .name = "hy41tp_expert_plan",
    .inputs = &.{"ids"},
    .outputs = &.{"plan"},
    .body = @embedFile("kernels/expert_plan.metal"),
};

pub fn plan(g: *Graph, ids: Array, rows: c_int, experts: c_int) !Array {
    return planOf(g, ids, rows, experts, span);
}

/// `plan` with passes of up to `slots` slots of an expert, for a kernel that reads `plan` as its text names the passes.
pub fn planOf(g: *Graph, ids: Array, rows: c_int, experts: c_int, slots: c_int) !Array {
    const out = try l.launch(g, &plan_kernel, &.{ids}, .{ .grid = .{ plan_threads, 1, 1 }, .group = plan_threads }, &.{
        .{ "E", experts }, .{ "TOPK", topk }, .{ "SPAN", slots }, .{ "TPG", plan_threads }, .{ "ROWS", planRows(rows) },
    }, 1, .{.{ &.{2 + 2 * rows * topk}, .uint32 }});
    return out[0];
}

pub const expert_inputs = [_][*:0]const u8{ "x", "w", "s", "b", "ids", "lim", "plan" };
pub var expert_kernel = expert_definition;
var wide_kernel = single.wideKernel(expert_definition);
const expert_definition: l.Kernel = .{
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
    const tb = if (w.blocks_only) single.groups(p.inputs) else @as(c_int, @intFromBool(p.blocked));
    const out = try l.launch(g, if (tb > 1) &wide_kernel else kernel, &args, .{ .grid = .{ itemsOf(d, p.outputs) * parts * 32, 1, 1 }, .group = parts * 32 }, &.{
        .{ "BITS", w.bits }, .{ "K", p.inputs }, .{ "N", p.outputs }, .{ "TOPK", topk }, .{ "GATED", @intFromBool(p.gated) }, .{ "PARTS", parts },
        .{ "BLOCKED", tb },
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
    if (w.blocks_only and kernel != &expert_kernel) return error.WeightLayout;
    const blocks = w.blocks_only or (kernel == &expert_kernel and w.blocks != null);
    const bank: Blocks = if (blocks and w.blocks != null) w.blocks.? else .{ .gate_up = w.gate_up, .down = w.down };
    const act = try product(g, kernel, w, d, .{ .x = x, .w = bank.gate_up, .inputs = d.k, .outputs = d.n, .gated = true, .blocked = blocks }, ids, lim, by);
    return product(g, kernel, w, d, .{ .x = act, .w = bank.down, .inputs = d.n, .outputs = d.k, .gated = false, .blocked = blocks }, ids, lim, by);
}

/// What `passes` gives, by the kit's vector kernels: at most 8 rows. `twice` as in `Route`. Null where they do not serve a call.
pub fn vectors(g: *Graph, w: *const Weights, x: Array, ids: Array, twice: ?Array) !?Array {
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
    if (w.blocks_only) {
        if (!moe.gather_qmv.gatherQmvGateUpEnabled() or !moe.gather_qmv_rows.moeRowsFusedEnabled()) return null;
        if (d.r > vector_requests or !l.ready(g.s)) return null;
        const act = try single.gateUp(g, x, gate, up, twice orelse try g.add(ids, ids), d.n, @intFromFloat(w.limit));
        const slots = try g.reshape(ids, &.{d.r * topk});
        if (d.r == 1 and down_row_ready and downRowTakes(g, w, d)) return try downRow(g, w, d, act, slots);
        return try single.down(g, act, w.down, slots);
    }
    const act = (try moe.gather_qmv_rows.gatherQmvGateUpRowsScaled(g.s, x, gate[0], gate[1], gate[2], up[0], up[1], up[2], twice orelse try g.add(ids, ids), bits, group, .affine, .{ .clamp = @intFromFloat(w.limit) })) orelse return null;
    if (d.r == 1 and down_row_ready and downRowTakes(g, w, d)) return try downRow(g, w, d, try g.adopt(act), try g.reshape(ids, &.{topk}));
    const parts = (try moe.gather_qmv.gatherQmv(g.s, try g.adopt(act), w.down.w, w.down.scales, w.down.biases, try g.reshape(ids, &.{d.r * topk}), bits, group, .affine, true)) orelse return null;
    return try g.adopt(parts);
}

/// One row's second product: the kit's text for a bank with a row for each expert, with the lengths as constants, and each lane's words asked for
/// before the first is used. Same words. It is edited while this compiles, so a change of the kit's comes along or stops the build.
pub var down_row_kernel = row_definition;
var blocked_row_kernel = single.rowKernel(row_definition);
const row_definition: l.Kernel = .{
    .name = "hy41tp_down_row",
    .inputs = &.{ "x", "w_q", "scales", "biases", "inds" },
    .outputs = &.{"y"},
    .header = kit.blocks.moe.gather_qmv.GQMV_AFFINE_HEADER,
    .body = body: {
        @setEvalBranchQuota(1_000_000);
        var text: [:0]const u8 = down_text;
        for ([_][2][]const u8{
            .{ "int K = int(K_size);", "typedef bfloat T;\nconstexpr int K = INNER;" },
            .{ "int N = int(N_size);", "constexpr int N = OUTER;" },
            .{ "int K_by_p = K / VPW;", "constexpr int K_by_p = K / VPW;\nstatic_assert(K_by_p % 32 == 0, \"whole rounds of 32 lanes\");" },
            .{ "int K_by_w =", "constexpr int K_by_w =" },
            .{ "int K_by_gs =", "constexpr int K_by_gs =" },
            .{ "float a0 = 0.0f,", "constexpr int IT = K_by_p / 32;\nmlxserve_pack_t<BITS> pw[IT];\n#pragma clang loop unroll(full)\nfor (int i = 0; i < IT; ++i) pw[i] = mlxserve_qpack<BITS>(w_q, wbase, int(lane) + 32 * i);\nfloat a0 = 0.0f," },
            .{ "for (int pack = int(lane); pack < K_by_p; pack += 32) {\n", "#pragma clang loop unroll(full)\nfor (int i = 0; i < IT; ++i) {\n  const int pack = int(lane) + 32 * i;\n" },
            .{ "mlxserve_pack_t<BITS> packed = mlxserve_qpack<BITS>(w_q, wbase, pack);", "mlxserve_pack_t<BITS> packed = pw[i];" },
        }) |e| text = l.edited(text, e[0], e[1]);
        break :body text;
    },
};
/// The kit's text.
pub const down_text = kit.blocks.moe.gather_qmv.GQMV_SOURCES[0][1];
/// Whether one row's step may launch it: not once a load could not make it.
pub var down_row_ready = true;

/// Whether it takes this bank: whole rounds of 32 words a row, groups of 8 output rows.
fn downRowTakes(g: *Graph, w: *const Weights, d: Shape) bool {
    return kit.mlx.streamIsGpu(g.s) and w.bits == 4 and @rem(d.n, 8 * 32) == 0 and @rem(d.k, 8) == 0;
}

fn downRow(g: *Graph, w: *const Weights, d: Shape, act: Array, ids: Array) !Array {
    if (w.blocks_only) if (try single.fewDown(g, act, w.down, ids)) |parts| return parts;
    const kernel = if (w.blocks_only) &blocked_row_kernel else &down_row_kernel;
    const ints = [_]l.Int{ .{ "GS", l.Packed.group }, .{ "BITS", w.bits }, .{ "ACT2", 0 }, .{ "INNER", d.n }, .{ "OUTER", d.k }, .{ "TB", single.groups(d.n) } };
    return (try l.launch(g, kernel, &.{ act, w.down.w, w.down.scales, w.down.biases, ids }, .{ .grid = .{ 32, d.k, topk }, .group = 32, .tall = if (w.blocks_only) single.height else 8 }, if (w.blocks_only) &ints else ints[0..5], 1, .{.{ &.{ topk, d.k }, .bfloat16 }}))[0];
}

/// The forms of the banks a load has seen: what the text of one row's second product takes from a bank.
pub const RowForms = struct {
    seen: [8][4]c_int = undefined,
    n: usize = 0,

    /// Whether no bank of the form of `w` came before. Past `seen` each counts as new: a text made twice costs a launch, one left out a reply's wait.
    pub fn isNew(f: *RowForms, w: *const Weights) bool {
        const sh = kit.mlx_ops.shape(w.down.w);
        const form: [4]c_int = .{ sh[1], @divTrunc(sh[2] * 32, w.bits), w.bits, @intCast(@backingInt(kit.mlx.mlx_array_dtype(w.down.scales))) };
        for (f.seen[0..f.n]) |s| if (std.mem.eql(c_int, &s, &form)) return false;
        if (f.n < f.seen.len) {
            f.seen[f.n] = form;
            f.n += 1;
        }
        return true;
    }
};

/// Has Metal compile that text for the bank of `w`: one first launched in a reply would stop it. How many it made.
pub fn makeRow(g: *Graph, w: *const Weights) !usize {
    const sh = kit.mlx_ops.shape(w.gate_up.w);
    const d: Shape = .{ .r = 1, .k = @divTrunc(sh[3] * 32, w.bits), .n = sh[2], .experts = sh[0] };
    if (!downRowTakes(g, w, d)) return 0;
    try kit.mlx_ops.eval(try downRow(g, w, d, try g.zeros(&.{ topk, d.n }, .bfloat16), try g.zeros(&.{topk}, .uint32)));
    return 1;
}

fn enabled(value: ?[]const u8) bool {
    return !std.mem.eql(u8, value orelse return true, "0");
}

fn promptBanks(w: *const Weights) ?Blocks {
    // A single-layout load has no native bank to select.
    if (w.blocks_only) return .{ .gate_up = w.gate_up, .down = w.down };
    if (w.bits != 4) return null;
    return w.blocks;
}

test "hy41_tp prompt blocks: choose a sorted bank at each call, falling back without blocks" {
    const t = std.testing;
    var w: Weights = undefined;
    w.bits = 4;
    w.blocks = null;
    w.blocks_only = false;
    try t.expect(promptBanks(&w) == null);
    w.blocks = .{ .gate_up = undefined, .down = undefined };
    try t.expect(promptBanks(&w) != null);
    w.bits = 8;
    try t.expect(promptBanks(&w) == null);
    w.bits = 4;
    w.blocks = null;
    w.blocks_only = true;
    try t.expect(promptBanks(&w) != null);
}

fn sortedBlocks(g: *Graph, b: Blocks, w: *const Weights, d: Shape, input: Array, by: Array, row: Array, table: Array, limit: c_int) !?Array {
    var tmp = g.scope();
    defer tmp.deinit();
    const shape = [_]c_int{ d.experts, 2 * d.n, -1 };
    const pair: l.Packed = .{
        .w = try tmp.reshape(b.gate_up.w, &shape),
        .scales = try tmp.reshape(b.gate_up.scales, &shape),
        .biases = try tmp.reshape(b.gate_up.biases, &shape),
    };
    const act = (try single.sorted(&tmp, w.blocks_only, input, pair, by, row, table, limit)) orelse return null;
    const parts = (try single.sorted(&tmp, w.blocks_only, act, b.down, by, null, table, 0)) orelse return null;
    return try g.keep(parts);
}

/// A prompt's picks `ids` `[r, 16]` of `bank` experts sorted by expert: each slot's place in that order, then in that order the experts and the slots'
/// rows. Null where the kit declines. `expert12.zig` sorts by it too.
pub fn sortOf(g: *Graph, ids: Array, r: c_int, bank: c_int) !?[3]Array {
    return sortWithScan(g, ids, r, bank, r > planned);
}

/// Whether the kit has a scan for many slots (`scan_wide`). Without it the other one finds the same places, later.
pub const has_wide_scan = @hasDecl(kit.blocks.moe.verify_kernels, "scan_wide");

/// Turns the kit's wide scan on or off, where it has one. Returns what it was.
pub fn wideScan(on: bool) bool {
    if (comptime !has_wide_scan) return false;
    const route_pack = kit.blocks.moe.verify_kernels;
    defer route_pack.scan_wide = on;
    return route_pack.scan_wide;
}

fn sortWithScan(g: *Graph, ids: Array, r: c_int, bank: c_int, wide: bool) !?[3]Array {
    // Only the prompt sort uses the kit's wide scan. Restore its setting on refusal as well.
    const route_pack = kit.blocks.moe.verify_kernels;
    const was = wideScan(wide);
    defer _ = wideScan(was);
    const sort = (try route_pack.moePrefillRoutePack(g.s, try g.reshape(ids, &.{r * topk}), topk, bank)) orelse return null;
    return .{ try g.adopt(sort.inverse), try g.adopt(sort.sorted), try g.adopt(sort.lhs) };
}

/// A prompt's, expert by expert. Null where one of the kit's kernels does not hold what it checks on its first use.
fn sorted(g: *Graph, w: *const Weights, d: Shape, x: Array, ids: Array) !?Parts {
    const moe = kit.blocks.moe;
    const bits: u32 = @intCast(w.bits);
    const place, const by, const row = (try sortOf(g, ids, d.r, d.experts)) orelse return null;
    const table = try kit.blocks.hc.hc_prefill.sigmoidTable(g.s);
    const input = try g.reshape(x, &.{ d.r, 1, d.k });
    if (promptBanks(w)) |b| {
        if (try sortedBlocks(g, b, w, d, input, by, row, table, @intFromFloat(w.limit))) |parts| return .{ .parts = parts, .place = place };
        if (w.blocks_only) return null;
    }
    var bank: [3]Array = undefined;
    for ([_]Array{ w.gate_up.w, w.gate_up.scales, w.gate_up.biases }, &bank) |a, *o| o.* = try g.reshape(a, &.{ d.experts, 2 * d.n, -1 });
    const act = (try moe.gather_qmm_nax.sortedGateUpFused(input, row, bank[0], bank[1], bank[2], by, table, @intFromFloat(w.limit), bits, l.Packed.group, false, true, g.s)) orelse return null;
    const parts = (try moe.gather_qmm_nax.sortedGatherPrompt(try g.adopt(act), w.down.w, w.down.scales, w.down.biases, by, bits, l.Packed.group, false, true, g.s)) orelse return null;
    return .{ .parts = try g.adopt(parts), .place = place };
}

/// Whether a call of `rows` rows over `bank` experts is past the plan: its picks are sorted by expert then, as a prompt's.
pub fn pastPlan(rows: c_int, bank: c_int) bool {
    return rows > decode_rows and (rows > planned or !planFits(rows, bank));
}

/// The launch that a call's experts take, whatever numbers the pack holds them in: vectors for a few rows, a round's plan, and past it the sorted
/// picks of a prompt, on one unpacked weight tile a group (`stream`) or on the tiles of narrower and wider calls.
pub const Way = enum { few, plan, stream, sorted };

/// By the rows alone. 5 rows of one request go as vectors too, 6 do not.
fn wayOf(w: *const Weights, d: Shape, apart: bool) Way {
    if (pastPlan(d.r, d.experts)) return if (promptBanks(w) != null and single.streams(d.r * topk, d.experts, d.k, d.n)) .stream else .sorted;
    return if (whole(w.limit) and d.r <= @as(c_int, if (apart) vector_requests else vector_rows + 1)) .few else .plan;
}

/// The launch of `rows` rows, for the load's log; `apart` as in `half`. Null where `refusal` would name a reason of the weights'.
pub fn wayAt(w: *const Weights, rows: c_int, apart: bool) ?Way {
    if (!coded(w.bits)) return null;
    const sh = kit.mlx_ops.shape;
    const bank = sh(w.gate_up.w);
    const latent = sh(w.latent.w);
    if (bank.len != 4 or latent.len != 2) return null;
    const d: Shape = .{ .r = rows, .k = @divTrunc(bank[3] * 32, w.bits), .n = bank[2], .experts = bank[0] };
    if (misfit(w, d, latent[1] * 4) != null) return null;
    const way = wayOf(w, d, apart);
    // The single-request column describes a whole prompt.
    return if (way == .plan and short.serves(w, d, apart)) .sorted else way;
}

fn partsOfRows(g: *Graph, w: *const Weights, d: Shape, x: Array, to: Route, apart: bool) !?Parts {
    const ids = to.ids;
    switch (wayOf(w, d, apart)) {
        .stream, .sorted => return sorted(g, w, d, x, ids),
        .few => {
            if (!apart and d.r == vector_rows + 1) forms.ran(.nears, @intCast(d.r));
            if (try vectors(g, w, x, ids, to.twice)) |parts| {
                forms.launched(.vectors);
                return .{ .parts = parts };
            }
        },
        .plan => if (w.prompt_rank != null and short.serves(w, d, apart)) {
            if (try sortWithScan(g, ids, d.r, d.experts, true)) |maps| {
                const place, const by, const row = maps;
                const lim = try g.fromSlice(f32, &.{w.limit}, &.{1});
                const act = try short.product(g, x, w.gate_up, by, row, d.n, lim);
                const parts = try short.product(g, act, w.down, by, null, d.k, lim);
                if (@import("builtin").is_test) short_calls[w.prompt_rank.?] += 1;
                return .{ .parts = parts, .place = place };
            }
        },
    }
    return .{ .parts = try passes(g, &expert_kernel, w, x, ids, try plan(g, ids, d.r, d.experts)) };
}

/// What `close` multiplies, BF16 `[R, k + n]`: the routed sum of the latent rows `x` and the shared expert's inner numbers from the product
/// `beside`. Up to `decode_rows` rows, but for the vector kernels' few, a row's words do not hang on how many are read with it.
pub fn joined(g: *Graph, w: *const Weights, x: Array, beside: Array, to: Route, apart: bool) !?Array {
    const d = shapeOf(w, x).?;
    const p = (try partsOfRows(g, w, d, x, to, apart)) orelse return null;
    return try summed(g, .{ d.k, d.n }, p, to.weights, beside, p.place orelse to.ids);
}

/// The rows' sum launch: `widths[0]` latent numbers a row and `widths[1]` of the shared expert's behind them. `weights`, `beside` and `at` hold one row
/// for each it makes, `p.parts` of a sorted call may hold more.
pub fn summed(g: *Graph, widths: [2]c_int, p: Parts, weights: Array, beside: Array, at: Array) !Array {
    const r = kit.mlx_ops.shape(beside)[0];
    const width = widths[0] + widths[1];
    const out = try l.launch(g, &sum_kernel, &.{ p.parts, weights, beside, at }, .{ .grid = .{ @divExact(width, 4), r, 1 }, .group = 32 }, &.{
        .{ "N", widths[0] }, .{ "NS", widths[1] }, .{ "TOPK", topk }, .{ "SORTED", @intFromBool(p.place != null) },
    }, 1, .{.{ &.{ r, width }, .bfloat16 }});
    return out[0];
}

/// `joined` of all rows of `besides`, which stand in turn in `x` and `to`, with a sum launch for each. Null as `joined`, or where the rows' parts lie by
/// slot. Same words.
pub fn joinedEach(comptime n: usize, g: *Graph, w: *const Weights, x: Array, besides: [n]Array, to: Route) !?[n]Array {
    const d = shapeOf(w, x).?;
    if (d.r <= planned) return null;
    return try summedEach(n, g, .{ d.k, d.n }, (try partsOfRows(g, w, d, x, to, false)) orelse return null, besides, to);
}

/// `summed` for each of `besides`, from the parts `p` that a sorted call made of all their rows: what only the later ones need, their `beside` too, is
/// then made behind the first one's end.
pub fn summedEach(comptime n: usize, g: *Graph, widths: [2]c_int, p: Parts, besides: [n]Array, to: Route) ![n]Array {
    const place = try g.reshape(p.place.?, kit.mlx_ops.shape(to.ids));
    var out: [n]Array = undefined;
    var from: c_int = 0;
    for (besides, &out) |beside, *o| {
        const end = from + kit.mlx_ops.shape(beside)[0];
        o.* = try summed(g, widths, p, try g.sliceAxis(to.weights, 0, from, end), beside, try g.sliceAxis(place, 0, from, end));
        from = end;
    }
    std.debug.assert(from == kit.mlx_ops.shape(to.ids)[0]);
    return out;
}

/// What the experts read, one row's behind the shared expert's product: that runs beside the router then, not beside the experts' gate/up.
pub fn behindShared(g: *Graph, latent: Array, shared: Array) !Array {
    return if (kit.mlx_ops.shape(latent)[0] == 1) after(g, latent, &.{shared}) else latent;
}

/// This rank's part of the block's output before its norm, BF16 `[R, hidden]`; the ranks' parts add up to it. `h` BF16 `[R, hidden]`, `to`
/// names no expert twice in a row. `apart`: eligible for up to eight vector rows (see `vectorBatch`). Null where `refusal` names a reason.
pub fn half(g: *Graph, w: *const Weights, h: Array, to: Route, apart: bool) !?Array {
    if (refusal(g.s, w, h, to.ids, to.weights) != null) return null;
    const in = try front(g, try w.latent.times(g, h, 8), try w.shared.times(g, h, 8), to);
    const sum = (try joined(g, w, in.low, in.beside, in.to, apart)) orelse return null;
    if (try w.close.ringing(g, sum)) |y| return y;
    return try w.close.times(g, sum, 8);
}

/// What the experts' launches of a call read: the latent rows, the shared expert's inner numbers, the picks.
pub const Front = struct { low: Array, beside: Array, to: Route };

/// The latent rows wait for the shared expert's product. Whatever format the experts have.
pub fn front(g: *Graph, low: Array, beside: Array, to: Route) !Front {
    var in = try entered(g, low, beside, to);
    in.low = try behindShared(g, in.low, in.beside);
    return in;
}

/// The two products of a prompt run beside the router's last launch. MLX alone would encode the latent one behind the sort of the picks and the shared
/// one beside the experts' second product. Same words.
fn entered(g: *Graph, low: Array, beside: Array, to: Route) !Front {
    var in: [3]Array = .{ low, beside, to.ids };
    if (kit.mlx_ops.shape(low)[0] > planned) try @import("../rows.zig").together(g, &in, &.{});
    return .{ .low = in[0], .beside = in[1], .to = .{ .ids = in[2], .weights = to.weights, .twice = to.twice } };
}

/// For ranks that add the latent rows (`latent_sum.zig`): this rank's part of those, and its own and the other rank's inner numbers of the shared
/// expert, both made once that part is. `other`: the other rank's `shared`. Null as `half`.
pub fn latentHalf(g: *Graph, w: *const Weights, other: l.Packed, h: Array, to: Route, apart: bool) !?[3]Array {
    if (refusal(g.s, w, h, to.ids, to.weights) != null) return null;
    const in = try entered(g, try w.latent.times(g, h, 8), try w.shared.times(g, h, 8), to);
    const d = shapeOf(w, h).?;
    const p = (try partsOfRows(g, w, d, in.low, in.to, apart)) orelse return null;
    const part = try summed(g, .{ d.k, 0 }, p, to.weights, in.low, p.place orelse in.to.ids);
    var inner: [2]Array = .{ in.beside, try other.times(g, try after(g, h, &.{part}), 8) };
    for (&inner) |*x| x.* = try summed(g, .{ 0, d.n }, .{ .parts = part }, to.weights, x.*, in.to.ids);
    return .{ part, inner[0], inner[1] };
}
