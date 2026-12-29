//! The feed-forward block of a call's rows on one rank: routed experts in the latent space, each read once for all the rows that picked it,
//! and the shared expert beside them. One product ends the block, so the ranks add one array. `refusal` names what is not served.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const after = @import("../rows.zig").after;
const forms = @import("../forms.zig");

const Array = l.Array;
const Graph = l.Graph;
const nax_header = kit.blocks.qmm.lane_qmm.HEADER;

pub const max_rows = @import("attn.zig").max_rows;
/// Up to so many rows a plan keeps the picks in the threadgroup's memory, and every number of bits has kernels.
pub const decode_rows = 192;
/// Calls of up to so many rows go through a plan, a prompt's too: `decode_rows`, or up to 384. More go through the kit's sorted gathers, whose
/// tiles share a read among more slots of an expert than a pass here takes.
pub const round_plan_rows = 384;
/// What `half` goes by. Only a test moves it.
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
    const counter = try routeCounter(g);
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

/// Rows of a `routeRows`.
pub const route_rows = 8;

/// The threadgroups of each row count themselves in here, so each launch needs its own. Under 8 numbers MLX would hand them over by value.
fn routeCounter(g: *Graph) !Array {
    return g.fromSlice(u32, &@as([route_rows]u32, @splat(0)), &.{route_rows});
}

/// `routeRow` for 2 to 8 rows `x` BF16 `[R, D]`, all in one launch. Each row has the words it has alone. Null where it does not serve the call.
pub fn routeRows(g: *Graph, router: Array, x: Array, bias: Array, scale: f32) !?Route {
    const r = kit.mlx_ops.shape(x)[0];
    if (r < 2 or r > route_rows or !routes(g, router, x, bias, r)) return null;
    const sh = kit.mlx_ops.shape(router);
    const picks: [2]c_int = .{ r, topk };
    const out = try l.launch(g, &rows_route_kernel, &.{ x, router, bias, try routeCounter(g), try g.fromSlice(f32, &.{scale}, &.{1}) }, .{ .grid = .{ sh[0] * 16, r, 1 }, .group = 128 }, &.{ .{ "E", sh[0] }, .{ "D", sh[1] } }, 4, .{
        .{ &picks, .uint32 }, .{ &picks, .float32 }, .{ &picks, .uint32 }, .{ &.{ r, sh[0] }, .float32 },
    });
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
    const act = (try moe.gather_qmv_rows.gatherQmvGateUpRowsScaled(g.s, x, gate[0], gate[1], gate[2], up[0], up[1], up[2], twice orelse try g.add(ids, ids), bits, group, .affine, .{ .clamp = @intFromFloat(w.limit) })) orelse return null;
    if (d.r == 1 and down_row_ready and downRowTakes(g, w, d)) return try downRow(g, w, d, try g.adopt(act), try g.reshape(ids, &.{topk}));
    const parts = (try moe.gather_qmv.gatherQmv(g.s, try g.adopt(act), w.down.w, w.down.scales, w.down.biases, try g.reshape(ids, &.{d.r * topk}), bits, group, .affine, true)) orelse return null;
    return try g.adopt(parts);
}

/// One row's second product: the kit's text for a bank with a row for each expert, with the lengths as constants, and each lane's words asked for
/// before the first is used. Same words. It is edited while this compiles, so a change of the kit's comes along or stops the build.
pub var down_row_kernel: l.Kernel = .{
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
    return (try l.launch(g, &down_row_kernel, &.{ act, w.down.w, w.down.scales, w.down.biases, ids }, .{ .grid = .{ 32, d.k, topk }, .group = 32, .tall = 8 }, &.{
        .{ "GS", l.Packed.group }, .{ "BITS", w.bits }, .{ "ACT2", 0 }, .{ "INNER", d.n }, .{ "OUTER", d.k },
    }, 1, .{.{ &.{ topk, d.k }, .bfloat16 }}))[0];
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

fn partsOfRows(g: *Graph, w: *const Weights, d: Shape, x: Array, to: Route, apart: bool) !?Parts {
    const ids = to.ids;
    if (d.r > decode_rows and (d.r > planned or !planFits(d.r, d.experts))) return sorted(g, w, d, x, ids);
    const near = !apart and d.r == vector_rows + 1 and forms.takes(.near, @intCast(d.r));
    if (near) forms.ran(.nears, @intCast(d.r));
    if (near or d.r <= @as(c_int, if (apart) vector_requests else vector_rows)) if (try vectors(g, w, x, ids, to.twice)) |parts| return .{ .parts = parts };
    return .{ .parts = try passes(g, &expert_kernel, w, x, ids, try plan(g, ids, d.r, d.experts)) };
}

/// What `close` multiplies, BF16 `[R, k + n]`: the routed sum of the latent rows `x` and the shared expert's inner numbers from the product
/// `beside`. Up to `decode_rows` rows, but for the vector kernels' few, a row's words do not hang on how many are read with it.
pub fn joined(g: *Graph, w: *const Weights, x: Array, beside: Array, to: Route, apart: bool) !?Array {
    const d = shapeOf(w, x).?;
    const p = (try partsOfRows(g, w, d, x, to, apart)) orelse return null;
    const out = try l.launch(g, &sum_kernel, &.{ p.parts, to.weights, beside, p.place orelse to.ids }, .{ .grid = .{ @divExact(d.k + d.n, 4), d.r, 1 }, .group = 32 }, &.{
        .{ "N", d.k }, .{ "NS", d.n }, .{ "TOPK", topk }, .{ "SORTED", @intFromBool(p.place != null) },
    }, 1, .{.{ &.{ d.r, d.k + d.n }, .bfloat16 }});
    return out[0];
}

/// What the experts read, one row's behind the shared expert's product: that runs beside the router then, not beside the experts' gate/up.
pub fn behindShared(g: *Graph, latent: Array, shared: Array) !Array {
    return if (kit.mlx_ops.shape(latent)[0] == 1) after(g, latent, &.{shared}) else latent;
}

/// This rank's part of the block's output before its norm, BF16 `[R, hidden]`; the ranks' parts add up to it. `h` BF16 `[R, hidden]`, `to`
/// names no expert twice in a row. `apart`: each row is another request's. Null where `refusal` names a reason.
pub fn half(g: *Graph, w: *const Weights, h: Array, to: Route, apart: bool) !?Array {
    if (refusal(g.s, w, h, to.ids, to.weights) != null) return null;
    const beside = try w.shared.times(g, h, 8);
    const sum = (try joined(g, w, try behindShared(g, try w.latent.times(g, h, 8), beside), beside, to, apart)) orelse return null;
    if (try w.close.ringing(g, sum)) |y| return y;
    return try w.close.times(g, sum, 8);
}
