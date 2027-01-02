//! A KDA layer over a prompt's rows on the GPU the pair is built for: each threadgroup of the recurrence keeps to one
//! head, two to a core, and the gated norm takes four rows a group. Its bytes are the kit's own forward's
//! (`kda_hybrid.kda`), which serves every other GPU and every narrow call.
//! copied_from: mlx-serve src/sdk/bases/kda_hybrid/kda.zig, src/sdk/blocks/kda/recurrence.zig and
//! src/sdk/blocks/gdn/decode_fused.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const fused = kit.blocks.gdn.decode_fused;
const sigmoidTable = kit.blocks.mlp.fused_activations.sigmoidTableFor;
const block = @import("../fp8/block.zig");

const Array = mlx.mlx_array;
/// Key and value width of a head.
const width: c_int = 128;

/// The recurrence's launch: threadgroups, and the value rows of the widest.
pub const Plan = struct { groups: c_int, rows: c_int };

/// Two groups a core for a rank's 32 heads on 80 cores, or null: a group must not cross heads.
pub fn planFor(heads: u32, cores: u32) ?Plan {
    return if (heads == 32 and cores == 80) .{ .groups = 160, .rows = 26 } else null;
}

/// `planFor` this GPU, where Metal launches it.
pub fn planOn(heads: u32, s: mlx.mlx_stream) !?Plan {
    const plan = planFor(heads, kit.system.gpuCoreCount()) orelse return null;
    return if (try launches(heads, plan, s)) plan else null;
}

/// Metal caps a kernel's threads by its register use, and MLX reports that only at evaluation: one empty launch asks.
fn launches(heads: u32, plan: Plan, s: mlx.mlx_stream) !bool {
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const h: c_int = @intCast(heads);
    const q = try g.zeros(&.{ 1, 1, h, width }, .bfloat16);
    const out = try recur(&g, .{
        .q = q,
        .k = q,
        .v = q,
        .a = try g.reshape(q, &.{ 1, 1, h * width }),
        .beta = try g.zeros(&.{ 1, 1, h }, .bfloat16),
        .decay = try g.zeros(&.{h}, .float32),
        .bias = try g.zeros(&.{h * width}, .float32),
        .state = try g.zeros(&.{ 1, h, width, width }, .float32),
    }, -8, plan);
    kit.mlx_ops.evalMany(&out) catch |e| {
        if (e == error.MlxError and mlx.takeErrorIf("Thread group size")) return false;
        return e;
    };
    return true;
}

pub const recur_source = @embedFile("kernels/kda_percore.metal");
pub const recur_inputs: []const [*:0]const u8 = &.{ "q", "k", "v", "a", "beta", "A_log", "dt_bias", "lower_bound", "state_in", "T" };
pub const recur_outputs: []const [*:0]const u8 = &.{ "y", "state_out" };
var recur_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gate_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const In = struct { q: Array, k: Array, v: Array, a: Array, beta: Array, decay: Array, bias: Array, state: Array };

/// The rows' outputs `[1, S, H, 128]` and the state after them, both the graph's.
pub fn recur(g: *Graph, in: In, lower_bound: f32, plan: Plan) ![2]Array {
    const sh = mlx.getShape(in.q);
    if (sh.len != 4 or sh[0] != 1 or sh[3] != width or @rem(plan.groups, sh[2]) != 0) return error.GlmKdaShape;
    const kernel = recur_kernel orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(recur_inputs.ptr, recur_inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(recur_outputs.ptr, recur_outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("glm53tp_kda_percore", iv, ov, recur_source, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        recur_kernel = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(in.q);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, sh[2], width, width }, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, plan.rows * 8 * plan.groups, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, plan.rows * 8, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "InT", dt));
    inline for (.{ .{ "Dk", width }, .{ "Dv", width }, .{ "H", sh[2] }, .{ "NTG", plan.groups }, .{ "MR", plan.rows }, .{ "SLOTS", 1 } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    const inputs = [_]Array{
        in.q,     in.k,                                      in.v,    in.a,
        in.beta,  in.decay,                                  in.bias, try g.fromSlice(f32, &.{lower_bound}, &.{1}),
        in.state, try g.adopt(mlx.mlx_array_new_int(sh[1])),
    };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, g.s));
    var out: [2]Array = undefined;
    for (&out, 0..) |*o, i| {
        var v = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&v, ov, i));
        o.* = try g.adopt(v);
    }
    return out;
}

/// `rms_norm(y) * sigmoid(z)` as rows `[1, S, H * 128]`: the kit's kernel, four rows a threadgroup.
pub fn normGate(g: *Graph, y: Array, z: Array, norm: Array, eps: f32) !Array {
    const sh = mlx.getShape(y);
    const heads = sh[2];
    const kernel = try block.kernel(&gate_kernel, "glm53tp_kda_normgate", &.{ "y", "z", "norm_w", "eps", "sigtab" }, "out", kit.mlx_kernels.source("kernels/gdn/gdn_normgate.metal"), "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const dt = mlx.mlx_array_dtype(y);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, sh[1], heads * width }, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, sh[1], heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 4, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{ .{ "HV", heads }, .{ "DV", width }, .{ "ZSTRIDE", heads * width }, .{ "ZOFF", 0 }, .{ "TAB", 1 }, .{ "SWISH", 0 } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    return g.adopt(try block.applyKernel(kernel, cfg, &.{ y, z, norm, try g.adopt(mlx.mlx_array_new_float(eps)), try sigmoidTable(g.s, dt) }, g.s));
}

/// The layer's part of a prompt span `x` `[1, S, H]`, S over 16, on slot 0's state; null where a kernel declines,
/// before any state is written.
pub fn span(m: *const trunk.Model, sl: Slots, layer: u32, la: *const trunk.Kda, x: Array, plan: Plan) !?Array {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    const out = (try prompt(&g, m, la, x, .{ .conv = sl.state(0, layer, .conv), .ssm = sl.state(0, layer, .ssm) }, plan)) orelse return null;
    try sl.setState(0, layer, .conv, out.after.conv);
    try sl.setState(0, layer, .ssm, out.after.ssm);
    return g.escape(out.y);
}

/// The last three rows' projections and the recurrence's matrices; null before a slot's first row.
const State = struct { conv: Array = .{}, ssm: Array = .{} };

fn prompt(g: *Graph, m: *const trunk.Model, la: *const trunk.Kda, x: Array, before: State, plan: Plan) !?struct { y: Array, after: State } {
    const c = m.c;
    const heads: c_int = @intCast(c.linear_num_value_heads);
    const channels = 3 * heads * width;
    const qkv = try g.adopt(try m.mm(&la.qkv, x));
    const z = try g.adopt(try m.mm(&la.z2, try g.adopt(try m.mm(&la.z, x))));
    const a = try g.adopt(try m.mm(&la.a2, try g.adopt(try m.mm(&la.a, x))));
    const dt = mlx.mlx_array_dtype(qkv);
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(width));
    const pre = (try fused.gdnPreworkFused(g.s, .{
        .qkv = qkv,
        .qkv_off = 0,
        .qkv_stride = channels,
        .b = try g.adopt(try m.mm(&la.b, x)),
        .b_off = 0,
        .b_stride = heads,
        .a = a,
        .a_off = 0,
        .a_stride = heads * width,
        .A_log = la.A_log,
        .dt_bias = la.dt_bias,
        .conv_state = if (before.conv.ctx != null) before.conv else try g.zeros(&.{ 1, 3, channels }, dt),
        .conv_w = la.conv_w,
        .q_scale = try g.scalar(inv, dt),
        .k_scale = try g.scalar(@sqrt(inv), dt),
        // The release's q/k norm adds 1e-6 to the sum of squares, not to their mean.
        .qk_eps = 1e-6 * inv,
        .hk = heads,
        .hv = heads,
        .dk = width,
        .dv = width,
        .seq = mlx.getShape(x)[1],
        .gate = false,
        .g_dtype = .float32,
    })) orelse return null;
    for ([_]Array{ pre.q, pre.k, pre.v, pre.g, pre.beta, pre.conv_state }) |v| _ = try g.adopt(v);
    const rows, const ssm = try recur(g, .{
        .q = pre.q,
        .k = pre.k,
        .v = pre.v,
        .a = a,
        .beta = pre.beta,
        .decay = la.a_log_h,
        .bias = la.dt_f32,
        .state = if (before.ssm.ctx != null) before.ssm else try g.zeros(&.{ 1, heads, width, width }, .float32),
    }, c.kda_gate_lower_bound, plan);
    const y = try g.adopt(try m.mm(&la.out, try normGate(g, rows, z, la.norm_w, c.rms_norm_eps)));
    return .{ .y = y, .after = .{ .conv = pre.conv_state, .ssm = ssm } };
}

// ── tests ──

const testing = std.testing;

test "glm53_tp: only a rank's 32 heads on 80 cores take the one-head groups" {
    try testing.expectEqual(Plan{ .groups = 160, .rows = 26 }, planFor(32, 80).?);
    try testing.expectEqual(null, planFor(64, 80));
    try testing.expectEqual(null, planFor(32, 40));
}

test "glm53_tp: a KDA prompt in one-head groups keeps the bytes of the kit's forward, cold and carried" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const heads = 32;
    const hidden = 256;
    const channels = heads * width;
    const plan = planFor(heads, 80).?;
    // Where the kit's per-core kernel does not serve, its composed forward rounds elsewhere.
    if (!kit.blocks.kda.recurrence.serves(s, heads, heads, width, width, .bfloat16, .float32) or !try launches(heads, plan, s)) return error.SkipZigTest;
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const noise = struct {
        fn make(graph: *Graph, seed: u64, shape: []const c_int, dt: mlx.mlx_dtype, center: f32, scale: f32) !Array {
            const key = try graph.call(mlx.mlx_random_key, .{seed});
            return graph.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, dt, center, scale, key });
        }
    }.make;
    const decay = try noise(&g, 1, &.{heads}, .float32, 0, 0.1);
    // Slow decay, so the state still holds the first rows at the last.
    const bias = try noise(&g, 2, &.{channels}, .float32, -6, 0.8);
    const la: trunk.Kda = .{
        .qkv = .{ .w = try noise(&g, 3, &.{ hidden, 3 * channels }, .bfloat16, 0, 0.06) },
        .z = .{ .w = try noise(&g, 4, &.{ hidden, width }, .bfloat16, 0, 0.06) },
        .a = .{ .w = try noise(&g, 5, &.{ hidden, width }, .bfloat16, 0, 0.06) },
        .b = .{ .w = try noise(&g, 6, &.{ hidden, heads }, .bfloat16, 0, 0.06) },
        .z2 = .{ .w = try noise(&g, 7, &.{ width, channels }, .bfloat16, 0, 0.08) },
        .a2 = .{ .w = try noise(&g, 8, &.{ width, channels }, .bfloat16, 0, 0.02) },
        .out = .{ .w = try noise(&g, 9, &.{ channels, hidden }, .bfloat16, 0, 0.02) },
        .conv_w = try noise(&g, 10, &.{ 3 * channels, 4, 1 }, .bfloat16, 0, 0.4),
        .A_log = try g.reshape(try g.broadcast(try g.reshape(decay, &.{ heads, 1 }), &.{ heads, width }), &.{channels}),
        .a_log_h = decay,
        .dt_bias = bias,
        .dt_f32 = bias,
        .norm_w = try noise(&g, 11, &.{width}, .bfloat16, 1, 0.1),
    };
    var c: @import("../../config.zig").Config = .{};
    c.model_type = "glm5_next";
    c.linear_num_key_heads = heads;
    c.linear_num_value_heads = heads;
    c.linear_key_head_dim = width;
    c.linear_value_head_dim = width;
    c.linear_conv_kernel_dim = 4;
    c.kda_gate_lower_bound = -8;
    c.rms_norm_eps = 1e-5;
    var m: trunk.Model = .{ .c = &c, .s = s, .caps = .{}, .embed = .{}, .head = .{}, .final_norm = .{} };
    defer for ([_]Array{ m.kda.q_scale, m.kda.k_scale, m.kda.ones, m.kda.eps }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_]c_int{ 17, 35, 2047, 4096 }) |rows| {
        var entry: kit.bases.kda_hybrid.kda.Entry = .{};
        defer entry.deinit();
        var state: State = .{};
        for (0..2) |chunk| {
            const x = try noise(&g, 12 + chunk, &.{ 1, rows, hidden }, .bfloat16, 0, 1);
            const want = try g.adopt(try kit.bases.kda_hybrid.kda.forward(&m, x, &la, &entry, 1, rows, true, false));
            const got = (try prompt(&g, &m, &la, x, state, plan)) orelse return error.KernelDeclined;
            state = got.after;
            try kit.mlx_ops.expectBitEqual(got.y, want);
            try kit.mlx_ops.expectBitEqual(state.conv, entry.conv_state);
            try kit.mlx_ops.expectBitEqual(state.ssm, entry.ssm_state);
        }
    }
}
