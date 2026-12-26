//! A decoded token's router, expert choice and weighing in one launch each, with the words of the MLX ops they replace.
//! All returned handles belong to the caller's graph.
//! copied_from: mlx-serve src/plugins/glm5_next/decode_moe.zig at b41c29277 (trimmed).
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const block = @import("../fp8/block.zig");
const router = @import("router.zig");
const Array = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Config = mlx.mlx_fast_metal_kernel_config;
const Names = []const [*:0]const u8;

pub const router_source = @embedFile("kernels/router1.metal");
pub const route_source = @embedFile("kernels/route1.metal");
pub const combine_source = @embedFile("kernels/combine1.metal");
pub const router_inputs: Names = &.{ "x", "w" };
pub const route_inputs: Names = &.{ "logits", "bias", "scale" };
pub const route_outputs: Names = &.{ "ids", "weights" };
pub const combine_inputs: Names = &.{ "down", "weights" };
var router_kernel: ?Kernel = null;
var route_kernel: ?Kernel = null;
var combine_kernel: ?Kernel = null;

fn config(grid: c_int, group: c_int, rows: c_int, n: c_int, dt: mlx.mlx_dtype) !Config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ rows, n }, 2, dt));
    return c;
}

/// The F32 logits `[rows, experts]` of up to 16 rows over the transposed F32 router `wide` `[H, experts]`, each row
/// with its own GEMV's words: MLX's product of several rows rounds another way.
pub fn logits(g: *Graph, row: Array, wide: Array) !Array {
    const sh = mlx.getShape(wide);
    const rows = mlx.getShape(row)[0];
    if (!mlx.streamIsGpu(g.s) or @rem(sh[0], 128) != 0) return g.matmul(try g.astype(row, .float32), wide);
    const k = try block.kernel(&router_kernel, "glm53tp_router1", router_inputs, "out", router_source, "");
    const c = try config(sh[1] * 32, 32, rows, sh[1], .float32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WIDTH", sh[0]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", mlx.mlx_array_dtype(row)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERTS", sh[1]));
    // Undo the loader's transpose view so MLX sees the contiguous expert rows.
    return g.adopt(try block.applyKernel(k, c, &.{ row, try g.transpose(wide, &.{ 1, 0 }) }, g.s));
}

/// The `k` experts of one row's logits `[1, experts]` and their weights.
pub fn choose(g: *Graph, x: Array, bias: Array, k: c_int, scale: f32) !router.Result {
    if (!mlx.streamIsGpu(g.s)) return router.choose(g, x, bias, k, scale);
    const kern = route_kernel orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(route_inputs.ptr, route_inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(route_outputs.ptr, route_outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const made = mlx.mlx_fast_metal_kernel_new("glm53tp_route1", iv, ov, route_source, "", true, false);
        if (made.ctx == null) return error.MetalKernelCompileFailed;
        route_kernel = made;
        break :blk made;
    };
    const c = try config(32, 32, 1, k, .uint32);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ 1, k }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERTS", mlx.getShape(x)[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", k));
    const ins = mlx.mlx_vector_array_new_data(&.{ x, bias, try g.scalar(scale, .float32) }, 3);
    defer _ = mlx.mlx_vector_array_free(ins);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, ins, c, g.s));
    return .{ .ids = try g.call(mlx.mlx_vector_array_get, .{ outs, 0 }), .weights = try g.call(mlx.mlx_vector_array_get, .{ outs, 1 }) };
}

pub fn combineOps(g: *Graph, full: Array, weights: Array) !Array {
    const k = mlx.getShape(weights)[1];
    const down = try g.astype(full, .bfloat16);
    const slots = try g.astype(try g.sliceAxis(down, 0, 0, k), .float32);
    const total = try g.astype(try g.sum(try g.mul(slots, try g.reshape(weights, &.{ k, 1 })), 0, true), .bfloat16);
    return g.add(total, try g.sliceAxis(down, 0, k, k + 1));
}

/// One row `[1, D]` of its joined F32 slots and shared expert `[k + 1, D]`. Each slot is rounded to BF16 before it is
/// weighed, and the weighed sum before the shared expert is added, as the whole model does.
pub fn combine(g: *Graph, full: Array, weights: Array) !Array {
    const n = mlx.getShape(full)[1];
    if (!mlx.streamIsGpu(g.s)) return combineOps(g, full, weights);
    const grid = @divExact(n, 4);
    const k = try block.kernel(&combine_kernel, "glm53tp_combine1", combine_inputs, "out", combine_source, "");
    const c = try config(grid, @min(grid, 128), 1, n, .bfloat16);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", mlx.getShape(weights)[1]));
    return g.adopt(try block.applyKernel(k, c, &.{ full, weights }, g.s));
}
