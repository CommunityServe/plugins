//! One token's routed slots, weighed, with the shared expert: this rank's part of a prompt's feed-forward sum.
//! copied_from: mlx-serve src/plugins/glm5_next/moe_fused.zig at b41c29277 (trimmed).
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const block = @import("../fp8/block.zig");
const Array = mlx.mlx_array;

pub const source = @embedFile("kernels/combine.metal");
pub const inputs: []const [*:0]const u8 = &.{ "down", "weights", "shared" };
var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `down` `[rows * top, D]` by `weights` `[rows, top]`, plus `shared` `[rows, D]`: all F32, rounded once to `dt`.
pub fn launch(s: mlx.mlx_stream, down: Array, weights: Array, shared: Array, dt: mlx.mlx_dtype) !Array {
    const sh = mlx.getShape(shared);
    const ws = mlx.getShape(weights);
    const ds = mlx.getShape(down);
    if (!mlx.streamIsGpu(s) or sh.len != 2 or ws.len != 2 or ds.len != 2 or
        sh[0] != ws[0] or sh[0] < 2 or ws[1] < 1 or ws[1] > 8 or @rem(sh[1], 4) != 0 or
        ds[0] != sh[0] * ws[1] or ds[1] != sh[1] or (dt != .float32 and dt != .bfloat16)) return error.InvalidFp8Combine;
    for ([_]Array{ down, weights, shared }) |v| if (mlx.mlx_array_dtype(v) != .float32) return error.InvalidFp8Combine;
    const k = try block.kernel(&kernel, "glm53tp_fp8_combine", inputs, "out", source, "");
    const c = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(sh[1], 4), sh[0], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @min(128, @divExact(sh[1], 4)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP", ws[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
    return block.applyKernel(k, c, &.{ down, weights, shared }, s);
}
