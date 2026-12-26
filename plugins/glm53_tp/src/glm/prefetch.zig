//! Reads the start of the next KDA layer's input projection while a decoded token's expert sum is on the wire.
//! copied_from: mlx-serve src/plugins/glm5_next/prefetch.zig at b41c29277 (trimmed).
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const block = @import("../fp8/block.zig");
const Array = mlx.mlx_array;

pub const source = @embedFile("kernels/prefetch.metal");
pub const inputs: []const [*:0]const u8 = &.{ "weight", "producer" };
pub const outputs: []const [*:0]const u8 = &.{"checksum"};
var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// How much of the projection one read touches, in the launch's groups of 64 KiB.
const max_groups = 384;

pub fn groups(bytes: usize) c_int {
    return @intCast(@min(max_groups, bytes >> 16));
}

/// A checksum of the first `n` groups of `w`. `producer` orders the read after the launch that makes it.
pub fn read(s: mlx.mlx_stream, w: Array, producer: Array, n: c_int) !Array {
    const k = kernel orelse blk: {
        const iv = mlx.mlx_vector_string_new_data(inputs.ptr, inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outputs.ptr, outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        // The loader transposes the matrix as a view: forcing row contiguity would copy the whole projection.
        const made = mlx.mlx_fast_metal_kernel_new("glm53tp_kda_prefetch", iv, ov, source, "", false, false);
        if (made.ctx == null) return error.MetalKernelCompileFailed;
        kernel = made;
        break :blk made;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{n}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n * 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    return block.applyKernel(k, cfg, &.{ w, producer }, s);
}

test "glm53_tp: a prefetch reads whole 64 KiB groups, 24 MiB at most" {
    try std.testing.expectEqual(max_groups, groups(96 << 20));
    try std.testing.expectEqual(1, groups(98304));
    try std.testing.expectEqual(0, groups(65535));
}
