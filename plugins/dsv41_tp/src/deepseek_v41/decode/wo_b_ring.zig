//! A lone row's wo_b with 32 outputs a threadgroup in place of the kit's four. The launch rings for the CPU itself (inside.zig), and every group
//! counts itself in there: 160 of them in place of 1,280. Each output is the kit's sum in the kit's order.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");
const inside = @import("../inside.zig");
const qmv = kit.blocks.qmm.mxfp8_qmv;

const A = mlx.mlx_array;
/// Outputs a threadgroup, each a simdgroup's: the most threads a group can have.
pub const per = 32;

pub const INS = [_][*:0]const u8{ "x", "w_q", "scales" };
/// The kit's ringing text up to where a group collects its values.
pub const SOURCE = blk: {
    @setEvalBranchQuota(1_000_000);
    const at = std.mem.indexOf(u8, qmv.RING_SOURCE, "threadgroup T four[4];").?;
    break :blk qmv.RING_SOURCE[0..at] ++ @embedFile("../kernels/wo_b_ring32.metal");
};

pub fn build() !mlx.mlx_fast_metal_kernel {
    return inside.build("dsv41tp_dec_wo_b_ring32", &INS, &.{"y"}, SOURCE, qmv.HEADER, .{ .rings = &.{"y"} });
}

/// `l` applied to `x` `[1, K]`, with the words of `qmv.linear`. Null where that one is to run: outputs that are not whole groups, or a
/// GPU this was not timed on.
pub fn apply(sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, l: *const dsv41.Lin, x: A) !?A {
    const g = kit.mlx_device.deviceGeneration();
    if (!mlx.streamIsGpu(sc.s) or g.gen != 17 or g.phone or kit.blocks.fence_inside.counts() == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return null;
    const ws = mlx.getShape(l.w);
    if (ws.len != 2 or @rem(ws[0], per) != 0) return null;
    const n = ws[0];
    const k = ws[1] * 4;
    if (!std.mem.eql(c_int, mlx.getShape(x), &.{ 1, k }) or !std.mem.eql(c_int, mlx.getShape(l.s), &.{ n, @divTrunc(k, 32) }) or @rem(k, 32) != 0) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, n, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, per, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    inline for (.{ .{ "K", k }, .{ "N", n }, .{ "M", 1 } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], t[1]));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, l.w, l.s }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}
