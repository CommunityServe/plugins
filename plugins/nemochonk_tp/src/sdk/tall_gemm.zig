//! The kit's int8 GEMM (`blocks.dit.w8a8`) on 128-row tiles at every width: a prompt chunk of up to 2048 rows is
//! faster there than on the 64-row tiles `w8a8.promptGemm` takes.
const mlx = @import("mlx_serve").mlx;
const w8a8 = @import("mlx_serve").blocks.dit.w8a8;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const kernels = @import("../kernels.zig");

const BM = 128;
const BN = 64;

var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `act @ w^T` in BF16, `[M, N]`.
pub fn gemm(sc: *Scope, act: w8a8.Act, w: *const w8a8.Weight) !mlx.mlx_array {
    if (kernel == null) kernel = try kernels.compileKernelEx("nemochonk_tall_gemm", &.{ "xq", "wq", "xs", "ws" }, &.{"y"}, w8a8.GEMM_BODY ++ w8a8.EPI_PLAIN, w8a8.HEADER, true);
    const m = mlx.getShape(act.xq)[0];
    const grid = [3]c_int{ @divTrunc(w.n + BN - 1, BN) * 128, @divTrunc(m + BM - 1, BM), 1 };
    const cfg = try kernels.newCfg(&.{ .{ .name = "BM", .v = BM }, .{ .name = "BN", .v = BN } }, &.{.{ .shape = &.{ m, w.n }, .dt = .bfloat16 }}, grid, .{ 128, 1, 1 }, null);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "GROUPED", false));
    var y: [1]mlx.mlx_array = undefined;
    try kernels.run(sc, kernel.?, cfg, &.{ act.xq, w.wq, act.xs, w.ws }, &y);
    return y[0];
}
