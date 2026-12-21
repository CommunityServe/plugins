//! The 32-column GEMM on the matrix units (`gemm_n32.metal`): y [L, 32] = x [L, K] . w [32, K]^T, bf16 operands, the
//! sums in f32 (16 partials a column added as a tree), rounded once to `out`. Shaped for 32 heads (deepseek_v41's
//! indexer head weights over a prompt pass); K a multiple of 256, any L. Moved from mlx-serve's
//! deepseek_v41.idxHeadWeights unchanged but for K, a template argument there 5,120 compiled in.
//!
//! Imports from the consumer's `sdk`: `mlx`.

const std = @import("std");
const sdk = @import("../sdk.zig");
const mlx = sdk.mlx;

const A = mlx.mlx_array;

/// The tensor ops' header (Metal Performance Primitives), and the kernel.
pub const HEADER = @embedFile("../w8a8/mpp_tensor_ops.metal");
pub const SOURCE = @embedFile("gemm_n32.metal");
/// The columns the kernel's layout serves, and the K step it needs (8 simdgroups x 32).
pub const n: c_int = 32;
pub const k_step: c_int = 256;

var kernel: ?mlx.mlx_fast_metal_kernel = null;

/// y [L, 32] in `out` (bf16, f16 or f32) for bf16 `x` [L, K] and `w` [32, K]; null where it declines (another dtype or
/// shape, K not a multiple of 256). Lazy; the caller frees y.
pub fn gemmN32(x: A, w: A, out: mlx.mlx_dtype, s: mlx.mlx_stream) !?A {
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    if (out != .bfloat16 and out != .float16 and out != .float32) return null;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(x);
    if (ws.len != 2 or xs.len != 2 or ws[0] != n or ws[1] != xs[1] or xs[0] < 1 or @rem(xs[1], k_step) != 0) return null;
    if (kernel == null) {
        const ins = [_][*:0]const u8{ "x", "w" };
        const outs = [_][*:0]const u8{"y"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("tnx_gemm_n32", iv, ov, SOURCE, HEADER, true, false);
        if (k.ctx == null) return error.TurboNaxKernelRefused;
        kernel = k;
    }
    const L = xs[0];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ L, n }, 2, out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, @divTrunc(L + 15, 16), 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", out));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KD", xs[1]));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, w }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel.?, iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return y;
}
