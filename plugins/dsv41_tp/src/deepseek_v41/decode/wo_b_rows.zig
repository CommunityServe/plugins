//! wo_b of 2 to 6 rows on vectors, 32 outputs a threadgroup: each row the sum of the kit's one-row kernel, which a lone row's step takes, in its
//! order. The weights are read and decoded once for all rows, the rows by 16 bytes a load.
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");
const narrow = @import("../narrow.zig");
const qmv = kit.blocks.qmm.mxfp8_qmv;

const A = mlx.mlx_array;
/// Outputs a threadgroup, each a simdgroup's.
const per = 32;

pub const INS = [_][*:0]const u8{ "x", "w_q", "scales" };
pub const SOURCE = blk: {
    @setEvalBranchQuota(1_000_000);
    const text: [:0]const u8 = kit.mlx_kernels.source("kernels/qmm/mxfp8_qmv.metal") ++ "";
    break :blk dsv41.patched(text,
        \\    const device T* xr = x + (size_t)m * K + k;
        \\    float d = 0.0f;
        \\    for (int i = 0; i < 16; ++i) d += float(xr[i]) * wv[i];
    ,
        \\    const device uint4* xr = (const device uint4*)(x + (size_t)m * K + k);
        \\    const uint4 xs[2] = {xr[0], xr[1]};
        \\    float d = 0.0f;
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 8; ++i) {
        \\      const vec<T, 2> a = as_type<vec<T, 2>>(xs[i / 4][i % 4]);
        \\      d += float(a.x) * wv[2 * i];
        \\      d += float(a.y) * wv[2 * i + 1];
        \\    }
    );
};

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_wo_b_rows", &INS, &.{"y"}, SOURCE, qmv.HEADER);
}

/// `l` applied to `x` `[2..6, K]`. Null for other shapes and formats, outputs that are not whole groups, or a GPU this was not written for.
pub fn apply(sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, l: *const dsv41.Lin, x: A) !?A {
    const g = kit.mlx_device.deviceGeneration();
    if (!mlx.streamIsGpu(sc.s) or g.gen != 17 or g.phone) return null;
    if (l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32 or l.b.ctx != null or l.s.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(l.w) != .uint32 or mlx.mlx_array_dtype(l.s) != .uint8) return null;
    const ws = mlx.getShape(l.w);
    const xs = mlx.getShape(x);
    if (ws.len != 2 or xs.len != 2 or @rem(ws[0], per) != 0) return null;
    const n = ws[0];
    const k = ws[1] * 4;
    if (xs[0] < narrow.least or xs[0] > narrow.most or xs[1] != k or @rem(k, 32) != 0 or !std.mem.eql(c_int, mlx.getShape(l.s), &.{ n, @divTrunc(k, 32) })) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ xs[0], n }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, n, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, per, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    inline for (.{ .{ "K", k }, .{ "N", n }, .{ "M", xs[0] } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], t[1]));
    const iv = mlx.mlx_vector_array_new_data(&[_]A{ x, l.w, l.s }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}
