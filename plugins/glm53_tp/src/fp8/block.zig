//! What every FP8 kernel here shares: the grid check over a weight's arrays, the E4M3 decoders and one kernel call.
//! copied_from: mlx-serve src/sdk/quant/fp8_block128.zig and src/sdk/quant/fp8_block128_claim.zig at 467a3883e (trimmed).

const kit = @import("mlx_serve");
const mlx = kit.mlx;
const plan = @import("plan.zig");

pub const header = kit.mlx_kernels.source("kernels/common/fp4_scale.metal") ++ kit.mlx_kernels.source("kernels/linear/fp8_block128_header.metal");

/// Dynamic E4M3 uses whole 128 x 128 tiles on either a projection or a bank.
pub fn grid128(w: mlx.mlx_array, sc: mlx.mlx_array) ?plan.Grid {
    if (w.ctx == null or sc.ctx == null) return null;
    if (mlx.mlx_array_dtype(w) != .uint8 or mlx.mlx_array_dtype(sc) != .float32) return null;
    return plan.Grid.of(mlx.getShape(w), mlx.getShape(sc));
}

pub fn kernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, out: [*:0]const u8, source: [*:0]const u8, prefix: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const outs = [_][*:0]const u8{out};
    const out_vec = mlx.mlx_vector_string_new_data(&outs, 1);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, prefix, true, false);
    if (k.ctx == null) return error.Fp8Block128Kernel;
    slot.* = k;
    return k;
}

pub fn applyKernel(k: mlx.mlx_fast_metal_kernel, c: mlx.mlx_fast_metal_kernel_config, ins: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const in_vec = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, c, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}
