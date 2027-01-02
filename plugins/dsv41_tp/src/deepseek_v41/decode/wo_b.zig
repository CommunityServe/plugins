//! The Flash tensor pair's MXFP8 wo_b over six rows, with MLX's own words at that count: MLX uses fp_qmv_nax there, whose
//! eight K partials differ from the one-row qmv_twin.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/rows_twin.zig at 60ae12c3 (trimmed to one tile).
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");
const ggemm = @import("../prompt/gate_gemm.zig");
const steel = @import("mlx_steel_sources");
const qmv = @import("qmv_twin.zig");

const A = mlx.mlx_array;
const header = ggemm.sentinel(ggemm.inlined(&.{ steel.defines, steel.type_traits, steel.integral_constant, steel.nax }) ++ "using namespace mlx::steel;\n" ++ qmv.helpers ++ "\n" ++ @embedFile("../kernels/wo_b_header.metal") ++ "\n#define kernel kernel, max_total_threads_per_threadgroup(256)\n");
const source = @embedFile("../kernels/wo_b.metal");

pub const rows = 6;
pub const inputs = 4096;
pub const outputs = 5120;

fn packedMatrix(x: A, dtype: mlx.mlx_dtype, cols: usize) bool {
    if (x.ctx == null or mlx.mlx_array_dtype(x) != dtype) return false;
    const shape = mlx.getShape(x);
    if (shape.len != 2 or shape[0] != outputs or shape[1] != cols) return false;
    const strides = mlx.arrayStridesIfAvailable(x) orelse return false;
    return strides[0] == cols and strides[1] == 1;
}

pub fn serves(l: *const dsv41.Lin) bool {
    return l.qp.mode == .mxfp8 and l.qp.bits == 8 and l.qp.group_size == 32 and l.b.ctx == null and
        packedMatrix(l.w, .uint32, inputs / 4) and packedMatrix(l.s, .uint8, inputs / 32);
}

pub const Kernel = struct {
    handle: mlx.mlx_fast_metal_kernel,

    pub fn build() !Kernel {
        return .{ .handle = try dsv41.buildKernel("dsv41tp_wo_b_six", &.{ "w", "scales", "x" }, &.{"y"}, source, header) };
    }

    pub fn deinit(k: Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.handle);
    }

    /// The weights of every layer have already been checked on this rank at load.
    pub fn apply(k: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
        if (mlx.mlx_array_dtype(x) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(x), &.{ rows, inputs })) return null;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, outputs }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, outputs, 8, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 8, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ l.w, l.s, x }, 3);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k.handle, iv, cfg, sc.s));
        var y = mlx.mlx_array_new();
        return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
    }
};
