//! Shape-optimized Small-M MXFP8 (group_size=32) NAX GEMM (`NVFP4_DS41_BATCH_MXFP8_NAX=1`).
//! BM=16, BN=32, NSG=4 (split-K across 4 simdgroups, register-only MXFP8 decode, 8 KiB SMEM -> 4 TG/core).
//! Eliminates Quicksilver's BM=64/BN=64 small-M occupancy cliff (28..80 TGs -> 168..768 TGs on 80-core M5 Ultra)
//! across all 40 layers (q_kv, wq_b, grouped wo_a, wo_b, shared_gu, shared_down, idx.wq_b, main_proj) with 100% lossless MXFP8.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const SOURCE = kernelSource("plugins/deepseek_v41/kernels/smallm_mxfp8_nax.metal");
pub const HEADER = decode.FP8_READ_HEADER ++ kernelSource("kernels/common/mpp_tensor_ops.metal");
pub const INS = [_][*:0]const u8{ "x", "w", "scales" };
pub const OUTS = [_][*:0]const u8{"y"};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_logged: std.atomic.Value(bool) = .init(false);

pub fn on() bool {
    return dsv41.envZeroMlxDefault("NVFP4_DS41_BATCH_MXFP8_NAX", true);
}

fn nsg8On() bool {
    if (std.c.getenv("NVFP4_DS41_BATCH_MXFP8_NSG")) |raw| {
        return !(raw[0] == '4' and raw[1] == 0);
    }
    return true;
}

fn kernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_kern) |k| return k;
    const k = try dsv41.buildKernel("dsv41_smallm_mxfp8_nax", &INS, &OUTS, SOURCE, HEADER);
    g_kern = k;
    return k;
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// 2D MXFP8 small-M NAX GEMM: `x [L, K] bf16` @ `w [N, K/4] u32` + `scales [N, K/32] u8` -> `[L, N] bf16`.
/// Serves `L in [4, 192]`, `N % 32 == 0`, `K % 128 == 0`. Returns null otherwise.
pub fn apply2d(sc: *Scope, x: A, w: A, scales: A) !?A {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable()) return null;
    if (mlx.mlx_array_ndim(x) != 2 or mlx.mlx_array_ndim(w) != 2 or mlx.mlx_array_ndim(scales) != 2) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(scales);
    const L: usize = @intCast(xs[0]);
    const K: usize = @intCast(xs[1]);
    const N: usize = @intCast(ws[0]);
    if (L < 4 or L > 192 or N == 0 or N % 32 != 0 or K < 128 or K % 128 != 0) return null;
    if (ws[1] != ci(K / 4) or ss[0] != ci(N) or ss[1] != ci(K / 32)) return null;
    return try run(sc, x, w, scales, 1, L, N, K);
}

/// 3D grouped MXFP8 small-M NAX GEMM (`wo_a`): `x [G, L, K] bf16` @ `w [G, N, K/4] u32` + `scales [G, N, K/32] u8` -> `[G, L, N] bf16`.
pub fn applyGrouped(sc: *Scope, x: A, w: A, scales: A) !?A {
    if (!mlx.streamIsGpu(sc.s) or !device.naxAvailable()) return null;
    if (mlx.mlx_array_ndim(x) != 3 or mlx.mlx_array_ndim(w) != 3 or mlx.mlx_array_ndim(scales) != 3) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(scales);
    const G: usize = @intCast(xs[0]);
    const L: usize = @intCast(xs[1]);
    const K: usize = @intCast(xs[2]);
    const N: usize = @intCast(ws[1]);
    if (G < 2 or L < 4 or L > 192 or N == 0 or N % 32 != 0 or K < 128 or K % 128 != 0) return null;
    if (ws[0] != ci(G) or ws[2] != ci(K / 4) or ss[0] != ci(G) or ss[1] != ci(N) or ss[2] != ci(K / 32)) return null;
    return try run(sc, x, w, scales, G, L, N, K);
}

fn run(sc: *Scope, x: A, w: A, scales: A, G: usize, L: usize, N: usize, K: usize) !A {
    const k = try kernel();
    const nsg: c_int = if (nsg8On() and G == 1 and K >= 1024 and K % 256 == 0) 8 else 4;
    if (!g_logged.swap(true, .monotonic)) {
        log.info("[dsv41] NVFP4_DS41_BATCH_MXFP8_NAX=1 engaged (BM=16, BN=32, NSG={d} split-K, G={d}, L={d}, N={d}, K={d})\n", .{ nsg, G, L, N, K });
    }
    const x_c = blk: {
        var o = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&o, x, false, sc.s), &o);
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    if (G == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(L), ci(N) }, 2, .bfloat16));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(G), ci(L), ci(N) }, 3, .bfloat16));
    }
    const n_tiles: c_int = @intCast(N / 32);
    const m_tiles: c_int = @intCast((L + 15) / 16);
    const tg_threads: c_int = nsg * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tiles * tg_threads, m_tiles, ci(G)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg_threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KD", ci(K)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(N)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "G", ci(G)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FOLD", decode.fp8Fold()));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", nsg));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "OT", .bfloat16));
    const ins = [_]A{ x_c, w, scales };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, sc.s));
    var out = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&out, ov, 0), &out);
}
