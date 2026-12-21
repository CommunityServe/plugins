//! The wide router's f32 logits as one launch of MLX's fused NAX GEMM body at this machine's tile (the pick on the M5
//! Max).
//!
//! The model's `gateLogits` past the decode width runs `matmul(astype(x, f32), transpose(astype(gate_w, f32)))`,
//! x bf16 [rows, 5,120] and gate_w [384, 5,120] (bf16 on the NVFP4 pack): two casts and MLX's NAX matmul (MLX_ENABLE_TF32
//! unset: 1), its regular fused kernel from 1,707 rows (K < 3 max(M, N)), its split K below. This runs the chain as
//! one launch: MLX's fused NAX GEMM kernel at nt (steel/gemm/kernels/steel_gemm_fused_nax.h `gemm`, MLX 0.32.3:
//! TurboNAX's mlx_gemm_nt.metal) and its gemm_loop (mlx_gemm_loop.metal: verbatim but A's and B's memory
//! types), reading x and gate_w in their stored types and static_casting each element to float as it loads (the values
//! astype makes, bf16 and f16 alike: no cast passes), the statements of MLX's kernel at this machine's tile (bm 64, bn 128,
//! bk 256, wm 2, wn 4, swizzle 1; MLX's own here is swizzle 2): each simdgroup's tile whole 16-row fragments and N pairs
//! of 16 columns and BK whole SK 32 steps, so every output's k order is MLX's (the 16 x 32 x 16 MMA from k = 0, whatever
//! the tile) and the words are the chain's. Measured (bf16 operands): 0 differing words at 16,383, 4,097 and 2,048 rows; per call 1.773x at 16,383 rows (the chain 2,719 us, the
//! launch 1,536), 1.731x at 4,097 and 1.525x at 2,048. A call is taken only where MLX runs its regular kernel on the NAX
//! path; elsewhere (fewer rows: decode's GEMV and the CED decoder's 128 rows on MLX's split K; no NAX; other shapes or
//! types) the chain. 21 calls a 16K card, every word the chain's; cold prefill +0.65%, new text +0.21%.

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
/// MLX's fused NAX GEMM at a tile of our own, its words MLX's (TurboNAX, build.zig.zon).
const mg = @import("../../nax/root.zig").mlx_gemm;

const A = mlx.mlx_array;

const PF_ROUTER_NAX_HEADER: [*:0]const u8 =
    "#include <metal_tensor>\n" ++
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" ++
    "using namespace metal;\n" ++
    "using namespace mpp::tensor_ops;\n";
const PF_ROUTER_NAX_BODY: [*:0]const u8 = @embedFile("../kernels/pf_router_nax.metal");

var router_nax_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var router_nax_kern: ?mlx.mlx_fast_metal_kernel = null;
var router_nax_logged: std.atomic.Value(bool) = .init(false);
var comp_nax_logged: std.atomic.Value(bool) = .init(false);

/// `DS41_HINT8_PF_ROUTER_NAX`: 0=off, 1=BM32xBN384 NSG=12, 2=BM64xBN384 NSG=12 (shape-optimized single-pass `x` router GEMM; default 2 under ZERO_MLX=1).
pub fn routerNaxMode() u8 {
    if (env.getenvPrefixed("PF_ROUTER_NAX")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "0")) return 0;
    }
    return if (@import("mlx_serve").zeroMlxEnabled()) 2 else 0;
}

/// `DS41_HINT8_PF_COMP_NAX`: 0=off, 1=BM32xBN512 NSG=16 KBLK=1, 2=BM32xBN1024 NSG=32 KBLK=1 (0-ULP blocked-K compressor GEMM; default 1 under ZERO_MLX=1).
pub fn compNaxMode() u8 {
    if (env.getenvPrefixed("PF_COMP_NAX")) |raw| {
        const s = std.mem.span(raw);
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
        if (std.mem.eql(u8, s, "0")) return 0;
    }
    return if (@import("mlx_serve").zeroMlxEnabled()) 1 else 0;
}

fn routerNaxKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&router_nax_mu);
    defer _ = std.c.pthread_mutex_unlock(&router_nax_mu);
    if (router_nax_kern) |k| return k;
    const ins = [_][*:0]const u8{ "a", "b" };
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("dsv41_pf_router_nax", iv, ov, PF_ROUTER_NAX_BODY, PF_ROUTER_NAX_HEADER, true, false);
    if (k.ctx == null) return error.RouterNaxKernelFailed;
    router_nax_kern = k;
    return k;
}

fn launchRouterNax(s: mlx.mlx_stream, x: A, w: A, mnk: [3]u32, bm: u32, bn: u32, kblk: bool, mode: u8) !A {
    const m, const n, const kd = mnk;
    const nsg: u32 = bn / 32;
    const tg: c_int = @intCast(nsg * 32);
    const m_tiles: c_int = @intCast((m + bm - 1) / bm);
    const n_tiles: c_int = @intCast(n / bn);

    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, x, false, s));
    var wc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wc);
    try mlx.check(mlx.mlx_contiguous(&wc, w, false, s));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(m), @intCast(n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, m_tiles * tg, n_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM_T", @intCast(bm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N_T", @intCast(n)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN_T", @intCast(bn)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_T", @intCast(kd)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KBLK", @intFromBool(kblk)));

    const iv = mlx.mlx_vector_array_new_data(&[_]A{ xc, wc }, 2);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try routerNaxKernel(), iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    if (!kblk) {
        if (!router_nax_logged.swap(true, .monotonic)) {
            log.info("[dsv41] DS41_HINT8_PF_ROUTER_NAX={d} engaged (BM={d}, BN={d}, NSG={d}, M={d}, K={d})\n", .{ mode, bm, bn, nsg, m, kd });
        }
    } else {
        if (!comp_nax_logged.swap(true, .monotonic)) {
            log.info("[dsv41] DS41_HINT8_PF_COMP_NAX={d} engaged (BM={d}, N={d}, BN={d}, NSG={d}, M={d}, K={d}, KBLK=1)\n", .{ mode, bm, n, bn, nsg, m, kd });
        }
    }
    return y;
}

pub const Tile = mg.Tile;
/// hgf3u's pick (w-hgf3u-20261103-1359): the widening launch at this tile.
pub const tile = mg.tile;
pub const admitted = mg.admitted;
pub const mlxRegular = mg.mlxRegular;
pub const header = mg.header;
pub const body = mg.body;
const shapeOf = mg.shapeOf;
const launch = mg.launch;

/// The router's f32 logits [rows, E] for x [rows, K] by gate_w [E, K] (each in its stored float type: x bf16 and gate_w
/// f16 on the pack) as the launch (lazy, the caller owns them); null where it declines (no NAX, fewer rows than MLX's
/// regular kernel takes, other shapes or types: the chain).
pub fn router(s: mlx.mlx_stream, x: A, w: A, nax: bool) !?A {
    if (!nax or !mlx.streamIsGpu(s)) return null;
    const mnk = shapeOf(x, w) orelse return null;
    if (!mlxRegular(mnk[0], mnk[1], mnk[2])) return null;
    return try launch(s, x, w, .float32, .float32, tile, mnk, false);
}

/// `DS41_HINT8_PF_COMP_BF16` / `DS41_HINT8_PF_ROUTER_BF16`: y f32 [M, N] = x [M, K] w [N, K]^T with x and w
/// both stored bf16, the launch's MMA in bf16 (bf16 tiles into f32 accumulators: each product of two bf16 values is
/// exact in f32, as in the f32 chain's MMA, so only the sums' order can differ) and the accumulators stored as f32
/// (lazy, the caller owns y); null where it declines (no NAX, a CPU stream, another type or shape). `sum`: `.single`,
/// one running f32 sum over K (MLX's regular kernel's order: the router's words); `.blocked`, each BK block's products
/// summed apart and the blocks' sums added (the compressor: no farther from float64 than the per-span split K it
/// replaces).
pub const Sum = enum { single, blocked };
pub fn bf16F32(s: mlx.mlx_stream, x: A, w: A, nax: bool, sum: Sum) !?A {
    if (nax and mlx.streamIsGpu(s) and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(w) == .bfloat16) {
        if (shapeOf(x, w)) |mnk| {
            if (sum == .single) {
                const rm = routerNaxMode();
                if (rm != 0 and mnk[0] >= 64 and mnk[1] >= 32 and mnk[1] <= 512 and (mnk[1] % 32 == 0) and (mnk[2] % 32 == 0)) {
                    const bm: u32 = if (rm == 2) 64 else 32;
                    return try launchRouterNax(s, x, w, mnk, bm, mnk[1], false, rm);
                }
            } else if (!blocked_plant) {
                const cm = compNaxMode();
                if (cm != 0 and mnk[0] >= 64 and mnk[1] >= 32 and (mnk[1] % 32 == 0) and (mnk[2] % 256 == 0)) {
                    const max_bn: u32 = 512;
                    const bn: u32 = if (mnk[1] <= max_bn) mnk[1] else max_bn;
                    if (mnk[1] % bn == 0) {
                        return try launchRouterNax(s, x, w, mnk, 32, bn, true, cm);
                    }
                }
            }
        }
    }
    return bf16F32At(s, x, w, nax, bf16_tile, sum);
}

/// `bf16F32` at tile `t` (the ubench's other tiles).
pub fn bf16F32At(s: mlx.mlx_stream, x: A, w: A, nax: bool, t: Tile, sum: Sum) !?A {
    if (!nax or !mlx.streamIsGpu(s) or !admitted(t)) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return null;
    const mnk = shapeOf(x, w) orelse return null;
    return try launch(s, x, w, .bfloat16, .float32, t, mnk, sum == .blocked and !blocked_plant);
}
/// The compressor float64 test's planted control: `.blocked` runs the single running sum.
pub var blocked_plant = false;

/// The bf16 MMA's tile (the ubench's pick at the compressor's and router's shapes).
pub const bf16_tile: Tile = tile;

test "gate_gemm tiles: MLX's own and the pick are exact by construction; SN must be N pairs, BK whole steps" {
    try std.testing.expect(admitted(tile));
    try std.testing.expect(admitted(.{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(admitted(.{ .bm = 32, .bn = 384, .bk = 256, .wm = 1, .wn = 6, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 64, .bn = 128, .bk = 48, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!admitted(.{ .bm = 8, .bn = 128, .bk = 256, .wm = 1, .wn = 4, .swz = 2 }));
}

test "gate_gemm: MLX's regular kernel from 1,707 rows at K 5,120 and N 384; its split K below" {
    try std.testing.expect(mlxRegular(16383, 384, 5120));
    try std.testing.expect(mlxRegular(2048, 384, 5120));
    try std.testing.expect(mlxRegular(1707, 384, 5120));
    try std.testing.expect(!mlxRegular(1706, 384, 5120));
    try std.testing.expect(!mlxRegular(128, 384, 5120));
}
