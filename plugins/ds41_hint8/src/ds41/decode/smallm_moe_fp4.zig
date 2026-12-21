//! Small-M sorted fused MXFP4 (group_size=32) routed MoE (`DS41_HINT8_BATCH_MOE_MODE=3`, default ON under Zero-MLX).
//! Reads each unique active expert's weights ONCE across up to BM=4 sorted tokens per tile, eliminating duplicate
//! expert reads (vs unsorted `routed()`), BM=128 padding waste (vs `gather_i8`), and `[P, 2*N]` intermediate DRAM traffic.
//! `up`: BM=4, NSG=8, COL2=2 (16 cols/TG, 32-lane K, 512B coalesced, unrolled UPL=5).
//! `down`: BM=4, NSG=8, 8-lane K (`KG=72 / 8 = 9` exact iters, 128B coalesced, 64 cols/TG).
//! Zero SMEM, zero float atomics, deterministic bit-exact repeat.

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const moe_fp4 = @import("moe_fp4.zig");
const gather = @import("../../nax/gather/gather.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

pub const UP_SOURCE = kernelSource("plugins/deepseek_v41/kernels/smallm_moe_fp4_up.metal");
pub const UP_OPT_HEADER = moe_fp4.HEADER ++ "#define DSV41_SM3_NO_UNROLL 1\n";
pub const DOWN_SOURCE = kernelSource("plugins/deepseek_v41/kernels/smallm_moe_fp4_down.metal");
pub const UP_INS = [_][*:0]const u8{ "x", "w", "scales", "tiles", "tcount", "rmap", "rw", "lim", "gsc", "usc", "dsc" };
pub const DOWN_INS = [_][*:0]const u8{ "x", "w", "scales", "tiles", "tcount" };

pub const PreTiles = struct { tiles: A, count: A, max_tiles: c_int };

pub const BM: c_int = 4;
const NSG: c_int = 8;
const COL2: c_int = 2;
const DOWN_COLS_PER_TG: c_int = NSG * 4 * COL2; // 64 cols/TG (8-lane K)

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_up_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_up_opt_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_down_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_logged: std.atomic.Value(bool) = .init(false);

/// `DS41_HINT8_BATCH_MOE_UP_OPT`: default 2 under `batchZeroMlxOn()` (0=baseline, 1=fix 2x xr unpack + disable outer K
/// unroll NSG=8, 2=same with NSG=4 halving TG register SRAM for 2x occupancy; 0-ULP bit-exact).
fn upOptMode() u8 {
    if (!dsv41.batchZeroMlxOn()) return 0;
    if (env.getenvPrefixed("BATCH_MOE_UP_OPT")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, s, "0")) return 0;
        if (std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "2")) return 2;
    }
    return 2;
}

fn kernels(opt: u8) !struct { up: mlx.mlx_fast_metal_kernel, down: mlx.mlx_fast_metal_kernel } {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (opt != 0) {
        if (g_up_opt_kern == null) {
            g_up_opt_kern = try dsv41.buildKernel("dsv41_smallm_moe_fp4_up_opt", &UP_INS, &.{"out"}, UP_SOURCE, UP_OPT_HEADER);
        }
    } else if (g_up_kern == null) {
        g_up_kern = try dsv41.buildKernel("dsv41_smallm_moe_fp4_up", &UP_INS, &.{"out"}, UP_SOURCE, moe_fp4.HEADER);
    }
    if (g_down_kern == null) {
        g_down_kern = try dsv41.buildKernel("dsv41_smallm_moe_fp4_down", &DOWN_INS, &.{"out"}, DOWN_SOURCE, moe_fp4.HEADER);
    }
    return .{ .up = if (opt != 0) g_up_opt_kern.? else g_up_kern.?, .down = g_down_kern.? };
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dimOf(a: A, axis: usize) usize {
    return @intCast(mlx.getShape(a)[axis]);
}

/// Fast pre-check for `runSorted` eligibility so callers (`moeBatchedTail` / `moeBatched`) avoid running
/// `route()`/`shared()` on non-MXFP4 banks.
pub fn supports(sc: *const Scope, m: *const dsv41.Dsv41Model, ly: *const dsv41.Layer, x: A) bool {
    if (!mlx.streamIsGpu(sc.s) or m.act != .bfloat16 or mlx.mlx_array_dtype(x) != .bfloat16) return false;
    const e = &ly.experts;
    const gu = e.gu orelse return false;
    const dn = &e.down;
    if (gu.w.ctx == null or dn.w.ctx == null or gu.s.ctx == null or gu.b.ctx != null or dn.s.ctx == null or dn.b.ctx != null) return false;
    if (gu.qp.mode != .mxfp4 or gu.qp.bits != 4 or gu.qp.group_size != 32) return false;
    if (dn.qp.mode != .mxfp4 or dn.qp.bits != 4 or dn.qp.group_size != 32) return false;
    return mlx.mlx_array_dtype(gu.w) == .uint32 and mlx.mlx_array_dtype(gu.s) == .uint8 and
        mlx.mlx_array_dtype(dn.w) == .uint32 and mlx.mlx_array_dtype(dn.s) == .uint8;
}

/// Small-M sorted fused MXFP4 MoE: returns `[P, D]` bfloat16 in sorted pair order (ready for `mtail.launch` /
/// `moe_combine_kernel`), or null if shapes/dtypes do not match MXFP4 GS=32 bf16.
pub fn runSorted(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    x: A,
    rmap: A,
    sidx: A,
    rw: A,
) !?A {
    return runSortedWithTiles(sc, m, ly, x, rmap, sidx, rw, null);
}

pub fn runSortedWithTiles(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ly: *const dsv41.Layer,
    x: A,
    rmap: A,
    sidx: A,
    rw: A,
    pre_tiles: ?PreTiles,
) !?A {
    if (!supports(sc, m, ly, x)) return null;
    const e = &ly.experts;
    const gu = e.gu.?;
    const dn = &e.down;

    if (mlx.mlx_array_ndim(x) != 2 or mlx.mlx_array_ndim(sidx) != 1 or mlx.mlx_array_ndim(rmap) != 1 or mlx.mlx_array_ndim(rw) != 1) return null;
    if (mlx.mlx_array_ndim(gu.w) != 3 or mlx.mlx_array_ndim(gu.s) != 3 or mlx.mlx_array_ndim(dn.w) != 3 or mlx.mlx_array_ndim(dn.s) != 3) return null;
    if (mlx.mlx_array_dtype(rmap) != .uint32 or mlx.mlx_array_dtype(sidx) != .uint32 or mlx.mlx_array_dtype(rw) != .float32) return null;
    const L = dimOf(x, 0);
    const K = dimOf(x, 1);
    const P = dimOf(sidx, 0);
    const E = dimOf(gu.w, 0);
    const N2 = dimOf(gu.w, 1);
    if (E == 0 or E > 2048 or L == 0 or P == 0 or K == 0 or K % 1024 != 0 or N2 == 0 or N2 % 2 != 0) return null;
    if (dimOf(rmap, 0) != P or dimOf(rw, 0) != P) return null;
    const N = N2 / 2;
    if (N % 256 != 0 or K % @as(usize, @intCast(DOWN_COLS_PER_TG)) != 0) return null;
    if (dimOf(gu.w, 2) != K / 8 or dimOf(gu.s, 0) != E or dimOf(gu.s, 1) != N2 or dimOf(gu.s, 2) != K / 32) return null;
    if (dimOf(dn.w, 0) != E or dimOf(dn.w, 1) != K or dimOf(dn.w, 2) != N / 8 or dimOf(dn.s, 0) != E or dimOf(dn.s, 1) != K or dimOf(dn.s, 2) != N / 32) return null;
    inline for (.{ e.scale[0], e.scale[1] }) |opt_s| if (opt_s) |sv| {
        if (mlx.mlx_array_dtype(sv) != .bfloat16 or mlx.mlx_array_ndim(sv) != 1 or dimOf(sv, 0) != E) return null;
    };

    // Build BM=4 expert-run tiles once for both gate+up and down (or reuse fused pre-scanned tiles).
    const t_arr, const tc_arr, const max_tiles_v = if (pre_tiles) |pt|
        .{ pt.tiles, pt.count, pt.max_tiles }
    else blk: {
        var tiles = try gather.scanTiles(sidx, ci(P), ci(E), BM, sc.s);
        defer tiles.deinit();
        const ta = sc.keep(tiles.tiles) catch |err| {
            tiles.tiles = .{ .ctx = null };
            return err;
        };
        tiles.tiles = .{ .ctx = null };
        const tca = sc.keep(tiles.count) catch |err| {
            tiles.count = .{ .ctx = null };
            return err;
        };
        tiles.count = .{ .ctx = null };
        break :blk .{ ta, tca, tiles.max_tiles };
    };

    const opt = upOptMode();
    const up_nsg: c_int = if (opt == 2) 4 else NSG;
    const ks = try kernels(opt);
    if (!g_logged.swap(true, .monotonic)) {
        log.info("[dsv41] smallm_moe_fp4 engaged (BM={d}, NSG={d}, up_opt={d}, L={d}, P={d}, K={d}, N={d})\n", .{ BM, up_nsg, opt, L, P, K, N });
    }

    const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
    const x_c = blk: {
        var o = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_contiguous(&o, x, false, sc.s), &o);
    };
    // Every non-empty tile covers >= 1 row, so tcount <= P strictly.
    const grid_tiles: c_int = @min(max_tiles_v, ci(P));

    // 1. Fused gate+up + clamped SwiGLU + routing weight -> act [P, N] bf16
    const act = blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(P), ci(N) }, 2, .bfloat16));
        const n_tgs: c_int = @divExact(ci(N), up_nsg * COL2);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_tgs * up_nsg * 32, grid_tiles, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, up_nsg * 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(K)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", ci(N)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", up_nsg));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GSCALE", @intFromBool(e.scale[0] != null)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "USCALE", @intFromBool(e.scale[1] != null)));
        // `route()` already applies `e.scale[2]` (`routeScaled`), so `rw` includes down-scale.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "DSCALE", 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OPT_MODE", if (opt != 0) 1 else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        const ins = [_]A{
            x_c, gu.w, gu.s, t_arr, tc_arr, rmap, rw, lim,
            e.scale[0] orelse x_c, e.scale[1] orelse x_c, e.scale[2] orelse x_c,
        };
        const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, ks.up, iv, cfg, sc.s));
        var o = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
    };

    // 2. Down projection (8-lane K, 64 cols/TG) -> out [P, K] bf16 (sorted order)
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(P), ci(K) }, 2, .bfloat16));
    const d_tgs: c_int = @divExact(ci(K), DOWN_COLS_PER_TG);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, d_tgs * NSG * 32, grid_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, NSG * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(N)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(K)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSG", NSG));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ act, dn.w, dn.s, t_arr, tc_arr };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, ks.down, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}
