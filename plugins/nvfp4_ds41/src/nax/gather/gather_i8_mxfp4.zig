//! Shape-optimized INT8 NAX MXFP4 routed MoE grouped GEMM (`NVFP4_DS41_PF_MOE_I8`).
//!   bit 0 (`1`): paired gate+up + clamped SwiGLU (`sortedGateUpRoutedI8`)
//!   bit 1 (`2`): down projection + token-order scatter (`sortedGatherDownTokI8`)
//!   `3`: both gate+up and down on INT8 NAX.

const std = @import("std");
const sdk = @import("../sdk.zig");
const mlx = sdk.mlx;
const gather = @import("gather.zig");

const QUANT_SOURCE = "#define I8_MXFP4_QUANT_BODY 1\n" ++ @embedFile("gather_qmm_i8_mxfp4.metal");
const GEMM_SOURCE = @embedFile("gather_qmm_i8_mxfp4.metal");
const GEMM_HEADER = @embedFile("gather_qmm_i8_mxfp4_header.metal");

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_quant_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_gemm_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dummy_bf16: ?mlx.mlx_array = null;
var g_dummy_f32: ?mlx.mlx_array = null;
var g_dummy_u32: ?mlx.mlx_array = null;

/// Whether `NVFP4_DS41_PF_MOE_I8` was explicitly requested via environment variable.
fn explicitMode() ?u32 {
    const raw = std.c.getenv("NVFP4_DS41_PF_MOE_I8") orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0) return null;
    return std.fmt.parseInt(u32, s, 10) catch 0;
}

/// `NVFP4_DS41_PF_MOE_I8`: 0=off, 1=gate+up only, 2=down only, 3=both.
/// Defaults to `3` under `NVFP4_DS41_ZERO_MLX=1` (unless `NVFP4_DS41_EXACT=1` or explicitly set).
pub fn mode() u32 {
    if (explicitMode()) |v| return v;
    const exact_on = if (std.c.getenv("NVFP4_DS41_EXACT")) |p| (p[0] == '1' and p[1] == 0) else false;
    return if (sdk.zeroMlxEnabled() and !exact_on) 3 else 0;
}

pub fn gateUpOn() bool {
    return (mode() & 1) != 0;
}

pub fn downOn() bool {
    return (mode() & 2) != 0;
}

/// `NVFP4_DS41_MOE_TILE_X`: 0=N-major, 1=tile-major X, 2=2D 4-tile L2-resident swizzle (default 2 under ZERO_MLX=1).
pub fn tileMode() c_int {
    if (std.c.getenv("NVFP4_DS41_MOE_TILE_X")) |raw| {
        const s = std.mem.span(raw);
        if (s.len > 0) return std.fmt.parseInt(c_int, s, 10) catch 2;
    }
    return if (sdk.zeroMlxEnabled()) 2 else 1;
}

/// `NVFP4_DS41_MOE_BK128`: 1=BK=128 double-buffered (18.5 KiB SMEM, 2x fewer barriers, uint4 weight loads, 0-ULP; default ON under ZERO_MLX=1).
pub fn bk128On() bool {
    if (std.c.getenv("NVFP4_DS41_MOE_BK128")) |raw| {
        return raw[0] == '1' and raw[1] == 0;
    }
    return sdk.zeroMlxEnabled();
}

pub fn tileM() c_int {
    return 128;
}

fn quantKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_quant_kern) |kern| return kern;
    const ins = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"x"}, 1);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{ "xq", "xs" }, 2);
    defer _ = mlx.mlx_vector_string_free(outs);
    const kern = mlx.mlx_fast_metal_kernel_new("msv_quant_act_b256_i8", ins, outs, QUANT_SOURCE, "", true, false);
    if (kern.ctx == null) return error.KernelBuildFailed;
    g_quant_kern = kern;
    return kern;
}

fn gemmKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_gemm_kern) |kern| return kern;
    const in_names = [_][*:0]const u8{ "xq", "xs", "w", "wscales", "tiles", "tcount", "rmap", "rw", "gsc", "usc", "ridx", "lim_arr" };
    const ins = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(ins);
    const outs = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"y"}, 1);
    defer _ = mlx.mlx_vector_string_free(outs);
    const kern = mlx.mlx_fast_metal_kernel_new("msv_gqmm_i8_mxfp4", ins, outs, GEMM_SOURCE, GEMM_HEADER, true, false);
    if (kern.ctx == null) return error.KernelBuildFailed;
    g_gemm_kern = kern;
    return kern;
}

fn dummyBf16() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_dummy_bf16) |a| return a;
    const z: u16 = 0;
    const a = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .bfloat16);
    g_dummy_bf16 = a;
    return a;
}

fn dummyF32() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_dummy_f32) |a| return a;
    const z: f32 = 0.0;
    const a = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .float32);
    g_dummy_f32 = a;
    return a;
}

fn dummyU32() mlx.mlx_array {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_dummy_u32) |a| return a;
    const z: u32 = 0;
    const a = mlx.mlx_array_new_data(&z, &[_]c_int{1}, 1, .uint32);
    g_dummy_u32 = a;
    return a;
}

pub const QuantAct = struct {
    xq: mlx.mlx_array,
    xs: mlx.mlx_array,
    pub fn deinit(self: *QuantAct) void {
        _ = mlx.mlx_array_free(self.xq);
        _ = mlx.mlx_array_free(self.xs);
    }
};

fn quantizeActB256(x2d: mlx.mlx_array, s: mlx.mlx_stream) !QuantAct {
    const sh = mlx.getShape(x2d);
    const m = sh[0];
    const k = sh[1];
    const nb = @divExact(k, 256);

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x2d, false, s));

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, k }, 2, .int8));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ nb, m }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nb * 16, @divTrunc(m + 7, 8) * 8, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 16, 8, 1));

    const iv = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{x_c}, 1);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try quantKernel(), iv, cfg, s));

    var xq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xq);
    var xs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_vector_array_get(&xq, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&xs, ov, 1));
    return .{ .xq = xq, .xs = xs };
}

fn expertScaleOk(opt: ?mlx.mlx_array, e: c_int) bool {
    const a = opt orelse return true;
    if (a.ctx == null or mlx.mlx_array_dtype(a) != .bfloat16) return false;
    const sh = mlx.getShape(a);
    return sh.len == 1 and sh[0] == e;
}

fn expertScaleBits(scales: gather.ExpertScales) c_int {
    return @as(c_int, @intFromBool(scales.gate != null)) | (@as(c_int, @intFromBool(scales.up != null)) << 1);
}

/// INT8 NAX paired gate+up + clamped SwiGLU over MXFP4 fused bank `w [E, 2*N_half, K/8]` (`group_size=32`, `bits=4`).
/// Returns `[P, 1, N_half]` bfloat16 (caller frees), or null where shapes/dtypes do not fit.
pub fn sortedGateUpRoutedI8(
    x3: mlx.mlx_array,
    row_map: mlx.mlx_array,
    w: mlx.mlx_array,
    wscales: mlx.mlx_array,
    idx: mlx.mlx_array,
    route: mlx.mlx_array,
    limit: f32,
    scales: gather.ExpertScales,
    bits: u32,
    group: u32,
    mx: bool,
    nax_available: bool,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return sortedGateUpRoutedI8WithTiles(x3, row_map, w, wscales, idx, route, limit, scales, bits, group, mx, nax_available, null, s);
}

pub fn sortedGateUpRoutedI8WithTiles(
    x3: mlx.mlx_array,
    row_map: mlx.mlx_array,
    w: mlx.mlx_array,
    wscales: mlx.mlx_array,
    idx: mlx.mlx_array,
    route: mlx.mlx_array,
    limit: f32,
    scales: gather.ExpertScales,
    bits: u32,
    group: u32,
    mx: bool,
    nax_available: bool,
    pre_tiles: ?gather.Tiles,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s) or !mx or bits != 4 or group != 32) return null;
    if (x3.ctx == null or row_map.ctx == null or w.ctx == null or wscales.ctx == null or idx.ctx == null or route.ctx == null) return null;
    if (mlx.mlx_array_dtype(x3) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(wscales) != .uint8) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_dtype(route) != .float32) return null;
    const xsh = mlx.getShape(x3);
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(wscales);
    const ish = mlx.getShape(idx);
    if (xsh.len != 3 or xsh[1] != 1 or wsh.len != 3 or ssh.len != 3 or ish.len != 1) return null;
    const m_x = xsh[0];
    const k = xsh[2];
    const e = wsh[0];
    const nw = wsh[1];
    const p = ish[0];
    if (e < 1 or e > 2048 or p < 8 or m_x < 1 or k < 256 or @rem(k, 256) != 0 or nw < 64 or @rem(nw, 64) != 0) return null;
    if (explicitMode() == null and (k < 2048 or e < 32)) return null;
    if (wsh[2] != @divExact(k, 8) or ssh[0] != e or ssh[1] != nw or ssh[2] != @divExact(k, 32)) return null;
    if (mlx.getShape(row_map).len != 1 or mlx.getShape(row_map)[0] != p) return null;
    if (mlx.getShape(route).len != 1 or mlx.getShape(route)[0] != p) return null;
    if (!expertScaleOk(scales.gate, e) or !expertScaleOk(scales.up, e)) return null;

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x3, &[_]c_int{ m_x, k }, 2, s));

    var rmap_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rmap_u32);
    if (mlx.mlx_array_dtype(row_map) == .uint32) {
        try mlx.check(mlx.mlx_contiguous(&rmap_u32, row_map, false, s));
    } else {
        try mlx.check(mlx.mlx_astype(&rmap_u32, row_map, .uint32, s));
    }
    var rw_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rw_c);
    try mlx.check(mlx.mlx_contiguous(&rw_c, route, false, s));

    const lim_arr = mlx.mlx_array_new_data(&[_]f32{limit}, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_arr);

    var qa = try quantizeActB256(x2, s);
    defer qa.deinit();

    const bk128 = bk128On();
    const bm: c_int = 128;
    const bn: c_int = 64;
    const tg: c_int = 256;
    var owned_tiles: ?gather.Tiles = null;
    defer if (owned_tiles) |*ot| ot.deinit();
    const t = if (pre_tiles) |pt| pt else blk: {
        owned_tiles = try gather.scanTiles(idx, p, e, bm, s);
        break :blk owned_tiles.?;
    };
    const tile_mode = tileMode();
    const n_blocks = @divExact(nw, bn);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ p, 1, @divExact(nw, 2) }, 3, .bfloat16));
    if (tile_mode == 2) {
        const mt_pad = @divTrunc(t.max_tiles + 3, 4) * 4;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, mt_pad * n_blocks * tg, 1, 1));
    } else if (tile_mode == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, t.max_tiles * tg, n_blocks, 1));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_blocks * tg, t.max_tiles, 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NW", nw));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KD", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAIR", 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ESC", expertScaleBits(scales)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KR", 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE_X", tile_mode));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK128", @intFromBool(bk128)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM256", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN128", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BKP136", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OVERLAP_LUT", 0));

    const ins = [_]mlx.mlx_array{
        qa.xq,
        qa.xs,
        w,
        wscales,
        t.tiles,
        t.count,
        rmap_u32,
        rw_c,
        scales.gate orelse dummyBf16(),
        scales.up orelse dummyBf16(),
        dummyU32(),
        lim_arr,
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try gemmKernel(), iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// INT8 NAX down projection + token-order scatter over MXFP4 bank `w [E, N, K/8]` (`group_size=32`, `bits=4`).
/// Returns `[P, 1, N]` bfloat16 in pair (token) order (caller frees), or null where shapes/dtypes do not fit.
pub fn sortedGatherDownTokI8(
    act3: mlx.mlx_array,
    w: mlx.mlx_array,
    wscales: mlx.mlx_array,
    idx: mlx.mlx_array,
    rows_u32: mlx.mlx_array,
    ids_u32: mlx.mlx_array,
    kr: c_int,
    bits: u32,
    group: u32,
    mx: bool,
    nax_available: bool,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    return sortedGatherDownTokI8WithTiles(act3, w, wscales, idx, rows_u32, ids_u32, kr, bits, group, mx, nax_available, null, s);
}

pub fn sortedGatherDownTokI8WithTiles(
    act3: mlx.mlx_array,
    w: mlx.mlx_array,
    wscales: mlx.mlx_array,
    idx: mlx.mlx_array,
    rows_u32: mlx.mlx_array,
    ids_u32: mlx.mlx_array,
    kr: c_int,
    bits: u32,
    group: u32,
    mx: bool,
    nax_available: bool,
    pre_tiles: ?gather.Tiles,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s) or !mx or bits != 4 or group != 32) return null;
    if (kr < 1 or kr > 8) return null;
    if (act3.ctx == null or w.ctx == null or wscales.ctx == null or idx.ctx == null or rows_u32.ctx == null or ids_u32.ctx == null) return null;
    if (mlx.mlx_array_dtype(act3) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(wscales) != .uint8) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32) return null;
    const xsh = mlx.getShape(act3);
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(wscales);
    const ish = mlx.getShape(idx);
    if (xsh.len != 3 or xsh[1] != 1 or wsh.len != 3 or ssh.len != 3 or ish.len != 1) return null;
    const p = ish[0];
    const k = xsh[2];
    const e = wsh[0];
    const nw = wsh[1];
    if (e < 1 or e > 2048 or p < 8 or xsh[0] != p or @rem(p, kr) != 0 or k < 256 or @rem(k, 256) != 0 or nw < 64 or @rem(nw, 64) != 0) return null;
    if (explicitMode() == null and (k < 2048 or e < 32)) return null;
    if (wsh[2] != @divExact(k, 8) or ssh[0] != e or ssh[1] != nw or ssh[2] != @divExact(k, 32)) return null;
    if (mlx.mlx_array_dtype(rows_u32) != .uint32 or mlx.mlx_array_dtype(ids_u32) != .uint32) return null;
    if (mlx.mlx_array_size(rows_u32) != @as(usize, @intCast(p)) or mlx.mlx_array_size(ids_u32) != @as(usize, @intCast(p))) return null;

    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, act3, &[_]c_int{ p, k }, 2, s));
    var qa = try quantizeActB256(x2, s);
    defer qa.deinit();

    const bk128 = bk128On();
    const bm: c_int = 128;
    const bn: c_int = 64;
    const tg: c_int = 256;
    var owned_tiles: ?gather.Tiles = null;
    defer if (owned_tiles) |*ot| ot.deinit();
    const t = if (pre_tiles) |pt| pt else blk: {
        owned_tiles = try gather.scanTiles(idx, p, e, bm, s);
        break :blk owned_tiles.?;
    };
    const tile_mode = tileMode();
    const n_blocks = @divExact(nw, bn);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ p, 1, nw }, 3, .bfloat16));
    if (tile_mode == 2) {
        const mt_pad = @divTrunc(t.max_tiles + 3, 4) * 4;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, mt_pad * n_blocks * tg, 1, 1));
    } else if (tile_mode == 1) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, t.max_tiles * tg, n_blocks, 1));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n_blocks * tg, t.max_tiles, 1));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NW", nw));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KD", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAIR", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ESC", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "KR", kr));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE_X", tile_mode));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK128", @intFromBool(bk128)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM256", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BN128", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BKP136", 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OVERLAP_LUT", 0));

    const ins = [_]mlx.mlx_array{
        qa.xq,
        qa.xs,
        w,
        wscales,
        t.tiles,
        t.count,
        rows_u32,
        dummyF32(),
        dummyBf16(),
        dummyBf16(),
        ids_u32,
        dummyF32(),
    };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try gemmKernel(), iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}
