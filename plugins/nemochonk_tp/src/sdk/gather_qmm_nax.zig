//! copied_from: mlx-serve src/sdk/blocks/moe/gather_qmm_nax.zig at 18091d328, imports rewired to the plugin kit, tests left out.
// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
const std = @import("std");
const kernelSource = @import("../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const device_mod = @import("mlx_serve").mlx_device;
const log = @import("mlx_serve").log;
const fp4 = @import("mlx_serve").quant.fp4;

/// The gathers' shared header, after the one fp4 scale decode its `Fp4Q` reads.
pub const NAX_HEADER = fp4.SCALE_HEADER ++ kernelSource("kernels/moe/gather_qmm_nax_header.metal");
const MAPPED_HEADER = NAX_HEADER ++ kernelSource("kernels/moe/gather_qmm_nax_mapped_header.metal");

pub const Plan = struct { sched: enum { seg, db }, bm: c_int, bk: c_int, gx: c_int, pad: c_int };
/// `mx`: an FP4 bank (uint8 scales, no biases: e8m0 per 32 for MXFP4, e4m3 per 16 for NVFP4) instead of affine.
const CanaryKey = struct { plan: Plan, bits: u32, group: u32, align_n: bool, align_k: bool, mx: bool };
const MmKey = struct { rows: c_int, n: c_int, k: c_int, max_tiles: c_int, plan: Plan, bits: u32, group: u32, mx: bool, mapped: bool = false, paired: bool = false, weighted: bool = false, limit: u32 = 0, esc: u32 = 0, lut: bool = false };
var scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mapped_kernel: ?mlx.mlx_fast_metal_kernel = null;
var paired_kernel: ?mlx.mlx_fast_metal_kernel = null;
var canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var mapped_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var paired_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var weighted_canaries: std.AutoHashMapUnmanaged(CanaryKey, bool) = .{};
var engaged_logged = false;
var mapped_engaged_logged = false;
var paired_engaged_logged = false;

/// Tile configuration by mean rows per expert and K. The 96+-row rungs are ours: oMLX's
/// seg tiles were measured against mlx 0.32.2, whose sorted kernel masked whole row blocks;
/// 0.32.3 schedules row tiles itself and the plain db 96-row tile-on-x layout is the one
/// that still beats it. The paired gate/up kernel keeps seg 128.
pub fn plan(rows: c_int, experts: c_int, k: c_int, n: c_int, paired: bool) Plan {
    if (@rem(k, 64) != 0 or @rem(n, 64) != 0) return .{ .sched = .seg, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    const per_expert = @divTrunc(rows, @max(experts, 1));
    // A prompt's few rows an expert (a replay's 128 rows over 384 experts): the weight reads bound it, so the
    // smallest tile wastes the least tensor work.
    if (per_expert < 4) return .{ .sched = .db, .bm = 32, .bk = 64, .gx = 0, .pad = 0 };
    if (per_expert < 36 or (k < 1024 and per_expert < 120)) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 0, .pad = 0 };
    if (k < 1024 and paired) return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
    if (k >= 1024 and per_expert < 48) return .{ .sched = .db, .bm = 64, .bk = 64, .gx = 32, .pad = 0 };
    if (k < 1024 or per_expert < 96 or !paired) return .{ .sched = .db, .bm = 96, .bk = 64, .gx = 32, .pad = 0 };
    return .{ .sched = .seg, .bm = 128, .bk = 128, .gx = 32, .pad = 8192 };
}

fn supported(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, row_map: ?mlx.mlx_array, prompt: bool) bool {
    if (x.ctx == null or w.ctx == null or sc.ctx == null or idx.ctx == null) return false;
    if (mx) {
        if (bits != 4 or (group != 32 and group != 16) or bi.ctx != null or mlx.mlx_array_dtype(sc) != .uint8) return false;
    } else {
        if (bi.ctx == null) return false;
        if (bits != 2 and bits != 3 and bits != 4 and bits != 8) return false;
        if (group != 32 and group != 64 and group != 128) return false;
        if (mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16 or mlx.mlx_array_ndim(bi) != 3) return false;
        if (!std.mem.eql(c_int, mlx.getShape(sc), mlx.getShape(bi))) return false;
    }
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(idx) != .uint32) return false;
    if (mlx.mlx_array_ndim(x) != 3 or mlx.mlx_array_ndim(w) != 3 or mlx.mlx_array_ndim(sc) != 3 or mlx.mlx_array_ndim(idx) != 1) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    const ids = mlx.getShape(idx);
    if (xs[1] != 1 or xs[2] <= 0 or @rem(xs[2], 32) != 0 or @rem(xs[2], @as(c_int, @intCast(group))) != 0) return false;
    if (row_map) |map| {
        if (map.ctx == null or mlx.mlx_array_dtype(map) != .uint32 or mlx.mlx_array_ndim(map) != 1 or mlx.getShape(map)[0] != ids[0]) return false;
        if (@as(i64, xs[0]) * xs[2] >= std.math.maxInt(u32)) return false;
    } else if (xs[0] != ids[0]) return false;
    if (ws[0] <= 0 or ws[0] > 2048 or ws[1] <= 0 or @rem(ws[1], 32) != 0 or @as(i64, ws[2]) * 32 != @as(i64, xs[2]) * bits) return false;
    // Take only the calls MLX sends to its sorted row-block kernel (`B >= 16 && B / E >= 4`,
    // quantized.cpp GatherQMM::eval_gpu); below that it runs gather_qmv, which sums in another
    // order, and MTP verify rounds must keep its bits. A prompt (`prompt`) keeps no such bits: any 16 rows.
    if (ids[0] < 16 or (!prompt and @divTrunc(ids[0], ws[0]) < 4)) return false;
    return ss[0] == ws[0] and ss[1] == ws[1] and ss[2] == @divTrunc(xs[2], @as(c_int, @intCast(group)));
}

fn kernel(scan: bool) !mlx.mlx_fast_metal_kernel {
    if (scan) {
        if (scan_kernel) |v| return v;
    } else {
        if (mm_kernel) |v| return v;
    }
    const in_names_scan = [_][*:0]const u8{ "idx", "params" };
    const out_names_scan = [_][*:0]const u8{ "tiles", "tile_count" };
    const in_names_mm = [_][*:0]const u8{ "x", "w", "scales", "biases", "tiles", "tile_count", "params" };
    const out_names_mm = [_][*:0]const u8{"y"};
    const in_vec = if (scan) mlx.mlx_vector_string_new_data(&in_names_scan, in_names_scan.len) else mlx.mlx_vector_string_new_data(&in_names_mm, in_names_mm.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = if (scan) mlx.mlx_vector_string_new_data(&out_names_scan, out_names_scan.len) else mlx.mlx_vector_string_new_data(&out_names_mm, out_names_mm.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const value = if (scan)
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_tile_scan", in_vec, out_vec, kernelSource("kernels/moe/gather_qmm_nax_scan.metal"), NAX_HEADER, true, false)
    else
        mlx.mlx_fast_metal_kernel_new("msv_gqmm_affine", in_vec, out_vec, kernelSource("kernels/moe/gather_qmm_nax.metal"), NAX_HEADER, true, false);
    if (value.ctx == null) return error.MetalKernelCompileFailed;
    if (scan) scan_kernel = value else mm_kernel = value;
    return value;
}

fn mapKernel(paired: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (paired) &paired_kernel else &mapped_kernel;
    if (slot.*) |v| return v;
    const names = [_][*:0]const u8{ "x", "w", "scales", "biases", "up_w", "up_scales", "up_biases", "tiles", "tile_count", "params", "sigtab", "rmap", "gsc", "usc", "row_wt" };
    const outs = [_][*:0]const u8{"y"};
    const ins_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(ins_vec);
    const outs_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(outs_vec);
    const value = mlx.mlx_fast_metal_kernel_new(if (paired) "msv_gqmm_affine_pair" else "msv_gqmm_affine_map", ins_vec, outs_vec, kernelSource("kernels/moe/gather_qmm_nax_mapped.metal"), MAPPED_HEADER, true, false);
    if (value.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = value;
    return value;
}

pub const Tiles = @import("mlx_serve").blocks.moe.gather_qmm_nax.Tiles;

/// The expert-run tile pre-pass both matmul kernels read. Configs are built per call: their
/// output shapes carry the row count, so a cache keyed on it grew with every prompt length.
pub fn scanTiles(idx: mlx.mlx_array, m: c_int, e: c_int, bm: c_int, s: mlx.mlx_stream) !Tiles {
    const max_tiles = @divTrunc(m + bm - 1, bm) + @min(e, m);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const tile_shape = [_]c_int{max_tiles * 4};
    const one = [_]c_int{1};
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &tile_shape, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &one, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1024, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAXE", 2048));
    const params = mlx.mlx_array_new_data(&[_]c_int{ m, e, max_tiles }, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const inputs = [_]mlx.mlx_array{ idx, params };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try kernel(true), in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 2) return error.MetalKernelBadOutputCount;
    const tiles = try outputAt(outs, 0);
    errdefer _ = mlx.mlx_array_free(tiles);
    return .{ .tiles = tiles, .count = try outputAt(outs, 1), .max_tiles = max_tiles };
}

var mm_configs = @import("mlx_serve").mlx_kernel_cache.QsaCfgCache(MmKey, 1){};

/// Gate/up and down alternate every layer. Borrow until the next launch.
fn mmConfig(key: MmKey) !mlx.mlx_fast_metal_kernel_config {
    if (mm_configs.get(key)) |hit| return hit[0];
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const shape = [_]c_int{ key.rows, 1, key.n };
    const cols = @divTrunc((if (key.paired) key.n * 2 else key.n) + 63, 64);
    const grid_x = if (key.plan.gx > 0) key.plan.gx else cols;
    const grid_y = if (key.plan.gx > 0) @divTrunc(key.max_tiles + key.plan.gx - 1, key.plan.gx) * cols else key.max_tiles;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x * 32, grid_y * 2, @divTrunc(key.plan.bm, 32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, @divTrunc(key.plan.bm, 32)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(key.group)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(key.bits)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MX", @intFromBool(key.mx)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SCHED", if (key.plan.sched == .db) 1 else 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_N", @rem((if (key.paired) key.n * 2 else key.n), 64) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "ALIGN_K", @rem(key.k, key.plan.bk) == 0));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BM", key.plan.bm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BK", key.plan.bk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GX", key.plan.gx));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PAD", key.plan.pad));
    if (key.mapped) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "EPI", if (key.paired) 1 + @as(c_int, @intCast(key.limit)) else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ESC", @intCast(key.esc)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "WEIGHTED", key.weighted));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "LUT", key.lut));
    }
    mm_configs.put(key, .{cfg});
    return cfg;
}

/// `limit`: a `swiglu_limit` the epilogue clamps at (whole numbers; 0 = none). `up_off`: the up rows' offset in an
/// expert of a bank fused along its rows (gate rows, then up rows; `w` is then the gate's bank too), else 0.
/// `scales`: the per-expert gate / up scales the epilogue applies (`ExpertScales`).
const Pair = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array = .{ .ctx = null }, limit: u32 = 0, up_off: c_int = 0, scales: ExpertScales = .{} };

/// Per-expert scales `[E]` in x's dtype (ModelOpt NVFP4's global `weight_scale_2`) on the paired kernel's two products:
/// `gate` multiplies the gate before the SiLU (and before a clamp), `up` the up before a clamp, each product rounded
/// to x's dtype first and the scaled value rounded again, as the split path's `scaleExperts` multiply and the fp4
/// decode kernel's GSCALE / USCALE do. Null = none (an MXFP4 bank, or ModelOpt's up scale riding the scores).
pub const ExpertScales = struct {
    gate: ?mlx.mlx_array = null,
    up: ?mlx.mlx_array = null,

    fn bits(self: ExpertScales) u32 {
        return @as(u32, @intFromBool(self.gate != null)) | (@as(u32, @intFromBool(self.up != null)) << 1);
    }

    /// Each scale an `[experts]` vector of `dt`, at least 8 long (MLX binds a shorter array in `constant`).
    fn fits(self: ExpertScales, experts: c_int, dt: mlx.mlx_dtype) bool {
        inline for (.{ self.gate, self.up }) |o| if (o) |a| {
            if (a.ctx == null or mlx.mlx_array_dtype(a) != dt or mlx.mlx_array_ndim(a) != 1 or mlx.getShape(a)[0] != experts or experts < 8) return false;
        };
        return true;
    }
};

/// An MXFP4 bank has no biases; the kernel signature still binds the slot. 16
/// elements: MLX binds an array under 8 in `constant`, not `device`.
var no_bias: mlx.mlx_array = .{ .ctx = null };
pub fn biasArg(bi: mlx.mlx_array) mlx.mlx_array {
    if (bi.ctx != null) return bi;
    if (no_bias.ctx == null) no_bias = mlx.mlx_array_new_data(&@as([16]u16, @splat(0)), &[_]c_int{16}, 1, .bfloat16);
    return no_bias;
}

var no_wt: mlx.mlx_array = .{ .ctx = null };
pub fn wtArg(wt: mlx.mlx_array) mlx.mlx_array {
    if (wt.ctx != null) return wt;
    if (no_wt.ctx == null) no_wt = mlx.mlx_array_new_data(&@as([16]f32, @splat(0)), &[_]c_int{16}, 1, .float32);
    return no_wt;
}

fn launchMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pair: ?Pair, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    return launchMappedWithTiles(x, row_map, w, sc, bi, idx, pair, null, null, bits, group, mx, p, s);
}

fn launchMappedWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pair: ?Pair, table: ?mlx.mlx_array, pre_tiles: ?Tiles, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = mlx.getShape(idx)[0];
    const e = ws[0];
    const up_off: c_int = if (pair) |v| v.up_off else 0;
    const n = ws[1] - up_off;
    const k = xs[2];
    var own_tiles: ?Tiles = null;
    defer if (own_tiles) |t| t.deinit();
    const t = pre_tiles orelse blk: {
        own_tiles = try scanTiles(idx, m, e, p.bm, s);
        break :blk own_tiles.?;
    };
    const params = mlx.mlx_array_new_data(&[_]c_int{ if (pair != null) n * 2 else n, k, up_off }, &[_]c_int{3}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const pw = if (pair) |v| v.w else w;
    const ps = if (pair) |v| v.sc else sc;
    const pb = if (pair) |v| v.bi else bi;
    const sigtab = if (pair) |v| v.sigtab else table orelse biasArg(.{ .ctx = null }); // unread without either
    const esc: ExpertScales = if (pair) |v| v.scales else .{};
    const row_wt: mlx.mlx_array = if (pair) |v| v.row_wt else .{ .ctx = null };
    // An absent scale binds the sigmoid table (a bf16 array past `constant`'s size); ESC keeps it unread.
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), pw, ps, biasArg(pb), t.tiles, t.count, params, sigtab, row_map, esc.gate orelse sigtab, esc.up orelse sigtab, wtArg(row_wt) };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx, .mapped = true, .paired = pair != null, .limit = if (pair) |v| v.limit else 0, .esc = esc.bits(), .weighted = row_wt.ctx != null, .lut = table != null });
    return applyOne(try mapKernel(pair != null), &inputs, cfg, s);
}

fn applyOne(k: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, s: mlx.mlx_stream) !mlx.mlx_array {
    const in_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, k, in_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outs) != 1) return error.MetalKernelBadOutputCount;
    return outputAt(outs, 0);
}

fn outputAt(vec: mlx.mlx_vector_array, index: usize) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, vec, index));
    return out;
}

fn launch(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    return launchWithTiles(x, w, sc, bi, idx, null, bits, group, mx, p, s);
}

fn launchWithTiles(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, bits: u32, group: u32, mx: bool, p: Plan, s: mlx.mlx_stream) !mlx.mlx_array {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const m = xs[0];
    const e = ws[0];
    const n = ws[1];
    const k = xs[2];
    var own_tiles: ?Tiles = null;
    defer if (own_tiles) |t| t.deinit();
    const t = pre_tiles orelse blk: {
        own_tiles = try scanTiles(idx, m, e, p.bm, s);
        break :blk own_tiles.?;
    };
    const params = mlx.mlx_array_new_data(&[_]c_int{ n, k }, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(params);
    const inputs = [_]mlx.mlx_array{ x, w, sc, biasArg(bi), t.tiles, t.count, params };
    const cfg = try mmConfig(.{ .rows = m, .n = n, .k = k, .max_tiles = t.max_tiles, .plan = p, .bits = bits, .group = group, .mx = mx });
    return applyOne(try kernel(false), &inputs, cfg, s);
}

fn canary(key: CanaryKey, s: mlx.mlx_stream) !bool {
    const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
    const rows: c_int = 340;
    const n: c_int = if (key.align_n) 128 else 96;
    const k: c_int = if (key.align_k) 256 else if (key.plan.bk == 128) 320 else 160;
    const w_shape = [_]c_int{ 8, n, k };
    const x_shape = [_]c_int{ rows, 1, k };
    var random_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(random_key);
    try mlx.check(mlx.mlx_random_key(&random_key, 0x2267));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &w_shape, 3, .bfloat16, 0, 0.05, random_key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(@intCast(key.group)), mlx.mlx_optional_int.some(@intCast(key.bits)), modeName(key.mx, key.group), .{}, s));
    const w = try outputAt(q, 0);
    defer _ = mlx.mlx_array_free(w);
    const sc = try outputAt(q, 1);
    defer _ = mlx.mlx_array_free(sc);
    const bi: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(q, 2);
    defer if (bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
    };
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &x_shape, 3, .bfloat16, 0, 0.5, random_key, s));
    var ids_data: [rows]u32 = undefined;
    var pos: usize = 0;
    for (counts, 0..) |count, expert| {
        for (0..count) |_| {
            ids_data[pos] = @intCast(expert);
            pos += 1;
        }
    }
    const ids_shape = [_]c_int{rows};
    const ids = mlx.mlx_array_new_data(&ids_data, &ids_shape, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const got = try launch(x, w, sc, bi, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(got);
    // Stock NAX reads stale activations in a K tail: compare against a dequantized fp32 product there.
    if (@rem(k, 64) != 0) return floatReferenceClose(got, x, w, sc, bi, ids, key.bits, key.group, key.mx, s);
    const ref = try stockGather(x, w, sc, bi, ids, key.bits, key.group, key.mx, s);
    defer _ = mlx.mlx_array_free(ref);
    return arraysEqual(got, ref, s);
}

fn stockGather(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, ids: mlx.mlx_array, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream) !mlx.mlx_array {
    var ref = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_gather_qmm(&ref, x, w, sc, bi, .{}, ids, true, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(@intCast(bits)), modeName(mx, group), .{ .ctx = null }, true, s));
    return ref;
}

/// `got` against a dequantized fp32 gather-matmul, within 1/64 of the reference's peak.
fn floatReferenceClose(got: mlx.mlx_array, x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, ids: mlx.mlx_array, bits: u32, group: u32, mx: bool, s: mlx.mlx_stream) !bool {
    var wd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wd);
    try mlx.check(mlx.mlx_dequantize(&wd, w, sc, bi, mlx.mlx_optional_int.some(@intCast(group)), mlx.mlx_optional_int.some(@intCast(bits)), modeName(mx, group), .{}, .{ .value = .float32, .has_value = true }, s));
    var gathered = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gathered);
    try mlx.check(mlx.mlx_take_axis(&gathered, wd, ids, 0, s));
    var transposed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(transposed);
    const axes = [_]c_int{ 0, 2, 1 };
    try mlx.check(mlx.mlx_transpose_axes(&transposed, gathered, &axes, 3, s));
    var xf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xf);
    try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_matmul(&ref, xf, transposed, s));
    return withinPeak(got, ref, s);
}

/// max |got - ref| within 1/64 of ref's peak.
fn withinPeak(got: mlx.mlx_array, ref: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var gotf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gotf);
    try mlx.check(mlx.mlx_astype(&gotf, got, .float32, s));
    var delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(delta);
    try mlx.check(mlx.mlx_subtract(&delta, gotf, ref, s));
    var abs_delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_delta);
    try mlx.check(mlx.mlx_abs(&abs_delta, delta, s));
    var max_delta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(max_delta);
    try mlx.check(mlx.mlx_max(&max_delta, abs_delta, false, s));
    var abs_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(abs_ref);
    try mlx.check(mlx.mlx_abs(&abs_ref, ref, s));
    var max_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(max_ref);
    try mlx.check(mlx.mlx_max(&max_ref, abs_ref, false, s));
    var err: f32 = 0;
    var scale: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&err, max_delta));
    try mlx.check(mlx.mlx_array_item_float32(&scale, max_ref));
    return std.math.isFinite(err) and err <= scale / 64;
}

/// An FP4 bank is MXFP4 at group 32 (e8m0 scales) or NVFP4 at group 16 (e4m3 scales).
fn modeName(mx: bool, group: u32) [*:0]const u8 {
    return if (!mx) "affine" else if (group == 16) "nvfp4" else "mxfp4";
}

fn armed(key: CanaryKey, s: mlx.mlx_stream) bool {
    if (canaries.get(key)) |ok| return ok;
    // The canary runs inside a prefill forward: an error an earlier op latched belongs to
    // that forward and must reach its `checkError`, so drop only a latch the canary raised.
    const had_error = mlx.errorPending();
    const ok = canary(key, s) catch blk: {
        mlx.dropLatchedErrorUnless(had_error);
        break :blk false;
    };
    canaries.put(std.heap.c_allocator, key, ok) catch return false;
    if (!ok) log.warn("[gather-nax] disabled for {d}-bit group={d} {s} bm={d} bk={d} aligned-N={any} aligned-K={any}: canary mismatch\n", .{ key.bits, key.group, @tagName(key.plan.sched), key.plan.bm, key.plan.bk, key.align_n, key.align_k });
    return ok;
}

/// Sorted rhs indices must be one contiguous run per expert.
pub fn sortedGather(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGather` for a prompt's rows, which keep no stock kernel's bits: it also takes calls of under four rows an
/// expert, which MLX would run as one gather_qmv a row (each row reading its experts' weights again).
pub fn sortedGatherPrompt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGatherPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGatherPromptWithTiles(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherAt(x, w, sc, bi, idx, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

/// Checks whether a bank matches the NAX sorted-gather prompt kernel's dtypes and geometry.
pub fn promptSupported(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, row_map: ?mlx.mlx_array) bool {
    return supported(x, w, sc, bi, idx, bits, group, mx, row_map, true);
}

fn sortedGatherAt(x: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, null, prompt)) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const p = plan(xs[0], ws[0], xs[2], ws[1], false);
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == p.bm) pre_tiles else null;
    const out = try launchWithTiles(x, w, sc, bi, idx, use_tiles, bits, group, mx, p, s);
    if (!engaged_logged) {
        engaged_logged = true;
        log.info("[gather-nax] engaged: {s} bm={d} bk={d} M={d} E={d} N={d} K={d} {s}\n", .{ @tagName(p.sched), p.bm, p.bk, xs[0], ws[0], ws[1], xs[2], modeName(mx, group) });
    }
    return out;
}

fn arraysEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !bool {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, a, b, false, s));
    var same = false;
    try mlx.check(mlx.mlx_array_item_bool(&same, eq));
    return same;
}

fn expectBitEqual(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !void {
    try std.testing.expect(try arraysEqual(a, b, s));
}

fn canaryMapped(key: CanaryKey, paired: bool, weighted: bool, s: mlx.mlx_stream) !bool {
    const rows: c_int = 340;
    const tokens: c_int = 97;
    const experts: c_int = 8;
    const n: c_int = if (key.align_n) 128 else 96;
    const k: c_int = if (key.align_k) 256 else if (key.plan.bk == 128) 320 else 160;
    var random_key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(random_key);
    try mlx.check(mlx.mlx_random_key(&random_key, 0x2267));
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ tokens, 1, k }, 3, .bfloat16, 0, 0.5, random_key, s));
    const counts = [_]u32{ 70, 0, 5, 33, 64, 17, 140, 11 };
    var ids_data: [rows]u32 = undefined;
    var map_data: [rows]u32 = undefined;
    var wt_data: [rows]f32 = undefined;
    var pos: usize = 0;
    for (counts, 0..) |count, expert| {
        for (0..count) |_| {
            ids_data[pos] = @intCast(expert);
            map_data[pos] = @intCast((pos * 7 + 3) % tokens);
            wt_data[pos] = 0.15 + @as(f32, @floatFromInt((pos * 19 + 5) % 97)) * 0.02;
            pos += 1;
        }
    }
    const ids = mlx.mlx_array_new_data(&ids_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const map = mlx.mlx_array_new_data(&map_data, &[_]c_int{rows}, 1, .uint32);
    defer _ = mlx.mlx_array_free(map);
    const row_wt: mlx.mlx_array = if (weighted) mlx.mlx_array_new_data(&wt_data, &[_]c_int{rows}, 1, .float32) else .{ .ctx = null };
    defer if (row_wt.ctx != null) {
        _ = mlx.mlx_array_free(row_wt);
    };
    var x_rep = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_rep);
    try mlx.check(mlx.mlx_take_axis(&x_rep, x, map, 0, s));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_random_normal(&wf, &[_]c_int{ experts, n, k }, 3, .bfloat16, 0, 0.05, random_key, s));
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    const group = mlx.mlx_optional_int.some(@intCast(key.group));
    const bits = mlx.mlx_optional_int.some(@intCast(key.bits));
    try mlx.check(mlx.mlx_quantize(&q, wf, group, bits, modeName(key.mx, key.group), .{}, s));
    const w = try outputAt(q, 0);
    defer _ = mlx.mlx_array_free(w);
    const sc = try outputAt(q, 1);
    defer _ = mlx.mlx_array_free(sc);
    const bi: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(q, 2);
    defer if (bi.ctx != null) {
        _ = mlx.mlx_array_free(bi);
    };
    const gate_ref = try launch(x_rep, w, sc, bi, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(gate_ref);
    if (!paired) {
        const got = try launchMapped(x, map, w, sc, bi, ids, null, key.bits, key.group, key.mx, key.plan, s);
        defer _ = mlx.mlx_array_free(got);
        return arraysEqual(got, gate_ref, s);
    }
    const two = mlx.mlx_array_new_float(2.0);
    defer _ = mlx.mlx_array_free(two);
    var two_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(two_bf16);
    try mlx.check(mlx.mlx_astype(&two_bf16, two, .bfloat16, s));
    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_multiply(&uf, wf, two_bf16, s));
    var uq = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(uq);
    try mlx.check(mlx.mlx_quantize(&uq, uf, group, bits, modeName(key.mx, key.group), .{}, s));
    const uw = try outputAt(uq, 0);
    defer _ = mlx.mlx_array_free(uw);
    const us = try outputAt(uq, 1);
    defer _ = mlx.mlx_array_free(us);
    const ub: mlx.mlx_array = if (key.mx) .{ .ctx = null } else try outputAt(uq, 2);
    defer if (ub.ctx != null) {
        _ = mlx.mlx_array_free(ub);
    };
    const up_ref = try launch(x_rep, uw, us, ub, ids, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(up_ref);
    const sigtab = try @import("mlx_serve").blocks.hc.hc_prefill.sigmoidTable(s);
    const got = try launchMapped(x, map, w, sc, bi, ids, .{ .w = uw, .sc = us, .bi = ub, .sigtab = sigtab, .row_wt = row_wt }, key.bits, key.group, key.mx, key.plan, s);
    defer _ = mlx.mlx_array_free(got);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    var act = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(act);
    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_sigmoid(&sig, gate_ref, s));
    try mlx.check(mlx.mlx_multiply(&act, gate_ref, sig, s));
    try mlx.check(mlx.mlx_multiply(&ref, act, up_ref, s));
    if (!weighted) return arraysEqual(got, ref, s);
    var wt3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt3);
    try mlx.check(mlx.mlx_reshape(&wt3, row_wt, &[_]c_int{ rows, 1, 1 }, 3, s));
    var ref_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_f32);
    try mlx.check(mlx.mlx_multiply(&ref_f32, ref, wt3, s));
    var ref_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_bf16);
    try mlx.check(mlx.mlx_astype(&ref_bf16, ref_f32, .bfloat16, s));
    return arraysEqual(got, ref_bf16, s);
}

fn armedMapped(key: CanaryKey, paired: bool, weighted: bool, s: mlx.mlx_stream) bool {
    const cache = if (!paired) &mapped_canaries else if (weighted) &weighted_canaries else &paired_canaries;
    if (cache.get(key)) |ok| return ok;
    const had_error = mlx.errorPending();
    const ok = canaryMapped(key, paired, weighted, s) catch blk: {
        mlx.dropLatchedErrorUnless(had_error);
        break :blk false;
    };
    cache.put(std.heap.c_allocator, key, ok) catch return false;
    if (!ok) log.warn("[gather-nax] {s} canary mismatch: {d}-bit group={d} {s} bm={d} bk={d}\n", .{ if (!paired) @as([]const u8, "mapped") else if (weighted) "weighted" else "paired", key.bits, key.group, @tagName(key.plan.sched), key.plan.bm, key.plan.bk });
    return ok;
}

fn mappedKey(x: mlx.mlx_array, w: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, paired: bool) CanaryKey {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    const p = plan(mlx.getShape(idx)[0], ws[0], xs[2], ws[1], paired);
    return .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(ws[1], 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
}

pub fn sortedGatherMapped(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, null, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGatherMapped` for a prompt's rows (`sortedGatherPrompt`).
pub fn sortedGatherMappedPrompt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, null, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGatherMappedPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGatherMappedPromptWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, null, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

/// `sortedGatherMappedPromptWithTiles` with a unary activation in the store: `table` holds its BF16 value for each of the
/// 65,536 BF16 patterns, so the result has the bits of the gather and then the activation. Null where the plan has no db tiles.
pub fn sortedGatherMappedActivated(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, table: mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (mlx.mlx_array_dtype(table) != .bfloat16 or mlx.mlx_array_size(table) != 1 << 16) return null;
    return sortedGatherMappedAt(x, row_map, w, sc, bi, idx, table, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

fn sortedGatherMappedAt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, table: ?mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, prompt)) return null;
    const key = mappedKey(x, w, idx, bits, group, mx, false);
    if (table != null and key.plan.sched != .db) return null;
    if (!armed(key, s) or !armedMapped(key, false, false, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == key.plan.bm) pre_tiles else null;
    const out = try launchMappedWithTiles(x, row_map, w, sc, bi, idx, null, table, use_tiles, bits, group, mx, key.plan, s);
    if (!mapped_engaged_logged) {
        mapped_engaged_logged = true;
        log.info("[gather-nax] row map engaged: M={d} E={d} N={d} K={d} {s}\n", .{ mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2], modeName(mx, group) });
    }
    return out;
}

fn validWt(row_wt: ?mlx.mlx_array, idx: mlx.mlx_array) bool {
    const wt = row_wt orelse return true;
    return wt.ctx != null and mlx.mlx_array_dtype(wt) == .float32 and mlx.mlx_array_ndim(wt) == 1 and mlx.getShape(wt)[0] == mlx.getShape(idx)[0];
}

pub fn sortedGateUp(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGateUp` for non-verify calls with under four rows an expert (`sortedGatherPrompt`).
pub fn sortedGateUpPrompt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, null, 0, bits, group, mx, nax_available, true, s);
}

/// `sortedGateUpPrompt` reusing pre-scanned expert tiles when `pre_tiles` matches the chosen `plan.bm`.
pub fn sortedGateUpPromptWithTiles(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, null, pre_tiles, pre_bm, bits, group, mx, nax_available, true, s);
}

var scaled_engaged_logged = false;

/// `sortedGateUp` with each expert's own gate / up scale in the epilogue (`ExpertScales`): the two gathers, the
/// `scaleExperts` multiplies and the SwiGLU (clamped under `limit`) of the split path in one dispatch, bit for bit.
pub fn sortedGateUpScaled(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, scales: ExpertScales, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, scales, null, null, 0, bits, group, mx, nax_available, false, s);
}

/// `sortedGateUp` with per-row routing weights `row_wt` (`[M]` f32) multiplied into the rounded activation.
pub fn sortedGateUpWeighted(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpAll(x, row_map, w, sc, bi, up_w, up_sc, up_bi, idx, sigtab, limit, .{}, row_wt, null, 0, bits, group, mx, nax_available, false, s);
}

/// The paired gather over two banks with the per-expert scales `scales` and the per-row weights `row_wt` (null: none).
fn sortedGateUpAll(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, up_w: mlx.mlx_array, up_sc: mlx.mlx_array, up_bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, scales: ExpertScales, row_wt: ?mlx.mlx_array, pre_tiles: ?Tiles, pre_bm: c_int, bits: u32, group: u32, mx: bool, nax_available: bool, prompt: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, prompt) or !supported(x, up_w, up_sc, up_bi, idx, bits, group, mx, row_map, prompt)) return null;
    if (!std.mem.eql(c_int, mlx.getShape(w), mlx.getShape(up_w)) or @rem(mlx.getShape(w)[1], 32) != 0) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != .bfloat16 or mlx.mlx_array_size(sigtab) != 65536) return null;
    if (!scales.fits(mlx.getShape(w)[0], mlx.mlx_array_dtype(x))) return null;
    if (!validWt(row_wt, idx)) return null;
    const weighted = row_wt != null;
    const key = mappedKey(x, w, idx, bits, group, mx, true);
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const use_tiles = if (pre_tiles != null and pre_bm == key.plan.bm) pre_tiles else null;
    const out = try launchMappedWithTiles(x, row_map, w, sc, bi, idx, .{ .w = up_w, .sc = up_sc, .bi = up_bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit, .scales = scales }, null, use_tiles, bits, group, mx, key.plan, s);
    if (scales.bits() != 0) {
        if (!scaled_engaged_logged) {
            scaled_engaged_logged = true;
            log.info("[gather-nax] paired SwiGLU engaged with per-expert scales (gate={} up={} limit={d}): M={d} E={d} N={d} K={d} {s}\n", .{ scales.gate != null, scales.up != null, limit, mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2], modeName(mx, group) });
        }
    } else if (!paired_engaged_logged) {
        paired_engaged_logged = true;
        log.info("[gather-nax] paired SwiGLU engaged: M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], mlx.getShape(w)[0], mlx.getShape(w)[1], mlx.getShape(x)[2] });
    }
    return out;
}

/// `sortedGateUp` over one bank `[E, 2 n, K]` holding each expert's gate rows then its up rows, for a prompt's rows
/// (`sortedGatherPrompt`): `[M, 1, n]`, the SwiGLU of the two products.
pub fn sortedGateUpFused(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpFusedWithWt(x, row_map, w, sc, bi, idx, sigtab, null, limit, bits, group, mx, nax_available, s);
}

/// `sortedGateUpFused` with per-row routing weights `row_wt` (`[M]` f32) multiplied into the rounded activation.
pub fn sortedGateUpFusedWeighted(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    return sortedGateUpFusedWithWt(x, row_map, w, sc, bi, idx, sigtab, row_wt, limit, bits, group, mx, nax_available, s);
}

fn sortedGateUpFusedWithWt(x: mlx.mlx_array, row_map: mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, sigtab: mlx.mlx_array, row_wt: ?mlx.mlx_array, limit: u32, bits: u32, group: u32, mx: bool, nax_available: bool, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!nax_available or !mlx.streamIsGpu(s)) return null;
    if (!supported(x, w, sc, bi, idx, bits, group, mx, row_map, true)) return null;
    if (sigtab.ctx == null or mlx.mlx_array_dtype(sigtab) != .bfloat16 or mlx.mlx_array_size(sigtab) != 65536) return null;
    if (!validWt(row_wt, idx)) return null;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(x);
    if (@rem(ws[1], 64) != 0) return null;
    const n = @divExact(ws[1], 2);
    const weighted = row_wt != null;
    const p = fusedPlan(mlx.getShape(idx)[0], ws[0], xs[2], n, bits, group, weighted, device_mod.device());
    const key: CanaryKey = .{ .plan = p, .bits = bits, .group = group, .align_n = @rem(n, 64) == 0, .align_k = @rem(xs[2], p.bk) == 0, .mx = mx };
    if (!armed(key, s) or !armedMapped(key, false, false, s) or !armedMapped(key, true, weighted, s)) return null;
    const out = try launchMapped(x, row_map, w, sc, bi, idx, .{ .w = w, .sc = sc, .bi = bi, .sigtab = sigtab, .row_wt = row_wt orelse .{ .ctx = null }, .limit = limit, .up_off = n }, bits, group, mx, p, s);
    if (!paired_engaged_logged) {
        paired_engaged_logged = true;
        log.info("[gather-nax] paired SwiGLU engaged (fused bank): M={d} E={d} N={d} K={d}\n", .{ mlx.getShape(idx)[0], ws[0], n, xs[2] });
    }
    return out;
}

fn fusedPlan(rows: c_int, experts: c_int, k: c_int, n: c_int, bits: u32, group: u32, weighted: bool, dev: device_mod.Device) Plan {
    if (weighted and experts == 384 and k == 5120 and n == 2304 and
        (bits == 2 or bits == 3) and (group == 64 or group == 128) and dev.gen == 17 and dev.dies == 2)
    {
        if (rows == 3328 * 6 or rows == 4096 * 6)
            return .{ .sched = .seg, .bm = 96, .bk = 128, .gx = 32, .pad = 0 };
        if (rows == 8192 * 6)
            return .{ .sched = .seg, .bm = if (bits == 2) 128 else 160, .bk = 128, .gx = 32, .pad = if (bits == 3 and group == 128) 8192 else 0 };
        const tail: c_int = if (bits == 3) 640 else 512;
        if (rows >= 256 * 6 and rows <= tail * 6)
            return .{ .sched = .db, .bm = 32, .bk = 64, .gx = 32, .pad = 0 };
    }
    return plan(rows, experts, k, n, true);
}
