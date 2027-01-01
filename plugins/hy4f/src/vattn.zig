//! `Model.verify_attn` (`Options.verify_attn`, exact): decode and verify forwards (1 to 8 rows) run the absorbed core's
//! ops between its two matmuls in one launch (kernels/vsoftmax.metal): the scale, the mask, the sink column and MLX's
//! softmax, in MLX's own code and order. The score and PV matmuls stay MLX's calls on the same arrays, so the core's
//! words are the composed path's (`model.foldedCore`, `model.gatherCore`).
//! - The sliding band (`model.foldedCoreWindow`): the composed path's 2 aranges, 4 mask ops, the scale, 2 broadcast
//!   copies, the where, the sink concat and the softmax (11 launches a layer) become 1. Taken where the window is full
//!   (the view's `L` keys are `window - 1 + rows`), so `L` is a constant per row count; the first positions keep the
//!   composed path.
//! - The indexer's gathered rows (`model.gatherCoreSelOn`): the scale, the where, the sink concat and the softmax
//!   (4 launches) become 1.
//! Prompt forwards (more than `max_rows` rows) never take it. Off the GPU, or past MLX's single-row softmax (axis 4096),
//! the launch declines and the composed path runs.
//! `Model.verify_idx` (with `Model.pf_host`): the indexer's query side for the same rows (kernels/idx_qprep.metal,
//! `model.verifyLogits`): the rope of the query's last dims (MLX's fast::rope statements, as turboexl3's qrope kernel
//! holds them), the concat, and the head weights' scale and transpose copy (4 to 5 launches) in one.
//! (The score matmul after it needs no folding: MLX already folds its 16 heads into the GEMM's rows, matmul.cpp's
//! batch collapse for a broadcast B.)
//! `Model.verify_gemm` (with `Model.verify_attn`): the gathered core's score and PV matmuls at 2 to `max_rows` rows on
//! the indexer's cache rows in place (kernels/gather_nax.metal, gather_nax_header.metal: MLX's regular NAX GEMM, the
//! kernel its batched f32 matmuls run with TF32 on, with only B's fragment load changed), so the core's `take` copy
//! (28 MB at 6 rows) and its re-reads go; the words are MLX's.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Array = ops.Array;
const Graph = ops.Graph;

const SOURCE = @embedFile("kernels/vsoftmax.metal");
const QPREP_SOURCE = @embedFile("kernels/idx_qprep.metal");
const GATHER_SOURCE = @embedFile("kernels/gather_nax.metal");
const GATHER_HEADER = @embedFile("kernels/gather_nax_header.metal");
const sparse_sk = @import("sparse_sk.zig");
const kvb_mix = @import("kvb_mix.zig");
const gpa = std.heap.c_allocator;

/// The most rows a forward may have to take the launch (`model.nax_min_rows`: wider forwards are prompt chunks).
pub const max_rows: c_int = 8;
/// MLX's single-row softmax serves rows up to this length (softmax.cpp `SOFTMAX_LOOPED_LIMIT`); the kernel copies it.
pub const max_axis: c_int = 4096;

/// Planted faults for the red checks (tests only), the kernel's codes.
pub const Fault = enum(c_int) {
    none = 0,
    /// The next head's sink.
    next_sink = 1,
    /// The mask one key off: the window without the query's own key, or the next slot's valid flag.
    mask_shift = 2,
    /// Each thread's partial sum in reverse order: a summation-order change only.
    sum_order = 3,
};

/// The threads of one row's threadgroup at `axis` values: MLX's (softmax.cpp: 32 x ceil(ceil(axis / 4) / 32)). MLX-free.
pub fn threads(axis: c_int) c_int {
    const reads = @divTrunc(axis + 3, 4);
    return 32 * @divTrunc(reads + 31, 32);
}

/// Whether the launch serves `heads` heads and `rows` query rows over `keys` keys. MLX-free.
pub fn serves(heads: c_int, rows: c_int, keys: c_int) bool {
    return heads >= 1 and rows >= 1 and rows <= max_rows and keys >= 1 and keys + 1 <= max_axis;
}

/// The key mask: the sliding window from positions, or the gathered slots' valid flags.
pub const Mask = union(enum) {
    /// Key j of row i reads where `kpos0 + j <= qpos0 + i` and `qpos0 + i - (kpos0 + j) < w`.
    window: struct { qpos0: c_int, kpos0: c_int, w: c_int },
    /// Key j of row i reads where `valid[i, j]` (bool `[rows, keys]`).
    sel: Array,
};

var win_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sel_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Launches since the process started (the proofs read them).
pub var window_runs: u64 = 0;
pub var sel_runs: u64 = 0;
var said = false;

fn kernelFor(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, src: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const outs: []const [*:0]const u8 = &.{"out"};
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// The softmax probabilities `[.., keys + 1]` f32 (the sink last) of the raw scores `scores` f32 (the score matmul's
/// output before its scale): `[1, heads x rows, keys]` head-major for a window mask (`model.foldedCore`'s layout),
/// `[rows, heads, keys]` query-major for a gathered selection (`model.gatherCore`'s). `sinks` f32, `heads` values.
/// The words are those of the composed path's `multiply`, `where`, sink `concat` and `softmax`. Null where the launch
/// declines (`serves`, off the GPU, not f32).
pub fn probs(g: *Graph, scores: Array, sinks: Array, scale: f32, heads: c_int, rows: c_int, mask: Mask, fault: Fault) !?Array {
    if (!mlx.streamIsGpu(g.s)) return null;
    const sh = ops.shape(scores);
    if (sh.len != 3 or ops.dtype(scores) != .float32 or ops.dtype(sinks) != .float32) return null;
    const keys = sh[2];
    if (!serves(heads, rows, keys)) return null;
    const sel = mask == .sel;
    if (sel) {
        if (sh[0] != rows or sh[1] != heads) return null;
        const vs = ops.shape(mask.sel);
        if (vs.len != 2 or vs[0] != rows or vs[1] != keys or ops.dtype(mask.sel) != .bool_) return null;
    } else if (sh[0] != 1 or sh[1] != heads * rows) return null;
    const axis = keys + 1;
    const tg = threads(axis);
    const kern = if (sel)
        try kernelFor(&sel_kernel, "hy4f_vsoftmax_sel", &.{ "scores", "sinks", "scale", "valid" }, "#define VSM_SEL\n" ++ SOURCE)
    else
        try kernelFor(&win_kernel, "hy4f_vsoftmax_win", &.{ "scores", "sinks", "scale", "dims" }, SOURCE);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ sh[0], sh[1], axis }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, heads * rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    const w: c_int = if (sel) 0 else mask.window.w;
    inline for (.{ .{ "NH", heads }, .{ "NQ", rows }, .{ "NK", keys }, .{ "NA", axis }, .{ "WIN", w }, .{ "FAULT", @intFromEnum(fault) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    const sv = [1]f32{scale};
    const last = if (sel) mask.sel else blk: {
        const dims = [2]i32{ mask.window.qpos0, mask.window.kpos0 };
        break :blk try g.fromSlice(i32, &dims, &.{2});
    };
    const ins: []const Array = &.{ scores, try g.reshape(sinks, &.{heads}), try g.fromSlice(f32, &sv, &.{1}), last };
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    const out = try g.adopt(a);
    if (sel) sel_runs += 1 else window_runs += 1;
    if (!said) {
        said = true;
        kit.log.info("hy4f: a decode or verify core's scale, mask, sink and softmax in one launch engaged ({d} heads, {d} rows, {d} keys; MLX's words)\n", .{ heads, rows, keys });
    }
    return out;
}

// ── `Model.verify_idx`: the indexer's query side ──

/// `qprep`'s planted faults (tests only), the kernel's codes.
pub const QFault = enum(c_int) {
    none = 0,
    /// MLX's non-traditional (NeoX) pairs.
    neox = 1,
    /// The rope's position one row late.
    pos_shift = 2,
};

/// log2(theta) as MLX's rope takes its base (rope.cpp: `std::log2` of the float base): the f32 nearest log2 of the
/// f32 `theta` from its f64 log2 (turboexl3 qrope.zig `log2Base`, held word for word there at Hy4's thetas). MLX-free.
pub fn log2Base(theta: f32) f32 {
    return @floatCast(@log2(@as(f64, theta)));
}

/// The indexer's roped query `q` f32 `[heads, rows, dim]` and its scaled head weights `w` f32 `[heads, rows]`.
pub const Query = struct { q: Array, w: Array };

var qprep_kernel: ?mlx.mlx_fast_metal_kernel = null;
pub var qprep_runs: u64 = 0;
var said_q = false;

/// The indexer's query side in one launch (kernels/idx_qprep.metal) from its two projections' outputs: `qm` f32
/// `[rows, heads x dim]` (`q_resid @ query_projection`) and `hwm` f32 `[rows, heads]` (`x @ head_weight_projection`):
/// `q` its heads first, the last `rope` dims roped at `qpos0 + row` (MLX's fast::rope, traditional, base `theta`,
/// scale 1), `w` = `hwm` transposed times `scale`. The words of `model.indexerQueryFrom`'s q and `model.headWeights`.
/// Null off the GPU, past `max_rows` rows or not f32.
pub fn qprep(g: *Graph, qm: Array, hwm: Array, scale: f32, qpos0: c_int, heads: c_int, dim: c_int, rope: c_int, theta: f32, fault: QFault) !?Query {
    if (!mlx.streamIsGpu(g.s)) return null;
    const qs = ops.shape(qm);
    const ws = ops.shape(hwm);
    if (qs.len != 2 or ws.len != 2 or ops.dtype(qm) != .float32 or ops.dtype(hwm) != .float32) return null;
    const rows = qs[0];
    if (rows < 1 or rows > max_rows or heads < 1 or qs[1] != heads * dim or ws[0] != rows or ws[1] != heads) return null;
    if (rope < 2 or @mod(rope, 2) != 0 or rope > dim or @mod(dim - rope, 2) != 0) return null;
    const kern = if (qprep_kernel) |k| k else blk: {
        const in_names: []const [*:0]const u8 = &.{ "qm", "hwm", "sc", "off" };
        const inv = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
        defer _ = mlx.mlx_vector_string_free(inv);
        const out_names: []const [*:0]const u8 = &.{ "q", "w" };
        const onv = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
        defer _ = mlx.mlx_vector_string_free(onv);
        const k = mlx.mlx_fast_metal_kernel_new("hy4f_idx_qprep", inv, onv, QPREP_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        qprep_kernel = k;
        break :blk k;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ heads, rows, dim }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ heads, rows }, 2, .float32));
    const tx: c_int = @min(dim, 128);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dim, rows, heads));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tx, 1, 1));
    const lb: c_int = @bitCast(log2Base(theta));
    inline for (.{ .{ "NH", heads }, .{ "NQ", rows }, .{ "HD", dim }, .{ "ROPE", rope }, .{ "LOG2B", lb }, .{ "FAULT", @intFromEnum(fault) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    const sv = [1]f32{scale};
    const ov0 = [1]i32{qpos0};
    const ins: []const Array = &.{ qm, hwm, try g.fromSlice(f32, &sv, &.{1}), try g.fromSlice(i32, &ov0, &.{1}) };
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var out: [2]Array = undefined;
    for (&out, 0..) |*o, i| {
        var a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a, ov, i));
        o.* = try g.adopt(a);
    }
    qprep_runs += 1;
    if (!said_q) {
        said_q = true;
        kit.log.info("hy4f: a decode or verify indexer query's rope, concat and head weights in one launch engaged ({d} heads, {d} rows; MLX's words)\n", .{ heads, rows });
    }
    return .{ .q = out[0], .w = out[1] };
}

// ── `Model.verify_gemm`: the indexed core's GEMMs on the gathered rows in place ──

/// The gathered GEMMs' planted faults (tests only), the kernel's codes.
pub const GemmFault = enum(c_int) {
    none = 0,
    /// K summed in two halves, then added: a summation-order change only.
    k_split = 1,
    /// Every gathered row index one lower (clamped at 0).
    row_shift = 2,
};

/// Whether MLX's f32 matmuls of the gathered core run its regular NAX GEMM here for `rows` query rows: MLX's
/// `use_nax` (the tensor units and TF32 on: `kit.mlx_device.tf32Matmul`) and a batch of 2 or more (matmul.cpp: no
/// batch collapse with B's batch stride non-zero; split-K needs a batch of 1).
pub fn gemmServes(rows: c_int) bool {
    return rows >= 2 and rows <= max_rows and kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable() and kit.mlx_device.tf32Matmul();
}

var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemm_header: ?[:0]const u8 = null;
pub var gemm_runs: u64 = 0;
var said_g = false;

fn gemmKernel() !mlx.mlx_fast_metal_kernel {
    if (gemm_kernel) |k| return k;
    const h = gemm_header orelse blk: {
        const made = try std.mem.concatWithSentinel(gpa, u8, &[_][]const u8{ try kit.blocks.qmm.lane_qmm.prefillHeader(), GATHER_HEADER }, 0);
        gemm_header = made;
        break :blk made;
    };
    const in_names: []const [*:0]const u8 = &.{ "a", "keys", "idx" };
    const inv = mlx.mlx_vector_string_new_data(in_names.ptr, in_names.len);
    defer _ = mlx.mlx_vector_string_free(inv);
    const out_names: []const [*:0]const u8 = &.{"y"};
    const onv = mlx.mlx_vector_string_new_data(out_names.ptr, out_names.len);
    defer _ = mlx.mlx_vector_string_free(onv);
    const k = mlx.mlx_fast_metal_kernel_new("hy4f_gather_nax", inv, onv, GATHER_SOURCE, h, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    gemm_kernel = k;
    return k;
}

/// `y` f32 `[batch, nm, nn]`: batch b's `a` (rows `nm` of `nk`, row stride `lda`, batch stride `sa`) times its
/// gathered matrix (`trans_b`: its `nn` rows' `nk` values transposed; else its `nk` rows' first `nn` values), the
/// gathered dense rows `keys` `[T, ldk]` at `idx` `[batch, w]` int32, on MLX's tiles for the shape and device
/// (`kvb_mix.naxShape`, the regular NAX GEMM's).
fn gatherGemm(g: *Graph, a: Array, keys: Array, idx: Array, batch: c_int, nm: c_int, nn: c_int, nk: c_int, lda: c_int, sa: c_int, trans_b: bool, w: c_int, ldk: c_int, fault: GemmFault) !Array {
    const p = kvb_mix.naxShape(kvb_mix.devc(), nm, nn, nk);
    const tiles_m = @divTrunc(nm + p.bm - 1, p.bm);
    const tiles_n = @divTrunc(nn + p.bn - 1, p.bn);
    const tile = @as(c_int, 1) << @intCast(p.swizzle_log);
    const tm_g = @divTrunc(tiles_m + tile - 1, tile);
    const tn_g = tiles_n * tile;
    const kern = try gemmKernel();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ batch, nm, nn }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tn_g * 32, tm_g * p.wn, batch * p.wm));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, p.wn, p.wm));
    inline for (.{
        .{ "NM", nm },                                          .{ "NN", nn },                                          .{ "NK", nk },
        .{ "LDA", lda },                                        .{ "SA", sa },                                          .{ "BM", p.bm },
        .{ "BN", p.bn },                                        .{ "BK", p.bk },                                        .{ "WM", p.wm },
        .{ "WN", p.wn },                                        .{ "SWZ", p.swizzle_log },                              .{ "TILES_M", tiles_m },
        .{ "TILES_N", tiles_n },                                .{ "ALIGN_M", @intFromBool(@rem(nm, p.bm) == 0) },      .{ "ALIGN_N", @intFromBool(@rem(nn, p.bn) == 0) },
        .{ "ALIGN_K", @intFromBool(@rem(nk, p.bk) == 0) },      .{ "TRANS_B", @intFromBool(trans_b) },                  .{ "LDK", ldk },
        .{ "W", w },                                            .{ "FAULT", @intFromEnum(fault) },
    }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    const ins: []const Array = &.{ a, keys, idx };
    const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&o, ov, 0));
    gemm_runs += 1;
    if (!said_g) {
        said_g = true;
        kit.log.info("hy4f: the gathered core's GEMMs read the indexer's rows in place engaged ({d} rows, {d} heads, {d} slots; MLX's NAX GEMM, its words)\n", .{ batch, nm, w });
    }
    return g.adopt(o);
}

fn gemmInputsOk(keys: Array, idx: Array, rows: c_int, w: c_int) bool {
    const ks = ops.shape(keys);
    const is = ops.shape(idx);
    return gemmServes(rows) and ks.len == 2 and is.len == 2 and is[0] == rows and is[1] == w and sparse_sk.cacheType(ops.dtype(keys)) and ops.dtype(idx) == .int32;
}

/// `model.gatherCore`'s raw scores `[n, heads, w]` (its `matmul(qn, rows^T)` before the scale) from the queries `q`
/// f32 `[heads, n, dk]`, the dense cache rows `keys` `[T, dk]` and the selection `idx` int32 `[n, w]` (clamped into
/// the cache), the rows read in place. Null where `gemmServes` declines.
pub fn gatherScores(g: *Graph, q: Array, keys: Array, idx: Array, fault: GemmFault) !?Array {
    const qs = ops.shape(q);
    if (qs.len != 3 or ops.dtype(q) != .float32) return null;
    const heads = qs[0];
    const n = qs[1];
    const dk = qs[2];
    const w = ops.shape(idx)[ops.shape(idx).len - 1];
    if (!gemmInputsOk(keys, idx, n, w) or ops.shape(keys)[1] != dk) return null;
    return try gatherGemm(g, q, keys, idx, n, heads, w, dk, n * dk, dk, true, w, dk, fault);
}

/// `model.gatherCore`'s latent output `[n, heads, lat]` (its `matmul(probs, rows[.., :lat])`) from the softmax
/// output `sm` f32 `[n, heads, w + 1]` (the sink last, its first `w` columns read), the dense cache rows `keys`
/// `[T, dk]` and the selection `idx` int32 `[n, w]`, the rows read in place. Null where `gemmServes` declines.
pub fn gatherPv(g: *Graph, sm: Array, keys: Array, idx: Array, lat: c_int, fault: GemmFault) !?Array {
    const ss = ops.shape(sm);
    if (ss.len != 3 or ops.dtype(sm) != .float32) return null;
    const n = ss[0];
    const heads = ss[1];
    const w = ss[2] - 1;
    if (!gemmInputsOk(keys, idx, n, w) or lat > ops.shape(keys)[1]) return null;
    return try gatherGemm(g, sm, keys, idx, n, heads, lat, w, w + 1, heads * (w + 1), false, w, ops.shape(keys)[1], fault);
}

// ── MLX-free tests ──

const testing = std.testing;

test "hy4f vattn: the row threadgroup is MLX's softmax's, the launch takes decode and verify rows up to MLX's single-row softmax" {
    // Hy4: the sliding band's 511 + 6 keys and the sink: 518 values, 130 readers, 5 simdgroups; the gathered 2048 + 1
    try testing.expectEqual(@as(c_int, 160), threads(518));
    try testing.expectEqual(@as(c_int, 544), threads(2049));
    try testing.expectEqual(@as(c_int, 32), threads(1));
    try testing.expectEqual(@as(c_int, 32), threads(128));
    try testing.expectEqual(@as(c_int, 64), threads(129));
    try testing.expectEqual(@as(c_int, 1024), threads(4096));
    try testing.expect(serves(64, 6, 517) and serves(32, 6, 2048) and serves(2, 1, 12) and serves(32, 8, 4095));
    try testing.expect(!serves(32, 9, 2048) and !serves(32, 0, 2048) and !serves(0, 6, 2048) and !serves(32, 6, 4096) and !serves(32, 6, 0));
}

test "hy4f vattn: the rope base is MLX's float log2 of the base" {
    // Hy4's indexer theta 1e7: log2 = 23.2534966..., the f32 nearest
    try testing.expectEqual(@as(f32, @floatCast(@log2(@as(f64, 1e7)))), log2Base(1e7));
    try testing.expect(@abs(log2Base(1e7) - 23.253496) < 1e-5);
}
