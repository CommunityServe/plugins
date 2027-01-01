//! `Model.kvb_mix` (`Options.kvb_mix`): the absorbed MLA's kv_b matmuls (the absorb `q_nope x W_uk` and the un-absorb
//! `o_lat x W_uv`) read kv_b's halves as stored (fp16) inside the kernel, f32 activations and f32 accumulation, instead
//! of MLX's f32 matmul on an f32 copy of the halves made every forward (2.1 GB of copies a decode token at Hy4's size).
//! Affine Hy4.1 also reads its BF16 halves directly at decode, verify and tiled prompt widths under `Switches.bf16`.
//! The same math as the option-off path, and its bits:
//! - one row (decode): `kernels/kvb_gemv.metal`, MLX's `gemv_t` (the kernel MLX runs for a one-row f32 matmul) with
//!   the matrix read as fp16, in MLX's per-output order;
//! - more rows (a verify window, a prompt chunk) with TF32 on (the engine's default): `kernels/kvb_nax.metal`, MLX's
//!   NAX GEMM (the kernel MLX runs there) at the tile sizes MLX picks for the device (the K block fitted to the
//!   absorb's 192, `fitK`: the same sums), the weight tiles loaded from fp16;
//! - more rows with TF32 off: MLX's matmul runs its f32 simdgroup GEMM, which is not copied here: `matmul` declines and
//!   the caller keeps the option-off path.
//! The output is written [rows, H, N] (the un-absorb's next op is that transpose) and returned as the [1, H, rows, N]
//! view the caller reads (`matmul`), or as those rows [1, rows, H, N] (`matmulRows`) for a reader that takes them where
//! they lie (the fused gate's finish, `Config.gate_fused`).
//! `Model.kvb_pf` (`Options.kvb_pf`) takes the same kernels past `verify_max_rows` rows (a prompt chunk), and the
//! absorb there as one launch that writes the attention's query whole (`absorbCat`: the product beside the roped part,
//! in place of the product, a concat and its copies). Same values, bit for bit.
//! `Config.kvb_tile` (needs `kvb_pf`) runs those prompt-chunk launches on `kernels/kvb_tile.metal` where its tiling
//! serves (`tileShape`): a threadgroup takes a block of rows of one head over all N columns, the rows' activations
//! staged once per K slab in threadgroup memory, the absorb's roped part read at its strides (no contiguous copy). Each
//! output fragment gets the NAX GEMM's tensor-unit calls on the same fragments in the same order (the kernel's header
//! says how), so the words are `kvb_nax`'s; elsewhere (other shapes, TF32 off, decode and verify rows) the routes
//! above, unchanged.
//! `Config.kvb_occ` (needs `kvb_tile`) runs the un-absorb's tile launches in the kernel's 32-bit offset form
//! (`Switches.tile_occ`, the kernel's OCC 1): the same loads into the same fragments and the same tensor-unit calls in
//! the same order, so its words; where a staged offset could pass 2^32 elements (the kernel's `a32`, from the strides at
//! launch), the base addressing. The absorb's query launch always takes the base tile kernel (OCC 0).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const device = kit.mlx_device;
const lane_qmm = kit.blocks.qmm.lane_qmm;
const kernelSource = @import("kernels.zig").source;

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;

/// The switches: `mix` (`Model.kvb_mix`) takes decode and verify windows (up to `verify_max_rows` rows), `pf`
/// (`Model.kvb_pf`) the rows past them (prompt chunks), `tile` (`Config.kvb_tile`) the tile kernel there.
/// `tile_occ` (kernels/kvb_tile.metal's OCC 1): the un-absorb's tile launches in the kernel's 32-bit element
/// offsets (`Config.kvb_occ`), else the base kernel; the same words.
/// `half` (`Config.pf_kvb_half`, HY4F_PF_KVB_HALF; NOT EXACT): the tile kernel's launches on fp16 operands
/// (kernels/kvb_tile.metal's HM 1), f32 accumulation.
pub const Switches = struct {
    mix: bool = false,
    pf: bool = false,
    tile: bool = false,
    tile_occ: bool = false,
    half: bool = false,
    bf16: bool = false,
    rowwise: bool = false,
};

/// The most rows a decode or verify window has (glm5_next's HC_PRE_MAX_ROWS; the verify widths 1..16).
pub const verify_max_rows: c_int = 16;

/// Planted faults for the red checks (tests only): the weight's head stride one row short; the accumulators rounded to
/// fp16 after every product (one row) or tile matmul (more rows); `absorbCat`'s roped values taken from the next row;
/// the tile kernel only (`Config.kvb_tile`): its first two K slabs taken in swapped order (`k_order`: the same products
/// summed in another order), the roped part's row stride one element short (`pe_stride`).
/// `occ_rows` (the tile kernel's OCC 1 only): its staged A rows read one row over.
pub const Fault = enum(c_int) { none = 0, head_stride = 1, f16_acc = 2, pe_row = 3, k_order = 4, pe_stride = 5, occ_rows = 6 };
pub var fault: Fault = .none;
/// Tests only: the one-row kernel's product-sum written as `fma()` (MLX's text writes `+= a * b`).
pub var gemv_fma: bool = false;
/// Launches since the process started (tests read them).
pub var gemv_runs: u64 = 0;
pub var nax_runs: u64 = 0;
/// `matmulStored`'s launches (`Options.dfly_kvb16`): on the drafter's bf16 halves, and on its fp16 halves (the
/// turboderp repack's, on the model's fp16 kernel).
pub var nax_bf16_runs: u64 = 0;
pub var nax_dfly16_runs: u64 = 0;
var said_bf16 = false;
var said_dfly16 = false;
pub var cat_runs: u64 = 0;
/// The tile kernel's launches (`Config.kvb_tile`): the un-absorb's (`tile_runs`) and the absorb's query
/// (`tile_cat_runs`).
pub var tile_runs: u64 = 0;
pub var tile_cat_runs: u64 = 0;
/// The tile kernel's launches in its 32-bit offset form (`Switches.tile_occ`).
pub var tile_occ_runs: u64 = 0;
/// The tile kernel's launches on fp16 operands (`Switches.half`).
pub var tile_half_runs: u64 = 0;
var said_half = false;

pub const Route = enum { gemv, nax, mlx };

/// The form `rows` rows of `heads` heads take under `sw`: one row the matrix-vector kernel; more rows MLX's NAX GEMM
/// where MLX runs it (TF32 on, two heads or more: one head can take MLX's split-K); else (or the rows' switch off) MLX
/// itself. MLX-free.
pub fn route(rows: c_int, heads: c_int, tf32: bool, sw: Switches) Route {
    if (!(if (rows <= verify_max_rows) sw.mix else sw.pf)) return .mlx;
    if (rows == 1) return .gemv;
    if (!tf32 or heads < 2) return .mlx;
    return .nax;
}

/// The tile kernel's launch (`Config.kvb_tile`) for a `k`-input, `n`-output weight: `bm` rows of one head a
/// threadgroup (simdgroups of 32 rows), all `n` columns (simdgroups of `sn`, whole 32-column pairs), the activations
/// staged `ks` K values at a time (whole 32-wide K steps). Null where it does not serve (the caller keeps `kvb_nax`): K
/// or N no whole number of 64, or more than 1,024 threads. The absorb's 192 -> 512 takes 32 x 512 blocks (8 simdgroups
/// of 32 x 64), the un-absorb's 512 -> 256 64 x 256 blocks (2 x 4 of 32 x 64). MLX-free.
pub const TileShape = struct { bm: c_int, sn: c_int, ks: c_int };
pub fn tileShape(k: c_int, n: c_int) ?TileShape {
    const p: TileShape = .{ .bm = if (n >= 512) 32 else 64, .sn = 64, .ks = 64 };
    if (k < p.ks or @rem(k, p.ks) != 0 or @rem(p.ks, 32) != 0) return null;
    if (p.sn < 32 or @rem(p.sn, 32) != 0 or n < p.sn or @rem(n, p.sn) != 0) return null;
    if (p.bm < 32 or @rem(p.bm, 32) != 0) return null;
    if (tileThreads(p, n) > 1024 or @as(u64, @intCast(p.bm)) * @as(u64, @intCast(p.ks + 4)) * 4 > 32 << 10) return null;
    return p;
}

/// A tile launch's threads: 32 a simdgroup, `bm / 32` x `n / sn` simdgroups.
pub fn tileThreads(p: TileShape, n: c_int) c_int {
    return 32 * @divTrunc(p.bm, 32) * @divTrunc(n, p.sn);
}

/// Whether the tile kernel takes a `rows`-row launch of a `k` x `n` weight that `route` sends to the NAX GEMM:
/// prompt chunks (past `verify_max_rows`) under `pf` and `tile`, at a shape `tileShape` serves. MLX-free.
pub fn tileServes(rows: c_int, heads: c_int, k: c_int, n: c_int, tf32: bool, sw: Switches) bool {
    return sw.tile and rows > verify_max_rows and route(rows, heads, tf32, sw) == .nax and tileShape(k, n) != null;
}

/// The one-row launch for an `n`-output, `k`-input matrix: MLX's `gemv_t` thread rows `sm` (what fixes an output's
/// sums; mlx/backend/metal/matmul.cpp `gemv_axbpy`, the transposed-matrix branch) and its simdgroups a threadgroup
/// `bn`, 8 columns a lane (one 128-bit load of fp16). MLX-free.
pub const GemvShape = struct { bn: c_int, sm: c_int };
pub fn gemvShape(n: c_int, k: c_int) GemvShape {
    return .{ .bn = if (n >= 2048) 16 else if (n >= 512) 4 else 2, .sm = if (k >= 8192 and n >= 2048) 4 else 8 };
}

/// Columns a one-row threadgroup writes.
pub fn gemvBlockN(p: GemvShape) c_int {
    return p.bn * @divTrunc(32, p.sm) * 8;
}

/// MLX's NAX GEMM tiles for an (m, n, k) problem on a device whose architecture ends in `devc`
/// (`dc`, MLX's `devc`; `steel_matmul_regular_axpby_nax`), and its swizzle. MLX-free.
pub const NaxShape = struct { bm: c_int, bn: c_int, bk: c_int, wm: c_int, wn: c_int, swizzle_log: c_int };
pub fn naxShape(dc: u8, m: c_int, n: c_int, k: c_int) NaxShape {
    var p: NaxShape = .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swizzle_log = 0 };
    if (dc == 's' or dc == 'c') {
        p.bk = if (k >= 8192 and k > m + n) 64 else 256;
        p.bm = 64;
        p.wm = 2;
    } else if (dc == 'd') {
        p = if (n > m) .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .swizzle_log = 0 } else .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swizzle_log = 0 };
    }
    const tm = @divTrunc(m + p.bm - 1, p.bm);
    p.swizzle_log = if (tm <= 3) 0 else 1;
    if (dc == 's' or dc == 'c') p.swizzle_log = 2 else if (dc == 'd') p.swizzle_log = if (m > n) 0 else 2;
    return p;
}

/// The K block for a `k`-input weight: MLX's `bk`, or `k` itself where `k` is a whole number of the tile matmul's 32
/// and below `bk` (the absorb's 192 under MLX's 256: every block then loads unguarded, where MLX's takes the whole K in
/// its guarded remainder loop). The tile matmuls run over K in the same 32-wide steps in the same order either way, so
/// the sums are MLX's bit for bit. MLX-free.
pub fn fitK(bk: c_int, k: c_int) c_int {
    return if (@rem(k, bk) != 0 and @rem(k, 32) == 0 and k < bk) k else bk;
}

/// The last character of the GPU's architecture name (MLX's `devc`), 0 when unknown.
pub fn devc() u8 {
    if (devc_cache) |c| return c;
    var buf: [128]u8 = undefined;
    const arch = device.gpuArchitecture(&buf) orelse "";
    devc_cache = if (arch.len == 0) 0 else arch[arch.len - 1];
    return devc_cache.?;
}
var devc_cache: ?u8 = null;

const GEMV_SOURCE = kernelSource("kvb_gemv.metal");
const NAX_SOURCE = kernelSource("kvb_nax.metal");
const TILE_SOURCE = kernelSource("kvb_tile.metal");
const gemv_body = "kvb_gemv<NK, NN, BN, SM, FMA, FAULT, NH>(x, x_strides, w, out, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);\n";
const nax_body = "kvb_nax<NK, NN, NH, BM, BN, BK, WM, WN, SW, AM != 0, 0, FAULT>(x, x_shape, x_strides, w, (const device float*)nullptr, out, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, threadgroup_position_in_grid);\n";
const cat_body = "kvb_nax<NK, NN, NH, BM, BN, BK, WM, WN, SW, AM != 0, PE, FAULT>(x, x_shape, x_strides, w, pe, out, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, threadgroup_position_in_grid);\n";
const tile_body = "threadgroup kvb_at<HM> kvb_as[BM * (KS + 4)];\nkvb_tile<NK, NN, NH, BM, SN, KS, 0, FAULT, OCC, HM>(x, x_shape, x_strides, w, (const device float*)nullptr, (const constant int64_t*)nullptr, out, kvb_as, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, threadgroup_position_in_grid, thread_index_in_threadgroup);\n";
const tile_cat_body = "threadgroup kvb_at<HM> kvb_as[BM * (KS + 4)];\nkvb_tile<NK, NN, NH, BM, SN, KS, PE, FAULT, OCC, HM>(x, x_shape, x_strides, w, pe, pe_strides, out, kvb_as, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, threadgroup_position_in_grid, thread_index_in_threadgroup);\n";

var gemv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gemv_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var cat_kernel: ?mlx.mlx_fast_metal_kernel = null;
var tile_kernel: ?mlx.mlx_fast_metal_kernel = null;
var tile_cat_kernel: ?mlx.mlx_fast_metal_kernel = null;
var tile_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var tile_cat_bf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var nax_header: ?[:0]const u8 = null;
var tile_header: ?[:0]const u8 = null;
var said_gemv = false;
var said_nax = false;
var said_cat = false;
var said_tile = false;
var said_tile_cat = false;

fn kernelFor(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8, with_pe: bool) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const ins_x = [_][*:0]const u8{ "x", "w" };
    const ins_pe = [_][*:0]const u8{ "x", "w", "pe" };
    const ins: []const [*:0]const u8 = if (with_pe) &ins_pe else &ins_x;
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    // Not row-contiguous: `x` is read at its strides (a slice of the transposed query); `w` is made contiguous below.
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, false, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

fn naxHeader() ![:0]const u8 {
    if (nax_header) |h| return h;
    const h = try std.mem.concatWithSentinel(gpa, u8, &[_][]const u8{ try lane_qmm.prefillHeader(), NAX_SOURCE }, 0);
    nax_header = h;
    return h;
}

fn tileHeader() ![:0]const u8 {
    if (tile_header) |h| return h;
    const h = try std.mem.concatWithSentinel(gpa, u8, &[_][]const u8{ try lane_qmm.prefillHeader(), TILE_SOURCE }, 0);
    tile_header = h;
    return h;
}

/// `x @ w` per head in f32: `x` f32 `[1, H, rows, K]` (any strides), `w` kv_b's half `[1, H, K, N]` in fp16 or bf16. f32
/// `[1, H, rows, N]` (a transposed view of `[1, rows, H, N]`), the option-off path's values bit for bit. Null where
/// it does not serve (off a GPU stream, other dtypes or ranks, `route` = .mlx): the caller runs MLX's matmul.
pub fn matmul(g: *Graph, x: Array, w: Array, sw: Switches) !?Array {
    const rows = (try matmulRows(g, x, w, sw)) orelse return null;
    return try g.transpose(rows, &.{ 0, 2, 1, 3 });
}

/// `matmul`'s product as the launch writes it: f32 `[1, rows, H, N]` row-major (of which `matmul`'s `[1, H, rows, N]`
/// is the transposed view), for a reader that takes the rows where they lie. Null where `matmul` is.
pub fn matmulRows(g: *Graph, x: Array, w: Array, sw: Switches) !?Array {
    const d = check(g, x, w, sw) orelse return null;
    const tf = device.tf32Matmul();
    // Match the reduction order of single-token decode for each verified row.
    const separate = sw.rowwise and sw.mix and sw.bf16 and ops.dtype(w) == .bfloat16 and d.rows <= verify_max_rows;
    const r: Route = if (separate) .gemv else route(d.rows, d.h, tf, sw);
    if (r == .mlx) return null;
    const out = if (tileServes(d.rows, d.h, d.k, d.n, tf, sw)) try launchTile(g, x, w, null, d, sw.tile_occ, sw.half) else try launch(g, r, x, w, null, d);
    return try g.reshape(out, &.{ 1, d.rows, d.h, d.n });
}

/// `Options.dfly_kvb16`: the drafter's `x @ w` with its kv_b half `w` `[1, H, K, N]` as stored, bf16 (our packs) or
/// fp16 (the turboderp repack's), `x` f32 `[1, H, rows, K]` (any strides): the NAX route's kernel
/// (kernels/kvb_nax.metal) with the weight tiles loaded from the stored dtype (exact: the f32 copy's values; fp16 is the
/// model's own kv_b kernel), so the words of MLX's f32 matmul on the f32 copy where MLX runs its NAX GEMM (TF32 on, two
/// heads or more, 2 to `verify_max_rows` rows: the drafter's block). `[1, H, rows, N]` (a transposed view of
/// `[1, rows, H, N]`). Null elsewhere (one row is MLX's f32 gemv; prompt rows, TF32 off, off the GPU, other dtypes):
/// the caller runs MLX's matmul on the widened weight.
pub fn matmulStored(g: *Graph, x: Array, w: Array) !?Array {
    const wt = ops.dtype(w);
    if (wt != .bfloat16 and wt != .float16) return null;
    const d = checkOf(g, x, w, wt) orelse return null;
    if (d.rows < 2 or d.rows > verify_max_rows or route(d.rows, d.h, device.tf32Matmul(), .{ .mix = true }) != .nax) return null;
    const out = try launch(g, .nax, x, w, null, d);
    if (wt == .bfloat16) {
        nax_bf16_runs += 1;
        if (!said_bf16) {
            said_bf16 = true;
            kit.log.info("hy4f: the drafter's kv_b matmuls on the stored bf16 weight in MLX's NAX GEMM engaged ({d} rows, {d} heads, {d} x {d}; the served words)\n", .{ d.rows, d.h, d.k, d.n });
        }
    } else {
        nax_dfly16_runs += 1;
        if (!said_dfly16) {
            said_dfly16 = true;
            kit.log.info("hy4f: the drafter's kv_b matmuls on the stored fp16 weight in MLX's NAX GEMM engaged ({d} rows, {d} heads, {d} x {d}; the served words)\n", .{ d.rows, d.h, d.k, d.n });
        }
    }
    return try g.transpose(try g.reshape(out, &.{ 1, d.rows, d.h, d.n }), &.{ 0, 2, 1, 3 });
}

/// The attention's query of a prompt chunk in one launch (`Model.kvb_pf`): `concat(x @ w, pe)` over the last axis, `x`
/// the query's nope part f32 `[1, H, rows, K]` (any strides), `w` kv_b's k half `[1, H, K, N]` fp16, `pe` its roped
/// part f32 `[1, H, rows, P]` (any strides). f32 `[1, H, rows, N + P]`, bit for bit the option-off path's. Null where
/// it does not serve (decode and verify rows, the NAX GEMM's route not taken, other shapes): the caller composes it.
/// Under `Config.kvb_tile` (`tileServes`) the base tile kernel reads `pe` at its strides; otherwise `kvb_nax` reads it
/// made contiguous.
pub fn absorbCat(g: *Graph, x: Array, w: Array, pe: Array, sw: Switches) !?Array {
    const d = check(g, x, w, sw) orelse return null;
    const tf = device.tf32Matmul();
    if (d.rows <= verify_max_rows or route(d.rows, d.h, tf, sw) != .nax) return null;
    const ps = ops.shape(pe);
    if (ps.len != 4 or ps[0] != 1 or ps[1] != d.h or ps[2] != d.rows or @rem(ps[3], 4) != 0 or ops.dtype(pe) != .float32) return null;
    if (tileServes(d.rows, d.h, d.k, d.n, tf, sw)) return try launchTile(g, x, w, pe, d, false, sw.half);
    return try launch(g, .nax, x, w, try g.contiguous(pe), d);
}

const Dims = struct { h: c_int, rows: c_int, k: c_int, n: c_int };

fn check(g: *Graph, x: Array, w: Array, sw: Switches) ?Dims {
    if (!sw.bf16 or ops.dtype(w) != .bfloat16) return checkOf(g, x, w, .float16);
    const d = checkOf(g, x, w, .bfloat16) orelse return null;
    // Only the exact tiled prompt path is qualified for BF16. Otherwise use the widened MLX reference.
    if (d.rows > verify_max_rows and (sw.half or !tileServes(d.rows, d.h, d.k, d.n, device.tf32Matmul(), sw))) return null;
    return d;
}

/// `check` for a weight stored as `wt` (fp16: the model's kv_b; bf16 or fp16: the drafter's, `matmulStored`).
fn checkOf(g: *Graph, x: Array, w: Array, wt: ops.Dtype) ?Dims {
    if (!mlx.streamIsGpu(g.s)) return null;
    const xs = ops.shape(x);
    const ws = ops.shape(w);
    if (xs.len != 4 or ws.len != 4 or xs[0] != 1 or ws[0] != 1) return null;
    if (ops.dtype(x) != .float32 or ops.dtype(w) != wt) return null;
    const d: Dims = .{ .h = xs[1], .rows = xs[2], .k = xs[3], .n = ws[3] };
    // the one-row kernel writes 8 columns a lane
    if (ws[1] != d.h or ws[2] != d.k or d.rows < 1 or d.k < 1 or d.n < 8 or @rem(d.n, 8) != 0) return null;
    return d;
}

/// One launch of route `r` (`.gemv` or `.nax`): the output `[rows, H, N]`, or with `pe` (`.nax` only) `[1, H, rows,
/// N + P]`. The shapes (K, N, heads, P) are the kernels' template constants: one instantiation per layer kind.
fn launch(g: *Graph, r: Route, x: Array, w: Array, pe: ?Array, d: Dims) !Array {
    const wc = try g.contiguous(w);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const pw: c_int = if (pe) |a| ops.shape(a)[3] else 0;
    if (pe != null)
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, d.h, d.rows, d.n + pw }, 4, .float32))
    else
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ d.rows, d.h, d.n }, 3, .float32));
    var kern: mlx.mlx_fast_metal_kernel = undefined;
    if (r == .gemv) {
        const p = gemvShape(d.n, d.k);
        const block_n = gemvBlockN(p);
        kern = if (ops.dtype(w) == .bfloat16)
            try kernelFor(&gemv_bf16_kernel, "hy4f_kvb_gemv_bf16", gemv_body, GEMV_SOURCE, false)
        else
            try kernelFor(&gemv_kernel, "hy4f_kvb_gemv", gemv_body, GEMV_SOURCE, false);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(d.n + block_n - 1, block_n) * p.bn * 32, d.rows, d.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, p.bn * 32, 1, 1));
        inline for (.{ .{ "NK", d.k }, .{ "NN", d.n }, .{ "NH", d.h }, .{ "BN", p.bn }, .{ "SM", p.sm }, .{ "FMA", @as(c_int, @intFromBool(gemv_fma)) }, .{ "FAULT", @backingInt(fault) } }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
        }
    } else {
        var p = naxShape(devc(), d.rows, d.n, d.k);
        p.bk = fitK(p.bk, d.k);
        const tn = @divTrunc(d.n + p.bn - 1, p.bn);
        const tm = @divTrunc(d.rows + p.bm - 1, p.bm);
        const tile = @as(c_int, 1) << @intCast(p.swizzle_log);
        const tgs = 32 * p.wm * p.wn;
        kern = if (pe != null)
            try kernelFor(&cat_kernel, "hy4f_kvb_cat", cat_body, try naxHeader(), true)
        else if (ops.dtype(w) == .bfloat16)
            try kernelFor(&nax_bf16_kernel, "hy4f_kvb_nax_bf16", nax_body, try naxHeader(), false)
        else
            try kernelFor(&nax_kernel, "hy4f_kvb_nax", nax_body, try naxHeader(), false);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tn * tile * tgs, @divTrunc(tm + tile - 1, tile), d.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tgs, 1, 1));
        inline for (.{ .{ "NK", d.k }, .{ "NN", d.n }, .{ "NH", d.h }, .{ "BM", p.bm }, .{ "BN", p.bn }, .{ "BK", p.bk }, .{ "WM", p.wm }, .{ "WN", p.wn }, .{ "SW", p.swizzle_log }, .{ "AM", @as(c_int, @intFromBool(@rem(d.rows, p.bm) == 0)) }, .{ "FAULT", @backingInt(fault) } }) |kv| {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
        }
        if (pe != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PE", pw));
    }
    const ins_x = [_]Array{ x, wc };
    const ins_pe = [_]Array{ x, wc, pe orelse x };
    const inputs: []const Array = if (pe != null) &ins_pe else &ins_x;
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    const out = try g.adopt(a);
    if (r == .gemv) {
        gemv_runs += 1;
        if (!said_gemv) {
            said_gemv = true;
            kit.log.info("hy4f: kv_b read as stored ({s}) in the one-row kernel ({d} heads, {d} x {d})\n", .{ @tagName(ops.dtype(w)), d.h, d.k, d.n });
        }
    } else if (pe != null) {
        cat_runs += 1;
        if (!said_cat) {
            said_cat = true;
            kit.log.info("hy4f: a prompt chunk's query in one launch, kv_b read as stored ({d} rows, {d} heads, {d} x {d} + {d})\n", .{ d.rows, d.h, d.k, d.n, pw });
        }
    } else {
        nax_runs += 1;
        if (!said_nax) {
            said_nax = true;
            kit.log.info("hy4f: kv_b read as stored in MLX's NAX GEMM ({d} rows, {d} heads, {d} x {d})\n", .{ d.rows, d.h, d.k, d.n });
        }
    }
    return out;
}

/// The tile kernel's launch (`kernels/kvb_tile.metal`, at `tileShape`): the output `[rows, H, N]`, or with `pe` (read
/// at its strides) `[1, H, rows, N + P]`; `occ` the kernel's 32-bit offset form (OCC 1). The shapes (K, N, heads, P) and the tiling
/// are template constants.
fn launchTile(g: *Graph, x: Array, w: Array, pe: ?Array, d: Dims, occ: bool, half: bool) !Array {
    const p = tileShape(d.k, d.n) orelse return error.KvbTileShape;
    if (occ) tile_occ_runs += 1;
    if (half) {
        tile_half_runs += 1;
        if (!said_half) {
            said_half = true;
            kit.log.info("hy4f: HY4F_PF_KVB_HALF: a prompt chunk's kv_b tile launches on fp16 operands, f32 accumulation (NOT EXACT; {d} rows, {d} heads, {d} x {d})\n", .{ d.rows, d.h, d.k, d.n });
        }
    }
    const wc = try g.contiguous(w);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const pw: c_int = if (pe) |a| ops.shape(a)[3] else 0;
    if (pe != null)
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, d.h, d.rows, d.n + pw }, 4, .float32))
    else
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ d.rows, d.h, d.n }, 3, .float32));
    const bf16 = ops.dtype(w) == .bfloat16;
    const kern = if (pe != null)
        if (bf16) try kernelFor(&tile_cat_bf16_kernel, "hy4f_kvb_tile_cat_bf16", tile_cat_body, try tileHeader(), true) else try kernelFor(&tile_cat_kernel, "hy4f_kvb_tile_cat", tile_cat_body, try tileHeader(), true)
    else if (bf16)
        try kernelFor(&tile_bf16_kernel, "hy4f_kvb_tile_bf16", tile_body, try tileHeader(), false)
    else
        try kernelFor(&tile_kernel, "hy4f_kvb_tile", tile_body, try tileHeader(), false);
    const nt = tileThreads(p, d.n);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nt, @divTrunc(d.rows + p.bm - 1, p.bm), d.h));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nt, 1, 1));
    inline for (.{ .{ "NK", d.k }, .{ "NN", d.n }, .{ "NH", d.h }, .{ "BM", p.bm }, .{ "SN", p.sn }, .{ "KS", p.ks }, .{ "FAULT", @backingInt(fault) }, .{ "OCC", @as(c_int, @intFromBool(occ)) }, .{ "HM", @as(c_int, @intFromBool(half)) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    if (pe != null) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "PE", pw));
    const ins_x = [_]Array{ x, wc };
    const ins_pe = [_]Array{ x, wc, pe orelse x };
    const inputs: []const Array = if (pe != null) &ins_pe else &ins_x;
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    const out = try g.adopt(a);
    if (pe != null) {
        tile_cat_runs += 1;
        if (!said_tile_cat) {
            said_tile_cat = true;
            kit.log.info("hy4f: a prompt chunk's query on the tile kernel ({d} rows, {d} heads, {d} x {d} + {d}; blocks of {d} rows, simdgroups of 32 x {d}, K slabs of {d}), the roped part read at its strides\n", .{ d.rows, d.h, d.k, d.n, pw, p.bm, p.sn, p.ks });
        }
    } else {
        tile_runs += 1;
        if (!said_tile) {
            said_tile = true;
            kit.log.info("hy4f: a prompt chunk's un-absorb on the tile kernel ({d} rows, {d} heads, {d} x {d}; blocks of {d} rows, simdgroups of 32 x {d}, K slabs of {d})\n", .{ d.rows, d.h, d.k, d.n, p.bm, p.sn, p.ks });
        }
    }
    return out;
}

// ── MLX-free tests ──

const testing = std.testing;

test "hy4f kvbmix: the switches route: kvb_mix up to 16 rows (one row the matrix-vector kernel, more MLX's NAX GEMM with TF32 on), kvb_pf past 16; MLX with TF32 off or one head" {
    const mix: Switches = .{ .mix = true };
    const pf: Switches = .{ .pf = true };
    const both: Switches = .{ .mix = true, .pf = true };
    try testing.expectEqual(Route.gemv, route(1, 64, true, mix));
    try testing.expectEqual(Route.gemv, route(1, 32, false, mix));
    try testing.expectEqual(Route.nax, route(2, 64, true, mix));
    try testing.expectEqual(Route.nax, route(16, 32, true, mix));
    try testing.expectEqual(Route.mlx, route(17, 32, true, mix));
    try testing.expectEqual(Route.mlx, route(16, 64, true, pf));
    try testing.expectEqual(Route.mlx, route(1, 64, true, pf));
    try testing.expectEqual(Route.nax, route(17, 64, true, pf));
    try testing.expectEqual(Route.nax, route(3584, 32, true, both));
    try testing.expectEqual(Route.mlx, route(3584, 64, false, both));
    try testing.expectEqual(Route.mlx, route(16, 64, false, both));
    try testing.expectEqual(Route.mlx, route(16, 1, true, both));
    try testing.expectEqual(Route.mlx, route(1, 64, true, .{}));
}

test "hy4f kvbmix: the launch shapes are MLX's at Hy4's sizes" {
    // absorb 192 -> 512, un-absorb 512 -> 256: MLX's gemv_t 8 thread rows of 4 lanes; 128 and 64 columns a
    // threadgroup, so 4 threadgroups a head
    try testing.expectEqual(GemvShape{ .bn = 4, .sm = 8 }, gemvShape(512, 192));
    try testing.expectEqual(GemvShape{ .bn = 2, .sm = 8 }, gemvShape(256, 512));
    try testing.expectEqual(@as(c_int, 128), gemvBlockN(gemvShape(512, 192)));
    try testing.expectEqual(@as(c_int, 64), gemvBlockN(gemvShape(256, 512)));
    try testing.expectEqual(GemvShape{ .bn = 16, .sm = 4 }, gemvShape(4096, 8192));
    // an M5 Max ('s'): 64 x 128 tiles over 2 x 4 simdgroups, BK 256, swizzle 2
    try testing.expectEqual(NaxShape{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swizzle_log = 2 }, naxShape('s', 3584, 512, 192));
    try testing.expectEqual(NaxShape{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swizzle_log = 0 }, naxShape('g', 6, 256, 512));
    try testing.expectEqual(NaxShape{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swizzle_log = 1 }, naxShape('g', 3584, 256, 512));
    try testing.expectEqual(NaxShape{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2, .swizzle_log = 2 }, naxShape('d', 6, 256, 512));
    // the K block: the absorb's 192 whole (unguarded), the un-absorb's 512 as MLX's; a K that is no whole number of 32
    // keeps MLX's
    try testing.expectEqual(@as(c_int, 192), fitK(256, 192));
    try testing.expectEqual(@as(c_int, 192), fitK(512, 192));
    try testing.expectEqual(@as(c_int, 256), fitK(256, 512));
    try testing.expectEqual(@as(c_int, 256), fitK(256, 200));
    try testing.expectEqual(@as(c_int, 64), fitK(64, 192));
    try testing.expectEqual(NaxShape{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swizzle_log = 0 }, naxShape('d', 3584, 256, 512));
}

test "hy4f kvbmix: the tile kernel takes prompt chunks the NAX GEMM takes, at shapes whose tiling serves: Hy4's absorb and un-absorb, not decode or verify rows, not TF32 off, not K or N off 64" {
    const tile: Switches = .{ .mix = true, .pf = true, .tile = true };
    try testing.expectEqual(TileShape{ .bm = 32, .sn = 64, .ks = 64 }, tileShape(192, 512).?);
    try testing.expectEqual(TileShape{ .bm = 64, .sn = 64, .ks = 64 }, tileShape(512, 256).?);
    try testing.expectEqual(@as(c_int, 256), tileThreads(tileShape(192, 512).?, 512));
    try testing.expectEqual(@as(c_int, 256), tileThreads(tileShape(512, 256).?, 256));
    for ([_]c_int{ 17, 33, 1024, 3125, 3584, 8192 }) |rows| for ([_]c_int{ 32, 64 }) |h| {
        try testing.expect(tileServes(rows, h, 192, 512, true, tile));
        try testing.expect(tileServes(rows, h, 512, 256, true, tile));
        try testing.expect(!tileServes(rows, h, 192, 512, false, tile));
        try testing.expect(!tileServes(rows, h, 192, 512, true, .{ .mix = true, .pf = true }));
        try testing.expect(!tileServes(rows, h, 192, 512, true, .{ .mix = true, .tile = true }));
    };
    for ([_]c_int{ 1, 6, 16 }) |rows| try testing.expect(!tileServes(rows, 64, 192, 512, true, tile));
    try testing.expect(!tileServes(3584, 1, 192, 512, true, tile));
    // the proof packs' small shapes keep kvb_nax
    try testing.expect(tileShape(8, 16) == null);
    try testing.expect(tileShape(16, 8) == null);
    try testing.expect(tileShape(96, 512) == null);
    try testing.expect(tileShape(192, 480) == null);
}
