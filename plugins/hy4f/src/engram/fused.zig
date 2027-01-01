//! An Engram layer's update on the plugin's kernels, in place of `layer.applyRows`' op chain (the prologue, then about
//! 45 MLX launches), bit for bit that chain's output on the served path:
//! - `update` (`Opts.gemv`, decode and verify rows: 1 ..= 6 tokens): three launches;
//! - `prompt` (`Opts.pf`, prompt rows: 7 tokens and more): the prologue, MLX's own two matmuls (its
//!   `linear`'s, on the f32 copies or on the joined bf16 weight's slices widened in the call) and the epilogue.
//! The launches:
//! - the prologue (kernels/engram_pro.metal; every path's, the op chain's too, `embedding`): the gather by slot, each
//!   row's trellis decode in registers (trellis.zig: the mul1 codebook, the row scale and its hash head's bias, fp16 as
//!   exllamav3's `ngram_dequant`) and the per-head RMSNorm * n_head, its sum of squares MLX's own row sum in MLX's order,
//!   to the lookup's embedding `[T, E]` f32;
//! - `update`'s projections, the H key projections and the value projection as one bf16 weight `[(H + 1) D, E]` as
//!   stored, on the kernel MLX's f32 matmul takes for that shape with only the weight load changed (each bf16 widened
//!   in the fragment or row load to the f32 MLX's f32 copy holds): at 1 row MLX's f32 gemv (kernels/engram_gemv1.metal),
//!   at 2 ..= 6 rows with TF32 on MLX's regular NAX GEMM (kernels/engram_nax.metal, the tensor op fed the fragments MLX
//!   feeds it), else MLX's own matmuls over the widened weight (TF32 off, or a shape MLX sends elsewhere);
//! - the epilogue (kernels/engram_epi.metal): the biases, the key, value and query norms, the dot, the gate and the
//!   update of the streams, each sum MLX's row sum in MLX's order, each elementwise step MLX's op.
//! Each sum's order is MLX's at any row count (its row kernels at fewer and at 32 rows and more keep one per-row order),
//! so the prologue and epilogue serve both. The proofs (engram/gpu_test.zig, src/engram_gemv_test.zig) hold 0 differing
//! words against both switches off at Hy4's geometry and the proof pack's, with TF32 off and on (gpu-test-tf32); the
//! prologue's decode is held against the host decode (trellis.zig) and exllamav3's CUDA output, and its head norm
//! against MLX's ops on the decoded rows (`decoded`). Standalone dequant, requant or casts left on the path: none for
//! the rows (decoded in the prologue's registers); `update`'s none (the bf16 weights widen in registers); `prompt`'s
//! the joined weight's widening under `Opts.gemv` (MLX's f32 matmul reads f32), none on the copies.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const hc = @import("../hc.zig");
const kernelSource = @import("../kernels.zig").source;
const store_mod = @import("store.zig");
const trellis = @import("trellis.zig");

const Array = ops.Array;
const Graph = ops.Graph;

/// The most rows `update` takes: the verify's. `prompt` takes more.
pub const max_rows: u32 = 6;

/// The planted defects the tests must catch: each moves words off MLX's. A sum in another order (the prologue's head
/// norms, the epilogue's row sums, the gemv's products: four reads added last to first), the prologue's decode without
/// the tail bite (`pro_wrap`: element 0's previous symbol read as 0) or with the next head's bias (`pro_head`), the NAX
/// GEMM's K in two halves accumulated apart, the epilogue's 128-bit stream load with two lanes swapped (`epi_vec`: only
/// rows of more than 64 take that load); and the load seeing every joined weight as not 16-byte aligned
/// (`layer.Engram.openWith`'s fallback). Never set outside the tests.
pub const Fault = enum { none, pro_order, pro_wrap, pro_head, epi_order, epi_vec, gemv_order, nax_k_split, misaligned };
pub var fault: Fault = .none;

/// Kernel launches so far (the prologue, the projections, the epilogue); the tests count them.
pub var launches: std.atomic.Value(u64) = .init(0);
/// Projection steps that took MLX's matmuls (`update`'s with TF32 off or a shape MLX sends to another kernel, every
/// `prompt`'s); the tests count them.
pub var mlx_projections: std.atomic.Value(u64) = .init(0);

/// One layer's projections under the switch: `w` bf16 `[(H + 1) D, E]` as stored (the H key projections, then the
/// value projection), `b` f32 `[(H + 1) D]` (their biases widened, exact).
pub const Joined = struct { w: Array, b: Array };

/// `prompt`'s projections: the joined weight (`Opts.gemv`), or the f32 copies the switch off keeps (`w_k`
/// `[H D, E]`, `b_k` `[H D]`, `w_v` `[D, E]`, `b_v` `[D]`).
pub const Proj = union(enum) {
    joined: Joined,
    copies: struct { w_k: Array, b_k: Array, w_v: Array, b_v: Array },
};

/// The small tensors the prologue and epilogue read, f32 as the load keeps them: `n_head` `[N, hd]`, `n_key`,
/// `n_query`, `scales` `[H, D]`, `gamma` `[D]`; and `bias` `[N, hd]` f16, the table's head biases as stored.
pub const Small = struct { n_head: Array, bias: Array, n_key: Array, n_query: Array, scales: Array, gamma: Array, signed_int8: bool = false };

/// The geometry: N heads of `hd`, H streams of D.
pub const Geo = struct { n: c_int, hd: c_int, d: c_int, h: c_int };

/// The kernels' f32 constants, each as `applyRows` makes it: [0] the norms' eps; [1] 1 / hd and [2] 1 / D, MLX's
/// `mean` normalizer (the reciprocal in f64, cast to f32: mlx/backend/common/common.cpp `NumberOfElements`); [3]
/// 1 / sqrt(D), f32 arithmetic as `applyRows`' scalar; [4] the gate's floor.
pub fn consts(hd: c_int, d: c_int, eps: f32, gate_floor: f32) [5]f32 {
    return .{
        eps,
        @floatCast(1.0 / @as(f64, @floatFromInt(hd))),
        @floatCast(1.0 / @as(f64, @floatFromInt(d))),
        1.0 / @sqrt(@as(f32, @floatFromInt(d))),
        gate_floor,
    };
}

/// MLX's row-reduce threadgroup for rows of `row` (mlx/backend/metal/reduce.cpp `threadgroup_size_from_row_size`).
pub fn rowReduceThreads(row: c_int) c_int {
    if (row <= 512) return 32;
    if (row <= 1024) return 128;
    const t = @divTrunc(@divTrunc(row + 3, 4) + 31, 32) * 32;
    return @min(1024, t);
}

/// The epilogue's threadgroup: MLX's row-reduce threadgroup for rows of D (rows of 64 and fewer: its
/// `row_reduce_small` sums each row in one thread; 32 threads hold the row's elements).
pub fn epiThreads(d: c_int) c_int {
    return if (d <= 64) 32 else rowReduceThreads(d);
}

/// MLX's regular NAX GEMM's tiles and swizzle on this device for an `[m, n]` output over `k`
/// (mlx/backend/metal/matmul.cpp `steel_matmul_regular_axpby_nax`; `arch` the last letter of MLX's GPU architecture).
pub const NaxPlan = struct { bm: c_int, bn: c_int, bk: c_int, wm: c_int, wn: c_int, swz: c_int, tiles_m: c_int, tiles_n: c_int };

pub fn naxPlan(arch: u8, m: c_int, n: c_int, k: c_int) NaxPlan {
    var p: NaxPlan = .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swz = 0, .tiles_m = 0, .tiles_n = 0 };
    if (arch == 's' or arch == 'c') {
        p.bk = if (k >= 8192 and k > m + n) 64 else 256;
        p.bm = 64;
        p.wm = 2;
    } else if (arch == 'd') {
        if (n > m) {
            p.bm = 128;
            p.bn = 64;
            p.wm = 4;
            p.wn = 2;
        } else {
            p.bm = 64;
            p.bn = 128;
            p.wm = 2;
            p.wn = 4;
        }
    }
    p.tiles_n = @divTrunc(n + p.bn - 1, p.bn);
    p.tiles_m = @divTrunc(m + p.bm - 1, p.bm);
    p.swz = if (p.tiles_m <= 3) 0 else 1;
    if (arch == 's' or arch == 'c') p.swz = 2 else if (arch == 'd') p.swz = if (m > n) 0 else 2;
    return p;
}

/// Whether MLX's f32 matmul of `[m, k]` by a transposed `[n, k]` takes its regular NAX GEMM: NAX with TF32 on
/// (`kit.mlx_device.tf32Matmul`, MLX's `use_nax` for f32), 2 rows and more (1 is its gemv), not its NAX split-K
/// (matmul.cpp `steel_matmul_axpby`'s case 3; cases 1 and 2 need NAX off or a non-f32 output).
pub fn naxRegular(m: c_int, n: c_int, k: c_int) bool {
    if (m < 2 or !kit.mlx_device.tf32Matmul()) return false;
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}

/// MLX's f32 gemv tiles for 1 row against a transposed `[n, k]` (matmul.cpp `gemv_axbpy`, the non-transposed matrix
/// kernel), null where it reduces across simdgroups (BN > 1, which engram_gemv1.metal does not copy).
pub const GemvPlan = struct { bm: c_int, sm: c_int, sn: c_int, tm: c_int, tn: c_int };

pub fn gemvPlan(n: c_int, k: c_int) ?GemvPlan {
    var p: GemvPlan = .{ .bm = if (n >= 4096) 8 else 4, .sm = 1, .sn = 32, .tm = 4, .tn = 4 };
    if (k <= 64) {
        p.bm = 1;
        p.sm = 8;
        p.sn = 4;
    } else if (k >= 16 * n) return null;
    if (n < p.tm) p.tm = 1;
    return p;
}

var arch_cache: ?u8 = null;

/// The last letter of MLX's GPU architecture (`architecture` in its device info: `metal::Device::get_architecture`).
fn archLast() u8 {
    if (arch_cache) |a| return a;
    const dev = mlx.mlx_device_new_type(.gpu, 0);
    defer _ = mlx.mlx_device_free(dev);
    var info = mlx.mlx_device_info_new();
    defer _ = mlx.mlx_device_info_free(info);
    var a: u8 = 0;
    if (mlx.mlx_device_info_get(&info, dev) == 0) {
        var cstr: [*:0]const u8 = undefined;
        if (mlx.mlx_device_info_get_string(&cstr, info, "architecture") == 0) {
            const s = std.mem.span(cstr);
            if (s.len > 0) a = s[s.len - 1];
        }
    }
    arch_cache = a;
    return a;
}

fn naxSame(a: NaxPlan, b: NaxPlan) bool {
    return a.bm == b.bm and a.bn == b.bn and a.bk == b.bk and a.wm == b.wm and a.wn == b.wn;
}

const HEADER = kernelSource("small_gemv_header.metal");
const NAX_HEADER = kernelSource("engram_nax_header.metal");
const PRO_SOURCE = kernelSource("engram_pro.metal");
const EPI_SOURCE = kernelSource("engram_epi.metal");
const NAX_SOURCE = kernelSource("engram_nax.metal");
const GEMV1_SOURCE = kernelSource("engram_gemv1.metal");
var pro_kernel: ?hc.Kernel = null;
var epi_kernel: ?hc.Kernel = null;
var nax_kernel: ?hc.Kernel = null;
var gemv1_kernel: ?hc.Kernel = null;

/// Whether the kernels take `streams` (`[..., T, H, D]` of f32, bf16 or f16) of `geo`: the table's rows of 96 (the
/// prologue's one width) and both grids within an int.
fn takesShape(tokens: u32, streams: Array, geo: Geo) bool {
    if (tokens == 0 or geo.hd != trellis.row_dim) return false;
    const t: u64 = tokens;
    if (t * @as(u64, @intCast(geo.n)) * 32 > std.math.maxInt(c_int)) return false;
    if (t * @as(u64, @intCast(geo.h)) * @as(u64, @intCast(epiThreads(geo.d))) > std.math.maxInt(c_int)) return false;
    return switch (ops.dtype(streams)) {
        .float32, .bfloat16, .float16 => true,
        else => false,
    };
}

/// Whether `update` takes `streams` at `tokens` rows of `geo` (1 ..= `max_rows`).
pub fn takes(tokens: u32, streams: Array, geo: Geo) bool {
    return tokens <= max_rows and takesShape(tokens, streams, geo);
}

/// Whether `prompt` takes `streams` at `tokens` rows of `geo` (more than `max_rows`).
pub fn takesPrompt(tokens: u32, streams: Array, geo: Geo) bool {
    return tokens > max_rows and takesShape(tokens, streams, geo);
}

/// The projections' matmul `emb @ w^T` without the biases (MLX's `linear` adds them after it), as the epilogue reads
/// it: row t's H keys at `k + t * k_ld`, its value at `v + t * v_ld + v_off` (one joined `[T, (H + 1) D]` bound to both,
/// or MLX's two matmuls' own outputs).
const Y = struct { k: Array, v: Array, k_ld: c_int, v_ld: c_int, v_off: c_int };

/// `update`'s projections over the joined weight `w` on the kernel MLX takes for them (the module's doc).
fn project(c: *Graph, emb: Array, w: Array, T: c_int, geo: Geo) !Y {
    const E = geo.n * geo.hd;
    const DH = geo.h * geo.d;
    const NJ = DH + geo.d;
    if (T == 1) {
        const pj = gemvPlan(NJ, E);
        const pk = gemvPlan(DH, E);
        const pv = gemvPlan(geo.d, E);
        if (pj != null and pk != null and pv != null and pj.?.sn == pk.?.sn and pj.?.sn == pv.?.sn) {
            const p = pj.?;
            const k = try hc.kernel(&gemv1_kernel, "hy4_engram_gemv1", &.{ "x", "w" }, &.{"y"}, GEMV1_SOURCE, HEADER);
            var out: [1]Array = undefined;
            const sh = [_]c_int{ 1, NJ };
            const ints = [_]hc.IntArg{ .{ "K", E }, .{ "N", NJ }, .{ "BM", p.bm }, .{ "SM", p.sm }, .{ "SN", p.sn }, .{ "TM", p.tm }, .{ "TN", p.tn }, .{ "FAULT", @intFromBool(fault == .gemv_order) } };
            const per_tg = p.bm * p.sm * p.tm;
            const n_tgp = @divTrunc(NJ + per_tg - 1, per_tg);
            try hc.launch(c, k, &.{ emb, w }, &.{.{ .shape = &sh, .dt = .float32 }}, .{ n_tgp * 32, 1, p.bm }, .{ 32, 1, p.bm }, &.{}, &ints, &out);
            _ = launches.fetchAdd(1, .monotonic);
            return .{ .k = out[0], .v = out[0], .k_ld = NJ, .v_ld = NJ, .v_off = DH };
        }
    } else if (naxRegular(T, DH, E) and naxRegular(T, geo.d, E) and naxRegular(T, NJ, E) and @rem(DH, naxPlan(archLast(), T, NJ, E).bn) == 0) {
        const a = archLast();
        const p = naxPlan(a, T, NJ, E);
        if (naxSame(p, naxPlan(a, T, DH, E)) and naxSame(p, naxPlan(a, T, geo.d, E))) {
            const k = try hc.kernel(&nax_kernel, "hy4_engram_nax", &.{ "x", "w" }, &.{"y"}, NAX_SOURCE, NAX_HEADER);
            var out: [1]Array = undefined;
            const sh = [_]c_int{ T, NJ };
            const tile = @as(c_int, 1) << @intCast(p.swz);
            const tm_g = @divTrunc(p.tiles_m + tile - 1, tile);
            const tn_g = p.tiles_n * tile;
            const ints = [_]hc.IntArg{
                .{ "M", T },                                   .{ "N", NJ },                                 .{ "K", E },
                .{ "BM", p.bm },                               .{ "BN", p.bn },                              .{ "BK", p.bk },
                .{ "WM", p.wm },                               .{ "WN", p.wn },                              .{ "SWZ", p.swz },
                .{ "TILES_M", p.tiles_m },                     .{ "TILES_N", p.tiles_n },                    .{ "ALIGN_M", @intFromBool(@rem(T, p.bm) == 0) },
                .{ "ALIGN_N", @intFromBool(@rem(NJ, p.bn) == 0) }, .{ "ALIGN_K", @intFromBool(@rem(E, p.bk) == 0) }, .{ "FAULT", @intFromBool(fault == .nax_k_split) },
            };
            try hc.launch(c, k, &.{ emb, w }, &.{.{ .shape = &sh, .dt = .float32 }}, .{ tn_g * 32, tm_g * p.wn, p.wm }, .{ 32, p.wn, p.wm }, &.{}, &ints, &out);
            _ = launches.fetchAdd(1, .monotonic);
            return .{ .k = out[0], .v = out[0], .k_ld = NJ, .v_ld = NJ, .v_off = DH };
        }
    }
    // MLX's own matmuls (its `linear`'s) over the widened weight: exact by construction
    return mlxProject(c, emb, try c.astype(try c.sliceAxis(w, 0, 0, DH), .float32), try c.astype(try c.sliceAxis(w, 0, DH, NJ), .float32), geo);
}

/// MLX's own matmuls `emb @ w_k^T`, `emb @ w_v^T` (its `linear`'s, f32 weights), each its own output.
fn mlxProject(c: *Graph, emb: Array, w_k: Array, w_v: Array, geo: Geo) !Y {
    _ = mlx_projections.fetchAdd(1, .monotonic);
    const yk = try c.matmul(emb, try c.transpose(w_k, &.{ 1, 0 }));
    const yv = try c.matmul(emb, try c.transpose(w_v, &.{ 1, 0 }));
    return .{ .k = yk, .v = yv, .k_ld = geo.h * geo.d, .v_ld = geo.d, .v_off = 0 };
}

/// The batch's rows of the layer and the kernels' constants as arrays in `c`: `rows` uint16 `[U, 49]` as the table
/// holds them, `heads` uint8 `[U]`, `slot` uint32 `[T N]`, `keep` f32 `[T]`.
const Rows = struct { rows: Array, heads: Array, slot: Array, keep: Array, consts: Array };

fn rowsOf(c: *Graph, geo: Geo, eps: f32, gate_floor: f32, T: c_int, lr: *const store_mod.LayerRows, keep: []const f32) !Rows {
    const U: c_int = @intCast(lr.uniq.len);
    const cv = consts(geo.hd, geo.d, eps, gate_floor);
    return .{
        .rows = try c.adopt(mlx.mlx_array_new_data(lr.rows.ptr, &[_]c_int{ U, trellis.words }, 2, .uint16)),
        .heads = try c.adopt(mlx.mlx_array_new_data(lr.heads.ptr, &[_]c_int{U}, 1, .uint8)),
        .slot = try c.adopt(mlx.mlx_array_new_data(lr.slot.ptr, &[_]c_int{T * geo.n}, 1, .uint32)),
        .keep = try c.adopt(mlx.mlx_array_new_data(keep.ptr, &[_]c_int{T}, 1, .float32)),
        .consts = try c.fromSlice(f32, &cv, &.{cv.len}),
    };
}

/// The prologue's two outputs: the lookup's embedding (`.emb`, f32 `[T, E]`), or the decoded rows themselves (`.rows`,
/// f16 `[T N, hd]`: the tests' view of the decode).
const ProMode = enum(c_int) { emb = 0, rows = 1 };

fn prologue(c: *Graph, r: Rows, sm: Small, geo: Geo, T: c_int, mode: ProMode) !Array {
    const pk = try hc.kernel(&pro_kernel, "hy4_engram_pro", &.{ "rows", "heads", "slot", "bias", "n_head", "consts" }, &.{"emb"}, PRO_SOURCE, HEADER);
    var emb: [1]Array = undefined;
    const emb_sh = if (mode == .emb) [_]c_int{ T, geo.n * geo.hd } else [_]c_int{ T * geo.n, geo.hd };
    const flt: c_int = switch (fault) {
        .pro_order => 1,
        .pro_wrap => 2,
        .pro_head => 3,
        else => 0,
    };
    const pro_ints = [_]hc.IntArg{ .{ "N", geo.n }, .{ "MODE", @intFromEnum(mode) }, .{ "FAULT", flt }, .{ "ENGRAM_I8", @intFromBool(sm.signed_int8) } };
    const dt: ops.Dtype = if (mode == .emb) .float32 else .float16;
    try hc.launch(c, pk, &.{ r.rows, r.heads, r.slot, sm.bias, sm.n_head, r.consts }, &.{.{ .shape = &emb_sh, .dt = dt }}, .{ T * geo.n * 32, 1, 1 }, .{ 32, 1, 1 }, &.{}, &pro_ints, &emb);
    _ = launches.fetchAdd(1, .monotonic);
    return emb[0];
}

/// The lookup's embedding `[T, E]` f32 of the layer's rows `lr` (the prologue alone): `layer.applyRows`' op chain
/// starts from it.
pub fn embedding(g: *Graph, sm: Small, geo: Geo, eps: f32, gate_floor: f32, tokens: u32, lr: *const store_mod.LayerRows, keep: []const f32) !Array {
    const T: c_int = @intCast(tokens);
    var c = g.scope();
    defer c.deinit();
    const r = try rowsOf(&c, geo, eps, gate_floor, T, lr, keep);
    return g.keep(try prologue(&c, r, sm, geo, T, .emb));
}

/// The layer's rows `lr` as the prologue decodes them, f16 `[T N, hd]` (row t N + n: token t's row of head n): the
/// tests' view of the decode, which the served path never writes out.
pub fn decoded(g: *Graph, sm: Small, geo: Geo, tokens: u32, lr: *const store_mod.LayerRows, keep: []const f32) !Array {
    const T: c_int = @intCast(tokens);
    var c = g.scope();
    defer c.deinit();
    const r = try rowsOf(&c, geo, 0, 0, T, lr, keep);
    return g.keep(try prologue(&c, r, sm, geo, T, .rows));
}

/// The epilogue: the biases (`bk` `[H D]`, `bv` `[D]` f32), the norms, the gate and the streams' update, in the streams'
/// dtype and shape.
fn epilogue(c: *Graph, y: Y, bk: Array, bv: Array, r: Rows, sm: Small, geo: Geo, T: c_int, streams: Array) !Array {
    const tpg = epiThreads(geo.d);
    const ek = try hc.kernel(&epi_kernel, "hy4_engram_epi", &.{ "yk", "yv", "x", "keep", "bk", "bv", "n_key", "n_query", "scales", "gamma_w", "consts" }, &.{"out"}, EPI_SOURCE, HEADER);
    var out: [1]Array = undefined;
    const vec = geo.d > 64 and @rem(geo.d, 4) == 0 and @rem(y.k_ld, 4) == 0 and @rem(y.v_ld, 4) == 0 and @rem(y.v_off, 4) == 0;
    const flt: c_int = switch (fault) {
        .epi_order => 1,
        .epi_vec => 2,
        else => 0,
    };
    const epi_ints = [_]hc.IntArg{
        .{ "D", geo.d },                                .{ "H", geo.h },                       .{ "TPG", tpg },
        .{ "LOOPED_KH", @intFromBool(T * geo.h < 32) }, .{ "LOOPED_V", @intFromBool(T < 32) }, .{ "YK_LD", y.k_ld },
        .{ "YV_LD", y.v_ld },                           .{ "YV_OFF", y.v_off },                .{ "VEC", @intFromBool(vec) },
        .{ "FAULT", flt },
    };
    try hc.launch(c, ek, &.{ y.k, y.v, streams, r.keep, bk, bv, sm.n_key, sm.n_query, sm.scales, sm.gamma, r.consts }, &.{.{ .shape = ops.shape(streams), .dt = ops.dtype(streams) }}, .{ T * geo.h * tpg, 1, 1 }, .{ tpg, 1, 1 }, &.{.{ "T", ops.dtype(streams) }}, &epi_ints, &out);
    _ = launches.fetchAdd(1, .monotonic);
    return out[0];
}

/// The streams after the layer's update at 1 ..= `max_rows` rows (`takes` holds; the caller has checked the streams'
/// shape against `geo` and `tokens`), in `g`, in the streams' dtype and shape: `lr` the batch's rows of the layer,
/// `keep` its mask.
pub fn update(g: *Graph, j: Joined, sm: Small, geo: Geo, eps: f32, gate_floor: f32, tokens: u32, lr: *const store_mod.LayerRows, keep: []const f32, streams: Array) !Array {
    const T: c_int = @intCast(tokens);
    var c = g.scope();
    defer c.deinit();
    const r = try rowsOf(&c, geo, eps, gate_floor, T, lr, keep);
    const emb = try prologue(&c, r, sm, geo, T, .emb);
    const y = try project(&c, emb, j.w, T, geo);
    const HD = geo.h * geo.d;
    const bk = try c.sliceAxis(j.b, 0, 0, HD);
    const bv = try c.sliceAxis(j.b, 0, HD, HD + geo.d);
    return g.keep(try epilogue(&c, y, bk, bv, r, sm, geo, T, streams));
}

/// The streams after the layer's update at prompt rows (`takesPrompt` holds; the caller has checked the streams' shape
/// against `geo` and `tokens`), in `g`, in the streams' dtype and shape: the prologue, MLX's two matmuls on `p`'s f32
/// weights (the joined weight's slices widened in the call, as `layer.applyRows`' chain), the epilogue.
pub fn prompt(g: *Graph, p: Proj, sm: Small, geo: Geo, eps: f32, gate_floor: f32, tokens: u32, lr: *const store_mod.LayerRows, keep: []const f32, streams: Array) !Array {
    const T: c_int = @intCast(tokens);
    var c = g.scope();
    defer c.deinit();
    const r = try rowsOf(&c, geo, eps, gate_floor, T, lr, keep);
    const emb = try prologue(&c, r, sm, geo, T, .emb);
    const HD = geo.h * geo.d;
    const NJ = HD + geo.d;
    var y: Y = undefined;
    var bk: Array = undefined;
    var bv: Array = undefined;
    switch (p) {
        .joined => |j| {
            y = try mlxProject(&c, emb, try c.astype(try c.sliceAxis(j.w, 0, 0, HD), .float32), try c.astype(try c.sliceAxis(j.w, 0, HD, NJ), .float32), geo);
            bk = try c.sliceAxis(j.b, 0, 0, HD);
            bv = try c.sliceAxis(j.b, 0, HD, NJ);
        },
        .copies => |w| {
            y = try mlxProject(&c, emb, w.w_k, w.w_v, geo);
            bk = w.b_k;
            bv = w.b_v;
        },
    }
    return g.keep(try epilogue(&c, y, bk, bv, r, sm, geo, T, streams));
}
