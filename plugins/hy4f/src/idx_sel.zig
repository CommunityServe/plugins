//! `Model.idx_kernels` (`Options.idx_kernels`): the indexer's selection past the threshold in GLM-5.3-Flash's kernels
//! instead of the composed MLX ops (`model.selectMask`: the scores, a -inf mask, an argpartition (MLX's GPU merge
//! sort), a slice, a put_along into a [rows, groups] mask, the own group's one-hot and a take over every key).
//! Exact: the scores as the option-off path computes them, then one launch per forward piece (`topk`,
//! kernels/idx_topk.metal: a 4-pass 8-bit radix select in MLX's sort order, ties to the lower group, and an ordered
//! compaction) writes each row's tokens: the top `group_topk - 1` complete groups before its own group and its own
//! group's tokens up to the row, as an index list and, for the masked attention, a mask. The same tokens.
//! copied_from: mlx-serve src/plugins/glm5_next/glm5_next.zig@c60de411 `decodeKernel`, `applyOne`,
//! `topkExpand` (the launches' configuration), with CommunityServe plugins/turboexl3_glm53f/src/dsa_verify.zig
//! `selectRows` (DSA_VSEL: the rows in the grid); edits: Graph arrays in and out, Hy4's widths and own-group rule as
//! template ints, a second output (the mask), the planted faults.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Array = ops.Array;
const Graph = ops.Graph;

const TOPK_HEADER = @embedFile("kernels/idx_topk_header.metal");
const TOPK_SOURCE = @embedFile("kernels/idx_topk.metal");
/// The top-k text's threadgroup (its bin search and compaction are written for 1024 threads).
const topk_tg: c_int = 1024;

/// Planted faults for the red checks (tests only). The kernel's codes, and one the caller applies (`k_plus_one`).
pub const Fault = enum(c_int) {
    none = 0,
    /// The own group's tokens never read.
    drop_own = 1,
    /// Every complete group may be kept and read, its own and the later ones.
    keep_later = 2,
    /// -0.0 ranks below 0.0.
    signed_zero = 3,
    /// The threshold's equals taken from the higher groups.
    ties_high = 4,
    /// `group_topk` groups kept besides the own one, not `group_topk - 1` (the caller's).
    k_plus_one = 5,
    /// `topkCv` only: an unused slot clamped to row 1, not 0.
    clamp_one = 6,

    fn code(f: Fault) c_int {
        return if (f == .k_plus_one) 0 else @intFromEnum(f);
    }
};

/// The groups a row keeps besides its own: `group_topk - 1`, at most the complete groups (exllamav3's `topk(min(..))`).
pub fn selK(group_topk: u32, groups: c_int) c_int {
    return @min(@as(c_int, @intCast(group_topk)) - 1, groups);
}

/// A row's index list: `sel_k` groups of `ratio` slots, then the own group's `ratio`.
pub fn outWidth(sel_k: c_int, ratio: c_int) c_int {
    return (sel_k + 1) * ratio;
}

var topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var topk_mask_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Launches since the process started (tests read them).
pub var topk_runs: u64 = 0;
var said_topk = false;

/// The kernel in `slot`, compiled on first use (row-contiguous inputs); also `dfly_rows`'.
pub fn kernelFor(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [:0]const u8, header: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// The launch's outputs, adopted by `g`.
pub fn apply(g: *Graph, kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, inputs: []const Array, out: []Array) !void {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    for (out, 0..) |*o, i| {
        var a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&a, ov, i));
        o.* = try g.adopt(a);
    }
}

/// A forward piece's selection: `idx` int32 `[rows, outWidth(sel_k, ratio)]`, each row's kept groups' tokens in
/// ascending group order (`ratio` slots a group), then its own group's tokens up to the row; -1 in an unused slot (a
/// kept group the row cannot read, where it sees fewer than `sel_k`; an own-group slot past the row). `mask` bool
/// `[rows, t]` the same tokens, when asked for.
pub const Picked = struct { idx: Array, mask: ?Array };

/// The top `sel_k` of `logits` f32 `[rows, P]` (row `i` the query at `qpos0 + i`, `P` the complete groups of the
/// piece's `t` keys) by the rule of `model.selectMask`, in one launch. Off the GPU: error.
pub fn topk(g: *Graph, logits: Array, qpos0: c_int, t: c_int, sel_k: c_int, ratio: c_int, want_mask: bool, fault: Fault) !Picked {
    if (!mlx.streamIsGpu(g.s)) return error.Hy4fIdxKernelsNeedGpu;
    const sh = ops.shape(logits);
    if (sh.len != 2 or ops.dtype(logits) != .float32) return error.Hy4fIdxLogitsShape;
    const rows = sh[0];
    const p = sh[1];
    if (rows < 1 or sel_k < 1 or sel_k > p or p > @divTrunc(t, ratio) or qpos0 + rows > t) return error.Hy4fIdxLogitsShape;
    const ow = outWidth(sel_k, ratio);
    const kern = if (want_mask)
        try kernelFor(&topk_mask_kernel, "hy4f_idx_topk_mask", &.{ "scores", "dims" }, &.{ "out", "mask" }, "#define IDX_MASK\n" ++ TOPK_SOURCE, TOPK_HEADER)
    else
        try kernelFor(&topk_kernel, "hy4f_idx_topk", &.{ "scores", "dims" }, &.{"out"}, TOPK_SOURCE, TOPK_HEADER);
    const dims = [3]i32{ qpos0, p, t };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, ow }, 2, .int32));
    if (want_mask) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, t }, 2, .bool_));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, topk_tg, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, topk_tg, 1, 1));
    inline for (.{ .{ "SEL_K", sel_k }, .{ "KPOOL", ratio }, .{ "OUT_W", ow }, .{ "FAULT", fault.code() } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    var outs: [2]Array = undefined;
    const n: usize = if (want_mask) 2 else 1;
    try apply(g, kern, cfg, &.{ logits, try g.fromSlice(i32, &dims, &.{3}) }, outs[0..n]);
    topk_runs += 1;
    if (!said_topk) {
        said_topk = true;
        kit.log.info("hy4f: the indexer's top-k and expansion in one launch engaged ({d} rows over {d} groups, {d} kept)\n", .{ rows, p, sel_k });
    }
    return .{ .idx = outs[0], .mask = if (want_mask) outs[1] else null };
}

const HEADSUM_SOURCE = @embedFile("kernels/idx_headsum.metal");
var headsum_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// The headsum launch's threadgroup and columns a thread.
const headsum_tg: c_int = 256;
const headsum_cols: c_int = 4;
pub var headsum_runs: u64 = 0;

/// The indexer's logits `[rows, P]` f32 from its score matmul `prod` f32 `[heads, rows, P]` and the scaled head
/// weights `w` f32 `[heads, rows, 1]` in one launch (`Model.pf_host`, kernels/idx_headsum.metal): MLX's `maximum`
/// with 0, `multiply` by `w` and `sum` over the heads, each in MLX's order, so the words are `model.indexerLogits`'.
/// Null off the GPU or past 1 << 30 values.
pub fn headSum(g: *Graph, prod: Array, w: Array) !?Array {
    if (!mlx.streamIsGpu(g.s)) return null;
    const sh = ops.shape(prod);
    const ws = ops.shape(w);
    if (sh.len != 3 or ws.len != 3 or ws[0] != sh[0] or ws[1] != sh[1] or ws[2] != 1) return null;
    if (ops.dtype(prod) != .float32 or ops.dtype(w) != .float32) return null;
    const heads = sh[0];
    const rows = sh[1];
    const p = sh[2];
    const total: i64 = @as(i64, rows) * p;
    if (heads < 1 or total < 1 or @as(i64, heads) * total > 1 << 30) return null;
    const kern = try kernelFor(&headsum_kernel, "hy4f_idx_headsum", &.{ "s", "w", "dims" }, &.{"out"}, HEADSUM_SOURCE, "");
    const dims = [2]i32{ @intCast(total), p };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, p }, 2, .float32));
    const threads: c_int = @intCast(@divTrunc(total + headsum_cols - 1, headsum_cols));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, threads, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, headsum_tg, 1, 1));
    // MLX's col_reduce_small takes min(8, heads) rows of a column at once (its threadgroup's y)
    inline for (.{ .{ "NH", heads }, .{ "Y", @min(8, heads) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    var out: [1]Array = undefined;
    try apply(g, kern, cfg, &.{ prod, w, try g.fromSlice(i32, &dims, &.{2}) }, &out);
    headsum_runs += 1;
    return out[0];
}


// ── `Config.idx_s2`: a window's logits in the score GEMM's launch, the top-k with the clamp and valid ──

const S2_SOURCE = @embedFile("kernels/idx_s2.metal");
var s2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var s2_header: ?[:0]const u8 = null;
var topk_cv_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Launches since the process started (tests read them).
pub var s2_runs: u64 = 0;
pub var topk_cv_runs: u64 = 0;
var said_s2 = false;
/// The output columns a score launch's threadgroup takes (the group keys' tile).
pub const s2_bn: c_int = 32;

/// `Config.idx_s2`'s planted faults in the score launch (tests only), the kernel's codes.
pub const S2Fault = enum(c_int) {
    none = 0,
    /// The heads summed in reverse order: a summation-order change only.
    head_order = 1,
    /// The last 32-wide K step of the score GEMM left out.
    k_step = 2,
};

/// Whether `s2LogitsOn` takes `heads` x `dim` queries over `rows` rows (MLX-free): the served score GEMM there is MLX's
/// regular NAX GEMM over the collapsed `heads x rows` rows (`dim` whole 32-wide K steps, below its 256-wide K block, the
/// rows up to `vattn.max_rows`), so the tile matmuls can be the same ones; the device and TF32 state are the caller's.
pub fn s2Serves(heads: c_int, dim: c_int, rows: c_int) bool {
    return heads >= 1 and heads <= 32 and dim >= 32 and @rem(dim, 32) == 0 and dim < 256 and rows >= 1 and rows <= 8;
}

/// Whether MLX's f32 matmuls run its NAX GEMMs here (the tensor units and TF32 on): the only state in which the served
/// score GEMM is the one `s2LogitsOn` copies.
pub fn s2Device() bool {
    return kit.blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable() and kit.mlx_device.tf32Matmul();
}

/// A decode or verify forward's indexer logits `[rows, G]` f32 in one launch (`Config.idx_s2`, kernels/idx_s2.metal):
/// the roped queries `q` f32 `[heads, rows, dim]` and the scaled head weights `w` f32 `[heads, rows]` (`vattn.qprep`'s
/// outputs) against the group keys `keys` f32 `[G, dim]`: the score GEMM's tile matmuls as MLX's matmul runs them, the
/// heads' sum as `headSum` runs it, so the words of `model.verifyLogits`' matmul and `headSum`. Null where it does not
/// serve (`s2Serves`, `s2Device`, off the GPU, other dtypes or shapes). Over the first `groups_in` rows of `keys`
/// (`Config.idx_pooli`'s kept buffer, read whole: the launch reads only those rows), every row where null.
/// `[rows, groups]`.
pub fn s2LogitsOn(g: *Graph, q: Array, w: Array, keys: Array, groups_in: ?c_int, fault: S2Fault) !?Array {
    if (!mlx.streamIsGpu(g.s) or !s2Device()) return null;
    const qs = ops.shape(q);
    const ws = ops.shape(w);
    const ks = ops.shape(keys);
    if (qs.len != 3 or ws.len != 2 or ks.len != 2) return null;
    const heads = qs[0];
    const rows = qs[1];
    const dim = qs[2];
    const groups = groups_in orelse ks[0];
    if (!s2Serves(heads, dim, rows) or ks[1] != dim or ws[0] != heads or ws[1] != rows or groups < 1 or groups > ks[0]) return null;
    for ([_]Array{ q, w, keys }) |x| if (ops.dtype(x) != .float32) return null;
    const kern = s2_kernel orelse blk: {
        const h = s2_header orelse made: {
            const hh = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &[_][]const u8{ try kit.blocks.qmm.lane_qmm.prefillHeader(), S2_SOURCE }, 0);
            s2_header = hh;
            break :made hh;
        };
        const k = try kernelFor(&s2_kernel, "hy4f_idx_s2", &.{ "q", "keys", "w", "dims" }, &.{"out"}, "threadgroup float ts[TS];\nhy4f_idx_s2<R, NH, DK, BN, FAULT>(q, keys, w, out, ts, dims[0], simdgroup_index_in_threadgroup, threadgroup_position_in_grid, thread_index_in_threadgroup);\n", h);
        break :blk k;
    };
    const wm = @divTrunc(heads * rows + 31, 32);
    const dims = [1]i32{groups};
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, groups }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(groups + s2_bn - 1, s2_bn) * 32 * wm, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * wm, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "NH", heads }, .{ "DK", dim }, .{ "BN", s2_bn }, .{ "TS", wm * 32 * s2_bn }, .{ "FAULT", @intFromEnum(fault) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    var out: [1]Array = undefined;
    try apply(g, kern, cfg, &.{ q, keys, w, try g.fromSlice(i32, &dims, &.{1}) }, &out);
    s2_runs += 1;
    if (!said_s2) {
        said_s2 = true;
        kit.log.info("hy4f: a decode or verify forward's indexer logits in the score GEMM's launch engaged ({d} heads x {d} rows over {d} groups; the served words)\n", .{ heads, rows, groups });
    }
    return out[0];
}

/// `topk`'s selection as the served path reads it after the launch (`model.selectTopkOn`: `maximum(idx, 0)` and
/// `idx >= 0`) in the launch itself (`Config.idx_s2`, kernels/idx_topk.metal under IDX_CV): `idx` int32
/// `[rows, outWidth]` with an unused slot at row 0, `valid` bool `[rows, outWidth]`. The same radix select and
/// compaction as `topk`: the same tokens at the same slots.
pub const Clamped = struct { idx: Array, valid: Array };
pub fn topkCv(g: *Graph, logits: Array, qpos0: c_int, t: c_int, sel_k: c_int, ratio: c_int, fault: Fault) !Clamped {
    if (!mlx.streamIsGpu(g.s)) return error.Hy4fIdxKernelsNeedGpu;
    const sh = ops.shape(logits);
    if (sh.len != 2 or ops.dtype(logits) != .float32) return error.Hy4fIdxLogitsShape;
    const rows = sh[0];
    const p = sh[1];
    if (rows < 1 or sel_k < 1 or sel_k > p or p > @divTrunc(t, ratio) or qpos0 + rows > t) return error.Hy4fIdxLogitsShape;
    const ow = outWidth(sel_k, ratio);
    const kern = try kernelFor(&topk_cv_kernel, "hy4f_idx_topk_cv", &.{ "scores", "dims" }, &.{ "out", "valid" }, "#define IDX_CV\n" ++ TOPK_SOURCE, TOPK_HEADER);
    const dims = [3]i32{ qpos0, p, t };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, ow }, 2, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, ow }, 2, .bool_));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, topk_tg, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, topk_tg, 1, 1));
    const code: c_int = if (fault == .k_plus_one) 0 else @intFromEnum(fault);
    inline for (.{ .{ "SEL_K", sel_k }, .{ "KPOOL", ratio }, .{ "OUT_W", ow }, .{ "FAULT", code } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    var outs: [2]Array = undefined;
    try apply(g, kern, cfg, &.{ logits, try g.fromSlice(i32, &dims, &.{3}) }, &outs);
    topk_cv_runs += 1;
    return .{ .idx = outs[0], .valid = outs[1] };
}


// ── `Config.idx_qbf16`: a verify forward's indexer q projection from the stored bf16 or fp16 weight ──

const QBF16_SOURCE = @embedFile("kernels/idx_qbf16.metal");
var qbf16_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qbf16_header: ?[:0]const u8 = null;
/// Launches on a bf16 weight (`qbf16_runs`) and on an fp16 one (`qf16_runs`: the turboderp repack's decoded weight).
pub var qbf16_runs: u64 = 0;
pub var qf16_runs: u64 = 0;
var said_qbf16 = false;
var said_qf16 = false;

/// `Config.idx_qbf16`'s planted faults (tests only), the kernel's codes.
pub const QFault = enum(c_int) {
    none = 0,
    /// Each staged weight column taken from the next output row.
    next_row = 1,
    /// The last 32-wide K step left out.
    k_step = 2,
    /// An fp16 weight widened as bf16.
    bf16_widen = 3,
};

/// Whether `qProj` takes a weight stored as `dt` (bf16 or fp16; MLX-free).
pub fn qStoredTakes(dt: ops.Dtype) bool {
    return dt == .bfloat16 or dt == .float16;
}

/// Whether `qProj` takes `rows` rows of `k` inputs to `n` outputs (MLX-free): the verify rows where the served matmul is
/// MLX's regular NAX GEMM (2 ..= 8; one row is MLX's f32 gemv), whole 64-wide staging steps, whole 32-column tiles.
pub fn qbf16Serves(rows: c_int, k: c_int, n: c_int) bool {
    return rows >= 2 and rows <= 8 and k >= 64 and @rem(k, 64) == 0 and n >= 32 and @rem(n, 32) == 0;
}

/// The indexer's query projection `x @ Wq` (`x` f32 `[rows, k]`) from the stored bf16 or fp16 weight `w16` `[n, k]` (the
/// pack's `[out, in]`), f32 `[rows, n]`, in one launch (`Config.idx_qbf16`, kernels/idx_qbf16.metal): the tile matmuls
/// MLX's f32 matmul on the load's f32 copy `[k, n]` runs with TF32 on, on the same operands, so its words. Null where
/// it does not serve (`qbf16Serves`, `s2Device`, off the GPU, other dtypes).
pub fn qProj(g: *Graph, x: Array, w16: Array, fault: QFault) !?Array {
    if (w16.ctx == null or !mlx.streamIsGpu(g.s) or !s2Device()) return null;
    const xs = ops.shape(x);
    const ws = ops.shape(w16);
    const wt = ops.dtype(w16);
    if (xs.len != 2 or ws.len != 2 or ops.dtype(x) != .float32 or !qStoredTakes(wt)) return null;
    const rows = xs[0];
    const k = xs[1];
    const n = ws[0];
    if (ws[1] != k or !qbf16Serves(rows, k, n)) return null;
    const kern = qbf16_kernel orelse blk: {
        const h = qbf16_header orelse made: {
            const hh = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &[_][]const u8{ try kit.blocks.qmm.lane_qmm.prefillHeader(), QBF16_SOURCE }, 0);
            qbf16_header = hh;
            break :made hh;
        };
        break :blk try kernelFor(&qbf16_kernel, "hy4f_idx_qbf16", &.{ "x", "w" }, &.{"y"}, "threadgroup float bs[64 * 36];\nhy4f_idx_qbf16<R, K, N, FAULT, F16>(x, (const device uint4*)w, y, bs, thread_index_in_simdgroup, threadgroup_position_in_grid);\n", h);
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, n }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 1, 1));
    inline for (.{ .{ "R", rows }, .{ "K", k }, .{ "N", n }, .{ "FAULT", @intFromEnum(fault) }, .{ "F16", @as(c_int, @intFromBool(wt == .float16)) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    var out: [1]Array = undefined;
    try apply(g, kern, cfg, &.{ x, w16 }, &out);
    if (wt == .bfloat16) {
        qbf16_runs += 1;
        if (!said_qbf16) {
            said_qbf16 = true;
            kit.log.info("hy4f: a verify forward's indexer q projection from the stored bf16 weight engaged ({d} rows, {d} x {d}; the served words)\n", .{ rows, k, n });
        }
    } else {
        qf16_runs += 1;
        if (!said_qf16) {
            said_qf16 = true;
            kit.log.info("hy4f: a verify forward's indexer q projection from the stored fp16 weight engaged ({d} rows, {d} x {d}; the served words)\n", .{ rows, k, n });
        }
    }
    return out[0];
}


// ── `Config.idx_poolf`: the kept group keys' re-pool and the state's prefix in one launch ──

const POOLF_SOURCE = @embedFile("kernels/idx_poolf.metal");
var poolf_kernel: ?mlx.mlx_fast_metal_kernel = null;
var poolf_header: ?[:0]const u8 = null;
pub var poolf_runs: u64 = 0;
var said_poolf = false;
/// Groups a pooling threadgroup takes, and the prefix copy's threadgroups.
const poolf_gpt: c_int = 2;
const poolf_copy_tgs: c_int = 64;

/// `Config.idx_poolf`'s planted faults (tests only), the kernel's codes.
pub const PoolFault = enum(c_int) {
    none = 0,
    /// The softmax's sum over a group's slots in reverse order: an order change only.
    sum_order = 1,
    /// The rope's position one group late.
    rope_pos = 2,
    /// Each copied prefix row taken from the next row.
    prefix_row = 3,
};
/// The fault the next `poolKeys` launches plant (tests only).
pub var pool_fault: PoolFault = .none;

/// Whether `poolKeys` takes the indexer's geometry (MLX-free): 128-dim keys (four simdgroups of 32 columns, the rms
/// launch's 32 lanes of 4), groups of up to 8 slots (two groups in one 16-row tile), an even rope width within them.
pub fn poolServes(dim: c_int, ratio: c_int, rope: c_int) bool {
    return dim == 128 and ratio >= 1 and ratio <= 8 and rope >= 2 and @rem(rope, 2) == 0 and rope <= dim;
}

/// The indexer's kept group keys after a re-pool (`model.cachedGroupKeys` where a group completes, `Config.idx_poolf`,
/// kernels/idx_poolf.metal): the kept state's first `lo` rows (`st` f32 `[>= lo, dim]`, null where `lo` is 0) and the
/// keys of the `nf` groups from `lo` pooled afresh from their token keys `rows` f32 `[nf x ratio, dim]`, as
/// `model.groupKeysAt` and the concat make them (its two projections `kv`, `kg` f32 `[dim, dim]`, the ape `[ratio, dim]`,
/// `key_norm` `[dim]`, `eps`, the rope base `theta` over the last `rope` dims at the group's position x `ratio`), in one
/// launch: f32 `[lo + nf, dim]`, the served words. Null where it does not serve (`poolServes`, `s2Device`, off the GPU).
pub fn poolKeys(g: *Graph, st: ?Array, lo: c_int, rows: Array, kv: Array, kg: Array, ape: Array, key_norm: Array, eps: f32, theta: f32, ratio: c_int, rope: c_int) !?Array {
    return poolLaunch(g, st, lo, rows, kv, kg, ape, key_norm, eps, theta, ratio, rope, false);
}

/// `poolKeys`' fresh groups alone (`Config.idx_pooli`): the keys of the `nf` groups from `lo`, f32 `[nf, dim]`, for the
/// caller to write into its kept buffer at row `lo` (no prefix copy). The same words as `poolKeys`' rows from `lo`.
pub fn poolFresh(g: *Graph, lo: c_int, rows: Array, kv: Array, kg: Array, ape: Array, key_norm: Array, eps: f32, theta: f32, ratio: c_int, rope: c_int) !?Array {
    return poolLaunch(g, null, lo, rows, kv, kg, ape, key_norm, eps, theta, ratio, rope, true);
}

/// Whether the re-pool's launch serves keys of `dim` in groups of `ratio` slots with `rope` roped dims on this device
/// (`poolServes` and `s2Device`, on a GPU stream): the one decision the launch (`poolLaunch`) and the bill
/// (`config.Serve.pool_kernel`, plugin.zig `serveOf`) read.
pub fn poolServesHere(dim: c_int, ratio: c_int, rope: c_int) bool {
    return poolServes(dim, ratio, rope) and s2Device();
}

fn poolLaunch(g: *Graph, st: ?Array, lo: c_int, rows: Array, kv: Array, kg: Array, ape: Array, key_norm: Array, eps: f32, theta: f32, ratio: c_int, rope: c_int, fresh: bool) !?Array {
    if (!mlx.streamIsGpu(g.s)) return null;
    const rs = ops.shape(rows);
    if (rs.len != 2 or ops.dtype(rows) != .float32) return null;
    const dim = rs[1];
    if (!poolServesHere(dim, ratio, rope) or @rem(rs[0], ratio) != 0 or rs[0] == 0) return null;
    const nf = @divTrunc(rs[0], ratio);
    if (lo > 0 and !fresh) {
        const ss = ops.shape(st orelse return null);
        if (ss.len != 2 or ss[0] < lo or ss[1] != dim or ops.dtype(st.?) != .float32) return null;
    }
    for ([_]Array{ kv, kg, ape, key_norm }) |a| if (ops.dtype(a) != .float32) return null;
    const kern = poolf_kernel orelse blk: {
        const h = poolf_header orelse made: {
            const hh = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &[_][]const u8{ try kit.blocks.qmm.lane_qmm.prefillHeader(), POOLF_SOURCE }, 0);
            poolf_header = hh;
            break :made hh;
        };
        break :blk try kernelFor(&poolf_kernel, "hy4f_idx_poolf", &.{ "x", "st", "kv", "kg", "ape", "kn", "dims", "eps" }, &.{"out"}, "threadgroup float sv[GPT * RATIO * DK];\nthreadgroup float sg[GPT * RATIO * DK];\nthreadgroup float sp[GPT * DK];\nhy4f_idx_poolf<DK, RATIO, ROPE, GPT, LOG2B, FRESH, FAULT>(x, st, kv, kg, ape, kn, out, sv, sg, sp, dims[0], dims[1], dims[2], eps[0], simdgroup_index_in_threadgroup, thread_index_in_simdgroup, threadgroup_position_in_grid, thread_index_in_threadgroup);\n", h);
    };
    const pool_tgs = @divTrunc(nf + poolf_gpt - 1, poolf_gpt);
    const tgs = pool_tgs + (if (lo > 0 and !fresh) poolf_copy_tgs else 0);
    const dims = [3]i32{ lo, nf, pool_tgs };
    const ev = [1]f32{eps};
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ if (fresh) nf else lo + nf, dim }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tgs * 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    const lb: c_int = @bitCast(@as(f32, @floatCast(@log2(@as(f64, theta)))));
    inline for (.{ .{ "DK", dim }, .{ "RATIO", ratio }, .{ "ROPE", rope }, .{ "GPT", poolf_gpt }, .{ "LOG2B", lb }, .{ "FRESH", @as(c_int, @intFromBool(fresh)) }, .{ "FAULT", @intFromEnum(pool_fault) } }) |kv_| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv_[0], kv_[1]));
    }
    var out: [1]Array = undefined;
    try apply(g, kern, cfg, &.{ rows, st orelse rows, kv, kg, ape, key_norm, try g.fromSlice(i32, &dims, &.{3}), try g.fromSlice(f32, &ev, &.{1}) }, &out);
    poolf_runs += 1;
    if (!said_poolf) {
        said_poolf = true;
        kit.log.info("hy4f: the kept group keys' re-pool and the state's prefix in one launch engaged ({d} groups afresh after {d}; the served words)\n", .{ nf, lo });
    }
    return out[0];
}

// ── MLX-free tests ──

const testing = std.testing;

test "hy4f idxsel: idx_poolf's launch takes 128-dim keys in groups of up to 8 slots with an even rope width" {
    try testing.expect(poolServes(128, 4, 64) and poolServes(128, 1, 2) and poolServes(128, 8, 128));
    try testing.expect(!poolServes(64, 4, 32) and !poolServes(128, 9, 64) and !poolServes(128, 4, 63) and !poolServes(128, 4, 0) and !poolServes(128, 0, 64));
}

test "hy4f idxsel: idx_qbf16's projection takes the verify rows 2 to 8 at whole 64-wide K steps and 32-column tiles" {
    try testing.expect(qbf16Serves(2, 1024, 2048) and qbf16Serves(6, 1024, 2048) and qbf16Serves(8, 64, 32));
    try testing.expect(!qbf16Serves(1, 1024, 2048) and !qbf16Serves(9, 1024, 2048) and !qbf16Serves(6, 1000, 2048) and !qbf16Serves(6, 1024, 2040));
}

test "hy4f idxsel: idx_s2's score launch takes 1 to 8 rows of whole 32-wide K steps below MLX's 256-wide K block" {
    try testing.expect(s2Serves(16, 128, 1) and s2Serves(16, 128, 6) and s2Serves(16, 128, 8) and s2Serves(2, 32, 3));
    try testing.expect(!s2Serves(16, 128, 0) and !s2Serves(16, 128, 9) and !s2Serves(16, 96 + 8, 6) and !s2Serves(16, 256, 6) and !s2Serves(33, 128, 6) and !s2Serves(0, 128, 6));
}

test "hy4f idxsel: the widths follow the own-group rule" {
    // Hy4: 512 groups of 4, 511 kept besides the own one; a fixture's 3 groups: 2
    try testing.expectEqual(@as(c_int, 511), selK(512, 4372));
    try testing.expectEqual(@as(c_int, 2048), outWidth(511, 4));
    try testing.expectEqual(@as(c_int, 2), selK(3, 7));
    try testing.expectEqual(@as(c_int, 1), selK(3, 1));
    try testing.expectEqual(@as(c_int, 12), outWidth(2, 4));
    try testing.expectEqual(@as(c_int, 0), Fault.k_plus_one.code());
    try testing.expectEqual(@as(c_int, 4), Fault.ties_high.code());
}

