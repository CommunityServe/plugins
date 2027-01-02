//! The compressor's pool step at a KV source, and the index scores of 1..6 decode rows, gathered to the candidate blocks
//! past the candidate source.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/idx_score.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const decode = @import("decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

// ── the kernels ──────────────────────────────────────────────────────────────

/// Scores `[R, nb]` (or `[R, 8 cand slots]`): sum over the 32 heads of weight * relu(q_h . key_n), `-inf` past the
/// keys a row sees ((p0 + r + 1) / ratio) and for padded candidate blocks. 16 keys a NAX op.
pub const SCORE_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_idx_score.metal");
const MPP_HEADER = kernelSource("kernels/common/mpp_tensor_ops.metal");
pub const SCORE_HEADER = "#define GATHER 0\n" ++ MPP_HEADER;
pub const GATHER_HEADER = "#define GATHER 1\n" ++ MPP_HEADER;
pub const SCORE_INS = [_][*:0]const u8{ "q", "keys", "w", "meta", "wsc" };
pub const GATHER_INS = SCORE_INS ++ [_][*:0]const u8{"cand"};

/// The pool step: the groups a step completes at a KV source (pooled at ratio 2), their comp rows and, as this
/// source owns index keys, their index keys; ratio 2 also hands back the open group's row.
pub const POOL_SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_idx_score_pool.metal");
pub const POOL2_HEADER = "#define POOL 1\n#define RATIO 2\n" ++ dsv41.FP8_HEADER;
pub const POOL1_HEADER = "#define POOL 0\n#define RATIO 1\n" ++ dsv41.FP8_HEADER;
pub const POOL2_INS = [_][*:0]const u8{ "rows", "pend_kv", "pend_gate", "norm", "wk", "knorm", "periods", "meta", "eps" };
pub const POOL1_INS = [_][*:0]const u8{ "rows", "norm", "wk", "knorm", "periods", "meta", "eps" };
pub const POOL2_OUTS = [_][*:0]const u8{ "comp", "idx", "pend_kv_o", "pend_gate_o" };
pub const POOL1_OUTS = [_][*:0]const u8{ "comp", "idx" };

pub const Kernels = struct {
    score: mlx.mlx_fast_metal_kernel,
    gather: mlx.mlx_fast_metal_kernel,
    pool2: mlx.mlx_fast_metal_kernel,
    pool1: mlx.mlx_fast_metal_kernel,

    pub fn deinit(k: *Kernels) void {
        for ([_]mlx.mlx_fast_metal_kernel{ k.score, k.gather, k.pool2, k.pool1 }) |x| _ = mlx.mlx_fast_metal_kernel_free(x);
    }
};

pub fn build() !Kernels {
    const b = dsv41.buildKernel;
    var k: Kernels = undefined;
    k.score = try b("dsv41tp_dec_idx_score", &SCORE_INS, &.{"scores"}, SCORE_SOURCE, SCORE_HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(k.score);
    k.gather = try b("dsv41tp_dec_idx_gather", &GATHER_INS, &.{"scores"}, SCORE_SOURCE, GATHER_HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(k.gather);
    k.pool2 = try b("dsv41tp_dec_idx_pool2", &POOL2_INS, &POOL2_OUTS, POOL_SOURCE, POOL2_HEADER);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(k.pool2);
    k.pool1 = try b("dsv41tp_dec_idx_pool1", &POOL1_INS, &POOL1_OUTS, POOL_SOURCE, POOL1_HEADER);
    return k;
}

// ── the scores ───────────────────────────────────────────────────────────────

/// The heads and channels the indexer's scores run over (`indexer`: 1 / sqrt(channels) / sqrt(heads)).
pub const heads = 32;
pub const channels = 128;
pub const wscale: f32 = 1.0 / @sqrt(@as(f32, channels)) / @sqrt(@as(f32, heads));

/// Simdgroups a threadgroup; a row's tiles are cut into at most 160 ranges of threadgroups (320 beside other rows).
const sg_per_tg = 4;

fn ranges(rows: usize, ncols: usize) usize {
    const tiles = (ncols + 15) / 16;
    const cap: usize = if (rows == 1) 160 else 320;
    return @min(cap, (tiles + sg_per_tg - 1) / sg_per_tg);
}

/// Whether `scores` takes these rows, weights and keys (its candidate blocks aside): read off their shapes and dtypes.
pub fn serves(q: A, w: A, keys: A, ratio: usize) bool {
    const rows = dim(q, 0);
    if (rows == 0 or rows > decode.max_rows or ratio == 0) return false;
    const qdt = mlx.mlx_array_dtype(q);
    if ((qdt != .float32 and qdt != .bfloat16) or mlx.mlx_array_dtype(keys) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    if (mlx.getShape(q).len != 3 or dim(q, 1) != heads or dim(q, 2) != channels) return false;
    if (mlx.getShape(keys).len != 2 or dim(keys, 1) != channels or dim(keys, 0) == 0) return false;
    return mlx.getShape(w).len == 2 and dim(w, 0) == rows and dim(w, 1) == heads;
}

/// Index scores of the rows `q` `[R, 32, 128]` (f32, or bf16: the fp4 round trip's output, exact in bf16) with
/// weights `w` `[R, 32]` bf16 at positions p0..p0 + R - 1, against `keys` `[nb, 128]` bf16 (this step's new keys
/// included): `[R, nb]` f32. With `cand` `[R, n]` i32 (n even; each row's picked block ids ascending, -1 padded) the
/// result is gathered: `[R, 8 n]`, slot s the key `cand[r][s / 8] * 8 + s % 8`. Null: declined (not NAX, QAT off,
/// shapes or dtypes outside the kernel's).
pub fn scores(sc: *dsv41.Scope, k: *const Kernels, q: A, w: A, keys: A, p0: usize, ratio: usize, cand: ?A) !?A {
    if (!serves(q, w, keys, ratio)) return null;
    const rows = dim(q, 0);
    const nb = dim(keys, 0);
    var ncols = nb;
    if (cand) |c| {
        if (mlx.mlx_array_dtype(c) != .int32 or mlx.getShape(c).len != 2 or dim(c, 0) != rows or dim(c, 1) % 2 != 0) return null;
        ncols = dim(c, 1) * 8;
    }
    const meta = try sc.ints(&.{ @intCast(p0), @intCast(ratio) }, &.{2});
    const wsc = try sc.keep(mlx.mlx_array_new_data(&[_]f32{wscale}, &[_]c_int{1}, 1, .float32));
    const inputs = [_]A{ q, keys, w, meta, wsc, if (cand) |c| c else none };
    return try launchScores(sc, if (cand != null) k.gather else k.score, inputs[0..if (cand != null) 6 else 5], rows, ncols);
}

/// One launch of a scores kernel over `inputs` (its inputs in order, then any it ignores): a threadgroup a (row, range
/// of tiles), the rows of a range adjacent.
fn launchScores(sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, inputs: []const A, rows: usize, ncols: usize) !A {
    if (@import("builtin").is_test) if (decode.stand_in) |make| return sc.keep(try make(inputs, "scores", &.{ ci(rows), ci(ncols) }, .float32, sc.s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(ncols) }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(ranges(rows, ncols) * rows * sg_per_tg * 32), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, sg_per_tg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "QT", mlx.mlx_array_dtype(inputs[0])));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&o, ov, 0), &o);
}

// ── the pool step ────────────────────────────────────────────────────────────

/// The most rows a pool step takes: a whole verify. A group has a threadgroup of its own, so its words are the same at any count.
pub const pool_rows = dsv41.RING_SLACK;

/// The groups a step completed: comp rows `[G, 512]` and index keys `[G, 128]` (bf16, QAT round trips applied), none
/// when G is 0; ratio 2 also the open group's kv and gate rows `[1, 512]` f32, none when the step closed it.
pub const Pooled = struct { comp: A, idx_k: A, pend_kv: A, pend_gate: A };

/// What a KV source's pool step runs: its kernel's inputs in order, the groups the step completes, whether the step
/// leaves the open group a row.
const PoolPlan = struct { pooling: bool, groups: usize, leftover: bool, ins: [9]A, n_ins: usize };

fn poolPlan(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, li: usize, rows: A, pend_kv: A, pend_gate: A, p0: usize) !?PoolPlan {
    const ly = &m.layers[li];
    const cw = ly.comp orelse return null;
    const iw = ly.idx orelse return null;
    const wk = iw.wk orelse return null;
    const ratio: usize = ly.ratio;
    const r = dim(rows, 0);
    if (r == 0 or r > pool_rows or (ratio != 1 and ratio != 2) or m.cfg.head_dim != 512 or m.cfg.dsv4_index_head_dim != channels) return null;
    if (mlx.mlx_array_dtype(wk.w) != .bfloat16 or wk.s.ctx != null or mlx.mlx_array_dtype(cw.norm) != .bfloat16 or mlx.mlx_array_dtype(iw.k_norm) != .bfloat16) return null;
    const pooling = ratio == 2;
    if (dim(rows, 1) != (if (pooling) @as(usize, 1024) else 512) or mlx.mlx_array_dtype(rows) != (if (pooling) mlx.mlx_dtype.float32 else .bfloat16)) return null;
    const np: usize = if (pooling) p0 % 2 else 0;
    if (pooling and (np == 0) != (pend_kv.ctx == null)) return null;
    const total = np + r;
    var plan: PoolPlan = .{ .pooling = pooling, .groups = if (pooling) total / 2 else r, .leftover = pooling and total % 2 == 1, .ins = undefined, .n_ins = 0 };
    if (plan.groups == 0) return plan;
    const meta = try sc.ints(&.{ ci(np), ci(p0 / ratio), ci(r) }, &.{3});
    const eps = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.rms_norm_eps}, &[_]c_int{1}, 1, .float32));
    const kv = if (pend_kv.ctx != null) pend_kv else rows;
    const gate = if (pend_gate.ctx != null) pend_gate else rows;
    const ins2 = [_]A{ rows, kv, gate, cw.norm, wk.w, iw.k_norm, m.rope_yarn.fwd, meta, eps };
    const ins1 = [_]A{ rows, cw.norm, wk.w, iw.k_norm, m.rope_yarn.fwd, meta, eps };
    plan.n_ins = if (pooling) ins2.len else ins1.len;
    if (pooling) plan.ins = ins2 else @memcpy(plan.ins[0..ins1.len], &ins1);
    return plan;
}

/// KV source `li`'s pool step for a step of R rows from position p0: `rows` the compressor projection of the step
/// (ratio 2: `[R, 1024]` f32, kv then gate; ratio 1: `[R, 512]` bf16), `pend_kv` / `pend_gate` the open group's
/// rows so far (`[p0 % 2, 512]` f32, none when empty). Arrays belong to `sc`. Null: declined.
pub fn pool(sc: *dsv41.Scope, m: *const dsv41.Dsv41Model, k: *const Kernels, li: usize, rows: A, pend_kv: A, pend_gate: A, p0: usize) !?Pooled {
    const plan = (try poolPlan(sc, m, li, rows, pend_kv, pend_gate, p0)) orelse return null;
    if (plan.groups == 0) {
        const last = dim(rows, 0) - 1;
        return .{ .comp = none, .idx_k = none, .pend_kv = try sliceRow(sc, rows, last, 0), .pend_gate = try sliceRow(sc, rows, last, 512) };
    }
    return try launchPool(sc, if (plan.pooling) k.pool2 else k.pool1, plan.ins[0..plan.n_ins], plan.groups, plan.pooling, plan.leftover);
}

/// One launch of a pool kernel over `inputs` (its inputs in order, then any it ignores): a threadgroup a group, and
/// for the open group's row one more.
fn launchPool(sc: *dsv41.Scope, kern: mlx.mlx_fast_metal_kernel, inputs: []const A, groups: usize, pooling: bool, leftover: bool) !Pooled {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(groups), 512 }, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(groups), channels }, 2, .bfloat16));
    if (pooling) {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 512 }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, 512 }, 2, .float32));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci((groups + @intFromBool(leftover)) * 128), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var out: Pooled = .{ .comp = none, .idx_k = none, .pend_kv = none, .pend_gate = none };
    inline for (.{ "comp", "idx_k", "pend_kv", "pend_gate" }, 0..) |name, i| {
        if (i < 2 or leftover) {
            var o = mlx.mlx_array_new();
            @field(out, name) = try sc.res(mlx.mlx_vector_array_get(&o, ov, i), &o);
        }
    }
    return out;
}

/// Row `r` of `x`, columns lo..lo + 512.
fn sliceRow(sc: *dsv41.Scope, x: A, r: usize, lo: usize) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_slice(&o, x, &[_]c_int{ ci(r), ci(lo) }, 2, &[_]c_int{ ci(r + 1), ci(lo + 512) }, 2, &[_]c_int{ 1, 1 }, 2, sc.s), &o);
}
