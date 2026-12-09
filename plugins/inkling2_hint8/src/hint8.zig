//! HINT8 (`I8-H*-RF` / `I8-H256-B256F`) weight/activation quantization and GEMV helpers over TurboNAX.
//! Supports `.off`, `.otf` (for vision/dflash 2-pass projection), and `.cached` (load-time persistent copy).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const turbonax = @import("turbonax");
const Hint8Mode = @import("hint8_types.zig").Hint8Mode;

pub const mlx_err = error.MlxOpFailed;

pub const Scope = enum { trunk, vision, dflash };

/// Persistent or transient HINT8-quantized projection matrix [N, K].
pub const Weight = struct {
    q: mlx.mlx_array = .{},
    s: mlx.mlx_array = .{},
    fmt: turbonax.w8a8_block_f64.Format,
    rows: u32 = 0,
    cols: u32 = 0,
    persistent_bytes: u64 = 0,

    pub fn deinit(self: *Weight) void {
        if (self.q.ctx != null) {
            _ = mlx.mlx_array_free(self.q);
            self.q = .{};
        }
        if (self.s.ctx != null) {
            _ = mlx.mlx_array_free(self.s);
            self.s = .{};
        }
        self.persistent_bytes = 0;
    }

    pub fn isReady(self: *const Weight) bool {
        return self.q.ctx != null and self.s.ctx != null;
    }
};

/// Block-256 (or row-wise for K <= 256 power-of-2) quantized activation pair.
pub const QuantAct = struct {
    q: mlx.mlx_array = .{},
    s: mlx.mlx_array = .{},
    fmt: turbonax.w8a8_block_f64.Format,

    pub fn deinit(self: *QuantAct) void {
        if (self.q.ctx != null) {
            _ = mlx.mlx_array_free(self.q);
            self.q = .{};
        }
        if (self.s.ctx != null) {
            _ = mlx.mlx_array_free(self.s);
            self.s = .{};
        }
    }
};

fn checkMlx(rc: c_int) !void {
    if (rc != 0) return mlx_err;
}

pub fn naxAvailable() bool {
    return turbonax.nax();
}

pub fn formatForK(k_dim: usize) ?turbonax.w8a8_block_f64.Format {
    return turbonax.hint8Format(k_dim);
}

pub fn isSupportedDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float32 or dt == .float16;
}

/// Returns whether `(m_rows, n_cols, k_dim)` can run through TurboNAX HINT8 on Metal NAX.
pub fn eligibleMatmul(m_rows: usize, n_cols: usize, k_dim: usize, min_m: u32, dt: mlx.mlx_dtype, stream: mlx.mlx_stream) bool {
    if (!turbonax.nax()) return false;
    if (!mlx.streamIsGpu(stream)) return false;
    if (m_rows < min_m or m_rows == 0 or n_cols == 0) return false;
    if (k_dim < 64 or k_dim > 65536 or (k_dim % 64) != 0) return false;
    if (!isSupportedDtype(dt)) return false;
    return turbonax.hint8Format(k_dim) != null;
}

const CastBuf = struct { arr: mlx.mlx_array, owned: bool };

fn castIfFloat16(arr: mlx.mlx_array, stream: mlx.mlx_stream) !CastBuf {
    if (mlx.mlx_array_dtype(arr) != .float16) {
        return .{ .arr = arr, .owned = false };
    }
    var casted: mlx.mlx_array = .{};
    try checkMlx(mlx.mlx_astype(&casted, arr, .bfloat16, stream));
    return .{ .arr = casted, .owned = true };
}

/// Quantize a dense `[N, K]` weight matrix into HINT8 (`I8-H256-B256F` or row format for K <= 256).
/// Synchronous when used at load time (`eval_now = true`), or lazy on `stream` for OTF scratch (`eval_now = false`).
pub fn quantizeWeight(w_nk: mlx.mlx_array, stream: mlx.mlx_stream, eval_now: bool) !Weight {
    const ndim = mlx.mlx_array_ndim(w_nk);
    if (ndim != 2) return error.InvalidWeightRank;
    const shape_ptr = mlx.mlx_array_shape(w_nk);
    const rows: usize = @intCast(shape_ptr[0]);
    const cols: usize = @intCast(shape_ptr[1]);
    const fmt = turbonax.hint8Format(cols) orelse return error.Hint8UnsupportedK;

    const prepped = try castIfFloat16(w_nk, stream);
    defer if (prepped.owned) {
        _ = mlx.mlx_array_free(prepped.arr);
    };

    const qa = try turbonax.quantizeI8(prepped.arr, fmt, .w, stream);
    if (eval_now) {
        errdefer _ = mlx.mlx_array_free(qa.q);
        errdefer _ = mlx.mlx_array_free(qa.s);
        try checkMlx(mlx.mlx_array_eval(qa.q));
        try checkMlx(mlx.mlx_array_eval(qa.s));
    }
    const q_bytes: u64 = @intCast(rows * cols);
    const s_elems: usize = if (fmt.scale == .block) (cols / fmt.b) * rows else rows;
    const s_bytes: u64 = @intCast(s_elems * @sizeOf(f32));
    return .{
        .q = qa.q,
        .s = qa.s,
        .fmt = fmt,
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .persistent_bytes = q_bytes + s_bytes,
    };
}

/// A packed 8-bit linear (8-bit affine or MXFP8) to HINT8 (`I8-H256-B256F` at K) or, with `force_row`, HINT8-RF
/// (`I8-H<h>-RF`): TurboNAX's retrofit converter (`turbonax.hint8_convert.convertLinear`), one pass with no
/// dequantized copy, the kernel the pack writer's tensors come from too.
fn quantizePacked8Weight(
    w_packed: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: ?mlx.mlx_array,
    group_size: usize,
    is_mxfp8: bool,
    force_row: bool,
    stream: mlx.mlx_stream,
    eval_now: bool,
) !Weight {
    if (mlx.mlx_array_ndim(w_packed) != 2 or mlx.mlx_array_dtype(w_packed) != .uint32) return error.InvalidPacked8Weight;
    const w_sh = mlx.mlx_array_shape(w_packed);
    const rows: usize = @intCast(w_sh[0]);
    const cols: usize = @as(usize, @intCast(w_sh[1])) * 4;
    const layout: turbonax.hint8_convert.Layout = if (force_row) .row else .block;
    const fmt = turbonax.hint8_convert.linearFormat(cols, layout) orelse return error.Hint8UnsupportedK;
    // An absent bias is an empty handle here; the converter takes null.
    const bi: ?mlx.mlx_array = if (is_mxfp8) null else if (biases) |b| (if (b.ctx != null) b else null) else null;
    const qa = try turbonax.hint8_convert.convertLinear(w_packed, scales, bi, group_size, is_mxfp8, layout, stream);
    const out_q = qa.q;
    errdefer _ = mlx.mlx_array_free(out_q);
    const out_s = qa.s;
    errdefer _ = mlx.mlx_array_free(out_s);
    if (eval_now) {
        try checkMlx(mlx.mlx_array_eval(out_q));
        try checkMlx(mlx.mlx_array_eval(out_s));
    }
    const b_eff: usize = if (fmt.scale == .row) @min(cols, fmt.h) else fmt.b;
    const s_elems: usize = if (fmt.scale == .row) rows else (cols / b_eff) * rows;
    return .{
        .q = out_q,
        .s = out_s,
        .fmt = fmt,
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .persistent_bytes = @as(u64, @intCast(rows * cols)) + @as(u64, @intCast(s_elems * @sizeOf(f32))),
    };
}

/// Single-pass 8-bit affine -> HINT8 (`I8-H256-B256F`) converter (0 intermediate BF16 DRAM round-trip).
pub fn quantizeAffine8Weight(
    w_packed: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    group_size: usize,
    stream: mlx.mlx_stream,
    eval_now: bool,
) !Weight {
    return quantizePacked8Weight(w_packed, scales, biases, group_size, false, false, stream, eval_now);
}

/// Single-pass 8-bit affine -> full-row HINT8-RF (`I8-H256-RF`) converter (0 intermediate BF16 DRAM round-trip).
pub fn quantizeAffine8RfWeight(
    w_packed: mlx.mlx_array,
    scales: mlx.mlx_array,
    biases: mlx.mlx_array,
    group_size: usize,
    stream: mlx.mlx_stream,
    eval_now: bool,
) !Weight {
    return quantizePacked8Weight(w_packed, scales, biases, group_size, false, true, stream, eval_now);
}

/// Single-pass MXFP8 (`e4m3` + `ue8m0` g32) -> HINT8 (`I8-H256-B256F`) converter (0 intermediate BF16 DRAM round-trip).
pub fn quantizeMxfp8Weight(
    w_packed: mlx.mlx_array,
    scales: mlx.mlx_array,
    stream: mlx.mlx_stream,
    eval_now: bool,
) !Weight {
    return quantizePacked8Weight(w_packed, scales, null, 32, true, false, stream, eval_now);
}

/// Single-pass MXFP8 -> full-row HINT8-RF (`I8-H256-RF`) converter (0 intermediate BF16 DRAM round-trip).
pub fn quantizeMxfp8RfWeight(
    w_packed: mlx.mlx_array,
    scales: mlx.mlx_array,
    stream: mlx.mlx_stream,
    eval_now: bool,
) !Weight {
    return quantizePacked8Weight(w_packed, scales, null, 32, true, true, stream, eval_now);
}

/// Quantize 2D `[M, K]` activation tensor for `HINT8` matmul.
pub fn quantizeAct(x_2d: mlx.mlx_array, stream: mlx.mlx_stream) !QuantAct {
    const ndim = mlx.mlx_array_ndim(x_2d);
    if (ndim != 2) return error.InvalidActRank;
    const cols: usize = @intCast(mlx.mlx_array_shape(x_2d)[1]);
    const fmt = turbonax.hint8Format(cols) orelse return error.Hint8UnsupportedK;

    const prepped = try castIfFloat16(x_2d, stream);
    defer if (prepped.owned) {
        _ = mlx.mlx_array_free(prepped.arr);
    };

    const qa = try turbonax.quantizeI8(prepped.arr, fmt, .x, stream);
    return .{
        .q = qa.q,
        .s = qa.s,
        .fmt = fmt,
    };
}

/// Execute `XQ @ WQ^T` via TurboNAX block-256 (`gemmI8Block`) or row-scale (`gemmI8`) kernel.
pub fn gemm(
    qa: QuantAct,
    w: Weight,
    out_dtype: mlx.mlx_dtype,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    const q_shape = mlx.mlx_array_shape(qa.q);
    const m_dim: c_int = q_shape[0];
    const k_dim: c_int = q_shape[1];
    const n_dim: c_int = @intCast(w.rows);
    const target_dt: mlx.mlx_dtype = switch (out_dtype) {
        .bfloat16, .float16, .float32 => out_dtype,
        else => .bfloat16,
    };

    if (turbonax.blockConfigFor(w.fmt, m_dim, n_dim, k_dim)) |blk_cfg| {
        return turbonax.gemmI8Block(qa.q, w.q, qa.s, w.s, blk_cfg, target_dt, stream);
    }
    return turbonax.gemmI8(qa.q, qa.s, w.q, w.s, target_dt, stream);
}

/// Cached-only narrow decode GEMV (`M = 1..16`) using `turbonax.gemvHint8` (f32 in-register rotation, 0 act quant).
/// Returns `null` unless `mode == .cached`, `cached_w` is ready, and `turbonax.refusalGemvHint8` accepts the call.
pub fn gemvCachedMaybe(
    x_2d: mlx.mlx_array,
    cached_w: ?*const Weight,
    mode: Hint8Mode,
    out_dtype: mlx.mlx_dtype,
    stream: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (mode != .cached) return null;
    if (!turbonax.nax() or !mlx.streamIsGpu(stream)) return null;
    const cw = cached_w orelse return null;
    if (!cw.isReady()) return null;

    const prepped = try castIfFloat16(x_2d, stream);
    defer if (prepped.owned) {
        _ = mlx.mlx_array_free(prepped.arr);
    };
    const target_dt: mlx.mlx_dtype = switch (out_dtype) {
        .bfloat16, .float16, .float32 => out_dtype,
        else => .bfloat16,
    };
    if (turbonax.refusalGemvHint8(prepped.arr, cw.q, cw.s, target_dt) != null) return null;
    return try turbonax.gemvHint8(prepped.arr, cw.q, cw.s, target_dt, stream);
}

/// Convenience linear projection `[..., K] -> [..., N]` using `QuantAct` (pre-quantized or quantized on demand)
/// and cached `Weight` or on-the-fly `w_nk` quantization.
pub fn project2dWithAct(
    x_2d: mlx.mlx_array,
    pre_qa: ?QuantAct,
    w_nk: mlx.mlx_array,
    cached_w: ?*const Weight,
    mode: Hint8Mode,
    min_m: u32,
    out_dtype: mlx.mlx_dtype,
    stream: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (mode == .off) return null;
    if (mlx.mlx_array_ndim(x_2d) != 2 or mlx.mlx_array_ndim(w_nk) != 2) return null;

    const x_shape = mlx.mlx_array_shape(x_2d);
    const w_shape = mlx.mlx_array_shape(w_nk);
    const m_rows: usize = @intCast(x_shape[0]);
    const k_dim: usize = @intCast(x_shape[1]);
    const n_cols: usize = @intCast(w_shape[0]);
    const w_k: usize = @intCast(w_shape[1]);
    if (w_k != k_dim) return null;

    const act_dt = mlx.mlx_array_dtype(x_2d);
    if (mode == .cached and pre_qa == null and m_rows >= 1 and m_rows <= 16) {
        if (try gemvCachedMaybe(x_2d, cached_w, mode, out_dtype, stream)) |y_gemv| {
            return y_gemv;
        }
    }
    if (!eligibleMatmul(m_rows, n_cols, k_dim, min_m, act_dt, stream)) return null;

    var owned_qa: ?QuantAct = null;
    defer if (owned_qa) |*qa_ptr| qa_ptr.deinit();

    const active_qa: QuantAct = if (pre_qa) |given|
        given
    else blk: {
        owned_qa = try quantizeAct(x_2d, stream);
        break :blk owned_qa.?;
    };

    if (mode == .cached) {
        if (cached_w) |cw| {
            if (cw.isReady()) {
                return try gemm(active_qa, cw.*, out_dtype, stream);
            }
        }
    }

    // 2-pass OTF fallback / `.otf` mode: quantize `w_nk` into transient scratch and release immediately.
    var transient_w = try quantizeWeight(w_nk, stream, false);
    defer transient_w.deinit();
    return try gemm(active_qa, transient_w, out_dtype, stream);
}

/// Execute `HINT8` linear directly from a pre-quantized `QuantAct` (`[M, K]`) without requiring an unquantized `x`.
pub fn projectPreQuantized(
    qa: QuantAct,
    w_nk: mlx.mlx_array,
    cached_w: ?*const Weight,
    mode: Hint8Mode,
    min_m: u32,
    out_dtype: mlx.mlx_dtype,
    stream: mlx.mlx_stream,
) !mlx.mlx_array {
    if (mode == .off) return error.Hint8Disabled;
    const q_sh = mlx.mlx_array_shape(qa.q);
    const w_sh = mlx.mlx_array_shape(w_nk);
    const m_rows: usize = @intCast(q_sh[0]);
    const k_dim: usize = @intCast(q_sh[1]);
    const n_cols: usize = @intCast(w_sh[0]);
    if (!eligibleMatmul(m_rows, n_cols, k_dim, min_m, out_dtype, stream)) return error.Hint8Ineligible;
    if (mode == .cached) {
        if (cached_w) |cw| {
            if (cw.isReady()) return gemm(qa, cw.*, out_dtype, stream);
        }
    }
    var transient_w = try quantizeWeight(w_nk, stream, false);
    defer transient_w.deinit();
    return gemm(qa, transient_w, out_dtype, stream);
}

/// Rank-agnostic dense linear helper supporting 2D `[M, K]` and 3D `[B, S, K]` activations.
/// Returns `null` if HINT8 is off, shape/dtype ineligible, or `M < min_m`, allowing caller fallback.
pub fn linearMaybe(
    x: mlx.mlx_array,
    pre_qa: ?QuantAct,
    w_nk: mlx.mlx_array,
    cached_w: ?*const Weight,
    mode: Hint8Mode,
    min_m: u32,
    stream: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (mode == .off) return null;
    const ndim = mlx.mlx_array_ndim(x);
    if (ndim < 2 or ndim > 3) return null;
    const x_dt = mlx.mlx_array_dtype(x);
    const shape = mlx.mlx_array_shape(x);

    if (ndim == 2) {
        return project2dWithAct(x, pre_qa, w_nk, cached_w, mode, min_m, x_dt, stream);
    }

    // 3D `[B, S, K]`: flatten to `[B*S, K]`, run HINT8, unflatten to `[B, S, N]`.
    if (pre_qa != null) return null;
    const b_dim: usize = @intCast(shape[0]);
    const s_dim: usize = @intCast(shape[1]);
    const k_dim: usize = @intCast(shape[2]);
    const m_rows = b_dim * s_dim;
    if (mlx.mlx_array_ndim(w_nk) != 2) return null;
    const w_shape = mlx.mlx_array_shape(w_nk);
    const n_cols: usize = @intCast(w_shape[0]);

    const try_cached_gemv = (mode == .cached and cached_w != null and m_rows >= 1 and m_rows <= 16 and
        @as(usize, @intCast(w_shape[1])) == k_dim and isSupportedDtype(x_dt));
    if (!try_cached_gemv and !eligibleMatmul(m_rows, n_cols, k_dim, min_m, x_dt, stream)) return null;

    const flat_shape = [_]c_int{ @intCast(m_rows), @intCast(k_dim) };
    var flat_x: mlx.mlx_array = .{};
    defer if (flat_x.ctx != null) {
        _ = mlx.mlx_array_free(flat_x);
    };
    try checkMlx(mlx.mlx_reshape(&flat_x, x, &flat_shape, 2, stream));

    if (try_cached_gemv) {
        if (try gemvCachedMaybe(flat_x, cached_w, mode, x_dt, stream)) |y_gemv| {
            defer _ = mlx.mlx_array_free(y_gemv);
            const out_shape = [_]c_int{ @intCast(b_dim), @intCast(s_dim), @intCast(n_cols) };
            var out_3d: mlx.mlx_array = .{};
            try checkMlx(mlx.mlx_reshape(&out_3d, y_gemv, &out_shape, 3, stream));
            return out_3d;
        }
        if (!eligibleMatmul(m_rows, n_cols, k_dim, min_m, x_dt, stream)) return null;
    }

    const maybe_y = try project2dWithAct(flat_x, null, w_nk, cached_w, mode, min_m, x_dt, stream);
    const flat_y = maybe_y orelse return null;
    defer _ = mlx.mlx_array_free(flat_y);

    const out_shape = [_]c_int{ @intCast(b_dim), @intCast(s_dim), @intCast(n_cols) };
    var out_3d: mlx.mlx_array = .{};
    try checkMlx(mlx.mlx_reshape(&out_3d, flat_y, &out_shape, 3, stream));
    return out_3d;
}
