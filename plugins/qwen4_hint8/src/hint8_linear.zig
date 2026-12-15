//! 2D linear projections for qwen4_hint8: uniform HINT8 (I8-H256-B256F for K > 256; I8-H256-RF for K == 256)
//! via TurboNAX NAX GEMM (M > 16) and HINT8 GEMV / W8A16 NAX GEMV (M = 1..16), plus BF16 dense fallback.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const tnx = @import("turbonax");
const cmm = @import("common.zig");

pub const Array = mlx.mlx_array;
pub const Stream = mlx.mlx_stream;
pub const Format = tnx.w8a8_block_f64.Format;

extern "c" fn _mlx_array_is_row_contiguous(res: *bool, arr: mlx.mlx_array) c_int;

inline fn isRowContiguous(arr: Array) bool {
    if (kit.quicksilver_bridge.hookArrayIsRowContiguous(arr)) |rc| return rc;
    var ok = false;
    return _mlx_array_is_row_contiguous(&ok, arr) == 0 and ok;
}

const Flat2d = struct {
    arr: Array,
    owned: bool,

    fn deinit(self: Flat2d) void {
        if (self.owned) _ = mlx.mlx_array_free(self.arr);
    }
};

fn flatContiguous2d(x: Array, ndim: usize, m: c_int, k: c_int, s: Stream) !Flat2d {
    if (ndim == 2 and isRowContiguous(x)) return .{ .arr = x, .owned = false };
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    if (ndim == 2) {
        try mlx.check(mlx.mlx_contiguous(&flat, x, false, s));
    } else {
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ m, k }, 2, s));
    }
    return .{ .arr = flat, .owned = true };
}

pub const Hint8Weight = struct {
    q: Array = .{ .ctx = null },
    s: Array = .{ .ctx = null },
    decode_q4: ?Q4AffineWeight = null,
    fmt: Format,
    rows: u32 = 0, // N
    cols: u32 = 0, // K

    pub fn deinit(self: *Hint8Weight) void {
        if (self.q.ctx != null) _ = mlx.mlx_array_free(self.q);
        if (self.s.ctx != null) _ = mlx.mlx_array_free(self.s);
        if (self.decode_q4) |*dq| dq.deinit();
        self.q = .{ .ctx = null };
        self.s = .{ .ctx = null };
        self.decode_q4 = null;
    }

    pub fn residentBytes(self: *const Hint8Weight) u64 {
        return cmm.arrayNbytes(self.q) + cmm.arrayNbytes(self.s) +
            if (self.decode_q4) |*dq| dq.residentBytes() else 0;
    }
};

pub const Q4AffineWeight = struct {
    w: Array = .{ .ctx = null },
    scales: Array = .{ .ctx = null },
    biases: Array = .{ .ctx = null },
    rows: u32 = 0, // N
    cols: u32 = 0, // K
    bits: u32 = 4,
    group_size: u32 = 64,

    pub fn deinit(self: *Q4AffineWeight) void {
        if (self.w.ctx != null) _ = mlx.mlx_array_free(self.w);
        if (self.scales.ctx != null) _ = mlx.mlx_array_free(self.scales);
        if (self.biases.ctx != null) _ = mlx.mlx_array_free(self.biases);
        self.w = .{ .ctx = null };
        self.scales = .{ .ctx = null };
        self.biases = .{ .ctx = null };
    }

    pub fn residentBytes(self: *const Q4AffineWeight) u64 {
        return cmm.arrayNbytes(self.w) + cmm.arrayNbytes(self.scales) + cmm.arrayNbytes(self.biases);
    }
};

pub const LinearWeight = union(enum) {
    /// Pre-transposed [K, N] BF16 weight.
    bf16: Array,
    /// HINT8 [N, K] int8 + f32 scales ([K/256, N] for B256F or [N] for RF).
    hint8: Hint8Weight,
    /// MLX affine quantized [N, K_packed] weight + scales + biases.
    q4: Q4AffineWeight,

    pub fn deinit(self: *LinearWeight) void {
        switch (self.*) {
            .bf16 => |*a| if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            },
            .hint8 => |*hw| hw.deinit(),
            .q4 => |*qw| qw.deinit(),
        }
    }

    pub fn isHint8(self: *const LinearWeight) bool {
        return self.* == .hint8;
    }

    pub fn residentBytes(self: *const LinearWeight) u64 {
        return switch (self.*) {
            .bf16 => |a| cmm.arrayNbytes(a),
            .hint8 => |*hw| hw.residentBytes(),
            .q4 => |*qw| qw.residentBytes(),
        };
    }
};

/// Quantize a dense `[N, K]` tensor into MLX affine format (`transpose_w=true` layout for `mlx_quantized_matmul`).
pub fn quantizeBf16ToQ4(raw_nk: Array, bits: u32, group_size: u32, s: Stream) !Q4AffineWeight {
    const sh = mlx.getShape(raw_nk);
    if (sh.len != 2 or group_size == 0 or @rem(sh[1], @as(c_int, @intCast(group_size))) != 0) {
        return error.InvalidQ4Shape;
    }
    var triple = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(triple);
    try mlx.check(mlx.mlx_quantize(
        &triple,
        raw_nk,
        mlx.mlx_optional_int.some(@intCast(group_size)),
        mlx.mlx_optional_int.some(@intCast(bits)),
        "affine",
        .{ .ctx = null },
        s,
    ));
    if (mlx.mlx_vector_array_size(triple) != 3) return error.UnexpectedQuantizeOutput;
    var out: Q4AffineWeight = .{
        .rows = @intCast(sh[0]),
        .cols = @intCast(sh[1]),
        .bits = bits,
        .group_size = group_size,
    };
    errdefer out.deinit();
    try mlx.check(mlx.mlx_vector_array_get(&out.w, triple, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scales, triple, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.biases, triple, 2));
    return out;
}

/// Dequantize Hadamard-rotated HINT8 `[N, K]` weights to `bfloat16` and quantize to MLX affine `Q4-G64` for decode.
pub fn buildDecodeQ4(hw: *Hint8Weight, s: Stream) !void {
    if (hw.decode_q4 != null) return;
    if (hw.fmt.h != 256 or hw.cols < 64 or @rem(hw.cols, 64) != 0) return error.InvalidHint8Format;
    if (hw.fmt.scale == .block and (hw.fmt.b == 0 or @rem(hw.cols, hw.fmt.b) != 0)) return error.InvalidHint8Format;

    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);

    var q_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_f32);
    try mlx.check(mlx.mlx_astype(&q_f32, hw.q, .float32, s));

    var s_f32 = hw.s;
    var s_f32_owned = false;
    defer if (s_f32_owned) {
        _ = mlx.mlx_array_free(s_f32);
    };
    if (mlx.mlx_array_dtype(hw.s) != .float32) {
        s_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&s_f32, hw.s, .float32, s));
        s_f32_owned = true;
    }

    var w_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_f32);
    if (hw.fmt.scale == .block) {
        const b_sz: c_int = @intCast(hw.fmt.b);
        const n_blk: c_int = @divExact(k, b_sz);

        var q_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_3d);
        try mlx.check(mlx.mlx_reshape(&q_3d, q_f32, &[_]c_int{ n, n_blk, b_sz }, 3, s));

        var s_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_t);
        try mlx.check(mlx.mlx_transpose(&s_t, s_f32, s));

        var s_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_3d);
        try mlx.check(mlx.mlx_reshape(&s_3d, s_t, &[_]c_int{ n, n_blk, 1 }, 3, s));

        var w_3d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_3d);
        try mlx.check(mlx.mlx_multiply(&w_3d, q_3d, s_3d, s));
        try mlx.check(mlx.mlx_reshape(&w_f32, w_3d, &[_]c_int{ n, k }, 2, s));
    } else {
        var s_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_2d);
        try mlx.check(mlx.mlx_reshape(&s_2d, s_f32, &[_]c_int{ n, 1 }, 2, s));
        try mlx.check(mlx.mlx_multiply(&w_f32, q_f32, s_2d, s));
    }

    var w_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf16);
    try mlx.check(mlx.mlx_astype(&w_bf16, w_f32, .bfloat16, s));

    hw.decode_q4 = try quantizeBf16ToQ4(w_bf16, 4, 64, s);
}

var g_gemm_calls: std.atomic.Value(u64) = .init(0);
var g_gemm_narrow_calls: std.atomic.Value(u64) = .init(0);
var g_gemv_w8a8_calls: std.atomic.Value(u64) = .init(0);
var g_gemv_calls: std.atomic.Value(u64) = .init(0);
var g_gemv_hw_calls: std.atomic.Value(u64) = .init(0);
var g_gemv_hw_b256_calls: std.atomic.Value(u64) = .init(0);
var g_w8a16_dec_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=auto(off), 2=force_off(0), 3=force_on(1: m>=3)
var g_w8a16_m32_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0' -> 16), 2=on(default -> 32)
var g_dec_w32_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default/'0'), 2=on('1')
var g_w8a8_dec_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(0), 2=simd(1), 3=nax(2)
var g_xrot_f32_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=bf16(default), 2=f32(1)
var g_draft_lm_q4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on(1)
var g_draft_lm_q2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_trunk_q4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=decode_only('1'), 3=all_m('2')
var g_q4_mlx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')

fn q4MlxFallbackEnabled() bool {
    const cached = g_q4_mlx_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_Q4_MLX")) |v| v[0] == '1' else false;
    g_q4_mlx_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn xrotF32Enabled() bool {
    const cached = g_xrot_f32_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_XROT_F32")) |v| v[0] == '1' else false;
    g_xrot_f32_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn draftLmQ4Enabled() bool {
    const cached = g_draft_lm_q4_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DRAFT_LM_Q4")) |v| v[0] != '0' else true;
    g_draft_lm_q4_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn draftLmQ2Enabled() bool {
    const cached = g_draft_lm_q2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DRAFT_LM_Q2")) |v| v[0] != '0' else true;
    g_draft_lm_q2_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn trunkQ4Enabled() bool {
    const cached = g_trunk_q4_flag.load(.monotonic);
    if (cached != 0) return cached >= 2;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_TRUNK_Q4")) |v| switch (v[0]) {
        '1' => 2,
        '2' => 3,
        else => 1,
    } else 1;
    g_trunk_q4_flag.store(mode, .monotonic);
    return mode >= 2;
}

pub fn trunkQ4AllEnabled() bool {
    _ = trunkQ4Enabled();
    return g_trunk_q4_flag.load(.monotonic) == 3;
}

const W8a16DecodeMode = enum(u8) { auto = 1, force_off = 2, force_on = 3 };

fn w8a16DecodeMode() W8a16DecodeMode {
    const cached = g_w8a16_dec_flag.load(.monotonic);
    if (cached != 0) return @fromBackingInt(@intCast(cached));
    const mode: W8a16DecodeMode = if (std.c.getenv("MLX_SERVE_QWEN4_W8A16_DECODE")) |v| switch (v[0]) {
        '0' => .force_off,
        '1' => .force_on,
        else => .auto,
    } else .auto;
    g_w8a16_dec_flag.store(@backingInt(mode), .monotonic);
    return mode;
}

/// Whether BF16 W8A16 decode GEMV is active for `(m, n, k)` on B256F weights (`2048 <= n <= 16384`, `k >= 2048`).
pub fn w8a16DecodeActive(m: c_int, n: c_int, k: c_int) bool {
    if (n < 2048 or n > 16384 or k < 2048) return false;
    return switch (w8a16DecodeMode()) {
        .force_off => false,
        .force_on => m >= 3,
        .auto => false,
    };
}

/// Whether `MLX_SERVE_QWEN4_DEC_W32=1` is enabled (default `false` unless set to `'1'`).
pub fn decW32Enabled() bool {
    const cached = g_dec_w32_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DEC_W32")) |v| v[0] == '1' else false;
    g_dec_w32_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Maximum M for pre-rotated W8A16 B256F single-launch dispatch (default 32; `MLX_SERVE_QWEN4_W8A16_M32=0` -> 16).
pub fn w8a16PreRotatedMaxM() c_int {
    const cached = g_w8a16_m32_flag.load(.monotonic);
    if (cached != 0) return if (cached == 2) tnx.hint8_w8a16_b256.pre_rot_max_m else tnx.hint8_w8a16_b256.max_m;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_W8A16_M32")) |v| v[0] != '0' else true;
    g_w8a16_m32_flag.store(if (on) 2 else 1, .monotonic);
    return if (on) tnx.hint8_w8a16_b256.pre_rot_max_m else tnx.hint8_w8a16_b256.max_m;
}

/// Whether `lw` can run pre-rotated W8A16 B256F in a single launch for `M = 1..w8a16PreRotatedMaxM()`.
pub fn w8a16PreRotatedBatchEligible(lw: *const LinearWeight, m: c_int, out_dt: mlx.mlx_dtype, s: Stream) bool {
    if (lw.* != .hint8 or trunkQ4AllEnabled() or !mlx.streamIsGpu(s)) return false;
    if (m < 1 or m > w8a16PreRotatedMaxM()) return false;
    const hw = &lw.hint8;
    if (hw.decode_q4 != null or hw.fmt.scale != .block or hw.fmt.h != 256 or hw.fmt.b != 256) return false;
    if (out_dt != .bfloat16 and out_dt != .float16 and out_dt != .float32) return false;
    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);
    const m_eff = @min(m, tnx.hint8_w8a16_b256.max_m);
    return w8a16DecodeActive(m_eff, n, k) or decW32Active(m_eff, n, k) or w8a16Bm8Active(m, n, k);
}

/// Whether single-launch W8A16 B256F (`w32`/`w64`) is active for `M=1..16` HINT8 decode linears.
pub fn decW32Active(m: c_int, n: c_int, k: c_int) bool {
    if (!decW32Enabled()) return false;
    return m >= 1 and m <= tnx.hint8_w8a16_b256.max_m and n >= 256 and n <= 16384 and k >= 512;
}

fn w8a16CfgForShape(n: c_int, k: c_int) struct { bn: c_int, ks: c_int } {
    _ = k;
    if (n <= 4096) return .{ .bn = 32, .ks = 4 };
    return .{ .bn = 64, .ks = 2 };
}

const W8a8DecodeMode = enum(u8) { off = 1, simd = 2, nax = 3, simd_large = 4 };

fn w8a8DecodeMode() W8a8DecodeMode {
    const cached = g_w8a8_dec_flag.load(.monotonic);
    if (cached != 0) return @fromBackingInt(@intCast(cached));
    const mode: W8a8DecodeMode = if (std.c.getenv("MLX_SERVE_QWEN4_W8A8_DECODE")) |v| switch (v[0]) {
        '1' => .simd,
        '2' => .nax,
        '3' => .simd_large,
        else => .off,
    } else .off;
    g_w8a8_dec_flag.store(@backingInt(mode), .monotonic);
    return mode;
}

/// Returns whether W8A8 small-M decode is enabled for `(m, n)` (`=1` all `n`, `=2`/`=3` `n >= 4096`).
pub fn w8a8DecodeActiveForShape(m: c_int, n: c_int) bool {
    if (m < 3) return false;
    return switch (w8a8DecodeMode()) {
        .off => false,
        .simd => true,
        .nax, .simd_large => n >= 4096,
    };
}
var g_gemm_logged: std.atomic.Value(bool) = .init(false);
var g_gemm_narrow_logged: std.atomic.Value(bool) = .init(false);
var g_gemv_w8a8_logged: std.atomic.Value(bool) = .init(false);
var g_gemv_logged: std.atomic.Value(bool) = .init(false);
var g_gemv_hw_logged: std.atomic.Value(bool) = .init(false);
var g_gemv_hw_b256_logged: std.atomic.Value(bool) = .init(false);
var g_smallm_nax_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on

fn smallMNaxEnabled() bool {
    const cached = g_smallm_nax_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_SMALLM_NAX")) |v| v[0] == '1' else false;
    g_smallm_nax_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

var g_smallm_nax_min_m: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 1..32
var g_prerot_w8a16_min_m: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=off(default), 1..32=min M
var g_w8a16_bm8_min_m: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=off(default), 1..16=min M
var g_prerot_nax_min_m: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=off(default), >=1=min M
var g_prerot_nax_logged: std.atomic.Value(bool) = .init(false);
var g_smallm_blk_tile_mode: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1..7=preset
var g_packed_prefill_tile_mode: std.atomic.Value(u8) = .init(255); // 255=unset, 0=off(default), 1..7=preset
var g_packed_prefill_tile_logged: std.atomic.Value(bool) = .init(false);
var g_narrow_reuse_b256_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_narrow_reuse_b256_logged: std.atomic.Value(bool) = .init(false);

/// Minimum M for single-launch W8A16 B256F pre-rotated HW NAX path (`MLX_SERVE_QWEN4_PREROT_W8A16_MIN_M`, default 0 = off).
pub fn preRotW8a16MinM() c_int {
    const cached = g_prerot_w8a16_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_PREROT_W8A16_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch break :blk 0;
        if (parsed < 1 or parsed > 32) break :blk 0;
        break :blk parsed;
    } else 0;
    g_prerot_w8a16_min_m.store(val, .monotonic);
    return val;
}

/// Opt-in minimum M for W8A16 B256F NAX GEMV (`MLX_SERVE_QWEN4_W8A16_BM8_MIN_M`, default 0 = off).
/// When set (e.g. `=4`), routes `M in [min_m, 16]` with `N >= 2048` and `K >= 512` to `tnx.hint8_w8a16_b256`
/// (`BM=8` inside TurboNAX when `M <= 8` with `TNX_W8A16_BM8=1`, and `BM=16` when `M in [9, 16]`).
pub fn w8a16Bm8MinM() c_int {
    const cached = g_w8a16_bm8_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_W8A16_BM8_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch break :blk 0;
        if (parsed < 1 or parsed > tnx.hint8_w8a16_b256.max_m) break :blk 0;
        break :blk parsed;
    } else 0;
    g_w8a16_bm8_min_m.store(val, .monotonic);
    return val;
}

/// Whether `MLX_SERVE_QWEN4_W8A16_BM8_MIN_M` routes `(m, n, k)` to `tnx.hint8_w8a16_b256` (`M in [min_m, 16]`, `N >= 2048`).
pub fn w8a16Bm8Active(m: c_int, n: c_int, k: c_int) bool {
    const min_m = w8a16Bm8MinM();
    if (min_m <= 0) return false;
    return m >= min_m and m <= tnx.hint8_w8a16_b256.max_m and n >= 2048 and n <= 16384 and k >= 512;
}

/// Minimum M for pre-rotated NAX W8A8 GEMM (`MLX_SERVE_QWEN4_PREROT_NAX_MIN_M`, default 0 = off).
pub fn preRotNaxMinM() c_int {
    const cached = g_prerot_nax_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_PREROT_NAX_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch break :blk 0;
        if (parsed < 1) break :blk 0;
        break :blk parsed;
    } else 0;
    g_prerot_nax_min_m.store(val, .monotonic);
    return val;
}

/// Small-M (`M=16..128` modes 1..4; `M=16..256` modes 5, 7; `M=16..512` mode 6) Qwen4 NAX block-fold tile preset (`MLX_SERVE_QWEN4_SMALLM_BLK_TILE`, default 0 = off, 1..7 = preset).
pub fn smallMBlockTileMode() u8 {
    const cached = g_smallm_blk_tile_mode.load(.monotonic);
    if (cached != 255) return cached;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_SMALLM_BLK_TILE")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (sp.len == 1 and sp[0] >= '1' and sp[0] <= '7') break :blk sp[0] - '0';
        break :blk 0;
    } else 0;
    g_smallm_blk_tile_mode.store(mode, .monotonic);
    return mode;
}

/// Small-M (`M=33..511`) non-group packed prefill Qwen4 NAX block-fold tile preset
/// (`MLX_SERVE_QWEN4_PACKED_PREFILL_TILE_MODE`, default 0 = off, 1..7 = `qwen4SmallMBlockConfig` preset).
pub fn packedPrefillTileMode() u8 {
    const cached = g_packed_prefill_tile_mode.load(.monotonic);
    if (cached != 255) return cached;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_PACKED_PREFILL_TILE_MODE")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (sp.len == 1 and sp[0] >= '1' and sp[0] <= '7') break :blk sp[0] - '0';
        break :blk 0;
    } else 0;
    g_packed_prefill_tile_mode.store(mode, .monotonic);
    return mode;
}

/// Opt-in zero-copy reuse of cached block-major B256F activation quantization (`ActCache.qa_b256`) in narrow
/// `M=17..32` NAX GEMM (`MLX_SERVE_QWEN4_NARROW_REUSE_B256=1`, default off).
pub fn narrowReuseB256Enabled() bool {
    const cached = g_narrow_reuse_b256_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_NARROW_REUSE_B256")) |v| v[0] == '1' else false;
    g_narrow_reuse_b256_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn blockConfigForHint8(fmt: Format, m: c_int, n: c_int, k: c_int) ?tnx.Config {
    const in_grp = cmm.inMultiStreamGroup();
    const tile_mode: u8 = if (in_grp)
        smallMBlockTileMode()
    else if (m >= 33 and m <= 511)
        packedPrefillTileMode()
    else
        0;
    if (tile_mode > 0) {
        if (tnx.tune.qwen4SmallMBlockConfig(tile_mode, fmt, m, n, k)) |cfg| {
            if (!in_grp and !g_packed_prefill_tile_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged packed prefill small-M tile preset mode={d} (M={d}, N={d}, K={d}, BM={d}, BN={d}, NSG={d}, split={d})\n", .{
                    tile_mode, m, n, k, cfg.bm, cfg.bn, cfg.nsg, cfg.split,
                });
            }
            return cfg;
        }
    }
    return tnx.blockConfigFor(fmt, m, n, k);
}

/// Whether `lw` can run pre-rotated H=256 activations `[M, K]` via NAX W8A8 GEMM (`h=0` quantize + `gemmI8`/`gemmI8Block`).
pub fn preRotNaxEligible(lw: *const LinearWeight, m: c_int, s: Stream) bool {
    const min_m = preRotNaxMinM();
    if (min_m <= 0 or m < min_m) return false;
    if (lw.* != .hint8 or trunkQ4AllEnabled() or !mlx.streamIsGpu(s) or !tnx.nax()) return false;
    const hw = &lw.hint8;
    if (hw.decode_q4 != null or hw.fmt.h != 256) return false;
    if (hw.cols < 64 or @rem(hw.cols, 64) != 0 or hw.cols > @as(u32, @intCast(tnx.max_k))) return false;
    return switch (hw.fmt.scale) {
        .row => !hw.fmt.wrow and hw.fmt.b == 0,
        .block => hw.fmt.b == 256 and @rem(hw.cols, 256) == 0,
    };
}

/// Execute `y = x_rot @ W^T` for ALREADY H=256-rotated `x_rot [M, K]` via NAX W8A8 GEMM:
/// quantizes `x_rot` without re-rotating (`h = 0`), then runs `gemmI8` (RF) or `gemmI8Block` (B256F).
pub fn matmulWithPreRotatedNax2d(
    x_rot: Array,
    lw: *const LinearWeight,
    m: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    if (lw.* != .hint8) return error.InvalidHint8Format;
    const hw = &lw.hint8;
    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);
    const ndim = mlx.mlx_array_ndim(x_rot);
    if (ndim < 2 or ndim > 3) return error.InvalidHint8Rank;
    const x_sh = mlx.getShape(x_rot);
    if (x_sh[ndim - 1] != k) return error.Hint8ShapeMismatch;

    const fx = try flatContiguous2d(x_rot, ndim, m, k, s);
    defer fx.deinit();

    const fmt_r0: Format = .{
        .h = 0,
        .scale = hw.fmt.scale,
        .b = hw.fmt.b,
        .wrow = hw.fmt.wrow,
    };
    var qa = try tnx.quantizeI8(fx.arr, fmt_r0, .x, s);
    defer qa.deinit();

    _ = g_gemm_calls.fetchAdd(1, .monotonic);
    if (!g_prerot_nax_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged pre-rotated NAX W8A8 GEMM (M={d}, N={d}, K={d}, scale={s})\n", .{ m, n, k, @tagName(hw.fmt.scale) });
    }
    if (hw.fmt.scale == .row) {
        return try tnx.gemmI8(qa.q, qa.s, hw.q, hw.s, out_dt, s);
    }
    const blk_cfg = blockConfigForHint8(hw.fmt, m, n, k) orelse return error.Hint8BlockConfigMissing;
    return try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_cfg, out_dt, s);
}

/// Test-only override for `g_prerot_w8a16_min_m` (`-1`=unset, `0`=off, `1..32`=min M); returns previous raw state.
pub fn setPreRotW8a16MinMOverrideForTest(val: c_int) c_int {
    return g_prerot_w8a16_min_m.swap(val, .monotonic);
}

/// Test-only override for `g_w8a16_bm8_min_m` (`-1`=unset, `0`=off, `1..16`=min M); returns previous raw state.
pub fn setW8a16Bm8MinMOverrideForTest(val: c_int) c_int {
    return g_w8a16_bm8_min_m.swap(val, .monotonic);
}

fn smallMNaxMinM() c_int {
    const cached = g_smallm_nax_min_m.load(.monotonic);
    if (cached != 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_SMALLM_NAX_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch break :blk 17;
        if (parsed < 1 or parsed > 32) break :blk 17;
        break :blk parsed;
    } else 17;
    g_smallm_nax_min_m.store(val, .monotonic);
    return val;
}

fn trySmallMNaxGemm(
    flat_x: Array,
    x_ctx: ?*anyopaque,
    hw: *const Hint8Weight,
    ac: *ActCache,
    out_dt: mlx.mlx_dtype,
    m: c_int,
    n: c_int,
    k: c_int,
    s: Stream,
) !?Array {
    if (!smallMNaxEnabled() or hw.fmt.scale != .block or hw.fmt.h != 256 or hw.fmt.b != 256 or tnx.refusalQuantActSmallM(flat_x) != null) {
        return null;
    }
    const bn_n: c_int = if (n <= 2048) 32 else 64;
    if (narrowReuseB256Enabled() and x_ctx != null and
        m > tnx.hint8_gemv.max_m and m <= tnx.hint8_decode.narrow_max_m and
        ac.x_ctx == x_ctx and ac.m == m and ac.k == k)
    {
        if (ac.qa_b256) |qa_blk| {
            if (tnx.hint8_decode.refusalGemmI8NarrowB256FBlkMajorXs(qa_blk.q, qa_blk.s, hw.q, hw.s, out_dt, bn_n, 4) == null) {
                _ = g_gemv_w8a8_calls.fetchAdd(1, .monotonic);
                if (!g_narrow_reuse_b256_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged narrow NAX B256F zero-copy block-major xs reuse (M={d}, N={d}, K={d}, BN={d})\n", .{ m, n, k, bn_n });
                }
                return try tnx.hint8_decode.gemmI8NarrowB256FBlkMajorXs(qa_blk.q, qa_blk.s, hw.q, hw.s, out_dt, bn_n, 4, s);
            }
        }
    }
    const qa_sm = try ac.getQuantSmallB256(x_ctx, flat_x, s);
    if (tnx.hint8_decode.refusalGemmI8NarrowB256F(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt, bn_n, 4) != null) {
        return null;
    }
    _ = g_gemv_w8a8_calls.fetchAdd(1, .monotonic);
    if (!g_gemv_w8a8_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged small-M narrow NAX W8A8 B256F GEMM (M={d}, N={d}, K={d}, BN={d})\n", .{ m, n, k, bn_n });
    }
    return try tnx.hint8_decode.gemmI8NarrowB256F(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt, bn_n, 4, s);
}

pub fn stats() struct { gemm: u64, gemm_narrow: u64, gemv_w8a8: u64, gemv: u64, gemv_hw: u64, gemv_hw_b256: u64 } {
    return .{
        .gemm = g_gemm_calls.load(.monotonic),
        .gemm_narrow = g_gemm_narrow_calls.load(.monotonic),
        .gemv_w8a8 = g_gemv_w8a8_calls.load(.monotonic),
        .gemv = g_gemv_calls.load(.monotonic),
        .gemv_hw = g_gemv_hw_calls.load(.monotonic),
        .gemv_hw_b256 = g_gemv_hw_b256_calls.load(.monotonic),
    };
}

/// Concatenates sibling LinearWeights sharing input width `K` along output dimension `N`.
pub fn joinWeights(allocator: std.mem.Allocator, parts: []const LinearWeight, s: Stream) !LinearWeight {
    std.debug.assert(parts.len > 0);
    if (parts.len == 1) {
        return switch (parts[0]) {
            .bf16 => |w| .{ .bf16 = try cmm.cloneArr(w) },
            .hint8 => |hw| .{ .hint8 = .{
                .q = try cmm.cloneArr(hw.q),
                .s = try cmm.cloneArr(hw.s),
                .fmt = hw.fmt,
                .rows = hw.rows,
                .cols = hw.cols,
            } },
            .q4 => |qw| .{ .q4 = .{
                .w = try cmm.cloneArr(qw.w),
                .scales = try cmm.cloneArr(qw.scales),
                .biases = try cmm.cloneArr(qw.biases),
                .rows = qw.rows,
                .cols = qw.cols,
                .bits = qw.bits,
                .group_size = qw.group_size,
            } },
        };
    }

    const first = parts[0];
    switch (first) {
        .bf16 => {
            const arrs = try allocator.alloc(Array, parts.len);
            defer allocator.free(arrs);
            for (parts, 0..) |pt, idx| {
                if (pt != .bf16) return error.JoinedWeightFormatMismatch;
                arrs[idx] = pt.bf16;
            }
            const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
            defer _ = mlx.mlx_vector_array_free(vec);
            var cat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cat);
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
            var cat_c = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cat_c);
            try mlx.check(mlx.mlx_contiguous(&cat_c, cat, true, s));
            _ = mlx.mlx_array_free(cat);
            return .{ .bf16 = cat_c };
        },
        .hint8 => |h0| {
            const qs = try allocator.alloc(Array, parts.len);
            defer allocator.free(qs);
            const ss = try allocator.alloc(Array, parts.len);
            defer allocator.free(ss);
            var total_rows: u32 = 0;
            for (parts, 0..) |pt, idx| {
                if (pt != .hint8) return error.JoinedWeightFormatMismatch;
                const hi = pt.hint8;
                if (hi.cols != h0.cols or !std.meta.eql(hi.fmt, h0.fmt)) return error.JoinedWeightFormatMismatch;
                qs[idx] = hi.q;
                ss[idx] = hi.s;
                total_rows += hi.rows;
            }
            const q_vec = mlx.mlx_vector_array_new_data(qs.ptr, qs.len);
            defer _ = mlx.mlx_vector_array_free(q_vec);
            var q_cat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q_cat);
            try mlx.check(mlx.mlx_concatenate_axis(&q_cat, q_vec, 0, s));
            var q_c = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q_c);
            try mlx.check(mlx.mlx_contiguous(&q_c, q_cat, true, s));
            _ = mlx.mlx_array_free(q_cat);

            const s_vec = mlx.mlx_vector_array_new_data(ss.ptr, ss.len);
            defer _ = mlx.mlx_vector_array_free(s_vec);
            const sc_axis: c_int = if (h0.fmt.scale == .row) 0 else 1;
            var s_cat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(s_cat);
            try mlx.check(mlx.mlx_concatenate_axis(&s_cat, s_vec, sc_axis, s));
            var s_c = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(s_c);
            try mlx.check(mlx.mlx_contiguous(&s_c, s_cat, true, s));
            _ = mlx.mlx_array_free(s_cat);

            return .{ .hint8 = .{
                .q = q_c,
                .s = s_c,
                .fmt = h0.fmt,
                .rows = total_rows,
                .cols = h0.cols,
            } };
        },
        .q4 => |q0| {
            const ws = try allocator.alloc(Array, parts.len);
            defer allocator.free(ws);
            const ss = try allocator.alloc(Array, parts.len);
            defer allocator.free(ss);
            const bs = try allocator.alloc(Array, parts.len);
            defer allocator.free(bs);
            var total_rows: u32 = 0;
            for (parts, 0..) |pt, idx| {
                if (pt != .q4) return error.JoinedWeightFormatMismatch;
                const qi = pt.q4;
                if (qi.cols != q0.cols or qi.bits != q0.bits or qi.group_size != q0.group_size) return error.JoinedWeightFormatMismatch;
                ws[idx] = qi.w;
                ss[idx] = qi.scales;
                bs[idx] = qi.biases;
                total_rows += qi.rows;
            }
            const catContigAxis0 = struct {
                fn run(arrs: []const Array, st: Stream) !Array {
                    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var cat = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(cat);
                    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, st));
                    var c_arr = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(c_arr);
                    try mlx.check(mlx.mlx_contiguous(&c_arr, cat, true, st));
                    return c_arr;
                }
            }.run;

            const w_c = try catContigAxis0(ws, s);
            errdefer _ = mlx.mlx_array_free(w_c);
            const s_c = try catContigAxis0(ss, s);
            errdefer _ = mlx.mlx_array_free(s_c);
            const b_c = try catContigAxis0(bs, s);
            errdefer _ = mlx.mlx_array_free(b_c);

            return .{ .q4 = .{
                .w = w_c,
                .scales = s_c,
                .biases = b_c,
                .rows = total_rows,
                .cols = q0.cols,
                .bits = q0.bits,
                .group_size = q0.group_size,
            } };
        },
    }
}

/// Caches the rotated or quantized representation of a shared activation tensor `x_2d [M, K]`
/// so sibling projections (e.g. Q/K/V/indexer, GDN qkv/z, shared gate/up) rotate/quantize once.
pub const ActCache = struct {
    x_ctx: ?*anyopaque = null,
    m: c_int = 0,
    k: c_int = 0,
    rot_f32: Array = .{ .ctx = null },
    rot_bf16: Array = .{ .ctx = null },
    qa_b256: ?tnx.QuantI8 = null,
    qa_rf: ?tnx.QuantI8 = null,
    qa_small_b256: ?tnx.QuantI8 = null,

    pub fn deinit(self: *ActCache) void {
        if (self.rot_f32.ctx != null) _ = mlx.mlx_array_free(self.rot_f32);
        if (self.rot_bf16.ctx != null) _ = mlx.mlx_array_free(self.rot_bf16);
        if (self.qa_b256) |*q| q.deinit();
        if (self.qa_rf) |*q| q.deinit();
        if (self.qa_small_b256) |*q| q.deinit();
        self.* = .{};
    }

    pub fn prepareFor(self: *ActCache, key_ctx: ?*anyopaque, x_2d: Array) void {
        if (x_2d.ctx == null) {
            if (self.x_ctx != key_ctx or self.qa_b256 == null) {
                self.deinit();
                self.x_ctx = key_ctx;
            }
            return;
        }
        const sh = mlx.getShape(x_2d);
        if (self.x_ctx != key_ctx or self.m != sh[0] or self.k != sh[1]) {
            self.deinit();
            self.x_ctx = key_ctx;
            self.m = sh[0];
            self.k = sh[1];
        }
    }

    pub fn seedRot(self: *ActCache, key_ctx: ?*anyopaque, m: c_int, k: c_int, rot: Array) !void {
        if (rot.ctx == null) return;
        const rsh = mlx.getShape(rot);
        if (rsh.len != 2 or rsh[0] != m or rsh[1] != k) return;
        const r_dt = mlx.mlx_array_dtype(rot);
        if (r_dt != .float32 and r_dt != .bfloat16) return;
        if (self.x_ctx != key_ctx or self.m != m or self.k != k) {
            self.deinit();
            self.x_ctx = key_ctx;
            self.m = m;
            self.k = k;
        }
        const cloned = try cmm.cloneArr(rot);
        if (r_dt == .float32) {
            if (self.rot_f32.ctx != null) _ = mlx.mlx_array_free(self.rot_f32);
            self.rot_f32 = cloned;
        } else {
            if (self.rot_bf16.ctx != null) _ = mlx.mlx_array_free(self.rot_bf16);
            self.rot_bf16 = cloned;
        }
    }

    pub fn seedQuantB256(self: *ActCache, key_ctx: ?*anyopaque, k: c_int, xq: Array, xs: Array) !void {
        if (xq.ctx == null or xs.ctx == null) return;
        if (k < 256 or @rem(k, 256) != 0) return;
        const qsh = mlx.getShape(xq);
        if (qsh.len != 2 or qsh[0] < 1 or qsh[1] != k) return;
        const m = qsh[0];
        const ssh = mlx.getShape(xs);
        const nb = @divExact(k, 256);
        if (ssh.len != 2 or ssh[0] != nb or ssh[1] != m) return;
        if (mlx.mlx_array_dtype(xq) != .int8 or mlx.mlx_array_dtype(xs) != .float32) return;
        if (self.x_ctx != key_ctx or self.m != m or self.k != k) {
            self.deinit();
            self.x_ctx = key_ctx;
            self.m = m;
            self.k = k;
        }
        const q_cloned = try cmm.cloneArr(xq);
        errdefer _ = mlx.mlx_array_free(q_cloned);
        const s_cloned = try cmm.cloneArr(xs);
        if (self.qa_b256) |*old| old.deinit();
        self.qa_b256 = .{ .q = q_cloned, .s = s_cloned };
    }

    pub fn getRotF32(self: *ActCache, key_ctx: ?*anyopaque, x_2d: Array, s: Stream) !Array {
        if (x_2d.ctx == null) {
            if (self.rot_f32.ctx != null and self.x_ctx == key_ctx) return self.rot_f32;
            return error.MissingPreQuantizedInput;
        }
        self.prepareFor(key_ctx, x_2d);
        if (self.rot_f32.ctx == null) {
            self.rot_f32 = if (self.m <= tnx.hint8_gemv.max_m)
                try tnx.rotateHint8XWithDtype(x_2d, .float32, s)
            else
                try tnx.rotateHint8(x_2d, 256, .float32, s);
        }
        return self.rot_f32;
    }

    pub fn getRotBf16(self: *ActCache, key_ctx: ?*anyopaque, x_2d: Array, s: Stream) !Array {
        if (x_2d.ctx == null) {
            if (self.rot_bf16.ctx != null and self.x_ctx == key_ctx) return self.rot_bf16;
            return error.MissingPreQuantizedInput;
        }
        self.prepareFor(key_ctx, x_2d);
        if (self.rot_bf16.ctx == null) {
            self.rot_bf16 = if (self.m <= tnx.hint8_gemv.max_m)
                try tnx.rotateHint8XWithDtype(x_2d, .bfloat16, s)
            else
                try tnx.rotateHint8(x_2d, 256, .bfloat16, s);
        }
        return self.rot_bf16;
    }

    pub fn getQuant(self: *ActCache, key_ctx: ?*anyopaque, x_2d: Array, fmt: Format, s: Stream) !tnx.QuantI8 {
        if (x_2d.ctx == null) {
            if (self.qa_b256) |qa| {
                if (self.x_ctx == key_ctx and fmt.scale != .row) return qa;
            }
            return error.MissingPreQuantizedInput;
        }
        self.prepareFor(key_ctx, x_2d);
        if (fmt.scale == .row) {
            if (self.qa_rf == null) self.qa_rf = try tnx.quantizeI8(x_2d, fmt, .x, s);
            return self.qa_rf.?;
        }
        if (self.qa_b256 == null) self.qa_b256 = try tnx.quantizeI8(x_2d, fmt, .x, s);
        return self.qa_b256.?;
    }

    /// Computes both `(q, s)` and rotated `rot_bf16`/`rot_f32` in one fused launch (`quantizeI8WithRot`)
    /// when neither is cached yet, populating both slots in `ActCache` so downstream consumers skip `rotateHint8`.
    pub fn getQuantWithRot(
        self: *ActCache,
        key_ctx: ?*anyopaque,
        x_2d: Array,
        fmt: Format,
        rot_dt: mlx.mlx_dtype,
        s: Stream,
    ) !tnx.QuantI8 {
        if (x_2d.ctx == null) {
            return self.getQuant(key_ctx, x_2d, fmt, s);
        }
        self.prepareFor(key_ctx, x_2d);
        const want_f32 = rot_dt == .float32;
        const has_rot = if (want_f32) self.rot_f32.ctx != null else self.rot_bf16.ctx != null;
        const can_fuse_rot = !has_rot and fmt.h == 256 and (rot_dt == .bfloat16 or rot_dt == .float32);
        if (fmt.scale == .row) {
            if (self.qa_rf) |qa| return qa;
            if (can_fuse_rot) {
                const qr = try tnx.quantizeI8WithRot(x_2d, fmt, .x, rot_dt, s);
                self.qa_rf = .{ .q = qr.q, .s = qr.s };
                if (want_f32) {
                    self.rot_f32 = qr.x_rot;
                } else {
                    self.rot_bf16 = qr.x_rot;
                }
                return self.qa_rf.?;
            }
            self.qa_rf = try tnx.quantizeI8(x_2d, fmt, .x, s);
            return self.qa_rf.?;
        }
        if (self.qa_b256) |qa| return qa;
        if (can_fuse_rot) {
            const qr = try tnx.quantizeI8WithRot(x_2d, fmt, .x, rot_dt, s);
            self.qa_b256 = .{ .q = qr.q, .s = qr.s };
            if (want_f32) {
                self.rot_f32 = qr.x_rot;
            } else {
                self.rot_bf16 = qr.x_rot;
            }
            return self.qa_b256.?;
        }
        self.qa_b256 = try tnx.quantizeI8(x_2d, fmt, .x, s);
        return self.qa_b256.?;
    }

    pub fn getQuantSmallB256(self: *ActCache, key_ctx: ?*anyopaque, x_2d: Array, s: Stream) !tnx.QuantI8 {
        if (x_2d.ctx == null) return error.MissingPreQuantizedInput;
        self.prepareFor(key_ctx, x_2d);
        if (self.qa_small_b256 == null) self.qa_small_b256 = try tnx.quantizeActSmallM(x_2d, true, s);
        return self.qa_small_b256.?;
    }
};

fn q4Matmul(x: Array, qw: *const Q4AffineWeight, s: Stream) !Array {
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_quantized_matmul(
        &y,
        x,
        qw.w,
        qw.scales,
        qw.biases,
        true,
        mlx.mlx_optional_int.some(@intCast(qw.group_size)),
        mlx.mlx_optional_int.some(@intCast(qw.bits)),
        "affine",
        s,
    ));
    return y;
}

fn q4MatmulTyped(x: Array, qw: *const Q4AffineWeight, out_dt: mlx.mlx_dtype, s: Stream) !Array {
    const y = try q4Matmul(x, qw, s);
    if (mlx.mlx_array_dtype(y) == out_dt) return y;
    defer _ = mlx.mlx_array_free(y);
    var y_cast = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cast);
    try mlx.check(mlx.mlx_astype(&y_cast, y, out_dt, s));
    return y_cast;
}

pub fn decodeQ4Eligible(m: c_int, n: c_int, k: c_int) bool {
    if (trunkQ4AllEnabled()) return true;
    // At M=3, N<=2048, K>2048 (out_proj / o_proj), gemvHint8PreRotated (0.024ms) beats both
    // mlx_qmm (0.072ms) and gemvQ4G64PreRotated (0.063ms) by ~3x.
    if (m == 3 and n <= 2048 and k > 2048) return false;
    return true;
}

fn decodeQ4Matmul(
    x_rot: Array,
    dq4: *const Q4AffineWeight,
    m: c_int,
    n: c_int,
    k: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    if (!q4MlxFallbackEnabled() and mlx.streamIsGpu(s) and m == 1 and n >= 4096 and k == 2048 and
        mlx.mlx_array_dtype(x_rot) == .bfloat16 and dq4.bits == 4 and dq4.group_size == 64)
    {
        return try tnx.hint8_decode.gemvQ4G64PreRotated(x_rot, dq4.w, dq4.scales, dq4.biases, out_dt, s);
    }
    return try q4MatmulTyped(x_rot, dq4, out_dt, s);
}

pub fn preRotatedEligible(lw: *const LinearWeight, m: c_int, s: Stream) bool {
    return preRotatedEligibleOpts(lw, m, true, s);
}

pub fn preRotatedEligibleOpts(lw: *const LinearWeight, m: c_int, allow_w32: bool, s: Stream) bool {
    if (!mlx.streamIsGpu(s) or lw.* != .hint8) return false;
    if (m < 1 or m > w8a16PreRotatedMaxM()) return false;
    const hw = &lw.hint8;
    if (hw.fmt.h != 256) return false;
    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);
    const m_eff = @min(m, tnx.hint8_w8a16_b256.max_m);
    const prerot_w8a16_min = preRotW8a16MinM();
    const prerot_w8a16_on = (prerot_w8a16_min > 0 and m >= prerot_w8a16_min);
    const w8a16_ok = !trunkQ4AllEnabled() and hw.decode_q4 == null and
        hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256 and
        (prerot_w8a16_on or w8a16DecodeActive(m_eff, n, k) or (allow_w32 and decW32Active(m_eff, n, k)) or w8a16Bm8Active(m, n, k));
    if (m > tnx.hint8_gemv.max_m) return w8a16_ok;
    if (hw.decode_q4 != null and decodeQ4Eligible(m, n, k)) return true;
    const w8a8_mode = w8a8DecodeMode();
    if (!(w8a16DecodeActive(m, n, k) or (allow_w32 and decW32Active(m, n, k)) or w8a16Bm8Active(m, n, k)) and w8a8_mode != .off and w8a8DecodeActiveForShape(m, n) and
        hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256)
    {
        return false;
    }
    if (hw.fmt.scale == .row and hw.cols == 256) return false;
    return true;
}

pub fn preRotatedDtype(lw: *const LinearWeight, m: c_int) mlx.mlx_dtype {
    return preRotatedDtypeOpts(lw, m, true);
}

pub fn preRotatedDtypeOpts(lw: *const LinearWeight, m: c_int, allow_w32: bool) mlx.mlx_dtype {
    if (lw.* == .hint8) {
        const hw = &lw.hint8;
        const n: c_int = @intCast(hw.rows);
        const k: c_int = @intCast(hw.cols);
        if (hw.decode_q4 != null and decodeQ4Eligible(m, n, k)) return .bfloat16;
        if (m >= 1 and m <= w8a16PreRotatedMaxM()) {
            const m_eff = @min(m, tnx.hint8_w8a16_b256.max_m);
            const prerot_w8a16_min = preRotW8a16MinM();
            const prerot_w8a16_on = (prerot_w8a16_min > 0 and m >= prerot_w8a16_min);
            if ((prerot_w8a16_on or w8a16DecodeActive(m_eff, n, k) or (allow_w32 and decW32Active(m_eff, n, k)) or w8a16Bm8Active(m, n, k)) and
                hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256)
            {
                return .bfloat16;
            }
        }
    }
    return if (xrotF32Enabled()) .float32 else .bfloat16;
}

/// Execute `y = x @ W^T` using a pre-rotated H=256 activation `[M, K]` returning 2D `[M, N]`.
pub fn matmulWithPreRotated2d(
    x_rot: Array,
    lw: *const LinearWeight,
    batch: c_int,
    seq_len: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    return matmulWithPreRotatedCore(x_rot, lw, batch, seq_len, out_dt, true, s);
}

/// Execute `y = x @ W^T` using pre-rotated `[M, K]`, returning 3D `[batch, seq_len, N]` (optional `DEC_W32` opt-out).
pub fn matmulWithPreRotatedOpts(
    x_rot: Array,
    lw: *const LinearWeight,
    batch: c_int,
    seq_len: c_int,
    out_dt: mlx.mlx_dtype,
    allow_w32: bool,
    s: Stream,
) !Array {
    const y_2d = try matmulWithPreRotatedCore(x_rot, lw, batch, seq_len, out_dt, allow_w32, s);
    defer _ = mlx.mlx_array_free(y_2d);
    const n: c_int = @intCast(lw.hint8.rows);
    var out3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out3);
    try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ batch, seq_len, n }, 3, s));
    return out3;
}

fn matmulWithPreRotatedCore(
    x_rot: Array,
    lw: *const LinearWeight,
    batch: c_int,
    seq_len: c_int,
    out_dt: mlx.mlx_dtype,
    allow_w32: bool,
    s: Stream,
) !Array {
    if (lw.* != .hint8) return error.InvalidHint8Format;
    const hw = &lw.hint8;
    const m = batch * seq_len;
    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);
    const m_eff = @min(m, tnx.hint8_w8a16_b256.max_m);
    const prerot_w8a16_min = preRotW8a16MinM();
    const prerot_w8a16_on = (prerot_w8a16_min > 0 and m >= prerot_w8a16_min);
    if (hw.decode_q4 != null and decodeQ4Eligible(m, n, k) and m <= tnx.hint8_gemv.max_m and mlx.mlx_array_dtype(x_rot) == .bfloat16) {
        return try decodeQ4Matmul(x_rot, &hw.decode_q4.?, m, n, k, out_dt, s);
    } else if (m >= 1 and m <= w8a16PreRotatedMaxM() and
        (prerot_w8a16_on or w8a16DecodeActive(m_eff, n, k) or (allow_w32 and decW32Active(m_eff, n, k)) or w8a16Bm8Active(m, n, k)) and
        hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256 and
        mlx.mlx_array_dtype(x_rot) == .bfloat16 and tnx.hint8_w8a16_b256.refusalPreRotated(x_rot, hw.q, hw.s, out_dt) == null)
    {
        const cfg = w8a16CfgForShape(n, k);
        _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
        if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged W8A16 B256F HW NAX GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
        }
        return try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
    } else {
        _ = g_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT8 GEMV (M={d}, N={d}, K={d})\n", .{ m, n, k });
        }
        const nsg: c_int = if (n <= 512) 2 else 4;
        return try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, hw.q, hw.s, out_dt, nsg, s);
    }
}

/// Execute `y = x @ W^T` using a pre-rotated H=256 activation `[M, K]` for 3D `[batch, seq_len, N]` output.
pub fn matmulWithPreRotated(
    x_rot: Array,
    lw: *const LinearWeight,
    batch: c_int,
    seq_len: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    return matmulWithPreRotatedOpts(x_rot, lw, batch, seq_len, out_dt, true, s);
}

pub fn matmulOutDtype(x_dt: mlx.mlx_dtype) mlx.mlx_dtype {
    return if (x_dt == .float32) .bfloat16 else x_dt;
}

/// Execute `y = x @ W^T` for 2D or 3D `x [..., K]`.
pub fn matmul(x: Array, lw: *const LinearWeight, cache: ?*ActCache, s: Stream) !Array {
    switch (lw.*) {
        .bf16 => |w_t| {
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_matmul(&y, x, w_t, s));
            return y;
        },
        .hint8 => |*hw| return matmulHint8Impl(x, hw, cache, false, null, s),
        .q4 => |*qw| return q4Matmul(x, qw, s),
    }
}

/// Execute `y = x @ W^T` returning 2D `[M, N]` regardless of whether `x` is 2D or 3D.
pub fn matmulTo2d(x: Array, lw: *const LinearWeight, cache: ?*ActCache, s: Stream) !Array {
    return matmulTo2dWithOutDt(x, lw, cache, null, s);
}

/// Execute `y = x @ W^T` returning 2D `[M, N]` in `out_dt_opt` (or `matmulOutDtype(x_dt)` when `null`).
pub fn matmulTo2dWithOutDt(
    x: Array,
    lw: *const LinearWeight,
    cache: ?*ActCache,
    out_dt_opt: ?mlx.mlx_dtype,
    s: Stream,
) !Array {
    switch (lw.*) {
        .hint8 => |*hw| return matmulHint8Impl(x, hw, cache, true, out_dt_opt, s),
        .bf16, .q4 => {
            const y = try matmul(x, lw, cache, s);
            const ndim = mlx.mlx_array_ndim(y);
            var y2 = y;
            if (ndim != 2) {
                defer _ = mlx.mlx_array_free(y);
                const ysh = mlx.getShape(y);
                var m_tot: c_int = 1;
                for (ysh[0 .. ndim - 1]) |d| m_tot *= d;
                var reshaped = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(reshaped);
                try mlx.check(mlx.mlx_reshape(&reshaped, y, &[_]c_int{ m_tot, ysh[ndim - 1] }, 2, s));
                y2 = reshaped;
            }
            if (out_dt_opt) |want_dt| {
                if (mlx.mlx_array_dtype(y2) != want_dt) {
                    defer _ = mlx.mlx_array_free(y2);
                    var cast_y = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cast_y);
                    try mlx.check(mlx.mlx_astype(&cast_y, y2, want_dt, s));
                    return cast_y;
                }
            }
            return y2;
        },
    }
}

pub fn matmulHint8(x: Array, hw: *const Hint8Weight, cache: ?*ActCache, s: Stream) !Array {
    return matmulHint8Impl(x, hw, cache, false, null, s);
}

fn matmulHint8Impl(
    x: Array,
    hw: *const Hint8Weight,
    cache: ?*ActCache,
    return_2d: bool,
    out_dt_opt: ?mlx.mlx_dtype,
    s: Stream,
) !Array {
    const ndim = mlx.mlx_array_ndim(x);
    if (ndim < 2 or ndim > 3) return error.InvalidHint8Rank;
    const x_sh = mlx.getShape(x);
    const x_dt = mlx.mlx_array_dtype(x);
    const out_dt: mlx.mlx_dtype = out_dt_opt orelse matmulOutDtype(x_dt);

    const k: c_int = @intCast(hw.cols);
    const n: c_int = @intCast(hw.rows);
    var m: c_int = 1;
    for (x_sh[0 .. ndim - 1]) |d| m *= d;
    if (x_sh[ndim - 1] != k) return error.Hint8ShapeMismatch;

    const fx = try flatContiguous2d(x, ndim, m, k, s);
    defer fx.deinit();
    const flat_x = fx.arr;

    var local_cache: ActCache = .{};
    defer local_cache.deinit();
    const ac = cache orelse &local_cache;

    const y_2d = if (hw.decode_q4 != null and ((decodeQ4Eligible(m, n, k) and m <= tnx.hint8_gemv.max_m) or trunkQ4AllEnabled())) blk_q4: {
        const x_rot_bf = try ac.getRotBf16(x.ctx, flat_x, s);
        break :blk_q4 try decodeQ4Matmul(x_rot_bf, &hw.decode_q4.?, m, n, k, out_dt, s);
    } else if (m <= tnx.hint8_gemv.max_m) blk_gemv: {
        if (hw.fmt.scale == .row and k == 256) {
            if (w8a16DecodeMode() == .force_on) {
                const x_rot_bf = try ac.getRotBf16(x.ctx, flat_x, s);
                if (tnx.hint8_decode.refusalW8a16HwPreRotated(x_rot_bf, hw.q, hw.s, out_dt) == null) {
                    const use_bn32 = (n <= 4096);
                    const bn_p: c_int = if (use_bn32) 32 else 64;
                    const ks_p: c_int = if (use_bn32) 4 else 2;
                    _ = g_gemv_hw_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged W8A16 HW NAX GEMV (K=256 RF, M={d}, N={d})\n", .{ m, n });
                    }
                    break :blk_gemv try tnx.hint8_decode.gemvHint8W8a16HwPreRotated(x_rot_bf, hw.q, hw.s, out_dt, bn_p, ks_p, s);
                }
            } else if (tnx.hint8_decode.refusalGemmI8NarrowFused(flat_x, hw.q, hw.s, out_dt) == null) {
                _ = g_gemm_narrow_calls.fetchAdd(1, .monotonic);
                if (!g_gemm_narrow_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged NAX W8A8 narrow fused GEMM (K=256 RF, M={d}, N={d})\n", .{ m, n });
                }
                break :blk_gemv try tnx.hint8_decode.gemmI8NarrowFused(flat_x, hw.q, hw.s, out_dt, s);
            }
        }
        if (hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256) {
            if (decW32Active(m, n, k)) {
                const cfg = w8a16CfgForShape(n, k);
                if (ac.x_ctx == x.ctx and ac.m == m and ac.k == k and ac.rot_bf16.ctx != null and
                    tnx.hint8_w8a16_b256.refusalPreRotated(ac.rot_bf16, hw.q, hw.s, out_dt) == null)
                {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged DEC_W32 cached-rot W8A16 B256F GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(ac.rot_bf16, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
                if (tnx.hint8_w8a16_b256.refusal(flat_x, hw.q, hw.s, out_dt) == null) {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged DEC_W32 single-launch W8A16 B256F GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256WithOpts(flat_x, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
                const x_rot_bf = try ac.getRotBf16(x.ctx, flat_x, s);
                if (tnx.hint8_w8a16_b256.refusalPreRotated(x_rot_bf, hw.q, hw.s, out_dt) == null) {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged DEC_W32 cached-rot W8A16 B256F GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot_bf, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
            }
            if (w8a16Bm8Active(m, n, k)) {
                const cfg = w8a16CfgForShape(n, k);
                if (ac.x_ctx == x.ctx and ac.m == m and ac.k == k and ac.rot_bf16.ctx != null and
                    tnx.hint8_w8a16_b256.refusalPreRotated(ac.rot_bf16, hw.q, hw.s, out_dt) == null)
                {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged W8A16_BM8 cached-rot B256F NAX GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(ac.rot_bf16, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
                if (cache == null and tnx.hint8_w8a16_b256.refusal(flat_x, hw.q, hw.s, out_dt) == null) {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged W8A16_BM8 single-launch B256F NAX GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256WithOpts(flat_x, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
                const x_rot_bf = try ac.getRotBf16(x.ctx, flat_x, s);
                if (tnx.hint8_w8a16_b256.refusalPreRotated(x_rot_bf, hw.q, hw.s, out_dt) == null) {
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged W8A16_BM8 pre-rot B256F NAX GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot_bf, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
            }
            if (w8a16DecodeActive(m, n, k)) {
                const x_rot_bf = try ac.getRotBf16(x.ctx, flat_x, s);
                if (tnx.hint8_w8a16_b256.refusalPreRotated(x_rot_bf, hw.q, hw.s, out_dt) == null) {
                    const cfg = w8a16CfgForShape(n, k);
                    _ = g_gemv_hw_b256_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_hw_b256_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged W8A16 B256F HW NAX GEMV (M={d}, N={d}, K={d}, bn={d}, ks={d})\n", .{ m, n, k, cfg.bn, cfg.ks });
                    }
                    break :blk_gemv try tnx.hint8_w8a16_b256.gemvW8a16B256PreRotatedWithOpts(x_rot_bf, hw.q, hw.s, out_dt, cfg.bn, cfg.ks, s);
                }
            }
        }
        const w8a8_mode = w8a8DecodeMode();
        if (w8a8_mode != .off and m >= 3 and hw.fmt.scale == .block and hw.fmt.h == 256 and hw.fmt.b == 256 and tnx.refusalQuantActSmallM(flat_x) == null) {
            if (w8a8_mode == .nax and n >= 4096) {
                const qa_sm = try ac.getQuantSmallB256(x.ctx, flat_x, s);
                if (tnx.hint8_decode.refusalGemmI8NarrowB256F(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt, 64, 4) == null) {
                    _ = g_gemv_w8a8_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_w8a8_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged NAX W8A8 B256F small-M GEMM (M={d}, N={d}, K={d})\n", .{ m, n, k });
                    }
                    break :blk_gemv try tnx.hint8_decode.gemmI8NarrowB256F(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt, 64, 4, s);
                }
            } else if (w8a8_mode == .simd or (w8a8_mode == .simd_large and n >= 4096)) {
                const qa_sm = try ac.getQuantSmallB256(x.ctx, flat_x, s);
                if (tnx.hint8_decode.refusalGemvI8B256SmallM(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt) == null) {
                    _ = g_gemv_w8a8_calls.fetchAdd(1, .monotonic);
                    if (!g_gemv_w8a8_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] engaged SIMD W8A8 B256F small-M GEMV (M={d}, N={d}, K={d})\n", .{ m, n, k });
                    }
                    const nsg_i8: c_int = if (n <= 512) 2 else 4;
                    break :blk_gemv try tnx.hint8_decode.gemvI8B256SmallM(qa_sm.q, qa_sm.s, hw.q, hw.s, out_dt, nsg_i8, s);
                }
            }
        }
        if (m >= 2 and m >= smallMNaxMinM()) {
            if (try trySmallMNaxGemm(flat_x, x.ctx, hw, ac, out_dt, m, n, k, s)) |y_small_nax| {
                break :blk_gemv y_small_nax;
            }
        }
        if (cache == null and m == 1 and n <= 2048 and k <= 1024 and tnx.hint8_gemv.refusal(flat_x, hw.q, hw.s, out_dt) == null) {
            _ = g_gemv_calls.fetchAdd(1, .monotonic);
            if (!g_gemv_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HINT8 fused GEMV (M={d}, N={d}, K={d})\n", .{ m, n, k });
            }
            break :blk_gemv try tnx.hint8_decode.gemvHint8Fused(flat_x, hw.q, hw.s, out_dt, s);
        }
        const x_rot = if (xrotF32Enabled())
            try ac.getRotF32(x.ctx, flat_x, s)
        else
            try ac.getRotBf16(x.ctx, flat_x, s);
        _ = g_gemv_calls.fetchAdd(1, .monotonic);
        if (!g_gemv_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged HINT8 GEMV (M={d}, N={d}, K={d})\n", .{ m, n, k });
        }
        const nsg: c_int = if (n <= 512) 2 else 4;
        break :blk_gemv try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, hw.q, hw.s, out_dt, nsg, s);
    } else blk_gemm: {
        if (m <= 32) {
            if (try trySmallMNaxGemm(flat_x, x.ctx, hw, ac, out_dt, m, n, k, s)) |y_small_nax| {
                break :blk_gemm y_small_nax;
            }
        }
        const qa = try ac.getQuant(x.ctx, flat_x, hw.fmt, s);
        _ = g_gemm_calls.fetchAdd(1, .monotonic);
        if (!g_gemm_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged NAX W8A8 GEMM (M={d}, N={d}, K={d}, scale={s})\n", .{ m, n, k, @tagName(hw.fmt.scale) });
        }
        if (hw.fmt.scale == .row) {
            break :blk_gemm try tnx.gemmI8(qa.q, qa.s, hw.q, hw.s, out_dt, s);
        }
        const blk_cfg = blockConfigForHint8(hw.fmt, m, n, k) orelse return error.Hint8BlockConfigMissing;
        break :blk_gemm try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_cfg, out_dt, s);
    };

    if (return_2d or ndim == 2) return y_2d;
    defer _ = mlx.mlx_array_free(y_2d);
    const y_3d = blk: {
        var out3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out3);
        try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ x_sh[0], x_sh[1], n }, 3, s));
        break :blk out3;
    };
    return y_3d;
}

/// Fused HINT8 LM-head GEMV + greedy argmax (`M = 1..16`).
/// Returns `[M]` `int32` token ids, or `null` if caller should fall back to `matmul`.
pub fn greedyArgmaxHint8(
    x: Array,
    lw: *const LinearWeight,
    suppress_mask: ?Array,
    s: Stream,
) !?Array {
    if (lw.* != .hint8) return null;
    const hw = &lw.hint8;
    const ndim = mlx.mlx_array_ndim(x);
    if (ndim < 2 or ndim > 3) return null;
    const x_sh = mlx.getShape(x);
    const x_dt = mlx.mlx_array_dtype(x);
    const out_dt: mlx.mlx_dtype = if (x_dt == .float32) .bfloat16 else x_dt;

    const k: c_int = @intCast(hw.cols);
    const n: c_int = @intCast(hw.rows);
    var m: c_int = 1;
    for (x_sh[0 .. ndim - 1]) |d| m *= d;
    if (x_sh[ndim - 1] != k) return null;
    if (m < 1 or m > tnx.hint8_gemv.max_m) return null;

    const fx = try flatContiguous2d(x, ndim, m, k, s);
    defer fx.deinit();
    const flat_x = fx.arr;

    if (tnx.hint8_decode.refusalArgmax(flat_x, hw.q, hw.s, out_dt, n, 1) != null) return null;
    if (suppress_mask) |sm| {
        const sm_sh = mlx.getShape(sm);
        if (mlx.mlx_array_dtype(sm) != .bool_ or sm_sh.len != 1 or sm_sh[0] < n) return null;
    }

    const pmass = try tnx.hint8_decode.gemvHint8BlockArgmax(flat_x, hw.q, hw.s, out_dt, n, 0.0, suppress_mask, 1, s);
    defer _ = mlx.mlx_array_free(pmass);

    const out_1d = try reshapeCol3Argmax(pmass, m, s);
    return out_1d;
}

fn reshapeCol3Argmax(pmass: Array, m: c_int, s: Stream) !Array {
    var pmass_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pmass_i32);
    try mlx.check(mlx.mlx_view(&pmass_i32, pmass, .int32, s));

    var col3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col3);
    try mlx.check(mlx.mlx_slice(&col3, pmass_i32, &[_]c_int{ 0, 0, 3 }, 3, &[_]c_int{ m, 1, 4 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    var col3_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col3_c);
    try mlx.check(mlx.mlx_contiguous(&col3_c, col3, false, s));

    var out_1d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_1d);
    try mlx.check(mlx.mlx_reshape(&out_1d, col3_c, &[_]c_int{m}, 1, s));
    return out_1d;
}

const FlatDraftInput = struct {
    flat_x: Array,
    owned: bool,
    m: c_int,
    out_dt: mlx.mlx_dtype,

    fn deinit(self: FlatDraftInput) void {
        if (self.owned) _ = mlx.mlx_array_free(self.flat_x);
    }
};

fn prepareFlatDraftInput(
    x: Array,
    k: c_int,
    vocab: c_int,
    max_m_allowed: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?FlatDraftInput {
    const ndim = mlx.mlx_array_ndim(x);
    if (ndim < 2 or ndim > 3) return null;
    const x_sh = mlx.getShape(x);
    const x_dt = mlx.mlx_array_dtype(x);
    if (x_dt != .bfloat16 and x_dt != .float32) return null;
    const out_dt: mlx.mlx_dtype = if (x_dt == .float32) .bfloat16 else x_dt;
    var m: c_int = 1;
    for (x_sh[0 .. ndim - 1]) |d| m *= d;
    if (x_sh[ndim - 1] != k or m < 1 or m > max_m_allowed) return null;
    if (k < 256 or @rem(k, 256) != 0) return null;

    if (suppress_mask) |sm| {
        const sm_sh = mlx.getShape(sm);
        if (mlx.mlx_array_dtype(sm) != .bool_ or sm_sh.len != 1 or sm_sh[0] < vocab) return null;
    }

    const fx = try flatContiguous2d(x, ndim, m, k, s);
    return .{ .flat_x = fx.arr, .owned = fx.owned, .m = m, .out_dt = out_dt };
}

/// Fused Q4-G64 draft-only LM-head GEMV + greedy argmax (`M = 1..16`).
pub fn greedyArgmaxQ4G64(
    x: Array,
    qw: *const tnx.hint8_decode.Q4G64Weight,
    vocab: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?Array {
    const qsh = mlx.getShape(qw.q);
    if (qsh.len != 2 or qsh[0] < vocab) return null;
    const k = qsh[1] * 2;
    const prep = (try prepareFlatDraftInput(x, k, vocab, tnx.hint8_gemv.max_m, suppress_mask, s)) orelse return null;
    defer prep.deinit();

    const pmass = try tnx.hint8_decode.gemvQ4G64BlockArgmax(prep.flat_x, qw.q, qw.s, prep.out_dt, vocab, 0.0, suppress_mask, 1, s);
    defer _ = mlx.mlx_array_free(pmass);
    return try reshapeCol3Argmax(pmass, prep.m, s);
}

/// Fused Q4-G64 draft-only LM-head GEMV + top-K + LogSumExp (`M = 1..16`, `top_k = 1..8`).
pub fn topKQ4G64(
    x: Array,
    qw: *const tnx.hint8_decode.Q4G64Weight,
    vocab: c_int,
    top_k: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?tnx.hint8_decode.TopKResult {
    if (top_k < 1 or top_k > 8 or top_k > vocab) return null;
    const qsh = mlx.getShape(qw.q);
    if (qsh.len != 2 or qsh[0] < vocab) return null;
    const k = qsh[1] * 2;
    const prep = (try prepareFlatDraftInput(x, k, vocab, tnx.hint8_gemv.max_m, suppress_mask, s)) orelse return null;
    defer prep.deinit();

    return try tnx.hint8_decode.gemvQ4G64TopK(prep.flat_x, qw.q, qw.s, prep.out_dt, vocab, top_k, suppress_mask, s);
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank (`M = 1..q2_max_m`, `top_k = 1..32`).
/// When `need_lse` is false, skips all Pass 1 & Pass 2 `exp()`/LSE computation and returns exact HINT8
/// reranked raw logits in `TopKResult.logprobs`.
pub fn topKQ2G64RerankHint8WithOpts(
    x: Array,
    q2w: *const tnx.hint8_decode.Q2G64Weight,
    lw: *const LinearWeight,
    vocab: c_int,
    top_k: c_int,
    need_lse: bool,
    suppress_mask: ?Array,
    s: Stream,
) !?tnx.hint8_decode.TopKResult {
    if (lw.* != .hint8) return null;
    if (top_k < 1 or top_k > 32 or top_k > vocab) return null;
    const hw = &lw.hint8;
    const qsh = mlx.getShape(q2w.q);
    if (qsh.len != 2 or qsh[0] < vocab or @as(c_int, @intCast(hw.rows)) != qsh[0]) return null;
    const k = qsh[1] * 4;
    if (@as(c_int, @intCast(hw.cols)) != k) return null;
    const prep = (try prepareFlatDraftInput(x, k, vocab, tnx.hint8_decode.q2MaxM(), suppress_mask, s)) orelse return null;
    defer prep.deinit();

    return try tnx.hint8_decode.gemvQ2G64Top32RerankHint8WithOpts(
        prep.flat_x,
        q2w.q,
        q2w.s,
        q2w.b,
        hw.q,
        hw.s,
        prep.out_dt,
        vocab,
        top_k,
        need_lse,
        suppress_mask,
        s,
    );
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank (`M = 1..q2_max_m`, `top_k = 1..32`, with LSE).
pub fn topKQ2G64RerankHint8(
    x: Array,
    q2w: *const tnx.hint8_decode.Q2G64Weight,
    lw: *const LinearWeight,
    vocab: c_int,
    top_k: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?tnx.hint8_decode.TopKResult {
    return topKQ2G64RerankHint8WithOpts(x, q2w, lw, vocab, top_k, true, suppress_mask, s);
}

/// Coarse-to-fine Q2-G64 top-32 scan + exact HINT8 32-row rerank without LSE (`M = 1..q2_max_m`, `top_k = 1..32`).
/// Skips all Pass 1 & Pass 2 `exp()`/LSE computation; returns exact HINT8 reranked raw logits in `TopKResult.logprobs`.
pub fn topKQ2G64RerankHint8NoLse(
    x: Array,
    q2w: *const tnx.hint8_decode.Q2G64Weight,
    lw: *const LinearWeight,
    vocab: c_int,
    top_k: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?tnx.hint8_decode.TopKResult {
    return topKQ2G64RerankHint8WithOpts(x, q2w, lw, vocab, top_k, false, suppress_mask, s);
}

/// Coarse-to-fine Q2-G64 top-32 + exact HINT8 32-row rerank greedy argmax (`M = 1..q2_max_m`, no LSE/reshape).
pub fn greedyArgmaxQ2G64RerankHint8(
    x: Array,
    q2w: *const tnx.hint8_decode.Q2G64Weight,
    lw: *const LinearWeight,
    vocab: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?Array {
    if (lw.* != .hint8) return null;
    if (vocab < 1) return null;
    const hw = &lw.hint8;
    const qsh = mlx.getShape(q2w.q);
    if (qsh.len != 2 or qsh[0] < vocab or @as(c_int, @intCast(hw.rows)) != qsh[0]) return null;
    const k = qsh[1] * 4;
    if (@as(c_int, @intCast(hw.cols)) != k) return null;
    const prep = (try prepareFlatDraftInput(x, k, vocab, tnx.hint8_decode.q2MaxM(), suppress_mask, s)) orelse return null;
    defer prep.deinit();

    return try tnx.hint8_decode.greedyArgmaxQ2G64RerankHint8(
        prep.flat_x,
        q2w.q,
        q2w.s,
        q2w.b,
        hw.q,
        hw.s,
        prep.out_dt,
        vocab,
        suppress_mask,
        s,
    );
}

/// Fast no-rerank Q2-G64 draft-only greedy argmax (`M = 1..q2_max_m`, 0 HINT8 reads).
pub fn greedyArgmaxQ2G64Fast(
    x: Array,
    q2w: *const tnx.hint8_decode.Q2G64Weight,
    vocab: c_int,
    suppress_mask: ?Array,
    s: Stream,
) !?Array {
    if (vocab < 1) return null;
    const qsh = mlx.getShape(q2w.q);
    if (qsh.len != 2 or qsh[0] < vocab) return null;
    const k = qsh[1] * 4;
    const prep = (try prepareFlatDraftInput(x, k, vocab, tnx.hint8_decode.q2MaxM(), suppress_mask, s)) orelse return null;
    defer prep.deinit();

    return try tnx.hint8_decode.greedyArgmaxQ2G64Fast(
        prep.flat_x,
        q2w.q,
        q2w.s,
        q2w.b,
        prep.out_dt,
        vocab,
        suppress_mask,
        s,
    );
}

test "qwen4_hint8: ActCache.seedQuantB256 ignores null or unaligned k safely" {
    var ac: ActCache = .{};
    defer ac.deinit();
    const null_arr = Array{ .ctx = null };
    try ac.seedQuantB256(null, 2048, null_arr, null_arr);
    try std.testing.expect(ac.qa_b256 == null);
    var dummy_q: u8 = 0;
    var dummy_s: u8 = 0;
    try ac.seedQuantB256(null, 128, .{ .ctx = @ptrCast(&dummy_q) }, .{ .ctx = @ptrCast(&dummy_s) });
    try std.testing.expect(ac.qa_b256 == null);
}

test "qwen4_hint8: preRotNaxMinM, smallMBlockTileMode, packedPrefillTileMode, and narrowReuseB256Enabled default to off" {
    if (std.c.getenv("MLX_SERVE_QWEN4_PREROT_NAX_MIN_M") == null) {
        try std.testing.expectEqual(@as(c_int, 0), preRotNaxMinM());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_SMALLM_BLK_TILE") == null) {
        try std.testing.expectEqual(@as(u8, 0), smallMBlockTileMode());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_PACKED_PREFILL_TILE_MODE") == null) {
        try std.testing.expectEqual(@as(u8, 0), packedPrefillTileMode());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_NARROW_REUSE_B256") == null) {
        try std.testing.expect(!narrowReuseB256Enabled());
    }
}
