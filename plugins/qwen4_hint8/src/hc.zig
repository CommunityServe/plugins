//! Hyper-connection residual stream read/write for Qwen4-35B-A3B.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const tnx = @import("turbonax");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const cfg_mod = @import("../config.zig");
const hc_prefill = kit.blocks.hc.hc_prefill;

var g_hc_fused_logged: std.atomic.Value(bool) = .init(false);
var g_hc_bf16_fused_logged: std.atomic.Value(bool) = .init(false);
var g_hc_prefill_fused_logged: std.atomic.Value(bool) = .init(false);
var g_hc_up_quant_logged: std.atomic.Value(bool) = .init(false);
var g_hc_up_quant_nomix_logged: std.atomic.Value(bool) = .init(false);
var g_hc_full_fuse_logged: std.atomic.Value(bool) = .init(false);
var g_hc_smallm_nax_logged: std.atomic.Value(bool) = .init(false);
var g_hc_w8a8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_2l_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_par_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_rot_out_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_rot_out_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_split_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=3-launch(split L1+fused L2,'1'), 2=disabled(2-launch fused,'0',default), 3=4-launch split('2')
var g_hc_l2_split_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=disabled(0,default), 2=m>=3('1'), 3=m>=9('2')
var g_hc_prefill_no_n4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled(default), 2=disabled('0')
var g_hc_down_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_mega_down_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled(default), 2=disabled('0')
var g_hc_up_quant_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_up_quant_nomix_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_full_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_moe_hc_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_moe_det5_hc_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_dec_max_m: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 8..64
var g_hc_mega_min_m: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 16..256
var g_hc_smallm_nax_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_smallm_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

pub fn hcSmallMNaxEnabled() bool {
    const cached = g_hc_smallm_nax_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_SMALLM_NAX")) |raw|
        std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1")
    else
        false;
    g_hc_smallm_nax_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in small-M NAX HC (`hcSmallMNax`) on non-group solo/packed prefill `M=17..256`
/// (`MLX_SERVE_QWEN4_HC_SMALLM_PREFILL=1`, default OFF; requires `MLX_SERVE_QWEN4_HC_SMALLM_NAX=1`).
pub fn hcSmallMPrefillEnabled() bool {
    const cached = g_hc_smallm_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_SMALLM_PREFILL")) |raw|
        std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1")
    else
        false;
    g_hc_smallm_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in max `M` for `hcSmallMNax` (`MLX_SERVE_QWEN4_HC_SMALLM_MAX_M`: default `128`, clamped `128..512`).
/// Delegates directly to `tnx.qwen4.hc.hcSmallMMaxM()` to avoid dual-cache drift.
pub fn hcSmallMMaxM() c_int {
    return tnx.qwen4.hc.hcSmallMMaxM();
}

/// Resets cached HC dispatch env flags so GPU tests calling `setenv` take effect immediately.
pub fn reloadHcEnvForTest() void {
    g_hc_smallm_nax_flag.store(0, .monotonic);
    g_hc_smallm_prefill_flag.store(0, .monotonic);
    tnx.qwen4.hc.reloadHcEnv();
    g_hc_dec_max_m.store(0, .monotonic);
    g_hc_mega_down_flag.store(0, .monotonic);
    g_hc_mega_min_m.store(0, .monotonic);
    g_hc_down_fused_flag.store(0, .monotonic);
    g_hc_prefill_no_n4_flag.store(0, .monotonic);
}

fn hcDecodeMaxM() c_int {
    const cached = g_hc_dec_max_m.load(.monotonic);
    if (cached > 0) return cached;
    const raw_v: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_HC_DEC_MAX_M")) |raw| blk_m: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, sp, 10) catch 32;
    } else 32;
    const val: c_int = @max(@as(c_int, 8), @min(@as(c_int, 128), raw_v));
    g_hc_dec_max_m.store(val, .monotonic);
    return val;
}

fn hcMegaMinM() c_int {
    const cached = g_hc_mega_min_m.load(.monotonic);
    if (cached > 0) return cached;
    const raw_v: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_HC_MEGA_MIN_M")) |raw| blk_m: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk_m std.fmt.parseInt(c_int, sp, 10) catch 64;
    } else 64;
    const val: c_int = @max(@as(c_int, 16), @min(@as(c_int, 256), raw_v));
    g_hc_mega_min_m.store(val, .monotonic);
    return val;
}

fn prefillPrewarmEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
}

fn zeroArr(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return out;
}

pub fn moeHcFuseEnabled() bool {
    const cached = g_moe_hc_fuse_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_HC_FUSE")) |raw|
        std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1")
    else
        false;
    g_moe_hc_fuse_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn moeDet5HcFuseEnabled() bool {
    const cached = g_moe_det5_hc_fuse_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DET5_HC_FUSE")) |raw|
        std.mem.eql(u8, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), "1")
    else
        false;
    g_moe_det5_hc_fuse_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Test-only override for `g_moe_det5_hc_fuse_flag` (`0`=unset, `1`=enabled, `2`=disabled); returns previous raw state.
pub fn setMoeDet5HcFuseOverrideForTest(val: u8) u8 {
    return g_moe_det5_hc_fuse_flag.swap(val, .monotonic);
}

pub fn canFuseDet5Prefill(c: *const cfg_mod.Config, next_w: *const HcWeights, seq_len: c_int) bool {
    return moeDet5HcFuseEnabled() and
        tnx.hint8_moe_fused.isDet5Active() and
        seq_len >= 64 and
        isMegaDownEligible(c, next_w) and
        next_w.up == .hint8 and
        next_w.up.hint8.cols == 256 and
        next_w.up.hint8.rows == c.hc_count * c.hidden_size and
        next_w.up.hint8.fmt.scale == .row and
        next_w.up.hint8.fmt.h == 256 and
        !hcFullFuseEnabled() and
        tnx.qwen4.hc.hcMegaFastEnabled() and
        tnx.qwen4.hc.hcMega1PassEnabled() and
        tnx.qwen4.hc.hcMegaSplitK(@intCast(c.hc_count), seq_len, true) > 1;
}

pub fn hcFullFuseEnabled() bool {
    const cached = g_hc_full_fuse_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = tnx.qwen4.hc.hcFullFuseEnabled();
    g_hc_full_fuse_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn hcUpQuantEnabled() bool {
    const cached = g_hc_up_quant_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_UP_QUANT")) |v| v[0] == '1' else false;
    g_hc_up_quant_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn hcUpQuantNomixEnabled() bool {
    const cached = g_hc_up_quant_nomix_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_UP_QUANT_NOMIX")) |v| v[0] == '1' else false;
    g_hc_up_quant_nomix_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn hcPrefillNoN4Enabled() bool {
    const cached = g_hc_prefill_no_n4_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_PREFILL_NO_N4")) |v| v[0] != '0' else true;
    g_hc_prefill_no_n4_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn hcDownFusedEnabled() bool {
    const cached = g_hc_down_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_DOWN_FUSED")) |v| v[0] != '0' else true;
    g_hc_down_fused_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn hcMegaDownEnabled() bool {
    const cached = g_hc_mega_down_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_MEGA_DOWN")) |v| v[0] == '1' else false;
    g_hc_mega_down_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn hcSplitMode() u8 {
    const cached = g_hc_split_flag.load(.monotonic);
    if (cached != 0) return cached;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_HC_SPLIT")) |v| blk: {
        if (v[0] == '1') break :blk 1;
        if (v[0] == '2') break :blk 3;
        break :blk 2;
    } else 2;
    g_hc_split_flag.store(mode, .monotonic);
    return mode;
}

pub fn hcL2SplitMode() u8 {
    const cached = g_hc_l2_split_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_HC_L2_SPLIT")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, sp, "1")) break :blk 1;
        if (std.mem.eql(u8, sp, "2")) break :blk 2;
        break :blk 0;
    } else 0;
    g_hc_l2_split_flag.store(mode + 1, .monotonic);
    return mode;
}

pub fn hcL2SplitEnabled() bool {
    return hcL2SplitMode() != 0;
}

pub fn hcRotOutEnabled() bool {
    const cached = g_hc_rot_out_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_ROT_OUT")) |v| v[0] == '1' else false;
    g_hc_rot_out_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn hcRotOutV2Enabled() bool {
    const cached = g_hc_rot_out_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_ROT_OUT_V2")) |v| v[0] == '1' else false;
    g_hc_rot_out_v2_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn hcParStreamEnabled() bool {
    const cached = g_hc_par_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_PAR")) |v| v[0] == '1' else false;
    g_hc_par_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn hcTwoLaunchEnabled() bool {
    const cached = g_hc_2l_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_2L")) |v| v[0] != '0' else true;
    g_hc_2l_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn hcW8a8Enabled() bool {
    const cached = g_hc_w8a8_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_HC_W8A8")) |v| v[0] == '1' else false;
    g_hc_w8a8_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const HcWeights = struct {
    norm_w: Array, // [hc, hidden] bf16
    down: LinearWeight, // [hc_lowrank, hc * hidden], already carries 1/hc fold
    up: LinearWeight, // [hc * hidden, hc_lowrank]
    up_jhs_q: Array = .{ .ctx = null }, // [hidden, hc, hc_lowrank] int8 reshaped [hc * hidden, hc_lowrank]
    up_jhs_s: Array = .{ .ctx = null }, // [hidden, hc] f32 reshaped [hc * hidden]
    inject: ?LinearWeight, // [hc, hc * hidden] BF16 (or null on final mixer), already carries 1/hc fold

    pub fn deinit(self: *HcWeights) void {
        cmm.freeArr(&self.norm_w);
        self.down.deinit();
        self.up.deinit();
        cmm.freeArr(&self.up_jhs_q);
        cmm.freeArr(&self.up_jhs_s);
        if (self.inject) |*inj| inj.deinit();
    }
};

/// Build coalesced `[hidden, 4, 256]` view of `up` for 4-stream decode GEMVs.
pub fn prepareUpJhs(w: *HcWeights, hc_count: usize, hidden: usize, s: Stream) !void {
    if (hc_count != 4 or w.up != .hint8) return;
    const uw = w.up.hint8;
    if (uw.cols != 256 or uw.rows != hc_count * hidden or uw.fmt.scale != .row) return;

    const q4_sh = [_]c_int{ @intCast(hc_count), @intCast(hidden), 256 };
    const flat_q_sh = [_]c_int{ @intCast(hc_count * hidden), 256 };
    var q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q3);
    try mlx.check(mlx.mlx_reshape(&q3, uw.q, &q4_sh, 3, s));
    var q_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_tr);
    try mlx.check(mlx.mlx_transpose_axes(&q_tr, q3, &[_]c_int{ 1, 0, 2 }, 3, s));
    var q_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_tr, true, s));
    var q_flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_flat);
    try mlx.check(mlx.mlx_reshape(&q_flat, q_c, &flat_q_sh, 2, s));

    const s2_sh = [_]c_int{ @intCast(hc_count), @intCast(hidden) };
    const flat_s_sh = [_]c_int{@intCast(hc_count * hidden)};
    var s2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s2);
    try mlx.check(mlx.mlx_reshape(&s2, uw.s, &s2_sh, 2, s));
    var s_tr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_tr);
    try mlx.check(mlx.mlx_transpose_axes(&s_tr, s2, &[_]c_int{ 1, 0 }, 2, s));
    var s_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_c);
    try mlx.check(mlx.mlx_contiguous(&s_c, s_tr, true, s));
    var s_flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(s_flat);
    try mlx.check(mlx.mlx_reshape(&s_flat, s_c, &flat_s_sh, 1, s));

    cmm.freeArr(&w.up_jhs_q);
    cmm.freeArr(&w.up_jhs_s);
    w.up_jhs_q = q_flat;
    w.up_jhs_s = s_flat;
}

pub const HcRead = struct {
    mixed: Array, // [B, S, hidden]
    inj: Array, // [B, S, hc, 1] or null-ctx on final mixer
    mixed_rot: Array = .{ .ctx = null }, // [M, hidden] pre-rotated mixed when MLX_SERVE_QWEN4_HC_ROT_OUT=1
    mixed_q: Array = .{ .ctx = null }, // [M, hidden] int8 pre-quantized mixed when MLX_SERVE_QWEN4_HC_UP_QUANT=1
    mixed_s: Array = .{ .ctx = null }, // [hidden / 256, M] f32 pre-quantized scales when MLX_SERVE_QWEN4_HC_UP_QUANT=1

    pub fn deinit(self: *HcRead) void {
        cmm.freeArr(&self.mixed);
        cmm.freeArr(&self.inj);
        cmm.freeArr(&self.mixed_rot);
        cmm.freeArr(&self.mixed_q);
        cmm.freeArr(&self.mixed_s);
    }
};

pub const HcPending = struct {
    out: Array,
    inj: Array,
    moe_shared: Array = .{ .ctx = null },
    moe_sg: Array = .{ .ctx = null },
    det5_yacc: Array = .{ .ctx = null },
    det5_htk: Array = .{ .ctx = null },
    det5_htv: Array = .{ .ctx = null },
    det5_bloom: Array = .{ .ctx = null },
    det5_stat: Array = .{ .ctx = null },

    pub fn hasDet5Pending(self: HcPending) bool {
        return self.det5_yacc.ctx != null;
    }

    pub fn hasDeferredMoe(self: HcPending) bool {
        return self.moe_shared.ctx != null or self.det5_yacc.ctx != null;
    }

    pub fn deinit(self: *HcPending) void {
        cmm.freeArr(&self.out);
        cmm.freeArr(&self.inj);
        cmm.freeArr(&self.moe_shared);
        cmm.freeArr(&self.moe_sg);
        cmm.freeArr(&self.det5_yacc);
        cmm.freeArr(&self.det5_htk);
        cmm.freeArr(&self.det5_htv);
        cmm.freeArr(&self.det5_bloom);
        cmm.freeArr(&self.det5_stat);
    }
};

fn materializeMoePending(pd: *HcPending, batch: c_int, seq_len: c_int, hidden: c_int, out_dt: mlx.mlx_dtype, s: Stream) !void {
    if (pd.det5_yacc.ctx != null) {
        const merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
            pd.det5_yacc,
            pd.det5_htk,
            pd.det5_htv,
            pd.det5_bloom,
            pd.det5_stat,
            pd.moe_shared,
            pd.moe_sg,
            batch * seq_len,
            hidden,
            out_dt,
            s,
        );
        defer _ = mlx.mlx_array_free(merged_2d);
        var merged_3d = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(merged_3d);
        try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
        cmm.freeArr(&pd.out);
        cmm.freeArr(&pd.det5_yacc);
        cmm.freeArr(&pd.det5_htk);
        cmm.freeArr(&pd.det5_htv);
        cmm.freeArr(&pd.det5_bloom);
        cmm.freeArr(&pd.det5_stat);
        cmm.freeArr(&pd.moe_shared);
        cmm.freeArr(&pd.moe_sg);
        pd.out = merged_3d;
        return;
    }
    if (pd.moe_shared.ctx == null) return;
    const merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(pd.out, pd.moe_shared, pd.moe_sg, batch * seq_len, hidden, out_dt, s);
    defer _ = mlx.mlx_array_free(merged_2d);
    var merged_3d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(merged_3d);
    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
    cmm.freeArr(&pd.out);
    cmm.freeArr(&pd.moe_shared);
    cmm.freeArr(&pd.moe_sg);
    pd.out = merged_3d;
}

fn isMegaDownEligible(c: *const cfg_mod.Config, w: *const HcWeights) bool {
    if (!hcMegaDownEnabled() or !hcPrefillNoN4Enabled()) return false;
    if (c.hc_count != 4 or c.hidden_size != 2048) return false;
    if (w.down != .hint8) return false;
    const dw = w.down.hint8;
    return dw.rows == 256 and dw.fmt.scale == .block and dw.fmt.h == 256 and dw.fmt.b == 256 and !dw.fmt.wrow;
}

pub fn hcFlush(
    c: *const cfg_mod.Config,
    h: *Array,
    batch: c_int,
    seq_len: c_int,
    pending: *?HcPending,
    s: Stream,
) !void {
    if (pending.*) |*pd| {
        var merged = Array{ .ctx = null };
        defer cmm.freeArr(&merged);
        const out_for_write = if (pd.hasDet5Pending()) blk_det5: {
            merged = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
                pd.det5_yacc,
                pd.det5_htk,
                pd.det5_htv,
                pd.det5_bloom,
                pd.det5_stat,
                pd.moe_shared,
                pd.moe_sg,
                batch * seq_len,
                @intCast(c.hidden_size),
                .bfloat16,
                s,
            );
            break :blk_det5 merged;
        } else if (pd.moe_shared.ctx != null) blk_m: {
            merged = try tnx.hint8_moe_fused.moeAddSharedGate(pd.out, pd.moe_shared, pd.moe_sg, batch * seq_len, @intCast(c.hidden_size), .bfloat16, s);
            break :blk_m merged;
        } else pd.out;
        const next_h = try hcWrite(c, h.*, out_for_write, pd.inj, batch, seq_len, s);
        cmm.freeArr(h);
        h.* = next_h;
        pd.deinit();
        pending.* = null;
    }
}

fn hint8HcSmallMNaxEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    if (!tnx.nax()) return false;
    const m = batch * seq_len;
    const solo_fuse = (m >= 1 and m <= 16 and tnx.qwen4.hc.hcSoloFuseEnabled());
    if (!solo_fuse) {
        const in_grp = cmm.inMultiStreamGroup();
        if (!hcSmallMNaxEnabled()) return false;
        if (!in_grp and !hcSmallMPrefillEnabled()) return false;
        const max_m: c_int = if (in_grp) hcSmallMMaxM() else @min(@as(c_int, 256), hcSmallMMaxM());
        if (m <= 16 or m > max_m) return false;
    }
    if (hcRotOutEnabled() or hcRotOutV2Enabled()) return false;
    if (c.hc_count != 4 or c.hidden_size < 256 or c.hidden_size > 4096 or @rem(c.hidden_size, 256) != 0) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (w.down != .hint8 or w.up != .hint8) return false;
    const dw = w.down.hint8;
    const uw = w.up.hint8;
    const k_w: usize = c.hc_count * c.hidden_size;
    if (dw.rows != 256 or dw.cols != k_w or dw.fmt.scale != .block or dw.fmt.h != 256 or dw.fmt.b != 256 or dw.fmt.wrow) return false;
    if (uw.cols != 256 or uw.rows != k_w or uw.fmt.scale != .row or uw.fmt.h != 256) return false;
    if (w.inject) |*inj| {
        if (inj.* != .bf16) return false;
    }
    return true;
}

fn hint8HcEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    const m = batch * seq_len;
    if (m < 1 or m > hcDecodeMaxM()) return false;
    if (c.hc_count == 0 or c.hc_count > 8 or c.hidden_size < 256 or @rem(c.hidden_size, 256) != 0) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (w.down != .hint8 or w.up != .hint8) return false;
    if (w.down.hint8.cols != c.hc_count * c.hidden_size or w.up.hint8.cols != 256) return false;
    if (w.up.hint8.fmt.scale != .row) return false;
    if (w.inject) |*inj| {
        if (inj.* != .bf16) return false;
    }
    if (m > 16) {
        if (!hcTwoLaunchEnabled() or hcSplitMode() != 2 or hcRotOutEnabled() or hcRotOutV2Enabled()) return false;
        if (c.hidden_size > 4096 or w.down.hint8.rows != 256) return false;
        if (w.down.hint8.fmt.scale != .block or w.down.hint8.fmt.h != 256 or w.down.hint8.fmt.b != 256) return false;
    }
    return true;
}

fn bf16HcEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    const m = batch * seq_len;
    const bf16_max_m: c_int = @min(@as(c_int, 32), hcDecodeMaxM());
    if (m < 1 or m > bf16_max_m) return false;
    if (c.hc_count == 0 or c.hc_count > 8 or c.hidden_size < 256 or c.hidden_size > 4096 or @rem(c.hidden_size, 256) != 0) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (w.down != .bf16 or w.up != .bf16) return false;
    const k_w: c_int = @intCast(c.hc_count * c.hidden_size);
    const dsh = mlx.getShape(w.down.bf16);
    const ush = mlx.getShape(w.up.bf16);
    if (dsh.len != 2 or dsh[0] != k_w or dsh[1] != 256) return false;
    if (ush.len != 2 or ush[0] != 256 or ush[1] != k_w) return false;
    if (w.inject) |*inj| {
        if (inj.* != .bf16) return false;
    }
    return true;
}

fn hint8HcPrefillEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    const m = batch * seq_len;
    const min_prefill_m = @min(tnx.hint8_gemv.max_m, hcDecodeMaxM());
    if (m <= min_prefill_m or hint8HcEligible(c, h, w, batch, seq_len)) return false;
    if (c.hc_count == 0 or c.hc_count > 16 or c.hidden_size < 256 or c.hidden_size > 16384 or @rem(c.hidden_size, 256) != 0) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (w.down != .hint8 or w.up != .hint8) return false;
    const dw = w.down.hint8;
    const uw = w.up.hint8;
    const k_w: usize = c.hc_count * c.hidden_size;
    if (dw.rows != 256 or dw.cols != k_w or uw.cols != 256 or uw.rows != k_w) return false;
    if (dw.fmt.scale != .block or dw.fmt.h != 256 or dw.fmt.b != 256) return false;
    if (uw.fmt.scale != .row or uw.fmt.h != 256) return false;
    if (tnx.blockConfigFor(dw.fmt, m, 256, @intCast(k_w)) == null) return false;
    if (w.inject) |*inj| {
        if (inj.* != .bf16) return false;
    }
    return true;
}

fn shapeMatches3(arr: Array, d0: c_int, d1: c_int, d2: c_int) bool {
    if (mlx.mlx_array_ndim(arr) != 3) return false;
    const sh = mlx.getShape(arr);
    return sh[0] == d0 and sh[1] == d1 and sh[2] == d2;
}

fn shapeMatches4(arr: Array, d0: c_int, d1: c_int, d2: c_int, d3: c_int) bool {
    if (mlx.mlx_array_ndim(arr) != 4) return false;
    const sh = mlx.getShape(arr);
    return sh[0] == d0 and sh[1] == d1 and sh[2] == d2 and sh[3] == d3;
}

fn moveOrReshape3(src: *Array, d0: c_int, d1: c_int, d2: c_int, s: Stream) !Array {
    if (shapeMatches3(src.*, d0, d1, d2)) {
        const out = src.*;
        src.* = .{ .ctx = null };
        return out;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, src.*, &[_]c_int{ d0, d1, d2 }, 3, s));
    return out;
}

fn moveOrReshape4(src: *Array, d0: c_int, d1: c_int, d2: c_int, d3: c_int, s: Stream) !Array {
    if (shapeMatches4(src.*, d0, d1, d2, d3)) {
        const out = src.*;
        src.* = .{ .ctx = null };
        return out;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, src.*, &[_]c_int{ d0, d1, d2, d3 }, 4, s));
    return out;
}

pub fn hcReadPending(
    c: *const cfg_mod.Config,
    h: *Array,
    w: *const HcWeights,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    pending: *?HcPending,
    s: Stream,
) !HcRead {
    return hcReadPendingWithOpts(c, h, w, ones_hidden, batch, seq_len, pending, false, s);
}

pub fn hcReadPendingWithOpts(
    c: *const cfg_mod.Config,
    h: *Array,
    w: *const HcWeights,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    pending: *?HcPending,
    want_quant: bool,
    s: Stream,
) !HcRead {
    return hcReadPendingWithQuantOpts(c, h, w, ones_hidden, batch, seq_len, pending, want_quant, false, s);
}

pub fn hcReadPendingWithQuantOpts(
    c: *const cfg_mod.Config,
    h: *Array,
    w: *const HcWeights,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    pending: *?HcPending,
    want_quant: bool,
    skip_mixed: bool,
    s: Stream,
) !HcRead {
    const hc: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const m = batch * seq_len;

    const has_deferred_moe_prefill = !cmm.inMultiStreamGroup() and (if (pending.*) |pd| pd.hasDeferredMoe() else false);
    if (mlx.streamIsGpu(s) and !has_deferred_moe_prefill and hint8HcSmallMNaxEligible(c, h.*, w, batch, seq_len)) {
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() or mlx.mlx_array_dtype(pd.out) != .bfloat16 or mlx.mlx_array_dtype(pd.inj) != .bfloat16) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj else null;
        const inj_w: ?Array = if (w.inject) |*iw| iw.bf16 else null;
        var sm = try tnx.qwen4.hc.hcSmallMNax(
            h.*,
            w.norm_w,
            w.down.hint8.q,
            w.down.hint8.s,
            w.up.hint8.q,
            w.up.hint8.s,
            inj_w,
            pout,
            pinj,
            hc,
            hidden,
            256,
            m,
            c.rms_norm_eps,
            s,
        );
        defer sm.deinit();
        if (sm.h_next.ctx != null) {
            const next_h = try moveOrReshape3(&sm.h_next, batch, seq_len, hc * hidden, s);
            cmm.freeArr(h);
            h.* = next_h;
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
        }
        if (!g_hc_smallm_nax_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX small-M NAX HC (M={d})\n", .{m});
        }
        var mixed = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed);
        var inj = Array{ .ctx = null };
        errdefer cmm.freeArr(&inj);
        mixed = try moveOrReshape3(&sm.mixed, batch, seq_len, hidden, s);
        if (sm.inj.ctx != null) {
            inj = try moveOrReshape4(&sm.inj, batch, seq_len, hc, 1, s);
        }
        return .{ .mixed = mixed, .inj = inj };
    }

    if (mlx.streamIsGpu(s) and hint8HcEligible(c, h.*, w, batch, seq_len)) {
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() or mlx.mlx_array_dtype(pd.out) != .bfloat16 or mlx.mlx_array_dtype(pd.inj) != .bfloat16) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj else null;
        const inj_w: ?Array = if (w.inject) |*iw| iw.bf16 else null;
        const xrot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
        const with_rot_out = hcRotOutEnabled();
        const use_jhs = w.up_jhs_q.ctx != null and w.up_jhs_s.ctx != null and hc == 4;
        const with_rot_out_v2 = hcRotOutV2Enabled() and use_jhs and @rem(hidden, 256) == 0;
        const uq = if (use_jhs) w.up_jhs_q else w.up.hint8.q;
        const us = if (use_jhs) w.up_jhs_s else w.up.hint8.s;
        const split_mode = hcSplitMode();
        if (!with_rot_out and !with_rot_out_v2 and split_mode != 2 and hidden <= 4096 and w.down.hint8.rows == 256 and w.down.hint8.fmt.scale == .block and w.down.hint8.fmt.h == 256 and w.down.hint8.fmt.b == 256) {
            var nrp = try tnx.qwen4.hc.hcNormRotPar(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, .bfloat16, s);
            defer nrp.deinit();
            if (nrp.h_next.ctx != null) {
                cmm.freeArr(h);
                if (batch == 1) {
                    h.* = nrp.h_next;
                    nrp.h_next = .{ .ctx = null };
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nrp.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = h_bsh;
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX split-L1 HC (M={d}, mode={d}, jhs={any})\n", .{ m, split_mode, use_jhs });
            }
            const dn_out = try tnx.qwen4.hc.hcDownGemv(nrp.n_rot, w.down.hint8.q, w.down.hint8.s, hc * hidden, 256, m, s);
            defer _ = mlx.mlx_array_free(dn_out);
            var mixed = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed);
            var inj = Array{ .ctx = null };
            errdefer cmm.freeArr(&inj);
            if (split_mode == 3) {
                const injp_opt: ?Array = if (inj_w != null) nrp.inj_part else null;
                var sr = try tnx.qwen4.hc.hcSiluRotOnly(dn_out, injp_opt, hc, m, false, s);
                defer sr.deinit();
                const mx = try tnx.qwen4.hc.hcUpMixJhsOnly(sr.act_rot, uq, us, nrp.n4, hc, hidden, m, use_jhs, s);
                if (batch == 1) {
                    mixed = mx;
                    if (sr.inj.ctx != null) {
                        inj = sr.inj;
                        sr.inj = .{ .ctx = null };
                    }
                } else {
                    defer _ = mlx.mlx_array_free(mx);
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    if (sr.inj.ctx != null) {
                        inj = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_reshape(&inj, sr.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                    }
                }
            } else if (inj_w != null) {
                var upm = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMixJhsWithInj(dn_out, uq, us, nrp.n4, nrp.inj_part, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn_out, uq, us, nrp.n4, nrp.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                if (batch == 1) {
                    mixed = upm.mixed;
                    upm.mixed = .{ .ctx = null };
                    inj = upm.inj;
                    upm.inj = .{ .ctx = null };
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                const mx = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMixJhs(dn_out, uq, us, nrp.n4, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix(dn_out, uq, us, nrp.n4, hc, hidden, m, s);
                if (batch == 1) {
                    mixed = mx;
                } else {
                    defer _ = mlx.mlx_array_free(mx);
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = mixed, .inj = inj };
        }
        if (hcTwoLaunchEnabled() and hidden <= 4096 and w.down.hint8.rows == 256 and w.down.hint8.fmt.scale == .block and w.down.hint8.fmt.h == 256 and w.down.hint8.fmt.b == 256) {
            var nrd = try tnx.qwen4.hc.hcNormRotDown(h.*, w.norm_w, w.down.hint8.q, w.down.hint8.s, inj_w, pout, pinj, hc, hidden, 256, m, c.rms_norm_eps, s);
            defer nrd.deinit();
            if (nrd.h_next.ctx != null) {
                cmm.freeArr(h);
                h.* = try moveOrReshape3(&nrd.h_next, batch, seq_len, hc * hidden, s);
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            const l2_sp = hcL2SplitMode();
            const use_l2_split = use_jhs and ((l2_sp == 1 and m >= 3 and m <= 64) or (l2_sp == 2 and m >= 9 and m <= 64));
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX 2-launch fused HC (M={d}, jhs={any}, l2_split={any})\n", .{ m, use_jhs, use_l2_split });
            }
            var mixed = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed);
            var inj = Array{ .ctx = null };
            errdefer cmm.freeArr(&inj);
            var mixed_rot = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed_rot);
            if (with_rot_out_v2 or with_rot_out) {
                var upm = if (with_rot_out_v2)
                    (if (inj_w != null)
                        try tnx.qwen4.hc.hcSiluRotUpMix2RotJhsWithInj(nrd.down_part, uq, us, nrd.n4, nrd.inj_part, hc, hidden, m, xrot_dt, s)
                    else
                        try tnx.qwen4.hc.hcSiluRotUpMix2RotJhs(nrd.down_part, uq, us, nrd.n4, hc, hidden, m, xrot_dt, s))
                else if (inj_w != null)
                    try tnx.qwen4.hc.hcSiluRotUpMix2RotWithInj(nrd.down_part, w.up.hint8.q, w.up.hint8.s, nrd.n4, nrd.inj_part, hc, hidden, m, xrot_dt, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix2Rot(nrd.down_part, w.up.hint8.q, w.up.hint8.s, nrd.n4, hc, hidden, m, xrot_dt, s);
                defer upm.deinit();
                mixed_rot = upm.mixed_rot;
                upm.mixed_rot = .{ .ctx = null };
                mixed = try moveOrReshape3(&upm.mixed, batch, seq_len, hidden, s);
                if (upm.inj.ctx != null) {
                    inj = try moveOrReshape4(&upm.inj, batch, seq_len, hc, 1, s);
                }
            } else if (use_l2_split) {
                const injp_opt: ?Array = if (inj_w != null) nrd.inj_part else null;
                var sr = try tnx.qwen4.hc.hcSiluRotOnly(nrd.down_part, injp_opt, hc, m, true, s);
                defer sr.deinit();
                var mx = try tnx.qwen4.hc.hcUpMixJhsOnly(sr.act_rot, uq, us, nrd.n4, hc, hidden, m, true, s);
                defer cmm.freeArr(&mx);
                mixed = try moveOrReshape3(&mx, batch, seq_len, hidden, s);
                if (sr.inj.ctx != null) {
                    inj = try moveOrReshape4(&sr.inj, batch, seq_len, hc, 1, s);
                }
            } else if (inj_w != null) {
                var upm = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd.down_part, uq, us, nrd.n4, nrd.inj_part, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd.down_part, uq, us, nrd.n4, nrd.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                mixed = try moveOrReshape3(&upm.mixed, batch, seq_len, hidden, s);
                inj = try moveOrReshape4(&upm.inj, batch, seq_len, hc, 1, s);
            } else {
                var mx = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMix2Jhs(nrd.down_part, uq, us, nrd.n4, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix2(nrd.down_part, uq, us, nrd.n4, hc, hidden, m, s);
                defer cmm.freeArr(&mx);
                mixed = try moveOrReshape3(&mx, batch, seq_len, hidden, s);
            }
            return .{ .mixed = mixed, .inj = inj, .mixed_rot = mixed_rot };
        }
        if (hcW8a8Enabled() and w.down.hint8.fmt.scale == .block and w.down.hint8.fmt.h == 256 and w.down.hint8.fmt.b == 256 and @rem(hc * hidden, 256) == 0) {
            var nqd = try tnx.qwen4.hc.hcNormQuantDecode(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            defer nqd.deinit();
            if (nqd.h_next.ctx != null) {
                cmm.freeArr(h);
                if (batch == 1) {
                    h.* = nqd.h_next;
                    nqd.h_next = .{ .ctx = null };
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nqd.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = h_bsh;
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX W8A8 parallel HC (M={d})\n", .{m});
            }
            const dn = try tnx.hint8_decode.gemvI8B256SmallM(nqd.xq, nqd.xs, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
            defer _ = mlx.mlx_array_free(dn);

            var mixed = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed);
            var inj = Array{ .ctx = null };
            errdefer cmm.freeArr(&inj);
            if (inj_w != null) {
                var upm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn, w.up.hint8.q, w.up.hint8.s, nqd.n4, nqd.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                if (batch == 1) {
                    mixed = upm.mixed;
                    upm.mixed = .{ .ctx = null };
                    inj = upm.inj;
                    upm.inj = .{ .ctx = null };
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                const mx = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nqd.n4, hc, hidden, m, s);
                if (batch == 1) {
                    mixed = mx;
                } else {
                    defer _ = mlx.mlx_array_free(mx);
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = mixed, .inj = inj };
        }
        if (hcParStreamEnabled()) {
            var nrp = try tnx.qwen4.hc.hcNormRotPar(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, xrot_dt, s);
            defer nrp.deinit();
            if (nrp.h_next.ctx != null) {
                cmm.freeArr(h);
                if (batch == 1) {
                    h.* = nrp.h_next;
                    nrp.h_next = .{ .ctx = null };
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nrp.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = h_bsh;
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX parallel multi-row HC (M={d})\n", .{m});
            }
            const dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
            defer _ = mlx.mlx_array_free(dn);

            var mixed = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed);
            var inj = Array{ .ctx = null };
            errdefer cmm.freeArr(&inj);
            var mixed_rot = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed_rot);
            if (with_rot_out) {
                var upm = if (inj_w != null)
                    try tnx.qwen4.hc.hcSiluRotUpMixRotWithInj(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, nrp.inj_part, hc, hidden, m, xrot_dt, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMixRot(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, hc, hidden, m, xrot_dt, s);
                defer upm.deinit();
                mixed_rot = upm.mixed_rot;
                upm.mixed_rot = .{ .ctx = null };
                if (batch == 1) {
                    mixed = upm.mixed;
                    upm.mixed = .{ .ctx = null };
                    if (upm.inj.ctx != null) {
                        inj = upm.inj;
                        upm.inj = .{ .ctx = null };
                    }
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    if (upm.inj.ctx != null) {
                        inj = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                    }
                }
            } else if (inj_w != null) {
                var upm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, nrp.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                if (batch == 1) {
                    mixed = upm.mixed;
                    upm.mixed = .{ .ctx = null };
                    inj = upm.inj;
                    upm.inj = .{ .ctx = null };
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                const mx = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, hc, hidden, m, s);
                if (batch == 1) {
                    mixed = mx;
                } else {
                    defer _ = mlx.mlx_array_free(mx);
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = mixed, .inj = inj, .mixed_rot = mixed_rot };
        }
        var nr = try tnx.qwen4.hc.hcNormRot(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, xrot_dt, s);
        defer nr.deinit();
        if (nr.h_next.ctx != null) {
            cmm.freeArr(h);
            if (batch == 1) {
                h.* = nr.h_next;
                nr.h_next = .{ .ctx = null };
            } else {
                var h_bsh = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, nr.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = h_bsh;
            }
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
        }
        if (!g_hc_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX fused HC (M={d})\n", .{m});
        }
        const dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr.n_rot, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
        defer _ = mlx.mlx_array_free(dn);
        var mixed = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed);
        var mixed_rot = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed_rot);
        if (with_rot_out) {
            var upm = try tnx.qwen4.hc.hcSiluRotUpMixRot(dn, w.up.hint8.q, w.up.hint8.s, nr.n4, hc, hidden, m, xrot_dt, s);
            defer upm.deinit();
            mixed = upm.mixed;
            upm.mixed = .{ .ctx = null };
            mixed_rot = upm.mixed_rot;
            upm.mixed_rot = .{ .ctx = null };
        } else {
            mixed = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nr.n4, hc, hidden, m, s);
        }
        if (batch != 1) {
            var m_bsh = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&m_bsh, mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            cmm.freeArr(&mixed);
            mixed = m_bsh;
        }
        var inj = Array{ .ctx = null };
        errdefer cmm.freeArr(&inj);
        if (nr.inj.ctx != null) {
            if (batch == 1) {
                inj = nr.inj;
                nr.inj = .{ .ctx = null };
            } else {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, nr.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = mixed, .inj = inj, .mixed_rot = mixed_rot };
    }

    if (mlx.streamIsGpu(s) and bf16HcEligible(c, h.*, w, batch, seq_len)) {
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() or mlx.mlx_array_dtype(pd.out) != .bfloat16 or mlx.mlx_array_dtype(pd.inj) != .bfloat16) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj else null;
        const inj_w: ?Array = if (w.inject) |*iw| iw.bf16 else null;
        var nd = try tnx.qwen4.hc.bf16HcNormDown(h.*, w.norm_w, w.down.bf16, inj_w, pout, pinj, hc, hidden, 256, m, c.rms_norm_eps, s);
        defer nd.deinit();
        if (nd.h_next.ctx != null) {
            cmm.freeArr(h);
            if (batch == 1) {
                h.* = nd.h_next;
                nd.h_next = .{ .ctx = null };
            } else {
                var h_bsh = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, nd.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = h_bsh;
            }
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
        }
        if (!g_hc_bf16_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX 2-launch fused BF16 HC (M={d})\n", .{m});
        }
        var upm = try tnx.qwen4.hc.bf16HcSiluUpMix(nd.down_part, w.up.bf16, nd.n4, if (inj_w != null) nd.inj_part else null, hc, hidden, 256, m, s);
        defer upm.deinit();
        var mixed = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed);
        var inj = Array{ .ctx = null };
        errdefer cmm.freeArr(&inj);
        if (batch == 1) {
            mixed = upm.mixed;
            upm.mixed = .{ .ctx = null };
            if (upm.inj.ctx != null) {
                inj = upm.inj;
                upm.inj = .{ .ctx = null };
            }
        } else {
            mixed = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            if (upm.inj.ctx != null) {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = mixed, .inj = inj };
    }

    if (mlx.streamIsGpu(s) and hint8HcPrefillEligible(c, h.*, w, batch, seq_len)) {
        const dw = w.down.hint8;
        const uw = w.up.hint8;
        const inj_w_opt: ?Array = if (w.inject) |*inj_w| inj_w.bf16 else null;
        const use_full_fuse = hcFullFuseEnabled() and seq_len >= 64 and m >= 64 and hc == 4 and hidden == 2048 and dw.rows == 256 and uw.cols == 256 and dw.fmt.scale == .block and dw.fmt.h == 256 and dw.fmt.b == 256 and !dw.fmt.wrow and uw.fmt.scale == .row and uw.fmt.h == 256 and inj_w_opt != null and w.norm_w.ctx != null;
        const use_no_n4 = hcPrefillNoN4Enabled() and (@rem(hidden, 128) == 0);
        const use_mega_down = isMegaDownEligible(c, w) and m >= hcMegaMinM();
        const can_fuse_moe_pending = !use_full_fuse and use_mega_down and batch == 1 and
            tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, m, true) > 1;
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() and !can_fuse_moe_pending) {
                try materializeMoePending(pd, batch, seq_len, hidden, .bfloat16, s);
            }
            if (!pd.hasDeferredMoe() and (mlx.mlx_array_dtype(pd.out) != .bfloat16 or mlx.mlx_array_dtype(pd.inj) != .bfloat16)) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj else null;
        if (use_full_fuse) {
            var ff = try tnx.qwen4.hc.hcFullSitePrefill(h.*, w.norm_w, dw.q, dw.s, uw.q, uw.s, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            defer ff.deinit();
            if (ff.h_next.ctx != null) {
                cmm.freeArr(h);
                if (batch == 1) {
                    h.* = ff.h_next;
                    ff.h_next = .{ .ctx = null };
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, ff.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = h_bsh;
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_full_fuse_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX 1-dispatch full-site HC prefill (M={d}, bm={d}, nsg={d})\n", .{ m, tnx.qwen4.hc.hcFullFuseBm(), tnx.qwen4.hc.hcFullFuseNsg() });
            }
            var mixed = Array{ .ctx = null };
            errdefer cmm.freeArr(&mixed);
            var inj = Array{ .ctx = null };
            errdefer cmm.freeArr(&inj);
            if (batch == 1) {
                mixed = ff.mixed;
                ff.mixed = .{ .ctx = null };
                if (ff.inj.ctx != null) {
                    inj = ff.inj;
                    ff.inj = .{ .ctx = null };
                }
            } else {
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, ff.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                if (ff.inj.ctx != null) {
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, ff.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            }
            return .{ .mixed = mixed, .inj = inj };
        }
        const use_down_fused = !use_mega_down and hcDownFusedEnabled() and m > hcDecodeMaxM() and dw.rows == 256 and @rem(dw.cols, 256) == 0 and dw.fmt.scale == .block and !dw.fmt.wrow;
        if (!g_hc_prefill_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX fused HC prefill (M={d}, no_n4={any}, mega_down={any}, down_fused={any})\n", .{ m, use_no_n4, use_mega_down, use_down_fused });
        }

        var n4_opt = Array{ .ctx = null };
        defer cmm.freeArr(&n4_opt);
        var inv_rms_opt = Array{ .ctx = null };
        defer cmm.freeArr(&inv_rms_opt);
        var h_next_arr = Array{ .ctx = null };
        defer cmm.freeArr(&h_next_arr);
        var xq_arr = Array{ .ctx = null };
        defer cmm.freeArr(&xq_arr);
        var xs_arr = Array{ .ctx = null };
        defer cmm.freeArr(&xs_arr);
        var inj_raw = Array{ .ctx = null };
        defer cmm.freeArr(&inj_raw);
        var sq: tnx.qwen4.hc.SiluQuantRfOut = .{ .act_q = .{ .ctx = null }, .act_s = .{ .ctx = null } };
        defer sq.deinit();

        if (use_mega_down) {
            const md = if (pending.*) |pd|
                (if (pd.hasDet5Pending())
                    try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pd.det5_yacc, pd.det5_htk, pd.det5_htv, pd.det5_bloom, pd.det5_stat, pd.moe_shared, pd.moe_sg, pd.inj, hc, hidden, m, c.rms_norm_eps, s)
                else if (pd.moe_shared.ctx != null)
                    try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pd.out, pd.moe_shared, pd.moe_sg, pd.inj, hc, hidden, m, c.rms_norm_eps, s)
                else
                    try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s))
            else
                try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            h_next_arr = md.h_next;
            inv_rms_opt = md.inv_rms;
            sq.act_q = md.act_q;
            sq.act_s = md.act_s;
            inj_raw = md.inj;
        } else if (use_no_n4) {
            const nq = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h.*, w.norm_w, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            h_next_arr = nq.h_next;
            inv_rms_opt = nq.inv_rms;
            xq_arr = nq.xq;
            xs_arr = nq.xs;
            inj_raw = nq.inj;
        } else {
            const nq = try tnx.qwen4.hc.hcNormQuantPrefill(h.*, w.norm_w, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            h_next_arr = nq.h_next;
            n4_opt = nq.n4;
            xq_arr = nq.xq;
            xs_arr = nq.xs;
            inj_raw = nq.inj;
        }

        if (h_next_arr.ctx != null) {
            cmm.freeArr(h);
            if (batch == 1) {
                h.* = h_next_arr;
                h_next_arr = .{ .ctx = null };
            } else {
                var h_bsh = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, h_next_arr, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = h_bsh;
            }
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
        }
        if (!use_mega_down) {
            sq = if (use_down_fused)
                try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(xq_arr, xs_arr, dw.q, dw.s, hc * hidden, m, s)
            else blk_down: {
                const blk_cfg = tnx.blockConfigFor(dw.fmt, m, 256, hc * hidden).?;
                const down = try tnx.gemmI8Block(xq_arr, dw.q, xs_arr, dw.s, blk_cfg, .bfloat16, s);
                defer _ = mlx.mlx_array_free(down);
                break :blk_down try tnx.qwen4.hc.hcSiluQuantRf(down, m, s);
            };
        }

        const use_up_quant_nomix = skip_mixed and want_quant and use_no_n4 and hcUpQuantNomixEnabled() and batch == 1 and m >= 256 and @rem(hidden, 256) == 0 and hc <= 10;
        const use_up_quant = !use_up_quant_nomix and want_quant and use_no_n4 and hcUpQuantEnabled() and m >= 256 and @rem(hidden, 256) == 0 and hc <= 10;

        var mixed = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed);
        var mixed_q = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed_q);
        var mixed_s = Array{ .ctx = null };
        errdefer cmm.freeArr(&mixed_s);

        if (use_up_quant_nomix) {
            if (!g_hc_up_quant_nomix_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HC prefill up-mix+quant-only (WRITE_MIXED=0) fusion (M={d}, H={d})\n", .{ m, hidden });
            }
            var upm_qo = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s);
            defer upm_qo.deinit();
            mixed_q = upm_qo.xq;
            upm_qo.xq = .{ .ctx = null };
            mixed_s = upm_qo.xs;
            upm_qo.xs = .{ .ctx = null };
        } else if (use_up_quant) {
            if (!g_hc_up_quant_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HC prefill up-mix+quant fusion (M={d}, H={d})\n", .{ m, hidden });
            }
            var upm_q = try tnx.qwen4.hc.hcUpMixQuantPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s);
            defer upm_q.deinit();
            if (batch == 1) {
                mixed = upm_q.mixed;
                upm_q.mixed = .{ .ctx = null };
            } else {
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, upm_q.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            }
            mixed_q = upm_q.xq;
            upm_q.xq = .{ .ctx = null };
            mixed_s = upm_q.xs;
            upm_q.xs = .{ .ctx = null };
        } else if (use_no_n4 or @rem(hidden, 128) == 0) {
            const mx = if (use_no_n4)
                try tnx.qwen4.hc.hcUpMixPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s)
            else
                try tnx.qwen4.hc.hcUpMixPrefill(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, n4_opt, hc, hidden, m, s);
            if (batch == 1) {
                mixed = mx;
            } else {
                defer _ = mlx.mlx_array_free(mx);
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            }
        } else {
            const up = try tnx.gemmI8(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, .bfloat16, s);
            defer _ = mlx.mlx_array_free(up);
            var up4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(up4);
            try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

            var n4_bsh = mlx.mlx_array_new();
            defer cmm.freeArr(&n4_bsh);
            if (batch == 1) {
                n4_bsh = try cmm.cloneArr(n4_opt);
            } else {
                try mlx.check(mlx.mlx_reshape(&n4_bsh, n4_opt, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));
            }

            if (!kit.quicksilver_bridge.inSession()) {
                if (try hc_prefill.mix(s, up4, n4_bsh, batch, seq_len)) |mx| {
                    mixed = mx;
                }
            }
            if (mixed.ctx == null) {
                mixed = mlx.mlx_array_new();
                var mix = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mix);
                try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
                var prod = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(prod);
                try mlx.check(mlx.mlx_multiply(&prod, mix, n4_bsh, s));
                try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));
            }
        }

        var inj = Array{ .ctx = null };
        errdefer cmm.freeArr(&inj);
        if (inj_raw.ctx != null) {
            if (batch == 1) {
                inj = inj_raw;
                inj_raw = .{ .ctx = null };
            } else {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, inj_raw, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = mixed, .inj = inj, .mixed_q = mixed_q, .mixed_s = mixed_s };
    }

    if (w.inject) |*inj_w| {
        if (!kit.quicksilver_bridge.inSession() and inj_w.* == .bf16 and hc_prefill.eligible(batch, seq_len, c.hc_count, c.hidden_size, inj_w.bf16, mlx.mlx_array_dtype(h.*))) {
            if (pending.*) |*pd| {
                if (pd.hasDeferredMoe()) {
                    try materializeMoePending(pd, batch, seq_len, hidden, .bfloat16, s);
                }
            }
            const pend_opt: ?hc_prefill.Pending = if (pending.*) |pd| .{ .out = pd.out, .inj = pd.inj } else null;
            const eps_arr = mlx.mlx_array_new_float(c.rms_norm_eps);
            defer _ = mlx.mlx_array_free(eps_arr);
            if (try hc_prefill.norm(s, h.*, w.norm_w, inj_w.bf16, eps_arr, batch, seq_len, pend_opt)) |n| {
                defer n.deinit();
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
                cmm.freeArr(h);
                h.* = try cmm.cloneArr(n.stream);

                var n_flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(n_flat);
                try mlx.check(mlx.mlx_reshape(&n_flat, n.normalized, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                const down = try h8l.matmul(n_flat, &w.down, null, s);
                defer _ = mlx.mlx_array_free(down);
                const act = try cmm.silu(down, s);
                defer _ = mlx.mlx_array_free(act);
                const up = try h8l.matmul(act, &w.up, null, s);
                defer _ = mlx.mlx_array_free(up);
                var up4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(up4);
                try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

                var mixed: Array = .{ .ctx = null };
                errdefer cmm.freeArr(&mixed);
                if (try hc_prefill.mix(s, up4, n.normalized, batch, seq_len)) |mx| {
                    mixed = mx;
                } else {
                    mixed = mlx.mlx_array_new();
                    var mix = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(mix);
                    try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
                    var prod = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(prod);
                    try mlx.check(mlx.mlx_multiply(&prod, mix, n.normalized, s));
                    try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));
                }

                var sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sig);
                try mlx.check(mlx.mlx_sigmoid(&sig, n.raw_inject, s));
                const two = try cmm.scalarOf(2.0, mlx.mlx_array_dtype(sig), s);
                defer _ = mlx.mlx_array_free(two);
                var scaled = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(scaled);
                try mlx.check(mlx.mlx_multiply(&scaled, sig, two, s));
                var inj = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(inj);
                try mlx.check(mlx.mlx_reshape(&inj, scaled, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                return .{ .mixed = mixed, .inj = inj };
            }
        }
    }

    try hcFlush(c, h, batch, seq_len, pending, s);
    return hcRead(c, w, h.*, ones_hidden, batch, seq_len, s);
}

fn canDeferWrite(
    c: *const cfg_mod.Config,
    h: Array,
    out_block: Array,
    inj: Array,
    batch: c_int,
    seq_len: c_int,
    w_next: *const HcWeights,
    s: Stream,
) bool {
    const can_defer_prefill = if (w_next.inject) |*inj_w|
        inj_w.* == .bf16 and
            hc_prefill.eligible(batch, seq_len, c.hc_count, c.hidden_size, inj_w.bf16, mlx.mlx_array_dtype(h)) and
            mlx.mlx_array_dtype(inj) == .bfloat16 and
            mlx.mlx_array_dtype(h) == mlx.mlx_array_dtype(out_block)
    else
        false;
    const can_defer_hint8 = mlx.streamIsGpu(s) and
        (hint8HcSmallMNaxEligible(c, h, w_next, batch, seq_len) or
            hint8HcEligible(c, h, w_next, batch, seq_len) or
            bf16HcEligible(c, h, w_next, batch, seq_len) or
            hint8HcPrefillEligible(c, h, w_next, batch, seq_len)) and
        mlx.mlx_array_dtype(inj) == .bfloat16 and
        mlx.mlx_array_dtype(h) == mlx.mlx_array_dtype(out_block);
    return can_defer_prefill or can_defer_hint8;
}

pub fn hcWriteOrDefer(
    c: *const cfg_mod.Config,
    h: *Array,
    out_block: Array,
    inj: Array,
    batch: c_int,
    seq_len: c_int,
    w_next: *const HcWeights,
    pending: *?HcPending,
    s: Stream,
) !void {
    std.debug.assert(pending.* == null);
    const can_defer_prefill = if (w_next.inject) |*inj_w|
        inj_w.* == .bf16 and
            hc_prefill.eligible(batch, seq_len, c.hc_count, c.hidden_size, inj_w.bf16, mlx.mlx_array_dtype(h.*)) and
            mlx.mlx_array_dtype(inj) == .bfloat16 and
            mlx.mlx_array_dtype(h.*) == mlx.mlx_array_dtype(out_block)
    else
        false;
    const can_defer_hint8 = mlx.streamIsGpu(s) and
        (hint8HcSmallMNaxEligible(c, h.*, w_next, batch, seq_len) or
            hint8HcEligible(c, h.*, w_next, batch, seq_len) or
            bf16HcEligible(c, h.*, w_next, batch, seq_len) or
            hint8HcPrefillEligible(c, h.*, w_next, batch, seq_len)) and
        mlx.mlx_array_dtype(inj) == .bfloat16 and
        mlx.mlx_array_dtype(h.*) == mlx.mlx_array_dtype(out_block);
    if (can_defer_prefill or can_defer_hint8) {
        pending.* = .{
            .out = try cmm.cloneArr(out_block),
            .inj = try cmm.cloneArr(inj),
        };
        return;
    }
    const next_h = try hcWrite(c, h.*, out_block, inj, batch, seq_len, s);
    cmm.freeArr(h);
    h.* = next_h;
}

/// Defers MoE Stage-2 residual add + shared gate + HC write when the next HC site can fuse it
/// directly into `HC_MODE == 15` (`HC_WITH_WRITE == 2`); otherwise materializes `moeAddSharedGate`
/// and delegates to `hcWriteOrDefer`.
pub fn hcWriteOrDeferMoe(
    c: *const cfg_mod.Config,
    h: *Array,
    routed_f32: Array,
    s_down: Array,
    sg_logit: Array,
    inj: Array,
    batch: c_int,
    seq_len: c_int,
    next_w: *const HcWeights,
    pending: *?HcPending,
    s: Stream,
) !void {
    const can_defer_moe = moeHcFuseEnabled() and
        mlx.streamIsGpu(s) and
        batch == 1 and
        seq_len >= 64 and
        pending.* == null and
        isMegaDownEligible(c, next_w) and
        next_w.up == .hint8 and
        next_w.up.hint8.cols == 256 and
        next_w.up.hint8.rows == c.hc_count * c.hidden_size and
        next_w.up.hint8.fmt.scale == .row and
        next_w.up.hint8.fmt.h == 256 and
        !hcFullFuseEnabled() and
        tnx.qwen4.hc.hcMegaFastEnabled() and
        tnx.qwen4.hc.hcMega1PassEnabled() and
        tnx.qwen4.hc.hcMegaSplitK(@intCast(c.hc_count), seq_len, true) > 1 and
        mlx.mlx_array_dtype(h.*) == .bfloat16 and
        mlx.mlx_array_dtype(routed_f32) == .float32 and
        mlx.mlx_array_dtype(s_down) == .bfloat16 and
        mlx.mlx_array_dtype(inj) == .bfloat16;
    if (can_defer_moe) {
        var r_cl = try cmm.cloneArr(routed_f32);
        errdefer cmm.freeArr(&r_cl);
        var s_cl = try cmm.cloneArr(s_down);
        errdefer cmm.freeArr(&s_cl);
        var g_cl = try cmm.cloneArr(sg_logit);
        errdefer cmm.freeArr(&g_cl);
        const i_cl = try cmm.cloneArr(inj);
        pending.* = .{
            .out = r_cl,
            .inj = i_cl,
            .moe_shared = s_cl,
            .moe_sg = g_cl,
        };
        return;
    }
    const m = batch * seq_len;
    const hidden: c_int = @intCast(c.hidden_size);
    const out_dt: mlx.mlx_dtype = if (mlx.mlx_array_dtype(h.*) == .float16) .float16 else .bfloat16;
    const merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(routed_f32, s_down, sg_logit, m, hidden, out_dt, s);
    defer _ = mlx.mlx_array_free(merged_2d);
    var merged_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(merged_3d);
    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
    try hcWriteOrDefer(c, h, merged_3d, inj, batch, seq_len, next_w, pending, s);
}

/// Defers `DET_I32=5` finalization + shared gate + HC write when the next HC site can fuse it
/// directly into `HC_MODE == 15` (`HC_WITH_WRITE == 3`); otherwise materializes `finalizeDetI32Det5Prepared`
/// and delegates to `hcWriteOrDefer`.
pub fn hcWriteOrDeferDet5(
    c: *const cfg_mod.Config,
    h: *Array,
    det5: tnx.hint8_moe_fused.Det5Deferred,
    s_down: Array,
    sg_logit: Array,
    inj: Array,
    batch: c_int,
    seq_len: c_int,
    next_w: *const HcWeights,
    pending: *?HcPending,
    s: Stream,
) !void {
    const can_defer_det5 = batch == 1 and
        pending.* == null and
        canFuseDet5Prefill(c, next_w, seq_len) and
        mlx.mlx_array_dtype(h.*) == .bfloat16 and
        mlx.mlx_array_dtype(s_down) == .bfloat16 and
        mlx.mlx_array_dtype(inj) == .bfloat16;
    if (can_defer_det5) {
        var ya_cl = try cmm.cloneArr(det5.y_acc);
        errdefer cmm.freeArr(&ya_cl);
        var hk_cl = try cmm.cloneArr(det5.ht_key);
        errdefer cmm.freeArr(&hk_cl);
        var hv_cl = try cmm.cloneArr(det5.ht_val);
        errdefer cmm.freeArr(&hv_cl);
        var bl_cl = try cmm.cloneArr(det5.ovf_bloom);
        errdefer cmm.freeArr(&bl_cl);
        var st_cl = try cmm.cloneArr(det5.ht_stat);
        errdefer cmm.freeArr(&st_cl);
        var s_cl = try cmm.cloneArr(s_down);
        errdefer cmm.freeArr(&s_cl);
        var g_cl = try cmm.cloneArr(sg_logit);
        errdefer cmm.freeArr(&g_cl);
        const i_cl = try cmm.cloneArr(inj);
        pending.* = .{
            .out = .{ .ctx = null },
            .inj = i_cl,
            .moe_shared = s_cl,
            .moe_sg = g_cl,
            .det5_yacc = ya_cl,
            .det5_htk = hk_cl,
            .det5_htv = hv_cl,
            .det5_bloom = bl_cl,
            .det5_stat = st_cl,
        };
        return;
    }
    const m = batch * seq_len;
    const hidden: c_int = @intCast(c.hidden_size);
    const out_dt: mlx.mlx_dtype = if (mlx.mlx_array_dtype(h.*) == .float16) .float16 else .bfloat16;
    const merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
        det5.y_acc,
        det5.ht_key,
        det5.ht_val,
        det5.ovf_bloom,
        det5.ht_stat,
        s_down,
        sg_logit,
        m,
        hidden,
        out_dt,
        s,
    );
    defer _ = mlx.mlx_array_free(merged_2d);
    var merged_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(merged_3d);
    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
    try hcWriteOrDefer(c, h, merged_3d, inj, batch, seq_len, next_w, pending, s);
}

pub fn hcRead(
    c: *const cfg_mod.Config,
    w: *const HcWeights,
    stream: Array,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !HcRead {
    const hc: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);

    const n4 = try cmm.hcGroupNorm(stream, w.norm_w, ones_hidden, hc, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(n4);

    var n_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n_flat);
    try mlx.check(mlx.mlx_reshape(&n_flat, n4, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));

    var n_cache: h8l.ActCache = .{};
    defer n_cache.deinit();

    const down = try h8l.matmul(n_flat, &w.down, &n_cache, s);
    defer _ = mlx.mlx_array_free(down);
    const act = try cmm.silu(down, s);
    defer _ = mlx.mlx_array_free(act);
    const up = try h8l.matmul(act, &w.up, null, s);
    defer _ = mlx.mlx_array_free(up);

    var up4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up4);
    try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

    var mix = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mix);
    try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, mix, n4, s));
    var mixed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mixed);
    try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));

    var inj = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(inj);
    if (w.inject) |*inj_w| {
        const raw = try h8l.matmul(n_flat, inj_w, &n_cache, s);
        defer _ = mlx.mlx_array_free(raw);
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, raw, s));
        const two = try cmm.scalarOf(2.0, mlx.mlx_array_dtype(sig), s);
        defer _ = mlx.mlx_array_free(two);
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, sig, two, s));
        try mlx.check(mlx.mlx_reshape(&inj, scaled, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
    }

    return .{ .mixed = mixed, .inj = inj };
}

/// Returns `stream + flatten(out[..., None, :] * inj)`. Caller owns returned array and frees old `stream` separately.
pub fn hcWrite(
    c: *const cfg_mod.Config,
    stream: Array,
    out_block: Array,
    inj: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const hc: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);

    var out4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out4);
    try mlx.check(mlx.mlx_reshape(&out4, out_block, &[_]c_int{ batch, seq_len, 1, hidden }, 4, s));

    var stream4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream4);
    try mlx.check(mlx.mlx_reshape(&stream4, stream, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

    var add4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(add4);
    try mlx.check(mlx.mlx_multiply(&add4, out4, inj, s));

    var next4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(next4);
    try mlx.check(mlx.mlx_add(&next4, stream4, add4, s));

    var next = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(next);
    try mlx.check(mlx.mlx_reshape(&next, next4, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
    return next;
}

fn prewarmHcPrefill(s: Stream) !void {
    const seq_len: c_int = 64;
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc * hidden; // 8192
    const eps: f32 = 1e-6;

    const h = try zeroArr(&[_]c_int{ 1, seq_len, k_w }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(h);
    const norm_w = try zeroArr(&[_]c_int{ hc, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const down_q = try zeroArr(&[_]c_int{ 256, k_w }, .int8, s);
    defer _ = mlx.mlx_array_free(down_q);
    const down_s = try zeroArr(&[_]c_int{ @divExact(k_w, 256), 256 }, .float32, s);
    defer _ = mlx.mlx_array_free(down_s);
    const up_q = try zeroArr(&[_]c_int{ k_w, 256 }, .int8, s);
    defer _ = mlx.mlx_array_free(up_q);
    const up_s = try zeroArr(&[_]c_int{k_w}, .float32, s);
    defer _ = mlx.mlx_array_free(up_s);
    const inj_w = try zeroArr(&[_]c_int{ hc, k_w }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(inj_w);
    const prev_out = try zeroArr(&[_]c_int{ 1, seq_len, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(prev_out);
    const prev_inj = try zeroArr(&[_]c_int{ 1, seq_len, hc, 1 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(prev_inj);

    var ev_buf: [16]Array = @splat(.{ .ctx = null });
    defer for (&ev_buf) |*a| cmm.freeArr(a);
    var ev_n: usize = 0;

    const use_no_n4 = hcPrefillNoN4Enabled();
    const use_mega_down = hcMegaDownEnabled() and use_no_n4;
    if (hcFullFuseEnabled()) {
        var ff0 = try tnx.qwen4.hc.hcFullSitePrefill(h, norm_w, down_q, down_s, up_q, up_s, inj_w, null, null, hc, hidden, seq_len, eps, s);
        ev_buf[ev_n] = ff0.mixed;
        ev_n += 1;
        ff0.mixed = .{ .ctx = null };
        if (ff0.inj.ctx != null) {
            ev_buf[ev_n] = ff0.inj;
            ev_n += 1;
            ff0.inj = .{ .ctx = null };
        }
        ff0.deinit();

        var ff1 = try tnx.qwen4.hc.hcFullSitePrefill(h, norm_w, down_q, down_s, up_q, up_s, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        if (ff1.h_next.ctx != null) {
            ev_buf[ev_n] = ff1.h_next;
            ev_n += 1;
            ff1.h_next = .{ .ctx = null };
        }
        ev_buf[ev_n] = ff1.mixed;
        ev_n += 1;
        ff1.mixed = .{ .ctx = null };
        ff1.deinit();
    } else if (use_mega_down) {
        // Layer 0 (with_write=false, with_inj=true) -> HC_MODE=15 + HC_MODE=5 + HC_MODE=6 (FROM_H=1)
        var md0 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h, norm_w, down_q, down_s, inj_w, null, null, hc, hidden, seq_len, eps, s);
        defer md0.deinit();
        const mix0 = try tnx.qwen4.hc.hcUpMixPrefillFromH(md0.act_q, md0.act_s, up_q, up_s, h, norm_w, md0.inv_rms, hc, hidden, seq_len, s);
        ev_buf[ev_n] = mix0;
        ev_n += 1;
        if (md0.inj.ctx != null) {
            ev_buf[ev_n] = md0.inj;
            ev_n += 1;
            md0.inj = .{ .ctx = null };
        }

        // Subsequent sites (with_write=true, with_inj=true) -> HC_MODE=15 (HC_WITH_WRITE=1) + HC_MODE=5
        var md1 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        defer md1.deinit();
        if (md1.h_next.ctx != null) {
            ev_buf[ev_n] = md1.h_next;
            ev_n += 1;
            md1.h_next = .{ .ctx = null };
        }
        ev_buf[ev_n] = md1.act_q;
        ev_n += 1;
        md1.act_q = .{ .ctx = null };

        if (moeHcFuseEnabled() and tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, seq_len, true) > 1)
        {
            const prev_r = try zeroArr(&[_]c_int{ seq_len, hidden }, .float32, s);
            defer _ = mlx.mlx_array_free(prev_r);
            const prev_s = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(prev_s);
            const prev_g = try zeroArr(&[_]c_int{seq_len}, .float32, s);
            defer _ = mlx.mlx_array_free(prev_g);
            var md_moe = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h, norm_w, down_q, down_s, inj_w, prev_r, prev_s, prev_g, prev_inj, hc, hidden, seq_len, eps, s);
            defer md_moe.deinit();
            if (md_moe.h_next.ctx != null) {
                ev_buf[ev_n] = md_moe.h_next;
                ev_n += 1;
                md_moe.h_next = .{ .ctx = null };
            }
            ev_buf[ev_n] = md_moe.act_q;
            ev_n += 1;
            md_moe.act_q = .{ .ctx = null };
        }

        if (moeDet5HcFuseEnabled() and tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, seq_len, true) > 1)
        {
            const d5_ya = try zeroArr(&[_]c_int{ seq_len, hidden }, .int32, s);
            defer _ = mlx.mlx_array_free(d5_ya);
            const d5_hk = try zeroArr(&[_]c_int{131072}, .uint32, s);
            defer _ = mlx.mlx_array_free(d5_hk);
            const d5_hv = try zeroArr(&[_]c_int{131072}, .int32, s);
            defer _ = mlx.mlx_array_free(d5_hv);
            const d5_bl = try zeroArr(&[_]c_int{4096}, .uint32, s);
            defer _ = mlx.mlx_array_free(d5_bl);
            const d5_st = try zeroArr(&[_]c_int{1}, .uint32, s);
            defer _ = mlx.mlx_array_free(d5_st);
            const prev_s = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(prev_s);
            const prev_g = try zeroArr(&[_]c_int{seq_len}, .float32, s);
            defer _ = mlx.mlx_array_free(prev_g);
            var md_d5 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h, norm_w, down_q, down_s, inj_w, d5_ya, d5_hk, d5_hv, d5_bl, d5_st, prev_s, prev_g, prev_inj, hc, hidden, seq_len, eps, s);
            defer md_d5.deinit();
            if (md_d5.h_next.ctx != null) {
                ev_buf[ev_n] = md_d5.h_next;
                ev_n += 1;
                md_d5.h_next = .{ .ctx = null };
            }
            ev_buf[ev_n] = md_d5.act_q;
            ev_n += 1;
            md_d5.act_q = .{ .ctx = null };
        }

        if (hcUpQuantEnabled()) {
            const upq_m: c_int = 1024;
            const h_uq = try zeroArr(&[_]c_int{ 1, upq_m, k_w }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(h_uq);
            const aq_uq = try zeroArr(&[_]c_int{ upq_m, 256 }, .int8, s);
            defer _ = mlx.mlx_array_free(aq_uq);
            const as_uq = try zeroArr(&[_]c_int{upq_m}, .float32, s);
            defer _ = mlx.mlx_array_free(as_uq);
            const ir_uq = try zeroArr(&[_]c_int{ upq_m, hc }, .float32, s);
            defer _ = mlx.mlx_array_free(ir_uq);
            var uq = try tnx.qwen4.hc.hcUpMixQuantPrefillFromH(aq_uq, as_uq, up_q, up_s, h_uq, norm_w, ir_uq, hc, hidden, upq_m, s);
            defer uq.deinit();
            ev_buf[ev_n] = uq.mixed;
            ev_n += 1;
            uq.mixed = .{ .ctx = null };
            ev_buf[ev_n] = uq.xq;
            ev_n += 1;
            uq.xq = .{ .ctx = null };
        }
        if (hcUpQuantNomixEnabled()) {
            const upq_m: c_int = 1024;
            const h_uq = try zeroArr(&[_]c_int{ 1, upq_m, k_w }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(h_uq);
            const aq_uq = try zeroArr(&[_]c_int{ upq_m, 256 }, .int8, s);
            defer _ = mlx.mlx_array_free(aq_uq);
            const as_uq = try zeroArr(&[_]c_int{upq_m}, .float32, s);
            defer _ = mlx.mlx_array_free(as_uq);
            const ir_uq = try zeroArr(&[_]c_int{ upq_m, hc }, .float32, s);
            defer _ = mlx.mlx_array_free(ir_uq);
            var uq = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(aq_uq, as_uq, up_q, up_s, h_uq, norm_w, ir_uq, hc, hidden, upq_m, s);
            defer uq.deinit();
            ev_buf[ev_n] = uq.xq;
            ev_n += 1;
            uq.xq = .{ .ctx = null };
            ev_buf[ev_n] = uq.xs;
            ev_n += 1;
            uq.xs = .{ .ctx = null };
        }
    } else if (use_no_n4) {
        var nq0 = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h, norm_w, inj_w, null, null, hc, hidden, seq_len, eps, s);
        defer nq0.deinit();
        var nq1 = try tnx.qwen4.hc.hcNormQuantPrefillNoN4(h, norm_w, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        defer nq1.deinit();
        if (hcDownFusedEnabled()) {
            var sq0 = try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(nq0.xq, nq0.xs, down_q, down_s, k_w, seq_len, s);
            defer sq0.deinit();
            const mix0 = try tnx.qwen4.hc.hcUpMixPrefillFromH(sq0.act_q, sq0.act_s, up_q, up_s, h, norm_w, nq0.inv_rms, hc, hidden, seq_len, s);
            ev_buf[ev_n] = mix0;
            ev_n += 1;
        }
        if (nq1.h_next.ctx != null) {
            ev_buf[ev_n] = nq1.h_next;
            ev_n += 1;
            nq1.h_next = .{ .ctx = null };
        }
    } else {
        var nq0 = try tnx.qwen4.hc.hcNormQuantPrefill(h, norm_w, inj_w, null, null, hc, hidden, seq_len, eps, s);
        defer nq0.deinit();
        var nq1 = try tnx.qwen4.hc.hcNormQuantPrefill(h, norm_w, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        defer nq1.deinit();
        if (hcDownFusedEnabled()) {
            var sq0 = try tnx.qwen4.hc.hcDownSiluQuantRfPrefill(nq0.xq, nq0.xs, down_q, down_s, k_w, seq_len, s);
            defer sq0.deinit();
            const mix0 = try tnx.qwen4.hc.hcUpMixPrefill(sq0.act_q, sq0.act_s, up_q, up_s, nq0.n4, hc, hidden, seq_len, s);
            ev_buf[ev_n] = mix0;
            ev_n += 1;
        }
        if (nq1.h_next.ctx != null) {
            ev_buf[ev_n] = nq1.h_next;
            ev_n += 1;
            nq1.h_next = .{ .ctx = null };
        }
    }

    if (ev_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
}

/// Prewarm HC prefill Metal PSOs (`HC_MODE=15`, `HC_MODE=5`, `HC_MODE=6`) during model load
/// when `MLX_SERVE_QWEN4_PREWARM_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !tnx.nax()) return;
    if (g_hc_prefill_prewarmed.swap(true, .acq_rel)) return;
    prewarmHcPrefill(s) catch |e| {
        log.warn("[qwen4_hint8] HC prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
}

test "qwen4_hint8: HcRead defaults mixed_q/mixed_s to null and deinit handles null" {
    var rd: HcRead = .{
        .mixed = .{ .ctx = null },
        .inj = .{ .ctx = null },
    };
    try std.testing.expect(rd.mixed_q.ctx == null);
    try std.testing.expect(rd.mixed_s.ctx == null);
    rd.deinit();
    try std.testing.expect(rd.mixed.ctx == null);
    try std.testing.expect(rd.mixed_q.ctx == null);
    try std.testing.expect(rd.mixed_s.ctx == null);
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_UP_QUANT") == null) {
        try std.testing.expect(!hcUpQuantEnabled());
        g_hc_up_quant_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_UP_QUANT_NOMIX") == null) {
        try std.testing.expect(!hcUpQuantNomixEnabled());
        g_hc_up_quant_nomix_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_DOWN_FUSED") == null) {
        try std.testing.expect(hcDownFusedEnabled());
        g_hc_down_fused_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_MEGA_DOWN") == null) {
        try std.testing.expect(!hcMegaDownEnabled());
        g_hc_mega_down_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_FULL_FUSE") == null) {
        try std.testing.expect(!hcFullFuseEnabled());
        g_hc_full_fuse_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_SMALLM_NAX") == null) {
        try std.testing.expect(!hcSmallMNaxEnabled());
        g_hc_smallm_nax_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_SMALLM_PREFILL") == null) {
        try std.testing.expect(!hcSmallMPrefillEnabled());
        g_hc_smallm_prefill_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_HC_SMALLM_MAX_M") == null) {
        try std.testing.expectEqual(@as(c_int, 128), hcSmallMMaxM());
        tnx.qwen4.hc.reloadHcEnv();
    }
    if (std.c.getenv("TNX_HC_FULL_FUSE_NSG") == null) {
        try std.testing.expectEqual(@as(c_int, 8), tnx.qwen4.hc.hcFullFuseNsg());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_MOE_HC_FUSE") == null) {
        try std.testing.expect(!moeHcFuseEnabled());
        g_moe_hc_fuse_flag.store(0, .monotonic);
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_MOE_DET5_HC_FUSE") == null) {
        try std.testing.expect(!moeDet5HcFuseEnabled());
        g_moe_det5_hc_fuse_flag.store(0, .monotonic);
    }
    var pend: HcPending = .{
        .out = .{ .ctx = null },
        .inj = .{ .ctx = null },
    };
    try std.testing.expect(pend.moe_shared.ctx == null);
    try std.testing.expect(pend.moe_sg.ctx == null);
    try std.testing.expect(pend.det5_yacc.ctx == null);
    try std.testing.expect(!pend.hasDet5Pending());
    try std.testing.expect(!pend.hasDeferredMoe());
    pend.deinit();
}
