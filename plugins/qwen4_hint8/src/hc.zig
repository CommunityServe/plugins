//! Hyper-connection residual stream read/write for Qwen4-35B-A3B.

const std = @import("std");
const kit = @import("mlx_serve");
const own = kit.own;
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
var g_hc_w8a8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_2l_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_par_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_rot_out_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_rot_out_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_split_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=3-launch(split L1+fused L2,'1'), 2=disabled(2-launch fused,'0',default), 3=4-launch split('2')
var g_hc_prefill_no_n4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled(default), 2=disabled('0')
var g_hc_down_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_mega_down_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled(default), 2=disabled('0')
var g_hc_up_quant_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_up_quant_nomix_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_full_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_moe_hc_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_moe_det5_hc_fuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_hc_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

fn prefillPrewarmEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
}

fn zeroArr(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return own.take(&out).unwrap();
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
    up_jhs_q: Array = .{}, // [hidden, hc, hc_lowrank] int8 reshaped [hc * hidden, hc_lowrank]
    up_jhs_s: Array = .{}, // [hidden, hc] f32 reshaped [hc * hidden]
    inject: ?LinearWeight, // [hc, hc * hidden] BF16 (or null on final mixer), already carries 1/hc fold

    pub fn deinit(self: *HcWeights) void {
        own.drop(&self.norm_w);
        self.down.deinit();
        self.up.deinit();
        own.drop(&self.up_jhs_q);
        own.drop(&self.up_jhs_s);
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
    defer own.drop(&q3);
    try mlx.check(mlx.mlx_reshape(&q3, uw.q, &q4_sh, 3, s));
    var q_tr = mlx.mlx_array_new();
    defer own.drop(&q_tr);
    try mlx.check(mlx.mlx_transpose_axes(&q_tr, q3, &[_]c_int{ 1, 0, 2 }, 3, s));
    var q_c = mlx.mlx_array_new();
    defer own.drop(&q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_tr, true, s));
    var q_flat = mlx.mlx_array_new();
    defer own.drop(&q_flat);
    try mlx.check(mlx.mlx_reshape(&q_flat, q_c, &flat_q_sh, 2, s));

    const s2_sh = [_]c_int{ @intCast(hc_count), @intCast(hidden) };
    const flat_s_sh = [_]c_int{@intCast(hc_count * hidden)};
    var s2 = mlx.mlx_array_new();
    defer own.drop(&s2);
    try mlx.check(mlx.mlx_reshape(&s2, uw.s, &s2_sh, 2, s));
    var s_tr = mlx.mlx_array_new();
    defer own.drop(&s_tr);
    try mlx.check(mlx.mlx_transpose_axes(&s_tr, s2, &[_]c_int{ 1, 0 }, 2, s));
    var s_c = mlx.mlx_array_new();
    defer own.drop(&s_c);
    try mlx.check(mlx.mlx_contiguous(&s_c, s_tr, true, s));
    var s_flat = mlx.mlx_array_new();
    defer own.drop(&s_flat);
    try mlx.check(mlx.mlx_reshape(&s_flat, s_c, &flat_s_sh, 1, s));

    own.drop(&w.up_jhs_q);
    own.drop(&w.up_jhs_s);
    w.up_jhs_q = own.take(&q_flat).unwrap();
    w.up_jhs_s = own.take(&s_flat).unwrap();
}

pub const HcRead = struct {
    mixed: Array, // [B, S, hidden]
    inj: Array, // [B, S, hc, 1] or null-ctx on final mixer
    mixed_rot: Array = .{}, // [M, hidden] pre-rotated mixed when MLX_SERVE_QWEN4_HC_ROT_OUT=1
    mixed_q: Array = .{}, // [M, hidden] int8 pre-quantized mixed when MLX_SERVE_QWEN4_HC_UP_QUANT=1
    mixed_s: Array = .{}, // [hidden / 256, M] f32 pre-quantized scales when MLX_SERVE_QWEN4_HC_UP_QUANT=1

    pub fn deinit(self: *HcRead) void {
        own.drop(&self.mixed);
        own.drop(&self.inj);
        own.drop(&self.mixed_rot);
        own.drop(&self.mixed_q);
        own.drop(&self.mixed_s);
    }
};

pub const HcPending = struct {
    out: own.Slot = .{},
    inj: own.Slot = .{},
    moe_shared: own.Slot = .{},
    moe_sg: own.Slot = .{},
    det5_yacc: own.Slot = .{},
    det5_htk: own.Slot = .{},
    det5_htv: own.Slot = .{},
    det5_bloom: own.Slot = .{},
    det5_stat: own.Slot = .{},

    pub fn hasDet5Pending(self: HcPending) bool {
        return self.det5_yacc.get().ctx != null;
    }

    pub fn hasDeferredMoe(self: HcPending) bool {
        return self.moe_shared.get().ctx != null or self.det5_yacc.get().ctx != null;
    }

    pub fn deinit(self: *HcPending) void {
        self.out.deinit();
        self.inj.deinit();
        self.moe_shared.deinit();
        self.moe_sg.deinit();
        self.det5_yacc.deinit();
        self.det5_htk.deinit();
        self.det5_htv.deinit();
        self.det5_bloom.deinit();
        self.det5_stat.deinit();
    }
};

fn materializeMoePending(pd: *HcPending, batch: c_int, seq_len: c_int, hidden: c_int, out_dt: mlx.mlx_dtype, s: Stream) !void {
    if (pd.hasDet5Pending()) {
        var merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
            pd.det5_yacc.get(),
            pd.det5_htk.get(),
            pd.det5_htv.get(),
            pd.det5_bloom.get(),
            pd.det5_stat.get(),
            pd.moe_shared.get(),
            pd.moe_sg.get(),
            batch * seq_len,
            hidden,
            out_dt,
            s,
        );
        defer own.drop(&merged_2d);
        var merged_3d = mlx.mlx_array_new();
        defer own.drop(&merged_3d);
        try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
        pd.det5_yacc.deinit();
        pd.det5_htk.deinit();
        pd.det5_htv.deinit();
        pd.det5_bloom.deinit();
        pd.det5_stat.deinit();
        pd.moe_shared.deinit();
        pd.moe_sg.deinit();
        pd.out.set(own.take(&merged_3d));
        return;
    }
    if (pd.moe_shared.get().ctx == null) return;
    var merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(pd.out.get(), pd.moe_shared.get(), pd.moe_sg.get(), batch * seq_len, hidden, out_dt, s);
    defer own.drop(&merged_2d);
    var merged_3d = mlx.mlx_array_new();
    defer own.drop(&merged_3d);
    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden }, 3, s));
    pd.moe_shared.deinit();
    pd.moe_sg.deinit();
    pd.out.set(own.take(&merged_3d));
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
        var merged = Array{};
        defer own.drop(&merged);
        const out_for_write = if (pd.hasDet5Pending()) blk_det5: {
            merged = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
                pd.det5_yacc.get(),
                pd.det5_htk.get(),
                pd.det5_htv.get(),
                pd.det5_bloom.get(),
                pd.det5_stat.get(),
                pd.moe_shared.get(),
                pd.moe_sg.get(),
                batch * seq_len,
                @intCast(c.hidden_size),
                .bfloat16,
                s,
            );
            break :blk_det5 merged;
        } else if (pd.moe_shared.get().ctx != null) blk_m: {
            merged = try tnx.hint8_moe_fused.moeAddSharedGate(pd.out.get(), pd.moe_shared.get(), pd.moe_sg.get(), batch * seq_len, @intCast(c.hidden_size), .bfloat16, s);
            break :blk_m merged;
        } else pd.out.get();
        const next_h = try hcWrite(c, h.*, out_for_write, pd.inj.get(), batch, seq_len, s);
        own.drop(h);
        h.* = next_h;
        pd.deinit();
        pending.* = null;
    }
}

fn hint8HcEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    const m = batch * seq_len;
    if (m < 1 or m > 16) return false;
    if (c.hc_count == 0 or c.hc_count > 8 or c.hidden_size < 256 or @rem(c.hidden_size, 256) != 0) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (w.down != .hint8 or w.up != .hint8) return false;
    if (w.down.hint8.cols != c.hc_count * c.hidden_size or w.up.hint8.cols != 256) return false;
    if (w.up.hint8.fmt.scale != .row) return false;
    if (w.inject) |*inj| {
        if (inj.* != .bf16) return false;
    }
    return true;
}

fn bf16HcEligible(c: *const cfg_mod.Config, h: Array, w: *const HcWeights, batch: c_int, seq_len: c_int) bool {
    const m = batch * seq_len;
    if (m < 1 or m > 16) return false;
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
    if (m <= tnx.hint8_gemv.max_m) return false;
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

    if (mlx.streamIsGpu(s) and hint8HcEligible(c, h.*, w, batch, seq_len)) {
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() or mlx.mlx_array_dtype(pd.out.get()) != .bfloat16 or mlx.mlx_array_dtype(pd.inj.get()) != .bfloat16) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out.get() else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj.get() else null;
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
                own.drop(h);
                if (batch == 1) {
                    h.* = own.take(&nrp.h_next).unwrap();
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    defer own.drop(&h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nrp.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = own.take(&h_bsh).unwrap();
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX split-L1 HC (M={d}, mode={d}, jhs={any})\n", .{ m, split_mode, use_jhs });
            }
            var dn_out = try tnx.qwen4.hc.hcDownGemv(nrp.n_rot, w.down.hint8.q, w.down.hint8.s, hc * hidden, 256, m, s);
            defer own.drop(&dn_out);
            var mixed = Array{};
            defer own.drop(&mixed);
            var inj = Array{};
            defer own.drop(&inj);
            if (split_mode == 3) {
                const injp_opt: ?Array = if (inj_w != null) nrp.inj_part else null;
                var sr = try tnx.qwen4.hc.hcSiluRotOnly(dn_out, injp_opt, hc, m, false, s);
                defer sr.deinit();
                var mx = try tnx.qwen4.hc.hcUpMixJhsOnly(sr.act_rot, uq, us, nrp.n4, hc, hidden, m, use_jhs, s);
                defer own.drop(&mx);
                if (batch == 1) {
                    mixed = own.take(&mx).unwrap();
                    if (sr.inj.ctx != null) {
                        inj = own.take(&sr.inj).unwrap();
                    }
                } else {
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
                    mixed = own.take(&upm.mixed).unwrap();
                    inj = own.take(&upm.inj).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                var mx = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMixJhs(dn_out, uq, us, nrp.n4, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix(dn_out, uq, us, nrp.n4, hc, hidden, m, s);
                defer own.drop(&mx);
                if (batch == 1) {
                    mixed = own.take(&mx).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
        }
        if (hcTwoLaunchEnabled() and hidden <= 4096 and w.down.hint8.rows == 256 and w.down.hint8.fmt.scale == .block and w.down.hint8.fmt.h == 256 and w.down.hint8.fmt.b == 256) {
            var nrd = try tnx.qwen4.hc.hcNormRotDown(h.*, w.norm_w, w.down.hint8.q, w.down.hint8.s, inj_w, pout, pinj, hc, hidden, 256, m, c.rms_norm_eps, s);
            defer nrd.deinit();
            if (nrd.h_next.ctx != null) {
                own.drop(h);
                if (batch == 1) {
                    h.* = own.take(&nrd.h_next).unwrap();
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    defer own.drop(&h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nrd.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = own.take(&h_bsh).unwrap();
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX 2-launch fused HC (M={d}, jhs={any})\n", .{ m, use_jhs });
            }
            var mixed = Array{};
            defer own.drop(&mixed);
            var inj = Array{};
            defer own.drop(&inj);
            var mixed_rot = Array{};
            defer own.drop(&mixed_rot);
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
                mixed_rot = own.take(&upm.mixed_rot).unwrap();
                if (batch == 1) {
                    mixed = own.take(&upm.mixed).unwrap();
                    if (upm.inj.ctx != null) {
                        inj = own.take(&upm.inj).unwrap();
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
                var upm = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd.down_part, uq, us, nrd.n4, nrd.inj_part, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd.down_part, uq, us, nrd.n4, nrd.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                if (batch == 1) {
                    mixed = own.take(&upm.mixed).unwrap();
                    inj = own.take(&upm.inj).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                var mx = if (use_jhs)
                    try tnx.qwen4.hc.hcSiluRotUpMix2Jhs(nrd.down_part, uq, us, nrd.n4, hc, hidden, m, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMix2(nrd.down_part, uq, us, nrd.n4, hc, hidden, m, s);
                defer own.drop(&mx);
                if (batch == 1) {
                    mixed = own.take(&mx).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap(), .mixed_rot = own.take(&mixed_rot).unwrap() };
        }
        if (hcW8a8Enabled() and w.down.hint8.fmt.scale == .block and w.down.hint8.fmt.h == 256 and w.down.hint8.fmt.b == 256 and @rem(hc * hidden, 256) == 0) {
            var nqd = try tnx.qwen4.hc.hcNormQuantDecode(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            defer nqd.deinit();
            if (nqd.h_next.ctx != null) {
                own.drop(h);
                if (batch == 1) {
                    h.* = own.take(&nqd.h_next).unwrap();
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    defer own.drop(&h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nqd.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = own.take(&h_bsh).unwrap();
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX W8A8 parallel HC (M={d})\n", .{m});
            }
            var dn = try tnx.hint8_decode.gemvI8B256SmallM(nqd.xq, nqd.xs, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
            defer own.drop(&dn);

            var mixed = Array{};
            defer own.drop(&mixed);
            var inj = Array{};
            defer own.drop(&inj);
            if (inj_w != null) {
                var upm = try tnx.qwen4.hc.hcSiluRotUpMixWithInj(dn, w.up.hint8.q, w.up.hint8.s, nqd.n4, nqd.inj_part, hc, hidden, m, s);
                defer upm.deinit();
                if (batch == 1) {
                    mixed = own.take(&upm.mixed).unwrap();
                    inj = own.take(&upm.inj).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                var mx = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nqd.n4, hc, hidden, m, s);
                defer own.drop(&mx);
                if (batch == 1) {
                    mixed = own.take(&mx).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
        }
        if (hcParStreamEnabled()) {
            var nrp = try tnx.qwen4.hc.hcNormRotPar(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, xrot_dt, s);
            defer nrp.deinit();
            if (nrp.h_next.ctx != null) {
                own.drop(h);
                if (batch == 1) {
                    h.* = own.take(&nrp.h_next).unwrap();
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    defer own.drop(&h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, nrp.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = own.take(&h_bsh).unwrap();
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_fused_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX parallel multi-row HC (M={d})\n", .{m});
            }
            var dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nrp.n_rot, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
            defer own.drop(&dn);

            var mixed = Array{};
            defer own.drop(&mixed);
            var inj = Array{};
            defer own.drop(&inj);
            var mixed_rot = Array{};
            defer own.drop(&mixed_rot);
            if (with_rot_out) {
                var upm = if (inj_w != null)
                    try tnx.qwen4.hc.hcSiluRotUpMixRotWithInj(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, nrp.inj_part, hc, hidden, m, xrot_dt, s)
                else
                    try tnx.qwen4.hc.hcSiluRotUpMixRot(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, hc, hidden, m, xrot_dt, s);
                defer upm.deinit();
                mixed_rot = own.take(&upm.mixed_rot).unwrap();
                if (batch == 1) {
                    mixed = own.take(&upm.mixed).unwrap();
                    if (upm.inj.ctx != null) {
                        inj = own.take(&upm.inj).unwrap();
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
                    mixed = own.take(&upm.mixed).unwrap();
                    inj = own.take(&upm.inj).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            } else {
                var mx = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nrp.n4, hc, hidden, m, s);
                defer own.drop(&mx);
                if (batch == 1) {
                    mixed = own.take(&mx).unwrap();
                } else {
                    mixed = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                }
            }
            return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap(), .mixed_rot = own.take(&mixed_rot).unwrap() };
        }
        var nr = try tnx.qwen4.hc.hcNormRot(h.*, w.norm_w, inj_w, pout, pinj, hc, hidden, m, c.rms_norm_eps, xrot_dt, s);
        defer nr.deinit();
        if (nr.h_next.ctx != null) {
            own.drop(h);
            if (batch == 1) {
                h.* = own.take(&nr.h_next).unwrap();
            } else {
                var h_bsh = mlx.mlx_array_new();
                defer own.drop(&h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, nr.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = own.take(&h_bsh).unwrap();
            }
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
        }
        if (!g_hc_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX fused HC (M={d})\n", .{m});
        }
        var dn = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(nr.n_rot, w.down.hint8.q, w.down.hint8.s, .bfloat16, 2, s);
        defer own.drop(&dn);
        var mixed = Array{};
        defer own.drop(&mixed);
        var mixed_rot = Array{};
        defer own.drop(&mixed_rot);
        if (with_rot_out) {
            var upm = try tnx.qwen4.hc.hcSiluRotUpMixRot(dn, w.up.hint8.q, w.up.hint8.s, nr.n4, hc, hidden, m, xrot_dt, s);
            defer upm.deinit();
            mixed = own.take(&upm.mixed).unwrap();
            mixed_rot = own.take(&upm.mixed_rot).unwrap();
        } else {
            mixed = try tnx.qwen4.hc.hcSiluRotUpMix(dn, w.up.hint8.q, w.up.hint8.s, nr.n4, hc, hidden, m, s);
        }
        if (batch != 1) {
            var m_bsh = mlx.mlx_array_new();
            defer own.drop(&m_bsh);
            try mlx.check(mlx.mlx_reshape(&m_bsh, mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            own.drop(&mixed);
            mixed = own.take(&m_bsh).unwrap();
        }
        var inj = Array{};
        defer own.drop(&inj);
        if (nr.inj.ctx != null) {
            if (batch == 1) {
                inj = own.take(&nr.inj).unwrap();
            } else {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, nr.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap(), .mixed_rot = own.take(&mixed_rot).unwrap() };
    }

    if (mlx.streamIsGpu(s) and bf16HcEligible(c, h.*, w, batch, seq_len)) {
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() or mlx.mlx_array_dtype(pd.out.get()) != .bfloat16 or mlx.mlx_array_dtype(pd.inj.get()) != .bfloat16) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out.get() else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj.get() else null;
        const inj_w: ?Array = if (w.inject) |*iw| iw.bf16 else null;
        var nd = try tnx.qwen4.hc.bf16HcNormDown(h.*, w.norm_w, w.down.bf16, inj_w, pout, pinj, hc, hidden, 256, m, c.rms_norm_eps, s);
        defer nd.deinit();
        if (nd.h_next.ctx != null) {
            own.drop(h);
            if (batch == 1) {
                h.* = own.take(&nd.h_next).unwrap();
            } else {
                var h_bsh = mlx.mlx_array_new();
                defer own.drop(&h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, nd.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = own.take(&h_bsh).unwrap();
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
        var mixed = Array{};
        defer own.drop(&mixed);
        var inj = Array{};
        defer own.drop(&inj);
        if (batch == 1) {
            mixed = own.take(&upm.mixed).unwrap();
            if (upm.inj.ctx != null) {
                inj = own.take(&upm.inj).unwrap();
            }
        } else {
            mixed = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&mixed, upm.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            if (upm.inj.ctx != null) {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, upm.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
    }

    if (mlx.streamIsGpu(s) and hint8HcPrefillEligible(c, h.*, w, batch, seq_len)) {
        const dw = w.down.hint8;
        const uw = w.up.hint8;
        const inj_w_opt: ?Array = if (w.inject) |*inj_w| inj_w.bf16 else null;
        const use_full_fuse = hcFullFuseEnabled() and seq_len >= 64 and m >= 64 and hc == 4 and hidden == 2048 and dw.rows == 256 and uw.cols == 256 and dw.fmt.scale == .block and dw.fmt.h == 256 and dw.fmt.b == 256 and !dw.fmt.wrow and uw.fmt.scale == .row and uw.fmt.h == 256 and inj_w_opt != null and w.norm_w.ctx != null;
        const use_no_n4 = hcPrefillNoN4Enabled() and (@rem(hidden, 128) == 0);
        const use_mega_down = isMegaDownEligible(c, w) and m >= 64;
        const can_fuse_moe_pending = !use_full_fuse and use_mega_down and batch == 1 and
            tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, m, true) > 1;
        if (pending.*) |*pd| {
            if (pd.hasDeferredMoe() and !can_fuse_moe_pending) {
                try materializeMoePending(pd, batch, seq_len, hidden, .bfloat16, s);
            }
            if (!pd.hasDeferredMoe() and (mlx.mlx_array_dtype(pd.out.get()) != .bfloat16 or mlx.mlx_array_dtype(pd.inj.get()) != .bfloat16)) {
                try hcFlush(c, h, batch, seq_len, pending, s);
            }
        }
        const pout: ?Array = if (pending.*) |pd| pd.out.get() else null;
        const pinj: ?Array = if (pending.*) |pd| pd.inj.get() else null;
        if (use_full_fuse) {
            var ff = try tnx.qwen4.hc.hcFullSitePrefill(h.*, w.norm_w, dw.q, dw.s, uw.q, uw.s, inj_w_opt, pout, pinj, hc, hidden, m, c.rms_norm_eps, s);
            defer ff.deinit();
            if (ff.h_next.ctx != null) {
                own.drop(h);
                if (batch == 1) {
                    h.* = own.take(&ff.h_next).unwrap();
                } else {
                    var h_bsh = mlx.mlx_array_new();
                    defer own.drop(&h_bsh);
                    try mlx.check(mlx.mlx_reshape(&h_bsh, ff.h_next, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                    h.* = own.take(&h_bsh).unwrap();
                }
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
            }
            if (!g_hc_full_fuse_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged TurboNAX 1-dispatch full-site HC prefill (M={d}, bm={d}, nsg={d})\n", .{ m, tnx.qwen4.hc.hcFullFuseBm(), tnx.qwen4.hc.hcFullFuseNsg() });
            }
            var mixed = Array{};
            defer own.drop(&mixed);
            var inj = Array{};
            defer own.drop(&inj);
            if (batch == 1) {
                mixed = own.take(&ff.mixed).unwrap();
                if (ff.inj.ctx != null) {
                    inj = own.take(&ff.inj).unwrap();
                }
            } else {
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, ff.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
                if (ff.inj.ctx != null) {
                    inj = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&inj, ff.inj, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                }
            }
            return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
        }
        const use_down_fused = !use_mega_down and hcDownFusedEnabled() and m > tnx.hint8_gemv.max_m and dw.rows == 256 and @rem(dw.cols, 256) == 0 and dw.fmt.scale == .block and !dw.fmt.wrow;
        if (!g_hc_prefill_fused_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged TurboNAX fused HC prefill (M={d}, no_n4={any}, mega_down={any}, down_fused={any})\n", .{ m, use_no_n4, use_mega_down, use_down_fused });
        }

        var n4_opt = Array{};
        defer own.drop(&n4_opt);
        var inv_rms_opt = Array{};
        defer own.drop(&inv_rms_opt);
        var h_next_arr = Array{};
        defer own.drop(&h_next_arr);
        var xq_arr = Array{};
        defer own.drop(&xq_arr);
        var xs_arr = Array{};
        defer own.drop(&xs_arr);
        var inj_raw = Array{};
        defer own.drop(&inj_raw);
        var sq: tnx.qwen4.hc.SiluQuantRfOut = .{ .act_q = .{}, .act_s = .{} };
        defer sq.deinit();

        if (use_mega_down) {
            const md = if (pending.*) |pd|
                (if (pd.hasDet5Pending())
                    try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pd.det5_yacc.get(), pd.det5_htk.get(), pd.det5_htv.get(), pd.det5_bloom.get(), pd.det5_stat.get(), pd.moe_shared.get(), pd.moe_sg.get(), pd.inj.get(), hc, hidden, m, c.rms_norm_eps, s)
                else if (pd.moe_shared.get().ctx != null)
                    try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h.*, w.norm_w, dw.q, dw.s, inj_w_opt, pd.out.get(), pd.moe_shared.get(), pd.moe_sg.get(), pd.inj.get(), hc, hidden, m, c.rms_norm_eps, s)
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
            own.drop(h);
            if (batch == 1) {
                h.* = own.take(&h_next_arr).unwrap();
            } else {
                var h_bsh = mlx.mlx_array_new();
                defer own.drop(&h_bsh);
                try mlx.check(mlx.mlx_reshape(&h_bsh, h_next_arr, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                h.* = own.take(&h_bsh).unwrap();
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
                var down = try tnx.gemmI8Block(xq_arr, dw.q, xs_arr, dw.s, blk_cfg, .bfloat16, s);
                defer own.drop(&down);
                break :blk_down try tnx.qwen4.hc.hcSiluQuantRf(down, m, s);
            };
        }

        const use_up_quant_nomix = skip_mixed and want_quant and use_no_n4 and hcUpQuantNomixEnabled() and batch == 1 and m >= 256 and @rem(hidden, 256) == 0 and hc <= 10;
        const use_up_quant = !use_up_quant_nomix and want_quant and use_no_n4 and hcUpQuantEnabled() and m >= 256 and @rem(hidden, 256) == 0 and hc <= 10;

        var mixed = Array{};
        defer own.drop(&mixed);
        var mixed_q = Array{};
        defer own.drop(&mixed_q);
        var mixed_s = Array{};
        defer own.drop(&mixed_s);

        if (use_up_quant_nomix) {
            if (!g_hc_up_quant_nomix_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HC prefill up-mix+quant-only (WRITE_MIXED=0) fusion (M={d}, H={d})\n", .{ m, hidden });
            }
            var upm_qo = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s);
            defer upm_qo.deinit();
            mixed_q = own.take(&upm_qo.xq).unwrap();
            mixed_s = own.take(&upm_qo.xs).unwrap();
        } else if (use_up_quant) {
            if (!g_hc_up_quant_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged HC prefill up-mix+quant fusion (M={d}, H={d})\n", .{ m, hidden });
            }
            var upm_q = try tnx.qwen4.hc.hcUpMixQuantPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s);
            defer upm_q.deinit();
            if (batch == 1) {
                mixed = own.take(&upm_q.mixed).unwrap();
            } else {
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, upm_q.mixed, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            }
            mixed_q = own.take(&upm_q.xq).unwrap();
            mixed_s = own.take(&upm_q.xs).unwrap();
        } else if (use_no_n4 or @rem(hidden, 128) == 0) {
            var mx = if (use_no_n4)
                try tnx.qwen4.hc.hcUpMixPrefillFromH(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, h.*, w.norm_w, inv_rms_opt, hc, hidden, m, s)
            else
                try tnx.qwen4.hc.hcUpMixPrefill(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, n4_opt, hc, hidden, m, s);
            defer own.drop(&mx);
            if (batch == 1) {
                mixed = own.take(&mx).unwrap();
            } else {
                mixed = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&mixed, mx, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            }
        } else {
            var up = try tnx.gemmI8(sq.act_q, sq.act_s, w.up.hint8.q, w.up.hint8.s, .bfloat16, s);
            defer own.drop(&up);
            var up4 = mlx.mlx_array_new();
            defer own.drop(&up4);
            try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

            var n4_bsh = mlx.mlx_array_new();
            defer own.drop(&n4_bsh);
            if (batch == 1) {
                n4_bsh = try cmm.cloneArr(n4_opt);
            } else {
                try mlx.check(mlx.mlx_reshape(&n4_bsh, n4_opt, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));
            }

            if (try hc_prefill.mix(s, up4, n4_bsh, batch, seq_len)) |mx| {
                mixed = mx;
            } else {
                mixed = mlx.mlx_array_new();
                var mix = mlx.mlx_array_new();
                defer own.drop(&mix);
                try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
                var prod = mlx.mlx_array_new();
                defer own.drop(&prod);
                try mlx.check(mlx.mlx_multiply(&prod, mix, n4_bsh, s));
                try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));
            }
        }

        var inj = Array{};
        defer own.drop(&inj);
        if (inj_raw.ctx != null) {
            if (batch == 1) {
                inj = own.take(&inj_raw).unwrap();
            } else {
                inj = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&inj, inj_raw, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
            }
        }
        return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap(), .mixed_q = own.take(&mixed_q).unwrap(), .mixed_s = own.take(&mixed_s).unwrap() };
    }

    if (w.inject) |*inj_w| {
        if (inj_w.* == .bf16 and hc_prefill.eligible(batch, seq_len, c.hc_count, c.hidden_size, inj_w.bf16, mlx.mlx_array_dtype(h.*))) {
            if (pending.*) |*pd| {
                if (pd.hasDeferredMoe()) {
                    try materializeMoePending(pd, batch, seq_len, hidden, .bfloat16, s);
                }
            }
            const pend_opt: ?hc_prefill.Pending = if (pending.*) |pd| .{ .out = pd.out.get(), .inj = pd.inj.get() } else null;
            var eps_arr = mlx.mlx_array_new_float(c.rms_norm_eps);
            defer own.drop(&eps_arr);
            if (try hc_prefill.norm(s, h.*, w.norm_w, inj_w.bf16, eps_arr, batch, seq_len, pend_opt)) |n| {
                defer n.deinit();
                if (pending.*) |*pd| {
                    pd.deinit();
                    pending.* = null;
                }
                own.drop(h);
                h.* = try cmm.cloneArr(n.stream);

                var n_flat = mlx.mlx_array_new();
                defer own.drop(&n_flat);
                try mlx.check(mlx.mlx_reshape(&n_flat, n.normalized, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
                var down = try h8l.matmul(n_flat, &w.down, null, s);
                defer own.drop(&down);
                var act = try cmm.silu(down, s);
                defer own.drop(&act);
                var up = try h8l.matmul(act, &w.up, null, s);
                defer own.drop(&up);
                var up4 = mlx.mlx_array_new();
                defer own.drop(&up4);
                try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

                var mixed: Array = .{};
                defer own.drop(&mixed);
                if (try hc_prefill.mix(s, up4, n.normalized, batch, seq_len)) |mx| {
                    mixed = mx;
                } else {
                    mixed = mlx.mlx_array_new();
                    var mix = mlx.mlx_array_new();
                    defer own.drop(&mix);
                    try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
                    var prod = mlx.mlx_array_new();
                    defer own.drop(&prod);
                    try mlx.check(mlx.mlx_multiply(&prod, mix, n.normalized, s));
                    try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));
                }

                var sig = mlx.mlx_array_new();
                defer own.drop(&sig);
                try mlx.check(mlx.mlx_sigmoid(&sig, n.raw_inject, s));
                var two = try cmm.scalarOf(2.0, mlx.mlx_array_dtype(sig), s);
                defer own.drop(&two);
                var scaled = mlx.mlx_array_new();
                defer own.drop(&scaled);
                try mlx.check(mlx.mlx_multiply(&scaled, sig, two, s));
                var inj = mlx.mlx_array_new();
                defer own.drop(&inj);
                try mlx.check(mlx.mlx_reshape(&inj, scaled, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
                return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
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
        (hint8HcEligible(c, h, w_next, batch, seq_len) or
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
        (hint8HcEligible(c, h.*, w_next, batch, seq_len) or
            bf16HcEligible(c, h.*, w_next, batch, seq_len) or
            hint8HcPrefillEligible(c, h.*, w_next, batch, seq_len)) and
        mlx.mlx_array_dtype(inj) == .bfloat16 and
        mlx.mlx_array_dtype(h.*) == mlx.mlx_array_dtype(out_block);
    if (can_defer_prefill or can_defer_hint8) {
        var p_out = try cmm.cloneArr(out_block);
        defer own.drop(&p_out);
        var p_inj = try cmm.cloneArr(inj);
        defer own.drop(&p_inj);
        pending.* = .{};
        pending.*.?.out.set(own.take(&p_out));
        pending.*.?.inj.set(own.take(&p_inj));
        return;
    }
    const next_h = try hcWrite(c, h.*, out_block, inj, batch, seq_len, s);
    own.drop(h);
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
        defer own.drop(&r_cl);
        var s_cl = try cmm.cloneArr(s_down);
        defer own.drop(&s_cl);
        var g_cl = try cmm.cloneArr(sg_logit);
        defer own.drop(&g_cl);
        var i_cl = try cmm.cloneArr(inj);
        defer own.drop(&i_cl);
        pending.* = .{};
        pending.*.?.out.set(own.take(&r_cl));
        pending.*.?.inj.set(own.take(&i_cl));
        pending.*.?.moe_shared.set(own.take(&s_cl));
        pending.*.?.moe_sg.set(own.take(&g_cl));
        return;
    }
    const m = batch * seq_len;
    const hidden: c_int = @intCast(c.hidden_size);
    const out_dt: mlx.mlx_dtype = if (mlx.mlx_array_dtype(h.*) == .float16) .float16 else .bfloat16;
    var merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(routed_f32, s_down, sg_logit, m, hidden, out_dt, s);
    defer own.drop(&merged_2d);
    var merged_3d = mlx.mlx_array_new();
    defer own.drop(&merged_3d);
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
        defer own.drop(&ya_cl);
        var hk_cl = try cmm.cloneArr(det5.ht_key);
        defer own.drop(&hk_cl);
        var hv_cl = try cmm.cloneArr(det5.ht_val);
        defer own.drop(&hv_cl);
        var bl_cl = try cmm.cloneArr(det5.ovf_bloom);
        defer own.drop(&bl_cl);
        var st_cl = try cmm.cloneArr(det5.ht_stat);
        defer own.drop(&st_cl);
        var s_cl = try cmm.cloneArr(s_down);
        defer own.drop(&s_cl);
        var g_cl = try cmm.cloneArr(sg_logit);
        defer own.drop(&g_cl);
        var i_cl = try cmm.cloneArr(inj);
        defer own.drop(&i_cl);
        pending.* = .{};
        pending.*.?.inj.set(own.take(&i_cl));
        pending.*.?.moe_shared.set(own.take(&s_cl));
        pending.*.?.moe_sg.set(own.take(&g_cl));
        pending.*.?.det5_yacc.set(own.take(&ya_cl));
        pending.*.?.det5_htk.set(own.take(&hk_cl));
        pending.*.?.det5_htv.set(own.take(&hv_cl));
        pending.*.?.det5_bloom.set(own.take(&bl_cl));
        pending.*.?.det5_stat.set(own.take(&st_cl));
        return;
    }
    const m = batch * seq_len;
    const hidden: c_int = @intCast(c.hidden_size);
    const out_dt: mlx.mlx_dtype = if (mlx.mlx_array_dtype(h.*) == .float16) .float16 else .bfloat16;
    var merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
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
    defer own.drop(&merged_2d);
    var merged_3d = mlx.mlx_array_new();
    defer own.drop(&merged_3d);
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

    var n4 = try cmm.hcGroupNorm(stream, w.norm_w, ones_hidden, hc, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer own.drop(&n4);

    var n_flat = mlx.mlx_array_new();
    defer own.drop(&n_flat);
    try mlx.check(mlx.mlx_reshape(&n_flat, n4, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));

    var n_cache: h8l.ActCache = .{};
    defer n_cache.deinit();

    var down = try h8l.matmul(n_flat, &w.down, &n_cache, s);
    defer own.drop(&down);
    var act = try cmm.silu(down, s);
    defer own.drop(&act);
    var up = try h8l.matmul(act, &w.up, null, s);
    defer own.drop(&up);

    var up4 = mlx.mlx_array_new();
    defer own.drop(&up4);
    try mlx.check(mlx.mlx_reshape(&up4, up, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

    var mix = mlx.mlx_array_new();
    defer own.drop(&mix);
    try mlx.check(mlx.mlx_sigmoid(&mix, up4, s));
    var prod = mlx.mlx_array_new();
    defer own.drop(&prod);
    try mlx.check(mlx.mlx_multiply(&prod, mix, n4, s));
    var mixed = mlx.mlx_array_new();
    defer own.drop(&mixed);
    try mlx.check(mlx.mlx_mean_axis(&mixed, prod, 2, false, s));

    var inj = mlx.mlx_array_new();
    defer own.drop(&inj);
    if (w.inject) |*inj_w| {
        var raw = try h8l.matmul(n_flat, inj_w, &n_cache, s);
        defer own.drop(&raw);
        var sig = mlx.mlx_array_new();
        defer own.drop(&sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, raw, s));
        var two = try cmm.scalarOf(2.0, mlx.mlx_array_dtype(sig), s);
        defer own.drop(&two);
        var scaled = mlx.mlx_array_new();
        defer own.drop(&scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, sig, two, s));
        try mlx.check(mlx.mlx_reshape(&inj, scaled, &[_]c_int{ batch, seq_len, hc, 1 }, 4, s));
    }

    return .{ .mixed = own.take(&mixed).unwrap(), .inj = own.take(&inj).unwrap() };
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
    defer own.drop(&out4);
    try mlx.check(mlx.mlx_reshape(&out4, out_block, &[_]c_int{ batch, seq_len, 1, hidden }, 4, s));

    var stream4 = mlx.mlx_array_new();
    defer own.drop(&stream4);
    try mlx.check(mlx.mlx_reshape(&stream4, stream, &[_]c_int{ batch, seq_len, hc, hidden }, 4, s));

    var add4 = mlx.mlx_array_new();
    defer own.drop(&add4);
    try mlx.check(mlx.mlx_multiply(&add4, out4, inj, s));

    var next4 = mlx.mlx_array_new();
    defer own.drop(&next4);
    try mlx.check(mlx.mlx_add(&next4, stream4, add4, s));

    var next = mlx.mlx_array_new();
    defer own.drop(&next);
    try mlx.check(mlx.mlx_reshape(&next, next4, &[_]c_int{ batch, seq_len, hc * hidden }, 3, s));
    return own.take(&next).unwrap();
}

fn prewarmHcPrefill(s: Stream) !void {
    const seq_len: c_int = 64;
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const k_w: c_int = hc * hidden; // 8192
    const eps: f32 = 1e-6;

    var h = try zeroArr(&[_]c_int{ 1, seq_len, k_w }, .bfloat16, s);
    defer own.drop(&h);
    var norm_w = try zeroArr(&[_]c_int{ hc, hidden }, .bfloat16, s);
    defer own.drop(&norm_w);
    var down_q = try zeroArr(&[_]c_int{ 256, k_w }, .int8, s);
    defer own.drop(&down_q);
    var down_s = try zeroArr(&[_]c_int{ @divExact(k_w, 256), 256 }, .float32, s);
    defer own.drop(&down_s);
    var up_q = try zeroArr(&[_]c_int{ k_w, 256 }, .int8, s);
    defer own.drop(&up_q);
    var up_s = try zeroArr(&[_]c_int{k_w}, .float32, s);
    defer own.drop(&up_s);
    var inj_w = try zeroArr(&[_]c_int{ hc, k_w }, .bfloat16, s);
    defer own.drop(&inj_w);
    var prev_out = try zeroArr(&[_]c_int{ 1, seq_len, hidden }, .bfloat16, s);
    defer own.drop(&prev_out);
    var prev_inj = try zeroArr(&[_]c_int{ 1, seq_len, hc, 1 }, .bfloat16, s);
    defer own.drop(&prev_inj);

    var ev_buf: [16]Array = @splat(.{});
    defer for (&ev_buf) |*a| own.drop(a);
    var ev_n: usize = 0;

    const use_no_n4 = hcPrefillNoN4Enabled();
    const use_mega_down = hcMegaDownEnabled() and use_no_n4;
    if (hcFullFuseEnabled()) {
        var ff0 = try tnx.qwen4.hc.hcFullSitePrefill(h, norm_w, down_q, down_s, up_q, up_s, inj_w, null, null, hc, hidden, seq_len, eps, s);
        ev_buf[ev_n] = own.take(&ff0.mixed).unwrap();
        ev_n += 1;
        if (ff0.inj.ctx != null) {
            ev_buf[ev_n] = own.take(&ff0.inj).unwrap();
            ev_n += 1;
        }
        ff0.deinit();

        var ff1 = try tnx.qwen4.hc.hcFullSitePrefill(h, norm_w, down_q, down_s, up_q, up_s, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        if (ff1.h_next.ctx != null) {
            ev_buf[ev_n] = own.take(&ff1.h_next).unwrap();
            ev_n += 1;
        }
        ev_buf[ev_n] = own.take(&ff1.mixed).unwrap();
        ev_n += 1;
        ff1.deinit();
    } else if (use_mega_down) {
        // Layer 0 (with_write=false, with_inj=true) -> HC_MODE=15 + HC_MODE=5 + HC_MODE=6 (FROM_H=1)
        var md0 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h, norm_w, down_q, down_s, inj_w, null, null, hc, hidden, seq_len, eps, s);
        defer md0.deinit();
        const mix0 = try tnx.qwen4.hc.hcUpMixPrefillFromH(md0.act_q, md0.act_s, up_q, up_s, h, norm_w, md0.inv_rms, hc, hidden, seq_len, s);
        ev_buf[ev_n] = mix0;
        ev_n += 1;
        if (md0.inj.ctx != null) {
            ev_buf[ev_n] = own.take(&md0.inj).unwrap();
            ev_n += 1;
        }

        // Subsequent sites (with_write=true, with_inj=true) -> HC_MODE=15 (HC_WITH_WRITE=1) + HC_MODE=5
        var md1 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefill(h, norm_w, down_q, down_s, inj_w, prev_out, prev_inj, hc, hidden, seq_len, eps, s);
        defer md1.deinit();
        if (md1.h_next.ctx != null) {
            ev_buf[ev_n] = own.take(&md1.h_next).unwrap();
            ev_n += 1;
        }
        ev_buf[ev_n] = own.take(&md1.act_q).unwrap();
        ev_n += 1;

        if (moeHcFuseEnabled() and tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, seq_len, true) > 1)
        {
            var prev_r = try zeroArr(&[_]c_int{ seq_len, hidden }, .float32, s);
            defer own.drop(&prev_r);
            var prev_s = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
            defer own.drop(&prev_s);
            var prev_g = try zeroArr(&[_]c_int{seq_len}, .float32, s);
            defer own.drop(&prev_g);
            var md_moe = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillMoeFused(h, norm_w, down_q, down_s, inj_w, prev_r, prev_s, prev_g, prev_inj, hc, hidden, seq_len, eps, s);
            defer md_moe.deinit();
            if (md_moe.h_next.ctx != null) {
                ev_buf[ev_n] = own.take(&md_moe.h_next).unwrap();
                ev_n += 1;
            }
            ev_buf[ev_n] = own.take(&md_moe.act_q).unwrap();
            ev_n += 1;
        }

        if (moeDet5HcFuseEnabled() and tnx.qwen4.hc.hcMegaFastEnabled() and tnx.qwen4.hc.hcMega1PassEnabled() and
            tnx.qwen4.hc.hcMegaSplitK(hc, seq_len, true) > 1)
        {
            var d5_ya = try zeroArr(&[_]c_int{ seq_len, hidden }, .int32, s);
            defer own.drop(&d5_ya);
            var d5_hk = try zeroArr(&[_]c_int{131072}, .uint32, s);
            defer own.drop(&d5_hk);
            var d5_hv = try zeroArr(&[_]c_int{131072}, .int32, s);
            defer own.drop(&d5_hv);
            var d5_bl = try zeroArr(&[_]c_int{4096}, .uint32, s);
            defer own.drop(&d5_bl);
            var d5_st = try zeroArr(&[_]c_int{1}, .uint32, s);
            defer own.drop(&d5_st);
            var prev_s = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
            defer own.drop(&prev_s);
            var prev_g = try zeroArr(&[_]c_int{seq_len}, .float32, s);
            defer own.drop(&prev_g);
            var md_d5 = try tnx.qwen4.hc.hcNormWriteDownSiluQuantRfPrefillDet5Fused(h, norm_w, down_q, down_s, inj_w, d5_ya, d5_hk, d5_hv, d5_bl, d5_st, prev_s, prev_g, prev_inj, hc, hidden, seq_len, eps, s);
            defer md_d5.deinit();
            if (md_d5.h_next.ctx != null) {
                ev_buf[ev_n] = own.take(&md_d5.h_next).unwrap();
                ev_n += 1;
            }
            ev_buf[ev_n] = own.take(&md_d5.act_q).unwrap();
            ev_n += 1;
        }

        if (hcUpQuantEnabled()) {
            const upq_m: c_int = 1024;
            var h_uq = try zeroArr(&[_]c_int{ 1, upq_m, k_w }, .bfloat16, s);
            defer own.drop(&h_uq);
            var aq_uq = try zeroArr(&[_]c_int{ upq_m, 256 }, .int8, s);
            defer own.drop(&aq_uq);
            var as_uq = try zeroArr(&[_]c_int{upq_m}, .float32, s);
            defer own.drop(&as_uq);
            var ir_uq = try zeroArr(&[_]c_int{ upq_m, hc }, .float32, s);
            defer own.drop(&ir_uq);
            var uq = try tnx.qwen4.hc.hcUpMixQuantPrefillFromH(aq_uq, as_uq, up_q, up_s, h_uq, norm_w, ir_uq, hc, hidden, upq_m, s);
            defer uq.deinit();
            ev_buf[ev_n] = own.take(&uq.mixed).unwrap();
            ev_n += 1;
            ev_buf[ev_n] = own.take(&uq.xq).unwrap();
            ev_n += 1;
        }
        if (hcUpQuantNomixEnabled()) {
            const upq_m: c_int = 1024;
            var h_uq = try zeroArr(&[_]c_int{ 1, upq_m, k_w }, .bfloat16, s);
            defer own.drop(&h_uq);
            var aq_uq = try zeroArr(&[_]c_int{ upq_m, 256 }, .int8, s);
            defer own.drop(&aq_uq);
            var as_uq = try zeroArr(&[_]c_int{upq_m}, .float32, s);
            defer own.drop(&as_uq);
            var ir_uq = try zeroArr(&[_]c_int{ upq_m, hc }, .float32, s);
            defer own.drop(&ir_uq);
            var uq = try tnx.qwen4.hc.hcUpMixQuantOnlyPrefillFromH(aq_uq, as_uq, up_q, up_s, h_uq, norm_w, ir_uq, hc, hidden, upq_m, s);
            defer uq.deinit();
            ev_buf[ev_n] = own.take(&uq.xq).unwrap();
            ev_n += 1;
            ev_buf[ev_n] = own.take(&uq.xs).unwrap();
            ev_n += 1;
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
            ev_buf[ev_n] = own.take(&nq1.h_next).unwrap();
            ev_n += 1;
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
            ev_buf[ev_n] = own.take(&nq1.h_next).unwrap();
            ev_n += 1;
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
        .mixed = .{},
        .inj = .{},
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
    var pend: HcPending = .{};
    try std.testing.expect(pend.moe_shared.get().ctx == null);
    try std.testing.expect(pend.moe_sg.get().ctx == null);
    try std.testing.expect(pend.det5_yacc.get().ctx == null);
    try std.testing.expect(!pend.hasDet5Pending());
    try std.testing.expect(!pend.hasDeferredMoe());
    pend.deinit();
}
