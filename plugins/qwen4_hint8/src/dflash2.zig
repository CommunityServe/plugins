//! Standalone native DFlash2 block-parallel speculative drafter for Qwen4-35B-A3B.
//! Strictly opt-in via `MLX_SERVE_QWEN4_DFLASH2_PATH`: when unset or empty, loader returns `null` with 0 overhead.
//!
//! Architecture (`Qwen4-35B-A3B-Dflash2`):
//!   - 5 sliding-window GQA layers (`hidden=2048`, `q_heads=16`, `kv_heads=2`, `head_dim=128`, `intermediate=6144`,
//!     `sliding_window=2048`, `rms_norm_eps=1e-6`, `rope_theta=10000000`, `block_size=8`, `mask_token_id=248077`)
//!   - Captures 5 trunk target layers (`[19, 23, 27, 31, 35]`) tapped across the 4 HC residual streams via `TapMode`
//!   - `fc` (`[2048, 10240]`) + `hidden_norm` -> per-layer context K (q/k RMSNorm + RoPE) & V, cached up to 2048 tokens
//!   - Block forward (`[anchor, mask x 7]`, raw trunk `embed_w`) with bidirectional-in-block + causal-to-context GQA
//!     and `groupedDynConv` (`kernel_size=2`, `group_size=16`) wrapping attention and MLP sublayers
//!   - `candidate_selector` (`rank=256`, `top_k=16`) greedy/Viterbi decode over trunk `lm_head` / `q2_draft_head` -> 7 tokens.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const tnx = @import("turbonax");
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const hc = @import("hc.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const max_target_layers: usize = 16;
pub const max_block_size: usize = 32;
pub const default_target_layers = [_]u32{ 19, 23, 27, 31, 35 };

pub const TapMode = enum(u8) {
    mean = 1,
    sum = 2,
    s0 = 3,
    mixed = 4,
    attn_mix = 5,
    mlp_mix = 6,
};

var g_tap_mode_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1..6 = TapMode
var g_q4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(bf16 default), 2=on('1')
var g_bits_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 4|8|16
var g_q2_head_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_max_draft_flag: std.atomic.Value(u32) = .init(0); // 0=unset, else 1..max_block_size or 255=default
var g_q2_head_logged: std.atomic.Value(bool) = .init(false);
var g_viterbi_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(greedy default), 2=on('1')
var g_causal_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=config default, 2=force off('0'), 3=force on('1')
var g_layer_shift_flag: std.atomic.Value(i8) = .init(127); // 127=unset, clamped to -4..4
var g_no_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on('1')
var g_fused_conv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_attn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_qkv_rope_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_swiglu_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_tree_w_flag: std.atomic.Value(u32) = .init(255); // 255=unset, 0=off, 2..max_block_size
var g_tree_max_ch_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 1..8 (default 3)
var g_calib_slope_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_calib_decay_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_nax_attn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_ev_step_ms_bits: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset, else @bitCast(f32)
var g_ev_base_ms_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_ev_min_w_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 1..max_block_size (default 2)
var g_true_mass_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_ctx_kv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_prof_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_prof_round: std.atomic.Value(u32) = .init(0);
var g_attn_splits_flag: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=auto, >0=splits target

const Df2LayerProf = struct {
    norm_ns: u64 = 0,
    conv_ns: u64 = 0,
    qkv_ns: u64 = 0,
    rope_ns: u64 = 0,
    attn_ns: u64 = 0,
    o_ns: u64 = 0,
    fa_ns: u64 = 0,
    gu_ns: u64 = 0,
    swi_ns: u64 = 0,
    dn_ns: u64 = 0,
    fm_ns: u64 = 0,
};

fn df2ProfEnabled() bool {
    const cached = g_df2_prof_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("QWEN4_DF2_PROF")) |v| v[0] == '1' else false;
    g_df2_prof_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn df2NowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn df2Mark(arrs: []const Array, t_prev: *u64) u64 {
    for (arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_eval(a);
    }
    const now = df2NowNs();
    const dt = now - t_prev.*;
    t_prev.* = now;
    return dt;
}

pub fn configuredPath() ?[]const u8 {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_PATH") orelse return null;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (trimmed.len == 0) return null;
    return trimmed;
}

pub fn tapMode() TapMode {
    const cached = g_tap_mode_flag.load(.monotonic);
    if (cached != 0) return @fromBackingInt(@intCast(cached));
    const mode: TapMode = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_TAP")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(val, "mean")) break :blk .mean;
        if (std.ascii.eqlIgnoreCase(val, "sum")) break :blk .sum;
        if (std.ascii.eqlIgnoreCase(val, "s0") or std.ascii.eqlIgnoreCase(val, "stream0")) break :blk .s0;
        if (std.ascii.eqlIgnoreCase(val, "mixed") or std.ascii.eqlIgnoreCase(val, "mix")) break :blk .mixed;
        if (std.ascii.eqlIgnoreCase(val, "mlp_mix") or std.ascii.eqlIgnoreCase(val, "mlpmix")) break :blk .mlp_mix;
        break :blk .attn_mix;
    } else .attn_mix;
    g_tap_mode_flag.store(@backingInt(mode), .monotonic);
    return mode;
}

pub fn q4Enabled() bool {
    const cached = g_q4_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_Q4")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk val.len > 0 and val[0] == '1';
    } else false;
    g_q4_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn draftQuantBits() u32 {
    const cached = g_bits_flag.load(.monotonic);
    if (cached != 0) return cached;
    const bits: u32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_BITS")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.ascii.eqlIgnoreCase(val, "hint8") or std.ascii.eqlIgnoreCase(val, "h8") or std.ascii.eqlIgnoreCase(val, "nax")) break :blk 80;
        if (std.mem.eql(u8, val, "8")) break :blk 8;
        if (std.mem.eql(u8, val, "4")) break :blk 4;
        if (std.mem.eql(u8, val, "16")) break :blk 16;
        break :blk if (q4Enabled()) 4 else 16;
    } else (if (q4Enabled()) 4 else 16);
    g_bits_flag.store(bits, .monotonic);
    return bits;
}

pub fn q2HeadEnabled() bool {
    const cached = g_q2_head_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_Q2_HEAD")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk val.len > 0 and val[0] == '1';
    } else false;
    g_q2_head_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn maxDraftTokens(default_max: usize) usize {
    var cached = g_max_draft_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_MAX_DRAFT")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 0;
            if (parsed == 0) break :blk 255;
            break :blk @min(parsed, @as(u32, @intCast(max_block_size)));
        } else 255;
        g_max_draft_flag.store(cached, .monotonic);
    }
    if (cached == 255 or default_max == 0) return default_max;
    return @min(@as(usize, cached), default_max);
}

pub fn viterbiEnabled() bool {
    const cached = g_viterbi_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_VITERBI")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk val.len > 0 and val[0] == '1';
    } else false;
    g_viterbi_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn causalEnabled(cfg_causal: bool) bool {
    var cached = g_causal_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_CAUSAL")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (val.len > 0 and val[0] == '0') break :blk 2;
            if (val.len > 0 and val[0] == '1') break :blk 3;
            break :blk 1;
        } else 1;
        g_causal_flag.store(cached, .monotonic);
    }
    return switch (cached) {
        2 => false,
        3 => true,
        else => cfg_causal,
    };
}

pub fn layerShift() i32 {
    const cached = g_layer_shift_flag.load(.monotonic);
    if (cached != 127) return @as(i32, cached);
    const shift_val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_LAYER_SHIFT")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, val, 10) catch 1;
        break :blk std.math.clamp(parsed, -4, 4);
    } else 1;
    g_layer_shift_flag.store(@intCast(shift_val), .monotonic);
    return shift_val;
}

pub fn noSelectorEnabled() bool {
    const cached = g_no_sel_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_NO_SEL")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk val.len > 0 and val[0] == '1';
    } else false;
    g_no_sel_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn envFlagEnabled(cache: *std.atomic.Value(u8), env_name: [*:0]const u8) bool {
    const cached = cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv(env_name)) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk val.len > 0 and val[0] == '1';
    } else false;
    cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn fusedConvEnabled() bool {
    return envFlagEnabled(&g_fused_conv_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_CONV");
}

pub fn fusedAttnEnabled() bool {
    return envFlagEnabled(&g_fused_attn_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_ATTN");
}

pub fn fusedSelEnabled() bool {
    return envFlagEnabled(&g_fused_sel_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_SEL");
}

pub fn attnSplitsCfg() c_int {
    const cached = g_attn_splits_flag.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_ATTN_SPLITS")) |raw| blk: {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, trimmed, 10) catch 0;
        break :blk @max(@as(c_int, 0), parsed);
    } else 0;
    g_attn_splits_flag.store(val, .monotonic);
    return val;
}

pub fn fusedQkvRopeEnabled() bool {
    return envFlagEnabled(&g_fused_qkv_rope_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_QKV_ROPE");
}

pub fn fusedSwigluEnabled() bool {
    return envFlagEnabled(&g_fused_swiglu_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_SWIGLU");
}

pub fn treeWidth() usize {
    var cached = g_tree_w_flag.load(.monotonic);
    if (cached == 255) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 0;
            if (parsed < 2) break :blk 0;
            break :blk @min(parsed, @as(u32, @intCast(max_block_size)));
        } else 0;
        g_tree_w_flag.store(cached, .monotonic);
    }
    return @intCast(cached);
}

pub fn treeMaxChildren() usize {
    var cached = g_tree_max_ch_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_TREE_MAX_CH")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 3;
            break :blk std.math.clamp(parsed, 1, 8);
        } else 3;
        g_tree_max_ch_flag.store(cached, .monotonic);
    }
    return @intCast(cached);
}

fn envFloatClamped(cache: *std.atomic.Value(u32), env_name: [*:0]const u8, default_val: f32, min_val: f32, max_val: f32) f32 {
    const cached = cache.load(.monotonic);
    if (cached != 0) return @bitCast(cached);
    const val: f32 = if (std.c.getenv(env_name)) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseFloat(f32, s) catch default_val;
        if (!std.math.isFinite(parsed)) break :blk default_val;
        break :blk std.math.clamp(parsed, min_val, max_val);
    } else default_val;
    cache.store(@bitCast(val), .monotonic);
    return val;
}

pub fn calibSlope() f32 {
    return envFloatClamped(&g_calib_slope_bits, "MLX_SERVE_QWEN4_DFLASH2_CALIB_SLOPE", 1.0, 0.1, 2.0);
}

pub fn calibDecay() f32 {
    return envFloatClamped(&g_calib_decay_bits, "MLX_SERVE_QWEN4_DFLASH2_CALIB_DECAY", 1.0, 0.1, 1.2);
}

pub fn naxAttnEnabled() bool {
    return envFlagEnabled(&g_nax_attn_flag, "MLX_SERVE_QWEN4_DFLASH2_NAX_ATTN");
}

pub fn evStepMs() f32 {
    const cached = g_ev_step_ms_bits.load(.monotonic);
    if (cached != std.math.maxInt(u32)) return @bitCast(cached);
    const val: f32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_EV_STEP_MS")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseFloat(f32, s) catch 0.0;
        if (!std.math.isFinite(parsed)) break :blk 0.0;
        break :blk std.math.clamp(parsed, 0.0, 10.0);
    } else 0.0;
    g_ev_step_ms_bits.store(@bitCast(val), .monotonic);
    return val;
}

pub fn evBaseMs() f32 {
    return envFloatClamped(&g_ev_base_ms_bits, "MLX_SERVE_QWEN4_DFLASH2_EV_BASE_MS", 9.0, 1.0, 40.0);
}

pub fn evMinWidth() usize {
    var cached = g_ev_min_w_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_EV_MIN_W")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 2;
            break :blk std.math.clamp(parsed, 1, @as(u32, @intCast(max_block_size)));
        } else 2;
        g_ev_min_w_flag.store(cached, .monotonic);
    }
    return @intCast(cached);
}

pub fn trueMassEnabled() bool {
    return envFlagEnabled(&g_true_mass_flag, "MLX_SERVE_QWEN4_DFLASH2_TRUE_MASS");
}

pub fn fusedCtxKvEnabled() bool {
    return envFlagEnabled(&g_fused_ctx_kv_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_CTX_KV");
}

// ── Configuration ──

pub const Dflash2Config = struct {
    hidden_size: u32 = 2048,
    vocab_size: u32 = 248320,
    num_hidden_layers: u32 = 5,
    num_attention_heads: u32 = 16,
    num_key_value_heads: u32 = 2,
    head_dim: u32 = 128,
    intermediate_size: u32 = 6144,
    sliding_window: u32 = 2048,
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    target_layer_ids: [max_target_layers]u32 = blk: {
        var arr: [max_target_layers]u32 = @splat(0);
        for (default_target_layers, 0..) |lid, idx| arr[idx] = lid;
        break :blk arr;
    },
    num_target_layers: usize = default_target_layers.len,
    conv_kernel_size: u32 = 2,
    conv_group_size: u32 = 16,
    selector_rank: u32 = 256,
    selector_top_k: u32 = 16,
    rms_norm_eps: f32 = 1e-6,
    rope_theta: f32 = 10000000.0,
    rope_traditional: bool = false,
    is_causal: bool = false,
    output_multiplier: f32 = 1.0,
    logit_softcap: f32 = 0.0,

    pub fn targetLayers(self: *const Dflash2Config) []const u32 {
        return self.target_layer_ids[0..self.num_target_layers];
    }

    pub fn draftCount(self: *const Dflash2Config) usize {
        return @intCast(self.block_size -| 1);
    }

    pub fn parseFromJson(json_bytes: []const u8) !Dflash2Config {
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidDflash2Config;
        const root = parsed.value.object;
        const dc_obj: ?std.json.ObjectMap = if (root.get("dflash_config")) |dc_val|
            (if (dc_val == .object) dc_val.object else return error.InvalidDflash2Config)
        else
            null;

        var cfg: Dflash2Config = .{};
        if (root.get("hidden_size")) |v| if (v != .null) {
            cfg.hidden_size = try jsonU32(v);
        };
        if (root.get("vocab_size")) |v| if (v != .null) {
            cfg.vocab_size = try jsonU32(v);
        };
        if (root.get("num_hidden_layers")) |v| if (v != .null) {
            cfg.num_hidden_layers = try jsonU32(v);
        };
        if (root.get("num_attention_heads")) |v| if (v != .null) {
            cfg.num_attention_heads = try jsonU32(v);
        };
        if (root.get("num_key_value_heads")) |v| if (v != .null) {
            cfg.num_key_value_heads = try jsonU32(v);
        };
        if (root.get("head_dim")) |v| if (v != .null) {
            cfg.head_dim = try jsonU32(v);
        };
        if (root.get("intermediate_size")) |v| if (v != .null) {
            cfg.intermediate_size = try jsonU32(v);
        };
        if (root.get("sliding_window")) |v| if (v != .null) {
            cfg.sliding_window = try jsonU32(v);
        };
        if (root.get("rms_norm_eps")) |v| if (v != .null) {
            cfg.rms_norm_eps = try jsonF32(v);
        };
        if (root.get("rope_theta")) |v| if (v != .null) {
            cfg.rope_theta = try jsonF32(v);
        };
        if (root.get("rope_parameters")) |rp| if (rp == .object) {
            if (rp.object.get("rope_theta")) |v| if (v != .null) {
                cfg.rope_theta = try jsonF32(v);
            };
        };
        if (root.get("rope_is_neox_style")) |v| if (v == .bool) {
            cfg.rope_traditional = !v.bool;
        };
        if (root.get("is_causal")) |v| if (v == .bool) {
            cfg.is_causal = v.bool;
        };

        if (contractGet(dc_obj, root, "block_size")) |v| {
            cfg.block_size = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "mask_token_id")) |v| {
            cfg.mask_token_id = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "conv_kernel_size")) |v| {
            cfg.conv_kernel_size = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "conv_group_size")) |v| {
            cfg.conv_group_size = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "selector_rank")) |v| {
            cfg.selector_rank = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "selector_top_k")) |v| {
            cfg.selector_top_k = try jsonU32(v);
        }
        if (contractGet(dc_obj, root, "output_multiplier")) |v| {
            cfg.output_multiplier = try jsonF32(v);
        }
        if (contractGet(dc_obj, root, "final_logit_softcapping")) |v| {
            cfg.logit_softcap = try jsonF32(v);
        }
        if (contractGet(dc_obj, root, "target_layer_ids")) |tl| {
            if (tl != .array or tl.array.items.len == 0 or tl.array.items.len > max_target_layers) {
                return error.InvalidDflash2TargetLayers;
            }
            cfg.num_target_layers = tl.array.items.len;
            for (tl.array.items, 0..) |elem, idx| {
                cfg.target_layer_ids[idx] = try jsonU32(elem);
                if (idx > 0 and cfg.target_layer_ids[idx] <= cfg.target_layer_ids[idx - 1]) {
                    return error.InvalidDflash2TargetLayers;
                }
            }
        }

        if (cfg.block_size < 2 or cfg.block_size > max_block_size) return error.InvalidDflash2Config;
        if (cfg.hidden_size == 0 or cfg.num_hidden_layers == 0 or cfg.num_attention_heads == 0 or cfg.num_key_value_heads == 0 or cfg.head_dim == 0) {
            return error.InvalidDflash2Config;
        }
        if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) return error.InvalidDflash2Config;
        if (cfg.conv_group_size > 0 and cfg.hidden_size % cfg.conv_group_size != 0) return error.InvalidDflash2Config;
        if (cfg.sliding_window < cfg.block_size) return error.InvalidDflash2Config;
        if (cfg.output_multiplier == 0.0) return error.InvalidDflash2Config;

        return cfg;
    }
};

fn contractGet(dc_obj: ?std.json.ObjectMap, root: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    if (dc_obj) |dc| {
        if (dc.get(key)) |v| if (v != .null) return v;
    }
    if (root.get(key)) |v| if (v != .null) return v;
    return null;
}

fn jsonU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |iv| if (iv >= 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else error.InvalidDflash2Config,
        else => error.InvalidDflash2Config,
    };
}

fn jsonF32(v: std.json.Value) !f32 {
    const fv: f32 = switch (v) {
        .float => |x| @floatCast(x),
        .integer => |iv| @floatFromInt(iv),
        else => return error.InvalidDflash2Config,
    };
    if (!std.math.isFinite(fv)) return error.InvalidDflash2Config;
    return fv;
}

// ── Weights ──

pub const DynConv = struct {
    base_kernel: Array, // [2, ksize, hidden] BF16
    kernel_projection: LinearWeight, // [2 * ksize * groups, hidden]

    pub fn deinit(self: *DynConv) void {
        cmm.freeArr(&self.base_kernel);
        self.kernel_projection.deinit();
    }

    pub fn residentBytes(self: *const DynConv) u64 {
        return cmm.arrayNbytes(self.base_kernel) + self.kernel_projection.residentBytes();
    }
};

pub const CandidateSelector = struct {
    hidden_projection: LinearWeight, // [rank, hidden]
    predecessor_codebook: Array, // [vocab, rank] BF16
    successor_codebook: Array, // [vocab, rank] BF16

    pub fn deinit(self: *CandidateSelector) void {
        self.hidden_projection.deinit();
        cmm.freeArr(&self.predecessor_codebook);
        cmm.freeArr(&self.successor_codebook);
    }

    pub fn residentBytes(self: *const CandidateSelector) u64 {
        return self.hidden_projection.residentBytes() +
            cmm.arrayNbytes(self.predecessor_codebook) +
            cmm.arrayNbytes(self.successor_codebook);
    }
};

pub const Dflash2Layer = struct {
    input_layernorm: Array,
    post_attention_layernorm: Array,
    qkv_proj: LinearWeight,
    kv_proj: LinearWeight,
    o_proj: LinearWeight,
    q_norm: Array,
    k_norm: Array,
    attention_conv: ?DynConv = null,
    gate_up_proj: LinearWeight,
    mlp_down: LinearWeight,
    mlp_conv: ?DynConv = null,

    pub fn deinit(self: *Dflash2Layer) void {
        cmm.freeArr(&self.input_layernorm);
        cmm.freeArr(&self.post_attention_layernorm);
        self.qkv_proj.deinit();
        self.kv_proj.deinit();
        self.o_proj.deinit();
        cmm.freeArr(&self.q_norm);
        cmm.freeArr(&self.k_norm);
        if (self.attention_conv) |*ac| ac.deinit();
        self.gate_up_proj.deinit();
        self.mlp_down.deinit();
        if (self.mlp_conv) |*mc| mc.deinit();
    }

    pub fn residentBytes(self: *const Dflash2Layer) u64 {
        var bytes: u64 = 0;
        bytes += cmm.arrayNbytes(self.input_layernorm);
        bytes += cmm.arrayNbytes(self.post_attention_layernorm);
        bytes += self.qkv_proj.residentBytes();
        bytes += self.kv_proj.residentBytes();
        bytes += self.o_proj.residentBytes();
        bytes += cmm.arrayNbytes(self.q_norm);
        bytes += cmm.arrayNbytes(self.k_norm);
        if (self.attention_conv) |*ac| bytes += ac.residentBytes();
        bytes += self.gate_up_proj.residentBytes();
        bytes += self.mlp_down.residentBytes();
        if (self.mlp_conv) |*mc| bytes += mc.residentBytes();
        return bytes;
    }
};

pub const Dflash2Weights = struct {
    allocator: std.mem.Allocator,
    config: Dflash2Config,
    s: Stream,
    fc: LinearWeight,
    hidden_norm: Array,
    norm: Array,
    layers: []Dflash2Layer,
    selector: ?CandidateSelector = null,
    quant_bits: u32 = 16,

    pub fn loadFromEnv(allocator: std.mem.Allocator, s: Stream) !?Dflash2Weights {
        const path = configuredPath() orelse return null;
        return try loadFromDir(allocator, path, draftQuantBits(), s);
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, dir_path: []const u8, quant_bits: u32, s: Stream) !Dflash2Weights {
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.Dflash2DirNotFound;
        defer dir.close(io);

        const cfg_bytes = dir.readFileAlloc(io, "config.json", allocator, .limited(1 << 20)) catch return error.Dflash2ConfigNotFound;
        defer allocator.free(cfg_bytes);
        const cfg = try Dflash2Config.parseFromJson(cfg_bytes);

        var st_buf: [std.fs.max_path_bytes]u8 = undefined;
        const st_path = try std.fmt.bufPrint(&st_buf, "{s}/model.safetensors", .{dir_path});

        var arr_map = kit.weights.load.loadWeightsSingleFile(allocator, st_path) catch return error.Dflash2SafetensorsLoadFailed;
        defer arr_map.deinit();

        var eval_list: std.ArrayList(Array) = .empty;
        defer eval_list.deinit(allocator);

        var fc = try loadLinearWeight(&arr_map, &eval_list, allocator, "fc", quant_bits, s);
        errdefer fc.deinit();

        const hidden_norm = try loadBf16Tensor(&arr_map, &eval_list, allocator, "hidden_norm.weight", s);
        errdefer _ = mlx.mlx_array_free(hidden_norm);
        const final_norm = try loadBf16Tensor(&arr_map, &eval_list, allocator, "norm.weight", s);
        errdefer _ = mlx.mlx_array_free(final_norm);

        const layers = try allocator.alloc(Dflash2Layer, cfg.num_hidden_layers);
        errdefer allocator.free(layers);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*lw| lw.deinit();
        }

        var kb: [256]u8 = undefined;
        var kb2: [256]u8 = undefined;
        var kb3: [256]u8 = undefined;
        for (0..cfg.num_hidden_layers) |li| {
            const in_ln = try loadBf16Tensor(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.input_layernorm.weight", .{li}), s);
            errdefer _ = mlx.mlx_array_free(in_ln);
            const post_ln = try loadBf16Tensor(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.post_attention_layernorm.weight", .{li}), s);
            errdefer _ = mlx.mlx_array_free(post_ln);

            const q_p = try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_proj", .{li});
            const k_p = try std.fmt.bufPrint(&kb2, "layers.{d}.self_attn.k_proj", .{li});
            const v_p = try std.fmt.bufPrint(&kb3, "layers.{d}.self_attn.v_proj", .{li});
            var qkv_p = try loadFusedLinearWeight(&arr_map, &eval_list, allocator, &.{ q_p, k_p, v_p }, quant_bits, s);
            errdefer qkv_p.deinit();
            var kv_p = try loadFusedLinearWeight(&arr_map, &eval_list, allocator, &.{ k_p, v_p }, quant_bits, s);
            errdefer kv_p.deinit();
            var op = try loadLinearWeight(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.o_proj", .{li}), quant_bits, s);
            errdefer op.deinit();

            const qn = try loadBf16Tensor(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_norm.weight", .{li}), s);
            errdefer _ = mlx.mlx_array_free(qn);
            const kn = try loadBf16Tensor(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.self_attn.k_norm.weight", .{li}), s);
            errdefer _ = mlx.mlx_array_free(kn);

            const gp = try std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate_proj", .{li});
            const up_p = try std.fmt.bufPrint(&kb2, "layers.{d}.mlp.up_proj", .{li});
            var gu_p = try loadFusedLinearWeight(&arr_map, &eval_list, allocator, &.{ gp, up_p }, quant_bits, s);
            errdefer gu_p.deinit();
            var md = try loadLinearWeight(&arr_map, &eval_list, allocator, try std.fmt.bufPrint(&kb, "layers.{d}.mlp.down_proj", .{li}), quant_bits, s);
            errdefer md.deinit();

            var a_conv: ?DynConv = null;
            errdefer if (a_conv) |*ac| ac.deinit();
            var m_conv: ?DynConv = null;
            errdefer if (m_conv) |*mc| mc.deinit();
            if (cfg.conv_kernel_size > 0) {
                a_conv = try loadDynConv(&arr_map, &eval_list, allocator, li, "attention_conv", 16, s);
                m_conv = try loadDynConv(&arr_map, &eval_list, allocator, li, "mlp_conv", 16, s);
            }

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_ln,
                .qkv_proj = qkv_p,
                .kv_proj = kv_p,
                .o_proj = op,
                .q_norm = qn,
                .k_norm = kn,
                .attention_conv = a_conv,
                .gate_up_proj = gu_p,
                .mlp_down = md,
                .mlp_conv = m_conv,
            };
            built += 1;
        }

        var selector: ?CandidateSelector = null;
        errdefer if (selector) |*sel| sel.deinit();
        if (cfg.selector_rank > 0) {
            var hp = try loadLinearWeight(&arr_map, &eval_list, allocator, "candidate_selector.hidden_projection", 16, s);
            errdefer hp.deinit();
            const pred = try loadBf16TensorEither(&arr_map, &eval_list, allocator, "candidate_selector.predecessor_codebook", "candidate_selector.predecessor_codebook.weight", s);
            errdefer _ = mlx.mlx_array_free(pred);
            const succ = try loadBf16TensorEither(&arr_map, &eval_list, allocator, "candidate_selector.successor_codebook", "candidate_selector.successor_codebook.weight", s);
            errdefer _ = mlx.mlx_array_free(succ);

            const psh = mlx.getShape(pred);
            const ssh = mlx.getShape(succ);
            if (psh.len != 2 or ssh.len != 2 or psh[1] != @as(c_int, @intCast(cfg.selector_rank)) or ssh[1] != @as(c_int, @intCast(cfg.selector_rank))) {
                return error.InvalidDflash2Codebook;
            }
            selector = .{
                .hidden_projection = hp,
                .predecessor_codebook = pred,
                .successor_codebook = succ,
            };
        }

        if (eval_list.items.len > 0) {
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            for (eval_list.items) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
            try mlx.check(mlx.mlx_eval(ev));
        }
        _ = mlx.mlx_clear_cache();

        var out: Dflash2Weights = .{
            .allocator = allocator,
            .config = cfg,
            .s = s,
            .fc = fc,
            .hidden_norm = hidden_norm,
            .norm = final_norm,
            .layers = layers,
            .selector = selector,
            .quant_bits = quant_bits,
        };
        const q_label: []const u8 = switch (quant_bits) {
            80 => "HINT8-NAX",
            8 => "Q8-G64",
            4 => "Q4-G64",
            else => "BF16",
        };
        const mb = @as(f64, @floatFromInt(out.residentBytes())) / (1024.0 * 1024.0);
        log.info(
            "[qwen4_hint8] loaded DFlash2 drafter: layers={d}, hidden={d}, block={d}, max_draft={d}, targets={any}, quant={s}, q2_head={}, tap={s}, decode={s}, causal={}, shift={d}, no_sel={}, fused={d}/{d}/{d}/{d}/{d}, nax_attn={d}, tree_w={d}, calib={d:.2}/{d:.2}, ev={d:.2}/{d:.1}/{d}, tm={d}, fctx={d}, GPU={d:.1} MB\n",
            .{
                cfg.num_hidden_layers,
                cfg.hidden_size,
                cfg.block_size,
                maxDraftTokens(cfg.draftCount()),
                cfg.targetLayers(),
                q_label,
                q2HeadEnabled(),
                @tagName(tapMode()),
                if (viterbiEnabled()) "viterbi" else "greedy",
                causalEnabled(cfg.is_causal),
                layerShift(),
                noSelectorEnabled(),
                @intFromBool(fusedConvEnabled()),
                @intFromBool(fusedAttnEnabled()),
                @intFromBool(fusedSelEnabled()),
                @intFromBool(fusedQkvRopeEnabled()),
                @intFromBool(fusedSwigluEnabled()),
                @intFromBool(naxAttnEnabled()),
                treeWidth(),
                calibSlope(),
                calibDecay(),
                evStepMs(),
                evBaseMs(),
                evMinWidth(),
                @intFromBool(trueMassEnabled()),
                @intFromBool(fusedCtxKvEnabled()),
                mb,
            },
        );
        if (mlx.streamIsGpu(s)) {
            prewarmDflash2Psos(&cfg, if (out.selector) |*sel| sel else null, s) catch |e| {
                log.warn("[qwen4_hint8] DFlash2 PSO prewarm skipped: {s}\n", .{@errorName(e)});
            };
        }
        return out;
    }

    pub fn deinit(self: *Dflash2Weights) void {
        self.fc.deinit();
        cmm.freeArr(&self.hidden_norm);
        cmm.freeArr(&self.norm);
        for (self.layers) |*lw| lw.deinit();
        self.allocator.free(self.layers);
        if (self.selector) |*sel| sel.deinit();
    }

    pub fn residentBytes(self: *const Dflash2Weights) u64 {
        var bytes: u64 = self.fc.residentBytes() + cmm.arrayNbytes(self.hidden_norm) + cmm.arrayNbytes(self.norm);
        for (self.layers) |*lw| bytes += lw.residentBytes();
        if (self.selector) |*sel| bytes += sel.residentBytes();
        return bytes;
    }

    pub fn targetLayers(self: *const Dflash2Weights) []const u32 {
        return self.config.targetLayers();
    }

    pub fn validateTrunkLayers(self: *const Dflash2Weights, trunk_layers: usize) !void {
        const shift: i64 = @as(i64, layerShift());
        for (self.config.targetLayers()) |tid| {
            const shifted: i64 = @as(i64, tid) + shift;
            if (shifted < 0 or shifted >= @as(i64, @intCast(trunk_layers))) {
                return error.InvalidDflash2TargetLayer;
            }
        }
    }

    pub fn capturesLayer(self: *const Dflash2Weights, layer_idx: u32) ?usize {
        const shift: i64 = @as(i64, layerShift());
        for (self.config.targetLayers(), 0..) |tid, idx| {
            const shifted: i64 = @as(i64, tid) + shift;
            if (shifted >= 0 and @as(u32, @intCast(shifted)) == layer_idx) return idx;
        }
        return null;
    }

    pub fn draftCount(self: *const Dflash2Weights) usize {
        return self.config.draftCount();
    }
};

fn mapGet(map: *const kit.weights.load.Weights, key: []const u8) ?Array {
    const borrowed = map.get(key) orelse return null;
    if (borrowed.ctx == null) return null;
    return cmm.cloneArr(borrowed) catch null;
}

fn ensureBf16Contiguous(raw: Array, s: Stream) !Array {
    var bf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bf);
    if (mlx.mlx_array_dtype(raw) == .bfloat16) {
        try mlx.check(mlx.mlx_contiguous(&bf, raw, false, s));
    } else {
        var cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cast);
        try mlx.check(mlx.mlx_astype(&cast, raw, .bfloat16, s));
        try mlx.check(mlx.mlx_contiguous(&bf, cast, false, s));
    }
    return bf;
}

fn loadBf16Tensor(
    map: *const kit.weights.load.Weights,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    key: []const u8,
    s: Stream,
) !Array {
    const raw = mapGet(map, key) orelse {
        log.err("[qwen4_hint8/dflash2] missing tensor: {s}\n", .{key});
        return error.MissingDflash2Weight;
    };
    defer _ = mlx.mlx_array_free(raw);
    const out = try ensureBf16Contiguous(raw, s);
    errdefer _ = mlx.mlx_array_free(out);
    try eval_list.append(allocator, out);
    return out;
}

fn loadBf16TensorEither(
    map: *const kit.weights.load.Weights,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    key: []const u8,
    alt: []const u8,
    s: Stream,
) !Array {
    if (mapGet(map, key)) |raw| {
        defer _ = mlx.mlx_array_free(raw);
        const out = try ensureBf16Contiguous(raw, s);
        errdefer _ = mlx.mlx_array_free(out);
        try eval_list.append(allocator, out);
        return out;
    }
    return loadBf16Tensor(map, eval_list, allocator, alt, s);
}

fn quantizeOrTranspose(
    bf: Array,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    quant_bits: u32,
    s: Stream,
) !LinearWeight {
    const sh = mlx.getShape(bf);
    if (sh.len != 2) return error.InvalidDflash2WeightShape;

    if (quant_bits == 80 and mlx.streamIsGpu(s) and sh[0] >= 256 and @rem(sh[0], 64) == 0 and @rem(sh[1], 256) == 0) {
        if (tnx.hint8Format(@intCast(sh[1]))) |fmt| {
            var qw = try tnx.quantizeI8(bf, fmt, .w, s);
            errdefer qw.deinit();
            try eval_list.append(allocator, qw.q);
            try eval_list.append(allocator, qw.s);
            return .{ .hint8 = .{
                .q = qw.q,
                .s = qw.s,
                .fmt = fmt,
                .rows = @intCast(sh[0]),
                .cols = @intCast(sh[1]),
            } };
        }
    }

    if (quant_bits == 4 or quant_bits == 8) {
        const gs: u32 = if (@rem(sh[1], 64) == 0) 64 else if (@rem(sh[1], 32) == 0) 32 else 0;
        if (gs != 0) {
            var q4 = try h8l.quantizeBf16ToQ4(bf, quant_bits, gs, s);
            errdefer q4.deinit();
            try eval_list.append(allocator, q4.w);
            try eval_list.append(allocator, q4.scales);
            try eval_list.append(allocator, q4.biases);
            return .{ .q4 = q4 };
        }
    }

    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose(&wt, bf, s));
    var wt_c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(wt_c);
    try mlx.check(mlx.mlx_contiguous(&wt_c, wt, true, s));
    try eval_list.append(allocator, wt_c);
    return .{ .bf16 = wt_c };
}

fn loadLinearWeight(
    map: *const kit.weights.load.Weights,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    prefix: []const u8,
    quant_bits: u32,
    s: Stream,
) !LinearWeight {
    var kb: [320]u8 = undefined;
    const wkey = try std.fmt.bufPrint(&kb, "{s}.weight", .{prefix});
    const raw = mapGet(map, wkey) orelse {
        log.err("[qwen4_hint8/dflash2] missing linear weight: {s}\n", .{wkey});
        return error.MissingDflash2Weight;
    };
    defer _ = mlx.mlx_array_free(raw);

    const bf = try ensureBf16Contiguous(raw, s);
    defer _ = mlx.mlx_array_free(bf);
    return try quantizeOrTranspose(bf, eval_list, allocator, quant_bits, s);
}

fn loadFusedLinearWeight(
    map: *const kit.weights.load.Weights,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    prefixes: []const []const u8,
    quant_bits: u32,
    s: Stream,
) !LinearWeight {
    std.debug.assert(prefixes.len >= 2 and prefixes.len <= 4);
    var bfs: [4]Array = @splat(.{ .ctx = null });
    defer for (bfs[0..prefixes.len]) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    var kb: [320]u8 = undefined;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (prefixes, 0..) |prefix, idx| {
        const wkey = try std.fmt.bufPrint(&kb, "{s}.weight", .{prefix});
        const raw = mapGet(map, wkey) orelse {
            log.err("[qwen4_hint8/dflash2] missing linear weight: {s}\n", .{wkey});
            return error.MissingDflash2Weight;
        };
        defer _ = mlx.mlx_array_free(raw);
        bfs[idx] = try ensureBf16Contiguous(raw, s);
        const sh = mlx.getShape(bfs[idx]);
        if (sh.len != 2) return error.InvalidDflash2WeightShape;
        _ = mlx.mlx_vector_array_append_value(vec, bfs[idx]);
    }
    var cat_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat_bf);
    try mlx.check(mlx.mlx_concatenate_axis(&cat_bf, vec, 0, s));
    return try quantizeOrTranspose(cat_bf, eval_list, allocator, quant_bits, s);
}

fn loadDynConv(
    map: *const kit.weights.load.Weights,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    layer_idx: usize,
    comptime conv_name: []const u8,
    quant_bits: u32,
    s: Stream,
) !DynConv {
    var kb: [320]u8 = undefined;
    var ab: [320]u8 = undefined;
    const base_k = try std.fmt.bufPrint(&kb, "layers.{d}." ++ conv_name ++ ".base_kernel", .{layer_idx});
    const alt_k = try std.fmt.bufPrint(&ab, "layers.{d}." ++ conv_name ++ ".weight", .{layer_idx});
    const base = try loadBf16TensorEither(map, eval_list, allocator, base_k, alt_k, s);
    errdefer _ = mlx.mlx_array_free(base);

    const proj_k = try std.fmt.bufPrint(&kb, "layers.{d}." ++ conv_name ++ ".kernel_projection", .{layer_idx});
    var proj_wkey_buf: [320]u8 = undefined;
    const proj_wkey = try std.fmt.bufPrint(&proj_wkey_buf, "{s}.weight", .{proj_k});
    const proj_prefix = if (mapGet(map, proj_wkey)) |probe| blk: {
        _ = mlx.mlx_array_free(probe);
        break :blk proj_k;
    } else try std.fmt.bufPrint(&ab, "layers.{d}." ++ conv_name ++ ".gate_proj", .{layer_idx});

    const proj = try loadLinearWeight(map, eval_list, allocator, proj_prefix, quant_bits, s);
    return .{ .base_kernel = base, .kernel_projection = proj };
}

// ── Trunk Residual Stream Tap ──

/// Collapse Qwen4's 4-stream HC hidden state `[1, S, hc * hidden]` (or `[1, S, hidden]`) into `[1, S, hidden]`.
pub fn tapHidden(
    h_stream: Array,
    mixer: ?*const hc.HcWeights,
    ones_hidden: ?Array,
    mode: TapMode,
    c: *const cfg_mod.Config,
    s: Stream,
) !Array {
    const sh = mlx.getShape(h_stream);
    if (sh.len != 3) return error.InvalidDflash2TapShape;
    const batch = sh[0];
    const seq_len = sh[1];
    const width = sh[2];
    const hidden_i: c_int = @intCast(c.hidden_size);
    const hc_cnt: c_int = @intCast(c.hc_count);

    if (width == hidden_i) {
        return try cmm.cloneArr(h_stream);
    }
    if (width != hc_cnt * hidden_i) return error.InvalidDflash2TapShape;

    switch (mode) {
        .s0 => {
            var sl = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, h_stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, hidden_i }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            return sl;
        },
        .mean, .sum, .attn_mix, .mlp_mix => {
            var h4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h4);
            try mlx.check(mlx.mlx_reshape(&h4, h_stream, &[_]c_int{ batch, seq_len, hc_cnt, hidden_i }, 4, s));
            var reduced = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(reduced);
            if (mode == .sum) {
                try mlx.check(mlx.mlx_sum_axis(&reduced, h4, 2, false, s));
            } else {
                try mlx.check(mlx.mlx_mean_axis(&reduced, h4, 2, false, s));
            }
            return reduced;
        },
        .mixed => {
            if (mixer) |mx| {
                if (ones_hidden) |ones_h| {
                    var read = try hc.hcRead(c, mx, h_stream, ones_h, batch, seq_len, s);
                    defer read.deinit();
                    const mixed = read.mixed;
                    read.mixed = .{ .ctx = null };
                    return mixed;
                }
            }
            // Fallback to mean if mixer/ones_hidden are unavailable.
            return tapHidden(h_stream, null, null, .mean, c, s);
        },
    }
}

// ── Per-Slot Context KV Cache & State ──

pub const LayerKv = struct {
    k_buf: Array = .{ .ctx = null },
    v_buf: Array = .{ .ctx = null },

    pub fn reset(self: *LayerKv) void {
        cmm.freeArr(&self.k_buf);
        cmm.freeArr(&self.v_buf);
    }
};

pub const Dflash2State = struct {
    allocator: std.mem.Allocator,
    layers: []LayerKv,
    ctx_len: usize = 0, // active rows in rolling cache, always <= sliding_window
    head: usize = 0, // start row of active window in k_buf/v_buf
    cap: usize = 0, // allocated row capacity in k_buf/v_buf (circular ring once cap == sliding_window)
    base_pos: usize = 0, // absolute trunk position of active row 0
    sliding_window: usize = 2048,

    pub fn init(allocator: std.mem.Allocator, w: *const Dflash2Weights) !Dflash2State {
        const kv_layers = try allocator.alloc(LayerKv, w.layers.len);
        @memset(kv_layers, .{});
        return .{
            .allocator = allocator,
            .layers = kv_layers,
            .sliding_window = @intCast(w.config.sliding_window),
        };
    }

    pub fn reset(self: *Dflash2State) void {
        for (self.layers) |*lkv| lkv.reset();
        self.ctx_len = 0;
        self.head = 0;
        self.cap = 0;
        self.base_pos = 0;
    }

    pub fn deinit(self: *Dflash2State) void {
        self.reset();
        self.allocator.free(self.layers);
    }

    pub fn absLen(self: *const Dflash2State) usize {
        return self.base_pos + self.ctx_len;
    }

    pub fn truncate(self: *Dflash2State, keep_ctx_len: usize) void {
        if (keep_ctx_len < self.ctx_len) {
            self.ctx_len = keep_ctx_len;
            if (keep_ctx_len == 0) {
                self.head = 0;
                self.base_pos = 0;
            }
        }
    }

    pub fn appendEvalArrays(self: *const Dflash2State, vec: mlx.mlx_vector_array) void {
        for (self.layers) |*lkv| {
            if (lkv.k_buf.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, lkv.k_buf);
            if (lkv.v_buf.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, lkv.v_buf);
        }
    }

    fn layerView(self: *const Dflash2State, layer_idx: usize, skip: usize, s: Stream) !struct { k: Array, v: Array } {
        if (self.ctx_len <= skip or self.layers[layer_idx].k_buf.ctx == null or self.cap == 0) {
            return .{ .k = .{ .ctx = null }, .v = .{ .ctx = null } };
        }
        const lkv = &self.layers[layer_idx];
        const ksh = mlx.getShape(lkv.k_buf);
        const start_u: usize = (self.head + skip) % self.cap;
        const len_u: usize = self.ctx_len - skip;
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        if (start_u + len_u <= self.cap) {
            const lo: c_int = @intCast(start_u);
            const hi: c_int = @intCast(start_u + len_u);
            const start4 = [_]c_int{ 0, 0, lo, 0 };
            const stop4 = [_]c_int{ ksh[0], ksh[1], hi, ksh[3] };

            var kv = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(kv);
            try mlx.check(mlx.mlx_slice(&kv, lkv.k_buf, &start4, 4, &stop4, 4, &st4, 4, s));

            var vv = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(vv);
            try mlx.check(mlx.mlx_slice(&vv, lkv.v_buf, &start4, 4, &stop4, 4, &st4, 4, s));
            return .{ .k = kv, .v = vv };
        }

        const first_u: usize = self.cap - start_u;
        const second_u: usize = len_u - first_u;
        const s_lo: c_int = @intCast(start_u);
        const s_hi: c_int = @intCast(self.cap);
        const e_hi: c_int = @intCast(second_u);

        var k1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k1);
        try mlx.check(mlx.mlx_slice(&k1, lkv.k_buf, &[_]c_int{ 0, 0, s_lo, 0 }, 4, &[_]c_int{ ksh[0], ksh[1], s_hi, ksh[3] }, 4, &st4, 4, s));
        var k2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k2);
        try mlx.check(mlx.mlx_slice(&k2, lkv.k_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ksh[0], ksh[1], e_hi, ksh[3] }, 4, &st4, 4, s));
        var kv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(kv);
        {
            const k_pair = [_]Array{ k1, k2 };
            const k_vec = mlx.mlx_vector_array_new_data(&k_pair, 2);
            defer _ = mlx.mlx_vector_array_free(k_vec);
            try mlx.check(mlx.mlx_concatenate_axis(&kv, k_vec, 2, s));
        }

        var v1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v1);
        try mlx.check(mlx.mlx_slice(&v1, lkv.v_buf, &[_]c_int{ 0, 0, s_lo, 0 }, 4, &[_]c_int{ ksh[0], ksh[1], s_hi, ksh[3] }, 4, &st4, 4, s));
        var v2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v2);
        try mlx.check(mlx.mlx_slice(&v2, lkv.v_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ ksh[0], ksh[1], e_hi, ksh[3] }, 4, &st4, 4, s));
        var vv = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(vv);
        {
            const v_pair = [_]Array{ v1, v2 };
            const v_vec = mlx.mlx_vector_array_new_data(&v_pair, 2);
            defer _ = mlx.mlx_vector_array_free(v_vec);
            try mlx.check(mlx.mlx_concatenate_axis(&vv, v_vec, 2, s));
        }
        return .{ .k = kv, .v = vv };
    }

    /// Encode `captures` (`[1, S, hidden]` x `num_target_layers`) through `fc -> hidden_norm`,
    /// project per-layer K (with `k_norm` + RoPE at `first_pos`) and V, and append to the
    /// circular rolling slot KV cache keeping the newest `<= sliding_window` (2048) entries.
    pub fn appendContext(
        self: *Dflash2State,
        w: *const Dflash2Weights,
        captures: []const Array,
        first_pos: usize,
    ) !void {
        const cfg = &w.config;
        if (captures.len != cfg.num_target_layers or captures.len > max_target_layers or captures.len == 0) {
            return error.InvalidDflash2CaptureCount;
        }
        if (captures[0].ctx == null) return error.MissingDflash2Capture;
        const csh = mlx.getShape(captures[0]);
        if (csh.len != 3 or csh[1] <= 0) return error.InvalidDflash2CaptureShape;
        return self.appendContextWithFullLen(w, captures, first_pos, @intCast(csh[1]));
    }

    /// Same as `appendContext`, but `full_add_n` specifies the full trunk chunk length when `captures`
    /// were pre-trimmed to the trailing `min(full_add_n, sliding_window)` rows prior to `tapHidden`.
    pub fn appendContextWithFullLen(
        self: *Dflash2State,
        w: *const Dflash2Weights,
        captures: []const Array,
        first_pos: usize,
        full_add_n: usize,
    ) !void {
        const s = w.s;
        const cfg = &w.config;
        if (captures.len != cfg.num_target_layers) return error.InvalidDflash2CaptureCount;
        if (captures.len > max_target_layers) return error.InvalidDflash2CaptureCount;
        for (captures) |cap_arr| {
            if (cap_arr.ctx == null) return error.MissingDflash2Capture;
        }
        if (first_pos == 0 and self.ctx_len > 0) {
            self.reset();
        }
        if (self.ctx_len == 0) {
            self.base_pos = first_pos;
        } else if (first_pos != self.absLen()) {
            return error.Dflash2ContextDiscontinuity;
        }

        const csh = mlx.getShape(captures[0]);
        if (csh.len != 3 or csh[0] != 1 or csh[1] <= 0 or csh[2] != @as(c_int, @intCast(cfg.hidden_size)) or full_add_n == 0) {
            return error.InvalidDflash2CaptureShape;
        }
        const cap_n: usize = @intCast(csh[1]);
        const win = self.sliding_window;
        const full_trim_off: usize = if (full_add_n > win) full_add_n - win else 0;
        const write_n: usize = full_add_n - full_trim_off;
        if (cap_n != full_add_n and cap_n != write_n) {
            return error.InvalidDflash2CaptureShape;
        }
        for (captures) |cap_arr| {
            const sh = mlx.getShape(cap_arr);
            if (sh.len != 3 or sh[0] != 1 or sh[1] != csh[1] or sh[2] != csh[2]) {
                return error.InvalidDflash2CaptureShape;
            }
        }
        const trim_off: usize = if (cap_n == write_n) 0 else full_trim_off;
        const rope_first_pos: usize = first_pos + full_trim_off;

        var trimmed_caps: [max_target_layers]Array = @splat(.{ .ctx = null });
        defer for (trimmed_caps[0..captures.len]) |ta| {
            if (ta.ctx != null) _ = mlx.mlx_array_free(ta);
        };
        if (trim_off > 0) {
            const st3 = [_]c_int{ 1, 1, 1 };
            const t_lo: c_int = @intCast(trim_off);
            const t_hi: c_int = @intCast(cap_n);
            for (captures, 0..) |cap_arr, ci| {
                var sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, cap_arr, &[_]c_int{ 0, t_lo, 0 }, 3, &[_]c_int{ 1, t_hi, csh[2] }, 3, &st3, 3, s));
                trimmed_caps[ci] = sl;
            }
        }

        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            if (trim_off > 0) {
                for (trimmed_caps[0..captures.len]) |tc_arr| _ = mlx.mlx_vector_array_append_value(vec, tc_arr);
            } else {
                for (captures) |cap_arr| _ = mlx.mlx_vector_array_append_value(vec, cap_arr);
            }
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
        }
        const cat_bf = try toDtypeLike(cat, w.hidden_norm, s);
        defer _ = mlx.mlx_array_free(cat_bf);
        const projected = try h8l.matmul(cat_bf, &w.fc, null, s);
        defer _ = mlx.mlx_array_free(projected);
        const enc = try cmm.rmsNorm(projected, w.hidden_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(enc);

        const kv_h: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const dt = mlx.mlx_array_dtype(enc);
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        // Determine circular ring geometry once across all layers (max_cap = win, zero compaction).
        var next_cap = self.cap;
        var full_replace = false;
        var need_realloc = false;
        var next_head = self.head;
        var next_len = self.ctx_len;
        var next_base_pos = self.base_pos;
        var drop: usize = 0;

        if (write_n >= win) {
            full_replace = true;
            next_cap = win;
            next_head = 0;
            next_len = win;
            next_base_pos = rope_first_pos;
        } else {
            const total_len = self.ctx_len + write_n;
            drop = total_len -| win;
            const target_len = @min(win, total_len);
            if (self.cap < target_len) {
                var grown: usize = if (self.cap == 0) 256 else self.cap;
                while (grown < target_len and grown < win) {
                    grown = @min(win, grown * 2);
                }
                if (grown < target_len) grown = target_len;
                next_cap = grown;
                need_realloc = true;
                next_head = 0;
                next_len = target_len;
                next_base_pos = self.base_pos + drop;
            } else {
                next_head = (self.head + drop) % self.cap;
                next_len = target_len;
                next_base_pos = self.base_pos + drop;
            }
        }

        const staged = try self.allocator.alloc(LayerKv, w.layers.len);
        @memset(staged, LayerKv{});
        defer {
            for (staged) |*sl| {
                cmm.freeArr(&sl.k_buf);
                cmm.freeArr(&sl.v_buf);
            }
            self.allocator.free(staged);
        }

        const old_keep: usize = if (full_replace) 0 else self.ctx_len - drop;
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const use_fused_ctx_kv = fusedCtxKvEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        for (w.layers, 0..) |*lw, li| {
            const kv_proj_out = try h8l.matmul(enc, &lw.kv_proj, null, s);
            defer _ = mlx.mlx_array_free(kv_proj_out);
            var k_full: Array = .{ .ctx = null };
            defer cmm.freeArr(&k_full);
            var v_full: Array = .{ .ctx = null };
            defer cmm.freeArr(&v_full);
            const used_fused = use_fused_ctx_kv and lw.k_norm.ctx != null;
            if (used_fused) {
                const kv_fused = try dflashKvNormRopeFused(
                    kv_proj_out,
                    lw.k_norm,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    rope_first_pos,
                    cfg.rope_traditional,
                    s,
                );
                k_full = kv_fused.k;
                v_full = kv_fused.v;
            } else {
                const k_raw = try sliceLastAxis(kv_proj_out, 0, kv_dim, s);
                defer _ = mlx.mlx_array_free(k_raw);
                const v_raw = try sliceLastAxis(kv_proj_out, kv_dim, 2 * kv_dim, s);
                defer _ = mlx.mlx_array_free(v_raw);

                k_full = try normAndRopeHeads(
                    k_raw,
                    lw.k_norm,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    rope_first_pos,
                    true,
                    cfg.rope_traditional,
                    s,
                );
                v_full = try normAndRopeHeads(
                    v_raw,
                    null,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    0,
                    false,
                    false,
                    s,
                );
            }

            const lkv = &self.layers[li];
            if (full_replace) {
                if (used_fused) {
                    staged[li].k_buf = k_full;
                    staged[li].v_buf = v_full;
                    k_full = .{ .ctx = null };
                    v_full = .{ .ctx = null };
                } else {
                    const buf_shape = [_]c_int{ 1, kv_h, @intCast(next_cap), hd };
                    var nk = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk);
                    try mlx.check(mlx.mlx_zeros(&nk, &buf_shape, 4, dt, s));
                    var nv = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv);
                    try mlx.check(mlx.mlx_zeros(&nv, &buf_shape, 4, dt, s));
                    const w_c: c_int = @intCast(write_n);
                    var nk_fin = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk_fin);
                    try mlx.check(mlx.mlx_slice_update(&nk_fin, nk, k_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, w_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nk);
                    var nv_fin = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv_fin);
                    try mlx.check(mlx.mlx_slice_update(&nv_fin, nv, v_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, w_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nv);
                    staged[li].k_buf = nk_fin;
                    staged[li].v_buf = nv_fin;
                    nk_fin = .{ .ctx = null };
                    nv_fin = .{ .ctx = null };
                }
            } else if (need_realloc or lkv.k_buf.ctx == null) {
                const buf_shape = [_]c_int{ 1, kv_h, @intCast(next_cap), hd };
                var nk = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nk);
                try mlx.check(mlx.mlx_zeros(&nk, &buf_shape, 4, dt, s));
                var nv = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nv);
                try mlx.check(mlx.mlx_zeros(&nv, &buf_shape, 4, dt, s));

                if (old_keep > 0 and lkv.k_buf.ctx != null) {
                    const prev = try self.layerView(li, drop, s);
                    defer if (prev.k.ctx != null) {
                        _ = mlx.mlx_array_free(prev.k);
                    };
                    defer if (prev.v.ctx != null) {
                        _ = mlx.mlx_array_free(prev.v);
                    };
                    const keep_c: c_int = @intCast(old_keep);

                    var nk2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk2);
                    try mlx.check(mlx.mlx_slice_update(&nk2, nk, prev.k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, keep_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nk);
                    nk = nk2;
                    nk2 = .{ .ctx = null };

                    var nv2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv2);
                    try mlx.check(mlx.mlx_slice_update(&nv2, nv, prev.v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, keep_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nv);
                    nv = nv2;
                    nv2 = .{ .ctx = null };
                }

                const dst_lo: c_int = @intCast(old_keep);
                const dst_hi: c_int = @intCast(old_keep + write_n);
                var nk_fin = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nk_fin);
                try mlx.check(mlx.mlx_slice_update(&nk_fin, nk, k_full, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 1, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                cmm.freeArr(&nk);

                var nv_fin = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nv_fin);
                try mlx.check(mlx.mlx_slice_update(&nv_fin, nv, v_full, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 1, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                cmm.freeArr(&nv);

                staged[li].k_buf = nk_fin;
                staged[li].v_buf = nv_fin;
                nk_fin = .{ .ctx = null };
                nv_fin = .{ .ctx = null };
            } else {
                const write_start: usize = (self.head + self.ctx_len) % self.cap;
                if (write_start + write_n <= self.cap) {
                    const dst_lo: c_int = @intCast(write_start);
                    const dst_hi: c_int = @intCast(write_start + write_n);
                    var nk = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk);
                    try mlx.check(mlx.mlx_slice_update(&nk, lkv.k_buf, k_full, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 1, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                    var nv = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv);
                    try mlx.check(mlx.mlx_slice_update(&nv, lkv.v_buf, v_full, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 1, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                    staged[li].k_buf = nk;
                    staged[li].v_buf = nv;
                    nk = .{ .ctx = null };
                    nv = .{ .ctx = null };
                } else {
                    const first_u: usize = self.cap - write_start;
                    const first_c: c_int = @intCast(first_u);
                    const wn_c: c_int = @intCast(write_n);
                    const ws_c: c_int = @intCast(write_start);
                    const cap_c: c_int = @intCast(self.cap);
                    const sec_c: c_int = @intCast(write_n - first_u);

                    var k_p1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(k_p1);
                    try mlx.check(mlx.mlx_slice(&k_p1, k_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, first_c, hd }, 4, &st4, 4, s));
                    var k_p2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(k_p2);
                    try mlx.check(mlx.mlx_slice(&k_p2, k_full, &[_]c_int{ 0, 0, first_c, 0 }, 4, &[_]c_int{ 1, kv_h, wn_c, hd }, 4, &st4, 4, s));
                    var nk1 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk1);
                    try mlx.check(mlx.mlx_slice_update(&nk1, lkv.k_buf, k_p1, &[_]c_int{ 0, 0, ws_c, 0 }, 4, &[_]c_int{ 1, kv_h, cap_c, hd }, 4, &st4, 4, s));
                    var nk2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nk2);
                    try mlx.check(mlx.mlx_slice_update(&nk2, nk1, k_p2, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, sec_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nk1);

                    var v_p1 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(v_p1);
                    try mlx.check(mlx.mlx_slice(&v_p1, v_full, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, first_c, hd }, 4, &st4, 4, s));
                    var v_p2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(v_p2);
                    try mlx.check(mlx.mlx_slice(&v_p2, v_full, &[_]c_int{ 0, 0, first_c, 0 }, 4, &[_]c_int{ 1, kv_h, wn_c, hd }, 4, &st4, 4, s));
                    var nv1 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv1);
                    try mlx.check(mlx.mlx_slice_update(&nv1, lkv.v_buf, v_p1, &[_]c_int{ 0, 0, ws_c, 0 }, 4, &[_]c_int{ 1, kv_h, cap_c, hd }, 4, &st4, 4, s));
                    var nv2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nv2);
                    try mlx.check(mlx.mlx_slice_update(&nv2, nv1, v_p2, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, sec_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nv1);

                    staged[li].k_buf = nk2;
                    staged[li].v_buf = nv2;
                    nk2 = .{ .ctx = null };
                    nv2 = .{ .ctx = null };
                }
            }
        }

        for (w.layers, 0..) |_, li| {
            cmm.freeArr(&self.layers[li].k_buf);
            cmm.freeArr(&self.layers[li].v_buf);
            self.layers[li].k_buf = staged[li].k_buf;
            self.layers[li].v_buf = staged[li].v_buf;
            staged[li].k_buf = .{ .ctx = null };
            staged[li].v_buf = .{ .ctx = null };
        }
        self.cap = next_cap;
        self.head = next_head;
        self.ctx_len = next_len;
        self.base_pos = next_base_pos;
    }

    pub const TreeResult = struct {
        len: usize = 0,
        tokens: [max_block_size]u32 = @splat(0),
        parents: [max_block_size]i32 = @splat(-1),
        is_stop: [max_block_size]bool = @splat(false),
    };

    fn forwardDraftHidden(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        eff_drafts: usize,
        prof_l0: ?*Df2LayerProf,
        s: Stream,
    ) !Array {
        const cfg = &w.config;
        const is_causal = causalEnabled(cfg.is_causal);
        const q_len: u32 = if (is_causal) @intCast(1 + eff_drafts) else cfg.block_size;
        const bs: usize = @intCast(q_len);
        const q_len_c: c_int = @intCast(q_len);
        const eff_drafts_c: c_int = @intCast(eff_drafts);
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const q_dim: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const inter_c: c_int = @intCast(cfg.intermediate_size);
        const anchor_pos = self.absLen();
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const perm_back = [_]c_int{ 0, 2, 1, 3 };
        const none_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(none_mask);

        // 1. Raw trunk embedding lookup for `[anchor_token, mask_token x (q_len - 1)]`.
        var blk_ids: [max_block_size]i32 = undefined;
        blk_ids[0] = @intCast(anchor_token);
        for (1..bs) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);

        var x = blk_emb: {
            const ids_arr = mlx.mlx_array_new_data(blk_ids[0..bs].ptr, &[_]c_int{q_len_c}, 1, .int32);
            defer _ = mlx.mlx_array_free(ids_arr);
            var emb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb);
            try mlx.check(mlx.mlx_take_axis(&emb, embed_w, ids_arr, 0, s));
            var emb3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb3);
            try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, q_len_c, hidden_c }, 3, s));
            break :blk_emb try toDtypeLike(emb3, w.hidden_norm, s);
        };
        defer cmm.freeArr(&x);

        // Hoist sliding-window skip and attention mask once across all 5 draft layers.
        const use_fused_conv = fusedConvEnabled();
        const use_fused_qkv_rope = fusedQkvRopeEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const use_fused_swiglu = fusedSwigluEnabled() and mlx.streamIsGpu(s);
        const use_nax_attn = naxAttnEnabled() and
            mlx.streamIsGpu(s) and
            tnx.nax() and
            cfg.head_dim == 128 and
            q_len <= 16 and
            mlx.mlx_array_dtype(w.hidden_norm) == .bfloat16 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8;
        const use_fused_attn = use_nax_attn or (fusedAttnEnabled() and
            mlx.streamIsGpu(s) and
            q_len <= 8 and
            cfg.head_dim % 8 == 0 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8);
        const skip: usize = if (self.ctx_len > 0)
            @min(self.ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| self.base_pos)
        else
            0;
        const eff_ctx_len = self.ctx_len - skip;
        const hoisted_has_ctx = eff_ctx_len > 0 and self.layers[0].k_buf.ctx != null;
        const hoisted_ctx_start: usize = if (hoisted_has_ctx) (self.head + skip) % self.cap else 0;
        const hoisted_ctx_len: usize = if (hoisted_has_ctx) eff_ctx_len else 0;
        const hoisted_cap: c_int = @intCast(self.cap);
        const hoisted_hkv: c_int = @intCast(cfg.num_key_value_heads);
        const hoisted_splits_cfg: c_int = attnSplitsCfg();
        const hoisted_attn = if (use_fused_attn)
            computeAttnSplitsAndMeta(hoisted_ctx_start, hoisted_ctx_len, hoisted_cap, q_len_c, hoisted_hkv, cfg.sliding_window, hoisted_splits_cfg)
        else
            AttnMetaAndSplits{ .meta_arr = .{ .ctx = null }, .kps = 32, .splits = 1 };
        defer if (hoisted_attn.meta_arr.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_attn.meta_arr);
        };
        const mask_opt: ?Array = if (use_fused_attn)
            null
        else
            try buildBlockMask(self.base_pos + skip, eff_ctx_len, anchor_pos, q_len, cfg.sliding_window, is_causal, s);
        defer if (mask_opt) |m_arr| {
            _ = mlx.mlx_array_free(m_arr);
        };

        // 2. 5-layer DFlash2 transformer block forward.
        for (w.layers, 0..) |*lw, li| {
            const do_lp = (prof_l0 != null and li == 0);
            var lp_t: u64 = if (do_lp) df2NowNs() else 0;
            if (do_lp) {
                try mlx.check(mlx.mlx_array_eval(x));
                lp_t = df2NowNs();
            }
            const normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(normed);
            if (do_lp) prof_l0.?.norm_ns += df2Mark(&[_]Array{normed}, &lp_t);

            var attn_prep: ?ConvPrep = if (lw.attention_conv) |*cv| blk_ap: {
                if (use_fused_conv) {
                    if (try convPrepareV2(cv, normed, cfg.conv_kernel_size, cfg.conv_group_size, s)) |cp| {
                        break :blk_ap cp;
                    }
                }
                break :blk_ap try convPrepare(cv, normed, cfg.conv_kernel_size, cfg.conv_group_size, s);
            } else null;
            defer if (attn_prep) |*cp| {
                _ = mlx.mlx_array_free(cp.hidden);
                _ = mlx.mlx_array_free(cp.finish_dyn);
            };
            const attn_in = if (attn_prep) |*cp| cp.hidden else normed;
            if (do_lp and attn_prep != null) prof_l0.?.conv_ns += df2Mark(&[_]Array{ attn_in, attn_prep.?.finish_dyn }, &lp_t);

            const qkv = try h8l.matmul(attn_in, &lw.qkv_proj, null, s);
            defer _ = mlx.mlx_array_free(qkv);
            if (do_lp) prof_l0.?.qkv_ns += df2Mark(&[_]Array{qkv}, &lp_t);

            var q: Array = .{ .ctx = null };
            defer cmm.freeArr(&q);
            var bk: Array = .{ .ctx = null };
            defer cmm.freeArr(&bk);
            var bv: Array = .{ .ctx = null };
            defer cmm.freeArr(&bv);

            const can_fused_qkv = use_fused_qkv_rope and lw.q_norm.ctx != null and lw.k_norm.ctx != null;
            if (can_fused_qkv) {
                const qkv_heads = try dflashQkvNormRopeFused(
                    qkv,
                    lw.q_norm,
                    lw.k_norm,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    anchor_pos,
                    cfg.rope_traditional,
                    s,
                );
                q = qkv_heads.q;
                bk = qkv_heads.k;
                bv = qkv_heads.v;
            } else {
                const q_raw = try sliceLastAxis(qkv, 0, q_dim, s);
                defer _ = mlx.mlx_array_free(q_raw);
                const k_raw = try sliceLastAxis(qkv, q_dim, q_dim + kv_dim, s);
                defer _ = mlx.mlx_array_free(k_raw);
                const v_raw = try sliceLastAxis(qkv, q_dim + kv_dim, q_dim + 2 * kv_dim, s);
                defer _ = mlx.mlx_array_free(v_raw);

                q = try normAndRopeHeads(
                    q_raw,
                    lw.q_norm,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    anchor_pos,
                    true,
                    cfg.rope_traditional,
                    s,
                );
                bk = try normAndRopeHeads(
                    k_raw,
                    lw.k_norm,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    anchor_pos,
                    true,
                    cfg.rope_traditional,
                    s,
                );
                bv = try normAndRopeHeads(
                    v_raw,
                    null,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    cfg.rope_theta,
                    0,
                    false,
                    false,
                    s,
                );
            }
            if (do_lp) prof_l0.?.rope_ns += df2Mark(&[_]Array{ q, bk, bv }, &lp_t);

            var attn_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(attn_flat);
            if (use_fused_attn) {
                const has_ctx = eff_ctx_len > 0 and self.layers[li].k_buf.ctx != null;
                const ctx_k = if (has_ctx) self.layers[li].k_buf else bk;
                const ctx_v = if (has_ctx) self.layers[li].v_buf else bv;
                const use_nax_layer = use_nax_attn and mlx.mlx_array_dtype(q) == .bfloat16;
                const fused_flat = if (has_ctx == hoisted_has_ctx and hoisted_attn.meta_arr.ctx != null)
                    try dflashAttnWithMetaSplits(
                        q,
                        bk,
                        bv,
                        ctx_k,
                        ctx_v,
                        hoisted_attn.meta_arr,
                        hoisted_attn.splits,
                        is_causal,
                        use_nax_layer,
                        s,
                    )
                else if (use_nax_layer)
                    try dflashAttnNax(
                        q,
                        bk,
                        bv,
                        ctx_k,
                        ctx_v,
                        if (has_ctx) (self.head + skip) % self.cap else 0,
                        if (has_ctx) eff_ctx_len else 0,
                        cfg.sliding_window,
                        is_causal,
                        s,
                    )
                else
                    try dflashAttnFused(
                        q,
                        bk,
                        bv,
                        ctx_k,
                        ctx_v,
                        if (has_ctx) (self.head + skip) % self.cap else 0,
                        if (has_ctx) eff_ctx_len else 0,
                        cfg.sliding_window,
                        is_causal,
                        s,
                    );
                _ = mlx.mlx_array_free(attn_flat);
                attn_flat = fused_flat;
            } else {
                // Context KV (trimmed to sliding window) + ephemeral block KV.
                const ctx_view = try self.layerView(li, skip, s);
                defer if (ctx_view.k.ctx != null) {
                    _ = mlx.mlx_array_free(ctx_view.k);
                    _ = mlx.mlx_array_free(ctx_view.v);
                };

                var kv_k: Array = .{ .ctx = null };
                defer cmm.freeArr(&kv_k);
                var kv_v: Array = .{ .ctx = null };
                defer cmm.freeArr(&kv_v);

                if (eff_ctx_len == 0 or ctx_view.k.ctx == null) {
                    kv_k = try cmm.cloneArr(bk);
                    kv_v = try cmm.cloneArr(bv);
                } else {
                    const k_pair = [_]Array{ ctx_view.k, bk };
                    const k_vec = mlx.mlx_vector_array_new_data(&k_pair, 2);
                    defer _ = mlx.mlx_vector_array_free(k_vec);
                    kv_k = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&kv_k, k_vec, 2, s));

                    const v_pair = [_]Array{ ctx_view.v, bv };
                    const v_vec = mlx.mlx_vector_array_new_data(&v_pair, 2);
                    defer _ = mlx.mlx_vector_array_free(v_vec);
                    kv_v = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&kv_v, v_vec, 2, s));
                }

                var attn_out = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(attn_out);
                if (mask_opt) |m_arr| {
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m_arr, none_mask, false, s));
                } else if (is_causal) {
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "causal", none_mask, none_mask, false, s));
                } else {
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "", none_mask, none_mask, false, s));
                }

                var attn_t = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(attn_t);
                try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
                try mlx.check(mlx.mlx_reshape(&attn_flat, attn_t, &[_]c_int{ 1, q_len_c, q_dim }, 3, s));
            }
            if (do_lp) prof_l0.?.attn_ns += df2Mark(&[_]Array{attn_flat}, &lp_t);
            const o_out = try h8l.matmul(attn_flat, &lw.o_proj, null, s);
            defer _ = mlx.mlx_array_free(o_out);
            if (do_lp) prof_l0.?.o_ns += df2Mark(&[_]Array{o_out}, &lp_t);

            const h_mid = try applyFinishConvAndAdd(
                if (lw.attention_conv) |*cv| cv else null,
                o_out,
                if (attn_prep) |*cp| cp else null,
                x,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            _ = mlx.mlx_array_free(x);
            x = h_mid;
            if (do_lp) prof_l0.?.fa_ns += df2Mark(&[_]Array{x}, &lp_t);

            const ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(ff_normed);
            var mlp_prep: ?ConvPrep = if (lw.mlp_conv) |*cv| blk_mp: {
                if (use_fused_conv) {
                    if (try convPrepareV2(cv, ff_normed, cfg.conv_kernel_size, cfg.conv_group_size, s)) |cp| {
                        break :blk_mp cp;
                    }
                }
                break :blk_mp try convPrepare(cv, ff_normed, cfg.conv_kernel_size, cfg.conv_group_size, s);
            } else null;
            defer if (mlp_prep) |*cp| {
                _ = mlx.mlx_array_free(cp.hidden);
                _ = mlx.mlx_array_free(cp.finish_dyn);
            };
            const mlp_in = if (mlp_prep) |*cp| cp.hidden else ff_normed;
            if (do_lp) {
                if (mlp_prep) |*mp| {
                    prof_l0.?.norm_ns += df2Mark(&[_]Array{ mlp_in, mp.finish_dyn }, &lp_t);
                } else {
                    prof_l0.?.norm_ns += df2Mark(&[_]Array{mlp_in}, &lp_t);
                }
            }

            const gu = try h8l.matmul(mlp_in, &lw.gate_up_proj, null, s);
            defer _ = mlx.mlx_array_free(gu);
            if (do_lp) prof_l0.?.gu_ns += df2Mark(&[_]Array{gu}, &lp_t);
            const act = if (use_fused_swiglu)
                try dflashSwigluFused(gu, s)
            else blk_sw: {
                const gate = try sliceLastAxis(gu, 0, inter_c, s);
                defer _ = mlx.mlx_array_free(gate);
                const up = try sliceLastAxis(gu, inter_c, 2 * inter_c, s);
                defer _ = mlx.mlx_array_free(up);
                break :blk_sw try swiglu(gate, up, s);
            };
            defer _ = mlx.mlx_array_free(act);
            if (do_lp) prof_l0.?.swi_ns += df2Mark(&[_]Array{act}, &lp_t);
            const down = try h8l.matmul(act, &lw.mlp_down, null, s);
            defer _ = mlx.mlx_array_free(down);
            if (do_lp) prof_l0.?.dn_ns += df2Mark(&[_]Array{down}, &lp_t);

            const h_next = try applyFinishConvAndAdd(
                if (lw.mlp_conv) |*cv| cv else null,
                down,
                if (mlp_prep) |*cp| cp else null,
                x,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            _ = mlx.mlx_array_free(x);
            x = h_next;
            if (do_lp) prof_l0.?.fm_ns += df2Mark(&[_]Array{x}, &lp_t);
        }

        const blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(blk_hidden);

        // 3. Slice draft positions [1 .. 1 + eff_drafts) -> [1, eff_drafts, hidden].
        var draft_hidden = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(draft_hidden);
        try mlx.check(mlx.mlx_slice(&draft_hidden, blk_hidden, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, 1 + eff_drafts_c, hidden_c }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        return draft_hidden;
    }

    fn extractDraftTopK(
        cfg: *const Dflash2Config,
        draft_hidden: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        s: Stream,
    ) !struct { ids: Array, logprobs: Array, k: usize } {
        const sm_opt: ?Array = if (suppress_mask) |sm| (if (sm.ctx != null) sm else null) else null;
        if (q2HeadEnabled() and q2_draft_head != null and cfg.output_multiplier == 1.0 and cfg.logit_softcap == 0.0 and cfg.selector_top_k > 0 and cfg.selector_top_k <= 32) {
            if (h8l.topKQ2G64RerankHint8(
                draft_hidden,
                q2_draft_head.?,
                lm_head,
                @intCast(cfg.vocab_size),
                @intCast(cfg.selector_top_k),
                sm_opt,
                s,
            ) catch null) |tk| {
                if (!g_q2_head_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] DFlash2 engaged Q2-G64 top-32 + exact HINT8 rerank (m={d}, top_k={d})\n", .{ eff_drafts, cfg.selector_top_k });
                }
                return .{ .ids = tk.ids, .logprobs = tk.logprobs, .k = @intCast(cfg.selector_top_k) };
            }
        }

        const raw_logits = try h8l.matmul(draft_hidden, lm_head, null, s);
        defer _ = mlx.mlx_array_free(raw_logits);

        var xformed_logits = raw_logits;
        var xformed_owned = false;
        defer if (xformed_owned) {
            _ = mlx.mlx_array_free(xformed_logits);
        };
        if (cfg.output_multiplier != 1.0 or cfg.logit_softcap > 0.0) {
            xformed_logits = try applyLogitTransforms(raw_logits, cfg.output_multiplier, cfg.logit_softcap, s);
            xformed_owned = true;
        }

        var draft_logits = xformed_logits;
        var draft_logits_owned = false;
        defer if (draft_logits_owned) {
            _ = mlx.mlx_array_free(draft_logits);
        };
        if (sm_opt) |sm| {
            draft_logits = try applySuppressMask(xformed_logits, sm, cfg.vocab_size, s);
            draft_logits_owned = true;
        }

        var top = try computeTopKFromLogits(draft_logits, cfg.selector_top_k, s);
        if (trueMassEnabled()) {
            errdefer {
                _ = mlx.mlx_array_free(top.ids);
                _ = mlx.mlx_array_free(top.logprobs);
            }
            var lse_src = draft_logits;
            var lse_src_owned = false;
            defer if (lse_src_owned) {
                _ = mlx.mlx_array_free(lse_src);
            };
            if (mlx.mlx_array_dtype(draft_logits) != .float32) {
                var lse_cast = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(lse_cast);
                try mlx.check(mlx.mlx_astype(&lse_cast, draft_logits, .float32, s));
                lse_src = lse_cast;
                lse_src_owned = true;
            }
            var lse = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(lse);
            try mlx.check(mlx.mlx_logsumexp_axis(&lse, lse_src, -1, true, s));
            var lp = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(lp);
            try mlx.check(mlx.mlx_subtract(&lp, top.logprobs, lse, s));
            _ = mlx.mlx_array_free(top.logprobs);
            top.logprobs = lp;
        }
        return .{ .ids = top.ids, .logprobs = top.logprobs, .k = top.k };
    }

    /// Run 1 block-parallel draft forward for `[anchor_token, mask_token x (q_len-1)]`
    /// and decode up to `maxDraftTokens(block_size - 1)` draft token IDs into `out_tokens`.
    /// Does not mutate context KV cache (block K/V remain ephemeral).
    pub fn draftBlock(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        out_tokens: []u32,
    ) !usize {
        const s = w.s;
        const cfg = &w.config;
        const full_drafts = cfg.draftCount();
        const eff_drafts = maxDraftTokens(full_drafts);
        if (out_tokens.len < eff_drafts) return error.Dflash2OutputTooSmall;
        if (eff_drafts == 0) return 0;

        const draft_hidden = try self.forwardDraftHidden(w, anchor_token, embed_w, eff_drafts, null, s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        // 4. Head projection + candidate selector (or direct greedy argmax if no selector / disabled).
        if (w.selector == null or noSelectorEnabled()) {
            const picks = try greedyDraftNoSelector(draft_hidden, cfg.vocab_size, lm_head, q2_draft_head, suppress_mask, s);
            defer _ = mlx.mlx_array_free(picks);
            try mlx.check(mlx.mlx_array_eval(picks));
            const ptr = mlx.mlx_array_data_int32(picks) orelse return error.MlxArrayDataNull;
            for (0..eff_drafts) |di| out_tokens[di] = @intCast(ptr[di]);
            return eff_drafts;
        }

        const sel = &w.selector.?;
        const tk = try extractDraftTopK(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        try selectDraftTokensFromTopK(
            w.allocator,
            sel,
            eff_drafts,
            tk.k,
            tk.ids,
            tk.logprobs,
            draft_hidden,
            anchor_token,
            viterbiEnabled(),
            out_tokens[0..eff_drafts],
            s,
        );
        return eff_drafts;
    }

    /// Run 1 block-parallel draft forward and construct a best-first selector tree
    /// of up to `tree_w` nodes (`anchor_token` at node 0 + up to `tree_w - 1` draft nodes).
    pub fn draftTreeBlock(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        stops: []const u32,
        max_depth: usize,
        tree_w: usize,
        max_children: usize,
    ) !TreeResult {
        const s = w.s;
        const cfg = &w.config;
        const target_w: usize = @min(@max(tree_w, 1), max_block_size);
        const eff_drafts: usize = @min(@min(maxDraftTokens(cfg.draftCount()), max_depth), target_w -| 1);
        if (eff_drafts == 0 or target_w <= 1) {
            var res: TreeResult = .{ .len = 1 };
            res.tokens[0] = anchor_token;
            res.parents[0] = -1;
            return res;
        }

        const do_prof = df2ProfEnabled() and (self.ctx_len >= 1000) and (g_df2_prof_round.fetchAdd(1, .monotonic) == 49);
        var l0_prof: Df2LayerProf = .{};
        var t_p: u64 = if (do_prof) df2NowNs() else 0;
        const t_tot0: u64 = t_p;

        const draft_hidden = try self.forwardDraftHidden(w, anchor_token, embed_w, eff_drafts, if (do_prof) &l0_prof else null, s);
        defer _ = mlx.mlx_array_free(draft_hidden);
        const fwd_ns: u64 = if (do_prof) df2Mark(&[_]Array{draft_hidden}, &t_p) else 0;

        if (w.selector == null or noSelectorEnabled()) {
            const picks = try greedyDraftNoSelector(draft_hidden, cfg.vocab_size, lm_head, q2_draft_head, suppress_mask, s);
            defer _ = mlx.mlx_array_free(picks);
            try mlx.check(mlx.mlx_array_eval(picks));
            const ptr = mlx.mlx_array_data_int32(picks) orelse return error.MlxArrayDataNull;
            var res: TreeResult = .{ .len = 1 };
            res.tokens[0] = anchor_token;
            res.parents[0] = -1;
            for (0..eff_drafts) |di| {
                const tok: u32 = @intCast(ptr[di]);
                const idx = res.len;
                res.tokens[idx] = tok;
                res.parents[idx] = @intCast(idx - 1);
                res.is_stop[idx] = (std.mem.indexOfScalar(u32, stops, tok) != null);
                res.len += 1;
                if (res.is_stop[idx]) break;
            }
            return res;
        }

        const sel = &w.selector.?;
        const tk = try extractDraftTopK(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        const topk_ns: u64 = if (do_prof) df2Mark(&[_]Array{ tk.ids, tk.logprobs }, &t_p) else 0;

        const hp = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp);
        const hp_ns: u64 = if (do_prof) df2Mark(&[_]Array{hp}, &t_p) else 0;

        var cands_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cands_flat);
        try mlx.check(mlx.mlx_reshape(&cands_flat, tk.ids, &[_]c_int{@intCast(eff_drafts * tk.k)}, 1, s));

        var unary_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(unary_flat);
        try mlx.check(mlx.mlx_reshape(&unary_flat, tk.logprobs, &[_]c_int{@intCast(eff_drafts * tk.k)}, 1, s));

        const probs = try dflashEdgesProbsFusedWithMass(
            cands_flat,
            unary_flat,
            hp,
            sel.predecessor_codebook,
            sel.successor_codebook,
            anchor_token,
            eff_drafts,
            tk.k,
            trueMassEnabled(),
            s,
        );
        defer _ = mlx.mlx_array_free(probs);

        {
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);
            _ = mlx.mlx_vector_array_append_value(eval_vec, cands_flat);
            _ = mlx.mlx_vector_array_append_value(eval_vec, probs);
            try mlx.check(mlx.mlx_eval(eval_vec));
        }
        const edges_ns: u64 = if (do_prof) blk_ed: {
            const now = df2NowNs();
            const dt = now - t_p;
            t_p = now;
            break :blk_ed dt;
        } else 0;

        const cptr = mlx.mlx_array_data_int32(cands_flat) orelse return error.MlxArrayDataNull;
        const pptr = mlx.mlx_array_data_float32(probs) orelse return error.MlxArrayDataNull;
        const tree_out = buildBestFirstTreeEv(
            anchor_token,
            cptr[0 .. eff_drafts * tk.k],
            pptr[0 .. eff_drafts * tk.k * tk.k],
            eff_drafts,
            tk.k,
            target_w,
            max_children,
            stops,
            calibSlope(),
            calibDecay(),
            evStepMs(),
            evBaseMs(),
            evMinWidth(),
        );
        if (do_prof) {
            const t_end = df2NowNs();
            const tree_cpu_ns = t_end - t_p;
            const tot_ns = t_end - t_tot0;
            const ms_f = struct {
                fn toMs(ns: u64) f64 {
                    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
                }
            }.toMs;
            log.info(
                "[df2_prof] round=50 eff_drafts={d} ctx_len={d} | fwd={d:.2}ms (L0: norm={d:.3} conv={d:.3} qkv={d:.3} rope={d:.3} attn={d:.3} o={d:.3} fa={d:.3} gu={d:.3} swi={d:.3} dn={d:.3} fm={d:.3}) topk={d:.2}ms hp={d:.2}ms edges={d:.2}ms tree_cpu={d:.3}ms | tot={d:.2}ms\n",
                .{
                    eff_drafts,
                    self.ctx_len,
                    ms_f(fwd_ns),
                    ms_f(l0_prof.norm_ns),
                    ms_f(l0_prof.conv_ns),
                    ms_f(l0_prof.qkv_ns),
                    ms_f(l0_prof.rope_ns),
                    ms_f(l0_prof.attn_ns),
                    ms_f(l0_prof.o_ns),
                    ms_f(l0_prof.fa_ns),
                    ms_f(l0_prof.gu_ns),
                    ms_f(l0_prof.swi_ns),
                    ms_f(l0_prof.dn_ns),
                    ms_f(l0_prof.fm_ns),
                    ms_f(topk_ns),
                    ms_f(hp_ns),
                    ms_f(edges_ns),
                    ms_f(tree_cpu_ns),
                    ms_f(tot_ns),
                },
            );
        }
        return tree_out;
    }

    fn applyConvPrepBatch(
        conv: ?*const DynConv,
        normed: Array, // [1, B * q_len, hidden]
        block_len: c_int,
        b_cnt: usize,
        ksize: u32,
        group_size: u32,
        use_fused: bool,
        s: Stream,
    ) !?ConvPrep {
        const cv = conv orelse return null;
        if (use_fused) {
            if (try convPrepareV2Batch(cv, normed, ksize, group_size, block_len, s)) |cp| {
                return cp;
            }
        }
        var h_parts: [16]Array = @splat(.{ .ctx = null });
        var f_parts: [16]Array = @splat(.{ .ctx = null });
        defer for (0..b_cnt) |bi| {
            cmm.freeArr(&h_parts[bi]);
            cmm.freeArr(&f_parts[bi]);
        };
        const sh = mlx.getShape(normed);
        const h_dim = sh[2];
        const st3 = [_]c_int{ 1, 1, 1 };
        for (0..b_cnt) |bi| {
            const beg: c_int = @intCast(bi * @as(usize, @intCast(block_len)));
            var sub_n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sub_n);
            try mlx.check(mlx.mlx_slice(&sub_n, normed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + block_len, h_dim }, 3, &st3, 3, s));
            const cp = try convPrepare(cv, sub_n, ksize, group_size, s);
            h_parts[bi] = cp.hidden;
            f_parts[bi] = cp.finish_dyn;
        }
        const hv = mlx.mlx_vector_array_new_data(&h_parts, b_cnt);
        defer _ = mlx.mlx_vector_array_free(hv);
        var h_cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&h_cat, hv, 1, s));

        const fv = mlx.mlx_vector_array_new_data(&f_parts, b_cnt);
        defer _ = mlx.mlx_vector_array_free(fv);
        var f_cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(f_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&f_cat, fv, 1, s));
        return .{ .hidden = h_cat, .finish_dyn = f_cat };
    }

    fn applyFinishConvAndAddBatch(
        cv_opt: ?*const DynConv,
        sub_out: Array, // [1, B * q_len, hidden]
        prep_opt: ?*const ConvPrep,
        x_in: Array, // [1, B * q_len, hidden]
        block_len: c_int,
        b_cnt: usize,
        ksize: u32,
        group_size: u32,
        use_fused: bool,
        s: Stream,
    ) !Array {
        if (cv_opt) |cv| {
            const f_dyn = prep_opt.?.finish_dyn;
            const dsh = mlx.getShape(f_dyn);
            if (use_fused and dsh.len == 3) {
                if (try convFinishAddV2Batch(cv, sub_out, f_dyn, x_in, ksize, group_size, block_len, s)) |fused| {
                    return fused;
                }
            }
            const h_dim = mlx.getShape(sub_out)[2];
            const st3 = [_]c_int{ 1, 1, 1 };
            const st4 = [_]c_int{ 1, 1, 1, 1 };
            var fin_parts: [16]Array = @splat(.{ .ctx = null });
            defer for (0..b_cnt) |bi| cmm.freeArr(&fin_parts[bi]);
            if (dsh.len == 3) {
                const groups = @divExact(h_dim, @as(c_int, @intCast(group_size)));
                var dyn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dyn);
                try mlx.check(mlx.mlx_reshape(&dyn, f_dyn, &[_]c_int{ 1, dsh[1], 2, @intCast(ksize), groups }, 5, s));
                var cut = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cut);
                try mlx.check(mlx.mlx_slice(&cut, dyn, &[_]c_int{ 0, 0, 1, 0, 0 }, 5, &[_]c_int{ 1, dsh[1], 2, @intCast(ksize), groups }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
                var f4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(f4);
                try mlx.check(mlx.mlx_reshape(&f4, cut, &[_]c_int{ 1, dsh[1], @intCast(ksize), groups }, 4, s));
                for (0..b_cnt) |bi| {
                    const beg: c_int = @intCast(bi * @as(usize, @intCast(block_len)));
                    var s_sub = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(s_sub);
                    try mlx.check(mlx.mlx_slice(&s_sub, sub_out, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + block_len, h_dim }, 3, &st3, 3, s));
                    var f4_sub = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(f4_sub);
                    try mlx.check(mlx.mlx_slice(&f4_sub, f4, &[_]c_int{ 0, beg, 0, 0 }, 4, &[_]c_int{ 1, beg + block_len, @intCast(ksize), groups }, 4, &st4, 4, s));
                    fin_parts[bi] = try convFinish(cv, s_sub, f4_sub, group_size, s);
                }
            } else {
                const groups = dsh[3];
                for (0..b_cnt) |bi| {
                    const beg: c_int = @intCast(bi * @as(usize, @intCast(block_len)));
                    var s_sub = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(s_sub);
                    try mlx.check(mlx.mlx_slice(&s_sub, sub_out, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + block_len, h_dim }, 3, &st3, 3, s));
                    var f4_sub = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(f4_sub);
                    try mlx.check(mlx.mlx_slice(&f4_sub, f_dyn, &[_]c_int{ 0, beg, 0, 0 }, 4, &[_]c_int{ 1, beg + block_len, @intCast(ksize), groups }, 4, &st4, 4, s));
                    fin_parts[bi] = try convFinish(cv, s_sub, f4_sub, group_size, s);
                }
            }
            const vec = mlx.mlx_vector_array_new_data(&fin_parts, b_cnt);
            defer _ = mlx.mlx_vector_array_free(vec);
            var fin_cat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fin_cat);
            try mlx.check(mlx.mlx_concatenate_axis(&fin_cat, vec, 1, s));
            var sum = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, x_in, fin_cat, s));
            return sum;
        }
        var sum = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, x_in, sub_out, s));
        return sum;
    }

    pub fn forwardDraftHiddenBatch(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        eff_drafts: usize,
        s: Stream,
    ) !Array {
        const b_cnt = states.len;
        if (b_cnt == 0 or b_cnt > 16 or anchor_tokens.len != b_cnt) return error.InvalidDflash2Batch;
        const cfg = &w.config;
        const is_causal = causalEnabled(cfg.is_causal);
        const q_len: u32 = if (is_causal) @intCast(1 + eff_drafts) else cfg.block_size;
        const bs: usize = @intCast(q_len);
        const q_len_c: c_int = @intCast(q_len);
        const eff_drafts_c: c_int = @intCast(eff_drafts);
        const b_c: c_int = @intCast(b_cnt);
        const tot_q_c: c_int = b_c * q_len_c;
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const q_dim: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const inter_c: c_int = @intCast(cfg.intermediate_size);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
        const perm_back = [_]c_int{ 0, 2, 1, 3 };
        const st3 = [_]c_int{ 1, 1, 1 };
        const none_mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(none_mask);

        var blk_ids: [16 * max_block_size]i32 = undefined;
        for (0..b_cnt) |bi| {
            const base_i = bi * bs;
            blk_ids[base_i] = @intCast(anchor_tokens[bi]);
            for (1..bs) |qi| blk_ids[base_i + qi] = @intCast(cfg.mask_token_id);
        }

        var x = blk_emb: {
            const ids_arr = mlx.mlx_array_new_data(blk_ids[0 .. b_cnt * bs].ptr, &[_]c_int{tot_q_c}, 1, .int32);
            defer _ = mlx.mlx_array_free(ids_arr);
            var emb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb);
            try mlx.check(mlx.mlx_take_axis(&emb, embed_w, ids_arr, 0, s));
            var emb3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb3);
            try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, tot_q_c, hidden_c }, 3, s));
            break :blk_emb try toDtypeLike(emb3, w.hidden_norm, s);
        };
        defer cmm.freeArr(&x);

        const use_fused_conv = fusedConvEnabled();
        const use_fused_qkv_rope = fusedQkvRopeEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const use_fused_swiglu = fusedSwigluEnabled() and mlx.streamIsGpu(s);
        const use_nax_attn = naxAttnEnabled() and
            mlx.streamIsGpu(s) and
            tnx.nax() and
            cfg.head_dim == 128 and
            q_len <= 16 and
            mlx.mlx_array_dtype(w.hidden_norm) == .bfloat16 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8;
        const use_fused_attn = use_nax_attn or (fusedAttnEnabled() and
            mlx.streamIsGpu(s) and
            q_len <= 8 and
            cfg.head_dim % 8 == 0 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8);

        var anchor_pos_b: [16]usize = @splat(0);
        var skip_b: [16]usize = @splat(0);
        var eff_ctx_b: [16]usize = @splat(0);
        var hoisted_has_ctx: [16]bool = @splat(false);
        var hoisted_attn: [16]AttnMetaAndSplits = @splat(.{ .meta_arr = .{ .ctx = null }, .kps = 32, .splits = 1 });
        defer for (0..b_cnt) |bi| {
            if (hoisted_attn[bi].meta_arr.ctx != null) _ = mlx.mlx_array_free(hoisted_attn[bi].meta_arr);
        };
        var mask_opts: [16]?Array = @splat(null);
        defer for (0..b_cnt) |bi| {
            if (mask_opts[bi]) |ma| _ = mlx.mlx_array_free(ma);
        };

        const hoisted_hkv: c_int = @intCast(cfg.num_key_value_heads);
        const hoisted_splits_cfg: c_int = attnSplitsCfg();
        for (0..b_cnt) |bi| {
            const st = states[bi];
            const ap = st.absLen();
            anchor_pos_b[bi] = ap;
            const sk: usize = if (st.ctx_len > 0)
                @min(st.ctx_len, (ap -| (cfg.sliding_window - 1)) -| st.base_pos)
            else
                0;
            skip_b[bi] = sk;
            const ectx = st.ctx_len - sk;
            eff_ctx_b[bi] = ectx;
            const has_c = ectx > 0 and st.layers[0].k_buf.ctx != null;
            hoisted_has_ctx[bi] = has_c;
            const h_cs: usize = if (has_c) (st.head + sk) % st.cap else 0;
            const h_cl: usize = if (has_c) ectx else 0;
            if (use_fused_attn) {
                hoisted_attn[bi] = computeAttnSplitsAndMeta(h_cs, h_cl, @intCast(st.cap), q_len_c, hoisted_hkv, cfg.sliding_window, hoisted_splits_cfg);
            } else {
                mask_opts[bi] = try buildBlockMask(st.base_pos + sk, ectx, ap, q_len, cfg.sliding_window, is_causal, s);
            }
        }

        const qkv_total_dim = q_dim + 2 * kv_dim;
        for (w.layers, 0..) |*lw, li| {
            const normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(normed);

            var attn_prep = try applyConvPrepBatch(
                if (lw.attention_conv) |*cv| cv else null,
                normed,
                q_len_c,
                b_cnt,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            defer if (attn_prep) |*cp| {
                _ = mlx.mlx_array_free(cp.hidden);
                _ = mlx.mlx_array_free(cp.finish_dyn);
            };
            const attn_in = if (attn_prep) |*cp| cp.hidden else normed;

            const qkv = try h8l.matmul(attn_in, &lw.qkv_proj, null, s);
            defer _ = mlx.mlx_array_free(qkv);

            var lane_attns: [16]Array = @splat(.{ .ctx = null });
            defer for (0..b_cnt) |bi| cmm.freeArr(&lane_attns[bi]);

            const can_fused_qkv = use_fused_qkv_rope and lw.q_norm.ctx != null and lw.k_norm.ctx != null;
            for (0..b_cnt) |bi| {
                const st = states[bi];
                const beg = @as(c_int, @intCast(bi)) * q_len_c;
                var qkv_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qkv_b);
                try mlx.check(mlx.mlx_slice(&qkv_b, qkv, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + q_len_c, qkv_total_dim }, 3, &st3, 3, s));

                var q: Array = .{ .ctx = null };
                defer cmm.freeArr(&q);
                var bk: Array = .{ .ctx = null };
                defer cmm.freeArr(&bk);
                var bv: Array = .{ .ctx = null };
                defer cmm.freeArr(&bv);

                if (can_fused_qkv) {
                    const qkv_heads = try dflashQkvNormRopeFused(
                        qkv_b,
                        lw.q_norm,
                        lw.k_norm,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                        cfg.rope_theta,
                        anchor_pos_b[bi],
                        cfg.rope_traditional,
                        s,
                    );
                    q = qkv_heads.q;
                    bk = qkv_heads.k;
                    bv = qkv_heads.v;
                } else {
                    const q_raw = try sliceLastAxis(qkv_b, 0, q_dim, s);
                    defer _ = mlx.mlx_array_free(q_raw);
                    const k_raw = try sliceLastAxis(qkv_b, q_dim, q_dim + kv_dim, s);
                    defer _ = mlx.mlx_array_free(k_raw);
                    const v_raw = try sliceLastAxis(qkv_b, q_dim + kv_dim, qkv_total_dim, s);
                    defer _ = mlx.mlx_array_free(v_raw);

                    q = try normAndRopeHeads(q_raw, lw.q_norm, cfg.num_attention_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos_b[bi], true, cfg.rope_traditional, s);
                    bk = try normAndRopeHeads(k_raw, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, anchor_pos_b[bi], true, cfg.rope_traditional, s);
                    bv = try normAndRopeHeads(v_raw, null, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, 0, false, false, s);
                }

                if (use_fused_attn) {
                    const has_ctx = eff_ctx_b[bi] > 0 and st.layers[li].k_buf.ctx != null;
                    const ctx_k = if (has_ctx) st.layers[li].k_buf else bk;
                    const ctx_v = if (has_ctx) st.layers[li].v_buf else bv;
                    const use_nax_layer = use_nax_attn and mlx.mlx_array_dtype(q) == .bfloat16;
                    lane_attns[bi] = if (has_ctx == hoisted_has_ctx[bi] and hoisted_attn[bi].meta_arr.ctx != null)
                        try dflashAttnWithMetaSplits(q, bk, bv, ctx_k, ctx_v, hoisted_attn[bi].meta_arr, hoisted_attn[bi].splits, is_causal, use_nax_layer, s)
                    else if (use_nax_layer)
                        try dflashAttnNax(q, bk, bv, ctx_k, ctx_v, if (has_ctx) (st.head + skip_b[bi]) % st.cap else 0, if (has_ctx) eff_ctx_b[bi] else 0, cfg.sliding_window, is_causal, s)
                    else
                        try dflashAttnFused(q, bk, bv, ctx_k, ctx_v, if (has_ctx) (st.head + skip_b[bi]) % st.cap else 0, if (has_ctx) eff_ctx_b[bi] else 0, cfg.sliding_window, is_causal, s);
                } else {
                    const ctx_view = try st.layerView(li, skip_b[bi], s);
                    defer if (ctx_view.k.ctx != null) {
                        _ = mlx.mlx_array_free(ctx_view.k);
                        _ = mlx.mlx_array_free(ctx_view.v);
                    };

                    var kv_k: Array = .{ .ctx = null };
                    defer cmm.freeArr(&kv_k);
                    var kv_v: Array = .{ .ctx = null };
                    defer cmm.freeArr(&kv_v);

                    if (eff_ctx_b[bi] == 0 or ctx_view.k.ctx == null) {
                        kv_k = try cmm.cloneArr(bk);
                        kv_v = try cmm.cloneArr(bv);
                    } else {
                        const k_pair = [_]Array{ ctx_view.k, bk };
                        const k_vec = mlx.mlx_vector_array_new_data(&k_pair, 2);
                        defer _ = mlx.mlx_vector_array_free(k_vec);
                        kv_k = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_concatenate_axis(&kv_k, k_vec, 2, s));

                        const v_pair = [_]Array{ ctx_view.v, bv };
                        const v_vec = mlx.mlx_vector_array_new_data(&v_pair, 2);
                        defer _ = mlx.mlx_vector_array_free(v_vec);
                        kv_v = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_concatenate_axis(&kv_v, v_vec, 2, s));
                    }

                    var attn_out = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(attn_out);
                    if (mask_opts[bi]) |m_arr| {
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "array", m_arr, none_mask, false, s));
                    } else if (is_causal) {
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "causal", none_mask, none_mask, false, s));
                    } else {
                        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q, kv_k, kv_v, attn_scale, "", none_mask, none_mask, false, s));
                    }

                    var attn_t = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(attn_t);
                    try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, s));
                    lane_attns[bi] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_reshape(&lane_attns[bi], attn_t, &[_]c_int{ 1, q_len_c, q_dim }, 3, s));
                }
            }

            const attn_flat = blk_cat: {
                if (b_cnt == 1) {
                    const out = lane_attns[0];
                    lane_attns[0] = .{ .ctx = null };
                    break :blk_cat out;
                }
                const vec = mlx.mlx_vector_array_new_data(&lane_attns, b_cnt);
                defer _ = mlx.mlx_vector_array_free(vec);
                var cat = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
                break :blk_cat cat;
            };
            defer _ = mlx.mlx_array_free(attn_flat);

            const o_out = try h8l.matmul(attn_flat, &lw.o_proj, null, s);
            defer _ = mlx.mlx_array_free(o_out);
            const h_mid = try applyFinishConvAndAddBatch(
                if (lw.attention_conv) |*cv| cv else null,
                o_out,
                if (attn_prep) |*cp| cp else null,
                x,
                q_len_c,
                b_cnt,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            _ = mlx.mlx_array_free(x);
            x = h_mid;

            const ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(ff_normed);
            var mlp_prep = try applyConvPrepBatch(
                if (lw.mlp_conv) |*cv| cv else null,
                ff_normed,
                q_len_c,
                b_cnt,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            defer if (mlp_prep) |*cp| {
                _ = mlx.mlx_array_free(cp.hidden);
                _ = mlx.mlx_array_free(cp.finish_dyn);
            };
            const mlp_in = if (mlp_prep) |*cp| cp.hidden else ff_normed;

            const gu = try h8l.matmul(mlp_in, &lw.gate_up_proj, null, s);
            defer _ = mlx.mlx_array_free(gu);
            const act = if (use_fused_swiglu)
                try dflashSwigluFused(gu, s)
            else blk_sw: {
                const gate = try sliceLastAxis(gu, 0, inter_c, s);
                defer _ = mlx.mlx_array_free(gate);
                const up = try sliceLastAxis(gu, inter_c, 2 * inter_c, s);
                defer _ = mlx.mlx_array_free(up);
                break :blk_sw try swiglu(gate, up, s);
            };
            defer _ = mlx.mlx_array_free(act);
            const down = try h8l.matmul(act, &lw.mlp_down, null, s);
            defer _ = mlx.mlx_array_free(down);

            const h_next = try applyFinishConvAndAddBatch(
                if (lw.mlp_conv) |*cv| cv else null,
                down,
                if (mlp_prep) |*cp| cp else null,
                x,
                q_len_c,
                b_cnt,
                cfg.conv_kernel_size,
                cfg.conv_group_size,
                use_fused_conv,
                s,
            );
            _ = mlx.mlx_array_free(x);
            x = h_next;
        }

        const blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(blk_hidden);
        var blk_bqh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_bqh);
        try mlx.check(mlx.mlx_reshape(&blk_bqh, blk_hidden, &[_]c_int{ b_c, q_len_c, hidden_c }, 3, s));
        var draft_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(draft_b);
        try mlx.check(mlx.mlx_slice(&draft_b, blk_bqh, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ b_c, 1 + eff_drafts_c, hidden_c }, 3, &st3, 3, s));
        var draft_hidden = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(draft_hidden);
        try mlx.check(mlx.mlx_reshape(&draft_hidden, draft_b, &[_]c_int{ 1, b_c * eff_drafts_c, hidden_c }, 3, s));
        return draft_hidden;
    }

    fn greedyDraftNoSelectorBatch(
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        vocab: u32,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        s: Stream,
    ) !Array {
        const m_tot = mlx.getShape(draft_hidden)[1];
        const max_m = tnx.hint8_gemv.max_m;
        if (m_tot <= max_m) {
            return greedyDraftNoSelector(draft_hidden, vocab, lm_head, q2_draft_head, suppress_mask, s);
        }
        const h_dim = mlx.getShape(draft_hidden)[2];
        var parts: [16]Array = @splat(.{ .ctx = null });
        var n_parts: usize = 0;
        defer for (0..n_parts) |pi| cmm.freeArr(&parts[pi]);
        const st3 = [_]c_int{ 1, 1, 1 };
        var beg: c_int = 0;
        while (beg < m_tot) {
            const end = @min(beg + max_m, m_tot);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, h_dim }, 3, &st3, 3, s));
            parts[n_parts] = try greedyDraftNoSelector(sl, vocab, lm_head, q2_draft_head, suppress_mask, s);
            n_parts += 1;
            beg = end;
        }
        const vec = mlx.mlx_vector_array_new_data(&parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
        return cat;
    }

    fn extractDraftTopKBatch(
        cfg: *const Dflash2Config,
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        s: Stream,
    ) !struct { ids: Array, logprobs: Array, k: usize } {
        const m_tot = mlx.getShape(draft_hidden)[1];
        const max_m = tnx.hint8_gemv.max_m;
        if (m_tot <= max_m) {
            const tk0 = try extractDraftTopK(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, s);
            return .{ .ids = tk0.ids, .logprobs = tk0.logprobs, .k = tk0.k };
        }
        const h_dim = mlx.getShape(draft_hidden)[2];
        var id_parts: [16]Array = @splat(.{ .ctx = null });
        var lp_parts: [16]Array = @splat(.{ .ctx = null });
        var n_parts: usize = 0;
        defer for (0..n_parts) |pi| {
            cmm.freeArr(&id_parts[pi]);
            cmm.freeArr(&lp_parts[pi]);
        };
        const st3 = [_]c_int{ 1, 1, 1 };
        var k_out: usize = 0;
        var beg: c_int = 0;
        while (beg < m_tot) {
            const end = @min(beg + max_m, m_tot);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, h_dim }, 3, &st3, 3, s));
            const tk = try extractDraftTopK(cfg, sl, lm_head, q2_draft_head, suppress_mask, eff_drafts, s);
            const t_sh = mlx.getShape(tk.ids);
            if (t_sh.len == 2) {
                var id3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(id3);
                try mlx.check(mlx.mlx_reshape(&id3, tk.ids, &[_]c_int{ 1, t_sh[0], t_sh[1] }, 3, s));
                _ = mlx.mlx_array_free(tk.ids);
                id_parts[n_parts] = id3;

                var lp3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(lp3);
                try mlx.check(mlx.mlx_reshape(&lp3, tk.logprobs, &[_]c_int{ 1, t_sh[0], t_sh[1] }, 3, s));
                _ = mlx.mlx_array_free(tk.logprobs);
                lp_parts[n_parts] = lp3;
            } else {
                id_parts[n_parts] = tk.ids;
                lp_parts[n_parts] = tk.logprobs;
            }
            k_out = tk.k;
            n_parts += 1;
            beg = end;
        }
        const iv = mlx.mlx_vector_array_new_data(&id_parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ids_cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&ids_cat, iv, 1, s));

        const lv = mlx.mlx_vector_array_new_data(&lp_parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(lv);
        var lps_cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(lps_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&lps_cat, lv, 1, s));
        return .{ .ids = ids_cat, .logprobs = lps_cat, .k = k_out };
    }

    /// Run 1 batched block-parallel draft forward across `states[0..B]`
    /// and decode up to `min(maxDraftTokens(block_size - 1), max_drafts)` draft tokens per lane.
    pub fn draftBlockBatch(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        max_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
    ) !void {
        const b_cnt = states.len;
        if (b_cnt == 0 or b_cnt > 16 or anchor_tokens.len != b_cnt or suppress_masks.len != b_cnt or out_tokens.len < b_cnt or out_lens.len < b_cnt) {
            return error.InvalidDflash2Batch;
        }
        const s = w.s;
        const cfg = &w.config;
        const eff_drafts = @min(maxDraftTokens(cfg.draftCount()), max_drafts);
        if (eff_drafts == 0) {
            for (0..b_cnt) |bi| out_lens[bi] = 0;
            return;
        }
        const eff_c: c_int = @intCast(eff_drafts);
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const st3 = [_]c_int{ 1, 1, 1 };

        const draft_hidden = try forwardDraftHiddenBatch(states, w, anchor_tokens, embed_w, eff_drafts, s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        var shared_sm = true;
        const sm0: ?*anyopaque = if (suppress_masks[0]) |sm| sm.ctx else null;
        for (suppress_masks[1..b_cnt]) |sm_opt| {
            const ctx_i: ?*anyopaque = if (sm_opt) |sm| sm.ctx else null;
            if (ctx_i != sm0) {
                shared_sm = false;
                break;
            }
        }

        if (w.selector == null or noSelectorEnabled()) {
            if (shared_sm) {
                const picks = try greedyDraftNoSelectorBatch(draft_hidden, cfg.vocab_size, lm_head, q2_draft_head, suppress_masks[0], s);
                defer _ = mlx.mlx_array_free(picks);
                try mlx.check(mlx.mlx_array_eval(picks));
                const ptr = mlx.mlx_array_data_int32(picks) orelse return error.MlxArrayDataNull;
                for (0..b_cnt) |bi| {
                    for (0..eff_drafts) |di| out_tokens[bi][di] = @intCast(ptr[bi * eff_drafts + di]);
                    out_lens[bi] = eff_drafts;
                }
                return;
            }
            var pick_arrs: [16]Array = @splat(.{ .ctx = null });
            defer for (0..b_cnt) |bi| cmm.freeArr(&pick_arrs[bi]);
            for (0..b_cnt) |bi| {
                const beg: c_int = @intCast(bi * eff_drafts);
                var dh_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dh_b);
                try mlx.check(mlx.mlx_slice(&dh_b, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, hidden_c }, 3, &st3, 3, s));
                pick_arrs[bi] = try greedyDraftNoSelector(dh_b, cfg.vocab_size, lm_head, q2_draft_head, suppress_masks[bi], s);
            }
            const pv = mlx.mlx_vector_array_new_data(&pick_arrs, b_cnt);
            defer _ = mlx.mlx_vector_array_free(pv);
            try mlx.check(mlx.mlx_eval(pv));
            for (0..b_cnt) |bi| {
                const ptr = mlx.mlx_array_data_int32(pick_arrs[bi]) orelse return error.MlxArrayDataNull;
                for (0..eff_drafts) |di| out_tokens[bi][di] = @intCast(ptr[di]);
                out_lens[bi] = eff_drafts;
            }
            return;
        }

        const sel = &w.selector.?;
        const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp_all);
        const rank: c_int = mlx.getShape(hp_all)[2];

        var tk_ids_all: Array = .{ .ctx = null };
        var tk_lps_all: Array = .{ .ctx = null };
        var tk_k: usize = 0;
        defer {
            cmm.freeArr(&tk_ids_all);
            cmm.freeArr(&tk_lps_all);
        }
        var lane_tk_ids: [16]Array = @splat(.{ .ctx = null });
        var lane_tk_lps: [16]Array = @splat(.{ .ctx = null });
        defer for (0..b_cnt) |bi| {
            cmm.freeArr(&lane_tk_ids[bi]);
            cmm.freeArr(&lane_tk_lps[bi]);
        };

        if (shared_sm) {
            const tk = try extractDraftTopKBatch(cfg, draft_hidden, lm_head, q2_draft_head, suppress_masks[0], eff_drafts, s);
            tk_ids_all = tk.ids;
            tk_lps_all = tk.logprobs;
            tk_k = tk.k;
        } else {
            for (0..b_cnt) |bi| {
                const beg: c_int = @intCast(bi * eff_drafts);
                var dh_b = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dh_b);
                try mlx.check(mlx.mlx_slice(&dh_b, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, hidden_c }, 3, &st3, 3, s));
                const tk = try extractDraftTopK(cfg, dh_b, lm_head, q2_draft_head, suppress_masks[bi], eff_drafts, s);
                lane_tk_ids[bi] = tk.ids;
                lane_tk_lps[bi] = tk.logprobs;
                tk_k = tk.k;
            }
        }
        const k_c: c_int = @intCast(tk_k);
        const b_c: c_int = @intCast(b_cnt);

        const use_fused_sel = !viterbiEnabled() and fusedSelEnabled() and mlx.streamIsGpu(s);
        var picks_b: [16]Array = @splat(.{ .ctx = null });
        defer for (0..b_cnt) |bi| cmm.freeArr(&picks_b[bi]);

        for (0..b_cnt) |bi| {
            const beg: c_int = @intCast(bi * eff_drafts);
            var hp_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hp_b);
            try mlx.check(mlx.mlx_slice(&hp_b, hp_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, rank }, 3, &st3, 3, s));

            var cands_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cands_flat);
            var unary_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(unary_flat);

            if (shared_sm) {
                const ids_nd = mlx.mlx_array_ndim(tk_ids_all);
                var ids_3 = tk_ids_all;
                var lps_3 = tk_lps_all;
                var own_3 = false;
                defer if (own_3) {
                    _ = mlx.mlx_array_free(ids_3);
                    _ = mlx.mlx_array_free(lps_3);
                };
                if (ids_nd == 2) {
                    var ids_tmp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(ids_tmp);
                    try mlx.check(mlx.mlx_reshape(&ids_tmp, tk_ids_all, &[_]c_int{ 1, b_c * eff_c, k_c }, 3, s));
                    var lps_tmp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(lps_tmp);
                    try mlx.check(mlx.mlx_reshape(&lps_tmp, tk_lps_all, &[_]c_int{ 1, b_c * eff_c, k_c }, 3, s));
                    ids_3 = ids_tmp;
                    lps_3 = lps_tmp;
                    own_3 = true;
                }
                var ids_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ids_sl);
                try mlx.check(mlx.mlx_slice(&ids_sl, ids_3, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, k_c }, 3, &st3, 3, s));
                var lps_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(lps_sl);
                try mlx.check(mlx.mlx_slice(&lps_sl, lps_3, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, k_c }, 3, &st3, 3, s));
                try mlx.check(mlx.mlx_reshape(&cands_flat, ids_sl, &[_]c_int{@intCast(eff_drafts * tk_k)}, 1, s));
                try mlx.check(mlx.mlx_reshape(&unary_flat, lps_sl, &[_]c_int{@intCast(eff_drafts * tk_k)}, 1, s));
            } else {
                try mlx.check(mlx.mlx_reshape(&cands_flat, lane_tk_ids[bi], &[_]c_int{@intCast(eff_drafts * tk_k)}, 1, s));
                try mlx.check(mlx.mlx_reshape(&unary_flat, lane_tk_lps[bi], &[_]c_int{@intCast(eff_drafts * tk_k)}, 1, s));
            }

            if (use_fused_sel) {
                picks_b[bi] = try greedySelectFusedArray(cands_flat, unary_flat, hp_b, sel.predecessor_codebook, sel.successor_codebook, anchor_tokens[bi], eff_drafts, tk_k, s);
            } else {
                try selectDraftTokensFromTopKOps(w.allocator, sel, eff_drafts, tk_k, cands_flat, unary_flat, hp_b, anchor_tokens[bi], viterbiEnabled(), out_tokens[bi][0..eff_drafts], s);
                out_lens[bi] = eff_drafts;
            }
        }

        if (use_fused_sel) {
            const pv = mlx.mlx_vector_array_new_data(&picks_b, b_cnt);
            defer _ = mlx.mlx_vector_array_free(pv);
            try mlx.check(mlx.mlx_eval(pv));
            for (0..b_cnt) |bi| {
                const ptr = mlx.mlx_array_data_int32(picks_b[bi]) orelse return error.MlxArrayDataNull;
                for (0..eff_drafts) |di| out_tokens[bi][di] = @intCast(ptr[di]);
                out_lens[bi] = eff_drafts;
            }
        }
    }
};

// ── Attention, RoPE, Mask, MLP Helpers ──

fn toDtypeLike(x: Array, like: Array, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const dt = mlx.mlx_array_dtype(like);
    if (mlx.mlx_array_dtype(x) == dt) {
        try mlx.check(mlx.mlx_array_set(&out, x));
    } else {
        try mlx.check(mlx.mlx_astype(&out, x, dt, s));
    }
    return out;
}

fn swiglu(gate: Array, up: Array, s: Stream) !Array {
    const act = try cmm.silu(gate, s);
    defer _ = mlx.mlx_array_free(act);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, act, up, s));
    return out;
}

pub fn sliceLastAxis(x: Array, lo: c_int, hi: c_int, s: Stream) !Array {
    const sh = mlx.getShape(x);
    std.debug.assert(sh.len == 3);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &[_]c_int{ 0, 0, lo }, 3, &[_]c_int{ sh[0], sh[1], hi }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return out;
}

pub fn normAndRopeHeads(
    proj: Array,
    norm_w_opt: ?Array,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    theta: f32,
    rope_offset: usize,
    apply_rope: bool,
    rope_traditional: bool,
    s: Stream,
) !Array {
    const psh = mlx.getShape(proj);
    const hs = [_]c_int{ psh[0], psh[1], @intCast(n_heads), @intCast(head_dim) };
    var reshaped = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(reshaped);
    try mlx.check(mlx.mlx_reshape(&reshaped, proj, &hs, 4, s));

    var maybe_normed = reshaped;
    var normed_owned = false;
    defer if (normed_owned) {
        _ = mlx.mlx_array_free(maybe_normed);
    };
    if (norm_w_opt) |nw| {
        maybe_normed = try cmm.rmsNorm(reshaped, nw, eps, s);
        normed_owned = true;
    }

    const perm = [_]c_int{ 0, 2, 1, 3 };
    var transposed = mlx.mlx_array_new();
    errdefer cmm.freeArr(&transposed);
    try mlx.check(mlx.mlx_transpose_axes(&transposed, maybe_normed, &perm, 4, s));
    if (!apply_rope) return transposed;

    var roped = mlx.mlx_array_new();
    errdefer cmm.freeArr(&roped);
    try mlx.check(mlx.mlx_fast_rope(
        &roped,
        transposed,
        @intCast(head_dim),
        rope_traditional,
        .{ .value = theta, .has_value = true },
        1.0,
        @intCast(rope_offset),
        .{ .ctx = null },
        s,
    ));
    cmm.freeArr(&transposed);
    return roped;
}

/// Additive attention bias `[1, 1, q_len, ctx_len + q_len]` for sliding-window GQA (causal or bidirectional in block).
/// Returns `null` when every context entry lies within `window` of every query in the block (caller uses `"causal"` or `""`).
pub fn buildBlockMask(
    base_pos: usize,
    ctx_len: usize,
    anchor_pos: usize,
    q_len: u32,
    window: u32,
    is_causal: bool,
    s: Stream,
) !?Array {
    std.debug.assert(q_len <= window);
    const max_dist = anchor_pos + q_len - 1 - base_pos;
    if (max_dist < window) return null;

    const kv_len = ctx_len + q_len;
    var k_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_abs);
    if (ctx_len > 0) {
        var ctx_pos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ctx_pos);
        try mlx.check(mlx.mlx_arange(&ctx_pos, @floatFromInt(base_pos), @floatFromInt(base_pos + ctx_len), 1, .float32, s));
        var blk_pos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_pos);
        try mlx.check(mlx.mlx_arange(&blk_pos, @floatFromInt(anchor_pos), @floatFromInt(anchor_pos + q_len), 1, .float32, s));
        const pair = [_]Array{ ctx_pos, blk_pos };
        const vec = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&k_abs, vec, 0, s));
    } else {
        try mlx.check(mlx.mlx_arange(&k_abs, @floatFromInt(anchor_pos), @floatFromInt(anchor_pos + q_len), 1, .float32, s));
    }

    var q_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_abs);
    try mlx.check(mlx.mlx_arange(&q_abs, @floatFromInt(anchor_pos), @floatFromInt(anchor_pos + q_len), 1, .float32, s));
    var q_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_col);
    try mlx.check(mlx.mlx_reshape(&q_col, q_abs, &[_]c_int{ @intCast(q_len), 1 }, 2, s));

    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, q_col, k_abs, s));
    const win_arr = mlx.mlx_array_new_float(@floatFromInt(window));
    defer _ = mlx.mlx_array_free(win_arr);

    var allowed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed);
    if (is_causal) {
        const zero_f = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero_f);
        var ge_zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ge_zero);
        try mlx.check(mlx.mlx_greater_equal(&ge_zero, diff, zero_f, s));
        var lt_win = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lt_win);
        try mlx.check(mlx.mlx_less(&lt_win, diff, win_arr, s));
        try mlx.check(mlx.mlx_logical_and(&allowed, ge_zero, lt_win, s));
    } else {
        var abs_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(abs_diff);
        try mlx.check(mlx.mlx_abs(&abs_diff, diff, s));
        try mlx.check(mlx.mlx_less(&allowed, abs_diff, win_arr, s));
    }

    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf);
    var bias_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_f32);
    try mlx.check(mlx.mlx_where(&bias_f32, allowed, zero, ninf, s));

    var bias_bf16 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias_bf16);
    try mlx.check(mlx.mlx_astype(&bias_bf16, bias_f32, .bfloat16, s));

    var bias_4d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(bias_4d);
    try mlx.check(mlx.mlx_reshape(&bias_4d, bias_bf16, &[_]c_int{ 1, 1, @intCast(q_len), @intCast(kv_len) }, 4, s));
    return bias_4d;
}

// ── Grouped Dynamic Causal Conv ──

const DYN_CONV_SOURCE: [*:0]const u8 =
    \\uint i = thread_position_in_grid.x;
    \\if (i >= uint(L * H)) return;
    \\const int t = int(i) / H, c = int(i) % H;
    \\T acc = T(0);
    \\for (int tap = 0; tap < KS; ++tap) {
    \\  const T v = t >= tap ? x[(t - tap) * H + c] : T(0);
    \\  acc = T(float(acc) + float(T(float(base[tap * H + c]) * float(v))));
    \\  acc = T(float(acc) + float(T(float(dyn[(t * KS + tap) * (H / GS) + c / GS]) * float(v))));
    \\}
    \\y[i] = acc;
;

const DynConvCfgKey = struct {
    l: c_int,
    h: c_int,
    ks: c_int,
    gs: c_int,
    dt: mlx.mlx_dtype,
};

var g_dyn_conv_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dyn_conv_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_dyn_conv_cfgs: std.AutoHashMapUnmanaged(DynConvCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getDynConvKernelAndCfg(
    key: DynConvCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_dyn_conv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dyn_conv_mu);

    const kern = g_dyn_conv_kernel orelse blk_k: {
        const ins = [_][*:0]const u8{ "x", "dyn", "base" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_dyn_conv", in_vec, out_vec, DYN_CONV_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dyn_conv_kernel = k;
        break :blk_k k;
    };

    const cfg = g_dyn_conv_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.l * key.h, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "L", key.l));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "H", key.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "KS", key.ks));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "GS", key.gs));
        try g_dyn_conv_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn groupedDynConv(
    hidden: Array, // [1, L, H]
    dynamic: Array, // [1, L, ksize, groups]
    base: Array, // [ksize, H]
    group_size: u32,
    s: Stream,
) !Array {
    if (try dynConvFused(hidden, dynamic, base, group_size, s)) |y| return y;
    return groupedDynConvOps(hidden, dynamic, base, group_size, s);
}

fn dynConvFused(hidden: Array, dynamic: Array, base: Array, group_size: u32, s: Stream) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dynamic) != dt or mlx.mlx_array_dtype(base) != dt) return null;
    const hsh = mlx.getShape(hidden);
    const bsh = mlx.getShape(base);
    const dsh = mlx.getShape(dynamic);
    if (hsh.len != 3 or hsh[0] != 1 or bsh.len != 2 or dsh.len != 4) return null;
    const gs: c_int = @intCast(group_size);
    const l_len = hsh[1];
    const h_dim = hsh[2];
    const ks = bsh[0];
    if (gs <= 0 or @rem(h_dim, gs) != 0 or bsh[1] != h_dim or dsh[0] != 1 or dsh[1] != l_len or dsh[2] != ks or dsh[3] != @divExact(h_dim, gs)) {
        return null;
    }

    const kc = try getDynConvKernelAndCfg(.{ .l = l_len, .h = h_dim, .ks = ks, .gs = gs, .dt = dt });
    const ins = [_]Array{ hidden, dynamic, base };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

pub fn groupedDynConvOps(
    hidden: Array,
    dynamic: Array,
    base: Array,
    group_size: u32,
    s: Stream,
) !Array {
    const hsh = mlx.getShape(hidden);
    const bsh = mlx.getShape(base);
    if (hsh.len != 3 or bsh.len != 2) return error.DynConvShape;
    const len = hsh[1];
    const h_dim = hsh[2];
    const groups = @divExact(h_dim, @as(c_int, @intCast(group_size)));
    const ksize: usize = @intCast(bsh[0]);
    const dtype = mlx.mlx_array_dtype(hidden);

    const blk_shape = [_]c_int{ 1, len, groups, @intCast(group_size) };
    var blocks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blocks);
    try mlx.check(mlx.mlx_reshape(&blocks, hidden, &blk_shape, 4, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, &blk_shape, 4, dtype, s));

    var tap: usize = 0;
    while (tap < ksize) : (tap += 1) {
        var values = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(values);
        if (tap == 0) {
            try mlx.check(mlx.mlx_array_set(&values, blocks));
        } else {
            const pad_shape = [_]c_int{ 1, @intCast(tap), groups, @intCast(group_size) };
            var pad = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pad);
            try mlx.check(mlx.mlx_zeros(&pad, &pad_shape, 4, dtype, s));
            var head_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(head_sl);
            try mlx.check(mlx.mlx_slice(
                &head_sl,
                blocks,
                &[_]c_int{ 0, 0, 0, 0 },
                4,
                &[_]c_int{ 1, len - @as(c_int, @intCast(tap)), groups, @intCast(group_size) },
                4,
                &[_]c_int{ 1, 1, 1, 1 },
                4,
                s,
            ));
            const pair = [_]Array{ pad, head_sl };
            const vec = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&values, vec, 1, s));
        }

        var kernel = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kernel);
        {
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(
                &row,
                base,
                &[_]c_int{ @intCast(tap), 0 },
                2,
                &[_]c_int{ @as(c_int, @intCast(tap)) + 1, h_dim },
                2,
                &[_]c_int{ 1, 1 },
                2,
                s,
            ));
            try mlx.check(mlx.mlx_reshape(&kernel, row, &[_]c_int{ 1, 1, groups, @intCast(group_size) }, 4, s));
        }

        var dslice = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dslice);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            try mlx.check(mlx.mlx_slice(
                &cut,
                dynamic,
                &[_]c_int{ 0, 0, @intCast(tap), 0 },
                4,
                &[_]c_int{ 1, len, @as(c_int, @intCast(tap)) + 1, groups },
                4,
                &[_]c_int{ 1, 1, 1, 1 },
                4,
                s,
            ));
            try mlx.check(mlx.mlx_reshape(&dslice, cut, &[_]c_int{ 1, len, groups, 1 }, 4, s));
        }

        inline for (.{ kernel, dslice }) |coeff| {
            var term = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(term);
            try mlx.check(mlx.mlx_multiply(&term, coeff, values, s));
            var next = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(next);
            try mlx.check(mlx.mlx_add(&next, out, term, s));
            _ = mlx.mlx_array_free(out);
            out = next;
        }
    }

    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, out, &[_]c_int{ 1, len, h_dim }, 3, s));
    _ = mlx.mlx_array_free(out);
    return flat;
}

const ConvPrep = struct {
    hidden: Array,
    finish_dyn: Array,
};

fn convPrepare(
    conv: *const DynConv,
    normed: Array,
    ksize: u32,
    group_size: u32,
    s: Stream,
) !ConvPrep {
    const nsh = mlx.getShape(normed);
    const len = nsh[1];
    const h_dim = nsh[2];
    const groups = @divExact(h_dim, @as(c_int, @intCast(group_size)));

    const dyn_flat = try h8l.matmul(normed, &conv.kernel_projection, null, s);
    defer _ = mlx.mlx_array_free(dyn_flat);
    var dyn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dyn);
    try mlx.check(mlx.mlx_reshape(&dyn, dyn_flat, &[_]c_int{ 1, len, 2, @intCast(ksize), groups }, 5, s));

    var prep_dyn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prep_dyn);
    var finish_dyn = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(finish_dyn);
    const set_shape = [_]c_int{ 1, len, @intCast(ksize), groups };
    inline for (.{ .{ 0, &prep_dyn }, .{ 1, &finish_dyn } }) |sel_pair| {
        var cut = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cut);
        try mlx.check(mlx.mlx_slice(
            &cut,
            dyn,
            &[_]c_int{ 0, 0, sel_pair[0], 0, 0 },
            5,
            &[_]c_int{ 1, len, sel_pair[0] + 1, @intCast(ksize), groups },
            5,
            &[_]c_int{ 1, 1, 1, 1, 1 },
            5,
            s,
        ));
        try mlx.check(mlx.mlx_reshape(sel_pair[1], cut, &set_shape, 4, s));
    }

    const base0 = try baseKernelHalf(conv.base_kernel, 0, s);
    defer _ = mlx.mlx_array_free(base0);
    const hidden_out = try groupedDynConv(normed, prep_dyn, base0, group_size, s);
    return .{ .hidden = hidden_out, .finish_dyn = finish_dyn };
}

fn convFinish(
    conv: *const DynConv,
    sub_out: Array,
    finish_dyn: Array,
    group_size: u32,
    s: Stream,
) !Array {
    const base1 = try baseKernelHalf(conv.base_kernel, 1, s);
    defer _ = mlx.mlx_array_free(base1);
    return groupedDynConv(sub_out, finish_dyn, base1, group_size, s);
}

fn baseKernelHalf(base_kernel: Array, half: c_int, s: Stream) !Array {
    const bsh = mlx.getShape(base_kernel);
    var cut = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cut);
    try mlx.check(mlx.mlx_slice(&cut, base_kernel, &[_]c_int{ half, 0, 0 }, 3, &[_]c_int{ half + 1, bsh[1], bsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, cut, &[_]c_int{ bsh[1], bsh[2] }, 2, s));
    return out;
}

// ── Fused DFlash2 Wave 2 Metal Kernels (Conv V2, Split-K Attention, Greedy Selector) ──

const DYN_CONV_V2_SOURCE: [*:0]const u8 =
    \\uint i = thread_position_in_grid.x;
    \\if (i >= uint(L * H)) return;
    \\const int t = int(i) / H, c = int(i) % H;
    \\const int pos = t % LB;
    \\const int G = H / GS;
    \\const int g = c / GS;
    \\float acc = (STAGE == 1) ? float(res[i]) : 0.0f;
    \\for (int tap = 0; tap < KS; ++tap) {
    \\  const float v = (pos >= tap) ? float(x[(t - tap) * H + c]) : 0.0f;
    \\  const float b = float(base[(STAGE * KS + tap) * H + c]);
    \\  const float d = float(dyn_flat[((t * 2 + STAGE) * KS + tap) * G + g]);
    \\  acc += b * v + d * v;
    \\}
    \\y[i] = T(acc);
;

const DynConvV2CfgKey = struct {
    l: c_int,
    lb: c_int,
    h: c_int,
    ks: c_int,
    gs: c_int,
    stage: c_int,
    dt: mlx.mlx_dtype,
};

var g_dyn_conv_v2_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dyn_conv_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_dyn_conv_v2_cfgs: std.AutoHashMapUnmanaged(DynConvV2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getDynConvV2KernelAndCfg(
    key: DynConvV2CfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_dyn_conv_v2_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dyn_conv_v2_mu);

    const kern = g_dyn_conv_v2_kernel orelse blk_k: {
        const ins = [_][*:0]const u8{ "x", "dyn_flat", "base", "res" };
        const outs = [_][*:0]const u8{"y"};
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_dyn_conv_v2", in_vec, out_vec, DYN_CONV_V2_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dyn_conv_v2_kernel = k;
        break :blk_k k;
    };

    const cfg = g_dyn_conv_v2_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.l * key.h, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "L", key.l));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "LB", key.lb));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "H", key.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "KS", key.ks));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "GS", key.gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "STAGE", key.stage));
        try g_dyn_conv_v2_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn dynConvV2FusedBatch(
    hidden: Array, // [1, L, H] where L = B * block_len
    dyn_flat: Array, // [1, L, 2 * KS * G]
    base: Array, // [2, KS, H]
    res: Array, // [1, L, H] (unused when stage == 0)
    stage: u32, // 0 = prep, 1 = finish + res
    ksize: u32,
    group_size: u32,
    block_len: c_int,
    s: Stream,
) !?Array {
    if (!mlx.streamIsGpu(s) or stage > 1 or block_len <= 0) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dyn_flat) != dt or mlx.mlx_array_dtype(base) != dt or mlx.mlx_array_dtype(res) != dt) return null;
    const hsh = mlx.getShape(hidden);
    const dsh = mlx.getShape(dyn_flat);
    const bsh = mlx.getShape(base);
    const rsh = mlx.getShape(res);
    if (hsh.len != 3 or hsh[0] != 1 or dsh.len != 3 or bsh.len != 3 or rsh.len != 3) return null;
    const gs: c_int = @intCast(group_size);
    const ks: c_int = @intCast(ksize);
    const l_len = hsh[1];
    const h_dim = hsh[2];
    if (@rem(l_len, block_len) != 0) return null;
    if (gs <= 0 or ks <= 0 or @rem(h_dim, gs) != 0) return null;
    const groups = @divExact(h_dim, gs);
    if (bsh[0] != 2 or bsh[1] != ks or bsh[2] != h_dim) return null;
    if (dsh[0] != 1 or dsh[1] != l_len or dsh[2] != 2 * ks * groups) return null;
    if (rsh[0] != 1 or rsh[1] != l_len or rsh[2] != h_dim) return null;

    const kc = try getDynConvV2KernelAndCfg(.{
        .l = l_len,
        .lb = block_len,
        .h = h_dim,
        .ks = ks,
        .gs = gs,
        .stage = @intCast(stage),
        .dt = dt,
    });
    const ins = [_]Array{ hidden, dyn_flat, base, res };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

pub fn dynConvV2Fused(
    hidden: Array, // [1, L, H]
    dyn_flat: Array, // [1, L, 2 * KS * G]
    base: Array, // [2, KS, H]
    res: Array, // [1, L, H] (unused when stage == 0)
    stage: u32, // 0 = prep, 1 = finish + res
    ksize: u32,
    group_size: u32,
    s: Stream,
) !?Array {
    const hsh = mlx.getShape(hidden);
    if (hsh.len != 3) return null;
    return dynConvV2FusedBatch(hidden, dyn_flat, base, res, stage, ksize, group_size, hsh[1], s);
}

fn convPrepareV2Batch(
    conv: *const DynConv,
    normed: Array,
    ksize: u32,
    group_size: u32,
    block_len: c_int,
    s: Stream,
) !?ConvPrep {
    if (!mlx.streamIsGpu(s)) return null;
    const dyn_flat = try h8l.matmul(normed, &conv.kernel_projection, null, s);
    errdefer _ = mlx.mlx_array_free(dyn_flat);
    const hidden_out = (try dynConvV2FusedBatch(normed, dyn_flat, conv.base_kernel, normed, 0, ksize, group_size, block_len, s)) orelse {
        _ = mlx.mlx_array_free(dyn_flat);
        return null;
    };
    return .{ .hidden = hidden_out, .finish_dyn = dyn_flat };
}

fn convFinishAddV2Batch(
    conv: *const DynConv,
    sub_out: Array,
    dyn_flat: Array,
    residual: Array,
    ksize: u32,
    group_size: u32,
    block_len: c_int,
    s: Stream,
) !?Array {
    return dynConvV2FusedBatch(sub_out, dyn_flat, conv.base_kernel, residual, 1, ksize, group_size, block_len, s);
}

fn convPrepareV2(
    conv: *const DynConv,
    normed: Array,
    ksize: u32,
    group_size: u32,
    s: Stream,
) !?ConvPrep {
    if (!mlx.streamIsGpu(s)) return null;
    const dyn_flat = try h8l.matmul(normed, &conv.kernel_projection, null, s);
    errdefer _ = mlx.mlx_array_free(dyn_flat);
    const hidden_out = (try dynConvV2Fused(normed, dyn_flat, conv.base_kernel, normed, 0, ksize, group_size, s)) orelse {
        _ = mlx.mlx_array_free(dyn_flat);
        return null;
    };
    return .{ .hidden = hidden_out, .finish_dyn = dyn_flat };
}

fn convFinishAddV2(
    conv: *const DynConv,
    sub_out: Array,
    dyn_flat: Array,
    residual: Array,
    ksize: u32,
    group_size: u32,
    s: Stream,
) !?Array {
    return dynConvV2Fused(sub_out, dyn_flat, conv.base_kernel, residual, 1, ksize, group_size, s);
}

fn applyFinishConvAndAdd(
    cv_opt: ?*const DynConv,
    sub_out: Array,
    prep_opt: ?*const ConvPrep,
    x_in: Array,
    ksize: u32,
    group_size: u32,
    use_fused: bool,
    s: Stream,
) !Array {
    if (cv_opt) |cv| {
        const f_dyn = prep_opt.?.finish_dyn;
        const dsh = mlx.getShape(f_dyn);
        if (use_fused and dsh.len == 3) {
            if (try convFinishAddV2(cv, sub_out, f_dyn, x_in, ksize, group_size, s)) |fused| {
                return fused;
            }
        }
        const fin = if (dsh.len == 3) blk_fin: {
            var dyn = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dyn);
            const len = dsh[1];
            const h_dim = mlx.getShape(sub_out)[2];
            const groups = @divExact(h_dim, @as(c_int, @intCast(group_size)));
            try mlx.check(mlx.mlx_reshape(&dyn, f_dyn, &[_]c_int{ 1, len, 2, @intCast(ksize), groups }, 5, s));
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            try mlx.check(mlx.mlx_slice(&cut, dyn, &[_]c_int{ 0, 0, 1, 0, 0 }, 5, &[_]c_int{ 1, len, 2, @intCast(ksize), groups }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var f4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f4);
            try mlx.check(mlx.mlx_reshape(&f4, cut, &[_]c_int{ 1, len, @intCast(ksize), groups }, 4, s));
            break :blk_fin try convFinish(cv, sub_out, f4, group_size, s);
        } else try convFinish(cv, sub_out, f_dyn, group_size, s);
        defer _ = mlx.mlx_array_free(fin);
        var sum = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, x_in, fin, s));
        return sum;
    }
    var sum = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, x_in, sub_out, s));
    return sum;
}

const DFLASH_ATTN_HEADER: [*:0]const u8 =
    "#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n";

const DFLASH_ATTN_PART_SOURCE: [*:0]const u8 =
    \\using M = metal::conditional_t<metal::is_same_v<T, float>, float, half>;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr int BK = 16;
    \\constexpr int LDK = BK + 8;
    \\constexpr int LDV = D + 8;
    \\constexpr int G = HQ / HKV;
    \\const int kvh = int(threadgroup_position_in_grid.y);
    \\const int split = int(threadgroup_position_in_grid.x);
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const uint lane = thread_index_in_simdgroup;
    \\const int ctx_start = meta[0];
    \\const int n = meta[1];
    \\const int cap = meta[2];
    \\const int kps = meta[3];
    \\const int window = meta[4];
    \\const int kbeg = split * kps;
    \\const int kend = min(n + B, kbeg + kps);
    \\const int head = kvh * G + int(sg);
    \\const float qscale = metal::rsqrt(float(D)) * LOG2E;
    \\const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
    \\const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    \\const bool row_ok = fm < B;
    \\threadgroup M Ks[D * LDK];
    \\threadgroup M Vs[BK * LDV];
    \\simdgroup_matrix<M, 8, 8> q_frag[D / 8];
    \\for (int db = 0; db < D / 8; ++db) {
    \\  M q0 = M(0), q1 = M(0);
    \\  if (row_ok) {
    \\    const device T* qr = q + (size_t(head) * B + fm) * D + db * 8 + fn;
    \\    q0 = M(float(qr[0]));
    \\    q1 = M(float(qr[1]));
    \\  }
    \\  q_frag[db].thread_elements()[0] = q0;
    \\  q_frag[db].thread_elements()[1] = q1;
    \\}
    \\simdgroup_float8x8 acc[D / 8];
    \\for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\float row_max = -1e30f, row_sum = 0.0f;
    \\const device T* k_ring = k_ctx + size_t(kvh) * cap * D;
    \\const device T* v_ring = v_ctx + size_t(kvh) * cap * D;
    \\const device T* k_own = kb + size_t(kvh) * B * D;
    \\const device T* v_own = vb + size_t(kvh) * B * D;
    \\for (int k0i = kbeg; k0i < kend; k0i += BK) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int c = int(tid); c < BK * D / 8; c += 32 * G) {
    \\    const int r = c / (D / 8);
    \\    const int col = (c % (D / 8)) * 8;
    \\    const int key = k0i + r;
    \\    vec<T, 4> kv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
    \\    vec<T, 4> vv[2] = {vec<T, 4>(0), vec<T, 4>(0)};
    \\    if (key < kend) {
    \\      const int rp = ctx_start + key;
    \\      const int ri = rp >= cap ? (rp - cap) : rp;
    \\      const size_t at = key < n ? size_t(ri) * D : size_t(key - n) * D;
    \\      auto kq = (const device vec<T, 4>*)((key < n ? k_ring : k_own) + at + col);
    \\      auto vq = (const device vec<T, 4>*)((key < n ? v_ring : v_own) + at + col);
    \\      kv[0] = kq[0]; kv[1] = kq[1]; vv[0] = vq[0]; vv[1] = vq[1];
    \\    }
    \\    for (int j = 0; j < 8; ++j) {
    \\      Ks[(col + j) * LDK + r] = M(float(kv[j / 4][j % 4]));
    \\      Vs[r * LDV + col + j] = M(float(vv[j / 4][j % 4]));
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  simdgroup_float8x8 scores[BK / 8];
    \\  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\    scores[kb8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    for (int db = 0; db < D / 8; ++db) {
    \\      simdgroup_matrix<M, 8, 8> k_frag;
    \\      simdgroup_load(k_frag, Ks + db * 8 * LDK + kb8 * 8, LDK);
    \\      simdgroup_multiply_accumulate(scores[kb8], q_frag[db], k_frag, scores[kb8]);
    \\    }
    \\  }
    \\  float tile_max = -INFINITY;
    \\  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\    for (int e = 0; e < 2; ++e) {
    \\      const int key = k0i + kb8 * 8 + fn + e;
    \\      bool visible = false;
    \\      if (row_ok && key < kend) {
    \\        const int diff = (n + int(fm)) - key;
    \\        visible = IS_CAUSAL ? (diff >= 0 && diff < window) : (abs(diff) < window);
    \\      }
    \\      const float s = visible ? scores[kb8].thread_elements()[e] * qscale : -INFINITY;
    \\      scores[kb8].thread_elements()[e] = s;
    \\      tile_max = max(tile_max, s);
    \\    }
    \\  }
    \\  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
    \\  tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
    \\  const float new_max = max(row_max, tile_max);
    \\  const float factor = fast::exp2(row_max - new_max);
    \\  float tile_sum = 0.0f;
    \\  simdgroup_matrix<M, 8, 8> probs[BK / 8];
    \\  for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\    for (int e = 0; e < 2; ++e) {
    \\      const float p = fast::exp2(scores[kb8].thread_elements()[e] - new_max);
    \\      probs[kb8].thread_elements()[e] = M(p);
    \\      tile_sum += p;
    \\    }
    \\  }
    \\  tile_sum += simd_shuffle_xor(tile_sum, 1);
    \\  tile_sum += simd_shuffle_xor(tile_sum, 8);
    \\  row_sum = row_sum * factor + tile_sum;
    \\  row_max = new_max;
    \\  for (int db = 0; db < D / 8; ++db) {
    \\    acc[db].thread_elements()[0] *= factor;
    \\    acc[db].thread_elements()[1] *= factor;
    \\    for (int kb8 = 0; kb8 < BK / 8; ++kb8) {
    \\      simdgroup_matrix<M, 8, 8> v_frag;
    \\      simdgroup_load(v_frag, Vs + kb8 * 8 * LDV + db * 8, LDV);
    \\      simdgroup_multiply_accumulate(acc[db], probs[kb8], v_frag, acc[db]);
    \\    }
    \\  }
    \\}
    \\if (row_ok) {
    \\  const size_t at = (size_t(split) * B + size_t(fm)) * HQ + head;
    \\  for (int db = 0; db < D / 8; ++db) {
    \\    part[at * D + db * 8 + fn] = acc[db].thread_elements()[0];
    \\    part[at * D + db * 8 + fn + 1] = acc[db].thread_elements()[1];
    \\  }
    \\  if (fn == 0) {
    \\    ml[at * 2] = row_max;
    \\    ml[at * 2 + 1] = row_sum;
    \\  }
    \\}
;

const DFLASH_ATTN_MERGE_SOURCE: [*:0]const u8 =
    \\const int splits = part_shape[0];
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int col = int(thread_position_in_threadgroup.x);
    \\if (row >= ROWS || col >= D) return;
    \\float gmax = -1e38f;
    \\for (int sp = 0; sp < splits; ++sp) {
    \\  const size_t ml_idx = (size_t(sp) * ROWS + row) * 2;
    \\  if (ml[ml_idx + 1] > 0.0f) gmax = max(gmax, ml[ml_idx]);
    \\}
    \\float num = 0.0f, den = 0.0f;
    \\for (int sp = 0; sp < splits; ++sp) {
    \\  const size_t off = size_t(sp) * ROWS + row;
    \\  const float s_sp = ml[off * 2 + 1];
    \\  if (s_sp > 0.0f) {
    \\    const float w = fast::exp2(ml[off * 2] - gmax);
    \\    num += part[off * D + col] * w;
    \\    den += s_sp * w;
    \\  }
    \\}
    \\out[size_t(row) * D + col] = T(den > 0.0f ? (num / den) : 0.0f);
;

const DFLASH_ATTN_NAX_HEADER: [*:0]const u8 =
    "#include <metal_simdgroup>\n" ++ tnx.hint8_w8a16_b256.HEADER ++ "\n";

const DFLASH_ATTN_NAX_PART_SOURCE: [*:0]const u8 =
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr int BK = 16;
    \\constexpr int LDKV = D + 8;
    \\constexpr int G = HQ / HKV;
    \\const int kvh = int(threadgroup_position_in_grid.y);
    \\const int split = int(threadgroup_position_in_grid.x);
    \\const int tid = int(thread_position_in_threadgroup.x);
    \\const int sg = int(simdgroup_index_in_threadgroup);
    \\const int lane = int(thread_index_in_simdgroup);
    \\const int ctx_start = meta[0];
    \\const int n = meta[1];
    \\const int cap = meta[2];
    \\const int kps = meta[3];
    \\const int window = meta[4];
    \\const int kbeg = split * kps;
    \\const int kend = min(n + B, kbeg + kps);
    \\const int head = kvh * G + sg;
    \\const float qscale = metal::rsqrt(float(D)) * LOG2E;
    \\threadgroup bfloat Ks[BK * LDKV];
    \\threadgroup bfloat Vs[BK * LDKV];
    \\threadgroup float Ss[G * B * BK];
    \\threadgroup bfloat Ps[G * B * BK];
    \\threadgroup float* Ss_sg = Ss + size_t(sg) * (B * BK);
    \\threadgroup bfloat* Ps_sg = Ps + size_t(sg) * (B * BK);
    \\tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
    \\    (device bfloat*)q + size_t(head) * size_t(B) * D,
    \\    dextents<int32_t, 2>(D, B),
    \\    array<int32_t, 2>({1, D}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
    \\    Ks,
    \\    dextents<int32_t, 2>(D, BK),
    \\    array<int32_t, 2>({1, LDKV}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(
    \\    Ps_sg,
    \\    dextents<int32_t, 2>(BK, B),
    \\    array<int32_t, 2>({1, BK}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV0(
    \\    Vs + 0, dextents<int32_t, 2>(32, BK), array<int32_t, 2>({1, LDKV}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV1(
    \\    Vs + 32, dextents<int32_t, 2>(32, BK), array<int32_t, 2>({1, LDKV}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV2(
    \\    Vs + 64, dextents<int32_t, 2>(32, BK), array<int32_t, 2>({1, LDKV}));
    \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV3(
    \\    Vs + 96, dextents<int32_t, 2>(32, BK), array<int32_t, 2>({1, LDKV}));
    \\constexpr auto qk_desc = matmul2d_descriptor(
    \\    16, 16, D, false, true, false, matmul2d_descriptor::mode::multiply);
    \\matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\constexpr auto pv_desc = matmul2d_descriptor(
    \\    16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    \\auto ct_s = qk_op.template get_destination_cooperative_tensor<
    \\    decltype(tQ), decltype(tK), float>();
    \\auto o0 = pv_op.template get_destination_cooperative_tensor<
    \\    decltype(tP), decltype(tV0), float>();
    \\auto o1 = pv_op.template get_destination_cooperative_tensor<
    \\    decltype(tP), decltype(tV1), float>();
    \\auto o2 = pv_op.template get_destination_cooperative_tensor<
    \\    decltype(tP), decltype(tV2), float>();
    \\auto o3 = pv_op.template get_destination_cooperative_tensor<
    \\    decltype(tP), decltype(tV3), float>();
    \\for (ushort idx_ = 0; idx_ < ushort(o0.get_capacity()); ++idx_) {
    \\  o0[idx_] = 0.0f; o1[idx_] = 0.0f; o2[idx_] = 0.0f; o3[idx_] = 0.0f;
    \\}
    \\float row_max[16];
    \\float row_sum[16];
    \\for (int r = 0; r < B; ++r) { row_max[r] = -1e30f; row_sum[r] = 0.0f; }
    \\const device bfloat* k_ring = k_ctx + size_t(kvh) * cap * D;
    \\const device bfloat* v_ring = v_ctx + size_t(kvh) * cap * D;
    \\const device bfloat* k_own = kb + size_t(kvh) * B * D;
    \\const device bfloat* v_own = vb + size_t(kvh) * B * D;
    \\for (int k0i = kbeg; k0i < kend; k0i += BK) {
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int c = tid; c < BK * D / 8; c += 32 * G) {
    \\    const int r = c / (D / 8);
    \\    const int col = (c % (D / 8)) * 8;
    \\    const int key = k0i + r;
    \\    if (key < kend) {
    \\      const int rp = ctx_start + key;
    \\      const int ri = rp >= cap ? (rp - cap) : rp;
    \\      const size_t at = key < n ? size_t(ri) * D : size_t(key - n) * D;
    \\      const device vec<bfloat, 4>* kq = (const device vec<bfloat, 4>*)((key < n ? k_ring : k_own) + at + col);
    \\      const device vec<bfloat, 4>* vq = (const device vec<bfloat, 4>*)((key < n ? v_ring : v_own) + at + col);
    \\      *(threadgroup vec<bfloat, 4>*)(Ks + r * LDKV + col) = kq[0];
    \\      *(threadgroup vec<bfloat, 4>*)(Ks + r * LDKV + col + 4) = kq[1];
    \\      *(threadgroup vec<bfloat, 4>*)(Vs + r * LDKV + col) = vq[0];
    \\      *(threadgroup vec<bfloat, 4>*)(Vs + r * LDKV + col + 4) = vq[1];
    \\    } else {
    \\      *(threadgroup vec<bfloat, 4>*)(Ks + r * LDKV + col) = vec<bfloat, 4>(0);
    \\      *(threadgroup vec<bfloat, 4>*)(Ks + r * LDKV + col + 4) = vec<bfloat, 4>(0);
    \\      *(threadgroup vec<bfloat, 4>*)(Vs + r * LDKV + col) = vec<bfloat, 4>(0);
    \\      *(threadgroup vec<bfloat, 4>*)(Vs + r * LDKV + col + 4) = vec<bfloat, 4>(0);
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  qk_op.run(tQ, tK, ct_s);
    \\  TNX_FOR_HELD(ct_s, idx_, row_, col_) {
    \\    if (row_ < B && col_ < BK) Ss_sg[row_ * BK + col_] = ct_s[idx_];
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  float factors[16];
    \\  const int key = k0i + lane;
    \\  for (int r = 0; r < B; ++r) {
    \\    bool visible = false;
    \\    if (lane < BK && key < kend) {
    \\      const int diff = (n + r) - key;
    \\      visible = IS_CAUSAL ? (diff >= 0 && diff < window) : (abs(diff) < window);
    \\    }
    \\    const float s_val = visible ? (Ss_sg[r * BK + lane] * qscale) : -INFINITY;
    \\    float tmax = max(s_val, simd_shuffle_xor(s_val, 1));
    \\    tmax = max(tmax, simd_shuffle_xor(tmax, 2));
    \\    tmax = max(tmax, simd_shuffle_xor(tmax, 4));
    \\    tmax = max(tmax, simd_shuffle_xor(tmax, 8));
    \\    tmax = max(tmax, simd_shuffle_xor(tmax, 16));
    \\    const float new_max = max(row_max[r], tmax);
    \\    const float fac = fast::exp2(row_max[r] - new_max);
    \\    factors[r] = fac;
    \\    row_max[r] = new_max;
    \\    const float p = (lane < BK) ? fast::exp2(s_val - new_max) : 0.0f;
    \\    if (lane < BK) Ps_sg[r * BK + lane] = bfloat(p);
    \\    float tsum = p + simd_shuffle_xor(p, 1);
    \\    tsum += simd_shuffle_xor(tsum, 2);
    \\    tsum += simd_shuffle_xor(tsum, 4);
    \\    tsum += simd_shuffle_xor(tsum, 8);
    \\    tsum += simd_shuffle_xor(tsum, 16);
    \\    row_sum[r] = row_sum[r] * fac + tsum;
    \\  }
    \\  simdgroup_barrier(mem_flags::mem_threadgroup);
    \\  TNX_FOR_HELD(o0, idx_, row_, col_) { (void)col_; if (row_ < B) o0[idx_] *= factors[row_]; }
    \\  TNX_FOR_HELD(o1, idx_, row_, col_) { (void)col_; if (row_ < B) o1[idx_] *= factors[row_]; }
    \\  TNX_FOR_HELD(o2, idx_, row_, col_) { (void)col_; if (row_ < B) o2[idx_] *= factors[row_]; }
    \\  TNX_FOR_HELD(o3, idx_, row_, col_) { (void)col_; if (row_ < B) o3[idx_] *= factors[row_]; }
    \\  pv_op.run(tP, tV0, o0);
    \\  pv_op.run(tP, tV1, o1);
    \\  pv_op.run(tP, tV2, o2);
    \\  pv_op.run(tP, tV3, o3);
    \\}
    \\TNX_FOR_HELD(o0, idx_, row_, col_) {
    \\  if (row_ < B) part[((size_t(split) * B + size_t(row_)) * HQ + head) * D + 0 + col_] = o0[idx_];
    \\}
    \\TNX_FOR_HELD(o1, idx_, row_, col_) {
    \\  if (row_ < B) part[((size_t(split) * B + size_t(row_)) * HQ + head) * D + 32 + col_] = o1[idx_];
    \\}
    \\TNX_FOR_HELD(o2, idx_, row_, col_) {
    \\  if (row_ < B) part[((size_t(split) * B + size_t(row_)) * HQ + head) * D + 64 + col_] = o2[idx_];
    \\}
    \\TNX_FOR_HELD(o3, idx_, row_, col_) {
    \\  if (row_ < B) part[((size_t(split) * B + size_t(row_)) * HQ + head) * D + 96 + col_] = o3[idx_];
    \\}
    \\if (lane == 0) {
    \\  for (int r = 0; r < B; ++r) {
    \\    const size_t at = (size_t(split) * B + size_t(r)) * HQ + head;
    \\    ml[at * 2] = row_max[r];
    \\    ml[at * 2 + 1] = row_sum[r];
    \\  }
    \\}
;

const DflashAttnPartKey = struct {
    dt: mlx.mlx_dtype,
    d: c_int,
    hq: c_int,
    hkv: c_int,
    b: c_int,
    is_causal: c_int,
    splits: c_int,
    use_nax: bool,
};

const DflashAttnMergeKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    hq: c_int,
    d: c_int,
};

var g_dflash_attn_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dflash_attn_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_nax_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_merge_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_part_cfgs: std.AutoHashMapUnmanaged(DflashAttnPartKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dflash_attn_merge_cfgs: std.AutoHashMapUnmanaged(DflashAttnMergeKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getDflashAttnKernelsAndCfgs(
    pkey: DflashAttnPartKey,
) !struct {
    pkern: mlx.mlx_fast_metal_kernel,
    pcfg: mlx.mlx_fast_metal_kernel_config,
    mkern: mlx.mlx_fast_metal_kernel,
    mcfg: mlx.mlx_fast_metal_kernel_config,
} {
    _ = std.c.pthread_mutex_lock(&g_dflash_attn_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dflash_attn_mu);

    const pkern = if (pkey.use_nax) (g_dflash_attn_nax_part_kern orelse blk_npk: {
        const ins = [_][*:0]const u8{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" };
        const outs = [_][*:0]const u8{ "part", "ml" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_attn_nax_part", iv, ov, DFLASH_ATTN_NAX_PART_SOURCE, DFLASH_ATTN_NAX_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dflash_attn_nax_part_kern = k;
        break :blk_npk k;
    }) else (g_dflash_attn_part_kern orelse blk_pk: {
        const ins = [_][*:0]const u8{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" };
        const outs = [_][*:0]const u8{ "part", "ml" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_attn_part", iv, ov, DFLASH_ATTN_PART_SOURCE, DFLASH_ATTN_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dflash_attn_part_kern = k;
        break :blk_pk k;
    });

    const mkern = g_dflash_attn_merge_kern orelse blk_mk: {
        const ins = [_][*:0]const u8{ "part", "ml" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_attn_merge", iv, ov, DFLASH_ATTN_MERGE_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dflash_attn_merge_kern = k;
        break :blk_mk k;
    };

    const g_cnt = @divExact(pkey.hq, pkey.hkv);
    const rows = pkey.b * pkey.hq;
    const pcfg = g_dflash_attn_part_cfgs.get(pkey) orelse blk_pc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, pkey.d }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, 2 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, pkey.splits * 32 * g_cnt, pkey.hkv, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32 * g_cnt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", pkey.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", pkey.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", pkey.hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "B", pkey.b));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "IS_CAUSAL", pkey.is_causal));
        try g_dflash_attn_part_cfgs.put(std.heap.c_allocator, pkey, c_new);
        break :blk_pc c_new;
    };

    const mkey: DflashAttnMergeKey = .{ .dt = pkey.dt, .b = pkey.b, .hq = pkey.hq, .d = pkey.d };
    const mcfg = g_dflash_attn_merge_cfgs.get(mkey) orelse blk_mc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, pkey.b, pkey.hq * pkey.d }, 3, pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, pkey.d, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, pkey.d, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "ROWS", rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", pkey.d));
        try g_dflash_attn_merge_cfgs.put(std.heap.c_allocator, mkey, c_new);
        break :blk_mc c_new;
    };

    return .{ .pkern = pkern, .pcfg = pcfg, .mkern = mkern, .mcfg = mcfg };
}

const AttnMetaAndSplits = struct {
    meta_arr: Array,
    kps: c_int,
    splits: c_int,
};

fn computeAttnSplitsAndMeta(
    ctx_start: usize,
    ctx_len: usize,
    cap: c_int,
    b_len: c_int,
    hkv: c_int,
    window: u32,
    splits_cfg: c_int,
) AttnMetaAndSplits {
    const total_keys: c_int = @as(c_int, @intCast(ctx_len)) + b_len;
    const want = if (splits_cfg > 0)
        @min(splits_cfg, @max(@as(c_int, 1), @divTrunc(total_keys + 31, 32)))
    else
        @divTrunc(@as(c_int, 128) + hkv - 1, hkv);
    const kps: c_int = @max(@as(c_int, 32), @divTrunc(@divTrunc(total_keys + want - 1, want) + 15, 16) * 16);
    const splits: c_int = @max(@as(c_int, 1), @divTrunc(total_keys + kps - 1, kps));
    const meta_vals = [_]i32{
        @intCast(ctx_start),
        @intCast(ctx_len),
        @intCast(cap),
        @intCast(kps),
        @intCast(window),
    };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{5}, 1, .int32);
    return .{ .meta_arr = meta_arr, .kps = kps, .splits = splits };
}

fn dflashAttnWithMetaSplits(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    meta_arr: Array,
    splits: c_int,
    is_causal: bool,
    use_nax: bool,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const dt = mlx.mlx_array_dtype(q);
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(kb);
    const hq = qsh[1];
    const b_len = qsh[2];
    const d_dim = qsh[3];
    const hkv = ksh[1];
    if (d_dim <= 0 or @rem(d_dim, 8) != 0 or hkv <= 0 or @rem(hq, hkv) != 0 or @divExact(hq, hkv) > 8) return error.FusedAttnUnsupported;
    if (!use_nax and b_len > 8) return error.FusedAttnUnsupported;
    if (use_nax and (!tnx.nax() or dt != .bfloat16 or d_dim != 128 or b_len > 16)) return error.NaxAttnUnsupported;

    const kcs = try getDflashAttnKernelsAndCfgs(.{
        .dt = dt,
        .d = d_dim,
        .hq = hq,
        .hkv = hkv,
        .b = b_len,
        .is_causal = if (is_causal) 1 else 0,
        .splits = splits,
        .use_nax = use_nax,
    });

    const p_ins = [_]Array{ q, kb, vb, k_ctx, v_ctx, meta_arr };
    const p_vec = mlx.mlx_vector_array_new_data(&p_ins, p_ins.len);
    defer _ = mlx.mlx_vector_array_free(p_vec);
    var p_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_outs, kcs.pkern, p_vec, kcs.pcfg, s));

    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    var ml = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ml);
    try mlx.check(mlx.mlx_vector_array_get(&part, p_outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&ml, p_outs, 1));

    const m_ins = [_]Array{ part, ml };
    const m_vec = mlx.mlx_vector_array_new_data(&m_ins, m_ins.len);
    defer _ = mlx.mlx_vector_array_free(m_vec);
    var m_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(m_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_outs, kcs.mkern, m_vec, kcs.mcfg, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, m_outs, 0));
    return out;
}

fn dflashAttnImpl(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    ctx_start: usize,
    ctx_len: usize,
    window: u32,
    is_causal: bool,
    use_nax: bool,
    splits_override: ?c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const dt = mlx.mlx_array_dtype(q);
    if (use_nax and (!tnx.nax() or dt != .bfloat16)) return error.NaxAttnUnsupported;
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(kb);
    const csh = mlx.getShape(k_ctx);
    const d_dim = qsh[3];
    const b_len = qsh[2];
    const hkv = ksh[1];
    const cap = csh[2];
    const hq = qsh[1];
    if (d_dim <= 0 or @rem(d_dim, 8) != 0 or hkv <= 0 or @rem(hq, hkv) != 0 or @divExact(hq, hkv) > 8) return error.FusedAttnUnsupported;
    if (!use_nax and b_len > 8) return error.FusedAttnUnsupported;
    if (use_nax and (!tnx.nax() or dt != .bfloat16 or d_dim != 128 or b_len > 16)) return error.NaxAttnUnsupported;
    if (d_dim <= 0 or @rem(d_dim, 8) != 0 or hkv <= 0 or @rem(hq, hkv) != 0 or @divExact(hq, hkv) > 8) return error.FusedAttnUnsupported;
    if (!use_nax and b_len > 8) return error.FusedAttnUnsupported;
    if (use_nax and (!tnx.nax() or dt != .bfloat16 or d_dim != 128 or b_len > 16)) return error.NaxAttnUnsupported;

    const ms = computeAttnSplitsAndMeta(ctx_start, ctx_len, cap, b_len, hkv, window, splits_override orelse attnSplitsCfg());
    defer _ = mlx.mlx_array_free(ms.meta_arr);
    return dflashAttnWithMetaSplits(q, kb, vb, k_ctx, v_ctx, ms.meta_arr, ms.splits, is_causal, use_nax, s);
}

pub fn dflashAttnWithSplitsOverride(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    ctx_start: usize,
    ctx_len: usize,
    window: u32,
    is_causal: bool,
    use_nax: bool,
    splits_override: ?c_int,
    s: Stream,
) !Array {
    return dflashAttnImpl(q, kb, vb, k_ctx, v_ctx, ctx_start, ctx_len, window, is_causal, use_nax, splits_override, s);
}

/// Fused split-K GQA attention over flat rolling context KV `[1, HKV, CAP, D]`
/// and ephemeral block KV `[1, HKV, B, D]`, outputting `[1, B, HQ * D]`.
pub fn dflashAttnFused(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    ctx_start: usize,
    ctx_len: usize,
    window: u32,
    is_causal: bool,
    s: Stream,
) !Array {
    return dflashAttnImpl(q, kb, vb, k_ctx, v_ctx, ctx_start, ctx_len, window, is_causal, false, null, s);
}

/// Hardware NAX (`mpp::tensor_ops::matmul2d`) split-K GQA attention for `bfloat16`, outputting `[1, B, HQ * D]`.
pub fn dflashAttnNax(
    q: Array, // [1, HQ, B, D] bf16
    kb: Array, // [1, HKV, B, D] bf16
    vb: Array, // [1, HKV, B, D] bf16
    k_ctx: Array, // [1, HKV, CAP, D] bf16
    v_ctx: Array, // [1, HKV, CAP, D] bf16
    ctx_start: usize,
    ctx_len: usize,
    window: u32,
    is_causal: bool,
    s: Stream,
) !Array {
    return dflashAttnImpl(q, kb, vb, k_ctx, v_ctx, ctx_start, ctx_len, window, is_causal, true, null, s);
}

const DFLASH_GREEDY_SELECT_HEADER: [*:0]const u8 = "#include <metal_simdgroup>\n";

const DFLASH_GREEDY_SELECT_SOURCE: [*:0]const u8 =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid / 32;
    \\const uint lane = tid % 32;
    \\threadgroup float scores[64];
    \\threadgroup int chosen_tok;
    \\if (tid == 0) chosen_tok = anchor[0];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (int t = 0; t < M; ++t) {
    \\  const int prev_tok = chosen_tok;
    \\  const device T* p_row = pred + size_t(prev_tok) * R;
    \\  const device T* h_row = hp + size_t(t) * R;
    \\  for (int j = int(sg); j < K; j += 8) {
    \\    const int cand_tok = cands[t * K + j];
    \\    const device T* s_row = succ + size_t(cand_tok) * R;
    \\    float acc = 0.0f;
    \\    for (int r = int(lane); r < R; r += 32) {
    \\      const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    \\      acc += ph * float(s_row[r]);
    \\    }
    \\    const float edge = simd_sum(acc);
    \\    if (lane == 0) {
    \\      scores[j] = unary[t * K + j] + edge;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid == 0) {
    \\    int best_j = 0;
    \\    float best_sc = -INFINITY;
    \\    for (int j = 0; j < K; ++j) {
    \\      const float sc = scores[j];
    \\      if (metal::isfinite(sc) && sc > best_sc) {
    \\        best_sc = sc;
    \\        best_j = j;
    \\      }
    \\    }
    \\    chosen_tok = cands[t * K + best_j];
    \\    picks[t] = chosen_tok;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

const GreedySelCfgKey = struct {
    dt: mlx.mlx_dtype,
    m: c_int,
    k: c_int,
    r: c_int,
};

var g_greedy_sel_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_greedy_sel_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_greedy_sel_cfgs: std.AutoHashMapUnmanaged(GreedySelCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getGreedySelKernelAndCfg(
    key: GreedySelCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_greedy_sel_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_greedy_sel_mu);

    const kern = g_greedy_sel_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred", "succ", "anchor" };
        const outs = [_][*:0]const u8{"picks"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_greedy_select", iv, ov, DFLASH_GREEDY_SELECT_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_greedy_sel_kern = k;
        break :blk_k k;
    };

    const cfg = g_greedy_sel_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.m}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "M", key.m));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "R", key.r));
        try g_greedy_sel_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn greedySelectFusedArray(
    cands_flat: Array, // [m * k] int32
    unary_flat: Array, // [m * k] float32
    hp: Array, // [1, m, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_id: u32,
    m: usize,
    k: usize,
    s: Stream,
) !Array {
    if (m == 0 or k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;
    const hp_cast = try toDtypeLike(hp, pred_codebook, s);
    defer _ = mlx.mlx_array_free(hp_cast);
    const succ_cast = try toDtypeLike(succ_codebook, pred_codebook, s);
    defer _ = mlx.mlx_array_free(succ_cast);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    const rank = mlx.getShape(hp_cast)[2];
    const dt = mlx.mlx_array_dtype(pred_codebook);
    const kc = try getGreedySelKernelAndCfg(.{
        .dt = dt,
        .m = @intCast(m),
        .k = @intCast(k),
        .r = rank,
    });
    const ins = [_]Array{ cands_flat, unary_flat, hp_cast, pred_codebook, succ_cast, aid_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var picks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(picks);
    try mlx.check(mlx.mlx_vector_array_get(&picks, outs, 0));
    return picks;
}

pub fn greedySelectFused(
    cands_flat: Array, // [m * k] int32
    unary_flat: Array, // [m * k] float32
    hp: Array, // [1, m, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_id: u32,
    m: usize,
    k: usize,
    out_tokens: []u32,
    s: Stream,
) !void {
    if (out_tokens.len < m) return error.InvalidDflash2SelectorTopK;
    const picks = try greedySelectFusedArray(cands_flat, unary_flat, hp, pred_codebook, succ_codebook, anchor_id, m, k, s);
    defer _ = mlx.mlx_array_free(picks);
    try mlx.check(mlx.mlx_array_eval(picks));
    const ptr = mlx.mlx_array_data_int32(picks) orelse return error.MlxArrayDataNull;
    for (0..m) |di| out_tokens[di] = @intCast(ptr[di]);
}

// ── Fused Wave 3 Metal Kernels (QKV+Norm+RoPE, SwiGLU, Tree Edge Probs, Best-First Tree) ──

const DFLASH_QKV_NORM_ROPE_SOURCE: [*:0]const u8 =
    \\const int lane = int(thread_position_in_threadgroup.x);
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int gh = int(threadgroup_position_in_grid.z);
    \\const int total_dim = (HQ + 2 * HKV) * D;
    \\const device T* in_row = qkv + size_t(t) * total_dim + size_t(gh) * D;
    \\if (gh >= HQ + HKV) {
    \\  const int vh = gh - (HQ + HKV);
    \\  device T* dst = v_out + (size_t(vh) * B + size_t(t)) * D;
    \\  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
    \\  return;
    \\}
    \\const bool is_q = (gh < HQ);
    \\const device T* nw = is_q ? q_norm : k_norm;
    \\device T* dst = is_q
    \\  ? (q_out + (size_t(gh) * B + size_t(t)) * D)
    \\  : (k_out + (size_t(gh - HQ) * B + size_t(t)) * D);
    \\float ss = 0.0f;
    \\for (int i = lane; i < D; i += 32) {
    \\  const float v = float(in_row[i]);
    \\  ss += v * v;
    \\}
    \\ss = simd_sum(ss);
    \\const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
    \\const float pos = float(pos_arr[0] + t);
    \\const float log_theta = fmeta[1];
    \\constexpr int HALF = D / 2;
    \\if (TRAD == 0) {
    \\  for (int i = lane; i < HALF; i += 32) {
    \\    const float a = float(in_row[i]) * inv * float(nw[i]);
    \\    const float b = float(in_row[i + HALF]) * inv * float(nw[i + HALF]);
    \\    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    \\    const float ang = pos * freq;
    \\    const float ca = metal::cos(ang);
    \\    const float sa = metal::sin(ang);
    \\    dst[i] = T(a * ca - b * sa);
    \\    dst[i + HALF] = T(b * ca + a * sa);
    \\  }
    \\} else {
    \\  for (int p = lane; p < HALF; p += 32) {
    \\    const float a = float(in_row[2 * p]) * inv * float(nw[2 * p]);
    \\    const float b = float(in_row[2 * p + 1]) * inv * float(nw[2 * p + 1]);
    \\    const float freq = metal::exp(-log_theta * (2.0f * float(p) / float(D)));
    \\    const float ang = pos * freq;
    \\    const float ca = metal::cos(ang);
    \\    const float sa = metal::sin(ang);
    \\    dst[2 * p] = T(a * ca - b * sa);
    \\    dst[2 * p + 1] = T(b * ca + a * sa);
    \\  }
    \\}
;

const QkvNormRopeCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    trad: c_int,
};

var g_qkv_rope_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_qkv_rope_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_qkv_rope_cfgs: std.AutoHashMapUnmanaged(QkvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getQkvNormRopeKernelAndCfg(
    key: QkvNormRopeCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_qkv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_qkv_rope_mu);

    const kern = g_qkv_rope_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "qkv", "q_norm", "k_norm", "pos_arr", "fmeta" };
        const outs = [_][*:0]const u8{ "q_out", "k_out", "v_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_qkv_norm_rope", iv, ov, DFLASH_QKV_NORM_ROPE_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_qkv_rope_kern = k;
        break :blk_k k;
    };

    const cfg = g_qkv_rope_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.hq, key.b, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.hkv, key.b, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.hkv, key.b, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 32, key.b, key.hq + 2 * key.hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "B", key.b));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", key.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", key.hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", key.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRAD", key.trad));
        try g_qkv_rope_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn dflashQkvNormRopeFused(
    qkv: Array, // [1, B, (HQ + 2*HKV) * D]
    q_norm: Array, // [D]
    k_norm: Array, // [D]
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    rope_offset: usize,
    rope_traditional: bool,
    s: Stream,
) !struct { q: Array, k: Array, v: Array } {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const qsh = mlx.getShape(qkv);
    const b_len = qsh[1];
    const dt = mlx.mlx_array_dtype(qkv);
    const qn_cast = try toDtypeLike(q_norm, qkv, s);
    defer _ = mlx.mlx_array_free(qn_cast);
    const kn_cast = try toDtypeLike(k_norm, qkv, s);
    defer _ = mlx.mlx_array_free(kn_cast);

    const pos_i32: i32 = @intCast(rope_offset);
    const pos_arr = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);
    const fmeta_vals = [_]f32{ eps, @floatCast(@log(@as(f64, rope_theta))) };
    const fmeta_arr = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(fmeta_arr);

    const kc = try getQkvNormRopeKernelAndCfg(.{
        .dt = dt,
        .b = b_len,
        .hq = @intCast(n_q_heads),
        .hkv = @intCast(n_kv_heads),
        .d = @intCast(head_dim),
        .trad = if (rope_traditional) 1 else 0,
    });
    const ins = [_]Array{ qkv, qn_cast, kn_cast, pos_arr, fmeta_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var q_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_out);
    var k_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_out);
    var v_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_out);
    try mlx.check(mlx.mlx_vector_array_get(&q_out, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&k_out, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v_out, outs, 2));
    return .{ .q = q_out, .k = k_out, .v = v_out };
}

const DFLASH_KV_NORM_ROPE_SOURCE: [*:0]const u8 =
    \\const int lane = int(thread_position_in_threadgroup.x);
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int gh = int(threadgroup_position_in_grid.z);
    \\const int B_len = pos_arr[1];
    \\const int total_dim = 2 * HKV * D;
    \\const device T* in_row = kv + size_t(t) * total_dim + size_t(gh) * D;
    \\if (gh >= HKV) {
    \\  const int vh = gh - HKV;
    \\  device T* dst = v_out + (size_t(vh) * B_len + size_t(t)) * D;
    \\  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
    \\  return;
    \\}
    \\device T* dst = k_out + (size_t(gh) * B_len + size_t(t)) * D;
    \\float ss = 0.0f;
    \\for (int i = lane; i < D; i += 32) {
    \\  const float v = float(in_row[i]);
    \\  ss += v * v;
    \\}
    \\ss = simd_sum(ss);
    \\const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
    \\const float pos = float(pos_arr[0] + t);
    \\const float log_theta = fmeta[1];
    \\constexpr int HALF = D / 2;
    \\if (TRAD == 0) {
    \\  for (int i = lane; i < HALF; i += 32) {
    \\    const float a = float(in_row[i]) * inv * float(k_norm[i]);
    \\    const float b = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
    \\    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    \\    const float ang = pos * freq;
    \\    const float ca = metal::cos(ang);
    \\    const float sa = metal::sin(ang);
    \\    dst[i] = T(a * ca - b * sa);
    \\    dst[i + HALF] = T(b * ca + a * sa);
    \\  }
    \\} else {
    \\  for (int p = lane; p < HALF; p += 32) {
    \\    const float a = float(in_row[2 * p]) * inv * float(k_norm[2 * p]);
    \\    const float b = float(in_row[2 * p + 1]) * inv * float(k_norm[2 * p + 1]);
    \\    const float freq = metal::exp(-log_theta * (2.0f * float(p) / float(D)));
    \\    const float ang = pos * freq;
    \\    const float ca = metal::cos(ang);
    \\    const float sa = metal::sin(ang);
    \\    dst[2 * p] = T(a * ca - b * sa);
    \\    dst[2 * p + 1] = T(b * ca + a * sa);
    \\  }
    \\}
;

const KvNormRopeCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    hkv: c_int,
    d: c_int,
    trad: c_int,
};

var g_kv_rope_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_kv_rope_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_kv_rope_cfgs: std.AutoHashMapUnmanaged(KvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn makeKvNormRopeCfg(key: KvNormRopeCfgKey) !mlx.mlx_fast_metal_kernel_config {
    const c_new = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.hkv, key.b, key.d }, 4, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.hkv, key.b, key.d }, 4, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 32, key.b, 2 * key.hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", key.hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", key.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRAD", key.trad));
    return c_new;
}

fn getKvNormRopeKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    return g_kv_rope_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "kv", "k_norm", "pos_arr", "fmeta" };
        const outs = [_][*:0]const u8{ "k_out", "v_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_kv_norm_rope", iv, ov, DFLASH_KV_NORM_ROPE_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_kv_rope_kern = k;
        break :blk_k k;
    };
}

fn getCachedKvNormRopeCfg(key: KvNormRopeCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    return g_kv_rope_cfgs.get(key) orelse blk_c: {
        const c_new = try makeKvNormRopeCfg(key);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try g_kv_rope_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };
}

pub fn dflashKvNormRopeFused(
    kv: Array, // [1, B, 2 * HKV * D]
    k_norm: Array, // [D]
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    rope_offset: usize,
    rope_traditional: bool,
    s: Stream,
) !struct { k: Array, v: Array } {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const ksh = mlx.getShape(kv);
    const b_len = ksh[1];
    const dt = mlx.mlx_array_dtype(kv);
    const kn_cast = try toDtypeLike(k_norm, kv, s);
    defer _ = mlx.mlx_array_free(kn_cast);

    const pos_vals = [_]i32{ @intCast(rope_offset), b_len };
    const pos_arr = mlx.mlx_array_new_data(&pos_vals, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);
    const fmeta_vals = [_]f32{ eps, @floatCast(@log(@as(f64, rope_theta))) };
    const fmeta_arr = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(fmeta_arr);

    const key: KvNormRopeCfgKey = .{
        .dt = dt,
        .b = b_len,
        .hkv = @intCast(n_kv_heads),
        .d = @intCast(head_dim),
        .trad = if (rope_traditional) 1 else 0,
    };
    const kern = try getKvNormRopeKernel();
    const cfg = if (b_len <= 16) try getCachedKvNormRopeCfg(key) else try makeKvNormRopeCfg(key);
    defer if (b_len > 16) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };

    const ins = [_]Array{ kv, kn_cast, pos_arr, fmeta_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, vec, cfg, s));

    var k_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_out);
    var v_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_out);
    try mlx.check(mlx.mlx_vector_array_get(&k_out, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&v_out, outs, 1));
    return .{ .k = k_out, .v = v_out };
}

const DFLASH_SWIGLU_SOURCE: [*:0]const u8 =
    \\uint idx = thread_position_in_grid.x;
    \\if (idx >= uint(B * I)) return;
    \\const int t = int(idx) / I, c = int(idx) % I;
    \\const float g = float(gu[size_t(t) * (2 * I) + c]);
    \\const float u = float(gu[size_t(t) * (2 * I) + I + c]);
    \\act[idx] = T((g / (1.0f + metal::exp(-g))) * u);
;

const SwigluCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    inter: c_int,
};

var g_swiglu_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_swiglu_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_swiglu_cfgs: std.AutoHashMapUnmanaged(SwigluCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getSwigluKernelAndCfg(
    key: SwigluCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_swiglu_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_swiglu_mu);

    const kern = g_swiglu_kern orelse blk_k: {
        const ins = [_][*:0]const u8{"gu"};
        const outs = [_][*:0]const u8{"act"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_swiglu", iv, ov, DFLASH_SWIGLU_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_swiglu_kern = k;
        break :blk_k k;
    };

    const cfg = g_swiglu_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.b, key.inter }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.b * key.inter, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "B", key.b));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "I", key.inter));
        try g_swiglu_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn dflashSwigluFused(gu: Array, s: Stream) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const sh = mlx.getShape(gu);
    const inter = @divExact(sh[2], 2);
    const dt = mlx.mlx_array_dtype(gu);
    const kc = try getSwigluKernelAndCfg(.{ .dt = dt, .b = sh[1], .inter = inter });
    const ins = [_]Array{gu};
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

const DFLASH_EDGES_PROBS_SOURCE: [*:0]const u8 =
    \\const int lane = int(thread_position_in_threadgroup.x);
    \\const int i = int(threadgroup_position_in_grid.x);
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const size_t out_base = (size_t(t) * K + size_t(i)) * K;
    \\if (t == 0 && i > 0) {
    \\  for (int j = lane; j < K; j += 32) probs[out_base + j] = 0.0f;
    \\  return;
    \\}
    \\const int prev_tok = (t == 0) ? anchor[0] : cands[(t - 1) * K + i];
    \\const device T* p_row = pred + size_t(prev_tok) * RANK;
    \\const device T* h_row = hp + size_t(t) * RANK;
    \\threadgroup float sc[64];
    \\for (int j = 0; j < K; ++j) {
    \\  const int cand_tok = cands[t * K + j];
    \\  const device T* s_row = succ + size_t(cand_tok) * RANK;
    \\  float acc = 0.0f;
    \\  for (int r = lane; r < RANK; r += 32) {
    \\    const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    \\    acc += ph * float(s_row[r]);
    \\  }
    \\  const float edge = simd_sum(acc);
    \\  if (lane == 0) sc[j] = unary[t * K + j] + edge;
    \\}
    \\if (lane == 0) {
    \\  float m_val = -INFINITY;
    \\  for (int j = 0; j < K; ++j) {
    \\    const float c = sc[j];
    \\    if (metal::isfinite(c) && c > m_val) m_val = c;
    \\  }
    \\  if (!metal::isfinite(m_val) || m_val <= -1e30f) {
    \\    for (int j = 0; j < K; ++j) probs[out_base + j] = 0.0f;
    \\  } else {
    \\    float sum_e = 0.0f;
    \\    for (int j = 0; j < K; ++j) {
    \\      const float c = sc[j];
    \\      const float e = metal::isfinite(c) ? metal::exp(c - m_val) : 0.0f;
    \\      sc[j] = e;
    \\      sum_e += e;
    \\    }
    \\    float mass = 1.0f;
    \\    if (TRUE_MASS != 0) {
    \\      float um = 0.0f;
    \\      for (int j = 0; j < K; ++j) {
    \\        const float u = unary[t * K + j];
    \\        if (metal::isfinite(u)) um += metal::exp(u);
    \\      }
    \\      mass = min(1.0f, um);
    \\    }
    \\    const float inv_s = (sum_e > 0.0f && metal::isfinite(sum_e)) ? (mass / sum_e) : 0.0f;
    \\    for (int j = 0; j < K; ++j) probs[out_base + j] = sc[j] * inv_s;
    \\  }
    \\}
;

const EdgesProbsCfgKey = struct {
    dt: mlx.mlx_dtype,
    r: c_int,
    k: c_int,
    rank: c_int,
    true_mass: c_int,
};

var g_edges_probs_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_edges_probs_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_edges_probs_cfgs: std.AutoHashMapUnmanaged(EdgesProbsCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getEdgesProbsKernelAndCfg(
    key: EdgesProbsCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_edges_probs_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_edges_probs_mu);

    const kern = g_edges_probs_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred", "succ", "anchor" };
        const outs = [_][*:0]const u8{"probs"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_edges_probs", iv, ov, DFLASH_EDGES_PROBS_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_edges_probs_kern = k;
        break :blk_k k;
    };

    const cfg = g_edges_probs_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.r, key.k, key.k }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.k * 32, key.r, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "R", key.r));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "RANK", key.rank));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRUE_MASS", key.true_mass));
        try g_edges_probs_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn dflashEdgesProbsFused(
    cands_flat: Array, // [r * k] int32
    unary_flat: Array, // [r * k] float32
    hp: Array, // [1, r, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_id: u32,
    r: usize,
    k: usize,
    s: Stream,
) !Array {
    return dflashEdgesProbsFusedWithMass(cands_flat, unary_flat, hp, pred_codebook, succ_codebook, anchor_id, r, k, false, s);
}

pub fn dflashEdgesProbsFusedWithMass(
    cands_flat: Array, // [r * k] int32
    unary_flat: Array, // [r * k] float32
    hp: Array, // [1, r, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_id: u32,
    r: usize,
    k: usize,
    true_mass: bool,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (r == 0 or k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;
    const hp_cast = try toDtypeLike(hp, pred_codebook, s);
    defer _ = mlx.mlx_array_free(hp_cast);
    const succ_cast = try toDtypeLike(succ_codebook, pred_codebook, s);
    defer _ = mlx.mlx_array_free(succ_cast);
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    const rank = mlx.getShape(hp_cast)[2];
    const dt = mlx.mlx_array_dtype(pred_codebook);
    const kc = try getEdgesProbsKernelAndCfg(.{
        .dt = dt,
        .r = @intCast(r),
        .k = @intCast(k),
        .rank = rank,
        .true_mass = if (true_mass) 1 else 0,
    });
    const ins = [_]Array{ cands_flat, unary_flat, hp_cast, pred_codebook, succ_cast, aid_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var probs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_vector_array_get(&probs, outs, 0));
    return probs;
}

pub fn buildBestFirstTree(
    anchor_token: u32,
    cands: []const i32,
    probs: []const f32,
    r: usize,
    k: usize,
    w: usize,
    max_children: usize,
    stops: []const u32,
) Dflash2State.TreeResult {
    return buildBestFirstTreeCalib(anchor_token, cands, probs, r, k, w, max_children, stops, 1.0, 1.0);
}

pub fn buildBestFirstTreeCalib(
    anchor_token: u32,
    cands: []const i32,
    probs: []const f32,
    r: usize,
    k: usize,
    w: usize,
    max_children: usize,
    stops: []const u32,
    slope: f32,
    decay: f32,
) Dflash2State.TreeResult {
    return buildBestFirstTreeEv(anchor_token, cands, probs, r, k, w, max_children, stops, slope, decay, 0.0, 9.0, 2);
}

pub fn buildBestFirstTreeEv(
    anchor_token: u32,
    cands: []const i32,
    probs: []const f32,
    r: usize,
    k: usize,
    w: usize,
    max_children: usize,
    stops: []const u32,
    slope: f32,
    decay: f32,
    ev_step_ms: f32,
    ev_base_ms: f32,
    ev_min_w: usize,
) Dflash2State.TreeResult {
    const target_w = @min(@max(w, 1), max_block_size);
    var res: Dflash2State.TreeResult = .{ .len = 1 };
    res.tokens[0] = anchor_token;
    res.parents[0] = -1;
    res.is_stop[0] = false;

    var depth: [max_block_size]usize = @splat(0);
    var cand_slot: [max_block_size]usize = @splat(0);
    var scores: [max_block_size]f64 = @splat(0.0);
    var child_cnt: [max_block_size]usize = @splat(0);
    scores[0] = 1.0;
    var ev_sum: f64 = 1.0;

    const no_calib = (slope == 1.0 and decay == 1.0);
    const slope_f64: f64 = @floatCast(slope);
    const decay_f64: f64 = @floatCast(decay);

    while (res.len < target_w) {
        var found = false;
        var best_u: usize = 0;
        var best_j: usize = 0;
        var best_tok: u32 = 0;
        var best_sc: f64 = -1.0;

        for (0..res.len) |u| {
            const d = depth[u];
            if (d >= r or res.is_stop[u] or child_cnt[u] >= max_children) continue;
            const row_off = (d * k + cand_slot[u]) * k;
            const u_i32: i32 = @intCast(u);
            for (0..k) |j| {
                const tok: u32 = @intCast(cands[d * k + j]);
                var dup = false;
                for (1..res.len) |ci| {
                    if (res.parents[ci] == u_i32 and res.tokens[ci] == tok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const p_raw: f64 = @floatCast(probs[row_off + j]);
                if (!std.math.isFinite(p_raw) or p_raw <= 0.0) continue;
                const edge_w: f64 = if (no_calib)
                    p_raw
                else
                    std.math.pow(f64, @max(p_raw, 1e-12), slope_f64) * (if (d > 0) decay_f64 else 1.0);
                const sc = scores[u] * edge_w;
                if (!found or sc > best_sc) {
                    found = true;
                    best_u = u;
                    best_j = j;
                    best_tok = tok;
                    best_sc = sc;
                }
            }
        }
        if (!found) break;
        if (ev_step_ms > 0.0 and res.len >= ev_min_w) {
            const cur_cost = @as(f64, ev_base_ms) + @as(f64, @floatFromInt(res.len)) * @as(f64, ev_step_ms);
            const min_gain = (ev_sum * @as(f64, ev_step_ms)) / cur_cost;
            if (best_sc < min_gain) break;
        }

        const idx = res.len;
        res.tokens[idx] = best_tok;
        res.parents[idx] = @intCast(best_u);
        res.is_stop[idx] = (std.mem.indexOfScalar(u32, stops, best_tok) != null);
        depth[idx] = depth[best_u] + 1;
        cand_slot[idx] = best_j;
        scores[idx] = best_sc;
        child_cnt[idx] = 0;
        child_cnt[best_u] += 1;
        ev_sum += best_sc;
        res.len += 1;
    }
    return res;
}

fn makePrewarmZeros(shape: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, @intCast(shape.len), dt, s));
    return out;
}

fn prewarmDflash2Psos(cfg: *const Dflash2Config, sel_opt: ?*const CandidateSelector, s: Stream) !void {
    if (!mlx.streamIsGpu(s)) return;
    var eff_drafts = maxDraftTokens(cfg.draftCount());
    const tw = treeWidth();
    if (tw > 1) eff_drafts = @min(eff_drafts, tw -| 1);
    if (eff_drafts == 0) return;

    const is_causal = causalEnabled(cfg.is_causal);
    const q_len: c_int = if (is_causal) @intCast(1 + eff_drafts) else @intCast(cfg.block_size);
    const h_dim: c_int = @intCast(cfg.hidden_size);
    const hq: c_int = @intCast(cfg.num_attention_heads);
    const hkv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const inter: c_int = @intCast(cfg.intermediate_size);
    const dt: mlx.mlx_dtype = .bfloat16;

    var free_list: [40]Array = @splat(.{ .ctx = null });
    var free_n: usize = 0;
    defer for (free_list[0..free_n]) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    var eval_list: [24]Array = @splat(.{ .ctx = null });
    var eval_n: usize = 0;

    if (fusedConvEnabled() and cfg.conv_kernel_size > 0) {
        const ks: c_int = @intCast(cfg.conv_kernel_size);
        const gs: c_int = @intCast(cfg.conv_group_size);
        if (gs > 0 and @rem(h_dim, gs) == 0) {
            const groups = @divExact(h_dim, gs);
            const x_pw = try makePrewarmZeros(&[_]c_int{ 1, q_len, h_dim }, dt, s);
            free_list[free_n] = x_pw;
            free_n += 1;
            const d_pw = try makePrewarmZeros(&[_]c_int{ 1, q_len, 2 * ks * groups }, dt, s);
            free_list[free_n] = d_pw;
            free_n += 1;
            const b_pw = try makePrewarmZeros(&[_]c_int{ 2, ks, h_dim }, dt, s);
            free_list[free_n] = b_pw;
            free_n += 1;

            inline for (.{ 0, 1 }) |st| {
                if (try dynConvV2Fused(x_pw, d_pw, b_pw, x_pw, st, cfg.conv_kernel_size, cfg.conv_group_size, s)) |y| {
                    free_list[free_n] = y;
                    free_n += 1;
                    eval_list[eval_n] = y;
                    eval_n += 1;
                }
            }
        }
    }

    if (fusedQkvRopeEnabled() and cfg.head_dim % 2 == 0) {
        const qkv_pw = try makePrewarmZeros(&[_]c_int{ 1, q_len, hq * hd + 2 * hkv * hd }, dt, s);
        free_list[free_n] = qkv_pw;
        free_n += 1;
        const nw_pw = try makePrewarmZeros(&[_]c_int{hd}, dt, s);
        free_list[free_n] = nw_pw;
        free_n += 1;
        const qkv_out = try dflashQkvNormRopeFused(qkv_pw, nw_pw, nw_pw, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, 64, cfg.rope_traditional, s);
        inline for (.{ qkv_out.q, qkv_out.k, qkv_out.v }) |arr| {
            free_list[free_n] = arr;
            free_n += 1;
            eval_list[eval_n] = arr;
            eval_n += 1;
        }
    }

    if (fusedCtxKvEnabled() and cfg.head_dim % 2 == 0) {
        const kv_pw = try makePrewarmZeros(&[_]c_int{ 1, 4, 2 * hkv * hd }, dt, s);
        free_list[free_n] = kv_pw;
        free_n += 1;
        const kn_pw = try makePrewarmZeros(&[_]c_int{hd}, dt, s);
        free_list[free_n] = kn_pw;
        free_n += 1;
        const kv_out = try dflashKvNormRopeFused(kv_pw, kn_pw, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, 64, cfg.rope_traditional, s);
        inline for (.{ kv_out.k, kv_out.v }) |arr| {
            free_list[free_n] = arr;
            free_n += 1;
            eval_list[eval_n] = arr;
            eval_n += 1;
        }
    }

    if ((naxAttnEnabled() or fusedAttnEnabled()) and
        cfg.head_dim % 8 == 0 and
        @rem(hq, hkv) == 0 and
        @divExact(hq, hkv) <= 8)
    {
        const q_pw = try makePrewarmZeros(&[_]c_int{ 1, hq, q_len, hd }, dt, s);
        free_list[free_n] = q_pw;
        free_n += 1;
        const kb_pw = try makePrewarmZeros(&[_]c_int{ 1, hkv, q_len, hd }, dt, s);
        free_list[free_n] = kb_pw;
        free_n += 1;
        const kc_pw = try makePrewarmZeros(&[_]c_int{ 1, hkv, 64, hd }, dt, s);
        free_list[free_n] = kc_pw;
        free_n += 1;
        const use_nax_pw = naxAttnEnabled() and tnx.nax() and hd == 128 and q_len <= 16;
        const a_out = if (use_nax_pw)
            try dflashAttnNax(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, is_causal, s)
        else if (fusedAttnEnabled() and q_len <= 8)
            try dflashAttnFused(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, is_causal, s)
        else
            null;
        if (a_out) |ao| {
            free_list[free_n] = ao;
            free_n += 1;
            eval_list[eval_n] = ao;
            eval_n += 1;
        }
    }

    if (fusedSwigluEnabled()) {
        const gu_pw = try makePrewarmZeros(&[_]c_int{ 1, q_len, 2 * inter }, dt, s);
        free_list[free_n] = gu_pw;
        free_n += 1;
        const s_out = try dflashSwigluFused(gu_pw, s);
        free_list[free_n] = s_out;
        free_n += 1;
        eval_list[eval_n] = s_out;
        eval_n += 1;
    }

    if (sel_opt) |sel| {
        const k: usize = @min(@as(usize, cfg.selector_top_k), 64);
        if (k > 0 and (tw > 1 or fusedSelEnabled())) {
            const cands_pw = try makePrewarmZeros(&[_]c_int{@intCast(eff_drafts * k)}, .int32, s);
            free_list[free_n] = cands_pw;
            free_n += 1;
            const unary_pw = try makePrewarmZeros(&[_]c_int{@intCast(eff_drafts * k)}, .float32, s);
            free_list[free_n] = unary_pw;
            free_n += 1;
            const psh = mlx.getShape(sel.predecessor_codebook);
            const rank = psh[1];
            const cb_dt = mlx.mlx_array_dtype(sel.predecessor_codebook);
            const hp_pw = try makePrewarmZeros(&[_]c_int{ 1, @intCast(eff_drafts), rank }, cb_dt, s);
            free_list[free_n] = hp_pw;
            free_n += 1;

            if (tw > 1) {
                const p_out = try dflashEdgesProbsFusedWithMass(cands_pw, unary_pw, hp_pw, sel.predecessor_codebook, sel.successor_codebook, 0, eff_drafts, k, trueMassEnabled(), s);
                free_list[free_n] = p_out;
                free_n += 1;
                eval_list[eval_n] = p_out;
                eval_n += 1;
            } else if (fusedSelEnabled()) {
                var tmp_toks: [max_block_size]u32 = @splat(0);
                try greedySelectFused(cands_pw, unary_pw, hp_pw, sel.predecessor_codebook, sel.successor_codebook, 0, eff_drafts, k, tmp_toks[0..eff_drafts], s);
            }
        }
        if (cfg.selector_top_k > 0 and cfg.selector_top_k <= 32 and cfg.vocab_size >= 256 * cfg.selector_top_k) {
            const tk_logits = try makePrewarmZeros(&[_]c_int{ 1, @intCast(eff_drafts), @intCast(cfg.vocab_size) }, dt, s);
            free_list[free_n] = tk_logits;
            free_n += 1;
            if (try topKRows(tk_logits, @intCast(cfg.selector_top_k), s)) |tk_out| {
                inline for (tk_out) |arr| {
                    free_list[free_n] = arr;
                    free_n += 1;
                    eval_list[eval_n] = arr;
                    eval_n += 1;
                }
            }
        }
    }

    if (eval_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(eval_list[0..eval_n].ptr, eval_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
    _ = mlx.mlx_clear_cache();
}

// ── Top-K Kernel & Candidate Selector ──

const TOPK_SOURCE: [*:0]const u8 =
    \\constexpr int NT = 256, NSG = NT / 32;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const device T* x = logits + size_t(row) * V;
    \\float v[K];
    \\int id[K];
    \\for (int j = 0; j < K; ++j) { v[j] = -INFINITY; id[j] = 0; }
    \\for (int i = int(tid); i < V; i += NT) {
    \\  float c = float(x[i]);
    \\  if (!(c > v[K - 1])) continue;
    \\  int ci = i;
    \\  for (int j = 0; j < K; ++j) {
    \\    const bool gt = c > v[j];
    \\    const float tv = v[j]; const int ti = id[j];
    \\    v[j] = gt ? c : tv; id[j] = gt ? ci : ti;
    \\    c = gt ? tv : c; ci = gt ? ti : ci;
    \\  }
    \\}
    \\threadgroup float sv[NSG * K];
    \\threadgroup int si[NSG * K];
    \\for (int r = 0; r < K; ++r) {
    \\  const float best = simd_max(v[0]);
    \\  const uint win = simd_min(v[0] == best ? lane : 64u);
    \\  const int bid = simd_shuffle(id[0], ushort(win));
    \\  if (lane == 0) { sv[sg * K + r] = best; si[sg * K + r] = bid; }
    \\  if (lane == win) { for (int j = 0; j + 1 < K; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; } v[K - 1] = -INFINITY; }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg != 0) return;
    \\for (int j = 0; j < K; ++j) { v[j] = lane < NSG ? sv[lane * K + j] : -INFINITY; id[j] = lane < NSG ? si[lane * K + j] : 0; }
    \\for (int r = 0; r < K; ++r) {
    \\  const float best = simd_max(v[0]);
    \\  const uint win = simd_min(v[0] == best ? lane : 64u);
    \\  const int bid = simd_shuffle(id[0], ushort(win));
    \\  if (lane == 0) { idx[row * K + r] = bid; val[row * K + r] = best; }
    \\  if (lane == win) { for (int j = 0; j + 1 < K; ++j) { v[j] = v[j + 1]; id[j] = id[j + 1]; } v[K - 1] = -INFINITY; }
    \\}
;

const TopKCfgKey = struct {
    m: c_int,
    v: c_int,
    k: c_int,
    dt: mlx.mlx_dtype,
};

var g_topk_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_topk_cfgs: std.AutoHashMapUnmanaged(TopKCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getTopKKernelAndCfg(
    key: TopKCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_topk_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_topk_mu);

    const kern = g_topk_kernel orelse blk_k: {
        const ins = [_][*:0]const u8{"logits"};
        const outs = [_][*:0]const u8{ "idx", "val" };
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_topk_rows", in_vec, out_vec, TOPK_SOURCE, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_topk_kernel = k_new;
        break :blk_k k_new;
    };

    const cfg = g_topk_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.m, key.k }, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.m, key.k }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try g_topk_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn topKRows(logits: Array, k: usize, s: Stream) !?[2]Array {
    if (!mlx.streamIsGpu(s) or k == 0 or k > 32) return null;
    const sh = mlx.getShape(logits);
    const dt = mlx.mlx_array_dtype(logits);
    if (sh.len != 3 or sh[0] != 1 or sh[2] < 256 * @as(c_int, @intCast(k)) or (dt != .bfloat16 and dt != .float16 and dt != .float32)) {
        return null;
    }
    const kc = try getTopKKernelAndCfg(.{ .m = sh[1], .v = sh[2], .k = @intCast(k), .dt = dt });
    const ins = [_]Array{logits};
    const vec = mlx.mlx_vector_array_new_data(&ins, 1);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var out: [2]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (out) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try mlx.check(mlx.mlx_vector_array_get(&out[0], outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out[1], outs, 1));
    return out;
}

pub fn applyLogitTransforms(logits: Array, multiplier: f32, softcap: f32, s: Stream) !Array {
    const dt = mlx.mlx_array_dtype(logits);
    var cur = try cmm.cloneArr(logits);
    errdefer _ = mlx.mlx_array_free(cur);
    if (multiplier != 1.0) {
        const mul_s = try cmm.scalarOf(multiplier, dt, s);
        defer _ = mlx.mlx_array_free(mul_s);
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, cur, mul_s, s));
        _ = mlx.mlx_array_free(cur);
        cur = scaled;
        scaled = .{ .ctx = null };
    }
    if (softcap > 0.0) {
        const inv_s = try cmm.scalarOf(1.0 / softcap, dt, s);
        defer _ = mlx.mlx_array_free(inv_s);
        const cap_s = try cmm.scalarOf(softcap, dt, s);
        defer _ = mlx.mlx_array_free(cap_s);
        var normed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(normed);
        try mlx.check(mlx.mlx_multiply(&normed, cur, inv_s, s));
        var squashed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(squashed);
        try mlx.check(mlx.mlx_tanh(&squashed, normed, s));
        var capped = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(capped);
        try mlx.check(mlx.mlx_multiply(&capped, squashed, cap_s, s));
        _ = mlx.mlx_array_free(cur);
        cur = capped;
        capped = .{ .ctx = null };
    }
    return cur;
}

fn applySuppressMask(logits: Array, mask_arr: Array, vocab: u32, s: Stream) !Array {
    const msh = mlx.getShape(mask_arr);
    const v_c: c_int = @intCast(vocab);
    if (mlx.mlx_array_dtype(mask_arr) != .bool_ or msh.len != 1 or msh[0] < v_c) {
        return try cmm.cloneArr(logits);
    }
    var use_mask = mask_arr;
    var mask_owned = false;
    defer if (mask_owned) {
        _ = mlx.mlx_array_free(use_mask);
    };
    if (msh[0] > v_c) {
        use_mask = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(use_mask);
        try mlx.check(mlx.mlx_slice(&use_mask, mask_arr, &[_]c_int{0}, 1, &[_]c_int{v_c}, 1, &[_]c_int{1}, 1, s));
        mask_owned = true;
    }
    const ninf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(logits), s);
    defer _ = mlx.mlx_array_free(ninf);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_where(&out, use_mask, ninf, logits, s));
    return out;
}

fn greedyDraftNoSelector(
    draft_hidden: Array, // [1, m, hidden]
    vocab: u32,
    lm_head: *const LinearWeight,
    q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
    suppress_mask: ?Array,
    s: Stream,
) !Array {
    const sm_opt: ?Array = if (suppress_mask) |sm| (if (sm.ctx != null) sm else null) else null;
    if (q2HeadEnabled()) {
        if (q2_draft_head) |q2w| {
            if (try h8l.greedyArgmaxQ2G64RerankHint8(draft_hidden, q2w, lm_head, @intCast(vocab), sm_opt, s)) |picks| {
                return picks;
            }
        }
    }
    if (try h8l.greedyArgmaxHint8(draft_hidden, lm_head, sm_opt, s)) |picks| {
        return picks;
    }
    const logits = try h8l.matmul(draft_hidden, lm_head, null, s);
    defer _ = mlx.mlx_array_free(logits);
    var masked = logits;
    var masked_owned = false;
    defer if (masked_owned) {
        _ = mlx.mlx_array_free(masked);
    };
    if (sm_opt) |sm| {
        masked = try applySuppressMask(logits, sm, vocab, s);
        masked_owned = true;
    }
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_argmax_axis(&idx, masked, -1, false, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const m = mlx.getShape(draft_hidden)[1];
    try mlx.check(mlx.mlx_reshape(&flat, idx, &[_]c_int{m}, 1, s));
    var idx_i32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(idx_i32);
    try mlx.check(mlx.mlx_astype(&idx_i32, flat, .int32, s));
    return idx_i32;
}

fn computeTopKFromLogits(
    draft_logits: Array, // [1, m, vocab]
    top_k: u32,
    s: Stream,
) !struct { ids: Array, logprobs: Array, k: usize } {
    const dl_shape = mlx.getShape(draft_logits);
    const m: usize = @intCast(dl_shape[1]);
    const vocab: c_int = dl_shape[2];
    const k: usize = @min(@as(usize, top_k), @as(usize, @intCast(vocab)));
    if (k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;

    if (try topKRows(draft_logits, k, s)) |top| {
        return .{ .ids = top[0], .logprobs = top[1], .k = k };
    }

    var cands_i32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cands_i32);
    var unary_f32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(unary_f32);
    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, draft_logits, vocab - @as(c_int, @intCast(k)), 2, s));
    var cands_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_raw);
    try mlx.check(mlx.mlx_slice(
        &cands_raw,
        part,
        &[_]c_int{ 0, 0, vocab - @as(c_int, @intCast(k)) },
        3,
        &[_]c_int{ 1, @intCast(m), vocab },
        3,
        &[_]c_int{ 1, 1, 1 },
        3,
        s,
    ));
    try mlx.check(mlx.mlx_astype(&cands_i32, cands_raw, .int32, s));
    var unary = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary);
    try mlx.check(mlx.mlx_take_along_axis(&unary, draft_logits, cands_i32, 2, s));
    try mlx.check(mlx.mlx_astype(&unary_f32, unary, .float32, s));
    return .{ .ids = cands_i32, .logprobs = unary_f32, .k = k };
}

fn selectDraftTokens(
    allocator: std.mem.Allocator,
    sel: *const CandidateSelector,
    top_k: u32,
    draft_hidden: Array, // [1, m, hidden]
    draft_logits: Array, // [1, m, vocab]
    anchor_id: u32,
    use_viterbi: bool,
    out_tokens: []u32,
    s: Stream,
) !void {
    const m: usize = @intCast(mlx.getShape(draft_logits)[1]);
    const top = try computeTopKFromLogits(draft_logits, top_k, s);
    defer {
        _ = mlx.mlx_array_free(top.ids);
        _ = mlx.mlx_array_free(top.logprobs);
    }

    try selectDraftTokensFromTopK(
        allocator,
        sel,
        m,
        top.k,
        top.ids,
        top.logprobs,
        draft_hidden,
        anchor_id,
        use_viterbi,
        out_tokens,
        s,
    );
}

fn selectDraftTokensFromTopK(
    allocator: std.mem.Allocator,
    sel: *const CandidateSelector,
    m: usize,
    k: usize,
    cands_in: Array, // [1, m, k] or [m, k] int32
    unary_in: Array, // [1, m, k] or [m, k] float32
    draft_hidden: Array, // [1, m, hidden]
    anchor_id: u32,
    use_viterbi: bool,
    out_tokens: []u32,
    s: Stream,
) !void {
    if (k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;

    const hp = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
    defer _ = mlx.mlx_array_free(hp);

    var cands_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_flat);
    try mlx.check(mlx.mlx_reshape(&cands_flat, cands_in, &[_]c_int{@intCast(m * k)}, 1, s));

    var unary_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary_flat);
    try mlx.check(mlx.mlx_reshape(&unary_flat, unary_in, &[_]c_int{@intCast(m * k)}, 1, s));

    if (!use_viterbi and fusedSelEnabled() and mlx.streamIsGpu(s)) {
        try greedySelectFused(
            cands_flat,
            unary_flat,
            hp,
            sel.predecessor_codebook,
            sel.successor_codebook,
            anchor_id,
            m,
            k,
            out_tokens,
            s,
        );
        return;
    }

    try selectDraftTokensFromTopKOps(
        allocator,
        sel,
        m,
        k,
        cands_flat,
        unary_flat,
        hp,
        anchor_id,
        use_viterbi,
        out_tokens,
        s,
    );
}

pub fn selectDraftTokensFromTopKOps(
    allocator: std.mem.Allocator,
    sel: *const CandidateSelector,
    m: usize,
    k: usize,
    cands_flat: Array, // [m * k] int32
    unary_flat: Array, // [m * k] float32
    hp: Array, // [1, m, rank]
    anchor_id: u32,
    use_viterbi: bool,
    out_tokens: []u32,
    s: Stream,
) !void {
    const rank: c_int = mlx.getShape(hp)[2];

    var succ_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(succ_rows);
    var pred_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pred_rows);
    {
        var succ_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ_flat);
        try mlx.check(mlx.mlx_take_axis(&succ_flat, sel.successor_codebook, cands_flat, 0, s));
        var pred_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pred_flat);
        try mlx.check(mlx.mlx_take_axis(&pred_flat, sel.predecessor_codebook, cands_flat, 0, s));
        const rows_shape = [_]c_int{ @intCast(m), @intCast(k), rank };
        try mlx.check(mlx.mlx_reshape(&succ_rows, succ_flat, &rows_shape, 3, s));
        try mlx.check(mlx.mlx_reshape(&pred_rows, pred_flat, &rows_shape, 3, s));
    }

    var e0_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e0_f32);
    {
        const aid: i32 = @intCast(anchor_id);
        const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(aid_arr);
        var anchor_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(anchor_row);
        try mlx.check(mlx.mlx_take_axis(&anchor_row, sel.predecessor_codebook, aid_arr, 0, s));

        var h0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h0);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            try mlx.check(mlx.mlx_slice(&cut, hp, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, rank }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&h0, cut, &[_]c_int{ 1, rank }, 2, s));
        }

        var ah = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ah);
        try mlx.check(mlx.mlx_multiply(&ah, anchor_row, h0, s));

        var succ0_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ0_t);
        {
            var succ0 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ0);
            try mlx.check(mlx.mlx_slice(&succ0, succ_rows, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(k), rank }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var succ0_2d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ0_2d);
            try mlx.check(mlx.mlx_reshape(&succ0_2d, succ0, &[_]c_int{ @intCast(k), rank }, 2, s));
            try mlx.check(mlx.mlx_transpose_axes(&succ0_t, succ0_2d, &[_]c_int{ 1, 0 }, 2, s));
        }
        var e0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e0);
        try mlx.check(mlx.mlx_matmul(&e0, ah, succ0_t, s));
        try mlx.check(mlx.mlx_astype(&e0_f32, e0, .float32, s));
    }

    var e_f32: Array = .{ .ctx = null };
    defer if (e_f32.ctx != null) {
        _ = mlx.mlx_array_free(e_f32);
    };
    if (m > 1) {
        var pred_head = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pred_head);
        try mlx.check(mlx.mlx_slice(&pred_head, pred_rows, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(m - 1), @intCast(k), rank }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

        var h_tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h_tail);
        {
            var cut = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cut);
            try mlx.check(mlx.mlx_slice(&cut, hp, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, @intCast(m), rank }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&h_tail, cut, &[_]c_int{ @intCast(m - 1), 1, rank }, 3, s));
        }

        var a_mat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_mat);
        try mlx.check(mlx.mlx_multiply(&a_mat, pred_head, h_tail, s));

        var succ_tail_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(succ_tail_t);
        {
            var succ_tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(succ_tail);
            try mlx.check(mlx.mlx_slice(&succ_tail, succ_rows, &[_]c_int{ 1, 0, 0 }, 3, &[_]c_int{ @intCast(m), @intCast(k), rank }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_transpose_axes(&succ_tail_t, succ_tail, &[_]c_int{ 0, 2, 1 }, 3, s));
        }

        var edge_mat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(edge_mat);
        try mlx.check(mlx.mlx_matmul(&edge_mat, a_mat, succ_tail_t, s));
        e_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&e_f32, edge_mat, .float32, s));
    }

    {
        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, cands_flat);
        _ = mlx.mlx_vector_array_append_value(eval_vec, unary_flat);
        _ = mlx.mlx_vector_array_append_value(eval_vec, e0_f32);
        if (e_f32.ctx != null) _ = mlx.mlx_vector_array_append_value(eval_vec, e_f32);
        try mlx.check(mlx.mlx_eval(eval_vec));
    }

    const cand_data = mlx.mlx_array_data_int32(cands_flat) orelse return error.MlxArrayDataNull;
    const unary_data = mlx.mlx_array_data_float32(unary_flat) orelse return error.MlxArrayDataNull;
    const e0_data = mlx.mlx_array_data_float32(e0_f32) orelse return error.MlxArrayDataNull;
    const e_data: ?[*]const f32 = if (e_f32.ctx != null)
        (mlx.mlx_array_data_float32(e_f32) orelse return error.MlxArrayDataNull)
    else
        null;

    _ = allocator;
    decodeSelectorLattice(
        cand_data[0 .. m * k],
        unary_data[0 .. m * k],
        e0_data[0..k],
        if (e_data) |ed| ed[0 .. (m - 1) * k * k] else &.{},
        m,
        k,
        use_viterbi,
        out_tokens,
    );
}

pub fn decodeSelectorLattice(
    cands: []const i32,
    unary: []const f32,
    e0: []const f32,
    edges: []const f32,
    m: usize,
    k: usize,
    use_viterbi: bool,
    out_tokens: []u32,
) void {
    std.debug.assert(m > 0 and m <= max_block_size and k > 0 and k <= 64);
    std.debug.assert(out_tokens.len >= m);

    if (!use_viterbi) {
        var prev_idx: usize = 0;
        for (0..m) |t| {
            var best_j: usize = 0;
            var best_sc: f32 = -std.math.inf(f32);
            for (0..k) |j| {
                const edge_v = if (t == 0) e0[j] else edges[(t - 1) * k * k + prev_idx * k + j];
                const sc = unary[t * k + j] + edge_v;
                if (std.math.isFinite(sc) and sc > best_sc) {
                    best_sc = sc;
                    best_j = j;
                }
            }
            out_tokens[t] = @intCast(cands[t * k + best_j]);
            prev_idx = best_j;
        }
        return;
    }

    var dp: [max_block_size][64]f32 = undefined;
    var back: [max_block_size][64]u8 = undefined;
    for (0..k) |j| {
        dp[0][j] = unary[j] + e0[j];
        back[0][j] = 0;
    }
    for (1..m) |t| {
        const edge_base = (t - 1) * k * k;
        for (0..k) |j| {
            var best_prev: usize = 0;
            var best_val: f32 = -std.math.inf(f32);
            for (0..k) |i| {
                const v = dp[t - 1][i] + edges[edge_base + i * k + j];
                if (std.math.isFinite(v) and v > best_val) {
                    best_val = v;
                    best_prev = i;
                }
            }
            dp[t][j] = unary[t * k + j] + best_val;
            back[t][j] = @intCast(best_prev);
        }
    }

    var cur_j: usize = 0;
    var best_end: f32 = -std.math.inf(f32);
    for (0..k) |j| {
        const sc = dp[m - 1][j];
        if (std.math.isFinite(sc) and sc > best_end) {
            best_end = sc;
            cur_j = j;
        }
    }
    var rev_t: usize = m;
    while (rev_t > 0) {
        rev_t -= 1;
        out_tokens[rev_t] = @intCast(cands[rev_t * k + cur_j]);
        if (rev_t > 0) cur_j = back[rev_t][cur_j];
    }
}

// ── Unit Tests ──

const testing = std.testing;

test "qwen4_hint8: dflash2 config parser handles Qwen4-35B-A3B-Dflash2 layout" {
    const sample_json =
        \\{
        \\  "hidden_size": 2048,
        \\  "vocab_size": 248320,
        \\  "num_hidden_layers": 5,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "intermediate_size": 6144,
        \\  "rms_norm_eps": 1e-6,
        \\  "sliding_window": 2048,
        \\  "rope_theta": 10000000,
        \\  "rope_is_neox_style": true,
        \\  "is_causal": true,
        \\  "dflash_config": {
        \\    "block_size": 8,
        \\    "target_layer_ids": [19, 23, 27, 31, 35],
        \\    "mask_token_id": 248077,
        \\    "conv_kernel_size": 2,
        \\    "conv_group_size": 16,
        \\    "selector_rank": 256,
        \\    "selector_top_k": 16,
        \\    "output_multiplier": 1.0,
        \\    "final_logit_softcapping": null
        \\  }
        \\}
    ;
    const cfg = try Dflash2Config.parseFromJson(sample_json);
    try testing.expectEqual(@as(u32, 2048), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 5), cfg.num_hidden_layers);
    try testing.expectEqual(@as(u32, 16), cfg.num_attention_heads);
    try testing.expectEqual(@as(u32, 2), cfg.num_key_value_heads);
    try testing.expectEqual(@as(u32, 128), cfg.head_dim);
    try testing.expectEqual(@as(u32, 6144), cfg.intermediate_size);
    try testing.expectEqual(@as(u32, 2048), cfg.sliding_window);
    try testing.expectEqual(@as(u32, 8), cfg.block_size);
    try testing.expectEqual(@as(usize, 7), cfg.draftCount());
    try testing.expectEqual(@as(u32, 248077), cfg.mask_token_id);
    try testing.expectEqualSlices(u32, &[_]u32{ 19, 23, 27, 31, 35 }, cfg.targetLayers());
    try testing.expectEqual(@as(u32, 2), cfg.conv_kernel_size);
    try testing.expectEqual(@as(u32, 16), cfg.conv_group_size);
    try testing.expectEqual(@as(u32, 256), cfg.selector_rank);
    try testing.expectEqual(@as(u32, 16), cfg.selector_top_k);
    try testing.expect(!cfg.rope_traditional);
    try testing.expect(cfg.is_causal);
}

test "qwen4_hint8: dflash2 greedy vs Viterbi selector lattice decode" {
    // 2 positions, top_k=2:
    // Greedy picks tok 10 at t=0 (1.0 + 0.5 = 1.5 > 1.0 + 0.0), then tok 20/21 from 10 (max 1.5 + 0.1 = 1.6 -> total 3.1).
    // Viterbi sees tok 11 -> tok 21 has edge +10.0 (total 1.0 + 0.0 + 10.0 + 1.0 = 12.0).
    const cands = [_]i32{ 10, 11, 20, 21 };
    const unary = [_]f32{ 1.0, 1.0, 1.5, 1.0 };
    const e0 = [_]f32{ 0.5, 0.0 };
    const edges = [_]f32{
        0.1, 0.0,
        0.0, 10.0,
    };

    var greedy_out: [2]u32 = undefined;
    decodeSelectorLattice(&cands, &unary, &e0, &edges, 2, 2, false, &greedy_out);
    try testing.expectEqualSlices(u32, &[_]u32{ 10, 20 }, &greedy_out);

    var vit_out: [2]u32 = undefined;
    decodeSelectorLattice(&cands, &unary, &e0, &edges, 2, 2, true, &vit_out);
    try testing.expectEqualSlices(u32, &[_]u32{ 11, 21 }, &vit_out);
}
