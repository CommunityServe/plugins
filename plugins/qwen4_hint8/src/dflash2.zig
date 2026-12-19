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
const splash_budget_mod = @import("splash_budget.zig");
const precompiled_graph = @import("precompiled_graph.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const max_target_layers: usize = 16;
pub const max_block_size: usize = 32;
pub const max_dflash_batch: usize = 256;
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
var g_bits_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 4|8|16|80
var g_conv_bits_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 4|8|16 (default 16)
var g_chain2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_chain2_min_p7_bits: std.atomic.Value(u64) = .init(std.math.maxInt(u64)); // maxInt=unset, else @bitCast(f64)
var g_chain2_min_step7_bits: std.atomic.Value(u64) = .init(std.math.maxInt(u64)); // maxInt=unset, else @bitCast(f64)
var g_chain2_max_w_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 9..16 (default 15)
var g_chain2_block_causal_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_suffix_ext_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_q2_head_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_max_draft_flag: std.atomic.Value(u32) = .init(0); // 0=unset, else 1..max_block_size or 255=default
var g_q2_head_logged: std.atomic.Value(bool) = .init(false);
var g_viterbi_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(greedy default), 2=on('1')
var g_causal_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=config default, 2=force off('0'), 3=force on('1')
var g_layer_shift_flag: std.atomic.Value(i8) = .init(127); // 127=unset, clamped to -4..4
var g_no_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on('1')
var g_fused_conv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_conv_norm_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_attn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_qkv_rope_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_swiglu_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_tree_w_flag: std.atomic.Value(u32) = .init(255); // 255=unset, 0=off, 2..max_block_size
var g_tree_w_dense_flag: std.atomic.Value(u32) = .init(255); // 255=unset, 0=off(use TREE_W), 2..max_block_size
var g_tree_max_ch_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 1..8 (default 3)
var g_calib_slope_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_calib_decay_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_nax_attn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_nax_attn_wide_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1') for q_len in 9..16 only
var g_nax_swiglu_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_nax_swiglu_logged: std.atomic.Value(bool) = .init(false);
var g_ev_step_ms_bits: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset, else @bitCast(f32)
var g_ev_base_ms_bits: std.atomic.Value(u32) = .init(0); // 0=unset, else @bitCast(f32)
var g_ev_step_dense_ms_bits: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset, else @bitCast(f32) (0.0=off)
var g_ev_base_dense_ms_bits: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset, 0=off(fallback to evBaseMs), else @bitCast(f32)
var g_ev_min_w_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 1..max_block_size (default 2)
var g_df2_inplace_ring_write_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_true_mass_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_fused_ctx_kv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_batch_attn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_batch_splits_fix_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_prof_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_prof_round: std.atomic.Value(u32) = .init(0);
var g_attn_splits_flag: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=auto, >0=splits target
var g_sample_draft_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_df2_batch_ctx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_df2_skip_nospec_ctx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_batch_commit_kv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_group_kv_pool_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_card_q2_draft_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_card_q2_draft_logged: std.atomic.Value(bool) = .init(false);
var g_card_max_draft_flag: std.atomic.Value(u32) = .init(0); // 0=unset, else 1..max_block_size or 255=default
var g_card_no_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_card_true_mass_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_card_sel_top_k_flag: std.atomic.Value(u32) = .init(0); // 0=unset, 255=default, else 1..64
var g_card_fused_sel_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_card_adaptive_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_overlap_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_overlap_1chain_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_overlap_short_ctx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_q4_row_inv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'/default), 2=ctx('1'), 3=ctx+draft('2')
var g_q4_row_inv_logged: std.atomic.Value(bool) = .init(false);
var g_splash_budget_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'/'true')
var g_splash_budget_logged: std.atomic.Value(bool) = .init(false);
var g_splash_fork_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1'/'true')
var g_splash_fork_eps_bits: std.atomic.Value(u32) = .init(std.math.maxInt(u32)); // maxInt=unset, else @bitCast(f32)
var g_splash_fork_logged: std.atomic.Value(bool) = .init(false);
var g_splash_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_splash_budget: splash_budget_mod.VerifyBudget = .{};
var g_splash_costs: splash_budget_mod.StepCosts = .{};
var g_df2_pg_solo_engaged_logged: std.atomic.Value(bool) = .init(false);
var g_df2_pg_solo_fallback_logged: std.atomic.Value(bool) = .init(false);
var g_df2_pg_batch_engaged_logged: std.atomic.Value(bool) = .init(false);
var g_df2_pg_batch_fallback_logged: std.atomic.Value(bool) = .init(false);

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
        if (std.mem.eql(u8, val, "80") or std.ascii.eqlIgnoreCase(val, "hint8") or std.ascii.eqlIgnoreCase(val, "h8") or std.ascii.eqlIgnoreCase(val, "nax")) break :blk 80;
        if (std.mem.eql(u8, val, "8")) break :blk 8;
        if (std.mem.eql(u8, val, "4")) break :blk 4;
        if (std.mem.eql(u8, val, "16")) break :blk 16;
        break :blk if (q4Enabled()) 4 else 16;
    } else (if (q4Enabled()) 4 else 16);
    g_bits_flag.store(bits, .monotonic);
    return bits;
}

/// Pure parser for `MLX_SERVE_QWEN4_DFLASH2_CONV_BITS` (`4`, `8`, `16`; invalid clamped to `16`).
pub fn parseConvBits(raw: []const u8) u32 {
    const val = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.eql(u8, val, "4")) return 4;
    if (std.mem.eql(u8, val, "8")) return 8;
    if (std.mem.eql(u8, val, "16")) return 16;
    return 16;
}

/// Opt-in quantization bit-width for DFlash2 `attention_conv`, `mlp_conv`, and
/// `candidate_selector.hidden_projection` (`MLX_SERVE_QWEN4_DFLASH2_CONV_BITS`, default `16`).
pub fn convQuantBits() u32 {
    const cached = g_conv_bits_flag.load(.monotonic);
    if (cached != 0) return cached;
    const bits: u32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_CONV_BITS")) |raw|
        parseConvBits(std.mem.span(raw))
    else
        16;
    g_conv_bits_flag.store(bits, .monotonic);
    return bits;
}

pub fn setConvQuantBitsOverrideForTest(val: u32) u32 {
    return g_conv_bits_flag.swap(val, .monotonic);
}

/// Guard `conv_bits` against `group_size=64` divisibility on `K`; safely falls back to `16` (BF16).
pub fn effectiveConvQuantBits(req_bits: u32, k_dim: usize) u32 {
    if ((req_bits == 4 or req_bits == 8) and k_dim > 0 and (k_dim % 64) == 0) return req_bits;
    return 16;
}

fn parseEnvBool(raw: []const u8, default_val: bool) bool {
    const val = std.mem.trim(u8, raw, " \t\r\n");
    if (val.len == 0) return default_val;
    if (std.ascii.eqlIgnoreCase(val, "1") or std.ascii.eqlIgnoreCase(val, "true") or
        std.ascii.eqlIgnoreCase(val, "on") or std.ascii.eqlIgnoreCase(val, "yes")) return true;
    if (std.ascii.eqlIgnoreCase(val, "0") or std.ascii.eqlIgnoreCase(val, "false") or
        std.ascii.eqlIgnoreCase(val, "off") or std.ascii.eqlIgnoreCase(val, "no")) return false;
    return default_val;
}

fn envBoolFlag(cache: *std.atomic.Value(u8), env_name: [*:0]const u8, default_val: bool) bool {
    const cached = cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv(env_name)) |raw| parseEnvBool(std.mem.span(raw), default_val) else default_val;
    cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in confidence-gated Chained 2-Pass DFlash2 (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2=1`, default OFF).
pub fn chain2Enabled() bool {
    return envBoolFlag(&g_chain2_flag, "MLX_SERVE_QWEN4_DFLASH2_CHAIN2", false);
}

pub fn setChain2OverrideForTest(mode: u8) u8 {
    return g_chain2_flag.swap(mode, .monotonic);
}

fn envF64Clamped(cache: *std.atomic.Value(u64), env_name: [*:0]const u8, default_val: f64, min_val: f64, max_val: f64) f64 {
    const cached = cache.load(.monotonic);
    if (cached != std.math.maxInt(u64)) return @bitCast(cached);
    const val: f64 = if (std.c.getenv(env_name)) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseFloat(f64, s) catch default_val;
        if (!std.math.isFinite(parsed)) break :blk default_val;
        break :blk std.math.clamp(parsed, min_val, max_val);
    } else default_val;
    var bits: u64 = @bitCast(val);
    if (bits == std.math.maxInt(u64)) bits = @bitCast(default_val);
    cache.store(bits, .monotonic);
    return @bitCast(bits);
}

/// Minimum cumulative score `P_7` at depth-7 leaf to trigger Chained Pass 2 (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_P7`, default `0.30`).
pub fn chain2MinP7() f64 {
    return envF64Clamped(&g_chain2_min_p7_bits, "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_P7", 0.30, 0.0, 1.0);
}

pub fn setChain2MinP7OverrideForTest(bits: u64) u64 {
    return g_chain2_min_p7_bits.swap(bits, .monotonic);
}

/// Minimum step-7 token probability `p_7` to trigger Chained Pass 2 (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_STEP7`, default `0.70`).
pub fn chain2MinStep7() f64 {
    return envF64Clamped(&g_chain2_min_step7_bits, "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_STEP7", 0.70, 0.0, 1.0);
}

pub fn setChain2MinStep7OverrideForTest(bits: u64) u64 {
    return g_chain2_min_step7_bits.swap(bits, .monotonic);
}

/// Max total tree nodes after Pass-2 extension (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W`, default `15`, clamped `9..16`).
pub fn chain2MaxW() usize {
    var cached = g_chain2_max_w_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 15;
            break :blk std.math.clamp(parsed, 9, 16);
        } else 15;
        g_chain2_max_w_flag.store(cached, .monotonic);
    }
    return @intCast(cached);
}

pub fn setChain2MaxWOverrideForTest(val: u32) u32 {
    return g_chain2_max_w_flag.swap(val, .monotonic);
}

/// Block-causal attention mask for Pass 2 (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2_BLOCK_CAUSAL`, default `1` = ON):
/// prefix rows `0..prefix_len-1` attend only to `ctx + 0..prefix_len-1`, while masks `prefix_len..q_len-1` attend to `ctx + 0..q_len-1`.
pub fn chain2BlockCausalEnabled() bool {
    return envBoolFlag(&g_chain2_block_causal_flag, "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_BLOCK_CAUSAL", true);
}

pub fn setChain2BlockCausalOverrideForTest(mode: u8) u8 {
    return g_chain2_block_causal_flag.swap(mode, .monotonic);
}

/// Opt-in zero-GPU-cost 4-gram suffix continuation from slot history (`MLX_SERVE_QWEN4_DFLASH2_SUFFIX_EXT=1`, default OFF).
pub fn suffixExtEnabled() bool {
    return envBoolFlag(&g_suffix_ext_flag, "MLX_SERVE_QWEN4_DFLASH2_SUFFIX_EXT", false);
}

pub fn setSuffixExtOverrideForTest(mode: u8) u8 {
    return g_suffix_ext_flag.swap(mode, .monotonic);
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

pub fn df2CardQ2DraftEnabled() bool {
    return envFlagDefaultTrue(&g_card_q2_draft_flag, "MLX_SERVE_QWEN4_DFLASH2_CARD_Q2_DRAFT");
}

pub fn df2CardMaxDraft(default_max: usize) usize {
    var cached = g_card_max_draft_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_CARD_MAX_DRAFT")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 0;
            if (parsed == 0) break :blk 255;
            break :blk @min(parsed, @as(u32, @intCast(max_block_size)));
        } else 255;
        g_card_max_draft_flag.store(cached, .monotonic);
    }
    if (cached == 255 or default_max == 0) return default_max;
    return @min(@as(usize, cached), default_max);
}

pub fn df2CardNoSelEnabled() bool {
    return envFlagEnabled(&g_card_no_sel_flag, "MLX_SERVE_QWEN4_DFLASH2_CARD_NO_SEL");
}

pub fn df2CardTrueMassEnabled() bool {
    return envFlagEnabled(&g_card_true_mass_flag, "MLX_SERVE_QWEN4_DFLASH2_CARD_TRUE_MASS");
}

pub fn df2CardSelTopK(default_k: usize) usize {
    var cached = g_card_sel_top_k_flag.load(.monotonic);
    if (cached == 0) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_CARD_SEL_TOP_K")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 0;
            if (parsed == 0) break :blk 255;
            break :blk @min(parsed, @as(u32, 64));
        } else 255;
        g_card_sel_top_k_flag.store(cached, .monotonic);
    }
    if (cached == 255 or default_k == 0) return default_k;
    return @as(usize, cached);
}

pub fn df2CardFusedSelEnabled() bool {
    return envFlagEnabled(&g_card_fused_sel_flag, "MLX_SERVE_QWEN4_DFLASH2_CARD_FUSED_SEL");
}

pub fn df2CardAdaptiveEnabled() bool {
    return envFlagEnabled(&g_card_adaptive_flag, "MLX_SERVE_QWEN4_DFLASH2_CARD_ADAPTIVE");
}

/// EV-optimal linear draft width in `[1 .. df2CardMaxDraft(default_max)]` given geometric acceptance `ewma_acc`.
/// When `MLX_SERVE_QWEN4_DFLASH2_CARD_ADAPTIVE` is off (default), returns `df2CardMaxDraft(default_max)`.
pub fn df2CardAdaptiveWidth(ewma_acc: f32, default_max: usize) usize {
    const capped_max = df2CardMaxDraft(default_max);
    if (!df2CardAdaptiveEnabled() or capped_max <= 1 or !std.math.isFinite(ewma_acc)) return capped_max;
    const alpha: f64 = std.math.clamp(@as(f64, ewma_acc), 0.0, 0.99);
    const step_raw = evStepMs();
    const step_ms: f64 = if (step_raw > 0.0) @floatCast(step_raw) else 1.4;
    const base_ms: f64 = @floatCast(evBaseMs());
    var best_w: usize = 1;
    var best_rate: f64 = -1.0;
    var expected_toks: f64 = 1.0;
    var alpha_pow: f64 = alpha;
    for (1..capped_max + 1) |w_cand| {
        expected_toks += alpha_pow;
        alpha_pow *= alpha;
        const cost_ms = @max(0.1, base_ms + step_ms * @as(f64, @floatFromInt(w_cand)));
        const rate = expected_toks / cost_ms;
        if (rate > best_rate) {
            best_rate = rate;
            best_w = w_cand;
        }
    }
    return best_w;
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

pub fn sampleDraftEnabled() bool {
    const cached = g_sample_draft_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = cfg_mod.dflash2SampleDraftEnabled();
    g_sample_draft_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setSampleDraftOverrideForTest(mode: u8) u8 {
    return g_sample_draft_flag.swap(mode, .monotonic);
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

fn envFlagDefaultTrue(cache: *std.atomic.Value(u8), env_name: [*:0]const u8) bool {
    const cached = cache.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv(env_name)) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk !(val.len > 0 and val[0] == '0');
    } else true;
    cache.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn fusedConvEnabled() bool {
    return envFlagEnabled(&g_fused_conv_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_CONV");
}

pub fn fusedConvNormEnabled() bool {
    return envFlagEnabled(&g_fused_conv_norm_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_CONV_NORM");
}

pub fn fusedAttnEnabled() bool {
    return envFlagEnabled(&g_fused_attn_flag, "MLX_SERVE_QWEN4_DFLASH2_FUSED_ATTN");
}

pub fn setFusedAttnOverrideForTest(mode: u8) u8 {
    return g_fused_attn_flag.swap(mode, .monotonic);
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

pub fn setFusedQkvRopeOverrideForTest(mode: u8) u8 {
    return g_fused_qkv_rope_flag.swap(mode, .monotonic);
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

/// Opt-in dense-context tree width override (`MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE`, default 0 = use `TREE_W`).
/// Engaged only when `hist < qsa_min_ctx` (dense attention regime) and `treeWidth() > 1`.
pub fn treeWidthDense() usize {
    var cached = g_tree_w_dense_flag.load(.monotonic);
    if (cached == 255) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE")) |raw| blk: {
            const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(u32, val, 10) catch 0;
            if (parsed < 2) break :blk 0;
            break :blk @min(parsed, @as(u32, @intCast(max_block_size)));
        } else 0;
        g_tree_w_dense_flag.store(cached, .monotonic);
    }
    return @intCast(cached);
}

pub fn setTreeWidthDenseOverrideForTest(val: u32) u32 {
    return g_tree_w_dense_flag.swap(val, .monotonic);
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

/// Opt-in wide-block NAX fused attention (`MLX_SERVE_QWEN4_DFLASH2_NAX_ATTN_WIDE=1`, default OFF):
/// engages `use_nax_attn` ONLY when `q_len in 9..16`, leaving `q_len <= 8` (and all `B=64 W=4` rounds)
/// 100% untouched on the fast non-NAX fused attention path.
pub fn naxAttnWideEnabled() bool {
    return envFlagEnabled(&g_nax_attn_wide_flag, "MLX_SERVE_QWEN4_DFLASH2_NAX_ATTN_WIDE");
}

pub fn setNaxAttnWideOverrideForTest(mode: u8) u8 {
    return g_nax_attn_wide_flag.swap(mode, .monotonic);
}

pub fn naxAttnActiveForQ(q_len: u32) bool {
    return naxAttnEnabled() or ((naxAttnWideEnabled() or chain2Enabled()) and q_len > 8 and q_len <= 16);
}

pub fn naxAttnSupportedForQ(w: *const Dflash2Weights, q_len: u32, s: Stream) bool {
    const cfg = &w.config;
    return naxAttnActiveForQ(q_len) and
        mlx.streamIsGpu(s) and
        tnx.nax() and
        cfg.head_dim == 128 and
        q_len <= 16 and
        mlx.mlx_array_dtype(w.hidden_norm) == .bfloat16 and
        cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
        (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8;
}

pub fn fusedAttnSupportedForQ(w: *const Dflash2Weights, q_len: u32, s: Stream) bool {
    const cfg = &w.config;
    return naxAttnSupportedForQ(w, q_len, s) or (fusedAttnEnabled() and
        mlx.streamIsGpu(s) and
        q_len <= 8 and
        cfg.head_dim % 8 == 0 and
        cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
        (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8);
}

/// Whether persistent tombstoned batched DFlash2 KV ring pool (`Dflash2GroupKvPool`, 5-dispatch
/// `dflashRingWriteBatch` + 1-dispatch `B=64` `dflashAttnBatchPool`) is enabled
/// (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`, default false, strictly `n_lanes >= 2`).
pub fn df2GroupKvPoolEnabled() bool {
    return envFlagEnabled(&g_df2_group_kv_pool_flag, "MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL");
}

pub fn naxSwigluEnabled() bool {
    return envFlagEnabled(&g_nax_swiglu_flag, "MLX_SERVE_QWEN4_DFLASH2_NAX_SWIGLU");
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

/// Opt-in dense-context EV marginal step cost (`MLX_SERVE_QWEN4_DFLASH2_EV_STEP_DENSE_MS`, default 0.0 = OFF).
/// Engaged only when `> 0.0` and solo trunk history `hist < qsa_min_ctx` (dense attention regime).
pub fn evStepDenseMs() f32 {
    const cached = g_ev_step_dense_ms_bits.load(.monotonic);
    if (cached != std.math.maxInt(u32)) return @bitCast(cached);
    const val: f32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_EV_STEP_DENSE_MS")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseFloat(f32, s) catch 0.0;
        if (!std.math.isFinite(parsed) or parsed <= 0.0) break :blk 0.0;
        break :blk std.math.clamp(parsed, 0.0, 10.0);
    } else 0.0;
    g_ev_step_dense_ms_bits.store(@bitCast(val), .monotonic);
    return val;
}

pub fn setEvStepDenseMsOverrideForTest(bits: u32) u32 {
    return g_ev_step_dense_ms_bits.swap(bits, .monotonic);
}

/// Opt-in dense-context EV base cost (`MLX_SERVE_QWEN4_DFLASH2_EV_BASE_DENSE_MS`, default null = fallback to `evBaseMs()`).
pub fn evBaseDenseMs() ?f32 {
    const cached = g_ev_base_dense_ms_bits.load(.monotonic);
    if (cached != std.math.maxInt(u32)) {
        if (cached == 0) return null;
        return @bitCast(cached);
    }
    const bits: u32 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_EV_BASE_DENSE_MS")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseFloat(f32, s) catch 0.0;
        if (!std.math.isFinite(parsed) or parsed <= 0.0) break :blk 0;
        break :blk @bitCast(std.math.clamp(parsed, 1.0, 40.0));
    } else 0;
    g_ev_base_dense_ms_bits.store(bits, .monotonic);
    if (bits == 0) return null;
    return @bitCast(bits);
}

pub fn setEvBaseDenseMsOverrideForTest(bits: u32) u32 {
    return g_ev_base_dense_ms_bits.swap(bits, .monotonic);
}

pub const EvCostParams = struct {
    step_ms: f32,
    base_ms: f32,
    is_dense: bool,
};

/// Exact dense vs sparse QSA threshold from trunk config: `indexer_budget + indexer_compress_ratio - 1`
/// (`2048 + 4 - 1 = 2051` for Qwen4-35B-A3B). Returns `0` when sparse QSA is unconfigured (`indexer_budget == 0`).
pub fn qsaMinCtxFromConfig(indexer_budget: u32, indexer_compress_ratio: u32) usize {
    if (indexer_budget == 0) return 0;
    return (@as(usize, indexer_budget) + @as(usize, indexer_compress_ratio)) -| 1;
}

/// Pure selection of EV `(step_ms, base_ms)` given current trunk history length `hist` and sparse QSA threshold `qsa_min_ctx`.
/// When `dense_step_ms <= 0.0` (default OFF) or `hist >= qsa_min_ctx` (sparse QSA active), returns `(sparse_step_ms, sparse_base_ms)`.
/// When `dense_step_ms > 0.0` and `hist < qsa_min_ctx` (dense attention regime), returns `(dense_step_ms, dense_base_ms orelse sparse_base_ms)`.
pub fn selectEvCostForCtx(
    hist: usize,
    qsa_min_ctx: usize,
    sparse_step_ms: f32,
    sparse_base_ms: f32,
    dense_step_ms: f32,
    dense_base_ms: ?f32,
) EvCostParams {
    if (dense_step_ms > 0.0 and hist < qsa_min_ctx) {
        return .{
            .step_ms = dense_step_ms,
            .base_ms = dense_base_ms orelse sparse_base_ms,
            .is_dense = true,
        };
    }
    return .{
        .step_ms = sparse_step_ms,
        .base_ms = sparse_base_ms,
        .is_dense = false,
    };
}

/// Context-aware EV cost lookup reading process env defaults.
pub fn evCostForCtx(hist: usize, qsa_min_ctx: usize) EvCostParams {
    return selectEvCostForCtx(hist, qsa_min_ctx, evStepMs(), evBaseMs(), evStepDenseMs(), evBaseDenseMs());
}

/// Pure selection of tree width given current trunk history length `hist` and sparse QSA threshold `qsa_min_ctx`.
/// When `base_w <= 1` (tree disabled), `dense_w < 2` (default OFF), or `hist >= qsa_min_ctx`, returns `base_w`.
pub fn selectTreeWidthForCtx(hist: usize, qsa_min_ctx: usize, base_w: usize, dense_w: usize) usize {
    if (base_w > 1 and dense_w >= 2 and hist < qsa_min_ctx) {
        return @min(dense_w, max_block_size);
    }
    return base_w;
}

/// Context-aware tree width lookup reading process env defaults.
pub fn treeWidthForCtx(hist: usize, qsa_min_ctx: usize) usize {
    return selectTreeWidthForCtx(hist, qsa_min_ctx, treeWidth(), treeWidthDense());
}

/// Opt-in zero-copy in-place ring scatter for `Dflash2State.writePaddedRows`
/// (`MLX_SERVE_QWEN4_DF2_INPLACE_RING_WRITE=1`, default OFF).
/// Replaces 5 full-ring `mlx_slice_update` copies (~20.31 MiB R+W/rd) with a 0-ULP Metal scatter
/// returning an explicit `[1] int32` `ring_dep` token bound via `set_input_array` on downstream readers.
pub fn df2InplaceRingWriteEnabled() bool {
    return envFlagEnabled(&g_df2_inplace_ring_write_flag, "MLX_SERVE_QWEN4_DF2_INPLACE_RING_WRITE");
}

pub fn setDf2InplaceRingWriteOverrideForTest(mode: u8) u8 {
    return g_df2_inplace_ring_write_flag.swap(mode, .monotonic);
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

pub fn batchAttnEnabled() bool {
    return envFlagEnabled(&g_batch_attn_flag, "MLX_SERVE_QWEN4_DFLASH2_BATCH_ATTN");
}

pub fn batchSplitsFixEnabled() bool {
    return envFlagEnabled(&g_batch_splits_fix_flag, "MLX_SERVE_QWEN4_DFLASH2_BATCH_SPLITS_FIX");
}

pub fn df2BatchCtxEnabled() bool {
    return envFlagDefaultTrue(&g_df2_batch_ctx_flag, "MLX_SERVE_QWEN4_DF2_BATCH_CTX");
}

pub fn df2SkipNospecCtxEnabled() bool {
    return envFlagEnabled(&g_df2_skip_nospec_ctx_flag, "MLX_SERVE_QWEN4_DF2_SKIP_NOSPEC_CTX");
}

/// Opt-in online Splash `VerifyBudget` + `StepCosts` scoring for solo DFlash2 trees
/// (`MLX_SERVE_QWEN4_SPLASH_BUDGET=1`, default OFF — zero behavior change when OFF).
pub fn splashBudgetEnabled() bool {
    var cached = g_splash_budget_flag.load(.monotonic);
    if (cached == 0) {
        const parsed_on = if (std.c.getenv("MLX_SERVE_QWEN4_SPLASH_BUDGET")) |raw| blk: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
        } else false;
        cached = if (parsed_on) 2 else 1;
        g_splash_budget_flag.store(cached, .monotonic);
    }
    const enabled = (cached == 2);
    if (enabled and !g_splash_budget_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged Splash VerifyBudget + StepCosts for solo DFlash2 trees (MLX_SERVE_QWEN4_SPLASH_BUDGET=1)\n", .{});
    }
    return enabled;
}

/// Test-only override for `splashBudgetEnabled()` (`0`=unset, `1`=off, `2`=on); returns previous mode.
pub fn setSplashBudgetOverrideForTest(mode: u8) u8 {
    return g_splash_budget_flag.swap(mode, .monotonic);
}

/// Opt-in Splash Tree Stage B fixed-stride `W=4` depth-1 fork tree for batched decode
/// (`MLX_SERVE_QWEN4_SPLASH_FORK=1`, default OFF — 0-ULP unchanged when OFF).
pub fn splashForkEnabled() bool {
    var cached = g_splash_fork_flag.load(.monotonic);
    if (cached == 0) {
        const parsed_on = if (std.c.getenv("MLX_SERVE_QWEN4_SPLASH_FORK")) |raw| blk: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
        } else false;
        cached = if (parsed_on) 2 else 1;
        g_splash_fork_flag.store(cached, .monotonic);
    }
    return cached == 2;
}

/// Hysteresis margin (`f32`, default `0.0`) for Splash Tree Stage B fork EV selection
/// (`MLX_SERVE_QWEN4_SPLASH_FORK_EPS`).
pub fn splashForkEps() f32 {
    var bits = g_splash_fork_eps_bits.load(.monotonic);
    if (bits == std.math.maxInt(u32)) {
        const val: f32 = if (std.c.getenv("MLX_SERVE_QWEN4_SPLASH_FORK_EPS")) |raw| blk: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseFloat(f32, trimmed) catch 0.0;
            break :blk if (std.math.isFinite(parsed)) parsed else 0.0;
        } else 0.0;
        bits = @bitCast(val);
        if (bits == std.math.maxInt(u32)) bits = @bitCast(@as(f32, 0.0));
        g_splash_fork_eps_bits.store(bits, .monotonic);
    }
    return @bitCast(bits);
}

/// Test-only override for `splashForkEnabled()` (`0`=unset, `1`=off, `2`=on); returns previous mode.
pub fn setSplashForkOverrideForTest(mode: u8) u8 {
    return g_splash_fork_flag.swap(mode, .monotonic);
}

pub const SplashSoloSnapshot = struct {
    calib: splash_budget_mod.CalibParams = .{},
    pred_ms: [max_block_size + 1]f32 = @splat(0.0),
};

/// Thread-safe snapshot of solo Splash calibration + predicted per-width latency (`lanes=1`).
pub fn snapshotSplashSolo(fallback_base_ms: f32, fallback_step_ms: f32) SplashSoloSnapshot {
    _ = std.c.pthread_mutex_lock(&g_splash_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_splash_mu);
    var snap: SplashSoloSnapshot = .{
        .calib = g_splash_budget.paramsFor(false),
    };
    var w_cand: usize = 1;
    while (w_cand <= max_block_size) : (w_cand += 1) {
        snap.pred_ms[w_cand] = g_splash_costs.predictMs(1, @intCast(w_cand), fallback_base_ms, fallback_step_ms);
    }
    return snap;
}

/// Thread-safe global solo outcome recorder for `mtp.zig` (zero extra GPU syncs).
pub fn observeSoloSplashOutcomeGlobal(
    raw_probs: []const f32,
    accepted_drafts: usize,
    round_ms: f32,
    physical_w: u8,
    is_sampled: bool,
    compiled_or_repacked: bool,
) void {
    _ = std.c.pthread_mutex_lock(&g_splash_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_splash_mu);
    _ = g_splash_budget.recordOutcome(raw_probs, accepted_drafts, is_sampled);
    _ = g_splash_costs.observe(1, physical_w, round_ms, compiled_or_repacked);
}

/// Resets process-wide solo Splash budget & step-cost state (intended for unit tests).
pub fn resetSplashStateForTest() void {
    _ = std.c.pthread_mutex_lock(&g_splash_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_splash_mu);
    g_splash_budget.resetAll();
    g_splash_costs.reset();
}

/// The served DFlash2 overlap when `MLX_SERVE_QWEN4_DFLASH2_OVERLAP` is unset: on, accepted by the standard cell on
/// M5 Ultra (greedy decode +3.16%, the same text on p01/p14/p21; card unchanged).
pub const default_dflash2_overlap: bool = true;

/// `MLX_SERVE_QWEN4_DFLASH2_OVERLAP` (unset: `default_dflash2_overlap`; `0` turns it off, `1` on): a greedy tree round
/// queues the next round's drafter work on the GPU behind its verify (`draft_overlap.zig`).
pub fn overlapEnabled() bool {
    const cached = g_overlap_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_OVERLAP")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (val.len == 0) break :blk default_dflash2_overlap;
        break :blk val[0] == '1';
    } else default_dflash2_overlap;
    g_overlap_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setOverlapOverrideForTest(mode: u8) u8 {
    return g_overlap_flag.swap(mode, .monotonic);
}

/// Opt-in 1-chain overlap context KV (`MLX_SERVE_QWEN4_DFLASH2_OVERLAP_1CHAIN=1`, default OFF):
/// runs `contextKvRows` once at `M = p_rows` instead of `n_chains` (`1..p_rows`) separate chains in
/// `draft_overlap.paddedContextRows`. Bit-for-bit repeat deterministic across repeated runs (fixed `p_rows`
/// per round); when combined with `MLX_SERVE_QWEN4_DFLASH2_Q4_ROW_INV=1` (or `=2`), 1-chain `M = p_rows`
/// is 0-ULP bit-for-bit identical to serial `M = L`.
pub fn overlap1ChainEnabled() bool {
    const cached = g_overlap_1chain_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_OVERLAP_1CHAIN")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true");
    } else false;
    g_overlap_1chain_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setOverlap1ChainOverrideForTest(mode: u8) u8 {
    return g_overlap_1chain_flag.swap(mode, .monotonic);
}

/// Opt-in row-invariant Q4-G64 GEMV (`MLX_SERVE_QWEN4_DFLASH2_Q4_ROW_INV`, default 0 = off):
/// - `0`: off (MLX `mlx_quantized_matmul`)
/// - `1`: route `contextKvRows` / context append Q4-G64 linears (`w.fc`, `lw.kv_proj`) at `M <= 64`
///        through `tnx.qwen4.q4_gemv.gemvQ4G64RowInvariant`, making 1-chain `draft_overlap`
///        (`MLX_SERVE_QWEN4_DFLASH2_OVERLAP_1CHAIN=1`) 0-ULP bit-for-bit identical to serial `M = L`.
/// - `2`: also route DFlash2 5-layer draft Q4-G64 linears (`qkv_proj`, `o_proj`, `gate_up_proj`, `mlp_down`)
///        at `M <= 16` through `tnx.qwen4.q4_gemv.gemvQ4G64RowInvariant`.
pub fn q4RowInvMode() u8 {
    const cached = g_q4_row_inv_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_Q4_ROW_INV")) |raw| blk: {
        const val = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, val, "2")) break :blk 2;
        if (std.mem.eql(u8, val, "1") or std.ascii.eqlIgnoreCase(val, "true")) break :blk 1;
        break :blk 0;
    } else 0;
    g_q4_row_inv_flag.store(mode + 1, .monotonic);
    return mode;
}

pub fn q4RowInvEnabled() bool {
    return q4RowInvMode() >= 1;
}

pub fn q4RowInvDraftEnabled() bool {
    return q4RowInvMode() >= 2;
}

/// Test seam: `0` = unset (re-read env), `1` = off (`0`), `2` = ctx (`1`), `3` = ctx+draft (`2`).
pub fn setQ4RowInvOverrideForTest(mode: u8) u8 {
    return g_q4_row_inv_flag.swap(mode, .monotonic);
}

/// Opt-in 0-ULP short-context overlap (`MLX_SERVE_QWEN4_DFLASH2_OVERLAP_SHORT_CTX=1`, default OFF):
/// allows `draft_overlap` to engage when `0 < ctx_len < sliding_window` (and across the `sliding_window`
/// boundary) with pre-sized ring headroom and strict `(splits, kps)` invariance guarding 0-ULP parity
/// with serial `B=1` decode.
pub fn overlapShortCtxEnabled() bool {
    return envBoolFlag(&g_overlap_short_ctx_flag, "MLX_SERVE_QWEN4_DFLASH2_OVERLAP_SHORT_CTX", false);
}

pub fn setOverlapShortCtxOverrideForTest(mode: u8) u8 {
    return g_overlap_short_ctx_flag.swap(mode, .monotonic);
}

/// Test seam: the cached `layerShift()` (127 = read the environment again).
pub fn setLayerShiftForTest(shift: i8) i8 {
    return g_layer_shift_flag.swap(shift, .monotonic);
}

/// Test seam: the served drafter's switches (fused conv, attention, QK RoPE, context KV and SwiGLU on; tree width
/// `tree_w`), returning the cached values `restoreServedFlagsForTest` puts back.
pub const ServedFlags = struct { conv: u8, attn: u8, qkv: u8, ctx_kv: u8, swiglu: u8, tree_w: u32 };

pub fn setServedFlagsForTest(tree_w: u32) ServedFlags {
    return .{
        .conv = g_fused_conv_flag.swap(2, .monotonic),
        .attn = g_fused_attn_flag.swap(2, .monotonic),
        .qkv = g_fused_qkv_rope_flag.swap(2, .monotonic),
        .ctx_kv = g_fused_ctx_kv_flag.swap(2, .monotonic),
        .swiglu = g_fused_swiglu_flag.swap(2, .monotonic),
        .tree_w = g_tree_w_flag.swap(tree_w, .monotonic),
    };
}

pub fn restoreServedFlagsForTest(p: ServedFlags) void {
    g_fused_conv_flag.store(p.conv, .monotonic);
    g_fused_attn_flag.store(p.attn, .monotonic);
    g_fused_qkv_rope_flag.store(p.qkv, .monotonic);
    g_fused_ctx_kv_flag.store(p.ctx_kv, .monotonic);
    g_fused_swiglu_flag.store(p.swiglu, .monotonic);
    g_tree_w_flag.store(p.tree_w, .monotonic);
}

/// Free ring rows kept past the live window while the overlap is on: a round writes up to `max_block_size` padded
/// context rows there before its accepted count is known, so they never land on a live row.
pub const overlap_pad_rows: usize = max_block_size;

pub fn df2BatchCommitKvEnabled() bool {
    return envFlagEnabled(&g_df2_batch_commit_kv_flag, "MLX_SERVE_QWEN4_DF2_BATCH_COMMIT_KV");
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
    conv_bits: u32 = 16,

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

        const conv_bits = effectiveConvQuantBits(convQuantBits(), cfg.hidden_size);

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
                a_conv = try loadDynConv(&arr_map, &eval_list, allocator, li, "attention_conv", conv_bits, s);
                m_conv = try loadDynConv(&arr_map, &eval_list, allocator, li, "mlp_conv", conv_bits, s);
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
            var hp = try loadLinearWeightConv(&arr_map, &eval_list, allocator, "candidate_selector.hidden_projection", conv_bits, s);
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
        if (!kit.zeroMlxEnabled()) {
            _ = mlx.mlx_clear_cache();
        }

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
            .conv_bits = conv_bits,
        };
        const q_label: []const u8 = switch (quant_bits) {
            80 => "HINT8",
            8 => "Q8-G64",
            4 => "Q4-G64",
            else => "BF16",
        };
        const mb = @as(f64, @floatFromInt(out.residentBytes())) / (1024.0 * 1024.0);
        log.info(
            "[qwen4_hint8] loaded DFlash2 drafter: layers={d}, hidden={d}, block={d}, max_draft={d}, targets={any}, quant={s}, conv_bits={d}, q2_head={}, tap={s}, decode={s}, causal={}, shift={d}, no_sel={}, fused={d}/{d}/{d}/{d}/{d}, nax_attn={d}/{d}, tree_w={d}, calib={d:.2}/{d:.2}, ev={d:.2}/{d:.1}/{d}, tm={d}, fctx={d}, fcn={d}, GPU={d:.1} MB\n",
            .{
                cfg.num_hidden_layers,
                cfg.hidden_size,
                cfg.block_size,
                maxDraftTokens(cfg.draftCount()),
                cfg.targetLayers(),
                q_label,
                conv_bits,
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
                @intFromBool(naxAttnWideEnabled()),
                treeWidth(),
                calibSlope(),
                calibDecay(),
                evStepMs(),
                evBaseMs(),
                evMinWidth(),
                @intFromBool(trueMassEnabled()),
                @intFromBool(fusedCtxKvEnabled()),
                @intFromBool(fusedConvNormEnabled()),
                mb,
            },
        );
        if (treeWidthDense() > 0 or evStepDenseMs() > 0.0 or df2InplaceRingWriteEnabled()) {
            log.info(
                "[qwen4_hint8] DFlash2 Wave 27 opts: tree_w_dense={d}, ev_dense={d:.2}/{d:.1}, inplace_rw={d}\n",
                .{
                    treeWidthDense(),
                    evStepDenseMs(),
                    evBaseDenseMs() orelse 0.0,
                    @intFromBool(df2InplaceRingWriteEnabled()),
                },
            );
        }
        if (conv_bits != 16 or chain2Enabled() or suffixExtEnabled()) {
            log.info(
                "[qwen4_hint8] DFlash2 Wave 28 opts: conv_bits={d}, chain2={d} (min_p7={d:.2}, min_step7={d:.2}, max_w={d}, blk_causal={d}), suffix_ext={d}\n",
                .{
                    conv_bits,
                    @intFromBool(chain2Enabled()),
                    chain2MinP7(),
                    chain2MinStep7(),
                    chain2MaxW(),
                    @intFromBool(chain2BlockCausalEnabled()),
                    @intFromBool(suffixExtEnabled()),
                },
            );
        }
        if (mlx.streamIsGpu(s)) {
            prewarmDflash2Psos(&cfg, if (out.selector) |*sel| sel else null, s) catch |e| {
                log.warn("[qwen4_hint8] DFlash2 PSO prewarm skipped: {s}\n", .{@errorName(e)});
            };
        }
        return out;
    }

    pub fn deinit(self: *Dflash2Weights) void {
        precompiled_graph.freeForDflash2(self);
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

/// Same as `loadLinearWeight`, but verifies tensor `K` divisibility by `group_size=64`
/// before applying 4/8-bit quantization (safely falling back to BF16 `16` otherwise).
fn loadLinearWeightConv(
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
    const sh = mlx.getShape(bf);
    if (sh.len != 2) return error.InvalidDflash2WeightShape;
    const eff_bits = effectiveConvQuantBits(quant_bits, @intCast(@max(sh[1], 0)));
    return try quantizeOrTranspose(bf, eval_list, allocator, eff_bits, s);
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

    const proj = try loadLinearWeightConv(map, eval_list, allocator, proj_prefix, quant_bits, s);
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
    kv_buf: Array = .{ .ctx = null },
    /// Optional `[1] int32` GPU sync token produced by `dflashRingWriteInplace` (`MLX_SERVE_QWEN4_DF2_INPLACE_RING_WRITE=1`).
    /// Always null when the opt-in flag is OFF. Downstream readers bind this via `set_input_array` (emitting an explicit
    /// `MTL::Fence`) or evaluate it before reading `kv_buf`.
    ring_dep: Array = .{ .ctx = null },

    pub fn reset(self: *LayerKv) void {
        cmm.freeArr(&self.k_buf);
        cmm.freeArr(&self.v_buf);
        cmm.freeArr(&self.kv_buf);
        cmm.freeArr(&self.ring_dep);
    }
};

/// Next-round drafter inputs computed on the GPU from the current round's verify (`draft_overlap.zig`).
pub const LazyAnchor = struct {
    ids: Array, // [q_len] int32: the anchor id, then mask ids
    anchor_id: Array, // [1] int32
    pos: Array, // [1] int32: the anchor's position (the block's first RoPE position)
    meta: Array, // [5] int32: the fused attention's window meta
    q_len: u32,
    eff_ctx_len: usize,
    kps: c_int,
    splits: c_int,
};

pub const Anchor = union(enum) {
    host: u32,
    lazy: *const LazyAnchor,
};

pub const LazyWindow = struct {
    skip: usize,
    eff_ctx_len: usize,
    kps: c_int,
    splits: c_int,
};

pub const Dflash2State = struct {
    allocator: std.mem.Allocator,
    layers: []LayerKv,
    ctx_len: usize = 0, // active rows in rolling cache, always <= sliding_window
    head: usize = 0, // start row of active window in k_buf/v_buf
    cap: usize = 0, // allocated row capacity in k_buf/v_buf (circular ring once cap == sliding_window)
    base_pos: usize = 0, // absolute trunk position of active row 0
    sliding_window: usize = 2048,
    pool_gen: u64 = 0, // bumped on non-pool mutation/reset/truncate so Dflash2GroupKvPool detects staleness
    /// Bumped by every change to the ring's contents or geometry; a queued next-round draft is valid only for the
    /// epoch it was built against (`draft_overlap.zig`).
    epoch: u64 = 0,
    splash_slot_rounds: u32 = 0,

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
        self.pool_gen +%= 1;
        self.epoch +%= 1;
        self.splash_slot_rounds = 0;
    }

    /// Feeds one solo verification outcome into the process-safe Splash `VerifyBudget`
    /// and `StepCosts` tables with zero extra GPU synchronization.
    pub fn observeSoloSplashOutcome(
        self: *Dflash2State,
        raw_probs: []const f32,
        accepted_drafts: usize,
        round_ms: f32,
        physical_w: u8,
        is_sampled: bool,
    ) void {
        self.splash_slot_rounds +|= 1;
        observeSoloSplashOutcomeGlobal(raw_probs, accepted_drafts, round_ms, physical_w, is_sampled, false);
    }

    /// Row capacity the ring grows to: the window, plus the padded-write gap while the overlap is on.
    pub fn capLimit(self: *const Dflash2State) usize {
        return self.sliding_window + (if (overlapEnabled()) overlap_pad_rows else 0);
    }

    pub fn deinit(self: *Dflash2State) void {
        self.reset();
        self.allocator.free(self.layers);
    }

    pub fn absLen(self: *const Dflash2State) usize {
        return self.base_pos + self.ctx_len;
    }

    /// Truncate solo `Dflash2State` context length to `keep_ctx_len`.
    /// Callers using `Dflash2GroupKvPool` MUST call `pool.exportSlotIfBound(self, s)` before
    /// `truncate` so the pool row is materialized back into `self.layers` and tombstoned;
    /// otherwise bumping `pool_gen` orphans the pool-resident KV history.
    pub fn truncate(self: *Dflash2State, keep_ctx_len: usize) void {
        self.epoch +%= 1;
        if (keep_ctx_len < self.ctx_len) {
            self.ctx_len = keep_ctx_len;
            if (keep_ctx_len == 0) {
                self.head = 0;
                self.base_pos = 0;
            }
            self.pool_gen +%= 1;
        }
    }

    pub fn appendEvalArrays(self: *const Dflash2State, vec: mlx.mlx_vector_array) void {
        for (self.layers) |*lkv| {
            if (lkv.ring_dep.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, lkv.ring_dep);
            }
            if (lkv.k_buf.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, lkv.k_buf);
                if (lkv.v_buf.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, lkv.v_buf);
            } else if (lkv.kv_buf.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, lkv.kv_buf);
            }
        }
    }

    pub fn layerView(self: *const Dflash2State, layer_idx: usize, skip: usize, s: Stream) !struct { k: Array, v: Array } {
        const lkv = &self.layers[layer_idx];
        if (self.ctx_len <= skip or (lkv.k_buf.ctx == null and lkv.kv_buf.ctx == null) or self.cap == 0) {
            return .{ .k = .{ .ctx = null }, .v = .{ .ctx = null } };
        }
        if (lkv.ring_dep.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(lkv.ring_dep));
        }
        const use_unified = (lkv.k_buf.ctx == null or lkv.ring_dep.ctx != null);
        const src_k = if (use_unified) lkv.kv_buf else lkv.k_buf;
        const src_v = if (use_unified) lkv.kv_buf else lkv.v_buf;
        const v_d0_lo: c_int = if (use_unified) 1 else 0;
        const v_d0_hi: c_int = if (use_unified) 2 else 1;
        const ksh = mlx.getShape(src_k);
        const start_u: usize = (self.head + skip) % self.cap;
        const len_u: usize = self.ctx_len - skip;
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        if (start_u + len_u <= self.cap) {
            const lo: c_int = @intCast(start_u);
            const hi: c_int = @intCast(start_u + len_u);
            const k_start4 = [_]c_int{ 0, 0, lo, 0 };
            const k_stop4 = [_]c_int{ 1, ksh[1], hi, ksh[3] };
            const v_start4 = [_]c_int{ v_d0_lo, 0, lo, 0 };
            const v_stop4 = [_]c_int{ v_d0_hi, ksh[1], hi, ksh[3] };

            var kv = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(kv);
            try mlx.check(mlx.mlx_slice(&kv, src_k, &k_start4, 4, &k_stop4, 4, &st4, 4, s));

            var vv = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(vv);
            try mlx.check(mlx.mlx_slice(&vv, src_v, &v_start4, 4, &v_stop4, 4, &st4, 4, s));
            return .{ .k = kv, .v = vv };
        }

        const first_u: usize = self.cap - start_u;
        const second_u: usize = len_u - first_u;
        const s_lo: c_int = @intCast(start_u);
        const s_hi: c_int = @intCast(self.cap);
        const e_hi: c_int = @intCast(second_u);

        var k1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k1);
        try mlx.check(mlx.mlx_slice(&k1, src_k, &[_]c_int{ 0, 0, s_lo, 0 }, 4, &[_]c_int{ 1, ksh[1], s_hi, ksh[3] }, 4, &st4, 4, s));
        var k2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k2);
        try mlx.check(mlx.mlx_slice(&k2, src_k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, ksh[1], e_hi, ksh[3] }, 4, &st4, 4, s));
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
        try mlx.check(mlx.mlx_slice(&v1, src_v, &[_]c_int{ v_d0_lo, 0, s_lo, 0 }, 4, &[_]c_int{ v_d0_hi, ksh[1], s_hi, ksh[3] }, 4, &st4, 4, s));
        var v2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v2);
        try mlx.check(mlx.mlx_slice(&v2, src_v, &[_]c_int{ v_d0_lo, 0, 0, 0 }, 4, &[_]c_int{ v_d0_hi, ksh[1], e_hi, ksh[3] }, 4, &st4, 4, s));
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

    const RingGeom = struct {
        full_replace: bool,
        need_realloc: bool,
        next_cap: usize,
        next_head: usize,
        next_len: usize,
        next_base_pos: usize,
        drop: usize,
        old_keep: usize,
    };

    fn computeAppendRingGeom(self: *const Dflash2State, write_n: usize, rope_first_pos: usize) RingGeom {
        const win = self.sliding_window;
        if (write_n >= win) {
            // A whole window of new rows. With the overlap's gap the ring keeps `capLimit()` rows: a fresh buffer
            // with the rows at [0, win), so the next round can write its padded rows after them.
            const cap_lim = self.capLimit();
            if (cap_lim > win) return .{
                .full_replace = false,
                .need_realloc = true,
                .next_cap = cap_lim,
                .next_head = 0,
                .next_len = win,
                .next_base_pos = rope_first_pos,
                .drop = self.ctx_len,
                .old_keep = 0,
            };
            return .{
                .full_replace = true,
                .need_realloc = false,
                .next_cap = win,
                .next_head = 0,
                .next_len = win,
                .next_base_pos = rope_first_pos,
                .drop = 0,
                .old_keep = 0,
            };
        }
        const total_len = self.ctx_len + write_n;
        const drop = total_len -| win;
        const target_len = @min(win, total_len);
        // A full window grows to `capLimit()`: the window itself, or the window plus the overlap's padded-write gap.
        // When short-context overlap is enabled, reserve `overlap_pad_rows` headroom past `target_len` (capped at
        // `cap_lim`) so `self.cap >= self.ctx_len + p_rows` holds immediately from round 1 on short prompts.
        const cap_lim = self.capLimit();
        const short_pad: usize = if (overlapEnabled() and overlapShortCtxEnabled()) overlap_pad_rows else 0;
        const want_cap = if (target_len >= win) cap_lim else @min(cap_lim, target_len + short_pad);
        if (self.cap < want_cap) {
            var grown: usize = if (self.cap == 0) 256 else self.cap;
            while (grown < want_cap and grown < cap_lim) {
                grown = @min(cap_lim, grown * 2);
            }
            if (grown < want_cap) grown = want_cap;
            return .{
                .full_replace = false,
                .need_realloc = true,
                .next_cap = grown,
                .next_head = 0,
                .next_len = target_len,
                .next_base_pos = self.base_pos + drop,
                .drop = drop,
                .old_keep = self.ctx_len - drop,
            };
        }
        return .{
            .full_replace = false,
            .need_realloc = false,
            .next_cap = self.cap,
            .next_head = (self.head + drop) % self.cap,
            .next_len = target_len,
            .next_base_pos = self.base_pos + drop,
            .drop = drop,
            .old_keep = self.ctx_len - drop,
        };
    }

    fn stageLayerKvUpdate(
        self: *const Dflash2State,
        li: usize,
        kv_in: *Array,
        write_n: usize,
        geom: RingGeom,
        kv_h: c_int,
        hd: c_int,
        dt: mlx.mlx_dtype,
        s: Stream,
    ) !LayerKv {
        return self.stageLayerKvUpdateWithOpts(li, kv_in, write_n, geom, kv_h, hd, dt, false, s);
    }

    fn stageLayerKvUpdateWithOpts(
        self: *const Dflash2State,
        li: usize,
        kv_in: *Array,
        write_n: usize,
        geom: RingGeom,
        kv_h: c_int,
        hd: c_int,
        dt: mlx.mlx_dtype,
        skip_kv_views: bool,
        s: Stream,
    ) !LayerKv {
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const lkv = &self.layers[li];
        if (lkv.ring_dep.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(lkv.ring_dep));
        }
        var out: LayerKv = .{};
        errdefer out.reset();

        if (geom.full_replace) {
            out.kv_buf = kv_in.*;
            kv_in.* = .{ .ctx = null };
        } else if (geom.need_realloc or lkv.kv_buf.ctx == null) {
            const buf_shape = [_]c_int{ 2, kv_h, @intCast(geom.next_cap), hd };
            var nkv = mlx.mlx_array_new();
            errdefer cmm.freeArr(&nkv);
            try mlx.check(mlx.mlx_zeros(&nkv, &buf_shape, 4, dt, s));

            if (geom.old_keep > 0 and (lkv.kv_buf.ctx != null or lkv.k_buf.ctx != null)) {
                const prev = try self.layerView(li, geom.drop, s);
                defer if (prev.k.ctx != null) {
                    _ = mlx.mlx_array_free(prev.k);
                };
                defer if (prev.v.ctx != null) {
                    _ = mlx.mlx_array_free(prev.v);
                };
                var prev_kv = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(prev_kv);
                {
                    const p_pair = [_]Array{ prev.k, prev.v };
                    const p_vec = mlx.mlx_vector_array_new_data(&p_pair, 2);
                    defer _ = mlx.mlx_vector_array_free(p_vec);
                    try mlx.check(mlx.mlx_concatenate_axis(&prev_kv, p_vec, 0, s));
                }
                const keep_c: c_int = @intCast(geom.old_keep);

                if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
                    if (mlx.hasSliceUpdateInplace()) {
                        try mlx.check(mlx.mlx_slice_update_inplace(nkv, prev_kv, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, keep_c, hd }, 4, &st4, 4, s));
                    } else {
                        var nkv2 = mlx.mlx_array_new();
                        errdefer cmm.freeArr(&nkv2);
                        try mlx.check(mlx.mlx_slice_update(&nkv2, nkv, prev_kv, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, keep_c, hd }, 4, &st4, 4, s));
                        cmm.freeArr(&nkv);
                        nkv = nkv2;
                        nkv2 = .{ .ctx = null };
                    }
                } else {
                    var nkv2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nkv2);
                    try mlx.check(mlx.mlx_slice_update(&nkv2, nkv, prev_kv, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, keep_c, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nkv);
                    nkv = nkv2;
                    nkv2 = .{ .ctx = null };
                }
            }

            const dst_lo: c_int = @intCast(geom.old_keep);
            const dst_hi: c_int = @intCast(geom.old_keep + write_n);
            if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
                if (mlx.hasSliceUpdateInplace()) {
                    try mlx.check(mlx.mlx_slice_update_inplace(nkv, kv_in.*, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 2, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                    out.kv_buf = nkv;
                    nkv = .{ .ctx = null };
                } else {
                    var nkv_fin = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&nkv_fin);
                    try mlx.check(mlx.mlx_slice_update(&nkv_fin, nkv, kv_in.*, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 2, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                    cmm.freeArr(&nkv);

                    out.kv_buf = nkv_fin;
                    nkv_fin = .{ .ctx = null };
                }
            } else {
                var nkv_fin = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nkv_fin);
                try mlx.check(mlx.mlx_slice_update(&nkv_fin, nkv, kv_in.*, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 2, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                cmm.freeArr(&nkv);

                out.kv_buf = nkv_fin;
                nkv_fin = .{ .ctx = null };
            }
        } else {
            const write_start: usize = (self.head + self.ctx_len) % self.cap;
            out.kv_buf = try ringWrite(lkv.kv_buf, kv_in.*, write_start, write_n, self.cap, kv_h, hd, s);
        }

        if (!skip_kv_views) {
            const cap_c_next: c_int = @intCast(geom.next_cap);
            var k_view = mlx.mlx_array_new();
            errdefer cmm.freeArr(&k_view);
            try mlx.check(mlx.mlx_slice(&k_view, out.kv_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, cap_c_next, hd }, 4, &st4, 4, s));
            var v_view = mlx.mlx_array_new();
            errdefer cmm.freeArr(&v_view);
            try mlx.check(mlx.mlx_slice(&v_view, out.kv_buf, &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, cap_c_next, hd }, 4, &st4, 4, s));
            out.k_buf = k_view;
            out.v_buf = v_view;
            k_view = .{ .ctx = null };
            v_view = .{ .ctx = null };
        }
        return out;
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

        const use_caps: []const Array = if (trim_off > 0) trimmed_caps[0..captures.len] else captures;
        const kv_rows = try self.allocator.alloc(Array, w.layers.len);
        @memset(kv_rows, .{ .ctx = null });
        defer {
            for (kv_rows) |*a| cmm.freeArr(a);
            self.allocator.free(kv_rows);
        }
        const dt = try contextKvRows(w, use_caps, rope_first_pos, kv_rows, s);

        const kv_h: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const geom = self.computeAppendRingGeom(write_n, rope_first_pos);

        const staged = try self.allocator.alloc(LayerKv, w.layers.len);
        @memset(staged, LayerKv{});
        defer {
            for (staged) |*sl| sl.reset();
            self.allocator.free(staged);
        }

        for (0..w.layers.len) |li| {
            staged[li] = try self.stageLayerKvUpdate(li, &kv_rows[li], write_n, geom, kv_h, hd, dt, s);
        }

        for (w.layers, 0..) |_, li| {
            self.layers[li].reset();
            self.layers[li] = staged[li];
            staged[li] = .{};
        }
        self.cap = geom.next_cap;
        self.head = geom.next_head;
        self.ctx_len = geom.next_len;
        self.base_pos = geom.next_base_pos;
        self.pool_gen +%= 1;
        self.epoch +%= 1;
    }

    /// Whether a padded write of `p_rows` rows fits the free gap after the live window without touching a live row.
    /// By default requires a full window (`ctx_len == sliding_window`); when `overlapShortCtxEnabled()` is ON,
    /// allows any non-empty short context (`0 < ctx_len <= sliding_window`) with `cap >= ctx_len + p_rows`.
    pub fn paddedWriteFits(self: *const Dflash2State, p_rows: usize) bool {
        const ctx_ok = if (overlapShortCtxEnabled())
            (self.ctx_len > 0 and self.ctx_len <= self.sliding_window)
        else
            (self.ctx_len == self.sliding_window);
        return p_rows >= 1 and p_rows <= overlap_pad_rows and
            ctx_ok and self.cap >= self.ctx_len + p_rows and
            self.layers.len > 0 and self.layers[0].kv_buf.ctx != null;
    }

    /// The overlap's padded write (`draft_overlap.zig`): `kv_rows[li]` (`[2, HKV, p_rows, D]`, from `contextKvRows`)
    /// go into the free gap after the full live window, at `(head + ctx_len) % cap`. The geometry does not move:
    /// `advancePadded` says how many of the rows are real once the round's accept count is known, and the rest stay
    /// past the live window until the next write covers them.
    pub fn writePaddedRows(self: *Dflash2State, w: *const Dflash2Weights, kv_rows: []const Array, p_rows: usize, s: Stream) !void {
        if (!self.paddedWriteFits(p_rows) or kv_rows.len != w.layers.len or kv_rows.len != self.layers.len) return error.Dflash2PaddedWriteNoRoom;
        const kv_h: c_int = @intCast(w.config.num_key_value_heads);
        const hd: c_int = @intCast(w.config.head_dim);
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const cap_c: c_int = @intCast(self.cap);
        const write_start: usize = (self.head + self.ctx_len) % self.cap;

        if (df2InplaceRingWriteEnabled() and mlx.streamIsGpu(s) and hd > 0 and hd <= 1024 and kv_h > 0 and p_rows >= 1 and p_rows <= self.cap) {
            var inp_ok = true;
            const p_rows_c: c_int = @intCast(p_rows);
            for (self.layers, 0..) |*lkv_chk, chk_li| {
                if (lkv_chk.kv_buf.ctx == null or kv_rows[chk_li].ctx == null) {
                    inp_ok = false;
                    break;
                }
                const ksh_i = mlx.getShape(lkv_chk.kv_buf);
                const rsh_i = mlx.getShape(kv_rows[chk_li]);
                if (ksh_i.len != 4 or ksh_i[0] != 2 or ksh_i[1] != kv_h or ksh_i[2] != cap_c or ksh_i[3] != hd or
                    rsh_i.len != 4 or rsh_i[0] != 2 or rsh_i[1] != kv_h or rsh_i[2] != p_rows_c or rsh_i[3] != hd or
                    mlx.mlx_array_dtype(lkv_chk.kv_buf) != mlx.mlx_array_dtype(kv_rows[chk_li]))
                {
                    inp_ok = false;
                    break;
                }
            }
            if (inp_ok) {
                // One-time materialization if kv_buf/k_buf/v_buf came lazily from prefill/appendContext.
                // Under ZERO_MLX=1, arrays already own materialized MTLBuffers with valid strides on creation;
                // calling `_mlx_array_is_available` checks `isEpochCompleted`, which would trigger a full
                // synchronous CPU-GPU wait mid-`draft_overlap.dispatch` whenever the prior round's ring write
                // is still in flight on the serial queue.
                if (!kit.zeroMlxEnabled()) {
                    const eval_vec = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(eval_vec);
                    var need_eval = false;
                    for (self.layers) |*lkv_ev| {
                        var avail_kv = false;
                        if (mlx._mlx_array_is_available(&avail_kv, lkv_ev.kv_buf) != 0 or !avail_kv) {
                            _ = mlx.mlx_vector_array_append_value(eval_vec, lkv_ev.kv_buf);
                            need_eval = true;
                        }
                        if (lkv_ev.k_buf.ctx != null) {
                            var avail_k = false;
                            if (mlx._mlx_array_is_available(&avail_k, lkv_ev.k_buf) != 0 or !avail_k) {
                                _ = mlx.mlx_vector_array_append_value(eval_vec, lkv_ev.k_buf);
                                need_eval = true;
                            }
                        }
                        if (lkv_ev.v_buf.ctx != null) {
                            var avail_v = false;
                            if (mlx._mlx_array_is_available(&avail_v, lkv_ev.v_buf) != 0 or !avail_v) {
                                _ = mlx.mlx_vector_array_append_value(eval_vec, lkv_ev.v_buf);
                                need_eval = true;
                            }
                        }
                    }
                    if (need_eval) {
                        try mlx.check(mlx.mlx_eval(eval_vec));
                    }
                }

                // Verify strict row-major contiguity on every backing `kv_buf` so MLX passes the
                // existing MTLBuffer directly to `dflashRingWriteInplace` without a temp copy.
                const exp_s3: usize = 1;
                const exp_s2: usize = @intCast(hd);
                const exp_s1: usize = self.cap * exp_s2;
                const exp_s0: usize = @as(usize, @intCast(kv_h)) * exp_s1;
                for (self.layers) |*lkv_st| {
                    const st_i = mlx.mlx_array_strides(lkv_st.kv_buf);
                    if (st_i[0] != exp_s0 or (kv_h > 1 and st_i[1] != exp_s1) or (self.cap > 1 and st_i[2] != exp_s2) or (hd > 1 and st_i[3] != exp_s3)) {
                        inp_ok = false;
                        break;
                    }
                }
            }
            if (inp_ok) {
                const meta_vals = [4]i32{ @intCast(write_start), p_rows_c, cap_c, 0 };
                const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{4}, 1, .int32);
                defer _ = mlx.mlx_array_free(meta_arr);
                const zero_dep_val: i32 = 0;
                const zero_dep = mlx.mlx_array_new_data(&zero_dep_val, &[_]c_int{1}, 1, .int32);
                defer _ = mlx.mlx_array_free(zero_dep);

                const next_deps = try self.allocator.alloc(Array, self.layers.len);
                @memset(next_deps, .{ .ctx = null });
                defer {
                    for (next_deps) |*nd| cmm.freeArr(nd);
                    self.allocator.free(next_deps);
                }
                for (self.layers, 0..) |*lkv_w, inp_li| {
                    const dep_in = if (lkv_w.ring_dep.ctx != null) lkv_w.ring_dep else zero_dep;
                    next_deps[inp_li] = try dflashRingWriteInplace(
                        kv_rows[inp_li],
                        lkv_w.kv_buf,
                        dep_in,
                        meta_arr,
                        kv_h,
                        hd,
                        p_rows_c,
                        s,
                    );
                }
                for (self.layers, 0..) |*lkv_c, inp_li| {
                    cmm.freeArr(&lkv_c.ring_dep);
                    lkv_c.ring_dep = next_deps[inp_li];
                    next_deps[inp_li] = .{ .ctx = null };
                }
                self.pool_gen +%= 1;
                self.epoch +%= 1;
                return;
            }
        }

        const staged = try self.allocator.alloc(LayerKv, self.layers.len);
        @memset(staged, LayerKv{});
        defer {
            for (staged) |*sl| sl.reset();
            self.allocator.free(staged);
        }
        for (self.layers, 0..) |*lkv, li| {
            if (lkv.ring_dep.ctx != null) {
                try mlx.check(mlx.mlx_array_eval(lkv.ring_dep));
            }
            staged[li].kv_buf = try ringWrite(lkv.kv_buf, kv_rows[li], write_start, p_rows, self.cap, kv_h, hd, s);
            staged[li].k_buf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&staged[li].k_buf, staged[li].kv_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, cap_c, hd }, 4, &st4, 4, s));
            staged[li].v_buf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&staged[li].v_buf, staged[li].kv_buf, &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, cap_c, hd }, 4, &st4, 4, s));
        }
        for (self.layers, 0..) |*lkv, li| {
            lkv.reset();
            lkv.* = staged[li];
            staged[li] = .{};
        }
        self.pool_gen +%= 1;
        self.epoch +%= 1;
    }

    /// After a padded write: `n_real` of its rows are this round's accepted rows. Advances `ctx_len` up to
    /// `sliding_window`, dropping any overflow rows from the oldest end of the ring.
    pub fn advancePadded(self: *Dflash2State, n_real: usize) void {
        std.debug.assert(self.ctx_len > 0 and self.ctx_len <= self.sliding_window and
            n_real >= 1 and n_real <= overlap_pad_rows and self.cap >= self.ctx_len + n_real);
        const total = self.ctx_len + n_real;
        const drop = total -| self.sliding_window;
        self.head = (self.head + drop) % self.cap;
        self.ctx_len = @min(self.sliding_window, total);
        self.base_pos += drop;
        self.pool_gen +%= 1;
        self.epoch +%= 1;
    }

    /// Batched context append across multiple lanes (`states.len >= 2`), fusing `fc`, `hidden_norm`,
    /// per-layer `kv_proj`, and `dflashKvNormRopePosArray` across `M_acc = sum(write_n_k)` tokens.
    pub fn appendContextBatch(
        states: []*Dflash2State,
        w: *const Dflash2Weights,
        lane_caps: []const []const Array,
        lane_p0s: []const usize,
        s: Stream,
    ) !void {
        if (states.len != lane_caps.len or states.len != lane_p0s.len) {
            return error.InvalidDflash2Batch;
        }
        if (states.len == 0) return;
        const prev_ms_grp = cmm.setMultiStreamGroup(states.len >= 2);
        defer _ = cmm.setMultiStreamGroup(prev_ms_grp);
        const cfg = &w.config;
        const n_caps = cfg.num_target_layers;
        if (n_caps == 0 or n_caps > max_target_layers) {
            return error.InvalidDflash2CaptureCount;
        }

        const alloc = w.allocator;
        const LaneBatchInfo = struct {
            has_caps: bool = false,
            eligible: bool = false,
            write_n: usize = 0,
            off: usize = 0,
            geom: RingGeom = undefined,
        };
        const lanes = try alloc.alloc(LaneBatchInfo, states.len);
        defer alloc.free(lanes);
        @memset(lanes, .{});

        const hidden_c: c_int = @intCast(cfg.hidden_size);
        var eligible_count: usize = 0;
        for (0..states.len) |k| {
            const caps_k = lane_caps[k];
            if (caps_k.len == 0) continue;
            if (caps_k.len != n_caps) return error.InvalidDflash2CaptureCount;
            if (caps_k[0].ctx == null) return error.MissingDflash2Capture;
            const csh0 = mlx.getShape(caps_k[0]);
            if (csh0.len != 3 or csh0[0] != 1 or csh0[1] <= 0 or csh0[2] != hidden_c) {
                return error.InvalidDflash2CaptureShape;
            }
            for (caps_k) |cap_arr| {
                if (cap_arr.ctx == null) return error.MissingDflash2Capture;
                const sh = mlx.getShape(cap_arr);
                if (sh.len != 3 or sh[0] != 1 or sh[1] != csh0[1] or sh[2] != csh0[2]) {
                    return error.InvalidDflash2CaptureShape;
                }
            }
            const write_n_k: usize = @intCast(csh0[1]);
            const win = states[k].sliding_window;
            lanes[k].has_caps = true;
            lanes[k].write_n = write_n_k;
            if (states[k].absLen() == lane_p0s[k] and write_n_k > 0 and write_n_k < win) {
                lanes[k].eligible = true;
                eligible_count += 1;
            }
        }

        if (eligible_count <= 1) {
            for (0..states.len) |k| {
                if (!lanes[k].has_caps) continue;
                try states[k].appendContext(w, lane_caps[k], lane_p0s[k]);
            }
            return;
        }

        for (0..states.len) |k| {
            if (!lanes[k].has_caps or lanes[k].eligible) continue;
            try states[k].appendContext(w, lane_caps[k], lane_p0s[k]);
        }

        var m_acc: usize = 0;
        for (0..states.len) |k| {
            if (!lanes[k].eligible) continue;
            lanes[k].off = m_acc;
            m_acc += lanes[k].write_n;
            lanes[k].geom = states[k].computeAppendRingGeom(lanes[k].write_n, lane_p0s[k]);
        }

        var layer_cats: [max_target_layers]Array = @splat(.{ .ctx = null });
        defer for (layer_cats[0..n_caps]) |lc| {
            if (lc.ctx != null) _ = mlx.mlx_array_free(lc);
        };
        for (0..n_caps) |ci| {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (0..states.len) |k| {
                if (!lanes[k].eligible) continue;
                _ = mlx.mlx_vector_array_append_value(vec, lane_caps[k][ci]);
            }
            var lcat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(lcat);
            try mlx.check(mlx.mlx_concatenate_axis(&lcat, vec, 1, s));
            layer_cats[ci] = lcat;
        }

        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (layer_cats[0..n_caps]) |lc| _ = mlx.mlx_vector_array_append_value(vec, lc);
            try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
        }
        for (layer_cats[0..n_caps]) |*lc| cmm.freeArr(lc);

        const cat_bf = try toDtypeLike(cat, w.hidden_norm, s);
        defer _ = mlx.mlx_array_free(cat_bf);
        const projected = try matmulContextLinear(cat_bf, &w.fc, s);
        defer _ = mlx.mlx_array_free(projected);
        const enc = try cmm.rmsNorm(projected, w.hidden_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(enc);

        const pos_host = try alloc.alloc(i32, m_acc);
        defer alloc.free(pos_host);
        for (0..states.len) |k| {
            if (!lanes[k].eligible) continue;
            for (0..lanes[k].write_n) |ri| {
                pos_host[lanes[k].off + ri] = @intCast(lane_p0s[k] + ri);
            }
        }
        const pos_arr = mlx.mlx_array_new_data(pos_host.ptr, &[_]c_int{@intCast(m_acc)}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);

        const staged_flat = try alloc.alloc(LayerKv, states.len * w.layers.len);
        @memset(staged_flat, LayerKv{});
        defer {
            for (staged_flat) |*sl| sl.reset();
            alloc.free(staged_flat);
        }

        const kv_h: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const dt = mlx.mlx_array_dtype(enc);
        const st3 = [_]c_int{ 1, 1, 1 };
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const use_fused_ctx_kv = fusedCtxKvEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const fast_commit_kv = df2BatchCommitKvEnabled();
        const hoisted_fmeta: Array = if (fast_commit_kv and use_fused_ctx_kv) blk_fm: {
            const fm_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            break :blk_fm mlx.mlx_array_new_data(&fm_vals, &[_]c_int{2}, 1, .float32);
        } else .{ .ctx = null };
        defer if (hoisted_fmeta.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_fmeta);
        };

        for (w.layers, 0..) |*lw, li| {
            const kv_proj_out = try matmulContextLinear(enc, &lw.kv_proj, s);
            defer _ = mlx.mlx_array_free(kv_proj_out);

            const used_fused = use_fused_ctx_kv and lw.k_norm.ctx != null;
            if (used_fused) {
                var kv_all: Array = .{ .ctx = null };
                defer cmm.freeArr(&kv_all);
                if (fast_commit_kv) {
                    kv_all = try dflashKvNormRopePosArrayUnifiedWithMeta(
                        kv_proj_out,
                        lw.k_norm,
                        pos_arr,
                        hoisted_fmeta,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rope_traditional,
                        s,
                    );
                } else {
                    const kv_fused = try dflashKvNormRopePosArray(
                        kv_proj_out,
                        lw.k_norm,
                        pos_arr,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                        cfg.rope_theta,
                        cfg.rope_traditional,
                        s,
                    );
                    defer {
                        _ = mlx.mlx_array_free(kv_fused.k);
                        _ = mlx.mlx_array_free(kv_fused.v);
                    }
                    kv_all = mlx.mlx_array_new();
                    const kv_pair = [_]Array{ kv_fused.k, kv_fused.v };
                    const kv_vec = mlx.mlx_vector_array_new_data(&kv_pair, 2);
                    defer _ = mlx.mlx_vector_array_free(kv_vec);
                    try mlx.check(mlx.mlx_concatenate_axis(&kv_all, kv_vec, 0, s));
                }

                for (0..states.len) |k| {
                    if (!lanes[k].eligible) continue;
                    if (fast_commit_kv and !lanes[k].geom.full_replace and !lanes[k].geom.need_realloc and states[k].layers[li].kv_buf.ctx != null) {
                        cmm.freeArr(&states[k].layers[li].k_buf);
                        cmm.freeArr(&states[k].layers[li].v_buf);
                    }
                    const wn = lanes[k].write_n;
                    const off_c: c_int = @intCast(lanes[k].off);
                    const end_c: c_int = @intCast(lanes[k].off + wn);
                    var kv_lane = mlx.mlx_array_new();
                    defer cmm.freeArr(&kv_lane);
                    try mlx.check(mlx.mlx_slice(&kv_lane, kv_all, &[_]c_int{ 0, 0, off_c, 0 }, 4, &[_]c_int{ 2, kv_h, end_c, hd }, 4, &st4, 4, s));
                    staged_flat[k * w.layers.len + li] = try states[k].stageLayerKvUpdateWithOpts(li, &kv_lane, wn, lanes[k].geom, kv_h, hd, dt, fast_commit_kv, s);
                }
            } else {
                for (0..states.len) |k| {
                    if (!lanes[k].eligible) continue;
                    if (fast_commit_kv and !lanes[k].geom.full_replace and !lanes[k].geom.need_realloc and states[k].layers[li].kv_buf.ctx != null) {
                        cmm.freeArr(&states[k].layers[li].k_buf);
                        cmm.freeArr(&states[k].layers[li].v_buf);
                    }
                    const wn = lanes[k].write_n;
                    const off_c: c_int = @intCast(lanes[k].off);
                    const end_c: c_int = @intCast(lanes[k].off + wn);
                    var kv_proj_lane = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kv_proj_lane);
                    try mlx.check(mlx.mlx_slice(&kv_proj_lane, kv_proj_out, &[_]c_int{ 0, off_c, 0 }, 3, &[_]c_int{ 1, end_c, 2 * kv_dim }, 3, &st3, 3, s));

                    const k_raw = try sliceLastAxis(kv_proj_lane, 0, kv_dim, s);
                    defer _ = mlx.mlx_array_free(k_raw);
                    const v_raw = try sliceLastAxis(kv_proj_lane, kv_dim, 2 * kv_dim, s);
                    defer _ = mlx.mlx_array_free(v_raw);

                    const k_lane = try normAndRopeHeads(
                        k_raw,
                        lw.k_norm,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                        cfg.rope_theta,
                        lane_p0s[k],
                        true,
                        cfg.rope_traditional,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(k_lane);
                    const v_lane = try normAndRopeHeads(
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
                    defer _ = mlx.mlx_array_free(v_lane);

                    var kv_lane = mlx.mlx_array_new();
                    defer cmm.freeArr(&kv_lane);
                    {
                        const kv_pair = [_]Array{ k_lane, v_lane };
                        const kv_vec = mlx.mlx_vector_array_new_data(&kv_pair, 2);
                        defer _ = mlx.mlx_vector_array_free(kv_vec);
                        try mlx.check(mlx.mlx_concatenate_axis(&kv_lane, kv_vec, 0, s));
                    }
                    staged_flat[k * w.layers.len + li] = try states[k].stageLayerKvUpdateWithOpts(li, &kv_lane, wn, lanes[k].geom, kv_h, hd, dt, fast_commit_kv, s);
                }
            }
        }

        for (0..states.len) |k| {
            if (!lanes[k].eligible) continue;
            const st = states[k];
            const row_base = k * w.layers.len;
            for (0..w.layers.len) |li| {
                st.layers[li].reset();
                st.layers[li] = staged_flat[row_base + li];
                staged_flat[row_base + li] = .{};
            }
            st.cap = lanes[k].geom.next_cap;
            st.head = lanes[k].geom.next_head;
            st.ctx_len = lanes[k].geom.next_len;
            st.base_pos = lanes[k].geom.next_base_pos;
            st.pool_gen +%= 1;
            st.epoch +%= 1;
        }
    }

    /// Zero-slice batched context append directly from the 5 shared `[1, M_tot, hidden]` trunk tap arrays
    /// (`MLX_SERVE_QWEN4_DF2_BATCH_COMMIT_KV=1`): replaces `80 mlx_slice + 6 concat + 1 astype` with a single
    /// `dflashGatherAcceptedTaps` Metal launch, outputs unified `[2, HKV, M_acc, D]` directly from
    /// `dflashKvNormRopePosArrayUnifiedWithMeta`, frees old `k_buf`/`v_buf` views before `mlx_slice_update`
    /// to unlock MLX in-place buffer donation, and skips allocating `160` eager `k_buf`/`v_buf` slice views.
    pub fn appendContextBatchFromTaps(
        states: []*Dflash2State,
        w: *const Dflash2Weights,
        shared_taps: []const Array,
        src_rows: []const i32,
        write_ns: []const usize,
        lane_p0s: []const usize,
        s: Stream,
    ) !void {
        if (states.len == 0 or states.len != write_ns.len or states.len != lane_p0s.len) {
            return error.InvalidDflash2Batch;
        }
        const prev_ms_grp = cmm.setMultiStreamGroup(states.len >= 2);
        defer _ = cmm.setMultiStreamGroup(prev_ms_grp);
        const cfg = &w.config;
        if (shared_taps.len != 5 or cfg.num_target_layers != 5) {
            return error.InvalidDflash2CaptureCount;
        }
        const alloc = w.allocator;
        const m_acc = src_rows.len;
        if (m_acc == 0) return;

        const LaneGeom = struct {
            off: usize = 0,
            write_n: usize = 0,
            geom: RingGeom = undefined,
        };
        const lanes = try alloc.alloc(LaneGeom, states.len);
        defer alloc.free(lanes);

        var off_cur: usize = 0;
        for (0..states.len) |k| {
            const wn = write_ns[k];
            if (wn == 0 or wn >= states[k].sliding_window or states[k].absLen() != lane_p0s[k]) {
                return error.InvalidDflash2Batch;
            }
            lanes[k] = .{
                .off = off_cur,
                .write_n = wn,
                .geom = states[k].computeAppendRingGeom(wn, lane_p0s[k]),
            };
            off_cur += wn;
        }
        if (off_cur != m_acc) return error.InvalidDflash2Batch;

        const row_idx_arr = mlx.mlx_array_new_data(src_rows.ptr, &[_]c_int{@intCast(m_acc)}, 1, .int32);
        defer _ = mlx.mlx_array_free(row_idx_arr);

        const out_dt = mlx.mlx_array_dtype(w.hidden_norm);
        const cat_bf = try dflashGatherAcceptedTaps5(shared_taps[0..5], row_idx_arr, cfg.hidden_size, out_dt, s);
        defer _ = mlx.mlx_array_free(cat_bf);
        const projected = try matmulContextLinear(cat_bf, &w.fc, s);
        defer _ = mlx.mlx_array_free(projected);
        const enc = try cmm.rmsNorm(projected, w.hidden_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(enc);

        const pos_host = try alloc.alloc(i32, m_acc);
        defer alloc.free(pos_host);
        for (0..states.len) |k| {
            for (0..lanes[k].write_n) |ri| {
                pos_host[lanes[k].off + ri] = @intCast(lane_p0s[k] + ri);
            }
        }
        const pos_arr = mlx.mlx_array_new_data(pos_host.ptr, &[_]c_int{@intCast(m_acc)}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);

        const staged_flat = try alloc.alloc(LayerKv, states.len * w.layers.len);
        @memset(staged_flat, LayerKv{});
        defer {
            for (staged_flat) |*sl| sl.reset();
            alloc.free(staged_flat);
        }

        const kv_h: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const dt = mlx.mlx_array_dtype(enc);
        const st3 = [_]c_int{ 1, 1, 1 };
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const use_fused_ctx_kv = fusedCtxKvEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const hoisted_fmeta: Array = if (use_fused_ctx_kv) blk_fm: {
            const fm_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            break :blk_fm mlx.mlx_array_new_data(&fm_vals, &[_]c_int{2}, 1, .float32);
        } else .{ .ctx = null };
        defer if (hoisted_fmeta.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_fmeta);
        };

        for (w.layers, 0..) |*lw, li| {
            const kv_proj_out = try matmulContextLinear(enc, &lw.kv_proj, s);
            defer _ = mlx.mlx_array_free(kv_proj_out);

            if (use_fused_ctx_kv and lw.k_norm.ctx != null) {
                const kv_all = try dflashKvNormRopePosArrayUnifiedWithMeta(
                    kv_proj_out,
                    lw.k_norm,
                    pos_arr,
                    hoisted_fmeta,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rope_traditional,
                    s,
                );
                defer _ = mlx.mlx_array_free(kv_all);

                for (0..states.len) |k| {
                    if (!lanes[k].geom.full_replace and !lanes[k].geom.need_realloc and states[k].layers[li].kv_buf.ctx != null) {
                        cmm.freeArr(&states[k].layers[li].k_buf);
                        cmm.freeArr(&states[k].layers[li].v_buf);
                    }
                    const wn = lanes[k].write_n;
                    const off_c: c_int = @intCast(lanes[k].off);
                    const end_c: c_int = @intCast(lanes[k].off + wn);
                    var kv_lane = mlx.mlx_array_new();
                    defer cmm.freeArr(&kv_lane);
                    try mlx.check(mlx.mlx_slice(&kv_lane, kv_all, &[_]c_int{ 0, 0, off_c, 0 }, 4, &[_]c_int{ 2, kv_h, end_c, hd }, 4, &st4, 4, s));
                    staged_flat[k * w.layers.len + li] = try states[k].stageLayerKvUpdateWithOpts(li, &kv_lane, wn, lanes[k].geom, kv_h, hd, dt, true, s);
                }
            } else {
                for (0..states.len) |k| {
                    if (!lanes[k].geom.full_replace and !lanes[k].geom.need_realloc and states[k].layers[li].kv_buf.ctx != null) {
                        cmm.freeArr(&states[k].layers[li].k_buf);
                        cmm.freeArr(&states[k].layers[li].v_buf);
                    }
                    const wn = lanes[k].write_n;
                    const off_c: c_int = @intCast(lanes[k].off);
                    const end_c: c_int = @intCast(lanes[k].off + wn);
                    var kv_proj_lane = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kv_proj_lane);
                    try mlx.check(mlx.mlx_slice(&kv_proj_lane, kv_proj_out, &[_]c_int{ 0, off_c, 0 }, 3, &[_]c_int{ 1, end_c, 2 * kv_dim }, 3, &st3, 3, s));

                    const k_raw = try sliceLastAxis(kv_proj_lane, 0, kv_dim, s);
                    defer _ = mlx.mlx_array_free(k_raw);
                    const v_raw = try sliceLastAxis(kv_proj_lane, kv_dim, 2 * kv_dim, s);
                    defer _ = mlx.mlx_array_free(v_raw);

                    const k_lane = try normAndRopeHeads(
                        k_raw,
                        lw.k_norm,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                        cfg.rope_theta,
                        lane_p0s[k],
                        true,
                        cfg.rope_traditional,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(k_lane);
                    const v_lane = try normAndRopeHeads(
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
                    defer _ = mlx.mlx_array_free(v_lane);

                    var kv_lane = mlx.mlx_array_new();
                    defer cmm.freeArr(&kv_lane);
                    {
                        const kv_pair = [_]Array{ k_lane, v_lane };
                        const kv_vec = mlx.mlx_vector_array_new_data(&kv_pair, 2);
                        defer _ = mlx.mlx_vector_array_free(kv_vec);
                        try mlx.check(mlx.mlx_concatenate_axis(&kv_lane, kv_vec, 0, s));
                    }
                    staged_flat[k * w.layers.len + li] = try states[k].stageLayerKvUpdateWithOpts(li, &kv_lane, wn, lanes[k].geom, kv_h, hd, dt, true, s);
                }
            }
        }

        for (0..states.len) |k| {
            const st = states[k];
            const row_base = k * w.layers.len;
            for (0..w.layers.len) |li| {
                st.layers[li].reset();
                st.layers[li] = staged_flat[row_base + li];
                staged_flat[row_base + li] = .{};
            }
            st.cap = lanes[k].geom.next_cap;
            st.head = lanes[k].geom.next_head;
            st.ctx_len = lanes[k].geom.next_len;
            st.base_pos = lanes[k].geom.next_base_pos;
            st.pool_gen +%= 1;
            st.epoch +%= 1;
        }
    }

    /// Persistent-pool batched context append directly from the 5 shared `[1, M_tot, hidden]` trunk tap arrays
    /// (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`, strictly `states.len >= 2`):
    /// replaces 320 per-lane `mlx_slice_update` full-ring copies (~640 MB/rd) with 5 `dflashRingWriteBatch`
    /// dispatches writing only `M_acc` new K/V tokens directly into `pool.kv[0..5]` with `SYNC`/`DEP` chaining.
    /// Returns `true` if the pooled path ran (callers should evaluate `pool.syncArrays()` — 5 tiny `[1]` i32s),
    /// or `false` if it fell back to `appendContextBatchFromTaps` (e.g. `states.len < 2` or non-GPU stream).
    pub fn appendContextBatchFromTapsPooled(
        pool: *Dflash2GroupKvPool,
        states: []*Dflash2State,
        w: *const Dflash2Weights,
        shared_taps: []const Array,
        src_rows: []const i32,
        write_ns: []const usize,
        lane_p0s: []const usize,
        s: Stream,
    ) !bool {
        if (states.len == 0 or states.len != write_ns.len or states.len != lane_p0s.len or states.len > max_dflash_batch) {
            return error.InvalidDflash2Batch;
        }
        if (states.len < 2 or !mlx.streamIsGpu(s)) {
            for (states) |st| {
                _ = try pool.exportSlotIfBound(st, s);
            }
            try appendContextBatchFromTaps(states, w, shared_taps, src_rows, write_ns, lane_p0s, s);
            return false;
        }
        const prev_ms_grp = cmm.setMultiStreamGroup(true);
        defer _ = cmm.setMultiStreamGroup(prev_ms_grp);
        const cfg = &w.config;
        if (shared_taps.len != 5 or cfg.num_target_layers != 5 or w.layers.len > Dflash2GroupKvPool.max_pool_layers) {
            return error.InvalidDflash2CaptureCount;
        }
        const alloc = w.allocator;
        const m_acc = src_rows.len;
        if (m_acc == 0) return true;

        // Validate distinct states and ring bounds before mutating pool state.
        const ring_cap_chk: usize = @intCast(cfg.sliding_window);
        var off_cur: usize = 0;
        for (0..states.len) |k| {
            const wn = write_ns[k];
            if (wn == 0 or wn > states[k].sliding_window or states[k].sliding_window != ring_cap_chk or
                (wn < states[k].sliding_window and states[k].absLen() != lane_p0s[k]))
            {
                return error.InvalidDflash2Batch;
            }
            for (0..k) |j| {
                if (states[j] == states[k]) return error.InvalidDflash2Batch;
            }
            off_cur += wn;
        }
        if (off_cur != m_acc) return error.InvalidDflash2Batch;

        const out_dt = mlx.mlx_array_dtype(w.hidden_norm);
        const kv_h: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        const ring_cap: usize = ring_cap_chk;
        try pool.ensureCapacity(w.layers.len, states.len, kv_h, ring_cap, hd, out_dt, s);

        var row_map: [max_dflash_batch]usize = undefined;
        var next_heads: [max_dflash_batch]usize = undefined;
        var next_lens: [max_dflash_batch]usize = undefined;
        var next_base_pos: [max_dflash_batch]usize = undefined;

        const dst_meta_len: usize = @max(@as(usize, 8), m_acc * 2);
        const dst_meta_host = try alloc.alloc(i32, dst_meta_len);
        defer alloc.free(dst_meta_host);
        @memset(dst_meta_host, 0);

        const pos_host = try alloc.alloc(i32, m_acc);
        defer alloc.free(pos_host);

        var tok_off: usize = 0;
        for (0..states.len) |k| {
            const st = states[k];
            const row_idx = try pool.ensureSlotBound(st, s);
            row_map[k] = row_idx;
            const ent = &pool.slots[row_idx];
            const wn = write_ns[k];
            if (wn == ring_cap) {
                next_lens[k] = ring_cap;
                next_heads[k] = 0;
                next_base_pos[k] = lane_p0s[k];
                for (0..wn) |ri| {
                    const mi = tok_off + ri;
                    pos_host[mi] = @intCast(lane_p0s[k] + ri);
                    dst_meta_host[mi * 2 + 0] = @intCast(row_idx);
                    dst_meta_host[mi * 2 + 1] = @intCast(ri);
                }
            } else {
                const base_before: usize = if (ent.ctx_len == 0) lane_p0s[k] else ent.base_pos;
                const write_start: usize = (ent.head + ent.ctx_len) % ring_cap;
                const total_len = ent.ctx_len + wn;
                const drop = total_len -| ring_cap;
                next_lens[k] = @min(ring_cap, total_len);
                next_heads[k] = (ent.head + drop) % ring_cap;
                next_base_pos[k] = base_before + drop;

                for (0..wn) |ri| {
                    const mi = tok_off + ri;
                    pos_host[mi] = @intCast(lane_p0s[k] + ri);
                    dst_meta_host[mi * 2 + 0] = @intCast(row_idx);
                    dst_meta_host[mi * 2 + 1] = @intCast((write_start + ri) % ring_cap);
                }
            }
            tok_off += wn;
        }

        const row_idx_arr = mlx.mlx_array_new_data(src_rows.ptr, &[_]c_int{@intCast(m_acc)}, 1, .int32);
        defer _ = mlx.mlx_array_free(row_idx_arr);
        const pos_arr = mlx.mlx_array_new_data(pos_host.ptr, &[_]c_int{@intCast(m_acc)}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);
        const dst_meta_arr = mlx.mlx_array_new_data(dst_meta_host.ptr, &[_]c_int{@intCast(dst_meta_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(dst_meta_arr);

        const cat_bf = try dflashGatherAcceptedTaps5(shared_taps[0..5], row_idx_arr, cfg.hidden_size, out_dt, s);
        defer _ = mlx.mlx_array_free(cat_bf);
        const projected = try matmulContextLinear(cat_bf, &w.fc, s);
        defer _ = mlx.mlx_array_free(projected);
        const enc = try cmm.rmsNorm(projected, w.hidden_norm, cfg.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(enc);

        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        const st3 = [_]c_int{ 1, 1, 1 };
        const use_fused_ctx_kv = fusedCtxKvEnabled() and cfg.head_dim % 2 == 0;
        const hoisted_fmeta: Array = if (use_fused_ctx_kv) blk_fm: {
            const fm_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            break :blk_fm mlx.mlx_array_new_data(&fm_vals, &[_]c_int{2}, 1, .float32);
        } else .{ .ctx = null };
        defer if (hoisted_fmeta.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_fmeta);
        };

        for (w.layers, 0..) |*lw, li| {
            const kv_proj_out = try matmulContextLinear(enc, &lw.kv_proj, s);
            defer _ = mlx.mlx_array_free(kv_proj_out);

            const kv_all: Array = if (use_fused_ctx_kv and lw.k_norm.ctx != null)
                try dflashKvNormRopePosArrayUnifiedWithMeta(
                    kv_proj_out,
                    lw.k_norm,
                    pos_arr,
                    hoisted_fmeta,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rope_traditional,
                    s,
                )
            else blk_fb_kv: {
                var lane_kvs: [max_dflash_batch]Array = @splat(.{ .ctx = null });
                defer for (0..states.len) |kl| cmm.freeArr(&lane_kvs[kl]);
                var cur_o: usize = 0;
                for (0..states.len) |kl| {
                    const wn = write_ns[kl];
                    const off_c: c_int = @intCast(cur_o);
                    const end_c: c_int = @intCast(cur_o + wn);
                    cur_o += wn;
                    var kv_proj_lane = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(kv_proj_lane);
                    try mlx.check(mlx.mlx_slice(&kv_proj_lane, kv_proj_out, &[_]c_int{ 0, off_c, 0 }, 3, &[_]c_int{ 1, end_c, 2 * kv_dim }, 3, &st3, 3, s));
                    const k_raw = try sliceLastAxis(kv_proj_lane, 0, kv_dim, s);
                    defer _ = mlx.mlx_array_free(k_raw);
                    const v_raw = try sliceLastAxis(kv_proj_lane, kv_dim, 2 * kv_dim, s);
                    defer _ = mlx.mlx_array_free(v_raw);
                    const k_lane = try normAndRopeHeads(k_raw, lw.k_norm, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, lane_p0s[kl], true, cfg.rope_traditional, s);
                    defer _ = mlx.mlx_array_free(k_lane);
                    const v_lane = try normAndRopeHeads(v_raw, null, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, 0, false, false, s);
                    defer _ = mlx.mlx_array_free(v_lane);
                    const pair_kv = [_]Array{ k_lane, v_lane };
                    const vec_kv = mlx.mlx_vector_array_new_data(&pair_kv, 2);
                    defer _ = mlx.mlx_vector_array_free(vec_kv);
                    lane_kvs[kl] = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&lane_kvs[kl], vec_kv, 0, s));
                }
                const all_vec = mlx.mlx_vector_array_new_data(&lane_kvs, states.len);
                defer _ = mlx.mlx_vector_array_free(all_vec);
                var cat_all = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cat_all);
                try mlx.check(mlx.mlx_concatenate_axis(&cat_all, all_vec, 2, s));
                break :blk_fb_kv cat_all;
            };
            defer _ = mlx.mlx_array_free(kv_all);

            const next_sync = try dflashRingWriteBatch(
                kv_all,
                pool.kv[li],
                pool.sync[li],
                dst_meta_arr,
                kv_h,
                hd,
                @intCast(ring_cap),
                s,
            );
            cmm.freeArr(&pool.sync[li]);
            pool.sync[li] = next_sync;
        }
        pool.write_epoch +%= 1;

        for (0..states.len) |k| {
            const row_idx = row_map[k];
            const st = states[k];
            pool.slots[row_idx].head = next_heads[k];
            pool.slots[row_idx].ctx_len = next_lens[k];
            pool.slots[row_idx].base_pos = next_base_pos[k];
            pool.slots[row_idx].state_gen = st.pool_gen;
            st.cap = ring_cap;
            st.head = next_heads[k];
            st.ctx_len = next_lens[k];
            st.base_pos = next_base_pos[k];
            st.epoch +%= 1;
        }
        return true;
    }

    pub const TreeResult = struct {
        len: usize = 0,
        tokens: [max_block_size]u32 = @splat(0),
        parents: [max_block_size]i32 = @splat(-1),
        is_stop: [max_block_size]bool = @splat(false),
        raw_probs: [max_block_size]f32 = @splat(0.0),
        cum_scores: [max_block_size]f64 = @splat(0.0),
    };

    pub const SampledDraftResult = struct {
        len: usize = 0,
        tokens: [max_block_size]u32 = @splat(0),
        /// `[len, vocab]` `.float32` drafter law, or `.{ .ctx = null }` when `len == 0`.
        draft_probs: Array = .{ .ctx = null },

        pub fn deinit(self: *SampledDraftResult) void {
            cmm.freeArr(&self.draft_probs);
            self.len = 0;
        }
    };

    pub const SampledDraftCompact = struct {
        len: usize = 0,
        tokens: [max_block_size]u32 = @splat(0),
        chosen_q: [max_block_size]f32 = @splat(0),
        /// Either `[len, K]` int32 candidate ids (when K << vocab), or null-ctx when `cand_probs` is `[len, vocab]`.
        cand_ids: Array = .{ .ctx = null },
        /// `[len, K]` f32 filtered candidate probs (when `cand_ids.ctx != null`), else `[len, vocab]` f32 full probs.
        cand_probs: Array = .{ .ctx = null },

        pub fn deinit(self: *SampledDraftCompact) void {
            cmm.freeArr(&self.cand_ids);
            cmm.freeArr(&self.cand_probs);
            self.len = 0;
        }
    };

    const SampleFilterParams = struct {
        top_k: u32 = 0,
        top_p: f32 = 1.0,
        min_p: f32 = 0.0,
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
        return self.forwardDraftHiddenAt(w, .{ .host = anchor_token }, embed_w, eff_drafts, prof_l0, s);
    }

    /// The block forward. `.host`: the anchor and its position come from the host and this state's geometry. `.lazy`:
    /// they are arrays from the current round's verify (`draft_overlap.zig`), the ring holds this round's padded rows,
    /// and the window is the full one the round leaves (`lazyWindow`); only the fused attention and fused QK RoPE read
    /// those arrays, so the lazy form needs both (`draft_overlap.arm` checks).
    fn forwardDraftHiddenAt(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor: Anchor,
        embed_w: Array,
        eff_drafts: usize,
        prof_l0: ?*Df2LayerProf,
        s: Stream,
    ) !Array {
        return self.forwardDraftHiddenImpl(w, anchor, null, 0, embed_w, eff_drafts, prof_l0, s);
    }

    /// Chained Pass-2 block forward for `blk_ids = [prefix_tokens[0..prefix_len], mask x eff_drafts]`
    /// at RoPE `self.absLen() .. self.absLen() + q_len - 1` against the unchanged context KV ring.
    /// Slices and returns `blk_hidden[:, prefix_len .. prefix_len + eff_drafts, :]` (`[1, eff_drafts, hidden]`).
    fn forwardDraftHiddenAtPrefix(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        prefix_tokens: []const u32,
        eff_drafts: usize,
        block_causal_prefix: u32,
        embed_w: Array,
        s: Stream,
    ) !Array {
        if (prefix_tokens.len == 0 or prefix_tokens.len + eff_drafts > max_block_size) return error.InvalidDflash2WeightShape;
        return self.forwardDraftHiddenImpl(w, .{ .host = prefix_tokens[0] }, prefix_tokens, block_causal_prefix, embed_w, eff_drafts, null, s);
    }

    fn forwardDraftHiddenImpl(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor: Anchor,
        prefix_tokens_opt: ?[]const u32,
        block_causal_prefix: u32,
        embed_w: Array,
        eff_drafts: usize,
        prof_l0: ?*Df2LayerProf,
        s: Stream,
    ) !Array {
        const lazy: ?*const LazyAnchor = switch (anchor) {
            .lazy => |lz| lz,
            .host => null,
        };
        const anchor_token: u32 = switch (anchor) {
            .host => |t| t,
            .lazy => 0,
        };
        const cfg = &w.config;
        const is_causal = causalEnabled(cfg.is_causal);
        const prefix_len: usize = if (prefix_tokens_opt) |pt| pt.len else 1;
        const prefix_len_c: c_int = @intCast(prefix_len);
        const q_len: u32 = if (prefix_tokens_opt != null)
            @intCast(prefix_len + eff_drafts)
        else if (is_causal)
            @intCast(1 + eff_drafts)
        else
            cfg.block_size;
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

        // 1. Raw trunk embedding lookup for `[prefix_tokens, mask_token x (q_len - prefix_len)]`.
        var blk_ids: [max_block_size]i32 = undefined;
        if (prefix_tokens_opt) |pt| {
            for (pt, 0..) |tok, pi| blk_ids[pi] = @intCast(tok);
            for (pt.len..bs) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);
        } else {
            blk_ids[0] = @intCast(anchor_token);
            for (1..bs) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);
        }

        var x = blk_emb: {
            var host_ids: Array = .{ .ctx = null };
            defer cmm.freeArr(&host_ids);
            const ids_arr = if (lazy) |lz| lz.ids else blk_hid: {
                host_ids = mlx.mlx_array_new_data(blk_ids[0..bs].ptr, &[_]c_int{q_len_c}, 1, .int32);
                break :blk_hid host_ids;
            };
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
        const use_fused_conv_norm = fusedConvNormEnabled() and mlx.streamIsGpu(s);
        const use_fused_conv = fusedConvEnabled() or use_fused_conv_norm;
        const use_fused_qkv_rope = fusedQkvRopeEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const use_fused_swiglu = fusedSwigluEnabled() and mlx.streamIsGpu(s);
        const use_nax_attn = naxAttnSupportedForQ(w, q_len, s);
        const use_fused_attn = fusedAttnSupportedForQ(w, q_len, s);
        if (lazy) |lz| {
            if (!use_fused_attn or lz.q_len != q_len) return error.Dflash2LazyDraftUnsupported;
        }
        const skip: usize = if (lazy != null) 0 else if (self.ctx_len > 0)
            @min(self.ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| self.base_pos)
        else
            0;
        const eff_ctx_len = if (lazy) |lz| lz.eff_ctx_len else self.ctx_len - skip;
        const hoisted_has_ctx = eff_ctx_len > 0 and (self.layers[0].kv_buf.ctx != null or self.layers[0].k_buf.ctx != null);
        const hoisted_ctx_start: usize = if (hoisted_has_ctx) (self.head + skip) % self.cap else 0;
        const hoisted_ctx_len: usize = if (hoisted_has_ctx) eff_ctx_len else 0;
        const hoisted_cap: c_int = @intCast(self.cap);
        const hoisted_hkv: c_int = @intCast(cfg.num_key_value_heads);
        const hoisted_splits_cfg: c_int = attnSplitsCfg();
        const hoisted_attn = if (lazy) |lz|
            AttnMetaAndSplits{ .meta_arr = try cmm.cloneArr(lz.meta), .kps = lz.kps, .splits = lz.splits }
        else if (use_fused_attn)
            computeAttnSplitsAndMeta(hoisted_ctx_start, hoisted_ctx_len, hoisted_cap, q_len_c, hoisted_hkv, cfg.sliding_window, hoisted_splits_cfg)
        else
            AttnMetaAndSplits{ .meta_arr = .{ .ctx = null }, .kps = 32, .splits = 1 };
        defer if (hoisted_attn.meta_arr.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_attn.meta_arr);
        };
        const eff_bc_prefix: u32 = if (!is_causal and block_causal_prefix >= 2 and block_causal_prefix < q_len) block_causal_prefix else 0;
        const attn_mask_mode: c_int = if (is_causal) 1 else @intCast(eff_bc_prefix);
        const mask_opt: ?Array = if (use_fused_attn)
            null
        else
            try buildBlockMaskWithPrefix(self.base_pos + skip, eff_ctx_len, anchor_pos, q_len, cfg.sliding_window, is_causal, eff_bc_prefix, s);
        defer if (mask_opt) |m_arr| {
            _ = mlx.mlx_array_free(m_arr);
        };

        // The block's first RoPE position: the lazy anchor's (written by the overlap's verdict on the GPU), or the host's.
        const host_qkv_pos: Array = if (use_fused_qkv_rope and lazy == null) blk_qp: {
            const pos_i32: i32 = @intCast(anchor_pos);
            break :blk_qp mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
        } else .{ .ctx = null };
        defer if (host_qkv_pos.ctx != null) {
            _ = mlx.mlx_array_free(host_qkv_pos);
        };
        const hoisted_qkv_pos: Array = if (lazy) |lz| lz.pos else host_qkv_pos;
        const hoisted_qkv_fmeta: Array = if (use_fused_qkv_rope) blk_qf: {
            const fmeta_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            break :blk_qf mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
        } else .{ .ctx = null };
        defer if (hoisted_qkv_fmeta.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_qkv_fmeta);
        };

        // 2. 5-layer DFlash2 transformer block forward.
        var pre_normed: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_normed);

        for (w.layers, 0..) |*lw, li| {
            const do_lp = (prof_l0 != null and li == 0);
            var lp_t: u64 = if (do_lp) df2NowNs() else 0;
            if (do_lp) {
                try mlx.check(mlx.mlx_array_eval(x));
                lp_t = df2NowNs();
            }
            var normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&normed);
            if (pre_normed.ctx != null) {
                normed = pre_normed;
                pre_normed = .{ .ctx = null };
            } else {
                normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
            }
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

            const qkv = try matmulDraftLinear(attn_in, &lw.qkv_proj, s);
            defer _ = mlx.mlx_array_free(qkv);
            if (do_lp) prof_l0.?.qkv_ns += df2Mark(&[_]Array{qkv}, &lp_t);

            var q: Array = .{ .ctx = null };
            defer cmm.freeArr(&q);
            var bk: Array = .{ .ctx = null };
            defer cmm.freeArr(&bk);
            var bv: Array = .{ .ctx = null };
            defer cmm.freeArr(&bv);

            const can_fused_qkv = use_fused_qkv_rope and lw.q_norm.ctx != null and lw.k_norm.ctx != null;
            if (lazy != null and !can_fused_qkv) return error.Dflash2LazyDraftUnsupported;
            if (can_fused_qkv) {
                const qkv_heads = try dflashQkvNormRopeFusedWithMeta(
                    qkv,
                    lw.q_norm,
                    lw.k_norm,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    hoisted_qkv_pos,
                    hoisted_qkv_fmeta,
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
                const lkv_s = &self.layers[li];
                const has_ctx = eff_ctx_len > 0 and (lkv_s.k_buf.ctx != null or lkv_s.kv_buf.ctx != null);
                const ring_dep_opt: ?Array = if (has_ctx and lkv_s.ring_dep.ctx != null) lkv_s.ring_dep else null;
                var tmp_ctx_k: Array = .{ .ctx = null };
                defer cmm.freeArr(&tmp_ctx_k);
                var tmp_ctx_v: Array = .{ .ctx = null };
                defer cmm.freeArr(&tmp_ctx_v);
                const use_unified_ctx = (lkv_s.k_buf.ctx == null or ring_dep_opt != null);
                const ctx_k = if (!has_ctx) bk else if (!use_unified_ctx) lkv_s.k_buf else blk_sk: {
                    const sh_u = mlx.getShape(lkv_s.kv_buf);
                    const st4_u = [_]c_int{ 1, 1, 1, 1 };
                    tmp_ctx_k = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&tmp_ctx_k, lkv_s.kv_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));
                    break :blk_sk tmp_ctx_k;
                };
                const ctx_v = if (!has_ctx) bv else if (!use_unified_ctx) lkv_s.v_buf else blk_sv: {
                    const sh_u = mlx.getShape(lkv_s.kv_buf);
                    const st4_u = [_]c_int{ 1, 1, 1, 1 };
                    tmp_ctx_v = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&tmp_ctx_v, lkv_s.kv_buf, &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));
                    break :blk_sv tmp_ctx_v;
                };
                const use_nax_layer = use_nax_attn and mlx.mlx_array_dtype(q) == .bfloat16;
                const fused_flat = if (has_ctx == hoisted_has_ctx and hoisted_attn.meta_arr.ctx != null)
                    try dflashAttnWithMetaSplitsDepMode(
                        q,
                        bk,
                        bv,
                        ctx_k,
                        ctx_v,
                        hoisted_attn.meta_arr,
                        hoisted_attn.splits,
                        attn_mask_mode,
                        use_nax_layer,
                        ring_dep_opt,
                        s,
                    )
                else
                    try dflashAttnImplDepMode(
                        q,
                        bk,
                        bv,
                        ctx_k,
                        ctx_v,
                        if (has_ctx) (self.head + skip) % self.cap else 0,
                        if (has_ctx) eff_ctx_len else 0,
                        cfg.sliding_window,
                        attn_mask_mode,
                        use_nax_layer,
                        null,
                        ring_dep_opt,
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
            const o_out = try matmulDraftLinear(attn_flat, &lw.o_proj, s);
            defer _ = mlx.mlx_array_free(o_out);
            if (do_lp) prof_l0.?.o_ns += df2Mark(&[_]Array{o_out}, &lp_t);

            var ff_normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&ff_normed);
            if (use_fused_conv_norm) {
                const attn_fin = try applyFinishConvAddAndNorm(
                    if (lw.attention_conv) |*cv| cv else null,
                    o_out,
                    if (attn_prep) |*cp| cp else null,
                    x,
                    lw.post_attention_layernorm,
                    cfg.rms_norm_eps,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = attn_fin.res;
                ff_normed = attn_fin.normed;
                if (do_lp) prof_l0.?.fa_ns += df2Mark(&[_]Array{ x, ff_normed }, &lp_t);
            } else {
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

                ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
            }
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

            const gu = try matmulDraftLinear(mlp_in, &lw.gate_up_proj, s);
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
            const down = try matmulDraftLinear(act, &lw.mlp_down, s);
            defer _ = mlx.mlx_array_free(down);
            if (do_lp) prof_l0.?.dn_ns += df2Mark(&[_]Array{down}, &lp_t);

            if (use_fused_conv_norm) {
                const next_norm_w = if (li + 1 < w.layers.len) w.layers[li + 1].input_layernorm else w.norm;
                const mlp_fin = try applyFinishConvAddAndNorm(
                    if (lw.mlp_conv) |*cv| cv else null,
                    down,
                    if (mlp_prep) |*cp| cp else null,
                    x,
                    next_norm_w,
                    cfg.rms_norm_eps,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = mlp_fin.res;
                cmm.freeArr(&pre_normed);
                pre_normed = mlp_fin.normed;
                if (do_lp) prof_l0.?.fm_ns += df2Mark(&[_]Array{ x, pre_normed }, &lp_t);
            } else {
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
        }

        var blk_hidden: Array = .{ .ctx = null };
        defer cmm.freeArr(&blk_hidden);
        if (pre_normed.ctx != null) {
            blk_hidden = pre_normed;
            pre_normed = .{ .ctx = null };
        } else {
            blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
        }

        // 3. Slice draft positions [prefix_len .. prefix_len + eff_drafts) -> [1, eff_drafts, hidden].
        var draft_hidden = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(draft_hidden);
        try mlx.check(mlx.mlx_slice(&draft_hidden, blk_hidden, &[_]c_int{ 0, prefix_len_c, 0 }, 3, &[_]c_int{ 1, prefix_len_c + eff_drafts_c, hidden_c }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        return draft_hidden;
    }

    const DraftTopKResult = struct {
        ids: Array,
        logprobs: Array,
        k: usize,
    };

    fn extractDraftTopK(
        cfg: *const Dflash2Config,
        draft_hidden: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        s: Stream,
    ) !DraftTopKResult {
        return extractDraftTopKImpl(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, cfg.selector_top_k, true, trueMassEnabled(), true, s);
    }

    fn extractDraftTopKImpl(
        cfg: *const Dflash2Config,
        draft_hidden: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        top_k_req: u32,
        allow_q2: bool,
        use_true_mass: bool,
        need_lse: bool,
        s: Stream,
    ) !DraftTopKResult {
        const eff_top_k: u32 = @min(top_k_req, cfg.vocab_size);
        const sm_opt: ?Array = if (suppress_mask) |sm| (if (sm.ctx != null) sm else null) else null;
        if (allow_q2 and q2HeadEnabled() and q2_draft_head != null and cfg.output_multiplier == 1.0 and cfg.logit_softcap == 0.0 and eff_top_k > 0 and eff_top_k <= 32) {
            if (h8l.topKQ2G64RerankHint8WithOpts(
                draft_hidden,
                q2_draft_head.?,
                lm_head,
                @intCast(cfg.vocab_size),
                @intCast(eff_top_k),
                need_lse,
                sm_opt,
                s,
            ) catch null) |tk| {
                if (!g_q2_head_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] DFlash2 engaged Q2-G64 top-32 + exact HINT8 rerank (m={d}, top_k={d})\n", .{ eff_drafts, eff_top_k });
                }
                return .{ .ids = tk.ids, .logprobs = tk.logprobs, .k = @intCast(eff_top_k) };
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

        var top = try computeTopKFromLogits(draft_logits, eff_top_k, s);
        if (use_true_mass) {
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
        return self.draftTreeBlockWithEv(w, anchor_token, embed_w, lm_head, q2_draft_head, suppress_mask, stops, max_depth, tree_w, max_children, evStepMs(), evBaseMs());
    }

    pub fn draftTreeBlockWithEv(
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
        ev_step_ms: f32,
        ev_base_ms: f32,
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
        if (!do_prof and precompiled_graph.isDflash2Enabled() and precompiled_graph.isAvailableFor(.df2) and w.selector != null and !noSelectorEnabled()) {
            if (try self.trySoloTreeCandidatesHostPrecompiled(w, anchor_token, embed_w, lm_head, q2_draft_head, suppress_mask, eff_drafts)) |pg_dc_val| {
                var pg_dc = pg_dc_val;
                defer pg_dc.deinit();
                const eval_vec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(eval_vec);
                _ = mlx.mlx_vector_array_append_value(eval_vec, pg_dc.cands_flat);
                _ = mlx.mlx_vector_array_append_value(eval_vec, pg_dc.probs);
                try mlx.check(mlx.mlx_eval(eval_vec));
                return try treeFromCandidatesWithEv(anchor_token, pg_dc.cands_flat, pg_dc.probs, eff_drafts, pg_dc.k, target_w, max_children, stops, ev_step_ms, ev_base_ms);
            }
        }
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

        var topk_ns: u64 = 0;
        var hp_ns: u64 = 0;
        var dc = try candidatesFromHidden(w, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, .{ .host = anchor_token }, if (do_prof) &t_p else null, &topk_ns, &hp_ns, s);
        defer dc.deinit();
        const cands_flat = dc.cands_flat;
        const probs = dc.probs;
        const tk_k = dc.k;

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

        const tree_out = try treeFromCandidatesWithEv(anchor_token, cands_flat, probs, eff_drafts, tk_k, target_w, max_children, stops, ev_step_ms, ev_base_ms);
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

    pub const DraftCandidates = struct {
        cands_flat: Array, // [eff_drafts * k] int32
        probs: Array, // [eff_drafts * k * k] float32
        k: usize,

        pub fn deinit(self: *DraftCandidates) void {
            cmm.freeArr(&self.cands_flat);
            cmm.freeArr(&self.probs);
        }
    };

    pub const AnchorId = union(enum) {
        host: u32,
        lazy: Array, // [1] int32
    };

    /// The selector's inputs from the block's draft hidden rows: top-k candidates (Q2 + HINT8 rerank when on), the
    /// hidden projection and the edge probabilities. Nothing is evaluated. The serial tree draft and the overlap's
    /// queued draft both run this one path.
    fn candidatesFromHidden(
        w: *const Dflash2Weights,
        draft_hidden: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        anchor_id: AnchorId,
        t_p: ?*u64,
        topk_ns: *u64,
        hp_ns: *u64,
        s: Stream,
    ) !DraftCandidates {
        const cfg = &w.config;
        const sel: *const CandidateSelector = if (w.selector) |*sp| sp else return error.Dflash2NoSelector;
        const tk = try extractDraftTopK(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        if (t_p) |tp| topk_ns.* = df2Mark(&[_]Array{ tk.ids, tk.logprobs }, tp);

        const hp = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp);
        if (t_p) |tp| hp_ns.* = df2Mark(&[_]Array{hp}, tp);

        var cands_flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cands_flat);
        try mlx.check(mlx.mlx_reshape(&cands_flat, tk.ids, &[_]c_int{@intCast(eff_drafts * tk.k)}, 1, s));

        var unary_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(unary_flat);
        try mlx.check(mlx.mlx_reshape(&unary_flat, tk.logprobs, &[_]c_int{@intCast(eff_drafts * tk.k)}, 1, s));

        const probs = switch (anchor_id) {
            .host => |aid| try dflashEdgesProbsFusedWithMass(cands_flat, unary_flat, hp, sel.predecessor_codebook, sel.successor_codebook, aid, eff_drafts, tk.k, trueMassEnabled(), s),
            .lazy => |aid_arr| try dflashEdgesProbsFusedWithMassArr(cands_flat, unary_flat, hp, sel.predecessor_codebook, sel.successor_codebook, aid_arr, eff_drafts, tk.k, trueMassEnabled(), s),
        };
        return .{ .cands_flat = cands_flat, .probs = probs, .k = tk.k };
    }

    const max_df2_pg_inputs: usize = 40;

    inline fn ptrAddr(p: ?*anyopaque) usize {
        return if (p) |non_null| @intFromPtr(non_null) else 0;
    }

    fn linearWeightCtx(lw: *const LinearWeight) usize {
        return switch (lw.*) {
            .bf16 => |a| ptrAddr(a.ctx),
            .hint8 => |*hw| ptrAddr(hw.q.ctx),
            .q4 => |*qw| ptrAddr(qw.w.ctx),
        };
    }

    fn dflash2Fingerprint(w: *const Dflash2Weights) precompiled_graph.Dflash2Fingerprint {
        return .{
            .layers_ptr = @intFromPtr(w.layers.ptr),
            .layers_len = w.layers.len,
            .hidden_norm_ctx = w.hidden_norm.ctx,
            .norm_ctx = w.norm.ctx,
            .s_ctx = w.s.ctx,
            .sel_pred_ctx = if (w.selector) |*sel| sel.predecessor_codebook.ctx else null,
        };
    }

    const SoloDf2PgBuildCtx = struct {
        w: *const Dflash2Weights,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        q_len: u32,
        prefix_len: u32 = 1,
        eff_drafts: usize,
        splits: c_int,
        attn_mask_mode: c_int,
        use_fused_conv_norm: bool,
        use_fused_conv: bool,
        use_fused_swiglu: bool,
        use_nax_attn: bool,
        has_ring_dep: bool,
        has_sm: bool,
        out_k: usize = 0,
    };

    fn buildSoloDf2Candidates(ctx: *SoloDf2PgBuildCtx, in_arrs: []const Array) anyerror![]Array {
        const w = ctx.w;
        const s = w.s;
        const cfg = &w.config;
        const n_layers = w.layers.len;
        const q_len_c: c_int = @intCast(ctx.q_len);
        const eff_drafts_c: c_int = @intCast(ctx.eff_drafts);
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const inter_c: c_int = @intCast(cfg.intermediate_size);

        const ids_arr = in_arrs[0];
        const anchor_id_arr = in_arrs[1];
        const pos_arr = in_arrs[2];
        const meta_arr = in_arrs[3];
        const sm_idx: usize = if (ctx.has_ring_dep) 4 + 2 * n_layers else 4 + n_layers;
        const sm_opt: ?Array = if (ctx.has_sm) in_arrs[sm_idx] else null;

        var x = blk_emb: {
            var emb = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb);
            try mlx.check(mlx.mlx_take_axis(&emb, ctx.embed_w, ids_arr, 0, s));
            var emb3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(emb3);
            try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, q_len_c, hidden_c }, 3, s));
            break :blk_emb try toDtypeLike(emb3, w.hidden_norm, s);
        };
        defer cmm.freeArr(&x);

        const fmeta_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
        const hoisted_qkv_fmeta = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
        defer _ = mlx.mlx_array_free(hoisted_qkv_fmeta);

        const st4_u = [_]c_int{ 1, 1, 1, 1 };
        var pre_normed: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_normed);

        for (w.layers, 0..) |*lw, li| {
            var normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&normed);
            if (pre_normed.ctx != null) {
                normed = pre_normed;
                pre_normed = .{ .ctx = null };
            } else {
                normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
            }

            var attn_prep: ?ConvPrep = if (lw.attention_conv) |*cv| blk_ap: {
                if (ctx.use_fused_conv) {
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

            const qkv = try matmulDraftLinear(attn_in, &lw.qkv_proj, s);
            defer _ = mlx.mlx_array_free(qkv);

            const qkv_heads = try dflashQkvNormRopeFusedWithMeta(
                qkv,
                lw.q_norm,
                lw.k_norm,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                pos_arr,
                hoisted_qkv_fmeta,
                cfg.rope_traditional,
                s,
            );
            defer {
                _ = mlx.mlx_array_free(qkv_heads.q);
                _ = mlx.mlx_array_free(qkv_heads.k);
                _ = mlx.mlx_array_free(qkv_heads.v);
            }

            const kv_in = in_arrs[4 + li];
            const sh_u = mlx.getShape(kv_in);
            var ctx_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ctx_k);
            try mlx.check(mlx.mlx_slice(&ctx_k, kv_in, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));
            var ctx_v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ctx_v);
            try mlx.check(mlx.mlx_slice(&ctx_v, kv_in, &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));

            const use_nax_layer = ctx.use_nax_attn and mlx.mlx_array_dtype(qkv_heads.q) == .bfloat16;
            const ring_dep_opt: ?Array = if (ctx.has_ring_dep) in_arrs[4 + n_layers + li] else null;
            const attn_flat = try dflashAttnWithMetaSplitsDepMode(
                qkv_heads.q,
                qkv_heads.k,
                qkv_heads.v,
                ctx_k,
                ctx_v,
                meta_arr,
                ctx.splits,
                ctx.attn_mask_mode,
                use_nax_layer,
                ring_dep_opt,
                s,
            );
            defer _ = mlx.mlx_array_free(attn_flat);

            const o_out = try matmulDraftLinear(attn_flat, &lw.o_proj, s);
            defer _ = mlx.mlx_array_free(o_out);

            var ff_normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&ff_normed);
            if (ctx.use_fused_conv_norm) {
                const attn_fin = try applyFinishConvAddAndNorm(
                    if (lw.attention_conv) |*cv| cv else null,
                    o_out,
                    if (attn_prep) |*cp| cp else null,
                    x,
                    lw.post_attention_layernorm,
                    cfg.rms_norm_eps,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = attn_fin.res;
                ff_normed = attn_fin.normed;
            } else {
                const h_mid = try applyFinishConvAndAdd(
                    if (lw.attention_conv) |*cv| cv else null,
                    o_out,
                    if (attn_prep) |*cp| cp else null,
                    x,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = h_mid;
                ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
            }

            var mlp_prep: ?ConvPrep = if (lw.mlp_conv) |*cv| blk_mp: {
                if (ctx.use_fused_conv) {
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

            const gu = try matmulDraftLinear(mlp_in, &lw.gate_up_proj, s);
            defer _ = mlx.mlx_array_free(gu);
            const act = if (ctx.use_fused_swiglu)
                try dflashSwigluFused(gu, s)
            else blk_sw: {
                const gate = try sliceLastAxis(gu, 0, inter_c, s);
                defer _ = mlx.mlx_array_free(gate);
                const up = try sliceLastAxis(gu, inter_c, 2 * inter_c, s);
                defer _ = mlx.mlx_array_free(up);
                break :blk_sw try swiglu(gate, up, s);
            };
            defer _ = mlx.mlx_array_free(act);
            const down = try matmulDraftLinear(act, &lw.mlp_down, s);
            defer _ = mlx.mlx_array_free(down);

            if (ctx.use_fused_conv_norm) {
                const next_norm_w = if (li + 1 < n_layers) w.layers[li + 1].input_layernorm else w.norm;
                const mlp_fin = try applyFinishConvAddAndNorm(
                    if (lw.mlp_conv) |*cv| cv else null,
                    down,
                    if (mlp_prep) |*cp| cp else null,
                    x,
                    next_norm_w,
                    cfg.rms_norm_eps,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = mlp_fin.res;
                cmm.freeArr(&pre_normed);
                pre_normed = mlp_fin.normed;
            } else {
                const h_next = try applyFinishConvAndAdd(
                    if (lw.mlp_conv) |*cv| cv else null,
                    down,
                    if (mlp_prep) |*cp| cp else null,
                    x,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = h_next;
            }
        }

        var blk_hidden: Array = .{ .ctx = null };
        defer cmm.freeArr(&blk_hidden);
        if (pre_normed.ctx != null) {
            blk_hidden = pre_normed;
            pre_normed = .{ .ctx = null };
        } else {
            blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
        }

        var draft_hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(draft_hidden);
        const p_start_c: c_int = @intCast(ctx.prefix_len);
        try mlx.check(mlx.mlx_slice(&draft_hidden, blk_hidden, &[_]c_int{ 0, p_start_c, 0 }, 3, &[_]c_int{ 1, p_start_c + eff_drafts_c, hidden_c }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

        var dummy_topk_ns: u64 = 0;
        var dummy_hp_ns: u64 = 0;
        var dc = try candidatesFromHidden(
            w,
            draft_hidden,
            ctx.lm_head,
            ctx.q2_draft_head,
            sm_opt,
            ctx.eff_drafts,
            .{ .lazy = anchor_id_arr },
            null,
            &dummy_topk_ns,
            &dummy_hp_ns,
            s,
        );
        errdefer dc.deinit();
        ctx.out_k = dc.k;

        const outs = try std.heap.c_allocator.alloc(Array, 2);
        outs[0] = dc.cands_flat;
        outs[1] = dc.probs;
        return outs;
    }

    fn trySoloCandidatesPrecompiled(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        ids_arr: Array,
        anchor_id_arr: Array,
        pos_arr: Array,
        meta_arr: Array,
        splits: c_int,
        q_len_in: u32,
        eff_ctx_len: usize,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
    ) !?DraftCandidates {
        return self.trySoloCandidatesPrecompiledWithPrefix(
            w,
            ids_arr,
            anchor_id_arr,
            pos_arr,
            meta_arr,
            splits,
            q_len_in,
            1,
            0,
            0,
            eff_ctx_len,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
            false,
        );
    }

    fn trySoloCandidatesPrecompiledWithPrefix(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        ids_arr: Array,
        anchor_id_arr: Array,
        pos_arr: Array,
        meta_arr: Array,
        splits: c_int,
        q_len_in: u32,
        prefix_len_in: u32,
        block_causal_prefix: u32,
        pg_kind: u8,
        eff_ctx_len: usize,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        capture_only: bool,
    ) !?DraftCandidates {
        if (!precompiled_graph.isDflash2Enabled() or !precompiled_graph.isAvailableFor(.df2)) return null;
        const s = w.s;
        if (!mlx.streamIsGpu(s) or w.selector == null or noSelectorEnabled()) return null;
        const cfg = &w.config;
        if (eff_drafts == 0 or eff_ctx_len == 0 or splits <= 0 or splits > std.math.maxInt(u16)) return null;
        if (prefix_len_in == 0 or prefix_len_in > 31) return null;
        const is_causal = causalEnabled(cfg.is_causal);
        const q_len: u32 = if (prefix_len_in > 1)
            @intCast(@as(usize, prefix_len_in) + eff_drafts)
        else if (is_causal)
            @intCast(1 + eff_drafts)
        else
            cfg.block_size;
        if (q_len_in != q_len or q_len > std.math.maxInt(u16) or eff_drafts > std.math.maxInt(u16)) return null;
        const eff_bc_prefix: u32 = if (!is_causal and block_causal_prefix >= 2 and block_causal_prefix < q_len and block_causal_prefix <= 31) block_causal_prefix else 0;
        const attn_mask_mode: c_int = if (is_causal) 1 else @intCast(eff_bc_prefix);

        const use_fused_conv_norm = fusedConvNormEnabled();
        const use_fused_conv = fusedConvEnabled() or use_fused_conv_norm;
        const use_fused_qkv_rope = fusedQkvRopeEnabled() and cfg.head_dim % 2 == 0;
        const use_fused_swiglu = fusedSwigluEnabled();
        const use_nax_attn = naxAttnSupportedForQ(w, q_len, s);
        const use_fused_attn = fusedAttnSupportedForQ(w, q_len, s);
        if (!use_fused_attn or !use_fused_qkv_rope) return null;

        const n_layers = w.layers.len;
        if (n_layers == 0 or n_layers > Dflash2GroupKvPool.max_pool_layers or self.layers.len != n_layers) return null;
        if (self.cap == 0 or self.cap > std.math.maxInt(u32)) return null;

        if (ids_arr.ctx == null or anchor_id_arr.ctx == null or pos_arr.ctx == null or meta_arr.ctx == null) return null;
        const ids_sh = mlx.getShape(ids_arr);
        if (ids_sh.len != 1 or ids_sh[0] != @as(c_int, @intCast(q_len))) return null;
        const aid_sh = mlx.getShape(anchor_id_arr);
        if (aid_sh.len != 1 or aid_sh[0] != 1 or mlx.mlx_array_dtype(anchor_id_arr) != .int32) return null;
        const pos_sh = mlx.getShape(pos_arr);
        if (pos_sh.len != 1 or pos_sh[0] != 1 or mlx.mlx_array_dtype(pos_arr) != .int32) return null;
        const meta_sh = mlx.getShape(meta_arr);
        if (meta_sh.len != 1 or meta_sh[0] != 5 or mlx.mlx_array_dtype(meta_arr) != .int32) return null;

        const kv_h_c: c_int = @intCast(cfg.num_key_value_heads);
        const hd_c: c_int = @intCast(cfg.head_dim);
        const cap_c: c_int = @intCast(self.cap);
        var kv_dt_u8: u8 = 0;
        var ring_dep_cnt: usize = 0;
        for (0..n_layers) |li| {
            if (w.layers[li].q_norm.ctx == null or w.layers[li].k_norm.ctx == null) return null;
            const kvb = self.layers[li].kv_buf;
            if (kvb.ctx == null) return null;
            const ksh = mlx.getShape(kvb);
            if (ksh.len != 4 or ksh[0] != 2 or ksh[1] != kv_h_c or ksh[2] != cap_c or ksh[3] != hd_c) return null;
            const cur_dt: u8 = @intCast(@intFromEnum(mlx.mlx_array_dtype(kvb)));
            if (li == 0) kv_dt_u8 = cur_dt else if (cur_dt != kv_dt_u8) return null;
            if (self.layers[li].ring_dep.ctx != null) {
                const dsh = mlx.getShape(self.layers[li].ring_dep);
                if (dsh.len != 1 or dsh[0] != 1 or mlx.mlx_array_dtype(self.layers[li].ring_dep) != .int32) return null;
                ring_dep_cnt += 1;
            }
        }
        if (ring_dep_cnt != 0 and ring_dep_cnt != n_layers) return null;
        const has_ring_dep = (ring_dep_cnt == n_layers);

        const sm_opt: ?Array = if (suppress_mask) |sm| (if (sm.ctx != null) sm else null) else null;
        const has_sm = sm_opt != null;
        var sm_dt_u8: u8 = 0;
        var sm_nd_u8: u8 = 0;
        var sm_dim0_u32: u32 = 0;
        if (sm_opt) |sm| {
            sm_dt_u8 = @intCast(@intFromEnum(mlx.mlx_array_dtype(sm)));
            sm_nd_u8 = @intCast(mlx.mlx_array_ndim(sm));
            if (sm_nd_u8 != 1) return null;
            const d0 = mlx.getShape(sm)[0];
            if (d0 < 0) return null;
            var sm_avail = false;
            if (mlx._mlx_array_is_available(&sm_avail, sm) == 0 and sm_avail) {
                if (d0 > 1 and mlx.mlx_array_strides(sm)[0] != 1) return null;
            }
            sm_dim0_u32 = @intCast(d0);
        }

        var inputs: [max_df2_pg_inputs]Array = @splat(.{ .ctx = null });
        inputs[0] = ids_arr;
        inputs[1] = anchor_id_arr;
        inputs[2] = pos_arr;
        inputs[3] = meta_arr;
        for (0..n_layers) |li| inputs[4 + li] = self.layers[li].kv_buf;
        var n_in: usize = 4 + n_layers;
        if (has_ring_dep) {
            for (0..n_layers) |li| inputs[n_in + li] = self.layers[li].ring_dep;
            n_in += n_layers;
        }
        if (sm_opt) |sm| {
            inputs[n_in] = sm;
            n_in += 1;
        }
        for (inputs[0..n_in]) |in_arr| {
            if (!precompiled_graph.isRowContiguousIfAvailable(in_arr)) return null;
        }

        const eff_top_k: u32 = @min(cfg.selector_top_k, cfg.vocab_size);
        if (eff_top_k > std.math.maxInt(u16)) return null;
        const q2_active = q2HeadEnabled() and q2_draft_head != null and cfg.output_multiplier == 1.0 and cfg.logit_softcap == 0.0 and eff_top_k > 0 and eff_top_k <= 32;
        const early_kick_ops = precompiled_graph.earlyKickOps();
        const tile_mode_u32: u32 = @as(u32, h8l.smallMBlockTileMode() & 0xF);

        var flags_a: u32 = 0;
        if (is_causal) flags_a |= (1 << 0);
        if (use_fused_conv_norm) flags_a |= (1 << 1);
        if (use_fused_conv) flags_a |= (1 << 2);
        flags_a |= (1 << 3); // use_fused_qkv_rope
        if (use_fused_swiglu) flags_a |= (1 << 4);
        if (use_nax_attn) flags_a |= (1 << 5);
        if (q2_active) flags_a |= (1 << 6);
        if (trueMassEnabled()) flags_a |= (1 << 7);
        if (has_sm) flags_a |= (1 << 8);
        if (cmm.inMultiStreamGroup()) flags_a |= (1 << 9);
        if (tnx.hint8_decode.q2WideNaxEnabled()) flags_a |= (1 << 10);
        if (tnx.hint8_decode.q2WideNaxM128Enabled()) flags_a |= (1 << 11);
        if (tnx.hint8_decode.q2WideNaxI8Enabled()) flags_a |= (1 << 12);
        if (has_ring_dep) flags_a |= (1 << 13);
        if (q4RowInvDraftEnabled()) flags_a |= (1 << 15);
        flags_a |= (tile_mode_u32 << 16);
        flags_a |= (@as(u32, @intCast(n_layers)) << 20);

        const ids_dt_u8: u8 = @intCast(@intFromEnum(mlx.mlx_array_dtype(ids_arr)));
        const prefix_key_bits: u32 = if (prefix_len_in > 1) (@as(u32, prefix_len_in & 0x1F) << 22) else 0;
        const bc_key_bits: u32 = if (eff_bc_prefix >= 2) (@as(u32, eff_bc_prefix & 0x1F) << 27) else 0;
        const flags_b: u32 = (@as(u32, ids_dt_u8)) |
            (@as(u32, kv_dt_u8) << 6) |
            (@as(u32, sm_dt_u8) << 12) |
            (@as(u32, sm_nd_u8 & 0xF) << 18) |
            prefix_key_bits |
            bc_key_bits;

        const key: precompiled_graph.Dflash2Key = .{
            .embed_ctx = ptrAddr(embed_w.ctx),
            .lm_head_ctx = linearWeightCtx(lm_head),
            .q2_ctx = if (q2_draft_head) |q2| ptrAddr(q2.q.ctx) else 0,
            .flags_a = flags_a,
            .flags_b = flags_b,
            .cap = @intCast(self.cap),
            .sm_dim0 = sm_dim0_u32,
            .pool_cap = 0,
            .batch = 1,
            .q_len = @intCast(q_len),
            .eff_drafts = @intCast(eff_drafts),
            .splits = @intCast(splits),
            .top_k = @intCast(eff_top_k),
            .early_kick = @intCast(@max(early_kick_ops, 0)),
            .kind = pg_kind,
        };

        const df2_cache = try precompiled_graph.getOrCreateDflash2Cache(@intFromPtr(w), dflash2Fingerprint(w));
        const cached: precompiled_graph.Dflash2CachedEntry = switch (df2_cache.lookup(key)) {
            .unsupported, .cache_full => return null,
            .hit => |entry| if (capture_only) return null else entry,
            .miss => blk_compile: {
                precompiled_graph.ensureInputsScheduled(inputs[0..n_in]);
                var bctx: SoloDf2PgBuildCtx = .{
                    .w = w,
                    .embed_w = embed_w,
                    .lm_head = lm_head,
                    .q2_draft_head = q2_draft_head,
                    .q_len = q_len,
                    .prefix_len = prefix_len_in,
                    .eff_drafts = eff_drafts,
                    .splits = splits,
                    .attn_mask_mode = attn_mask_mode,
                    .use_fused_conv_norm = use_fused_conv_norm,
                    .use_fused_conv = use_fused_conv,
                    .use_fused_swiglu = use_fused_swiglu,
                    .use_nax_attn = use_nax_attn,
                    .has_ring_dep = has_ring_dep,
                    .has_sm = has_sm,
                };
                const t_cap0 = if (precompiled_graph.logEnabled()) precompiled_graph.monoNs() else 0;
                var compiled_g = precompiled_graph.compileFor(
                    .df2,
                    SoloDf2PgBuildCtx,
                    &bctx,
                    buildSoloDf2Candidates,
                    inputs[0..n_in],
                    s,
                    early_kick_ops,
                ) catch |err| {
                    if (!capture_only) {
                        df2_cache.markUnsupported(key);
                        if (!g_df2_pg_solo_fallback_logged.swap(true, .monotonic)) {
                            log.info("[qwen4_hint8] PrecompiledGraph DFlash2 solo fallback to eager (Q={d}, splits={d}): {s}\n", .{
                                q_len, splits, @errorName(err),
                            });
                        }
                    } else if (precompiled_graph.logEnabled()) {
                        log.info("[qwen4_hint8] DFlash2 solo prewarm skipped (Q={d}, splits={d}, ring_dep={}): {s}\n", .{
                            q_len, splits, has_ring_dep, @errorName(err),
                        });
                    }
                    return null;
                };
                if (precompiled_graph.logEnabled()) {
                    const cap_ns = precompiled_graph.monoNs() - t_cap0;
                    const st = compiled_g.stats() catch precompiled_graph.Stats{};
                    precompiled_graph.logDflash2CaptureStats(if (pg_kind == 3) "solo_chain2" else "solo", 1, @intCast(q_len), @intCast(splits), st, cap_ns);
                }
                const put_entry = df2_cache.putCompiled(key, compiled_g, @intCast(n_in), 2, @intCast(bctx.out_k)) catch |err| {
                    compiled_g.deinit();
                    if (err == error.PrecompiledGraphCacheFull) return null;
                    return err;
                };
                if (capture_only) return null;
                break :blk_compile put_entry;
            },
        };

        const lazy_mode = precompiled_graph.isLazyAvailableFor(.df2);
        if (!g_df2_pg_solo_engaged_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged PrecompiledGraph DFlash2 solo draft (Q={d}, eff_drafts={d}, cap={d}, splits={d}, lazy={})\n", .{
                q_len, eff_drafts, self.cap, splits, lazy_mode,
            });
        }

        if (!lazy_mode) {
            precompiled_graph.ensureInputsScheduled(inputs[0..n_in]);
        }
        var out_buf: [2]Array = @splat(.{ .ctx = null });
        const n_out = (if (lazy_mode)
            cached.graph.runLazyIntoBuf(inputs[0..n_in], &out_buf)
        else
            cached.graph.runIntoBuf(inputs[0..n_in], &out_buf, true)) catch |err| {
            if (!g_df2_pg_solo_fallback_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] PrecompiledGraph DFlash2 solo replay fallback to eager (Q={d}, splits={d}, lazy={}): {s}\n", .{
                    q_len, splits, lazy_mode, @errorName(err),
                });
            }
            return null;
        };
        defer for (out_buf[0..n_out]) |*oa| cmm.freeArr(oa);
        if (n_out != 2) {
            if (!g_df2_pg_solo_fallback_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] PrecompiledGraph DFlash2 solo replay output mismatch (Q={d}, splits={d}, got={d}, want=2)\n", .{
                    q_len, splits, n_out,
                });
            }
            return null;
        }

        const cands_flat = out_buf[0];
        out_buf[0] = .{ .ctx = null };
        const probs = out_buf[1];
        out_buf[1] = .{ .ctx = null };
        return .{ .cands_flat = cands_flat, .probs = probs, .k = @intCast(cached.top_k) };
    }

    fn trySoloTreeCandidatesHostPrecompiled(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
    ) !?DraftCandidates {
        if (!precompiled_graph.isDflash2Enabled() or !precompiled_graph.isAvailableFor(.df2)) return null;
        const cfg = &w.config;
        const is_causal = causalEnabled(cfg.is_causal);
        const q_len: u32 = if (is_causal) @intCast(1 + eff_drafts) else cfg.block_size;
        const bs: usize = @intCast(q_len);
        if (bs == 0 or bs > max_block_size or self.cap == 0) return null;
        const anchor_pos = self.absLen();
        const skip: usize = if (self.ctx_len > 0)
            @min(self.ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| self.base_pos)
        else
            0;
        const eff_ctx_len = self.ctx_len - skip;
        if (eff_ctx_len == 0) return null;

        var blk_ids: [max_block_size]i32 = undefined;
        blk_ids[0] = @intCast(anchor_token);
        for (1..bs) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);
        const ids_arr = mlx.mlx_array_new_data(blk_ids[0..bs].ptr, &[_]c_int{@intCast(q_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(ids_arr);

        const aid_i32: i32 = @intCast(anchor_token);
        const anchor_id_arr = mlx.mlx_array_new_data(&aid_i32, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(anchor_id_arr);

        const pos_i32: i32 = @intCast(anchor_pos);
        const pos_arr = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);

        const ctx_start: usize = (self.head + skip) % self.cap;
        const hoisted_attn = computeAttnSplitsAndMeta(
            ctx_start,
            eff_ctx_len,
            @intCast(self.cap),
            @intCast(q_len),
            @intCast(cfg.num_key_value_heads),
            cfg.sliding_window,
            attnSplitsCfg(),
        );
        defer if (hoisted_attn.meta_arr.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_attn.meta_arr);
        };

        return self.trySoloCandidatesPrecompiled(
            w,
            ids_arr,
            anchor_id_arr,
            pos_arr,
            hoisted_attn.meta_arr,
            hoisted_attn.splits,
            q_len,
            eff_ctx_len,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
        );
    }

    fn trySoloPrefixCandidatesHostPrecompiled(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        prefix_tokens: []const u32,
        eff_drafts: usize,
        block_causal_prefix: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
    ) !?DraftCandidates {
        if (!precompiled_graph.isDflash2Enabled() or !precompiled_graph.isAvailableFor(.df2)) return null;
        const cfg = &w.config;
        const prefix_len = prefix_tokens.len;
        if (prefix_len < 2 or prefix_len > 31 or eff_drafts == 0) return null;
        const bs: usize = prefix_len + eff_drafts;
        if (bs > max_block_size or bs > cfg.sliding_window or self.cap == 0) return null;
        const q_len: u32 = @intCast(bs);
        const anchor_pos = self.absLen();
        const skip: usize = if (self.ctx_len > 0)
            @min(self.ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| self.base_pos)
        else
            0;
        const eff_ctx_len = self.ctx_len - skip;
        if (eff_ctx_len == 0) return null;

        var blk_ids: [max_block_size]i32 = undefined;
        for (prefix_tokens, 0..) |tok, pi| blk_ids[pi] = @intCast(tok);
        for (prefix_len..bs) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);
        const ids_arr = mlx.mlx_array_new_data(blk_ids[0..bs].ptr, &[_]c_int{@intCast(q_len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(ids_arr);

        const aid_i32: i32 = @intCast(prefix_tokens[prefix_len - 1]);
        const anchor_id_arr = mlx.mlx_array_new_data(&aid_i32, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(anchor_id_arr);

        const pos_i32: i32 = @intCast(anchor_pos);
        const pos_arr = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);

        const ctx_start: usize = (self.head + skip) % self.cap;
        const hoisted_attn = computeAttnSplitsAndMeta(
            ctx_start,
            eff_ctx_len,
            @intCast(self.cap),
            @intCast(q_len),
            @intCast(cfg.num_key_value_heads),
            cfg.sliding_window,
            attnSplitsCfg(),
        );
        defer if (hoisted_attn.meta_arr.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_attn.meta_arr);
        };

        return self.trySoloCandidatesPrecompiledWithPrefix(
            w,
            ids_arr,
            anchor_id_arr,
            pos_arr,
            hoisted_attn.meta_arr,
            hoisted_attn.splits,
            q_len,
            @intCast(prefix_len),
            block_causal_prefix,
            3,
            eff_ctx_len,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
            false,
        );
    }

    /// Confidence-gated Chained Pass-2 DFlash2 extension (`MLX_SERVE_QWEN4_DFLASH2_CHAIN2=1`).
    /// Runs `[anchor, d1..d7, mask x 7]` (`q_len=15`) at RoPE `p0..p0+14` against the unchanged
    /// `ctx_kv[0..p0-1]` ring (ZERO ring mutation, ZERO target-trunk calls, full PG `kind=3` reuse).
    /// Returns `true` if at least one Pass-2 node was appended to `res`.
    pub fn extendTreeChain2WithEv(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        res: *TreeResult,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        stops: []const u32,
        pass1_depth: usize,
        cap: usize,
        max_w: usize,
        max_children: usize,
        ev_step_ms: f32,
        ev_base_ms: f32,
    ) !bool {
        if (w.selector == null or noSelectorEnabled()) return false;
        const target_w: usize = @min(max_w, max_block_size);
        const trig = selectChain2Leaf(res, pass1_depth, cap, target_w, chain2MinP7(), chain2MinStep7(), stops) orelse return false;

        const cfg = &w.config;
        const prefix_len = trig.prefix_len;
        const pass2_drafts = maxDraftTokens(cfg.draftCount());
        if (pass2_drafts == 0) return false;
        const q_len_u = prefix_len + pass2_drafts;
        if (q_len_u > max_block_size or q_len_u > cfg.sliding_window) return false;

        const max_add_depth: usize = @min(pass2_drafts, cap - trig.leaf_depth);
        if (max_add_depth == 0) return false;

        const is_causal = causalEnabled(cfg.is_causal);
        const block_causal_prefix: u32 = if (!is_causal and chain2BlockCausalEnabled() and prefix_len >= 2) @intCast(prefix_len) else 0;
        const prefix_slice = trig.prefix_tokens[0..prefix_len];
        const d7_anchor = prefix_slice[prefix_len - 1];

        var dc: DraftCandidates = if (try self.trySoloPrefixCandidatesHostPrecompiled(
            w,
            prefix_slice,
            pass2_drafts,
            block_causal_prefix,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
        )) |pg_dc| pg_dc else blk_eager: {
            const draft_hidden = try self.forwardDraftHiddenAtPrefix(w, prefix_slice, pass2_drafts, block_causal_prefix, embed_w, w.s);
            defer _ = mlx.mlx_array_free(draft_hidden);
            var topk_ns: u64 = 0;
            var hp_ns: u64 = 0;
            break :blk_eager try candidatesFromHidden(
                w,
                draft_hidden,
                lm_head,
                q2_draft_head,
                suppress_mask,
                pass2_drafts,
                .{ .host = d7_anchor },
                null,
                &topk_ns,
                &hp_ns,
                w.s,
            );
        };
        defer dc.deinit();

        const eval_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        _ = mlx.mlx_vector_array_append_value(eval_vec, dc.cands_flat);
        _ = mlx.mlx_vector_array_append_value(eval_vec, dc.probs);
        try mlx.check(mlx.mlx_eval(eval_vec));

        const cptr = mlx.mlx_array_data_int32(dc.cands_flat) orelse return error.MlxArrayDataNull;
        const pptr = mlx.mlx_array_data_float32(dc.probs) orelse return error.MlxArrayDataNull;
        const prev_len = res.len;
        extendTreeFromLeafEv(
            res,
            trig.leaf_idx,
            trig.leaf_depth,
            trig.leaf_score,
            cptr[0 .. pass2_drafts * dc.k],
            pptr[0 .. pass2_drafts * dc.k * dc.k],
            pass2_drafts,
            max_add_depth,
            dc.k,
            target_w,
            max_children,
            stops,
            calibSlope(),
            calibDecay(),
            ev_step_ms,
            ev_base_ms,
            evMinWidth(),
        );
        return res.len > prev_len;
    }

    /// The overlap's queued draft (`draft_overlap.zig`): the block forward and the selector inputs for the next round,
    /// from `lazy`'s arrays. Nothing is evaluated.
    pub fn draftCandidatesLazy(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        lazy: *const LazyAnchor,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
    ) !DraftCandidates {
        if (try self.trySoloCandidatesPrecompiled(
            w,
            lazy.ids,
            lazy.anchor_id,
            lazy.pos,
            lazy.meta,
            lazy.splits,
            lazy.q_len,
            lazy.eff_ctx_len,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
        )) |pg_dc| {
            return pg_dc;
        }
        const draft_hidden = try self.forwardDraftHiddenAt(w, .{ .lazy = lazy }, embed_w, eff_drafts, null, w.s);
        defer _ = mlx.mlx_array_free(draft_hidden);
        var topk_ns: u64 = 0;
        var hp_ns: u64 = 0;
        return candidatesFromHidden(w, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, .{ .lazy = lazy.anchor_id }, null, &topk_ns, &hp_ns, w.s);
    }

    /// The best-first EV tree from evaluated candidates (`cands_flat`, `probs`).
    pub fn treeFromCandidates(
        anchor_token: u32,
        cands_flat: Array,
        probs: Array,
        eff_drafts: usize,
        k: usize,
        target_w: usize,
        max_children: usize,
        stops: []const u32,
    ) !TreeResult {
        return treeFromCandidatesWithEv(anchor_token, cands_flat, probs, eff_drafts, k, target_w, max_children, stops, evStepMs(), evBaseMs());
    }

    /// The best-first EV tree from evaluated candidates using caller-selected `(ev_step_ms, ev_base_ms)`.
    pub fn treeFromCandidatesWithEv(
        anchor_token: u32,
        cands_flat: Array,
        probs: Array,
        eff_drafts: usize,
        k: usize,
        target_w: usize,
        max_children: usize,
        stops: []const u32,
        ev_step_ms: f32,
        ev_base_ms: f32,
    ) !TreeResult {
        const cptr = mlx.mlx_array_data_int32(cands_flat) orelse return error.MlxArrayDataNull;
        const pptr = mlx.mlx_array_data_float32(probs) orelse return error.MlxArrayDataNull;
        return buildBestFirstTreeEv(
            anchor_token,
            cptr[0 .. eff_drafts * k],
            pptr[0 .. eff_drafts * k * k],
            eff_drafts,
            k,
            target_w,
            max_children,
            stops,
            calibSlope(),
            calibDecay(),
            ev_step_ms,
            ev_base_ms,
            evMinWidth(),
        );
    }

    /// The window the next round's draft reads once a padded write's real rows are known: the ring stays full, so
    /// the skip, the window length and the attention split do not depend on the accept count; only the window's
    /// start does (`head + accepted + skip`, computed on the GPU).
    pub fn lazyWindow(self: *const Dflash2State, w: *const Dflash2Weights, q_len: u32) LazyWindow {
        const win: usize = w.config.sliding_window;
        const anchor_rel: usize = self.ctx_len; // anchor position minus the advanced base
        const skip: usize = @min(self.ctx_len, anchor_rel -| (win - 1));
        const eff = self.ctx_len - skip;
        const sk = computeSplitsAndKps(@as(c_int, @intCast(eff)) + @as(c_int, @intCast(q_len)), @intCast(w.config.num_key_value_heads), attnSplitsCfg());
        return .{ .skip = skip, .eff_ctx_len = eff, .kps = sk.kps, .splits = sk.splits };
    }

    /// Effective context length attended by the next draft round after `n_real` rows are accepted
    /// (`1 <= n_real <= overlap_pad_rows`), matching the serial path's `skip` and `ctx_len - skip`
    /// identically for all `cur_ctx_len` in `1..sliding_window` (including crossing `sliding_window`).
    pub fn nextEffCtxLen(cur_ctx_len: usize, n_real: usize, sliding_window: usize) usize {
        if (sliding_window <= 1) return 0;
        const total = cur_ctx_len + n_real;
        const next_ctx_len = @min(sliding_window, total);
        const next_skip: usize = if (next_ctx_len >= sliding_window) 1 else 0;
        return next_ctx_len - next_skip;
    }

    /// Pure `(splits, kps)` invariance check across all reachable accept counts `L = 1..p_rows`
    /// for a given `(cur_ctx_len, sliding_window, q_len, hkv, splits_cfg)`.
    /// Returns the invariant `LazyWindow` if every `L` in `1..p_rows` produces the exact same
    /// `(splits, kps)`, or `null` if any reachable `L` crosses a `splits` or `kps` boundary.
    pub fn computeLazyWindowChecked(
        cur_ctx_len: usize,
        sliding_window: usize,
        q_len: u32,
        p_rows: usize,
        hkv: u32,
        splits_cfg: c_int,
    ) ?LazyWindow {
        if (cur_ctx_len == 0 or cur_ctx_len > sliding_window or p_rows == 0 or sliding_window <= 1 or hkv == 0) return null;
        const hkv_c: c_int = @intCast(hkv);
        const q_c: c_int = @intCast(q_len);
        const eff1 = nextEffCtxLen(cur_ctx_len, 1, sliding_window);
        if (eff1 == 0) return null;
        const sk1 = computeSplitsAndKps(@as(c_int, @intCast(eff1)) + q_c, hkv_c, splits_cfg);
        if (p_rows > 1) {
            for (2..p_rows + 1) |l| {
                const eff_l = nextEffCtxLen(cur_ctx_len, l, sliding_window);
                if (eff_l == 0) return null;
                const sk_l = computeSplitsAndKps(@as(c_int, @intCast(eff_l)) + q_c, hkv_c, splits_cfg);
                if (sk_l.splits != sk1.splits or sk_l.kps != sk1.kps) return null;
            }
        }
        const next_ctx_1 = @min(sliding_window, cur_ctx_len + 1);
        const skip1: usize = if (next_ctx_1 >= sliding_window) 1 else 0;
        return .{ .skip = skip1, .eff_ctx_len = eff1, .kps = sk1.kps, .splits = sk1.splits };
    }

    /// Next-round `LazyWindow` verified to have identical `(splits, kps)` across all reachable `L = 1..p_rows`.
    pub fn lazyWindowChecked(self: *const Dflash2State, w: *const Dflash2Weights, q_len: u32, p_rows: usize) ?LazyWindow {
        return computeLazyWindowChecked(
            self.ctx_len,
            @as(usize, w.config.sliding_window),
            q_len,
            p_rows,
            w.config.num_key_value_heads,
            attnSplitsCfg(),
        );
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
        var h_parts: [max_dflash_batch]Array = @splat(.{ .ctx = null });
        var f_parts: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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
            var fin_parts: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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

    fn applyFinishConvAddAndNormBatch(
        cv_opt: ?*const DynConv,
        sub_out: Array, // [1, B * q_len, hidden]
        prep_opt: ?*const ConvPrep,
        x_in: Array, // [1, B * q_len, hidden]
        norm_w: Array, // [hidden]
        eps: f32,
        block_len: c_int,
        b_cnt: usize,
        ksize: u32,
        group_size: u32,
        use_fused: bool,
        s: Stream,
    ) !FinishConvNormOut {
        if (cv_opt) |cv| {
            const f_dyn = prep_opt.?.finish_dyn;
            const dsh = mlx.getShape(f_dyn);
            if (use_fused and dsh.len == 3) {
                if (try convFinishAddRmsNormV2Batch(cv, sub_out, f_dyn, x_in, norm_w, eps, ksize, group_size, block_len, s)) |fused| {
                    return fused;
                }
            }
        }
        const res = try applyFinishConvAndAddBatch(cv_opt, sub_out, prep_opt, x_in, block_len, b_cnt, ksize, group_size, use_fused, s);
        errdefer _ = mlx.mlx_array_free(res);
        const normed = try cmm.rmsNorm(res, norm_w, eps, s);
        return .{ .res = res, .normed = normed };
    }

    pub fn forwardDraftHiddenBatch(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        eff_drafts: usize,
        s: Stream,
    ) !Array {
        return forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, null, null, s);
    }

    pub fn forwardDraftHiddenBatchPooled(
        pool: *Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        eff_drafts: usize,
        s: Stream,
    ) !Array {
        return forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, pool, null, s);
    }

    fn forwardDraftHiddenBatchImpl(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        eff_drafts: usize,
        pool_opt: ?*Dflash2GroupKvPool,
        splits_b_override: ?c_int,
        s: Stream,
    ) !Array {
        const b_cnt = states.len;
        if (b_cnt == 0 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt) return error.InvalidDflash2Batch;
        const prev_ms_grp = cmm.setMultiStreamGroup(b_cnt >= 2);
        defer _ = cmm.setMultiStreamGroup(prev_ms_grp);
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

        const blk_ids = try w.allocator.alloc(i32, b_cnt * bs);
        defer w.allocator.free(blk_ids);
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

        const use_fused_conv_norm = fusedConvNormEnabled() and mlx.streamIsGpu(s);
        const use_fused_conv = fusedConvEnabled() or use_fused_conv_norm;
        const use_fused_qkv_rope = fusedQkvRopeEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
        const use_fused_swiglu = fusedSwigluEnabled() and mlx.streamIsGpu(s);
        const use_nax_attn = naxAttnSupportedForQ(w, q_len, s);
        const use_fused_attn = fusedAttnSupportedForQ(w, q_len, s);
        var all_qk_norm = true;
        for (w.layers) |*lw_chk| {
            if (lw_chk.q_norm.ctx == null or lw_chk.k_norm.ctx == null) {
                all_qk_norm = false;
                break;
            }
        }
        const batch_attn_geom_ok = all_qk_norm and
            mlx.streamIsGpu(s) and
            cfg.head_dim % 8 == 0 and
            cfg.head_dim % 2 == 0 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8 and
            ((use_nax_attn and q_len <= 16) or q_len <= 8);
        const use_pool_attn = (pool_opt != null) and b_cnt >= 2 and batch_attn_geom_ok and w.layers.len <= Dflash2GroupKvPool.max_pool_layers;
        const use_batch_attn = use_pool_attn or (batchAttnEnabled() and batch_attn_geom_ok);

        var pool_rows: [max_dflash_batch]i32 = @splat(-1);
        var pool_heads: [max_dflash_batch]usize = @splat(0);
        if (use_pool_attn) {
            const pool = pool_opt.?;
            const out_dt_p = mlx.mlx_array_dtype(w.hidden_norm);
            try pool.ensureCapacity(w.layers.len, b_cnt, @intCast(cfg.num_key_value_heads), @intCast(cfg.sliding_window), @intCast(cfg.head_dim), out_dt_p, s);
            for (0..b_cnt) |bi| {
                const st = states[bi];
                const row_idx = try pool.ensureSlotBound(st, s);
                pool_rows[bi] = @intCast(row_idx);
                pool_heads[bi] = pool.slots[row_idx].head;
            }
        } else if (pool_opt) |pool| {
            // Reject fallback to solo `st.layers[li].kv_buf` if any slot is still pool-bound.
            for (0..b_cnt) |bi| {
                if (pool.findSlot(Dflash2GroupKvPool.slotKey(states[bi])) != null) {
                    return error.InvalidDflash2Batch;
                }
            }
        }

        var anchor_pos_b: [max_dflash_batch]usize = @splat(0);
        var skip_b: [max_dflash_batch]usize = @splat(0);
        var eff_ctx_b: [max_dflash_batch]usize = @splat(0);
        var hoisted_has_ctx: [max_dflash_batch]bool = @splat(false);
        var hoisted_attn: [max_dflash_batch]AttnMetaAndSplits = @splat(.{ .meta_arr = .{ .ctx = null }, .kps = 32, .splits = 1 });
        defer for (0..b_cnt) |bi| {
            if (hoisted_attn[bi].meta_arr.ctx != null) _ = mlx.mlx_array_free(hoisted_attn[bi].meta_arr);
        };
        var mask_opts: [max_dflash_batch]?Array = @splat(null);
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
                @as(usize, @min(st.ctx_len, (ap -| (cfg.sliding_window - 1)) -| st.base_pos))
            else
                0;
            skip_b[bi] = sk;
            const ectx = st.ctx_len - sk;
            eff_ctx_b[bi] = ectx;
            const has_c = ectx > 0 and (st.layers[0].kv_buf.ctx != null or st.layers[0].k_buf.ctx != null);
            hoisted_has_ctx[bi] = has_c;
            if (!use_batch_attn) {
                const h_cs: usize = if (has_c) (st.head + sk) % st.cap else 0;
                const h_cl: usize = if (has_c) ectx else 0;
                if (use_fused_attn) {
                    hoisted_attn[bi] = computeAttnSplitsAndMeta(h_cs, h_cl, @intCast(st.cap), q_len_c, hoisted_hkv, cfg.sliding_window, hoisted_splits_cfg);
                } else {
                    mask_opts[bi] = try buildBlockMask(st.base_pos + sk, ectx, ap, q_len, cfg.sliding_window, is_causal, s);
                }
            }
        }

        const qkv_total_dim = q_dim + 2 * kv_dim;
        const hoisted_qkv_fmeta: Array = if (use_batch_attn or use_fused_qkv_rope) blk_bqf: {
            const fmeta_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            break :blk_bqf mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
        } else .{ .ctx = null };
        defer if (hoisted_qkv_fmeta.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_qkv_fmeta);
        };
        const hoisted_batch_qkv_pos: Array = if (use_batch_attn) blk_bqp: {
            var pos_buf: [max_dflash_batch]i32 = @splat(0);
            for (0..b_cnt) |bi| pos_buf[bi] = @intCast(anchor_pos_b[bi]);
            break :blk_bqp mlx.mlx_array_new_data(&pos_buf, &[_]c_int{b_c}, 1, .int32);
        } else .{ .ctx = null };
        defer if (hoisted_batch_qkv_pos.ctx != null) {
            _ = mlx.mlx_array_free(hoisted_batch_qkv_pos);
        };
        var hoisted_lane_qkv_pos: [max_dflash_batch]Array = @splat(.{ .ctx = null });
        defer for (0..b_cnt) |bi| cmm.freeArr(&hoisted_lane_qkv_pos[bi]);
        if (!use_batch_attn and use_fused_qkv_rope) {
            for (0..b_cnt) |bi| {
                const pos_i32: i32 = @intCast(anchor_pos_b[bi]);
                hoisted_lane_qkv_pos[bi] = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
            }
        }

        var pre_normed: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_normed);

        for (w.layers, 0..) |*lw, li| {
            var normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&normed);
            if (pre_normed.ctx != null) {
                normed = pre_normed;
                pre_normed = .{ .ctx = null };
            } else {
                normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
            }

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

            const qkv = try matmulDraftLinear(attn_in, &lw.qkv_proj, s);
            defer _ = mlx.mlx_array_free(qkv);

            const attn_flat = if (use_batch_attn) blk_ba: {
                const qkv_heads = try dflashQkvNormRopeBatchWithMeta(
                    qkv,
                    lw.q_norm,
                    lw.k_norm,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    hoisted_batch_qkv_pos,
                    hoisted_qkv_fmeta,
                    b_c,
                    q_len_c,
                    cfg.rope_traditional,
                    s,
                );
                defer {
                    _ = mlx.mlx_array_free(qkv_heads.q);
                    _ = mlx.mlx_array_free(qkv_heads.k);
                    _ = mlx.mlx_array_free(qkv_heads.v);
                }
                const use_nax_layer = use_nax_attn and mlx.mlx_array_dtype(qkv_heads.q) == .bfloat16;
                if (use_pool_attn) {
                    break :blk_ba try dflashAttnBatchPoolImpl(
                        qkv_heads.q,
                        qkv_heads.k,
                        qkv_heads.v,
                        pool_opt.?,
                        li,
                        pool_rows[0..b_cnt],
                        pool_heads[0..b_cnt],
                        skip_b[0..b_cnt],
                        eff_ctx_b[0..b_cnt],
                        cfg.sliding_window,
                        is_causal,
                        use_nax_layer,
                        splits_b_override,
                        s,
                    );
                }
                break :blk_ba try dflashAttnBatchWithMetaImpl(
                    qkv_heads.q,
                    qkv_heads.k,
                    qkv_heads.v,
                    states,
                    li,
                    skip_b[0..b_cnt],
                    eff_ctx_b[0..b_cnt],
                    cfg.sliding_window,
                    is_causal,
                    use_nax_layer,
                    splits_b_override,
                    s,
                );
            } else blk_per_lane: {
                var lane_attns: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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
                        const qkv_heads = try dflashQkvNormRopeFusedWithMeta(
                            qkv_b,
                            lw.q_norm,
                            lw.k_norm,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                            hoisted_lane_qkv_pos[bi],
                            hoisted_qkv_fmeta,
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
                        const lkv_b = &st.layers[li];
                        const has_ctx = eff_ctx_b[bi] > 0 and (lkv_b.k_buf.ctx != null or lkv_b.kv_buf.ctx != null);
                        const ring_dep_opt: ?Array = if (has_ctx and lkv_b.ring_dep.ctx != null) lkv_b.ring_dep else null;
                        var tmp_ctx_k: Array = .{ .ctx = null };
                        defer cmm.freeArr(&tmp_ctx_k);
                        var tmp_ctx_v: Array = .{ .ctx = null };
                        defer cmm.freeArr(&tmp_ctx_v);
                        const use_unified_b = (lkv_b.k_buf.ctx == null or ring_dep_opt != null);
                        const ctx_k = if (!has_ctx) bk else if (!use_unified_b) lkv_b.k_buf else blk_bk: {
                            const sh_u = mlx.getShape(lkv_b.kv_buf);
                            const st4_u = [_]c_int{ 1, 1, 1, 1 };
                            tmp_ctx_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&tmp_ctx_k, lkv_b.kv_buf, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));
                            break :blk_bk tmp_ctx_k;
                        };
                        const ctx_v = if (!has_ctx) bv else if (!use_unified_b) lkv_b.v_buf else blk_bv: {
                            const sh_u = mlx.getShape(lkv_b.kv_buf);
                            const st4_u = [_]c_int{ 1, 1, 1, 1 };
                            tmp_ctx_v = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&tmp_ctx_v, lkv_b.kv_buf, &[_]c_int{ 1, 0, 0, 0 }, 4, &[_]c_int{ 2, sh_u[1], sh_u[2], sh_u[3] }, 4, &st4_u, 4, s));
                            break :blk_bv tmp_ctx_v;
                        };
                        const use_nax_layer = use_nax_attn and mlx.mlx_array_dtype(q) == .bfloat16;
                        lane_attns[bi] = if (has_ctx == hoisted_has_ctx[bi] and hoisted_attn[bi].meta_arr.ctx != null)
                            try dflashAttnWithMetaSplitsDep(q, bk, bv, ctx_k, ctx_v, hoisted_attn[bi].meta_arr, hoisted_attn[bi].splits, is_causal, use_nax_layer, ring_dep_opt, s)
                        else
                            try dflashAttnImplDep(q, bk, bv, ctx_k, ctx_v, if (has_ctx) (st.head + skip_b[bi]) % st.cap else 0, if (has_ctx) eff_ctx_b[bi] else 0, cfg.sliding_window, is_causal, use_nax_layer, null, ring_dep_opt, s);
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

                if (b_cnt == 1) {
                    const out = lane_attns[0];
                    lane_attns[0] = .{ .ctx = null };
                    break :blk_per_lane out;
                }
                const vec = mlx.mlx_vector_array_new_data(&lane_attns, b_cnt);
                defer _ = mlx.mlx_vector_array_free(vec);
                var cat = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
                break :blk_per_lane cat;
            };
            defer _ = mlx.mlx_array_free(attn_flat);

            const o_out = try matmulDraftLinear(attn_flat, &lw.o_proj, s);
            defer _ = mlx.mlx_array_free(o_out);
            var ff_normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&ff_normed);
            if (use_fused_conv_norm) {
                const attn_fin = try applyFinishConvAddAndNormBatch(
                    if (lw.attention_conv) |*cv| cv else null,
                    o_out,
                    if (attn_prep) |*cp| cp else null,
                    x,
                    lw.post_attention_layernorm,
                    cfg.rms_norm_eps,
                    q_len_c,
                    b_cnt,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = attn_fin.res;
                ff_normed = attn_fin.normed;
            } else {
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
                ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
            }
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

            const nax_dn_cfg = if (naxSwigluEnabled() and mlx.streamIsGpu(s) and tnx.nax() and
                tot_q_c > tnx.hint8_gemv.max_m and
                lw.gate_up_proj == .hint8 and lw.mlp_down == .hint8 and
                lw.gate_up_proj.hint8.fmt.scale == .block and lw.gate_up_proj.hint8.fmt.h == 256 and lw.gate_up_proj.hint8.fmt.b == 256 and
                lw.mlp_down.hint8.fmt.scale == .block and lw.mlp_down.hint8.fmt.h == 256 and lw.mlp_down.hint8.fmt.b == 256 and
                lw.gate_up_proj.hint8.cols == @as(u32, @intCast(hidden_c)) and
                lw.gate_up_proj.hint8.rows == @as(u32, @intCast(2 * inter_c)) and
                lw.mlp_down.hint8.cols == @as(u32, @intCast(inter_c)) and
                lw.mlp_down.hint8.rows == @as(u32, @intCast(hidden_c)) and
                @rem(hidden_c, 256) == 0 and @rem(inter_c, 256) == 0)
            blk_dn_cfg: {
                const tile_mode_df = if (cmm.inMultiStreamGroup()) h8l.smallMBlockTileMode() else 0;
                const dn_n: c_int = @intCast(lw.mlp_down.hint8.rows);
                const dn_k: c_int = @intCast(lw.mlp_down.hint8.cols);
                break :blk_dn_cfg (if (tile_mode_df > 0)
                    tnx.tune.qwen4SmallMBlockConfig(tile_mode_df, lw.mlp_down.hint8.fmt, tot_q_c, dn_n, dn_k)
                else
                    null) orelse tnx.blockConfigFor(lw.mlp_down.hint8.fmt, tot_q_c, dn_n, dn_k);
            } else null;
            const down = if (nax_dn_cfg) |blk_cfg| blk_nax_mlp: {
                const gu_hw = &lw.gate_up_proj.hint8;
                const dn_hw = &lw.mlp_down.hint8;
                if (!g_nax_swiglu_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] DFlash2 engaged NAX fused SwiGLU+H256+quant MLP epilogue (M={d}, K={d}, I={d})\n", .{ tot_q_c, hidden_c, inter_c });
                }
                var mlp_2d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mlp_2d);
                try mlx.check(mlx.mlx_reshape(&mlp_2d, mlp_in, &[_]c_int{ tot_q_c, hidden_c }, 2, s));
                var mlp_2d_c = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mlp_2d_c);
                try mlx.check(mlx.mlx_contiguous(&mlp_2d_c, mlp_2d, false, s));
                var qx_mlp = try tnx.quantizeI8(mlp_2d_c, gu_hw.fmt, .x, s);
                defer qx_mlp.deinit();
                var q_act = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx_mlp.q, gu_hw.q, qx_mlp.s, gu_hw.s, s);
                defer q_act.deinit();
                const dn_2d = try tnx.gemmI8Block(q_act.q, dn_hw.q, q_act.s, dn_hw.s, blk_cfg, mlx.mlx_array_dtype(x), s);
                defer _ = mlx.mlx_array_free(dn_2d);
                var dn_3d = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(dn_3d);
                try mlx.check(mlx.mlx_reshape(&dn_3d, dn_2d, &[_]c_int{ 1, tot_q_c, hidden_c }, 3, s));
                break :blk_nax_mlp dn_3d;
            } else blk_std_mlp: {
                const gu = try matmulDraftLinear(mlp_in, &lw.gate_up_proj, s);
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
                break :blk_std_mlp try matmulDraftLinear(act, &lw.mlp_down, s);
            };
            defer _ = mlx.mlx_array_free(down);

            if (use_fused_conv_norm) {
                const next_norm_w = if (li + 1 < w.layers.len) w.layers[li + 1].input_layernorm else w.norm;
                const mlp_fin = try applyFinishConvAddAndNormBatch(
                    if (lw.mlp_conv) |*cv| cv else null,
                    down,
                    if (mlp_prep) |*cp| cp else null,
                    x,
                    next_norm_w,
                    cfg.rms_norm_eps,
                    q_len_c,
                    b_cnt,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    use_fused_conv,
                    s,
                );
                _ = mlx.mlx_array_free(x);
                x = mlp_fin.res;
                cmm.freeArr(&pre_normed);
                pre_normed = mlp_fin.normed;
            } else {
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
        }

        var blk_hidden: Array = .{ .ctx = null };
        defer cmm.freeArr(&blk_hidden);
        if (pre_normed.ctx != null) {
            blk_hidden = pre_normed;
            pre_normed = .{ .ctx = null };
        } else {
            blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
        }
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
        const use_q2 = q2HeadEnabled() and q2_draft_head != null and lm_head.* == .hint8;
        const max_m = if (use_q2) tnx.hint8_decode.q2MaxM() else tnx.hint8_gemv.max_m;
        if (m_tot <= max_m) {
            return greedyDraftNoSelector(draft_hidden, vocab, lm_head, q2_draft_head, suppress_mask, s);
        }
        const h_dim = mlx.getShape(draft_hidden)[2];
        var parts: [max_dflash_batch * 2]Array = @splat(.{ .ctx = null });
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
    ) !DraftTopKResult {
        return extractDraftTopKBatchImpl(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, cfg.selector_top_k, true, trueMassEnabled(), !(tnx.hint8_decode.q2WideNaxEnabled() or tnx.hint8_decode.q2WideNaxM128Enabled() or tnx.hint8_decode.q2WideNaxI8Enabled()), s);
    }

    fn extractDraftTopKBatchImpl(
        cfg: *const Dflash2Config,
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        top_k_req: u32,
        allow_q2: bool,
        use_true_mass: bool,
        need_lse: bool,
        s: Stream,
    ) !DraftTopKResult {
        const m_tot = mlx.getShape(draft_hidden)[1];
        const eff_top_k: u32 = @min(top_k_req, cfg.vocab_size);
        const use_q2 = allow_q2 and q2HeadEnabled() and q2_draft_head != null and lm_head.* == .hint8 and
            cfg.output_multiplier == 1.0 and cfg.logit_softcap == 0.0 and eff_top_k > 0 and eff_top_k <= 32;
        const max_m = if (use_q2) tnx.hint8_decode.q2MaxM() else tnx.hint8_gemv.max_m;
        if (m_tot <= max_m) {
            const tk0 = try extractDraftTopKImpl(cfg, draft_hidden, lm_head, q2_draft_head, suppress_mask, eff_drafts, top_k_req, allow_q2, use_true_mass, need_lse, s);
            return .{ .ids = tk0.ids, .logprobs = tk0.logprobs, .k = tk0.k };
        }
        const h_dim = mlx.getShape(draft_hidden)[2];
        var id_parts: [max_dflash_batch * 2]Array = @splat(.{ .ctx = null });
        var lp_parts: [max_dflash_batch * 2]Array = @splat(.{ .ctx = null });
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
            var tk = try extractDraftTopKImpl(cfg, sl, lm_head, q2_draft_head, suppress_mask, eff_drafts, top_k_req, allow_q2, use_true_mass, need_lse, s);
            defer {
                cmm.freeArr(&tk.ids);
                cmm.freeArr(&tk.logprobs);
            }
            const t_sh = mlx.getShape(tk.ids);
            if (t_sh.len == 2) {
                var id3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(id3);
                try mlx.check(mlx.mlx_reshape(&id3, tk.ids, &[_]c_int{ 1, t_sh[0], t_sh[1] }, 3, s));

                var lp3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(lp3);
                try mlx.check(mlx.mlx_reshape(&lp3, tk.logprobs, &[_]c_int{ 1, t_sh[0], t_sh[1] }, 3, s));

                id_parts[n_parts] = id3;
                lp_parts[n_parts] = lp3;
            } else {
                id_parts[n_parts] = tk.ids;
                lp_parts[n_parts] = tk.logprobs;
                tk.ids = .{ .ctx = null };
                tk.logprobs = .{ .ctx = null };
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
        return draftBlockBatchImpl(null, states, w, anchor_tokens, embed_w, lm_head, q2_draft_head, suppress_masks, max_drafts, out_tokens, out_lens);
    }

    /// Pooled variant of `draftBlockBatch` using `Dflash2GroupKvPool` (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`).
    pub fn draftBlockBatchPooled(
        pool: *Dflash2GroupKvPool,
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
        return draftBlockBatchImpl(pool, states, w, anchor_tokens, embed_w, lm_head, q2_draft_head, suppress_masks, max_drafts, out_tokens, out_lens);
    }

    pub const LazyDraftBatch = struct {
        picks: Array, // [B, eff_drafts] int32 (unevaluated device tensor)
        eff_drafts: usize,
    };

    pub const LazyDraftBatchFork = struct {
        picks: Array = .{ .ctx = null }, // [B, 3] int32 (unevaluated device tensor)
        modes: Array = .{ .ctx = null }, // [B] int32 (unevaluated device tensor: 0=LINEAR, 1=FORK2, 2=FORK3)
        anc_all: Array = .{ .ctx = null }, // [B * 4] uint32 (unevaluated device tensor)
        pos_all: Array = .{ .ctx = null }, // [B * 4] int32 (unevaluated device tensor)
        eff_drafts: usize = 3,

        pub fn deinit(self: *LazyDraftBatchFork) void {
            cmm.freeArr(&self.picks);
            cmm.freeArr(&self.modes);
            cmm.freeArr(&self.anc_all);
            cmm.freeArr(&self.pos_all);
        }
    };

    /// Whether `draftBlockBatchPooledLazyFork` can produce unevaluated fixed-stride `W=4` fork
    /// `(picks, modes, anc_all, pos_all)` on GPU with zero host sync.
    pub fn canDraftBlockBatchLazyFork(
        w: *const Dflash2Weights,
        suppress_masks: []const ?Array,
        max_drafts: usize,
    ) bool {
        if (!canDraftBlockBatchLazy(w, suppress_masks, max_drafts)) return false;
        const eff_drafts = @min(maxDraftTokens(w.config.draftCount()), max_drafts);
        if (eff_drafts != 3) return false;
        return w.selector != null and !noSelectorEnabled();
    }

    /// Whether `draftBlockBatchPooledLazy` can produce unevaluated device `picks [B, eff_drafts] int32`
    /// with zero host sync (bit-for-bit identical to `draftBlockBatchPooled`).
    pub fn canDraftBlockBatchLazy(
        w: *const Dflash2Weights,
        suppress_masks: []const ?Array,
        max_drafts: usize,
    ) bool {
        const b_cnt = suppress_masks.len;
        if (b_cnt < 2 or b_cnt > max_dflash_batch or !mlx.streamIsGpu(w.s)) return false;
        const eff_drafts = @min(maxDraftTokens(w.config.draftCount()), max_drafts);
        if (eff_drafts == 0) return false;
        const sm0: ?*anyopaque = if (suppress_masks[0]) |sm| sm.ctx else null;
        for (suppress_masks[1..b_cnt]) |sm_opt| {
            const ctx_i: ?*anyopaque = if (sm_opt) |sm| sm.ctx else null;
            if (ctx_i != sm0) return false;
        }
        if (w.selector == null or noSelectorEnabled()) return true;
        return !viterbiEnabled() and fusedSelEnabled();
    }

    const BatchDf2PgBuildCtx = struct {
        w: *const Dflash2Weights,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        b_cnt: usize,
        q_len: u32,
        eff_drafts: usize,
        splits: c_int,
        is_causal: bool,
        use_fused_conv_norm: bool,
        use_fused_conv: bool,
        use_fused_swiglu: bool,
        use_nax_attn: bool,
        no_selector: bool,
        is_fork: bool,
        has_sm: bool,
    };

    fn buildBatchDf2Pooled(ctx: *BatchDf2PgBuildCtx, in_arrs: []const Array) anyerror![]Array {
        const w = ctx.w;
        const s = w.s;
        const cfg = &w.config;
        const n_layers = w.layers.len;
        const b_cnt = ctx.b_cnt;
        const b_c: c_int = @intCast(b_cnt);
        const q_len_c: c_int = @intCast(ctx.q_len);
        const eff_drafts_c: c_int = @intCast(ctx.eff_drafts);
        const tot_q_c: c_int = b_c * q_len_c;
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const inter_c: c_int = @intCast(cfg.intermediate_size);
        const st3 = [_]c_int{ 1, 1, 1 };

        const blk_ids_arr = in_arrs[0];
        const batch_qkv_pos_arr = in_arrs[1];
        const pool_meta_arr = in_arrs[2];
        var next_idx: usize = 3 + 2 * n_layers;
        const aid_arr: Array = if (!ctx.no_selector) blk_a: {
            const a = in_arrs[next_idx];
            next_idx += 1;
            break :blk_a a;
        } else .{ .ctx = null };
        const off_arr: Array = if (ctx.is_fork) blk_o: {
            const a = in_arrs[next_idx];
            next_idx += 1;
            break :blk_o a;
        } else .{ .ctx = null };
        const af_arr: Array = if (ctx.is_fork) blk_af: {
            const a = in_arrs[next_idx];
            next_idx += 1;
            break :blk_af a;
        } else .{ .ctx = null };
        const eps_arr: Array = if (ctx.is_fork) blk_e: {
            const a = in_arrs[next_idx];
            next_idx += 1;
            break :blk_e a;
        } else .{ .ctx = null };
        const sm_opt: ?Array = if (ctx.has_sm) in_arrs[next_idx] else null;

        const draft_hidden = blk_fwd: {
            const prev_ms_grp = cmm.setMultiStreamGroup(b_cnt >= 2);
            defer _ = cmm.setMultiStreamGroup(prev_ms_grp);

            var x = blk_emb: {
                var emb = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(emb);
                try mlx.check(mlx.mlx_take_axis(&emb, ctx.embed_w, blk_ids_arr, 0, s));
                var emb3 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(emb3);
                try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, tot_q_c, hidden_c }, 3, s));
                break :blk_emb try toDtypeLike(emb3, w.hidden_norm, s);
            };
            defer cmm.freeArr(&x);

            const fmeta_vals = [_]f32{ cfg.rms_norm_eps, @floatCast(@log(@as(f64, cfg.rope_theta))) };
            const hoisted_qkv_fmeta = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
            defer _ = mlx.mlx_array_free(hoisted_qkv_fmeta);

            var pre_normed: Array = .{ .ctx = null };
            defer cmm.freeArr(&pre_normed);

            for (w.layers, 0..) |*lw, li| {
                var normed: Array = .{ .ctx = null };
                defer cmm.freeArr(&normed);
                if (pre_normed.ctx != null) {
                    normed = pre_normed;
                    pre_normed = .{ .ctx = null };
                } else {
                    normed = try cmm.rmsNorm(x, lw.input_layernorm, cfg.rms_norm_eps, s);
                }

                var attn_prep = try applyConvPrepBatch(
                    if (lw.attention_conv) |*cv| cv else null,
                    normed,
                    q_len_c,
                    b_cnt,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                defer if (attn_prep) |*cp| {
                    _ = mlx.mlx_array_free(cp.hidden);
                    _ = mlx.mlx_array_free(cp.finish_dyn);
                };
                const attn_in = if (attn_prep) |*cp| cp.hidden else normed;

                const qkv = try matmulDraftLinear(attn_in, &lw.qkv_proj, s);
                defer _ = mlx.mlx_array_free(qkv);

                const qkv_heads = try dflashQkvNormRopeBatchWithMeta(
                    qkv,
                    lw.q_norm,
                    lw.k_norm,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    batch_qkv_pos_arr,
                    hoisted_qkv_fmeta,
                    b_c,
                    q_len_c,
                    cfg.rope_traditional,
                    s,
                );
                defer {
                    _ = mlx.mlx_array_free(qkv_heads.q);
                    _ = mlx.mlx_array_free(qkv_heads.k);
                    _ = mlx.mlx_array_free(qkv_heads.v);
                }

                const use_nax_layer = ctx.use_nax_attn and mlx.mlx_array_dtype(qkv_heads.q) == .bfloat16;
                const attn_flat = try dflashAttnBatchPoolWithMetaArr(
                    qkv_heads.q,
                    qkv_heads.k,
                    qkv_heads.v,
                    in_arrs[3 + li],
                    in_arrs[3 + n_layers + li],
                    pool_meta_arr,
                    ctx.splits,
                    ctx.is_causal,
                    use_nax_layer,
                    s,
                );
                defer _ = mlx.mlx_array_free(attn_flat);

                const o_out = try matmulDraftLinear(attn_flat, &lw.o_proj, s);
                defer _ = mlx.mlx_array_free(o_out);

                var ff_normed: Array = .{ .ctx = null };
                defer cmm.freeArr(&ff_normed);
                if (ctx.use_fused_conv_norm) {
                    const attn_fin = try applyFinishConvAddAndNormBatch(
                        if (lw.attention_conv) |*cv| cv else null,
                        o_out,
                        if (attn_prep) |*cp| cp else null,
                        x,
                        lw.post_attention_layernorm,
                        cfg.rms_norm_eps,
                        q_len_c,
                        b_cnt,
                        cfg.conv_kernel_size,
                        cfg.conv_group_size,
                        ctx.use_fused_conv,
                        s,
                    );
                    _ = mlx.mlx_array_free(x);
                    x = attn_fin.res;
                    ff_normed = attn_fin.normed;
                } else {
                    const h_mid = try applyFinishConvAndAddBatch(
                        if (lw.attention_conv) |*cv| cv else null,
                        o_out,
                        if (attn_prep) |*cp| cp else null,
                        x,
                        q_len_c,
                        b_cnt,
                        cfg.conv_kernel_size,
                        cfg.conv_group_size,
                        ctx.use_fused_conv,
                        s,
                    );
                    _ = mlx.mlx_array_free(x);
                    x = h_mid;
                    ff_normed = try cmm.rmsNorm(x, lw.post_attention_layernorm, cfg.rms_norm_eps, s);
                }

                var mlp_prep = try applyConvPrepBatch(
                    if (lw.mlp_conv) |*cv| cv else null,
                    ff_normed,
                    q_len_c,
                    b_cnt,
                    cfg.conv_kernel_size,
                    cfg.conv_group_size,
                    ctx.use_fused_conv,
                    s,
                );
                defer if (mlp_prep) |*cp| {
                    _ = mlx.mlx_array_free(cp.hidden);
                    _ = mlx.mlx_array_free(cp.finish_dyn);
                };
                const mlp_in = if (mlp_prep) |*cp| cp.hidden else ff_normed;

                const nax_dn_cfg = if (naxSwigluEnabled() and mlx.streamIsGpu(s) and tnx.nax() and
                    tot_q_c > tnx.hint8_gemv.max_m and
                    lw.gate_up_proj == .hint8 and lw.mlp_down == .hint8 and
                    lw.gate_up_proj.hint8.fmt.scale == .block and lw.gate_up_proj.hint8.fmt.h == 256 and lw.gate_up_proj.hint8.fmt.b == 256 and
                    lw.mlp_down.hint8.fmt.scale == .block and lw.mlp_down.hint8.fmt.h == 256 and lw.mlp_down.hint8.fmt.b == 256 and
                    lw.gate_up_proj.hint8.cols == @as(u32, @intCast(hidden_c)) and
                    lw.gate_up_proj.hint8.rows == @as(u32, @intCast(2 * inter_c)) and
                    lw.mlp_down.hint8.cols == @as(u32, @intCast(inter_c)) and
                    lw.mlp_down.hint8.rows == @as(u32, @intCast(hidden_c)) and
                    @rem(hidden_c, 256) == 0 and @rem(inter_c, 256) == 0)
                blk_dn_cfg: {
                    const tile_mode_df = if (cmm.inMultiStreamGroup()) h8l.smallMBlockTileMode() else 0;
                    const dn_n: c_int = @intCast(lw.mlp_down.hint8.rows);
                    const dn_k: c_int = @intCast(lw.mlp_down.hint8.cols);
                    break :blk_dn_cfg (if (tile_mode_df > 0)
                        tnx.tune.qwen4SmallMBlockConfig(tile_mode_df, lw.mlp_down.hint8.fmt, tot_q_c, dn_n, dn_k)
                    else
                        null) orelse tnx.blockConfigFor(lw.mlp_down.hint8.fmt, tot_q_c, dn_n, dn_k);
                } else null;

                const down = if (nax_dn_cfg) |blk_cfg| blk_nax_mlp: {
                    const gu_hw = &lw.gate_up_proj.hint8;
                    const dn_hw = &lw.mlp_down.hint8;
                    if (!g_nax_swiglu_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] DFlash2 engaged NAX fused SwiGLU+H256+quant MLP epilogue (M={d}, K={d}, I={d})\n", .{ tot_q_c, hidden_c, inter_c });
                    }
                    var mlp_2d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(mlp_2d);
                    try mlx.check(mlx.mlx_reshape(&mlp_2d, mlp_in, &[_]c_int{ tot_q_c, hidden_c }, 2, s));
                    var mlp_2d_c = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(mlp_2d_c);
                    try mlx.check(mlx.mlx_contiguous(&mlp_2d_c, mlp_2d, false, s));
                    var qx_mlp = try tnx.quantizeI8(mlp_2d_c, gu_hw.fmt, .x, s);
                    defer qx_mlp.deinit();
                    var q_act = try tnx.hint8_moe_fused.gemmI8BlockSwigluQuant(qx_mlp.q, gu_hw.q, qx_mlp.s, gu_hw.s, s);
                    defer q_act.deinit();
                    const dn_2d = try tnx.gemmI8Block(q_act.q, dn_hw.q, q_act.s, dn_hw.s, blk_cfg, mlx.mlx_array_dtype(x), s);
                    defer _ = mlx.mlx_array_free(dn_2d);
                    var dn_3d = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(dn_3d);
                    try mlx.check(mlx.mlx_reshape(&dn_3d, dn_2d, &[_]c_int{ 1, tot_q_c, hidden_c }, 3, s));
                    break :blk_nax_mlp dn_3d;
                } else blk_std_mlp: {
                    const gu = try matmulDraftLinear(mlp_in, &lw.gate_up_proj, s);
                    defer _ = mlx.mlx_array_free(gu);
                    const act = if (ctx.use_fused_swiglu)
                        try dflashSwigluFused(gu, s)
                    else blk_sw: {
                        const gate = try sliceLastAxis(gu, 0, inter_c, s);
                        defer _ = mlx.mlx_array_free(gate);
                        const up = try sliceLastAxis(gu, inter_c, 2 * inter_c, s);
                        defer _ = mlx.mlx_array_free(up);
                        break :blk_sw try swiglu(gate, up, s);
                    };
                    defer _ = mlx.mlx_array_free(act);
                    break :blk_std_mlp try matmulDraftLinear(act, &lw.mlp_down, s);
                };
                defer _ = mlx.mlx_array_free(down);

                if (ctx.use_fused_conv_norm) {
                    const next_norm_w = if (li + 1 < n_layers) w.layers[li + 1].input_layernorm else w.norm;
                    const mlp_fin = try applyFinishConvAddAndNormBatch(
                        if (lw.mlp_conv) |*cv| cv else null,
                        down,
                        if (mlp_prep) |*cp| cp else null,
                        x,
                        next_norm_w,
                        cfg.rms_norm_eps,
                        q_len_c,
                        b_cnt,
                        cfg.conv_kernel_size,
                        cfg.conv_group_size,
                        ctx.use_fused_conv,
                        s,
                    );
                    _ = mlx.mlx_array_free(x);
                    x = mlp_fin.res;
                    cmm.freeArr(&pre_normed);
                    pre_normed = mlp_fin.normed;
                } else {
                    const h_next = try applyFinishConvAndAddBatch(
                        if (lw.mlp_conv) |*cv| cv else null,
                        down,
                        if (mlp_prep) |*cp| cp else null,
                        x,
                        q_len_c,
                        b_cnt,
                        cfg.conv_kernel_size,
                        cfg.conv_group_size,
                        ctx.use_fused_conv,
                        s,
                    );
                    _ = mlx.mlx_array_free(x);
                    x = h_next;
                }
            }

            var blk_hidden: Array = .{ .ctx = null };
            defer cmm.freeArr(&blk_hidden);
            if (pre_normed.ctx != null) {
                blk_hidden = pre_normed;
                pre_normed = .{ .ctx = null };
            } else {
                blk_hidden = try cmm.rmsNorm(x, w.norm, cfg.rms_norm_eps, s);
            }
            var blk_bqh = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(blk_bqh);
            try mlx.check(mlx.mlx_reshape(&blk_bqh, blk_hidden, &[_]c_int{ b_c, q_len_c, hidden_c }, 3, s));
            var draft_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(draft_b);
            try mlx.check(mlx.mlx_slice(&draft_b, blk_bqh, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ b_c, 1 + eff_drafts_c, hidden_c }, 3, &st3, 3, s));
            var dh_out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(dh_out);
            try mlx.check(mlx.mlx_reshape(&dh_out, draft_b, &[_]c_int{ 1, b_c * eff_drafts_c, hidden_c }, 3, s));
            break :blk_fwd dh_out;
        };
        defer _ = mlx.mlx_array_free(draft_hidden);

        if (ctx.is_fork) {
            const sel = &w.selector.?;
            const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
            defer _ = mlx.mlx_array_free(hp_all);
            const tk = try extractDraftTopKBatch(cfg, draft_hidden, ctx.lm_head, ctx.q2_draft_head, sm_opt, ctx.eff_drafts, s);
            defer {
                _ = mlx.mlx_array_free(tk.ids);
                _ = mlx.mlx_array_free(tk.logprobs);
            }
            if (!g_splash_fork_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged DFlash2 GPU margin fork selector (B={d}, K={d}, eps={d:.4})\n", .{ b_cnt, tk.k, splashForkEps() });
            }
            var fres = try greedySelectForkFusedBatchArr(
                tk.ids,
                tk.logprobs,
                hp_all,
                sel.predecessor_codebook,
                sel.successor_codebook,
                aid_arr,
                off_arr,
                af_arr,
                eps_arr,
                b_cnt,
                tk.k,
                s,
            );
            errdefer fres.deinit();
            const outs = try std.heap.c_allocator.alloc(Array, 4);
            outs[0] = fres.picks;
            outs[1] = fres.modes;
            outs[2] = fres.anc_all;
            outs[3] = fres.pos_all;
            return outs;
        }

        if (ctx.no_selector) {
            const picks_flat = try greedyDraftNoSelectorBatch(draft_hidden, cfg.vocab_size, ctx.lm_head, ctx.q2_draft_head, sm_opt, s);
            defer _ = mlx.mlx_array_free(picks_flat);
            var picks_2d = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(picks_2d);
            try mlx.check(mlx.mlx_reshape(&picks_2d, picks_flat, &[_]c_int{ b_c, eff_drafts_c }, 2, s));
            const outs = try std.heap.c_allocator.alloc(Array, 1);
            outs[0] = picks_2d;
            return outs;
        }

        const sel = &w.selector.?;
        const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp_all);
        const tk = try extractDraftTopKBatch(cfg, draft_hidden, ctx.lm_head, ctx.q2_draft_head, sm_opt, ctx.eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        const picks_bat = try greedySelectFusedBatchArr(
            tk.ids,
            tk.logprobs,
            hp_all,
            sel.predecessor_codebook,
            sel.successor_codebook,
            aid_arr,
            b_cnt,
            ctx.eff_drafts,
            tk.k,
            s,
        );
        errdefer _ = mlx.mlx_array_free(picks_bat);
        const outs = try std.heap.c_allocator.alloc(Array, 1);
        outs[0] = picks_bat;
        return outs;
    }

    fn runBatchPooledPrecompiled(
        pool: *Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        offsets_opt: ?[]const c_int,
        allow_fork_opt: ?[]const i32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
        is_fork: bool,
        out_buf: []Array,
    ) !?usize {
        if (!precompiled_graph.isDflash2Enabled() or !precompiled_graph.isAvailableFor(.df2)) return null;
        const s = w.s;
        const b_cnt = states.len;
        if (!mlx.streamIsGpu(s) or b_cnt < 2 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt) return null;
        if (eff_drafts == 0 or eff_drafts > std.math.maxInt(u16)) return null;
        const expected_outs: usize = if (is_fork) 4 else 1;
        if (out_buf.len < expected_outs) return null;

        const cfg = &w.config;
        const n_layers = w.layers.len;
        if (n_layers == 0 or n_layers > Dflash2GroupKvPool.max_pool_layers) return null;

        const no_selector = (w.selector == null or noSelectorEnabled());
        if (is_fork) {
            if (eff_drafts != 3 or no_selector or offsets_opt == null or allow_fork_opt == null) return null;
            if (offsets_opt.?.len != b_cnt or allow_fork_opt.?.len != b_cnt) return null;
        }

        const is_causal = causalEnabled(cfg.is_causal);
        const q_len: u32 = if (is_causal) @intCast(1 + eff_drafts) else cfg.block_size;
        if (q_len == 0 or q_len > std.math.maxInt(u16)) return null;
        const bs: usize = @intCast(q_len);
        const q_len_c: c_int = @intCast(q_len);
        const b_c: c_int = @intCast(b_cnt);
        const tot_q_c: c_int = b_c * q_len_c;

        const use_fused_conv_norm = fusedConvNormEnabled();
        const use_fused_conv = fusedConvEnabled() or use_fused_conv_norm;
        const use_fused_swiglu = fusedSwigluEnabled();
        const use_nax_attn = naxAttnSupportedForQ(w, q_len, s);
        for (w.layers) |*lw_chk| {
            if (lw_chk.q_norm.ctx == null or lw_chk.k_norm.ctx == null) return null;
        }
        const batch_attn_geom_ok =
            cfg.head_dim % 8 == 0 and
            cfg.head_dim % 2 == 0 and
            cfg.num_attention_heads % cfg.num_key_value_heads == 0 and
            (cfg.num_attention_heads / cfg.num_key_value_heads) <= 8 and
            ((use_nax_attn and q_len <= 16) or q_len <= 8);
        if (!batch_attn_geom_ok) return null;

        const out_dt_p = mlx.mlx_array_dtype(w.hidden_norm);
        try pool.ensureCapacity(n_layers, b_cnt, @intCast(cfg.num_key_value_heads), @intCast(cfg.sliding_window), @intCast(cfg.head_dim), out_dt_p, s);
        var pool_rows: [max_dflash_batch]i32 = @splat(-1);
        var pool_heads: [max_dflash_batch]usize = @splat(0);
        for (0..b_cnt) |bi| {
            const st = states[bi];
            const row_idx = try pool.ensureSlotBound(st, s);
            pool_rows[bi] = @intCast(row_idx);
            pool_heads[bi] = pool.slots[row_idx].head;
        }
        if (pool.n_layers != n_layers or pool.cap == 0 or pool.cap > std.math.maxInt(u16) or pool.ring_cap == 0 or pool.ring_cap > std.math.maxInt(u32)) return null;
        for (0..n_layers) |li| {
            if (pool.kv[li].ctx == null or pool.sync[li].ctx == null) return null;
            if (!precompiled_graph.isRowContiguousIfAvailable(pool.kv[li]) or
                !precompiled_graph.isRowContiguousIfAvailable(pool.sync[li])) return null;
        }

        var pos_buf: [max_dflash_batch]i32 = @splat(0);
        var skip_b: [max_dflash_batch]usize = @splat(0);
        var eff_ctx_b: [max_dflash_batch]usize = @splat(0);
        var max_ctx_len: usize = 0;
        for (0..b_cnt) |bi| {
            const st = states[bi];
            const ap = st.absLen();
            pos_buf[bi] = @intCast(ap);
            const sk_i: usize = if (st.ctx_len > 0)
                @as(usize, @min(st.ctx_len, (ap -| (cfg.sliding_window - 1)) -| st.base_pos))
            else
                0;
            skip_b[bi] = sk_i;
            const ectx = st.ctx_len - sk_i;
            eff_ctx_b[bi] = ectx;
            if (ectx > max_ctx_len) max_ctx_len = ectx;
        }

        const hkv_c: c_int = @intCast(cfg.num_key_value_heads);
        const total_keys: c_int = @as(c_int, @intCast(max_ctx_len)) + q_len_c;
        const splits_b: c_int = if (b_cnt > 16 or batchSplitsFixEnabled()) b_c else 1;
        const sk = computeSplitsAndKpsForBatch(total_keys, hkv_c, splits_b, attnSplitsCfg());
        if (sk.splits <= 0 or sk.splits > std.math.maxInt(u16)) return null;

        const sm_opt: ?Array = if (suppress_mask) |sm| (if (sm.ctx != null) sm else null) else null;
        const has_sm = sm_opt != null;
        var sm_dt_u8: u8 = 0;
        var sm_nd_u8: u8 = 0;
        var sm_dim0_u32: u32 = 0;
        if (sm_opt) |sm| {
            sm_dt_u8 = @intCast(@intFromEnum(mlx.mlx_array_dtype(sm)));
            sm_nd_u8 = @intCast(mlx.mlx_array_ndim(sm));
            if (sm_nd_u8 != 1) return null;
            const d0 = mlx.getShape(sm)[0];
            if (d0 < 0) return null;
            var sm_avail = false;
            if (mlx._mlx_array_is_available(&sm_avail, sm) == 0 and sm_avail) {
                if (d0 > 1 and mlx.mlx_array_strides(sm)[0] != 1) return null;
            }
            sm_dim0_u32 = @intCast(d0);
        }

        const eff_top_k: u32 = if (no_selector) 0 else @min(cfg.selector_top_k, cfg.vocab_size);
        if (eff_top_k > std.math.maxInt(u16)) return null;
        const q2_active = q2HeadEnabled() and q2_draft_head != null and lm_head.* == .hint8;
        const early_kick_ops = precompiled_graph.earlyKickOps();
        const tile_mode_u32: u32 = @as(u32, h8l.smallMBlockTileMode() & 0xF);

        var flags_a: u32 = 0;
        if (is_causal) flags_a |= (1 << 0);
        if (use_fused_conv_norm) flags_a |= (1 << 1);
        if (use_fused_conv) flags_a |= (1 << 2);
        if (fusedQkvRopeEnabled()) flags_a |= (1 << 3);
        if (use_fused_swiglu) flags_a |= (1 << 4);
        if (use_nax_attn) flags_a |= (1 << 5);
        if (q2_active) flags_a |= (1 << 6);
        if (trueMassEnabled()) flags_a |= (1 << 7);
        if (has_sm) flags_a |= (1 << 8);
        if (cmm.inMultiStreamGroup()) flags_a |= (1 << 9);
        if (tnx.hint8_decode.q2WideNaxEnabled()) flags_a |= (1 << 10);
        if (tnx.hint8_decode.q2WideNaxM128Enabled()) flags_a |= (1 << 11);
        if (tnx.hint8_decode.q2WideNaxI8Enabled()) flags_a |= (1 << 12);
        if (naxSwigluEnabled()) flags_a |= (1 << 13);
        if (no_selector) flags_a |= (1 << 14);
        if (q4RowInvDraftEnabled()) flags_a |= (1 << 15);
        flags_a |= (tile_mode_u32 << 16);
        flags_a |= (@as(u32, @intCast(n_layers)) << 20);

        const kv_dt_u8: u8 = @intCast(@intFromEnum(pool.dt));
        const flags_b: u32 = (@as(u32, kv_dt_u8) << 6) |
            (@as(u32, sm_dt_u8) << 12) |
            (@as(u32, sm_nd_u8 & 0xF) << 18);

        const kind_u8: u8 = if (is_fork) 2 else 1;
        const key: precompiled_graph.Dflash2Key = .{
            .embed_ctx = ptrAddr(embed_w.ctx),
            .lm_head_ctx = linearWeightCtx(lm_head),
            .q2_ctx = if (q2_draft_head) |q2| ptrAddr(q2.q.ctx) else 0,
            .flags_a = flags_a,
            .flags_b = flags_b,
            .cap = @intCast(pool.ring_cap),
            .sm_dim0 = sm_dim0_u32,
            .pool_cap = @intCast(pool.cap),
            .batch = @intCast(b_cnt),
            .q_len = @intCast(q_len),
            .eff_drafts = @intCast(eff_drafts),
            .splits = @intCast(sk.splits),
            .top_k = @intCast(eff_top_k),
            .early_kick = @intCast(@max(early_kick_ops, 0)),
            .kind = kind_u8,
        };

        const df2_cache = try precompiled_graph.getOrCreateDflash2Cache(@intFromPtr(w), dflash2Fingerprint(w));
        const lookup_res = df2_cache.lookup(key);
        if (lookup_res == .unsupported or lookup_res == .cache_full) return null;
        if (lookup_res == .miss and !df2_cache.shouldEngageBatch(key)) return null;

        const blk_ids = try w.allocator.alloc(i32, b_cnt * bs);
        defer w.allocator.free(blk_ids);
        for (0..b_cnt) |bi| {
            const base_i = bi * bs;
            blk_ids[base_i] = @intCast(anchor_tokens[bi]);
            for (1..bs) |qi| blk_ids[base_i + qi] = @intCast(cfg.mask_token_id);
        }
        const blk_ids_arr = mlx.mlx_array_new_data(blk_ids[0 .. b_cnt * bs].ptr, &[_]c_int{tot_q_c}, 1, .int32);
        defer _ = mlx.mlx_array_free(blk_ids_arr);

        const batch_qkv_pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{b_c}, 1, .int32);
        defer _ = mlx.mlx_array_free(batch_qkv_pos_arr);

        var meta_vals: [max_dflash_batch * 6]i32 = @splat(0);
        const ring_cap = pool.ring_cap;
        const ring_cap_i: i32 = @intCast(ring_cap);
        for (0..b_cnt) |bi| {
            const has_c = eff_ctx_b[bi] > 0 and pool_rows[bi] >= 0;
            if (has_c) {
                const cs: usize = (pool_heads[bi] + skip_b[bi]) % ring_cap;
                meta_vals[bi * 6 + 0] = @intCast(cs);
                meta_vals[bi * 6 + 1] = @intCast(eff_ctx_b[bi]);
                meta_vals[bi * 6 + 2] = ring_cap_i;
                meta_vals[bi * 6 + 3] = @intCast(sk.kps);
                meta_vals[bi * 6 + 4] = @intCast(cfg.sliding_window);
                meta_vals[bi * 6 + 5] = pool_rows[bi];
            } else {
                meta_vals[bi * 6 + 0] = 0;
                meta_vals[bi * 6 + 1] = 0;
                meta_vals[bi * 6 + 2] = ring_cap_i;
                meta_vals[bi * 6 + 3] = @intCast(sk.kps);
                meta_vals[bi * 6 + 4] = @intCast(cfg.sliding_window);
                meta_vals[bi * 6 + 5] = 0;
            }
        }
        const meta_rows: c_int = @max(@as(c_int, 2), b_c);
        const pool_meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{ meta_rows, 6 }, 2, .int32);
        defer _ = mlx.mlx_array_free(pool_meta_arr);

        var aid_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&aid_arr);
        var off_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&off_arr);
        var af_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&af_arr);
        var eps_arr: Array = .{ .ctx = null };
        defer cmm.freeArr(&eps_arr);

        if (!no_selector) {
            var aids_i32: [max_dflash_batch]i32 = @splat(0);
            for (0..b_cnt) |bi| aids_i32[bi] = @intCast(anchor_tokens[bi]);
            aid_arr = mlx.mlx_array_new_data(&aids_i32, &[_]c_int{b_c}, 1, .int32);
        }
        if (is_fork) {
            var offs_i32: [max_dflash_batch]i32 = @splat(0);
            const offs_sl = offsets_opt.?;
            for (0..b_cnt) |bi| offs_i32[bi] = @intCast(offs_sl[bi]);
            off_arr = mlx.mlx_array_new_data(&offs_i32, &[_]c_int{b_c}, 1, .int32);
            af_arr = mlx.mlx_array_new_data(allow_fork_opt.?.ptr, &[_]c_int{b_c}, 1, .int32);
            const eps_buf = [_]f32{splashForkEps()};
            eps_arr = mlx.mlx_array_new_data(&eps_buf, &[_]c_int{1}, 1, .float32);
        }

        var inputs: [max_df2_pg_inputs]Array = @splat(.{ .ctx = null });
        inputs[0] = blk_ids_arr;
        inputs[1] = batch_qkv_pos_arr;
        inputs[2] = pool_meta_arr;
        for (0..n_layers) |li| inputs[3 + li] = pool.kv[li];
        for (0..n_layers) |li| inputs[3 + n_layers + li] = pool.sync[li];
        var n_in: usize = 3 + 2 * n_layers;
        if (!no_selector) {
            inputs[n_in] = aid_arr;
            n_in += 1;
        }
        if (is_fork) {
            inputs[n_in] = off_arr;
            n_in += 1;
            inputs[n_in] = af_arr;
            n_in += 1;
            inputs[n_in] = eps_arr;
            n_in += 1;
        }
        if (sm_opt) |sm| {
            inputs[n_in] = sm;
            n_in += 1;
        }
        for (inputs[0..n_in]) |in_arr| {
            if (!precompiled_graph.isRowContiguousIfAvailable(in_arr)) return null;
        }

        const cached: precompiled_graph.Dflash2CachedEntry = switch (lookup_res) {
            .unsupported, .cache_full => unreachable,
            .hit => |entry| entry,
            .miss => blk_compile: {
                precompiled_graph.ensureInputsScheduled(inputs[0..n_in]);
                var bctx: BatchDf2PgBuildCtx = .{
                    .w = w,
                    .embed_w = embed_w,
                    .lm_head = lm_head,
                    .q2_draft_head = q2_draft_head,
                    .b_cnt = b_cnt,
                    .q_len = q_len,
                    .eff_drafts = eff_drafts,
                    .splits = sk.splits,
                    .is_causal = is_causal,
                    .use_fused_conv_norm = use_fused_conv_norm,
                    .use_fused_conv = use_fused_conv,
                    .use_fused_swiglu = use_fused_swiglu,
                    .use_nax_attn = use_nax_attn,
                    .no_selector = no_selector,
                    .is_fork = is_fork,
                    .has_sm = has_sm,
                };
                const t_cap0 = if (precompiled_graph.logEnabled()) precompiled_graph.monoNs() else 0;
                var compiled_g = precompiled_graph.compileFor(
                    .df2,
                    BatchDf2PgBuildCtx,
                    &bctx,
                    buildBatchDf2Pooled,
                    inputs[0..n_in],
                    s,
                    early_kick_ops,
                ) catch |err| {
                    df2_cache.markUnsupported(key);
                    if (!g_df2_pg_batch_fallback_logged.swap(true, .monotonic)) {
                        log.info("[qwen4_hint8] PrecompiledGraph DFlash2 batch fallback to eager (B={d}, Q={d}, fork={}, splits={d}): {s}\n", .{
                            b_cnt, q_len, is_fork, sk.splits, @errorName(err),
                        });
                    }
                    return null;
                };
                if (precompiled_graph.logEnabled()) {
                    const cap_ns = precompiled_graph.monoNs() - t_cap0;
                    const st = compiled_g.stats() catch precompiled_graph.Stats{};
                    precompiled_graph.logDflash2CaptureStats(if (is_fork) "batch_fork" else "batch", @intCast(b_cnt), @intCast(q_len), @intCast(sk.splits), st, cap_ns);
                }
                const put_entry = df2_cache.putCompiled(key, compiled_g, @intCast(n_in), @intCast(expected_outs), @intCast(eff_top_k)) catch |err| {
                    compiled_g.deinit();
                    if (err == error.PrecompiledGraphCacheFull) return null;
                    return err;
                };
                break :blk_compile put_entry;
            },
        };

        const lazy_mode = precompiled_graph.isLazyAvailableFor(.df2);
        if (!g_df2_pg_batch_engaged_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged PrecompiledGraph DFlash2 batch draft (B={d}, Q={d}, eff_drafts={d}, pool_cap={d}, fork={}, splits={d}, lazy={})\n", .{
                b_cnt, q_len, eff_drafts, pool.cap, is_fork, sk.splits, lazy_mode,
            });
        }

        if (!lazy_mode) {
            precompiled_graph.ensureInputsScheduled(inputs[0..n_in]);
        }
        const n_out = (if (lazy_mode)
            cached.graph.runLazyIntoBuf(inputs[0..n_in], out_buf)
        else
            cached.graph.runIntoBuf(inputs[0..n_in], out_buf, true)) catch |err| {
            if (!g_df2_pg_batch_fallback_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] PrecompiledGraph DFlash2 batch replay fallback to eager (B={d}, Q={d}, fork={}, splits={d}, lazy={}): {s}\n", .{
                    b_cnt, q_len, is_fork, sk.splits, lazy_mode, @errorName(err),
                });
            }
            return null;
        };
        if (n_out != expected_outs) {
            for (out_buf[0..n_out]) |*oa| cmm.freeArr(oa);
            if (!g_df2_pg_batch_fallback_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] PrecompiledGraph DFlash2 batch replay output mismatch (B={d}, Q={d}, fork={}, got={d}, want={d})\n", .{
                    b_cnt, q_len, is_fork, n_out, expected_outs,
                });
            }
            return null;
        }
        return n_out;
    }

    fn tryBatchPooledLazyPrecompiled(
        pool: *Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
    ) !?LazyDraftBatch {
        var out_buf: [1]Array = @splat(.{ .ctx = null });
        const n_out = (try runBatchPooledPrecompiled(
            pool,
            states,
            w,
            anchor_tokens,
            null,
            null,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
            false,
            &out_buf,
        )) orelse return null;
        if (n_out != 1) {
            for (out_buf[0..n_out]) |*oa| cmm.freeArr(oa);
            return null;
        }
        return .{ .picks = out_buf[0], .eff_drafts = eff_drafts };
    }

    fn tryBatchPooledLazyForkPrecompiled(
        pool: *Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        offsets: []const c_int,
        allow_fork: []const i32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        eff_drafts: usize,
    ) !?LazyDraftBatchFork {
        var out_buf: [4]Array = @splat(.{ .ctx = null });
        const n_out = (try runBatchPooledPrecompiled(
            pool,
            states,
            w,
            anchor_tokens,
            offsets,
            allow_fork,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_mask,
            eff_drafts,
            true,
            &out_buf,
        )) orelse return null;
        if (n_out != 4) {
            for (out_buf[0..n_out]) |*oa| cmm.freeArr(oa);
            return null;
        }
        return .{
            .picks = out_buf[0],
            .modes = out_buf[1],
            .anc_all = out_buf[2],
            .pos_all = out_buf[3],
            .eff_drafts = eff_drafts,
        };
    }

    /// M3 lazy batched draft: returns unevaluated device `picks [B, eff_drafts] int32` WITHOUT calling
    /// `mlx_array_eval(picks_bat)`, letting the caller fuse draft + trunk verify behind a single sync barrier.
    pub fn draftBlockBatchPooledLazy(
        pool_opt: ?*Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        max_drafts: usize,
    ) !?LazyDraftBatch {
        const b_cnt = states.len;
        if (b_cnt < 2 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt or suppress_masks.len != b_cnt) {
            return null;
        }
        if (!canDraftBlockBatchLazy(w, suppress_masks, max_drafts)) return null;
        const s = w.s;
        const cfg = &w.config;
        const eff_drafts = @min(maxDraftTokens(cfg.draftCount()), max_drafts);
        if (eff_drafts == 0) return null;

        if (pool_opt) |pool| {
            if (try tryBatchPooledLazyPrecompiled(
                pool,
                states,
                w,
                anchor_tokens,
                embed_w,
                lm_head,
                q2_draft_head,
                suppress_masks[0],
                eff_drafts,
            )) |pg_bat| {
                return pg_bat;
            }
        }

        const draft_hidden = try forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, pool_opt, null, s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        if (w.selector == null or noSelectorEnabled()) {
            const picks_flat = try greedyDraftNoSelectorBatch(draft_hidden, cfg.vocab_size, lm_head, q2_draft_head, suppress_masks[0], s);
            defer _ = mlx.mlx_array_free(picks_flat);
            var picks_2d = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(picks_2d);
            try mlx.check(mlx.mlx_reshape(&picks_2d, picks_flat, &[_]c_int{ @intCast(b_cnt), @intCast(eff_drafts) }, 2, s));
            return .{ .picks = picks_2d, .eff_drafts = eff_drafts };
        }

        const sel = &w.selector.?;
        const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp_all);
        const tk = try extractDraftTopKBatch(cfg, draft_hidden, lm_head, q2_draft_head, suppress_masks[0], eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        const picks_bat = try greedySelectFusedBatch(
            tk.ids,
            tk.logprobs,
            hp_all,
            sel.predecessor_codebook,
            sel.successor_codebook,
            anchor_tokens,
            eff_drafts,
            tk.k,
            s,
        );
        return .{ .picks = picks_bat, .eff_drafts = eff_drafts };
    }

    /// Splash Tree Stage B lazy batched fork draft (`W=4`, `eff_drafts == 3`): returns unevaluated
    /// `(picks [B, 3] i32, modes [B] i32, anc_all [B * 4] u32, pos_all [B * 4] i32)` in ONE fused
    /// selector dispatch with zero extra CPU-GPU syncs.
    pub fn draftBlockBatchPooledLazyFork(
        pool_opt: ?*Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        offsets: []const c_int,
        allow_fork: []const i32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        max_drafts: usize,
    ) !?LazyDraftBatchFork {
        const b_cnt = states.len;
        if (b_cnt < 2 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt or offsets.len != b_cnt or
            allow_fork.len != b_cnt or suppress_masks.len != b_cnt)
        {
            return null;
        }
        if (!canDraftBlockBatchLazyFork(w, suppress_masks, max_drafts)) return null;
        const s = w.s;
        const cfg = &w.config;
        const eff_drafts: usize = 3;

        if (pool_opt) |pool| {
            if (try tryBatchPooledLazyForkPrecompiled(
                pool,
                states,
                w,
                anchor_tokens,
                offsets,
                allow_fork,
                embed_w,
                lm_head,
                q2_draft_head,
                suppress_masks[0],
                eff_drafts,
            )) |pg_fork| {
                return pg_fork;
            }
        }

        const draft_hidden = try forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, pool_opt, null, s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        const sel = &w.selector.?;
        const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
        defer _ = mlx.mlx_array_free(hp_all);
        const tk = try extractDraftTopKBatch(cfg, draft_hidden, lm_head, q2_draft_head, suppress_masks[0], eff_drafts, s);
        defer {
            _ = mlx.mlx_array_free(tk.ids);
            _ = mlx.mlx_array_free(tk.logprobs);
        }
        const eps = splashForkEps();
        if (!g_splash_fork_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged DFlash2 GPU margin fork selector (B={d}, K={d}, eps={d:.4})\n", .{ b_cnt, tk.k, eps });
        }
        const fres = try greedySelectForkFusedBatch(
            tk.ids,
            tk.logprobs,
            hp_all,
            sel.predecessor_codebook,
            sel.successor_codebook,
            anchor_tokens,
            offsets,
            allow_fork,
            eps,
            tk.k,
            s,
        );
        return .{
            .picks = fres.picks,
            .modes = fres.modes,
            .anc_all = fres.anc_all,
            .pos_all = fres.pos_all,
            .eff_drafts = eff_drafts,
        };
    }

    fn draftBlockBatchImpl(
        pool_opt: ?*Dflash2GroupKvPool,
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
        if (b_cnt == 0 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt or suppress_masks.len != b_cnt or out_tokens.len < b_cnt or out_lens.len < b_cnt) {
            return error.InvalidDflash2Batch;
        }
        const s = w.s;
        const cfg = &w.config;
        const eff_drafts = @min(maxDraftTokens(cfg.draftCount()), max_drafts);
        if (eff_drafts == 0) {
            for (0..b_cnt) |bi| out_lens[bi] = 0;
            return;
        }
        if (pool_opt) |pool| {
            if (precompiled_graph.isDflash2Enabled() and canDraftBlockBatchLazy(w, suppress_masks, max_drafts)) {
                if (try tryBatchPooledLazyPrecompiled(
                    pool,
                    states,
                    w,
                    anchor_tokens,
                    embed_w,
                    lm_head,
                    q2_draft_head,
                    suppress_masks[0],
                    eff_drafts,
                )) |pg_bat| {
                    defer _ = mlx.mlx_array_free(pg_bat.picks);
                    try mlx.check(mlx.mlx_array_eval(pg_bat.picks));
                    const ptr = mlx.mlx_array_data_int32(pg_bat.picks) orelse return error.MlxArrayDataNull;
                    for (0..b_cnt) |bi| {
                        for (0..eff_drafts) |di| out_tokens[bi][di] = @intCast(ptr[bi * eff_drafts + di]);
                        out_lens[bi] = eff_drafts;
                    }
                    return;
                }
            }
        }
        const eff_c: c_int = @intCast(eff_drafts);
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const st3 = [_]c_int{ 1, 1, 1 };

        const draft_hidden = try forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, pool_opt, null, s);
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
            var pick_arrs: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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
        var lane_tk_ids: [max_dflash_batch]Array = @splat(.{ .ctx = null });
        var lane_tk_lps: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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
        if (use_fused_sel and shared_sm and b_cnt >= 2) {
            const picks_bat = try greedySelectFusedBatch(
                tk_ids_all,
                tk_lps_all,
                hp_all,
                sel.predecessor_codebook,
                sel.successor_codebook,
                anchor_tokens,
                eff_drafts,
                tk_k,
                s,
            );
            defer _ = mlx.mlx_array_free(picks_bat);
            try mlx.check(mlx.mlx_array_eval(picks_bat));
            const ptr = mlx.mlx_array_data_int32(picks_bat) orelse return error.MlxArrayDataNull;
            for (0..b_cnt) |bi| {
                for (0..eff_drafts) |di| out_tokens[bi][di] = @intCast(ptr[bi * eff_drafts + di]);
                out_lens[bi] = eff_drafts;
            }
            return;
        }
        var picks_b: [max_dflash_batch]Array = @splat(.{ .ctx = null });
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

    /// Run 1 block-parallel sampled draft forward for `[anchor_token, mask_token x eff_drafts]`
    /// at `temperature > 0` keyed by `seed`, returning `<= max_steps` drafted tokens and
    /// lazy `[len, vocab]` `.float32` `draft_probs`.
    pub fn draftBlockSampled(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        temperature: f32,
        seed: u64,
        max_steps: usize,
    ) !SampledDraftResult {
        if (!(temperature > 0.0 and std.math.isFinite(temperature))) return error.InvalidDraftTemperature;
        const cfg = &w.config;
        const eff_drafts = @min(maxDraftTokens(cfg.draftCount()), max_steps);
        if (eff_drafts == 0) return .{};

        const draft_hidden = try self.forwardDraftHidden(w, anchor_token, embed_w, eff_drafts, null, w.s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        var tok_buf: [1][max_block_size]u32 = @splat(@splat(0));
        var len_buf: [1]usize = .{0};
        var prob_buf: [1]Array = .{.{ .ctx = null }};
        try sampleDraftFromHiddenBatch(
            w,
            draft_hidden,
            &[_]u32{anchor_token},
            lm_head,
            q2_draft_head,
            &[_]?Array{suppress_mask},
            &[_]f32{temperature},
            seed,
            eff_drafts,
            &tok_buf,
            &len_buf,
            &prob_buf,
        );
        var res: SampledDraftResult = .{
            .len = len_buf[0],
            .draft_probs = prob_buf[0],
        };
        @memcpy(res.tokens[0..len_buf[0]], tok_buf[0][0..len_buf[0]]);
        return res;
    }

    /// Run 1 block-parallel sampled draft forward with matched `top_k / top_p / min_p`
    /// filtering, returning drafted tokens, evaluated `chosen_q`, and compact lazy `[len, K]`
    /// candidate ids + probs (skipping dense `[len, vocab]` scatter unless full-vocab fallback runs).
    pub fn draftBlockSampledCompact(
        self: *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_token: u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_mask: ?Array,
        temperature: f32,
        seed: u64,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        max_steps: usize,
    ) !SampledDraftCompact {
        if (!(temperature > 0.0 and std.math.isFinite(temperature))) return error.InvalidDraftTemperature;
        const cfg = &w.config;
        const eff_drafts = @min(maxDraftTokens(cfg.draftCount()), max_steps);
        if (eff_drafts == 0) return .{};

        const draft_hidden = try self.forwardDraftHidden(w, anchor_token, embed_w, eff_drafts, null, w.s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        var tok_buf: [1][max_block_size]u32 = @splat(@splat(0));
        var q_buf: [1][max_block_size]f32 = @splat(@splat(0));
        var len_buf: [1]usize = .{0};
        var id_buf: [1]Array = .{.{ .ctx = null }};
        var prob_buf: [1]Array = .{.{ .ctx = null }};
        try sampleDraftCompactOrFull(
            w,
            draft_hidden,
            &[_]u32{anchor_token},
            lm_head,
            q2_draft_head,
            &[_]?Array{suppress_mask},
            &[_]f32{temperature},
            seed,
            .{ .top_k = top_k, .top_p = top_p, .min_p = min_p },
            true,
            eff_drafts,
            &tok_buf,
            &len_buf,
            &prob_buf,
            &id_buf,
            &q_buf,
        );
        var res: SampledDraftCompact = .{
            .len = len_buf[0],
            .cand_ids = id_buf[0],
            .cand_probs = prob_buf[0],
        };
        @memcpy(res.tokens[0..len_buf[0]], tok_buf[0][0..len_buf[0]]);
        @memcpy(res.chosen_q[0..len_buf[0]], q_buf[0][0..len_buf[0]]);
        return res;
    }

    /// Batched sampled linear drafting across `states[0..B]`, populating per-lane `out_tokens`,
    /// `out_lens`, and lazy `[len, vocab]` `.float32` `out_probs[bi]` arrays.
    pub fn draftBlockBatchSampled(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seed: u64,
        max_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
    ) !void {
        if (states.len == 0 or states.len > max_dflash_batch) return error.InvalidDflash2Batch;
        const seed_buf: [max_dflash_batch]u64 = @splat(seed);
        return draftBlockBatchSampledSeeds(
            states,
            w,
            anchor_tokens,
            embed_w,
            lm_head,
            q2_draft_head,
            suppress_masks,
            temperatures,
            seed_buf[0..states.len],
            max_drafts,
            out_tokens,
            out_lens,
            out_probs,
        );
    }

    /// Batched sampled linear drafting across `states[0..B]` with independent per-lane `seeds[0..B]`,
    /// populating per-lane `out_tokens`, `out_lens`, and lazy `[len, vocab]` `.float32` `out_probs[bi]` arrays.
    pub fn draftBlockBatchSampledSeeds(
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seeds: []const u64,
        max_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
    ) !void {
        return draftBlockBatchSampledSeedsImpl(null, states, w, anchor_tokens, embed_w, lm_head, q2_draft_head, suppress_masks, temperatures, seeds, max_drafts, out_tokens, out_lens, out_probs);
    }

    /// Pooled variant of `draftBlockBatchSampledSeeds` using `Dflash2GroupKvPool` (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`).
    pub fn draftBlockBatchSampledSeedsPooled(
        pool: *Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seeds: []const u64,
        max_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
    ) !void {
        return draftBlockBatchSampledSeedsImpl(pool, states, w, anchor_tokens, embed_w, lm_head, q2_draft_head, suppress_masks, temperatures, seeds, max_drafts, out_tokens, out_lens, out_probs);
    }

    fn draftBlockBatchSampledSeedsImpl(
        pool_opt: ?*Dflash2GroupKvPool,
        states: []const *const Dflash2State,
        w: *const Dflash2Weights,
        anchor_tokens: []const u32,
        embed_w: Array,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seeds: []const u64,
        max_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
    ) !void {
        const b_cnt = states.len;
        if (b_cnt == 0 or b_cnt > max_dflash_batch or anchor_tokens.len != b_cnt or suppress_masks.len != b_cnt or
            temperatures.len != b_cnt or seeds.len != b_cnt or out_tokens.len < b_cnt or out_lens.len < b_cnt or out_probs.len < b_cnt)
        {
            return error.InvalidDflash2Batch;
        }
        for (0..b_cnt) |bi| {
            out_lens[bi] = 0;
            out_probs[bi] = .{ .ctx = null };
            if (!(temperatures[bi] > 0.0 and std.math.isFinite(temperatures[bi]))) {
                return error.InvalidDraftTemperature;
            }
        }
        const eff_drafts = @min(maxDraftTokens(w.config.draftCount()), max_drafts);
        if (eff_drafts == 0) return;

        const draft_hidden = try forwardDraftHiddenBatchImpl(states, w, anchor_tokens, embed_w, eff_drafts, pool_opt, null, w.s);
        defer _ = mlx.mlx_array_free(draft_hidden);

        try sampleDraftCompactOrFullSeeds(
            w,
            draft_hidden,
            anchor_tokens,
            lm_head,
            q2_draft_head,
            suppress_masks,
            temperatures,
            seeds,
            .{},
            false,
            eff_drafts,
            out_tokens,
            out_lens,
            out_probs,
            null,
            null,
        );
    }

    fn ensureInt32(arr: Array, s: Stream) !Array {
        if (mlx.mlx_array_dtype(arr) == .int32) return try cmm.cloneArr(arr);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, arr, .int32, s));
        return out;
    }

    fn computeChunkedFullLogits(
        draft_hidden: Array, // [1, M, hidden]
        lm_head: *const LinearWeight,
        s: Stream,
    ) !Array {
        const m_tot = mlx.getShape(draft_hidden)[1];
        const max_m = tnx.hint8_gemv.max_m;
        if (m_tot <= max_m) {
            return try h8l.matmul(draft_hidden, lm_head, null, s);
        }
        const h_dim = mlx.getShape(draft_hidden)[2];
        var parts: [max_dflash_batch * 2]Array = @splat(.{ .ctx = null });
        var n_parts: usize = 0;
        defer for (0..n_parts) |pi| cmm.freeArr(&parts[pi]);
        const st3 = [_]c_int{ 1, 1, 1 };
        var beg: c_int = 0;
        while (beg < m_tot) {
            const end = @min(beg + max_m, m_tot);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, h_dim }, 3, &st3, 3, s));
            parts[n_parts] = try h8l.matmul(sl, lm_head, null, s);
            n_parts += 1;
            beg = end;
        }
        const vec = mlx.mlx_vector_array_new_data(&parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));
        return cat;
    }

    fn sampleDraftFromHiddenBatch(
        w: *const Dflash2Weights,
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        anchor_tokens: []const u32,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seed: u64,
        eff_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
    ) !void {
        return sampleDraftCompactOrFull(
            w,
            draft_hidden,
            anchor_tokens,
            lm_head,
            q2_draft_head,
            suppress_masks,
            temperatures,
            seed,
            .{},
            false,
            eff_drafts,
            out_tokens,
            out_lens,
            out_probs,
            null,
            null,
        );
    }

    fn applyTrueMassScale(
        probs_3d: Array, // [B, eff, K] float32
        logprobs_3d: Array, // [B, eff, K] float32 (logit - lse_full)
        top_p: f32,
        s: Stream,
    ) !Array {
        var exp_lps = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(exp_lps);
        try mlx.check(mlx.mlx_exp(&exp_lps, logprobs_3d, s));

        var mass_sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mass_sum);
        try mlx.check(mlx.mlx_sum_axis(&mass_sum, exp_lps, -1, true, s));

        const eff_tp: f32 = std.math.clamp(top_p, 1e-6, 1.0);
        const inv_tp = mlx.mlx_array_new_float(1.0 / eff_tp);
        defer _ = mlx.mlx_array_free(inv_tp);
        var mass_adj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mass_adj);
        try mlx.check(mlx.mlx_multiply(&mass_adj, mass_sum, inv_tp, s));

        const one_f = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(one_f);
        var mass_clamped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mass_clamped);
        try mlx.check(mlx.mlx_minimum(&mass_clamped, mass_adj, one_f, s));

        var scaled_probs = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled_probs);
        try mlx.check(mlx.mlx_multiply(&scaled_probs, probs_3d, mass_clamped, s));
        return scaled_probs;
    }

    fn sampleCategoricalBatch(
        row_sc: Array, // [B, W]
        seeds: []const u64,
        di: usize,
        b_c: c_int,
        w_c: c_int,
        s: Stream,
    ) !Array {
        const b_cnt = seeds.len;
        var all_same_seed = true;
        for (seeds[1..b_cnt]) |sd| {
            if (sd != seeds[0]) {
                all_same_seed = false;
                break;
            }
        }
        if (all_same_seed or b_cnt == 1) {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seeds[0] +% @as(u64, di) *% 0x9E3779B97F4A7C15));

            var slot_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(slot_raw);
            try mlx.check(mlx.mlx_random_categorical(&slot_raw, row_sc, -1, key, s));

            const slot_i32 = try ensureInt32(slot_raw, s);
            defer _ = mlx.mlx_array_free(slot_i32);

            var slot_idx = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(slot_idx);
            try mlx.check(mlx.mlx_reshape(&slot_idx, slot_i32, &[_]c_int{ b_c, 1 }, 2, s));
            return slot_idx;
        }
        var lane_slots: [max_dflash_batch]Array = @splat(.{ .ctx = null });
        defer for (0..b_cnt) |bi| cmm.freeArr(&lane_slots[bi]);
        const st2 = [_]c_int{ 1, 1 };
        for (0..b_cnt) |bi| {
            const bi_c: c_int = @intCast(bi);
            var row_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row_b);
            try mlx.check(mlx.mlx_slice(&row_b, row_sc, &[_]c_int{ bi_c, 0 }, 2, &[_]c_int{ bi_c + 1, w_c }, 2, &st2, 2, s));

            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seeds[bi] +% @as(u64, di) *% 0x9E3779B97F4A7C15));

            var slot_raw = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(slot_raw);
            try mlx.check(mlx.mlx_random_categorical(&slot_raw, row_b, -1, key, s));

            const slot_i32 = try ensureInt32(slot_raw, s);
            defer _ = mlx.mlx_array_free(slot_i32);

            var slot_1 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(slot_1);
            try mlx.check(mlx.mlx_reshape(&slot_1, slot_i32, &[_]c_int{ 1, 1 }, 2, s));
            lane_slots[bi] = slot_1;
        }
        const vec = mlx.mlx_vector_array_new_data(&lane_slots, b_cnt);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
        return cat;
    }

    fn sampleCategoricalFromFiltered(
        ids_3d_opt: ?Array,
        filtered_3d: Array,
        probs_3d: Array,
        seeds: []const u64,
        eff_drafts: usize,
        b_c: c_int,
        w_c: c_int,
        need_chosen_q: bool,
        step_toks: *[max_block_size]Array,
        step_chosen_q: *[max_block_size]Array,
        s: Stream,
    ) !void {
        const st3 = [_]c_int{ 1, 1, 1 };
        for (0..eff_drafts) |di| {
            const di_c: c_int = @intCast(di);
            var sc_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sc_sl);
            try mlx.check(mlx.mlx_slice(&sc_sl, filtered_3d, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, w_c }, 3, &st3, 3, s));

            var row_sc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row_sc);
            try mlx.check(mlx.mlx_reshape(&row_sc, sc_sl, &[_]c_int{ b_c, w_c }, 2, s));

            const slot_idx = try sampleCategoricalBatch(row_sc, seeds, di, b_c, w_c, s);
            defer _ = mlx.mlx_array_free(slot_idx);

            if (ids_3d_opt) |ids_3d| {
                var ids_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ids_sl);
                try mlx.check(mlx.mlx_slice(&ids_sl, ids_3d, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, w_c }, 3, &st3, 3, s));

                var ids_2d_step = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ids_2d_step);
                try mlx.check(mlx.mlx_reshape(&ids_2d_step, ids_sl, &[_]c_int{ b_c, w_c }, 2, s));

                var tok_2d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tok_2d);
                try mlx.check(mlx.mlx_take_along_axis(&tok_2d, ids_2d_step, slot_idx, -1, s));

                step_toks[di] = try ensureInt32(tok_2d, s);
            } else {
                step_toks[di] = try cmm.cloneArr(slot_idx);
            }

            if (need_chosen_q) {
                var pr_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pr_sl);
                try mlx.check(mlx.mlx_slice(&pr_sl, probs_3d, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, w_c }, 3, &st3, 3, s));

                var pr_2d_step = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pr_2d_step);
                try mlx.check(mlx.mlx_reshape(&pr_2d_step, pr_sl, &[_]c_int{ b_c, w_c }, 2, s));

                var q_2d = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(q_2d);
                try mlx.check(mlx.mlx_take_along_axis(&q_2d, pr_2d_step, slot_idx, -1, s));
                step_chosen_q[di] = q_2d;
            }
        }
    }

    fn sampleDraftCompactOrFull(
        w: *const Dflash2Weights,
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        anchor_tokens: []const u32,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seed: u64,
        filter_params: SampleFilterParams,
        want_compact: bool,
        eff_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
        out_cand_ids: ?[]Array,
        out_chosen_q: ?[][max_block_size]f32,
    ) !void {
        if (anchor_tokens.len == 0 or anchor_tokens.len > max_dflash_batch) return error.InvalidDflash2Batch;
        const seed_buf: [max_dflash_batch]u64 = @splat(seed);
        return sampleDraftCompactOrFullSeeds(
            w,
            draft_hidden,
            anchor_tokens,
            lm_head,
            q2_draft_head,
            suppress_masks,
            temperatures,
            seed_buf[0..anchor_tokens.len],
            filter_params,
            want_compact,
            eff_drafts,
            out_tokens,
            out_lens,
            out_probs,
            out_cand_ids,
            out_chosen_q,
        );
    }

    fn sampleDraftCompactOrFullSeeds(
        w: *const Dflash2Weights,
        draft_hidden: Array, // [1, B * eff_drafts, hidden]
        anchor_tokens: []const u32,
        lm_head: *const LinearWeight,
        q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
        suppress_masks: []const ?Array,
        temperatures: []const f32,
        seeds: []const u64,
        filter_params: SampleFilterParams,
        want_compact: bool,
        eff_drafts: usize,
        out_tokens: [][max_block_size]u32,
        out_lens: []usize,
        out_probs: []Array,
        out_cand_ids: ?[]Array,
        out_chosen_q: ?[][max_block_size]f32,
    ) !void {
        const s = w.s;
        const cfg = &w.config;
        const b_cnt = anchor_tokens.len;
        const b_c: c_int = @intCast(b_cnt);
        const eff_c: c_int = @intCast(eff_drafts);
        const vocab_c: c_int = @intCast(cfg.vocab_size);
        const hidden_c: c_int = @intCast(cfg.hidden_size);
        const st3 = [_]c_int{ 1, 1, 1 };

        var inv_buf: [max_dflash_batch]f32 = undefined;
        for (0..b_cnt) |bi| {
            inv_buf[bi] = 1.0 / temperatures[bi];
        }
        const inv_temps = mlx.mlx_array_new_data(&inv_buf, &[_]c_int{ b_c, 1 }, 2, .float32);
        defer _ = mlx.mlx_array_free(inv_temps);

        var shared_sm = true;
        const sm0: ?*anyopaque = if (suppress_masks[0]) |sm| sm.ctx else null;
        for (suppress_masks[1..b_cnt]) |sm_opt| {
            const ctx_i: ?*anyopaque = if (sm_opt) |sm| sm.ctx else null;
            if (ctx_i != sm0) {
                shared_sm = false;
                break;
            }
        }

        var step_toks: [max_block_size]Array = @splat(.{ .ctx = null });
        var step_probs: [max_block_size]Array = @splat(.{ .ctx = null });
        var step_chosen_q: [max_block_size]Array = @splat(.{ .ctx = null });
        var sel_probs_cat: Array = .{ .ctx = null };
        var sel_cand_ids_cat: Array = .{ .ctx = null };
        var chosen_q_all: Array = .{ .ctx = null };
        var toks_cat_prebuilt: Array = .{ .ctx = null };
        defer {
            for (0..eff_drafts) |di| {
                cmm.freeArr(&step_toks[di]);
                cmm.freeArr(&step_probs[di]);
                cmm.freeArr(&step_chosen_q[di]);
            }
            cmm.freeArr(&sel_probs_cat);
            cmm.freeArr(&sel_cand_ids_cat);
            cmm.freeArr(&chosen_q_all);
            cmm.freeArr(&toks_cat_prebuilt);
        }

        const allow_q2_card = df2CardQ2DraftEnabled();
        const use_card_tm = df2CardTrueMassEnabled();

        if (w.selector == null or noSelectorEnabled() or df2CardNoSelEnabled()) {
            const m_tot_u = b_cnt * eff_drafts;
            const use_q2_card = blk_q2_ok: {
                if (!allow_q2_card or q2_draft_head == null or lm_head.* != .hint8) break :blk_q2_ok false;
                if (cfg.output_multiplier != 1.0 or cfg.logit_softcap > 0.0) break :blk_q2_ok false;
                if (m_tot_u == 0 or m_tot_u > @as(usize, @intCast(tnx.hint8_decode.q2MaxM())) or !shared_sm) break :blk_q2_ok false;
                if (!mlx.streamIsGpu(s) or vocab_c < 1 or hidden_c < 256 or @rem(hidden_c, 256) != 0) break :blk_q2_ok false;
                const q2w_chk = q2_draft_head.?;
                const hw_chk = &lm_head.hint8;
                const qsh = mlx.getShape(q2w_chk.q);
                if (qsh.len != 2 or qsh[0] < vocab_c or @as(c_int, @intCast(hw_chk.rows)) != qsh[0]) break :blk_q2_ok false;
                if (@as(c_int, @intCast(hw_chk.cols)) != hidden_c or qsh[1] * 4 != hidden_c) break :blk_q2_ok false;
                if (suppress_masks[0]) |sm| {
                    if (sm.ctx != null) {
                        const sm_sh = mlx.getShape(sm);
                        if (mlx.mlx_array_dtype(sm) != .bool_ or sm_sh.len != 1 or sm_sh[0] < vocab_c) break :blk_q2_ok false;
                    }
                }
                break :blk_q2_ok true;
            };
            if (use_q2_card) {
                const m_tot_c: c_int = @intCast(m_tot_u);
                const k_top: c_int = @min(vocab_c, 32);
                const q2w = q2_draft_head.?;
                const hw = &lm_head.hint8;

                var dh_contig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dh_contig);
                try mlx.check(mlx.mlx_contiguous(&dh_contig, draft_hidden, false, s));

                var draft_2d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(draft_2d);
                try mlx.check(mlx.mlx_reshape(&draft_2d, dh_contig, &[_]c_int{ m_tot_c, hidden_c }, 2, s));

                const sm_opt: ?Array = if (suppress_masks[0]) |sm| (if (sm.ctx != null) sm else null) else null;
                const tk_res = try tnx.hint8_decode.gemvQ2G64Top32RerankHint8(
                    draft_2d,
                    q2w.q,
                    q2w.s,
                    q2w.b,
                    hw.q,
                    hw.s,
                    .bfloat16,
                    vocab_c,
                    k_top,
                    sm_opt,
                    s,
                );
                defer {
                    _ = mlx.mlx_array_free(tk_res.ids);
                    _ = mlx.mlx_array_free(tk_res.logprobs);
                }

                if (!g_card_q2_draft_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] DFlash2 card sampled draft engaged Q2-G64 top-32 HINT8 rerank (B={d}, eff={d}, tm={d})\n", .{ b_cnt, eff_drafts, @intFromBool(use_card_tm) });
                }

                var ids_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ids_3d);
                try mlx.check(mlx.mlx_reshape(&ids_3d, tk_res.ids, &[_]c_int{ b_c, eff_c, k_top }, 3, s));

                var lps_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(lps_3d);
                try mlx.check(mlx.mlx_reshape(&lps_3d, tk_res.logprobs, &[_]c_int{ b_c, eff_c, k_top }, 3, s));

                var inv_temps_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inv_temps_3d);
                try mlx.check(mlx.mlx_reshape(&inv_temps_3d, inv_temps, &[_]c_int{ b_c, 1, 1 }, 3, s));

                var scaled_top = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(scaled_top);
                try mlx.check(mlx.mlx_multiply(&scaled_top, lps_3d, inv_temps_3d, s));

                const filtered_top = try filterLogitsTopKTopPMinP(scaled_top, filter_params.top_k, filter_params.top_p, filter_params.min_p, s);
                defer _ = mlx.mlx_array_free(filtered_top);

                var top_probs_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(top_probs_3d);
                try mlx.check(mlx.mlx_softmax_axis(&top_probs_3d, filtered_top, -1, true, s));

                if (use_card_tm) {
                    const tm_probs = try applyTrueMassScale(top_probs_3d, lps_3d, filter_params.top_p, s);
                    _ = mlx.mlx_array_free(top_probs_3d);
                    top_probs_3d = tm_probs;
                }

                try sampleCategoricalFromFiltered(
                    ids_3d,
                    filtered_top,
                    top_probs_3d,
                    seeds,
                    eff_drafts,
                    b_c,
                    k_top,
                    out_chosen_q != null,
                    &step_toks,
                    &step_chosen_q,
                    s,
                );

                if (want_compact) {
                    sel_cand_ids_cat = try ensureInt32(ids_3d, s);
                    sel_probs_cat = try cmm.cloneArr(top_probs_3d);
                } else {
                    var top_probs_2d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(top_probs_2d);
                    try mlx.check(mlx.mlx_reshape(&top_probs_2d, top_probs_3d, &[_]c_int{ m_tot_c, k_top }, 2, s));

                    const scattered = try scatterTopKProbsToVocab(tk_res.ids, top_probs_2d, cfg.vocab_size, s);
                    defer _ = mlx.mlx_array_free(scattered);

                    try mlx.check(mlx.mlx_reshape(&sel_probs_cat, scattered, &[_]c_int{ b_c, eff_c, vocab_c }, 3, s));
                }
            } else {
                const raw_all = try computeChunkedFullLogits(draft_hidden, lm_head, s);
                defer _ = mlx.mlx_array_free(raw_all);

                var logits_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(logits_3d);
                try mlx.check(mlx.mlx_reshape(&logits_3d, raw_all, &[_]c_int{ b_c, eff_c, vocab_c }, 3, s));

                var cur_logits = logits_3d;
                var cur_owned = false;
                defer if (cur_owned) {
                    _ = mlx.mlx_array_free(cur_logits);
                };
                if (cfg.output_multiplier != 1.0 or cfg.logit_softcap > 0.0) {
                    cur_logits = try applyLogitTransforms(logits_3d, cfg.output_multiplier, cfg.logit_softcap, s);
                    cur_owned = true;
                }

                var masked_logits = cur_logits;
                var masked_owned = false;
                defer if (masked_owned) {
                    _ = mlx.mlx_array_free(masked_logits);
                };
                if (shared_sm) {
                    if (suppress_masks[0]) |sm| {
                        if (sm.ctx != null) {
                            masked_logits = try applySuppressMask(cur_logits, sm, cfg.vocab_size, s);
                            masked_owned = true;
                        }
                    }
                } else {
                    var lane_parts: [max_dflash_batch]Array = @splat(.{ .ctx = null });
                    defer for (0..b_cnt) |bi| cmm.freeArr(&lane_parts[bi]);
                    for (0..b_cnt) |bi| {
                        const bi_c: c_int = @intCast(bi);
                        var sl_b = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sl_b);
                        try mlx.check(mlx.mlx_slice(&sl_b, cur_logits, &[_]c_int{ bi_c, 0, 0 }, 3, &[_]c_int{ bi_c + 1, eff_c, vocab_c }, 3, &st3, 3, s));
                        if (suppress_masks[bi]) |sm| {
                            if (sm.ctx != null) {
                                lane_parts[bi] = try applySuppressMask(sl_b, sm, cfg.vocab_size, s);
                                continue;
                            }
                        }
                        lane_parts[bi] = try cmm.cloneArr(sl_b);
                    }
                    const lv = mlx.mlx_vector_array_new_data(&lane_parts, b_cnt);
                    defer _ = mlx.mlx_vector_array_free(lv);
                    var cat_m = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cat_m);
                    try mlx.check(mlx.mlx_concatenate_axis(&cat_m, lv, 0, s));
                    masked_logits = cat_m;
                    masked_owned = true;
                }

                var logits_f32 = masked_logits;
                var f32_owned = false;
                defer if (f32_owned) {
                    _ = mlx.mlx_array_free(logits_f32);
                };
                if (mlx.mlx_array_dtype(masked_logits) != .float32) {
                    var lf = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(lf);
                    try mlx.check(mlx.mlx_astype(&lf, masked_logits, .float32, s));
                    logits_f32 = lf;
                    f32_owned = true;
                }

                var inv_temps_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(inv_temps_3d);
                try mlx.check(mlx.mlx_reshape(&inv_temps_3d, inv_temps, &[_]c_int{ b_c, 1, 1 }, 3, s));

                var scaled_3d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(scaled_3d);
                try mlx.check(mlx.mlx_multiply(&scaled_3d, logits_f32, inv_temps_3d, s));

                const filtered_3d = try filterLogitsTopKTopPMinP(scaled_3d, filter_params.top_k, filter_params.top_p, filter_params.min_p, s);
                defer _ = mlx.mlx_array_free(filtered_3d);

                try mlx.check(mlx.mlx_softmax_axis(&sel_probs_cat, filtered_3d, -1, true, s));

                try sampleCategoricalFromFiltered(
                    null,
                    filtered_3d,
                    sel_probs_cat,
                    seeds,
                    eff_drafts,
                    b_c,
                    vocab_c,
                    out_chosen_q != null,
                    &step_toks,
                    &step_chosen_q,
                    s,
                );
            }
        } else {
            const sel = &w.selector.?;
            const sel_k_req: u32 = @min(@as(u32, @intCast(df2CardSelTopK(@as(usize, cfg.selector_top_k)))), cfg.vocab_size);
            const use_tm_sel = trueMassEnabled() or use_card_tm;
            const hp_all = try h8l.matmul(draft_hidden, &sel.hidden_projection, null, s);
            defer _ = mlx.mlx_array_free(hp_all);
            const rank: c_int = mlx.getShape(hp_all)[2];

            var hp_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hp_3d);
            try mlx.check(mlx.mlx_reshape(&hp_3d, hp_all, &[_]c_int{ b_c, eff_c, rank }, 3, s));

            var cands_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cands_b);
            var unary_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(unary_b);
            var tk_k: usize = 0;

            if (shared_sm) {
                const tk = try extractDraftTopKBatchImpl(cfg, draft_hidden, lm_head, q2_draft_head, suppress_masks[0], eff_drafts, sel_k_req, allow_q2_card, use_tm_sel, true, s);
                defer {
                    _ = mlx.mlx_array_free(tk.ids);
                    _ = mlx.mlx_array_free(tk.logprobs);
                }
                tk_k = tk.k;
                const k_c_sh: c_int = @intCast(tk_k);
                try mlx.check(mlx.mlx_reshape(&cands_b, tk.ids, &[_]c_int{ b_c, eff_c, k_c_sh }, 3, s));
                try mlx.check(mlx.mlx_reshape(&unary_b, tk.logprobs, &[_]c_int{ b_c, eff_c, k_c_sh }, 3, s));
            } else {
                var id_lanes: [max_dflash_batch]Array = @splat(.{ .ctx = null });
                var lp_lanes: [max_dflash_batch]Array = @splat(.{ .ctx = null });
                defer for (0..b_cnt) |bi| {
                    cmm.freeArr(&id_lanes[bi]);
                    cmm.freeArr(&lp_lanes[bi]);
                };
                for (0..b_cnt) |bi| {
                    const beg: c_int = @intCast(bi * eff_drafts);
                    var dh_b = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(dh_b);
                    try mlx.check(mlx.mlx_slice(&dh_b, draft_hidden, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, beg + eff_c, hidden_c }, 3, &st3, 3, s));
                    const tk = try extractDraftTopKImpl(cfg, dh_b, lm_head, q2_draft_head, suppress_masks[bi], eff_drafts, sel_k_req, allow_q2_card, use_tm_sel, true, s);
                    defer {
                        _ = mlx.mlx_array_free(tk.ids);
                        _ = mlx.mlx_array_free(tk.logprobs);
                    }
                    tk_k = tk.k;
                    const k_c_l: c_int = @intCast(tk_k);
                    {
                        var id3 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(id3);
                        try mlx.check(mlx.mlx_reshape(&id3, tk.ids, &[_]c_int{ 1, eff_c, k_c_l }, 3, s));
                        id_lanes[bi] = id3;
                    }

                    {
                        var lp3 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(lp3);
                        try mlx.check(mlx.mlx_reshape(&lp3, tk.logprobs, &[_]c_int{ 1, eff_c, k_c_l }, 3, s));
                        lp_lanes[bi] = lp3;
                    }
                }
                const iv = mlx.mlx_vector_array_new_data(&id_lanes, b_cnt);
                defer _ = mlx.mlx_vector_array_free(iv);
                try mlx.check(mlx.mlx_concatenate_axis(&cands_b, iv, 0, s));
                const lv = mlx.mlx_vector_array_new_data(&lp_lanes, b_cnt);
                defer _ = mlx.mlx_vector_array_free(lv);
                try mlx.check(mlx.mlx_concatenate_axis(&unary_b, lv, 0, s));
            }
            const k_c: c_int = @intCast(tk_k);

            if (df2CardFusedSelEnabled() and mlx.streamIsGpu(s) and tk_k <= 64) {
                const fs_res = try sampledSelectFusedSeeds(
                    cands_b,
                    unary_b,
                    hp_all,
                    sel.predecessor_codebook,
                    sel.successor_codebook,
                    anchor_tokens,
                    inv_temps,
                    cfg.logit_softcap,
                    filter_params.top_k,
                    filter_params.top_p,
                    filter_params.min_p,
                    use_card_tm,
                    seeds,
                    eff_drafts,
                    tk_k,
                    s,
                );
                toks_cat_prebuilt = fs_res.picks;
                if (out_chosen_q != null) {
                    chosen_q_all = fs_res.chosen_q;
                } else {
                    _ = mlx.mlx_array_free(fs_res.chosen_q);
                }
                if (want_compact) {
                    sel_cand_ids_cat = try ensureInt32(cands_b, s);
                    sel_probs_cat = fs_res.probs;
                } else {
                    defer _ = mlx.mlx_array_free(fs_res.probs);
                    sel_probs_cat = try dflashScatterProbsFused(cands_b, fs_res.probs, cfg.vocab_size, s);
                }
            } else {
                var cands_all_flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cands_all_flat);
                try mlx.check(mlx.mlx_reshape(&cands_all_flat, cands_b, &[_]c_int{b_c * eff_c * k_c}, 1, s));

                var succ_all_flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(succ_all_flat);
                try mlx.check(mlx.mlx_take_axis(&succ_all_flat, sel.successor_codebook, cands_all_flat, 0, s));

                var succ_4d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(succ_4d);
                try mlx.check(mlx.mlx_reshape(&succ_4d, succ_all_flat, &[_]c_int{ b_c, eff_c, k_c, rank }, 4, s));

                var succ_all_t = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(succ_all_t);
                try mlx.check(mlx.mlx_transpose_axes(&succ_all_t, succ_4d, &[_]c_int{ 0, 1, 3, 2 }, 4, s));

                const hp_cast = try toDtypeLike(hp_3d, sel.predecessor_codebook, s);
                defer _ = mlx.mlx_array_free(hp_cast);
                const succ_cast = try toDtypeLike(succ_all_t, sel.predecessor_codebook, s);
                defer _ = mlx.mlx_array_free(succ_cast);
                const st4 = [_]c_int{ 1, 1, 1, 1 };

                var step_scaled: [max_block_size]Array = @splat(.{ .ctx = null });
                var step_which: [max_block_size]Array = @splat(.{ .ctx = null });
                defer for (0..eff_drafts) |di| {
                    cmm.freeArr(&step_scaled[di]);
                    cmm.freeArr(&step_which[di]);
                };

                var anchor_buf: [max_dflash_batch]i32 = undefined;
                for (0..b_cnt) |bi| anchor_buf[bi] = @intCast(anchor_tokens[bi]);
                var prev = mlx.mlx_array_new_data(&anchor_buf, &[_]c_int{b_c}, 1, .int32);
                defer cmm.freeArr(&prev);

                for (0..eff_drafts) |di| {
                    const di_c: c_int = @intCast(di);

                    var ids_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ids_sl);
                    try mlx.check(mlx.mlx_slice(&ids_sl, cands_b, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, k_c }, 3, &st3, 3, s));
                    var ids_i = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ids_i);
                    try mlx.check(mlx.mlx_reshape(&ids_i, ids_sl, &[_]c_int{ b_c, k_c }, 2, s));

                    var un_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(un_sl);
                    try mlx.check(mlx.mlx_slice(&un_sl, unary_b, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, k_c }, 3, &st3, 3, s));
                    var unary_i = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(unary_i);
                    try mlx.check(mlx.mlx_reshape(&unary_i, un_sl, &[_]c_int{ b_c, k_c }, 2, s));

                    var pe = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pe);
                    try mlx.check(mlx.mlx_take_axis(&pe, sel.predecessor_codebook, prev, 0, s));

                    var pi_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pi_sl);
                    try mlx.check(mlx.mlx_slice(&pi_sl, hp_cast, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, rank }, 3, &st3, 3, s));
                    var pi = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(pi);
                    try mlx.check(mlx.mlx_reshape(&pi, pi_sl, &[_]c_int{ b_c, rank }, 2, s));

                    var ah = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ah);
                    try mlx.check(mlx.mlx_multiply(&ah, pe, pi, s));

                    var ah_1r = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ah_1r);
                    try mlx.check(mlx.mlx_reshape(&ah_1r, ah, &[_]c_int{ b_c, 1, rank }, 3, s));

                    var succ_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(succ_sl);
                    try mlx.check(mlx.mlx_slice(&succ_sl, succ_cast, &[_]c_int{ 0, di_c, 0, 0 }, 4, &[_]c_int{ b_c, di_c + 1, rank, k_c }, 4, &st4, 4, s));

                    var succ_t = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(succ_t);
                    try mlx.check(mlx.mlx_reshape(&succ_t, succ_sl, &[_]c_int{ b_c, rank, k_c }, 3, s));

                    var edges3 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(edges3);
                    try mlx.check(mlx.mlx_matmul(&edges3, ah_1r, succ_t, s));

                    var edges2 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(edges2);
                    try mlx.check(mlx.mlx_reshape(&edges2, edges3, &[_]c_int{ b_c, k_c }, 2, s));

                    var edges_f32 = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(edges_f32);
                    try mlx.check(mlx.mlx_astype(&edges_f32, edges2, .float32, s));

                    var scores_raw = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(scores_raw);
                    try mlx.check(mlx.mlx_add(&scores_raw, unary_i, edges_f32, s));

                    var scores = scores_raw;
                    var scores_owned = false;
                    defer if (scores_owned) {
                        _ = mlx.mlx_array_free(scores);
                    };
                    if (cfg.logit_softcap > 0.0) {
                        scores = try applyLogitTransforms(scores_raw, 1.0, cfg.logit_softcap, s);
                        scores_owned = true;
                    }

                    var scaled = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(scaled);
                    try mlx.check(mlx.mlx_multiply(&scaled, scores, inv_temps, s));

                    const filtered = try filterLogitsTopKTopPMinP(scaled, filter_params.top_k, filter_params.top_p, filter_params.min_p, s);
                    defer _ = mlx.mlx_array_free(filtered);

                    const which = try sampleCategoricalBatch(filtered, seeds, di, b_c, k_c, s);
                    defer _ = mlx.mlx_array_free(which);

                    var picked_2d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(picked_2d);
                    try mlx.check(mlx.mlx_take_along_axis(&picked_2d, ids_i, which, 1, s));

                    const picked_i32 = try ensureInt32(picked_2d, s);
                    {
                        errdefer _ = mlx.mlx_array_free(picked_i32);

                        var prev_next = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(prev_next);
                        try mlx.check(mlx.mlx_reshape(&prev_next, picked_i32, &[_]c_int{b_c}, 1, s));

                        step_toks[di] = picked_i32;
                        cmm.freeArr(&prev);
                        prev = prev_next;
                    }

                    {
                        var scaled_3d = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(scaled_3d);
                        try mlx.check(mlx.mlx_reshape(&scaled_3d, filtered, &[_]c_int{ b_c, 1, k_c }, 3, s));
                        step_scaled[di] = scaled_3d;
                    }

                    if (out_chosen_q != null) {
                        var w3 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(w3);
                        try mlx.check(mlx.mlx_reshape(&w3, which, &[_]c_int{ b_c, 1, 1 }, 3, s));
                        step_which[di] = w3;
                    }
                }

                var scaled_all = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(scaled_all);
                if (eff_drafts == 1) {
                    try mlx.check(mlx.mlx_array_set(&scaled_all, step_scaled[0]));
                } else {
                    const sv = mlx.mlx_vector_array_new_data(&step_scaled, eff_drafts);
                    defer _ = mlx.mlx_vector_array_free(sv);
                    try mlx.check(mlx.mlx_concatenate_axis(&scaled_all, sv, 1, s));
                }

                var q_cands_all = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_cands_all);
                try mlx.check(mlx.mlx_softmax_axis(&q_cands_all, scaled_all, -1, true, s));

                if (use_card_tm) {
                    const tm_q = try applyTrueMassScale(q_cands_all, unary_b, filter_params.top_p, s);
                    _ = mlx.mlx_array_free(q_cands_all);
                    q_cands_all = tm_q;
                }

                if (out_chosen_q != null) {
                    var which_all = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(which_all);
                    if (eff_drafts == 1) {
                        try mlx.check(mlx.mlx_array_set(&which_all, step_which[0]));
                    } else {
                        const wv = mlx.mlx_vector_array_new_data(&step_which, eff_drafts);
                        defer _ = mlx.mlx_vector_array_free(wv);
                        try mlx.check(mlx.mlx_concatenate_axis(&which_all, wv, 1, s));
                    }
                    var q_picked_3d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(q_picked_3d);
                    try mlx.check(mlx.mlx_take_along_axis(&q_picked_3d, q_cands_all, which_all, -1, s));
                    try mlx.check(mlx.mlx_reshape(&chosen_q_all, q_picked_3d, &[_]c_int{ b_c, eff_c }, 2, s));
                }

                if (want_compact) {
                    sel_cand_ids_cat = try ensureInt32(cands_b, s);
                    sel_probs_cat = try cmm.cloneArr(q_cands_all);
                } else if (mlx.streamIsGpu(s) and tk_k <= 64) {
                    sel_probs_cat = try dflashScatterProbsFused(cands_b, q_cands_all, cfg.vocab_size, s);
                } else {
                    for (0..eff_drafts) |di| {
                        const di_c: c_int = @intCast(di);
                        var ids_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(ids_sl);
                        try mlx.check(mlx.mlx_slice(&ids_sl, cands_b, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, k_c }, 3, &st3, 3, s));
                        var ids_i = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(ids_i);
                        try mlx.check(mlx.mlx_reshape(&ids_i, ids_sl, &[_]c_int{ b_c, k_c }, 2, s));

                        var qc_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(qc_sl);
                        try mlx.check(mlx.mlx_slice(&qc_sl, q_cands_all, &[_]c_int{ 0, di_c, 0 }, 3, &[_]c_int{ b_c, di_c + 1, k_c }, 3, &st3, 3, s));
                        var qc_i = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(qc_i);
                        try mlx.check(mlx.mlx_reshape(&qc_i, qc_sl, &[_]c_int{ b_c, k_c }, 2, s));

                        var zeros_v = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(zeros_v);
                        try mlx.check(mlx.mlx_zeros(&zeros_v, &[_]c_int{ b_c, vocab_c }, 2, .float32, s));

                        var prob_2d = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(prob_2d);
                        try mlx.check(mlx.mlx_put_along_axis(&prob_2d, zeros_v, ids_i, qc_i, 1, s));

                        var prob_3d = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(prob_3d);
                        try mlx.check(mlx.mlx_reshape(&prob_3d, prob_2d, &[_]c_int{ b_c, 1, vocab_c }, 3, s));
                        step_probs[di] = prob_3d;
                    }
                }
            }
        }

        var toks_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(toks_cat);
        if (toks_cat_prebuilt.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&toks_cat, toks_cat_prebuilt));
        } else if (eff_drafts == 1) {
            try mlx.check(mlx.mlx_array_set(&toks_cat, step_toks[0]));
        } else {
            const tv = mlx.mlx_vector_array_new_data(&step_toks, eff_drafts);
            defer _ = mlx.mlx_vector_array_free(tv);
            try mlx.check(mlx.mlx_concatenate_axis(&toks_cat, tv, 1, s));
        }

        if (out_chosen_q) |chosen_q_out| {
            var q_cat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_cat);
            if (chosen_q_all.ctx != null) {
                try mlx.check(mlx.mlx_array_set(&q_cat, chosen_q_all));
            } else if (eff_drafts == 1) {
                try mlx.check(mlx.mlx_array_set(&q_cat, step_chosen_q[0]));
            } else {
                const qv = mlx.mlx_vector_array_new_data(&step_chosen_q, eff_drafts);
                defer _ = mlx.mlx_vector_array_free(qv);
                try mlx.check(mlx.mlx_concatenate_axis(&q_cat, qv, 1, s));
            }

            var q_contig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_contig);
            try mlx.check(mlx.mlx_contiguous(&q_contig, q_cat, false, s));

            const ev_arrs = [_]Array{ toks_cat, q_contig };
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, 2);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_eval(ev_vec));

            const tok_ptr = mlx.mlx_array_data_int32(toks_cat) orelse return error.MlxArrayDataNull;
            const q_ptr = mlx.mlx_array_data_float32(q_contig) orelse return error.MlxArrayDataNull;
            for (0..b_cnt) |bi| {
                for (0..eff_drafts) |di| {
                    out_tokens[bi][di] = @intCast(tok_ptr[bi * eff_drafts + di]);
                    chosen_q_out[bi][di] = q_ptr[bi * eff_drafts + di];
                }
                out_lens[bi] = eff_drafts;
            }
        } else {
            try mlx.check(mlx.mlx_array_eval(toks_cat));
            const tok_ptr = mlx.mlx_array_data_int32(toks_cat) orelse return error.MlxArrayDataNull;
            for (0..b_cnt) |bi| {
                for (0..eff_drafts) |di| {
                    out_tokens[bi][di] = @intCast(tok_ptr[bi * eff_drafts + di]);
                }
                out_lens[bi] = eff_drafts;
            }
        }

        var probs_cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(probs_cat);
        if (sel_probs_cat.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&probs_cat, sel_probs_cat));
        } else if (eff_drafts == 1) {
            try mlx.check(mlx.mlx_array_set(&probs_cat, step_probs[0]));
        } else {
            const pv = mlx.mlx_vector_array_new_data(&step_probs, eff_drafts);
            defer _ = mlx.mlx_vector_array_free(pv);
            try mlx.check(mlx.mlx_concatenate_axis(&probs_cat, pv, 1, s));
        }

        const last_dim: c_int = if (sel_cand_ids_cat.ctx != null) mlx.getShape(sel_cand_ids_cat)[2] else vocab_c;

        if (b_cnt == 1) {
            var p2 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(p2);
            try mlx.check(mlx.mlx_reshape(&p2, probs_cat, &[_]c_int{ eff_c, last_dim }, 2, s));
            if (out_cand_ids) |c_ids_out| {
                if (sel_cand_ids_cat.ctx != null) {
                    var id2 = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(id2);
                    try mlx.check(mlx.mlx_reshape(&id2, sel_cand_ids_cat, &[_]c_int{ eff_c, last_dim }, 2, s));
                    c_ids_out[0] = id2;
                } else {
                    c_ids_out[0] = .{ .ctx = null };
                }
            }
            out_probs[0] = p2;
            return;
        }

        errdefer {
            for (0..b_cnt) |fi| cmm.freeArr(&out_probs[fi]);
            if (out_cand_ids) |c_ids_out| {
                for (0..b_cnt) |fi| cmm.freeArr(&c_ids_out[fi]);
            }
        }
        for (0..b_cnt) |bi| {
            const bi_c: c_int = @intCast(bi);
            var sl_p = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl_p);
            try mlx.check(mlx.mlx_slice(&sl_p, probs_cat, &[_]c_int{ bi_c, 0, 0 }, 3, &[_]c_int{ bi_c + 1, eff_c, last_dim }, 3, &st3, 3, s));
            var p2 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(p2);
            try mlx.check(mlx.mlx_reshape(&p2, sl_p, &[_]c_int{ eff_c, last_dim }, 2, s));
            if (out_cand_ids) |c_ids_out| {
                if (sel_cand_ids_cat.ctx != null) {
                    var sl_id = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl_id);
                    try mlx.check(mlx.mlx_slice(&sl_id, sel_cand_ids_cat, &[_]c_int{ bi_c, 0, 0 }, 3, &[_]c_int{ bi_c + 1, eff_c, last_dim }, 3, &st3, 3, s));
                    var id2 = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(id2);
                    try mlx.check(mlx.mlx_reshape(&id2, sl_id, &[_]c_int{ eff_c, last_dim }, 2, s));
                    c_ids_out[bi] = id2;
                } else {
                    c_ids_out[bi] = .{ .ctx = null };
                }
            }
            out_probs[bi] = p2;
        }
    }
};

// ── Attention, RoPE, Mask, MLP Helpers ──

fn totalRows(arr: Array) i64 {
    const sh = mlx.getShape(arr);
    if (sh.len < 2) return 0;
    var m_tot: i64 = 1;
    for (sh[0 .. sh.len - 1]) |dim| {
        if (dim <= 0) return 0;
        const prod = @mulWithOverflow(m_tot, @as(i64, dim));
        if (prod[1] != 0) return 0;
        m_tot = prod[0];
    }
    return m_tot;
}

fn matmulQ4RowInv(x: Array, lw: *const LinearWeight, max_m: i64, s: Stream) !Array {
    if (lw.* == .q4 and mlx.streamIsGpu(s)) {
        const qw = &lw.q4;
        if (qw.bits == 4 and qw.group_size == 64) {
            const m_tot = totalRows(x);
            if (m_tot >= 1 and m_tot <= max_m and
                tnx.qwen4.q4_gemv.refusalQ4G64RowInvariant(x, qw.w, qw.scales, qw.biases, mlx.mlx_array_dtype(x)) == null)
            {
                if (!g_q4_row_inv_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] DFlash2 engaged row-invariant Q4-G64 GEMV (mode={d}, M={d}, N={d}, K={d})\n", .{
                        q4RowInvMode(), m_tot, qw.rows, qw.cols,
                    });
                }
                return try tnx.qwen4.q4_gemv.gemvQ4G64RowInvariant(x, qw.w, qw.scales, qw.biases, s);
            }
        }
    }
    return try h8l.matmul(x, lw, null, s);
}

fn matmulContextLinear(x: Array, lw: *const LinearWeight, s: Stream) !Array {
    if (q4RowInvEnabled()) return matmulQ4RowInv(x, lw, 64, s);
    return h8l.matmul(x, lw, null, s);
}

fn matmulDraftLinear(x: Array, lw: *const LinearWeight, s: Stream) !Array {
    if (q4RowInvDraftEnabled()) return matmulQ4RowInv(x, lw, 16, s);
    return h8l.matmul(x, lw, null, s);
}

/// The context K/V rows for `caps` (`[1, M, hidden]` per target layer, already trimmed to the window): `fc` and
/// `hidden_norm`, then per layer `kv_proj` with the K norm and RoPE from `rope_first_pos`. `out[li]` gets that layer's
/// `[2, HKV, M, D]` rows (K then V). The serial append and the overlap's padded append (`draft_overlap.zig`) both run
/// this one path. Returns the rows' dtype.
pub fn contextKvRows(w: *const Dflash2Weights, caps: []const Array, rope_first_pos: usize, out: []Array, s: Stream) !mlx.mlx_dtype {
    const cfg = &w.config;
    if (out.len != w.layers.len) return error.InvalidDflash2CaptureCount;
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for (caps) |cap_arr| _ = mlx.mlx_vector_array_append_value(vec, cap_arr);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 2, s));
    }
    const cat_bf = try toDtypeLike(cat, w.hidden_norm, s);
    defer _ = mlx.mlx_array_free(cat_bf);
    const projected = try matmulContextLinear(cat_bf, &w.fc, s);
    defer _ = mlx.mlx_array_free(projected);
    const enc = try cmm.rmsNorm(projected, w.hidden_norm, cfg.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(enc);
    const dt = mlx.mlx_array_dtype(enc);

    const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
    const use_fused_ctx_kv = fusedCtxKvEnabled() and mlx.streamIsGpu(s) and cfg.head_dim % 2 == 0;
    errdefer for (out) |*a| cmm.freeArr(a);
    for (w.layers, 0..) |*lw, li| {
        const kv_proj_out = try matmulContextLinear(enc, &lw.kv_proj, s);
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

        var kv_full = mlx.mlx_array_new();
        defer cmm.freeArr(&kv_full);
        {
            const kv_pair = [_]Array{ k_full, v_full };
            const kv_vec = mlx.mlx_vector_array_new_data(&kv_pair, 2);
            defer _ = mlx.mlx_vector_array_free(kv_vec);
            try mlx.check(mlx.mlx_concatenate_axis(&kv_full, kv_vec, 0, s));
        }
        cmm.freeArr(&k_full);
        cmm.freeArr(&v_full);

        out[li] = kv_full;
        kv_full = .{ .ctx = null };
    }
    return dt;
}

/// Writes `write_n` rows of `kv_in` (`[2, HKV, write_n, D]`) into the ring buffer `kv_buf` (`[2, HKV, cap, D]`) from
/// row `write_start`, wrapping once at `cap`. Returns the updated buffer.
fn ringWrite(kv_buf: Array, kv_in: Array, write_start: usize, write_n: usize, cap: usize, kv_h: c_int, hd: c_int, s: Stream) !Array {
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    if (write_start + write_n <= cap) {
        const dst_lo: c_int = @intCast(write_start);
        const dst_hi: c_int = @intCast(write_start + write_n);
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
            if (mlx.hasSliceUpdateInplace()) {
                try mlx.check(mlx.mlx_slice_update_inplace(kv_buf, kv_in, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 2, kv_h, dst_hi, hd }, 4, &st4, 4, s));
                var nkv_in = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nkv_in);
                try mlx.check(mlx.mlx_array_set(&nkv_in, kv_buf));
                return nkv_in;
            }
        }
        var nkv = mlx.mlx_array_new();
        errdefer cmm.freeArr(&nkv);
        try mlx.check(mlx.mlx_slice_update(&nkv, kv_buf, kv_in, &[_]c_int{ 0, 0, dst_lo, 0 }, 4, &[_]c_int{ 2, kv_h, dst_hi, hd }, 4, &st4, 4, s));
        return nkv;
    } else {
        const first_u: usize = cap - write_start;
        const first_c: c_int = @intCast(first_u);
        const wn_c: c_int = @intCast(write_n);
        const ws_c: c_int = @intCast(write_start);
        const cap_c: c_int = @intCast(cap);
        const sec_c: c_int = @intCast(write_n - first_u);

        var kv_p1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kv_p1);
        try mlx.check(mlx.mlx_slice(&kv_p1, kv_in, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, first_c, hd }, 4, &st4, 4, s));
        var kv_p2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kv_p2);
        try mlx.check(mlx.mlx_slice(&kv_p2, kv_in, &[_]c_int{ 0, 0, first_c, 0 }, 4, &[_]c_int{ 2, kv_h, wn_c, hd }, 4, &st4, 4, s));
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
            if (mlx.hasSliceUpdateInplace()) {
                try mlx.check(mlx.mlx_slice_update_inplace(kv_buf, kv_p1, &[_]c_int{ 0, 0, ws_c, 0 }, 4, &[_]c_int{ 2, kv_h, cap_c, hd }, 4, &st4, 4, s));
                try mlx.check(mlx.mlx_slice_update_inplace(kv_buf, kv_p2, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, sec_c, hd }, 4, &st4, 4, s));
                var nkv_in = mlx.mlx_array_new();
                errdefer cmm.freeArr(&nkv_in);
                try mlx.check(mlx.mlx_array_set(&nkv_in, kv_buf));
                return nkv_in;
            }
        }
        var nkv1 = mlx.mlx_array_new();
        errdefer cmm.freeArr(&nkv1);
        try mlx.check(mlx.mlx_slice_update(&nkv1, kv_buf, kv_p1, &[_]c_int{ 0, 0, ws_c, 0 }, 4, &[_]c_int{ 2, kv_h, cap_c, hd }, 4, &st4, 4, s));
        var nkv2 = mlx.mlx_array_new();
        errdefer cmm.freeArr(&nkv2);
        try mlx.check(mlx.mlx_slice_update(&nkv2, nkv1, kv_p2, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 2, kv_h, sec_c, hd }, 4, &st4, 4, s));
        cmm.freeArr(&nkv1);

        return nkv2;
    }
}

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
    return buildBlockMaskWithPrefix(base_pos, ctx_len, anchor_pos, q_len, window, is_causal, 0, s);
}

/// Same as `buildBlockMask`, with optional block-causal prefix (`block_causal_prefix >= 2` when `!is_causal`):
/// positions `0..prefix-1` attend only to `ctx + 0..prefix-1`, while `prefix..q_len-1` attend to `ctx + 0..q_len-1`.
pub fn buildBlockMaskWithPrefix(
    base_pos: usize,
    ctx_len: usize,
    anchor_pos: usize,
    q_len: u32,
    window: u32,
    is_causal: bool,
    block_causal_prefix: u32,
    s: Stream,
) !?Array {
    std.debug.assert(q_len <= window);
    const use_bc = (!is_causal and block_causal_prefix >= 2 and block_causal_prefix < q_len);
    const max_dist = anchor_pos + q_len - 1 - base_pos;
    if (max_dist < window and !use_bc) return null;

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
    } else if (use_bc) {
        var abs_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(abs_diff);
        try mlx.check(mlx.mlx_abs(&abs_diff, diff, s));
        var lt_win = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lt_win);
        try mlx.check(mlx.mlx_less(&lt_win, abs_diff, win_arr, s));

        var q_loc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_loc);
        try mlx.check(mlx.mlx_arange(&q_loc, 0.0, @floatFromInt(q_len), 1, .float32, s));
        var q_loc_col = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_loc_col);
        try mlx.check(mlx.mlx_reshape(&q_loc_col, q_loc, &[_]c_int{ @intCast(q_len), 1 }, 2, s));
        const pref_f = mlx.mlx_array_new_float(@floatFromInt(block_causal_prefix));
        defer _ = mlx.mlx_array_free(pref_f);
        var q_ge_p = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_ge_p);
        try mlx.check(mlx.mlx_greater_equal(&q_ge_p, q_loc_col, pref_f, s));

        var k_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_idx);
        try mlx.check(mlx.mlx_arange(&k_idx, 0.0, @floatFromInt(kv_len), 1, .float32, s));
        const k_lim = mlx.mlx_array_new_float(@floatFromInt(ctx_len + block_causal_prefix));
        defer _ = mlx.mlx_array_free(k_lim);
        var k_lt_p = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_lt_p);
        try mlx.check(mlx.mlx_less(&k_lt_p, k_idx, k_lim, s));

        var bc_ok = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bc_ok);
        try mlx.check(mlx.mlx_logical_or(&bc_ok, q_ge_p, k_lt_p, s));
        try mlx.check(mlx.mlx_logical_and(&allowed, lt_win, bc_ok, s));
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
    \\const int L = x_shape[1];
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
    \\const int B = x_shape[0];
    \\const int LB = x_shape[1];
    \\const int bi = int(thread_position_in_grid.y);
    \\const uint j = thread_position_in_grid.x;
    \\if (bi >= B || j >= uint(LB * H)) return;
    \\const int pos = int(j) / H, c = int(j) % H;
    \\const int t = bi * LB + pos;
    \\const uint i = uint(t * H + c);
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
        const batch_c: c_int = @divExact(key.l, key.lb);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.lb * key.h, batch_c, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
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

    const batch_c: c_int = @divExact(l_len, block_len);
    var x_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_3d);
    try mlx.check(mlx.mlx_reshape(&x_3d, hidden, &[_]c_int{ batch_c, block_len, h_dim }, 3, s));

    const kc = try getDynConvV2KernelAndCfg(.{
        .l = l_len,
        .lb = block_len,
        .h = h_dim,
        .ks = ks,
        .gs = gs,
        .stage = @intCast(stage),
        .dt = dt,
    });
    const ins = [_]Array{ x_3d, dyn_flat, base, res };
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

pub const FinishConvNormOut = struct {
    res: Array,
    normed: Array,
};

const DYN_CONV_FINISH_RMSNORM_V2_SOURCE: [*:0]const u8 =
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\const int B = x_shape[0];
    \\const int LB = x_shape[1];
    \\const int pos = int(threadgroup_position_in_grid.y);
    \\const int bi = int(threadgroup_position_in_grid.z);
    \\if (bi >= B || pos >= LB) return;
    \\const int t = bi * LB + pos;
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int G = H / GS;
    \\const size_t row_off = size_t(t) * size_t(H);
    \\const size_t dyn_stage_base = size_t(t * 2 + 1) * size_t(KS) * size_t(G);
    \\threadgroup float local_inv_mean[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\float thread_x[N_READS];
    \\float sq_acc = 0.0f;
    \\const int c0 = int(lid) * N_READS;
    \\if (c0 + N_READS <= H) {
    \\  for (int i = 0; i < N_READS; ++i) {
    \\    const int c = c0 + i;
    \\    const int g = c / GS;
    \\    float acc = float(res[row_off + size_t(c)]);
    \\    for (int tap = 0; tap < KS; ++tap) {
    \\      const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(H) + size_t(c)]) : 0.0f;
    \\      const float b = float(base[size_t(KS + tap) * size_t(H) + size_t(c)]);
    \\      const float d = float(dyn_flat[dyn_stage_base + size_t(tap) * size_t(G) + size_t(g)]);
    \\      acc += b * v + d * v;
    \\    }
    \\    const T rv = T(acc);
    \\    res_out[row_off + size_t(c)] = rv;
    \\    const float rvf = float(rv);
    \\    thread_x[i] = rvf;
    \\    sq_acc += rvf * rvf;
    \\  }
    \\} else {
    \\  for (int i = 0; i < N_READS; ++i) {
    \\    const int c = c0 + i;
    \\    if (c < H) {
    \\      const int g = c / GS;
    \\      float acc = float(res[row_off + size_t(c)]);
    \\      for (int tap = 0; tap < KS; ++tap) {
    \\        const float v = (pos >= tap) ? float(x[size_t(t - tap) * size_t(H) + size_t(c)]) : 0.0f;
    \\        const float b = float(base[size_t(KS + tap) * size_t(H) + size_t(c)]);
    \\        const float d = float(dyn_flat[dyn_stage_base + size_t(tap) * size_t(G) + size_t(g)]);
    \\        acc += b * v + d * v;
    \\      }
    \\      const T rv = T(acc);
    \\      res_out[row_off + size_t(c)] = rv;
    \\      const float rvf = float(rv);
    \\      thread_x[i] = rvf;
    \\      sq_acc += rvf * rvf;
    \\    } else {
    \\      thread_x[i] = 0.0f;
    \\    }
    \\  }
    \\}
    \\sq_acc = simd_sum(sq_acc);
    \\if (sg == 0u) {
    \\  local_sums[lane] = 0.0f;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lane == 0u) {
    \\  local_sums[sg] = sq_acc;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (sg == 0u) {
    \\  const float tot = simd_sum(local_sums[lane]);
    \\  if (lane == 0u) {
    \\    const int eps_bits = EPS_BITS;
    \\    const float eps = as_type<float>(eps_bits);
    \\    local_inv_mean[0] = metal::precise::rsqrt(tot / float(H) + eps);
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float inv = local_inv_mean[0];
    \\if (c0 + N_READS <= H) {
    \\  for (int i = 0; i < N_READS; ++i) {
    \\    const int c = c0 + i;
    \\    norm_out[row_off + size_t(c)] = norm_w[c] * static_cast<T>(thread_x[i] * inv);
    \\  }
    \\} else {
    \\  for (int i = 0; i < N_READS; ++i) {
    \\    const int c = c0 + i;
    \\    if (c < H) {
    \\      norm_out[row_off + size_t(c)] = norm_w[c] * static_cast<T>(thread_x[i] * inv);
    \\    }
    \\  }
    \\}
;

const DynConvFinishRmsNormV2CfgKey = struct {
    l: c_int,
    lb: c_int,
    h: c_int,
    ks: c_int,
    gs: c_int,
    eps_bits: i32,
    dt: mlx.mlx_dtype,
};

var g_dyn_conv_norm_v2_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dyn_conv_norm_v2_kernel: ?mlx.mlx_fast_metal_kernel = null;
var g_dyn_conv_norm_v2_cfgs: std.AutoHashMapUnmanaged(DynConvFinishRmsNormV2CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getDynConvFinishRmsNormV2KernelAndCfg(
    key: DynConvFinishRmsNormV2CfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_dyn_conv_norm_v2_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dyn_conv_norm_v2_mu);

    const kern = g_dyn_conv_norm_v2_kernel orelse blk_k: {
        const ins = [_][*:0]const u8{ "x", "dyn_flat", "base", "res", "norm_w" };
        const outs = [_][*:0]const u8{ "res_out", "norm_out" };
        const in_vec = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(in_vec);
        const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(out_vec);
        const k = mlx.mlx_fast_metal_kernel_new(
            "msv_q4dflash2_dyn_conv_finish_rmsnorm_v2",
            in_vec,
            out_vec,
            DYN_CONV_FINISH_RMSNORM_V2_SOURCE,
            DFLASH_GREEDY_SELECT_HEADER,
            true,
            false,
        );
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_dyn_conv_norm_v2_kernel = k;
        break :blk_k k;
    };

    const cfg = g_dyn_conv_norm_v2_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        const n_threads: c_int = @divTrunc(@divTrunc(key.h + 3, 4) + 31, 32) * 32;
        const batch_c: c_int = @divExact(key.l, key.lb);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.l, key.h }, 3, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, n_threads, key.lb, batch_c));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, n_threads, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "H", key.h));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "KS", key.ks));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "GS", key.gs));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "EPS_BITS", @as(c_int, key.eps_bits)));
        try g_dyn_conv_norm_v2_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn dynConvFinishAddRmsNormV2Batch(
    hidden: Array, // [1, L, H] where L = B * block_len
    dyn_flat: Array, // [1, L, 2 * KS * G]
    base: Array, // [2, KS, H]
    res: Array, // [1, L, H]
    norm_w: Array, // [H]
    eps: f32,
    ksize: u32,
    group_size: u32,
    block_len: c_int,
    s: Stream,
) !?FinishConvNormOut {
    if (!mlx.streamIsGpu(s) or block_len <= 0) return null;
    const dt = mlx.mlx_array_dtype(hidden);
    if (mlx.mlx_array_dtype(dyn_flat) != dt or
        mlx.mlx_array_dtype(base) != dt or
        mlx.mlx_array_dtype(res) != dt or
        mlx.mlx_array_dtype(norm_w) != dt)
    {
        return null;
    }
    const hsh = mlx.getShape(hidden);
    const dsh = mlx.getShape(dyn_flat);
    const bsh = mlx.getShape(base);
    const rsh = mlx.getShape(res);
    const nwsh = mlx.getShape(norm_w);
    if (hsh.len != 3 or hsh[0] != 1 or dsh.len != 3 or bsh.len != 3 or rsh.len != 3 or nwsh.len != 1) return null;
    const gs: c_int = @intCast(group_size);
    const ks: c_int = @intCast(ksize);
    const l_len = hsh[1];
    const h_dim = hsh[2];
    if (l_len <= 0 or h_dim <= 0 or h_dim > 4096 or @rem(l_len, block_len) != 0) return null;
    if (gs <= 0 or ks <= 0 or @rem(h_dim, gs) != 0) return null;
    const groups = @divExact(h_dim, gs);
    if (bsh[0] != 2 or bsh[1] != ks or bsh[2] != h_dim) return null;
    if (dsh[0] != 1 or dsh[1] != l_len or dsh[2] != 2 * ks * groups) return null;
    if (rsh[0] != 1 or rsh[1] != l_len or rsh[2] != h_dim) return null;
    if (nwsh[0] != h_dim) return null;

    const batch_c: c_int = @divExact(l_len, block_len);
    var x_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_3d);
    try mlx.check(mlx.mlx_reshape(&x_3d, hidden, &[_]c_int{ batch_c, block_len, h_dim }, 3, s));

    const kc = try getDynConvFinishRmsNormV2KernelAndCfg(.{
        .l = l_len,
        .lb = block_len,
        .h = h_dim,
        .ks = ks,
        .gs = gs,
        .eps_bits = @bitCast(eps),
        .dt = dt,
    });
    const ins = [_]Array{ x_3d, dyn_flat, base, res, norm_w };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var res_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(res_out);
    var norm_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(norm_out);
    try mlx.check(mlx.mlx_vector_array_get(&res_out, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&norm_out, outs, 1));
    return .{ .res = res_out, .normed = norm_out };
}

pub fn convFinishAddRmsNormV2Batch(
    conv: *const DynConv,
    sub_out: Array,
    dyn_flat: Array,
    residual: Array,
    norm_w: Array,
    eps: f32,
    ksize: u32,
    group_size: u32,
    block_len: c_int,
    s: Stream,
) !?FinishConvNormOut {
    return dynConvFinishAddRmsNormV2Batch(sub_out, dyn_flat, conv.base_kernel, residual, norm_w, eps, ksize, group_size, block_len, s);
}

pub fn convFinishAddRmsNormV2(
    conv: *const DynConv,
    sub_out: Array,
    dyn_flat: Array,
    residual: Array,
    norm_w: Array,
    eps: f32,
    ksize: u32,
    group_size: u32,
    s: Stream,
) !?FinishConvNormOut {
    const hsh = mlx.getShape(sub_out);
    if (hsh.len != 3) return null;
    return dynConvFinishAddRmsNormV2Batch(sub_out, dyn_flat, conv.base_kernel, residual, norm_w, eps, ksize, group_size, hsh[1], s);
}

fn applyFinishConvAddAndNorm(
    cv_opt: ?*const DynConv,
    sub_out: Array,
    prep_opt: ?*const ConvPrep,
    x_in: Array,
    norm_w: Array,
    eps: f32,
    ksize: u32,
    group_size: u32,
    use_fused: bool,
    s: Stream,
) !FinishConvNormOut {
    if (cv_opt) |cv| {
        const f_dyn = prep_opt.?.finish_dyn;
        const dsh = mlx.getShape(f_dyn);
        if (use_fused and dsh.len == 3) {
            if (try convFinishAddRmsNormV2(cv, sub_out, f_dyn, x_in, norm_w, eps, ksize, group_size, s)) |fused| {
                return fused;
            }
        }
    }
    const res = try applyFinishConvAndAdd(cv_opt, sub_out, prep_opt, x_in, ksize, group_size, use_fused, s);
    errdefer _ = mlx.mlx_array_free(res);
    const normed = try cmm.rmsNorm(res, norm_w, eps, s);
    return .{ .res = res, .normed = normed };
}

const DFLASH_ATTN_HEADER: [*:0]const u8 =
    "#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\n";

const AttnSourceMode = enum { single, single_dep, batch, pool };

fn dflashAttnPartSource(comptime single_pass: bool, comptime mode: AttnSourceMode) [*:0]const u8 {
    const is_batch = (mode == .batch or mode == .pool);
    const has_dep = (mode == .pool or mode == .single_dep);
    const prologue = switch (mode) {
        .pool =>
        \\using M = metal::conditional_t<metal::is_same_v<T, float>, float, half>;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDK = BK + 8;
        \\constexpr int LDV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
        \\const int kvh = int(threadgroup_position_in_grid.y);
        \\const int split = int(threadgroup_position_in_grid.x);
        \\const int bi = int(threadgroup_position_in_grid.z);
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int ctx_start = meta[bi * 6 + 0];
        \\const int n = meta[bi * 6 + 1];
        \\const int cap = meta[bi * 6 + 2];
        \\const int kps = meta[bi * 6 + 3];
        \\const int window = meta[bi * 6 + 4];
        \\const int pool_row = max(0, meta[bi * 6 + 5]);
        \\const device T* kv_lane = pool_kv + size_t(pool_row) * size_t(2 * HKV) * size_t(cap) * size_t(D);
        \\const int head = kvh * G + int(sg);
        \\const device T* q_head = q + (size_t(bi) * HQ + size_t(head)) * Q_LEN * D;
        \\const device T* k_ring = kv_lane + size_t(kvh) * cap * D;
        \\const device T* v_ring = kv_lane + (size_t(HKV) + size_t(kvh)) * cap * D;
        \\const device T* k_own = kb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        \\const device T* v_own = vb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        ,
        .batch =>
        \\using M = metal::conditional_t<metal::is_same_v<T, float>, float, half>;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDK = BK + 8;
        \\constexpr int LDV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
        \\const int kvh = int(threadgroup_position_in_grid.y);
        \\const int split = int(threadgroup_position_in_grid.x);
        \\const int bi = int(threadgroup_position_in_grid.z);
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const uint lane = thread_index_in_simdgroup;
        \\const int ctx_start = meta[bi * 5 + 0];
        \\const int n = meta[bi * 5 + 1];
        \\const int cap = meta[bi * 5 + 2];
        \\const int kps = meta[bi * 5 + 3];
        \\const int window = meta[bi * 5 + 4];
        \\const device T* kv_lane = nullptr;
        \\switch (bi) {
        \\  case 0: kv_lane = kv0; break;
        \\  case 1: kv_lane = kv1; break;
        \\  case 2: kv_lane = kv2; break;
        \\  case 3: kv_lane = kv3; break;
        \\  case 4: kv_lane = kv4; break;
        \\  case 5: kv_lane = kv5; break;
        \\  case 6: kv_lane = kv6; break;
        \\  case 7: kv_lane = kv7; break;
        \\  case 8: kv_lane = kv8; break;
        \\  case 9: kv_lane = kv9; break;
        \\  case 10: kv_lane = kv10; break;
        \\  case 11: kv_lane = kv11; break;
        \\  case 12: kv_lane = kv12; break;
        \\  case 13: kv_lane = kv13; break;
        \\  case 14: kv_lane = kv14; break;
        \\  case 15: kv_lane = kv15; break;
        \\  default: kv_lane = kv0; break;
        \\}
        \\const int head = kvh * G + int(sg);
        \\const device T* q_head = q + (size_t(bi) * HQ + size_t(head)) * Q_LEN * D;
        \\const device T* k_ring = kv_lane + size_t(kvh) * cap * D;
        \\const device T* v_ring = kv_lane + (size_t(HKV) + size_t(kvh)) * cap * D;
        \\const device T* k_own = kb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        \\const device T* v_own = vb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        ,
        .single, .single_dep =>
        \\using M = metal::conditional_t<metal::is_same_v<T, float>, float, half>;
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDK = BK + 8;
        \\constexpr int LDV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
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
        \\const int head = kvh * G + int(sg);
        \\const device T* q_head = q + size_t(head) * Q_LEN * D;
        \\const device T* k_ring = k_ctx + size_t(kvh) * cap * D;
        \\const device T* v_ring = v_ctx + size_t(kvh) * cap * D;
        \\const device T* k_own = kb + size_t(kvh) * Q_LEN * D;
        \\const device T* v_own = vb + size_t(kvh) * Q_LEN * D;
        ,
    };

    const body =
        \\
        \\const int kbeg = split * kps;
        \\const int kend = min(n + Q_LEN, kbeg + kps);
        \\const float qscale = metal::rsqrt(float(D)) * LOG2E;
        \\const short fm = ((lane / 4) & 4) + (lane / 2) % 4;
        \\const short fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
        \\const bool row_ok = fm < Q_LEN;
        \\threadgroup M Ks[D * LDK];
        \\threadgroup M Vs[BK * LDV];
        \\simdgroup_matrix<M, 8, 8> q_frag[D / 8];
        \\for (int db = 0; db < D / 8; ++db) {
        \\  M q0 = M(0), q1 = M(0);
        \\  if (row_ok) {
        \\    const device T* qr = q_head + fm * D + db * 8 + fn;
        \\    q0 = M(float(qr[0]));
        \\    q1 = M(float(qr[1]));
        \\  }
        \\  q_frag[db].thread_elements()[0] = q0;
        \\  q_frag[db].thread_elements()[1] = q1;
        \\}
        \\simdgroup_float8x8 acc[D / 8];
        \\for (int db = 0; db < D / 8; ++db) acc[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\float row_max = -1e30f, row_sum = 0.0f;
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
        \\        if (IS_CAUSAL == 1) {
        \\          visible = (diff >= 0 && diff < window);
        \\        } else if (IS_CAUSAL >= 2) {
        \\          visible = (abs(diff) < window) && (int(fm) >= IS_CAUSAL || key < n + IS_CAUSAL);
        \\        } else {
        \\          visible = (abs(diff) < window);
        \\        }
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
    ;

    const epilogue = if (single_pass) (if (is_batch)
        \\
        \\if (row_ok) {
        \\  const size_t at = (size_t(bi) * Q_LEN + size_t(fm)) * HQ + head;
        \\  const bool has_s = row_sum > 0.0f;
        \\  for (int db = 0; db < D / 8; ++db) {
        \\    const float o0 = acc[db].thread_elements()[0];
        \\    const float o1 = acc[db].thread_elements()[1];
        \\    out[at * D + db * 8 + fn] = T(has_s ? (o0 / row_sum) : 0.0f);
        \\    out[at * D + db * 8 + fn + 1] = T(has_s ? (o1 / row_sum) : 0.0f);
        \\  }
        \\}
    else
        \\
        \\if (row_ok) {
        \\  const size_t at = size_t(fm) * HQ + head;
        \\  const bool has_s = row_sum > 0.0f;
        \\  for (int db = 0; db < D / 8; ++db) {
        \\    const float o0 = acc[db].thread_elements()[0];
        \\    const float o1 = acc[db].thread_elements()[1];
        \\    out[at * D + db * 8 + fn] = T(has_s ? (o0 / row_sum) : 0.0f);
        \\    out[at * D + db * 8 + fn + 1] = T(has_s ? (o1 / row_sum) : 0.0f);
        \\  }
        \\}
    ) else (if (is_batch)
        \\
        \\if (row_ok) {
        \\  const size_t at = ((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(fm)) * HQ + head;
        \\  for (int db = 0; db < D / 8; ++db) {
        \\    part[at * D + db * 8 + fn] = acc[db].thread_elements()[0];
        \\    part[at * D + db * 8 + fn + 1] = acc[db].thread_elements()[1];
        \\  }
        \\  if (fn == 0) {
        \\    ml[at * 2] = row_max;
        \\    ml[at * 2 + 1] = row_sum;
        \\  }
        \\}
    else
        \\
        \\if (row_ok) {
        \\  const size_t at = (size_t(split) * Q_LEN + size_t(fm)) * HQ + head;
        \\  for (int db = 0; db < D / 8; ++db) {
        \\    part[at * D + db * 8 + fn] = acc[db].thread_elements()[0];
        \\    part[at * D + db * 8 + fn + 1] = acc[db].thread_elements()[1];
        \\  }
        \\  if (fn == 0) {
        \\    ml[at * 2] = row_max;
        \\    ml[at * 2 + 1] = row_sum;
        \\  }
        \\}
    );

    const dep_tail = if (has_dep) (if (single_pass)
        \\
        \\if (tid == 0xFFFFFFFFu) out[0] = T(float(dep[0]));
    else
        \\
        \\if (tid == 0xFFFFFFFFu) part[0] = float(dep[0]);
    ) else "";

    return prologue ++ body ++ epilogue ++ dep_tail;
}

const DFLASH_ATTN_PART_SOURCE = dflashAttnPartSource(false, .single);
const DFLASH_ATTN_PART_SP_SOURCE = dflashAttnPartSource(true, .single);
const DFLASH_ATTN_PART_DEP_SOURCE = dflashAttnPartSource(false, .single_dep);
const DFLASH_ATTN_PART_SP_DEP_SOURCE = dflashAttnPartSource(true, .single_dep);
const DFLASH_ATTN_BATCH_PART_SOURCE = dflashAttnPartSource(false, .batch);
const DFLASH_ATTN_BATCH_PART_SP_SOURCE = dflashAttnPartSource(true, .batch);
const DFLASH_ATTN_POOL_PART_SOURCE = dflashAttnPartSource(false, .pool);
const DFLASH_ATTN_POOL_PART_SP_SOURCE = dflashAttnPartSource(true, .pool);

const DFLASH_ATTN_MERGE_SOURCE: [*:0]const u8 =
    \\const int splits = part_shape[0];
    \\const int rows_rt = part_shape[1];
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int col = int(thread_position_in_threadgroup.x);
    \\if (row >= rows_rt || col >= D) return;
    \\float gmax = -1e38f;
    \\for (int sp = 0; sp < splits; ++sp) {
    \\  const size_t ml_idx = (size_t(sp) * size_t(rows_rt) + size_t(row)) * 2;
    \\  if (ml[ml_idx + 1] > 0.0f) gmax = max(gmax, ml[ml_idx]);
    \\}
    \\float num = 0.0f, den = 0.0f;
    \\for (int sp = 0; sp < splits; ++sp) {
    \\  const size_t off = size_t(sp) * size_t(rows_rt) + size_t(row);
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

fn dflashAttnNaxPartSource(comptime single_pass: bool, comptime mode: AttnSourceMode) [*:0]const u8 {
    const is_batch = (mode == .batch or mode == .pool);
    const has_dep = (mode == .pool or mode == .single_dep);
    const prologue = switch (mode) {
        .pool =>
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDKV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
        \\const int kvh = int(threadgroup_position_in_grid.y);
        \\const int split = int(threadgroup_position_in_grid.x);
        \\const int bi = int(threadgroup_position_in_grid.z);
        \\const int tid = int(thread_position_in_threadgroup.x);
        \\const int sg = int(simdgroup_index_in_threadgroup);
        \\const int lane = int(thread_index_in_simdgroup);
        \\const int ctx_start = meta[bi * 6 + 0];
        \\const int n = meta[bi * 6 + 1];
        \\const int cap = meta[bi * 6 + 2];
        \\const int kps = meta[bi * 6 + 3];
        \\const int window = meta[bi * 6 + 4];
        \\const int pool_row = max(0, meta[bi * 6 + 5]);
        \\const device bfloat* kv_lane = pool_kv + size_t(pool_row) * size_t(2 * HKV) * size_t(cap) * size_t(D);
        \\const int head = kvh * G + sg;
        \\const device bfloat* q_head = q + (size_t(bi) * HQ + size_t(head)) * size_t(Q_LEN) * D;
        \\const device bfloat* k_ring = kv_lane + size_t(kvh) * cap * D;
        \\const device bfloat* v_ring = kv_lane + (size_t(HKV) + size_t(kvh)) * cap * D;
        \\const device bfloat* k_own = kb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        \\const device bfloat* v_own = vb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        ,
        .batch =>
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDKV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
        \\const int kvh = int(threadgroup_position_in_grid.y);
        \\const int split = int(threadgroup_position_in_grid.x);
        \\const int bi = int(threadgroup_position_in_grid.z);
        \\const int tid = int(thread_position_in_threadgroup.x);
        \\const int sg = int(simdgroup_index_in_threadgroup);
        \\const int lane = int(thread_index_in_simdgroup);
        \\const int ctx_start = meta[bi * 5 + 0];
        \\const int n = meta[bi * 5 + 1];
        \\const int cap = meta[bi * 5 + 2];
        \\const int kps = meta[bi * 5 + 3];
        \\const int window = meta[bi * 5 + 4];
        \\const device bfloat* kv_lane = nullptr;
        \\switch (bi) {
        \\  case 0: kv_lane = kv0; break;
        \\  case 1: kv_lane = kv1; break;
        \\  case 2: kv_lane = kv2; break;
        \\  case 3: kv_lane = kv3; break;
        \\  case 4: kv_lane = kv4; break;
        \\  case 5: kv_lane = kv5; break;
        \\  case 6: kv_lane = kv6; break;
        \\  case 7: kv_lane = kv7; break;
        \\  case 8: kv_lane = kv8; break;
        \\  case 9: kv_lane = kv9; break;
        \\  case 10: kv_lane = kv10; break;
        \\  case 11: kv_lane = kv11; break;
        \\  case 12: kv_lane = kv12; break;
        \\  case 13: kv_lane = kv13; break;
        \\  case 14: kv_lane = kv14; break;
        \\  case 15: kv_lane = kv15; break;
        \\  default: kv_lane = kv0; break;
        \\}
        \\const int head = kvh * G + sg;
        \\const device bfloat* q_head = q + (size_t(bi) * HQ + size_t(head)) * size_t(Q_LEN) * D;
        \\const device bfloat* k_ring = kv_lane + size_t(kvh) * cap * D;
        \\const device bfloat* v_ring = kv_lane + (size_t(HKV) + size_t(kvh)) * cap * D;
        \\const device bfloat* k_own = kb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        \\const device bfloat* v_own = vb + (size_t(bi) * HKV + size_t(kvh)) * Q_LEN * D;
        ,
        .single, .single_dep =>
        \\constexpr float LOG2E = 1.4426950408889634f;
        \\constexpr int BK = 16;
        \\constexpr int LDKV = D + 8;
        \\constexpr int G = HQ / HKV;
        \\const int Q_LEN = q_shape[2];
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
        \\const int head = kvh * G + sg;
        \\const device bfloat* q_head = q + size_t(head) * size_t(Q_LEN) * D;
        \\const device bfloat* k_ring = k_ctx + size_t(kvh) * cap * D;
        \\const device bfloat* v_ring = v_ctx + size_t(kvh) * cap * D;
        \\const device bfloat* k_own = kb + size_t(kvh) * Q_LEN * D;
        \\const device bfloat* v_own = vb + size_t(kvh) * Q_LEN * D;
        ,
    };

    const body =
        \\
        \\const int kbeg = split * kps;
        \\const int kend = min(n + Q_LEN, kbeg + kps);
        \\const float qscale = metal::rsqrt(float(D)) * LOG2E;
        \\threadgroup bfloat Ks[BK * LDKV];
        \\threadgroup bfloat Vs[BK * LDKV];
        \\threadgroup float Ss[G * MAX_Q * BK];
        \\threadgroup bfloat Ps[G * MAX_Q * BK];
        \\threadgroup float* Ss_sg = Ss + size_t(sg) * (MAX_Q * BK);
        \\threadgroup bfloat* Ps_sg = Ps + size_t(sg) * (MAX_Q * BK);
        \\tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        \\    (device bfloat*)q_head,
        \\    dextents<int32_t, 2>(D, Q_LEN),
        \\    array<int32_t, 2>({1, D}));
        \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
        \\    Ks,
        \\    dextents<int32_t, 2>(D, BK),
        \\    array<int32_t, 2>({1, LDKV}));
        \\tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(
        \\    Ps_sg,
        \\    dextents<int32_t, 2>(BK, Q_LEN),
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
        \\float row_max[MAX_Q];
        \\float row_sum[MAX_Q];
        \\for (int r = 0; r < Q_LEN; ++r) { row_max[r] = -1e30f; row_sum[r] = 0.0f; }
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
        \\    if (row_ < Q_LEN && col_ < BK) Ss_sg[row_ * BK + col_] = ct_s[idx_];
        \\  }
        \\  simdgroup_barrier(mem_flags::mem_threadgroup);
        \\  float factors[MAX_Q];
        \\  const int key = k0i + lane;
        \\  for (int r = 0; r < Q_LEN; ++r) {
        \\    bool visible = false;
        \\    if (lane < BK && key < kend) {
        \\      const int diff = (n + r) - key;
        \\      if (IS_CAUSAL == 1) {
        \\        visible = (diff >= 0 && diff < window);
        \\      } else if (IS_CAUSAL >= 2) {
        \\        visible = (abs(diff) < window) && (r >= IS_CAUSAL || key < n + IS_CAUSAL);
        \\      } else {
        \\        visible = (abs(diff) < window);
        \\      }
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
        \\  TNX_FOR_HELD(o0, idx_, row_, col_) { (void)col_; if (row_ < Q_LEN) o0[idx_] *= factors[row_]; }
        \\  TNX_FOR_HELD(o1, idx_, row_, col_) { (void)col_; if (row_ < Q_LEN) o1[idx_] *= factors[row_]; }
        \\  TNX_FOR_HELD(o2, idx_, row_, col_) { (void)col_; if (row_ < Q_LEN) o2[idx_] *= factors[row_]; }
        \\  TNX_FOR_HELD(o3, idx_, row_, col_) { (void)col_; if (row_ < Q_LEN) o3[idx_] *= factors[row_]; }
        \\  pv_op.run(tP, tV0, o0);
        \\  pv_op.run(tP, tV1, o1);
        \\  pv_op.run(tP, tV2, o2);
        \\  pv_op.run(tP, tV3, o3);
        \\}
    ;

    const epilogue = if (single_pass) (if (is_batch)
        \\
        \\TNX_FOR_HELD(o0, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[((size_t(bi) * Q_LEN + size_t(row_)) * HQ + head) * D + 0 + col_] = T(rs > 0.0f ? (o0[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o1, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[((size_t(bi) * Q_LEN + size_t(row_)) * HQ + head) * D + 32 + col_] = T(rs > 0.0f ? (o1[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o2, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[((size_t(bi) * Q_LEN + size_t(row_)) * HQ + head) * D + 64 + col_] = T(rs > 0.0f ? (o2[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o3, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[((size_t(bi) * Q_LEN + size_t(row_)) * HQ + head) * D + 96 + col_] = T(rs > 0.0f ? (o3[idx_] / rs) : 0.0f);
        \\  }
        \\}
    else
        \\
        \\TNX_FOR_HELD(o0, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[(size_t(row_) * HQ + head) * D + 0 + col_] = T(rs > 0.0f ? (o0[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o1, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[(size_t(row_) * HQ + head) * D + 32 + col_] = T(rs > 0.0f ? (o1[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o2, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[(size_t(row_) * HQ + head) * D + 64 + col_] = T(rs > 0.0f ? (o2[idx_] / rs) : 0.0f);
        \\  }
        \\}
        \\TNX_FOR_HELD(o3, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) {
        \\    const float rs = row_sum[row_];
        \\    out[(size_t(row_) * HQ + head) * D + 96 + col_] = T(rs > 0.0f ? (o3[idx_] / rs) : 0.0f);
        \\  }
        \\}
    ) else (if (is_batch)
        \\
        \\TNX_FOR_HELD(o0, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[(((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(row_)) * HQ + head) * D + 0 + col_] = o0[idx_];
        \\}
        \\TNX_FOR_HELD(o1, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[(((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(row_)) * HQ + head) * D + 32 + col_] = o1[idx_];
        \\}
        \\TNX_FOR_HELD(o2, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[(((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(row_)) * HQ + head) * D + 64 + col_] = o2[idx_];
        \\}
        \\TNX_FOR_HELD(o3, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[(((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(row_)) * HQ + head) * D + 96 + col_] = o3[idx_];
        \\}
        \\if (lane == 0) {
        \\  for (int r = 0; r < Q_LEN; ++r) {
        \\    const size_t at = ((size_t(split) * size_t(q_shape[0]) + size_t(bi)) * Q_LEN + size_t(r)) * HQ + head;
        \\    ml[at * 2] = row_max[r];
        \\    ml[at * 2 + 1] = row_sum[r];
        \\  }
        \\}
    else
        \\
        \\TNX_FOR_HELD(o0, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[((size_t(split) * Q_LEN + size_t(row_)) * HQ + head) * D + 0 + col_] = o0[idx_];
        \\}
        \\TNX_FOR_HELD(o1, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[((size_t(split) * Q_LEN + size_t(row_)) * HQ + head) * D + 32 + col_] = o1[idx_];
        \\}
        \\TNX_FOR_HELD(o2, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[((size_t(split) * Q_LEN + size_t(row_)) * HQ + head) * D + 64 + col_] = o2[idx_];
        \\}
        \\TNX_FOR_HELD(o3, idx_, row_, col_) {
        \\  if (row_ < Q_LEN) part[((size_t(split) * Q_LEN + size_t(row_)) * HQ + head) * D + 96 + col_] = o3[idx_];
        \\}
        \\if (lane == 0) {
        \\  for (int r = 0; r < Q_LEN; ++r) {
        \\    const size_t at = (size_t(split) * Q_LEN + size_t(r)) * HQ + head;
        \\    ml[at * 2] = row_max[r];
        \\    ml[at * 2 + 1] = row_sum[r];
        \\  }
        \\}
    );

    const dep_tail = if (has_dep) (if (single_pass)
        \\
        \\if (tid == -1) out[0] = T(float(dep[0]));
    else
        \\
        \\if (tid == -1) part[0] = float(dep[0]);
    ) else "";

    return prologue ++ body ++ epilogue ++ dep_tail;
}

const DFLASH_ATTN_NAX_PART_SOURCE = dflashAttnNaxPartSource(false, .single);
const DFLASH_ATTN_NAX_PART_SP_SOURCE = dflashAttnNaxPartSource(true, .single);
const DFLASH_ATTN_NAX_PART_DEP_SOURCE = dflashAttnNaxPartSource(false, .single_dep);
const DFLASH_ATTN_NAX_PART_SP_DEP_SOURCE = dflashAttnNaxPartSource(true, .single_dep);
const DFLASH_ATTN_BATCH_NAX_PART_SOURCE = dflashAttnNaxPartSource(false, .batch);
const DFLASH_ATTN_BATCH_NAX_PART_SP_SOURCE = dflashAttnNaxPartSource(true, .batch);
const DFLASH_ATTN_POOL_NAX_PART_SOURCE = dflashAttnNaxPartSource(false, .pool);
const DFLASH_ATTN_POOL_NAX_PART_SP_SOURCE = dflashAttnNaxPartSource(true, .pool);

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

const DflashAttnBatchPartKey = struct {
    dt: mlx.mlx_dtype,
    d: c_int,
    hq: c_int,
    hkv: c_int,
    batch: c_int,
    q_len: c_int,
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
var g_dflash_attn_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_nax_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_nax_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_part_dep_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_part_sp_dep_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_nax_part_dep_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_nax_part_sp_dep_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_batch_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_batch_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_batch_nax_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_batch_nax_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_pool_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_pool_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_pool_nax_part_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_pool_nax_part_sp_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_merge_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_attn_part_cfgs: std.AutoHashMapUnmanaged(DflashAttnPartKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dflash_attn_batch_part_cfgs: std.AutoHashMapUnmanaged(DflashAttnBatchPartKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dflash_attn_pool_part_cfgs: std.AutoHashMapUnmanaged(DflashAttnBatchPartKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_dflash_attn_merge_cfgs: std.AutoHashMapUnmanaged(DflashAttnMergeKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getOrCreateAttnMergeKernelAndCfgLocked(
    mkey: DflashAttnMergeKey,
) !struct {
    mkern: mlx.mlx_fast_metal_kernel,
    mcfg: mlx.mlx_fast_metal_kernel_config,
} {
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

    const rows = mkey.b * mkey.hq;
    const mcfg = g_dflash_attn_merge_cfgs.get(mkey) orelse blk_mc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, mkey.b, mkey.hq * mkey.d }, 3, mkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, mkey.d, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, mkey.d, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", mkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", mkey.d));
        try g_dflash_attn_merge_cfgs.put(std.heap.c_allocator, mkey, c_new);
        break :blk_mc c_new;
    };
    return .{ .mkern = mkern, .mcfg = mcfg };
}

fn newDflashAttnKernel(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    single_pass: bool,
    src: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const k = if (single_pass) blk_sp: {
        const outs = [_][*:0]const u8{"out"};
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        break :blk_sp mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    } else blk_mp: {
        const outs = [_][*:0]const u8{ "part", "ml" };
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        break :blk_mp mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    };
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn getDflashAttnKernelsAndCfgs(
    pkey: DflashAttnPartKey,
    has_dep: bool,
) !struct {
    pkern: mlx.mlx_fast_metal_kernel,
    pcfg: mlx.mlx_fast_metal_kernel_config,
    mkern: ?mlx.mlx_fast_metal_kernel,
    mcfg: ?mlx.mlx_fast_metal_kernel_config,
} {
    _ = std.c.pthread_mutex_lock(&g_dflash_attn_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dflash_attn_mu);

    const single_pass = (pkey.splits == 1);
    const ins6 = [_][*:0]const u8{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta" };
    const ins7 = [_][*:0]const u8{ "q", "kb", "vb", "k_ctx", "v_ctx", "meta", "dep" };
    const pkern = if (has_dep) (if (single_pass) (if (pkey.use_nax) (g_dflash_attn_nax_part_sp_dep_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_nax_sp_dep", &ins7, true, DFLASH_ATTN_NAX_PART_SP_DEP_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_nax_part_sp_dep_kern = k;
        break :blk k;
    }) else (g_dflash_attn_part_sp_dep_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_sp_dep", &ins7, true, DFLASH_ATTN_PART_SP_DEP_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_part_sp_dep_kern = k;
        break :blk k;
    })) else (if (pkey.use_nax) (g_dflash_attn_nax_part_dep_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_nax_part_dep", &ins7, false, DFLASH_ATTN_NAX_PART_DEP_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_nax_part_dep_kern = k;
        break :blk k;
    }) else (g_dflash_attn_part_dep_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_part_dep", &ins7, false, DFLASH_ATTN_PART_DEP_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_part_dep_kern = k;
        break :blk k;
    }))) else (if (single_pass) (if (pkey.use_nax) (g_dflash_attn_nax_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_nax_sp", &ins6, true, DFLASH_ATTN_NAX_PART_SP_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_nax_part_sp_kern = k;
        break :blk k;
    }) else (g_dflash_attn_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_sp", &ins6, true, DFLASH_ATTN_PART_SP_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_part_sp_kern = k;
        break :blk k;
    })) else (if (pkey.use_nax) (g_dflash_attn_nax_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_nax_part", &ins6, false, DFLASH_ATTN_NAX_PART_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_nax_part_kern = k;
        break :blk k;
    }) else (g_dflash_attn_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_part", &ins6, false, DFLASH_ATTN_PART_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_part_kern = k;
        break :blk k;
    })));

    const g_cnt = @divExact(pkey.hq, pkey.hkv);
    const rows = pkey.b * pkey.hq;
    const pcfg = g_dflash_attn_part_cfgs.get(pkey) orelse blk_pc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        if (single_pass) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, pkey.b, pkey.hq * pkey.d }, 3, pkey.dt));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, pkey.d }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, 2 }, 3, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, pkey.splits * 32 * g_cnt, pkey.hkv, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32 * g_cnt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", pkey.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", pkey.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", pkey.hkv));
        if (pkey.use_nax) {
            const max_q: c_int = if (pkey.b <= 8) 8 else 16;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MAX_Q", max_q));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "IS_CAUSAL", pkey.is_causal));
        try g_dflash_attn_part_cfgs.put(std.heap.c_allocator, pkey, c_new);
        break :blk_pc c_new;
    };

    if (single_pass) {
        return .{ .pkern = pkern, .pcfg = pcfg, .mkern = null, .mcfg = null };
    }
    const m = try getOrCreateAttnMergeKernelAndCfgLocked(.{ .dt = pkey.dt, .b = pkey.b, .hq = pkey.hq, .d = pkey.d });
    return .{ .pkern = pkern, .pcfg = pcfg, .mkern = m.mkern, .mcfg = m.mcfg };
}

fn getDflashAttnBatchKernelsAndCfgs(
    pkey: DflashAttnBatchPartKey,
) !struct {
    pkern: mlx.mlx_fast_metal_kernel,
    pcfg: mlx.mlx_fast_metal_kernel_config,
    mkern: ?mlx.mlx_fast_metal_kernel,
    mcfg: ?mlx.mlx_fast_metal_kernel_config,
} {
    _ = std.c.pthread_mutex_lock(&g_dflash_attn_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dflash_attn_mu);

    const single_pass = (pkey.splits == 1);
    const ins = [_][*:0]const u8{
        "q",    "kb",   "vb",   "meta",
        "kv0",  "kv1",  "kv2",  "kv3",
        "kv4",  "kv5",  "kv6",  "kv7",
        "kv8",  "kv9",  "kv10", "kv11",
        "kv12", "kv13", "kv14", "kv15",
    };
    const pkern = if (single_pass) (if (pkey.use_nax) (g_dflash_attn_batch_nax_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_batch_nax_sp", &ins, true, DFLASH_ATTN_BATCH_NAX_PART_SP_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_batch_nax_part_sp_kern = k;
        break :blk k;
    }) else (g_dflash_attn_batch_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_batch_sp", &ins, true, DFLASH_ATTN_BATCH_PART_SP_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_batch_part_sp_kern = k;
        break :blk k;
    })) else (if (pkey.use_nax) (g_dflash_attn_batch_nax_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_batch_nax_part", &ins, false, DFLASH_ATTN_BATCH_NAX_PART_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_batch_nax_part_kern = k;
        break :blk k;
    }) else (g_dflash_attn_batch_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_batch_part", &ins, false, DFLASH_ATTN_BATCH_PART_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_batch_part_kern = k;
        break :blk k;
    }));

    const g_cnt = @divExact(pkey.hq, pkey.hkv);
    const total_q = pkey.batch * pkey.q_len;
    const rows = total_q * pkey.hq;
    const pcfg = g_dflash_attn_batch_part_cfgs.get(pkey) orelse blk_pc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        if (single_pass) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, total_q, pkey.hq * pkey.d }, 3, pkey.dt));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, pkey.d }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, 2 }, 3, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, pkey.splits * 32 * g_cnt, pkey.hkv, pkey.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32 * g_cnt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", pkey.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", pkey.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", pkey.hkv));
        if (pkey.use_nax) {
            const max_q: c_int = if (pkey.q_len <= 8) 8 else 16;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MAX_Q", max_q));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "IS_CAUSAL", pkey.is_causal));
        try g_dflash_attn_batch_part_cfgs.put(std.heap.c_allocator, pkey, c_new);
        break :blk_pc c_new;
    };

    if (single_pass) {
        return .{ .pkern = pkern, .pcfg = pcfg, .mkern = null, .mcfg = null };
    }
    const m = try getOrCreateAttnMergeKernelAndCfgLocked(.{ .dt = pkey.dt, .b = total_q, .hq = pkey.hq, .d = pkey.d });
    return .{ .pkern = pkern, .pcfg = pcfg, .mkern = m.mkern, .mcfg = m.mcfg };
}

fn getDflashAttnPoolKernelsAndCfgs(
    pkey: DflashAttnBatchPartKey,
) !struct {
    pkern: mlx.mlx_fast_metal_kernel,
    pcfg: mlx.mlx_fast_metal_kernel_config,
    mkern: ?mlx.mlx_fast_metal_kernel,
    mcfg: ?mlx.mlx_fast_metal_kernel_config,
} {
    _ = std.c.pthread_mutex_lock(&g_dflash_attn_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_dflash_attn_mu);

    const single_pass = (pkey.splits == 1);
    const ins = [_][*:0]const u8{ "q", "kb", "vb", "meta", "pool_kv", "dep" };
    const pkern = if (single_pass) (if (pkey.use_nax) (g_dflash_attn_pool_nax_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_pool_nax_sp", &ins, true, DFLASH_ATTN_POOL_NAX_PART_SP_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_pool_nax_part_sp_kern = k;
        break :blk k;
    }) else (g_dflash_attn_pool_part_sp_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_pool_sp", &ins, true, DFLASH_ATTN_POOL_PART_SP_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_pool_part_sp_kern = k;
        break :blk k;
    })) else (if (pkey.use_nax) (g_dflash_attn_pool_nax_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_pool_nax_part", &ins, false, DFLASH_ATTN_POOL_NAX_PART_SOURCE, DFLASH_ATTN_NAX_HEADER);
        g_dflash_attn_pool_nax_part_kern = k;
        break :blk k;
    }) else (g_dflash_attn_pool_part_kern orelse blk: {
        const k = try newDflashAttnKernel("msv_q4dflash2_attn_pool_part", &ins, false, DFLASH_ATTN_POOL_PART_SOURCE, DFLASH_ATTN_HEADER);
        g_dflash_attn_pool_part_kern = k;
        break :blk k;
    }));

    const g_cnt = @divExact(pkey.hq, pkey.hkv);
    const total_q = pkey.batch * pkey.q_len;
    const rows = total_q * pkey.hq;
    const pcfg = g_dflash_attn_pool_part_cfgs.get(pkey) orelse blk_pc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        if (single_pass) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, total_q, pkey.hq * pkey.d }, 3, pkey.dt));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, pkey.d }, 3, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ pkey.splits, rows, 2 }, 3, .float32));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, pkey.splits * 32 * g_cnt, pkey.hkv, pkey.batch));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32 * g_cnt, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", pkey.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", pkey.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", pkey.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", pkey.hkv));
        if (pkey.use_nax) {
            const max_q: c_int = if (pkey.q_len <= 8) 8 else 16;
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MAX_Q", max_q));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "IS_CAUSAL", pkey.is_causal));
        try g_dflash_attn_pool_part_cfgs.put(std.heap.c_allocator, pkey, c_new);
        break :blk_pc c_new;
    };

    if (single_pass) {
        return .{ .pkern = pkern, .pcfg = pcfg, .mkern = null, .mcfg = null };
    }
    const m = try getOrCreateAttnMergeKernelAndCfgLocked(.{ .dt = pkey.dt, .b = total_q, .hq = pkey.hq, .d = pkey.d });
    return .{ .pkern = pkern, .pcfg = pcfg, .mkern = m.mkern, .mcfg = m.mcfg };
}

const DFLASH_RING_WRITE_INPLACE_SOURCE: [*:0]const u8 =
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int kh = int(threadgroup_position_in_grid.y);
    \\const int m = int(threadgroup_position_in_grid.z);
    \\const int write_start = meta[0];
    \\const int p_rows = meta[1];
    \\const int cap = meta[2];
    \\if (d >= D || kh >= 2 * HKV || m >= p_rows) return;
    \\const int kv_idx = kh / HKV;
    \\const int h = kh - kv_idx * HKV;
    \\int dst_pos = write_start + m;
    \\if (dst_pos >= cap) dst_pos -= cap;
    \\if (dst_pos >= 0 && dst_pos < cap) {
    \\  const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(p_rows) + size_t(m)) * size_t(D) + size_t(d);
    \\  const size_t dst_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(cap) + size_t(dst_pos)) * size_t(D) + size_t(d);
    \\  ((device T*)kv_buf)[dst_off] = kv_in[src_off];
    \\}
    \\if (m == 0 && kh == 0 && d == 0) {
    \\  dep_out[0] = int(uint(dep_in[0]) + 1u);
    \\}
;

const DflashRingWriteInplaceCfgKey = struct {
    dt: mlx.mlx_dtype,
    hkv: c_int,
    d: c_int,
    p_rows: c_int,
};

var g_dflash_ring_write_inplace_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_ring_write_inplace_cfgs: std.AutoHashMapUnmanaged(DflashRingWriteInplaceCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

/// Zero-copy 0-ULP in-place scatter of `kv_in` (`[2, HKV, p_rows, D]`) into pre-evaluated
/// row-contiguous `kv_buf` (`[2, HKV, cap, D]`) starting at `meta[0]` (wrapping at `meta[2]=cap`).
/// Returns a `[1] int32` `dep_out` sync token that downstream readers bind via `set_input_array`.
fn dflashRingWriteInplace(
    kv_in: Array,
    kv_buf: Array,
    dep_in: Array,
    meta_arr: Array,
    hkv: c_int,
    d_dim: c_int,
    p_rows: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const dt = mlx.mlx_array_dtype(kv_in);
    if (p_rows <= 0 or d_dim <= 0 or d_dim > 1024 or hkv <= 0) return error.InvalidDflash2Batch;

    const kc = blk_mu: {
        _ = std.c.pthread_mutex_lock(&g_dflash_pool_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
        const kern = g_dflash_ring_write_inplace_kern orelse blk_k: {
            const ins = [_][*:0]const u8{ "kv_in", "kv_buf", "dep_in", "meta" };
            const outs = [_][*:0]const u8{"dep_out"};
            const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_string_free(iv);
            const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
            defer _ = mlx.mlx_vector_string_free(ov);
            const k = mlx.mlx_fast_metal_kernel_new("msv_df2_ring_write_inplace", iv, ov, DFLASH_RING_WRITE_INPLACE_SOURCE, "", true, false);
            if (k.ctx == null) return error.MetalKernelCompileFailed;
            g_dflash_ring_write_inplace_kern = k;
            break :blk_k k;
        };
        const key = DflashRingWriteInplaceCfgKey{ .dt = dt, .hkv = hkv, .d = d_dim, .p_rows = p_rows };
        const cfg = g_dflash_ring_write_inplace_cfgs.get(key) orelse blk_c: {
            const c_new = mlx.mlx_fast_metal_kernel_config_new();
            errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, d_dim, 2 * hkv, p_rows));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, d_dim, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", hkv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", d_dim));
            try g_dflash_ring_write_inplace_cfgs.put(std.heap.c_allocator, key, c_new);
            break :blk_c c_new;
        };
        break :blk_mu .{ .kern = kern, .cfg = cfg };
    };

    const ins = [_]Array{ kv_in, kv_buf, dep_in, meta_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kc.kern, in_vec, kc.cfg, s));
    var dep_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dep_out);
    try mlx.check(mlx.mlx_vector_array_get(&dep_out, out_vec, 0));
    return dep_out;
}

// ── Persistent Tombstoned Batched DFlash2 KV Ring Pool (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`) ──

const DFLASH_RING_WRITE_BATCH_SOURCE: [*:0]const u8 =
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int kh = int(threadgroup_position_in_grid.y);
    \\const int m = int(threadgroup_position_in_grid.z);
    \\const int m_acc = kv_all_shape[2];
    \\if (d >= D || m >= m_acc) return;
    \\const int kv_idx = kh / HKV;
    \\const int h = kh - kv_idx * HKV;
    \\const int dst_row = dst_meta[m * 2 + 0];
    \\const int dst_pos = dst_meta[m * 2 + 1];
    \\if (dst_row >= 0 && dst_pos >= 0 && dst_pos < RING_CAP) {
    \\  const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(m_acc) + size_t(m)) * size_t(D) + size_t(d);
    \\  const size_t dst_off = ((((size_t(dst_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(RING_CAP) + size_t(dst_pos)) * size_t(D)) + size_t(d);
    \\  ((device T*)pool_kv)[dst_off] = kv_all[src_off];
    \\}
    \\if (m == 0 && kh == 0 && d == 0) {
    \\  sync_out[0] = dep[0] + 1;
    \\}
;

const DFLASH_POOL_IMPORT_ROW_SOURCE: [*:0]const u8 =
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int kh = int(threadgroup_position_in_grid.y);
    \\const int t = int(threadgroup_position_in_grid.z);
    \\const int dst_row = meta[0];
    \\const int src_head = meta[1];
    \\const int src_len = meta[2];
    \\const int src_cap = meta[3];
    \\const int ring_cap = meta[4];
    \\if (d >= D || t >= src_len) return;
    \\const int kv_idx = kh / HKV;
    \\const int h = kh - kv_idx * HKV;
    \\const int sp = src_head + t;
    \\const int src_pos = (sp >= src_cap) ? (sp - src_cap) : sp;
    \\const size_t src_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(src_cap) + size_t(src_pos)) * size_t(D) + size_t(d);
    \\const size_t dst_off = ((((size_t(dst_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(t)) * size_t(D)) + size_t(d);
    \\((device T*)pool_kv)[dst_off] = src_kv[src_off];
    \\if (t == 0 && kh == 0 && d == 0) {
    \\  sync_out[0] = dep[0] + 1;
    \\}
;

const DFLASH_POOL_EXPORT_ROW_SOURCE: [*:0]const u8 =
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int kh = int(threadgroup_position_in_grid.y);
    \\const int t = int(threadgroup_position_in_grid.z);
    \\const int src_row = meta[0];
    \\const int src_head = meta[1];
    \\const int src_len = meta[2];
    \\const int ring_cap = meta[3];
    \\if (d >= D || t >= ring_cap) return;
    \\const int kv_idx = kh / HKV;
    \\const int h = kh - kv_idx * HKV;
    \\const size_t dst_off = ((size_t(kv_idx) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(t)) * size_t(D) + size_t(d);
    \\if (t < src_len) {
    \\  const int sp = src_head + t;
    \\  const int src_pos = (sp >= ring_cap) ? (sp - ring_cap) : sp;
    \\  const size_t src_off = ((((size_t(src_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(ring_cap) + size_t(src_pos)) * size_t(D)) + size_t(d);
    \\  out_kv[dst_off] = pool_kv[src_off];
    \\} else {
    \\  out_kv[dst_off] = T(0);
    \\}
    \\if (d == 0x7fffffff) out_kv[0] = T(float(dep[0]));
;

const DflashRingWriteCfgKey = struct {
    dt: mlx.mlx_dtype,
    hkv: c_int,
    d: c_int,
    ring_cap: c_int,
    m_acc: c_int,
};

var g_dflash_pool_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dflash_ring_write_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_pool_import_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_pool_export_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_dflash_ring_write_cfgs: std.AutoHashMapUnmanaged(DflashRingWriteCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn dflashRingWriteBatch(
    kv_all: Array, // [2, HKV, M_acc, D]
    pool_kv: Array, // [CAP, 2, HKV, RING_CAP, D] (evaluated persistent buffer)
    dep: Array, // [1] int32 (previous SYNC token)
    dst_meta: Array, // [>= 8] int32 pairs (dst_row, dst_pos)
    hkv: c_int,
    d_dim: c_int,
    ring_cap: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const dt = mlx.mlx_array_dtype(kv_all);
    const m_acc = mlx.getShape(kv_all)[2];
    if (m_acc <= 0 or d_dim <= 0 or d_dim > 1024 or hkv <= 0 or ring_cap <= 0) return error.InvalidDflash2Batch;

    _ = std.c.pthread_mutex_lock(&g_dflash_pool_mu);
    const kern = g_dflash_ring_write_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "kv_all", "pool_kv", "dep", "dst_meta" };
        const outs = [_][*:0]const u8{"sync_out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_ring_write_batch", iv, ov, DFLASH_RING_WRITE_BATCH_SOURCE, "", true, false);
        if (k.ctx == null) {
            _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
            return error.MetalKernelCompileFailed;
        }
        g_dflash_ring_write_kern = k;
        break :blk_k k;
    };
    const key = DflashRingWriteCfgKey{ .dt = dt, .hkv = hkv, .d = d_dim, .ring_cap = ring_cap, .m_acc = m_acc };
    var owned_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
    const cfg = if (m_acc <= 1024) (g_dflash_ring_write_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
            _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, d_dim, 2 * hkv, m_acc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, d_dim, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "RING_CAP", ring_cap));
        try g_dflash_ring_write_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    }) else blk_nc: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
            _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, d_dim, 2 * hkv, m_acc));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, d_dim, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", d_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "RING_CAP", ring_cap));
        owned_cfg = c_new;
        break :blk_nc c_new;
    };
    _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
    defer if (owned_cfg) |oc| {
        _ = mlx.mlx_fast_metal_kernel_config_free(oc);
    };

    const ins = [_]Array{ kv_all, pool_kv, dep, dst_meta };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfg, s));
    var sync_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync_out);
    try mlx.check(mlx.mlx_vector_array_get(&sync_out, out_vec, 0));
    return sync_out;
}

fn dflashPoolImportRow(
    src_kv: Array, // [2, HKV, src_cap, D]
    pool_kv: Array, // [CAP, 2, HKV, RING_CAP, D]
    dep: Array, // [1] int32
    dst_row: usize,
    src_head: usize,
    src_len: usize,
    src_cap: usize,
    ring_cap: usize,
    hkv: c_int,
    d_dim: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const dt = mlx.mlx_array_dtype(src_kv);
    const meta_vals = [8]i32{
        @intCast(dst_row),
        @intCast(src_head),
        @intCast(src_len),
        @intCast(src_cap),
        @intCast(ring_cap),
        0,
        0,
        0,
    };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    _ = std.c.pthread_mutex_lock(&g_dflash_pool_mu);
    const kern = g_dflash_pool_import_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "src_kv", "pool_kv", "dep", "meta" };
        const outs = [_][*:0]const u8{"sync_out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_pool_import_row", iv, ov, DFLASH_POOL_IMPORT_ROW_SOURCE, "", true, false);
        if (k.ctx == null) {
            _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
            return error.MetalKernelCompileFailed;
        }
        g_dflash_pool_import_kern = k;
        break :blk_k k;
    };
    _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, d_dim, 2 * hkv, @intCast(src_len)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, d_dim, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HKV", hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d_dim));

    const ins = [_]Array{ src_kv, pool_kv, dep, meta_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfg, s));
    var sync_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sync_out);
    try mlx.check(mlx.mlx_vector_array_get(&sync_out, out_vec, 0));
    return sync_out;
}

fn dflashPoolExportRow(
    pool_kv: Array, // [CAP, 2, HKV, RING_CAP, D]
    dep: Array, // [1] int32
    src_row: usize,
    src_head: usize,
    src_len: usize,
    ring_cap: usize,
    hkv: c_int,
    d_dim: c_int,
    dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const meta_vals = [8]i32{
        @intCast(src_row),
        @intCast(src_head),
        @intCast(src_len),
        @intCast(ring_cap),
        0,
        0,
        0,
        0,
    };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    _ = std.c.pthread_mutex_lock(&g_dflash_pool_mu);
    const kern = g_dflash_pool_export_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "pool_kv", "dep", "meta" };
        const outs = [_][*:0]const u8{"out_kv"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_pool_export_row", iv, ov, DFLASH_POOL_EXPORT_ROW_SOURCE, "", true, false);
        if (k.ctx == null) {
            _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);
            return error.MetalKernelCompileFailed;
        }
        g_dflash_pool_export_kern = k;
        break :blk_k k;
    };
    _ = std.c.pthread_mutex_unlock(&g_dflash_pool_mu);

    const ring_c: c_int = @intCast(ring_cap);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 2, hkv, ring_c, d_dim }, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, d_dim, 2 * hkv, ring_c));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, d_dim, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HKV", hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", d_dim));

    const ins = [_]Array{ pool_kv, dep, meta_arr };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfg, s));
    var out_kv = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_kv);
    try mlx.check(mlx.mlx_vector_array_get(&out_kv, out_vec, 0));
    return out_kv;
}

/// Persistent tombstoned batched DFlash2 KV ring pool (`MLX_SERVE_QWEN4_DF2_GROUP_KV_POOL=1`).
/// Maintains `n_layers` (5) contiguous `[cap, 2, hkv, ring_cap, hd]` ring tensors + per-layer
/// `[1]` int32 `sync` dependency tokens (`DEP`), O(1) tombstone free list, and `exportSlotIfBound`
/// for seamless solo fallback.
pub const Dflash2GroupKvPool = struct {
    pub const max_pool_layers: usize = 16;
    pub const max_pool_cap: usize = 256;
    const ht_cap: usize = 512;
    const ht_mask: usize = ht_cap - 1;

    pub const SlotEntry = struct {
        slot_key: usize = 0,
        state_gen: u64 = 0,
        active: bool = false,
        head: usize = 0,
        ctx_len: usize = 0,
        base_pos: usize = 0,
    };

    kv: [max_pool_layers]Array = @splat(.{ .ctx = null }),
    sync: [max_pool_layers]Array = @splat(.{ .ctx = null }),
    slots: [max_pool_cap]SlotEntry = @splat(.{}),
    ht_keys: [ht_cap]usize = @splat(0),
    ht_rows: [ht_cap]u16 = @splat(0),
    free_rows: [max_pool_cap]u16 = @splat(0),
    free_top: usize = 0,
    n_layers: usize = 0,
    cap: usize = 0,
    hkv: c_int = 0,
    ring_cap: usize = 0,
    hd: c_int = 0,
    dt: mlx.mlx_dtype = .bfloat16,
    active_count: usize = 0,
    write_epoch: u64 = 0,

    pub fn slotKey(st: *const Dflash2State) usize {
        return @intFromPtr(st);
    }

    inline fn htHash(key: usize) usize {
        return ((key >> 4) *% 0x9e3779b97f4a7c15) >> (64 - 9);
    }

    fn htInsert(self: *Dflash2GroupKvPool, key: usize, row: usize) void {
        if (key == 0) return;
        var idx = htHash(key);
        while (self.ht_keys[idx] != 0 and self.ht_keys[idx] != key) {
            idx = (idx + 1) & ht_mask;
        }
        self.ht_keys[idx] = key;
        self.ht_rows[idx] = @intCast(row);
    }

    fn htRemove(self: *Dflash2GroupKvPool, key: usize) void {
        if (key == 0) return;
        var idx = htHash(key);
        while (self.ht_keys[idx] != 0) {
            if (self.ht_keys[idx] == key) break;
            idx = (idx + 1) & ht_mask;
        }
        if (self.ht_keys[idx] == 0) return;
        var hole = idx;
        var cur = (hole + 1) & ht_mask;
        while (self.ht_keys[cur] != 0) {
            const home = htHash(self.ht_keys[cur]);
            const dist_hole = (hole -% home) & ht_mask;
            const dist_cur = (cur -% home) & ht_mask;
            if (dist_hole < dist_cur) {
                self.ht_keys[hole] = self.ht_keys[cur];
                self.ht_rows[hole] = self.ht_rows[cur];
                hole = cur;
            }
            cur = (cur + 1) & ht_mask;
        }
        self.ht_keys[hole] = 0;
        self.ht_rows[hole] = 0;
    }

    pub fn deinit(self: *Dflash2GroupKvPool) void {
        for (0..max_pool_layers) |li| {
            kit.quicksilver_bridge.unpinPersistentArray(self.kv[li]);
            cmm.freeArr(&self.kv[li]);
            cmm.freeArr(&self.sync[li]);
        }
        @memset(&self.slots, .{});
        @memset(&self.ht_keys, 0);
        @memset(&self.ht_rows, 0);
        self.free_top = 0;
        self.n_layers = 0;
        self.cap = 0;
        self.hkv = 0;
        self.ring_cap = 0;
        self.hd = 0;
        self.active_count = 0;
        self.write_epoch +%= 1;
    }

    /// Tiny `[1]` int32 `SYNC` handles for `eval_batch` or `round_writes` (5 handles vs 320!).
    pub fn syncArrays(self: *const Dflash2GroupKvPool) []const Array {
        return self.sync[0..self.n_layers];
    }

    pub fn findSlot(self: *const Dflash2GroupKvPool, key: usize) ?usize {
        if (key == 0 or self.cap == 0) return null;
        var idx = htHash(key);
        while (self.ht_keys[idx] != 0) {
            if (self.ht_keys[idx] == key) {
                const r: usize = self.ht_rows[idx];
                if (r < self.cap and self.slots[r].active and self.slots[r].slot_key == key) return r;
                return null;
            }
            idx = (idx + 1) & ht_mask;
        }
        return null;
    }

    /// O(1) tombstone releasing a slot's row back to the pool free list.
    pub fn tombstoneSlot(self: *Dflash2GroupKvPool, key: usize) void {
        const row = self.findSlot(key) orelse return;
        self.tombstoneRow(row);
    }

    fn tombstoneRow(self: *Dflash2GroupKvPool, row: usize) void {
        if (row >= self.cap or !self.slots[row].active) return;
        const old_key = self.slots[row].slot_key;
        self.htRemove(old_key);
        self.slots[row] = .{};
        self.free_rows[self.free_top] = @intCast(row);
        self.free_top += 1;
        self.active_count -= 1;
        self.write_epoch +%= 1;
    }

    fn ensureCapacity(
        self: *Dflash2GroupKvPool,
        n_layers: usize,
        min_cap: usize,
        hkv: c_int,
        ring_cap: usize,
        hd: c_int,
        dt: mlx.mlx_dtype,
        s: Stream,
    ) !void {
        if (n_layers == 0 or n_layers > max_pool_layers or min_cap > max_pool_cap) return error.InvalidDflash2Batch;
        const geom_match = self.cap > 0 and self.n_layers == n_layers and self.hkv == hkv and
            self.ring_cap == ring_cap and self.hd == hd and self.dt == dt;
        if (!geom_match) {
            self.deinit();
            const want_cap = @min(max_pool_cap, std.math.ceilPowerOfTwo(usize, @max(min_cap, 16)) catch max_pool_cap);
            const shape5 = [_]c_int{ @intCast(want_cap), 2, hkv, @intCast(ring_cap), hd };
            const zero_i: i32 = 0;
            for (0..n_layers) |li| {
                self.kv[li] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&self.kv[li], &shape5, 5, dt, s));
                self.sync[li] = mlx.mlx_array_new_data(&zero_i, &[_]c_int{1}, 1, .int32);
            }
            const ev = mlx.mlx_vector_array_new_data(&self.kv, n_layers);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            for (0..n_layers) |li| {
                kit.quicksilver_bridge.pinPersistentArray(self.kv[li]);
            }
            self.n_layers = n_layers;
            self.cap = want_cap;
            self.hkv = hkv;
            self.ring_cap = ring_cap;
            self.hd = hd;
            self.dt = dt;
            self.active_count = 0;
            self.write_epoch +%= 1;
            self.free_top = 0;
            var r: usize = want_cap;
            while (r > 0) {
                r -= 1;
                self.free_rows[self.free_top] = @intCast(r);
                self.free_top += 1;
            }
            return;
        }
        if (min_cap <= self.cap) return;

        // Grow capacity lazily (16 -> 32 -> 64 -> 128 -> 256).
        // Sync pending in-place writes first so slice_update reads committed pool buffers.
        const sv = mlx.mlx_vector_array_new_data(&self.sync, n_layers);
        defer _ = mlx.mlx_vector_array_free(sv);
        try mlx.check(mlx.mlx_eval(sv));

        const old_cap = self.cap;
        const new_cap = @min(max_pool_cap, std.math.ceilPowerOfTwo(usize, min_cap) catch max_pool_cap);
        const shape5 = [_]c_int{ @intCast(new_cap), 2, hkv, @intCast(ring_cap), hd };
        const st5 = [_]c_int{ 1, 1, 1, 1, 1 };
        var new_kvs: [max_pool_layers]Array = @splat(.{ .ctx = null });
        errdefer for (0..n_layers) |li| cmm.freeArr(&new_kvs[li]);
        const use_inplace_grow = (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) and mlx.hasSliceUpdateInplace();
        for (0..n_layers) |li| {
            var z = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(z);
            try mlx.check(mlx.mlx_zeros(&z, &shape5, 5, dt, s));
            if (use_inplace_grow) {
                try mlx.check(mlx.mlx_slice_update_inplace(
                    z,
                    self.kv[li],
                    &[_]c_int{ 0, 0, 0, 0, 0 },
                    5,
                    &[_]c_int{ @intCast(old_cap), 2, hkv, @intCast(ring_cap), hd },
                    5,
                    &st5,
                    5,
                    s,
                ));
                new_kvs[li] = z;
            } else {
                var upd = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(upd);
                try mlx.check(mlx.mlx_slice_update(
                    &upd,
                    z,
                    self.kv[li],
                    &[_]c_int{ 0, 0, 0, 0, 0 },
                    5,
                    &[_]c_int{ @intCast(old_cap), 2, hkv, @intCast(ring_cap), hd },
                    5,
                    &st5,
                    5,
                    s,
                ));
                _ = mlx.mlx_array_free(z);
                new_kvs[li] = upd;
            }
        }
        const ev = mlx.mlx_vector_array_new_data(&new_kvs, n_layers);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        for (0..n_layers) |li| {
            kit.quicksilver_bridge.unpinPersistentArray(self.kv[li]);
            cmm.freeArr(&self.kv[li]);
            self.kv[li] = new_kvs[li];
            kit.quicksilver_bridge.pinPersistentArray(self.kv[li]);
        }
        var r: usize = new_cap;
        while (r > old_cap) {
            r -= 1;
            self.free_rows[self.free_top] = @intCast(r);
            self.free_top += 1;
        }
        self.cap = new_cap;
        self.write_epoch +%= 1;
    }

    fn ensureSlotBound(self: *Dflash2GroupKvPool, st: *const Dflash2State, s: Stream) !usize {
        const key = slotKey(st);
        if (self.findSlot(key)) |row| {
            const ent = &self.slots[row];
            if (ent.state_gen == st.pool_gen and ent.ctx_len == st.ctx_len and ent.base_pos == st.base_pos) {
                return row;
            }
            self.tombstoneRow(row);
        }
        if (self.free_top == 0) {
            try self.ensureCapacity(self.n_layers, self.cap + 1, self.hkv, self.ring_cap, self.hd, self.dt, s);
        }
        self.free_top -= 1;
        const row: usize = self.free_rows[self.free_top];
        self.active_count += 1;
        errdefer {
            self.free_rows[self.free_top] = @intCast(row);
            self.free_top += 1;
            self.active_count -= 1;
        }

        if (st.ctx_len > 0 and st.cap > 0) {
            const copy_len = @min(st.ctx_len, self.ring_cap);
            const skip = st.ctx_len - copy_len;
            const src_head = (st.head + skip) % st.cap;
            for (0..self.n_layers) |li| {
                const lkv = &st.layers[li];
                if (lkv.ring_dep.ctx != null) {
                    try mlx.check(mlx.mlx_array_eval(lkv.ring_dep));
                }
                var cat_own: Array = .{ .ctx = null };
                defer cmm.freeArr(&cat_own);
                const src_kv: Array = if (lkv.kv_buf.ctx != null)
                    lkv.kv_buf
                else if (lkv.k_buf.ctx != null and lkv.v_buf.ctx != null) blk_cat: {
                    const pair = [_]Array{ lkv.k_buf, lkv.v_buf };
                    const vec = mlx.mlx_vector_array_new_data(&pair, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    cat_own = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&cat_own, vec, 0, s));
                    break :blk_cat cat_own;
                } else return error.MissingDflash2Capture;
                const next_sync = try dflashPoolImportRow(
                    src_kv,
                    self.kv[li],
                    self.sync[li],
                    row,
                    src_head,
                    copy_len,
                    st.cap,
                    self.ring_cap,
                    self.hkv,
                    self.hd,
                    s,
                );
                cmm.freeArr(&self.sync[li]);
                self.sync[li] = next_sync;
            }
            self.slots[row] = .{
                .slot_key = key,
                .state_gen = st.pool_gen,
                .active = true,
                .head = 0,
                .ctx_len = copy_len,
                .base_pos = st.base_pos + skip,
            };
            self.htInsert(key, row);
        } else {
            self.slots[row] = .{
                .slot_key = key,
                .state_gen = st.pool_gen,
                .active = true,
                .head = 0,
                .ctx_len = 0,
                .base_pos = st.base_pos,
            };
            self.htInsert(key, row);
        }
        self.write_epoch +%= 1;
        return row;
    }

    /// Export a pool-bound slot back to its solo `Dflash2State` (`LayerKv.kv_buf`) with full `DEP`
    /// ordering, and tombstone its pool row. Returns `true` if the slot was bound and exported.
    pub fn exportSlotIfBound(self: *Dflash2GroupKvPool, st: *Dflash2State, s: Stream) !bool {
        const key = slotKey(st);
        const row = self.findSlot(key) orelse return false;
        const ent = self.slots[row];
        if (ent.state_gen != st.pool_gen) {
            self.tombstoneRow(row);
            return false;
        }
        if (ent.ctx_len == 0) {
            self.tombstoneRow(row);
            return true;
        }
        if (st.layers.len != self.n_layers) {
            self.tombstoneRow(row);
            return error.InvalidDflash2Batch;
        }
        var exported: [max_pool_layers]Array = @splat(.{ .ctx = null });
        errdefer for (0..self.n_layers) |li| cmm.freeArr(&exported[li]);
        for (0..self.n_layers) |li| {
            exported[li] = try dflashPoolExportRow(
                self.kv[li],
                self.sync[li],
                row,
                ent.head,
                ent.ctx_len,
                self.ring_cap,
                self.hkv,
                self.hd,
                self.dt,
                s,
            );
        }
        // Synchronously evaluate exported buffers before tombstoning `row`, ensuring every
        // `dflashPoolExportRow` kernel finishes reading `self.kv[li][row]` before `row` is
        // returned to `self.free_rows` and potentially overwritten.
        const ev_v = mlx.mlx_vector_array_new_data(&exported, self.n_layers);
        defer _ = mlx.mlx_vector_array_free(ev_v);
        try mlx.check(mlx.mlx_eval(ev_v));
        for (0..self.n_layers) |li| {
            st.layers[li].reset();
            st.layers[li].kv_buf = exported[li];
        }
        st.cap = self.ring_cap;
        st.head = 0;
        st.ctx_len = ent.ctx_len;
        st.base_pos = ent.base_pos;
        st.pool_gen +%= 1;
        st.epoch +%= 1;
        self.tombstoneRow(row);
        return true;
    }
};

/// 1-dispatch batched GQA attention across ALL `1..64` lanes reading directly from `pool_kv`
/// with explicit `DEP = pool_sync` barrier/fence ordering and caller-provided `meta_arr`.
fn dflashAttnBatchPoolWithMetaArr(
    q: Array, // [B, HQ, Q_LEN, D]
    kb: Array, // [B, HKV, Q_LEN, D]
    vb: Array, // [B, HKV, Q_LEN, D]
    pool_kv: Array, // [CAP, 2, HKV, RING_CAP, D]
    pool_sync: Array, // [1] int32
    meta_arr: Array, // [max(2, B), 6] int32
    splits: c_int,
    is_causal: bool,
    use_nax: bool,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (splits <= 0 or pool_kv.ctx == null or pool_sync.ctx == null or meta_arr.ctx == null) return error.InvalidDflash2Batch;
    const dt = mlx.mlx_array_dtype(q);
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(kb);
    if (qsh.len != 4 or ksh.len != 4 or qsh[0] != ksh[0] or qsh[0] <= 0 or qsh[0] > @as(c_int, @intCast(max_dflash_batch))) {
        return error.InvalidDflash2Batch;
    }
    const b_c = qsh[0];
    const msh = mlx.getShape(meta_arr);
    if (msh.len != 2 or msh[0] < b_c or msh[1] != 6 or mlx.mlx_array_dtype(meta_arr) != .int32) {
        return error.InvalidDflash2Batch;
    }
    const hq = qsh[1];
    const q_len = qsh[2];
    const d_dim = qsh[3];
    const hkv = ksh[1];
    if (d_dim <= 0 or @rem(d_dim, 8) != 0 or hkv <= 0 or @rem(hq, hkv) != 0 or @divExact(hq, hkv) > 8) return error.FusedAttnUnsupported;
    if (!use_nax and q_len > 8) return error.FusedAttnUnsupported;
    if (use_nax and (!tnx.nax() or dt != .bfloat16 or d_dim != 128 or q_len > 16)) return error.NaxAttnUnsupported;

    const kcs = try getDflashAttnPoolKernelsAndCfgs(.{
        .dt = dt,
        .d = d_dim,
        .hq = hq,
        .hkv = hkv,
        .batch = b_c,
        .q_len = q_len,
        .is_causal = if (is_causal) 1 else 0,
        .splits = splits,
        .use_nax = use_nax,
    });

    const p_ins = [_]Array{ q, kb, vb, meta_arr, pool_kv, pool_sync };
    const p_vec = mlx.mlx_vector_array_new_data(&p_ins, p_ins.len);
    defer _ = mlx.mlx_vector_array_free(p_vec);
    var p_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_outs, kcs.pkern, p_vec, kcs.pcfg, s));

    if (splits == 1) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, p_outs, 0));
        return out;
    }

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
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_outs, kcs.mkern.?, m_vec, kcs.mcfg.?, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, m_outs, 0));
    return out;
}

/// 1-dispatch batched GQA attention across ALL `1..64` lanes reading directly from `pool.kv[layer_idx]`
/// with explicit `DEP = pool.sync[layer_idx]` barrier/fence ordering (5 dispatches total for B=64!).
fn dflashAttnBatchPoolImpl(
    q: Array, // [B, HQ, Q_LEN, D]
    kb: Array, // [B, HKV, Q_LEN, D]
    vb: Array, // [B, HKV, Q_LEN, D]
    pool: *const Dflash2GroupKvPool,
    layer_idx: usize,
    row_map: []const i32,
    pool_heads: []const usize,
    skips: []const usize,
    eff_ctx_lens: []const usize,
    window: u32,
    is_causal: bool,
    use_nax: bool,
    splits_b_override: ?c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const b_cnt = row_map.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or pool_heads.len != b_cnt or skips.len != b_cnt or eff_ctx_lens.len != b_cnt) {
        return error.InvalidDflash2Batch;
    }
    if (layer_idx >= pool.n_layers or pool.kv[layer_idx].ctx == null or pool.sync[layer_idx].ctx == null) {
        return error.InvalidDflash2Batch;
    }
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(kb);
    if (qsh.len != 4 or ksh.len != 4 or qsh[0] != @as(c_int, @intCast(b_cnt)) or ksh[0] != @as(c_int, @intCast(b_cnt))) {
        return error.InvalidDflash2Batch;
    }
    const q_len = qsh[2];
    const hkv = ksh[1];

    var max_ctx_len: usize = 0;
    for (0..b_cnt) |bi| {
        if (eff_ctx_lens[bi] > max_ctx_len) max_ctx_len = eff_ctx_lens[bi];
    }

    const b_c: c_int = @intCast(b_cnt);
    const total_keys: c_int = @as(c_int, @intCast(max_ctx_len)) + q_len;
    const splits_b: c_int = if (splits_b_override) |sb|
        sb
    else if (b_cnt > 16 or batchSplitsFixEnabled())
        (if (b_cnt > 1) b_c else 1)
    else
        1;
    const sk = computeSplitsAndKpsForBatch(total_keys, hkv, splits_b, attnSplitsCfg());

    var meta_vals: [max_dflash_batch * 6]i32 = @splat(0);
    const ring_cap = pool.ring_cap;
    const ring_cap_i: i32 = @intCast(ring_cap);
    for (0..b_cnt) |bi| {
        const has_c = eff_ctx_lens[bi] > 0 and row_map[bi] >= 0;
        if (has_c) {
            const cs: usize = (pool_heads[bi] + skips[bi]) % ring_cap;
            meta_vals[bi * 6 + 0] = @intCast(cs);
            meta_vals[bi * 6 + 1] = @intCast(eff_ctx_lens[bi]);
            meta_vals[bi * 6 + 2] = ring_cap_i;
            meta_vals[bi * 6 + 3] = @intCast(sk.kps);
            meta_vals[bi * 6 + 4] = @intCast(window);
            meta_vals[bi * 6 + 5] = row_map[bi];
        } else {
            meta_vals[bi * 6 + 0] = 0;
            meta_vals[bi * 6 + 1] = 0;
            meta_vals[bi * 6 + 2] = ring_cap_i;
            meta_vals[bi * 6 + 3] = @intCast(sk.kps);
            meta_vals[bi * 6 + 4] = @intCast(window);
            meta_vals[bi * 6 + 5] = 0;
        }
    }
    const meta_rows: c_int = @max(@as(c_int, 2), b_c);
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{ meta_rows, 6 }, 2, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    return dflashAttnBatchPoolWithMetaArr(
        q,
        kb,
        vb,
        pool.kv[layer_idx],
        pool.sync[layer_idx],
        meta_arr,
        sk.splits,
        is_causal,
        use_nax,
        s,
    );
}

const AttnMetaAndSplits = struct {
    meta_arr: Array,
    kps: c_int,
    splits: c_int,
};

const AttnSplitsKps = struct {
    kps: c_int,
    splits: c_int,
};

fn computeSplitsAndKpsForBatch(
    total_keys: c_int,
    hkv: c_int,
    b_cnt: c_int,
    splits_cfg: c_int,
) AttnSplitsKps {
    const eff_groups: c_int = @max(@as(c_int, 1), b_cnt * hkv);
    const want: c_int = if (splits_cfg > 0)
        @as(c_int, @min(splits_cfg, @as(c_int, @max(@as(c_int, 1), @divTrunc(total_keys + 31, 32)))))
    else
        @max(@as(c_int, 1), @divTrunc(@as(c_int, 128) + eff_groups - 1, eff_groups));
    const kps: c_int = @as(c_int, @max(@as(c_int, 32), @divTrunc(@divTrunc(total_keys + want - 1, want) + 15, 16) * 16));
    const splits: c_int = @as(c_int, @max(@as(c_int, 1), @divTrunc(total_keys + kps - 1, kps)));
    return .{ .kps = kps, .splits = splits };
}

fn computeSplitsAndKps(
    total_keys: c_int,
    hkv: c_int,
    splits_cfg: c_int,
) AttnSplitsKps {
    return computeSplitsAndKpsForBatch(total_keys, hkv, 1, splits_cfg);
}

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
    const sk = computeSplitsAndKps(total_keys, hkv, splits_cfg);
    const meta_vals = [_]i32{
        @intCast(ctx_start),
        @intCast(ctx_len),
        @intCast(cap),
        @intCast(sk.kps),
        @intCast(window),
    };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{5}, 1, .int32);
    return .{ .meta_arr = meta_arr, .kps = sk.kps, .splits = sk.splits };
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
    return dflashAttnWithMetaSplitsDep(q, kb, vb, k_ctx, v_ctx, meta_arr, splits, is_causal, use_nax, null, s);
}

fn dflashAttnWithMetaSplitsDep(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    meta_arr: Array,
    splits: c_int,
    is_causal: bool,
    use_nax: bool,
    dep_opt: ?Array,
    s: Stream,
) !Array {
    return dflashAttnWithMetaSplitsDepMode(q, kb, vb, k_ctx, v_ctx, meta_arr, splits, if (is_causal) 1 else 0, use_nax, dep_opt, s);
}

fn dflashAttnWithMetaSplitsDepMode(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    meta_arr: Array,
    splits: c_int,
    mask_mode: c_int, // 0=bidir, 1=causal, >=2=block-causal prefix_len
    use_nax: bool,
    dep_opt: ?Array,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (splits <= 0) return error.FusedAttnUnsupported;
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

    const dep_arr_opt: ?Array = if (dep_opt) |d_a| (if (d_a.ctx != null) d_a else null) else null;
    const kcs = try getDflashAttnKernelsAndCfgs(.{
        .dt = dt,
        .d = d_dim,
        .hq = hq,
        .hkv = hkv,
        .b = b_len,
        .is_causal = mask_mode,
        .splits = splits,
        .use_nax = use_nax,
    }, dep_arr_opt != null);

    var p_ins7: [7]Array = undefined;
    p_ins7[0] = q;
    p_ins7[1] = kb;
    p_ins7[2] = vb;
    p_ins7[3] = k_ctx;
    p_ins7[4] = v_ctx;
    p_ins7[5] = meta_arr;
    var p_n: usize = 6;
    if (dep_arr_opt) |dep_a| {
        p_ins7[6] = dep_a;
        p_n = 7;
    }
    const p_vec = mlx.mlx_vector_array_new_data(&p_ins7, p_n);
    defer _ = mlx.mlx_vector_array_free(p_vec);
    var p_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_outs, kcs.pkern, p_vec, kcs.pcfg, s));

    if (splits == 1) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, p_outs, 0));
        return out;
    }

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
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_outs, kcs.mkern.?, m_vec, kcs.mcfg.?, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, m_outs, 0));
    return out;
}

/// Grid.z-batched fused GQA attention across `states[0..B]`, outputting `[1, B * Q_LEN, HQ * D]`.
/// Uses `SINGLE_PASS=1` when `splits == 1` to skip intermediate f32 `part`/`ml` buffers and merge launch.
pub fn dflashAttnBatchWithMeta(
    q: Array, // [B, HQ, Q_LEN, D]
    kb: Array, // [B, HKV, Q_LEN, D]
    vb: Array, // [B, HKV, Q_LEN, D]
    states: []const *const Dflash2State,
    layer_idx: usize,
    skips: []const usize,
    eff_ctx_lens: []const usize,
    window: u32,
    is_causal: bool,
    use_nax: bool,
    s: Stream,
) !Array {
    return dflashAttnBatchWithMetaImpl(
        q,
        kb,
        vb,
        states,
        layer_idx,
        skips,
        eff_ctx_lens,
        window,
        is_causal,
        use_nax,
        null,
        s,
    );
}

fn dflashAttnBatchWithMetaImpl(
    q: Array, // [B, HQ, Q_LEN, D]
    kb: Array, // [B, HKV, Q_LEN, D]
    vb: Array, // [B, HKV, Q_LEN, D]
    states: []const *const Dflash2State,
    layer_idx: usize,
    skips: []const usize,
    eff_ctx_lens: []const usize,
    window: u32,
    is_causal: bool,
    use_nax: bool,
    splits_b_override: ?c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const b_cnt = states.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or skips.len != b_cnt or eff_ctx_lens.len != b_cnt) return error.InvalidDflash2Batch;
    const dt = mlx.mlx_array_dtype(q);
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(kb);
    if (qsh.len != 4 or ksh.len != 4 or qsh[0] != @as(c_int, @intCast(b_cnt)) or ksh[0] != @as(c_int, @intCast(b_cnt))) {
        return error.InvalidDflash2Batch;
    }
    const hq = qsh[1];
    const q_len = qsh[2];
    const d_dim = qsh[3];
    const hkv = ksh[1];
    if (b_cnt > 16) {
        const chunk_splits_b: c_int = @min(@as(c_int, @intCast(b_cnt)), @as(c_int, 16));
        var out_chunks: [(max_dflash_batch + 15) / 16]Array = @splat(.{ .ctx = null });
        var n_chunks: usize = 0;
        defer for (0..n_chunks) |ci| cmm.freeArr(&out_chunks[ci]);
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        var c_start: usize = 0;
        while (c_start < b_cnt) : (c_start += 16) {
            const c_end = @min(c_start + 16, b_cnt);
            const b0: c_int = @intCast(c_start);
            const b1: c_int = @intCast(c_end);

            var q_sub = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sub);
            try mlx.check(mlx.mlx_slice(&q_sub, q, &[_]c_int{ b0, 0, 0, 0 }, 4, &[_]c_int{ b1, hq, q_len, d_dim }, 4, &st4, 4, s));

            var kb_sub = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kb_sub);
            try mlx.check(mlx.mlx_slice(&kb_sub, kb, &[_]c_int{ b0, 0, 0, 0 }, 4, &[_]c_int{ b1, hkv, q_len, d_dim }, 4, &st4, 4, s));

            var vb_sub = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vb_sub);
            try mlx.check(mlx.mlx_slice(&vb_sub, vb, &[_]c_int{ b0, 0, 0, 0 }, 4, &[_]c_int{ b1, hkv, q_len, d_dim }, 4, &st4, 4, s));

            out_chunks[n_chunks] = try dflashAttnBatchWithMetaImpl(
                q_sub,
                kb_sub,
                vb_sub,
                states[c_start..c_end],
                layer_idx,
                skips[c_start..c_end],
                eff_ctx_lens[c_start..c_end],
                window,
                is_causal,
                use_nax,
                chunk_splits_b,
                s,
            );
            n_chunks += 1;
        }
        const ov = mlx.mlx_vector_array_new_data(&out_chunks, n_chunks);
        defer _ = mlx.mlx_vector_array_free(ov);
        var cat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, ov, 1, s));
        return cat;
    }
    if (d_dim <= 0 or @rem(d_dim, 8) != 0 or hkv <= 0 or @rem(hq, hkv) != 0 or @divExact(hq, hkv) > 8) return error.FusedAttnUnsupported;
    if (!use_nax and q_len > 8) return error.FusedAttnUnsupported;
    if (use_nax and (!tnx.nax() or dt != .bfloat16 or d_dim != 128 or q_len > 16)) return error.NaxAttnUnsupported;

    var max_ctx_len: usize = 0;
    for (0..b_cnt) |bi| {
        const lkv = &states[bi].layers[layer_idx];
        const has_c = eff_ctx_lens[bi] > 0 and (lkv.kv_buf.ctx != null or lkv.k_buf.ctx != null);
        if (has_c and eff_ctx_lens[bi] > max_ctx_len) max_ctx_len = eff_ctx_lens[bi];
    }

    const b_c: c_int = @intCast(b_cnt);
    const total_keys: c_int = @as(c_int, @intCast(max_ctx_len)) + q_len;
    const splits_b: c_int = if (batchSplitsFixEnabled())
        (if (splits_b_override) |sb| sb else if (b_cnt > 1) b_c else 1)
    else
        1;
    const sk = computeSplitsAndKpsForBatch(total_keys, hkv, splits_b, attnSplitsCfg());

    var meta_vals: [16 * 5]i32 = @splat(0);
    var kv_arrs: [16]Array = undefined;
    var fallback_kvs: [16]Array = @splat(.{ .ctx = null });
    defer for (0..b_cnt) |bi| cmm.freeArr(&fallback_kvs[bi]);

    for (0..16) |bi| {
        if (bi < b_cnt) {
            const st = states[bi];
            const lkv = &st.layers[layer_idx];
            const has_c = eff_ctx_lens[bi] > 0 and (lkv.kv_buf.ctx != null or lkv.k_buf.ctx != null);
            if (has_c) {
                if (lkv.ring_dep.ctx != null) {
                    try mlx.check(mlx.mlx_array_eval(lkv.ring_dep));
                }
                const cs: usize = (st.head + skips[bi]) % st.cap;
                meta_vals[bi * 5 + 0] = @intCast(cs);
                meta_vals[bi * 5 + 1] = @intCast(eff_ctx_lens[bi]);
                meta_vals[bi * 5 + 2] = @intCast(st.cap);
                meta_vals[bi * 5 + 3] = @intCast(sk.kps);
                meta_vals[bi * 5 + 4] = @intCast(window);
                if (lkv.kv_buf.ctx != null) {
                    kv_arrs[bi] = lkv.kv_buf;
                } else {
                    const kv_pair = [_]Array{ lkv.k_buf, lkv.v_buf };
                    const vec_kv = mlx.mlx_vector_array_new_data(&kv_pair, 2);
                    defer _ = mlx.mlx_vector_array_free(vec_kv);
                    var cat_kv = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cat_kv);
                    try mlx.check(mlx.mlx_concatenate_axis(&cat_kv, vec_kv, 0, s));
                    fallback_kvs[bi] = cat_kv;
                    kv_arrs[bi] = cat_kv;
                }
                continue;
            }
        }
        meta_vals[bi * 5 + 0] = 0;
        meta_vals[bi * 5 + 1] = 0;
        meta_vals[bi * 5 + 2] = 1;
        meta_vals[bi * 5 + 3] = @intCast(sk.kps);
        meta_vals[bi * 5 + 4] = @intCast(window);
        kv_arrs[bi] = kb;
    }

    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{ b_c, 5 }, 2, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    const kcs = try getDflashAttnBatchKernelsAndCfgs(.{
        .dt = dt,
        .d = d_dim,
        .hq = hq,
        .hkv = hkv,
        .batch = b_c,
        .q_len = q_len,
        .is_causal = if (is_causal) 1 else 0,
        .splits = sk.splits,
        .use_nax = use_nax,
    });

    const p_ins = [_]Array{
        q,           kb,          vb,          meta_arr,
        kv_arrs[0],  kv_arrs[1],  kv_arrs[2],  kv_arrs[3],
        kv_arrs[4],  kv_arrs[5],  kv_arrs[6],  kv_arrs[7],
        kv_arrs[8],  kv_arrs[9],  kv_arrs[10], kv_arrs[11],
        kv_arrs[12], kv_arrs[13], kv_arrs[14], kv_arrs[15],
    };
    const p_vec = mlx.mlx_vector_array_new_data(&p_ins, p_ins.len);
    defer _ = mlx.mlx_vector_array_free(p_vec);
    var p_outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(p_outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&p_outs, kcs.pkern, p_vec, kcs.pcfg, s));

    if (sk.splits == 1) {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, p_outs, 0));
        return out;
    }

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
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_outs, kcs.mkern.?, m_vec, kcs.mcfg.?, s));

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
    return dflashAttnImplDep(q, kb, vb, k_ctx, v_ctx, ctx_start, ctx_len, window, is_causal, use_nax, splits_override, null, s);
}

fn dflashAttnImplDep(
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
    dep_opt: ?Array,
    s: Stream,
) !Array {
    return dflashAttnImplDepMode(q, kb, vb, k_ctx, v_ctx, ctx_start, ctx_len, window, if (is_causal) 1 else 0, use_nax, splits_override, dep_opt, s);
}

fn dflashAttnImplDepMode(
    q: Array, // [1, HQ, B, D]
    kb: Array, // [1, HKV, B, D]
    vb: Array, // [1, HKV, B, D]
    k_ctx: Array, // [1, HKV, CAP, D]
    v_ctx: Array, // [1, HKV, CAP, D]
    ctx_start: usize,
    ctx_len: usize,
    window: u32,
    mask_mode: c_int,
    use_nax: bool,
    splits_override: ?c_int,
    dep_opt: ?Array,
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

    const ms = computeAttnSplitsAndMeta(ctx_start, ctx_len, cap, b_len, hkv, window, splits_override orelse attnSplitsCfg());
    defer _ = mlx.mlx_array_free(ms.meta_arr);
    return dflashAttnWithMetaSplitsDepMode(q, kb, vb, k_ctx, v_ctx, ms.meta_arr, ms.splits, mask_mode, use_nax, dep_opt, s);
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
    \\const int M = hp_shape[1];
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

const DFLASH_GREEDY_SELECT_BATCH_SOURCE: [*:0]const u8 =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid / 32;
    \\const uint lane = tid % 32;
    \\const int bi = int(threadgroup_position_in_grid.y);
    \\const int M = cands_shape[1];
    \\threadgroup float scores[64];
    \\threadgroup int chosen_tok;
    \\if (tid == 0) chosen_tok = anchors[bi];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const size_t cand_base = size_t(bi) * size_t(M) * size_t(K);
    \\const size_t hp_base = size_t(bi) * size_t(M) * size_t(R);
    \\const size_t pick_base = size_t(bi) * size_t(M);
    \\for (int t = 0; t < M; ++t) {
    \\  const int prev_tok = chosen_tok;
    \\  const device T* p_row = pred + size_t(prev_tok) * R;
    \\  const device T* h_row = hp + hp_base + size_t(t) * R;
    \\  for (int j = int(sg); j < K; j += 8) {
    \\    const int cand_tok = cands[cand_base + size_t(t) * K + j];
    \\    const device T* s_row = succ + size_t(cand_tok) * R;
    \\    float acc = 0.0f;
    \\    for (int r = int(lane); r < R; r += 32) {
    \\      const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    \\      acc += ph * float(s_row[r]);
    \\    }
    \\    const float edge = simd_sum(acc);
    \\    if (lane == 0) {
    \\      scores[j] = unary[cand_base + size_t(t) * K + j] + edge;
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
    \\    chosen_tok = cands[cand_base + size_t(t) * K + best_j];
    \\    picks[pick_base + size_t(t)] = chosen_tok;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

const GreedySelBatchCfgKey = struct {
    dt: mlx.mlx_dtype,
    batch: c_int,
    m: c_int,
    k: c_int,
    r: c_int,
};

var g_greedy_sel_batch_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_greedy_sel_batch_cfgs: std.AutoHashMapUnmanaged(GreedySelBatchCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getGreedySelBatchKernelAndCfg(
    key: GreedySelBatchCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_greedy_sel_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_greedy_sel_mu);

    const kern = g_greedy_sel_batch_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred", "succ", "anchors" };
        const outs = [_][*:0]const u8{"picks"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_greedy_select_batch", iv, ov, DFLASH_GREEDY_SELECT_BATCH_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_greedy_sel_batch_kern = k;
        break :blk_k k;
    };

    const cfg = g_greedy_sel_batch_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.batch, key.m }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.batch, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "R", key.r));
        try g_greedy_sel_batch_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn greedySelectFusedBatchArr(
    cands_all: Array, // [B * m, k] or [1, B * m, k] int32
    unary_all: Array, // [B * m, k] or [1, B * m, k] float32
    hp_all: Array, // [1, B * m, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    aid_arr: Array, // [B] int32
    b_cnt: usize,
    m: usize,
    k: usize,
    s: Stream,
) !Array {
    if (b_cnt == 0 or b_cnt > max_dflash_batch or m == 0 or k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;
    const hp_cast = try toDtypeLike(hp_all, pred_codebook, s);
    defer _ = mlx.mlx_array_free(hp_cast);
    const succ_cast = try toDtypeLike(succ_codebook, pred_codebook, s);
    defer _ = mlx.mlx_array_free(succ_cast);
    const flat_len: c_int = @intCast(b_cnt * m * k);
    var cands_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_3d);
    try mlx.check(mlx.mlx_reshape(&cands_3d, cands_all, &[_]c_int{ @intCast(b_cnt), @intCast(m), @intCast(k) }, 3, s));
    var unary_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary_flat);
    try mlx.check(mlx.mlx_reshape(&unary_flat, unary_all, &[_]c_int{flat_len}, 1, s));

    const rank = mlx.getShape(hp_cast)[2];
    const dt = mlx.mlx_array_dtype(pred_codebook);
    const kc = try getGreedySelBatchKernelAndCfg(.{
        .dt = dt,
        .batch = @intCast(b_cnt),
        .m = @intCast(m),
        .k = @intCast(k),
        .r = rank,
    });
    const ins = [_]Array{ cands_3d, unary_flat, hp_cast, pred_codebook, succ_cast, aid_arr };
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

pub fn greedySelectFusedBatch(
    cands_all: Array, // [B * m, k] or [1, B * m, k] int32
    unary_all: Array, // [B * m, k] or [1, B * m, k] float32
    hp_all: Array, // [1, B * m, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_ids: []const u32,
    m: usize,
    k: usize,
    s: Stream,
) !Array {
    const b_cnt = anchor_ids.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or m == 0 or k == 0 or k > 64) return error.InvalidDflash2SelectorTopK;
    var aids_i32: [max_dflash_batch]i32 = @splat(0);
    for (0..b_cnt) |bi| aids_i32[bi] = @intCast(anchor_ids[bi]);
    const aid_arr = mlx.mlx_array_new_data(&aids_i32, &[_]c_int{@intCast(b_cnt)}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);
    return greedySelectFusedBatchArr(cands_all, unary_all, hp_all, pred_codebook, succ_codebook, aid_arr, b_cnt, m, k, s);
}

// Live GPU margin fork selector for Splash Tree Stage B (fixed-stride W=4, M=3 draft tokens).
// At t=0 finds distinct top-3 candidates (c1, c2, c3) + softmax probs (p1_0, p2_0, p3_0);
// at t=1 (from c1) finds (c1_2, p_12); at t=2 (from c1_2) finds (c1_3, p_123);
// selects mode in {0=LINEAR, 1=FORK2, 2=FORK3} via closed-form EV and emits
// (picks [B, 3] i32, modes [B] i32, anc_all [B * 4] u32, pos_all [B * 4] i32) in 1 dispatch.
const DFLASH_GREEDY_SELECT_FORK_BATCH_SOURCE: [*:0]const u8 =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid / 32;
    \\const uint lane = tid % 32;
    \\const int bi = int(threadgroup_position_in_grid.y);
    \\constexpr int M = 3;
    \\threadgroup float scores[64];
    \\threadgroup int prev_tok_tg;
    \\threadgroup int c1_tok;
    \\threadgroup int c2_tok;
    \\threadgroup int c3_tok;
    \\threadgroup int c12_tok;
    \\threadgroup int c13_tok;
    \\threadgroup int has_c2;
    \\threadgroup int has_c3;
    \\threadgroup float p1_0;
    \\threadgroup float p2_0;
    \\threadgroup float p3_0;
    \\threadgroup float p_12;
    \\threadgroup float p_123;
    \\if (tid == 0) prev_tok_tg = anchors[bi];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const size_t cand_base = size_t(bi) * size_t(M) * size_t(K);
    \\const size_t hp_base = size_t(bi) * size_t(M) * size_t(R);
    \\const size_t pick_base = size_t(bi) * size_t(M);
    \\for (int t = 0; t < M; ++t) {
    \\  const int prev_tok = prev_tok_tg;
    \\  const device T* p_row = pred + size_t(prev_tok) * R;
    \\  const device T* h_row = hp + hp_base + size_t(t) * R;
    \\  for (int j = int(sg); j < K; j += 8) {
    \\    const int cand_tok = cands[cand_base + size_t(t) * K + j];
    \\    const device T* s_row = succ + size_t(cand_tok) * R;
    \\    float acc = 0.0f;
    \\    for (int r = int(lane); r < R; r += 32) {
    \\      const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    \\      acc += ph * float(s_row[r]);
    \\    }
    \\    const float edge = simd_sum(acc);
    \\    if (lane == 0) {
    \\      scores[j] = unary[cand_base + size_t(t) * K + j] + edge;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid == 0) {
    \\    if (t == 0) {
    \\      int best1_j = 0;
    \\      float best1_sc = -INFINITY;
    \\      for (int j = 0; j < K; ++j) {
    \\        const float sc = scores[j];
    \\        if (metal::isfinite(sc) && sc > best1_sc) {
    \\          best1_sc = sc;
    \\          best1_j = j;
    \\        }
    \\      }
    \\      const int c1 = cands[cand_base + size_t(best1_j)];
    \\      int best2_j = -1;
    \\      float best2_sc = -INFINITY;
    \\      for (int j = 0; j < K; ++j) {
    \\        const int tok = cands[cand_base + size_t(j)];
    \\        if (tok == c1) continue;
    \\        const float sc = scores[j];
    \\        if (metal::isfinite(sc) && sc > best2_sc) {
    \\          best2_sc = sc;
    \\          best2_j = j;
    \\        }
    \\      }
    \\      const int c2 = (best2_j >= 0) ? cands[cand_base + size_t(best2_j)] : c1;
    \\      int best3_j = -1;
    \\      float best3_sc = -INFINITY;
    \\      if (best2_j >= 0) {
    \\        for (int j = 0; j < K; ++j) {
    \\          const int tok = cands[cand_base + size_t(j)];
    \\          if (tok == c1 || tok == c2) continue;
    \\          const float sc = scores[j];
    \\          if (metal::isfinite(sc) && sc > best3_sc) {
    \\            best3_sc = sc;
    \\            best3_j = j;
    \\          }
    \\        }
    \\      }
    \\      const int c3 = (best3_j >= 0) ? cands[cand_base + size_t(best3_j)] : c1;
    \\      float sum_exp = 0.0f;
    \\      if (metal::isfinite(best1_sc)) {
    \\        for (int j = 0; j < K; ++j) {
    \\          const float sc = scores[j];
    \\          if (metal::isfinite(sc)) sum_exp += metal::exp(sc - best1_sc);
    \\        }
    \\      }
    \\      const float inv_z = (sum_exp > 0.0f && metal::isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;
    \\      p1_0 = metal::isfinite(best1_sc) ? inv_z : 0.0f;
    \\      p2_0 = (best2_j >= 0 && metal::isfinite(best1_sc) && metal::isfinite(best2_sc)) ? (metal::exp(best2_sc - best1_sc) * inv_z) : 0.0f;
    \\      p3_0 = (best3_j >= 0 && metal::isfinite(best1_sc) && metal::isfinite(best3_sc)) ? (metal::exp(best3_sc - best1_sc) * inv_z) : 0.0f;
    \\      c1_tok = c1;
    \\      c2_tok = c2;
    \\      c3_tok = c3;
    \\      has_c2 = (best2_j >= 0) ? 1 : 0;
    \\      has_c3 = (best3_j >= 0) ? 1 : 0;
    \\      prev_tok_tg = c1;
    \\    } else {
    \\      int best_j = 0;
    \\      float best_sc = -INFINITY;
    \\      for (int j = 0; j < K; ++j) {
    \\        const float sc = scores[j];
    \\        if (metal::isfinite(sc) && sc > best_sc) {
    \\          best_sc = sc;
    \\          best_j = j;
    \\        }
    \\      }
    \\      float sum_exp = 0.0f;
    \\      if (metal::isfinite(best_sc)) {
    \\        for (int j = 0; j < K; ++j) {
    \\          const float sc = scores[j];
    \\          if (metal::isfinite(sc)) sum_exp += metal::exp(sc - best_sc);
    \\        }
    \\      }
    \\      const float prob = (sum_exp > 0.0f && metal::isfinite(sum_exp) && metal::isfinite(best_sc)) ? (1.0f / sum_exp) : 0.0f;
    \\      const int tok = cands[cand_base + size_t(t) * K + size_t(best_j)];
    \\      if (t == 1) {
    \\        c12_tok = tok;
    \\        p_12 = prob;
    \\        prev_tok_tg = tok;
    \\      } else {
    \\        c13_tok = tok;
    \\        p_123 = prob;
    \\      }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if (tid == 0) {
    \\  const int af = allow_fork[bi];
    \\  const float eps = eps_in[0];
    \\  int mode = 0;
    \\  if (af == 1) {
    \\    if (has_c3 != 0) {
    \\      mode = 2;
    \\    } else if (has_c2 != 0) {
    \\      mode = 1;
    \\    }
    \\  } else if (af >= 2) {
    \\    const float e_lin = p1_0 + p1_0 * p_12 + p1_0 * p_12 * p_123;
    \\    const float e_f2 = p1_0 + p1_0 * p_12 + p2_0;
    \\    const float e_f3 = p1_0 + p2_0 + p3_0;
    \\    float best_ev = e_lin;
    \\    if (has_c2 != 0 && (af <= 2 || e_f2 > e_lin + eps)) {
    \\      mode = 1;
    \\      best_ev = e_f2;
    \\    }
    \\    if (has_c3 != 0 && e_f3 > best_ev + eps) {
    \\      mode = 2;
    \\    }
    \\  }
    \\  modes[bi] = mode;
    \\  picks[pick_base + 0] = c1_tok;
    \\  picks[pick_base + 1] = (mode == 2) ? c2_tok : c12_tok;
    \\  picks[pick_base + 2] = (mode == 0) ? c13_tok : ((mode == 1) ? c2_tok : c3_tok);
    \\  const size_t row4 = size_t(bi) * 4u;
    \\  anc_all[row4 + 0] = 1u;
    \\  anc_all[row4 + 1] = 3u;
    \\  anc_all[row4 + 2] = (mode == 2) ? 5u : 7u;
    \\  anc_all[row4 + 3] = (mode == 0) ? 15u : 9u;
    \\  const int off = offsets[bi];
    \\  pos_all[row4 + 0] = off;
    \\  pos_all[row4 + 1] = off + 1;
    \\  pos_all[row4 + 2] = off + ((mode == 2) ? 1 : 2);
    \\  pos_all[row4 + 3] = off + ((mode == 0) ? 3 : 1);
    \\}
;

const GreedySelForkBatchCfgKey = struct {
    dt: mlx.mlx_dtype,
    batch: c_int,
    k: c_int,
    r: c_int,
};

var g_greedy_sel_fork_batch_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_greedy_sel_fork_batch_cfgs: std.AutoHashMapUnmanaged(GreedySelForkBatchCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getGreedySelForkBatchKernelAndCfg(
    key: GreedySelForkBatchCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_greedy_sel_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_greedy_sel_mu);

    const kern = g_greedy_sel_fork_batch_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred", "succ", "anchors", "offsets", "allow_fork", "eps_in" };
        const outs = [_][*:0]const u8{ "picks", "modes", "anc_all", "pos_all" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_greedy_select_fork_batch", iv, ov, DFLASH_GREEDY_SELECT_FORK_BATCH_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_greedy_sel_fork_batch_kern = k;
        break :blk_k k;
    };

    const cfg = g_greedy_sel_fork_batch_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.batch, 3 }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.batch}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.batch * 4}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.batch * 4}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.batch, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "R", key.r));
        try g_greedy_sel_fork_batch_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub const GreedySelectForkOut = struct {
    picks: Array = .{ .ctx = null },
    modes: Array = .{ .ctx = null },
    anc_all: Array = .{ .ctx = null },
    pos_all: Array = .{ .ctx = null },

    pub fn deinit(self: *GreedySelectForkOut) void {
        cmm.freeArr(&self.picks);
        cmm.freeArr(&self.modes);
        cmm.freeArr(&self.anc_all);
        cmm.freeArr(&self.pos_all);
    }
};

fn greedySelectForkFusedBatchArr(
    cands_all: Array, // [B * 3, k] or [1, B * 3, k] int32
    unary_all: Array, // [B * 3, k] or [1, B * 3, k] float32
    hp_all: Array, // [1, B * 3, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    aid_arr: Array, // [B] int32
    off_arr: Array, // [B] int32
    af_arr: Array, // [B] int32
    eps_arr: Array, // [1] float32
    b_cnt: usize,
    k: usize,
    s: Stream,
) !GreedySelectForkOut {
    if (b_cnt == 0 or b_cnt > max_dflash_batch or k == 0 or k > 64) {
        return error.InvalidDflash2SelectorTopK;
    }
    const hp_cast = try toDtypeLike(hp_all, pred_codebook, s);
    defer _ = mlx.mlx_array_free(hp_cast);
    const succ_cast = try toDtypeLike(succ_codebook, pred_codebook, s);
    defer _ = mlx.mlx_array_free(succ_cast);
    const b_c: c_int = @intCast(b_cnt);

    const flat_len: c_int = @intCast(b_cnt * 3 * k);
    var cands_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_3d);
    try mlx.check(mlx.mlx_reshape(&cands_3d, cands_all, &[_]c_int{ b_c, 3, @intCast(k) }, 3, s));
    var unary_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary_flat);
    try mlx.check(mlx.mlx_reshape(&unary_flat, unary_all, &[_]c_int{flat_len}, 1, s));

    const rank = mlx.getShape(hp_cast)[2];
    const dt = mlx.mlx_array_dtype(pred_codebook);
    const kc = try getGreedySelForkBatchKernelAndCfg(.{
        .dt = dt,
        .batch = b_c,
        .k = @intCast(k),
        .r = rank,
    });
    const ins = [_]Array{ cands_3d, unary_flat, hp_cast, pred_codebook, succ_cast, aid_arr, off_arr, af_arr, eps_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var out: GreedySelectForkOut = .{};
    errdefer out.deinit();
    out.picks = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out.picks, outs, 0));
    out.modes = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out.modes, outs, 1));
    out.anc_all = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out.anc_all, outs, 2));
    out.pos_all = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&out.pos_all, outs, 3));
    return out;
}

pub fn greedySelectForkFusedBatch(
    cands_all: Array, // [B * 3, k] or [1, B * 3, k] int32
    unary_all: Array, // [B * 3, k] or [1, B * 3, k] float32
    hp_all: Array, // [1, B * 3, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_ids: []const u32,
    offsets: []const c_int,
    allow_fork: []const i32,
    eps: f32,
    k: usize,
    s: Stream,
) !GreedySelectForkOut {
    const b_cnt = anchor_ids.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or offsets.len != b_cnt or allow_fork.len != b_cnt or k == 0 or k > 64) {
        return error.InvalidDflash2SelectorTopK;
    }
    var aids_i32: [max_dflash_batch]i32 = @splat(0);
    var offs_i32: [max_dflash_batch]i32 = @splat(0);
    for (0..b_cnt) |bi| {
        aids_i32[bi] = @intCast(anchor_ids[bi]);
        offs_i32[bi] = @intCast(offsets[bi]);
    }
    const b_c: c_int = @intCast(b_cnt);
    const aid_arr = mlx.mlx_array_new_data(&aids_i32, &[_]c_int{b_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);
    const off_arr = mlx.mlx_array_new_data(&offs_i32, &[_]c_int{b_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(off_arr);
    const af_arr = mlx.mlx_array_new_data(allow_fork.ptr, &[_]c_int{b_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(af_arr);
    const eps_buf = [_]f32{eps};
    const eps_arr = mlx.mlx_array_new_data(&eps_buf, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(eps_arr);

    return greedySelectForkFusedBatchArr(
        cands_all,
        unary_all,
        hp_all,
        pred_codebook,
        succ_codebook,
        aid_arr,
        off_arr,
        af_arr,
        eps_arr,
        b_cnt,
        k,
        s,
    );
}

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

const DFLASH_SAMPLED_SELECT_SOURCE: [*:0]const u8 =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid / 32u;
    \\const uint lane = tid % 32u;
    \\const int bi = int(threadgroup_position_in_grid.y);
    \\const int EFF = cands_shape[1];
    \\const float inv_t = inv_temps[bi];
    \\const float softcap = fmeta[0];
    \\const float top_p = fmeta[1];
    \\const float min_p = fmeta[2];
    \\const float eff_tp = fmeta[3];
    \\const ulong base_seed = (ulong(seeds[bi * 2 + 1]) << 32) | ulong(seeds[bi * 2 + 0]);
    \\threadgroup float tg_scores[64];
    \\threadgroup float tg_probs[64];
    \\threadgroup float tg_unary[64];
    \\threadgroup int tg_cands[64];
    \\threadgroup int tg_chosen_tok;
    \\if (tid == 0u) tg_chosen_tok = anchor[bi];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (int t = 0; t < EFF; ++t) {
    \\  const int prev_tok = tg_chosen_tok;
    \\  const device T* p_row = pred + size_t(prev_tok) * size_t(RANK);
    \\  const device T* h_row = hp + (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(RANK);
    \\  const size_t step_off = (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(K);
    \\  for (int j = int(sg); j < K; j += 8) {
    \\    const int cand_tok = cands[step_off + size_t(j)];
    \\    const float u_j = unary[step_off + size_t(j)];
    \\    const device T* s_row = succ + size_t(cand_tok) * size_t(RANK);
    \\    float acc = 0.0f;
    \\    for (int r = int(lane); r < RANK; r += 32) {
    \\      const float ph = float(T(float(p_row[r]) * float(h_row[r])));
    \\      acc += ph * float(s_row[r]);
    \\    }
    \\    const float edge = simd_sum(acc);
    \\    if (lane == 0u) {
    \\      float sc = u_j + edge;
    \\      if (softcap > 0.0f) sc = softcap * metal::tanh(sc / softcap);
    \\      tg_scores[j] = sc * inv_t;
    \\      tg_unary[j] = u_j;
    \\      tg_cands[j] = cand_tok;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (tid == 0u) {
    \\    int ord[64];
    \\    float sv[64];
    \\    for (int j = 0; j < K; ++j) {
    \\      ord[j] = j;
    \\      sv[j] = tg_scores[j];
    \\    }
    \\    for (int i = 1; i < K; ++i) {
    \\      const float kv = sv[i];
    \\      const int ki = ord[i];
    \\      int p = i - 1;
    \\      while (p >= 0 && (kv > sv[p] || (kv == sv[p] && ki < ord[p]))) {
    \\        sv[p + 1] = sv[p];
    \\        ord[p + 1] = ord[p];
    \\        p -= 1;
    \\      }
    \\      sv[p + 1] = kv;
    \\      ord[p + 1] = ki;
    \\    }
    \\    const int n_keep_k = (TOP_K > 0 && TOP_K < K) ? TOP_K : K;
    \\    int n_keep = n_keep_k;
    \\    if (top_p < 1.0f && n_keep_k > 1) {
    \\      const float mx = sv[0];
    \\      if (metal::isfinite(mx)) {
    \\        float sp_sum = 0.0f;
    \\        float sp_e[64];
    \\        for (int i = 0; i < n_keep_k; ++i) {
    \\          const float e = metal::isfinite(sv[i]) ? metal::exp(sv[i] - mx) : 0.0f;
    \\          sp_e[i] = e;
    \\          sp_sum += e;
    \\        }
    \\        if (sp_sum > 0.0f) {
    \\          const float inv_sp = 1.0f / sp_sum;
    \\          float cum = 0.0f;
    \\          int cut = 0;
    \\          for (int i = 0; i < n_keep_k; ++i) {
    \\            if (cum < top_p) {
    \\              cut = i + 1;
    \\            } else {
    \\              break;
    \\            }
    \\            cum += sp_e[i] * inv_sp;
    \\          }
    \\          n_keep = max(1, cut);
    \\        }
    \\      }
    \\    }
    \\    const float mx_keep = sv[0];
    \\    const float min_thresh = (min_p > 0.0f && metal::isfinite(mx_keep)) ? (mx_keep + metal::log(min_p)) : -INFINITY;
    \\    float kept[64];
    \\    for (int j = 0; j < K; ++j) kept[j] = 0.0f;
    \\    float sum_e = 0.0f;
    \\    if (metal::isfinite(mx_keep)) {
    \\      for (int i = 0; i < n_keep; ++i) {
    \\        if (metal::isfinite(sv[i]) && sv[i] >= min_thresh) {
    \\          const float e = metal::exp(sv[i] - mx_keep);
    \\          kept[ord[i]] = e;
    \\          sum_e += e;
    \\        }
    \\      }
    \\    }
    \\    float mass = 1.0f;
    \\    if (TRUE_MASS != 0) {
    \\      float um = 0.0f;
    \\      for (int j = 0; j < K; ++j) {
    \\        const float u = tg_unary[j];
    \\        if (metal::isfinite(u)) um += metal::exp(u);
    \\      }
    \\      mass = metal::min(1.0f, um / eff_tp);
    \\    }
    \\    const float inv_s = (sum_e > 0.0f && metal::isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
    \\    for (int j = 0; j < K; ++j) {
    \\      tg_probs[j] = (inv_s > 0.0f) ? (kept[j] * inv_s) : (j == ord[0] ? 1.0f : 0.0f);
    \\    }
    \\    ulong z = (base_seed + ulong(t) * 0x9E3779B97F4A7C15UL) ^ (ulong(bi) * 0xD2B74407B1CE6E93UL);
    \\    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
    \\    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
    \\    z = z ^ (z >> 31);
    \\    const float u_draw = float(z >> 40) * (1.0f / 16777216.0f);
    \\    float cdf = 0.0f;
    \\    int last_nz = ord[0];
    \\    int picked_j = -1;
    \\    for (int j = 0; j < K; ++j) {
    \\      const float pj = tg_probs[j];
    \\      if (pj > 0.0f) {
    \\        last_nz = j;
    \\        cdf += pj;
    \\        if (u_draw < cdf) {
    \\          picked_j = j;
    \\          break;
    \\        }
    \\      }
    \\    }
    \\    if (picked_j < 0) picked_j = last_nz;
    \\    if (TRUE_MASS != 0) {
    \\      for (int j = 0; j < K; ++j) tg_probs[j] *= mass;
    \\    }
    \\    const int tok = tg_cands[picked_j];
    \\    tg_chosen_tok = tok;
    \\    const size_t out_idx = size_t(bi) * size_t(EFF) + size_t(t);
    \\    picks[out_idx] = tok;
    \\    chosen_q[out_idx] = tg_probs[picked_j];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int j = int(tid); j < K; j += 256) {
    \\    out_probs[step_off + size_t(j)] = tg_probs[j];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

const SampledSelCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    eff: c_int,
    k: c_int,
    rank: c_int,
    top_k: c_int,
    true_mass: c_int,
};

var g_sampled_sel_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_sampled_sel_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sampled_sel_cfgs: std.AutoHashMapUnmanaged(SampledSelCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getSampledSelKernelAndCfg(
    key: SampledSelCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sampled_sel_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sampled_sel_mu);

    const kern = g_sampled_sel_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred", "succ", "anchor", "inv_temps", "fmeta", "seeds" };
        const outs = [_][*:0]const u8{ "picks", "out_probs", "chosen_q" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_sampled_select", iv, ov, DFLASH_SAMPLED_SELECT_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_sampled_sel_kern = k;
        break :blk_k k;
    };

    const cfg = g_sampled_sel_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.b, key.eff }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.b, key.eff, key.k }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.b, key.eff }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.b, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "RANK", key.rank));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TOP_K", key.top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRUE_MASS", key.true_mass));
        try g_sampled_sel_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub fn sampledSelectFused(
    cands: Array, // [B, EFF, K] int32
    unary: Array, // [B, EFF, K] float32
    hp_all: Array, // [1, B * EFF, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_tokens: []const u32,
    inv_temps: Array, // [B, 1] float32
    softcap: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    true_mass: bool,
    seed: u64,
    eff_drafts: usize,
    k_sel: usize,
    s: Stream,
) !struct { picks: Array, probs: Array, chosen_q: Array } {
    if (anchor_tokens.len == 0 or anchor_tokens.len > max_dflash_batch) return error.InvalidDflash2SelectorTopK;
    const seed_buf: [max_dflash_batch]u64 = @splat(seed);
    return sampledSelectFusedSeeds(
        cands,
        unary,
        hp_all,
        pred_codebook,
        succ_codebook,
        anchor_tokens,
        inv_temps,
        softcap,
        top_k,
        top_p,
        min_p,
        true_mass,
        seed_buf[0..anchor_tokens.len],
        eff_drafts,
        k_sel,
        s,
    );
}

pub fn sampledSelectFusedSeeds(
    cands: Array, // [B, EFF, K] int32
    unary: Array, // [B, EFF, K] float32
    hp_all: Array, // [1, B * EFF, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    anchor_tokens: []const u32,
    inv_temps: Array, // [B, 1] float32
    softcap: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    true_mass: bool,
    seeds: []const u64,
    eff_drafts: usize,
    k_sel: usize,
    s: Stream,
) !struct { picks: Array, probs: Array, chosen_q: Array } {
    const b_cnt = anchor_tokens.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or seeds.len != b_cnt or eff_drafts == 0 or k_sel == 0 or k_sel > 64) {
        return error.InvalidDflash2SelectorTopK;
    }
    const b_c: c_int = @intCast(b_cnt);

    const cands_i32 = if (mlx.mlx_array_dtype(cands) == .int32) try cmm.cloneArr(cands) else blk_ci: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, cands, .int32, s));
        break :blk_ci tmp;
    };
    defer _ = mlx.mlx_array_free(cands_i32);

    var cands_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cands_contig);
    try mlx.check(mlx.mlx_contiguous(&cands_contig, cands_i32, false, s));

    const unary_f32 = if (mlx.mlx_array_dtype(unary) == .float32) try cmm.cloneArr(unary) else blk_uf: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, unary, .float32, s));
        break :blk_uf tmp;
    };
    defer _ = mlx.mlx_array_free(unary_f32);

    var unary_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(unary_contig);
    try mlx.check(mlx.mlx_contiguous(&unary_contig, unary_f32, false, s));

    const hp_cast = try toDtypeLike(hp_all, pred_codebook, s);
    defer _ = mlx.mlx_array_free(hp_cast);
    var hp_contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hp_contig);
    try mlx.check(mlx.mlx_contiguous(&hp_contig, hp_cast, false, s));

    const succ_cast = try toDtypeLike(succ_codebook, pred_codebook, s);
    defer _ = mlx.mlx_array_free(succ_cast);

    var anchor_buf: [max_dflash_batch]i32 = undefined;
    for (0..b_cnt) |bi| anchor_buf[bi] = @intCast(anchor_tokens[bi]);
    const anchor_arr = mlx.mlx_array_new_data(&anchor_buf, &[_]c_int{b_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(anchor_arr);

    var inv_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv_flat);
    try mlx.check(mlx.mlx_reshape(&inv_flat, inv_temps, &[_]c_int{b_c}, 1, s));

    const eff_tp: f32 = std.math.clamp(top_p, 1e-6, 1.0);
    const fmeta_vals = [_]f32{ softcap, top_p, min_p, eff_tp };
    const fmeta_arr = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{4}, 1, .float32);
    defer _ = mlx.mlx_array_free(fmeta_arr);

    var seed_words: [max_dflash_batch * 2]u32 = @splat(0);
    for (0..b_cnt) |bi| {
        seed_words[bi * 2 + 0] = @truncate(seeds[bi]);
        seed_words[bi * 2 + 1] = @truncate(seeds[bi] >> 32);
    }
    const seed_arr = mlx.mlx_array_new_data(&seed_words, &[_]c_int{ b_c, 2 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(seed_arr);

    const rank = mlx.getShape(hp_contig)[2];
    const dt = mlx.mlx_array_dtype(pred_codebook);
    const eff_top_k: c_int = if (top_k > 0 and @as(usize, top_k) < k_sel) @intCast(top_k) else 0;
    const kc = try getSampledSelKernelAndCfg(.{
        .dt = dt,
        .b = b_c,
        .eff = @intCast(eff_drafts),
        .k = @intCast(k_sel),
        .rank = rank,
        .top_k = eff_top_k,
        .true_mass = if (true_mass) 1 else 0,
    });

    const ins = [_]Array{ cands_contig, unary_contig, hp_contig, pred_codebook, succ_cast, anchor_arr, inv_flat, fmeta_arr, seed_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kc.kern, vec, kc.cfg, s));

    var picks = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(picks);
    var probs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(probs);
    var chosen_q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(chosen_q);
    try mlx.check(mlx.mlx_vector_array_get(&picks, outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&probs, outs, 1));
    try mlx.check(mlx.mlx_vector_array_get(&chosen_q, outs, 2));
    return .{ .picks = picks, .probs = probs, .chosen_q = chosen_q };
}

// ── Fused Wave 3 Metal Kernels (QKV+Norm+RoPE, SwiGLU, Tree Edge Probs, Best-First Tree) ──

fn dflashQkvNormRopeSource(comptime is_batch: bool) [*:0]const u8 {
    const prologue = if (is_batch)
        \\const int lane = int(thread_position_in_threadgroup.x);
        \\const int t = int(threadgroup_position_in_grid.y);
        \\const int bgh = int(threadgroup_position_in_grid.z);
        \\const int Q_LEN = qkv_shape[1];
        \\const int nh = HQ + 2 * HKV;
        \\const int bi = bgh / nh;
        \\const int gh = bgh % nh;
        \\const int total_dim = nh * D;
        \\const float pos = float(pos_arr[bi] + t);
    else
        \\const int lane = int(thread_position_in_threadgroup.x);
        \\const int t = int(threadgroup_position_in_grid.y);
        \\const int gh = int(threadgroup_position_in_grid.z);
        \\const int Q_LEN = qkv_shape[1];
        \\const int bi = 0;
        \\const int total_dim = (HQ + 2 * HKV) * D;
        \\const float pos = float(pos_arr[0] + t);
    ;

    const body =
        \\
        \\const device T* in_row = qkv + (size_t(bi) * Q_LEN + size_t(t)) * total_dim + size_t(gh) * D;
        \\if (gh >= HQ + HKV) {
        \\  const int vh = gh - (HQ + HKV);
        \\  device T* dst = v_out + ((size_t(bi) * HKV + size_t(vh)) * Q_LEN + size_t(t)) * D;
        \\  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
        \\  return;
        \\}
        \\const bool is_q = (gh < HQ);
        \\const device T* nw = is_q ? q_norm : k_norm;
        \\device T* dst = is_q
        \\  ? (q_out + ((size_t(bi) * HQ + size_t(gh)) * Q_LEN + size_t(t)) * D)
        \\  : (k_out + ((size_t(bi) * HKV + size_t(gh - HQ)) * Q_LEN + size_t(t)) * D);
        \\float ss = 0.0f;
        \\for (int i = lane; i < D; i += 32) {
        \\  const float v = float(in_row[i]);
        \\  ss += v * v;
        \\}
        \\ss = simd_sum(ss);
        \\const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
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

    return prologue ++ body;
}

const DFLASH_QKV_NORM_ROPE_SOURCE = dflashQkvNormRopeSource(false);
const DFLASH_QKV_NORM_ROPE_BATCH_SOURCE = dflashQkvNormRopeSource(true);

const QkvNormRopeCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    trad: c_int,
};

const QkvNormRopeBatchCfgKey = struct {
    dt: mlx.mlx_dtype,
    batch: c_int,
    q_len: c_int,
    hq: c_int,
    hkv: c_int,
    d: c_int,
    trad: c_int,
};

var g_qkv_rope_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_qkv_rope_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_qkv_rope_batch_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_qkv_rope_cfgs: std.AutoHashMapUnmanaged(QkvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_qkv_rope_batch_cfgs: std.AutoHashMapUnmanaged(QkvNormRopeBatchCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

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
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", key.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", key.hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", key.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRAD", key.trad));
        try g_qkv_rope_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn getQkvNormRopeBatchKernelAndCfg(
    key: QkvNormRopeBatchCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_qkv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_qkv_rope_mu);

    const kern = g_qkv_rope_batch_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "qkv", "q_norm", "k_norm", "pos_arr", "fmeta" };
        const outs = [_][*:0]const u8{ "q_out", "k_out", "v_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_qkv_norm_rope_batch", iv, ov, DFLASH_QKV_NORM_ROPE_BATCH_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_qkv_rope_batch_kern = k;
        break :blk_k k;
    };

    const cfg = g_qkv_rope_batch_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.batch, key.hq, key.q_len, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.batch, key.hkv, key.q_len, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.batch, key.hkv, key.q_len, key.d }, 4, key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 32, key.q_len, key.batch * (key.hq + 2 * key.hkv)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HQ", key.hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", key.hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", key.d));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRAD", key.trad));
        try g_qkv_rope_batch_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

pub const QkvTriplet = struct { q: Array, k: Array, v: Array };

fn dflashQkvNormRopeFusedWithMeta(
    qkv: Array, // [1, B, (HQ + 2*HKV) * D]
    q_norm: Array, // [D]
    k_norm: Array, // [D]
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_arr: Array, // [1] int32
    fmeta_arr: Array, // [2] float32 { eps, log(rope_theta) }
    rope_traditional: bool,
    s: Stream,
) !QkvTriplet {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const qsh = mlx.getShape(qkv);
    const b_len = qsh[1];
    const dt = mlx.mlx_array_dtype(qkv);
    const qn_same = (mlx.mlx_array_dtype(q_norm) == dt);
    const qn_cast = if (qn_same) q_norm else try toDtypeLike(q_norm, qkv, s);
    defer if (!qn_same) {
        _ = mlx.mlx_array_free(qn_cast);
    };
    const kn_same = (mlx.mlx_array_dtype(k_norm) == dt);
    const kn_cast = if (kn_same) k_norm else try toDtypeLike(k_norm, qkv, s);
    defer if (!kn_same) {
        _ = mlx.mlx_array_free(kn_cast);
    };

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
) !QkvTriplet {
    const pos_i32: i32 = @intCast(rope_offset);
    const pos_arr = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);
    const fmeta_vals = [_]f32{ eps, @floatCast(@log(@as(f64, rope_theta))) };
    const fmeta_arr = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(fmeta_arr);
    return dflashQkvNormRopeFusedWithMeta(qkv, q_norm, k_norm, n_q_heads, n_kv_heads, head_dim, pos_arr, fmeta_arr, rope_traditional, s);
}

fn dflashQkvNormRopeBatchWithMeta(
    qkv: Array, // [1, B * Q_LEN, (HQ + 2*HKV) * D]
    q_norm: Array, // [D]
    k_norm: Array, // [D]
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos_arr: Array, // [B] int32
    fmeta_arr: Array, // [2] float32 { eps, log(rope_theta) }
    b_c: c_int,
    q_len: c_int,
    rope_traditional: bool,
    s: Stream,
) !QkvTriplet {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    if (b_c <= 0 or b_c > @as(c_int, @intCast(max_dflash_batch)) or q_len <= 0) return error.InvalidDflash2Batch;
    const qsh = mlx.getShape(qkv);
    if (qsh.len != 3 or qsh[1] != b_c * q_len) return error.InvalidDflash2Batch;

    const dt = mlx.mlx_array_dtype(qkv);
    const qn_same = (mlx.mlx_array_dtype(q_norm) == dt);
    const qn_cast = if (qn_same) q_norm else try toDtypeLike(q_norm, qkv, s);
    defer if (!qn_same) {
        _ = mlx.mlx_array_free(qn_cast);
    };
    const kn_same = (mlx.mlx_array_dtype(k_norm) == dt);
    const kn_cast = if (kn_same) k_norm else try toDtypeLike(k_norm, qkv, s);
    defer if (!kn_same) {
        _ = mlx.mlx_array_free(kn_cast);
    };

    var qkv_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_3d);
    try mlx.check(mlx.mlx_reshape(&qkv_3d, qkv, &[_]c_int{ b_c, q_len, qsh[2] }, 3, s));

    const kc = try getQkvNormRopeBatchKernelAndCfg(.{
        .dt = dt,
        .batch = b_c,
        .q_len = q_len,
        .hq = @intCast(n_q_heads),
        .hkv = @intCast(n_kv_heads),
        .d = @intCast(head_dim),
        .trad = if (rope_traditional) 1 else 0,
    });
    const ins = [_]Array{ qkv_3d, qn_cast, kn_cast, pos_arr, fmeta_arr };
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

/// Grid.z-batched fused QKV RMSNorm + RoPE across `B` lanes with per-lane `rope_offsets`,
/// outputting `[B, HQ, Q_LEN, D]`, `[B, HKV, Q_LEN, D]`, `[B, HKV, Q_LEN, D]`.
pub fn dflashQkvNormRopeBatch(
    qkv: Array, // [1, B * Q_LEN, (HQ + 2*HKV) * D]
    q_norm: Array, // [D]
    k_norm: Array, // [D]
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    rope_offsets: []const usize,
    q_len: c_int,
    rope_traditional: bool,
    s: Stream,
) !QkvTriplet {
    const b_cnt = rope_offsets.len;
    if (b_cnt == 0 or b_cnt > max_dflash_batch or q_len <= 0) return error.InvalidDflash2Batch;
    const b_c: c_int = @intCast(b_cnt);
    var pos_buf: [max_dflash_batch]i32 = @splat(0);
    for (0..b_cnt) |bi| pos_buf[bi] = @intCast(rope_offsets[bi]);
    const pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{b_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);
    const fmeta_vals = [_]f32{ eps, @floatCast(@log(@as(f64, rope_theta))) };
    const fmeta_arr = mlx.mlx_array_new_data(&fmeta_vals, &[_]c_int{2}, 1, .float32);
    defer _ = mlx.mlx_array_free(fmeta_arr);
    return dflashQkvNormRopeBatchWithMeta(qkv, q_norm, k_norm, n_q_heads, n_kv_heads, head_dim, pos_arr, fmeta_arr, b_c, q_len, rope_traditional, s);
}

const DFLASH_SCATTER_PROBS_SOURCE: [*:0]const u8 =
    \\const uint lid = thread_position_in_threadgroup.x;
    \\const int col = int(thread_position_in_grid.x);
    \\const int row = int(threadgroup_position_in_grid.y);
    \\threadgroup int s_ids[64];
    \\threadgroup float s_probs[64];
    \\if (lid < uint(K)) {
    \\  const size_t idx = size_t(row) * K + lid;
    \\  s_ids[lid] = ids[idx];
    \\  s_probs[lid] = probs[idx];
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (col >= V) return;
    \\float p = 0.0f;
    \\for (int j = 0; j < K; ++j) {
    \\  p = (s_ids[j] == col) ? s_probs[j] : p;
    \\}
    \\out[size_t(row) * V + col] = p;
;

const ScatterProbsCfgKey = struct {
    b: c_int,
    eff: c_int,
    k: c_int,
    v: c_int,
};

var g_scatter_probs_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_scatter_probs_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_scatter_probs_cfgs: std.AutoHashMapUnmanaged(ScatterProbsCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getScatterProbsKernelAndCfg(
    key: ScatterProbsCfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_scatter_probs_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_scatter_probs_mu);

    const kern = g_scatter_probs_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "ids", "probs" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_scatter_probs", iv, ov, DFLASH_SCATTER_PROBS_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_scatter_probs_kern = k;
        break :blk_k k;
    };

    const cfg = g_scatter_probs_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.b, key.eff, key.v }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.v, key.b * key.eff, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try g_scatter_probs_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

/// Single-pass Metal scatter of `[B, EFF, K]` candidate probabilities into `[B, EFF, V]` f32.
pub fn dflashScatterProbsFused(
    ids: Array, // [B, EFF, K] int32
    probs: Array, // [B, EFF, K] float32
    vocab_size: u32,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const ish = mlx.getShape(ids);
    const psh = mlx.getShape(probs);
    if (ish.len != 3 or psh.len != 3 or ish[0] != psh[0] or ish[1] != psh[1] or ish[2] != psh[2]) {
        return error.InvalidDflash2Batch;
    }
    if (ish[2] <= 0 or ish[2] > 64 or vocab_size == 0) return error.InvalidDflash2SelectorTopK;

    const ids_i32 = if (mlx.mlx_array_dtype(ids) == .int32) try cmm.cloneArr(ids) else blk_id: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, ids, .int32, s));
        break :blk_id tmp;
    };
    defer _ = mlx.mlx_array_free(ids_i32);

    const probs_f32 = if (mlx.mlx_array_dtype(probs) == .float32) try cmm.cloneArr(probs) else blk_pr: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, probs, .float32, s));
        break :blk_pr tmp;
    };
    defer _ = mlx.mlx_array_free(probs_f32);

    const kc = try getScatterProbsKernelAndCfg(.{
        .b = ish[0],
        .eff = ish[1],
        .k = ish[2],
        .v = @intCast(vocab_size),
    });
    const ins = [_]Array{ ids_i32, probs_f32 };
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

fn dflashKvNormRopeSource(comptime pos_is_array: bool) [*:0]const u8 {
    const header = if (pos_is_array)
        \\const int lane = int(thread_position_in_threadgroup.x);
        \\const int t = int(threadgroup_position_in_grid.y);
        \\const int gh = int(threadgroup_position_in_grid.z);
        \\const int B_len = pos_arr_shape[0];
    else
        \\const int lane = int(thread_position_in_threadgroup.x);
        \\const int t = int(threadgroup_position_in_grid.y);
        \\const int gh = int(threadgroup_position_in_grid.z);
        \\const int B_len = pos_arr[1];
    ;
    const pos_decl = if (pos_is_array)
        \\const int pos = pos_arr[t];
    else
        \\const int pos = pos_arr[0] + t;
    ;
    return header ++ "\n" ++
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
    ++ "\n" ++ pos_decl ++ "\n" ++
        \\const float log_theta = fmeta[1];
        \\constexpr int HALF = D / 2;
        \\if (TRAD == 0) {
        \\  for (int i = lane; i < HALF; i += 32) {
        \\    const float a = float(in_row[i]) * inv * float(k_norm[i]);
        \\    const float b = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
        \\    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
        \\    const float ang = float(pos) * freq;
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
        \\    const float ang = float(pos) * freq;
        \\    const float ca = metal::cos(ang);
        \\    const float sa = metal::sin(ang);
        \\    dst[2 * p] = T(a * ca - b * sa);
        \\    dst[2 * p + 1] = T(b * ca + a * sa);
        \\  }
        \\}
    ;
}

const DFLASH_KV_NORM_ROPE_SOURCE = dflashKvNormRopeSource(false);
const DFLASH_KV_NORM_ROPE_POSARR_SOURCE = dflashKvNormRopeSource(true);

const KvNormRopeCfgKey = struct {
    dt: mlx.mlx_dtype,
    b: c_int,
    hkv: c_int,
    d: c_int,
    trad: c_int,
};

var g_kv_rope_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_kv_rope_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_kv_rope_posarr_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_kv_rope_cfgs: std.AutoHashMapUnmanaged(KvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_kv_rope_posarr_cfgs: std.AutoHashMapUnmanaged(KvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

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

fn getKvNormRopeKernel(comptime pos_is_array: bool) !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    const slot = if (pos_is_array) &g_kv_rope_posarr_kern else &g_kv_rope_kern;
    return slot.* orelse blk_k: {
        const ins = [_][*:0]const u8{ "kv", "k_norm", "pos_arr", "fmeta" };
        const outs = [_][*:0]const u8{ "k_out", "v_out" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const name: [*:0]const u8 = if (pos_is_array) "msv_q4dflash2_kv_norm_rope_posarr" else "msv_q4dflash2_kv_norm_rope";
        const src: [*:0]const u8 = if (pos_is_array) DFLASH_KV_NORM_ROPE_POSARR_SOURCE else DFLASH_KV_NORM_ROPE_SOURCE;
        const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        slot.* = k;
        break :blk_k k;
    };
}

fn getCachedKvNormRopeCfg(key: KvNormRopeCfgKey, comptime pos_is_array: bool) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    const map = if (pos_is_array) &g_kv_rope_posarr_cfgs else &g_kv_rope_cfgs;
    return map.get(key) orelse blk_c: {
        const c_new = try makeKvNormRopeCfg(key);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try map.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };
}

pub const KvNormRopeOut = struct {
    k: Array,
    v: Array,
};

fn runKvNormRopeKernel(
    kv: Array, // [1, B, 2 * HKV * D]
    k_norm: Array, // [D]
    pos_arr: Array,
    b_len: c_int,
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    rope_traditional: bool,
    comptime pos_is_array: bool,
    s: Stream,
) !KvNormRopeOut {
    const dt = mlx.mlx_array_dtype(kv);
    const kn_cast = try toDtypeLike(k_norm, kv, s);
    defer _ = mlx.mlx_array_free(kn_cast);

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
    const kern = try getKvNormRopeKernel(pos_is_array);
    const cache_limit: c_int = if (pos_is_array) 64 else 16;
    const cfg = if (b_len <= cache_limit) try getCachedKvNormRopeCfg(key, pos_is_array) else try makeKvNormRopeCfg(key);
    defer if (b_len > cache_limit) {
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
) !KvNormRopeOut {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const ksh = mlx.getShape(kv);
    const b_len = ksh[1];
    const pos_vals = [_]i32{ @intCast(rope_offset), b_len };
    const pos_arr = mlx.mlx_array_new_data(&pos_vals, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);
    return runKvNormRopeKernel(kv, k_norm, pos_arr, b_len, n_kv_heads, head_dim, eps, rope_theta, rope_traditional, false, s);
}

pub fn dflashKvNormRopePosArray(
    kv: Array, // [1, B, 2 * HKV * D]
    k_norm: Array, // [D]
    pos_arr: Array, // [B] int32
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    rope_traditional: bool,
    s: Stream,
) !KvNormRopeOut {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const ksh = mlx.getShape(kv);
    if (ksh.len != 3 or ksh[0] != 1 or ksh[1] <= 0) return error.InvalidDflash2CaptureShape;
    const psh = mlx.getShape(pos_arr);
    if (psh.len != 1 or psh[0] != ksh[1] or mlx.mlx_array_dtype(pos_arr) != .int32) {
        return error.InvalidDflash2CaptureShape;
    }
    return runKvNormRopeKernel(kv, k_norm, pos_arr, ksh[1], n_kv_heads, head_dim, eps, rope_theta, rope_traditional, true, s);
}

const DFLASH_KV_NORM_ROPE_POSARR_UNIFIED_SOURCE: [*:0]const u8 =
    \\const int lane = int(thread_position_in_threadgroup.x);
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int gh = int(threadgroup_position_in_grid.z);
    \\const int B_len = pos_arr_shape[0];
    \\const int total_dim = 2 * HKV * D;
    \\const device T* in_row = kv + size_t(t) * total_dim + size_t(gh) * D;
    \\device T* dst = kv_out + (size_t(gh) * B_len + size_t(t)) * D;
    \\if (gh >= HKV) {
    \\  for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
    \\  return;
    \\}
    \\float ss = 0.0f;
    \\for (int i = lane; i < D; i += 32) {
    \\  const float v = float(in_row[i]);
    \\  ss += v * v;
    \\}
    \\ss = simd_sum(ss);
    \\const float inv = metal::rsqrt(ss / float(D) + fmeta[0]);
    \\const int pos = pos_arr[t];
    \\const float log_theta = fmeta[1];
    \\constexpr int HALF = D / 2;
    \\if (TRAD == 0) {
    \\  for (int i = lane; i < HALF; i += 32) {
    \\    const float a = float(in_row[i]) * inv * float(k_norm[i]);
    \\    const float b = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
    \\    const float freq = metal::exp(-log_theta * (2.0f * float(i) / float(D)));
    \\    const float ang = float(pos) * freq;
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
    \\    const float ang = float(pos) * freq;
    \\    const float ca = metal::cos(ang);
    \\    const float sa = metal::sin(ang);
    \\    dst[2 * p] = T(a * ca - b * sa);
    \\    dst[2 * p + 1] = T(b * ca + a * sa);
    \\  }
    \\}
;

var g_kv_rope_posarr_u_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_kv_rope_posarr_u_cfgs: std.AutoHashMapUnmanaged(KvNormRopeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn makeKvNormRopeUnifiedCfg(key: KvNormRopeCfgKey) !mlx.mlx_fast_metal_kernel_config {
    const c_new = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 2, key.hkv, key.b, key.d }, 4, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 32, key.b, 2 * key.hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HKV", key.hkv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "D", key.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "TRAD", key.trad));
    return c_new;
}

fn getKvNormRopeUnifiedKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    return g_kv_rope_posarr_u_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "kv", "k_norm", "pos_arr", "fmeta" };
        const outs = [_][*:0]const u8{"kv_out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_kv_norm_rope_posarr_u", iv, ov, DFLASH_KV_NORM_ROPE_POSARR_UNIFIED_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_kv_rope_posarr_u_kern = k;
        break :blk_k k;
    };
}

fn getCachedKvNormRopeUnifiedCfg(key: KvNormRopeCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_kv_rope_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_kv_rope_mu);

    return g_kv_rope_posarr_u_cfgs.get(key) orelse blk_c: {
        const c_new = try makeKvNormRopeUnifiedCfg(key);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try g_kv_rope_posarr_u_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };
}

pub fn dflashKvNormRopePosArrayUnifiedWithMeta(
    kv: Array, // [1, B, 2 * HKV * D]
    k_norm: Array, // [D]
    pos_arr: Array, // [B] int32
    fmeta_arr: Array, // [2] float32 { eps, log(rope_theta) }
    n_kv_heads: u32,
    head_dim: u32,
    rope_traditional: bool,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (head_dim == 0 or head_dim % 2 != 0) return error.UnsupportedHeadDim;
    const ksh = mlx.getShape(kv);
    if (ksh.len != 3 or ksh[0] != 1 or ksh[1] <= 0) return error.InvalidDflash2CaptureShape;
    const b_len = ksh[1];
    const dt = mlx.mlx_array_dtype(kv);
    const kn_cast = try toDtypeLike(k_norm, kv, s);
    defer _ = mlx.mlx_array_free(kn_cast);

    const key: KvNormRopeCfgKey = .{
        .dt = dt,
        .b = b_len,
        .hkv = @intCast(n_kv_heads),
        .d = @intCast(head_dim),
        .trad = if (rope_traditional) 1 else 0,
    };
    const kern = try getKvNormRopeUnifiedKernel();
    const cfg = if (b_len <= 128) try getCachedKvNormRopeUnifiedCfg(key) else try makeKvNormRopeUnifiedCfg(key);
    defer if (b_len > 128) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };

    const ins = [_]Array{ kv, kn_cast, pos_arr, fmeta_arr };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, vec, cfg, s));

    var kv_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(kv_out);
    try mlx.check(mlx.mlx_vector_array_get(&kv_out, outs, 0));
    return kv_out;
}

const DFLASH_GATHER_TAPS5_SOURCE: [*:0]const u8 =
    \\const int tid = int(thread_position_in_threadgroup.x);
    \\const int out_t = int(threadgroup_position_in_grid.y);
    \\const int ci = int(threadgroup_position_in_grid.z);
    \\const int src_t = row_idx[out_t];
    \\const device T_in* src_base = (ci == 0) ? t0 : ((ci == 1) ? t1 : ((ci == 2) ? t2 : ((ci == 3) ? t3 : t4)));
    \\const device T_in* src = src_base + size_t(src_t) * H;
    \\device T_out* dst = out + (size_t(out_t) * 5 + size_t(ci)) * H;
    \\for (int i = tid; i < H; i += 256) {
    \\  dst[i] = T_out(src[i]);
    \\}
;

const GatherTapsCfgKey = struct {
    in_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    m_acc: c_int,
    h: c_int,
};

var g_gather_taps_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_gather_taps_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_gather_taps_cfgs: std.AutoHashMapUnmanaged(GatherTapsCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn makeGatherTapsCfg(key: GatherTapsCfgKey) !mlx.mlx_fast_metal_kernel_config {
    const c_new = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ 1, key.m_acc, 5 * key.h }, 3, key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.m_acc, 5));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T_in", key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T_out", key.out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "H", key.h));
    return c_new;
}

fn getGatherTapsKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gather_taps_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gather_taps_mu);

    return g_gather_taps_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "t0", "t1", "t2", "t3", "t4", "row_idx" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_gather_taps5", iv, ov, DFLASH_GATHER_TAPS5_SOURCE, DFLASH_GREEDY_SELECT_HEADER, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_gather_taps_kern = k;
        break :blk_k k;
    };
}

fn getCachedGatherTapsCfg(key: GatherTapsCfgKey) !mlx.mlx_fast_metal_kernel_config {
    _ = std.c.pthread_mutex_lock(&g_gather_taps_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gather_taps_mu);

    return g_gather_taps_cfgs.get(key) orelse blk_c: {
        const c_new = try makeGatherTapsCfg(key);
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try g_gather_taps_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };
}

/// 1-launch gather + feature-axis concat + dtype cast across 5 `[1, M_tot, H]` trunk tap tensors:
/// writes `[1, M_acc, 5 * H]` in `out_dt` using `row_idx: [M_acc] int32` (0-ULP identical to slice+concat+astype).
pub fn dflashGatherAcceptedTaps5(
    taps: []const Array,
    row_idx: Array,
    hidden_size: u32,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (taps.len != 5) return error.InvalidDflash2CaptureCount;
    const rsh = mlx.getShape(row_idx);
    if (rsh.len != 1 or rsh[0] <= 0 or mlx.mlx_array_dtype(row_idx) != .int32) return error.InvalidDflash2CaptureShape;
    const h_c: c_int = @intCast(hidden_size);
    const in_dt = mlx.mlx_array_dtype(taps[0]);
    for (taps) |tp| {
        if (tp.ctx == null) return error.MissingDflash2Capture;
        const sh = mlx.getShape(tp);
        if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0 or sh[2] != h_c or mlx.mlx_array_dtype(tp) != in_dt) {
            return error.InvalidDflash2CaptureShape;
        }
    }
    const m_acc = rsh[0];
    const key: GatherTapsCfgKey = .{
        .in_dt = in_dt,
        .out_dt = out_dt,
        .m_acc = m_acc,
        .h = h_c,
    };
    const kern = try getGatherTapsKernel();
    const cfg = if (m_acc <= 128) try getCachedGatherTapsCfg(key) else try makeGatherTapsCfg(key);
    defer if (m_acc > 128) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    };

    const ins = [_]Array{ taps[0], taps[1], taps[2], taps[3], taps[4], row_idx };
    const vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, kern, vec, cfg, s));

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outs, 0));
    return out;
}

const DFLASH_SWIGLU_SOURCE: [*:0]const u8 =
    \\const int b_rt = gu_shape[1];
    \\uint idx = thread_position_in_grid.x;
    \\if (idx >= uint(b_rt * I)) return;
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

const DFLASH_SCATTER_TOP32_PROBS_SOURCE: [*:0]const u8 =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint v4_idx = thread_position_in_grid.x;
    \\const int row = int(thread_position_in_grid.y);
    \\threadgroup int tg_ids[32];
    \\threadgroup float tg_p[32];
    \\threadgroup uint tg_bloom[8];
    \\if (tid == 0u) {
    \\  for (int i = 0; i < 8; ++i) tg_bloom[i] = 0u;
    \\  const size_t base = size_t(row) * size_t(K);
    \\  for (int k = 0; k < K; ++k) {
    \\    const int id = top_ids[base + size_t(k)];
    \\    tg_ids[k] = id;
    \\    tg_p[k] = top_probs[base + size_t(k)];
    \\    const uint h = uint(id) & 255u;
    \\    tg_bloom[h >> 5] |= (1u << (h & 31u));
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const int v0 = int(v4_idx) * 4;
    \\if (v0 >= VOCAB) return;
    \\float4 out4 = float4(0.0f);
    \\for (int c = 0; c < 4; ++c) {
    \\  const int vid = v0 + c;
    \\  if (vid < VOCAB) {
    \\    const uint h = uint(vid) & 255u;
    \\    if ((tg_bloom[h >> 5] & (1u << (h & 31u))) != 0u) {
    \\      for (int k = 0; k < K; ++k) {
    \\        if (tg_ids[k] == vid) {
    \\          out4[c] = tg_p[k];
    \\          break;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\if (v0 + 3 < VOCAB && (VOCAB % 4) == 0) {
    \\  ((device float4*)(out_probs + size_t(row) * size_t(VOCAB) + size_t(v0)))[0] = out4;
    \\} else {
    \\  device float* dst = out_probs + size_t(row) * size_t(VOCAB) + size_t(v0);
    \\  for (int c = 0; c < 4 && (v0 + c) < VOCAB; ++c) {
    \\    dst[c] = out4[c];
    \\  }
    \\}
;

const ScatterTop32CfgKey = struct {
    m: c_int,
    k: c_int,
    v: c_int,
};

var g_scatter_top32_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_scatter_top32_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_scatter_top32_cfgs: std.AutoHashMapUnmanaged(ScatterTop32CfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getScatterTop32KernelAndCfg(
    key: ScatterTop32CfgKey,
) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_scatter_top32_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_scatter_top32_mu);

    const kern = g_scatter_top32_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "top_ids", "top_probs" };
        const outs = [_][*:0]const u8{"out_probs"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4dflash2_scatter_top32_probs", iv, ov, DFLASH_SCATTER_TOP32_PROBS_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        g_scatter_top32_kern = k;
        break :blk_k k;
    };

    const cfg = g_scatter_top32_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.m, key.v }, 2, .float32));
        const v4_count: c_int = @divTrunc(key.v + 3, 4);
        const gx: c_int = @divTrunc(v4_count + 255, 256) * 256;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, gx, key.m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "VOCAB", key.v));
        try g_scatter_top32_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

/// Single-dispatch Metal scatter of `[M, K]` (K <= 32) top-K probabilities into `[M, VOCAB]` float32
/// using a 256-bit threadgroup Bloom filter and vectorized `float4` stores.
pub fn scatterTopKProbsToVocab(
    top_ids: Array, // [M, K] int32
    top_probs: Array, // [M, K] float32
    vocab: usize,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const ish = mlx.getShape(top_ids);
    const psh = mlx.getShape(top_probs);
    if (ish.len != 2 or psh.len != 2 or ish[0] != psh[0] or ish[1] != psh[1] or ish[0] <= 0) {
        return error.InvalidDflash2Batch;
    }
    if (ish[1] <= 0 or ish[1] > 32 or vocab == 0) return error.InvalidDflash2SelectorTopK;

    const ids_i32 = blk_id: {
        const tmp = if (mlx.mlx_array_dtype(top_ids) == .int32)
            try cmm.cloneArr(top_ids)
        else blk_c: {
            var cast_arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cast_arr);
            try mlx.check(mlx.mlx_astype(&cast_arr, top_ids, .int32, s));
            break :blk_c cast_arr;
        };
        defer _ = mlx.mlx_array_free(tmp);
        var contig = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, tmp, false, s));
        break :blk_id contig;
    };
    defer _ = mlx.mlx_array_free(ids_i32);

    const probs_f32 = blk_pr: {
        const tmp = if (mlx.mlx_array_dtype(top_probs) == .float32)
            try cmm.cloneArr(top_probs)
        else blk_c: {
            var cast_arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(cast_arr);
            try mlx.check(mlx.mlx_astype(&cast_arr, top_probs, .float32, s));
            break :blk_c cast_arr;
        };
        defer _ = mlx.mlx_array_free(tmp);
        var contig = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, tmp, false, s));
        break :blk_pr contig;
    };
    defer _ = mlx.mlx_array_free(probs_f32);

    const kc = try getScatterTop32KernelAndCfg(.{
        .m = ish[0],
        .k = ish[1],
        .v = @intCast(vocab),
    });
    const ins = [_]Array{ ids_i32, probs_f32 };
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
    const aid: i32 = @intCast(anchor_id);
    const aid_arr = mlx.mlx_array_new_data(&aid, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);
    return dflashEdgesProbsFusedWithMassArr(cands_flat, unary_flat, hp, pred_codebook, succ_codebook, aid_arr, r, k, true_mass, s);
}

/// `dflashEdgesProbsFusedWithMass` with the anchor id read from `aid_arr` (`[1]` int32) on the GPU.
pub fn dflashEdgesProbsFusedWithMassArr(
    cands_flat: Array, // [r * k] int32
    unary_flat: Array, // [r * k] float32
    hp: Array, // [1, r, rank]
    pred_codebook: Array, // [vocab, rank]
    succ_codebook: Array, // [vocab, rank]
    aid_arr: Array, // [1] int32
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
    res.raw_probs[0] = 1.0;
    res.cum_scores[0] = 1.0;

    var depth: [max_block_size]usize = @splat(0);
    var cand_slot: [max_block_size]usize = @splat(0);
    var scores: [max_block_size]f64 = @splat(0.0);
    var child_cnt: [max_block_size]usize = @splat(0);
    scores[0] = 1.0;
    var ev_sum: f64 = 1.0;

    const use_splash = splashBudgetEnabled();
    const splash_snap: SplashSoloSnapshot = if (use_splash) snapshotSplashSolo(ev_base_ms, ev_step_ms) else .{};
    const no_calib = (slope == 1.0 and decay == 1.0);
    const slope_f64: f64 = @floatCast(slope);
    const decay_f64: f64 = @floatCast(decay);

    while (res.len < target_w) {
        var found = false;
        var best_u: usize = 0;
        var best_j: usize = 0;
        var best_tok: u32 = 0;
        var best_sc: f64 = -1.0;
        var best_raw_p: f32 = 0.0;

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
                const p_raw_f32 = probs[row_off + j];
                const p_raw: f64 = @floatCast(p_raw_f32);
                if (!std.math.isFinite(p_raw) or p_raw <= 0.0) continue;
                const edge_w: f64 = if (use_splash)
                    @floatCast(splash_snap.calib.calibratedProb(d, p_raw_f32))
                else if (no_calib)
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
                    best_raw_p = p_raw_f32;
                }
            }
        }
        if (!found) break;
        if (use_splash) {
            if (res.len >= ev_min_w) {
                const cur_cost: f64 = @floatCast(splash_snap.pred_ms[res.len]);
                const cand_cost: f64 = @floatCast(splash_snap.pred_ms[res.len + 1]);
                const step_cost = cand_cost - cur_cost;
                if (cur_cost > 0.0 and step_cost > 0.0) {
                    const min_gain = (ev_sum * step_cost) / cur_cost;
                    if (best_sc < min_gain) break;
                }
            }
        } else if (ev_step_ms > 0.0 and res.len >= ev_min_w) {
            const cur_cost = @as(f64, ev_base_ms) + @as(f64, @floatFromInt(res.len)) * @as(f64, ev_step_ms);
            const min_gain = (ev_sum * @as(f64, ev_step_ms)) / cur_cost;
            if (best_sc < min_gain) break;
        }

        const idx = res.len;
        res.tokens[idx] = best_tok;
        res.parents[idx] = @intCast(best_u);
        res.is_stop[idx] = (std.mem.indexOfScalar(u32, stops, best_tok) != null);
        res.raw_probs[idx] = best_raw_p;
        res.cum_scores[idx] = best_sc;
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

pub const Chain2Trigger = struct {
    leaf_idx: usize,
    leaf_depth: usize,
    prefix_len: usize,
    prefix_tokens: [max_block_size]u32 = @splat(0),
    leaf_score: f64,
    leaf_step_prob: f64,
};

/// Pure confidence-gated Pass-2 trigger selection from Pass 1's `TreeResult`.
/// Finds the highest-cumulative-score node at `target_depth` (typically `7`) whose path `root -> u`
/// contains zero stop tokens and satisfies `cum_score >= min_p7` and `step_prob >= min_step7`.
pub fn selectChain2Leaf(
    res: *const Dflash2State.TreeResult,
    target_depth: usize,
    cap: usize,
    max_w: usize,
    min_p7: f64,
    min_step7: f64,
    stops: []const u32,
) ?Chain2Trigger {
    const target_w = @min(max_w, max_block_size);
    if (res.len == 0 or res.len > max_block_size or res.len >= target_w) return null;
    if (target_depth == 0 or target_depth + 1 > max_block_size or cap <= target_depth) return null;
    if (res.parents[0] != -1) return null;

    var depths: [max_block_size]usize = @splat(0);
    for (1..res.len) |i| {
        const p = res.parents[i];
        if (p < 0 or @as(usize, @intCast(p)) >= i) return null;
        depths[i] = depths[@intCast(p)] + 1;
    }

    var found = false;
    var best_u: usize = 0;
    var best_score: f64 = -1.0;
    var best_step: f64 = 0.0;

    for (1..res.len) |u| {
        if (depths[u] != target_depth) continue;
        const sc = res.cum_scores[u];
        const sp: f64 = @floatCast(res.raw_probs[u]);
        if (!std.math.isFinite(sc) or !std.math.isFinite(sp)) continue;
        if (sc < min_p7 or sp < min_step7) continue;

        // Verify no token on path `root -> u` is a stop token.
        var has_stop = false;
        var cur: i32 = @intCast(u);
        while (cur >= 0) {
            const cu: usize = @intCast(cur);
            if (res.is_stop[cu] or std.mem.indexOfScalar(u32, stops, res.tokens[cu]) != null) {
                has_stop = true;
                break;
            }
            cur = res.parents[cu];
        }
        if (has_stop) continue;

        if (!found or sc > best_score) {
            found = true;
            best_u = u;
            best_score = sc;
            best_step = sp;
        }
    }

    if (!found) return null;

    var trig: Chain2Trigger = .{
        .leaf_idx = best_u,
        .leaf_depth = target_depth,
        .prefix_len = target_depth + 1,
        .leaf_score = best_score,
        .leaf_step_prob = best_step,
    };
    var cur_p: i32 = @intCast(best_u);
    var pos: usize = target_depth + 1;
    while (pos > 0) {
        pos -= 1;
        if (cur_p < 0) return null;
        const cu: usize = @intCast(cur_p);
        trig.prefix_tokens[pos] = res.tokens[cu];
        cur_p = res.parents[cu];
    }
    return trig;
}

/// Extend an existing `TreeResult` from `leaf_idx` (at `leaf_depth` with cumulative score `leaf_score`)
/// using the exact same EV / Splash / calibration best-first scoring loop as `buildBestFirstTreeEv`.
/// Preserves topological order (`parent[i] < i`), `depth[i] <= leaf_depth + min(r, max_add_depth)`,
/// `res.len <= min(max_w, max_block_size)`, unique siblings, and stop-token leaf cutoff.
pub fn extendTreeFromLeafEv(
    res: *Dflash2State.TreeResult,
    leaf_idx: usize,
    leaf_depth: usize,
    leaf_score: f64,
    cands: []const i32,
    probs: []const f32,
    r: usize,
    max_add_depth: usize,
    k: usize,
    max_w: usize,
    max_children: usize,
    stops: []const u32,
    slope: f32,
    decay: f32,
    ev_step_ms: f32,
    ev_base_ms: f32,
    ev_min_w: usize,
) void {
    const target_w = @min(max_w, max_block_size);
    const eff_r = @min(r, max_add_depth);
    if (res.len == 0 or res.len > max_block_size or res.len >= target_w) return;
    if (leaf_idx >= res.len or eff_r == 0 or k == 0 or max_children == 0) return;
    if (res.is_stop[leaf_idx] or !std.math.isFinite(leaf_score) or leaf_score <= 0.0) return;
    if (cands.len < eff_r * k or probs.len < eff_r * k * k) return;

    var in_sub: [max_block_size]bool = @splat(false);
    var sub_depth: [max_block_size]usize = @splat(0);
    var cand_slot: [max_block_size]usize = @splat(0);
    var scores: [max_block_size]f64 = @splat(0.0);
    var child_cnt: [max_block_size]usize = @splat(0);

    in_sub[leaf_idx] = true;
    sub_depth[leaf_idx] = 0;
    cand_slot[leaf_idx] = 0;
    scores[leaf_idx] = leaf_score;

    const leaf_i32: i32 = @intCast(leaf_idx);
    var ev_sum: f64 = 0.0;
    for (0..res.len) |ci| {
        const sc_i = res.cum_scores[ci];
        if (std.math.isFinite(sc_i) and sc_i > 0.0) ev_sum += sc_i;
        if (ci > 0 and res.parents[ci] == leaf_i32) child_cnt[leaf_idx] += 1;
    }
    if (ev_sum < 1.0) ev_sum = 1.0;

    const use_splash = splashBudgetEnabled();
    const splash_snap: SplashSoloSnapshot = if (use_splash) snapshotSplashSolo(ev_base_ms, ev_step_ms) else .{};
    const no_calib = (slope == 1.0 and decay == 1.0);
    const slope_f64: f64 = @floatCast(slope);
    const decay_f64: f64 = @floatCast(decay);

    while (res.len < target_w) {
        var found = false;
        var best_u: usize = 0;
        var best_j: usize = 0;
        var best_tok: u32 = 0;
        var best_sc: f64 = -1.0;
        var best_raw_p: f32 = 0.0;

        for (0..res.len) |u| {
            if (!in_sub[u]) continue;
            const d = sub_depth[u];
            if (d >= eff_r or res.is_stop[u] or child_cnt[u] >= max_children) continue;
            const row_off = (d * k + cand_slot[u]) * k;
            const u_i32: i32 = @intCast(u);
            const abs_d = leaf_depth + d;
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
                const p_raw_f32 = probs[row_off + j];
                const p_raw: f64 = @floatCast(p_raw_f32);
                if (!std.math.isFinite(p_raw) or p_raw <= 0.0) continue;
                const edge_w: f64 = if (use_splash)
                    @floatCast(splash_snap.calib.calibratedProb(abs_d, p_raw_f32))
                else if (no_calib)
                    p_raw
                else
                    std.math.pow(f64, @max(p_raw, 1e-12), slope_f64) * (if (abs_d > 0) decay_f64 else 1.0);
                const sc = scores[u] * edge_w;
                if (!found or sc > best_sc) {
                    found = true;
                    best_u = u;
                    best_j = j;
                    best_tok = tok;
                    best_sc = sc;
                    best_raw_p = p_raw_f32;
                }
            }
        }
        if (!found) break;
        if (use_splash) {
            if (res.len >= ev_min_w) {
                const cur_cost: f64 = @floatCast(splash_snap.pred_ms[res.len]);
                const cand_cost: f64 = @floatCast(splash_snap.pred_ms[res.len + 1]);
                const step_cost = cand_cost - cur_cost;
                if (cur_cost > 0.0 and step_cost > 0.0) {
                    const min_gain = (ev_sum * step_cost) / cur_cost;
                    if (best_sc < min_gain) break;
                }
            }
        } else if (ev_step_ms > 0.0 and res.len >= ev_min_w) {
            const cur_cost = @as(f64, ev_base_ms) + @as(f64, @floatFromInt(res.len)) * @as(f64, ev_step_ms);
            const min_gain = (ev_sum * @as(f64, ev_step_ms)) / cur_cost;
            if (best_sc < min_gain) break;
        }

        const idx = res.len;
        res.tokens[idx] = best_tok;
        res.parents[idx] = @intCast(best_u);
        res.is_stop[idx] = (std.mem.indexOfScalar(u32, stops, best_tok) != null);
        res.raw_probs[idx] = best_raw_p;
        res.cum_scores[idx] = best_sc;
        in_sub[idx] = true;
        sub_depth[idx] = sub_depth[best_u] + 1;
        cand_slot[idx] = best_j;
        scores[idx] = best_sc;
        child_cnt[idx] = 0;
        child_cnt[best_u] += 1;
        ev_sum += best_sc;
        res.len += 1;
    }
}

/// Fixed-size `[4096]u32` slot history ring buffer for zero-GPU-cost 4-gram suffix continuation
/// (`MLX_SERVE_QWEN4_DFLASH2_SUFFIX_EXT=1`). Updated on prefill + commit, cleared on slot reset.
pub const SuffixRing = struct {
    pub const capacity: usize = 4096;
    buf: [capacity]u32 = @splat(0),
    head: usize = 0,
    len: usize = 0,

    pub fn clear(self: *SuffixRing) void {
        self.head = 0;
        self.len = 0;
    }

    pub fn push(self: *SuffixRing, tok: u32) void {
        self.buf[self.head] = tok;
        self.head = (self.head + 1) % capacity;
        if (self.len < capacity) self.len += 1;
    }

    pub fn pushSlice(self: *SuffixRing, toks: []const u32) void {
        if (toks.len == 0) return;
        const start = if (toks.len > capacity) toks.len - capacity else 0;
        for (toks[start..]) |tok| self.push(tok);
    }

    /// Chronological token at index `i` (`0` = oldest valid token, `self.len - 1` = newest).
    pub inline fn at(self: *const SuffixRing, i: usize) u32 {
        std.debug.assert(i < self.len);
        const start = if (self.len < capacity) 0 else self.head;
        return self.buf[(start + i) % capacity];
    }

    /// Find the most recent occurrence of the 4-gram `needle` in `self` with at least 1
    /// continuation token (`pos + 4 < self.len`, guaranteeing zero self-overlap with the ring end
    /// and zero wrap-around past `self.len`), copying up to `out.len` tokens and stopping before
    /// any stop token.
    pub fn findContinuation4Gram(self: *const SuffixRing, needle: [4]u32, stops: []const u32, out: []u32) usize {
        if (self.len < 5 or out.len == 0) return 0;
        var pos: usize = self.len - 5;
        while (true) {
            if (self.at(pos) == needle[0] and
                self.at(pos + 1) == needle[1] and
                self.at(pos + 2) == needle[2] and
                self.at(pos + 3) == needle[3])
            {
                const avail = self.len - (pos + 4);
                const max_n = @min(out.len, avail);
                var n_out: usize = 0;
                while (n_out < max_n) : (n_out += 1) {
                    const tok = self.at(pos + 4 + n_out);
                    if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
                    out[n_out] = tok;
                }
                return n_out;
            }
            if (pos == 0) break;
            pos -= 1;
        }
        return 0;
    }
};

/// Zero-GPU-cost 4-gram suffix continuation off the deepest high-probability leaf (`p >= 0.50`,
/// no stop token on path `root -> leaf`). Appends up to `min(max_w - tree.len, cap - leaf_depth)`
/// linear chain tokens from the most recent matching 4-gram in `ring` (stopping before any stop token).
pub fn extendTreeWithSuffix(
    res: *Dflash2State.TreeResult,
    ring: *const SuffixRing,
    cap: usize,
    max_w: usize,
    stops: []const u32,
) usize {
    const target_w = @min(max_w, max_block_size);
    if (res.len == 0 or res.len > max_block_size or res.len >= target_w or ring.len < 5) return 0;
    if (res.parents[0] != -1) return 0;

    var depths: [max_block_size]usize = @splat(0);
    var has_child: [max_block_size]bool = @splat(false);
    for (1..res.len) |i| {
        const p = res.parents[i];
        if (p < 0 or @as(usize, @intCast(p)) >= i) return 0;
        const pu: usize = @intCast(p);
        depths[i] = depths[pu] + 1;
        has_child[pu] = true;
    }

    var found = false;
    var best_u: usize = 0;
    var best_depth: usize = 0;
    var best_cum: f64 = -1.0;
    var best_raw: f32 = -1.0;

    for (0..res.len) |u| {
        if (has_child[u]) continue;
        if (depths[u] >= cap) continue;
        const rp = res.raw_probs[u];
        if (!std.math.isFinite(rp) or rp < 0.50) continue;

        var has_stop = false;
        var cur: i32 = @intCast(u);
        while (cur >= 0) {
            const cu: usize = @intCast(cur);
            if (res.is_stop[cu] or std.mem.indexOfScalar(u32, stops, res.tokens[cu]) != null) {
                has_stop = true;
                break;
            }
            cur = res.parents[cu];
        }
        if (has_stop) continue;

        const cs = if (std.math.isFinite(res.cum_scores[u])) res.cum_scores[u] else 0.0;
        if (!found or
            depths[u] > best_depth or
            (depths[u] == best_depth and cs > best_cum) or
            (depths[u] == best_depth and cs == best_cum and rp > best_raw))
        {
            found = true;
            best_u = u;
            best_depth = depths[u];
            best_cum = cs;
            best_raw = rp;
        }
    }
    if (!found) return 0;

    const max_ext = @min(target_w - res.len, cap - best_depth);
    if (max_ext == 0) return 0;

    // Trace root -> best_u tokens.
    var path_toks: [max_block_size]u32 = undefined;
    var cur_p: i32 = @intCast(best_u);
    var pos: usize = best_depth + 1;
    while (pos > 0) {
        pos -= 1;
        if (cur_p < 0) return 0;
        const cu: usize = @intCast(cur_p);
        path_toks[pos] = res.tokens[cu];
        cur_p = res.parents[cu];
    }

    var needle: [4]u32 = undefined;
    const path_len = best_depth + 1;
    if (path_len >= 4) {
        @memcpy(&needle, path_toks[path_len - 4 .. path_len]);
    } else {
        const need_hist = 4 - path_len;
        if (ring.len < need_hist) return 0;
        for (0..need_hist) |hi| needle[hi] = ring.at(ring.len - need_hist + hi);
        for (0..path_len) |pi| needle[need_hist + pi] = path_toks[pi];
    }

    var cont_buf: [max_block_size]u32 = undefined;
    const n_ext = ring.findContinuation4Gram(needle, stops, cont_buf[0..max_ext]);
    if (n_ext == 0) return 0;

    var cur_parent: usize = best_u;
    for (0..n_ext) |ei| {
        const idx = res.len;
        res.tokens[idx] = cont_buf[ei];
        res.parents[idx] = @intCast(cur_parent);
        res.is_stop[idx] = false;
        // Mark as NaN so Splash calibration cleanly ignores heuristic suffix tokens.
        res.raw_probs[idx] = std.math.nan(f32);
        res.cum_scores[idx] = 0.0;
        cur_parent = idx;
        res.len += 1;
    }
    return n_ext;
}

fn makePrewarmZeros(shape: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, @intCast(shape.len), dt, s));
    return out;
}

/// Under `ZERO_MLX=1`, pre-capture DFlash2 long-context (`cap = capLimit()`, e.g. `2080`, `splits = 43`,
/// `Q = 8`, `eff_drafts = 7`) Solo Draft `NativeGraph`s into `Dflash2GraphCache` for both
/// `has_ring_dep in { false, true }` and `has_sm in { false, true }`, so live decode rounds incur
/// zero cold draft `NativeGraph` capture spikes.
pub fn prewarmSoloDraftGraphs(
    w: *const Dflash2Weights,
    embed_w: Array,
    lm_head: *const LinearWeight,
    q2_draft_head: ?*const tnx.hint8_decode.Q2G64Weight,
    s: Stream,
) !usize {
    if (!kit.zeroMlxEnabled()) return 0;
    if (!precompiled_graph.isDflash2Enabled() or !precompiled_graph.isAvailableFor(.df2)) return 0;
    const ws = w.s;
    if (!mlx.streamIsGpu(ws) or w.selector == null or noSelectorEnabled()) return 0;
    const cfg = &w.config;
    const n_layers = w.layers.len;
    if (n_layers == 0 or n_layers > Dflash2GroupKvPool.max_pool_layers) return 0;
    if (cfg.sliding_window == 0 or cfg.num_key_value_heads == 0 or cfg.head_dim == 0 or cfg.vocab_size == 0) return 0;

    const base_drafts = maxDraftTokens(cfg.draftCount());
    const tw_base = treeWidth();
    const eff_drafts: usize = if (tw_base > 1) @min(base_drafts, tw_base -| 1) else base_drafts;
    if (eff_drafts == 0) return 0;
    const is_causal = causalEnabled(cfg.is_causal);
    const q_len: u32 = if (is_causal) @intCast(1 + eff_drafts) else cfg.block_size;
    if (q_len == 0 or q_len > max_block_size) return 0;
    if (!fusedAttnSupportedForQ(w, q_len, ws) or !fusedQkvRopeEnabled() or cfg.head_dim % 2 != 0) return 0;

    const t0_ns = precompiled_graph.monoNs();
    const df2_cache = try precompiled_graph.getOrCreateDflash2Cache(@intFromPtr(w), Dflash2State.dflash2Fingerprint(w));
    const count_before = df2_cache.entryCount();

    var tmp_state = try Dflash2State.init(std.heap.c_allocator, w);
    defer tmp_state.deinit();

    const cap = tmp_state.capLimit();
    if (cap == 0 or cap > std.math.maxInt(u32)) return 0;
    const kv_h_c: c_int = @intCast(cfg.num_key_value_heads);
    const hd_c: c_int = @intCast(cfg.head_dim);
    const cap_c: c_int = @intCast(cap);
    const kv_dt = mlx.mlx_array_dtype(w.hidden_norm);

    tmp_state.cap = cap;
    tmp_state.ctx_len = tmp_state.sliding_window;
    tmp_state.head = 0;
    tmp_state.base_pos = 0;
    for (0..n_layers) |li| {
        tmp_state.layers[li].kv_buf = try makePrewarmZeros(&[_]c_int{ 2, kv_h_c, cap_c, hd_c }, kv_dt, ws);
    }

    const skip: usize = if (tmp_state.ctx_len >= tmp_state.sliding_window) 1 else 0;
    const eff_ctx_len: usize = tmp_state.ctx_len - skip;
    if (eff_ctx_len == 0) return 0;
    const ctx_start: usize = (tmp_state.head + skip) % cap;

    var blk_ids: [max_block_size]i32 = @splat(0);
    blk_ids[0] = 0;
    const q_len_u: usize = @intCast(q_len);
    for (1..q_len_u) |bi| blk_ids[bi] = @intCast(cfg.mask_token_id);
    const ids_arr = mlx.mlx_array_new_data(blk_ids[0..q_len_u].ptr, &[_]c_int{@intCast(q_len)}, 1, .int32);
    defer _ = mlx.mlx_array_free(ids_arr);

    const aid_i32: i32 = 0;
    const anchor_id_arr = mlx.mlx_array_new_data(&aid_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(anchor_id_arr);

    const pos_i32: i32 = @intCast(tmp_state.sliding_window);
    const pos_arr = mlx.mlx_array_new_data(&pos_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);

    const hoisted_attn = computeAttnSplitsAndMeta(
        ctx_start,
        eff_ctx_len,
        cap_c,
        @intCast(q_len),
        kv_h_c,
        cfg.sliding_window,
        attnSplitsCfg(),
    );
    defer if (hoisted_attn.meta_arr.ctx != null) {
        _ = mlx.mlx_array_free(hoisted_attn.meta_arr);
    };

    const sm_arr = try makePrewarmZeros(&[_]c_int{@intCast(cfg.vocab_size)}, .bool_, ws);
    defer _ = mlx.mlx_array_free(sm_arr);

    // Ensure any queued lazy replay finishes before defer frees temporary inputs & `tmp_state`.
    defer {
        _ = mlx.mlx_synchronize(ws);
        if (s.ctx != ws.ctx) _ = mlx.mlx_synchronize(s);
    }

    const ring_dep_zero: i32 = 0;
    const prewarm_ring_dep = df2InplaceRingWriteEnabled();
    for ([_]bool{ false, true }) |with_ring_dep| {
        if (with_ring_dep and !prewarm_ring_dep) continue;
        if (with_ring_dep) {
            for (0..n_layers) |li| {
                cmm.freeArr(&tmp_state.layers[li].ring_dep);
                tmp_state.layers[li].ring_dep = mlx.mlx_array_new_data(&ring_dep_zero, &[_]c_int{1}, 1, .int32);
            }
        }
        for ([_]?Array{ null, sm_arr }) |sm_case| {
            _ = try tmp_state.trySoloCandidatesPrecompiledWithPrefix(
                w,
                ids_arr,
                anchor_id_arr,
                pos_arr,
                hoisted_attn.meta_arr,
                hoisted_attn.splits,
                q_len,
                1,
                0,
                0,
                eff_ctx_len,
                embed_w,
                lm_head,
                q2_draft_head,
                sm_case,
                eff_drafts,
                true,
            );
        }
    }

    const count_after = df2_cache.entryCount();
    const compiled = count_after -| count_before;
    const elapsed_ms = @as(f64, @floatFromInt(precompiled_graph.monoNs() -| t0_ns)) / 1e6;
    if (compiled > 0) {
        log.info("[qwen4_hint8] prewarmed DFlash2 solo draft NativeGraphs (cap={d}, splits={d}, Q={d}, eff_drafts={d}, compiled={d}, {d:.1} ms)\n", .{
            cap, hoisted_attn.splits, q_len, eff_drafts, compiled, elapsed_ms,
        });
    }
    return compiled;
}

fn prewarmDflash2Psos(cfg: *const Dflash2Config, sel_opt: ?*const CandidateSelector, s: Stream) !void {
    if (!mlx.streamIsGpu(s)) return;
    const base_drafts = maxDraftTokens(cfg.draftCount());
    const is_causal = causalEnabled(cfg.is_causal);
    const tw_base = treeWidth();
    const eff_base = if (tw_base > 1) @min(base_drafts, tw_base -| 1) else base_drafts;
    if (eff_base == 0) return;
    const q_base: c_int = if (is_causal) @intCast(1 + eff_base) else @intCast(cfg.block_size);

    const mask_mode_base: c_int = if (is_causal) 1 else 0;
    try prewarmDflash2PsosForWidth(cfg, sel_opt, tw_base, eff_base, q_base, mask_mode_base, s);

    const tw_dense = treeWidthDense();
    if (tw_base > 1 and tw_dense >= 2 and tw_dense != tw_base) {
        const eff_dense = @min(base_drafts, tw_dense -| 1);
        if (eff_dense > 0) {
            const q_dense: c_int = if (is_causal) @intCast(1 + eff_dense) else @intCast(cfg.block_size);
            if (eff_dense != eff_base or q_dense != q_base) {
                try prewarmDflash2PsosForWidth(cfg, sel_opt, tw_dense, eff_dense, q_dense, mask_mode_base, s);
            }
        }
    }

    if (chain2Enabled() and tw_base > 1) {
        const c2_prefix: usize = base_drafts + 1;
        const c2_q_u: usize = c2_prefix + base_drafts;
        if (c2_q_u <= 16 and c2_q_u <= cfg.sliding_window) {
            const c2_q: c_int = @intCast(c2_q_u);
            const c2_mask_mode: c_int = if (is_causal) 1 else if (chain2BlockCausalEnabled() and c2_prefix >= 2) @intCast(c2_prefix) else 0;
            try prewarmDflash2PsosForWidth(cfg, sel_opt, chain2MaxW(), base_drafts, c2_q, c2_mask_mode, s);
        }
    }

    if (df2InplaceRingWriteEnabled()) {
        const hkv: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        if (hkv > 0 and hd > 0 and hd <= 1024) {
            const kv_buf_pw = try makePrewarmZeros(&[_]c_int{ 2, hkv, 64, hd }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(kv_buf_pw);
            try mlx.check(mlx.mlx_array_eval(kv_buf_pw));
            const kv_in_pw = try makePrewarmZeros(&[_]c_int{ 2, hkv, 1, hd }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(kv_in_pw);
            const dep_zero_pw: i32 = 0;
            const dep_in_pw = mlx.mlx_array_new_data(&dep_zero_pw, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(dep_in_pw);
            const meta_vals_pw = [4]i32{ 0, 1, 64, 0 };
            const meta_pw = mlx.mlx_array_new_data(&meta_vals_pw, &[_]c_int{4}, 1, .int32);
            defer _ = mlx.mlx_array_free(meta_pw);
            const dep_out_pw = try dflashRingWriteInplace(kv_in_pw, kv_buf_pw, dep_in_pw, meta_pw, hkv, hd, 1, s);
            defer _ = mlx.mlx_array_free(dep_out_pw);
            try mlx.check(mlx.mlx_array_eval(dep_out_pw));
        }
    }
    if (!kit.zeroMlxEnabled()) {
        _ = mlx.mlx_clear_cache();
    }
}

fn prewarmDflash2PsosForWidth(
    cfg: *const Dflash2Config,
    sel_opt: ?*const CandidateSelector,
    tw: usize,
    eff_drafts: usize,
    q_len: c_int,
    attn_mask_mode: c_int,
    s: Stream,
) !void {
    const h_dim: c_int = @intCast(cfg.hidden_size);
    const hq: c_int = @intCast(cfg.num_attention_heads);
    const hkv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const inter: c_int = @intCast(cfg.intermediate_size);
    const dt: mlx.mlx_dtype = .bfloat16;

    var free_list: [96]Array = @splat(.{ .ctx = null });
    var free_n: usize = 0;
    defer for (free_list[0..free_n]) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    var eval_list: [64]Array = @splat(.{ .ctx = null });
    var eval_n: usize = 0;

    if ((fusedConvEnabled() or fusedConvNormEnabled()) and cfg.conv_kernel_size > 0) {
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

            if (try dynConvV2Fused(x_pw, d_pw, b_pw, x_pw, 0, cfg.conv_kernel_size, cfg.conv_group_size, s)) |y0| {
                free_list[free_n] = y0;
                free_n += 1;
                eval_list[eval_n] = y0;
                eval_n += 1;
            }
            if (fusedConvNormEnabled() and h_dim <= 4096) {
                const nw_conv_pw = try makePrewarmZeros(&[_]c_int{h_dim}, dt, s);
                free_list[free_n] = nw_conv_pw;
                free_n += 1;
                if (try dynConvFinishAddRmsNormV2Batch(x_pw, d_pw, b_pw, x_pw, nw_conv_pw, cfg.rms_norm_eps, cfg.conv_kernel_size, cfg.conv_group_size, q_len, s)) |fin_pw| {
                    free_list[free_n] = fin_pw.res;
                    free_n += 1;
                    eval_list[eval_n] = fin_pw.res;
                    eval_n += 1;
                    free_list[free_n] = fin_pw.normed;
                    free_n += 1;
                    eval_list[eval_n] = fin_pw.normed;
                    eval_n += 1;
                }
            } else if (try dynConvV2Fused(x_pw, d_pw, b_pw, x_pw, 1, cfg.conv_kernel_size, cfg.conv_group_size, s)) |y1| {
                free_list[free_n] = y1;
                free_n += 1;
                eval_list[eval_n] = y1;
                eval_n += 1;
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
        const qkv_b_out = try dflashQkvNormRopeBatch(qkv_pw, nw_pw, nw_pw, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, cfg.rope_theta, &[_]usize{64}, q_len, cfg.rope_traditional, s);
        inline for (.{ qkv_b_out.q, qkv_b_out.k, qkv_b_out.v }) |arr| {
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

    const q_len_u32: u32 = @intCast(q_len);
    if ((naxAttnActiveForQ(q_len_u32) or fusedAttnEnabled()) and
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
        const use_nax_pw = naxAttnActiveForQ(q_len_u32) and tnx.nax() and hd == 128 and q_len <= 16;
        const a_out = if (use_nax_pw)
            try dflashAttnImplDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, attn_mask_mode, true, null, null, s)
        else if (fusedAttnEnabled() and q_len <= 8)
            try dflashAttnImplDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, attn_mask_mode, false, null, null, s)
        else
            null;
        if (a_out) |ao| {
            free_list[free_n] = ao;
            free_n += 1;
            eval_list[eval_n] = ao;
            eval_n += 1;
        }
        if (attnSplitsCfg() != 1 and (use_nax_pw or (fusedAttnEnabled() and q_len <= 8))) {
            const a_sp = try dflashAttnImplDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, attn_mask_mode, use_nax_pw, 1, null, s);
            free_list[free_n] = a_sp;
            free_n += 1;
            eval_list[eval_n] = a_sp;
            eval_n += 1;
        }
        if (df2InplaceRingWriteEnabled() and (use_nax_pw or (fusedAttnEnabled() and q_len <= 8))) {
            const dep_zero: i32 = 0;
            const dep_pw = mlx.mlx_array_new_data(&dep_zero, &[_]c_int{1}, 1, .int32);
            free_list[free_n] = dep_pw;
            free_n += 1;
            const a_dep = try dflashAttnImplDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, attn_mask_mode, use_nax_pw, null, dep_pw, s);
            free_list[free_n] = a_dep;
            free_n += 1;
            eval_list[eval_n] = a_dep;
            eval_n += 1;
            if (attnSplitsCfg() != 1) {
                const a_dep_sp = try dflashAttnImplDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, 0, 32, cfg.sliding_window, attn_mask_mode, use_nax_pw, 1, dep_pw, s);
                free_list[free_n] = a_dep_sp;
                free_n += 1;
                eval_list[eval_n] = a_dep_sp;
                eval_n += 1;
            }
        }
        if (kit.zeroMlxEnabled() and (use_nax_pw or (fusedAttnEnabled() and q_len <= 8))) {
            const full_ctx: c_int = @intCast(if (cfg.sliding_window > 1) cfg.sliding_window - 1 else 1);
            const full_sk = computeSplitsAndKps(full_ctx + q_len, hkv, attnSplitsCfg());
            if (full_sk.splits > 2) {
                const meta_full_vals = [_]i32{ 0, 32, 64, full_sk.kps, @intCast(cfg.sliding_window) };
                const meta_full_pw = mlx.mlx_array_new_data(&meta_full_vals, &[_]c_int{5}, 1, .int32);
                free_list[free_n] = meta_full_pw;
                free_n += 1;
                const a_full = try dflashAttnWithMetaSplitsDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, meta_full_pw, full_sk.splits, attn_mask_mode, use_nax_pw, null, s);
                free_list[free_n] = a_full;
                free_n += 1;
                eval_list[eval_n] = a_full;
                eval_n += 1;
                if (df2InplaceRingWriteEnabled()) {
                    const dep_zero_f: i32 = 0;
                    const dep_full_pw = mlx.mlx_array_new_data(&dep_zero_f, &[_]c_int{1}, 1, .int32);
                    free_list[free_n] = dep_full_pw;
                    free_n += 1;
                    const a_full_dep = try dflashAttnWithMetaSplitsDepMode(q_pw, kb_pw, kb_pw, kc_pw, kc_pw, meta_full_pw, full_sk.splits, attn_mask_mode, use_nax_pw, dep_full_pw, s);
                    free_list[free_n] = a_full_dep;
                    free_n += 1;
                    eval_list[eval_n] = a_full_dep;
                    eval_n += 1;
                }
            }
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
                const gb_out = try greedySelectFusedBatch(cands_pw, unary_pw, hp_pw, sel.predecessor_codebook, sel.successor_codebook, &[_]u32{0}, eff_drafts, k, s);
                free_list[free_n] = gb_out;
                free_n += 1;
                eval_list[eval_n] = gb_out;
                eval_n += 1;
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
        if (sampleDraftEnabled() and k > 0 and k <= 64) {
            const sc_ids = try makePrewarmZeros(&[_]c_int{ 1, @intCast(eff_drafts), @intCast(k) }, .int32, s);
            free_list[free_n] = sc_ids;
            free_n += 1;
            const sc_probs = try makePrewarmZeros(&[_]c_int{ 1, @intCast(eff_drafts), @intCast(k) }, .float32, s);
            free_list[free_n] = sc_probs;
            free_n += 1;
            const sc_out = try dflashScatterProbsFused(sc_ids, sc_probs, cfg.vocab_size, s);
            free_list[free_n] = sc_out;
            free_n += 1;
            eval_list[eval_n] = sc_out;
            eval_n += 1;
        }
    }

    if (eval_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(eval_list[0..eval_n].ptr, eval_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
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

fn sliceLastAxisPrefix(a: Array, stop: usize, s: Stream) !Array {
    const shape = mlx.getShape(a);
    if (shape.len == 0 or shape.len > 4) return error.UnsupportedSamplerRank;
    var lo = [_]c_int{ 0, 0, 0, 0 };
    var hi: [4]c_int = undefined;
    const st = [_]c_int{ 1, 1, 1, 1 };
    for (shape, 0..) |dim, idx| {
        hi[idx] = if (idx == shape.len - 1) @intCast(stop) else dim;
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, a, &lo, shape.len, &hi, shape.len, &st, shape.len, s));
    return out;
}

/// Apply host-matched `top_k` -> `top_p` -> `min_p` filtering along the last axis of `logits`.
/// Works on 1D..4D float arrays (`[M, W]`, `[B, S, W]`, etc.) without mutating `logits`.
pub fn filterLogitsTopKTopPMinP(logits: Array, top_k: u32, top_p: f32, min_p: f32, s: Stream) !Array {
    const shape = mlx.getShape(logits);
    if (shape.len == 0 or shape.len > 4) return error.UnsupportedSamplerRank;
    const w_c = shape[shape.len - 1];
    if (w_c <= 0) return error.InvalidLogitsShape;
    const w: usize = @intCast(w_c);

    const has_top_k = top_k > 0 and @as(usize, top_k) < w;
    const has_top_p = top_p < 1.0;
    const has_min_p = min_p > 0.0;
    if (!has_top_k and !has_top_p and !has_min_p) return try cmm.cloneArr(logits);

    var current = try cmm.cloneArr(logits);
    errdefer _ = mlx.mlx_array_free(current);

    if (has_top_k or has_top_p) {
        var neg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(neg);
        try mlx.check(mlx.mlx_negative(&neg, current, s));

        var ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids);
        try mlx.check(mlx.mlx_argsort_axis(&ids, neg, -1, s));

        const keep_ids = if (has_top_k)
            try sliceLastAxisPrefix(ids, @as(usize, top_k), s)
        else
            try cmm.cloneArr(ids);
        defer _ = mlx.mlx_array_free(keep_ids);

        var zeros = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zeros);
        try mlx.check(mlx.mlx_zeros(&zeros, shape.ptr, shape.len, .bool_, s));

        var mask = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mask);
        if (has_top_p) {
            var vals = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(vals);
            try mlx.check(mlx.mlx_take_along_axis(&vals, current, keep_ids, -1, s));

            var vals_f32 = vals;
            var vals_f32_owned = false;
            defer if (vals_f32_owned) {
                _ = mlx.mlx_array_free(vals_f32);
            };
            if (mlx.mlx_array_dtype(vals) != .float32) {
                var vf = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(vf);
                try mlx.check(mlx.mlx_astype(&vf, vals, .float32, s));
                vals_f32 = vf;
                vals_f32_owned = true;
            }

            var probs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(probs);
            try mlx.check(mlx.mlx_softmax_axis(&probs, vals_f32, -1, true, s));

            var above = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(above);
            try mlx.check(mlx.mlx_cumsum_axis(&above, probs, -1, false, false, mlx.mlx_optional_dtype.none(), s));

            const thresh_p = mlx.mlx_array_new_float(@max(top_p, std.math.floatMin(f32)));
            defer _ = mlx.mlx_array_free(thresh_p);
            var in_nuc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(in_nuc);
            try mlx.check(mlx.mlx_less(&in_nuc, above, thresh_p, s));

            try mlx.check(mlx.mlx_put_along_axis(&mask, zeros, keep_ids, in_nuc, -1, s));
        } else {
            const true_val = mlx.mlx_array_new_bool(true);
            defer _ = mlx.mlx_array_free(true_val);
            try mlx.check(mlx.mlx_put_along_axis(&mask, zeros, keep_ids, true_val, -1, s));
        }

        const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_where(&next, mask, current, neg_inf, s));
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    if (has_min_p) {
        var max_logits = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(max_logits);
        try mlx.check(mlx.mlx_max_axis(&max_logits, current, -1, true, s));

        const log_min_p = mlx.mlx_array_new_float(@log(min_p));
        defer _ = mlx.mlx_array_free(log_min_p);
        var thresh_m = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(thresh_m);
        try mlx.check(mlx.mlx_add(&thresh_m, max_logits, log_min_p, s));

        var keep_min = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(keep_min);
        try mlx.check(mlx.mlx_greater_equal(&keep_min, current, thresh_m, s));

        const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(neg_inf);
        var next = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next);
        try mlx.check(mlx.mlx_where(&next, keep_min, current, neg_inf, s));
        _ = mlx.mlx_array_free(current);
        current = next;
    }

    return current;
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

test "qwen4_hint8: dflash2 batchAttnEnabled default and computeSplitsAndKps" {
    try testing.expect(!batchAttnEnabled());
    if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_BATCH_SPLITS_FIX") == null) {
        try testing.expect(!batchSplitsFixEnabled());
    }
    const sk_sp = computeSplitsAndKps(24, 2, 0);
    try testing.expectEqual(@as(c_int, 1), sk_sp.splits);
    try testing.expectEqual(@as(c_int, 32), sk_sp.kps);

    const sk_forced = computeSplitsAndKps(2056, 2, 1);
    try testing.expectEqual(@as(c_int, 1), sk_forced.splits);
    try testing.expect(sk_forced.kps >= 2056);

    const sk_multi = computeSplitsAndKps(1024, 2, 0);
    try testing.expect(sk_multi.splits > 1);

    const sk_b16 = computeSplitsAndKpsForBatch(2056, 2, 16, 0);
    try testing.expectEqual(@as(c_int, 4), sk_b16.splits);
    try testing.expectEqual(@as(c_int, 528), sk_b16.kps);

    const sk_b16_sp = computeSplitsAndKpsForBatch(24, 2, 16, 0);
    try testing.expectEqual(@as(c_int, 1), sk_b16_sp.splits);
    try testing.expectEqual(@as(c_int, 32), sk_b16_sp.kps);

    const sk_b16_forced = computeSplitsAndKpsForBatch(2056, 2, 16, 1);
    try testing.expectEqual(@as(c_int, 1), sk_b16_forced.splits);
    try testing.expect(sk_b16_forced.kps >= 2056);
}

test "gpu-q4h8: dflash2 appendContextBatch parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const H = struct {
        fn makeRandBf16(seed: u64, shape: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeH8(seed: u64, rows: c_int, cols: c_int, sc: f32, st: Stream) !LinearWeight {
            const wt = try makeRandBf16(seed, &[_]c_int{ rows, cols }, sc, st);
            defer _ = mlx.mlx_array_free(wt);
            const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
            const q = try tnx.quantizeI8(wt, fmt, .w, st);
            try mlx.check(mlx.mlx_array_eval(q.q));
            try mlx.check(mlx.mlx_array_eval(q.s));
            return .{ .hint8 = .{ .q = q.q, .s = q.s, .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) } };
        }

        fn readF32(arr: Array, st: Stream) ![]f32 {
            var f32_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32_a);
            try mlx.check(mlx.mlx_astype(&f32_a, arr, .float32, st));
            var c_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_a);
            try mlx.check(mlx.mlx_contiguous(&c_a, f32_a, false, st));
            try mlx.check(mlx.mlx_array_eval(c_a));
            const n = mlx.mlx_array_size(c_a);
            const ptr = mlx.mlx_array_data_float32(c_a) orelse return error.Unreadable;
            const out = try std.heap.c_allocator.alloc(f32, n);
            @memcpy(out, ptr[0..n]);
            return out;
        }

        fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
            var m: f32 = 0;
            for (a, b) |x, y| {
                const d = @abs(x - y);
                if (d > m) m = d;
            }
            return m;
        }
    };

    const hid: c_int = 2048;
    const n_heads: c_int = 16;
    const n_kv: c_int = 2;
    const hd: c_int = 128;
    const inter: c_int = 1024;
    const vocab: c_int = 2048;
    const win: u32 = 64;
    const cfg: Dflash2Config = .{
        .hidden_size = @intCast(hid),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 2,
        .num_attention_heads = @intCast(n_heads),
        .num_key_value_heads = @intCast(n_kv),
        .head_dim = @intCast(hd),
        .intermediate_size = @intCast(inter),
        .sliding_window = win,
        .block_size = 8,
        .num_target_layers = 2,
    };

    var layers_df: [2]Dflash2Layer = undefined;
    for (0..2) |li| {
        const b_s = 52100 + @as(u64, li) * 10;
        layers_df[li] = .{
            .input_layernorm = try H.makeRandBf16(b_s + 1, &[_]c_int{hid}, 0.5, s),
            .post_attention_layernorm = try H.makeRandBf16(b_s + 2, &[_]c_int{hid}, 0.5, s),
            .qkv_proj = .{ .bf16 = .{ .ctx = null } },
            .kv_proj = try H.makeH8(b_s + 3, 2 * n_kv * hd, hid, 0.04, s),
            .o_proj = .{ .bf16 = .{ .ctx = null } },
            .q_norm = .{ .ctx = null },
            .k_norm = try H.makeRandBf16(b_s + 4, &[_]c_int{hd}, 0.5, s),
            .gate_up_proj = .{ .bf16 = .{ .ctx = null } },
            .mlp_down = .{ .bf16 = .{ .ctx = null } },
        };
    }
    defer for (&layers_df) |*ly| ly.deinit();

    var df_w: Dflash2Weights = .{
        .allocator = alloc,
        .config = cfg,
        .s = s,
        .fc = try H.makeH8(52001, hid, 2 * hid, 0.04, s),
        .hidden_norm = try H.makeRandBf16(52002, &[_]c_int{hid}, 0.5, s),
        .norm = try H.makeRandBf16(52003, &[_]c_int{hid}, 0.5, s),
        .layers = &layers_df,
    };
    defer {
        var fc_m = df_w.fc;
        fc_m.deinit();
        cmm.freeArr(&df_w.hidden_norm);
        cmm.freeArr(&df_w.norm);
    }

    const prev_fused = g_fused_ctx_kv_flag.swap(2, .monotonic);
    defer _ = g_fused_ctx_kv_flag.swap(prev_fused, .monotonic);

    // 4 lanes with differing p0s (empty, partial, boundary, wrapped ring) and write_n_k = (1, 2, 1, 2).
    const write_ns = [_]usize{ 1, 2, 1, 2 };
    const p0s = [_]usize{ 0, 12, 63, 127 };

    for ([_]u8{ 2, 1 }) |fused_mode| {
        _ = g_fused_ctx_kv_flag.swap(fused_mode, .monotonic);

        var seq_states: [4]Dflash2State = undefined;
        var bat_states: [4]Dflash2State = undefined;
        var bat_ptrs: [4]*Dflash2State = undefined;
        for (0..4) |bi| {
            seq_states[bi] = try Dflash2State.init(alloc, &df_w);
            bat_states[bi] = try Dflash2State.init(alloc, &df_w);
            bat_ptrs[bi] = &bat_states[bi];
        }
        defer for (0..4) |bi| {
            seq_states[bi].deinit();
            bat_states[bi].deinit();
        };

        // Pre-populate initial context identically in seq and bat states.
        const init_chunks = [_][]const usize{
            &.{},
            &.{12},
            &.{63},
            &.{ 64, 63 },
        };
        for (0..4) |bi| {
            var pos_cur: usize = 0;
            for (init_chunks[bi], 0..) |clen, ci| {
                const c0 = try H.makeRandBf16(53000 + @as(u64, bi) * 100 + @as(u64, ci) * 2, &[_]c_int{ 1, @intCast(clen), hid }, 0.2, s);
                defer _ = mlx.mlx_array_free(c0);
                const c1 = try H.makeRandBf16(53001 + @as(u64, bi) * 100 + @as(u64, ci) * 2, &[_]c_int{ 1, @intCast(clen), hid }, 0.2, s);
                defer _ = mlx.mlx_array_free(c1);
                try seq_states[bi].appendContext(&df_w, &[_]Array{ c0, c1 }, pos_cur);
                try bat_states[bi].appendContext(&df_w, &[_]Array{ c0, c1 }, pos_cur);
                pos_cur += clen;
            }
            try testing.expectEqual(p0s[bi], seq_states[bi].absLen());
            try testing.expectEqual(p0s[bi], bat_states[bi].absLen());
        }

        var caps_arr: [4][2]Array = @splat(@splat(.{ .ctx = null }));
        defer for (0..4) |bi| {
            for (0..2) |ci| cmm.freeArr(&caps_arr[bi][ci]);
        };
        var lane_cap_slices: [4][]const Array = undefined;
        for (0..4) |bi| {
            const wn: c_int = @intCast(write_ns[bi]);
            caps_arr[bi][0] = try H.makeRandBf16(54000 + @as(u64, bi) * 2, &[_]c_int{ 1, wn, hid }, 0.2, s);
            caps_arr[bi][1] = try H.makeRandBf16(54001 + @as(u64, bi) * 2, &[_]c_int{ 1, wn, hid }, 0.2, s);
            lane_cap_slices[bi] = caps_arr[bi][0..2];
            try seq_states[bi].appendContext(&df_w, lane_cap_slices[bi], p0s[bi]);
        }

        try Dflash2State.appendContextBatch(&bat_ptrs, &df_w, &lane_cap_slices, &p0s, s);

        for (0..4) |bi| {
            try testing.expectEqual(seq_states[bi].ctx_len, bat_states[bi].ctx_len);
            try testing.expectEqual(seq_states[bi].head, bat_states[bi].head);
            try testing.expectEqual(seq_states[bi].cap, bat_states[bi].cap);
            try testing.expectEqual(seq_states[bi].base_pos, bat_states[bi].base_pos);
            for (0..df_w.layers.len) |li| {
                const sf = try H.readF32(seq_states[bi].layers[li].kv_buf, s);
                defer alloc.free(sf);
                const bf = try H.readF32(bat_states[bi].layers[li].kv_buf, s);
                defer alloc.free(bf);
                try testing.expectEqual(sf.len, bf.len);
                const md = H.maxAbsDiff(sf, bf);
                try testing.expectEqual(@as(f32, 0.0), md);
            }
        }
    }
}

test "gpu-q4h8: dflash2 card Q2 top-32 sampled draft validity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const H = struct {
        fn makeRandBf16(seed_v: u64, shape: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed_v);
            const rnd = prng.random();
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*val| val.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeH8(seed_v: u64, rows: c_int, cols: c_int, sc: f32, st: Stream) !LinearWeight {
            const wt = try makeRandBf16(seed_v, &[_]c_int{ rows, cols }, sc, st);
            defer _ = mlx.mlx_array_free(wt);
            const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
            const q = try tnx.quantizeI8(wt, fmt, .w, st);
            try mlx.check(mlx.mlx_array_eval(q.q));
            try mlx.check(mlx.mlx_array_eval(q.s));
            return .{ .hint8 = .{ .q = q.q, .s = q.s, .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) } };
        }
    };

    const prev_q2 = g_card_q2_draft_flag.swap(2, .monotonic);
    defer _ = g_card_q2_draft_flag.swap(prev_q2, .monotonic);

    const hid: c_int = 2048;
    const vocab: c_int = 2048;
    const vocab_u: usize = @intCast(vocab);
    const eff: usize = 4;
    const cfg: Dflash2Config = .{
        .hidden_size = @intCast(hid),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 1,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 128,
        .intermediate_size = 1024,
        .sliding_window = 64,
        .block_size = 8,
        .num_target_layers = 1,
    };

    var lm_head = try H.makeH8(71001, vocab, hid, 0.05, s);
    defer lm_head.deinit();
    var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(lm_head.hint8.q, lm_head.hint8.s, s);
    defer q2w.deinit();
    try mlx.check(mlx.mlx_array_eval(q2w.q));
    try mlx.check(mlx.mlx_array_eval(q2w.s));
    try mlx.check(mlx.mlx_array_eval(q2w.b));

    const df_w: Dflash2Weights = .{
        .allocator = alloc,
        .config = cfg,
        .s = s,
        .fc = .{ .bf16 = .{ .ctx = null } },
        .hidden_norm = .{ .ctx = null },
        .norm = .{ .ctx = null },
        .layers = &.{},
        .selector = null,
    };

    const draft_hidden = try H.makeRandBf16(71002, &[_]c_int{ 1, @intCast(eff), hid }, 0.35, s);
    defer _ = mlx.mlx_array_free(draft_hidden);

    const anchors = [_]u32{131};
    const sms = [_]?Array{null};
    const temps = [_]f32{0.85};
    const seed_val: u64 = 0x5A17D204;

    var toks1: [1][max_block_size]u32 = @splat(@splat(0));
    var lens1: [1]usize = .{0};
    var probs1: [1]Array = .{.{ .ctx = null }};
    defer cmm.freeArr(&probs1[0]);

    var toks2: [1][max_block_size]u32 = @splat(@splat(0));
    var lens2: [1]usize = .{0};
    var probs2: [1]Array = .{.{ .ctx = null }};
    defer cmm.freeArr(&probs2[0]);

    try Dflash2State.sampleDraftFromHiddenBatch(&df_w, draft_hidden, &anchors, &lm_head, &q2w, &sms, &temps, seed_val, eff, &toks1, &lens1, &probs1);
    try Dflash2State.sampleDraftFromHiddenBatch(&df_w, draft_hidden, &anchors, &lm_head, &q2w, &sms, &temps, seed_val, eff, &toks2, &lens2, &probs2);

    try testing.expectEqual(eff, lens1[0]);
    try testing.expectEqual(eff, lens2[0]);
    try testing.expectEqualSlices(u32, toks1[0][0..eff], toks2[0][0..eff]);

    try mlx.check(mlx.mlx_array_eval(probs1[0]));
    try mlx.check(mlx.mlx_array_eval(probs2[0]));
    const sh1 = mlx.getShape(probs1[0]);
    try testing.expectEqual(@as(usize, 2), sh1.len);
    try testing.expectEqual(@as(c_int, @intCast(eff)), sh1[0]);
    try testing.expectEqual(vocab, sh1[1]);
    try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(probs1[0]));

    const p1 = mlx.mlx_array_data_float32(probs1[0]) orelse return error.Unreadable;
    const p2 = mlx.mlx_array_data_float32(probs2[0]) orelse return error.Unreadable;
    for (0..eff) |di| {
        var row_sum: f64 = 0.0;
        var nonzero_cnt: usize = 0;
        for (0..vocab_u) |col_j| {
            const idx = di * vocab_u + col_j;
            const v1 = p1[idx];
            const v2 = p2[idx];
            try testing.expect(std.math.isFinite(v1));
            try testing.expect(v1 >= 0.0);
            try testing.expectEqual(@as(u32, @bitCast(v1)), @as(u32, @bitCast(v2)));
            if (v1 > 0.0) nonzero_cnt += 1;
            row_sum += @as(f64, v1);
        }
        try testing.expectApproxEqAbs(@as(f64, 1.0), row_sum, 1e-4);
        try testing.expect(nonzero_cnt >= 1 and nonzero_cnt <= 32);
        const tok_i = toks1[0][di];
        try testing.expect(tok_i < vocab_u);
        try testing.expect(p1[di * vocab_u + tok_i] > 0.0);
    }
}

test "qwen4_hint8: dflash2 overlap is on by default and MLX_SERVE_QWEN4_DFLASH2_OVERLAP=0 turns it off" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const name = "MLX_SERVE_QWEN4_DFLASH2_OVERLAP";
    const prev_flag = g_overlap_flag.swap(0, .monotonic);
    defer _ = g_overlap_flag.swap(prev_flag, .monotonic);
    const prev_env: ?[:0]u8 = if (std.c.getenv(name)) |raw| try testing.allocator.dupeSentinel(u8, std.mem.span(raw), 0) else null;
    defer {
        if (prev_env) |v| {
            _ = env.setenv(name, v.ptr, 1);
            testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }

    const cases = [_]struct { val: ?[*:0]const u8, on: bool }{
        .{ .val = null, .on = true },
        .{ .val = "", .on = true },
        .{ .val = "0", .on = false },
        .{ .val = "1", .on = true },
    };
    for (cases) |c| {
        if (c.val) |v| _ = env.setenv(name, v, 1) else _ = env.unsetenv(name);
        g_overlap_flag.store(0, .monotonic);
        try testing.expectEqual(c.on, overlapEnabled());
        // The ring grows to the window plus the padded-write gap exactly while the overlap is on.
        var st: Dflash2State = undefined;
        st.sliding_window = 2048;
        try testing.expectEqual(@as(usize, 2048) + (if (c.on) overlap_pad_rows else 0), st.capLimit());
    }
}

test "qwen4_hint8: dflash2 overlap short-context env, ring headroom, paddedWriteFits, advancePadded, and splits guard" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const name = "MLX_SERVE_QWEN4_DFLASH2_OVERLAP_SHORT_CTX";
    const prev_ov = setOverlapOverrideForTest(2);
    defer _ = setOverlapOverrideForTest(prev_ov);
    const prev_sc = setOverlapShortCtxOverrideForTest(0);
    defer _ = setOverlapShortCtxOverrideForTest(prev_sc);
    const prev_env: ?[:0]u8 = if (std.c.getenv(name)) |raw| try testing.allocator.dupeSentinel(u8, std.mem.span(raw), 0) else null;
    defer {
        if (prev_env) |v| {
            _ = env.setenv(name, v.ptr, 1);
            testing.allocator.free(v);
        } else _ = env.unsetenv(name);
    }

    // 1. Env parsing (default OFF).
    const env_cases = [_]struct { val: ?[*:0]const u8, on: bool }{
        .{ .val = null, .on = false },
        .{ .val = "", .on = false },
        .{ .val = "0", .on = false },
        .{ .val = "false", .on = false },
        .{ .val = "1", .on = true },
        .{ .val = "true", .on = true },
    };
    for (env_cases) |ec| {
        if (ec.val) |v| _ = env.setenv(name, v, 1) else _ = env.unsetenv(name);
        _ = setOverlapShortCtxOverrideForTest(0);
        try testing.expectEqual(ec.on, overlapShortCtxEnabled());
    }

    var dummy_marker: u8 = 0;
    var dummy_layers = [_]LayerKv{.{ .kv_buf = .{ .ctx = @ptrCast(&dummy_marker) } }};

    // 2. Ring headroom in computeAppendRingGeom: OFF vs ON.
    _ = setOverlapShortCtxOverrideForTest(1); // OFF
    {
        var st: Dflash2State = .{
            .allocator = testing.allocator,
            .layers = &dummy_layers,
            .sliding_window = 2048,
        };
        const g256 = st.computeAppendRingGeom(256, 0);
        try testing.expectEqual(@as(usize, 256), g256.next_cap);
        try testing.expectEqual(@as(usize, 256), g256.next_len);
        st.cap = g256.next_cap;
        st.ctx_len = g256.next_len;
        // OFF: short-ctx paddedWriteFits must stay false even if cap had room.
        st.cap = 512;
        try testing.expect(!st.paddedWriteFits(8));
    }

    _ = setOverlapShortCtxOverrideForTest(2); // ON
    {
        var st: Dflash2State = .{
            .allocator = testing.allocator,
            .layers = &dummy_layers,
            .sliding_window = 2048,
        };
        // Short prompt 10t -> cap=256 (headroom=246 >= 32).
        const g10 = st.computeAppendRingGeom(10, 0);
        try testing.expectEqual(@as(usize, 256), g10.next_cap);
        try testing.expect(g10.next_cap >= g10.next_len + overlap_pad_rows);

        // Website 256t -> want_cap=288 -> cap=512 (headroom=256 >= 32, fits from round 1!).
        const g256 = st.computeAppendRingGeom(256, 0);
        try testing.expectEqual(@as(usize, 512), g256.next_cap);
        try testing.expect(g256.next_cap >= g256.next_len + overlap_pad_rows);

        // Near 2048 boundary (2044t) -> cap=2080 (capLimit, headroom=36 >= 32).
        const g2044 = st.computeAppendRingGeom(2044, 0);
        try testing.expectEqual(@as(usize, 2080), g2044.next_cap);
        try testing.expect(g2044.next_cap >= g2044.next_len + overlap_pad_rows);

        // Growth right after short-ctx exhausts cap=512 at ctx_len=509: 1 serial append grows immediately to 1024.
        st.cap = 512;
        st.ctx_len = 509;
        try testing.expect(!st.paddedWriteFits(8));
        const g_grow = st.computeAppendRingGeom(4, 509);
        try testing.expect(g_grow.need_realloc);
        try testing.expectEqual(@as(usize, 1024), g_grow.next_cap);
        try testing.expectEqual(@as(usize, 513), g_grow.next_len);

        // paddedWriteFits when ON: requires ctx_len > 0 and cap >= ctx_len + p_rows.
        st.ctx_len = 0;
        st.cap = 256;
        try testing.expect(!st.paddedWriteFits(8));
        st.ctx_len = 10;
        try testing.expect(st.paddedWriteFits(8));
        st.ctx_len = 250;
        st.cap = 512;
        try testing.expect(st.paddedWriteFits(8));
        st.ctx_len = 2044;
        st.cap = 2080;
        try testing.expect(st.paddedWriteFits(8));
        st.ctx_len = 2048;
        try testing.expect(st.paddedWriteFits(8));
    }

    // 3. advancePadded matches serial computeAppendRingGeom across ctx_len = 10, 250, 2044 -> 2050, and 2048.
    const adv_cases = [_]struct { ctx_len: usize, cap: usize, head: usize, base_pos: usize }{
        .{ .ctx_len = 10, .cap = 256, .head = 0, .base_pos = 0 },
        .{ .ctx_len = 10, .cap = 256, .head = 250, .base_pos = 100 },
        .{ .ctx_len = 250, .cap = 512, .head = 0, .base_pos = 0 },
        .{ .ctx_len = 250, .cap = 512, .head = 500, .base_pos = 0 },
        .{ .ctx_len = 2044, .cap = 2080, .head = 0, .base_pos = 0 },
        .{ .ctx_len = 2044, .cap = 2080, .head = 2070, .base_pos = 0 },
        .{ .ctx_len = 2048, .cap = 2080, .head = 0, .base_pos = 512 },
        .{ .ctx_len = 2048, .cap = 2080, .head = 2075, .base_pos = 512 },
    };
    for (adv_cases) |ac| {
        for (1..9) |l| {
            var padded_st: Dflash2State = .{
                .allocator = testing.allocator,
                .layers = &dummy_layers,
                .ctx_len = ac.ctx_len,
                .head = ac.head,
                .cap = ac.cap,
                .base_pos = ac.base_pos,
                .sliding_window = 2048,
            };
            const serial_g = padded_st.computeAppendRingGeom(l, padded_st.absLen());
            try testing.expect(!serial_g.need_realloc);
            try testing.expect(padded_st.paddedWriteFits(8));
            const padded_write_start = (padded_st.head + padded_st.ctx_len) % padded_st.cap;
            const serial_write_start = (ac.head + ac.ctx_len) % ac.cap;
            try testing.expectEqual(serial_write_start, padded_write_start);

            padded_st.advancePadded(l);
            try testing.expectEqual(serial_g.next_head, padded_st.head);
            try testing.expectEqual(serial_g.next_len, padded_st.ctx_len);
            try testing.expectEqual(serial_g.next_base_pos, padded_st.base_pos);
            try testing.expectEqual(ac.base_pos + ac.ctx_len + l, padded_st.absLen());
        }
    }

    // 4. splits/kps invariance guard (`computeLazyWindowChecked`) for Qwen4 drafter (win=2048, q_len=8, hkv=2, auto splits).
    {
        // ctx_len = 10, p_rows = 8: eff=11..18, total_keys=19..26 -> splits=1, kps=32 (invariant!).
        const w10 = Dflash2State.computeLazyWindowChecked(10, 2048, 8, 8, 2, 0);
        try testing.expect(w10 != null);
        try testing.expectEqual(@as(usize, 0), w10.?.skip);
        try testing.expectEqual(@as(usize, 11), w10.?.eff_ctx_len);
        try testing.expectEqual(@as(c_int, 1), w10.?.splits);
        try testing.expectEqual(@as(c_int, 32), w10.?.kps);

        // ctx_len = 256, p_rows = 8: eff=257..264, total_keys=265..272 -> splits=9, kps=32 (invariant!).
        const w256 = Dflash2State.computeLazyWindowChecked(256, 2048, 8, 8, 2, 0);
        try testing.expect(w256 != null);
        try testing.expectEqual(@as(c_int, 9), w256.?.splits);
        try testing.expectEqual(@as(c_int, 32), w256.?.kps);

        // ctx_len = 275, p_rows = 8: eff=276..283, total_keys=284..291 straddles 288->289 (splits 9->10): MUST reject!
        try testing.expect(Dflash2State.computeLazyWindowChecked(275, 2048, 8, 8, 2, 0) == null);

        // ctx_len = 280, p_rows = 8: eff=281..288, total_keys=289..296 -> splits=10 (NOT 9!), kps=32 (invariant!).
        const w280 = Dflash2State.computeLazyWindowChecked(280, 2048, 8, 8, 2, 0);
        try testing.expect(w280 != null);
        try testing.expectEqual(@as(c_int, 10), w280.?.splits);
        try testing.expectEqual(@as(c_int, 32), w280.?.kps);

        // ctx_len = 2039, p_rows = 8: eff=2040..2047, total_keys=2048..2055 straddles kps 32->48 (splits 64->43): MUST reject!
        try testing.expect(Dflash2State.computeLazyWindowChecked(2039, 2048, 8, 8, 2, 0) == null);

        // ctx_len = 2044, p_rows = 8 (crossing 2048 -> 2052): eff=2045..2047, total_keys=2053..2055 -> splits=43, kps=48 (invariant!).
        const w2044 = Dflash2State.computeLazyWindowChecked(2044, 2048, 8, 8, 2, 0);
        try testing.expect(w2044 != null);
        try testing.expectEqual(@as(c_int, 43), w2044.?.splits);
        try testing.expectEqual(@as(c_int, 48), w2044.?.kps);

        // ctx_len = 2048, p_rows = 8 (steady-state): eff=2047, total_keys=2055 -> splits=43, kps=48 (invariant!).
        const w2048 = Dflash2State.computeLazyWindowChecked(2048, 2048, 8, 8, 2, 0);
        try testing.expect(w2048 != null);
        try testing.expectEqual(@as(usize, 1), w2048.?.skip);
        try testing.expectEqual(@as(usize, 2047), w2048.?.eff_ctx_len);
        try testing.expectEqual(@as(c_int, 43), w2048.?.splits);
        try testing.expectEqual(@as(c_int, 48), w2048.?.kps);
    }
}

test "qwen4_hint8: dflash2 NAX wide attention activates strictly for q_len in 9..16" {
    const prev_nax = g_nax_attn_flag.swap(1, .monotonic);
    defer _ = g_nax_attn_flag.swap(prev_nax, .monotonic);
    const prev_wide = g_nax_attn_wide_flag.swap(1, .monotonic);
    defer _ = g_nax_attn_wide_flag.swap(prev_wide, .monotonic);
    const prev_c2 = g_chain2_flag.swap(1, .monotonic);
    defer _ = g_chain2_flag.swap(prev_c2, .monotonic);

    // All OFF: false for all q_len.
    for ([_]u32{ 1, 4, 8, 9, 12, 16, 17 }) |q| {
        try testing.expect(!naxAttnActiveForQ(q));
    }

    // WIDE=1, NAX_ATTN=0, CHAIN2=0: false for q_len <= 8 and q_len > 16; true strictly for 9..16.
    g_nax_attn_wide_flag.store(2, .monotonic);
    for ([_]u32{ 1, 2, 4, 7, 8 }) |q| {
        try testing.expect(!naxAttnActiveForQ(q));
    }
    for ([_]u32{ 9, 10, 12, 15, 16 }) |q| {
        try testing.expect(naxAttnActiveForQ(q));
    }
    try testing.expect(!naxAttnActiveForQ(17));

    // CHAIN2=1, WIDE=0, NAX_ATTN=0: auto-enables NAX wide strictly for q_len in 9..16 (Pass 2 q_len=15).
    g_nax_attn_wide_flag.store(1, .monotonic);
    g_chain2_flag.store(2, .monotonic);
    for ([_]u32{ 1, 4, 8, 17 }) |q| {
        try testing.expect(!naxAttnActiveForQ(q));
    }
    for ([_]u32{ 9, 12, 15, 16 }) |q| {
        try testing.expect(naxAttnActiveForQ(q));
    }
    g_chain2_flag.store(1, .monotonic);

    // NAX_ATTN=1: true for all q_len regardless of WIDE/CHAIN2.
    g_nax_attn_flag.store(2, .monotonic);
    g_nax_attn_wide_flag.store(1, .monotonic);
    for ([_]u32{ 1, 4, 8, 9, 12, 16 }) |q| {
        try testing.expect(naxAttnActiveForQ(q));
    }
}

test "qwen4_hint8: dflash2 conv_bits, chain2, and suffix_ext env defaults and clamps" {
    const EnvApi = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const env_keys = [_][*:0]const u8{
        "MLX_SERVE_QWEN4_DFLASH2_CONV_BITS",
        "MLX_SERVE_QWEN4_DFLASH2_CHAIN2",
        "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_P7",
        "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MIN_STEP7",
        "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W",
        "MLX_SERVE_QWEN4_DFLASH2_CHAIN2_BLOCK_CAUSAL",
        "MLX_SERVE_QWEN4_DFLASH2_SUFFIX_EXT",
    };
    var saved_env: [env_keys.len]?[:0]u8 = @splat(null);
    var saved_n: usize = 0;
    const alloc = std.testing.allocator;
    defer {
        for (env_keys[0..saved_n], saved_env[0..saved_n]) |ek, ev_opt| {
            if (ev_opt) |vz| {
                _ = EnvApi.setenv(ek, vz.ptr, 1);
                alloc.free(vz);
            } else {
                _ = EnvApi.unsetenv(ek);
            }
        }
    }
    for (env_keys, 0..) |ek, ei| {
        if (std.c.getenv(ek)) |raw_v| {
            saved_env[ei] = try alloc.dupeSentinel(u8, std.mem.span(raw_v), 0);
        }
        saved_n += 1;
        _ = EnvApi.unsetenv(ek);
    }

    const prev_cb = setConvQuantBitsOverrideForTest(0);
    const prev_c2 = setChain2OverrideForTest(0);
    const prev_p7 = setChain2MinP7OverrideForTest(std.math.maxInt(u64));
    const prev_s7 = setChain2MinStep7OverrideForTest(std.math.maxInt(u64));
    const prev_mw = setChain2MaxWOverrideForTest(0);
    const prev_bc = setChain2BlockCausalOverrideForTest(0);
    const prev_se = setSuffixExtOverrideForTest(0);
    defer {
        _ = setConvQuantBitsOverrideForTest(prev_cb);
        _ = setChain2OverrideForTest(prev_c2);
        _ = setChain2MinP7OverrideForTest(prev_p7);
        _ = setChain2MinStep7OverrideForTest(prev_s7);
        _ = setChain2MaxWOverrideForTest(prev_mw);
        _ = setChain2BlockCausalOverrideForTest(prev_bc);
        _ = setSuffixExtOverrideForTest(prev_se);
    }

    // Defaults when unset.
    try testing.expectEqual(@as(u32, 16), convQuantBits());
    try testing.expect(!chain2Enabled());
    try testing.expectApproxEqAbs(@as(f64, 0.30), chain2MinP7(), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.70), chain2MinStep7(), 1e-9);
    try testing.expectEqual(@as(usize, 15), chain2MaxW());
    try testing.expect(chain2BlockCausalEnabled());
    try testing.expect(!suffixExtEnabled());

    // parseConvBits + effectiveConvQuantBits K%64 guard.
    try testing.expectEqual(@as(u32, 4), parseConvBits("4"));
    try testing.expectEqual(@as(u32, 8), parseConvBits(" 8 "));
    try testing.expectEqual(@as(u32, 16), parseConvBits("16"));
    try testing.expectEqual(@as(u32, 16), parseConvBits("2"));
    try testing.expectEqual(@as(u32, 16), parseConvBits("invalid"));
    try testing.expectEqual(@as(u32, 4), effectiveConvQuantBits(4, 2048));
    try testing.expectEqual(@as(u32, 8), effectiveConvQuantBits(8, 128));
    try testing.expectEqual(@as(u32, 16), effectiveConvQuantBits(4, 96));
    try testing.expectEqual(@as(u32, 16), effectiveConvQuantBits(8, 32));
    try testing.expectEqual(@as(u32, 16), effectiveConvQuantBits(4, 0));

    // Env clamps.
    _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CONV_BITS", "4", 1);
    _ = setConvQuantBitsOverrideForTest(0);
    try testing.expectEqual(@as(u32, 4), convQuantBits());

    _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W", "4", 1);
    _ = setChain2MaxWOverrideForTest(0);
    try testing.expectEqual(@as(usize, 9), chain2MaxW());

    _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_MAX_W", "25", 1);
    _ = setChain2MaxWOverrideForTest(0);
    try testing.expectEqual(@as(usize, 16), chain2MaxW());

    _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2_BLOCK_CAUSAL", "0", 1);
    _ = setChain2BlockCausalOverrideForTest(0);
    try testing.expect(!chain2BlockCausalEnabled());

    // Boolean parity with config.zig (`true`/`yes`/`on` and `false`/`no`/`off`).
    for ([_][*:0]const u8{ "1", "true", "TRUE", "on", "yes" }) |tv| {
        _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2", tv, 1);
        _ = setChain2OverrideForTest(0);
        try testing.expect(chain2Enabled());
    }
    for ([_][*:0]const u8{ "0", "false", "off", "no" }) |fv| {
        _ = EnvApi.setenv("MLX_SERVE_QWEN4_DFLASH2_CHAIN2", fv, 1);
        _ = setChain2OverrideForTest(0);
        try testing.expect(!chain2Enabled());
    }
}

test "qwen4_hint8: dflash2 selectChain2Leaf and extendTreeFromLeafEv invariants" {
    const prev_sp = setSplashBudgetOverrideForTest(1);
    defer _ = setSplashBudgetOverrideForTest(prev_sp);

    // Construct a Pass-1 9-node tree reaching depth 7 on a high-confidence chain plus 1 depth-1 branch.
    // Nodes: 0(anchor=100) -> 1(101) -> 2(102) -> 3(103) -> 4(104) -> 5(105) -> 6(106) -> 7(107)
    // and 0 -> 8(199) at depth 1.
    var res: Dflash2State.TreeResult = .{ .len = 9 };
    const p1_toks = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 199 };
    const p1_pars = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 0 };
    var p_acc: f64 = 1.0;
    for (0..9) |i| {
        res.tokens[i] = p1_toks[i];
        res.parents[i] = p1_pars[i];
        res.is_stop[i] = false;
        if (i == 0) {
            res.raw_probs[i] = 1.0;
            res.cum_scores[i] = 1.0;
        } else if (i <= 7) {
            res.raw_probs[i] = 0.90;
            p_acc *= 0.90; // at depth 7: 0.9^7 ~= 0.4783 >= 0.30
            res.cum_scores[i] = p_acc;
        } else {
            res.raw_probs[i] = 0.08;
            res.cum_scores[i] = 0.08;
        }
    }

    // Gate rejections: min_p7 too high, min_step7 too high, cap < 8, max_w <= len, stop token on path.
    try testing.expect(selectChain2Leaf(&res, 7, 14, 15, 0.50, 0.70, &.{}) == null);
    try testing.expect(selectChain2Leaf(&res, 7, 14, 15, 0.30, 0.95, &.{}) == null);
    try testing.expect(selectChain2Leaf(&res, 7, 7, 15, 0.30, 0.70, &.{}) == null);
    try testing.expect(selectChain2Leaf(&res, 7, 14, 9, 0.30, 0.70, &.{}) == null);
    try testing.expect(selectChain2Leaf(&res, 7, 14, 15, 0.30, 0.70, &[_]u32{104}) == null);

    // Gate passes and traces exact 8-token prefix [100..107].
    const trig = selectChain2Leaf(&res, 7, 14, 15, 0.30, 0.70, &.{}).?;
    try testing.expectEqual(@as(usize, 7), trig.leaf_idx);
    try testing.expectEqual(@as(usize, 7), trig.leaf_depth);
    try testing.expectEqual(@as(usize, 8), trig.prefix_len);
    try testing.expectEqualSlices(u32, &[_]u32{ 100, 101, 102, 103, 104, 105, 106, 107 }, trig.prefix_tokens[0..8]);

    // A higher-cum_score depth-7 leaf that fails `min_step7` must NOT mask a lower-cum_score depth-7 leaf that passes both gates.
    var res_two = res;
    res_two.tokens[7] = 107;
    res_two.raw_probs[7] = 0.60; // fails min_step7 = 0.70
    res_two.cum_scores[7] = 0.55; // higher cum_score than sibling
    res_two.tokens[9] = 108;
    res_two.parents[9] = 6; // depth 7 sibling of node 7
    res_two.is_stop[9] = false;
    res_two.raw_probs[9] = 0.85; // passes min_step7 = 0.70
    res_two.cum_scores[9] = 0.42; // passes min_p7 = 0.30
    res_two.len = 10;
    const trig2 = selectChain2Leaf(&res_two, 7, 14, 15, 0.30, 0.70, &.{}).?;
    try testing.expectEqual(@as(usize, 9), trig2.leaf_idx);
    try testing.expectEqual(@as(u32, 108), trig2.prefix_tokens[7]);

    // Pass-2 candidates (r=7, k=2): strong linear chain 200->201->202->203(stop)->204...
    // plus weaker branch 210 at step 0.
    const r2: usize = 7;
    const k2: usize = 2;
    var cands2: [r2 * k2]i32 = undefined;
    var probs2: [r2 * k2 * k2]f32 = @splat(0.0);
    for (0..r2) |d| {
        cands2[d * k2 + 0] = @intCast(200 + d);
        cands2[d * k2 + 1] = @intCast(210 + d);
        probs2[(d * k2 + 0) * k2 + 0] = 0.92;
        probs2[(d * k2 + 0) * k2 + 1] = 0.04;
        probs2[(d * k2 + 1) * k2 + 0] = 0.10;
        probs2[(d * k2 + 1) * k2 + 1] = 0.05;
    }

    // Stop token at 203 (4th Pass-2 token, depth 11) must halt expansion below 203.
    var res_stop = res;
    extendTreeFromLeafEv(&res_stop, trig.leaf_idx, trig.leaf_depth, trig.leaf_score, &cands2, &probs2, r2, 7, k2, 15, 3, &[_]u32{203}, 1.0, 1.0, 0.0, 9.0, 2);
    try testing.expect(res_stop.len <= 15);
    var stop_node_idx: ?usize = null;
    var depths_chk: [max_block_size]usize = @splat(0);
    for (1..res_stop.len) |i| {
        const p = res_stop.parents[i];
        try testing.expect(p >= 0 and @as(usize, @intCast(p)) < i);
        depths_chk[i] = depths_chk[@intCast(p)] + 1;
        try testing.expect(depths_chk[i] <= 14);
        if (res_stop.tokens[i] == 203) {
            try testing.expect(res_stop.is_stop[i]);
            stop_node_idx = i;
        }
        // No node may have the stop token as parent.
        if (stop_node_idx) |si| {
            try testing.expect(p != @as(i32, @intCast(si)));
        }
    }
    try testing.expect(stop_node_idx != null);

    // Cap enforcement: cap = 10 -> max_add_depth = 3 -> all depths <= 10 and len <= 15.
    var res_cap = res;
    extendTreeFromLeafEv(&res_cap, trig.leaf_idx, trig.leaf_depth, trig.leaf_score, &cands2, &probs2, r2, 3, k2, 15, 2, &.{}, 1.0, 1.0, 0.0, 9.0, 2);
    try testing.expect(res_cap.len <= 15);
    var max_d_cap: usize = 0;
    for (1..res_cap.len) |i| {
        const p = res_cap.parents[i];
        try testing.expect(p >= 0 and @as(usize, @intCast(p)) < i);
        depths_chk[i] = depths_chk[@intCast(p)] + 1;
        if (depths_chk[i] > max_d_cap) max_d_cap = depths_chk[i];
        // No duplicate sibling tokens.
        for (1..i) |j| {
            if (res_cap.parents[j] == p) try testing.expect(res_cap.tokens[j] != res_cap.tokens[i]);
        }
    }
    try testing.expectEqual(@as(usize, 10), max_d_cap);
}

test "qwen4_hint8: dflash2 SuffixRing 4-gram lookup and extendTreeWithSuffix invariants" {
    var ring: SuffixRing = .{};
    // Push 5000 tokens to force ring wrap-around past capacity (4096).
    for (0..5000) |i| {
        ring.push(@intCast(1000 + i));
    }
    try testing.expectEqual(SuffixRing.capacity, ring.len);
    try testing.expectEqual(@as(u32, 1000 + (5000 - SuffixRing.capacity)), ring.at(0));
    try testing.expectEqual(@as(u32, 5999), ring.at(SuffixRing.capacity - 1));

    // Append two occurrences of 4-gram [42, 43, 44, 45]:
    // older -> [701, 702], newer -> [801, 802, 999, 804], plus trailing [42, 43, 44, 45] at very end (no continuation -> must skip!).
    ring.pushSlice(&[_]u32{ 42, 43, 44, 45, 701, 702, 10, 11, 42, 43, 44, 45, 801, 802, 999, 804, 42, 43, 44, 45 });
    var out_buf: [8]u32 = undefined;
    // Stops at 999 (before appending stop token), picks MORE recent [801, 802] instead of [701, 702], skips trailing self-end.
    const got_n = ring.findContinuation4Gram(.{ 42, 43, 44, 45 }, &[_]u32{999}, &out_buf);
    try testing.expectEqual(@as(usize, 2), got_n);
    try testing.expectEqualSlices(u32, &[_]u32{ 801, 802 }, out_buf[0..2]);

    // If a 4-gram appears ONLY at the very end of the ring (zero tokens after it), returns 0 (no self-overlap).
    ring.pushSlice(&[_]u32{ 888, 889, 890, 891 });
    try testing.expectEqual(@as(usize, 0), ring.findContinuation4Gram(.{ 888, 889, 890, 891 }, &.{}, &out_buf));

    // extendTreeWithSuffix: appends off deepest high-prob leaf (p >= 0.50), respects max_w and cap, marks raw_probs NaN.
    var ring2: SuffixRing = .{};
    ring2.pushSlice(&[_]u32{ 1, 2, 3, 4, 50, 51, 52, 53, 54, 55 });

    // Low-prob leaf (< 0.50) must NOT be extended.
    var low_res: Dflash2State.TreeResult = .{ .len = 4 };
    for (0..4) |i| {
        low_res.tokens[i] = @intCast(i + 1);
        low_res.parents[i] = if (i == 0) -1 else @intCast(i - 1);
        low_res.raw_probs[i] = if (i == 0) 1.0 else 0.40;
        low_res.cum_scores[i] = 0.40;
    }
    try testing.expectEqual(@as(usize, 0), extendTreeWithSuffix(&low_res, &ring2, 12, 16, &.{}));

    // High-prob leaf at depth 3 (tokens [1,2,3,4]) with cap=6 -> max_ext = min(16-4, 6-3) = 3 tokens [50, 51, 52].
    var hi_res = low_res;
    hi_res.raw_probs[3] = 0.75;
    const ext_n = extendTreeWithSuffix(&hi_res, &ring2, 6, 16, &.{});
    try testing.expectEqual(@as(usize, 3), ext_n);
    try testing.expectEqual(@as(usize, 7), hi_res.len);
    try testing.expectEqualSlices(u32, &[_]u32{ 1, 2, 3, 4, 50, 51, 52 }, hi_res.tokens[0..7]);
    for (4..7) |i| {
        try testing.expectEqual(@as(i32, @intCast(i - 1)), hi_res.parents[i]);
        try testing.expect(std.math.isNan(hi_res.raw_probs[i]));
    }

    // Short tree (depth 1: tokens [3, 4]) pulls leading 2 tokens [1, 2] from ring tail to form 4-gram [1, 2, 3, 4].
    var ring3: SuffixRing = .{};
    ring3.pushSlice(&[_]u32{ 1, 2, 3, 4, 60, 61, 999, 62, 1, 2 });
    var short_res: Dflash2State.TreeResult = .{ .len = 2 };
    short_res.tokens[0] = 3;
    short_res.parents[0] = -1;
    short_res.raw_probs[0] = 1.0;
    short_res.tokens[1] = 4;
    short_res.parents[1] = 0;
    short_res.raw_probs[1] = 0.80;
    const ext_short = extendTreeWithSuffix(&short_res, &ring3, 10, 12, &[_]u32{999});
    try testing.expectEqual(@as(usize, 2), ext_short);
    try testing.expectEqualSlices(u32, &[_]u32{ 3, 4, 60, 61 }, short_res.tokens[0..4]);
}

test "qwen4_hint8: dflash2 card sampled defaults and adaptive width" {
    try testing.expect(!df2CardNoSelEnabled());
    try testing.expect(!df2CardTrueMassEnabled());
    try testing.expect(!df2CardFusedSelEnabled());
    try testing.expect(!df2CardAdaptiveEnabled());
    try testing.expect(df2CardQ2DraftEnabled());
    try testing.expectEqual(@as(usize, 16), df2CardSelTopK(16));
    try testing.expectEqual(@as(usize, 7), df2CardMaxDraft(7));
    try testing.expectEqual(@as(usize, 7), df2CardAdaptiveWidth(0.30, 7));

    const prev_ad = g_card_adaptive_flag.swap(2, .monotonic);
    defer _ = g_card_adaptive_flag.swap(prev_ad, .monotonic);
    const w_low = df2CardAdaptiveWidth(0.25, 7);
    const w_high = df2CardAdaptiveWidth(0.88, 7);
    try testing.expect(w_low >= 1 and w_low < w_high);
    try testing.expect(w_high <= 7);
}

test "qwen4_hint8: dflash2 splash budget defaults off with exact parity and calibrates tree when on" {
    const prev_mode = setSplashBudgetOverrideForTest(1);
    defer _ = setSplashBudgetOverrideForTest(prev_mode);
    resetSplashStateForTest();
    defer resetSplashStateForTest();

    try testing.expect(!splashBudgetEnabled());

    // Build a 4-level linear chain with overconfident raw probs [0.85, 0.85, 0.85, 0.85].
    const r_val: usize = 4;
    const k_val: usize = 2;
    const cands = [_]i32{ 10, 11, 20, 21, 30, 31, 40, 41 };
    var probs: [r_val * k_val * k_val]f32 = @splat(0.0);
    for (0..r_val) |di| {
        probs[(di * k_val + 0) * k_val + 0] = 0.85;
        probs[(di * k_val + 0) * k_val + 1] = 0.05;
    }

    // With SPLASH_BUDGET OFF, high raw probs expand all the way to target_w=5 even with ev_step_ms=1.4.
    const off_tree = buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, 5, 1, &.{}, 1.0, 1.0, 1.4, 9.0, 2);
    try testing.expectEqual(@as(usize, 5), off_tree.len);

    // Train global Splash solo tracker with strongly overconfident outcomes (pos 0 accepted 40%, pos 1 rejected 95%)
    // and measured per-width latencies for lanes=1.
    const raw_obs = [_]f32{ 0.85, 0.85, 0.85, 0.85 };
    for (0..128) |cyc| {
        const acc: usize = if ((cyc % 5) < 2) 1 else 0;
        const w_u8: u8 = @intCast(2 + (cyc % 4)); // warms w=2,3,4,5
        const ms: f32 = 8.0 + 3.0 * @as(f32, @floatFromInt(w_u8 - 1));
        observeSoloSplashOutcomeGlobal(&raw_obs, acc, ms, w_u8, false, false);
    }

    // While OFF, trained Splash state must still have ZERO effect on buildBestFirstTreeEv.
    const off_tree_after = buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, 5, 1, &.{}, 1.0, 1.0, 1.4, 9.0, 2);
    try testing.expectEqual(off_tree.len, off_tree_after.len);
    for (0..off_tree.len) |ti| {
        try testing.expectEqual(off_tree.tokens[ti], off_tree_after.tokens[ti]);
        try testing.expectEqual(off_tree.parents[ti], off_tree_after.parents[ti]);
    }

    // Turn SPLASH_BUDGET ON: calibrated low pos-1 reach + measured 3ms/row stop rule prunes the deep chain early.
    _ = setSplashBudgetOverrideForTest(2);
    try testing.expect(splashBudgetEnabled());
    const on_tree = buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, 5, 1, &.{}, 1.0, 1.0, 1.4, 9.0, 2);
    try testing.expect(on_tree.len >= 2 and on_tree.len < off_tree.len);
}

test "qwen4_hint8: dflash2 context-aware dense vs sparse EV cost, tree width, and inplace ring defaults" {
    const EnvApi = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const env_keys = [_][*:0]const u8{
        "MLX_SERVE_QWEN4_DFLASH2_EV_STEP_DENSE_MS",
        "MLX_SERVE_QWEN4_DFLASH2_EV_BASE_DENSE_MS",
        "MLX_SERVE_QWEN4_DFLASH2_TREE_W_DENSE",
        "MLX_SERVE_QWEN4_DF2_INPLACE_RING_WRITE",
    };
    var saved_env: [env_keys.len]?[:0]u8 = @splat(null);
    var saved_n: usize = 0;
    const alloc = std.testing.allocator;
    defer {
        for (env_keys[0..saved_n], saved_env[0..saved_n]) |ek, ev_opt| {
            if (ev_opt) |vz| {
                _ = EnvApi.setenv(ek, vz.ptr, 1);
                alloc.free(vz);
            } else {
                _ = EnvApi.unsetenv(ek);
            }
        }
    }
    for (env_keys, 0..) |ek, ei| {
        if (std.c.getenv(ek)) |raw_v| {
            saved_env[ei] = try alloc.dupeSentinel(u8, std.mem.span(raw_v), 0);
        }
        saved_n += 1;
        _ = EnvApi.unsetenv(ek);
    }

    // 1) All Wave 27 flags default strictly OFF when unset.
    const prev_ev_sd = setEvStepDenseMsOverrideForTest(std.math.maxInt(u32));
    const prev_ev_bd = setEvBaseDenseMsOverrideForTest(std.math.maxInt(u32));
    const prev_tw_d = setTreeWidthDenseOverrideForTest(255);
    const prev_rw = setDf2InplaceRingWriteOverrideForTest(0);
    const prev_ev_s = g_ev_step_ms_bits.swap(@bitCast(@as(f32, 1.40)), .monotonic);
    const prev_ev_b = g_ev_base_ms_bits.swap(@bitCast(@as(f32, 7.5)), .monotonic);
    const prev_tw = g_tree_w_flag.swap(12, .monotonic);
    defer {
        _ = setEvStepDenseMsOverrideForTest(prev_ev_sd);
        _ = setEvBaseDenseMsOverrideForTest(prev_ev_bd);
        _ = setTreeWidthDenseOverrideForTest(prev_tw_d);
        _ = setDf2InplaceRingWriteOverrideForTest(prev_rw);
        _ = g_ev_step_ms_bits.swap(prev_ev_s, .monotonic);
        _ = g_ev_base_ms_bits.swap(prev_ev_b, .monotonic);
        _ = g_tree_w_flag.swap(prev_tw, .monotonic);
    }

    try testing.expectEqual(@as(f32, 0.0), evStepDenseMs());
    try testing.expectEqual(@as(?f32, null), evBaseDenseMs());
    try testing.expectEqual(@as(usize, 0), treeWidthDense());
    try testing.expect(!df2InplaceRingWriteEnabled());

    // Exact Qwen4-35B-A3B QSA threshold: indexer_budget(2048) + indexer_compress_ratio(4) - 1 = 2051.
    const qsa_min = qsaMinCtxFromConfig(2048, 4);
    try testing.expectEqual(@as(usize, 2051), qsa_min);
    try testing.expectEqual(@as(usize, 0), qsaMinCtxFromConfig(0, 4));

    // When OFF, every hist uses sparse EV cost (1.40 / 7.5) and base TREE_W (12).
    for ([_]usize{ 27, 2050, 2051, 2052, 17725 }) |hist| {
        const ec_off = evCostForCtx(hist, qsa_min);
        try testing.expect(!ec_off.is_dense);
        try testing.expectEqual(@as(f32, 1.40), ec_off.step_ms);
        try testing.expectEqual(@as(f32, 7.5), ec_off.base_ms);
        try testing.expectEqual(@as(usize, 12), treeWidthForCtx(hist, qsa_min));
    }

    // 2) Dense step configured (0.55 ms) with base unset (null -> falls back to sparse base 7.5 ms).
    _ = setEvStepDenseMsOverrideForTest(@bitCast(@as(f32, 0.55)));
    _ = setEvBaseDenseMsOverrideForTest(0);
    try testing.expectEqual(@as(f32, 0.55), evStepDenseMs());
    try testing.expectEqual(@as(?f32, null), evBaseDenseMs());
    for ([_]usize{ 27, 2050 }) |hist_d| {
        const ec = evCostForCtx(hist_d, qsa_min);
        try testing.expect(ec.is_dense);
        try testing.expectEqual(@as(f32, 0.55), ec.step_ms);
        try testing.expectEqual(@as(f32, 7.5), ec.base_ms);
    }
    for ([_]usize{ 2051, 2052, 17725 }) |hist_s| {
        const ec = evCostForCtx(hist_s, qsa_min);
        try testing.expect(!ec.is_dense);
        try testing.expectEqual(@as(f32, 1.40), ec.step_ms);
        try testing.expectEqual(@as(f32, 7.5), ec.base_ms);
    }

    // 3) Both dense step (0.55 ms), dense base (6.0 ms), and TREE_W_DENSE (16) configured.
    _ = setEvBaseDenseMsOverrideForTest(@bitCast(@as(f32, 6.0)));
    _ = setTreeWidthDenseOverrideForTest(16);
    try testing.expectEqual(@as(?f32, 6.0), evBaseDenseMs());
    try testing.expectEqual(@as(usize, 16), treeWidthDense());
    for ([_]usize{ 27, 2050 }) |hist_d| {
        const ec = evCostForCtx(hist_d, qsa_min);
        try testing.expect(ec.is_dense);
        try testing.expectEqual(@as(f32, 0.55), ec.step_ms);
        try testing.expectEqual(@as(f32, 6.0), ec.base_ms);
        try testing.expectEqual(@as(usize, 16), treeWidthForCtx(hist_d, qsa_min));
    }
    for ([_]usize{ 2051, 2052, 17725 }) |hist_s| {
        const ec = evCostForCtx(hist_s, qsa_min);
        try testing.expect(!ec.is_dense);
        try testing.expectEqual(@as(f32, 1.40), ec.step_ms);
        try testing.expectEqual(@as(f32, 7.5), ec.base_ms);
        try testing.expectEqual(@as(usize, 12), treeWidthForCtx(hist_s, qsa_min));
    }

    // TREE_W=0 (tree disabled) must remain 0 even when TREE_W_DENSE=16.
    try testing.expectEqual(@as(usize, 0), selectTreeWidthForCtx(27, qsa_min, 0, 16));

    // 4) End-to-end EV tree pruning difference: dense (0.55/6.0) expands deeper than sparse (1.40/7.5) on moderate probs.
    const prev_sp = setSplashBudgetOverrideForTest(1);
    defer _ = setSplashBudgetOverrideForTest(prev_sp);
    const r_val: usize = 6;
    const k_val: usize = 2;
    const cands = [_]i32{ 10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61 };
    var probs: [r_val * k_val * k_val]f32 = @splat(0.0);
    for (0..r_val) |di| {
        probs[(di * k_val + 0) * k_val + 0] = 0.72;
        probs[(di * k_val + 0) * k_val + 1] = 0.22;
    }
    const ec_dense = evCostForCtx(27, qsa_min);
    const ec_sparse = evCostForCtx(17725, qsa_min);
    const dense_tree = buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, treeWidthForCtx(27, qsa_min), 3, &.{}, 1.0, 1.0, ec_dense.step_ms, ec_dense.base_ms, 2);
    const sparse_tree = buildBestFirstTreeEv(1, &cands, &probs, r_val, k_val, treeWidthForCtx(17725, qsa_min), 3, &.{}, 1.0, 1.0, ec_sparse.step_ms, ec_sparse.base_ms, 2);
    try testing.expect(dense_tree.len > sparse_tree.len);
}

test "gpu-q4h8: dflash2 card fused selector & true-mass sampled draft validity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const H = struct {
        fn makeRandBf16(seed_v: u64, shape: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed_v);
            const rnd = prng.random();
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*val| val.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeH8(seed_v: u64, rows: c_int, cols: c_int, sc: f32, st: Stream) !LinearWeight {
            const wt = try makeRandBf16(seed_v, &[_]c_int{ rows, cols }, sc, st);
            defer _ = mlx.mlx_array_free(wt);
            const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
            const q = try tnx.quantizeI8(wt, fmt, .w, st);
            try mlx.check(mlx.mlx_array_eval(q.q));
            try mlx.check(mlx.mlx_array_eval(q.s));
            return .{ .hint8 = .{ .q = q.q, .s = q.s, .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) } };
        }
    };

    const prev_fused_sel = g_card_fused_sel_flag.swap(2, .monotonic);
    const prev_tm = g_card_true_mass_flag.swap(1, .monotonic);
    const prev_no_sel = g_card_no_sel_flag.swap(1, .monotonic);
    const prev_q2 = g_card_q2_draft_flag.swap(2, .monotonic);
    defer {
        _ = g_card_fused_sel_flag.swap(prev_fused_sel, .monotonic);
        _ = g_card_true_mass_flag.swap(prev_tm, .monotonic);
        _ = g_card_no_sel_flag.swap(prev_no_sel, .monotonic);
        _ = g_card_q2_draft_flag.swap(prev_q2, .monotonic);
    }

    const hid: c_int = 2048;
    const vocab: c_int = 2048;
    const rank: c_int = 64;
    const eff: usize = 4;
    const cfg: Dflash2Config = .{
        .hidden_size = @intCast(hid),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = 1,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 128,
        .intermediate_size = 1024,
        .sliding_window = 64,
        .block_size = 8,
        .selector_rank = @intCast(rank),
        .selector_top_k = 16,
        .num_target_layers = 1,
    };

    var lm_head = try H.makeH8(72001, vocab, hid, 0.05, s);
    defer lm_head.deinit();
    var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(lm_head.hint8.q, lm_head.hint8.s, s);
    defer q2w.deinit();
    var sel_w: CandidateSelector = .{
        .hidden_projection = try H.makeH8(72002, rank, hid, 0.05, s),
        .predecessor_codebook = try H.makeRandBf16(72003, &[_]c_int{ vocab, rank }, 0.2, s),
        .successor_codebook = try H.makeRandBf16(72004, &[_]c_int{ vocab, rank }, 0.2, s),
    };
    defer sel_w.deinit();
    try mlx.check(mlx.mlx_array_eval(q2w.q));
    try mlx.check(mlx.mlx_array_eval(q2w.s));
    try mlx.check(mlx.mlx_array_eval(q2w.b));
    try mlx.check(mlx.mlx_array_eval(sel_w.predecessor_codebook));
    try mlx.check(mlx.mlx_array_eval(sel_w.successor_codebook));

    const df_w: Dflash2Weights = .{
        .allocator = alloc,
        .config = cfg,
        .s = s,
        .fc = .{ .bf16 = .{ .ctx = null } },
        .hidden_norm = .{ .ctx = null },
        .norm = .{ .ctx = null },
        .layers = &.{},
        .selector = sel_w,
    };

    const draft_hidden = try H.makeRandBf16(72005, &[_]c_int{ 1, @intCast(eff), hid }, 0.35, s);
    defer _ = mlx.mlx_array_free(draft_hidden);

    const anchors = [_]u32{131};
    const sms = [_]?Array{null};
    const temps = [_]f32{1.0};
    const seed_val: u64 = 0x5A17D204;

    var toks1: [1][max_block_size]u32 = @splat(@splat(0));
    var lens1: [1]usize = .{0};
    var probs1: [1]Array = .{.{ .ctx = null }};
    var cids1: [1]Array = .{.{ .ctx = null }};
    var cq1: [1][max_block_size]f32 = @splat(@splat(0));
    defer {
        cmm.freeArr(&probs1[0]);
        cmm.freeArr(&cids1[0]);
    }

    try Dflash2State.sampleDraftCompactOrFull(&df_w, draft_hidden, &anchors, &lm_head, &q2w, &sms, &temps, seed_val, .{ .top_p = 0.95 }, true, eff, &toks1, &lens1, &probs1, &cids1, &cq1);
    try testing.expectEqual(eff, lens1[0]);
    try mlx.check(mlx.mlx_array_eval(probs1[0]));
    const p1 = mlx.mlx_array_data_float32(probs1[0]) orelse return error.Unreadable;
    const k_u: usize = 16;
    for (0..eff) |di| {
        var r_sum: f64 = 0.0;
        for (0..k_u) |kj| r_sum += @as(f64, p1[di * k_u + kj]);
        try testing.expectApproxEqAbs(@as(f64, 1.0), r_sum, 1e-4);
        try testing.expect(cq1[0][di] > 0.0 and std.math.isFinite(cq1[0][di]));
    }

    // Verify true_mass + no_sel + full-vocab (Q2 off) produce valid laws with mass <= 1.0.
    _ = g_card_true_mass_flag.swap(2, .monotonic);
    _ = g_card_no_sel_flag.swap(2, .monotonic);
    _ = g_card_q2_draft_flag.swap(1, .monotonic);
    var toks2: [1][max_block_size]u32 = @splat(@splat(0));
    var lens2: [1]usize = .{0};
    var probs2: [1]Array = .{.{ .ctx = null }};
    var cids2: [1]Array = .{.{ .ctx = null }};
    var cq2: [1][max_block_size]f32 = @splat(@splat(0));
    defer {
        cmm.freeArr(&probs2[0]);
        cmm.freeArr(&cids2[0]);
    }
    try Dflash2State.sampleDraftCompactOrFull(&df_w, draft_hidden, &anchors, &lm_head, &q2w, &sms, &temps, seed_val, .{ .top_p = 0.95 }, true, eff, &toks2, &lens2, &probs2, &cids2, &cq2);
    try testing.expectEqual(eff, lens2[0]);
    try testing.expect(cids2[0].ctx == null);
    try mlx.check(mlx.mlx_array_eval(probs2[0]));
    const p2 = mlx.mlx_array_data_float32(probs2[0]) orelse return error.Unreadable;
    const v_u: usize = @intCast(vocab);
    for (0..eff) |di| {
        var r_sum: f64 = 0.0;
        for (0..v_u) |vj| r_sum += @as(f64, p2[di * v_u + vj]);
        try testing.expectApproxEqAbs(@as(f64, 1.0), r_sum, 1e-4);
        try testing.expect(cq2[0][di] > 0.0 and std.math.isFinite(cq2[0][di]));
        try testing.expectApproxEqAbs(p2[di * v_u + toks2[0][di]], cq2[0][di], 1e-5);
    }
}

/// Wave 12C parity for `Dflash2GroupKvPool` (`dflashRingWriteBatch` + `dflashPoolImportRow` +
/// `dflashPoolExportRow` + 1-dispatch `dflashAttnBatchPool`):
///   - Runs 3 multi-lane rounds (starting from prefilled + empty lanes, wrapping past `sliding_window=64`,
///     tombstoning a dropped lane, exporting a lane back to solo `forwardDraftHidden`, and reusing the
///     tombstoned pool row for a new lane), asserting `max_diff == 0.0` (0-ULP bit-for-bit identical!)
///     vs per-lane `appendContextBatchFromTaps` + `forwardDraftHiddenBatch`.
///   - Also verifies 1-dispatch `B=20` (> 16 lanes) pooled attention (`0 ULP` with matched splits and
///     valid finite output with default single-pass splits).
pub fn runWave12Dflash2PoolParity(s: Stream) !void {
    if (!mlx.streamIsGpu(s)) return;
    const alloc = std.heap.c_allocator;

    const H = struct {
        fn makeRandBf16(seed_v: u64, shape: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed_v);
            const rnd = prng.random();
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*val| val.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeBf16Lin(seed_v: u64, in_f: c_int, out_f: c_int, scale: f32, st: Stream) !LinearWeight {
            return .{ .bf16 = try makeRandBf16(seed_v, &[_]c_int{ in_f, out_f }, scale, st) };
        }

        fn readF32(arr: Array, st: Stream) ![]f32 {
            var fa = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(fa);
            try mlx.check(mlx.mlx_astype(&fa, arr, .float32, st));
            var ca = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ca);
            try mlx.check(mlx.mlx_contiguous(&ca, fa, false, st));
            try mlx.check(mlx.mlx_array_eval(ca));
            const n = mlx.mlx_array_size(ca);
            const out_buf = try std.heap.c_allocator.alloc(f32, n);
            if (n > 0) {
                const ptr = mlx.mlx_array_data_float32(ca) orelse return error.MlxArrayDataNull;
                @memcpy(out_buf, ptr[0..n]);
            }
            return out_buf;
        }

        fn expectZeroUlp(a: Array, b: Array, st: Stream) !void {
            const ha = try readF32(a, st);
            defer std.heap.c_allocator.free(ha);
            const hb = try readF32(b, st);
            defer std.heap.c_allocator.free(hb);
            if (ha.len != hb.len) return error.ParityShapeMismatch;
            var max_d: f32 = 0.0;
            for (ha, hb) |va, vb| {
                const d = @abs(va - vb);
                if (d > max_d) max_d = d;
                if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) {
                    std.debug.print("[wave12-df2-pool-parity] mismatch: ref={d} got={d} max_diff={d}\n", .{ va, vb, max_d });
                    return error.ParityMismatch;
                }
            }
        }
    };

    const prev_bat_attn = g_batch_attn_flag.swap(2, .monotonic);
    const prev_fctx = g_fused_ctx_kv_flag.swap(2, .monotonic);
    const prev_nax = g_nax_attn_flag.swap(if (tnx.nax()) 2 else 1, .monotonic);
    defer {
        _ = g_batch_attn_flag.swap(prev_bat_attn, .monotonic);
        _ = g_fused_ctx_kv_flag.swap(prev_fctx, .monotonic);
        _ = g_nax_attn_flag.swap(prev_nax, .monotonic);
    }

    const hid: c_int = 256;
    const hq: c_int = 16;
    const hkv: c_int = 2;
    const hd: c_int = 128;
    const inter: c_int = 512;
    const vocab: c_int = 128;
    const n_layers: usize = 5;
    const win: u32 = 64;

    const cfg: Dflash2Config = .{
        .hidden_size = @intCast(hid),
        .vocab_size = @intCast(vocab),
        .num_hidden_layers = @intCast(n_layers),
        .num_attention_heads = @intCast(hq),
        .num_key_value_heads = @intCast(hkv),
        .head_dim = @intCast(hd),
        .intermediate_size = @intCast(inter),
        .sliding_window = win,
        .block_size = 8,
        .num_target_layers = 5,
    };

    const layers = try alloc.alloc(Dflash2Layer, n_layers);
    var built_layers: usize = 0;
    errdefer {
        for (layers[0..built_layers]) |*ly| ly.deinit();
        alloc.free(layers);
    }
    for (0..n_layers) |li| {
        const base_s: u64 = 0x12C100 + li * 32;
        layers[li] = .{
            .input_layernorm = try H.makeRandBf16(base_s + 1, &[_]c_int{hid}, 0.5, s),
            .post_attention_layernorm = try H.makeRandBf16(base_s + 2, &[_]c_int{hid}, 0.5, s),
            .qkv_proj = try H.makeBf16Lin(base_s + 3, hid, (hq + 2 * hkv) * hd, 0.08, s),
            .kv_proj = try H.makeBf16Lin(base_s + 4, hid, 2 * hkv * hd, 0.08, s),
            .o_proj = try H.makeBf16Lin(base_s + 5, hq * hd, hid, 0.08, s),
            .q_norm = try H.makeRandBf16(base_s + 6, &[_]c_int{hd}, 0.5, s),
            .k_norm = try H.makeRandBf16(base_s + 7, &[_]c_int{hd}, 0.5, s),
            .attention_conv = null,
            .gate_up_proj = try H.makeBf16Lin(base_s + 8, hid, 2 * inter, 0.08, s),
            .mlp_down = try H.makeBf16Lin(base_s + 9, inter, hid, 0.08, s),
            .mlp_conv = null,
        };
        built_layers = li + 1;
    }

    var w: Dflash2Weights = .{
        .allocator = alloc,
        .config = cfg,
        .s = s,
        .fc = try H.makeBf16Lin(0x12C001, 5 * hid, hid, 0.08, s),
        .hidden_norm = try H.makeRandBf16(0x12C002, &[_]c_int{hid}, 0.5, s),
        .norm = try H.makeRandBf16(0x12C003, &[_]c_int{hid}, 0.5, s),
        .layers = layers,
        .selector = null,
    };
    defer w.deinit();

    const embed_w = try H.makeRandBf16(0x12C004, &[_]c_int{ vocab, hid }, 0.25, s);
    defer _ = mlx.mlx_array_free(embed_w);

    // Build 5 reference + 5 pooled states (lanes 0..3 start active, lane 4 joins after lane 1 is tombstoned).
    const n_total: usize = 5;
    var ref_states: [n_total]Dflash2State = undefined;
    var pool_states: [n_total]Dflash2State = undefined;
    var init_s: usize = 0;
    defer for (0..init_s) |i| {
        ref_states[i].deinit();
        pool_states[i].deinit();
    };
    for (0..n_total) |i| {
        ref_states[i] = try Dflash2State.init(alloc, &w);
        pool_states[i] = try Dflash2State.init(alloc, &w);
        init_s = i + 1;
    }

    // Prefill varying initial context lengths [0, 12, 58, 64, 20] into both ref and pool_states
    // so `ensureSlotBound` exercises empty binding, partial import, near-wrap import, and full-ring import.
    const init_lens = [n_total]usize{ 0, 12, 58, 64, 20 };
    for (0..n_total) |i| {
        if (init_lens[i] == 0) continue;
        var caps_i: [5]Array = @splat(.{ .ctx = null });
        defer for (&caps_i) |*ca| cmm.freeArr(ca);
        for (0..5) |ci| {
            caps_i[ci] = try H.makeRandBf16(0x12C500 + i * 16 + ci, &[_]c_int{ 1, @intCast(init_lens[i]), hid }, 0.2, s);
        }
        try ref_states[i].appendContext(&w, &caps_i, 0);
        try pool_states[i].appendContext(&w, &caps_i, 0);
    }

    var pool: Dflash2GroupKvPool = .{};
    defer pool.deinit();

    // Round 1: B=4 (lanes 0, 1, 2, 3), write_ns = [2, 3, 4, 2] -> lane 2 crosses 62, lane 3 wraps past 64!
    {
        var taps: [5]Array = @splat(.{ .ctx = null });
        defer for (&taps) |*tp| cmm.freeArr(tp);
        for (0..5) |ci| taps[ci] = try H.makeRandBf16(0x12C600 + ci, &[_]c_int{ 1, 16, hid }, 0.2, s);
        const src_rows = [_]i32{ 0, 1, 4, 5, 6, 8, 9, 10, 11, 12, 13 };
        const write_ns = [_]usize{ 2, 3, 4, 2 };
        const p0s = [_]usize{ ref_states[0].absLen(), ref_states[1].absLen(), ref_states[2].absLen(), ref_states[3].absLen() };
        var r_ptrs = [_]*Dflash2State{ &ref_states[0], &ref_states[1], &ref_states[2], &ref_states[3] };
        var p_ptrs = [_]*Dflash2State{ &pool_states[0], &pool_states[1], &pool_states[2], &pool_states[3] };
        try Dflash2State.appendContextBatchFromTaps(&r_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);
        const used_p = try Dflash2State.appendContextBatchFromTapsPooled(&pool, &p_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);
        if (!used_p) return error.PoolDeclined;

        const anchors = [_]u32{ 5, 17, 42, 99 };
        const r_c = [_]*const Dflash2State{ &ref_states[0], &ref_states[1], &ref_states[2], &ref_states[3] };
        const p_c = [_]*const Dflash2State{ &pool_states[0], &pool_states[1], &pool_states[2], &pool_states[3] };
        const h_ref = try Dflash2State.forwardDraftHiddenBatch(&r_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_ref);
        const h_pool = try Dflash2State.forwardDraftHiddenBatchPooled(&pool, &p_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_pool);
        try H.expectZeroUlp(h_ref, h_pool, s);
    }

    // Round 2: Tombstone lane 1 (O(1) drop), export lane 2 back to solo (verify 0-ULP solo fallback!),
    // then run B=3 with lanes [0, 4 (reusing tombstoned row!), 3].
    {
        pool.tombstoneSlot(Dflash2GroupKvPool.slotKey(&pool_states[1]));
        const exported = try pool.exportSlotIfBound(&pool_states[2], s);
        if (!exported) return error.PoolExportFailed;
        const solo_ref = try ref_states[2].forwardDraftHidden(&w, 33, embed_w, 4, null, s);
        defer _ = mlx.mlx_array_free(solo_ref);
        const solo_got = try pool_states[2].forwardDraftHidden(&w, 33, embed_w, 4, null, s);
        defer _ = mlx.mlx_array_free(solo_got);
        try H.expectZeroUlp(solo_ref, solo_got, s);

        var taps: [5]Array = @splat(.{ .ctx = null });
        defer for (&taps) |*tp| cmm.freeArr(tp);
        for (0..5) |ci| taps[ci] = try H.makeRandBf16(0x12C700 + ci, &[_]c_int{ 1, 12, hid }, 0.2, s);
        const src_rows = [_]i32{ 0, 1, 2, 4, 5, 8, 9, 10, 11 };
        const write_ns = [_]usize{ 3, 2, 4 };
        const p0s = [_]usize{ ref_states[0].absLen(), ref_states[4].absLen(), ref_states[3].absLen() };
        var r_ptrs = [_]*Dflash2State{ &ref_states[0], &ref_states[4], &ref_states[3] };
        var p_ptrs = [_]*Dflash2State{ &pool_states[0], &pool_states[4], &pool_states[3] };
        try Dflash2State.appendContextBatchFromTaps(&r_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);
        _ = try Dflash2State.appendContextBatchFromTapsPooled(&pool, &p_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);

        const anchors = [_]u32{ 12, 77, 88 };
        const r_c = [_]*const Dflash2State{ &ref_states[0], &ref_states[4], &ref_states[3] };
        const p_c = [_]*const Dflash2State{ &pool_states[0], &pool_states[4], &pool_states[3] };
        const h_ref = try Dflash2State.forwardDraftHiddenBatch(&r_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_ref);
        const h_pool = try Dflash2State.forwardDraftHiddenBatchPooled(&pool, &p_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_pool);
        try H.expectZeroUlp(h_ref, h_pool, s);
    }

    // Round 3: Re-join exported lane 2 + wrap rings further (B=4: lanes 0, 2, 3, 4), assert 0-ULP!
    {
        var taps: [5]Array = @splat(.{ .ctx = null });
        defer for (&taps) |*tp| cmm.freeArr(tp);
        for (0..5) |ci| taps[ci] = try H.makeRandBf16(0x12C800 + ci, &[_]c_int{ 1, 16, hid }, 0.2, s);
        const src_rows = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const write_ns = [_]usize{ 4, 4, 4, 4 };
        const p0s = [_]usize{ ref_states[0].absLen(), ref_states[2].absLen(), ref_states[3].absLen(), ref_states[4].absLen() };
        var r_ptrs = [_]*Dflash2State{ &ref_states[0], &ref_states[2], &ref_states[3], &ref_states[4] };
        var p_ptrs = [_]*Dflash2State{ &pool_states[0], &pool_states[2], &pool_states[3], &pool_states[4] };
        try Dflash2State.appendContextBatchFromTaps(&r_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);
        _ = try Dflash2State.appendContextBatchFromTapsPooled(&pool, &p_ptrs, &w, &taps, &src_rows, &write_ns, &p0s, s);

        const anchors = [_]u32{ 21, 34, 55, 89 };
        const r_c = [_]*const Dflash2State{ &ref_states[0], &ref_states[2], &ref_states[3], &ref_states[4] };
        const p_c = [_]*const Dflash2State{ &pool_states[0], &pool_states[2], &pool_states[3], &pool_states[4] };
        const h_ref = try Dflash2State.forwardDraftHiddenBatch(&r_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_ref);
        const h_pool = try Dflash2State.forwardDraftHiddenBatchPooled(&pool, &p_c, &w, &anchors, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h_pool);
        try H.expectZeroUlp(h_ref, h_pool, s);
    }

    // Bonus: B=20 (> 16 lanes) exercising pool capacity growth (16 -> 32) and 1-dispatch B=20 attention!
    {
        const b20: usize = 20;
        var r20: [b20]Dflash2State = undefined;
        var p20: [b20]Dflash2State = undefined;
        var init20: usize = 0;
        defer for (0..init20) |i| {
            r20[i].deinit();
            p20[i].deinit();
        };
        var r20_m: [b20]*Dflash2State = undefined;
        var p20_m: [b20]*Dflash2State = undefined;
        var r20_c: [b20]*const Dflash2State = undefined;
        var p20_c: [b20]*const Dflash2State = undefined;
        var src20: [b20 * 2]i32 = undefined;
        var wn20: [b20]usize = @splat(2);
        var p0_20: [b20]usize = @splat(0);
        var anc20: [b20]u32 = undefined;
        for (0..b20) |i| {
            r20[i] = try Dflash2State.init(alloc, &w);
            p20[i] = try Dflash2State.init(alloc, &w);
            init20 = i + 1;
            r20_m[i] = &r20[i];
            p20_m[i] = &p20[i];
            r20_c[i] = &r20[i];
            p20_c[i] = &p20[i];
            src20[i * 2 + 0] = @intCast(i * 2);
            src20[i * 2 + 1] = @intCast(i * 2 + 1);
            anc20[i] = @intCast((i * 7 + 3) % @as(usize, @intCast(vocab)));
        }
        var taps20: [5]Array = @splat(.{ .ctx = null });
        defer for (&taps20) |*tp| cmm.freeArr(tp);
        for (0..5) |ci| taps20[ci] = try H.makeRandBf16(0x12C900 + ci, &[_]c_int{ 1, b20 * 2, hid }, 0.2, s);
        var pool20: Dflash2GroupKvPool = .{};
        defer pool20.deinit();
        try Dflash2State.appendContextBatchFromTaps(&r20_m, &w, &taps20, &src20, &wn20, &p0_20, s);
        _ = try Dflash2State.appendContextBatchFromTapsPooled(&pool20, &p20_m, &w, &taps20, &src20, &wn20, &p0_20, s);
        const h20_ref = try Dflash2State.forwardDraftHiddenBatchImpl(&r20_c, &w, &anc20, embed_w, 4, null, 16, s);
        defer _ = mlx.mlx_array_free(h20_ref);
        const h20_pool = try Dflash2State.forwardDraftHiddenBatchImpl(&p20_c, &w, &anc20, embed_w, 4, &pool20, 16, s);
        defer _ = mlx.mlx_array_free(h20_pool);
        try H.expectZeroUlp(h20_ref, h20_pool, s);
        // Also run the default 1-dispatch production path (`splits_b_override = null`) to confirm clean eval.
        const h20_prod = try Dflash2State.forwardDraftHiddenBatchPooled(&pool20, &p20_c, &w, &anc20, embed_w, 4, s);
        defer _ = mlx.mlx_array_free(h20_prod);
        try mlx.check(mlx.mlx_array_eval(h20_prod));
    }

    std.debug.print("[wave12-df2-pool-parity] 3 multi-lane rounds (wrap + tombstone + solo export/rejoin) + B=20 1-dispatch -> 0-ULP OK\n", .{});
}

test "gpu-q4h8: wave12 dflash2 group kv pool parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try runWave12Dflash2PoolParity(mlx.gpuStream());
}
