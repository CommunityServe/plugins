//! In-checkpoint Multi-Token Prediction (MTP) head and NativeDrafter for Qwen4-35B-A3B.
//! Supports both raw BF16 and uniform HINT8 checkpoints (`mtp.*`, `language_model.mtp.*`, `model.language_model.mtp.*`).
//!
//! Architecture (matching `qwen4_exp/mtp.zig` & HF `Qwen4-35B-A3B`):
//!   en = rmsNorm(embed(token_ids), pre_fc_norm_embedding)             // [B, S, hidden]
//!   ep = fc_embedding(en)                                              // [B, S, hidden]
//!   hn = rmsNorm(stream_prev, pre_fc_norm_hidden)                      // [B, S, hc * hidden]
//!   hp = fc_hidden(hn.reshape(B, S, hc, hidden)) per stream            // [B, S, hc, hidden]
//!        (or flat [B, S, hidden] tiled across hc if fc_hidden has cols == hc * hidden)
//!   h  = (hp + ep.reshape(B, S, 1, hidden)).reshape(B, S, hc * hidden)
//!   -> 1 full-attention decoder layer (attn_hyper_connection + self_attn/QSA + mlp_hyper_connection + MoE)
//!   -> hyper_connection_mixer -> shared trunk lm_head.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const mlx_arr = kit.mlx_array;
const log = kit.log;
const attn256 = kit.blocks.attention.attn256;
const row_attn = kit.blocks.attention.row_attn;
const sdpa = kit.blocks.attention.sdpa;
const gates = kit.blocks.attention.gates;
const gdn_fused = kit.blocks.gdn.decode_fused;
const gdn_dec = kit.blocks.gdn.decode;
const gdn_kernels = kit.blocks.gdn.kernels;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const tnx = @import("turbonax");
const cfg_mod = @import("../config.zig");
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const h8m = @import("hint8_moe.zig");
const hc = @import("hc.zig");
const gdn = @import("gdn.zig");
const attn = @import("attn.zig");
const ple = @import("ple.zig");
const ple_table = @import("ple_table.zig");
const load_mod = @import("load.zig");
const model_mod = @import("model.zig");
const dflash2_mod = @import("dflash2.zig");
const group_planner = @import("group_planner.zig");
const round_writes = @import("round_writes.zig");
const draft_overlap = @import("draft_overlap.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const default_draft_depth: u32 = cfg_mod.default_draft_depth;
pub const qsa_ring_rows: c_int = 32;
pub const max_tree_nodes: usize = 16;

var g_draft_depth_cache: std.atomic.Value(i32) = .init(-1);
var g_adaptive_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_adaptive_min_cache: std.atomic.Value(i32) = .init(-1);
var g_adaptive_max_cache: std.atomic.Value(i32) = .init(-1);
var g_mtp_prefill_pw_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off
var g_mtp_prefill_prewarmed: std.atomic.Value(bool) = .init(false);
var g_mtp_verify_dec_prewarmed: std.atomic.Value(bool) = .init(false);
var g_mtp_defer_observe_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)

fn prewarmQsaDecEnvEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_QSA_DEC")) |v| v[0] == '1' else false;
}

fn mtpDeferObserveEnabled() bool {
    const cached = g_mtp_defer_observe_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEFER_OBSERVE")) |v| v[0] == '1' else false;
    g_mtp_defer_observe_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub const max_group_lanes: usize = 256;

var g_native_group_width_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w2_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w4_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w8_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w16_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w32_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w64_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w128_cache: std.atomic.Value(i32) = .init(-1);
var g_group_w256_cache: std.atomic.Value(i32) = .init(-1);

pub fn configuredGroupWidth() u32 {
    const cached = g_native_group_width_cache.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_NATIVE_GROUP_WIDTH")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, s, 10) catch 8;
        break :blk @min(@max(parsed, 1), @as(i32, @intCast(max_group_lanes)));
    } else 8;
    g_native_group_width_cache.store(val, .monotonic);
    return @intCast(val);
}

fn cachedGroupBlockEnv(cache: *std.atomic.Value(i32), name: [*:0]const u8, default_v: i32) usize {
    const cached = cache.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv(name)) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, s, 10) catch default_v;
        break :blk @min(@max(parsed, 1), 8);
    } else default_v;
    cache.store(val, .monotonic);
    return @intCast(val);
}

pub fn groupBlockWidth(n_lanes: usize) usize {
    return groupBlockWidthWithMin(n_lanes, group_planner.min_width);
}

pub fn groupBlockWidthWithMin(n_lanes: usize, min_auto_w: u8) usize {
    if (n_lanes <= 1) return 8;
    if (group_planner.isAutoPlannerEnabled()) {
        return @as(usize, group_planner.chooseGlobalWidth(n_lanes, min_auto_w, group_planner.max_width));
    }
    if (n_lanes <= 2) return cachedGroupBlockEnv(&g_group_w2_cache, "MLX_SERVE_QWEN4_GROUP_W2", 4);
    if (n_lanes <= 4) return cachedGroupBlockEnv(&g_group_w4_cache, "MLX_SERVE_QWEN4_GROUP_W4", 3);
    if (n_lanes <= 8) return cachedGroupBlockEnv(&g_group_w8_cache, "MLX_SERVE_QWEN4_GROUP_W8", 2);
    if (n_lanes <= 16) return cachedGroupBlockEnv(&g_group_w16_cache, "MLX_SERVE_QWEN4_GROUP_W16", 2);
    if (n_lanes <= 32) return cachedGroupBlockEnv(&g_group_w32_cache, "MLX_SERVE_QWEN4_GROUP_W32", 4);
    if (n_lanes <= 64) return cachedGroupBlockEnv(&g_group_w64_cache, "MLX_SERVE_QWEN4_GROUP_W64", 4);
    if (n_lanes <= 128) return cachedGroupBlockEnv(&g_group_w128_cache, "MLX_SERVE_QWEN4_GROUP_W128", 2);
    return cachedGroupBlockEnv(&g_group_w256_cache, "MLX_SERVE_QWEN4_GROUP_W256", 1);
}

fn minAutoWidthForGroup(
    m: *const load_mod.LoadedModel,
    mtp_slots: []const *MtpSlotState,
    fs: []const abi.Forward,
) u8 {
    if (m.dflash2 == null) return group_planner.min_width;
    for (mtp_slots, fs) |ms, *f| {
        const p0 = f.positions.slice()[0];
        const ds_len: usize = if (ms.dflash2_state) |*ds| ds.absLen() else 0;
        if (ds_len > 0 or p0 == 0) return 2;
    }
    return group_planner.min_width;
}

var g_group_max_copy_w_cache: std.atomic.Value(i32) = .init(-2); // -2=unset, -1=default(target_w), 0=uncap, >0=cap

/// Per-lane row budget for copied drafts in `draftStepGroup` / `draftVerifyGroup` (`MLX_SERVE_QWEN4_GROUP_MAX_COPY_W`, default `target_w`, `0` = uncap).
pub fn groupMaxCopyW(target_w: usize) usize {
    var cached = g_group_max_copy_w_cache.load(.monotonic);
    if (cached == -2) {
        cached = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_MAX_COPY_W")) |raw| blk: {
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(i32, s, 10) catch -1;
            break :blk if (parsed == 0) 0 else if (parsed > 0) @min(parsed, @as(i32, @intCast(max_tree_nodes))) else -1;
        } else -1;
        g_group_max_copy_w_cache.store(cached, .monotonic);
    }
    if (cached == 0) return max_tree_nodes;
    if (cached > 0) return @intCast(cached);
    return target_w;
}

/// Test-only override for `g_group_max_copy_w_cache` (`-2`=unset, `-1`=default `target_w`, `0`=uncap, `>0`=cap); returns previous raw state.
pub fn setGroupMaxCopyWOverrideForTest(val: i32) i32 {
    return g_group_max_copy_w_cache.swap(val, .monotonic);
}

pub fn configuredDraftDepth() u32 {
    const cached = g_draft_depth_cache.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const v = cfg_mod.configuredDraftDepth();
    g_draft_depth_cache.store(@intCast(v), .monotonic);
    return v;
}

pub fn adaptiveEnabled() bool {
    const cached = g_adaptive_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = cfg_mod.adaptiveEnabled();
    g_adaptive_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn adaptiveMinDepth() u32 {
    const cached = g_adaptive_min_cache.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const v = cfg_mod.adaptiveMinDepth();
    g_adaptive_min_cache.store(@intCast(v), .monotonic);
    return v;
}

pub fn adaptiveMaxDepth() u32 {
    const cached = g_adaptive_max_cache.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const v = cfg_mod.adaptiveMaxDepth();
    g_adaptive_max_cache.store(@intCast(v), .monotonic);
    return v;
}

var g_ev_logged: std.atomic.Value(bool) = .init(false);
var g_verify_eval_every: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=disabled(end-only), >0=cadence
var g_verify_eval_kick: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=disabled, >0=kick at li==0 then every kick layers
var g_group_eval_kick: std.atomic.Value(i32) = .init(-2); // -2=unset, -1=inherit verifyEvalKick, 0=disabled, 1..40=every N layers
var g_verify_lm_q2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_draft_lm_norerank_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_mtp_prof_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_prof_detail_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_prof_detail_round: std.atomic.Value(u64) = .init(0);
var g_mtp_q4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_gdn_strided_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_gdn_strided_logged: std.atomic.Value(bool) = .init(false);
var g_gdn_fused_ab_logged: std.atomic.Value(bool) = .init(false);
var g_gdn_verify_superfuse_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_gdn_verify_superfuse_logged: std.atomic.Value(bool) = .init(false);
var g_gdn_verify_1disp_logged: std.atomic.Value(bool) = .init(false);
var g_attn_joined_fast_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_head_norm_rot_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_tree_static_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_tree_enabled_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_lazy_draft_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_gemv_fuse_rot_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_mtp_hint8_to_q4_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_qsa_fuse_dec_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_qsa_solo_multiq_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_qsa_solo_multiq_logged: std.atomic.Value(bool) = .init(false);
var g_qsa_verify_batch_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_dense_sdpa_batch_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_dense_sdpa_batch_logged: std.atomic.Value(bool) = .init(false);

fn denseSdpaBatchEnabled() bool {
    const cached = g_dense_sdpa_batch_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DENSE_SDPA_BATCH")) |v| v[0] != '0' else true;
    g_dense_sdpa_batch_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}
var g_tree_verify_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_gdn_state_fast_commit_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_gdn_skip_slice_eval_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_defer_commit_flag: std.atomic.Value(u8) = .init(0); // 0=unset, else mode + 1 (1=off, 2=dflash-only, 3=skip-all)
var g_df2_async_ctx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_df2_fused_solo_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off('0'), 2=on(default)
var g_df2_fused_solo_logged: std.atomic.Value(bool) = .init(false);
var g_sampled_fast_verify_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_sampled_fast_verify_logged: std.atomic.Value(bool) = .init(false);
var g_group_gdn_batcache_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_gdn_batcache_logged: std.atomic.Value(bool) = .init(false);
var g_group_gdn_batch_commit_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_gdn_batch_commit_logged: std.atomic.Value(bool) = .init(false);
var g_group_gdn_no_root_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_gdn_no_root_logged: std.atomic.Value(bool) = .init(false);
var g_group_gdn_fuse_i8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_gdn_fuse_i8_logged: std.atomic.Value(bool) = .init(false);
var g_group_gdn_lazy_commit_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_gdn_lazy_commit_logged: std.atomic.Value(bool) = .init(false);
var g_group_attn_fuse_i8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_attn_fuse_i8_logged: std.atomic.Value(bool) = .init(false);
var g_group_ple_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_ple_fused_logged: std.atomic.Value(bool) = .init(false);
var g_group_commit_lean_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_commit_lean_logged: std.atomic.Value(bool) = .init(false);
var g_group_persist_gdn_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_persist_gdn_logged: std.atomic.Value(bool) = .init(false);
var g_group_persist_ple_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_persist_ple_logged: std.atomic.Value(bool) = .init(false);
var g_group_ragged_pad_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_group_ragged_pad_logged: std.atomic.Value(bool) = .init(false);
var g_verify_build_prof_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_verify_build_prof_round: std.atomic.Value(u64) = .init(0);
var g_verify_kick_sched_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_force_sync_draft_for_test: bool = false;
var g_force_gdn_rotab_strided_for_test: bool = false;

pub fn sampledFastVerifyEnabled() bool {
    const cached = g_sampled_fast_verify_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_SAMPLED_FAST_VERIFY")) |v| v[0] == '1' else false;
    g_sampled_fast_verify_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setSampledFastVerifyOverrideForTest(val: u8) u8 {
    return g_sampled_fast_verify_flag.swap(val, .monotonic);
}

pub fn groupGdnBatCacheEnabled() bool {
    const cached = g_group_gdn_batcache_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_BATCACHE")) |v| v[0] == '1' else false;
    g_group_gdn_batcache_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupGdnBatCacheOverrideForTest(val: u8) u8 {
    return g_group_gdn_batcache_flag.swap(val, .monotonic);
}

pub fn groupGdnBatchCommitEnabled() bool {
    const cached = g_group_gdn_batch_commit_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_BATCH_COMMIT")) |v| v[0] == '1' else false;
    g_group_gdn_batch_commit_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn groupGdnNoRootEnabled() bool {
    const cached = g_group_gdn_no_root_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_NO_ROOT")) |v| v[0] == '1' else false;
    g_group_gdn_no_root_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn groupGdnFuseI8Enabled() bool {
    const cached = g_group_gdn_fuse_i8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_FUSE_I8")) |v| v[0] == '1' else false;
    g_group_gdn_fuse_i8_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn groupGdnLazyCommitEnabled() bool {
    const cached = g_group_gdn_lazy_commit_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_GDN_LAZY_COMMIT")) |v| v[0] == '1' else false;
    g_group_gdn_lazy_commit_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupGdnLazyCommitOverrideForTest(val: u8) u8 {
    return g_group_gdn_lazy_commit_flag.swap(val, .monotonic);
}

pub fn groupAttnFuseI8Enabled() bool {
    const cached = g_group_attn_fuse_i8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_ATTN_FUSE_I8")) |v| v[0] == '1' else false;
    g_group_attn_fuse_i8_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn groupCommitLeanEnabled() bool {
    const cached = g_group_commit_lean_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_COMMIT_LEAN")) |v| v[0] == '1' else false;
    g_group_commit_lean_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn groupPersistGdnEnabled() bool {
    const cached = g_group_persist_gdn_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_PERSIST_GDN")) |v| v[0] == '1' else false;
    g_group_persist_gdn_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupPersistGdnOverrideForTest(val: u8) u8 {
    return g_group_persist_gdn_flag.swap(val, .monotonic);
}

pub fn groupPersistPleEnabled() bool {
    const cached = g_group_persist_ple_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_PERSIST_PLE")) |v| v[0] == '1' else false;
    g_group_persist_ple_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupPersistPleOverrideForTest(val: u8) u8 {
    return g_group_persist_ple_flag.swap(val, .monotonic);
}

pub fn groupRaggedPadEnabled() bool {
    const cached = g_group_ragged_pad_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_RAGGED_PAD")) |v| v[0] == '1' else false;
    g_group_ragged_pad_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupRaggedPadOverrideForTest(val: u8) u8 {
    return g_group_ragged_pad_flag.swap(val, .monotonic);
}

/// True when either batched GDN state cache writer is enabled: the MTP group fill
/// (`groupGdnBatCacheEnabled`) or plain `gdn.forwardBatchedDecode` (`gdnBatStateCacheEnabled`, default on).
/// Any MTP `set_state` must invalidate in either case, or a recycled slot ctx pointer can alias a stale entry.
fn gdnBatCacheAnyEnabled() bool {
    return groupGdnBatCacheEnabled() or gdn.gdnBatStateCacheEnabled();
}

pub fn groupPleFusedEnabled() bool {
    const cached = g_group_ple_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_PLE_FUSED")) |v| v[0] == '1' else false;
    g_group_ple_fused_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn setGroupPleFusedOverrideForTest(val: u8) u8 {
    return g_group_ple_fused_flag.swap(val, .monotonic);
}

pub fn df2FusedSoloSampledEnabled() bool {
    const cached = g_df2_fused_solo_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO")) |v| v[0] != '0' else true;
    g_df2_fused_solo_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn buildProfEnabled() bool {
    const cached = g_verify_build_prof_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_BUILD_PROF")) |v| (v[0] != 0 and v[0] != '0') else false;
    g_verify_build_prof_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn lazyDraftEnabled() bool {
    const cached = g_lazy_draft_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_LAZY_DRAFT")) |v| v[0] != '0' else true;
    g_lazy_draft_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

var g_group_prof_rounds: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_draft_ns: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_vbuild_ns: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_veval_ns: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_commit_ns: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_tot_ns: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_group_prof_mtot: [max_group_lanes + 1]std.atomic.Value(u64) = @splat(.init(0));
var g_verify_group_rl_cnt: [max_group_lanes + 1]std.atomic.Value(u32) = @splat(.init(0));
var g_round_prof_all_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on('2')

fn profEnabled() bool {
    const cached = g_mtp_prof_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("QWEN4_MTP_PROFILE")) |v|
        (v[0] != 0 and v[0] != '0')
    else if (std.c.getenv("MLX_SERVE_QWEN4_MTP_PROF")) |v|
        (v[0] != 0 and v[0] != '0')
    else if (std.c.getenv("MLX_SERVE_QWEN4_ROUND_PROF")) |v|
        (v[0] != 0 and v[0] != '0')
    else
        false;
    g_mtp_prof_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn roundProfAll() bool {
    const cached = g_round_prof_all_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_ROUND_PROF")) |v| v[0] == '2' else false;
    g_round_prof_all_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn treeStaticEnabled() bool {
    const cached = g_tree_static_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_TREE_STATIC")) |v| v[0] == '1' else false;
    g_tree_static_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn mtpQ4Enabled() bool {
    const cached = g_mtp_q4_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_Q4")) |v| v[0] != '0' else true;
    g_mtp_q4_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn mtpHint8ToQ4Enabled() bool {
    const cached = g_mtp_hint8_to_q4_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_HINT8_TO_Q4")) |v| v[0] == '1' else false;
    g_mtp_hint8_to_q4_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn gemvFuseRotEnabled() bool {
    const cached = g_gemv_fuse_rot_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GEMV_FUSE_ROT")) |v| v[0] == '1' else false;
    g_gemv_fuse_rot_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn verifyLmQ2Enabled() bool {
    const cached = g_verify_lm_q2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_VERIFY_LM_Q2")) |v| v[0] != '0' else true;
    g_verify_lm_q2_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn draftLmNorerankEnabled() bool {
    const cached = g_draft_lm_norerank_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DRAFT_LM_NORERANK")) |v| v[0] == '1' else false;
    g_draft_lm_norerank_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn gdnStridedVerifyEnabled() bool {
    const cached = g_gdn_strided_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_STRIDED")) |v| v[0] != '0' else true;
    g_gdn_strided_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn gdnVerifySuperfuseEnabled() bool {
    const cached = g_gdn_verify_superfuse_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_VERIFY_SUPERFUSE")) |v| v[0] != '0' else true;
    g_gdn_verify_superfuse_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn attnJoinedFastEnabled() bool {
    const cached = g_attn_joined_fast_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_JOINED_PREP")) |v| v[0] != '0' else true;
    g_attn_joined_fast_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn headNormRotEnabled() bool {
    const cached = g_head_norm_rot_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_HEAD_NORM_ROT")) |v| v[0] != '0' else true;
    g_head_norm_rot_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn qsaFuseDecEnabled() bool {
    const cached = g_qsa_fuse_dec_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_FUSE_DEC")) |v| v[0] == '1' else false;
    g_qsa_fuse_dec_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in B=1 solo Multi-Q KV-shared tree QSA SDPA (`MLX_SERVE_QWEN4_QSA_SOLO_MULTIQ=1`, default OFF):
/// routes `B=1` `seq_len=2..8` sparse tree SDPA through `tnx.qsa.qsaGatherSdpaTreeBatch` (`QSA_KERNEL=37` for `seq_len=2..5` when `TNX_QSA_TREE_MULTIQ=2`).
pub fn qsaSoloMultiqEnabled() bool {
    const cached = g_qsa_solo_multiq_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SOLO_MULTIQ")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_qsa_solo_multiq_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn qsaVerifyBatchEnabled() bool {
    const cached = g_qsa_verify_batch_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_VERIFY_BATCH")) |v| v[0] != '0' else true;
    g_qsa_verify_batch_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn treeVerifyV2Enabled() bool {
    const cached = g_tree_verify_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_TREE_VERIFY_V2")) |v| v[0] == '1' else false;
    g_tree_verify_v2_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn gdnStateFastCommitEnabled() bool {
    const cached = g_gdn_state_fast_commit_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_STATE_FAST_COMMIT")) |v| v[0] == '1' else false;
    g_gdn_state_fast_commit_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn gdnSkipSliceEvalEnabled() bool {
    const cached = g_gdn_skip_slice_eval_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_GDN_SKIP_SLICE_EVAL")) |v| v[0] == '1' else false;
    g_gdn_skip_slice_eval_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn dflash2DeferCommitMode() u8 {
    const cached = g_df2_defer_commit_flag.load(.monotonic);
    if (cached != 0) return cached - 1;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_DFLASH2_DEFER_COMMIT")) |v| switch (v[0]) {
        '1' => 1,
        '2' => 2,
        else => 0,
    } else 0;
    g_df2_defer_commit_flag.store(mode + 1, .monotonic);
    return mode;
}

fn df2AsyncCtxEnabled() bool {
    const cached = g_df2_async_ctx_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_ASYNC_CTX")) |v| v[0] == '1' else false;
    g_df2_async_ctx_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn verifyKickSchedEnabled() bool {
    const cached = g_verify_kick_sched_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_VERIFY_KICK_SCHED")) |v| v[0] == '1' else false;
    g_verify_kick_sched_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn profDetailEnabled() bool {
    const cached = g_prof_detail_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("QWEN4_MTP_PROF_DETAIL")) |v| v[0] == '1' else false;
    g_prof_detail_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

const MtpDetailStats = struct {
    kv_init_ns: u64 = 0,
    draft_steps: usize = 0,
    step_body_ns: [8]u64 = @splat(0),
    step_lm_ns: [8]u64 = @splat(0),
    picks_eval_ns: u64 = 0,
    embed_ns: u64 = 0,
    ple_ns: u64 = 0,
    hc_attn_ns: u64 = 0,
    gdn_qkvz_ns: u64 = 0,
    gdn_ab_ns: u64 = 0,
    gdn_core_ns: u64 = 0,
    gdn_out_ns: u64 = 0,
    attn_proj_ns: u64 = 0,
    attn_qsa_sel_ns: u64 = 0,
    attn_sdpa_ns: u64 = 0,
    attn_oproj_ns: u64 = 0,
    hc_mlp_ns: u64 = 0,
    moe_ns: u64 = 0,
    mixer_lm_ns: u64 = 0,

    fn mark(arrs: []const Array, prev_ns: *u64) u64 {
        var valid: [8]Array = undefined;
        var n: usize = 0;
        for (arrs) |a| {
            if (a.ctx != null and n < valid.len) {
                valid[n] = a;
                n += 1;
            }
        }
        if (n > 0) {
            evalAsyncSlice(valid[0..n]);
            for (valid[0..n]) |a| _ = mlx.mlx_array_eval(a);
        }
        const now = mtpProfNowNs();
        const dt = now - prev_ns.*;
        prev_ns.* = now;
        return dt;
    }

    fn ms(ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
    }
};

threadlocal var tl_mtp_detail: ?*MtpDetailStats = null;
threadlocal var tl_detail_step: usize = 0;

fn standardHint8DecodeEligible(lw: *const h8l.LinearWeight, m: c_int, s: Stream) bool {
    if (lw.* != .hint8 or h8l.trunkQ4AllEnabled() or !mlx.streamIsGpu(s)) return false;
    if (m < 1 or m > tnx.hint8_gemv.max_m) return false;
    const hw = &lw.hint8;
    if (hw.decode_q4 != null or hw.fmt.scale != .block or hw.fmt.h != 256 or hw.fmt.b != 256) return false;
    const n: c_int = @intCast(hw.rows);
    const k: c_int = @intCast(hw.cols);
    if (h8l.w8a16DecodeActive(m, n, k) or h8l.decW32Active(m, n, k)) return false;
    if (h8l.w8a8DecodeActiveForShape(m, n)) return false;
    return true;
}

fn matmulStandardHint8PreRotated2d(x_rot: Array, lw: *const h8l.LinearWeight, batch: c_int, seq_len: c_int, out_dt: mlx.mlx_dtype, s: Stream) !Array {
    const m = batch * seq_len;
    if (out_dt == .bfloat16 and standardHint8DecodeEligible(lw, m, s)) {
        const hw = &lw.hint8;
        const nsg: c_int = if (hw.rows <= 512) 2 else 4;
        return try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, hw.q, hw.s, .bfloat16, nsg, s);
    }
    return try h8l.matmulWithPreRotated2d(x_rot, lw, batch, seq_len, out_dt, s);
}

fn verifyEvalEvery() usize {
    const cached = g_verify_eval_every.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_VERIFY_EVAL_EVERY")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, s, 10) catch 1;
        break :blk @max(0, parsed);
    } else 1;
    g_verify_eval_every.store(val, .monotonic);
    return @intCast(val);
}

fn verifyEvalKick() usize {
    const cached = g_verify_eval_kick.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_VERIFY_EVAL_KICK")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, s, 10) catch 4;
        break :blk @max(0, parsed);
    } else 4;
    g_verify_eval_kick.store(val, .monotonic);
    return @intCast(val);
}

fn groupEvalKick() i32 {
    const cached = g_group_eval_kick.load(.monotonic);
    if (cached != -2) return cached;
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_EVAL_KICK")) |raw| blk: {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, s, 10) catch -1;
        if (parsed < 0) break :blk -1;
        if (parsed == 0) break :blk 0;
        break :blk std.math.clamp(parsed, 1, 40);
    } else -1;
    g_group_eval_kick.store(val, .monotonic);
    return val;
}

pub fn evObserveAccept(a: []f32, drafted: u32, accepted: u32, beta: f32) void {
    var i: usize = 0;
    while (i < accepted and i < a.len) : (i += 1) a[i] += beta * (1.0 - a[i]);
    if (accepted < drafted and accepted < a.len) a[accepted] += beta * (0.0 - a[accepted]);
}

pub fn evObserveCost(cost_ms: *[13]f32, cost_n: *[13]u32, m: u32, ms: f32) void {
    if (m == 0 or m >= 13 or !(ms > 0.0) or std.math.isNan(ms) or std.math.isInf(ms)) return;
    const idx: usize = @intCast(m);
    if (cost_n[idx] == 0) {
        cost_ms[idx] = ms;
    } else {
        cost_ms[idx] += 0.25 * (ms - cost_ms[idx]);
    }
    cost_n[idx] +|= 1;
}

pub fn evExpectedTokens(a: []const f32, m: u32) f32 {
    var chain: f32 = 1.0;
    var tok: f32 = 1.0;
    var k: u32 = 0;
    while (k < m and k < a.len) : (k += 1) {
        chain *= a[k];
        tok += chain;
    }
    return tok;
}

pub fn evRoundCostMs(cost_ms: *const [13]f32, cost_n: *const [13]u32, m: u32) f32 {
    const clamped_m = std.math.clamp(m, 1, 12);
    if (cost_n[clamped_m] > 0 and cost_ms[clamped_m] > 0.0) return cost_ms[clamped_m];

    var widest: u32 = 0;
    var w: u32 = 12;
    while (w >= 1) : (w -= 1) {
        if (cost_n[w] > 0 and cost_ms[w] > 0.0) {
            widest = w;
            break;
        }
        if (w == 1) break;
    }
    if (widest > 0 and clamped_m > widest) {
        var slope: f32 = 2.2;
        if (widest > 1) {
            var wp: u32 = widest - 1;
            while (wp >= 1) : (wp -= 1) {
                if (cost_n[wp] > 0 and cost_ms[wp] > 0.0) {
                    const est = (cost_ms[widest] - cost_ms[wp]) / @as(f32, @floatFromInt(widest - wp));
                    slope = @max(est, 2.2);
                    break;
                }
                if (wp == 1) break;
            }
        }
        return cost_ms[widest] + slope * @as(f32, @floatFromInt(clamped_m - widest));
    }
    return 12.0 + 2.2 * @as(f32, @floatFromInt(clamped_m));
}

pub fn evPlanDepth(
    a: []const f32,
    cost_ms: *const [13]f32,
    cost_n: *const [13]u32,
    min_d_in: u32,
    max_d_in: u32,
    standing_in: u32,
    rounds: u32,
) u32 {
    const lo = std.math.clamp(min_d_in, 1, 12);
    const hi = std.math.clamp(@max(lo, max_d_in), lo, 12);
    if (lo == hi) return lo;

    const st_d = if (standing_in == 0) std.math.clamp(cfg_mod.default_draft_depth, lo, hi) else std.math.clamp(standing_in, lo, hi);
    if (standing_in > 0 and st_d < hi and cost_n[st_d] > 0 and st_d < a.len and a[st_d] > 0.35) {
        if (cost_n[st_d + 1] == 0 or (rounds > 0 and rounds % 16 == 0)) {
            return st_d + 1;
        }
    }

    var best_m: u32 = st_d;
    var best_r: f32 = -1.0;
    var standing_r: f32 = 0.0;
    var m: u32 = lo;
    while (m <= hi) : (m += 1) {
        const tok = evExpectedTokens(a, m);
        const ms = @max(evRoundCostMs(cost_ms, cost_n, m), 0.1);
        const r = tok / ms;
        if (m == st_d) standing_r = r;
        if (r > best_r) {
            best_r = r;
            best_m = m;
        }
    }
    if (standing_in >= lo and standing_in <= hi and best_m != st_d and standing_r > 0.0 and best_r <= standing_r * 1.03) {
        return st_d;
    }
    return best_m;
}

pub fn treeEnabled() bool {
    const cached = g_tree_enabled_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = blk: {
        const raw = std.c.getenv("MLX_SERVE_QWEN4_MTP_TREE") orelse break :blk false;
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len == 0) break :blk false;
        break :blk std.ascii.eqlIgnoreCase(s, "1") or
            std.ascii.eqlIgnoreCase(s, "true") or
            std.ascii.eqlIgnoreCase(s, "on") or
            std.ascii.eqlIgnoreCase(s, "yes");
    };
    g_tree_enabled_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

var g_tree_widths_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_tree_widths_cached: bool = false;
var g_tree_widths_val: [8]u32 = .{ 2, 3, 2, 0, 0, 0, 0, 0 };

pub fn configuredTreeWidths() [8]u32 {
    _ = std.c.pthread_mutex_lock(&g_tree_widths_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_tree_widths_mu);
    if (g_tree_widths_cached) return g_tree_widths_val;
    var widths = [8]u32{ 2, 3, 2, 0, 0, 0, 0, 0 };
    if (std.c.getenv("MLX_SERVE_QWEN4_MTP_TREE_WIDTHS")) |raw| {
        const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (s.len > 0) {
            var parsed: [8]u32 = @splat(0);
            var it = std.mem.splitScalar(u8, s, ',');
            var idx: usize = 0;
            var ok = true;
            while (it.next()) |part| {
                if (idx >= 8) {
                    ok = false;
                    break;
                }
                const trimmed = std.mem.trim(u8, part, " \t");
                const val = std.fmt.parseInt(u32, trimmed, 10) catch {
                    ok = false;
                    break;
                };
                parsed[idx] = val;
                idx += 1;
            }
            if (ok and idx > 0 and parsed[0] > 0) {
                widths = parsed;
            }
        }
    }
    var rem: u32 = @intCast(max_tree_nodes - 1);
    for (&widths) |*w| {
        if (w.* > rem) w.* = rem;
        rem -= w.*;
    }
    g_tree_widths_val = widths;
    g_tree_widths_cached = true;
    return widths;
}

pub const TreeSpec = struct {
    len: usize = 0,
    max_depth: i32 = 0,
    parents: [max_tree_nodes]i32 = @splat(-1),
    depths: [max_tree_nodes]i32 = @splat(0),
    anc_masks: [max_tree_nodes]u32 = @splat(0),
    tokens: [max_tree_nodes]u32 = @splat(0),
    cum_lp: [max_tree_nodes]f32 = @splat(0.0),
    is_stop: [max_tree_nodes]bool = @splat(false),

    pub fn initLinear(toks: []const u32) TreeSpec {
        std.debug.assert(toks.len >= 1 and toks.len <= max_tree_nodes);
        var t: TreeSpec = .{ .len = toks.len };
        for (toks, 0..) |tok, i| {
            t.tokens[i] = tok;
            t.parents[i] = if (i == 0) -1 else @intCast(i - 1);
        }
        t.finalize();
        return t;
    }

    pub fn finalize(self: *TreeSpec) void {
        var md: i32 = 0;
        for (0..self.len) |i| {
            const p = self.parents[i];
            if (p < 0) {
                self.depths[i] = 0;
                self.anc_masks[i] = @as(u32, 1) << @intCast(i);
            } else {
                const pu: usize = @intCast(p);
                self.depths[i] = self.depths[pu] + 1;
                self.anc_masks[i] = self.anc_masks[pu] | (@as(u32, 1) << @intCast(i));
            }
            if (self.depths[i] > md) md = self.depths[i];
        }
        self.max_depth = md;
    }

    pub fn isLinearChain(self: *const TreeSpec) bool {
        if (self.len == 0) return false;
        if (self.parents[0] != -1) return false;
        for (1..self.len) |i| {
            if (self.parents[i] != @as(i32, @intCast(i - 1))) return false;
        }
        return true;
    }

    pub fn fillPathRows(self: *const TreeSpec, row_idx: usize, out: []i32) void {
        const d: usize = @intCast(self.depths[row_idx]);
        std.debug.assert(out.len > d);
        @memset(out, @intCast(row_idx));
        var cur: i32 = @intCast(row_idx);
        var pos: usize = d + 1;
        while (pos > 0) {
            pos -= 1;
            out[pos] = cur;
            cur = self.parents[@intCast(cur)];
        }
    }

    pub fn fillRowAttnPaths(self: *const TreeSpec, out: []i32) void {
        const maxd: usize = @intCast(self.max_depth + 1);
        std.debug.assert(out.len == self.len * maxd);
        for (0..self.len) |i| {
            self.fillPathRows(i, out[i * maxd .. (i + 1) * maxd]);
        }
    }
};

const LinearTreeArrays = struct {
    table: Array = .{ .ctx = null },
    anc: Array = .{ .ctx = null },
    anc1: Array = .{ .ctx = null }, // [1] uint32 mask `(1<<len)-1` for linear draft steps
    depth: Array = .{ .ctx = null },
    path: Array = .{ .ctx = null },
    paths_host: [max_tree_nodes * max_tree_nodes]i32 = @splat(0),
};

var g_lin_tree_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_lin_tree_cache: [max_tree_nodes + 1]LinearTreeArrays = @splat(.{});

/// Return a pointer to lazily pre-allocated static device arrays for linear chains of length `1..max_tree_nodes`.
/// Entries in `g_lin_tree_cache` are write-once for process lifetime, so the returned pointer stays valid after unlock.
fn getLinearTreeArraysPtr(len: usize) *const LinearTreeArrays {
    std.debug.assert(len >= 1 and len <= max_tree_nodes);
    _ = std.c.pthread_mutex_lock(&g_lin_tree_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lin_tree_mu);
    const cached = &g_lin_tree_cache[len];
    if (cached.table.ctx != null) return cached;

    var parents: [max_tree_nodes]i32 = undefined;
    var depths: [max_tree_nodes]i32 = undefined;
    var ancs: [max_tree_nodes]u32 = undefined;
    for (0..len) |i| {
        parents[i] = if (i == 0) -1 else @intCast(i - 1);
        depths[i] = @intCast(i);
        ancs[i] = (@as(u32, 1) << @as(u5, @intCast(i + 1))) - 1;
    }
    var table_buf: [6 * max_tree_nodes]i32 = undefined;
    gdn_dec.treeTable(parents[0..len], table_buf[0 .. 6 * len]);

    var paths_flat: [max_tree_nodes * max_tree_nodes]i32 = @splat(0);
    var lin_spec: TreeSpec = .{ .len = len };
    @memcpy(lin_spec.parents[0..len], parents[0..len]);
    lin_spec.finalize();
    lin_spec.fillRowAttnPaths(paths_flat[0 .. len * len]);

    const len_c: c_int = @intCast(len);
    cached.* = .{
        .table = mlx.mlx_array_new_data(&table_buf, &[_]c_int{@intCast(6 * len)}, 1, .int32),
        .anc = mlx.mlx_array_new_data(&ancs, &[_]c_int{len_c}, 1, .uint32),
        .anc1 = mlx.mlx_array_new_data(&ancs[len - 1], &[_]c_int{1}, 1, .uint32),
        .depth = mlx.mlx_array_new_data(&depths, &[_]c_int{len_c}, 1, .int32),
        .path = mlx.mlx_array_new_data(&paths_flat, &[_]c_int{ len_c, len_c }, 2, .int32),
        .paths_host = paths_flat,
    };
    return cached;
}

/// Return lazily pre-allocated static device arrays for linear chains of length `1..max_tree_nodes`.
fn getLinearTreeArrays(len: usize) LinearTreeArrays {
    return getLinearTreeArraysPtr(len).*;
}

var g_lin_grp_anc_cache: [max_group_lanes + 1][max_tree_nodes + 1]Array = @splat(@splat(.{ .ctx = null }));

/// Cached host-built `[n_lanes * len]` uint32 ancestor-mask array for uniform-width group verify (0 GPU ops).
fn getLinearGroupAnc(n_lanes: usize, len: usize) !Array {
    std.debug.assert(n_lanes >= 1 and n_lanes <= max_group_lanes and len >= 1 and len <= max_tree_nodes);
    _ = std.c.pthread_mutex_lock(&g_lin_tree_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lin_tree_mu);
    const slot = &g_lin_grp_anc_cache[n_lanes][len];
    if (slot.ctx == null) {
        var buf: [max_group_lanes * max_tree_nodes]u32 = undefined;
        var at: usize = 0;
        for (0..n_lanes) |_| {
            for (0..len) |ti| {
                buf[at] = (@as(u32, 1) << @as(u5, @intCast(ti + 1))) - 1;
                at += 1;
            }
        }
        slot.* = mlx.mlx_array_new_data(&buf, &[_]c_int{@intCast(at)}, 1, .uint32);
    }
    return try cmm.cloneArr(slot.*);
}

const RopeProbeEntry = struct {
    rd: c_int = 0,
    arr: Array = .{ .ctx = null },
};
var g_rope_probe_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_rope_probes: [max_tree_nodes + 1]RopeProbeEntry = @splat(.{});
var g_rope_bat_probe: RopeProbeEntry = .{};
const max_rope_bat_rows: c_int = 1024;

var g_dense_seq_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_dense_seq_arr: Array = .{ .ctx = null };

/// Cached `[1, 1, kb_stride]` int32 `[0, 1, ..., kb_stride - 1]` sequence for batched dense SDPA (`kb_stride <= 516`).
fn getDenseSeqRow(kb_stride: c_int, s: Stream) !Array {
    var base: Array = .{ .ctx = null };
    {
        _ = std.c.pthread_mutex_lock(&g_dense_seq_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_dense_seq_mu);
        if (g_dense_seq_arr.ctx == null) {
            var seq_buf: [516]i32 = undefined;
            for (0..516) |bi| seq_buf[bi] = @intCast(bi);
            g_dense_seq_arr = mlx.mlx_array_new_data(&seq_buf, &[_]c_int{ 1, 1, 516 }, 3, .int32);
        }
        base = g_dense_seq_arr;
    }
    if (kb_stride == 516) return try cmm.cloneArr(base);
    var sl = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sl);
    const st3 = [_]c_int{ 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sl, base, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, kb_stride }, 3, &st3, 3, s));
    return sl;
}

/// Build concatenated RoPE angle rows `[m_c * rd]` across all lanes in 1 `mlx_fast_rope_dynamic` dispatch.
pub fn ropeAngleRowsBatchDynamic(
    s: Stream,
    rd: c_int,
    rope_theta: f32,
    offsets: []const c_int,
    row_lens: []const c_int,
    m_c: c_int,
    allocator: std.mem.Allocator,
) !?Array {
    if (m_c < 1 or m_c > max_rope_bat_rows or rd <= 0 or rd > 256 or @rem(rd, 2) != 0) return null;
    var probe: Array = .{ .ctx = null };
    {
        _ = std.c.pthread_mutex_lock(&g_rope_probe_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rope_probe_mu);
        if (g_rope_bat_probe.arr.ctx == null) {
            const n: usize = @intCast(rd);
            const rows_u: usize = @intCast(max_rope_bat_rows);
            const total = n * rows_u;
            const buf = try allocator.alloc(f32, total);
            defer allocator.free(buf);
            for (buf, 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
            g_rope_bat_probe = .{
                .rd = rd,
                .arr = mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ max_rope_bat_rows, 1, 1, rd }, 4, .float32),
            };
        }
        if (g_rope_bat_probe.rd == rd) probe = g_rope_bat_probe.arr;
    }
    if (probe.ctx == null) return null;

    var pos_flat: [@intCast(max_rope_bat_rows)]i32 = undefined;
    var at: usize = 0;
    for (offsets, row_lens) |off, rl| {
        const rlu: usize = @intCast(rl);
        for (0..rlu) |t| {
            pos_flat[at] = @intCast(off + @as(c_int, @intCast(t)));
            at += 1;
        }
    }
    const pos_arr = mlx.mlx_array_new_data(&pos_flat, &[_]c_int{m_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos_arr);

    var probe_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probe_sl);
    if (m_c == max_rope_bat_rows) {
        try mlx.check(mlx.mlx_array_set(&probe_sl, probe));
    } else {
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&probe_sl, probe, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ m_c, 1, 1, rd }, 4, &st4, 4, s));
    }
    var rotated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rotated);
    try mlx.check(mlx.mlx_fast_rope_dynamic(&rotated, probe_sl, rd, false, .{ .value = rope_theta, .has_value = true }, 1.0, pos_arr, .{ .ctx = null }, s));
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, rotated, &[_]c_int{m_c * rd}, 1, s));
    return flat;
}

fn ropeAngleRowsCached(
    s: Stream,
    rd: c_int,
    rope_theta: f32,
    offset: c_int,
    rows: c_int,
    allocator: std.mem.Allocator,
) !Array {
    if (rows >= 1 and rows <= max_tree_nodes and rd > 0 and rd <= 256 and @rem(rd, 2) == 0) {
        const ru: usize = @intCast(rows);
        var probe: Array = .{ .ctx = null };
        {
            _ = std.c.pthread_mutex_lock(&g_rope_probe_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_rope_probe_mu);
            const entry = &g_rope_probes[ru];
            if (entry.arr.ctx == null) {
                const n: usize = @intCast(rd);
                var buf: [max_tree_nodes * 256]f32 = undefined;
                const total = n * ru;
                for (buf[0..total], 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
                entry.* = .{
                    .rd = rd,
                    .arr = mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, 1, rows, rd }, 4, .float32),
                };
            }
            if (entry.rd == rd) probe = entry.arr;
        }
        if (probe.ctx != null) {
            var rotated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rotated);
            try mlx.check(mlx.mlx_fast_rope(&rotated, probe, rd, false, .{ .value = rope_theta, .has_value = true }, 1.0, offset, .{ .ctx = null }, s));
            var flat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, rotated, &[_]c_int{rows * rd}, 1, s));
            return flat;
        }
    }
    return try qk_norm_rope.ropeAngleRows(s, rd, .{ .value = rope_theta, .has_value = true }, .{ .ctx = null }, offset, rows, allocator, 1.0, 1.0);
}

pub const MtpWeights = struct {
    prefix: []const u8,
    pre_norm_emb: Array, // [hidden] bf16
    pre_norm_hid: Array, // [hc * hidden] bf16
    fc_emb: LinearWeight, // [hidden, hidden]
    fc_hid: LinearWeight, // [hidden, hidden] per-stream or [hidden, hc * hidden]
    fc_hid_flat: bool,
    hc_attn: hc.HcWeights,
    self_attn: attn.FullAttnWeights,
    hc_mlp: hc.HcWeights,
    moe: h8m.MoeWeights,
    mixer: hc.HcWeights,
    hint8_linears: u32 = 0,
    bf16_linears: u32 = 0,
    q4_linears: u32 = 0,
    hint8_moes: u32 = 0,
    hint4l_moes: u32 = 0,
    q4_moes: u32 = 0,
    bf16_moes: u32 = 0,

    pub fn deinit(self: *MtpWeights) void {
        cmm.freeArr(&self.pre_norm_emb);
        cmm.freeArr(&self.pre_norm_hid);
        self.fc_emb.deinit();
        self.fc_hid.deinit();
        self.hc_attn.deinit();
        self.self_attn.deinit();
        self.hc_mlp.deinit();
        self.moe.deinit();
        self.mixer.deinit();
    }

    pub fn residentBytes(self: *const MtpWeights) u64 {
        var bytes: u64 = 0;
        bytes += cmm.arrayNbytes(self.pre_norm_emb);
        bytes += cmm.arrayNbytes(self.pre_norm_hid);
        bytes += self.fc_emb.residentBytes() + self.fc_hid.residentBytes();
        bytes += self.hc_attn.down.residentBytes() + self.hc_attn.up.residentBytes();
        if (self.hc_attn.inject) |*inj_a| bytes += inj_a.residentBytes();
        bytes += if (self.self_attn.joined_qkvi) |*jq|
            jq.residentBytes()
        else
            self.self_attn.q_proj.residentBytes() + self.self_attn.k_proj.residentBytes() +
                self.self_attn.v_proj.residentBytes() + self.self_attn.idx_qk.residentBytes();
        if (self.self_attn.joined_kvi) |*jk| bytes += jk.residentBytes();
        bytes += self.self_attn.o_proj.residentBytes();
        bytes += self.hc_mlp.down.residentBytes() + self.hc_mlp.up.residentBytes();
        if (self.hc_mlp.inject) |*inj_m| bytes += inj_m.residentBytes();
        bytes += self.moe.residentBytes();
        bytes += self.mixer.down.residentBytes() + self.mixer.up.residentBytes();
        return bytes;
    }
};

const MtpReader = struct {
    src: *const kit.abi.quant.Source,
    s: Stream,
    eval_list: *std.ArrayList(Array),
    allocator: std.mem.Allocator,
    hint8_linears: u32 = 0,
    bf16_linears: u32 = 0,
    q4_linears: u32 = 0,
    hint8_moes: u32 = 0,
    hint4l_moes: u32 = 0,
    q4_moes: u32 = 0,
    bf16_moes: u32 = 0,

    fn borrow(self: *const MtpReader, name: []const u8) !Array {
        const a = self.src.tensor(name);
        if (a.ctx == null) return .{ .ctx = null };
        return try cmm.cloneArr(.{ .ctx = a.ctx });
    }

    fn need(self: *const MtpReader, name: []const u8) !Array {
        const a = try self.borrow(name);
        if (a.ctx == null) {
            log.err("[qwen4_hint8] missing MTP weight tensor: {s}\n", .{name});
            return error.MissingWeight;
        }
        return a;
    }

    fn track(self: *MtpReader, arr: Array) !void {
        if (arr.ctx != null) try self.eval_list.append(self.allocator, arr);
    }

    fn trackLinear(self: *MtpReader, lw: *const LinearWeight) !void {
        switch (lw.*) {
            .bf16 => |a| try self.track(a),
            .hint8 => |hw| {
                try self.track(hw.q);
                try self.track(hw.s);
            },
            .q4 => |qw| {
                try self.track(qw.w);
                try self.track(qw.scales);
                try self.track(qw.biases);
            },
        }
    }

    fn maybeBuildDecodeQ4(self: *MtpReader, lw: *LinearWeight) !void {
        if (lw.* != .hint8) return;
        try h8l.buildDecodeQ4(&lw.hint8, self.s);
        if (lw.hint8.decode_q4) |dq| {
            try self.track(dq.w);
            try self.track(dq.scales);
            try self.track(dq.biases);
            self.q4_linears += 1;
        }
    }

    fn loadLinear(self: *MtpReader, base: []const u8, scale_mul: ?f32) !LinearWeight {
        return self.loadLinearOptQ4(base, scale_mul, false);
    }

    fn loadLinearOptQ4(self: *MtpReader, base: []const u8, scale_mul: ?f32, allow_q4: bool) !LinearWeight {
        var nb: [320]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{base});
        const w = try self.need(w_name);
        const dt = mlx.mlx_array_dtype(w);
        if (dt == .int8) {
            errdefer _ = mlx.mlx_array_free(w);
            var sb: [320]u8 = undefined;
            const s_name = try std.fmt.bufPrint(&sb, "{s}.scales", .{base});
            var sc = try self.need(s_name);
            errdefer _ = mlx.mlx_array_free(sc);
            if (mlx.mlx_array_dtype(sc) != .float32) {
                var sc32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&sc32, sc, .float32, self.s));
                _ = mlx.mlx_array_free(sc);
                sc = sc32;
            }
            if (scale_mul) |mul| {
                const mv = mlx.mlx_array_new_float(mul);
                defer _ = mlx.mlx_array_free(mv);
                var scaled = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_multiply(&scaled, sc, mv, self.s));
                _ = mlx.mlx_array_free(sc);
                sc = scaled;
            }
            const wsh = mlx.getShape(w);
            if (wsh.len != 2) return error.InvalidHint8Shape;
            const rows: u32 = @intCast(wsh[0]);
            const cols: u32 = @intCast(wsh[1]);
            const fmt = tnx.hint8Format(cols) orelse return error.InvalidHint8Shape;
            try self.track(w);
            try self.track(sc);
            self.hint8_linears += 1;
            return .{ .hint8 = .{ .q = w, .s = sc, .fmt = fmt, .rows = rows, .cols = cols } };
        }

        defer _ = mlx.mlx_array_free(w);
        var w_use = try cmm.cloneArr(w);
        defer _ = mlx.mlx_array_free(w_use);
        if (dt != .bfloat16) {
            var bf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&bf, w_use, .bfloat16, self.s));
            _ = mlx.mlx_array_free(w_use);
            w_use = bf;
        }
        if (scale_mul) |mul| {
            var f32_w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32_w);
            try mlx.check(mlx.mlx_astype(&f32_w, w_use, .float32, self.s));
            const mv = mlx.mlx_array_new_float(mul);
            defer _ = mlx.mlx_array_free(mv);
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, f32_w, mv, self.s));
            var scaled_bf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&scaled_bf, scaled, .bfloat16, self.s));
            _ = mlx.mlx_array_free(w_use);
            w_use = scaled_bf;
        }
        if (allow_q4 and mtpQ4Enabled()) {
            const wsh = mlx.getShape(w_use);
            if (wsh.len == 2 and wsh[0] >= 64 and wsh[1] >= 256 and @rem(wsh[1], 64) == 0) {
                var q4w = try h8l.quantizeBf16ToQ4(w_use, 4, 64, self.s);
                errdefer q4w.deinit();
                try self.track(q4w.w);
                try self.track(q4w.scales);
                try self.track(q4w.biases);
                self.q4_linears += 1;
                return .{ .q4 = q4w };
            }
        }
        var wt = mlx.mlx_array_new();
        errdefer cmm.freeArr(&wt);
        try mlx.check(mlx.mlx_transpose(&wt, w_use, self.s));
        var wt_c = mlx.mlx_array_new();
        errdefer cmm.freeArr(&wt_c);
        try mlx.check(mlx.mlx_contiguous(&wt_c, wt, true, self.s));
        cmm.freeArr(&wt);
        try self.track(wt_c);
        self.bf16_linears += 1;
        return .{ .bf16 = wt_c };
    }

    fn loadNorm(self: *MtpReader, full: []const u8, add_delta: bool, reshape_2d: ?[2]c_int) !Array {
        const raw = try self.need(full);
        defer _ = mlx.mlx_array_free(raw);
        var cur = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cur);
        if (add_delta) {
            var f32_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f32_a);
            try mlx.check(mlx.mlx_astype(&f32_a, raw, .float32, self.s));
            const one = mlx.mlx_array_new_float(1.0);
            defer _ = mlx.mlx_array_free(one);
            var shifted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shifted);
            try mlx.check(mlx.mlx_add(&shifted, f32_a, one, self.s));
            try mlx.check(mlx.mlx_astype(&cur, shifted, .bfloat16, self.s));
        } else if (mlx.mlx_array_dtype(raw) == .bfloat16) {
            try mlx.check(mlx.mlx_array_set(&cur, raw));
        } else {
            try mlx.check(mlx.mlx_astype(&cur, raw, .bfloat16, self.s));
        }
        if (reshape_2d) |sh2| {
            var r = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(r);
            try mlx.check(mlx.mlx_reshape(&r, cur, &sh2, 2, self.s));
            _ = mlx.mlx_array_free(cur);
            cur = r;
        }
        try self.track(cur);
        return cur;
    }

    fn loadHc(self: *MtpReader, base: []const u8, with_inject: bool, c: *const cfg_mod.Config) !hc.HcWeights {
        var nb: [320]u8 = undefined;
        const delta = c.norm_convention == .delta;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(c.hc_count));
        const hc_sh = [2]c_int{ @intCast(c.hc_count), @intCast(c.hidden_size) };
        var out_owned = false;
        const norm_w = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.hc_norm.weight", .{base}), delta, hc_sh);
        errdefer if (!out_owned) {
            _ = mlx.mlx_array_free(norm_w);
        };
        // Keep HC down/up in BF16 (or HINT8) so bf16HcEligible / hint8HcEligible engage
        // 2-launch fused HC + deferred hcWriteOrDefer across hc_attn, hc_mlp, and mixer.
        var down = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_down", .{base}), inv_hc);
        errdefer if (!out_owned) down.deinit();
        var up = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.input_mix_weight_up", .{base}), null);
        errdefer if (!out_owned) up.deinit();
        const inject: ?LinearWeight = if (with_inject)
            try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.block_inject_weight", .{base}), inv_hc)
        else
            null;
        var out = hc.HcWeights{ .norm_w = norm_w, .down = down, .up = up, .inject = inject };
        out_owned = true;
        errdefer out.deinit();
        try hc.prepareUpJhs(&out, c.hc_count, c.hidden_size, self.s);
        try self.track(out.up_jhs_q);
        try self.track(out.up_jhs_s);
        return out;
    }

    fn loadExperts(self: *MtpReader, base: []const u8, c: *const cfg_mod.Config) !h8m.RoutedExperts {
        var nb: [320]u8 = undefined;
        const gu_w = try self.borrow(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.weight", .{base}));
        const gu = if (gu_w.ctx != null) gu_w else try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{base}));

        var dn_ok = false;
        errdefer if (!dn_ok) {
            _ = mlx.mlx_array_free(gu);
        };
        const dn_w = try self.borrow(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.weight", .{base}));
        const dn = if (dn_w.ctx != null) dn_w else try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{base}));
        dn_ok = true;

        if (mlx.mlx_array_dtype(gu) == .uint8) {
            errdefer _ = mlx.mlx_array_free(gu);
            errdefer _ = mlx.mlx_array_free(dn);
            const gu_m = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.mscales", .{base}));
            errdefer _ = mlx.mlx_array_free(gu_m);
            const gu_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(gu_s);
            const dn_m = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.mscales", .{base}));
            errdefer _ = mlx.mlx_array_free(dn_m);
            const dn_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(dn_s);

            const group_size = try h8m.validateHint4lExperts(gu, gu_m, gu_s, dn, dn_m, dn_s, c.num_experts, c.hidden_size, c.moe_intermediate_size);
            try self.track(gu);
            try self.track(gu_m);
            try self.track(gu_s);
            try self.track(dn);
            try self.track(dn_m);
            try self.track(dn_s);
            const routed = try h8m.hint4lRouted(gu, gu_m, gu_s, dn, dn_m, dn_s, group_size, self.s);
            if (routed.hint4l.one_exp) |ov| {
                try self.track(ov.gu_v);
                try self.track(ov.gum_v);
                try self.track(ov.gus_v);
                try self.track(ov.dn_v);
                try self.track(ov.dnm_v);
                try self.track(ov.dns_v);
            }
            self.hint4l_moes += 1;
            return routed;
        }

        if (mlx.mlx_array_dtype(gu) == .int8) {
            errdefer _ = mlx.mlx_array_free(gu);
            errdefer _ = mlx.mlx_array_free(dn);
            const gu_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(gu_s);
            const dn_s = try self.need(try std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj.scales", .{base}));
            errdefer _ = mlx.mlx_array_free(dn_s);

            const gsh = mlx.getShape(gu);
            const dsh = mlx.getShape(dn);
            if (gsh.len != 3 or dsh.len != 3) return error.InvalidMoeShape;
            if (gsh[0] != @as(c_int, @intCast(c.num_experts)) or dsh[0] != gsh[0]) return error.InvalidMoeShape;

            try self.track(gu);
            try self.track(gu_s);
            try self.track(dn);
            try self.track(dn_s);
            const routed = try h8m.hint8Routed(gu, gu_s, dn, dn_s, self.s);
            if (routed.hint8.one_exp) |ov| {
                try self.track(ov.gu_v);
                try self.track(ov.gus_v);
                try self.track(ov.dn_v);
                try self.track(ov.dns_v);
            }
            self.hint8_moes += 1;
            return routed;
        }

        if (mtpQ4Enabled() and @rem(c.hidden_size, 64) == 0 and @rem(c.moe_intermediate_size, 64) == 0) {
            defer _ = mlx.mlx_array_free(gu);
            defer _ = mlx.mlx_array_free(dn);
            var gu_bf = try cmm.cloneArr(gu);
            defer _ = mlx.mlx_array_free(gu_bf);
            if (mlx.mlx_array_dtype(gu_bf) != .bfloat16) {
                var bf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&bf, gu_bf, .bfloat16, self.s));
                _ = mlx.mlx_array_free(gu_bf);
                gu_bf = bf;
            }
            var dn_bf = try cmm.cloneArr(dn);
            defer _ = mlx.mlx_array_free(dn_bf);
            if (mlx.mlx_array_dtype(dn_bf) != .bfloat16) {
                var bf = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&bf, dn_bf, .bfloat16, self.s));
                _ = mlx.mlx_array_free(dn_bf);
                dn_bf = bf;
            }

            const q_gs = mlx.mlx_optional_int.some(64);
            const q_bits = mlx.mlx_optional_int.some(4);

            var gu_tr = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(gu_tr);
            try mlx.check(mlx.mlx_quantize(&gu_tr, gu_bf, q_gs, q_bits, "affine", .{ .ctx = null }, self.s));
            if (mlx.mlx_vector_array_size(gu_tr) != 3) return error.UnexpectedQuantizeOutput;
            var q4_gu_w = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_gu_w);
            var q4_gu_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_gu_s);
            var q4_gu_b = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_gu_b);
            try mlx.check(mlx.mlx_vector_array_get(&q4_gu_w, gu_tr, 0));
            try mlx.check(mlx.mlx_vector_array_get(&q4_gu_s, gu_tr, 1));
            try mlx.check(mlx.mlx_vector_array_get(&q4_gu_b, gu_tr, 2));

            var dn_tr = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(dn_tr);
            try mlx.check(mlx.mlx_quantize(&dn_tr, dn_bf, q_gs, q_bits, "affine", .{ .ctx = null }, self.s));
            if (mlx.mlx_vector_array_size(dn_tr) != 3) return error.UnexpectedQuantizeOutput;
            var q4_dn_w = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_dn_w);
            var q4_dn_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_dn_s);
            var q4_dn_b = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(q4_dn_b);
            try mlx.check(mlx.mlx_vector_array_get(&q4_dn_w, dn_tr, 0));
            try mlx.check(mlx.mlx_vector_array_get(&q4_dn_s, dn_tr, 1));
            try mlx.check(mlx.mlx_vector_array_get(&q4_dn_b, dn_tr, 2));

            try self.track(q4_gu_w);
            try self.track(q4_gu_s);
            try self.track(q4_gu_b);
            try self.track(q4_dn_w);
            try self.track(q4_dn_s);
            try self.track(q4_dn_b);
            self.q4_moes += 1;
            return .{ .q4 = .{
                .gate_up_w = q4_gu_w,
                .gate_up_s = q4_gu_s,
                .gate_up_b = q4_gu_b,
                .down_w = q4_dn_w,
                .down_s = q4_dn_s,
                .down_b = q4_dn_b,
                .bits = 4,
                .group_size = 64,
            } };
        }

        defer _ = mlx.mlx_array_free(gu);
        defer _ = mlx.mlx_array_free(dn);
        var gu_nk = mlx.mlx_array_new();
        errdefer cmm.freeArr(&gu_nk);
        try mlx.check(mlx.mlx_contiguous(&gu_nk, gu, false, self.s));
        var dn_nk = mlx.mlx_array_new();
        errdefer cmm.freeArr(&dn_nk);
        try mlx.check(mlx.mlx_contiguous(&dn_nk, dn, false, self.s));
        try self.track(gu_nk);
        try self.track(dn_nk);
        self.bf16_moes += 1;
        return .{ .bf16 = .{
            .gate_up_nk = blk_g: {
                const tmp = gu_nk;
                gu_nk = .{ .ctx = null };
                break :blk_g tmp;
            },
            .down_nk = blk_d: {
                const tmp = dn_nk;
                dn_nk = .{ .ctx = null };
                break :blk_d tmp;
            },
        } };
    }

    fn loadMoe(self: *MtpReader, base: []const u8, c: *const cfg_mod.Config) !h8m.MoeWeights {
        var nb: [320]u8 = undefined;
        var router = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.gate", .{base}), null);
        errdefer router.deinit();
        var routed = try self.loadExperts(base, c);
        errdefer routed.deinit();
        var sg = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj", .{base}), null, true);
        errdefer sg.deinit();
        var su = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj", .{base}), null, true);
        errdefer su.deinit();
        var sd = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj", .{base}), null, true);
        errdefer sd.deinit();
        var seg = try self.loadLinear(try std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate", .{base}), null);
        errdefer seg.deinit();
        var shared_gate_up: ?LinearWeight = h8l.joinWeights(self.allocator, &[_]LinearWeight{ sg, su }, self.s) catch null;
        errdefer if (shared_gate_up) |*sgu| sgu.deinit();
        if (shared_gate_up) |*sgu| try self.trackLinear(sgu);
        return .{
            .router = router,
            .routed = routed,
            .shared_gate = sg,
            .shared_up = su,
            .shared_gate_up = shared_gate_up,
            .shared_down = sd,
            .shared_expert_gate = seg,
        };
    }

    fn loadFullAttn(self: *MtpReader, base: []const u8, c: *const cfg_mod.Config) !attn.FullAttnWeights {
        var nb: [320]u8 = undefined;
        const delta = c.norm_convention == .delta;
        var q = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj", .{base}), null, true);
        errdefer q.deinit();
        var k = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj", .{base}), null, true);
        errdefer k.deinit();
        var v = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj", .{base}), null, true);
        errdefer v.deinit();
        var o = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj", .{base}), null, true);
        errdefer o.deinit();
        const qn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(qn);
        const kn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(kn);
        var iqk = try self.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj", .{base}), null, true);
        errdefer iqk.deinit();
        const iqn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(iqn);
        const ikn = try self.loadNorm(try std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{base}), delta, null);
        errdefer _ = mlx.mlx_array_free(ikn);
        var joined_qkvi: ?LinearWeight = h8l.joinWeights(self.allocator, &[_]LinearWeight{ q, k, v, iqk }, self.s) catch null;
        errdefer if (joined_qkvi) |*jq| jq.deinit();
        if (joined_qkvi) |*jq| try self.trackLinear(jq);
        var joined_kvi: ?LinearWeight = h8l.joinWeights(self.allocator, &[_]LinearWeight{ k, v, iqk }, self.s) catch null;
        errdefer if (joined_kvi) |*jk| jk.deinit();
        if (joined_kvi) |*jk| try self.trackLinear(jk);
        return .{
            .q_proj = q,
            .k_proj = k,
            .v_proj = v,
            .o_proj = o,
            .q_norm = qn,
            .k_norm = kn,
            .idx_qk = iqk,
            .idx_q_norm = iqn,
            .idx_k_norm = ikn,
            .joined_qkvi = joined_qkvi,
            .joined_kvi = joined_kvi,
        };
    }
};

pub fn probeMtpPrefix(src: *const kit.abi.quant.Source) ?[]const u8 {
    for ([_][]const u8{ "mtp", "language_model.mtp", "model.language_model.mtp" }) |pfx| {
        var nb: [128]u8 = undefined;
        const key = std.fmt.bufPrint(&nb, "{s}.fc_hidden.weight", .{pfx}) catch continue;
        if (src.tensor(key).ctx != null) return pfx;
    }
    return null;
}

fn linearInCols(lw: *const LinearWeight) u32 {
    return switch (lw.*) {
        .hint8 => |hw| hw.cols,
        .bf16 => |wt| @intCast(mlx.getShape(wt)[0]),
        .q4 => |qw| qw.cols,
    };
}

/// Auto-detect `"mtp."`, `"language_model.mtp."`, or `"model.language_model.mtp."` and load MTP weights.
/// Returns `null` cleanly if no MTP head weights exist in `src`.
pub fn loadMtpWeights(allocator: std.mem.Allocator, config: *const cfg_mod.Config, src: *const kit.abi.quant.Source, s: Stream) !?MtpWeights {
    const pfx = probeMtpPrefix(src) orelse return null;
    var eval_list: std.ArrayList(Array) = .empty;
    defer eval_list.deinit(allocator);

    var r: MtpReader = .{ .src = src, .s = s, .eval_list = &eval_list, .allocator = allocator };
    var nb: [320]u8 = undefined;
    const delta = config.norm_convention == .delta;

    const pne = try r.loadNorm(try std.fmt.bufPrint(&nb, "{s}.pre_fc_norm_embedding.weight", .{pfx}), delta, null);
    errdefer cmm.freeArr(@constCast(&pne));
    const pnh = try r.loadNorm(try std.fmt.bufPrint(&nb, "{s}.pre_fc_norm_hidden.weight", .{pfx}), delta, null);
    errdefer cmm.freeArr(@constCast(&pnh));

    var fe = try r.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.fc_embedding", .{pfx}), null, true);
    errdefer fe.deinit();
    var fh = try r.loadLinearOptQ4(try std.fmt.bufPrint(&nb, "{s}.fc_hidden", .{pfx}), null, true);
    errdefer fh.deinit();

    const fh_cols = linearInCols(&fh);
    const fc_hid_flat: bool = if (fh_cols == config.hidden_size)
        false
    else if (fh_cols == config.hc_count * config.hidden_size)
        true
    else
        return error.InvalidMtpShape;

    const layer_base = try std.fmt.bufPrint(&nb, "{s}.layers.0", .{pfx});
    var lb: [320]u8 = undefined;
    var hc_attn = try r.loadHc(try std.fmt.bufPrint(&lb, "{s}.attn_hyper_connection", .{layer_base}), true, config);
    errdefer hc_attn.deinit();
    var sa = try r.loadFullAttn(layer_base, config);
    errdefer sa.deinit();
    var hc_mlp = try r.loadHc(try std.fmt.bufPrint(&lb, "{s}.mlp_hyper_connection", .{layer_base}), true, config);
    errdefer hc_mlp.deinit();
    var mw = try r.loadMoe(layer_base, config);
    errdefer mw.deinit();
    var mix = try r.loadHc(try std.fmt.bufPrint(&lb, "{s}.hyper_connection_mixer", .{pfx}), false, config);
    errdefer mix.deinit();

    if (mtpHint8ToQ4Enabled()) {
        try r.maybeBuildDecodeQ4(&fe);
        try r.maybeBuildDecodeQ4(&fh);
        if (sa.joined_qkvi) |*jq| try r.maybeBuildDecodeQ4(jq);
        if (sa.joined_kvi) |*jkvi| try r.maybeBuildDecodeQ4(jkvi);
        try r.maybeBuildDecodeQ4(&sa.o_proj);
        if (mw.shared_gate_up) |*sgu| try r.maybeBuildDecodeQ4(sgu);
        try r.maybeBuildDecodeQ4(&mw.shared_down);
    }

    if (eval_list.items.len > 0) {
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (eval_list.items) |arr| _ = mlx.mlx_vector_array_append_value(ev, arr);
        try mlx.check(mlx.mlx_eval(ev));
    }
    if (sa.joined_qkvi != null) {
        sa.q_proj.deinit();
        sa.k_proj.deinit();
        sa.v_proj.deinit();
        sa.idx_qk.deinit();
    }
    if (mw.shared_gate_up != null) {
        mw.shared_gate.deinit();
        mw.shared_up.deinit();
    }

    log.info("[qwen4_hint8] loaded MTP head ({s}.*, flat_fc={any}, Q4 linears={d}, BF16 linears={d}, HINT8 linears={d}, Q4 MoEs={d}, HINT8 MoEs={d}, HINT4L MoEs={d})\n", .{
        pfx,
        fc_hid_flat,
        r.q4_linears,
        r.bf16_linears,
        r.hint8_linears,
        r.q4_moes,
        r.hint8_moes,
        r.hint4l_moes,
    });

    return .{
        .prefix = pfx,
        .pre_norm_emb = pne,
        .pre_norm_hid = pnh,
        .fc_emb = fe,
        .fc_hid = fh,
        .fc_hid_flat = fc_hid_flat,
        .hc_attn = hc_attn,
        .self_attn = sa,
        .hc_mlp = hc_mlp,
        .moe = mw,
        .mixer = mix,
        .hint8_linears = r.hint8_linears,
        .bf16_linears = r.bf16_linears,
        .q4_linears = r.q4_linears,
        .hint8_moes = r.hint8_moes,
        .hint4l_moes = r.hint4l_moes,
        .q4_moes = r.q4_moes,
    };
}

// ── Per-slot head KV & QSA ring state ──

/// Standalone per-slot KV cache `[1, kv_h, cap, hd]` for the MTP head.
/// Kept separate from the engine's `f.caches[0]` because `serve.layout` exposes only the trunk's
/// `num_hidden_layers` entries (`0..39`) and `NativeDrafter`'s rows rule expects all trunk cache layers
/// to hold at least `p0 + committed` rows (whereas the MTP head lags trunk position by 1).
pub const HeadKvCache = struct {
    k_buf: Array = .{ .ctx = null },
    v_buf: Array = .{ .ctx = null },
    len: usize = 0,
    cap: usize = 0,

    pub fn reset(self: *HeadKvCache) void {
        cmm.freeArr(&self.k_buf);
        cmm.freeArr(&self.v_buf);
        self.len = 0;
        self.cap = 0;
    }

    pub fn deinit(self: *HeadKvCache) void {
        self.reset();
    }

    pub fn truncate(self: *HeadKvCache, keep: usize) void {
        if (keep < self.len) self.len = keep;
    }

    fn ensureCap(self: *HeadKvCache, batch: c_int, kv_h: c_int, need: usize, hd: c_int, dt: mlx.mlx_dtype, s: Stream) !void {
        if (need <= self.cap) return;
        var new_cap: usize = if (self.cap == 0) 64 else self.cap;
        while (new_cap < need) {
            new_cap = if (new_cap < 2048) new_cap * 2 else new_cap + 2048;
        }
        const buf_shape = [_]c_int{ batch, kv_h, @intCast(new_cap), hd };
        var next_k = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next_k);
        try mlx.check(mlx.mlx_zeros(&next_k, &buf_shape, 4, dt, s));
        var next_v = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(next_v);
        try mlx.check(mlx.mlx_zeros(&next_v, &buf_shape, 4, dt, s));

        if (self.len > 0) {
            const len_c: c_int = @intCast(self.len);
            const start0 = [_]c_int{ 0, 0, 0, 0 };
            const stop0 = [_]c_int{ batch, kv_h, len_c, hd };
            const st4 = [_]c_int{ 1, 1, 1, 1 };

            var old_k = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_k);
            try mlx.check(mlx.mlx_slice(&old_k, self.k_buf, &start0, 4, &stop0, 4, &st4, 4, s));
            {
                var next_k2 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(next_k2);
                try mlx.check(mlx.mlx_slice_update(&next_k2, next_k, old_k, &start0, 4, &stop0, 4, &st4, 4, s));
                _ = mlx.mlx_array_free(next_k);
                next_k = next_k2;
            }

            var old_v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old_v);
            try mlx.check(mlx.mlx_slice(&old_v, self.v_buf, &start0, 4, &stop0, 4, &st4, 4, s));
            {
                var next_v2 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(next_v2);
                try mlx.check(mlx.mlx_slice_update(&next_v2, next_v, old_v, &start0, 4, &stop0, 4, &st4, 4, s));
                _ = mlx.mlx_array_free(next_v);
                next_v = next_v2;
            }
        }
        cmm.freeArr(&self.k_buf);
        cmm.freeArr(&self.v_buf);
        self.k_buf = next_k;
        self.v_buf = next_v;
        self.cap = new_cap;
    }

    pub fn view(self: *const HeadKvCache, s: Stream) !struct { k: Array, v: Array } {
        if (self.len == 0 or self.k_buf.ctx == null) {
            return .{ .k = .{ .ctx = null }, .v = .{ .ctx = null } };
        }
        const sh = mlx.getShape(self.k_buf);
        const start_v = [_]c_int{ 0, 0, 0, 0 };
        const stop_v = [_]c_int{ sh[0], sh[1], @intCast(self.len), sh[3] };
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        var k_view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_view);
        try mlx.check(mlx.mlx_slice(&k_view, self.k_buf, &start_v, 4, &stop_v, 4, &st4, 4, s));
        var v_view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_view);
        try mlx.check(mlx.mlx_slice(&v_view, self.v_buf, &start_v, 4, &stop_v, 4, &st4, 4, s));
        return .{ .k = k_view, .v = v_view };
    }

    /// Commit `k_new/v_new` without returning alias views (caller schedules `evalAsyncSlice`).
    pub fn appendCommitNoEval(self: *HeadKvCache, k_new: Array, v_new: Array, s: Stream) !void {
        const sh = mlx.getShape(k_new);
        const batch: c_int = sh[0];
        const kv_h: c_int = sh[1];
        const add: usize = @intCast(sh[2]);
        const hd: c_int = sh[3];
        const dt = mlx.mlx_array_dtype(k_new);
        const need = self.len + add;
        try self.ensureCap(batch, kv_h, need, hd, dt, s);

        const start_u = [_]c_int{ 0, 0, @intCast(self.len), 0 };
        const stop_u = [_]c_int{ batch, kv_h, @intCast(need), hd };
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        {
            var upd_k = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(upd_k);
            try mlx.check(mlx.mlx_slice_update(&upd_k, self.k_buf, k_new, &start_u, 4, &stop_u, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(self.k_buf);
            self.k_buf = upd_k;
        }

        {
            var upd_v = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(upd_v);
            try mlx.check(mlx.mlx_slice_update(&upd_v, self.v_buf, v_new, &start_u, 4, &stop_u, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(self.v_buf);
            self.v_buf = upd_v;
        }

        self.len = need;
    }

    /// Commit `k_new/v_new` without returning alias views and async-eval `k_buf/v_buf` so
    /// refcount stays 1 for in-place `mlx_slice_update` donation on subsequent rounds.
    pub fn appendCommit(self: *HeadKvCache, k_new: Array, v_new: Array, s: Stream) !void {
        try self.appendCommitNoEval(k_new, v_new, s);
        evalAsyncSlice(&.{ self.k_buf, self.v_buf });
    }

    pub fn append(self: *HeadKvCache, k_new: Array, v_new: Array, s: Stream) !struct { k: Array, v: Array } {
        const sh = mlx.getShape(k_new);
        const batch: c_int = sh[0];
        const kv_h: c_int = sh[1];
        const add: usize = @intCast(sh[2]);
        const hd: c_int = sh[3];
        const dt = mlx.mlx_array_dtype(k_new);
        const need = self.len + add;
        try self.ensureCap(batch, kv_h, need, hd, dt, s);

        const start_u = [_]c_int{ 0, 0, @intCast(self.len), 0 };
        const stop_u = [_]c_int{ batch, kv_h, @intCast(need), hd };
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        {
            var upd_k = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(upd_k);
            try mlx.check(mlx.mlx_slice_update(&upd_k, self.k_buf, k_new, &start_u, 4, &stop_u, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(self.k_buf);
            self.k_buf = upd_k;
        }

        {
            var upd_v = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(upd_v);
            try mlx.check(mlx.mlx_slice_update(&upd_v, self.v_buf, v_new, &start_u, 4, &stop_u, 4, &st4, 4, s));
            _ = mlx.mlx_array_free(self.v_buf);
            self.v_buf = upd_v;
        }

        self.len = need;
        const kv_v = try self.view(s);
        return .{ .k = kv_v.k, .v = kv_v.v };
    }
};

pub fn captureQsaSnapshot(layer: u32, ql: *const attn.QsaSlotLayer) !QsaSnapshot {
    if (ql.pending_k_len > 0) return error.QsaPendingNotFlushed;
    const pooled_snap = if (ql.pooled_buf.ctx != null and ql.pooled_len > 0) blk: {
        const gs = mlx.gpuStream();
        const pv = try ql.pooledView(gs);
        defer _ = mlx.mlx_array_free(pv);
        var own = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_contiguous(&own, pv, true, gs));
        break :blk own;
    } else if (ql.pooled.ctx != null) try cmm.cloneArr(ql.pooled) else @as(Array, .{ .ctx = null });
    errdefer if (pooled_snap.ctx != null) {
        _ = mlx.mlx_array_free(pooled_snap);
    };
    const tail_snap = if (ql.raw_tail.ctx != null) try cmm.cloneArr(ql.raw_tail) else @as(Array, .{ .ctx = null });
    errdefer if (tail_snap.ctx != null) {
        _ = mlx.mlx_array_free(tail_snap);
    };
    const prev_snap = if (ql.prev_block_raw.ctx != null) try cmm.cloneArr(ql.prev_block_raw) else @as(Array, .{ .ctx = null });
    return .{
        .layer = layer,
        .raw_tail = tail_snap,
        .prev_block_raw = prev_snap,
        .pooled = pooled_snap,
        .hist_len = ql.hist_len,
    };
}

pub fn restoreQsaSnapshot(ql: *attn.QsaSlotLayer, snap: *const QsaSnapshot) !void {
    // Clone before touching the live state, so a failed restore leaves it intact. All derived
    // pooled/quantized buffers and pending keys are discarded; prev_block_raw belongs to the snapshot.
    var restored: attn.QsaSlotLayer = .{};
    errdefer restored.deinit();
    restored.raw_tail = if (snap.raw_tail.ctx != null) try cmm.cloneArr(snap.raw_tail) else .{ .ctx = null };
    restored.pooled = if (snap.pooled.ctx != null) try cmm.cloneArr(snap.pooled) else .{ .ctx = null };
    restored.prev_block_raw = if (snap.prev_block_raw.ctx != null) try cmm.cloneArr(snap.prev_block_raw) else .{ .ctx = null };
    restored.hist_len = snap.hist_len;
    ql.deinit();
    ql.* = restored;
}

/// Snapshot-backed head QSA state (restores pooled keys, raw tail, and the previous raw block on rollback).
pub const HeadQsaState = struct {
    layer: attn.QsaSlotLayer = .{},

    pub fn deinit(self: *HeadQsaState) void {
        self.layer.deinit();
    }

    pub fn snapshot(self: *const HeadQsaState) !QsaSnapshot {
        return captureQsaSnapshot(0, &self.layer);
    }

    pub fn restoreSnapshot(self: *HeadQsaState, snap: *const QsaSnapshot) !void {
        return restoreQsaSnapshot(&self.layer, snap);
    }
};

// ── Read-only verify capture & shared tree helpers ──

pub const QsaSnapshot = struct {
    layer: u32,
    raw_tail: Array = .{ .ctx = null },
    prev_block_raw: Array = .{ .ctx = null },
    pooled: Array = .{ .ctx = null },
    hist_len: c_int = 0,

    pub fn deinit(self: *QsaSnapshot) void {
        cmm.freeArr(&self.raw_tail);
        cmm.freeArr(&self.prev_block_raw);
        cmm.freeArr(&self.pooled);
        self.hist_len = 0;
    }
};

pub const max_verify_lin: usize = 48;
pub const max_verify_full: usize = 16;

pub const VerifyCapture = struct {
    n_lin: usize,
    n_full: usize,
    gdn_conv_inputs: [max_verify_lin]Array, // indexed by linear layer ordinal, [1, 3 + W, conv_dim]
    gdn_preworks: [max_verify_lin]gdn_dec.Prework, // indexed by linear layer ordinal, { k, v, gb }
    gdn_ssm_zeros: [max_verify_lin]Array, // indexed by linear layer ordinal (populated only if cache had no initial ssm state)
    gdn_fb_ssms: [max_verify_lin]Array, // CPU fallback only: [W, 1, hv, dv, dk]
    gdn_fb_convs: [max_verify_lin]Array, // CPU fallback only: [W, 1, nkeep, conv_dim]
    gdn_final_ssms: [max_verify_lin]Array, // linear fast-commit only: [1, hv, dv, dk]
    gdn_final_convs: [max_verify_lin]Array, // linear fast-commit only: [1, 3, conv_dim]
    gdn_root_ssms: [max_verify_lin]Array, // linear root-only fast-commit: [B, hv, dv, dk]
    qsa_raw_ks: [max_verify_full]Array, // indexed by full layer ordinal, [1, W, idx_hd]
    kv_ks: [max_verify_full]Array, // indexed by full layer ordinal, [1, hkv, W, hd]
    kv_vs: [max_verify_full]Array, // indexed by full layer ordinal, [1, hkv, W, hd]
    ple_conv_cat: Array = .{ .ctx = null }, // [1, state_len + W, hc * hidden]
    ple_batch_prev: Array = .{ .ctx = null }, // persistent PLE: [cap, state_len, ch] (on lane 0)
    ple_batch_gvn: Array = .{ .ctx = null }, // persistent PLE: [B, W, ch] (on lane 0)
    dflash2_caps: [dflash2_mod.max_target_layers]Array,
    dflash2_cap_n: usize,
    dflash2_batch_beg: c_int = -1,
    dflash2_batch_end: c_int = -1,
    gdn_batch_lane: c_int = -1,
    gdn_no_root: bool = false,
    gdn_persist_cap: c_int = 0,
    gdn_persist_gen: u64 = 0,
    gdn_persist_row: i32 = -1,
    ple_persist_cap: c_int = 0,
    ple_persist_gen: u64 = 0,
    ple_persist_row: i32 = -1,
    ple_batch_lane: i32 = -1,
    verify_repacked: bool = false,
    qsa_batch_beg: c_int = -1,
    qsa_batch_end: c_int = -1,
    qsa_batch_mask: u16 = 0,

    pub fn init(alloc: std.mem.Allocator, n_lin: usize, n_full: usize) !VerifyCapture {
        _ = alloc;
        var cap: VerifyCapture = undefined;
        try cap.initInPlace(n_lin, n_full);
        return cap;
    }

    pub fn initInPlace(self: *VerifyCapture, n_lin: usize, n_full: usize) !void {
        if (n_lin > max_verify_lin or n_full > max_verify_full) return error.OutOfMemory;
        self.n_lin = n_lin;
        self.n_full = n_full;
        @memset(self.gdn_conv_inputs[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_preworks[0..n_lin], .{});
        @memset(self.gdn_ssm_zeros[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_fb_ssms[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_fb_convs[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_final_ssms[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_final_convs[0..n_lin], .{ .ctx = null });
        @memset(self.gdn_root_ssms[0..n_lin], .{ .ctx = null });
        @memset(self.qsa_raw_ks[0..n_full], .{ .ctx = null });
        @memset(self.kv_ks[0..n_full], .{ .ctx = null });
        @memset(self.kv_vs[0..n_full], .{ .ctx = null });
        self.ple_conv_cat = .{ .ctx = null };
        self.ple_batch_prev = .{ .ctx = null };
        self.ple_batch_gvn = .{ .ctx = null };
        @memset(&self.dflash2_caps, .{ .ctx = null });
        self.dflash2_cap_n = 0;
        self.dflash2_batch_beg = -1;
        self.dflash2_batch_end = -1;
        self.gdn_batch_lane = -1;
        self.gdn_no_root = false;
        self.gdn_persist_cap = 0;
        self.gdn_persist_gen = 0;
        self.gdn_persist_row = -1;
        self.ple_persist_cap = 0;
        self.ple_persist_gen = 0;
        self.ple_persist_row = -1;
        self.ple_batch_lane = -1;
        self.verify_repacked = false;
        self.qsa_batch_beg = -1;
        self.qsa_batch_end = -1;
        self.qsa_batch_mask = 0;
    }

    pub fn deinit(self: *VerifyCapture) void {
        for (self.gdn_conv_inputs[0..self.n_lin]) |*ci| cmm.freeArr(ci);
        for (self.gdn_preworks[0..self.n_lin]) |*pw| {
            cmm.freeArr(&pw.k);
            cmm.freeArr(&pw.v);
            cmm.freeArr(&pw.gb);
        }
        for (self.gdn_ssm_zeros[0..self.n_lin]) |*sz| cmm.freeArr(sz);
        for (self.gdn_fb_ssms[0..self.n_lin]) |*fs| cmm.freeArr(fs);
        for (self.gdn_fb_convs[0..self.n_lin]) |*fc| cmm.freeArr(fc);
        for (self.gdn_final_ssms[0..self.n_lin]) |*fs| cmm.freeArr(fs);
        for (self.gdn_final_convs[0..self.n_lin]) |*fc| cmm.freeArr(fc);
        for (self.gdn_root_ssms[0..self.n_lin]) |*rs| cmm.freeArr(rs);
        for (self.qsa_raw_ks[0..self.n_full]) |*rk| cmm.freeArr(rk);
        for (self.kv_ks[0..self.n_full]) |*kk| cmm.freeArr(kk);
        for (self.kv_vs[0..self.n_full]) |*vv| cmm.freeArr(vv);
        cmm.freeArr(&self.ple_conv_cat);
        cmm.freeArr(&self.ple_batch_prev);
        cmm.freeArr(&self.ple_batch_gvn);
        for (&self.dflash2_caps) |*dc| cmm.freeArr(dc);
    }
};

fn isRowContiguous(arr: Array) bool {
    const ndim = mlx.mlx_array_ndim(arr);
    if (ndim == 0) return true;
    const st = mlx.mlx_array_strides(arr);
    if (ndim == 1) return st[0] == 1 or mlx.getShape(arr)[0] <= 1;
    const sh = mlx.getShape(arr);
    var expected: usize = 1;
    var i: usize = ndim;
    while (i > 0) {
        i -= 1;
        const dim: usize = @intCast(sh[i]);
        if (dim > 1 and st[i] != expected) return false;
        expected *= dim;
    }
    return true;
}

fn detachCopy(s: Stream, x: Array) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_copy(&out, x, s));
    return out;
}

fn evalAsyncSlice(arrs: []const Array) void {
    if (arrs.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(arrs.ptr, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    const rc = mlx.mlx_async_eval(vec);
    if (rc != 0) {
        log.warn("[qwen4_hint8] mlx_async_eval returned rc={d}\n", .{rc});
    }
}

fn isSequentialPrefix(indices: []const i32) bool {
    for (indices, 0..) |idx, i| {
        if (idx != @as(i32, @intCast(i))) return false;
    }
    return true;
}

/// Slice `[0..indices.len)` along `axis` when `indices` is `0,1,...,L-1`, otherwise gather via `mlx_take_axis`
/// using optional pre-uploaded `pre_idx_arr` for non-sequential indices.
fn gatherRowsAxisWithIdx(arr: Array, axis: c_int, indices: []const i32, pre_idx_arr: ?Array, s: Stream) !Array {
    const sh = mlx.getShape(arr);
    const ax: usize = @intCast(axis);
    if (isSequentialPrefix(indices)) {
        if (@as(c_int, @intCast(indices.len)) == sh[ax]) {
            return try cmm.cloneArr(arr);
        }
        var starts: [8]c_int = @splat(0);
        var ends: [8]c_int = @splat(0);
        const strides: [8]c_int = @splat(1);
        for (0..sh.len) |d| ends[d] = sh[d];
        ends[ax] = @intCast(indices.len);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, arr, &starts, sh.len, &ends, sh.len, &strides, sh.len, s));
        return out;
    }
    var owned_idx: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_idx);
    const idx_arr = if (pre_idx_arr) |pa| pa else blk_ix: {
        owned_idx = mlx.mlx_array_new_data(indices.ptr, &[_]c_int{@intCast(indices.len)}, 1, .int32);
        break :blk_ix owned_idx;
    };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_take_axis(&out, arr, idx_arr, axis, s));
    return out;
}

fn gatherRowsAxis(arr: Array, axis: c_int, indices: []const i32, s: Stream) !Array {
    return gatherRowsAxisWithIdx(arr, axis, indices, null, s);
}

pub const TopKCandidate = struct {
    tok: u32,
    lp: f32,
};

const TopKLazyArrays = struct {
    idx: Array = .{ .ctx = null },
    lps: Array = .{ .ctx = null },
};

/// Build lazy `[M, k]` `(top_idx, top_lps)` graphs from `logits [M, V]` without syncing to host.
fn topKLogProbsLazy(
    logits: Array,
    k: u32,
    suppress_mask: abi.Array,
    s: Stream,
) !TopKLazyArrays {
    const sh = mlx.getShape(logits);
    const m_rows: usize = @intCast(sh[0]);
    const vocab: c_int = sh[1];
    const k_c: c_int = @min(@as(c_int, @intCast(k)), vocab);

    const l_dt = mlx.mlx_array_dtype(logits);
    var masked = logits;
    var masked_owned = false;
    defer if (masked_owned) {
        _ = mlx.mlx_array_free(masked);
    };
    if (suppress_mask.ctx != null) {
        const mask_arr: Array = .{ .ctx = suppress_mask.ctx };
        const neg_inf = try cmm.scalarOf(-std.math.inf(f32), l_dt, s);
        defer _ = mlx.mlx_array_free(neg_inf);
        var m_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(m_out);
        try mlx.check(mlx.mlx_where(&m_out, mask_arr, neg_inf, logits, s));
        masked = m_out;
        masked_owned = true;
    }

    var lse = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lse);
    try mlx.check(mlx.mlx_logsumexp_axis(&lse, masked, -1, true, s));

    var lse32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lse32);
    if (mlx.mlx_array_dtype(lse) == .float32) {
        try mlx.check(mlx.mlx_array_set(&lse32, lse));
    } else {
        try mlx.check(mlx.mlx_astype(&lse32, lse, .float32, s));
    }

    var part = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(part);
    try mlx.check(mlx.mlx_argpartition_axis(&part, masked, vocab - k_c, -1, s));

    const st2 = [_]c_int{ 1, 1 };
    var top_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_sl);
    try mlx.check(mlx.mlx_slice(&top_sl, part, &[_]c_int{ 0, vocab - k_c }, 2, &[_]c_int{ @intCast(m_rows), vocab }, 2, &st2, 2, s));

    var top_idx = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_idx);
    try mlx.check(mlx.mlx_astype(&top_idx, top_sl, .int32, s));

    var top_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_vals);
    try mlx.check(mlx.mlx_take_along_axis(&top_vals, masked, top_idx, -1, s));

    var top_vals32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_vals32);
    if (mlx.mlx_array_dtype(top_vals) == .float32) {
        try mlx.check(mlx.mlx_array_set(&top_vals32, top_vals));
    } else {
        try mlx.check(mlx.mlx_astype(&top_vals32, top_vals, .float32, s));
    }

    var top_lps = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_lps);
    try mlx.check(mlx.mlx_subtract(&top_lps, top_vals32, lse32, s));
    return .{ .idx = top_idx, .lps = top_lps };
}

/// Extract sorted top-`k` `(tok, log_prob)` per row from `logits [M, V]`, syncing only `M * k` floats/ints.
pub fn topKLogProbs(
    logits: Array,
    k: u32,
    suppress_mask: abi.Array,
    out_buf: []TopKCandidate, // caller-owned `[M * k]`
    s: Stream,
) !void {
    const vocab: c_int = mlx.getShape(logits)[1];
    const k_c: c_int = @min(@as(c_int, @intCast(k)), vocab);
    const lazy = try topKLogProbsLazy(logits, k, suppress_mask, s);
    defer _ = mlx.mlx_array_free(lazy.idx);
    defer _ = mlx.mlx_array_free(lazy.lps);
    try extractTopKCandidates(lazy.idx, lazy.lps, @intCast(k_c), out_buf, s);
}

fn extractTopKCandidates(
    top_idx: Array,
    top_lps: Array,
    k: u32,
    out_buf: []TopKCandidate,
    s: Stream,
) !void {
    const sh = mlx.getShape(top_idx);
    const m_rows: usize = @intCast(sh[0]);
    const ku: usize = @intCast(k);
    std.debug.assert(sh.len == 2 and sh[1] >= @as(c_int, @intCast(k)) and out_buf.len >= m_rows * ku);

    // Ensure contiguous [M, k] buffers and evaluate in a single host sync.
    var idx_contig: Array = .{ .ctx = null };
    defer cmm.freeArr(&idx_contig);
    const idx_eval = if (isRowContiguous(top_idx)) top_idx else blk_ic: {
        idx_contig = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&idx_contig, top_idx, false, s));
        break :blk_ic idx_contig;
    };
    var lp_contig: Array = .{ .ctx = null };
    defer cmm.freeArr(&lp_contig);
    const lp_eval = if (isRowContiguous(top_lps)) top_lps else blk_lc: {
        lp_contig = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&lp_contig, top_lps, false, s));
        break :blk_lc lp_contig;
    };

    const ev_arrs = [_]Array{ idx_eval, lp_eval };
    const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
    defer _ = mlx.mlx_vector_array_free(ev_vec);
    try mlx.check(mlx.mlx_eval(ev_vec));

    const idx_ptr = mlx.mlx_array_data_int32(idx_eval) orelse return error.MtpDraftUnreadable;
    const lp_ptr = mlx.mlx_array_data_float32(lp_eval) orelse return error.MtpDraftUnreadable;

    for (0..m_rows) |row| {
        const dst = out_buf[row * ku .. (row + 1) * ku];
        for (0..ku) |j| {
            const off = row * ku + j;
            dst[j] = .{ .tok = @intCast(idx_ptr[off]), .lp = lp_ptr[off] };
        }
        std.mem.sort(TopKCandidate, dst, {}, struct {
            fn lessThan(_: void, a: TopKCandidate, b: TopKCandidate) bool {
                if (a.lp != b.lp) return a.lp > b.lp;
                return a.tok < b.tok;
            }
        }.lessThan);
    }
}

/// Apply `mlx_fast_rope` per node on `[1, H, W, D]` using `depths[w]` (`0..max_depth`) relative to `offset`,
/// grouping contiguous nodes at the same depth so sibling nodes share identical RoPE angles.
fn ropeWithTreeDepths(
    x_4d: Array, // [1, H, W, D]
    rope_dims: c_int,
    rope_theta: f32,
    offset: c_int,
    depths: []const i32,
    max_depth: c_int,
    s: Stream,
) !Array {
    const sh = mlx.getShape(x_4d);
    const h = sh[1];
    const w = sh[2];
    const d = sh[3];
    const rope_base = mlx.mlx_optional_float{ .value = rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    // Fast path for consecutive linear chain: depths[i] == i.
    var is_lin = true;
    for (depths, 0..) |dp, i| {
        if (dp != @as(i32, @intCast(i))) {
            is_lin = false;
            break;
        }
    }
    if (is_lin) {
        var roped = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(roped);
        try mlx.check(mlx.mlx_fast_rope(&roped, x_4d, rope_dims, false, rope_base, 1.0, offset, none_freqs, s));
        return roped;
    }

    // Group rows by depth (BFS trees have contiguous depth spans, fallback handles general depth arrays).
    const wu: usize = @intCast(w);
    const md_u: usize = @intCast(@max(@as(c_int, 0), max_depth));
    var per_depth: [max_tree_nodes]Array = @splat(.{ .ctx = null });
    defer for (&per_depth) |*a| cmm.freeArr(a);
    var group_indices: [max_tree_nodes]i32 = undefined;
    var row_to_pos: [max_tree_nodes]c_int = undefined;

    var cur_g: usize = 0;
    var emitted: usize = 0;
    for (0..md_u + 1) |dep| {
        var cnt: usize = 0;
        for (0..wu) |i| {
            if (depths[i] == @as(i32, @intCast(dep))) {
                group_indices[cnt] = @intCast(i);
                row_to_pos[i] = @intCast(emitted + cnt);
                cnt += 1;
            }
        }
        if (cnt == 0) continue;
        emitted += cnt;
        const g_sub = try gatherRowsAxis(x_4d, 2, group_indices[0..cnt], s);
        defer _ = mlx.mlx_array_free(g_sub);
        // Transpose [1, H, cnt, D] -> [cnt, H, 1, D] so `seq=1` applies `offset + dep` uniformly to all `cnt` siblings.
        const perm_b = [_]c_int{ 2, 1, 0, 3 };
        var bt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bt);
        try mlx.check(mlx.mlx_transpose_axes(&bt, g_sub, &perm_b, 4, s));
        var brot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(brot);
        try mlx.check(mlx.mlx_fast_rope(&brot, bt, rope_dims, false, rope_base, 1.0, offset + @as(c_int, @intCast(dep)), none_freqs, s));
        var back = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(back);
        try mlx.check(mlx.mlx_transpose_axes(&back, brot, &perm_b, 4, s));
        per_depth[cur_g] = back;
        cur_g += 1;
        _ = d;
        _ = h;
    }

    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    if (cur_g == 1) {
        try mlx.check(mlx.mlx_array_set(&cat, per_depth[0]));
    } else {
        const cvec = mlx.mlx_vector_array_new_data(&per_depth, cur_g);
        defer _ = mlx.mlx_vector_array_free(cvec);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, cvec, 2, s));
    }
    var needs_reorder = false;
    for (0..wu) |i| {
        if (row_to_pos[i] != @as(i32, @intCast(i))) {
            needs_reorder = true;
            break;
        }
    }
    if (!needs_reorder) return cat;
    defer _ = mlx.mlx_array_free(cat);
    return try gatherRowsAxis(cat, 2, row_to_pos[0..wu], s);
}

fn rowAttnFitsTg(h: c_int, hkv: c_int, d: c_int) bool {
    return !(d >= 256 and @divExact(h, hkv) >= 8);
}

fn buildDenseTreeSdpaMask(
    p_base: c_int,
    w_win: c_int,
    anc_masks: []const u32,
    kv_tot: usize,
    q_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    const n_q: usize = anc_masks.len;
    const p_base_u: usize = @intCast(p_base);
    const w_u: usize = @intCast(w_win);
    std.debug.assert(p_base_u + w_u <= kv_tot);
    const total_mask_elems = n_q * kv_tot;

    if (q_dt == .bfloat16 or q_dt == .float16) {
        const neg_inf_u16: u16 = if (q_dt == .bfloat16) 0xFF80 else 0xFC00;
        var mask_u16: [max_tree_nodes * 1024]u16 = undefined;
        const heap_u16: ?[]u16 = if (total_mask_elems > mask_u16.len) try std.heap.c_allocator.alloc(u16, total_mask_elems) else null;
        defer if (heap_u16) |hm| std.heap.c_allocator.free(hm);
        const m_buf: []u16 = if (heap_u16) |hm| hm else mask_u16[0..total_mask_elems];

        for (0..n_q) |r| {
            const row = m_buf[r * kv_tot .. (r + 1) * kv_tot];
            @memset(row[0..p_base_u], 0);
            const mask_bits = anc_masks[r];
            for (0..w_u) |c_idx| {
                row[p_base_u + c_idx] = if (((mask_bits >> @intCast(c_idx)) & 1) != 0) 0 else neg_inf_u16;
            }
            if (p_base_u + w_u < kv_tot) @memset(row[p_base_u + w_u ..], neg_inf_u16);
        }
        return mlx.mlx_array_new_data(m_buf.ptr, &[_]c_int{ 1, 1, @intCast(n_q), @intCast(kv_tot) }, 4, q_dt);
    }

    var mask_f32: [max_tree_nodes * 1024]f32 = undefined;
    const heap_mask: ?[]f32 = if (total_mask_elems > mask_f32.len) try std.heap.c_allocator.alloc(f32, total_mask_elems) else null;
    defer if (heap_mask) |hm| std.heap.c_allocator.free(hm);
    const m_buf: []f32 = if (heap_mask) |hm| hm else mask_f32[0..total_mask_elems];

    const neg_inf = -std.math.inf(f32);
    for (0..n_q) |r| {
        const row = m_buf[r * kv_tot .. (r + 1) * kv_tot];
        @memset(row[0..p_base_u], 0.0);
        const mask_bits = anc_masks[r];
        for (0..w_u) |c_idx| {
            row[p_base_u + c_idx] = if (((mask_bits >> @intCast(c_idx)) & 1) != 0) 0.0 else neg_inf;
        }
        if (p_base_u + w_u < kv_tot) @memset(row[p_base_u + w_u ..], neg_inf);
    }

    const mask_f = mlx.mlx_array_new_data(m_buf.ptr, &[_]c_int{ 1, 1, @intCast(n_q), @intCast(kv_tot) }, 4, .float32);
    if (q_dt == .float32) return mask_f;
    defer _ = mlx.mlx_array_free(mask_f);
    var mask = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mask);
    try mlx.check(mlx.mlx_astype(&mask, mask_f, q_dt, s));
    return mask;
}

fn denseTreeSdpaWithMask(
    q_rope: Array, // [1, H, n_q, D]
    full_k: Array, // [1, Hkv, kv_tot, D]
    full_v: Array, // [1, Hkv, kv_tot, D]
    p_base: c_int,
    w_win: c_int,
    anc_masks: []const u32, // len == n_q
    attn_scale: f32,
    pre_mask_opt: ?Array,
    s: Stream,
) !Array {
    var owned_mask: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_mask);
    const mask = if (pre_mask_opt) |pm| pm else blk_m: {
        const kv_tot: usize = @intCast(mlx.getShape(full_k)[2]);
        owned_mask = try buildDenseTreeSdpaMask(p_base, w_win, anc_masks, kv_tot, mlx.mlx_array_dtype(q_rope), s);
        break :blk_m owned_mask;
    };

    var attn_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(attn_out);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "", mask, .{ .ctx = null }, false, s));
    return attn_out;
}

pub fn denseTreeSdpa(
    q_rope: Array, // [1, H, n_q, D]
    full_k: Array, // [1, Hkv, kv_tot, D]
    full_v: Array, // [1, Hkv, kv_tot, D]
    p_base: c_int,
    w_win: c_int,
    anc_masks: []const u32, // len == n_q
    attn_scale: f32,
    s: Stream,
) !Array {
    return denseTreeSdpaWithMask(q_rope, full_k, full_v, p_base, w_win, anc_masks, attn_scale, null, s);
}

// ── Per-slot MTP state & open verify state ──

pub const OpenRound = struct {
    p0: u64,
    tree: TreeSpec,
    verify_stream: Array, // [1, tree.len, hc * hidden]
    verify_cap: VerifyCapture,
    cache: abi.Handle,
    cache_ops: *const abi.CacheOps,
    draft_k0: Array = .{ .ctx = null },
    draft_v0: Array = .{ .ctx = null },
    draft_qsa_k0: Array = .{ .ctx = null },
    lazy_draft_ids: Array = .{ .ctx = null },
    draft_ns: u64 = 0,
    build_ns: u64 = 0,
    used_copy_drafts: bool = false,
    already_committed: bool = false,
    orig_tree_len: usize = 0,
    group_t0_ns: u64 = 0,
    group_target_w: u8 = 0,
    group_repacked: bool = false,
    /// This round drafted a DFlash2 tree; the drafter's `max_depth` and tree width it used.
    df2_tree_round: bool = false,
    df2_max_d: usize = 0,
    df2_tree_w: usize = 0,
    /// The ring holds this round's padded context rows (`draft_overlap.dispatch`): the commit advances it by the
    /// accepted count instead of appending.
    df2_padded: bool = false,

    pub fn effectiveTreeLen(self: *const OpenRound) usize {
        return if (self.orig_tree_len > 0 and self.orig_tree_len <= self.tree.len) self.orig_tree_len else self.tree.len;
    }

    pub fn deinit(self: *OpenRound) void {
        cmm.freeArr(&self.verify_stream);
        cmm.freeArr(&self.draft_k0);
        cmm.freeArr(&self.draft_v0);
        cmm.freeArr(&self.draft_qsa_k0);
        cmm.freeArr(&self.lazy_draft_ids);
        self.verify_cap.deinit();
    }
};

const ev_acc_init: [12]f32 = .{ 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20 };

const PendingObserve = struct {
    h_stream: Array = .{ .ctx = null },
    ids_arr: Array = .{ .ctx = null },
    offset: c_int = 0,
    seq_len: c_int = 0,
};

pub const MtpSlotState = struct {
    head_kv: HeadKvCache = .{},
    head_qsa: HeadQsaState = .{},
    head_seq_offset: usize = 0,
    head_pos_base: c_int = -1,
    last_stream: Array = .{ .ctx = null }, // [1, 1, hc * hidden]
    last_pos: u64 = 0,
    has_last_stream: bool = false,
    open_verify: ?OpenRound = null,
    ev_acc: [12]f32 = ev_acc_init,
    ev_cost_ms: [13]f32 = @splat(0.0),
    ev_cost_n: [13]u32 = @splat(0),
    ev_last_depth: u32 = 0,
    ev_rounds: u32 = 0,
    round_t0_ns: u64 = 0,
    round_draft_ns: u64 = 0,
    round_verify_end_ns: u64 = 0,
    pending_obs: [4]PendingObserve = @splat(.{}),
    pending_obs_len: u8 = 0,
    dflash2_state: ?dflash2_mod.Dflash2State = null,
    /// The next round's draft, queued behind this round's verify (`draft_overlap.zig`).
    pre_draft: ?draft_overlap.PreDraft = null,

    pub fn ensureDflash2(self: *MtpSlotState, allocator: std.mem.Allocator, dw: *const dflash2_mod.Dflash2Weights) !*dflash2_mod.Dflash2State {
        if (self.dflash2_state == null) {
            self.dflash2_state = try dflash2_mod.Dflash2State.init(allocator, dw);
        }
        return &self.dflash2_state.?;
    }

    pub fn clearPendingObserve(self: *MtpSlotState) void {
        const n: usize = self.pending_obs_len;
        for (0..n) |pi| {
            cmm.freeArr(&self.pending_obs[pi].h_stream);
            cmm.freeArr(&self.pending_obs[pi].ids_arr);
        }
        self.pending_obs = @splat(.{});
        self.pending_obs_len = 0;
    }

    pub fn clearOpenVerify(self: *MtpSlotState) void {
        if (self.open_verify) |*ov| {
            ov.deinit();
            self.open_verify = null;
        }
    }

    pub fn reset(self: *MtpSlotState) void {
        clearLazyGdnCommitForMtpSlot(@intFromPtr(self));
        self.clearPendingObserve();
        self.clearOpenVerify();
        self.head_kv.reset();
        self.head_qsa.deinit();
        self.head_seq_offset = 0;
        self.head_pos_base = -1;
        cmm.freeArr(&self.last_stream);
        self.last_pos = 0;
        self.has_last_stream = false;
        self.ev_acc = ev_acc_init;
        self.ev_cost_ms = @splat(0.0);
        self.ev_cost_n = @splat(0);
        self.ev_last_depth = 0;
        self.ev_rounds = 0;
        self.round_t0_ns = 0;
        self.round_draft_ns = 0;
        self.round_verify_end_ns = 0;
        draft_overlap.drop(&self.pre_draft);
        if (self.dflash2_state) |*ds| ds.reset();
    }

    pub fn deinit(self: *MtpSlotState) void {
        self.reset();
        if (self.dflash2_state) |*ds| {
            ds.deinit();
            self.dflash2_state = null;
        }
    }

    pub fn restoreHead(self: *MtpSlotState, keep: usize, qsa_snap: *const QsaSnapshot) !void {
        if (keep == 0) {
            self.head_qsa.deinit();
        } else {
            try self.head_qsa.restoreSnapshot(qsa_snap);
        }
        self.head_kv.truncate(keep);
        self.head_seq_offset = keep;
        if (keep == 0) self.head_pos_base = -1;
    }
};

// ── Shared MLX attention / QSA / GDN verify helpers ──

fn concatList(parts: []const Array, axis: c_int, s: Stream) !Array {
    if (parts.len == 1) return try cmm.cloneArr(parts[0]);
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

fn concatSeq(a: Array, b: Array, axis: c_int, s: Stream) !Array {
    if (a.ctx == null) return try cmm.cloneArr(b);
    return concatList(&[_]Array{ a, b }, axis, s);
}

fn ropePooledBlocks(
    pn: Array, // [1, n_new, idx_hd]
    rope_dims: c_int,
    rope_theta: f32,
    pos_base: c_int,
    nb_cached: c_int,
    ratio: c_int,
    s: Stream,
) !Array {
    if (rope_dims <= 0) return try cmm.cloneArr(pn);
    const sh = mlx.getShape(pn);
    const batch = sh[0];
    const n_new = sh[1];
    const idx_hd = sh[2];
    const none_freqs = mlx.mlx_array{ .ctx = null };
    const rope_base = mlx.mlx_optional_float{ .value = rope_theta, .has_value = true };

    if (pos_base == 0) {
        var pn4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pn4);
        try mlx.check(mlx.mlx_expand_dims(&pn4, pn, 1, s));
        var roped4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(roped4);
        try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, @floatFromInt(ratio), nb_cached, none_freqs, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, roped4, &[_]c_int{ batch, n_new, idx_hd }, 3, s));
        return out;
    }

    if (n_new == 1) {
        var pn4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pn4);
        try mlx.check(mlx.mlx_expand_dims(&pn4, pn, 1, s));
        var roped4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(roped4);
        const abs_blk = pos_base + nb_cached * ratio;
        try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, 1.0, abs_blk, none_freqs, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, roped4, &[_]c_int{ batch, 1, idx_hd }, 3, s));
        return out;
    }

    // Exact non-traditional split-half partial RoPE in f32 at positions `pos_base + (nb_cached + i) * ratio`,
    // matching standard RoPE on `[0..rope_dims)` and leaving `[rope_dims..idx_hd)` unchanged.
    const half = @divExact(rope_dims, 2);
    const half_u: usize = @intCast(half);
    const rope_inv_cache = struct {
        var mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
        var dims: c_int = 0;
        var theta: f32 = 0.0;
        var arr: Array = .{ .ctx = null };
    };
    var owned_inv: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_inv);
    const inv_arr: Array = blk_inv: {
        if (half_u <= 256) {
            _ = std.c.pthread_mutex_lock(&rope_inv_cache.mu);
            defer _ = std.c.pthread_mutex_unlock(&rope_inv_cache.mu);
            if (rope_inv_cache.arr.ctx != null and rope_inv_cache.dims == rope_dims and rope_inv_cache.theta == rope_theta) {
                break :blk_inv rope_inv_cache.arr;
            }
            if (rope_inv_cache.arr.ctx == null) {
                var stack_inv: [256]f32 = undefined;
                const dims_f64: f64 = @floatFromInt(rope_dims);
                const theta_f64: f64 = rope_theta;
                for (0..half_u) |j| {
                    stack_inv[j] = @floatCast(1.0 / std.math.pow(f64, theta_f64, @as(f64, @floatFromInt(2 * j)) / dims_f64));
                }
                rope_inv_cache.dims = rope_dims;
                rope_inv_cache.theta = rope_theta;
                rope_inv_cache.arr = mlx.mlx_array_new_data(&stack_inv, &[_]c_int{ 1, 1, half }, 3, .float32);
                break :blk_inv rope_inv_cache.arr;
            }
        }
        var stack_inv: [256]f32 = undefined;
        const heap_inv: ?[]f32 = if (half_u > stack_inv.len) try std.heap.c_allocator.alloc(f32, half_u) else null;
        defer if (heap_inv) |buf| std.heap.c_allocator.free(buf);
        const inv_slice: []f32 = if (heap_inv) |buf| buf else stack_inv[0..half_u];
        const dims_f64: f64 = @floatFromInt(rope_dims);
        const theta_f64: f64 = rope_theta;
        for (0..half_u) |j| {
            inv_slice[j] = @floatCast(1.0 / std.math.pow(f64, theta_f64, @as(f64, @floatFromInt(2 * j)) / dims_f64));
        }
        owned_inv = mlx.mlx_array_new_data(inv_slice.ptr, &[_]c_int{ 1, 1, half }, 3, .float32);
        break :blk_inv owned_inv;
    };

    var pos_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_i32);
    const start_f: f64 = @floatFromInt(pos_base + nb_cached * ratio);
    const stop_f: f64 = @floatFromInt(pos_base + (nb_cached + n_new) * ratio);
    try mlx.check(mlx.mlx_arange(&pos_i32, start_f, stop_f, @floatFromInt(ratio), .int32, s));
    var pos_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_f32);
    try mlx.check(mlx.mlx_astype(&pos_f32, pos_i32, .float32, s));
    var pos_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_3d);
    try mlx.check(mlx.mlx_reshape(&pos_3d, pos_f32, &[_]c_int{ 1, n_new, 1 }, 3, s));

    var angles = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(angles);
    try mlx.check(mlx.mlx_multiply(&angles, pos_3d, inv_arr, s));
    var cos_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cos_v);
    try mlx.check(mlx.mlx_cos(&cos_v, angles, s));
    var sin_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sin_v);
    try mlx.check(mlx.mlx_sin(&sin_v, angles, s));

    const pn_dt = mlx.mlx_array_dtype(pn);
    var pn32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pn32);
    try mlx.check(mlx.mlx_astype(&pn32, pn, .float32, s));

    const st3 = [_]c_int{ 1, 1, 1 };
    var x0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x0);
    try mlx.check(mlx.mlx_slice(&x0, pn32, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, n_new, half }, 3, &st3, 3, s));
    var x1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1);
    try mlx.check(mlx.mlx_slice(&x1, pn32, &[_]c_int{ 0, 0, half }, 3, &[_]c_int{ batch, n_new, rope_dims }, 3, &st3, 3, s));

    var x0_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x0_c);
    try mlx.check(mlx.mlx_multiply(&x0_c, x0, cos_v, s));
    var x1_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1_s);
    try mlx.check(mlx.mlx_multiply(&x1_s, x1, sin_v, s));
    var r0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r0);
    try mlx.check(mlx.mlx_subtract(&r0, x0_c, x1_s, s));

    var x0_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x0_s);
    try mlx.check(mlx.mlx_multiply(&x0_s, x0, sin_v, s));
    var x1_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1_c);
    try mlx.check(mlx.mlx_multiply(&x1_c, x1, cos_v, s));
    var r1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r1);
    try mlx.check(mlx.mlx_add(&r1, x0_s, x1_c, s));

    var roped32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(roped32);
    if (rope_dims < idx_hd) {
        var tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_slice(&tail, pn32, &[_]c_int{ 0, 0, rope_dims }, 3, &[_]c_int{ batch, n_new, idx_hd }, 3, &st3, 3, s));
        const parts3 = [_]Array{ r0, r1, tail };
        const vec3 = mlx.mlx_vector_array_new_data(&parts3, 3);
        defer _ = mlx.mlx_vector_array_free(vec3);
        try mlx.check(mlx.mlx_concatenate_axis(&roped32, vec3, 2, s));
    } else {
        const parts2 = [_]Array{ r0, r1 };
        const vec2 = mlx.mlx_vector_array_new_data(&parts2, 2);
        defer _ = mlx.mlx_vector_array_free(vec2);
        try mlx.check(mlx.mlx_concatenate_axis(&roped32, vec2, 2, s));
    }

    if (pn_dt == .float32) return try cmm.cloneArr(roped32);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, roped32, pn_dt, s));
    return out;
}

pub const DraftHeadKv = struct {
    hist_len: c_int = 0,
    max_linear_steps: c_int = 0,
    seq_offset: usize = 0,
    level_depth: c_int = 0,
    hist_k: Array = .{ .ctx = null },
    hist_v: Array = .{ .ctx = null },
    k_new: Array = .{ .ctx = null },
    v_new: Array = .{ .ctx = null },
    step_ks: [max_tree_nodes]Array = @splat(.{ .ctx = null }),
    step_vs: [max_tree_nodes]Array = @splat(.{ .ctx = null }),
    step_cnt: usize = 0,
    k0: Array = .{ .ctx = null },
    v0: Array = .{ .ctx = null },
    qsa_k0: Array = .{ .ctx = null },
    tree_k_raw: Array = .{ .ctx = null },
    tree_k_count: c_int = 0,
    step_parents: [max_tree_nodes]i32 = @splat(-1),
    win_parents: [max_tree_nodes]i32 = @splat(-1),
    qsa: attn.QsaSlotLayer = .{},

    pub fn init(ms: *const MtpSlotState, need_qsa: bool, s: Stream) !DraftHeadKv {
        if (need_qsa and ms.head_qsa.layer.pending_k_len > 0) return error.QsaPendingNotFlushed;
        var qsa_copy: attn.QsaSlotLayer = .{ .hist_len = ms.head_qsa.layer.hist_len };
        if (need_qsa) {
            if (ms.head_qsa.layer.raw_tail.ctx != null) qsa_copy.raw_tail = try cmm.cloneArr(ms.head_qsa.layer.raw_tail);
            errdefer qsa_copy.deinit();
            qsa_copy.pooled = try ms.head_qsa.layer.pooledView(s);
        }
        errdefer qsa_copy.deinit();
        const hv_init = try ms.head_kv.view(s);
        return .{
            .hist_len = @intCast(ms.head_kv.len),
            .seq_offset = ms.head_seq_offset,
            .hist_k = hv_init.k,
            .hist_v = hv_init.v,
            .qsa = qsa_copy,
        };
    }

    pub fn deinit(self: *DraftHeadKv) void {
        cmm.freeArr(&self.hist_k);
        cmm.freeArr(&self.hist_v);
        cmm.freeArr(&self.k_new);
        cmm.freeArr(&self.v_new);
        for (0..self.step_cnt) |si| {
            cmm.freeArr(&self.step_ks[si]);
            cmm.freeArr(&self.step_vs[si]);
        }
        self.step_cnt = 0;
        cmm.freeArr(&self.k0);
        cmm.freeArr(&self.v0);
        cmm.freeArr(&self.qsa_k0);
        cmm.freeArr(&self.tree_k_raw);
        self.qsa.deinit();
    }
};

fn qsaCommitRawKeysImpl(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    k_raw: Array, // [batch, seq_len, idx_hd]
    cache_offset: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    draft_only: bool,
    s: Stream,
) !void {
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const st3 = [_]c_int{ 1, 1, 1 };

    if (qsa.pending_k_len > 0) try attn.flushQsaPending(c, aw, qsa, s);
    const cat_k = try concatSeq(qsa.raw_tail, k_raw, 1, s);
    defer _ = mlx.mlx_array_free(cat_k);
    const cat_len = mlx.getShape(cat_k)[1];
    const n_new = @divTrunc(cat_len, ratio);
    const rem = @rem(cat_len, ratio);

    if (n_new > 0) {
        const nb_cached: c_int = qsa.pooledCount();
        var full_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full_k);
        try mlx.check(mlx.mlx_slice(&full_k, cat_k, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, n_new * ratio, idx_hd }, 3, &st3, 3, s));

        var kb4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kb4);
        try mlx.check(mlx.mlx_reshape(&kb4, full_k, &[_]c_int{ batch, n_new, ratio, idx_hd }, 4, s));

        var kf32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kf32);
        try mlx.check(mlx.mlx_astype(&kf32, kb4, .float32, s));
        var mean32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean32);
        try mlx.check(mlx.mlx_mean_axis(&mean32, kf32, 2, false, s));
        var mean_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean_bf);
        try mlx.check(mlx.mlx_astype(&mean_bf, mean32, .bfloat16, s));

        const normed = try cmm.rmsNorm(mean_bf, aw.idx_k_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(normed);

        const new_pooled = try ropePooledBlocks(normed, rope_dims, c.rope_theta, pos_base, nb_cached, ratio, s);
        defer _ = mlx.mlx_array_free(new_pooled);

        if (draft_only) {
            // Temporary DraftHeadKv never persists: concat avoids allocating a 1024-row pooled_buf.
            const next_pooled = try concatSeq(qsa.pooled, new_pooled, 1, s);
            cmm.freeArr(&qsa.pooled);
            qsa.pooled = next_pooled;
        } else {
            try qsa.appendPooled(new_pooled, s);
        }
    }

    if (rem > 0) {
        var tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_slice(&tail, cat_k, &[_]c_int{ 0, n_new * ratio, 0 }, 3, &[_]c_int{ batch, cat_len, idx_hd }, 3, &st3, 3, s));
        var owned_tail = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(owned_tail);
        try mlx.check(mlx.mlx_contiguous(&owned_tail, tail, true, s));
        cmm.freeArr(&qsa.raw_tail);
        qsa.raw_tail = owned_tail;
    } else {
        cmm.freeArr(&qsa.raw_tail);
    }
    qsa.hist_len = cache_offset + seq_len;
}

pub fn qsaCommitRawKeys(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    k_raw: Array, // [batch, seq_len, idx_hd]
    cache_offset: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !void {
    return qsaCommitRawKeysImpl(c, aw, qsa, k_raw, cache_offset, pos_base, batch, seq_len, false, s);
}

fn qsaUpdatePool(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    qk: Array,
    cache_offset: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    draft_only: bool,
    s: Stream,
) !Array {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);

    const st3 = [_]c_int{ 1, 1, 1 };
    var k_raw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_raw);
    try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, (n_idx + 1) * idx_hd }, 3, &st3, 3, s));

    try qsaCommitRawKeysImpl(c, aw, qsa, k_raw, cache_offset, pos_base, batch, seq_len, draft_only, s);
    return k_raw;
}

const QsaTreeHostCache = struct {
    pos_key: c_int = -1,
    pos_arr: Array = .{ .ctx = null },
    g_htail: c_int = -1,
    g_n_extra: c_int = -1,
    g_arr: Array = .{ .ctx = null },
    v_arr: Array = .{ .ctx = null },
    lin_htail: c_int = -1,
    lin_n_extra: c_int = -1,
    lin_gv: LinQsaGvEntry = .{},

    fn deinit(self: *QsaTreeHostCache) void {
        cmm.freeArr(&self.pos_arr);
        cmm.freeArr(&self.g_arr);
        cmm.freeArr(&self.v_arr);
        self.lin_gv.deinit();
    }
};

/// The linear-tree QSA gather ids and visibility flags for one (rows, htail, extra blocks) shape. An entry of
/// `g_lin_qsa_cache` is owned by that cache, which frees it when it replaces it; every other holder (a verify's
/// `QsaTreeHostCache`, a caller of `getLinearQsaGv`) holds its own references and frees them with `deinit`.
const LinQsaGvEntry = struct {
    n_extra: c_int = 0,
    g_arr: Array = .{ .ctx = null },
    v_arr: Array = .{ .ctx = null },

    fn deinit(self: *LinQsaGvEntry) void {
        cmm.freeArr(&self.g_arr);
        cmm.freeArr(&self.v_arr);
    }
};
var g_lin_qsa_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_lin_qsa_cache: [max_tree_nodes + 1][4]LinQsaGvEntry = @splat(@splat(.{}));

/// The caller's own references to the shared entry for this shape (built on a miss); the caller frees them (`deinit`).
/// The shared entry's handles never leave this function: another slot's call can replace (and free) it at any time.
fn getLinearQsaGv(n_qu: usize, n_htail: usize, n_extra: c_int, q_depths: []const i32, q_paths_flat: []const i32, path_stride: usize) !LinQsaGvEntry {
    const ratio_u: usize = 4;
    const ratio: c_int = 4;
    const n_ex_u: usize = @intCast(n_extra);
    _ = std.c.pthread_mutex_lock(&g_lin_qsa_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_lin_qsa_mu);
    const ent = &g_lin_qsa_cache[n_qu][n_htail];
    if (ent.g_arr.ctx != null and ent.n_extra == n_extra) return ownedLinQsaGv(ent.*);

    var gids_buf: [8 * max_tree_nodes * 8]i32 = @splat(0);
    var vflags_buf: [8 * max_tree_nodes]i32 = @splat(0);
    const ht_i: c_int = @intCast(n_htail);
    for (0..n_ex_u) |bi| {
        const b_i: c_int = @intCast(bi);
        const end_pos = (b_i + 1) * ratio;
        const start_pos = b_i * ratio;
        for (0..n_qu) |r| {
            const vis_i = bi * n_qu + r;
            const completed = (ht_i + q_depths[r] + 1) >= end_pos;
            vflags_buf[vis_i] = if (completed) 1 else 0;
            const dst = gids_buf[vis_i * ratio_u .. (vis_i + 1) * ratio_u];
            if (!completed) {
                @memset(dst, 0);
                continue;
            }
            for (0..ratio_u) |j| {
                const pos = start_pos + @as(c_int, @intCast(j));
                if (pos < ht_i) {
                    dst[j] = pos;
                } else {
                    const local_j: usize = @intCast(pos - ht_i);
                    dst[j] = ht_i + q_paths_flat[r * path_stride + local_j];
                }
            }
        }
    }
    const g_arr = mlx.mlx_array_new_data(&gids_buf, &[_]c_int{@intCast(n_ex_u * n_qu * ratio_u)}, 1, .int32);
    const v_arr = mlx.mlx_array_new_data(&vflags_buf, &[_]c_int{@intCast(n_ex_u * n_qu)}, 1, .int32);
    if (ent.g_arr.ctx != null) {
        cmm.freeArr(&ent.g_arr);
        cmm.freeArr(&ent.v_arr);
    }
    ent.* = .{ .n_extra = n_extra, .g_arr = g_arr, .v_arr = v_arr };
    return ownedLinQsaGv(ent.*);
}

fn ownedLinQsaGv(e: LinQsaGvEntry) !LinQsaGvEntry {
    var g = try cmm.cloneArr(e.g_arr);
    errdefer cmm.freeArr(&g);
    const v = try cmm.cloneArr(e.v_arr);
    return .{ .n_extra = e.n_extra, .g_arr = g, .v_arr = v };
}

/// Read-only QSA block selection across tree/level queries (`n_q` rows) without mutating `qsa`.
pub fn qsaSelectTreeBlocks(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *const attn.QsaSlotLayer,
    qk: Array, // [1, n_q, (n_idx + 1) * idx_hd]
    cand_raw_pool: Array, // [1, n_pool, idx_hd]
    q_depths: []const i32, // per-query depth relative to `qsa_hist` (`<= 3`)
    q_paths_flat: []const i32, // `[n_q * path_stride]` indices into `cand_raw_pool`
    path_stride: usize,
    max_local_depth: c_int,
    qsa_hist: c_int,
    pos_base: c_int,
    s: Stream,
) !Array {
    return qsaSelectTreeBlocksImpl(c, aw, qsa, qk, cand_raw_pool, q_depths, q_paths_flat, path_stride, max_local_depth, qsa_hist, pos_base, false, null, null, s);
}

fn qsaSelectTreeBlocksImpl(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *const attn.QsaSlotLayer,
    qk: Array, // [1, n_q, (n_idx + 1) * idx_hd]
    cand_raw_pool: Array, // [1, n_pool, idx_hd]
    q_depths: []const i32, // per-query depth relative to `qsa_hist` (`<= 3`)
    q_paths_flat: []const i32, // `[n_q * path_stride]` indices into `cand_raw_pool`
    path_stride: usize,
    max_local_depth: c_int,
    qsa_hist: c_int,
    pos_base: c_int,
    is_linear: bool,
    qsa_cache: ?*QsaTreeHostCache,
    pre_q_idx: ?Array,
    s: Stream,
) !Array {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const budget: c_int = @intCast(c.indexer_budget);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const n_q: c_int = @intCast(q_depths.len);

    const max_kv = qsa_hist + max_local_depth + 1;
    if (max_kv <= budget + ratio - 1) return .{ .ctx = null };

    const qnorm_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
    const free_q_rope = pre_q_idx == null;
    const q_rope: Array = if (pre_q_idx) |pq|
        pq
    else if (mlx.streamIsGpu(s) and n_idx == 4 and idx_hd == 128 and
        (rope_dims == 64 or rope_dims == 0) and n_q <= max_tree_nodes and
        mlx.mlx_array_dtype(qk) == .bfloat16 and
        (qnorm_dt == .bfloat16 or qnorm_dt == .float32 or qnorm_dt == .float16))
    blk_prep: {
        const pos_key = pos_base + qsa_hist;
        var owned_pos: Array = .{ .ctx = null };
        defer cmm.freeArr(&owned_pos);
        const pos_arr = if (qsa_cache) |qc| blk_pc: {
            if (qc.pos_arr.ctx != null and qc.pos_key == pos_key) break :blk_pc qc.pos_arr;
            var pos_buf: [max_tree_nodes]i32 = undefined;
            for (0..@intCast(n_q)) |r_idx| {
                pos_buf[r_idx] = pos_key + q_depths[r_idx];
            }
            const pa = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{n_q}, 1, .int32);
            if (qc.pos_arr.ctx == null) {
                qc.pos_key = pos_key;
                qc.pos_arr = pa;
            } else {
                owned_pos = pa;
            }
            break :blk_pc pa;
        } else blk_np: {
            var pos_buf: [max_tree_nodes]i32 = undefined;
            for (0..@intCast(n_q)) |r_idx| {
                pos_buf[r_idx] = pos_key + q_depths[r_idx];
            }
            owned_pos = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{n_q}, 1, .int32);
            break :blk_np owned_pos;
        };
        break :blk_prep try tnx.qsa.qsaPrepIdxQ(qk, aw.idx_q_norm, pos_arr, n_q, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else blk_fb: {
        const st3 = [_]c_int{ 1, 1, 1 };
        var q_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_q, n_idx * idx_hd }, 3, &st3, 3, s));
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ 1, n_q, n_idx, idx_hd }, 4, s));
        const qn = try cmm.rmsNorm(q4, aw.idx_q_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
        break :blk_fb try ropeWithTreeDepths(qt, rope_dims, c.rope_theta, pos_base + qsa_hist, q_depths, max_local_depth, s);
    };
    defer if (free_q_rope) {
        _ = mlx.mlx_array_free(q_rope);
    };

    const nb_hist = @divTrunc(qsa_hist, ratio);
    const n_htail = @rem(qsa_hist, ratio);
    const block_topk = @divTrunc(budget, ratio);
    const n_extra: c_int = @divTrunc(n_htail + max_local_depth + 1, ratio);

    var pv_tree = try qsa.pooledView(s);
    defer cmm.freeArr(&pv_tree);

    if (n_extra == 0) {
        const scores_hist = try tnx.qsa.qsaScoreFused(q_rope, pv_tree, s);
        defer _ = mlx.mlx_array_free(scores_hist);
        return try tnx.qsa.qsaSelectTopBlocks(scores_hist, nb_hist * ratio, n_q, nb_hist, ratio, block_topk, s);
    }

    const n_qu: usize = @intCast(n_q);
    const ratio_u: usize = @intCast(ratio);
    const n_ex_u: usize = @intCast(n_extra);

    if (mlx.streamIsGpu(s) and n_idx == 4 and idx_hd == 128 and (rope_dims == 64 or rope_dims == 0) and
        n_extra <= 8 and n_qu <= max_tree_nodes and ratio_u <= 8 and mlx.mlx_array_dtype(q_rope) == .bfloat16)
    {
        var owned_g: Array = .{ .ctx = null };
        var owned_v: Array = .{ .ctx = null };
        defer cmm.freeArr(&owned_g);
        defer cmm.freeArr(&owned_v);
        var g_arr: Array = .{ .ctx = null };
        var v_arr: Array = .{ .ctx = null };
        if (is_linear and ratio == 4 and n_htail >= 0 and n_htail < 4) {
            const lin_gv = if (qsa_cache != null and qsa_cache.?.lin_gv.g_arr.ctx != null and
                qsa_cache.?.lin_htail == n_htail and qsa_cache.?.lin_n_extra == n_extra)
                qsa_cache.?.lin_gv
            else blk_lgv: {
                // Our own references: the verify's cache keeps them (freeing the shape it held), or this call frees them.
                const ent = try getLinearQsaGv(n_qu, @intCast(n_htail), n_extra, q_depths, q_paths_flat, path_stride);
                if (qsa_cache) |qc| {
                    qc.lin_gv.deinit();
                    qc.lin_htail = n_htail;
                    qc.lin_n_extra = n_extra;
                    qc.lin_gv = ent;
                } else {
                    owned_g = ent.g_arr;
                    owned_v = ent.v_arr;
                }
                break :blk_lgv ent;
            };
            g_arr = lin_gv.g_arr;
            v_arr = lin_gv.v_arr;
        } else if (qsa_cache != null and qsa_cache.?.g_arr.ctx != null and qsa_cache.?.g_htail == n_htail and qsa_cache.?.g_n_extra == n_extra) {
            g_arr = qsa_cache.?.g_arr;
            v_arr = qsa_cache.?.v_arr;
        } else {
            var gids_buf: [8 * max_tree_nodes * 8]i32 = @splat(0);
            var vflags_buf: [8 * max_tree_nodes]i32 = @splat(0);
            for (0..n_ex_u) |bi| {
                const b_i: c_int = @intCast(bi);
                const end_pos = (b_i + 1) * ratio;
                const start_pos = b_i * ratio;
                for (0..n_qu) |r| {
                    const vis_i = bi * n_qu + r;
                    const completed = (n_htail + q_depths[r] + 1) >= end_pos;
                    vflags_buf[vis_i] = if (completed) 1 else 0;
                    const dst = gids_buf[vis_i * ratio_u .. (vis_i + 1) * ratio_u];
                    if (!completed) {
                        @memset(dst, 0);
                        continue;
                    }
                    for (0..ratio_u) |j| {
                        const pos = start_pos + @as(c_int, @intCast(j));
                        if (pos < n_htail) {
                            dst[j] = pos;
                        } else {
                            const local_j: usize = @intCast(pos - n_htail);
                            dst[j] = n_htail + q_paths_flat[r * path_stride + local_j];
                        }
                    }
                }
            }
            const ga = mlx.mlx_array_new_data(&gids_buf, &[_]c_int{@intCast(n_ex_u * n_qu * ratio_u)}, 1, .int32);
            const va = mlx.mlx_array_new_data(&vflags_buf, &[_]c_int{@intCast(n_ex_u * n_qu)}, 1, .int32);
            if (qsa_cache != null and qsa_cache.?.g_arr.ctx == null) {
                qsa_cache.?.g_htail = n_htail;
                qsa_cache.?.g_n_extra = n_extra;
                qsa_cache.?.g_arr = ga;
                qsa_cache.?.v_arr = va;
            } else {
                owned_g = ga;
                owned_v = va;
            }
            g_arr = ga;
            v_arr = va;
        }
        const has_htail = (n_htail > 0 and qsa.raw_tail.ctx != null);
        const tail_ready = (n_htail == 0 or qsa.raw_tail.ctx != null);
        const max_fuse_nq: c_int = if (treeVerifyV2Enabled()) 16 else 8;
        if (qsaFuseDecEnabled() and (is_linear or treeVerifyV2Enabled()) and n_q <= max_fuse_nq and nb_hist >= 1 and
            pv_tree.ctx != null and mlx.mlx_array_dtype(pv_tree) == .bfloat16 and
            mlx.mlx_array_dtype(cand_raw_pool) == .bfloat16 and tail_ready and
            (!has_htail or mlx.mlx_array_dtype(qsa.raw_tail) == .bfloat16))
        {
            const tot_scores = try tnx.qsa.qsaScoreDecodeWithExtra(
                q_rope,
                pv_tree,
                if (has_htail) qsa.raw_tail else null,
                cand_raw_pool,
                aw.idx_k_norm,
                g_arr,
                v_arr,
                n_q,
                nb_hist,
                n_extra,
                ratio,
                if (has_htail) n_htail else 0,
                rope_dims,
                pos_base + nb_hist * ratio,
                c.rope_theta,
                c.rms_norm_eps,
                s,
            );
            defer _ = mlx.mlx_array_free(tot_scores);
            return try tnx.qsa.qsaSelectTopBlocks(tot_scores, (nb_hist + n_extra) * ratio, n_q, nb_hist + n_extra, ratio, block_topk, s);
        }

        const scores_hist = try tnx.qsa.qsaScoreFused(q_rope, pv_tree, s);
        defer _ = mlx.mlx_array_free(scores_hist);
        const cat_raw = if (has_htail)
            try concatSeq(qsa.raw_tail, cand_raw_pool, 1, s)
        else
            cand_raw_pool;
        defer if (has_htail) {
            _ = mlx.mlx_array_free(cat_raw);
        };
        const cat_rows: c_int = mlx.getShape(cat_raw)[1];
        var cat_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat_2d);
        try mlx.check(mlx.mlx_reshape(&cat_2d, cat_raw, &[_]c_int{ cat_rows, idx_hd }, 2, s));

        const extra_sc = try tnx.qsa.qsaScoreExtraBlocks(
            q_rope,
            cat_2d,
            aw.idx_k_norm,
            g_arr,
            v_arr,
            n_q,
            n_extra,
            ratio,
            rope_dims,
            pos_base + nb_hist * ratio,
            c.rope_theta,
            c.rms_norm_eps,
            s,
        );
        defer _ = mlx.mlx_array_free(extra_sc);
        const sp = [_]Array{ scores_hist, extra_sc };
        const svec = mlx.mlx_vector_array_new_data(&sp, 2);
        defer _ = mlx.mlx_vector_array_free(svec);
        var tot_scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tot_scores);
        try mlx.check(mlx.mlx_concatenate_axis(&tot_scores, svec, 2, s));
        return try tnx.qsa.qsaSelectTopBlocks(tot_scores, (nb_hist + n_extra) * ratio, n_q, nb_hist + n_extra, ratio, block_topk, s);
    }

    const scores_hist = try tnx.qsa.qsaScoreFused(q_rope, pv_tree, s);
    defer _ = mlx.mlx_array_free(scores_hist);

    const has_htail = (n_htail > 0 and qsa.raw_tail.ctx != null);
    const cat_raw = if (has_htail)
        try concatSeq(qsa.raw_tail, cand_raw_pool, 1, s)
    else
        cand_raw_pool;
    defer if (has_htail) {
        _ = mlx.mlx_array_free(cat_raw);
    };
    const cat_rows: c_int = mlx.getShape(cat_raw)[1];
    var cat_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat_2d);
    try mlx.check(mlx.mlx_reshape(&cat_2d, cat_raw, &[_]c_int{ cat_rows, idx_hd }, 2, s));

    const perm_q = [_]c_int{ 2, 1, 0, 3 };
    var q_by_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_by_row);
    try mlx.check(mlx.mlx_transpose_axes(&q_by_row, q_rope, &perm_q, 4, s));
    var q_r3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_r3);
    try mlx.check(mlx.mlx_reshape(&q_r3, q_by_row, &[_]c_int{ n_q, n_idx, idx_hd }, 3, s));
    var q_r3_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_r3_f);
    try mlx.check(mlx.mlx_astype(&q_r3_f, q_r3, .float32, s));

    const zero_sc = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_sc);
    const neg_inf_sc = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf_sc);
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    var score_parts: [16]Array = @splat(.{ .ctx = null });
    defer for (score_parts[1..16]) |sp| {
        if (sp.ctx != null) _ = mlx.mlx_array_free(sp);
    };
    score_parts[0] = scores_hist;
    var part_cnt: usize = 1;

    var gather_ids: [max_tree_nodes * 8]i32 = @splat(0);
    var vis_flags: [max_tree_nodes]bool = @splat(false);
    std.debug.assert(ratio_u <= 8 and n_qu <= max_tree_nodes);

    var b_idx: c_int = 0;
    while (b_idx < n_extra) : (b_idx += 1) {
        const end_pos = (b_idx + 1) * ratio;
        const start_pos = b_idx * ratio;
        for (0..n_qu) |r| {
            const dq: c_int = q_depths[r];
            const completed = (n_htail + dq + 1) >= end_pos;
            vis_flags[r] = completed;
            const dst = gather_ids[r * ratio_u .. (r + 1) * ratio_u];
            if (!completed) {
                @memset(dst, 0);
                continue;
            }
            for (0..ratio_u) |j| {
                const pos = start_pos + @as(c_int, @intCast(j));
                if (pos < n_htail) {
                    dst[j] = pos;
                } else {
                    const local_j: usize = @intCast(pos - n_htail);
                    dst[j] = n_htail + q_paths_flat[r * path_stride + local_j];
                }
            }
        }

        const g_arr = mlx.mlx_array_new_data(&gather_ids, &[_]c_int{@intCast(n_qu * ratio_u)}, 1, .int32);
        defer _ = mlx.mlx_array_free(g_arr);
        var blk_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_flat);
        try mlx.check(mlx.mlx_take_axis(&blk_flat, cat_2d, g_arr, 0, s));
        var blk4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk4);
        try mlx.check(mlx.mlx_reshape(&blk4, blk_flat, &[_]c_int{ 1, n_q, ratio, idx_hd }, 4, s));
        var blk_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_f32);
        try mlx.check(mlx.mlx_astype(&blk_f32, blk4, .float32, s));
        var mean32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean32);
        try mlx.check(mlx.mlx_mean_axis(&mean32, blk_f32, 2, false, s));
        var mean_bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mean_bf);
        try mlx.check(mlx.mlx_astype(&mean_bf, mean32, .bfloat16, s));

        const normed = try cmm.rmsNorm(mean_bf, aw.idx_k_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(normed);

        var cand_k_roped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cand_k_roped);
        if (rope_dims > 0) {
            var c4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c4);
            try mlx.check(mlx.mlx_reshape(&c4, normed, &[_]c_int{ n_q, 1, 1, idx_hd }, 4, s));
            const abs_blk = pos_base + (nb_hist + b_idx) * ratio;
            var cr4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cr4);
            try mlx.check(mlx.mlx_fast_rope(&cr4, c4, rope_dims, false, rope_base, 1.0, abs_blk, none_freqs, s));
            try mlx.check(mlx.mlx_reshape(&cand_k_roped, cr4, &[_]c_int{ n_q, 1, idx_hd }, 3, s));
        } else {
            try mlx.check(mlx.mlx_reshape(&cand_k_roped, normed, &[_]c_int{ n_q, 1, idx_hd }, 3, s));
        }

        var ck_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ck_f);
        try mlx.check(mlx.mlx_astype(&ck_f, cand_k_roped, .float32, s));
        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, q_r3_f, ck_f, s));
        var dots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dots);
        try mlx.check(mlx.mlx_sum_axis(&dots, prod, -1, false, s));
        var relu_sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(relu_sc);
        try mlx.check(mlx.mlx_maximum(&relu_sc, dots, zero_sc, s));
        var cand_sc_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cand_sc_1d);
        try mlx.check(mlx.mlx_sum_axis(&cand_sc_1d, relu_sc, -1, false, s));
        var cand_sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cand_sc);
        try mlx.check(mlx.mlx_reshape(&cand_sc, cand_sc_1d, &[_]c_int{ 1, n_q, 1 }, 3, s));

        const vis_arr = mlx.mlx_array_new_data(&vis_flags, &[_]c_int{ 1, n_q, 1 }, 3, .bool_);
        defer _ = mlx.mlx_array_free(vis_arr);
        var cand_masked = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_where(&cand_masked, vis_arr, cand_sc, neg_inf_sc, s));
        score_parts[part_cnt] = cand_masked;
        part_cnt += 1;
    }

    const svec = mlx.mlx_vector_array_new_data(&score_parts, part_cnt);
    defer _ = mlx.mlx_vector_array_free(svec);
    var tot_scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tot_scores);
    try mlx.check(mlx.mlx_concatenate_axis(&tot_scores, svec, 2, s));
    return try tnx.qsa.qsaSelectTopBlocks(tot_scores, (nb_hist + n_extra) * ratio, n_q, nb_hist + n_extra, ratio, block_topk, s);
}

fn qsaUpdateAndSelectBlocks(
    c: *const cfg_mod.Config,
    x: Array,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    idx_qk_pre: ?Array,
    ac: *h8l.ActCache,
    cache_offset: c_int,
    pos_base: c_int,
    batch: c_int,
    seq_len: c_int,
    draft_only: bool,
    s: Stream,
) !struct { blocks: Array, k_raw: Array } {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const budget: c_int = @intCast(c.indexer_budget);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    var qk_owned: Array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(qk_owned);
    const qk = if (idx_qk_pre) |p| p else blk: {
        qk_owned = try h8l.matmul(x, &aw.idx_qk, ac, s);
        break :blk qk_owned;
    };

    const st3 = [_]c_int{ 1, 1, 1 };
    const k_raw = try qsaUpdatePool(c, aw, qsa, qk, cache_offset, pos_base, batch, seq_len, draft_only, s);
    errdefer _ = mlx.mlx_array_free(k_raw);

    const kv = cache_offset + seq_len;
    if (kv <= budget + ratio - 1) return .{ .blocks = .{ .ctx = null }, .k_raw = k_raw };

    const nb = @divTrunc(kv, ratio);
    const block_topk = @divTrunc(budget, ratio);

    const qnorm_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
    const q_rope: Array = if (batch == 1 and seq_len <= 16 and mlx.streamIsGpu(s) and
        n_idx == 4 and idx_hd == 128 and (rope_dims == 64 or rope_dims == 0) and
        mlx.mlx_array_dtype(qk) == .bfloat16 and
        (qnorm_dt == .bfloat16 or qnorm_dt == .float32 or qnorm_dt == .float16))
    blk_prep: {
        var pos_buf: [16]i32 = undefined;
        for (0..@intCast(seq_len)) |r_idx| {
            pos_buf[r_idx] = pos_base + cache_offset + @as(i32, @intCast(r_idx));
        }
        const pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{seq_len}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);
        break :blk_prep try tnx.qsa.qsaPrepIdxQ(qk, aw.idx_q_norm, pos_arr, seq_len, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else blk_fb: {
        var q_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, qk, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, n_idx * idx_hd }, 3, &st3, 3, s));
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ batch, seq_len, n_idx, idx_hd }, 4, s));
        const qn = try cmm.rmsNorm(q4, aw.idx_q_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
        var q_r = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(q_r);
        try mlx.check(mlx.mlx_fast_rope(&q_r, qt, rope_dims, false, rope_base, 1.0, pos_base + cache_offset, none_freqs, s));
        break :blk_fb q_r;
    };
    defer _ = mlx.mlx_array_free(q_rope);

    var pv_upd = try qsa.pooledView(s);
    defer cmm.freeArr(&pv_upd);
    const scores = try tnx.qsa.qsaScoreFused(q_rope, pv_upd, s);
    defer _ = mlx.mlx_array_free(scores);
    const blocks = try tnx.qsa.qsaSelectTopBlocks(scores, cache_offset, seq_len, nb, ratio, block_topk, s);
    return .{ .blocks = blocks, .k_raw = k_raw };
}

fn projectAttnInputs(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    x: Array,
    ac: *h8l.ActCache,
    need_idx_q: bool,
    need_k_raw: bool,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !struct { q: Array, k: Array, v: Array, iqk: Array, k_raw: Array } {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const st3 = [_]c_int{ 1, 1, 1 };
    if (aw.joined_qkvi) |*jq| {
        const j_all = try h8l.matmul(x, jq, ac, s);
        defer _ = mlx.mlx_array_free(j_all);
        const h_count: c_int = @intCast(c.num_attention_heads);
        const kv_h: c_int = @intCast(c.num_key_value_heads);
        const hd: c_int = @intCast(c.head_dim);
        const q_w = h_count * hd * 2;
        const k_w = kv_h * hd;
        const idx_base = q_w + 2 * k_w;
        const i_w: c_int = (n_idx + 1) * idx_hd;
        var q_proj = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(q_proj);
        var k_proj = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_proj);
        var v_proj = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_proj);
        var idx_qk: Array = .{ .ctx = null };
        errdefer cmm.freeArr(&idx_qk);
        var k_raw: Array = .{ .ctx = null };
        errdefer cmm.freeArr(&k_raw);
        try mlx.check(mlx.mlx_slice(&q_proj, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, q_w }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&k_proj, j_all, &[_]c_int{ 0, 0, q_w }, 3, &[_]c_int{ batch, seq_len, q_w + k_w }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&v_proj, j_all, &[_]c_int{ 0, 0, q_w + k_w }, 3, &[_]c_int{ batch, seq_len, idx_base }, 3, &st3, 3, s));
        if (need_idx_q) {
            idx_qk = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&idx_qk, j_all, &[_]c_int{ 0, 0, idx_base }, 3, &[_]c_int{ batch, seq_len, idx_base + i_w }, 3, &st3, 3, s));
        }
        if (need_k_raw) {
            k_raw = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&k_raw, j_all, &[_]c_int{ 0, 0, idx_base + n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, idx_base + i_w }, 3, &st3, 3, s));
        }
        return .{ .q = q_proj, .k = k_proj, .v = v_proj, .iqk = idx_qk, .k_raw = k_raw };
    }
    const q_proj = try h8l.matmul(x, &aw.q_proj, ac, s);
    errdefer _ = mlx.mlx_array_free(q_proj);
    const k_proj = try h8l.matmul(x, &aw.k_proj, ac, s);
    errdefer _ = mlx.mlx_array_free(k_proj);
    const v_proj = try h8l.matmul(x, &aw.v_proj, ac, s);
    errdefer _ = mlx.mlx_array_free(v_proj);
    const idx_qk = try h8l.matmul(x, &aw.idx_qk, ac, s);
    errdefer _ = mlx.mlx_array_free(idx_qk);
    var k_raw: Array = .{ .ctx = null };
    if (need_k_raw) {
        k_raw = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_raw);
        try mlx.check(mlx.mlx_slice(&k_raw, idx_qk, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, (n_idx + 1) * idx_hd }, 3, &st3, 3, s));
    }
    return .{ .q = q_proj, .k = k_proj, .v = v_proj, .iqk = idx_qk, .k_raw = k_raw };
}

fn headAttnForward(
    m: *const load_mod.LoadedModel,
    aw: *const attn.FullAttnWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    skip_attn: bool,
    x: Array,
    x_rot_opt: ?Array,
    angle_row_opt: ?Array,
    abs_offset: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const c = m.config;
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
    const is_prefill = seq_len > 1;
    const cache_offset: c_int = if (draft_kv) |dkv| @intCast(dkv.seq_offset) else @intCast(ms.head_seq_offset);
    const qsa_layer: *attn.QsaSlotLayer = if (draft_kv) |dkv| &dkv.qsa else &ms.head_qsa.layer;

    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x.ctx, batch * seq_len, @intCast(c.hidden_size), xr);

    const perm = [_]c_int{ 0, 2, 1, 3 };
    if (skip_attn) {
        var k_proj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_proj);
        var v_proj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_proj);
        var idx_qk_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_qk_arr);
        const k_w = kv_h * hd;
        const i_w: c_int = @intCast((c.indexer_n_heads + 1) * c.indexer_head_dim);
        const st3 = [_]c_int{ 1, 1, 1 };
        if (aw.joined_kvi) |*jkvi| {
            const j_all = try h8l.matmul(x, jkvi, &ac, s);
            defer _ = mlx.mlx_array_free(j_all);
            try mlx.check(mlx.mlx_slice(&k_proj, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, k_w }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&v_proj, j_all, &[_]c_int{ 0, 0, k_w }, 3, &[_]c_int{ batch, seq_len, 2 * k_w }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&idx_qk_arr, j_all, &[_]c_int{ 0, 0, 2 * k_w }, 3, &[_]c_int{ batch, seq_len, 2 * k_w + i_w }, 3, &st3, 3, s));
        } else if (aw.joined_qkvi) |*jq| {
            const j_all = try h8l.matmul(x, jq, &ac, s);
            defer _ = mlx.mlx_array_free(j_all);
            const q_w = h_count * hd * 2;
            try mlx.check(mlx.mlx_slice(&k_proj, j_all, &[_]c_int{ 0, 0, q_w }, 3, &[_]c_int{ batch, seq_len, q_w + k_w }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&v_proj, j_all, &[_]c_int{ 0, 0, q_w + k_w }, 3, &[_]c_int{ batch, seq_len, q_w + 2 * k_w }, 3, &st3, 3, s));
            try mlx.check(mlx.mlx_slice(&idx_qk_arr, j_all, &[_]c_int{ 0, 0, q_w + 2 * k_w }, 3, &[_]c_int{ batch, seq_len, q_w + 2 * k_w + i_w }, 3, &st3, 3, s));
        } else {
            cmm.freeArr(&k_proj);
            cmm.freeArr(&v_proj);
            cmm.freeArr(&idx_qk_arr);
            k_proj = try h8l.matmul(x, &aw.k_proj, &ac, s);
            v_proj = try h8l.matmul(x, &aw.v_proj, &ac, s);
            idx_qk_arr = try h8l.matmul(x, &aw.idx_qk, &ac, s);
        }
        const rk = try qsaUpdatePool(c, aw, qsa_layer, idx_qk_arr, cache_offset, ms.head_pos_base, batch, seq_len, false, s);
        _ = mlx.mlx_array_free(rk);

        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));
        var v_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_t);
        if (batch == 1 and seq_len == 1) {
            try mlx.check(mlx.mlx_reshape(&v_t, v_proj, &[_]c_int{ 1, kv_h, 1, hd }, 4, s));
        } else {
            var v_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_r);
            try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, s));
        }

        const k_normed = try cmm.rmsNorm(k_r, aw.k_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(k_normed);
        var k_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_t);
        if (batch == 1 and seq_len == 1) {
            try mlx.check(mlx.mlx_reshape(&k_t, k_normed, &[_]c_int{ 1, kv_h, 1, hd }, 4, s));
        } else {
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, s));
        }
        const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
        var k_rope = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_rope);
        try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, abs_offset, .{ .ctx = null }, s));

        try ms.head_kv.appendCommitNoEval(k_rope, v_t, s);
        return .{ .ctx = null };
    }

    const use_fused_attn_epi = (batch == 1 and hd == 256 and h8l.preRotatedEligible(&aw.o_proj, seq_len, s));
    const use_joined_fast = attnJoinedFastEnabled() and use_fused_attn_epi and seq_len >= 1 and seq_len <= 32 and
        aw.joined_qkvi != null and mlx.streamIsGpu(s) and mlx.mlx_array_dtype(x) == .bfloat16 and
        (rope_dims == 32 or rope_dims == 64 or rope_dims == 128 or rope_dims == 256);

    var j_all_fast: Array = .{ .ctx = null };
    defer cmm.freeArr(&j_all_fast);
    var j_stride_fast: c_int = 0;

    var q_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_proj);
    var k_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_proj);
    var v_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_proj);
    var idx_qk_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&idx_qk_arr);

    var qsa_blocks: Array = .{ .ctx = null };
    defer cmm.freeArr(&qsa_blocks);
    var k_raw_unused: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_raw_unused);
    const tree_level: c_int = if (draft_kv) |dkv| dkv.level_depth else 0;

    var v_t: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_t);
    var q_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_rope);
    var k_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_rope);

    var gate: Array = .{ .ctx = null };
    defer cmm.freeArr(&gate);

    if (use_joined_fast) {
        const jq = &aw.joined_qkvi.?;
        const hidden: c_int = @intCast(c.hidden_size);
        var x_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_2d);
        try mlx.check(mlx.mlx_reshape(&x_2d, x, &[_]c_int{ seq_len, hidden }, 2, s));
        if (x_rot_opt) |xr| try ac.seedRot(x_2d.ctx, seq_len, hidden, xr);
        j_all_fast = try h8l.matmul(x_2d, jq, &ac, s);
        j_stride_fast = mlx.getShape(j_all_fast)[1];

        const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
        const n_idx: c_int = @intCast(c.indexer_n_heads);
        const idx_hd: c_int = @intCast(c.indexer_head_dim);
        var skip_tree_qsa = false;
        var need_idx_q = true;
        var need_k_raw = false;
        if (draft_kv != null and tree_level >= 1) {
            const dkv = draft_kv.?;
            const sq: usize = @intCast(seq_len);
            const prev_win: i32 = if (dkv.k_new.ctx != null) mlx.getShape(dkv.k_new)[2] else @intCast(dkv.step_cnt);
            for (0..sq) |r| {
                dkv.win_parents[@intCast(prev_win + @as(i32, @intCast(r)))] = dkv.step_parents[r];
            }
            skip_tree_qsa = (dkv.max_linear_steps > 0 and dkv.hist_len + dkv.max_linear_steps <= qsa_budget_lim) or
                (dkv.qsa.hist_len + tree_level <= qsa_budget_lim and dkv.max_linear_steps > 0 and dkv.hist_len + dkv.max_linear_steps <= qsa_budget_lim);
            need_idx_q = !skip_tree_qsa;
            need_k_raw = !skip_tree_qsa;
        } else if (draft_kv != null and draft_kv.?.max_linear_steps > 0 and
            draft_kv.?.hist_len + draft_kv.?.max_linear_steps <= qsa_budget_lim)
        {
            need_idx_q = false;
            need_k_raw = (draft_kv.?.k_new.ctx == null and draft_kv.?.step_cnt == 0);
        }

        var ang_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&ang_owned);
        const ang = if (angle_row_opt != null and seq_len == 1)
            angle_row_opt.?
        else blk_ang_own: {
            if (angle_row_opt != null and draft_kv != null and tree_level >= 1) {
                var tiled = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(tiled);
                try mlx.check(mlx.mlx_tile(&tiled, angle_row_opt.?, &[_]c_int{seq_len}, 1, s));
                ang_owned = tiled;
            } else if (draft_kv != null and tree_level >= 1) {
                const row1 = try ropeAngleRowsCached(s, rope_dims, c.rope_theta, abs_offset, 1, m.allocator);
                defer _ = mlx.mlx_array_free(row1);
                var tiled = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(tiled);
                try mlx.check(mlx.mlx_tile(&tiled, row1, &[_]c_int{seq_len}, 1, s));
                ang_owned = tiled;
            } else {
                ang_owned = try ropeAngleRowsCached(s, rope_dims, c.rope_theta, abs_offset, seq_len, m.allocator);
            }
            break :blk_ang_own ang_owned;
        };

        var prep = try tnx.qwen4.epilogue.attnPrepFromJoined(j_all_fast, aw.q_norm, aw.k_norm, ang, h_count, kv_h, seq_len, rope_dims, n_idx, idx_hd, need_k_raw, c.rms_norm_eps, s);
        errdefer prep.deinit();
        cmm.freeArr(&q_rope);
        cmm.freeArr(&k_rope);
        cmm.freeArr(&v_t);
        q_rope = prep.q_rope;
        k_rope = prep.k_rope;
        v_t = prep.v_t;
        k_raw_unused = prep.k_raw;
        prep.q_rope = .{ .ctx = null };
        prep.k_rope = .{ .ctx = null };
        prep.v_t = .{ .ctx = null };
        prep.k_raw = .{ .ctx = null };

        if (need_idx_q) {
            const idx_base = h_count * hd * 2 + 2 * kv_h * hd;
            const i_w: c_int = (n_idx + 1) * idx_hd;
            const st3 = [_]c_int{ 1, 1, 1 };
            var j3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(j3);
            try mlx.check(mlx.mlx_reshape(&j3, j_all_fast, &[_]c_int{ 1, seq_len, j_stride_fast }, 3, s));
            idx_qk_arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&idx_qk_arr, j3, &[_]c_int{ 0, 0, idx_base }, 3, &[_]c_int{ 1, seq_len, idx_base + i_w }, 3, &st3, 3, s));

            if (draft_kv != null and tree_level >= 1) {
                const dkv = draft_kv.?;
                const sq: usize = @intCast(seq_len);
                const prev_win: i32 = if (dkv.k_new.ctx != null) mlx.getShape(dkv.k_new)[2] else @intCast(dkv.step_cnt);
                const next_pool = if (dkv.tree_k_raw.ctx != null)
                    try concatSeq(dkv.tree_k_raw, k_raw_unused, 1, s)
                else
                    try cmm.cloneArr(k_raw_unused);
                cmm.freeArr(&k_raw_unused);
                cmm.freeArr(&dkv.tree_k_raw);
                dkv.tree_k_raw = next_pool;
                dkv.tree_k_count += seq_len;

                const stride: usize = @intCast(tree_level);
                var deps: [max_tree_nodes]i32 = @splat(tree_level - 1);
                var pflat: [max_tree_nodes * max_tree_nodes]i32 = @splat(0);
                for (0..sq) |r| {
                    var cur: i32 = prev_win + @as(i32, @intCast(r));
                    var d_back: usize = stride;
                    while (d_back > 0) {
                        d_back -= 1;
                        pflat[r * stride + d_back] = cur - 1;
                        cur = dkv.win_parents[@intCast(cur)];
                    }
                }
                qsa_blocks = try qsaSelectTreeBlocks(c, aw, qsa_layer, idx_qk_arr, dkv.tree_k_raw, deps[0..sq], pflat[0 .. sq * stride], stride, tree_level - 1, dkv.qsa.hist_len, ms.head_pos_base, s);
            } else {
                const qsa_res = try qsaUpdateAndSelectBlocks(c, x, aw, qsa_layer, idx_qk_arr, &ac, cache_offset, ms.head_pos_base, batch, seq_len, draft_kv != null, s);
                qsa_blocks = qsa_res.blocks;
                k_raw_unused = qsa_res.k_raw;
            }
        }
    } else {
        const proj = try projectAttnInputs(c, aw, x, &ac, true, false, batch, seq_len, s);
        q_proj = proj.q;
        k_proj = proj.k;
        v_proj = proj.v;
        idx_qk_arr = proj.iqk;

        if (draft_kv != null and tree_level >= 1) {
            // Batched tree level (`L1 .. L7`): read `qsa` without mutating it; record window parents & build candidate pool.
            const dkv = draft_kv.?;
            const sq: usize = @intCast(seq_len);
            const prev_win: i32 = if (dkv.k_new.ctx != null) mlx.getShape(dkv.k_new)[2] else @intCast(dkv.step_cnt);
            for (0..sq) |r| {
                dkv.win_parents[@intCast(prev_win + @as(i32, @intCast(r)))] = dkv.step_parents[r];
            }

            const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
            const skip_tree_qsa = (dkv.max_linear_steps > 0 and dkv.hist_len + dkv.max_linear_steps <= qsa_budget_lim) or
                (dkv.qsa.hist_len + tree_level <= qsa_budget_lim and dkv.max_linear_steps > 0 and dkv.hist_len + dkv.max_linear_steps <= qsa_budget_lim);
            if (!skip_tree_qsa) {
                const n_idx: c_int = @intCast(c.indexer_n_heads);
                const idx_hd: c_int = @intCast(c.indexer_head_dim);
                const st3 = [_]c_int{ 1, 1, 1 };
                var k_raw_cur = mlx.mlx_array_new();
                errdefer cmm.freeArr(&k_raw_cur);
                try mlx.check(mlx.mlx_slice(&k_raw_cur, idx_qk_arr, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, (n_idx + 1) * idx_hd }, 3, &st3, 3, s));

                const next_pool = if (dkv.tree_k_raw.ctx != null)
                    try concatSeq(dkv.tree_k_raw, k_raw_cur, 1, s)
                else
                    try cmm.cloneArr(k_raw_cur);
                cmm.freeArr(&k_raw_cur);
                cmm.freeArr(&dkv.tree_k_raw);
                dkv.tree_k_raw = next_pool;
                dkv.tree_k_count += seq_len;

                const stride: usize = @intCast(tree_level);
                var deps: [max_tree_nodes]i32 = @splat(tree_level - 1);
                var pflat: [max_tree_nodes * max_tree_nodes]i32 = @splat(0);
                for (0..sq) |r| {
                    var cur: i32 = prev_win + @as(i32, @intCast(r));
                    var d_back: usize = stride;
                    while (d_back > 0) {
                        d_back -= 1;
                        pflat[r * stride + d_back] = cur - 1;
                        cur = dkv.win_parents[@intCast(cur)];
                    }
                }
                qsa_blocks = try qsaSelectTreeBlocks(c, aw, qsa_layer, idx_qk_arr, dkv.tree_k_raw, deps[0..sq], pflat[0 .. sq * stride], stride, tree_level - 1, dkv.qsa.hist_len, ms.head_pos_base, s);
            }
        } else if (draft_kv != null and draft_kv.?.max_linear_steps > 0 and
            draft_kv.?.hist_len + draft_kv.?.max_linear_steps <= @as(c_int, @intCast(c.indexer_budget + c.indexer_compress_ratio - 1)))
        {
            if (draft_kv.?.k_new.ctx == null and draft_kv.?.step_cnt == 0) {
                const n_idx: c_int = @intCast(c.indexer_n_heads);
                const idx_hd: c_int = @intCast(c.indexer_head_dim);
                const st3 = [_]c_int{ 1, 1, 1 };
                k_raw_unused = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&k_raw_unused, idx_qk_arr, &[_]c_int{ 0, 0, n_idx * idx_hd }, 3, &[_]c_int{ batch, seq_len, (n_idx + 1) * idx_hd }, 3, &st3, 3, s));
            }
        } else {
            const qsa_res = try qsaUpdateAndSelectBlocks(
                c,
                x,
                aw,
                qsa_layer,
                idx_qk_arr,
                &ac,
                cache_offset,
                ms.head_pos_base,
                batch,
                seq_len,
                draft_kv != null,
                s,
            );
            qsa_blocks = qsa_res.blocks;
            k_raw_unused = qsa_res.k_raw;
        }

        var queries = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(queries);
        {
            var qg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qg);
            try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, s));
            if (use_fused_attn_epi) {
                // `attnGateMulRot` reads the gate half directly from `q_proj`.
                const st4 = [_]c_int{ 1, 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&queries, qg, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, seq_len, h_count, hd }, 4, &st4, 4, s));
            } else {
                var svec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(svec);
                try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
                gate = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&queries, svec, 0));
                try mlx.check(mlx.mlx_vector_array_get(&gate, svec, 1));
            }
        }

        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));

        if (batch == 1 and seq_len == 1) {
            v_t = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&v_t, v_proj, &[_]c_int{ 1, kv_h, 1, hd }, 4, s));
        } else {
            var v_r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_r);
            try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));
            v_t = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, s));
        }

        var fused_qk = false;
        if (hd == 256 and seq_len >= 1 and seq_len <= 32 and m.gdn_scratch.eps_arr.ctx != null) {
            var ang_owned: Array = .{ .ctx = null };
            defer cmm.freeArr(&ang_owned);
            const ang = if (angle_row_opt != null and seq_len == 1)
                angle_row_opt.?
            else blk_ang_own: {
                if (angle_row_opt != null and draft_kv != null and tree_level >= 1) {
                    var tiled = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tiled);
                    try mlx.check(mlx.mlx_tile(&tiled, angle_row_opt.?, &[_]c_int{seq_len}, 1, s));
                    ang_owned = tiled;
                } else if (draft_kv != null and tree_level >= 1) {
                    const row1 = try ropeAngleRowsCached(s, rope_dims, c.rope_theta, abs_offset, 1, m.allocator);
                    defer _ = mlx.mlx_array_free(row1);
                    var tiled = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(tiled);
                    try mlx.check(mlx.mlx_tile(&tiled, row1, &[_]c_int{seq_len}, 1, s));
                    ang_owned = tiled;
                } else {
                    ang_owned = try ropeAngleRowsCached(s, rope_dims, c.rope_theta, abs_offset, seq_len, m.allocator);
                }
                break :blk_ang_own ang_owned;
            };
            if (try qk_norm_rope.fusedQkNormRope256(s, queries, k_r, .{ .ctx = null }, aw.q_norm, aw.k_norm, .{ .ctx = null }, ang, m.gdn_scratch.eps_arr, h_count, kv_h, seq_len, rope_dims)) |fq| {
                q_rope = fq[0];
                k_rope = fq[1];
                fused_qk = true;
            }
        }
        if (!fused_qk) {
            const q_normed = try cmm.rmsNorm(queries, aw.q_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(q_normed);
            const k_normed = try cmm.rmsNorm(k_r, aw.k_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(k_normed);

            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            var k_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_t);
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, s));

            if (draft_kv != null and tree_level >= 1) {
                var deps: [max_tree_nodes]i32 = @splat(0);
                const su: usize = @intCast(seq_len);
                q_rope = try ropeWithTreeDepths(q_t, rope_dims, c.rope_theta, abs_offset, deps[0..su], 0, s);
                k_rope = try ropeWithTreeDepths(k_t, rope_dims, c.rope_theta, abs_offset, deps[0..su], 0, s);
            } else {
                const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
                const none_freqs = mlx.mlx_array{ .ctx = null };
                q_rope = mlx.mlx_array_new();
                k_rope = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_fast_rope(&q_rope, q_t, rope_dims, false, rope_base, 1.0, abs_offset, none_freqs, s));
                try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, abs_offset, none_freqs, s));
            }
        }
    }

    var attn_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&attn_out);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const kv_len: c_int = cache_offset + seq_len;

    if (draft_kv) |dkv| {
        const use_step_list = dkv.max_linear_steps > 0 and qsa_blocks.ctx == null and
            tree_level == 0 and seq_len == 1 and dkv.k_new.ctx == null and dkv.step_cnt < max_tree_nodes;
        const prev_new: c_int = if (dkv.k_new.ctx != null) mlx.getShape(dkv.k_new)[2] else @intCast(dkv.step_cnt);
        if (use_step_list) {
            dkv.step_ks[dkv.step_cnt] = try cmm.cloneArr(k_rope);
            errdefer cmm.freeArr(&dkv.step_ks[dkv.step_cnt]);
            dkv.step_vs[dkv.step_cnt] = try cmm.cloneArr(v_t);
            dkv.step_cnt += 1;
        } else {
            if (dkv.step_cnt > 0 and dkv.k_new.ctx == null) {
                const kn = try concatList(dkv.step_ks[0..dkv.step_cnt], 2, s);
                errdefer _ = mlx.mlx_array_free(kn);
                const vn = try concatList(dkv.step_vs[0..dkv.step_cnt], 2, s);
                for (0..dkv.step_cnt) |si| {
                    cmm.freeArr(&dkv.step_ks[si]);
                    cmm.freeArr(&dkv.step_vs[si]);
                }
                dkv.step_cnt = 0;
                dkv.k_new = kn;
                dkv.v_new = vn;
            }
            const next_kn = try concatSeq(dkv.k_new, k_rope, 2, s);
            cmm.freeArr(&dkv.k_new);
            dkv.k_new = next_kn;
            const next_vn = try concatSeq(dkv.v_new, v_t, 2, s);
            cmm.freeArr(&dkv.v_new);
            dkv.v_new = next_vn;
        }
        if (prev_new == 0 and seq_len == 1 and tree_level == 0) {
            cmm.freeArr(&dkv.k0);
            cmm.freeArr(&dkv.v0);
            cmm.freeArr(&dkv.qsa_k0);
            dkv.k0 = try cmm.cloneArr(k_rope);
            dkv.v0 = try cmm.cloneArr(v_t);
            if (k_raw_unused.ctx != null) {
                dkv.qsa_k0 = k_raw_unused;
                k_raw_unused = .{ .ctx = null };
            }
        }

        const hist_k_opt: ?Array = if (dkv.hist_k.ctx != null) dkv.hist_k else null;
        const hist_v_opt: ?Array = if (dkv.hist_v.ctx != null) dkv.hist_v else null;
        const sq: usize = @intCast(seq_len);
        const new_rows: c_int = prev_new + seq_len;
        var anc_masks: [max_tree_nodes]u32 = @splat(0);
        for (0..sq) |r| {
            if (tree_level == 0) {
                anc_masks[r] = (@as(u32, 1) << @intCast(new_rows)) - 1;
            } else {
                var mask: u32 = 0;
                var cur: i32 = prev_new + @as(i32, @intCast(r));
                while (cur >= 0) {
                    mask |= (@as(u32, 1) << @intCast(cur));
                    cur = dkv.win_parents[@intCast(cur)];
                }
                anc_masks[r] = mask;
            }
        }

        if (qsa_blocks.ctx != null) {
            const nb_hist = @divTrunc(dkv.hist_len, ratio);
            const nb_tot = if (tree_level == 0) @divTrunc(dkv.hist_len + new_rows, ratio) else @divTrunc(dkv.hist_len + 1 + tree_level, ratio);
            const nb_blk_limit: c_int = if (nb_tot > nb_hist) nb_tot else 0;
            var owned_anc: Array = .{ .ctx = null };
            defer cmm.freeArr(&owned_anc);
            const anc_arr = if (tree_level == 0 and seq_len == 1 and new_rows >= 1 and new_rows <= max_tree_nodes)
                getLinearTreeArrays(@intCast(new_rows)).anc1
            else blk_anc: {
                owned_anc = mlx.mlx_array_new_data(&anc_masks, &[_]c_int{seq_len}, 1, .uint32);
                break :blk_anc owned_anc;
            };
            attn_out = try tnx.qsa.qsaGatherSdpaTreeExact(q_rope, hist_k_opt, hist_v_opt, dkv.k_new, dkv.v_new, qsa_blocks, anc_arr, dkv.hist_len, ratio, attn_scale, nb_blk_limit, s);
        } else if (use_step_list) {
            var k_parts: [max_tree_nodes + 1]Array = undefined;
            var v_parts: [max_tree_nodes + 1]Array = undefined;
            var np: usize = 0;
            if (dkv.hist_k.ctx != null) {
                k_parts[np] = dkv.hist_k;
                v_parts[np] = dkv.hist_v;
                np += 1;
            }
            for (0..dkv.step_cnt) |si| {
                k_parts[np] = dkv.step_ks[si];
                v_parts[np] = dkv.step_vs[si];
                np += 1;
            }
            const full_k = try concatList(k_parts[0..np], 2, s);
            defer _ = mlx.mlx_array_free(full_k);
            const full_v = try concatList(v_parts[0..np], 2, s);
            defer _ = mlx.mlx_array_free(full_v);
            attn_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
        } else {
            const full_k = try concatSeq(dkv.hist_k, dkv.k_new, 2, s);
            defer _ = mlx.mlx_array_free(full_k);
            const full_v = try concatSeq(dkv.hist_v, dkv.v_new, 2, s);
            defer _ = mlx.mlx_array_free(full_v);
            if (tree_level == 0 and seq_len == 1) {
                // Single-query linear draft step sees every key in `full_k`, so no mask tensor is needed.
                attn_out = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
            } else if (!(tree_level >= 1 and prev_new > 0)) {
                var used_ra = false;
                if (rowAttnFitsTg(h_count, kv_h, hd)) {
                    var depth_z: [max_tree_nodes]i32 = @splat(0);
                    var path_z: [max_tree_nodes]i32 = undefined;
                    for (0..sq) |r| path_z[r] = @intCast(r);
                    const d_arr = mlx.mlx_array_new_data(&depth_z, &[_]c_int{seq_len}, 1, .int32);
                    defer _ = mlx.mlx_array_free(d_arr);
                    const p_arr = mlx.mlx_array_new_data(&path_z, &[_]c_int{ seq_len, 1 }, 2, .int32);
                    defer _ = mlx.mlx_array_free(p_arr);
                    var ra_out = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&ra_out);
                    if (try row_attn.sdpa(&ra_out, q_rope, full_k, full_v, attn_scale, .{ .depth = d_arr, .path = p_arr, .max_depth = 0 }, s)) {
                        attn_out = ra_out;
                        ra_out = .{ .ctx = null };
                        used_ra = true;
                    } else {
                        cmm.freeArr(&ra_out);
                    }
                }
                if (!used_ra) {
                    attn_out = try denseTreeSdpa(q_rope, full_k, full_v, dkv.hist_len, mlx.getShape(dkv.k_new)[2], anc_masks[0..sq], attn_scale, s);
                }
            } else {
                // Arbitrary tree_level >= 1 (with prev_new > 0) dense fast path: pad `prev_new` dummy query rows at front so `row_attn.sdpa` covers exact tree `[0 .. w_tot)`.
                const w_tot: usize = @intCast(prev_new + seq_len);
                var used_ra = false;
                if (rowAttnFitsTg(h_count, kv_h, hd)) {
                    const pad_rows = prev_new;
                    var q_pad_zeros = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(q_pad_zeros);
                    try mlx.check(mlx.mlx_zeros(&q_pad_zeros, &[_]c_int{ 1, h_count, pad_rows, hd }, 4, mlx.mlx_array_dtype(q_rope), s));
                    const q_pad = try concatSeq(q_pad_zeros, q_rope, 2, s);
                    defer _ = mlx.mlx_array_free(q_pad);

                    const stride: usize = @intCast(tree_level + 1);
                    var depth_buf: [max_tree_nodes]i32 = @splat(0);
                    var path_buf: [max_tree_nodes * max_tree_nodes]i32 = @splat(0);
                    for (0..@as(usize, @intCast(pad_rows))) |r| {
                        depth_buf[r] = 0;
                        path_buf[r * stride] = @intCast(r);
                    }
                    for (0..sq) |r| {
                        const row = @as(usize, @intCast(pad_rows)) + r;
                        depth_buf[row] = tree_level;
                        var cur: i32 = @intCast(row);
                        var d_back: usize = stride;
                        while (d_back > 0) {
                            d_back -= 1;
                            path_buf[row * stride + d_back] = cur;
                            cur = dkv.win_parents[@intCast(cur)];
                        }
                    }
                    const d_arr = mlx.mlx_array_new_data(&depth_buf, &[_]c_int{@intCast(w_tot)}, 1, .int32);
                    defer _ = mlx.mlx_array_free(d_arr);
                    const p_arr = mlx.mlx_array_new_data(&path_buf, &[_]c_int{ @intCast(w_tot), @intCast(stride) }, 2, .int32);
                    defer _ = mlx.mlx_array_free(p_arr);
                    var ra_out = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&ra_out);
                    if (try row_attn.sdpa(&ra_out, q_pad, full_k, full_v, attn_scale, .{ .depth = d_arr, .path = p_arr, .max_depth = tree_level }, s)) {
                        defer cmm.freeArr(&ra_out);
                        var sl_out = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(sl_out);
                        try mlx.check(mlx.mlx_slice(&sl_out, ra_out, &[_]c_int{ 0, 0, pad_rows, 0 }, 4, &[_]c_int{ 1, h_count, @intCast(w_tot), hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                        attn_out = sl_out;
                        used_ra = true;
                    } else {
                        cmm.freeArr(&ra_out);
                    }
                }
                if (!used_ra) {
                    attn_out = try denseTreeSdpa(q_rope, full_k, full_v, dkv.hist_len, @intCast(w_tot), anc_masks[0..sq], attn_scale, s);
                }
            }
        }
    } else {
        const kv_view = try ms.head_kv.append(k_rope, v_t, s);
        defer _ = mlx.mlx_array_free(kv_view.k);
        defer _ = mlx.mlx_array_free(kv_view.v);

        if (qsa_blocks.ctx != null) {
            if (seq_len <= 8) {
                attn_out = try tnx.qsa.qsaGatherSdpaDecode(q_rope, kv_view.k, kv_view.v, qsa_blocks, kv_len, ratio, attn_scale, s);
            } else {
                attn_out = try tnx.qsa.qsaGatherSdpaPrefill(q_rope, kv_view.k, kv_view.v, qsa_blocks, cache_offset, ratio, attn_scale, s);
            }
        } else if (is_prefill) {
            if (try attn256.fusedSdpa256Prefill(s, q_rope, kv_view.k, kv_view.v, attn_scale, 0)) |fused| {
                attn_out = fused;
            } else if (try sdpa.splitCausalSdpa(s, q_rope, kv_view.k, kv_view.v, attn_scale)) |split_out| {
                attn_out = split_out;
            } else {
                attn_out = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpa.sdpaForceFused(q_rope, kv_view.k), s));
            }
        } else {
            attn_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
        }
    }

    if (j_all_fast.ctx != null) {
        const a_dt = mlx.mlx_array_dtype(attn_out);
        const out_dt: mlx.mlx_dtype = if (a_dt == .float32) .bfloat16 else a_dt;
        const xrot_dt = h8l.preRotatedDtype(&aw.o_proj, seq_len);
        const x_rot = try tnx.qwen4.epilogue.attnGateMulRot(attn_out, j_all_fast, h_count, seq_len, j_stride_fast, xrot_dt, s);
        defer _ = mlx.mlx_array_free(x_rot);
        return try h8l.matmulWithPreRotated(x_rot, &aw.o_proj, batch, seq_len, out_dt, s);
    }
    return attn.finishAttnOut(aw, attn_out, q_proj, gate, h_count, hd, batch, seq_len, s);
}

// ── MTP Head Forward ──

pub const ProjectMode = enum { none, last_row, all_rows };

pub const HeadOut = struct {
    logits: Array,
    stream: Array,
    top_lps: Array = .{ .ctx = null },

    pub fn deinit(self: *HeadOut) void {
        cmm.freeArr(&self.logits);
        cmm.freeArr(&self.stream);
        cmm.freeArr(&self.top_lps);
    }
};

fn headForwardImpl(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    angle_row_opt: ?Array,
    project: ProjectMode,
    greedy_only: bool,
    top_k: u32,
    suppress_mask: abi.Array,
) !HeadOut {
    const s = m.s;
    const c = m.config;
    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const sh = mlx.getShape(stream_prev);
    const batch: c_int = sh[0];
    const seq_len: c_int = sh[1];

    const cur_seq_off: usize = if (draft_kv) |dkv| dkv.seq_offset else ms.head_seq_offset;
    if (cur_seq_off == 0 and ms.head_pos_base < 0) ms.head_pos_base = pos_offset;
    if (pos_offset != ms.head_pos_base + @as(c_int, @intCast(cur_seq_off))) {
        return error.MtpPositionGap;
    }

    // 1. Embed token_ids -> [batch * seq_len, hidden], rmsNorm + fc_embedding.
    const m_tok: c_int = batch * seq_len;
    var owned_flat_ids: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_flat_ids);
    const flat_ids = if (mlx.mlx_array_ndim(token_ids) == 1) token_ids else blk_fi: {
        owned_flat_ids = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&owned_flat_ids, token_ids, &[_]c_int{m_tok}, 1, s));
        break :blk_fi owned_flat_ids;
    };
    var emb2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb2);
    try mlx.check(mlx.mlx_take_axis(&emb2, m.embed_w, flat_ids, 0, s));

    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    if (headNormRotEnabled() and batch == 1 and !mw.fc_hid_flat and
        mw.fc_emb == .hint8 and mw.fc_hid == .hint8 and
        h8l.preRotatedEligible(&mw.fc_emb, seq_len, s) and
        h8l.preRotatedEligibleOpts(&mw.fc_hid, hc_cnt * seq_len, false, s) and
        @rem(hidden, 256) == 0 and hc_cnt * hidden <= 8192 and
        mlx.mlx_array_dtype(stream_prev) == .bfloat16 and mlx.mlx_array_dtype(emb2) == .bfloat16 and
        mlx.streamIsGpu(s))
    {
        const emb_rot_dt = h8l.preRotatedDtype(&mw.fc_emb, seq_len);
        const hid_rot_dt = h8l.preRotatedDtypeOpts(&mw.fc_hid, hc_cnt * seq_len, false);
        const en_rot = try tnx.qwen4.epilogue.rmsNormRotH256(emb2, mw.pre_norm_emb, hidden, hidden, seq_len, c.rms_norm_eps, emb_rot_dt, s);
        defer _ = mlx.mlx_array_free(en_rot);
        const ep = try h8l.matmulWithPreRotated(en_rot, &mw.fc_emb, 1, seq_len, .bfloat16, s);
        defer _ = mlx.mlx_array_free(ep);

        const hn_rot = try tnx.qwen4.epilogue.rmsNormRotH256(stream_prev, mw.pre_norm_hid, hc_cnt * hidden, hidden, seq_len, c.rms_norm_eps, hid_rot_dt, s);
        defer _ = mlx.mlx_array_free(hn_rot);
        const hp3 = try h8l.matmulWithPreRotatedOpts(hn_rot, &mw.fc_hid, seq_len, hc_cnt, .bfloat16, false, s);
        defer _ = mlx.mlx_array_free(hp3);

        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        if (seq_len == 1) {
            try mlx.check(mlx.mlx_add(&x3, hp3, ep, s));
        } else {
            var ep3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ep3);
            try mlx.check(mlx.mlx_reshape(&ep3, ep, &[_]c_int{ seq_len, 1, hidden }, 3, s));
            try mlx.check(mlx.mlx_add(&x3, hp3, ep3, s));
        }
        try mlx.check(mlx.mlx_reshape(&h, x3, &[_]c_int{ 1, seq_len, hc_cnt * hidden }, 3, s));
    } else {
        const en = try cmm.rmsNorm(emb2, mw.pre_norm_emb, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(en);
        const ep = try h8l.matmul(en, &mw.fc_emb, null, s);
        defer _ = mlx.mlx_array_free(ep);

        // 2. Norm stream_prev -> [batch, seq_len, hc * hidden], apply fc_hidden, combine with ep.
        const hn = try cmm.rmsNorm(stream_prev, mw.pre_norm_hid, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(hn);

        if (mw.fc_hid_flat) {
            const hp_flat = try h8l.matmul(hn, &mw.fc_hid, null, s);
            defer _ = mlx.mlx_array_free(hp_flat);
            var ep3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ep3d);
            try mlx.check(mlx.mlx_reshape(&ep3d, ep, &[_]c_int{ batch, seq_len, hidden }, 3, s));
            var sum_h = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum_h);
            try mlx.check(mlx.mlx_add(&sum_h, hp_flat, ep3d, s));
            try mlx.check(mlx.mlx_tile(&h, sum_h, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        } else if (m_tok == 1) {
            // M=1 fast path: run fc_hidden in 2D [hc, hidden] and broadcast-add ep [1, hidden].
            var hn2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hn2);
            try mlx.check(mlx.mlx_reshape(&hn2, hn, &[_]c_int{ hc_cnt, hidden }, 2, s));
            const hp2 = try h8l.matmul(hn2, &mw.fc_hid, null, s);
            defer _ = mlx.mlx_array_free(hp2);
            var x2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x2);
            try mlx.check(mlx.mlx_add(&x2, hp2, ep, s));
            try mlx.check(mlx.mlx_reshape(&h, x2, &[_]c_int{ batch, seq_len, hc_cnt * hidden }, 3, s));
        } else {
            // Standard Qwen4-35B-A3B & qwen4_exp path: fc_hidden is [hidden, hidden], applied per HC stream.
            var hn3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hn3);
            try mlx.check(mlx.mlx_reshape(&hn3, hn, &[_]c_int{ m_tok, hc_cnt, hidden }, 3, s));
            const hp3 = try h8l.matmul(hn3, &mw.fc_hid, null, s);
            defer _ = mlx.mlx_array_free(hp3);
            var ep3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ep3);
            try mlx.check(mlx.mlx_reshape(&ep3, ep, &[_]c_int{ m_tok, 1, hidden }, 3, s));
            var x3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x3);
            try mlx.check(mlx.mlx_add(&x3, hp3, ep3, s));
            try mlx.check(mlx.mlx_reshape(&h, x3, &[_]c_int{ batch, seq_len, hc_cnt * hidden }, 3, s));
        }
    }

    var head_pend: ?hc.HcPending = null;
    defer if (head_pend) |*pd| pd.deinit();

    // 3. One full-attention + MoE hyper-connected decoder layer.
    var pre_a = try hc.hcReadPending(c, &h, &mw.hc_attn, m.ones_hidden, batch, seq_len, &head_pend, s);
    defer pre_a.deinit();
    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
    if (project == .none and draft_kv == null) {
        const unused = try headAttnForward(m, &mw.self_attn, ms, null, true, pre_a.mixed, a_rot_opt, angle_row_opt, pos_offset, batch, seq_len, s);
        cmm.freeArr(&h);
        if (unused.ctx != null) _ = mlx.mlx_array_free(unused);
        ms.head_seq_offset += @intCast(seq_len);
        return .{ .logits = .{ .ctx = null }, .stream = .{ .ctx = null } };
    }
    const attn_out = try headAttnForward(m, &mw.self_attn, ms, draft_kv, false, pre_a.mixed, a_rot_opt, angle_row_opt, pos_offset, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(attn_out);
    try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, batch, seq_len, &mw.hc_mlp, &head_pend, s);

    var pre_m = try hc.hcReadPending(c, &h, &mw.hc_mlp, m.ones_hidden, batch, seq_len, &head_pend, s);
    defer pre_m.deinit();
    const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
    const mlp_out = try h8m.forwardWithRot(c, &mw.moe, pre_m.mixed, m_rot_opt, s);
    defer _ = mlx.mlx_array_free(mlp_out);
    if (project != .none) {
        try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, batch, seq_len, &mw.mixer, &head_pend, s);
    } else {
        const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, batch, seq_len, s);
        cmm.freeArr(&h);
        h = next_h;
    }

    if (draft_kv) |dkv| {
        dkv.seq_offset += 1;
    } else {
        ms.head_seq_offset += @intCast(seq_len);
    }

    if (project == .none) {
        return .{ .logits = .{ .ctx = null }, .stream = h };
    }

    if (project == .last_row and seq_len > 1) {
        try hc.hcFlush(c, &h, batch, seq_len, &head_pend, s);
    }
    var mix_in = h;
    var mix_owned = false;
    defer if (mix_owned) cmm.freeArr(&mix_in);
    var out_seq: c_int = seq_len;
    if (project == .last_row and seq_len > 1) {
        var last_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(last_sl);
        try mlx.check(mlx.mlx_slice(&last_sl, h, &[_]c_int{ 0, seq_len - 1, 0 }, 3, &[_]c_int{ batch, seq_len, hc_cnt * hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        mix_in = last_sl;
        mix_owned = true;
        out_seq = 1;
    }

    var mix = if (mix_owned)
        try hc.hcRead(c, &mw.mixer, mix_in, m.ones_hidden, batch, out_seq, s)
    else blk_mx: {
        const r = try hc.hcReadPending(c, &h, &mw.mixer, m.ones_hidden, batch, out_seq, &head_pend, s);
        mix_in = h;
        break :blk_mx r;
    };
    defer mix.deinit();
    var det_t: u64 = 0;
    if (tl_mtp_detail) |det| {
        if (draft_kv != null and tl_detail_step < 8) {
            _ = mlx.mlx_array_eval(mix.mixed);
            det_t = mtpProfNowNs();
        } else {
            _ = det;
        }
    }
    var top_lps_arr: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&top_lps_arr);
    const out_arr = if (greedy_only) blk_g: {
        const sm_opt: ?Array = if (suppress_mask.ctx != null) .{ .ctx = suppress_mask.ctx } else null;
        if (m.draft_lm_head_q2) |*q2w| {
            if (draftLmNorerankEnabled()) {
                if (try h8l.greedyArgmaxQ2G64Fast(mix.mixed, q2w, @intCast(c.vocab_size), sm_opt, s)) |pick| {
                    break :blk_g pick;
                }
            }
            if (try h8l.greedyArgmaxQ2G64RerankHint8(mix.mixed, q2w, &m.lm_head, @intCast(c.vocab_size), sm_opt, s)) |pick| {
                break :blk_g pick;
            }
        }
        if (m.draft_lm_head_q4) |*qw| {
            if (try h8l.greedyArgmaxQ4G64(mix.mixed, qw, @intCast(c.vocab_size), sm_opt, s)) |pick| {
                break :blk_g pick;
            }
        }
        if (try h8l.greedyArgmaxHint8(mix.mixed, &m.lm_head, sm_opt, s)) |pick| {
            break :blk_g pick;
        }
        const logits2 = try h8l.matmulTo2d(mix.mixed, &m.lm_head, null, s);
        defer _ = mlx.mlx_array_free(logits2);
        break :blk_g try greedyArgmaxBatch(logits2, suppress_mask, s);
    } else blk_l: {
        if (top_k >= 1 and top_k <= 8) {
            const sm_opt: ?Array = if (suppress_mask.ctx != null) .{ .ctx = suppress_mask.ctx } else null;
            if (m.draft_lm_head_q2) |*q2w| {
                if (try h8l.topKQ2G64RerankHint8(mix.mixed, q2w, &m.lm_head, @intCast(c.vocab_size), @intCast(top_k), sm_opt, s)) |res| {
                    top_lps_arr = res.logprobs;
                    break :blk_l res.ids;
                }
            }
            if (m.draft_lm_head_q4) |*qw| {
                if (try h8l.topKQ4G64(mix.mixed, qw, @intCast(c.vocab_size), @intCast(top_k), sm_opt, s)) |res| {
                    top_lps_arr = res.logprobs;
                    break :blk_l res.ids;
                }
            }
        }
        const logits2 = try h8l.matmulTo2d(mix.mixed, &m.lm_head, null, s);
        errdefer _ = mlx.mlx_array_free(logits2);
        break :blk_l logits2;
    };

    // Keep last-row stream [1, 1, hc*hidden] when project == .last_row and seq_len > 1.
    if (det_t != 0) {
        if (tl_mtp_detail) |det| {
            _ = mlx.mlx_array_eval(out_arr);
            det.step_lm_ns[tl_detail_step] = mtpProfNowNs() - det_t;
        }
    }
    if (mix_owned) {
        const ret_stream = mix_in;
        mix_owned = false;
        cmm.freeArr(&h);
        return .{ .logits = out_arr, .stream = ret_stream, .top_lps = top_lps_arr };
    }
    return .{ .logits = out_arr, .stream = h, .top_lps = top_lps_arr };
}

/// Run 1 forward of the MTP head over `stream_prev [1, S, hc * hidden]` paired with `token_ids [1, S]` at `pos_offset`.
pub fn headForward(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    project: ProjectMode,
) !HeadOut {
    return headForwardImpl(m, mw, ms, null, stream_prev, token_ids, pos_offset, null, project, false, 0, .{ .ctx = null });
}

fn headForwardGreedy(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    angle_row_opt: ?Array,
    suppress_mask: abi.Array,
) !HeadOut {
    return headForwardImpl(m, mw, ms, draft_kv, stream_prev, token_ids, pos_offset, angle_row_opt, .last_row, true, 0, suppress_mask);
}

fn headForwardLogits(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    keep_stream: bool,
) !HeadOut {
    var out = try headForwardImpl(m, mw, ms, draft_kv, stream_prev, token_ids, pos_offset, null, .all_rows, false, 0, .{ .ctx = null });
    if (!keep_stream) cmm.freeArr(&out.stream);
    return out;
}

const TopKLazyOut = struct {
    idx: Array = .{ .ctx = null },
    lps: Array = .{ .ctx = null },
    stream: Array = .{ .ctx = null },

    fn deinit(self: *TopKLazyOut) void {
        cmm.freeArr(&self.idx);
        cmm.freeArr(&self.lps);
        cmm.freeArr(&self.stream);
    }
};

fn headForwardTopKLazy(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    angle_row_opt: ?Array,
    keep_stream: bool,
    top_k: u32,
    suppress_mask: abi.Array,
) !TopKLazyOut {
    const s = m.s;
    const vocab: u32 = @intCast(m.config.vocab_size);
    const k_eff: u32 = @min(top_k, vocab);
    var out = try headForwardImpl(m, mw, ms, draft_kv, stream_prev, token_ids, pos_offset, angle_row_opt, .all_rows, false, k_eff, suppress_mask);
    errdefer out.deinit();
    if (!keep_stream) cmm.freeArr(&out.stream);

    if (out.top_lps.ctx != null) {
        return .{ .idx = out.logits, .lps = out.top_lps, .stream = out.stream };
    }
    const lazy = try topKLogProbsLazy(out.logits, k_eff, suppress_mask, s);
    cmm.freeArr(&out.logits);
    return .{ .idx = lazy.idx, .lps = lazy.lps, .stream = out.stream };
}

fn headForwardTopK(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    draft_kv: ?*DraftHeadKv,
    stream_prev: Array,
    token_ids: Array,
    pos_offset: c_int,
    angle_row_opt: ?Array,
    keep_stream: bool,
    top_k: u32,
    suppress_mask: abi.Array,
    out_buf: []TopKCandidate,
) !Array {
    const s = m.s;
    const vocab: u32 = @intCast(m.config.vocab_size);
    const k_eff: u32 = @min(top_k, vocab);
    var res = try headForwardTopKLazy(m, mw, ms, draft_kv, stream_prev, token_ids, pos_offset, angle_row_opt, keep_stream, k_eff, suppress_mask);
    errdefer res.deinit();
    try extractTopKCandidates(res.idx, res.lps, k_eff, out_buf, s);
    cmm.freeArr(&res.idx);
    cmm.freeArr(&res.lps);
    return res.stream;
}

// ── Trunk observation during prefill / plain decode ──

/// Update MTP head history from a trunk forward's pre-mixer stream `h_stream [1, seq_len, hc * hidden]`
/// and token array `ids_arr [1, seq_len]` at trunk position `offset`.
fn observeTrunkNow(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    h_stream: Array,
    ids_arr: Array,
    offset: c_int,
    seq_len: c_int,
) !void {
    if (seq_len <= 0) return;
    const s = m.s;
    const sh = mlx.getShape(h_stream);
    const batch = sh[0];
    const width = sh[2];
    const st3 = [_]c_int{ 1, 1, 1 };

    if (offset == 0) ms.reset();

    if (offset > 0 and ms.has_last_stream and ms.last_pos + 1 == @as(u64, @intCast(offset))) {
        const stream_in = if (seq_len == 1)
            try cmm.cloneArr(ms.last_stream)
        else blk: {
            var h_head = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_head);
            try mlx.check(mlx.mlx_slice(&h_head, h_stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len - 1, width }, 3, &st3, 3, s));
            break :blk try concatSeq(ms.last_stream, h_head, 1, s);
        };
        defer _ = mlx.mlx_array_free(stream_in);

        var out = try headForward(m, mw, ms, stream_in, ids_arr, offset, .none);
        out.deinit();
    } else {
        if (offset != 0) ms.reset();
        if (seq_len > 1) {
            var h_head = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h_head);
            try mlx.check(mlx.mlx_slice(&h_head, h_stream, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len - 1, width }, 3, &st3, 3, s));
            var tok_tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tok_tail);
            try mlx.check(mlx.mlx_slice(&tok_tail, ids_arr, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ batch, seq_len }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var out = try headForward(m, mw, ms, h_head, tok_tail, offset + 1, .none);
            out.deinit();
        }
    }

    var last_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last_sl);
    try mlx.check(mlx.mlx_slice(&last_sl, h_stream, &[_]c_int{ 0, seq_len - 1, 0 }, 3, &[_]c_int{ batch, seq_len, width }, 3, &st3, 3, s));
    const owned_last = try detachCopy(s, last_sl);
    cmm.freeArr(&ms.last_stream);
    ms.last_stream = owned_last;
    // Every array the head keeps, its QSA layer's whole held set included, is evaluated here.
    var ev_buf: [9]Array = undefined;
    var ev_n: usize = 0;
    const held_q = ms.head_qsa.layer.heldArrays();
    const own = [_]Array{ owned_last, ms.head_kv.k_buf, ms.head_kv.v_buf };
    for (&[_][]const Array{ &own, &held_q }) |group| {
        for (group) |a| {
            if (a.ctx == null) continue;
            ev_buf[ev_n] = a;
            ev_n += 1;
        }
    }
    evalAsyncSlice(ev_buf[0..ev_n]);
    ms.last_pos = @intCast(offset + seq_len - 1);
    ms.has_last_stream = true;
}

pub fn flushPendingObserve(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
) !void {
    if (ms.pending_obs_len == 0) return;
    const n: usize = ms.pending_obs_len;
    var local = ms.pending_obs;
    ms.pending_obs = @splat(.{});
    ms.pending_obs_len = 0;
    defer for (0..n) |pi| {
        cmm.freeArr(&local[pi].h_stream);
        cmm.freeArr(&local[pi].ids_arr);
    };
    for (0..n) |pi| {
        try observeTrunkNow(m, mw, ms, local[pi].h_stream, local[pi].ids_arr, local[pi].offset, local[pi].seq_len);
    }
}

pub fn observeTrunk(
    m: *const load_mod.LoadedModel,
    mw: *const MtpWeights,
    ms: *MtpSlotState,
    h_stream: Array,
    ids_arr: Array,
    offset: c_int,
    seq_len: c_int,
) !void {
    if (!mtpDeferObserveEnabled()) {
        return observeTrunkNow(m, mw, ms, h_stream, ids_arr, offset, seq_len);
    }
    if (seq_len <= 0) return;
    if (offset == 0) ms.reset();
    if (seq_len > 1 or ms.pending_obs_len > 0) {
        if (ms.pending_obs_len >= ms.pending_obs.len) {
            try flushPendingObserve(m, mw, ms);
        }
        const h_clone = try cmm.cloneArr(h_stream);
        errdefer _ = mlx.mlx_array_free(h_clone);
        const id_clone = try cmm.cloneArr(ids_arr);
        ms.pending_obs[ms.pending_obs_len] = .{
            .h_stream = h_clone,
            .ids_arr = id_clone,
            .offset = offset,
            .seq_len = seq_len,
        };
        ms.pending_obs_len += 1;
        return;
    }
    return observeTrunkNow(m, mw, ms, h_stream, ids_arr, offset, seq_len);
}

// ── Self-contained trunk verify forward with GDN / PLE / QSA state captures ──

fn computeGdnGate(a_log: Array, a_proj: Array, dt_bias: Array, out_dtype: mlx.mlx_dtype, s: Stream) !Array {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var dt32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dt32);
    var alog32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(alog32);
    try mlx.check(mlx.mlx_astype(&a32, a_proj, .float32, s));
    try mlx.check(mlx.mlx_astype(&dt32, dt_bias, .float32, s));
    try mlx.check(mlx.mlx_astype(&alog32, a_log, .float32, s));

    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, a32, dt32, s));

    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    var sp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp);
    try mlx.check(mlx.mlx_logaddexp(&sp, zero, sum, s));

    var exp_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(exp_a);
    try mlx.check(mlx.mlx_exp(&exp_a, alog32, s));

    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, exp_a, sp, s));

    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, prod, s));

    var g32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g32);
    try mlx.check(mlx.mlx_exp(&g32, neg, s));

    if (out_dtype == .float32) return try cmm.cloneArr(g32);
    var g_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g_out);
    try mlx.check(mlx.mlx_astype(&g_out, g32, out_dtype, s));
    return g_out;
}

fn gdnVerifyLayer(
    c: *const cfg_mod.Config,
    gw: *const gdn.GdnWeights,
    sc: *gdn.GdnScratch,
    x: Array,
    x_rot_opt: ?Array,
    pre_j_all_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    batch: c_int,
    seq_len: c_int,
    tree: *const TreeSpec,
    is_linear: bool,
    tree_table_arr: Array,
    s: Stream,
    conv_input_out: *Array,
    prework_out: *gdn_dec.Prework,
    ssm_zero_out: *Array,
    fb_ssm_out: *Array,
    fb_conv_out: *Array,
    final_ssm_out: *Array,
    final_conv_out: *Array,
) !Array {
    if (sc.q_scale.ctx == null) try gdn.ensureScratch(c, sc, s);

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = key_dim * 2 + value_dim;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;

    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x.ctx, batch * seq_len, @intCast(c.hidden_size), xr);

    const st3_j = [_]c_int{ 1, 1, 1 };
    var j_all: Array = .{ .ctx = null };
    var qkv_owned: Array = .{ .ctx = null };
    var z_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&j_all);
    defer cmm.freeArr(&qkv_owned);
    defer cmm.freeArr(&z_owned);

    var ab_all: Array = .{ .ctx = null };
    var a_owned: Array = .{ .ctx = null };
    var b_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&ab_all);
    defer cmm.freeArr(&a_owned);
    defer cmm.freeArr(&b_owned);

    var use_fused_ab = false;
    var j_is_2d = false;
    var pre_z: Array = undefined;
    var pre_z_off: c_int = 0;
    var pre_z_stride: c_int = value_dim;
    var det_t: u64 = if (tl_mtp_detail != null) mtpProfNowNs() else 0;
    const can_fused_ab = !g_force_gdn_rotab_strided_for_test and
        gdnStridedVerifyEnabled() and
        gw.joined_qkvz != null and
        gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        batch == 1 and nkeep == 3 and tree_table_arr.ctx != null and mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(x) == .bfloat16 and
        @rem(c.hidden_size, 8) == 0 and
        seq_len >= 1 and (if (is_linear) seq_len <= 32 else seq_len <= 16);
    if (pre_j_all_opt) |pj| {
        j_all = try cmm.cloneArr(pj);
        j_is_2d = (mlx.mlx_array_ndim(j_all) == 2);
        pre_z = j_all;
        pre_z_off = conv_dim;
        pre_z_stride = conv_dim + value_dim;
        if (tl_mtp_detail) |det| {
            det.gdn_qkvz_ns += MtpDetailStats.mark(&[_]Array{j_all}, &det_t);
        }
        use_fused_ab = can_fused_ab and j_all.ctx != null and mlx.mlx_array_dtype(j_all) == .bfloat16;
        if (!use_fused_ab) {
            if (j_is_2d) {
                var j3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(j3);
                try mlx.check(mlx.mlx_reshape(&j3, j_all, &[_]c_int{ batch, seq_len, conv_dim + value_dim }, 3, s));
                cmm.freeArr(&j_all);
                j_all = j3;
                pre_z = j_all;
                j_is_2d = false;
            }
            if (gw.joined_ab) |*jab| {
                ab_all = try h8l.matmul(x, jab, &ac, s);
            } else {
                a_owned = try h8l.matmul(x, &gw.in_proj_a, &ac, s);
                b_owned = try h8l.matmul(x, &gw.in_proj_b, &ac, s);
            }
            if (tl_mtp_detail) |det| {
                det.gdn_ab_ns += MtpDetailStats.mark(&[_]Array{ ab_all, a_owned, b_owned }, &det_t);
            }
        }
    } else if (!can_fused_ab and gdn.gdnRotAbEnabled() and mlx.streamIsGpu(s) and batch == 1 and
        seq_len >= 1 and seq_len <= tnx.hint8_gemv.max_m and x_rot_opt == null and
        mlx.mlx_array_dtype(x) == .bfloat16 and gw.joined_qkvz != null and gw.joined_qkvz.? == .hint8 and
        h8l.preRotatedEligible(&gw.joined_qkvz.?, seq_len, s) and gw.joined_ab != null and gw.joined_ab.? == .bf16 and
        @rem(hv, 8) == 0 and @rem(c.hidden_size, 256) == 0 and c.hidden_size <= 4096)
    {
        const jq = &gw.joined_qkvz.?;
        const xrot_dt = h8l.preRotatedDtype(jq, seq_len);
        var rab = try tnx.qwen4.epilogue.gdnRotAndAb(x, gw.joined_ab.?.bf16, seq_len, @intCast(c.hidden_size), hv, xrot_dt, s);
        defer rab.deinit();
        if (tl_mtp_detail) |det| {
            det.gdn_ab_ns += MtpDetailStats.mark(&[_]Array{ rab.x_rot, rab.a_out, rab.b_out }, &det_t);
        }
        j_all = try h8l.matmulWithPreRotated(rab.x_rot, jq, batch, seq_len, .bfloat16, s);
        a_owned = rab.a_out;
        rab.a_out = .{ .ctx = null };
        b_owned = rab.b_out;
        rab.b_out = .{ .ctx = null };
        pre_z = j_all;
        pre_z_off = conv_dim;
        pre_z_stride = conv_dim + value_dim;
        if (tl_mtp_detail) |det| {
            det.gdn_qkvz_ns += MtpDetailStats.mark(&[_]Array{j_all}, &det_t);
        }
    } else {
        var x_2d_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&x_2d_owned);
        if (gw.joined_qkvz) |*jq| {
            if (can_fused_ab and jq.* == .hint8) {
                const hidden: c_int = @intCast(c.hidden_size);
                if (x_rot_opt == null and standardHint8DecodeEligible(jq, seq_len, s) and jq.hint8.cols == @as(u32, @intCast(hidden))) {
                    const x_2d: Array = if (mlx.mlx_array_ndim(x) == 2) x else blk_x2f: {
                        x_2d_owned = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_reshape(&x_2d_owned, x, &[_]c_int{ seq_len, hidden }, 2, s));
                        break :blk_x2f x_2d_owned;
                    };
                    const hw = &jq.hint8;
                    if (gemvFuseRotEnabled() and tnx.hint8_gemv.refusal(x_2d, hw.q, hw.s, .bfloat16) == null) {
                        j_all = try tnx.hint8_decode.gemvHint8Fused(x_2d, hw.q, hw.s, .bfloat16, s);
                    } else {
                        const rot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
                        const x_rot = try tnx.rotateHint8XWithDtype(x_2d, rot_dt, s);
                        defer _ = mlx.mlx_array_free(x_rot);
                        const nsg: c_int = if (hw.rows <= 512) 2 else 4;
                        j_all = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, hw.q, hw.s, .bfloat16, nsg, s);
                    }
                } else {
                    const x_in_2d: Array = if (mlx.mlx_array_ndim(x) == 2) x else blk_x2: {
                        if (x_rot_opt == null) break :blk_x2 x;
                        x_2d_owned = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_reshape(&x_2d_owned, x, &[_]c_int{ seq_len, hidden }, 2, s));
                        break :blk_x2 x_2d_owned;
                    };
                    const ac_use: ?*h8l.ActCache = if (x_rot_opt) |xr| blk_ac: {
                        try ac.seedRot(x_in_2d.ctx, seq_len, hidden, xr);
                        break :blk_ac &ac;
                    } else null;
                    j_all = try h8l.matmulTo2d(x_in_2d, jq, ac_use, s);
                }
                j_is_2d = true;
            } else {
                j_all = try h8l.matmul(x, jq, &ac, s);
            }
            pre_z = j_all;
            pre_z_off = conv_dim;
            pre_z_stride = conv_dim + value_dim;
        } else {
            qkv_owned = try h8l.matmul(x, &gw.in_proj_qkv, &ac, s);
            z_owned = try h8l.matmul(x, &gw.in_proj_z, &ac, s);
            pre_z = z_owned;
        }
        if (tl_mtp_detail) |det| {
            det.gdn_qkvz_ns += MtpDetailStats.mark(&[_]Array{ j_all, qkv_owned, z_owned }, &det_t);
        }

        use_fused_ab = can_fused_ab and j_all.ctx != null and mlx.mlx_array_dtype(j_all) == .bfloat16;

        if (!use_fused_ab) {
            if (j_is_2d) {
                var j3 = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(j3);
                try mlx.check(mlx.mlx_reshape(&j3, j_all, &[_]c_int{ batch, seq_len, conv_dim + value_dim }, 3, s));
                cmm.freeArr(&j_all);
                j_all = j3;
                pre_z = j_all;
            }
            if (gw.joined_ab) |*jab| {
                ab_all = try h8l.matmul(x, jab, &ac, s);
            } else {
                a_owned = try h8l.matmul(x, &gw.in_proj_a, &ac, s);
                b_owned = try h8l.matmul(x, &gw.in_proj_b, &ac, s);
            }
            if (tl_mtp_detail) |det| {
                det.gdn_ab_ns += MtpDetailStats.mark(&[_]Array{ ab_all, a_owned, b_owned }, &det_t);
            }
        }
    }

    const ensureQkv = struct {
        fn getQkv(qkv_o: *Array, j: Array, b: c_int, seq: c_int, cdim: c_int, st: Stream) !Array {
            if (qkv_o.ctx != null) return qkv_o.*;
            qkv_o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(qkv_o, j, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b, seq, cdim }, 3, &st3_j, 3, st));
            return qkv_o.*;
        }
        fn getZ(z_o: *Array, j: Array, b: c_int, seq: c_int, cdim: c_int, vdim: c_int, st: Stream) !Array {
            if (z_o.ctx != null) return z_o.*;
            z_o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(z_o, j, &[_]c_int{ 0, 0, cdim }, 3, &[_]c_int{ b, seq, cdim + vdim }, 3, &st3_j, 3, st));
            return z_o.*;
        }
        fn getA(a_o: *Array, ab: Array, b: c_int, seq: c_int, h_v: c_int, st: Stream) !Array {
            if (a_o.ctx != null) return a_o.*;
            a_o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(a_o, ab, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b, seq, h_v }, 3, &st3_j, 3, st));
            return a_o.*;
        }
        fn getB(b_o: *Array, ab: Array, b: c_int, seq: c_int, h_v: c_int, st: Stream) !Array {
            if (b_o.ctx != null) return b_o.*;
            b_o.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(b_o, ab, &[_]c_int{ 0, 0, h_v }, 3, &[_]c_int{ b, seq, 2 * h_v }, 3, &st3_j, 3, st));
            return b_o.*;
        }
    };

    const conv_in_raw = cache_ops.state(cache, layer, .conv);
    var conv_in_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&conv_in_owned);
    const conv_in: Array = if (conv_in_raw.ctx != null)
        .{ .ctx = conv_in_raw.ctx }
    else blk_cz: {
        conv_in_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&conv_in_owned, &[_]c_int{ batch, nkeep, conv_dim }, 3, .bfloat16, s));
        break :blk_cz conv_in_owned;
    };

    const ssm_in_raw = cache_ops.state(cache, layer, .ssm);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    var ssm_in_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&ssm_in_owned);
    const ssm_in: Array = if (ssm_in_raw.ctx != null)
        .{ .ctx = ssm_in_raw.ctx }
    else blk_sz: {
        ssm_in_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&ssm_in_owned, &[_]c_int{ batch, hv, dv, dk }, 4, state_dt, s));
        ssm_zero_out.* = try cmm.cloneArr(ssm_in_owned);
        break :blk_sz ssm_in_owned;
    };

    const a_log_use = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;
    var rec_y: Array = .{ .ctx = null };
    defer cmm.freeArr(&rec_y);

    if (use_fused_ab) {
        const can_superfuse = gdnVerifySuperfuseEnabled() and
            batch == 1 and dv == 128 and dk == 128 and @rem(hv, 2) == 0 and hv >= 2 and
            (is_linear or (treeVerifyV2Enabled() and gdn.gdnDecode1DispEnabled() and seq_len <= 16) or (seq_len <= 8 and (gdn.gdnDecode1DispEnabled() or !c.ssm_state_f32))) and
            @rem(conv_dim, 4) == 0 and @rem(pre_z_stride, 4) == 0 and
            h8l.preRotatedEligible(&gw.out_proj, batch * seq_len, s);
        if (can_superfuse) {
            const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, batch * seq_len);
            const out_dt: mlx.mlx_dtype = .bfloat16;
            const use_1disp = gdn.gdnDecode1DispEnabled() and seq_len <= 16;
            const use_final_state = use_1disp and is_linear and gdnStateFastCommitEnabled();
            var rec_x_rot: Array = .{ .ctx = null };
            defer cmm.freeArr(&rec_x_rot);
            if (use_final_state) {
                if (!g_gdn_verify_1disp_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged gdnVerifyTreeSingleDispatchWithFinalState 1-dispatch fusion (M={d}, linear={any})\n", .{ seq_len, is_linear });
                }
                const rec_fin = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatchWithFinalState(
                    j_all,
                    x,
                    gw.joined_ab.?.bf16,
                    conv_in,
                    ssm_in,
                    gw.conv1d_w,
                    a_log_use,
                    gw.dt_bias,
                    sc.q_scale,
                    sc.k_scale,
                    tree_table_arr,
                    gw.norm_w,
                    c.rms_norm_eps,
                    hk,
                    hv,
                    dk,
                    dv,
                    seq_len,
                    is_linear,
                    xrot_dt,
                    s,
                );
                rec_x_rot = rec_fin.x_rot;
                conv_input_out.* = rec_fin.conv_input;
                prework_out.* = .{ .k = rec_fin.k, .v = rec_fin.v, .gb = rec_fin.gb };
                final_conv_out.* = rec_fin.conv_out;
                final_ssm_out.* = rec_fin.state_out;
            } else if (use_1disp) {
                if (!g_gdn_verify_1disp_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged gdnVerifyTreeSingleDispatch 1-dispatch fusion (M={d}, linear={any})\n", .{ seq_len, is_linear });
                }
                const rec_rot = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(
                    j_all,
                    x,
                    gw.joined_ab.?.bf16,
                    conv_in,
                    ssm_in,
                    gw.conv1d_w,
                    a_log_use,
                    gw.dt_bias,
                    sc.q_scale,
                    sc.k_scale,
                    tree_table_arr,
                    gw.norm_w,
                    c.rms_norm_eps,
                    hk,
                    hv,
                    dk,
                    dv,
                    seq_len,
                    is_linear,
                    xrot_dt,
                    s,
                );
                rec_x_rot = rec_rot.x_rot;
                conv_input_out.* = rec_rot.conv_input;
                prework_out.* = .{ .k = rec_rot.k, .v = rec_rot.v, .gb = rec_rot.gb };
            } else {
                if (!g_gdn_verify_superfuse_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged gdnVerifyTreeFusedAbNormGateRot superfusion (M={d}, linear={any})\n", .{ seq_len, is_linear });
                }
                const rec_rot = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAbNormGateRot(
                    j_all,
                    x,
                    gw.joined_ab.?.bf16,
                    conv_in,
                    ssm_in,
                    gw.conv1d_w,
                    a_log_use,
                    gw.dt_bias,
                    sc.q_scale,
                    sc.k_scale,
                    tree_table_arr,
                    gw.norm_w,
                    c.rms_norm_eps,
                    hk,
                    hv,
                    dk,
                    dv,
                    seq_len,
                    is_linear,
                    xrot_dt,
                    s,
                );
                rec_x_rot = rec_rot.x_rot;
                conv_input_out.* = rec_rot.conv_input;
                prework_out.* = .{ .k = rec_rot.k, .v = rec_rot.v, .gb = rec_rot.gb };
            }
            if (tl_mtp_detail) |det| {
                det_t = mtpProfNowNs();
                det.gdn_core_ns += MtpDetailStats.mark(&[_]Array{rec_x_rot}, &det_t);
            }
            const g_out = try matmulStandardHint8PreRotated2d(rec_x_rot, &gw.out_proj, batch, seq_len, out_dt, s);
            if (tl_mtp_detail) |det| det.gdn_out_ns += MtpDetailStats.mark(&[_]Array{g_out}, &det_t);
            return g_out;
        }
        if (j_is_2d) {
            var j3 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(j3);
            try mlx.check(mlx.mlx_reshape(&j3, j_all, &[_]c_int{ batch, seq_len, conv_dim + value_dim }, 3, s));
            cmm.freeArr(&j_all);
            j_all = j3;
            pre_z = j_all;
            j_is_2d = false;
        }
        if (!g_gdn_fused_ab_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged gdnVerifyTreeFusedAb (M={d}, linear={any})\n", .{ seq_len, is_linear });
        }
        const rec = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAb(
            j_all,
            x,
            gw.joined_ab.?.bf16,
            conv_in,
            ssm_in,
            gw.conv1d_w,
            a_log_use,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            tree_table_arr,
            hk,
            hv,
            dk,
            dv,
            seq_len,
            is_linear,
            s,
        );
        rec_y = rec.y;
        conv_input_out.* = rec.conv_input;
        prework_out.* = .{ .k = rec.k, .v = rec.v, .gb = rec.gb };
    } else if (gdnStridedVerifyEnabled() and gw.joined_qkvz != null and j_all.ctx != null and
        (ab_all.ctx != null or (a_owned.ctx != null and b_owned.ctx != null)) and
        batch == 1 and nkeep == 3 and tree_table_arr.ctx != null and mlx.streamIsGpu(s))
    {
        const ab_packed = ab_all.ctx != null;
        const can_1disp_strided = gdnVerifySuperfuseEnabled() and gdn.gdnDecode1DispEnabled() and
            dv == 128 and dk == 128 and @rem(hv, 2) == 0 and hv >= 2 and
            seq_len >= 1 and seq_len <= 16 and
            (is_linear or seq_len <= 8 or (treeVerifyV2Enabled() and seq_len <= 16)) and
            @rem(conv_dim, 4) == 0 and @rem(pre_z_stride, 4) == 0 and
            h8l.preRotatedEligible(&gw.out_proj, batch * seq_len, s);
        if (can_1disp_strided) {
            if (!g_gdn_verify_1disp_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged gdnVerifyTreeStridedSingleDispatch 1-dispatch fusion (M={d}, linear={any}, ab_packed={any})\n", .{ seq_len, is_linear, ab_packed });
            }
            const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, batch * seq_len);
            const j_dt = mlx.mlx_array_dtype(j_all);
            const out_dt: mlx.mlx_dtype = if (j_dt == .float32) .bfloat16 else j_dt;
            const a_src = if (ab_packed) ab_all else a_owned;
            const b_src = if (ab_packed) ab_all else b_owned;
            const ab_str: c_int = if (ab_packed) 2 * hv else hv;
            const b_off: c_int = if (ab_packed) hv else 0;
            const rec_rot = try tnx.qwen4.epilogue.gdnVerifyTreeStridedSingleDispatch(
                j_all,
                a_src,
                b_src,
                ab_str,
                0,
                b_off,
                conv_in,
                ssm_in,
                gw.conv1d_w,
                a_log_use,
                gw.dt_bias,
                sc.q_scale,
                sc.k_scale,
                tree_table_arr,
                gw.norm_w,
                c.rms_norm_eps,
                hk,
                hv,
                dk,
                dv,
                seq_len,
                is_linear,
                xrot_dt,
                s,
            );
            defer _ = mlx.mlx_array_free(rec_rot.x_rot);
            conv_input_out.* = rec_rot.conv_input;
            prework_out.* = .{ .k = rec_rot.k, .v = rec_rot.v, .gb = rec_rot.gb };
            if (tl_mtp_detail) |det| {
                det_t = mtpProfNowNs();
                det.gdn_core_ns += MtpDetailStats.mark(&[_]Array{rec_rot.x_rot}, &det_t);
            }
            const g_out = try matmulStandardHint8PreRotated2d(rec_rot.x_rot, &gw.out_proj, batch, seq_len, out_dt, s);
            if (tl_mtp_detail) |det| det.gdn_out_ns += MtpDetailStats.mark(&[_]Array{g_out}, &det_t);
            return g_out;
        }
        if (!g_gdn_strided_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged gdnVerifyTreeStrided (M={d}, linear={any}, ab_packed={any})\n", .{ seq_len, is_linear, ab_packed });
        }
        const rec = if (ab_packed)
            try tnx.qwen4.epilogue.gdnVerifyTreePackedAb(
                j_all,
                ab_all,
                conv_in,
                ssm_in,
                gw.conv1d_w,
                a_log_use,
                gw.dt_bias,
                sc.q_scale,
                sc.k_scale,
                tree_table_arr,
                hk,
                hv,
                dk,
                dv,
                seq_len,
                is_linear,
                s,
            )
        else
            try tnx.qwen4.epilogue.gdnVerifyTreeStrided(
                j_all,
                a_owned,
                b_owned,
                conv_in,
                ssm_in,
                gw.conv1d_w,
                a_log_use,
                gw.dt_bias,
                sc.q_scale,
                sc.k_scale,
                tree_table_arr,
                hk,
                hv,
                dk,
                dv,
                seq_len,
                is_linear,
                s,
            );
        rec_y = rec.y;
        conv_input_out.* = rec.conv_input;
        prework_out.* = .{ .k = rec.k, .v = rec.v, .gb = rec.gb };
    } else if (mlx.streamIsGpu(s) and batch == 1 and nkeep == 3 and tree_table_arr.ctx != null) {
        const qkv_s = try ensureQkv.getQkv(&qkv_owned, j_all, batch, seq_len, conv_dim, s);
        const a_s = try ensureQkv.getA(&a_owned, ab_all, batch, seq_len, hv, s);
        const b_s = try ensureQkv.getB(&b_owned, ab_all, batch, seq_len, hv, s);
        const tree_in = gdn_dec.Inputs{
            .qkv = qkv_s,
            .z = .{ .ctx = null },
            .a = a_s,
            .b = b_s,
            .conv_state = conv_in,
            .ssm_state = ssm_in,
            .conv_w = gw.conv1d_w,
            .A_log = a_log_use,
            .dt_bias = gw.dt_bias,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .norm_w = .{ .ctx = null },
            .eps = sc.eps_arr,
            .signs = .{ .ctx = null },
        };
        if (try gdn_dec.recurTree(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, seq_len, tree_in, null, tree_table_arr, s)) |rec| {
            rec_y = rec.y;
            conv_input_out.* = rec.conv_input;
            prework_out.* = rec.prework;
        }
    }

    if (rec_y.ctx != null) {
        if (tl_mtp_detail) |det| {
            det_t = mtpProfNowNs();
            det.gdn_core_ns += MtpDetailStats.mark(&[_]Array{rec_y}, &det_t);
        }
        if (batch == 1 and dv == 128 and @rem(hv, 2) == 0 and h8l.preRotatedEligible(&gw.out_proj, batch * seq_len, s)) {
            const y_dt = mlx.mlx_array_dtype(rec_y);
            const out_dt: mlx.mlx_dtype = if (y_dt == .float32) .bfloat16 else y_dt;
            const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, batch * seq_len);
            const x_rot = try tnx.qwen4.epilogue.gdnNormGateRot(rec_y, pre_z, pre_z_off, pre_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, batch * seq_len, xrot_dt, s);
            defer _ = mlx.mlx_array_free(x_rot);
            const g_out = try h8l.matmulWithPreRotated(x_rot, &gw.out_proj, batch, seq_len, out_dt, s);
            if (tl_mtp_detail) |det| det.gdn_out_ns += MtpDetailStats.mark(&[_]Array{g_out}, &det_t);
            return g_out;
        }
        if (try gdn_fused.gdnNormGateFused(s, rec_y, pre_z, pre_z_off, pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, batch, seq_len)) |flat| {
            defer _ = mlx.mlx_array_free(flat);
            const g_out = try h8l.matmul(flat, &gw.out_proj, null, s);
            if (tl_mtp_detail) |det| det.gdn_out_ns += MtpDetailStats.mark(&[_]Array{g_out}, &det_t);
            return g_out;
        }
        const z_s = try ensureQkv.getZ(&z_owned, j_all, batch, seq_len, conv_dim, value_dim, s);
        var z_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_heads);
        try mlx.check(mlx.mlx_reshape(&z_heads, z_s, &[_]c_int{ batch, seq_len, hv, dv }, 4, s));
        const y_normed = try cmm.rmsNorm(rec_y, gw.norm_w, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(y_normed);
        var z_sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_sig);
        try mlx.check(mlx.mlx_sigmoid(&z_sig, z_heads, s));
        var out_gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_gated);
        try mlx.check(mlx.mlx_multiply(&out_gated, y_normed, z_sig, s));
        var out_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_flat);
        try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ batch, seq_len, value_dim }, 3, s));
        const g_out = try h8l.matmul(out_flat, &gw.out_proj, null, s);
        if (tl_mtp_detail) |det| det.gdn_out_ns += MtpDetailStats.mark(&[_]Array{g_out}, &det_t);
        return g_out;
    }

    // CPU fallback: execute node-by-node in BFS order along `tree.parents` without mutating cache.
    const qkv_s = try ensureQkv.getQkv(&qkv_owned, j_all, batch, seq_len, conv_dim, s);
    const a_s = try ensureQkv.getA(&a_owned, ab_all, batch, seq_len, hv, s);
    const b_s = try ensureQkv.getB(&b_owned, ab_all, batch, seq_len, hv, s);
    const z_s = try ensureQkv.getZ(&z_owned, j_all, batch, seq_len, conv_dim, value_dim, s);
    const wu: usize = @intCast(seq_len);
    var node_convs: [max_tree_nodes]Array = @splat(.{ .ctx = null });
    var node_ssms: [max_tree_nodes]Array = @splat(.{ .ctx = null });
    var node_ys: [max_tree_nodes]Array = @splat(.{ .ctx = null });
    defer for (&node_convs) |*a| cmm.freeArr(a);
    defer for (&node_ssms) |*a| cmm.freeArr(a);
    defer for (&node_ys) |*a| cmm.freeArr(a);

    const g_gate_all = try computeGdnGate(gw.a_log, a_s, gw.dt_bias, .float32, s);
    defer _ = mlx.mlx_array_free(g_gate_all);
    var beta_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta_all);
    try mlx.check(mlx.mlx_sigmoid(&beta_all, b_s, s));

    for (0..wu) |r| {
        const ri: c_int = @intCast(r);
        const parent = tree.parents[r];
        const p_conv = if (parent < 0) conv_in else node_convs[@intCast(parent)];
        const p_ssm = if (parent < 0) ssm_in else node_ssms[@intCast(parent)];

        var qkv_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qkv_r);
        try mlx.check(mlx.mlx_slice(&qkv_r, qkv_s, &[_]c_int{ 0, ri, 0 }, 3, &[_]c_int{ 1, ri + 1, conv_dim }, 3, &st3_j, 3, s));
        const conv_cat = try concatSeq(p_conv, qkv_r, 1, s);
        defer _ = mlx.mlx_array_free(conv_cat);

        {
            var next_c = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(next_c);
            try mlx.check(mlx.mlx_slice(&next_c, conv_cat, &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ 1, 1 + nkeep, conv_dim }, 3, &st3_j, 3, s));
            node_convs[r] = next_c;
        }

        var conv_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_raw);
        try mlx.check(mlx.mlx_conv1d(&conv_raw, conv_cat, gw.conv1d_w, 1, 0, 1, conv_dim, s));
        const conv_out = try cmm.silu(conv_raw, s);
        defer _ = mlx.mlx_array_free(conv_out);

        var q_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_f);
        try mlx.check(mlx.mlx_slice(&q_f, conv_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, key_dim }, 3, &st3_j, 3, s));
        var k_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_f);
        try mlx.check(mlx.mlx_slice(&k_f, conv_out, &[_]c_int{ 0, 0, key_dim }, 3, &[_]c_int{ 1, 1, key_dim * 2 }, 3, &st3_j, 3, s));
        var v_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_f);
        try mlx.check(mlx.mlx_slice(&v_f, conv_out, &[_]c_int{ 0, 0, key_dim * 2 }, 3, &[_]c_int{ 1, 1, conv_dim }, 3, &st3_j, 3, s));

        var q_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_h);
        var k_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_h);
        var v_h = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_h);
        try mlx.check(mlx.mlx_reshape(&q_h, q_f, &[_]c_int{ 1, 1, hk, dk }, 4, s));
        try mlx.check(mlx.mlx_reshape(&k_h, k_f, &[_]c_int{ 1, 1, hk, dk }, 4, s));
        try mlx.check(mlx.mlx_reshape(&v_h, v_f, &[_]c_int{ 1, 1, hv, dv }, 4, s));

        const q_n = try cmm.rmsNorm(q_h, sc.ones_dk, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(q_n);
        const k_n = try cmm.rmsNorm(k_h, sc.ones_dk, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(k_n);
        var q_sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sc);
        var k_sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_sc);
        try mlx.check(mlx.mlx_multiply(&q_sc, q_n, sc.q_scale, s));
        try mlx.check(mlx.mlx_multiply(&k_sc, k_n, sc.k_scale, s));

        var g_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g_r);
        try mlx.check(mlx.mlx_slice(&g_r, g_gate_all, &[_]c_int{ 0, ri, 0 }, 3, &[_]c_int{ 1, ri + 1, hv }, 3, &st3_j, 3, s));
        var b_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_r);
        try mlx.check(mlx.mlx_slice(&b_r, beta_all, &[_]c_int{ 0, ri, 0 }, 3, &[_]c_int{ 1, ri + 1, hv }, 3, &st3_j, 3, s));

        const gdn_out_dt: mlx.mlx_dtype = if (mlx.mlx_array_dtype(q_sc) == .float16) .float16 else .bfloat16;
        const res = try gdn_kernels.gdnRecurOps(s, q_sc, k_sc, v_h, g_r, b_r, p_ssm, false, false, gdn_out_dt);
        node_ys[r] = res.y;
        node_ssms[r] = res.state;
        _ = mlx.mlx_array_free(res.state_seq);
    }

    var y_bthd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_bthd);
    if (wu == 1) {
        try mlx.check(mlx.mlx_array_set(&y_bthd, node_ys[0]));
        try mlx.check(mlx.mlx_array_set(fb_ssm_out, node_ssms[0]));
        try mlx.check(mlx.mlx_array_set(fb_conv_out, node_convs[0]));
    } else {
        const yv = mlx.mlx_vector_array_new_data(&node_ys, wu);
        defer _ = mlx.mlx_vector_array_free(yv);
        try mlx.check(mlx.mlx_concatenate_axis(&y_bthd, yv, 1, s));

        const sv = mlx.mlx_vector_array_new_data(&node_ssms, wu);
        defer _ = mlx.mlx_vector_array_free(sv);
        try mlx.check(mlx.mlx_stack_axis(fb_ssm_out, sv, 0, s));

        const cv = mlx.mlx_vector_array_new_data(&node_convs, wu);
        defer _ = mlx.mlx_vector_array_free(cv);
        try mlx.check(mlx.mlx_stack_axis(fb_conv_out, cv, 0, s));
    }

    var z_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_heads);
    try mlx.check(mlx.mlx_reshape(&z_heads, z_s, &[_]c_int{ batch, seq_len, hv, dv }, 4, s));
    const y_normed = try cmm.rmsNorm(y_bthd, gw.norm_w, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(y_normed);
    var z_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_sig);
    try mlx.check(mlx.mlx_sigmoid(&z_sig, z_heads, s));
    var out_gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_gated);
    try mlx.check(mlx.mlx_multiply(&out_gated, y_normed, z_sig, s));
    var out_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_flat);
    try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ batch, seq_len, value_dim }, 3, s));
    return try h8l.matmul(out_flat, &gw.out_proj, null, s);
}

fn pleVerifyLayer(
    allocator: std.mem.Allocator,
    c: *const cfg_mod.Config,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    pw: *const ple.PleWeights,
    state: *const ple.PleSlotState,
    stream: Array,
    tree: *const TreeSpec,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
    conv_cat_out: *Array,
    pre_emb_opt: ?Array,
) !Array {
    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);

    var owned_emb: Array = if (pre_emb_opt == null)
        try ple.gatherEmbeddingTree(allocator, hash, table, state, tree.tokens[0..tree.len], tree.parents[0..tree.len], seq_len)
    else
        .{ .ctx = null };
    defer cmm.freeArr(&owned_emb);
    const emb = pre_emb_opt orelse owned_emb;

    var emb_cache: h8l.ActCache = .{};
    defer emb_cache.deinit();

    if (ple.pleFusedEnabled() and mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(stream) == .bfloat16 and
        @rem(hidden, 256) == 0 and hidden >= 256 and hidden <= 4096 and
        hc_cnt >= 1 and hc_cnt <= 8 and c.ple_conv_kernel >= 1 and c.ple_conv_kernel <= 8)
    {
        var stream_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream_c);
        try mlx.check(mlx.mlx_contiguous(&stream_c, stream, true, s));

        var gn = if (pw.joined_kv) |*jkv| blk_j: {
            const j_out = try h8l.matmul(emb, jkv, &emb_cache, s);
            defer _ = mlx.mlx_array_free(j_out);
            break :blk_j try tnx.qwen4.ple.pleGateNormJoined(j_out, stream_c, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden, batch, seq_len, c.rms_norm_eps, s);
        } else blk_sep: {
            const kr = try h8l.matmul(emb, &pw.key_proj, &emb_cache, s);
            defer _ = mlx.mlx_array_free(kr);
            const val = try h8l.matmul(emb, &pw.value_proj, &emb_cache, s);
            defer _ = mlx.mlx_array_free(val);
            break :blk_sep try tnx.qwen4.ple.pleGateNorm(kr, val, stream_c, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden, batch, seq_len, c.rms_norm_eps, s);
        };
        defer gn.deinit();

        const k_size: c_int = @intCast(c.ple_conv_kernel);
        const dilation: c_int = @intCast(c.ngram_size);
        const state_len: c_int = (k_size - 1) * dilation;
        var prev_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prev_state);
        if (state.conv_state.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&prev_state, state.conv_state));
        } else {
            try mlx.check(mlx.mlx_zeros(&prev_state, &[_]c_int{ batch, state_len, hc_cnt * hidden }, 3, .bfloat16, s));
        }
        const conv_cat = try concatSeq(prev_state, gn.gvn, 1, s);
        errdefer _ = mlx.mlx_array_free(conv_cat);

        if (tree.isLinearChain()) {
            const prev_opt: ?Array = if (state.conv_state.ctx != null) state.conv_state else null;
            var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev_opt, gn.gvn, gn.gv, stream_c, pw.conv_w, batch, seq_len, hc_cnt * hidden, k_size, dilation, s);
            _ = mlx.mlx_array_free(ca.new_state);
            conv_cat_out.* = conv_cat;
            const out = ca.out;
            ca.out = .{ .ctx = null };
            return out;
        }

        const ch = hc_cnt * hidden;
        const wu: usize = tree.len;
        const ku: usize = @intCast(k_size);
        var tap_idx: [max_tree_nodes * 8]i32 = undefined;
        std.debug.assert(ku <= 8 and wu <= max_tree_nodes);
        for (0..wu) |r| {
            const dr: c_int = tree.depths[r];
            for (0..ku) |tap| {
                const dist: c_int = (@as(c_int, @intCast(ku - 1 - tap))) * dilation;
                if (dr >= dist) {
                    var a: i32 = @intCast(r);
                    var step: c_int = dist;
                    while (step > 0) : (step -= 1) a = tree.parents[@intCast(a)];
                    tap_idx[r * ku + tap] = state_len + a;
                } else {
                    tap_idx[r * ku + tap] = state_len - (dist - dr);
                }
            }
        }
        var cc2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cc2);
        try mlx.check(mlx.mlx_reshape(&cc2, conv_cat, &[_]c_int{ state_len + seq_len, ch }, 2, s));
        const tap_arr = mlx.mlx_array_new_data(&tap_idx, &[_]c_int{@intCast(wu * ku)}, 1, .int32);
        defer _ = mlx.mlx_array_free(tap_arr);
        var gathered = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gathered);
        try mlx.check(mlx.mlx_take_axis(&gathered, cc2, tap_arr, 0, s));
        var g3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g3);
        try mlx.check(mlx.mlx_reshape(&g3, gathered, &[_]c_int{ seq_len, k_size, ch }, 3, s));
        var g3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g3_f);
        try mlx.check(mlx.mlx_astype(&g3_f, g3, .float32, s));

        var w2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w2);
        try mlx.check(mlx.mlx_reshape(&w2, pw.conv_w, &[_]c_int{ ch, k_size }, 2, s));
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, w2, &[_]c_int{ 1, 0 }, 2, s));
        var wt3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt3);
        try mlx.check(mlx.mlx_reshape(&wt3, wt, &[_]c_int{ 1, k_size, ch }, 3, s));
        var wt3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt3_f);
        try mlx.check(mlx.mlx_astype(&wt3_f, wt3, .float32, s));

        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, g3_f, wt3_f, s));
        var sum_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum_f);
        try mlx.check(mlx.mlx_sum_axis(&sum_f, prod, 1, false, s));
        var sum3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum3_f);
        try mlx.check(mlx.mlx_reshape(&sum3_f, sum_f, &[_]c_int{ 1, seq_len, ch }, 3, s));
        var conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv);
        try mlx.check(mlx.mlx_astype(&conv, sum3_f, .bfloat16, s));

        const conv_act = try cmm.silu(conv, s);
        defer _ = mlx.mlx_array_free(conv_act);
        conv_cat_out.* = conv_cat;

        var addend = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(addend);
        try mlx.check(mlx.mlx_add(&addend, gn.gv, conv_act, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, stream, addend, s));
        return out;
    }

    var key_raw: Array = .{ .ctx = null };
    var value: Array = .{ .ctx = null };
    defer _ = mlx.mlx_array_free(key_raw);
    defer _ = mlx.mlx_array_free(value);
    if (pw.joined_kv) |*jkv| {
        const j_out = try h8l.matmul(emb, jkv, &emb_cache, s);
        defer _ = mlx.mlx_array_free(j_out);
        const st3_p = [_]c_int{ 1, 1, 1 };
        const kw = hc_cnt * hidden;
        key_raw = mlx.mlx_array_new();
        value = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&key_raw, j_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, kw }, 3, &st3_p, 3, s));
        try mlx.check(mlx.mlx_slice(&value, j_out, &[_]c_int{ 0, 0, kw }, 3, &[_]c_int{ batch, seq_len, kw + hidden }, 3, &st3_p, 3, s));
    } else {
        key_raw = try h8l.matmul(emb, &pw.key_proj, &emb_cache, s);
        value = try h8l.matmul(emb, &pw.value_proj, &emb_cache, s);
    }
    const key4 = try cmm.hcGroupNorm(key_raw, pw.norm_key, ones_hidden, hc_cnt, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(key4);
    const query4 = try cmm.hcGroupNorm(stream, pw.norm_query, ones_hidden, hc_cnt, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(query4);

    var kq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kq);
    try mlx.check(mlx.mlx_multiply(&kq, key4, query4, s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_sum_axis(&gate, kq, -1, true, s));

    const gate_dt = mlx.mlx_array_dtype(gate);
    const inv_sqrt_h = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))), gate_dt, s);
    defer _ = mlx.mlx_array_free(inv_sqrt_h);
    var gate_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sc);
    try mlx.check(mlx.mlx_multiply(&gate_sc, gate, inv_sqrt_h, s));

    var g_abs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_abs);
    try mlx.check(mlx.mlx_abs(&g_abs, gate_sc, s));
    const floor = try cmm.scalarOf(1e-6, gate_dt, s);
    defer _ = mlx.mlx_array_free(floor);
    var g_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_max);
    try mlx.check(mlx.mlx_maximum(&g_max, g_abs, floor, s));
    var g_sqrt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sqrt);
    try mlx.check(mlx.mlx_sqrt(&g_sqrt, g_max, s));
    var g_sign = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sign);
    try mlx.check(mlx.mlx_sign(&g_sign, gate_sc, s));
    var g_signed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_signed);
    try mlx.check(mlx.mlx_multiply(&g_signed, g_sqrt, g_sign, s));
    var g_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_sig);
    try mlx.check(mlx.mlx_sigmoid(&g_sig, g_signed, s));

    var value4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(value4);
    try mlx.check(mlx.mlx_reshape(&value4, value, &[_]c_int{ batch, seq_len, 1, hidden }, 4, s));
    var gv4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv4);
    try mlx.check(mlx.mlx_multiply(&gv4, g_sig, value4, s));
    const flat_shape = [_]c_int{ batch, seq_len, hc_cnt * hidden };
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    try mlx.check(mlx.mlx_reshape(&gv, gv4, &flat_shape, 3, s));

    const gvn4 = try cmm.hcGroupNorm(gv, pw.norm_conv, ones_hidden, hc_cnt, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(gvn4);
    var gvn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gvn);
    try mlx.check(mlx.mlx_reshape(&gvn, gvn4, &flat_shape, 3, s));

    const k_size: c_int = @intCast(c.ple_conv_kernel);
    const dilation: c_int = @intCast(c.ngram_size);
    const state_len: c_int = (k_size - 1) * dilation;
    var prev_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_state);
    if (state.conv_state.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&prev_state, state.conv_state));
    } else {
        try mlx.check(mlx.mlx_zeros(&prev_state, &[_]c_int{ batch, state_len, hc_cnt * hidden }, 3, .bfloat16, s));
    }

    const conv_cat = try concatSeq(prev_state, gvn, 1, s);
    errdefer _ = mlx.mlx_array_free(conv_cat);

    var conv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv);
    if (tree.isLinearChain()) {
        try mlx.check(mlx.mlx_conv1d(&conv, conv_cat, pw.conv_w, 1, 0, dilation, hc_cnt * hidden, s));
    } else {
        const ch = hc_cnt * hidden;
        const wu: usize = tree.len;
        const ku: usize = @intCast(k_size);
        var tap_idx: [max_tree_nodes * 8]i32 = undefined;
        std.debug.assert(ku <= 8 and wu <= max_tree_nodes);
        for (0..wu) |r| {
            const dr: c_int = tree.depths[r];
            for (0..ku) |tap| {
                const dist: c_int = (@as(c_int, @intCast(ku - 1 - tap))) * dilation;
                if (dr >= dist) {
                    var a: i32 = @intCast(r);
                    var step: c_int = dist;
                    while (step > 0) : (step -= 1) a = tree.parents[@intCast(a)];
                    tap_idx[r * ku + tap] = state_len + a;
                } else {
                    tap_idx[r * ku + tap] = state_len - (dist - dr);
                }
            }
        }
        var cc2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cc2);
        try mlx.check(mlx.mlx_reshape(&cc2, conv_cat, &[_]c_int{ state_len + seq_len, ch }, 2, s));
        const tap_arr = mlx.mlx_array_new_data(&tap_idx, &[_]c_int{@intCast(wu * ku)}, 1, .int32);
        defer _ = mlx.mlx_array_free(tap_arr);
        var gathered = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gathered);
        try mlx.check(mlx.mlx_take_axis(&gathered, cc2, tap_arr, 0, s));
        var g3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g3);
        try mlx.check(mlx.mlx_reshape(&g3, gathered, &[_]c_int{ seq_len, k_size, ch }, 3, s));
        var g3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g3_f);
        try mlx.check(mlx.mlx_astype(&g3_f, g3, .float32, s));

        var w2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w2);
        try mlx.check(mlx.mlx_reshape(&w2, pw.conv_w, &[_]c_int{ ch, k_size }, 2, s));
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose_axes(&wt, w2, &[_]c_int{ 1, 0 }, 2, s));
        var wt3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt3);
        try mlx.check(mlx.mlx_reshape(&wt3, wt, &[_]c_int{ 1, k_size, ch }, 3, s));
        var wt3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt3_f);
        try mlx.check(mlx.mlx_astype(&wt3_f, wt3, .float32, s));

        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, g3_f, wt3_f, s));
        var sum_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum_f);
        try mlx.check(mlx.mlx_sum_axis(&sum_f, prod, 1, false, s));
        var sum3_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum3_f);
        try mlx.check(mlx.mlx_reshape(&sum3_f, sum_f, &[_]c_int{ 1, seq_len, ch }, 3, s));
        try mlx.check(mlx.mlx_astype(&conv, sum3_f, .bfloat16, s));
    }

    const conv_act = try cmm.silu(conv, s);
    defer _ = mlx.mlx_array_free(conv_act);
    conv_cat_out.* = conv_cat;

    var addend = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(addend);
    try mlx.check(mlx.mlx_add(&addend, gv, conv_act, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, stream, addend, s));
    return out;
}

fn trunkFullAttnVerifyLayer(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    pre_j_all_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    tree: *const TreeSpec,
    is_linear: bool,
    tree_paths_flat: []const i32,
    depth_arr: Array,
    path_arr: Array,
    anc_arr: Array,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    cached_tree_mask: *Array,
    cached_tree_mask_hist: *c_int,
    qsa_cache: *QsaTreeHostCache,
    none_mask: Array,
    s: Stream,
    k_raw_out: *Array,
    kv_k_out: *Array,
    kv_v_out: *Array,
) !Array {
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));

    // Multi-chunk prefill INT8 KV cache is never read by verify; drop it on the first verify (as decode does).
    qsa.kv_preq.deinit();
    if (qsa.pending_k_len > 0) try attn.flushQsaPending(c, aw, qsa, s);

    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x.ctx, batch * seq_len, @intCast(c.hidden_size), xr);

    const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
    const need_qsa = (qsa.hist_len + tree.max_depth + 1 > qsa_budget_lim);

    var det_t: u64 = if (tl_mtp_detail != null) mtpProfNowNs() else 0;
    const use_fused_attn_epi = (batch == 1 and hd == 256 and h8l.preRotatedEligible(&aw.o_proj, seq_len, s));
    const use_joined_fast = attnJoinedFastEnabled() and use_fused_attn_epi and seq_len >= 1 and seq_len <= 32 and
        aw.joined_qkvi != null and angles_opt != null and mlx.streamIsGpu(s) and mlx.mlx_array_dtype(x) == .bfloat16 and
        (rope_dims == 32 or rope_dims == 64 or rope_dims == 128 or rope_dims == 256);

    var j_all_fast: Array = .{ .ctx = null };
    defer cmm.freeArr(&j_all_fast);
    var j_stride_fast: c_int = 0;

    var q_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_proj);
    var k_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_proj);
    var v_proj: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_proj);
    var idx_qk_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&idx_qk_arr);
    var k_raw: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&k_raw);
    var pre_q_idx: Array = .{ .ctx = null };
    defer cmm.freeArr(&pre_q_idx);

    var v_t: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_t);
    var q_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_rope);
    var k_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_rope);

    var gate: Array = .{ .ctx = null };
    defer cmm.freeArr(&gate);
    const perm = [_]c_int{ 0, 2, 1, 3 };

    if (use_joined_fast) {
        const jq = &aw.joined_qkvi.?;
        const hidden: c_int = @intCast(c.hidden_size);
        const n_idx: c_int = @intCast(c.indexer_n_heads);
        const idx_hd: c_int = @intCast(c.indexer_head_dim);
        var x_2d_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&x_2d_owned);
        if (pre_j_all_opt) |pj| {
            j_all_fast = try cmm.cloneArr(pj);
        } else if (x_rot_opt == null and standardHint8DecodeEligible(jq, seq_len, s) and jq.hint8.cols == @as(u32, @intCast(hidden))) {
            const x_2d: Array = if (mlx.mlx_array_ndim(x) == 2) x else blk_x2f: {
                x_2d_owned = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&x_2d_owned, x, &[_]c_int{ seq_len, hidden }, 2, s));
                break :blk_x2f x_2d_owned;
            };
            const hw = &jq.hint8;
            if (gemvFuseRotEnabled() and tnx.hint8_gemv.refusal(x_2d, hw.q, hw.s, .bfloat16) == null) {
                j_all_fast = try tnx.hint8_decode.gemvHint8Fused(x_2d, hw.q, hw.s, .bfloat16, s);
            } else {
                const rot_dt: mlx.mlx_dtype = if (h8l.xrotF32Enabled()) .float32 else .bfloat16;
                const x_rot = try tnx.rotateHint8XWithDtype(x_2d, rot_dt, s);
                defer _ = mlx.mlx_array_free(x_rot);
                const nsg: c_int = if (hw.rows <= 512) 2 else 4;
                j_all_fast = try tnx.hint8_gemv.gemvHint8PreRotatedWithOptsNsg(x_rot, hw.q, hw.s, .bfloat16, nsg, s);
            }
        } else {
            const x_in_2d: Array = if (mlx.mlx_array_ndim(x) == 2 or x_rot_opt == null) x else blk_x2: {
                x_2d_owned = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&x_2d_owned, x, &[_]c_int{ seq_len, hidden }, 2, s));
                break :blk_x2 x_2d_owned;
            };
            const ac_use: ?*h8l.ActCache = if (x_rot_opt) |xr| blk_ac: {
                try ac.seedRot(x_in_2d.ctx, seq_len, hidden, xr);
                break :blk_ac &ac;
            } else null;
            j_all_fast = try h8l.matmulTo2d(x_in_2d, jq, ac_use, s);
        }
        j_stride_fast = switch (jq.*) {
            .hint8 => |hw| @intCast(hw.rows),
            .q4 => |qw| @intCast(qw.rows),
            .bf16 => blk_js: {
                const jsh = mlx.getShape(j_all_fast);
                break :blk_js jsh[jsh.len - 1];
            },
        };

        const idx_q_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
        const fuse_idx_q = qsaFuseDecEnabled() and need_qsa and (is_linear or treeVerifyV2Enabled()) and rope_dims == 64 and
            offset == qsa.hist_len and n_idx == 4 and idx_hd == 128 and
            (idx_q_dt == .bfloat16 or idx_q_dt == .float16 or idx_q_dt == .float32);
        var prep = if (fuse_idx_q)
            try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(j_all_fast, aw.q_norm, aw.k_norm, aw.idx_q_norm, angles_opt.?, h_count, kv_h, seq_len, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s)
        else
            try tnx.qwen4.epilogue.attnPrepFromJoined(j_all_fast, aw.q_norm, aw.k_norm, angles_opt.?, h_count, kv_h, seq_len, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s);
        errdefer prep.deinit();
        cmm.freeArr(&q_rope);
        cmm.freeArr(&k_rope);
        cmm.freeArr(&v_t);
        q_rope = prep.q_rope;
        k_rope = prep.k_rope;
        v_t = prep.v_t;
        k_raw = prep.k_raw;
        prep.q_rope = .{ .ctx = null };
        prep.k_rope = .{ .ctx = null };
        prep.v_t = .{ .ctx = null };
        prep.k_raw = .{ .ctx = null };
        if (fuse_idx_q) {
            pre_q_idx = prep.q_idx;
            prep.q_idx = .{ .ctx = null };
        }

        if (need_qsa and !fuse_idx_q) {
            const idx_base = h_count * hd * 2 + 2 * kv_h * hd;
            const i_w: c_int = (n_idx + 1) * idx_hd;
            const st3 = [_]c_int{ 1, 1, 1 };
            var j3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(j3);
            try mlx.check(mlx.mlx_reshape(&j3, j_all_fast, &[_]c_int{ 1, seq_len, j_stride_fast }, 3, s));
            idx_qk_arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&idx_qk_arr, j3, &[_]c_int{ 0, 0, idx_base }, 3, &[_]c_int{ 1, seq_len, idx_base + i_w }, 3, &st3, 3, s));
        }
        if (tl_mtp_detail) |det| {
            det.attn_proj_ns += MtpDetailStats.mark(&[_]Array{ j_all_fast, q_rope, k_rope, v_t, k_raw }, &det_t);
        }
    } else {
        const proj = try projectAttnInputs(c, aw, x, &ac, need_qsa, true, batch, seq_len, s);
        q_proj = proj.q;
        k_proj = proj.k;
        v_proj = proj.v;
        idx_qk_arr = proj.iqk;
        k_raw = proj.k_raw;
        if (tl_mtp_detail) |det| {
            det.attn_proj_ns += MtpDetailStats.mark(&[_]Array{ q_proj, k_proj, v_proj, k_raw }, &det_t);
        }
    }

    const maxd_stride: usize = @intCast(tree.max_depth + 1);
    const pre_q_idx_opt: ?Array = if (pre_q_idx.ctx != null) pre_q_idx else null;
    const qsa_blocks: Array = if (need_qsa)
        try qsaSelectTreeBlocksImpl(c, aw, qsa, idx_qk_arr, k_raw, tree.depths[0..tree.len], tree_paths_flat, maxd_stride, tree.max_depth, qsa.hist_len, 0, is_linear, qsa_cache, pre_q_idx_opt, s)
    else
        .{ .ctx = null };
    defer if (qsa_blocks.ctx != null) {
        _ = mlx.mlx_array_free(qsa_blocks);
    };
    if (tl_mtp_detail) |det| {
        det.attn_qsa_sel_ns += MtpDetailStats.mark(&[_]Array{qsa_blocks}, &det_t);
    }

    if (!use_joined_fast) {
        var queries = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(queries);
        {
            var qg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qg);
            try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, s));
            if (use_fused_attn_epi) {
                // `attnGateMulRot` reads the gate half directly from `q_proj`.
                const st4 = [_]c_int{ 1, 1, 1, 1 };
                try mlx.check(mlx.mlx_slice(&queries, qg, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ batch, seq_len, h_count, hd }, 4, &st4, 4, s));
            } else {
                var svec = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(svec);
                try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
                gate = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(&queries, svec, 0));
                try mlx.check(mlx.mlx_vector_array_get(&gate, svec, 1));
            }
        }

        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        var v_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_r);
        try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));
        try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));

        v_t = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, s));

        var fused_qk = false;
        if (hd == 256 and seq_len >= 1 and seq_len <= 32) {
            if (angles_opt) |ang| {
                if (eps_arr_opt) |eps_a| {
                    if (try qk_norm_rope.fusedQkNormRope256(s, queries, k_r, .{ .ctx = null }, aw.q_norm, aw.k_norm, .{ .ctx = null }, ang, eps_a, h_count, kv_h, seq_len, rope_dims)) |fq| {
                        q_rope = fq[0];
                        k_rope = fq[1];
                        fused_qk = true;
                    }
                }
            }
        }
        if (!fused_qk) {
            const q_normed = try cmm.rmsNorm(queries, aw.q_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(q_normed);
            const k_normed = try cmm.rmsNorm(k_r, aw.k_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(k_normed);

            var q_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_t);
            var k_t = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_t);
            try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, s));

            q_rope = try ropeWithTreeDepths(q_t, rope_dims, c.rope_theta, offset, tree.depths[0..tree.len], tree.max_depth, s);
            k_rope = try ropeWithTreeDepths(k_t, rope_dims, c.rope_theta, offset, tree.depths[0..tree.len], tree.max_depth, s);
        }
    }

    const v_t_owned = v_t;
    v_t = .{ .ctx = null };
    const k_rope_owned = k_rope;
    k_rope = .{ .ctx = null };
    var free_kv_owned = true;
    defer if (free_kv_owned) {
        _ = mlx.mlx_array_free(k_rope_owned);
        _ = mlx.mlx_array_free(v_t_owned);
    };

    const hist_len: c_int = @intCast(cache_ops.len(cache, layer));
    var kv_view: abi.KvView = .{};
    var has_hist = false;
    if (hist_len > 0) {
        const v_vw = cache_ops.view(cache, layer, .{ .ctx = s.ctx }, &kv_view);
        if (!v_vw.isOk()) return error.CacheViewFailed;
        has_hist = true;
    }
    defer if (has_hist) cache_ops.release(&kv_view);

    const hist_k_opt: ?Array = if (has_hist) Array{ .ctx = kv_view.k.ctx } else null;
    const hist_v_opt: ?Array = if (has_hist) Array{ .ctx = kv_view.v.ctx } else null;

    var attn_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&attn_out);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    if (qsa_blocks.ctx != null) {
        const nb_hist = @divTrunc(hist_len, ratio);
        const nb_tot = @divTrunc(hist_len + tree.max_depth + 1, ratio);
        const nb_blk_limit: c_int = if (nb_tot > nb_hist) nb_tot else 0;
        const kb_blk: c_int = if (mlx.mlx_array_ndim(qsa_blocks) == 3) mlx.getShape(qsa_blocks)[2] else 0;
        const use_solo_multiq = qsaSoloMultiqEnabled() and
            !cmm.inMultiStreamGroup() and
            tnx.qsa.qsaTreeMultiQMode() == 2 and
            mlx.streamIsGpu(s) and
            batch == 1 and
            seq_len >= 2 and seq_len <= 8 and
            hd == 256 and
            h_count == kv_h * 8 and
            ratio >= 4 and ratio <= 8 and
            kb_blk > 0 and kb_blk <= 512 and
            anc_arr.ctx != null and
            mlx.mlx_array_dtype(q_rope) == .bfloat16 and
            mlx.mlx_array_dtype(k_rope_owned) == .bfloat16 and
            mlx.mlx_array_dtype(v_t_owned) == .bfloat16 and
            (hist_len == 0 or (has_hist and mlx.mlx_array_dtype(hist_k_opt.?) == .bfloat16 and mlx.mlx_array_dtype(hist_v_opt.?) == .bfloat16));
        if (use_solo_multiq) {
            if (!g_qsa_solo_multiq_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged B=1 solo Multi-Q QSA tree SDPA via qsaGatherSdpaTreeBatch (seq_len={d}, kb={d}, hist_len={d}, multiq={d})\n", .{ seq_len, kb_blk, hist_len, tnx.qsa.qsaTreeMultiQMode() });
            }
            const tr_lanes = [_]tnx.qsa.QsaTreeBatchLane{.{
                .row_off = 0,
                .q_len = seq_len,
                .hist_k = hist_k_opt,
                .hist_v = hist_v_opt,
                .kv_cap = if (has_hist) @intCast(kv_view.capacity) else 0,
                .p0 = hist_len,
                .kb = kb_blk,
                .nb_blk_limit = nb_blk_limit,
                .tree_mode = true,
            }};
            attn_out = try tnx.qsa.qsaGatherSdpaTreeBatch(q_rope, k_rope_owned, v_t_owned, qsa_blocks, anc_arr, &tr_lanes, ratio, attn_scale, s);
        } else {
            attn_out = try tnx.qsa.qsaGatherSdpaTreeExact(q_rope, hist_k_opt, hist_v_opt, k_rope_owned, v_t_owned, qsa_blocks, anc_arr, hist_len, ratio, attn_scale, nb_blk_limit, s);
        }
    } else {
        const full_k = try concatSeq(hist_k_opt orelse .{ .ctx = null }, k_rope_owned, 2, s);
        defer _ = mlx.mlx_array_free(full_k);
        const full_v = try concatSeq(hist_v_opt orelse .{ .ctx = null }, v_t_owned, 2, s);
        defer _ = mlx.mlx_array_free(full_v);
        var ra_out = mlx.mlx_array_new();
        errdefer cmm.freeArr(&ra_out);
        if (rowAttnFitsTg(h_count, kv_h, hd) and try row_attn.sdpa(&ra_out, q_rope, full_k, full_v, attn_scale, .{ .depth = depth_arr, .path = path_arr, .max_depth = tree.max_depth }, s)) {
            attn_out = ra_out;
            ra_out = .{ .ctx = null };
        } else if (is_linear) {
            cmm.freeArr(&ra_out);
            attn_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(
                &attn_out,
                q_rope,
                full_k,
                full_v,
                attn_scale,
                if (seq_len > 1) "causal" else "",
                none_mask,
                .{ .ctx = null },
                false,
                s,
            ));
        } else {
            cmm.freeArr(&ra_out);
            if (cached_tree_mask.ctx == null or cached_tree_mask_hist.* != hist_len) {
                cmm.freeArr(cached_tree_mask);
                const kv_tot: usize = @intCast(mlx.getShape(full_k)[2]);
                cached_tree_mask.* = try buildDenseTreeSdpaMask(hist_len, seq_len, tree.anc_masks[0..tree.len], kv_tot, mlx.mlx_array_dtype(q_rope), s);
                cached_tree_mask_hist.* = hist_len;
            }
            attn_out = try denseTreeSdpaWithMask(q_rope, full_k, full_v, hist_len, seq_len, tree.anc_masks[0..tree.len], attn_scale, cached_tree_mask.*, s);
        }
    }
    if (tl_mtp_detail) |det| {
        det.attn_sdpa_ns += MtpDetailStats.mark(&[_]Array{attn_out}, &det_t);
    }
    const out_proj = if (use_fused_attn_epi) blk_epi: {
        const out_dt: mlx.mlx_dtype = if (j_all_fast.ctx != null) .bfloat16 else blk_adt: {
            const a_dt = mlx.mlx_array_dtype(attn_out);
            break :blk_adt if (a_dt == .float32) .bfloat16 else a_dt;
        };
        const xrot_dt = h8l.preRotatedDtype(&aw.o_proj, seq_len);
        const x_rot = if (j_all_fast.ctx != null)
            try tnx.qwen4.epilogue.attnGateMulRot(attn_out, j_all_fast, h_count, seq_len, j_stride_fast, xrot_dt, s)
        else
            try tnx.qwen4.epilogue.attnGateMulRot(attn_out, q_proj, h_count, seq_len, h_count * 2 * hd, xrot_dt, s);
        defer _ = mlx.mlx_array_free(x_rot);
        break :blk_epi try matmulStandardHint8PreRotated2d(x_rot, &aw.o_proj, batch, seq_len, out_dt, s);
    } else blk_std: {
        var attn_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_t);
        try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm, 4, s));

        const flat_shape = [_]c_int{ batch, seq_len, h_count * hd };
        if (try gates.stridedSigmoidGateMul(s, attn_t, gate)) |gated_4d| {
            defer _ = mlx.mlx_array_free(gated_4d);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, s));
            break :blk_std try h8l.matmul(gated, &aw.o_proj, null, s);
        }
        var gate_sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_sig);
        try mlx.check(mlx.mlx_sigmoid(&gate_sig, gate, s));
        var gated_4d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated_4d);
        try mlx.check(mlx.mlx_multiply(&gated_4d, attn_t, gate_sig, s));
        var gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated);
        try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, s));
        break :blk_std try h8l.matmul(gated, &aw.o_proj, null, s);
    };
    if (tl_mtp_detail) |det| {
        det.attn_oproj_ns += MtpDetailStats.mark(&[_]Array{out_proj}, &det_t);
    }
    k_raw_out.* = k_raw;
    kv_k_out.* = k_rope_owned;
    kv_v_out.* = v_t_owned;
    free_kv_owned = false;
    return out_proj;
}

fn reportVerifyBuildProf(
    tot_ns: u64,
    seq_len: c_int,
    ple_ns: u64,
    hca_ns: u64,
    gdn_ns: u64,
    attn_ns: u64,
    hcm_ns: u64,
    moe_ns: u64,
    lm_ns: u64,
) void {
    const rd = g_verify_build_prof_round.fetchAdd(1, .monotonic) + 1;
    if (rd == 1 or rd == 5 or rd % 20 == 0) {
        log.info(
            "[VERIFY_BUILD_PROF] round={d} M={d} tot={d:.2}ms | ple={d:.2} hc_a={d:.2} gdn={d:.2} attn={d:.2} hc_m={d:.2} moe={d:.2} lm={d:.2}\n",
            .{
                rd,
                seq_len,
                @as(f64, @floatFromInt(tot_ns)) / 1e6,
                @as(f64, @floatFromInt(ple_ns)) / 1e6,
                @as(f64, @floatFromInt(hca_ns)) / 1e6,
                @as(f64, @floatFromInt(gdn_ns)) / 1e6,
                @as(f64, @floatFromInt(attn_ns)) / 1e6,
                @as(f64, @floatFromInt(hcm_ns)) / 1e6,
                @as(f64, @floatFromInt(moe_ns)) / 1e6,
                @as(f64, @floatFromInt(lm_ns)) / 1e6,
            },
        );
    }
}

/// Whether verify layer `li` ends with an async step (MLX_SERVE_QWEN4_VERIFY_EVAL_KICK, its schedule, or
/// MLX_SERVE_QWEN4_VERIFY_EVAL_EVERY). `next_ple_ids`: the next layer gathers PLE rows for override ids. One definition
/// for the verify loops and for finding their last step.
fn verifyKicksAfter(li: usize, n_layers: usize, kick_sched: bool, kick: usize, ev_every: usize, next_ple_ids: bool) bool {
    if (kick_sched) return switch (li) {
        0, 5, 11, 17, 23, 29, 35, 38, 39 => true,
        else => false,
    };
    if (kick > 0) return li + 1 < n_layers and (li == 0 or (li + 1) % kick == 0);
    return (ev_every > 0 and li + 1 < n_layers and (li + 1) % ev_every == 0) or next_ple_ids;
}

const GroupCadence = struct {
    kick: usize,
    schedule: bool,
    every: usize,

    fn resolve(multi: bool, override: i32, inherited: GroupCadence) GroupCadence {
        if (!multi or override < 0) return inherited;
        return .{ .kick = @intCast(override), .schedule = false, .every = 0 };
    }
};

test "gpu-q4h8: group cadence preserves solo and last write step" {
    const inherited: GroupCadence = .{ .kick = 3, .schedule = false, .every = 4 };
    const fixed: GroupCadence = .{ .kick = 0, .schedule = true, .every = 2 };
    for ([_]GroupCadence{ inherited, fixed }) |original| {
        try std.testing.expectEqual(original, GroupCadence.resolve(false, 1, original));
        try std.testing.expectEqual(original, GroupCadence.resolve(true, -1, original));
        try std.testing.expectEqual(GroupCadence{ .kick = 0, .schedule = false, .every = 0 }, GroupCadence.resolve(true, 0, original));
    }
    for ([_]i32{ 1, 3, 5 }, [_]usize{ 39, 14, 8 }, [_]usize{ 38, 38, 34 }) |interval, expected, final_layer| {
        const cadence = GroupCadence.resolve(true, interval, fixed);
        var count: usize = 0;
        var last: usize = 0;
        for (0..40) |li| {
            if (verifyKicksAfter(li, 40, cadence.schedule, cadence.kick, 0, false)) {
                last = li;
                count += 1;
            }
        }
        try std.testing.expectEqual(expected, count);
        try std.testing.expectEqual(final_layer, last);
    }
}

pub fn trunkVerifyForward(
    m: *load_mod.LoadedModel,
    trunk_slot: *model_mod.SlotState,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    tree: *const TreeSpec,
    offset: c_int,
    greedy_only: bool,
    suppress_mask: abi.Array,
    pre_angles_opt: ?Array,
    ids_override_opt: ?Array,
    cap_out: *VerifyCapture,
    logits_out: *Array,
    stream_out: *Array,
) !void {
    const bp_on = buildProfEnabled();
    const bp_t0: u64 = if (bp_on) mtpProfNowNs() else 0;
    var bp_ple_ns: u64 = 0;
    var bp_hca_ns: u64 = 0;
    var bp_gdn_ns: u64 = 0;
    var bp_attn_ns: u64 = 0;
    var bp_hcm_ns: u64 = 0;
    var bp_moe_ns: u64 = 0;
    var bp_lm_ns: u64 = 0;

    const s = m.s;
    const c = m.config;
    const batch: c_int = 1;
    const seq_len: c_int = @intCast(tree.len);
    const hc_cnt: c_int = @intCast(c.hc_count);
    if (m.gdn_scratch.hasActiveW1Persist()) {
        try m.gdn_scratch.flushW1HandleIfBound(cache_ops, cache, s);
    }

    var owned_ids_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_ids_arr);
    const ids_arr = if (ids_override_opt) |io| io else blk_id: {
        owned_ids_arr = mlx.mlx_array_new_data(tree.tokens[0..tree.len].ptr, &[_]c_int{seq_len}, 1, .uint32);
        break :blk_id owned_ids_arr;
    };

    var h = blk: {
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, ids_arr, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ batch, seq_len, @intCast(c.hidden_size) }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk tiled;
    };
    errdefer cmm.freeArr(&h);

    if (m.gdn_scratch.q_scale.ctx == null) try gdn.ensureScratch(c, &m.gdn_scratch, s);
    clearLazyGdnCommitForModel(@intFromPtr(m));
    if (gdnBatCacheAnyEnabled()) m.gdn_scratch.invalidateBatCache();
    var qs_0d_owned: Array = .{ .ctx = null };
    var ks_0d_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&qs_0d_owned);
    defer cmm.freeArr(&ks_0d_owned);
    var sc_ver: gdn.GdnScratch = .{
        .q_scale = m.gdn_scratch.q_scale,
        .k_scale = m.gdn_scratch.k_scale,
        .ones_dk = m.gdn_scratch.ones_dk,
        .eps_arr = m.gdn_scratch.eps_arr,
        .conv_zero_init = m.gdn_scratch.conv_zero_init,
        .ssm_zero_init = m.gdn_scratch.ssm_zero_init,
    };
    if (sc_ver.q_scale.ctx != null and mlx.mlx_array_ndim(sc_ver.q_scale) != 0) {
        qs_0d_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_0d_owned, sc_ver.q_scale, s));
        sc_ver.q_scale = qs_0d_owned;
    }
    if (sc_ver.k_scale.ctx != null and mlx.mlx_array_ndim(sc_ver.k_scale) != 0) {
        ks_0d_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_0d_owned, sc_ver.k_scale, s));
        sc_ver.k_scale = ks_0d_owned;
    }

    // Precompute shared GDN tree table, QSA anc_mask, row_attn Tree arrays, and per-depth RoPE angles once per round.
    const is_linear = tree.isLinearChain();
    const need_row_attn = rowAttnFitsTg(@intCast(c.num_attention_heads), @intCast(c.num_key_value_heads), @intCast(c.head_dim));
    const need_angles = (c.head_dim == 256 and seq_len >= 1 and seq_len <= 32);

    const maxd_stride: usize = @intCast(tree.max_depth + 1);
    const lin_arrs_opt: ?LinearTreeArrays = if (is_linear) getLinearTreeArrays(tree.len) else null;
    var tree_paths_flat_buf: [max_tree_nodes * max_tree_nodes]i32 = undefined;
    const tree_paths_slice: []const i32 = if (lin_arrs_opt) |*la|
        la.paths_host[0 .. tree.len * maxd_stride]
    else blk_tp: {
        tree.fillRowAttnPaths(tree_paths_flat_buf[0 .. tree.len * maxd_stride]);
        break :blk_tp tree_paths_flat_buf[0 .. tree.len * maxd_stride];
    };

    const tree_table_arr: Array = if (lin_arrs_opt) |la|
        la.table
    else blk_tt: {
        var table_buf: [6 * max_tree_nodes]i32 = undefined;
        gdn_dec.treeTable(tree.parents[0..tree.len], table_buf[0 .. 6 * tree.len]);
        break :blk_tt mlx.mlx_array_new_data(&table_buf, &[_]c_int{@intCast(6 * tree.len)}, 1, .int32);
    };
    defer if (lin_arrs_opt == null) {
        _ = mlx.mlx_array_free(tree_table_arr);
    };

    const depth_arr: Array = if (lin_arrs_opt) |la|
        (if (need_row_attn) la.depth else .{ .ctx = null })
    else if (need_row_attn or (need_angles and !is_linear))
        mlx.mlx_array_new_data(tree.depths[0..tree.len].ptr, &[_]c_int{seq_len}, 1, .int32)
    else
        .{ .ctx = null };
    defer if (lin_arrs_opt == null and depth_arr.ctx != null) {
        _ = mlx.mlx_array_free(depth_arr);
    };
    const path_arr: Array = if (lin_arrs_opt) |la|
        (if (need_row_attn) la.path else .{ .ctx = null })
    else if (need_row_attn)
        mlx.mlx_array_new_data(&tree_paths_flat_buf, &[_]c_int{ seq_len, @intCast(maxd_stride) }, 2, .int32)
    else
        .{ .ctx = null };
    defer if (lin_arrs_opt == null and path_arr.ctx != null) {
        _ = mlx.mlx_array_free(path_arr);
    };
    const anc_arr: Array = if (lin_arrs_opt) |la|
        la.anc
    else
        mlx.mlx_array_new_data(tree.anc_masks[0..tree.len].ptr, &[_]c_int{seq_len}, 1, .uint32);
    defer if (lin_arrs_opt == null) {
        _ = mlx.mlx_array_free(anc_arr);
    };

    var angles_owned = false;
    const angles_opt: ?Array = if (need_angles) blk_ang: {
        const rd: c_int = @intCast(c.rotaryDims());
        const need_rows: c_int = if (is_linear) seq_len else tree.max_depth + 1;
        const want_len = need_rows * rd;
        var base_ang: Array = .{ .ctx = null };
        var base_owned = false;
        defer if (base_owned) {
            _ = mlx.mlx_array_free(base_ang);
        };
        if (pre_angles_opt) |pa| {
            const pa_dim = mlx.getShape(pa)[0];
            if (pa_dim == want_len) {
                base_ang = pa;
            } else if (pa_dim > want_len) {
                var sliced = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sliced);
                try mlx.check(mlx.mlx_slice(&sliced, pa, &[_]c_int{0}, 1, &[_]c_int{want_len}, 1, &[_]c_int{1}, 1, s));
                base_ang = sliced;
                base_owned = true;
            }
        }
        if (base_ang.ctx == null) {
            base_ang = try ropeAngleRowsCached(s, rd, c.rope_theta, offset, need_rows, m.allocator);
            base_owned = true;
        }
        if (is_linear) {
            if (base_owned) {
                base_owned = false;
                angles_owned = true;
            }
            break :blk_ang base_ang;
        }
        var b2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b2);
        try mlx.check(mlx.mlx_reshape(&b2, base_ang, &[_]c_int{ need_rows, rd }, 2, s));
        var g2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g2);
        try mlx.check(mlx.mlx_take_axis(&g2, b2, depth_arr, 0, s));
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, g2, &[_]c_int{seq_len * rd}, 1, s));
        angles_owned = true;
        break :blk_ang flat;
    } else null;
    defer if (angles_owned) {
        if (angles_opt) |ang| _ = mlx.mlx_array_free(ang);
    };
    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;
    var cached_tree_mask: Array = .{ .ctx = null };
    defer cmm.freeArr(&cached_tree_mask);
    var cached_tree_mask_hist: c_int = -1;
    var qsa_cache: QsaTreeHostCache = .{};
    defer qsa_cache.deinit();
    if (is_linear and c.indexer_compress_ratio == 4 and seq_len <= max_tree_nodes) {
        for (m.layers, 0..) |*l, li| {
            if (l.attn == .full) {
                const qsa_hist = trunk_slot.qsa_layers[li].hist_len;
                const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
                if (qsa_hist + tree.max_depth + 1 > qsa_budget_lim) {
                    const n_htail = @rem(qsa_hist, 4);
                    const n_extra: c_int = @divTrunc(n_htail + tree.max_depth + 1, 4);
                    if (n_extra > 0 and n_extra <= 8 and n_htail >= 0 and n_htail < 4) {
                        qsa_cache.lin_htail = n_htail;
                        qsa_cache.lin_n_extra = n_extra;
                        qsa_cache.lin_gv = try getLinearQsaGv(tree.len, @intCast(n_htail), n_extra, tree.depths[0..tree.len], tree_paths_slice, maxd_stride);
                    }
                }
                break;
            }
        }
    }
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var gi: usize = 0;
    var qi: usize = 0;
    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    var det_tv_t: u64 = 0;
    if (tl_mtp_detail) |det| {
        det_tv_t = mtpProfNowNs();
        evalAsyncSlice(&[_]Array{h});
        _ = mlx.mlx_array_eval(h);
        det.embed_ns = mtpProfNowNs() - det_tv_t;
        det_tv_t = mtpProfNowNs();
    }

    // Overlap CPU PLE tree gather with GPU layer-0 work unless layer 0 itself consumes PLE.
    var has_ple = false;
    for (m.layers) |*pl| {
        if (pl.ple != null) {
            has_ple = true;
            break;
        }
    }
    var pre_ple_emb: Array = if (has_ple and m.layers.len > 0 and m.layers[0].ple != null and ids_override_opt == null)
        try ple.gatherEmbeddingTree(m.allocator, &m.ple_hash, &m.ple_table, &trunk_slot.ple_state, tree.tokens[0..tree.len], tree.parents[0..tree.len], seq_len)
    else
        .{ .ctx = null };
    defer cmm.freeArr(&pre_ple_emb);

    var lazy_toks_buf: [max_tree_nodes]u32 = undefined;
    var lazy_toks_ready = false;

    const kick: usize = verifyEvalKick();
    const kick_sched = verifyKickSchedEnabled();
    const ev_every = verifyEvalEvery();

    // The last commit's deferred writes (`round_writes.zig`) ride this verify's LAST async step: by then the layers
    // before it have scheduled the ones they read, so the step encodes only the rest (the last layers' state and
    // anything no layer read), with no extra eval call. A verify with no async step evaluates them as it returns.
    var last_kick: ?usize = null;
    if (tl_mtp_detail == null) {
        var lk: usize = m.layers.len;
        while (lk > 0) {
            lk -= 1;
            const nxt_ple = has_ple and lk + 1 < m.layers.len and m.layers[lk + 1].ple != null;
            if (verifyKicksAfter(lk, m.layers.len, kick_sched, kick, ev_every, nxt_ple and ids_override_opt != null)) {
                last_kick = lk;
                break;
            }
        }
    }
    defer if (last_kick == null) trunk_slot.round_writes.flushNext();
    const df2_tap_mode = if (m.dflash2 != null) dflash2_mod.tapMode() else .mean;

    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            const bp_ple_0: u64 = if (bp_on) mtpProfNowNs() else 0;
            if (has_ple and pre_ple_emb.ctx == null) {
                const ple_toks: []const u32 = if (ids_override_opt != null) blk_pt: {
                    if (!lazy_toks_ready) {
                        try mlx.check(mlx.mlx_array_eval(ids_arr));
                        const tok_ptr = mlx.mlx_array_data_int32(ids_arr) orelse return error.MtpDraftUnreadable;
                        for (0..tree.len) |ti| lazy_toks_buf[ti] = @intCast(tok_ptr[ti]);
                        lazy_toks_ready = true;
                    }
                    break :blk_pt lazy_toks_buf[0..tree.len];
                } else tree.tokens[0..tree.len];
                pre_ple_emb = try ple.gatherEmbeddingTree(m.allocator, &m.ple_hash, &m.ple_table, &trunk_slot.ple_state, ple_toks, tree.parents[0..tree.len], seq_len);
            }
            const pre_ple_opt: ?Array = if (pre_ple_emb.ctx != null) pre_ple_emb else null;
            try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
            const next_h = try pleVerifyLayer(m.allocator, c, &m.ple_hash, &m.ple_table, pw, &trunk_slot.ple_state, h, tree, m.ones_hidden, batch, seq_len, s, &cap_out.ple_conv_cat, pre_ple_opt);
            cmm.freeArr(&h);
            h = next_h;
            if (bp_on) bp_ple_ns += mtpProfNowNs() - bp_ple_0;
            if (tl_mtp_detail) |det| det.ple_ns += MtpDetailStats.mark(&[_]Array{h}, &det_tv_t);
        }

        const bp_hca_0: u64 = if (bp_on) mtpProfNowNs() else 0;
        const compile_v_on = !bp_on and tl_mtp_detail == null and batch == 1 and
            model_mod.compileDecodeEnabled() and mlx.streamIsGpu(s);
        const pend_ok_v = if (pending) |pd| !pd.hasDeferredMoe() else true;
        const prev_out_v: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.out else null) else null;
        const prev_inj_v: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.inj else null) else null;
        const use_reg_bv = compile_v_on and pend_ok_v and l.attn == .linear and
            model_mod.canCompileRegionBVerify(m, li, h, prev_out_v, prev_inj_v, seq_len);
        const use_reg_cv = !use_reg_bv and compile_v_on and pend_ok_v and l.attn == .full and
            model_mod.canCompileRegionCVerify(m, li, h, prev_out_v, prev_inj_v, seq_len);

        var pre_j_all: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_j_all);
        var pre_a = if (use_reg_bv) blk_rbv: {
            var reg_bv = try model_mod.runRegionBVerify(m, li, h, prev_out_v, prev_inj_v, seq_len);
            errdefer reg_bv.deinit();
            if (pending) |*pd| {
                pd.deinit();
                pending = null;
            }
            cmm.freeArr(&h);
            h = reg_bv.h_next;
            reg_bv.h_next = .{ .ctx = null };
            const mix_v = reg_bv.pre_a_mixed;
            reg_bv.pre_a_mixed = .{ .ctx = null };
            const inj_v = reg_bv.pre_a_inj;
            reg_bv.pre_a_inj = .{ .ctx = null };
            pre_j_all = reg_bv.j_all;
            reg_bv.j_all = .{ .ctx = null };
            reg_bv.deinit();
            break :blk_rbv hc.HcRead{ .mixed = mix_v, .inj = inj_v };
        } else if (use_reg_cv) blk_rcv: {
            var reg_cv = try model_mod.runRegionCVerify(m, li, h, prev_out_v, prev_inj_v, seq_len);
            errdefer reg_cv.deinit();
            if (pending) |*pd| {
                pd.deinit();
                pending = null;
            }
            cmm.freeArr(&h);
            h = reg_cv.h_next;
            reg_cv.h_next = .{ .ctx = null };
            const mix_v = reg_cv.pre_a_mixed;
            reg_cv.pre_a_mixed = .{ .ctx = null };
            const inj_v = reg_cv.pre_a_inj;
            reg_cv.pre_a_inj = .{ .ctx = null };
            pre_j_all = reg_cv.j_all;
            reg_cv.j_all = .{ .ctx = null };
            reg_cv.deinit();
            break :blk_rcv hc.HcRead{ .mixed = mix_v, .inj = inj_v };
        } else try hc.hcReadPending(c, &h, &l.hc_attn, m.ones_hidden, batch, seq_len, &pending, s);
        defer pre_a.deinit();
        if (m.dflash2) |*dw| {
            if (df2_tap_mode == .attn_mix) {
                if (dw.capturesLayer(layer_u32)) |cap_idx| {
                    cap_out.dflash2_caps[cap_idx] = try cmm.cloneArr(pre_a.mixed);
                    cap_out.dflash2_cap_n = dw.targetLayers().len;
                }
            }
        }
        const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
        const pre_j_opt: ?Array = if (pre_j_all.ctx != null) pre_j_all else null;
        if (bp_on) bp_hca_ns += mtpProfNowNs() - bp_hca_0;
        if (tl_mtp_detail) |det| det.hc_attn_ns += MtpDetailStats.mark(&[_]Array{ h, pre_a.mixed, pre_a.inj }, &det_tv_t);
        const bp_att_0: u64 = if (bp_on) mtpProfNowNs() else 0;
        const attn_out = switch (l.attn) {
            .linear => |*gw| blk_lin: {
                const ao = try gdnVerifyLayer(c, gw, &sc_ver, pre_a.mixed, a_rot_opt, pre_j_opt, cache_ops, cache, layer_u32, batch, seq_len, tree, is_linear, tree_table_arr, s, &cap_out.gdn_conv_inputs[gi], &cap_out.gdn_preworks[gi], &cap_out.gdn_ssm_zeros[gi], &cap_out.gdn_fb_ssms[gi], &cap_out.gdn_fb_convs[gi], &cap_out.gdn_final_ssms[gi], &cap_out.gdn_final_convs[gi]);
                gi += 1;
                if (bp_on) bp_gdn_ns += mtpProfNowNs() - bp_att_0;
                break :blk_lin ao;
            },
            .full => |*aw| blk_full: {
                const ao = try trunkFullAttnVerifyLayer(c, aw, &trunk_slot.qsa_layers[li], pre_a.mixed, a_rot_opt, pre_j_opt, cache_ops, cache, @as(u32, @intCast(qi)), offset, batch, seq_len, tree, is_linear, tree_paths_slice, depth_arr, path_arr, anc_arr, angles_opt, eps_arr_opt, &cached_tree_mask, &cached_tree_mask_hist, &qsa_cache, none_mask, s, &cap_out.qsa_raw_ks[qi], &cap_out.kv_ks[qi], &cap_out.kv_vs[qi]);
                qi += 1;
                if (bp_on) bp_attn_ns += mtpProfNowNs() - bp_att_0;
                break :blk_full ao;
            },
        };
        defer _ = mlx.mlx_array_free(attn_out);
        const mlp_mix_tapped = if (m.dflash2) |*dw| (df2_tap_mode == .mlp_mix and dw.capturesLayer(layer_u32) != null) else false;
        const use_reg_a = pending == null and !mlp_mix_tapped and tl_mtp_detail == null and !bp_on and
            model_mod.compileDecodeEnabled() and model_mod.canCompileRegionA(m, li, h, attn_out, pre_a.inj, seq_len);
        var reg_a_inj: Array = .{ .ctx = null };
        defer cmm.freeArr(&reg_a_inj);
        const mlp_out: Array = if (use_reg_a) blk_ra: {
            var reg_a = try model_mod.runRegionA(m, li, h, attn_out, pre_a.inj, seq_len);
            const h_next = reg_a.h_next;
            reg_a.h_next = .{ .ctx = null };
            const m_out = reg_a.mlp_out;
            reg_a.mlp_out = .{ .ctx = null };
            reg_a_inj = reg_a.pre_m_inj;
            reg_a.pre_m_inj = .{ .ctx = null };
            reg_a.deinit();
            cmm.freeArr(&h);
            h = h_next;
            break :blk_ra m_out;
        } else blk_eager: {
            if (tl_mtp_detail != null) det_tv_t = mtpProfNowNs();
            const bp_hcm_0: u64 = if (bp_on) mtpProfNowNs() else 0;
            try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, batch, seq_len, &l.hc_mlp, &pending, s);

            var pre_m = try hc.hcReadPending(c, &h, &l.hc_mlp, m.ones_hidden, batch, seq_len, &pending, s);
            defer pre_m.deinit();
            if (m.dflash2) |*dw| {
                if (df2_tap_mode == .mlp_mix) {
                    if (dw.capturesLayer(layer_u32)) |cap_idx| {
                        cap_out.dflash2_caps[cap_idx] = try cmm.cloneArr(pre_m.mixed);
                        cap_out.dflash2_cap_n = dw.targetLayers().len;
                    }
                }
            }
            const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
            if (bp_on) bp_hcm_ns += mtpProfNowNs() - bp_hcm_0;
            if (tl_mtp_detail) |det| det.hc_mlp_ns += MtpDetailStats.mark(&[_]Array{ h, pre_m.mixed, pre_m.inj }, &det_tv_t);
            const bp_moe_0: u64 = if (bp_on) mtpProfNowNs() else 0;
            const mout = try h8m.forwardWithRot(c, &l.moe, pre_m.mixed, m_rot_opt, s);
            errdefer _ = mlx.mlx_array_free(mout);
            if (bp_on) bp_moe_ns += mtpProfNowNs() - bp_moe_0;
            reg_a_inj = pre_m.inj;
            pre_m.inj = .{ .ctx = null };
            break :blk_eager mout;
        };
        defer _ = mlx.mlx_array_free(mlp_out);
        if (!use_reg_a and tl_mtp_detail != null) tl_mtp_detail.?.moe_ns += MtpDetailStats.mark(&[_]Array{mlp_out}, &det_tv_t);
        const bp_hcw_0: u64 = if (bp_on) mtpProfNowNs() else 0;
        if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
            try hc.hcWriteOrDefer(c, &h, mlp_out, reg_a_inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
        } else if (li + 1 == m.layers.len) {
            try hc.hcWriteOrDefer(c, &h, mlp_out, reg_a_inj, batch, seq_len, &m.mixer, &pending, s);
        } else {
            const next_h = try hc.hcWrite(c, h, mlp_out, reg_a_inj, batch, seq_len, s);
            cmm.freeArr(&h);
            h = next_h;
        }
        if (bp_on) {
            const bp_hcw_dt = mtpProfNowNs() - bp_hcw_0;
            if (li + 1 == m.layers.len) bp_lm_ns += bp_hcw_dt else bp_hca_ns += bp_hcw_dt;
        }
        if (m.dflash2) |*dw| {
            if (df2_tap_mode != .attn_mix and df2_tap_mode != .mlp_mix) {
                if (dw.capturesLayer(layer_u32)) |cap_idx| {
                    if (pending != null) try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
                    cap_out.dflash2_caps[cap_idx] = try dflash2_mod.tapHidden(h, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
                    cap_out.dflash2_cap_n = dw.targetLayers().len;
                }
            }
        }
        const next_is_ple = has_ple and li + 1 < m.layers.len and m.layers[li + 1].ple != null;
        const do_async_eval = verifyKicksAfter(li, m.layers.len, kick_sched, kick, ev_every, next_is_ple and ids_override_opt != null);
        if (tl_mtp_detail == null and do_async_eval) {
            var step_buf: [3]Array = .{ h, .{ .ctx = null }, .{ .ctx = null } };
            var step_n: usize = 1;
            if (pending) |pd| {
                step_buf[1] = pd.out;
                step_buf[2] = pd.inj;
                step_n = 3;
            }
            if (last_kick == li) {
                round_writes.evalWithNext(&.{&trunk_slot.round_writes}, step_buf[0..step_n]);
            } else {
                evalAsyncSlice(step_buf[0..step_n]);
            }
        }
        if (next_is_ple and pre_ple_emb.ctx == null) {
            const bp_ple_next_0: u64 = if (bp_on) mtpProfNowNs() else 0;
            const ple_toks: []const u32 = if (ids_override_opt != null) blk_pt0: {
                if (!lazy_toks_ready) {
                    try mlx.check(mlx.mlx_array_eval(ids_arr));
                    const tok_ptr = mlx.mlx_array_data_int32(ids_arr) orelse return error.MtpDraftUnreadable;
                    for (0..tree.len) |ti| lazy_toks_buf[ti] = @intCast(tok_ptr[ti]);
                    lazy_toks_ready = true;
                }
                break :blk_pt0 lazy_toks_buf[0..tree.len];
            } else tree.tokens[0..tree.len];
            pre_ple_emb = try ple.gatherEmbeddingTree(m.allocator, &m.ple_hash, &m.ple_table, &trunk_slot.ple_state, ple_toks, tree.parents[0..tree.len], seq_len);
            if (bp_on) bp_ple_ns += mtpProfNowNs() - bp_ple_next_0;
        }
    }

    // Read final mixer (flushes any deferred layer-last write onto `h` before saving `stream_out = h`).
    const bp_lm_0: u64 = if (bp_on) mtpProfNowNs() else 0;
    if (tl_mtp_detail != null) det_tv_t = mtpProfNowNs();
    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, batch, seq_len, &pending, s);
    defer mix.deinit();
    if (greedy_only) {
        const sm_opt: ?Array = if (suppress_mask.ctx != null) .{ .ctx = suppress_mask.ctx } else null;
        if (verifyLmQ2Enabled()) {
            if (m.draft_lm_head_q2) |*q2w| {
                if (try h8l.greedyArgmaxQ2G64RerankHint8(mix.mixed, q2w, &m.lm_head, @intCast(c.vocab_size), sm_opt, s)) |picks| {
                    if (tl_mtp_detail) |det| det.mixer_lm_ns = MtpDetailStats.mark(&[_]Array{picks}, &det_tv_t);
                    cmm.freeArr(logits_out);
                    cmm.freeArr(stream_out);
                    logits_out.* = picks;
                    stream_out.* = h;
                    if (bp_on) {
                        const now_bp = mtpProfNowNs();
                        bp_lm_ns += now_bp - bp_lm_0;
                        reportVerifyBuildProf(now_bp - bp_t0, seq_len, bp_ple_ns, bp_hca_ns, bp_gdn_ns, bp_attn_ns, bp_hcm_ns, bp_moe_ns, bp_lm_ns);
                    }
                    return;
                }
            }
        }
        if (try h8l.greedyArgmaxHint8(mix.mixed, &m.lm_head, sm_opt, s)) |picks| {
            if (tl_mtp_detail) |det| det.mixer_lm_ns = MtpDetailStats.mark(&[_]Array{picks}, &det_tv_t);
            cmm.freeArr(logits_out);
            cmm.freeArr(stream_out);
            logits_out.* = picks;
            stream_out.* = h;
            if (bp_on) {
                const now_bp = mtpProfNowNs();
                bp_lm_ns += now_bp - bp_lm_0;
                reportVerifyBuildProf(now_bp - bp_t0, seq_len, bp_ple_ns, bp_hca_ns, bp_gdn_ns, bp_attn_ns, bp_hcm_ns, bp_moe_ns, bp_lm_ns);
            }
            return;
        }
    }
    const logits2 = try h8l.matmulTo2dWithOutDt(mix.mixed, &m.lm_head, null, if (greedy_only) null else .float32, s);

    if (greedy_only) {
        defer _ = mlx.mlx_array_free(logits2);
        cmm.freeArr(logits_out);
        logits_out.* = try greedyArgmaxBatch(logits2, suppress_mask, s);
    } else {
        cmm.freeArr(logits_out);
        logits_out.* = logits2;
    }
    if (bp_on) {
        const now_bp = mtpProfNowNs();
        bp_lm_ns += now_bp - bp_lm_0;
        reportVerifyBuildProf(now_bp - bp_t0, seq_len, bp_ple_ns, bp_hca_ns, bp_gdn_ns, bp_attn_ns, bp_hcm_ns, bp_moe_ns, bp_lm_ns);
    }
    if (tl_mtp_detail) |det| det.mixer_lm_ns = MtpDetailStats.mark(&[_]Array{logits_out.*}, &det_tv_t);
    cmm.freeArr(stream_out);
    stream_out.* = h;
}

// ── Greedy argmax with optional suppress_mask ──

fn greedyArgmaxBatch(logits: Array, suppress_mask: abi.Array, s: Stream) !Array {
    var masked = logits;
    var masked_owned = false;
    defer {
        if (masked_owned) _ = mlx.mlx_array_free(masked);
    }

    if (suppress_mask.ctx != null) {
        const mask_arr: Array = .{ .ctx = suppress_mask.ctx };
        const neg_inf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(logits), s);
        defer _ = mlx.mlx_array_free(neg_inf);
        var m_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(m_out);
        try mlx.check(mlx.mlx_where(&m_out, mask_arr, neg_inf, logits, s));
        masked = m_out;
        masked_owned = true;
    }

    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_argmax_axis(&idx, masked, -1, false, s));
    var idx_i32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(idx_i32);
    try mlx.check(mlx.mlx_astype(&idx_i32, idx, .int32, s));
    return idx_i32;
}

// ── NativeDrafter Round Logic (`step`, `verify`, `finish`) ──

fn stopTokensOf(f: *const abi.Forward) []const u32 {
    if (f.size >= @offsetOf(abi.Forward, "stop_ids") + @sizeOf(abi.Span(u32))) {
        return f.stop_ids.slice();
    }
    return &.{};
}

fn sliceAngleRow(angles: Array, row: usize, rd: c_int, s: Stream) !Array {
    const st1 = [_]c_int{1};
    const idx_i: c_int = @intCast(row);
    var ang_step = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ang_step);
    try mlx.check(mlx.mlx_slice(&ang_step, angles, &[_]c_int{idx_i * rd}, 1, &[_]c_int{(idx_i + 1) * rd}, 1, &st1, 1, s));
    return ang_step;
}

fn draftTree(
    m: *load_mod.LoadedModel,
    mw: *const MtpWeights,
    mtp_slot: *MtpSlotState,
    t1_tok: u32,
    p0: u64,
    max_levels: u32,
    widths: [8]u32,
    suppress_mask: abi.Array,
    stops: []const u32,
    shared_angles_opt: ?Array,
    draft_k0_out: *Array,
    draft_v0_out: *Array,
    draft_qsa_k0_out: *Array,
) !TreeSpec {
    return draftTreeImpl(m, mw, mtp_slot, t1_tok, p0, max_levels, widths, suppress_mask, stops, shared_angles_opt, treeStaticEnabled(), draft_k0_out, draft_v0_out, draft_qsa_k0_out);
}

fn draftTreeImpl(
    m: *load_mod.LoadedModel,
    mw: *const MtpWeights,
    mtp_slot: *MtpSlotState,
    t1_tok: u32,
    p0: u64,
    max_levels: u32,
    widths: [8]u32,
    suppress_mask: abi.Array,
    stops: []const u32,
    shared_angles_opt: ?Array,
    static_chain: bool,
    draft_k0_out: *Array,
    draft_v0_out: *Array,
    draft_qsa_k0_out: *Array,
) !TreeSpec {
    const s = m.s;
    const c = m.config;
    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const rd: c_int = @intCast(c.rotaryDims());

    var tree: TreeSpec = .{ .len = 1 };
    tree.tokens[0] = t1_tok;
    tree.parents[0] = -1;
    tree.cum_lp[0] = 0.0;
    tree.is_stop[0] = false;

    const w1_raw = @min(widths[0], @as(u32, @intCast(max_tree_nodes - tree.len)));
    const w1: u32 = @min(w1_raw, @as(u32, @intCast(c.vocab_size)));
    if (max_levels == 0 or w1 == 0) {
        tree.finalize();
        return tree;
    }

    var owned_angles: Array = .{ .ctx = null };
    defer cmm.freeArr(&owned_angles);
    if (shared_angles_opt == null and c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
        owned_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(max_levels), m.allocator);
    }
    const angles_base: Array = shared_angles_opt orelse owned_angles;

    const qsa_lim: usize = c.indexer_budget + c.indexer_compress_ratio - 1;
    var draft_kv = try DraftHeadKv.init(mtp_slot, mtp_slot.head_kv.len + max_levels + 1 > qsa_lim, s);
    defer draft_kv.deinit();
    draft_kv.max_linear_steps = @intCast(max_levels);

    // Level 0: single root token `t1_tok` at `p0`.
    const t1_i32: i32 = @intCast(t1_tok);
    const tok0_arr = mlx.mlx_array_new_data(&t1_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(tok0_arr);
    draft_kv.level_depth = 0;

    var ang0: Array = .{ .ctx = null };
    defer cmm.freeArr(&ang0);
    if (angles_base.ctx != null) ang0 = try sliceAngleRow(angles_base, 0, rd, s);
    const ang0_opt: ?Array = if (ang0.ctx != null) ang0 else null;

    var cand_buf: [max_tree_nodes * max_tree_nodes]TopKCandidate = undefined;
    var cur_streams: Array = .{ .ctx = null };
    defer cmm.freeArr(&cur_streams);

    var active_idx: [max_tree_nodes]usize = undefined;
    var active_cnt: usize = 0;
    var active_win_idx: [max_tree_nodes]i32 = undefined;
    var cur_parent_stream_rows: [max_tree_nodes]i32 = undefined;
    var lvl: u32 = 2;

    const w2_budget = if (max_levels >= 2) widths[1] else 0;
    const rem_after_l1: usize = if (1 + @as(usize, w1) < max_tree_nodes) max_tree_nodes - (1 + @as(usize, w1)) else 0;
    const l1_take_total: usize = @min(@as(usize, w2_budget), rem_after_l1);
    const use_static_l0_l1 = static_chain and max_levels >= 2 and w1 >= 1 and w1 <= 4 and l1_take_total > 0;

    const BeamItem = struct {
        parent_local: usize,
        tok: u32,
        cum_lp: f32,
    };

    if (use_static_l0_l1) {
        // GPU-chained L0 -> L1 without inter-level host sync:
        // Level 1 feeds all `w1` Level-0 candidates with `step_parents = {0, ...}` and one batched `mlx_eval`.
        var res0 = try headForwardTopKLazy(m, mw, mtp_slot, &draft_kv, mtp_slot.last_stream, tok0_arr, @intCast(p0), ang0_opt, true, w1, suppress_mask);
        defer res0.deinit();
        evalAsyncSlice(&[_]Array{ res0.idx, res0.lps, res0.stream });

        const in_streams = if (w1 == 1)
            try cmm.cloneArr(res0.stream)
        else blk_tile: {
            var tiled = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(tiled);
            try mlx.check(mlx.mlx_tile(&tiled, res0.stream, &[_]c_int{ 1, @intCast(w1), 1 }, 3, s));
            break :blk_tile tiled;
        };
        defer _ = mlx.mlx_array_free(in_streams);
        cmm.freeArr(&res0.stream);

        for (0..w1) |i| draft_kv.step_parents[i] = 0;
        draft_kv.level_depth = 1;
        const need_l2_stream = (max_levels >= 3);
        const per_parent_k: u32 = @min(@as(u32, @intCast(@min(l1_take_total, 4))), @as(u32, @intCast(c.vocab_size)));

        var ang1: Array = .{ .ctx = null };
        defer cmm.freeArr(&ang1);
        if (angles_base.ctx != null) ang1 = try sliceAngleRow(angles_base, 1, rd, s);
        const ang1_opt: ?Array = if (ang1.ctx != null) ang1 else null;

        var res1 = try headForwardTopKLazy(m, mw, mtp_slot, &draft_kv, in_streams, res0.idx, @intCast(p0 + 1), ang1_opt, need_l2_stream, per_parent_k, suppress_mask);
        defer res1.deinit();

        var idx0_c: Array = .{ .ctx = null };
        defer cmm.freeArr(&idx0_c);
        const idx0_ev = if (isRowContiguous(res0.idx)) res0.idx else blk_i0: {
            idx0_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&idx0_c, res0.idx, false, s));
            break :blk_i0 idx0_c;
        };
        var lp0_c: Array = .{ .ctx = null };
        defer cmm.freeArr(&lp0_c);
        const lp0_ev = if (isRowContiguous(res0.lps)) res0.lps else blk_l0: {
            lp0_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&lp0_c, res0.lps, false, s));
            break :blk_l0 lp0_c;
        };
        var idx1_c: Array = .{ .ctx = null };
        defer cmm.freeArr(&idx1_c);
        const idx1_ev = if (isRowContiguous(res1.idx)) res1.idx else blk_i1: {
            idx1_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&idx1_c, res1.idx, false, s));
            break :blk_i1 idx1_c;
        };
        var lp1_c: Array = .{ .ctx = null };
        defer cmm.freeArr(&lp1_c);
        const lp1_ev = if (isRowContiguous(res1.lps)) res1.lps else blk_l1: {
            lp1_c = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&lp1_c, res1.lps, false, s));
            break :blk_l1 lp1_c;
        };

        const ev_arrs = [_]Array{ idx0_ev, lp0_ev, idx1_ev, lp1_ev };
        const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_eval(ev_vec));

        const idx0_ptr = mlx.mlx_array_data_int32(idx0_ev) orelse return error.MtpDraftUnreadable;
        const lp0_ptr = mlx.mlx_array_data_float32(lp0_ev) orelse return error.MtpDraftUnreadable;
        const idx1_ptr = mlx.mlx_array_data_int32(idx1_ev) orelse return error.MtpDraftUnreadable;
        const lp1_ptr = mlx.mlx_array_data_float32(lp1_ev) orelse return error.MtpDraftUnreadable;

        const L0Item = struct {
            orig_row: usize,
            tok: u32,
            lp: f32,
        };
        var l0_items: [4]L0Item = undefined;
        for (0..w1) |j| {
            l0_items[j] = .{
                .orig_row = j,
                .tok = @intCast(idx0_ptr[j]),
                .lp = lp0_ptr[j],
            };
        }
        std.mem.sort(L0Item, l0_items[0..w1], {}, struct {
            fn lessThan(_: void, a: L0Item, b: L0Item) bool {
                if (a.lp != b.lp) return a.lp > b.lp;
                return a.tok < b.tok;
            }
        }.lessThan);

        var active_orig_row: [4]usize = undefined;
        for (0..w1) |j| {
            const item = l0_items[j];
            const stop_hit = std.mem.indexOfScalar(u32, stops, item.tok) != null;
            const idx = tree.len;
            tree.tokens[idx] = item.tok;
            tree.parents[idx] = 0;
            tree.cum_lp[idx] = item.lp;
            tree.is_stop[idx] = stop_hit;
            tree.len += 1;
            if (!stop_hit) {
                active_idx[active_cnt] = idx;
                active_orig_row[active_cnt] = item.orig_row;
                active_cnt += 1;
            }
        }

        if (active_cnt > 0) {
            var pool: [max_tree_nodes * 4]BeamItem = undefined;
            var pool_n: usize = 0;
            for (0..active_cnt) |pi| {
                const p_tree = active_idx[pi];
                const orig_r = active_orig_row[pi];
                for (0..per_parent_k) |kj| {
                    const off = orig_r * per_parent_k + kj;
                    pool[pool_n] = .{
                        .parent_local = pi,
                        .tok = @intCast(idx1_ptr[off]),
                        .cum_lp = tree.cum_lp[p_tree] + lp1_ptr[off],
                    };
                    pool_n += 1;
                }
            }
            std.mem.sort(BeamItem, pool[0..pool_n], {}, struct {
                fn lessThan(_: void, a: BeamItem, b: BeamItem) bool {
                    if (a.cum_lp != b.cum_lp) return a.cum_lp > b.cum_lp;
                    if (a.parent_local != b.parent_local) return a.parent_local < b.parent_local;
                    return a.tok < b.tok;
                }
            }.lessThan);

            const sel = @min(l1_take_total, pool_n);
            var next_active_idx: [max_tree_nodes]usize = undefined;
            var next_active_cnt: usize = 0;
            for (0..sel) |si| {
                const item = pool[si];
                const p_tree = active_idx[item.parent_local];
                const stop_hit = std.mem.indexOfScalar(u32, stops, item.tok) != null;
                const n_idx = tree.len;
                tree.tokens[n_idx] = item.tok;
                tree.parents[n_idx] = @intCast(p_tree);
                tree.cum_lp[n_idx] = item.cum_lp;
                tree.is_stop[n_idx] = stop_hit;
                tree.len += 1;
                if (!stop_hit and need_l2_stream) {
                    const orig_r = active_orig_row[item.parent_local];
                    next_active_idx[next_active_cnt] = n_idx;
                    cur_parent_stream_rows[next_active_cnt] = @intCast(orig_r);
                    draft_kv.step_parents[next_active_cnt] = 1 + @as(i32, @intCast(orig_r));
                    next_active_cnt += 1;
                }
            }
            if (need_l2_stream and next_active_cnt > 0) {
                cur_streams = res1.stream;
                res1.stream = .{ .ctx = null };
                @memcpy(active_idx[0..next_active_cnt], next_active_idx[0..next_active_cnt]);
                active_cnt = next_active_cnt;
            } else {
                active_cnt = 0;
            }
        }
        lvl = 3;
    } else {
        cur_streams = try headForwardTopK(m, mw, mtp_slot, &draft_kv, mtp_slot.last_stream, tok0_arr, @intCast(p0), ang0_opt, max_levels >= 2, w1, suppress_mask, cand_buf[0..w1]);

        for (0..w1) |j| {
            const tok = cand_buf[j].tok;
            const stop_hit = std.mem.indexOfScalar(u32, stops, tok) != null;
            const idx = tree.len;
            tree.tokens[idx] = tok;
            tree.parents[idx] = 0;
            tree.cum_lp[idx] = cand_buf[j].lp;
            tree.is_stop[idx] = stop_hit;
            tree.len += 1;
            if (!stop_hit) {
                active_idx[active_cnt] = idx;
                active_cnt += 1;
            }
        }

        // Map each active tree node to its stream row in `cur_streams` and KV window index in `draft_kv.k_new`.
        for (0..active_cnt) |i| {
            cur_parent_stream_rows[i] = 0; // All L1 nodes share root's stream row 0.
            draft_kv.step_parents[i] = 0;
        }
    }

    while (lvl <= max_levels and active_cnt > 0 and tree.len < max_tree_nodes) : (lvl += 1) {
        const w_budget = widths[lvl - 1];
        const rem_nodes = max_tree_nodes - tree.len;
        const take_total: usize = @min(@as(usize, w_budget), rem_nodes);
        if (take_total == 0) break;

        // Build batched stream [1, active_cnt, hc*hidden] and token_ids [1, active_cnt] for `active_idx`.
        var tok_i32: [max_tree_nodes]i32 = undefined;
        for (0..active_cnt) |i| {
            tok_i32[i] = @intCast(tree.tokens[active_idx[i]]);
        }
        const tok_arr = mlx.mlx_array_new_data(&tok_i32, &[_]c_int{ 1, @intCast(active_cnt) }, 2, .int32);
        defer _ = mlx.mlx_array_free(tok_arr);

        const cur_s_len = mlx.getShape(cur_streams)[1];
        const in_streams = if (isSequentialPrefix(cur_parent_stream_rows[0..active_cnt])) blk_seq: {
            if (@as(c_int, @intCast(active_cnt)) == cur_s_len) break :blk_seq try cmm.cloneArr(cur_streams);
            var sl_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sl_s);
            try mlx.check(mlx.mlx_slice(&sl_s, cur_streams, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(active_cnt), hc_cnt * hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            break :blk_seq sl_s;
        } else if (active_cnt == 1) blk_one: {
            const r0 = cur_parent_stream_rows[0];
            var sl_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sl_s);
            try mlx.check(mlx.mlx_slice(&sl_s, cur_streams, &[_]c_int{ 0, r0, 0 }, 3, &[_]c_int{ 1, r0 + 1, hc_cnt * hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            break :blk_one sl_s;
        } else blk_gs: {
            const r_arr = mlx.mlx_array_new_data(&cur_parent_stream_rows, &[_]c_int{@intCast(active_cnt)}, 1, .int32);
            defer _ = mlx.mlx_array_free(r_arr);
            var out_s = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out_s);
            try mlx.check(mlx.mlx_take_axis(&out_s, cur_streams, r_arr, 1, s));
            break :blk_gs out_s;
        };
        defer _ = mlx.mlx_array_free(in_streams);

        var ang_lvl: Array = .{ .ctx = null };
        defer cmm.freeArr(&ang_lvl);
        if (angles_base.ctx != null) ang_lvl = try sliceAngleRow(angles_base, lvl - 1, rd, s);
        const ang_lvl_opt: ?Array = if (ang_lvl.ctx != null) ang_lvl else null;

        const base_win_prev: c_int = if (draft_kv.k_new.ctx != null) mlx.getShape(draft_kv.k_new)[2] else @intCast(draft_kv.step_cnt);
        draft_kv.level_depth = @intCast(lvl - 1);
        const need_stream = (lvl < max_levels);
        const per_parent_k: u32 = @min(@as(u32, @intCast(@min(take_total, 4))), @as(u32, @intCast(c.vocab_size)));
        var next_streams = try headForwardTopK(m, mw, mtp_slot, &draft_kv, in_streams, tok_arr, @intCast(p0 + lvl - 1), ang_lvl_opt, need_stream, per_parent_k, suppress_mask, cand_buf[0 .. active_cnt * per_parent_k]);
        errdefer cmm.freeArr(&next_streams);

        var pool: [max_tree_nodes * 4]BeamItem = undefined;
        var pool_n: usize = 0;
        for (0..active_cnt) |pi| {
            const p_tree = active_idx[pi];
            for (0..per_parent_k) |kj| {
                const cnd = cand_buf[pi * per_parent_k + kj];
                pool[pool_n] = .{
                    .parent_local = pi,
                    .tok = cnd.tok,
                    .cum_lp = tree.cum_lp[p_tree] + cnd.lp,
                };
                pool_n += 1;
            }
        }
        std.mem.sort(BeamItem, pool[0..pool_n], {}, struct {
            fn lessThan(_: void, a: BeamItem, b: BeamItem) bool {
                if (a.cum_lp != b.cum_lp) return a.cum_lp > b.cum_lp;
                if (a.parent_local != b.parent_local) return a.parent_local < b.parent_local;
                return a.tok < b.tok;
            }
        }.lessThan);

        // Save window index for each active node in `cur_level` (for next level's `step_parents`).
        for (0..active_cnt) |i| {
            active_win_idx[i] = base_win_prev + @as(i32, @intCast(i));
        }

        const sel = @min(take_total, pool_n);
        var next_active_idx: [max_tree_nodes]usize = undefined;
        var next_parent_stream: [max_tree_nodes]i32 = undefined;
        var next_step_parents: [max_tree_nodes]i32 = undefined;
        var next_active_cnt: usize = 0;

        for (0..sel) |si| {
            const item = pool[si];
            const p_tree = active_idx[item.parent_local];
            const stop_hit = std.mem.indexOfScalar(u32, stops, item.tok) != null;
            const n_idx = tree.len;
            tree.tokens[n_idx] = item.tok;
            tree.parents[n_idx] = @intCast(p_tree);
            tree.cum_lp[n_idx] = item.cum_lp;
            tree.is_stop[n_idx] = stop_hit;
            tree.len += 1;
            if (!stop_hit) {
                next_active_idx[next_active_cnt] = n_idx;
                next_parent_stream[next_active_cnt] = @intCast(item.parent_local);
                next_step_parents[next_active_cnt] = active_win_idx[item.parent_local];
                next_active_cnt += 1;
            }
        }

        cmm.freeArr(&cur_streams);
        cur_streams = next_streams;
        @memcpy(active_idx[0..next_active_cnt], next_active_idx[0..next_active_cnt]);
        @memcpy(cur_parent_stream_rows[0..next_active_cnt], next_parent_stream[0..next_active_cnt]);
        @memcpy(draft_kv.step_parents[0..next_active_cnt], next_step_parents[0..next_active_cnt]);
        active_cnt = next_active_cnt;
    }

    tree.finalize();
    draft_k0_out.* = draft_kv.k0;
    draft_kv.k0 = .{ .ctx = null };
    draft_v0_out.* = draft_kv.v0;
    draft_kv.v0 = .{ .ctx = null };
    draft_qsa_k0_out.* = draft_kv.qsa_k0;
    draft_kv.qsa_k0 = .{ .ctx = null };
    return tree;
}

fn openRound(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    f: *const abi.Forward,
    greedy_verify: bool,
    logits_out: *Array,
    draft_probs_out: ?*Array,
) !OpenRound {
    if (draft_probs_out) |dp_out| cmm.freeArr(dp_out);
    // A draft queued by the last round is used only by this round's DFlash2 tree draft; every other path frees it.
    var queued_draft: ?draft_overlap.PreDraft = mtp_slot.pre_draft;
    mtp_slot.pre_draft = null;
    defer draft_overlap.drop(&queued_draft);
    var df2_tree_round = false;
    var df2_max_d: usize = 0;
    var df2_tree_w: usize = 0;
    if (mw) |mwp| {
        if (m.dflash2 == null) try flushPendingObserve(m, mwp, mtp_slot);
    }
    const prof_on = profEnabled();
    const t_open0: u64 = if (prof_on) mtpProfNowNs() else 0;
    var detail_stats: MtpDetailStats = .{};
    var is_detail_round = false;
    tl_mtp_detail = null;
    defer tl_mtp_detail = null;
    const s = m.s;
    const c = m.config;
    const cache_ops = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len == 0) return error.MissingCacheHandle;
    const cache = f.caches.slice()[0];
    if (f.tokens.len == 0) return error.InvalidTokenCount;
    const t1_tok = f.tokens.slice()[0];
    const p0: u64 = if (f.positions.len > 0) f.positions.slice()[0] else 0;

    const copy_drafts: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32)))
        f.draft_ids.slice()
    else
        &.{};
    const stops = stopTokensOf(f);
    const use_dflash2 = (m.dflash2 != null);
    const cap: u32 = @min(f.accept_cap, @as(u32, abi.max_round_tokens - 1));
    const depth: u32 = if (use_dflash2) @intCast(m.dflash2.?.draftCount()) else configuredDraftDepth();
    const can_draft = mtp_slot.has_last_stream and mtp_slot.last_pos + 1 == p0 and cap > 0 and (depth > 0 or copy_drafts.len > 0);
    const use_tree = !use_dflash2 and mw != null and can_draft and greedy_verify and treeEnabled() and copy_drafts.len == 0;
    const use_dflash2_tree = use_dflash2 and can_draft and greedy_verify and dflash2_mod.treeWidth() > 1 and copy_drafts.len == 0;

    var draft_k0: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&draft_k0);
    var draft_v0: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&draft_v0);
    var draft_qsa_k0: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&draft_qsa_k0);
    var lazy_draft_ids: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&lazy_draft_ids);
    var local_draft_probs: Array = .{ .ctx = null };
    defer cmm.freeArr(&local_draft_probs);

    var shared_angles: Array = .{ .ctx = null };
    defer cmm.freeArr(&shared_angles);

    var has_ple = false;
    for (m.layers) |*pl| {
        if (pl.ple != null) {
            has_ple = true;
            break;
        }
    }

    if (can_draft and profDetailEnabled() and p0 >= 1000 and g_prof_detail_round.fetchAdd(1, .monotonic) == 49) {
        is_detail_round = true;
        tl_mtp_detail = &detail_stats;
    }

    var tree: TreeSpec = undefined;
    if (use_tree) {
        const max_levels: u32 = @min(@as(u32, 8), @min(cap, depth));
        const widths = configuredTreeWidths();
        if (max_levels >= 1 and c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
            const rd: c_int = @intCast(c.rotaryDims());
            shared_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(max_levels + 1), m.allocator);
        }
        const sa_opt: ?Array = if (shared_angles.ctx != null) shared_angles else null;
        tree = try draftTree(m, mw.?, mtp_slot, t1_tok, p0, max_levels, widths, f.suppress_mask, stops, sa_opt, &draft_k0, &draft_v0, &draft_qsa_k0);
    } else if (use_dflash2_tree) {
        const dw = &m.dflash2.?;
        const ds = try mtp_slot.ensureDflash2(m.allocator, dw);
        _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);
        if (ds.absLen() == p0) {
            const tw: usize = @min(dflash2_mod.treeWidth(), max_tree_nodes);
            const max_d = @min(dflash2_mod.maxDraftTokens(dw.draftCount()), @as(usize, cap));
            const sm_opt: ?Array = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
            const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;
            const max_ch = dflash2_mod.treeMaxChildren();
            const key: draft_overlap.Key = .{
                .epoch = ds.epoch,
                .p0 = p0,
                .anchor = t1_tok,
                .suppress = draft_overlap.maskKey(f.suppress_mask.ctx),
                .stops_hash = draft_overlap.stopsHash(stops),
                .max_d = max_d,
                .tree_w = tw,
                .max_children = max_ch,
            };
            df2_tree_round = true;
            df2_max_d = max_d;
            df2_tree_w = tw;
            const t_res = if (draft_overlap.take(&queued_draft, key)) |pd_taken| blk_q: {
                var pd = pd_taken;
                defer pd.deinit();
                break :blk_q try draft_overlap.treeOf(&pd, t1_tok, tw, max_ch, stops);
            } else try ds.draftTreeBlock(dw, t1_tok, m.embed_w, &m.lm_head, q2_opt, sm_opt, stops, max_d, tw, max_ch);
            tree = .{ .len = t_res.len };
            @memcpy(tree.tokens[0..t_res.len], t_res.tokens[0..t_res.len]);
            @memcpy(tree.parents[0..t_res.len], t_res.parents[0..t_res.len]);
            @memcpy(tree.is_stop[0..t_res.len], t_res.is_stop[0..t_res.len]);
            tree.finalize();
            if (test_tree_sink) |sink| sink.* = tree;
            if (is_detail_round) detail_stats.draft_steps = @intCast(tree.len -| 1);
            if (tree.max_depth >= 1 and c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
                const rd: c_int = @intCast(c.rotaryDims());
                shared_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(tree.max_depth + 1), m.allocator);
            }
        } else {
            tree = TreeSpec.initLinear(&[_]u32{t1_tok});
        }
    } else {
        var k_draft: u32 = if (!can_draft) 0 else if (copy_drafts.len > 0) @intCast(@min(copy_drafts.len, cap)) else if (!use_dflash2 and adaptiveEnabled()) blk_ad: {
            const min_d = adaptiveMinDepth();
            const max_d = adaptiveMaxDepth();
            if (!g_ev_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged EV adaptive MTP (min={d}, max={d}, start={d})\n", .{ min_d, max_d, depth });
            }
            const base_d = evPlanDepth(&mtp_slot.ev_acc, &mtp_slot.ev_cost_ms, &mtp_slot.ev_cost_n, min_d, max_d, mtp_slot.ev_last_depth, mtp_slot.ev_rounds);
            break :blk_ad @min(base_d, cap);
        } else @min(depth, cap);
        if (can_draft and copy_drafts.len == 0 and !use_dflash2 and adaptiveEnabled()) {
            mtp_slot.ev_last_depth = k_draft;
        }
        var round_tokens: [max_tree_nodes]u32 = @splat(0);
        round_tokens[0] = t1_tok;
        if (k_draft > 0 and copy_drafts.len > 0) {
            const max_copy_w: u32 = if (use_dflash2)
                @intCast(@max(@as(usize, 8), dflash2_mod.treeWidth()))
            else
                @intCast(tnx.hint8_gemv.max_m);
            const kd: u32 = @min(k_draft, @min(max_copy_w -| 1, @as(u32, @intCast(max_tree_nodes - 1))));
            @memcpy(round_tokens[1 .. 1 + kd], copy_drafts[0..kd]);
            k_draft = kd;
        } else if (k_draft > 0 and use_dflash2) {
            const dw = &m.dflash2.?;
            const ds = try mtp_slot.ensureDflash2(m.allocator, dw);
            _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);
            if (ds.absLen() == p0) {
                const sm_opt: ?Array = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
                const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;
                const do_sample_df2 = !greedy_verify and dflash2_mod.sampleDraftEnabled() and
                    f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and
                    f.draft_temperature > 0.0 and std.math.isFinite(f.draft_temperature);
                const n_need = if (do_sample_df2)
                    dflash2_mod.df2CardAdaptiveWidth(mtp_slot.ev_acc[0], dflash2_mod.maxDraftTokens(dw.draftCount()))
                else
                    dflash2_mod.maxDraftTokens(dw.draftCount());
                const kd = @min(@as(usize, k_draft), n_need);
                if (do_sample_df2) {
                    var sampled = try ds.draftBlockSampled(dw, t1_tok, m.embed_w, &m.lm_head, q2_opt, sm_opt, f.draft_temperature, f.draft_seed, kd);
                    errdefer sampled.deinit();
                    var produced_n = @min(sampled.len, kd);
                    for (0..produced_n) |di| {
                        round_tokens[1 + di] = sampled.tokens[di];
                        if (std.mem.indexOfScalar(u32, stops, sampled.tokens[di]) != null) {
                            produced_n = di + 1;
                            break;
                        }
                    }
                    if (produced_n == 0) {
                        sampled.deinit();
                    } else if (sampled.draft_probs.ctx != null) {
                        if (produced_n < sampled.len) {
                            const psh = mlx.getShape(sampled.draft_probs);
                            var sl_dp = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(sl_dp);
                            try mlx.check(mlx.mlx_slice(&sl_dp, sampled.draft_probs, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(produced_n), psh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
                            local_draft_probs = sl_dp;
                            sampled.deinit();
                        } else {
                            local_draft_probs = sampled.draft_probs;
                            sampled.draft_probs = .{ .ctx = null };
                        }
                    }
                    k_draft = @intCast(produced_n);
                } else {
                    var df_buf: [dflash2_mod.max_block_size]u32 = @splat(0);
                    var produced_n = try ds.draftBlock(dw, t1_tok, m.embed_w, &m.lm_head, q2_opt, sm_opt, df_buf[0..n_need]);
                    produced_n = @min(produced_n, kd);
                    for (0..produced_n) |di| {
                        round_tokens[1 + di] = df_buf[di];
                        if (std.mem.indexOfScalar(u32, stops, df_buf[di]) != null) {
                            produced_n = di + 1;
                            break;
                        }
                    }
                    k_draft = @intCast(produced_n);
                }
                if (is_detail_round) detail_stats.draft_steps = k_draft;
                if (k_draft >= 1 and c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
                    const rd: c_int = @intCast(c.rotaryDims());
                    shared_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(k_draft + 1), m.allocator);
                }
            } else {
                k_draft = 0;
            }
        } else if (k_draft > 0 and mw != null) {
            const mwp = mw.?;
            const kd: u32 = @min(k_draft, @as(u32, @intCast(max_tree_nodes - 1)));
            var det_d_t: u64 = if (is_detail_round) mtpProfNowNs() else 0;
            const qsa_lim: usize = c.indexer_budget + c.indexer_compress_ratio - 1;
            var draft_kv = try DraftHeadKv.init(mtp_slot, mtp_slot.head_kv.len + kd > qsa_lim, s);
            defer draft_kv.deinit();
            draft_kv.max_linear_steps = @intCast(kd);
            const rd: c_int = @intCast(c.rotaryDims());
            if (c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
                shared_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(kd + 1), m.allocator);
            }
            if (is_detail_round) {
                detail_stats.kv_init_ns = mtpProfNowNs() - det_d_t;
                detail_stats.draft_steps = kd;
            }

            var cur_stream = try cmm.cloneArr(mtp_slot.last_stream);
            defer cmm.freeArr(&cur_stream);
            const t1_i32: i32 = @intCast(t1_tok);
            const t1_arr = mlx.mlx_array_new_data(&t1_i32, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(t1_arr);
            var cur_tok_arr: Array = t1_arr;

            var draft_picks: [max_tree_nodes]Array = @splat(.{ .ctx = null });
            defer for (&draft_picks) |*dp| cmm.freeArr(dp);

            for (0..kd) |d_idx| {
                const step_pos: c_int = @intCast(p0 + d_idx);
                if (is_detail_round) {
                    tl_detail_step = d_idx;
                    det_d_t = mtpProfNowNs();
                }
                var ang_step: Array = .{ .ctx = null };
                defer cmm.freeArr(&ang_step);
                if (shared_angles.ctx != null) {
                    ang_step = try sliceAngleRow(shared_angles, d_idx, rd, s);
                }
                const ang_opt: ?Array = if (ang_step.ctx != null) ang_step else null;
                var h_out = try headForwardGreedy(m, mwp, mtp_slot, &draft_kv, cur_stream, cur_tok_arr, step_pos, ang_opt, f.suppress_mask);
                errdefer h_out.deinit();
                if (tl_mtp_detail == null and d_idx + 1 < kd) {
                    evalAsyncSlice(&[_]Array{ h_out.logits, h_out.stream });
                }
                if (is_detail_round and d_idx < 8) {
                    const tot_step = mtpProfNowNs() - det_d_t;
                    const lm_s = detail_stats.step_lm_ns[d_idx];
                    detail_stats.step_body_ns[d_idx] = if (tot_step > lm_s) tot_step - lm_s else 0;
                }

                draft_picks[d_idx] = h_out.logits;
                h_out.logits = .{ .ctx = null };

                cmm.freeArr(&cur_stream);
                cur_stream = h_out.stream;
                h_out.stream = .{ .ctx = null };

                if (d_idx + 1 < kd) {
                    cur_tok_arr = draft_picks[d_idx];
                }
            }

            const can_lazy_ple = !has_ple or (m.layers.len > 0 and m.layers[0].ple == null);
            if (greedy_verify and lazyDraftEnabled() and can_lazy_ple and !is_detail_round and !g_force_sync_draft_for_test) {
                var id_parts: [max_tree_nodes]Array = undefined;
                id_parts[0] = t1_arr;
                for (0..kd) |d_idx| id_parts[1 + d_idx] = draft_picks[d_idx];
                lazy_draft_ids = try concatList(id_parts[0 .. 1 + kd], 0, s);
                evalAsyncSlice(&[_]Array{lazy_draft_ids});
                k_draft = kd;
            } else {
                if (is_detail_round) det_d_t = mtpProfNowNs();
                const eval_from: usize = if (is_detail_round) @min(@as(usize, kd), 8) else 0;
                const eval_cnt: usize = @as(usize, kd) - eval_from;
                if (eval_cnt == 1) {
                    try mlx.check(mlx.mlx_array_eval(draft_picks[eval_from]));
                } else if (eval_cnt > 1) {
                    const pvec = mlx.mlx_vector_array_new_data(draft_picks[eval_from..].ptr, eval_cnt);
                    defer _ = mlx.mlx_vector_array_free(pvec);
                    try mlx.check(mlx.mlx_eval(pvec));
                }
                if (is_detail_round) detail_stats.picks_eval_ns = mtpProfNowNs() - det_d_t;

                var produced: u32 = 0;
                for (0..kd) |d_idx| {
                    const p_ptr = mlx.mlx_array_data_int32(draft_picks[d_idx]) orelse return error.MtpDraftUnreadable;
                    const next_d: u32 = @intCast(p_ptr[0]);
                    round_tokens[1 + d_idx] = next_d;
                    produced += 1;
                    if (std.mem.indexOfScalar(u32, stops, next_d) != null) break;
                }
                k_draft = produced;
            }
            draft_k0 = draft_kv.k0;
            draft_kv.k0 = .{ .ctx = null };
            draft_v0 = draft_kv.v0;
            draft_kv.v0 = .{ .ctx = null };
            draft_qsa_k0 = draft_kv.qsa_k0;
            draft_kv.qsa_k0 = .{ .ctx = null };
        }
        tree = TreeSpec.initLinear(round_tokens[0 .. 1 + k_draft]);
    }

    var verify_cap: VerifyCapture = undefined;
    try verify_cap.initInPlace(c.linearLayerCount(), c.attnCacheLayerCount());
    errdefer verify_cap.deinit();
    const t_after_draft: u64 = if (prof_on) mtpProfNowNs() else 0;

    var verify_logits: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&verify_logits);
    var verify_stream: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&verify_stream);

    const pre_ang_verify: ?Array = if (shared_angles.ctx != null) shared_angles else null;
    const ids_ov_opt: ?Array = if (lazy_draft_ids.ctx != null) lazy_draft_ids else null;
    try trunkVerifyForward(
        m,
        trunk_slot,
        cache_ops,
        cache,
        &tree,
        @intCast(p0),
        greedy_verify,
        f.suppress_mask,
        pre_ang_verify,
        ids_ov_opt,
        &verify_cap,
        &verify_logits,
        &verify_stream,
    );
    const t_after_build: u64 = if (prof_on) mtpProfNowNs() else 0;
    if (is_detail_round) {
        const d = &detail_stats;
        const gdn_tot = d.gdn_qkvz_ns + d.gdn_ab_ns + d.gdn_core_ns + d.gdn_out_ns;
        const attn_tot = d.attn_proj_ns + d.attn_qsa_sel_ns + d.attn_sdpa_ns + d.attn_oproj_ns;
        const tv_tot = d.embed_ns + d.ple_ns + d.hc_attn_ns + gdn_tot + attn_tot + d.hc_mlp_ns + d.moe_ns + d.mixer_lm_ns;
        log.info(
            "[mtp_detail] round=50 draft_steps={d} kv_init={d:.2}ms step0=({d:.2}+{d:.2})ms step1=({d:.2}+{d:.2})ms picks={d:.2}ms | trunk(M={d})={d:.2}ms: embed={d:.2} ple={d:.2} hc_a(x40)={d:.2} gdn(x30)={d:.2}(qkvz={d:.2} ab={d:.2} core={d:.2} out={d:.2}) attn(x10)={d:.2}(proj={d:.2} qsa={d:.2} sdpa={d:.2} oproj={d:.2}) hc_m(x40)={d:.2} moe(x40)={d:.2} mixer_lm={d:.2}\n",
            .{
                d.draft_steps,
                MtpDetailStats.ms(d.kv_init_ns),
                MtpDetailStats.ms(d.step_body_ns[0]),
                MtpDetailStats.ms(d.step_lm_ns[0]),
                MtpDetailStats.ms(d.step_body_ns[1]),
                MtpDetailStats.ms(d.step_lm_ns[1]),
                MtpDetailStats.ms(d.picks_eval_ns),
                tree.len,
                MtpDetailStats.ms(tv_tot),
                MtpDetailStats.ms(d.embed_ns),
                MtpDetailStats.ms(d.ple_ns),
                MtpDetailStats.ms(d.hc_attn_ns),
                MtpDetailStats.ms(gdn_tot),
                MtpDetailStats.ms(d.gdn_qkvz_ns),
                MtpDetailStats.ms(d.gdn_ab_ns),
                MtpDetailStats.ms(d.gdn_core_ns),
                MtpDetailStats.ms(d.gdn_out_ns),
                MtpDetailStats.ms(attn_tot),
                MtpDetailStats.ms(d.attn_proj_ns),
                MtpDetailStats.ms(d.attn_qsa_sel_ns),
                MtpDetailStats.ms(d.attn_sdpa_ns),
                MtpDetailStats.ms(d.attn_oproj_ns),
                MtpDetailStats.ms(d.hc_mlp_ns),
                MtpDetailStats.ms(d.moe_ns),
                MtpDetailStats.ms(d.mixer_lm_ns),
            },
        );
    }

    cmm.freeArr(logits_out);
    logits_out.* = verify_logits;
    verify_logits = .{ .ctx = null };
    if (draft_probs_out) |dp_out| {
        dp_out.* = local_draft_probs;
        local_draft_probs = .{ .ctx = null };
    }
    return .{
        .p0 = p0,
        .tree = tree,
        .verify_stream = blk_vs: {
            const tmp = verify_stream;
            verify_stream = .{ .ctx = null };
            break :blk_vs tmp;
        },
        .verify_cap = blk_vc: {
            const tmp = verify_cap;
            verify_cap.n_lin = 0;
            verify_cap.n_full = 0;
            verify_cap.ple_conv_cat = .{ .ctx = null };
            @memset(&verify_cap.dflash2_caps, .{ .ctx = null });
            verify_cap.dflash2_cap_n = 0;
            break :blk_vc tmp;
        },
        .cache = cache,
        .cache_ops = cache_ops,
        .draft_k0 = blk_dk: {
            const tmp = draft_k0;
            draft_k0 = .{ .ctx = null };
            break :blk_dk tmp;
        },
        .draft_v0 = blk_dv: {
            const tmp = draft_v0;
            draft_v0 = .{ .ctx = null };
            break :blk_dv tmp;
        },
        .draft_qsa_k0 = blk_dq: {
            const tmp = draft_qsa_k0;
            draft_qsa_k0 = .{ .ctx = null };
            break :blk_dq tmp;
        },
        .lazy_draft_ids = blk_ld: {
            const tmp = lazy_draft_ids;
            lazy_draft_ids = .{ .ctx = null };
            break :blk_ld tmp;
        },
        .draft_ns = if (prof_on) t_after_draft - t_open0 else 0,
        .build_ns = if (prof_on) t_after_build - t_after_draft else 0,
        .used_copy_drafts = (copy_drafts.len > 0),
        .df2_tree_round = df2_tree_round,
        .df2_max_d = df2_max_d,
        .df2_tree_w = df2_tree_w,
    };
}

const CommitEvalBatch = struct {
    items: std.ArrayList(Array) = .empty,

    fn deinit(self: *CommitEvalBatch, alloc: std.mem.Allocator) void {
        for (self.items.items) |a| _ = mlx.mlx_array_free(a);
        self.items.deinit(alloc);
    }

    fn appendSlice(self: *CommitEvalBatch, alloc: std.mem.Allocator, arrs: []const Array) !void {
        if (arrs.len == 0) return;
        try self.items.ensureUnusedCapacity(alloc, arrs.len);
        for (arrs) |a| {
            if (a.ctx == null) continue;
            const cloned = try cmm.cloneArr(a);
            self.items.appendAssumeCapacity(cloned);
        }
    }

    fn flush(self: *CommitEvalBatch) void {
        if (self.items.items.len > 0) {
            evalAsyncSlice(self.items.items);
        }
    }
};

fn commitRound(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
) !void {
    return commitRoundWithEvalBatch(m, mw, trunk_slot, mtp_slot, open, path, null);
}

fn commitRoundWithEvalBatch(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
    eval_batch_opt: ?*CommitEvalBatch,
) !void {
    return commitRoundWithEvalBatchOpts(m, mw, trunk_slot, mtp_slot, open, path, eval_batch_opt, false);
}

fn commitRoundWithEvalBatchOpts(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_df2_ctx: bool,
) !void {
    return commitRoundWithEvalBatchOpts2(m, mw, trunk_slot, mtp_slot, open, path, eval_batch_opt, skip_df2_ctx, false);
}

fn commitRoundWithEvalBatchOpts2(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_df2_ctx: bool,
    skip_gdn: bool,
) !void {
    return commitRoundWithEvalBatchOpts3(m, mw, trunk_slot, mtp_slot, open, path, eval_batch_opt, skip_df2_ctx, skip_gdn, 0);
}

fn commitRoundWithEvalBatchOpts3(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_df2_ctx: bool,
    skip_gdn: bool,
    skip_qsa_mask: u16,
) !void {
    return commitRoundWithEvalBatchOpts4(m, mw, trunk_slot, mtp_slot, open, path, eval_batch_opt, skip_df2_ctx, skip_gdn, skip_qsa_mask, false);
}

fn commitRoundWithEvalBatchOpts4(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    path: []const i32,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_df2_ctx: bool,
    skip_gdn: bool,
    skip_qsa_mask: u16,
    skip_ple: bool,
) !void {
    if (path.len == 0 or path[0] != 0) return error.InvalidAcceptedCount;
    const accepted: u32 = @intCast(path.len - 1);
    const s = m.s;
    const c = m.config;
    const st3 = [_]c_int{ 1, 1, 1 };

    var owned_stack: [128]Array = undefined;
    var owned_cnt: usize = 0;
    var owned_heap: std.ArrayList(Array) = .empty;
    defer {
        for (owned_stack[0..owned_cnt]) |a| _ = mlx.mlx_array_free(a);
        for (owned_heap.items) |a| _ = mlx.mlx_array_free(a);
        owned_heap.deinit(m.allocator);
    }
    // Every array this round leaves in persistent slot state goes into the round's write set, its one owner
    // (`round_writes.zig`): `.now` is evaluated when the commit seals the round, `.next_verify` with the next verify's
    // last async step (MLX_SERVE_QWEN4_DFLASH2_DEFER_COMMIT=1/2).
    const w = &trunk_slot.round_writes;
    const alloc_w = m.allocator;
    const batch_items: ?*std.ArrayList(Array) = if (eval_batch_opt) |eb| &eb.items else null;
    const df2_defer: u8 = if (m.dflash2 != null) dflash2DeferCommitMode() else 0;
    const trunk_when: round_writes.When = if (df2_defer == 0) .now else .next_verify;

    const pushOwned = struct {
        fn add(alloc: std.mem.Allocator, stk: *[128]Array, cnt: *usize, hp: *std.ArrayList(Array), a: Array) !void {
            if (cnt.* < stk.len) {
                stk[cnt.*] = a;
                cnt.* += 1;
            } else {
                try hp.append(alloc, a);
            }
        }
    }.add;

    // 1. Advance trunk GDN via `gdn_dec.replay` along `path` (0 state_seq allocation).
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const gdn_geom: gdn_dec.Geometry = .{ .hk = hk, .hv = hv, .dk = dk, .dv = dv };
    const L: usize = path.len;
    var conv_rows: [3]i32 = undefined;
    for (0..3) |i| {
        const pos_seq = L + i;
        conv_rows[i] = if (pos_seq < 3) @intCast(pos_seq) else 3 + path[pos_seq - 3];
    }

    var path_idx_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&path_idx_arr);
    if (!isSequentialPrefix(path)) {
        path_idx_arr = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(L)}, 1, .int32);
    }
    const path_idx_opt: ?Array = if (path_idx_arr.ctx != null) path_idx_arr else null;

    // Every linear layer below replaces slot GDN state via `set_state`; drop batched-state cache
    // entries keyed on the old ctx pointers first (group fill re-populates after all lanes commit).
    if (!skip_gdn) {
        clearLazyGdnCommitForModel(@intFromPtr(m));
        if (trunk_slot.gdn_group_bound) {
            tombstoneSlotGdnBinding(trunk_slot);
        }
        if (open.verify_cap.gdn_persist_cap > 0 and open.verify_cap.gdn_persist_gen != 0 and open.verify_cap.gdn_persist_row >= 0) {
            tombstonePersistGdnRow(open.verify_cap.gdn_persist_gen, @intCast(open.verify_cap.gdn_persist_row));
        }
        if (gdnBatCacheAnyEnabled()) m.gdn_scratch.invalidateBatCache();
    }

    var gi: usize = 0;
    var qi: usize = 0;
    for (m.layers, 0..) |*l, li| {
        const l_u32: u32 = @intCast(li);
        switch (l.attn) {
            .linear => {
                if (skip_gdn) {
                    gi += 1;
                    continue;
                }
                const final_s = open.verify_cap.gdn_final_ssms[gi];
                const final_c = open.verify_cap.gdn_final_convs[gi];
                const root_s = open.verify_cap.gdn_root_ssms[gi];
                const cin_raw_fast = open.verify_cap.gdn_conv_inputs[gi];
                const bl = open.verify_cap.gdn_batch_lane;
                if (isSequentialPrefix(path) and path.len == open.tree.len and final_s.ctx != null and final_c.ctx != null) {
                    if (bl >= 0) {
                        const fs_sh = mlx.getShape(final_s);
                        const fc_sh = mlx.getShape(final_c);
                        var s_sl = mlx.mlx_array_new();
                        {
                            errdefer _ = mlx.mlx_array_free(s_sl);
                            try mlx.check(mlx.mlx_slice(&s_sl, final_s, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, fs_sh[1], fs_sh[2], fs_sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                            try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, s_sl);
                        }
                        var c_sl = mlx.mlx_array_new();
                        {
                            errdefer _ = mlx.mlx_array_free(c_sl);
                            try mlx.check(mlx.mlx_slice(&c_sl, final_c, &[_]c_int{ bl, 0, 0 }, 3, &[_]c_int{ bl + 1, fc_sh[1], fc_sh[2] }, 3, &st3, 3, s));
                            try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, c_sl);
                        }
                        const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = s_sl.ctx });
                        if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                        const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = c_sl.ctx });
                        if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                        // MLX_SERVE_QWEN4_GDN_SKIP_SLICE_EVAL=1: no eval in this commit; the next verify takes them.
                        const sl_when: round_writes.When = if (gdnSkipSliceEvalEnabled()) .next_verify else trunk_when;
                        try w.put(alloc_w, s_sl, sl_when);
                        try w.put(alloc_w, c_sl, sl_when);
                    } else {
                        const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = final_s.ctx });
                        if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                        const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = final_c.ctx });
                        if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                        try w.put(alloc_w, final_s, trunk_when);
                        try w.put(alloc_w, final_c, trunk_when);
                    }
                } else if (isSequentialPrefix(path) and path.len == 1 and !open.verify_cap.gdn_no_root and root_s.ctx != null and cin_raw_fast.ctx != null and bl >= 0) {
                    const rs_sh = mlx.getShape(root_s);
                    const ci_sh = mlx.getShape(cin_raw_fast);
                    var s_sl = mlx.mlx_array_new();
                    {
                        errdefer _ = mlx.mlx_array_free(s_sl);
                        try mlx.check(mlx.mlx_slice(&s_sl, root_s, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, rs_sh[1], rs_sh[2], rs_sh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                        try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, s_sl);
                    }
                    var c_sl = mlx.mlx_array_new();
                    {
                        errdefer _ = mlx.mlx_array_free(c_sl);
                        try mlx.check(mlx.mlx_slice(&c_sl, cin_raw_fast, &[_]c_int{ bl, 1, 0 }, 3, &[_]c_int{ bl + 1, 4, ci_sh[2] }, 3, &st3, 3, s));
                        try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, c_sl);
                    }
                    const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = s_sl.ctx });
                    if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                    const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = c_sl.ctx });
                    if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                    // MLX_SERVE_QWEN4_GDN_SKIP_SLICE_EVAL=1: no eval in this commit; the next verify takes them.
                    const sl_when: round_writes.When = if (gdnSkipSliceEvalEnabled()) .next_verify else trunk_when;
                    try w.put(alloc_w, s_sl, sl_when);
                    try w.put(alloc_w, c_sl, sl_when);
                } else {
                    const pw_raw = open.verify_cap.gdn_preworks[gi];
                    const cin_raw = open.verify_cap.gdn_conv_inputs[gi];
                    if (pw_raw.k.ctx != null and cin_raw.ctx != null) {
                        var lane_k: Array = .{ .ctx = null };
                        var lane_v: Array = .{ .ctx = null };
                        var lane_gb: Array = .{ .ctx = null };
                        var lane_cin: Array = .{ .ctx = null };
                        defer {
                            cmm.freeArr(&lane_k);
                            cmm.freeArr(&lane_v);
                            cmm.freeArr(&lane_gb);
                            cmm.freeArr(&lane_cin);
                        }
                        const pw_use: gdn_dec.Prework = if (bl >= 0) blk_pw: {
                            const ksh = mlx.getShape(pw_raw.k);
                            const vsh = mlx.getShape(pw_raw.v);
                            const gsh = mlx.getShape(pw_raw.gb);
                            const csh = mlx.getShape(cin_raw);
                            const st4 = [_]c_int{ 1, 1, 1, 1 };
                            var k_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(k_sl);
                            try mlx.check(mlx.mlx_slice(&k_sl, pw_raw.k, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, ksh[1], ksh[2], ksh[3] }, 4, &st4, 4, s));
                            lane_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_reshape(&lane_k, k_sl, &[_]c_int{ ksh[1], ksh[2], ksh[3] }, 3, s));
                            var v_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(v_sl);
                            try mlx.check(mlx.mlx_slice(&v_sl, pw_raw.v, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, vsh[1], vsh[2], vsh[3] }, 4, &st4, 4, s));
                            lane_v = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_reshape(&lane_v, v_sl, &[_]c_int{ vsh[1], vsh[2], vsh[3] }, 3, s));
                            var g_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(g_sl);
                            try mlx.check(mlx.mlx_slice(&g_sl, pw_raw.gb, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, gsh[1], gsh[2], gsh[3] }, 4, &st4, 4, s));
                            lane_gb = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_reshape(&lane_gb, g_sl, &[_]c_int{ gsh[1], gsh[2], gsh[3] }, 3, s));
                            lane_cin = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&lane_cin, cin_raw, &[_]c_int{ bl, 0, 0 }, 3, &[_]c_int{ bl + 1, csh[1], csh[2] }, 3, &st3, 3, s));
                            break :blk_pw .{ .k = lane_k, .v = lane_v, .gb = lane_gb };
                        } else pw_raw;
                        const cin_use: Array = if (bl >= 0) lane_cin else cin_raw;
                        var lane_ssm_in: Array = .{ .ctx = null };
                        defer cmm.freeArr(&lane_ssm_in);
                        const ssm_in: Array = if (open.verify_cap.gdn_persist_cap > 0 and open.verify_cap.gdn_root_ssms[gi].ctx != null and bl >= 0) blk_pssm: {
                            const rs_arr = open.verify_cap.gdn_root_ssms[gi];
                            const rsh = mlx.getShape(rs_arr);
                            const st4_s = [_]c_int{ 1, 1, 1, 1 };
                            lane_ssm_in = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&lane_ssm_in, rs_arr, &[_]c_int{ bl, 0, 0, 0 }, 4, &[_]c_int{ bl + 1, rsh[1], rsh[2], rsh[3] }, 4, &st4_s, 4, s));
                            break :blk_pssm lane_ssm_in;
                        } else blk_ossm: {
                            const ssm_raw = open.cache_ops.state(open.cache, l_u32, .ssm);
                            break :blk_ossm if (ssm_raw.ctx != null) .{ .ctx = ssm_raw.ctx } else open.verify_cap.gdn_ssm_zeros[gi];
                        };
                        const com = (try gdn_dec.replay(gdn_geom, ssm_in, pw_use, path, cin_use, conv_rows, s)) orelse return error.GdnReplayUnavailable;
                        {
                            errdefer {
                                _ = mlx.mlx_array_free(com.ssm_state);
                                _ = mlx.mlx_array_free(com.conv_state);
                            }
                            try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, com.ssm_state);
                        }
                        {
                            errdefer _ = mlx.mlx_array_free(com.conv_state);
                            try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, com.conv_state);
                        }
                        const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = com.ssm_state.ctx });
                        if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                        const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = com.conv_state.ctx });
                        if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                        try w.put(alloc_w, com.ssm_state, trunk_when);
                        try w.put(alloc_w, com.conv_state, trunk_when);
                    } else {
                        const fb_s = open.verify_cap.gdn_fb_ssms[gi];
                        const fb_c = open.verify_cap.gdn_fb_convs[gi];
                        if (fb_s.ctx == null or fb_c.ctx == null) return error.MissingVerifyCapture;
                        const last_i: c_int = path[L - 1];
                        const ssh = mlx.getShape(fb_s);
                        var s_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(s_sl);
                        if (ssh.len == 5) {
                            try mlx.check(mlx.mlx_slice(&s_sl, fb_s, &[_]c_int{ last_i, 0, 0, 0, 0 }, 5, &[_]c_int{ last_i + 1, ssh[1], ssh[2], ssh[3], ssh[4] }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
                            var s_re = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(s_re);
                            try mlx.check(mlx.mlx_reshape(&s_re, s_sl, &[_]c_int{ ssh[1], ssh[2], ssh[3], ssh[4] }, 4, s));
                            const s_owned = try detachCopy(s, s_re);
                            {
                                errdefer _ = mlx.mlx_array_free(s_owned);
                                try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, s_owned);
                            }
                            const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = s_owned.ctx });
                            if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                            try w.put(alloc_w, s_owned, trunk_when);
                        } else {
                            const s_owned = try detachCopy(s, fb_s);
                            {
                                errdefer _ = mlx.mlx_array_free(s_owned);
                                try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, s_owned);
                            }
                            const v_ssm = open.cache_ops.set_state(open.cache, l_u32, .ssm, .{ .ctx = s_owned.ctx });
                            if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                            try w.put(alloc_w, s_owned, trunk_when);
                        }
                        const csh = mlx.getShape(fb_c);
                        var c_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(c_sl);
                        if (csh.len == 4) {
                            try mlx.check(mlx.mlx_slice(&c_sl, fb_c, &[_]c_int{ last_i, 0, 0, 0 }, 4, &[_]c_int{ last_i + 1, csh[1], csh[2], csh[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                            var c_re = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(c_re);
                            try mlx.check(mlx.mlx_reshape(&c_re, c_sl, &[_]c_int{ csh[1], csh[2], csh[3] }, 3, s));
                            const c_owned = try detachCopy(s, c_re);
                            {
                                errdefer _ = mlx.mlx_array_free(c_owned);
                                try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, c_owned);
                            }
                            const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = c_owned.ctx });
                            if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                            try w.put(alloc_w, c_owned, trunk_when);
                        } else {
                            const c_owned = try detachCopy(s, fb_c);
                            {
                                errdefer _ = mlx.mlx_array_free(c_owned);
                                try pushOwned(m.allocator, &owned_stack, &owned_cnt, &owned_heap, c_owned);
                            }
                            const v_conv = open.cache_ops.set_state(open.cache, l_u32, .conv, .{ .ctx = c_owned.ctx });
                            if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                            try w.put(alloc_w, c_owned, trunk_when);
                        }
                    }
                }
                gi += 1;
            },
            .full => |*aw| {
                const qsa_is_batched = (open.verify_cap.qsa_batch_beg >= 0) and
                    ((open.verify_cap.qsa_batch_mask & (@as(u16, 1) << @intCast(qi))) != 0);
                // 2a. Append ONLY accepted `path` KV rows to KVCache.
                const k_ver = open.verify_cap.kv_ks[qi];
                const v_ver = open.verify_cap.kv_vs[qi];
                if (k_ver.ctx != null and v_ver.ctx != null) {
                    var k_acc: Array = .{ .ctx = null };
                    var v_acc: Array = .{ .ctx = null };
                    defer {
                        cmm.freeArr(&k_acc);
                        cmm.freeArr(&v_acc);
                    }
                    if (qsa_is_batched) {
                        const qb = open.verify_cap.qsa_batch_beg;
                        const ksh = mlx.getShape(k_ver);
                        const st4 = [_]c_int{ 1, 1, 1, 1 };
                        if (isSequentialPrefix(path)) {
                            const l_c: c_int = @intCast(L);
                            k_acc = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&k_acc, k_ver, &[_]c_int{ 0, 0, qb, 0 }, 4, &[_]c_int{ 1, ksh[1], qb + l_c, ksh[3] }, 4, &st4, 4, s));
                            v_acc = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&v_acc, v_ver, &[_]c_int{ 0, 0, qb, 0 }, 4, &[_]c_int{ 1, ksh[1], qb + l_c, ksh[3] }, 4, &st4, 4, s));
                        } else {
                            const qe = open.verify_cap.qsa_batch_end;
                            var k_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(k_sl);
                            try mlx.check(mlx.mlx_slice(&k_sl, k_ver, &[_]c_int{ 0, 0, qb, 0 }, 4, &[_]c_int{ 1, ksh[1], qe, ksh[3] }, 4, &st4, 4, s));
                            var v_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(v_sl);
                            try mlx.check(mlx.mlx_slice(&v_sl, v_ver, &[_]c_int{ 0, 0, qb, 0 }, 4, &[_]c_int{ 1, ksh[1], qe, ksh[3] }, 4, &st4, 4, s));
                            k_acc = try gatherRowsAxisWithIdx(k_sl, 2, path, path_idx_opt, s);
                            v_acc = try gatherRowsAxisWithIdx(v_sl, 2, path, path_idx_opt, s);
                        }
                    } else {
                        k_acc = try gatherRowsAxisWithIdx(k_ver, 2, path, path_idx_opt, s);
                        v_acc = try gatherRowsAxisWithIdx(v_ver, 2, path, path_idx_opt, s);
                    }
                    var kv_v: abi.KvView = .{};
                    const v_app = open.cache_ops.append(open.cache, @intCast(qi), .{ .ctx = k_acc.ctx }, .{ .ctx = v_acc.ctx }, 0, .{ .ctx = s.ctx }, &kv_v);
                    if (!v_app.isOk()) return error.CacheAppendFailed;
                    open.cache_ops.release(&kv_v);
                }

                // 2b. Commit ONLY accepted `path` raw keys to QSA pool.
                const qsa_skipped = qi < 16 and (skip_qsa_mask & (@as(u16, 1) << @intCast(qi))) != 0;
                const raw_k = open.verify_cap.qsa_raw_ks[qi];
                if (!qsa_skipped and raw_k.ctx != null) {
                    var rk_kept: Array = .{ .ctx = null };
                    defer cmm.freeArr(&rk_kept);
                    if (qsa_is_batched) {
                        const qb = open.verify_cap.qsa_batch_beg;
                        const rsh = mlx.getShape(raw_k);
                        if (isSequentialPrefix(path)) {
                            const l_c: c_int = @intCast(L);
                            rk_kept = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&rk_kept, raw_k, &[_]c_int{ 0, qb, 0 }, 3, &[_]c_int{ 1, qb + l_c, rsh[2] }, 3, &st3, 3, s));
                        } else {
                            const qe = open.verify_cap.qsa_batch_end;
                            var rk_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(rk_sl);
                            try mlx.check(mlx.mlx_slice(&rk_sl, raw_k, &[_]c_int{ 0, qb, 0 }, 3, &[_]c_int{ 1, qe, rsh[2] }, 3, &st3, 3, s));
                            rk_kept = try gatherRowsAxisWithIdx(rk_sl, 1, path, path_idx_opt, s);
                        }
                    } else {
                        rk_kept = try gatherRowsAxisWithIdx(raw_k, 1, path, path_idx_opt, s);
                    }
                    const ql = &trunk_slot.qsa_layers[li];
                    const prev_qsa_hist = ql.hist_len;
                    try qsaCommitRawKeys(c, aw, ql, rk_kept, prev_qsa_hist, 0, 1, @intCast(L), s);
                    // Within the dense budget no verify reads the pooled keys, so a block completed there is
                    // evaluated with this commit.
                    const ratio_c: c_int = @intCast(c.indexer_compress_ratio);
                    const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
                    const qsa_now = prev_qsa_hist + ratio_c <= qsa_budget_lim and @divTrunc(ql.hist_len, ratio_c) > @divTrunc(prev_qsa_hist, ratio_c);
                    try ql.putHeld(w, alloc_w, if (qsa_now) .now else trunk_when);
                }
                qi += 1;
            },
        }
    }

    // 3. Advance PLE state along `path`.
    if (skip_ple) {
        ple.advancePrevPath(&trunk_slot.ple_state, c.ngram_eos, open.tree.tokens[0..open.tree.len], path, c.ngram_size - 1);
        trunk_slot.ple_state.prev_valid = true;
    } else if (open.verify_cap.ple_conv_cat.ctx != null) {
        const psh = mlx.getShape(open.verify_cap.ple_conv_cat); // [1, state_len + W, hc * hidden]
        const state_len: c_int = @as(c_int, @intCast(c.ple_conv_kernel - 1)) * @as(c_int, @intCast(c.ngram_size));
        const st_u: usize = @intCast(state_len);
        const ple_new = if (isSequentialPrefix(path)) blk_ps: {
            var p_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_sl);
            try mlx.check(mlx.mlx_slice(&p_sl, open.verify_cap.ple_conv_cat, &[_]c_int{ 0, @intCast(L), 0 }, 3, &[_]c_int{ psh[0], @as(c_int, @intCast(L)) + state_len, psh[2] }, 3, &st3, 3, s));
            break :blk_ps try detachCopy(s, p_sl);
        } else blk_pg: {
            var ple_idx: [32]i32 = undefined;
            std.debug.assert(st_u <= ple_idx.len);
            for (0..st_u) |i| {
                const pos_seq = L + i;
                ple_idx[i] = if (pos_seq < st_u) @intCast(pos_seq) else state_len + path[pos_seq - st_u];
            }
            break :blk_pg try gatherRowsAxis(open.verify_cap.ple_conv_cat, 1, ple_idx[0..st_u], s);
        };
        cmm.freeArr(&trunk_slot.ple_state.conv_state);
        trunk_slot.ple_state.conv_state = ple_new;
        try w.put(alloc_w, ple_new, trunk_when);
        ple.advancePrevPath(&trunk_slot.ple_state, c.ngram_eos, open.tree.tokens[0..open.tree.len], path, c.ngram_size - 1);
        trunk_slot.ple_state.prev_valid = true;
    } else if (open.verify_cap.ple_persist_cap > 0) {
        if (trunk_slot.ple_group_bound) {
            tombstoneSlotPleBinding(trunk_slot);
        }
        if (open.verify_cap.ple_persist_gen != 0 and open.verify_cap.ple_persist_row >= 0) {
            tombstonePersistPleRow(open.verify_cap.ple_persist_gen, @intCast(open.verify_cap.ple_persist_row));
        }
        if (open.verify_cap.ple_batch_gvn.ctx != null and open.verify_cap.ple_batch_lane >= 0) {
            const gvn_bat = open.verify_cap.ple_batch_gvn;
            const gsh = mlx.getShape(gvn_bat);
            const orig_lane: c_int = open.verify_cap.ple_batch_lane;
            if (orig_lane < gsh[0]) {
                const state_len: c_int = @as(c_int, @intCast(c.ple_conv_kernel - 1)) * @as(c_int, @intCast(c.ngram_size));
                const st_u: usize = @intCast(state_len);
                var lane_gvn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(lane_gvn);
                try mlx.check(mlx.mlx_slice(&lane_gvn, gvn_bat, &[_]c_int{ orig_lane, 0, 0 }, 3, &[_]c_int{ orig_lane + 1, gsh[1], gsh[2] }, 3, &st3, 3, s));

                var lane_prev = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(lane_prev);
                if (open.verify_cap.ple_batch_prev.ctx != null and open.verify_cap.ple_persist_row >= 0) {
                    const prev_bat = open.verify_cap.ple_batch_prev;
                    const pvsh = mlx.getShape(prev_bat);
                    const pr: c_int = open.verify_cap.ple_persist_row;
                    if (pr < pvsh[0]) {
                        try mlx.check(mlx.mlx_slice(&lane_prev, prev_bat, &[_]c_int{ pr, 0, 0 }, 3, &[_]c_int{ pr + 1, pvsh[1], pvsh[2] }, 3, &st3, 3, s));
                    } else {
                        try mlx.check(mlx.mlx_zeros(&lane_prev, &[_]c_int{ 1, state_len, gsh[2] }, 3, .bfloat16, s));
                    }
                } else {
                    try mlx.check(mlx.mlx_zeros(&lane_prev, &[_]c_int{ 1, state_len, gsh[2] }, 3, .bfloat16, s));
                }

                const lane_cat = try concatSeq(lane_prev, lane_gvn, 1, s);
                defer _ = mlx.mlx_array_free(lane_cat);
                const csh = mlx.getShape(lane_cat);
                const ple_new = if (isSequentialPrefix(path)) blk_ps2: {
                    var p_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(p_sl);
                    try mlx.check(mlx.mlx_slice(&p_sl, lane_cat, &[_]c_int{ 0, @intCast(L), 0 }, 3, &[_]c_int{ csh[0], @as(c_int, @intCast(L)) + state_len, csh[2] }, 3, &st3, 3, s));
                    break :blk_ps2 try detachCopy(s, p_sl);
                } else blk_pg2: {
                    var ple_idx: [32]i32 = undefined;
                    std.debug.assert(st_u <= ple_idx.len);
                    for (0..st_u) |i| {
                        const pos_seq = L + i;
                        ple_idx[i] = if (pos_seq < st_u) @intCast(pos_seq) else state_len + path[pos_seq - st_u];
                    }
                    break :blk_pg2 try gatherRowsAxis(lane_cat, 1, ple_idx[0..st_u], s);
                };
                cmm.freeArr(&trunk_slot.ple_state.conv_state);
                trunk_slot.ple_state.conv_state = ple_new;
                try w.put(alloc_w, ple_new, trunk_when);
            }
        }
        ple.advancePrevPath(&trunk_slot.ple_state, c.ngram_eos, open.tree.tokens[0..open.tree.len], path, c.ngram_size - 1);
        trunk_slot.ple_state.prev_valid = true;
    }

    // 4. Sync drafter history (DFlash2 context captures OR MTP head streams).
    if (m.dflash2) |*dw| {
        // The drafter's context ring is read by the next draft, before the next verify.
        // Solo B=1: always flush drafter context `.now` (DF2_ASYNC_CTX=0 is strictly multi-stream B>=2).
        const ds_when: round_writes.When = if (df2_defer != 2 or open.used_copy_drafts or !cmm.inMultiStreamGroup() or df2AsyncCtxEnabled()) .now else .next_verify;
        if (!skip_df2_ctx) {
            const n_caps = dw.targetLayers().len;
            if (open.verify_cap.dflash2_cap_n == n_caps) {
                const ds = try mtp_slot.ensureDflash2(m.allocator, dw);
                _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);
                if (ds.absLen() == open.p0) {
                    var kept_caps: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
                    defer for (kept_caps[0..n_caps]) |ca| {
                        if (ca.ctx != null) _ = mlx.mlx_array_free(ca);
                    };
                    if (open.df2_padded) {
                        // The ring already holds this round's rows, padded (draft_overlap.dispatch): keep L of them.
                        ds.advancePadded(L);
                    } else {
                        const dbeg = open.verify_cap.dflash2_batch_beg;
                        for (0..n_caps) |ci| {
                            const full_c = open.verify_cap.dflash2_caps[ci];
                            if (full_c.ctx == null) return error.MissingDflash2Capture;
                            if (dbeg >= 0) {
                                const fsh = mlx.getShape(full_c);
                                if (isSequentialPrefix(path)) {
                                    const l_c: c_int = @intCast(L);
                                    var cap_sl = mlx.mlx_array_new();
                                    errdefer _ = mlx.mlx_array_free(cap_sl);
                                    try mlx.check(mlx.mlx_slice(&cap_sl, full_c, &[_]c_int{ 0, dbeg, 0 }, 3, &[_]c_int{ 1, dbeg + l_c, fsh[2] }, 3, &st3, 3, s));
                                    kept_caps[ci] = cap_sl;
                                } else {
                                    const dend = open.verify_cap.dflash2_batch_end;
                                    var cap_sl = mlx.mlx_array_new();
                                    defer _ = mlx.mlx_array_free(cap_sl);
                                    try mlx.check(mlx.mlx_slice(&cap_sl, full_c, &[_]c_int{ 0, dbeg, 0 }, 3, &[_]c_int{ 1, dend, fsh[2] }, 3, &st3, 3, s));
                                    kept_caps[ci] = try gatherRowsAxisWithIdx(cap_sl, 1, path, path_idx_opt, s);
                                }
                            } else if (L == open.tree.len and isSequentialPrefix(path)) {
                                kept_caps[ci] = try cmm.cloneArr(full_c);
                            } else {
                                kept_caps[ci] = try gatherRowsAxisWithIdx(full_c, 1, path, path_idx_opt, s);
                            }
                        }
                        try ds.appendContext(dw, kept_caps[0..n_caps], @intCast(open.p0));
                    }
                    for (ds.layers) |*lkv| {
                        if (lkv.k_buf.ctx != null) {
                            try w.put(alloc_w, lkv.k_buf, ds_when);
                            try w.put(alloc_w, lkv.v_buf, ds_when);
                        } else if (lkv.kv_buf.ctx != null) {
                            try w.put(alloc_w, lkv.kv_buf, ds_when);
                        }
                    }
                }
            }
        }
        try w.seal(alloc_w, batch_items);
        mtp_slot.last_pos = open.p0 + accepted;
        mtp_slot.has_last_stream = true;
        return;
    }

    const mwp = mw orelse {
        try w.seal(alloc_w, batch_items);
        mtp_slot.last_pos = open.p0 + accepted;
        mtp_slot.has_last_stream = true;
        return;
    };

    const path_streams = try gatherRowsAxisWithIdx(open.verify_stream, 1, path, path_idx_opt, s);
    defer _ = mlx.mlx_array_free(path_streams);
    const psh_s = mlx.getShape(path_streams);

    if (mtp_slot.has_last_stream and mtp_slot.last_pos + 1 == open.p0) {
        if (open.draft_k0.ctx != null and open.draft_v0.ctx != null and open.draft_qsa_k0.ctx != null) {
            if (mtp_slot.head_seq_offset == 0 and mtp_slot.head_pos_base < 0) {
                mtp_slot.head_pos_base = @intCast(open.p0);
            }
            try mtp_slot.head_kv.appendCommitNoEval(open.draft_k0, open.draft_v0, s);
            try qsaCommitRawKeys(
                c,
                &mwp.self_attn,
                &mtp_slot.head_qsa.layer,
                open.draft_qsa_k0,
                mtp_slot.head_qsa.layer.hist_len,
                mtp_slot.head_pos_base,
                1,
                1,
                s,
            );
            mtp_slot.head_seq_offset += 1;

            if (accepted > 0) {
                var kept = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kept);
                try mlx.check(mlx.mlx_slice(&kept, path_streams, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(accepted), psh_s[2] }, 3, &st3, 3, s));

                var commit_toks: [max_tree_nodes]u32 = undefined;
                for (path[1 .. 1 + accepted], 0..) |w_idx, i| commit_toks[i] = open.tree.tokens[@intCast(w_idx)];
                const tok_arr = mlx.mlx_array_new_data(commit_toks[0..accepted].ptr, &[_]c_int{@intCast(accepted)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(tok_arr);
                var h_out = try headForward(m, mwp, mtp_slot, kept, tok_arr, @intCast(open.p0 + 1), .none);
                h_out.deinit();
            }
        } else {
            const commit_streams = if (accepted == 0)
                try cmm.cloneArr(mtp_slot.last_stream)
            else blk_cs: {
                var kept = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kept);
                try mlx.check(mlx.mlx_slice(&kept, path_streams, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, @intCast(accepted), psh_s[2] }, 3, &st3, 3, s));
                break :blk_cs try concatSeq(mtp_slot.last_stream, kept, 1, s);
            };
            defer _ = mlx.mlx_array_free(commit_streams);

            var commit_toks: [max_tree_nodes]u32 = undefined;
            for (path, 0..) |w_idx, i| commit_toks[i] = open.tree.tokens[@intCast(w_idx)];
            const tok_arr = mlx.mlx_array_new_data(commit_toks[0..L].ptr, &[_]c_int{@intCast(L)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(tok_arr);
            var h_out = try headForward(m, mwp, mtp_slot, commit_streams, tok_arr, @intCast(open.p0), .none);
            h_out.deinit();
        }
        if (mtp_slot.head_kv.k_buf.ctx != null) try w.put(alloc_w, mtp_slot.head_kv.k_buf, trunk_when);
        if (mtp_slot.head_kv.v_buf.ctx != null) try w.put(alloc_w, mtp_slot.head_kv.v_buf, trunk_when);
        try mtp_slot.head_qsa.layer.putHeld(w, alloc_w, trunk_when);
    } else {
        mtp_slot.head_kv.reset();
        mtp_slot.head_qsa.deinit();
        mtp_slot.head_seq_offset = 0;
        mtp_slot.head_pos_base = -1;
    }

    // 5. Save trunk pre-mixer stream at winning leaf `path[L - 1]` as `last_stream`.
    const owned_last = if (L == 1 and open.tree.len == 1)
        try cmm.cloneArr(open.verify_stream)
    else if (L == 1)
        try detachCopy(s, path_streams)
    else blk_last: {
        const acc_c: c_int = @intCast(accepted);
        var last_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(last_sl);
        try mlx.check(mlx.mlx_slice(&last_sl, path_streams, &[_]c_int{ 0, acc_c, 0 }, 3, &[_]c_int{ 1, acc_c + 1, psh_s[2] }, 3, &st3, 3, s));
        break :blk_last try detachCopy(s, last_sl);
    };
    cmm.freeArr(&mtp_slot.last_stream);
    mtp_slot.last_stream = owned_last;
    try w.put(alloc_w, owned_last, trunk_when);
    try w.seal(alloc_w, batch_items);
    mtp_slot.last_pos = open.p0 + accepted;
    mtp_slot.has_last_stream = true;
}

/// Test seam: when set, a DFlash2 tree round copies its drafted tree here.
pub var test_tree_sink: ?*TreeSpec = null;
/// Test seam: when set, `draftStep` puts a handle to each of the round's DFlash2 taps here (the caller frees them).
pub var test_caps_sink: ?*[dflash2_mod.max_target_layers]Array = null;

var g_mtp_prof_rounds: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_open_ns: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_draft_ns: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_build_ns: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_eval_ns: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_commit_ns: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_toks: std.atomic.Value(u64) = .init(0);
var g_mtp_prof_nodes: std.atomic.Value(u64) = .init(0);

fn mtpProfNowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @intCast(@as(u128, @intCast(ts.sec)) * 1_000_000_000 + @as(u128, @intCast(ts.nsec)));
}

/// `draft_overlap.dispatch` for a solo greedy tree round, or null when the round is not eligible. The queued draft's
/// arrays go into this round's write set (`RoundWrites`), and `open.df2_padded` tells the commit the ring holds the
/// round's padded rows. A dispatch failure turns the overlap off and the round continues serially.
fn queueNextDraft(
    m: *load_mod.LoadedModel,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    open: *OpenRound,
    f: *const abi.Forward,
    verify_picks: Array,
    stops: []const u32,
    max_accept: usize,
) !?draft_overlap.PreDraft {
    const dw = if (m.dflash2) |*d| d else return null;
    const ds = if (mtp_slot.dflash2_state) |*d| d else return null;
    // Solo overlap mutates `ds.layers` directly; export any pool-bound row first if this slot transitioned from B>=2.
    _ = try m.df2_kv_pool.exportSlotIfBound(ds, m.s);
    const n_caps = dw.targetLayers().len;
    if (open.verify_cap.dflash2_cap_n != n_caps or ds.absLen() != open.p0) return null;
    // Solo rounds only: a batched verify's taps hold every lane's rows (`dflash2_batch_beg`), and its commit is the group's.
    if (open.verify_cap.dflash2_batch_beg >= 0 or cmm.inMultiStreamGroup()) return null;
    const armed = draft_overlap.arm(ds, dw, open.tree.len, @intCast(open.tree.max_depth), n_caps, open.df2_max_d, open.df2_tree_w) orelse return null;
    const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;
    const sm_opt: ?Array = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
    var pd = draft_overlap.dispatch(ds, dw, &armed, .{
        .want = verify_picks,
        .tokens = open.tree.tokens[0..open.tree.len],
        .parents = open.tree.parents[0..open.tree.len],
        .stops = stops,
        .max_accept = max_accept,
        .vocab = m.config.vocab_size,
        .p0 = open.p0,
        .caps = open.verify_cap.dflash2_caps[0..n_caps],
        .embed_w = m.embed_w,
        .lm_head = &m.lm_head,
        .q2_head = q2_opt,
        .suppress_mask = sm_opt,
    }) catch |e| {
        draft_overlap.disable(e);
        return null;
    };
    errdefer pd.deinit();
    const w = &trunk_slot.round_writes;
    try w.putAll(m.allocator, &[_]Array{ pd.cands.cands_flat, pd.cands.probs, pd.verdict.info }, .now);
    open.df2_padded = true;
    return pd;
}

/// Greedy `NativeDrafter.step` callback body:
/// drafts a chain or branching tree, runs 1 batched read-only trunk verify,
/// walks the longest greedy-matching path under `f.suppress_mask` & `f.stop_ids`,
/// commits ONLY the winning path, and populates `out.round`.
pub fn draftStep(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    if (trunk_slot.gdn_group_bound or trunk_slot.ple_group_bound) {
        if (f.cache_ops) |cops| {
            if (f.caches.len > 0) try flushSlotFromPersistentGroup(m, trunk_slot, f.caches.slice()[0], cops);
        }
    }
    const prof_on = profEnabled();
    const adapt_on = adaptiveEnabled();
    const t0: u64 = if (prof_on or adapt_on) mtpProfNowNs() else 0;
    if (mtp_slot.open_verify) |*prev| {
        prev.deinit();
        mtp_slot.open_verify = null;
    }

    var verify_picks: Array = .{ .ctx = null };
    defer cmm.freeArr(&verify_picks);
    var open = try openRound(m, mw, trunk_slot, mtp_slot, f, true, &verify_picks, null);
    defer open.deinit();
    const t1: u64 = if (prof_on) mtpProfNowNs() else 0;
    const stops = stopTokensOf(f);
    const max_accept: usize = @min(f.accept_cap, abi.max_round_tokens - 1);
    // The next round's draft, queued behind this verify (draft_overlap.zig owns the order).
    var queued: ?draft_overlap.PreDraft = null;
    defer draft_overlap.drop(&queued);
    if (open.df2_tree_round and open.lazy_draft_ids.ctx == null and !profDetailEnabled()) {
        queued = try queueNextDraft(m, trunk_slot, mtp_slot, &open, f, verify_picks, stops, max_accept);
    }
    if (test_caps_sink) |sink| {
        for (0..open.verify_cap.dflash2_cap_n) |ci| sink[ci] = try cmm.cloneArr(open.verify_cap.dflash2_caps[ci]);
    }
    if (open.lazy_draft_ids.ctx != null) {
        const ev_arrs = [_]Array{ verify_picks, open.lazy_draft_ids };
        const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_eval(ev_vec));
        const tok_ptr = mlx.mlx_array_data_int32(open.lazy_draft_ids) orelse return error.MtpDraftUnreadable;
        var eff_len: usize = 1;
        for (1..open.tree.len) |ti| {
            const dt_tok: u32 = @intCast(tok_ptr[ti]);
            open.tree.tokens[ti] = dt_tok;
            eff_len += 1;
            if (std.mem.indexOfScalar(u32, stops, dt_tok) != null) break;
        }
        open.tree.len = eff_len;
        open.tree.max_depth = @intCast(eff_len - 1);
    } else if (queued) |*qd| {
        const ev_arrs = [_]Array{ verify_picks, qd.verdict.info };
        const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
        defer _ = mlx.mlx_vector_array_free(ev_vec);
        try mlx.check(mlx.mlx_eval(ev_vec));
    } else {
        try mlx.check(mlx.mlx_array_eval(verify_picks));
    }
    const want = mlx.mlx_array_data_int32(verify_picks) orelse return error.MtpVerifyUnreadable;
    const t2: u64 = if (prof_on) mtpProfNowNs() else 0;

    const walk = try draft_overlap.greedyTreeWalk(
        open.tree.tokens[0..open.tree.len],
        open.tree.parents[0..open.tree.len],
        want[0..open.tree.len],
        stops,
        max_accept,
        m.config.vocab_size,
    );
    if (draft_overlap.test_walk_sink) |sink| sink.* = walk;
    const path = walk.path;
    const path_len = walk.path_len;
    const next_token = walk.next_token;
    const accepted: u32 = @intCast(path_len - 1);
    if (queued) |*qd| {
        if (!draft_overlap.check(qd, &walk)) {
            draft_overlap.drop(&queued);
            open.df2_padded = false;
        }
    }

    try commitRound(m, mw, trunk_slot, mtp_slot, &open, path[0..path_len]);
    if (draft_overlap.test_shadow_check and open.df2_padded) {
        const n_caps = open.verify_cap.dflash2_cap_n;
        _ = try draft_overlap.shadowCheck(&mtp_slot.dflash2_state.?, &m.dflash2.?, open.verify_cap.dflash2_caps[0..n_caps], path[0..path_len], open.tree.len, @intCast(open.p0), if (queued) |*qd| qd else null, m.s);
    }
    if (queued) |*qd| {
        if (open.df2_padded) {
            const ds = &mtp_slot.dflash2_state.?;
            try draft_overlap.seal(qd, .{
                .epoch = ds.epoch,
                .p0 = open.p0 + path_len,
                .anchor = next_token,
                .suppress = draft_overlap.maskKey(f.suppress_mask.ctx),
                .stops_hash = draft_overlap.stopsHash(stops),
                .max_d = open.df2_max_d,
                .tree_w = open.df2_tree_w,
                .max_children = dflash2_mod.treeMaxChildren(),
            }, f.suppress_mask.ctx);
            draft_overlap.drop(&mtp_slot.pre_draft);
            mtp_slot.pre_draft = qd.*;
            queued = null;
        }
    }
    const t3: u64 = if (prof_on or adapt_on) mtpProfNowNs() else 0;

    if (adapt_on and open.tree.len > 1) {
        const drafted: u32 = @intCast(open.tree.len - 1);
        if (open.tree.max_depth == @as(i32, @intCast(drafted))) {
            evObserveAccept(&mtp_slot.ev_acc, drafted, accepted, 0.08);
            const ms_tot: f32 = @floatCast(@as(f64, @floatFromInt(t3 - t0)) / 1e6);
            evObserveCost(&mtp_slot.ev_cost_ms, &mtp_slot.ev_cost_n, drafted, ms_tot);
            mtp_slot.ev_last_depth = drafted;
            mtp_slot.ev_rounds +|= 1;
        }
    }

    if (prof_on) {
        const rd = g_mtp_prof_rounds.fetchAdd(1, .monotonic) + 1;
        const oo = g_mtp_prof_open_ns.fetchAdd(t1 - t0, .monotonic) + (t1 - t0);
        const dd = g_mtp_prof_draft_ns.fetchAdd(open.draft_ns, .monotonic) + open.draft_ns;
        const bb = g_mtp_prof_build_ns.fetchAdd(open.build_ns, .monotonic) + open.build_ns;
        const ee = g_mtp_prof_eval_ns.fetchAdd(t2 - t1, .monotonic) + (t2 - t1);
        const cc = g_mtp_prof_commit_ns.fetchAdd(t3 - t2, .monotonic) + (t3 - t2);
        const tt = g_mtp_prof_toks.fetchAdd(1 + accepted, .monotonic) + (1 + accepted);
        const nn = g_mtp_prof_nodes.fetchAdd(open.tree.len, .monotonic) + open.tree.len;
        if (rd == 10 or rd % 50 == 0 or roundProfAll()) {
            const v_cur = @as(f64, @floatFromInt(open.build_ns + (t2 - t1))) / 1e6;
            const d_cur = @as(f64, @floatFromInt(open.draft_ns)) / 1e6;
            const c_cur = @as(f64, @floatFromInt(t3 - t2)) / 1e6;
            const t_cur = @as(f64, @floatFromInt(t3 - t0)) / 1e6;
            log.info("[HINT8_ROUND_PROF] lanes=1 w_rows={d} verify={d:.2} draft={d:.2} commit={d:.2} total={d:.2} build={d:.2} eval={d:.2} m_tot={d}\n", .{
                open.tree.len,
                v_cur,
                d_cur,
                c_cur,
                t_cur,
                @as(f64, @floatFromInt(open.build_ns)) / 1e6,
                @as(f64, @floatFromInt(t2 - t1)) / 1e6,
                open.tree.len,
            });
        }
        if (rd % 100 == 0) {
            const rf: f64 = @floatFromInt(rd);
            std.debug.print(
                "[mtp_prof] rounds={d} open={d:.2}ms (draft={d:.2}ms build={d:.2}ms) eval={d:.2}ms commit={d:.2}ms tot={d:.2}ms tok/rd={d:.2} w={d:.2}\n",
                .{
                    rd,
                    @as(f64, @floatFromInt(oo)) / (rf * 1e6),
                    @as(f64, @floatFromInt(dd)) / (rf * 1e6),
                    @as(f64, @floatFromInt(bb)) / (rf * 1e6),
                    @as(f64, @floatFromInt(ee)) / (rf * 1e6),
                    @as(f64, @floatFromInt(cc)) / (rf * 1e6),
                    @as(f64, @floatFromInt(oo + ee + cc)) / (rf * 1e6),
                    @as(f64, @floatFromInt(tt)) / rf,
                    @as(f64, @floatFromInt(nn)) / rf,
                },
            );
        }
    }

    out.round = .{
        .n = 1 + accepted,
        .accepted = accepted,
        .next_token = next_token,
        .rows = @intCast(open.tree.len),
        .position = open.p0 + 1 + accepted,
    };
    for (0..path_len) |i| {
        out.round.tokens[i] = open.tree.tokens[@intCast(path[i])];
    }
}

/// First half of a sampled round (`NativeDrafter.verify`):
/// drafts linearly from `t1`, runs read-only trunk verify, leaves capture on `mtp_slot.open_verify`,
/// and returns `out.round.tokens[0..n]` + `out.logits` `[n, vocab]` in `float32`.
pub fn draftVerify(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    if (trunk_slot.gdn_group_bound or trunk_slot.ple_group_bound) {
        if (f.cache_ops) |cops| {
            if (f.caches.len > 0) try flushSlotFromPersistentGroup(m, trunk_slot, f.caches.slice()[0], cops);
        }
    }
    if (mtp_slot.open_verify) |*prev| {
        prev.deinit();
        mtp_slot.open_verify = null;
    }
    const prof_on = profEnabled();
    if (adaptiveEnabled() or prof_on) mtp_slot.round_t0_ns = mtpProfNowNs();
    if (prof_on) {
        mtp_slot.round_draft_ns = 0;
        mtp_slot.round_verify_end_ns = 0;
    }

    var verify_logits: Array = .{ .ctx = null };
    defer cmm.freeArr(&verify_logits);
    var draft_probs: Array = .{ .ctx = null };
    defer cmm.freeArr(&draft_probs);
    var open = try openRound(m, mw, trunk_slot, mtp_slot, f, false, &verify_logits, &draft_probs);
    errdefer open.deinit();

    var logits_f32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits_f32);
    if (mlx.mlx_array_dtype(verify_logits) == .float32) {
        try mlx.check(mlx.mlx_array_set(&logits_f32, verify_logits));
    } else {
        try mlx.check(mlx.mlx_astype(&logits_f32, verify_logits, .float32, m.s));
    }

    const n: u32 = @intCast(open.tree.len);
    out.logits = .{ .ctx = logits_f32.ctx };
    if (draft_probs.ctx != null and out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array)) {
        out.draft_probs = .{ .ctx = draft_probs.ctx };
        draft_probs = .{ .ctx = null };
    }
    out.round = .{
        .n = n,
        .rows = n,
        .position = open.p0,
    };
    @memcpy(out.round.tokens[0..n], open.tree.tokens[0..n]);
    if (prof_on) {
        mtp_slot.round_draft_ns = open.draft_ns;
        mtp_slot.round_verify_end_ns = mtpProfNowNs();
    }
    mtp_slot.open_verify = open;
}

/// Second half of a sampled round (`NativeDrafter.finish`):
/// commits the first `1 + accepted` linear tokens of the open verify and populates `out.round.position`.
pub fn draftFinish(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    accepted: u32,
    out: *abi.ForwardOut,
) !void {
    return draftFinishWithEvalBatch(m, mw, trunk_slot, mtp_slot, accepted, out, null);
}

fn draftFinishWithEvalBatch(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    accepted: u32,
    out: *abi.ForwardOut,
    eval_batch_opt: ?*CommitEvalBatch,
) !void {
    return draftFinishWithEvalBatchOpts(m, mw, trunk_slot, mtp_slot, accepted, out, eval_batch_opt, false);
}

fn draftFinishWithEvalBatchOpts(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    accepted: u32,
    out: *abi.ForwardOut,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_gdn: bool,
) !void {
    return draftFinishWithEvalBatchOpts2(m, mw, trunk_slot, mtp_slot, accepted, out, eval_batch_opt, skip_gdn, false);
}

fn draftFinishWithEvalBatchOpts2(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    accepted: u32,
    out: *abi.ForwardOut,
    eval_batch_opt: ?*CommitEvalBatch,
    skip_gdn: bool,
    skip_ple: bool,
) !void {
    const prof_on = profEnabled();
    const t_c0: u64 = if (prof_on) mtpProfNowNs() else 0;
    var open = mtp_slot.open_verify orelse return error.MtpNoOpenVerify;
    mtp_slot.open_verify = null;
    defer open.deinit();

    if (open.already_committed) {
        if (accepted != 0) return error.InvalidAcceptedCount;
        out.round.position = open.p0 + 1;
        return;
    }

    const eff_len = open.effectiveTreeLen();
    if (1 + accepted > eff_len) return error.InvalidAcceptedCount;
    var path: [max_tree_nodes]i32 = undefined;
    for (0..1 + accepted) |i| path[i] = @intCast(i);
    try commitRoundWithEvalBatchOpts4(m, mw, trunk_slot, mtp_slot, &open, path[0 .. 1 + accepted], eval_batch_opt, false, skip_gdn, 0, skip_ple);
    const t_c1: u64 = if (prof_on or adaptiveEnabled()) mtpProfNowNs() else 0;
    if (adaptiveEnabled() and eff_len > 1) {
        const drafted: u32 = @intCast(eff_len - 1);
        if (open.tree.isLinearChain() or open.tree.max_depth == @as(i32, @intCast(drafted))) {
            evObserveAccept(&mtp_slot.ev_acc, drafted, accepted, 0.08);
            if (mtp_slot.round_t0_ns > 0) {
                const ms_tot: f32 = @floatCast(@as(f64, @floatFromInt(t_c1 -| mtp_slot.round_t0_ns)) / 1e6);
                evObserveCost(&mtp_slot.ev_cost_ms, &mtp_slot.ev_cost_n, drafted, ms_tot);
            }
            mtp_slot.ev_last_depth = drafted;
            mtp_slot.ev_rounds +|= 1;
        }
    }
    if (prof_on and mtp_slot.round_t0_ns > 0 and mtp_slot.round_verify_end_ns >= mtp_slot.round_t0_ns) {
        const t0_r = mtp_slot.round_t0_ns;
        const v_end = mtp_slot.round_verify_end_ns;
        const eval_ns = t_c0 -| v_end;
        const commit_ns = t_c1 -| t_c0;
        const open_ns = v_end -| t0_r;
        const tot_ns = t_c1 -| t0_r;
        const v_ns = open.build_ns + eval_ns;
        const rd = g_mtp_prof_rounds.fetchAdd(1, .monotonic) + 1;
        _ = g_mtp_prof_open_ns.fetchAdd(open_ns, .monotonic);
        _ = g_mtp_prof_draft_ns.fetchAdd(mtp_slot.round_draft_ns, .monotonic);
        _ = g_mtp_prof_build_ns.fetchAdd(open.build_ns, .monotonic);
        _ = g_mtp_prof_eval_ns.fetchAdd(eval_ns, .monotonic);
        _ = g_mtp_prof_commit_ns.fetchAdd(commit_ns, .monotonic);
        _ = g_mtp_prof_toks.fetchAdd(1 + accepted, .monotonic);
        _ = g_mtp_prof_nodes.fetchAdd(open.tree.len, .monotonic);
        if (rd == 10 or rd % 50 == 0 or roundProfAll()) {
            log.info("[HINT8_ROUND_PROF] lanes=1 w_rows={d} verify={d:.2} draft={d:.2} commit={d:.2} total={d:.2} build={d:.2} eval={d:.2} m_tot={d}\n", .{
                open.tree.len,
                @as(f64, @floatFromInt(v_ns)) / 1e6,
                @as(f64, @floatFromInt(mtp_slot.round_draft_ns)) / 1e6,
                @as(f64, @floatFromInt(commit_ns)) / 1e6,
                @as(f64, @floatFromInt(tot_ns)) / 1e6,
                @as(f64, @floatFromInt(open.build_ns)) / 1e6,
                @as(f64, @floatFromInt(eval_ns)) / 1e6,
                open.tree.len,
            });
        }
        mtp_slot.round_t0_ns = 0;
        mtp_slot.round_draft_ns = 0;
        mtp_slot.round_verify_end_ns = 0;
    }
    out.round.position = open.p0 + 1 + accepted;
}

fn matmulPreRotatedChunked2d(
    x_rot: Array, // [M, K]
    lw: *const h8l.LinearWeight,
    m_tot: c_int,
    out_dt: mlx.mlx_dtype,
    s: Stream,
) !Array {
    if (h8l.preRotNaxEligible(lw, m_tot, s)) {
        return h8l.matmulWithPreRotatedNax2d(x_rot, lw, m_tot, out_dt, s);
    }
    if (m_tot <= h8l.w8a16PreRotatedMaxM() and h8l.w8a16PreRotatedBatchEligible(lw, m_tot, out_dt, s)) {
        return h8l.matmulWithPreRotated2d(x_rot, lw, 1, m_tot, out_dt, s);
    }
    const max_m = tnx.hint8_gemv.max_m;
    if (m_tot <= max_m) {
        return matmulStandardHint8PreRotated2d(x_rot, lw, 1, m_tot, out_dt, s);
    }
    const k_dim = mlx.getShape(x_rot)[1];
    var parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
    var n_parts: usize = 0;
    defer for (0..n_parts) |pi| cmm.freeArr(&parts[pi]);
    const st2 = [_]c_int{ 1, 1 };
    var beg: c_int = 0;
    while (beg < m_tot) {
        const end = @min(beg + max_m, m_tot);
        var sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sub);
        try mlx.check(mlx.mlx_slice(&sub, x_rot, &[_]c_int{ beg, 0 }, 2, &[_]c_int{ end, k_dim }, 2, &st2, 2, s));
        const raw = try matmulStandardHint8PreRotated2d(sub, lw, 1, end - beg, out_dt, s);
        if (mlx.mlx_array_ndim(raw) == 2) {
            parts[n_parts] = raw;
        } else {
            defer _ = mlx.mlx_array_free(raw);
            const raw_sh = mlx.getShape(raw);
            const out_cols = raw_sh[@as(usize, @intCast(mlx.mlx_array_ndim(raw) - 1))];
            var flat = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(flat);
            try mlx.check(mlx.mlx_reshape(&flat, raw, &[_]c_int{ end - beg, out_cols }, 2, s));
            parts[n_parts] = flat;
        }
        n_parts += 1;
        beg = end;
    }
    return try concatList(parts[0..n_parts], 0, s);
}

fn normalizeArgmax1d(pick_in: Array, chunk_m: c_int, s: Stream) !Array {
    var pick = pick_in;
    errdefer _ = mlx.mlx_array_free(pick);
    const p_sh = mlx.getShape(pick);
    if (p_sh.len != 1 or p_sh[0] != chunk_m) {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, pick, &[_]c_int{chunk_m}, 1, s));
        _ = mlx.mlx_array_free(pick);
        pick = flat;
    }
    if (mlx.mlx_array_dtype(pick) != .int32) {
        var p32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(p32);
        try mlx.check(mlx.mlx_astype(&p32, pick, .int32, s));
        _ = mlx.mlx_array_free(pick);
        pick = p32;
    }
    return pick;
}

fn greedyArgmaxFlat(
    m: *load_mod.LoadedModel,
    mixed: Array, // [1, M, H]
    m_tot: c_int,
    sm_opt: ?Array,
    s: Stream,
) !Array {
    const c = m.config;
    const h_dim: c_int = @intCast(c.hidden_size);
    const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (verifyLmQ2Enabled())
        (if (m.draft_lm_head_q2) |*q2w| q2w else null)
    else
        null;
    var try_q2 = (q2_opt != null);
    const q2_max_m = tnx.hint8_decode.q2MaxM();
    const gemv_max_m = tnx.hint8_gemv.max_m;
    var parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
    var n_parts: usize = 0;
    defer for (0..n_parts) |pi| cmm.freeArr(&parts[pi]);
    const st3 = [_]c_int{ 1, 1, 1 };
    var beg: c_int = 0;
    while (beg < m_tot) {
        if (try_q2) {
            const end_q2 = @min(beg + q2_max_m, m_tot);
            const chunk_m = end_q2 - beg;
            var sub_q2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sub_q2);
            if (beg == 0 and end_q2 == m_tot) {
                try mlx.check(mlx.mlx_array_set(&sub_q2, mixed));
            } else {
                try mlx.check(mlx.mlx_slice(&sub_q2, mixed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end_q2, h_dim }, 3, &st3, 3, s));
            }
            if (try h8l.greedyArgmaxQ2G64RerankHint8(sub_q2, q2_opt.?, &m.lm_head, @intCast(c.vocab_size), sm_opt, s)) |p| {
                const pick = try normalizeArgmax1d(p, chunk_m, s);
                if (beg == 0 and end_q2 == m_tot) return pick;
                parts[n_parts] = pick;
                n_parts += 1;
                beg = end_q2;
                continue;
            }
            try_q2 = false;
        }

        const end = @min(beg + gemv_max_m, m_tot);
        const chunk_m = end - beg;
        var sub = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sub);
        if (beg == 0 and end == m_tot) {
            try mlx.check(mlx.mlx_array_set(&sub, mixed));
        } else {
            try mlx.check(mlx.mlx_slice(&sub, mixed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, h_dim }, 3, &st3, 3, s));
        }

        var pick: Array = .{ .ctx = null };
        if (try h8l.greedyArgmaxHint8(sub, &m.lm_head, sm_opt, s)) |p| {
            pick = p;
        }
        if (pick.ctx == null) {
            const logits_c = try h8l.matmul(sub, &m.lm_head, null, s);
            defer _ = mlx.mlx_array_free(logits_c);
            var masked = logits_c;
            var masked_owned = false;
            defer if (masked_owned) {
                _ = mlx.mlx_array_free(masked);
            };
            if (sm_opt) |sm| {
                const neg_inf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(logits_c), s);
                defer _ = mlx.mlx_array_free(neg_inf);
                var m_out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(m_out);
                try mlx.check(mlx.mlx_where(&m_out, sm, neg_inf, logits_c, s));
                masked = m_out;
                masked_owned = true;
            }
            var am = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(am);
            try mlx.check(mlx.mlx_argmax_axis(&am, masked, -1, false, s));
            pick = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(pick);
            try mlx.check(mlx.mlx_astype(&pick, am, .int32, s));
        }

        const norm_pick = try normalizeArgmax1d(pick, chunk_m, s);
        if (beg == 0 and end == m_tot) return norm_pick;
        parts[n_parts] = norm_pick;
        n_parts += 1;
        beg = end;
    }
    return try concatList(parts[0..n_parts], 0, s);
}

pub fn trunkVerifyForwardGroup(
    m: *load_mod.LoadedModel,
    trunk_slots: []const *model_mod.SlotState,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    trees: []const TreeSpec,
    offsets: []const c_int,
    greedy_only: bool,
    suppress_masks: []const abi.Array,
    caps_out: []VerifyCapture,
    logits_out: []Array,
    argmax_out: *Array,
    streams_out: []Array,
) !void {
    const n_lanes = trees.len;
    if (n_lanes == 0 or n_lanes > max_group_lanes or trunk_slots.len != n_lanes or caches.len != n_lanes or
        offsets.len != n_lanes or suppress_masks.len != n_lanes or caps_out.len != n_lanes or
        (streams_out.len != 0 and streams_out.len != n_lanes))
    {
        return error.InvalidVerifyGroup;
    }
    if (!greedy_only and logits_out.len != n_lanes) return error.InvalidVerifyGroup;

    const prev_ms_grp = cmm.setMultiStreamGroup(n_lanes >= 2);
    defer _ = cmm.setMultiStreamGroup(prev_ms_grp);

    const s = m.s;
    const c = m.config;
    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden_i: c_int = @intCast(c.hidden_size);
    const st3 = [_]c_int{ 1, 1, 1 };
    var verify_repacked = false;
    if (m.gdn_scratch.hasActiveW1Persist()) {
        const w1_ep_before = m.gdn_scratch.w1PersistEpoch();
        for (0..n_lanes) |k_w1| try m.gdn_scratch.flushW1HandleIfBound(cache_ops, caches[k_w1], s);
        const w1_ep_after = m.gdn_scratch.w1PersistEpoch();
        if (w1_ep_after != w1_ep_before) verify_repacked = true;
    }

    var row_off: [max_group_lanes]c_int = @splat(0);
    var row_len: [max_group_lanes]c_int = @splat(0);
    var m_tot_usize: usize = 0;
    for (0..n_lanes) |k| {
        if (trees[k].len == 0 or trees[k].len > max_tree_nodes or !trees[k].isLinearChain()) return error.InvalidVerifyGroup;
        row_off[k] = @intCast(m_tot_usize);
        row_len[k] = @intCast(trees[k].len);
        m_tot_usize += trees[k].len;
    }
    const ids_flat_buf = try m.allocator.alloc(u32, m_tot_usize);
    defer m.allocator.free(ids_flat_buf);
    for (0..n_lanes) |k| {
        const off_u: usize = @intCast(row_off[k]);
        @memcpy(ids_flat_buf[off_u .. off_u + trees[k].len], trees[k].tokens[0..trees[k].len]);
    }
    const m_c: c_int = @intCast(m_tot_usize);

    var h = blk_emb: {
        const ids_arr = mlx.mlx_array_new_data(ids_flat_buf.ptr, &[_]c_int{m_c}, 1, .uint32);
        defer _ = mlx.mlx_array_free(ids_arr);
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, ids_arr, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk_emb tiled;
    };
    errdefer cmm.freeArr(&h);

    if (m.gdn_scratch.q_scale.ctx == null) try gdn.ensureScratch(c, &m.gdn_scratch, s);
    var qs_0d_owned: Array = .{ .ctx = null };
    var ks_0d_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&qs_0d_owned);
    defer cmm.freeArr(&ks_0d_owned);
    var sc_ver: struct { q_scale: Array, k_scale: Array, eps_arr: Array } = .{
        .q_scale = m.gdn_scratch.q_scale,
        .k_scale = m.gdn_scratch.k_scale,
        .eps_arr = m.gdn_scratch.eps_arr,
    };
    if (sc_ver.q_scale.ctx != null and mlx.mlx_array_ndim(sc_ver.q_scale) != 0) {
        qs_0d_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&qs_0d_owned, sc_ver.q_scale, s));
        sc_ver.q_scale = qs_0d_owned;
    }
    if (sc_ver.k_scale.ctx != null and mlx.mlx_array_ndim(sc_ver.k_scale) != 0) {
        ks_0d_owned = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_squeeze(&ks_0d_owned, sc_ver.k_scale, s));
        sc_ver.k_scale = ks_0d_owned;
    }

    const need_row_attn = rowAttnFitsTg(@intCast(c.num_attention_heads), @intCast(c.num_key_value_heads), @intCast(c.head_dim));
    const rd: c_int = @intCast(c.rotaryDims());
    const need_angles = (c.head_dim == 256);

    var lin_arrs_k: [max_group_lanes]*const LinearTreeArrays = undefined;
    var angles_k: [max_group_lanes]?Array = @splat(null);
    defer for (0..n_lanes) |k| {
        if (angles_k[k]) |ang| _ = mlx.mlx_array_free(ang);
    };
    var angles_all: Array = .{ .ctx = null };
    defer cmm.freeArr(&angles_all);
    var anc_all: Array = .{ .ctx = null };
    defer cmm.freeArr(&anc_all);
    var all_same_w = true;
    for (1..n_lanes) |k| {
        if (row_len[k] != row_len[0]) {
            all_same_w = false;
            break;
        }
    }
    const qsa_caches = try m.allocator.alloc(QsaTreeHostCache, n_lanes);
    defer m.allocator.free(qsa_caches);
    @memset(qsa_caches, .{});
    defer for (0..n_lanes) |k| qsa_caches[k].deinit();

    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var all_full_joined = attnJoinedFastEnabled() and mlx.streamIsGpu(s) and c.head_dim == 256 and
        mlx.mlx_array_dtype(h) == .bfloat16 and (rd == 32 or rd == 64 or rd == 128 or rd == 256);
    if (all_full_joined) {
        for (m.layers) |*pl| {
            if (pl.attn == .full and pl.attn.full.joined_qkvi == null) {
                all_full_joined = false;
                break;
            }
        }
    }
    var bat_angles_ok = false;
    if (need_angles and all_full_joined and m_c <= max_rope_bat_rows) {
        if (try ropeAngleRowsBatchDynamic(s, rd, c.rope_theta, offsets[0..n_lanes], row_len[0..n_lanes], m_c, m.allocator)) |ang_bat| {
            angles_all = ang_bat;
            bat_angles_ok = true;
        }
    }

    if (all_same_w) {
        const la0 = getLinearTreeArraysPtr(trees[0].len);
        for (0..n_lanes) |k| lin_arrs_k[k] = la0;
    } else {
        for (0..n_lanes) |k| lin_arrs_k[k] = getLinearTreeArraysPtr(trees[k].len);
    }

    var first_full_li: ?usize = null;
    if (c.indexer_compress_ratio == 4) {
        for (m.layers, 0..) |*l, li| {
            if (l.attn == .full) {
                first_full_li = li;
                break;
            }
        }
    }
    for (0..n_lanes) |k| {
        if (need_angles and !bat_angles_ok) {
            angles_k[k] = try ropeAngleRowsCached(s, rd, c.rope_theta, offsets[k], row_len[k], m.allocator);
        }
        if (first_full_li) |li| {
            const qsa_hist = trunk_slots[k].qsa_layers[li].hist_len;
            const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
            if (qsa_hist + trees[k].max_depth + 1 > qsa_budget_lim) {
                const n_htail = @rem(qsa_hist, 4);
                const n_extra: c_int = @divTrunc(n_htail + trees[k].max_depth + 1, 4);
                if (n_extra > 0 and n_extra <= 8 and n_htail >= 0 and n_htail < 4) {
                    const maxd_stride: usize = @intCast(trees[k].max_depth + 1);
                    qsa_caches[k].lin_htail = n_htail;
                    qsa_caches[k].lin_n_extra = n_extra;
                    qsa_caches[k].lin_gv = try getLinearQsaGv(trees[k].len, @intCast(n_htail), n_extra, trees[k].depths[0..trees[k].len], lin_arrs_k[k].paths_host[0 .. trees[k].len * maxd_stride], maxd_stride);
                }
            }
        }
    }
    if (need_angles and !bat_angles_ok) {
        var ang_raw: [max_group_lanes]Array = undefined;
        for (0..n_lanes) |k| ang_raw[k] = angles_k[k].?;
        angles_all = try concatList(ang_raw[0..n_lanes], 0, s);
    }
    if (n_lanes >= 2) {
        if (all_same_w) {
            anc_all = try getLinearGroupAnc(n_lanes, trees[0].len);
        } else {
            const anc_buf = try m.allocator.alloc(u32, m_tot_usize);
            defer m.allocator.free(anc_buf);
            var at: usize = 0;
            for (0..n_lanes) |k| {
                for (0..trees[k].len) |ti| {
                    anc_buf[at] = (@as(u32, 1) << @as(u5, @intCast(ti + 1))) - 1;
                    at += 1;
                }
            }
            anc_all = mlx.mlx_array_new_data(anc_buf.ptr, &[_]c_int{m_c}, 1, .uint32);
        }
    }

    var has_ple = false;
    for (m.layers) |*pl| {
        if (pl.ple != null) {
            has_ple = true;
            break;
        }
    }
    var pre_ple_emb: Array = blk_pe: {
        if (!has_ple) break :blk_pe .{ .ctx = null };
        if (n_lanes >= 2 and ple.pleGpuGatherEnabled()) {
            const glanes = try m.allocator.alloc(ple.TreeGatherLane, n_lanes);
            defer m.allocator.free(glanes);
            for (0..n_lanes) |gk| {
                glanes[gk] = ple.treeGatherLaneOf(
                    &trunk_slots[gk].ple_state,
                    trees[gk].tokens[0..trees[gk].len],
                    trees[gk].parents[0..trees[gk].len],
                );
            }
            if (try ple.gatherBatchGpu(m.allocator, &m.ple_hash, &m.ple_table, glanes[0..n_lanes], s)) |gpu_emb| {
                break :blk_pe gpu_emb;
            }
        }
        var ple_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
        defer for (0..n_lanes) |k| cmm.freeArr(&ple_parts[k]);
        for (0..n_lanes) |k| {
            ple_parts[k] = try ple.gatherEmbeddingTree(m.allocator, &m.ple_hash, &m.ple_table, &trunk_slots[k].ple_state, trees[k].tokens[0..trees[k].len], trees[k].parents[0..trees[k].len], row_len[k]);
        }
        break :blk_pe try concatList(ple_parts[0..n_lanes], 1, s);
    };
    defer cmm.freeArr(&pre_ple_emb);

    var gi: usize = 0;
    var qi: usize = 0;
    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const cadence = GroupCadence.resolve(cmm.inMultiStreamGroup(), groupEvalKick(), .{
        .kick = verifyEvalKick(), .schedule = verifyKickSchedEnabled(), .every = verifyEvalEvery(),
    });
    const kick = cadence.kick;
    const kick_sched = cadence.schedule;
    const ev_every = cadence.every;

    // Each lane's deferred writes from its last commit ride this verify's last async step (see trunkVerifyForward).
    var last_kick: ?usize = null;
    {
        var lk: usize = m.layers.len;
        while (lk > 0) {
            lk -= 1;
            if (lk + 1 < m.layers.len and verifyKicksAfter(lk, m.layers.len, kick_sched, kick, 0, false)) {
                last_kick = lk;
                break;
            }
        }
    }
    defer if (last_kick == null) for (trunk_slots) |ts| ts.round_writes.flushNext();
    const df2_tap_mode = if (m.dflash2 != null) dflash2_mod.tapMode() else .mean;
    const do_rl = model_mod.rooflineEnabled();
    const t_vg_start: i64 = if (do_rl) model_mod.monoNs() else 0;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_qsa_sel: i64 = 0;
    var ns_qsa_sdpa: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;

    // Plan persistent tombstoned GDN & PLE groups before entering the layer loop so any repack/flush
    // happens cleanly once up front (ZERO mid-forward flushes).
    const n_lin_cfg = m.config.linearLayerCount();
    const can_persist_gdn_round: bool = blk_pg_ok: {
        if (!groupPersistGdnEnabled() or !groupGdnLazyCommitEnabled() or !groupGdnBatchCommitEnabled() or
            !groupGdnNoRootEnabled() or !groupGdnFuseI8Enabled() or !gdnStateFastCommitEnabled() or
            !gdnStridedVerifyEnabled() or !gdnVerifySuperfuseEnabled() or !gdn.gdnDecode1DispEnabled())
            break :blk_pg_ok false;
        if (!all_same_w or row_len[0] < 2 or n_lanes < 2 or n_lanes > max_group_lanes or
            n_lin_cfg == 0 or n_lin_cfg > max_verify_lin or !mlx.streamIsGpu(s) or mlx.mlx_array_dtype(h) != .bfloat16)
            break :blk_pg_ok false;
        const hk_c: c_int = @intCast(c.linear_num_key_heads);
        const hv_c: c_int = @intCast(c.linear_num_value_heads);
        const dk_c: c_int = @intCast(c.linear_key_head_dim);
        const dv_c: c_int = @intCast(c.linear_value_head_dim);
        const conv_d: c_int = 2 * hk_c * dk_c + hv_c * dv_c;
        const val_d: c_int = hv_c * dv_c;
        if (c.linear_conv_kernel_dim != 4 or dk_c != 128 or dv_c != 128 or hv_c < 2 or @rem(hv_c, 2) != 0 or
            @rem(conv_d, 4) != 0 or @rem(conv_d + val_d, 4) != 0)
            break :blk_pg_ok false;
        const min_cm: c_int = @min(m_c, tnx.hint8_gemv.max_m);
        for (m.layers) |*pl| {
            if (pl.attn != .linear) continue;
            const gw_chk = &pl.attn.linear;
            if (gw_chk.joined_qkvz == null or gw_chk.joined_ab == null or gw_chk.joined_ab.? != .bf16) break :blk_pg_ok false;
            if (!h8l.preRotatedEligible(&gw_chk.out_proj, min_cm, s)) break :blk_pg_ok false;
            if (h8l.xrotF32Enabled() and h8l.preRotatedDtype(&gw_chk.out_proj, min_cm) != .bfloat16) break :blk_pg_ok false;
            if (!h8l.preRotNaxEligible(&gw_chk.out_proj, m_c, s) or gw_chk.out_proj != .hint8) break :blk_pg_ok false;
            const hw_chk = &gw_chk.out_proj.hint8;
            if (hw_chk.fmt.scale != .block or hw_chk.fmt.b != 256 or @as(c_int, @intCast(hw_chk.cols)) != val_d) break :blk_pg_ok false;
            const out_n: c_int = @intCast(hw_chk.rows);
            const out_k: c_int = @intCast(hw_chk.cols);
            const tile_mode = if (cmm.inMultiStreamGroup()) h8l.smallMBlockTileMode() else 0;
            const cfg_chk = if (tile_mode > 0)
                tnx.tune.qwen4SmallMBlockConfig(tile_mode, hw_chk.fmt, m_c, out_n, out_k) orelse tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k)
            else
                tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k);
            if (cfg_chk == null) break :blk_pg_ok false;
        }
        break :blk_pg_ok true;
    };

    var pgdn_rows: [max_group_lanes]i32 = @splat(0);
    var pgdn_cap: usize = 0;
    var pgdn_gen: u64 = 0;
    var pgdn_is_sparse: bool = false;
    var persist_gdn_hit: bool = false;
    var pgdn_row_map_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&pgdn_row_map_arr);
    {
        var any_gdn_bound = false;
        for (trunk_slots) |ts| {
            if (ts.gdn_group_bound) {
                any_gdn_bound = true;
                break;
            }
        }
        if (can_persist_gdn_round) {
            if (tryMatchPersistGdn(@intFromPtr(m), trunk_slots, &pgdn_rows, &pgdn_cap, &pgdn_gen, &pgdn_is_sparse)) {
                persist_gdn_hit = true;
                if (pgdn_is_sparse) {
                    pgdn_row_map_arr = mlx.mlx_array_new_data(&pgdn_rows, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
                }
            } else {
                verify_repacked = true;
                if (any_gdn_bound or g_persist_gdn_active.load(.acquire)) {
                    try flushAllPersistentGdn(m, s);
                }
            }
        } else if (any_gdn_bound) {
            verify_repacked = true;
            try flushAllPersistentGdn(m, s);
        }
    }

    const can_persist_ple_round: bool = groupPersistPleEnabled() and
        groupPleFusedEnabled() and
        has_ple and
        all_same_w and
        n_lanes >= 2 and n_lanes <= max_group_lanes and
        mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(h) == .bfloat16 and
        @rem(hidden_i, 256) == 0 and hidden_i >= 256 and hidden_i <= 4096 and
        hc_cnt >= 1 and hc_cnt <= 8 and
        c.ple_conv_kernel >= 1 and c.ple_conv_kernel <= 8;

    var pple_rows: [max_group_lanes]i32 = @splat(0);
    var pple_cap: usize = 0;
    var pple_gen: u64 = 0;
    var pple_is_sparse: bool = false;
    var persist_ple_hit: bool = false;
    var pple_row_map_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&pple_row_map_arr);
    {
        var any_ple_bound = false;
        for (trunk_slots) |ts| {
            if (ts.ple_group_bound) {
                any_ple_bound = true;
                break;
            }
        }
        if (can_persist_ple_round) {
            if (tryMatchPersistPle(@intFromPtr(m), trunk_slots, &pple_rows, &pple_cap, &pple_gen, &pple_is_sparse)) {
                persist_ple_hit = true;
                if (pple_is_sparse) {
                    pple_row_map_arr = mlx.mlx_array_new_data(&pple_rows, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
                }
            } else {
                verify_repacked = true;
                if (any_ple_bound or g_persist_ple_active.load(.acquire)) {
                    try flushAllPersistentPle(m, s);
                }
            }
        } else if (any_ple_bound) {
            verify_repacked = true;
            try flushAllPersistentPle(m, s);
        }
    }
    for (0..n_lanes) |k_vr| {
        caps_out[k_vr].verify_repacked = verify_repacked;
    }

    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            const tp0 = if (do_rl) model_mod.monoNs() else 0;
            try hc.hcFlush(c, &h, 1, m_c, &pending, s);
            var emb_cache: h8l.ActCache = .{};
            defer emb_cache.deinit();

            const k_size: c_int = @intCast(c.ple_conv_kernel);
            const dilation: c_int = @intCast(c.ngram_size);
            const state_len: c_int = (k_size - 1) * dilation;
            const ch = hc_cnt * hidden_i;

            const can_group_ple_fused = groupPleFusedEnabled() and
                mlx.streamIsGpu(s) and
                mlx.mlx_array_dtype(h) == .bfloat16 and
                @rem(hidden_i, 256) == 0 and hidden_i >= 256 and hidden_i <= 4096 and
                hc_cnt >= 1 and hc_cnt <= 8 and k_size >= 1 and k_size <= 8;

            if (can_group_ple_fused) {
                if (!g_group_ple_fused_logged.swap(true, .monotonic)) {
                    log.info("[qwen4_hint8] engaged fused PLE in trunkVerifyForwardGroup (B={d}, all_same_w={})\n", .{ n_lanes, all_same_w });
                }
                var stream_rc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(stream_rc);
                try mlx.check(mlx.mlx_contiguous(&stream_rc, h, false, s));

                if (all_same_w) {
                    const wk_bat = row_len[0];
                    const n_lanes_c: c_int = @intCast(n_lanes);
                    var stream_b = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(stream_b);
                    try mlx.check(mlx.mlx_reshape(&stream_b, stream_rc, &[_]c_int{ n_lanes_c, wk_bat, ch }, 3, s));

                    var gn = if (pw.joined_kv) |*jkv| blk_j: {
                        const j_out = try h8l.matmul(pre_ple_emb, jkv, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(j_out);
                        const j_sh = mlx.getShape(j_out);
                        var j_b = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(j_b);
                        try mlx.check(mlx.mlx_reshape(&j_b, j_out, &[_]c_int{ n_lanes_c, wk_bat, j_sh[2] }, 3, s));
                        break :blk_j try tnx.qwen4.ple.pleGateNormJoined(j_b, stream_b, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden_i, n_lanes_c, wk_bat, c.rms_norm_eps, s);
                    } else blk_sep: {
                        const kr = try h8l.matmul(pre_ple_emb, &pw.key_proj, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(kr);
                        const val = try h8l.matmul(pre_ple_emb, &pw.value_proj, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(val);
                        var kr_b = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(kr_b);
                        try mlx.check(mlx.mlx_reshape(&kr_b, kr, &[_]c_int{ n_lanes_c, wk_bat, ch }, 3, s));
                        var val_b = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(val_b);
                        try mlx.check(mlx.mlx_reshape(&val_b, val, &[_]c_int{ n_lanes_c, wk_bat, hidden_i }, 3, s));
                        break :blk_sep try tnx.qwen4.ple.pleGateNorm(kr_b, val_b, stream_b, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden_i, n_lanes_c, wk_bat, c.rms_norm_eps, s);
                    };
                    defer gn.deinit();

                    if (can_persist_ple_round) {
                        if (!g_group_persist_ple_logged.swap(true, .monotonic)) {
                            log.info("[qwen4_hint8] engaged persistent batched PLE state in trunkVerifyForwardGroup (B={d}, cap={d})\n", .{
                                n_lanes,
                                if (persist_ple_hit) pple_cap else n_lanes,
                            });
                        }
                        var prev_bat: Array = .{ .ctx = null };
                        defer cmm.freeArr(&prev_bat);
                        var has_prev_bat = false;
                        if (persist_ple_hit) {
                            prev_bat = try clonePersistPleConv(@intFromPtr(m), pple_gen);
                            has_prev_bat = (prev_bat.ctx != null);
                        } else {
                            for (0..n_lanes) |k| {
                                if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                                    has_prev_bat = true;
                                    break;
                                }
                            }
                            if (has_prev_bat) {
                                var zero_slot: Array = .{ .ctx = null };
                                defer cmm.freeArr(&zero_slot);
                                var prev_buf: [max_group_lanes]Array = @splat(.{ .ctx = null });
                                for (0..n_lanes) |k| {
                                    if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                                        prev_buf[k] = trunk_slots[k].ple_state.conv_state;
                                    } else {
                                        if (zero_slot.ctx == null) {
                                            zero_slot = mlx.mlx_array_new();
                                            try mlx.check(mlx.mlx_zeros(&zero_slot, &[_]c_int{ 1, state_len, ch }, 3, .bfloat16, s));
                                        }
                                        prev_buf[k] = zero_slot;
                                    }
                                }
                                prev_bat = try concatList(prev_buf[0..n_lanes], 0, s);
                            }
                        }

                        const prev_opt: ?Array = if (has_prev_bat) prev_bat else null;
                        const rm_ple_opt: ?Array = if (persist_ple_hit and pple_is_sparse) pple_row_map_arr else null;
                        const ca_out = try tnx.qwen4.ple.pleDilatedConvAddOutOnly(prev_opt, gn.gvn, gn.gv, stream_b, pw.conv_w, rm_ple_opt, n_lanes_c, wk_bat, ch, k_size, dilation, s);
                        defer _ = mlx.mlx_array_free(ca_out);

                        cmm.freeArr(&caps_out[0].ple_batch_prev);
                        cmm.freeArr(&caps_out[0].ple_batch_gvn);
                        if (has_prev_bat) {
                            caps_out[0].ple_batch_prev = prev_bat;
                            prev_bat = .{ .ctx = null };
                        }
                        caps_out[0].ple_batch_gvn = gn.gvn;
                        gn.gvn = .{ .ctx = null };
                        const out_ple_cap: c_int = if (persist_ple_hit) @intCast(pple_cap) else n_lanes_c;
                        const out_ple_gen: u64 = if (persist_ple_hit) pple_gen else 0;
                        caps_out[0].ple_persist_cap = out_ple_cap;
                        caps_out[0].ple_persist_gen = out_ple_gen;
                        for (0..n_lanes) |k| {
                            caps_out[k].ple_persist_cap = out_ple_cap;
                            caps_out[k].ple_persist_gen = out_ple_gen;
                            caps_out[k].ple_persist_row = if (persist_ple_hit) pple_rows[k] else @intCast(k);
                            caps_out[k].ple_batch_lane = @intCast(k);
                            if (!greedy_only and k > 0) {
                                cmm.freeArr(&caps_out[k].ple_batch_prev);
                                cmm.freeArr(&caps_out[k].ple_batch_gvn);
                                if (caps_out[0].ple_batch_prev.ctx != null) {
                                    caps_out[k].ple_batch_prev = try cmm.cloneArr(caps_out[0].ple_batch_prev);
                                }
                                caps_out[k].ple_batch_gvn = try cmm.cloneArr(caps_out[0].ple_batch_gvn);
                            }
                        }

                        var next_h = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(next_h);
                        try mlx.check(mlx.mlx_reshape(&next_h, ca_out, &[_]c_int{ 1, m_c, ch }, 3, s));
                        if (do_rl) {
                            model_mod.syncArr(next_h);
                            ns_ple += model_mod.monoNs() - tp0;
                        }
                        cmm.freeArr(&h);
                        h = next_h;
                    } else {
                        var any_prev = false;
                        for (0..n_lanes) |k| {
                            if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                                any_prev = true;
                                break;
                            }
                        }
                        var prev_bat = mlx.mlx_array_new();
                        defer cmm.freeArr(&prev_bat);
                        if (any_prev) {
                            var zero_slot: Array = .{ .ctx = null };
                            defer cmm.freeArr(&zero_slot);
                            var prev_buf: [max_group_lanes]Array = @splat(.{ .ctx = null });
                            for (0..n_lanes) |k| {
                                if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                                    prev_buf[k] = trunk_slots[k].ple_state.conv_state;
                                } else {
                                    if (zero_slot.ctx == null) {
                                        zero_slot = mlx.mlx_array_new();
                                        try mlx.check(mlx.mlx_zeros(&zero_slot, &[_]c_int{ 1, state_len, ch }, 3, .bfloat16, s));
                                    }
                                    prev_buf[k] = zero_slot;
                                }
                            }
                            prev_bat = try concatList(prev_buf[0..n_lanes], 0, s);
                        } else {
                            try mlx.check(mlx.mlx_zeros(&prev_bat, &[_]c_int{ n_lanes_c, state_len, ch }, 3, .bfloat16, s));
                        }

                        const conv_cat_bat = try concatSeq(prev_bat, gn.gvn, 1, s);
                        defer _ = mlx.mlx_array_free(conv_cat_bat);
                        if (n_lanes == 1) {
                            cmm.freeArr(&caps_out[0].ple_conv_cat);
                            caps_out[0].ple_conv_cat = try cmm.cloneArr(conv_cat_bat);
                        } else {
                            var cc_vec = mlx.mlx_vector_array_new();
                            defer _ = mlx.mlx_vector_array_free(cc_vec);
                            try mlx.check(mlx.mlx_split(&cc_vec, conv_cat_bat, @intCast(n_lanes), 0, s));
                            for (0..n_lanes) |k| {
                                var cc_k = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(cc_k);
                                try mlx.check(mlx.mlx_vector_array_get(&cc_k, cc_vec, k));
                                cmm.freeArr(&caps_out[k].ple_conv_cat);
                                caps_out[k].ple_conv_cat = cc_k;
                            }
                        }

                        const prev_opt: ?Array = if (any_prev) prev_bat else null;
                        var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev_opt, gn.gvn, gn.gv, stream_b, pw.conv_w, n_lanes_c, wk_bat, ch, k_size, dilation, s);
                        defer ca.deinit();
                        var next_h = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(next_h);
                        try mlx.check(mlx.mlx_reshape(&next_h, ca.out, &[_]c_int{ 1, m_c, ch }, 3, s));
                        if (do_rl) {
                            model_mod.syncArr(next_h);
                            ns_ple += model_mod.monoNs() - tp0;
                        }
                        cmm.freeArr(&h);
                        h = next_h;
                    }
                } else {
                    var gn = if (pw.joined_kv) |*jkv| blk_j: {
                        const j_out = try h8l.matmul(pre_ple_emb, jkv, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(j_out);
                        break :blk_j try tnx.qwen4.ple.pleGateNormJoined(j_out, stream_rc, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden_i, 1, m_c, c.rms_norm_eps, s);
                    } else blk_sep: {
                        const kr = try h8l.matmul(pre_ple_emb, &pw.key_proj, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(kr);
                        const val = try h8l.matmul(pre_ple_emb, &pw.value_proj, &emb_cache, s);
                        defer _ = mlx.mlx_array_free(val);
                        break :blk_sep try tnx.qwen4.ple.pleGateNorm(kr, val, stream_rc, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden_i, 1, m_c, c.rms_norm_eps, s);
                    };
                    defer gn.deinit();

                    var ple_outs: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..n_lanes) |k| cmm.freeArr(&ple_outs[k]);
                    for (0..n_lanes) |k| {
                        const beg = row_off[k];
                        const end = beg + row_len[k];
                        var gvn_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gvn_k);
                        try mlx.check(mlx.mlx_slice(&gvn_k, gn.gvn, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));
                        var gv_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(gv_k);
                        try mlx.check(mlx.mlx_slice(&gv_k, gn.gv, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));
                        var h_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(h_k);
                        try mlx.check(mlx.mlx_slice(&h_k, stream_rc, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));

                        var prev_st = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(prev_st);
                        if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                            try mlx.check(mlx.mlx_array_set(&prev_st, trunk_slots[k].ple_state.conv_state));
                        } else {
                            try mlx.check(mlx.mlx_zeros(&prev_st, &[_]c_int{ 1, state_len, ch }, 3, .bfloat16, s));
                        }
                        const conv_cat_k = try concatSeq(prev_st, gvn_k, 1, s);
                        cmm.freeArr(&caps_out[k].ple_conv_cat);
                        caps_out[k].ple_conv_cat = conv_cat_k;

                        const prev_opt: ?Array = if (trunk_slots[k].ple_state.conv_state.ctx != null) trunk_slots[k].ple_state.conv_state else null;
                        var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev_opt, gvn_k, gv_k, h_k, pw.conv_w, 1, row_len[k], ch, k_size, dilation, s);
                        _ = mlx.mlx_array_free(ca.new_state);
                        ple_outs[k] = ca.out;
                        ca.out = .{ .ctx = null };
                    }
                    const next_h = try concatList(ple_outs[0..n_lanes], 1, s);
                    if (do_rl) {
                        model_mod.syncArr(next_h);
                        ns_ple += model_mod.monoNs() - tp0;
                    }
                    cmm.freeArr(&h);
                    h = next_h;
                }
            } else {
                var key_raw: Array = .{ .ctx = null };
                var value: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&key_raw);
                    cmm.freeArr(&value);
                }
                if (pw.joined_kv) |*jkv| {
                    const j_out = try h8l.matmul(pre_ple_emb, jkv, &emb_cache, s);
                    defer _ = mlx.mlx_array_free(j_out);
                    const kw = hc_cnt * hidden_i;
                    key_raw = mlx.mlx_array_new();
                    value = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&key_raw, j_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m_c, kw }, 3, &st3, 3, s));
                    try mlx.check(mlx.mlx_slice(&value, j_out, &[_]c_int{ 0, 0, kw }, 3, &[_]c_int{ 1, m_c, kw + hidden_i }, 3, &st3, 3, s));
                } else {
                    key_raw = try h8l.matmul(pre_ple_emb, &pw.key_proj, &emb_cache, s);
                    value = try h8l.matmul(pre_ple_emb, &pw.value_proj, &emb_cache, s);
                }
                const key4 = try cmm.hcGroupNorm(key_raw, pw.norm_key, m.ones_hidden, hc_cnt, hidden_i, c.rms_norm_eps, 1, m_c, s);
                defer _ = mlx.mlx_array_free(key4);
                const query4 = try cmm.hcGroupNorm(h, pw.norm_query, m.ones_hidden, hc_cnt, hidden_i, c.rms_norm_eps, 1, m_c, s);
                defer _ = mlx.mlx_array_free(query4);
                var kq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kq);
                try mlx.check(mlx.mlx_multiply(&kq, key4, query4, s));
                var gate = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gate);
                try mlx.check(mlx.mlx_sum_axis(&gate, kq, -1, true, s));

                const gate_dt = mlx.mlx_array_dtype(gate);
                const inv_sqrt_h = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden_i))), gate_dt, s);
                defer _ = mlx.mlx_array_free(inv_sqrt_h);
                var gate_sc = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gate_sc);
                try mlx.check(mlx.mlx_multiply(&gate_sc, gate, inv_sqrt_h, s));

                var g_abs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_abs);
                try mlx.check(mlx.mlx_abs(&g_abs, gate_sc, s));
                const floor = try cmm.scalarOf(1e-6, gate_dt, s);
                defer _ = mlx.mlx_array_free(floor);
                var g_max = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_max);
                try mlx.check(mlx.mlx_maximum(&g_max, g_abs, floor, s));
                var g_sqrt = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_sqrt);
                try mlx.check(mlx.mlx_sqrt(&g_sqrt, g_max, s));
                var g_sign = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_sign);
                try mlx.check(mlx.mlx_sign(&g_sign, gate_sc, s));
                var g_signed = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_signed);
                try mlx.check(mlx.mlx_multiply(&g_signed, g_sqrt, g_sign, s));
                var g_sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_sig);
                try mlx.check(mlx.mlx_sigmoid(&g_sig, g_signed, s));

                var value4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(value4);
                try mlx.check(mlx.mlx_reshape(&value4, value, &[_]c_int{ 1, m_c, 1, hidden_i }, 4, s));
                var gv4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gv4);
                try mlx.check(mlx.mlx_multiply(&gv4, g_sig, value4, s));
                const flat_shape = [_]c_int{ 1, m_c, hc_cnt * hidden_i };
                var gv = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gv);
                try mlx.check(mlx.mlx_reshape(&gv, gv4, &flat_shape, 3, s));
                const gvn4 = try cmm.hcGroupNorm(gv, pw.norm_conv, m.ones_hidden, hc_cnt, hidden_i, c.rms_norm_eps, 1, m_c, s);
                defer _ = mlx.mlx_array_free(gvn4);
                var gvn = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(gvn);
                try mlx.check(mlx.mlx_reshape(&gvn, gvn4, &flat_shape, 3, s));

                var ple_outs: [max_group_lanes]Array = @splat(.{ .ctx = null });
                defer for (0..n_lanes) |k| cmm.freeArr(&ple_outs[k]);

                for (0..n_lanes) |k| {
                    const beg = row_off[k];
                    const end = beg + row_len[k];
                    var gvn_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gvn_k);
                    try mlx.check(mlx.mlx_slice(&gvn_k, gvn, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));
                    var gv_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gv_k);
                    try mlx.check(mlx.mlx_slice(&gv_k, gv, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));
                    var h_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(h_k);
                    try mlx.check(mlx.mlx_slice(&h_k, h, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch }, 3, &st3, 3, s));

                    var prev_st = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(prev_st);
                    if (trunk_slots[k].ple_state.conv_state.ctx != null) {
                        try mlx.check(mlx.mlx_array_set(&prev_st, trunk_slots[k].ple_state.conv_state));
                    } else {
                        try mlx.check(mlx.mlx_zeros(&prev_st, &[_]c_int{ 1, state_len, ch }, 3, .bfloat16, s));
                    }
                    const conv_cat_k = try concatSeq(prev_st, gvn_k, 1, s);
                    cmm.freeArr(&caps_out[k].ple_conv_cat);
                    caps_out[k].ple_conv_cat = conv_cat_k;

                    if (mlx.streamIsGpu(s) and ple.pleFusedEnabled()) {
                        const prev_opt: ?Array = if (trunk_slots[k].ple_state.conv_state.ctx != null) trunk_slots[k].ple_state.conv_state else null;
                        var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev_opt, gvn_k, gv_k, h_k, pw.conv_w, 1, row_len[k], ch, k_size, dilation, s);
                        _ = mlx.mlx_array_free(ca.new_state);
                        ple_outs[k] = ca.out;
                        ca.out = .{ .ctx = null };
                    } else {
                        var conv = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(conv);
                        try mlx.check(mlx.mlx_conv1d(&conv, conv_cat_k, pw.conv_w, 1, 0, dilation, ch, s));
                        const conv_act = try cmm.silu(conv, s);
                        defer _ = mlx.mlx_array_free(conv_act);
                        var addend = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(addend);
                        try mlx.check(mlx.mlx_add(&addend, gv_k, conv_act, s));
                        ple_outs[k] = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_add(&ple_outs[k], h_k, addend, s));
                    }
                }
                const next_h = try concatList(ple_outs[0..n_lanes], 1, s);
                if (do_rl) {
                    model_mod.syncArr(next_h);
                    ns_ple += model_mod.monoNs() - tp0;
                }
                cmm.freeArr(&h);
                h = next_h;
            }
        }

        const thc_a0 = if (do_rl) model_mod.monoNs() else 0;
        const compile_grp_on = !do_rl and model_mod.compileDecodeEnabled() and
            m_c <= @as(c_int, @intCast(model_mod.compile_max_m)) and mlx.streamIsGpu(s);
        const pend_ok_g = if (pending) |pd| !pd.hasDeferredMoe() else true;
        const prev_out_g: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.out else null) else null;
        const prev_inj_g: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.inj else null) else null;
        const use_reg_bv_g = compile_grp_on and pend_ok_g and l.attn == .linear and
            model_mod.canCompileRegionBVerify(m, li, h, prev_out_g, prev_inj_g, m_c);
        const use_reg_cv_g = !use_reg_bv_g and compile_grp_on and pend_ok_g and l.attn == .full and
            model_mod.canCompileRegionCVerify(m, li, h, prev_out_g, prev_inj_g, m_c);

        var pre_j_all_g: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_j_all_g);
        var pre_a = if (use_reg_bv_g) blk_rbvg: {
            var reg_bv = try model_mod.runRegionBVerify(m, li, h, prev_out_g, prev_inj_g, m_c);
            errdefer reg_bv.deinit();
            if (pending) |*pd| {
                pd.deinit();
                pending = null;
            }
            cmm.freeArr(&h);
            h = reg_bv.h_next;
            reg_bv.h_next = .{ .ctx = null };
            const mix_v = reg_bv.pre_a_mixed;
            reg_bv.pre_a_mixed = .{ .ctx = null };
            const inj_v = reg_bv.pre_a_inj;
            reg_bv.pre_a_inj = .{ .ctx = null };
            pre_j_all_g = reg_bv.j_all;
            reg_bv.j_all = .{ .ctx = null };
            reg_bv.deinit();
            break :blk_rbvg hc.HcRead{ .mixed = mix_v, .inj = inj_v };
        } else if (use_reg_cv_g) blk_rcvg: {
            var reg_cv = try model_mod.runRegionCVerify(m, li, h, prev_out_g, prev_inj_g, m_c);
            errdefer reg_cv.deinit();
            if (pending) |*pd| {
                pd.deinit();
                pending = null;
            }
            cmm.freeArr(&h);
            h = reg_cv.h_next;
            reg_cv.h_next = .{ .ctx = null };
            const mix_v = reg_cv.pre_a_mixed;
            reg_cv.pre_a_mixed = .{ .ctx = null };
            const inj_v = reg_cv.pre_a_inj;
            reg_cv.pre_a_inj = .{ .ctx = null };
            pre_j_all_g = reg_cv.j_all;
            reg_cv.j_all = .{ .ctx = null };
            reg_cv.deinit();
            break :blk_rcvg hc.HcRead{ .mixed = mix_v, .inj = inj_v };
        } else try hc.hcReadPending(c, &h, &l.hc_attn, m.ones_hidden, 1, m_c, &pending, s);
        defer pre_a.deinit();
        if (do_rl) {
            model_mod.syncArr(pre_a.mixed);
            ns_hc += model_mod.monoNs() - thc_a0;
        }
        if (m.dflash2) |*dw| {
            if (df2_tap_mode == .attn_mix) {
                if (dw.capturesLayer(layer_u32)) |cap_idx| {
                    const cap_n = dw.targetLayers().len;
                    for (0..n_lanes) |k| {
                        caps_out[k].dflash2_batch_beg = row_off[k];
                        caps_out[k].dflash2_batch_end = row_off[k] + row_len[k];
                        caps_out[k].dflash2_caps[cap_idx] = try cmm.cloneArr(pre_a.mixed);
                        caps_out[k].dflash2_cap_n = cap_n;
                    }
                }
            }
        }

        const tat0 = if (do_rl) model_mod.monoNs() else 0;
        var qsa_sel_layer_ns: i64 = 0;
        var qsa_sdpa_layer_ns: i64 = 0;
        const attn_out: Array = switch (l.attn) {
            .linear => |*gw| blk_gdn: {
                defer gi += 1;
                const hk: c_int = @intCast(c.linear_num_key_heads);
                const hv: c_int = @intCast(c.linear_num_value_heads);
                const dk: c_int = @intCast(c.linear_key_head_dim);
                const dv: c_int = @intCast(c.linear_value_head_dim);
                const key_dim: c_int = hk * dk;
                const value_dim: c_int = hv * dv;
                const conv_dim: c_int = key_dim * 2 + value_dim;
                const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
                const nkeep: c_int = kernel - 1;
                const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
                const a_log_use = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;

                var ac: h8l.ActCache = .{};
                defer ac.deinit();
                if (pre_a.mixed_rot.ctx != null) try ac.seedRot(pre_a.mixed.ctx, m_c, hidden_i, pre_a.mixed_rot);

                var j_all: Array = .{ .ctx = null };
                var qkv_owned: Array = .{ .ctx = null };
                var z_owned: Array = .{ .ctx = null };
                var ab_all: Array = .{ .ctx = null };
                var a_owned: Array = .{ .ctx = null };
                var b_owned: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&j_all);
                    cmm.freeArr(&qkv_owned);
                    cmm.freeArr(&z_owned);
                    cmm.freeArr(&ab_all);
                    cmm.freeArr(&a_owned);
                    cmm.freeArr(&b_owned);
                }
                if (pre_j_all_g.ctx != null) {
                    j_all = try cmm.cloneArr(pre_j_all_g);
                } else if (gw.joined_qkvz) |*jq| {
                    j_all = try h8l.matmul(pre_a.mixed, jq, &ac, s);
                } else {
                    qkv_owned = try h8l.matmul(pre_a.mixed, &gw.in_proj_qkv, &ac, s);
                    z_owned = try h8l.matmul(pre_a.mixed, &gw.in_proj_z, &ac, s);
                }

                const min_chunk_m: c_int = @min(m_c, tnx.hint8_gemv.max_m);
                const can_1disp_grp = gdnStridedVerifyEnabled() and
                    gdnVerifySuperfuseEnabled() and
                    gdn.gdnDecode1DispEnabled() and
                    gw.joined_qkvz != null and
                    gw.joined_ab != null and gw.joined_ab.? == .bf16 and
                    nkeep == 3 and dv == 128 and dk == 128 and @rem(hv, 2) == 0 and hv >= 2 and
                    @rem(conv_dim, 4) == 0 and @rem(conv_dim + value_dim, 4) == 0 and
                    mlx.streamIsGpu(s) and
                    mlx.mlx_array_dtype(pre_a.mixed) == .bfloat16 and
                    h8l.preRotatedEligible(&gw.out_proj, min_chunk_m, s) and
                    (!h8l.xrotF32Enabled() or h8l.preRotatedDtype(&gw.out_proj, min_chunk_m) == .bfloat16);

                if (can_1disp_grp and all_same_w and n_lanes <= max_group_lanes) {
                    const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, min_chunk_m);
                    const use_fin = gdnStateFastCommitEnabled();
                    const wk_bat = row_len[0];
                    const sc_mut = &m.gdn_scratch;
                    const use_bat_cache = groupGdnBatCacheEnabled() and @as(usize, layer_u32) < gdn.max_bat_cache_layers and n_lanes <= gdn.max_bat_cache_batch;

                    var conv_zero_own: Array = .{ .ctx = null };
                    defer cmm.freeArr(&conv_zero_own);
                    var ssm_zero_own: Array = .{ .ctx = null };
                    defer cmm.freeArr(&ssm_zero_own);
                    var conv_ins: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    var ssm_ins: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    var all_conv_raw_nonnull = true;
                    var all_ssm_raw_nonnull = true;

                    const out_blk_cfg: ?tnx.Config = if (use_fin and wk_bat >= 2 and groupGdnFuseI8Enabled() and
                        h8l.preRotNaxEligible(&gw.out_proj, m_c, s) and
                        gw.out_proj == .hint8 and
                        gw.out_proj.hint8.fmt.scale == .block and gw.out_proj.hint8.fmt.b == 256 and
                        @as(c_int, @intCast(gw.out_proj.hint8.cols)) == value_dim)
                    blk_cfg_i8: {
                        const hw_chk = &gw.out_proj.hint8;
                        const out_n: c_int = @intCast(hw_chk.rows);
                        const out_k: c_int = @intCast(hw_chk.cols);
                        const tile_mode = if (cmm.inMultiStreamGroup()) h8l.smallMBlockTileMode() else 0;
                        break :blk_cfg_i8 if (tile_mode > 0)
                            tnx.tune.qwen4SmallMBlockConfig(tile_mode, hw_chk.fmt, m_c, out_n, out_k) orelse tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k)
                        else
                            tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k);
                    } else null;
                    const use_fuse_i8 = out_blk_cfg != null;
                    const use_no_root_grp = groupGdnBatchCommitEnabled() and groupGdnNoRootEnabled() and
                        n_lanes >= 2 and n_lanes <= gdn.max_bat_cache_batch and mlx.streamIsGpu(s);
                    const lazy_commit_mode = groupGdnLazyCommitEnabled() and (use_bat_cache or can_persist_gdn_round) and use_fin and
                        wk_bat >= 2 and use_fuse_i8 and use_no_root_grp and gi < max_verify_lin;

                    var lazy_hit: ?LazyGdnLayerHit = null;
                    defer if (lazy_hit) |*lh| lh.deinit();
                    var used_persist_gdn_layer = false;
                    if (persist_gdn_hit and lazy_commit_mode) {
                        if (try tryTakePersistGdnLayer(@intFromPtr(m), pgdn_gen, gi, layer_u32)) |ph| {
                            lazy_hit = ph;
                            used_persist_gdn_layer = true;
                        }
                    }

                    if (!used_persist_gdn_layer) {
                        for (0..n_lanes) |k| {
                            const conv_raw = cache_ops.state(caches[k], layer_u32, .conv);
                            if (conv_raw.ctx == null) all_conv_raw_nonnull = false;
                            conv_ins[k] = if (conv_raw.ctx != null) .{ .ctx = conv_raw.ctx } else blk_ci: {
                                if (conv_zero_own.ctx == null) {
                                    conv_zero_own = mlx.mlx_array_new();
                                    try mlx.check(mlx.mlx_zeros(&conv_zero_own, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
                                }
                                break :blk_ci conv_zero_own;
                            };
                            const ssm_raw = cache_ops.state(caches[k], layer_u32, .ssm);
                            if (ssm_raw.ctx == null) all_ssm_raw_nonnull = false;
                            ssm_ins[k] = if (ssm_raw.ctx != null) .{ .ctx = ssm_raw.ctx } else blk_si: {
                                if (ssm_zero_own.ctx == null) {
                                    ssm_zero_own = mlx.mlx_array_new();
                                    try mlx.check(mlx.mlx_zeros(&ssm_zero_own, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                                }
                                caps_out[k].gdn_ssm_zeros[gi] = try cmm.cloneArr(ssm_zero_own);
                                break :blk_si ssm_zero_own;
                            };
                        }
                        if (!can_persist_gdn_round and lazy_commit_mode and use_bat_cache and all_conv_raw_nonnull and all_ssm_raw_nonnull) {
                            lazy_hit = try tryTakeLazyGdnLayer(
                                @intFromPtr(m),
                                sc_mut.batEpoch(),
                                n_lanes,
                                gi,
                                layer_u32,
                                conv_ins[0..n_lanes],
                                ssm_ins[0..n_lanes],
                                trunk_slots,
                            );
                        } else if (g_lazy_gdn_active.load(.acquire)) {
                            clearLazyGdnCommitForModel(@intFromPtr(m));
                        }
                    }

                    var conv_bat: Array = .{ .ctx = null };
                    defer cmm.freeArr(&conv_bat);
                    var ssm_bat: Array = .{ .ctx = null };
                    defer cmm.freeArr(&ssm_bat);
                    if (lazy_hit == null) {
                        var conv_reused = false;
                        var ssm_reused = false;
                        if (use_bat_cache and (all_conv_raw_nonnull or all_ssm_raw_nonnull)) {
                            _ = std.c.pthread_mutex_lock(&sc_mut.bat_mu);
                            defer _ = std.c.pthread_mutex_unlock(&sc_mut.bat_mu);
                            if (sc_mut.bat_cache) |bc| {
                                const entry = &bc[@intCast(layer_u32)];
                                if (all_conv_raw_nonnull and entry.conv_b == n_lanes and entry.conv_bat.ctx != null) {
                                    var hit = true;
                                    for (0..n_lanes) |k| {
                                        if (conv_ins[k].ctx == null or conv_ins[k].ctx != entry.conv_ctxs[k]) {
                                            hit = false;
                                            break;
                                        }
                                    }
                                    if (hit) {
                                        conv_bat = try cmm.cloneArr(entry.conv_bat);
                                        conv_reused = true;
                                    }
                                }
                                if (all_ssm_raw_nonnull and entry.ssm_b == n_lanes and entry.ssm_bat.ctx != null) {
                                    var hit = true;
                                    for (0..n_lanes) |k| {
                                        if (ssm_ins[k].ctx == null or ssm_ins[k].ctx != entry.ssm_ctxs[k]) {
                                            hit = false;
                                            break;
                                        }
                                    }
                                    if (hit) {
                                        ssm_bat = try cmm.cloneArr(entry.ssm_bat);
                                        ssm_reused = true;
                                    }
                                }
                            }
                        }
                        if ((conv_reused or ssm_reused) and !g_group_gdn_batcache_logged.swap(true, .monotonic)) {
                            log.info("[qwen4_hint8] engaged zero-copy GDN batch state reuse in trunkVerifyForwardGroup (B={d})\n", .{n_lanes});
                        }
                        if (!conv_reused) conv_bat = try concatList(conv_ins[0..n_lanes], 0, s);
                        if (!ssm_reused) ssm_bat = try concatList(ssm_ins[0..n_lanes], 0, s);
                    }

                    var x_rot_all: Array = .{ .ctx = null };
                    defer cmm.freeArr(&x_rot_all);
                    var out_q_all: Array = .{ .ctx = null };
                    defer cmm.freeArr(&out_q_all);
                    var out_s_all: Array = .{ .ctx = null };
                    defer cmm.freeArr(&out_s_all);
                    if (use_fin) {
                        if (wk_bat >= 2) {
                            const use_no_root = use_no_root_grp;
                            const skip_gdn_lane_clones = greedy_only and groupGdnBatchCommitEnabled() and
                                n_lanes >= 2 and n_lanes <= gdn.max_bat_cache_batch and
                                m.config.linearLayerCount() <= max_verify_lin and mlx.streamIsGpu(s);
                            if (lazy_hit) |lh| {
                                if (!g_group_gdn_lazy_commit_logged.swap(true, .monotonic)) {
                                    log.info("[qwen4_hint8] engaged fused GDN lazy-commit verify in trunkVerifyForwardGroup (B={d}, W={d})\n", .{ n_lanes, wk_bat });
                                }
                                var rec = if (used_persist_gdn_layer and pgdn_is_sparse)
                                    try tnx.qwen4.epilogue.gdnVerifyTreeBatchLazyCommitI8RowMap(
                                        j_all,
                                        pre_a.mixed,
                                        gw.joined_ab.?.bf16,
                                        lh.prev_ssm_in,
                                        lh.prev_pk,
                                        lh.prev_pv,
                                        lh.prev_pg,
                                        lh.prev_conv_in,
                                        lh.prev_path_lens,
                                        gw.conv1d_w,
                                        a_log_use,
                                        gw.dt_bias,
                                        sc_ver.q_scale,
                                        sc_ver.k_scale,
                                        gw.norm_w,
                                        pgdn_row_map_arr,
                                        @intCast(pgdn_cap),
                                        c.rms_norm_eps,
                                        hk,
                                        hv,
                                        dk,
                                        dv,
                                        @intCast(n_lanes),
                                        wk_bat,
                                        s,
                                    )
                                else
                                    try tnx.qwen4.epilogue.gdnVerifyTreeBatchLazyCommitI8(
                                        j_all,
                                        pre_a.mixed,
                                        gw.joined_ab.?.bf16,
                                        lh.prev_ssm_in,
                                        lh.prev_pk,
                                        lh.prev_pv,
                                        lh.prev_pg,
                                        lh.prev_conv_in,
                                        lh.prev_path_lens,
                                        gw.conv1d_w,
                                        a_log_use,
                                        gw.dt_bias,
                                        sc_ver.q_scale,
                                        sc_ver.k_scale,
                                        gw.norm_w,
                                        c.rms_norm_eps,
                                        hk,
                                        hv,
                                        dk,
                                        dv,
                                        @intCast(n_lanes),
                                        wk_bat,
                                        s,
                                    );
                                defer rec.deinit();
                                out_q_all = rec.out_q;
                                rec.out_q = .{ .ctx = null };
                                out_s_all = rec.out_s;
                                rec.out_s = .{ .ctx = null };
                                caps_out[0].gdn_batch_lane = if (used_persist_gdn_layer) pgdn_rows[0] else 0;
                                caps_out[0].gdn_no_root = true;
                                if (used_persist_gdn_layer) {
                                    const pcap_i: c_int = @intCast(pgdn_cap);
                                    for (0..n_lanes) |k_pr| {
                                        caps_out[k_pr].gdn_persist_cap = pcap_i;
                                        caps_out[k_pr].gdn_persist_gen = pgdn_gen;
                                        caps_out[k_pr].gdn_persist_row = pgdn_rows[k_pr];
                                    }
                                }
                                caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                                rec.conv_input = .{ .ctx = null };
                                caps_out[0].gdn_preworks[gi] = .{
                                    .k = rec.k,
                                    .v = rec.v,
                                    .gb = rec.gb,
                                };
                                rec.k = .{ .ctx = null };
                                rec.v = .{ .ctx = null };
                                rec.gb = .{ .ctx = null };
                                caps_out[0].gdn_final_convs[gi] = .{ .ctx = null };
                                caps_out[0].gdn_final_ssms[gi] = .{ .ctx = null };
                                caps_out[0].gdn_root_ssms[gi] = rec.committed_state;
                                rec.committed_state = .{ .ctx = null };
                                if (!skip_gdn_lane_clones) {
                                    for (1..n_lanes) |k| {
                                        caps_out[k].gdn_batch_lane = if (used_persist_gdn_layer) pgdn_rows[k] else @intCast(k);
                                        caps_out[k].gdn_no_root = true;
                                        caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                                        caps_out[k].gdn_preworks[gi] = .{
                                            .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                            .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                            .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                                        };
                                        caps_out[k].gdn_root_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_root_ssms[gi]);
                                    }
                                }
                            } else if (use_fuse_i8) {
                                const st_mode: u8 = if (lazy_commit_mode) 0 else if (use_no_root) 2 else 3;
                                var rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchI8(
                                    j_all,
                                    pre_a.mixed,
                                    gw.joined_ab.?.bf16,
                                    conv_bat,
                                    ssm_bat,
                                    gw.conv1d_w,
                                    a_log_use,
                                    gw.dt_bias,
                                    sc_ver.q_scale,
                                    sc_ver.k_scale,
                                    gw.norm_w,
                                    c.rms_norm_eps,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                    @intCast(n_lanes),
                                    wk_bat,
                                    st_mode,
                                    s,
                                );
                                defer rec.deinit();
                                out_q_all = rec.out_q;
                                rec.out_q = .{ .ctx = null };
                                out_s_all = rec.out_s;
                                rec.out_s = .{ .ctx = null };
                                caps_out[0].gdn_batch_lane = 0;
                                caps_out[0].gdn_no_root = use_no_root;
                                if (can_persist_gdn_round and lazy_commit_mode) {
                                    const pcap_i: c_int = @intCast(n_lanes);
                                    for (0..n_lanes) |k_pr| {
                                        caps_out[k_pr].gdn_persist_cap = pcap_i;
                                        caps_out[k_pr].gdn_persist_gen = 0;
                                        caps_out[k_pr].gdn_persist_row = @intCast(k_pr);
                                    }
                                }
                                caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                                rec.conv_input = .{ .ctx = null };
                                caps_out[0].gdn_preworks[gi] = .{
                                    .k = rec.k,
                                    .v = rec.v,
                                    .gb = rec.gb,
                                };
                                rec.k = .{ .ctx = null };
                                rec.v = .{ .ctx = null };
                                rec.gb = .{ .ctx = null };
                                caps_out[0].gdn_final_convs[gi] = rec.conv_out;
                                rec.conv_out = .{ .ctx = null };
                                caps_out[0].gdn_final_ssms[gi] = rec.state_out;
                                rec.state_out = .{ .ctx = null };
                                if (use_no_root) {
                                    caps_out[0].gdn_root_ssms[gi] = try cmm.cloneArr(ssm_bat);
                                } else {
                                    caps_out[0].gdn_root_ssms[gi] = rec.state_root;
                                    rec.state_root = .{ .ctx = null };
                                }
                                if (!skip_gdn_lane_clones) {
                                    for (1..n_lanes) |k| {
                                        caps_out[k].gdn_batch_lane = @intCast(k);
                                        caps_out[k].gdn_no_root = use_no_root;
                                        caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                                        caps_out[k].gdn_preworks[gi] = .{
                                            .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                            .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                            .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                                        };
                                        if (caps_out[0].gdn_final_convs[gi].ctx != null)
                                            caps_out[k].gdn_final_convs[gi] = try cmm.cloneArr(caps_out[0].gdn_final_convs[gi]);
                                        if (caps_out[0].gdn_final_ssms[gi].ctx != null)
                                            caps_out[k].gdn_final_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_final_ssms[gi]);
                                        caps_out[k].gdn_root_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_root_ssms[gi]);
                                    }
                                }
                            } else if (use_no_root) {
                                var rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchWithFinalState(
                                    j_all,
                                    pre_a.mixed,
                                    gw.joined_ab.?.bf16,
                                    conv_bat,
                                    ssm_bat,
                                    gw.conv1d_w,
                                    a_log_use,
                                    gw.dt_bias,
                                    sc_ver.q_scale,
                                    sc_ver.k_scale,
                                    gw.norm_w,
                                    c.rms_norm_eps,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                    @intCast(n_lanes),
                                    wk_bat,
                                    xrot_dt,
                                    s,
                                );
                                defer rec.deinit();
                                x_rot_all = rec.x_rot;
                                rec.x_rot = .{ .ctx = null };
                                caps_out[0].gdn_batch_lane = 0;
                                caps_out[0].gdn_no_root = true;
                                caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                                rec.conv_input = .{ .ctx = null };
                                caps_out[0].gdn_preworks[gi] = .{
                                    .k = rec.k,
                                    .v = rec.v,
                                    .gb = rec.gb,
                                };
                                rec.k = .{ .ctx = null };
                                rec.v = .{ .ctx = null };
                                rec.gb = .{ .ctx = null };
                                caps_out[0].gdn_final_convs[gi] = rec.conv_out;
                                rec.conv_out = .{ .ctx = null };
                                caps_out[0].gdn_final_ssms[gi] = rec.state_out;
                                rec.state_out = .{ .ctx = null };
                                caps_out[0].gdn_root_ssms[gi] = try cmm.cloneArr(ssm_bat);
                                if (!skip_gdn_lane_clones) {
                                    for (1..n_lanes) |k| {
                                        caps_out[k].gdn_batch_lane = @intCast(k);
                                        caps_out[k].gdn_no_root = true;
                                        caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                                        caps_out[k].gdn_preworks[gi] = .{
                                            .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                            .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                            .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                                        };
                                        caps_out[k].gdn_final_convs[gi] = try cmm.cloneArr(caps_out[0].gdn_final_convs[gi]);
                                        caps_out[k].gdn_final_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_final_ssms[gi]);
                                        caps_out[k].gdn_root_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_root_ssms[gi]);
                                    }
                                }
                            } else {
                                var rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchWithRootAndFinalState(
                                    j_all,
                                    pre_a.mixed,
                                    gw.joined_ab.?.bf16,
                                    conv_bat,
                                    ssm_bat,
                                    gw.conv1d_w,
                                    a_log_use,
                                    gw.dt_bias,
                                    sc_ver.q_scale,
                                    sc_ver.k_scale,
                                    gw.norm_w,
                                    c.rms_norm_eps,
                                    hk,
                                    hv,
                                    dk,
                                    dv,
                                    @intCast(n_lanes),
                                    wk_bat,
                                    xrot_dt,
                                    s,
                                );
                                defer rec.deinit();
                                x_rot_all = rec.x_rot;
                                rec.x_rot = .{ .ctx = null };
                                caps_out[0].gdn_batch_lane = 0;
                                caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                                rec.conv_input = .{ .ctx = null };
                                caps_out[0].gdn_preworks[gi] = .{
                                    .k = rec.k,
                                    .v = rec.v,
                                    .gb = rec.gb,
                                };
                                rec.k = .{ .ctx = null };
                                rec.v = .{ .ctx = null };
                                rec.gb = .{ .ctx = null };
                                caps_out[0].gdn_final_convs[gi] = rec.conv_out;
                                rec.conv_out = .{ .ctx = null };
                                caps_out[0].gdn_final_ssms[gi] = rec.state_out;
                                rec.state_out = .{ .ctx = null };
                                caps_out[0].gdn_root_ssms[gi] = rec.state_root;
                                rec.state_root = .{ .ctx = null };
                                if (!skip_gdn_lane_clones) {
                                    for (1..n_lanes) |k| {
                                        caps_out[k].gdn_batch_lane = @intCast(k);
                                        caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                                        caps_out[k].gdn_preworks[gi] = .{
                                            .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                            .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                            .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                                        };
                                        caps_out[k].gdn_final_convs[gi] = try cmm.cloneArr(caps_out[0].gdn_final_convs[gi]);
                                        caps_out[k].gdn_final_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_final_ssms[gi]);
                                        caps_out[k].gdn_root_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_root_ssms[gi]);
                                    }
                                }
                            }
                        } else {
                            var rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatchWithFinalState(
                                j_all,
                                pre_a.mixed,
                                gw.joined_ab.?.bf16,
                                conv_bat,
                                ssm_bat,
                                gw.conv1d_w,
                                a_log_use,
                                gw.dt_bias,
                                sc_ver.q_scale,
                                sc_ver.k_scale,
                                gw.norm_w,
                                c.rms_norm_eps,
                                hk,
                                hv,
                                dk,
                                dv,
                                @intCast(n_lanes),
                                wk_bat,
                                xrot_dt,
                                s,
                            );
                            defer rec.deinit();
                            x_rot_all = rec.x_rot;
                            rec.x_rot = .{ .ctx = null };
                            caps_out[0].gdn_batch_lane = 0;
                            caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                            rec.conv_input = .{ .ctx = null };
                            caps_out[0].gdn_preworks[gi] = .{
                                .k = rec.k,
                                .v = rec.v,
                                .gb = rec.gb,
                            };
                            rec.k = .{ .ctx = null };
                            rec.v = .{ .ctx = null };
                            rec.gb = .{ .ctx = null };
                            caps_out[0].gdn_final_convs[gi] = rec.conv_out;
                            rec.conv_out = .{ .ctx = null };
                            caps_out[0].gdn_final_ssms[gi] = rec.state_out;
                            rec.state_out = .{ .ctx = null };
                            for (1..n_lanes) |k| {
                                caps_out[k].gdn_batch_lane = @intCast(k);
                                caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                                caps_out[k].gdn_preworks[gi] = .{
                                    .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                    .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                    .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                                };
                                caps_out[k].gdn_final_convs[gi] = try cmm.cloneArr(caps_out[0].gdn_final_convs[gi]);
                                caps_out[k].gdn_final_ssms[gi] = try cmm.cloneArr(caps_out[0].gdn_final_ssms[gi]);
                            }
                        }
                    } else {
                        var rec = try tnx.qwen4.epilogue.gdnVerifyTreeBatchSingleDispatch(
                            j_all,
                            pre_a.mixed,
                            gw.joined_ab.?.bf16,
                            conv_bat,
                            ssm_bat,
                            gw.conv1d_w,
                            a_log_use,
                            gw.dt_bias,
                            sc_ver.q_scale,
                            sc_ver.k_scale,
                            gw.norm_w,
                            c.rms_norm_eps,
                            hk,
                            hv,
                            dk,
                            dv,
                            @intCast(n_lanes),
                            wk_bat,
                            xrot_dt,
                            s,
                        );
                        defer rec.deinit();
                        x_rot_all = rec.x_rot;
                        rec.x_rot = .{ .ctx = null };
                        caps_out[0].gdn_batch_lane = 0;
                        caps_out[0].gdn_conv_inputs[gi] = rec.conv_input;
                        rec.conv_input = .{ .ctx = null };
                        caps_out[0].gdn_preworks[gi] = .{
                            .k = rec.k,
                            .v = rec.v,
                            .gb = rec.gb,
                        };
                        rec.k = .{ .ctx = null };
                        rec.v = .{ .ctx = null };
                        rec.gb = .{ .ctx = null };
                        for (1..n_lanes) |k| {
                            caps_out[k].gdn_batch_lane = @intCast(k);
                            caps_out[k].gdn_conv_inputs[gi] = try cmm.cloneArr(caps_out[0].gdn_conv_inputs[gi]);
                            caps_out[k].gdn_preworks[gi] = .{
                                .k = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].k),
                                .v = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].v),
                                .gb = try cmm.cloneArr(caps_out[0].gdn_preworks[gi].gb),
                            };
                        }
                    }
                    const g_out_2d = if (out_q_all.ctx != null) blk_gi8: {
                        const hw_out = &gw.out_proj.hint8;
                        if (!g_group_gdn_fuse_i8_logged.swap(true, .monotonic)) {
                            log.info("[qwen4_hint8] engaged fused I8-B256F GDN verify epilogue -> gemmI8Block (B={d}, W={d}, M={d})\n", .{ n_lanes, wk_bat, m_c });
                        }
                        break :blk_gi8 try tnx.gemmI8Block(out_q_all, hw_out.q, out_s_all, hw_out.s, out_blk_cfg.?, .bfloat16, s);
                    } else try matmulPreRotatedChunked2d(x_rot_all, &gw.out_proj, m_c, .bfloat16, s);
                    defer _ = mlx.mlx_array_free(g_out_2d);
                    var g_out3 = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(g_out3);
                    try mlx.check(mlx.mlx_reshape(&g_out3, g_out_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                    break :blk_gdn g_out3;
                }

                clearLazyGdnCommitForModel(@intFromPtr(m));
                if (gdnBatCacheAnyEnabled()) m.gdn_scratch.invalidateBatLayer(layer_u32);
                if (can_1disp_grp) {
                    const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, min_chunk_m);
                    const use_fin = gdnStateFastCommitEnabled();
                    var x_rot_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..n_lanes) |k| cmm.freeArr(&x_rot_parts[k]);

                    for (0..n_lanes) |k| {
                        const beg = row_off[k];
                        const wk = row_len[k];
                        const end = beg + wk;
                        var j_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(j_k);
                        try mlx.check(mlx.mlx_slice(&j_k, j_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, conv_dim + value_dim }, 3, &st3, 3, s));
                        var x_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x_k);
                        try mlx.check(mlx.mlx_slice(&x_k, pre_a.mixed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, hidden_i }, 3, &st3, 3, s));

                        const conv_raw = cache_ops.state(caches[k], layer_u32, .conv);
                        var conv_own: Array = .{ .ctx = null };
                        defer cmm.freeArr(&conv_own);
                        const conv_in: Array = if (conv_raw.ctx != null) .{ .ctx = conv_raw.ctx } else blk_ci: {
                            conv_own = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_zeros(&conv_own, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
                            break :blk_ci conv_own;
                        };
                        const ssm_raw = cache_ops.state(caches[k], layer_u32, .ssm);
                        var ssm_own: Array = .{ .ctx = null };
                        defer cmm.freeArr(&ssm_own);
                        const ssm_in: Array = if (ssm_raw.ctx != null) .{ .ctx = ssm_raw.ctx } else blk_si: {
                            ssm_own = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_zeros(&ssm_own, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                            caps_out[k].gdn_ssm_zeros[gi] = try cmm.cloneArr(ssm_own);
                            break :blk_si ssm_own;
                        };

                        if (use_fin) {
                            const rec = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatchWithFinalState(j_k, x_k, gw.joined_ab.?.bf16, conv_in, ssm_in, gw.conv1d_w, a_log_use, gw.dt_bias, sc_ver.q_scale, sc_ver.k_scale, lin_arrs_k[k].table, gw.norm_w, c.rms_norm_eps, hk, hv, dk, dv, wk, true, xrot_dt, s);
                            x_rot_parts[k] = rec.x_rot;
                            caps_out[k].gdn_conv_inputs[gi] = rec.conv_input;
                            caps_out[k].gdn_preworks[gi] = .{ .k = rec.k, .v = rec.v, .gb = rec.gb };
                            caps_out[k].gdn_final_convs[gi] = rec.conv_out;
                            caps_out[k].gdn_final_ssms[gi] = rec.state_out;
                        } else {
                            const rec = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_k, x_k, gw.joined_ab.?.bf16, conv_in, ssm_in, gw.conv1d_w, a_log_use, gw.dt_bias, sc_ver.q_scale, sc_ver.k_scale, lin_arrs_k[k].table, gw.norm_w, c.rms_norm_eps, hk, hv, dk, dv, wk, true, xrot_dt, s);
                            x_rot_parts[k] = rec.x_rot;
                            caps_out[k].gdn_conv_inputs[gi] = rec.conv_input;
                            caps_out[k].gdn_preworks[gi] = .{ .k = rec.k, .v = rec.v, .gb = rec.gb };
                        }
                    }

                    const x_rot_all = try concatList(x_rot_parts[0..n_lanes], 0, s);
                    defer _ = mlx.mlx_array_free(x_rot_all);
                    const g_out_2d = try matmulPreRotatedChunked2d(x_rot_all, &gw.out_proj, m_c, .bfloat16, s);
                    defer _ = mlx.mlx_array_free(g_out_2d);
                    var g_out3 = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(g_out3);
                    try mlx.check(mlx.mlx_reshape(&g_out3, g_out_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                    break :blk_gdn g_out3;
                }

                // Fallback path: batched AB projection, per-lane recurrence, batched output norm+gate+proj.
                if (gw.joined_ab) |*jab| {
                    ab_all = try h8l.matmul(pre_a.mixed, jab, &ac, s);
                } else {
                    a_owned = try h8l.matmul(pre_a.mixed, &gw.in_proj_a, &ac, s);
                    b_owned = try h8l.matmul(pre_a.mixed, &gw.in_proj_b, &ac, s);
                }
                var qkv_all: Array = .{ .ctx = null };
                var z_all: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&qkv_all);
                    cmm.freeArr(&z_all);
                }
                if (j_all.ctx != null) {
                    qkv_all = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&qkv_all, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m_c, conv_dim }, 3, &st3, 3, s));
                    z_all = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&z_all, j_all, &[_]c_int{ 0, 0, conv_dim }, 3, &[_]c_int{ 1, m_c, conv_dim + value_dim }, 3, &st3, 3, s));
                } else {
                    qkv_all = try cmm.cloneArr(qkv_owned);
                    z_all = try cmm.cloneArr(z_owned);
                }
                var a_all: Array = .{ .ctx = null };
                var b_all: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&a_all);
                    cmm.freeArr(&b_all);
                }
                if (ab_all.ctx != null) {
                    a_all = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&a_all, ab_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, m_c, hv }, 3, &st3, 3, s));
                    b_all = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&b_all, ab_all, &[_]c_int{ 0, 0, hv }, 3, &[_]c_int{ 1, m_c, 2 * hv }, 3, &st3, 3, s));
                } else {
                    a_all = try cmm.cloneArr(a_owned);
                    b_all = try cmm.cloneArr(b_owned);
                }

                var y_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                defer for (0..n_lanes) |k| cmm.freeArr(&y_parts[k]);
                for (0..n_lanes) |k| {
                    const beg = row_off[k];
                    const wk = row_len[k];
                    const end = beg + wk;
                    var qkv_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(qkv_k);
                    try mlx.check(mlx.mlx_slice(&qkv_k, qkv_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, conv_dim }, 3, &st3, 3, s));
                    var a_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(a_k);
                    try mlx.check(mlx.mlx_slice(&a_k, a_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, hv }, 3, &st3, 3, s));
                    var b_k = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(b_k);
                    try mlx.check(mlx.mlx_slice(&b_k, b_all, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, hv }, 3, &st3, 3, s));

                    const conv_raw = cache_ops.state(caches[k], layer_u32, .conv);
                    var conv_own: Array = .{ .ctx = null };
                    defer cmm.freeArr(&conv_own);
                    const conv_in: Array = if (conv_raw.ctx != null) .{ .ctx = conv_raw.ctx } else blk_ci: {
                        conv_own = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_zeros(&conv_own, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
                        break :blk_ci conv_own;
                    };
                    const ssm_raw = cache_ops.state(caches[k], layer_u32, .ssm);
                    var ssm_own: Array = .{ .ctx = null };
                    defer cmm.freeArr(&ssm_own);
                    const ssm_in: Array = if (ssm_raw.ctx != null) .{ .ctx = ssm_raw.ctx } else blk_si: {
                        ssm_own = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_zeros(&ssm_own, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                        caps_out[k].gdn_ssm_zeros[gi] = try cmm.cloneArr(ssm_own);
                        break :blk_si ssm_own;
                    };

                    const tree_in = gdn_dec.Inputs{
                        .qkv = qkv_k,
                        .z = .{ .ctx = null },
                        .a = a_k,
                        .b = b_k,
                        .conv_state = conv_in,
                        .ssm_state = ssm_in,
                        .conv_w = gw.conv1d_w,
                        .A_log = a_log_use,
                        .dt_bias = gw.dt_bias,
                        .q_scale = sc_ver.q_scale,
                        .k_scale = sc_ver.k_scale,
                        .norm_w = .{ .ctx = null },
                        .eps = sc_ver.eps_arr,
                        .signs = .{ .ctx = null },
                    };
                    if (try gdn_dec.recurTree(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, wk, tree_in, null, lin_arrs_k[k].table, s)) |rec| {
                        y_parts[k] = rec.y;
                        caps_out[k].gdn_conv_inputs[gi] = rec.conv_input;
                        caps_out[k].gdn_preworks[gi] = rec.prework;
                    } else return error.GdnVerifyFallbackUnsupported;
                }
                const rec_y_all = try concatList(y_parts[0..n_lanes], 1, s);
                defer _ = mlx.mlx_array_free(rec_y_all);
                var z_heads = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z_heads);
                try mlx.check(mlx.mlx_reshape(&z_heads, z_all, &[_]c_int{ 1, m_c, hv, dv }, 4, s));
                const y_normed = try cmm.rmsNorm(rec_y_all, gw.norm_w, c.rms_norm_eps, s);
                defer _ = mlx.mlx_array_free(y_normed);
                var z_sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(z_sig);
                try mlx.check(mlx.mlx_sigmoid(&z_sig, z_heads, s));
                var out_gated = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(out_gated);
                try mlx.check(mlx.mlx_multiply(&out_gated, y_normed, z_sig, s));
                var out_flat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(out_flat);
                try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ 1, m_c, value_dim }, 3, s));
                break :blk_gdn try h8l.matmul(out_flat, &gw.out_proj, null, s);
            },
            .full => |*aw| blk_attn: {
                defer qi += 1;
                for (0..n_lanes) |k| {
                    const qsa_s = &trunk_slots[k].qsa_layers[li];
                    // Multi-chunk prefill INT8 KV cache is never read by verify; drop it (as decode does).
                    qsa_s.kv_preq.deinit();
                    if (qsa_s.pending_k_len > 0) try attn.flushQsaPending(c, aw, qsa_s, s);
                }
                const h_count: c_int = @intCast(c.num_attention_heads);
                const kv_h: c_int = @intCast(c.num_key_value_heads);
                const hd: c_int = @intCast(c.head_dim);
                const rope_dims: c_int = @intCast(c.rotaryDims());
                const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
                const ratio: c_int = @intCast(c.indexer_compress_ratio);
                const n_idx: c_int = @intCast(c.indexer_n_heads);
                const idx_hd: c_int = @intCast(c.indexer_head_dim);
                const qsa_budget_lim: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
                const perm = [_]c_int{ 0, 2, 1, 3 };
                const st2 = [_]c_int{ 1, 1 };

                var ac: h8l.ActCache = .{};
                defer ac.deinit();
                const use_joined = attnJoinedFastEnabled() and aw.joined_qkvi != null and (angles_all.ctx != null or angles_k[0] != null) and
                    hd == 256 and mlx.streamIsGpu(s) and mlx.mlx_array_dtype(pre_a.mixed) == .bfloat16 and
                    (rope_dims == 32 or rope_dims == 64 or rope_dims == 128 or rope_dims == 256);

                if (use_joined) {
                    const jq = &aw.joined_qkvi.?;
                    const j_all_2d = if (pre_j_all_g.ctx != null) blk_j2g: {
                        const pj_sh = mlx.getShape(pre_j_all_g);
                        var j2 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(j2);
                        try mlx.check(mlx.mlx_reshape(&j2, pre_j_all_g, &[_]c_int{ m_c, pj_sh[pj_sh.len - 1] }, 2, s));
                        break :blk_j2g j2;
                    } else blk_j2g: {
                        var x2d = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x2d);
                        try mlx.check(mlx.mlx_reshape(&x2d, pre_a.mixed, &[_]c_int{ m_c, hidden_i }, 2, s));
                        if (pre_a.mixed_rot.ctx != null) try ac.seedRot(x2d.ctx, m_c, hidden_i, pre_a.mixed_rot);
                        break :blk_j2g try h8l.matmulTo2d(x2d, jq, &ac, s);
                    };
                    defer _ = mlx.mlx_array_free(j_all_2d);
                    const j_stride: c_int = mlx.getShape(j_all_2d)[1];

                    const min_chunk_m: c_int = @min(m_c, tnx.hint8_gemv.max_m);
                    const use_fused_epi = h8l.preRotatedEligible(&aw.o_proj, min_chunk_m, s) and
                        (!h8l.xrotF32Enabled() or h8l.preRotatedDtype(&aw.o_proj, min_chunk_m) == .bfloat16);
                    const use_batched_epi = use_fused_epi and m_c <= 1024;
                    const xrot_dt = h8l.preRotatedDtype(&aw.o_proj, min_chunk_m);
                    const attn_o_blk_cfg: ?tnx.Config = if (groupAttnFuseI8Enabled() and
                        h8l.preRotNaxEligible(&aw.o_proj, m_c, s) and
                        aw.o_proj == .hint8 and
                        aw.o_proj.hint8.fmt.scale == .block and aw.o_proj.hint8.fmt.b == 256 and
                        @as(c_int, @intCast(aw.o_proj.hint8.cols)) == h_count * 256)
                    blk_attn_i8: {
                        const hw_chk = &aw.o_proj.hint8;
                        const out_n: c_int = @intCast(hw_chk.rows);
                        const out_k: c_int = @intCast(hw_chk.cols);
                        const tile_mode = if (cmm.inMultiStreamGroup()) h8l.smallMBlockTileMode() else 0;
                        break :blk_attn_i8 if (tile_mode > 0)
                            tnx.tune.qwen4SmallMBlockConfig(tile_mode, hw_chk.fmt, m_c, out_n, out_k) orelse tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k)
                        else
                            tnx.blockConfigFor(hw_chk.fmt, m_c, out_n, out_k);
                    } else null;

                    var attn_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..n_lanes) |k| cmm.freeArr(&attn_parts[k]);
                    var o_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..n_lanes) |k| cmm.freeArr(&o_parts[k]);

                    const idx_q_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
                    const fuse_base_ok = qsaFuseDecEnabled() and rope_dims == 64 and n_idx == 4 and idx_hd == 128 and
                        (idx_q_dt == .bfloat16 or idx_q_dt == .float16 or idx_q_dt == .float32);

                    var any_fuse_idx_q = false;
                    if (fuse_base_ok and m_c <= 1024) {
                        for (0..n_lanes) |k| {
                            const qsa_s = &trunk_slots[k].qsa_layers[li];
                            if ((qsa_s.hist_len + row_len[k] > qsa_budget_lim) and (offsets[k] == qsa_s.hist_len)) {
                                any_fuse_idx_q = true;
                                break;
                            }
                        }
                    }

                    var prep_bat = if (m_c <= 1024)
                        (if (any_fuse_idx_q)
                            try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(j_all_2d, aw.q_norm, aw.k_norm, aw.idx_q_norm, angles_all, h_count, kv_h, m_c, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s)
                        else
                            try tnx.qwen4.epilogue.attnPrepFromJoined(j_all_2d, aw.q_norm, aw.k_norm, angles_all, h_count, kv_h, m_c, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s))
                    else
                        tnx.qwen4.epilogue.AttnPrepOut{
                            .q_rope = .{ .ctx = null },
                            .k_rope = .{ .ctx = null },
                            .v_t = .{ .ctx = null },
                        };
                    defer prep_bat.deinit();
                    const st4 = [_]c_int{ 1, 1, 1, 1 };

                    const block_topk: c_int = @divTrunc(@as(c_int, @intCast(c.indexer_budget)), ratio);
                    const qsa_mixed_on = attn.qsaMixedBatchEnabled();
                    var qsa_is_sparse: [max_group_lanes]bool = @splat(false);
                    var n_qsa_sparse: usize = 0;
                    const can_batched_qsa = blk_qb: {
                        if (!qsaVerifyBatchEnabled() or n_lanes < 2 or !use_batched_epi or prep_bat.q_rope.ctx == null or
                            prep_bat.k_raw.ctx == null or anc_all.ctx == null or !fuse_base_ok or
                            ratio != 4 or n_idx != 4 or idx_hd != 128 or rope_dims != 64)
                        {
                            break :blk_qb false;
                        }
                        if (mlx.mlx_array_dtype(prep_bat.k_raw) != .bfloat16) break :blk_qb false;
                        for (0..n_lanes) |k| {
                            const wk = row_len[k];
                            if (wk < 1 or wk > 8) break :blk_qb false;
                            const qsa_s = &trunk_slots[k].qsa_layers[li];
                            const lane_sparse = qsa_s.hist_len + wk > qsa_budget_lim;
                            qsa_is_sparse[k] = lane_sparse;
                            if (!lane_sparse and !qsa_mixed_on) break :blk_qb false;
                            if (offsets[k] != qsa_s.hist_len) break :blk_qb false;
                            const kv_hist_len = cache_ops.len(caches[k], @intCast(qi));
                            if (lane_sparse) {
                                n_qsa_sparse += 1;
                                const nb_hist = @divTrunc(qsa_s.hist_len, ratio);
                                const n_htail = @rem(qsa_s.hist_len, ratio);
                                const n_extra = @divTrunc(n_htail + trees[k].max_depth + 1, ratio);
                                if (nb_hist < 1 or n_extra > 8) break :blk_qb false;
                                if (n_htail > 0 and (qsa_s.raw_tail.ctx == null or mlx.mlx_array_dtype(qsa_s.raw_tail) != .bfloat16)) {
                                    break :blk_qb false;
                                }
                                if (kv_hist_len <= 0) break :blk_qb false;
                            } else {
                                if (@as(c_int, @intCast(kv_hist_len)) != offsets[k]) break :blk_qb false;
                            }
                        }
                        if (n_qsa_sparse > 0 and prep_bat.q_idx.ctx == null) break :blk_qb false;
                        break :blk_qb true;
                    };

                    if (can_batched_qsa) {
                        var pv_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                        defer for (0..n_lanes) |k| cmm.freeArr(&pv_parts[k]);
                        const kv_views = try m.allocator.alloc(abi.KvView, n_lanes);
                        defer m.allocator.free(kv_views);
                        @memset(kv_views, .{});
                        var kv_has_hist: [max_group_lanes]bool = @splat(false);
                        defer for (0..n_lanes) |k| {
                            if (kv_has_hist[k]) cache_ops.release(&kv_views[k]);
                        };
                        const kv_layer: u32 = @intCast(qi);
                        var all_pv_ok = true;
                        for (0..n_lanes) |k| {
                            if (qsa_is_sparse[k]) {
                                pv_parts[k] = try trunk_slots[k].qsa_layers[li].pooledView(s);
                                if (pv_parts[k].ctx == null or mlx.mlx_array_dtype(pv_parts[k]) != .bfloat16) {
                                    all_pv_ok = false;
                                    break;
                                }
                            }
                            const hist_len_chk: c_int = @intCast(cache_ops.len(caches[k], kv_layer));
                            if (hist_len_chk > 0) {
                                const v_vw = cache_ops.view(caches[k], kv_layer, .{ .ctx = s.ctx }, &kv_views[k]);
                                if (!v_vw.isOk()) return error.CacheViewFailed;
                                kv_has_hist[k] = true;
                                if (mlx.mlx_array_dtype(.{ .ctx = kv_views[k].k.ctx }) != .bfloat16 or
                                    mlx.mlx_array_dtype(.{ .ctx = kv_views[k].v.ctx }) != .bfloat16)
                                {
                                    all_pv_ok = false;
                                    break;
                                }
                            }
                        }
                        if (all_pv_ok) {
                            const sc_lanes = try m.allocator.alloc(tnx.qsa.QsaScoreBatchLane, n_lanes);
                            defer m.allocator.free(sc_lanes);
                            const sel_lanes = try m.allocator.alloc(tnx.qsa.QsaSelectBatchLane, n_lanes);
                            defer m.allocator.free(sel_lanes);
                            const tr_lanes = try m.allocator.alloc(tnx.qsa.QsaTreeBatchLane, n_lanes);
                            defer m.allocator.free(tr_lanes);

                            for (0..n_lanes) |k| {
                                const hist_len: c_int = @intCast(cache_ops.len(caches[k], kv_layer));
                                if (qsa_is_sparse[k]) {
                                    const qsa_s = &trunk_slots[k].qsa_layers[li];
                                    const qsa_hist = qsa_s.hist_len;
                                    const nb_hist = @divTrunc(qsa_hist, ratio);
                                    const n_htail = @rem(qsa_hist, ratio);
                                    const n_extra = @divTrunc(n_htail + trees[k].max_depth + 1, ratio);
                                    var g_opt: ?Array = null;
                                    var v_opt: ?Array = null;
                                    if (n_extra > 0) {
                                        if (qsa_caches[k].lin_gv.g_arr.ctx != null and qsa_caches[k].lin_htail == n_htail and qsa_caches[k].lin_n_extra == n_extra) {
                                            g_opt = qsa_caches[k].lin_gv.g_arr;
                                            v_opt = qsa_caches[k].lin_gv.v_arr;
                                        } else {
                                            const maxd_stride: usize = @intCast(trees[k].max_depth + 1);
                                            const ent = try getLinearQsaGv(trees[k].len, @intCast(n_htail), n_extra, trees[k].depths[0..trees[k].len], lin_arrs_k[k].paths_host[0 .. trees[k].len * maxd_stride], maxd_stride);
                                            qsa_caches[k].lin_gv.deinit();
                                            qsa_caches[k].lin_htail = n_htail;
                                            qsa_caches[k].lin_n_extra = n_extra;
                                            qsa_caches[k].lin_gv = ent;
                                            g_opt = ent.g_arr;
                                            v_opt = ent.v_arr;
                                        }
                                    }
                                    sc_lanes[k] = .{
                                        .row_off = row_off[k],
                                        .n_q = row_len[k],
                                        .pooled_k = pv_parts[k],
                                        .tail_opt = if (n_htail > 0) qsa_s.raw_tail else null,
                                        .gather_ids = g_opt,
                                        .vis_flags = v_opt,
                                        .nb_hist = nb_hist,
                                        .n_extra = n_extra,
                                        .n_htail = n_htail,
                                        .abs_blk0 = nb_hist * ratio,
                                    };
                                    sel_lanes[k] = .{
                                        .row_off = row_off[k],
                                        .n_q = row_len[k],
                                        .nb = nb_hist + n_extra,
                                        .offset = (nb_hist + n_extra) * ratio,
                                    };

                                    const nb_kv_h = @divTrunc(hist_len, ratio);
                                    const nb_tot = @divTrunc(hist_len + trees[k].max_depth + 1, ratio);
                                    const nb_lim: c_int = if (nb_tot > nb_kv_h) nb_tot else 0;
                                    tr_lanes[k] = .{
                                        .row_off = row_off[k],
                                        .q_len = row_len[k],
                                        .hist_k = .{ .ctx = kv_views[k].k.ctx },
                                        .hist_v = .{ .ctx = kv_views[k].v.ctx },
                                        .kv_cap = @intCast(kv_views[k].capacity),
                                        .p0 = hist_len,
                                        .kb = @min(nb_hist + n_extra, block_topk),
                                        .nb_blk_limit = nb_lim,
                                        .tree_mode = true,
                                    };
                                } else {
                                    sc_lanes[k] = undefined;
                                    sel_lanes[k] = undefined;
                                    tr_lanes[k] = .{
                                        .row_off = row_off[k],
                                        .q_len = row_len[k],
                                        .hist_k = if (kv_has_hist[k]) .{ .ctx = kv_views[k].k.ctx } else null,
                                        .hist_v = if (kv_has_hist[k]) .{ .ctx = kv_views[k].v.ctx } else null,
                                        .kv_cap = if (kv_has_hist[k]) @intCast(kv_views[k].capacity) else 0,
                                        .p0 = hist_len,
                                        .kb = 0,
                                        .nb_blk_limit = 0,
                                        .tree_mode = true,
                                    };
                                }
                            }

                            const t_qs0 = if (do_rl) model_mod.monoNs() else 0;
                            const blocks_all = if (n_qsa_sparse == n_lanes)
                                try attn.qsaScoreAndSelectBatchChunked(prep_bat.q_idx, prep_bat.k_raw, aw.idx_k_norm, sc_lanes[0..n_lanes], sel_lanes[0..n_lanes], ratio, block_topk, rope_dims, c.rope_theta, c.rms_norm_eps, m_c, s)
                            else
                                try attn.qsaScoreAndSelectMixedBatch(prep_bat.q_idx, prep_bat.k_raw, aw.idx_k_norm, sc_lanes[0..n_lanes], sel_lanes[0..n_lanes], qsa_is_sparse[0..n_lanes], row_off[0..n_lanes], row_len[0..n_lanes], ratio, block_topk, rope_dims, c.rope_theta, c.rms_norm_eps, m_c, s);
                            defer _ = mlx.mlx_array_free(blocks_all);
                            if (do_rl) {
                                model_mod.syncArr(blocks_all);
                                qsa_sel_layer_ns += model_mod.monoNs() - t_qs0;
                            }

                            const t_qd0 = if (do_rl) model_mod.monoNs() else 0;
                            const attn_all = try attn.qsaGatherSdpaTreeBatchChunked(prep_bat.q_rope, prep_bat.k_rope, prep_bat.v_t, blocks_all, anc_all, tr_lanes[0..n_lanes], ratio, attn_scale, s);
                            defer _ = mlx.mlx_array_free(attn_all);
                            if (do_rl) {
                                model_mod.syncArr(attn_all);
                                qsa_sdpa_layer_ns += model_mod.monoNs() - t_qd0;
                            }

                            const layer_bit = @as(u16, 1) << @intCast(qi);
                            caps_out[0].qsa_batch_beg = row_off[0];
                            caps_out[0].qsa_batch_end = row_off[0] + row_len[0];
                            caps_out[0].qsa_batch_mask |= layer_bit;
                            caps_out[0].qsa_raw_ks[qi] = prep_bat.k_raw;
                            prep_bat.k_raw = .{ .ctx = null };
                            caps_out[0].kv_ks[qi] = prep_bat.k_rope;
                            prep_bat.k_rope = .{ .ctx = null };
                            caps_out[0].kv_vs[qi] = prep_bat.v_t;
                            prep_bat.v_t = .{ .ctx = null };
                            for (1..n_lanes) |k| {
                                caps_out[k].qsa_batch_beg = row_off[k];
                                caps_out[k].qsa_batch_end = row_off[k] + row_len[k];
                                caps_out[k].qsa_batch_mask |= layer_bit;
                                caps_out[k].qsa_raw_ks[qi] = try cmm.cloneArr(caps_out[0].qsa_raw_ks[qi]);
                                caps_out[k].kv_ks[qi] = try cmm.cloneArr(caps_out[0].kv_ks[qi]);
                                caps_out[k].kv_vs[qi] = try cmm.cloneArr(caps_out[0].kv_vs[qi]);
                            }

                            const o_2d = if (attn_o_blk_cfg) |blk_cfg| blk_ai8: {
                                const hw_o = &aw.o_proj.hint8;
                                var qa_o = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_all, j_all_2d, h_count, m_c, j_stride, s);
                                defer qa_o.deinit();
                                if (!g_group_attn_fuse_i8_logged.swap(true, .monotonic)) {
                                    log.info("[qwen4_hint8] engaged fused I8-B256F Attn verify epilogue -> gemmI8Block (lanes={d}, M={d}, N={d}, K={d})\n", .{ n_lanes, m_c, hw_o.rows, hw_o.cols });
                                }
                                break :blk_ai8 try tnx.gemmI8Block(qa_o.q, hw_o.q, qa_o.s, hw_o.s, blk_cfg, .bfloat16, s);
                            } else blk_arot: {
                                const x_rot_all = try tnx.qwen4.epilogue.attnGateMulRot(attn_all, j_all_2d, h_count, m_c, j_stride, xrot_dt, s);
                                defer _ = mlx.mlx_array_free(x_rot_all);
                                break :blk_arot try matmulPreRotatedChunked2d(x_rot_all, &aw.o_proj, m_c, .bfloat16, s);
                            };
                            defer _ = mlx.mlx_array_free(o_2d);
                            var o_3 = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(o_3);
                            try mlx.check(mlx.mlx_reshape(&o_3, o_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                            break :blk_attn o_3;
                        }
                    }

                    const can_batched_dense_sdpa = blk_db: {
                        if (!denseSdpaBatchEnabled() or !qsaVerifyBatchEnabled() or n_lanes < 2 or n_lanes > max_group_lanes or !use_batched_epi or
                            prep_bat.q_rope.ctx == null or prep_bat.k_rope.ctx == null or prep_bat.v_t.ctx == null or
                            prep_bat.k_raw.ctx == null or anc_all.ctx == null or ratio != 4)
                        {
                            break :blk_db false;
                        }
                        if (mlx.mlx_array_dtype(prep_bat.q_rope) != .bfloat16 or
                            mlx.mlx_array_dtype(prep_bat.k_rope) != .bfloat16 or
                            mlx.mlx_array_dtype(prep_bat.v_t) != .bfloat16)
                        {
                            break :blk_db false;
                        }
                        for (0..n_lanes) |k| {
                            const wk = row_len[k];
                            if (wk < 1 or wk > 8) break :blk_db false;
                            const qsa_s = &trunk_slots[k].qsa_layers[li];
                            if (qsa_s.hist_len + wk > qsa_budget_lim) break :blk_db false;
                            if (offsets[k] != qsa_s.hist_len) break :blk_db false;
                            const hist_len: c_int = @intCast(cache_ops.len(caches[k], @intCast(qi)));
                            if (hist_len != qsa_s.hist_len) break :blk_db false;
                        }
                        break :blk_db true;
                    };

                    if (can_batched_dense_sdpa) {
                        const tr_lanes = try m.allocator.alloc(tnx.qsa.QsaTreeBatchLane, n_lanes);
                        defer m.allocator.free(tr_lanes);
                        const kv_views = try m.allocator.alloc(abi.KvView, n_lanes);
                        defer m.allocator.free(kv_views);
                        @memset(kv_views, .{});
                        var kv_has_hist: [max_group_lanes]bool = @splat(false);
                        defer for (0..n_lanes) |k| {
                            if (kv_has_hist[k]) cache_ops.release(&kv_views[k]);
                        };

                        const kv_layer: u32 = @intCast(qi);
                        var max_nb: c_int = 0;
                        var all_kv_bf16 = true;
                        for (0..n_lanes) |k| {
                            const hist_len: c_int = @intCast(cache_ops.len(caches[k], kv_layer));
                            if (hist_len > 0) {
                                const v_vw = cache_ops.view(caches[k], kv_layer, .{ .ctx = s.ctx }, &kv_views[k]);
                                if (!v_vw.isOk()) return error.CacheViewFailed;
                                kv_has_hist[k] = true;
                                if (mlx.mlx_array_dtype(.{ .ctx = kv_views[k].k.ctx }) != .bfloat16 or
                                    mlx.mlx_array_dtype(.{ .ctx = kv_views[k].v.ctx }) != .bfloat16)
                                {
                                    all_kv_bf16 = false;
                                    break;
                                }
                            }
                            const nb_hist = @divTrunc(hist_len, ratio);
                            max_nb = @max(max_nb, nb_hist);
                            tr_lanes[k] = .{
                                .row_off = row_off[k],
                                .q_len = row_len[k],
                                .hist_k = if (kv_has_hist[k]) .{ .ctx = kv_views[k].k.ctx } else null,
                                .hist_v = if (kv_has_hist[k]) .{ .ctx = kv_views[k].v.ctx } else null,
                                .kv_cap = if (kv_has_hist[k]) @intCast(kv_views[k].capacity) else 0,
                                .p0 = hist_len,
                                .kb = nb_hist,
                                .nb_blk_limit = 0,
                                .tree_mode = true,
                            };
                        }
                        const kb_stride: c_int = @max(@as(c_int, 1), max_nb);
                        if (all_kv_bf16 and kb_stride <= 516) {
                            const row_arr = try getDenseSeqRow(kb_stride, s);
                            defer _ = mlx.mlx_array_free(row_arr);
                            var blocks_all = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(blocks_all);
                            try mlx.check(mlx.mlx_broadcast_to(&blocks_all, row_arr, &[_]c_int{ 1, m_c, kb_stride }, 3, s));

                            if (!g_dense_sdpa_batch_logged.swap(true, .monotonic)) {
                                log.info("[qwen4_hint8] engaged batched dense SDPA via qsaGatherSdpaTreeBatch (lanes={d}, m_tot={d}, max_nb={d})\n", .{ n_lanes, m_c, max_nb });
                            }
                            const t_qd0 = if (do_rl) model_mod.monoNs() else 0;
                            const attn_all = try attn.qsaGatherSdpaTreeBatchChunked(prep_bat.q_rope, prep_bat.k_rope, prep_bat.v_t, blocks_all, anc_all, tr_lanes[0..n_lanes], ratio, attn_scale, s);
                            defer _ = mlx.mlx_array_free(attn_all);
                            if (do_rl) {
                                model_mod.syncArr(attn_all);
                                qsa_sdpa_layer_ns += model_mod.monoNs() - t_qd0;
                            }

                            const layer_bit = @as(u16, 1) << @intCast(qi);
                            caps_out[0].qsa_batch_beg = row_off[0];
                            caps_out[0].qsa_batch_end = row_off[0] + row_len[0];
                            caps_out[0].qsa_batch_mask |= layer_bit;
                            caps_out[0].qsa_raw_ks[qi] = prep_bat.k_raw;
                            prep_bat.k_raw = .{ .ctx = null };
                            caps_out[0].kv_ks[qi] = prep_bat.k_rope;
                            prep_bat.k_rope = .{ .ctx = null };
                            caps_out[0].kv_vs[qi] = prep_bat.v_t;
                            prep_bat.v_t = .{ .ctx = null };
                            for (1..n_lanes) |k| {
                                caps_out[k].qsa_batch_beg = row_off[k];
                                caps_out[k].qsa_batch_end = row_off[k] + row_len[k];
                                caps_out[k].qsa_batch_mask |= layer_bit;
                                caps_out[k].qsa_raw_ks[qi] = try cmm.cloneArr(caps_out[0].qsa_raw_ks[qi]);
                                caps_out[k].kv_ks[qi] = try cmm.cloneArr(caps_out[0].kv_ks[qi]);
                                caps_out[k].kv_vs[qi] = try cmm.cloneArr(caps_out[0].kv_vs[qi]);
                            }

                            const o_2d = if (attn_o_blk_cfg) |blk_cfg| blk_ai8: {
                                const hw_o = &aw.o_proj.hint8;
                                var qa_o = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_all, j_all_2d, h_count, m_c, j_stride, s);
                                defer qa_o.deinit();
                                if (!g_group_attn_fuse_i8_logged.swap(true, .monotonic)) {
                                    log.info("[qwen4_hint8] engaged fused I8-B256F Attn verify epilogue -> gemmI8Block (lanes={d}, M={d}, N={d}, K={d})\n", .{ n_lanes, m_c, hw_o.rows, hw_o.cols });
                                }
                                break :blk_ai8 try tnx.gemmI8Block(qa_o.q, hw_o.q, qa_o.s, hw_o.s, blk_cfg, .bfloat16, s);
                            } else blk_arot: {
                                const x_rot_all = try tnx.qwen4.epilogue.attnGateMulRot(attn_all, j_all_2d, h_count, m_c, j_stride, xrot_dt, s);
                                defer _ = mlx.mlx_array_free(x_rot_all);
                                break :blk_arot try matmulPreRotatedChunked2d(x_rot_all, &aw.o_proj, m_c, .bfloat16, s);
                            };
                            defer _ = mlx.mlx_array_free(o_2d);
                            var o_3 = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(o_3);
                            try mlx.check(mlx.mlx_reshape(&o_3, o_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                            break :blk_attn o_3;
                        }
                    }

                    for (0..n_lanes) |k| {
                        const beg = row_off[k];
                        const wk = row_len[k];
                        const end = beg + wk;
                        var j_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(j_k);
                        if (!use_batched_epi or prep_bat.q_rope.ctx == null) {
                            try mlx.check(mlx.mlx_slice(&j_k, j_all_2d, &[_]c_int{ beg, 0 }, 2, &[_]c_int{ end, j_stride }, 2, &st2, 2, s));
                        }

                        const qsa_s = &trunk_slots[k].qsa_layers[li];
                        const need_qsa = (qsa_s.hist_len + wk > qsa_budget_lim);
                        const fuse_idx_q = fuse_base_ok and need_qsa and (offsets[k] == qsa_s.hist_len);

                        var q_rope_k: Array = .{ .ctx = null };
                        var k_rope_k: Array = .{ .ctx = null };
                        var v_t_k: Array = .{ .ctx = null };
                        var k_raw_k: Array = .{ .ctx = null };
                        var pre_q_idx_k: Array = .{ .ctx = null };
                        defer {
                            cmm.freeArr(&q_rope_k);
                            cmm.freeArr(&pre_q_idx_k);
                        }
                        errdefer {
                            cmm.freeArr(&k_rope_k);
                            cmm.freeArr(&v_t_k);
                            cmm.freeArr(&k_raw_k);
                        }
                        if (prep_bat.q_rope.ctx != null) {
                            q_rope_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&q_rope_k, prep_bat.q_rope, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, h_count, end, hd }, 4, &st4, 4, s));
                            k_rope_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&k_rope_k, prep_bat.k_rope, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, kv_h, end, hd }, 4, &st4, 4, s));
                            v_t_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&v_t_k, prep_bat.v_t, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, kv_h, end, hd }, 4, &st4, 4, s));
                            k_raw_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&k_raw_k, prep_bat.k_raw, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, idx_hd }, 3, &st3, 3, s));
                            if (fuse_idx_q and prep_bat.q_idx.ctx != null) {
                                pre_q_idx_k = mlx.mlx_array_new();
                                try mlx.check(mlx.mlx_slice(&pre_q_idx_k, prep_bat.q_idx, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, n_idx, end, idx_hd }, 4, &st4, 4, s));
                            }
                        } else {
                            var prep = if (fuse_idx_q)
                                try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(j_k, aw.q_norm, aw.k_norm, aw.idx_q_norm, angles_k[k].?, h_count, kv_h, wk, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s)
                            else
                                try tnx.qwen4.epilogue.attnPrepFromJoined(j_k, aw.q_norm, aw.k_norm, angles_k[k].?, h_count, kv_h, wk, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s);
                            errdefer prep.deinit();
                            q_rope_k = prep.q_rope;
                            k_rope_k = prep.k_rope;
                            v_t_k = prep.v_t;
                            k_raw_k = prep.k_raw;
                            pre_q_idx_k = if (fuse_idx_q) prep.q_idx else Array{ .ctx = null };
                            prep.q_rope = .{ .ctx = null };
                            prep.k_rope = .{ .ctx = null };
                            prep.v_t = .{ .ctx = null };
                            prep.k_raw = .{ .ctx = null };
                            if (fuse_idx_q) prep.q_idx = .{ .ctx = null };
                            prep.deinit();
                        }

                        var idx_qk_k: Array = .{ .ctx = null };
                        defer cmm.freeArr(&idx_qk_k);
                        if (need_qsa and !fuse_idx_q) {
                            const idx_base = h_count * hd * 2 + 2 * kv_h * hd;
                            const i_w: c_int = (n_idx + 1) * idx_hd;
                            var idx_2d = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(idx_2d);
                            try mlx.check(mlx.mlx_slice(&idx_2d, j_all_2d, &[_]c_int{ beg, idx_base }, 2, &[_]c_int{ end, idx_base + i_w }, 2, &st2, 2, s));
                            idx_qk_k = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_reshape(&idx_qk_k, idx_2d, &[_]c_int{ 1, wk, i_w }, 3, s));
                        }

                        const maxd_stride: usize = @intCast(trees[k].max_depth + 1);
                        const pre_q_opt: ?Array = if (pre_q_idx_k.ctx != null) pre_q_idx_k else null;
                        const t_qs0 = if (do_rl) model_mod.monoNs() else 0;
                        const qsa_blocks: Array = if (need_qsa)
                            try qsaSelectTreeBlocksImpl(c, aw, qsa_s, idx_qk_k, k_raw_k, trees[k].depths[0..trees[k].len], lin_arrs_k[k].paths_host[0 .. trees[k].len * maxd_stride], maxd_stride, trees[k].max_depth, qsa_s.hist_len, 0, true, &qsa_caches[k], pre_q_opt, s)
                        else
                            .{ .ctx = null };
                        if (do_rl) {
                            if (qsa_blocks.ctx != null) model_mod.syncArr(qsa_blocks);
                            qsa_sel_layer_ns += model_mod.monoNs() - t_qs0;
                        }
                        defer if (qsa_blocks.ctx != null) {
                            _ = mlx.mlx_array_free(qsa_blocks);
                        };

                        const kv_layer: u32 = @intCast(qi);
                        const hist_len: c_int = @intCast(cache_ops.len(caches[k], kv_layer));
                        var kv_view: abi.KvView = .{};
                        var has_hist = false;
                        if (hist_len > 0) {
                            const v_vw = cache_ops.view(caches[k], kv_layer, .{ .ctx = s.ctx }, &kv_view);
                            if (!v_vw.isOk()) return error.CacheViewFailed;
                            has_hist = true;
                        }
                        defer if (has_hist) cache_ops.release(&kv_view);

                        const hist_k_opt: ?Array = if (has_hist) Array{ .ctx = kv_view.k.ctx } else null;
                        const hist_v_opt: ?Array = if (has_hist) Array{ .ctx = kv_view.v.ctx } else null;

                        var attn_k: Array = .{ .ctx = null };
                        defer cmm.freeArr(&attn_k);
                        if (qsa_blocks.ctx != null) {
                            const t_qd0 = if (do_rl) model_mod.monoNs() else 0;
                            const nb_hist = @divTrunc(hist_len, ratio);
                            const nb_tot = @divTrunc(hist_len + trees[k].max_depth + 1, ratio);
                            const nb_lim: c_int = if (nb_tot > nb_hist) nb_tot else 0;
                            attn_k = try tnx.qsa.qsaGatherSdpaTreeExact(q_rope_k, hist_k_opt, hist_v_opt, k_rope_k, v_t_k, qsa_blocks, lin_arrs_k[k].anc, hist_len, ratio, attn_scale, nb_lim, s);
                            if (do_rl) {
                                model_mod.syncArr(attn_k);
                                qsa_sdpa_layer_ns += model_mod.monoNs() - t_qd0;
                            }
                        } else {
                            const full_k = try concatSeq(hist_k_opt orelse .{ .ctx = null }, k_rope_k, 2, s);
                            defer _ = mlx.mlx_array_free(full_k);
                            const full_v = try concatSeq(hist_v_opt orelse .{ .ctx = null }, v_t_k, 2, s);
                            defer _ = mlx.mlx_array_free(full_v);
                            var ra_out = mlx.mlx_array_new();
                            errdefer cmm.freeArr(&ra_out);
                            if (need_row_attn and try row_attn.sdpa(&ra_out, q_rope_k, full_k, full_v, attn_scale, .{ .depth = lin_arrs_k[k].depth, .path = lin_arrs_k[k].path, .max_depth = trees[k].max_depth }, s)) {
                                attn_k = ra_out;
                                ra_out = .{ .ctx = null };
                            } else {
                                cmm.freeArr(&ra_out);
                                attn_k = mlx.mlx_array_new();
                                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_k, q_rope_k, full_k, full_v, attn_scale, if (wk > 1) "causal" else "", none_mask, .{ .ctx = null }, false, s));
                            }
                        }

                        if (use_batched_epi) {
                            attn_parts[k] = attn_k;
                            attn_k = .{ .ctx = null };
                        } else if (use_fused_epi) {
                            o_parts[k] = try tnx.qwen4.epilogue.attnGateMulRot(attn_k, j_k, h_count, wk, j_stride, xrot_dt, s);
                        } else {
                            var attn_t = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(attn_t);
                            try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_k, &perm, 4, s));
                            var j3g = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(j3g);
                            try mlx.check(mlx.mlx_reshape(&j3g, j_k, &[_]c_int{ 1, wk, j_stride }, 3, s));
                            var qsl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(qsl);
                            try mlx.check(mlx.mlx_slice(&qsl, j3g, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, wk, h_count * 2 * hd }, 3, &st3, 3, s));
                            var qg4 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(qg4);
                            try mlx.check(mlx.mlx_reshape(&qg4, qsl, &[_]c_int{ 1, wk, h_count, hd * 2 }, 4, s));
                            var gate_k = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(gate_k);
                            try mlx.check(mlx.mlx_slice(&gate_k, qg4, &[_]c_int{ 0, 0, 0, hd }, 4, &[_]c_int{ 1, wk, h_count, hd * 2 }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
                            var gsig = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(gsig);
                            try mlx.check(mlx.mlx_sigmoid(&gsig, gate_k, s));
                            var gated4 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(gated4);
                            try mlx.check(mlx.mlx_multiply(&gated4, attn_t, gsig, s));
                            o_parts[k] = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_reshape(&o_parts[k], gated4, &[_]c_int{ 1, wk, h_count * hd }, 3, s));
                        }

                        caps_out[k].qsa_raw_ks[qi] = k_raw_k;
                        caps_out[k].kv_ks[qi] = k_rope_k;
                        caps_out[k].kv_vs[qi] = v_t_k;
                    }

                    if (use_batched_epi) {
                        const attn_all = try concatList(attn_parts[0..n_lanes], 2, s);
                        defer _ = mlx.mlx_array_free(attn_all);
                        const x_rot_all = try tnx.qwen4.epilogue.attnGateMulRot(attn_all, j_all_2d, h_count, m_c, j_stride, xrot_dt, s);
                        defer _ = mlx.mlx_array_free(x_rot_all);
                        const o_2d = try matmulPreRotatedChunked2d(x_rot_all, &aw.o_proj, m_c, .bfloat16, s);
                        defer _ = mlx.mlx_array_free(o_2d);
                        var o_3 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(o_3);
                        try mlx.check(mlx.mlx_reshape(&o_3, o_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                        break :blk_attn o_3;
                    } else if (use_fused_epi) {
                        const x_rot_all = try concatList(o_parts[0..n_lanes], 0, s);
                        defer _ = mlx.mlx_array_free(x_rot_all);
                        const o_2d = try matmulPreRotatedChunked2d(x_rot_all, &aw.o_proj, m_c, .bfloat16, s);
                        defer _ = mlx.mlx_array_free(o_2d);
                        var o_3 = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(o_3);
                        try mlx.check(mlx.mlx_reshape(&o_3, o_2d, &[_]c_int{ 1, m_c, hidden_i }, 3, s));
                        break :blk_attn o_3;
                    } else {
                        const gated_all = try concatList(o_parts[0..n_lanes], 1, s);
                        defer _ = mlx.mlx_array_free(gated_all);
                        break :blk_attn try h8l.matmul(gated_all, &aw.o_proj, null, s);
                    }
                } else {
                    // Fallback per-lane separate Q/K/V/idx projections.
                    var o_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..n_lanes) |k| cmm.freeArr(&o_parts[k]);
                    const kv_layer: u32 = @intCast(qi);
                    for (0..n_lanes) |k| {
                        const beg = row_off[k];
                        const wk = row_len[k];
                        const end = beg + wk;
                        var x_k = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x_k);
                        try mlx.check(mlx.mlx_slice(&x_k, pre_a.mixed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, hidden_i }, 3, &st3, 3, s));
                        if (need_angles and angles_k[k] == null) {
                            angles_k[k] = try ropeAngleRowsCached(s, rd, c.rope_theta, offsets[k], wk, m.allocator);
                        }
                        var cached_tm: Array = .{ .ctx = null };
                        defer cmm.freeArr(&cached_tm);
                        var cached_tm_hist: c_int = -1;
                        o_parts[k] = try trunkFullAttnVerifyLayer(
                            c,
                            aw,
                            &trunk_slots[k].qsa_layers[li],
                            x_k,
                            null,
                            null,
                            cache_ops,
                            caches[k],
                            kv_layer,
                            offsets[k],
                            1,
                            wk,
                            &trees[k],
                            true,
                            lin_arrs_k[k].paths_host[0 .. trees[k].len * @as(usize, @intCast(trees[k].max_depth + 1))],
                            lin_arrs_k[k].depth,
                            lin_arrs_k[k].path,
                            lin_arrs_k[k].anc,
                            angles_k[k],
                            eps_arr_opt,
                            &cached_tm,
                            &cached_tm_hist,
                            &qsa_caches[k],
                            none_mask,
                            s,
                            &caps_out[k].qsa_raw_ks[qi],
                            &caps_out[k].kv_ks[qi],
                            &caps_out[k].kv_vs[qi],
                        );
                    }
                    break :blk_attn try concatList(o_parts[0..n_lanes], 1, s);
                }
            },
        };
        defer _ = mlx.mlx_array_free(attn_out);
        if (do_rl) {
            model_mod.syncArr(attn_out);
            const dt = model_mod.monoNs() - tat0;
            switch (l.attn) {
                .linear => ns_gdn += dt,
                .full => {
                    ns_qsa_sel += qsa_sel_layer_ns;
                    ns_qsa_sdpa += qsa_sdpa_layer_ns;
                    ns_attn += @max(@as(i64, 0), dt - qsa_sel_layer_ns - qsa_sdpa_layer_ns);
                },
            }
        }

        const mlp_mix_tapped_g = if (m.dflash2) |*dw| (df2_tap_mode == .mlp_mix and dw.capturesLayer(layer_u32) != null) else false;
        const use_reg_a_g = pending == null and !mlp_mix_tapped_g and !do_rl and
            model_mod.compileDecodeEnabled() and model_mod.canCompileRegionA(m, li, h, attn_out, pre_a.inj, m_c);
        var reg_a_inj_g: Array = .{ .ctx = null };
        defer cmm.freeArr(&reg_a_inj_g);
        const moe_out: Array = if (use_reg_a_g) blk_rag: {
            var reg_a = try model_mod.runRegionA(m, li, h, attn_out, pre_a.inj, m_c);
            const h_next = reg_a.h_next;
            reg_a.h_next = .{ .ctx = null };
            const m_out = reg_a.mlp_out;
            reg_a.mlp_out = .{ .ctx = null };
            reg_a_inj_g = reg_a.pre_m_inj;
            reg_a.pre_m_inj = .{ .ctx = null };
            reg_a.deinit();
            cmm.freeArr(&h);
            h = h_next;
            break :blk_rag m_out;
        } else blk_eagerg: {
            const thcw_a0 = if (do_rl) model_mod.monoNs() else 0;
            try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, 1, m_c, &l.hc_mlp, &pending, s);

            var pre_m = try hc.hcReadPending(c, &h, &l.hc_mlp, m.ones_hidden, 1, m_c, &pending, s);
            defer pre_m.deinit();
            if (do_rl) {
                model_mod.syncArr(pre_m.mixed);
                ns_hc += model_mod.monoNs() - thcw_a0;
            }
            if (m.dflash2) |*dw| {
                if (df2_tap_mode == .mlp_mix) {
                    if (dw.capturesLayer(layer_u32)) |cap_idx| {
                        const cap_n = dw.targetLayers().len;
                        for (0..n_lanes) |k| {
                            caps_out[k].dflash2_batch_beg = row_off[k];
                            caps_out[k].dflash2_batch_end = row_off[k] + row_len[k];
                            caps_out[k].dflash2_caps[cap_idx] = try cmm.cloneArr(pre_m.mixed);
                            caps_out[k].dflash2_cap_n = cap_n;
                        }
                    }
                }
            }

            const tmoe0 = if (do_rl) model_mod.monoNs() else 0;
            const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
            const mout = try h8m.forwardLayerWithRot(c, &l.moe, pre_m.mixed, m_rot_opt, layer_u32, s);
            errdefer _ = mlx.mlx_array_free(mout);
            if (do_rl) {
                model_mod.syncArr(mout);
                ns_moe += model_mod.monoNs() - tmoe0;
            }
            reg_a_inj_g = pre_m.inj;
            pre_m.inj = .{ .ctx = null };
            break :blk_eagerg mout;
        };
        defer _ = mlx.mlx_array_free(moe_out);
        const thcw_m0 = if (do_rl) model_mod.monoNs() else 0;
        if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
            try hc.hcWriteOrDefer(c, &h, moe_out, reg_a_inj_g, 1, m_c, &m.layers[li + 1].hc_attn, &pending, s);
        } else if (li + 1 == m.layers.len) {
            try hc.hcWriteOrDefer(c, &h, moe_out, reg_a_inj_g, 1, m_c, &m.mixer, &pending, s);
        } else {
            const next_h = try hc.hcWrite(c, h, moe_out, reg_a_inj_g, 1, m_c, s);
            cmm.freeArr(&h);
            h = next_h;
        }
        if (do_rl) ns_hc += model_mod.monoNs() - thcw_m0;

        if (m.dflash2) |*dw| {
            if (df2_tap_mode != .attn_mix and df2_tap_mode != .mlp_mix) {
                if (dw.capturesLayer(layer_u32)) |cap_idx| {
                    try hc.hcFlush(c, &h, 1, m_c, &pending, s);
                    var tap_all = try dflash2_mod.tapHidden(h, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
                    defer cmm.freeArr(&tap_all);
                    const cap_n = dw.targetLayers().len;
                    caps_out[0].dflash2_batch_beg = row_off[0];
                    caps_out[0].dflash2_batch_end = row_off[0] + row_len[0];
                    caps_out[0].dflash2_caps[cap_idx] = tap_all;
                    tap_all = .{ .ctx = null };
                    caps_out[0].dflash2_cap_n = cap_n;
                    for (1..n_lanes) |k| {
                        caps_out[k].dflash2_batch_beg = row_off[k];
                        caps_out[k].dflash2_batch_end = row_off[k] + row_len[k];
                        caps_out[k].dflash2_caps[cap_idx] = try cmm.cloneArr(caps_out[0].dflash2_caps[cap_idx]);
                        caps_out[k].dflash2_cap_n = cap_n;
                    }
                }
            }
        }

        if (li + 1 < m.layers.len) {
            const do_async_eval = verifyKicksAfter(li, m.layers.len, kick_sched, kick, 0, false);
            if (do_async_eval) {
                var step_buf: [3]Array = .{ h, .{ .ctx = null }, .{ .ctx = null } };
                var step_n: usize = 1;
                if (pending) |pd| {
                    step_buf[1] = pd.out;
                    step_buf[2] = pd.inj;
                    step_n = 3;
                }
                if (last_kick == li) {
                    var wr_buf: [max_group_lanes]*round_writes.RoundWrites = undefined;
                    for (trunk_slots, 0..) |ts, k| wr_buf[k] = &ts.round_writes;
                    round_writes.evalWithNext(wr_buf[0..n_lanes], step_buf[0..step_n]);
                } else {
                    evalAsyncSlice(step_buf[0..step_n]);
                }
            } else if (kick == 0 and !kick_sched and ev_every > 0 and (li + 1) % ev_every == 0) {
                try hc.hcFlush(c, &h, 1, m_c, &pending, s);
                try mlx.check(mlx.mlx_array_eval(h));
            }
        }
    }

    const thc_mix0 = if (do_rl) model_mod.monoNs() else 0;
    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, 1, m_c, &pending, s);
    defer mix.deinit();
    if (do_rl) {
        model_mod.syncArr(mix.mixed);
        ns_hc += model_mod.monoNs() - thc_mix0;
    }

    if (streams_out.len == n_lanes) {
        const ch_tot = hc_cnt * hidden_i;
        for (0..n_lanes) |k| {
            const beg = row_off[k];
            const end = beg + row_len[k];
            var st_k = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(st_k);
            try mlx.check(mlx.mlx_slice(&st_k, h, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, ch_tot }, 3, &st3, 3, s));
            cmm.freeArr(&streams_out[k]);
            streams_out[k] = st_k;
        }
    }

    if (greedy_only) {
        const tlm0 = if (do_rl) model_mod.monoNs() else 0;
        var shared_sm = true;
        const sm0: ?*anyopaque = if (suppress_masks[0].ctx != null) suppress_masks[0].ctx else null;
        for (suppress_masks[1..n_lanes]) |sm_k| {
            if (sm_k.ctx != sm0) {
                shared_sm = false;
                break;
            }
        }
        const picks = if (shared_sm)
            try greedyArgmaxFlat(m, mix.mixed, m_c, if (sm0 != null) .{ .ctx = sm0 } else null, s)
        else blk_ms: {
            var p_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
            defer for (0..n_lanes) |k| cmm.freeArr(&p_parts[k]);
            for (0..n_lanes) |k| {
                const beg = row_off[k];
                const end = beg + row_len[k];
                var m_k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(m_k);
                try mlx.check(mlx.mlx_slice(&m_k, mix.mixed, &[_]c_int{ 0, beg, 0 }, 3, &[_]c_int{ 1, end, hidden_i }, 3, &st3, 3, s));
                const sm_k: ?Array = if (suppress_masks[k].ctx != null) .{ .ctx = suppress_masks[k].ctx } else null;
                p_parts[k] = try greedyArgmaxFlat(m, m_k, row_len[k], sm_k, s);
            }
            break :blk_ms try concatList(p_parts[0..n_lanes], 0, s);
        };
        if (do_rl) {
            model_mod.syncArr(picks);
            ns_lm = model_mod.monoNs() - tlm0;
        }
        cmm.freeArr(argmax_out);
        argmax_out.* = picks;
    } else {
        const tlm0 = if (do_rl) model_mod.monoNs() else 0;
        const logits_all = try h8l.matmulTo2dWithOutDt(mix.mixed, &m.lm_head, null, .float32, s);
        defer _ = mlx.mlx_array_free(logits_all);
        const vocab_i = mlx.getShape(logits_all)[1];
        const st2_l = [_]c_int{ 1, 1 };
        for (0..n_lanes) |k| {
            const beg = row_off[k];
            const end = beg + row_len[k];
            var l2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(l2);
            try mlx.check(mlx.mlx_slice(&l2, logits_all, &[_]c_int{ beg, 0 }, 2, &[_]c_int{ end, vocab_i }, 2, &st2_l, 2, s));
            var lf32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(lf32);
            if (mlx.mlx_array_dtype(l2) == .float32) {
                try mlx.check(mlx.mlx_array_set(&lf32, l2));
            } else {
                try mlx.check(mlx.mlx_astype(&lf32, l2, .float32, s));
            }
            cmm.freeArr(&logits_out[k]);
            logits_out[k] = lf32;
        }
        if (do_rl) {
            model_mod.syncArr(logits_all);
            ns_lm = model_mod.monoNs() - tlm0;
        }
    }
    if (do_rl) {
        const seen = g_verify_group_rl_cnt[n_lanes].fetchAdd(1, .monotonic);
        if (seen < 5) {
            const wall_ms = @as(f64, @floatFromInt(@max(1, model_mod.monoNs() - t_vg_start))) / 1e6;
            log.info(
                "[qwen4-roofline] phase=verify_group B={d} M={d} wall_ms={d:.2} | hc={d:.2} gdn={d:.2} attn={d:.2} qsa_sel={d:.2} qsa_sdpa={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n",
                .{
                    n_lanes,
                    m_tot_usize,
                    wall_ms,
                    @as(f64, @floatFromInt(ns_hc)) / 1e6,
                    @as(f64, @floatFromInt(ns_gdn)) / 1e6,
                    @as(f64, @floatFromInt(ns_attn)) / 1e6,
                    @as(f64, @floatFromInt(ns_qsa_sel)) / 1e6,
                    @as(f64, @floatFromInt(ns_qsa_sdpa)) / 1e6,
                    @as(f64, @floatFromInt(ns_moe)) / 1e6,
                    @as(f64, @floatFromInt(ns_ple)) / 1e6,
                    @as(f64, @floatFromInt(ns_lm)) / 1e6,
                },
            );
        }
    }
}

fn shortlistChunkWidth(v: usize, m_k: usize) usize {
    const bal = @sqrt(@as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(@max(m_k, 1))));
    const cw: usize = @intFromFloat(@max(16.0, @min(2048.0, bal)));
    return @min(cw, v);
}

fn sliceLastAxis(res: *Array, arr: Array, start_i: usize, stop_i: usize, s: Stream) !void {
    const sh = mlx.getShape(arr);
    if (sh.len == 0 or sh.len > 4) return error.UnsupportedSamplerRank;
    var lo: [4]c_int = undefined;
    var hi: [4]c_int = undefined;
    var st: [4]c_int = undefined;
    for (sh, 0..) |dim, idx| {
        const is_last = (idx == sh.len - 1);
        lo[idx] = if (is_last) @intCast(start_i) else 0;
        hi[idx] = if (is_last) @intCast(stop_i) else dim;
        st[idx] = 1;
    }
    try mlx.check(mlx.mlx_slice(res, arr, &lo, sh.len, &hi, sh.len, &st, sh.len, s));
}

fn ranksDescending(res: *Array, arr: Array, s: Stream) !void {
    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_negative(&neg, arr, s));
    try mlx.check(mlx.mlx_argsort_axis(res, neg, -1, s));
}

fn topRanksDescending(vals_out: *Array, ids_out: *Array, logits_arr: Array, k_top: u32, s: Stream) !void {
    const sh = mlx.getShape(logits_arr);
    if (sh.len == 0 or sh.len > 4) return error.UnsupportedSamplerRank;
    const v: usize = @intCast(sh[sh.len - 1]);
    const want: usize = @min(@as(usize, k_top), v);
    if (want == 0) return error.EmptyShortlist;
    const chunk = shortlistChunkWidth(v, want);
    const groups = (v + chunk - 1) / chunk;

    if (want >= v or want * chunk >= v) {
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        try ranksDescending(&order, logits_arr, s);
        try sliceLastAxis(ids_out, order, 0, want, s);
        try mlx.check(mlx.mlx_take_along_axis(vals_out, logits_arr, ids_out.*, -1, s));
        return;
    }

    var padded = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(padded);
    if (groups * chunk != v) {
        const pad_val = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(logits_arr), s);
        defer _ = mlx.mlx_array_free(pad_val);
        const axes = [_]c_int{@intCast(sh.len - 1)};
        const low = [_]c_int{0};
        const high = [_]c_int{@intCast(groups * chunk - v)};
        try mlx.check(mlx.mlx_pad(&padded, logits_arr, &axes, 1, &low, 1, &high, 1, pad_val, "constant", s));
    } else {
        try mlx.check(mlx.mlx_array_set(&padded, logits_arr));
    }

    var dims: [5]c_int = undefined;
    @memcpy(dims[0 .. sh.len - 1], sh[0 .. sh.len - 1]);
    const lead = sh.len - 1;
    dims[lead] = @intCast(groups);
    dims[lead + 1] = @intCast(chunk);
    var blk_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_arr);
    try mlx.check(mlx.mlx_reshape(&blk_arr, padded, &dims, lead + 2, s));

    var chunk_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk_max);
    try mlx.check(mlx.mlx_max_axis(&chunk_max, blk_arr, -1, false, s));

    var chunk_ranks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(chunk_ranks);
    try ranksDescending(&chunk_ranks, chunk_max, s);
    var picked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picked);
    try sliceLastAxis(&picked, chunk_ranks, 0, want, s);
    var win = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win);
    try mlx.check(mlx.mlx_sort_axis(&win, picked, -1, s));
    var win_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win_i32);
    try mlx.check(mlx.mlx_astype(&win_i32, win, .int32, s));

    var win_col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(win_col);
    try mlx.check(mlx.mlx_expand_dims(&win_col, win_i32, -1, s));
    dims[lead] = @intCast(want);
    var gather_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gather_idx);
    try mlx.check(mlx.mlx_broadcast_to(&gather_idx, win_col, &dims, lead + 2, s));
    var cand_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_2d);
    try mlx.check(mlx.mlx_take_along_axis(&cand_2d, blk_arr, gather_idx, @intCast(lead), s));

    const chunk_arr = mlx.mlx_array_new_int(@intCast(chunk));
    defer _ = mlx.mlx_array_free(chunk_arr);
    var base = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(base);
    try mlx.check(mlx.mlx_multiply(&base, win_col, chunk_arr, s));
    var offsets = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(offsets);
    try mlx.check(mlx.mlx_arange(&offsets, 0, @floatFromInt(chunk), 1, .int32, s));
    var cand_ids_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids_2d);
    try mlx.check(mlx.mlx_add(&cand_ids_2d, base, offsets, s));

    dims[lead] = @intCast(want * chunk);
    var cand_vals = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_vals);
    try mlx.check(mlx.mlx_reshape(&cand_vals, cand_2d, &dims, lead + 1, s));
    var cand_ids_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids_flat);
    try mlx.check(mlx.mlx_reshape(&cand_ids_flat, cand_ids_2d, &dims, lead + 1, s));

    const last_col = mlx.mlx_array_new_int(@intCast(v - 1));
    defer _ = mlx.mlx_array_free(last_col);
    var cand_ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ids);
    try mlx.check(mlx.mlx_minimum(&cand_ids, cand_ids_flat, last_col, s));

    var cand_ranks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ranks);
    try ranksDescending(&cand_ranks, cand_vals, s);
    var sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel);
    try sliceLastAxis(&sel, cand_ranks, 0, want, s);
    try mlx.check(mlx.mlx_take_along_axis(vals_out, cand_vals, sel, -1, s));
    try mlx.check(mlx.mlx_take_along_axis(ids_out, cand_ids, sel, -1, s));
}

const SAMPLE_TREE_MASS_SRC = @embedFile("../kernels/sample_tree_mass.metal");
const SAMPLE_TREE_SEARCH_SRC = @embedFile("../kernels/sample_tree_search.metal");
const SAMPLE_TREE_DRAW_SRC = @embedFile("../kernels/sample_tree_draw.metal");
const SAMPLE_TREE_TOPK_SHARD_SRC = @embedFile("../kernels/sample_tree_topk_shard.metal");
const SAMPLE_TREE_TOPK_MERGE_SRC = @embedFile("../kernels/sample_tree_topk_merge.metal");

const SampleMassCfgKey = struct {
    dt: mlx.mlx_dtype,
    v: c_int,
    stride: c_int,
    shards: c_int,
    w: c_int,
    mask: c_int,
    total_rows: c_int,
};

const SampleSearchCfgKey = struct {
    dt: mlx.mlx_dtype,
    v: c_int,
    stride: c_int,
    shards: c_int,
    w: c_int,
    mask: c_int,
    has_draft: c_int,
    total_rows: c_int,
};

const SampleDrawCfgKey = struct {
    dt: mlx.mlx_dtype,
    v: c_int,
    stride: c_int,
    mask: c_int,
    mode: c_int,
    k: c_int,
};

const SampleTopkShardCfgKey = struct {
    dt: mlx.mlx_dtype,
    v: c_int,
    stride: c_int,
    shards: c_int,
    w: c_int,
    mask: c_int,
    k_cap: c_int,
    total_rows: c_int,
};

const SampleTopkMergeCfgKey = struct {
    shards: c_int,
    w: c_int,
    k_cap: c_int,
    has_draft: c_int,
    total_rows: c_int,
};

var g_sample_verify_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_sample_mass_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sample_mass_cfgs: std.AutoHashMapUnmanaged(SampleMassCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sample_search_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sample_search_cfgs: std.AutoHashMapUnmanaged(SampleSearchCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sample_draw_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sample_draw_cfgs: std.AutoHashMapUnmanaged(SampleDrawCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sample_topk_shard_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sample_topk_shard_cfgs: std.AutoHashMapUnmanaged(SampleTopkShardCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};
var g_sample_topk_merge_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_sample_topk_merge_cfgs: std.AutoHashMapUnmanaged(SampleTopkMergeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getSampleMassKernelAndCfg(key: SampleMassCfgKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sample_verify_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sample_verify_mu);

    const kern = g_sample_mass_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "LOGITS", "SUPPRESS", "LPARAMS" };
        const outs = [_][*:0]const u8{"PMASS"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_qwen4_sample_mass", iv, ov, SAMPLE_TREE_MASS_SRC, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_sample_mass_kern = k_new;
        break :blk_k k_new;
    };

    const cfg = g_sample_mass_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, key.shards, 4 }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.shards * 256, key.total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "SHARDS", key.shards));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "W", key.w));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MASK", key.mask));
        try g_sample_mass_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn getSampleSearchKernelAndCfg(key: SampleSearchCfgKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sample_verify_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sample_verify_mu);

    const kern = g_sample_search_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "LOGITS", "SUPPRESS", "LPARAMS", "PMASS", "DRAFT_TOKS" };
        const outs = [_][*:0]const u8{ "VROW", "ACCEPT_P" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_qwen4_sample_search", iv, ov, SAMPLE_TREE_SEARCH_SRC, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_sample_search_kern = k_new;
        break :blk_k k_new;
    };

    const cfg = g_sample_search_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, 4 }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.total_rows}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "SHARDS", key.shards));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "W", key.w));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MASK", key.mask));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HAS_DRAFT", key.has_draft));
        try g_sample_search_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn getSampleDrawKernelAndCfg(key: SampleDrawCfgKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sample_verify_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sample_verify_mu);

    const kern = g_sample_draw_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "LOGITS", "SUPPRESS", "LPARAMS", "VROW", "SEEDS", "CANDS", "CAND_Q", "FULL_Q" };
        const outs = [_][*:0]const u8{"SELECTED"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_qwen4_sample_draw", iv, ov, SAMPLE_TREE_DRAW_SRC, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_sample_draw_kern = k_new;
        break :blk_k k_new;
    };

    const cfg = g_sample_draw_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{1}, 1, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MASK", key.mask));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MODE", key.mode));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K", key.k));
        try g_sample_draw_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn getSampleTopkShardKernelAndCfg(key: SampleTopkShardCfgKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sample_verify_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sample_verify_mu);

    const kern = g_sample_topk_shard_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "LOGITS", "SUPPRESS", "LPARAMS" };
        const outs = [_][*:0]const u8{ "SHARD_VALS", "SHARD_IDS" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_qwen4_sample_topk_shard", iv, ov, SAMPLE_TREE_TOPK_SHARD_SRC, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_sample_topk_shard_kern = k_new;
        break :blk_k k_new;
    };

    const cfg = g_sample_topk_shard_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, key.shards, key.k_cap }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, key.shards, key.k_cap }, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, key.shards * 256, key.total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c_new, "T", key.dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "V", key.v));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "SHARDS", key.shards));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "W", key.w));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "MASK", key.mask));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K_CAP", key.k_cap));
        try g_sample_topk_shard_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

fn getSampleTopkMergeKernelAndCfg(key: SampleTopkMergeCfgKey) !struct { kern: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config } {
    _ = std.c.pthread_mutex_lock(&g_sample_verify_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sample_verify_mu);

    const kern = g_sample_topk_merge_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "SHARD_VALS", "SHARD_IDS", "LPARAMS", "DRAFT_TOKS" };
        const outs = [_][*:0]const u8{ "TOPK_IDS", "TOPK_PROBS", "ACCEPT_P" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k_new = mlx.mlx_fast_metal_kernel_new("msv_qwen4_sample_topk_merge", iv, ov, SAMPLE_TREE_TOPK_MERGE_SRC, "", true, false);
        if (k_new.ctx == null) return error.MetalKernelCompileFailed;
        g_sample_topk_merge_kern = k_new;
        break :blk_k k_new;
    };

    const cfg = g_sample_topk_merge_cfgs.get(key) orelse blk_c: {
        const c_new = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c_new);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, key.k_cap }, 2, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{ key.total_rows, key.k_cap }, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c_new, &[_]c_int{key.total_rows}, 1, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c_new, 256, key.total_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c_new, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "SHARDS", key.shards));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "W", key.w));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "K_CAP", key.k_cap));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c_new, "HAS_DRAFT", key.has_draft));
        try g_sample_topk_merge_cfgs.put(std.heap.c_allocator, key, c_new);
        break :blk_c c_new;
    };

    return .{ .kern = kern, .cfg = cfg };
}

const FastVerifySearchState = struct {
    vrow: Array = .{ .ctx = null },
    accept_p: Array = .{ .ctx = null },
    topk_ids: Array = .{ .ctx = null },
    topk_probs: Array = .{ .ctx = null },
    k_cap: usize = 0,
    is_topk: bool = false,
    rows: usize = 0,
    logits_eff: Array = .{ .ctx = null },
    logits_owned: bool = false,
    mask_arr: Array = .{ .ctx = null },
    mask_owned: bool = false,
    lparams: Array = .{ .ctx = null },
    has_mask: bool = false,
    v_c: c_int = 0,
    dt: mlx.mlx_dtype = .float32,

    fn deinit(self: *FastVerifySearchState) void {
        cmm.freeArr(&self.vrow);
        cmm.freeArr(&self.accept_p);
        cmm.freeArr(&self.topk_ids);
        cmm.freeArr(&self.topk_probs);
        if (self.logits_owned) cmm.freeArr(&self.logits_eff);
        if (self.mask_owned) cmm.freeArr(&self.mask_arr);
        cmm.freeArr(&self.lparams);
    }
};

fn fastSampleVerifySearch(
    logits_2d: Array,
    suppress_mask: abi.Array,
    temp: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    draft_toks_opt: ?[]const u32,
    s: Stream,
) !FastVerifySearchState {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    const sh = mlx.getShape(logits_2d);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.BadShape;
    const rows_c: c_int = sh[0];
    const v_c: c_int = sh[1];
    const rows_u: usize = @intCast(rows_c);

    var state: FastVerifySearchState = .{ .v_c = v_c, .rows = rows_u };
    errdefer state.deinit();

    const raw_dt = mlx.mlx_array_dtype(logits_2d);
    if (raw_dt == .float32 or raw_dt == .bfloat16 or raw_dt == .float16) {
        state.logits_eff = logits_2d;
        state.logits_owned = false;
        state.dt = raw_dt;
    } else {
        var lf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(lf);
        try mlx.check(mlx.mlx_astype(&lf, logits_2d, .float32, s));
        state.logits_eff = lf;
        state.logits_owned = true;
        state.dt = .float32;
    }

    if (suppress_mask.ctx != null) {
        const sm_arr: Array = .{ .ctx = suppress_mask.ctx };
        const msh = mlx.getShape(sm_arr);
        if (mlx.mlx_array_dtype(sm_arr) == .bool_ and msh.len == 1 and msh[0] >= v_c) {
            state.has_mask = true;
            state.mask_arr = sm_arr;
            state.mask_owned = false;
        }
    }
    if (!state.has_mask) {
        const dummy_b = [_]bool{false};
        state.mask_arr = mlx.mlx_array_new_data(&dummy_b, &[_]c_int{1}, 1, .bool_);
        state.mask_owned = true;
    }

    const eff_top_p: f32 = if (top_p <= 0.0) std.math.floatMin(f32) else top_p;
    const lp_vals = [_]f32{ temp, @floatFromInt(top_k), eff_top_p, min_p };
    state.lparams = mlx.mlx_array_new_data(&lp_vals, &[_]c_int{ 1, 4 }, 2, .float32);

    var dtok_buf: [max_tree_nodes]i32 = @splat(-1);
    var dtok_heap: ?[]i32 = null;
    defer if (dtok_heap) |dh| std.heap.c_allocator.free(dh);
    const dtok_slice: []i32 = if (rows_u <= dtok_buf.len) dtok_buf[0..rows_u] else blk_dh: {
        const dh = try std.heap.c_allocator.alloc(i32, rows_u);
        @memset(dh, -1);
        dtok_heap = dh;
        break :blk_dh dh;
    };
    var has_draft_i: c_int = 0;
    if (draft_toks_opt) |dtoks| {
        const lim = @min(dtoks.len, rows_u);
        if (lim > 0) {
            has_draft_i = 1;
            for (0..lim) |di| dtok_slice[di] = @intCast(dtoks[di]);
        }
    }
    const dtok_arr = mlx.mlx_array_new_data(dtok_slice.ptr, &[_]c_int{rows_c}, 1, .int32);
    defer _ = mlx.mlx_array_free(dtok_arr);

    const shards: c_int = 16;
    const mask_i: c_int = if (state.has_mask) 1 else 0;

    if (top_k > 0 and top_k <= 64) {
        const k_cap: c_int = if (top_k <= 32) 32 else 64;
        const ksh = try getSampleTopkShardKernelAndCfg(.{
            .dt = state.dt,
            .v = v_c,
            .stride = v_c,
            .shards = shards,
            .w = rows_c,
            .mask = mask_i,
            .k_cap = k_cap,
            .total_rows = rows_c,
        });
        const sh_ins = [_]Array{ state.logits_eff, state.mask_arr, state.lparams };
        const sh_ivec = mlx.mlx_vector_array_new_data(&sh_ins, sh_ins.len);
        defer _ = mlx.mlx_vector_array_free(sh_ivec);
        var sh_ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(sh_ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&sh_ovec, ksh.kern, sh_ivec, ksh.cfg, s));
        var shard_vals = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shard_vals);
        try mlx.check(mlx.mlx_vector_array_get(&shard_vals, sh_ovec, 0));
        var shard_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shard_ids);
        try mlx.check(mlx.mlx_vector_array_get(&shard_ids, sh_ovec, 1));

        const kmg = try getSampleTopkMergeKernelAndCfg(.{
            .shards = shards,
            .w = rows_c,
            .k_cap = k_cap,
            .has_draft = has_draft_i,
            .total_rows = rows_c,
        });
        const mg_ins = [_]Array{ shard_vals, shard_ids, state.lparams, dtok_arr };
        const mg_ivec = mlx.mlx_vector_array_new_data(&mg_ins, mg_ins.len);
        defer _ = mlx.mlx_vector_array_free(mg_ivec);
        var mg_ovec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(mg_ovec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&mg_ovec, kmg.kern, mg_ivec, kmg.cfg, s));
        state.topk_ids = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&state.topk_ids, mg_ovec, 0));
        state.topk_probs = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&state.topk_probs, mg_ovec, 1));
        state.accept_p = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&state.accept_p, mg_ovec, 2));
        state.k_cap = @intCast(k_cap);
        state.is_topk = true;
        return state;
    }

    const km = try getSampleMassKernelAndCfg(.{
        .dt = state.dt,
        .v = v_c,
        .stride = v_c,
        .shards = shards,
        .w = rows_c,
        .mask = mask_i,
        .total_rows = rows_c,
    });
    const m_ins = [_]Array{ state.logits_eff, state.mask_arr, state.lparams };
    const m_ivec = mlx.mlx_vector_array_new_data(&m_ins, m_ins.len);
    defer _ = mlx.mlx_vector_array_free(m_ivec);
    var m_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(m_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&m_ovec, km.kern, m_ivec, km.cfg, s));
    var pmass = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pmass);
    try mlx.check(mlx.mlx_vector_array_get(&pmass, m_ovec, 0));

    const ks = try getSampleSearchKernelAndCfg(.{
        .dt = state.dt,
        .v = v_c,
        .stride = v_c,
        .shards = shards,
        .w = rows_c,
        .mask = mask_i,
        .has_draft = has_draft_i,
        .total_rows = rows_c,
    });
    const s_ins = [_]Array{ state.logits_eff, state.mask_arr, state.lparams, pmass, dtok_arr };
    const s_ivec = mlx.mlx_vector_array_new_data(&s_ins, s_ins.len);
    defer _ = mlx.mlx_vector_array_free(s_ivec);
    var s_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(s_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&s_ovec, ks.kern, s_ivec, ks.cfg, s));
    state.vrow = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&state.vrow, s_ovec, 0));
    state.accept_p = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&state.accept_p, s_ovec, 1));
    return state;
}

fn readArr2dF32(arr: Array, row: usize, col: usize) !f32 {
    const st = mlx.mlx_array_strides(arr);
    const idx = row * st[0] + col * st[1];
    return switch (mlx.mlx_array_dtype(arr)) {
        .float32 => (mlx.mlx_array_data_float32(arr) orelse return error.MtpVerifyUnreadable)[idx],
        .bfloat16 => blk_bf: {
            const raw = (mlx.mlx_array_data_bfloat16(arr) orelse return error.MtpVerifyUnreadable)[idx];
            break :blk_bf @bitCast(@as(u32, raw) << 16);
        },
        .float16 => @floatCast((mlx.mlx_array_data_float16(arr) orelse return error.MtpVerifyUnreadable)[idx]),
        else => error.UnsupportedDtype,
    };
}

fn readArr2dI32(arr: Array, row: usize, col: usize) !i32 {
    const st = mlx.mlx_array_strides(arr);
    const idx = row * st[0] + col * st[1];
    return switch (mlx.mlx_array_dtype(arr)) {
        .int32 => (mlx.mlx_array_data_int32(arr) orelse return error.MtpVerifyUnreadable)[idx],
        .uint32 => @intCast((mlx.mlx_array_data_uint32(arr) orelse return error.MtpVerifyUnreadable)[idx]),
        else => error.UnsupportedDtype,
    };
}

fn fastSampleVerifyDrawTopkRow(
    state: *const FastVerifySearchState,
    row_idx: usize,
    mode_in: c_int,
    cand_ids_opt: ?Array,
    cand_probs_opt: ?Array,
    seed: u64,
) !u32 {
    if (row_idx >= state.rows or state.k_cap == 0 or state.k_cap > 64) return error.BadShape;
    const ev_arrs = [_]Array{ state.topk_ids, state.topk_probs };
    const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
    defer _ = mlx.mlx_vector_array_free(ev_vec);
    try mlx.check(mlx.mlx_eval(ev_vec));

    const ids_ptr = mlx.mlx_array_data_int32(state.topk_ids) orelse return error.MtpVerifyUnreadable;
    const probs_ptr = mlx.mlx_array_data_float32(state.topk_probs) orelse return error.MtpVerifyUnreadable;
    const row_off = row_idx * state.k_cap;

    var p_ids: [64]u32 = undefined;
    var p_probs: [64]f32 = undefined;
    var p_n: usize = 0;
    var p_sum: f32 = 0.0;
    for (0..state.k_cap) |ki| {
        const tid_i32 = ids_ptr[row_off + ki];
        const tp = probs_ptr[row_off + ki];
        if (tid_i32 < 0 or tid_i32 >= state.v_c or !(tp > 0.0)) continue;
        p_ids[p_n] = @intCast(tid_i32);
        p_probs[p_n] = tp;
        p_sum += tp;
        p_n += 1;
    }
    if (p_n == 0) return 0;

    var rng_state: u64 = seed ^ 0x5555555555555555 ^ (@as(u64, row_idx) *% 0x9E3779B97F4A7C15);
    const u = uniformF32(&rng_state);

    var draw_probs: [64]f32 = undefined;
    var draw_sum: f32 = p_sum;
    if (mode_in == 1) {
        const cids = cand_ids_opt orelse return error.BadShape;
        const cprs = cand_probs_opt orelse return error.BadShape;
        const csh = mlx.getShape(cids);
        const psh = mlx.getShape(cprs);
        if (csh.len != 2 or psh.len != 2 or row_idx >= @as(usize, @intCast(csh[0])) or
            row_idx >= @as(usize, @intCast(psh[0])) or csh[1] != psh[1])
        {
            return error.BadShape;
        }
        const c_ev = [_]Array{ cids, cprs };
        const c_vec = mlx.mlx_vector_array_new_data(&c_ev, c_ev.len);
        defer _ = mlx.mlx_vector_array_free(c_vec);
        try mlx.check(mlx.mlx_eval(c_vec));

        const k_cands: usize = @intCast(csh[1]);
        var res_sum: f32 = 0.0;
        for (0..p_n) |pi| {
            const target_tok: i32 = @intCast(p_ids[pi]);
            var q_val: f32 = 0.0;
            for (0..k_cands) |kj| {
                const cid = try readArr2dI32(cids, row_idx, kj);
                if (cid == target_tok) {
                    q_val = @max(0.0, try readArr2dF32(cprs, row_idx, kj));
                    break;
                }
            }
            const r = @max(0.0, p_probs[pi] - q_val);
            draw_probs[pi] = r;
            res_sum += r;
        }
        // A small positive residual is still a valid conditional distribution.
        if (!(res_sum > 0.0) or !std.math.isFinite(res_sum)) {
            @memcpy(draw_probs[0..p_n], p_probs[0..p_n]);
            draw_sum = p_sum;
        } else {
            draw_sum = res_sum;
        }
    } else if (mode_in == 2) {
        const full_q = cand_probs_opt orelse return error.BadShape;
        const fsh = mlx.getShape(full_q);
        if (fsh.len != 2 or row_idx >= @as(usize, @intCast(fsh[0])) or fsh[1] < state.v_c) {
            return error.BadShape;
        }
        try mlx.check(mlx.mlx_array_eval(full_q));

        var res_sum: f32 = 0.0;
        for (0..p_n) |pi| {
            const q_val = @max(0.0, try readArr2dF32(full_q, row_idx, @intCast(p_ids[pi])));
            const r = @max(0.0, p_probs[pi] - q_val);
            draw_probs[pi] = r;
            res_sum += r;
        }
        if (!(res_sum > 0.0) or !std.math.isFinite(res_sum)) {
            @memcpy(draw_probs[0..p_n], p_probs[0..p_n]);
            draw_sum = p_sum;
        } else {
            draw_sum = res_sum;
        }
    } else {
        @memcpy(draw_probs[0..p_n], p_probs[0..p_n]);
    }

    const target = u * draw_sum;
    var acc: f32 = 0.0;
    var chosen: u32 = p_ids[p_n - 1];
    for (0..p_n) |pi| {
        const pr = draw_probs[pi];
        if (pr > 0.0) {
            chosen = p_ids[pi];
            acc += pr;
            if (acc >= target) break;
        }
    }
    return chosen;
}

fn fastSampleVerifyDrawRow(
    state: *const FastVerifySearchState,
    row_idx: usize,
    mode_in: c_int,
    cand_ids_opt: ?Array,
    cand_probs_opt: ?Array,
    seed: u64,
    s: Stream,
) !u32 {
    if (state.is_topk) {
        return try fastSampleVerifyDrawTopkRow(state, row_idx, mode_in, cand_ids_opt, cand_probs_opt, seed);
    }
    const row_i: c_int = @intCast(row_idx);
    const st2 = [_]c_int{ 1, 1 };

    var logits_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_row);
    try mlx.check(mlx.mlx_slice(&logits_row, state.logits_eff, &[_]c_int{ row_i, 0 }, 2, &[_]c_int{ row_i + 1, state.v_c }, 2, &st2, 2, s));

    var vrow_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vrow_row);
    try mlx.check(mlx.mlx_slice(&vrow_row, state.vrow, &[_]c_int{ row_i, 0 }, 2, &[_]c_int{ row_i + 1, 4 }, 2, &st2, 2, s));

    const seeds_u32 = [_]u32{
        @truncate(seed),
        @truncate(seed >> 32),
        @intCast(row_idx),
    };
    const seeds_arr = mlx.mlx_array_new_data(&seeds_u32, &[_]c_int{3}, 1, .uint32);
    defer _ = mlx.mlx_array_free(seeds_arr);

    const dummy_i32 = [_]i32{-1};
    const dummy_f32 = [_]f32{0.0};
    var cands_arr: Array = .{ .ctx = null };
    var cand_q_arr: Array = .{ .ctx = null };
    var full_q_arr: Array = .{ .ctx = null };
    defer {
        cmm.freeArr(&cands_arr);
        cmm.freeArr(&cand_q_arr);
        cmm.freeArr(&full_q_arr);
    }

    var k_c: c_int = 1;
    if (mode_in == 1) {
        const cids = cand_ids_opt.?;
        const cprs = cand_probs_opt.?;
        const csh = mlx.getShape(cids);
        k_c = @max(@as(c_int, 1), csh[1]);

        var cid_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cid_sl);
        try mlx.check(mlx.mlx_slice(&cid_sl, cids, &[_]c_int{ row_i, 0 }, 2, &[_]c_int{ row_i + 1, csh[1] }, 2, &st2, 2, s));
        var cid_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cid_1d);
        try mlx.check(mlx.mlx_reshape(&cid_1d, cid_sl, &[_]c_int{csh[1]}, 1, s));
        cands_arr = mlx.mlx_array_new();
        if (mlx.mlx_array_dtype(cid_1d) == .int32) {
            try mlx.check(mlx.mlx_array_set(&cands_arr, cid_1d));
        } else {
            try mlx.check(mlx.mlx_astype(&cands_arr, cid_1d, .int32, s));
        }

        var cpr_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cpr_sl);
        try mlx.check(mlx.mlx_slice(&cpr_sl, cprs, &[_]c_int{ row_i, 0 }, 2, &[_]c_int{ row_i + 1, csh[1] }, 2, &st2, 2, s));
        var cpr_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cpr_1d);
        try mlx.check(mlx.mlx_reshape(&cpr_1d, cpr_sl, &[_]c_int{csh[1]}, 1, s));
        cand_q_arr = mlx.mlx_array_new();
        if (mlx.mlx_array_dtype(cpr_1d) == .float32) {
            try mlx.check(mlx.mlx_array_set(&cand_q_arr, cpr_1d));
        } else {
            try mlx.check(mlx.mlx_astype(&cand_q_arr, cpr_1d, .float32, s));
        }
        full_q_arr = mlx.mlx_array_new_data(&dummy_f32, &[_]c_int{1}, 1, .float32);
    } else if (mode_in == 2) {
        const cprs = cand_probs_opt.?;
        var q_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, cprs, &[_]c_int{ row_i, 0 }, 2, &[_]c_int{ row_i + 1, state.v_c }, 2, &st2, 2, s));
        var q_1d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_1d);
        try mlx.check(mlx.mlx_reshape(&q_1d, q_sl, &[_]c_int{state.v_c}, 1, s));
        full_q_arr = mlx.mlx_array_new();
        if (mlx.mlx_array_dtype(q_1d) == .float32) {
            try mlx.check(mlx.mlx_array_set(&full_q_arr, q_1d));
        } else {
            try mlx.check(mlx.mlx_astype(&full_q_arr, q_1d, .float32, s));
        }
        cands_arr = mlx.mlx_array_new_data(&dummy_i32, &[_]c_int{1}, 1, .int32);
        cand_q_arr = mlx.mlx_array_new_data(&dummy_f32, &[_]c_int{1}, 1, .float32);
    } else {
        cands_arr = mlx.mlx_array_new_data(&dummy_i32, &[_]c_int{1}, 1, .int32);
        cand_q_arr = mlx.mlx_array_new_data(&dummy_f32, &[_]c_int{1}, 1, .float32);
        full_q_arr = mlx.mlx_array_new_data(&dummy_f32, &[_]c_int{1}, 1, .float32);
    }

    const kd_kern = try getSampleDrawKernelAndCfg(.{
        .dt = state.dt,
        .v = state.v_c,
        .stride = state.v_c,
        .mask = if (state.has_mask) 1 else 0,
        .mode = mode_in,
        .k = k_c,
    });
    const d_ins = [_]Array{ logits_row, state.mask_arr, state.lparams, vrow_row, seeds_arr, cands_arr, cand_q_arr, full_q_arr };
    const d_ivec = mlx.mlx_vector_array_new_data(&d_ins, d_ins.len);
    defer _ = mlx.mlx_vector_array_free(d_ivec);
    var d_ovec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(d_ovec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&d_ovec, kd_kern.kern, d_ivec, kd_kern.cfg, s));

    var sel_arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sel_arr);
    try mlx.check(mlx.mlx_vector_array_get(&sel_arr, d_ovec, 0));
    try mlx.check(mlx.mlx_array_eval(sel_arr));
    const sel_ptr = mlx.mlx_array_data_int32(sel_arr) orelse return error.MtpVerifyUnreadable;
    const tok_i32 = sel_ptr[0];
    if (tok_i32 < 0 or tok_i32 >= state.v_c) return error.MtpVerifyTokenOutOfRange;
    return @intCast(tok_i32);
}

fn fastSampleVerifySolo(
    logits_2d: Array,
    suppress_mask: abi.Array,
    temp: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    draft_toks: []const u32,
    cap: u32,
    is_copy: bool,
    compact: *const dflash2_mod.Dflash2State.SampledDraftCompact,
    seed: u64,
    s: Stream,
) !struct { accepted_cap: usize, bonus_tok: u32 } {
    const kd = draft_toks.len;
    var state = try fastSampleVerifySearch(
        logits_2d,
        suppress_mask,
        temp,
        top_k,
        top_p,
        min_p,
        if (kd > 0) draft_toks else null,
        s,
    );
    defer state.deinit();

    const accepted_cap: usize = if (kd == 0) blk_zero: {
        if (state.is_topk) {
            const ev_arrs = [_]Array{ state.topk_ids, state.topk_probs };
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_eval(ev_vec));
        }
        break :blk_zero 0;
    } else blk_acc: {
        if (state.is_topk) {
            const ev_arrs = [_]Array{ state.accept_p, state.topk_ids, state.topk_probs };
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_arrs, ev_arrs.len);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_eval(ev_vec));
        } else {
            try mlx.check(mlx.mlx_array_eval(state.accept_p));
        }
        const p_ptr = mlx.mlx_array_data_float32(state.accept_p) orelse return error.MtpVerifyUnreadable;
        break :blk_acc decideSampledAcceptPrefix(kd, cap, p_ptr[0..kd], compact.chosen_q[0..kd], is_copy, seed);
    };

    var mode_use: c_int = 0;
    var cid_opt: ?Array = null;
    var cpr_opt: ?Array = null;
    // Copy drafts are a point-mass draft law (q(d) = 1 at the drafted token), so the lossless
    // rejection residual is max(0, p - q) = p with `d` zeroed, renormalized: draw through the
    // existing MODE 1 residual path with a single candidate `d` at q = 1.0 on the rejected row.
    var copy_ids_buf: [max_tree_nodes]i32 = @splat(-1);
    var copy_q_buf: [max_tree_nodes]f32 = @splat(0.0);
    var copy_cid: Array = .{ .ctx = null };
    var copy_cpr: Array = .{ .ctx = null };
    defer {
        cmm.freeArr(&copy_cid);
        cmm.freeArr(&copy_cpr);
    }
    if (accepted_cap < kd and is_copy) {
        const rows_c: c_int = @intCast(accepted_cap + 1);
        copy_ids_buf[accepted_cap] = @intCast(draft_toks[accepted_cap]);
        copy_q_buf[accepted_cap] = 1.0;
        copy_cid = mlx.mlx_array_new_data(&copy_ids_buf, &[_]c_int{ rows_c, 1 }, 2, .int32);
        copy_cpr = mlx.mlx_array_new_data(&copy_q_buf, &[_]c_int{ rows_c, 1 }, 2, .float32);
        mode_use = 1;
        cid_opt = copy_cid;
        cpr_opt = copy_cpr;
    } else if (accepted_cap < kd and !is_copy and compact.cand_probs.ctx != null) {
        if (compact.cand_ids.ctx != null) {
            mode_use = 1;
            cid_opt = compact.cand_ids;
            cpr_opt = compact.cand_probs;
        } else {
            mode_use = 2;
            cpr_opt = compact.cand_probs;
        }
    }

    const bonus_tok = try fastSampleVerifyDrawRow(&state, accepted_cap, mode_use, cid_opt, cpr_opt, seed, s);
    return .{ .accepted_cap = accepted_cap, .bonus_tok = bonus_tok };
}

fn applySuppressMaskRows(logits_arr: Array, suppress_mask: abi.Array, vocab: usize, s: Stream) !Array {
    if (suppress_mask.ctx == null) return try cmm.cloneArr(logits_arr);
    const mask_arr: Array = .{ .ctx = suppress_mask.ctx };
    const msh = mlx.getShape(mask_arr);
    const v_c: c_int = @intCast(vocab);
    if (mlx.mlx_array_dtype(mask_arr) != .bool_ or msh.len != 1 or msh[0] < v_c) {
        return try cmm.cloneArr(logits_arr);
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
    const neg_inf = try cmm.scalarOf(-std.math.inf(f32), mlx.mlx_array_dtype(logits_arr), s);
    defer _ = mlx.mlx_array_free(neg_inf);
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_where(&out_arr, use_mask, neg_inf, logits_arr, s));
    return out_arr;
}

fn scatterTopProbs2d(top_ids: Array, top_probs: Array, vocab: usize, s: Stream) !Array {
    const ish = mlx.getShape(top_ids);
    const k_cols: usize = @intCast(ish[1]);
    if (k_cols <= 32) {
        return try dflash2_mod.scatterTopKProbsToVocab(top_ids, top_probs, vocab, s);
    }
    if (k_cols <= 64) {
        var ids3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids3);
        try mlx.check(mlx.mlx_reshape(&ids3, top_ids, &[_]c_int{ 1, ish[0], ish[1] }, 3, s));
        var pr3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pr3);
        try mlx.check(mlx.mlx_reshape(&pr3, top_probs, &[_]c_int{ 1, ish[0], ish[1] }, 3, s));
        const sc3 = try dflash2_mod.dflashScatterProbsFused(ids3, pr3, @intCast(vocab), s);
        defer _ = mlx.mlx_array_free(sc3);
        var out2 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out2);
        try mlx.check(mlx.mlx_reshape(&out2, sc3, &[_]c_int{ ish[0], @intCast(vocab) }, 2, s));
        return out2;
    }
    var zeros_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(zeros_v);
    try mlx.check(mlx.mlx_zeros(&zeros_v, &[_]c_int{ ish[0], @intCast(vocab) }, 2, .float32, s));
    const ids_i32 = if (mlx.mlx_array_dtype(top_ids) == .int32) try cmm.cloneArr(top_ids) else blk_id: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, top_ids, .int32, s));
        break :blk_id tmp;
    };
    defer _ = mlx.mlx_array_free(ids_i32);
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_put_along_axis(&out_arr, zeros_v, ids_i32, top_probs, 1, s));
    return out_arr;
}

fn targetFilteredProbs(
    logits_2d: Array,
    suppress_mask: abi.Array,
    temp: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
    s: Stream,
) !Array {
    const sh = mlx.getShape(logits_2d);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0) return error.BadShape;
    const vocab: usize = @intCast(sh[1]);

    var cur = if (mlx.mlx_array_dtype(logits_2d) == .float32) try cmm.cloneArr(logits_2d) else blk_f32: {
        var tmp = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tmp);
        try mlx.check(mlx.mlx_astype(&tmp, logits_2d, .float32, s));
        break :blk_f32 tmp;
    };
    defer cmm.freeArr(&cur);

    if (suppress_mask.ctx != null) {
        const masked = try applySuppressMaskRows(cur, suppress_mask, vocab, s);
        cmm.freeArr(&cur);
        cur = masked;
    }

    if (temp != 1.0) {
        const t_arr = mlx.mlx_array_new_float(temp);
        defer _ = mlx.mlx_array_free(t_arr);
        var scaled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_divide(&scaled, cur, t_arr, s));
        cmm.freeArr(&cur);
        cur = scaled;
    }

    if (top_k > 0 and top_k < vocab) {
        var top_vals = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(top_vals);
        var top_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(top_ids);
        try topRanksDescending(&top_vals, &top_ids, cur, top_k, s);

        const filtered_vals = if (top_k > 1 and (top_p < 1.0 or min_p > 0.0))
            try dflash2_mod.filterLogitsTopKTopPMinP(top_vals, 0, top_p, min_p, s)
        else
            try cmm.cloneArr(top_vals);
        defer _ = mlx.mlx_array_free(filtered_vals);

        var top_probs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(top_probs);
        try mlx.check(mlx.mlx_softmax_axis(&top_probs, filtered_vals, -1, true, s));
        return try scatterTopProbs2d(top_ids, top_probs, vocab, s);
    }

    const filtered = if (top_p < 1.0 or min_p > 0.0)
        try dflash2_mod.filterLogitsTopKTopPMinP(cur, top_k, top_p, min_p, s)
    else
        try cmm.cloneArr(cur);
    defer _ = mlx.mlx_array_free(filtered);

    var probs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, filtered, -1, true, s));
    return probs;
}

fn splitMix64Next(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn uniformF32(state: *u64) f32 {
    const bits24: u32 = @intCast(splitMix64Next(state) >> 40);
    return @as(f32, @floatFromInt(bits24)) * (1.0 / 16777216.0);
}

const SampledAcceptDecision = struct {
    accepted: u32,
    next_token: u32,
};

fn decideSampledAcceptPrefix(
    kd: usize,
    cap: u32,
    target_p: []const f32,
    chosen_q: []const f32,
    is_copy: bool,
    seed: u64,
) usize {
    var rng_state: u64 = seed ^ 0xA5A55A5A9E3779B9;
    var acc: usize = 0;
    while (acc < kd) : (acc += 1) {
        const p_i = target_p[acc];
        const q_i: f32 = if (is_copy) 1.0 else chosen_q[acc];
        const u_i = uniformF32(&rng_state);
        if (!(p_i > 0.0 and q_i > 0.0) or u_i * q_i >= p_i) break;
    }
    return @min(acc, @as(usize, cap));
}

fn truncateSampledStop(
    round_tokens: []const u32,
    accepted_cap: usize,
    bonus_token: u32,
    stops: []const u32,
) SampledAcceptDecision {
    for (round_tokens[1 .. 1 + accepted_cap], 0..) |tok, idx| {
        if (std.mem.indexOfScalar(u32, stops, tok) != null) {
            return .{ .accepted = @intCast(idx), .next_token = tok };
        }
    }
    return .{ .accepted = @intCast(accepted_cap), .next_token = bonus_token };
}

fn sampleBonusOrResidualToken(
    target_p: Array,
    accepted_cap: usize,
    kd: usize,
    is_copy: bool,
    copy_tok: u32,
    compact: *const dflash2_mod.Dflash2State.SampledDraftCompact,
    vocab: usize,
    seed: u64,
    s: Stream,
) !u32 {
    const vocab_i: c_int = @intCast(vocab);
    const acc_i: c_int = @intCast(accepted_cap);
    const st2 = [_]c_int{ 1, 1 };

    var r_row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r_row);
    try mlx.check(mlx.mlx_slice(&r_row, target_p, &[_]c_int{ acc_i, 0 }, 2, &[_]c_int{ acc_i + 1, vocab_i }, 2, &st2, 2, s));

    var dist = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dist);
    // Copy drafts are a point-mass draft law q = one_hot(copy_tok): residual max(0, p - q) zeroes `copy_tok`.
    const copy_residual = accepted_cap < kd and is_copy;
    if (copy_residual or (accepted_cap < kd and !is_copy and compact.cand_probs.ctx != null)) {
        var q_row = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_row);
        if (copy_residual) {
            var zeros_v = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zeros_v);
            try mlx.check(mlx.mlx_zeros(&zeros_v, &[_]c_int{ 1, vocab_i }, 2, .float32, s));
            const copy_id_i32 = [_]i32{@intCast(copy_tok)};
            const copy_idx = mlx.mlx_array_new_data(&copy_id_i32, &[_]c_int{ 1, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(copy_idx);
            const one_f = mlx.mlx_array_new_float(1.0);
            defer _ = mlx.mlx_array_free(one_f);
            try mlx.check(mlx.mlx_put_along_axis(&q_row, zeros_v, copy_idx, one_f, -1, s));
        } else if (compact.cand_ids.ctx != null) {
            const csh = mlx.getShape(compact.cand_ids);
            var cid_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cid_sl);
            try mlx.check(mlx.mlx_slice(&cid_sl, compact.cand_ids, &[_]c_int{ acc_i, 0 }, 2, &[_]c_int{ acc_i + 1, csh[1] }, 2, &st2, 2, s));
            var cpr_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cpr_sl);
            try mlx.check(mlx.mlx_slice(&cpr_sl, compact.cand_probs, &[_]c_int{ acc_i, 0 }, 2, &[_]c_int{ acc_i + 1, csh[1] }, 2, &st2, 2, s));
            q_row = try scatterTopProbs2d(cid_sl, cpr_sl, vocab, s);
        } else {
            var q_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl);
            try mlx.check(mlx.mlx_slice(&q_sl, compact.cand_probs, &[_]c_int{ acc_i, 0 }, 2, &[_]c_int{ acc_i + 1, vocab_i }, 2, &st2, 2, s));
            if (mlx.mlx_array_dtype(q_sl) == .float32) {
                try mlx.check(mlx.mlx_array_set(&q_row, q_sl));
            } else {
                try mlx.check(mlx.mlx_astype(&q_row, q_sl, .float32, s));
            }
        }

        const zero_f = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero_f);
        const denom_one = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(denom_one);

        var raw_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(raw_diff);
        try mlx.check(mlx.mlx_subtract(&raw_diff, r_row, q_row, s));

        var diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(diff);
        try mlx.check(mlx.mlx_maximum(&diff, raw_diff, zero_f, s));

        var sum_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum_diff);
        try mlx.check(mlx.mlx_sum_axis(&sum_diff, diff, -1, true, s));

        var valid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(valid);
        var positive = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(positive);
        var finite = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(finite);
        try mlx.check(mlx.mlx_greater(&positive, sum_diff, zero_f, s));
        try mlx.check(mlx.mlx_isfinite(&finite, sum_diff, s));
        try mlx.check(mlx.mlx_logical_and(&valid, positive, finite, s));

        var denom = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(denom);
        // Normalize by the actual residual mass, even below 1e-6. Use a safe denominator only
        // for invalid residuals, whose result is discarded in favor of r_row below.
        try mlx.check(mlx.mlx_where(&denom, valid, sum_diff, denom_one, s));

        var norm_diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(norm_diff);
        try mlx.check(mlx.mlx_divide(&norm_diff, diff, denom, s));

        try mlx.check(mlx.mlx_where(&dist, valid, norm_diff, r_row, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&dist, r_row));
    }

    var log_dist = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(log_dist);
    try mlx.check(mlx.mlx_log(&log_dist, dist, s));

    var key_bonus = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key_bonus);
    try mlx.check(mlx.mlx_random_key(&key_bonus, seed ^ 0x5555555555555555));

    var sampled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sampled);
    try mlx.check(mlx.mlx_random_categorical(&sampled, log_dist, -1, key_bonus, s));

    var samp_i32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(samp_i32);
    if (mlx.mlx_array_dtype(sampled) == .int32) {
        try mlx.check(mlx.mlx_array_set(&samp_i32, sampled));
    } else {
        try mlx.check(mlx.mlx_astype(&samp_i32, sampled, .int32, s));
    }
    try mlx.check(mlx.mlx_array_eval(samp_i32));
    var tok_i32: i32 = 0;
    try mlx.check(mlx.mlx_array_item_int32(&tok_i32, samp_i32));
    if (tok_i32 < 0 or tok_i32 >= vocab_i) return error.MtpVerifyTokenOutOfRange;
    return @intCast(tok_i32);
}

fn draftStepSampledSolo(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slot: *model_mod.SlotState,
    mtp_slot: *MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    const prof_on = profEnabled();
    const t0: u64 = if (prof_on) mtpProfNowNs() else 0;
    const s = m.s;
    const c = m.config;
    const dw = &m.dflash2.?;
    const ds = try mtp_slot.ensureDflash2(m.allocator, dw);
    _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);

    const temp: f32 = f.draft_temperature;
    const seed: u64 = if (f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64)) f.draft_seed else 0;
    const top_k: u32 = if (f.size >= @offsetOf(abi.Forward, "top_k") + @sizeOf(u32)) f.top_k else 0;
    const top_p: f32 = if (f.size >= @offsetOf(abi.Forward, "top_p") + @sizeOf(f32)) f.top_p else 1.0;
    const min_p: f32 = if (f.size >= @offsetOf(abi.Forward, "min_p") + @sizeOf(f32)) f.min_p else 0.0;
    const copy_drafts: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32)))
        f.draft_ids.slice()
    else
        &.{};
    const stops = stopTokensOf(f);
    const cap: u32 = @min(f.accept_cap, @as(u32, abi.max_round_tokens - 1));
    const t1_tok = f.tokens.slice()[0];
    const p0: u64 = f.positions.slice()[0];
    const offset: c_int = @intCast(p0);
    const cache = f.caches.slice()[0];
    const cops = f.cache_ops.?;

    if (!g_df2_fused_solo_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged fused solo sampled draftStepGroup (temp={d:.2}, top_k={d}, top_p={d:.2})\n", .{ temp, top_k, top_p });
    }

    var round_tokens: [max_tree_nodes]u32 = @splat(0);
    round_tokens[0] = t1_tok;
    var kd: usize = 0;
    const is_copy = (copy_drafts.len > 0 and cap > 0);
    var compact: dflash2_mod.Dflash2State.SampledDraftCompact = .{};
    defer compact.deinit();

    const t_draft0: u64 = if (prof_on) mtpProfNowNs() else 0;
    if (is_copy) {
        const max_copy_w = @max(@as(usize, 8), dflash2_mod.treeWidth());
        const max_kd = @min(@as(usize, cap), @min(copy_drafts.len, @min(max_copy_w -| 1, max_tree_nodes - 1)));
        var produced_n: usize = 0;
        for (copy_drafts[0..max_kd]) |tok| {
            round_tokens[1 + produced_n] = tok;
            produced_n += 1;
            if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
        }
        kd = produced_n;
    } else if (cap > 0 and ds.absLen() == p0) {
        const n_need = @min(
            @as(usize, cap),
            @min(dflash2_mod.df2CardAdaptiveWidth(mtp_slot.ev_acc[0], dflash2_mod.maxDraftTokens(dw.draftCount())), max_tree_nodes - 1),
        );
        if (n_need > 0) {
            const sm_opt: ?Array = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
            const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;
            compact = try ds.draftBlockSampledCompact(
                dw,
                t1_tok,
                m.embed_w,
                &m.lm_head,
                q2_opt,
                sm_opt,
                temp,
                seed,
                top_k,
                top_p,
                min_p,
                n_need,
            );
            var produced_n: usize = @min(compact.len, n_need);
            for (0..produced_n) |di| {
                const tok = compact.tokens[di];
                round_tokens[1 + di] = tok;
                if (std.mem.indexOfScalar(u32, stops, tok) != null) {
                    produced_n = di + 1;
                    break;
                }
            }
            kd = produced_n;
        }
    }
    const t_draft1: u64 = if (prof_on) mtpProfNowNs() else 0;

    var shared_angles: Array = .{ .ctx = null };
    defer cmm.freeArr(&shared_angles);
    if (kd >= 1 and c.head_dim == 256 and m.gdn_scratch.eps_arr.ctx != null) {
        const rd: c_int = @intCast(c.rotaryDims());
        shared_angles = try ropeAngleRowsCached(s, rd, c.rope_theta, @intCast(p0), @intCast(kd + 1), m.allocator);
    }

    const tree = TreeSpec.initLinear(round_tokens[0 .. 1 + kd]);
    var verify_cap: VerifyCapture = undefined;
    try verify_cap.initInPlace(c.linearLayerCount(), c.attnCacheLayerCount());
    var verify_cap_owned = true;
    defer if (verify_cap_owned) verify_cap.deinit();

    var verify_stream: Array = .{ .ctx = null };
    defer cmm.freeArr(&verify_stream);
    var logits_all: Array = .{ .ctx = null };
    defer cmm.freeArr(&logits_all);

    const sa_opt: ?Array = if (shared_angles.ctx != null) shared_angles else null;
    try trunkVerifyForward(
        m,
        trunk_slot,
        cops,
        cache,
        &tree,
        offset,
        false,
        f.suppress_mask,
        sa_opt,
        null,
        &verify_cap,
        &logits_all,
        &verify_stream,
    );

    var accepted_cap: usize = 0;
    var bonus_tok: u32 = 0;
    var t_vbuild: u64 = 0;
    if (sampledFastVerifyEnabled() and mlx.streamIsGpu(s)) {
        if (!g_sampled_fast_verify_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged zero-sort sampled fast verify (temp={d:.2}, top_k={d}, top_p={d:.2}, min_p={d:.2})\n", .{ temp, top_k, top_p, min_p });
        }
        t_vbuild = if (prof_on) mtpProfNowNs() else 0;
        const fast_res = try fastSampleVerifySolo(
            logits_all,
            f.suppress_mask,
            temp,
            top_k,
            top_p,
            min_p,
            round_tokens[1 .. 1 + kd],
            cap,
            is_copy,
            &compact,
            seed,
            s,
        );
        accepted_cap = fast_res.accepted_cap;
        bonus_tok = fast_res.bonus_tok;
    } else {
        const target_p = try targetFilteredProbs(logits_all, f.suppress_mask, temp, top_k, top_p, min_p, s);
        defer _ = mlx.mlx_array_free(target_p);
        t_vbuild = if (prof_on) mtpProfNowNs() else 0;

        accepted_cap = if (kd == 0) 0 else blk_acc: {
            const kd_c: c_int = @intCast(kd);
            const vocab_c: c_int = @intCast(c.vocab_size);
            var p_rows = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_rows);
            try mlx.check(mlx.mlx_slice(&p_rows, target_p, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ kd_c, vocab_c }, 2, &[_]c_int{ 1, 1 }, 2, s));

            var draft_i32_buf: [max_tree_nodes]i32 = undefined;
            for (0..kd) |di| draft_i32_buf[di] = @intCast(round_tokens[1 + di]);
            const draft_ids_2d = mlx.mlx_array_new_data(&draft_i32_buf, &[_]c_int{ kd_c, 1 }, 2, .int32);
            defer _ = mlx.mlx_array_free(draft_ids_2d);

            var taken_p = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_p);
            try mlx.check(mlx.mlx_take_along_axis(&taken_p, p_rows, draft_ids_2d, -1, s));

            var accept_p = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(accept_p);
            try mlx.check(mlx.mlx_reshape(&accept_p, taken_p, &[_]c_int{kd_c}, 1, s));
            try mlx.check(mlx.mlx_array_eval(accept_p));
            const p_ptr = mlx.mlx_array_data_float32(accept_p) orelse return error.MtpVerifyUnreadable;
            break :blk_acc decideSampledAcceptPrefix(kd, cap, p_ptr[0..kd], compact.chosen_q[0..kd], is_copy, seed);
        };

        bonus_tok = try sampleBonusOrResidualToken(
            target_p,
            accepted_cap,
            kd,
            is_copy,
            if (accepted_cap < kd) round_tokens[1 + accepted_cap] else 0,
            &compact,
            @intCast(c.vocab_size),
            seed,
            s,
        );
    }
    const t_veval: u64 = if (prof_on) mtpProfNowNs() else 0;
    const final_dec = truncateSampledStop(round_tokens[0 .. 1 + kd], accepted_cap, bonus_tok, stops);

    var path: [max_tree_nodes]i32 = undefined;
    const path_len: usize = 1 + @as(usize, final_dec.accepted);
    for (0..path_len) |pi| path[pi] = @intCast(pi);

    var open = OpenRound{
        .p0 = p0,
        .tree = tree,
        .verify_stream = verify_stream,
        .verify_cap = verify_cap,
        .cache = cache,
        .cache_ops = cops,
        .used_copy_drafts = is_copy,
    };
    verify_stream = .{ .ctx = null };
    verify_cap_owned = false;
    defer open.deinit();

    var eval_batch: CommitEvalBatch = .{};
    defer eval_batch.deinit(m.allocator);
    try commitRoundWithEvalBatchOpts(m, mw, trunk_slot, mtp_slot, &open, path[0..path_len], &eval_batch, false);
    eval_batch.flush();
    if (!is_copy and kd > 0) {
        evObserveAccept(&mtp_slot.ev_acc, @intCast(kd), final_dec.accepted, 0.08);
    }

    out.round = .{
        .n = 1 + final_dec.accepted,
        .accepted = final_dec.accepted,
        .next_token = final_dec.next_token,
        .rows = @intCast(tree.len),
        .position = p0 + 1 + final_dec.accepted,
    };
    @memcpy(out.round.tokens[0..path_len], round_tokens[0..path_len]);

    if (prof_on) {
        const t_end = mtpProfNowNs();
        const d_ns = t_draft1 - t_draft0;
        const vb_ns = t_vbuild - t_draft1;
        const ve_ns = t_veval - t_vbuild;
        const c_ns = t_end - t_veval;
        const tot_ns = t_end - t0;
        const rd = g_group_prof_rounds[1].fetchAdd(1, .monotonic) + 1;
        const sd = g_group_prof_draft_ns[1].fetchAdd(d_ns, .monotonic) + d_ns;
        const svb = g_group_prof_vbuild_ns[1].fetchAdd(vb_ns, .monotonic) + vb_ns;
        const sve = g_group_prof_veval_ns[1].fetchAdd(ve_ns, .monotonic) + ve_ns;
        const sc = g_group_prof_commit_ns[1].fetchAdd(c_ns, .monotonic) + c_ns;
        const stot = g_group_prof_tot_ns[1].fetchAdd(tot_ns, .monotonic) + tot_ns;
        const smtot = g_group_prof_mtot[1].fetchAdd(tree.len, .monotonic) + tree.len;
        if (roundProfAll() or rd == 5 or rd % 20 == 0) {
            const rf: f64 = @floatFromInt(rd);
            const avg_vb = @as(f64, @floatFromInt(svb)) / (rf * 1e6);
            const avg_ve = @as(f64, @floatFromInt(sve)) / (rf * 1e6);
            log.info(
                "[HINT8_ROUND_PROF] lanes=1 w_rows={d} verify={d:.2} draft={d:.2} commit={d:.2} total={d:.2} build={d:.2} eval={d:.2} m_tot={d} avg_m={d:.1}\n",
                .{
                    tree.len,
                    avg_vb + avg_ve,
                    @as(f64, @floatFromInt(sd)) / (rf * 1e6),
                    @as(f64, @floatFromInt(sc)) / (rf * 1e6),
                    @as(f64, @floatFromInt(stot)) / (rf * 1e6),
                    avg_vb,
                    avg_ve,
                    tree.len,
                    @as(f64, @floatFromInt(smtot)) / rf,
                },
            );
        }
    }
}

pub fn draftStepGroup(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slots: []*model_mod.SlotState,
    mtp_slots: []*MtpSlotState,
    fs: []const abi.Forward,
    outs: []abi.ForwardOut,
) !abi.Verdict {
    const prof_on = profEnabled();
    const planner_on = group_planner.isAutoPlannerEnabled();
    const t0: u64 = if (prof_on or planner_on) mtpProfNowNs() else 0;
    const n_lanes = fs.len;
    if (n_lanes < 1 or n_lanes > max_group_lanes) {
        return abi.Verdict.refuse(.unsupported, "qwen4_hint8: group size unsupported");
    }
    if (m.dflash2 == null or !mlx.streamIsGpu(m.s)) {
        return abi.Verdict.refuse(.unsupported, "qwen4_hint8: dflash2 group unavailable");
    }
    if (n_lanes == 1) {
        const f0 = &fs[0];
        const has_dt = f0.size >= @offsetOf(abi.Forward, "draft_temperature") + @sizeOf(f32);
        const is_sampled = has_dt and f0.draft_temperature > 0.0 and std.math.isFinite(f0.draft_temperature);
        if (!is_sampled) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: solo greedy uses step");
        }
        if (!df2FusedSoloSampledEnabled()) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: solo sampled fused disabled");
        }
        if (f0.rows != 1 or f0.tokens.len == 0 or f0.cache_ops == null or f0.caches.len == 0 or f0.positions.len == 0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: invalid group forward");
        }
        mtp_slots[0].clearOpenVerify();
        try draftStepSampledSolo(m, mw, trunk_slots[0], mtp_slots[0], f0, &outs[0]);
        return .ok;
    }
    const base_cops = fs[0].cache_ops orelse return abi.Verdict.refuse(.unsupported, "qwen4_hint8: missing cache_ops");
    for (fs) |*f| {
        if (f.rows != 1 or f.tokens.len == 0 or f.cache_ops == null or f.cache_ops.? != base_cops or
            f.caches.len == 0 or f.positions.len == 0)
        {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: invalid group forward");
        }
        if (f.size >= @offsetOf(abi.Forward, "draft_temperature") + @sizeOf(f32) and f.draft_temperature != 0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: sampled lane");
        }
        if (f.size >= @offsetOf(abi.Forward, "top_k") + @sizeOf(u32) and f.top_k != 0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: sampled top_k");
        }
        if (f.size >= @offsetOf(abi.Forward, "top_p") + @sizeOf(f32) and f.top_p != 1.0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: sampled top_p");
        }
        if (f.size >= @offsetOf(abi.Forward, "min_p") + @sizeOf(f32) and f.min_p != 0.0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: sampled min_p");
        }
    }

    for (mtp_slots) |ms| ms.clearOpenVerify();

    const dw = &m.dflash2.?;
    const min_auto_w = minAutoWidthForGroup(m, mtp_slots, fs);
    const target_w = groupBlockWidthWithMin(n_lanes, min_auto_w);
    if (target_w <= 1) {
        var any_persist_bound_w1 = false;
        for (trunk_slots) |ts_w1| {
            if (ts_w1.gdn_group_bound or ts_w1.ple_group_bound) {
                any_persist_bound_w1 = true;
                break;
            }
        }
        const w1_pre_active = m.gdn_scratch.hasActiveW1Persist();
        const w1_ep_before: u64 = m.gdn_scratch.w1PersistEpoch();
        var tok_buf: [max_group_lanes]u32 = undefined;
        var pos_buf: [max_group_lanes]u32 = undefined;
        var cache_buf: [max_group_lanes]abi.Handle = undefined;
        var slot_id_buf: [max_group_lanes]u32 = undefined;
        var all_have_slots = true;
        var mtp_opt_buf: [max_group_lanes]?*MtpSlotState = undefined;
        var same_sm = true;
        const sm0_ctx = fs[0].suppress_mask.ctx;
        for (0..n_lanes) |k| {
            tok_buf[k] = fs[k].tokens.slice()[0];
            pos_buf[k] = fs[k].positions.slice()[0];
            cache_buf[k] = fs[k].caches.slice()[0];
            if (fs[k].slots.len > 0) {
                slot_id_buf[k] = fs[k].slots.slice()[0];
            } else {
                all_have_slots = false;
            }
            mtp_opt_buf[k] = mtp_slots[k];
            if (fs[k].suppress_mask.ctx != sm0_ctx) same_sm = false;
        }
        var bf: abi.Forward = .{
            .mode = .decode,
            .rows = 1,
            .tokens = abi.Span(u32).of(tok_buf[0..n_lanes]),
            .positions = abi.Span(u32).of(pos_buf[0..n_lanes]),
            .caches = abi.Span(abi.Handle).of(cache_buf[0..n_lanes]),
            .slots = if (all_have_slots) abi.Span(u32).of(slot_id_buf[0..n_lanes]) else .{},
            .cache_ops = base_cops,
            .logits = .last_row,
            .want_hidden = false,
        };
        var bout: abi.ForwardOut = .{};
        clearLazyGdnCommitForModel(@intFromPtr(m));
        try model_mod.forwardBatched(m, trunk_slots, mtp_opt_buf[0..n_lanes], &bf, &bout);
        const logits_all: Array = .{ .ctx = bout.logits.ctx };
        defer _ = mlx.mlx_array_free(logits_all);

        const picks_arr = if (same_sm)
            try greedyArgmaxBatch(logits_all, fs[0].suppress_mask, m.s)
        else blk_p: {
            const vocab_i = mlx.getShape(logits_all)[1];
            const st2_l = [_]c_int{ 1, 1 };
            var p_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
            defer for (0..n_lanes) |k| cmm.freeArr(&p_parts[k]);
            for (0..n_lanes) |k| {
                const kb: c_int = @intCast(k);
                var l2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(l2);
                try mlx.check(mlx.mlx_slice(&l2, logits_all, &[_]c_int{ kb, 0 }, 2, &[_]c_int{ kb + 1, vocab_i }, 2, &st2_l, 2, m.s));
                p_parts[k] = try greedyArgmaxBatch(l2, fs[k].suppress_mask, m.s);
            }
            break :blk_p try concatList(p_parts[0..n_lanes], 0, m.s);
        };
        defer _ = mlx.mlx_array_free(picks_arr);
        try mlx.check(mlx.mlx_array_eval(picks_arr));
        const p_ptr = mlx.mlx_array_data_int32(picks_arr) orelse return error.MtpVerifyUnreadable;
        for (0..n_lanes) |k| {
            const wc_i32 = p_ptr[k];
            if (wc_i32 < 0 or wc_i32 >= @as(i32, @intCast(m.config.vocab_size))) return error.MtpVerifyTokenOutOfRange;
            outs[k].round = .{
                .n = 1,
                .accepted = 0,
                .next_token = @intCast(wc_i32),
                .rows = 1,
                .position = pos_buf[k] + 1,
            };
            outs[k].round.tokens[0] = tok_buf[k];
        }
        if (planner_on) {
            const elapsed_ns = mtpProfNowNs() -| t0;
            const round_ms: f32 = @as(f32, @floatFromInt(elapsed_ns)) / 1e6;
            const w1_ep_after: u64 = m.gdn_scratch.w1PersistEpoch();
            const did_repack_w1 = any_persist_bound_w1 or
                (!w1_pre_active and m.gdn_scratch.hasActiveW1Persist()) or
                (w1_ep_after != w1_ep_before);
            const first_seen_w1 = group_planner.markShapeSeenGlobal(n_lanes, 1);
            group_planner.recordGlobalRound(n_lanes, 1, round_ms, @intCast(n_lanes), first_seen_w1 or did_repack_w1);
        }
        return .ok;
    }
    const prev_ms_grp_step = cmm.setMultiStreamGroup(true);
    defer _ = cmm.setMultiStreamGroup(prev_ms_grp_step);
    const max_copy_d: usize = groupMaxCopyW(target_w) -| 1;
    const max_drafts_grp: usize = @min(dflash2_mod.maxDraftTokens(dw.draftCount()), target_w -| 1);

    var n_lin: usize = 0;
    var n_full: usize = 0;
    for (m.layers) |l| {
        switch (l.attn) {
            .linear => n_lin += 1,
            .full => n_full += 1,
        }
    }

    var ds_ptrs: [max_group_lanes]*const dflash2_mod.Dflash2State = undefined;
    var ds_anchors: [max_group_lanes]u32 = undefined;
    var ds_sms: [max_group_lanes]?Array = @splat(null);
    var ds_lane_idx: [max_group_lanes]usize = undefined;
    var n_draft: usize = 0;

    var p0s: [max_group_lanes]u64 = undefined;
    var offsets: [max_group_lanes]c_int = undefined;
    var caches: [max_group_lanes]abi.Handle = undefined;
    var sms: [max_group_lanes]abi.Array = undefined;
    const trees = try m.allocator.alloc(TreeSpec, n_lanes);
    defer m.allocator.free(trees);
    var used_copy: [max_group_lanes]bool = @splat(false);
    const caps = try m.allocator.alloc(VerifyCapture, n_lanes);
    var cap_inited: [max_group_lanes]bool = @splat(false);
    defer {
        for (0..n_lanes) |k| {
            if (cap_inited[k]) caps[k].deinit();
        }
        m.allocator.free(caps);
    }

    for (0..n_lanes) |k| {
        const f = &fs[k];
        p0s[k] = f.positions.slice()[0];
        offsets[k] = @intCast(p0s[k]);
        caches[k] = f.caches.slice()[0];
        sms[k] = f.suppress_mask;
        try caps[k].initInPlace(n_lin, n_full);
        cap_inited[k] = true;

        const t1_tok = f.tokens.slice()[0];
        draft_overlap.drop(&mtp_slots[k].pre_draft);
        const ds = try mtp_slots[k].ensureDflash2(m.allocator, dw);
        const copy_drafts: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32)))
            f.draft_ids.slice()
        else
            &.{};
        if (copy_drafts.len > 0 and f.accept_cap > 0) {
            const stops = stopTokensOf(f);
            const kd: usize = @min(@min(copy_drafts.len, @as(usize, f.accept_cap)), @min(max_copy_d, max_tree_nodes - 1));
            var round_toks: [max_tree_nodes]u32 = undefined;
            round_toks[0] = t1_tok;
            var produced_n: usize = 0;
            for (copy_drafts[0..kd]) |tok| {
                round_toks[1 + produced_n] = tok;
                produced_n += 1;
                if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
            }
            trees[k] = TreeSpec.initLinear(round_toks[0 .. 1 + produced_n]);
            used_copy[k] = true;
        } else {
            const cap_k: usize = @min(@as(usize, f.accept_cap), max_drafts_grp);
            if (cap_k > 0 and ds.absLen() == p0s[k]) {
                ds_ptrs[n_draft] = ds;
                ds_anchors[n_draft] = t1_tok;
                ds_sms[n_draft] = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
                ds_lane_idx[n_draft] = k;
                n_draft += 1;
            }
            trees[k] = TreeSpec.initLinear(&[_]u32{t1_tok});
        }
    }

    const df2_pool_cnt_before: usize = m.df2_kv_pool.active_count;
    const t_draft0: u64 = if (prof_on) mtpProfNowNs() else 0;
    if (n_draft > 0) {
        const df_toks = try m.allocator.alloc([dflash2_mod.max_block_size]u32, n_draft);
        defer m.allocator.free(df_toks);
        @memset(df_toks, @splat(0));
        var df_lens: [max_group_lanes]usize = @splat(0);
        const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;
        if (dflash2_mod.df2GroupKvPoolEnabled() and n_draft >= 2) {
            try dflash2_mod.Dflash2State.draftBlockBatchPooled(
                &m.df2_kv_pool,
                ds_ptrs[0..n_draft],
                dw,
                ds_anchors[0..n_draft],
                m.embed_w,
                &m.lm_head,
                q2_opt,
                ds_sms[0..n_draft],
                max_drafts_grp,
                df_toks[0..n_draft],
                df_lens[0..n_draft],
            );
        } else {
            if (m.df2_kv_pool.active_count > 0) {
                for (0..n_draft) |di_ex| {
                    if (mtp_slots[ds_lane_idx[di_ex]].dflash2_state) |*ds_ex| {
                        _ = try m.df2_kv_pool.exportSlotIfBound(ds_ex, m.s);
                    }
                }
            }
            try dflash2_mod.Dflash2State.draftBlockBatch(
                ds_ptrs[0..n_draft],
                dw,
                ds_anchors[0..n_draft],
                m.embed_w,
                &m.lm_head,
                q2_opt,
                ds_sms[0..n_draft],
                max_drafts_grp,
                df_toks[0..n_draft],
                df_lens[0..n_draft],
            );
        }

        for (0..n_draft) |di| {
            const k = ds_lane_idx[di];
            const f = &fs[k];
            const stops = stopTokensOf(f);
            const kd: usize = @min(@min(@as(usize, f.accept_cap), df_lens[di]), max_tree_nodes - 1);
            var round_toks: [max_tree_nodes]u32 = undefined;
            round_toks[0] = f.tokens.slice()[0];
            var produced_n: usize = 0;
            for (0..kd) |tj| {
                const tok = df_toks[di][tj];
                round_toks[1 + tj] = tok;
                produced_n += 1;
                if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
            }
            trees[k] = TreeSpec.initLinear(round_toks[0 .. 1 + produced_n]);
        }
    }
    const t_draft1: u64 = if (prof_on) mtpProfNowNs() else 0;

    var orig_w: [max_group_lanes]usize = @splat(1);
    _ = rightPadRaggedTrees(trees[0..n_lanes], orig_w[0..n_lanes]);

    var argmax_all: Array = .{ .ctx = null };
    defer cmm.freeArr(&argmax_all);
    try trunkVerifyForwardGroup(
        m,
        trunk_slots,
        base_cops,
        caches[0..n_lanes],
        trees[0..n_lanes],
        offsets[0..n_lanes],
        true,
        sms[0..n_lanes],
        caps[0..n_lanes],
        &.{},
        &argmax_all,
        &.{},
    );
    const t_vbuild: u64 = if (prof_on) mtpProfNowNs() else 0;
    try mlx.check(mlx.mlx_array_eval(argmax_all));
    const want_all = mlx.mlx_array_data_int32(argmax_all) orelse return error.MtpVerifyUnreadable;
    const t_veval: u64 = if (prof_on) mtpProfNowNs() else 0;

    var m_tot_grp: usize = 0;
    for (0..n_lanes) |k| m_tot_grp += trees[k].len;

    var row_base: usize = 0;
    var eval_batch: CommitEvalBatch = .{};
    defer eval_batch.deinit(m.allocator);
    const batch_ctx = dflash2_mod.df2BatchCtxEnabled();
    const skip_nospec_ctx = dflash2_mod.df2SkipNospecCtxEnabled() and max_drafts_grp == 0 and m_tot_grp == n_lanes;
    const n_caps_df2 = dw.targetLayers().len;
    const kept_caps_buf = try m.allocator.alloc([dflash2_mod.max_target_layers]Array, n_lanes);
    defer m.allocator.free(kept_caps_buf);
    @memset(kept_caps_buf, @splat(.{ .ctx = null }));
    defer for (0..n_lanes) |k_free| {
        for (0..n_caps_df2) |ci_free| {
            cmm.freeArr(&kept_caps_buf[k_free][ci_free]);
        }
    };
    var ctx_cap_slices: [max_group_lanes][]const Array = undefined;
    var ctx_ds: [max_group_lanes]*dflash2_mod.Dflash2State = undefined;
    var ctx_slots: [max_group_lanes]*model_mod.SlotState = undefined;
    var ctx_p0s: [max_group_lanes]usize = undefined;
    var n_ctx: usize = 0;
    var ctx_any_copy: bool = false;

    const use_bat_cache_grp = groupGdnBatCacheEnabled() and n_lanes <= gdn.max_bat_cache_batch;
    const use_bat_gdn_commit = groupGdnBatchCommitEnabled() and n_lanes >= 2 and n_lanes <= gdn.max_bat_cache_batch and mlx.streamIsGpu(m.s);
    const keep_bat_caps = (use_bat_cache_grp or use_bat_gdn_commit) and n_lin <= max_verify_lin;
    var bat_fin_convs: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_fin_ssms: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_root_ssms: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_conv_ins: [max_verify_lin]Array = @splat(.{ .ctx = null });
    defer if (use_bat_cache_grp and n_lin <= max_verify_lin) {
        for (0..n_lin) |gi_f| {
            cmm.freeArr(&bat_fin_convs[gi_f]);
            cmm.freeArr(&bat_fin_ssms[gi_f]);
            cmm.freeArr(&bat_root_ssms[gi_f]);
            cmm.freeArr(&bat_conv_ins[gi_f]);
        }
    };
    const is_persist_gdn_grp = caps[0].gdn_persist_cap >= @as(c_int, @intCast(n_lanes));
    const have_bat_caps = keep_bat_caps and (caps[0].gdn_batch_lane == 0 or is_persist_gdn_grp);
    var all_full_accept = have_bat_caps;
    var all_root_accept = have_bat_caps;
    var all_seq_prefix = have_bat_caps;
    var all_lanes_seq_prefix = true;
    const lane_paths = try m.allocator.alloc([max_tree_nodes]i32, n_lanes);
    defer m.allocator.free(lane_paths);
    @memset(lane_paths, @splat(0));
    var lane_path_lens: [max_group_lanes]usize = @splat(0);
    var lane_path_lens_i32: [max_group_lanes]i32 = @splat(1);
    var lane_next_toks: [max_group_lanes]u32 = @splat(0);
    var gdn_persist_rows: [max_group_lanes]i32 = @splat(0);
    var ple_persist_rows: [max_group_lanes]i32 = @splat(0);

    for (0..n_lanes) |k| {
        const f = &fs[k];
        const tlen = trees[k].len;
        const want = want_all[row_base .. row_base + tlen];
        row_base += tlen;
        gdn_persist_rows[k] = caps[k].gdn_persist_row;
        ple_persist_rows[k] = caps[k].ple_persist_row;

        const stops = stopTokensOf(f);
        const max_accept: usize = @min(@min(@as(usize, f.accept_cap), orig_w[k] -| 1), abi.max_round_tokens - 1);
        var path_len: usize = 1;
        var cur_idx: usize = 0;
        const w0_i32 = want[0];
        if (w0_i32 < 0 or w0_i32 >= @as(i32, @intCast(m.config.vocab_size))) return error.MtpVerifyTokenOutOfRange;
        var next_token: u32 = @intCast(w0_i32);
        while (path_len - 1 < max_accept) {
            var found: ?usize = null;
            for (cur_idx + 1..tlen) |c_idx| {
                if (trees[k].parents[c_idx] == @as(i32, @intCast(cur_idx)) and trees[k].tokens[c_idx] == next_token) {
                    found = c_idx;
                    break;
                }
            }
            const matched = found orelse break;
            if (std.mem.indexOfScalar(u32, stops, next_token) != null) break;
            lane_paths[k][path_len] = @intCast(matched);
            path_len += 1;
            cur_idx = matched;
            const wc_i32 = want[cur_idx];
            if (wc_i32 < 0 or wc_i32 >= @as(i32, @intCast(m.config.vocab_size))) return error.MtpVerifyTokenOutOfRange;
            next_token = @intCast(wc_i32);
        }
        lane_path_lens[k] = path_len;
        lane_path_lens_i32[k] = @intCast(path_len);
        lane_next_toks[k] = next_token;
        const is_seq = isSequentialPrefix(lane_paths[k][0..path_len]);
        if (!is_seq) {
            all_seq_prefix = false;
            all_lanes_seq_prefix = false;
        }
        if (path_len != trees[k].len or !is_seq) all_full_accept = false;
        if (path_len != 1) all_root_accept = false;
    }

    var gdn_bat_committed = false;
    if (use_bat_gdn_commit and have_bat_caps and all_seq_prefix and n_lin > 0 and
        caps[0].gdn_root_ssms[0].ctx != null and
        (caps[0].gdn_final_ssms[0].ctx != null or (caps[0].gdn_no_root and groupGdnLazyCommitEnabled())) and
        caps[0].gdn_preworks[0].k.ctx != null and caps[0].gdn_conv_inputs[0].ctx != null)
    {
        try commitGroupGdnBatched(
            m,
            trunk_slots[0..n_lanes],
            mtp_slots[0..n_lanes],
            caches[0..n_lanes],
            base_cops,
            n_lanes,
            lane_path_lens_i32[0..n_lanes],
            all_full_accept,
            all_root_accept,
            caps[0].gdn_no_root,
            caps[0].gdn_final_convs[0..n_lin],
            caps[0].gdn_final_ssms[0..n_lin],
            caps[0].gdn_root_ssms[0..n_lin],
            caps[0].gdn_preworks[0..n_lin],
            caps[0].gdn_conv_inputs[0..n_lin],
            true,
            if (is_persist_gdn_grp) @as(usize, @intCast(caps[0].gdn_persist_cap)) else 0,
            if (is_persist_gdn_grp) caps[0].gdn_persist_gen else 0,
            if (is_persist_gdn_grp) gdn_persist_rows[0..n_lanes] else &.{},
            &eval_batch,
            m.s,
        );
        gdn_bat_committed = true;
    } else if (use_bat_cache_grp and have_bat_caps and !is_persist_gdn_grp and (all_full_accept or all_root_accept)) {
        for (0..n_lin) |gi_c| {
            if (caps[0].gdn_final_convs[gi_c].ctx != null) bat_fin_convs[gi_c] = try cmm.cloneArr(caps[0].gdn_final_convs[gi_c]);
            if (caps[0].gdn_final_ssms[gi_c].ctx != null) bat_fin_ssms[gi_c] = try cmm.cloneArr(caps[0].gdn_final_ssms[gi_c]);
            if (!caps[0].gdn_no_root and caps[0].gdn_root_ssms[gi_c].ctx != null) bat_root_ssms[gi_c] = try cmm.cloneArr(caps[0].gdn_root_ssms[gi_c]);
            if (caps[0].gdn_conv_inputs[gi_c].ctx != null) bat_conv_ins[gi_c] = try cmm.cloneArr(caps[0].gdn_conv_inputs[gi_c]);
        }
    }

    const ple_bat_committed = if (all_lanes_seq_prefix and
        caps[0].ple_persist_cap >= @as(c_int, @intCast(n_lanes)) and
        caps[0].ple_batch_gvn.ctx != null)
        try commitGroupPleBatched(
            m,
            trunk_slots[0..n_lanes],
            &caps[0],
            ple_persist_rows[0..n_lanes],
            lane_path_lens_i32[0..n_lanes],
            &eval_batch,
            m.s,
        )
    else
        false;

    const lean_commit_grp = groupCommitLeanEnabled();
    const qsa_bat_committed_mask: u16 = if ((lean_commit_grp or attn.qsaBatchTailCommitEnabled()) and all_lanes_seq_prefix and n_lanes >= 2)
        try commitGroupQsaBatched(m, trunk_slots[0..n_lanes], caps[0..n_lanes], n_lanes, lane_path_lens_i32[0..n_lanes], m.s)
    else
        0;

    var shared_df2_taps: [5]Array = @splat(.{ .ctx = null });
    defer for (&shared_df2_taps) |*tp| cmm.freeArr(tp);
    const ctx_src_rows = try m.allocator.alloc(i32, m_tot_grp);
    defer m.allocator.free(ctx_src_rows);
    var ctx_write_ns: [max_group_lanes]usize = undefined;
    var ctx_src_n: usize = 0;
    var can_fast_df2_taps = dflash2_mod.df2BatchCommitKvEnabled() and batch_ctx and !skip_nospec_ctx and n_caps_df2 == 5 and mlx.streamIsGpu(m.s);
    if (can_fast_df2_taps) {
        var first_tap_k: ?usize = null;
        for (0..n_lanes) |k_t| {
            if (caps[k_t].dflash2_cap_n != 5) continue;
            if (caps[k_t].dflash2_batch_beg < 0 or lane_path_lens[k_t] == 0 or lane_path_lens[k_t] >= dw.config.sliding_window) {
                can_fast_df2_taps = false;
                break;
            }
            if (first_tap_k == null) {
                if (caps[k_t].dflash2_caps[0].ctx == null) {
                    can_fast_df2_taps = false;
                    break;
                }
                const dt0 = mlx.mlx_array_dtype(caps[k_t].dflash2_caps[0]);
                for (0..5) |ci_t| {
                    if (caps[k_t].dflash2_caps[ci_t].ctx == null or mlx.mlx_array_dtype(caps[k_t].dflash2_caps[ci_t]) != dt0) {
                        can_fast_df2_taps = false;
                        break;
                    }
                }
                if (!can_fast_df2_taps) break;
                first_tap_k = k_t;
            }
        }
        if (can_fast_df2_taps) {
            if (first_tap_k) |fk| {
                for (0..5) |ci_t| {
                    shared_df2_taps[ci_t] = try cmm.cloneArr(caps[fk].dflash2_caps[ci_t]);
                }
            } else {
                can_fast_df2_taps = false;
            }
        }
    }

    for (0..n_lanes) |k| {
        const path_len = lane_path_lens[k];
        const path = lane_paths[k][0..path_len];
        const next_token = lane_next_toks[k];
        const accepted: u32 = @intCast(path_len - 1);

        var open_k = OpenRound{
            .p0 = p0s[k],
            .tree = trees[k],
            .verify_stream = .{ .ctx = null },
            .verify_cap = caps[k],
            .cache = caches[k],
            .cache_ops = base_cops,
            .used_copy_drafts = used_copy[k],
        };
        cap_inited[k] = false;
        defer open_k.deinit();

        const skip_df2_ctx = batch_ctx or skip_nospec_ctx;
        try commitRoundWithEvalBatchOpts4(m, mw, trunk_slots[k], mtp_slots[k], &open_k, path, &eval_batch, skip_df2_ctx, gdn_bat_committed, qsa_bat_committed_mask, ple_bat_committed);
        if (batch_ctx and !skip_nospec_ctx and open_k.verify_cap.dflash2_cap_n == n_caps_df2) {
            const ds_k = try mtp_slots[k].ensureDflash2(m.allocator, dw);
            if (ds_k.absLen() == p0s[k]) {
                if (can_fast_df2_taps) {
                    const dbeg_f = open_k.verify_cap.dflash2_batch_beg;
                    for (0..path_len) |pi_r| {
                        ctx_src_rows[ctx_src_n] = dbeg_f + path[pi_r];
                        ctx_src_n += 1;
                    }
                    ctx_write_ns[n_ctx] = path_len;
                    ctx_ds[n_ctx] = ds_k;
                    ctx_slots[n_ctx] = trunk_slots[k];
                    ctx_p0s[n_ctx] = @intCast(p0s[k]);
                    if (open_k.used_copy_drafts) ctx_any_copy = true;
                    n_ctx += 1;
                } else {
                    const l_k = path_len;
                    const is_seq_k = isSequentialPrefix(path[0..l_k]);
                    var path_idx_k: Array = .{ .ctx = null };
                    defer cmm.freeArr(&path_idx_k);
                    if (!is_seq_k) {
                        path_idx_k = mlx.mlx_array_new_data(path.ptr, &[_]c_int{@intCast(l_k)}, 1, .int32);
                    }
                    const path_idx_opt_k: ?Array = if (path_idx_k.ctx != null) path_idx_k else null;
                    const dbeg = open_k.verify_cap.dflash2_batch_beg;
                    const st3_c = [_]c_int{ 1, 1, 1 };
                    for (0..n_caps_df2) |ci| {
                        const full_c = open_k.verify_cap.dflash2_caps[ci];
                        if (full_c.ctx == null) return error.MissingDflash2Capture;
                        if (dbeg >= 0) {
                            const fsh = mlx.getShape(full_c);
                            if (is_seq_k) {
                                const l_c: c_int = @intCast(l_k);
                                var cap_sl = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(cap_sl);
                                try mlx.check(mlx.mlx_slice(&cap_sl, full_c, &[_]c_int{ 0, dbeg, 0 }, 3, &[_]c_int{ 1, dbeg + l_c, fsh[2] }, 3, &st3_c, 3, m.s));
                                kept_caps_buf[n_ctx][ci] = cap_sl;
                            } else {
                                const dend = open_k.verify_cap.dflash2_batch_end;
                                var cap_sl = mlx.mlx_array_new();
                                defer _ = mlx.mlx_array_free(cap_sl);
                                try mlx.check(mlx.mlx_slice(&cap_sl, full_c, &[_]c_int{ 0, dbeg, 0 }, 3, &[_]c_int{ 1, dend, fsh[2] }, 3, &st3_c, 3, m.s));
                                kept_caps_buf[n_ctx][ci] = try gatherRowsAxisWithIdx(cap_sl, 1, path[0..l_k], path_idx_opt_k, m.s);
                            }
                        } else if (l_k == open_k.tree.len and is_seq_k) {
                            kept_caps_buf[n_ctx][ci] = try cmm.cloneArr(full_c);
                        } else {
                            kept_caps_buf[n_ctx][ci] = try gatherRowsAxisWithIdx(full_c, 1, path[0..l_k], path_idx_opt_k, m.s);
                        }
                    }
                    ctx_cap_slices[n_ctx] = kept_caps_buf[n_ctx][0..n_caps_df2];
                    ctx_ds[n_ctx] = ds_k;
                    ctx_slots[n_ctx] = trunk_slots[k];
                    ctx_p0s[n_ctx] = @intCast(p0s[k]);
                    if (open_k.used_copy_drafts) ctx_any_copy = true;
                    n_ctx += 1;
                }
            }
        }
        outs[k].round = .{
            .n = 1 + accepted,
            .accepted = accepted,
            .next_token = next_token,
            .rows = @intCast(orig_w[k]),
            .position = p0s[k] + 1 + accepted,
        };
        for (0..path_len) |pi| outs[k].round.tokens[pi] = open_k.tree.tokens[@intCast(path[pi])];
    }
    if (n_ctx > 0) {
        var used_df2_pool = false;
        if (can_fast_df2_taps and dflash2_mod.df2GroupKvPoolEnabled() and n_ctx >= 2) {
            used_df2_pool = try dflash2_mod.Dflash2State.appendContextBatchFromTapsPooled(
                &m.df2_kv_pool,
                ctx_ds[0..n_ctx],
                dw,
                shared_df2_taps[0..5],
                ctx_src_rows[0..ctx_src_n],
                ctx_write_ns[0..n_ctx],
                ctx_p0s[0..n_ctx],
                m.s,
            );
        } else {
            if (m.df2_kv_pool.active_count > 0) {
                for (0..n_ctx) |bi_ex| {
                    _ = try m.df2_kv_pool.exportSlotIfBound(ctx_ds[bi_ex], m.s);
                }
            }
            if (can_fast_df2_taps) {
                try dflash2_mod.Dflash2State.appendContextBatchFromTaps(
                    ctx_ds[0..n_ctx],
                    dw,
                    shared_df2_taps[0..5],
                    ctx_src_rows[0..ctx_src_n],
                    ctx_write_ns[0..n_ctx],
                    ctx_p0s[0..n_ctx],
                    m.s,
                );
            } else {
                try dflash2_mod.Dflash2State.appendContextBatch(
                    ctx_ds[0..n_ctx],
                    dw,
                    ctx_cap_slices[0..n_ctx],
                    ctx_p0s[0..n_ctx],
                    m.s,
                );
            }
        }
        const defer_mode = dflash2DeferCommitMode();
        if (used_df2_pool) {
            const sync_arrs = m.df2_kv_pool.syncArrays();
            if (defer_mode == 0 or defer_mode == 1 or ctx_any_copy or df2AsyncCtxEnabled()) {
                try eval_batch.appendSlice(m.allocator, sync_arrs);
            } else {
                const w_df = &ctx_slots[0].round_writes;
                for (sync_arrs) |sa| {
                    try w_df.put(m.allocator, sa, .next_verify);
                }
            }
        } else if (defer_mode == 0 or defer_mode == 1 or ctx_any_copy or df2AsyncCtxEnabled()) {
            for (0..n_ctx) |bi| {
                for (ctx_ds[bi].layers) |*lkv_df| {
                    if (lkv_df.k_buf.ctx != null) {
                        const kv_pair = [_]Array{ lkv_df.k_buf, lkv_df.v_buf };
                        try eval_batch.appendSlice(m.allocator, &kv_pair);
                    } else if (lkv_df.kv_buf.ctx != null) {
                        const kv_one = [_]Array{lkv_df.kv_buf};
                        try eval_batch.appendSlice(m.allocator, &kv_one);
                    }
                }
            }
        } else {
            for (0..n_ctx) |bi| {
                const w_df = &ctx_slots[bi].round_writes;
                for (ctx_ds[bi].layers) |*lkv_df| {
                    if (lkv_df.k_buf.ctx != null) {
                        try w_df.put(m.allocator, lkv_df.k_buf, .next_verify);
                        try w_df.put(m.allocator, lkv_df.v_buf, .next_verify);
                    } else if (lkv_df.kv_buf.ctx != null) {
                        try w_df.put(m.allocator, lkv_df.kv_buf, .next_verify);
                    }
                }
            }
        }
    }
    if (use_bat_cache_grp and !gdn_bat_committed) {
        try updateBatCacheFromGroupCommit(
            m,
            caches[0..n_lanes],
            base_cops,
            n_lanes,
            all_full_accept,
            all_root_accept,
            bat_fin_convs[0..n_lin],
            bat_fin_ssms[0..n_lin],
            bat_root_ssms[0..n_lin],
            bat_conv_ins[0..n_lin],
            &eval_batch,
            m.s,
        );
    }
    eval_batch.flush();
    if (planner_on and target_w <= group_planner.max_width) {
        const elapsed_ns = mtpProfNowNs() -| t0;
        const round_ms: f32 = @as(f32, @floatFromInt(elapsed_ns)) / 1e6;
        var acc_sum: u32 = 0;
        for (0..n_lanes) |k_acc| acc_sum += @intCast(lane_path_lens[k_acc]);
        const target_w_u8: u8 = @intCast(target_w);
        const first_seen_w = group_planner.markShapeSeenGlobal(n_lanes, target_w_u8);
        const did_repack = caps[0].verify_repacked or (m.df2_kv_pool.active_count != df2_pool_cnt_before);
        group_planner.recordGlobalRound(n_lanes, target_w_u8, round_ms, acc_sum, first_seen_w or did_repack);
    }
    if (prof_on) {
        const t_end = mtpProfNowNs();
        const d_ns = t_draft1 - t_draft0;
        const vb_ns = t_vbuild - t_draft1;
        const ve_ns = t_veval - t_vbuild;
        const c_ns = t_end - t_veval;
        const tot_ns = t_end - t0;
        const rd = g_group_prof_rounds[n_lanes].fetchAdd(1, .monotonic) + 1;
        const sd = g_group_prof_draft_ns[n_lanes].fetchAdd(d_ns, .monotonic) + d_ns;
        const svb = g_group_prof_vbuild_ns[n_lanes].fetchAdd(vb_ns, .monotonic) + vb_ns;
        const sve = g_group_prof_veval_ns[n_lanes].fetchAdd(ve_ns, .monotonic) + ve_ns;
        const sc = g_group_prof_commit_ns[n_lanes].fetchAdd(c_ns, .monotonic) + c_ns;
        const stot = g_group_prof_tot_ns[n_lanes].fetchAdd(tot_ns, .monotonic) + tot_ns;
        const smtot = g_group_prof_mtot[n_lanes].fetchAdd(m_tot_grp, .monotonic) + m_tot_grp;
        if (roundProfAll() or rd == 5 or rd % 20 == 0) {
            const rf: f64 = @floatFromInt(rd);
            const avg_vb = @as(f64, @floatFromInt(svb)) / (rf * 1e6);
            const avg_ve = @as(f64, @floatFromInt(sve)) / (rf * 1e6);
            log.info(
                "[HINT8_ROUND_PROF] lanes={d} w_rows={d} verify={d:.2} draft={d:.2} commit={d:.2} total={d:.2} build={d:.2} eval={d:.2} m_tot={d} avg_m={d:.1}\n",
                .{
                    n_lanes,
                    target_w,
                    avg_vb + avg_ve,
                    @as(f64, @floatFromInt(sd)) / (rf * 1e6),
                    @as(f64, @floatFromInt(sc)) / (rf * 1e6),
                    @as(f64, @floatFromInt(stot)) / (rf * 1e6),
                    avg_vb,
                    avg_ve,
                    m_tot_grp,
                    @as(f64, @floatFromInt(smtot)) / rf,
                },
            );
        }
    }
    return .ok;
}

pub fn draftVerifyGroup(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slots: []*model_mod.SlotState,
    mtp_slots: []*MtpSlotState,
    fs: []const abi.Forward,
    outs: []abi.ForwardOut,
) !void {
    const n_lanes = fs.len;
    if (n_lanes == 0 or n_lanes > max_group_lanes) return error.InvalidVerifyGroup;
    if (n_lanes == 1) {
        try draftVerify(m, mw, trunk_slots[0], mtp_slots[0], &fs[0], &outs[0]);
        return;
    }
    const base_cops = fs[0].cache_ops orelse return error.InvalidVerifyGroup;
    for (fs, mtp_slots) |*f, ms| {
        if (f.rows != 1 or f.tokens.len == 0 or f.cache_ops == null or f.cache_ops.? != base_cops or
            f.caches.len == 0 or f.positions.len == 0)
        {
            return error.InvalidVerifyGroup;
        }
        ms.clearOpenVerify();
    }

    const planner_on = group_planner.isAutoPlannerEnabled();
    const t0_grp: u64 = if (planner_on) mtpProfNowNs() else 0;
    const dw_opt: ?*const dflash2_mod.Dflash2Weights = if (m.dflash2) |*dw| dw else null;
    const min_auto_w = minAutoWidthForGroup(m, mtp_slots, fs);
    const target_w = groupBlockWidthWithMin(n_lanes, min_auto_w);
    if (target_w <= 1) {
        var any_persist_bound_w1 = false;
        for (trunk_slots) |ts_w1| {
            if (ts_w1.gdn_group_bound or ts_w1.ple_group_bound) {
                any_persist_bound_w1 = true;
                break;
            }
        }
        const w1_pre_active = m.gdn_scratch.hasActiveW1Persist();
        const w1_ep_before: u64 = m.gdn_scratch.w1PersistEpoch();
        var tok_buf: [max_group_lanes]u32 = undefined;
        var pos_buf: [max_group_lanes]u32 = undefined;
        var cache_buf: [max_group_lanes]abi.Handle = undefined;
        var slot_id_buf: [max_group_lanes]u32 = undefined;
        var all_have_slots = true;
        var mtp_opt_buf: [max_group_lanes]?*MtpSlotState = undefined;
        for (0..n_lanes) |k| {
            tok_buf[k] = fs[k].tokens.slice()[0];
            pos_buf[k] = fs[k].positions.slice()[0];
            cache_buf[k] = fs[k].caches.slice()[0];
            if (fs[k].slots.len > 0) {
                slot_id_buf[k] = fs[k].slots.slice()[0];
            } else {
                all_have_slots = false;
            }
            mtp_opt_buf[k] = mtp_slots[k];
        }
        var bf: abi.Forward = .{
            .mode = .decode,
            .rows = 1,
            .tokens = abi.Span(u32).of(tok_buf[0..n_lanes]),
            .positions = abi.Span(u32).of(pos_buf[0..n_lanes]),
            .caches = abi.Span(abi.Handle).of(cache_buf[0..n_lanes]),
            .slots = if (all_have_slots) abi.Span(u32).of(slot_id_buf[0..n_lanes]) else .{},
            .cache_ops = base_cops,
            .logits = .last_row,
            .want_hidden = false,
        };
        var bout: abi.ForwardOut = .{};
        clearLazyGdnCommitForModel(@intFromPtr(m));
        try model_mod.forwardBatched(m, trunk_slots, mtp_opt_buf[0..n_lanes], &bf, &bout);
        const logits_all: Array = .{ .ctx = bout.logits.ctx };
        defer _ = mlx.mlx_array_free(logits_all);
        const vocab_i = mlx.getShape(logits_all)[1];
        const st2_l = [_]c_int{ 1, 1 };

        var built_logits: [max_group_lanes]Array = @splat(.{ .ctx = null });
        errdefer for (0..n_lanes) |k| cmm.freeArr(&built_logits[k]);

        for (0..n_lanes) |k| {
            const kb: c_int = @intCast(k);
            var l2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(l2);
            try mlx.check(mlx.mlx_slice(&l2, logits_all, &[_]c_int{ kb, 0 }, 2, &[_]c_int{ kb + 1, vocab_i }, 2, &st2_l, 2, m.s));
            var lf32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(lf32);
            if (mlx.mlx_array_dtype(l2) == .float32) {
                try mlx.check(mlx.mlx_array_set(&lf32, l2));
            } else {
                try mlx.check(mlx.mlx_astype(&lf32, l2, .float32, m.s));
            }
            built_logits[k] = lf32;
        }
        const w1_ep_after: u64 = m.gdn_scratch.w1PersistEpoch();
        const did_repack_w1 = any_persist_bound_w1 or
            (!w1_pre_active and m.gdn_scratch.hasActiveW1Persist()) or
            (w1_ep_after != w1_ep_before);
        for (0..n_lanes) |k| {
            var empty_cap: VerifyCapture = undefined;
            try empty_cap.initInPlace(0, 0);
            const t1_slice = [_]u32{tok_buf[k]};
            mtp_slots[k].open_verify = OpenRound{
                .p0 = pos_buf[k],
                .tree = TreeSpec.initLinear(&t1_slice),
                .verify_stream = .{ .ctx = null },
                .verify_cap = empty_cap,
                .cache = cache_buf[k],
                .cache_ops = base_cops,
                .already_committed = true,
                .orig_tree_len = 1,
                .group_t0_ns = t0_grp,
                .group_target_w = 1,
                .group_repacked = did_repack_w1,
            };
            outs[k].logits = .{ .ctx = built_logits[k].ctx };
            built_logits[k] = .{ .ctx = null };
            outs[k].round = .{
                .n = 1,
                .rows = 1,
                .position = pos_buf[k],
            };
            outs[k].round.tokens[0] = tok_buf[k];
        }
        return;
    }
    const prev_ms_grp_ver = cmm.setMultiStreamGroup(true);
    defer _ = cmm.setMultiStreamGroup(prev_ms_grp_ver);

    var n_lin: usize = 0;
    var n_full: usize = 0;
    for (m.layers) |l| {
        switch (l.attn) {
            .linear => n_lin += 1,
            .full => n_full += 1,
        }
    }

    var ds_ptrs: [max_group_lanes]*const dflash2_mod.Dflash2State = undefined;
    var ds_anchors: [max_group_lanes]u32 = undefined;
    var ds_sms: [max_group_lanes]?Array = @splat(null);
    var ds_lane_idx: [max_group_lanes]usize = undefined;
    var ds_temps: [max_group_lanes]f32 = @splat(0);
    var ds_seeds: [max_group_lanes]u64 = @splat(0);
    var ds_sampled: [max_group_lanes]bool = @splat(false);
    var ds_caps: [max_group_lanes]usize = @splat(0);
    var n_draft: usize = 0;

    var p0s: [max_group_lanes]u64 = undefined;
    var offsets: [max_group_lanes]c_int = undefined;
    var caches: [max_group_lanes]abi.Handle = undefined;
    var sms: [max_group_lanes]abi.Array = undefined;
    const trees = try m.allocator.alloc(TreeSpec, n_lanes);
    defer m.allocator.free(trees);
    var used_copy: [max_group_lanes]bool = @splat(false);
    const caps = try m.allocator.alloc(VerifyCapture, n_lanes);
    var cap_inited: [max_group_lanes]bool = @splat(false);
    var logits_arr: [max_group_lanes]Array = @splat(.{ .ctx = null });
    var draft_probs_arr: [max_group_lanes]Array = @splat(.{ .ctx = null });
    var streams: [max_group_lanes]Array = @splat(.{ .ctx = null });
    var dummy_argmax: Array = .{ .ctx = null };
    defer {
        for (0..n_lanes) |k| {
            if (cap_inited[k]) caps[k].deinit();
            cmm.freeArr(&logits_arr[k]);
            cmm.freeArr(&draft_probs_arr[k]);
            cmm.freeArr(&streams[k]);
        }
        m.allocator.free(caps);
        cmm.freeArr(&dummy_argmax);
    }

    const max_copy_d: usize = groupMaxCopyW(target_w) -| 1;
    const max_drafts_grp: usize = if (dw_opt) |dw| @min(dflash2_mod.maxDraftTokens(dw.draftCount()), target_w -| 1) else 0;
    const max_sampled_grp: usize = dflash2_mod.df2CardMaxDraft(max_drafts_grp);

    for (0..n_lanes) |k| {
        const f = &fs[k];
        p0s[k] = f.positions.slice()[0];
        offsets[k] = @intCast(p0s[k]);
        caches[k] = f.caches.slice()[0];
        sms[k] = f.suppress_mask;
        try caps[k].initInPlace(n_lin, n_full);
        cap_inited[k] = true;

        const t1_tok = f.tokens.slice()[0];
        draft_overlap.drop(&mtp_slots[k].pre_draft);
        const copy_drafts: []const u32 = if (f.size >= @offsetOf(abi.Forward, "draft_ids") + @sizeOf(abi.Span(u32)))
            f.draft_ids.slice()
        else
            &.{};
        if (copy_drafts.len > 0 and f.accept_cap > 0) {
            const stops = stopTokensOf(f);
            const kd: usize = @min(@min(copy_drafts.len, @as(usize, f.accept_cap)), @min(max_copy_d, max_tree_nodes - 1));
            var round_toks: [max_tree_nodes]u32 = undefined;
            round_toks[0] = t1_tok;
            var produced_n: usize = 0;
            for (copy_drafts[0..kd]) |tok| {
                round_toks[1 + produced_n] = tok;
                produced_n += 1;
                if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
            }
            trees[k] = TreeSpec.initLinear(round_toks[0 .. 1 + produced_n]);
            used_copy[k] = true;
        } else if (dw_opt) |dw| {
            const ds = try mtp_slots[k].ensureDflash2(m.allocator, dw);
            const is_samp = dflash2_mod.sampleDraftEnabled() and
                f.size >= @offsetOf(abi.Forward, "draft_seed") + @sizeOf(u64) and
                f.draft_temperature > 0.0 and std.math.isFinite(f.draft_temperature);
            const cap_k: usize = @min(@as(usize, f.accept_cap), if (is_samp) max_sampled_grp else max_drafts_grp);
            if (cap_k > 0 and ds.absLen() == p0s[k]) {
                ds_ptrs[n_draft] = ds;
                ds_anchors[n_draft] = t1_tok;
                ds_sms[n_draft] = if (f.suppress_mask.ctx != null) .{ .ctx = f.suppress_mask.ctx } else null;
                ds_lane_idx[n_draft] = k;
                ds_sampled[n_draft] = is_samp;
                ds_temps[n_draft] = f.draft_temperature;
                ds_seeds[n_draft] = if (is_samp) f.draft_seed else 0;
                ds_caps[n_draft] = cap_k;
                n_draft += 1;
            }
            trees[k] = TreeSpec.initLinear(&[_]u32{t1_tok});
        } else {
            trees[k] = TreeSpec.initLinear(&[_]u32{t1_tok});
        }
    }

    const df2_pool_cnt_before: usize = m.df2_kv_pool.active_count;
    if (n_draft > 0) {
        const dw = dw_opt.?;
        const df_toks = try m.allocator.alloc([dflash2_mod.max_block_size]u32, n_draft);
        defer m.allocator.free(df_toks);
        @memset(df_toks, @splat(0));
        var df_lens: [max_group_lanes]usize = @splat(0);
        var df_probs: [max_group_lanes]Array = @splat(.{ .ctx = null });
        defer for (0..n_draft) |di| cmm.freeArr(&df_probs[di]);
        const q2_opt: ?*const tnx.hint8_decode.Q2G64Weight = if (m.draft_lm_head_q2) |*q2| q2 else null;

        var n_samp: usize = 0;
        for (0..n_draft) |di| {
            if (ds_sampled[di]) n_samp += 1;
        }

        if (m.df2_kv_pool.active_count > 0) {
            // draftFinishGroup currently commits DFlash2 KV per-lane; export any pool-bound lanes once here
            // rather than thrash-importing in draftVerifyGroup and thrash-exporting in draftFinishGroup.
            for (0..n_draft) |di_ex| {
                if (mtp_slots[ds_lane_idx[di_ex]].dflash2_state) |*ds_ex| {
                    _ = try m.df2_kv_pool.exportSlotIfBound(ds_ex, m.s);
                }
            }
        }

        if (n_samp == n_draft) {
            try dflash2_mod.Dflash2State.draftBlockBatchSampledSeeds(
                ds_ptrs[0..n_draft],
                dw,
                ds_anchors[0..n_draft],
                m.embed_w,
                &m.lm_head,
                q2_opt,
                ds_sms[0..n_draft],
                ds_temps[0..n_draft],
                ds_seeds[0..n_draft],
                max_sampled_grp,
                df_toks[0..n_draft],
                df_lens[0..n_draft],
                df_probs[0..n_draft],
            );
        } else if (n_samp == 0) {
            try dflash2_mod.Dflash2State.draftBlockBatch(
                ds_ptrs[0..n_draft],
                dw,
                ds_anchors[0..n_draft],
                m.embed_w,
                &m.lm_head,
                q2_opt,
                ds_sms[0..n_draft],
                max_drafts_grp,
                df_toks[0..n_draft],
                df_lens[0..n_draft],
            );
        } else {
            const MixedScratch = struct {
                gr_ptrs: [max_group_lanes]*const dflash2_mod.Dflash2State = undefined,
                gr_anchors: [max_group_lanes]u32 = undefined,
                gr_sms: [max_group_lanes]?Array = @splat(null),
                gr_map: [max_group_lanes]usize = undefined,
                gr_toks: [max_group_lanes][dflash2_mod.max_block_size]u32 = @splat(@splat(0)),
                gr_lens: [max_group_lanes]usize = @splat(0),
                sp_ptrs: [max_group_lanes]*const dflash2_mod.Dflash2State = undefined,
                sp_anchors: [max_group_lanes]u32 = undefined,
                sp_sms: [max_group_lanes]?Array = @splat(null),
                sp_temps: [max_group_lanes]f32 = @splat(0),
                sp_seeds: [max_group_lanes]u64 = @splat(0),
                sp_map: [max_group_lanes]usize = undefined,
                sp_toks: [max_group_lanes][dflash2_mod.max_block_size]u32 = @splat(@splat(0)),
                sp_lens: [max_group_lanes]usize = @splat(0),
                sp_probs: [max_group_lanes]Array = @splat(.{ .ctx = null }),
            };
            const ms_buf = try m.allocator.create(MixedScratch);
            defer m.allocator.destroy(ms_buf);
            ms_buf.* = .{};
            defer for (0..n_draft) |si| cmm.freeArr(&ms_buf.sp_probs[si]);
            var n_gr: usize = 0;
            var n_sp: usize = 0;

            for (0..n_draft) |di| {
                if (ds_sampled[di]) {
                    ms_buf.sp_ptrs[n_sp] = ds_ptrs[di];
                    ms_buf.sp_anchors[n_sp] = ds_anchors[di];
                    ms_buf.sp_sms[n_sp] = ds_sms[di];
                    ms_buf.sp_temps[n_sp] = ds_temps[di];
                    ms_buf.sp_seeds[n_sp] = ds_seeds[di];
                    ms_buf.sp_map[n_sp] = di;
                    n_sp += 1;
                } else {
                    ms_buf.gr_ptrs[n_gr] = ds_ptrs[di];
                    ms_buf.gr_anchors[n_gr] = ds_anchors[di];
                    ms_buf.gr_sms[n_gr] = ds_sms[di];
                    ms_buf.gr_map[n_gr] = di;
                    n_gr += 1;
                }
            }
            if (n_gr > 0) {
                try dflash2_mod.Dflash2State.draftBlockBatch(
                    ms_buf.gr_ptrs[0..n_gr],
                    dw,
                    ms_buf.gr_anchors[0..n_gr],
                    m.embed_w,
                    &m.lm_head,
                    q2_opt,
                    ms_buf.gr_sms[0..n_gr],
                    max_drafts_grp,
                    ms_buf.gr_toks[0..n_gr],
                    ms_buf.gr_lens[0..n_gr],
                );
                for (0..n_gr) |gi| {
                    const orig = ms_buf.gr_map[gi];
                    df_lens[orig] = ms_buf.gr_lens[gi];
                    @memcpy(df_toks[orig][0..ms_buf.gr_lens[gi]], ms_buf.gr_toks[gi][0..ms_buf.gr_lens[gi]]);
                }
            }
            if (n_sp > 0) {
                try dflash2_mod.Dflash2State.draftBlockBatchSampledSeeds(
                    ms_buf.sp_ptrs[0..n_sp],
                    dw,
                    ms_buf.sp_anchors[0..n_sp],
                    m.embed_w,
                    &m.lm_head,
                    q2_opt,
                    ms_buf.sp_sms[0..n_sp],
                    ms_buf.sp_temps[0..n_sp],
                    ms_buf.sp_seeds[0..n_sp],
                    max_sampled_grp,
                    ms_buf.sp_toks[0..n_sp],
                    ms_buf.sp_lens[0..n_sp],
                    ms_buf.sp_probs[0..n_sp],
                );
                for (0..n_sp) |si| {
                    const orig = ms_buf.sp_map[si];
                    df_lens[orig] = ms_buf.sp_lens[si];
                    @memcpy(df_toks[orig][0..ms_buf.sp_lens[si]], ms_buf.sp_toks[si][0..ms_buf.sp_lens[si]]);
                    df_probs[orig] = ms_buf.sp_probs[si];
                    ms_buf.sp_probs[si] = .{ .ctx = null };
                }
            }
        }

        for (0..n_draft) |di| {
            const k = ds_lane_idx[di];
            const f = &fs[k];
            const stops = stopTokensOf(f);
            const kd: usize = @min(@min(@as(usize, f.accept_cap), df_lens[di]), max_tree_nodes - 1);
            var round_toks: [max_tree_nodes]u32 = undefined;
            round_toks[0] = f.tokens.slice()[0];
            var produced_n: usize = 0;
            for (0..kd) |tj| {
                const tok = df_toks[di][tj];
                round_toks[1 + tj] = tok;
                produced_n += 1;
                if (std.mem.indexOfScalar(u32, stops, tok) != null) break;
            }
            trees[k] = TreeSpec.initLinear(round_toks[0 .. 1 + produced_n]);
            if (df_probs[di].ctx != null and produced_n > 0) {
                if (produced_n < df_lens[di]) {
                    const psh = mlx.getShape(df_probs[di]);
                    var sl_dp = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(sl_dp);
                    try mlx.check(mlx.mlx_slice(&sl_dp, df_probs[di], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(produced_n), psh[1] }, 2, &[_]c_int{ 1, 1 }, 2, m.s));
                    draft_probs_arr[k] = sl_dp;
                } else {
                    draft_probs_arr[k] = df_probs[di];
                    df_probs[di] = .{ .ctx = null };
                }
            }
        }
    }

    var orig_w: [max_group_lanes]usize = @splat(1);
    _ = rightPadRaggedTrees(trees[0..n_lanes], orig_w[0..n_lanes]);

    try trunkVerifyForwardGroup(
        m,
        trunk_slots,
        base_cops,
        caches[0..n_lanes],
        trees[0..n_lanes],
        offsets[0..n_lanes],
        false,
        sms[0..n_lanes],
        caps[0..n_lanes],
        logits_arr[0..n_lanes],
        &dummy_argmax,
        streams[0 .. if (dw_opt != null) 0 else n_lanes],
    );

    for (0..n_lanes) |k| {
        const ow_u: usize = orig_w[k];
        const ow: u32 = @intCast(ow_u);
        if (ow_u < trees[k].len) {
            const lsh = mlx.getShape(logits_arr[k]);
            var l_trim = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(l_trim);
            try mlx.check(mlx.mlx_slice(&l_trim, logits_arr[k], &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(ow_u), lsh[1] }, 2, &[_]c_int{ 1, 1 }, 2, m.s));
            cmm.freeArr(&logits_arr[k]);
            logits_arr[k] = l_trim;
            if (streams[k].ctx != null) {
                const ssh = mlx.getShape(streams[k]);
                var s_trim = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(s_trim);
                try mlx.check(mlx.mlx_slice(&s_trim, streams[k], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ ssh[0], @intCast(ow_u), ssh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, m.s));
                cmm.freeArr(&streams[k]);
                streams[k] = s_trim;
            }
        }
        const grp_w_u8: u8 = if (target_w <= group_planner.max_width) @intCast(target_w) else 0;
        const grp_repacked = caps[k].verify_repacked or (m.df2_kv_pool.active_count != df2_pool_cnt_before);
        const open_k = OpenRound{
            .p0 = p0s[k],
            .tree = trees[k],
            .verify_stream = streams[k],
            .verify_cap = caps[k],
            .cache = caches[k],
            .cache_ops = base_cops,
            .used_copy_drafts = used_copy[k],
            .orig_tree_len = ow_u,
            .group_t0_ns = t0_grp,
            .group_target_w = grp_w_u8,
            .group_repacked = grp_repacked,
        };
        streams[k] = .{ .ctx = null };
        cap_inited[k] = false;
        mtp_slots[k].open_verify = open_k;

        outs[k].logits = .{ .ctx = logits_arr[k].ctx };
        logits_arr[k] = .{ .ctx = null };
        if (draft_probs_arr[k].ctx != null and outs[k].size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array)) {
            outs[k].draft_probs = .{ .ctx = draft_probs_arr[k].ctx };
            draft_probs_arr[k] = .{ .ctx = null };
        }
        outs[k].round = .{
            .n = ow,
            .rows = ow,
            .position = p0s[k],
        };
        @memcpy(outs[k].round.tokens[0..ow], trees[k].tokens[0..ow]);
    }
}

const LazyGdnLayerEntry = struct {
    layer_u32: u32 = 0,
    valid: bool = false,
    prev_ssm_in: Array = .{ .ctx = null },
    prev_pk: Array = .{ .ctx = null },
    prev_pv: Array = .{ .ctx = null },
    prev_pg: Array = .{ .ctx = null },
    prev_conv_in: Array = .{ .ctx = null },
    conv_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null),
    ssm_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null),

    fn clearFree(self: *LazyGdnLayerEntry) void {
        cmm.freeArr(&self.prev_ssm_in);
        cmm.freeArr(&self.prev_pk);
        cmm.freeArr(&self.prev_pv);
        cmm.freeArr(&self.prev_pg);
        cmm.freeArr(&self.prev_conv_in);
        self.* = .{};
    }
};

const LazyGdnLayerHit = struct {
    prev_ssm_in: Array = .{ .ctx = null },
    prev_pk: Array = .{ .ctx = null },
    prev_pv: Array = .{ .ctx = null },
    prev_pg: Array = .{ .ctx = null },
    prev_conv_in: Array = .{ .ctx = null },
    prev_path_lens: Array = .{ .ctx = null },

    fn deinit(self: *LazyGdnLayerHit) void {
        cmm.freeArr(&self.prev_ssm_in);
        cmm.freeArr(&self.prev_pk);
        cmm.freeArr(&self.prev_pv);
        cmm.freeArr(&self.prev_pg);
        cmm.freeArr(&self.prev_conv_in);
        cmm.freeArr(&self.prev_path_lens);
    }
};

const LazyGdnLayerArray = [max_verify_lin]LazyGdnLayerEntry;

const LazyGdnCommitState = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    active: bool = false,
    model_ptr: usize = 0,
    bat_epoch: u64 = 0,
    n_lanes: usize = 0,
    n_lin: usize = 0,
    slot_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0),
    mtp_slot_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0),
    prev_path_lens: Array = .{ .ctx = null },
    layers: ?*LazyGdnLayerArray = null, // heap-allocated via std.heap.c_allocator
};

const DetachedLazyGdnState = struct {
    pl: Array = .{ .ctx = null },
    layers: ?*LazyGdnLayerArray = null,
    n_lin: usize = 0,
};

var g_lazy_gdn_state: LazyGdnCommitState = .{};
var g_lazy_gdn_active: std.atomic.Value(bool) = .init(false);

fn detachLazyGdnStateLocked() DetachedLazyGdnState {
    const out: DetachedLazyGdnState = .{
        .pl = g_lazy_gdn_state.prev_path_lens,
        .layers = g_lazy_gdn_state.layers,
        .n_lin = g_lazy_gdn_state.n_lin,
    };
    g_lazy_gdn_state.prev_path_lens = .{ .ctx = null };
    g_lazy_gdn_state.layers = null;
    g_lazy_gdn_state.active = false;
    g_lazy_gdn_state.model_ptr = 0;
    g_lazy_gdn_state.bat_epoch = 0;
    g_lazy_gdn_state.n_lanes = 0;
    g_lazy_gdn_state.n_lin = 0;
    g_lazy_gdn_state.slot_ptrs = @splat(0);
    g_lazy_gdn_state.mtp_slot_ptrs = @splat(0);
    g_lazy_gdn_active.store(false, .release);
    return out;
}

fn freeDetachedLazyGdnState(detached: *DetachedLazyGdnState) void {
    cmm.freeArr(&detached.pl);
    if (detached.layers) |layers_ptr| {
        for (0..detached.n_lin) |li_f| layers_ptr[li_f].clearFree();
        std.heap.c_allocator.destroy(layers_ptr);
        detached.layers = null;
    }
    detached.n_lin = 0;
}

pub fn clearLazyGdnCommitForModel(model_ptr: usize) void {
    if (!g_lazy_gdn_active.load(.acquire)) return;
    var detached: DetachedLazyGdnState = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_lazy_gdn_state.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_gdn_state.mu);
        if (g_lazy_gdn_state.active and g_lazy_gdn_state.model_ptr == model_ptr) {
            detached = detachLazyGdnStateLocked();
        }
    }
    freeDetachedLazyGdnState(&detached);
}

fn clearLazyGdnCommitForMtpSlot(slot_ptr: usize) void {
    if (!g_lazy_gdn_active.load(.acquire)) return;
    var detached: DetachedLazyGdnState = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_lazy_gdn_state.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_gdn_state.mu);
        if (g_lazy_gdn_state.active) {
            var matched = false;
            for (0..g_lazy_gdn_state.n_lanes) |lk| {
                if (g_lazy_gdn_state.mtp_slot_ptrs[lk] == slot_ptr) {
                    matched = true;
                    break;
                }
            }
            if (matched) {
                detached = detachLazyGdnStateLocked();
            }
        }
    }
    freeDetachedLazyGdnState(&detached);
}

fn tryTakeLazyGdnLayer(
    model_ptr: usize,
    bat_epoch: u64,
    n_lanes: usize,
    gi: usize,
    layer_u32: u32,
    conv_ins: []const Array,
    ssm_ins: []const Array,
    trunk_slots: []const *model_mod.SlotState,
) !?LazyGdnLayerHit {
    if (!g_lazy_gdn_active.load(.acquire)) return null;
    var detached: DetachedLazyGdnState = .{};
    var hit_out: ?LazyGdnLayerHit = null;
    errdefer if (hit_out) |*ho| ho.deinit();
    {
        _ = std.c.pthread_mutex_lock(&g_lazy_gdn_state.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_gdn_state.mu);
        if (g_lazy_gdn_state.active and g_lazy_gdn_state.model_ptr == model_ptr) {
            const layers_opt = g_lazy_gdn_state.layers;
            var ok = layers_opt != null and
                g_lazy_gdn_state.bat_epoch == bat_epoch and
                g_lazy_gdn_state.n_lanes == n_lanes and
                gi < g_lazy_gdn_state.n_lin and
                g_lazy_gdn_state.prev_path_lens.ctx != null and
                layers_opt.?[gi].valid and
                layers_opt.?[gi].layer_u32 == layer_u32;
            if (ok) {
                const ent = &layers_opt.?[gi];
                for (0..n_lanes) |lk| {
                    if (@intFromPtr(trunk_slots[lk]) != g_lazy_gdn_state.slot_ptrs[lk] or
                        conv_ins[lk].ctx == null or conv_ins[lk].ctx != ent.conv_ctxs[lk] or
                        ssm_ins[lk].ctx == null or ssm_ins[lk].ctx != ent.ssm_ctxs[lk])
                    {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                const ent = &layers_opt.?[gi];
                var h_val: LazyGdnLayerHit = .{};
                errdefer h_val.deinit();
                h_val.prev_ssm_in = try cmm.cloneArr(ent.prev_ssm_in);
                h_val.prev_pk = try cmm.cloneArr(ent.prev_pk);
                h_val.prev_pv = try cmm.cloneArr(ent.prev_pv);
                h_val.prev_pg = try cmm.cloneArr(ent.prev_pg);
                h_val.prev_conv_in = try cmm.cloneArr(ent.prev_conv_in);
                h_val.prev_path_lens = try cmm.cloneArr(g_lazy_gdn_state.prev_path_lens);
                hit_out = h_val;
            } else {
                detached = detachLazyGdnStateLocked();
            }
        }
    }
    freeDetachedLazyGdnState(&detached);
    return hit_out;
}

fn publishLazyGdnCommit(
    model_ptr: usize,
    bat_epoch: u64,
    n_lanes: usize,
    n_lin: usize,
    slot_ptrs: *const [gdn.max_bat_cache_batch]usize,
    mtp_slot_ptrs: *const [gdn.max_bat_cache_batch]usize,
    path_lens_arr: *Array,
    staged_ptr: *?*LazyGdnLayerArray,
) void {
    var detached: DetachedLazyGdnState = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_lazy_gdn_state.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_gdn_state.mu);
        if (g_lazy_gdn_state.active) {
            detached = detachLazyGdnStateLocked();
        }
        if (staged_ptr.*) |layers_ptr| {
            g_lazy_gdn_state.model_ptr = model_ptr;
            g_lazy_gdn_state.bat_epoch = bat_epoch;
            g_lazy_gdn_state.n_lanes = n_lanes;
            g_lazy_gdn_state.n_lin = n_lin;
            g_lazy_gdn_state.slot_ptrs = slot_ptrs.*;
            g_lazy_gdn_state.mtp_slot_ptrs = mtp_slot_ptrs.*;
            g_lazy_gdn_state.prev_path_lens = path_lens_arr.*;
            path_lens_arr.* = .{ .ctx = null };
            g_lazy_gdn_state.layers = layers_ptr;
            staged_ptr.* = null;
            g_lazy_gdn_state.active = true;
            g_lazy_gdn_active.store(true, .release);
        }
    }
    freeDetachedLazyGdnState(&detached);
}

// ── Persistent Tombstoned Batched GDN & PLE Groups (Wave 12B) ──

var g_persist_gen_src: std.atomic.Value(u64) = .init(1);

const PersistGdnLayer = struct {
    layer_u32: u32 = 0,
    valid: bool = false,
    ssm_state: Array = .{ .ctx = null }, // [cap, HV, DV, DK]
    pk: Array = .{ .ctx = null }, // [cap, prev_tl, HK, DK]
    pv: Array = .{ .ctx = null }, // [cap, prev_tl, HV, DV]
    pg: Array = .{ .ctx = null }, // [cap, prev_tl, HV, 2]
    conv_in: Array = .{ .ctx = null }, // [cap, 3 + prev_tl, C]

    fn clearFree(self: *PersistGdnLayer) void {
        cmm.freeArr(&self.ssm_state);
        cmm.freeArr(&self.pk);
        cmm.freeArr(&self.pv);
        cmm.freeArr(&self.pg);
        cmm.freeArr(&self.conv_in);
        self.* = .{};
    }
};

const PersistGdnLayerArray = [max_verify_lin]PersistGdnLayer;

const PersistentGroupGdnState = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    active: bool = false,
    model_ptr: usize = 0,
    gen: u64 = 0,
    cap: usize = 0,
    n_live: usize = 0,
    n_lin: usize = 0,
    hk: c_int = 0,
    hv: c_int = 0,
    dk: c_int = 0,
    dv: c_int = 0,
    stream: Stream = .{ .ctx = null },
    gdn_scratch: ?*gdn.GdnScratch = null,
    alive: [max_group_lanes]bool = @splat(false),
    slots: [max_group_lanes]?*model_mod.SlotState = @splat(null),
    caches: [max_group_lanes]abi.Handle = @splat(null),
    cache_ops: ?*const abi.CacheOps = null,
    prev_path_lens_host: [max_group_lanes]i32 = @splat(0),
    prev_path_lens_arr: Array = .{ .ctx = null }, // [cap] i32
    layers: ?*PersistGdnLayerArray = null,
};

const DetachedPersistGdn = struct {
    pl: Array = .{ .ctx = null },
    layers: ?*PersistGdnLayerArray = null,
    n_lin: usize = 0,
    cap: usize = 0,
    n_live: usize = 0,
    hk: c_int = 0,
    hv: c_int = 0,
    dk: c_int = 0,
    dv: c_int = 0,
    stream: Stream = .{ .ctx = null },
    gdn_scratch: ?*gdn.GdnScratch = null,
    live_rows: [max_group_lanes]i32 = @splat(0),
    live_slots: [max_group_lanes]?*model_mod.SlotState = @splat(null),
    live_caches: [max_group_lanes]abi.Handle = @splat(null),
    cache_ops: ?*const abi.CacheOps = null,
};

var g_persist_gdn: PersistentGroupGdnState = .{};
var g_persist_gdn_active: std.atomic.Value(bool) = .init(false);

const PersistentGroupPleState = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    active: bool = false,
    model_ptr: usize = 0,
    gen: u64 = 0,
    cap: usize = 0,
    n_live: usize = 0,
    stream: Stream = .{ .ctx = null },
    alive: [max_group_lanes]bool = @splat(false),
    slots: [max_group_lanes]?*model_mod.SlotState = @splat(null),
    conv_state: Array = .{ .ctx = null }, // [cap, state_len, ch] bf16
};

const DetachedPersistPle = struct {
    conv_state: Array = .{ .ctx = null },
    stream: Stream = .{ .ctx = null },
    n_live: usize = 0,
    live_rows: [max_group_lanes]i32 = @splat(0),
    live_slots: [max_group_lanes]?*model_mod.SlotState = @splat(null),
};

var g_persist_ple: PersistentGroupPleState = .{};
var g_persist_ple_active: std.atomic.Value(bool) = .init(false);

fn detachPersistGdnLocked(clear_slot_flags: bool) DetachedPersistGdn {
    var out: DetachedPersistGdn = .{
        .pl = g_persist_gdn.prev_path_lens_arr,
        .layers = g_persist_gdn.layers,
        .n_lin = g_persist_gdn.n_lin,
        .cap = g_persist_gdn.cap,
        .hk = g_persist_gdn.hk,
        .hv = g_persist_gdn.hv,
        .dk = g_persist_gdn.dk,
        .dv = g_persist_gdn.dv,
        .stream = g_persist_gdn.stream,
        .gdn_scratch = g_persist_gdn.gdn_scratch,
        .cache_ops = g_persist_gdn.cache_ops,
    };
    var nl: usize = 0;
    for (0..g_persist_gdn.cap) |sr| {
        if (g_persist_gdn.alive[sr]) {
            out.live_rows[nl] = @intCast(sr);
            out.live_slots[nl] = g_persist_gdn.slots[sr];
            out.live_caches[nl] = g_persist_gdn.caches[sr];
            nl += 1;
        }
        if (clear_slot_flags) {
            if (g_persist_gdn.slots[sr]) |sl| {
                if (sl.gdn_group_bound and sl.gdn_group_gen == g_persist_gdn.gen) {
                    sl.gdn_group_bound = false;
                    sl.gdn_group_row = 0;
                    sl.gdn_group_gen = 0;
                }
            }
        }
    }
    out.n_live = nl;
    g_persist_gdn.prev_path_lens_arr = .{ .ctx = null };
    g_persist_gdn.layers = null;
    g_persist_gdn.active = false;
    g_persist_gdn.model_ptr = 0;
    g_persist_gdn.gen = 0;
    g_persist_gdn.cap = 0;
    g_persist_gdn.n_live = 0;
    g_persist_gdn.n_lin = 0;
    g_persist_gdn.hk = 0;
    g_persist_gdn.hv = 0;
    g_persist_gdn.dk = 0;
    g_persist_gdn.dv = 0;
    g_persist_gdn.stream = .{ .ctx = null };
    g_persist_gdn.gdn_scratch = null;
    g_persist_gdn.alive = @splat(false);
    g_persist_gdn.slots = @splat(null);
    g_persist_gdn.caches = @splat(null);
    g_persist_gdn.cache_ops = null;
    g_persist_gdn.prev_path_lens_host = @splat(0);
    g_persist_gdn_active.store(false, .release);
    return out;
}

fn freeDetachedPersistGdn(det: *DetachedPersistGdn) void {
    cmm.freeArr(&det.pl);
    if (det.layers) |lp| {
        for (0..det.n_lin) |gi| lp[gi].clearFree();
        std.heap.c_allocator.destroy(lp);
        det.layers = null;
    }
    det.n_lin = 0;
    det.n_live = 0;
}

fn detachPersistPleLocked(clear_slot_flags: bool) DetachedPersistPle {
    var out: DetachedPersistPle = .{
        .conv_state = g_persist_ple.conv_state,
        .stream = g_persist_ple.stream,
    };
    var nl: usize = 0;
    for (0..g_persist_ple.cap) |sr| {
        if (g_persist_ple.alive[sr]) {
            out.live_rows[nl] = @intCast(sr);
            out.live_slots[nl] = g_persist_ple.slots[sr];
            nl += 1;
        }
        if (clear_slot_flags) {
            if (g_persist_ple.slots[sr]) |sl| {
                if (sl.ple_group_bound and sl.ple_group_gen == g_persist_ple.gen) {
                    sl.ple_group_bound = false;
                    sl.ple_group_row = 0;
                    sl.ple_group_gen = 0;
                }
            }
        }
    }
    out.n_live = nl;
    g_persist_ple.conv_state = .{ .ctx = null };
    g_persist_ple.stream = .{ .ctx = null };
    g_persist_ple.active = false;
    g_persist_ple.model_ptr = 0;
    g_persist_ple.gen = 0;
    g_persist_ple.cap = 0;
    g_persist_ple.n_live = 0;
    g_persist_ple.alive = @splat(false);
    g_persist_ple.slots = @splat(null);
    g_persist_ple_active.store(false, .release);
    return out;
}

fn freeDetachedPersistPle(det: *DetachedPersistPle) void {
    cmm.freeArr(&det.conv_state);
    det.n_live = 0;
}

fn tombstoneSlotGdnBinding(slot: *model_mod.SlotState) void {
    if (!slot.gdn_group_bound) return;
    if (g_persist_gdn_active.load(.acquire)) {
        var det: DetachedPersistGdn = .{};
        {
            _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
            const sr: usize = slot.gdn_group_row;
            if (g_persist_gdn.active and g_persist_gdn.gen == slot.gdn_group_gen and
                sr < g_persist_gdn.cap and g_persist_gdn.alive[sr] and g_persist_gdn.slots[sr] == slot)
            {
                g_persist_gdn.alive[sr] = false;
                g_persist_gdn.slots[sr] = null;
                g_persist_gdn.caches[sr] = null;
                g_persist_gdn.prev_path_lens_host[sr] = 0;
                if (g_persist_gdn.n_live > 0) g_persist_gdn.n_live -= 1;
                if (g_persist_gdn.n_live == 0) {
                    det = detachPersistGdnLocked(false);
                }
            }
        }
        freeDetachedPersistGdn(&det);
    }
    slot.gdn_group_bound = false;
    slot.gdn_group_row = 0;
    slot.gdn_group_gen = 0;
}

fn tombstonePersistGdnRow(gen: u64, sr: usize) void {
    if (gen == 0 or !g_persist_gdn_active.load(.acquire)) return;
    var det: DetachedPersistGdn = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
        if (g_persist_gdn.active and g_persist_gdn.gen == gen and sr < g_persist_gdn.cap and g_persist_gdn.alive[sr]) {
            if (g_persist_gdn.slots[sr]) |sl| {
                if (sl.gdn_group_bound and sl.gdn_group_gen == gen) {
                    sl.gdn_group_bound = false;
                    sl.gdn_group_row = 0;
                    sl.gdn_group_gen = 0;
                }
            }
            g_persist_gdn.alive[sr] = false;
            g_persist_gdn.slots[sr] = null;
            g_persist_gdn.caches[sr] = null;
            g_persist_gdn.prev_path_lens_host[sr] = 0;
            if (g_persist_gdn.n_live > 0) g_persist_gdn.n_live -= 1;
            if (g_persist_gdn.n_live == 0) {
                det = detachPersistGdnLocked(false);
            }
        }
    }
    freeDetachedPersistGdn(&det);
}

fn tombstoneSlotPleBinding(slot: *model_mod.SlotState) void {
    if (!slot.ple_group_bound) return;
    if (g_persist_ple_active.load(.acquire)) {
        var det_p: DetachedPersistPle = .{};
        {
            _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
            const sr: usize = slot.ple_group_row;
            if (g_persist_ple.active and g_persist_ple.gen == slot.ple_group_gen and
                sr < g_persist_ple.cap and g_persist_ple.alive[sr] and g_persist_ple.slots[sr] == slot)
            {
                g_persist_ple.alive[sr] = false;
                g_persist_ple.slots[sr] = null;
                if (g_persist_ple.n_live > 0) g_persist_ple.n_live -= 1;
                if (g_persist_ple.n_live == 0) {
                    det_p = detachPersistPleLocked(false);
                }
            }
        }
        freeDetachedPersistPle(&det_p);
    }
    slot.ple_group_bound = false;
    slot.ple_group_row = 0;
    slot.ple_group_gen = 0;
}

fn tombstonePersistPleRow(gen: u64, sr: usize) void {
    if (gen == 0 or !g_persist_ple_active.load(.acquire)) return;
    var det_p: DetachedPersistPle = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
        if (g_persist_ple.active and g_persist_ple.gen == gen and sr < g_persist_ple.cap and g_persist_ple.alive[sr]) {
            if (g_persist_ple.slots[sr]) |sl| {
                if (sl.ple_group_bound and sl.ple_group_gen == gen) {
                    sl.ple_group_bound = false;
                    sl.ple_group_row = 0;
                    sl.ple_group_gen = 0;
                }
            }
            g_persist_ple.alive[sr] = false;
            g_persist_ple.slots[sr] = null;
            if (g_persist_ple.n_live > 0) g_persist_ple.n_live -= 1;
            if (g_persist_ple.n_live == 0) {
                det_p = detachPersistPleLocked(false);
            }
        }
    }
    freeDetachedPersistPle(&det_p);
}

/// O(1) tombstone of a slot in persistent batched GDN and PLE groups (ZERO GPU ops).
pub fn tombstoneSlotBindings(slot: *model_mod.SlotState) void {
    tombstoneSlotGdnBinding(slot);
    tombstoneSlotPleBinding(slot);
}

/// O(1) tombstone called from `serve.releaseSlot` (ZERO GPU ops).
pub fn tombstoneSlotInPersistentGroup(m: *load_mod.LoadedModel, slot: *model_mod.SlotState) void {
    _ = m;
    tombstoneSlotBindings(slot);
}

/// Releases all persistent batched GDN and PLE handles for `model_ptr` on model unload.
pub fn clearPersistentGroupsForModel(model_ptr: usize) void {
    if (g_persist_gdn_active.load(.acquire)) {
        var det: DetachedPersistGdn = .{};
        {
            _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
            if (g_persist_gdn.active and g_persist_gdn.model_ptr == model_ptr) {
                det = detachPersistGdnLocked(true);
            }
        }
        freeDetachedPersistGdn(&det);
    }
    if (g_persist_ple_active.load(.acquire)) {
        var det_p: DetachedPersistPle = .{};
        {
            _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
            if (g_persist_ple.active and g_persist_ple.model_ptr == model_ptr) {
                det_p = detachPersistPleLocked(true);
            }
        }
        freeDetachedPersistPle(&det_p);
    }
}

/// Materializes and exports ONE bound slot's row from persistent GDN / PLE groups back into its
/// solo `cache` and `slot.ple_state`, tombstoning its row while keeping other group members intact.
pub fn flushSlotFromPersistentGroup(
    m: *load_mod.LoadedModel,
    slot: *model_mod.SlotState,
    cache: abi.Handle,
    cache_ops: *const abi.CacheOps,
) !void {
    const s = m.s;
    const c = m.config;
    if (slot.gdn_group_bound) {
        var det_whole: DetachedPersistGdn = .{};
        defer freeDetachedPersistGdn(&det_whole);
        var snap_pl: Array = .{ .ctx = null };
        defer cmm.freeArr(&snap_pl);
        var snap_layers: ?*PersistGdnLayerArray = null;
        var snap_n_lin: usize = 0;
        var sr_found: i32 = -1;
        defer if (snap_layers) |lp| {
            for (0..snap_n_lin) |gi| lp[gi].clearFree();
            std.heap.c_allocator.destroy(lp);
        };
        {
            _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
            const sr: usize = slot.gdn_group_row;
            if (g_persist_gdn.active and g_persist_gdn.model_ptr == @intFromPtr(m) and
                g_persist_gdn.gen == slot.gdn_group_gen and sr < g_persist_gdn.cap and
                g_persist_gdn.alive[sr] and g_persist_gdn.slots[sr] == slot and
                g_persist_gdn.layers != null and g_persist_gdn.prev_path_lens_arr.ctx != null)
            {
                const p = try std.heap.c_allocator.create(PersistGdnLayerArray);
                p.* = @splat(.{});
                snap_layers = p;
                snap_pl = try cmm.cloneArr(g_persist_gdn.prev_path_lens_arr);
                const src_l = g_persist_gdn.layers.?;
                for (0..g_persist_gdn.n_lin) |gi| {
                    errdefer p[gi].clearFree();
                    p[gi].layer_u32 = src_l[gi].layer_u32;
                    p[gi].valid = src_l[gi].valid;
                    if (src_l[gi].valid) {
                        p[gi].ssm_state = try cmm.cloneArr(src_l[gi].ssm_state);
                        p[gi].pk = try cmm.cloneArr(src_l[gi].pk);
                        p[gi].pv = try cmm.cloneArr(src_l[gi].pv);
                        p[gi].pg = try cmm.cloneArr(src_l[gi].pg);
                        p[gi].conv_in = try cmm.cloneArr(src_l[gi].conv_in);
                    }
                    snap_n_lin = gi + 1;
                }
                sr_found = @intCast(sr);
                g_persist_gdn.alive[sr] = false;
                g_persist_gdn.slots[sr] = null;
                g_persist_gdn.caches[sr] = null;
                g_persist_gdn.prev_path_lens_host[sr] = 0;
                if (g_persist_gdn.n_live > 0) g_persist_gdn.n_live -= 1;
                if (g_persist_gdn.n_live == 0) {
                    det_whole = detachPersistGdnLocked(false);
                }
            }
            slot.gdn_group_bound = false;
            slot.gdn_group_row = 0;
            slot.gdn_group_gen = 0;
        }
        if (sr_found >= 0 and snap_layers != null) {
            const hk: c_int = @intCast(c.linear_num_key_heads);
            const hv: c_int = @intCast(c.linear_num_value_heads);
            const dk: c_int = @intCast(c.linear_key_head_dim);
            const dv: c_int = @intCast(c.linear_value_head_dim);
            const rm_vals = [_]i32{sr_found};
            const rm_arr = mlx.mlx_array_new_data(&rm_vals, &[_]c_int{1}, 1, .int32);
            defer _ = mlx.mlx_array_free(rm_arr);
            const ev = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev);
            var owned_outs: [max_verify_lin * 2]Array = @splat(.{ .ctx = null });
            var owned_n: usize = 0;
            defer for (0..owned_n) |oi| cmm.freeArr(&owned_outs[oi]);
            const lp = snap_layers.?;
            for (0..snap_n_lin) |gi| {
                if (!lp[gi].valid) continue;
                var res = try tnx.qwen4.epilogue.gdnCommitBatchFromInOnlyRowMap(
                    lp[gi].ssm_state,
                    lp[gi].pk,
                    lp[gi].pv,
                    lp[gi].pg,
                    lp[gi].conv_in,
                    snap_pl,
                    rm_arr,
                    hk,
                    hv,
                    dk,
                    dv,
                    s,
                );
                errdefer res.deinit();
                const v_ssm = cache_ops.set_state(cache, lp[gi].layer_u32, .ssm, .{ .ctx = res.next_state.ctx });
                if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                const v_conv = cache_ops.set_state(cache, lp[gi].layer_u32, .conv, .{ .ctx = res.next_conv.ctx });
                if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
                _ = mlx.mlx_vector_array_append_value(ev, res.next_state);
                _ = mlx.mlx_vector_array_append_value(ev, res.next_conv);
                owned_outs[owned_n] = res.next_state;
                owned_n += 1;
                owned_outs[owned_n] = res.next_conv;
                owned_n += 1;
                res.next_state = .{ .ctx = null };
                res.next_conv = .{ .ctx = null };
            }
            if (owned_n > 0) try mlx.check(mlx.mlx_eval(ev));
            m.gdn_scratch.invalidateBatCache();
        }
    }

    if (slot.ple_group_bound) {
        var det_whole_p: DetachedPersistPle = .{};
        defer freeDetachedPersistPle(&det_whole_p);
        var snap_conv: Array = .{ .ctx = null };
        defer cmm.freeArr(&snap_conv);
        var sr_ple: i32 = -1;
        {
            _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
            defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
            const sr: usize = slot.ple_group_row;
            if (g_persist_ple.active and g_persist_ple.model_ptr == @intFromPtr(m) and
                g_persist_ple.gen == slot.ple_group_gen and sr < g_persist_ple.cap and
                g_persist_ple.alive[sr] and g_persist_ple.slots[sr] == slot and
                g_persist_ple.conv_state.ctx != null)
            {
                snap_conv = try cmm.cloneArr(g_persist_ple.conv_state);
                sr_ple = @intCast(sr);
                g_persist_ple.alive[sr] = false;
                g_persist_ple.slots[sr] = null;
                if (g_persist_ple.n_live > 0) g_persist_ple.n_live -= 1;
                if (g_persist_ple.n_live == 0) {
                    det_whole_p = detachPersistPleLocked(false);
                }
            }
            slot.ple_group_bound = false;
            slot.ple_group_row = 0;
            slot.ple_group_gen = 0;
        }
        if (sr_ple >= 0 and snap_conv.ctx != null) {
            const psh = mlx.getShape(snap_conv);
            const st3 = [_]c_int{ 1, 1, 1 };
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, snap_conv, &[_]c_int{ sr_ple, 0, 0 }, 3, &[_]c_int{ sr_ple + 1, psh[1], psh[2] }, 3, &st3, 3, s));
            const owned = try detachCopy(s, sl);
            errdefer _ = mlx.mlx_array_free(owned);
            try mlx.check(mlx.mlx_array_eval(owned));
            cmm.freeArr(&slot.ple_state.conv_state);
            slot.ple_state.conv_state = owned;
        }
    }
}

fn flushDetachedPersistGdn(
    det: *const DetachedPersistGdn,
    exclude_slots: []const *model_mod.SlotState,
    fallback_s: Stream,
) !void {
    if (det.n_live == 0 or det.layers == null or det.pl.ctx == null or det.cache_ops == null) return;
    const cops = det.cache_ops.?;
    const use_s = if (det.stream.ctx != null) det.stream else fallback_s;
    const hk = det.hk;
    const hv = det.hv;
    const dk = det.dk;
    const dv = det.dv;
    if (hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0) return;

    var live_rows: [max_group_lanes]i32 = undefined;
    var live_caches: [max_group_lanes]abi.Handle = undefined;
    var nl: usize = 0;
    for (0..det.n_live) |i| {
        const sl_opt = det.live_slots[i];
        var excluded = false;
        if (sl_opt) |sl_p| {
            for (exclude_slots) |ex| {
                if (ex == sl_p) {
                    excluded = true;
                    break;
                }
            }
        }
        if (excluded) continue;
        live_rows[nl] = det.live_rows[i];
        live_caches[nl] = det.live_caches[i];
        nl += 1;
    }
    if (nl == 0) return;

    const rm_arr = mlx.mlx_array_new_data(&live_rows, &[_]c_int{@intCast(nl)}, 1, .int32);
    defer _ = mlx.mlx_array_free(rm_arr);

    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    var owned_bat: [max_verify_lin * 2]Array = @splat(.{ .ctx = null });
    var owned_n: usize = 0;
    defer for (0..owned_n) |oi| cmm.freeArr(&owned_bat[oi]);

    const lp = det.layers.?;
    for (0..det.n_lin) |gi| {
        if (!lp[gi].valid) continue;
        var res = try tnx.qwen4.epilogue.gdnCommitBatchFromInOnlyRowMap(
            lp[gi].ssm_state,
            lp[gi].pk,
            lp[gi].pv,
            lp[gi].pg,
            lp[gi].conv_in,
            det.pl,
            rm_arr,
            hk,
            hv,
            dk,
            dv,
            use_s,
        );
        errdefer res.deinit();
        if (nl == 1) {
            const v_ssm = cops.set_state(live_caches[0], lp[gi].layer_u32, .ssm, .{ .ctx = res.next_state.ctx });
            if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
            const v_conv = cops.set_state(live_caches[0], lp[gi].layer_u32, .conv, .{ .ctx = res.next_conv.ctx });
            if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
        } else {
            var s_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(s_vec);
            try mlx.check(mlx.mlx_split(&s_vec, res.next_state, @intCast(nl), 0, use_s));
            var c_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(c_vec);
            try mlx.check(mlx.mlx_split(&c_vec, res.next_conv, @intCast(nl), 0, use_s));
            for (0..nl) |k| {
                var s_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(s_sl);
                try mlx.check(mlx.mlx_vector_array_get(&s_sl, s_vec, k));
                var c_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(c_sl);
                try mlx.check(mlx.mlx_vector_array_get(&c_sl, c_vec, k));
                const v_ssm = cops.set_state(live_caches[k], lp[gi].layer_u32, .ssm, .{ .ctx = s_sl.ctx });
                if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
                const v_conv = cops.set_state(live_caches[k], lp[gi].layer_u32, .conv, .{ .ctx = c_sl.ctx });
                if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
            }
        }
        _ = mlx.mlx_vector_array_append_value(ev, res.next_state);
        _ = mlx.mlx_vector_array_append_value(ev, res.next_conv);
        owned_bat[owned_n] = res.next_state;
        owned_n += 1;
        owned_bat[owned_n] = res.next_conv;
        owned_n += 1;
        res.next_state = .{ .ctx = null };
        res.next_conv = .{ .ctx = null };
    }
    if (owned_n > 0) try mlx.check(mlx.mlx_eval(ev));
    if (det.gdn_scratch) |sc_p| sc_p.invalidateBatCache();
}

fn flushDetachedPersistPle(
    det: *const DetachedPersistPle,
    exclude_slots: []const *model_mod.SlotState,
    fallback_s: Stream,
) !void {
    if (det.n_live == 0 or det.conv_state.ctx == null) return;
    const use_s = if (det.stream.ctx != null) det.stream else fallback_s;
    const psh = mlx.getShape(det.conv_state);
    const st3 = [_]c_int{ 1, 1, 1 };
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    var n_ev: usize = 0;
    for (0..det.n_live) |k| {
        const sl_ptr = det.live_slots[k] orelse continue;
        var excluded = false;
        for (exclude_slots) |ex| {
            if (ex == sl_ptr) {
                excluded = true;
                break;
            }
        }
        if (excluded) continue;
        const sr = det.live_rows[k];
        var sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, det.conv_state, &[_]c_int{ sr, 0, 0 }, 3, &[_]c_int{ sr + 1, psh[1], psh[2] }, 3, &st3, 3, use_s));
        const owned = try detachCopy(use_s, sl);
        cmm.freeArr(&sl_ptr.ple_state.conv_state);
        sl_ptr.ple_state.conv_state = owned;
        _ = mlx.mlx_vector_array_append_value(ev, owned);
        n_ev += 1;
    }
    if (n_ev > 0) try mlx.check(mlx.mlx_eval(ev));
}

/// Flushes ALL surviving rows of `g_persist_gdn` back into their per-slot `cache` handles and frees the group.
fn flushAllPersistentGdn(m: *load_mod.LoadedModel, s: Stream) !void {
    if (!g_persist_gdn_active.load(.acquire)) return;
    var det: DetachedPersistGdn = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
        if (g_persist_gdn.active and g_persist_gdn.model_ptr == @intFromPtr(m)) {
            det = detachPersistGdnLocked(true);
        }
    }
    defer freeDetachedPersistGdn(&det);
    try flushDetachedPersistGdn(&det, &.{}, s);
}

/// Flushes ALL surviving rows of `g_persist_ple` back into their `slot.ple_state.conv_state` and frees the group.
fn flushAllPersistentPle(m: *load_mod.LoadedModel, s: Stream) !void {
    if (!g_persist_ple_active.load(.acquire)) return;
    var det: DetachedPersistPle = .{};
    {
        _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
        if (g_persist_ple.active and g_persist_ple.model_ptr == @intFromPtr(m)) {
            det = detachPersistPleLocked(true);
        }
    }
    defer freeDetachedPersistPle(&det);
    try flushDetachedPersistPle(&det, &.{}, s);
}

/// Flushes both persistent GDN and persistent PLE groups for `m` in one batch pass.
pub fn flushPersistentGroupsForModel(m: *load_mod.LoadedModel, s: Stream) !void {
    try flushAllPersistentGdn(m, s);
    try flushAllPersistentPle(m, s);
}

fn tryMatchPersistGdn(
    model_ptr: usize,
    trunk_slots: []const *model_mod.SlotState,
    out_rows: *[max_group_lanes]i32,
    out_cap: *usize,
    out_gen: *u64,
    out_is_sparse: *bool,
) bool {
    if (!g_persist_gdn_active.load(.acquire)) return false;
    const n_lanes = trunk_slots.len;
    if (n_lanes < 2 or n_lanes > max_group_lanes) return false;
    _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
    defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
    if (!g_persist_gdn.active or g_persist_gdn.model_ptr != model_ptr) return false;
    if (g_persist_gdn.layers == null or g_persist_gdn.prev_path_lens_arr.ctx == null) return false;
    // Repack dense when n_live * 2 <= cap or live set differs.
    if (n_lanes != g_persist_gdn.n_live or n_lanes > g_persist_gdn.cap or n_lanes * 2 <= g_persist_gdn.cap) return false;
    var identity = (n_lanes == g_persist_gdn.cap);
    for (trunk_slots, 0..) |sl, k| {
        if (!sl.gdn_group_bound or sl.gdn_group_gen != g_persist_gdn.gen) return false;
        const sr: usize = sl.gdn_group_row;
        if (sr >= g_persist_gdn.cap or !g_persist_gdn.alive[sr] or g_persist_gdn.slots[sr] != sl) return false;
        out_rows[k] = @intCast(sr);
        if (sr != k) identity = false;
    }
    out_cap.* = g_persist_gdn.cap;
    out_gen.* = g_persist_gdn.gen;
    out_is_sparse.* = !identity;
    return true;
}

fn tryTakePersistGdnLayer(
    model_ptr: usize,
    gen: u64,
    gi: usize,
    layer_u32: u32,
) !?LazyGdnLayerHit {
    if (!g_persist_gdn_active.load(.acquire)) return null;
    _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
    defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
    if (!g_persist_gdn.active or g_persist_gdn.model_ptr != model_ptr or g_persist_gdn.gen != gen) return null;
    const lp = g_persist_gdn.layers orelse return null;
    if (gi >= g_persist_gdn.n_lin or !lp[gi].valid or lp[gi].layer_u32 != layer_u32 or g_persist_gdn.prev_path_lens_arr.ctx == null) return null;
    var h_val: LazyGdnLayerHit = .{};
    errdefer h_val.deinit();
    h_val.prev_ssm_in = try cmm.cloneArr(lp[gi].ssm_state);
    h_val.prev_pk = try cmm.cloneArr(lp[gi].pk);
    h_val.prev_pv = try cmm.cloneArr(lp[gi].pv);
    h_val.prev_pg = try cmm.cloneArr(lp[gi].pg);
    h_val.prev_conv_in = try cmm.cloneArr(lp[gi].conv_in);
    h_val.prev_path_lens = try cmm.cloneArr(g_persist_gdn.prev_path_lens_arr);
    return h_val;
}

fn publishPersistGdnCommit(
    m: *load_mod.LoadedModel,
    trunk_slots: []*model_mod.SlotState,
    caches: []const abi.Handle,
    cache_ops: *const abi.CacheOps,
    n_lin: usize,
    persist_cap: usize,
    persist_gen: u64,
    persist_rows: []const i32,
    path_lens: []const i32,
    staged_ptr: *?*PersistGdnLayerArray,
    s: Stream,
) !void {
    const model_ptr = @intFromPtr(m);
    const c = m.config;
    const n_lanes = trunk_slots.len;
    var pl_host: [max_group_lanes]i32 = @splat(0);
    for (0..n_lanes) |k| {
        const sr: usize = @intCast(persist_rows[k]);
        pl_host[sr] = path_lens[k];
    }
    var pl_arr = mlx.mlx_array_new_data(&pl_host, &[_]c_int{@intCast(persist_cap)}, 1, .int32);
    defer cmm.freeArr(&pl_arr);

    var det_old: DetachedPersistGdn = .{};
    defer freeDetachedPersistGdn(&det_old);
    var need_flush_old = false;
    {
        _ = std.c.pthread_mutex_lock(&g_persist_gdn.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_gdn.mu);
        const layers_ptr = staged_ptr.* orelse return;
        var in_place_ok = (persist_gen != 0 and g_persist_gdn.active and g_persist_gdn.model_ptr == model_ptr and
            g_persist_gdn.gen == persist_gen and g_persist_gdn.cap == persist_cap and g_persist_gdn.n_live == n_lanes);
        if (in_place_ok) {
            for (0..n_lanes) |k| {
                const sr: usize = @intCast(persist_rows[k]);
                if (sr >= g_persist_gdn.cap or !g_persist_gdn.alive[sr] or g_persist_gdn.slots[sr] != trunk_slots[k]) {
                    in_place_ok = false;
                    break;
                }
            }
        }
        if (in_place_ok) {
            // Steady-state in-place update: keep existing gen, cap, alive, slots, caches.
            det_old.pl = g_persist_gdn.prev_path_lens_arr;
            det_old.layers = g_persist_gdn.layers;
            det_old.n_lin = g_persist_gdn.n_lin;
            g_persist_gdn.prev_path_lens_arr = pl_arr;
            pl_arr = .{ .ctx = null };
            g_persist_gdn.prev_path_lens_host = pl_host;
            g_persist_gdn.layers = layers_ptr;
            staged_ptr.* = null;
            g_persist_gdn.n_lin = n_lin;
            g_persist_gdn.cache_ops = cache_ops;
            g_persist_gdn.stream = s;
            for (0..n_lanes) |k| {
                const sr: usize = @intCast(persist_rows[k]);
                g_persist_gdn.caches[sr] = caches[k];
            }
        } else {
            if (g_persist_gdn.active) {
                det_old = detachPersistGdnLocked(true);
                need_flush_old = (det_old.n_live > 0);
            }
            const new_gen = g_persist_gen_src.fetchAdd(1, .monotonic);
            g_persist_gdn.active = true;
            g_persist_gdn.model_ptr = model_ptr;
            g_persist_gdn.gen = new_gen;
            g_persist_gdn.cap = persist_cap;
            g_persist_gdn.n_live = n_lanes;
            g_persist_gdn.n_lin = n_lin;
            g_persist_gdn.hk = @intCast(c.linear_num_key_heads);
            g_persist_gdn.hv = @intCast(c.linear_num_value_heads);
            g_persist_gdn.dk = @intCast(c.linear_key_head_dim);
            g_persist_gdn.dv = @intCast(c.linear_value_head_dim);
            g_persist_gdn.stream = s;
            g_persist_gdn.gdn_scratch = &m.gdn_scratch;
            g_persist_gdn.alive = @splat(false);
            g_persist_gdn.slots = @splat(null);
            g_persist_gdn.caches = @splat(null);
            g_persist_gdn.cache_ops = cache_ops;
            g_persist_gdn.prev_path_lens_host = pl_host;
            g_persist_gdn.prev_path_lens_arr = pl_arr;
            pl_arr = .{ .ctx = null };
            g_persist_gdn.layers = layers_ptr;
            staged_ptr.* = null;
            for (0..n_lanes) |k| {
                const sr: usize = @intCast(persist_rows[k]);
                g_persist_gdn.alive[sr] = true;
                g_persist_gdn.slots[sr] = trunk_slots[k];
                g_persist_gdn.caches[sr] = caches[k];
                trunk_slots[k].gdn_group_bound = true;
                trunk_slots[k].gdn_group_row = @intCast(sr);
                trunk_slots[k].gdn_group_gen = new_gen;
            }
            g_persist_gdn_active.store(true, .release);
        }
    }
    if (need_flush_old) {
        try flushDetachedPersistGdn(&det_old, trunk_slots, s);
    }
}

fn tryMatchPersistPle(
    model_ptr: usize,
    trunk_slots: []const *model_mod.SlotState,
    out_rows: *[max_group_lanes]i32,
    out_cap: *usize,
    out_gen: *u64,
    out_is_sparse: *bool,
) bool {
    if (!g_persist_ple_active.load(.acquire)) return false;
    const n_lanes = trunk_slots.len;
    if (n_lanes < 2 or n_lanes > max_group_lanes) return false;
    _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
    defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
    if (!g_persist_ple.active or g_persist_ple.model_ptr != model_ptr or g_persist_ple.conv_state.ctx == null) return false;
    if (n_lanes != g_persist_ple.n_live or n_lanes > g_persist_ple.cap or n_lanes * 2 <= g_persist_ple.cap) return false;
    var identity = (n_lanes == g_persist_ple.cap);
    for (trunk_slots, 0..) |sl, k| {
        if (!sl.ple_group_bound or sl.ple_group_gen != g_persist_ple.gen) return false;
        const sr: usize = sl.ple_group_row;
        if (sr >= g_persist_ple.cap or !g_persist_ple.alive[sr] or g_persist_ple.slots[sr] != sl) return false;
        out_rows[k] = @intCast(sr);
        if (sr != k) identity = false;
    }
    out_cap.* = g_persist_ple.cap;
    out_gen.* = g_persist_ple.gen;
    out_is_sparse.* = !identity;
    return true;
}

fn clonePersistPleConv(model_ptr: usize, gen: u64) !Array {
    _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
    defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
    if (!g_persist_ple.active or g_persist_ple.model_ptr != model_ptr or g_persist_ple.gen != gen or g_persist_ple.conv_state.ctx == null) {
        return .{ .ctx = null };
    }
    return try cmm.cloneArr(g_persist_ple.conv_state);
}

fn commitGroupPleBatched(
    m: *load_mod.LoadedModel,
    trunk_slots: []*model_mod.SlotState,
    cap0: *const VerifyCapture,
    ple_rows: []const i32,
    path_lens: []const i32,
    eval_batch: *CommitEvalBatch,
    s: Stream,
) !bool {
    const n_lanes = trunk_slots.len;
    if (!groupPersistPleEnabled() or cap0.ple_persist_cap < @as(c_int, @intCast(n_lanes)) or cap0.ple_batch_gvn.ctx == null) {
        return false;
    }
    const c = m.config;
    const k_size: c_int = @intCast(c.ple_conv_kernel);
    const dilation: c_int = @intCast(c.ngram_size);
    const state_len: c_int = (k_size - 1) * dilation;
    const ch: c_int = @as(c_int, @intCast(c.hc_count)) * @as(c_int, @intCast(c.hidden_size));
    const state_cap: c_int = cap0.ple_persist_cap;
    const cap_u: usize = @intCast(state_cap);

    var is_sparse = (cap_u != n_lanes);
    if (!is_sparse) {
        for (0..n_lanes) |k| {
            if (ple_rows[k] != @as(i32, @intCast(k))) {
                is_sparse = true;
                break;
            }
        }
    }
    const pl_arr = mlx.mlx_array_new_data(path_lens.ptr, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
    defer _ = mlx.mlx_array_free(pl_arr);
    var rm_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&rm_arr);
    if (is_sparse) {
        rm_arr = mlx.mlx_array_new_data(ple_rows.ptr, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
    }
    const prev_opt: ?Array = if (cap0.ple_batch_prev.ctx != null) cap0.ple_batch_prev else null;
    const rm_opt: ?Array = if (rm_arr.ctx != null) rm_arr else null;
    var next_conv = try tnx.qwen4.ple.pleCommitBatch(prev_opt, cap0.ple_batch_gvn, pl_arr, rm_opt, state_cap, state_len, ch, s);
    defer cmm.freeArr(&next_conv);

    const pair_one = [_]Array{next_conv};
    try eval_batch.appendSlice(m.allocator, &pair_one);

    var det_old: DetachedPersistPle = .{};
    defer freeDetachedPersistPle(&det_old);
    var need_flush_old = false;
    {
        _ = std.c.pthread_mutex_lock(&g_persist_ple.mu);
        defer _ = std.c.pthread_mutex_unlock(&g_persist_ple.mu);
        var in_place_ok = (cap0.ple_persist_gen != 0 and g_persist_ple.active and
            g_persist_ple.model_ptr == @intFromPtr(m) and
            g_persist_ple.gen == cap0.ple_persist_gen and
            g_persist_ple.cap == cap_u and
            g_persist_ple.n_live == n_lanes);
        if (in_place_ok) {
            for (0..n_lanes) |k| {
                const sr: usize = @intCast(ple_rows[k]);
                if (sr >= g_persist_ple.cap or !g_persist_ple.alive[sr] or g_persist_ple.slots[sr] != trunk_slots[k]) {
                    in_place_ok = false;
                    break;
                }
            }
        }
        if (in_place_ok) {
            det_old.conv_state = g_persist_ple.conv_state;
            g_persist_ple.conv_state = next_conv;
            next_conv = .{ .ctx = null };
            g_persist_ple.stream = s;
        } else {
            if (g_persist_ple.active) {
                det_old = detachPersistPleLocked(true);
                need_flush_old = (det_old.n_live > 0);
            }
            const new_gen = g_persist_gen_src.fetchAdd(1, .monotonic);
            g_persist_ple.active = true;
            g_persist_ple.model_ptr = @intFromPtr(m);
            g_persist_ple.gen = new_gen;
            g_persist_ple.cap = cap_u;
            g_persist_ple.n_live = n_lanes;
            g_persist_ple.stream = s;
            g_persist_ple.alive = @splat(false);
            g_persist_ple.slots = @splat(null);
            g_persist_ple.conv_state = next_conv;
            next_conv = .{ .ctx = null };
            for (0..n_lanes) |k| {
                const sr: usize = @intCast(ple_rows[k]);
                g_persist_ple.alive[sr] = true;
                g_persist_ple.slots[sr] = trunk_slots[k];
                trunk_slots[k].ple_group_bound = true;
                trunk_slots[k].ple_group_row = @intCast(sr);
                trunk_slots[k].ple_group_gen = new_gen;
                // Release per-slot conv_state now owned by persistent group
                cmm.freeArr(&trunk_slots[k].ple_state.conv_state);
            }
            g_persist_ple_active.store(true, .release);
        }
    }
    if (need_flush_old) {
        try flushDetachedPersistPle(&det_old, trunk_slots, s);
    }
    return true;
}

/// Ragged-width right-padding (`MLX_SERVE_QWEN4_GROUP_RAGGED_PAD=1`):
/// When `n_lanes >= 2`, lanes have heterogeneous tree widths, and `max_w <= 8`, right-pads shorter
/// linear chains with dummy token `0` to uniform `max_w` so batched GDN/PLE/QSA/LAZY_COMMIT stay
/// engaged. Callers clamp `accept_cap[k] <= orig_w[k] - 1` so pad tokens are never accepted.
fn rightPadRaggedTrees(trees: []TreeSpec, orig_w: []usize) bool {
    const n_lanes = trees.len;
    var min_w: usize = max_tree_nodes + 1;
    var max_w: usize = 0;
    var all_linear = true;
    for (0..n_lanes) |k| {
        const w = trees[k].len;
        orig_w[k] = w;
        if (!trees[k].isLinearChain()) all_linear = false;
        if (w < min_w) min_w = w;
        if (w > max_w) max_w = w;
    }
    if (!all_linear or !groupRaggedPadEnabled() or n_lanes < 2 or min_w == max_w or max_w == 0 or max_w > 8) {
        return false;
    }
    if (!g_group_ragged_pad_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged ragged-width right-padding (B={d}, min_w={d}, max_w={d})\n", .{ n_lanes, min_w, max_w });
    }
    for (0..n_lanes) |k| {
        const ow = orig_w[k];
        if (ow < max_w) {
            var pad_toks: [max_tree_nodes]u32 = @splat(0);
            @memcpy(pad_toks[0..ow], trees[k].tokens[0..ow]);
            trees[k] = TreeSpec.initLinear(pad_toks[0..max_w]);
        }
    }
    return true;
}

fn invalidateAllBatLayers(sc: *gdn.GdnScratch, layers: []const load_mod.Layer) void {
    for (layers, 0..) |*ly, li| {
        if (ly.attn == .linear) sc.invalidateBatLayer(@intCast(li));
    }
}

fn arrayIsAvail(a: Array) bool {
    if (a.ctx == null) return false;
    var avail = false;
    return mlx._mlx_array_is_available(&avail, a) == 0 and avail;
}

fn lazyCapInputsAvailable(cap: *const VerifyCapture, n_lin: usize) bool {
    if (n_lin == 0 or n_lin > max_verify_lin) return false;
    for (0..n_lin) |gi_chk| {
        if (!arrayIsAvail(cap.gdn_root_ssms[gi_chk]) or
            !arrayIsAvail(cap.gdn_preworks[gi_chk].k) or
            !arrayIsAvail(cap.gdn_preworks[gi_chk].v) or
            !arrayIsAvail(cap.gdn_preworks[gi_chk].gb) or
            !arrayIsAvail(cap.gdn_conv_inputs[gi_chk]))
        {
            return false;
        }
    }
    return true;
}

fn commitGroupGdnBatched(
    m: *load_mod.LoadedModel,
    trunk_slots: []*model_mod.SlotState,
    mtp_slots: []const *MtpSlotState,
    caches: []const abi.Handle,
    cache_ops: *const abi.CacheOps,
    n_lanes: usize,
    path_lens: []const i32,
    all_full_accept: bool,
    all_root_accept: bool,
    no_root: bool,
    fin_convs: []const Array,
    fin_ssms: []const Array,
    root_ssms: []const Array,
    preworks: []const gdn_dec.Prework,
    conv_inputs: []const Array,
    lazy_allowed: bool,
    persist_cap: usize,
    persist_gen: u64,
    persist_rows: []const i32,
    eval_batch: *CommitEvalBatch,
    s: Stream,
) !void {
    if (!g_group_gdn_batch_commit_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged 1-dispatch batched GDN commit + 100%% bat-cache (B={d})\n", .{n_lanes});
    }
    if (no_root and !g_group_gdn_no_root_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged no-state_root batched GDN verify/commit (B={d})\n", .{n_lanes});
    }
    const c = m.config;
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const st3 = [_]c_int{ 1, 1, 1 };
    const sc_mut = &m.gdn_scratch;
    const fill_bat_cache = groupGdnBatCacheEnabled() and n_lanes <= gdn.max_bat_cache_batch;
    const lean_commit = groupCommitLeanEnabled();
    if (lean_commit and !g_group_commit_lean_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] engaged lean group commit (skip 960 GDN split round_writes + batched QSA commit, B={d})\n", .{n_lanes});
    }
    const df2_defer: u8 = if (m.dflash2 != null) dflash2DeferCommitMode() else 0;
    const trunk_when: round_writes.When = if (df2_defer == 0) .now else .next_verify;
    const sl_when: round_writes.When = if (gdnSkipSliceEvalEnabled()) .next_verify else trunk_when;

    const persist_mode = lazy_allowed and
        groupPersistGdnEnabled() and
        groupGdnLazyCommitEnabled() and
        no_root and
        n_lanes >= 2 and
        persist_cap >= n_lanes and
        persist_cap <= max_group_lanes and
        persist_rows.len == n_lanes and
        m.config.linearLayerCount() <= max_verify_lin and
        mlx.streamIsGpu(s);
    if (persist_mode) {
        if (!g_group_persist_gdn_logged.swap(true, .monotonic)) {
            log.info("[qwen4_hint8] engaged persistent tombstoned GDN group commit (B={d}, cap={d})\n", .{ n_lanes, persist_cap });
        }
        clearLazyGdnCommitForModel(@intFromPtr(m));
        const staged_p = try std.heap.c_allocator.create(PersistGdnLayerArray);
        staged_p.* = @splat(.{});
        var staged_opt: ?*PersistGdnLayerArray = staged_p;
        var staged_n: usize = 0;
        defer if (staged_opt) |p| {
            for (0..staged_n) |sli| p[sli].clearFree();
            std.heap.c_allocator.destroy(p);
        };
        var gi_p: usize = 0;
        for (m.layers, 0..) |*ly, li| {
            if (ly.attn != .linear) continue;
            defer gi_p += 1;
            const ent = &staged_p[gi_p];
            ent.* = .{ .layer_u32 = @intCast(li), .valid = true };
            errdefer ent.clearFree();
            ent.ssm_state = try cmm.cloneArr(root_ssms[gi_p]);
            ent.pk = try cmm.cloneArr(preworks[gi_p].k);
            ent.pv = try cmm.cloneArr(preworks[gi_p].v);
            ent.pg = try cmm.cloneArr(preworks[gi_p].gb);
            ent.conv_in = try cmm.cloneArr(conv_inputs[gi_p]);
            staged_n = gi_p + 1;
        }
        try publishPersistGdnCommit(
            m,
            trunk_slots,
            caches,
            cache_ops,
            gi_p,
            persist_cap,
            persist_gen,
            persist_rows,
            path_lens,
            &staged_opt,
            s,
        );
        return;
    }

    clearLazyGdnCommitForModel(@intFromPtr(m));
    if (gdnBatCacheAnyEnabled()) sc_mut.invalidateBatCache();
    const bat_epoch_snap = sc_mut.batEpoch();
    const use_lazy_commit = lazy_allowed and
        groupGdnLazyCommitEnabled() and
        fill_bat_cache and
        no_root and
        n_lanes >= 2 and
        n_lanes <= gdn.max_bat_cache_batch and
        m.config.linearLayerCount() <= max_verify_lin and
        mlx.streamIsGpu(s);

    var pl_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&pl_arr);
    if (use_lazy_commit or (!all_full_accept and (no_root or !all_root_accept)) or (all_full_accept and fin_ssms[0].ctx == null)) {
        pl_arr = mlx.mlx_array_new_data(path_lens.ptr, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
    }

    const PendingBatEntry = struct {
        layer_u32: u32 = 0,
        conv_bat: Array = .{ .ctx = null },
        ssm_bat: Array = .{ .ctx = null },
        conv_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null),
        ssm_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null),
    };
    const pending_bat: ?[]PendingBatEntry = if (fill_bat_cache and lean_commit and !use_lazy_commit)
        try m.allocator.alloc(PendingBatEntry, max_verify_lin)
    else
        null;
    var pending_bat_n: usize = 0;
    defer if (pending_bat) |pb_slice| {
        for (0..pending_bat_n) |pbi| {
            cmm.freeArr(&pb_slice[pbi].conv_bat);
            cmm.freeArr(&pb_slice[pbi].ssm_bat);
        }
        m.allocator.free(pb_slice);
    };
    var staged_lazy_ptr: ?*LazyGdnLayerArray = if (use_lazy_commit) blk_sl: {
        const p = try std.heap.c_allocator.create(LazyGdnLayerArray);
        p.* = @splat(.{});
        break :blk_sl p;
    } else null;
    var staged_lazy_n: usize = 0;
    defer if (staged_lazy_ptr) |p| {
        for (0..staged_lazy_n) |sli| p[sli].clearFree();
        std.heap.c_allocator.destroy(p);
    };
    var all_lazy_ok = use_lazy_commit;

    var gi: usize = 0;
    for (m.layers, 0..) |*ly, li| {
        if (ly.attn != .linear) continue;
        defer gi += 1;
        const layer_u32: u32 = @intCast(li);

        var next_conv_bat: Array = .{ .ctx = null };
        var next_ssm_bat: Array = .{ .ctx = null };
        errdefer {
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
        }

        const has_fin = fin_convs[gi].ctx != null and fin_ssms[gi].ctx != null;
        if (use_lazy_commit) {
            // Lazy fallback graph in caches[k] (EPI_MODE=14 FROM_IN=2, NOT scheduled into eval_batch/round_writes):
            // steady-state next round fuses replay into EPI_MODE=11 (LAZY_COMMIT=1) and overwrites caches[k]
            // without ever executing this fallback; eviction/shape-change/solo-forward evaluates it automatically.
            var res = try tnx.qwen4.epilogue.gdnCommitBatchFromInOnly(
                root_ssms[gi],
                preworks[gi].k,
                preworks[gi].v,
                preworks[gi].gb,
                conv_inputs[gi],
                pl_arr,
                hk,
                hv,
                dk,
                dv,
                s,
            );
            next_conv_bat = res.next_conv;
            next_ssm_bat = res.next_state;
            res.next_conv = .{ .ctx = null };
            res.next_state = .{ .ctx = null };
        } else if (all_full_accept and has_fin) {
            next_conv_bat = try cmm.cloneArr(fin_convs[gi]);
            next_ssm_bat = try cmm.cloneArr(fin_ssms[gi]);
        } else if (all_root_accept and !no_root) {
            const ci_sh = mlx.getShape(conv_inputs[gi]);
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, conv_inputs[gi], &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ @intCast(n_lanes), 4, ci_sh[2] }, 3, &st3, 3, s));
            next_conv_bat = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&next_conv_bat, sl, false, s));
            next_ssm_bat = try cmm.cloneArr(root_ssms[gi]);
        } else {
            var res = if (no_root)
                (if (has_fin)
                    try tnx.qwen4.epilogue.gdnCommitBatchFromIn(
                        root_ssms[gi],
                        fin_ssms[gi],
                        preworks[gi].k,
                        preworks[gi].v,
                        preworks[gi].gb,
                        conv_inputs[gi],
                        pl_arr,
                        hk,
                        hv,
                        dk,
                        dv,
                        s,
                    )
                else
                    try tnx.qwen4.epilogue.gdnCommitBatchFromInOnly(
                        root_ssms[gi],
                        preworks[gi].k,
                        preworks[gi].v,
                        preworks[gi].gb,
                        conv_inputs[gi],
                        pl_arr,
                        hk,
                        hv,
                        dk,
                        dv,
                        s,
                    ))
            else
                try tnx.qwen4.epilogue.gdnCommitBatch(
                    root_ssms[gi],
                    fin_ssms[gi],
                    preworks[gi].k,
                    preworks[gi].v,
                    preworks[gi].gb,
                    conv_inputs[gi],
                    pl_arr,
                    hk,
                    hv,
                    dk,
                    dv,
                    s,
                );
            next_conv_bat = res.next_conv;
            next_ssm_bat = res.next_state;
            res.next_conv = .{ .ctx = null };
            res.next_state = .{ .ctx = null };
        }

        var next_conv_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null);
        var next_ssm_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null);
        var ctxs_ok = fill_bat_cache and @as(usize, layer_u32) < gdn.max_bat_cache_layers;

        var s_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(s_vec);
        try mlx.check(mlx.mlx_split(&s_vec, next_ssm_bat, @intCast(n_lanes), 0, s));
        var c_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(c_vec);
        try mlx.check(mlx.mlx_split(&c_vec, next_conv_bat, @intCast(n_lanes), 0, s));

        for (0..n_lanes) |k| {
            var s_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(s_sl);
            try mlx.check(mlx.mlx_vector_array_get(&s_sl, s_vec, k));
            var c_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_sl);
            try mlx.check(mlx.mlx_vector_array_get(&c_sl, c_vec, k));
            const v_ssm = cache_ops.set_state(caches[k], layer_u32, .ssm, .{ .ctx = s_sl.ctx });
            if (!v_ssm.isOk()) return error.CacheStateUpdateFailed;
            const v_conv = cache_ops.set_state(caches[k], layer_u32, .conv, .{ .ctx = c_sl.ctx });
            if (!v_conv.isOk()) return error.CacheStateUpdateFailed;
            // Under lean commit or lazy commit, skip 960 redundant per-lane round_writes.put on Split views.
            if (!lean_commit and !use_lazy_commit) {
                try trunk_slots[k].round_writes.put(m.allocator, s_sl, sl_when);
                try trunk_slots[k].round_writes.put(m.allocator, c_sl, sl_when);
            }
            if (ctxs_ok) {
                const c_ctx = cache_ops.state(caches[k], layer_u32, .conv).ctx;
                const s_ctx = cache_ops.state(caches[k], layer_u32, .ssm).ctx;
                if (c_ctx == null or s_ctx == null) {
                    ctxs_ok = false;
                } else {
                    next_conv_ctxs[k] = c_ctx;
                    next_ssm_ctxs[k] = s_ctx;
                }
            }
        }

        if (use_lazy_commit and ctxs_ok and staged_lazy_ptr != null and gi < max_verify_lin) {
            const ent = &staged_lazy_ptr.?[gi];
            ent.* = .{
                .layer_u32 = layer_u32,
                .valid = true,
                .conv_ctxs = next_conv_ctxs,
                .ssm_ctxs = next_ssm_ctxs,
            };
            errdefer ent.clearFree();
            ent.prev_ssm_in = try cmm.cloneArr(root_ssms[gi]);
            ent.prev_pk = try cmm.cloneArr(preworks[gi].k);
            ent.prev_pv = try cmm.cloneArr(preworks[gi].v);
            ent.prev_pg = try cmm.cloneArr(preworks[gi].gb);
            ent.prev_conv_in = try cmm.cloneArr(conv_inputs[gi]);
            staged_lazy_n = gi + 1;
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
            continue;
        }
        if (use_lazy_commit) all_lazy_ok = false;

        if (trunk_when == .now) {
            const pair = [_]Array{ next_conv_bat, next_ssm_bat };
            try eval_batch.appendSlice(m.allocator, &pair);
        } else {
            try trunk_slots[0].round_writes.put(m.allocator, next_conv_bat, .next_verify);
            try trunk_slots[0].round_writes.put(m.allocator, next_ssm_bat, .next_verify);
        }

        if (ctxs_ok) {
            if (lean_commit and pending_bat != null and pending_bat_n < pending_bat.?.len) {
                pending_bat.?[pending_bat_n] = .{
                    .layer_u32 = layer_u32,
                    .conv_bat = next_conv_bat,
                    .ssm_bat = next_ssm_bat,
                    .conv_ctxs = next_conv_ctxs,
                    .ssm_ctxs = next_ssm_ctxs,
                };
                next_conv_bat = .{ .ctx = null };
                next_ssm_bat = .{ .ctx = null };
                pending_bat_n += 1;
            } else {
                var old_conv: Array = .{ .ctx = null };
                var old_ssm: Array = .{ .ctx = null };
                {
                    _ = std.c.pthread_mutex_lock(&sc_mut.bat_mu);
                    defer _ = std.c.pthread_mutex_unlock(&sc_mut.bat_mu);
                    const bc = try sc_mut.ensureBatCacheLocked();
                    const entry = &bc[@intCast(layer_u32)];
                    old_conv = entry.conv_bat;
                    old_ssm = entry.ssm_bat;
                    entry.conv_bat = next_conv_bat;
                    next_conv_bat = .{ .ctx = null };
                    entry.conv_b = n_lanes;
                    entry.conv_ctxs = next_conv_ctxs;
                    entry.ssm_bat = next_ssm_bat;
                    next_ssm_bat = .{ .ctx = null };
                    entry.ssm_b = n_lanes;
                    entry.ssm_ctxs = next_ssm_ctxs;
                }
                cmm.freeArr(&old_conv);
                cmm.freeArr(&old_ssm);
            }
        } else {
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
        }
    }

    if (all_lazy_ok and staged_lazy_ptr != null and staged_lazy_n == gi and gi > 0 and sc_mut.batEpoch() == bat_epoch_snap) {
        var slot_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0);
        var mtp_slot_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0);
        for (0..n_lanes) |lk| {
            slot_ptrs[lk] = @intFromPtr(trunk_slots[lk]);
            mtp_slot_ptrs[lk] = @intFromPtr(mtp_slots[lk]);
        }
        publishLazyGdnCommit(@intFromPtr(m), bat_epoch_snap, n_lanes, gi, &slot_ptrs, &mtp_slot_ptrs, &pl_arr, &staged_lazy_ptr);
        staged_lazy_n = 0;
    }

    if (pending_bat_n > 0) {
        const pb_slice = pending_bat.?;
        var old_convs: [max_verify_lin]Array = @splat(.{ .ctx = null });
        var old_ssms: [max_verify_lin]Array = @splat(.{ .ctx = null });
        {
            _ = std.c.pthread_mutex_lock(&sc_mut.bat_mu);
            defer _ = std.c.pthread_mutex_unlock(&sc_mut.bat_mu);
            const bc = try sc_mut.ensureBatCacheLocked();
            for (0..pending_bat_n) |pbi| {
                const pb = &pb_slice[pbi];
                const entry = &bc[@intCast(pb.layer_u32)];
                old_convs[pbi] = entry.conv_bat;
                old_ssms[pbi] = entry.ssm_bat;
                entry.conv_bat = pb.conv_bat;
                pb.conv_bat = .{ .ctx = null };
                entry.conv_b = n_lanes;
                entry.conv_ctxs = pb.conv_ctxs;
                entry.ssm_bat = pb.ssm_bat;
                pb.ssm_bat = .{ .ctx = null };
                entry.ssm_b = n_lanes;
                entry.ssm_ctxs = pb.ssm_ctxs;
            }
        }
        for (0..pending_bat_n) |pbi| {
            cmm.freeArr(&old_convs[pbi]);
            cmm.freeArr(&old_ssms[pbi]);
        }
    }
}

/// Batched QSA commit across `n_lanes` for all full-attention layers (`MLX_SERVE_QWEN4_GROUP_COMMIT_LEAN=1`):
/// - Skips redundant `mlx_slice` + `mlx_contiguous(true)` when `n_new == 0` and `cat_k` is already a fresh concat.
/// - Batches `reshape -> astype(f32) -> mean -> astype(bf16) -> rmsNorm` across all lanes completing a block per layer.
/// - Groups `n_new == 1` lanes sharing identical `nb_cached` into a single `mlx_fast_rope` (100% 0-ULP identical).
/// - Registers only modified QSA arrays (`raw_tail`, `pooled_buf`, or full `putHeld` on cap grow) into `round_writes`
///   with `trunk_when`, avoiding `.now` stalls on `eval_batch.flush()` while preserving the round-writes invariant.
fn commitGroupQsaBatched(
    m: *load_mod.LoadedModel,
    trunk_slots: []*model_mod.SlotState,
    caps: []const VerifyCapture,
    n_lanes: usize,
    lane_path_lens: []const i32,
    s: Stream,
) !u16 {
    const c = m.config;
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    if (ratio <= 0 or idx_hd <= 0) return 0;

    const df2_defer: u8 = if (m.dflash2 != null) dflash2DeferCommitMode() else 0;
    const trunk_when: round_writes.When = if (df2_defer == 0) .now else .next_verify;
    const st3 = [_]c_int{ 1, 1, 1 };
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    var committed_mask: u16 = 0;
    var qi: usize = 0;
    for (m.layers, 0..) |*ly, li| {
        if (ly.attn != .full) continue;
        defer qi += 1;
        if (qi >= 16) continue;
        const aw = &ly.attn.full;
        const layer_bit: u16 = @as(u16, 1) << @intCast(qi);

        var layer_batched = true;
        for (0..n_lanes) |k| {
            if (caps[k].qsa_raw_ks[qi].ctx == null or caps[k].qsa_batch_beg < 0 or (caps[k].qsa_batch_mask & layer_bit) == 0) {
                layer_batched = false;
                break;
            }
        }
        if (!layer_batched) continue;

        const raw_k_all = caps[0].qsa_raw_ks[qi];
        const rsh = mlx.getShape(raw_k_all);

        var lane_rem: [max_group_lanes]c_int = @splat(0);
        var lane_n_new: [max_group_lanes]c_int = @splat(0);
        var lane_prev_cap: [max_group_lanes]c_int = @splat(0);
        var lane_flushed_pend: [max_group_lanes]bool = @splat(false);

        const use_batch_tail = attn.qsaBatchTailCommitEnabled() and mlx.streamIsGpu(s) and ratio >= 2 and
            mlx.mlx_array_dtype(raw_k_all) == .bfloat16 and blk_bt: {
            for (0..n_lanes) |k_bt| {
                const ql_bt = &trunk_slots[k_bt].qsa_layers[li];
                if (ql_bt.raw_tail.ctx != null and mlx.mlx_array_dtype(ql_bt.raw_tail) != .bfloat16) break :blk_bt false;
            }
            break :blk_bt true;
        };

        if (use_batch_tail) {
            var qsa_ptrs: [max_group_lanes]*attn.QsaSlotLayer = undefined;
            var qsa_begs: [max_group_lanes]c_int = undefined;
            for (0..n_lanes) |k| {
                const ql = &trunk_slots[k].qsa_layers[li];
                lane_prev_cap[k] = ql.pooled_cap;
                if (ql.pending_k_len > 0) {
                    try attn.flushQsaPending(c, aw, ql, s);
                    lane_flushed_pend[k] = true;
                }
                qsa_ptrs[k] = ql;
                qsa_begs[k] = caps[k].qsa_batch_beg;
            }
            try attn.commitQsaTailsAndBlocksBatch(
                c,
                aw,
                qsa_ptrs[0..n_lanes],
                raw_k_all,
                qsa_begs[0..n_lanes],
                lane_path_lens[0..n_lanes],
                lane_n_new[0..n_lanes],
                lane_rem[0..n_lanes],
                s,
            );
        } else {
            var full_k_parts: [max_group_lanes]Array = @splat(.{ .ctx = null });
            defer for (0..n_lanes) |k_f| cmm.freeArr(&full_k_parts[k_f]);
            var blk_lanes: [max_group_lanes]usize = @splat(0);
            var blk_n_new: [max_group_lanes]c_int = @splat(0);
            var blk_nb: [max_group_lanes]c_int = @splat(0);
            var n_blk_lanes: usize = 0;
            var total_blocks: c_int = 0;

            for (0..n_lanes) |k| {
                const ql = &trunk_slots[k].qsa_layers[li];
                lane_prev_cap[k] = ql.pooled_cap;
                if (ql.pending_k_len > 0) {
                    try attn.flushQsaPending(c, aw, ql, s);
                    lane_flushed_pend[k] = true;
                }
                const prev_qsa_hist = ql.hist_len;
                const qb = caps[k].qsa_batch_beg;
                const l_c = lane_path_lens[k];

                var rk_kept = mlx.mlx_array_new();
                defer cmm.freeArr(&rk_kept);
                try mlx.check(mlx.mlx_slice(&rk_kept, raw_k_all, &[_]c_int{ 0, qb, 0 }, 3, &[_]c_int{ 1, qb + l_c, rsh[2] }, 3, &st3, 3, s));

                const had_tail = ql.raw_tail.ctx != null;
                const tail_len: c_int = if (had_tail) mlx.getShape(ql.raw_tail)[1] else 0;
                var cat_k: Array = if (had_tail) try concatSeq(ql.raw_tail, rk_kept, 1, s) else .{ .ctx = null };
                defer cmm.freeArr(&cat_k);
                const cat_src: Array = if (had_tail) cat_k else rk_kept;
                const cat_len: c_int = tail_len + l_c;
                const n_new: c_int = @divTrunc(cat_len, ratio);
                const rem: c_int = @rem(cat_len, ratio);
                lane_n_new[k] = n_new;
                lane_rem[k] = rem;

                if (n_new > 0) {
                    if (rem == 0) {
                        if (had_tail) {
                            full_k_parts[n_blk_lanes] = cat_k;
                            cat_k = .{ .ctx = null };
                        } else {
                            full_k_parts[n_blk_lanes] = rk_kept;
                            rk_kept = .{ .ctx = null };
                        }
                    } else {
                        var fk = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(fk);
                        try mlx.check(mlx.mlx_slice(&fk, cat_src, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_new * ratio, idx_hd }, 3, &st3, 3, s));
                        full_k_parts[n_blk_lanes] = fk;
                    }
                    blk_lanes[n_blk_lanes] = k;
                    blk_n_new[n_blk_lanes] = n_new;
                    blk_nb[n_blk_lanes] = ql.pooledCount();
                    n_blk_lanes += 1;
                    total_blocks += n_new;
                }

                if (rem > 0) {
                    if (n_new == 0 and had_tail) {
                        cmm.freeArr(&ql.raw_tail);
                        ql.raw_tail = cat_k;
                        cat_k = .{ .ctx = null };
                    } else if (n_new == 0) {
                        var owned_tail = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(owned_tail);
                        try mlx.check(mlx.mlx_contiguous(&owned_tail, rk_kept, true, s));
                        cmm.freeArr(&ql.raw_tail);
                        ql.raw_tail = owned_tail;
                    } else {
                        var tail = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(tail);
                        try mlx.check(mlx.mlx_slice(&tail, cat_src, &[_]c_int{ 0, n_new * ratio, 0 }, 3, &[_]c_int{ 1, cat_len, idx_hd }, 3, &st3, 3, s));
                        var owned_tail = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(owned_tail);
                        try mlx.check(mlx.mlx_contiguous(&owned_tail, tail, true, s));
                        cmm.freeArr(&ql.raw_tail);
                        ql.raw_tail = owned_tail;
                    }
                } else {
                    cmm.freeArr(&ql.raw_tail);
                }
                ql.hist_len = prev_qsa_hist + l_c;
            }

            if (n_blk_lanes > 0) {
                // Sort by (n_new != 1, nb_cached) so `n_new == 1` lanes sharing `nb_cached` are contiguous.
                var order: [max_group_lanes]usize = undefined;
                for (0..n_blk_lanes) |oi| order[oi] = oi;
                var si: usize = 1;
                while (si < n_blk_lanes) : (si += 1) {
                    const key_idx = order[si];
                    const key_multi = blk_n_new[key_idx] != 1;
                    const key_nb = blk_nb[key_idx];
                    var sj: usize = si;
                    while (sj > 0) {
                        const prev_idx = order[sj - 1];
                        const prev_multi = blk_n_new[prev_idx] != 1;
                        const prev_nb = blk_nb[prev_idx];
                        const gt = if (prev_multi != key_multi) prev_multi else prev_nb > key_nb;
                        if (!gt) break;
                        order[sj] = prev_idx;
                        sj -= 1;
                    }
                    order[sj] = key_idx;
                }

                var all_full_k_own: Array = .{ .ctx = null };
                defer cmm.freeArr(&all_full_k_own);
                const all_full_k: Array = if (n_blk_lanes == 1)
                    full_k_parts[0]
                else blk_cat: {
                    var ordered_parts: [max_group_lanes]Array = undefined;
                    for (0..n_blk_lanes) |oi| ordered_parts[oi] = full_k_parts[order[oi]];
                    const vec = mlx.mlx_vector_array_new_data(&ordered_parts, n_blk_lanes);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    all_full_k_own = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_concatenate_axis(&all_full_k_own, vec, 1, s));
                    break :blk_cat all_full_k_own;
                };

                var kb4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kb4);
                try mlx.check(mlx.mlx_reshape(&kb4, all_full_k, &[_]c_int{ 1, total_blocks, ratio, idx_hd }, 4, s));

                var kf32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(kf32);
                try mlx.check(mlx.mlx_astype(&kf32, kb4, .float32, s));
                var mean32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mean32);
                try mlx.check(mlx.mlx_mean_axis(&mean32, kf32, 2, false, s));
                var mean_bf = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(mean_bf);
                try mlx.check(mlx.mlx_astype(&mean_bf, mean32, .bfloat16, s));

                const normed_all = try cmm.rmsNorm(mean_bf, aw.idx_k_norm, c.rms_norm_eps, s);
                defer _ = mlx.mlx_array_free(normed_all);

                var blk_off: c_int = 0;
                var oi: usize = 0;
                while (oi < n_blk_lanes) {
                    const idx0 = order[oi];
                    const nn0 = blk_n_new[idx0];
                    const nb0 = blk_nb[idx0];
                    if (nn0 == 1 and rope_dims > 0) {
                        var oj: usize = oi + 1;
                        while (oj < n_blk_lanes and blk_n_new[order[oj]] == 1 and blk_nb[order[oj]] == nb0) : (oj += 1) {}
                        const run_cnt = oj - oi;
                        const run_c: c_int = @intCast(run_cnt);

                        var run_norm_own: Array = .{ .ctx = null };
                        defer cmm.freeArr(&run_norm_own);
                        const run_norm: Array = if (blk_off == 0 and run_c == total_blocks)
                            normed_all
                        else blk_rn: {
                            run_norm_own = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&run_norm_own, normed_all, &[_]c_int{ 0, blk_off, 0 }, 3, &[_]c_int{ 1, blk_off + run_c, idx_hd }, 3, &st3, 3, s));
                            break :blk_rn run_norm_own;
                        };

                        var rn4 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(rn4);
                        try mlx.check(mlx.mlx_reshape(&rn4, run_norm, &[_]c_int{ run_c, 1, 1, idx_hd }, 4, s));

                        var roped4 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(roped4);
                        try mlx.check(mlx.mlx_fast_rope(&roped4, rn4, rope_dims, false, rope_base, @floatFromInt(ratio), nb0, none_freqs, s));

                        if (run_cnt == 1) {
                            var np1 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(np1);
                            try mlx.check(mlx.mlx_reshape(&np1, roped4, &[_]c_int{ 1, 1, idx_hd }, 3, s));
                            try trunk_slots[blk_lanes[idx0]].qsa_layers[li].appendPooled(np1, s);
                        } else {
                            var roped3 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(roped3);
                            try mlx.check(mlx.mlx_reshape(&roped3, roped4, &[_]c_int{ run_c, 1, idx_hd }, 3, s));
                            var r_vec = mlx.mlx_vector_array_new();
                            defer _ = mlx.mlx_vector_array_free(r_vec);
                            try mlx.check(mlx.mlx_split(&r_vec, roped3, run_c, 0, s));
                            for (0..run_cnt) |ri| {
                                var np_k = mlx.mlx_array_new();
                                defer _ = mlx.mlx_array_free(np_k);
                                try mlx.check(mlx.mlx_vector_array_get(&np_k, r_vec, ri));
                                try trunk_slots[blk_lanes[order[oi + ri]]].qsa_layers[li].appendPooled(np_k, s);
                            }
                        }
                        blk_off += run_c;
                        oi = oj;
                    } else {
                        var norm_i_own: Array = .{ .ctx = null };
                        defer cmm.freeArr(&norm_i_own);
                        const norm_i: Array = if (blk_off == 0 and nn0 == total_blocks)
                            normed_all
                        else blk_ni: {
                            norm_i_own = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_slice(&norm_i_own, normed_all, &[_]c_int{ 0, blk_off, 0 }, 3, &[_]c_int{ 1, blk_off + nn0, idx_hd }, 3, &st3, 3, s));
                            break :blk_ni norm_i_own;
                        };
                        const new_pooled_i = try ropePooledBlocks(norm_i, rope_dims, c.rope_theta, 0, nb0, ratio, s);
                        defer _ = mlx.mlx_array_free(new_pooled_i);
                        try trunk_slots[blk_lanes[idx0]].qsa_layers[li].appendPooled(new_pooled_i, s);
                        blk_off += nn0;
                        oi += 1;
                    }
                }
            }
        }

        for (0..n_lanes) |k| {
            const ql = &trunk_slots[k].qsa_layers[li];
            const w_k = &trunk_slots[k].round_writes;
            if (ql.pooled_cap != lane_prev_cap[k] or lane_flushed_pend[k]) {
                try ql.putHeld(w_k, m.allocator, trunk_when);
            } else {
                if (lane_rem[k] > 0) try w_k.put(m.allocator, ql.raw_tail, trunk_when);
                if (lane_n_new[k] > 0) {
                    if (ql.pooled_buf.ctx != null) {
                        try w_k.put(m.allocator, ql.pooled_buf, trunk_when);
                    } else if (ql.pooled.ctx != null) {
                        try w_k.put(m.allocator, ql.pooled, trunk_when);
                    }
                }
            }
        }
        committed_mask |= layer_bit;
    }
    return committed_mask;
}

fn updateBatCacheFromGroupCommit(
    m: *load_mod.LoadedModel,
    caches: []const abi.Handle,
    cache_ops: *const abi.CacheOps,
    n_lanes: usize,
    all_full_accept: bool,
    all_root_accept: bool,
    fin_convs: []const Array,
    fin_ssms: []const Array,
    root_ssms: []const Array,
    conv_inputs: []const Array,
    eval_batch: *CommitEvalBatch,
    s: Stream,
) !void {
    if (!groupGdnBatCacheEnabled() or n_lanes > gdn.max_bat_cache_batch) return;
    const sc_mut = &m.gdn_scratch;
    var gi: usize = 0;
    for (m.layers, 0..) |*ly, li| {
        if (ly.attn != .linear) continue;
        defer gi += 1;
        const layer_u32: u32 = @intCast(li);
        if (@as(usize, layer_u32) >= gdn.max_bat_cache_layers) continue;
        if (gi >= fin_convs.len) {
            sc_mut.invalidateBatLayer(layer_u32);
            continue;
        }

        var next_conv_bat: Array = .{ .ctx = null };
        var next_ssm_bat: Array = .{ .ctx = null };
        errdefer {
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
        }

        if (all_full_accept and fin_convs[gi].ctx != null and fin_ssms[gi].ctx != null) {
            next_conv_bat = try cmm.cloneArr(fin_convs[gi]);
            next_ssm_bat = try cmm.cloneArr(fin_ssms[gi]);
        } else if (all_root_accept and root_ssms[gi].ctx != null and conv_inputs[gi].ctx != null) {
            const ci_sh = mlx.getShape(conv_inputs[gi]);
            if (ci_sh.len == 3 and ci_sh[0] == @as(c_int, @intCast(n_lanes)) and ci_sh[1] >= 4) {
                var sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, conv_inputs[gi], &[_]c_int{ 0, 1, 0 }, 3, &[_]c_int{ @intCast(n_lanes), 4, ci_sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                next_conv_bat = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&next_conv_bat, sl, false, s));
                next_ssm_bat = try cmm.cloneArr(root_ssms[gi]);
            }
        }

        if (next_conv_bat.ctx == null or next_ssm_bat.ctx == null) {
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
            sc_mut.invalidateBatLayer(layer_u32);
            continue;
        }

        var next_conv_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null);
        var next_ssm_ctxs: [gdn.max_bat_cache_batch]?*anyopaque = @splat(null);
        var ctxs_ok = true;
        for (0..n_lanes) |k| {
            const c_ctx = cache_ops.state(caches[k], layer_u32, .conv).ctx;
            const s_ctx = cache_ops.state(caches[k], layer_u32, .ssm).ctx;
            if (c_ctx == null or s_ctx == null) {
                ctxs_ok = false;
                break;
            }
            next_conv_ctxs[k] = c_ctx;
            next_ssm_ctxs[k] = s_ctx;
        }
        if (!ctxs_ok) {
            cmm.freeArr(&next_conv_bat);
            cmm.freeArr(&next_ssm_bat);
            sc_mut.invalidateBatLayer(layer_u32);
            continue;
        }

        if (gdnSkipSliceEvalEnabled()) {
            const pair = [_]Array{ next_conv_bat, next_ssm_bat };
            try eval_batch.appendSlice(m.allocator, &pair);
        }

        var old_conv: Array = .{ .ctx = null };
        var old_ssm: Array = .{ .ctx = null };
        {
            _ = std.c.pthread_mutex_lock(&sc_mut.bat_mu);
            defer _ = std.c.pthread_mutex_unlock(&sc_mut.bat_mu);
            const bc = try sc_mut.ensureBatCacheLocked();
            const entry = &bc[@intCast(layer_u32)];
            old_conv = entry.conv_bat;
            old_ssm = entry.ssm_bat;
            entry.conv_bat = next_conv_bat;
            next_conv_bat = .{ .ctx = null };
            entry.conv_b = n_lanes;
            entry.conv_ctxs = next_conv_ctxs;
            entry.ssm_bat = next_ssm_bat;
            next_ssm_bat = .{ .ctx = null };
            entry.ssm_b = n_lanes;
            entry.ssm_ctxs = next_ssm_ctxs;
        }
        cmm.freeArr(&old_conv);
        cmm.freeArr(&old_ssm);
    }
}

pub fn draftFinishGroup(
    m: *load_mod.LoadedModel,
    mw: ?*const MtpWeights,
    trunk_slots: []*model_mod.SlotState,
    mtp_slots: []*MtpSlotState,
    accepted: []const u32,
    outs: []abi.ForwardOut,
) !void {
    const n_lanes = accepted.len;
    if (n_lanes == 1) {
        clearLazyGdnCommitForModel(@intFromPtr(m));
        if (gdnBatCacheAnyEnabled()) invalidateAllBatLayers(&m.gdn_scratch, m.layers);
        return draftFinish(m, mw, trunk_slots[0], mtp_slots[0], accepted[0], &outs[0]);
    }
    const prev_ms_grp_fin = cmm.setMultiStreamGroup(true);
    defer _ = cmm.setMultiStreamGroup(prev_ms_grp_fin);

    const use_bat_cache_grp = groupGdnBatCacheEnabled() and n_lanes <= gdn.max_bat_cache_batch;
    const use_bat_gdn_commit = groupGdnBatchCommitEnabled() and n_lanes >= 2 and n_lanes <= gdn.max_bat_cache_batch and mlx.streamIsGpu(m.s);
    const n_lin = m.config.linearLayerCount();
    const keep_bat_caps = (use_bat_cache_grp or use_bat_gdn_commit) and n_lin <= max_verify_lin;
    var bat_fin_convs: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_fin_ssms: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_root_ssms: [max_verify_lin]Array = @splat(.{ .ctx = null });
    var bat_conv_ins: [max_verify_lin]Array = @splat(.{ .ctx = null });
    defer if (use_bat_cache_grp and n_lin <= max_verify_lin) {
        for (0..n_lin) |gi_f| {
            cmm.freeArr(&bat_fin_convs[gi_f]);
            cmm.freeArr(&bat_fin_ssms[gi_f]);
            cmm.freeArr(&bat_root_ssms[gi_f]);
            cmm.freeArr(&bat_conv_ins[gi_f]);
        }
    };
    var bat_caches: [max_group_lanes]abi.Handle = undefined;
    var bat_cops: ?*const abi.CacheOps = null;
    var path_lens_i32: [max_group_lanes]i32 = @splat(1);
    var all_full_accept = false;
    var all_root_accept = false;
    var all_open_bat_ok = false;
    var gdn_persist_cap: usize = 0;
    var gdn_persist_gen: u64 = 0;
    var gdn_persist_rows: [max_group_lanes]i32 = @splat(0);
    var is_persist_gdn = false;
    var ple_persist_rows: [max_group_lanes]i32 = @splat(0);
    var ple_persist_ok = false;
    var planner_t0_ns: u64 = 0;
    var planner_w: u8 = 0;
    var planner_repacked = false;
    if (group_planner.isAutoPlannerEnabled()) {
        if (mtp_slots[0].open_verify) |*open0_pl| {
            if (open0_pl.group_t0_ns > 0 and open0_pl.group_target_w >= group_planner.min_width and open0_pl.group_target_w <= group_planner.max_width) {
                var pl_ok = true;
                var pl_rep = open0_pl.group_repacked;
                for (1..n_lanes) |k_pl| {
                    if (mtp_slots[k_pl].open_verify) |*ok_pl| {
                        if (ok_pl.group_t0_ns != open0_pl.group_t0_ns or ok_pl.group_target_w != open0_pl.group_target_w) {
                            pl_ok = false;
                            break;
                        }
                        if (ok_pl.group_repacked) pl_rep = true;
                    } else {
                        pl_ok = false;
                        break;
                    }
                }
                if (pl_ok) {
                    planner_t0_ns = open0_pl.group_t0_ns;
                    planner_w = open0_pl.group_target_w;
                    planner_repacked = pl_rep;
                }
            }
        }
    }
    if (keep_bat_caps) {
        if (mtp_slots[0].open_verify) |*open0| {
            const cap0_p = &open0.verify_cap;
            const pg_cap_ok = cap0_p.gdn_persist_cap >= @as(c_int, @intCast(n_lanes));
            if (!open0.already_committed and (cap0_p.gdn_batch_lane == 0 or pg_cap_ok)) {
                var all_open_ok = true;
                var all_pg_ok = pg_cap_ok;
                all_full_accept = true;
                all_root_accept = true;
                for (0..n_lanes) |k| {
                    if (mtp_slots[k].open_verify) |*ok_ref| {
                        const lane_ok = if (pg_cap_ok)
                            (ok_ref.verify_cap.gdn_persist_cap == cap0_p.gdn_persist_cap and
                                ok_ref.verify_cap.gdn_persist_gen == cap0_p.gdn_persist_gen and
                                ok_ref.verify_cap.gdn_persist_row >= 0 and
                                ok_ref.verify_cap.gdn_persist_row < cap0_p.gdn_persist_cap)
                        else
                            (ok_ref.verify_cap.gdn_batch_lane == @as(c_int, @intCast(k)));
                        if (ok_ref.already_committed or ok_ref.cache_ops != open0.cache_ops or
                            !lane_ok or
                            1 + accepted[k] > ok_ref.effectiveTreeLen())
                        {
                            all_open_ok = false;
                            break;
                        }
                        bat_caches[k] = ok_ref.cache;
                        path_lens_i32[k] = @intCast(1 + accepted[k]);
                        if (pg_cap_ok) {
                            gdn_persist_rows[k] = ok_ref.verify_cap.gdn_persist_row;
                        } else {
                            all_pg_ok = false;
                        }
                        if (1 + accepted[k] != ok_ref.tree.len) all_full_accept = false;
                        if (accepted[k] != 0) all_root_accept = false;
                    } else {
                        all_open_ok = false;
                        break;
                    }
                }
                if (all_open_ok) {
                    const expected_b0: c_int = if (all_pg_ok) cap0_p.gdn_persist_cap else @intCast(n_lanes);
                    if (n_lin == 0 or cap0_p.gdn_conv_inputs[0].ctx == null) {
                        all_open_ok = false;
                    } else {
                        const ci0_sh = mlx.getShape(cap0_p.gdn_conv_inputs[0]);
                        if (ci0_sh.len == 0 or ci0_sh[0] != expected_b0) {
                            all_open_ok = false;
                        }
                    }
                }
                if (all_open_ok and (use_bat_gdn_commit or all_full_accept or all_root_accept)) {
                    bat_cops = open0.cache_ops;
                    all_open_bat_ok = true;
                    if (all_pg_ok) {
                        is_persist_gdn = true;
                        gdn_persist_cap = @intCast(cap0_p.gdn_persist_cap);
                        gdn_persist_gen = cap0_p.gdn_persist_gen;
                    }
                } else {
                    all_full_accept = false;
                    all_root_accept = false;
                }
            }
        }
    }
    if (groupPersistPleEnabled()) {
        if (mtp_slots[0].open_verify) |*open0_p| {
            const pcap0 = &open0_p.verify_cap;
            if (!open0_p.already_committed and pcap0.ple_persist_cap >= @as(c_int, @intCast(n_lanes)) and
                pcap0.ple_batch_gvn.ctx != null and
                mlx.getShape(pcap0.ple_batch_gvn)[0] == @as(c_int, @intCast(n_lanes)))
            {
                var ok_ple = true;
                for (0..n_lanes) |k| {
                    if (mtp_slots[k].open_verify) |*ok_ref| {
                        if (ok_ref.already_committed or
                            ok_ref.verify_cap.ple_persist_cap != pcap0.ple_persist_cap or
                            ok_ref.verify_cap.ple_persist_gen != pcap0.ple_persist_gen or
                            ok_ref.verify_cap.ple_persist_row < 0 or
                            ok_ref.verify_cap.ple_persist_row >= pcap0.ple_persist_cap or
                            ok_ref.verify_cap.ple_batch_lane != @as(i32, @intCast(k)) or
                            1 + accepted[k] > ok_ref.effectiveTreeLen())
                        {
                            ok_ple = false;
                            break;
                        }
                        ple_persist_rows[k] = ok_ref.verify_cap.ple_persist_row;
                        path_lens_i32[k] = @intCast(1 + accepted[k]);
                    } else {
                        ok_ple = false;
                        break;
                    }
                }
                ple_persist_ok = ok_ple;
            }
        }
    }

    var eval_batch: CommitEvalBatch = .{};
    defer eval_batch.deinit(m.allocator);
    var gdn_bat_committed = false;
    if (all_open_bat_ok) {
        const cap0 = &mtp_slots[0].open_verify.?.verify_cap;
        const expected_b0: c_int = if (is_persist_gdn) @intCast(gdn_persist_cap) else @intCast(n_lanes);
        if (use_bat_gdn_commit and bat_cops != null and n_lin > 0 and
            cap0.gdn_root_ssms[0].ctx != null and
            (cap0.gdn_final_ssms[0].ctx != null or (cap0.gdn_no_root and groupGdnLazyCommitEnabled())) and
            cap0.gdn_preworks[0].k.ctx != null and cap0.gdn_conv_inputs[0].ctx != null and
            mlx.getShape(cap0.gdn_conv_inputs[0])[0] == expected_b0)
        {
            var lazy_allowed_fin = groupGdnLazyCommitEnabled() and lazyCapInputsAvailable(cap0, n_lin);
            if (is_persist_gdn and !lazy_allowed_fin and cap0.gdn_conv_inputs[n_lin - 1].ctx != null) {
                try mlx.check(mlx.mlx_array_eval(cap0.gdn_conv_inputs[n_lin - 1]));
                lazy_allowed_fin = groupGdnLazyCommitEnabled() and lazyCapInputsAvailable(cap0, n_lin);
            }
            if (!is_persist_gdn or lazy_allowed_fin) {
                try commitGroupGdnBatched(
                    m,
                    trunk_slots[0..n_lanes],
                    mtp_slots[0..n_lanes],
                    bat_caches[0..n_lanes],
                    bat_cops.?,
                    n_lanes,
                    path_lens_i32[0..n_lanes],
                    all_full_accept,
                    all_root_accept,
                    cap0.gdn_no_root,
                    cap0.gdn_final_convs[0..n_lin],
                    cap0.gdn_final_ssms[0..n_lin],
                    cap0.gdn_root_ssms[0..n_lin],
                    cap0.gdn_preworks[0..n_lin],
                    cap0.gdn_conv_inputs[0..n_lin],
                    lazy_allowed_fin,
                    if (is_persist_gdn) gdn_persist_cap else 0,
                    if (is_persist_gdn) gdn_persist_gen else 0,
                    if (is_persist_gdn) gdn_persist_rows[0..n_lanes] else &.{},
                    &eval_batch,
                    m.s,
                );
                gdn_bat_committed = true;
            }
        } else if (use_bat_cache_grp and !is_persist_gdn and (all_full_accept or all_root_accept)) {
            for (0..n_lin) |gi_c| {
                if (cap0.gdn_final_convs[gi_c].ctx != null) bat_fin_convs[gi_c] = try cmm.cloneArr(cap0.gdn_final_convs[gi_c]);
                if (cap0.gdn_final_ssms[gi_c].ctx != null) bat_fin_ssms[gi_c] = try cmm.cloneArr(cap0.gdn_final_ssms[gi_c]);
                if (!cap0.gdn_no_root and cap0.gdn_root_ssms[gi_c].ctx != null) bat_root_ssms[gi_c] = try cmm.cloneArr(cap0.gdn_root_ssms[gi_c]);
                if (cap0.gdn_conv_inputs[gi_c].ctx != null) bat_conv_ins[gi_c] = try cmm.cloneArr(cap0.gdn_conv_inputs[gi_c]);
            }
        }
    }
    const ple_bat_committed = if (ple_persist_ok)
        try commitGroupPleBatched(
            m,
            trunk_slots[0..n_lanes],
            &mtp_slots[0].open_verify.?.verify_cap,
            ple_persist_rows[0..n_lanes],
            path_lens_i32[0..n_lanes],
            &eval_batch,
            m.s,
        )
    else
        false;
    for (0..n_lanes) |k| {
        try draftFinishWithEvalBatchOpts2(m, mw, trunk_slots[k], mtp_slots[k], accepted[k], &outs[k], &eval_batch, gdn_bat_committed, ple_bat_committed);
    }
    if (use_bat_cache_grp and !gdn_bat_committed) {
        if (bat_cops) |cops| {
            try updateBatCacheFromGroupCommit(
                m,
                bat_caches[0..n_lanes],
                cops,
                n_lanes,
                all_full_accept,
                all_root_accept,
                bat_fin_convs[0..n_lin],
                bat_fin_ssms[0..n_lin],
                bat_root_ssms[0..n_lin],
                bat_conv_ins[0..n_lin],
                &eval_batch,
                m.s,
            );
        } else {
            invalidateAllBatLayers(&m.gdn_scratch, m.layers);
        }
    }
    eval_batch.flush();
    if (group_planner.isAutoPlannerEnabled() and planner_t0_ns > 0 and
        planner_w >= group_planner.min_width and planner_w <= group_planner.max_width)
    {
        const elapsed_ns = mtpProfNowNs() -| planner_t0_ns;
        const round_ms: f32 = @as(f32, @floatFromInt(elapsed_ns)) / 1e6;
        var acc_sum: u32 = 0;
        for (0..n_lanes) |k_acc| acc_sum += 1 + accepted[k_acc];
        const first_seen_fin = group_planner.markShapeSeenGlobal(n_lanes, planner_w);
        group_planner.recordGlobalRound(n_lanes, planner_w, round_ms, acc_sum, first_seen_fin or planner_repacked);
    }
}

test "mtp: group width w16=1 and already_committed OpenRound safe empty deinit" {
    var cache: std.atomic.Value(i32) = .init(1);
    try std.testing.expectEqual(@as(usize, 1), cachedGroupBlockEnv(&cache, "MLX_SERVE_QWEN4_GROUP_W16", 2));
    var cap: VerifyCapture = undefined;
    try cap.initInPlace(0, 0);
    var open = OpenRound{
        .p0 = 123,
        .tree = TreeSpec.initLinear(&.{7}),
        .verify_stream = .{ .ctx = null },
        .verify_cap = cap,
        .cache = undefined,
        .cache_ops = undefined,
        .already_committed = true,
    };
    defer open.deinit();
    try std.testing.expect(open.already_committed);
    try std.testing.expectEqual(@as(usize, 1), open.tree.len);
}

test "mtp: EV controller plans optimal depth from acceptance EMAs and measured latency" {
    var acc: [12]f32 = ev_acc_init;
    var cost_ms: [13]f32 = @splat(0.0);
    var cost_n: [13]u32 = @splat(0);

    // Cold-start prior: E(3) > E(2) enough? Check monotonic token expectation
    try std.testing.expect(evExpectedTokens(&acc, 4) > evExpectedTokens(&acc, 3));
    evObserveCost(&cost_ms, &cost_n, 2, 18.0);
    evObserveCost(&cost_ms, &cost_n, 3, 21.0);
    try std.testing.expectApproxEqAbs(@as(f32, 18.0), cost_ms[2], 1e-5);

    // High acceptance across deep positions + flat cost -> prefers deeper width
    for (0..8) |i| acc[i] = 0.92;
    for (1..7) |d| evObserveCost(&cost_ms, &cost_n, @intCast(d), 15.0 + @as(f32, @floatFromInt(d)) * 1.2);
    const d_deep = evPlanDepth(&acc, &cost_ms, &cost_n, 1, 6, 3, 1);
    try std.testing.expect(d_deep >= 4);

    // Steep cost cliff past d=2 + low tail acceptance -> drops to d=2
    // The cost EMA moves a quarter of the way per round, so the cliff is observed for 8 rounds.
    evObserveAccept(&acc, 6, 1, 0.6);
    for (0..8) |_| {
        evObserveCost(&cost_ms, &cost_n, 3, 24.0);
        evObserveCost(&cost_ms, &cost_n, 4, 29.0);
        evObserveCost(&cost_ms, &cost_n, 5, 34.0);
        evObserveCost(&cost_ms, &cost_n, 6, 39.0);
    }
    const d_low = evPlanDepth(&acc, &cost_ms, &cost_n, 1, 6, 4, 2);
    try std.testing.expect(d_low <= 3);
}

test "mtp: PendingObserve queue clears cleanly and mtpDeferObserveEnabled defaults false" {
    if (std.c.getenv("MLX_SERVE_QWEN4_MTP_DEFER_OBSERVE") == null) {
        try std.testing.expect(!mtpDeferObserveEnabled());
        g_mtp_defer_observe_flag.store(0, .monotonic);
    }
    var ms: MtpSlotState = .{};
    try std.testing.expectEqual(@as(u8, 0), ms.pending_obs_len);
    ms.pending_obs[0] = .{ .offset = 17724, .seq_len = 1 };
    ms.pending_obs_len = 1;
    ms.clearPendingObserve();
    try std.testing.expectEqual(@as(u8, 0), ms.pending_obs_len);
    ms.pending_obs_len = 2;
    ms.reset();
    try std.testing.expectEqual(@as(u8, 0), ms.pending_obs_len);
}

test "mtp: configuredTreeWidths supports 8 levels and win_parents ancestor walk matches depth-5 tree" {
    const def_w = configuredTreeWidths();
    try std.testing.expectEqual([8]u32{ 2, 3, 2, 0, 0, 0, 0, 0 }, def_w);

    // Depth-5 tree with M=12 window nodes: root 0 -> L1(1,2) -> L2(3,4) -> L3(5,6) -> L4(7,8,9) -> L5(10,11)
    const parents = [_]i32{ -1, 0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 9 };
    var anc_masks: [12]u32 = @splat(0);
    for (0..12) |idx| {
        var mask: u32 = 0;
        var cur: i32 = @intCast(idx);
        while (cur >= 0) {
            mask |= (@as(u32, 1) << @intCast(cur));
            cur = parents[@intCast(cur)];
        }
        anc_masks[idx] = mask;
    }
    // Node 11 at depth 5 has path [0, 2, 4, 6, 9, 11]
    const want_11: u32 = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 9) | (1 << 11);
    try std.testing.expectEqual(want_11, anc_masks[11]);
    // Node 10 at depth 5 has path [0, 1, 3, 5, 7, 10]
    const want_10: u32 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 10);
    try std.testing.expectEqual(want_10, anc_masks[10]);
}

test "mtp: Wave 12B flags default OFF and rightPadRaggedTrees pads ragged linear chains cleanly" {
    if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_PERSIST_GDN") == null) {
        g_group_persist_gdn_flag.store(0, .monotonic);
        try std.testing.expect(!groupPersistGdnEnabled());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_PERSIST_PLE") == null) {
        g_group_persist_ple_flag.store(0, .monotonic);
        try std.testing.expect(!groupPersistPleEnabled());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_RAGGED_PAD") == null) {
        g_group_ragged_pad_flag.store(0, .monotonic);
        try std.testing.expect(!groupRaggedPadEnabled());
    }

    const prev_flag = g_group_ragged_pad_flag.load(.monotonic);
    defer g_group_ragged_pad_flag.store(prev_flag, .monotonic);

    // Disabled -> no-op
    g_group_ragged_pad_flag.store(1, .monotonic);
    var trees_off = [_]TreeSpec{
        TreeSpec.initLinear(&.{ 10, 11, 12, 13 }),
        TreeSpec.initLinear(&.{ 20, 21 }),
    };
    var orig_off = [_]usize{ 0, 0 };
    try std.testing.expect(!rightPadRaggedTrees(&trees_off, &orig_off));
    try std.testing.expectEqualSlices(usize, &.{ 4, 2 }, &orig_off);
    try std.testing.expectEqual(@as(usize, 2), trees_off[1].len);

    // Enabled -> right-pads shorter chains with dummy token 0 up to max_w (<= 8)
    g_group_ragged_pad_flag.store(2, .monotonic);
    var trees_on = [_]TreeSpec{
        TreeSpec.initLinear(&.{ 10, 11, 12, 13 }),
        TreeSpec.initLinear(&.{ 20, 21 }),
        TreeSpec.initLinear(&.{ 30, 31, 32 }),
    };
    var orig_on = [_]usize{ 0, 0, 0 };
    try std.testing.expect(rightPadRaggedTrees(&trees_on, &orig_on));
    try std.testing.expectEqualSlices(usize, &.{ 4, 2, 3 }, &orig_on);
    for (trees_on) |tr| {
        try std.testing.expectEqual(@as(usize, 4), tr.len);
        try std.testing.expect(tr.isLinearChain());
    }
    try std.testing.expectEqualSlices(u32, &.{ 20, 21, 0, 0 }, trees_on[1].tokens[0..4]);
    try std.testing.expectEqualSlices(u32, &.{ 30, 31, 32, 0 }, trees_on[2].tokens[0..4]);

    // Already uniform or max_w > 8 -> no-op
    var orig_u = [_]usize{ 0, 0, 0 };
    try std.testing.expect(!rightPadRaggedTrees(&trees_on, &orig_u));
    var trees_wide = [_]TreeSpec{
        TreeSpec.initLinear(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }),
        TreeSpec.initLinear(&.{ 1, 2 }),
    };
    var orig_wide = [_]usize{ 0, 0 };
    try std.testing.expect(!rightPadRaggedTrees(&trees_wide, &orig_wide));
    try std.testing.expectEqual(@as(usize, 2), trees_wide[1].len);
}

const mtp_test_c = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;

    fn makeBf16(seed: u64, shape: []const c_int, scale: f32, s: Stream) !Array {
        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_random_key(&rk, seed));
        const sc_lo = mlx.mlx_array_new_float(-scale);
        defer _ = mlx.mlx_array_free(sc_lo);
        const sc_hi = mlx.mlx_array_new_float(scale);
        defer _ = mlx.mlx_array_free(sc_hi);
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_random_uniform(&f, sc_lo, sc_hi, shape.ptr, shape.len, .float32, rk, s));
        var bf = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, f, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(bf));
        return bf;
    }

    fn makeHint8(seed: u64, rows: c_int, cols: c_int, scale: f32, s: Stream) !LinearWeight {
        const w_bf = try makeBf16(seed, &[_]c_int{ rows, cols }, scale, s);
        defer _ = mlx.mlx_array_free(w_bf);
        const fmt = tnx.hint8Format(@intCast(cols)).?;
        const q = try tnx.quantizeI8(w_bf, fmt, .w, s);
        const ev = [_]Array{ q.q, q.s };
        const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
        defer _ = mlx.mlx_vector_array_free(ev_v);
        try mlx.check(mlx.mlx_eval(ev_v));
        return .{ .hint8 = .{ .q = q.q, .s = q.s, .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) } };
    }

    fn makeHc(seed: u64, with_inject: bool, s: Stream) !hc.HcWeights {
        const norm_w = try makeBf16(seed + 1, &[_]c_int{ 4, 2048 }, 0.3, s);
        errdefer _ = mlx.mlx_array_free(norm_w);
        var dn = try makeHint8(seed + 2, 256, 8192, 0.04, s);
        errdefer dn.deinit();
        var up = try makeHint8(seed + 3, 8192, 256, 0.04, s);
        errdefer up.deinit();
        const inj: ?LinearWeight = if (with_inject) .{ .bf16 = try makeBf16(seed + 4, &[_]c_int{ 8192, 4 }, 0.05, s) } else null;
        var out = hc.HcWeights{ .norm_w = norm_w, .down = dn, .up = up, .inject = inj };
        errdefer out.deinit();
        try hc.prepareUpJhs(&out, 4, 2048, s);
        if (out.up_jhs_q.ctx != null) {
            const ev = [_]Array{ out.up_jhs_q, out.up_jhs_s };
            const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
            defer _ = mlx.mlx_vector_array_free(ev_v);
            try mlx.check(mlx.mlx_eval(ev_v));
        }
        return out;
    }

    fn makeFullAttn(seed: u64, s: Stream) !attn.FullAttnWeights {
        const empty_lw: LinearWeight = .{ .bf16 = .{ .ctx = null } };
        var qkvi = try makeHint8(seed + 1, 9856, 2048, 0.04, s);
        errdefer qkvi.deinit();
        var o_proj = try makeHint8(seed + 2, 2048, 4096, 0.04, s);
        errdefer o_proj.deinit();
        const q_norm = try makeBf16(seed + 3, &[_]c_int{256}, 0.5, s);
        errdefer _ = mlx.mlx_array_free(q_norm);
        const k_norm = try makeBf16(seed + 4, &[_]c_int{256}, 0.5, s);
        errdefer _ = mlx.mlx_array_free(k_norm);
        const iqn = try makeBf16(seed + 5, &[_]c_int{128}, 0.5, s);
        errdefer _ = mlx.mlx_array_free(iqn);
        const ikn = try makeBf16(seed + 6, &[_]c_int{128}, 0.5, s);
        errdefer _ = mlx.mlx_array_free(ikn);
        return .{
            .q_proj = empty_lw,
            .k_proj = empty_lw,
            .v_proj = empty_lw,
            .o_proj = o_proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .idx_qk = empty_lw,
            .idx_q_norm = iqn,
            .idx_k_norm = ikn,
            .joined_qkvi = qkvi,
        };
    }

    fn makeMoe(seed: u64, e: c_int, s: Stream) !h8m.MoeWeights {
        const inter: c_int = 512;
        const k_dim: c_int = 2048;
        const router: LinearWeight = .{ .bf16 = try makeBf16(seed + 1, &[_]c_int{ k_dim, e }, 0.05, s) };
        errdefer @constCast(&router).deinit();
        const sg: LinearWeight = .{ .bf16 = .{ .ctx = null } };
        const su: LinearWeight = .{ .bf16 = .{ .ctx = null } };
        var sgu = try makeHint8(seed + 2, 1024, k_dim, 0.04, s);
        errdefer sgu.deinit();
        var sdn = try makeHint8(seed + 3, k_dim, inter, 0.04, s);
        errdefer sdn.deinit();
        const sgate: LinearWeight = .{ .bf16 = try makeBf16(seed + 4, &[_]c_int{ k_dim, 1 }, 0.05, s) };
        errdefer @constCast(&sgate).deinit();

        const fmt_k = tnx.hint8Format(@intCast(k_dim)).?;
        const fmt_i = tnx.hint8Format(@intCast(inter)).?;
        const gu_bf = try makeBf16(seed + 5, &[_]c_int{ e * 2 * inter, k_dim }, 0.04, s);
        defer _ = mlx.mlx_array_free(gu_bf);
        const q_gu = try tnx.quantizeI8(gu_bf, fmt_k, .w, s);
        errdefer {
            _ = mlx.mlx_array_free(q_gu.q);
            _ = mlx.mlx_array_free(q_gu.s);
        }
        const dn_bf = try makeBf16(seed + 6, &[_]c_int{ e * k_dim, inter }, 0.04, s);
        defer _ = mlx.mlx_array_free(dn_bf);
        const q_dn = try tnx.quantizeI8(dn_bf, fmt_i, .w, s);
        errdefer {
            _ = mlx.mlx_array_free(q_dn.q);
            _ = mlx.mlx_array_free(q_dn.s);
        }

        var gu_q3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gu_q3);
        try mlx.check(mlx.mlx_reshape(&gu_q3, q_gu.q, &[_]c_int{ e, 2 * inter, k_dim }, 3, s));
        _ = mlx.mlx_array_free(q_gu.q);

        var gu_s_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gu_s_t);
        try mlx.check(mlx.mlx_transpose(&gu_s_t, q_gu.s, s));
        _ = mlx.mlx_array_free(q_gu.s);
        var gu_s3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gu_s3);
        try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s_t, &[_]c_int{ e, 2 * inter, @divExact(k_dim, 256) }, 3, s));

        var dn_q3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dn_q3);
        try mlx.check(mlx.mlx_reshape(&dn_q3, q_dn.q, &[_]c_int{ e, k_dim, inter }, 3, s));
        _ = mlx.mlx_array_free(q_dn.q);

        var dn_s_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dn_s_t);
        try mlx.check(mlx.mlx_transpose(&dn_s_t, q_dn.s, s));
        _ = mlx.mlx_array_free(q_dn.s);
        var dn_s3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(dn_s3);
        try mlx.check(mlx.mlx_reshape(&dn_s3, dn_s_t, &[_]c_int{ e, k_dim, @divExact(inter, 256) }, 3, s));

        const ev = [_]Array{ gu_q3, gu_s3, dn_q3, dn_s3 };
        const ev_v = mlx.mlx_vector_array_new_data(&ev, ev.len);
        defer _ = mlx.mlx_vector_array_free(ev_v);
        try mlx.check(mlx.mlx_eval(ev_v));

        return .{
            .router = router,
            .routed = .{ .hint8 = .{ .gate_up_q = gu_q3, .gate_up_s = gu_s3, .down_q = dn_q3, .down_s = dn_s3 } },
            .shared_gate = sg,
            .shared_up = su,
            .shared_gate_up = sgu,
            .shared_down = sdn,
            .shared_expert_gate = sgate,
        };
    }

    fn makeGdn(seed: u64, s: Stream) !gdn.GdnWeights {
        const empty_lw: LinearWeight = .{ .bf16 = .{ .ctx = null } };
        var jq = try makeHint8(seed + 1, 12288, 2048, 0.04, s);
        errdefer jq.deinit();
        var jab: LinearWeight = .{ .bf16 = try makeBf16(seed + 2, &[_]c_int{ 2048, 64 }, 0.05, s) };
        errdefer jab.deinit();
        var out_p = try makeHint8(seed + 3, 2048, 4096, 0.04, s);
        errdefer out_p.deinit();
        const conv1d_w = try makeBf16(seed + 4, &[_]c_int{ 8192, 4, 1 }, 0.05, s);
        errdefer _ = mlx.mlx_array_free(conv1d_w);
        const a_log_bf = try makeBf16(seed + 5, &[_]c_int{32}, 0.2, s);
        errdefer _ = mlx.mlx_array_free(a_log_bf);
        var a_log = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(a_log);
        try mlx.check(mlx.mlx_astype(&a_log, a_log_bf, .float32, s));
        try mlx.check(mlx.mlx_array_eval(a_log));
        const dt_bias = try makeBf16(seed + 6, &[_]c_int{32}, 0.1, s);
        errdefer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try makeBf16(seed + 7, &[_]c_int{128}, 0.5, s);
        errdefer _ = mlx.mlx_array_free(norm_w);
        return .{
            .in_proj_qkv = empty_lw,
            .in_proj_z = empty_lw,
            .in_proj_a = empty_lw,
            .in_proj_b = empty_lw,
            .joined_qkvz = jq,
            .joined_ab = jab,
            .out_proj = out_p,
            .conv1d_w = conv1d_w,
            .a_log = a_log,
            .a_log_bf16 = a_log_bf,
            .dt_bias = dt_bias,
            .norm_w = norm_w,
        };
    }

    fn expectArrClose(a: Array, b: Array, tol: f32, s: Stream) !void {
        try std.testing.expectEqual(a.ctx != null, b.ctx != null);
        if (a.ctx == null) return;
        const ash = mlx.getShape(a);
        const bsh = mlx.getShape(b);
        try std.testing.expectEqualSlices(c_int, ash, bsh);
        var af = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(af);
        try mlx.check(mlx.mlx_astype(&af, a, .float32, s));
        var bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, b, .float32, s));
        var diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(diff);
        try mlx.check(mlx.mlx_subtract(&diff, af, bf, s));
        var adiff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(adiff);
        try mlx.check(mlx.mlx_abs(&adiff, diff, s));
        var mx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(mx);
        try mlx.check(mlx.mlx_max(&mx, adiff, false, s));
        try mlx.check(mlx.mlx_array_eval(mx));
        const ptr = mlx.mlx_array_data_float32(mx).?;
        try std.testing.expect(ptr[0] <= tol);
    }
};

test "qwen4_hint8: treeStaticEnabled defaults false and respects =0/=1 overrides" {
    const prev_flag = g_tree_static_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_TREE_STATIC")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_TREE_STATIC", prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_TREE_STATIC");
        }
        g_tree_static_flag.store(prev_flag, .monotonic);
    }

    _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_TREE_STATIC");
    g_tree_static_flag.store(0, .monotonic);
    try std.testing.expect(!treeStaticEnabled());

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_TREE_STATIC", "0", 1);
    g_tree_static_flag.store(0, .monotonic);
    try std.testing.expect(!treeStaticEnabled());

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_TREE_STATIC", "1", 1);
    g_tree_static_flag.store(0, .monotonic);
    try std.testing.expect(treeStaticEnabled());
}

test "mtp: sampled solo accept prefix, stop truncation, and env flags" {
    // 1. Env flags: df2FusedSoloSampledEnabled defaults true; buildProfEnabled defaults false.
    const prev_solo_flag = g_df2_fused_solo_flag.load(.monotonic);
    const prev_solo_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    const prev_bp_flag = g_verify_build_prof_flag.load(.monotonic);
    const prev_bp_env: ?[:0]const u8 = if (std.c.getenv("MLX_SERVE_QWEN4_BUILD_PROF")) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_solo_env) |sv| {
            _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO", sv.ptr, 1);
            std.testing.allocator.free(sv);
        } else {
            _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO");
        }
        g_df2_fused_solo_flag.store(prev_solo_flag, .monotonic);
        if (prev_bp_env) |bv| {
            _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_BUILD_PROF", bv.ptr, 1);
            std.testing.allocator.free(bv);
        } else {
            _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_BUILD_PROF");
        }
        g_verify_build_prof_flag.store(prev_bp_flag, .monotonic);
    }

    _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO");
    g_df2_fused_solo_flag.store(0, .monotonic);
    try std.testing.expect(df2FusedSoloSampledEnabled());
    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_DF2_FUSED_SOLO", "0", 1);
    g_df2_fused_solo_flag.store(0, .monotonic);
    try std.testing.expect(!df2FusedSoloSampledEnabled());

    _ = mtp_test_c.unsetenv("MLX_SERVE_QWEN4_BUILD_PROF");
    g_verify_build_prof_flag.store(0, .monotonic);
    try std.testing.expect(!buildProfEnabled());
    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_BUILD_PROF", "1", 1);
    g_verify_build_prof_flag.store(0, .monotonic);
    try std.testing.expect(buildProfEnabled());

    // 2. Speculative accept prefix: deterministic, rejects zero-prob tokens even when u_i could be 0,
    //    respects accept_cap, and handles copy mode (q=1.0).
    const tp_all_one = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const cq_half = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    try std.testing.expectEqual(@as(usize, 4), decideSampledAcceptPrefix(4, 8, &tp_all_one, &cq_half, false, 12345));
    try std.testing.expectEqual(@as(usize, 2), decideSampledAcceptPrefix(4, 2, &tp_all_one, &cq_half, false, 12345));
    try std.testing.expectEqual(@as(usize, 4), decideSampledAcceptPrefix(4, 8, &tp_all_one, &cq_half, true, 12345));

    const tp_zero_mid = [_]f32{ 1.0, 0.0, 1.0 };
    const cq_one = [_]f32{ 1.0, 1.0, 1.0 };
    try std.testing.expectEqual(@as(usize, 1), decideSampledAcceptPrefix(3, 8, &tp_zero_mid, &cq_one, false, 0));

    // 3. Stop truncation: stops at first stop token inside accepted prefix and promotes it to next_token.
    const r_toks = [_]u32{ 10, 20, 99, 30 };
    const stops = [_]u32{ 99, 100 };
    const dec_hit = truncateSampledStop(&r_toks, 3, 40, &stops);
    try std.testing.expectEqual(@as(u32, 1), dec_hit.accepted);
    try std.testing.expectEqual(@as(u32, 99), dec_hit.next_token);

    const dec_miss = truncateSampledStop(&r_toks, 1, 40, &stops);
    try std.testing.expectEqual(@as(u32, 1), dec_miss.accepted);
    try std.testing.expectEqual(@as(u32, 40), dec_miss.next_token);

    const dec_zero = truncateSampledStop(&r_toks, 0, 40, &stops);
    try std.testing.expectEqual(@as(u32, 0), dec_zero.accepted);
    try std.testing.expectEqual(@as(u32, 40), dec_zero.next_token);
}

test "mtp: Wave 13A B=128/256 native group lift caps, defaults, env parsing, and off-stack GdnScratch" {
    try std.testing.expectEqual(@as(usize, 256), max_group_lanes);
    try std.testing.expectEqual(@as(usize, 256), gdn.max_bat_cache_batch);
    try std.testing.expectEqual(@as(usize, 256), attn.max_batched_decode_lanes);
    try std.testing.expectEqual(@as(usize, 256), dflash2_mod.max_dflash_batch);
    try std.testing.expect(@sizeOf(gdn.GdnScratch) < 4096);

    const prev_auto = group_planner.setAutoPlannerEnabledForTest(false);
    defer _ = group_planner.setAutoPlannerEnabledForTest(prev_auto);

    const SavedEnv = struct {
        name: [*:0]const u8,
        cache: *std.atomic.Value(i32),
        prev_cache: i32,
        prev_val: ?[:0]const u8,

        fn save(alloc: std.mem.Allocator, name: [*:0]const u8, cache: *std.atomic.Value(i32)) !@This() {
            const pv: ?[:0]const u8 = if (std.c.getenv(name)) |v|
                try alloc.dupeSentinel(u8, std.mem.span(v), 0)
            else
                null;
            return .{ .name = name, .cache = cache, .prev_cache = cache.load(.monotonic), .prev_val = pv };
        }

        fn restore(self: @This(), alloc: std.mem.Allocator) void {
            if (self.prev_val) |pv| {
                _ = mtp_test_c.setenv(self.name, pv.ptr, 1);
                alloc.free(pv);
            } else {
                _ = mtp_test_c.unsetenv(self.name);
            }
            self.cache.store(self.prev_cache, .monotonic);
        }
    };

    const alloc = std.testing.allocator;
    const saved = [_]SavedEnv{
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_NATIVE_GROUP_WIDTH", &g_native_group_width_cache),
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_GROUP_W16", &g_group_w16_cache),
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_GROUP_W32", &g_group_w32_cache),
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_GROUP_W64", &g_group_w64_cache),
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_GROUP_W128", &g_group_w128_cache),
        try SavedEnv.save(alloc, "MLX_SERVE_QWEN4_GROUP_W256", &g_group_w256_cache),
    };
    defer for (saved) |sv| sv.restore(alloc);

    // Defaults (unset env): B<=64 preserved, B=65..128 -> 2, B=129..256 -> 1.
    for (saved) |sv| {
        _ = mtp_test_c.unsetenv(sv.name);
        sv.cache.store(-1, .monotonic);
    }
    try std.testing.expectEqual(@as(usize, 2), groupBlockWidth(16));
    try std.testing.expectEqual(@as(usize, 4), groupBlockWidth(32));
    try std.testing.expectEqual(@as(usize, 4), groupBlockWidth(64));
    try std.testing.expectEqual(@as(usize, 2), groupBlockWidth(65));
    try std.testing.expectEqual(@as(usize, 2), groupBlockWidth(128));
    try std.testing.expectEqual(@as(usize, 1), groupBlockWidth(129));
    try std.testing.expectEqual(@as(usize, 1), groupBlockWidth(256));

    // Env overrides + clamping for GROUP_W128 and GROUP_W256.
    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_GROUP_W128", "3", 1);
    g_group_w128_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(usize, 3), groupBlockWidth(128));

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_GROUP_W256", "2", 1);
    g_group_w256_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(usize, 2), groupBlockWidth(256));

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_GROUP_W128", "99", 1);
    g_group_w128_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(usize, 8), groupBlockWidth(128));

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_GROUP_W256", "0", 1);
    g_group_w256_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(usize, 1), groupBlockWidth(256));

    // NATIVE_GROUP_WIDTH parses 128/256 and clamps >256 to 256.
    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_NATIVE_GROUP_WIDTH", "128", 1);
    g_native_group_width_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(u32, 128), configuredGroupWidth());

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_NATIVE_GROUP_WIDTH", "256", 1);
    g_native_group_width_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(u32, 256), configuredGroupWidth());

    _ = mtp_test_c.setenv("MLX_SERVE_QWEN4_NATIVE_GROUP_WIDTH", "512", 1);
    g_native_group_width_cache.store(-1, .monotonic);
    try std.testing.expectEqual(@as(u32, 256), configuredGroupWidth());
}

test "gpu-q4h8: dflash2 filterLogitsTopKTopPMinP tie-break, top_p nucleus, and min_p" {
    if (mlx.noGpuBackend()) return;
    const s = mlx.gpuStream();

    // 1. top_k tie-breaking by lowest original index:
    // Values [1.0, 2.0, 2.0, 2.0, 0.5], top_k=2 must keep indices 1 and 2 (lowest indices among 2.0 ties).
    const raw_tie = [_]f32{ 1.0, 2.0, 2.0, 2.0, 0.5 };
    const arr_tie = mlx.mlx_array_new_data(&raw_tie, &[_]c_int{ 1, 5 }, 2, .float32);
    defer _ = mlx.mlx_array_free(arr_tie);

    const f_tie = try dflash2_mod.filterLogitsTopKTopPMinP(arr_tie, 2, 1.0, 0.0, s);
    defer _ = mlx.mlx_array_free(f_tie);
    try mlx.check(mlx.mlx_array_eval(f_tie));
    const ptr_tie = mlx.mlx_array_data_float32(f_tie).?;
    try std.testing.expect(std.math.isNegativeInf(ptr_tie[0]));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), ptr_tie[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), ptr_tie[2], 1e-6);
    try std.testing.expect(std.math.isNegativeInf(ptr_tie[3]));
    try std.testing.expect(std.math.isNegativeInf(ptr_tie[4]));

    // 2. top_p nucleus cutoff + always keeping rank 0 (even when top_p is tiny):
    const raw_p = [_]f32{ 1.0, 4.0, 2.0, 0.0 };
    const arr_p = mlx.mlx_array_new_data(&raw_p, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(arr_p);
    const f_top_p0 = try dflash2_mod.filterLogitsTopKTopPMinP(arr_p, 0, 1e-4, 0.0, s);
    defer _ = mlx.mlx_array_free(f_top_p0);
    try mlx.check(mlx.mlx_array_eval(f_top_p0));
    const ptr_p0 = mlx.mlx_array_data_float32(f_top_p0).?;
    try std.testing.expect(std.math.isNegativeInf(ptr_p0[0]));
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), ptr_p0[1], 1e-6);
    try std.testing.expect(std.math.isNegativeInf(ptr_p0[2]));
    try std.testing.expect(std.math.isNegativeInf(ptr_p0[3]));

    // 3. min_p cutoff via both filterLogitsTopKTopPMinP and targetFilteredProbs:
    const raw_minp = [_]f32{ 3.0, 2.0, 0.0, -5.0 };
    const arr_minp = mlx.mlx_array_new_data(&raw_minp, &[_]c_int{ 1, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(arr_minp);
    const f_minp = try dflash2_mod.filterLogitsTopKTopPMinP(arr_minp, 2, 1.0, 0.5, s);
    defer _ = mlx.mlx_array_free(f_minp);
    try mlx.check(mlx.mlx_array_eval(f_minp));
    const ptr_mp = mlx.mlx_array_data_float32(f_minp).?;
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), ptr_mp[0], 1e-6);
    try std.testing.expect(std.math.isNegativeInf(ptr_mp[1]));
    try std.testing.expect(std.math.isNegativeInf(ptr_mp[2]));
    try std.testing.expect(std.math.isNegativeInf(ptr_mp[3]));

    const tp_out = try targetFilteredProbs(arr_minp, .{}, 1.0, 2, 1.0, 0.5, s);
    defer _ = mlx.mlx_array_free(tp_out);
    try mlx.check(mlx.mlx_array_eval(tp_out));
    const ptr_tp = mlx.mlx_array_data_float32(tp_out).?;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), ptr_tp[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ptr_tp[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ptr_tp[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ptr_tp[3], 1e-6);
}

test "gpu-q4h8: draftTree static-chain parity and timing (TREE_STATIC=1 vs TREE_STATIC=0)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const vocab: c_int = 4096;
    const cfg: cfg_mod.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .hc_count = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .num_experts = 16,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
        .num_hidden_layers = 40,
    };

    var gsc: gdn.GdnScratch = .{};
    defer gsc.deinit();
    try gdn.ensureScratch(&cfg, &gsc, s);

    const embed_w = try mtp_test_c.makeBf16(0x7001, &[_]c_int{ vocab, 2048 }, 0.25, s);
    defer _ = mlx.mlx_array_free(embed_w);
    var lm_head = try mtp_test_c.makeHint8(0x7002, vocab, 2048, 0.05, s);
    defer lm_head.deinit();
    var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(lm_head.hint8.q, lm_head.hint8.s, s);
    defer q2w.deinit();
    {
        const q2ev = [_]Array{ q2w.q, q2w.s, q2w.b };
        const q2v = mlx.mlx_vector_array_new_data(&q2ev, q2ev.len);
        defer _ = mlx.mlx_vector_array_free(q2v);
        try mlx.check(mlx.mlx_eval(q2v));
    }

    var ones_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_hidden);
    try mlx.check(mlx.mlx_ones(&ones_hidden, &[_]c_int{2048}, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(ones_hidden));

    var mw: MtpWeights = .{
        .prefix = "mtp",
        .pre_norm_emb = try mtp_test_c.makeBf16(0x7003, &[_]c_int{2048}, 0.5, s),
        .pre_norm_hid = try mtp_test_c.makeBf16(0x7004, &[_]c_int{8192}, 0.5, s),
        .fc_emb = try mtp_test_c.makeHint8(0x7005, 2048, 2048, 0.04, s),
        .fc_hid = try mtp_test_c.makeHint8(0x7006, 2048, 2048, 0.04, s),
        .fc_hid_flat = false,
        .hc_attn = try mtp_test_c.makeHc(0x7010, true, s),
        .self_attn = try mtp_test_c.makeFullAttn(0x7020, s),
        .hc_mlp = try mtp_test_c.makeHc(0x7030, true, s),
        .moe = try mtp_test_c.makeMoe(0x7040, 16, s),
        .mixer = try mtp_test_c.makeHc(0x7050, false, s),
    };
    defer mw.deinit();

    var model_q2: load_mod.LoadedModel = .{
        .allocator = alloc,
        .config = &cfg,
        .s = s,
        .embed_w = embed_w,
        .lm_head = lm_head,
        .draft_lm_head_q2 = q2w,
        .layers = &.{},
        .mixer = mw.mixer,
        .ones_hidden = ones_hidden,
        .ple_hash = .{ .ngram_size = 0, .heads_per_ngram = 0, .n_heads = 0, .eos = 0 },
        .ple_table = .{ .allocator = alloc, .files = &.{}, .shards = &.{}, .rows = 0, .dim = 0, .payload_bytes = 0 },
        .gdn_scratch = gsc,
    };
    var model_h8 = model_q2;
    model_h8.draft_lm_head_q2 = null;

    var ms: MtpSlotState = .{};
    defer ms.deinit();
    const p0: u64 = 12;
    const hist_k = try mtp_test_c.makeBf16(0x7060, &[_]c_int{ 1, 2, @intCast(p0), 256 }, 0.2, s);
    defer _ = mlx.mlx_array_free(hist_k);
    const hist_v = try mtp_test_c.makeBf16(0x7061, &[_]c_int{ 1, 2, @intCast(p0), 256 }, 0.2, s);
    defer _ = mlx.mlx_array_free(hist_v);
    try ms.head_kv.appendCommit(hist_k, hist_v, s);
    const qsa_k = try mtp_test_c.makeBf16(0x7062, &[_]c_int{ 1, @intCast(p0), 128 }, 0.2, s);
    defer _ = mlx.mlx_array_free(qsa_k);
    try qsaCommitRawKeys(&cfg, &mw.self_attn, &ms.head_qsa.layer, qsa_k, 0, 0, 1, @intCast(p0), s);
    ms.head_seq_offset = p0;
    ms.head_pos_base = 0;
    ms.last_stream = try mtp_test_c.makeBf16(0x7063, &[_]c_int{ 1, 1, 8192 }, 0.2, s);
    ms.last_pos = p0 - 1;
    ms.has_last_stream = true;
    try mlx.check(mlx.mlx_array_eval(ms.last_stream));

    var mask_buf: [4096]bool = @splat(false);
    mask_buf[7] = true;
    mask_buf[123] = true;
    const sm_arr = mlx.mlx_array_new_data(&mask_buf, &[_]c_int{vocab}, 1, .bool_);
    defer _ = mlx.mlx_array_free(sm_arr);
    const sm_abi: abi.Array = .{ .ctx = sm_arr.ctx };

    const Case = struct {
        max_levels: u32,
        widths: [8]u32,
        use_q2: bool,
        with_stop: bool,
    };
    const cases = [_]Case{
        .{ .max_levels = 2, .widths = .{ 2, 2, 0, 0, 0, 0, 0, 0 }, .use_q2 = true, .with_stop = false },
        .{ .max_levels = 2, .widths = .{ 2, 2, 0, 0, 0, 0, 0, 0 }, .use_q2 = false, .with_stop = false },
        .{ .max_levels = 3, .widths = .{ 2, 3, 2, 0, 0, 0, 0, 0 }, .use_q2 = true, .with_stop = false },
        .{ .max_levels = 2, .widths = .{ 4, 4, 0, 0, 0, 0, 0, 0 }, .use_q2 = true, .with_stop = false },
        .{ .max_levels = 3, .widths = .{ 2, 2, 2, 0, 0, 0, 0, 0 }, .use_q2 = true, .with_stop = true },
    };

    const rd: c_int = @intCast(cfg.rotaryDims());
    for (cases) |tc| {
        const mdl = if (tc.use_q2) &model_q2 else &model_h8;
        const ang = try qk_norm_rope.ropeAngleRows(s, rd, .{ .value = cfg.rope_theta, .has_value = true }, .{ .ctx = null }, @intCast(p0), @intCast(tc.max_levels), alloc, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(ang);

        var k0_dyn: Array = .{ .ctx = null };
        var v0_dyn: Array = .{ .ctx = null };
        var qk0_dyn: Array = .{ .ctx = null };
        defer {
            cmm.freeArr(&k0_dyn);
            cmm.freeArr(&v0_dyn);
            cmm.freeArr(&qk0_dyn);
        }
        const t_dyn = try draftTreeImpl(mdl, &mw, &ms, 42, p0, tc.max_levels, tc.widths, sm_abi, &.{}, ang, false, &k0_dyn, &v0_dyn, &qk0_dyn);

        const stop_arr = [_]u32{t_dyn.tokens[1]};
        const stops_use: []const u32 = if (tc.with_stop) &stop_arr else &.{};

        var k0_ref: Array = .{ .ctx = null };
        var v0_ref: Array = .{ .ctx = null };
        var qk0_ref: Array = .{ .ctx = null };
        defer {
            cmm.freeArr(&k0_ref);
            cmm.freeArr(&v0_ref);
            cmm.freeArr(&qk0_ref);
        }
        const t_ref = if (tc.with_stop)
            try draftTreeImpl(mdl, &mw, &ms, 42, p0, tc.max_levels, tc.widths, sm_abi, stops_use, ang, false, &k0_ref, &v0_ref, &qk0_ref)
        else
            t_dyn;

        var k0_st: Array = .{ .ctx = null };
        var v0_st: Array = .{ .ctx = null };
        var qk0_st: Array = .{ .ctx = null };
        defer {
            cmm.freeArr(&k0_st);
            cmm.freeArr(&v0_st);
            cmm.freeArr(&qk0_st);
        }
        const t_st = try draftTreeImpl(mdl, &mw, &ms, 42, p0, tc.max_levels, tc.widths, sm_abi, stops_use, ang, true, &k0_st, &v0_st, &qk0_st);

        try std.testing.expectEqual(t_ref.len, t_st.len);
        try std.testing.expectEqual(t_ref.max_depth, t_st.max_depth);
        try std.testing.expectEqualSlices(u32, t_ref.tokens[0..t_ref.len], t_st.tokens[0..t_st.len]);
        try std.testing.expectEqualSlices(i32, t_ref.parents[0..t_ref.len], t_st.parents[0..t_st.len]);
        try std.testing.expectEqualSlices(i32, t_ref.depths[0..t_ref.len], t_st.depths[0..t_st.len]);
        try std.testing.expectEqualSlices(u32, t_ref.anc_masks[0..t_ref.len], t_st.anc_masks[0..t_st.len]);
        try std.testing.expectEqualSlices(bool, t_ref.is_stop[0..t_ref.len], t_st.is_stop[0..t_st.len]);
        for (0..t_ref.len) |i| {
            try std.testing.expectApproxEqAbs(t_ref.cum_lp[i], t_st.cum_lp[i], 1e-5);
        }
        try mtp_test_c.expectArrClose(if (tc.with_stop) k0_ref else k0_dyn, k0_st, 1e-4, s);
        try mtp_test_c.expectArrClose(if (tc.with_stop) v0_ref else v0_dyn, v0_st, 1e-4, s);
        try mtp_test_c.expectArrClose(if (tc.with_stop) qk0_ref else qk0_dyn, qk0_st, 1e-4, s);
    }

    // Also test parity with QSA tree selection active (hist_len=262 > indexer_budget=256)
    {
        var ms_qsa: MtpSlotState = .{};
        defer ms_qsa.deinit();
        const pq: u64 = 262;
        const hk_q = try mtp_test_c.makeBf16(0x7080, &[_]c_int{ 1, 2, @intCast(pq), 256 }, 0.2, s);
        defer _ = mlx.mlx_array_free(hk_q);
        const hv_q = try mtp_test_c.makeBf16(0x7081, &[_]c_int{ 1, 2, @intCast(pq), 256 }, 0.2, s);
        defer _ = mlx.mlx_array_free(hv_q);
        try ms_qsa.head_kv.appendCommit(hk_q, hv_q, s);
        const qk_q = try mtp_test_c.makeBf16(0x7082, &[_]c_int{ 1, @intCast(pq), 128 }, 0.2, s);
        defer _ = mlx.mlx_array_free(qk_q);
        try qsaCommitRawKeys(&cfg, &mw.self_attn, &ms_qsa.head_qsa.layer, qk_q, 0, 0, 1, @intCast(pq), s);
        ms_qsa.head_seq_offset = pq;
        ms_qsa.head_pos_base = 0;
        ms_qsa.last_stream = try mtp_test_c.makeBf16(0x7083, &[_]c_int{ 1, 1, 8192 }, 0.2, s);
        ms_qsa.last_pos = pq - 1;
        ms_qsa.has_last_stream = true;
        try mlx.check(mlx.mlx_array_eval(ms_qsa.last_stream));

        for ([_]struct { lvls: u32, w: [8]u32 }{
            .{ .lvls = 2, .w = .{ 2, 2, 0, 0, 0, 0, 0, 0 } },
            .{ .lvls = 3, .w = .{ 2, 3, 2, 0, 0, 0, 0, 0 } },
        }) |qtc| {
            const ang_q = try qk_norm_rope.ropeAngleRows(s, rd, .{ .value = cfg.rope_theta, .has_value = true }, .{ .ctx = null }, @intCast(pq), @intCast(qtc.lvls), alloc, 1.0, 1.0);
            defer _ = mlx.mlx_array_free(ang_q);
            var k0_a: Array = .{ .ctx = null };
            var v0_a: Array = .{ .ctx = null };
            var qk0_a: Array = .{ .ctx = null };
            var k0_b: Array = .{ .ctx = null };
            var v0_b: Array = .{ .ctx = null };
            var qk0_b: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&k0_a);
                cmm.freeArr(&v0_a);
                cmm.freeArr(&qk0_a);
                cmm.freeArr(&k0_b);
                cmm.freeArr(&v0_b);
                cmm.freeArr(&qk0_b);
            }
            const ta = try draftTreeImpl(&model_q2, &mw, &ms_qsa, 42, pq, qtc.lvls, qtc.w, sm_abi, &.{}, ang_q, false, &k0_a, &v0_a, &qk0_a);
            const tb = try draftTreeImpl(&model_q2, &mw, &ms_qsa, 42, pq, qtc.lvls, qtc.w, sm_abi, &.{}, ang_q, true, &k0_b, &v0_b, &qk0_b);
            try std.testing.expectEqual(ta.len, tb.len);
            try std.testing.expectEqualSlices(u32, ta.tokens[0..ta.len], tb.tokens[0..tb.len]);
            try std.testing.expectEqualSlices(i32, ta.parents[0..ta.len], tb.parents[0..tb.len]);
            try std.testing.expectEqualSlices(u32, ta.anc_masks[0..ta.len], tb.anc_masks[0..tb.len]);
            try mtp_test_c.expectArrClose(k0_a, k0_b, 1e-4, s);
            try mtp_test_c.expectArrClose(v0_a, v0_b, 1e-4, s);
            try mtp_test_c.expectArrClose(qk0_a, qk0_b, 1e-4, s);
        }
    }

    // Timing A/B on (2,2) and (2,3,2) with Q2 rerank + shared angles
    const iters: usize = 20;
    for ([_]struct { lvls: u32, w: [8]u32 }{
        .{ .lvls = 2, .w = .{ 2, 2, 0, 0, 0, 0, 0, 0 } },
        .{ .lvls = 3, .w = .{ 2, 3, 2, 0, 0, 0, 0, 0 } },
    }) |bm| {
        const ang = try qk_norm_rope.ropeAngleRows(s, rd, .{ .value = cfg.rope_theta, .has_value = true }, .{ .ctx = null }, @intCast(p0), @intCast(bm.lvls), alloc, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(ang);
        try mlx.check(mlx.mlx_array_eval(ang));

        // Warmup
        for ([_]bool{ false, true }) |st| {
            var k0: Array = .{ .ctx = null };
            var v0: Array = .{ .ctx = null };
            var qk0: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&k0);
                cmm.freeArr(&v0);
                cmm.freeArr(&qk0);
            }
            _ = try draftTreeImpl(&model_q2, &mw, &ms, 42, p0, bm.lvls, bm.w, sm_abi, &.{}, ang, st, &k0, &v0, &qk0);
        }

        const t_noang0 = mtpProfNowNs();
        for (0..iters) |_| {
            var k0: Array = .{ .ctx = null };
            var v0: Array = .{ .ctx = null };
            var qk0: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&k0);
                cmm.freeArr(&v0);
                cmm.freeArr(&qk0);
            }
            _ = try draftTreeImpl(&model_q2, &mw, &ms, 42, p0, bm.lvls, bm.w, sm_abi, &.{}, null, false, &k0, &v0, &qk0);
        }
        const ms_noang = @as(f64, @floatFromInt(mtpProfNowNs() - t_noang0)) / (@as(f64, @floatFromInt(iters)) * 1e6);

        const t_dyn0 = mtpProfNowNs();
        for (0..iters) |_| {
            var k0: Array = .{ .ctx = null };
            var v0: Array = .{ .ctx = null };
            var qk0: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&k0);
                cmm.freeArr(&v0);
                cmm.freeArr(&qk0);
            }
            _ = try draftTreeImpl(&model_q2, &mw, &ms, 42, p0, bm.lvls, bm.w, sm_abi, &.{}, ang, false, &k0, &v0, &qk0);
        }
        const ms_dyn = @as(f64, @floatFromInt(mtpProfNowNs() - t_dyn0)) / (@as(f64, @floatFromInt(iters)) * 1e6);

        const t_st0 = mtpProfNowNs();
        for (0..iters) |_| {
            var k0: Array = .{ .ctx = null };
            var v0: Array = .{ .ctx = null };
            var qk0: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&k0);
                cmm.freeArr(&v0);
                cmm.freeArr(&qk0);
            }
            _ = try draftTreeImpl(&model_q2, &mw, &ms, 42, p0, bm.lvls, bm.w, sm_abi, &.{}, ang, true, &k0, &v0, &qk0);
        }
        const ms_st = @as(f64, @floatFromInt(mtpProfNowNs() - t_st0)) / (@as(f64, @floatFromInt(iters)) * 1e6);

        std.debug.print(
            "  draftTree (lvls={d}, V=4096): dyn_no_ang={d:.3}ms | dyn_shared_ang={d:.3}ms | static_chain={d:.3}ms\n",
            .{ bm.lvls, ms_noang, ms_dyn, ms_st },
        );
    }
}

test "gpu-q4h8: trunkVerifyForward 40-layer build and verifyEvalKick benchmark" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const alloc = std.heap.c_allocator;

    const vocab: c_int = 4096;
    const cfg: cfg_mod.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = 2048,
        .hc_count = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .num_experts = 16,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
        .num_hidden_layers = 40,
    };

    var gsc: gdn.GdnScratch = .{};
    defer gsc.deinit();
    try gdn.ensureScratch(&cfg, &gsc, s);

    const embed_w = try mtp_test_c.makeBf16(0x8001, &[_]c_int{ vocab, 2048 }, 0.25, s);
    defer _ = mlx.mlx_array_free(embed_w);
    var lm_head = try mtp_test_c.makeHint8(0x8002, vocab, 2048, 0.05, s);
    defer lm_head.deinit();
    var q2w = try tnx.hint8_decode.quantizeHint8ToQ2G64(lm_head.hint8.q, lm_head.hint8.s, s);
    defer q2w.deinit();
    {
        const q2ev = [_]Array{ q2w.q, q2w.s, q2w.b };
        const q2v = mlx.mlx_vector_array_new_data(&q2ev, q2ev.len);
        defer _ = mlx.mlx_vector_array_free(q2v);
        try mlx.check(mlx.mlx_eval(q2v));
    }

    var ones_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_hidden);
    try mlx.check(mlx.mlx_ones(&ones_hidden, &[_]c_int{2048}, 1, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(ones_hidden));

    var hc_a = try mtp_test_c.makeHc(0x8010, true, s);
    defer hc_a.deinit();
    var hc_m = try mtp_test_c.makeHc(0x8020, true, s);
    defer hc_m.deinit();
    var mix_hc = try mtp_test_c.makeHc(0x8030, false, s);
    defer mix_hc.deinit();
    var gdn_w = try mtp_test_c.makeGdn(0x8040, s);
    defer gdn_w.deinit();
    var attn_w = try mtp_test_c.makeFullAttn(0x8050, s);
    defer attn_w.deinit();
    var moe_w = try mtp_test_c.makeMoe(0x8060, 16, s);
    defer moe_w.deinit();

    var layers = try alloc.alloc(load_mod.Layer, 40);
    defer alloc.free(layers);
    for (0..40) |li| {
        layers[li] = .{
            .hc_attn = hc_a,
            .hc_mlp = hc_m,
            .ple = null,
            .attn = if ((li + 1) % 4 == 0) .{ .full = attn_w } else .{ .linear = gdn_w },
            .moe = moe_w,
        };
    }

    var mdl: load_mod.LoadedModel = .{
        .allocator = alloc,
        .config = &cfg,
        .s = s,
        .embed_w = embed_w,
        .lm_head = lm_head,
        .draft_lm_head_q2 = q2w,
        .layers = layers,
        .mixer = mix_hc,
        .ones_hidden = ones_hidden,
        .ple_hash = .{ .ngram_size = 0, .heads_per_ngram = 0, .n_heads = 0, .eos = 0 },
        .ple_table = .{ .allocator = alloc, .files = &.{}, .shards = &.{}, .rows = 0, .dim = 0, .payload_bytes = 0 },
        .gdn_scratch = gsc,
    };

    var trunk_slot = try model_mod.SlotState.init(alloc, 40);
    defer trunk_slot.deinit();

    const p0: c_int = 12;
    const MockCache = struct {
        kv_k: Array,
        kv_v: Array,
        conv: Array,
        ssm: Array,
        len_val: u64,

        fn lenFn(h: abi.Handle, _: u32) callconv(.c) u64 {
            const self: *@This() = @ptrCast(@alignCast(h));
            return self.len_val;
        }
        fn appendFn(_: abi.Handle, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn appendRingFn(_: abi.Handle, _: u32, _: abi.Array, _: abi.Array, _: u32, _: u32, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn viewFn(h: abi.Handle, _: u32, _: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
            const self: *@This() = @ptrCast(@alignCast(h));
            out.* = .{ .k = .{ .ctx = self.kv_k.ctx }, .v = .{ .ctx = self.kv_v.ctx } };
            return abi.Verdict.ok;
        }
        fn releaseFn(_: *abi.KvView) callconv(.c) void {}
        fn appendRowsFn(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn stateFn(h: abi.Handle, _: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
            const self: *@This() = @ptrCast(@alignCast(h));
            return switch (slot) {
                .conv => .{ .ctx = self.conv.ctx },
                .ssm => .{ .ctx = self.ssm.ctx },
                else => .{ .ctx = null },
            };
        }
        fn setStateFn(_: abi.Handle, _: u32, _: abi.StateSlot, _: abi.Array) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn stateRowsFn(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
            return .{ .ctx = null };
        }
        fn setStateRowsFn(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
    };

    var mc: MockCache = .{
        .kv_k = try mtp_test_c.makeBf16(0x8070, &[_]c_int{ 1, 2, p0, 256 }, 0.2, s),
        .kv_v = try mtp_test_c.makeBf16(0x8071, &[_]c_int{ 1, 2, p0, 256 }, 0.2, s),
        .conv = try mtp_test_c.makeBf16(0x8072, &[_]c_int{ 1, 3, 8192 }, 0.1, s),
        .ssm = try mtp_test_c.makeBf16(0x8073, &[_]c_int{ 1, 32, 128, 128 }, 0.05, s),
        .len_val = @intCast(p0),
    };
    defer {
        _ = mlx.mlx_array_free(mc.kv_k);
        _ = mlx.mlx_array_free(mc.kv_v);
        _ = mlx.mlx_array_free(mc.conv);
        _ = mlx.mlx_array_free(mc.ssm);
    }
    const cache_ops: abi.CacheOps = .{
        .len = &MockCache.lenFn,
        .append = &MockCache.appendFn,
        .append_ring = &MockCache.appendRingFn,
        .view = &MockCache.viewFn,
        .release = &MockCache.releaseFn,
        .append_rows = &MockCache.appendRowsFn,
        .state = &MockCache.stateFn,
        .set_state = &MockCache.setStateFn,
        .state_rows = &MockCache.stateRowsFn,
        .set_state_rows = &MockCache.setStateRowsFn,
    };

    const tree_lin = TreeSpec.initLinear(&[_]u32{ 10, 20, 30 });
    var tree_branch: TreeSpec = .{ .len = 5 };
    tree_branch.tokens[0..5].* = .{ 10, 20, 21, 30, 31 };
    tree_branch.parents[0..5].* = .{ -1, 0, 0, 1, 2 };
    tree_branch.finalize();

    const rd: c_int = @intCast(cfg.rotaryDims());
    const pre_ang = try qk_norm_rope.ropeAngleRows(s, rd, .{ .value = cfg.rope_theta, .has_value = true }, .{ .ctx = null }, p0, 3, alloc, 1.0, 1.0);
    defer _ = mlx.mlx_array_free(pre_ang);
    try mlx.check(mlx.mlx_array_eval(pre_ang));

    const prev_kick = g_verify_eval_kick.load(.monotonic);
    const prev_ev = g_verify_eval_every.load(.monotonic);
    defer {
        g_verify_eval_kick.store(prev_kick, .monotonic);
        g_verify_eval_every.store(prev_ev, .monotonic);
    }

    const iters: usize = 6;
    for ([_]struct { name: []const u8, t: TreeSpec }{
        .{ .name = "lin3", .t = tree_lin },
        .{ .name = "tree5", .t = tree_branch },
    }) |shape_tc| {
        for ([_]i32{ 4, 8, 10, 0 }) |kick_val| {
            g_verify_eval_kick.store(kick_val, .monotonic);
            g_verify_eval_every.store(0, .monotonic);

            // Warmup
            {
                var cap = try VerifyCapture.init(alloc, 30, 10);
                defer cap.deinit();
                var lo: Array = .{ .ctx = null };
                var so: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&lo);
                    cmm.freeArr(&so);
                }
                try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &shape_tc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cap, &lo, &so);
                try mlx.check(mlx.mlx_array_eval(lo));
            }

            var sum_build_ns: u64 = 0;
            var sum_eval_ns: u64 = 0;
            var sum_cpu_us: f64 = 0;
            for (0..iters) |_| {
                var cap = try VerifyCapture.init(alloc, 30, 10);
                defer cap.deinit();
                var lo: Array = .{ .ctx = null };
                var so: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&lo);
                    cmm.freeArr(&so);
                }
                const ru0 = std.posix.getrusage(0);
                const t0 = mtpProfNowNs();
                try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &shape_tc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cap, &lo, &so);
                const t1 = mtpProfNowNs();
                try mlx.check(mlx.mlx_array_eval(lo));
                const t2 = mtpProfNowNs();
                const ru1 = std.posix.getrusage(0);
                sum_build_ns += t1 - t0;
                sum_eval_ns += t2 - t1;
                sum_cpu_us += (@as(f64, @floatFromInt(ru1.utime.sec - ru0.utime.sec)) * 1e6 + @as(f64, @floatFromInt(ru1.utime.usec - ru0.utime.usec))) +
                    (@as(f64, @floatFromInt(ru1.stime.sec - ru0.stime.sec)) * 1e6 + @as(f64, @floatFromInt(ru1.stime.usec - ru0.stime.usec)));
            }
            const b_ms = @as(f64, @floatFromInt(sum_build_ns)) / (@as(f64, @floatFromInt(iters)) * 1e6);
            const e_ms = @as(f64, @floatFromInt(sum_eval_ns)) / (@as(f64, @floatFromInt(iters)) * 1e6);
            const c_ms = sum_cpu_us / (@as(f64, @floatFromInt(iters)) * 1000.0);
            std.debug.print(
                "  trunkVerifyForward 40L ({s}, kick={d}): build={d:.2}ms eval={d:.2}ms tot={d:.2}ms cpu={d:.2}ms\n",
                .{ shape_tc.name, kick_val, b_ms, e_ms, b_ms + e_ms, c_ms },
            );
        }
    }

    // Verify gdnVerifyTreeFusedAb vs gdnRotAndAb+gdnVerifyTreeStrided 40-layer parity & A/B timing on M=1, lin3, tree5.
    {
        const prev_rotab_t = g_force_gdn_rotab_strided_for_test;
        defer g_force_gdn_rotab_strided_for_test = prev_rotab_t;
        g_verify_eval_kick.store(8, .monotonic);
        g_verify_eval_every.store(0, .monotonic);
        const tree_m1 = TreeSpec.initLinear(&[_]u32{10});
        for ([_]struct { name: []const u8, t: TreeSpec }{
            .{ .name = "lin1", .t = tree_m1 },
            .{ .name = "lin3", .t = tree_lin },
            .{ .name = "tree5", .t = tree_branch },
        }) |ptc| {
            var cap_f = try VerifyCapture.init(alloc, 30, 10);
            defer cap_f.deinit();
            var lo_f: Array = .{ .ctx = null };
            var so_f: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&lo_f);
                cmm.freeArr(&so_f);
            }
            g_force_gdn_rotab_strided_for_test = false;
            try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &ptc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cap_f, &lo_f, &so_f);

            var cap_r = try VerifyCapture.init(alloc, 30, 10);
            defer cap_r.deinit();
            var lo_r: Array = .{ .ctx = null };
            var so_r: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&lo_r);
                cmm.freeArr(&so_r);
            }
            g_force_gdn_rotab_strided_for_test = true;
            try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &ptc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cap_r, &lo_r, &so_r);

            try mtp_test_c.expectArrClose(so_r, so_f, 1e-2, s);
            try mtp_test_c.expectArrClose(lo_r, lo_f, 0.0, s);

            var sum_f_ns: u64 = 0;
            var sum_r_ns: u64 = 0;
            for (0..4) |_| {
                var cf = try VerifyCapture.init(alloc, 30, 10);
                defer cf.deinit();
                var lf: Array = .{ .ctx = null };
                var sf: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&lf);
                    cmm.freeArr(&sf);
                }
                g_force_gdn_rotab_strided_for_test = false;
                const tf0 = mtpProfNowNs();
                try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &ptc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cf, &lf, &sf);
                try mlx.check(mlx.mlx_array_eval(lf));
                sum_f_ns += mtpProfNowNs() - tf0;

                var cr = try VerifyCapture.init(alloc, 30, 10);
                defer cr.deinit();
                var lr: Array = .{ .ctx = null };
                var sr: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&lr);
                    cmm.freeArr(&sr);
                }
                g_force_gdn_rotab_strided_for_test = true;
                const tr0 = mtpProfNowNs();
                try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &ptc.t, p0, true, .{ .ctx = null }, pre_ang, null, &cr, &lr, &sr);
                try mlx.check(mlx.mlx_array_eval(lr));
                sum_r_ns += mtpProfNowNs() - tr0;
            }
            std.debug.print(
                "  gdn 40L A/B ({s}): fused_ab={d:.2}ms | rotab_strided={d:.2}ms\n",
                .{
                    ptc.name,
                    @as(f64, @floatFromInt(sum_f_ns)) / (4.0 * 1e6),
                    @as(f64, @floatFromInt(sum_r_ns)) / (4.0 * 1e6),
                },
            );
        }
    }

    // Verify trunkVerifyForward 40-layer parity with attnPrepFromJoined ON vs OFF (lin3 & tree5, logits + stream_out + layer-39 deferred hcWrite).
    {
        const prev_ajf = g_attn_joined_fast_flag.load(.monotonic);
        defer g_attn_joined_fast_flag.store(prev_ajf, .monotonic);
        g_verify_eval_kick.store(8, .monotonic);
        g_verify_eval_every.store(0, .monotonic);
        for ([_]TreeSpec{ tree_lin, tree_branch }) |pt| {
            var c_on = try VerifyCapture.init(alloc, 30, 10);
            defer c_on.deinit();
            var l_on: Array = .{ .ctx = null };
            var s_on: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&l_on);
                cmm.freeArr(&s_on);
            }
            g_attn_joined_fast_flag.store(2, .monotonic);
            try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &pt, p0, false, .{ .ctx = null }, pre_ang, null, &c_on, &l_on, &s_on);

            var c_off = try VerifyCapture.init(alloc, 30, 10);
            defer c_off.deinit();
            var l_off: Array = .{ .ctx = null };
            var s_off: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&l_off);
                cmm.freeArr(&s_off);
            }
            g_attn_joined_fast_flag.store(1, .monotonic);
            try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &pt, p0, false, .{ .ctx = null }, pre_ang, null, &c_off, &l_off, &s_off);

            try mtp_test_c.expectArrClose(l_off, l_on, 2e-2, s);
            try mtp_test_c.expectArrClose(s_off, s_on, 1e-2, s);
        }
    }

    // Verify trunkVerifyForward 40-layer parity & exact verify token match with Wave 63D/64C fusions (moeRouterTopKGate + moeGemvStage1B256 + gdnVerifyTreeFusedAbNormGateRot + gdnVerifyTreeSingleDispatch) ON vs OFF.
    {
        const prev_gdn_sf = g_gdn_verify_superfuse_flag.load(.monotonic);
        const prev_gdn_1d = gdn.setDecode1DispOverrideForTest(1);
        const prev_rt = h8m.setFusedRouterOverrideForTest(2);
        const prev_s1 = h8m.setS1ReuseRotOverrideForTest(2);
        defer {
            g_gdn_verify_superfuse_flag.store(prev_gdn_sf, .monotonic);
            _ = gdn.setDecode1DispOverrideForTest(prev_gdn_1d);
            _ = h8m.setFusedRouterOverrideForTest(prev_rt);
            _ = h8m.setS1ReuseRotOverrideForTest(prev_s1);
        }
        g_verify_eval_kick.store(8, .monotonic);
        g_verify_eval_every.store(0, .monotonic);
        for ([_]TreeSpec{ tree_lin, tree_branch }) |pt| {
            const evalStats = struct {
                fn run(a: Array, b: Array, st: Stream) !struct { max_d: f32, cos: f64 } {
                    var af = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(af);
                    try mlx.check(mlx.mlx_astype(&af, a, .float32, st));
                    var bf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(bf);
                    try mlx.check(mlx.mlx_astype(&bf, b, .float32, st));
                    var diff = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(diff);
                    try mlx.check(mlx.mlx_subtract(&diff, af, bf, st));
                    var ad = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ad);
                    try mlx.check(mlx.mlx_abs(&ad, diff, st));
                    var mx = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(mx);
                    try mlx.check(mlx.mlx_max(&mx, ad, false, st));
                    var ab = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(ab);
                    try mlx.check(mlx.mlx_multiply(&ab, af, bf, st));
                    var aa = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(aa);
                    try mlx.check(mlx.mlx_multiply(&aa, af, af, st));
                    var bb = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(bb);
                    try mlx.check(mlx.mlx_multiply(&bb, bf, bf, st));
                    var sab = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sab);
                    try mlx.check(mlx.mlx_sum(&sab, ab, false, st));
                    var saa = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(saa);
                    try mlx.check(mlx.mlx_sum(&saa, aa, false, st));
                    var sbb = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sbb);
                    try mlx.check(mlx.mlx_sum(&sbb, bb, false, st));
                    const evs = [_]Array{ mx, sab, saa, sbb };
                    const evv = mlx.mlx_vector_array_new_data(&evs, evs.len);
                    defer _ = mlx.mlx_vector_array_free(evv);
                    try mlx.check(mlx.mlx_eval(evv));
                    const md = mlx.mlx_array_data_float32(mx).?[0];
                    const dot: f64 = mlx.mlx_array_data_float32(sab).?[0];
                    const na: f64 = mlx.mlx_array_data_float32(saa).?[0];
                    const nb: f64 = mlx.mlx_array_data_float32(sbb).?[0];
                    return .{ .max_d = md, .cos = dot / @sqrt(na * nb) };
                }
            }.run;

            var c_off = try VerifyCapture.init(alloc, 30, 10);
            defer c_off.deinit();
            var l_off: Array = .{ .ctx = null };
            var s_off: Array = .{ .ctx = null };
            defer {
                cmm.freeArr(&l_off);
                cmm.freeArr(&s_off);
            }
            g_gdn_verify_superfuse_flag.store(1, .monotonic);
            _ = gdn.setDecode1DispOverrideForTest(2);
            _ = h8m.setFusedRouterOverrideForTest(1);
            _ = h8m.setS1ReuseRotOverrideForTest(1);
            try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &pt, p0, false, .{ .ctx = null }, pre_ang, null, &c_off, &l_off, &s_off);

            const cases = [_]struct { name: []const u8, gdn: u8, gdn_1d: u8, rt: u8, s1: u8 }{
                .{ .name = "router", .gdn = 1, .gdn_1d = 2, .rt = 2, .s1 = 1 },
                .{ .name = "s1_reuse", .gdn = 2, .gdn_1d = 1, .rt = 1, .s1 = 2 },
                .{ .name = "gdn_sf", .gdn = 2, .gdn_1d = 2, .rt = 1, .s1 = 1 },
                .{ .name = "gdn_1disp", .gdn = 2, .gdn_1d = 1, .rt = 1, .s1 = 1 },
                .{ .name = "default_on", .gdn = 2, .gdn_1d = 1, .rt = 2, .s1 = 1 },
            };
            var tok_off = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tok_off);
            try mlx.check(mlx.mlx_argmax_axis(&tok_off, l_off, -1, false, s));
            try mlx.check(mlx.mlx_array_eval(tok_off));
            const tf_pt = mlx.mlx_array_data_uint32(tok_off).?;
            for (cases) |tc_p| {
                var c_on = try VerifyCapture.init(alloc, 30, 10);
                defer c_on.deinit();
                var l_on: Array = .{ .ctx = null };
                var s_on: Array = .{ .ctx = null };
                defer {
                    cmm.freeArr(&l_on);
                    cmm.freeArr(&s_on);
                }
                g_gdn_verify_superfuse_flag.store(tc_p.gdn, .monotonic);
                _ = gdn.setDecode1DispOverrideForTest(tc_p.gdn_1d);
                _ = h8m.setFusedRouterOverrideForTest(tc_p.rt);
                _ = h8m.setS1ReuseRotOverrideForTest(tc_p.s1);
                try trunkVerifyForward(&mdl, &trunk_slot, &cache_ops, &mc, &pt, p0, false, .{ .ctx = null }, pre_ang, null, &c_on, &l_on, &s_on);

                const ls = try evalStats(l_off, l_on, s);
                const ss = try evalStats(s_off, s_on, s);
                var tok_on = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tok_on);
                try mlx.check(mlx.mlx_argmax_axis(&tok_on, l_on, -1, false, s));
                try mlx.check(mlx.mlx_array_eval(tok_on));
                const tn_pt = mlx.mlx_array_data_uint32(tok_on).?;
                var tok_eq = true;
                for (0..pt.len) |ti| {
                    if (tn_pt[ti] != tf_pt[ti]) tok_eq = false;
                }
                std.debug.print(
                    "  Wave63D 40L [{s}] (len={d}): logits(cos={d:.6}, max={d:.4}) stream(cos={d:.6}, max={d:.4}) argmax_eq={any}\n",
                    .{ tc_p.name, pt.len, ls.cos, ls.max_d, ss.cos, ss.max_d, tok_eq },
                );
                try std.testing.expect(ls.max_d <= 2e-2);
                if (tc_p.s1 == 2) {
                    try std.testing.expect(ls.cos >= 0.9999);
                    try std.testing.expect(ss.cos >= 0.9999);
                } else {
                    try std.testing.expect(ls.cos >= 0.99999);
                    try std.testing.expect(ss.cos >= 0.99999);
                    try std.testing.expect(tok_eq);
                }
            }
        }
    }

    // Verify pipelined lazy-token linear `draftStep` parity vs sync draft (normal & stop_ids hit).
    {
        var mw_head: MtpWeights = .{
            .prefix = "mtp",
            .pre_norm_emb = try mtp_test_c.makeBf16(0x8101, &[_]c_int{2048}, 0.5, s),
            .pre_norm_hid = try mtp_test_c.makeBf16(0x8102, &[_]c_int{8192}, 0.5, s),
            .fc_emb = try mtp_test_c.makeHint8(0x8103, 2048, 2048, 0.04, s),
            .fc_hid = try mtp_test_c.makeHint8(0x8104, 2048, 2048, 0.04, s),
            .fc_hid_flat = false,
            .hc_attn = hc_a,
            .self_attn = attn_w,
            .hc_mlp = hc_m,
            .moe = moe_w,
            .mixer = mix_hc,
        };
        defer {
            _ = mlx.mlx_array_free(mw_head.pre_norm_emb);
            _ = mlx.mlx_array_free(mw_head.pre_norm_hid);
            mw_head.fc_emb.deinit();
            mw_head.fc_hid.deinit();
        }

        const prev_depth = g_draft_depth_cache.load(.monotonic);
        const prev_adapt = g_adaptive_flag.load(.monotonic);
        const prev_tree = g_tree_enabled_flag.load(.monotonic);
        const prev_sync_t = g_force_sync_draft_for_test;
        defer {
            g_draft_depth_cache.store(prev_depth, .monotonic);
            g_adaptive_flag.store(prev_adapt, .monotonic);
            g_tree_enabled_flag.store(prev_tree, .monotonic);
            g_force_sync_draft_for_test = prev_sync_t;
        }
        g_draft_depth_cache.store(2, .monotonic);
        g_adaptive_flag.store(1, .monotonic);
        g_tree_enabled_flag.store(1, .monotonic);
        g_verify_eval_kick.store(8, .monotonic);
        g_verify_eval_every.store(0, .monotonic);

        const base_last = try mtp_test_c.makeBf16(0x8105, &[_]c_int{ 1, 1, 8192 }, 0.2, s);
        defer _ = mlx.mlx_array_free(base_last);
        const base_hk = try mtp_test_c.makeBf16(0x8106, &[_]c_int{ 1, 2, p0, 256 }, 0.2, s);
        defer _ = mlx.mlx_array_free(base_hk);
        const base_hv = try mtp_test_c.makeBf16(0x8107, &[_]c_int{ 1, 2, p0, 256 }, 0.2, s);
        defer _ = mlx.mlx_array_free(base_hv);
        const base_qk = try mtp_test_c.makeBf16(0x8108, &[_]c_int{ 1, p0, 128 }, 0.2, s);
        defer _ = mlx.mlx_array_free(base_qk);

        var tok_in = [_]u32{42};
        var pos_in = [_]u32{@intCast(p0)};
        var caches_in = [_]abi.Handle{&mc};
        var f_base: abi.Forward = .{
            .mode = .decode,
            .rows = 1,
            .tokens = abi.Span(u32).of(&tok_in),
            .positions = abi.Span(u32).of(&pos_in),
            .caches = abi.Span(abi.Handle).of(&caches_in),
            .cache_ops = &cache_ops,
            .accept_cap = 4,
        };

        var ms_sync: MtpSlotState = .{};
        defer ms_sync.deinit();
        try ms_sync.head_kv.appendCommit(base_hk, base_hv, s);
        try qsaCommitRawKeys(&cfg, &mw_head.self_attn, &ms_sync.head_qsa.layer, base_qk, 0, 0, 1, p0, s);
        ms_sync.head_seq_offset = @intCast(p0);
        ms_sync.head_pos_base = 0;
        ms_sync.last_stream = try cmm.cloneArr(base_last);
        ms_sync.last_pos = @intCast(p0 - 1);
        ms_sync.has_last_stream = true;

        var ms_lazy: MtpSlotState = .{};
        defer ms_lazy.deinit();
        try ms_lazy.head_kv.appendCommit(base_hk, base_hv, s);
        try qsaCommitRawKeys(&cfg, &mw_head.self_attn, &ms_lazy.head_qsa.layer, base_qk, 0, 0, 1, p0, s);
        ms_lazy.head_seq_offset = @intCast(p0);
        ms_lazy.head_pos_base = 0;
        ms_lazy.last_stream = try cmm.cloneArr(base_last);
        ms_lazy.last_pos = @intCast(p0 - 1);
        ms_lazy.has_last_stream = true;

        var qsa_snap0 = try ms_sync.head_qsa.snapshot();
        defer qsa_snap0.deinit();

        var ts_sync = try model_mod.SlotState.init(alloc, 40);
        defer ts_sync.deinit();
        var ts_lazy = try model_mod.SlotState.init(alloc, 40);
        defer ts_lazy.deinit();

        var out_sync: abi.ForwardOut = .{};
        g_force_sync_draft_for_test = true;
        try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_sync);

        var out_lazy: abi.ForwardOut = .{};
        g_force_sync_draft_for_test = false;
        try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_lazy);

        try std.testing.expectEqual(out_sync.round.n, out_lazy.round.n);
        try std.testing.expectEqual(out_sync.round.accepted, out_lazy.round.accepted);
        try std.testing.expectEqual(out_sync.round.next_token, out_lazy.round.next_token);
        try std.testing.expectEqual(out_sync.round.rows, out_lazy.round.rows);
        try std.testing.expectEqual(out_sync.round.position, out_lazy.round.position);
        try std.testing.expectEqualSlices(u32, out_sync.round.tokens[0..out_sync.round.n], out_lazy.round.tokens[0..out_lazy.round.n]);
        try std.testing.expectEqual(ms_sync.head_kv.len, ms_lazy.head_kv.len);
        try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 1e-4, s);

        // Verify headNormRot + attnPrepFromJoined ON vs OFF parity across draftStep.
        {
            const prev_hnr = g_head_norm_rot_flag.load(.monotonic);
            const prev_ajf = g_attn_joined_fast_flag.load(.monotonic);
            defer {
                g_head_norm_rot_flag.store(prev_hnr, .monotonic);
                g_attn_joined_fast_flag.store(prev_ajf, .monotonic);
            }
            ms_lazy.last_pos = @intCast(p0 - 1);
            try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_lazy.last_stream);
            ms_lazy.last_stream = try cmm.cloneArr(base_last);
            var out_ref_hnr: abi.ForwardOut = .{};
            g_force_sync_draft_for_test = false;
            g_head_norm_rot_flag.store(1, .monotonic);
            g_attn_joined_fast_flag.store(1, .monotonic);
            try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_ref_hnr);
            try std.testing.expectEqual(out_sync.round.n, out_ref_hnr.round.n);
            try std.testing.expectEqual(out_sync.round.accepted, out_ref_hnr.round.accepted);
            try std.testing.expectEqual(out_sync.round.next_token, out_ref_hnr.round.next_token);
            try std.testing.expectEqualSlices(u32, out_sync.round.tokens[0..out_sync.round.n], out_ref_hnr.round.tokens[0..out_ref_hnr.round.n]);
            try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 2e-2, s);
        }

        // Verify Wave 63D fusions ON vs OFF exact draft/verify token match across draftStep.
        {
            const prev_gdn_sf = g_gdn_verify_superfuse_flag.load(.monotonic);
            const prev_rt = h8m.setFusedRouterOverrideForTest(1);
            const prev_s1 = h8m.setS1ReuseRotOverrideForTest(1);
            defer {
                g_gdn_verify_superfuse_flag.store(prev_gdn_sf, .monotonic);
                _ = h8m.setFusedRouterOverrideForTest(prev_rt);
                _ = h8m.setS1ReuseRotOverrideForTest(prev_s1);
            }
            ms_lazy.last_pos = @intCast(p0 - 1);
            try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_lazy.last_stream);
            ms_lazy.last_stream = try cmm.cloneArr(base_last);
            var out_ref_w63: abi.ForwardOut = .{};
            g_force_sync_draft_for_test = false;
            g_gdn_verify_superfuse_flag.store(1, .monotonic);
            try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_ref_w63);
            try std.testing.expectEqual(out_sync.round.n, out_ref_w63.round.n);
            try std.testing.expectEqual(out_sync.round.accepted, out_ref_w63.round.accepted);
            try std.testing.expectEqual(out_sync.round.next_token, out_ref_w63.round.next_token);
            try std.testing.expectEqualSlices(u32, out_sync.round.tokens[0..out_sync.round.n], out_ref_w63.round.tokens[0..out_ref_w63.round.n]);
            try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 2e-2, s);
        }

        // Also test stop_ids early stop parity by stopping on the first drafted token.
        var stop_tok_buf = [_]u32{out_sync.round.next_token};
        if (out_sync.round.accepted > 0) stop_tok_buf[0] = out_sync.round.tokens[1];
        f_base.stop_ids = abi.Span(u32).of(&stop_tok_buf);

        ms_sync.last_pos = @intCast(p0 - 1);
        ms_lazy.last_pos = @intCast(p0 - 1);
        try ms_sync.restoreHead(@intCast(p0), &qsa_snap0);
        try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
        cmm.freeArr(&ms_sync.last_stream);
        cmm.freeArr(&ms_lazy.last_stream);
        ms_sync.last_stream = try cmm.cloneArr(base_last);
        ms_lazy.last_stream = try cmm.cloneArr(base_last);

        var out_stop_sync: abi.ForwardOut = .{};
        g_force_sync_draft_for_test = true;
        try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_stop_sync);

        var out_stop_lazy: abi.ForwardOut = .{};
        g_force_sync_draft_for_test = false;
        try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_stop_lazy);

        try std.testing.expectEqual(out_stop_sync.round.n, out_stop_lazy.round.n);
        try std.testing.expectEqual(out_stop_sync.round.accepted, out_stop_lazy.round.accepted);
        try std.testing.expectEqual(out_stop_sync.round.next_token, out_stop_lazy.round.next_token);
        try std.testing.expectEqual(out_stop_sync.round.position, out_stop_lazy.round.position);
        try std.testing.expectEqualSlices(u32, out_stop_sync.round.tokens[0..out_stop_sync.round.n], out_stop_lazy.round.tokens[0..out_stop_lazy.round.n]);
        try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 1e-4, s);

        // Quick 4-iter A/B timing of draftStep (sync vs pipelined lazy)
        f_base.stop_ids = .{};
        var sum_sync_ns: u64 = 0;
        var sum_lazy_ns: u64 = 0;
        for (0..4) |_| {
            ms_sync.last_pos = @intCast(p0 - 1);
            try ms_sync.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_sync.last_stream);
            ms_sync.last_stream = try cmm.cloneArr(base_last);
            const t0 = mtpProfNowNs();
            g_force_sync_draft_for_test = true;
            try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_sync);
            sum_sync_ns += mtpProfNowNs() - t0;

            ms_lazy.last_pos = @intCast(p0 - 1);
            try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_lazy.last_stream);
            ms_lazy.last_stream = try cmm.cloneArr(base_last);
            const t1 = mtpProfNowNs();
            g_force_sync_draft_for_test = false;
            try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_lazy);
            sum_lazy_ns += mtpProfNowNs() - t1;
        }
        std.debug.print(
            "  draftStep 40L (d=2, kick=8): sync={d:.2}ms | lazy_pipelined={d:.2}ms\n",
            .{
                @as(f64, @floatFromInt(sum_sync_ns)) / (4.0 * 1e6),
                @as(f64, @floatFromInt(sum_lazy_ns)) / (4.0 * 1e6),
            },
        );

        // Verify lazy-draft parity & timing WITH has_ple=true (PLE on layer 1, null on layer 0).
        {
            const ple_hash = try ple_table.NgramHash.init(vocab, 3, 2, 128, 1, 777, 1, 0);
            const nh: usize = ple_hash.n_heads; // 4
            const last_h = nh - 1;
            const total_rows: usize = @intCast(ple_hash.offsets[last_h] + ple_hash.vocab[last_h]);
            const ple_dim: u32 = 256; // nh * 256 = 1024 == ple_embed_dim / 2 (or 512 -> 2048)
            const row_bytes: usize = @as(usize, ple_dim) * 2;
            const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
            const mem = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
            var ple_tbl: ple_table.EmbeddedBf16Table = .{
                .allocator = alloc,
                .files = &.{},
                .shards = &.{},
                .rows = total_rows,
                .dim = ple_dim,
                .payload_bytes = total_rows * row_bytes,
                .held = mem,
            };
            defer ple_tbl.unhold();
            const tbl_u16 = std.mem.bytesAsSlice(u16, mem[0 .. total_rows * row_bytes]);
            for (tbl_u16, 0..) |*v, idx| {
                const f: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 64.0;
                const bits: u32 = @bitCast(f);
                v.* = @intCast(bits >> 16);
            }

            const emb_c: c_int = @intCast(nh * ple_dim);
            var pw_l1: ple.PleWeights = .{
                .key_proj = .{ .bf16 = .{ .ctx = null } },
                .value_proj = .{ .bf16 = .{ .ctx = null } },
                .joined_kv = try mtp_test_c.makeHint8(0x8201, 5 * 2048, emb_c, 0.03, s),
                .norm_key = try mtp_test_c.makeBf16(0x8202, &[_]c_int{ 4, 2048 }, 0.4, s),
                .norm_query = try mtp_test_c.makeBf16(0x8203, &[_]c_int{ 4, 2048 }, 0.4, s),
                .norm_conv = try mtp_test_c.makeBf16(0x8204, &[_]c_int{ 4, 2048 }, 0.4, s),
                .conv_w = try mtp_test_c.makeBf16(0x8205, &[_]c_int{ 8192, 4, 1 }, 0.15, s),
            };
            defer pw_l1.deinit();

            layers[1].ple = pw_l1;
            defer layers[1].ple = null;
            mdl.ple_hash = ple_hash;
            mdl.ple_table = ple_tbl;
            defer {
                mdl.ple_hash = .{ .ngram_size = 0, .heads_per_ngram = 0, .n_heads = 0, .eos = 0 };
                mdl.ple_table = .{ .allocator = alloc, .files = &.{}, .shards = &.{}, .rows = 0, .dim = 0, .payload_bytes = 0 };
            }

            var cfg_ple = cfg;
            cfg_ple.ple_layer_idx = 1;
            cfg_ple.ple_conv_kernel = 4;
            cfg_ple.ngram_size = 3;
            cfg_ple.ngram_eos = 0;
            mdl.config = &cfg_ple;
            defer mdl.config = &cfg;

            const ple_init_conv = try mtp_test_c.makeBf16(0x8206, &[_]c_int{ 1, 6, 8192 }, 0.2, s);
            defer _ = mlx.mlx_array_free(ple_init_conv);

            const resetPlePair = struct {
                fn run(ts_a: *model_mod.SlotState, ts_b: *model_mod.SlotState, init_c: Array) !void {
                    ts_a.ple_state.deinit();
                    ts_b.ple_state.deinit();
                    ts_a.ple_state.prev = .{ 11, 22, 0, 0, 0, 0, 0, 0 };
                    ts_b.ple_state.prev = .{ 11, 22, 0, 0, 0, 0, 0, 0 };
                    ts_a.ple_state.prev_valid = true;
                    ts_b.ple_state.prev_valid = true;
                    ts_a.ple_state.conv_state = try cmm.cloneArr(init_c);
                    ts_b.ple_state.conv_state = try cmm.cloneArr(init_c);
                }
            }.run;

            // Normal PLE parity
            try resetPlePair(&ts_sync, &ts_lazy, ple_init_conv);
            f_base.stop_ids = .{};
            ms_sync.last_pos = @intCast(p0 - 1);
            ms_lazy.last_pos = @intCast(p0 - 1);
            try ms_sync.restoreHead(@intCast(p0), &qsa_snap0);
            try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_sync.last_stream);
            cmm.freeArr(&ms_lazy.last_stream);
            ms_sync.last_stream = try cmm.cloneArr(base_last);
            ms_lazy.last_stream = try cmm.cloneArr(base_last);

            g_force_sync_draft_for_test = true;
            try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_sync);
            g_force_sync_draft_for_test = false;
            try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_lazy);

            try std.testing.expectEqual(out_sync.round.n, out_lazy.round.n);
            try std.testing.expectEqual(out_sync.round.accepted, out_lazy.round.accepted);
            try std.testing.expectEqual(out_sync.round.next_token, out_lazy.round.next_token);
            try std.testing.expectEqual(out_sync.round.position, out_lazy.round.position);
            try std.testing.expectEqualSlices(u32, out_sync.round.tokens[0..out_sync.round.n], out_lazy.round.tokens[0..out_lazy.round.n]);
            try std.testing.expectEqualSlices(u32, ts_sync.ple_state.prev[0..2], ts_lazy.ple_state.prev[0..2]);
            try mtp_test_c.expectArrClose(ts_sync.ple_state.conv_state, ts_lazy.ple_state.conv_state, 1e-4, s);
            try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 1e-4, s);

            // Stop-token hit PLE parity (verifies commitRound PLE state_len when open.tree.len is trimmed!)
            var ple_stop_buf = [_]u32{out_sync.round.next_token};
            if (out_sync.round.accepted > 0) ple_stop_buf[0] = out_sync.round.tokens[1];
            f_base.stop_ids = abi.Span(u32).of(&ple_stop_buf);
            try resetPlePair(&ts_sync, &ts_lazy, ple_init_conv);
            ms_sync.last_pos = @intCast(p0 - 1);
            ms_lazy.last_pos = @intCast(p0 - 1);
            try ms_sync.restoreHead(@intCast(p0), &qsa_snap0);
            try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
            cmm.freeArr(&ms_sync.last_stream);
            cmm.freeArr(&ms_lazy.last_stream);
            ms_sync.last_stream = try cmm.cloneArr(base_last);
            ms_lazy.last_stream = try cmm.cloneArr(base_last);

            g_force_sync_draft_for_test = true;
            try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_stop_sync);
            g_force_sync_draft_for_test = false;
            try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_stop_lazy);

            try std.testing.expectEqual(out_stop_sync.round.n, out_stop_lazy.round.n);
            try std.testing.expectEqual(out_stop_sync.round.accepted, out_stop_lazy.round.accepted);
            try std.testing.expectEqual(out_stop_sync.round.next_token, out_stop_lazy.round.next_token);
            try std.testing.expectEqual(out_stop_sync.round.position, out_stop_lazy.round.position);
            try std.testing.expectEqualSlices(u32, out_stop_sync.round.tokens[0..out_stop_sync.round.n], out_stop_lazy.round.tokens[0..out_stop_lazy.round.n]);
            try std.testing.expectEqualSlices(u32, ts_sync.ple_state.prev[0..2], ts_lazy.ple_state.prev[0..2]);
            try mtp_test_c.expectArrClose(ts_sync.ple_state.conv_state, ts_lazy.ple_state.conv_state, 1e-4, s);
            try mtp_test_c.expectArrClose(ms_sync.last_stream, ms_lazy.last_stream, 1e-4, s);

            // 4-iter A/B timing with PLE
            f_base.stop_ids = .{};
            var sum_ple_sync_ns: u64 = 0;
            var sum_ple_lazy_ns: u64 = 0;
            for (0..4) |_| {
                try resetPlePair(&ts_sync, &ts_lazy, ple_init_conv);
                ms_sync.last_pos = @intCast(p0 - 1);
                try ms_sync.restoreHead(@intCast(p0), &qsa_snap0);
                cmm.freeArr(&ms_sync.last_stream);
                ms_sync.last_stream = try cmm.cloneArr(base_last);
                const tp0 = mtpProfNowNs();
                g_force_sync_draft_for_test = true;
                try draftStep(&mdl, &mw_head, &ts_sync, &ms_sync, &f_base, &out_sync);
                sum_ple_sync_ns += mtpProfNowNs() - tp0;

                ms_lazy.last_pos = @intCast(p0 - 1);
                try ms_lazy.restoreHead(@intCast(p0), &qsa_snap0);
                cmm.freeArr(&ms_lazy.last_stream);
                ms_lazy.last_stream = try cmm.cloneArr(base_last);
                const tp1 = mtpProfNowNs();
                g_force_sync_draft_for_test = false;
                try draftStep(&mdl, &mw_head, &ts_lazy, &ms_lazy, &f_base, &out_lazy);
                sum_ple_lazy_ns += mtpProfNowNs() - tp1;
            }
            std.debug.print(
                "  draftStep 40L+PLE (d=2, kick=8): sync={d:.2}ms | lazy_pipelined={d:.2}ms\n",
                .{
                    @as(f64, @floatFromInt(sum_ple_sync_ns)) / (4.0 * 1e6),
                    @as(f64, @floatFromInt(sum_ple_lazy_ns)) / (4.0 * 1e6),
                },
            );
        }
    }
}

test "gpu-q4h8: gdnVerifyTreeFusedAbNormGateRot 30L A/B microbench" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c_dim: c_int = 2 * hk * dk + hv * dv;
    const qs: c_int = c_dim + hv * dv;

    const conv_in = try mtp_test_c.makeBf16(0x9001, &[_]c_int{ 1, 3, c_dim }, 0.1, s);
    defer _ = mlx.mlx_array_free(conv_in);
    const ssm_in = try mtp_test_c.makeBf16(0x9002, &[_]c_int{ 1, hv, dv, dk }, 0.05, s);
    defer _ = mlx.mlx_array_free(ssm_in);
    const conv_w = try mtp_test_c.makeBf16(0x9003, &[_]c_int{ c_dim, 4, 1 }, 0.1, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const a_log = try mtp_test_c.makeBf16(0x9004, &[_]c_int{hv}, 0.2, s);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try mtp_test_c.makeBf16(0x9005, &[_]c_int{hv}, 0.1, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try mtp_test_c.makeBf16(0x9006, &[_]c_int{dv}, 0.5, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const w_ab = try mtp_test_c.makeBf16(0x9007, &[_]c_int{ 2048, 2 * hv }, 0.05, s);
    defer _ = mlx.mlx_array_free(w_ab);
    const q_sc = try mtp_test_c.makeBf16(0x9008, &[_]c_int{1}, 0.01, s);
    defer _ = mlx.mlx_array_free(q_sc);
    const k_sc = try mtp_test_c.makeBf16(0x9009, &[_]c_int{1}, 0.08, s);
    defer _ = mlx.mlx_array_free(k_sc);

    const tree_lin3 = TreeSpec.initLinear(&[_]u32{ 10, 20, 30 });
    var tree_tr5: TreeSpec = .{ .len = 5 };
    tree_tr5.tokens[0..5].* = .{ 10, 20, 21, 30, 31 };
    tree_tr5.parents[0..5].* = .{ -1, 0, 0, 1, 2 };
    tree_tr5.finalize();

    for ([_]struct { name: []const u8, t: TreeSpec, lin: bool }{
        .{ .name = "lin3", .t = tree_lin3, .lin = true },
        .{ .name = "tree5", .t = tree_tr5, .lin = false },
    }) |tc| {
        const tl: c_int = @intCast(tc.t.len);
        const j_all = try mtp_test_c.makeBf16(0x9010 + @as(u64, @intCast(tl)), &[_]c_int{ 1, tl, qs }, 0.3, s);
        defer _ = mlx.mlx_array_free(j_all);
        const x_in = try mtp_test_c.makeBf16(0x9020 + @as(u64, @intCast(tl)), &[_]c_int{ 1, tl, 2048 }, 0.3, s);
        defer _ = mlx.mlx_array_free(x_in);
        var tab_buf: [6 * max_tree_nodes]i32 = undefined;
        gdn_dec.treeTable(tc.t.parents[0..tc.t.len], tab_buf[0 .. 6 * tc.t.len]);
        const tab_arr = mlx.mlx_array_new_data(&tab_buf, &[_]c_int{@intCast(6 * tc.t.len)}, 1, .int32);
        defer _ = mlx.mlx_array_free(tab_arr);

        // Warmup + parity
        {
            var d1 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(
                j_all,
                x_in,
                w_ab,
                conv_in,
                ssm_in,
                conv_w,
                a_log,
                dt_bias,
                q_sc,
                k_sc,
                tab_arr,
                norm_w,
                1e-6,
                hk,
                hv,
                dk,
                dv,
                tl,
                tc.lin,
                .bfloat16,
                s,
            );
            defer d1.deinit();
            var sup = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAbNormGateRot(
                j_all,
                x_in,
                w_ab,
                conv_in,
                ssm_in,
                conv_w,
                a_log,
                dt_bias,
                q_sc,
                k_sc,
                tab_arr,
                norm_w,
                1e-6,
                hk,
                hv,
                dk,
                dv,
                tl,
                tc.lin,
                .bfloat16,
                s,
            );
            defer sup.deinit();
            var rec = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAb(
                j_all,
                x_in,
                w_ab,
                conv_in,
                ssm_in,
                conv_w,
                a_log,
                dt_bias,
                q_sc,
                k_sc,
                tab_arr,
                hk,
                hv,
                dk,
                dv,
                tl,
                tc.lin,
                s,
            );
            defer rec.deinit();
            const ref_xr = try tnx.qwen4.epilogue.gdnNormGateRot(rec.y, j_all, c_dim, qs, norm_w, 1e-6, hv, dv, tl, .bfloat16, s);
            defer _ = mlx.mlx_array_free(ref_xr);
            try mtp_test_c.expectArrClose(ref_xr, sup.x_rot, 1e-3, s);
            try mtp_test_c.expectArrClose(ref_xr, d1.x_rot, 1e-3, s);
        }

        const reps: usize = 6;
        var d1_b_ns: u64 = 0;
        var d1_e_ns: u64 = 0;
        var sup_b_ns: u64 = 0;
        var sup_e_ns: u64 = 0;
        var ref_b_ns: u64 = 0;
        var ref_e_ns: u64 = 0;
        for (0..reps) |_| {
            var d1s: [30]tnx.qwen4.epilogue.GdnVerifyTreeRotOut = undefined;
            const td0 = mtpProfNowNs();
            for (0..30) |gi| {
                d1s[gi] = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(
                    j_all,
                    x_in,
                    w_ab,
                    conv_in,
                    ssm_in,
                    conv_w,
                    a_log,
                    dt_bias,
                    q_sc,
                    k_sc,
                    tab_arr,
                    norm_w,
                    1e-6,
                    hk,
                    hv,
                    dk,
                    dv,
                    tl,
                    tc.lin,
                    .bfloat16,
                    s,
                );
            }
            const td1 = mtpProfNowNs();
            var ev_d: [30]Array = undefined;
            for (0..30) |gi| ev_d[gi] = d1s[gi].x_rot;
            const vd = mlx.mlx_vector_array_new_data(&ev_d, 30);
            defer _ = mlx.mlx_vector_array_free(vd);
            try mlx.check(mlx.mlx_eval(vd));
            const td2 = mtpProfNowNs();
            for (0..30) |gi| d1s[gi].deinit();
            d1_b_ns += td1 - td0;
            d1_e_ns += td2 - td1;

            var sups: [30]tnx.qwen4.epilogue.GdnVerifyTreeRotOut = undefined;
            const ts0 = mtpProfNowNs();
            for (0..30) |gi| {
                sups[gi] = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAbNormGateRot(
                    j_all,
                    x_in,
                    w_ab,
                    conv_in,
                    ssm_in,
                    conv_w,
                    a_log,
                    dt_bias,
                    q_sc,
                    k_sc,
                    tab_arr,
                    norm_w,
                    1e-6,
                    hk,
                    hv,
                    dk,
                    dv,
                    tl,
                    tc.lin,
                    .bfloat16,
                    s,
                );
            }
            const ts1 = mtpProfNowNs();
            var ev_s: [30]Array = undefined;
            for (0..30) |gi| ev_s[gi] = sups[gi].x_rot;
            const vs = mlx.mlx_vector_array_new_data(&ev_s, 30);
            defer _ = mlx.mlx_vector_array_free(vs);
            try mlx.check(mlx.mlx_eval(vs));
            const ts2 = mtpProfNowNs();
            for (0..30) |gi| sups[gi].deinit();
            sup_b_ns += ts1 - ts0;
            sup_e_ns += ts2 - ts1;

            var refs: [30]Array = undefined;
            const tr0 = mtpProfNowNs();
            for (0..30) |gi| {
                var rec = try tnx.qwen4.epilogue.gdnVerifyTreeFusedAb(
                    j_all,
                    x_in,
                    w_ab,
                    conv_in,
                    ssm_in,
                    conv_w,
                    a_log,
                    dt_bias,
                    q_sc,
                    k_sc,
                    tab_arr,
                    hk,
                    hv,
                    dk,
                    dv,
                    tl,
                    tc.lin,
                    s,
                );
                defer rec.deinit();
                refs[gi] = try tnx.qwen4.epilogue.gdnNormGateRot(rec.y, j_all, c_dim, qs, norm_w, 1e-6, hv, dv, tl, .bfloat16, s);
            }
            const tr1 = mtpProfNowNs();
            const vr = mlx.mlx_vector_array_new_data(&refs, 30);
            defer _ = mlx.mlx_vector_array_free(vr);
            try mlx.check(mlx.mlx_eval(vr));
            const tr2 = mtpProfNowNs();
            for (0..30) |gi| _ = mlx.mlx_array_free(refs[gi]);
            ref_b_ns += tr1 - tr0;
            ref_e_ns += tr2 - tr1;
        }
        const rf: f64 = @floatFromInt(reps);
        std.debug.print(
            "  GDN 30L ({s}): 1-disp=(b={d:.2}+e={d:.2}={d:.2}ms) | superfuse=(b={d:.2}+e={d:.2}={d:.2}ms) | 2-launch=(b={d:.2}+e={d:.2}={d:.2}ms)\n",
            .{
                tc.name,
                @as(f64, @floatFromInt(d1_b_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(d1_e_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(d1_b_ns + d1_e_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(sup_b_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(sup_e_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(sup_b_ns + sup_e_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(ref_b_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(ref_e_ns)) / (rf * 1e6),
                @as(f64, @floatFromInt(ref_b_ns + ref_e_ns)) / (rf * 1e6),
            },
        );
    }
}

fn mtpPrefillPrewarmEnabled() bool {
    const cached = g_mtp_prefill_pw_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_MTP_PREFILL")) |v| v[0] == '1' else false;
    g_mtp_prefill_pw_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn zeroArrMtp(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return out;
}

fn prewarmMtpPrefill(s: Stream) !void {
    const hidden: c_int = 2048;
    const kvi_n: c_int = 1664;
    var ev_buf: [16]Array = @splat(.{ .ctx = null });
    defer for (&ev_buf) |*ev_a| cmm.freeArr(ev_a);
    var ev_n: usize = 0;

    if (tnx.hint8Format(@intCast(hidden))) |fmt_2k| {
        const w_2k = try zeroArrMtp(&[_]c_int{ hidden, hidden }, .int8, s);
        defer _ = mlx.mlx_array_free(w_2k);
        const ws_2k = try zeroArrMtp(&[_]c_int{ @divExact(hidden, 256), hidden }, .float32, s);
        defer _ = mlx.mlx_array_free(ws_2k);

        const w_kvi = try zeroArrMtp(&[_]c_int{ kvi_n, hidden }, .int8, s);
        defer _ = mlx.mlx_array_free(w_kvi);
        const ws_kvi = try zeroArrMtp(&[_]c_int{ @divExact(hidden, 256), kvi_n }, .float32, s);
        defer _ = mlx.mlx_array_free(ws_kvi);

        const fc_ms = [_]c_int{ 70892, 17723, 1340 };
        for (fc_ms) |m_pw| {
            const x_pw = try zeroArrMtp(&[_]c_int{ m_pw, hidden }, .bfloat16, s);
            defer _ = mlx.mlx_array_free(x_pw);
            var qx_pw = try tnx.quantizeI8(x_pw, fmt_2k, .x, s);
            defer qx_pw.deinit();
            if (tnx.blockConfigFor(fmt_2k, m_pw, hidden, hidden)) |cfg_fc| {
                ev_buf[ev_n] = try tnx.gemmI8Block(qx_pw.q, w_2k, qx_pw.s, ws_2k, cfg_fc, .bfloat16, s);
                ev_n += 1;
            }
            if (m_pw != 70892) {
                if (tnx.blockConfigFor(fmt_2k, m_pw, kvi_n, hidden)) |cfg_kvi| {
                    ev_buf[ev_n] = try tnx.gemmI8Block(qx_pw.q, w_kvi, qx_pw.s, ws_kvi, cfg_kvi, .bfloat16, s);
                    ev_n += 1;
                }
            }
        }
    }

    const rn_x1 = try zeroArrMtp(&[_]c_int{ 1, 64, 8192 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(rn_x1);
    const rn_w1 = try zeroArrMtp(&[_]c_int{8192}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(rn_w1);
    ev_buf[ev_n] = try cmm.rmsNorm(rn_x1, rn_w1, 1e-6, s);
    ev_n += 1;

    const rn_x2 = try zeroArrMtp(&[_]c_int{ 1, 64, 2, 256 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(rn_x2);
    const rn_w2 = try zeroArrMtp(&[_]c_int{256}, .bfloat16, s);
    defer _ = mlx.mlx_array_free(rn_w2);
    ev_buf[ev_n] = try cmm.rmsNorm(rn_x2, rn_w2, 1e-6, s);
    ev_n += 1;

    const rp_x = try zeroArrMtp(&[_]c_int{ 1, 2, 64, 256 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(rp_x);
    var rp_out = mlx.mlx_array_new();
    {
        errdefer _ = mlx.mlx_array_free(rp_out);
        try mlx.check(mlx.mlx_fast_rope(&rp_out, rp_x, 64, false, .{ .value = 10000000.0, .has_value = true }, 1.0, 0, .{ .ctx = null }, s));
    }
    ev_buf[ev_n] = rp_out;
    ev_n += 1;

    if (ev_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
}

/// Prewarm MTP `observeTrunk` prefill Metal PSOs (`fc_hid`/`fc_emb`, `joined_kvi`, `rmsNorm`, `mlx_fast_rope`)
/// during model load when `MLX_SERVE_QWEN4_PREWARM_MTP_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!mtpPrefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !tnx.nax()) return;
    if (g_mtp_prefill_prewarmed.swap(true, .acq_rel)) return;
    prewarmMtpPrefill(s) catch |e| {
        log.warn("[qwen4_hint8] MTP prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
}

fn prewarmVerifyDecode(m: *const load_mod.LoadedModel, max_w: c_int, s: Stream) !void {
    const c = m.config;
    var gw_opt: ?*const gdn.GdnWeights = null;
    var aw_opt: ?*const attn.FullAttnWeights = null;
    for (m.layers) |*l| {
        switch (l.attn) {
            .linear => |*gw| {
                if (gw_opt == null) gw_opt = gw;
            },
            .full => |*aw| {
                if (aw_opt == null) aw_opt = aw;
            },
        }
        if (gw_opt != null and aw_opt != null) break;
    }

    const kd_f: f32 = @floatFromInt(@max(@as(u32, 1), c.linear_key_head_dim));
    const q_scale_pw = try cmm.scalarOf(1.0 / kd_f, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q_scale_pw);
    const k_scale_pw = try cmm.scalarOf(1.0 / @sqrt(kd_f), .bfloat16, s);
    defer _ = mlx.mlx_array_free(k_scale_pw);

    const hidden: c_int = @intCast(c.hidden_size);
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const conv_dim: c_int = 2 * hk * dk + hv * dv;
    const val_dim: c_int = hv * dv;
    const qkvz_stride: c_int = conv_dim + val_dim;
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;

    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const topk: c_int = if (ratio > 0) @divTrunc(@as(c_int, @intCast(c.indexer_budget)), ratio) else 512;
    const qkvi_stride: c_int = h_count * 2 * hd + 2 * kv_h * hd + (n_idx + 1) * idx_hd;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));

    const can_gdn = blk_gdn: {
        const gw = gw_opt orelse break :blk_gdn false;
        const jab = gw.joined_ab orelse break :blk_gdn false;
        break :blk_gdn (jab == .bf16 and dk == 128 and dv == 128 and @rem(hv, 2) == 0 and hv >= 2 and @rem(conv_dim, 4) == 0);
    };
    var conv_in_pw: Array = if (can_gdn) try zeroArrMtp(&[_]c_int{ 1, 3, conv_dim }, .bfloat16, s) else .{ .ctx = null };
    defer cmm.freeArr(&conv_in_pw);
    var ssm_in_pw: Array = if (can_gdn) try zeroArrMtp(&[_]c_int{ 1, hv, dv, dk }, state_dt, s) else .{ .ctx = null };
    defer cmm.freeArr(&ssm_in_pw);

    const can_attn = aw_opt != null and hd == 256 and rope_dims == 64 and n_idx == 4 and idx_hd == 128 and ratio > 0;
    var pv_hist_pw: Array = if (can_attn) try zeroArrMtp(&[_]c_int{ 1, 64, idx_hd }, .bfloat16, s) else .{ .ctx = null };
    defer cmm.freeArr(&pv_hist_pw);
    var hist_k_pw: Array = if (can_attn) try zeroArrMtp(&[_]c_int{ 1, kv_h, 256, hd }, .bfloat16, s) else .{ .ctx = null };
    defer cmm.freeArr(&hist_k_pw);
    var hist_v_pw: Array = if (can_attn) try zeroArrMtp(&[_]c_int{ 1, kv_h, 256, hd }, .bfloat16, s) else .{ .ctx = null };
    defer cmm.freeArr(&hist_v_pw);

    const fuse_qsa = qsaFuseDecEnabled();
    const fast_gdn = gdnStateFastCommitEnabled();
    const moe_gmode = h8m.groupedMoeMode();
    const moe_gmin = h8m.groupedMinM();
    const moe_e: c_int = @intCast(c.num_experts);
    const moe_topk: c_int = @intCast(c.num_experts_per_tok);
    const moe_inter: c_int = @intCast(c.moe_intermediate_size);
    const moe_hw_opt: ?*const @FieldType(h8m.RoutedExperts, "hint8") = if (m.layers.len > 0 and m.layers[0].moe.routed == .hint8)
        &m.layers[0].moe.routed.hint8
    else
        null;
    const prewarm_grouped_moe = (moe_hw_opt != null and moe_gmode >= 2 and moe_e > 0 and moe_e <= 256 and
        moe_topk > 0 and moe_inter >= 256 and @rem(moe_inter, 256) == 0 and @rem(hidden, 256) == 0);
    const hc_w_opt: ?*const hc.HcWeights = if (m.layers.len > 0) &m.layers[0].hc_attn else null;
    const prewarm_hc = blk_hc: {
        const hw = hc_w_opt orelse break :blk_hc false;
        break :blk_hc (hc.hcSplitMode() == 2 and hw.down == .hint8 and hw.up == .hint8 and
            hw.inject != null and hw.inject.? == .bf16 and c.hc_count == 4 and
            c.hidden_size <= 4096 and hw.down.hint8.rows == 256);
    };

    var m_w: c_int = 2;
    while (m_w <= max_w) : (m_w += 1) {
        var ev_buf: [64]Array = @splat(.{ .ctx = null });
        var ev_n: usize = 0;
        var owned_buf: [96]Array = @splat(.{ .ctx = null });
        var owned_n: usize = 0;
        defer for (owned_buf[0..owned_n]) |*arr| cmm.freeArr(arr);

        if (prewarm_hc) {
            const hw = hc_w_opt.?;
            const use_jhs = hw.up_jhs_q.ctx != null and hw.up_jhs_s.ctx != null;
            const uq = if (use_jhs) hw.up_jhs_q else hw.up.hint8.q;
            const us = if (use_jhs) hw.up_jhs_s else hw.up.hint8.s;
            const h_pw = try zeroArrMtp(&[_]c_int{ 1, m_w, 4 * hidden }, .bfloat16, s);
            owned_buf[owned_n] = h_pw;
            owned_n += 1;
            const pout_pw = try zeroArrMtp(&[_]c_int{ 1, m_w, hidden }, .bfloat16, s);
            owned_buf[owned_n] = pout_pw;
            owned_n += 1;
            const pinj_pw = try zeroArrMtp(&[_]c_int{ 1, m_w, 4, 1 }, .bfloat16, s);
            owned_buf[owned_n] = pinj_pw;
            owned_n += 1;

            const nrd_w = try tnx.qwen4.hc.hcNormRotDown(h_pw, hw.norm_w, hw.down.hint8.q, hw.down.hint8.s, hw.inject.?.bf16, pout_pw, pinj_pw, 4, hidden, 256, m_w, c.rms_norm_eps, s);
            inline for (.{ nrd_w.h_next, nrd_w.n4, nrd_w.down_part, nrd_w.inj_part }) |arr| {
                if (arr.ctx != null) {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
            }
            const upm_w = if (use_jhs)
                try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd_w.down_part, uq, us, nrd_w.n4, nrd_w.inj_part, 4, hidden, m_w, s)
            else
                try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd_w.down_part, uq, us, nrd_w.n4, nrd_w.inj_part, 4, hidden, m_w, s);
            inline for (.{ upm_w.mixed, upm_w.inj }) |arr| {
                if (arr.ctx != null) {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
            }
            ev_buf[ev_n] = upm_w.mixed;
            ev_n += 1;

            const nrd_nw = try tnx.qwen4.hc.hcNormRotDown(h_pw, hw.norm_w, hw.down.hint8.q, hw.down.hint8.s, hw.inject.?.bf16, null, null, 4, hidden, 256, m_w, c.rms_norm_eps, s);
            inline for (.{ nrd_nw.h_next, nrd_nw.n4, nrd_nw.down_part, nrd_nw.inj_part }) |arr| {
                if (arr.ctx != null) {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
            }
            const upm_nw = if (use_jhs)
                try tnx.qwen4.hc.hcSiluRotUpMix2JhsWithInj(nrd_nw.down_part, uq, us, nrd_nw.n4, nrd_nw.inj_part, 4, hidden, m_w, s)
            else
                try tnx.qwen4.hc.hcSiluRotUpMix2WithInj(nrd_nw.down_part, uq, us, nrd_nw.n4, nrd_nw.inj_part, 4, hidden, m_w, s);
            inline for (.{ upm_nw.mixed, upm_nw.inj }) |arr| {
                if (arr.ctx != null) {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
            }
            ev_buf[ev_n] = upm_nw.mixed;
            ev_n += 1;
        }

        if (can_gdn) {
            const gw = gw_opt.?;
            const a_log_use = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;
            const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, m_w);
            const j_gdn = try zeroArrMtp(&[_]c_int{ 1, m_w, qkvz_stride }, .bfloat16, s);
            owned_buf[owned_n] = j_gdn;
            owned_n += 1;
            const x_gdn = try zeroArrMtp(&[_]c_int{ 1, m_w, hidden }, .bfloat16, s);
            owned_buf[owned_n] = x_gdn;
            owned_n += 1;
            const tree_tab = try zeroArrMtp(&[_]c_int{6 * m_w}, .int32, s);
            owned_buf[owned_n] = tree_tab;
            owned_n += 1;

            const r1 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_gdn, x_gdn, gw.joined_ab.?.bf16, conv_in_pw, ssm_in_pw, gw.conv1d_w, a_log_use, gw.dt_bias, q_scale_pw, k_scale_pw, tree_tab, gw.norm_w, c.rms_norm_eps, hk, hv, dk, dv, m_w, true, xrot_dt, s);
            inline for (.{ r1.x_rot, r1.k, r1.v, r1.gb, r1.conv_input }) |arr| {
                owned_buf[owned_n] = arr;
                owned_n += 1;
            }
            ev_buf[ev_n] = r1.x_rot;
            ev_n += 1;

            {
                const r2 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatch(j_gdn, x_gdn, gw.joined_ab.?.bf16, conv_in_pw, ssm_in_pw, gw.conv1d_w, a_log_use, gw.dt_bias, q_scale_pw, k_scale_pw, tree_tab, gw.norm_w, c.rms_norm_eps, hk, hv, dk, dv, m_w, false, xrot_dt, s);
                inline for (.{ r2.x_rot, r2.k, r2.v, r2.gb, r2.conv_input }) |arr| {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
                ev_buf[ev_n] = r2.x_rot;
                ev_n += 1;
            }

            if (fast_gdn) {
                const r3 = try tnx.qwen4.epilogue.gdnVerifyTreeSingleDispatchWithFinalState(j_gdn, x_gdn, gw.joined_ab.?.bf16, conv_in_pw, ssm_in_pw, gw.conv1d_w, a_log_use, gw.dt_bias, q_scale_pw, k_scale_pw, tree_tab, gw.norm_w, c.rms_norm_eps, hk, hv, dk, dv, m_w, true, xrot_dt, s);
                inline for (.{ r3.x_rot, r3.k, r3.v, r3.gb, r3.conv_input, r3.conv_out, r3.state_out }) |arr| {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
                ev_buf[ev_n] = r3.x_rot;
                ev_n += 1;
                ev_buf[ev_n] = r3.state_out;
                ev_n += 1;
            }
        }

        if (can_attn) {
            const aw = aw_opt.?;
            const xrot_dt = h8l.preRotatedDtype(&aw.o_proj, m_w);
            const j_attn = try zeroArrMtp(&[_]c_int{ m_w, qkvi_stride }, .bfloat16, s);
            owned_buf[owned_n] = j_attn;
            owned_n += 1;
            const ang_pw = try zeroArrMtp(&[_]c_int{m_w * rope_dims}, .float32, s);
            owned_buf[owned_n] = ang_pw;
            owned_n += 1;
            const attn_o = try zeroArrMtp(&[_]c_int{ 1, h_count, m_w, hd }, .bfloat16, s);
            owned_buf[owned_n] = attn_o;
            owned_n += 1;

            const p1 = try tnx.qwen4.epilogue.attnPrepFromJoined(j_attn, aw.q_norm, aw.k_norm, ang_pw, h_count, kv_h, m_w, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s);
            inline for (.{ p1.q_rope, p1.k_rope, p1.v_t, p1.k_raw }) |arr| {
                owned_buf[owned_n] = arr;
                owned_n += 1;
            }
            ev_buf[ev_n] = p1.q_rope;
            ev_n += 1;

            var q_idx_pw: Array = .{ .ctx = null };
            const idx_q_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
            if (fuse_qsa and (idx_q_dt == .bfloat16 or idx_q_dt == .float16 or idx_q_dt == .float32)) {
                const p2 = try tnx.qwen4.epilogue.attnPrepFromJoinedWithIdxQ(j_attn, aw.q_norm, aw.k_norm, aw.idx_q_norm, ang_pw, h_count, kv_h, m_w, rope_dims, n_idx, idx_hd, true, c.rms_norm_eps, s);
                inline for (.{ p2.q_rope, p2.k_rope, p2.v_t, p2.k_raw, p2.q_idx }) |arr| {
                    owned_buf[owned_n] = arr;
                    owned_n += 1;
                }
                q_idx_pw = p2.q_idx;
                ev_buf[ev_n] = p2.q_idx;
                ev_n += 1;
            } else {
                q_idx_pw = try zeroArrMtp(&[_]c_int{ 1, n_idx, m_w, idx_hd }, .bfloat16, s);
                owned_buf[owned_n] = q_idx_pw;
                owned_n += 1;
            }

            const rot_o = try tnx.qwen4.epilogue.attnGateMulRot(attn_o, j_attn, h_count, m_w, qkvi_stride, xrot_dt, s);
            owned_buf[owned_n] = rot_o;
            owned_n += 1;
            ev_buf[ev_n] = rot_o;
            ev_n += 1;

            const scores_pw = try tnx.qsa.qsaScoreFused(q_idx_pw, pv_hist_pw, s);
            owned_buf[owned_n] = scores_pw;
            owned_n += 1;
            const top_blk = try tnx.qsa.qsaSelectTopBlocks(scores_pw, 64 * ratio, m_w, 64, ratio, topk, s);
            owned_buf[owned_n] = top_blk;
            owned_n += 1;
            ev_buf[ev_n] = top_blk;
            ev_n += 1;

            if (fuse_qsa and (m_w <= 8 or (treeVerifyV2Enabled() and m_w <= 16))) {
                const cand_raw = try zeroArrMtp(&[_]c_int{ 1, 2 * ratio, idx_hd }, .bfloat16, s);
                owned_buf[owned_n] = cand_raw;
                owned_n += 1;
                const g_arr_pw = try zeroArrMtp(&[_]c_int{2 * m_w * ratio}, .int32, s);
                owned_buf[owned_n] = g_arr_pw;
                owned_n += 1;
                const v_arr_pw = try zeroArrMtp(&[_]c_int{2 * m_w}, .int32, s);
                owned_buf[owned_n] = v_arr_pw;
                owned_n += 1;
                const sc_ex = try tnx.qsa.qsaScoreDecodeWithExtra(q_idx_pw, pv_hist_pw, null, cand_raw, aw.idx_k_norm, g_arr_pw, v_arr_pw, m_w, 64, 2, ratio, 0, rope_dims, 64 * ratio, c.rope_theta, c.rms_norm_eps, s);
                owned_buf[owned_n] = sc_ex;
                owned_n += 1;
                ev_buf[ev_n] = sc_ex;
                ev_n += 1;
            }

            var anc_vals: [16]u32 = undefined;
            for (0..@intCast(m_w)) |ai| anc_vals[ai] = (@as(u32, 1) << @intCast(ai + 1)) - 1;
            const anc_pw = mlx.mlx_array_new_data(&anc_vals, &[_]c_int{m_w}, 1, .uint32);
            owned_buf[owned_n] = anc_pw;
            owned_n += 1;
            const sdpa_o = try tnx.qsa.qsaGatherSdpaTreeExact(p1.q_rope, hist_k_pw, hist_v_pw, p1.k_rope, p1.v_t, top_blk, anc_pw, 256, ratio, attn_scale, 0, s);
            owned_buf[owned_n] = sdpa_o;
            owned_n += 1;
            ev_buf[ev_n] = sdpa_o;
            ev_n += 1;

            if (m_w == 1 or m_w == max_w) {
                const sc_sp_pw = try zeroArrMtp(&[_]c_int{ 1, m_w, 24576 }, .float32, s);
                owned_buf[owned_n] = sc_sp_pw;
                owned_n += 1;
                const sp_blk = try tnx.qsa.qsaSelectTopBlocks(sc_sp_pw, 24576 * ratio - m_w, m_w, 24576, ratio, topk, s);
                owned_buf[owned_n] = sp_blk;
                owned_n += 1;
                ev_buf[ev_n] = sp_blk;
                ev_n += 1;
            }
        }

        if (prewarm_grouped_moe and m_w >= moe_gmin) {
            const mhw = moe_hw_opt.?;
            const tp_pw = m_w * moe_topk;
            if (tp_pw <= 256) {
                var idx_vals: [256]u32 = undefined;
                for (0..@intCast(tp_pw)) |ii| idx_vals[ii] = @intCast(ii % @as(usize, @intCast(moe_e)));
                const inds_pw = mlx.mlx_array_new_data(&idx_vals, &[_]c_int{tp_pw}, 1, .uint32);
                owned_buf[owned_n] = inds_pw;
                owned_n += 1;
                const xr_pw = try zeroArrMtp(&[_]c_int{ m_w, hidden }, .bfloat16, s);
                owned_buf[owned_n] = xr_pw;
                owned_n += 1;
                const sc_pw = try zeroArrMtp(&[_]c_int{ m_w, moe_topk }, .bfloat16, s);
                owned_buf[owned_n] = sc_pw;
                owned_n += 1;
                const sh_pw = try zeroArrMtp(&[_]c_int{ m_w, hidden }, .bfloat16, s);
                owned_buf[owned_n] = sh_pw;
                owned_n += 1;
                const gt_pw = try zeroArrMtp(&[_]c_int{m_w}, .bfloat16, s);
                owned_buf[owned_n] = gt_pw;
                owned_n += 1;

                var grp_pw = try tnx.hint8_moe_fused.moeGroupSmallM(inds_pw, tp_pw, moe_e, s);
                defer grp_pw.deinit();
                const gu_q_pw = mhw.decodeGuQ();
                const gu_s_pw = mhw.decodeGuS();
                const dn_q_pw = mhw.decodeDnQ();
                const dn_s_pw = mhw.decodeDnS();
                const y1_pw = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(xr_pw, gu_q_pw, gu_s_pw, &grp_pw, null, tp_pw, moe_inter * 2, hidden, moe_topk, true, .bfloat16, s);
                owned_buf[owned_n] = y1_pw;
                owned_n += 1;
                const act_pw = try tnx.hint8_moe_fused.swigluRotHint8(y1_pw, .bfloat16, s);
                owned_buf[owned_n] = act_pw;
                owned_n += 1;
                const y2_pw = try tnx.hint8_moe_fused.moeGroupedGemvV2B256(act_pw, dn_q_pw, dn_s_pw, &grp_pw, sc_pw, tp_pw, hidden, moe_inter, moe_topk, false, .bfloat16, s);
                owned_buf[owned_n] = y2_pw;
                owned_n += 1;
                const sum_sh_pw = try tnx.hint8_moe_fused.moeSumTopKWithShared(y2_pw, sh_pw, gt_pw, m_w, hidden, moe_topk, .bfloat16, s);
                owned_buf[owned_n] = sum_sh_pw;
                owned_n += 1;
                ev_buf[ev_n] = sum_sh_pw;
                ev_n += 1;
                const s2_m5_pw = try tnx.hint8_moe_fused.moeGemvStage2WeightedSum(act_pw, dn_q_pw, dn_s_pw, inds_pw, sc_pw, m_w, hidden, moe_inter, moe_topk, .bfloat16, s);
                owned_buf[owned_n] = s2_m5_pw;
                owned_n += 1;
                ev_buf[ev_n] = s2_m5_pw;
                ev_n += 1;
            }
        }

        if (ev_n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
    }
    if (sampledFastVerifyEnabled() and c.vocab_size > 0) {
        const vocab_pw: c_int = @intCast(c.vocab_size);
        const logits_pw = try zeroArrMtp(&[_]c_int{ max_w, vocab_pw }, .float32, s);
        defer _ = mlx.mlx_array_free(logits_pw);
        const mask_pw = try zeroArrMtp(&[_]c_int{vocab_pw}, .bool_, s);
        defer _ = mlx.mlx_array_free(mask_pw);
        const sm_on_pw: abi.Array = .{ .ctx = mask_pw.ctx };
        const sm_off_pw: abi.Array = .{};
        var draft_pw: [16]u32 = @splat(0);
        const st2_pw = [_]c_int{ 1, 1 };

        var w_pw: c_int = 1;
        while (w_pw <= max_w) : (w_pw += 1) {
            var l_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(l_sl);
            try mlx.check(mlx.mlx_slice(&l_sl, logits_pw, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ w_pw, vocab_pw }, 2, &st2_pw, 2, s));
            const dt_opt: ?[]const u32 = if (w_pw >= 2) draft_pw[0..@intCast(@min(w_pw - 1, 16))] else null;
            inline for (.{ sm_off_pw, sm_on_pw }) |sm_case| {
                inline for (.{ @as(u32, 20), @as(u32, 64) }) |tk_case| {
                    var fst = try fastSampleVerifySearch(l_sl, sm_case, 0.6, tk_case, 0.95, 0.05, dt_opt, s);
                    defer fst.deinit();
                    const ev_tk = [_]Array{ fst.accept_p, fst.topk_ids, fst.topk_probs };
                    const ev_vec = mlx.mlx_vector_array_new_data(&ev_tk, ev_tk.len);
                    defer _ = mlx.mlx_vector_array_free(ev_vec);
                    try mlx.check(mlx.mlx_eval(ev_vec));
                }
            }
        }
    }
    _ = mlx.mlx_clear_cache();
    log.info("[qwen4_hint8] prewarmed verify decode PSOs (M=2..{d}, qsa_fuse={}, gdn_fast={}, hc={})\n", .{ max_w, fuse_qsa, fast_gdn, prewarm_hc });
}

/// Prewarm dynamic tree-verify decode PSOs (`M = 2..TREE_W`, `GDN`, `Attn`, `QSA`) at model load
/// to avoid mid-decode Metal shader JIT compilation stalls when speculative width varies.
pub fn prewarmVerifyDecodeIfEnabled(m: *const load_mod.LoadedModel, s: Stream) void {
    if (!mlx.streamIsGpu(s) or !tnx.nax()) return;
    if (m.dflash2 == null and (m.mtp == null or configuredDraftDepth() == 0)) return;
    if (m.dflash2 == null and !qsaFuseDecEnabled() and !gdnStateFastCommitEnabled() and !prewarmQsaDecEnvEnabled() and !sampledFastVerifyEnabled()) return;
    if (g_mtp_verify_dec_prewarmed.swap(true, .acq_rel)) return;
    const tw = dflash2_mod.treeWidth();
    const max_w: c_int = @intCast(@min(@max(tw, 8), 16));
    prewarmVerifyDecode(m, max_w, s) catch |e| {
        log.warn("[qwen4_hint8] MTP verify decode prewarm failed: {s}\n", .{@errorName(e)});
    };
}

/// Focused copy-draft regression coverage, exposed for the dedicated GPU test filter.
pub fn runCopyDraftResidualRegression(st: Stream) !void {
    try runSmallPositiveResidualRegression(st);
    const vocab: usize = 64;
    const drafts = [_]u32{ 3, 11 };
    const rows = drafts.len + 1;
    const target_accept = [_]f32{ 0.5, 0.5 };
    const compact: dflash2_mod.Dflash2State.SampledDraftCompact = .{};
    const no_mask: abi.Array = .{ .ctx = null };

    // Every row has exactly two tokens with positive mass. Different draft tokens
    // at the two positions catch using the first token for a later rejection.
    var logits_host: [rows * vocab]f32 = @splat(-std.math.inf(f32));
    var probs_host: [rows * vocab]f32 = @splat(0.0);
    for (0..rows) |row| {
        for (drafts) |tok| {
            logits_host[row * vocab + tok] = 0.0;
            probs_host[row * vocab + tok] = 0.5;
        }
    }
    const shape = [_]c_int{ @intCast(rows), @intCast(vocab) };
    const logits = mlx.mlx_array_new_data(&logits_host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const target_p = mlx.mlx_array_new_data(&probs_host, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(target_p);

    // top_k=0 must use the full-vocabulary Metal draw; top_k=2 must use
    // the sharded top-k search and host draw. Assert dispatch explicitly.
    for ([_]u32{ 0, 2 }) |top_k| {
        var state = try fastSampleVerifySearch(logits, no_mask, 1.0, top_k, 1.0, 0.0, &drafts, st);
        defer state.deinit();
        try std.testing.expectEqual(top_k != 0, state.is_topk);
        try mlx.check(mlx.mlx_array_eval(state.accept_p));
        const accept_p = mlx.mlx_array_data_float32(state.accept_p) orelse return error.MtpVerifyUnreadable;
        for (target_accept, 0..) |p, row| {
            try std.testing.expectApproxEqAbs(p, accept_p[row], 1e-6);
        }

        var rejection_counts: [drafts.len]usize = @splat(0);
        var bonus_count: usize = 0;
        for (0..rows) |accepted| {
            const rejecting = accepted < drafts.len;
            const copy_tok = if (rejecting) drafts[accepted] else drafts[drafts.len - 1];
            var found_seed = false;
            for (0..256) |seed_idx| {
                const seed: u64 = @intCast(seed_idx);
                if (decideSampledAcceptPrefix(drafts.len, @intCast(drafts.len), &target_accept, compact.chosen_q[0..drafts.len], true, seed) != accepted) continue;

                // Select a witness where drawing p would return the copy token.
                // Thus the pre-fix implementation deterministically fails, without
                // a statistical frequency assertion or relying on a lucky seed.
                const plain_fast = try fastSampleVerifyDrawRow(&state, accepted, 0, null, null, seed, st);
                if (plain_fast != copy_tok) continue;
                const plain_slow = try sampleBonusOrResidualToken(target_p, accepted, drafts.len, false, copy_tok, &compact, vocab, seed, st);
                if (plain_slow != copy_tok) continue;

                const fast = try fastSampleVerifySolo(logits, no_mask, 1.0, top_k, 1.0, 0.0, &drafts, @intCast(drafts.len), true, &compact, seed, st);
                const fast_repeat = try fastSampleVerifySolo(logits, no_mask, 1.0, top_k, 1.0, 0.0, &drafts, @intCast(drafts.len), true, &compact, seed, st);
                const slow = try sampleBonusOrResidualToken(target_p, accepted, drafts.len, true, copy_tok, &compact, vocab, seed, st);
                const slow_repeat = try sampleBonusOrResidualToken(target_p, accepted, drafts.len, true, copy_tok, &compact, vocab, seed, st);

                std.debug.print("[copy-residual] top_k={d} accepted={d} seed={d}\n", .{ top_k, accepted, seed });
                try std.testing.expectEqual(accepted, fast.accepted_cap);
                try std.testing.expectEqual(fast.accepted_cap, fast_repeat.accepted_cap);
                try std.testing.expectEqual(fast.bonus_tok, fast_repeat.bonus_tok);
                try std.testing.expectEqual(slow, slow_repeat);
                if (rejecting) {
                    // max(0, p - one_hot(copy_tok)) has only the other token
                    // in its support, even though p(copy_tok) is nonzero.
                    const other_tok = drafts[1 - accepted];
                    try std.testing.expectEqual(other_tok, fast.bonus_tok);
                    try std.testing.expectEqual(other_tok, slow);
                    rejection_counts[accepted] += 1;
                } else {
                    // No rejection: the ordinary bonus draw may return the last
                    // copied token. Applying a copy residual here would forbid it.
                    try std.testing.expectEqual(plain_fast, fast.bonus_tok);
                    try std.testing.expectEqual(plain_slow, slow);
                    bonus_count += 1;
                }
                found_seed = true;
                break;
            }
            try std.testing.expect(found_seed);
        }
        for (rejection_counts) |count| try std.testing.expect(count > 0);
        try std.testing.expect(bonus_count > 0);
    }
}

/// Direct conditional draws avoid searching for the extremely rare rejection of a near-certain copy.
/// Also covers the shared generic residual modes and the exactly-zero fallback.
pub fn runSmallPositiveResidualRegression(st: Stream) !void {
    const vocab: usize = 64;
    const copy_tok: u32 = 3;
    const other_tok: u32 = 11;
    const draft = [_]u32{copy_tok};
    const no_mask: abi.Array = .{ .ctx = null };
    const copy_ids_host = [_]i32{@intCast(copy_tok)};
    const copy_q_host = [_]f32{1.0};
    const copy_ids = mlx.mlx_array_new_data(&copy_ids_host, &[_]c_int{ 1, 1 }, 2, .int32);
    defer _ = mlx.mlx_array_free(copy_ids);
    const copy_q = mlx.mlx_array_new_data(&copy_q_host, &[_]c_int{ 1, 1 }, 2, .float32);
    defer _ = mlx.mlx_array_free(copy_q);
    // K=2 deliberately bypasses the copy-specific Metal branch, retaining positive residual
    // on a candidate even when p(copy) rounds to 1 and 1 - sum(p(candidates)) rounds to zero.
    const generic_ids_host = [_]i32{ @intCast(copy_tok), @intCast(other_tok) };
    const generic_q_host = [_]f32{ 1.0, 0.0 };
    const generic_ids = mlx.mlx_array_new_data(&generic_ids_host, &[_]c_int{ 1, 2 }, 2, .int32);
    defer _ = mlx.mlx_array_free(generic_ids);
    const generic_q = mlx.mlx_array_new_data(&generic_q_host, &[_]c_int{ 1, 2 }, 2, .float32);
    defer _ = mlx.mlx_array_free(generic_q);
    var full_q_host: [vocab]f32 = @splat(0.0);
    full_q_host[copy_tok] = 1.0;
    const full_q = mlx.mlx_array_new_data(&full_q_host, &[_]c_int{ 1, @intCast(vocab) }, 2, .float32);
    defer _ = mlx.mlx_array_free(full_q);
    // Borrowed fixtures: the array handles above own their lifetimes.
    const compact_full: dflash2_mod.Dflash2State.SampledDraftCompact = .{ .cand_probs = full_q };
    const compact_generic: dflash2_mod.Dflash2State.SampledDraftCompact = .{ .cand_ids = generic_ids, .cand_probs = generic_q };
    const compact_copy: dflash2_mod.Dflash2State.SampledDraftCompact = .{};

    for ([_]f32{ 0x1p-21, 0x1p-30, 0.0 }) |mass| {
        var logits_host: [vocab]f32 = @splat(-std.math.inf(f32));
        var probs_host: [vocab]f32 = @splat(0.0);
        probs_host[copy_tok] = 1.0 - mass;
        probs_host[other_tok] = mass;
        logits_host[copy_tok] = @log(probs_host[copy_tok]);
        if (mass > 0.0) logits_host[other_tok] = @log(mass);
        const logits = mlx.mlx_array_new_data(&logits_host, &[_]c_int{ 1, @intCast(vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(logits);
        const target_p = mlx.mlx_array_new_data(&probs_host, &[_]c_int{ 1, @intCast(vocab) }, 2, .float32);
        defer _ = mlx.mlx_array_free(target_p);
        const expected = if (mass > 0.0) other_tok else copy_tok;

        for ([_]u32{ 0, 2 }) |top_k| {
            var state = try fastSampleVerifySearch(logits, no_mask, 1.0, top_k, 1.0, 0.0, &draft, st);
            defer state.deinit();
            try std.testing.expectEqual(top_k != 0, state.is_topk);
            if (mass == 0x1p-30) {
                try mlx.check(mlx.mlx_array_eval(state.accept_p));
                const ap = mlx.mlx_array_data_float32(state.accept_p) orelse return error.MtpVerifyUnreadable;
                try std.testing.expectEqual(@as(f32, 1.0), ap[0]);
            }
            for ([_]u64{ 0, 17 }) |seed| {
                const copy_draw = try fastSampleVerifyDrawRow(&state, 0, 1, copy_ids, copy_q, seed, st);
                const generic_draw = try fastSampleVerifyDrawRow(&state, 0, 1, generic_ids, generic_q, seed, st);
                const full_draw = try fastSampleVerifyDrawRow(&state, 0, 2, null, full_q, seed, st);
                try std.testing.expectEqual(expected, copy_draw);
                try std.testing.expectEqual(expected, generic_draw);
                try std.testing.expectEqual(expected, full_draw);
            }
        }
        for ([_]u64{ 0, 17 }) |seed| {
            const copy_draw = try sampleBonusOrResidualToken(target_p, 0, 1, true, copy_tok, &compact_copy, vocab, seed, st);
            const generic_draw = try sampleBonusOrResidualToken(target_p, 0, 1, false, copy_tok, &compact_generic, vocab, seed, st);
            const full_draw = try sampleBonusOrResidualToken(target_p, 0, 1, false, copy_tok, &compact_full, vocab, seed, st);
            try std.testing.expectEqual(expected, copy_draw);
            try std.testing.expectEqual(expected, generic_draw);
            try std.testing.expectEqual(expected, full_draw);
        }
    }
}

/// Wave 5C parity helper verifying:
/// 1. Zero-sort sampled fast verify (`fastSampleVerifySearch` + `fastSampleVerifyDrawRow`) matches
///    `targetFilteredProbs` `accept_p` within `maxAbsDiff <= 1e-5` (and bit-exact repeat on draws)
///    across `top_p=0.95/top_k=0`, `top_p=0.95/top_k=20`, `min_p=0.05`, `temp=1.0/0.6`,
///    with/without `suppress_mask`, across `float32`/`bfloat16`/`float16` and non-contiguous stride
///    at `vocab=248320`, `W=8`.
/// 2. `GROUP_PLE_FUSED=1` and `GROUP_GDN_BATCACHE=1` match baseline (`=0`) in `trunkVerifyForwardGroup`
///    across 2 committed group rounds, and clean up batch cache buffers cleanly.
pub fn runWave5cSampledParity(st: Stream) !void {
    if (mlx.noGpuBackend() or !mlx.streamIsGpu(st)) return;

    // ── Part 1: Zero-sort sampled verify parity at vocab=248320, W=8 ──
    {
        const vocab_v: c_int = 248_320;
        const vocab_pad: c_int = 248_384;
        const w_rows: c_int = 8;
        const kd_n: usize = 7;

        var rk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rk);
        try mlx.check(mlx.mlx_random_key(&rk, 0x5C01_2483));
        const lo_u = mlx.mlx_array_new_float(-10.0);
        defer _ = mlx.mlx_array_free(lo_u);
        const hi_u = mlx.mlx_array_new_float(4.0);
        defer _ = mlx.mlx_array_free(hi_u);

        var logits_pad = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_pad);
        try mlx.check(mlx.mlx_random_uniform(&logits_pad, lo_u, hi_u, &[_]c_int{ w_rows, vocab_pad }, 2, .float32, rk, st));
        try mlx.check(mlx.mlx_array_eval(logits_pad));

        var logits_nc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_nc);
        try mlx.check(mlx.mlx_slice(&logits_nc, logits_pad, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ w_rows, vocab_v }, 2, &[_]c_int{ 1, 1 }, 2, st));

        var logits_f32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_f32);
        try mlx.check(mlx.mlx_contiguous(&logits_f32, logits_nc, false, st));

        var logits_bf16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_bf16);
        try mlx.check(mlx.mlx_astype(&logits_bf16, logits_f32, .bfloat16, st));

        var logits_f16 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(logits_f16);
        try mlx.check(mlx.mlx_astype(&logits_f16, logits_f32, .float16, st));

        const eval_arrs = [_]Array{ logits_f32, logits_bf16, logits_f16 };
        const eval_vec = mlx.mlx_vector_array_new_data(&eval_arrs, eval_arrs.len);
        defer _ = mlx.mlx_vector_array_free(eval_vec);
        try mlx.check(mlx.mlx_eval(eval_vec));

        const mask_host = try std.heap.c_allocator.alloc(bool, @intCast(vocab_v));
        defer std.heap.c_allocator.free(mask_host);
        for (mask_host, 0..) |*mv, idx| mv.* = (idx % 17 == 0);
        const mask_arr = mlx.mlx_array_new_data(mask_host.ptr, &[_]c_int{vocab_v}, 1, .bool_);
        defer _ = mlx.mlx_array_free(mask_arr);
        const mask_on: abi.Array = .{ .ctx = mask_arr.ctx };
        const mask_off: abi.Array = .{};

        // Pick argmax tokens for rows 0..4, a mid-range token for row 5, and a suppressed token for row 6.
        var am_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(am_arr);
        try mlx.check(mlx.mlx_argmax_axis(&am_arr, logits_f32, -1, false, st));
        try mlx.check(mlx.mlx_array_eval(am_arr));
        const am_ptr = mlx.mlx_array_data_int32(am_arr) orelse return error.MtpVerifyUnreadable;
        var draft_toks: [kd_n]u32 = undefined;
        for (0..5) |ri| {
            var tok_cand: u32 = @intCast(am_ptr[ri]);
            if (tok_cand % 17 == 0) tok_cand = (tok_cand + 1) % @as(u32, @intCast(vocab_v));
            draft_toks[ri] = tok_cand;
        }
        draft_toks[5] = 1025;
        draft_toks[6] = 17; // suppressed when mask_on

        var draft_i32_col: [kd_n]i32 = undefined;
        for (0..kd_n) |di| draft_i32_col[di] = @intCast(draft_toks[di]);
        const draft_ids_2d = mlx.mlx_array_new_data(&draft_i32_col, &[_]c_int{ @intCast(kd_n), 1 }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids_2d);

        const ParityCase = struct {
            logits: Array,
            sm: abi.Array,
            temp: f32,
            top_k: u32,
            top_p: f32,
            min_p: f32,
        };
        const cases = [_]ParityCase{
            .{ .logits = logits_f32, .sm = mask_off, .temp = 1.0, .top_k = 0, .top_p = 0.95, .min_p = 0.0 },
            .{ .logits = logits_f32, .sm = mask_on, .temp = 0.6, .top_k = 0, .top_p = 0.95, .min_p = 0.0 },
            .{ .logits = logits_f32, .sm = mask_off, .temp = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.0 },
            .{ .logits = logits_bf16, .sm = mask_on, .temp = 0.6, .top_k = 20, .top_p = 0.95, .min_p = 0.05 },
            .{ .logits = logits_nc, .sm = mask_on, .temp = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
            .{ .logits = logits_f16, .sm = mask_off, .temp = 0.6, .top_k = 0, .top_p = 0.95, .min_p = 0.05 },
        };

        for (cases) |tc| {
            const ref_p = try targetFilteredProbs(tc.logits, tc.sm, tc.temp, tc.top_k, tc.top_p, tc.min_p, st);
            defer _ = mlx.mlx_array_free(ref_p);

            var p_rows = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_rows);
            try mlx.check(mlx.mlx_slice(&p_rows, ref_p, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(kd_n), vocab_v }, 2, &[_]c_int{ 1, 1 }, 2, st));
            var taken_p = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_p);
            try mlx.check(mlx.mlx_take_along_axis(&taken_p, p_rows, draft_ids_2d, -1, st));
            var ref_ap = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ap);
            try mlx.check(mlx.mlx_reshape(&ref_ap, taken_p, &[_]c_int{@intCast(kd_n)}, 1, st));
            try mlx.check(mlx.mlx_array_eval(ref_ap));
            const ref_ptr = mlx.mlx_array_data_float32(ref_ap) orelse return error.MtpVerifyUnreadable;

            var fstate = try fastSampleVerifySearch(tc.logits, tc.sm, tc.temp, tc.top_k, tc.top_p, tc.min_p, &draft_toks, st);
            defer fstate.deinit();
            try mlx.check(mlx.mlx_array_eval(fstate.accept_p));
            const fast_ptr = mlx.mlx_array_data_float32(fstate.accept_p) orelse return error.MtpVerifyUnreadable;

            var max_diff: f32 = 0.0;
            for (0..kd_n) |di| {
                const d = @abs(fast_ptr[di] - ref_ptr[di]);
                if (d > max_diff) max_diff = d;
            }
            if (!(max_diff <= 1e-5)) {
                std.debug.print("[wave5c] sampled fast verify accept_p parity failed: max_diff={d} (temp={d}, k={d}, p={d}, min_p={d}) ref0={d} fast0={d}\n", .{ max_diff, tc.temp, tc.top_k, tc.top_p, tc.min_p, ref_ptr[0], fast_ptr[0] });
                log.err("[wave5c] sampled fast verify accept_p parity failed: max_diff={d} (temp={d}, k={d}, p={d}, min_p={d})\n", .{ max_diff, tc.temp, tc.top_k, tc.top_p, tc.min_p });
                return error.Wave5cSampledParityMismatch;
            }

            // Bit-exact draw determinism on MODE=0.
            const seed_test: u64 = 0xCAFE_BABE_1234_5678;
            const tok_a = try fastSampleVerifyDrawRow(&fstate, 0, 0, null, null, seed_test, st);
            const tok_b = try fastSampleVerifyDrawRow(&fstate, 0, 0, null, null, seed_test, st);
            try std.testing.expectEqual(tok_a, tok_b);
            try std.testing.expect(tok_a < @as(u32, @intCast(vocab_v)));
            if (tc.sm.ctx != null) try std.testing.expect(!mask_host[tok_a]);
        }

        // Bit-exact residual draw repeatability for MODE=1 (compact K=32) and MODE=2 (full-vocab).
        var fstate_res = try fastSampleVerifySearch(logits_f32, mask_on, 0.8, 0, 0.95, 0.0, &draft_toks, st);
        defer fstate_res.deinit();
        var cand_ids_h: [8 * 32]i32 = undefined;
        var cand_q_h: [8 * 32]f32 = undefined;
        for (0..8) |ri| {
            for (0..32) |ki| {
                cand_ids_h[ri * 32 + ki] = @intCast(ri * 100 + ki * 3 + 1);
                cand_q_h[ri * 32 + ki] = 1.0 / 64.0;
            }
        }
        const cids_arr = mlx.mlx_array_new_data(&cand_ids_h, &[_]c_int{ 8, 32 }, 2, .int32);
        defer _ = mlx.mlx_array_free(cids_arr);
        const cprs_arr = mlx.mlx_array_new_data(&cand_q_h, &[_]c_int{ 8, 32 }, 2, .float32);
        defer _ = mlx.mlx_array_free(cprs_arr);
        const r1_a = try fastSampleVerifyDrawRow(&fstate_res, 1, 1, cids_arr, cprs_arr, 0x9988_7766_5544_3322, st);
        const r1_b = try fastSampleVerifyDrawRow(&fstate_res, 1, 1, cids_arr, cprs_arr, 0x9988_7766_5544_3322, st);
        try std.testing.expectEqual(r1_a, r1_b);
        try std.testing.expect(!mask_host[r1_a]);

        var full_q_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full_q_arr);
        try mlx.check(mlx.mlx_softmax_axis(&full_q_arr, logits_f32, -1, true, st));
        try mlx.check(mlx.mlx_array_eval(full_q_arr));
        const r2_a = try fastSampleVerifyDrawRow(&fstate_res, 2, 2, null, full_q_arr, 0x1122_3344_5566_7788, st);
        const r2_b = try fastSampleVerifyDrawRow(&fstate_res, 2, 2, null, full_q_arr, 0x1122_3344_5566_7788, st);
        try std.testing.expectEqual(r2_a, r2_b);
        try std.testing.expect(!mask_host[r2_a]);

        // Sharded top-K fast verify path (top_k <= 64): parity + mode=0/1/2 draw repeatability & validity.
        const TopkParitySpec = struct {
            logits: Array,
            temp: f32,
            top_k: u32,
            exp_k_cap: usize,
        };
        const topk_specs = [_]TopkParitySpec{
            .{ .logits = logits_nc, .temp = 0.8, .top_k = 20, .exp_k_cap = 32 },
            .{ .logits = logits_f32, .temp = 0.7, .top_k = 64, .exp_k_cap = 64 },
        };
        for (topk_specs) |ts| {
            const ref_tk = try targetFilteredProbs(ts.logits, mask_on, ts.temp, ts.top_k, 0.95, 0.05, st);
            defer _ = mlx.mlx_array_free(ref_tk);
            var p_rows_tk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(p_rows_tk);
            try mlx.check(mlx.mlx_slice(&p_rows_tk, ref_tk, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(kd_n), vocab_v }, 2, &[_]c_int{ 1, 1 }, 2, st));
            var taken_tk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_tk);
            try mlx.check(mlx.mlx_take_along_axis(&taken_tk, p_rows_tk, draft_ids_2d, -1, st));
            var ref_ap_tk = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ap_tk);
            try mlx.check(mlx.mlx_reshape(&ref_ap_tk, taken_tk, &[_]c_int{@intCast(kd_n)}, 1, st));
            try mlx.check(mlx.mlx_array_eval(ref_ap_tk));
            const ref_ptr_tk = mlx.mlx_array_data_float32(ref_ap_tk) orelse return error.MtpVerifyUnreadable;

            var fstate_tk = try fastSampleVerifySearch(ts.logits, mask_on, ts.temp, ts.top_k, 0.95, 0.05, &draft_toks, st);
            defer fstate_tk.deinit();
            try std.testing.expect(fstate_tk.is_topk);
            try std.testing.expectEqual(ts.exp_k_cap, fstate_tk.k_cap);

            const ev_tk = [_]Array{ fstate_tk.accept_p, fstate_tk.topk_ids, fstate_tk.topk_probs };
            const ev_tk_vec = mlx.mlx_vector_array_new_data(&ev_tk, ev_tk.len);
            defer _ = mlx.mlx_vector_array_free(ev_tk_vec);
            try mlx.check(mlx.mlx_eval(ev_tk_vec));

            const fast_ptr_tk = mlx.mlx_array_data_float32(fstate_tk.accept_p) orelse return error.MtpVerifyUnreadable;
            var max_diff_tk: f32 = 0.0;
            for (0..kd_n) |di| {
                const d = @abs(fast_ptr_tk[di] - ref_ptr_tk[di]);
                if (d > max_diff_tk) max_diff_tk = d;
            }
            if (!(max_diff_tk <= 1e-5)) {
                std.debug.print("[wave5c] sharded top-k parity failed: max_diff={d} (k={d})\n", .{ max_diff_tk, ts.top_k });
                return error.Wave5cSampledParityMismatch;
            }

            const tk_ids_ptr = mlx.mlx_array_data_int32(fstate_tk.topk_ids) orelse return error.MtpVerifyUnreadable;
            const tk_probs_ptr = mlx.mlx_array_data_float32(fstate_tk.topk_probs) orelse return error.MtpVerifyUnreadable;

            const t0_a = try fastSampleVerifyDrawRow(&fstate_tk, 0, 0, null, null, 0xCAFE_BABE_1234_5678, st);
            const t0_b = try fastSampleVerifyDrawRow(&fstate_tk, 0, 0, null, null, 0xCAFE_BABE_1234_5678, st);
            try std.testing.expectEqual(t0_a, t0_b);
            try std.testing.expect(t0_a < @as(u32, @intCast(vocab_v)));
            try std.testing.expect(!mask_host[t0_a]);

            const t1_a = try fastSampleVerifyDrawRow(&fstate_tk, 1, 1, cids_arr, cprs_arr, 0x9988_7766_5544_3322, st);
            const t1_b = try fastSampleVerifyDrawRow(&fstate_tk, 1, 1, cids_arr, cprs_arr, 0x9988_7766_5544_3322, st);
            try std.testing.expectEqual(t1_a, t1_b);
            try std.testing.expect(t1_a < @as(u32, @intCast(vocab_v)));
            try std.testing.expect(!mask_host[t1_a]);

            const t2_a = try fastSampleVerifyDrawRow(&fstate_tk, 2, 2, null, full_q_arr, 0x1122_3344_5566_7788, st);
            const t2_b = try fastSampleVerifyDrawRow(&fstate_tk, 2, 2, null, full_q_arr, 0x1122_3344_5566_7788, st);
            try std.testing.expectEqual(t2_a, t2_b);
            try std.testing.expect(t2_a < @as(u32, @intCast(vocab_v)));
            try std.testing.expect(!mask_host[t2_a]);

            // Verify drawn tokens come from admitted top-K support of each row.
            const drawn_rows = [_]struct { row: usize, tok: u32 }{
                .{ .row = 0, .tok = t0_a },
                .{ .row = 1, .tok = t1_a },
                .{ .row = 2, .tok = t2_a },
            };
            for (drawn_rows) |dr| {
                var found = false;
                const base = dr.row * fstate_tk.k_cap;
                for (0..fstate_tk.k_cap) |ki| {
                    if (tk_ids_ptr[base + ki] == @as(i32, @intCast(dr.tok)) and tk_probs_ptr[base + ki] > 0.0) {
                        found = true;
                        break;
                    }
                }
                try std.testing.expect(found);
            }
        }
    }

    // ── Part 2: Deliverable 2 (GROUP_GDN_BATCACHE) & Deliverable 3 (GROUP_PLE_FUSED) parity ──
    {
        const alloc = std.heap.c_allocator;
        const vocab_g: c_int = 256;
        const hidden_g: c_int = 2048;
        const hc_g: c_int = 4;
        const hk_g: c_int = 16;
        const hv_g: c_int = 32;
        const dk_g: c_int = 128;
        const dv_g: c_int = 128;
        const conv_dim_g: c_int = 2 * hk_g * dk_g + hv_g * dv_g;

        const ple_hash = try ple_table.NgramHash.init(@intCast(vocab_g), 3, 2, 128, 1, 777, 1, 0);
        const ple_dim_u: u32 = 128;
        const total_rows: usize = @intCast(ple_hash.offsets[ple_hash.n_heads - 1] + ple_hash.vocab[ple_hash.n_heads - 1]);
        const row_bytes: usize = @as(usize, ple_dim_u) * 2;
        const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
        const mem_map = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        var ple_tbl: ple_table.EmbeddedBf16Table = .{
            .allocator = alloc,
            .files = &.{},
            .shards = &.{},
            .rows = total_rows,
            .dim = ple_dim_u,
            .payload_bytes = total_rows * row_bytes,
            .held = mem_map,
        };
        defer ple_tbl.unhold();
        const tbl_u16 = std.mem.bytesAsSlice(u16, mem_map[0 .. total_rows * row_bytes]);
        for (tbl_u16, 0..) |*v_slot, idx| {
            const fv: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 128.0;
            const bits: u32 = @bitCast(fv);
            v_slot.* = @intCast(bits >> 16);
        }

        const cfg_g: cfg_mod.Config = .{
            .vocab_size = @intCast(vocab_g),
            .hidden_size = @intCast(hidden_g),
            .hc_count = @intCast(hc_g),
            .num_attention_heads = 16,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .partial_rotary_factor = 0.25,
            .linear_num_key_heads = @intCast(hk_g),
            .linear_num_value_heads = @intCast(hv_g),
            .linear_key_head_dim = @intCast(dk_g),
            .linear_value_head_dim = @intCast(dv_g),
            .linear_conv_kernel_dim = 4,
            .num_experts = 16,
            .num_experts_per_tok = 8,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .indexer_n_heads = 4,
            .indexer_head_dim = 128,
            .indexer_compress_ratio = 4,
            .indexer_budget = 256,
            .num_hidden_layers = 2,
            .ple_layer_idx = 0,
            .ple_conv_kernel = 4,
            .ngram_size = 3,
            .ngram_eos = 0,
        };

        var gsc_g: gdn.GdnScratch = .{};
        defer gsc_g.deinit();
        try gdn.ensureScratch(&cfg_g, &gsc_g, st);

        const embed_w = try mtp_test_c.makeBf16(0x5C10, &[_]c_int{ vocab_g, hidden_g }, 0.2, st);
        defer _ = mlx.mlx_array_free(embed_w);
        var lm_head = try mtp_test_c.makeHint8(0x5C11, vocab_g, hidden_g, 0.04, st);
        defer lm_head.deinit();
        var ones_hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ones_hidden);
        try mlx.check(mlx.mlx_ones(&ones_hidden, &[_]c_int{hidden_g}, 1, .bfloat16, st));
        try mlx.check(mlx.mlx_array_eval(ones_hidden));

        var hc_a = try mtp_test_c.makeHc(0x5C20, true, st);
        defer hc_a.deinit();
        var hc_m = try mtp_test_c.makeHc(0x5C30, true, st);
        defer hc_m.deinit();
        var mix_hc = try mtp_test_c.makeHc(0x5C40, false, st);
        defer mix_hc.deinit();

        const empty_lw: LinearWeight = .{ .bf16 = .{ .ctx = null } };
        const ple_emb_c: c_int = @intCast(ple_hash.n_heads * ple_dim_u);
        var pw_g: ple.PleWeights = .{
            .key_proj = empty_lw,
            .value_proj = empty_lw,
            .joined_kv = try mtp_test_c.makeHint8(0x5C50, 5 * hidden_g, ple_emb_c, 0.03, st),
            .norm_key = try mtp_test_c.makeBf16(0x5C51, &[_]c_int{ 4, hidden_g }, 0.4, st),
            .norm_query = try mtp_test_c.makeBf16(0x5C52, &[_]c_int{ 4, hidden_g }, 0.4, st),
            .norm_conv = try mtp_test_c.makeBf16(0x5C53, &[_]c_int{ 4, hidden_g }, 0.4, st),
            .conv_w = try mtp_test_c.makeBf16(0x5C54, &[_]c_int{ 8192, 4, 1 }, 0.15, st),
        };
        defer pw_g.deinit();
        var gdn_w = try mtp_test_c.makeGdn(0x5C60, st);
        defer gdn_w.deinit();
        var attn_w = try mtp_test_c.makeFullAttn(0x5C70, st);
        defer attn_w.deinit();
        var moe_w = try mtp_test_c.makeMoe(0x5C80, 16, st);
        defer moe_w.deinit();

        var mdl_layers: [2]load_mod.Layer = .{
            .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = pw_g, .attn = .{ .linear = gdn_w }, .moe = moe_w },
            .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .full = attn_w }, .moe = moe_w },
        };
        var mdl: load_mod.LoadedModel = .{
            .allocator = alloc,
            .config = &cfg_g,
            .s = st,
            .embed_w = embed_w,
            .lm_head = lm_head,
            .layers = &mdl_layers,
            .mixer = mix_hc,
            .ones_hidden = ones_hidden,
            .ple_hash = ple_hash,
            .ple_table = ple_tbl,
            .gdn_scratch = gsc_g,
        };
        defer gsc_g = mdl.gdn_scratch;

        const LocalCache = struct {
            stream: Stream,
            len_val: usize,
            k: Array,
            v: Array,
            conv: Array,
            ssm: Array,

            fn deinit(self: *@This()) void {
                cmm.freeArr(&self.k);
                cmm.freeArr(&self.v);
                cmm.freeArr(&self.conv);
                cmm.freeArr(&self.ssm);
            }
            fn of(h_ptr: abi.Handle) *@This() {
                return @ptrCast(@alignCast(h_ptr));
            }
            fn opLen(h_ptr: abi.Handle, _: u32) callconv(.c) u64 {
                return of(h_ptr).len_val;
            }
            fn opAppend(h_ptr: abi.Handle, layer_i: u32, k_new: abi.Array, v_new: abi.Array, _: u32, st_raw: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
                const sl = of(h_ptr);
                const ms = mlx.mlx_stream{ .ctx = st_raw.ctx };
                if (layer_i == 0 and k_new.ctx != null and v_new.ctx != null) {
                    const ks = mlx.getShape(.{ .ctx = k_new.ctx });
                    const kc = concatSeq(sl.k, .{ .ctx = k_new.ctx }, 2, ms) catch return abi.Verdict.refuse(.failed, "append k");
                    const vc = concatSeq(sl.v, .{ .ctx = v_new.ctx }, 2, ms) catch {
                        _ = mlx.mlx_array_free(kc);
                        return abi.Verdict.refuse(.failed, "append v");
                    };
                    cmm.freeArr(&sl.k);
                    cmm.freeArr(&sl.v);
                    sl.k = kc;
                    sl.v = vc;
                    sl.len_val += @intCast(ks[2]);
                }
                out.* = .{
                    .size = @sizeOf(abi.KvView),
                    .k = .{ .ctx = sl.k.ctx },
                    .v = .{ .ctx = sl.v.ctx },
                    .capacity = @intCast(sl.len_val),
                    .owned = false,
                };
                return .ok;
            }
            fn opAppendRing(h_ptr: abi.Handle, l: u32, k_new: abi.Array, v_new: abi.Array, keep: u32, _: u32, _: u32, st_raw: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
                return opAppend(h_ptr, l, k_new, v_new, keep, st_raw, out);
            }
            fn opView(h_ptr: abi.Handle, _: u32, _: abi.Stream, view: *abi.KvView) callconv(.c) abi.Verdict {
                const sl = of(h_ptr);
                view.* = .{
                    .size = @sizeOf(abi.KvView),
                    .k = .{ .ctx = sl.k.ctx },
                    .v = .{ .ctx = sl.v.ctx },
                    .capacity = @intCast(sl.len_val),
                    .owned = false,
                };
                return .ok;
            }
            fn opRelease(view: *abi.KvView) callconv(.c) void {
                if (view.owned) {
                    if (view.k.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view.k.ctx });
                    if (view.v.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view.v.ctx });
                }
                view.* = .{};
            }
            fn opAppendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
                return .ok;
            }
            fn opState(h_ptr: abi.Handle, _: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
                const sl = of(h_ptr);
                return switch (slot) {
                    .conv => .{ .ctx = sl.conv.ctx },
                    .ssm => .{ .ctx = sl.ssm.ctx },
                    else => .{},
                };
            }
            fn opSetState(h_ptr: abi.Handle, _: u32, slot: abi.StateSlot, val: abi.Array) callconv(.c) abi.Verdict {
                const sl = of(h_ptr);
                var cloned = mlx.mlx_array_new();
                if (val.ctx != null) {
                    if (mlx.mlx_array_set(&cloned, .{ .ctx = val.ctx }) != 0) {
                        _ = mlx.mlx_array_free(cloned);
                        return abi.Verdict.refuse(.failed, "set_state failed");
                    }
                }
                switch (slot) {
                    .conv => {
                        cmm.freeArr(&sl.conv);
                        sl.conv = cloned;
                    },
                    .ssm => {
                        cmm.freeArr(&sl.ssm);
                        sl.ssm = cloned;
                    },
                    else => _ = mlx.mlx_array_free(cloned),
                }
                return .ok;
            }
            fn opStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
                return .{};
            }
            fn opSetStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
                return .ok;
            }
            const ops: abi.CacheOps = .{
                .len = &opLen,
                .append = &opAppend,
                .append_ring = &opAppendRing,
                .view = &opView,
                .release = &opRelease,
                .append_rows = &opAppendRows,
                .state = &opState,
                .set_state = &opSetState,
                .state_rows = &opStateRows,
                .set_state_rows = &opSetStateRows,
            };
        };

        const runTwoGroupRounds = struct {
            fn go(
                m_ref: *load_mod.LoadedModel,
                alloc_ref: std.mem.Allocator,
                s_ref: Stream,
                ple_flag: u8,
                bat_flag: u8,
                conv_dim_v: c_int,
                hv_v: c_int,
                dv_v: c_int,
                dk_v: c_int,
                out_r2: *[2]Array,
            ) !bool {
                const prev_ple = setGroupPleFusedOverrideForTest(ple_flag);
                defer _ = setGroupPleFusedOverrideForTest(prev_ple);
                const prev_bat = setGroupGdnBatCacheOverrideForTest(bat_flag);
                defer _ = setGroupGdnBatCacheOverrideForTest(prev_bat);
                const prev_fin = g_gdn_state_fast_commit_flag.swap(2, .monotonic);
                defer g_gdn_state_fast_commit_flag.store(prev_fin, .monotonic);

                const hist_len_init: c_int = 32;
                var slots_g: [2]model_mod.SlotState = undefined;
                var mtp_g: [2]MtpSlotState = .{ .{}, .{} };
                var caches_g: [2]LocalCache = undefined;
                for (0..2) |bi| {
                    slots_g[bi] = try model_mod.SlotState.init(alloc_ref, 2);
                    caches_g[bi] = .{
                        .stream = s_ref,
                        .len_val = @intCast(hist_len_init),
                        .k = try mtp_test_c.makeBf16(0x5CA0 + @as(u64, bi), &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, s_ref),
                        .v = try mtp_test_c.makeBf16(0x5CB0 + @as(u64, bi), &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, s_ref),
                        .conv = try mtp_test_c.makeBf16(0x5CC0 + @as(u64, bi), &[_]c_int{ 1, 3, conv_dim_v }, 0.2, s_ref),
                        .ssm = try mtp_test_c.makeBf16(0x5CD0 + @as(u64, bi), &[_]c_int{ 1, hv_v, dv_v, dk_v }, 0.1, s_ref),
                    };
                    slots_g[bi].ple_state.prev = .{ @intCast(bi + 5), @intCast(bi + 9), 0, 0, 0, 0, 0, 0 };
                    slots_g[bi].ple_state.prev_valid = true;
                    slots_g[bi].ple_state.conv_state = try mtp_test_c.makeBf16(0x5CE0 + @as(u64, bi), &[_]c_int{ 1, 9, 8192 }, 0.15, s_ref);
                    slots_g[bi].qsa_layers[1].hist_len = hist_len_init;
                    slots_g[bi].qsa_layers[1].pooled = try mtp_test_c.makeBf16(0x5CF0 + @as(u64, bi), &[_]c_int{ 1, @divTrunc(hist_len_init, 4), 128 }, 0.3, s_ref);
                }
                defer {
                    for (&slots_g) |*sl| sl.deinit();
                    for (&mtp_g) |*ms| ms.deinit();
                    for (&caches_g) |*ca| ca.deinit();
                }

                const slot_mut_ptrs = [_]*model_mod.SlotState{ &slots_g[0], &slots_g[1] };
                const mtp_mut_ptrs = [_]*MtpSlotState{ &mtp_g[0], &mtp_g[1] };
                const hdls = [_]abi.Handle{ &caches_g[0], &caches_g[1] };
                const sms = [_]abi.Array{ .{}, .{} };

                var hit_seen = false;
                for (0..2) |rnd_i| {
                    const trees_r = [_]TreeSpec{
                        TreeSpec.initLinear(&[_]u32{ @intCast(10 + rnd_i), @intCast(20 + rnd_i), @intCast(30 + rnd_i) }),
                        TreeSpec.initLinear(&[_]u32{ @intCast(40 + rnd_i), @intCast(50 + rnd_i), @intCast(60 + rnd_i) }),
                    };
                    const off_v: c_int = hist_len_init + @as(c_int, @intCast(rnd_i * 3));
                    const offs = [_]c_int{ off_v, off_v };
                    var caps_r: [2]VerifyCapture = undefined;
                    for (0..2) |bi| try caps_r[bi].initInPlace(1, 1);
                    defer for (0..2) |bi| caps_r[bi].deinit();
                    var logits_r: [2]Array = @splat(.{ .ctx = null });
                    var streams_r: [2]Array = @splat(.{ .ctx = null });
                    defer for (0..2) |bi| {
                        cmm.freeArr(&logits_r[bi]);
                        cmm.freeArr(&streams_r[bi]);
                    };
                    var am_dummy: Array = .{ .ctx = null };
                    defer cmm.freeArr(&am_dummy);

                    if (rnd_i == 1 and bat_flag == 2) {
                        _ = std.c.pthread_mutex_lock(&m_ref.gdn_scratch.bat_mu);
                        hit_seen = if (m_ref.gdn_scratch.bat_cache) |bc|
                            (bc[0].conv_b == 2 and bc[0].ssm_b == 2)
                        else
                            false;
                        _ = std.c.pthread_mutex_unlock(&m_ref.gdn_scratch.bat_mu);
                    }

                    try trunkVerifyForwardGroup(m_ref, &slot_mut_ptrs, &LocalCache.ops, &hdls, &trees_r, &offs, false, &sms, &caps_r, &logits_r, &am_dummy, &streams_r);
                    if (rnd_i == 1) {
                        for (0..2) |bi| {
                            out_r2[bi] = logits_r[bi];
                            logits_r[bi] = .{ .ctx = null };
                        }
                        break;
                    }

                    const full_path = [_]i32{ 0, 1, 2 };
                    var eval_b: CommitEvalBatch = .{};
                    defer eval_b.deinit(alloc_ref);
                    var fin_convs_l: [1]Array = .{try cmm.cloneArr(caps_r[0].gdn_final_convs[0])};
                    var fin_ssms_l: [1]Array = .{try cmm.cloneArr(caps_r[0].gdn_final_ssms[0])};
                    var root_ssms_l: [1]Array = .{.{ .ctx = null }};
                    var conv_ins_l: [1]Array = .{.{ .ctx = null }};
                    defer {
                        cmm.freeArr(&fin_convs_l[0]);
                        cmm.freeArr(&fin_ssms_l[0]);
                    }
                    for (0..2) |bi| {
                        var open_b = OpenRound{
                            .p0 = @intCast(off_v),
                            .tree = trees_r[bi],
                            .verify_stream = streams_r[bi],
                            .verify_cap = caps_r[bi],
                            .cache = hdls[bi],
                            .cache_ops = &LocalCache.ops,
                        };
                        streams_r[bi] = .{ .ctx = null };
                        try caps_r[bi].initInPlace(0, 0);
                        defer open_b.deinit();
                        try commitRoundWithEvalBatchOpts(m_ref, null, slot_mut_ptrs[bi], mtp_mut_ptrs[bi], &open_b, &full_path, &eval_b, true);
                    }
                    if (bat_flag == 2) {
                        try updateBatCacheFromGroupCommit(m_ref, &hdls, &LocalCache.ops, 2, true, false, &fin_convs_l, &fin_ssms_l, &root_ssms_l, &conv_ins_l, &eval_b, s_ref);
                    }
                    eval_b.flush();
                }
                return hit_seen;
            }
        }.go;

        var base_r2: [2]Array = @splat(.{ .ctx = null });
        defer for (&base_r2) |*a| cmm.freeArr(a);
        _ = try runTwoGroupRounds(&mdl, alloc, st, 1, 1, conv_dim_g, hv_g, dv_g, dk_g, &base_r2);

        var ple_r2: [2]Array = @splat(.{ .ctx = null });
        defer for (&ple_r2) |*a| cmm.freeArr(a);
        _ = try runTwoGroupRounds(&mdl, alloc, st, 2, 1, conv_dim_g, hv_g, dv_g, dk_g, &ple_r2);

        var bat_r2: [2]Array = @splat(.{ .ctx = null });
        defer for (&bat_r2) |*a| cmm.freeArr(a);
        const bat_populated = try runTwoGroupRounds(&mdl, alloc, st, 2, 2, conv_dim_g, hv_g, dv_g, dk_g, &bat_r2);
        try std.testing.expect(bat_populated);

        for (0..2) |bi| {
            try mtp_test_c.expectArrClose(base_r2[bi], ple_r2[bi], 2e-2, st);
            try mtp_test_c.expectArrClose(ple_r2[bi], bat_r2[bi], 1e-4, st);
        }

        // Verify invalidateAllBatLayers cleans up cached tensors cleanly.
        invalidateAllBatLayers(&mdl.gdn_scratch, mdl.layers);
        _ = std.c.pthread_mutex_lock(&mdl.gdn_scratch.bat_mu);
        const bc_after = mdl.gdn_scratch.bat_cache.?;
        const conv_b_after = bc_after[0].conv_b;
        const ssm_b_after = bc_after[0].ssm_b;
        const conv_ctx_after = bc_after[0].conv_bat.ctx;
        const ssm_ctx_after = bc_after[0].ssm_bat.ctx;
        _ = std.c.pthread_mutex_unlock(&mdl.gdn_scratch.bat_mu);
        try std.testing.expectEqual(@as(usize, 0), conv_b_after);
        try std.testing.expectEqual(@as(usize, 0), ssm_b_after);
        try std.testing.expect(conv_ctx_after == null);
        try std.testing.expect(ssm_ctx_after == null);
    }
}

test "mtp: wave5c env flags default false and respect =0/=1 overrides" {
    const FlagEntry = struct {
        flag: *std.atomic.Value(u8),
        name: [*:0]const u8,
        func: *const fn () bool,
    };
    const entries = [_]FlagEntry{
        .{ .flag = &g_sampled_fast_verify_flag, .name = "MLX_SERVE_QWEN4_SAMPLED_FAST_VERIFY", .func = &sampledFastVerifyEnabled },
        .{ .flag = &g_group_gdn_batcache_flag, .name = "MLX_SERVE_QWEN4_GROUP_GDN_BATCACHE", .func = &groupGdnBatCacheEnabled },
        .{ .flag = &g_group_gdn_no_root_flag, .name = "MLX_SERVE_QWEN4_GROUP_GDN_NO_ROOT", .func = &groupGdnNoRootEnabled },
        .{ .flag = &g_group_gdn_fuse_i8_flag, .name = "MLX_SERVE_QWEN4_GROUP_GDN_FUSE_I8", .func = &groupGdnFuseI8Enabled },
        .{ .flag = &g_group_gdn_lazy_commit_flag, .name = "MLX_SERVE_QWEN4_GROUP_GDN_LAZY_COMMIT", .func = &groupGdnLazyCommitEnabled },
        .{ .flag = &g_group_ple_fused_flag, .name = "MLX_SERVE_QWEN4_GROUP_PLE_FUSED", .func = &groupPleFusedEnabled },
    };
    for (entries) |ent| {
        const prev_f = ent.flag.load(.monotonic);
        const prev_e: ?[:0]const u8 = if (std.c.getenv(ent.name)) |v|
            try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
        else
            null;
        defer {
            if (prev_e) |pv| {
                _ = mtp_test_c.setenv(ent.name, pv.ptr, 1);
                std.testing.allocator.free(pv);
            } else {
                _ = mtp_test_c.unsetenv(ent.name);
            }
            ent.flag.store(prev_f, .monotonic);
        }
        _ = mtp_test_c.unsetenv(ent.name);
        ent.flag.store(0, .monotonic);
        try std.testing.expect(!ent.func());
        _ = mtp_test_c.setenv(ent.name, "0", 1);
        ent.flag.store(0, .monotonic);
        try std.testing.expect(!ent.func());
        _ = mtp_test_c.setenv(ent.name, "1", 1);
        ent.flag.store(0, .monotonic);
        try std.testing.expect(ent.func());
    }
}

test "mtp: LazyGdnCommitState clears on MtpSlotState.reset and clearLazyGdnCommitForModel" {
    var ms0: MtpSlotState = .{};
    var ms1: MtpSlotState = .{};
    defer ms0.deinit();
    defer ms1.deinit();

    var staged_ptr: ?*LazyGdnLayerArray = try std.heap.c_allocator.create(LazyGdnLayerArray);
    staged_ptr.?.* = @splat(.{});
    defer if (staged_ptr) |p| std.heap.c_allocator.destroy(p);
    staged_ptr.?[0] = .{ .layer_u32 = 0, .valid = true };
    var pl_dummy: Array = .{ .ctx = null };
    var slot_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0);
    var mtp_ptrs: [gdn.max_bat_cache_batch]usize = @splat(0);
    slot_ptrs[0] = 0x1000;
    slot_ptrs[1] = 0x2000;
    mtp_ptrs[0] = @intFromPtr(&ms0);
    mtp_ptrs[1] = @intFromPtr(&ms1);

    publishLazyGdnCommit(0xCAFE, 7, 2, 1, &slot_ptrs, &mtp_ptrs, &pl_dummy, &staged_ptr);
    try std.testing.expect(staged_ptr == null);
    try std.testing.expect(g_lazy_gdn_active.load(.acquire));

    // Resetting any participating MtpSlotState immediately drops the pending lazy commit.
    ms1.reset();
    try std.testing.expect(!g_lazy_gdn_active.load(.acquire));

    staged_ptr = try std.heap.c_allocator.create(LazyGdnLayerArray);
    staged_ptr.?.* = @splat(.{});
    staged_ptr.?[0] = .{ .layer_u32 = 0, .valid = true };
    publishLazyGdnCommit(0xCAFE, 8, 2, 1, &slot_ptrs, &mtp_ptrs, &pl_dummy, &staged_ptr);
    try std.testing.expect(staged_ptr == null);
    try std.testing.expect(g_lazy_gdn_active.load(.acquire));
    clearLazyGdnCommitForModel(0xBEEF); // different model_ptr -> stays active
    try std.testing.expect(g_lazy_gdn_active.load(.acquire));
    clearLazyGdnCommitForModel(0xCAFE); // matching model_ptr -> cleared
    try std.testing.expect(!g_lazy_gdn_active.load(.acquire));
}

test "gpu-q4h8: wave5c sampled fast verify, group gdn batcache, and group ple fused parity" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try runWave5cSampledParity(mlx.gpuStream());
}

// ── Round write set: every array a commit leaves in slot state is evaluated (round_writes.zig) ──

/// The 2-layer test cache (the wave5c group test's): K/V for the full layer, conv/ssm for the GDN layer.
const RwTestCache = struct {
    stream: Stream,
    len_val: usize,
    k: Array,
    v: Array,
    conv: Array,
    ssm: Array,

    fn deinit(self: *@This()) void {
        cmm.freeArr(&self.k);
        cmm.freeArr(&self.v);
        cmm.freeArr(&self.conv);
        cmm.freeArr(&self.ssm);
    }
    fn of(h_ptr: abi.Handle) *@This() {
        return @ptrCast(@alignCast(h_ptr));
    }
    fn opLen(h_ptr: abi.Handle, _: u32) callconv(.c) u64 {
        return of(h_ptr).len_val;
    }
    fn opAppend(h_ptr: abi.Handle, layer_i: u32, k_new: abi.Array, v_new: abi.Array, _: u32, st_raw: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        const sl = of(h_ptr);
        const ms = mlx.mlx_stream{ .ctx = st_raw.ctx };
        if (layer_i == 0 and k_new.ctx != null and v_new.ctx != null) {
            const ks = mlx.getShape(.{ .ctx = k_new.ctx });
            const kc = concatSeq(sl.k, .{ .ctx = k_new.ctx }, 2, ms) catch return abi.Verdict.refuse(.failed, "append k");
            const vc = concatSeq(sl.v, .{ .ctx = v_new.ctx }, 2, ms) catch {
                _ = mlx.mlx_array_free(kc);
                return abi.Verdict.refuse(.failed, "append v");
            };
            cmm.freeArr(&sl.k);
            cmm.freeArr(&sl.v);
            sl.k = kc;
            sl.v = vc;
            sl.len_val += @intCast(ks[2]);
        }
        out.* = .{
            .size = @sizeOf(abi.KvView),
            .k = .{ .ctx = sl.k.ctx },
            .v = .{ .ctx = sl.v.ctx },
            .capacity = @intCast(sl.len_val),
            .owned = false,
        };
        return .ok;
    }
    fn opAppendRing(h_ptr: abi.Handle, l: u32, k_new: abi.Array, v_new: abi.Array, keep: u32, _: u32, _: u32, st_raw: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        return opAppend(h_ptr, l, k_new, v_new, keep, st_raw, out);
    }
    fn opView(h_ptr: abi.Handle, _: u32, _: abi.Stream, view: *abi.KvView) callconv(.c) abi.Verdict {
        const sl = of(h_ptr);
        view.* = .{
            .size = @sizeOf(abi.KvView),
            .k = .{ .ctx = sl.k.ctx },
            .v = .{ .ctx = sl.v.ctx },
            .capacity = @intCast(sl.len_val),
            .owned = false,
        };
        return .ok;
    }
    fn opRelease(view: *abi.KvView) callconv(.c) void {
        if (view.owned) {
            if (view.k.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view.k.ctx });
            if (view.v.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view.v.ctx });
        }
        view.* = .{};
    }
    fn opAppendRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.Array, _: abi.Array, _: u32, _: abi.Stream) callconv(.c) abi.Verdict {
        return .ok;
    }
    fn opState(h_ptr: abi.Handle, _: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
        const sl = of(h_ptr);
        return switch (slot) {
            .conv => .{ .ctx = sl.conv.ctx },
            .ssm => .{ .ctx = sl.ssm.ctx },
            else => .{},
        };
    }
    fn opSetState(h_ptr: abi.Handle, _: u32, slot: abi.StateSlot, val: abi.Array) callconv(.c) abi.Verdict {
        const sl = of(h_ptr);
        var cloned = mlx.mlx_array_new();
        if (val.ctx != null) {
            if (mlx.mlx_array_set(&cloned, .{ .ctx = val.ctx }) != 0) {
                _ = mlx.mlx_array_free(cloned);
                return abi.Verdict.refuse(.failed, "set_state failed");
            }
        }
        switch (slot) {
            .conv => {
                cmm.freeArr(&sl.conv);
                sl.conv = cloned;
            },
            .ssm => {
                cmm.freeArr(&sl.ssm);
                sl.ssm = cloned;
            },
            else => _ = mlx.mlx_array_free(cloned),
        }
        return .ok;
    }
    fn opStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Stream) callconv(.c) abi.Array {
        return .{};
    }
    fn opSetStateRows(_: [*]const abi.Handle, _: u32, _: u32, _: abi.StateSlot, _: abi.Array, _: abi.Stream) callconv(.c) abi.Verdict {
        return .ok;
    }
    const ops: abi.CacheOps = .{
        .len = &opLen,
        .append = &opAppend,
        .append_ring = &opAppendRing,
        .view = &opView,
        .release = &opRelease,
        .append_rows = &opAppendRows,
        .state = &opState,
        .set_state = &opSetState,
        .state_rows = &opStateRows,
        .set_state_rows = &opSetStateRows,
    };
};

test "gpu-q4h8: every array a commit leaves in slot state is evaluated by the next verify (2,000 rounds)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    try runRoundWritesInvariant(mlx.gpuStream());
}

/// An unevaluated array in slot state is a lazy graph that pins the MLX event of every array it reaches until the slot
/// resets; at ~2.2 events per token the served decode reached the process's MTLSharedEvent cap near 31K tokens. This
/// runs 2,000 real verify + commit rounds on a 2-layer model (GDN + full attention with QSA, budget 256, so most rounds
/// are past it), 1,000 with no drafter (the commit evaluates its writes) and 1,000 with a drafter and
/// DEFER_COMMIT=2 (the served mode: the next verify's first step evaluates them). After every verify, on a
/// synchronized stream, every array the slot and its cache hold must be evaluated.
fn runRoundWritesInvariant(st: Stream) !void {
    const alloc = std.heap.c_allocator;
    const vocab_g: c_int = 256;
    const hidden_g: c_int = 2048;
    const hc_g: c_int = 4;
    const hk_g: c_int = 16;
    const hv_g: c_int = 32;
    const dk_g: c_int = 128;
    const dv_g: c_int = 128;
    const conv_dim_g: c_int = 2 * hk_g * dk_g + hv_g * dv_g;

    const ple_hash = try ple_table.NgramHash.init(@intCast(vocab_g), 3, 2, 128, 1, 777, 1, 0);
    const ple_dim_u: u32 = 128;
    const total_rows: usize = @intCast(ple_hash.offsets[ple_hash.n_heads - 1] + ple_hash.vocab[ple_hash.n_heads - 1]);
    const row_bytes: usize = @as(usize, ple_dim_u) * 2;
    const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
    const mem_map = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    var ple_tbl: ple_table.EmbeddedBf16Table = .{
        .allocator = alloc,
        .files = &.{},
        .shards = &.{},
        .rows = total_rows,
        .dim = ple_dim_u,
        .payload_bytes = total_rows * row_bytes,
        .held = mem_map,
    };
    defer ple_tbl.unhold();
    const tbl_u16 = std.mem.bytesAsSlice(u16, mem_map[0 .. total_rows * row_bytes]);
    for (tbl_u16, 0..) |*v_slot, idx| {
        const fv: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 128.0;
        const bits: u32 = @bitCast(fv);
        v_slot.* = @intCast(bits >> 16);
    }

    const cfg_g: cfg_mod.Config = .{
        .vocab_size = @intCast(vocab_g),
        .hidden_size = @intCast(hidden_g),
        .hc_count = @intCast(hc_g),
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = @intCast(hk_g),
        .linear_num_value_heads = @intCast(hv_g),
        .linear_key_head_dim = @intCast(dk_g),
        .linear_value_head_dim = @intCast(dv_g),
        .linear_conv_kernel_dim = 4,
        .num_experts = 16,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
        .num_hidden_layers = 2,
        .ple_layer_idx = 0,
        .ple_conv_kernel = 4,
        .ngram_size = 3,
        .ngram_eos = 0,
    };

    var gsc_g: gdn.GdnScratch = .{};
    defer gsc_g.deinit();
    try gdn.ensureScratch(&cfg_g, &gsc_g, st);

    const embed_w = try mtp_test_c.makeBf16(0x7A10, &[_]c_int{ vocab_g, hidden_g }, 0.2, st);
    defer _ = mlx.mlx_array_free(embed_w);
    var lm_head = try mtp_test_c.makeHint8(0x7A11, vocab_g, hidden_g, 0.04, st);
    defer lm_head.deinit();
    var ones_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_hidden);
    try mlx.check(mlx.mlx_ones(&ones_hidden, &[_]c_int{hidden_g}, 1, .bfloat16, st));
    try mlx.check(mlx.mlx_array_eval(ones_hidden));

    var hc_a = try mtp_test_c.makeHc(0x7A20, true, st);
    defer hc_a.deinit();
    var hc_m = try mtp_test_c.makeHc(0x7A30, true, st);
    defer hc_m.deinit();
    var mix_hc = try mtp_test_c.makeHc(0x7A40, false, st);
    defer mix_hc.deinit();

    const empty_lw: LinearWeight = .{ .bf16 = .{ .ctx = null } };
    const ple_emb_c: c_int = @intCast(ple_hash.n_heads * ple_dim_u);
    var pw_g: ple.PleWeights = .{
        .key_proj = empty_lw,
        .value_proj = empty_lw,
        .joined_kv = try mtp_test_c.makeHint8(0x7A50, 5 * hidden_g, ple_emb_c, 0.03, st),
        .norm_key = try mtp_test_c.makeBf16(0x7A51, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .norm_query = try mtp_test_c.makeBf16(0x7A52, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .norm_conv = try mtp_test_c.makeBf16(0x7A53, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .conv_w = try mtp_test_c.makeBf16(0x7A54, &[_]c_int{ 8192, 4, 1 }, 0.15, st),
    };
    defer pw_g.deinit();
    var gdn_w = try mtp_test_c.makeGdn(0x7A60, st);
    defer gdn_w.deinit();
    var attn_w = try mtp_test_c.makeFullAttn(0x7A70, st);
    defer attn_w.deinit();
    var moe_w = try mtp_test_c.makeMoe(0x7A80, 16, st);
    defer moe_w.deinit();

    var mdl_layers: [2]load_mod.Layer = .{
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = pw_g, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .full = attn_w }, .moe = moe_w },
    };
    var mdl: load_mod.LoadedModel = .{
        .allocator = alloc,
        .config = &cfg_g,
        .s = st,
        .embed_w = embed_w,
        .lm_head = lm_head,
        .layers = &mdl_layers,
        .mixer = mix_hc,
        .ones_hidden = ones_hidden,
        .ple_hash = ple_hash,
        .ple_table = ple_tbl,
        .gdn_scratch = gsc_g,
    };
    defer gsc_g = mdl.gdn_scratch;

    // A drafter whose target layers this 2-layer model does not have: the commit takes the drafter's branch (and its
    // DEFER_COMMIT mode) but captures nothing, so none of its weights are read.
    const drafter: dflash2_mod.Dflash2Weights = .{
        .allocator = alloc,
        .config = .{},
        .s = st,
        .fc = empty_lw,
        .hidden_norm = .{ .ctx = null },
        .norm = .{ .ctx = null },
        .layers = @constCast(&[_]dflash2_mod.Dflash2Layer{}),
    };

    const rounds_per_arm: usize = 1000;
    const hist_len_init: c_int = 32;
    for ([_]bool{ false, true }) |with_drafter| {
        const prev_defer = g_df2_defer_commit_flag.swap(if (with_drafter) 3 else 1, .monotonic);
        defer g_df2_defer_commit_flag.store(prev_defer, .monotonic);
        mdl.dflash2 = if (with_drafter) drafter else null;
        defer mdl.dflash2 = null;

        var slot = try model_mod.SlotState.init(alloc, 2);
        defer slot.deinit();
        var mtp_slot: MtpSlotState = .{};
        defer mtp_slot.deinit();
        var cache: RwTestCache = .{
            .stream = st,
            .len_val = @intCast(hist_len_init),
            .k = try mtp_test_c.makeBf16(0x7AA0, &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, st),
            .v = try mtp_test_c.makeBf16(0x7AB0, &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, st),
            .conv = try mtp_test_c.makeBf16(0x7AC0, &[_]c_int{ 1, 3, conv_dim_g }, 0.2, st),
            .ssm = try mtp_test_c.makeBf16(0x7AD0, &[_]c_int{ 1, hv_g, dv_g, dk_g }, 0.1, st),
        };
        defer cache.deinit();
        slot.ple_state.prev = .{ 5, 9, 0, 0, 0, 0, 0, 0 };
        slot.ple_state.prev_valid = true;
        slot.ple_state.conv_state = try mtp_test_c.makeBf16(0x7AE0, &[_]c_int{ 1, 9, 8192 }, 0.15, st);
        slot.qsa_layers[1].hist_len = hist_len_init;
        slot.qsa_layers[1].pooled = try mtp_test_c.makeBf16(0x7AF0, &[_]c_int{ 1, @divTrunc(hist_len_init, 4), 128 }, 0.3, st);
        try mlx.check(mlx.mlx_synchronize(st));

        var offset: c_int = hist_len_init;
        var r: usize = 0;
        while (true) : (r += 1) {
            const t0: u32 = @intCast(1 + (r * 7) % 250);
            const tree = TreeSpec.initLinear(&[_]u32{ t0, 1 + (t0 + 3) % 250, 1 + (t0 + 11) % 250 });
            var cap: VerifyCapture = undefined;
            try cap.initInPlace(1, 1);
            defer cap.deinit();
            var logits: Array = .{ .ctx = null };
            defer cmm.freeArr(&logits);
            var vstream: Array = .{ .ctx = null };
            defer cmm.freeArr(&vstream);
            try trunkVerifyForward(&mdl, &slot, &RwTestCache.ops, &cache, &tree, offset, false, .{}, null, null, &cap, &logits, &vstream);
            // Serving reads the logits (sampling), which evaluates the verify's last layers.
            try mlx.check(mlx.mlx_array_eval(logits));
            try mlx.check(mlx.mlx_synchronize(st));
            try expectSlotEvaluated(&slot, &cache, with_drafter, r);
            if (r == rounds_per_arm) break;

            const path = [_]i32{ 0, 1, 2 };
            var open = OpenRound{
                .p0 = @intCast(offset),
                .tree = tree,
                .verify_stream = vstream,
                .verify_cap = cap,
                .cache = &cache,
                .cache_ops = &RwTestCache.ops,
            };
            vstream = .{ .ctx = null };
            try cap.initInPlace(0, 0);
            defer open.deinit();
            try commitRoundWithEvalBatchOpts(&mdl, null, &slot, &mtp_slot, &open, &path, null, false);
            offset += 3;
        }
    }
}

fn expectSlotEvaluated(slot: *const model_mod.SlotState, cache: *const RwTestCache, with_drafter: bool, round: usize) !void {
    const Named = struct { name: []const u8, arr: Array };
    var list: [48]Named = undefined;
    var n: usize = 0;
    const ql = &slot.qsa_layers[1];
    for ([_]Named{
        .{ .name = "qsa raw_tail", .arr = ql.raw_tail },
        .{ .name = "qsa prev_block_raw", .arr = ql.prev_block_raw },
        .{ .name = "qsa pooled", .arr = ql.pooled },
        .{ .name = "qsa pooled_buf", .arr = ql.pooled_buf },
        .{ .name = "qsa pooled_q_buf", .arr = ql.pooled_q_buf },
        .{ .name = "qsa pooled_s_buf", .arr = ql.pooled_s_buf },
        .{ .name = "ple conv_state", .arr = slot.ple_state.conv_state },
        .{ .name = "cache k", .arr = cache.k },
        .{ .name = "cache v", .arr = cache.v },
        .{ .name = "cache conv", .arr = cache.conv },
        .{ .name = "cache ssm", .arr = cache.ssm },
    }) |e| {
        list[n] = e;
        n += 1;
    }
    for (ql.pending_k[0..ql.pending_k_len]) |pk| {
        list[n] = .{ .name = "qsa pending_k", .arr = pk };
        n += 1;
    }
    for (list[0..n]) |e| {
        if (e.arr.ctx == null) continue;
        var avail = false;
        try mlx.check(mlx._mlx_array_is_available(&avail, e.arr));
        if (!avail) {
            std.debug.print("  [round writes] drafter={} round {d}: {s} is an unevaluated graph after the verify\n", .{ with_drafter, round, e.name });
            return error.UnevaluatedSlotArray;
        }
    }
}


test "gpu-q4h8: the DFlash2 overlap drafts and commits what the serial rounds do (400 real tree rounds)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    // Control: both slots serial. The two slots share the model (scratch, caches); their taps and drafter context must
    // match before any overlap result means anything.
    try runOverlapParity(mlx.gpuStream(), 2, false);
    // Two taps (trunk layers 0 and 1, layer shift 0), slot B with the overlap.
    try runOverlapParity(mlx.gpuStream(), 2, true);
    // Five taps at the served drafter's shapes, slot B with the overlap; at least 10 rounds with P >= 4.
    try runOverlapParity(mlx.gpuStream(), 5, true);
    // One tap: the overlap does not arm by default (`draft_overlap.arm`); armed through the seam, report how it fares.
    runOverlapParity(mlx.gpuStream(), 1, true) catch |e| std.debug.print("  [overlap parity] one tap (informational): {s}\n", .{@errorName(e)});
}

/// Two slots run the same 400 greedy DFlash2 tree rounds through `draftStep` on a 2-layer model with a real drafter
/// (random Q4-G64 weights, a 64-row window so its ring is full and wraps): one serial, one with
/// MLX_SERVE_QWEN4_DFLASH2_OVERLAP=1. Every round must draft the same tree and commit the same tokens, the drafters'
/// live context rows must stay bit-identical, and the overlap's queued draft must be used and evaluated when it is
/// left in the slot. A suppress mask leaves four live tokens so the walks accept deep paths.
fn runOverlapParity(st: Stream, n_taps: usize, b_overlap: bool) !void {
    const alloc = std.heap.c_allocator;
    // Five taps: the served drafter's weight shapes (5 layers, fc 10240 -> 2048, kv 2048 -> 512, intermediate 6144,
    // selector rank 256, Q4-G64) on a 5-layer trunk (linear, full, linear, linear, linear), tapping every layer.
    // Otherwise a 2-layer trunk and a small drafter. Both keep a 64-row window so the ring is full and wraps early.
    const served = n_taps == 5;
    const n_trunk: usize = if (served) 5 else 2;
    const vocab_g: c_int = 256;
    const hidden_g: c_int = 2048;
    const hc_g: c_int = 4;
    const hk_g: c_int = 16;
    const hv_g: c_int = 32;
    const dk_g: c_int = 128;
    const dv_g: c_int = 128;
    const conv_dim_g: c_int = 2 * hk_g * dk_g + hv_g * dv_g;

    const ple_hash = try ple_table.NgramHash.init(@intCast(vocab_g), 3, 2, 128, 1, 777, 1, 0);
    const ple_dim_u: u32 = 128;
    const total_rows: usize = @intCast(ple_hash.offsets[ple_hash.n_heads - 1] + ple_hash.vocab[ple_hash.n_heads - 1]);
    const row_bytes: usize = @as(usize, ple_dim_u) * 2;
    const map_len = std.mem.alignForward(usize, total_rows * row_bytes, std.heap.pageSize());
    const mem_map = try std.posix.mmap(null, map_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    var ple_tbl: ple_table.EmbeddedBf16Table = .{
        .allocator = alloc,
        .files = &.{},
        .shards = &.{},
        .rows = total_rows,
        .dim = ple_dim_u,
        .payload_bytes = total_rows * row_bytes,
        .held = mem_map,
    };
    defer ple_tbl.unhold();
    const tbl_u16 = std.mem.bytesAsSlice(u16, mem_map[0 .. total_rows * row_bytes]);
    for (tbl_u16, 0..) |*v_slot, idx| {
        const fv: f32 = (@as(f32, @floatFromInt(@mod(idx * 17 + 3, 97))) - 48.0) / 128.0;
        const bits: u32 = @bitCast(fv);
        v_slot.* = @intCast(bits >> 16);
    }

    const cfg_g: cfg_mod.Config = .{
        .vocab_size = @intCast(vocab_g),
        .hidden_size = @intCast(hidden_g),
        .hc_count = @intCast(hc_g),
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .linear_num_key_heads = @intCast(hk_g),
        .linear_num_value_heads = @intCast(hv_g),
        .linear_key_head_dim = @intCast(dk_g),
        .linear_value_head_dim = @intCast(dv_g),
        .linear_conv_kernel_dim = 4,
        .num_experts = 16,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
        .num_hidden_layers = @intCast(n_trunk),
        .ple_layer_idx = 0,
        .ple_conv_kernel = 4,
        .ngram_size = 3,
        .ngram_eos = 0,
    };

    var gsc_g: gdn.GdnScratch = .{};
    defer gsc_g.deinit();
    try gdn.ensureScratch(&cfg_g, &gsc_g, st);

    const embed_w = try mtp_test_c.makeBf16(0x7A10, &[_]c_int{ vocab_g, hidden_g }, 0.2, st);
    defer _ = mlx.mlx_array_free(embed_w);
    var lm_head = try mtp_test_c.makeHint8(0x7A11, vocab_g, hidden_g, 0.04, st);
    defer lm_head.deinit();
    var ones_hidden = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_hidden);
    try mlx.check(mlx.mlx_ones(&ones_hidden, &[_]c_int{hidden_g}, 1, .bfloat16, st));
    try mlx.check(mlx.mlx_array_eval(ones_hidden));

    var hc_a = try mtp_test_c.makeHc(0x7A20, true, st);
    defer hc_a.deinit();
    var hc_m = try mtp_test_c.makeHc(0x7A30, true, st);
    defer hc_m.deinit();
    var mix_hc = try mtp_test_c.makeHc(0x7A40, false, st);
    defer mix_hc.deinit();

    const empty_lw: LinearWeight = .{ .bf16 = .{ .ctx = null } };
    const ple_emb_c: c_int = @intCast(ple_hash.n_heads * ple_dim_u);
    var pw_g: ple.PleWeights = .{
        .key_proj = empty_lw,
        .value_proj = empty_lw,
        .joined_kv = try mtp_test_c.makeHint8(0x7A50, 5 * hidden_g, ple_emb_c, 0.03, st),
        .norm_key = try mtp_test_c.makeBf16(0x7A51, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .norm_query = try mtp_test_c.makeBf16(0x7A52, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .norm_conv = try mtp_test_c.makeBf16(0x7A53, &[_]c_int{ 4, hidden_g }, 0.4, st),
        .conv_w = try mtp_test_c.makeBf16(0x7A54, &[_]c_int{ 8192, 4, 1 }, 0.15, st),
    };
    defer pw_g.deinit();
    var gdn_w = try mtp_test_c.makeGdn(0x7A60, st);
    defer gdn_w.deinit();
    var attn_w = try mtp_test_c.makeFullAttn(0x7A70, st);
    defer attn_w.deinit();
    var moe_w = try mtp_test_c.makeMoe(0x7A80, 16, st);
    defer moe_w.deinit();

    var mdl_layers: [5]load_mod.Layer = .{
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = pw_g, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .full = attn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a, .hc_mlp = hc_m, .ple = null, .attn = .{ .linear = gdn_w }, .moe = moe_w },
    };
    var mdl: load_mod.LoadedModel = .{
        .allocator = alloc,
        .config = &cfg_g,
        .s = st,
        .embed_w = embed_w,
        .lm_head = lm_head,
        .layers = mdl_layers[0..n_trunk],
        .mixer = mix_hc,
        .ones_hidden = ones_hidden,
        .ple_hash = ple_hash,
        .ple_table = ple_tbl,
        .gdn_scratch = gsc_g,
    };
    defer gsc_g = mdl.gdn_scratch;

    const prev_flags = dflash2_mod.setServedFlagsForTest(8);
    defer dflash2_mod.restoreServedFlagsForTest(prev_flags);
    const prev_defer = g_df2_defer_commit_flag.swap(3, .monotonic); // DEFER_COMMIT=2, as served
    defer g_df2_defer_commit_flag.store(prev_defer, .monotonic);
    const prev_ov = dflash2_mod.setOverlapOverrideForTest(1);
    defer _ = dflash2_mod.setOverlapOverrideForTest(prev_ov);
    draft_overlap.reenableForTest();

    // The drafter taps trunk layer 1 (target 0 plus the default layer shift of 1).
    var dcfg: dflash2_mod.Dflash2Config = .{
        .hidden_size = @intCast(hidden_g),
        .vocab_size = @intCast(vocab_g),
        .num_hidden_layers = if (served) 5 else 2,
        .intermediate_size = if (served) 6144 else 512,
        .sliding_window = 64,
        .block_size = 8,
        .mask_token_id = 255,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
        .selector_rank = if (served) 256 else 64,
        .selector_top_k = 16,
        .is_causal = true,
    };
    // Five or two taps: trunk layers 0..n-1 (targets 0..n-1, layer shift 0). One tap: trunk layer 1 (target 0, shift 1).
    dcfg.target_layer_ids = @splat(0);
    if (n_taps >= 2) for (0..n_taps) |ti| {
        dcfg.target_layer_ids[ti] = @intCast(ti);
    };
    dcfg.num_target_layers = n_taps;
    const prev_shift = dflash2_mod.setLayerShiftForTest(if (n_taps >= 2) 0 else 1);
    defer _ = dflash2_mod.setLayerShiftForTest(prev_shift);
    const prev_single = draft_overlap.allow_single_tap_for_test;
    draft_overlap.allow_single_tap_for_test = n_taps == 1;
    defer draft_overlap.allow_single_tap_for_test = prev_single;
    var drafter = try draft_overlap.testing_fixture.drafter(alloc, dcfg, false, 0x7B00, st);
    defer drafter.deinit();
    mdl.dflash2 = drafter;
    defer mdl.dflash2 = null;

    var mask_host: [256]bool = @splat(true);
    for ([_]usize{ 3, 7, 11, 13 }) |t| mask_host[t] = false;
    const mask = mlx.mlx_array_new_data(&mask_host, &[_]c_int{vocab_g}, 1, .bool_);
    defer _ = mlx.mlx_array_free(mask);

    // The drafter's window is full from the first round: it holds `win` rows ending at the trunk's history.
    const win: c_int = @intCast(dcfg.sliding_window);
    const hist_len_init: c_int = 96;
    const Arm = struct {
        slot: model_mod.SlotState,
        mtp: MtpSlotState = .{},
        cache: RwTestCache,
        t1: u32 = 3,
        pos: u32 = 0,
    };
    var arms: [3]Arm = undefined; // [2]: the tap-forms experiment's own slot
    var built: usize = 0;
    defer for (arms[0..built]) |*a| {
        a.mtp.deinit();
        a.cache.deinit();
        a.slot.deinit();
    };
    const seed_cap = try mtp_test_c.makeBf16(0x7B90, &[_]c_int{ 1, win, hidden_g }, 0.5, st);
    defer _ = mlx.mlx_array_free(seed_cap);
    for (0..3) |ai| {
        _ = dflash2_mod.setOverlapOverrideForTest(if (ai == 1) 2 else 1);
        arms[ai] = .{
            .slot = try model_mod.SlotState.init(alloc, n_trunk),
            .pos = @intCast(hist_len_init),
            .cache = .{
                .stream = st,
                .len_val = @intCast(hist_len_init),
                .k = try mtp_test_c.makeBf16(0x7AA0, &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, st),
                .v = try mtp_test_c.makeBf16(0x7AB0, &[_]c_int{ 1, 2, hist_len_init, 256 }, 0.25, st),
                .conv = try mtp_test_c.makeBf16(0x7AC0, &[_]c_int{ 1, 3, conv_dim_g }, 0.2, st),
                .ssm = try mtp_test_c.makeBf16(0x7AD0, &[_]c_int{ 1, hv_g, dv_g, dk_g }, 0.1, st),
            },
        };
        built += 1;
        const a = &arms[ai];
        a.slot.ple_state.prev = .{ 5, 9, 0, 0, 0, 0, 0, 0 };
        a.slot.ple_state.prev_valid = true;
        a.slot.ple_state.conv_state = try mtp_test_c.makeBf16(0x7AE0, &[_]c_int{ 1, 9, 8192 }, 0.15, st);
        a.slot.qsa_layers[1].hist_len = hist_len_init;
        a.slot.qsa_layers[1].pooled = try mtp_test_c.makeBf16(0x7AF0, &[_]c_int{ 1, @divTrunc(hist_len_init, 4), 128 }, 0.3, st);
        const ds = try a.mtp.ensureDflash2(alloc, &mdl.dflash2.?);
        const seeds = [_]Array{ seed_cap, seed_cap, seed_cap, seed_cap, seed_cap };
        try ds.appendContext(&mdl.dflash2.?, seeds[0..n_taps], @intCast(hist_len_init - win));
        a.mtp.has_last_stream = true;
        a.mtp.last_pos = @intCast(hist_len_init - 1);
    }
    try mlx.check(mlx.mlx_synchronize(st));
    try overlapTapForms(&mdl, &arms[2].slot, &arms[2].cache, mask, n_taps, st);

    const rounds: usize = 400;
    const kept0 = draft_overlap.g_kept.load(.monotonic);
    draft_overlap.g_shadow_checked.store(0, .monotonic);
    draft_overlap.g_shadow_mismatch.store(0, .monotonic);
    const shadow0: u64 = 0;
    const shadow_bad0: u64 = 0;
    draft_overlap.test_shadow_check = true;
    defer draft_overlap.test_shadow_check = false;
    var acc_hist: [8]usize = @splat(0);
    var deep_rounds: usize = 0; // rounds that queued a draft with P >= 4 padded rows
    var caps_diff_rounds: usize = 0;
    var caps_diff_first: ?usize = null;
    var rows_diff_rounds: usize = 0;
    var rows_diff_first: ?usize = null;
    for (0..rounds) |r| {
        var caps_got: [2][dflash2_mod.max_target_layers]Array = @splat(@splat(.{ .ctx = null }));
        defer for (&caps_got) |*row| for (row) |*a| cmm.freeArr(a);
        var trees: [2]TreeSpec = .{ .{}, .{} };
        var walks: [2]draft_overlap.Walk = .{ .{}, .{} };
        var outs: [2]abi.ForwardOut = .{ .{}, .{} };
        for (0..2) |ai| {
            _ = dflash2_mod.setOverlapOverrideForTest(if (ai == 1 and b_overlap) 2 else 1);
            const a = &arms[ai];
            var tok_in = [_]u32{a.t1};
            var pos_in = [_]u32{a.pos};
            var caches_in = [_]abi.Handle{&a.cache};
            const f: abi.Forward = .{
                .mode = .decode,
                .rows = 1,
                .tokens = abi.Span(u32).of(&tok_in),
                .positions = abi.Span(u32).of(&pos_in),
                .caches = abi.Span(abi.Handle).of(&caches_in),
                .cache_ops = &RwTestCache.ops,
                .accept_cap = 7,
                .suppress_mask = .{ .ctx = mask.ctx },
            };
            test_tree_sink = &trees[ai];
            defer test_tree_sink = null;
            draft_overlap.test_walk_sink = &walks[ai];
            defer draft_overlap.test_walk_sink = null;
            test_caps_sink = &caps_got[ai];
            defer test_caps_sink = null;
            try draftStep(&mdl, null, &a.slot, &a.mtp, &f, &outs[ai]);
            a.t1 = outs[ai].round.next_token;
            a.pos = @intCast(outs[ai].round.position);
        }
        try std.testing.expectEqual(trees[0].len, trees[1].len);
        try std.testing.expectEqualSlices(u32, trees[0].tokens[0..trees[0].len], trees[1].tokens[0..trees[1].len]);
        try std.testing.expectEqualSlices(i32, trees[0].parents[0..trees[0].len], trees[1].parents[0..trees[1].len]);
        const ra = outs[0].round;
        const rb = outs[1].round;
        try std.testing.expectEqual(ra.n, rb.n);
        try std.testing.expectEqual(ra.accepted, rb.accepted);
        try std.testing.expectEqual(ra.next_token, rb.next_token);
        try std.testing.expectEqual(ra.rows, rb.rows);
        try std.testing.expectEqual(ra.position, rb.position);
        try std.testing.expectEqualSlices(u32, ra.tokens[0..ra.n], rb.tokens[0..rb.n]);
        acc_hist[@min(ra.accepted, 7)] += 1;

        // The two slots' verify taps for this round (same tokens, same tree): bit for bit.
        var caps_same = true;
        for (0..n_taps) |ci| {
            if (caps_got[0][ci].ctx == null or caps_got[1][ci].ctx == null or !try draft_overlap.bitsEqual(caps_got[0][ci], caps_got[1][ci], st)) caps_same = false;
        }
        if (!caps_same) {
            caps_diff_rounds += 1;
            if (caps_diff_first == null) caps_diff_first = r;
        }

        // What the overlap leaves in the slot is evaluated, not a lazy graph.
        try mlx.check(mlx.mlx_synchronize(st));
        const dsb = &arms[1].mtp.dflash2_state.?;
        if (b_overlap) {
            const pd = arms[1].mtp.pre_draft orelse return error.OverlapDidNotQueue;
            if (pd.p_rows >= 4) deep_rounds += 1;
            var held: [3 + 2 * 5]Array = undefined;
            held[0] = pd.cands.cands_flat;
            held[1] = pd.cands.probs;
            held[2] = pd.verdict.info;
            for (dsb.layers, 0..) |*lkv, li| {
                held[3 + 2 * li] = lkv.k_buf;
                held[4 + 2 * li] = lkv.v_buf;
            }
            for (held[0 .. 3 + 2 * dsb.layers.len]) |h| {
                var avail = false;
                try mlx.check(mlx._mlx_array_is_available(&avail, h));
                if (!avail) return error.UnevaluatedSlotArray;
            }
        }
        if (!try draft_overlap.ringsEqual(&arms[0].mtp.dflash2_state.?, dsb, st)) {
            rows_diff_rounds += 1;
            const report = rows_diff_first == null;
            if (rows_diff_first == null) rows_diff_first = r;
            // How the serial commit gathered this round's rows (`gatherRowsAxisWithIdx`): the whole tap, a prefix view,
            // or a gather.
            const wk = walks[0];
            const seq = isSequentialPrefix(wk.path[0..wk.path_len]);
            const form: []const u8 = if (seq and wk.path_len == trees[0].len) "whole tap" else if (seq) "prefix view" else "gather";
            const rd = try draft_overlap.ringRowDiff(&arms[0].mtp.dflash2_state.?, dsb, st);
            if (report) std.debug.print("  [overlap parity] taps={d} overlap={} round {d}: the drafters' live context rows differ (L={d} of {d} rows, depth {d}, serial rows by {s}, path {any}); {d} of {d} window rows differ, oldest-first index {d}..{d} (the round's own rows are the last {d}); this round's taps {s}\n", .{ n_taps, b_overlap, r, wk.path_len, trees[0].len, trees[0].max_depth, form, wk.path[0..wk.path_len], rd.count, rd.len, rd.first, rd.last, wk.path_len, if (caps_same) "match" else "DIFFER" });
            // Resynchronize slot B's drafter context with slot A's so each later round tests its own rows.
            const dsa = &arms[0].mtp.dflash2_state.?;
            if (dsa.ctx_len == dsb.ctx_len and dsa.cap == dsb.cap and dsa.layers.len == dsb.layers.len) {
                for (dsb.layers, dsa.layers) |*lb, *la| {
                    lb.reset();
                    lb.* = .{ .k_buf = try cmm.cloneArr(la.k_buf), .v_buf = try cmm.cloneArr(la.v_buf), .kv_buf = try cmm.cloneArr(la.kv_buf) };
                }
                dsb.head = dsa.head;
                dsb.base_pos = dsa.base_pos;
                dsb.epoch +%= 1;
                draft_overlap.drop(&arms[1].mtp.pre_draft);
            }
        }
    }
    const kept = draft_overlap.g_kept.load(.monotonic) - kept0;
    const shadow_n = draft_overlap.g_shadow_checked.load(.monotonic) - shadow0;
    const shadow_bad = draft_overlap.g_shadow_mismatch.load(.monotonic) - shadow_bad0;
    std.debug.print("  [overlap parity] taps={d} overlap={}: {d} rounds, queued drafts used {d} ({d} with P >= 4), accepted 0..7+: {any}; rounds whose taps differ between the slots {d} (first {?d}); rounds whose drafter context differs {d} (first {?d}); slot B's padded rows vs the serial rows from its own taps: {d} of {d} rounds differ\n", .{ n_taps, b_overlap, rounds, kept, deep_rounds, acc_hist, caps_diff_rounds, caps_diff_first, rows_diff_rounds, rows_diff_first, shadow_bad, shadow_n });
    try std.testing.expectEqual(@as(usize, 0), caps_diff_rounds);
    try std.testing.expectEqual(@as(usize, 0), rows_diff_rounds);
    try std.testing.expectEqual(@as(u64, 0), shadow_bad);
    if (b_overlap) try std.testing.expect(kept >= rounds - 1);
    if (b_overlap and served) try std.testing.expect(deep_rounds >= 10);
    try std.testing.expect(acc_hist[0] < rounds);
}

/// The experiment behind `draft_overlap.arm`'s two-tap rule. One real verify of an 8-row chain on `slot` (not
/// committed); then, for every accepted length L and both gathers the commit uses (`gatherRowsAxisWithIdx`: the whole
/// tap or a prefix view for a sequential path, a gather otherwise), the context rows the serial commit computes from
/// its input are compared with the rows from a fresh gathered copy at the same M (what calibration and the overlap
/// read) and with the overlap's padded class rows. Prints each tap's layout. With two or more taps every comparison
/// must hold; with one the counts are reported.
fn overlapTapForms(mdl: *load_mod.LoadedModel, slot: *model_mod.SlotState, cache: *RwTestCache, mask: Array, n_taps: usize, st: Stream) !void {
    const c = mdl.config;
    const dw = &mdl.dflash2.?;
    const tree = TreeSpec.initLinear(&[_]u32{ 3, 7, 11, 13, 3, 7, 11, 13 });
    var cap: VerifyCapture = undefined;
    try cap.initInPlace(c.linearLayerCount(), c.attnCacheLayerCount());
    defer cap.deinit();
    var lo: Array = .{ .ctx = null };
    defer cmm.freeArr(&lo);
    var so: Array = .{ .ctx = null };
    defer cmm.freeArr(&so);
    try trunkVerifyForward(mdl, slot, &RwTestCache.ops, cache, &tree, @intCast(cache.len_val), true, .{ .ctx = mask.ctx }, null, null, &cap, &lo, &so);
    if (cap.dflash2_cap_n != n_taps) return error.MissingDflash2Capture;
    const caps = cap.dflash2_caps[0..n_taps];
    {
        const ev = mlx.mlx_vector_array_new_data(caps.ptr, caps.len);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
    for (caps, 0..) |ca, ci| {
        const nd = mlx.mlx_array_ndim(ca);
        const sh = mlx.mlx_array_shape(ca)[0..nd];
        const strd = mlx.mlx_array_strides(ca)[0..nd];
        const ptr_mod: usize = if (mlx.mlx_array_data_bfloat16(ca)) |p| @intFromPtr(p) % 256 else 999;
        std.debug.print("  [overlap tap forms] taps={d} tap {d}: dtype {s} shape {any} strides {any} data address mod 256 = {d}\n", .{ n_taps, ci, @tagName(mlx.mlx_array_dtype(ca)), sh, strd, ptr_mod });
    }
    const n_layers = dw.layers.len;
    var differ: usize = 0;
    var cases: usize = 0;
    const seq_path = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const gat_path = [_]i32{ 0, 7, 6, 5, 4, 3, 2, 1 };
    for (1..9) |p_rows| {
        for (1..p_rows + 1) |l| {
            for ([_][]const i32{ seq_path[0..], gat_path[0..] }, 0..) |full_path, fi| {
                if (fi == 1 and l == 1) continue; // a 1-row gather path is the sequential one
                const path = full_path[0..l];
                const form: []const u8 = if (fi == 1) "gather" else if (l == tree.len) "whole tap" else "prefix view";
                // The serial commit's rows: its own gather of the taps, `contextKvRows` at M = L.
                var serial_in: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
                defer for (0..n_taps) |ci| cmm.freeArr(&serial_in[ci]);
                for (0..n_taps) |ci| {
                    serial_in[ci] = if (l == tree.len and isSequentialPrefix(path)) try cmm.cloneArr(caps[ci]) else try gatherRowsAxisWithIdx(caps[ci], 1, path, null, st);
                }
                var rs: [8]Array = @splat(.{ .ctx = null });
                defer for (0..n_layers) |li| cmm.freeArr(&rs[li]);
                _ = try dflash2_mod.contextKvRows(dw, serial_in[0..n_taps], 96, rs[0..n_layers], st);
                // The overlap's rows: the path padded with its leaf to P rows, every chain M = 1..P, chain L taken.
                var pad_path: [8]i32 = undefined;
                for (0..p_rows) |i| pad_path[i] = if (i < l) path[i] else path[l - 1];
                const path_arr = mlx.mlx_array_new_data(&pad_path, &[_]c_int{@intCast(p_rows)}, 1, .int32);
                defer _ = mlx.mlx_array_free(path_arr);
                const vi: i32 = @intCast(l - 1);
                const vidx = mlx.mlx_array_new_data(&vi, &[_]c_int{1}, 1, .int32);
                defer _ = mlx.mlx_array_free(vidx);
                var rp: [8]Array = @splat(.{ .ctx = null });
                defer for (0..n_layers) |li| cmm.freeArr(&rp[li]);
                try draft_overlap.paddedContextRows(dw, caps, path_arr, vidx, p_rows, p_rows, 96, rp[0..n_layers], st);
                var same = true;
                for (0..n_layers) |li| {
                    if (!try draft_overlap.leadingRowsEqual(rp[li], rs[li], l, st)) same = false;
                }
                cases += 1;
                if (!same) {
                    differ += 1;
                    std.debug.print("  [overlap tap forms] taps={d} P={d} L={d} serial rows by {s}: the overlap's rows DIFFER\n", .{ n_taps, p_rows, l, form });
                }
            }
        }
    }
    std.debug.print("  [overlap tap forms] taps={d}: {d} cases (every L <= P <= 8, each serial gather) on one real verify's taps; the overlap's rows differ from the serial rows in {d}\n", .{ n_taps, cases, differ });
    if (n_taps >= 2) try std.testing.expectEqual(@as(usize, 0), differ);
}

test "gpu-q4h8: the INT8 pooled-key reader returns the eager per-block quantization at boundary sizes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!tnx.nax()) return error.SkipZigTest; // the INT8 cache exists only on NAX machines
    const s = mlx.gpuStream();
    const idx_hd: c_int = 128;

    var qsa = attn.QsaSlotLayer{};
    defer qsa.deinit();
    // The eager path's rows: each append's own `qsaQuantPooledK`, concatenated, cut where the layer is truncated.
    var exp_q: Array = .{ .ctx = null };
    defer cmm.freeArr(&exp_q);
    var exp_s: Array = .{ .ctx = null };
    defer cmm.freeArr(&exp_s);

    const Step = union(enum) { append: c_int, append_fused_wide: c_int, append_fused_narrow: c_int, truncate: c_int, read };
    // Boundaries: the first block; a read after one block; a run of unread appends across the 4,096-row capacity
    // growth; a truncate that keeps part of the cached rows and one below them; fused rows after unread rows.
    const steps = [_]Step{
        .{ .append = 1 },               .read,                   .{ .append = 3 },  .{ .append = 1 },
        .read,                          .{ .append = 4000 },     .{ .append = 97 }, .{ .append = 2 },
        .read,                          .{ .truncate = 4000 },   .{ .append = 2 },  .read,
        .{ .truncate = 3 },             .{ .append = 5 },        .{ .append_fused_wide = 7 },
        .{ .append_fused_narrow = 1 },  .{ .append = 1 },        .read,
    };
    var seed: u64 = 0x7B00;
    var reads: usize = 0;
    for (steps) |st_| {
        switch (st_) {
            .append, .append_fused_wide, .append_fused_narrow => |rows| {
                seed += 1;
                const blk = try mtp_test_c.makeBf16(seed, &[_]c_int{ 1, rows, idx_hd }, 0.3, s);
                defer _ = mlx.mlx_array_free(blk);
                const pq = try tnx.qsa.qsaQuantPooledK(blk, s);
                defer {
                    _ = mlx.mlx_array_free(pq[0]);
                    _ = mlx.mlx_array_free(pq[1]);
                }
                switch (st_) {
                    .append => try qsa.appendPooled(blk, s),
                    .append_fused_wide => try qsa.appendPooledWithQuant(blk, pq[0], pq[1], true, s),
                    else => try qsa.appendPooledWithQuant(blk, pq[0], pq[1], false, s),
                }
                const nq = try concatSeq(exp_q, pq[0], 1, s);
                cmm.freeArr(&exp_q);
                exp_q = nq;
                const ns = try concatSeq(exp_s, pq[1], 0, s);
                cmm.freeArr(&exp_s);
                exp_s = ns;
            },
            .truncate => |keep| {
                try qsa.truncatePooled(keep, 1, idx_hd, s);
                var q_sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(q_sl);
                try mlx.check(mlx.mlx_slice(&q_sl, exp_q, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, keep, idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                var s_sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(s_sl);
                try mlx.check(mlx.mlx_slice(&s_sl, exp_s, &[_]c_int{0}, 1, &[_]c_int{keep}, 1, &[_]c_int{1}, 1, s));
                cmm.freeArr(&exp_q);
                exp_q = q_sl;
                cmm.freeArr(&exp_s);
                exp_s = s_sl;
            },
            .read => {
                const got = (try qsa.pooledQuantView(s)) orelse return error.NoInt8Cache;
                defer {
                    _ = mlx.mlx_array_free(got[0]);
                    _ = mlx.mlx_array_free(got[1]);
                }
                try expectSameValues(exp_q, got[0], s);
                try expectSameValues(exp_s, got[1], s);
                reads += 1;
            },
        }
    }
    try std.testing.expectEqual(@as(usize, 5), reads);
    try std.testing.expectEqual(@as(c_int, 17), qsa.pooledCount());
}

/// Exact equality of two arrays' values (shape and every element, compared as f32).
fn expectSameValues(want: Array, got: Array, s: Stream) !void {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    var gf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gf);
    try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
    try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
    var wc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wc);
    var gc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gc);
    try mlx.check(mlx.mlx_contiguous(&wc, wf, false, s));
    try mlx.check(mlx.mlx_contiguous(&gc, gf, false, s));
    try mlx.check(mlx.mlx_array_eval(wc));
    try mlx.check(mlx.mlx_array_eval(gc));
    const n: usize = mlx.mlx_array_size(wc);
    const wp = (mlx.mlx_array_data_float32(wc) orelse return error.Unreadable)[0..n];
    const gp = (mlx.mlx_array_data_float32(gc) orelse return error.Unreadable)[0..n];
    try std.testing.expectEqualSlices(f32, wp, gp);
}

test "gpu-q4h8: a prefill after decode-width appends selects the same blocks as the eager INT8 cache" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    if (!tnx.nax()) return error.SkipZigTest; // the INT8 cache exists only on NAX machines
    const s = mlx.gpuStream();
    const idx_hd: c_int = 128;
    const cfg: cfg_mod.Config = .{
        .hidden_size = 2048,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 256,
        .num_hidden_layers = 4,
    };
    var aw = try mtp_test_c.makeFullAttn(0x7C00, s);
    defer aw.deinit();

    // Two layers with the same 600 decode blocks: `eager` gets each block's INT8 rows at append time (the old decode
    // path's `qsaQuantPooledK`), `lazy` gets the keys alone (the decode path now). Then one 24-row prefill pass.
    var eager = attn.QsaSlotLayer{};
    defer eager.deinit();
    var lazy = attn.QsaSlotLayer{};
    defer lazy.deinit();
    const n_blocks: usize = 600;
    for (0..n_blocks) |bi| {
        const blk = try mtp_test_c.makeBf16(0x7C10 + @as(u64, bi), &[_]c_int{ 1, 1, idx_hd }, 0.3, s);
        defer _ = mlx.mlx_array_free(blk);
        const pq = try tnx.qsa.qsaQuantPooledK(blk, s);
        defer {
            _ = mlx.mlx_array_free(pq[0]);
            _ = mlx.mlx_array_free(pq[1]);
        }
        try eager.appendPooledWithQuant(blk, pq[0], pq[1], true, s);
        try lazy.appendPooled(blk, s);
        if (bi % 64 == 63) try mlx.check(mlx.mlx_synchronize(s));
    }
    const hist: c_int = @intCast(n_blocks * 4);
    eager.hist_len = hist;
    lazy.hist_len = hist;

    const seq_len: c_int = 24;
    const qk = try mtp_test_c.makeBf16(0x7CF0, &[_]c_int{ 1, seq_len, 5 * idx_hd }, 0.3, s);
    defer _ = mlx.mlx_array_free(qk);
    var sel_e = try attn.qsaUpdateAndSelectWithStart(&cfg, qk, &aw, &eager, hist, 1, seq_len, 0, s);
    defer cmm.freeArr(&sel_e);
    var sel_l = try attn.qsaUpdateAndSelectWithStart(&cfg, qk, &aw, &lazy, hist, 1, seq_len, 0, s);
    defer cmm.freeArr(&sel_l);
    try std.testing.expect(sel_e.ctx != null and sel_l.ctx != null);
    try expectSameValues(sel_e, sel_l, s);

    const qe = (try eager.pooledQuantView(s)) orelse return error.NoInt8Cache;
    defer {
        _ = mlx.mlx_array_free(qe[0]);
        _ = mlx.mlx_array_free(qe[1]);
    }
    const ql_ = (try lazy.pooledQuantView(s)) orelse return error.NoInt8Cache;
    defer {
        _ = mlx.mlx_array_free(ql_[0]);
        _ = mlx.mlx_array_free(ql_[1]);
    }
    try expectSameValues(qe[0], ql_[0], s);
    try expectSameValues(qe[1], ql_[1], s);
    try std.testing.expectEqual(@as(c_int, @intCast(n_blocks + 6)), lazy.pooledCount());
}
