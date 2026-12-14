//! Forward pass and per-slot PLE/QSA state management for Qwen4-35B-A3B.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const gdn_dec = kit.blocks.gdn.decode;
const gdn_fused = kit.blocks.gdn.decode_fused;
const gdn_kernels = kit.blocks.gdn.kernels;
const fused_act = kit.blocks.mlp.fused_activations;
const attn256 = kit.blocks.attention.attn256;
const sdpa = kit.blocks.attention.sdpa;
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
const hessian = @import("hessian.zig");
const load_mod = @import("load.zig");
const mtp_mod = @import("mtp.zig");
const draft_overlap = @import("draft_overlap.zig");
const dflash2_mod = @import("dflash2.zig");
const wide_reserve = @import("wide_reserve.zig");
const precompiled_graph = @import("precompiled_graph.zig");
const round_writes = @import("round_writes.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;

var g_prefill_kv_pool_logged: std.atomic.Value(bool) = .init(false);

pub const SoloLazyGdnLayer = struct {
    ssm_state: Array = .{ .ctx = null }, // [1, hv, dv, dk] BF16, unaliased persistent row-contiguous buffer owned by slot
    ssm_sync: Array = .{ .ctx = null }, // [1] u32 hazard fence token from prior round
    prev_pk: Array = .{ .ctx = null }, // [1, 16, hk, dk] out_pt
    prev_pv: Array = .{ .ctx = null }, // [1, 16, hv, dv] out_pt
    prev_pg: Array = .{ .ctx = null }, // [1, 16, hv, 2] f32
    prev_conv_in: Array = .{ .ctx = null }, // [1, 19, C] bf16

    pub fn deinit(self: *SoloLazyGdnLayer) void {
        cmm.freeArr(&self.ssm_state);
        cmm.freeArr(&self.ssm_sync);
        cmm.freeArr(&self.prev_pk);
        cmm.freeArr(&self.prev_pv);
        cmm.freeArr(&self.prev_pg);
        cmm.freeArr(&self.prev_conv_in);
    }
};

pub const SoloLazyGdnState = struct {
    active: bool = false,
    n_lin: usize = 0,
    layers: []SoloLazyGdnLayer = &.{},
    prev_path: [17]i32 = @splat(0),
    prev_path_arr: Array = .{ .ctx = null },
    has_pending: bool = false,
    model_ptr: usize = 0,
    cache_handle: abi.Handle = null,

    pub fn deinit(self: *SoloLazyGdnState, allocator: std.mem.Allocator) void {
        for (self.layers) |*lay| lay.deinit();
        if (self.layers.len > 0) allocator.free(self.layers);
        cmm.freeArr(&self.prev_path_arr);
        self.* = .{};
    }
};

pub const SlotState = struct {
    ple_state: ple.PleSlotState = .{},
    qsa_layers: []attn.QsaSlotLayer,
    allocator: std.mem.Allocator,
    /// The persistent writes of the last committed decode round (`round_writes.zig`), owned here so the next verify's
    /// first step, or the next plain forward, evaluates what the commit deferred.
    round_writes: round_writes.RoundWrites = .{},
    /// Persistent tombstoned batched GDN / PLE group membership (`MLX_SERVE_QWEN4_GROUP_PERSIST_{GDN,PLE}=1`).
    gdn_group_bound: bool = false,
    gdn_group_row: u16 = 0,
    gdn_group_gen: u64 = 0,
    ple_group_bound: bool = false,
    ple_group_row: u16 = 0,
    ple_group_gen: u64 = 0,
    /// Persistent tombstoned trunk KV+QSA pool membership (`MLX_SERVE_QWEN4_GROUP_KV_POOL=1`).
    kv_pool_bound: bool = false,
    kv_pool_epoch: u64 = 0,
    /// Persistent solo B=1 lazy-commit in-place GDN state (`MLX_SERVE_QWEN4_SOLO_LAZY_GDN=1`).
    solo_gdn_lazy: SoloLazyGdnState = .{},

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !SlotState {
        const ql = try allocator.alloc(attn.QsaSlotLayer, num_layers);
        @memset(ql, .{});
        return .{ .qsa_layers = ql, .allocator = allocator };
    }

    pub fn reset(self: *SlotState) void {
        if (self.gdn_group_bound or self.ple_group_bound) {
            mtp_mod.tombstoneSlotBindings(self);
        }
        self.gdn_group_bound = false;
        self.gdn_group_row = 0;
        self.gdn_group_gen = 0;
        self.ple_group_bound = false;
        self.ple_group_row = 0;
        self.ple_group_gen = 0;
        self.kv_pool_bound = false;
        self.kv_pool_epoch +%= 1;
        self.solo_gdn_lazy.deinit(self.allocator);
        self.round_writes.deinit(self.allocator);
        self.ple_state.deinit();
        for (self.qsa_layers) |*q| q.deinit();
    }

    pub fn deinit(self: *SlotState) void {
        self.reset();
        self.allocator.free(self.qsa_layers);
    }
};

pub fn resolveIds(allocator: std.mem.Allocator, f: *const abi.Forward, s: cmm.Stream) !struct { arr: Array, host: []u32 } {
    const n: usize = f.rows;
    const tok_slice = f.tokens.slice();
    if (tok_slice.len == n) {
        const host = try allocator.alloc(u32, n);
        errdefer allocator.free(host);
        @memcpy(host, tok_slice);
        const arr = if (f.ids.ctx != null) blk_ids: {
            const ids_arr = try cmm.cloneArr(.{ .ctx = f.ids.ctx });
            defer _ = mlx.mlx_array_free(ids_arr);
            var ids_2d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ids_2d);
            try mlx.check(mlx.mlx_reshape(&ids_2d, ids_arr, &[_]c_int{ 1, @intCast(n) }, 2, s));
            var ids_i32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(ids_i32);
            try mlx.check(mlx.mlx_astype(&ids_i32, ids_2d, .int32, s));
            break :blk_ids ids_i32;
        } else mlx.mlx_array_new_data(tok_slice.ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
        return .{ .arr = arr, .host = host };
    }

    if (f.ids.ctx != null) {
        const ids_arr = try cmm.cloneArr(.{ .ctx = f.ids.ctx });
        errdefer _ = mlx.mlx_array_free(ids_arr);
        var ids_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_2d);
        try mlx.check(mlx.mlx_reshape(&ids_2d, ids_arr, &[_]c_int{ 1, @intCast(n) }, 2, s));
        var ids_i32 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(ids_i32);
        try mlx.check(mlx.mlx_astype(&ids_i32, ids_2d, .int32, s));
        var ids_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ids_c);
        try mlx.check(mlx.mlx_contiguous(&ids_c, ids_i32, false, s));
        try mlx.check(mlx.mlx_array_eval(ids_c));
        const src = mlx.mlx_array_data_int32(ids_c) orelse return error.TokenIdsUnreadable;
        const host = try allocator.alloc(u32, n);
        for (0..n) |i| host[i] = @intCast(src[i]);
        _ = mlx.mlx_array_free(ids_arr);
        return .{ .arr = ids_i32, .host = host };
    }

    return error.InvalidTokenCount;
}

var async_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=async(default), 2=sync(0)
var roofline_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on(1), 2=off(default)
var g_ple_async_kick_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_ple_timing_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_mtp_observe_after_lm_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_df2_async_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_df2_no_flush_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_fast_prefill_group_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_fast_prefill_group_logged: std.atomic.Value(bool) = .init(false);
var g_prefill_eval_every: std.atomic.Value(i32) = .init(-2); // -2=unset, -1=use host f.eval_every, 0=off, >0=override
var g_batch_eval_every: std.atomic.Value(i32) = .init(-1);

fn batchEvalEvery() usize {
    const cached = g_batch_eval_every.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_EVAL_EVERY")) |raw| blk: {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 1;
        break :blk @max(0, parsed);
    } else 1;
    g_batch_eval_every.store(val, .monotonic);
    return @intCast(val);
}

fn asyncPrefillEnabled() bool {
    const cached = async_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ASYNC_PREFILL")) |v| v[0] != '0' else true;
    async_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

var g_decode_batch_rl_cnt: [mtp_mod.max_group_lanes + 1]std.atomic.Value(u32) = @splat(.init(0));

pub fn rooflineEnabled() bool {
    const cached = roofline_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ROOFLINE")) |v|
        (v[0] != 0 and v[0] != '0')
    else if (std.c.getenv("QWEN4_ROOFLINE")) |v|
        (v[0] != 0 and v[0] != '0')
    else
        false;
    roofline_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn pleAsyncKickEnabled() bool {
    const cached = g_ple_async_kick_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_ASYNC_KICK")) |v| v[0] == '1' else false;
    g_ple_async_kick_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn pleTimingEnabled() bool {
    const cached = g_ple_timing_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_TIMING")) |v| v[0] == '1' else false;
    g_ple_timing_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn mtpObserveAfterLmEnabled() bool {
    const cached = g_mtp_observe_after_lm_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_MTP_OBSERVE_AFTER_LM")) |v| v[0] == '1' else false;
    g_mtp_observe_after_lm_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn df2AsyncPrefillEnabled() bool {
    const cached = g_df2_async_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_ASYNC_PREFILL")) |v| v[0] == '1' else false;
    g_df2_async_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn df2NoFlushEnabled() bool {
    if (!df2AsyncPrefillEnabled()) return false;
    const cached = g_df2_no_flush_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_DF2_NO_FLUSH")) |v| v[0] == '1' else false;
    g_df2_no_flush_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in Wave 30B fast batched prefill group path (`MLX_SERVE_QWEN4_FAST_PREFILL_GROUP=1`, default OFF):
/// 1) `cmm.setMultiStreamGroup(true)` + `defer_mode = .none` for small-M (`total_tokens <= 512`) groups
/// 2) Batched `Dflash2State.appendContextBatchFromTapsPooled` + async eval
/// 3) Parallel disjoint-row `TrunkGroupKvPool` prefill writes + batched `.tail` (`S=1`) `K40`/`K41`/`K42` + async deps
/// 4) Batched uniform-length GDN (`forwardBatchedDecode` for `S=1`, batched prework+recurrence for `S>1` non-WY)
pub fn fastPrefillGroupEnabled() bool {
    const cached = g_fast_prefill_group_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_FAST_PREFILL_GROUP")) |v|
        (v[0] == '1' or std.mem.eql(u8, std.mem.span(v), "true"))
    else
        false;
    g_fast_prefill_group_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

const GDN_BATCH_PREWORK_HEADER: [*:0]const u8 =
    \\inline float msv_log1p(float x) {
    \\    float xp1 = 1.0f + x;
    \\    if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
    \\    if (xp1 == 1.0f) { return x; }
    \\    return x * (metal::log(xp1) / (xp1 - 1.0f));
    \\}
;

const GDN_BATCH_PREWORK_SOURCE: [*:0]const u8 =
    \\uint lane = thread_position_in_threadgroup.x;
    \\uint row = threadgroup_position_in_grid.y;
    \\uint b = row / uint(seq);
    \\uint r = row - b * uint(seq);
    \\uint logical_head = threadgroup_position_in_grid.z;
    \\constexpr uint q_heads = uint(HK);
    \\constexpr uint k_head_base = uint(HK);
    \\constexpr uint v_head_base = 2 * uint(HK);
    \\bool is_q = logical_head < q_heads;
    \\bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
    \\uint head = is_q ? logical_head
    \\           : (is_k ? logical_head - k_head_base : logical_head - v_head_base);
    \\uint channel_base = is_q ? head * uint(DK)
    \\                   : (is_k ? uint(HK) * uint(DK) + head * uint(DK)
    \\                           : 2 * uint(HK) * uint(DK) + head * uint(DV));
    \\T activated[4];
    \\float sumsq = 0.0f;
    \\for (uint i = 0; i < 4; ++i) {
    \\    uint channel = channel_base + lane * 4 + i;
    \\    float acc = 0.0f;
    \\    for (uint tap = 0; tap < 4; ++tap) {
    \\        uint input_row = r + tap;
    \\        T xv;
    \\        if (input_row < uint(NKEEP)) {
    \\            if constexpr (HAS_CONV_INIT) {
    \\                xv = conv_state[(size_t(b) * uint(NKEEP) + input_row) * uint(C) + channel];
    \\            } else {
    \\                xv = T(0);
    \\            }
    \\        } else {
    \\            xv = qkv[size_t(row + tap - uint(NKEEP)) * uint(QSTRIDE) + uint(QOFF) + channel];
    \\        }
    \\        acc += float(xv) * float(conv_w[size_t(channel) * 4 + tap]);
    \\    }
    \\    const T conv = T(acc);
    \\    T sig;
    \\    if constexpr (TAB) sig = sigtab[as_type<ushort>(conv)];
    \\    else { T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); sig = conv < T(0) ? sy : T(1) - sy; }
    \\    const T act = conv * sig;
    \\    activated[i] = act;
    \\    float value = float(act);
    \\    sumsq += value * value;
    \\}
    \\if (is_q || is_k) {
    \\    sumsq = simd_sum(sumsq);
    \\    float inv = metal::precise::rsqrt(sumsq / float(DK) + qk_eps);
    \\    const T scale = is_q ? q_scale : k_scale;
    \\    size_t out_base = (size_t(row) * uint(HK) + head) * uint(DK) + lane * 4;
    \\    for (uint i = 0; i < 4; ++i) {
    \\        const T rms = T(1) * T(float(activated[i]) * inv);
    \\        const T value = scale * rms;
    \\        if (is_q) {
    \\            q_out[out_base + i] = value;
    \\        } else {
    \\            k_out[out_base + i] = value;
    \\        }
    \\    }
    \\} else {
    \\    size_t out_base = (size_t(row) * uint(HV) + head) * uint(DV) + lane * 4;
    \\    for (uint i = 0; i < 4; ++i) {
    \\        v_out[out_base + i] = activated[i];
    \\    }
    \\    if (lane == 0) {
    \\        const T bv = b_in[size_t(row) * uint(BSTRIDE) + uint(BOFF) + head];
    \\        T bsig;
    \\        if constexpr (TAB) bsig = sigtab[as_type<ushort>(bv)];
    \\        else { T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); bsig = bv < T(0) ? by : T(1) - by; }
    \\        beta_out[size_t(row) * uint(HV) + head] = bsig;
    \\        const GT apd = GT(float(a_in[size_t(row) * uint(ASTRIDE) + uint(AOFF) + head]) + float(dt_bias[head]));
    \\        float sp = msv_log1p(metal::precise::exp(float(apd)));
    \\        float ea = metal::precise::exp(float(A_log[head]));
    \\        g_out[size_t(row) * uint(HV) + head] = GT(metal::precise::exp(-(ea * sp)));
    \\    }
    \\}
    \\if (r + uint(NKEEP) >= uint(seq)) {
    \\    uint state_row = r + uint(NKEEP) - uint(seq);
    \\    size_t raw_base = size_t(row) * uint(QSTRIDE) + uint(QOFF) + channel_base + lane * 4;
    \\    size_t state_base = (size_t(b) * uint(NKEEP) + state_row) * uint(C) + channel_base + lane * 4;
    \\    for (uint i = 0; i < 4; ++i) {
    \\        conv_out[state_base + i] = qkv[raw_base + i];
    \\    }
    \\}
    \\if (r == 0) {
    \\    for (uint rr = 0; rr + uint(seq) < uint(NKEEP); ++rr) {
    \\        size_t dst_base = (size_t(b) * uint(NKEEP) + rr) * uint(C) + channel_base + lane * 4;
    \\        if constexpr (HAS_CONV_INIT) {
    \\            size_t src_base = (size_t(b) * uint(NKEEP) + rr + uint(seq)) * uint(C) + channel_base + lane * 4;
    \\            for (uint i = 0; i < 4; ++i) {
    \\                conv_out[dst_base + i] = conv_state[src_base + i];
    \\            }
    \\        } else {
    \\            for (uint i = 0; i < 4; ++i) {
    \\                conv_out[dst_base + i] = T(0);
    \\            }
    \\        }
    \\    }
    \\}
;

var g_gdn_bat_prework_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_gdn_bat_prework_kern: ?mlx.mlx_fast_metal_kernel = null;

fn getGdnBatchPreworkKernel() !mlx.mlx_fast_metal_kernel {
    _ = std.c.pthread_mutex_lock(&g_gdn_bat_prework_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_gdn_bat_prework_mu);
    if (g_gdn_bat_prework_kern) |k| return k;
    const in_names = [_][*:0]const u8{
        "qkv", "conv_state", "conv_w", "q_scale", "k_scale", "b_in", "a_in", "A_log", "dt_bias", "sigtab", "seq", "qk_eps",
    };
    const out_names = [_][*:0]const u8{
        "q_out", "k_out", "v_out", "conv_out", "g_out", "beta_out",
    };
    const iv = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(
        "msv_q4_gdn_batch_prework",
        iv,
        ov,
        GDN_BATCH_PREWORK_SOURCE,
        GDN_BATCH_PREWORK_HEADER,
        true,
        false,
    );
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    g_gdn_bat_prework_kern = k;
    return k;
}

/// Runs batched GDN prework + batched recurrence over `n` uniform-length (`seq_len >= 2`) slots
/// in 2 GPU dispatches total (vs `2 * n`), returning `y_cat [1, n * seq_len, hv, dv]` with
/// 0-ULP bit-for-bit identity to calling `gdn.forwardRecurrenceFromPreProj` per slot.
/// Returns `null` if any shape/dtype precondition declines so the caller falls back cleanly.
fn gdnBatchPreworkAndRecur(
    c: *const cfg_mod.Config,
    gw: *const gdn.GdnWeights,
    sc: *gdn.GdnScratch,
    ps: *const gdn.GdnProjState,
    caches: []const abi.Handle,
    cache_ops: *const abi.CacheOps,
    layer: u32,
    seq_len: c_int,
    zero_ssm_bat: *Array,
    s: Stream,
) !?Array {
    const b_cnt = caches.len;
    if (b_cnt < 2 or b_cnt > 128 or seq_len < 2 or !mlx.streamIsGpu(s)) return null;
    for (0..b_cnt) |bi_d| {
        for (bi_d + 1..b_cnt) |bj_d| {
            if (caches[bi_d] == caches[bj_d]) return null;
        }
    }
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    if (dk != 128 or dv != 128 or kernel != 4 or hk < 1 or hv < 1 or @rem(hv, hk) != 0) return null;
    const nkeep: c_int = 3;
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const b_c: c_int = @intCast(b_cnt);
    const total_toks: c_int = b_c * seq_len;

    const qkv_dt = mlx.mlx_array_dtype(ps.pre_qkv);
    if (qkv_dt != .bfloat16 and qkv_dt != .float16) return null;
    inline for (.{ ps.pre_a, ps.pre_b, gw.conv1d_w, gw.dt_bias, sc.q_scale, sc.k_scale }) |arr_chk| {
        if (mlx.mlx_array_dtype(arr_chk) != qkv_dt) return null;
    }
    const wsh = mlx.getShape(gw.conv1d_w);
    if (wsh.len < 2 or wsh[1] != 4) return null;
    const qsh = mlx.getShape(ps.pre_qkv);
    const ash = mlx.getShape(ps.pre_a);
    const bsh = mlx.getShape(ps.pre_b);
    if (qsh.len != 3 or qsh[0] != 1 or qsh[1] != total_toks or qsh[2] != ps.pre_qkv_stride or ps.pre_qkv_off + conv_dim > ps.pre_qkv_stride) return null;
    if (ash.len != 3 or ash[0] != 1 or ash[1] != total_toks or ash[2] != ps.pre_a_stride or ps.pre_a_off + hv > ps.pre_a_stride) return null;
    if (bsh.len != 3 or bsh[0] != 1 or bsh[1] != total_toks or bsh[2] != ps.pre_b_stride or ps.pre_b_off + hv > ps.pre_b_stride) return null;

    if (sc.hasActiveW1Persist()) {
        for (caches) |ch| try sc.flushW1HandleIfBound(cache_ops, ch, s);
    }

    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;
    var all_conv_null = true;
    var all_ssm_null = true;
    var conv_ins: [128]Array = @splat(.{ .ctx = null });
    var ssm_ins: [128]Array = @splat(.{ .ctx = null });
    for (0..b_cnt) |bi| {
        const craw = cache_ops.state(caches[bi], layer, .conv);
        if (craw.ctx != null) {
            const ca: Array = .{ .ctx = craw.ctx };
            if (mlx.mlx_array_dtype(ca) != qkv_dt) return null;
            const csh = mlx.getShape(ca);
            if (csh.len != 3 or csh[0] != 1 or csh[1] != nkeep or csh[2] != conv_dim) return null;
            conv_ins[bi] = ca;
            all_conv_null = false;
        }
        const sraw = cache_ops.state(caches[bi], layer, .ssm);
        if (sraw.ctx != null) {
            const sa: Array = .{ .ctx = sraw.ctx };
            if (mlx.mlx_array_dtype(sa) != state_dt) return null;
            const ssh = mlx.getShape(sa);
            if (ssh.len != 4 or ssh[0] != 1 or ssh[1] != hv or ssh[2] != dv or ssh[3] != dk) return null;
            ssm_ins[bi] = sa;
            all_ssm_null = false;
        }
    }

    var conv_bat_own: Array = .{ .ctx = null };
    defer cmm.freeArr(&conv_bat_own);
    var zero_conv_1: Array = .{ .ctx = null };
    defer cmm.freeArr(&zero_conv_1);
    const conv_in_arr: Array = if (all_conv_null) blk_zc: {
        if (sc.conv_zero_init.ctx != null and mlx.mlx_array_dtype(sc.conv_zero_init) == qkv_dt) {
            break :blk_zc sc.conv_zero_init;
        }
        zero_conv_1 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(&zero_conv_1, &[_]c_int{ 1, nkeep, conv_dim }, 3, qkv_dt, s));
        break :blk_zc zero_conv_1;
    } else blk_cc: {
        for (0..b_cnt) |bi| {
            if (conv_ins[bi].ctx == null) {
                if (sc.conv_zero_init.ctx != null and mlx.mlx_array_dtype(sc.conv_zero_init) == qkv_dt) {
                    conv_ins[bi] = sc.conv_zero_init;
                } else {
                    if (zero_conv_1.ctx == null) {
                        zero_conv_1 = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_zeros(&zero_conv_1, &[_]c_int{ 1, nkeep, conv_dim }, 3, qkv_dt, s));
                    }
                    conv_ins[bi] = zero_conv_1;
                }
            }
        }
        const cvec = mlx.mlx_vector_array_new_data(&conv_ins, b_cnt);
        defer _ = mlx.mlx_vector_array_free(cvec);
        conv_bat_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&conv_bat_own, cvec, 0, s));
        break :blk_cc conv_bat_own;
    };

    var ssm_bat_own: Array = .{ .ctx = null };
    defer cmm.freeArr(&ssm_bat_own);
    var zero_ssm_1: Array = .{ .ctx = null };
    defer cmm.freeArr(&zero_ssm_1);
    const ssm_in_arr: Array = if (all_ssm_null) blk_zs: {
        if (zero_ssm_bat.ctx == null) {
            var zb = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(zb);
            try mlx.check(mlx.mlx_zeros(&zb, &[_]c_int{ b_c, hv, dv, dk }, 4, state_dt, s));
            zero_ssm_bat.* = zb;
        }
        break :blk_zs zero_ssm_bat.*;
    } else blk_sc: {
        for (0..b_cnt) |bi| {
            if (ssm_ins[bi].ctx == null) {
                if (sc.ssm_zero_init.ctx != null and mlx.mlx_array_dtype(sc.ssm_zero_init) == state_dt) {
                    ssm_ins[bi] = sc.ssm_zero_init;
                } else {
                    if (zero_ssm_1.ctx == null) {
                        zero_ssm_1 = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_zeros(&zero_ssm_1, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
                    }
                    ssm_ins[bi] = zero_ssm_1;
                }
            }
        }
        const svec = mlx.mlx_vector_array_new_data(&ssm_ins, b_cnt);
        defer _ = mlx.mlx_vector_array_free(svec);
        ssm_bat_own = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&ssm_bat_own, svec, 0, s));
        break :blk_sc ssm_bat_own;
    };

    const tab = seq_len >= 10;
    const pre_kern = try getGdnBatchPreworkKernel();
    const pre_cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(pre_cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, seq_len, hk, dk }, 4, qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, seq_len, hk, dk }, 4, qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, seq_len, hv, dv }, 4, qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, nkeep, conv_dim }, 3, qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, seq_len, hv }, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(pre_cfg, &[_]c_int{ b_c, seq_len, hv }, 3, qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(pre_cfg, 32, total_toks, 2 * hk + hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(pre_cfg, 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(pre_cfg, "T", qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(pre_cfg, "GT", .float32));
    const has_ci_i: c_int = if (all_conv_null) 0 else 1;
    const pre_ints = .{
        .{ "HK", hk },                  .{ "HV", hv },
        .{ "DK", dk },                  .{ "DV", dv },
        .{ "NKEEP", nkeep },            .{ "C", conv_dim },
        .{ "TAB", @as(c_int, @intFromBool(tab)) },
        .{ "HAS_CONV_INIT", has_ci_i },
        .{ "QSTRIDE", ps.pre_qkv_stride }, .{ "QOFF", ps.pre_qkv_off },
        .{ "BSTRIDE", ps.pre_b_stride },   .{ "BOFF", ps.pre_b_off },
        .{ "ASTRIDE", ps.pre_a_stride },   .{ "AOFF", ps.pre_a_off },
    };
    inline for (pre_ints) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(pre_cfg, kv[0], kv[1]));
    }

    const seq_arr = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(seq_arr);
    const eps_arr = mlx.mlx_array_new_float(c.rms_norm_eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const sigtab_arr: Array = if (tab) try fused_act.sigmoidTableFor(s, qkv_dt) else ps.pre_qkv;
    const pre_ins = [_]Array{
        ps.pre_qkv, conv_in_arr, gw.conv1d_w, sc.q_scale, sc.k_scale, ps.pre_b, ps.pre_a, gw.a_log, gw.dt_bias, sigtab_arr, seq_arr, eps_arr,
    };
    const pre_iv = mlx.mlx_vector_array_new_data(&pre_ins, pre_ins.len);
    defer _ = mlx.mlx_vector_array_free(pre_iv);
    var pre_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pre_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&pre_ov, pre_kern, pre_iv, pre_cfg, s));
    if (mlx.mlx_vector_array_size(pre_ov) != 6) return error.MetalKernelBadOutputCount;

    var q_scaled = mlx.mlx_array_new();
    defer cmm.freeArr(&q_scaled);
    var k_scaled = mlx.mlx_array_new();
    defer cmm.freeArr(&k_scaled);
    var v_heads = mlx.mlx_array_new();
    defer cmm.freeArr(&v_heads);
    var next_conv_bat = mlx.mlx_array_new();
    defer cmm.freeArr(&next_conv_bat);
    var g_arr = mlx.mlx_array_new();
    defer cmm.freeArr(&g_arr);
    var beta_arr = mlx.mlx_array_new();
    defer cmm.freeArr(&beta_arr);
    try mlx.check(mlx.mlx_vector_array_get(&q_scaled, pre_ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&k_scaled, pre_ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&v_heads, pre_ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&next_conv_bat, pre_ov, 3));
    try mlx.check(mlx.mlx_vector_array_get(&g_arr, pre_ov, 4));
    try mlx.check(mlx.mlx_vector_array_get(&beta_arr, pre_ov, 5));

    const gdn_in_bytes: usize = mlx.mlx_array_itemsize(q_scaled);
    const eff_out_dt: mlx.mlx_dtype = if (qkv_dt == .float16) .float16 else .bfloat16;
    const blocked_tb: ?u32 = if (gdn_kernels.gdnBlockedEnabled() and gdn_kernels.gdnBlockedEligible(seq_len, dk, dv, hk, hv))
        gdn_kernels.gdnBlockTFor(gdn_kernels.GDN_BLOCK_T, dk, gdn_in_bytes)
    else
        null;
    const route: gdn_kernels.GdnRoute = if (blocked_tb == null)
        .stock
    else if (gdn_kernels.gdnPipelinedEnabled("qwen4_exp"))
        .pipelined
    else
        .blocked;

    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ b_c, seq_len, hv, dv }, 4, eff_out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &[_]c_int{ b_c, hv, dv, dk }, 4, state_dt));
    try gdn_kernels.gdnSetGrid(kcfg, route, dv, hv, b_c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", qkv_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", state_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", eff_out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", hv));

    const rec_ins = [_]Array{ q_scaled, k_scaled, v_heads, g_arr, beta_arr, ssm_in_arr, seq_arr };
    const rec_iv = mlx.mlx_vector_array_new_data(&rec_ins, rec_ins.len);
    defer _ = mlx.mlx_vector_array_free(rec_iv);
    const gdn_kernel = try gdn_kernels.gdnRouteKernel(route, blocked_tb orelse 0, false);
    var rec_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(rec_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rec_ov, gdn_kernel, rec_iv, kcfg, s));
    if (mlx.mlx_vector_array_size(rec_ov) != 2) return error.MetalKernelBadOutputCount;

    var y_bat = mlx.mlx_array_new();
    defer cmm.freeArr(&y_bat);
    var new_ssm_bat = mlx.mlx_array_new();
    defer cmm.freeArr(&new_ssm_bat);
    try mlx.check(mlx.mlx_vector_array_get(&y_bat, rec_ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&new_ssm_bat, rec_ov, 1));

    errdefer sc.invalidateBatLayer(layer);
    const st3_g = [_]c_int{ 1, 1, 1 };
    const st4_g = [_]c_int{ 1, 1, 1, 1 };
    for (0..b_cnt) |bi| {
        const bi_c: c_int = @intCast(bi);
        var cs_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cs_sl);
        try mlx.check(mlx.mlx_slice(&cs_sl, next_conv_bat, &[_]c_int{ bi_c, 0, 0 }, 3, &[_]c_int{ bi_c + 1, nkeep, conv_dim }, 3, &st3_g, 3, s));
        const v_sc = cache_ops.set_state(caches[bi], layer, .conv, .{ .ctx = cs_sl.ctx });
        if (!v_sc.isOk()) return error.CacheStateUpdateFailed;

        var ss_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ss_sl);
        try mlx.check(mlx.mlx_slice(&ss_sl, new_ssm_bat, &[_]c_int{ bi_c, 0, 0, 0 }, 4, &[_]c_int{ bi_c + 1, hv, dv, dk }, 4, &st4_g, 4, s));
        const v_ss = cache_ops.set_state(caches[bi], layer, .ssm, .{ .ctx = ss_sl.ctx });
        if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
    }
    sc.invalidateBatLayer(layer);

    var y_cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y_cat);
    try mlx.check(mlx.mlx_reshape(&y_cat, y_bat, &[_]c_int{ 1, total_toks, hv, dv }, 4, s));
    return y_cat;
}

fn captureTrimmedMix(arr: Array, seq_len: c_int, win_c: c_int, s: cmm.Stream) !Array {
    if (win_c > 0 and seq_len > win_c) {
        const ash = mlx.getShape(arr);
        var sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sl);
        try mlx.check(mlx.mlx_slice(&sl, arr, &[_]c_int{ 0, seq_len - win_c, 0 }, 3, &[_]c_int{ ash[0], seq_len, ash[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var sl_c = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sl_c);
        try mlx.check(mlx.mlx_contiguous(&sl_c, sl, false, s));
        return sl_c;
    }
    return try cmm.cloneArr(arr);
}

fn appendDflash2Async(
    m: *load_mod.LoadedModel,
    ms: *mtp_mod.MtpSlotState,
    caps: []const Array,
    pos_off: c_int,
    pos_len: c_int,
) !void {
    const dw = &m.dflash2.?;
    const n_caps = dw.targetLayers().len;
    const ds = try ms.ensureDflash2(m.allocator, dw);
    _ = try m.df2_kv_pool.exportSlotIfBound(ds, m.s);
    try ds.appendContextWithFullLen(dw, caps[0..n_caps], @intCast(pos_off), @intCast(pos_len));
    const ev_df = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev_df);
    ds.appendEvalArrays(ev_df);
    if (mlx.mlx_vector_array_size(ev_df) > 0) try mlx.check(mlx.mlx_async_eval(ev_df));
    if (pos_off + pos_len > 0) {
        ms.last_pos = @intCast(pos_off + pos_len - 1);
        ms.has_last_stream = true;
    }
}

fn prefillEvalEvery(host_eval_every: u32) u32 {
    var cached = g_prefill_eval_every.load(.monotonic);
    if (cached == -2) {
        const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_PREFILL_EVAL_EVERY")) |raw| blk: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(i32, trimmed, 10) catch -1;
            break :blk @max(-1, parsed);
        } else -1;
        g_prefill_eval_every.store(val, .monotonic);
        cached = val;
    }
    return if (cached >= 0) @intCast(cached) else host_eval_every;
}

pub fn rusageUs(ru: std.posix.rusage) f64 {
    const u_us = @as(f64, @floatFromInt(ru.utime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru.utime.usec));
    const s_us = @as(f64, @floatFromInt(ru.stime.sec)) * 1_000_000.0 + @as(f64, @floatFromInt(ru.stime.usec));
    return u_us + s_us;
}

pub fn monoNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

pub fn syncArr(arr: Array) void {
    if (arr.ctx == null) return;
    const ev = mlx.mlx_vector_array_new_value(arr);
    defer _ = mlx.mlx_vector_array_free(ev);
    mlx.check(mlx.mlx_eval(ev)) catch {};
}

pub fn syncArrs(arrs: []const Array) void {
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for (arrs) |a| {
        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(ev, a);
    }
    if (mlx.mlx_vector_array_size(ev) > 0) mlx.check(mlx.mlx_eval(ev)) catch {};
}

fn savePrevMoeArrs(prev: *[7]Array, prev_n: *usize, moe_res: h8m.MoeForwardOut) !void {
    for (prev[0..prev_n.*]) |*pa| cmm.freeArr(pa);
    prev_n.* = 0;
    errdefer {
        for (prev[0..prev_n.*]) |*pa| cmm.freeArr(pa);
        prev_n.* = 0;
    }
    switch (moe_res) {
        .merged => |arr| {
            prev[0] = try cmm.cloneArr(arr);
            prev_n.* = 1;
        },
        .deferred => |d| {
            prev[0] = try cmm.cloneArr(d.routed_f32);
            prev_n.* = 1;
            prev[1] = try cmm.cloneArr(d.s_down);
            prev_n.* = 2;
            prev[2] = try cmm.cloneArr(d.sg_logit);
            prev_n.* = 3;
        },
        .deferred_det5 => |d| {
            const src_arrs = [_]Array{ d.det5.y_acc, d.det5.ht_key, d.det5.ht_val, d.det5.ovf_bloom, d.det5.ht_stat, d.s_down, d.sg_logit };
            for (src_arrs, 0..) |elem, idx| {
                prev[idx] = try cmm.cloneArr(elem);
                prev_n.* = idx + 1;
            }
        },
    }
}

fn kickPreUnpackForLayer(
    c: *const cfg_mod.Config,
    h4: *const h8m.Hint4lExperts,
    dep: Array,
    async_unpack_mode: u8,
    pre_gu_i8: *Array,
    pre_split2: *h8m.PreUnpackSplit2,
) !void {
    if (async_unpack_mode >= 8 and h8m.h4lUnpackSplit2Enabled()) {
        pre_split2.* = try h8m.kickAttentionSplit2(c, h4, dep, async_unpack_mode);
    } else if ((async_unpack_mode == 6 or async_unpack_mode == 7) and h8m.h4lUnpackSplit2Enabled()) {
        pre_split2.* = try h8m.kickHint4lUnpackSplit2WithDep(c, h4, dep, async_unpack_mode == 7);
    } else if (async_unpack_mode == 4) {
        pre_gu_i8.* = try h8m.kickHint4lUnpackGateUpWithDep(c, h4, dep);
    } else if (async_unpack_mode == 1 or async_unpack_mode == 2) {
        pre_gu_i8.* = try h8m.kickHint4lUnpackGateUpAsync(c, h4);
    }
}

fn logWideStatsIfEnabled(seq_len: c_int) void {
    if (seq_len < 4096) return;
    if (!wide_reserve.statsEnabled()) return;
    const ws = wide_reserve.stats() orelse return;
    kit.log.info(
        "[qwen4_hint8] wide_reserve stats (S={d}): buffers={d} bytes={d}MB idle={d}MB hits={d} misses={d} miss_mb={d}\n",
        .{ seq_len, ws.buffers, ws.bytes >> 20, ws.idle >> 20, ws.hits, ws.misses, ws.miss_bytes >> 20 },
    );
}

pub fn forward(
    m: *load_mod.LoadedModel,
    slot: *SlotState,
    mtp_slot: ?*mtp_mod.MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    const s = m.s;
    const c = m.config;
    const cache_ops = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len == 0) return error.MissingCacheHandle;
    const cache = f.caches.slice()[0];
    const offset: c_int = if (f.positions.len > 0) @intCast(f.positions.slice()[0]) else 0;
    const slot_id: u32 = if (f.slots.len > 0) f.slots.slice()[0] else gdn.w1_no_slot_id;
    if (offset == 0) {
        m.gdn_scratch.tombstoneW1Handle(cache);
        if (slot_id != gdn.w1_no_slot_id) m.gdn_scratch.tombstoneW1Slot(slot_id);
        m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slot));
        slot.reset();
        if (mtp_slot) |ms| {
            if (ms.dflash2_state) |*ds| {
                m.df2_kv_pool.tombstoneSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds));
            }
            ms.reset();
        }
    } else {
        if (slot.gdn_group_bound or slot.ple_group_bound) {
            try mtp_mod.flushSlotFromPersistentGroup(m, slot, cache, cache_ops);
        }
        if (slot.solo_gdn_lazy.active) {
            try mtp_mod.flushSoloLazyGdn(m, slot, cache, cache_ops, s);
        }
        if (mtp_slot) |ms| {
            if (ms.open_verify) |*prev| {
                prev.deinit();
                ms.open_verify = null;
            }
        }
    }
    // A plain forward after a deferred commit: evaluate what the commit left for the next verify.
    slot.round_writes.flushNext();
    try m.gdn_scratch.flushW1Slot(cache_ops, cache, slot_id, s);

    try gdn.ensureScratch(c, &m.gdn_scratch, s);

    const resolved = try resolveIds(m.allocator, f, s);
    defer _ = mlx.mlx_array_free(resolved.arr);
    defer m.allocator.free(resolved.host);

    const batch: c_int = 1;
    const seq_len: c_int = @intCast(f.rows);
    const hc_cnt: c_int = @intCast(c.hc_count);
    wide_reserve.armIfLazyForPrefill(seq_len);
    wide_reserve.disarmIfBatchedDecode(batch);

    const do_ple_timing = pleTimingEnabled();
    const ple_fast = ple.pleFastEnabled();
    const has_ple_layer = for (m.layers) |*lay| {
        if (lay.ple != null) break true;
    } else false;
    var ple_fast_handle: ?ple_table.PleGatherPool.AsyncHandle = if (ple_fast and seq_len >= 256 and has_ple_layer and m.ple_table.isHeld())
        try ple.startFastGatherAsync(&m.ple_hash, &m.ple_table, &slot.ple_state, resolved.host, do_ple_timing)
    else
        null;
    defer if (ple_fast_handle) |*fh| fh.deinit();

    const angles_opt: ?Array = if (c.head_dim == 256 and seq_len >= 1 and seq_len <= 32)
        try qk_norm_rope.ropeAngleRows(
            s,
            @intCast(c.rotaryDims()),
            .{ .value = c.rope_theta, .has_value = true },
            .{ .ctx = null },
            offset,
            seq_len,
            m.allocator,
            1.0,
            1.0,
        )
    else
        null;
    defer if (angles_opt) |ang| {
        _ = mlx.mlx_array_free(ang);
    };
    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;

    var kv_pool_full_idxs: [attn.TrunkGroupKvPool.max_pool_layers]usize = undefined;
    var n_full_pool: usize = 0;
    for (m.layers, 0..) |*ly_p, li_p| {
        if (ly_p.attn == .full) {
            if (n_full_pool < attn.TrunkGroupKvPool.max_pool_layers) {
                kv_pool_full_idxs[n_full_pool] = li_p;
            }
            n_full_pool += 1;
        }
    }
    var use_kv_pool_solo = false;
    var kv_pool_row: usize = 0;
    {
        const kv_pool_cap_cfg: c_int = attn.groupKvPoolMaxCap();
        const ratio_p: c_int = @intCast(c.indexer_compress_ratio);
        const idx_hd_p: c_int = @intCast(c.indexer_head_dim);
        const hd_p: c_int = @intCast(c.head_dim);
        const rd_p: c_int = @intCast(c.rotaryDims());
        const kv_h_p: c_int = @intCast(c.num_key_value_heads);
        const is_prefill_fwd = if (@hasField(abi.Forward, "prefill"))
            (f.size < @offsetOf(abi.Forward, "prefill") + @sizeOf(bool) or f.prefill)
        else
            true;
        var want_pool_solo = attn.groupKvPoolActiveFor(c) and
            !compileDecodeEnabled() and
            offset >= 0 and
            ((offset == 0 and seq_len >= 2) or (offset > 0 and slot.kv_pool_bound and (seq_len >= 2 or (seq_len == 1 and is_prefill_fwd)))) and
            offset + seq_len <= kv_pool_cap_cfg and
            !(offset == 0 and f.logits == .none and seq_len >= kv_pool_cap_cfg) and
            n_full_pool > 0 and
            n_full_pool <= attn.TrunkGroupKvPool.max_pool_layers and
            mlx.streamIsGpu(s) and
            mlx.mlx_array_dtype(m.embed_w) == .bfloat16 and
            ratio_p == 4 and
            idx_hd_p == 128 and
            hd_p == 256 and
            (rd_p == 64 or rd_p == 0) and
            (offset > 0 or m.trunk_kv_pool.active_count + 1 <= attn.TrunkGroupKvPool.max_pool_cap);
        if (want_pool_solo) {
            for (0..n_full_pool) |qi_chk| {
                if (cache_ops.len(cache, attn.kvCacheLayerIdx(c, @intCast(qi_chk), kv_pool_full_idxs[qi_chk])) != 0) {
                    want_pool_solo = false;
                    break;
                }
            }
        }
        if (want_pool_solo and offset > 0) {
            if (m.trunk_kv_pool.findSlot(attn.TrunkGroupKvPool.slotKey(slot))) |existing_row| {
                const ent = &m.trunk_kv_pool.slots[existing_row];
                var hist_match = (ent.slot_epoch == slot.kv_pool_epoch and
                    ent.base_cache_len == 0 and
                    ent.qsa_host_synced and
                    ent.kv_len == offset and
                    m.trunk_kv_pool.n_layers == n_full_pool and
                    offset + seq_len <= m.trunk_kv_pool.kv_cap);
                if (hist_match) {
                    const exp_nb = @divTrunc(offset, 4);
                    const exp_rem = @rem(offset, 4);
                    for (0..n_full_pool) |qi_chk| {
                        const ql = &slot.qsa_layers[kv_pool_full_idxs[qi_chk]];
                        const tail_len: c_int = if (ql.raw_tail.ctx != null) mlx.getShape(ql.raw_tail)[1] else 0;
                        if (ql.hist_len != offset or ql.pending_k_len != 0 or ql.pooledCount() != exp_nb or tail_len != exp_rem) {
                            hist_match = false;
                            break;
                        }
                    }
                }
                if (hist_match) {
                    try m.trunk_kv_pool.syncDeps();
                    kv_pool_row = existing_row;
                    use_kv_pool_solo = true;
                }
            }
        } else if (want_pool_solo) {
            const need_cap = @max(@as(usize, 2), m.trunk_kv_pool.active_count + 1);
            if (m.trunk_kv_pool.ensureCapacity(
                n_full_pool,
                kv_pool_full_idxs[0..n_full_pool],
                need_cap,
                kv_h_p,
                kv_pool_cap_cfg,
                s,
            )) |_| {
                try m.trunk_kv_pool.syncDeps();
                if (m.trunk_kv_pool.bindSlotForPrefill(
                    attn.TrunkGroupKvPool.slotKey(slot),
                    &slot.kv_pool_bound,
                    &slot.kv_pool_epoch,
                    slot.qsa_layers,
                    0,
                    s,
                )) |row_idx| {
                    kv_pool_row = row_idx;
                    use_kv_pool_solo = true;
                } else |_| {}
            } else |_| {}
        }
    }
    if (!use_kv_pool_solo and slot.kv_pool_bound) {
        try mtp_mod.flushSlotFromPersistentGroup(m, slot, cache, cache_ops);
    }
    errdefer if (use_kv_pool_solo) {
        m.trunk_kv_pool.syncDeps() catch {};
        m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slot));
        slot.kv_pool_bound = false;
        slot.kv_pool_epoch +%= 1;
    };

    // Embed token ids and tile across hc residual streams: [1, S, hc * hidden]
    var h = blk: {
        var flat_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_ids);
        try mlx.check(mlx.mlx_reshape(&flat_ids, resolved.arr, &[_]c_int{seq_len}, 1, s));
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, flat_ids, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ batch, seq_len, @intCast(c.hidden_size) }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk tiled;
    };
    defer cmm.freeArr(&h);

    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const fast_gather = ple.pleFastGatherEnabled();
    const PlePrefetchState = struct {
        allocator: std.mem.Allocator,
        hash: *const ple_table.NgramHash,
        table: *const ple_table.EmbeddedBf16Table,
        slot_state: *ple.PleSlotState,
        ids: []const u32,
        fast_gather: bool,
        do_timing: bool,
        out_u16: ?[]u16 = null,
        emb: Array = .{ .ctx = null },
        hash_ns: i64 = 0,
        gather_ns: i64 = 0,
        upload_ns: i64 = 0,
        thr_tot_ns: i64 = 0,
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const t_thr0 = if (ctx.do_timing) monoNs() else 0;
            var gt: ple.GatherTiming = .{};
            const buf = ple.gatherEmbeddingHostTimed(
                ctx.allocator,
                ctx.hash,
                ctx.table,
                ctx.slot_state,
                ctx.ids,
                ctx.fast_gather,
                if (ctx.do_timing) &gt else null,
            ) catch |e| {
                ctx.err = e;
                return;
            };
            ctx.hash_ns = gt.hash_ns;
            ctx.gather_ns = gt.gather_ns;
            if (ctx.fast_gather and ctx.ids.len >= 512) {
                const tu0 = if (ctx.do_timing) monoNs() else 0;
                ctx.emb = ple.prebuildEmbArray(buf, ctx.hash.n_heads, ctx.table.dim, 1, @intCast(ctx.ids.len));
                ctx.allocator.free(buf);
                if (ctx.do_timing) ctx.upload_ns = monoNs() - tu0;
            } else {
                ctx.out_u16 = buf;
            }
            if (ctx.do_timing) ctx.thr_tot_ns = monoNs() - t_thr0;
        }
    };
    var ple_prefetch: PlePrefetchState = .{
        .allocator = m.allocator,
        .hash = &m.ple_hash,
        .table = &m.ple_table,
        .slot_state = &slot.ple_state,
        .ids = resolved.host,
        .fast_gather = fast_gather,
        .do_timing = do_ple_timing,
    };
    var ple_thr: ?std.Thread = if (ple_fast_handle == null and seq_len >= 512 and m.layers.len > 1 and m.layers[1].ple != null)
        std.Thread.spawn(.{}, PlePrefetchState.run, .{&ple_prefetch}) catch null
    else
        null;
    defer {
        if (ple_thr) |thr| thr.join();
        if (ple_prefetch.out_u16) |buf| m.allocator.free(buf);
        cmm.freeArr(&ple_prefetch.emb);
    }

    const do_rl = rooflineEnabled();
    const t_fwd_start = if (do_rl) monoNs() else 0;
    const ru_fwd_start = if (do_rl) std.posix.getrusage(0) else undefined;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;
    var ns_eval: i64 = 0;

    var df2_caps: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
    defer for (&df2_caps) |*ca| cmm.freeArr(ca);
    const df2_active = (m.dflash2 != null and mtp_slot != null);
    const df2_tap_mode = if (df2_active) dflash2_mod.tapMode() else .mean;

    var prev_moe_arrs: [8][7]Array = @splat(@splat(.{ .ctx = null }));
    defer for (&prev_moe_arrs) |*slot_arrs| {
        for (slot_arrs) |*pa| cmm.freeArr(pa);
    };
    var prev_moe_n: [8]usize = @splat(0);
    var prev_moe_len: usize = 0;
    const async_unpack_mode = h8m.h4lAsyncUnpackMode();
    const async_sync_depth = h8m.h4lAsyncSyncDepth();

    var qi: u32 = 0;
    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            var ple_write_pend: ?hc.HcPending = null;
            defer if (ple_write_pend) |*pd| pd.deinit();
            if (pending) |pd| {
                if (ple.pleGpuV2Enabled() and batch == 1 and seq_len >= 64 and pw.joined_kv != null and c.ple_conv_kernel >= 2 and
                    !pd.hasDeferredMoe() and
                    mlx.mlx_array_dtype(pd.out) == .bfloat16 and mlx.mlx_array_dtype(pd.inj) == .bfloat16)
                {
                    ple_write_pend = pd;
                    pending = null;
                }
            }
            if (pending != null) {
                try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
            }
            const ple_po_opt: ?Array = if (ple_write_pend) |pd| pd.out else null;
            const ple_pi_opt: ?Array = if (ple_write_pend) |pd| pd.inj else null;
            const tp0 = if (do_rl) monoNs() else 0;
            var ple_hash_ns: i64 = 0;
            var ple_gather_ns: i64 = 0;
            var ple_upload_ns: i64 = 0;
            var ple_thr_tot_ns: i64 = 0;
            var ple_join_wait_ns: i64 = 0;
            var ple_gpu_ns: i64 = 0;
            const next_h = if (ple_fast_handle) |*fh| blk_ple_fast: {
                const tj0 = if (do_ple_timing) monoNs() else 0;
                fh.wait();
                if (do_ple_timing) ple_join_wait_ns = monoNs() - tj0;
                ple.advanceSlotPrev(&slot.ple_state, m.ple_hash.eos, resolved.host, m.ple_hash.ngram_size - 1);
                ple_gather_ns = fh.gather_ns;
                ple_thr_tot_ns = fh.gather_ns;
                const tu0 = if (do_ple_timing) monoNs() else 0;
                const emb_arr = try ple.prebuildEmbArrayZeroCopy(fh, batch, seq_len, s);
                defer _ = mlx.mlx_array_free(emb_arr);
                if (do_ple_timing) ple_upload_ns = monoNs() - tu0;
                const tg0 = if (do_ple_timing) monoNs() else 0;
                const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                if (do_ple_timing) {
                    syncArr(res_h);
                    ple_gpu_ns = monoNs() - tg0;
                }
                fh.deinit();
                ple_fast_handle = null;
                break :blk_ple_fast res_h;
            } else if (ple_thr) |thr| blk_ple: {
                const tj0 = if (do_ple_timing) monoNs() else 0;
                thr.join();
                ple_thr = null;
                if (do_ple_timing) ple_join_wait_ns = monoNs() - tj0;
                if (ple_prefetch.err) |e| return e;
                ple_hash_ns = ple_prefetch.hash_ns;
                ple_gather_ns = ple_prefetch.gather_ns;
                ple_upload_ns = ple_prefetch.upload_ns;
                ple_thr_tot_ns = ple_prefetch.thr_tot_ns;
                if (ple_prefetch.emb.ctx != null) {
                    const emb_arr = ple_prefetch.emb;
                    ple_prefetch.emb = .{ .ctx = null };
                    defer _ = mlx.mlx_array_free(emb_arr);
                    const tg0 = if (do_ple_timing) monoNs() else 0;
                    const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                    if (do_ple_timing) {
                        syncArr(res_h);
                        ple_gpu_ns = monoNs() - tg0;
                    }
                    break :blk_ple res_h;
                }
                const host_u16 = ple_prefetch.out_u16 orelse unreachable;
                ple_prefetch.out_u16 = null;
                defer m.allocator.free(host_u16);
                const tu0 = if (do_ple_timing) monoNs() else 0;
                const emb_arr = ple.prebuildEmbArray(host_u16, m.ple_hash.n_heads, m.ple_table.dim, batch, seq_len);
                defer _ = mlx.mlx_array_free(emb_arr);
                if (do_ple_timing) ple_upload_ns = monoNs() - tu0;
                const tg0 = if (do_ple_timing) monoNs() else 0;
                const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                if (do_ple_timing) {
                    syncArr(res_h);
                    ple_gpu_ns = monoNs() - tg0;
                }
                break :blk_ple res_h;
            } else blk_sync_ple: {
                var gt: ple.GatherTiming = .{};
                const host_u16 = try ple.gatherEmbeddingHostTimed(
                    m.allocator,
                    &m.ple_hash,
                    &m.ple_table,
                    &slot.ple_state,
                    resolved.host,
                    fast_gather,
                    if (do_ple_timing) &gt else null,
                );
                defer m.allocator.free(host_u16);
                ple_hash_ns = gt.hash_ns;
                ple_gather_ns = gt.gather_ns;
                const tu0 = if (do_ple_timing) monoNs() else 0;
                const emb_arr = ple.prebuildEmbArray(host_u16, m.ple_hash.n_heads, m.ple_table.dim, batch, seq_len);
                defer _ = mlx.mlx_array_free(emb_arr);
                if (do_ple_timing) ple_upload_ns = monoNs() - tu0;
                const tg0 = if (do_ple_timing) monoNs() else 0;
                const res_h = try ple.forwardWithEmbArrayPending(c, pw, &slot.ple_state, h, emb_arr, ple_po_opt, ple_pi_opt, m.ones_hidden, batch, seq_len, s);
                if (do_ple_timing) {
                    syncArr(res_h);
                    ple_gpu_ns = monoNs() - tg0;
                }
                break :blk_sync_ple res_h;
            };
            if (do_rl) {
                if (!do_ple_timing) syncArr(next_h);
                ns_ple += monoNs() - tp0;
            }
            if (do_ple_timing) {
                const workers = if (ple_fast) ple_table.pleFastWorkers() else ple_table.pleGatherWorkers();
                const hash_gather_ns = ple_hash_ns + ple_gather_ns;
                if (fast_gather or ple_fast) {
                    kit.log.info(
                        "[ple-timing] S={d} fast={any} workers={d} superpage={any} | gather_total_ms={d:.2} upload_ms={d:.2} thr_tot_ms={d:.2} join_wait_ms={d:.2} ple_gpu_ms={d:.2}\n",
                        .{
                            seq_len,
                            fast_gather or ple_fast,
                            workers,
                            m.ple_table.held_superpage,
                            @as(f64, @floatFromInt(hash_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_upload_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_thr_tot_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_join_wait_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gpu_ns)) / 1e6,
                        },
                    );
                } else {
                    kit.log.info(
                        "[ple-timing] S={d} fast={any} workers={d} superpage={any} | hash_ms={d:.2} gather_ms={d:.2} hash_gather_ms={d:.2} upload_ms={d:.2} thr_tot_ms={d:.2} join_wait_ms={d:.2} ple_gpu_ms={d:.2}\n",
                        .{
                            seq_len,
                            fast_gather,
                            workers,
                            m.ple_table.held_superpage,
                            @as(f64, @floatFromInt(ple_hash_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(hash_gather_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_upload_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_thr_tot_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_join_wait_ns)) / 1e6,
                            @as(f64, @floatFromInt(ple_gpu_ns)) / 1e6,
                        },
                    );
                }
            }
            cmm.freeArr(&h);
            h = next_h;
        }

        const async_unpack = h8m.unpackLayerEnabled(async_unpack_mode, l.attn == .full) and
            h8m.canAsyncUnpackHint4l(c, &l.moe, batch, seq_len, s);
        var pre_gu_i8: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_gu_i8);
        var pre_split2: h8m.PreUnpackSplit2 = .{};
        defer pre_split2.deinit();

        const compile_decode_on = compileDecodeEnabled() and batch == 1 and seq_len >= 1 and seq_len <= compile_max_m and mlx.streamIsGpu(s);
        const prev_out_opt: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.out else null) else null;
        const prev_inj_opt: ?Array = if (pending) |pd| (if (!pd.hasDeferredMoe()) pd.inj else null) else null;

        // Attention/GDN block under HC read/write (deferred write fused into next hc_mlp read when eligible).
        const thc_a0 = if (do_rl) monoNs() else 0;
        const is_df2_attn_tap = df2_active and df2_tap_mode == .attn_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        var attn_out: Array = .{ .ctx = null };
        defer cmm.freeArr(&attn_out);
        var pre_a_inj: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_a_inj);

        switch (l.attn) {
            .linear => |*gw| {
                if (compile_decode_on and canCompileRegionB(m, li, h, prev_out_opt, prev_inj_opt, seq_len)) {
                    var reg_b = try runRegionB(m, li, h, prev_out_opt, prev_inj_opt, seq_len);
                    defer reg_b.deinit();
                    if (pending) |*pd| {
                        pd.deinit();
                        pending = null;
                    }
                    cmm.freeArr(&h);
                    h = reg_b.h_next;
                    reg_b.h_next = .{ .ctx = null };
                    if (df2_active and df2_tap_mode == .attn_mix) {
                        if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                            const win_c: c_int = @intCast(m.dflash2.?.config.sliding_window);
                            df2_caps[cap_idx] = try captureTrimmedMix(reg_b.pre_a_mixed, seq_len, win_c, s);
                        }
                    }
                    if (do_rl) {
                        syncArr(reg_b.j_all);
                        ns_hc += monoNs() - thc_a0;
                    }
                    const tat0 = if (do_rl) monoNs() else 0;
                    attn_out = try gdnFromPreProj(m, li, &reg_b, cache_ops, cache, seq_len);
                    if (do_rl) {
                        syncArr(attn_out);
                        ns_gdn += monoNs() - tat0;
                    }
                    pre_a_inj = reg_b.pre_a_inj;
                    reg_b.pre_a_inj = .{ .ctx = null };
                } else {
                    var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_attn, m.ones_hidden, batch, seq_len, &pending, true, false, s);
                    defer pre_a.deinit();
                    if (df2_active and df2_tap_mode == .attn_mix) {
                        if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                            const win_c: c_int = @intCast(m.dflash2.?.config.sliding_window);
                            df2_caps[cap_idx] = try captureTrimmedMix(pre_a.mixed, seq_len, win_c, s);
                        }
                    }
                    if (do_rl) {
                        syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
                        ns_hc += monoNs() - thc_a0;
                    }
                    if (async_unpack) {
                        const dep = if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q;
                        try kickPreUnpackForLayer(c, &l.moe.routed.hint4l, dep, async_unpack_mode, &pre_gu_i8, &pre_split2);
                    }
                    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
                    const a_q_opt: ?Array = if (pre_a.mixed_q.ctx != null) pre_a.mixed_q else null;
                    const a_s_opt: ?Array = if (pre_a.mixed_s.ctx != null) pre_a.mixed_s else null;
                    const tat0 = if (do_rl) monoNs() else 0;
                    attn_out = try gdn.forwardWithPreQuant(c, gw, &m.gdn_scratch, pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, cache_ops, cache, layer_u32, batch, seq_len, s);
                    if (do_rl) {
                        syncArr(attn_out);
                        ns_gdn += monoNs() - tat0;
                    }
                    pre_a_inj = pre_a.inj;
                    pre_a.inj = .{ .ctx = null };
                }
            },
            .full => |*aw| {
                const dense_prefix_blk = attn.qsaDensePrefixEnabled() and offset == 0 and seq_len > @as(c_int, @intCast(c.indexer_budget + c.indexer_compress_ratio));
                if (compile_decode_on and !dense_prefix_blk and canCompileRegionC(m, li, h, prev_out_opt, prev_inj_opt, angles_opt, seq_len)) {
                    var reg_c = try runRegionC(m, li, h, prev_out_opt, prev_inj_opt, angles_opt, seq_len);
                    defer reg_c.deinit();
                    if (pending) |*pd| {
                        pd.deinit();
                        pending = null;
                    }
                    cmm.freeArr(&h);
                    h = reg_c.h_next;
                    reg_c.h_next = .{ .ctx = null };
                    if (df2_active and df2_tap_mode == .attn_mix) {
                        if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                            const win_c: c_int = @intCast(m.dflash2.?.config.sliding_window);
                            df2_caps[cap_idx] = try captureTrimmedMix(reg_c.pre_a_mixed, seq_len, win_c, s);
                        }
                    }
                    if (do_rl) {
                        syncArr(reg_c.q_rope);
                        ns_hc += monoNs() - thc_a0;
                    }
                    const tat0 = if (do_rl) monoNs() else 0;
                    attn_out = try attnFromPrePrep(m, li, qi, &slot.qsa_layers[li], &reg_c, cache_ops, cache, offset, seq_len);
                    if (do_rl) {
                        syncArr(attn_out);
                        ns_attn += monoNs() - tat0;
                    }
                    qi += 1;
                    pre_a_inj = reg_c.pre_a_inj;
                    reg_c.pre_a_inj = .{ .ctx = null };
                } else {
                    const skip_attn_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_attn_tap and attn.canSkipBf16Mixed(c, aw, batch, seq_len, s);
                    var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_attn, m.ones_hidden, batch, seq_len, &pending, true, skip_attn_mixed, s);
                    defer pre_a.deinit();
                    if (df2_active and df2_tap_mode == .attn_mix) {
                        if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                            const win_c: c_int = @intCast(m.dflash2.?.config.sliding_window);
                            df2_caps[cap_idx] = try captureTrimmedMix(pre_a.mixed, seq_len, win_c, s);
                        }
                    }
                    if (do_rl) {
                        syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
                        ns_hc += monoNs() - thc_a0;
                    }
                    if (async_unpack) {
                        const dep = if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q;
                        try kickPreUnpackForLayer(c, &l.moe.routed.hint4l, dep, async_unpack_mode, &pre_gu_i8, &pre_split2);
                    }
                    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
                    const a_q_opt: ?Array = if (pre_a.mixed_q.ctx != null) pre_a.mixed_q else null;
                    const a_s_opt: ?Array = if (pre_a.mixed_s.ctx != null) pre_a.mixed_s else null;
                    const tat0 = if (do_rl) monoNs() else 0;
                    const pool_target_solo: ?attn.PrefillKvPoolTarget = if (use_kv_pool_solo)
                        .{ .pool = &m.trunk_kv_pool, .qi = @intCast(qi), .row = kv_pool_row }
                    else
                        null;
                    attn_out = try attn.forwardWithPreQuantPooled(c, aw, &slot.qsa_layers[li], pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, cache_ops, cache, attn.kvCacheLayerIdx(c, qi, li), offset, batch, seq_len, angles_opt, eps_arr_opt, pool_target_solo, s);
                    if (do_rl) {
                        syncArr(attn_out);
                        ns_attn += monoNs() - tat0;
                    }
                    qi += 1;
                    pre_a_inj = pre_a.inj;
                    pre_a.inj = .{ .ctx = null };
                }
            },
        }

        const next_no_ple = li + 1 < m.layers.len and m.layers[li + 1].ple == null;
        const is_df2_mlp_tap = df2_active and df2_tap_mode == .mlp_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        const df2_post_cap_idx: ?usize = if (df2_active and df2_tap_mode != .attn_mix and df2_tap_mode != .mlp_mix)
            m.dflash2.?.capturesLayer(layer_u32)
        else
            null;
        const eff_ev = prefillEvalEvery(f.eval_every);
        const has_eval = eff_ev > 0 and ((li + 1) % eff_ev == 0 or li + 1 == m.layers.len);

        if (compile_decode_on and !is_df2_mlp_tap and pending == null and canCompileRegionA(m, li, h, attn_out, pre_a_inj, seq_len)) {
            if (prev_moe_n[1] > 0) {
                for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                prev_moe_n[1] = 0;
            }
            if (prev_moe_len > 0) {
                for (0..prev_moe_len) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[si] = 0;
                }
                prev_moe_len = 0;
            }
            const tmoe0 = if (do_rl) monoNs() else 0;
            var reg_a = try runRegionA(m, li, h, attn_out, pre_a_inj, seq_len);
            defer reg_a.deinit();
            cmm.freeArr(&h);
            h = reg_a.h_next;
            reg_a.h_next = .{ .ctx = null };
            if (do_rl) {
                syncArr(reg_a.mlp_out);
                ns_moe += monoNs() - tmoe0;
            }
            const thcw0 = if (do_rl) monoNs() else 0;
            if (next_no_ple) {
                try hc.hcWriteOrDefer(c, &h, reg_a.mlp_out, reg_a.pre_m_inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
            } else {
                const next_h = try hc.hcWrite(c, h, reg_a.mlp_out, reg_a.pre_m_inj, batch, seq_len, s);
                cmm.freeArr(&h);
                h = next_h;
            }
            if (do_rl) ns_hc += monoNs() - thcw0;
        } else {
            try hc.hcWriteOrDefer(c, &h, attn_out, pre_a_inj, batch, seq_len, &l.hc_mlp, &pending, s);

            if (async_unpack and async_unpack_mode == 1) {
                if (pending) |pd| {
                    try h8m.asyncEvalArrs(&.{ pd.out, pd.inj });
                } else {
                    try h8m.asyncEvalArrs(&.{h});
                }
                if (prev_moe_n[1] > 0) {
                    syncArrs(prev_moe_arrs[1][0..prev_moe_n[1]]);
                    for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[1] = 0;
                }
            } else if (!async_unpack) {
                if (prev_moe_n[1] > 0) {
                    for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[1] = 0;
                }
                if (prev_moe_len > 0) {
                    for (0..prev_moe_len) |si| {
                        for (prev_moe_arrs[si][0..prev_moe_n[si]]) |*pa| cmm.freeArr(pa);
                        prev_moe_n[si] = 0;
                    }
                    prev_moe_len = 0;
                }
            }

            // MoE block under HC read/write
            const thc_m0 = if (do_rl) monoNs() else 0;
            const skip_moe_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_mlp_tap and h8m.canSkipBf16Mixed(c, &l.moe, batch, seq_len, s);
            var pre_m = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_mlp, m.ones_hidden, batch, seq_len, &pending, true, skip_moe_mixed, s);
            defer pre_m.deinit();
            if (df2_active and df2_tap_mode == .mlp_mix) {
                if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                    const win_c: c_int = @intCast(m.dflash2.?.config.sliding_window);
                    df2_caps[cap_idx] = try captureTrimmedMix(pre_m.mixed, seq_len, win_c, s);
                }
            }
            if (do_rl) {
                syncArr(if (pre_m.mixed.ctx != null) pre_m.mixed else pre_m.mixed_q);
                ns_hc += monoNs() - thc_m0;
            }
            const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
            const m_q_opt: ?Array = if (pre_m.mixed_q.ctx != null) pre_m.mixed_q else null;
            const m_s_opt: ?Array = if (pre_m.mixed_s.ctx != null) pre_m.mixed_s else null;
            const defer_mode: h8m.MoeDeferMode = if (next_no_ple and (df2_post_cap_idx == null) and batch == 1 and seq_len >= 64)
                (if (hc.canFuseDet5Prefill(c, &m.layers[li + 1].hc_attn, seq_len))
                    .det5
                else if (hc.moeHcFuseEnabled())
                    .moe_f32
                else
                    .none)
            else
                .none;
            const tmoe0 = if (do_rl) monoNs() else 0;
            const pre_gu_opt: ?*Array = if (async_unpack and async_unpack_mode != 3) &pre_gu_i8 else null;
            const pre_split2_opt: ?*h8m.PreUnpackSplit2 = if (pre_split2.w_lo.ctx != null) &pre_split2 else null;
            var moe_out = try h8m.forwardLayerWithPreQuantDeferredAsyncSplit2(c, &l.moe, pre_m.mixed, m_rot_opt, m_q_opt, m_s_opt, @intCast(li), defer_mode, pre_gu_opt, pre_split2_opt, s);
            defer moe_out.deinit();
            if (do_rl) {
                switch (moe_out) {
                    .merged => |arr| syncArr(arr),
                    .deferred => |d| syncArrs(&[_]Array{ d.routed_f32, d.s_down, d.sg_logit }),
                    .deferred_det5 => |d| syncArrs(&[_]Array{ d.det5.y_acc, d.det5.ht_key, d.det5.ht_val, d.det5.ovf_bloom, d.det5.ht_stat, d.s_down, d.sg_logit }),
                }
                ns_moe += monoNs() - tmoe0;
            }
            if (async_unpack and li + 1 < m.layers.len) {
                if (async_unpack_mode == 1) {
                    for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                    prev_moe_arrs[1] = prev_moe_arrs[0];
                    prev_moe_n[1] = prev_moe_n[0];
                    prev_moe_arrs[0] = @splat(.{ .ctx = null });
                    prev_moe_n[0] = 0;
                    try savePrevMoeArrs(&prev_moe_arrs[0], &prev_moe_n[0], moe_out);
                } else if (async_unpack_mode == 2) {
                    std.debug.assert(prev_moe_len < prev_moe_arrs.len);
                    try savePrevMoeArrs(&prev_moe_arrs[prev_moe_len], &prev_moe_n[prev_moe_len], moe_out);
                    prev_moe_len += 1;
                }
            }

            const thcw0 = if (do_rl) monoNs() else 0;
            switch (moe_out) {
                .deferred_det5 => |d| {
                    if (next_no_ple) {
                        try hc.hcWriteOrDeferDet5(c, &h, d.det5, d.s_down, d.sg_logit, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                    } else {
                        const m_tot = batch * seq_len;
                        const hidden_i: c_int = @intCast(c.hidden_size);
                        const merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
                            d.det5.y_acc,
                            d.det5.ht_key,
                            d.det5.ht_val,
                            d.det5.ovf_bloom,
                            d.det5.ht_stat,
                            d.s_down,
                            d.sg_logit,
                            m_tot,
                            hidden_i,
                            .bfloat16,
                            s,
                        );
                        defer _ = mlx.mlx_array_free(merged_2d);
                        var merged_3d = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(merged_3d);
                        try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden_i }, 3, s));
                        const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, batch, seq_len, s);
                        cmm.freeArr(&h);
                        h = next_h;
                    }
                },
                .deferred => |d| {
                    if (next_no_ple) {
                        try hc.hcWriteOrDeferMoe(c, &h, d.routed_f32, d.s_down, d.sg_logit, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                    } else {
                        const m_tot = batch * seq_len;
                        const hidden_i: c_int = @intCast(c.hidden_size);
                        const merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(d.routed_f32, d.s_down, d.sg_logit, m_tot, hidden_i, .bfloat16, s);
                        defer _ = mlx.mlx_array_free(merged_2d);
                        var merged_3d = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(merged_3d);
                        try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ batch, seq_len, hidden_i }, 3, s));
                        const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, batch, seq_len, s);
                        cmm.freeArr(&h);
                        h = next_h;
                    }
                },
                .merged => |mlp_out| {
                    if (next_no_ple) {
                        try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, batch, seq_len, &m.layers[li + 1].hc_attn, &pending, s);
                    } else if (li + 1 < m.layers.len and
                        m.layers[li + 1].ple != null and
                        ple.pleGpuV2Enabled() and
                        batch == 1 and
                        seq_len >= 64 and
                        m.layers[li + 1].ple.?.joined_kv != null and
                        c.ple_conv_kernel >= 2 and
                        mlx.mlx_array_dtype(h) == .bfloat16 and
                        mlx.mlx_array_dtype(mlp_out) == .bfloat16 and
                        mlx.mlx_array_dtype(pre_m.inj) == .bfloat16)
                    {
                        std.debug.assert(pending == null);
                        var p_out = try cmm.cloneArr(mlp_out);
                        errdefer cmm.freeArr(&p_out);
                        const p_inj = try cmm.cloneArr(pre_m.inj);
                        pending = .{ .out = p_out, .inj = p_inj };
                    } else {
                        const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, batch, seq_len, s);
                        cmm.freeArr(&h);
                        h = next_h;
                    }
                },
            }
            if (do_rl) ns_hc += monoNs() - thcw0;
        }
        if (df2_post_cap_idx) |cap_idx| {
            const win_c: c_int = if (df2_active) @intCast(m.dflash2.?.config.sliding_window) else 0;
            if (df2AsyncPrefillEnabled() and seq_len > win_c) {
                const t_lo: c_int = seq_len - win_c;
                const h_w: c_int = hc_cnt * @as(c_int, @intCast(c.hidden_size));
                const no_flush = df2NoFlushEnabled() and (pending == null or !pending.?.hasDeferredMoe());
                if (!no_flush and pending != null) {
                    try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
                }
                var h_tail = mlx.mlx_array_new();
                defer cmm.freeArr(&h_tail);
                try mlx.check(mlx.mlx_slice(&h_tail, h, &[_]c_int{ 0, t_lo, 0 }, 3, &[_]c_int{ batch, seq_len, h_w }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                if (no_flush) {
                    if (pending) |pd| {
                        const osh = mlx.getShape(pd.out);
                        var out_tail = mlx.mlx_array_new();
                        errdefer cmm.freeArr(&out_tail);
                        try mlx.check(mlx.mlx_slice(&out_tail, pd.out, &[_]c_int{ 0, t_lo, 0 }, 3, &[_]c_int{ osh[0], seq_len, osh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

                        const ish = mlx.getShape(pd.inj);
                        var inj_tail = mlx.mlx_array_new();
                        errdefer cmm.freeArr(&inj_tail);
                        try mlx.check(mlx.mlx_slice(&inj_tail, pd.inj, &[_]c_int{ 0, t_lo, 0, 0 }, 4, &[_]c_int{ ish[0], seq_len, ish[2], ish[3] }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));

                        var tmp_pend: ?hc.HcPending = .{
                            .out = out_tail,
                            .inj = inj_tail,
                            .moe_shared = .{ .ctx = null },
                            .moe_sg = .{ .ctx = null },
                        };
                        out_tail = .{ .ctx = null };
                        inj_tail = .{ .ctx = null };
                        defer if (tmp_pend) |*tpd| tpd.deinit();

                        try hc.hcFlush(c, &h_tail, batch, win_c, &tmp_pend, s);
                    }
                }
                df2_caps[cap_idx] = try dflash2_mod.tapHidden(h_tail, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
            } else {
                if (pending != null) try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
                df2_caps[cap_idx] = try dflash2_mod.tapHidden(h, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
            }
        }

        const ple_kick = !do_rl and (ple_thr != null or ple_fast_handle != null) and li + 1 < m.layers.len and m.layers[li + 1].ple != null and pleAsyncKickEnabled();
        const async_unpack_m2 = async_unpack and async_unpack_mode == 2;
        if (has_eval or ple_kick or async_unpack_m2) {
            const tev0 = if (do_rl) monoNs() else 0;
            const do_sync_eval = (has_eval or ple_kick) and !asyncPrefillEnabled();
            if (pending) |pd| {
                var eval_buf: [9]Array = if (pd.hasDet5Pending())
                    .{ h, pd.inj, pd.moe_shared, pd.moe_sg, pd.det5_yacc, pd.det5_htk, pd.det5_htv, pd.det5_bloom, pd.det5_stat }
                else if (pd.moe_shared.ctx != null)
                    .{ h, pd.out, pd.inj, pd.moe_shared, pd.moe_sg, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } }
                else
                    .{ h, pd.out, pd.inj, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
                const eval_n: usize = if (pd.hasDet5Pending()) 9 else if (pd.moe_shared.ctx != null) 5 else 3;
                const ev = mlx.mlx_vector_array_new_data(&eval_buf, eval_n);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (do_sync_eval) {
                    try mlx.check(mlx.mlx_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_async_eval(ev));
                }
            } else {
                const ev = mlx.mlx_vector_array_new_value(h);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (do_sync_eval) {
                    try mlx.check(mlx.mlx_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_async_eval(ev));
                }
            }
            if (do_rl) ns_eval += monoNs() - tev0;
        }
        if (async_unpack_m2 and prev_moe_len > 0) {
            const keep = @min(async_sync_depth, @as(usize, 7));
            const is_final = li + 1 == m.layers.len;
            const sync_cnt: usize = if (is_final and prev_moe_len > keep - 1)
                prev_moe_len - (keep - 1)
            else if (((li + 1) % async_sync_depth == 0 or prev_moe_len >= 8) and prev_moe_len > keep)
                prev_moe_len - keep
            else
                0;
            if (sync_cnt > 0) {
                const ev_sync = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ev_sync);
                for (0..sync_cnt) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |pa| {
                        if (pa.ctx != null) _ = mlx.mlx_vector_array_append_value(ev_sync, pa);
                    }
                }
                if (mlx.mlx_vector_array_size(ev_sync) > 0) {
                    mlx.check(mlx.mlx_eval(ev_sync)) catch {};
                }
                for (0..sync_cnt) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[si] = 0;
                }
                const rem = prev_moe_len - sync_cnt;
                for (0..rem) |ri| {
                    prev_moe_arrs[ri] = prev_moe_arrs[ri + sync_cnt];
                    prev_moe_n[ri] = prev_moe_n[ri + sync_cnt];
                    prev_moe_arrs[ri + sync_cnt] = @splat(.{ .ctx = null });
                    prev_moe_n[ri + sync_cnt] = 0;
                }
                prev_moe_len = rem;
            }
        }
    }

    try hc.hcFlush(c, &h, batch, seq_len, &pending, s);
    if (use_kv_pool_solo) {
        m.trunk_kv_pool.finishPrefillSlot(kv_pool_row, offset + seq_len);
        try m.trunk_kv_pool.syncDeps();
    }
    if (mtp_slot) |ms| {
        ms.suffix_ring.pushSlice(resolved.host);
    }
    const df2_async = df2_active and df2AsyncPrefillEnabled();
    if (df2_active and !df2_async) {
        const dw = &m.dflash2.?;
        const n_caps = dw.targetLayers().len;
        const ds = try mtp_slot.?.ensureDflash2(m.allocator, dw);
        _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);
        try ds.appendContextWithFullLen(dw, df2_caps[0..n_caps], @intCast(offset), @intCast(seq_len));
        const ev_df = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev_df);
        ds.appendEvalArrays(ev_df);
        if (mlx.mlx_vector_array_size(ev_df) > 0) try mlx.check(mlx.mlx_eval(ev_df));
        if (offset + seq_len > 0) {
            mtp_slot.?.last_pos = @intCast(offset + seq_len - 1);
            mtp_slot.?.has_last_stream = true;
        }
    }
    var deferred_h: Array = .{ .ctx = null };
    defer cmm.freeArr(&deferred_h);
    const mtp_active = (!df2_active and m.mtp != null and mtp_slot != null and mtp_mod.configuredDraftDepth() > 0);
    const can_defer_mtp = mtp_active and mtpObserveAfterLmEnabled() and f.logits == .last_row and !f.want_hidden and seq_len > 1;
    if (mtp_active and !can_defer_mtp) {
        if (m.mtp) |*mw| {
            try mtp_mod.observeTrunk(m, mw, mtp_slot.?, h, resolved.arr, offset, seq_len);
        }
    }

    var mixer_seq: c_int = seq_len;
    if (f.logits == .last_row and !f.want_hidden and seq_len > 1) {
        var last_h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(last_h);
        try mlx.check(mlx.mlx_slice(&last_h, h, &[_]c_int{ 0, seq_len - 1, 0 }, 3, &[_]c_int{ batch, seq_len, hc_cnt * @as(c_int, @intCast(c.hidden_size)) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        if (can_defer_mtp) {
            deferred_h = h;
        } else {
            cmm.freeArr(&h);
        }
        h = last_h;
        mixer_seq = 1;
    }

    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, batch, mixer_seq, &pending, s);
    defer mix.deinit();
    const final_h = mix.mixed; // [1, mixer_seq, hidden]

    if (f.want_hidden) {
        out.hidden = .{ .ctx = (try cmm.cloneArr(final_h)).ctx };
    }
    errdefer if (f.want_hidden) {
        var h_free: Array = .{ .ctx = out.hidden.ctx };
        cmm.freeArr(&h_free);
        out.hidden = .{ .ctx = null };
    };
    if (f.logits == .none) {
        if (df2_async) {
            if (!do_rl and f.want_hidden and out.hidden.ctx != null) {
                var ev_hid = [_]Array{.{ .ctx = out.hidden.ctx }};
                const ev_vec = mlx.mlx_vector_array_new_data(&ev_hid, 1);
                defer _ = mlx.mlx_vector_array_free(ev_vec);
                try mlx.check(mlx.mlx_async_eval(ev_vec));
            }
            try appendDflash2Async(m, mtp_slot.?, &df2_caps, offset, seq_len);
        }
        if (do_rl) {
            const wall_ns = @max(1, monoNs() - t_fwd_start);
            const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
            const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
            const cpu_pct = 100.0 * cpu_ms / wall_ms;
            const sf: f64 = @floatFromInt(seq_len);
            const gflops = sf * 5.65;
            const bytes_mb = sf * 0.25 + 2400.0;
            const phase: []const u8 = if (seq_len == 1) "decode" else if (seq_len <= 16) "verify" else "prefill";
            kit.log.info("[qwen4-roofline] phase={s} S={d} wall_ms={d:.2} encode_ms={d:.2} cpu_pct={d:.1} tflops={d:.2} gbs={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm=0.00\n", .{
                phase,                                seq_len,                               wall_ms,                                @as(f64, @floatFromInt(ns_eval)) / 1e6, cpu_pct,                               gflops / wall_ms, bytes_mb / wall_ms,
                @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6, @as(f64, @floatFromInt(ns_moe)) / 1e6,  @as(f64, @floatFromInt(ns_ple)) / 1e6,
            });
        }
        logWideStatsIfEnabled(seq_len);
        return;
    }

    const head_in = if (f.logits == .last_row and mixer_seq > 1) blk: {
        var last = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(last);
        try mlx.check(mlx.mlx_slice(&last, final_h, &[_]c_int{ 0, mixer_seq - 1, 0 }, 3, &[_]c_int{ batch, mixer_seq, @intCast(c.hidden_size) }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        break :blk last;
    } else try cmm.cloneArr(final_h);
    defer _ = mlx.mlx_array_free(head_in);

    const tlm0 = if (do_rl) monoNs() else 0;
    const logits3 = try h8l.matmul(head_in, &m.lm_head, null, s);
    defer _ = mlx.mlx_array_free(logits3);

    const lsh = mlx.getShape(logits3);
    var logits2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits2);
    try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ lsh[0] * lsh[1], lsh[2] }, 2, s));
    if (do_rl) {
        syncArr(logits2);
        ns_lm = monoNs() - tlm0;
    }
    if (deferred_h.ctx != null) {
        if (!do_rl) {
            var ev_lm = [_]Array{logits2};
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_lm, 1);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_async_eval(ev_vec));
        }
        if (m.mtp) |*mw| {
            try mtp_mod.observeTrunk(m, mw, mtp_slot.?, deferred_h, resolved.arr, offset, seq_len);
        }
    }
    if (df2_async) {
        if (!do_rl) {
            var ev_lm = [_]Array{logits2};
            const ev_vec = mlx.mlx_vector_array_new_data(&ev_lm, 1);
            defer _ = mlx.mlx_vector_array_free(ev_vec);
            try mlx.check(mlx.mlx_async_eval(ev_vec));
        }
        try appendDflash2Async(m, mtp_slot.?, &df2_caps, offset, seq_len);
    }
    if (do_rl) {
        const wall_ns = @max(1, monoNs() - t_fwd_start);
        const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
        const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
        const cpu_pct = 100.0 * cpu_ms / wall_ms;
        const sf: f64 = @floatFromInt(seq_len);
        const gflops = sf * 5.65 + 1.017;
        const bytes_mb = if (seq_len > 16) (sf * 0.25 + 2915.0) else 2915.0;
        const phase: []const u8 = if (seq_len == 1) "decode" else if (seq_len <= 16) "verify" else "prefill";
        kit.log.info("[qwen4-roofline] phase={s} S={d} wall_ms={d:.2} encode_ms={d:.2} cpu_pct={d:.1} tflops={d:.2} gbs={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n", .{
            phase,                                seq_len,                               wall_ms,                                @as(f64, @floatFromInt(ns_eval)) / 1e6, cpu_pct,                               gflops / wall_ms,                     bytes_mb / wall_ms,
            @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6, @as(f64, @floatFromInt(ns_moe)) / 1e6,  @as(f64, @floatFromInt(ns_ple)) / 1e6, @as(f64, @floatFromInt(ns_lm)) / 1e6,
        });
    }
    logWideStatsIfEnabled(seq_len);
    out.logits = .{ .ctx = logits2.ctx };
}

/// Batched single-token decode forward over `B` concurrent slots (`f.mode == .batched_rows`, `f.rows == 1`).
pub fn forwardBatched(
    m: *load_mod.LoadedModel,
    slots: []*SlotState,
    mtp_slots: []?*mtp_mod.MtpSlotState,
    f: *const abi.Forward,
    out: *abi.ForwardOut,
) !void {
    const max_batch_slots: usize = mtp_mod.max_group_lanes;
    const b_cnt = f.positions.len;
    if (b_cnt == 0 or b_cnt > max_batch_slots or slots.len != b_cnt or mtp_slots.len != b_cnt) return error.InvalidBatchSize;
    if (f.rows != 1) return error.InvalidBatchRows;
    const tok_slice = f.tokens.slice();
    if (tok_slice.len != b_cnt) return error.InvalidTokenCount;
    const cache_ops = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len < b_cnt) return error.MissingCacheHandle;
    const caches = f.caches.slice()[0..b_cnt];

    const prev_ms_grp = cmm.setMultiStreamGroup(b_cnt >= 2);
    defer _ = cmm.setMultiStreamGroup(prev_ms_grp);

    const s = m.s;
    const c = m.config;
    const b_c: c_int = @intCast(b_cnt);
    wide_reserve.disarmIfBatchedDecode(b_c);
    const hc_cnt: c_int = @intCast(c.hc_count);
    const pos_slice = f.positions.slice();

    try gdn.ensureScratch(c, &m.gdn_scratch, s);

    const sids_opt: ?[]const u32 = if (f.slots.len >= b_cnt) f.slots.slice()[0..b_cnt] else null;
    var off_buf: [max_batch_slots]c_int = undefined;
    var ple_buf: [max_batch_slots]*ple.PleSlotState = undefined;
    var any_persist_bound = false;
    for (0..b_cnt) |bi| {
        off_buf[bi] = @intCast(pos_slice[bi]);
        if (off_buf[bi] == 0) {
            m.gdn_scratch.tombstoneW1Handle(caches[bi]);
            if (sids_opt) |sids| m.gdn_scratch.tombstoneW1Slot(sids[bi]);
            m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slots[bi]));
            slots[bi].reset();
            if (mtp_slots[bi]) |ms| {
                if (ms.dflash2_state) |*ds| {
                    m.df2_kv_pool.tombstoneSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds));
                }
                ms.reset();
            }
        } else {
            if (slots[bi].gdn_group_bound or slots[bi].ple_group_bound or slots[bi].kv_pool_bound) {
                any_persist_bound = true;
            }
            if (slots[bi].solo_gdn_lazy.active) {
                try mtp_mod.flushSoloLazyGdn(m, slots[bi], caches[bi], cache_ops, s);
            }
            if (mtp_slots[bi]) |ms| {
                if (ms.dflash2_state) |*ds| {
                    m.df2_kv_pool.tombstoneSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds));
                }
                ms.reset();
            }
        }
        // A plain batched forward after a deferred commit: evaluate what the commit left for the next verify.
        slots[bi].round_writes.flushNext();
        ple_buf[bi] = &slots[bi].ple_state;
    }
    if (any_persist_bound) {
        try mtp_mod.flushPersistentGroupsForModel(m, s);
        for (0..b_cnt) |bi| {
            if (slots[bi].gdn_group_bound or slots[bi].ple_group_bound or slots[bi].kv_pool_bound) {
                try mtp_mod.flushSlotFromPersistentGroup(m, slots[bi], caches[bi], cache_ops);
            }
        }
    }

    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;
    var ang_all_owned: Array = .{ .ctx = null };
    defer cmm.freeArr(&ang_all_owned);
    const ang_all_opt: ?Array = if (c.head_dim == 256 and eps_arr_opt != null) blk_ang: {
        const rope_dims: c_int = @intCast(c.rotaryDims());
        const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
        const none_freqs = mlx.mlx_array{ .ctx = null };
        if (b_cnt == 1) {
            ang_all_owned = try qk_norm_rope.ropeAngleRows(s, rope_dims, rope_base, none_freqs, off_buf[0], 1, m.allocator, 1.0, 1.0);
        } else {
            var ones_lens: [max_batch_slots]c_int = @splat(1);
            if (try mtp_mod.ropeAngleRowsBatchDynamic(s, rope_dims, c.rope_theta, off_buf[0..b_cnt], ones_lens[0..b_cnt], b_c, m.allocator)) |ang_bat| {
                ang_all_owned = ang_bat;
            } else {
                var ang_slots: [max_batch_slots]Array = @splat(.{ .ctx = null });
                defer for (ang_slots[0..b_cnt]) |ang| {
                    if (ang.ctx != null) _ = mlx.mlx_array_free(ang);
                };
                for (0..b_cnt) |bi| {
                    ang_slots[bi] = try qk_norm_rope.ropeAngleRows(s, rope_dims, rope_base, none_freqs, off_buf[bi], 1, m.allocator, 1.0, 1.0);
                }
                const ang_vec = mlx.mlx_vector_array_new_data(&ang_slots, b_cnt);
                defer _ = mlx.mlx_vector_array_free(ang_vec);
                ang_all_owned = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_concatenate_axis(&ang_all_owned, ang_vec, 0, s));
            }
        }
        break :blk_ang ang_all_owned;
    } else null;
    const ids_arr = mlx.mlx_array_new_data(tok_slice.ptr, &[_]c_int{ 1, b_c }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids_arr);

    var h = blk: {
        var flat_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_ids);
        try mlx.check(mlx.mlx_reshape(&flat_ids, ids_arr, &[_]c_int{b_c}, 1, s));
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, flat_ids, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, b_c, @intCast(c.hidden_size) }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk tiled;
    };
    defer cmm.freeArr(&h);

    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const ev_every = batchEvalEvery();
    const do_rl = rooflineEnabled();
    const t_fwd_start: i64 = if (do_rl) monoNs() else 0;
    const ru_fwd_start: std.posix.rusage = if (do_rl) std.posix.getrusage(0) else undefined;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;
    var qsa_buf: [max_batch_slots]*attn.QsaSlotLayer = undefined;

    var qi: u32 = 0;

    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);
        if (l.ple) |*pw| {
            const tp0 = if (do_rl) monoNs() else 0;
            try hc.hcFlush(c, &h, 1, b_c, &pending, s);
            const next_h = try ple.forwardBatched(m.allocator, c, &m.ple_hash, &m.ple_table, pw, ple_buf[0..b_cnt], h, tok_slice, m.ones_hidden, s);
            if (do_rl) {
                syncArr(next_h);
                ns_ple += monoNs() - tp0;
            }
            cmm.freeArr(&h);
            h = next_h;
        }

        const thc_a0 = if (do_rl) monoNs() else 0;
        var pre_a = try hc.hcReadPending(c, &h, &l.hc_attn, m.ones_hidden, 1, b_c, &pending, s);
        defer pre_a.deinit();
        if (do_rl) {
            syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
            ns_hc += monoNs() - thc_a0;
        }
        const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;

        const tat0 = if (do_rl) monoNs() else 0;
        const attn_out = switch (l.attn) {
            .linear => |*gw| blk_gd: {
                const go = try gdn.forwardBatchedDecodePersist(c, gw, &m.gdn_scratch, pre_a.mixed, a_rot_opt, cache_ops, caches, sids_opt, layer_u32, s);
                if (do_rl) {
                    syncArr(go);
                    ns_gdn += monoNs() - tat0;
                }
                break :blk_gd go;
            },
            .full => |*aw| blk_full: {
                for (0..b_cnt) |bi| qsa_buf[bi] = &slots[bi].qsa_layers[li];
                const ao = try attn.forwardBatchedDecodeWithPrecomputed(m.allocator, c, aw, qsa_buf[0..b_cnt], pre_a.mixed, a_rot_opt, cache_ops, caches, attn.kvCacheLayerIdx(c, qi, li), off_buf[0..b_cnt], eps_arr_opt, ang_all_opt, s);
                if (do_rl) {
                    syncArr(ao);
                    ns_attn += monoNs() - tat0;
                }
                qi += 1;
                break :blk_full ao;
            },
        };
        defer _ = mlx.mlx_array_free(attn_out);
        if (compileDecodeEnabled() and pre_a.inj.ctx != null and canCompileRegionA(m, li, h, attn_out, pre_a.inj, b_c)) {
            const tmoe0 = if (do_rl) monoNs() else 0;
            var reg_a = try runRegionA(m, li, h, attn_out, pre_a.inj, b_c);
            defer reg_a.deinit();
            cmm.freeArr(&h);
            h = reg_a.h_next;
            reg_a.h_next = .{ .ctx = null };
            if (do_rl) {
                syncArr(reg_a.mlp_out);
                ns_moe += monoNs() - tmoe0;
            }
            const thcw0 = if (do_rl) monoNs() else 0;
            if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
                try hc.hcWriteOrDefer(c, &h, reg_a.mlp_out, reg_a.pre_m_inj, 1, b_c, &m.layers[li + 1].hc_attn, &pending, s);
            } else {
                const next_h = try hc.hcWrite(c, h, reg_a.mlp_out, reg_a.pre_m_inj, 1, b_c, s);
                cmm.freeArr(&h);
                h = next_h;
            }
            if (do_rl) ns_hc += monoNs() - thcw0;
        } else {
            try hc.hcWriteOrDefer(c, &h, attn_out, pre_a.inj, 1, b_c, &l.hc_mlp, &pending, s);

            const thc_m0 = if (do_rl) monoNs() else 0;
            var pre_m = try hc.hcReadPending(c, &h, &l.hc_mlp, m.ones_hidden, 1, b_c, &pending, s);
            defer pre_m.deinit();
            if (do_rl) {
                syncArr(if (pre_m.mixed.ctx != null) pre_m.mixed else pre_m.mixed_q);
                ns_hc += monoNs() - thc_m0;
            }
            const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
            const tmoe0 = if (do_rl) monoNs() else 0;
            const mlp_out = try h8m.forwardLayerWithRot(c, &l.moe, pre_m.mixed, m_rot_opt, @intCast(li), s);
            defer _ = mlx.mlx_array_free(mlp_out);
            if (do_rl) {
                syncArr(mlp_out);
                ns_moe += monoNs() - tmoe0;
            }

            const thcw0 = if (do_rl) monoNs() else 0;
            if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
                try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, 1, b_c, &m.layers[li + 1].hc_attn, &pending, s);
            } else {
                const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, 1, b_c, s);
                cmm.freeArr(&h);
                h = next_h;
            }
            if (do_rl) ns_hc += monoNs() - thcw0;
        }

        if (ev_every > 0 and li + 1 < m.layers.len and (li + 1) % ev_every == 0) {
            if (pending) |pd| {
                const eval_arr = [_]Array{ h, pd.out, pd.inj };
                const ev = mlx.mlx_vector_array_new_data(&eval_arr, eval_arr.len);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_async_eval(ev));
            } else {
                const ev = mlx.mlx_vector_array_new_value(h);
                defer _ = mlx.mlx_vector_array_free(ev);
                try mlx.check(mlx.mlx_async_eval(ev));
            }
        }
    }

    try hc.hcFlush(c, &h, 1, b_c, &pending, s);
    var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, 1, b_c, &pending, s);
    defer mix.deinit();
    const final_h = mix.mixed; // [1, B, hidden]

    if (f.want_hidden) {
        var hid_out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(hid_out);
        try mlx.check(mlx.mlx_reshape(&hid_out, final_h, &[_]c_int{ b_c, 1, @intCast(c.hidden_size) }, 3, s));
        out.hidden = .{ .ctx = hid_out.ctx };
    }
    errdefer if (f.want_hidden) {
        var h_free: Array = .{ .ctx = out.hidden.ctx };
        cmm.freeArr(&h_free);
        out.hidden = .{ .ctx = null };
    };
    if (f.logits == .none) return;

    const tlm0 = if (do_rl) monoNs() else 0;
    const logits3 = try h8l.matmul(final_h, &m.lm_head, null, s);
    defer _ = mlx.mlx_array_free(logits3);
    const lsh = mlx.getShape(logits3);
    var logits2 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits2);
    try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ lsh[1], lsh[2] }, 2, s));
    if (do_rl) {
        syncArr(logits2);
        ns_lm = monoNs() - tlm0;
        const seen = g_decode_batch_rl_cnt[b_cnt].fetchAdd(1, .monotonic);
        if (seen < 5) {
            const wall_ns = @max(1, monoNs() - t_fwd_start);
            const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
            const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
            const cpu_pct = 100.0 * cpu_ms / wall_ms;
            kit.log.info(
                "[qwen4-roofline] phase=decode_batch B={d} wall_ms={d:.2} cpu_pct={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n",
                .{
                    b_cnt,                                wall_ms,                               cpu_pct,
                    @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6,
                    @as(f64, @floatFromInt(ns_moe)) / 1e6, @as(f64, @floatFromInt(ns_ple)) / 1e6, @as(f64, @floatFromInt(ns_lm)) / 1e6,
                },
            );
        }
    }
    out.logits = .{ .ctx = logits2.ctx };
}

/// Batched prefill forward over `n` concurrent slots (`ModelTable.forward_group`, `Caps.batches_prefill`).
/// Packs all `n` prompts end-to-end into `[1, total_tokens, ...]` so embedding, HC, QKV/GDN projections,
/// output projections, MoE (40L), and final mixer + LM head run once across the whole group while each slot
/// runs its own PLE / GDN recurrence / QSA+SDPA core against its own state & KV cache.
pub fn forwardPrefillGroup(
    m: *load_mod.LoadedModel,
    slots: []const *SlotState,
    mtp_slots: []const ?*mtp_mod.MtpSlotState,
    fs: []const abi.Forward,
    outs: []abi.ForwardOut,
) !void {
    const n = fs.len;
    if (n == 0 or n > mtp_mod.max_group_lanes or slots.len != n or mtp_slots.len != n or outs.len != n) {
        return error.InvalidBatchSize;
    }
    const cache_ops = fs[0].cache_ops orelse return error.MissingCacheOps;
    const s = m.s;
    const c = m.config;
    const alloc = m.allocator;

    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden_i: c_int = @intCast(c.hidden_size);
    const hc_w: c_int = hc_cnt * hidden_i;
    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = hk * dk * 2 + value_dim;
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const st3 = [_]c_int{ 1, 1, 1 };
    const st2 = [_]c_int{ 1, 1 };

    try gdn.ensureScratch(c, &m.gdn_scratch, s);

    // Heap-allocate per-slot metadata so stack stays tiny even at n = 256.
    const caches = try alloc.alloc(abi.Handle, n);
    defer alloc.free(caches);
    const slot_ids = try alloc.alloc(u32, n);
    defer alloc.free(slot_ids);
    const offsets = try alloc.alloc(c_int, n);
    defer alloc.free(offsets);
    const seqs = try alloc.alloc(c_int, n);
    defer alloc.free(seqs);
    const starts = try alloc.alloc(c_int, n);
    defer alloc.free(starts);
    const last_idx = try alloc.alloc(i32, n);
    defer alloc.free(last_idx);

    const ids_arrs = try alloc.alloc(Array, n);
    @memset(ids_arrs, .{ .ctx = null });
    defer {
        for (ids_arrs) |*ia| cmm.freeArr(ia);
        alloc.free(ids_arrs);
    }
    const host_ids = try alloc.alloc([]u32, n);
    @memset(host_ids, &.{});
    defer {
        for (host_ids) |hi| {
            if (hi.len > 0) alloc.free(hi);
        }
        alloc.free(host_ids);
    }
    const angles_per_slot = try alloc.alloc(?Array, n);
    @memset(angles_per_slot, null);
    defer {
        for (angles_per_slot) |ang_opt| {
            if (ang_opt) |ang| _ = mlx.mlx_array_free(ang);
        }
        alloc.free(angles_per_slot);
    }
    const parts = try alloc.alloc(Array, n);
    @memset(parts, .{ .ctx = null });
    var parts_made: usize = 0;
    defer {
        for (parts[0..parts_made]) |*pa| cmm.freeArr(pa);
        alloc.free(parts);
    }

    var total_tokens: c_int = 0;
    var any_persist_bound = false;
    var df2_any = false;
    var mtp_any = false;
    var host_ev: u32 = fs[0].eval_every;
    for (0..n) |k| {
        if (fs[k].caches.len == 0) return error.MissingCacheHandle;
        if (fs[k].rows == 0) return error.InvalidTokenCount;
        caches[k] = fs[k].caches.slice()[0];
        offsets[k] = if (fs[k].positions.len > 0) @intCast(fs[k].positions.slice()[0]) else 0;
        slot_ids[k] = if (fs[k].slots.len > 0) fs[k].slots.slice()[0] else gdn.w1_no_slot_id;
        seqs[k] = @intCast(fs[k].rows);
        starts[k] = total_tokens;
        total_tokens += seqs[k];
        last_idx[k] = starts[k] + seqs[k] - 1;
        if (fs[k].eval_every > 0 and (host_ev == 0 or fs[k].eval_every < host_ev)) {
            host_ev = fs[k].eval_every;
        }
        if (offsets[k] == 0) {
            m.gdn_scratch.tombstoneW1Handle(caches[k]);
            if (slot_ids[k] != gdn.w1_no_slot_id) m.gdn_scratch.tombstoneW1Slot(slot_ids[k]);
            m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slots[k]));
            slots[k].reset();
            if (mtp_slots[k]) |ms| {
                if (ms.dflash2_state) |*ds| {
                    m.df2_kv_pool.tombstoneSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds));
                }
                ms.reset();
            }
        } else {
            if (slots[k].gdn_group_bound or slots[k].ple_group_bound or slots[k].kv_pool_bound) {
                any_persist_bound = true;
            }
            if (slots[k].solo_gdn_lazy.active) {
                try mtp_mod.flushSoloLazyGdn(m, slots[k], caches[k], cache_ops, s);
            }
            if (mtp_slots[k]) |ms| {
                if (ms.open_verify) |*prev| {
                    prev.deinit();
                    ms.open_verify = null;
                }
                draft_overlap.drop(&ms.pre_draft);
            }
        }
        slots[k].round_writes.flushNext();
        try m.gdn_scratch.flushW1Slot(cache_ops, caches[k], slot_ids[k], s);
        const resolved = try resolveIds(alloc, &fs[k], s);
        ids_arrs[k] = resolved.arr;
        host_ids[k] = resolved.host;
        if (mtp_slots[k] != null) {
            if (m.dflash2 != null) df2_any = true else if (m.mtp != null and mtp_mod.configuredDraftDepth() > 0) mtp_any = true;
        }
    }

    const fast_grp = fastPrefillGroupEnabled();
    const use_ms_grp_prefill = fast_grp and n >= 2 and total_tokens <= 512;
    const prev_ms_grp = if (use_ms_grp_prefill) cmm.setMultiStreamGroup(true) else cmm.inMultiStreamGroup();
    defer if (use_ms_grp_prefill) {
        _ = cmm.setMultiStreamGroup(prev_ms_grp);
    };

    var uniform_seq: c_int = seqs[0];
    var all_zero_offset = true;
    var all_tail_dense = true;
    const qsa_budget_lim_pf: c_int = @intCast(c.indexer_budget + c.indexer_compress_ratio - 1);
    const qsa_ratio_pf: c_int = @intCast(c.indexer_compress_ratio);
    for (0..n) |k| {
        if (seqs[k] != uniform_seq) uniform_seq = 0;
        if (offsets[k] != 0) all_zero_offset = false;
        if (offsets[k] < 0 or offsets[k] + seqs[k] > qsa_budget_lim_pf or
            (qsa_ratio_pf > 0 and @divTrunc(offsets[k], qsa_ratio_pf) > 512))
        {
            all_tail_dense = false;
        }
    }

    var kv_pool_full_idxs: [attn.TrunkGroupKvPool.max_pool_layers]usize = @splat(0);
    var n_full_pool: usize = 0;
    var all_full_joined_tail = true;
    for (m.layers, 0..) |*ly_p, li_p| {
        if (ly_p.attn == .full) {
            if (n_full_pool < attn.TrunkGroupKvPool.max_pool_layers) {
                kv_pool_full_idxs[n_full_pool] = li_p;
            }
            n_full_pool += 1;
            if (ly_p.attn.full.joined_qkvi == null or
                ly_p.attn.full.idx_k_norm.ctx == null or
                ly_p.attn.full.q_norm.ctx == null or
                ly_p.attn.full.k_norm.ctx == null)
            {
                all_full_joined_tail = false;
            }
        }
    }
    const rd_pf: c_int = @intCast(c.rotaryDims());
    const n_idx_pf: c_int = @intCast(c.indexer_n_heads);
    const idx_hd_pf: c_int = @intCast(c.indexer_head_dim);
    const h_count_pf: c_int = @intCast(c.num_attention_heads);
    const kv_h_pf: c_int = @intCast(c.num_key_value_heads);
    const gqa_ok_pf = kv_h_pf > 0 and @rem(h_count_pf, kv_h_pf) == 0 and @divExact(h_count_pf, kv_h_pf) <= 32;
    const can_batched_tail_attn_pre = fast_grp and
        uniform_seq == 1 and
        all_tail_dense and
        all_full_joined_tail and
        gqa_ok_pf and
        n >= 2 and
        n <= attn.TrunkGroupKvPool.max_pool_cap and
        n_idx_pf > 0 and
        idx_hd_pf == 128 and
        (rd_pf == 32 or rd_pf == 64 or rd_pf == 128 or rd_pf == 256);

    var use_kv_pool_prefill: bool = false;
    var kv_pool_rows: [mtp_mod.max_group_lanes]usize = @splat(0);
    var kv_pool_synced_on_enter: bool = false;
    {
        const kv_pool_cap_cfg: c_int = attn.groupKvPoolMaxCap();
        const ratio_p: c_int = @intCast(c.indexer_compress_ratio);
        const idx_hd_p: c_int = @intCast(c.indexer_head_dim);
        const rd_p: c_int = @intCast(c.rotaryDims());
        var want_pool_pf = attn.groupKvPoolActiveFor(c) and
            n >= 2 and
            n <= attn.TrunkGroupKvPool.max_pool_cap and
            n_full_pool > 0 and
            n_full_pool <= attn.TrunkGroupKvPool.max_pool_layers and
            mlx.streamIsGpu(s) and
            mlx.mlx_array_dtype(m.embed_w) == .bfloat16 and
            ratio_p == 4 and
            idx_hd_p == 128 and
            hd == 256 and
            (rd_p == 64 or rd_p == 0);
        var need_new_rows: usize = 0;
        if (want_pool_pf) {
            const li0 = kv_pool_full_idxs[0];
            for (0..n) |k| {
                if (slots[k].gdn_group_bound or slots[k].ple_group_bound) {
                    want_pool_pf = false;
                    break;
                }
                if (offsets[k] < 0 or offsets[k] + seqs[k] > kv_pool_cap_cfg) {
                    want_pool_pf = false;
                    break;
                }
                for (0..n_full_pool) |qi_chk| {
                    if (cache_ops.len(caches[k], attn.kvCacheLayerIdx(c, @intCast(qi_chk), kv_pool_full_idxs[qi_chk])) != 0) {
                        want_pool_pf = false;
                        break;
                    }
                }
                if (!want_pool_pf) break;
                if (offsets[k] == 0) {
                    need_new_rows += 1;
                } else {
                    if (!slots[k].kv_pool_bound) {
                        want_pool_pf = false;
                        break;
                    }
                    const row_opt = m.trunk_kv_pool.findSlot(attn.TrunkGroupKvPool.slotKey(slots[k]));
                    if (row_opt == null) {
                        want_pool_pf = false;
                        break;
                    }
                    const ent = &m.trunk_kv_pool.slots[row_opt.?];
                    if (ent.slot_epoch != slots[k].kv_pool_epoch or
                        ent.base_cache_len != 0 or
                        !ent.qsa_host_synced or
                        ent.kv_len != offsets[k] or
                        slots[k].qsa_layers[li0].hist_len != offsets[k])
                    {
                        want_pool_pf = false;
                        break;
                    }
                    const exp_nb_g = @divTrunc(offsets[k], 4);
                    const exp_rem_g = @rem(offsets[k], 4);
                    for (0..n_full_pool) |qi_g| {
                        const ql_g = &slots[k].qsa_layers[kv_pool_full_idxs[qi_g]];
                        const tail_len_g: c_int = if (ql_g.raw_tail.ctx != null) mlx.getShape(ql_g.raw_tail)[1] else 0;
                        if (ql_g.hist_len != offsets[k] or ql_g.pending_k_len != 0 or ql_g.pooledCount() != exp_nb_g or tail_len_g != exp_rem_g) {
                            want_pool_pf = false;
                            break;
                        }
                    }
                    if (!want_pool_pf) break;
                }
            }
        }
        if (want_pool_pf and m.trunk_kv_pool.active_count + need_new_rows > attn.TrunkGroupKvPool.max_pool_cap) {
            want_pool_pf = false;
        }
        if (want_pool_pf) {
            const need_cap = @max(n, m.trunk_kv_pool.active_count + need_new_rows);
            if (m.trunk_kv_pool.ensureCapacity(
                n_full_pool,
                kv_pool_full_idxs[0..n_full_pool],
                need_cap,
                kv_h,
                kv_pool_cap_cfg,
                s,
            )) |_| {
                const skip_enter_sync = fast_grp and attn.kvPoolAsyncDepsEnabled() and (all_zero_offset or can_batched_tail_attn_pre);
                if (!skip_enter_sync) {
                    try m.trunk_kv_pool.syncDeps();
                    kv_pool_synced_on_enter = true;
                }
                var bound_n: usize = 0;
                var all_ok = true;
                for (0..n) |k| {
                    if (m.trunk_kv_pool.bindSlotForPrefill(
                        attn.TrunkGroupKvPool.slotKey(slots[k]),
                        &slots[k].kv_pool_bound,
                        &slots[k].kv_pool_epoch,
                        slots[k].qsa_layers,
                        offsets[k],
                        s,
                    )) |row_idx| {
                        kv_pool_rows[k] = row_idx;
                        bound_n = k + 1;
                    } else |_| {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    use_kv_pool_prefill = true;
                } else {
                    for (0..bound_n) |k_u| {
                        if (offsets[k_u] == 0) {
                            m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slots[k_u]));
                            slots[k_u].kv_pool_bound = false;
                        }
                    }
                }
            } else |_| {}
        }
    }
    errdefer if (use_kv_pool_prefill) {
        m.trunk_kv_pool.syncDeps() catch {};
        for (0..n) |k_err| {
            m.trunk_kv_pool.tombstoneSlot(attn.TrunkGroupKvPool.slotKey(slots[k_err]));
            slots[k_err].kv_pool_bound = false;
            slots[k_err].kv_pool_epoch +%= 1;
        }
    };

    var kv_rows_distinct = use_kv_pool_prefill;
    if (kv_rows_distinct) {
        outer_dup: for (0..n) |k_d| {
            for (0..k_d) |j_d| {
                if (kv_pool_rows[k_d] == kv_pool_rows[j_d]) {
                    kv_rows_distinct = false;
                    break :outer_dup;
                }
            }
        }
    }

    var tail_angles_all: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_angles_all);
    var tail_sr_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_sr_arr);
    var tail_hl_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_hl_arr);
    var tail_src_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_src_arr);
    var tail_len_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_len_arr);
    var tail_ot_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_ot_arr);
    var tail_db_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&tail_db_arr);
    var tail_lanes_buf: [mtp_mod.max_group_lanes]tnx.qsa.QsaPooledTreeLane = undefined;
    var use_batched_tail_attn = false;
    if (use_kv_pool_prefill and kv_rows_distinct and can_batched_tail_attn_pre) {
        const n_c_tail: c_int = @intCast(n);
        if (try mtp_mod.ropeAngleRowsBatchDynamic(s, rd_pf, c.rope_theta, offsets[0..n], seqs[0..n], n_c_tail, alloc)) |ang_bat| {
            tail_angles_all = ang_bat;
            var sr_h: [mtp_mod.max_group_lanes]i32 = undefined;
            var hl_h: [mtp_mod.max_group_lanes]i32 = undefined;
            var src_h: [mtp_mod.max_group_lanes]i32 = undefined;
            var len_h: [mtp_mod.max_group_lanes]i32 = undefined;
            var ot_h: [mtp_mod.max_group_lanes]i32 = undefined;
            var db_h: [mtp_mod.max_group_lanes]i32 = undefined;
            for (0..n) |k| {
                sr_h[k] = @intCast(kv_pool_rows[k]);
                hl_h[k] = @intCast(offsets[k]);
                src_h[k] = @intCast(k);
                len_h[k] = 1;
                ot_h[k] = @intCast(@rem(offsets[k], 4));
                db_h[k] = @intCast(@divTrunc(offsets[k], 4));
                tail_lanes_buf[k] = .{
                    .row_off = @intCast(k),
                    .q_len = 1,
                    .p0 = offsets[k],
                    .kb = 0,
                    .nb_blk_limit = 0,
                    .tree_mode = false,
                };
            }
            tail_sr_arr = mlx.mlx_array_new_data(&sr_h, &[_]c_int{n_c_tail}, 1, .int32);
            tail_hl_arr = mlx.mlx_array_new_data(&hl_h, &[_]c_int{n_c_tail}, 1, .int32);
            tail_src_arr = mlx.mlx_array_new_data(&src_h, &[_]c_int{n_c_tail}, 1, .int32);
            tail_len_arr = mlx.mlx_array_new_data(&len_h, &[_]c_int{n_c_tail}, 1, .int32);
            tail_ot_arr = mlx.mlx_array_new_data(&ot_h, &[_]c_int{n_c_tail}, 1, .int32);
            tail_db_arr = mlx.mlx_array_new_data(&db_h, &[_]c_int{n_c_tail}, 1, .int32);
            use_batched_tail_attn = true;
        }
    }
    if (use_kv_pool_prefill and !kv_pool_synced_on_enter and !all_zero_offset and !use_batched_tail_attn) {
        try m.trunk_kv_pool.syncDeps();
        kv_pool_synced_on_enter = true;
    }

    if (!use_kv_pool_prefill and any_persist_bound) {
        for (0..n) |k| {
            if (slots[k].gdn_group_bound or slots[k].ple_group_bound or slots[k].kv_pool_bound) {
                try mtp_mod.flushSlotFromPersistentGroup(m, slots[k], caches[k], cache_ops);
            }
        }
    }

    if (!use_batched_tail_attn) {
        for (0..n) |k| {
            if (c.head_dim == 256 and seqs[k] >= 1 and seqs[k] <= 32) {
                angles_per_slot[k] = try qk_norm_rope.ropeAngleRows(
                    s,
                    @intCast(c.rotaryDims()),
                    .{ .value = c.rope_theta, .has_value = true },
                    .{ .ctx = null },
                    offsets[k],
                    seqs[k],
                    alloc,
                    1.0,
                    1.0,
                );
            }
        }
    }

    var caches_distinct = true;
    if (fast_grp and n >= 2) {
        outer_cd: for (0..n) |ci_d| {
            for (ci_d + 1..n) |cj_d| {
                if (caches[ci_d] == caches[cj_d]) {
                    caches_distinct = false;
                    break :outer_cd;
                }
            }
        }
    }
    var gdn_zero_ssm_bat: Array = .{ .ctx = null };
    defer cmm.freeArr(&gdn_zero_ssm_bat);
    const wy_seq_ok_uniform = gdn.gdnChunkWyEnabled() and uniform_seq > 1 and
        (if (gdn.gdnWyTailEnabled()) uniform_seq >= 64 else (uniform_seq >= 128 and @rem(uniform_seq, 64) == 0));
    const gdn_geom_ok = dk == 128 and dv == 128 and c.linear_conv_kernel_dim == 4 and mlx.streamIsGpu(s);
    const use_batched_gdn_s1 = fast_grp and caches_distinct and uniform_seq == 1 and n >= 2 and n <= gdn.max_bat_cache_batch and gdn_geom_ok;
    const use_batched_gdn_seq = fast_grp and caches_distinct and uniform_seq > 1 and !wy_seq_ok_uniform and n >= 2 and n <= 128 and total_tokens <= 16384 and gdn_geom_ok;
    const use_parallel_pool_writes = fast_grp and use_kv_pool_prefill and kv_rows_distinct and !use_batched_tail_attn;
    if (fast_grp and !g_fast_prefill_group_logged.swap(true, .monotonic)) {
        kit.log.info("[qwen4_hint8] engaged Wave 30B fastPrefillGroup (n={d}, S_tot={d}, uniform_seq={d}, ms_grp={any}, bat_gdn_s1={any}, bat_gdn_seq={any}, bat_tail_attn={any}, par_pool={any})\n", .{
            n, total_tokens, uniform_seq, use_ms_grp_prefill, use_batched_gdn_s1, use_batched_gdn_seq, use_batched_tail_attn, use_parallel_pool_writes,
        });
    }

    const eps_arr_opt: ?Array = if (m.gdn_scratch.eps_arr.ctx != null) m.gdn_scratch.eps_arr else null;
    wide_reserve.armIfLazyForPrefill(total_tokens);
    wide_reserve.disarmIfBatchedDecode(1);

    // Single embedding + hc tile over all `total_tokens` laid end to end: [1, total_tokens, hc * hidden].
    var h = blk_emb: {
        const all_host_ids = try alloc.alloc(u32, @intCast(total_tokens));
        defer alloc.free(all_host_ids);
        var dst_pos: usize = 0;
        for (0..n) |k| {
            @memcpy(all_host_ids[dst_pos .. dst_pos + host_ids[k].len], host_ids[k]);
            dst_pos += host_ids[k].len;
        }
        const flat_ids = mlx.mlx_array_new_data(all_host_ids.ptr, &[_]c_int{total_tokens}, 1, .uint32);
        defer _ = mlx.mlx_array_free(flat_ids);
        var emb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb);
        try mlx.check(mlx.mlx_take_axis(&emb, m.embed_w, flat_ids, 0, s));
        var emb3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(emb3);
        try mlx.check(mlx.mlx_reshape(&emb3, emb, &[_]c_int{ 1, total_tokens, hidden_i }, 3, s));
        var tiled = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(tiled);
        try mlx.check(mlx.mlx_tile(&tiled, emb3, &[_]c_int{ 1, 1, hc_cnt }, 3, s));
        break :blk_emb tiled;
    };
    defer cmm.freeArr(&h);

    var pending: ?hc.HcPending = null;
    defer if (pending) |*pd| pd.deinit();

    const do_rl = rooflineEnabled();
    const t_fwd_start: i64 = if (do_rl) monoNs() else 0;
    const ru_fwd_start: std.posix.rusage = if (do_rl) std.posix.getrusage(0) else undefined;
    var ns_ple: i64 = 0;
    var ns_hc: i64 = 0;
    var ns_gdn: i64 = 0;
    var ns_attn: i64 = 0;
    var ns_moe: i64 = 0;
    var ns_lm: i64 = 0;
    var ns_eval: i64 = 0;

    var df2_caps_all: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
    defer for (&df2_caps_all) |*ca| cmm.freeArr(ca);
    const df2_tap_mode = if (df2_any) dflash2_mod.tapMode() else .mean;

    var prev_moe_arrs: [8][7]Array = @splat(@splat(.{ .ctx = null }));
    defer for (&prev_moe_arrs) |*slot_arrs| {
        for (slot_arrs) |*pa| cmm.freeArr(pa);
    };
    var prev_moe_n: [8]usize = @splat(0);
    var prev_moe_len: usize = 0;
    const async_unpack_mode = h8m.h4lAsyncUnpackMode();
    const async_sync_depth = h8m.h4lAsyncSyncDepth();
    const fast_gather = ple.pleFastGatherEnabled();
    const eff_ev = prefillEvalEvery(host_ev);

    var qi: u32 = 0;
    for (m.layers, 0..) |*l, li| {
        const layer_u32: u32 = @intCast(li);

        if (l.ple) |*pw| {
            if (pending != null) {
                try hc.hcFlush(c, &h, 1, total_tokens, &pending, s);
            }
            const tp0 = if (do_rl) monoNs() else 0;
            for (0..n) |k| {
                var h_k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h_k);
                try mlx.check(mlx.mlx_slice(&h_k, h, &[_]c_int{ 0, starts[k], 0 }, 3, &[_]c_int{ 1, starts[k] + seqs[k], hc_w }, 3, &st3, 3, s));
                const host_u16 = try ple.gatherEmbeddingHostTimed(alloc, &m.ple_hash, &m.ple_table, &slots[k].ple_state, host_ids[k], fast_gather, null);
                defer alloc.free(host_u16);
                parts[k] = try ple.forwardWithHostEmb(c, &m.ple_hash, &m.ple_table, pw, &slots[k].ple_state, h_k, host_u16, m.ones_hidden, 1, seqs[k], s);
                parts_made = k + 1;
            }
            const pvec = mlx.mlx_vector_array_new_data(parts.ptr, n);
            defer _ = mlx.mlx_vector_array_free(pvec);
            var next_h = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(next_h);
            try mlx.check(mlx.mlx_concatenate_axis(&next_h, pvec, 1, s));
            for (parts[0..parts_made]) |*pa| cmm.freeArr(pa);
            parts_made = 0;
            if (do_rl) {
                syncArr(next_h);
                ns_ple += monoNs() - tp0;
            }
            cmm.freeArr(&h);
            h = next_h;
        }

        const async_unpack = h8m.unpackLayerEnabled(async_unpack_mode, l.attn == .full) and
            h8m.canAsyncUnpackHint4l(c, &l.moe, 1, total_tokens, s);
        var pre_gu_i8: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_gu_i8);
        var pre_split2: h8m.PreUnpackSplit2 = .{};
        defer pre_split2.deinit();

        const thc_a0 = if (do_rl) monoNs() else 0;
        const is_df2_attn_tap = df2_any and df2_tap_mode == .attn_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        var attn_out: Array = .{ .ctx = null };
        defer cmm.freeArr(&attn_out);
        var pre_a_inj: Array = .{ .ctx = null };
        defer cmm.freeArr(&pre_a_inj);

        switch (l.attn) {
            .linear => |*gw| {
                var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_attn, m.ones_hidden, 1, total_tokens, &pending, true, false, s);
                defer pre_a.deinit();
                if (is_df2_attn_tap) {
                    if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                        df2_caps_all[cap_idx] = try cmm.cloneArr(pre_a.mixed);
                    }
                }
                if (do_rl) {
                    syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
                    ns_hc += monoNs() - thc_a0;
                }
                if (async_unpack) {
                    const dep = if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q;
                    try kickPreUnpackForLayer(c, &l.moe.routed.hint4l, dep, async_unpack_mode, &pre_gu_i8, &pre_split2);
                }
                const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
                const a_q_opt: ?Array = if (pre_a.mixed_q.ctx != null) pre_a.mixed_q else null;
                const a_s_opt: ?Array = if (pre_a.mixed_s.ctx != null) pre_a.mixed_s else null;
                const tat0 = if (do_rl) monoNs() else 0;
                if (use_batched_gdn_s1 and pre_a.mixed.ctx != null) {
                    if (gdn.forwardBatchedDecode(c, gw, &m.gdn_scratch, pre_a.mixed, a_rot_opt, cache_ops, caches, layer_u32, s)) |bo| {
                        attn_out = bo;
                    } else |err| if (err != error.GdnBatchedRecurUnsupported) {
                        return err;
                    }
                }
                if (attn_out.ctx == null) {
                    var ps = try gdn.projectGdnInputs(c, gw, pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, 1, total_tokens, conv_dim, value_dim, hv, s);
                    defer ps.deinit();
                    var y_cat: Array = .{ .ctx = null };
                    defer cmm.freeArr(&y_cat);
                    if (use_batched_gdn_seq) {
                        if (try gdnBatchPreworkAndRecur(c, gw, &m.gdn_scratch, &ps, caches, cache_ops, layer_u32, uniform_seq, &gdn_zero_ssm_bat, s)) |y_bat_cat| {
                            y_cat = y_bat_cat;
                        }
                    }
                    if (y_cat.ctx == null) {
                        for (0..n) |k| {
                            parts[k] = try gdn.forwardRecurrenceFromPreProj(c, gw, &m.gdn_scratch, &ps, starts[k], seqs[k], cache_ops, caches[k], layer_u32, s);
                            parts_made = k + 1;
                        }
                        const yvec = mlx.mlx_vector_array_new_data(parts.ptr, n);
                        defer _ = mlx.mlx_vector_array_free(yvec);
                        y_cat = mlx.mlx_array_new();
                        try mlx.check(mlx.mlx_concatenate_axis(&y_cat, yvec, 1, s));
                        for (parts[0..parts_made]) |*pa| cmm.freeArr(pa);
                        parts_made = 0;
                    }
                    attn_out = try gdn.finishGdnPrefillGroupOut(c, gw, &m.gdn_scratch, y_cat, &ps, total_tokens, s);
                }
                if (do_rl) {
                    syncArr(attn_out);
                    ns_gdn += monoNs() - tat0;
                }
                pre_a_inj = pre_a.inj;
                pre_a.inj = .{ .ctx = null };
            },
            .full => |*aw| {
                const skip_attn_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_attn_tap and attn.canSkipBf16Mixed(c, aw, 1, total_tokens, s);
                var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_attn, m.ones_hidden, 1, total_tokens, &pending, true, skip_attn_mixed, s);
                defer pre_a.deinit();
                if (is_df2_attn_tap) {
                    if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                        df2_caps_all[cap_idx] = try cmm.cloneArr(pre_a.mixed);
                    }
                }
                if (do_rl) {
                    syncArr(if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q);
                    ns_hc += monoNs() - thc_a0;
                }
                if (async_unpack) {
                    const dep = if (pre_a.mixed.ctx != null) pre_a.mixed else pre_a.mixed_q;
                    try kickPreUnpackForLayer(c, &l.moe.routed.hint4l, dep, async_unpack_mode, &pre_gu_i8, &pre_split2);
                }
                const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
                const a_q_opt: ?Array = if (pre_a.mixed_q.ctx != null) pre_a.mixed_q else null;
                const a_s_opt: ?Array = if (pre_a.mixed_s.ctx != null) pre_a.mixed_s else null;
                const tat0 = if (do_rl) monoNs() else 0;
                if (use_batched_tail_attn) {
                    var ac_ft: h8l.ActCache = .{};
                    defer ac_ft.deinit();
                    const x_key_ft: ?*anyopaque = if (pre_a.mixed.ctx != null) pre_a.mixed.ctx else if (a_q_opt) |xq| xq.ctx else null;
                    if (a_rot_opt) |xr| try ac_ft.seedRot(x_key_ft, total_tokens, hidden_i, xr);
                    if (a_q_opt) |xq| {
                        if (a_s_opt) |xs| try ac_ft.seedQuantB256(x_key_ft, hidden_i, xq, xs);
                    }
                    const jq_t = &aw.joined_qkvi.?;
                    const j_all_t = if (pre_a.mixed.ctx == null) blk_jqt: {
                        const xq = a_q_opt orelse return error.MissingPreQuantizedInput;
                        const xs = a_s_opt orelse return error.MissingPreQuantizedInput;
                        if (jq_t.* != .hint8) return error.MissingPreQuantizedInput;
                        const hw = &jq_t.hint8;
                        const blk_cfg = h8l.blockConfigForHint8(hw.fmt, total_tokens, @intCast(hw.rows), @intCast(hw.cols)) orelse return error.Hint8BlockConfigMissing;
                        const j_2d = try tnx.gemmI8Block(xq, hw.q, xs, hw.s, blk_cfg, .bfloat16, s);
                        defer _ = mlx.mlx_array_free(j_2d);
                        var j_3d = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(j_3d);
                        try mlx.check(mlx.mlx_reshape(&j_3d, j_2d, &[_]c_int{ 1, total_tokens, @intCast(hw.rows) }, 3, s));
                        break :blk_jqt j_3d;
                    } else try h8l.matmul(pre_a.mixed, jq_t, &ac_ft, s);
                    defer _ = mlx.mlx_array_free(j_all_t);

                    const j_stride_t: c_int = mlx.getShape(j_all_t)[2];
                    const n_c_t: c_int = @intCast(n);
                    const qi_u: usize = @intCast(qi);
                    var prep_t = try tnx.qwen4.epilogue.attnPrepFromJoined(
                        j_all_t,
                        aw.q_norm,
                        aw.k_norm,
                        tail_angles_all,
                        h_count,
                        kv_h,
                        n_c_t,
                        rd_pf,
                        n_idx_pf,
                        idx_hd_pf,
                        true,
                        c.rms_norm_eps,
                        s,
                    );
                    defer prep_t.deinit();

                    const attn_scale_t: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
                    const attn_cat_t = try tnx.qsa.qsaGatherSdpaTreePooled(
                        prep_t.q_rope,
                        prep_t.k_rope,
                        prep_t.v_t,
                        m.trunk_kv_pool.kv_pool[qi_u],
                        tail_sr_arr,
                        tail_hl_arr,
                        null,
                        null,
                        m.trunk_kv_pool.kv_dep[qi_u],
                        tail_lanes_buf[0..n],
                        qsa_ratio_pf,
                        attn_scale_t,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(attn_cat_t);

                    const next_kdep_t = try tnx.qsa.qsaKvPoolAppendBatch(
                        m.trunk_kv_pool.kv_pool[qi_u],
                        prep_t.k_rope,
                        prep_t.v_t,
                        tail_sr_arr,
                        tail_hl_arr,
                        tail_src_arr,
                        tail_len_arr,
                        m.trunk_kv_pool.kv_dep[qi_u],
                        n_c_t,
                        1,
                        s,
                    );
                    cmm.freeArr(&m.trunk_kv_pool.kv_dep[qi_u]);
                    m.trunk_kv_pool.kv_dep[qi_u] = next_kdep_t;
                    m.trunk_kv_pool.kv_unscheduled = true;

                    const next_qdep_t = try tnx.qsa.qsaPoolCommitTailsAndBlocks(
                        m.trunk_kv_pool.raw_tail_pool[qi_u],
                        m.trunk_kv_pool.pooled_k_pool[qi_u],
                        prep_t.k_raw,
                        aw.idx_k_norm,
                        tail_sr_arr,
                        tail_src_arr,
                        tail_len_arr,
                        tail_ot_arr,
                        tail_db_arr,
                        m.trunk_kv_pool.qsa_dep[qi_u],
                        n_c_t,
                        rd_pf,
                        c.rope_theta,
                        c.rms_norm_eps,
                        s,
                    );
                    cmm.freeArr(&m.trunk_kv_pool.qsa_dep[qi_u]);
                    m.trunk_kv_pool.qsa_dep[qi_u] = next_qdep_t;
                    m.trunk_kv_pool.qsa_unscheduled = true;
                    m.trunk_kv_pool.qsa_dirty = true;

                    for (0..n) |k| {
                        slots[k].qsa_layers[li].hist_len = offsets[k] + 1;
                        slots[k].qsa_layers[li].kv_preq.deinit();
                    }

                    var q_proj_t = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(q_proj_t);
                    try mlx.check(mlx.mlx_slice(&q_proj_t, j_all_t, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, total_tokens, h_count * hd * 2 }, 3, &st3, 3, s));
                    attn_out = try attn.finishAttnOutStrided(aw, attn_cat_t, q_proj_t, j_all_t, j_stride_t, .{ .ctx = null }, h_count, hd, 1, total_tokens, s);
                } else {
                    var proj = try attn.projectAttnInputs(c, aw, pre_a.mixed, a_rot_opt, a_q_opt, a_s_opt, 1, total_tokens, h_count, kv_h, hd, s);
                    defer proj.deinit();
                    const kv_layer_pf: u32 = attn.kvCacheLayerIdx(c, qi, li);
                    const qi_u: usize = @intCast(qi);
                    var pool_bdeps: attn.PrefillPoolBatchDeps = if (use_parallel_pool_writes)
                        attn.PrefillPoolBatchDeps.begin(&m.trunk_kv_pool, qi_u)
                    else
                        .{};
                    defer pool_bdeps.deinit();
                    for (0..n) |k| {
                        const pool_target: ?attn.PrefillKvPoolTarget = if (use_kv_pool_prefill)
                            .{
                                .pool = &m.trunk_kv_pool,
                                .qi = qi_u,
                                .row = kv_pool_rows[k],
                                .batch_deps = if (use_parallel_pool_writes) &pool_bdeps else null,
                            }
                        else
                            null;
                        parts[k] = try attn.forwardCoreFromPreProjPooled(
                            c,
                            aw,
                            &slots[k].qsa_layers[li],
                            proj.q_proj,
                            proj.k_proj,
                            proj.v_proj,
                            proj.idx_qk_arr,
                            starts[k],
                            seqs[k],
                            cache_ops,
                            caches[k],
                            kv_layer_pf,
                            offsets[k],
                            angles_per_slot[k],
                            eps_arr_opt,
                            pool_target,
                            s,
                        );
                        parts_made = k + 1;
                    }
                    if (use_parallel_pool_writes) {
                        try pool_bdeps.finish(&m.trunk_kv_pool, qi_u, s);
                    }
                    const avec = mlx.mlx_vector_array_new_data(parts.ptr, n);
                    defer _ = mlx.mlx_vector_array_free(avec);
                    var attn_cat = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(attn_cat);
                    try mlx.check(mlx.mlx_concatenate_axis(&attn_cat, avec, 2, s));
                    for (parts[0..parts_made]) |*pa| cmm.freeArr(pa);
                    parts_made = 0;
                    const q_epi = if (proj.j_all.ctx != null) proj.j_all else proj.q_proj;
                    const q_epi_stride = if (proj.j_all.ctx != null) proj.j_stride else h_count * 2 * hd;
                    attn_out = try attn.finishAttnOutStrided(aw, attn_cat, proj.q_proj, q_epi, q_epi_stride, .{ .ctx = null }, h_count, hd, 1, total_tokens, s);
                }
                if (do_rl) {
                    syncArr(attn_out);
                    ns_attn += monoNs() - tat0;
                }
                qi += 1;
                pre_a_inj = pre_a.inj;
                pre_a.inj = .{ .ctx = null };
            },
        }

        const next_no_ple = li + 1 < m.layers.len and m.layers[li + 1].ple == null;
        const is_df2_mlp_tap = df2_any and df2_tap_mode == .mlp_mix and m.dflash2.?.capturesLayer(layer_u32) != null;
        const df2_post_cap_idx: ?usize = if (df2_any and df2_tap_mode != .attn_mix and df2_tap_mode != .mlp_mix)
            m.dflash2.?.capturesLayer(layer_u32)
        else
            null;
        const has_eval = eff_ev > 0 and ((li + 1) % eff_ev == 0 or li + 1 == m.layers.len);

        try hc.hcWriteOrDefer(c, &h, attn_out, pre_a_inj, 1, total_tokens, &l.hc_mlp, &pending, s);

        if (async_unpack and async_unpack_mode == 1) {
            if (pending) |pd| {
                try h8m.asyncEvalArrs(&.{ pd.out, pd.inj });
            } else {
                try h8m.asyncEvalArrs(&.{h});
            }
            if (prev_moe_n[1] > 0) {
                syncArrs(prev_moe_arrs[1][0..prev_moe_n[1]]);
                for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                prev_moe_n[1] = 0;
            }
        } else if (!async_unpack) {
            if (prev_moe_n[1] > 0) {
                for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                prev_moe_n[1] = 0;
            }
            if (prev_moe_len > 0) {
                for (0..prev_moe_len) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[si] = 0;
                }
                prev_moe_len = 0;
            }
        }

        const thc_m0 = if (do_rl) monoNs() else 0;
        const skip_moe_mixed = hc.hcUpQuantNomixEnabled() and !is_df2_mlp_tap and h8m.canSkipBf16Mixed(c, &l.moe, 1, total_tokens, s);
        var pre_m = try hc.hcReadPendingWithQuantOpts(c, &h, &l.hc_mlp, m.ones_hidden, 1, total_tokens, &pending, true, skip_moe_mixed, s);
        defer pre_m.deinit();
        if (is_df2_mlp_tap) {
            if (m.dflash2.?.capturesLayer(layer_u32)) |cap_idx| {
                df2_caps_all[cap_idx] = try cmm.cloneArr(pre_m.mixed);
            }
        }
        if (do_rl) {
            syncArr(if (pre_m.mixed.ctx != null) pre_m.mixed else pre_m.mixed_q);
            ns_hc += monoNs() - thc_m0;
        }
        const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
        const m_q_opt: ?Array = if (pre_m.mixed_q.ctx != null) pre_m.mixed_q else null;
        const m_s_opt: ?Array = if (pre_m.mixed_s.ctx != null) pre_m.mixed_s else null;
        const defer_mode: h8m.MoeDeferMode = if (!use_ms_grp_prefill and next_no_ple and (df2_post_cap_idx == null) and total_tokens >= 64)
            (if (hc.canFuseDet5Prefill(c, &m.layers[li + 1].hc_attn, total_tokens))
                .det5
            else if (hc.moeHcFuseEnabled())
                .moe_f32
            else
                .none)
        else
            .none;
        const tmoe0 = if (do_rl) monoNs() else 0;
        const pre_gu_opt: ?*Array = if (async_unpack and async_unpack_mode != 3) &pre_gu_i8 else null;
        const pre_split2_opt: ?*h8m.PreUnpackSplit2 = if (pre_split2.w_lo.ctx != null) &pre_split2 else null;
        var moe_out = try h8m.forwardLayerWithPreQuantDeferredAsyncSplit2(c, &l.moe, pre_m.mixed, m_rot_opt, m_q_opt, m_s_opt, @intCast(li), defer_mode, pre_gu_opt, pre_split2_opt, s);
        defer moe_out.deinit();
        if (do_rl) {
            switch (moe_out) {
                .merged => |arr| syncArr(arr),
                .deferred => |d| syncArrs(&[_]Array{ d.routed_f32, d.s_down, d.sg_logit }),
                .deferred_det5 => |d| syncArrs(&[_]Array{ d.det5.y_acc, d.det5.ht_key, d.det5.ht_val, d.det5.ovf_bloom, d.det5.ht_stat, d.s_down, d.sg_logit }),
            }
            ns_moe += monoNs() - tmoe0;
        }
        if (async_unpack and li + 1 < m.layers.len) {
            if (async_unpack_mode == 1) {
                for (prev_moe_arrs[1][0..prev_moe_n[1]]) |*pa| cmm.freeArr(pa);
                prev_moe_arrs[1] = prev_moe_arrs[0];
                prev_moe_n[1] = prev_moe_n[0];
                prev_moe_arrs[0] = @splat(.{ .ctx = null });
                prev_moe_n[0] = 0;
                try savePrevMoeArrs(&prev_moe_arrs[0], &prev_moe_n[0], moe_out);
            } else if (async_unpack_mode == 2) {
                std.debug.assert(prev_moe_len < prev_moe_arrs.len);
                try savePrevMoeArrs(&prev_moe_arrs[prev_moe_len], &prev_moe_n[prev_moe_len], moe_out);
                prev_moe_len += 1;
            }
        }

        const thcw0 = if (do_rl) monoNs() else 0;
        switch (moe_out) {
            .deferred_det5 => |d| {
                if (next_no_ple) {
                    try hc.hcWriteOrDeferDet5(c, &h, d.det5, d.s_down, d.sg_logit, pre_m.inj, 1, total_tokens, &m.layers[li + 1].hc_attn, &pending, s);
                } else {
                    const merged_2d = try tnx.hint8_moe_fused.finalizeDetI32Det5Prepared(
                        d.det5.y_acc,
                        d.det5.ht_key,
                        d.det5.ht_val,
                        d.det5.ovf_bloom,
                        d.det5.ht_stat,
                        d.s_down,
                        d.sg_logit,
                        total_tokens,
                        hidden_i,
                        .bfloat16,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(merged_2d);
                    var merged_3d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(merged_3d);
                    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ 1, total_tokens, hidden_i }, 3, s));
                    const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, 1, total_tokens, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
            .deferred => |d| {
                if (next_no_ple) {
                    try hc.hcWriteOrDeferMoe(c, &h, d.routed_f32, d.s_down, d.sg_logit, pre_m.inj, 1, total_tokens, &m.layers[li + 1].hc_attn, &pending, s);
                } else {
                    const merged_2d = try tnx.hint8_moe_fused.moeAddSharedGate(d.routed_f32, d.s_down, d.sg_logit, total_tokens, hidden_i, .bfloat16, s);
                    defer _ = mlx.mlx_array_free(merged_2d);
                    var merged_3d = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(merged_3d);
                    try mlx.check(mlx.mlx_reshape(&merged_3d, merged_2d, &[_]c_int{ 1, total_tokens, hidden_i }, 3, s));
                    const next_h = try hc.hcWrite(c, h, merged_3d, pre_m.inj, 1, total_tokens, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
            .merged => |mlp_out| {
                if (next_no_ple) {
                    try hc.hcWriteOrDefer(c, &h, mlp_out, pre_m.inj, 1, total_tokens, &m.layers[li + 1].hc_attn, &pending, s);
                } else {
                    const next_h = try hc.hcWrite(c, h, mlp_out, pre_m.inj, 1, total_tokens, s);
                    cmm.freeArr(&h);
                    h = next_h;
                }
            },
        }
        if (do_rl) ns_hc += monoNs() - thcw0;

        if (df2_post_cap_idx) |cap_idx| {
            if (pending != null) try hc.hcFlush(c, &h, 1, total_tokens, &pending, s);
            df2_caps_all[cap_idx] = try dflash2_mod.tapHidden(h, &m.mixer, m.ones_hidden, df2_tap_mode, c, s);
        }

        const async_unpack_m2 = async_unpack and async_unpack_mode == 2;
        if (has_eval or async_unpack_m2) {
            const tev0 = if (do_rl) monoNs() else 0;
            const do_sync_eval = has_eval and !asyncPrefillEnabled();
            if (pending) |pd| {
                var eval_buf: [9]Array = if (pd.hasDet5Pending())
                    .{ h, pd.inj, pd.moe_shared, pd.moe_sg, pd.det5_yacc, pd.det5_htk, pd.det5_htv, pd.det5_bloom, pd.det5_stat }
                else if (pd.moe_shared.ctx != null)
                    .{ h, pd.out, pd.inj, pd.moe_shared, pd.moe_sg, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } }
                else
                    .{ h, pd.out, pd.inj, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null }, .{ .ctx = null } };
                const eval_n: usize = if (pd.hasDet5Pending()) 9 else if (pd.moe_shared.ctx != null) 5 else 3;
                const ev = mlx.mlx_vector_array_new_data(&eval_buf, eval_n);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (do_sync_eval) {
                    try mlx.check(mlx.mlx_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_async_eval(ev));
                }
            } else {
                const ev = mlx.mlx_vector_array_new_value(h);
                defer _ = mlx.mlx_vector_array_free(ev);
                if (do_sync_eval) {
                    try mlx.check(mlx.mlx_eval(ev));
                } else {
                    try mlx.check(mlx.mlx_async_eval(ev));
                }
            }
            if (do_rl) ns_eval += monoNs() - tev0;
        }
        if (async_unpack_m2 and prev_moe_len > 0) {
            const keep = @min(async_sync_depth, @as(usize, 7));
            const is_final = li + 1 == m.layers.len;
            const sync_cnt: usize = if (is_final and prev_moe_len > keep - 1)
                prev_moe_len - (keep - 1)
            else if (((li + 1) % async_sync_depth == 0 or prev_moe_len >= 8) and prev_moe_len > keep)
                prev_moe_len - keep
            else
                0;
            if (sync_cnt > 0) {
                const ev_sync = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ev_sync);
                for (0..sync_cnt) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |pa| {
                        if (pa.ctx != null) _ = mlx.mlx_vector_array_append_value(ev_sync, pa);
                    }
                }
                if (mlx.mlx_vector_array_size(ev_sync) > 0) {
                    mlx.check(mlx.mlx_eval(ev_sync)) catch {};
                }
                for (0..sync_cnt) |si| {
                    for (prev_moe_arrs[si][0..prev_moe_n[si]]) |*pa| cmm.freeArr(pa);
                    prev_moe_n[si] = 0;
                }
                const rem = prev_moe_len - sync_cnt;
                for (0..rem) |ri| {
                    prev_moe_arrs[ri] = prev_moe_arrs[ri + sync_cnt];
                    prev_moe_n[ri] = prev_moe_n[ri + sync_cnt];
                    prev_moe_arrs[ri + sync_cnt] = @splat(.{ .ctx = null });
                    prev_moe_n[ri + sync_cnt] = 0;
                }
                prev_moe_len = rem;
            }
        }
    }

    try hc.hcFlush(c, &h, 1, total_tokens, &pending, s);

    if (use_kv_pool_prefill) {
        for (0..n) |k| {
            if (use_batched_tail_attn) {
                m.trunk_kv_pool.slots[kv_pool_rows[k]].qsa_host_synced = false;
            }
            m.trunk_kv_pool.finishPrefillSlot(kv_pool_rows[k], offsets[k] + seqs[k]);
        }
        if (fast_grp and attn.kvPoolAsyncDepsEnabled()) {
            try m.trunk_kv_pool.asyncFlushDepsIfDirty();
        } else {
            try m.trunk_kv_pool.syncDeps();
        }
        if (!g_prefill_kv_pool_logged.swap(true, .monotonic)) {
            kit.log.info("[qwen4_hint8] engaged direct TrunkGroupKvPool prefill (n={d}, total_tokens={d}, cap={d}, kv_cap={d})\n", .{
                n, total_tokens, m.trunk_kv_pool.cap, m.trunk_kv_pool.kv_cap,
            });
        }
    }

    if (df2_any) {
        const dw = &m.dflash2.?;
        const n_caps = dw.targetLayers().len;
        const win_c: c_int = @intCast(dw.config.sliding_window);
        var did_batched_df2 = false;
        if (fast_grp and
            dflash2_mod.df2GroupKvPoolEnabled() and
            mlx.streamIsGpu(s) and
            n_caps == 5 and
            dw.config.num_target_layers == 5 and
            dw.layers.len <= dflash2_mod.Dflash2GroupKvPool.max_pool_layers and
            win_c > 0)
        {
            var df2_states_buf: [dflash2_mod.max_dflash_batch]*dflash2_mod.Dflash2State = undefined;
            var df2_ms_idx: [dflash2_mod.max_dflash_batch]usize = undefined;
            var df2_write_ns: [dflash2_mod.max_dflash_batch]usize = undefined;
            var df2_p0s: [dflash2_mod.max_dflash_batch]usize = undefined;
            var n_df2: usize = 0;
            var total_df2_rows: usize = 0;
            var need_new_df2: usize = 0;
            var batch_df2_ok = true;
            const win_u: usize = @intCast(win_c);
            for (0..n) |k| {
                const ms = mtp_slots[k] orelse continue;
                if (n_df2 >= dflash2_mod.max_dflash_batch or offsets[k] < 0 or seqs[k] <= 0) {
                    batch_df2_ok = false;
                    break;
                }
                const ds = try ms.ensureDflash2(alloc, dw);
                if (ds.sliding_window != win_u) {
                    batch_df2_ok = false;
                    break;
                }
                for (0..n_df2) |j| {
                    if (df2_states_buf[j] == ds) {
                        batch_df2_ok = false;
                        break;
                    }
                }
                if (!batch_df2_ok) break;
                const full_n: usize = @intCast(seqs[k]);
                const first_p: usize = @intCast(offsets[k]);
                const trim_off: usize = if (full_n > win_u) full_n - win_u else 0;
                const keep_n: usize = full_n - trim_off;
                const rope_p0: usize = first_p + trim_off;
                if (keep_n == 0 or keep_n > win_u) {
                    batch_df2_ok = false;
                    break;
                }
                if (keep_n < win_u and ds.absLen() != rope_p0) {
                    batch_df2_ok = false;
                    break;
                }
                if (keep_n == win_u and ds.ctx_len > 0 and ds.absLen() != first_p) {
                    batch_df2_ok = false;
                    break;
                }
                if (m.df2_kv_pool.findSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds)) == null) {
                    need_new_df2 += 1;
                }
                df2_states_buf[n_df2] = ds;
                df2_ms_idx[n_df2] = k;
                df2_write_ns[n_df2] = keep_n;
                df2_p0s[n_df2] = rope_p0;
                total_df2_rows += keep_n;
                n_df2 += 1;
            }
            if (batch_df2_ok and n_df2 >= 2 and total_df2_rows > 0 and
                m.df2_kv_pool.active_count + need_new_df2 <= dflash2_mod.Dflash2GroupKvPool.max_pool_cap)
            {
                const src_rows = try alloc.alloc(i32, total_df2_rows);
                defer alloc.free(src_rows);
                var pos_r: usize = 0;
                for (0..n_df2) |bi| {
                    const k = df2_ms_idx[bi];
                    const keep_c: c_int = @intCast(df2_write_ns[bi]);
                    const sl_beg: c_int = starts[k] + (seqs[k] - keep_c);
                    for (0..df2_write_ns[bi]) |ri| {
                        src_rows[pos_r] = @intCast(sl_beg + @as(c_int, @intCast(ri)));
                        pos_r += 1;
                    }
                }
                const used_pool = try dflash2_mod.Dflash2State.appendContextBatchFromTapsPooled(
                    &m.df2_kv_pool,
                    df2_states_buf[0..n_df2],
                    dw,
                    df2_caps_all[0..5],
                    src_rows,
                    df2_write_ns[0..n_df2],
                    df2_p0s[0..n_df2],
                    s,
                );
                for (0..n_df2) |bi| {
                    const k = df2_ms_idx[bi];
                    const ms = mtp_slots[k].?;
                    if (offsets[k] + seqs[k] > 0) {
                        ms.last_pos = @intCast(offsets[k] + seqs[k] - 1);
                        ms.has_last_stream = true;
                    }
                    ms.suffix_ring.pushSlice(host_ids[k]);
                }
                if (used_pool) {
                    const sync_arrs = m.df2_kv_pool.syncArrays();
                    if (sync_arrs.len > 0) {
                        const ev_df_p = mlx.mlx_vector_array_new_data(sync_arrs.ptr, sync_arrs.len);
                        defer _ = mlx.mlx_vector_array_free(ev_df_p);
                        try mlx.check(mlx.mlx_async_eval(ev_df_p));
                    }
                } else {
                    const ev_df_fb = mlx.mlx_vector_array_new();
                    defer _ = mlx.mlx_vector_array_free(ev_df_fb);
                    for (0..n_df2) |bi| df2_states_buf[bi].appendEvalArrays(ev_df_fb);
                    if (mlx.mlx_vector_array_size(ev_df_fb) > 0) {
                        try mlx.check(mlx.mlx_async_eval(ev_df_fb));
                    }
                }
                did_batched_df2 = true;
            }
        }
        if (!did_batched_df2) {
            const ev_df = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ev_df);
            var slot_caps: [dflash2_mod.max_target_layers]Array = @splat(.{ .ctx = null });
            defer for (&slot_caps) |*sc_a| cmm.freeArr(sc_a);
            for (0..n) |k| {
                const ms = mtp_slots[k] orelse continue;
                const keep_len: c_int = if (win_c > 0 and seqs[k] > win_c) win_c else seqs[k];
                const sl_beg: c_int = starts[k] + (seqs[k] - keep_len);
                const sl_end: c_int = starts[k] + seqs[k];
                for (0..n_caps) |ci| {
                    cmm.freeArr(&slot_caps[ci]);
                    const csh = mlx.getShape(df2_caps_all[ci]);
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, df2_caps_all[ci], &[_]c_int{ 0, sl_beg, 0 }, 3, &[_]c_int{ csh[0], sl_end, csh[2] }, 3, &st3, 3, s));
                    var sl_c = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(sl_c);
                    try mlx.check(mlx.mlx_contiguous(&sl_c, sl, false, s));
                    slot_caps[ci] = sl_c;
                }
                const ds = try ms.ensureDflash2(alloc, dw);
                _ = try m.df2_kv_pool.exportSlotIfBound(ds, s);
                try ds.appendContextWithFullLen(dw, slot_caps[0..n_caps], @intCast(offsets[k]), @intCast(seqs[k]));
                ds.appendEvalArrays(ev_df);
                if (offsets[k] + seqs[k] > 0) {
                    ms.last_pos = @intCast(offsets[k] + seqs[k] - 1);
                    ms.has_last_stream = true;
                }
                ms.suffix_ring.pushSlice(host_ids[k]);
            }
            if (mlx.mlx_vector_array_size(ev_df) > 0) {
                if (df2AsyncPrefillEnabled()) {
                    try mlx.check(mlx.mlx_async_eval(ev_df));
                } else {
                    try mlx.check(mlx.mlx_eval(ev_df));
                }
            }
        }
    } else if (mtp_any) {
        if (m.mtp) |*mw| {
            for (0..n) |k| {
                const ms = mtp_slots[k] orelse continue;
                var h_k = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(h_k);
                try mlx.check(mlx.mlx_slice(&h_k, h, &[_]c_int{ 0, starts[k], 0 }, 3, &[_]c_int{ 1, starts[k] + seqs[k], hc_w }, 3, &st3, 3, s));
                try mtp_mod.observeTrunk(m, mw, ms, h_k, ids_arrs[k], offsets[k], seqs[k]);
            }
        }
    }

    var any_want_hidden = false;
    var any_all_rows = false;
    var any_logits = false;
    for (fs) |*fk| {
        if (fk.want_hidden) any_want_hidden = true;
        if (fk.logits == .all_rows) any_all_rows = true;
        if (fk.logits != .none) any_logits = true;
    }

    var out_hid_written: usize = 0;
    var out_log_written: usize = 0;
    errdefer {
        for (0..out_hid_written) |k| {
            if (fs[k].want_hidden and outs[k].hidden.ctx != null) {
                var hf: Array = .{ .ctx = outs[k].hidden.ctx };
                cmm.freeArr(&hf);
                outs[k].hidden = .{ .ctx = null };
            }
        }
        for (0..out_log_written) |k| {
            if (fs[k].logits != .none and outs[k].logits.ctx != null) {
                var lf: Array = .{ .ctx = outs[k].logits.ctx };
                cmm.freeArr(&lf);
                outs[k].logits = .{ .ctx = null };
            }
        }
    }

    const n_c: c_int = @intCast(n);
    var no_pending: ?hc.HcPending = null;
    defer if (no_pending) |*npd| npd.deinit();

    if (!any_want_hidden and !any_all_rows) {
        if (any_logits) {
            const idx_arr = mlx.mlx_array_new_data(@ptrCast(last_idx.ptr), &[_]c_int{n_c}, 1, .int32);
            defer _ = mlx.mlx_array_free(idx_arr);
            var lasts_h = mlx.mlx_array_new();
            defer cmm.freeArr(&lasts_h);
            try mlx.check(mlx.mlx_take_axis(&lasts_h, h, idx_arr, 1, s));
            var mix = try hc.hcReadPending(c, &lasts_h, &m.mixer, m.ones_hidden, 1, n_c, &no_pending, s);
            defer mix.deinit();

            const tlm0 = if (do_rl) monoNs() else 0;
            const logits3 = try h8l.matmul(mix.mixed, &m.lm_head, null, s);
            defer _ = mlx.mlx_array_free(logits3);
            const lsh = mlx.getShape(logits3);
            const vocab = lsh[2];
            var logits2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(logits2);
            try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ n_c, vocab }, 2, s));
            if (do_rl) {
                syncArr(logits2);
                ns_lm = monoNs() - tlm0;
            }
            for (0..n) |k| {
                if (fs[k].logits != .none) {
                    const r: c_int = @intCast(k);
                    var sl = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, logits2, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, vocab }, 2, &st2, 2, s));
                    outs[k].logits = .{ .ctx = sl.ctx };
                }
                out_log_written = k + 1;
            }
        }
    } else {
        var mix = try hc.hcReadPending(c, &h, &m.mixer, m.ones_hidden, 1, total_tokens, &no_pending, s);
        defer mix.deinit();
        const final_h = mix.mixed; // [1, total_tokens, hidden]

        if (any_want_hidden) {
            for (0..n) |k| {
                if (fs[k].want_hidden) {
                    var hs = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(hs);
                    try mlx.check(mlx.mlx_slice(&hs, final_h, &[_]c_int{ 0, starts[k], 0 }, 3, &[_]c_int{ 1, starts[k] + seqs[k], hidden_i }, 3, &st3, 3, s));
                    outs[k].hidden = .{ .ctx = hs.ctx };
                }
                out_hid_written = k + 1;
            }
        }

        if (any_logits) {
            const tlm0 = if (do_rl) monoNs() else 0;
            if (!any_all_rows) {
                // Gather ONLY the `n` last rows from `final_h` so `lm_head` runs on `n` rows, not `total_tokens`!
                const idx_arr = mlx.mlx_array_new_data(@ptrCast(last_idx.ptr), &[_]c_int{n_c}, 1, .int32);
                defer _ = mlx.mlx_array_free(idx_arr);
                var head_in = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(head_in);
                try mlx.check(mlx.mlx_take_axis(&head_in, final_h, idx_arr, 1, s));
                const logits3 = try h8l.matmul(head_in, &m.lm_head, null, s);
                defer _ = mlx.mlx_array_free(logits3);
                const lsh = mlx.getShape(logits3);
                const vocab = lsh[2];
                var logits2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(logits2);
                try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ n_c, vocab }, 2, s));
                if (do_rl) {
                    syncArr(logits2);
                    ns_lm = monoNs() - tlm0;
                }
                for (0..n) |k| {
                    if (fs[k].logits != .none) {
                        const r: c_int = @intCast(k);
                        var sl = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(sl);
                        try mlx.check(mlx.mlx_slice(&sl, logits2, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 1, vocab }, 2, &st2, 2, s));
                        outs[k].logits = .{ .ctx = sl.ctx };
                    }
                    out_log_written = k + 1;
                }
            } else {
                const logits3 = try h8l.matmul(final_h, &m.lm_head, null, s);
                defer _ = mlx.mlx_array_free(logits3);
                const lsh = mlx.getShape(logits3);
                const vocab = lsh[2];
                var logits2 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(logits2);
                try mlx.check(mlx.mlx_reshape(&logits2, logits3, &[_]c_int{ total_tokens, vocab }, 2, s));
                if (do_rl) {
                    syncArr(logits2);
                    ns_lm = monoNs() - tlm0;
                }
                for (0..n) |k| {
                    if (fs[k].logits == .all_rows) {
                        var sl = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(sl);
                        try mlx.check(mlx.mlx_slice(&sl, logits2, &[_]c_int{ starts[k], 0 }, 2, &[_]c_int{ starts[k] + seqs[k], vocab }, 2, &st2, 2, s));
                        outs[k].logits = .{ .ctx = sl.ctx };
                    } else if (fs[k].logits == .last_row) {
                        var sl = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(sl);
                        try mlx.check(mlx.mlx_slice(&sl, logits2, &[_]c_int{ last_idx[k], 0 }, 2, &[_]c_int{ last_idx[k] + 1, vocab }, 2, &st2, 2, s));
                        outs[k].logits = .{ .ctx = sl.ctx };
                    }
                    out_log_written = k + 1;
                }
            }
        }
    }

    if (do_rl) {
        const wall_ns = @max(1, monoNs() - t_fwd_start);
        const wall_ms = @as(f64, @floatFromInt(wall_ns)) / 1e6;
        const cpu_ms = (rusageUs(std.posix.getrusage(0)) - rusageUs(ru_fwd_start)) / 1000.0;
        const cpu_pct = 100.0 * cpu_ms / wall_ms;
        const sf: f64 = @floatFromInt(total_tokens);
        const gflops = sf * 5.65 + @as(f64, @floatFromInt(n)) * 1.017;
        const bytes_mb = sf * 0.25 + 2915.0;
        kit.log.info("[qwen4-roofline] phase=prefill_group B={d} S={d} wall_ms={d:.2} encode_ms={d:.2} cpu_pct={d:.1} tflops={d:.2} gbs={d:.1} | hc={d:.2} gdn={d:.2} attn={d:.2} moe={d:.2} ple={d:.2} lm={d:.2}\n", .{
            n,                                    total_tokens,                           wall_ms,                                @as(f64, @floatFromInt(ns_eval)) / 1e6, cpu_pct,                               gflops / wall_ms,                     bytes_mb / wall_ms,
            @as(f64, @floatFromInt(ns_hc)) / 1e6, @as(f64, @floatFromInt(ns_gdn)) / 1e6, @as(f64, @floatFromInt(ns_attn)) / 1e6, @as(f64, @floatFromInt(ns_moe)) / 1e6,  @as(f64, @floatFromInt(ns_ple)) / 1e6, @as(f64, @floatFromInt(ns_lm)) / 1e6,
        });
    }
    logWideStatsIfEnabled(total_tokens);
}

// ── Per-Layer Compiled Decode Subgraphs (`MLX_SERVE_QWEN4_COMPILE_DECODE=1`, M <= 32) ──

pub const compile_max_m: usize = 80;

var g_compile_decode_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_compile_prewarm_all_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_compile_ustats_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on('1')
var g_qsa_fused_pool_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)
var g_attn_epi_joined_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=on('1'), 2=off(default)

/// Whether per-layer `mlx_compile(..., shapeless=false)` decode/verify subgraphs (`M <= 32`) are enabled
/// (`MLX_SERVE_QWEN4_COMPILE_DECODE=1`, default `false`).
pub fn compileDecodeEnabled() bool {
    const cached = g_compile_decode_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_COMPILE_DECODE")) |v| v[0] == '1' else false;
    g_compile_decode_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Whether startup prewarm pre-compiles all layers across all hot decode/verify buckets
/// (`MLX_SERVE_QWEN4_COMPILE_PREWARM_ALL=1`, default `false`).
pub fn compilePrewarmAllEnabled() bool {
    const cached = g_compile_prewarm_all_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_COMPILE_PREWARM_ALL")) |v| v[0] == '1' else false;
    g_compile_prewarm_all_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Test-only override for `g_compile_decode_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setCompileDecodeOverrideForTest(val: u8) u8 {
    return g_compile_decode_flag.swap(val, .monotonic);
}

fn ustatsEnabled() bool {
    const cached = g_compile_ustats_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("QWEN4_MOE_USTATS")) |v| v[0] == '1' else false;
    g_compile_ustats_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

fn qsaFusedPoolEnabledLocal() bool {
    const cached = g_qsa_fused_pool_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_QSA_FUSED_POOL")) |v| v[0] == '1' else false;
    g_qsa_fused_pool_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn attnEpiJoinedEnabledLocal() bool {
    const cached = g_attn_epi_joined_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_EPI_JOINED")) |v| v[0] == '1' else false;
    g_attn_epi_joined_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

const CompiledLayer = struct {
    m: *const load_mod.LoadedModel,
    li: usize,
    region_a: [compile_max_m]mlx.mlx_closure = @splat(.{ .ctx = null }),
    region_b: [2][compile_max_m]mlx.mlx_closure = @splat(@splat(.{ .ctx = null })),
    region_c: [2][compile_max_m]mlx.mlx_closure = @splat(@splat(.{ .ctx = null })),
    region_b_verify: [2][compile_max_m]mlx.mlx_closure = @splat(@splat(.{ .ctx = null })),
    region_c_verify: [2][compile_max_m]mlx.mlx_closure = @splat(@splat(.{ .ctx = null })),
};

const CompiledModelEntry = struct {
    layers_ptr: usize,
    layers_len: usize,
    embed_ctx: ?*anyopaque,
    s_ctx: ?*anyopaque,
    layer0_norm_ctx: ?*anyopaque,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    layers: []CompiledLayer,

    fn matches(self: *const CompiledModelEntry, mdl: *const load_mod.LoadedModel) bool {
        const l0_ctx: ?*anyopaque = if (mdl.layers.len > 0) mdl.layers[0].hc_attn.norm_w.ctx else null;
        return self.layers_ptr == @intFromPtr(mdl.layers.ptr) and
            self.layers_len == mdl.layers.len and
            self.embed_ctx == mdl.embed_w.ctx and
            self.s_ctx == mdl.s.ctx and
            self.layer0_norm_ctx == l0_ctx;
    }

    fn deinit(self: *CompiledModelEntry) void {
        for (self.layers) |*cl| {
            for (&cl.region_a) |*cls| {
                if (cls.ctx != null) {
                    _ = mlx.mlx_closure_free(cls.*);
                    cls.* = .{ .ctx = null };
                }
            }
            for (&cl.region_b) |*row| {
                for (row) |*cls| {
                    if (cls.ctx != null) {
                        _ = mlx.mlx_closure_free(cls.*);
                        cls.* = .{ .ctx = null };
                    }
                }
            }
            for (&cl.region_c) |*row| {
                for (row) |*cls| {
                    if (cls.ctx != null) {
                        _ = mlx.mlx_closure_free(cls.*);
                        cls.* = .{ .ctx = null };
                    }
                }
            }
            for ([_]*[2][compile_max_m]mlx.mlx_closure{ &cl.region_b_verify, &cl.region_c_verify }) |grid| {
                for (grid) |*row| {
                    for (row) |*cls| {
                        if (cls.ctx != null) {
                            _ = mlx.mlx_closure_free(cls.*);
                            cls.* = .{ .ctx = null };
                        }
                    }
                }
            }
        }
        std.heap.c_allocator.free(self.layers);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

var g_compile_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_compile_reg: std.AutoHashMapUnmanaged(usize, *CompiledModelEntry) = .{};

/// Frees all compiled decode/verify closures cached for `m` via `mlx.mlx_closure_free`.
pub fn freeCompiledDecode(m: *const load_mod.LoadedModel) void {
    const key = @intFromPtr(m);
    var old_entry: ?*CompiledModelEntry = null;
    {
        _ = std.c.pthread_mutex_lock(&g_compile_reg_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_compile_reg_mu);
        if (g_compile_reg.fetchRemove(key)) |kv| {
            old_entry = kv.value;
        }
    }
    if (old_entry) |entry| {
        entry.deinit();
        std.heap.c_allocator.destroy(entry);
    }
    precompiled_graph.freeForModel(m);
    if (m.dflash2) |*dw| {
        precompiled_graph.freeForDflash2(dw);
    }
}

fn getOrCreateCompiledEntry(m: *const load_mod.LoadedModel) !*CompiledModelEntry {
    const key = @intFromPtr(m);
    const l0_ctx: ?*anyopaque = if (m.layers.len > 0) m.layers[0].hc_attn.norm_w.ctx else null;
    var stale: ?*CompiledModelEntry = null;
    defer if (stale) |st| {
        st.deinit();
        std.heap.c_allocator.destroy(st);
    };

    _ = std.c.pthread_mutex_lock(&g_compile_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_compile_reg_mu);
    if (g_compile_reg.get(key)) |existing| {
        if (existing.matches(m)) return existing;
        _ = g_compile_reg.remove(key);
        stale = existing;
    }

    const entry = try std.heap.c_allocator.create(CompiledModelEntry);
    errdefer std.heap.c_allocator.destroy(entry);
    const layer_slots = try std.heap.c_allocator.alloc(CompiledLayer, m.layers.len);
    errdefer std.heap.c_allocator.free(layer_slots);
    for (layer_slots, 0..) |*cl, li| {
        cl.* = .{ .m = m, .li = li };
    }
    entry.* = .{
        .layers_ptr = @intFromPtr(m.layers.ptr),
        .layers_len = m.layers.len,
        .embed_ctx = m.embed_w.ctx,
        .s_ctx = m.s.ctx,
        .layer0_norm_ctx = l0_ctx,
        .layers = layer_slots,
    };
    try g_compile_reg.put(std.heap.c_allocator, key, entry);
    return entry;
}

pub const RegionAOut = struct {
    h_next: Array = .{ .ctx = null },
    mlp_out: Array = .{ .ctx = null },
    pre_m_inj: Array = .{ .ctx = null },

    pub fn deinit(self: *RegionAOut) void {
        cmm.freeArr(&self.h_next);
        cmm.freeArr(&self.mlp_out);
        cmm.freeArr(&self.pre_m_inj);
    }
};

pub const RegionBOut = struct {
    h_next: Array = .{ .ctx = null },
    pre_a_mixed: Array = .{ .ctx = null },
    pre_a_inj: Array = .{ .ctx = null },
    j_all: Array = .{ .ctx = null },
    ab_all: Array = .{ .ctx = null },
    a_out: Array = .{ .ctx = null },
    b_out: Array = .{ .ctx = null },

    pub fn deinit(self: *RegionBOut) void {
        cmm.freeArr(&self.h_next);
        cmm.freeArr(&self.pre_a_mixed);
        cmm.freeArr(&self.pre_a_inj);
        cmm.freeArr(&self.j_all);
        cmm.freeArr(&self.ab_all);
        cmm.freeArr(&self.a_out);
        cmm.freeArr(&self.b_out);
    }
};

pub const RegionCOut = struct {
    h_next: Array = .{ .ctx = null },
    pre_a_mixed: Array = .{ .ctx = null },
    pre_a_inj: Array = .{ .ctx = null },
    j_all: Array = .{ .ctx = null },
    q_rope: Array = .{ .ctx = null },
    k_rope: Array = .{ .ctx = null },
    v_t: Array = .{ .ctx = null },
    k_raw: Array = .{ .ctx = null },
    q_idx: Array = .{ .ctx = null },

    pub fn deinit(self: *RegionCOut) void {
        cmm.freeArr(&self.h_next);
        cmm.freeArr(&self.pre_a_mixed);
        cmm.freeArr(&self.pre_a_inj);
        cmm.freeArr(&self.j_all);
        cmm.freeArr(&self.q_rope);
        cmm.freeArr(&self.k_rope);
        cmm.freeArr(&self.v_t);
        cmm.freeArr(&self.k_raw);
        cmm.freeArr(&self.q_idx);
    }
};

pub const RegionBVOut = struct {
    h_next: Array = .{ .ctx = null },
    pre_a_mixed: Array = .{ .ctx = null },
    pre_a_inj: Array = .{ .ctx = null },
    j_all: Array = .{ .ctx = null },

    pub fn deinit(self: *RegionBVOut) void {
        cmm.freeArr(&self.h_next);
        cmm.freeArr(&self.pre_a_mixed);
        cmm.freeArr(&self.pre_a_inj);
        cmm.freeArr(&self.j_all);
    }
};

pub const RegionCVOut = RegionBVOut;

pub fn canCompileRegionA(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    attn_out: Array,
    pre_a_inj: Array,
    seq_len: c_int,
) bool {
    if (li >= m.layers.len or seq_len < 1 or seq_len > @as(c_int, @intCast(compile_max_m))) return false;
    if (!mlx.streamIsGpu(m.s)) return false;
    if (hessian.isActive() or ustatsEnabled()) return false;
    const ly = &m.layers[li];
    if (ly.hc_mlp.inject == null) return false;
    if (h.ctx == null or attn_out.ctx == null or pre_a_inj.ctx == null) return false;
    if (mlx.mlx_array_dtype(h) != .bfloat16 or mlx.mlx_array_dtype(attn_out) != .bfloat16 or mlx.mlx_array_dtype(pre_a_inj) != .bfloat16) return false;
    if (h8m.canAsyncUnpackHint4l(m.config, &ly.moe, 1, seq_len, m.s)) return false;
    if (ly.moe.routed == .hint4l) {
        if (ly.moe.routed.hint4l.cache) |cp| {
            const need_i8_cache = (seq_len <= h8m.moeDecodeMaxM() and h8m.h4lI8CacheDecodeEnabled()) or seq_len >= h8m.h4lI8CacheMinM();
            if (need_i8_cache and !cp.ready.load(.acquire)) return false;
        }
    }
    return true;
}

pub fn canCompileRegionB(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) bool {
    if (li >= m.layers.len or seq_len < 1 or seq_len > @as(c_int, @intCast(compile_max_m))) return false;
    if (!mlx.streamIsGpu(m.s)) return false;
    const ly = &m.layers[li];
    if (ly.attn != .linear or ly.hc_attn.inject == null) return false;
    const gw = &ly.attn.linear;
    if (gw.joined_qkvz == null or gw.joined_ab == null) return false;
    if ((prev_out == null) != (prev_inj == null)) return false;
    if (h.ctx == null or mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (prev_out) |po| {
        const pi = prev_inj.?;
        if (po.ctx == null or pi.ctx == null) return false;
        if (mlx.mlx_array_dtype(po) != .bfloat16 or mlx.mlx_array_dtype(pi) != .bfloat16) return false;
    }
    return true;
}

pub fn canCompileRegionC(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    shared_angles: ?Array,
    seq_len: c_int,
) bool {
    if (li >= m.layers.len or seq_len < 1 or seq_len > @as(c_int, @intCast(compile_max_m))) return false;
    if (!mlx.streamIsGpu(m.s)) return false;
    if (!qk_norm_rope.qkNormRopeFusedEnabled()) return false;
    if (m.config.head_dim != 256) return false;
    const rd = m.config.rotaryDims();
    if (rd != 32 and rd != 64 and rd != 128 and rd != 256) return false;
    if (shared_angles == null or shared_angles.?.ctx == null) return false;
    if (m.gdn_scratch.eps_arr.ctx == null) return false;
    const ly = &m.layers[li];
    if (ly.attn != .full or ly.hc_attn.inject == null) return false;
    const aw = &ly.attn.full;
    if (aw.joined_qkvi == null) return false;
    if (mlx.mlx_array_dtype(aw.q_norm) != .bfloat16 or mlx.mlx_array_dtype(aw.k_norm) != .bfloat16) return false;
    if ((prev_out == null) != (prev_inj == null)) return false;
    if (h.ctx == null or mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (prev_out) |po| {
        const pi = prev_inj.?;
        if (po.ctx == null or pi.ctx == null) return false;
        if (mlx.mlx_array_dtype(po) != .bfloat16 or mlx.mlx_array_dtype(pi) != .bfloat16) return false;
    }
    return true;
}

const RegionAttnJoinedKind = enum { b_verify, c_verify };

fn canCompileRegionAttnJoined(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
    kind: RegionAttnJoinedKind,
) bool {
    if (li >= m.layers.len or seq_len < 1 or seq_len > @as(c_int, @intCast(compile_max_m))) return false;
    if (!mlx.streamIsGpu(m.s)) return false;
    const ly = &m.layers[li];
    if (ly.hc_attn.inject == null) return false;
    switch (kind) {
        .b_verify => if (ly.attn != .linear or ly.attn.linear.joined_qkvz == null) return false,
        .c_verify => if (ly.attn != .full or ly.attn.full.joined_qkvi == null) return false,
    }
    if ((prev_out == null) != (prev_inj == null)) return false;
    if (h.ctx == null or mlx.mlx_array_dtype(h) != .bfloat16) return false;
    if (prev_out) |po| {
        const pi = prev_inj.?;
        if (po.ctx == null or pi.ctx == null) return false;
        if (mlx.mlx_array_dtype(po) != .bfloat16 or mlx.mlx_array_dtype(pi) != .bfloat16) return false;
    }
    return true;
}

/// Returns whether verify Region B (`hc_attn + joined_qkvz`) is eligible for `mlx_compile`.
pub fn canCompileRegionBVerify(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) bool {
    return canCompileRegionAttnJoined(m, li, h, prev_out, prev_inj, seq_len, .b_verify);
}

/// Returns whether verify Region C (`hc_attn + joined_qkvi`) is eligible for `mlx_compile`.
pub fn canCompileRegionCVerify(
    m: *const load_mod.LoadedModel,
    li: usize,
    h: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) bool {
    return canCompileRegionAttnJoined(m, li, h, prev_out, prev_inj, seq_len, .c_verify);
}

fn regionAEager(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    attn_out: Array,
    pre_a_inj: Array,
    seq_len: c_int,
) !RegionAOut {
    const s = m.s;
    const c = m.config;
    const ly = &m.layers[li];
    var h_cur = try cmm.cloneArr(h_in);
    errdefer cmm.freeArr(&h_cur);

    var pend: ?hc.HcPending = null;
    defer if (pend) |*pd| pd.deinit();
    try hc.hcWriteOrDefer(c, &h_cur, attn_out, pre_a_inj, 1, seq_len, &ly.hc_mlp, &pend, s);

    var pre_m = try hc.hcReadPendingWithQuantOpts(c, &h_cur, &ly.hc_mlp, m.ones_hidden, 1, seq_len, &pend, true, false, s);
    defer pre_m.deinit();

    const m_rot_opt: ?Array = if (pre_m.mixed_rot.ctx != null) pre_m.mixed_rot else null;
    var moe_res = try h8m.forwardLayerWithPreQuantDeferredAsync(c, &ly.moe, pre_m.mixed, m_rot_opt, null, null, @intCast(li), .none, null, s);
    defer moe_res.deinit();

    const mlp_out = switch (moe_res) {
        .merged => |arr| blk_m: {
            const out_arr = arr;
            moe_res = .{ .merged = .{ .ctx = null } };
            break :blk_m out_arr;
        },
        else => return error.UnexpectedDeferredMoeInDecode,
    };
    errdefer _ = mlx.mlx_array_free(mlp_out);

    const inj_out = pre_m.inj;
    pre_m.inj = .{ .ctx = null };
    return .{
        .h_next = h_cur,
        .mlp_out = mlp_out,
        .pre_m_inj = inj_out,
    };
}

fn regionBEager(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) !RegionBOut {
    const s = m.s;
    const c = m.config;
    const ly = &m.layers[li];
    const gw = &ly.attn.linear;

    var h_cur = try cmm.cloneArr(h_in);
    errdefer cmm.freeArr(&h_cur);

    var pend: ?hc.HcPending = if (prev_out != null and prev_inj != null) blk_p: {
        var po = try cmm.cloneArr(prev_out.?);
        errdefer cmm.freeArr(&po);
        const pi = try cmm.cloneArr(prev_inj.?);
        break :blk_p .{ .out = po, .inj = pi };
    } else null;
    defer if (pend) |*pd| pd.deinit();

    var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h_cur, &ly.hc_attn, m.ones_hidden, 1, seq_len, &pend, true, false, s);
    defer pre_a.deinit();

    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (a_rot_opt) |xr| try ac.seedRot(pre_a.mixed.ctx, seq_len, @intCast(c.hidden_size), xr);

    const hv: c_int = @intCast(c.linear_num_value_heads);
    const jq = &(gw.joined_qkvz orelse return error.MissingJoinedGdnWeight);
    const jab = &(gw.joined_ab orelse return error.MissingJoinedGdnWeight);

    var j_all: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&j_all);
    var ab_all: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&ab_all);
    var a_out: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&a_out);
    var b_out: Array = .{ .ctx = null };
    errdefer cmm.freeArr(&b_out);

    if (gdn.gdnRotAbEnabled() and mlx.streamIsGpu(s) and seq_len >= 1 and seq_len <= 16 and a_rot_opt == null and
        mlx.mlx_array_dtype(pre_a.mixed) == .bfloat16 and jq.* == .hint8 and
        h8l.preRotatedEligible(jq, seq_len, s) and jab.* == .bf16 and
        @rem(hv, 8) == 0 and @rem(c.hidden_size, 256) == 0 and c.hidden_size <= 4096)
    {
        const xrot_dt = h8l.preRotatedDtype(jq, seq_len);
        var rab = try tnx.qwen4.epilogue.gdnRotAndAb(pre_a.mixed, jab.bf16, seq_len, @intCast(c.hidden_size), hv, xrot_dt, s);
        defer rab.deinit();
        j_all = try h8l.matmulWithPreRotated(rab.x_rot, jq, 1, seq_len, .bfloat16, s);
        a_out = rab.a_out;
        rab.a_out = .{ .ctx = null };
        b_out = rab.b_out;
        rab.b_out = .{ .ctx = null };
    } else if (gdn.gdnPrefillQuantAbEnabled() and mlx.streamIsGpu(s) and seq_len > tnx.hint8_gemv.max_m and
        mlx.mlx_array_dtype(pre_a.mixed) == .bfloat16 and !h8l.trunkQ4AllEnabled() and
        jq.* == .hint8 and jq.hint8.fmt.scale == .block and jq.hint8.fmt.h == 256 and jq.hint8.fmt.b == 256 and
        jab.* == .bf16 and hv >= 1 and 2 * hv <= 64 and @rem(c.hidden_size, 256) == 0 and c.hidden_size <= 4096)
    {
        var qab = try tnx.qwen4.epilogue.gdnQuantAndAb(pre_a.mixed, jab.bf16, seq_len, @intCast(c.hidden_size), hv, s);
        defer qab.deinit();
        try ac.seedQuantB256(pre_a.mixed.ctx, @intCast(c.hidden_size), qab.xq, qab.xs);
        j_all = try h8l.matmul(pre_a.mixed, jq, &ac, s);
        ab_all = qab.ab_out;
        qab.ab_out = .{ .ctx = null };
    } else {
        j_all = try h8l.matmul(pre_a.mixed, jq, &ac, s);
        if (gdn.gdnAbNaxEnabled() and jab.* == .bf16 and seq_len > tnx.hint8_gemv.max_m and
            mlx.streamIsGpu(s) and tnx.nax() and 2 * hv <= 64 and @rem(c.hidden_size, 64) == 0 and
            mlx.mlx_array_dtype(pre_a.mixed) == .bfloat16)
        {
            const ab_raw = try tnx.qwen4.epilogue.gdnAbPrefillNax(pre_a.mixed, jab.bf16, seq_len, @intCast(c.hidden_size), hv, s);
            const ab_sh = mlx.getShape(ab_raw);
            if (ab_sh.len == 3 and ab_sh[0] == 1 and ab_sh[1] == seq_len and ab_sh[2] == 2 * hv) {
                ab_all = ab_raw;
            } else {
                defer _ = mlx.mlx_array_free(ab_raw);
                ab_all = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&ab_all, ab_raw, &[_]c_int{ 1, seq_len, 2 * hv }, 3, s));
            }
        } else {
            ab_all = try h8l.matmul(pre_a.mixed, jab, &ac, s);
        }
    }

    const mixed_out = pre_a.mixed;
    pre_a.mixed = .{ .ctx = null };
    const inj_out = pre_a.inj;
    pre_a.inj = .{ .ctx = null };
    return .{
        .h_next = h_cur,
        .pre_a_mixed = mixed_out,
        .pre_a_inj = inj_out,
        .j_all = j_all,
        .ab_all = ab_all,
        .a_out = a_out,
        .b_out = b_out,
    };
}

fn regionCEager(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    shared_angles: Array,
    seq_len: c_int,
) !RegionCOut {
    const s = m.s;
    const c = m.config;
    const ly = &m.layers[li];
    const aw = &ly.attn.full;
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const st3 = [_]c_int{ 1, 1, 1 };

    var h_cur = try cmm.cloneArr(h_in);
    errdefer cmm.freeArr(&h_cur);

    var pend: ?hc.HcPending = if (prev_out != null and prev_inj != null) blk_p: {
        var po = try cmm.cloneArr(prev_out.?);
        errdefer cmm.freeArr(&po);
        const pi = try cmm.cloneArr(prev_inj.?);
        break :blk_p .{ .out = po, .inj = pi };
    } else null;
    defer if (pend) |*pd| pd.deinit();

    var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h_cur, &ly.hc_attn, m.ones_hidden, 1, seq_len, &pend, true, false, s);
    defer pre_a.deinit();

    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (a_rot_opt) |xr| try ac.seedRot(pre_a.mixed.ctx, seq_len, @intCast(c.hidden_size), xr);

    const jq = &(aw.joined_qkvi orelse return error.MissingJoinedAttnWeight);
    const j_all = try h8l.matmul(pre_a.mixed, jq, &ac, s);
    errdefer _ = mlx.mlx_array_free(j_all);

    const q_w = h_count * hd * 2;
    const k_w = kv_h * hd;
    const i_w: c_int = (n_idx + 1) * idx_hd;

    var q_proj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_proj);
    var k_proj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_proj);
    var v_proj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_proj);
    var q_idx = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_idx);
    var k_raw = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(k_raw);

    try mlx.check(mlx.mlx_slice(&q_proj, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_len, q_w }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&k_proj, j_all, &[_]c_int{ 0, 0, q_w }, 3, &[_]c_int{ 1, seq_len, q_w + k_w }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&v_proj, j_all, &[_]c_int{ 0, 0, q_w + k_w }, 3, &[_]c_int{ 1, seq_len, q_w + 2 * k_w }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&q_idx, j_all, &[_]c_int{ 0, 0, q_w + 2 * k_w }, 3, &[_]c_int{ 1, seq_len, q_w + 2 * k_w + n_idx * idx_hd }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&k_raw, j_all, &[_]c_int{ 0, 0, q_w + 2 * k_w + n_idx * idx_hd }, 3, &[_]c_int{ 1, seq_len, q_w + 2 * k_w + i_w }, 3, &st3, 3, s));

    var queries = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(queries);
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    {
        var qg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qg);
        try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ 1, seq_len, h_count, hd * 2 }, 4, s));
        var svec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(svec);
        try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
        try mlx.check(mlx.mlx_vector_array_get(&queries, svec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&gate, svec, 1));
    }

    var k_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_r);
    var v_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_r);
    try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &[_]c_int{ 1, seq_len, kv_h, hd }, 4, s));
    try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &[_]c_int{ 1, seq_len, kv_h, hd }, 4, s));

    const perm = [_]c_int{ 0, 2, 1, 3 };
    var v_t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(v_t);
    try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, s));

    const eps_arr = m.gdn_scratch.eps_arr;
    if (eps_arr.ctx == null) return error.MissingEpsArray;
    const fq = (try qk_norm_rope.fusedQkNormRope256(s, queries, k_r, .{ .ctx = null }, aw.q_norm, aw.k_norm, .{ .ctx = null }, shared_angles, eps_arr, h_count, kv_h, seq_len, rope_dims)) orelse return error.FusedQkNormRopeUnavailable;
    const q_rope = fq[0];
    errdefer _ = mlx.mlx_array_free(q_rope);
    const k_rope = fq[1];
    errdefer _ = mlx.mlx_array_free(k_rope);

    const mixed_out = pre_a.mixed;
    pre_a.mixed = .{ .ctx = null };
    const inj_out = pre_a.inj;
    pre_a.inj = .{ .ctx = null };
    return .{
        .h_next = h_cur,
        .pre_a_mixed = mixed_out,
        .pre_a_inj = inj_out,
        .j_all = j_all,
        .q_rope = q_rope,
        .k_rope = k_rope,
        .v_t = v_t,
        .k_raw = k_raw,
        .q_idx = q_idx,
    };
}

fn regionACallback(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
    const cl: *const CompiledLayer = @ptrCast(@alignCast(payload.?));
    const n = mlx.mlx_vector_array_size(in);
    if (n != 3) return -1;
    var a: [3]Array = @splat(.{ .ctx = null });
    defer for (&a) |x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(x);
    };
    for (0..3) |idx| {
        a[idx] = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&a[idx], in, idx)) catch return -1;
    }
    const seq_len: c_int = mlx.getShape(a[0])[1];
    var out = regionAEager(cl.m, cl.li, a[0], a[1], a[2], seq_len) catch |err| {
        kit.log.err("[qwen4_hint8] compiled Region A trace failed at layer {d} M={d}: {s}\n", .{ cl.li, seq_len, @errorName(err) });
        return -1;
    };
    defer out.deinit();
    const out_arr = [_]Array{ out.h_next, out.mlp_out, out.pre_m_inj };
    res.* = mlx.mlx_vector_array_new_data(&out_arr, out_arr.len);
    return 0;
}

fn RegionBCallback(comptime has_prev: bool) type {
    return struct {
        fn call(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const cl: *const CompiledLayer = @ptrCast(@alignCast(payload.?));
            const want_n: usize = if (has_prev) 3 else 1;
            if (mlx.mlx_vector_array_size(in) != want_n) return -1;
            var a: [3]Array = @splat(.{ .ctx = null });
            defer for (a[0..want_n]) |x| {
                if (x.ctx != null) _ = mlx.mlx_array_free(x);
            };
            for (0..want_n) |idx| {
                a[idx] = mlx.mlx_array_new();
                mlx.check(mlx.mlx_vector_array_get(&a[idx], in, idx)) catch return -1;
            }
            const seq_len: c_int = mlx.getShape(a[0])[1];
            const po: ?Array = if (has_prev) a[1] else null;
            const pi: ?Array = if (has_prev) a[2] else null;
            var out = regionBEager(cl.m, cl.li, a[0], po, pi, seq_len) catch |err| {
                kit.log.err("[qwen4_hint8] compiled Region B trace failed at layer {d} M={d}: {s}\n", .{ cl.li, seq_len, @errorName(err) });
                return -1;
            };
            defer out.deinit();
            if (out.ab_all.ctx != null) {
                const out_arr = [_]Array{ out.h_next, out.pre_a_mixed, out.pre_a_inj, out.j_all, out.ab_all };
                res.* = mlx.mlx_vector_array_new_data(&out_arr, out_arr.len);
            } else {
                const out_arr = [_]Array{ out.h_next, out.pre_a_mixed, out.pre_a_inj, out.j_all, out.a_out, out.b_out };
                res.* = mlx.mlx_vector_array_new_data(&out_arr, out_arr.len);
            }
            return 0;
        }
    };
}

fn RegionCCallback(comptime has_prev: bool) type {
    return struct {
        fn call(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const cl: *const CompiledLayer = @ptrCast(@alignCast(payload.?));
            const want_n: usize = if (has_prev) 4 else 2;
            if (mlx.mlx_vector_array_size(in) != want_n) return -1;
            var a: [4]Array = @splat(.{ .ctx = null });
            defer for (a[0..want_n]) |x| {
                if (x.ctx != null) _ = mlx.mlx_array_free(x);
            };
            for (0..want_n) |idx| {
                a[idx] = mlx.mlx_array_new();
                mlx.check(mlx.mlx_vector_array_get(&a[idx], in, idx)) catch return -1;
            }
            const seq_len: c_int = mlx.getShape(a[0])[1];
            const po: ?Array = if (has_prev) a[1] else null;
            const pi: ?Array = if (has_prev) a[2] else null;
            const ang = if (has_prev) a[3] else a[1];
            var out = regionCEager(cl.m, cl.li, a[0], po, pi, ang, seq_len) catch |err| {
                kit.log.err("[qwen4_hint8] compiled Region C trace failed at layer {d} M={d}: {s}\n", .{ cl.li, seq_len, @errorName(err) });
                return -1;
            };
            defer out.deinit();
            const out_arr = [_]Array{
                out.h_next,
                out.pre_a_mixed,
                out.pre_a_inj,
                out.j_all,
                out.q_rope,
                out.k_rope,
                out.v_t,
                out.k_raw,
                out.q_idx,
            };
            res.* = mlx.mlx_vector_array_new_data(&out_arr, out_arr.len);
            return 0;
        }
    };
}

fn regionAttnJoinedEager(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
    kind: RegionAttnJoinedKind,
) !RegionBVOut {
    const s = m.s;
    const c = m.config;
    const ly = &m.layers[li];

    var h_cur = try cmm.cloneArr(h_in);
    errdefer cmm.freeArr(&h_cur);

    var pend: ?hc.HcPending = if (prev_out != null and prev_inj != null) blk_p: {
        var po = try cmm.cloneArr(prev_out.?);
        errdefer cmm.freeArr(&po);
        const pi = try cmm.cloneArr(prev_inj.?);
        break :blk_p .{ .out = po, .inj = pi };
    } else null;
    defer if (pend) |*pd| pd.deinit();

    var pre_a = try hc.hcReadPendingWithQuantOpts(c, &h_cur, &ly.hc_attn, m.ones_hidden, 1, seq_len, &pend, true, false, s);
    defer pre_a.deinit();

    const a_rot_opt: ?Array = if (pre_a.mixed_rot.ctx != null) pre_a.mixed_rot else null;
    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (a_rot_opt) |xr| try ac.seedRot(pre_a.mixed.ctx, seq_len, @intCast(c.hidden_size), xr);

    const jq = switch (kind) {
        .b_verify => &(ly.attn.linear.joined_qkvz orelse return error.MissingJoinedGdnWeight),
        .c_verify => &(ly.attn.full.joined_qkvi orelse return error.MissingJoinedAttnWeight),
    };
    const j_all = try h8l.matmul(pre_a.mixed, jq, &ac, s);
    errdefer _ = mlx.mlx_array_free(j_all);

    const mixed_out = pre_a.mixed;
    pre_a.mixed = .{ .ctx = null };
    const inj_out = pre_a.inj;
    pre_a.inj = .{ .ctx = null };
    return .{
        .h_next = h_cur,
        .pre_a_mixed = mixed_out,
        .pre_a_inj = inj_out,
        .j_all = j_all,
    };
}

fn RegionAttnJoinedCallback(comptime kind: RegionAttnJoinedKind, comptime has_prev: bool) type {
    return struct {
        fn call(res: *mlx.mlx_vector_array, in: mlx.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const cl: *const CompiledLayer = @ptrCast(@alignCast(payload.?));
            const want_n: usize = if (has_prev) 3 else 1;
            if (mlx.mlx_vector_array_size(in) != want_n) return -1;
            var a: [3]Array = @splat(.{ .ctx = null });
            defer for (a[0..want_n]) |x| {
                if (x.ctx != null) _ = mlx.mlx_array_free(x);
            };
            for (0..want_n) |idx| {
                a[idx] = mlx.mlx_array_new();
                mlx.check(mlx.mlx_vector_array_get(&a[idx], in, idx)) catch return -1;
            }
            const seq_len: c_int = mlx.getShape(a[0])[1];
            const po: ?Array = if (has_prev) a[1] else null;
            const pi: ?Array = if (has_prev) a[2] else null;
            var out = regionAttnJoinedEager(cl.m, cl.li, a[0], po, pi, seq_len, kind) catch |err| {
                kit.log.err("[qwen4_hint8] compiled Region verify ({s}) trace failed at layer {d} M={d}: {s}\n", .{ @tagName(kind), cl.li, seq_len, @errorName(err) });
                return -1;
            };
            defer out.deinit();
            const out_arr = [_]Array{ out.h_next, out.pre_a_mixed, out.pre_a_inj, out.j_all };
            res.* = mlx.mlx_vector_array_new_data(&out_arr, out_arr.len);
            return 0;
        }
    };
}

fn ensureCompiledClosure(
    entry: *CompiledModelEntry,
    slot_ptr: *mlx.mlx_closure,
    cb: *const fn (*mlx.mlx_vector_array, mlx.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
    cl: *CompiledLayer,
) !mlx.mlx_closure {
    _ = std.c.pthread_mutex_lock(&entry.mu);
    defer _ = std.c.pthread_mutex_unlock(&entry.mu);
    if (slot_ptr.ctx != null) return slot_ptr.*;
    const raw = mlx.mlx_closure_new_func_payload(cb, @ptrCast(cl), null);
    defer _ = mlx.mlx_closure_free(raw);
    try mlx.check(mlx.mlx_compile(slot_ptr, raw, false));
    return slot_ptr.*;
}

fn takeVecArray(vec: mlx.mlx_vector_array, idx: usize) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, vec, idx));
    return out;
}

/// Runs Region A (`hc_mlp + moe`: `(h, attn_out, pre_a_inj) -> (h_next, mlp_out, pre_m_inj)`),
/// using per-layer `mlx_compile(..., shapeless=false)` when `compileDecodeEnabled()` and eligible,
/// or falling back seamlessly to eager execution.
pub fn runRegionA(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    attn_out: Array,
    pre_a_inj: Array,
    seq_len: c_int,
) !RegionAOut {
    if (cmm.inMultiStreamGroup() or !compileDecodeEnabled() or !canCompileRegionA(m, li, h_in, attn_out, pre_a_inj, seq_len)) {
        return regionAEager(m, li, h_in, attn_out, pre_a_inj, seq_len);
    }
    const entry = try getOrCreateCompiledEntry(m);
    const cl = &entry.layers[li];
    const m_idx: usize = @intCast(seq_len - 1);
    const cls = try ensureCompiledClosure(entry, &cl.region_a[m_idx], &regionACallback, cl);

    const args = [_]Array{ h_in, attn_out, pre_a_inj };
    const in_vec = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    try mlx.check(mlx.mlx_closure_apply(&res, cls, in_vec));
    if (mlx.mlx_vector_array_size(res) != 3) return error.UnexpectedCompiledOutputCount;

    var out: RegionAOut = .{};
    errdefer out.deinit();
    out.h_next = try takeVecArray(res, 0);
    out.mlp_out = try takeVecArray(res, 1);
    out.pre_m_inj = try takeVecArray(res, 2);
    return out;
}

/// Runs Region B (`hc_attn + gdn_in_proj`: `(h[, prev_out, prev_inj]) -> (h_next, pre_a_mixed, pre_a_inj, j_all, ab_all | a_out, b_out)`),
/// using per-layer `mlx_compile(..., shapeless=false)` when `compileDecodeEnabled()` and eligible,
/// or falling back seamlessly to eager execution.
pub fn runRegionB(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) !RegionBOut {
    if (!compileDecodeEnabled() or !canCompileRegionB(m, li, h_in, prev_out, prev_inj, seq_len)) {
        return regionBEager(m, li, h_in, prev_out, prev_inj, seq_len);
    }
    const entry = try getOrCreateCompiledEntry(m);
    const cl = &entry.layers[li];
    const m_idx: usize = @intCast(seq_len - 1);
    const has_prev = (prev_out != null and prev_inj != null);
    const prev_idx: usize = if (has_prev) 1 else 0;
    const cb = if (has_prev) &RegionBCallback(true).call else &RegionBCallback(false).call;
    const cls = try ensureCompiledClosure(entry, &cl.region_b[prev_idx][m_idx], cb, cl);

    const in_vec = if (has_prev) blk_v: {
        const args = [_]Array{ h_in, prev_out.?, prev_inj.? };
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    } else blk_v: {
        const args = [_]Array{h_in};
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    };
    defer _ = mlx.mlx_vector_array_free(in_vec);

    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    try mlx.check(mlx.mlx_closure_apply(&res, cls, in_vec));
    const n_out = mlx.mlx_vector_array_size(res);
    if (n_out != 5 and n_out != 6) return error.UnexpectedCompiledOutputCount;

    var out: RegionBOut = .{};
    errdefer out.deinit();
    out.h_next = try takeVecArray(res, 0);
    out.pre_a_mixed = try takeVecArray(res, 1);
    out.pre_a_inj = try takeVecArray(res, 2);
    out.j_all = try takeVecArray(res, 3);
    if (n_out == 5) {
        out.ab_all = try takeVecArray(res, 4);
    } else {
        out.a_out = try takeVecArray(res, 4);
        out.b_out = try takeVecArray(res, 5);
    }
    return out;
}

/// Runs Region C (`hc_attn + attn_qkvi_prep`: `(h[, prev_out, prev_inj], shared_angles) -> (h_next, pre_a_mixed, pre_a_inj, j_all, q_rope, k_rope, v_t, k_raw, q_idx)`),
/// using per-layer `mlx_compile(..., shapeless=false)` when `compileDecodeEnabled()` and eligible,
/// or falling back seamlessly to eager execution.
pub fn runRegionC(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    shared_angles: ?Array,
    seq_len: c_int,
) !RegionCOut {
    if (!compileDecodeEnabled() or !canCompileRegionC(m, li, h_in, prev_out, prev_inj, shared_angles, seq_len)) {
        const ang = shared_angles orelse return error.MissingSharedAngles;
        return regionCEager(m, li, h_in, prev_out, prev_inj, ang, seq_len);
    }
    const entry = try getOrCreateCompiledEntry(m);
    const cl = &entry.layers[li];
    const m_idx: usize = @intCast(seq_len - 1);
    const has_prev = (prev_out != null and prev_inj != null);
    const prev_idx: usize = if (has_prev) 1 else 0;
    const cb = if (has_prev) &RegionCCallback(true).call else &RegionCCallback(false).call;
    const cls = try ensureCompiledClosure(entry, &cl.region_c[prev_idx][m_idx], cb, cl);

    const ang = shared_angles.?;
    const in_vec = if (has_prev) blk_v: {
        const args = [_]Array{ h_in, prev_out.?, prev_inj.?, ang };
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    } else blk_v: {
        const args = [_]Array{ h_in, ang };
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    };
    defer _ = mlx.mlx_vector_array_free(in_vec);

    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    try mlx.check(mlx.mlx_closure_apply(&res, cls, in_vec));
    if (mlx.mlx_vector_array_size(res) != 9) return error.UnexpectedCompiledOutputCount;

    var out: RegionCOut = .{};
    errdefer out.deinit();
    out.h_next = try takeVecArray(res, 0);
    out.pre_a_mixed = try takeVecArray(res, 1);
    out.pre_a_inj = try takeVecArray(res, 2);
    out.j_all = try takeVecArray(res, 3);
    out.q_rope = try takeVecArray(res, 4);
    out.k_rope = try takeVecArray(res, 5);
    out.v_t = try takeVecArray(res, 6);
    out.k_raw = try takeVecArray(res, 7);
    out.q_idx = try takeVecArray(res, 8);
    return out;
}

fn runRegionAttnJoined(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
    comptime kind: RegionAttnJoinedKind,
) !RegionBVOut {
    if (cmm.inMultiStreamGroup() or !compileDecodeEnabled() or !canCompileRegionAttnJoined(m, li, h_in, prev_out, prev_inj, seq_len, kind)) {
        return regionAttnJoinedEager(m, li, h_in, prev_out, prev_inj, seq_len, kind);
    }
    const entry = try getOrCreateCompiledEntry(m);
    const cl = &entry.layers[li];
    const m_idx: usize = @intCast(seq_len - 1);
    const has_prev = (prev_out != null and prev_inj != null);
    const prev_idx: usize = if (has_prev) 1 else 0;
    const cb = if (has_prev) &RegionAttnJoinedCallback(kind, true).call else &RegionAttnJoinedCallback(kind, false).call;
    const grid = switch (kind) {
        .b_verify => &cl.region_b_verify,
        .c_verify => &cl.region_c_verify,
    };
    const cls = try ensureCompiledClosure(entry, &grid[prev_idx][m_idx], cb, cl);

    const in_vec = if (has_prev) blk_v: {
        const args = [_]Array{ h_in, prev_out.?, prev_inj.? };
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    } else blk_v: {
        const args = [_]Array{h_in};
        break :blk_v mlx.mlx_vector_array_new_data(&args, args.len);
    };
    defer _ = mlx.mlx_vector_array_free(in_vec);

    var res = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(res);
    try mlx.check(mlx.mlx_closure_apply(&res, cls, in_vec));
    if (mlx.mlx_vector_array_size(res) != 4) return error.UnexpectedCompiledOutputCount;

    var out: RegionBVOut = .{};
    errdefer out.deinit();
    out.h_next = try takeVecArray(res, 0);
    out.pre_a_mixed = try takeVecArray(res, 1);
    out.pre_a_inj = try takeVecArray(res, 2);
    out.j_all = try takeVecArray(res, 3);
    return out;
}

/// Runs verify Region B (`hc_attn + joined_qkvz`: `(h[, prev_out, prev_inj]) -> (h_next, pre_a_mixed, pre_a_inj, j_all)`),
/// using per-layer `mlx_compile(..., shapeless=false)` when `compileDecodeEnabled()` and eligible.
pub fn runRegionBVerify(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) !RegionBVOut {
    return runRegionAttnJoined(m, li, h_in, prev_out, prev_inj, seq_len, .b_verify);
}

/// Runs verify Region C (`hc_attn + joined_qkvi`: `(h[, prev_out, prev_inj]) -> (h_next, pre_a_mixed, pre_a_inj, j_all)`),
/// using per-layer `mlx_compile(..., shapeless=false)` when `compileDecodeEnabled()` and eligible.
pub fn runRegionCVerify(
    m: *const load_mod.LoadedModel,
    li: usize,
    h_in: Array,
    prev_out: ?Array,
    prev_inj: ?Array,
    seq_len: c_int,
) !RegionCVOut {
    return runRegionAttnJoined(m, li, h_in, prev_out, prev_inj, seq_len, .c_verify);
}

const prewarm_eval_batch: usize = 8;

fn layerHasPrevPending(m: *const load_mod.LoadedModel, li: usize) bool {
    return li > 0 and m.layers[li].ple == null;
}

fn flushPrewarmRegionA(batch: *[prewarm_eval_batch]RegionAOut, count: *usize) void {
    const n = count.*;
    if (n == 0) return;
    var ev_buf: [prewarm_eval_batch * 3]Array = undefined;
    var ev_n: usize = 0;
    for (batch[0..n]) |ra| {
        ev_buf[ev_n] = ra.h_next;
        ev_buf[ev_n + 1] = ra.mlp_out;
        ev_buf[ev_n + 2] = ra.pre_m_inj;
        ev_n += 3;
    }
    syncArrs(ev_buf[0..ev_n]);
    for (batch[0..n]) |*ra| ra.deinit();
    count.* = 0;
}

fn flushPrewarmRegionBV(batch: *[prewarm_eval_batch]RegionBVOut, count: *usize) void {
    const n = count.*;
    if (n == 0) return;
    var ev_buf: [prewarm_eval_batch * 4]Array = undefined;
    var ev_n: usize = 0;
    for (batch[0..n]) |rv| {
        ev_buf[ev_n] = rv.h_next;
        ev_buf[ev_n + 1] = rv.pre_a_mixed;
        ev_buf[ev_n + 2] = rv.pre_a_inj;
        ev_buf[ev_n + 3] = rv.j_all;
        ev_n += 4;
    }
    syncArrs(ev_buf[0..ev_n]);
    for (batch[0..n]) |*rv| rv.deinit();
    count.* = 0;
}

fn flushPrewarmRegionB(batch: *[prewarm_eval_batch]RegionBOut, count: *usize) void {
    const n = count.*;
    if (n == 0) return;
    var ev_buf: [prewarm_eval_batch * 7]Array = undefined;
    var ev_n: usize = 0;
    for (batch[0..n]) |rb| {
        ev_buf[ev_n] = rb.h_next;
        ev_buf[ev_n + 1] = rb.pre_a_mixed;
        ev_buf[ev_n + 2] = rb.pre_a_inj;
        ev_buf[ev_n + 3] = rb.j_all;
        ev_buf[ev_n + 4] = rb.ab_all;
        ev_buf[ev_n + 5] = rb.a_out;
        ev_buf[ev_n + 6] = rb.b_out;
        ev_n += 7;
    }
    syncArrs(ev_buf[0..ev_n]);
    for (batch[0..n]) |*rb| rb.deinit();
    count.* = 0;
}

fn flushPrewarmRegionC(batch: *[prewarm_eval_batch]RegionCOut, count: *usize) void {
    const n = count.*;
    if (n == 0) return;
    var ev_buf: [prewarm_eval_batch * 9]Array = undefined;
    var ev_n: usize = 0;
    for (batch[0..n]) |rc| {
        ev_buf[ev_n] = rc.h_next;
        ev_buf[ev_n + 1] = rc.pre_a_mixed;
        ev_buf[ev_n + 2] = rc.pre_a_inj;
        ev_buf[ev_n + 3] = rc.j_all;
        ev_buf[ev_n + 4] = rc.q_rope;
        ev_buf[ev_n + 5] = rc.k_rope;
        ev_buf[ev_n + 6] = rc.v_t;
        ev_buf[ev_n + 7] = rc.k_raw;
        ev_buf[ev_n + 8] = rc.q_idx;
        ev_n += 9;
    }
    syncArrs(ev_buf[0..ev_n]);
    for (batch[0..n]) |*rc| rc.deinit();
    count.* = 0;
}

fn prewarmCompileBucket(
    m: *const load_mod.LoadedModel,
    seq_len: c_int,
    all_layers: bool,
    warm_forward_bc: bool,
    s: Stream,
) usize {
    const hc_cnt: c_int = @intCast(m.config.hc_count);
    const hidden: c_int = @intCast(m.config.hidden_size);

    var h_dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h_dummy);
    var attn_dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_dummy);
    var inj_dummy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inj_dummy);
    var angles_dummy: Array = .{ .ctx = null };
    defer cmm.freeArr(&angles_dummy);

    mlx.check(mlx.mlx_zeros(&h_dummy, &[_]c_int{ 1, seq_len, hc_cnt * hidden }, 3, .bfloat16, s)) catch |e| {
        kit.log.warn("[qwen4_hint8] compile-decode prewarm alloc failed (M={d}): {s}\n", .{ seq_len, @errorName(e) });
        return 0;
    };
    mlx.check(mlx.mlx_zeros(&attn_dummy, &[_]c_int{ 1, seq_len, hidden }, 3, .bfloat16, s)) catch |e| {
        kit.log.warn("[qwen4_hint8] compile-decode prewarm alloc failed (M={d}): {s}\n", .{ seq_len, @errorName(e) });
        return 0;
    };
    mlx.check(mlx.mlx_zeros(&inj_dummy, &[_]c_int{ 1, seq_len, hc_cnt, 1 }, 4, .bfloat16, s)) catch |e| {
        kit.log.warn("[qwen4_hint8] compile-decode prewarm alloc failed (M={d}): {s}\n", .{ seq_len, @errorName(e) });
        return 0;
    };
    if (warm_forward_bc and m.config.head_dim == 256) {
        const rd = m.config.rotaryDims();
        if (rd == 32 or rd == 64 or rd == 128 or rd == 256) {
            angles_dummy = qk_norm_rope.ropeAngleRows(
                s,
                @intCast(rd),
                .{ .value = m.config.rope_theta, .has_value = true },
                .{ .ctx = null },
                0,
                seq_len,
                m.allocator,
                1.0,
                1.0,
            ) catch .{ .ctx = null };
        }
    }
    syncArrs(&.{ h_dummy, attn_dummy, inj_dummy, angles_dummy });

    var warmed_count: usize = 0;

    // 1. Region A (`hc_mlp + moe`)
    {
        var a_batch: [prewarm_eval_batch]RegionAOut = @splat(.{});
        var a_n: usize = 0;
        defer for (a_batch[0..a_n]) |*ra| ra.deinit();

        for (0..m.layers.len) |li| {
            if (!canCompileRegionA(m, li, h_dummy, attn_dummy, inj_dummy, seq_len)) continue;
            if (runRegionA(m, li, h_dummy, attn_dummy, inj_dummy, seq_len)) |reg_a_val| {
                a_batch[a_n] = reg_a_val;
                a_n += 1;
                warmed_count += 1;
                if (a_n == prewarm_eval_batch) flushPrewarmRegionA(&a_batch, &a_n);
                if (!all_layers) break;
            } else |e| {
                kit.log.warn("[qwen4_hint8] compile-decode prewarm Region A failed at layer {d} M={d}: {s}\n", .{ li, seq_len, @errorName(e) });
                if (!all_layers) break;
            }
        }
        flushPrewarmRegionA(&a_batch, &a_n);
    }

    // 2. Region B-verify & Region C-verify (`hc_attn + joined_{qkvz,qkvi}`), using each layer's real `has_prev`.
    {
        var v_batch: [prewarm_eval_batch]RegionBVOut = @splat(.{});
        var v_n: usize = 0;
        defer for (v_batch[0..v_n]) |*rv| rv.deinit();

        var warmed_bv_noprev = false;
        var warmed_bv_prev = false;
        var warmed_cv_noprev = false;
        var warmed_cv_prev = false;

        for (0..m.layers.len) |li| {
            const has_prev = layerHasPrevPending(m, li);
            const po_opt: ?Array = if (has_prev) attn_dummy else null;
            const pi_opt: ?Array = if (has_prev) inj_dummy else null;
            switch (m.layers[li].attn) {
                .linear => {
                    const need_bv = all_layers or (if (has_prev) !warmed_bv_prev else !warmed_bv_noprev);
                    if (!need_bv or !canCompileRegionBVerify(m, li, h_dummy, po_opt, pi_opt, seq_len)) continue;
                    if (runRegionBVerify(m, li, h_dummy, po_opt, pi_opt, seq_len)) |rbv_val| {
                        v_batch[v_n] = rbv_val;
                        v_n += 1;
                        warmed_count += 1;
                        if (has_prev) warmed_bv_prev = true else warmed_bv_noprev = true;
                        if (v_n == prewarm_eval_batch) flushPrewarmRegionBV(&v_batch, &v_n);
                    } else |_| {}
                },
                .full => {
                    const need_cv = all_layers or (if (has_prev) !warmed_cv_prev else !warmed_cv_noprev);
                    if (!need_cv or !canCompileRegionCVerify(m, li, h_dummy, po_opt, pi_opt, seq_len)) continue;
                    if (runRegionCVerify(m, li, h_dummy, po_opt, pi_opt, seq_len)) |rcv_val| {
                        v_batch[v_n] = rcv_val;
                        v_n += 1;
                        warmed_count += 1;
                        if (has_prev) warmed_cv_prev = true else warmed_cv_noprev = true;
                        if (v_n == prewarm_eval_batch) flushPrewarmRegionBV(&v_batch, &v_n);
                    } else |_| {}
                },
            }
        }
        flushPrewarmRegionBV(&v_batch, &v_n);
    }

    // 3. Region B & Region C (`model.forward` single-slot decode & post-prefill `S=1` tail).
    if (warm_forward_bc) {
        const ang_opt: ?Array = if (angles_dummy.ctx != null) angles_dummy else null;
        var b_batch: [prewarm_eval_batch]RegionBOut = @splat(.{});
        var b_n: usize = 0;
        defer for (b_batch[0..b_n]) |*rb| rb.deinit();
        var c_batch: [prewarm_eval_batch]RegionCOut = @splat(.{});
        var c_n: usize = 0;
        defer for (c_batch[0..c_n]) |*rc| rc.deinit();

        for (0..m.layers.len) |li| {
            const has_prev = layerHasPrevPending(m, li);
            const po_opt: ?Array = if (has_prev) attn_dummy else null;
            const pi_opt: ?Array = if (has_prev) inj_dummy else null;
            switch (m.layers[li].attn) {
                .linear => {
                    if (!canCompileRegionB(m, li, h_dummy, po_opt, pi_opt, seq_len)) continue;
                    if (runRegionB(m, li, h_dummy, po_opt, pi_opt, seq_len)) |rb_val| {
                        b_batch[b_n] = rb_val;
                        b_n += 1;
                        warmed_count += 1;
                        if (b_n == prewarm_eval_batch) flushPrewarmRegionB(&b_batch, &b_n);
                    } else |_| {}
                },
                .full => {
                    if (!canCompileRegionC(m, li, h_dummy, po_opt, pi_opt, ang_opt, seq_len)) continue;
                    if (runRegionC(m, li, h_dummy, po_opt, pi_opt, ang_opt, seq_len)) |rc_val| {
                        c_batch[c_n] = rc_val;
                        c_n += 1;
                        warmed_count += 1;
                        if (c_n == prewarm_eval_batch) flushPrewarmRegionC(&c_batch, &c_n);
                    } else |_| {}
                },
            }
        }
        flushPrewarmRegionB(&b_batch, &b_n);
        flushPrewarmRegionC(&c_batch, &c_n);

        // Warm `qsaPrepIdxQ` for Region C's 4-head `q_idx` width (`n_idx * idx_hd = 512`, distinct from eager 640)
        // so the post-prefill `S=1` pass incurs zero cold Metal PSO compile.
        if (seq_len == 1) {
            const n_idx: c_int = @intCast(m.config.indexer_n_heads);
            const idx_hd: c_int = @intCast(m.config.indexer_head_dim);
            const rope_dims: c_int = @intCast(m.config.rotaryDims());
            if (n_idx == 4 and idx_hd == 128 and (rope_dims == 64 or rope_dims == 0)) {
                for (m.layers) |*ly| {
                    if (ly.attn != .full) continue;
                    const aw = &ly.attn.full;
                    const qnorm_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
                    if (qnorm_dt == .bfloat16 or qnorm_dt == .float32 or qnorm_dt == .float16) {
                        var q_idx_pw = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(q_idx_pw);
                        if (mlx.check(mlx.mlx_zeros(&q_idx_pw, &[_]c_int{ 1, 1, n_idx * idx_hd }, 3, .bfloat16, s))) |_| {
                            const pos0 = [_]i32{0};
                            const pos_arr = mlx.mlx_array_new_data(&pos0, &[_]c_int{1}, 1, .int32);
                            defer _ = mlx.mlx_array_free(pos_arr);
                            if (tnx.qsa.qsaPrepIdxQ(q_idx_pw, aw.idx_q_norm, pos_arr, 1, rope_dims, m.config.rope_theta, m.config.rms_norm_eps, s)) |qr_pw| {
                                defer _ = mlx.mlx_array_free(qr_pw);
                                syncArr(qr_pw);
                            } else |_| {}
                        } else |_| {}
                    }
                    break;
                }
            }
        }
    }

    return warmed_count;
}

/// Prewarms compiled decode/verify closures at startup so `MLX_SERVE_QWEN4_COMPILE_DECODE=1` incurs
/// zero cold compile spikes on the post-prefill `S=1` pass (all layers of `M=1` Region A/B/C/BV/CV)
/// and minimal warmup latency during decode. When `MLX_SERVE_QWEN4_COMPILE_PREWARM_ALL=1`, pre-compiles
/// all layers across hot decode/verify buckets (`M in {1..16, 24, 32}`).
/// Clears MLX's temporary buffer cache afterwards without disturbing `wide_reserve` slabs.
pub fn prewarmCompileDecode(m: *const load_mod.LoadedModel, s: Stream) void {
    if (!compileDecodeEnabled() or mlx.noGpuBackend() or !mlx.streamIsGpu(s)) return;
    if (m.layers.len == 0) return;

    const t0 = monoNs();
    const prewarm_all = compilePrewarmAllEnabled();
    var total_warmed: usize = 0;

    // Always prewarm all layers of `M=1` (`RegionA`, `RegionB`, `RegionC`, `RegionBVerify`, `RegionCVerify`)
    // so the post-prefill `S=1` pass inside prompt evaluation never triggers lazy `mlx_compile` traces.
    total_warmed += prewarmCompileBucket(m, 1, true, true, s);

    if (prewarm_all) {
        for ([_]c_int{ 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32 }) |seq_len| {
            total_warmed += prewarmCompileBucket(m, seq_len, true, false, s);
        }
    } else {
        for ([_]c_int{ 2, 3, 4, 5, 6, 7, 8, 16 }) |seq_len| {
            total_warmed += prewarmCompileBucket(m, seq_len, false, false, s);
        }
    }

    if (total_warmed > 0) {
        mlx.check(mlx.mlx_synchronize(s)) catch |e| {
            kit.log.warn("[qwen4_hint8] compile-decode prewarm synchronize failed: {s}\n", .{@errorName(e)});
        };
        // Release temporary small decode buffers from MLX's BufferCache so the first 16K prefill starts
        // with the exact same clean cache state as `COMPILE_DECODE=0` (`wide_reserve` slabs are immune).
        _ = mlx.mlx_clear_cache();
        const elapsed_ms = @as(f64, @floatFromInt(@max(@as(i64, 0), monoNs() - t0))) / 1e6;
        if (prewarm_all) {
            kit.log.info(
                "[qwen4_hint8] prewarmed compile-decode ALL layers ({d} closures, M={{1..16,24,32}}, {d:.1} ms)\n",
                .{ total_warmed, elapsed_ms },
            );
        } else {
            kit.log.info(
                "[qwen4_hint8] prewarmed compile-decode ({d} closures, M=1 all-layers + M={{2..8,16}} PSOs, {d:.1} ms)\n",
                .{ total_warmed, elapsed_ms },
            );
        }
    }
}

/// Startup prewarm entrypoint for model-level compiled decode graphs.
pub fn prewarmIfEnabled(m: *const load_mod.LoadedModel, s: Stream) void {
    prewarmCompileDecode(m, s);
}

fn finishGdnDecodeOutLocal(
    c: *const cfg_mod.Config,
    gw: *const gdn.GdnWeights,
    sc: *const gdn.GdnScratch,
    y_val: Array,
    pre_z: Array,
    pre_z_off: c_int,
    pre_z_stride: c_int,
    hv: c_int,
    dv: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    if (dv == 128 and @rem(hv, 2) == 0 and h8l.preRotatedEligible(&gw.out_proj, seq_len, s)) {
        const y_dt = mlx.mlx_array_dtype(y_val);
        const out_dt: mlx.mlx_dtype = if (y_dt == .float32) .bfloat16 else y_dt;
        const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, seq_len);
        const x_rot = try tnx.qwen4.epilogue.gdnNormGateRot(y_val, pre_z, pre_z_off, pre_z_stride, gw.norm_w, c.rms_norm_eps, hv, dv, seq_len, xrot_dt, s);
        defer _ = mlx.mlx_array_free(x_rot);
        return try h8l.matmulWithPreRotated(x_rot, &gw.out_proj, 1, seq_len, out_dt, s);
    }
    if (try gdn_fused.gdnNormGateFused(s, y_val, pre_z, pre_z_off, pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, 1, seq_len)) |flat| {
        defer _ = mlx.mlx_array_free(flat);
        return try h8l.matmul(flat, &gw.out_proj, null, s);
    }
    return error.GdnDecodeEpilogueFailed;
}

fn makeGdnSeqConfigLocal(
    seq_len: c_int,
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    in_dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
    out_dt: mlx.mlx_dtype,
    route: gdn_kernels.GdnRoute,
) !mlx.mlx_fast_metal_kernel_config {
    const kcfg = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);
    const y_shape = [_]c_int{ 1, seq_len, hv, dv };
    const st_shape = [_]c_int{ 1, hv, dv, dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &y_shape, 4, out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(kcfg, &st_shape, 4, st_dt));
    try gdn_kernels.gdnSetGrid(kcfg, route, dv, hv, 1);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "InT", in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "StT", st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(kcfg, "OutT", out_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dk", dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Dv", dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hk", hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(kcfg, "Hv", hv));
    return kcfg;
}

fn computeGdnGateLocal(a_log: Array, a_proj: Array, dt_bias: Array, out_dtype: mlx.mlx_dtype, s: Stream) !Array {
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

/// Runs the stateful GDN cache/recurrence/out_proj tail using Region B's pre-projected tensors (`M <= 32`).
pub fn gdnFromPreProj(
    m: *load_mod.LoadedModel,
    li: usize,
    reg_b: *const RegionBOut,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    seq_len: c_int,
) !Array {
    const s = m.s;
    const c = m.config;
    const gw = &m.layers[li].attn.linear;
    const layer_u32: u32 = @intCast(li);
    // Compiled paths can fail after replacing only conv state; invalidate stale handle identities on
    // every error just as the eager GDN path does, including failures before the ssm state is saved.
    errdefer m.gdn_scratch.invalidateBatLayer(layer_u32);
    try gdn.ensureScratch(c, &m.gdn_scratch, s);
    const sc = &m.gdn_scratch;

    const hk: c_int = @intCast(c.linear_num_key_heads);
    const hv: c_int = @intCast(c.linear_num_value_heads);
    const dk: c_int = @intCast(c.linear_key_head_dim);
    const dv: c_int = @intCast(c.linear_value_head_dim);
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const conv_dim: c_int = key_dim * 2 + value_dim;
    const kernel: c_int = @intCast(c.linear_conv_kernel_dim);
    const nkeep: c_int = kernel - 1;
    const st3 = [_]c_int{ 1, 1, 1 };

    const pre_qkv = reg_b.j_all;
    const pre_qkv_stride = conv_dim + value_dim;
    const pre_z = reg_b.j_all;
    const pre_z_off = conv_dim;
    const pre_z_stride = conv_dim + value_dim;
    const use_ab_all = reg_b.ab_all.ctx != null;
    const pre_a = if (use_ab_all) reg_b.ab_all else reg_b.a_out;
    const pre_b = if (use_ab_all) reg_b.ab_all else reg_b.b_out;
    const pre_a_off: c_int = 0;
    const pre_b_off: c_int = if (use_ab_all) hv else 0;
    const pre_ab_stride: c_int = if (use_ab_all) 2 * hv else hv;

    const qkv_dt = mlx.mlx_array_dtype(pre_qkv);
    const state_dt: mlx.mlx_dtype = if (c.ssm_state_f32) .float32 else .bfloat16;

    const conv_in_raw = cache_ops.state(cache, layer_u32, .conv);
    var conv_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_in);
    if (conv_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, .{ .ctx = conv_in_raw.ctx }));
    } else if (sc.conv_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&conv_in, sc.conv_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&conv_in, &[_]c_int{ 1, nkeep, conv_dim }, 3, .bfloat16, s));
    }

    const ssm_in_raw = cache_ops.state(cache, layer_u32, .ssm);
    var ssm_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_in);
    if (ssm_in_raw.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, .{ .ctx = ssm_in_raw.ctx }));
    } else if (sc.ssm_zero_init.ctx != null) {
        try mlx.check(mlx.mlx_array_set(&ssm_in, sc.ssm_zero_init));
    } else {
        try mlx.check(mlx.mlx_zeros(&ssm_in, &[_]c_int{ 1, hv, dv, dk }, 4, state_dt, s));
    }

    const a_log_use = if (gw.a_log_bf16.ctx != null) gw.a_log_bf16 else gw.a_log;
    if (gdn.gdnDecode1DispEnabled() and mlx.streamIsGpu(s) and seq_len >= 1 and seq_len <= 16 and
        kernel == 4 and dk == 128 and dv == 128 and @rem(hv, 2) == 0 and hv >= 2 and @rem(hv, hk) == 0 and
        @rem(conv_dim, 4) == 0 and @rem(pre_qkv_stride, 4) == 0 and @rem(pre_z_off, 4) == 0 and @rem(pre_z_stride, 4) == 0 and
        (qkv_dt == .bfloat16 or qkv_dt == .float16) and
        mlx.mlx_array_dtype(pre_z) == qkv_dt and mlx.mlx_array_dtype(pre_a) == qkv_dt and mlx.mlx_array_dtype(pre_b) == qkv_dt and
        mlx.mlx_array_dtype(conv_in) == qkv_dt and mlx.mlx_array_dtype(gw.conv1d_w) == qkv_dt and
        mlx.mlx_array_dtype(a_log_use) == qkv_dt and mlx.mlx_array_dtype(gw.dt_bias) == qkv_dt and
        h8l.preRotatedEligible(&gw.out_proj, seq_len, s))
    {
        const xrot_dt = h8l.preRotatedDtype(&gw.out_proj, seq_len);
        const out_dt: mlx.mlx_dtype = if (qkv_dt == .float32) .bfloat16 else qkv_dt;
        var d1 = try tnx.qwen4.epilogue.gdnDecodeSingleDispatch(
            pre_qkv,
            pre_a,
            pre_b,
            pre_ab_stride,
            pre_a_off,
            pre_b_off,
            pre_z,
            pre_z_off,
            pre_z_stride,
            conv_in,
            ssm_in,
            gw.conv1d_w,
            a_log_use,
            gw.dt_bias,
            sc.q_scale,
            sc.k_scale,
            gw.norm_w,
            c.rms_norm_eps,
            hk,
            hv,
            dk,
            dv,
            seq_len,
            xrot_dt,
            s,
        );
        defer d1.deinit();
        const v_sc = cache_ops.set_state(cache, layer_u32, .conv, .{ .ctx = d1.conv_state.ctx });
        if (!v_sc.isOk()) return error.CacheStateUpdateFailed;
        const v_ss = cache_ops.set_state(cache, layer_u32, .ssm, .{ .ctx = d1.ssm_state.ctx });
        if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
        m.gdn_scratch.invalidateBatLayer(layer_u32);
        return try h8l.matmulWithPreRotated(d1.x_rot, &gw.out_proj, 1, seq_len, out_dt, s);
    }

    if (seq_len == 1 and c.ssm_state_f32) {
        var qkv_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qkv_s);
        try mlx.check(mlx.mlx_slice(&qkv_s, pre_qkv, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, 1, conv_dim }, 3, &st3, 3, s));
        var z_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_s);
        try mlx.check(mlx.mlx_slice(&z_s, pre_z, &[_]c_int{ 0, 0, pre_z_off }, 3, &[_]c_int{ 1, 1, pre_z_off + value_dim }, 3, &st3, 3, s));
        var a_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_s);
        try mlx.check(mlx.mlx_slice(&a_s, pre_a, &[_]c_int{ 0, 0, pre_a_off }, 3, &[_]c_int{ 1, 1, pre_a_off + hv }, 3, &st3, 3, s));
        var b_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_s);
        try mlx.check(mlx.mlx_slice(&b_s, pre_b, &[_]c_int{ 0, 0, pre_b_off }, 3, &[_]c_int{ 1, 1, pre_b_off + hv }, 3, &st3, 3, s));
        const dec_in = gdn_dec.Inputs{
            .qkv = qkv_s,
            .z = z_s,
            .a = a_s,
            .b = b_s,
            .conv_state = conv_in,
            .ssm_state = ssm_in,
            .conv_w = gw.conv1d_w,
            .A_log = a_log_use,
            .dt_bias = gw.dt_bias,
            .q_scale = sc.q_scale,
            .k_scale = sc.k_scale,
            .norm_w = gw.norm_w,
            .eps = sc.eps_arr,
            .signs = .{ .ctx = null },
        };
        if (try gdn_dec.recur(.{ .hk = hk, .hv = hv, .dk = dk, .dv = dv }, dec_in, s)) |rec| {
            defer _ = mlx.mlx_array_free(rec.y);
            defer _ = mlx.mlx_array_free(rec.conv_state);
            defer _ = mlx.mlx_array_free(rec.ssm_state);
            const v_sc = cache_ops.set_state(cache, layer_u32, .conv, .{ .ctx = rec.conv_state.ctx });
            if (!v_sc.isOk()) return error.CacheStateUpdateFailed;
            const v_ss = cache_ops.set_state(cache, layer_u32, .ssm, .{ .ctx = rec.ssm_state.ctx });
            if (!v_ss.isOk()) return error.CacheStateUpdateFailed;
            m.gdn_scratch.invalidateBatLayer(layer_u32);
            return finishGdnDecodeOutLocal(c, gw, sc, rec.y, pre_z, pre_z_off, pre_z_stride, hv, dv, seq_len, s);
        }
    }

    var q_scaled: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_scaled);
    var k_scaled: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_scaled);
    var v_heads: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_heads);
    var g_arr: Array = .{ .ctx = null };
    defer cmm.freeArr(&g_arr);
    var beta: Array = .{ .ctx = null };
    defer cmm.freeArr(&beta);
    var next_conv: Array = .{ .ctx = null };
    defer cmm.freeArr(&next_conv);

    var fused_prework = false;
    if (try gdn_fused.gdnPreworkFused(s, .{
        .qkv = pre_qkv,
        .qkv_off = 0,
        .qkv_stride = pre_qkv_stride,
        .b = pre_b,
        .b_off = pre_b_off,
        .b_stride = pre_ab_stride,
        .a = pre_a,
        .a_off = pre_a_off,
        .a_stride = pre_ab_stride,
        .A_log = gw.a_log,
        .dt_bias = gw.dt_bias,
        .conv_state = conv_in,
        .conv_w = gw.conv1d_w,
        .q_scale = sc.q_scale,
        .k_scale = sc.k_scale,
        .qk_eps = c.rms_norm_eps,
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .seq = seq_len,
        .batch = 1,
        .gate = true,
        .g_dtype = .float32,
    })) |pre| {
        q_scaled = pre.q;
        k_scaled = pre.k;
        v_heads = pre.v;
        next_conv = pre.conv_state;
        g_arr = pre.g;
        beta = pre.beta;
        fused_prework = true;
    } else {
        var qkv_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qkv_s);
        try mlx.check(mlx.mlx_slice(&qkv_s, pre_qkv, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_len, conv_dim }, 3, &st3, 3, s));
        var a_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_s);
        try mlx.check(mlx.mlx_slice(&a_s, pre_a, &[_]c_int{ 0, 0, pre_a_off }, 3, &[_]c_int{ 1, seq_len, pre_a_off + hv }, 3, &st3, 3, s));
        var b_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_s);
        try mlx.check(mlx.mlx_slice(&b_s, pre_b, &[_]c_int{ 0, 0, pre_b_off }, 3, &[_]c_int{ 1, seq_len, pre_b_off + hv }, 3, &st3, 3, s));

        const parts = [_]Array{ conv_in, qkv_s };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var cat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));

        {
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, cat, &[_]c_int{ 0, seq_len, 0 }, 3, &[_]c_int{ 1, seq_len + nkeep, conv_dim }, 3, &st3, 3, s));
            next_conv = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_contiguous(&next_conv, tail, true, s));
        }

        var conv_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_raw);
        try mlx.check(mlx.mlx_conv1d(&conv_raw, cat, gw.conv1d_w, 1, 0, 1, conv_dim, s));
        const conv_out = try cmm.silu(conv_raw, s);
        defer _ = mlx.mlx_array_free(conv_out);

        var q_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_flat);
        try mlx.check(mlx.mlx_slice(&q_flat, conv_out, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_len, key_dim }, 3, &st3, 3, s));
        var k_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_flat);
        try mlx.check(mlx.mlx_slice(&k_flat, conv_out, &[_]c_int{ 0, 0, key_dim }, 3, &[_]c_int{ 1, seq_len, key_dim * 2 }, 3, &st3, 3, s));
        var v_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_flat);
        try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &[_]c_int{ 0, 0, key_dim * 2 }, 3, &[_]c_int{ 1, seq_len, conv_dim }, 3, &st3, 3, s));

        var q_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_heads);
        var k_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_heads);
        v_heads = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&q_heads, q_flat, &[_]c_int{ 1, seq_len, hk, dk }, 4, s));
        try mlx.check(mlx.mlx_reshape(&k_heads, k_flat, &[_]c_int{ 1, seq_len, hk, dk }, 4, s));
        try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &[_]c_int{ 1, seq_len, hv, dv }, 4, s));

        const q_norm = try cmm.rmsNorm(q_heads, sc.ones_dk, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(q_norm);
        const k_norm = try cmm.rmsNorm(k_heads, sc.ones_dk, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(k_norm);
        q_scaled = mlx.mlx_array_new();
        k_scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&q_scaled, q_norm, sc.q_scale, s));
        try mlx.check(mlx.mlx_multiply(&k_scaled, k_norm, sc.k_scale, s));

        g_arr = try computeGdnGateLocal(gw.a_log, a_s, gw.dt_bias, .float32, s);
        beta = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_sigmoid(&beta, b_s, s));
    }

    const v_save_conv = cache_ops.set_state(cache, layer_u32, .conv, .{ .ctx = next_conv.ctx });
    if (!v_save_conv.isOk()) return error.CacheStateUpdateFailed;

    const gdn_in_dt = mlx.mlx_array_dtype(q_scaled);
    const gdn_in_bytes: usize = mlx.mlx_array_itemsize(q_scaled);
    const gdn_state_dt = mlx.mlx_array_dtype(ssm_in);
    const gdn_out_dt: mlx.mlx_dtype = if (gdn_in_dt == .float16) .float16 else .bfloat16;

    const T_scalar = mlx.mlx_array_new_int(seq_len);
    defer _ = mlx.mlx_array_free(T_scalar);
    const blocked_tb: ?u32 = if (gdn_kernels.gdnBlockedEnabled() and gdn_kernels.gdnBlockedEligible(seq_len, dk, dv, hk, hv))
        gdn_kernels.gdnBlockTFor(gdn_kernels.GDN_BLOCK_T, dk, gdn_in_bytes)
    else
        null;
    const route: gdn_kernels.GdnRoute = if (blocked_tb == null) .stock else if (gdn_kernels.gdnPipelinedEnabled("qwen4_exp")) .pipelined else .blocked;
    const kcfg = try makeGdnSeqConfigLocal(seq_len, hk, hv, dk, dv, gdn_in_dt, gdn_state_dt, gdn_out_dt, route);
    defer _ = mlx.mlx_fast_metal_kernel_config_free(kcfg);

    const ins = [_]Array{ q_scaled, k_scaled, v_heads, g_arr, beta, ssm_in, T_scalar };
    const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    const gdn_kernel = try gdn_kernels.gdnRouteKernel(route, blocked_tb orelse 0, false);
    var out_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(out_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, gdn_kernel, in_vec, kcfg, s));
    if (mlx.mlx_vector_array_size(out_vec) != 2) return error.MetalKernelBadOutputCount;

    const y_bthd = try takeVecArray(out_vec, 0);
    defer _ = mlx.mlx_array_free(y_bthd);
    const new_ssm = try takeVecArray(out_vec, 1);
    defer _ = mlx.mlx_array_free(new_ssm);

    const v_save_ssm = cache_ops.set_state(cache, layer_u32, .ssm, .{ .ctx = new_ssm.ctx });
    if (!v_save_ssm.isOk()) return error.CacheStateUpdateFailed;
    m.gdn_scratch.invalidateBatLayer(layer_u32);

    if (fused_prework) {
        if (try gdn_fused.gdnNormGateFused(s, y_bthd, pre_z, pre_z_off, pre_z_stride, gw.norm_w, sc.eps_arr, false, hv, dv, 1, seq_len)) |flat| {
            defer _ = mlx.mlx_array_free(flat);
            return try h8l.matmul(flat, &gw.out_proj, null, s);
        }
    }

    var z_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_s);
    try mlx.check(mlx.mlx_slice(&z_s, pre_z, &[_]c_int{ 0, 0, pre_z_off }, 3, &[_]c_int{ 1, seq_len, pre_z_off + value_dim }, 3, &st3, 3, s));
    var z_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_heads);
    try mlx.check(mlx.mlx_reshape(&z_heads, z_s, &[_]c_int{ 1, seq_len, hv, dv }, 4, s));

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
    try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &[_]c_int{ 1, seq_len, value_dim }, 3, s));
    return try h8l.matmul(out_flat, &gw.out_proj, null, s);
}

fn concatSeqLocal(a: Array, b: Array, axis: c_int, s: Stream) !Array {
    if (a.ctx == null) return try cmm.cloneArr(b);
    const parts = [_]Array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

/// Regression entry for the GPU test coordinator; no model files or compiled decode graph required.
/// Exercises the stateful tail called by compiled decode against eager QSA at hist=13 -> offset=5.
pub fn runQsaPendingRewindRegression(s: Stream) !void {
    const testing = std.testing;
    const helper = struct {
        fn sliceRows(arr: Array, first: c_int, end: c_int, col_first: c_int, col_end: c_int, st: Stream) !Array {
            var result = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result);
            try mlx.check(mlx.mlx_slice(&result, arr, &[_]c_int{ 0, first, col_first }, 3, &[_]c_int{ 1, end, col_end }, 3, &[_]c_int{ 1, 1, 1 }, 3, st));
            return result;
        }

        fn equalArrays(expected: Array, actual: Array, st: Stream) !void {
            try std.testing.expectEqual(expected.ctx == null, actual.ctx == null);
            if (expected.ctx == null) return;
            try std.testing.expectEqualSlices(c_int, mlx.getShape(expected), mlx.getShape(actual));
            try std.testing.expectEqual(mlx.mlx_array_dtype(expected), mlx.mlx_array_dtype(actual));
            var eq_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq_arr);
            var all_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(all_arr);
            try mlx.check(mlx.mlx_equal(&eq_arr, expected, actual, st));
            try mlx.check(mlx.mlx_all(&all_arr, eq_arr, false, st));
            try mlx.check(mlx.mlx_array_eval(all_arr));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, all_arr));
            try std.testing.expect(same);
        }

        fn equalHistory(expected: *const attn.QsaSlotLayer, actual: *const attn.QsaSlotLayer, st: Stream) !void {
            try std.testing.expectEqual(expected.hist_len, actual.hist_len);
            try std.testing.expectEqual(expected.pooledCount(), actual.pooledCount());
            try std.testing.expectEqual(@as(usize, 0), actual.pending_k_len);
            try std.testing.expectEqual(@as(c_int, 0), actual.pending_k_toks);
            const expected_pool = try expected.pooledView(st);
            defer _ = mlx.mlx_array_free(expected_pool);
            const actual_pool = try actual.pooledView(st);
            defer _ = mlx.mlx_array_free(actual_pool);
            try equalArrays(expected_pool, actual_pool, st);
            try equalArrays(expected.raw_tail, actual.raw_tail, st);
            try equalArrays(expected.prev_block_raw, actual.prev_block_raw, st);
        }
    };
    var cfg: cfg_mod.Config = .{};
    cfg.head_dim = 256;
    cfg.partial_rotary_factor = 0.25;
    cfg.indexer_n_heads = 4;
    cfg.indexer_head_dim = 128;
    cfg.indexer_budget = 64;
    cfg.indexer_compress_ratio = 4;

    const idx_w: c_int = 640;
    var data: [13 * 640]f32 = undefined;
    for (&data, 0..) |*value, i| value.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + i / 640 * 19) % 251)) - 125)) / 128.0;
    const qk_f32 = mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 13, idx_w }, 3, .float32);
    defer _ = mlx.mlx_array_free(qk_f32);
    var qk_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qk_all);
    try mlx.check(mlx.mlx_astype(&qk_all, qk_f32, .bfloat16, s));
    var norm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm);
    try mlx.check(mlx.mlx_ones(&norm, &[_]c_int{128}, 1, .bfloat16, s));
    // Only the indexer norm is used in exact-dense mode; these weights borrow `norm`.
    const aw: attn.FullAttnWeights = .{
        .q_proj = .{ .bf16 = .{ .ctx = null } },
        .k_proj = .{ .bf16 = .{ .ctx = null } },
        .v_proj = .{ .bf16 = .{ .ctx = null } },
        .o_proj = .{ .bf16 = .{ .ctx = null } },
        .idx_qk = .{ .bf16 = .{ .ctx = null } },
        .q_norm = .{ .ctx = null },
        .k_norm = .{ .ctx = null },
        .idx_q_norm = norm,
        .idx_k_norm = norm,
    };
    // Cross the dense threshold, defer partial sparse blocks, then flush
    // before a handoff to the speculative path at every possible remainder.
    for ([_]bool{false, true}) |use_row| {
        for (0..4) |remainder| {
            var small = cfg;
            small.indexer_budget = 4;
            var direct: attn.QsaSlotLayer = .{};
            defer direct.deinit();
            var delayed: attn.QsaSlotLayer = .{};
            defer delayed.deinit();
            for (0..12 + remainder) |ti| {
                const pos: c_int = @intCast(ti);
                const row = @mod(pos, 13);
                const qk_row = try helper.sliceRows(qk_all, row, row + 1, 0, idx_w, s);
                defer _ = mlx.mlx_array_free(qk_row);
                try attn.updateBatchHistory(&small, qk_row, &aw, &direct, pos, false, s);
                if (use_row) {
                    try attn.updateBatchRow(&small, qk_all, row, &aw, &delayed, pos, s);
                } else {
                    try attn.updateBatchHistory(&small, qk_row, &aw, &delayed, pos, true, s);
                }
                if (ti >= 7) {
                    try testing.expectEqual((ti + 1) % 4, delayed.pending_k_len);
                    try testing.expectEqual(direct.pooledCount(), delayed.pooledCount());
                    if ((ti + 1) % 4 == 0) try helper.equalHistory(&direct, &delayed, s);
                }
            }
            try attn.flushQsaPending(&small, &aw, &delayed, s);
            try helper.equalHistory(&direct, &delayed, s);
        }
    }
    std.debug.print("sparse pending history exact PASS\n", .{});
    var prepared: attn.QsaSlotLayer = .{};
    defer prepared.deinit();
    var eager: attn.QsaSlotLayer = .{};
    defer eager.deinit();
    var rejected: attn.QsaSlotLayer = .{};
    defer rejected.deinit();
    for (0..13) |ti| {
        const pos: c_int = @intCast(ti);
        const qk_row = try helper.sliceRows(qk_all, pos, pos + 1, 0, idx_w, s);
        defer _ = mlx.mlx_array_free(qk_row);
        for ([_]*attn.QsaSlotLayer{ &prepared, &eager, &rejected }) |history| {
            var blocks = try attn.qsaUpdateAndSelectWithStart(&cfg, qk_row, &aw, history, pos, 1, 1, 0, s);
            defer cmm.freeArr(&blocks);
            try testing.expect(blocks.ctx == null);
        }
    }
    try testing.expectEqual(@as(c_int, 13), prepared.hist_len);
    try testing.expectEqual(@as(usize, 13), prepared.pending_k_len);
    try testing.expectEqual(@as(c_int, 13), prepared.pending_k_toks);
    try testing.expectEqual(@as(c_int, 0), prepared.pooledCount());
    prepared.kv_preq.kv_len = 13;

    // Use different tokens for the replacement suffix so stale rejected keys cannot pass by accident.
    // The first iteration is the pre-fix negative control: flush-first returns QsaRewindUnrecoverable.
    for (5..8) |ti| {
        const pos: c_int = @intCast(ti);
        const src_row = 17 - pos;
        const qk_row = try helper.sliceRows(qk_all, src_row, src_row + 1, 0, idx_w, s);
        defer _ = mlx.mlx_array_free(qk_row);
        const k_row = try helper.sliceRows(qk_row, 0, 1, 512, idx_w, s);
        defer _ = mlx.mlx_array_free(k_row);
        var actual_blocks = try qsaUpdateFromPrepared(&cfg, &aw, &prepared, k_row, .{ .ctx = null }, pos, 1, s);
        defer cmm.freeArr(&actual_blocks);
        var expected_blocks = try attn.qsaUpdateAndSelectWithStart(&cfg, qk_row, &aw, &eager, pos, 1, 1, 0, s);
        defer cmm.freeArr(&expected_blocks);
        try testing.expect(actual_blocks.ctx == null and expected_blocks.ctx == null);
        try attn.flushQsaPending(&cfg, &aw, &eager, s);
        try helper.equalHistory(&eager, &prepared, s);
        try testing.expectEqual(pos + 1, prepared.hist_len);
        try testing.expectEqual(@divTrunc(pos + 1, 4), prepared.pooledCount());
        try testing.expectEqual(@as(c_int, 0), prepared.kv_preq.kv_len);
    }

    // An actually unrecoverable rewind must preserve the existing history and KV prequant cache.
    try attn.flushQsaPending(&cfg, &aw, &rejected, s);
    rejected.kv_preq.kv_len = 13;
    rejected.kv_preq.kq_buf = try cmm.cloneArr(qk_all); // ownership sentinel; never read by this rejected call
    const saved_kq = rejected.kv_preq.kq_buf.ctx;
    const saved_pool = rejected.pooled_buf.ctx;
    const saved_tail = rejected.raw_tail.ctx;
    const saved_prev = rejected.prev_block_raw.ctx;
    const replacement_k = try helper.sliceRows(qk_all, 12, 13, 512, idx_w, s);
    defer _ = mlx.mlx_array_free(replacement_k);
    const replacement_qk = try helper.sliceRows(qk_all, 12, 13, 0, idx_w, s);
    defer _ = mlx.mlx_array_free(replacement_qk);
    if (attn.qsaUpdateAndSelectWithStart(&cfg, replacement_qk, &aw, &rejected, 5, 1, 1, 0, s)) |unexpected| {
        if (unexpected.ctx != null) _ = mlx.mlx_array_free(unexpected);
        return error.ExpectedQsaRewindUnrecoverable;
    } else |err| {
        try testing.expectEqual(error.QsaRewindUnrecoverable, err);
    }
    try testing.expectEqual(@as(c_int, 13), rejected.kv_preq.kv_len);
    try testing.expect(rejected.kv_preq.kq_buf.ctx == saved_kq);
    if (qsaUpdateFromPrepared(&cfg, &aw, &rejected, replacement_k, .{ .ctx = null }, 5, 1, s)) |unexpected| {
        if (unexpected.ctx != null) _ = mlx.mlx_array_free(unexpected);
        return error.ExpectedQsaRewindUnrecoverable;
    } else |err| {
        try testing.expectEqual(error.QsaRewindUnrecoverable, err);
    }
    try testing.expectEqual(@as(c_int, 13), rejected.hist_len);
    try testing.expectEqual(@as(c_int, 3), rejected.pooledCount());
    try testing.expectEqual(@as(c_int, 13), rejected.kv_preq.kv_len);
    try testing.expect(rejected.kv_preq.kq_buf.ctx == saved_kq);
    try testing.expect(rejected.pooled_buf.ctx == saved_pool and rejected.raw_tail.ctx == saved_tail and rejected.prev_block_raw.ctx == saved_prev);
}

fn qsaUpdateFromPrepared(
    c: *const cfg_mod.Config,
    aw: *const attn.FullAttnWeights,
    qsa: *attn.QsaSlotLayer,
    k_raw: Array,
    q_idx: Array,
    offset: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const budget: c_int = @intCast(c.indexer_budget);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };
    const st3 = [_]c_int{ 1, 1, 1 };

    const rewinding = offset < qsa.hist_len;
    const rewind_in_pending = rewinding and offset > 0 and qsa.pending_k_len > 0 and
        qsa.pending_k_toks == @as(c_int, @intCast(qsa.pending_k_len)) and
        offset >= qsa.hist_len - qsa.pending_k_toks;
    // Check recoverability before flushing pending keys or invalidating kv_preq. Flushing first can
    // discard the very raw keys needed by a rewind (e.g. 13 pending tokens, ratio=4, offset=5).
    if (rewinding and offset > 0 and !rewind_in_pending) {
        const keep_nb = @divTrunc(offset, ratio);
        const keep_rem = @rem(offset, ratio);
        const cur_nb = qsa.pooledCount();
        if (keep_rem > 0 and keep_nb < cur_nb and !(cur_nb - keep_nb == 1 and qsa.prev_block_raw.ctx != null)) {
            return error.QsaRewindUnrecoverable;
        }
    }
    // Same rewind invariants as `attn.qsaUpdateAndSelectWithStart`: drop the multi-chunk prefill KV INT8 cache on
    // any rewind / restored state past `offset` (TurboNAX reuses it iff `kv_preq.kv_len == offset`).
    if (rewinding or qsa.kv_preq.kv_len > offset) qsa.kv_preq.deinit();
    if (rewinding) {
        if (offset <= 0) {
            qsa.deinit();
        } else if (rewind_in_pending) {
            const drop: usize = @intCast(qsa.hist_len - offset);
            const keep = qsa.pending_k_len - drop;
            for (qsa.pending_k[keep..qsa.pending_k_len]) |*pk| cmm.freeArr(pk);
            qsa.pending_k_len = keep;
            qsa.pending_k_toks = @intCast(keep);
            qsa.hist_len = offset;
        } else {
            const keep_nb = @divTrunc(offset, ratio);
            const keep_rem = @rem(offset, ratio);
            const cur_nb: c_int = qsa.pooledCount();
            // The rewind precedes pending_k, so none of those keys belong to the retained prefix.
            for (qsa.pending_k[0..qsa.pending_k_len]) |*pk| cmm.freeArr(pk);
            qsa.pending_k_len = 0;
            qsa.pending_k_toks = 0;
            try qsa.truncatePooled(keep_nb, 1, idx_hd, s);
            if (keep_rem == 0) {
                cmm.freeArr(&qsa.raw_tail);
                if (keep_nb < cur_nb) cmm.freeArr(&qsa.prev_block_raw);
            } else if (keep_nb < cur_nb) {
                cmm.freeArr(&qsa.raw_tail);
                if (cur_nb - keep_nb == 1 and qsa.prev_block_raw.ctx != null) {
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, qsa.prev_block_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, keep_rem, idx_hd }, 3, &st3, 3, s));
                    var own = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(own);
                    try mlx.check(mlx.mlx_contiguous(&own, sl, true, s));
                    qsa.raw_tail = own;
                }
                cmm.freeArr(&qsa.prev_block_raw);
            } else if (qsa.raw_tail.ctx != null) {
                const cur_rem = mlx.getShape(qsa.raw_tail)[1];
                if (keep_rem < cur_rem) {
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, qsa.raw_tail, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, keep_rem, idx_hd }, 3, &st3, 3, s));
                    var own = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(own);
                    try mlx.check(mlx.mlx_contiguous(&own, sl, true, s));
                    cmm.freeArr(&qsa.raw_tail);
                    qsa.raw_tail = own;
                }
            }
        }
    }
    if (qsa.pending_k_len > 0) try attn.flushQsaPending(c, aw, qsa, s);

    const cat_k = try concatSeqLocal(qsa.raw_tail, k_raw, 1, s);
    defer _ = mlx.mlx_array_free(cat_k);
    const cat_len = mlx.getShape(cat_k)[1];
    const n_new = @divTrunc(cat_len, ratio);
    const rem = @rem(cat_len, ratio);

    if (n_new > 0) {
        const nb_cached: c_int = qsa.pooledCount();
        var full_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full_k);
        try mlx.check(mlx.mlx_slice(&full_k, cat_k, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, n_new * ratio, idx_hd }, 3, &st3, 3, s));

        const knorm_dt = mlx.mlx_array_dtype(aw.idx_k_norm);
        const use_fused_pool = qsaFusedPoolEnabledLocal() and ratio == 4 and idx_hd == 128 and rope_dims == 64 and
            mlx.streamIsGpu(s) and mlx.mlx_array_dtype(full_k) == .bfloat16 and
            (knorm_dt == .bfloat16 or knorm_dt == .float32 or knorm_dt == .float16);
        if (use_fused_pool) {
            const fp = try tnx.qsa.qsaPoolNormRopeQuant(full_k, aw.idx_k_norm, n_new, nb_cached, rope_dims, c.rope_theta, c.rms_norm_eps, s);
            defer {
                _ = mlx.mlx_array_free(fp.pooled);
                _ = mlx.mlx_array_free(fp.pooled_q);
                _ = mlx.mlx_array_free(fp.pooled_s);
            }
            try qsa.appendPooledWithQuant(fp.pooled, fp.pooled_q, fp.pooled_s, seq_len > attn.quant_reader_min_rows, s);
        } else {
            var kb4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kb4);
            try mlx.check(mlx.mlx_reshape(&kb4, full_k, &[_]c_int{ 1, n_new, ratio, idx_hd }, 4, s));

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

            var pn4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pn4);
            try mlx.check(mlx.mlx_expand_dims(&pn4, normed, 1, s));

            var roped4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped4);
            try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, @floatFromInt(ratio), nb_cached, none_freqs, s));

            var new_pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(new_pooled);
            try mlx.check(mlx.mlx_reshape(&new_pooled, roped4, &[_]c_int{ 1, n_new, idx_hd }, 3, s));
            try qsa.appendPooled(new_pooled, s);
        }

        var blk_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_sl);
        try mlx.check(mlx.mlx_slice(&blk_sl, full_k, &[_]c_int{ 0, (n_new - 1) * ratio, 0 }, 3, &[_]c_int{ 1, n_new * ratio, idx_hd }, 3, &st3, 3, s));
        var blk_own = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(blk_own);
        try mlx.check(mlx.mlx_contiguous(&blk_own, blk_sl, true, s));
        cmm.freeArr(&qsa.prev_block_raw);
        qsa.prev_block_raw = blk_own;
    }

    if (rem > 0) {
        var tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tail);
        try mlx.check(mlx.mlx_slice(&tail, cat_k, &[_]c_int{ 0, n_new * ratio, 0 }, 3, &[_]c_int{ 1, cat_len, idx_hd }, 3, &st3, 3, s));
        var owned_tail = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(owned_tail);
        try mlx.check(mlx.mlx_contiguous(&owned_tail, tail, true, s));
        cmm.freeArr(&qsa.raw_tail);
        qsa.raw_tail = owned_tail;
    } else {
        cmm.freeArr(&qsa.raw_tail);
    }
    qsa.hist_len = offset + seq_len;

    const kv = offset + seq_len;
    if (kv <= budget + ratio - 1) return .{ .ctx = null };

    const nb = @divTrunc(kv, ratio);
    const block_topk = @divTrunc(budget, ratio);
    const qnorm_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
    const k19_ok = mlx.streamIsGpu(s) and
        n_idx == 4 and idx_hd == 128 and (rope_dims == 64 or rope_dims == 0) and
        mlx.mlx_array_dtype(q_idx) == .bfloat16 and
        (qnorm_dt == .bfloat16 or qnorm_dt == .float32 or qnorm_dt == .float16);
    const q_rope_idx: Array = if (k19_ok and seq_len <= 16) blk_prep: {
        var pos_buf: [16]i32 = undefined;
        for (0..@intCast(seq_len)) |r_idx| {
            pos_buf[r_idx] = offset + @as(i32, @intCast(r_idx));
        }
        const pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{seq_len}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);
        break :blk_prep try tnx.qsa.qsaPrepIdxQ(q_idx, aw.idx_q_norm, pos_arr, seq_len, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else if (k19_ok and seq_len > 16 and attn.qsaK19PrefillEnabled()) blk_prep_off: {
        break :blk_prep_off try tnx.qsa.qsaPrepIdxQOffset(q_idx, aw.idx_q_norm, offset, seq_len, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else blk_fb: {
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q_idx, &[_]c_int{ 1, seq_len, n_idx, idx_hd }, 4, s));
        const qn = try cmm.rmsNorm(q4, aw.idx_q_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
        var q_r = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(q_r);
        try mlx.check(mlx.mlx_fast_rope(&q_r, qt, rope_dims, false, rope_base, 1.0, offset, none_freqs, s));
        break :blk_fb q_r;
    };
    defer _ = mlx.mlx_array_free(q_rope_idx);

    var pv = try qsa.pooledView(s);
    defer cmm.freeArr(&pv);
    const pq_opt = if (seq_len > attn.quant_reader_min_rows and attn.qsaScoreI8Enabled()) try qsa.pooledQuantView(s) else null;
    defer if (pq_opt) |pq| {
        _ = mlx.mlx_array_free(pq[0]);
        _ = mlx.mlx_array_free(pq[1]);
    };
    const pq_arr: ?Array = if (pq_opt) |pq| pq[0] else null;
    const ps_arr: ?Array = if (pq_opt) |pq| pq[1] else null;

    if (seq_len > 8 and attn.qsaScoreI8Enabled() and attn.qsaScoreSelectFusedEnabled() and nb <= 8192) {
        return try tnx.qsa.qsaScoreSelectFusedI8PreQuant(q_rope_idx, pv, pq_arr, ps_arr, offset, ratio, block_topk, s);
    }
    if (seq_len > 8 and attn.qsaScoreI8Enabled() and nb > 8192 and block_topk <= 512 and attn.qsaScoreSelectSplitEnabled()) {
        const sp_chunk: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_CHUNK")) |raw| blk_sc: {
            const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 0;
            break :blk_sc if (parsed >= 256) parsed else 4096;
        } else 4096;
        return try tnx.qsa.qsaScoreSelectSplitI8PreQuant(q_rope_idx, pv, pq_arr, ps_arr, offset, ratio, block_topk, sp_chunk, s);
    }
    const scores = if (attn.qsaScoreI8Enabled() and seq_len > 8)
        (if (pq_arr != null and ps_arr != null)
            try tnx.qsa.qsaScoreFusedI8CausalWithPooledQuant(q_rope_idx, pq_arr.?, ps_arr.?, offset, ratio, .float16, s)
        else
            try tnx.qsa.qsaScoreFusedI8Causal(q_rope_idx, pv, offset, ratio, .float16, s))
    else
        try tnx.qsa.qsaScoreFused(q_rope_idx, pv, s);
    defer _ = mlx.mlx_array_free(scores);
    return try tnx.qsa.qsaSelectTopBlocks(scores, offset, seq_len, nb, ratio, block_topk, s);
}

/// Runs the stateful QSA + KV cache append + SDPA + o_proj tail using Region C's pre-prepped tensors (`M <= 32`).
pub fn attnFromPrePrep(
    m: *const load_mod.LoadedModel,
    li: usize,
    qi: u32,
    qsa: *attn.QsaSlotLayer,
    reg_c: *const RegionCOut,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    offset: c_int,
    seq_len: c_int,
) !Array {
    const s = m.s;
    const c = m.config;
    const aw = &m.layers[li].attn.full;
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
    const kv: c_int = offset + seq_len;
    const st3 = [_]c_int{ 1, 1, 1 };

    // qsaUpdateFromPrepared must resolve any rewind before it flushes pending raw keys.
    const qsa_blocks = try qsaUpdateFromPrepared(c, aw, qsa, reg_c.k_raw, reg_c.q_idx, offset, seq_len, s);
    defer if (qsa_blocks.ctx != null) {
        _ = mlx.mlx_array_free(qsa_blocks);
    };

    var kv_view: abi.KvView = .{};
    const v_app = cache_ops.append(cache, attn.kvCacheLayerIdx(c, qi, li), .{ .ctx = reg_c.k_rope.ctx }, .{ .ctx = reg_c.v_t.ctx }, 0, .{ .ctx = s.ctx }, &kv_view);
    if (!v_app.isOk()) return error.CacheAppendFailed;
    defer cache_ops.release(&kv_view);

    const full_k = Array{ .ctx = kv_view.k.ctx };
    const full_v = Array{ .ctx = kv_view.v.ctx };
    var attn_core: Array = .{ .ctx = null };
    defer cmm.freeArr(&attn_core);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    if (qsa_blocks.ctx != null) {
        if (seq_len <= 8) {
            qsa.kv_preq.deinit();
            attn_core = try tnx.qsa.qsaGatherSdpaDecode(reg_c.q_rope, full_k, full_v, qsa_blocks, kv, ratio, attn_scale, s);
        } else if (seq_len >= 32 and attn.qsaPrefillI8Enabled()) {
            attn_core = try tnx.qsa.qsaGatherSdpaPrefillI8Cached(reg_c.q_rope, full_k, full_v, qsa_blocks, offset, ratio, attn_scale, &qsa.kv_preq, s);
        } else {
            qsa.kv_preq.deinit();
            attn_core = try tnx.qsa.qsaGatherSdpaPrefill(reg_c.q_rope, full_k, full_v, qsa_blocks, offset, ratio, attn_scale, s);
        }
    } else if (seq_len > 1) {
        qsa.kv_preq.deinit();
        if (try attn256.fusedSdpa256Prefill(s, reg_c.q_rope, full_k, full_v, attn_scale, 0)) |fused| {
            attn_core = fused;
        } else if (try sdpa.splitCausalSdpa(s, reg_c.q_rope, full_k, full_v, attn_scale)) |split_out| {
            attn_core = split_out;
        } else {
            attn_core = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_core, reg_c.q_rope, full_k, full_v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpa.sdpaForceFused(reg_c.q_rope, full_k), s));
        }
    } else {
        attn_core = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_core, reg_c.q_rope, full_k, full_v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
    }

    const q_w = h_count * hd * 2;
    const k_w = kv_h * hd;
    const i_w: c_int = @intCast((c.indexer_n_heads + 1) * c.indexer_head_dim);
    var q_proj = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_proj);
    try mlx.check(mlx.mlx_slice(&q_proj, reg_c.j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq_len, q_w }, 3, &st3, 3, s));

    const use_joined = attnEpiJoinedEnabledLocal();
    const q_epi = if (use_joined) reg_c.j_all else q_proj;
    const q_epi_stride: c_int = if (use_joined) (q_w + 2 * k_w + i_w) else q_w;
    return attn.finishAttnOutStrided(aw, attn_core, q_proj, q_epi, q_epi_stride, .{ .ctx = null }, h_count, hd, 1, seq_len, s);
}

/// Executes one trunk layer (`M <= 32`) using compiled Region B/C -> GDN/Attn cache ops -> compiled Region A
/// (or eager fallback when `MLX_SERVE_QWEN4_COMPILE_DECODE != 1` or unsupported).
pub fn forwardCompiledDecodeLayer(
    m: *load_mod.LoadedModel,
    slot: *SlotState,
    li: usize,
    qi: u32,
    h: *Array,
    pending: *?hc.HcPending,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    offset: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
) !void {
    const c = m.config;
    const s = m.s;
    const ly = &m.layers[li];
    const prev_out_opt: ?Array = if (pending.*) |pd| (if (!pd.hasDeferredMoe()) pd.out else null) else null;
    const prev_inj_opt: ?Array = if (pending.*) |pd| (if (!pd.hasDeferredMoe()) pd.inj else null) else null;

    var attn_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&attn_out);
    var pre_a_inj: Array = .{ .ctx = null };
    defer cmm.freeArr(&pre_a_inj);

    switch (ly.attn) {
        .linear => {
            var reg_b = try runRegionB(m, li, h.*, prev_out_opt, prev_inj_opt, seq_len);
            defer reg_b.deinit();
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
            cmm.freeArr(h);
            h.* = reg_b.h_next;
            reg_b.h_next = .{ .ctx = null };
            attn_out = try gdnFromPreProj(m, li, &reg_b, cache_ops, cache, seq_len);
            pre_a_inj = reg_b.pre_a_inj;
            reg_b.pre_a_inj = .{ .ctx = null };
        },
        .full => {
            var reg_c = try runRegionC(m, li, h.*, prev_out_opt, prev_inj_opt, angles_opt, seq_len);
            defer reg_c.deinit();
            if (pending.*) |*pd| {
                pd.deinit();
                pending.* = null;
            }
            cmm.freeArr(h);
            h.* = reg_c.h_next;
            reg_c.h_next = .{ .ctx = null };
            attn_out = try attnFromPrePrep(m, li, qi, &slot.qsa_layers[li], &reg_c, cache_ops, cache, offset, seq_len);
            pre_a_inj = reg_c.pre_a_inj;
            reg_c.pre_a_inj = .{ .ctx = null };
        },
    }

    var reg_a = try runRegionA(m, li, h.*, attn_out, pre_a_inj, seq_len);
    defer reg_a.deinit();
    cmm.freeArr(h);
    h.* = reg_a.h_next;
    reg_a.h_next = .{ .ctx = null };

    if (li + 1 < m.layers.len and m.layers[li + 1].ple == null) {
        try hc.hcWriteOrDefer(c, h, reg_a.mlp_out, reg_a.pre_m_inj, 1, seq_len, &m.layers[li + 1].hc_attn, pending, s);
    } else {
        const next_h = try hc.hcWrite(c, h.*, reg_a.mlp_out, reg_a.pre_m_inj, 1, seq_len, s);
        cmm.freeArr(h);
        h.* = next_h;
    }
}

/// Synthetic 0-ULP parity smoke test for compiled Region A, Region B, and Region C (`M=1` and `M=4`,
/// with and without deferred `pending` inputs) requiring zero GGUF files on disk.
pub fn runWave5cCompileSmoke(allocator: std.mem.Allocator, s: Stream) !void {
    if (mlx.noGpuBackend()) return error.SkipZigTest;

    const prev_flag = setCompileDecodeOverrideForTest(1); // start eager
    defer _ = setCompileDecodeOverrideForTest(prev_flag);

    const hidden: c_int = 2048;
    const hc_cnt: c_int = 4;
    const hc_w: c_int = hc_cnt * hidden;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = (2 * hk + hv) * dk;
    const value_dim: c_int = hv * dv;
    const n_e: c_int = 16;
    const inter: c_int = 512;

    var cfg: cfg_mod.Config = .{
        .vocab_size = 64,
        .hidden_size = @intCast(hidden),
        .num_hidden_layers = 2,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .partial_rotary_factor = 0.25,
        .num_experts = @intCast(n_e),
        .num_experts_per_tok = 8,
        .moe_intermediate_size = @intCast(inter),
        .shared_expert_intermediate_size = @intCast(inter),
        .linear_num_key_heads = @intCast(hk),
        .linear_num_value_heads = @intCast(hv),
        .linear_key_head_dim = @intCast(dk),
        .linear_value_head_dim = @intCast(dv),
        .hc_count = @intCast(hc_cnt),
        .hc_lowrank = 256,
        .ple_layer_idx = -1,
        .full_attention_interval = 2,
    };

    const helper = struct {
        fn detArr(seed: u64, shape_sl: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var total: usize = 1;
            for (shape_sl) |d| total *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape_sl.ptr, @intCast(shape_sl.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeH8(seed: u64, rows: c_int, cols: c_int, scale: f32, st: Stream) !h8l.LinearWeight {
            const w_bf = try detArr(seed, &[_]c_int{ rows, cols }, scale, st);
            defer _ = mlx.mlx_array_free(w_bf);
            const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
            const qw = try tnx.quantizeI8(w_bf, fmt, .w, st);
            return .{ .hint8 = .{
                .q = qw.q,
                .s = qw.s,
                .fmt = fmt,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
            } };
        }

        fn makeHc(seed: u64, with_inj: bool, st: Stream) !hc.HcWeights {
            const nw = try detArr(seed + 1, &[_]c_int{ hc_cnt, hidden }, 0.5, st);
            errdefer _ = mlx.mlx_array_free(nw);
            var dn = try makeH8(seed + 2, 256, hc_w, 0.04, st);
            errdefer dn.deinit();
            var up = try makeH8(seed + 3, hc_w, 256, 0.04, st);
            errdefer up.deinit();
            const inj: ?h8l.LinearWeight = if (with_inj) .{ .bf16 = try detArr(seed + 4, &[_]c_int{ hc_w, hc_cnt }, 0.05, st) } else null;
            var out_hc: hc.HcWeights = .{ .norm_w = nw, .down = dn, .up = up, .inject = inj };
            try hc.prepareUpJhs(&out_hc, @intCast(hc_cnt), @intCast(hidden), st);
            syncArrs(&.{ out_hc.norm_w, out_hc.up_jhs_q, out_hc.up_jhs_s });
            return out_hc;
        }

        fn assertEqualArr(a_arr: Array, b_arr: Array, st: Stream) !void {
            if ((a_arr.ctx == null) != (b_arr.ctx == null)) return error.SmokeParityMismatch;
            if (a_arr.ctx == null) return;
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_equal(&eq, a_arr, b_arr, st));
            var all_eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(all_eq);
            try mlx.check(mlx.mlx_all(&all_eq, eq, false, st));
            try mlx.check(mlx.mlx_array_eval(all_eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, all_eq));
            if (!same) return error.SmokeParityMismatch;
        }
    };

    const empty_lw: h8l.LinearWeight = .{ .bf16 = .{ .ctx = null } };
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));

    const embed_w = try helper.detArr(101, &[_]c_int{ 64, hidden }, 0.1, s);
    defer _ = mlx.mlx_array_free(embed_w);
    const lm_w = try helper.detArr(102, &[_]c_int{ hidden, 64 }, 0.05, s);
    defer _ = mlx.mlx_array_free(lm_w);

    var hc_a0 = try helper.makeHc(1000, true, s);
    defer hc_a0.deinit();
    var hc_m0 = try helper.makeHc(2000, true, s);
    defer hc_m0.deinit();
    var hc_a1 = try helper.makeHc(3000, true, s);
    defer hc_a1.deinit();
    var hc_m1 = try helper.makeHc(4000, true, s);
    defer hc_m1.deinit();
    var mix_hc = try helper.makeHc(5000, false, s);
    defer mix_hc.deinit();

    var a_log_bf = try helper.detArr(6000, &[_]c_int{hv}, 0.2, s);
    defer cmm.freeArr(&a_log_bf);
    var a_log = mlx.mlx_array_new();
    defer cmm.freeArr(&a_log);
    try mlx.check(mlx.mlx_astype(&a_log, a_log_bf, .float32, s));
    var jqkvz = try helper.makeH8(6100, conv_dim + value_dim, hidden, 0.04, s);
    defer jqkvz.deinit();
    var jab_w: h8l.LinearWeight = .{ .bf16 = try helper.detArr(6200, &[_]c_int{ hidden, 2 * hv }, 0.05, s) };
    defer jab_w.deinit();
    var gdn_out_w = try helper.makeH8(6300, hidden, value_dim, 0.04, s);
    defer gdn_out_w.deinit();
    var conv1d_w = try helper.detArr(6400, &[_]c_int{ conv_dim, 4, 1 }, 0.05, s);
    defer cmm.freeArr(&conv1d_w);
    var dt_bias = try helper.detArr(6500, &[_]c_int{hv}, 0.1, s);
    defer cmm.freeArr(&dt_bias);
    var gdn_norm_w = try helper.detArr(6600, &[_]c_int{dv}, 0.5, s);
    defer cmm.freeArr(&gdn_norm_w);

    const gdn_w: gdn.GdnWeights = .{
        .in_proj_qkv = empty_lw,
        .in_proj_z = empty_lw,
        .in_proj_a = empty_lw,
        .in_proj_b = empty_lw,
        .joined_qkvz = jqkvz,
        .joined_ab = jab_w,
        .out_proj = gdn_out_w,
        .conv1d_w = conv1d_w,
        .a_log = a_log,
        .a_log_bf16 = a_log_bf,
        .dt_bias = dt_bias,
        .norm_w = gdn_norm_w,
    };

    var attn_o = try helper.makeH8(7000, hidden, 4096, 0.04, s);
    defer attn_o.deinit();
    var attn_qn = try helper.detArr(7100, &[_]c_int{256}, 0.5, s);
    defer cmm.freeArr(&attn_qn);
    var attn_kn = try helper.detArr(7200, &[_]c_int{256}, 0.5, s);
    defer cmm.freeArr(&attn_kn);
    var attn_iqn = try helper.detArr(7300, &[_]c_int{128}, 0.5, s);
    defer cmm.freeArr(&attn_iqn);
    var attn_ikn = try helper.detArr(7400, &[_]c_int{128}, 0.5, s);
    defer cmm.freeArr(&attn_ikn);
    var attn_jqkvi = try helper.makeH8(7500, 9856, hidden, 0.04, s);
    defer attn_jqkvi.deinit();

    const attn_w: attn.FullAttnWeights = .{
        .q_proj = empty_lw,
        .k_proj = empty_lw,
        .v_proj = empty_lw,
        .o_proj = attn_o,
        .q_norm = attn_qn,
        .k_norm = attn_kn,
        .idx_qk = empty_lw,
        .idx_q_norm = attn_iqn,
        .idx_k_norm = attn_ikn,
        .joined_qkvi = attn_jqkvi,
    };

    const gu_bf = try helper.detArr(8000, &[_]c_int{ n_e * 2 * inter, hidden }, 0.04, s);
    defer _ = mlx.mlx_array_free(gu_bf);
    var q_gu = try tnx.quantizeI8(gu_bf, tnx.hint8Format(@intCast(hidden)).?, .w, s);
    defer q_gu.deinit();
    const dn_bf = try helper.detArr(8100, &[_]c_int{ n_e * hidden, inter }, 0.04, s);
    defer _ = mlx.mlx_array_free(dn_bf);
    var q_dn = try tnx.quantizeI8(dn_bf, tnx.hint8Format(@intCast(inter)).?, .w, s);
    defer q_dn.deinit();

    var gu_q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_q3);
    var gu_s_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_s_t);
    var gu_s3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_s3);
    var dn_q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_q3);
    var dn_s_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_s_t);
    var dn_s3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_s3);
    try mlx.check(mlx.mlx_reshape(&gu_q3, q_gu.q, &[_]c_int{ n_e, 2 * inter, hidden }, 3, s));
    try mlx.check(mlx.mlx_transpose(&gu_s_t, q_gu.s, s));
    try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s_t, &[_]c_int{ n_e, 2 * inter, @divExact(hidden, 256) }, 3, s));
    try mlx.check(mlx.mlx_reshape(&dn_q3, q_dn.q, &[_]c_int{ n_e, hidden, inter }, 3, s));
    try mlx.check(mlx.mlx_transpose(&dn_s_t, q_dn.s, s));
    try mlx.check(mlx.mlx_reshape(&dn_s3, dn_s_t, &[_]c_int{ n_e, hidden, @divExact(inter, 256) }, 3, s));

    var moe_w: h8m.MoeWeights = .{
        .router = .{ .bf16 = try helper.detArr(8200, &[_]c_int{ hidden, n_e }, 0.05, s) },
        .routed = .{ .hint8 = .{
            .gate_up_q = try cmm.cloneArr(gu_q3),
            .gate_up_s = try cmm.cloneArr(gu_s3),
            .down_q = try cmm.cloneArr(dn_q3),
            .down_s = try cmm.cloneArr(dn_s3),
        } },
        .shared_gate = empty_lw,
        .shared_up = empty_lw,
        .shared_gate_up = try helper.makeH8(8300, 2 * inter, hidden, 0.04, s),
        .shared_down = try helper.makeH8(8400, hidden, inter, 0.04, s),
        .shared_expert_gate = .{ .bf16 = try helper.detArr(8500, &[_]c_int{ hidden, 1 }, 0.05, s) },
    };
    defer moe_w.deinit();

    var mdl_layers = [2]load_mod.Layer{
        .{ .hc_attn = hc_a0, .hc_mlp = hc_m0, .ple = null, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a1, .hc_mlp = hc_m1, .ple = null, .attn = .{ .full = attn_w }, .moe = moe_w },
    };
    var mdl: load_mod.LoadedModel = .{
        .allocator = allocator,
        .config = &cfg,
        .s = s,
        .embed_w = try cmm.cloneArr(embed_w),
        .lm_head = .{ .bf16 = try cmm.cloneArr(lm_w) },
        .layers = &mdl_layers,
        .mixer = mix_hc,
        .ones_hidden = try cmm.cloneArr(ones_h),
        .ple_hash = try ple_table.NgramHash.init(64, 3, 2, 128, 1, 777, 1, 0),
        .ple_table = .{
            .allocator = allocator,
            .files = &.{},
            .shards = &.{},
            .rows = 0,
            .dim = 0,
            .payload_bytes = 0,
        },
    };
    defer {
        freeCompiledDecode(&mdl);
        cmm.freeArr(&mdl.embed_w);
        mdl.lm_head.deinit();
        cmm.freeArr(&mdl.ones_hidden);
        mdl.gdn_scratch.deinit();
    }
    try gdn.ensureScratch(&cfg, &mdl.gdn_scratch, s);
    syncArrs(&.{ ones_h, mdl.gdn_scratch.eps_arr, gu_q3, gu_s3, dn_q3, dn_s3 });

    for ([_]c_int{ 1, 4 }) |seq_m| {
        const h_in = try helper.detArr(10000 + @as(u64, @intCast(seq_m)), &[_]c_int{ 1, seq_m, hc_w }, 0.2, s);
        defer _ = mlx.mlx_array_free(h_in);
        const prev_o = try helper.detArr(11000 + @as(u64, @intCast(seq_m)), &[_]c_int{ 1, seq_m, hidden }, 0.15, s);
        defer _ = mlx.mlx_array_free(prev_o);
        const prev_i = try helper.detArr(12000 + @as(u64, @intCast(seq_m)), &[_]c_int{ 1, seq_m, hc_cnt, 1 }, 0.2, s);
        defer _ = mlx.mlx_array_free(prev_i);
        const ang = try qk_norm_rope.ropeAngleRows(s, @intCast(cfg.rotaryDims()), .{ .value = cfg.rope_theta, .has_value = true }, .{ .ctx = null }, 7, seq_m, allocator, 1.0, 1.0);
        defer _ = mlx.mlx_array_free(ang);
        syncArrs(&.{ h_in, prev_o, prev_i, ang });

        // Region B (no-prev and with-prev)
        for ([_]bool{ false, true }) |with_p| {
            const po_opt: ?Array = if (with_p) prev_o else null;
            const pi_opt: ?Array = if (with_p) prev_i else null;
            _ = setCompileDecodeOverrideForTest(1);
            var rb_e = try runRegionB(&mdl, 0, h_in, po_opt, pi_opt, seq_m);
            defer rb_e.deinit();
            _ = setCompileDecodeOverrideForTest(2);
            var rb_c = try runRegionB(&mdl, 0, h_in, po_opt, pi_opt, seq_m);
            defer rb_c.deinit();
            try helper.assertEqualArr(rb_e.h_next, rb_c.h_next, s);
            try helper.assertEqualArr(rb_e.pre_a_mixed, rb_c.pre_a_mixed, s);
            try helper.assertEqualArr(rb_e.pre_a_inj, rb_c.pre_a_inj, s);
            try helper.assertEqualArr(rb_e.j_all, rb_c.j_all, s);
            try helper.assertEqualArr(rb_e.ab_all, rb_c.ab_all, s);
            try helper.assertEqualArr(rb_e.a_out, rb_c.a_out, s);
            try helper.assertEqualArr(rb_e.b_out, rb_c.b_out, s);
        }

        // Region C (no-prev and with-prev)
        for ([_]bool{ false, true }) |with_p| {
            const po_opt: ?Array = if (with_p) prev_o else null;
            const pi_opt: ?Array = if (with_p) prev_i else null;
            _ = setCompileDecodeOverrideForTest(1);
            var rc_e = try runRegionC(&mdl, 1, h_in, po_opt, pi_opt, ang, seq_m);
            defer rc_e.deinit();
            _ = setCompileDecodeOverrideForTest(2);
            var rc_c = try runRegionC(&mdl, 1, h_in, po_opt, pi_opt, ang, seq_m);
            defer rc_c.deinit();
            try helper.assertEqualArr(rc_e.h_next, rc_c.h_next, s);
            try helper.assertEqualArr(rc_e.pre_a_mixed, rc_c.pre_a_mixed, s);
            try helper.assertEqualArr(rc_e.pre_a_inj, rc_c.pre_a_inj, s);
            try helper.assertEqualArr(rc_e.j_all, rc_c.j_all, s);
            try helper.assertEqualArr(rc_e.q_rope, rc_c.q_rope, s);
            try helper.assertEqualArr(rc_e.k_rope, rc_c.k_rope, s);
            try helper.assertEqualArr(rc_e.v_t, rc_c.v_t, s);
            try helper.assertEqualArr(rc_e.k_raw, rc_c.k_raw, s);
            try helper.assertEqualArr(rc_e.q_idx, rc_c.q_idx, s);
        }

        // Region B-verify & C-verify (no-prev and with-prev)
        for ([_]bool{ false, true }) |with_p| {
            const po_opt: ?Array = if (with_p) prev_o else null;
            const pi_opt: ?Array = if (with_p) prev_i else null;
            _ = setCompileDecodeOverrideForTest(1);
            var rbv_e = try runRegionBVerify(&mdl, 0, h_in, po_opt, pi_opt, seq_m);
            defer rbv_e.deinit();
            var rcv_e = try runRegionCVerify(&mdl, 1, h_in, po_opt, pi_opt, seq_m);
            defer rcv_e.deinit();
            _ = setCompileDecodeOverrideForTest(2);
            var rbv_c = try runRegionBVerify(&mdl, 0, h_in, po_opt, pi_opt, seq_m);
            defer rbv_c.deinit();
            var rcv_c = try runRegionCVerify(&mdl, 1, h_in, po_opt, pi_opt, seq_m);
            defer rcv_c.deinit();
            try helper.assertEqualArr(rbv_e.h_next, rbv_c.h_next, s);
            try helper.assertEqualArr(rbv_e.pre_a_mixed, rbv_c.pre_a_mixed, s);
            try helper.assertEqualArr(rbv_e.pre_a_inj, rbv_c.pre_a_inj, s);
            try helper.assertEqualArr(rbv_e.j_all, rbv_c.j_all, s);
            try helper.assertEqualArr(rcv_e.h_next, rcv_c.h_next, s);
            try helper.assertEqualArr(rcv_e.pre_a_mixed, rcv_c.pre_a_mixed, s);
            try helper.assertEqualArr(rcv_e.pre_a_inj, rcv_c.pre_a_inj, s);
            try helper.assertEqualArr(rcv_e.j_all, rcv_c.j_all, s);
        }

        // Region A (layer 0 and layer 1)
        for ([_]usize{ 0, 1 }) |li_idx| {
            _ = setCompileDecodeOverrideForTest(1);
            var ra_e = try runRegionA(&mdl, li_idx, h_in, prev_o, prev_i, seq_m);
            defer ra_e.deinit();
            _ = setCompileDecodeOverrideForTest(2);
            var ra_c = try runRegionA(&mdl, li_idx, h_in, prev_o, prev_i, seq_m);
            defer ra_c.deinit();
            try helper.assertEqualArr(ra_e.h_next, ra_c.h_next, s);
            try helper.assertEqualArr(ra_e.mlp_out, ra_c.mlp_out, s);
            try helper.assertEqualArr(ra_e.pre_m_inj, ra_c.pre_m_inj, s);
        }
    }
}

/// Self-contained GPU parity + 0-ULP repeat determinism verifier for `forwardPrefillGroup`:
/// builds a synthetic 2-layer Qwen4 model (Layer 0 GDN + HINT8 MoE, Layer 1 Full Attn + HINT8 MoE),
/// compares `forwardPrefillGroup` vs solo `forward` across heterogeneous prompt lengths and output
/// modes (`.last_row`, `want_hidden`, `.all_rows`), and asserts bit-for-bit repeat determinism.
pub fn runWave13BatchPrefillParity(allocator: std.mem.Allocator, s: Stream) !void {
    const hidden: c_int = 2048;
    const hc_cnt: c_int = 4;
    const hc_w: c_int = hidden * hc_cnt;
    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const conv_dim: c_int = hk * dk * 2 + hv * dv;
    const value_dim: c_int = hv * dv;
    const n_e: c_int = 8;
    const inter: c_int = 512;
    const vocab: c_int = 64;

    const cfg: cfg_mod.Config = .{
        .vocab_size = @intCast(vocab),
        .hidden_size = @intCast(hidden),
        .num_hidden_layers = 2,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .num_experts = @intCast(n_e),
        .num_experts_per_tok = 4,
        .moe_intermediate_size = @intCast(inter),
        .shared_expert_intermediate_size = @intCast(inter),
        .linear_num_key_heads = @intCast(hk),
        .linear_num_value_heads = @intCast(hv),
        .linear_key_head_dim = @intCast(dk),
        .linear_value_head_dim = @intCast(dv),
        .hc_count = @intCast(hc_cnt),
        .hc_lowrank = 256,
        .ple_layer_idx = -1,
        .full_attention_interval = 2,
    };

    const MockCache = struct {
        k: Array = .{ .ctx = null },
        v: Array = .{ .ctx = null },
        conv: Array = .{ .ctx = null },
        ssm: Array = .{ .ctx = null },
        len_val: u64 = 0,

        fn deinit(self: *@This()) void {
            cmm.freeArr(&self.k);
            cmm.freeArr(&self.v);
            cmm.freeArr(&self.conv);
            cmm.freeArr(&self.ssm);
            self.len_val = 0;
        }

        fn of(h_ptr: abi.Handle) *@This() {
            return @ptrCast(@alignCast(h_ptr.?));
        }

        fn opLen(h_ptr: abi.Handle, _: u32) callconv(.c) u64 {
            return of(h_ptr).len_val;
        }

        fn opAppend(h_ptr: abi.Handle, _: u32, k_in: abi.Array, v_in: abi.Array, _: u32, st: abi.Stream, view_out: *abi.KvView) callconv(.c) abi.Verdict {
            const sl = of(h_ptr);
            const ms = mlx.mlx_stream{ .ctx = st.ctx };
            const k_src = Array{ .ctx = k_in.ctx };
            const v_src = Array{ .ctx = v_in.ctx };
            if (sl.k.ctx == null) {
                var kc = mlx.mlx_array_new();
                var vc = mlx.mlx_array_new();
                if (mlx.mlx_array_set(&kc, k_src) != 0 or mlx.mlx_array_set(&vc, v_src) != 0) {
                    _ = mlx.mlx_array_free(kc);
                    _ = mlx.mlx_array_free(vc);
                    return abi.Verdict.refuse(.failed, "mock clone failed");
                }
                sl.k = kc;
                sl.v = vc;
            } else {
                var nk = mlx.mlx_array_new();
                var nv = mlx.mlx_array_new();
                const kp = [_]Array{ sl.k, k_src };
                const vp = [_]Array{ sl.v, v_src };
                const kv = mlx.mlx_vector_array_new_data(&kp, 2);
                const vv = mlx.mlx_vector_array_new_data(&vp, 2);
                defer _ = mlx.mlx_vector_array_free(kv);
                defer _ = mlx.mlx_vector_array_free(vv);
                if (mlx.mlx_concatenate_axis(&nk, kv, 2, ms) != 0 or mlx.mlx_concatenate_axis(&nv, vv, 2, ms) != 0) {
                    _ = mlx.mlx_array_free(nk);
                    _ = mlx.mlx_array_free(nv);
                    return abi.Verdict.refuse(.failed, "mock concat failed");
                }
                _ = mlx.mlx_array_free(sl.k);
                _ = mlx.mlx_array_free(sl.v);
                sl.k = nk;
                sl.v = nv;
            }
            sl.len_val += @intCast(mlx.getShape(k_src)[2]);
            var ok = mlx.mlx_array_new();
            var ov = mlx.mlx_array_new();
            if (mlx.mlx_array_set(&ok, sl.k) != 0 or mlx.mlx_array_set(&ov, sl.v) != 0) {
                _ = mlx.mlx_array_free(ok);
                _ = mlx.mlx_array_free(ov);
                return abi.Verdict.refuse(.failed, "mock view clone failed");
            }
            view_out.* = .{
                .size = @sizeOf(abi.KvView),
                .k = .{ .ctx = ok.ctx },
                .v = .{ .ctx = ov.ctx },
                .owned = true,
            };
            return .ok;
        }

        fn opAppendRing(h_ptr: abi.Handle, l_id: u32, k_in: abi.Array, v_in: abi.Array, keep: u32, _: u32, _: u32, st: abi.Stream, view_out: *abi.KvView) callconv(.c) abi.Verdict {
            return opAppend(h_ptr, l_id, k_in, v_in, keep, st, view_out);
        }

        fn opView(h_ptr: abi.Handle, _: u32, _: abi.Stream, view_out: *abi.KvView) callconv(.c) abi.Verdict {
            const sl = of(h_ptr);
            view_out.* = .{
                .size = @sizeOf(abi.KvView),
                .k = .{ .ctx = sl.k.ctx },
                .v = .{ .ctx = sl.v.ctx },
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

        fn opState(h_ptr: abi.Handle, _: u32, slot_kind: abi.StateSlot) callconv(.c) abi.Array {
            const sl = of(h_ptr);
            return switch (slot_kind) {
                .conv => .{ .ctx = sl.conv.ctx },
                .ssm => .{ .ctx = sl.ssm.ctx },
                else => .{},
            };
        }

        fn opSetState(h_ptr: abi.Handle, _: u32, slot_kind: abi.StateSlot, val: abi.Array) callconv(.c) abi.Verdict {
            const sl = of(h_ptr);
            var cloned = mlx.mlx_array_new();
            if (val.ctx != null) {
                if (mlx.mlx_array_set(&cloned, .{ .ctx = val.ctx }) != 0) {
                    _ = mlx.mlx_array_free(cloned);
                    return abi.Verdict.refuse(.failed, "mock set_state failed");
                }
            }
            switch (slot_kind) {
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

    const helper = struct {
        fn detArr(seed: u64, shape_sl: []const c_int, scale: f32, st: Stream) !Array {
            var prng = std.Random.DefaultPrng.init(seed);
            const rnd = prng.random();
            var total_n: usize = 1;
            for (shape_sl) |d| total_n *= @intCast(d);
            const buf = try std.heap.c_allocator.alloc(f32, total_n);
            defer std.heap.c_allocator.free(buf);
            for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
            const f_arr = mlx.mlx_array_new_data(buf.ptr, shape_sl.ptr, @intCast(shape_sl.len), .float32);
            defer _ = mlx.mlx_array_free(f_arr);
            var bf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&bf, f_arr, .bfloat16, st));
            try mlx.check(mlx.mlx_array_eval(bf));
            return bf;
        }

        fn makeH8(seed: u64, rows: c_int, cols: c_int, scale: f32, st: Stream) !h8l.LinearWeight {
            const w_bf = try detArr(seed, &[_]c_int{ rows, cols }, scale, st);
            defer _ = mlx.mlx_array_free(w_bf);
            const fmt = tnx.hint8Format(@intCast(cols)) orelse return error.InvalidHint8Shape;
            const qw = try tnx.quantizeI8(w_bf, fmt, .w, st);
            return .{ .hint8 = .{
                .q = qw.q,
                .s = qw.s,
                .fmt = fmt,
                .rows = @intCast(rows),
                .cols = @intCast(cols),
            } };
        }

        fn makeHc(seed: u64, with_inj: bool, st: Stream) !hc.HcWeights {
            const nw = try detArr(seed + 1, &[_]c_int{ hc_cnt, hidden }, 0.5, st);
            errdefer _ = mlx.mlx_array_free(nw);
            var dn = try makeH8(seed + 2, 256, hc_w, 0.04, st);
            errdefer dn.deinit();
            var up = try makeH8(seed + 3, hc_w, 256, 0.04, st);
            errdefer up.deinit();
            const inj: ?h8l.LinearWeight = if (with_inj) .{ .bf16 = try detArr(seed + 4, &[_]c_int{ hc_w, hc_cnt }, 0.05, st) } else null;
            var out_hc: hc.HcWeights = .{ .norm_w = nw, .down = dn, .up = up, .inject = inj };
            try hc.prepareUpJhs(&out_hc, @intCast(hc_cnt), @intCast(hidden), st);
            syncArrs(&.{ out_hc.norm_w, out_hc.up_jhs_q, out_hc.up_jhs_s });
            return out_hc;
        }

        fn assertBitEqual(a_arr: Array, b_arr: Array, st: Stream) !void {
            if ((a_arr.ctx == null) != (b_arr.ctx == null)) return error.BatchPrefillDeterminismMismatch;
            if (a_arr.ctx == null) return;
            var eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(eq);
            try mlx.check(mlx.mlx_equal(&eq, a_arr, b_arr, st));
            var all_eq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(all_eq);
            try mlx.check(mlx.mlx_all(&all_eq, eq, false, st));
            try mlx.check(mlx.mlx_array_eval(all_eq));
            var same = false;
            try mlx.check(mlx.mlx_array_item_bool(&same, all_eq));
            if (!same) return error.BatchPrefillDeterminismMismatch;
        }

        fn assertClose(a_arr: Array, b_arr: Array, tol: f32, st: Stream) !void {
            if ((a_arr.ctx == null) != (b_arr.ctx == null)) return error.BatchPrefillParityMismatch;
            if (a_arr.ctx == null) return;
            const ash = mlx.getShape(a_arr);
            const bsh = mlx.getShape(b_arr);
            if (ash.len != bsh.len) return error.BatchPrefillParityShapeMismatch;
            for (ash, bsh) |da, db| {
                if (da != db) return error.BatchPrefillParityShapeMismatch;
            }
            var af = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(af);
            var bf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bf);
            try mlx.check(mlx.mlx_astype(&af, a_arr, .float32, st));
            try mlx.check(mlx.mlx_astype(&bf, b_arr, .float32, st));
            var diff = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(diff);
            try mlx.check(mlx.mlx_subtract(&diff, af, bf, st));
            var adiff = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(adiff);
            try mlx.check(mlx.mlx_abs(&adiff, diff, st));
            var mx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mx);
            try mlx.check(mlx.mlx_max(&mx, adiff, false, st));
            try mlx.check(mlx.mlx_array_eval(mx));
            const max_err_ptr = mlx.mlx_array_data_float32(mx) orelse return error.BatchPrefillParityMismatch;
            if (!(max_err_ptr[0] <= tol)) return error.BatchPrefillParityMismatch;
        }

        fn freeOut(o: *abi.ForwardOut) void {
            if (o.logits.ctx != null) {
                var lf: Array = .{ .ctx = o.logits.ctx };
                cmm.freeArr(&lf);
                o.logits = .{ .ctx = null };
            }
            if (o.hidden.ctx != null) {
                var hf: Array = .{ .ctx = o.hidden.ctx };
                cmm.freeArr(&hf);
                o.hidden = .{ .ctx = null };
            }
        }
    };

    const empty_lw: h8l.LinearWeight = .{ .bf16 = .{ .ctx = null } };
    var ones_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_h);
    try mlx.check(mlx.mlx_ones(&ones_h, &[_]c_int{hidden}, 1, .bfloat16, s));

    const embed_w = try helper.detArr(2101, &[_]c_int{ vocab, hidden }, 0.1, s);
    defer _ = mlx.mlx_array_free(embed_w);
    const lm_w = try helper.detArr(2102, &[_]c_int{ hidden, vocab }, 0.05, s);
    defer _ = mlx.mlx_array_free(lm_w);

    var hc_a0 = try helper.makeHc(2200, true, s);
    defer hc_a0.deinit();
    var hc_m0 = try helper.makeHc(2300, true, s);
    defer hc_m0.deinit();
    var hc_a1 = try helper.makeHc(2400, true, s);
    defer hc_a1.deinit();
    var hc_m1 = try helper.makeHc(2500, true, s);
    defer hc_m1.deinit();
    var mix_hc = try helper.makeHc(2600, false, s);
    defer mix_hc.deinit();

    var a_log_bf = try helper.detArr(2700, &[_]c_int{hv}, 0.2, s);
    defer cmm.freeArr(&a_log_bf);
    var a_log = mlx.mlx_array_new();
    defer cmm.freeArr(&a_log);
    try mlx.check(mlx.mlx_astype(&a_log, a_log_bf, .float32, s));
    var jqkvz = try helper.makeH8(2710, conv_dim + value_dim, hidden, 0.04, s);
    defer jqkvz.deinit();
    var jab_w: h8l.LinearWeight = .{ .bf16 = try helper.detArr(2720, &[_]c_int{ hidden, 2 * hv }, 0.05, s) };
    defer jab_w.deinit();
    var gdn_out_w = try helper.makeH8(2730, hidden, value_dim, 0.04, s);
    defer gdn_out_w.deinit();
    var conv1d_w = try helper.detArr(2740, &[_]c_int{ conv_dim, 4, 1 }, 0.05, s);
    defer cmm.freeArr(&conv1d_w);
    var dt_bias = try helper.detArr(2750, &[_]c_int{hv}, 0.1, s);
    defer cmm.freeArr(&dt_bias);
    var gdn_norm_w = try helper.detArr(2760, &[_]c_int{dv}, 0.5, s);
    defer cmm.freeArr(&gdn_norm_w);

    const gdn_w: gdn.GdnWeights = .{
        .in_proj_qkv = empty_lw,
        .in_proj_z = empty_lw,
        .in_proj_a = empty_lw,
        .in_proj_b = empty_lw,
        .joined_qkvz = jqkvz,
        .joined_ab = jab_w,
        .out_proj = gdn_out_w,
        .conv1d_w = conv1d_w,
        .a_log = a_log,
        .a_log_bf16 = a_log_bf,
        .dt_bias = dt_bias,
        .norm_w = gdn_norm_w,
    };

    var attn_o = try helper.makeH8(2800, hidden, 4096, 0.04, s);
    defer attn_o.deinit();
    var attn_qn = try helper.detArr(2810, &[_]c_int{256}, 0.5, s);
    defer cmm.freeArr(&attn_qn);
    var attn_kn = try helper.detArr(2820, &[_]c_int{256}, 0.5, s);
    defer cmm.freeArr(&attn_kn);
    var attn_iqn = try helper.detArr(2830, &[_]c_int{128}, 0.5, s);
    defer cmm.freeArr(&attn_iqn);
    var attn_ikn = try helper.detArr(2840, &[_]c_int{128}, 0.5, s);
    defer cmm.freeArr(&attn_ikn);
    var attn_jqkvi = try helper.makeH8(2850, 9856, hidden, 0.04, s);
    defer attn_jqkvi.deinit();

    const attn_w: attn.FullAttnWeights = .{
        .q_proj = empty_lw,
        .k_proj = empty_lw,
        .v_proj = empty_lw,
        .o_proj = attn_o,
        .q_norm = attn_qn,
        .k_norm = attn_kn,
        .idx_qk = empty_lw,
        .idx_q_norm = attn_iqn,
        .idx_k_norm = attn_ikn,
        .joined_qkvi = attn_jqkvi,
    };

    const gu_bf = try helper.detArr(2900, &[_]c_int{ n_e * 2 * inter, hidden }, 0.04, s);
    defer _ = mlx.mlx_array_free(gu_bf);
    var q_gu = try tnx.quantizeI8(gu_bf, tnx.hint8Format(@intCast(hidden)).?, .w, s);
    defer q_gu.deinit();
    const dn_bf = try helper.detArr(2910, &[_]c_int{ n_e * hidden, inter }, 0.04, s);
    defer _ = mlx.mlx_array_free(dn_bf);
    var q_dn = try tnx.quantizeI8(dn_bf, tnx.hint8Format(@intCast(inter)).?, .w, s);
    defer q_dn.deinit();

    var gu_q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_q3);
    var gu_s_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_s_t);
    var gu_s3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gu_s3);
    var dn_q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_q3);
    var dn_s_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_s_t);
    var dn_s3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dn_s3);
    try mlx.check(mlx.mlx_reshape(&gu_q3, q_gu.q, &[_]c_int{ n_e, 2 * inter, hidden }, 3, s));
    try mlx.check(mlx.mlx_transpose(&gu_s_t, q_gu.s, s));
    try mlx.check(mlx.mlx_reshape(&gu_s3, gu_s_t, &[_]c_int{ n_e, 2 * inter, @divExact(hidden, 256) }, 3, s));
    try mlx.check(mlx.mlx_reshape(&dn_q3, q_dn.q, &[_]c_int{ n_e, hidden, inter }, 3, s));
    try mlx.check(mlx.mlx_transpose(&dn_s_t, q_dn.s, s));
    try mlx.check(mlx.mlx_reshape(&dn_s3, dn_s_t, &[_]c_int{ n_e, hidden, @divExact(inter, 256) }, 3, s));

    var moe_w: h8m.MoeWeights = .{
        .router = .{ .bf16 = try helper.detArr(2920, &[_]c_int{ hidden, n_e }, 0.05, s) },
        .routed = .{ .hint8 = .{
            .gate_up_q = try cmm.cloneArr(gu_q3),
            .gate_up_s = try cmm.cloneArr(gu_s3),
            .down_q = try cmm.cloneArr(dn_q3),
            .down_s = try cmm.cloneArr(dn_s3),
        } },
        .shared_gate = empty_lw,
        .shared_up = empty_lw,
        .shared_gate_up = try helper.makeH8(2930, 2 * inter, hidden, 0.04, s),
        .shared_down = try helper.makeH8(2940, hidden, inter, 0.04, s),
        .shared_expert_gate = .{ .bf16 = try helper.detArr(2950, &[_]c_int{ hidden, 1 }, 0.05, s) },
    };
    defer moe_w.deinit();

    var mdl_layers = [2]load_mod.Layer{
        .{ .hc_attn = hc_a0, .hc_mlp = hc_m0, .ple = null, .attn = .{ .linear = gdn_w }, .moe = moe_w },
        .{ .hc_attn = hc_a1, .hc_mlp = hc_m1, .ple = null, .attn = .{ .full = attn_w }, .moe = moe_w },
    };
    var mdl: load_mod.LoadedModel = .{
        .allocator = allocator,
        .config = &cfg,
        .s = s,
        .embed_w = try cmm.cloneArr(embed_w),
        .lm_head = .{ .bf16 = try cmm.cloneArr(lm_w) },
        .layers = &mdl_layers,
        .mixer = mix_hc,
        .ones_hidden = try cmm.cloneArr(ones_h),
        .ple_hash = try ple_table.NgramHash.init(64, 3, 2, 128, 1, 777, 1, 0),
        .ple_table = .{
            .allocator = allocator,
            .files = &.{},
            .shards = &.{},
            .rows = 0,
            .dim = 0,
            .payload_bytes = 0,
        },
    };
    defer {
        cmm.freeArr(&mdl.embed_w);
        mdl.lm_head.deinit();
        cmm.freeArr(&mdl.ones_hidden);
        mdl.gdn_scratch.deinit();
    }
    try gdn.ensureScratch(&cfg, &mdl.gdn_scratch, s);
    syncArrs(&.{ ones_h, mdl.gdn_scratch.eps_arr, gu_q3, gu_s3, dn_q3, dn_s3 });

    // Case 1: B=4 heterogeneous prefill lengths [64, 96, 128, 72], .last_row, no hidden.
    // Case 2: B=4 short + mixed want_hidden [16, 32, 64, 8], mixed logits {.last_row, .last_row, .none, .last_row}.
    // Case 3: B=2 all_rows + last_row [32, 48].
    const CaseSpec = struct {
        n_lanes: usize,
        lens: [4]u32,
        want_hid: [4]bool,
        log_mode: [4]abi.Logits,
    };
    const cases = [_]CaseSpec{
        .{ .n_lanes = 4, .lens = .{ 64, 96, 128, 72 }, .want_hid = .{ false, false, false, false }, .log_mode = .{ .last_row, .last_row, .last_row, .last_row } },
        .{ .n_lanes = 4, .lens = .{ 16, 32, 64, 8 }, .want_hid = .{ true, false, true, false }, .log_mode = .{ .last_row, .last_row, .none, .last_row } },
        .{ .n_lanes = 2, .lens = .{ 32, 48, 0, 0 }, .want_hid = .{ false, true, false, false }, .log_mode = .{ .all_rows, .last_row, .none, .none } },
    };

    for (cases, 0..) |cs, ci| {
        const nl = cs.n_lanes;
        var tok_bufs: [4][]u32 = @splat(&.{});
        defer for (tok_bufs[0..nl]) |tb| {
            if (tb.len > 0) allocator.free(tb);
        };
        for (0..nl) |k| {
            tok_bufs[k] = try allocator.alloc(u32, cs.lens[k]);
            for (tok_bufs[k], 0..) |*tk, ti| {
                tk.* = @intCast((ci * 131 + k * 37 + ti * 7 + 3) % @as(usize, @intCast(vocab)));
            }
        }

        // Run solo reference + batched run 1 + batched run 2.
        var solo_caches: [4]MockCache = @splat(.{});
        defer for (solo_caches[0..nl]) |*mc| mc.deinit();
        var bat1_caches: [4]MockCache = @splat(.{});
        defer for (bat1_caches[0..nl]) |*mc| mc.deinit();
        var bat2_caches: [4]MockCache = @splat(.{});
        defer for (bat2_caches[0..nl]) |*mc| mc.deinit();

        var solo_slots: [4]SlotState = undefined;
        var bat1_slots: [4]SlotState = undefined;
        var bat2_slots: [4]SlotState = undefined;
        var init_cnt: usize = 0;
        defer for (0..init_cnt) |k| {
            solo_slots[k].deinit();
            bat1_slots[k].deinit();
            bat2_slots[k].deinit();
        };
        for (0..nl) |k| {
            solo_slots[k] = try SlotState.init(allocator, mdl.layers.len);
            bat1_slots[k] = try SlotState.init(allocator, mdl.layers.len);
            bat2_slots[k] = try SlotState.init(allocator, mdl.layers.len);
            init_cnt = k + 1;
        }

        var solo_outs: [4]abi.ForwardOut = @splat(.{});
        defer for (solo_outs[0..nl]) |*o| helper.freeOut(o);
        var bat1_outs: [4]abi.ForwardOut = @splat(.{});
        defer for (bat1_outs[0..nl]) |*o| helper.freeOut(o);
        var bat2_outs: [4]abi.ForwardOut = @splat(.{});
        defer for (bat2_outs[0..nl]) |*o| helper.freeOut(o);

        const pos_zeros: [4]u32 = @splat(0);
        const sids_solo: [4]u32 = .{ 10, 11, 12, 13 };
        const sids_bat1: [4]u32 = .{ 20, 21, 22, 23 };
        const sids_bat2: [4]u32 = .{ 30, 31, 32, 33 };
        var solo_handles: [4]abi.Handle = undefined;
        var bat1_handles: [4]abi.Handle = undefined;
        var bat2_handles: [4]abi.Handle = undefined;
        var fs_bat1: [4]abi.Forward = undefined;
        var fs_bat2: [4]abi.Forward = undefined;
        var bat1_ptrs: [4]*SlotState = undefined;
        var bat2_ptrs: [4]*SlotState = undefined;
        const mtp_nulls: [4]?*mtp_mod.MtpSlotState = @splat(null);

        for (0..nl) |k| {
            solo_handles[k] = &solo_caches[k];
            bat1_handles[k] = &bat1_caches[k];
            bat2_handles[k] = &bat2_caches[k];
            bat1_ptrs[k] = &bat1_slots[k];
            bat2_ptrs[k] = &bat2_slots[k];

            const f_solo: abi.Forward = .{
                .mode = .prefill,
                .rows = cs.lens[k],
                .tokens = .of(tok_bufs[k]),
                .positions = .of(pos_zeros[k .. k + 1]),
                .slots = .of(sids_solo[k .. k + 1]),
                .caches = .of(solo_handles[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = cs.log_mode[k],
                .want_hidden = cs.want_hid[k],
            };
            try forward(&mdl, &solo_slots[k], null, &f_solo, &solo_outs[k]);

            fs_bat1[k] = .{
                .mode = .prefill,
                .rows = cs.lens[k],
                .tokens = .of(tok_bufs[k]),
                .positions = .of(pos_zeros[k .. k + 1]),
                .slots = .of(sids_bat1[k .. k + 1]),
                .caches = .of(bat1_handles[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = cs.log_mode[k],
                .want_hidden = cs.want_hid[k],
            };
            fs_bat2[k] = .{
                .mode = .prefill,
                .rows = cs.lens[k],
                .tokens = .of(tok_bufs[k]),
                .positions = .of(pos_zeros[k .. k + 1]),
                .slots = .of(sids_bat2[k .. k + 1]),
                .caches = .of(bat2_handles[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = cs.log_mode[k],
                .want_hidden = cs.want_hid[k],
            };
        }

        try forwardPrefillGroup(&mdl, bat1_ptrs[0..nl], mtp_nulls[0..nl], fs_bat1[0..nl], bat1_outs[0..nl]);
        try forwardPrefillGroup(&mdl, bat2_ptrs[0..nl], mtp_nulls[0..nl], fs_bat2[0..nl], bat2_outs[0..nl]);

        for (0..nl) |k| {
            // 0-ULP bit-for-bit repeat determinism between Run 1 and Run 2.
            try helper.assertBitEqual(.{ .ctx = bat1_outs[k].logits.ctx }, .{ .ctx = bat2_outs[k].logits.ctx }, s);
            try helper.assertBitEqual(.{ .ctx = bat1_outs[k].hidden.ctx }, .{ .ctx = bat2_outs[k].hidden.ctx }, s);
            try helper.assertBitEqual(bat1_caches[k].conv, bat2_caches[k].conv, s);
            try helper.assertBitEqual(bat1_caches[k].ssm, bat2_caches[k].ssm, s);
            try helper.assertBitEqual(bat1_caches[k].k, bat2_caches[k].k, s);
            try helper.assertBitEqual(bat1_caches[k].v, bat2_caches[k].v, s);

            // Parity vs solo `forward` (tight BF16 tolerance accounting for M-tile differences).
            try helper.assertClose(.{ .ctx = solo_outs[k].logits.ctx }, .{ .ctx = bat1_outs[k].logits.ctx }, 0.05, s);
            try helper.assertClose(.{ .ctx = solo_outs[k].hidden.ctx }, .{ .ctx = bat1_outs[k].hidden.ctx }, 0.05, s);
            try helper.assertClose(solo_caches[k].conv, bat1_caches[k].conv, 0.05, s);
            try helper.assertClose(solo_caches[k].ssm, bat1_caches[k].ssm, 0.05, s);
            try helper.assertClose(solo_caches[k].k, bat1_caches[k].k, 0.05, s);
            try helper.assertClose(solo_caches[k].v, bat1_caches[k].v, 0.05, s);
        }
    }

    // Continuation (`offset > 0` after chunk 0) with mixed `seq_len == 1` `.decode` row,
    // verified under both FP32 (`ssm_state_f32 = true`) and BF16 (`ssm_state_f32 = false`) SSM states.
    for ([_]bool{ true, false }, 0..) |st_f32, mi| {
        var cfg_m = cfg;
        cfg_m.ssm_state_f32 = st_f32;
        const exp_ssm_dt: mlx.mlx_dtype = if (st_f32) .float32 else .bfloat16;

        var mdl_m: load_mod.LoadedModel = .{
            .allocator = allocator,
            .config = &cfg_m,
            .s = s,
            .embed_w = try cmm.cloneArr(embed_w),
            .lm_head = .{ .bf16 = try cmm.cloneArr(lm_w) },
            .layers = &mdl_layers,
            .mixer = mix_hc,
            .ones_hidden = try cmm.cloneArr(ones_h),
            .ple_hash = mdl.ple_hash,
            .ple_table = mdl.ple_table,
        };
        defer {
            cmm.freeArr(&mdl_m.embed_w);
            mdl_m.lm_head.deinit();
            cmm.freeArr(&mdl_m.ones_hidden);
            mdl_m.gdn_scratch.deinit();
        }
        try gdn.ensureScratch(&cfg_m, &mdl_m.gdn_scratch, s);
        syncArrs(&.{ mdl_m.gdn_scratch.eps_arr, mdl_m.gdn_scratch.ssm_zero_init });

        const nl_c: usize = 3;
        const chunk0_lens = [3]u32{ 32, 48, 16 };
        const chunk1_lens = [3]u32{ 16, 1, 24 };
        const chunk1_modes = [3]abi.Mode{ .prefill, .decode, .prefill };
        const want_hid0 = [3]bool{ false, true, false };
        const want_hid1 = [3]bool{ true, true, false };
        const log_mode0 = [3]abi.Logits{ .last_row, .last_row, .last_row };
        const log_mode1 = [3]abi.Logits{ .last_row, .last_row, .last_row };

        var tok0_bufs: [3][]u32 = @splat(&.{});
        defer for (&tok0_bufs) |tb| {
            if (tb.len > 0) allocator.free(tb);
        };
        var tok1_bufs: [3][]u32 = @splat(&.{});
        defer for (&tok1_bufs) |tb| {
            if (tb.len > 0) allocator.free(tb);
        };
        for (0..nl_c) |k| {
            tok0_bufs[k] = try allocator.alloc(u32, chunk0_lens[k]);
            for (tok0_bufs[k], 0..) |*tk, ti| {
                tk.* = @intCast((mi * 173 + k * 41 + ti * 11 + 5) % @as(usize, @intCast(vocab)));
            }
            tok1_bufs[k] = try allocator.alloc(u32, chunk1_lens[k]);
            for (tok1_bufs[k], 0..) |*tk, ti| {
                tk.* = @intCast((mi * 197 + k * 53 + ti * 13 + 9) % @as(usize, @intCast(vocab)));
            }
        }

        var solo_c: [3]MockCache = @splat(.{});
        defer for (&solo_c) |*mc| mc.deinit();
        var bat1_c: [3]MockCache = @splat(.{});
        defer for (&bat1_c) |*mc| mc.deinit();
        var bat2_c: [3]MockCache = @splat(.{});
        defer for (&bat2_c) |*mc| mc.deinit();

        var solo_s: [3]SlotState = undefined;
        var bat1_s: [3]SlotState = undefined;
        var bat2_s: [3]SlotState = undefined;
        var init_c: usize = 0;
        defer for (0..init_c) |k| {
            solo_s[k].deinit();
            bat1_s[k].deinit();
            bat2_s[k].deinit();
        };
        for (0..nl_c) |k| {
            solo_s[k] = try SlotState.init(allocator, mdl_m.layers.len);
            bat1_s[k] = try SlotState.init(allocator, mdl_m.layers.len);
            bat2_s[k] = try SlotState.init(allocator, mdl_m.layers.len);
            init_c = k + 1;
        }

        var solo_o: [3]abi.ForwardOut = @splat(.{});
        defer for (&solo_o) |*o| helper.freeOut(o);
        var bat1_o: [3]abi.ForwardOut = @splat(.{});
        defer for (&bat1_o) |*o| helper.freeOut(o);
        var bat2_o: [3]abi.ForwardOut = @splat(.{});
        defer for (&bat2_o) |*o| helper.freeOut(o);

        const pos0_z: [3]u32 = @splat(0);
        const pos1_off: [3]u32 = chunk0_lens;
        const sids_s: [3]u32 = .{ 40, 41, 42 };
        const sids_b1: [3]u32 = .{ 50, 51, 52 };
        const sids_b2: [3]u32 = .{ 60, 61, 62 };
        var solo_h: [3]abi.Handle = undefined;
        var bat1_h: [3]abi.Handle = undefined;
        var bat2_h: [3]abi.Handle = undefined;
        var fs_b1: [3]abi.Forward = undefined;
        var fs_b2: [3]abi.Forward = undefined;
        var bat1_p: [3]*SlotState = undefined;
        var bat2_p: [3]*SlotState = undefined;
        const mtp_n: [3]?*mtp_mod.MtpSlotState = @splat(null);

        // Chunk 0 (offset = 0).
        for (0..nl_c) |k| {
            solo_h[k] = &solo_c[k];
            bat1_h[k] = &bat1_c[k];
            bat2_h[k] = &bat2_c[k];
            bat1_p[k] = &bat1_s[k];
            bat2_p[k] = &bat2_s[k];

            const f_s0: abi.Forward = .{
                .mode = .prefill,
                .rows = chunk0_lens[k],
                .tokens = .of(tok0_bufs[k]),
                .positions = .of(pos0_z[k .. k + 1]),
                .slots = .of(sids_s[k .. k + 1]),
                .caches = .of(solo_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode0[k],
                .want_hidden = want_hid0[k],
            };
            try forward(&mdl_m, &solo_s[k], null, &f_s0, &solo_o[k]);

            fs_b1[k] = .{
                .mode = .prefill,
                .rows = chunk0_lens[k],
                .tokens = .of(tok0_bufs[k]),
                .positions = .of(pos0_z[k .. k + 1]),
                .slots = .of(sids_b1[k .. k + 1]),
                .caches = .of(bat1_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode0[k],
                .want_hidden = want_hid0[k],
            };
            fs_b2[k] = .{
                .mode = .prefill,
                .rows = chunk0_lens[k],
                .tokens = .of(tok0_bufs[k]),
                .positions = .of(pos0_z[k .. k + 1]),
                .slots = .of(sids_b2[k .. k + 1]),
                .caches = .of(bat2_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode0[k],
                .want_hidden = want_hid0[k],
            };
        }

        try forwardPrefillGroup(&mdl_m, &bat1_p, &mtp_n, &fs_b1, &bat1_o);
        try forwardPrefillGroup(&mdl_m, &bat2_p, &mtp_n, &fs_b2, &bat2_o);

        for (0..nl_c) |k| {
            if (mlx.mlx_array_dtype(bat1_c[k].ssm) != exp_ssm_dt) return error.BatchPrefillParityMismatch;
            try helper.assertBitEqual(.{ .ctx = bat1_o[k].logits.ctx }, .{ .ctx = bat2_o[k].logits.ctx }, s);
            try helper.assertBitEqual(.{ .ctx = bat1_o[k].hidden.ctx }, .{ .ctx = bat2_o[k].hidden.ctx }, s);
            try helper.assertBitEqual(bat1_c[k].conv, bat2_c[k].conv, s);
            try helper.assertBitEqual(bat1_c[k].ssm, bat2_c[k].ssm, s);
            try helper.assertBitEqual(bat1_c[k].k, bat2_c[k].k, s);
            try helper.assertBitEqual(bat1_c[k].v, bat2_c[k].v, s);

            try helper.assertClose(.{ .ctx = solo_o[k].logits.ctx }, .{ .ctx = bat1_o[k].logits.ctx }, 0.05, s);
            try helper.assertClose(.{ .ctx = solo_o[k].hidden.ctx }, .{ .ctx = bat1_o[k].hidden.ctx }, 0.05, s);
            try helper.assertClose(solo_c[k].conv, bat1_c[k].conv, 0.05, s);
            try helper.assertClose(solo_c[k].ssm, bat1_c[k].ssm, 0.05, s);
            try helper.assertClose(solo_c[k].k, bat1_c[k].k, 0.05, s);
            try helper.assertClose(solo_c[k].v, bat1_c[k].v, 0.05, s);

            helper.freeOut(&solo_o[k]);
            helper.freeOut(&bat1_o[k]);
            helper.freeOut(&bat2_o[k]);
        }

        // Chunk 1 (continuation `offset > 0` with mixed `seq_len == 1` `.decode` row on lane 1).
        for (0..nl_c) |k| {
            const f_s1: abi.Forward = .{
                .mode = chunk1_modes[k],
                .rows = chunk1_lens[k],
                .tokens = .of(tok1_bufs[k]),
                .positions = .of(pos1_off[k .. k + 1]),
                .slots = .of(sids_s[k .. k + 1]),
                .caches = .of(solo_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode1[k],
                .want_hidden = want_hid1[k],
            };
            try forward(&mdl_m, &solo_s[k], null, &f_s1, &solo_o[k]);

            fs_b1[k] = .{
                .mode = chunk1_modes[k],
                .rows = chunk1_lens[k],
                .tokens = .of(tok1_bufs[k]),
                .positions = .of(pos1_off[k .. k + 1]),
                .slots = .of(sids_b1[k .. k + 1]),
                .caches = .of(bat1_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode1[k],
                .want_hidden = want_hid1[k],
            };
            fs_b2[k] = .{
                .mode = chunk1_modes[k],
                .rows = chunk1_lens[k],
                .tokens = .of(tok1_bufs[k]),
                .positions = .of(pos1_off[k .. k + 1]),
                .slots = .of(sids_b2[k .. k + 1]),
                .caches = .of(bat2_h[k .. k + 1]),
                .cache_ops = &MockCache.ops,
                .logits = log_mode1[k],
                .want_hidden = want_hid1[k],
            };
        }

        try forwardPrefillGroup(&mdl_m, &bat1_p, &mtp_n, &fs_b1, &bat1_o);
        try forwardPrefillGroup(&mdl_m, &bat2_p, &mtp_n, &fs_b2, &bat2_o);

        for (0..nl_c) |k| {
            if (mlx.mlx_array_dtype(bat1_c[k].ssm) != exp_ssm_dt) return error.BatchPrefillParityMismatch;
            try helper.assertBitEqual(.{ .ctx = bat1_o[k].logits.ctx }, .{ .ctx = bat2_o[k].logits.ctx }, s);
            try helper.assertBitEqual(.{ .ctx = bat1_o[k].hidden.ctx }, .{ .ctx = bat2_o[k].hidden.ctx }, s);
            try helper.assertBitEqual(bat1_c[k].conv, bat2_c[k].conv, s);
            try helper.assertBitEqual(bat1_c[k].ssm, bat2_c[k].ssm, s);
            try helper.assertBitEqual(bat1_c[k].k, bat2_c[k].k, s);
            try helper.assertBitEqual(bat1_c[k].v, bat2_c[k].v, s);

            try helper.assertClose(.{ .ctx = solo_o[k].logits.ctx }, .{ .ctx = bat1_o[k].logits.ctx }, 0.05, s);
            try helper.assertClose(.{ .ctx = solo_o[k].hidden.ctx }, .{ .ctx = bat1_o[k].hidden.ctx }, 0.05, s);
            try helper.assertClose(solo_c[k].conv, bat1_c[k].conv, 0.05, s);
            try helper.assertClose(solo_c[k].ssm, bat1_c[k].ssm, 0.05, s);
            try helper.assertClose(solo_c[k].k, bat1_c[k].k, 0.05, s);
            try helper.assertClose(solo_c[k].v, bat1_c[k].v, 0.05, s);
        }
    }
}
