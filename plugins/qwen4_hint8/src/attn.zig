//! Full attention (Gated GQA + QK-Norm + partial RoPE + QSA sparse indexer) for Qwen4-35B-A3B.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const abi = kit.abi.plugin;
const log = kit.log;
const attn256 = kit.blocks.attention.attn256;
const sdpa = kit.blocks.attention.sdpa;
const gates = kit.blocks.attention.gates;
const qk_norm_rope = kit.blocks.rope.qk_norm_rope;
const tnx = @import("turbonax");
const cmm = @import("common.zig");
const round_writes = @import("round_writes.zig");
const h8l = @import("hint8_linear.zig");
const hessian = @import("hessian.zig");
const cfg_mod = @import("../config.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

var g_attn_bat_dense_logged: std.atomic.Value(bool) = .init(false);
var g_attn_bat_sparse_logged: std.atomic.Value(bool) = .init(false);
var g_attn_bat_mixed_logged: std.atomic.Value(bool) = .init(false);
var g_sparse_tail_logged: std.atomic.Value(bool) = .init(false);
var g_attn_oproj_nax_min_m: std.atomic.Value(c_int) = .init(-1); // -1=unset, 0=off(default), >=1=min seq_len
var g_qsa_mixed_batch_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_batch_tail_commit_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_group_kv_pool_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_kv_pool_async_deps_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'/'true'), 2=disabled(default)
var g_qsa_score_pooled_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'/'true'), 2=disabled(default)
var g_group_kv_pool_cap: std.atomic.Value(c_int) = .init(0); // 0=unset, cached 512..16384 (default 2048)
var g_batch_sparse_sdpa_mode: std.atomic.Value(u8) = .init(255); // 255=unset, else 0 or '1'..'4'

/// Whether mixed dense (`kb == 0`) + sparse QSA batching is enabled
/// (`MLX_SERVE_QWEN4_QSA_MIXED_BATCH=1`, default false).
pub fn qsaMixedBatchEnabled() bool {
    const cached = g_qsa_mixed_batch_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_MIXED_BATCH")) |v| v[0] == '1' else false;
    g_qsa_mixed_batch_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether batched QSA tail+block commit (`qsaTailCommitBatch`, `QSA_KERNEL == 38`) is enabled
/// (`MLX_SERVE_QWEN4_QSA_BATCH_TAIL_COMMIT=1`, default false).
pub fn qsaBatchTailCommitEnabled() bool {
    const cached = g_qsa_batch_tail_commit_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_BATCH_TAIL_COMMIT")) |v| v[0] == '1' else false;
    g_qsa_batch_tail_commit_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in Wave 14B persistent trunk `GroupKvPool` + `GroupQsaPool` (`MLX_SERVE_QWEN4_GROUP_KV_POOL=1`, default OFF):
/// replaces `B_CAP=12` chunked SDPA + per-lane `cache_ops.append` + per-lane QSA tail/block commits with
/// single-launch `K40` (`qsaGatherSdpaTreePooled`), `K41` (`qsaKvPoolAppendBatch`), and `K42` (`qsaPoolCommitTailsAndBlocks`).
pub fn groupKvPoolEnabled() bool {
    const cached = g_group_kv_pool_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = cfg_mod.groupKvPoolEnabled();
    g_group_kv_pool_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Opt-in non-blocking `mlx_async_eval` dependency flushes for `TrunkGroupKvPool` GPU-only
/// consumers on the same Metal stream `m.s` (`MLX_SERVE_QWEN4_KV_POOL_ASYNC_DEPS=1`, default OFF).
pub fn kvPoolAsyncDepsEnabled() bool {
    const cached = g_kv_pool_async_deps_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_KV_POOL_ASYNC_DEPS")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_kv_pool_async_deps_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Overrides `kvPoolAsyncDepsEnabled()` for unit/GPU tests (`0`=unset, `1`=force on, `2`=force off).
pub fn setKvPoolAsyncDepsOverrideForTest(val: u8) u8 {
    return g_kv_pool_async_deps_flag.swap(val, .monotonic);
}

/// Opt-in Wave 28B single-dispatch pooled QSA scorer (`QSA_KERNEL == 43`, `tnx.qsa.qsaScoreDecodePooled`)
/// + batch-256 `tnx.qsa.qsaSelectTopBlocksBatch` (`MLX_SERVE_QWEN4_QSA_SCORE_POOLED=0|1`, default OFF).
/// Eliminates per-lane `mlx_slice` on `pooled_k_pool`/`raw_tail_pool`, `qsaPoolDepBarrier` copies,
/// and 16-lane chunking/concatenation when `TrunkGroupKvPool` is active (`n_lanes <= 256`).
pub fn qsaScorePooledEnabled() bool {
    const cached = g_qsa_score_pooled_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_POOLED")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_qsa_score_pooled_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Overrides `qsaScorePooledEnabled()` for unit/GPU tests (`0`=unset, `1`=force on, `2`=force off).
pub fn setQsaScorePooledOverrideForTest(val: u8) u8 {
    return g_qsa_score_pooled_flag.swap(val, .monotonic);
}

/// Per-slot KV capacity (`kv_cap`, multiple of 4, default `2048`, clamped `512..16384`) for `TrunkGroupKvPool`
/// (`MLX_SERVE_QWEN4_GROUP_KV_POOL_CAP`). Any batch where `hist_len + w > kv_cap` cleanly exports and falls back.
pub fn groupKvPoolMaxCap() c_int {
    const cached = g_group_kv_pool_cap.load(.monotonic);
    if (cached > 0) return cached;
    const raw_v: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_GROUP_KV_POOL_CAP")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.fmt.parseInt(c_int, sp, 10) catch 2048;
    } else 2048;
    const clamped: c_int = @max(@as(c_int, 512), @min(@as(c_int, 16384), raw_v));
    const aligned: c_int = @divTrunc(clamped, 4) * 4;
    g_group_kv_pool_cap.store(aligned, .monotonic);
    return aligned;
}

/// Returns true when persistent `TrunkGroupKvPool` is active for `c` (matches `config.facts()`
/// `owns_decode_state + slot_state` gating: `Caps.slot_state` exists, `groupKvPoolEnabled()`, and
/// transformer layer `0` is not a full-attention layer).
pub inline fn groupKvPoolActiveFor(c: *const cfg_mod.Config) bool {
    return @hasField(abi.Caps, "slot_state") and groupKvPoolEnabled() and !c.isFullLayer(0);
}

/// Maps full-attention index `qi` (`0..n_full-1`) and transformer layer index `li` to the host
/// `KVCache` entry index. When `groupKvPoolActiveFor(c)` is true, `config.facts()` declares
/// `owns_decode_state + slot_state` so the host advances `cache.step` in `settleRow`/`forwardBatched`,
/// and `!c.isFullLayer(0)` guarantees every full-attention layer has `li > 0`, ensuring `KVCache.update`
/// (`if (layer == 0) self.step += new_len`) never double-increments `cache.step` on solo fallback or pool export.
pub inline fn kvCacheLayerIdx(c: *const cfg_mod.Config, qi: u32, li: usize) u32 {
    if (groupKvPoolActiveFor(c)) {
        std.debug.assert(li > 0);
        return @intCast(li);
    }
    return qi;
}

/// Batch fan-out / fan-in collector for parallel disjoint-row `TrunkGroupKvPool` prefill writes.
/// Snapshots one input `kv_dep[qi]` and `qsa_dep[qi]` for all `n` disjoint pool rows in a layer so
/// all `trunkKvPoolWriteRow` and `trunkQsaPoolWriteRow` kernels execute concurrently on the GPU
/// instead of forming an `n`-deep serial Metal fence chain, then reduces the `n` output tokens into
/// a single `[1]` int32 dep per pool buffer via `concat + max_axis`.
pub const PrefillPoolBatchDeps = struct {
    kv_dep_in: Array = .{ .ctx = null },
    qsa_dep_in: Array = .{ .ctx = null },
    kv_deps: [TrunkGroupKvPool.max_pool_cap]Array = @splat(.{ .ctx = null }),
    kv_cnt: usize = 0,
    qsa_deps: [TrunkGroupKvPool.max_pool_cap * 2]Array = @splat(.{ .ctx = null }),
    qsa_cnt: usize = 0,

    pub fn begin(pool: *const TrunkGroupKvPool, qi: usize) PrefillPoolBatchDeps {
        return .{
            .kv_dep_in = pool.kv_dep[qi],
            .qsa_dep_in = pool.qsa_dep[qi],
        };
    }

    pub fn deinit(self: *PrefillPoolBatchDeps) void {
        for (self.kv_deps[0..self.kv_cnt]) |*kd| cmm.freeArr(kd);
        self.kv_cnt = 0;
        for (self.qsa_deps[0..self.qsa_cnt]) |*qd| cmm.freeArr(qd);
        self.qsa_cnt = 0;
    }

    pub fn finish(self: *PrefillPoolBatchDeps, pool: *TrunkGroupKvPool, qi: usize, s: Stream) !void {
        if (self.kv_cnt > 0) {
            const next_kdep: Array = if (self.kv_cnt == 1) blk_k1: {
                const a = self.kv_deps[0];
                self.kv_deps[0] = .{ .ctx = null };
                self.kv_cnt = 0;
                break :blk_k1 a;
            } else blk_kn: {
                const vec = mlx.mlx_vector_array_new_data(&self.kv_deps, self.kv_cnt);
                defer _ = mlx.mlx_vector_array_free(vec);
                var cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
                var red = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(red);
                try mlx.check(mlx.mlx_max_axis(&red, cat, 0, true, s));
                break :blk_kn red;
            };
            cmm.freeArr(&pool.kv_dep[qi]);
            pool.kv_dep[qi] = next_kdep;
            pool.kv_unscheduled = true;
        }
        if (self.qsa_cnt > 0) {
            const next_qdep: Array = if (self.qsa_cnt == 1) blk_q1: {
                const a = self.qsa_deps[0];
                self.qsa_deps[0] = .{ .ctx = null };
                self.qsa_cnt = 0;
                break :blk_q1 a;
            } else blk_qn: {
                const vec = mlx.mlx_vector_array_new_data(&self.qsa_deps, self.qsa_cnt);
                defer _ = mlx.mlx_vector_array_free(vec);
                var cat = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(cat);
                try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 0, s));
                var red = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(red);
                try mlx.check(mlx.mlx_max_axis(&red, cat, 0, true, s));
                break :blk_qn red;
            };
            cmm.freeArr(&pool.qsa_dep[qi]);
            pool.qsa_dep[qi] = next_qdep;
            pool.qsa_unscheduled = true;
            pool.qsa_dirty = true;
        }
    }
};

pub const PrefillKvPoolTarget = struct {
    pool: *TrunkGroupKvPool,
    qi: usize,
    row: usize,
    batch_deps: ?*PrefillPoolBatchDeps = null,
};

fn batchSparseSdpaMode() u8 {
    const cached = g_batch_sparse_sdpa_mode.load(.monotonic);
    if (cached != 255) return cached;
    const mode: u8 = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_SPARSE_SDPA")) |opt| opt[0] else 0;
    g_batch_sparse_sdpa_mode.store(mode, .monotonic);
    return mode;
}

fn attnOprojNaxMinM() c_int {
    const cached = g_attn_oproj_nax_min_m.load(.monotonic);
    if (cached >= 0) return cached;
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_OPROJ_NAX_MIN_M")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(c_int, sp, 10) catch break :blk 0;
        if (parsed < 1 or parsed > 32) break :blk 0;
        break :blk parsed;
    } else 0;
    g_attn_oproj_nax_min_m.store(val, .monotonic);
    return val;
}

pub const FullAttnWeights = struct {
    q_proj: LinearWeight, // [8192, 2048] -> [B, S, 16, 512] -> split (queries, gate)
    k_proj: LinearWeight, // [512, 2048]
    v_proj: LinearWeight, // [512, 2048]
    o_proj: LinearWeight, // [2048, 4096]
    q_norm: Array, // [256] BF16
    k_norm: Array, // [256] BF16
    idx_qk: LinearWeight, // [640, 2048]
    idx_q_norm: Array, // [128] BF16
    idx_k_norm: Array, // [128] BF16
    joined_qkvi: ?LinearWeight = null, // [9856, 2048] joined q|k|v|idx_qk
    joined_kvi: ?LinearWeight = null, // [1664, 2048] joined k|v|idx_qk (MTP prefill observeTrunk)

    pub fn deinit(self: *FullAttnWeights) void {
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
        cmm.freeArr(&self.q_norm);
        cmm.freeArr(&self.k_norm);
        self.idx_qk.deinit();
        cmm.freeArr(&self.idx_q_norm);
        cmm.freeArr(&self.idx_k_norm);
        if (self.joined_qkvi) |*jq| jq.deinit();
        if (self.joined_kvi) |*jk| jk.deinit();
    }
};

/// Per-slot per-full-layer QSA raw key leftover buffer & pooled block keys [1, nb, idx_hd].
pub const QsaSlotLayer = struct {
    pub const max_pending_k: usize = 32;

    raw_tail: Array = .{ .ctx = null }, // up to (ratio - 1) unpooled raw keys [1, <=3, idx_hd]
    prev_block_raw: Array = .{ .ctx = null }, // raw keys of last pooled block [1, ratio, idx_hd] for rewind
    pooled: Array = .{ .ctx = null }, // legacy contiguous view / test-injected pooled keys [1, nb, idx_hd]
    pooled_buf: Array = .{ .ctx = null }, // pre-allocated in-place append buffer [1, pooled_cap, idx_hd]
    pooled_q_buf: Array = .{ .ctx = null }, // cached INT8 quantized pooled keys [1, pooled_cap, idx_hd]
    pooled_s_buf: Array = .{ .ctx = null }, // cached f32 pooled key scales [pooled_cap]
    kv_preq: tnx.qsa.KvPreQuantState = .{}, // multi-chunk prefill KV INT8 cache (freed on decode)
    pending_k: [max_pending_k]Array = @splat(.{ .ctx = null }), // lazy 1-token raw keys deferred until flush
    pending_k_len: usize = 0,
    pending_k_toks: c_int = 0,
    pooled_len: c_int = 0,
    pooled_cap: c_int = 0,
    /// Rows `[0, pooled_q_len)` of `pooled_q_buf`/`pooled_s_buf` are current; the rest is built by the INT8 reader
    /// (`pooledQuantView`) from `pooled_buf`. Decode-width appends never write the INT8 cache: nothing reads it at those
    /// widths, and an unread lazy write pins an MLX event per block until the slot resets.
    pooled_q_len: c_int = 0,
    hist_len: c_int = 0,

    pub fn deinit(self: *QsaSlotLayer) void {
        cmm.freeArr(&self.raw_tail);
        cmm.freeArr(&self.prev_block_raw);
        cmm.freeArr(&self.pooled);
        cmm.freeArr(&self.pooled_buf);
        cmm.freeArr(&self.pooled_q_buf);
        cmm.freeArr(&self.pooled_s_buf);
        for (self.pending_k[0..self.pending_k_len]) |*pk| cmm.freeArr(pk);
        self.pending_k_len = 0;
        self.pending_k_toks = 0;
        self.kv_preq.deinit();
        self.pooled_len = 0;
        self.pooled_cap = 0;
        self.pooled_q_len = 0;
        self.hist_len = 0;
    }

    pub fn pooledCount(self: *const QsaSlotLayer) c_int {
        if (self.pooled_buf.ctx != null) return self.pooled_len;
        if (self.pooled.ctx != null) return mlx.getShape(self.pooled)[1];
        return 0;
    }

    /// Every array this layer keeps across rounds, for the round's write set (`round_writes.zig`): a commit puts them
    /// all, so none is left as an unevaluated graph.
    pub fn putHeld(self: *const QsaSlotLayer, writes: *round_writes.RoundWrites, alloc: std.mem.Allocator, when: round_writes.When) !void {
        try writes.putAll(alloc, &.{ self.raw_tail, self.prev_block_raw, self.pooled, self.pooled_buf, self.pooled_q_buf, self.pooled_s_buf }, when);
        try writes.putAll(alloc, self.pending_k[0..self.pending_k_len], when);
    }

    /// Every held array as a list, for a caller that evaluates them itself (prefill / plain-decode observation).
    pub fn heldArrays(self: *const QsaSlotLayer) [6]Array {
        return .{ self.raw_tail, self.prev_block_raw, self.pooled, self.pooled_buf, self.pooled_q_buf, self.pooled_s_buf };
    }

    pub fn pooledView(self: *const QsaSlotLayer, s: Stream) !Array {
        if (self.pooled_buf.ctx != null) {
            if (self.pooled_len <= 0) return .{ .ctx = null };
            const sh = mlx.getShape(self.pooled_buf);
            const st3 = [_]c_int{ 1, 1, 1 };
            var sl = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, self.pooled_buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], self.pooled_len, sh[2] }, 3, &st3, 3, s));
            return sl;
        }
        if (self.pooled.ctx != null) return try cmm.cloneArr(self.pooled);
        return .{ .ctx = null };
    }

    /// The INT8 pooled keys and their scales, rows `[0, pooled_len)`. The rows a decode-width append left out are
    /// quantized here first, from `pooled_buf`, with the same row-wise `qsaQuantPooledK` an eager append used, so the
    /// values are the eager ones bit for bit.
    pub fn pooledQuantView(self: *QsaSlotLayer, s: Stream) !?[2]Array {
        if (self.pooled_buf.ctx == null or self.pooled_q_buf.ctx == null or self.pooled_s_buf.ctx == null or self.pooled_len <= 0) return null;
        try self.syncQuant(s);
        const sh = mlx.getShape(self.pooled_q_buf);
        const st3 = [_]c_int{ 1, 1, 1 };
        const st1 = [_]c_int{1};
        var q_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, self.pooled_q_buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ sh[0], self.pooled_len, sh[2] }, 3, &st3, 3, s));
        var s_sl = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(s_sl);
        try mlx.check(mlx.mlx_slice(&s_sl, self.pooled_s_buf, &[_]c_int{0}, 1, &[_]c_int{self.pooled_len}, 1, &st1, 1, s));
        return .{ q_sl, s_sl };
    }

    /// Quantize rows `[pooled_q_len, pooled_len)` of `pooled_buf` into the INT8 cache.
    fn syncQuant(self: *QsaSlotLayer, s: Stream) !void {
        if (self.pooled_q_buf.ctx == null or self.pooled_s_buf.ctx == null) return;
        const lo = self.pooled_q_len;
        const hi = self.pooled_len;
        if (lo >= hi) return;
        const idx_hd = mlx.getShape(self.pooled_buf)[2];
        const st3 = [_]c_int{ 1, 1, 1 };
        const st1 = [_]c_int{1};
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_slice(&rows, self.pooled_buf, &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ 1, hi, idx_hd }, 3, &st3, 3, s));
        const pq = try tnx.qsa.qsaQuantPooledK(rows, s);
        defer {
            _ = mlx.mlx_array_free(pq[0]);
            _ = mlx.mlx_array_free(pq[1]);
        }
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
            if (mlx.hasSliceUpdateInplace()) {
                try mlx.check(mlx.mlx_slice_update_inplace(self.pooled_q_buf, pq[0], &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ 1, hi, idx_hd }, 3, &st3, 3, s));
                try mlx.check(mlx.mlx_slice_update_inplace(self.pooled_s_buf, pq[1], &[_]c_int{lo}, 1, &[_]c_int{hi}, 1, &st1, 1, s));
                self.pooled_q_len = hi;
                return;
            }
        }
        var qupd = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(qupd);
        var supd = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(supd);
        try mlx.check(mlx.mlx_slice_update(&qupd, self.pooled_q_buf, pq[0], &[_]c_int{ 0, lo, 0 }, 3, &[_]c_int{ 1, hi, idx_hd }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice_update(&supd, self.pooled_s_buf, pq[1], &[_]c_int{lo}, 1, &[_]c_int{hi}, 1, &st1, 1, s));
        _ = mlx.mlx_array_free(self.pooled_q_buf);
        self.pooled_q_buf = qupd;
        _ = mlx.mlx_array_free(self.pooled_s_buf);
        self.pooled_s_buf = supd;
        self.pooled_q_len = hi;
    }

    pub fn truncatePooled(self: *QsaSlotLayer, keep_nb: c_int, batch: c_int, idx_hd: c_int, s: Stream) !void {
        if (keep_nb <= 0) {
            cmm.freeArr(&self.pooled);
            cmm.freeArr(&self.pooled_buf);
            cmm.freeArr(&self.pooled_q_buf);
            cmm.freeArr(&self.pooled_s_buf);
            self.pooled_len = 0;
            self.pooled_cap = 0;
            self.pooled_q_len = 0;
            return;
        }
        if (self.pooled_buf.ctx != null) {
            self.pooled_len = @min(self.pooled_len, keep_nb);
            self.pooled_q_len = @min(self.pooled_q_len, self.pooled_len);
            cmm.freeArr(&self.pooled);
            return;
        }
        if (self.pooled.ctx != null) {
            const cur_nb = mlx.getShape(self.pooled)[1];
            if (keep_nb < cur_nb) {
                const st3 = [_]c_int{ 1, 1, 1 };
                var sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, self.pooled, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, keep_nb, idx_hd }, 3, &st3, 3, s));
                var own = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(own);
                try mlx.check(mlx.mlx_contiguous(&own, sl, true, s));
                _ = mlx.mlx_array_free(sl);
                cmm.freeArr(&self.pooled);
                self.pooled = own;
            }
        }
    }

    /// Append pooled keys. The INT8 cache is not written: its reader quantizes the new rows when it next runs.
    pub fn appendPooled(self: *QsaSlotLayer, new_pooled: Array, s: Stream) !void {
        return self.appendPooledImpl(new_pooled, null, null, s);
    }

    /// Append pooled keys with their INT8 rows from a fused prefill kernel. `wide` is the pass's width test
    /// (`rows > quant_reader_min_rows`): only a pass as wide as the INT8 reader's keeps the fused rows; a decode-width
    /// pass appends the keys alone, like `appendPooled`.
    pub fn appendPooledWithQuant(self: *QsaSlotLayer, new_pooled: Array, new_q: Array, new_s: Array, wide: bool, s: Stream) !void {
        if (!wide) return self.appendPooledImpl(new_pooled, null, null, s);
        return self.appendPooledImpl(new_pooled, new_q, new_s, s);
    }

    fn appendPooledImpl(self: *QsaSlotLayer, new_pooled: Array, pre_q_opt: ?Array, pre_s_opt: ?Array, s: Stream) !void {
        const nsh = mlx.getShape(new_pooled);
        const batch = nsh[0];
        const add = nsh[1];
        const idx_hd = nsh[2];
        if (add <= 0) return;
        const dt = mlx.mlx_array_dtype(new_pooled);
        const st3 = [_]c_int{ 1, 1, 1 };

        const st1 = [_]c_int{1};
        const cache_q = (batch == 1 and idx_hd == 128 and dt == .bfloat16 and mlx.streamIsGpu(s) and tnx.nax());

        if (self.pooled_buf.ctx == null) {
            const cur_nb: c_int = if (self.pooled.ctx != null) mlx.getShape(self.pooled)[1] else 0;
            const init_cap: c_int = @max(@as(c_int, 4096), cur_nb + add + 1024);
            var buf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(buf);
            try mlx.check(mlx.mlx_zeros(&buf, &[_]c_int{ batch, init_cap, idx_hd }, 3, dt, s));
            if (cur_nb > 0) {
                var buf_c = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(buf_c);
                try mlx.check(mlx.mlx_slice_update(&buf_c, buf, self.pooled, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, cur_nb, idx_hd }, 3, &st3, 3, s));
                _ = mlx.mlx_array_free(buf);
                buf = buf_c;
            }
            if (cache_q) {
                var qbuf = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(qbuf);
                var sbuf = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sbuf);
                try mlx.check(mlx.mlx_zeros(&qbuf, &[_]c_int{ 1, init_cap, idx_hd }, 3, .int8, s));
                try mlx.check(mlx.mlx_zeros(&sbuf, &[_]c_int{init_cap}, 1, .float32, s));
                cmm.freeArr(&self.pooled_q_buf);
                cmm.freeArr(&self.pooled_s_buf);
                self.pooled_q_buf = qbuf;
                self.pooled_s_buf = sbuf;
            } else {
                cmm.freeArr(&self.pooled_q_buf);
                cmm.freeArr(&self.pooled_s_buf);
            }
            cmm.freeArr(&self.pooled);
            self.pooled_buf = buf;
            self.pooled_len = cur_nb;
            self.pooled_q_len = 0; // the reader quantizes rows [0, cur_nb) from `pooled_buf`
            self.pooled_cap = init_cap;
        } else if (self.pooled_len + add > self.pooled_cap) {
            const new_cap: c_int = @max(@max(self.pooled_cap * 2, self.pooled_len + add + 1024), 1024);
            var next_buf = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(next_buf);
            try mlx.check(mlx.mlx_zeros(&next_buf, &[_]c_int{ batch, new_cap, idx_hd }, 3, dt, s));
            if (self.pooled_len > 0) {
                var old_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(old_sl);
                try mlx.check(mlx.mlx_slice(&old_sl, self.pooled_buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, self.pooled_len, idx_hd }, 3, &st3, 3, s));
                var next_c = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(next_c);
                try mlx.check(mlx.mlx_slice_update(&next_c, next_buf, old_sl, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, self.pooled_len, idx_hd }, 3, &st3, 3, s));
                _ = mlx.mlx_array_free(next_buf);
                next_buf = next_c;
            }
            if (cache_q and self.pooled_q_buf.ctx != null and self.pooled_s_buf.ctx != null) {
                var n_qb = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(n_qb);
                var n_sb = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(n_sb);
                try mlx.check(mlx.mlx_zeros(&n_qb, &[_]c_int{ 1, new_cap, idx_hd }, 3, .int8, s));
                try mlx.check(mlx.mlx_zeros(&n_sb, &[_]c_int{new_cap}, 1, .float32, s));
                const q_len = self.pooled_q_len;
                if (q_len > 0) {
                    var o_qsl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(o_qsl);
                    var o_ssl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(o_ssl);
                    try mlx.check(mlx.mlx_slice(&o_qsl, self.pooled_q_buf, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, q_len, idx_hd }, 3, &st3, 3, s));
                    try mlx.check(mlx.mlx_slice(&o_ssl, self.pooled_s_buf, &[_]c_int{0}, 1, &[_]c_int{q_len}, 1, &st1, 1, s));
                    var n_qc = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(n_qc);
                    var n_sc = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(n_sc);
                    try mlx.check(mlx.mlx_slice_update(&n_qc, n_qb, o_qsl, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, q_len, idx_hd }, 3, &st3, 3, s));
                    try mlx.check(mlx.mlx_slice_update(&n_sc, n_sb, o_ssl, &[_]c_int{0}, 1, &[_]c_int{q_len}, 1, &st1, 1, s));
                    _ = mlx.mlx_array_free(n_qb);
                    n_qb = n_qc;
                    _ = mlx.mlx_array_free(n_sb);
                    n_sb = n_sc;
                }
                cmm.freeArr(&self.pooled_q_buf);
                cmm.freeArr(&self.pooled_s_buf);
                self.pooled_q_buf = n_qb;
                self.pooled_s_buf = n_sb;
            }
            cmm.freeArr(&self.pooled_buf);
            self.pooled_buf = next_buf;
            self.pooled_cap = new_cap;
        }
        cmm.freeArr(&self.pooled);

        {
            // Scoped so `upd`'s errdefer ends once ownership moves into `self.pooled_buf`
            // (later fallible calls must not free the handle `self` now owns).
            if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
                if (mlx.hasSliceUpdateInplace()) {
                    try mlx.check(mlx.mlx_slice_update_inplace(self.pooled_buf, new_pooled, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ batch, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                } else {
                    var upd = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(upd);
                    try mlx.check(mlx.mlx_slice_update(&upd, self.pooled_buf, new_pooled, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ batch, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                    _ = mlx.mlx_array_free(self.pooled_buf);
                    self.pooled_buf = upd;
                }
            } else {
                var upd = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(upd);
                try mlx.check(mlx.mlx_slice_update(&upd, self.pooled_buf, new_pooled, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ batch, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                _ = mlx.mlx_array_free(self.pooled_buf);
                self.pooled_buf = upd;
            }
        }
        if (cache_q and self.pooled_q_buf.ctx != null and self.pooled_s_buf.ctx != null and pre_q_opt != null and pre_s_opt != null) {
            // A wide pass's fused INT8 rows: bring the cache up to the rows before them, then write them.
            try self.syncQuant(s);
            var s_reshaped: Array = .{ .ctx = null };
            defer cmm.freeArr(&s_reshaped);
            const q_add: Array = pre_q_opt.?;
            const s_add: Array = blk_ps: {
                const ps_in = pre_s_opt.?;
                if (mlx.mlx_array_ndim(ps_in) == 1) break :blk_ps ps_in;
                s_reshaped = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_reshape(&s_reshaped, ps_in, &[_]c_int{add}, 1, s));
                break :blk_ps s_reshaped;
            };
            if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
                if (mlx.hasSliceUpdateInplace()) {
                    try mlx.check(mlx.mlx_slice_update_inplace(self.pooled_q_buf, q_add, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ 1, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                    try mlx.check(mlx.mlx_slice_update_inplace(self.pooled_s_buf, s_add, &[_]c_int{self.pooled_len}, 1, &[_]c_int{self.pooled_len + add}, 1, &st1, 1, s));
                } else {
                    var qupd = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(qupd);
                    var supd = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(supd);
                    try mlx.check(mlx.mlx_slice_update(&qupd, self.pooled_q_buf, q_add, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ 1, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                    try mlx.check(mlx.mlx_slice_update(&supd, self.pooled_s_buf, s_add, &[_]c_int{self.pooled_len}, 1, &[_]c_int{self.pooled_len + add}, 1, &st1, 1, s));
                    _ = mlx.mlx_array_free(self.pooled_q_buf);
                    self.pooled_q_buf = qupd;
                    _ = mlx.mlx_array_free(self.pooled_s_buf);
                    self.pooled_s_buf = supd;
                }
            } else {
                var qupd = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(qupd);
                var supd = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(supd);
                try mlx.check(mlx.mlx_slice_update(&qupd, self.pooled_q_buf, q_add, &[_]c_int{ 0, self.pooled_len, 0 }, 3, &[_]c_int{ 1, self.pooled_len + add, idx_hd }, 3, &st3, 3, s));
                try mlx.check(mlx.mlx_slice_update(&supd, self.pooled_s_buf, s_add, &[_]c_int{self.pooled_len}, 1, &[_]c_int{self.pooled_len + add}, 1, &st1, 1, s));
                _ = mlx.mlx_array_free(self.pooled_q_buf);
                self.pooled_q_buf = qupd;
                _ = mlx.mlx_array_free(self.pooled_s_buf);
                self.pooled_s_buf = supd;
            }
            self.pooled_q_len = self.pooled_len + add;
        }
        self.pooled_len += add;
    }
};

var qsa_logged: std.atomic.Value(bool) = .init(false);
var g_qsa_prefill_i8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1', default), 2=disabled('0')
var g_qsa_score_i8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=disabled('0'), 2=enabled(default)
var g_attn_prefill_fused_qk_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_attn_k26_quant_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_attn_dense_int8_gqa8_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_k19_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_score_select_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_score_select_split_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1', default), 2=disabled('0')
var g_prewarm_prefill_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_attn_prefill_prewarmed: std.atomic.Value(bool) = .init(false);
var g_qsa_score_chunk: std.atomic.Value(i32) = .init(-1); // -1=unset, 0=off(default), >=256=chunked K12+K2
var g_qsa_diag_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_diag_count: std.atomic.Value(u32) = .init(0);
var g_attn_epi_joined_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_fused_pool_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)
var g_qsa_dense_prefix_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled('0', default)

/// Whether fused QSA key pool+norm+RoPE+quant (`QSA_KERNEL 36`, `qsaPoolNormRopeQuant`) is enabled
/// (`TNX_QSA_FUSED_POOL`, default false).
fn qsaFusedPoolEnabled() bool {
    const cached = g_qsa_fused_pool_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_QSA_FUSED_POOL")) |v| v[0] == '1' else false;
    g_qsa_fused_pool_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether dense-prefix routing for QSA prefill (`0..budget+ratio-1` via `denseCausalSdpaPrefillI8`,
/// `budget+ratio..seq_len-1` via sparse QSA) is enabled (`MLX_SERVE_QWEN4_QSA_DENSE_PREFIX`, default false).
pub fn qsaDensePrefixEnabled() bool {
    const cached = g_qsa_dense_prefix_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_DENSE_PREFIX")) |v| v[0] == '1' else false;
    g_qsa_dense_prefix_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether zero-copy `joined_qkvi` input (`j_all`, `q_stride=9856`) is passed directly into
/// `attnGateMulQuantPrefill` / `attnGateMulRot` (`MLX_SERVE_QWEN4_ATTN_EPI_JOINED`, default false).
fn attnEpiJoinedEnabled() bool {
    const cached = g_attn_epi_joined_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_EPI_JOINED")) |v| v[0] == '1' else false;
    g_attn_epi_joined_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether INT8 NAX QSA prefill is enabled (`MLX_SERVE_QWEN4_QSA_PREFILL_I8`, default true).
/// Set `MLX_SERVE_QWEN4_QSA_PREFILL_I8=0` to dispatch paired BF16 `qsaGatherSdpaPrefill` (`K20`).
pub fn qsaPrefillI8Enabled() bool {
    const cached = g_qsa_prefill_i8_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_PREFILL_I8")) |v| v[0] != '0' else true;
    g_qsa_prefill_i8_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether INT8 NAX QSA block scoring is enabled for prefill (`MLX_SERVE_QWEN4_QSA_SCORE_I8`, default true).
pub fn qsaScoreI8Enabled() bool {
    const cached = g_qsa_score_i8_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_I8")) |v| v[0] != '0' else true;
    g_qsa_score_i8_flag.store(if (enabled) 2 else 1, .monotonic);
    return enabled;
}

/// Whether fused prefill Q/K RMSNorm+RoPE+transpose + V transpose (`QSA_KERNEL 26`) is enabled
/// (`MLX_SERVE_QWEN4_ATTN_PREFILL_FUSED_QK`, default false).
fn attnPrefillFusedQkEnabled() bool {
    const cached = g_attn_prefill_fused_qk_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_PREFILL_FUSED_QK")) |v| v[0] == '1' else false;
    g_attn_prefill_fused_qk_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether fused prefill K26 Q-norm+RoPE+int8-quant (`QSA_KERNEL 26`, `K26_QUANT_Q=1`) is enabled
/// (`MLX_SERVE_QWEN4_ATTN_K26_QUANT`, default false).
pub fn attnK26QuantEnabled() bool {
    const cached = g_attn_k26_quant_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_K26_QUANT")) |v| v[0] == '1' else false;
    g_attn_k26_quant_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether paired 2-query dense causal INT8 GQA=8 NAX prefill (`QSA_KERNEL 27`,
/// `tnx_qsa_dense_causal_nax_i8_paired`) is enabled (`MLX_SERVE_QWEN4_ATTN_DENSE_INT8_GQA8`, default false).
pub fn attnDenseInt8Gqa8Enabled() bool {
    const cached = g_attn_dense_int8_gqa8_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_ATTN_DENSE_INT8_GQA8")) |v| v[0] == '1' else false;
    g_attn_dense_int8_gqa8_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether fused QSA indexer Q prep (`QSA_KERNEL 19`, `qsaPrepIdxQOffset`) is enabled for prefill `seq_len > 16`
/// (`MLX_SERVE_QWEN4_QSA_K19_PREFILL`, default false).
pub fn qsaK19PrefillEnabled() bool {
    const cached = g_qsa_k19_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_K19_PREFILL")) |v| v[0] == '1' else false;
    g_qsa_k19_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether fused K12+K2 QSA block scoring + selection (`QSA_KERNEL 32`, `qsaScoreSelectFusedI8`) is enabled
/// (`MLX_SERVE_QWEN4_QSA_SCORE_SELECT_FUSED`, default false).
pub fn qsaScoreSelectFusedEnabled() bool {
    const cached = g_qsa_score_select_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_SELECT_FUSED")) |v| v[0] == '1' else false;
    g_qsa_score_select_fused_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether 2-stage split fused NAX QSA block scoring + radix top-K (`QSA_KERNEL 33` + `K4`, `qsaScoreSelectSplitI8PreQuant`)
/// is enabled for `nb > 8192` prefill chunks (`MLX_SERVE_QWEN4_QSA_SCORE_SELECT_SPLIT`, default false — c4k wins 65K..770K).
pub fn qsaScoreSelectSplitEnabled() bool {
    const cached = g_qsa_score_select_split_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_SELECT_SPLIT")) |v| v[0] == '1' else false;
    g_qsa_score_select_split_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

/// Whether QSA prefill Metal PSO prewarming during model load is enabled
/// (`MLX_SERVE_QWEN4_PREWARM_PREFILL`, default false).
fn prewarmPrefillEnabled() bool {
    const cached = g_prewarm_prefill_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
    g_prewarm_prefill_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn qsaScoreChunkSize() c_int {
    const cached = g_qsa_score_chunk.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_SCORE_CHUNK")) |raw| blk: {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 0;
        break :blk if (parsed >= 256) parsed else 0;
    } else 0;
    g_qsa_score_chunk.store(val, .monotonic);
    return @intCast(val);
}

/// Whether QSA block overlap & concentration diagnostics are enabled
/// (`MLX_SERVE_QWEN4_QSA_DIAG`, default false).
fn qsaDiagEnabled() bool {
    const cached = g_qsa_diag_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_QSA_DIAG")) |v| v[0] == '1' else false;
    g_qsa_diag_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

fn logQsaDiag(qsa_blocks: Array, layer: u32, seq_len: c_int, s: Stream) !void {
    if (mlx.mlx_array_ndim(qsa_blocks) != 3 or mlx.mlx_array_dtype(qsa_blocks) != .int32) return;
    const bsh = mlx.getShape(qsa_blocks);
    if (bsh[0] != 1 or bsh[1] != seq_len or bsh[2] <= 0 or seq_len < 2308) return;

    const seq_u: usize = @intCast(seq_len);
    const k_u: usize = @intCast(bsh[2]);
    var blk_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(blk_c);
    try mlx.check(mlx.mlx_contiguous(&blk_c, qsa_blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(blk_c));
    const data = mlx.mlx_array_data_int32(blk_c) orelse return;

    const n_samp: usize = 256;
    const t_min: usize = 2048;
    const t_max: usize = seq_u - 4;
    const t_span: usize = t_max - t_min;
    var t_samples: [n_samp]usize = undefined;
    var max_bid: usize = 0;
    for (0..n_samp) |si| {
        const t = t_min + (si * t_span) / (n_samp - 1);
        t_samples[si] = t;
        for (0..4) |dt| {
            const base = (t + dt) * k_u;
            const row = data[base .. base + k_u];
            for (row) |bid| {
                if (bid >= 0 and bid != std.math.maxInt(i32)) {
                    const bu: usize = @intCast(bid);
                    if (bu > max_bid) max_bid = bu;
                }
            }
        }
    }
    const nb_est: usize = max_bid + 1;

    const word_count: usize = (nb_est + 63) / 64;
    var stack_bits: [128]u64 = undefined;
    const heap_bits: ?[]u64 = if (word_count > stack_bits.len) try std.heap.c_allocator.alloc(u64, word_count) else null;
    defer if (heap_bits) |hb| std.heap.c_allocator.free(hb);
    const bits: []u64 = heap_bits orelse stack_bits[0..word_count];

    const counts = try std.heap.c_allocator.alloc(u32, nb_est);
    defer std.heap.c_allocator.free(counts);
    @memset(counts, 0);

    var u2_vals: [n_samp]u32 = undefined;
    var sum_u2: u64 = 0;
    var sum_u4: u64 = 0;
    var cnt_le600: usize = 0;
    var cnt_le700: usize = 0;
    var cnt_le800: usize = 0;
    var total_refs: u64 = 0;

    for (t_samples, 0..) |t, si| {
        @memset(bits, 0);
        var union2: u32 = 0;
        for (0..2) |dt| {
            const base = (t + dt) * k_u;
            const row = data[base .. base + k_u];
            for (row) |bid| {
                if (bid < 0 or bid == std.math.maxInt(i32)) continue;
                const bu: usize = @intCast(bid);
                if (dt == 0) {
                    counts[bu] += 1;
                    total_refs += 1;
                }
                const w = bu >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(bu & 63));
                if ((bits[w] & mask) == 0) {
                    bits[w] |= mask;
                    union2 += 1;
                }
            }
        }
        var union4: u32 = union2;
        for (2..4) |dt| {
            const base = (t + dt) * k_u;
            const row = data[base .. base + k_u];
            for (row) |bid| {
                if (bid < 0 or bid == std.math.maxInt(i32)) continue;
                const bu: usize = @intCast(bid);
                const w = bu >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(bu & 63));
                if ((bits[w] & mask) == 0) {
                    bits[w] |= mask;
                    union4 += 1;
                }
            }
        }
        u2_vals[si] = union2;
        sum_u2 += union2;
        sum_u4 += union4;
        if (union2 <= 600) cnt_le600 += 1;
        if (union2 <= 700) cnt_le700 += 1;
        if (union2 <= 800) cnt_le800 += 1;
    }

    std.mem.sort(u32, &u2_vals, {}, std.sort.asc(u32));
    const p50_u2 = u2_vals[n_samp / 2];
    const p90_u2 = u2_vals[(n_samp * 90) / 100];
    const mean_u2 = @as(f64, @floatFromInt(sum_u2)) / @as(f64, @floatFromInt(n_samp));
    const mean_u4 = @as(f64, @floatFromInt(sum_u4)) / @as(f64, @floatFromInt(n_samp));
    const pct_le600 = (@as(f64, @floatFromInt(cnt_le600)) * 100.0) / @as(f64, @floatFromInt(n_samp));
    const pct_le700 = (@as(f64, @floatFromInt(cnt_le700)) * 100.0) / @as(f64, @floatFromInt(n_samp));
    const pct_le800 = (@as(f64, @floatFromInt(cnt_le800)) * 100.0) / @as(f64, @floatFromInt(n_samp));

    std.mem.sort(u32, counts, {}, std.sort.desc(u32));
    var sum_top64: u64 = 0;
    var sum_top256: u64 = 0;
    var sum_top512: u64 = 0;
    for (counts[0..@min(512, counts.len)], 0..) |c_val, ci| {
        if (ci < 64) sum_top64 += c_val;
        if (ci < 256) sum_top256 += c_val;
        sum_top512 += c_val;
    }
    const denom: f64 = if (total_refs > 0) @floatFromInt(total_refs) else 1.0;
    const frac_top64 = @as(f64, @floatFromInt(sum_top64)) / denom;
    const frac_top256 = @as(f64, @floatFromInt(sum_top256)) / denom;
    const frac_top512 = @as(f64, @floatFromInt(sum_top512)) / denom;

    log.info(
        "[qsa-diag] layer={d} seq_len={d} k={d} nb_est={d} u2_mean={d:.1} u2_p50={d} u2_p90={d} le600={d:.1}% le700={d:.1}% le800={d:.1}% u4_mean={d:.1} top64={d:.3} top256={d:.3} top512={d:.3}\n",
        .{
            layer,
            seq_len,
            k_u,
            nb_est,
            mean_u2,
            p50_u2,
            p90_u2,
            pct_le600,
            pct_le700,
            pct_le800,
            mean_u4,
            frac_top64,
            frac_top256,
            frac_top512,
        },
    );
}

fn prewarmPoolM() c_int {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_PREWARM_POOL_M") orelse return 0;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 0;
    return std.math.clamp(parsed, 0, 32768);
}

fn prewarmPoolFullEnabled() bool {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_PREWARM_POOL_FULL") orelse return false;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, trimmed, "1");
}

fn zeroArr(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return out;
}

fn prewarmAttnPrefill(s: Stream) !void {
    const seq_len: c_int = 64;
    const epiq_m: c_int = 1024;
    const h_count: c_int = 16;
    const hd: c_int = 256;
    const hidden: c_int = 2048;
    const qkvi_n: c_int = 9856; // q_proj(8192) + k_proj(512) + v_proj(512) + idx_qk(640)
    const o_k: c_int = h_count * hd; // 4096

    const x_in = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x_in);
    const fmt_2k = tnx.hint8Format(@intCast(hidden)) orelse return;
    var qx = try tnx.quantizeI8(x_in, fmt_2k, .x, s);
    defer qx.deinit();

    const w_qkvi = try zeroArr(&[_]c_int{ qkvi_n, hidden }, .int8, s);
    defer _ = mlx.mlx_array_free(w_qkvi);
    const ws_qkvi = try zeroArr(&[_]c_int{ @divExact(hidden, 256), qkvi_n }, .float32, s);
    defer _ = mlx.mlx_array_free(ws_qkvi);
    var y_qkvi_8k: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvi_8k);
    var y_qkvi_tail: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvi_tail);
    var y_qkvi_17k: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_qkvi_17k);
    const cfg_qkvi_8k = tnx.blockConfigFor(fmt_2k, 8192, qkvi_n, hidden);
    if (cfg_qkvi_8k) |cfg| {
        y_qkvi_8k = try tnx.gemmI8Block(qx.q, w_qkvi, qx.s, ws_qkvi, cfg, .bfloat16, s);
    }
    const cfg_qkvi_tail = tnx.blockConfigFor(fmt_2k, 1340, qkvi_n, hidden);
    if (cfg_qkvi_tail) |cfg_tail| {
        if (cfg_qkvi_8k == null or !std.meta.eql(cfg_tail, cfg_qkvi_8k.?)) {
            y_qkvi_tail = try tnx.gemmI8Block(qx.q, w_qkvi, qx.s, ws_qkvi, cfg_tail, .bfloat16, s);
        }
    }
    if (tnx.blockConfigFor(fmt_2k, 17724, qkvi_n, hidden)) |cfg_17k| {
        const same_8k = if (cfg_qkvi_8k) |c8| std.meta.eql(cfg_17k, c8) else false;
        const same_tail = if (cfg_qkvi_tail) |ct| std.meta.eql(cfg_17k, ct) else false;
        if (!same_8k and !same_tail) {
            y_qkvi_17k = try tnx.gemmI8Block(qx.q, w_qkvi, qx.s, ws_qkvi, cfg_17k, .bfloat16, s);
        }
    }

    const attn_out_pw = try zeroArr(&[_]c_int{ 1, h_count, epiq_m, hd }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(attn_out_pw);
    const q_proj_pw = try zeroArr(&[_]c_int{ 1, epiq_m, h_count * 2 * hd }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(q_proj_pw);
    var qa_o = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_out_pw, q_proj_pw, h_count, epiq_m, h_count * 2 * hd, s);
    defer qa_o.deinit();

    var qa_jo: ?tnx.qwen4.epilogue.QuantI8 = null;
    defer if (qa_jo) |*qj| qj.deinit();
    var rot_jo_1: Array = .{ .ctx = null };
    defer cmm.freeArr(&rot_jo_1);
    var rot_jo_3: Array = .{ .ctx = null };
    defer cmm.freeArr(&rot_jo_3);
    if (attnEpiJoinedEnabled()) {
        const j_all_pw = try zeroArr(&[_]c_int{ 1, epiq_m, qkvi_n }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(j_all_pw);
        qa_jo = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_out_pw, j_all_pw, h_count, epiq_m, qkvi_n, s);
        const attn_out_m1 = try zeroArr(&[_]c_int{ 1, h_count, 1, hd }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(attn_out_m1);
        const j_all_m1 = try zeroArr(&[_]c_int{ 1, 1, qkvi_n }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(j_all_m1);
        rot_jo_1 = try tnx.qwen4.epilogue.attnGateMulRot(attn_out_m1, j_all_m1, h_count, 1, qkvi_n, .bfloat16, s);
        const attn_out_m3 = try zeroArr(&[_]c_int{ 1, h_count, 3, hd }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(attn_out_m3);
        const j_all_m3 = try zeroArr(&[_]c_int{ 1, 3, qkvi_n }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(j_all_m3);
        rot_jo_3 = try tnx.qwen4.epilogue.attnGateMulRot(attn_out_m3, j_all_m3, h_count, 3, qkvi_n, .bfloat16, s);
    }

    const w_o = try zeroArr(&[_]c_int{ hidden, o_k }, .int8, s);
    defer _ = mlx.mlx_array_free(w_o);
    const ws_o = try zeroArr(&[_]c_int{ @divExact(o_k, 256), hidden }, .float32, s);
    defer _ = mlx.mlx_array_free(ws_o);
    var y_o_8k: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_o_8k);
    var y_o_tail: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_o_tail);
    var y_o_17k: Array = .{ .ctx = null };
    defer cmm.freeArr(&y_o_17k);
    if (tnx.hint8Format(@intCast(o_k))) |fmt_4k| {
        const cfg_o_8k = tnx.blockConfigFor(fmt_4k, 8192, hidden, o_k);
        if (cfg_o_8k) |cfg| {
            y_o_8k = try tnx.gemmI8Block(qa_o.q, w_o, qa_o.s, ws_o, cfg, .bfloat16, s);
        }
        const cfg_o_tail = tnx.blockConfigFor(fmt_4k, 1340, hidden, o_k);
        if (cfg_o_tail) |cfg_tail| {
            if (cfg_o_8k == null or !std.meta.eql(cfg_tail, cfg_o_8k.?)) {
                y_o_tail = try tnx.gemmI8Block(qa_o.q, w_o, qa_o.s, ws_o, cfg_tail, .bfloat16, s);
            }
        }
        if (tnx.blockConfigFor(fmt_4k, 17724, hidden, o_k)) |cfg_17k| {
            const same_8k = if (cfg_o_8k) |c8| std.meta.eql(cfg_17k, c8) else false;
            const same_tail = if (cfg_o_tail) |ct| std.meta.eql(cfg_17k, ct) else false;
            if (!same_8k and !same_tail) {
                y_o_17k = try tnx.gemmI8Block(qa_o.q, w_o, qa_o.s, ws_o, cfg_17k, .bfloat16, s);
            }
        }
    }

    var qsa_pq_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&qsa_pq_out);
    if (attnK26QuantEnabled() and qsaPrefillI8Enabled()) {
        const q_q_pw = try zeroArr(&[_]c_int{ 1, h_count, seq_len, hd }, .int8, s);
        defer _ = mlx.mlx_array_free(q_q_pw);
        const q_s_pw = try zeroArr(&[_]c_int{h_count * seq_len}, .float32, s);
        defer _ = mlx.mlx_array_free(q_s_pw);
        const k_pw = try zeroArr(&[_]c_int{ 1, 2, 256, hd }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(k_pw);
        const v_pw = try zeroArr(&[_]c_int{ 1, 2, 256, hd }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(v_pw);
        const blk_pw = try zeroArr(&[_]c_int{ 1, seq_len, 512 }, .int32, s);
        defer _ = mlx.mlx_array_free(blk_pw);
        qsa_pq_out = try tnx.qsa.qsaGatherSdpaPrefillI8Prequant(q_q_pw, q_s_pw, k_pw, v_pw, blk_pw, 0, 4, 1.0 / 16.0, s);
    }

    var ev_buf: [16]Array = undefined;
    var ev_n: usize = 0;
    const cand = [_]Array{
        qx.q,
        qx.s,
        y_qkvi_8k,
        y_qkvi_tail,
        y_qkvi_17k,
        qa_o.q,
        qa_o.s,
        y_o_8k,
        y_o_tail,
        y_o_17k,
        qsa_pq_out,
        rot_jo_1,
        rot_jo_3,
    };
    for (cand) |arr_i| {
        if (arr_i.ctx != null) {
            ev_buf[ev_n] = arr_i;
            ev_n += 1;
        }
    }
    if (qa_jo) |qj| {
        if (qj.q.ctx != null) {
            ev_buf[ev_n] = qj.q;
            ev_n += 1;
        }
        if (qj.s.ctx != null) {
            ev_buf[ev_n] = qj.s;
            ev_n += 1;
        }
    }
    if (ev_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
}

/// Prewarm `K27` (`denseCausalSdpaPrefillI8`), QSA prefill Metal PSOs, `joined_qkvi` / `o_proj`
/// `gemmI8Block` configs (`S=8192` and `S=1340`), `qsaGatherSdpaPrefillI8Prequant` (when `K26_QUANT=1`),
/// and `attnGateMulQuantPrefill` (`M=1024`) during model load when enabled.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!mlx.streamIsGpu(s)) return;
    if (attnDenseInt8Gqa8Enabled()) {
        tnx.qsa.prewarmDenseCausalI8(s);
    }
    if (prewarmPrefillEnabled()) {
        tnx.qsa.prewarmQsaPrefill(s);
        if (!g_attn_prefill_prewarmed.swap(true, .acq_rel) and tnx.nax()) {
            prewarmAttnPrefill(s) catch |e| {
                log.warn("[qwen4_hint8] Attn prefill prewarm failed: {s}\n", .{@errorName(e)});
            };
        }
    }
    const pool_m = prewarmPoolM();
    const wr = @import("wide_reserve.zig");
    if (pool_m >= 4096 and (!wr.isArmed() or wr.keepPoolEnabled())) {
        const PoolShape = struct { sh: [4]c_int, nd: usize, dt: mlx.mlx_dtype };
        const full_shapes = [_]PoolShape{
            .{ .sh = .{ 1, pool_m, 12288, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 10240, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 8192, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 8192, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, 16, pool_m, 256 }, .nd = 4, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 4096, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 4431, 0 }, .nd = 3, .dt = .float16 },
            .{ .sh = .{ pool_m, 2048, 0, 0 }, .nd = 2, .dt = .float32 },
        };
        const pool_shapes = [_]PoolShape{
            .{ .sh = .{ 1, pool_m, 12288, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 8192, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 8192, 0 }, .nd = 3, .dt = .bfloat16 },
            .{ .sh = .{ 1, 16, pool_m, 256 }, .nd = 4, .dt = .bfloat16 },
            .{ .sh = .{ 1, pool_m, 4096, 0 }, .nd = 3, .dt = .float16 },
            .{ .sh = .{ pool_m, 2048, 0, 0 }, .nd = 2, .dt = .float32 },
        };
        const shapes: []const PoolShape = if (prewarmPoolFullEnabled()) &full_shapes else &pool_shapes;
        var bufs: [full_shapes.len]Array = @splat(.{ .ctx = null });
        defer for (&bufs) |*b| cmm.freeArr(b);
        var n_ok: usize = 0;
        for (shapes, 0..) |ps, bi| {
            bufs[bi] = zeroArr(ps.sh[0..ps.nd], ps.dt, s) catch break;
            n_ok += 1;
        }
        if (n_ok > 0) {
            const ev = mlx.mlx_vector_array_new_data(&bufs, n_ok);
            defer _ = mlx.mlx_vector_array_free(ev);
            mlx.check(mlx.mlx_eval(ev)) catch {};
        }
    }
}

fn concatSeq(a: Array, b: Array, axis: c_int, s: Stream) !Array {
    if (a.ctx == null) return try cmm.cloneArr(b);
    const parts = [_]Array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

/// The INT8 pooled-key reader runs only for passes wider than this many query rows (prefill); decode verify widths
/// (at most 8 rows) score the bf16 pooled keys.
pub const quant_reader_min_rows: c_int = 8;

fn poolAndUpdateQsaTail(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    cat_k: Array,
    batch: c_int,
    wide: bool,
    s: Stream,
) !void {
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };
    const st3 = [_]c_int{ 1, 1, 1 };

    const cat_len = mlx.getShape(cat_k)[1];
    const n_new = @divTrunc(cat_len, ratio);
    const rem = @rem(cat_len, ratio);

    if (n_new > 0) {
        const nb_cached: c_int = qsa.pooledCount();
        var full_k = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(full_k);
        try mlx.check(mlx.mlx_slice(&full_k, cat_k, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, n_new * ratio, idx_hd }, 3, &st3, 3, s));

        const knorm_dt = mlx.mlx_array_dtype(aw.idx_k_norm);
        const use_fused_pool = qsaFusedPoolEnabled() and batch == 1 and ratio == 4 and idx_hd == 128 and rope_dims == 64 and
            mlx.streamIsGpu(s) and mlx.mlx_array_dtype(full_k) == .bfloat16 and
            (knorm_dt == .bfloat16 or knorm_dt == .float32 or knorm_dt == .float16);
        if (use_fused_pool) {
            const fp = try tnx.qsa.qsaPoolNormRopeQuant(full_k, aw.idx_k_norm, n_new, nb_cached, rope_dims, c.rope_theta, c.rms_norm_eps, s);
            defer {
                _ = mlx.mlx_array_free(fp.pooled);
                _ = mlx.mlx_array_free(fp.pooled_q);
                _ = mlx.mlx_array_free(fp.pooled_s);
            }
            try qsa.appendPooledWithQuant(fp.pooled, fp.pooled_q, fp.pooled_s, wide, s);
        } else {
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

            var pn4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pn4);
            try mlx.check(mlx.mlx_expand_dims(&pn4, normed, 1, s)); // [B, 1, n_new, idx_hd]

            var roped4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped4);
            try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, @floatFromInt(ratio), nb_cached, none_freqs, s));

            var new_pooled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(new_pooled);
            try mlx.check(mlx.mlx_reshape(&new_pooled, roped4, &[_]c_int{ batch, n_new, idx_hd }, 3, s));

            try qsa.appendPooled(new_pooled, s);
        }

        var blk_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(blk_sl);
        try mlx.check(mlx.mlx_slice(&blk_sl, full_k, &[_]c_int{ 0, (n_new - 1) * ratio, 0 }, 3, &[_]c_int{ batch, n_new * ratio, idx_hd }, 3, &st3, 3, s));
        {
            // Scoped so `blk_own`'s errdefer ends once `qsa.prev_block_raw` owns it (the `rem > 0`
            // tail slice below is fallible and must not free the handle `qsa` now owns).
            var blk_own = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(blk_own);
            try mlx.check(mlx.mlx_contiguous(&blk_own, blk_sl, true, s));
            cmm.freeArr(&qsa.prev_block_raw);
            qsa.prev_block_raw = blk_own;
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
}

/// Flush any deferred 1-token QSA keys (`pending_k`) into `qsa.pooled*` and `qsa.raw_tail` without changing `qsa.hist_len`.
pub fn flushQsaPending(c: *const cfg_mod.Config, aw: *const FullAttnWeights, qsa: *QsaSlotLayer, s: Stream) !void {
    if (qsa.pending_k_len == 0) return;
    const n_pend = qsa.pending_k_len;
    const batch: c_int = mlx.getShape(qsa.pending_k[0])[0];
    var parts: [QsaSlotLayer.max_pending_k + 1]Array = undefined;
    var n_parts: usize = 0;
    if (qsa.raw_tail.ctx != null) {
        parts[n_parts] = qsa.raw_tail;
        n_parts += 1;
    }
    for (qsa.pending_k[0..n_pend]) |pk| {
        parts[n_parts] = pk;
        n_parts += 1;
    }
    const cat_k: Array = if (n_parts == 1)
        try cmm.cloneArr(parts[0])
    else blk_cat: {
        const vec = mlx.mlx_vector_array_new_data(&parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
        break :blk_cat out;
    };
    defer _ = mlx.mlx_array_free(cat_k);
    for (qsa.pending_k[0..n_pend]) |*pk| cmm.freeArr(pk);
    qsa.pending_k_len = 0;
    qsa.pending_k_toks = 0;
    try poolAndUpdateQsaTail(c, aw, qsa, cat_k, batch, false, s);
}

/// Update per-layer QSA history and return top-k sorted block indices `[1, S, kb]` (int32)
/// via TurboNAX `qsaScoreFused` + `qsaSelectTopBlocks` when `kv > budget + ratio - 1`.
/// Returns null-ctx array when `kv <= budget + ratio - 1` (dense causal attention is exact).
fn qsaUpdateAndSelect(
    c: *const cfg_mod.Config,
    qk: Array,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    return qsaUpdateAndSelectWithStart(c, qk, aw, qsa, offset, batch, seq_len, 0, s);
}

pub fn qsaUpdateAndSelectWithStart(
    c: *const cfg_mod.Config,
    qk: Array,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    select_q0: c_int,
    s: Stream,
) !Array {
    return updateHistoryAndSelect(c, qk, aw, qsa, offset, batch, seq_len, select_q0, false, 0, s);
}

/// Batch selection reads only complete pooled blocks. Keep partial keys in
/// the same pending queue used by dense decode until the next block closes.
pub fn updateBatchHistory(c: *const cfg_mod.Config, qk: Array, aw: *const FullAttnWeights, qsa: *QsaSlotLayer, offset: c_int, delay: bool, s: Stream) !void {
    var empty = try updateHistoryAndSelect(c, qk, aw, qsa, offset, 1, 1, 1, delay, 0, s);
    defer cmm.freeArr(&empty);
}

// The score kernel takes a separate logical block count. Its pool may
// include unused capacity. Borrow the handle only until score submission.
pub fn updateBatchRow(c: *const cfg_mod.Config, qk: Array, row: c_int, aw: *const FullAttnWeights, qsa: *QsaSlotLayer, offset: c_int, s: Stream) !void {
    var empty = try updateHistoryAndSelect(c, qk, aw, qsa, offset, 1, 1, 1, true, row, s);
    defer cmm.freeArr(&empty);
}

fn updateHistoryAndSelect(
    c: *const cfg_mod.Config, qk: Array, aw: *const FullAttnWeights, qsa: *QsaSlotLayer,
    offset: c_int, batch: c_int, seq_len: c_int, select_q0: c_int, delay: bool, key_row: c_int, s: Stream,
) !Array {
    const n_idx: c_int = @intCast(c.indexer_n_heads);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const budget: c_int = @intCast(c.indexer_budget);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    const st3 = [_]c_int{ 1, 1, 1 };
    var k_raw = mlx.mlx_array_new();
    var k_raw_owned = true;
    defer if (k_raw_owned) {
        _ = mlx.mlx_array_free(k_raw);
    };
    try mlx.check(mlx.mlx_slice(&k_raw, qk, &[_]c_int{ 0, key_row, n_idx * idx_hd }, 3, &[_]c_int{ batch, key_row + seq_len, (n_idx + 1) * idx_hd }, 3, &st3, 3, s));

    // Reject an unrecoverable pooled rewind before invalidating any cached state, including kv_preq.
    const rewind_in_pending = qsa.pending_k_len > 0 and
        qsa.pending_k_toks == @as(c_int, @intCast(qsa.pending_k_len)) and
        offset >= qsa.hist_len - qsa.pending_k_toks;
    if (offset > 0 and offset < qsa.hist_len and !rewind_in_pending) {
        const keep_nb = @divTrunc(offset, ratio);
        const cur_nb = qsa.pooledCount();
        if (@rem(offset, ratio) > 0 and keep_nb < cur_nb and !(cur_nb - keep_nb == 1 and qsa.prev_block_raw.ctx != null)) {
            return error.QsaRewindUnrecoverable;
        }
    }

    // Multi-chunk prefill KV INT8 cache (`kv_preq`) is reused by TurboNAX iff `kv_preq.kv_len == offset`; it
    // covers tokens `[0, kv_len)`. Any rewind (or snapshot-restored state with `kv_len > offset`) means the
    // cached quantized K/V may describe tokens that are about to be overwritten, so drop it.
    if (offset < qsa.hist_len or qsa.kv_preq.kv_len > offset) qsa.kv_preq.deinit();

    // Guard against external position rewind (e.g. PLD draft rejection) so QSA pooled/tail stays aligned with `offset`.
    if (offset < qsa.hist_len) {
        if (offset <= 0) {
            qsa.deinit();
        } else if (qsa.pending_k_len > 0 and
            qsa.pending_k_toks == @as(c_int, @intCast(qsa.pending_k_len)) and
            offset >= qsa.hist_len - qsa.pending_k_toks)
        {
            const drop: usize = @intCast(qsa.hist_len - offset);
            const keep: usize = qsa.pending_k_len - drop;
            for (qsa.pending_k[keep..qsa.pending_k_len]) |*pk| cmm.freeArr(pk);
            qsa.pending_k_len = keep;
            qsa.pending_k_toks = @intCast(keep);
            qsa.hist_len = offset;
        } else {
            const keep_nb = @divTrunc(offset, ratio);
            const keep_rem = @rem(offset, ratio);
            const cur_nb: c_int = qsa.pooledCount();
            // Raw (unpooled) indexer keys of block `keep_nb` are needed to rebuild `raw_tail` when the rewind
            // lands mid-block inside already-pooled history. They are only retained for the last pooled block
            // (`prev_block_raw`); the KV cache holds attention K (k_norm+RoPE of `k_proj`), not the raw indexer
            // key head of `idx_qk`, so they cannot be recovered from it. Fail before mutating any state rather
            // than silently misaligning every later pooled block (`hist_len = offset` with a missing tail).
            if (qsa.pending_k_len > 0) {
                for (qsa.pending_k[0..qsa.pending_k_len]) |*pk| cmm.freeArr(pk);
                qsa.pending_k_len = 0;
                qsa.pending_k_toks = 0;
            }
            try qsa.truncatePooled(keep_nb, batch, idx_hd, s);
            if (keep_rem == 0) {
                cmm.freeArr(&qsa.raw_tail);
                if (keep_nb < cur_nb) cmm.freeArr(&qsa.prev_block_raw);
            } else if (keep_nb < cur_nb) {
                cmm.freeArr(&qsa.raw_tail);
                if (cur_nb - keep_nb == 1 and qsa.prev_block_raw.ctx != null) {
                    var sl = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, qsa.prev_block_raw, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, keep_rem, idx_hd }, 3, &st3, 3, s));
                    var own = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(own);
                    try mlx.check(mlx.mlx_contiguous(&own, sl, true, s));
                    _ = mlx.mlx_array_free(sl);
                    qsa.raw_tail = own;
                }
                cmm.freeArr(&qsa.prev_block_raw);
            } else if (qsa.raw_tail.ctx != null) {
                const cur_rem = mlx.getShape(qsa.raw_tail)[1];
                if (keep_rem < cur_rem) {
                    var sl = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, qsa.raw_tail, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, keep_rem, idx_hd }, 3, &st3, 3, s));
                    var own = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(own);
                    try mlx.check(mlx.mlx_contiguous(&own, sl, true, s));
                    _ = mlx.mlx_array_free(sl);
                    cmm.freeArr(&qsa.raw_tail);
                    qsa.raw_tail = own;
                }
            }
            qsa.hist_len = offset;
        }
    }

    const partial = delay and ratio == 4 and offset + 1 > budget + ratio - 1 and
        @rem(offset + 1, 4) != 0 and qsa.pooledCount() == @divTrunc(offset, 4);
    if (batch == 1 and seq_len == 1 and offset == qsa.hist_len and (partial or (offset + 1) <= (budget + ratio - 1)) and qsa.pending_k_len < QsaSlotLayer.max_pending_k) {
        if (partial and !g_sparse_tail_logged.swap(true, .monotonic)) log.info("[QSA_PENDING] sparse offset={d}\n", .{offset});
        qsa.pending_k[qsa.pending_k_len] = k_raw;
        qsa.pending_k_len += 1;
        qsa.pending_k_toks += 1;
        qsa.hist_len = offset + 1;
        k_raw_owned = false;
        return .{ .ctx = null };
    }

    // Combine leftover unpooled keys + any deferred pending keys + new keys in one concat.
    const cat_k: Array = if (qsa.raw_tail.ctx == null and qsa.pending_k_len == 0)
        try cmm.cloneArr(k_raw)
    else blk_cat: {
        var parts: [QsaSlotLayer.max_pending_k + 2]Array = undefined;
        var n_parts: usize = 0;
        if (qsa.raw_tail.ctx != null) {
            parts[n_parts] = qsa.raw_tail;
            n_parts += 1;
        }
        for (qsa.pending_k[0..qsa.pending_k_len]) |pk| {
            parts[n_parts] = pk;
            n_parts += 1;
        }
        parts[n_parts] = k_raw;
        n_parts += 1;
        const vec = mlx.mlx_vector_array_new_data(&parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
        break :blk_cat out;
    };
    defer _ = mlx.mlx_array_free(cat_k);
    for (qsa.pending_k[0..qsa.pending_k_len]) |*pk| cmm.freeArr(pk);
    qsa.pending_k_len = 0;
    qsa.pending_k_toks = 0;

    try poolAndUpdateQsaTail(c, aw, qsa, cat_k, batch, seq_len > quant_reader_min_rows, s);
    qsa.hist_len = offset + seq_len;

    const kv = offset + seq_len;
    if (kv <= budget + ratio - 1) return .{ .ctx = null };

    if (!qsa_logged.swap(true, .monotonic)) {
        log.info("[qwen4_hint8] TurboNAX QSA sparse block-gather active: kv={d} > budget={d}\n", .{ kv, budget });
    }

    const q_sel_len: c_int = seq_len - select_q0;
    if (q_sel_len <= 0) return .{ .ctx = null };
    const q_sel_offset: c_int = offset + select_q0;
    var qk_sel_own: Array = .{ .ctx = null };
    defer cmm.freeArr(&qk_sel_own);
    const qk_sel: Array = if (select_q0 > 0) blk_qks: {
        const qk_w = mlx.getShape(qk)[2];
        try mlx.check(mlx.mlx_slice(&qk_sel_own, qk, &[_]c_int{ 0, select_q0, 0 }, 3, &[_]c_int{ batch, seq_len, qk_w }, 3, &st3, 3, s));
        break :blk_qks qk_sel_own;
    } else qk;

    const nb = @divTrunc(kv, ratio);
    const block_topk = @divTrunc(budget, ratio);

    const qnorm_dt = mlx.mlx_array_dtype(aw.idx_q_norm);
    const k19_ok = batch == 1 and mlx.streamIsGpu(s) and
        n_idx == 4 and idx_hd == 128 and (rope_dims == 64 or rope_dims == 0) and
        mlx.mlx_array_dtype(qk_sel) == .bfloat16 and
        (qnorm_dt == .bfloat16 or qnorm_dt == .float32 or qnorm_dt == .float16);
    const q_rope: Array = if (k19_ok and q_sel_len <= 16) blk_prep: {
        var pos_buf: [16]i32 = undefined;
        for (0..@intCast(q_sel_len)) |r_idx| {
            pos_buf[r_idx] = q_sel_offset + @as(i32, @intCast(r_idx));
        }
        const pos_arr = mlx.mlx_array_new_data(&pos_buf, &[_]c_int{q_sel_len}, 1, .int32);
        defer _ = mlx.mlx_array_free(pos_arr);
        break :blk_prep try tnx.qsa.qsaPrepIdxQ(qk_sel, aw.idx_q_norm, pos_arr, q_sel_len, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else if (k19_ok and q_sel_len > 16 and qsaK19PrefillEnabled()) blk_prep_off: {
        break :blk_prep_off try tnx.qsa.qsaPrepIdxQOffset(qk_sel, aw.idx_q_norm, q_sel_offset, q_sel_len, rope_dims, c.rope_theta, c.rms_norm_eps, s);
    } else blk_fb: {
        var q_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_sl);
        try mlx.check(mlx.mlx_slice(&q_sl, qk_sel, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, q_sel_len, n_idx * idx_hd }, 3, &st3, 3, s));
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ batch, q_sel_len, n_idx, idx_hd }, 4, s));
        const qn = try cmm.rmsNorm(q4, aw.idx_q_norm, c.rms_norm_eps, s);
        defer _ = mlx.mlx_array_free(qn);
        const perm = [_]c_int{ 0, 2, 1, 3 };
        var qt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qt);
        try mlx.check(mlx.mlx_transpose_axes(&qt, qn, &perm, 4, s));
        var q_r = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(q_r);
        try mlx.check(mlx.mlx_fast_rope(&q_r, qt, rope_dims, false, rope_base, 1.0, q_sel_offset, none_freqs, s));
        break :blk_fb q_r;
    };
    defer _ = mlx.mlx_array_free(q_rope);

    var pv = try qsa.pooledView(s);
    defer cmm.freeArr(&pv);
    const pq_opt = if (batch == 1 and q_sel_len > quant_reader_min_rows and qsaScoreI8Enabled()) try qsa.pooledQuantView(s) else null;
    defer if (pq_opt) |pq| {
        _ = mlx.mlx_array_free(pq[0]);
        _ = mlx.mlx_array_free(pq[1]);
    };
    const pq_arr: ?Array = if (pq_opt) |pq| pq[0] else null;
    const ps_arr: ?Array = if (pq_opt) |pq| pq[1] else null;

    if (batch == 1 and q_sel_len > quant_reader_min_rows and qsaScoreI8Enabled() and qsaScoreSelectFusedEnabled() and nb <= 8192) {
        return try tnx.qsa.qsaScoreSelectFusedI8PreQuant(q_rope, pv, pq_arr, ps_arr, q_sel_offset, ratio, block_topk, s);
    }
    const env_chunk = qsaScoreChunkSize();
    if (batch == 1 and q_sel_len > quant_reader_min_rows and qsaScoreI8Enabled() and nb > 8192 and block_topk <= 512 and qsaScoreSelectSplitEnabled()) {
        const sp_chunk: c_int = if (env_chunk > 0) env_chunk else 4096;
        return try tnx.qsa.qsaScoreSelectSplitI8PreQuant(q_rope, pv, pq_arr, ps_arr, q_sel_offset, ratio, block_topk, sp_chunk, s);
    }
    const auto_chunk: c_int = if (env_chunk > 0)
        env_chunk
    else if (batch == 1 and q_sel_len > quant_reader_min_rows and qsaScoreI8Enabled() and (@as(u64, @intCast(q_sel_len)) * @as(u64, @intCast(nb)) > 134_217_728 or nb > 8192)) blk_ac: {
        const cap_rows: u64 = 134_217_728 / @max(@as(u64, 1), @as(u64, @intCast(nb)));
        const aligned: u64 = cap_rows & ~@as(u64, 255);
        break :blk_ac @max(@as(c_int, 512), @min(@min(q_sel_len, @as(c_int, 4096)), @as(c_int, @intCast(@min(aligned, 4096)))));
    } else 0;
    if (auto_chunk > 0 and q_sel_len > auto_chunk and batch == 1 and qsaScoreI8Enabled()) {
        if (pq_arr != null and ps_arr != null) {
            return try tnx.qsa.qsaScoreAndSelectChunkedI8PreQuant(q_rope, pv, pq_arr.?, ps_arr.?, q_sel_offset, ratio, block_topk, auto_chunk, .float16, s);
        }
        return try tnx.qsa.qsaScoreAndSelectChunkedI8(q_rope, pv, q_sel_offset, ratio, block_topk, auto_chunk, .float16, s);
    }
    const chunk = env_chunk;
    if (chunk > 0 and q_sel_len > chunk and batch == 1) {
        const kb: c_int = @min(nb, block_topk);
        const max_chunks: usize = 64;
        var parts: [max_chunks]Array = @splat(.{ .ctx = null });
        var n_parts: usize = 0;
        defer for (parts[0..n_parts]) |p| {
            if (p.ctx != null) _ = mlx.mlx_array_free(p);
        };
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const st3_pv = [_]c_int{ 1, 1, 1 };
        var t0: c_int = 0;
        while (t0 < q_sel_len and n_parts < max_chunks) {
            const t1: c_int = if (n_parts + 1 == max_chunks) q_sel_len else @min(q_sel_len, t0 + chunk);
            const s_len: c_int = t1 - t0;
            const nb_vis: c_int = @min(nb, @divTrunc(q_sel_offset + t1, ratio));
            const nb_t: c_int = @min(nb, @max(kb, nb_vis));

            var q_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl);
            try mlx.check(mlx.mlx_slice(&q_sl, q_rope, &[_]c_int{ 0, 0, t0, 0 }, 4, &[_]c_int{ 1, n_idx, t1, idx_hd }, 4, &st4, 4, s));
            var q_sl_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl_c);
            try mlx.check(mlx.mlx_contiguous(&q_sl_c, q_sl, false, s));

            const pv_sl: Array = if (nb_t < nb) blk_pv: {
                var sl = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sl);
                try mlx.check(mlx.mlx_slice(&sl, pv, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, nb_t, idx_hd }, 3, &st3_pv, 3, s));
                break :blk_pv sl;
            } else try cmm.cloneArr(pv);
            defer _ = mlx.mlx_array_free(pv_sl);
            var pv_sl_c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pv_sl_c);
            try mlx.check(mlx.mlx_contiguous(&pv_sl_c, pv_sl, false, s));

            const sc_sl = if (qsaScoreI8Enabled() and s_len > 8)
                try tnx.qsa.qsaScoreFusedI8Causal(q_sl_c, pv_sl_c, q_sel_offset + t0, ratio, .float16, s)
            else
                try tnx.qsa.qsaScoreFused(q_sl_c, pv_sl_c, s);
            defer _ = mlx.mlx_array_free(sc_sl);
            parts[n_parts] = try tnx.qsa.qsaSelectTopBlocks(sc_sl, q_sel_offset + t0, s_len, nb_t, ratio, block_topk, s);
            n_parts += 1;
            t0 = t1;
        }
        const pvec = mlx.mlx_vector_array_new_data(&parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(pvec);
        var cat_blocks = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cat_blocks);
        try mlx.check(mlx.mlx_concatenate_axis(&cat_blocks, pvec, 1, s));
        return cat_blocks;
    }
    const scores = if (qsaScoreI8Enabled() and q_sel_len > 8)
        (if (pq_arr != null and ps_arr != null)
            try tnx.qsa.qsaScoreFusedI8CausalWithPooledQuant(q_rope, pq_arr.?, ps_arr.?, q_sel_offset, ratio, .float16, s)
        else
            try tnx.qsa.qsaScoreFusedI8Causal(q_rope, pv, q_sel_offset, ratio, .float16, s))
    else
        try tnx.qsa.qsaScoreFused(q_rope, pv, s);
    defer _ = mlx.mlx_array_free(scores);
    return try tnx.qsa.qsaSelectTopBlocks(scores, q_sel_offset, q_sel_len, nb, ratio, block_topk, s);
}

pub fn forward(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    x: Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    s: Stream,
) !Array {
    return forwardWithRot(c, aw, qsa, x, null, cache_ops, cache, layer, offset, batch, seq_len, angles_opt, eps_arr_opt, s);
}

pub const AttnProjOut = struct {
    q_proj: Array = .{ .ctx = null },
    k_proj: Array = .{ .ctx = null },
    v_proj: Array = .{ .ctx = null },
    idx_qk_arr: Array = .{ .ctx = null },
    j_all: Array = .{ .ctx = null },
    j_stride: c_int = 0,

    pub fn deinit(self: *AttnProjOut) void {
        cmm.freeArr(&self.q_proj);
        cmm.freeArr(&self.k_proj);
        cmm.freeArr(&self.v_proj);
        cmm.freeArr(&self.idx_qk_arr);
        cmm.freeArr(&self.j_all);
    }
};

fn blockConfigForAttn(fmt: h8l.Format, m: c_int, n: c_int, k: c_int) ?tnx.Config {
    return h8l.blockConfigForHint8(fmt, m, n, k);
}

pub fn canSkipBf16Mixed(c: *const cfg_mod.Config, aw: *const FullAttnWeights, batch: c_int, seq_len: c_int, s: Stream) bool {
    _ = c;
    if (batch != 1 or seq_len < 256 or !mlx.streamIsGpu(s) or hessian.isActive() or h8l.trunkQ4AllEnabled()) return false;
    const jq = aw.joined_qkvi orelse return false;
    if (jq != .hint8) return false;
    const hw = jq.hint8;
    if (hw.fmt.scale != .block or hw.fmt.h != 256 or hw.fmt.b != 256 or hw.fmt.wrow) return false;
    return blockConfigForAttn(hw.fmt, seq_len, @intCast(hw.rows), @intCast(hw.cols)) != null;
}

pub fn projectAttnInputs(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    batch: c_int,
    seq_len: c_int,
    h_count: c_int,
    kv_h: c_int,
    hd: c_int,
    s: Stream,
) !AttnProjOut {
    const x_key: ?*anyopaque = if (x.ctx != null) x.ctx else if (x_q_opt) |xq| xq.ctx else null;
    var ac: h8l.ActCache = .{};
    defer ac.deinit();
    if (x_rot_opt) |xr| try ac.seedRot(x_key, batch * seq_len, @intCast(c.hidden_size), xr);
    if (x_q_opt) |xq| {
        if (x_s_opt) |xs| try ac.seedQuantB256(x_key, @intCast(c.hidden_size), xq, xs);
    }

    var out: AttnProjOut = .{};
    errdefer out.deinit();
    const st3 = [_]c_int{ 1, 1, 1 };
    if (aw.joined_qkvi) |*jq| {
        const j_all = if (x.ctx == null) blk_jq: {
            const xq = x_q_opt orelse return error.MissingPreQuantizedInput;
            const xs = x_s_opt orelse return error.MissingPreQuantizedInput;
            if (jq.* != .hint8) return error.MissingPreQuantizedInput;
            const hw = &jq.hint8;
            const blk_cfg = blockConfigForAttn(hw.fmt, batch * seq_len, @intCast(hw.rows), @intCast(hw.cols)) orelse return error.Hint8BlockConfigMissing;
            const j_2d = try tnx.gemmI8Block(xq, hw.q, xs, hw.s, blk_cfg, .bfloat16, s);
            defer _ = mlx.mlx_array_free(j_2d);
            var j_3d = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(j_3d);
            try mlx.check(mlx.mlx_reshape(&j_3d, j_2d, &[_]c_int{ batch, seq_len, @intCast(hw.rows) }, 3, s));
            break :blk_jq j_3d;
        } else try h8l.matmul(x, jq, &ac, s);
        var keep_j_all = false;
        defer if (!keep_j_all) {
            _ = mlx.mlx_array_free(j_all);
        };
        const q_w = h_count * hd * 2;
        const k_w = kv_h * hd;
        const i_w: c_int = @intCast((c.indexer_n_heads + 1) * c.indexer_head_dim);
        out.q_proj = mlx.mlx_array_new();
        out.k_proj = mlx.mlx_array_new();
        out.v_proj = mlx.mlx_array_new();
        out.idx_qk_arr = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&out.q_proj, j_all, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, seq_len, q_w }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&out.k_proj, j_all, &[_]c_int{ 0, 0, q_w }, 3, &[_]c_int{ batch, seq_len, q_w + k_w }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&out.v_proj, j_all, &[_]c_int{ 0, 0, q_w + k_w }, 3, &[_]c_int{ batch, seq_len, q_w + 2 * k_w }, 3, &st3, 3, s));
        try mlx.check(mlx.mlx_slice(&out.idx_qk_arr, j_all, &[_]c_int{ 0, 0, q_w + 2 * k_w }, 3, &[_]c_int{ batch, seq_len, q_w + 2 * k_w + i_w }, 3, &st3, 3, s));
        if (attnEpiJoinedEnabled()) {
            out.j_all = j_all;
            out.j_stride = q_w + 2 * k_w + i_w;
            keep_j_all = true;
        }
    } else {
        if (x.ctx == null) return error.MissingPreQuantizedInput;
        out.q_proj = try h8l.matmul(x, &aw.q_proj, &ac, s);
        out.k_proj = try h8l.matmul(x, &aw.k_proj, &ac, s);
        out.v_proj = try h8l.matmul(x, &aw.v_proj, &ac, s);
        out.idx_qk_arr = try h8l.matmul(x, &aw.idx_qk, &ac, s);
    }
    return out;
}

pub fn finishAttnOut(
    aw: *const FullAttnWeights,
    attn_out: Array,
    q_proj: Array,
    gate: Array,
    h_count: c_int,
    hd: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    return finishAttnOutStrided(aw, attn_out, q_proj, q_proj, h_count * 2 * hd, gate, h_count, hd, batch, seq_len, s);
}

pub fn finishAttnOutStrided(
    aw: *const FullAttnWeights,
    attn_out: Array,
    q_proj: Array,
    q_epi: Array,
    q_epi_stride: c_int,
    gate: Array,
    h_count: c_int,
    hd: c_int,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const oproj_nax_min = attnOprojNaxMinM();
    if (!h8l.trunkQ4AllEnabled() and oproj_nax_min > 0 and batch == 1 and seq_len >= oproj_nax_min and seq_len <= tnx.hint8_gemv.max_m and hd == 256 and
        aw.o_proj == .hint8 and aw.o_proj.hint8.fmt.scale == .block and
        aw.o_proj.hint8.fmt.h == 256 and aw.o_proj.hint8.fmt.b == 256 and mlx.streamIsGpu(s))
    {
        const hw = &aw.o_proj.hint8;
        const a_dt = mlx.mlx_array_dtype(attn_out);
        const out_dt: mlx.mlx_dtype = if (a_dt == .float32) .bfloat16 else a_dt;
        var qa = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_out, q_epi, h_count, seq_len, q_epi_stride, s);
        defer qa.deinit();
        const bn_o: c_int = if (hw.rows <= 2048) 32 else 64;
        if (tnx.hint8_decode.refusalGemmI8NarrowB256F(qa.q, qa.s, hw.q, hw.s, out_dt, bn_o, 4) == null) {
            const y_2d = try tnx.hint8_decode.gemmI8NarrowB256F(qa.q, qa.s, hw.q, hw.s, out_dt, bn_o, 4, s);
            defer _ = mlx.mlx_array_free(y_2d);
            var out3 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out3);
            try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ batch, seq_len, @intCast(hw.rows) }, 3, s));
            return out3;
        }
    }
    if (batch == 1 and hd == 256 and h8l.preRotatedEligible(&aw.o_proj, seq_len, s)) {
        const a_dt = mlx.mlx_array_dtype(attn_out);
        const out_dt: mlx.mlx_dtype = if (a_dt == .float32) .bfloat16 else a_dt;
        const xrot_dt = h8l.preRotatedDtype(&aw.o_proj, seq_len);
        const x_rot = try tnx.qwen4.epilogue.attnGateMulRot(attn_out, q_epi, h_count, seq_len, q_epi_stride, xrot_dt, s);
        defer _ = mlx.mlx_array_free(x_rot);
        return try h8l.matmulWithPreRotated(x_rot, &aw.o_proj, batch, seq_len, out_dt, s);
    }
    if (!h8l.trunkQ4AllEnabled() and batch == 1 and seq_len > tnx.hint8_gemv.max_m and hd == 256 and
        aw.o_proj == .hint8 and aw.o_proj.hint8.fmt.scale == .block and
        aw.o_proj.hint8.fmt.h == 256 and aw.o_proj.hint8.fmt.b == 256 and mlx.streamIsGpu(s))
    {
        const hw = &aw.o_proj.hint8;
        if (blockConfigForAttn(hw.fmt, seq_len, @intCast(hw.rows), @intCast(hw.cols))) |blk_cfg| {
            const a_dt = mlx.mlx_array_dtype(attn_out);
            const out_dt: mlx.mlx_dtype = if (a_dt == .float32) .bfloat16 else a_dt;
            var qa = try tnx.qwen4.epilogue.attnGateMulQuantPrefill(attn_out, q_epi, h_count, seq_len, q_epi_stride, s);
            defer qa.deinit();
            const y_2d = try tnx.gemmI8Block(qa.q, hw.q, qa.s, hw.s, blk_cfg, out_dt, s);
            defer _ = mlx.mlx_array_free(y_2d);
            var out3 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out3);
            try mlx.check(mlx.mlx_reshape(&out3, y_2d, &[_]c_int{ batch, seq_len, @intCast(hw.rows) }, 3, s));
            return out3;
        }
    }
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var attn_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_t);
    try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm, 4, s));

    var gate_owned = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_owned);
    const gate_use: Array = if (gate.ctx != null) gate else blk_gate: {
        var qg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qg);
        try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, s));
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&gate_owned, qg, &[_]c_int{ 0, 0, 0, hd }, 4, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, &st4, 4, s));
        break :blk_gate gate_owned;
    };

    const flat_shape = [_]c_int{ batch, seq_len, h_count * hd };
    if (try gates.stridedSigmoidGateMul(s, attn_t, gate_use)) |gated_4d| {
        defer _ = mlx.mlx_array_free(gated_4d);
        var gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated);
        try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, s));
        return try h8l.matmul(gated, &aw.o_proj, null, s);
    }

    var gate_sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sig);
    try mlx.check(mlx.mlx_sigmoid(&gate_sig, gate_use, s));
    var gated_4d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated_4d);
    try mlx.check(mlx.mlx_multiply(&gated_4d, attn_t, gate_sig, s));
    var gated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gated);
    try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, s));
    return try h8l.matmul(gated, &aw.o_proj, null, s);
}

/// Batched single-token full-attention decode across `B` independent slots (`x: [1, B, hidden]`).
pub fn forwardBatchedDecode(
    allocator: std.mem.Allocator,
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa_slots: []*QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    offsets: []const c_int,
    eps_arr_opt: ?Array,
    s: Stream,
) !Array {
    return forwardBatchedDecodeWithPrecomputed(allocator, c, aw, qsa_slots, x, x_rot_opt, cache_ops, caches, layer, offsets, eps_arr_opt, null, s);
}

pub const max_batched_decode_lanes: usize = 256;

/// Batched QSA score + top-k block selection over `1..max_batched_decode_lanes` lanes.
/// Fast path (`<= 16` lanes) dispatches directly with zero extra slices/concats.
pub fn qsaScoreAndSelectBatchChunked(
    q_idx: Array, // [1, 4, m_tot, 128]
    k_raw: Array, // [1, m_tot, 128]
    idx_k_norm: Array, // [128]
    sc_lanes: []const tnx.qsa.QsaScoreBatchLane,
    sel_lanes: []const tnx.qsa.QsaSelectBatchLane,
    ratio: c_int,
    block_topk: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    m_c: c_int,
    s: Stream,
) !Array {
    const n_lanes = sc_lanes.len;
    if (n_lanes == 0 or n_lanes > max_batched_decode_lanes or sel_lanes.len != n_lanes) {
        return error.InvalidBatchSize;
    }
    if (n_lanes <= 16) {
        const scores = try tnx.qsa.qsaScoreDecodeWithExtraBatch(q_idx, k_raw, idx_k_norm, sc_lanes, ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(scores);
        return tnx.qsa.qsaSelectTopBlocksBatch(scores, sel_lanes, ratio, block_topk, m_c, s);
    }

    var global_max_nb: c_int = 1;
    for (sel_lanes) |sl| global_max_nb = @max(global_max_nb, sl.nb);
    const kb_global: c_int = @min(global_max_nb, block_topk);

    var blk_chunks: [(max_batched_decode_lanes + 15) / 16]Array = @splat(.{ .ctx = null });
    var n_blk_chunks: usize = 0;
    defer for (0..n_blk_chunks) |ci| cmm.freeArr(&blk_chunks[ci]);

    var total_m: c_int = 0;
    var c_start: usize = 0;
    while (c_start < n_lanes) : (c_start += 16) {
        const c_end = @min(c_start + 16, n_lanes);
        const n_sub = c_end - c_start;
        const chunk_row0 = sel_lanes[c_start].row_off;
        if (chunk_row0 != total_m) return error.InvalidShape;
        var sel_sub: [16]tnx.qsa.QsaSelectBatchLane = undefined;
        var chunk_m: c_int = 0;
        for (0..n_sub) |bi| {
            sel_sub[bi] = sel_lanes[c_start + bi];
            if (sel_sub[bi].row_off != chunk_row0 + chunk_m) return error.InvalidShape;
            sel_sub[bi].row_off = chunk_m;
            chunk_m += sel_sub[bi].n_q;
        }
        total_m += chunk_m;
        const sc_sub = try tnx.qsa.qsaScoreDecodeWithExtraBatch(q_idx, k_raw, idx_k_norm, sc_lanes[c_start..c_end], ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(sc_sub);
        const sel_blk = try tnx.qsa.qsaSelectTopBlocksBatch(sc_sub, sel_sub[0..n_sub], ratio, block_topk, chunk_m, s);
        const sel_kb = mlx.getShape(sel_blk)[2];
        if (sel_kb == kb_global) {
            blk_chunks[n_blk_chunks] = sel_blk;
        } else {
            defer _ = mlx.mlx_array_free(sel_blk);
            const sent_val = mlx.mlx_array_new_int(std.math.maxInt(i32));
            defer _ = mlx.mlx_array_free(sent_val);
            var pad = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pad);
            try mlx.check(mlx.mlx_full(&pad, &[_]c_int{ 1, chunk_m, kb_global - sel_kb }, 3, sent_val, .int32, s));
            const pair = [_]Array{ sel_blk, pad };
            const pv = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(pv);
            var padded = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(padded);
            try mlx.check(mlx.mlx_concatenate_axis(&padded, pv, 2, s));
            blk_chunks[n_blk_chunks] = padded;
        }
        n_blk_chunks += 1;
    }
    if (total_m != m_c) return error.InvalidShape;

    const cv = mlx.mlx_vector_array_new_data(&blk_chunks, n_blk_chunks);
    defer _ = mlx.mlx_vector_array_free(cv);
    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, cv, 1, s));
    return cat;
}

fn isPoolRowContiguousIfAvailable(arr: Array) bool {
    const st = mlx.arrayStridesIfAvailable(arr) orelse return true;
    const sh = mlx.getShape(arr);
    var expect: i64 = 1;
    var ax: usize = sh.len;
    while (ax > 0) {
        ax -= 1;
        if (sh[ax] > 1 and st[ax] != expect) return false;
        expect *= @as(i64, sh[ax]);
    }
    return true;
}

/// Single-dispatch pooled `TrunkGroupKvPool` QSA decode scorer (`QSA_KERNEL == 43`,
/// `tnx.qsa.qsaScoreDecodePooled`) + batch-256 `tnx.qsa.qsaSelectTopBlocksBatch`.
/// Supports both all-sparse (`n_sparse == n_lanes`, zero-copy reuse of `slot_rows_all`) and
/// mixed dense+sparse (`0 < n_sparse < n_lanes`, compacting only sparse lanes) in 2 Metal
/// dispatches total (0 pool `mlx_slice`, 0 `qsaPoolDepBarrier` copies, 0 chunking).
/// Returns `null` if any precondition fails so the caller falls back seamlessly to the chunked path.
pub fn qsaScoreAndSelectPooledBatch(
    alloc: std.mem.Allocator,
    q_idx: Array, // [1, 4, m_c, 128] or [m_c, 4, 128] bf16
    k_raw: Array, // [1, m_c, 128] or [m_c, 128] bf16
    pooled_k_pool: Array, // [pool_cap, nb_cap, 128] bf16
    raw_tail_pool: Array, // [pool_cap, tail_cap, 128] bf16
    idx_k_norm: Array, // [128] bf16/f16/f32
    slot_rows_all: Array, // [n_lanes] int32 (reused directly when all lanes are sparse)
    slot_rows_i32: []const i32,
    dep_in: ?Array, // optional [1] int32 fence token from `qsa_dep[qi]`
    lanes_all: []const tnx.qsa.QsaScorePooledLane,
    sel_lanes_all: []const tnx.qsa.QsaSelectBatchLane,
    is_sparse: []const bool,
    ratio: c_int,
    block_topk: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    m_c: c_int,
    s: Stream,
) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const n_lanes = is_sparse.len;
    if (n_lanes == 0 or n_lanes > max_batched_decode_lanes or
        lanes_all.len != n_lanes or sel_lanes_all.len != n_lanes or slot_rows_i32.len < n_lanes)
    {
        return null;
    }
    if (ratio < 1 or block_topk < 1 or m_c < 1) return null;
    if (rope_dims != 64 and rope_dims != 0) return null;
    if (q_idx.ctx == null or k_raw.ctx == null or pooled_k_pool.ctx == null or
        raw_tail_pool.ctx == null or idx_k_norm.ctx == null)
    {
        return null;
    }

    const q_ndim = mlx.mlx_array_ndim(q_idx);
    const k_ndim = mlx.mlx_array_ndim(k_raw);
    if ((q_ndim != 4 and q_ndim != 3) or (k_ndim != 3 and k_ndim != 2)) return null;
    const qs = mlx.getShape(q_idx);
    const ks = mlx.getShape(k_raw);
    if (q_ndim == 3) {
        if (qs[0] != m_c or qs[1] != 4 or qs[2] != 128) return null;
    } else {
        if (qs[0] != 1 or qs[1] != 4 or qs[2] != m_c or qs[3] != 128) return null;
    }
    if (k_ndim == 3 and ks[0] != 1) return null;
    if (ks[k_ndim - 2] != m_c or ks[k_ndim - 1] != 128) return null;

    if (mlx.mlx_array_ndim(pooled_k_pool) != 3 or mlx.mlx_array_ndim(raw_tail_pool) != 3) return null;
    const psh = mlx.getShape(pooled_k_pool);
    const tsh = mlx.getShape(raw_tail_pool);
    const pool_cap = psh[0];
    const nb_cap = psh[1];
    const tail_cap = tsh[1];
    if (pool_cap < 1 or pool_cap > 256 or nb_cap < 1 or psh[2] != 128) return null;
    if (tsh[0] != pool_cap or tail_cap < 1 or tsh[2] != 128) return null;

    if (mlx.mlx_array_dtype(q_idx) != .bfloat16 or mlx.mlx_array_dtype(k_raw) != .bfloat16 or
        mlx.mlx_array_dtype(pooled_k_pool) != .bfloat16 or mlx.mlx_array_dtype(raw_tail_pool) != .bfloat16)
    {
        return null;
    }
    if (!isPoolRowContiguousIfAvailable(pooled_k_pool) or !isPoolRowContiguousIfAvailable(raw_tail_pool)) {
        return null;
    }

    const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
    if ((knorm_dt != .bfloat16 and knorm_dt != .float16 and knorm_dt != .float32) or
        mlx.mlx_array_size(idx_k_norm) != 128)
    {
        return null;
    }
    if (dep_in) |di| {
        if (di.ctx == null or mlx.mlx_array_dtype(di) != .int32 or mlx.mlx_array_size(di) < 1) return null;
    }

    var n_sp: usize = 0;
    for (0..n_lanes) |k| {
        if (!is_sparse[k]) continue;
        const pl = lanes_all[k];
        const sl = sel_lanes_all[k];
        const sr = slot_rows_i32[k];
        if (sr < 0 or sr >= pool_cap) return null;
        const nb_tot_i64: i64 = @as(i64, pl.nb_hist) + @as(i64, pl.n_extra);
        if (pl.n_q < 1 or pl.n_q > 16 or pl.nb_hist < 0 or pl.nb_hist > nb_cap or pl.n_extra < 0 or
            nb_tot_i64 < 1 or nb_tot_i64 > std.math.maxInt(c_int) or pl.n_htail < 0 or pl.n_htail > tail_cap)
        {
            return null;
        }
        if (pl.row_off < 0 or @as(i64, pl.row_off) + @as(i64, pl.n_q) > @as(i64, m_c)) return null;
        if (sl.row_off != pl.row_off or sl.n_q != pl.n_q or sl.nb < 1 or @as(i64, sl.nb) > nb_tot_i64) {
            return null;
        }
        if (pl.n_extra > 0) {
            const ga = pl.gather_ids orelse return null;
            const va = pl.vis_flags orelse return null;
            if (ga.ctx == null or va.ctx == null) return null;
            if (mlx.mlx_array_dtype(ga) != .int32 or mlx.mlx_array_dtype(va) != .int32) return null;
            if (mlx.mlx_array_ndim(ga) != 1 or mlx.mlx_array_ndim(va) != 1) return null;
            const need_v: usize = std.math.mul(usize, @intCast(pl.n_extra), @intCast(pl.n_q)) catch return null;
            const need_g: usize = std.math.mul(usize, need_v, @intCast(ratio)) catch return null;
            if (mlx.mlx_array_size(va) < need_v or mlx.mlx_array_size(ga) < need_g) return null;
        }
        n_sp += 1;
    }
    if (n_sp == 0) return null;

    var sp_lanes_own: ?[]tnx.qsa.QsaScorePooledLane = null;
    defer if (sp_lanes_own) |buf| alloc.free(buf);
    var sp_sel_own: ?[]tnx.qsa.QsaSelectBatchLane = null;
    defer if (sp_sel_own) |buf| alloc.free(buf);
    var sp_slot_own: Array = .{ .ctx = null };
    defer cmm.freeArr(&sp_slot_own);

    var lanes_use: []const tnx.qsa.QsaScorePooledLane = lanes_all;
    var sel_use: []const tnx.qsa.QsaSelectBatchLane = sel_lanes_all;
    var slot_rows_use: Array = undefined;

    if (n_sp == n_lanes) {
        slot_rows_use = if (slot_rows_all.ctx != null and
            mlx.mlx_array_dtype(slot_rows_all) == .int32 and
            mlx.mlx_array_size(slot_rows_all) >= n_lanes)
            slot_rows_all
        else blk_sr_all: {
            sp_slot_own = mlx.mlx_array_new_data(slot_rows_i32.ptr, &[_]c_int{@intCast(n_lanes)}, 1, .int32);
            break :blk_sr_all sp_slot_own;
        };
    } else {
        const sp_lanes = try alloc.alloc(tnx.qsa.QsaScorePooledLane, n_sp);
        sp_lanes_own = sp_lanes;
        const sp_sel = try alloc.alloc(tnx.qsa.QsaSelectBatchLane, n_sp);
        sp_sel_own = sp_sel;
        const sp_slots = try alloc.alloc(i32, n_sp);
        defer alloc.free(sp_slots);
        var si: usize = 0;
        for (0..n_lanes) |k| {
            if (!is_sparse[k]) continue;
            sp_lanes[si] = lanes_all[k];
            sp_sel[si] = sel_lanes_all[k];
            sp_slots[si] = slot_rows_i32[k];
            si += 1;
        }
        sp_slot_own = mlx.mlx_array_new_data(sp_slots.ptr, &[_]c_int{@intCast(n_sp)}, 1, .int32);
        lanes_use = sp_lanes;
        sel_use = sp_sel;
        slot_rows_use = sp_slot_own;
    }

    const scores = try tnx.qsa.qsaScoreDecodePooled(
        q_idx,
        k_raw,
        pooled_k_pool,
        raw_tail_pool,
        idx_k_norm,
        slot_rows_use,
        dep_in,
        lanes_use,
        ratio,
        rope_dims,
        rope_theta,
        eps,
        s,
    );
    defer _ = mlx.mlx_array_free(scores);
    return try tnx.qsa.qsaSelectTopBlocksBatch(scores, sel_use, ratio, block_topk, m_c, s);
}

/// Batched QSA gather-SDPA over `1..max_batched_decode_lanes` (`1..64`) lanes.
/// Delegates directly to `tnx.qsa.qsaGatherSdpaTreeBatch` (which natively chunks at `b_cap = 12`
/// without outer slices or non-contiguous copies!).
pub fn qsaGatherSdpaTreeBatchChunked(
    q_all: Array, // [1, hq, m_tot, 256]
    new_k_all: Array, // [1, hkv, m_tot, 256]
    new_v_all: Array, // [1, hkv, m_tot, 256]
    blocks_all: Array, // [1, m_tot, kb_stride]
    anc_mask_all: ?Array, // optional [m_tot] uint32
    lanes: []const tnx.qsa.QsaTreeBatchLane,
    ratio: c_int,
    scale: f32,
    s: Stream,
) !Array {
    if (lanes.len == 0 or lanes.len > max_batched_decode_lanes) return error.InvalidBatchSize;
    return tnx.qsa.qsaGatherSdpaTreeBatch(q_all, new_k_all, new_v_all, blocks_all, anc_mask_all, lanes, ratio, scale, s);
}

/// Batched QSA score + top-k block selection supporting arbitrary interleaved mixes of dense
/// (`is_sparse[k] == false`, skipped here and attended via `kb == 0` in `qsaGatherSdpaTreeBatch`)
/// and sparse (`is_sparse[k] == true`) lanes across `1..max_batched_decode_lanes` (`1..64`).
/// Returns `[1, m_c, kb_global]` int32 (dense rows are dummy zeros, never dereferenced when `kb == 0`).
pub fn qsaScoreAndSelectMixedBatch(
    q_idx: Array, // [1, 4, m_c, 128]
    k_raw: Array, // [1, m_c, 128]
    idx_k_norm: Array, // [128]
    sc_lanes: []const tnx.qsa.QsaScoreBatchLane,
    sel_lanes: []const tnx.qsa.QsaSelectBatchLane,
    is_sparse: []const bool,
    row_offs: []const c_int,
    row_lens: []const c_int,
    ratio: c_int,
    block_topk: c_int,
    rope_dims: c_int,
    rope_theta: f32,
    eps: f32,
    m_c: c_int,
    s: Stream,
) !Array {
    const n_lanes = is_sparse.len;
    if (n_lanes == 0 or n_lanes > max_batched_decode_lanes or sc_lanes.len != n_lanes or
        sel_lanes.len != n_lanes or row_offs.len != n_lanes or row_lens.len != n_lanes)
    {
        return error.InvalidBatchSize;
    }
    var n_sparse: usize = 0;
    var global_max_nb: c_int = 1;
    for (0..n_lanes) |k| {
        if (is_sparse[k]) {
            n_sparse += 1;
            global_max_nb = @max(global_max_nb, sel_lanes[k].nb);
        }
    }
    if (n_sparse == 0) {
        return zeroArr(&[_]c_int{ 1, m_c, 1 }, .int32, s);
    }
    if (n_sparse == n_lanes) {
        return qsaScoreAndSelectBatchChunked(q_idx, k_raw, idx_k_norm, sc_lanes, sel_lanes, ratio, block_topk, rope_dims, rope_theta, eps, m_c, s);
    }

    const kb_global: c_int = @min(global_max_nb, block_topk);
    if (n_sparse <= 16) {
        var sp_sc: [16]tnx.qsa.QsaScoreBatchLane = undefined;
        var sp_sel: [16]tnx.qsa.QsaSelectBatchLane = undefined;
        var si: usize = 0;
        for (0..n_lanes) |k| {
            if (!is_sparse[k]) continue;
            sp_sc[si] = sc_lanes[k];
            sp_sel[si] = sel_lanes[k];
            si += 1;
        }
        const scores = try tnx.qsa.qsaScoreDecodeWithExtraBatch(q_idx, k_raw, idx_k_norm, sp_sc[0..si], ratio, rope_dims, rope_theta, eps, s);
        defer _ = mlx.mlx_array_free(scores);
        return tnx.qsa.qsaSelectTopBlocksBatch(scores, sp_sel[0..si], ratio, block_topk, m_c, s);
    }

    var blk_chunks: [max_batched_decode_lanes]Array = @splat(.{ .ctx = null });
    var n_blk_chunks: usize = 0;
    defer for (0..n_blk_chunks) |ci| cmm.freeArr(&blk_chunks[ci]);

    var k_cur: usize = 0;
    var total_m: c_int = 0;
    while (k_cur < n_lanes) {
        const chunk_row0 = row_offs[k_cur];
        if (chunk_row0 != total_m) return error.InvalidShape;
        var sp_sc: [16]tnx.qsa.QsaScoreBatchLane = undefined;
        var sp_sel: [16]tnx.qsa.QsaSelectBatchLane = undefined;
        var sp_cnt: usize = 0;
        var chunk_m: c_int = 0;
        while (k_cur < n_lanes) {
            if (is_sparse[k_cur] and sp_cnt == 16) break;
            if (row_offs[k_cur] != chunk_row0 + chunk_m) return error.InvalidShape;
            if (is_sparse[k_cur]) {
                sp_sc[sp_cnt] = sc_lanes[k_cur];
                sp_sel[sp_cnt] = sel_lanes[k_cur];
                sp_sel[sp_cnt].row_off = chunk_m;
                sp_cnt += 1;
            }
            chunk_m += row_lens[k_cur];
            k_cur += 1;
        }
        total_m += chunk_m;
        if (sp_cnt == 0) {
            blk_chunks[n_blk_chunks] = try zeroArr(&[_]c_int{ 1, chunk_m, kb_global }, .int32, s);
        } else {
            const sc_sub = try tnx.qsa.qsaScoreDecodeWithExtraBatch(q_idx, k_raw, idx_k_norm, sp_sc[0..sp_cnt], ratio, rope_dims, rope_theta, eps, s);
            defer _ = mlx.mlx_array_free(sc_sub);
            const sel_blk = try tnx.qsa.qsaSelectTopBlocksBatch(sc_sub, sp_sel[0..sp_cnt], ratio, block_topk, chunk_m, s);
            const sel_kb = mlx.getShape(sel_blk)[2];
            if (sel_kb == kb_global) {
                blk_chunks[n_blk_chunks] = sel_blk;
            } else {
                defer _ = mlx.mlx_array_free(sel_blk);
                const sent_val = mlx.mlx_array_new_int(std.math.maxInt(i32));
                defer _ = mlx.mlx_array_free(sent_val);
                var pad = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pad);
                try mlx.check(mlx.mlx_full(&pad, &[_]c_int{ 1, chunk_m, kb_global - sel_kb }, 3, sent_val, .int32, s));
                const pair = [_]Array{ sel_blk, pad };
                const pv = mlx.mlx_vector_array_new_data(&pair, 2);
                defer _ = mlx.mlx_vector_array_free(pv);
                var padded = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(padded);
                try mlx.check(mlx.mlx_concatenate_axis(&padded, pv, 2, s));
                blk_chunks[n_blk_chunks] = padded;
            }
        }
        n_blk_chunks += 1;
    }
    if (total_m != m_c) return error.InvalidShape;
    if (n_blk_chunks == 1) {
        const ret = blk_chunks[0];
        blk_chunks[0] = .{ .ctx = null };
        return ret;
    }
    const cv = mlx.mlx_vector_array_new_data(&blk_chunks, n_blk_chunks);
    defer _ = mlx.mlx_vector_array_free(cv);
    var cat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, cv, 1, s));
    return cat;
}

/// Batched QSA tail + block commit for one full-attention layer (`MLX_SERVE_QWEN4_QSA_BATCH_TAIL_COMMIT=1`):
/// replaces per-lane `mlx_slice + concatSeq + mlx_contiguous(copy=true)` with `tnx.qsa.qsaTailCommitBatch`
/// (`QSA_KERNEL == 38`, 24 lanes/launch -> 1..3 launches per layer for `B = 1..64`), updates each lane's
/// `raw_tail` (as a contiguous prefix slice of the packed `[n_lanes, ratio-1, D]` output) and `hist_len`,
/// and batches `mean -> rmsNorm -> grouped mlx_fast_rope -> appendPooled` across all lanes completing blocks.
pub fn commitQsaTailsAndBlocksBatch(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa_layers: []*QsaSlotLayer,
    raw_k_all: Array, // [1, M_tot, idx_hd] bf16
    qsa_begs: []const c_int,
    lane_path_lens: []const i32,
    out_n_new: []c_int,
    out_rem: []c_int,
    s: Stream,
) !void {
    const n_lanes = qsa_layers.len;
    if (n_lanes == 0 or n_lanes > max_batched_decode_lanes or qsa_begs.len != n_lanes or
        lane_path_lens.len != n_lanes or out_n_new.len != n_lanes or out_rem.len != n_lanes)
    {
        return error.InvalidBatchSize;
    }
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const idx_hd: c_int = @intCast(c.indexer_head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const st3 = [_]c_int{ 1, 1, 1 };
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };

    var tc_lanes: [max_batched_decode_lanes]tnx.qsa.QsaTailCommitLane = undefined;
    var blk_lanes: [max_batched_decode_lanes]usize = @splat(0);
    var blk_n_new: [max_batched_decode_lanes]c_int = @splat(0);
    var blk_nb: [max_batched_decode_lanes]c_int = @splat(0);
    var blk_src_off: [max_batched_decode_lanes]c_int = @splat(0);
    var n_blk_lanes: usize = 0;
    var total_blocks: c_int = 0;

    for (0..n_lanes) |k| {
        const ql = qsa_layers[k];
        const l_c: c_int = @intCast(lane_path_lens[k]);
        const had_tail = ql.raw_tail.ctx != null;
        const tail_len: c_int = if (had_tail) mlx.getShape(ql.raw_tail)[1] else 0;
        const cat_len: c_int = tail_len + l_c;
        const n_new: c_int = @divTrunc(cat_len, ratio);
        const rem: c_int = @rem(cat_len, ratio);
        out_n_new[k] = n_new;
        out_rem[k] = rem;
        tc_lanes[k] = .{
            .qb = qsa_begs[k],
            .l_c = l_c,
            .old_tail = if (had_tail) ql.raw_tail else null,
            .old_tail_len = tail_len,
        };
        if (n_new > 0) {
            blk_lanes[n_blk_lanes] = k;
            blk_n_new[n_blk_lanes] = n_new;
            blk_nb[n_blk_lanes] = ql.pooledCount();
            blk_src_off[n_blk_lanes] = total_blocks;
            n_blk_lanes += 1;
            total_blocks += n_new;
        }
    }

    var tc_out = try tnx.qsa.qsaTailCommitBatch(raw_k_all, tc_lanes[0..n_lanes], ratio, false, s);
    defer tc_out.deinit();

    for (0..n_lanes) |k| {
        const ql = qsa_layers[k];
        const rem = out_rem[k];
        if (rem > 0) {
            const k_c: c_int = @intCast(k);
            var t_sl = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(t_sl);
            try mlx.check(mlx.mlx_slice(&t_sl, tc_out.new_tails, &[_]c_int{ k_c, 0, 0 }, 3, &[_]c_int{ k_c + 1, rem, idx_hd }, 3, &st3, 3, s));
            cmm.freeArr(&ql.raw_tail);
            ql.raw_tail = t_sl;
        } else {
            cmm.freeArr(&ql.raw_tail);
        }
        ql.hist_len += @as(c_int, @intCast(lane_path_lens[k]));
    }

    if (n_blk_lanes == 0 or tc_out.full_k.ctx == null) return;

    var kb4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kb4);
    try mlx.check(mlx.mlx_reshape(&kb4, tc_out.full_k, &[_]c_int{ 1, total_blocks, ratio, idx_hd }, 4, s));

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

    // Sort by (n_new != 1, nb_cached) so `n_new == 1` lanes sharing `nb_cached` share one `mlx_fast_rope`.
    var order: [max_batched_decode_lanes]usize = undefined;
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
            const run_norm: Array = if (run_cnt == 1) blk_r1: {
                const b_off = blk_src_off[idx0];
                if (b_off == 0 and total_blocks == 1) break :blk_r1 normed_all;
                run_norm_own = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&run_norm_own, normed_all, &[_]c_int{ 0, b_off, 0 }, 3, &[_]c_int{ 1, b_off + 1, idx_hd }, 3, &st3, 3, s));
                break :blk_r1 run_norm_own;
            } else blk_rm: {
                var gather_idx: [max_batched_decode_lanes]i32 = undefined;
                var is_contig_run = true;
                const b0 = blk_src_off[order[oi]];
                for (0..run_cnt) |ri| {
                    const bo = blk_src_off[order[oi + ri]];
                    gather_idx[ri] = bo;
                    if (bo != b0 + @as(c_int, @intCast(ri))) is_contig_run = false;
                }
                if (is_contig_run and b0 == 0 and run_c == total_blocks) {
                    break :blk_rm normed_all;
                } else if (is_contig_run) {
                    run_norm_own = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_slice(&run_norm_own, normed_all, &[_]c_int{ 0, b0, 0 }, 3, &[_]c_int{ 1, b0 + run_c, idx_hd }, 3, &st3, 3, s));
                    break :blk_rm run_norm_own;
                } else {
                    const g_arr = mlx.mlx_array_new_data(gather_idx[0..run_cnt].ptr, &[_]c_int{run_c}, 1, .int32);
                    defer _ = mlx.mlx_array_free(g_arr);
                    run_norm_own = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_take_axis(&run_norm_own, normed_all, g_arr, 1, s));
                    break :blk_rm run_norm_own;
                }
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
                try qsa_layers[blk_lanes[idx0]].appendPooled(np1, s);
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
                    try qsa_layers[blk_lanes[order[oi + ri]]].appendPooled(np_k, s);
                }
            }
            oi = oj;
        } else {
            const b_off = blk_src_off[idx0];
            var norm_i_own: Array = .{ .ctx = null };
            defer cmm.freeArr(&norm_i_own);
            const norm_i: Array = if (b_off == 0 and nn0 == total_blocks)
                normed_all
            else blk_ni: {
                norm_i_own = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&norm_i_own, normed_all, &[_]c_int{ 0, b_off, 0 }, 3, &[_]c_int{ 1, b_off + nn0, idx_hd }, 3, &st3, 3, s));
                break :blk_ni norm_i_own;
            };
            if (rope_dims > 0) {
                var pn4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(pn4);
                try mlx.check(mlx.mlx_expand_dims(&pn4, norm_i, 1, s));
                var roped4 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(roped4);
                try mlx.check(mlx.mlx_fast_rope(&roped4, pn4, rope_dims, false, rope_base, @floatFromInt(ratio), nb0, none_freqs, s));
                var new_pooled_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(new_pooled_i);
                try mlx.check(mlx.mlx_reshape(&new_pooled_i, roped4, &[_]c_int{ 1, nn0, idx_hd }, 3, s));
                try qsa_layers[blk_lanes[idx0]].appendPooled(new_pooled_i, s);
            } else {
                try qsa_layers[blk_lanes[idx0]].appendPooled(norm_i, s);
            }
            oi += 1;
        }
    }
}

/// Rank complete blocks after each lane's newest raw key has been pooled.
pub fn selectSparseBatch(
    qk: Array, q_norm: Array, k_norm: Array, pools: []const Array, offsets: []const c_int,
    rope_dims: c_int, theta: f32, eps: f32, s: Stream,
) !Array {
    const n = pools.len;
    if (n == 0 or n > max_batched_decode_lanes or offsets.len != n) return error.InvalidBatchSize;
    const b: c_int = @intCast(n);
    const pos = mlx.mlx_array_new_data(offsets.ptr, &[_]c_int{b}, 1, .int32);
    defer _ = mlx.mlx_array_free(pos);
    const q = try tnx.qsa.qsaPrepIdxQ(qk, q_norm, pos, b, rope_dims, theta, eps, s);
    defer _ = mlx.mlx_array_free(q);
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    try mlx.check(mlx.mlx_slice(&k, qk, &[_]c_int{ 0, 0, 512 }, 3, &[_]c_int{ 1, b, 640 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var score_lanes: [max_batched_decode_lanes]tnx.qsa.QsaScoreBatchLane = undefined;
    var sel_lanes: [max_batched_decode_lanes]tnx.qsa.QsaSelectBatchLane = undefined;
    for (pools, offsets, 0..) |pool, off, i| {
        const nb = @divTrunc(off + 1, 4);
        score_lanes[i] = .{ .row_off = @intCast(i), .n_q = 1, .pooled_k = pool, .tail_opt = null,
            .gather_ids = null, .vis_flags = null, .nb_hist = nb, .n_extra = 0, .n_htail = 0, .abs_blk0 = nb * 4 };
        sel_lanes[i] = .{ .row_off = @intCast(i), .n_q = 1, .nb = nb, .offset = off };
    }
    return qsaScoreAndSelectBatchChunked(q, k, k_norm, score_lanes[0..n], sel_lanes[0..n], 4, 512, rope_dims, theta, eps, b, s);
}

/// Batched single-token full-attention decode with optional step-hoisted RoPE angle table `ang_all_opt`.
pub fn forwardBatchedDecodeWithPrecomputed(
    allocator: std.mem.Allocator,
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa_slots: []*QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    offsets: []const c_int,
    eps_arr_opt: ?Array,
    ang_all_opt: ?Array,
    s: Stream,
) !Array {
    const b_cnt = caches.len;
    if (b_cnt == 0 or b_cnt > max_batched_decode_lanes or qsa_slots.len != b_cnt or offsets.len != b_cnt) return error.InvalidBatchSize;
    if (b_cnt == 1) {
        var ang_owned: Array = .{ .ctx = null };
        defer cmm.freeArr(&ang_owned);
        const ang_opt: ?Array = if (c.head_dim == 256) blk_ang1: {
            if (ang_all_opt) |aa| break :blk_ang1 aa;
            ang_owned = try qk_norm_rope.ropeAngleRows(s, @intCast(c.rotaryDims()), .{ .value = c.rope_theta, .has_value = true }, .{ .ctx = null }, offsets[0], 1, allocator, 1.0, 1.0);
            break :blk_ang1 ang_owned;
        } else null;
        return forwardWithRot(c, aw, qsa_slots[0], x, x_rot_opt, cache_ops, caches[0], layer, offsets[0], 1, 1, ang_opt, eps_arr_opt, s);
    }

    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const b_c: c_int = @intCast(b_cnt);

    var proj = try projectAttnInputs(c, aw, x, x_rot_opt, null, null, 1, b_c, h_count, kv_h, hd, s);
    defer proj.deinit();

    var queries_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(queries_all);
    var gate_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_all);
    {
        var qg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qg);
        try mlx.check(mlx.mlx_reshape(&qg, proj.q_proj, &[_]c_int{ 1, b_c, h_count, hd * 2 }, 4, s));
        var svec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(svec);
        try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
        try mlx.check(mlx.mlx_vector_array_get(&queries_all, svec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&gate_all, svec, 1));
    }

    var k_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_all);
    try mlx.check(mlx.mlx_reshape(&k_all, proj.k_proj, &[_]c_int{ 1, b_c, kv_h, hd }, 4, s));

    var v_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_r);
    try mlx.check(mlx.mlx_reshape(&v_r, proj.v_proj, &[_]c_int{ 1, b_c, kv_h, hd }, 4, s));
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var v_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_t);
    try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, s)); // [1, kv_h, B, hd]

    const idx_w = mlx.getShape(proj.idx_qk_arr)[2];
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var ao_slots: [max_batched_decode_lanes]Array = @splat(.{ .ctx = null });
    defer for (ao_slots[0..b_cnt]) |ao| {
        if (ao.ctx != null) _ = mlx.mlx_array_free(ao);
    };

    var q_bat_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_bat_rope);
    var k_bat_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_bat_rope);
    if (hd == 256) {
        if (eps_arr_opt) |eps_a| {
            var ang_owned: Array = .{ .ctx = null };
            defer cmm.freeArr(&ang_owned);
            const ang_all: Array = if (ang_all_opt) |aa| aa else blk_ang: {
                var ang_slots: [max_batched_decode_lanes]Array = @splat(.{ .ctx = null });
                defer for (ang_slots[0..b_cnt]) |ang| {
                    if (ang.ctx != null) _ = mlx.mlx_array_free(ang);
                };
                for (0..b_cnt) |bi| {
                    ang_slots[bi] = try qk_norm_rope.ropeAngleRows(s, rope_dims, rope_base, none_freqs, offsets[bi], 1, allocator, 1.0, 1.0);
                }
                const ang_vec = mlx.mlx_vector_array_new_data(&ang_slots, b_cnt);
                defer _ = mlx.mlx_vector_array_free(ang_vec);
                ang_owned = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_concatenate_axis(&ang_owned, ang_vec, 0, s));
                break :blk_ang ang_owned;
            };
            if (try qk_norm_rope.fusedQkNormRope256(s, queries_all, k_all, .{ .ctx = null }, aw.q_norm, aw.k_norm, .{ .ctx = null }, ang_all, eps_a, h_count, kv_h, b_c, rope_dims)) |fq| {
                q_bat_rope = fq[0];
                k_bat_rope = fq[1];
            }
        }
    }

    const st3 = [_]c_int{ 1, 1, 1 };
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    const q_epi = if (proj.j_all.ctx != null) proj.j_all else proj.q_proj;
    const q_epi_stride = if (proj.j_all.ctx != null) proj.j_stride else h_count * 2 * hd;

    if (q_bat_rope.ctx != null and k_bat_rope.ctx != null and mlx.streamIsGpu(s) and tnx.nax()) {
        // Same exact-dense threshold as single-slot `qsaUpdateAndSelectWithStart` (`kv <= budget + ratio - 1`,
        // `indexer_budget` is in tokens), so batched lanes attend the identical token set as B=1 decode.
        const budget_tok: c_int = @intCast(c.indexer_budget);
        const dense_kv_limit: c_int = budget_tok + ratio - 1;
        // Largest per-lane selected-block count under that threshold: `(dense_kv_limit) / ratio` (= budget / ratio).
        const dense_kb_cap: c_int = @divTrunc(dense_kv_limit, ratio);
        const kv_views = try allocator.alloc(abi.KvView, b_cnt);
        defer allocator.free(kv_views);
        @memset(kv_views, .{});
        var kv_has_hist: [max_batched_decode_lanes]bool = @splat(false);
        defer for (0..b_cnt) |bi| {
            if (kv_has_hist[bi]) cache_ops.release(&kv_views[bi]);
        };
        const tr_lanes = try allocator.alloc(tnx.qsa.QsaTreeBatchLane, b_cnt);
        defer allocator.free(tr_lanes);
        var lane_is_sparse: [max_batched_decode_lanes]bool = @splat(false);
        var max_nb: c_int = 0;
        var n_sparse_lanes: usize = 0;
        var can_batch = true;
        const mixed_enabled = qsaMixedBatchEnabled();
        for (0..b_cnt) |bi| {
            const is_sp = offsets[bi] + 1 > dense_kv_limit;
            lane_is_sparse[bi] = is_sp;
            if (is_sp) n_sparse_lanes += 1;
        }
        const any_sparse = n_sparse_lanes > 0;
        const is_mixed = any_sparse and n_sparse_lanes < b_cnt;
        const raw_sparse_mode: u8 = if (any_sparse) batchSparseSdpaMode() else 0;
        const sparse_mode: u8 = if (is_mixed and mixed_enabled and raw_sparse_mode == 0) '4' else raw_sparse_mode;
        const batch_select = (sparse_mode == '2' or sparse_mode == '3' or sparse_mode == '4') and idx_w == 640 and c.indexer_n_heads == 4 and c.indexer_head_dim == 128 and
            (rope_dims == 64 or rope_dims == 0) and mlx.mlx_array_dtype(proj.idx_qk_arr) == .bfloat16;
        if (is_mixed and !mixed_enabled) {
            can_batch = false;
        } else if (is_mixed) {
            can_batch = (sparse_mode == '1' or batch_select) and idx_w == 640 and c.indexer_n_heads == 4 and c.indexer_head_dim == 128 and
                (rope_dims == 64 or rope_dims == 0) and mlx.mlx_array_dtype(proj.idx_qk_arr) == .bfloat16 and
                ratio == 4 and budget_tok == 2048 and h_count == 16 and kv_h == 2 and hd == 256;
        } else if (any_sparse) {
            can_batch = (sparse_mode == '1' or batch_select) and ratio == 4 and budget_tok == 2048 and h_count == 16 and kv_h == 2 and hd == 256;
        }
        for (0..b_cnt) |bi| {
            if (!can_batch) break;
            const off = offsets[bi];
            const hist_len: c_int = @intCast(cache_ops.len(caches[bi], layer));
            if (hist_len != off) {
                can_batch = false;
                break;
            }
            if (hist_len > 0) {
                const v_vw = cache_ops.view(caches[bi], layer, .{ .ctx = s.ctx }, &kv_views[bi]);
                if (!v_vw.isOk()) {
                    can_batch = false;
                    break;
                }
                kv_has_hist[bi] = true;
                if (mlx.mlx_array_dtype(.{ .ctx = kv_views[bi].k.ctx }) != .bfloat16 or
                    mlx.mlx_array_dtype(.{ .ctx = kv_views[bi].v.ctx }) != .bfloat16)
                {
                    can_batch = false;
                    break;
                }
            }
            // When `mixed_enabled` is ON, dense lanes set `kb = 0` so K34 attends contiguous 0..hist_len
            // directly without dereferencing `blocks` (coexisting with sparse lanes in one dispatch).
            const lane_kb: c_int = if (lane_is_sparse[bi])
                dense_kb_cap
            else if (mixed_enabled)
                0
            else
                @divTrunc(hist_len + 1, ratio);
            max_nb = @max(max_nb, lane_kb);
            tr_lanes[bi] = .{
                .row_off = @intCast(bi),
                .q_len = 1,
                .hist_k = if (kv_has_hist[bi]) .{ .ctx = kv_views[bi].k.ctx } else null,
                .hist_v = if (kv_has_hist[bi]) .{ .ctx = kv_views[bi].v.ctx } else null,
                .kv_cap = if (kv_has_hist[bi]) @intCast(kv_views[bi].capacity) else 0,
                .p0 = hist_len,
                .kb = lane_kb,
                .nb_blk_limit = 0,
                .tree_mode = false,
            };
        }
        const kb_stride: c_int = @max(@as(c_int, 1), max_nb);
        if (can_batch and kb_stride <= @min(dense_kb_cap, @as(c_int, 516))) {
            var blocks_all = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(blocks_all);
            if (any_sparse) {
                if (is_mixed) {
                    // Mixed dense (`kb == 0`) + sparse (`kb == 512`): update QSA history on sparse lanes
                    // and score/select ONLY sparse lanes into `[1, B, kb_stride]` via `qsaScoreAndSelectMixedBatch`.
                    const sc_lanes = try allocator.alloc(tnx.qsa.QsaScoreBatchLane, b_cnt);
                    defer allocator.free(sc_lanes);
                    const sel_lanes = try allocator.alloc(tnx.qsa.QsaSelectBatchLane, b_cnt);
                    defer allocator.free(sel_lanes);
                    var row_offs_m: [max_batched_decode_lanes]c_int = undefined;
                    var row_lens_m: [max_batched_decode_lanes]c_int = undefined;
                    var owned_pvs: [max_batched_decode_lanes]Array = @splat(.{ .ctx = null });
                    defer for (0..b_cnt) |bi| cmm.freeArr(&owned_pvs[bi]);

                    const direct_rows = batch_select and sparse_mode == '4';
                    for (0..b_cnt) |bi| {
                        row_offs_m[bi] = @intCast(bi);
                        row_lens_m[bi] = 1;
                        if (!lane_is_sparse[bi]) {
                            sc_lanes[bi] = undefined;
                            sel_lanes[bi] = undefined;
                            continue;
                        }
                        qsa_slots[bi].kv_preq.deinit();
                        const b_idx: c_int = @intCast(bi);
                        const off = offsets[bi];
                        const nb_i = @divTrunc(off + 1, ratio);
                        const pool_arr: Array = if (direct_rows) blk_dr: {
                            const slot = qsa_slots[bi];
                            try updateBatchRow(c, proj.idx_qk_arr, b_idx, aw, slot, off, s);
                            if (slot.pooledCount() != nb_i) return error.InvalidShape;
                            break :blk_dr if (slot.pooled_buf.ctx != null) slot.pooled_buf else slot.pooled;
                        } else blk_pv: {
                            var idx_sl = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(idx_sl);
                            try mlx.check(mlx.mlx_slice(&idx_sl, proj.idx_qk_arr, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, idx_w }, 3, &st3, 3, s));
                            try updateBatchHistory(c, idx_sl, aw, qsa_slots[bi], off, sparse_mode == '3', s);
                            owned_pvs[bi] = try qsa_slots[bi].pooledView(s);
                            break :blk_pv owned_pvs[bi];
                        };
                        sc_lanes[bi] = .{
                            .row_off = b_idx,
                            .n_q = 1,
                            .pooled_k = pool_arr,
                            .tail_opt = null,
                            .gather_ids = null,
                            .vis_flags = null,
                            .nb_hist = nb_i,
                            .n_extra = 0,
                            .n_htail = 0,
                            .abs_blk0 = nb_i * ratio,
                        };
                        sel_lanes[bi] = .{
                            .row_off = b_idx,
                            .n_q = 1,
                            .nb = nb_i,
                            .offset = off,
                        };
                    }
                    const pos_m = mlx.mlx_array_new_data(offsets.ptr, &[_]c_int{b_c}, 1, .int32);
                    defer _ = mlx.mlx_array_free(pos_m);
                    const q_idx_m = try tnx.qsa.qsaPrepIdxQ(proj.idx_qk_arr, aw.idx_q_norm, pos_m, b_c, rope_dims, c.rope_theta, c.rms_norm_eps, s);
                    defer _ = mlx.mlx_array_free(q_idx_m);
                    var k_raw_m = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(k_raw_m);
                    try mlx.check(mlx.mlx_slice(&k_raw_m, proj.idx_qk_arr, &[_]c_int{ 0, 0, 512 }, 3, &[_]c_int{ 1, b_c, 640 }, 3, &st3, 3, s));
                    const sel_mix = try qsaScoreAndSelectMixedBatch(
                        q_idx_m,
                        k_raw_m,
                        aw.idx_k_norm,
                        sc_lanes[0..b_cnt],
                        sel_lanes[0..b_cnt],
                        lane_is_sparse[0..b_cnt],
                        row_offs_m[0..b_cnt],
                        row_lens_m[0..b_cnt],
                        ratio,
                        dense_kb_cap,
                        rope_dims,
                        c.rope_theta,
                        c.rms_norm_eps,
                        b_c,
                        s,
                    );
                    defer _ = mlx.mlx_array_free(sel_mix);
                    try mlx.check(mlx.mlx_array_set(&blocks_all, sel_mix));
                } else {
                    // All-sparse: keep each lane's own sparse block order and concatenate only the selectors.
                    var rows: [max_batched_decode_lanes]Array = @splat(.{ .ctx = null });
                    const direct_rows = batch_select and sparse_mode == '4';
                    defer {
                        if (!direct_rows) for (&rows) |*row| cmm.freeArr(row);
                    }
                    for (0..b_cnt) |bi| {
                        qsa_slots[bi].kv_preq.deinit();
                        const b_idx: c_int = @intCast(bi);
                        const off = offsets[bi];

                        if (direct_rows) {
                            const slot = qsa_slots[bi];
                            try updateBatchRow(c, proj.idx_qk_arr, b_idx, aw, slot, off, s);
                            if (slot.pooledCount() != @divTrunc(off + 1, ratio)) return error.InvalidShape;
                            rows[bi] = if (slot.pooled_buf.ctx != null) slot.pooled_buf else slot.pooled;
                            continue;
                        }
                        var idx_sl = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(idx_sl);
                        try mlx.check(mlx.mlx_slice(&idx_sl, proj.idx_qk_arr, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, idx_w }, 3, &st3, 3, s));
                        if (batch_select) {
                            // Advance history exactly once. Defer scoring until every pool is ready.
                            try updateBatchHistory(c, idx_sl, aw, qsa_slots[bi], off, sparse_mode == '3', s);
                            rows[bi] = try qsa_slots[bi].pooledView(s);
                            continue;
                        }
                        const qsa_blocks = try qsaUpdateAndSelect(c, idx_sl, aw, qsa_slots[bi], off, 1, 1, s);
                        rows[bi] = qsa_blocks;
                        if (qsa_blocks.ctx == null or mlx.mlx_array_size(qsa_blocks) != @as(usize, @intCast(kb_stride))) return error.InvalidShape;
                    }
                    if (batch_select) {
                        const selected = try selectSparseBatch(proj.idx_qk_arr, aw.idx_q_norm, aw.idx_k_norm, rows[0..b_cnt], offsets, rope_dims, c.rope_theta, c.rms_norm_eps, s);
                        defer _ = mlx.mlx_array_free(selected);
                        try mlx.check(mlx.mlx_array_set(&blocks_all, selected));
                    } else {
                        const v = mlx.mlx_vector_array_new_data(&rows, b_cnt);
                        defer _ = mlx.mlx_vector_array_free(v);
                        try mlx.check(mlx.mlx_concatenate_axis(&blocks_all, v, 1, s));
                    }
                }
            } else if (mixed_enabled) {
                const dummy_blk = try zeroArr(&[_]c_int{ 1, b_c, 1 }, .int32, s);
                defer _ = mlx.mlx_array_free(dummy_blk);
                try mlx.check(mlx.mlx_array_set(&blocks_all, dummy_blk));
            } else {
                var seq_buf: [516]i32 = undefined;
                for (0..@intCast(kb_stride)) |sbi| seq_buf[sbi] = @intCast(sbi);
                const row_arr = mlx.mlx_array_new_data(&seq_buf, &[_]c_int{ 1, 1, kb_stride }, 3, .int32);
                defer _ = mlx.mlx_array_free(row_arr);
                try mlx.check(mlx.mlx_broadcast_to(&blocks_all, row_arr, &[_]c_int{ 1, b_c, kb_stride }, 3, s));
            }

            const attn_all = try qsaGatherSdpaTreeBatchChunked(q_bat_rope, k_bat_rope, v_t, blocks_all, null, tr_lanes[0..b_cnt], ratio, attn_scale, s);
            defer _ = mlx.mlx_array_free(attn_all);

            for (0..b_cnt) |bi| {
                if (kv_has_hist[bi]) {
                    cache_ops.release(&kv_views[bi]);
                    kv_has_hist[bi] = false;
                }
            }
            for (0..b_cnt) |bi| {
                const b_idx: c_int = @intCast(bi);
                if (!lane_is_sparse[bi]) {
                    qsa_slots[bi].kv_preq.deinit();
                    const off = offsets[bi];

                    var idx_sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(idx_sl);
                    try mlx.check(mlx.mlx_slice(&idx_sl, proj.idx_qk_arr, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, idx_w }, 3, &st3, 3, s));
                    const qsa_blocks = try qsaUpdateAndSelect(c, idx_sl, aw, qsa_slots[bi], off, 1, 1, s);
                    if (qsa_blocks.ctx != null) _ = mlx.mlx_array_free(qsa_blocks);
                }

                var k_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k_sl);
                try mlx.check(mlx.mlx_slice(&k_sl, k_bat_rope, &[_]c_int{ 0, 0, b_idx, 0 }, 4, &[_]c_int{ 1, kv_h, b_idx + 1, hd }, 4, &st4, 4, s));

                var v_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(v_sl);
                try mlx.check(mlx.mlx_slice(&v_sl, v_t, &[_]c_int{ 0, 0, b_idx, 0 }, 4, &[_]c_int{ 1, kv_h, b_idx + 1, hd }, 4, &st4, 4, s));

                var kv_app: abi.KvView = .{};
                const v_app = cache_ops.append(caches[bi], layer, .{ .ctx = k_sl.ctx }, .{ .ctx = v_sl.ctx }, 0, .{ .ctx = s.ctx }, &kv_app);
                if (!v_app.isOk()) return error.CacheAppendFailed;
                cache_ops.release(&kv_app);
            }
            if (is_mixed) {
                if (!g_attn_bat_mixed_logged.swap(true, .monotonic)) log.info("[qwen4_hint8] batched mixed dense+sparse SDPA B={d} sparse={d} dense={d} mode={c}\n", .{ b_cnt, n_sparse_lanes, b_cnt - n_sparse_lanes, sparse_mode });
            } else if (any_sparse) {
                if (!g_attn_bat_sparse_logged.swap(true, .monotonic)) log.info("[qwen4_hint8] batched sparse SDPA B={d} kb={d} batch_select={} mode={c}\n", .{ b_cnt, kb_stride, batch_select, sparse_mode });
            } else if (!g_attn_bat_dense_logged.swap(true, .monotonic)) {
                log.info("[qwen4_hint8] engaged batched dense SDPA in attn.forwardBatchedDecode (B={d}, max_nb={d})\n", .{ b_cnt, max_nb });
            }
            return finishAttnOutStrided(aw, attn_all, proj.q_proj, q_epi, q_epi_stride, gate_all, h_count, hd, 1, b_c, s);
        }
    }

    for (0..b_cnt) |bi| {
        qsa_slots[bi].kv_preq.deinit();
        const b_idx: c_int = @intCast(bi);
        const off = offsets[bi];
        const kv: c_int = off + 1;

        var idx_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(idx_sl);
        try mlx.check(mlx.mlx_slice(&idx_sl, proj.idx_qk_arr, &[_]c_int{ 0, b_idx, 0 }, 3, &[_]c_int{ 1, b_idx + 1, idx_w }, 3, &st3, 3, s));
        const qsa_blocks = try qsaUpdateAndSelect(c, idx_sl, aw, qsa_slots[bi], off, 1, 1, s);
        defer if (qsa_blocks.ctx != null) {
            _ = mlx.mlx_array_free(qsa_blocks);
        };

        var v_sl = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_sl);
        try mlx.check(mlx.mlx_slice(&v_sl, v_t, &[_]c_int{ 0, 0, b_idx, 0 }, 4, &[_]c_int{ 1, kv_h, b_idx + 1, hd }, 4, &st4, 4, s));

        var q_rope: Array = .{ .ctx = null };
        defer cmm.freeArr(&q_rope);
        var k_rope: Array = .{ .ctx = null };
        defer cmm.freeArr(&k_rope);

        if (q_bat_rope.ctx != null) {
            q_rope = mlx.mlx_array_new();
            k_rope = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&q_rope, q_bat_rope, &[_]c_int{ 0, 0, b_idx, 0 }, 4, &[_]c_int{ 1, h_count, b_idx + 1, hd }, 4, &st4, 4, s));
            try mlx.check(mlx.mlx_slice(&k_rope, k_bat_rope, &[_]c_int{ 0, 0, b_idx, 0 }, 4, &[_]c_int{ 1, kv_h, b_idx + 1, hd }, 4, &st4, 4, s));
        } else {
            var q_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl);
            try mlx.check(mlx.mlx_slice(&q_sl, queries_all, &[_]c_int{ 0, b_idx, 0, 0 }, 4, &[_]c_int{ 1, b_idx + 1, h_count, hd }, 4, &st4, 4, s));
            var k_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_sl);
            try mlx.check(mlx.mlx_slice(&k_sl, k_all, &[_]c_int{ 0, b_idx, 0, 0 }, 4, &[_]c_int{ 1, b_idx + 1, kv_h, hd }, 4, &st4, 4, s));
            const q_normed = try cmm.rmsNorm(q_sl, aw.q_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(q_normed);
            const k_normed = try cmm.rmsNorm(k_sl, aw.k_norm, c.rms_norm_eps, s);
            defer _ = mlx.mlx_array_free(k_normed);
            var qt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qt);
            var kt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(kt);
            try mlx.check(mlx.mlx_transpose_axes(&qt, q_normed, &perm, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&kt, k_normed, &perm, 4, s));
            q_rope = mlx.mlx_array_new();
            k_rope = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_rope(&q_rope, qt, rope_dims, false, rope_base, 1.0, off, none_freqs, s));
            try mlx.check(mlx.mlx_fast_rope(&k_rope, kt, rope_dims, false, rope_base, 1.0, off, none_freqs, s));
        }

        var kv_view: abi.KvView = .{};
        const v_app = cache_ops.append(caches[bi], layer, .{ .ctx = k_rope.ctx }, .{ .ctx = v_sl.ctx }, 0, .{ .ctx = s.ctx }, &kv_view);
        if (!v_app.isOk()) return error.CacheAppendFailed;
        defer cache_ops.release(&kv_view);

        const full_k = Array{ .ctx = kv_view.k.ctx };
        const full_v = Array{ .ctx = kv_view.v.ctx };
        if (qsa_blocks.ctx != null) {
            ao_slots[bi] = try tnx.qsa.qsaGatherSdpaDecode(q_rope, full_k, full_v, qsa_blocks, kv, ratio, attn_scale, s);
        } else {
            ao_slots[bi] = mlx.mlx_array_new();
            errdefer {
                _ = mlx.mlx_array_free(ao_slots[bi]);
                ao_slots[bi] = .{ .ctx = null };
            }
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&ao_slots[bi], q_rope, full_k, full_v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
        }
    }

    const avec = mlx.mlx_vector_array_new_data(&ao_slots, b_cnt);
    defer _ = mlx.mlx_vector_array_free(avec);
    var attn_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_all);
    try mlx.check(mlx.mlx_concatenate_axis(&attn_all, avec, 2, s)); // [1, H, B, D]
    return finishAttnOutStrided(aw, attn_all, proj.q_proj, q_epi, q_epi_stride, gate_all, h_count, hd, 1, b_c, s);
}

pub fn forwardWithRot(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    s: Stream,
) !Array {
    return forwardWithPreQuant(c, aw, qsa, x, x_rot_opt, null, null, cache_ops, cache, layer, offset, batch, seq_len, angles_opt, eps_arr_opt, s);
}

/// Materialize BF16 `q_rope [B, H, S, D]` from `q_proj` (split -> q_norm RMSNorm -> transpose -> RoPE at `offset`),
/// mirroring the unfused path in `forwardWithPreQuant`. Used only when the prequantized-Q path (`attnPrefillQkvPrepQuant`)
/// skipped BF16 `q_rope` and a downstream INT8 prequant entry refused, so fallbacks never receive a null array.
fn materializeQRope(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    q_proj: Array,
    batch: c_int,
    seq_len: c_int,
    h_count: c_int,
    hd: c_int,
    rope_dims: c_int,
    offset: c_int,
    s: Stream,
) !Array {
    var queries = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(queries);
    {
        var qg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qg);
        try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, s));
        var svec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(svec);
        try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
        try mlx.check(mlx.mlx_vector_array_get(&queries, svec, 0));
    }
    const q_normed = try cmm.rmsNorm(queries, aw.q_norm, c.rms_norm_eps, s);
    defer _ = mlx.mlx_array_free(q_normed);
    const perm = [_]c_int{ 0, 2, 1, 3 };
    var q_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_t);
    try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, s));
    const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
    const none_freqs = mlx.mlx_array{ .ctx = null };
    var q_r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_r);
    try mlx.check(mlx.mlx_fast_rope(&q_r, q_t, rope_dims, false, rope_base, 1.0, offset, none_freqs, s));
    return q_r;
}

fn slicePrequantQ(q_q: Array, q_s: Array, h_count: c_int, seq_len: c_int, hd: c_int, beg: c_int, end: c_int, s: Stream) !struct { q: Array, s: Array } {
    const sub_len = end - beg;
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    const st2 = [_]c_int{ 1, 1 };
    var q_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_sl);
    try mlx.check(mlx.mlx_slice(&q_sl, q_q, &[_]c_int{ 0, 0, beg, 0 }, 4, &[_]c_int{ 1, h_count, end, hd }, 4, &st4, 4, s));
    var q_c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q_c);
    try mlx.check(mlx.mlx_contiguous(&q_c, q_sl, false, s));

    var s_2d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_2d);
    try mlx.check(mlx.mlx_reshape(&s_2d, q_s, &[_]c_int{ h_count, seq_len }, 2, s));
    var s_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_sl);
    try mlx.check(mlx.mlx_slice(&s_sl, s_2d, &[_]c_int{ 0, beg }, 2, &[_]c_int{ h_count, end }, 2, &st2, 2, s));
    var s_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s_c);
    try mlx.check(mlx.mlx_contiguous(&s_c, s_sl, false, s));
    var s_1d = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(s_1d);
    try mlx.check(mlx.mlx_reshape(&s_1d, s_c, &[_]c_int{h_count * sub_len}, 1, s));
    return .{ .q = q_c, .s = s_1d };
}

fn forwardCoreFromProjSlice(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    q_proj: Array,
    k_proj: Array,
    v_proj: Array,
    idx_qk_arr: Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    gate_out: ?*Array,
    kv_pool_target: ?PrefillKvPoolTarget,
    s: Stream,
) !Array {
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);
    const rope_dims: c_int = @intCast(c.rotaryDims());
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.query_pre_attn_scalar)));
    const is_prefill = seq_len > 1;
    const ratio: c_int = @intCast(c.indexer_compress_ratio);
    const budget: c_int = @intCast(c.indexer_budget);
    const prefix_len: c_int = budget + ratio;
    const kv: c_int = offset + seq_len;
    if (kv_pool_target != null and batch != 1) return error.InvalidBatchSize;

    const dense_prefix = qsaDensePrefixEnabled() and batch == 1 and offset == 0 and hd == 256 and
        kv_h > 0 and @rem(h_count, kv_h) == 0 and @divExact(h_count, kv_h) == 8 and
        prefix_len >= 2 and seq_len > prefix_len and mlx.streamIsGpu(s) and tnx.nax() and
        (mlx.mlx_array_dtype(q_proj) == .bfloat16 or mlx.mlx_array_dtype(q_proj) == .float16);

    const qsa_blocks = try qsaUpdateAndSelectWithStart(c, idx_qk_arr, aw, qsa, offset, batch, seq_len, if (dense_prefix) prefix_len else 0, s);
    defer if (qsa_blocks.ctx != null) {
        _ = mlx.mlx_array_free(qsa_blocks);
    };
    if (qsaDiagEnabled() and qsa_blocks.ctx != null and batch == 1 and seq_len >= 4096 and g_qsa_diag_count.load(.monotonic) < 3) {
        if (g_qsa_diag_count.fetchAdd(1, .monotonic) < 3) {
            try logQsaDiag(qsa_blocks, layer, seq_len, s);
        }
    }

    var gate: Array = .{ .ctx = null };
    defer cmm.freeArr(&gate);
    var v_t: Array = .{ .ctx = null };
    defer cmm.freeArr(&v_t);
    var q_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_rope);
    var k_rope: Array = .{ .ctx = null };
    defer cmm.freeArr(&k_rope);

    var q_q: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_q);
    var q_s: Array = .{ .ctx = null };
    defer cmm.freeArr(&q_s);
    var prequant_q = false;

    const sparse_len: c_int = if (dense_prefix) (seq_len - prefix_len) else seq_len;
    var fused_prefill_qkv = false;
    if (batch == 1 and hd == 256 and seq_len > 32 and mlx.streamIsGpu(s)) {
        const use_qsa_i8_preq = qsa_blocks.ctx != null and qsaPrefillI8Enabled() and
            sparse_len >= 32 and tnx.nax() and
            ratio == 4 and kv_h > 0 and @rem(h_count, kv_h) == 0 and
            @divExact(h_count, kv_h) <= 16 and mlx.mlx_array_dtype(q_proj) == .bfloat16 and
            mlx.mlx_array_dtype(k_proj) == .bfloat16 and mlx.mlx_array_dtype(v_proj) == .bfloat16;
        const proj_dt = mlx.mlx_array_dtype(q_proj);
        const k27_min_seq: c_int = 4096;
        const use_dense_i8_preq = qsa_blocks.ctx == null and seq_len >= k27_min_seq and offset >= 0 and
            tnx.nax() and (proj_dt == .bfloat16 or proj_dt == .float16) and
            mlx.mlx_array_dtype(k_proj) == proj_dt and mlx.mlx_array_dtype(v_proj) == proj_dt and
            kv_h > 0 and @rem(h_count, kv_h) == 0 and @divExact(h_count, kv_h) == 8 and
            attnDenseInt8Gqa8Enabled();
        if (attnPrefillFusedQkEnabled() and attnK26QuantEnabled() and (use_qsa_i8_preq or use_dense_i8_preq)) {
            if (try tnx.qsa.attnPrefillQkvPrepQuant(q_proj, k_proj, v_proj, aw.q_norm, aw.k_norm, h_count, kv_h, seq_len, offset, rope_dims, c.rope_theta, c.rms_norm_eps, s)) |prep_q| {
                q_q = prep_q.q_q;
                q_s = prep_q.q_s;
                k_rope = prep_q.k_rope;
                v_t = prep_q.v_t;
                prequant_q = true;
                fused_prefill_qkv = true;
            }
        }
        if (!fused_prefill_qkv and attnPrefillFusedQkEnabled()) {
            if (try tnx.qsa.attnPrefillQkvPrep(q_proj, k_proj, v_proj, aw.q_norm, aw.k_norm, h_count, kv_h, seq_len, offset, rope_dims, c.rope_theta, c.rms_norm_eps, s)) |prep| {
                q_rope = prep.q_rope;
                k_rope = prep.k_rope;
                v_t = prep.v_t;
                fused_prefill_qkv = true;
            }
        }
    }

    if (!fused_prefill_qkv) {
        // Split q_proj [B, S, H, 2*D] along last axis into queries + output gate.
        var queries = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(queries);
        {
            var qg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qg);
            try mlx.check(mlx.mlx_reshape(&qg, q_proj, &[_]c_int{ batch, seq_len, h_count, hd * 2 }, 4, s));
            var svec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(svec);
            try mlx.check(mlx.mlx_split(&svec, qg, 2, -1, s));
            gate = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&queries, svec, 0));
            try mlx.check(mlx.mlx_vector_array_get(&gate, svec, 1));
        }

        var k_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_r);
        var v_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_r);
        try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));
        try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &[_]c_int{ batch, seq_len, kv_h, hd }, 4, s));

        const perm = [_]c_int{ 0, 2, 1, 3 };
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

            const rope_base = mlx.mlx_optional_float{ .value = c.rope_theta, .has_value = true };
            const none_freqs = mlx.mlx_array{ .ctx = null };
            q_rope = mlx.mlx_array_new();
            k_rope = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_rope(&q_rope, q_t, rope_dims, false, rope_base, 1.0, offset, none_freqs, s));
            try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, offset, none_freqs, s));
        }
    }

    var kv_view: abi.KvView = .{};
    var has_kv_view = false;
    defer if (has_kv_view) cache_ops.release(&kv_view);
    var pool_full_k: Array = .{ .ctx = null };
    defer cmm.freeArr(&pool_full_k);
    var pool_full_v: Array = .{ .ctx = null };
    defer cmm.freeArr(&pool_full_v);

    var full_k: Array = .{ .ctx = null };
    var full_v: Array = .{ .ctx = null };
    if (kv_pool_target) |pt| {
        if (offset == 0) {
            full_k = k_rope;
            full_v = v_t;
        } else {
            // Prior pool history `[0..offset)` is materialized by `pool.syncDeps()` before this forward.
            const r_i: c_int = @intCast(pt.row);
            const st5_p = [_]c_int{ 1, 1, 1, 1, 1 };
            var hk_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hk_sl);
            try mlx.check(mlx.mlx_slice(&hk_sl, pt.pool.kv_pool[pt.qi], &[_]c_int{ r_i, 0, 0, 0, 0 }, 5, &[_]c_int{ r_i + 1, 1, kv_h, offset, hd }, 5, &st5_p, 5, s));
            var hk_4d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hk_4d);
            try mlx.check(mlx.mlx_reshape(&hk_4d, hk_sl, &[_]c_int{ 1, kv_h, offset, hd }, 4, s));

            var hv_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hv_sl);
            try mlx.check(mlx.mlx_slice(&hv_sl, pt.pool.kv_pool[pt.qi], &[_]c_int{ r_i, 1, 0, 0, 0 }, 5, &[_]c_int{ r_i + 1, 2, kv_h, offset, hd }, 5, &st5_p, 5, s));
            var hv_4d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(hv_4d);
            try mlx.check(mlx.mlx_reshape(&hv_4d, hv_sl, &[_]c_int{ 1, kv_h, offset, hd }, 4, s));

            const k_pair = [_]Array{ hk_4d, k_rope };
            const kv_vec = mlx.mlx_vector_array_new_data(&k_pair, 2);
            defer _ = mlx.mlx_vector_array_free(kv_vec);
            pool_full_k = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&pool_full_k, kv_vec, 2, s));

            const v_pair = [_]Array{ hv_4d, v_t };
            const vv_vec = mlx.mlx_vector_array_new_data(&v_pair, 2);
            defer _ = mlx.mlx_vector_array_free(vv_vec);
            pool_full_v = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&pool_full_v, vv_vec, 2, s));

            full_k = pool_full_k;
            full_v = pool_full_v;
        }
    } else {
        const v_app = cache_ops.append(cache, layer, .{ .ctx = k_rope.ctx }, .{ .ctx = v_t.ctx }, 0, .{ .ctx = s.ctx }, &kv_view);
        if (!v_app.isOk()) return error.CacheAppendFailed;
        has_kv_view = true;
        full_k = Array{ .ctx = kv_view.k.ctx };
        full_v = Array{ .ctx = kv_view.v.ctx };
    }

    var attn_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&attn_out);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    if (qsa_blocks.ctx != null) {
        if (dense_prefix) {
            const st4 = [_]c_int{ 1, 1, 1, 1 };
            var k_pre = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_pre);
            var v_pre = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_pre);
            try mlx.check(mlx.mlx_slice(&k_pre, full_k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, prefix_len, hd }, 4, &st4, 4, s));
            try mlx.check(mlx.mlx_slice(&v_pre, full_v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, kv_h, prefix_len, hd }, 4, &st4, 4, s));

            var dense_out: Array = .{ .ctx = null };
            defer cmm.freeArr(&dense_out);
            var sparse_out: Array = .{ .ctx = null };
            defer cmm.freeArr(&sparse_out);

            if (prequant_q) {
                const pre_pq = try slicePrequantQ(q_q, q_s, h_count, seq_len, hd, 0, prefix_len, s);
                defer {
                    _ = mlx.mlx_array_free(pre_pq.q);
                    _ = mlx.mlx_array_free(pre_pq.s);
                }
                dense_out = (try tnx.qsa.denseCausalSdpaPrefillI8Prequant(pre_pq.q, pre_pq.s, k_pre, v_pre, 0, attn_scale, s)) orelse return error.MetalKernelBadOutputCount;

                const sp_pq = try slicePrequantQ(q_q, q_s, h_count, seq_len, hd, prefix_len, seq_len, s);
                defer {
                    _ = mlx.mlx_array_free(sp_pq.q);
                    _ = mlx.mlx_array_free(sp_pq.s);
                }
                sparse_out = try tnx.qsa.qsaGatherSdpaPrefillI8PrequantCached(sp_pq.q, sp_pq.s, full_k, full_v, qsa_blocks, prefix_len, ratio, attn_scale, &qsa.kv_preq, s);
            } else {
                var q_pre = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_pre);
                try mlx.check(mlx.mlx_slice(&q_pre, q_rope, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, h_count, prefix_len, hd }, 4, &st4, 4, s));
                if (try tnx.qsa.denseCausalSdpaPrefillI8(q_pre, k_pre, v_pre, 0, attn_scale, s)) |d_i8| {
                    dense_out = d_i8;
                } else {
                    dense_out = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&dense_out, q_pre, k_pre, v_pre, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpa.sdpaForceFused(q_pre, k_pre), s));
                }

                var q_sp = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sp);
                try mlx.check(mlx.mlx_slice(&q_sp, q_rope, &[_]c_int{ 0, 0, prefix_len, 0 }, 4, &[_]c_int{ 1, h_count, seq_len, hd }, 4, &st4, 4, s));
                if (sparse_len <= 8) {
                    qsa.kv_preq.deinit();
                    sparse_out = try tnx.qsa.qsaGatherSdpaDecode(q_sp, full_k, full_v, qsa_blocks, kv, ratio, attn_scale, s);
                } else if (sparse_len >= 32 and qsaPrefillI8Enabled()) {
                    sparse_out = try tnx.qsa.qsaGatherSdpaPrefillI8Cached(q_sp, full_k, full_v, qsa_blocks, prefix_len, ratio, attn_scale, &qsa.kv_preq, s);
                } else {
                    qsa.kv_preq.deinit();
                    sparse_out = try tnx.qsa.qsaGatherSdpaPrefill(q_sp, full_k, full_v, qsa_blocks, prefix_len, ratio, attn_scale, s);
                }
            }

            const cat_parts = [_]Array{ dense_out, sparse_out };
            const cvec = mlx.mlx_vector_array_new_data(&cat_parts, 2);
            defer _ = mlx.mlx_vector_array_free(cvec);
            attn_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&attn_out, cvec, 2, s));
        } else if (seq_len <= 8) {
            qsa.kv_preq.deinit();
            if (q_rope.ctx == null) q_rope = try materializeQRope(c, aw, q_proj, batch, seq_len, h_count, hd, rope_dims, offset, s);
            attn_out = try tnx.qsa.qsaGatherSdpaDecode(q_rope, full_k, full_v, qsa_blocks, kv, ratio, attn_scale, s);
        } else if (seq_len >= 32 and qsaPrefillI8Enabled()) {
            attn_out = if (prequant_q)
                try tnx.qsa.qsaGatherSdpaPrefillI8PrequantCached(q_q, q_s, full_k, full_v, qsa_blocks, offset, ratio, attn_scale, &qsa.kv_preq, s)
            else
                try tnx.qsa.qsaGatherSdpaPrefillI8Cached(q_rope, full_k, full_v, qsa_blocks, offset, ratio, attn_scale, &qsa.kv_preq, s);
        } else {
            qsa.kv_preq.deinit();
            if (q_rope.ctx == null) q_rope = try materializeQRope(c, aw, q_proj, batch, seq_len, h_count, hd, rope_dims, offset, s);
            attn_out = try tnx.qsa.qsaGatherSdpaPrefill(q_rope, full_k, full_v, qsa_blocks, offset, ratio, attn_scale, s);
        }
    } else if (is_prefill) {
        qsa.kv_preq.deinit();
        if (seq_len >= 64) {
            const k27_min_seq: c_int = 4096;
            const dense_i8_opt = if (seq_len >= k27_min_seq and batch == 1 and hd == 256 and kv_h > 0 and @rem(h_count, kv_h) == 0 and @divExact(h_count, kv_h) == 8 and attnDenseInt8Gqa8Enabled())
                (if (prequant_q)
                    try tnx.qsa.denseCausalSdpaPrefillI8Prequant(q_q, q_s, full_k, full_v, offset, attn_scale, s)
                else
                    try tnx.qsa.denseCausalSdpaPrefillI8(q_rope, full_k, full_v, offset, attn_scale, s))
            else
                null;
            if (dense_i8_opt == null and q_rope.ctx == null) {
                // Prequant path never materialized BF16 `q_rope`; the K27 prequant entry refused (e.g. KV view
                // dtype/shape), so build `q_rope` for the generic fallbacks instead of passing a null array.
                q_rope = try materializeQRope(c, aw, q_proj, batch, seq_len, h_count, hd, rope_dims, offset, s);
            }
            if (dense_i8_opt) |dense_i8| {
                attn_out = dense_i8;
            } else if (try kit.blocks.attention.nax_attention.attention256Int8(s, q_rope, full_k, full_v, attn_scale)) |nax_i8| {
                attn_out = nax_i8;
            } else if (try attn256.fusedSdpa256Prefill(s, q_rope, full_k, full_v, attn_scale, 0)) |fused| {
                attn_out = fused;
            } else if (try sdpa.splitCausalSdpa(s, q_rope, full_k, full_v, attn_scale)) |split_out| {
                attn_out = split_out;
            } else {
                attn_out = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpa.sdpaForceFused(q_rope, full_k), s));
            }
        } else if (try attn256.fusedSdpa256Prefill(s, q_rope, full_k, full_v, attn_scale, 0)) |fused| {
            attn_out = fused;
        } else if (try sdpa.splitCausalSdpa(s, q_rope, full_k, full_v, attn_scale)) |split_out| {
            attn_out = split_out;
        } else {
            attn_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "causal", none_mask, .{ .ctx = null }, sdpa.sdpaForceFused(q_rope, full_k), s));
        }
    } else {
        // Single-token dense decode: drop any multi-chunk prefill KV INT8 cache (matches sparse decode).
        qsa.kv_preq.deinit();
        attn_out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, full_k, full_v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
    }

    if (kv_pool_target) |pt| {
        try pt.pool.writePrefillLayerWithBatchDeps(c, aw, pt.qi, pt.row, offset, seq_len, k_rope, v_t, qsa, pt.batch_deps, s);
    }

    if (gate_out) |gout| {
        gout.* = gate;
        gate = .{ .ctx = null };
    }
    const res = attn_out;
    attn_out = .{ .ctx = null };
    return res;
}

/// Per-slot full-attention + QSA core from batched pre-projected Q/K/V/idx tensors `[1, total_tokens, ...]`.
/// Slices `[start .. start + seq_len]`, updates the slot's QSA indexer + KV cache (or `TrunkGroupKvPool` when
/// `kv_pool_target` is set), runs SDPA, and returns `[1, h_count, seq_len, hd]` for batched concat + `finishAttnOutStrided`.
pub fn forwardCoreFromPreProjPooled(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    q_proj_all: Array,
    k_proj_all: Array,
    v_proj_all: Array,
    idx_qk_all: Array,
    start: c_int,
    seq_len: c_int,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    kv_pool_target: ?PrefillKvPoolTarget,
    s: Stream,
) !Array {
    const q_sh = mlx.getShape(q_proj_all);
    const k_sh = mlx.getShape(k_proj_all);
    const v_sh = mlx.getShape(v_proj_all);
    const i_sh = mlx.getShape(idx_qk_all);
    const st3 = [_]c_int{ 1, 1, 1 };

    var q_sl = mlx.mlx_array_new();
    defer cmm.freeArr(&q_sl);
    var k_sl = mlx.mlx_array_new();
    defer cmm.freeArr(&k_sl);
    var v_sl = mlx.mlx_array_new();
    defer cmm.freeArr(&v_sl);
    var i_sl = mlx.mlx_array_new();
    defer cmm.freeArr(&i_sl);

    try mlx.check(mlx.mlx_slice(&q_sl, q_proj_all, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ 1, start + seq_len, q_sh[2] }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&k_sl, k_proj_all, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ 1, start + seq_len, k_sh[2] }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&v_sl, v_proj_all, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ 1, start + seq_len, v_sh[2] }, 3, &st3, 3, s));
    try mlx.check(mlx.mlx_slice(&i_sl, idx_qk_all, &[_]c_int{ 0, start, 0 }, 3, &[_]c_int{ 1, start + seq_len, i_sh[2] }, 3, &st3, 3, s));

    return forwardCoreFromProjSlice(c, aw, qsa, q_sl, k_sl, v_sl, i_sl, cache_ops, cache, layer, offset, 1, seq_len, angles_opt, eps_arr_opt, null, kv_pool_target, s);
}

pub fn forwardCoreFromPreProj(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    q_proj_all: Array,
    k_proj_all: Array,
    v_proj_all: Array,
    idx_qk_all: Array,
    start: c_int,
    seq_len: c_int,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    s: Stream,
) !Array {
    return forwardCoreFromPreProjPooled(c, aw, qsa, q_proj_all, k_proj_all, v_proj_all, idx_qk_all, start, seq_len, cache_ops, cache, layer, offset, angles_opt, eps_arr_opt, null, s);
}

pub fn forwardWithPreQuantPooled(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    kv_pool_target: ?PrefillKvPoolTarget,
    s: Stream,
) !Array {
    const h_count: c_int = @intCast(c.num_attention_heads);
    const kv_h: c_int = @intCast(c.num_key_value_heads);
    const hd: c_int = @intCast(c.head_dim);

    var proj = try projectAttnInputs(c, aw, x, x_rot_opt, x_q_opt, x_s_opt, batch, seq_len, h_count, kv_h, hd, s);
    defer proj.deinit();

    var gate: Array = .{ .ctx = null };
    defer cmm.freeArr(&gate);
    const attn_out = try forwardCoreFromProjSlice(
        c,
        aw,
        qsa,
        proj.q_proj,
        proj.k_proj,
        proj.v_proj,
        proj.idx_qk_arr,
        cache_ops,
        cache,
        layer,
        offset,
        batch,
        seq_len,
        angles_opt,
        eps_arr_opt,
        &gate,
        kv_pool_target,
        s,
    );
    defer _ = mlx.mlx_array_free(attn_out);

    const q_epi = if (proj.j_all.ctx != null) proj.j_all else proj.q_proj;
    const q_epi_stride = if (proj.j_all.ctx != null) proj.j_stride else h_count * 2 * hd;
    return finishAttnOutStrided(aw, attn_out, proj.q_proj, q_epi, q_epi_stride, gate, h_count, hd, batch, seq_len, s);
}

pub fn forwardWithPreQuant(
    c: *const cfg_mod.Config,
    aw: *const FullAttnWeights,
    qsa: *QsaSlotLayer,
    x: Array,
    x_rot_opt: ?Array,
    x_q_opt: ?Array,
    x_s_opt: ?Array,
    cache_ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    angles_opt: ?Array,
    eps_arr_opt: ?Array,
    s: Stream,
) !Array {
    return forwardWithPreQuantPooled(c, aw, qsa, x, x_rot_opt, x_q_opt, x_s_opt, cache_ops, cache, layer, offset, batch, seq_len, angles_opt, eps_arr_opt, null, s);
}

// ── Wave 14B Persistent Trunk GroupKvPool + GroupQsaPool (`MLX_SERVE_QWEN4_GROUP_KV_POOL=1`) ──

const TRUNK_KV_POOL_IMPORT_ROW_SOURCE: [*:0]const u8 =
    \\// @qs_write_inputs: kv_pool
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int kh = int(threadgroup_position_in_grid.y);
    \\const int t = int(threadgroup_position_in_grid.z);
    \\const int dst_row = meta[0];
    \\const int src_len = meta[1];
    \\const int src_cap = meta[2];
    \\const int kv_cap = meta[3];
    \\const int dst_off = meta[4];
    \\if (d >= 256 || t >= src_len || (dst_off + t) >= kv_cap) return;
    \\const int kv_idx = kh / HKV;
    \\const int h = kh - kv_idx * HKV;
    \\const size_t src_off = (size_t(h) * size_t(src_cap) + size_t(t)) * 256ul + size_t(d);
    \\const size_t dst_idx = ((((size_t(dst_row) * 2ul + size_t(kv_idx)) * size_t(HKV) + size_t(h)) * size_t(kv_cap) + size_t(dst_off + t)) * 256ul) + size_t(d);
    \\((device T*)kv_pool)[dst_idx] = (kv_idx == 0) ? src_k[src_off] : src_v[src_off];
    \\if (t == 0 && kh == 0 && d == 0) {
    \\  sync_out[0] = dep[0] + 1;
    \\}
;

const TRUNK_QSA_POOL_IMPORT_ROW_SOURCE: [*:0]const u8 =
    \\// @qs_write_inputs: dst_pool
    \\const int d = int(thread_position_in_threadgroup.x);
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int dst_row = meta[0];
    \\const int src_len = meta[1];
    \\const int dst_cap = meta[2];
    \\const int dst_off = meta[3];
    \\if (d >= 128 || t >= src_len || (dst_off + t) >= dst_cap) return;
    \\const size_t src_off = size_t(t) * 128ul + size_t(d);
    \\const size_t dst_idx = (size_t(dst_row) * size_t(dst_cap) + size_t(dst_off + t)) * 128ul + size_t(d);
    \\((device T*)dst_pool)[dst_idx] = src[src_off];
    \\if (t == 0 && d == 0) {
    \\  sync_out[0] = dep[0] + 1;
    \\}
;

const TRUNK_QSA_BARRIER_KNORM_SOURCE: [*:0]const u8 =
    \\const uint d = thread_position_in_grid.x;
    \\const int dep_tok = dep_in[0];
    \\(void)dep_tok;
    \\if (d < 128u) {
    \\  knorm_out[d] = knorm_in[d];
    \\}
;

const TRUNK_QSA_BARRIER_TAIL_SOURCE: [*:0]const u8 =
    \\const uint d = thread_position_in_grid.x;
    \\const uint t = thread_position_in_grid.y;
    \\const uint r = thread_position_in_grid.z;
    \\const int dep_tok = dep_in[0];
    \\(void)dep_tok;
    \\if (d >= 128u || t >= 3u || r >= uint(CAP)) return;
    \\const size_t idx = (size_t(r) * 3ul + size_t(t)) * 128ul + size_t(d);
    \\raw_tail_out[idx] = raw_tail_in[idx];
    \\if (r == 0u && t == 0u) {
    \\  knorm_out[d] = knorm_in[d];
    \\}
;

var g_trunk_kv_pool_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_trunk_kv_import_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_trunk_qsa_import_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_trunk_qsa_barrier_knorm_kern: ?mlx.mlx_fast_metal_kernel = null;
var g_trunk_qsa_barrier_tail_kern: ?mlx.mlx_fast_metal_kernel = null;

pub const QsaPoolBarrierOut = struct {
    knorm_out: Array = .{ .ctx = null },
    raw_tail_out: Array = .{ .ctx = null },

    pub fn deinit(self: *QsaPoolBarrierOut) void {
        cmm.freeArr(&self.knorm_out);
        cmm.freeArr(&self.raw_tail_out);
    }
};

fn trunkKvPoolWriteRow(
    src_k: Array, // [1, HKV, src_len, 256] bf16
    src_v: Array, // [1, HKV, src_len, 256] bf16
    kv_pool: Array, // [CAP, 2, HKV, KV_CAP, 256] bf16
    dep: Array, // [1] int32
    dst_row: usize,
    dst_off: c_int,
    src_len: c_int,
    kv_cap: c_int,
    hkv: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (src_len <= 0) return try cmm.cloneArr(dep);
    if (dst_off < 0 or dst_off + src_len > kv_cap) return error.InvalidShape;
    if (mlx.mlx_array_dtype(src_k) != .bfloat16 or mlx.mlx_array_dtype(src_v) != .bfloat16) return error.InvalidShape;
    var src_k_c = mlx.mlx_array_new();
    defer cmm.freeArr(&src_k_c);
    try mlx.check(mlx.mlx_contiguous(&src_k_c, src_k, false, s));
    var src_v_c = mlx.mlx_array_new();
    defer cmm.freeArr(&src_v_c);
    try mlx.check(mlx.mlx_contiguous(&src_v_c, src_v, false, s));
    const src_cap: c_int = mlx.getShape(src_k_c)[2];
    if (mlx.getShape(src_v_c)[2] != src_cap or src_cap < src_len) return error.InvalidShape;

    const meta_vals = [8]i32{ @intCast(dst_row), src_len, src_cap, kv_cap, dst_off, 0, 0, 0 };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    _ = std.c.pthread_mutex_lock(&g_trunk_kv_pool_mu);
    const kern = g_trunk_kv_import_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "src_k", "src_v", "kv_pool", "dep", "meta" };
        const outs = [_][*:0]const u8{"sync_out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4_trunk_kv_pool_import_row", iv, ov, TRUNK_KV_POOL_IMPORT_ROW_SOURCE, "", false, false);
        if (k.ctx == null) {
            _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);
            return error.MetalKernelCompileFailed;
        }
        g_trunk_kv_import_kern = k;
        break :blk_k k;
    };
    _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 2 * hkv, src_len));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HKV", hkv));

    const ins = [_]Array{ src_k_c, src_v_c, kv_pool, dep, meta_arr };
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

fn trunkQsaPoolWriteRow(
    src: Array, // [1, src_len, 128] bf16
    dst_pool: Array, // [CAP, dst_cap, 128] bf16
    dep: Array, // [1] int32
    dst_row: usize,
    dst_off: c_int,
    src_len: c_int,
    dst_cap: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
    if (src_len <= 0) return try cmm.cloneArr(dep);
    if (dst_off < 0 or dst_off + src_len > dst_cap) return error.InvalidShape;
    if (mlx.mlx_array_dtype(src) != .bfloat16) return error.InvalidShape;
    var src_c = mlx.mlx_array_new();
    defer cmm.freeArr(&src_c);
    try mlx.check(mlx.mlx_contiguous(&src_c, src, false, s));
    if (mlx.getShape(src_c)[1] < src_len) return error.InvalidShape;

    const meta_vals = [8]i32{ @intCast(dst_row), src_len, dst_cap, dst_off, 0, 0, 0, 0 };
    const meta_arr = mlx.mlx_array_new_data(&meta_vals, &[_]c_int{8}, 1, .int32);
    defer _ = mlx.mlx_array_free(meta_arr);

    _ = std.c.pthread_mutex_lock(&g_trunk_kv_pool_mu);
    const kern = g_trunk_qsa_import_kern orelse blk_k: {
        const ins = [_][*:0]const u8{ "src", "dst_pool", "dep", "meta" };
        const outs = [_][*:0]const u8{"sync_out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("msv_q4_trunk_qsa_pool_import_row", iv, ov, TRUNK_QSA_POOL_IMPORT_ROW_SOURCE, "", false, false);
        if (k.ctx == null) {
            _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);
            return error.MetalKernelCompileFailed;
        }
        g_trunk_qsa_import_kern = k;
        break :blk_k k;
    };
    _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, src_len, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));

    const ins = [_]Array{ src_c, dst_pool, dep, meta_arr };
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

/// Persistent tombstoned batched trunk KV + QSA pool (`MLX_SERVE_QWEN4_GROUP_KV_POOL=1`).
/// Mirrors `Dflash2GroupKvPool` with O(1) inline hash slot lookup, lazy capacity growth (`16 -> 32 -> ... -> 256`),
/// explicit `kv_dep` / `qsa_dep` dependency tokens, and seamless delta export on solo fallback or eviction.
pub const TrunkGroupKvPool = struct {
    pub const max_pool_layers: usize = 16;
    pub const max_pool_cap: usize = 256;
    const ht_cap: usize = 512;
    const ht_mask: usize = ht_cap - 1;

    pub const SlotEntry = struct {
        slot_key: usize = 0,
        slot_epoch: u64 = 0,
        qsa_layers: ?[*]QsaSlotLayer = null,
        bound_flag: ?*bool = null,
        epoch_ptr: ?*u64 = null,
        active: bool = false,
        kv_len: c_int = 0,
        base_cache_len: c_int = 0,
        /// True while host `QsaSlotLayer.{pooled, pooled_buf, raw_tail}` mirrors the pool (prefill);
        /// cleared on pooled decode commits (`K41`/`K42`) so any subsequent prefill/continuation flushes first.
        qsa_host_synced: bool = true,
    };

    kv_pool: [max_pool_layers]Array = @splat(.{ .ctx = null }), // [cap, 2, hkv, kv_cap, 256] bf16
    kv_dep: [max_pool_layers]Array = @splat(.{ .ctx = null }), // [1] int32
    raw_tail_pool: [max_pool_layers]Array = @splat(.{ .ctx = null }), // [cap, 3, 128] bf16
    pooled_k_pool: [max_pool_layers]Array = @splat(.{ .ctx = null }), // [cap, max_nb, 128] bf16
    qsa_dep: [max_pool_layers]Array = @splat(.{ .ctx = null }), // [1] int32
    full_layer_indices: [max_pool_layers]usize = @splat(0),
    slots: [max_pool_cap]SlotEntry = @splat(.{}),
    ht_keys: [ht_cap]usize = @splat(0),
    ht_rows: [ht_cap]u16 = @splat(0),
    free_rows: [max_pool_cap]u16 = @splat(0),
    free_top: usize = 0,
    n_layers: usize = 0,
    cap: usize = 0,
    hkv: c_int = 0,
    kv_cap: c_int = 0,
    max_nb: c_int = 0,
    active_count: usize = 0,
    kv_unscheduled: bool = false,
    qsa_unscheduled: bool = false,
    qsa_dirty: bool = false,

    pub fn slotKey(slot_ptr: anytype) usize {
        return @intFromPtr(slot_ptr);
    }

    inline fn htHash(key: usize) usize {
        return ((key >> 4) *% 0x9e3779b97f4a7c15) >> (64 - 9);
    }

    fn htInsert(self: *TrunkGroupKvPool, key: usize, row: usize) void {
        if (key == 0) return;
        var idx = htHash(key);
        while (self.ht_keys[idx] != 0 and self.ht_keys[idx] != key) {
            idx = (idx + 1) & ht_mask;
        }
        self.ht_keys[idx] = key;
        self.ht_rows[idx] = @intCast(row);
    }

    fn htRemove(self: *TrunkGroupKvPool, key: usize) void {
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

    pub fn deinit(self: *TrunkGroupKvPool) void {
        for (0..max_pool_layers) |qi| {
            kit.quicksilver_bridge.unpinPersistentArray(self.kv_pool[qi]);
            kit.quicksilver_bridge.unpinPersistentArray(self.raw_tail_pool[qi]);
            kit.quicksilver_bridge.unpinPersistentArray(self.pooled_k_pool[qi]);
            cmm.freeArr(&self.kv_pool[qi]);
            cmm.freeArr(&self.kv_dep[qi]);
            cmm.freeArr(&self.raw_tail_pool[qi]);
            cmm.freeArr(&self.pooled_k_pool[qi]);
            cmm.freeArr(&self.qsa_dep[qi]);
        }
        for (0..self.cap) |r| {
            self.slots[r].bound_flag = null;
        }
        @memset(&self.slots, .{});
        @memset(&self.ht_keys, 0);
        @memset(&self.ht_rows, 0);
        self.free_top = 0;
        self.n_layers = 0;
        self.cap = 0;
        self.hkv = 0;
        self.kv_cap = 0;
        self.max_nb = 0;
        self.active_count = 0;
        self.kv_unscheduled = false;
        self.qsa_unscheduled = false;
        self.qsa_dirty = false;
    }

    pub fn findSlot(self: *const TrunkGroupKvPool, key: usize) ?usize {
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

    pub fn tombstoneSlot(self: *TrunkGroupKvPool, key: usize) void {
        const row = self.findSlot(key) orelse return;
        self.tombstoneRow(row);
    }

    fn tombstoneRow(self: *TrunkGroupKvPool, row: usize) void {
        if (row >= self.cap or !self.slots[row].active) return;
        const old_key = self.slots[row].slot_key;
        if (self.slots[row].bound_flag) |bf| bf.* = false;
        self.htRemove(old_key);
        self.slots[row] = .{};
        self.free_rows[self.free_top] = @intCast(row);
        self.free_top += 1;
        self.active_count -= 1;
    }

    pub fn ensureCapacity(
        self: *TrunkGroupKvPool,
        n_layers: usize,
        full_layer_indices: []const usize,
        min_cap: usize,
        hkv: c_int,
        kv_cap: c_int,
        s: Stream,
    ) !void {
        if (n_layers == 0 or n_layers > max_pool_layers or min_cap > max_pool_cap or full_layer_indices.len < n_layers) {
            return error.InvalidBatchSize;
        }
        const max_nb: c_int = @divTrunc(kv_cap, 4);
        if (max_nb < 1 or hkv < 1) return error.InvalidShape;

        for (full_layer_indices[0..n_layers]) |fli| {
            if (fli == 0) return error.InvalidShape;
        }
        const geom_match = self.cap > 0 and self.n_layers == n_layers and self.hkv == hkv and self.kv_cap == kv_cap;
        if (!geom_match) {
            if (self.active_count > 0) {
                return error.PoolGeometryMismatch;
            }
            self.deinit();
            const want_cap = @min(max_pool_cap, std.math.ceilPowerOfTwo(usize, @max(min_cap, 16)) catch max_pool_cap);
            const kv_sh = [_]c_int{ @intCast(want_cap), 2, hkv, kv_cap, 256 };
            const tail_sh = [_]c_int{ @intCast(want_cap), 3, 128 };
            const pool_sh = [_]c_int{ @intCast(want_cap), max_nb, 128 };
            const zero_i: i32 = 0;
            var init_buf: [max_pool_layers * 3]Array = @splat(.{ .ctx = null });
            var n_init: usize = 0;
            errdefer self.deinit();
            for (0..n_layers) |qi| {
                self.full_layer_indices[qi] = full_layer_indices[qi];
                self.kv_pool[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&self.kv_pool[qi], &kv_sh, 5, .bfloat16, s));
                self.raw_tail_pool[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&self.raw_tail_pool[qi], &tail_sh, 3, .bfloat16, s));
                self.pooled_k_pool[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_zeros(&self.pooled_k_pool[qi], &pool_sh, 3, .bfloat16, s));
                self.kv_dep[qi] = mlx.mlx_array_new_data(&zero_i, &[_]c_int{1}, 1, .int32);
                self.qsa_dep[qi] = mlx.mlx_array_new_data(&zero_i, &[_]c_int{1}, 1, .int32);
                init_buf[n_init] = self.kv_pool[qi];
                n_init += 1;
                init_buf[n_init] = self.raw_tail_pool[qi];
                n_init += 1;
                init_buf[n_init] = self.pooled_k_pool[qi];
                n_init += 1;
            }
            const ev = mlx.mlx_vector_array_new_data(&init_buf, n_init);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            for (0..n_layers) |qi| {
                kit.quicksilver_bridge.pinPersistentArray(self.kv_pool[qi]);
                kit.quicksilver_bridge.pinPersistentArray(self.raw_tail_pool[qi]);
                kit.quicksilver_bridge.pinPersistentArray(self.pooled_k_pool[qi]);
            }
            self.n_layers = n_layers;
            self.cap = want_cap;
            self.hkv = hkv;
            self.kv_cap = kv_cap;
            self.max_nb = max_nb;
            self.active_count = 0;
            self.kv_unscheduled = false;
            self.qsa_unscheduled = false;
            self.qsa_dirty = false;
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

        // Grow capacity lazily (16 -> 32 -> 64 -> 128 -> 256): sync pending writes first.
        try self.syncDeps();
        const old_cap = self.cap;
        const new_cap = @min(max_pool_cap, std.math.ceilPowerOfTwo(usize, min_cap) catch max_pool_cap);
        const kv_sh = [_]c_int{ @intCast(new_cap), 2, hkv, kv_cap, 256 };
        const tail_sh = [_]c_int{ @intCast(new_cap), 3, 128 };
        const pool_sh = [_]c_int{ @intCast(new_cap), max_nb, 128 };
        const st5 = [_]c_int{ 1, 1, 1, 1, 1 };
        const st3 = [_]c_int{ 1, 1, 1 };

        var new_kvs: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var new_tails: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var new_pooled: [max_pool_layers]Array = @splat(.{ .ctx = null });
        errdefer for (0..n_layers) |qi| {
            cmm.freeArr(&new_kvs[qi]);
            cmm.freeArr(&new_tails[qi]);
            cmm.freeArr(&new_pooled[qi]);
        };
        var ev_buf: [max_pool_layers * 3]Array = @splat(.{ .ctx = null });
        var ev_n: usize = 0;
        const use_inplace_grow = (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) and mlx.hasSliceUpdateInplace();
        for (0..n_layers) |qi| {
            {
                var z = mlx.mlx_array_new();
                errdefer cmm.freeArr(&z);
                try mlx.check(mlx.mlx_zeros(&z, &kv_sh, 5, .bfloat16, s));
                if (use_inplace_grow) {
                    try mlx.check(mlx.mlx_slice_update_inplace(z, self.kv_pool[qi], &[_]c_int{ 0, 0, 0, 0, 0 }, 5, &[_]c_int{ @intCast(old_cap), 2, hkv, kv_cap, 256 }, 5, &st5, 5, s));
                    new_kvs[qi] = z;
                    ev_buf[ev_n] = z;
                    ev_n += 1;
                } else {
                    defer cmm.freeArr(&z);
                    var upd = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&upd);
                    try mlx.check(mlx.mlx_slice_update(&upd, z, self.kv_pool[qi], &[_]c_int{ 0, 0, 0, 0, 0 }, 5, &[_]c_int{ @intCast(old_cap), 2, hkv, kv_cap, 256 }, 5, &st5, 5, s));
                    new_kvs[qi] = upd;
                    ev_buf[ev_n] = upd;
                    ev_n += 1;
                }
            }
            {
                var z = mlx.mlx_array_new();
                errdefer cmm.freeArr(&z);
                try mlx.check(mlx.mlx_zeros(&z, &tail_sh, 3, .bfloat16, s));
                if (use_inplace_grow) {
                    try mlx.check(mlx.mlx_slice_update_inplace(z, self.raw_tail_pool[qi], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(old_cap), 3, 128 }, 3, &st3, 3, s));
                    new_tails[qi] = z;
                    ev_buf[ev_n] = z;
                    ev_n += 1;
                } else {
                    defer cmm.freeArr(&z);
                    var upd = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&upd);
                    try mlx.check(mlx.mlx_slice_update(&upd, z, self.raw_tail_pool[qi], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(old_cap), 3, 128 }, 3, &st3, 3, s));
                    new_tails[qi] = upd;
                    ev_buf[ev_n] = upd;
                    ev_n += 1;
                }
            }
            {
                var z = mlx.mlx_array_new();
                errdefer cmm.freeArr(&z);
                try mlx.check(mlx.mlx_zeros(&z, &pool_sh, 3, .bfloat16, s));
                if (use_inplace_grow) {
                    try mlx.check(mlx.mlx_slice_update_inplace(z, self.pooled_k_pool[qi], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(old_cap), max_nb, 128 }, 3, &st3, 3, s));
                    new_pooled[qi] = z;
                    ev_buf[ev_n] = z;
                    ev_n += 1;
                } else {
                    defer cmm.freeArr(&z);
                    var upd = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&upd);
                    try mlx.check(mlx.mlx_slice_update(&upd, z, self.pooled_k_pool[qi], &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ @intCast(old_cap), max_nb, 128 }, 3, &st3, 3, s));
                    new_pooled[qi] = upd;
                    ev_buf[ev_n] = upd;
                    ev_n += 1;
                }
            }
        }
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
        for (0..n_layers) |qi| {
            kit.quicksilver_bridge.unpinPersistentArray(self.kv_pool[qi]);
            cmm.freeArr(&self.kv_pool[qi]);
            self.kv_pool[qi] = new_kvs[qi];
            kit.quicksilver_bridge.pinPersistentArray(self.kv_pool[qi]);
            kit.quicksilver_bridge.unpinPersistentArray(self.raw_tail_pool[qi]);
            cmm.freeArr(&self.raw_tail_pool[qi]);
            self.raw_tail_pool[qi] = new_tails[qi];
            kit.quicksilver_bridge.pinPersistentArray(self.raw_tail_pool[qi]);
            kit.quicksilver_bridge.unpinPersistentArray(self.pooled_k_pool[qi]);
            cmm.freeArr(&self.pooled_k_pool[qi]);
            self.pooled_k_pool[qi] = new_pooled[qi];
            kit.quicksilver_bridge.pinPersistentArray(self.pooled_k_pool[qi]);
        }
        var r: usize = new_cap;
        while (r > old_cap) {
            r -= 1;
            self.free_rows[self.free_top] = @intCast(r);
            self.free_top += 1;
        }
        self.cap = new_cap;
    }

    pub fn syncDeps(self: *TrunkGroupKvPool) !void {
        if (self.n_layers == 0) return;
        var buf: [max_pool_layers * 2]Array = @splat(.{ .ctx = null });
        var n: usize = 0;
        for (0..self.n_layers) |qi| {
            if (self.kv_dep[qi].ctx != null) {
                buf[n] = self.kv_dep[qi];
                n += 1;
            }
            if (self.qsa_dep[qi].ctx != null) {
                buf[n] = self.qsa_dep[qi];
                n += 1;
            }
        }
        if (n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&buf, n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
        self.kv_unscheduled = false;
        self.qsa_unscheduled = false;
        self.qsa_dirty = false;
    }

    /// Non-blocking scheduler kick for unscheduled `kv_dep` + `qsa_dep` tokens on Metal stream `m.s`.
    /// Clears ONLY `kv_unscheduled`/`qsa_unscheduled` and intentionally preserves `qsa_dirty = true`
    /// while GPU writes remain in flight; GPU readers MUST bind `kv_dep`/`qsa_dep` via Metal kernel
    /// `set_input_array` (e.g. `K40` `dep_in` / `qsaPoolDepBarrier`) to emit an explicit `MTL::Fence`.
    pub fn asyncFlushDepsIfDirty(self: *TrunkGroupKvPool) !void {
        if ((!self.kv_unscheduled and !self.qsa_unscheduled) or self.n_layers == 0) return;
        var buf: [max_pool_layers * 2]Array = @splat(.{ .ctx = null });
        var n: usize = 0;
        for (0..self.n_layers) |qi| {
            if (self.kv_unscheduled and self.kv_dep[qi].ctx != null) {
                buf[n] = self.kv_dep[qi];
                n += 1;
            }
            if (self.qsa_unscheduled and self.qsa_dep[qi].ctx != null) {
                buf[n] = self.qsa_dep[qi];
                n += 1;
            }
        }
        if (n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&buf, n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_async_eval(ev));
        }
        self.kv_unscheduled = false;
        self.qsa_unscheduled = false;
    }

    pub fn syncQsaDeps(self: *TrunkGroupKvPool) !void {
        if (self.n_layers == 0) return;
        var buf: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var n: usize = 0;
        for (0..self.n_layers) |qi| {
            if (self.qsa_dep[qi].ctx != null) {
                buf[n] = self.qsa_dep[qi];
                n += 1;
            }
        }
        if (n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&buf, n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }
        self.qsa_unscheduled = false;
        self.qsa_dirty = false;
    }

    pub fn asyncFlushQsaDepsIfDirty(self: *TrunkGroupKvPool) !void {
        if (!self.qsa_unscheduled or self.n_layers == 0) return;
        var buf: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var n: usize = 0;
        for (0..self.n_layers) |qi| {
            if (self.qsa_dep[qi].ctx != null) {
                buf[n] = self.qsa_dep[qi];
                n += 1;
            }
        }
        if (n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&buf, n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_async_eval(ev));
        }
        self.qsa_unscheduled = false;
    }

    /// Hardware Metal fence barrier linking in-place QSA pool writers (`K42` / `trunkQsaPoolWriteRow`,
    /// which output `qsa_dep[qi]` via `set_output_array`) to batched QSA readers without a CPU wait.
    /// Binds `qsa_dep[qi]` as a Metal kernel `set_input_array` so MLX's `CommandEncoder` emits an
    /// `MTL::Fence` / `MTL::BarrierScopeBuffers` before producing:
    /// - `knorm_out` (`[128]`, 0-ULP copy of `idx_k_norm`), consumed as `set_input_array` by every
    ///   `tnx_qsa_score_dec_batch` chunk (transitively fencing zero-copy `pooled_k_pool[qi]` views), and
    /// - `raw_tail_out` (when `need_tail`: `[cap, 3, 128]` bf16 copy of `raw_tail_pool[qi]`), consumed
    ///   by `mlx_slice` + `mlx_concatenate_axis` + `tnx_qsa_score_dec_batch` (fencing all tail reads).
    pub fn qsaPoolDepBarrier(
        self: *const TrunkGroupKvPool,
        qi: usize,
        idx_k_norm: Array,
        need_tail: bool,
        s: Stream,
    ) !QsaPoolBarrierOut {
        if (!mlx.streamIsGpu(s)) return error.GpuStreamRequired;
        if (qi >= self.n_layers or self.cap == 0) return error.InvalidShape;
        const dep = self.qsa_dep[qi];
        if (dep.ctx == null or mlx.mlx_array_dtype(dep) != .int32 or mlx.mlx_array_size(dep) < 1) {
            return error.InvalidShape;
        }
        if (idx_k_norm.ctx == null or mlx.mlx_array_ndim(idx_k_norm) != 1 or mlx.getShape(idx_k_norm)[0] != 128) {
            return error.InvalidShape;
        }
        const knorm_dt = mlx.mlx_array_dtype(idx_k_norm);
        if (knorm_dt != .bfloat16 and knorm_dt != .float16 and knorm_dt != .float32) {
            return error.InvalidShape;
        }

        if (!need_tail) {
            _ = std.c.pthread_mutex_lock(&g_trunk_kv_pool_mu);
            const kern = g_trunk_qsa_barrier_knorm_kern orelse blk_k: {
                const ins = [_][*:0]const u8{ "knorm_in", "dep_in" };
                const outs = [_][*:0]const u8{"knorm_out"};
                const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
                defer _ = mlx.mlx_vector_string_free(iv);
                const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
                defer _ = mlx.mlx_vector_string_free(ov);
                const k = mlx.mlx_fast_metal_kernel_new("msv_q4_qsa_pool_barrier_knorm", iv, ov, TRUNK_QSA_BARRIER_KNORM_SOURCE, "", true, false);
                if (k.ctx == null) {
                    _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);
                    return error.MetalKernelCompileFailed;
                }
                g_trunk_qsa_barrier_knorm_kern = k;
                break :blk_k k;
            };
            _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);

            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{128}, 1, knorm_dt));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));

            const ins = [_]Array{ idx_k_norm, dep };
            const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_array_free(in_vec);
            var out_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(out_vec);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfg, s));

            var out: QsaPoolBarrierOut = .{};
            errdefer out.deinit();
            out.knorm_out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&out.knorm_out, out_vec, 0));
            return out;
        }

        const raw_tail = self.raw_tail_pool[qi];
        const cap_i: c_int = @intCast(self.cap);
        if (raw_tail.ctx == null or mlx.mlx_array_ndim(raw_tail) != 3 or mlx.mlx_array_dtype(raw_tail) != .bfloat16) {
            return error.InvalidShape;
        }
        const rsh = mlx.getShape(raw_tail);
        if (rsh[0] != cap_i or rsh[1] != 3 or rsh[2] != 128) return error.InvalidShape;

        _ = std.c.pthread_mutex_lock(&g_trunk_kv_pool_mu);
        const kern = g_trunk_qsa_barrier_tail_kern orelse blk_k: {
            const ins = [_][*:0]const u8{ "knorm_in", "raw_tail_in", "dep_in" };
            const outs = [_][*:0]const u8{ "knorm_out", "raw_tail_out" };
            const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
            defer _ = mlx.mlx_vector_string_free(iv);
            const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
            defer _ = mlx.mlx_vector_string_free(ov);
            const k = mlx.mlx_fast_metal_kernel_new("msv_q4_qsa_pool_barrier_tail", iv, ov, TRUNK_QSA_BARRIER_TAIL_SOURCE, "", true, false);
            if (k.ctx == null) {
                _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);
                return error.MetalKernelCompileFailed;
            }
            g_trunk_qsa_barrier_tail_kern = k;
            break :blk_k k;
        };
        _ = std.c.pthread_mutex_unlock(&g_trunk_kv_pool_mu);

        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{128}, 1, knorm_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ cap_i, 3, 128 }, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, 3, cap_i));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "CAP", cap_i));

        const ins = [_]Array{ idx_k_norm, raw_tail, dep };
        const in_vec = mlx.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_array_free(in_vec);
        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&out_vec, kern, in_vec, cfg, s));

        var out: QsaPoolBarrierOut = .{};
        errdefer out.deinit();
        out.knorm_out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.knorm_out, out_vec, 0));
        out.raw_tail_out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.raw_tail_out, out_vec, 1));
        return out;
    }

    /// Directly binds or reuses a pool row for batched prefill (`forwardPrefillGroup`) without
    /// populating host `KVCache.entries`. When `expected_offset == 0`, allocates a fresh row with
    /// `base_cache_len = 0, kv_len = 0`; when `expected_offset > 0`, reuses the already-bound row
    /// from the prior chunk span (`base_cache_len == 0, kv_len == expected_offset`).
    pub fn bindSlotForPrefill(
        self: *TrunkGroupKvPool,
        slot_key: usize,
        bound_flag: *bool,
        slot_epoch: *u64,
        qsa_layers: []QsaSlotLayer,
        expected_offset: c_int,
        s: Stream,
    ) !usize {
        if (expected_offset > 0) {
            const row = self.findSlot(slot_key) orelse return error.SlotNotBound;
            const ent = &self.slots[row];
            if (ent.slot_epoch != slot_epoch.* or ent.base_cache_len != 0 or ent.kv_len != expected_offset) {
                return error.SlotStateMismatch;
            }
            ent.qsa_layers = qsa_layers.ptr;
            ent.bound_flag = bound_flag;
            ent.epoch_ptr = slot_epoch;
            bound_flag.* = true;
            return row;
        }
        if (self.findSlot(slot_key)) |old_row| {
            self.tombstoneRow(old_row);
        }
        if (self.free_top == 0) {
            try self.ensureCapacity(self.n_layers, self.full_layer_indices[0..self.n_layers], self.cap + 1, self.hkv, self.kv_cap, s);
        }
        self.free_top -= 1;
        const row: usize = self.free_rows[self.free_top];
        self.active_count += 1;
        self.slots[row] = .{
            .slot_key = slot_key,
            .slot_epoch = slot_epoch.*,
            .qsa_layers = qsa_layers.ptr,
            .bound_flag = bound_flag,
            .epoch_ptr = slot_epoch,
            .active = true,
            .kv_len = 0,
            .base_cache_len = 0,
        };
        self.htInsert(slot_key, row);
        bound_flag.* = true;
        return row;
    }

    /// Writes a prefilled span's K/V `[1, hkv, seq_len, 256]` and updated QSA `pooled_k` / `raw_tail`
    /// directly into `TrunkGroupKvPool` at `[row, ..., offset .. offset + seq_len, :]`.
    pub fn writePrefillLayer(
        self: *TrunkGroupKvPool,
        c: *const cfg_mod.Config,
        aw: *const FullAttnWeights,
        qi: usize,
        row: usize,
        offset: c_int,
        seq_len: c_int,
        k_rope: Array,
        v_t: Array,
        qsa: *QsaSlotLayer,
        s: Stream,
    ) !void {
        return self.writePrefillLayerWithBatchDeps(c, aw, qi, row, offset, seq_len, k_rope, v_t, qsa, null, s);
    }

    pub fn writePrefillLayerWithBatchDeps(
        self: *TrunkGroupKvPool,
        c: *const cfg_mod.Config,
        aw: *const FullAttnWeights,
        qi: usize,
        row: usize,
        offset: c_int,
        seq_len: c_int,
        k_rope: Array,
        v_t: Array,
        qsa: *QsaSlotLayer,
        batch_deps: ?*PrefillPoolBatchDeps,
        s: Stream,
    ) !void {
        if (qi >= self.n_layers or row >= self.cap or !self.slots[row].active) return error.InvalidShape;
        if (offset < 0 or seq_len <= 0 or offset + seq_len > self.kv_cap) return error.InvalidShape;

        const kv_dep_use = if (batch_deps) |bd| bd.kv_dep_in else self.kv_dep[qi];
        const next_kdep = try trunkKvPoolWriteRow(k_rope, v_t, self.kv_pool[qi], kv_dep_use, row, offset, seq_len, self.kv_cap, self.hkv, s);
        if (batch_deps) |bd| {
            if (bd.kv_cnt >= bd.kv_deps.len) {
                _ = mlx.mlx_array_free(next_kdep);
                return error.InvalidShape;
            }
            bd.kv_deps[bd.kv_cnt] = next_kdep;
            bd.kv_cnt += 1;
        } else {
            cmm.freeArr(&self.kv_dep[qi]);
            self.kv_dep[qi] = next_kdep;
            self.kv_unscheduled = true;
        }

        try self.writePrefillQsaOnlyWithBatchDeps(c, aw, qi, row, offset, qsa, batch_deps, s);
    }

    pub fn writePrefillQsaOnlyWithBatchDeps(
        self: *TrunkGroupKvPool,
        c: *const cfg_mod.Config,
        aw: *const FullAttnWeights,
        qi: usize,
        row: usize,
        offset: c_int,
        qsa: *QsaSlotLayer,
        batch_deps: ?*PrefillPoolBatchDeps,
        s: Stream,
    ) !void {
        if (qi >= self.n_layers or row >= self.cap or !self.slots[row].active) return error.InvalidShape;
        if (offset < 0) return error.InvalidShape;

        if (qsa.pending_k_len > 0) {
            try flushQsaPending(c, aw, qsa, s);
        }
        const old_nb: c_int = @divTrunc(offset, 4);
        const new_nb: c_int = qsa.pooledCount();
        if (new_nb > self.max_nb) return error.InvalidShape;
        if (new_nb > old_nb) {
            const pv = try qsa.pooledView(s);
            defer _ = mlx.mlx_array_free(pv);
            if (mlx.mlx_array_dtype(pv) != .bfloat16) return error.InvalidShape;
            const write_nb: c_int = new_nb - old_nb;
            var pv_sl: Array = .{ .ctx = null };
            defer cmm.freeArr(&pv_sl);
            const pv_in: Array = if (old_nb > 0) blk_pv: {
                const st3 = [_]c_int{ 1, 1, 1 };
                pv_sl = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&pv_sl, pv, &[_]c_int{ 0, old_nb, 0 }, 3, &[_]c_int{ 1, new_nb, 128 }, 3, &st3, 3, s));
                break :blk_pv pv_sl;
            } else pv;
            const qsa_dep_use = if (batch_deps) |bd| bd.qsa_dep_in else self.qsa_dep[qi];
            const next_qdep = try trunkQsaPoolWriteRow(pv_in, self.pooled_k_pool[qi], qsa_dep_use, row, old_nb, write_nb, self.max_nb, s);
            if (batch_deps) |bd| {
                if (bd.qsa_cnt >= bd.qsa_deps.len) {
                    _ = mlx.mlx_array_free(next_qdep);
                    return error.InvalidShape;
                }
                bd.qsa_deps[bd.qsa_cnt] = next_qdep;
                bd.qsa_cnt += 1;
            } else {
                cmm.freeArr(&self.qsa_dep[qi]);
                self.qsa_dep[qi] = next_qdep;
                self.qsa_unscheduled = true;
                self.qsa_dirty = true;
            }
        }
        if (qsa.raw_tail.ctx != null) {
            const tl = mlx.getShape(qsa.raw_tail)[1];
            if (tl > 0) {
                if (tl > 3 or mlx.mlx_array_dtype(qsa.raw_tail) != .bfloat16) return error.InvalidShape;
                const qsa_dep_use = if (batch_deps) |bd| bd.qsa_dep_in else self.qsa_dep[qi];
                const next_qdep = try trunkQsaPoolWriteRow(qsa.raw_tail, self.raw_tail_pool[qi], qsa_dep_use, row, 0, tl, 3, s);
                if (batch_deps) |bd| {
                    if (bd.qsa_cnt >= bd.qsa_deps.len) {
                        _ = mlx.mlx_array_free(next_qdep);
                        return error.InvalidShape;
                    }
                    bd.qsa_deps[bd.qsa_cnt] = next_qdep;
                    bd.qsa_cnt += 1;
                } else {
                    cmm.freeArr(&self.qsa_dep[qi]);
                    self.qsa_dep[qi] = next_qdep;
                    self.qsa_unscheduled = true;
                    self.qsa_dirty = true;
                }
            }
        }
    }

    pub fn finishPrefillSlot(self: *TrunkGroupKvPool, row: usize, new_kv_len: c_int) void {
        if (row < self.cap and self.slots[row].active) {
            self.slots[row].kv_len = new_kv_len;
        }
    }

    /// Commits one solo (`B=1`) decode round's accepted KV `[1, hkv, path_len, 256]` and raw QSA keys
    /// `[1, path_len, 128]` directly into `TrunkGroupKvPool` at `[row, ..., offset .. offset + path_len, :]`.
    /// Keeps the slot bound in `TrunkGroupKvPool` across solo->solo and solo->group transitions so `K40`
    /// engages 100% when additional concurrent slots arrive.
    pub fn commitSoloDecodeLayer(
        self: *TrunkGroupKvPool,
        c: *const cfg_mod.Config,
        aw: *const FullAttnWeights,
        qi: usize,
        row: usize,
        offset: c_int,
        path_len: c_int,
        k_acc: Array,
        v_acc: Array,
        rk_acc: Array,
        s: Stream,
    ) !struct { kv_dep: Array, qsa_dep: Array } {
        if (qi >= self.n_layers or row >= self.cap or !self.slots[row].active) return error.InvalidShape;
        if (offset < 0 or path_len <= 0 or path_len > 64 or offset + path_len > self.kv_cap) return error.InvalidShape;
        const rope_dims: c_int = @intCast(c.rotaryDims());
        if (rope_dims != 64 and rope_dims != 0) return error.InvalidShape;

        const next_kdep = try trunkKvPoolWriteRow(k_acc, v_acc, self.kv_pool[qi], self.kv_dep[qi], row, offset, path_len, self.kv_cap, self.hkv, s);
        cmm.freeArr(&self.kv_dep[qi]);
        self.kv_dep[qi] = next_kdep;
        self.kv_unscheduled = true;

        var rk_c = mlx.mlx_array_new();
        defer cmm.freeArr(&rk_c);
        try mlx.check(mlx.mlx_contiguous(&rk_c, rk_acc, false, s));

        const sr_val: i32 = @intCast(row);
        const src_val: i32 = 0;
        const len_val: i32 = path_len;
        const ot_val: i32 = @rem(offset, 4);
        const db_val: i32 = @divTrunc(offset, 4);
        const sr_arr = mlx.mlx_array_new_data(&sr_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(sr_arr);
        const src_arr = mlx.mlx_array_new_data(&src_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(src_arr);
        const len_arr = mlx.mlx_array_new_data(&len_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(len_arr);
        const ot_arr = mlx.mlx_array_new_data(&ot_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(ot_arr);
        const db_arr = mlx.mlx_array_new_data(&db_val, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(db_arr);

        const next_qdep = try tnx.qsa.qsaPoolCommitTailsAndBlocks(
            self.raw_tail_pool[qi],
            self.pooled_k_pool[qi],
            rk_c,
            aw.idx_k_norm,
            sr_arr,
            src_arr,
            len_arr,
            ot_arr,
            db_arr,
            self.qsa_dep[qi],
            1,
            rope_dims,
            c.rope_theta,
            c.rms_norm_eps,
            s,
        );
        cmm.freeArr(&self.qsa_dep[qi]);
        self.qsa_dep[qi] = next_qdep;
        self.qsa_unscheduled = true;
        self.qsa_dirty = true;
        return .{ .kv_dep = self.kv_dep[qi], .qsa_dep = self.qsa_dep[qi] };
    }

    pub fn finishSoloDecodeSlot(self: *TrunkGroupKvPool, row: usize, new_kv_len: c_int) void {
        if (row < self.cap and self.slots[row].active) {
            if (new_kv_len != self.slots[row].kv_len) {
                self.slots[row].qsa_host_synced = false;
            }
            self.slots[row].kv_len = new_kv_len;
        }
    }

    /// Ensures a slot is bound in `TrunkGroupKvPool`.
    /// Returns the assigned pool row index (`0..cap-1`).
    /// Host `settleNativeRound` guard: refuses to bind any unbound slot that already has rows in
    /// the host `KVCache` (e.g. serial prefill or `> kv_cap`), returning `error.SlotAlreadyInHostCache`
    /// so the caller cleanly falls back to the non-pooled path instead of triggering `PluginForwardFailed`.
    pub fn ensureSlotBound(
        self: *TrunkGroupKvPool,
        c: *const cfg_mod.Config,
        full_aws: []const *const FullAttnWeights,
        slot_key: usize,
        bound_flag: *bool,
        slot_epoch: *u64,
        cache: abi.Handle,
        cache_ops: *const abi.CacheOps,
        qsa_layers: []QsaSlotLayer,
        s: Stream,
    ) !usize {
        _ = full_aws;
        if (self.findSlot(slot_key)) |row| {
            const ent = &self.slots[row];
            const li0 = self.full_layer_indices[0];
            if (ent.slot_epoch == slot_epoch.* and ent.kv_len == qsa_layers[li0].hist_len) {
                ent.qsa_layers = qsa_layers.ptr;
                ent.bound_flag = bound_flag;
                ent.epoch_ptr = slot_epoch;
                bound_flag.* = true;
                return row;
            }
            self.tombstoneRow(row);
        }

        // Only brand-new empty slots (host KVCache len == 0 across all full layers) may bind here;
        // slots prefilled serially into host KVCache must stay on the non-pooled path so
        // `mlx-serve`'s `settleNativeRound` never sees a stale initialized host KVCache layer.
        for (0..self.n_layers) |qi| {
            const li = self.full_layer_indices[qi];
            const kv_li = kvCacheLayerIdx(c, @intCast(qi), li);
            if (cache_ops.len(cache, kv_li) != 0 or qsa_layers[li].hist_len != 0) {
                return error.SlotAlreadyInHostCache;
            }
        }

        if (self.free_top == 0) {
            try self.ensureCapacity(self.n_layers, self.full_layer_indices[0..self.n_layers], self.cap + 1, self.hkv, self.kv_cap, s);
        }
        self.free_top -= 1;
        const row: usize = self.free_rows[self.free_top];
        self.active_count += 1;

        self.slots[row] = .{
            .slot_key = slot_key,
            .slot_epoch = slot_epoch.*,
            .qsa_layers = qsa_layers.ptr,
            .bound_flag = bound_flag,
            .epoch_ptr = slot_epoch,
            .active = true,
            .kv_len = 0,
            .base_cache_len = 0,
        };
        self.htInsert(slot_key, row);
        bound_flag.* = true;
        return row;
    }

    fn exportRowLocked(
        self: *TrunkGroupKvPool,
        row: usize,
        cache: abi.Handle,
        cache_ops: *const abi.CacheOps,
        s: Stream,
    ) !bool {
        if (row >= self.cap or !self.slots[row].active) return false;
        const ent = self.slots[row];
        if (ent.epoch_ptr) |ep| {
            if (ent.slot_epoch != ep.*) {
                self.tombstoneRow(row);
                return false;
            }
        }
        const qsa_ptr = ent.qsa_layers orelse {
            self.tombstoneRow(row);
            return false;
        };

        try self.syncDeps();

        const st5 = [_]c_int{ 1, 1, 1, 1, 1 };
        const st3 = [_]c_int{ 1, 1, 1 };
        const r_i: c_int = @intCast(row);
        const delta_len: c_int = ent.kv_len - ent.base_cache_len;
        const total_nb: c_int = @divTrunc(ent.kv_len, 4);
        const total_rem: c_int = @rem(ent.kv_len, 4);

        var k_owns: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var v_owns: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var p_owns: [max_pool_layers]Array = @splat(.{ .ctx = null });
        var t_owns: [max_pool_layers]Array = @splat(.{ .ctx = null });
        defer for (0..self.n_layers) |qi| {
            cmm.freeArr(&k_owns[qi]);
            cmm.freeArr(&v_owns[qi]);
            cmm.freeArr(&p_owns[qi]);
            cmm.freeArr(&t_owns[qi]);
        };

        var ev_buf: [max_pool_layers * 4]Array = @splat(.{ .ctx = null });
        var ev_n: usize = 0;
        for (0..self.n_layers) |qi| {
            if (delta_len > 0) {
                var k_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k_sl);
                try mlx.check(mlx.mlx_slice(&k_sl, self.kv_pool[qi], &[_]c_int{ r_i, 0, 0, ent.base_cache_len, 0 }, 5, &[_]c_int{ r_i + 1, 1, self.hkv, ent.kv_len, 256 }, 5, &st5, 5, s));
                var k_4d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(k_4d);
                try mlx.check(mlx.mlx_reshape(&k_4d, k_sl, &[_]c_int{ 1, self.hkv, delta_len, 256 }, 4, s));
                k_owns[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&k_owns[qi], k_4d, true, s));
                ev_buf[ev_n] = k_owns[qi];
                ev_n += 1;

                var v_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(v_sl);
                try mlx.check(mlx.mlx_slice(&v_sl, self.kv_pool[qi], &[_]c_int{ r_i, 1, 0, ent.base_cache_len, 0 }, 5, &[_]c_int{ r_i + 1, 2, self.hkv, ent.kv_len, 256 }, 5, &st5, 5, s));
                var v_4d = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(v_4d);
                try mlx.check(mlx.mlx_reshape(&v_4d, v_sl, &[_]c_int{ 1, self.hkv, delta_len, 256 }, 4, s));
                v_owns[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&v_owns[qi], v_4d, true, s));
                ev_buf[ev_n] = v_owns[qi];
                ev_n += 1;
            }
            if (total_nb > 0) {
                var p_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(p_sl);
                try mlx.check(mlx.mlx_slice(&p_sl, self.pooled_k_pool[qi], &[_]c_int{ r_i, 0, 0 }, 3, &[_]c_int{ r_i + 1, total_nb, 128 }, 3, &st3, 3, s));
                p_owns[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&p_owns[qi], p_sl, true, s));
                ev_buf[ev_n] = p_owns[qi];
                ev_n += 1;
            }
            if (total_rem > 0) {
                var t_sl = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(t_sl);
                try mlx.check(mlx.mlx_slice(&t_sl, self.raw_tail_pool[qi], &[_]c_int{ r_i, 0, 0 }, 3, &[_]c_int{ r_i + 1, total_rem, 128 }, 3, &st3, 3, s));
                t_owns[qi] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_contiguous(&t_owns[qi], t_sl, true, s));
                ev_buf[ev_n] = t_owns[qi];
                ev_n += 1;
            }
        }
        // Synchronously evaluate all detached slices before returning `row` to `free_rows`.
        if (ev_n > 0) {
            const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
        }

        for (0..self.n_layers) |qi| {
            const li = self.full_layer_indices[qi];
            if (delta_len > 0) {
                std.debug.assert(li > 0);
                const kv_li: u32 = @intCast(li);
                var kv_v: abi.KvView = .{};
                const v_app = cache_ops.append(cache, kv_li, .{ .ctx = k_owns[qi].ctx }, .{ .ctx = v_owns[qi].ctx }, 0, .{ .ctx = s.ctx }, &kv_v);
                if (!v_app.isOk()) return error.CacheAppendFailed;
                cache_ops.release(&kv_v);
            }
            const ql = &qsa_ptr[li];
            for (ql.pending_k[0..ql.pending_k_len]) |*pk| cmm.freeArr(pk);
            ql.pending_k_len = 0;
            ql.pending_k_toks = 0;
            cmm.freeArr(&ql.pooled);
            cmm.freeArr(&ql.pooled_buf);
            cmm.freeArr(&ql.pooled_q_buf);
            cmm.freeArr(&ql.pooled_s_buf);
            cmm.freeArr(&ql.prev_block_raw);
            ql.pooled_len = 0;
            ql.pooled_cap = 0;
            ql.pooled_q_len = 0;
            if (total_nb > 0) {
                ql.pooled = p_owns[qi];
                p_owns[qi] = .{ .ctx = null };
            }
            cmm.freeArr(&ql.raw_tail);
            if (total_rem > 0) {
                ql.raw_tail = t_owns[qi];
                t_owns[qi] = .{ .ctx = null };
            }
            ql.hist_len = ent.kv_len;
        }
        if (ent.epoch_ptr) |ep| ep.* +%= 1;
        self.tombstoneRow(row);
        return true;
    }

    pub fn exportSlotIfBound(
        self: *TrunkGroupKvPool,
        slot_key: usize,
        cache: abi.Handle,
        cache_ops: *const abi.CacheOps,
        s: Stream,
    ) !bool {
        const row = self.findSlot(slot_key) orelse return false;
        return self.exportRowLocked(row, cache, cache_ops, s);
    }
};

test "qwen4_hint8: groupKvPoolEnabled defaults false and TrunkGroupKvPool O(1) hash insert/find/tombstone" {
    try std.testing.expect(!groupKvPoolEnabled() or std.c.getenv("MLX_SERVE_QWEN4_GROUP_KV_POOL") != null or (@hasDecl(kit, "zeroMlxEnabled") and kit.zeroMlxEnabled()));
    {
        const prev_async = setKvPoolAsyncDepsOverrideForTest(0);
        defer _ = setKvPoolAsyncDepsOverrideForTest(prev_async);
        if (std.c.getenv("MLX_SERVE_QWEN4_KV_POOL_ASYNC_DEPS") == null) {
            try std.testing.expect(!kvPoolAsyncDepsEnabled());
        }
        _ = setKvPoolAsyncDepsOverrideForTest(1);
        try std.testing.expect(kvPoolAsyncDepsEnabled());
        _ = setKvPoolAsyncDepsOverrideForTest(2);
        try std.testing.expect(!kvPoolAsyncDepsEnabled());
    }
    var pool: TrunkGroupKvPool = .{};
    pool.cap = 16;
    for (0..16) |r| {
        const k: usize = 0x10000 + r * 0x40;
        pool.slots[r] = .{ .slot_key = k, .active = true, .kv_len = @intCast(10 + r) };
        pool.htInsert(k, r);
        pool.active_count += 1;
    }
    for (0..16) |r| {
        const k: usize = 0x10000 + r * 0x40;
        try std.testing.expectEqual(@as(?usize, r), pool.findSlot(k));
    }
    // Tombstone even rows and verify odd rows remain O(1) findable (backward-shift invariant)
    var r: usize = 0;
    while (r < 16) : (r += 2) {
        pool.tombstoneSlot(0x10000 + r * 0x40);
    }
    try std.testing.expectEqual(@as(usize, 8), pool.active_count);
    for (0..16) |ri| {
        const k: usize = 0x10000 + ri * 0x40;
        if (ri % 2 == 0) {
            try std.testing.expectEqual(@as(?usize, null), pool.findSlot(k));
        } else {
            try std.testing.expectEqual(@as(?usize, ri), pool.findSlot(k));
        }
    }
}

test "qwen4_hint8: qsaScorePooledEnabled defaults false and respects env and test overrides" {
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const env_name: [*:0]const u8 = "MLX_SERVE_QWEN4_QSA_SCORE_POOLED";
    const prev_flag = g_qsa_score_pooled_flag.load(.monotonic);
    const prev_env_opt: ?[:0]const u8 = if (std.c.getenv(env_name)) |v|
        try std.testing.allocator.dupeSentinel(u8, std.mem.span(v), 0)
    else
        null;
    defer {
        if (prev_env_opt) |prev_v| {
            _ = c_env.setenv(env_name, prev_v.ptr, 1);
            std.testing.allocator.free(prev_v);
        } else {
            _ = c_env.unsetenv(env_name);
        }
        g_qsa_score_pooled_flag.store(prev_flag, .monotonic);
    }

    _ = c_env.unsetenv(env_name);
    _ = setQsaScorePooledOverrideForTest(0);
    try std.testing.expect(!qsaScorePooledEnabled());

    _ = c_env.setenv(env_name, "1", 1);
    _ = setQsaScorePooledOverrideForTest(0);
    try std.testing.expect(qsaScorePooledEnabled());

    _ = c_env.setenv(env_name, "0", 1);
    _ = setQsaScorePooledOverrideForTest(0);
    try std.testing.expect(!qsaScorePooledEnabled());

    _ = c_env.setenv(env_name, "true", 1);
    _ = setQsaScorePooledOverrideForTest(0);
    try std.testing.expect(qsaScorePooledEnabled());

    _ = c_env.setenv(env_name, " 1 ", 1);
    _ = setQsaScorePooledOverrideForTest(0);
    try std.testing.expect(qsaScorePooledEnabled());

    _ = c_env.setenv(env_name, "0", 1);
    _ = setQsaScorePooledOverrideForTest(1);
    try std.testing.expect(qsaScorePooledEnabled());
    _ = setQsaScorePooledOverrideForTest(2);
    try std.testing.expect(!qsaScorePooledEnabled());
}
