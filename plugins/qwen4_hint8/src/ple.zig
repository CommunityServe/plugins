//! Per-Layer Embedding (PLE) forward pass and per-slot n-gram history / dilated conv state.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const cmm = @import("common.zig");
const h8l = @import("hint8_linear.zig");
const hc_mod = @import("hc.zig");
const ple_table = @import("ple_table.zig");
const ple_gpu = @import("ple_gpu_gather.zig");
const cfg_mod = @import("../config.zig");
const tnx = @import("turbonax");

pub const TreeGatherLane = ple_gpu.TreeGatherLane;
pub const pleGpuGatherEnabled = ple_gpu.pleGpuGatherEnabled;
pub const setPleGpuGatherOverrideForTest = ple_gpu.setPleGpuGatherOverrideForTest;
pub const pleGpuSoloEnabled = ple_gpu.pleGpuSoloEnabled;
pub const setPleGpuSoloOverrideForTest = ple_gpu.setPleGpuSoloOverrideForTest;
pub const releaseGpuTableWrap = ple_gpu.releaseGpuTableWrap;
pub const releaseAllGpuTableWraps = ple_gpu.releaseAllGpuTableWraps;
pub const runWave12PleGpuGatherParity = ple_gpu.runWave12PleGpuGatherParity;
pub const runWave26SoloPleGpuGatherParity = ple_gpu.runWave26SoloPleGpuGatherParity;

/// Construct a `TreeGatherLane` from a slot's `PleSlotState`, token ids, and tree parent indices.
pub inline fn treeGatherLaneOf(state: *const PleSlotState, ids: []const u32, parents: []const i32) TreeGatherLane {
    return .{
        .prev = state.prev,
        .prev_valid = state.prev_valid,
        .ids = ids,
        .parents = parents,
    };
}

/// Batched/solo GPU zero-copy PLE table gather (`lanes.len >= 2` gated on `MLX_SERVE_QWEN4_PLE_GPU_GATHER=1`;
/// `lanes.len == 1` gated on `MLX_SERVE_QWEN4_PLE_GPU_SOLO=1`).
/// Computes exact integer n-gram hash + table lookup + BF16 RNE decode for all `[sum_k lanes[k].ids.len]` tokens
/// in ONE Metal dispatch, returning `[1, total_tokens, n_heads * dim]` bf16 (or `null` for CPU fallback).
pub fn gatherBatchGpu(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    lanes: []const TreeGatherLane,
    s: Stream,
) !?Array {
    return ple_gpu.gatherBatchGpu(allocator, hash, table, lanes, s);
}

extern "c" fn _mlx_array_is_row_contiguous(res: *bool, arr: mlx.mlx_array) c_int;

inline fn isRowContiguous(arr: Array) bool {
    if (kit.quicksilver_bridge.hookArrayIsRowContiguous(arr)) |rc| return rc;
    var ok = false;
    return _mlx_array_is_row_contiguous(&ok, arr) == 0 and ok;
}

const ContigArr = struct {
    arr: Array,
    owned: bool,

    fn deinit(self: ContigArr) void {
        if (self.owned) _ = mlx.mlx_array_free(self.arr);
    }
};

fn ensureRowContiguous(arr: Array, s: Stream) !ContigArr {
    if (isRowContiguous(arr)) return .{ .arr = arr, .owned = false };
    var contig = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, arr, false, s));
    return .{ .arr = contig, .owned = true };
}

var g_ple_fused_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled(default), 2=disabled('0')
var g_ple_fast_gather_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_ple_gpu_v2_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_ple_fuse_conv_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=enabled('1'), 2=disabled(default)
var g_ple_prefill_prewarmed: std.atomic.Value(bool) = .init(false);

fn prefillPrewarmEnabled() bool {
    return if (std.c.getenv("MLX_SERVE_QWEN4_PREWARM_PREFILL")) |v| v[0] == '1' else false;
}

fn zeroArr(shape_slice: []const c_int, dt: mlx.mlx_dtype, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape_slice.ptr, shape_slice.len, dt, s));
    return out;
}

pub fn pleFusedEnabled() bool {
    const cached = g_ple_fused_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("MLX_SERVE_QWEN4_PLE_FUSED")) |v| v[0] != '0' else true;
    g_ple_fused_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn pleFastGatherEnabled() bool {
    const cached = g_ple_fast_gather_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_PLE_FAST_GATHER")) |v| v[0] == '1' else false;
    g_ple_fast_gather_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn pleGpuV2Enabled() bool {
    const cached = g_ple_gpu_v2_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_PLE_GPU_V2")) |v| v[0] == '1' else false;
    g_ple_gpu_v2_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn pleFuseConvEnabled() bool {
    const cached = g_ple_fuse_conv_flag.load(.monotonic);
    if (cached != 0) return cached == 1;
    const enabled = if (std.c.getenv("TNX_PLE_FUSE_CONV")) |v| v[0] == '1' else false;
    g_ple_fuse_conv_flag.store(if (enabled) 1 else 2, .monotonic);
    return enabled;
}

pub fn pleFastEnabled() bool {
    return ple_table.pleFastEnabled();
}

pub const GatherTiming = struct {
    hash_ns: i64 = 0,
    gather_ns: i64 = 0,
};

fn monoNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

const Array = cmm.Array;
const Stream = cmm.Stream;
const LinearWeight = h8l.LinearWeight;

pub const PleWeights = struct {
    key_proj: LinearWeight,
    value_proj: LinearWeight,
    joined_kv: ?LinearWeight = null, // [10240, 1024] joined key|value
    norm_key: Array, // [hc, hidden] bf16
    norm_query: Array, // [hc, hidden] bf16
    norm_conv: Array, // [hc, hidden] bf16
    conv_w: Array, // [hc*hidden, kernel, 1] bf16

    pub fn deinit(self: *PleWeights) void {
        self.key_proj.deinit();
        self.value_proj.deinit();
        if (self.joined_kv) |*jkv| jkv.deinit();
        cmm.freeArr(&self.norm_key);
        cmm.freeArr(&self.norm_query);
        cmm.freeArr(&self.norm_conv);
        cmm.freeArr(&self.conv_w);
    }
};

pub const PleSlotState = struct {
    prev: [ple_table.MAX_NGRAM_SIZE]u32 = @splat(0),
    prev_valid: bool = false,
    conv_state: Array = .{ .ctx = null },

    pub fn deinit(self: *PleSlotState) void {
        cmm.freeArr(&self.conv_state);
        self.prev_valid = false;
    }
};

fn prevOf(state: *const PleSlotState, eos: u32) [ple_table.MAX_NGRAM_SIZE]u32 {
    return if (state.prev_valid) state.prev else @splat(eos);
}

fn advancePrev(state: *PleSlotState, prev: [ple_table.MAX_NGRAM_SIZE]u32, ids: []const u32, ctx_len: usize) void {
    const n = ids.len;
    const tail_from: usize = if (n >= ctx_len) n - ctx_len else 0;
    var k: usize = 0;
    if (n < ctx_len) {
        for (0..ctx_len - n) |i| state.prev[i] = prev[n + i];
        k = ctx_len - n;
    }
    for (tail_from..n) |i| {
        state.prev[k] = ids[i];
        k += 1;
    }
    state.prev_valid = true;
}

/// Gather raw BF16 n-gram rows into a host buffer (`ids.len * n_heads * dim`), advancing `state.prev`,
/// optionally using the fused parallel fast gather path and recording hash/gather durations.
pub fn gatherEmbeddingHostTimed(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    state: *PleSlotState,
    ids: []const u32,
    fast_gather: bool,
    timing: ?*GatherTiming,
) ![]u16 {
    const ctx_len: usize = hash.ngram_size - 1;
    const nh: usize = hash.n_heads;
    const emb_dim: usize = @as(usize, table.dim) * nh;
    const prev = prevOf(state, hash.eos);

    const out_u16 = try allocator.alloc(u16, ids.len * emb_dim);
    errdefer allocator.free(out_u16);

    if (fast_gather) {
        const t0 = if (timing != null) monoNs() else 0;
        try table.gatherHashedBf16Parallel(allocator, hash, prev[0..ctx_len], ids, out_u16);
        if (timing) |tm| {
            tm.hash_ns = 0;
            tm.gather_ns = monoNs() - t0;
        }
        advancePrev(state, prev, ids, ctx_len);
        return out_u16;
    }

    const t0 = if (timing != null) monoNs() else 0;
    const rows = try allocator.alloc(i64, ids.len * nh);
    defer allocator.free(rows);
    hash.rowIds(prev[0..ctx_len], ids, rows);
    const t1 = if (timing != null) monoNs() else 0;
    try table.gatherBf16(rows, out_u16);
    if (timing) |tm| {
        const t2 = monoNs();
        tm.hash_ns = t1 - t0;
        tm.gather_ns = t2 - t1;
    }
    advancePrev(state, prev, ids, ctx_len);
    return out_u16;
}

/// Gather raw BF16 n-gram rows into a host buffer (`ids.len * n_heads * dim`), advancing `state.prev`.
pub fn gatherEmbeddingHost(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    state: *PleSlotState,
    ids: []const u32,
) ![]u16 {
    return gatherEmbeddingHostTimed(allocator, hash, table, state, ids, pleFastGatherEnabled(), null);
}

/// Gather n-gram PLE embeddings [B, S, n_heads * dim] bf16 and advance `state.prev`.
pub fn gatherEmbedding(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    state: *PleSlotState,
    ids: []const u32,
    batch: c_int,
    seq_len: c_int,
) !Array {
    const nh: usize = hash.n_heads;
    const emb_dim: usize = @as(usize, table.dim) * nh;
    const out_u16 = try gatherEmbeddingHost(allocator, hash, table, state, ids);
    defer allocator.free(out_u16);

    const shape = [_]c_int{ batch, seq_len, @intCast(emb_dim) };
    return mlx.mlx_array_new_data(out_u16.ptr, &shape, 3, .bfloat16);
}

/// Gather n-gram PLE embeddings [1, S, n_heads * dim] bf16 for a tree without mutating `state`.
pub fn gatherEmbeddingTree(
    allocator: std.mem.Allocator,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    state: *const PleSlotState,
    ids: []const u32,
    parents: []const i32,
    seq_len: c_int,
) !Array {
    std.debug.assert(ids.len == @as(usize, @intCast(seq_len)));
    std.debug.assert(parents.len == ids.len);
    const ctx_len: usize = hash.ngram_size - 1;
    const nh: usize = hash.n_heads;
    const emb_dim: usize = @as(usize, table.dim) * nh;

    const rows = try allocator.alloc(i64, ids.len * nh);
    defer allocator.free(rows);
    const prev_base = prevOf(state, hash.eos);

    for (0..ids.len) |t| {
        var node_prev: [ple_table.MAX_NGRAM_SIZE]u32 = @splat(0);
        var filled: usize = 0;
        var p: i32 = parents[t];
        while (p >= 0 and filled < ctx_len) {
            node_prev[ctx_len - 1 - filled] = ids[@intCast(p)];
            filled += 1;
            p = parents[@intCast(p)];
        }
        if (filled < ctx_len) {
            const need = ctx_len - filled;
            for (0..need) |j| node_prev[j] = prev_base[filled + j];
        }
        hash.rowIds(node_prev[0..ctx_len], ids[t .. t + 1], rows[t * nh ..][0..nh]);
    }

    const out_u16 = try allocator.alloc(u16, ids.len * emb_dim);
    defer allocator.free(out_u16);
    try table.gatherBf16(rows, out_u16);

    const shape = [_]c_int{ 1, seq_len, @intCast(emb_dim) };
    return mlx.mlx_array_new_data(out_u16.ptr, &shape, 3, .bfloat16);
}

/// Commit `state.prev` along the accepted tree `path` indices (oldest first).
pub fn advancePrevPath(state: *PleSlotState, eos: u32, ids: []const u32, path: []const i32, ctx_len: usize) void {
    var path_toks: [32]u32 = undefined;
    std.debug.assert(path.len <= path_toks.len);
    for (path, 0..) |idx, i| path_toks[i] = ids[@intCast(idx)];
    advancePrev(state, prevOf(state, eos), path_toks[0..path.len], ctx_len);
}

/// Build an MLX BF16 `[batch, seq_len, nh * dim]` array from a host BF16 buffer.
pub fn prebuildEmbArray(host_u16: []const u16, nh: usize, dim: u32, batch: c_int, seq_len: c_int) Array {
    const emb_dim: usize = @as(usize, dim) * nh;
    const shape = [_]c_int{ batch, seq_len, @intCast(emb_dim) };
    return mlx.mlx_array_new_data(host_u16.ptr, &shape, 3, .bfloat16);
}

/// Start an asynchronous PLE gather on `table`'s persistent `PleGatherPool` into a 16 KB-aligned
/// double-buffered `mmap` slot without spawning a thread.
pub fn startFastGatherAsync(
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    state: *const PleSlotState,
    ids: []const u32,
    do_timing: bool,
) !ple_table.PleGatherPool.AsyncHandle {
    const pool = try table.ensurePlePool();
    const prev = prevOf(state, hash.eos);
    const ctx_len: usize = hash.ngram_size - 1;
    return try pool.submitAsync(table.held, hash, prev[0..ctx_len], ids, table.dim, table.format, do_timing);
}

/// Advance `state.prev` after a fast async gather has completed.
pub fn advanceSlotPrev(state: *PleSlotState, eos: u32, ids: []const u32, ctx_len: usize) void {
    advancePrev(state, prevOf(state, eos), ids, ctx_len);
}

/// Wrap an `AsyncHandle`'s 16 KB page-aligned `mmap` slot as a zero-copy MLX BF16 `[batch, seq_len, nh * dim]`
/// array via `mlx_array_new_data_managed_payload`, padding to a 16 KB page boundary via zero-copy `mlx_slice`
/// when needed, and falling back cleanly to `mlx_array_new_data` if wrapping is unavailable.
pub fn prebuildEmbArrayZeroCopy(handle: *ple_table.PleGatherPool.AsyncHandle, batch: c_int, seq_len: c_int, s: Stream) !Array {
    handle.wait();
    const emb_dim: usize = @as(usize, handle.dim) * handle.n_heads;
    const shape = [_]c_int{ batch, seq_len, @intCast(emb_dim) };
    const n_tokens: usize = @intCast(batch * seq_len);
    const need_bytes: usize = n_tokens * emb_dim * 2;
    const page: usize = std.heap.pageSize();
    const row_bytes: usize = emb_dim * 2;
    const padded_bytes: usize = std.mem.alignForward(usize, @max(need_bytes, page), page);

    if (need_bytes > 0 and (need_bytes % page) == 0 and need_bytes <= handle.slot.mem.len) {
        const arr = mlx.mlx_array_new_data_managed_payload(
            handle.slot.mem.ptr,
            &shape,
            3,
            .bfloat16,
            handle.slot,
            ple_table.PleMmapSlot.onMlxRelease,
        );
        if (arr.ctx != null) {
            handle.slot_consumed = true;
            return arr;
        }
        // `out_u16` aliases the slot's mmap memory: copy it out BEFORE releasing the slot back to the
        // pool (a release lets a pool worker overwrite it, or unmaps it when the pool is gone).
        const copied = mlx.mlx_array_new_data(handle.out_u16.ptr, &shape, 3, .bfloat16);
        handle.slot.releaseIfNotFired();
        handle.slot_consumed = true;
        return copied;
    }

    if (batch == 1 and need_bytes > 0 and padded_bytes <= handle.slot.mem.len and row_bytes > 0 and (padded_bytes % row_bytes) == 0) {
        const padded_rows: c_int = @intCast(padded_bytes / row_bytes);
        const p_shape = [_]c_int{ padded_rows, @intCast(emb_dim) };
        const base_arr = mlx.mlx_array_new_data_managed_payload(
            handle.slot.mem.ptr,
            &p_shape,
            2,
            .bfloat16,
            handle.slot,
            ple_table.PleMmapSlot.onMlxRelease,
        );
        if (base_arr.ctx != null) {
            handle.slot_consumed = true;
            defer _ = mlx.mlx_array_free(base_arr);
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(
                &sliced,
                base_arr,
                &[_]c_int{ 0, 0 },
                2,
                &[_]c_int{ seq_len, @intCast(emb_dim) },
                2,
                &[_]c_int{ 1, 1 },
                2,
                s,
            ));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_reshape(&out, sliced, &shape, 3, s));
            return out;
        }
        // `out_u16` aliases the slot's mmap memory: copy it out BEFORE releasing the slot back to the
        // pool (a release lets a pool worker overwrite it, or unmaps it when the pool is gone).
        const copied = mlx.mlx_array_new_data(handle.out_u16.ptr, &shape, 3, .bfloat16);
        handle.slot.releaseIfNotFired();
        handle.slot_consumed = true;
        return copied;
    }

    const fallback = mlx.mlx_array_new_data(handle.out_u16.ptr, &shape, 3, .bfloat16);
    handle.slot.releaseUnused();
    handle.slot_consumed = true;
    return fallback;
}

/// Apply PLE layer residual injection (`stream + ple_addend`) from a prebuilt MLX BF16 array,
/// optionally folding a pending Layer-0 `hcWrite(prev_out, prev_inj)` on the V2 GPU path (or applying it first on fallback).
pub fn forwardWithEmbArrayPending(
    c: *const cfg_mod.Config,
    pw: *const PleWeights,
    state: *PleSlotState,
    stream: Array,
    emb: Array,
    prev_out_opt: ?Array,
    prev_inj_opt: ?Array,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const states = [_]*PleSlotState{state};
    return forwardWithEmb(c, pw, stream, emb, prev_out_opt, prev_inj_opt, &states, ones_hidden, batch, seq_len, s);
}

/// Apply PLE layer residual injection (`stream + ple_addend`) from a prebuilt MLX BF16 array.
pub fn forwardWithEmbArray(
    c: *const cfg_mod.Config,
    pw: *const PleWeights,
    state: *PleSlotState,
    stream: Array,
    emb: Array,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    return forwardWithEmbArrayPending(c, pw, state, stream, emb, null, null, ones_hidden, batch, seq_len, s);
}

/// Apply PLE layer residual injection (`stream + ple_addend`) from pre-gathered host BF16 rows.
pub fn forwardWithHostEmb(
    c: *const cfg_mod.Config,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    pw: *const PleWeights,
    state: *PleSlotState,
    stream: Array,
    host_u16: []const u16,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const emb = prebuildEmbArray(host_u16, hash.n_heads, table.dim, batch, seq_len);
    defer _ = mlx.mlx_array_free(emb);
    return forwardWithEmbArray(c, pw, state, stream, emb, ones_hidden, batch, seq_len, s);
}

/// Apply PLE layer residual injection (`stream + ple_addend`).
pub fn forward(
    allocator: std.mem.Allocator,
    c: *const cfg_mod.Config,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    pw: *const PleWeights,
    state: *PleSlotState,
    stream: Array,
    ids: []const u32,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    const host_u16 = try gatherEmbeddingHost(allocator, hash, table, state, ids);
    defer allocator.free(host_u16);
    return forwardWithHostEmb(c, hash, table, pw, state, stream, host_u16, ones_hidden, batch, seq_len, s);
}

/// Batched single-token PLE update over `B` independent slots (`stream: [1, B, hc * hidden]`).
pub fn forwardBatched(
    allocator: std.mem.Allocator,
    c: *const cfg_mod.Config,
    hash: *const ple_table.NgramHash,
    table: *const ple_table.EmbeddedBf16Table,
    pw: *const PleWeights,
    states: []*PleSlotState,
    stream: Array,
    ids: []const u32,
    ones_hidden: Array,
    s: Stream,
) !Array {
    const b_cnt = states.len;
    if (b_cnt == 0 or ids.len != b_cnt) return error.InvalidBatchSize;
    if (b_cnt == 1) {
        return forward(allocator, c, hash, table, pw, states[0], stream, ids, ones_hidden, 1, 1, s);
    }
    const hc: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const b_c: c_int = @intCast(b_cnt);

    var emb_cat: Array = .{ .ctx = null };
    defer cmm.freeArr(&emb_cat);

    const gpu_emb_opt: ?Array = if (b_cnt >= 2 and pleGpuGatherEnabled() and b_cnt <= 256) blk_gpu: {
        var glanes: [256]TreeGatherLane = undefined;
        const root_parent = [_]i32{-1};
        for (0..b_cnt) |bi| {
            glanes[bi] = treeGatherLaneOf(states[bi], ids[bi .. bi + 1], &root_parent);
        }
        break :blk_gpu try gatherBatchGpu(allocator, hash, table, glanes[0..b_cnt], s);
    } else null;

    if (gpu_emb_opt) |gpu_emb| {
        defer _ = mlx.mlx_array_free(gpu_emb);
        const emb_dim: c_int = @intCast(@as(usize, table.dim) * hash.n_heads);
        emb_cat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&emb_cat, gpu_emb, &[_]c_int{ b_c, 1, emb_dim }, 3, s));
        const ctx_len: usize = hash.ngram_size - 1;
        for (0..b_cnt) |bi| {
            advancePrev(states[bi], prevOf(states[bi], hash.eos), ids[bi .. bi + 1], ctx_len);
        }
    } else {
        const emb_rows = try allocator.alloc(Array, b_cnt);
        defer {
            for (emb_rows) |ea| {
                if (ea.ctx != null) _ = mlx.mlx_array_free(ea);
            }
            allocator.free(emb_rows);
        }
        @memset(emb_rows, .{ .ctx = null });
        for (0..b_cnt) |bi| {
            emb_rows[bi] = try gatherEmbedding(allocator, hash, table, states[bi], ids[bi .. bi + 1], 1, 1);
        }
        const evec = mlx.mlx_vector_array_new_data(emb_rows.ptr, emb_rows.len);
        defer _ = mlx.mlx_vector_array_free(evec);
        emb_cat = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&emb_cat, evec, 0, s)); // [B, 1, emb_dim]
    }

    var stream_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(stream_b);
    try mlx.check(mlx.mlx_reshape(&stream_b, stream, &[_]c_int{ b_c, 1, hc * hidden }, 3, s));

    const out_b = try forwardWithEmb(c, pw, stream_b, emb_cat, null, null, states, ones_hidden, b_c, 1, s);
    defer _ = mlx.mlx_array_free(out_b);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, out_b, &[_]c_int{ 1, b_c, hc * hidden }, 3, s));
    return out;
}

fn forwardWithEmb(
    c: *const cfg_mod.Config,
    pw: *const PleWeights,
    stream: Array,
    emb: Array,
    prev_out_opt: ?Array,
    prev_inj_opt: ?Array,
    states: []const *PleSlotState,
    ones_hidden: Array,
    batch: c_int,
    seq_len: c_int,
    s: Stream,
) !Array {
    if ((prev_out_opt != null) != (prev_inj_opt != null)) return error.TurboNaxBadShape;
    const has_write = prev_out_opt != null;

    const hc_cnt: c_int = @intCast(c.hc_count);
    const hidden: c_int = @intCast(c.hidden_size);
    const dilation: c_int = @intCast(c.ngram_size);
    const k_size: c_int = @intCast(c.ple_conv_kernel);
    const state_len: c_int = (k_size - 1) * dilation;
    const c_tot: c_int = hc_cnt * hidden;

    var emb_cache: h8l.ActCache = .{};
    defer emb_cache.deinit();

    const can_fused_common = mlx.streamIsGpu(s) and
        mlx.mlx_array_dtype(stream) == .bfloat16 and
        @rem(hidden, 256) == 0 and hidden >= 256 and hidden <= 4096 and
        hc_cnt >= 1 and hc_cnt <= 8 and k_size >= 1 and k_size <= 8;

    const write_bf16 = !has_write or (mlx.mlx_array_dtype(prev_out_opt.?) == .bfloat16 and mlx.mlx_array_dtype(prev_inj_opt.?) == .bfloat16);

    if (pleFuseConvEnabled() and
        can_fused_common and
        write_bf16 and
        batch == 1 and
        pw.joined_kv != null and
        k_size >= 2 and
        seq_len >= state_len and
        seq_len >= 64)
    {
        const stream_rc = try ensureRowContiguous(stream, s);
        defer stream_rc.deinit();

        var prev_out_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_out_rc.deinit();
        var prev_inj_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_inj_rc.deinit();
        var po_arg: ?Array = null;
        var pi_arg: ?Array = null;
        if (has_write) {
            prev_out_rc = try ensureRowContiguous(prev_out_opt.?, s);
            prev_inj_rc = try ensureRowContiguous(prev_inj_opt.?, s);
            po_arg = prev_out_rc.arr;
            pi_arg = prev_inj_rc.arr;
        }

        const j_out = try h8l.matmul(emb, &pw.joined_kv.?, &emb_cache, s);
        defer _ = mlx.mlx_array_free(j_out);

        var prev_state_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_state_rc.deinit();
        var prev_opt_fc: ?Array = null;
        if (states[0].conv_state.ctx != null) {
            prev_state_rc = try ensureRowContiguous(states[0].conv_state, s);
            prev_opt_fc = prev_state_rc.arr;
        }

        var fc = try tnx.qwen4.ple.pleGateNormConvAddV2(
            prev_opt_fc,
            j_out,
            stream_rc.arr,
            po_arg,
            pi_arg,
            pw.norm_key,
            pw.norm_query,
            pw.norm_conv,
            pw.conv_w,
            hc_cnt,
            hidden,
            batch,
            seq_len,
            k_size,
            dilation,
            c.rms_norm_eps,
            s,
        );
        defer fc.deinit();

        cmm.freeArr(&states[0].conv_state);
        states[0].conv_state = fc.new_state;
        fc.new_state = .{ .ctx = null };

        const out = fc.out;
        fc.out = .{ .ctx = null };
        return out;
    }

    if (pleGpuV2Enabled() and
        can_fused_common and
        write_bf16 and
        batch == 1 and
        pw.joined_kv != null and
        k_size >= 2 and
        seq_len >= state_len and
        seq_len >= 64)
    {
        const stream_rc = try ensureRowContiguous(stream, s);
        defer stream_rc.deinit();

        var prev_out_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_out_rc.deinit();
        var prev_inj_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_inj_rc.deinit();
        var po_arg: ?Array = null;
        var pi_arg: ?Array = null;
        if (has_write) {
            prev_out_rc = try ensureRowContiguous(prev_out_opt.?, s);
            prev_inj_rc = try ensureRowContiguous(prev_inj_opt.?, s);
            po_arg = prev_out_rc.arr;
            pi_arg = prev_inj_rc.arr;
        }

        const j_out = try h8l.matmul(emb, &pw.joined_kv.?, &emb_cache, s);
        defer _ = mlx.mlx_array_free(j_out);
        var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(
            j_out,
            stream_rc.arr,
            po_arg,
            pi_arg,
            pw.norm_key,
            pw.norm_query,
            pw.norm_conv,
            hc_cnt,
            hidden,
            batch,
            seq_len,
            c.rms_norm_eps,
            s,
        );
        defer gn2.deinit();

        var prev_state_rc: ContigArr = .{ .arr = .{ .ctx = null }, .owned = false };
        defer prev_state_rc.deinit();
        var prev_opt_v2: ?Array = null;
        if (states[0].conv_state.ctx != null) {
            prev_state_rc = try ensureRowContiguous(states[0].conv_state, s);
            prev_opt_v2 = prev_state_rc.arr;
        }

        var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(
            prev_opt_v2,
            gn2.gvn,
            gn2.gv,
            pw.conv_w,
            batch,
            seq_len,
            c_tot,
            k_size,
            dilation,
            s,
        );
        defer ca2.deinit();

        cmm.freeArr(&states[0].conv_state);
        states[0].conv_state = ca2.new_state;
        ca2.new_state = .{ .ctx = null };

        const out = ca2.out;
        ca2.out = .{ .ctx = null };
        return out;
    }

    var written_stream: Array = .{ .ctx = null };
    defer cmm.freeArr(&written_stream);
    var stream_eff = stream;
    if (has_write) {
        var inj4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inj4);
        try mlx.check(mlx.mlx_reshape(&inj4, prev_inj_opt.?, &[_]c_int{ batch, seq_len, hc_cnt, 1 }, 4, s));
        written_stream = try hc_mod.hcWrite(c, stream, prev_out_opt.?, inj4, batch, seq_len, s);
        stream_eff = written_stream;
    }

    if (pleFusedEnabled() and can_fused_common) {
        const stream_rc = try ensureRowContiguous(stream_eff, s);
        defer stream_rc.deinit();

        var gn = if (pw.joined_kv) |*jkv| blk_j: {
            const j_out = try h8l.matmul(emb, jkv, &emb_cache, s);
            defer _ = mlx.mlx_array_free(j_out);
            break :blk_j try tnx.qwen4.ple.pleGateNormJoined(j_out, stream_rc.arr, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden, batch, seq_len, c.rms_norm_eps, s);
        } else blk_sep: {
            const kr = try h8l.matmul(emb, &pw.key_proj, &emb_cache, s);
            defer _ = mlx.mlx_array_free(kr);
            const val = try h8l.matmul(emb, &pw.value_proj, &emb_cache, s);
            defer _ = mlx.mlx_array_free(val);
            break :blk_sep try tnx.qwen4.ple.pleGateNorm(kr, val, stream_rc.arr, pw.norm_key, pw.norm_query, pw.norm_conv, hc_cnt, hidden, batch, seq_len, c.rms_norm_eps, s);
        };
        defer gn.deinit();

        var prev_cat = mlx.mlx_array_new();
        defer cmm.freeArr(&prev_cat);
        var prev_opt: ?Array = null;
        if (batch == 1) {
            if (states[0].conv_state.ctx != null) prev_opt = states[0].conv_state;
        } else {
            var any_prev = false;
            const b_u: usize = @intCast(batch);
            for (0..b_u) |bi| {
                if (states[bi].conv_state.ctx != null) {
                    any_prev = true;
                    break;
                }
            }
            if (any_prev) {
                var zero_slot: Array = .{ .ctx = null };
                defer cmm.freeArr(&zero_slot);
                var prev_buf: [256]Array = @splat(.{ .ctx = null });
                if (b_u > prev_buf.len) return error.InvalidBatchSize;
                for (0..b_u) |bi| {
                    if (states[bi].conv_state.ctx != null) {
                        prev_buf[bi] = states[bi].conv_state;
                    } else {
                        if (zero_slot.ctx == null) {
                            zero_slot = mlx.mlx_array_new();
                            try mlx.check(mlx.mlx_zeros(&zero_slot, &[_]c_int{ 1, state_len, c_tot }, 3, .bfloat16, s));
                        }
                        prev_buf[bi] = zero_slot;
                    }
                }
                const pvec = mlx.mlx_vector_array_new_data(&prev_buf, b_u);
                defer _ = mlx.mlx_vector_array_free(pvec);
                try mlx.check(mlx.mlx_concatenate_axis(&prev_cat, pvec, 0, s));
                prev_opt = prev_cat;
            }
        }

        var ca = try tnx.qwen4.ple.pleDilatedConvAdd(prev_opt, gn.gvn, gn.gv, stream_rc.arr, pw.conv_w, batch, seq_len, c_tot, k_size, dilation, s);
        defer ca.deinit();

        if (batch == 1) {
            cmm.freeArr(&states[0].conv_state);
            states[0].conv_state = ca.new_state;
            ca.new_state = .{ .ctx = null };
        } else {
            const b_u: usize = @intCast(batch);
            for (0..b_u) |bi| {
                const b_i: c_int = @intCast(bi);
                var tail = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail);
                try mlx.check(mlx.mlx_slice(&tail, ca.new_state, &[_]c_int{ b_i, 0, 0 }, 3, &[_]c_int{ b_i + 1, state_len, c_tot }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                var owned = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(owned);
                try mlx.check(mlx.mlx_contiguous(&owned, tail, true, s));
                cmm.freeArr(&states[bi].conv_state);
                states[bi].conv_state = owned;
            }
        }
        const out = ca.out;
        ca.out = .{ .ctx = null };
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
    const query4 = try cmm.hcGroupNorm(stream_eff, pw.norm_query, ones_hidden, hc_cnt, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(query4);

    var kq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kq);
    try mlx.check(mlx.mlx_multiply(&kq, key4, query4, s));
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    try mlx.check(mlx.mlx_sum_axis(&gate, kq, -1, true, s)); // [B, S, hc, 1]

    const gate_dt = mlx.mlx_array_dtype(gate);
    const inv_sqrt_h = try cmm.scalarOf(1.0 / @sqrt(@as(f32, @floatFromInt(hidden))), gate_dt, s);
    defer _ = mlx.mlx_array_free(inv_sqrt_h);
    var gate_sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_sc);
    try mlx.check(mlx.mlx_multiply(&gate_sc, gate, inv_sqrt_h, s));

    // sqrt(max(|g|, 1e-6)) * sign(g) -> sigmoid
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
    const flat_shape = [_]c_int{ batch, seq_len, c_tot };
    var gv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gv);
    try mlx.check(mlx.mlx_reshape(&gv, gv4, &flat_shape, 3, s));

    const gvn4 = try cmm.hcGroupNorm(gv, pw.norm_conv, ones_hidden, hc_cnt, hidden, c.rms_norm_eps, batch, seq_len, s);
    defer _ = mlx.mlx_array_free(gvn4);
    var gvn = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gvn);
    try mlx.check(mlx.mlx_reshape(&gvn, gvn4, &flat_shape, 3, s));

    var prev_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_state);
    if (batch == 1) {
        if (states[0].conv_state.ctx != null) {
            try mlx.check(mlx.mlx_array_set(&prev_state, states[0].conv_state));
        } else {
            try mlx.check(mlx.mlx_zeros(&prev_state, &[_]c_int{ 1, state_len, c_tot }, 3, .bfloat16, s));
        }
    } else {
        var zero_slot: Array = .{ .ctx = null };
        defer cmm.freeArr(&zero_slot);
        var prev_buf: [256]Array = @splat(.{ .ctx = null });
        const b_u: usize = @intCast(batch);
        if (b_u > prev_buf.len) return error.InvalidBatchSize;
        for (0..b_u) |bi| {
            if (states[bi].conv_state.ctx != null) {
                prev_buf[bi] = states[bi].conv_state;
            } else {
                if (zero_slot.ctx == null) {
                    zero_slot = mlx.mlx_array_new();
                    try mlx.check(mlx.mlx_zeros(&zero_slot, &[_]c_int{ 1, state_len, c_tot }, 3, .bfloat16, s));
                }
                prev_buf[bi] = zero_slot;
            }
        }
        const pvec = mlx.mlx_vector_array_new_data(&prev_buf, b_u);
        defer _ = mlx.mlx_vector_array_free(pvec);
        try mlx.check(mlx.mlx_concatenate_axis(&prev_state, pvec, 0, s));
    }

    const parts = [_]Array{ prev_state, gvn };
    const vec = mlx.mlx_vector_array_new_data(&parts, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, 1, s));

    var conv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv);
    try mlx.check(mlx.mlx_conv1d(&conv, cat, pw.conv_w, 1, 0, dilation, c_tot, s));
    const conv_act = try cmm.silu(conv, s);
    defer _ = mlx.mlx_array_free(conv_act);

    // Save materialized last `state_len` rows per slot so conv state does not pin the chunk buffer.
    {
        const total = state_len + seq_len;
        const b_u: usize = @intCast(batch);
        for (0..b_u) |bi| {
            const b_i: c_int = @intCast(bi);
            var tail = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(tail);
            try mlx.check(mlx.mlx_slice(&tail, cat, &[_]c_int{ b_i, total - state_len, 0 }, 3, &[_]c_int{ b_i + 1, total, c_tot }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            var owned = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(owned);
            try mlx.check(mlx.mlx_contiguous(&owned, tail, true, s));
            cmm.freeArr(&states[bi].conv_state);
            states[bi].conv_state = owned;
        }
    }

    var addend = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(addend);
    try mlx.check(mlx.mlx_add(&addend, gv, conv_act, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, stream_eff, addend, s));
    return out;
}

fn prewarmPlePrefill(s: Stream) !void {
    const seq_len: c_int = 64;
    const hc: c_int = 4;
    const hidden: c_int = 2048;
    const c_tot: c_int = hc * hidden; // 8192
    const jkv_n: c_int = 10240; // hc*hidden + hidden
    const k_size: c_int = 4;
    const dilation: c_int = 3;
    const eps: f32 = 1e-6;

    const emb = try zeroArr(&[_]c_int{ seq_len, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(emb);
    const fmt_2k = tnx.hint8Format(@intCast(hidden)) orelse return;
    var qx = try tnx.quantizeI8(emb, fmt_2k, .x, s);
    defer qx.deinit();

    const w_jkv = try zeroArr(&[_]c_int{ jkv_n, hidden }, .int8, s);
    defer _ = mlx.mlx_array_free(w_jkv);
    const ws_jkv = try zeroArr(&[_]c_int{ @divExact(hidden, 256), jkv_n }, .float32, s);
    defer _ = mlx.mlx_array_free(ws_jkv);

    var j_out: Array = .{ .ctx = null };
    defer cmm.freeArr(&j_out);
    var j_out_tail: Array = .{ .ctx = null };
    defer cmm.freeArr(&j_out_tail);
    const cfg_jkv_18k = tnx.blockConfigFor(fmt_2k, 18432, jkv_n, hidden);
    if (cfg_jkv_18k) |cfg_jkv| {
        j_out = try tnx.gemmI8Block(qx.q, w_jkv, qx.s, ws_jkv, cfg_jkv, .bfloat16, s);
    }
    if (tnx.blockConfigFor(fmt_2k, 1340, jkv_n, hidden)) |cfg_tail| {
        if (cfg_jkv_18k == null or !std.meta.eql(cfg_tail, cfg_jkv_18k.?)) {
            j_out_tail = try tnx.gemmI8Block(qx.q, w_jkv, qx.s, ws_jkv, cfg_tail, .bfloat16, s);
        }
    }

    const j_in = if (j_out.ctx != null) j_out else try zeroArr(&[_]c_int{ seq_len, jkv_n }, .bfloat16, s);
    defer if (j_out.ctx == null) {
        _ = mlx.mlx_array_free(j_in);
    };

    const stream_in = try zeroArr(&[_]c_int{ 1, seq_len, c_tot }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(stream_in);
    const norm_key = try zeroArr(&[_]c_int{ hc, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_key);
    const norm_query = try zeroArr(&[_]c_int{ hc, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_query);
    const norm_conv = try zeroArr(&[_]c_int{ hc, hidden }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_conv);
    const conv_w = try zeroArr(&[_]c_int{ c_tot, k_size, 1 }, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);

    var ev_buf: [14]Array = @splat(.{ .ctx = null });
    defer for (&ev_buf) |*a| cmm.freeArr(a);
    var ev_n: usize = 0;

    if (j_out_tail.ctx != null) {
        ev_buf[ev_n] = j_out_tail;
        j_out_tail = .{ .ctx = null };
        ev_n += 1;
    }

    // Actual Qwen4 joined_kv weight is [10240, 1024] (emb_dim = 1024).
    const emb_k1: c_int = 1024;
    if (tnx.hint8Format(@intCast(emb_k1))) |fmt_1k| {
        const emb_1k = try zeroArr(&[_]c_int{ seq_len, emb_k1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(emb_1k);
        var qx_1k = try tnx.quantizeI8(emb_1k, fmt_1k, .x, s);
        defer qx_1k.deinit();
        const w_jkv_1k = try zeroArr(&[_]c_int{ jkv_n, emb_k1 }, .int8, s);
        defer _ = mlx.mlx_array_free(w_jkv_1k);
        const ws_jkv_1k = try zeroArr(&[_]c_int{ @divExact(emb_k1, 256), jkv_n }, .float32, s);
        defer _ = mlx.mlx_array_free(ws_jkv_1k);
        const cfg_1k_18k = tnx.blockConfigFor(fmt_1k, 18432, jkv_n, emb_k1);
        if (cfg_1k_18k) |c1k| {
            ev_buf[ev_n] = try tnx.gemmI8Block(qx_1k.q, w_jkv_1k, qx_1k.s, ws_jkv_1k, c1k, .bfloat16, s);
            ev_n += 1;
        }
        if (tnx.blockConfigFor(fmt_1k, 1340, jkv_n, emb_k1)) |c1k_tail| {
            if (cfg_1k_18k == null or !std.meta.eql(c1k_tail, cfg_1k_18k.?)) {
                ev_buf[ev_n] = try tnx.gemmI8Block(qx_1k.q, w_jkv_1k, qx_1k.s, ws_jkv_1k, c1k_tail, .bfloat16, s);
                ev_n += 1;
            }
        }
    }

    if (pleFusedEnabled()) {
        var gn = try tnx.qwen4.ple.pleGateNormJoined(j_in, stream_in, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, s);
        defer gn.deinit();
        var ca = try tnx.qwen4.ple.pleDilatedConvAdd(null, gn.gvn, gn.gv, stream_in, conv_w, 1, seq_len, c_tot, k_size, dilation, s);
        defer ca.deinit();
        ev_buf[ev_n] = ca.out;
        ev_n += 1;
        ca.out = .{ .ctx = null };
        ev_buf[ev_n] = ca.new_state;
        ev_n += 1;
        ca.new_state = .{ .ctx = null };
    }

    if (pleFuseConvEnabled()) {
        const prev_out = try zeroArr(&[_]c_int{ 1, seq_len, hidden }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(prev_out);
        const prev_inj = try zeroArr(&[_]c_int{ 1, seq_len, hc, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(prev_inj);

        var fc_w = try tnx.qwen4.ple.pleGateNormConvAddV2(null, j_in, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, conv_w, hc, hidden, 1, seq_len, k_size, dilation, eps, s);
        defer fc_w.deinit();
        ev_buf[ev_n] = fc_w.out;
        ev_n += 1;
        fc_w.out = .{ .ctx = null };
        ev_buf[ev_n] = fc_w.new_state;
        ev_n += 1;
        fc_w.new_state = .{ .ctx = null };

        var fc_nw = try tnx.qwen4.ple.pleGateNormConvAddV2(null, j_in, stream_in, null, null, norm_key, norm_query, norm_conv, conv_w, hc, hidden, 1, seq_len, k_size, dilation, eps, s);
        defer fc_nw.deinit();
        ev_buf[ev_n] = fc_nw.out;
        ev_n += 1;
        fc_nw.out = .{ .ctx = null };
        ev_buf[ev_n] = fc_nw.new_state;
        ev_n += 1;
        fc_nw.new_state = .{ .ctx = null };
    } else if (pleGpuV2Enabled()) {
        const prev_out = try zeroArr(&[_]c_int{ 1, seq_len, hidden }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(prev_out);
        const prev_inj = try zeroArr(&[_]c_int{ 1, seq_len, hc, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(prev_inj);

        var gn2 = try tnx.qwen4.ple.pleGateNormJoinedV2(j_in, stream_in, prev_out, prev_inj, norm_key, norm_query, norm_conv, hc, hidden, 1, seq_len, eps, s);
        defer gn2.deinit();
        var ca2 = try tnx.qwen4.ple.pleDilatedConvAddV2(null, gn2.gvn, gn2.gv, conv_w, 1, seq_len, c_tot, k_size, dilation, s);
        defer ca2.deinit();
        ev_buf[ev_n] = ca2.out;
        ev_n += 1;
        ca2.out = .{ .ctx = null };
        ev_buf[ev_n] = ca2.new_state;
        ev_n += 1;
        ca2.new_state = .{ .ctx = null };
    }

    if (ev_n > 0) {
        const ev = mlx.mlx_vector_array_new_data(&ev_buf, ev_n);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));
    }
}

/// Prewarm PLE prefill `joined_kv` `gemmI8Block` (`M=18432`, `N=10240`, `K=2048`),
/// `pleGateNormJoined`, `pleDilatedConvAdd` (and V2 kernels when `TNX_PLE_GPU_V2=1`) during model load
/// when `MLX_SERVE_QWEN4_PREWARM_PREFILL=1`.
pub fn prewarmIfEnabled(s: Stream) void {
    if (!prefillPrewarmEnabled() or !mlx.streamIsGpu(s) or !tnx.nax()) return;
    if (g_ple_prefill_prewarmed.swap(true, .acq_rel)) return;
    prewarmPlePrefill(s) catch |e| {
        kit.log.warn("[qwen4_hint8] PLE prefill prewarm failed: {s}\n", .{@errorName(e)});
    };
}

// ── Branching-Tree PLE Dilated Conv + SiLU + Residual Add (0-ULP Bit-Exact to Eager) ──

/// Fill `[depths.len, k_size]` row-major `i32` tap indices into `concat(prev_state, gvn)`
/// (`0 .. state_len - 1` = `prev_state`, `state_len .. state_len + W - 1` = `gvn`),
/// matching eager branching-tree PLE conv (`mtp.pleVerifyLayer`) identically.
pub fn fillPleTreeTapIdx(
    depths: []const c_int,
    parents: []const i32,
    k_size: c_int,
    dilation: c_int,
    out: []i32,
) void {
    const wu: usize = depths.len;
    const ku: usize = @intCast(k_size);
    const state_len: c_int = (k_size - 1) * dilation;
    std.debug.assert(parents.len == wu and ku >= 1 and ku <= 8 and out.len >= wu * ku);
    for (0..wu) |r_idx| {
        const dr: c_int = depths[r_idx];
        for (0..ku) |tap_i| {
            const dist: c_int = (@as(c_int, @intCast(ku - 1 - tap_i))) * dilation;
            if (dr >= dist) {
                var anc_i: i32 = @intCast(r_idx);
                var step_rem: c_int = dist;
                while (step_rem > 0) : (step_rem -= 1) anc_i = parents[@intCast(anc_i)];
                out[r_idx * ku + tap_i] = state_len + anc_i;
            } else {
                out[r_idx * ku + tap_i] = state_len - (dist - dr);
            }
        }
    }
}

const PLE_TREE_CONV_HDR_NOPREV: [:0]const u8 =
    \\#define HAS_PREV 0
    \\static inline bfloat q4_ple_mlx_sigmoid_bf(bfloat x) {
    \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0) ? y : 1 - y;
    \\}
    \\
;

const PLE_TREE_CONV_HDR_PREV: [:0]const u8 =
    \\#define HAS_PREV 1
    \\static inline bfloat q4_ple_mlx_sigmoid_bf(bfloat x) {
    \\  auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    \\  return (x < 0) ? y : 1 - y;
    \\}
    \\
;

// Single-dispatch branching-tree PLE dilated conv + SiLU + gv + stream residual add (`B=1`).
// Arithmetic order matches eager `mtp.pleVerifyLayer` (`mlx_multiply` + `mlx_sum_axis(axis=1)`
// `col_reduce_small` + `mlx_astype(bf16)` + `cmm.silu` + `mlx_add` + `mlx_add`) 0-ULP bit-for-bit:
//   - `#pragma clang fp contract(off)` and `#pragma clang fp reassociate(off)` prevent FMA contraction and reassociation
//   - sequential non-FMA FP32 accumulation `acc = (float(xv) * float(w)) + acc` for `k = 0..K_SIZE-1`
//   - exact MLX `Sigmoid<bfloat>` (`q4_ple_mlx_sigmoid_bf`) + `bfloat` mul & adds
//   - direct subscripting on small `tap_idx` array (zero `const device T*` pointer casts).
const PLE_TREE_CONV_SOURCE: [*:0]const u8 =
    \\#pragma clang fp contract(off)
    \\#pragma clang fp reassociate(off)
    \\static_assert((C_TOT % 4) == 0, "C_TOT must be a multiple of 4");
    \\static_assert(K_SIZE >= 1 && K_SIZE <= 8, "K_SIZE must be 1..8");
    \\
    \\const int c0 = (int(threadgroup_position_in_grid.x) * 256 + int(thread_position_in_threadgroup.x)) * 4;
    \\if (c0 >= C_TOT) return;
    \\
    \\const int t = int(threadgroup_position_in_grid.y);
    \\const int s_len = gvn_shape[1];
    \\if (t >= s_len) return;
    \\
    \\float cw[4][K_SIZE];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 4; ++r) {
    \\  const size_t w_base = size_t(c0 + r) * size_t(K_SIZE);
    \\#pragma clang loop unroll(full)
    \\  for (int k = 0; k < K_SIZE; ++k) cw[r][k] = float(conv_w[w_base + size_t(k)]);
    \\}
    \\
    \\float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    \\#pragma clang loop unroll(full)
    \\for (int k = 0; k < K_SIZE; ++k) {
    \\  const int idx = tap_idx[size_t(t) * size_t(K_SIZE) + size_t(k)];
    \\  vec<bfloat, 4> xv;
    \\  if (idx < STATE_LEN) {
    \\#if HAS_PREV != 0
    \\    const size_t p_off = size_t(idx) * size_t(C_TOT) + size_t(c0);
    \\    xv = *(const device vec<bfloat, 4>*)(prev_state + p_off);
    \\#else
    \\    xv = vec<bfloat, 4>(bfloat(0.0f));
    \\#endif
    \\  } else {
    \\    const int g_t = idx - STATE_LEN;
    \\    const size_t g_off = size_t(g_t) * size_t(C_TOT) + size_t(c0);
    \\    xv = *(const device vec<bfloat, 4>*)(gvn + g_off);
    \\  }
    \\#pragma clang loop unroll(full)
    \\  for (int r = 0; r < 4; ++r) {
    \\    const float prod = float(xv[r]) * cw[r][k];
    \\    acc[r] = prod + acc[r];
    \\  }
    \\}
    \\
    \\const size_t row_off = size_t(t) * size_t(C_TOT) + size_t(c0);
    \\const vec<bfloat, 4> gv4 = *(const device vec<bfloat, 4>*)(gv + row_off);
    \\const vec<bfloat, 4> st4 = *(const device vec<bfloat, 4>*)(stream_in + row_off);
    \\vec<bfloat, 4> res4;
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < 4; ++r) {
    \\  const bfloat c_bf = bfloat(acc[r]);
    \\  const bfloat sig_bf = q4_ple_mlx_sigmoid_bf(c_bf);
    \\  const bfloat c_act = c_bf * sig_bf;
    \\  const bfloat addend = gv4[r] + c_act;
    \\  res4[r] = st4[r] + addend;
    \\}
    \\*(device vec<bfloat, 4>*)(out + row_off) = res4;
    \\
;

const ConvAddTreeCfgKey = struct {
    seq_len: c_int,
    c_tot: c_int,
    state_len: c_int,
    k_size: c_int,
    has_prev: bool,
};

var g_tree_conv_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
// Process-lifetime kernel handles created via `sdk_mlx_wrap.zig` / `metal_launch.mlx_fast_metal_kernel_new`.
// Capture-only invariant: `pleDilatedConvAddTree` is invoked inside `PrecompiledGraph` capture (and parity tests);
// when host `mlxlc` is bound, `metal_launch` pairs the host handle with a raw MLX kernel handle so
// `enterPgCapture()` routes `mlx_fast_metal_kernel_apply` through libmlx's CommandEncoder hooks cleanly.
var g_tree_conv_kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var g_tree_conv_cfgs: std.AutoHashMapUnmanaged(ConvAddTreeCfgKey, mlx.mlx_fast_metal_kernel_config) = .{};

fn getTreeConvAddKernel(has_prev: bool) !mlx.mlx_fast_metal_kernel {
    const k_idx: usize = @intFromBool(has_prev);
    _ = std.c.pthread_mutex_lock(&g_tree_conv_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_tree_conv_mu);
    if (g_tree_conv_kernels[k_idx]) |cached_k| return cached_k;
    const in_names = [_][*:0]const u8{ "prev_state", "gvn", "gv", "stream_in", "conv_w", "tap_idx" };
    const out_names = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(&in_names, in_names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&out_names, out_names.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k_new = mlx.mlx_fast_metal_kernel_new(
        if (has_prev) "qwen4_ple_dilated_conv_add_tree" else "qwen4_ple_dilated_conv_add_tree_noprev",
        iv,
        ov,
        PLE_TREE_CONV_SOURCE,
        if (has_prev) PLE_TREE_CONV_HDR_PREV.ptr else PLE_TREE_CONV_HDR_NOPREV.ptr,
        true,
        false,
    );
    if (k_new.ctx == null) return error.MetalKernelCompileFailed;
    g_tree_conv_kernels[k_idx] = k_new;
    return k_new;
}

/// Fused branching-tree PLE dilated conv1d + SiLU + `gv` + `stream_in` residual add (`B=1`).
/// `tap_idx` is a dynamic runtime `[seq_len, k_size]` int32 tensor (built by `fillPleTreeTapIdx`)
/// so all branching tree topologies of the same width `seq_len` share ONE compiled graph.
/// Capture-only `metal_launch` invariant: `g_tree_conv_kernels` holds process-lifetime handles whose
/// paired raw MLX kernel is recorded during `PrecompiledGraph` capture when host `mlxlc` is bound.
/// 0-ULP bit-for-bit identical to eager branching-tree PLE conv (`mtp.pleVerifyLayer`).
pub fn pleDilatedConvAddTree(
    prev_state_opt: ?Array,
    gvn: Array,
    gv: Array,
    stream_in: Array,
    conv_w: Array,
    tap_idx: Array,
    seq_len: c_int,
    c_tot: c_int,
    k_size: c_int,
    dilation: c_int,
    s: Stream,
) !Array {
    if (!mlx.streamIsGpu(s) or seq_len < 1 or c_tot < 4 or @rem(c_tot, 4) != 0 or k_size < 1 or k_size > 8 or dilation < 1) {
        return error.TurboNaxBadShape;
    }
    if (gvn.ctx == null or gv.ctx == null or stream_in.ctx == null or conv_w.ctx == null or tap_idx.ctx == null) {
        return error.TurboNaxBadShape;
    }
    if (mlx.mlx_array_dtype(gvn) != .bfloat16 or
        mlx.mlx_array_dtype(gv) != .bfloat16 or
        mlx.mlx_array_dtype(stream_in) != .bfloat16 or
        mlx.mlx_array_dtype(conv_w) != .bfloat16 or
        mlx.mlx_array_dtype(tap_idx) != .int32)
    {
        return error.TurboNaxBadShape;
    }
    const need_taps: usize = @as(usize, @intCast(seq_len)) * @as(usize, @intCast(k_size));
    if (mlx.mlx_array_size(tap_idx) < need_taps) {
        return error.TurboNaxBadShape;
    }
    const state_len: c_int = (k_size - 1) * dilation;
    if (prev_state_opt) |ps| {
        if (ps.ctx == null or mlx.mlx_array_dtype(ps) != .bfloat16) return error.TurboNaxBadShape;
        const psh = mlx.getShape(ps);
        if (psh.len != 3 or psh[0] != 1 or psh[1] != state_len or psh[2] != c_tot) {
            return error.TurboNaxBadShape;
        }
    }
    const has_prev = prev_state_opt != null;
    const kern = try getTreeConvAddKernel(has_prev);
    const cfg_key: ConvAddTreeCfgKey = .{
        .seq_len = seq_len,
        .c_tot = c_tot,
        .state_len = state_len,
        .k_size = k_size,
        .has_prev = has_prev,
    };
    _ = std.c.pthread_mutex_lock(&g_tree_conv_mu);
    const cfg = g_tree_conv_cfgs.get(cfg_key) orelse blk_cfg: {
        const k_cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer {
            _ = mlx.mlx_fast_metal_kernel_config_free(k_cfg);
            _ = std.c.pthread_mutex_unlock(&g_tree_conv_mu);
        }
        const out_sh = [_]c_int{ 1, seq_len, c_tot };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(k_cfg, &out_sh, 3, .bfloat16));
        const n_c4 = @divExact(c_tot, 4);
        const n_tg_x = @divTrunc(n_c4 + 255, 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(k_cfg, n_tg_x * 256, seq_len, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(k_cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(k_cfg, "C_TOT", c_tot));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(k_cfg, "STATE_LEN", state_len));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(k_cfg, "K_SIZE", k_size));
        try g_tree_conv_cfgs.put(std.heap.c_allocator, cfg_key, k_cfg);
        break :blk_cfg k_cfg;
    };
    _ = std.c.pthread_mutex_unlock(&g_tree_conv_mu);

    const prev_in = prev_state_opt orelse gvn;
    const ins = [_]Array{ prev_in, gvn, gv, stream_in, conv_w, tap_idx };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out_arr = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_arr);
    try mlx.check(mlx.mlx_vector_array_get(&out_arr, ov, 0));
    return out_arr;
}

test "qwen4_hint8: fillPleTreeTapIdx matches dilated ancestor walk for linear and branching trees" {
    const testing = std.testing;
    // Branching tree W=8:
    //   0 (d=0, p=-1) -> 1 (d=1, p=0), 2 (d=1, p=0)
    //   1 -> 3 (d=2, p=1), 4 (d=2, p=1)
    //   2 -> 5 (d=2, p=2)
    //   3 -> 6 (d=3, p=3)
    //   5 -> 7 (d=3, p=5)
    // k_size=4, dilation=3 => state_len=9, dists = [9, 6, 3, 0]
    const depths = [_]c_int{ 0, 1, 1, 2, 2, 2, 3, 3 };
    const parents = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 5 };
    var taps: [8 * 4]i32 = undefined;
    fillPleTreeTapIdx(&depths, &parents, 4, 3, &taps);

    // Node 0 (d=0): dists 9,6,3 -> prev[0], prev[3], prev[6]; dist 0 -> state_len + 0 = 9
    try testing.expectEqualSlices(i32, &[_]i32{ 0, 3, 6, 9 }, taps[0..4]);
    // Node 1 (d=1): dists 9,6,3 -> prev[1], prev[4], prev[7]; dist 0 -> state_len + 1 = 10
    try testing.expectEqualSlices(i32, &[_]i32{ 1, 4, 7, 10 }, taps[4..8]);
    // Node 6 (d=3): dist 9 -> prev[3], dist 6 -> prev[6], dist 3 -> anc(6,3)=0 -> 9, dist 0 -> 9+6=15
    try testing.expectEqualSlices(i32, &[_]i32{ 3, 6, 9, 15 }, taps[24..28]);
    // Node 7 (d=3): dist 9 -> prev[3], dist 6 -> prev[6], dist 3 -> anc(7,3)=0 -> 9, dist 0 -> 9+7=16
    try testing.expectEqualSlices(i32, &[_]i32{ 3, 6, 9, 16 }, taps[28..32]);

    // Deep branching tree with depth 7: 0->1->2->3->4->5->6->7 (and fork 1->8->9->10->11)
    // Node 7 (d=7): dist 9 -> prev[7], dist 6 -> anc(7,6)=1 -> 10, dist 3 -> anc(7,3)=4 -> 13, dist 0 -> 16
    const deep_d = [_]c_int{ 0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5 };
    const deep_p = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 1, 8, 9, 10 };
    var deep_taps: [12 * 4]i32 = undefined;
    fillPleTreeTapIdx(&deep_d, &deep_p, 4, 3, &deep_taps);
    try testing.expectEqualSlices(i32, &[_]i32{ 7, 10, 13, 16 }, deep_taps[7 * 4 ..][0..4]);
    // Node 11 (d=5, path 0->1->8->9->10->11): dist 9 -> prev[5], dist 6 -> prev[8], dist 3 -> anc(11,3)=8 -> 17, dist 0 -> 20
    try testing.expectEqualSlices(i32, &[_]i32{ 5, 8, 17, 20 }, deep_taps[11 * 4 ..][0..4]);
}
