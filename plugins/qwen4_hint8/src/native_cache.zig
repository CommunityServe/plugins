//! Quicksilver-native `abi.CacheOps` implementation (`NativeSlotCache` + `ops`).
//!
//! Owns per-slot KV caches and per-layer GDN/SSM/speculative states natively via `kit.mlx`
//! (`sdk_mlx_wrap.zig` -> Quicksilver `qs.Buffer`), so `qwen4_hint8` never calls `mlx-serve`'s
//! host `libmlx` KV/SSM cache.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const cmm = @import("common.zig");

const Array = cmm.Array;
const Stream = cmm.Stream;

/// Number of `abi.StateSlot` variants (covers `.conv`, `.ssm`, `.conv_input`, `.state_seq`,
/// `.state_in`, `.prework_k`, `.prework_v`, `.prework_gb`, and any future ABI slots).
pub const state_slot_count: usize = blk: {
    var m: usize = 0;
    for (std.enums.values(abi.StateSlot)) |v| {
        const idx: usize = @intFromEnum(v) + 1;
        if (idx > m) m = idx;
    }
    break :blk m;
};

/// Minimum pre-allocated KV token capacity per full-attention layer.
pub const min_kv_cap: u64 = 256;
/// Above 256K tokens, grow linearly in 256K-token steps (4× fewer copies to 1M vs 64K steps,
/// and exact `1_048_576` still fits cleanly with zero overshoot).
pub const linear_growth_threshold: u64 = 262_144;
pub const linear_growth_step: u64 = 262_144;
/// Decode headroom tokens reserved when growing at or above 64K so exact power-of-2 / 256K
/// prompts (e.g. 64K, 256K, 512K) never stall Decode Token #1 with a multi-GiB KV reallocation.
pub const long_ctx_decode_headroom: u64 = 4096;

/// Compute next KV axis-2 capacity for a requested length `need`.
/// - Geometric power-of-2 doubling from `256` up to `262_144`.
/// - Linear `262_144`-token increments above `262_144` (so `1_048_576` fits cleanly with zero overshoot).
pub fn nextCapacity(cur_cap: u64, need: u64) u64 {
    if (need <= cur_cap) return cur_cap;
    if (need <= linear_growth_threshold) {
        var cap: u64 = @max(min_kv_cap, cur_cap);
        while (cap < need) {
            const doubled = cap *| 2;
            cap = if (doubled > linear_growth_threshold) linear_growth_threshold else doubled;
        }
        return cap;
    }
    const max_aligned = std.math.maxInt(u64) - (linear_growth_step - 1);
    if (need > max_aligned) return need;
    return std.mem.alignForward(u64, need, linear_growth_step);
}

/// Per-layer KV buffer and recurrent/speculative state storage inside a `NativeSlotCache`.
pub const LayerState = struct {
    /// Pre-allocated dense key buffer `[1, kv_h, cap, hd]`.
    k_buf: Array = .{ .ctx = null },
    /// Pre-allocated dense value buffer `[1, kv_h, cap, v_hd]`.
    v_buf: Array = .{ .ctx = null },
    /// Logical token count appended from position 0 (including rows dropped by a sliding ring).
    len: u64 = 0,
    /// Resident token count stored in `k_buf[0..stored]` / `v_buf[0..stored]` (`== len` unless ring-bounded).
    stored: u64 = 0,
    /// Allocated token capacity along axis 2 of `k_buf` and `v_buf`.
    cap: u64 = 0,
    kv_h: c_int = 0,
    hd: c_int = 0,
    v_hd: c_int = 0,
    dtype: mlx.mlx_dtype = .bfloat16,
    v_dtype: mlx.mlx_dtype = .bfloat16,
    /// Recurrent / linear / verify rollback states indexed by `@intFromEnum(abi.StateSlot)`.
    states: [state_slot_count]Array = @splat(.{ .ctx = null }),

    pub fn freeKv(self: *LayerState) void {
        cmm.freeArr(&self.k_buf);
        cmm.freeArr(&self.v_buf);
        self.len = 0;
        self.stored = 0;
        self.cap = 0;
        self.kv_h = 0;
        self.hd = 0;
        self.v_hd = 0;
    }

    pub fn freeStates(self: *LayerState) void {
        for (&self.states) |*st| cmm.freeArr(st);
    }

    pub fn reset(self: *LayerState) void {
        self.freeKv();
        self.freeStates();
    }

    pub fn resetKeepCapacity(self: *LayerState) void {
        self.len = 0;
        self.stored = 0;
        self.freeStates();
    }

    pub fn truncate(self: *LayerState, new_len: u64) void {
        if (new_len < self.len) {
            const drop = self.len - new_len;
            self.len = new_len;
            self.stored = if (drop >= self.stored) 0 else self.stored - drop;
        }
    }
};

/// Per-slot native KV and recurrent/SSM state container implementing `abi.CacheOps`.
pub const NativeSlotCache = struct {
    allocator: std.mem.Allocator,
    num_layers: usize,
    layers: []LayerState,

    /// Convenience alias to the `abi.CacheOps` vtable (`&NativeSlotCache.ops`).
    pub const ops: abi.CacheOps = native_ops;

    pub fn init(allocator: std.mem.Allocator, num_layers: usize) !*NativeSlotCache {
        const self = try allocator.create(NativeSlotCache);
        errdefer allocator.destroy(self);
        const layers = try allocator.alloc(LayerState, num_layers);
        @memset(layers, .{});
        self.* = .{
            .allocator = allocator,
            .num_layers = num_layers,
            .layers = layers,
        };
        return self;
    }

    /// Resets every layer cleanly: drops all KV buffers and recurrent states and zeros lengths.
    pub fn reset(self: *NativeSlotCache) void {
        for (self.layers) |*lay| lay.reset();
    }

    /// Resets logical lengths to 0 and frees recurrent states while retaining allocated KV buffers.
    pub fn resetKeepCapacity(self: *NativeSlotCache) void {
        for (self.layers) |*lay| lay.resetKeepCapacity();
    }

    /// Truncates every layer's logical KV length down to `min(len, new_len)`.
    pub fn truncate(self: *NativeSlotCache, new_len: u64) void {
        for (self.layers) |*lay| lay.truncate(new_len);
    }

    /// Truncates a single layer's logical KV length down to `min(len, new_len)`.
    pub fn truncateLayer(self: *NativeSlotCache, layer: u32, new_len: u64) void {
        if (layer < self.layers.len) {
            self.layers[layer].truncate(new_len);
        }
    }

    /// Total resident GPU buffer bytes owned across all layers (KV + linear/SSM states).
    pub fn residentBytes(self: *const NativeSlotCache) u64 {
        var total: u64 = 0;
        for (self.layers) |lay| {
            total += cmm.arrayNbytes(lay.k_buf);
            total += cmm.arrayNbytes(lay.v_buf);
            for (lay.states) |st| {
                total += cmm.arrayNbytes(st);
            }
        }
        return total;
    }

    /// Frees all owned `mlx_array` buffers, the layer slice, and `self`.
    pub fn deinit(self: *NativeSlotCache) void {
        for (self.layers) |*lay| lay.reset();
        const alloc = self.allocator;
        alloc.free(self.layers);
        alloc.destroy(self);
    }

    pub fn handle(self: *NativeSlotCache) abi.Handle {
        return @ptrCast(self);
    }
};

/// Top-level `abi.CacheOps` vtable for `NativeSlotCache`.
pub const ops: abi.CacheOps = native_ops;

/// Named alias for `ops` (`abi.CacheOps` vtable).
pub const NativeCacheOps: abi.CacheOps = native_ops;

const native_ops: abi.CacheOps = blk: {
    var table: abi.CacheOps = .{
        .size = @sizeOf(abi.CacheOps),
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
        .sdk_slots = false,
    };
    if (@hasField(abi.CacheOps, "checkpoint")) {
        table.checkpoint = null;
    }
    if (@hasField(abi.CacheOps, "append_spans")) {
        table.append_spans = &opAppendSpans;
    }
    break :blk table;
};

// ── Internal helpers ────────────────────────────────────────────────────────

fn cacheOf(h: abi.Handle) ?*NativeSlotCache {
    const ptr = h orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn layerOf(h: abi.Handle, layer: u32) !*LayerState {
    const cache = cacheOf(h) orelse return error.NullCacheHandle;
    if (layer >= cache.layers.len) return error.LayerOutOfRange;
    return &cache.layers[layer];
}

fn stateBatchAxis(slot: abi.StateSlot) c_int {
    return if (slot == .state_seq) 1 else 0;
}

fn verdictFromError(err: anyerror) abi.Verdict {
    return abi.Verdict.named(.failed, @errorName(err));
}

fn writeKvView(out: *abi.KvView, k: Array, v: Array, owned: bool, cap: u32) void {
    const full: abi.KvView = .{
        .size = @sizeOf(abi.KvView),
        .k = .{ .ctx = k.ctx },
        .v = .{ .ctx = v.ctx },
        .owned = owned,
        .capacity = cap,
    };
    const out_sz = out.size;
    if (out_sz == 0 or out_sz >= @sizeOf(abi.KvView)) {
        out.* = full;
    } else {
        const n = @min(@as(usize, out_sz), @sizeOf(abi.KvView));
        @memcpy(@as([*]u8, @ptrCast(out))[0..n], std.mem.asBytes(&full)[0..n]);
        out.size = out_sz;
    }
}

inline fn useInplaceSliceUpdate() bool {
    if (comptime @hasDecl(mlx, "mlx_slice_update_inplace") and @hasDecl(mlx, "hasSliceUpdateInplace")) {
        return mlx.hasSliceUpdateInplace();
    }
    return false;
}

fn ensureCapacity(
    lay: *LayerState,
    kv_h: c_int,
    k_hd: c_int,
    v_hd: c_int,
    k_dt: mlx.mlx_dtype,
    v_dt: mlx.mlx_dtype,
    need: u64,
    cap_limit: u64,
    s: Stream,
) !void {
    if (lay.k_buf.ctx != null) {
        const geom_match = (lay.kv_h == kv_h and
            lay.hd == k_hd and
            lay.v_hd == v_hd and
            lay.dtype == k_dt and
            lay.v_dtype == v_dt);
        if (!geom_match) {
            if (lay.stored != 0) return error.KvGeometryMismatch;
            cmm.freeArr(&lay.k_buf);
            cmm.freeArr(&lay.v_buf);
            lay.cap = 0;
        }
    }
    // Reserve decode headroom at/above 64K (capped at 1M when `need <= 1M` so exact 1M stays
    // in the 1 GiB pooled slab class) so exact 64K/128K/256K/512K prompts grow during prefill
    // instead of stalling Decode Token #1 with a multi-GiB KV copy.
    const eff_need: u64 = if (cap_limit == 0 and need >= 65_536 and need <= 1_048_576)
        @min(@as(u64, 1_048_576), need + long_ctx_decode_headroom)
    else
        need;
    if (lay.k_buf.ctx != null and eff_need <= lay.cap) return;

    var new_cap = nextCapacity(lay.cap, eff_need);
    if (cap_limit > 0 and new_cap > cap_limit and cap_limit >= need) {
        new_cap = cap_limit;
    }
    const cap_c = std.math.cast(c_int, new_cap) orelse return error.KvCapacityOverflow;

    // `buildView` strictly slices `[0..lay.stored]` and `appendDense`/`appendRingInto` overwrite
    // `[lay.stored..new_stored]` before advancing `stored`, so uninitialized `mlx_empty` avoids
    // redundant multi-GiB GPU zero-fills on long-context KV growth (falls back to `mlx_zeros`
    // when running on Stock MLX).
    const k_shape = [_]c_int{ 1, kv_h, cap_c, k_hd };
    var new_k = mlx.mlx_array_new();
    errdefer cmm.freeArr(&new_k);
    if (comptime @hasDecl(mlx, "mlx_empty")) {
        try mlx.check(mlx.mlx_empty(&new_k, &k_shape, 4, k_dt, s));
    } else {
        try mlx.check(mlx.mlx_zeros(&new_k, &k_shape, 4, k_dt, s));
    }

    const v_shape = [_]c_int{ 1, kv_h, cap_c, v_hd };
    var new_v = mlx.mlx_array_new();
    errdefer cmm.freeArr(&new_v);
    if (comptime @hasDecl(mlx, "mlx_empty")) {
        try mlx.check(mlx.mlx_empty(&new_v, &v_shape, 4, v_dt, s));
    } else {
        try mlx.check(mlx.mlx_zeros(&new_v, &v_shape, 4, v_dt, s));
    }

    if (lay.stored > 0 and lay.k_buf.ctx != null and lay.v_buf.ctx != null) {
        const stored_c = std.math.cast(c_int, lay.stored) orelse return error.KvCapacityOverflow;
        const start0 = [_]c_int{ 0, 0, 0, 0 };
        const st4 = [_]c_int{ 1, 1, 1, 1 };

        const k_stop = [_]c_int{ 1, kv_h, stored_c, k_hd };
        var old_k = mlx.mlx_array_new();
        defer cmm.freeArr(&old_k);
        try mlx.check(mlx.mlx_slice(&old_k, lay.k_buf, &start0, 4, &k_stop, 4, &st4, 4, s));
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
            if (useInplaceSliceUpdate()) {
                try mlx.check(mlx.mlx_slice_update_inplace(new_k, old_k, &start0, 4, &k_stop, 4, &st4, 4, s));
            } else {
                var upd_k = mlx.mlx_array_new();
                errdefer cmm.freeArr(&upd_k);
                try mlx.check(mlx.mlx_slice_update(&upd_k, new_k, old_k, &start0, 4, &k_stop, 4, &st4, 4, s));
                cmm.freeArr(&new_k);
                new_k = upd_k;
            }
        } else {
            var upd_k = mlx.mlx_array_new();
            errdefer cmm.freeArr(&upd_k);
            try mlx.check(mlx.mlx_slice_update(&upd_k, new_k, old_k, &start0, 4, &k_stop, 4, &st4, 4, s));
            cmm.freeArr(&new_k);
            new_k = upd_k;
        }

        const v_stop = [_]c_int{ 1, kv_h, stored_c, v_hd };
        var old_v = mlx.mlx_array_new();
        defer cmm.freeArr(&old_v);
        try mlx.check(mlx.mlx_slice(&old_v, lay.v_buf, &start0, 4, &v_stop, 4, &st4, 4, s));
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
            if (useInplaceSliceUpdate()) {
                try mlx.check(mlx.mlx_slice_update_inplace(new_v, old_v, &start0, 4, &v_stop, 4, &st4, 4, s));
            } else {
                var upd_v = mlx.mlx_array_new();
                errdefer cmm.freeArr(&upd_v);
                try mlx.check(mlx.mlx_slice_update(&upd_v, new_v, old_v, &start0, 4, &v_stop, 4, &st4, 4, s));
                cmm.freeArr(&new_v);
                new_v = upd_v;
            }
        } else {
            var upd_v = mlx.mlx_array_new();
            errdefer cmm.freeArr(&upd_v);
            try mlx.check(mlx.mlx_slice_update(&upd_v, new_v, old_v, &start0, 4, &v_stop, 4, &st4, 4, s));
            cmm.freeArr(&new_v);
            new_v = upd_v;
        }
    }

    cmm.freeArr(&lay.k_buf);
    cmm.freeArr(&lay.v_buf);
    lay.k_buf = new_k;
    lay.v_buf = new_v;
    lay.cap = new_cap;
    lay.kv_h = kv_h;
    lay.hd = k_hd;
    lay.v_hd = v_hd;
    lay.dtype = k_dt;
    lay.v_dtype = v_dt;
}

fn validateKvChunk(k_src: Array, v_src: Array) !struct {
    kv_h: c_int,
    add_c: c_int,
    k_hd: c_int,
    v_hd: c_int,
    k_dt: mlx.mlx_dtype,
    v_dt: mlx.mlx_dtype,
} {
    if (k_src.ctx == null or v_src.ctx == null) return error.NullKvInput;
    const k_sh = mlx.getShape(k_src);
    const v_sh = mlx.getShape(v_src);
    if (k_sh.len != 4 or v_sh.len != 4) return error.InvalidKvRank;
    if (k_sh[0] != 1 or v_sh[0] != 1) return error.InvalidKvBatch;
    if (k_sh[1] != v_sh[1] or k_sh[2] != v_sh[2]) return error.KvShapeMismatch;
    if (k_sh[1] <= 0 or k_sh[2] < 0 or k_sh[3] <= 0 or v_sh[3] <= 0) return error.InvalidKvShape;
    return .{
        .kv_h = k_sh[1],
        .add_c = k_sh[2],
        .k_hd = k_sh[3],
        .v_hd = v_sh[3],
        .k_dt = mlx.mlx_array_dtype(k_src),
        .v_dt = mlx.mlx_array_dtype(v_src),
    };
}

fn appendDense(lay: *LayerState, k_src: Array, v_src: Array, s: Stream) !void {
    const geom = try validateKvChunk(k_src, v_src);
    if (geom.add_c == 0) return;

    const add_u: u64 = @intCast(geom.add_c);
    const new_stored = std.math.add(u64, lay.stored, add_u) catch return error.KvCapacityOverflow;
    const new_len = std.math.add(u64, lay.len, add_u) catch return error.KvCapacityOverflow;
    try ensureCapacity(lay, geom.kv_h, geom.k_hd, geom.v_hd, geom.k_dt, geom.v_dt, new_stored, 0, s);

    const off_c = std.math.cast(c_int, lay.stored) orelse return error.KvCapacityOverflow;
    const end_c = std.math.cast(c_int, new_stored) orelse return error.KvCapacityOverflow;
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    const start_u = [_]c_int{ 0, 0, off_c, 0 };
    const k_stop_u = [_]c_int{ 1, geom.kv_h, end_c, geom.k_hd };
    const v_stop_u = [_]c_int{ 1, geom.kv_h, end_c, geom.v_hd };

    if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
        if (useInplaceSliceUpdate()) {
            // In-place disjoint write into `[lay.stored .. new_stored]`: zero full-buffer copy!
            // `buildView` only reads `[0 .. lay.stored]`, and `ensureCapacity` allocates fresh buffers on growth.
            try mlx.check(mlx.mlx_slice_update_inplace(lay.k_buf, k_src, &start_u, 4, &k_stop_u, 4, &st4, 4, s));
            try mlx.check(mlx.mlx_slice_update_inplace(lay.v_buf, v_src, &start_u, 4, &v_stop_u, 4, &st4, 4, s));
            lay.stored = new_stored;
            lay.len = new_len;
            return;
        }
    }

    var upd_k = mlx.mlx_array_new();
    errdefer cmm.freeArr(&upd_k);
    try mlx.check(mlx.mlx_slice_update(&upd_k, lay.k_buf, k_src, &start_u, 4, &k_stop_u, 4, &st4, 4, s));

    var upd_v = mlx.mlx_array_new();
    errdefer cmm.freeArr(&upd_v);
    try mlx.check(mlx.mlx_slice_update(&upd_v, lay.v_buf, v_src, &start_u, 4, &v_stop_u, 4, &st4, 4, s));

    cmm.freeArr(&lay.k_buf);
    cmm.freeArr(&lay.v_buf);
    lay.k_buf = upd_k;
    lay.v_buf = upd_v;
    lay.stored = new_stored;
    lay.len = new_len;
}

fn appendRingInto(lay: *LayerState, k_src: Array, v_src: Array, keep: u32, window: u32, ring: u32, s: Stream) !void {
    if (ring == 0) {
        return appendDense(lay, k_src, v_src, s);
    }

    const geom = try validateKvChunk(k_src, v_src);
    if (geom.add_c == 0) return;

    const add_u: u64 = @intCast(geom.add_c);
    const ring_u: u64 = @max(@as(u64, ring), @max(@as(u64, window), @as(u64, keep)));
    const new_len = std.math.add(u64, lay.len, add_u) catch return error.KvCapacityOverflow;
    const sum_stored = std.math.add(u64, lay.stored, add_u) catch return error.KvCapacityOverflow;

    if (sum_stored <= ring_u) {
        try ensureCapacity(lay, geom.kv_h, geom.k_hd, geom.v_hd, geom.k_dt, geom.v_dt, sum_stored, ring_u, s);
        const off_c = std.math.cast(c_int, lay.stored) orelse return error.KvCapacityOverflow;
        const end_c = std.math.cast(c_int, sum_stored) orelse return error.KvCapacityOverflow;
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const start_u = [_]c_int{ 0, 0, off_c, 0 };
        const k_stop_u = [_]c_int{ 1, geom.kv_h, end_c, geom.k_hd };
        const v_stop_u = [_]c_int{ 1, geom.kv_h, end_c, geom.v_hd };

        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
            if (useInplaceSliceUpdate()) {
                try mlx.check(mlx.mlx_slice_update_inplace(lay.k_buf, k_src, &start_u, 4, &k_stop_u, 4, &st4, 4, s));
                try mlx.check(mlx.mlx_slice_update_inplace(lay.v_buf, v_src, &start_u, 4, &v_stop_u, 4, &st4, 4, s));
                lay.stored = sum_stored;
                lay.len = new_len;
                return;
            }
        }

        var upd_k = mlx.mlx_array_new();
        errdefer cmm.freeArr(&upd_k);
        try mlx.check(mlx.mlx_slice_update(&upd_k, lay.k_buf, k_src, &start_u, 4, &k_stop_u, 4, &st4, 4, s));

        var upd_v = mlx.mlx_array_new();
        errdefer cmm.freeArr(&upd_v);
        try mlx.check(mlx.mlx_slice_update(&upd_v, lay.v_buf, v_src, &start_u, 4, &v_stop_u, 4, &st4, 4, s));

        cmm.freeArr(&lay.k_buf);
        cmm.freeArr(&lay.v_buf);
        lay.k_buf = upd_k;
        lay.v_buf = upd_v;
        lay.stored = sum_stored;
        lay.len = new_len;
        return;
    }

    // Ring compaction: allocate a fresh `ring_u`-row buffer so reads and writes never alias
    // in-place across overlapping offsets, then populate `[0..ring_u]` with the newest rows.
    const cap_c = std.math.cast(c_int, ring_u) orelse return error.KvCapacityOverflow;
    const st4 = [_]c_int{ 1, 1, 1, 1 };

    const k_shape = [_]c_int{ 1, geom.kv_h, cap_c, geom.k_hd };
    var new_k = mlx.mlx_array_new();
    errdefer cmm.freeArr(&new_k);
    try mlx.check(mlx.mlx_zeros(&new_k, &k_shape, 4, geom.k_dt, s));

    const v_shape = [_]c_int{ 1, geom.kv_h, cap_c, geom.v_hd };
    var new_v = mlx.mlx_array_new();
    errdefer cmm.freeArr(&new_v);
    try mlx.check(mlx.mlx_zeros(&new_v, &v_shape, 4, geom.v_dt, s));

    if (add_u >= ring_u) {
        const src_lo = std.math.cast(c_int, add_u - ring_u) orelse return error.KvCapacityOverflow;
        const start_src = [_]c_int{ 0, 0, src_lo, 0 };
        const start0 = [_]c_int{ 0, 0, 0, 0 };

        var k_tail = mlx.mlx_array_new();
        defer cmm.freeArr(&k_tail);
        try mlx.check(mlx.mlx_slice(&k_tail, k_src, &start_src, 4, &[_]c_int{ 1, geom.kv_h, geom.add_c, geom.k_hd }, 4, &st4, 4, s));
        {
            var upd_k = mlx.mlx_array_new();
            errdefer cmm.freeArr(&upd_k);
            try mlx.check(mlx.mlx_slice_update(&upd_k, new_k, k_tail, &start0, 4, &k_shape, 4, &st4, 4, s));
            cmm.freeArr(&new_k);
            new_k = upd_k;
        }

        var v_tail = mlx.mlx_array_new();
        defer cmm.freeArr(&v_tail);
        try mlx.check(mlx.mlx_slice(&v_tail, v_src, &start_src, 4, &[_]c_int{ 1, geom.kv_h, geom.add_c, geom.v_hd }, 4, &st4, 4, s));
        {
            var upd_v = mlx.mlx_array_new();
            errdefer cmm.freeArr(&upd_v);
            try mlx.check(mlx.mlx_slice_update(&upd_v, new_v, v_tail, &start0, 4, &v_shape, 4, &st4, 4, s));
            cmm.freeArr(&new_v);
            new_v = upd_v;
        }
    } else {
        if (lay.k_buf.ctx == null or lay.v_buf.ctx == null) return error.NullKvBuffer;
        if (lay.kv_h != geom.kv_h or lay.hd != geom.k_hd or lay.v_hd != geom.v_hd or
            lay.dtype != geom.k_dt or lay.v_dtype != geom.v_dt)
        {
            return error.KvGeometryMismatch;
        }
        const keep_old = ring_u - add_u;
        const drop_old = lay.stored - keep_old;
        const drop_c = std.math.cast(c_int, drop_old) orelse return error.KvCapacityOverflow;
        const stored_c = std.math.cast(c_int, lay.stored) orelse return error.KvCapacityOverflow;
        const keep_c = std.math.cast(c_int, keep_old) orelse return error.KvCapacityOverflow;
        const start0 = [_]c_int{ 0, 0, 0, 0 };
        const old_start = [_]c_int{ 0, 0, drop_c, 0 };
        const new_start = [_]c_int{ 0, 0, keep_c, 0 };

        // K: copy old tail to [0..keep_old], then new chunk to [keep_old..ring_u].
        var old_k = mlx.mlx_array_new();
        defer cmm.freeArr(&old_k);
        try mlx.check(mlx.mlx_slice(&old_k, lay.k_buf, &old_start, 4, &[_]c_int{ 1, geom.kv_h, stored_c, geom.k_hd }, 4, &st4, 4, s));
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
            if (mlx.hasSliceUpdateInplace()) {
                try mlx.check(mlx.mlx_slice_update_inplace(new_k, old_k, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.k_hd }, 4, &st4, 4, s));
                try mlx.check(mlx.mlx_slice_update_inplace(new_k, k_src, &new_start, 4, &k_shape, 4, &st4, 4, s));
            } else {
                {
                    var k1 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&k1);
                    try mlx.check(mlx.mlx_slice_update(&k1, new_k, old_k, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.k_hd }, 4, &st4, 4, s));
                    cmm.freeArr(&new_k);
                    new_k = k1;
                }
                {
                    var k2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&k2);
                    try mlx.check(mlx.mlx_slice_update(&k2, new_k, k_src, &new_start, 4, &k_shape, 4, &st4, 4, s));
                    cmm.freeArr(&new_k);
                    new_k = k2;
                }
            }
        } else {
            {
                var k1 = mlx.mlx_array_new();
                errdefer cmm.freeArr(&k1);
                try mlx.check(mlx.mlx_slice_update(&k1, new_k, old_k, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.k_hd }, 4, &st4, 4, s));
                cmm.freeArr(&new_k);
                new_k = k1;
            }
            {
                var k2 = mlx.mlx_array_new();
                errdefer cmm.freeArr(&k2);
                try mlx.check(mlx.mlx_slice_update(&k2, new_k, k_src, &new_start, 4, &k_shape, 4, &st4, 4, s));
                cmm.freeArr(&new_k);
                new_k = k2;
            }
        }

        // V: copy old tail to [0..keep_old], then new chunk to [keep_old..ring_u].
        var old_v = mlx.mlx_array_new();
        defer cmm.freeArr(&old_v);
        try mlx.check(mlx.mlx_slice(&old_v, lay.v_buf, &old_start, 4, &[_]c_int{ 1, geom.kv_h, stored_c, geom.v_hd }, 4, &st4, 4, s));
        if (comptime @hasDecl(mlx, "mlx_slice_update_inplace")) {
            if (mlx.hasSliceUpdateInplace()) {
                try mlx.check(mlx.mlx_slice_update_inplace(new_v, old_v, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.v_hd }, 4, &st4, 4, s));
                try mlx.check(mlx.mlx_slice_update_inplace(new_v, v_src, &new_start, 4, &v_shape, 4, &st4, 4, s));
            } else {
                {
                    var v1 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&v1);
                    try mlx.check(mlx.mlx_slice_update(&v1, new_v, old_v, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.v_hd }, 4, &st4, 4, s));
                    cmm.freeArr(&new_v);
                    new_v = v1;
                }
                {
                    var v2 = mlx.mlx_array_new();
                    errdefer cmm.freeArr(&v2);
                    try mlx.check(mlx.mlx_slice_update(&v2, new_v, v_src, &new_start, 4, &v_shape, 4, &st4, 4, s));
                    cmm.freeArr(&new_v);
                    new_v = v2;
                }
            }
        } else {
            {
                var v1 = mlx.mlx_array_new();
                errdefer cmm.freeArr(&v1);
                try mlx.check(mlx.mlx_slice_update(&v1, new_v, old_v, &start0, 4, &[_]c_int{ 1, geom.kv_h, keep_c, geom.v_hd }, 4, &st4, 4, s));
                cmm.freeArr(&new_v);
                new_v = v1;
            }
            {
                var v2 = mlx.mlx_array_new();
                errdefer cmm.freeArr(&v2);
                try mlx.check(mlx.mlx_slice_update(&v2, new_v, v_src, &new_start, 4, &v_shape, 4, &st4, 4, s));
                cmm.freeArr(&new_v);
                new_v = v2;
            }
        }
    }

    cmm.freeArr(&lay.k_buf);
    cmm.freeArr(&lay.v_buf);
    lay.k_buf = new_k;
    lay.v_buf = new_v;
    lay.cap = ring_u;
    lay.stored = ring_u;
    lay.len = new_len;
    lay.kv_h = geom.kv_h;
    lay.hd = geom.k_hd;
    lay.v_hd = geom.v_hd;
    lay.dtype = geom.k_dt;
    lay.v_dtype = geom.v_dt;
}

fn buildView(lay: *const LayerState, keep: u32, s: Stream, out: *abi.KvView) !void {
    if (lay.stored == 0 or lay.k_buf.ctx == null or lay.v_buf.ctx == null) {
        writeKvView(out, .{ .ctx = null }, .{ .ctx = null }, false, 0);
        return;
    }

    const keep_u: u64 = @intCast(keep);
    const view_lo: u64 = if (keep_u > 0 and keep_u < lay.stored) lay.stored - keep_u else 0;
    const cap_u32 = std.math.cast(u32, lay.cap) orelse return error.KvCapacityOverflow;

    var k_view = mlx.mlx_array_new();
    errdefer cmm.freeArr(&k_view);
    var v_view = mlx.mlx_array_new();
    errdefer cmm.freeArr(&v_view);

    if (view_lo == 0 and lay.stored == lay.cap) {
        try mlx.check(mlx.mlx_array_set(&k_view, lay.k_buf));
        try mlx.check(mlx.mlx_array_set(&v_view, lay.v_buf));
    } else {
        const lo_c = std.math.cast(c_int, view_lo) orelse return error.KvCapacityOverflow;
        const hi_c = std.math.cast(c_int, lay.stored) orelse return error.KvCapacityOverflow;
        const st4 = [_]c_int{ 1, 1, 1, 1 };
        const start_v = [_]c_int{ 0, 0, lo_c, 0 };
        const k_stop_v = [_]c_int{ 1, lay.kv_h, hi_c, lay.hd };
        const v_stop_v = [_]c_int{ 1, lay.kv_h, hi_c, lay.v_hd };

        try mlx.check(mlx.mlx_slice(&k_view, lay.k_buf, &start_v, 4, &k_stop_v, 4, &st4, 4, s));
        try mlx.check(mlx.mlx_slice(&v_view, lay.v_buf, &start_v, 4, &v_stop_v, 4, &st4, 4, s));
    }

    writeKvView(out, k_view, v_view, true, cap_u32);
}

// ── `abi.CacheOps` C-ABI callbacks ──────────────────────────────────────────

fn opLen(h: abi.Handle, layer: u32) callconv(.c) u64 {
    const cache = cacheOf(h) orelse return 0;
    if (layer >= cache.layers.len) return 0;
    return cache.layers[layer].len;
}

fn opAppend(
    h: abi.Handle,
    layer: u32,
    k: abi.Array,
    v: abi.Array,
    keep: u32,
    s: abi.Stream,
    out: *abi.KvView,
) callconv(.c) abi.Verdict {
    const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
    const st: Stream = .{ .ctx = s.ctx };
    appendDense(lay, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, st) catch |err| return verdictFromError(err);
    buildView(lay, keep, st, out) catch |err| return verdictFromError(err);
    return .ok;
}

fn opAppendRing(
    h: abi.Handle,
    layer: u32,
    k: abi.Array,
    v: abi.Array,
    keep: u32,
    window: u32,
    ring: u32,
    s: abi.Stream,
    out: *abi.KvView,
) callconv(.c) abi.Verdict {
    const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
    const st: Stream = .{ .ctx = s.ctx };
    appendRingInto(lay, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, keep, window, ring, st) catch |err| return verdictFromError(err);
    const eff_keep: u32 = if (keep > 0) keep else window;
    buildView(lay, eff_keep, st, out) catch |err| return verdictFromError(err);
    return .ok;
}

fn opView(
    h: abi.Handle,
    layer: u32,
    s: abi.Stream,
    out: *abi.KvView,
) callconv(.c) abi.Verdict {
    const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
    buildView(lay, 0, .{ .ctx = s.ctx }, out) catch |err| return verdictFromError(err);
    return .ok;
}

fn opRelease(view_ptr: *abi.KvView) callconv(.c) void {
    if (view_ptr.owned) {
        if (view_ptr.k.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view_ptr.k.ctx });
        if (view_ptr.v.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = view_ptr.v.ctx });
    }
    if (view_ptr.size == 0 or view_ptr.size >= @sizeOf(abi.KvView)) {
        view_ptr.* = .{};
    } else {
        view_ptr.k = .{};
        view_ptr.v = .{};
        view_ptr.owned = false;
    }
}

fn opAppendRows(
    caches: [*]const abi.Handle,
    n: u32,
    layer: u32,
    k: abi.Array,
    v: abi.Array,
    _: u32,
    s: abi.Stream,
) callconv(.c) abi.Verdict {
    if (n == 0) return .ok;
    if (k.ctx == null or v.ctx == null) return abi.Verdict.refuse(.failed, "null kv in append_rows");
    const k_arr: Array = .{ .ctx = k.ctx };
    const v_arr: Array = .{ .ctx = v.ctx };
    const k_sh = mlx.getShape(k_arr);
    const v_sh = mlx.getShape(v_arr);
    if (k_sh.len != 4 or v_sh.len != 4) return abi.Verdict.refuse(.failed, "append_rows expects 4D tensors");
    const n_c = std.math.cast(c_int, n) orelse return abi.Verdict.refuse(.too_large, "append_rows n overflow");
    if (k_sh[0] < n_c or v_sh[0] < n_c) return abi.Verdict.refuse(.failed, "append_rows batch dim smaller than n");
    if (k_sh[1] != v_sh[1] or k_sh[2] != v_sh[2]) return abi.Verdict.refuse(.failed, "append_rows k/v shape mismatch");

    const st: Stream = .{ .ctx = s.ctx };
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    for (caches[0..n], 0..) |h, i| {
        const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
        const row_c: c_int = @intCast(i);
        var k_row = mlx.mlx_array_new();
        defer cmm.freeArr(&k_row);
        var v_row = mlx.mlx_array_new();
        defer cmm.freeArr(&v_row);

        const start_r = [_]c_int{ row_c, 0, 0, 0 };
        const k_stop_r = [_]c_int{ row_c + 1, k_sh[1], k_sh[2], k_sh[3] };
        const v_stop_r = [_]c_int{ row_c + 1, v_sh[1], v_sh[2], v_sh[3] };

        mlx.check(mlx.mlx_slice(&k_row, k_arr, &start_r, 4, &k_stop_r, 4, &st4, 4, st)) catch |err| return verdictFromError(err);
        mlx.check(mlx.mlx_slice(&v_row, v_arr, &start_r, 4, &v_stop_r, 4, &st4, 4, st)) catch |err| return verdictFromError(err);
        appendDense(lay, k_row, v_row, st) catch |err| return verdictFromError(err);
    }
    return .ok;
}

fn opAppendSpans(
    caches: [*]const abi.Handle,
    n: u32,
    layer: u32,
    k: abi.Array,
    v: abi.Array,
    starts: [*]const u32,
    lens: [*]const u32,
    window: u32,
    ring: u32,
    s: abi.Stream,
) callconv(.c) abi.Verdict {
    if (n == 0) return .ok;
    if (k.ctx == null or v.ctx == null) return abi.Verdict.refuse(.failed, "null kv in append_spans");
    const k_arr: Array = .{ .ctx = k.ctx };
    const v_arr: Array = .{ .ctx = v.ctx };
    const k_sh = mlx.getShape(k_arr);
    const v_sh = mlx.getShape(v_arr);
    if (k_sh.len != 4 or v_sh.len != 4) return abi.Verdict.refuse(.failed, "append_spans expects 4D tensors");
    if (k_sh[0] != 1 or v_sh[0] != 1) return abi.Verdict.refuse(.failed, "append_spans expects batch=1");
    if (k_sh[1] != v_sh[1] or k_sh[2] != v_sh[2]) return abi.Verdict.refuse(.failed, "append_spans k/v shape mismatch");
    if (k_sh[2] < 0) return abi.Verdict.refuse(.failed, "append_spans negative length");
    const total_t: u64 = @intCast(k_sh[2]);

    const st: Stream = .{ .ctx = s.ctx };
    const st4 = [_]c_int{ 1, 1, 1, 1 };
    for (caches[0..n], 0..) |h, i| {
        const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
        const span_len: u64 = lens[i];
        if (span_len == 0) continue;
        const span_start: u64 = starts[i];
        const span_end = std.math.add(u64, span_start, span_len) catch return abi.Verdict.refuse(.too_large, "append_spans span overflow");
        if (span_end > total_t) return abi.Verdict.refuse(.failed, "append_spans range out of bounds");

        const lo_c = std.math.cast(c_int, span_start) orelse return abi.Verdict.refuse(.too_large, "append_spans start overflow");
        const hi_c = std.math.cast(c_int, span_end) orelse return abi.Verdict.refuse(.too_large, "append_spans end overflow");
        const start_s = [_]c_int{ 0, 0, lo_c, 0 };
        const k_stop_s = [_]c_int{ 1, k_sh[1], hi_c, k_sh[3] };
        const v_stop_s = [_]c_int{ 1, v_sh[1], hi_c, v_sh[3] };

        var k_span = mlx.mlx_array_new();
        defer cmm.freeArr(&k_span);
        var v_span = mlx.mlx_array_new();
        defer cmm.freeArr(&v_span);

        mlx.check(mlx.mlx_slice(&k_span, k_arr, &start_s, 4, &k_stop_s, 4, &st4, 4, st)) catch |err| return verdictFromError(err);
        mlx.check(mlx.mlx_slice(&v_span, v_arr, &start_s, 4, &v_stop_s, 4, &st4, 4, st)) catch |err| return verdictFromError(err);

        if (ring > 0) {
            appendRingInto(lay, k_span, v_span, 0, window, ring, st) catch |err| return verdictFromError(err);
        } else {
            appendDense(lay, k_span, v_span, st) catch |err| return verdictFromError(err);
        }
    }
    return .ok;
}

fn opState(h: abi.Handle, layer: u32, slot: abi.StateSlot) callconv(.c) abi.Array {
    const cache = cacheOf(h) orelse return .{};
    if (layer >= cache.layers.len) return .{};
    const idx: usize = @intFromEnum(slot);
    if (idx >= state_slot_count) return .{};
    return .{ .ctx = cache.layers[layer].states[idx].ctx };
}

fn opSetState(h: abi.Handle, layer: u32, slot: abi.StateSlot, value: abi.Array) callconv(.c) abi.Verdict {
    const lay = layerOf(h, layer) catch |err| return verdictFromError(err);
    const idx: usize = @intFromEnum(slot);
    if (idx >= state_slot_count) return abi.Verdict.refuse(.unsupported, "state slot out of range");

    const dst = &lay.states[idx];
    if (value.ctx == null) {
        cmm.freeArr(dst);
        return .ok;
    }

    var cloned = mlx.mlx_array_new();
    if (mlx.mlx_array_set(&cloned, .{ .ctx = value.ctx }) != 0) {
        cmm.freeArr(&cloned);
        return abi.Verdict.refuse(.failed, "native_cache set_state failed");
    }
    cmm.freeArr(dst);
    dst.* = cloned;
    return .ok;
}

fn opStateRows(
    caches: [*]const abi.Handle,
    n: u32,
    layer: u32,
    slot: abi.StateSlot,
    s: abi.Stream,
) callconv(.c) abi.Array {
    if (n == 0) return .{};
    if (n == 1) {
        const single = opState(caches[0], layer, slot);
        if (single.ctx == null) return .{};
        var cloned = mlx.mlx_array_new();
        if (mlx.mlx_array_set(&cloned, .{ .ctx = single.ctx }) != 0) {
            cmm.freeArr(&cloned);
            return .{};
        }
        return .{ .ctx = cloned.ctx };
    }

    var stack_parts: [64]Array = undefined;
    const heap_parts: ?[]Array = if (n > stack_parts.len)
        std.heap.c_allocator.alloc(Array, n) catch return .{}
    else
        null;
    defer if (heap_parts) |hp| std.heap.c_allocator.free(hp);
    const parts: []Array = heap_parts orelse stack_parts[0..n];

    for (caches[0..n], 0..) |h, i| {
        const a = opState(h, layer, slot);
        if (a.ctx == null) return .{};
        parts[i] = .{ .ctx = a.ctx };
    }

    const vec = mlx.mlx_vector_array_new_data(parts.ptr, n);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    if (mlx.mlx_concatenate_axis(&out, vec, stateBatchAxis(slot), .{ .ctx = s.ctx }) != 0) {
        cmm.freeArr(&out);
        return .{};
    }
    return .{ .ctx = out.ctx };
}

fn opSetStateRows(
    caches: [*]const abi.Handle,
    n: u32,
    layer: u32,
    slot: abi.StateSlot,
    value: abi.Array,
    s: abi.Stream,
) callconv(.c) abi.Verdict {
    if (n == 0) return .ok;
    if (value.ctx == null) {
        for (caches[0..n]) |h| {
            const v = opSetState(h, layer, slot, .{});
            if (!v.isOk()) return v;
        }
        return .ok;
    }

    const x: Array = .{ .ctx = value.ctx };
    const sh = mlx.getShape(x);
    if (sh.len == 0 or sh.len > 8) return abi.Verdict.refuse(.failed, "state_rows rank out of range");
    const ax: usize = @intCast(stateBatchAxis(slot));
    if (ax >= sh.len) return abi.Verdict.refuse(.failed, "state_rows batch axis out of range");
    const n_c = std.math.cast(c_int, n) orelse return abi.Verdict.refuse(.too_large, "state_rows n overflow");
    if (sh[ax] < n_c) return abi.Verdict.refuse(.failed, "state_rows batch dim smaller than n");

    if (n == 1 and sh[ax] == 1) {
        return opSetState(caches[0], layer, slot, value);
    }

    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = @splat(0);
    const strides: [8]c_int = @splat(1);
    for (sh, 0..) |d, di| stop[di] = d;

    const st: Stream = .{ .ctx = s.ctx };
    for (caches[0..n], 0..) |h, i| {
        start[ax] = @intCast(i);
        stop[ax] = @intCast(i + 1);
        var row = mlx.mlx_array_new();
        defer cmm.freeArr(&row);
        if (mlx.mlx_slice(&row, x, &start, sh.len, &stop, sh.len, &strides, sh.len, st) != 0) {
            return abi.Verdict.refuse(.failed, "native_cache set_state_rows slice failed");
        }
        const v = opSetState(h, layer, slot, .{ .ctx = row.ctx });
        if (!v.isOk()) return v;
    }
    return .ok;
}

// ── MLX-free unit tests ─────────────────────────────────────────────────────

test "native_cache: nextCapacity geometric doubling up to 256K and linear 256K steps to 1M" {
    try std.testing.expectEqual(@as(u64, 0), nextCapacity(0, 0));
    try std.testing.expectEqual(@as(u64, 256), nextCapacity(0, 1));
    try std.testing.expectEqual(@as(u64, 256), nextCapacity(0, 256));
    try std.testing.expectEqual(@as(u64, 512), nextCapacity(256, 257));
    try std.testing.expectEqual(@as(u64, 16_384), nextCapacity(0, 16_384));
    try std.testing.expectEqual(@as(u64, 32_768), nextCapacity(16_384, 16_385));
    try std.testing.expectEqual(@as(u64, 65_536), nextCapacity(0, 65_536));
    try std.testing.expectEqual(@as(u64, 131_072), nextCapacity(65_536, 65_537));
    try std.testing.expectEqual(@as(u64, 262_144), nextCapacity(131_072, 131_073));
    try std.testing.expectEqual(@as(u64, 524_288), nextCapacity(262_144, 262_145));
    try std.testing.expectEqual(@as(u64, 786_432), nextCapacity(524_288, 524_289));
    try std.testing.expectEqual(@as(u64, 1_048_576), nextCapacity(0, 1_048_576));
    try std.testing.expectEqual(@as(u64, 1_310_720), nextCapacity(1_048_576, 1_048_577));
    try std.testing.expectEqual(@as(u64, 512), nextCapacity(512, 300));
}

test "native_cache: NativeSlotCache lifecycle and vtable metadata" {
    const cache = try NativeSlotCache.init(std.testing.allocator, 4);
    defer cache.deinit();

    const h = cache.handle();
    try std.testing.expect(!ops.sdk_slots);
    try std.testing.expectEqual(@as(u64, 0), ops.len(h, 0));
    try std.testing.expectEqual(@as(u64, 0), ops.len(h, 3));
    try std.testing.expectEqual(@as(u64, 0), ops.len(h, 99));
    try std.testing.expect(ops.state(h, 0, .conv).ctx == null);
    try std.testing.expect(ops.state(h, 0, .ssm).ctx == null);
    try std.testing.expect(ops.state(h, 0, .state_seq).ctx == null);
    try std.testing.expect(ops.state(h, 0, .prework_gb).ctx == null);
    try std.testing.expect(ops.set_state(h, 0, .conv, .{}).isOk());
    try std.testing.expect(!ops.set_state(h, 99, .conv, .{}).isOk());

    var empty_view: abi.KvView = .{};
    try std.testing.expect(ops.view(h, 0, .{}, &empty_view).isOk());
    try std.testing.expect(empty_view.k.ctx == null);
    try std.testing.expect(empty_view.v.ctx == null);
    try std.testing.expect(!empty_view.owned);
    ops.release(&empty_view);

    const hs = [_]abi.Handle{h};
    try std.testing.expect(ops.state_rows(&hs, 1, 0, .conv, .{}).ctx == null);
    try std.testing.expect(ops.set_state_rows(&hs, 1, 0, .conv, .{}, .{}).isOk());
    if (@hasField(abi.CacheOps, "checkpoint")) {
        try std.testing.expect(ops.checkpoint == null);
    }
    if (@hasField(abi.CacheOps, "append_spans")) {
        try std.testing.expect(ops.append_spans != null);
    }

    cache.reset();
    try std.testing.expectEqual(@as(u64, 0), cache.residentBytes());
}
