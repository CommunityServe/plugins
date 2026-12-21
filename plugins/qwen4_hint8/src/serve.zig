//! ModelTable lifecycle, slot state map, cache layout, and weight filtering for qwen4_hint8.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const log = kit.log;
const cfg_mod = @import("../config.zig");
const env_file = @import("env_file.zig");
const ple_table = @import("ple_table.zig");
const load_mod = @import("load.zig");
const model_mod = @import("model.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");
const hessian = @import("hessian.zig");
const wide_reserve = @import("wide_reserve.zig");
const native_cache_mod = @import("native_cache.zig");
const native_weights_mod = if (kit.has_quicksilver) @import("native_weights.zig") else struct {
    pub const NativeWeightSource = opaque {};
};

const gpa = std.heap.c_allocator;

var g_warm_pool_caps_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_batch_cb_limits_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_solo_cb_limits_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off(default), 2=on('1')
var g_batch_cb_ops: std.atomic.Value(i32) = .init(0); // 0=unset, >0=cached ops target
var g_batch_cb_mb: std.atomic.Value(i32) = .init(0); // 0=unset, >0=cached MB target

pub fn warmPoolCapsEnabled() bool {
    const cached = g_warm_pool_caps_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_WARM_POOL_CAPS")) |v| v[0] == '1' else false;
    g_warm_pool_caps_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn batchCbLimitsEnabled() bool {
    const cached = g_batch_cb_limits_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_LIMITS")) |v| v[0] == '1' else false;
    g_batch_cb_limits_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Opt-in B=1 solo speculative decode CB limit lift (`MLX_SERVE_QWEN4_SOLO_CB_LIMITS=1`, default OFF):
/// keeps `BufferSplit` (`batchCbTargetOps()` / `batchCbTargetMb()`) active across B=1 `draftStep` / `draftVerify`.
pub fn soloCbLimitsEnabled() bool {
    const cached = g_solo_cb_limits_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_SOLO_CB_LIMITS")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        break :blk std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
    } else false;
    g_solo_cb_limits_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Configurable CB split op threshold (`MLX_SERVE_QWEN4_BATCH_CB_OPS`, default `250`).
pub fn batchCbTargetOps() i32 {
    const cached = g_batch_cb_ops.load(.monotonic);
    if (cached > 0) return cached;
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_OPS")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, sp, 10) catch batch_cb_default_ops;
        break :blk if (parsed > 0) parsed else batch_cb_default_ops;
    } else batch_cb_default_ops;
    g_batch_cb_ops.store(val, .monotonic);
    return val;
}

/// Configurable CB split MB threshold (`MLX_SERVE_QWEN4_BATCH_CB_MB`, default `512`).
pub fn batchCbTargetMb() i32 {
    const cached = g_batch_cb_mb.load(.monotonic);
    if (cached > 0) return cached;
    const val: i32 = if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_MB")) |raw| blk: {
        const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const parsed = std.fmt.parseInt(i32, sp, 10) catch batch_cb_default_mb;
        break :blk if (parsed > 0) parsed else batch_cb_default_mb;
    } else batch_cb_default_mb;
    g_batch_cb_mb.store(val, .monotonic);
    return val;
}

/// Pure sizing for a live batched recurrent group's MLX buffer pool (`#1757`):
/// `min(ssm_bytes * 8 + 2 GiB, total_ram / 4)`.
pub fn ssmGroupPoolTargetBytes(ssm_bytes: u64, total_ram: u64) u64 {
    if (ssm_bytes == 0 or total_ram == 0) return 0;
    const gb: u64 = 1 << 30;
    const needed = ssm_bytes *| 8 +| (2 * gb);
    return @min(needed, total_ram / 4);
}

fn ssmGroupBytesForBatch(c: *const cfg_mod.Config, b_cnt: usize) u64 {
    const n_lin: u64 = @intCast(c.linearLayerCount());
    if (n_lin == 0 or b_cnt < 2) return 0;
    const hk: u64 = @intCast(c.linear_num_key_heads);
    const hv: u64 = @intCast(c.linear_num_value_heads);
    const dk: u64 = @intCast(c.linear_key_head_dim);
    const dv: u64 = @intCast(c.linear_value_head_dim);
    const st_elem: u64 = if (c.ssm_state_f32) 4 else 2;
    const nkeep: u64 = @intCast(if (c.linear_conv_kernel_dim > 1) c.linear_conv_kernel_dim - 1 else 0);
    const conv_dim: u64 = 2 * hk * dk + hv * dv;
    const per_layer_per_slot: u64 = hv * dv * dk * st_elem + nkeep * conv_dim * 2;
    return n_lin *| @as(u64, @intCast(b_cnt)) *| per_layer_per_slot;
}

const PoolCap = struct {
    prev: usize = 0,
    moved: bool = false,

    fn raise(bytes: usize) PoolCap {
        var prev: usize = 0;
        if (mlx.mlx_set_cache_limit(&prev, bytes) != 0) return .{};
        if (prev >= bytes) {
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, prev);
            return .{};
        }
        return .{ .prev = prev, .moved = true };
    }

    fn restore(self: PoolCap) void {
        if (!self.moved) return;
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, self.prev);
        _ = mlx.mlx_clear_cache();
    }
};

/// Process-wide owner of raised MLX buffer-pool caps across loaded models (`#1757`):
/// keeps the highest active target across concurrent owners and restores the original cap on last unload.
const SsmPoolCaps = struct {
    const max_owners = 32;
    const Entry = struct { owner: usize = 0, target: usize = 0 };

    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    entries: [max_owners]Entry = @splat(.{}),
    base: PoolCap = .{},

    fn maxTargetLocked(self: *const SsmPoolCaps) usize {
        var best: usize = 0;
        for (self.entries) |e| {
            if (e.owner != 0 and e.target > best) best = e.target;
        }
        return best;
    }

    pub fn acquire(self: *SsmPoolCaps, owner: usize, target: usize) bool {
        if (owner == 0 or target == 0) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var slot_idx: ?usize = null;
        for (&self.entries, 0..) |*e, i| {
            if (e.owner == owner) {
                if (target > e.target) e.target = target;
                slot_idx = i;
                break;
            }
            if (e.owner == 0 and slot_idx == null) slot_idx = i;
        }
        const idx = slot_idx orelse return false;
        if (self.entries[idx].owner == 0) self.entries[idx] = .{ .owner = owner, .target = target };
        const best = self.maxTargetLocked();
        if (!self.base.moved) {
            const raised = PoolCap.raise(best);
            if (raised.moved) {
                self.base = raised;
                log.info("[qwen4_hint8] warm SsmPoolCaps raised MLX cache limit: {d} MB -> {d} MB\n", .{ raised.prev >> 20, best >> 20 });
                return true;
            }
            self.entries[idx] = .{};
            return false;
        }
        var cur: usize = 0;
        if (mlx.mlx_set_cache_limit(&cur, best) == 0 and cur > best) {
            var tmp: usize = 0;
            _ = mlx.mlx_set_cache_limit(&tmp, cur);
        }
        return true;
    }

    pub fn release(self: *SsmPoolCaps, owner: usize) void {
        if (owner == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        var found = false;
        for (&self.entries) |*e| {
            if (e.owner == owner) {
                e.* = .{};
                found = true;
                break;
            }
        }
        if (!found or !self.base.moved) return;
        const best = self.maxTargetLocked();
        if (best == 0) {
            self.base.restore();
            self.base = .{};
            return;
        }
        var tmp: usize = 0;
        _ = mlx.mlx_set_cache_limit(&tmp, @max(self.base.prev, best));
    }
};

var g_ssm_pool_caps: SsmPoolCaps = .{};

const has_kit_buffer_split = @hasDecl(kit, "host") and @hasDecl(kit.host, "BufferSplit");
const has_host_cb_limits = @hasDecl(kit, "abi") and
    @hasDecl(kit.abi, "host") and
    @hasDecl(kit.abi.host, "HostGpu") and
    @hasField(kit.abi.host.HostGpu, "command_buffer_limits");

const batch_cb_default_ops: i32 = 250;
const batch_cb_default_mb: i32 = 512;

/// Comptime-guarded command-buffer split coordinator: uses `kit.host.BufferSplit` (or `HostGpu.command_buffer_limits`)
/// when present in kit `26.12.3+`, and compiles to a clean no-op on kit `26.11.4`.
const BatchCbLimits = if (has_kit_buffer_split) struct {
    split: kit.host.BufferSplit = .{},

    fn initFromLoadCtx(ctx: *const abi.LoadCtx) @This() {
        const raw_host: ?*const anyopaque = if (@hasField(abi.LoadCtx, "host")) blk_h: {
            if (ctx.size < @offsetOf(abi.LoadCtx, "host") + @sizeOf(@FieldType(abi.LoadCtx, "host"))) break :blk_h null;
            break :blk_h ctx.host;
        } else null;
        var sp = kit.host.BufferSplit.of(raw_host, batchCbTargetMb());
        if (@hasField(kit.host.BufferSplit, "target_ops")) {
            sp.target_ops = batchCbTargetOps();
        }
        return .{ .split = sp };
    }

    fn follow(self: *@This(), lift: bool) void {
        if (lift) {
            if (@hasField(kit.host.BufferSplit, "target_mb")) {
                self.split.target_mb = batchCbTargetMb();
            }
            if (@hasField(kit.host.BufferSplit, "target_ops")) {
                self.split.target_ops = batchCbTargetOps();
            }
        } else if (@hasField(kit.host.BufferSplit, "target_ops")) {
            self.split.target_ops = 0;
        }
        self.split.follow(lift);
    }

    fn restore(self: *@This()) void {
        if (@hasField(kit.host.BufferSplit, "target_ops")) {
            self.split.target_ops = 0;
        }
        self.split.follow(false);
    }
} else if (has_host_cb_limits) struct {
    gpu: ?*const kit.abi.host.HostGpu = null,
    base_ops: i32 = 0,
    base_mb: i32 = 0,
    active_ops: i32 = 0,
    active_mb: i32 = 0,
    logged: bool = false,

    fn initFromLoadCtx(ctx: *const abi.LoadCtx) @This() {
        if (!@hasField(abi.LoadCtx, "host")) return .{};
        if (ctx.size < @offsetOf(abi.LoadCtx, "host") + @sizeOf(@FieldType(abi.LoadCtx, "host"))) return .{};
        const h_raw = ctx.host orelse return .{};
        const h: *const kit.abi.host.Host = @ptrCast(@alignCast(h_raw));
        if (h.size < @offsetOf(kit.abi.host.Host, "gpu") + @sizeOf(@FieldType(kit.abi.host.Host, "gpu"))) return .{};
        const g = h.gpu;
        const need_sz = @offsetOf(kit.abi.host.HostGpu, "command_buffer_limits") + @sizeOf(@FieldType(kit.abi.host.HostGpu, "command_buffer_limits"));
        if (g.size < need_sz) return .{};
        return .{ .gpu = g };
    }

    fn follow(self: *@This(), lift: bool) void {
        self.apply(lift);
    }

    fn restore(self: *@This()) void {
        self.apply(false);
    }

    fn apply(self: *@This(), lift: bool) void {
        const g = self.gpu orelse return;
        var ops_now: i32 = 0;
        var mb_now: i32 = 0;
        if (self.active_mb == 0) {
            if (!lift or !g.command_buffer_limits(g.ctx, 0, 0, &ops_now, &mb_now).isOk()) return;
            self.base_ops = ops_now;
            self.base_mb = mb_now;
        }
        const ops = if (lift) @max(self.base_ops, batchCbTargetOps()) else self.base_ops;
        const mb = if (lift) @max(self.base_mb, batchCbTargetMb()) else self.base_mb;
        const is_restore = ops == self.base_ops and mb == self.base_mb;
        if (self.active_mb == 0 and is_restore) return;
        if (self.active_mb == mb and self.active_ops == ops) return;
        if (g.command_buffer_limits(g.ctx, ops, mb, &ops_now, &mb_now).isOk()) {
            self.active_mb = if (is_restore) 0 else mb;
            self.active_ops = if (is_restore) 0 else ops;
            if (!self.logged) {
                self.logged = true;
                log.info("[qwen4_hint8] command-buffer split: {d} ops, {d} MB -> {d} ops, {d} MB\n", .{ self.base_ops, self.base_mb, ops, mb });
            }
        }
    }
} else struct {
    fn initFromLoadCtx(_: *const abi.LoadCtx) @This() {
        return .{};
    }
    fn follow(_: *@This(), _: bool) void {}
    fn restore(_: *@This()) void {}
};

fn totalRamBytes() u64 {
    var mem: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (std.c.sysctlbyname("hw.memsize", @ptrCast(&mem), &len, null, 0) != 0) return 0;
    return mem;
}

pub const Served = struct {
    loaded: load_mod.LoadedModel,
    caps: abi.Caps,
    zero_mlx: bool = false,
    native_weights: ?*native_weights_mod.NativeWeightSource = null,
    native_caches: std.AutoHashMapUnmanaged(u32, *native_cache_mod.NativeSlotCache) = .empty,
    slots: std.AutoHashMapUnmanaged(u32, *model_mod.SlotState) = .empty,
    mtp_slots: std.AutoHashMapUnmanaged(u32, *mtp_mod.MtpSlotState) = .empty,
    open_verify_slot: ?u32 = null,
    pool_cap_held: bool = false,
    pool_cap_batch: usize = 0,
    pool_cap_checked_batch: usize = 0,
    cb_limits: BatchCbLimits = .{},
    qs_batch_cb_active: bool = false,

    /// Lift Quicksilver's eager CB dispatch threshold (`48 -> 512`) during `B >= 2` batched
    /// rounds so eager warmup & drain rounds are not chopped into ~15 tiny command buffers,
    /// and restore the startup/env default (`0`) for solo `B = 1` decode.
    fn followZeroMlxCbDispatches(self: *Served, batched: bool) void {
        if (!self.zero_mlx or self.qs_batch_cb_active == batched) return;
        self.qs_batch_cb_active = batched;
        if (comptime kit.has_quicksilver and @hasDecl(kit.qs.mlx, "setStreamCbDispatches")) {
            _ = kit.qs.mlx.setStreamCbDispatches(if (batched) 512 else 0);
        }
    }

    fn maybeRaiseWarmPoolCap(self: *Served, b_cnt: usize) void {
        if (self.zero_mlx) return;
        if (b_cnt < 2 or !warmPoolCapsEnabled()) return;
        if (b_cnt <= self.pool_cap_checked_batch) return;
        if (b_cnt <= self.pool_cap_batch and self.pool_cap_held) return;
        if (std.c.getenv("MLX_SERVE_CACHE_LIMIT") != null or std.c.getenv("MLX_SERVE_QWEN4_POOL_CAP_MB") != null) {
            self.pool_cap_checked_batch = b_cnt;
            return;
        }
        const ssm_bytes = ssmGroupBytesForBatch(self.loaded.config, b_cnt);
        const target = ssmGroupPoolTargetBytes(ssm_bytes, totalRamBytes());
        if (target == 0) {
            self.pool_cap_checked_batch = b_cnt;
            return;
        }
        if (g_ssm_pool_caps.acquire(@intFromPtr(self), @intCast(target))) {
            self.pool_cap_held = true;
            if (b_cnt > self.pool_cap_batch) self.pool_cap_batch = b_cnt;
        }
        self.pool_cap_checked_batch = b_cnt;
    }

    fn nativeCacheFor(self: *Served, id: u32) !*native_cache_mod.NativeSlotCache {
        if (self.native_caches.get(id)) |nc| return nc;
        const nc = try native_cache_mod.NativeSlotCache.init(gpa, self.loaded.layers.len);
        errdefer nc.deinit();
        try self.native_caches.put(gpa, id, nc);
        return nc;
    }

    fn slotFor(self: *Served, id: u32) !*model_mod.SlotState {
        if (self.slots.get(id)) |st| return st;
        const st = try gpa.create(model_mod.SlotState);
        errdefer gpa.destroy(st);
        st.* = try model_mod.SlotState.init(gpa, self.loaded.layers.len);
        errdefer st.deinit();
        st.slot_id = id;
        try self.slots.put(gpa, id, st);
        return st;
    }

    fn mtpSlotFor(self: *Served, id: u32) !*mtp_mod.MtpSlotState {
        if (self.mtp_slots.get(id)) |ms| return ms;
        const ms = try gpa.create(mtp_mod.MtpSlotState);
        errdefer gpa.destroy(ms);
        ms.* = .{};
        try self.mtp_slots.put(gpa, id, ms);
        return ms;
    }

    fn releaseSlot(self: *Served, id: u32) void {
        mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&self.loaded));
        if (self.slots.fetchRemove(id)) |kv| {
            // O(1) tombstone in persistent batched GDN/PLE groups (ZERO GPU ops).
            mtp_mod.tombstoneSlotInPersistentGroup(&self.loaded, kv.value);
            kv.value.deinit();
            gpa.destroy(kv.value);
        }
        if (self.mtp_slots.fetchRemove(id)) |kv| {
            if (kv.value.dflash2_state) |*ds| {
                self.loaded.df2_kv_pool.tombstoneSlot(dflash2_mod.Dflash2GroupKvPool.slotKey(ds));
            }
            kv.value.deinit();
            gpa.destroy(kv.value);
        }
        if (self.open_verify_slot) |os| if (os == id) {
            self.open_verify_slot = null;
        };
        // O(1) tombstone in persistent W=1 GDN pool (ZERO GPU ops).
        self.loaded.gdn_scratch.tombstoneW1Slot(id);
        // The released slot's GDN state handles are freed by the engine; their addresses can be recycled
        // by another slot's next state, so drop every batched GDN state cache entry (ABA guard). Cheap
        // no-op beyond an epoch bump when the cache is disabled/empty.
        self.loaded.gdn_scratch.invalidateBatCache();
        if (self.native_caches.fetchRemove(id)) |kv| {
            kv.value.deinit();
        }
    }

    fn deinit(self: *Served) void {
        if (self.zero_mlx) {
            self.followZeroMlxCbDispatches(false);
        } else {
            self.cb_limits.restore();
        }
        mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&self.loaded));
        mtp_mod.clearPersistentGroupsForModel(@intFromPtr(&self.loaded));
        self.loaded.trunk_kv_pool.deinit();
        var it = self.slots.valueIterator();
        while (it.next()) |st| {
            st.*.deinit();
            gpa.destroy(st.*);
        }
        self.slots.deinit(gpa);
        var mit = self.mtp_slots.valueIterator();
        while (mit.next()) |ms| {
            ms.*.deinit();
            gpa.destroy(ms.*);
        }
        self.mtp_slots.deinit(gpa);
        var ncit = self.native_caches.valueIterator();
        while (ncit.next()) |nc| nc.*.deinit();
        self.native_caches.deinit(gpa);
        // Free `loaded` STRICTLY BEFORE `native_weights` so zero tensor handles outlive the mmap.
        self.loaded.deinit();
        if (comptime kit.has_quicksilver) {
            if (self.native_weights) |nw| {
                nw.deinit();
                self.native_weights = null;
            }
        }
        if (!self.zero_mlx) {
            if (self.pool_cap_held) {
                g_ssm_pool_caps.release(@intFromPtr(self));
                self.pool_cap_held = false;
            }
            wide_reserve.releaseAndDisarmIfLast();
        }
    }
};

fn servedOf(mp: *anyopaque) *Served {
    return @ptrCast(@alignCast(mp));
}

pub fn keepKey(_: *const abi.Parsed, key: abi.Str) callconv(.c) bool {
    if (kit.zeroMlxEnabled()) return false;
    return !ple_table.isUnusedModelKey(key.slice());
}

pub fn residentBytes(p: *const abi.Parsed, _: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) abi.Verdict {
    const c = cfg_mod.of(p);
    // Leave the vision tower out of the total safetensors size and count the whole PLE n-gram table, which is always held
    // in memory, so the host memory planner sees the GPU footprint plus the table (ple_table.residentPackBytes).
    const rows: u64 = if (ple_table.NgramHash.init(c.vocab_size, c.ngram_size, c.heads_per_ngram, c.ngram_vocab_base, c.ngram_vocab_divisor, c.ngram_seed, 0, c.ngram_eos)) |h| h.total_rows else |_| 0;
    // A table outside the pack (its block, or MLX_SERVE_QWEN4_NGRAM_TABLE, which load.zig reads first) is not in `shards`.
    const external = c.ple_ngram_table.present or std.c.getenv("MLX_SERVE_QWEN4_NGRAM_TABLE") != null;
    out.* = ple_table.residentPackBytes(shards, c.ple_ngram_format, rows, external);
    return .ok;
}

pub fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = cfg_mod.of(p);
    out.* = .{
        .ssm_checkpoint = c.ssmCheckpointBytes(),
    };
}

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = cfg_mod.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const n = @min(if (span) |s| s.count else c.num_hidden_layers, cap);
    for (out[0..n], first..) |*l, li| {
        l.* = if (c.isFullLayer(@intCast(li)))
            .{ .kind = .full, .kv_heads = c.num_key_value_heads, .k_dim = c.head_dim, .v_dim = c.head_dim }
        else
            .{ .kind = .linear };
    }
    return n;
}

fn rawHostOfLoadCtx(ctx: *const abi.LoadCtx) ?*const anyopaque {
    if (!@hasField(abi.LoadCtx, "host")) return null;
    if (ctx.size < @offsetOf(abi.LoadCtx, "host") + @sizeOf(@FieldType(abi.LoadCtx, "host"))) return null;
    return ctx.host;
}

// ── Zero-MLX ABI Edge Marshalling Helpers ────────────────────────────────────

fn copyForwardSafe(src: *const abi.Forward) abi.Forward {
    var dst: abi.Forward = std.mem.zeroes(abi.Forward);
    const n = if (src.size == 0) @sizeOf(abi.Forward) else @min(@as(usize, src.size), @sizeOf(abi.Forward));
    @memcpy(@as([*]u8, @ptrCast(&dst))[0..n], @as([*]const u8, @ptrCast(src))[0..n]);
    return dst;
}

const EdgeImports = struct {
    ids: mlx.mlx_array = .{ .ctx = null },
    suppress_mask: mlx.mlx_array = .{ .ctx = null },
    hidden_in: mlx.mlx_array = .{ .ctx = null },
    embeds: mlx.mlx_array = .{ .ctx = null },
    mask_add: mlx.mlx_array = .{ .ctx = null },
    key_mask: mlx.mlx_array = .{ .ctx = null },
    media: mlx.mlx_array = .{ .ctx = null },
    mrope: mlx.mlx_array = .{ .ctx = null },

    fn deinit(self: *EdgeImports) void {
        inline for (.{ "ids", "suppress_mask", "hidden_in", "embeds", "mask_add", "key_mask", "media", "mrope" }) |name| {
            const p = &@field(self, name);
            if (p.ctx != null) {
                _ = mlx.mlx_array_free(p.*);
                p.* = .{ .ctx = null };
            }
        }
    }
};

fn importEdgeField(
    comptime field_name: []const u8,
    f_local: *abi.Forward,
    src: *const abi.Forward,
    dst_slot: *mlx.mlx_array,
) !void {
    if (!@hasField(abi.Forward, field_name)) return;
    const fits = src.size == 0 or src.size >= @offsetOf(abi.Forward, field_name) + @sizeOf(abi.Array);
    if (!fits) return;
    const raw_a = @field(src, field_name);
    if (raw_a.ctx == null) return;
    const imported = try kit.importEdgeArray(.{ .ctx = raw_a.ctx });
    dst_slot.* = imported;
    @field(f_local, field_name) = .{ .ctx = imported.ctx };
}

fn importIntoForward(f_local: *abi.Forward, src: *const abi.Forward, imp: *EdgeImports) !void {
    try importEdgeField("ids", f_local, src, &imp.ids);
    if (src.size == 0 or src.size >= @offsetOf(abi.Forward, "suppress_mask") + @sizeOf(abi.Array)) {
        if (src.suppress_mask.ctx != null) {
            const imported = try kit.importEdgeSuppressMask(.{ .ctx = src.suppress_mask.ctx });
            imp.suppress_mask = imported;
            f_local.suppress_mask = .{ .ctx = imported.ctx };
        }
    }
    try importEdgeField("hidden_in", f_local, src, &imp.hidden_in);
    try importEdgeField("embeds", f_local, src, &imp.embeds);
    try importEdgeField("mask_add", f_local, src, &imp.mask_add);
    try importEdgeField("key_mask", f_local, src, &imp.key_mask);
    try importEdgeField("media", f_local, src, &imp.media);
    try importEdgeField("mrope", f_local, src, &imp.mrope);
}

const EdgeForwardGuard = struct {
    f: abi.Forward = std.mem.zeroes(abi.Forward),
    handles: [mtp_mod.max_group_lanes]abi.Handle = @splat(null),
    n_handles: usize = 0,
    imports: EdgeImports = .{},

    fn initInPlace(self: *EdgeForwardGuard, sv: *Served, src: *const abi.Forward) !void {
        self.* = .{};
        self.f = copyForwardSafe(src);
        errdefer self.deinit();

        const n_caches: usize = if (src.mode == .batched_rows and src.positions.len > 1)
            src.positions.len
        else if (src.caches.len > 0)
            src.caches.len
        else if (src.slots.len > 0)
            src.slots.len
        else
            1;
        if (n_caches > self.handles.len) return error.TooManySlots;

        for (0..n_caches) |i| {
            const sid: u32 = if (src.slots.len > i) src.slots.slice()[i] else @intCast(i);
            const nc = try sv.nativeCacheFor(sid);
            self.handles[i] = nc.handle();
        }
        self.n_handles = n_caches;
        self.f.cache_ops = &native_cache_mod.ops;
        self.f.caches = abi.Span(abi.Handle).of(self.handles[0..n_caches]);

        // Import all edge arrays BEFORE mutating any NativeSlotCache so an import error leaves cache state intact.
        try importIntoForward(&self.f, src, &self.imports);

        for (0..n_caches) |i| {
            if (src.positions.len > i) {
                const sid: u32 = if (src.slots.len > i) src.slots.slice()[i] else @intCast(i);
                const nc = sv.native_caches.get(sid).?;
                const pos_u: u64 = src.positions.slice()[i];
                if (pos_u == 0) {
                    nc.resetKeepCapacity();
                } else {
                    nc.truncate(pos_u);
                }
            }
        }
    }

    fn deinit(self: *EdgeForwardGuard) void {
        self.imports.deinit();
    }
};

const EdgeGroupGuard = struct {
    fs: []abi.Forward = &.{},
    handles: []abi.Handle = &.{},
    imports: []EdgeImports = &.{},
    init_n: usize = 0,

    fn init(sv: *Served, srcs: []const abi.Forward) !EdgeGroupGuard {
        const nu = srcs.len;
        var g: EdgeGroupGuard = .{};
        g.fs = try gpa.alloc(abi.Forward, nu);
        errdefer gpa.free(g.fs);
        g.handles = try gpa.alloc(abi.Handle, nu);
        errdefer gpa.free(g.handles);
        g.imports = try gpa.alloc(EdgeImports, nu);
        errdefer gpa.free(g.imports);
        @memset(g.handles, null);
        @memset(g.imports, .{});
        errdefer for (g.imports[0..g.init_n]) |*imp| imp.deinit();

        // Phase 1: allocate cache handles and import all edge arrays before truncating/resetting any cache.
        for (srcs, 0..) |*src, k| {
            g.fs[k] = copyForwardSafe(src);
            const sid: u32 = if (src.slots.len > 0) src.slots.slice()[0] else @intCast(k);
            const nc = try sv.nativeCacheFor(sid);
            g.handles[k] = nc.handle();
            g.fs[k].cache_ops = &native_cache_mod.ops;
            g.fs[k].caches = abi.Span(abi.Handle).of(g.handles[k .. k + 1]);
            g.init_n = k + 1;
            try importIntoForward(&g.fs[k], src, &g.imports[k]);
        }
        // Phase 2: all imports succeeded; apply position resets/truncations atomically across the group.
        for (srcs, 0..) |*src, k| {
            if (src.positions.len > 0) {
                const sid: u32 = if (src.slots.len > 0) src.slots.slice()[0] else @intCast(k);
                const nc = sv.native_caches.get(sid).?;
                const pos_u: u64 = src.positions.slice()[0];
                if (pos_u == 0) {
                    nc.resetKeepCapacity();
                } else {
                    nc.truncate(pos_u);
                }
            }
        }
        return g;
    }

    fn deinit(self: *EdgeGroupGuard) void {
        for (self.imports[0..self.init_n]) |*imp| imp.deinit();
        if (self.imports.len > 0) gpa.free(self.imports);
        if (self.handles.len > 0) gpa.free(self.handles);
        if (self.fs.len > 0) gpa.free(self.fs);
        self.* = .{};
    }
};

fn freeInternalForwardOut(out: *abi.ForwardOut, capture_len: usize) void {
    if (out.logits.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
        out.logits = .{};
    }
    if (out.hidden.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
        out.hidden = .{};
    }
    if (out.captured) |caps| {
        for (0..capture_len) |ci| {
            if (caps[ci].ctx != null) {
                _ = mlx.mlx_array_free(.{ .ctx = caps[ci].ctx });
                caps[ci] = .{};
            }
        }
    }
    if (@hasField(abi.ForwardOut, "draft_probs")) {
        const has_dp = out.size == 0 or out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array);
        if (has_dp and out.draft_probs.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = out.draft_probs.ctx });
            out.draft_probs = .{};
        }
    }
}

fn freeExportedForwardOut(out: *abi.ForwardOut, capture_len: usize) void {
    if (out.logits.ctx != null) {
        kit.freeEdgeArray(.{ .ctx = out.logits.ctx });
        out.logits = .{};
    }
    if (out.hidden.ctx != null) {
        kit.freeEdgeArray(.{ .ctx = out.hidden.ctx });
        out.hidden = .{};
    }
    if (out.captured) |caps| {
        for (0..capture_len) |ci| {
            if (caps[ci].ctx != null) {
                kit.freeEdgeArray(.{ .ctx = caps[ci].ctx });
                caps[ci] = .{};
            }
        }
    }
    if (@hasField(abi.ForwardOut, "draft_probs")) {
        const has_dp = out.size == 0 or out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array);
        if (has_dp and out.draft_probs.ctx != null) {
            kit.freeEdgeArray(.{ .ctx = out.draft_probs.ctx });
            out.draft_probs = .{};
        }
    }
}

fn exportForwardOut(out: *abi.ForwardOut, capture_len: usize) !void {
    errdefer freeInternalForwardOut(out, capture_len);

    var exp_logits: mlx.mlx_array = .{ .ctx = null };
    errdefer kit.freeEdgeArray(exp_logits);
    if (out.logits.ctx != null) {
        const internal: mlx.mlx_array = .{ .ctx = out.logits.ctx };
        out.logits = .{};
        defer _ = mlx.mlx_array_free(internal);
        exp_logits = try kit.exportEdgeArray(internal);
    }

    var exp_hidden: mlx.mlx_array = .{ .ctx = null };
    errdefer kit.freeEdgeArray(exp_hidden);
    if (out.hidden.ctx != null) {
        const internal: mlx.mlx_array = .{ .ctx = out.hidden.ctx };
        out.hidden = .{};
        defer _ = mlx.mlx_array_free(internal);
        exp_hidden = try kit.exportEdgeArray(internal);
    }

    var exp_dp: mlx.mlx_array = .{ .ctx = null };
    errdefer kit.freeEdgeArray(exp_dp);
    const has_dp = @hasField(abi.ForwardOut, "draft_probs") and
        (out.size == 0 or out.size >= @offsetOf(abi.ForwardOut, "draft_probs") + @sizeOf(abi.Array));
    if (@hasField(abi.ForwardOut, "draft_probs")) {
        if (has_dp and out.draft_probs.ctx != null) {
            const internal: mlx.mlx_array = .{ .ctx = out.draft_probs.ctx };
            out.draft_probs = .{};
            defer _ = mlx.mlx_array_free(internal);
            exp_dp = try kit.exportEdgeArray(internal);
        }
    }

    var exp_caps_done: usize = 0;
    errdefer if (out.captured) |caps| {
        for (0..exp_caps_done) |ci| {
            if (caps[ci].ctx != null) {
                kit.freeEdgeArray(.{ .ctx = caps[ci].ctx });
                caps[ci] = .{};
            }
        }
    };
    if (out.captured) |caps| {
        for (0..capture_len) |ci| {
            if (caps[ci].ctx != null) {
                const internal: mlx.mlx_array = .{ .ctx = caps[ci].ctx };
                caps[ci] = .{};
                defer _ = mlx.mlx_array_free(internal);
                const exported = try kit.exportEdgeArray(internal);
                caps[ci] = .{ .ctx = exported.ctx };
            }
            exp_caps_done = ci + 1;
        }
    }

    if (exp_logits.ctx != null) out.logits = .{ .ctx = exp_logits.ctx };
    if (exp_hidden.ctx != null) out.hidden = .{ .ctx = exp_hidden.ctx };
    if (@hasField(abi.ForwardOut, "draft_probs")) {
        if (has_dp and exp_dp.ctx != null) out.draft_probs = .{ .ctx = exp_dp.ctx };
    }
}

fn truncateNativeCacheToRoundPos(sv: *Served, slot_id: u32, round_pos: u64) void {
    if (round_pos == 0) return;
    if (sv.native_caches.get(slot_id)) |nc| {
        nc.truncate(round_pos);
    }
}

fn prewarmZeroMlxPrefillSlabsIfEnabled(c: *const cfg_mod.Config, s: mlx.mlx_stream) void {
    if (!wide_reserve.isEnabled() or !mlx.streamIsGpu(s) or c.hidden_size < 2048) return;
    const raw = std.c.getenv("MLX_SERVE_QWEN4_PREWARM_POOL_M") orelse return;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    const parsed = std.fmt.parseInt(i32, trimmed, 10) catch 0;
    const pool_m: c_int = std.math.clamp(parsed, 0, 32768);
    if (pool_m < 4096) return;

    // Hold full target slab concurrency simultaneously so SlabPool allocates, 16 KiB page-faults,
    // and registers Metal residency for all Request #1 prefill transients + persistent KV/QSA/GDN/
    // DFlash2 slabs during server boot (eliminating mid-prefill newBuffer/OS page-fault stalls).
    const SlabSpec = struct { d1: ?c_int, d2: c_int, count: usize };
    const specs = [_]SlabSpec{
        // Large prefill transients (reuses attn.prewarmIfEnabled's 1x512 + 2x384 + 3x192 MiB)
        .{ .d1 = null, .d2 = 12288, .count = 2 }, // 512 MiB class (d1 = pool_m)
        .{ .d1 = null, .d2 = 10240, .count = 4 }, // 384 MiB class (d1 = pool_m)
        .{ .d1 = null, .d2 = 2048, .count = 5 }, // 96 MiB class (2 prior + 3 Request #1)
        .{ .d1 = 32768, .d2 = 1024, .count = 1 }, // 64 MiB class
        .{ .d1 = 16384, .d2 = 1024, .count = 20 }, // 32 MiB class (10 full-attn K+V caches)
        .{ .d1 = 12288, .d2 = 1024, .count = 3 }, // 24 MiB class (+2 eliminates Request #1 18 MB miss)
        .{ .d1 = 6144, .d2 = 1024, .count = 23 }, // 12 MiB class (QSA kv_preq + DFlash2 caps)
        .{ .d1 = 3072, .d2 = 1024, .count = 10 }, // 6 MiB class
        .{ .d1 = 1536, .d2 = 1024, .count = 3 }, // 3 MiB class
        .{ .d1 = 1024, .d2 = 1024, .count = 26 }, // 2 MiB class
        .{ .d1 = 768, .d2 = 1024, .count = 14 }, // 1.5 MiB class (+2 eliminates Request #1 1.33 MB misses)
        .{ .d1 = 512, .d2 = 1024, .count = 112 }, // 1 MiB class (30 GDN states + intermediates)
        .{ .d1 = 384, .d2 = 1024, .count = 12 }, // 0.75 MiB class
        .{ .d1 = 256, .d2 = 1024, .count = 12 }, // 0.5 MiB class
        .{ .d1 = 128, .d2 = 1024, .count = 56 }, // 0.25 MiB class
        .{ .d1 = 96, .d2 = 1024, .count = 68 }, // 0.1875 MiB class
    };
    if (comptime kit.has_quicksilver and @hasDecl(kit.qs.mlx, "topUpPoolSpecs")) {
        var warm_specs: [specs.len]kit.qs.pool.WarmSpec = undefined;
        var target_slabs: usize = 0;
        for (specs, 0..) |sp, idx| {
            const rows: usize = @intCast(sp.d1 orelse pool_m);
            const cols: usize = @intCast(sp.d2);
            warm_specs[idx] = .{
                .bytes = rows * cols * 2, // bfloat16 = 2 bytes
                .count = sp.count,
            };
            target_slabs += sp.count;
        }
        const st = kit.qs.mlx.topUpPoolSpecs(&warm_specs, 8 * 1024 * 1024 * 1024);
        log.info("[qwen4_hint8] topped up {d}/{d} Zero-MLX SlabPool prefill slabs via topUpPoolSpecs ({d:.1} MB, M={d})\n", .{
            st.slabs,
            target_slabs,
            @as(f64, @floatFromInt(st.bytes)) / (1024.0 * 1024.0),
            pool_m,
        });
        return;
    }
    const max_slabs: usize = comptime blk_sum: {
        var total: usize = 0;
        for (specs) |sp| total += sp.count;
        break :blk_sum total;
    };
    var bufs: [max_slabs]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (&bufs) |*b| {
        if (b.ctx != null) {
            _ = mlx.mlx_array_free(b.*);
            b.* = .{ .ctx = null };
        }
    };
    var n_ok: usize = 0;
    outer: for (specs) |sp| {
        const sh = [3]c_int{ 1, sp.d1 orelse pool_m, sp.d2 };
        for (0..sp.count) |_| {
            var arr = mlx.mlx_array_new();
            if (mlx.mlx_zeros(&arr, &sh, 3, .bfloat16, s) != 0) {
                _ = mlx.mlx_array_free(arr);
                break :outer;
            }
            bufs[n_ok] = arr;
            n_ok += 1;
        }
    }
    if (n_ok > 0) {
        const ev = mlx.mlx_vector_array_new_data(&bufs, n_ok);
        defer _ = mlx.mlx_vector_array_free(ev);
        mlx.check(mlx.mlx_eval(ev)) catch {};
        log.info("[qwen4_hint8] prewarmed {d} Zero-MLX SlabPool prefill slabs (M={d})\n", .{ n_ok, pool_m });
    }
}

pub fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const c = cfg_mod.of(ctx.parsed);
    env_file.loadDefaultsForPack(c.hint8.is_hint4l_experts);
    const zero_mlx = kit.zeroMlxEnabled();

    var native_weights_opt: ?*native_weights_mod.NativeWeightSource = null;
    var native_src_val: kit.abi.quant.Source = undefined;

    const src: *const kit.abi.quant.Source = if (zero_mlx) blk_src: {
        if (comptime kit.has_quicksilver) {
            const nw = native_weights_mod.NativeWeightSource.openDir(gpa, ctx.model_dir.slice()) catch |e| {
                log.err("[qwen4_hint8] ZERO-MLX NativeWeightSource.openDir failed: {s}\n", .{@errorName(e)});
                out.* = abi.Verdict.named(.failed, @errorName(e));
                return null;
            };
            native_weights_opt = nw;
            native_src_val = nw.asSource();
            break :blk_src &native_src_val;
        } else {
            unreachable;
        }
    } else blk_legacy: {
        // Bind `Host.kernel` + `HostGpu.launch` (`mlxlc`) BEFORE `load_mod.load` and any prewarm so
        // 100% of custom Metal kernels from both `qwen4_hint8` and `turbonax` register with `mlxlc`.
        _ = kit.metal_launch.bindHost(rawHostOfLoadCtx(ctx));
        break :blk_legacy ctx.weights orelse {
            out.* = abi.Verdict.refuse(.failed, "qwen4_hint8: LoadCtx.weights is null");
            return null;
        };
    };

    const s: mlx.mlx_stream = if (zero_mlx)
        mlx.gpuStream()
    else if (ctx.stream.ctx != null)
        .{ .ctx = ctx.stream.ctx }
    else
        mlx.gpuStream();

    if (zero_mlx) {
        log.info("[qwen4_hint8] ZERO-MLX Native Metal mode ACTIVE (0% libmlx weights/KV/compute)\n", .{});
    }

    const loaded = load_mod.load(gpa, c, ctx.model_dir.slice(), src, s) catch |e| {
        if (comptime kit.has_quicksilver) {
            if (native_weights_opt) |nw| nw.deinit();
        }
        log.err("[qwen4_hint8] load failed: {s}\n", .{@errorName(e)});
        out.* = abi.Verdict.named(.failed, @errorName(e));
        return null;
    };
    if (comptime kit.has_quicksilver) {
        if (native_weights_opt) |nw| {
            // Pre-fault clean read-only pages of `embed_tokens.weight` (1 byte per 16 KB page,
            // zero extra memory) so Request #1's scattered vocab gather does not take OS page faults.
            const embed_names = [_][]const u8{
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "model.embed_tokens.weight",
            };
            for (embed_names) |ename| {
                if (nw.shards.getBytes(ename)) |eb| {
                    var acc: u8 = 0;
                    var off: usize = 0;
                    while (off < eb.len) : (off += 16384) {
                        acc ^= eb[off];
                    }
                    std.mem.doNotOptimizeAway(acc);
                    break;
                }
            }
            log.info("[qwen4_hint8] native_weights: cached={d} aligned={d} ({d:.1} MB in {d} slabs) max_mb={d} fails={d} err={s}\n", .{
                nw.cachedCount(),
                nw.aligned_arena.copied_tensor_count,
                @as(f64, @floatFromInt(nw.aligned_arena.total_copied_bytes)) / (1024.0 * 1024.0),
                nw.aligned_arena.slabs.items.len,
                nw.align_max_bytes >> 20,
                nw.align_fail_count,
                nw.align_last_err orelse "none",
            });
        }
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_POOL_CAP_MB")) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        const cap_mb = std.fmt.parseInt(usize, trimmed, 10) catch 0;
        if (cap_mb > 0 and cap_mb <= 32768) {
            var prev_cap: usize = 0;
            if (mlx.mlx_set_cache_limit(&prev_cap, cap_mb * 1024 * 1024) == 0) {
                log.info("[qwen4_hint8] {s} cap set to {d} MB (was {d} MB)\n", .{
                    if (zero_mlx) "Quicksilver SlabPool" else "MLX buffer-pool",
                    cap_mb,
                    prev_cap >> 20,
                });
            }
        }
    }
    if (!zero_mlx) {
        wide_reserve.acquireAndArmIfEnabled();
    }
    @import("attn.zig").prewarmIfEnabled(s);
    @import("gdn.zig").prewarmIfEnabled(s);
    @import("hint8_moe.zig").prewarmIfEnabledForConfig(c, s);
    @import("hc.zig").prewarmIfEnabled(s);
    @import("ple.zig").prewarmIfEnabled(s);
    @import("mtp.zig").prewarmIfEnabled(s);

    // Move the model to its final heap address BEFORE any model-pointer prewarm: model.zig keys its
    // compile registry by `@intFromPtr(m)` and stores `m` inside each compiled closure, so prewarming
    // a stack temporary leaked dead-address entries that real requests never hit.
    const sv = gpa.create(Served) catch {
        var l = loaded;
        l.deinit();
        if (comptime kit.has_quicksilver) {
            if (native_weights_opt) |nw| nw.deinit();
        }
        if (!zero_mlx) wide_reserve.releaseAndDisarmIfLast();
        out.* = abi.Verdict.refuse(.failed, "qwen4_hint8: out of memory");
        return null;
    };
    sv.* = .{
        .loaded = loaded,
        .caps = ctx.parsed.caps,
        .zero_mlx = zero_mlx,
        .native_weights = native_weights_opt,
        .cb_limits = if (zero_mlx) .{} else BatchCbLimits.initFromLoadCtx(ctx),
    };
    @import("gdn.zig").ensureScratch(c, &sv.loaded.gdn_scratch, s) catch {};
    if (sv.loaded.gdn_scratch.q_scale.ctx != null) {
        const sc_buf = [_]mlx.mlx_array{
            sv.loaded.gdn_scratch.q_scale,
            sv.loaded.gdn_scratch.k_scale,
            sv.loaded.gdn_scratch.ones_dk,
            sv.loaded.gdn_scratch.eps_arr,
        };
        const sc_ev = mlx.mlx_vector_array_new_data(&sc_buf, sc_buf.len);
        defer _ = mlx.mlx_vector_array_free(sc_ev);
        mlx.check(mlx.mlx_eval(sc_ev)) catch {};
    }
    @import("mtp.zig").prewarmVerifyDecodeIfEnabled(&sv.loaded, s);
    @import("model.zig").prewarmIfEnabled(&sv.loaded, s);
    if (zero_mlx) {
        // Synchronize all boot prewarms BEFORE prewarming prefill slabs and committing Metal
        // residency once, so AlignedWeightArena slabs, 30 GiB expert cache, and all 371 prefill
        // slabs are 100% wired in MTLResidencySet across the cool gate before Request #1 arrives.
        mlx.check(mlx.mlx_synchronize(s)) catch {};
        prewarmZeroMlxPrefillSlabsIfEnabled(c, s);
        if (comptime kit.has_quicksilver and @hasDecl(kit.qs.mlx, "commitResidency")) {
            kit.qs.mlx.commitResidency();
        }
    }
    out.* = .ok;
    return sv;
}

pub fn unload(mp: *anyopaque) callconv(.c) void {
    kit.clearSuppressMaskCache();
    hessian.deinit();
    const sv = servedOf(mp);
    sv.deinit();
    gpa.destroy(sv);
}

fn forwardBatchedChunked(sv: *Served, f: *const abi.Forward, out: *abi.ForwardOut, n_slots: usize) abi.Verdict {
    const cap = mtp_mod.max_group_lanes;
    const n_chunks = (n_slots + cap - 1) / cap;
    const has_mtp = (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;

    const all_slots = gpa.alloc(*model_mod.SlotState, n_slots) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(all_slots);
    const all_mtp = gpa.alloc(?*mtp_mod.MtpSlotState, n_slots) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(all_mtp);
    for (0..n_slots) |si| {
        const sid: u32 = if (f.slots.len > si) f.slots.slice()[si] else @intCast(si);
        all_slots[si] = sv.slotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        all_mtp[si] = if (has_mtp)
            sv.mtpSlotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e))
        else
            null;
    }

    const logit_parts = gpa.alloc(mlx.mlx_array, n_chunks) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(logit_parts);
    const hid_parts = gpa.alloc(mlx.mlx_array, n_chunks) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(hid_parts);
    var done: usize = 0;
    defer for (0..done) |ci| {
        if (logit_parts[ci].ctx != null) _ = mlx.mlx_array_free(logit_parts[ci]);
        if (hid_parts[ci].ctx != null) _ = mlx.mlx_array_free(hid_parts[ci]);
    };

    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(true);
    } else {
        sv.maybeRaiseWarmPoolCap(cap);
        sv.cb_limits.follow(batchCbLimitsEnabled());
    }
    mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));

    const tok_all = f.tokens.slice();
    const pos_all = f.positions.slice();
    const sl_all = f.slots.slice();
    const cache_all = f.caches.slice();
    var base: usize = 0;
    while (base < n_slots) : (base += cap) {
        const len = @min(cap, n_slots - base);
        var sub_f = copyForwardSafe(f);
        sub_f.tokens = abi.Span(u32).of(tok_all[base .. base + len]);
        sub_f.positions = abi.Span(u32).of(pos_all[base .. base + len]);
        var sub_sids: [cap]u32 = undefined;
        for (0..len) |i| {
            sub_sids[i] = if (sl_all.len > base + i) sl_all[base + i] else @intCast(base + i);
        }
        sub_f.slots = abi.Span(u32).of(sub_sids[0..len]);
        if (!sv.zero_mlx) {
            sub_f.caches = abi.Span(abi.Handle).of(cache_all[base .. base + len]);
        }

        var sub_guard: EdgeForwardGuard = .{};
        defer if (sv.zero_mlx) sub_guard.deinit();
        const sub_eff: *const abi.Forward = if (sv.zero_mlx) blk_sg: {
            sub_guard.initInPlace(sv, &sub_f) catch |e| return abi.Verdict.named(.failed, @errorName(e));
            break :blk_sg &sub_guard.f;
        } else &sub_f;

        var sub_out: abi.ForwardOut = std.mem.zeroes(abi.ForwardOut);
        sub_out.size = out.size;
        model_mod.forwardBatched(&sv.loaded, all_slots[base .. base + len], all_mtp[base .. base + len], sub_eff, &sub_out) catch |e| {
            freeInternalForwardOut(&sub_out, 0);
            return abi.Verdict.named(.failed, @errorName(e));
        };
        logit_parts[done] = .{ .ctx = sub_out.logits.ctx };
        hid_parts[done] = .{ .ctx = sub_out.hidden.ctx };
        done += 1;
    }

    var cat_logits = mlx.mlx_array_new();
    defer if (cat_logits.ctx != null) {
        _ = mlx.mlx_array_free(cat_logits);
    };
    {
        const lv = mlx.mlx_vector_array_new_data(logit_parts.ptr, done);
        defer _ = mlx.mlx_vector_array_free(lv);
        mlx.check(mlx.mlx_concatenate_axis(&cat_logits, lv, 0, sv.loaded.s)) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    out.logits = .{ .ctx = cat_logits.ctx };
    cat_logits = .{ .ctx = null };

    if (f.want_hidden and done > 0 and hid_parts[0].ctx != null) {
        var cat_hid = mlx.mlx_array_new();
        defer if (cat_hid.ctx != null) {
            _ = mlx.mlx_array_free(cat_hid);
        };
        {
            const hv = mlx.mlx_vector_array_new_data(hid_parts.ptr, done);
            defer _ = mlx.mlx_vector_array_free(hv);
            mlx.check(mlx.mlx_concatenate_axis(&cat_hid, hv, 0, sv.loaded.s)) catch |e| {
                freeInternalForwardOut(out, 0);
                return abi.Verdict.named(.failed, @errorName(e));
            };
        }
        out.hidden = .{ .ctx = cat_hid.ctx };
        cat_hid = .{ .ctx = null };
    }
    if (sv.zero_mlx) {
        exportForwardOut(out, 0) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    if (!abi.declaresMode(sv.caps, f.mode)) {
        return abi.Verdict.refuse(.unsupported, "qwen4_hint8: forward mode not declared");
    }

    // Validate batched_rows upfront BEFORE EdgeForwardGuard mutates any NativeSlotCache or allocates slots.
    if (f.mode == .batched_rows) {
        if (f.rows != 1 or f.ids.ctx != null) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: batched_rows requires rows==1");
        }
        const n_slots = f.positions.len;
        if (n_slots == 0) {
            return abi.Verdict.refuse(.unsupported, "qwen4_hint8: batched_rows requires >= 1 slot");
        }
        if (f.tokens.len != n_slots) {
            return abi.Verdict.named(.failed, "InvalidTokenCount");
        }
        if (!sv.zero_mlx and (f.cache_ops == null or f.caches.len < n_slots)) {
            return abi.Verdict.named(.failed, "MissingCacheHandle");
        }
        // Reject duplicate slot IDs (or duplicate cache handles on Stock MLX) across the entire batch.
        for (0..n_slots) |i| {
            const sid_i: u32 = if (f.slots.len > i) f.slots.slice()[i] else @intCast(i);
            const ch_i: abi.Handle = if (!sv.zero_mlx) f.caches.slice()[i] else null;
            for (0..i) |j| {
                const sid_j: u32 = if (f.slots.len > j) f.slots.slice()[j] else @intCast(j);
                if (sid_i == sid_j or (!sv.zero_mlx and ch_i != null and f.caches.slice()[j] == ch_i)) {
                    return abi.Verdict.named(.failed, "DuplicateBatchSlot");
                }
            }
        }
        if (n_slots > mtp_mod.max_group_lanes) {
            return forwardBatchedChunked(sv, f, out, n_slots);
        }
    }

    var edge_guard: EdgeForwardGuard = .{};
    defer if (sv.zero_mlx) edge_guard.deinit();
    const f_eff: *const abi.Forward = if (sv.zero_mlx) blk_edge: {
        edge_guard.initInPlace(sv, f) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_edge &edge_guard.f;
    } else f;

    if (f_eff.mode == .batched_rows) {
        const n_slots = f_eff.positions.len;
        if (n_slots > 1) {
            if (sv.zero_mlx) {
                sv.followZeroMlxCbDispatches(true);
            } else {
                sv.maybeRaiseWarmPoolCap(n_slots);
                sv.cb_limits.follow(batchCbLimitsEnabled());
            }
            var slots_buf: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
            var mtp_buf: [mtp_mod.max_group_lanes]?*mtp_mod.MtpSlotState = undefined;
            const has_mtp = (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;
            for (0..n_slots) |si| {
                const sid: u32 = if (f_eff.slots.len > si) f_eff.slots.slice()[si] else @intCast(si);
                slots_buf[si] = sv.slotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e));
                mtp_buf[si] = if (has_mtp)
                    sv.mtpSlotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e))
                else
                    null;
            }
            mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
            mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
            model_mod.forwardBatched(&sv.loaded, slots_buf[0..n_slots], mtp_buf[0..n_slots], f_eff, out) catch |e| {
                if (sv.zero_mlx) freeInternalForwardOut(out, f_eff.capture_layers.len);
                return abi.Verdict.named(.failed, @errorName(e));
            };
            if (sv.zero_mlx) {
                exportForwardOut(out, f_eff.capture_layers.len) catch |e| return abi.Verdict.named(.failed, @errorName(e));
            }
            return .ok;
        }
    }
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(false);
    } else {
        sv.cb_limits.follow(false);
    }
    const slot_id: u32 = if (f_eff.slots.len > 0) f_eff.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const mtp_slot: ?*mtp_mod.MtpSlotState = if ((sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null)
        sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e))
    else
        null;
    const pos0: u32 = if (f_eff.positions.len > 0) f_eff.positions.slice()[0] else 0;
    // Let `model.forward` retain `slot.kv_pool_bound` across a short solo prompt's chunk -> final-token tail
    // call (or flush it when exceeding `kv_pool_cap`), while always flushing GDN/PLE persistent group bindings.
    if (pos0 > 0 and (slot.gdn_group_bound or slot.ple_group_bound)) {
        if (f_eff.cache_ops) |cops| {
            if (f_eff.caches.len > 0) {
                mtp_mod.flushSlotFromPersistentGroup(&sv.loaded, slot, f_eff.caches.slice()[0], cops) catch |e|
                    return abi.Verdict.named(.failed, @errorName(e));
            }
        }
    }
    mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    model_mod.forward(&sv.loaded, slot, mtp_slot, f_eff, out) catch |e| {
        if (sv.zero_mlx) freeInternalForwardOut(out, f_eff.capture_layers.len);
        return abi.Verdict.named(.failed, @errorName(e));
    };
    if (sv.zero_mlx) {
        exportForwardOut(out, f_eff.capture_layers.len) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

fn forwardGroupSerial(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, nu: usize) abi.Verdict {
    for (0..nu) |k| {
        const v = forward(mp, &fs[k], &outs[k]);
        if (!v.isOk()) return v;
    }
    return .ok;
}

pub fn forwardGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    if (n == 0) return .ok;
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    const nu: usize = @intCast(n);
    if (nu == 1 or nu > mtp_mod.max_group_lanes) {
        return forwardGroupSerial(mp, fs, outs, nu);
    }
    const cache_ops0 = if (sv.zero_mlx) &native_cache_mod.ops else (fs[0].cache_ops orelse return forwardGroupSerial(mp, fs, outs, nu));
    for (0..nu) |k| {
        const fk = &fs[k];
        if (!abi.declaresMode(sv.caps, fk.mode)) return forwardGroupSerial(mp, fs, outs, nu);
        if (fk.mode == .batched_rows or fk.mode == .verify) return forwardGroupSerial(mp, fs, outs, nu);
        if (fk.rows == 0) return forwardGroupSerial(mp, fs, outs, nu);
        if (!sv.zero_mlx) {
            if (fk.caches.len == 0 or fk.cache_ops == null) return forwardGroupSerial(mp, fs, outs, nu);
            if (fk.cache_ops.? != cache_ops0) return forwardGroupSerial(mp, fs, outs, nu);
        }
        if (fk.slots.len == 0) return forwardGroupSerial(mp, fs, outs, nu);
        const sid_k = fk.slots.slice()[0];
        const cache_k: abi.Handle = if (!sv.zero_mlx) fk.caches.slice()[0] else null;
        for (0..k) |j| {
            if (fs[j].slots.slice()[0] == sid_k or (!sv.zero_mlx and fs[j].caches.slice()[0] == cache_k)) {
                return forwardGroupSerial(mp, fs, outs, nu);
            }
        }
    }
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(true);
    } else {
        sv.maybeRaiseWarmPoolCap(nu);
        sv.cb_limits.follow(batchCbLimitsEnabled());
    }
    var grp_guard: EdgeGroupGuard = .{};
    defer if (sv.zero_mlx) grp_guard.deinit();
    const fs_eff: []const abi.Forward = if (sv.zero_mlx) blk_g: {
        grp_guard = EdgeGroupGuard.init(sv, fs[0..nu]) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_g grp_guard.fs;
    } else fs[0..nu];

    const has_mtp = (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;
    const slots = gpa.alloc(*model_mod.SlotState, nu) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(slots);
    const mtp_slots = gpa.alloc(?*mtp_mod.MtpSlotState, nu) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    defer gpa.free(mtp_slots);
    for (0..nu) |k| {
        const sid = fs_eff[k].slots.slice()[0];
        slots[k] = sv.slotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = if (has_mtp)
            sv.mtpSlotFor(sid) catch |e| return abi.Verdict.named(.failed, @errorName(e))
        else
            null;
    }
    if (sv.open_verify_slot) |prev_sid| {
        if (sv.mtp_slots.get(prev_sid)) |prev_ms| prev_ms.clearOpenVerify();
        sv.open_verify_slot = null;
    }
    mtp_mod.clearLazyGdnCommitForModel(@intFromPtr(&sv.loaded));
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    model_mod.forwardPrefillGroup(&sv.loaded, slots, mtp_slots, fs_eff, outs[0..nu]) catch |e| {
        if (sv.zero_mlx) {
            for (0..nu) |k| freeInternalForwardOut(&outs[k], fs_eff[k].capture_layers.len);
        }
        return abi.Verdict.named(.failed, @errorName(e));
    };
    if (sv.zero_mlx) {
        for (0..nu) |k| {
            exportForwardOut(&outs[k], fs_eff[k].capture_layers.len) catch |e| {
                for (0..k) |done_k| freeExportedForwardOut(&outs[done_k], fs_eff[done_k].capture_layers.len);
                for (k + 1..nu) |rem| freeInternalForwardOut(&outs[rem], fs_eff[rem].capture_layers.len);
                return abi.Verdict.named(.failed, @errorName(e));
            };
        }
    }
    return .ok;
}

pub fn releaseSlot(mp: *anyopaque, slot_id: u32) callconv(.c) void {
    servedOf(mp).releaseSlot(slot_id);
}

pub fn draftActive(mp: *anyopaque) callconv(.c) bool {
    const sv = servedOf(mp);
    if (sv.zero_mlx and !sv.caps.owns_decode_state) return false;
    return (sv.loaded.mtp != null and mtp_mod.configuredDraftDepth() > 0) or sv.loaded.dflash2 != null;
}

pub fn draftStep(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(false);
    } else {
        sv.cb_limits.follow(soloCbLimitsEnabled());
    }
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");

    var edge_guard: EdgeForwardGuard = .{};
    defer if (sv.zero_mlx) edge_guard.deinit();
    const f_eff: *const abi.Forward = if (sv.zero_mlx) blk_edge: {
        edge_guard.initInPlace(sv, f) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_edge &edge_guard.f;
    } else f;

    const slot_id: u32 = if (f_eff.slots.len > 0) f_eff.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    if (slot.gdn_group_bound or slot.ple_group_bound) {
        if (f_eff.cache_ops) |cops| {
            if (f_eff.caches.len > 0) {
                mtp_mod.flushSlotFromPersistentGroup(&sv.loaded, slot, f_eff.caches.slice()[0], cops) catch |e|
                    return abi.Verdict.named(.failed, @errorName(e));
            }
        }
    }
    mtp_mod.draftStep(&sv.loaded, mw_opt, slot, ms, f_eff, out) catch |e| {
        if (sv.zero_mlx) freeInternalForwardOut(out, f_eff.capture_layers.len);
        return abi.Verdict.named(.failed, @errorName(e));
    };
    if (sv.zero_mlx) {
        truncateNativeCacheToRoundPos(sv, slot_id, out.round.position);
        exportForwardOut(out, f_eff.capture_layers.len) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

pub fn draftVerify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(false);
    } else {
        sv.cb_limits.follow(soloCbLimitsEnabled());
    }
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");

    var edge_guard: EdgeForwardGuard = .{};
    defer if (sv.zero_mlx) edge_guard.deinit();
    const f_eff: *const abi.Forward = if (sv.zero_mlx) blk_edge: {
        edge_guard.initInPlace(sv, f) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_edge &edge_guard.f;
    } else f;

    const slot_id: u32 = if (f_eff.slots.len > 0) f_eff.slots.slice()[0] else 0;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    if (slot.gdn_group_bound or slot.ple_group_bound) {
        if (f_eff.cache_ops) |cops| {
            if (f_eff.caches.len > 0) {
                mtp_mod.flushSlotFromPersistentGroup(&sv.loaded, slot, f_eff.caches.slice()[0], cops) catch |e|
                    return abi.Verdict.named(.failed, @errorName(e));
            }
        }
    }
    if (sv.open_verify_slot) |prev_sid| {
        if (prev_sid != slot_id) {
            if (sv.mtp_slots.get(prev_sid)) |prev_ms| {
                prev_ms.clearOpenVerify();
            }
            sv.open_verify_slot = null;
        }
    }
    sv.open_verify_slot = slot_id;
    mtp_mod.draftVerify(&sv.loaded, mw_opt, slot, ms, f_eff, out) catch |e| {
        sv.open_verify_slot = null;
        if (sv.zero_mlx) freeInternalForwardOut(out, f_eff.capture_layers.len);
        return abi.Verdict.named(.failed, @errorName(e));
    };
    if (sv.zero_mlx) {
        exportForwardOut(out, f_eff.capture_layers.len) catch |e| {
            sv.open_verify_slot = null;
            return abi.Verdict.named(.failed, @errorName(e));
        };
    }
    return .ok;
}

pub fn draftFinish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    const slot_id = sv.open_verify_slot orelse return abi.Verdict.named(.failed, "MtpNoOpenVerify");
    sv.open_verify_slot = null;
    const slot = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    const ms = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    mtp_mod.draftFinish(&sv.loaded, mw_opt, slot, ms, accepted, out) catch |e| {
        if (sv.zero_mlx) freeInternalForwardOut(out, 0);
        return abi.Verdict.named(.failed, @errorName(e));
    };
    if (sv.zero_mlx) {
        truncateNativeCacheToRoundPos(sv, slot_id, out.round.position);
        exportForwardOut(out, 0) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    return .ok;
}

fn verdictFromError(sv: *const Served, comptime op: []const u8, err: anyerror) abi.Verdict {
    if (sv.zero_mlx) {
        var ebuf: [512]u8 = undefined;
        const msg = mlx.takeError(&ebuf) orelse "none";
        log.err("[qwen4_hint8][zero-mlx] {s} failed: {s} (qs_err={s})\n", .{ op, @errorName(err), msg });
    }
    return abi.Verdict.named(.failed, @errorName(err));
}

pub fn draftGroupWidth(mp: *anyopaque) callconv(.c) u32 {
    const sv = servedOf(mp);
    if (sv.loaded.dflash2 == null) return 1;
    return mtp_mod.configuredGroupWidth();
}

pub fn draftStepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no dflash2 drafter");
    if (n == 0) return .ok;
    if (n < 1 or n > mtp_mod.max_group_lanes) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: unsupported group size");
    const nu: usize = @intCast(n);
    // Reject duplicate slot IDs (or duplicate caches on Stock MLX) before mutating any state.
    for (0..nu) |k| {
        const sid_k: u32 = if (fs[k].slots.len > 0) fs[k].slots.slice()[0] else @intCast(k);
        const ch_k: abi.Handle = if (!sv.zero_mlx and fs[k].caches.len > 0) fs[k].caches.slice()[0] else null;
        for (0..k) |j| {
            const sid_j: u32 = if (fs[j].slots.len > 0) fs[j].slots.slice()[0] else @intCast(j);
            const ch_j: abi.Handle = if (!sv.zero_mlx and fs[j].caches.len > 0) fs[j].caches.slice()[0] else null;
            if (sid_k == sid_j or (!sv.zero_mlx and ch_k != null and ch_k == ch_j)) {
                return abi.Verdict.named(.failed, "DuplicateGroupSlot");
            }
        }
    }
    if (sv.open_verify_slot) |prev_sid| {
        if (sv.mtp_slots.get(prev_sid)) |prev_ms| prev_ms.clearOpenVerify();
        sv.open_verify_slot = null;
    }
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(nu >= 2);
    } else {
        if (nu >= 2) {
            sv.maybeRaiseWarmPoolCap(nu);
            sv.cb_limits.follow(batchCbLimitsEnabled());
        } else {
            sv.cb_limits.follow(soloCbLimitsEnabled());
        }
    }
    var grp_guard: EdgeGroupGuard = .{};
    defer if (sv.zero_mlx) grp_guard.deinit();
    const fs_eff: []const abi.Forward = if (sv.zero_mlx) blk_g: {
        grp_guard = EdgeGroupGuard.init(sv, fs[0..nu]) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_g grp_guard.fs;
    } else fs[0..nu];

    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    for (0..nu) |k| {
        const slot_id: u32 = if (fs_eff[k].slots.len > 0) fs_eff[k].slots.slice()[0] else @intCast(k);
        trunk_slots[k] = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    if (nu == 1 and (trunk_slots[0].gdn_group_bound or trunk_slots[0].ple_group_bound)) {
        if (fs_eff[0].cache_ops) |cops| {
            if (fs_eff[0].caches.len > 0) {
                mtp_mod.flushSlotFromPersistentGroup(&sv.loaded, trunk_slots[0], fs_eff[0].caches.slice()[0], cops) catch |e|
                    return abi.Verdict.named(.failed, @errorName(e));
            }
        }
    }
    const v = mtp_mod.draftStepGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], fs_eff, outs[0..nu]) catch |e| {
        if (sv.zero_mlx) {
            for (0..nu) |k| freeInternalForwardOut(&outs[k], fs_eff[k].capture_layers.len);
        }
        return verdictFromError(sv, "draftStepGroup", e);
    };
    if (sv.zero_mlx) {
        if (!v.isOk()) {
            for (0..nu) |k| freeInternalForwardOut(&outs[k], fs_eff[k].capture_layers.len);
            return v;
        }
        for (0..nu) |k| {
            const slot_id: u32 = if (fs_eff[k].slots.len > 0) fs_eff[k].slots.slice()[0] else @intCast(k);
            truncateNativeCacheToRoundPos(sv, slot_id, outs[k].round.position);
            exportForwardOut(&outs[k], fs_eff[k].capture_layers.len) catch |e| {
                for (0..k) |done_k| freeExportedForwardOut(&outs[done_k], fs_eff[done_k].capture_layers.len);
                for (k + 1..nu) |rem| freeInternalForwardOut(&outs[rem], fs_eff[rem].capture_layers.len);
                return verdictFromError(sv, "draftStepGroup.export", e);
            };
        }
    }
    return v;
}

pub fn draftVerifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    if (n == 0) return .ok;
    if (n > mtp_mod.max_group_lanes) return abi.Verdict.named(.failed, "InvalidVerifyGroup");
    const nu: usize = @intCast(n);
    // Reject duplicate slot IDs (or duplicate caches on Stock MLX) before mutating any state.
    for (0..nu) |k| {
        const sid_k: u32 = if (fs[k].slots.len > 0) fs[k].slots.slice()[0] else @intCast(k);
        const ch_k: abi.Handle = if (!sv.zero_mlx and fs[k].caches.len > 0) fs[k].caches.slice()[0] else null;
        for (0..k) |j| {
            const sid_j: u32 = if (fs[j].slots.len > 0) fs[j].slots.slice()[0] else @intCast(j);
            const ch_j: abi.Handle = if (!sv.zero_mlx and fs[j].caches.len > 0) fs[j].caches.slice()[0] else null;
            if (sid_k == sid_j or (!sv.zero_mlx and ch_k != null and ch_k == ch_j)) {
                return abi.Verdict.named(.failed, "DuplicateVerifySlot");
            }
        }
    }
    if (sv.open_verify_slot) |prev_sid| {
        if (sv.mtp_slots.get(prev_sid)) |prev_ms| prev_ms.clearOpenVerify();
        sv.open_verify_slot = null;
    }
    if (sv.zero_mlx) {
        sv.followZeroMlxCbDispatches(nu >= 2);
    } else {
        if (nu >= 2) {
            sv.maybeRaiseWarmPoolCap(nu);
            sv.cb_limits.follow(batchCbLimitsEnabled());
        } else {
            sv.cb_limits.follow(soloCbLimitsEnabled());
        }
    }
    var grp_guard: EdgeGroupGuard = .{};
    defer if (sv.zero_mlx) grp_guard.deinit();
    const fs_eff: []const abi.Forward = if (sv.zero_mlx) blk_g: {
        grp_guard = EdgeGroupGuard.init(sv, fs[0..nu]) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        break :blk_g grp_guard.fs;
    } else fs[0..nu];

    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    for (0..nu) |k| {
        const slot_id: u32 = if (fs_eff[k].slots.len > 0) fs_eff[k].slots.slice()[0] else @intCast(k);
        trunk_slots[k] = sv.slotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
        mtp_slots[k] = sv.mtpSlotFor(slot_id) catch |e| return abi.Verdict.named(.failed, @errorName(e));
    }
    if (nu == 1) {
        if (trunk_slots[0].gdn_group_bound or trunk_slots[0].ple_group_bound) {
            if (fs_eff[0].cache_ops) |cops| {
                if (fs_eff[0].caches.len > 0) {
                    mtp_mod.flushSlotFromPersistentGroup(&sv.loaded, trunk_slots[0], fs_eff[0].caches.slice()[0], cops) catch |e|
                        return abi.Verdict.named(.failed, @errorName(e));
                }
            }
        }
        const slot_id: u32 = if (fs_eff[0].slots.len > 0) fs_eff[0].slots.slice()[0] else 0;
        sv.open_verify_slot = slot_id;
    }
    mtp_mod.draftVerifyGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], fs_eff, outs[0..nu]) catch |e| {
        sv.open_verify_slot = null;
        if (sv.zero_mlx) {
            for (0..nu) |k| freeInternalForwardOut(&outs[k], fs_eff[k].capture_layers.len);
        }
        return verdictFromError(sv, "draftVerifyGroup", e);
    };
    if (sv.zero_mlx) {
        for (0..nu) |k| {
            exportForwardOut(&outs[k], fs_eff[k].capture_layers.len) catch |e| {
                sv.open_verify_slot = null;
                for (0..k) |done_k| freeExportedForwardOut(&outs[done_k], fs_eff[done_k].capture_layers.len);
                for (k + 1..nu) |rem| freeInternalForwardOut(&outs[rem], fs_eff[rem].capture_layers.len);
                return verdictFromError(sv, "draftVerifyGroup.export", e);
            };
        }
    }
    return .ok;
}

pub fn draftFinishGroup(mp: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) abi.Verdict {
    const sv = servedOf(mp);
    mtp_mod.clearBatchDf2OverlapForModel(@intFromPtr(&sv.loaded));
    const mw_opt: ?*const mtp_mod.MtpWeights = if (sv.loaded.mtp) |*m| m else null;
    if (mw_opt == null and sv.loaded.dflash2 == null) return abi.Verdict.refuse(.unsupported, "qwen4_hint8: no drafter loaded");
    if (n == 0) return .ok;
    if (n > mtp_mod.max_group_lanes) return abi.Verdict.named(.failed, "InvalidVerifyGroup");
    const nu: usize = @intCast(n);
    var trunk_slots: [mtp_mod.max_group_lanes]*model_mod.SlotState = undefined;
    var mtp_slots: [mtp_mod.max_group_lanes]*mtp_mod.MtpSlotState = undefined;
    // Validate duplicate slots, live slot existence (never resurrect released slots via slotFor/mtpSlotFor),
    // and open_verify presence across ALL lanes before mutating any state or committing any lane.
    for (0..nu) |k| {
        const slot_id = slots[k];
        for (0..k) |j| {
            if (slots[j] == slot_id) return abi.Verdict.named(.failed, "DuplicateFinishSlot");
        }
        trunk_slots[k] = sv.slots.get(slot_id) orelse return abi.Verdict.named(.failed, "MtpNoOpenVerify");
        mtp_slots[k] = sv.mtp_slots.get(slot_id) orelse return abi.Verdict.named(.failed, "MtpNoOpenVerify");
        if (mtp_slots[k].open_verify == null) return abi.Verdict.named(.failed, "MtpNoOpenVerify");
    }
    sv.open_verify_slot = null;
    mtp_mod.draftFinishGroup(&sv.loaded, mw_opt, trunk_slots[0..nu], mtp_slots[0..nu], accepted[0..nu], outs[0..nu]) catch |e| {
        if (sv.zero_mlx) {
            for (0..nu) |k| freeInternalForwardOut(&outs[k], 0);
        }
        return verdictFromError(sv, "draftFinishGroup", e);
    };
    if (sv.zero_mlx) {
        for (0..nu) |k| {
            truncateNativeCacheToRoundPos(sv, slots[k], outs[k].round.position);
            exportForwardOut(&outs[k], 0) catch |e| {
                for (0..k) |done_k| freeExportedForwardOut(&outs[done_k], 0);
                for (k + 1..nu) |rem| freeInternalForwardOut(&outs[rem], 0);
                return verdictFromError(sv, "draftFinishGroup.export", e);
            };
        }
    }
    return .ok;
}

test "serve: Wave 12B warmPoolCaps and batchCbLimits default OFF and ssmGroupPoolTargetBytes formula" {
    if (std.c.getenv("MLX_SERVE_QWEN4_WARM_POOL_CAPS") == null) {
        g_warm_pool_caps_flag.store(0, .monotonic);
        try std.testing.expect(!warmPoolCapsEnabled());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_LIMITS") == null) {
        g_batch_cb_limits_flag.store(0, .monotonic);
        try std.testing.expect(!batchCbLimitsEnabled());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_SOLO_CB_LIMITS") == null) {
        g_solo_cb_limits_flag.store(0, .monotonic);
        try std.testing.expect(!soloCbLimitsEnabled());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_OPS") == null) {
        g_batch_cb_ops.store(0, .monotonic);
        try std.testing.expectEqual(@as(i32, 250), batchCbTargetOps());
    }
    if (std.c.getenv("MLX_SERVE_QWEN4_BATCH_CB_MB") == null) {
        g_batch_cb_mb.store(0, .monotonic);
        try std.testing.expectEqual(@as(i32, 512), batchCbTargetMb());
    }
    const gb: u64 = 1 << 30;
    // 1 GiB SSM * 8 + 2 GiB = 10 GiB < 512 GiB / 4 (128 GiB)
    try std.testing.expectEqual(10 * gb, ssmGroupPoolTargetBytes(1 * gb, 512 * gb));
    // Clamped to total_ram / 4 on smaller hosts
    try std.testing.expectEqual(16 * gb, ssmGroupPoolTargetBytes(4 * gb, 64 * gb));
    // Zero inputs return 0
    try std.testing.expectEqual(@as(u64, 0), ssmGroupPoolTargetBytes(0, 512 * gb));
    try std.testing.expectEqual(@as(u64, 0), ssmGroupPoolTargetBytes(1 * gb, 0));
}

test "qwen4_hint8: metal_launch host validation, kill-switch parsing, and kernel digest" {
    const ml = kit.metal_launch;
    try std.testing.expect(!ml.parseEnabledValue(null));
    try std.testing.expect(!ml.parseEnabledValue(""));
    try std.testing.expect(!ml.parseEnabledValue("0"));
    try std.testing.expect(!ml.parseEnabledValue(" 0\n"));
    try std.testing.expect(!ml.parseEnabledValue("false"));
    try std.testing.expect(!ml.parseEnabledValue("FALSE"));
    try std.testing.expect(ml.parseEnabledValue("1"));
    try std.testing.expect(ml.parseEnabledValue(" 1\n"));
    try std.testing.expect(ml.parseEnabledValue(" true "));
    try std.testing.expect(ml.parseEnabledValue("TRUE"));

    try std.testing.expect(ml.validateHost(null) == null);
    try std.testing.expect(!ml.bindHost(null));

    if (ml.has_host_launch) {
        const abi_host = kit.abi.host;
        var fake_gpu: abi_host.HostGpu = undefined;
        fake_gpu.size = @offsetOf(abi_host.HostGpu, "launch");
        if (@hasDecl(abi_host, "gpu_version") and @hasField(abi_host.HostGpu, "version")) {
            fake_gpu.version = abi_host.gpu_version;
        }
        var fake_host: abi_host.Host = undefined;
        fake_host.size = @sizeOf(abi_host.Host);
        if (@hasDecl(abi_host, "version") and @hasField(abi_host.Host, "version")) {
            fake_host.version = abi_host.version;
        }
        fake_host.gpu = &fake_gpu;
        // HostGpu too small to cover `launch` must be rejected.
        try std.testing.expect(ml.validateHost(&fake_host) == null);

        fake_gpu.size = @sizeOf(abi_host.HostGpu);
        fake_host.size = @offsetOf(abi_host.Host, "gpu");
        // Host too small to cover `gpu` must be rejected.
        try std.testing.expect(ml.validateHost(&fake_host) == null);

        fake_host.size = @sizeOf(abi_host.Host);
        try std.testing.expect(ml.validateHost(&fake_host) != null);

        // Version mismatches on Host or HostGpu must be rejected.
        if (@hasDecl(abi_host, "version") and @hasField(abi_host.Host, "version")) {
            fake_host.version = abi_host.version + 1;
            try std.testing.expect(ml.validateHost(&fake_host) == null);
            fake_host.version = abi_host.version;
        }
        if (@hasDecl(abi_host, "gpu_version") and @hasField(abi_host.HostGpu, "version")) {
            fake_gpu.version = abi_host.gpu_version + 1;
            try std.testing.expect(ml.validateHost(&fake_host) == null);
            fake_gpu.version = abi_host.gpu_version;
        }
        try std.testing.expect(ml.validateHost(&fake_host) != null);

        const ins1 = [_]kit.abi.common.Str{ .of("x"), .of("w") };
        const outs1 = [_]kit.abi.common.Str{.of("y")};
        const d1 = ml.kernelDigest("out[i] = x[i];", "", true, false, &ins1, &outs1);
        const d2 = ml.kernelDigest("out[i] = x[i];", "", true, false, &ins1, &outs1);
        const d3 = ml.kernelDigest("out[i] = x[i];", "", false, false, &ins1, &outs1);
        const d4 = ml.kernelDigest("out[i] = x[i];", "", true, true, &ins1, &outs1);
        const d5 = ml.kernelDigest("out[i] = x[i] + 1;", "", true, false, &ins1, &outs1);
        try std.testing.expectEqual(d1, d2);
        try std.testing.expect(d1 != d3);
        try std.testing.expect(d1 != d4);
        try std.testing.expect(d1 != d5);
    }
}
