//! Quicksilver Direct-GPU Session Bridge for `qwen4_hint8` + `turbonax` on 100% stock `mlx-serve`.
//!
//! Plugs `quicksilver.ext` (`Arena`, `ReplayGraph`, `WrapCache`, `custom_kernel`, `ops`, `llm`)
//! directly into `sdk_mlx_wrap.zig` and `precompiled_graph.zig`:
//! - Mirrors `mlx_fast_metal_kernel_{new,free}` and `mlx_fast_metal_kernel_config_*` metadata
//!   with zero GPU overhead when Quicksilver is idle.
//! - During `compileGraph`, captures any `(in_arrs) -> []out_arrs` builder (`buildSoloDf2Candidates`,
//!   `buildBatchDf2Pooled`, `buildSoloSegOutputs`, `buildGroupSegOutputs`) into a single
//!   `qs.ext.ReplayGraph` backed by a static `qs.ext.Arena` (zero MLX DAG nodes, zero per-step mallocs).
//! - On repeat steps (`runIntoBuf`), skips the builder completely, patches only dynamic I/O tensors
//!   via one-shot ephemeral Metal buffers (zero stale `WrapCache` hazard), and encodes all kernels
//!   directly into ONE Metal command buffer (`< 0.10 ms` CPU).
//! - Uses 1-bit odd-tagged handles (`(@intFromPtr(ctx) & 1) != 0`) strictly scoped inside active
//!   capture sessions — zero Quicksilver handles ever escape to raw `libmlxc`.

const std = @import("std");
const builtin = @import("builtin");
const raw_kit = @import("mlx_serve_raw");
const raw_mlx = raw_kit.mlx;
const mlx_c = @import("mlx_c");
const qs = @import("quicksilver");
const ext = qs.ext;

const Allocator = std.mem.Allocator;

// ── Env Controls (default OFF until M5 Ultra 0-ULP + live A/B verified) ─────

var g_qs_all: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_qs_df2: std.atomic.Value(u8) = .init(0);
var g_qs_trunk: std.atomic.Value(u8) = .init(0);
var g_qs_log: std.atomic.Value(u8) = .init(0);
var g_qs_verify_parity: std.atomic.Value(u8) = .init(0);
var g_qs_profile: std.atomic.Value(u8) = .init(0);
var g_qs_serial: std.atomic.Value(u8) = .init(0);
var g_qs_direct: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on (default ON when trunk enabled)

var g_dir_calls: std.atomic.Value(u64) = .init(0);
var g_dir_sync_ns: std.atomic.Value(u64) = .init(0);
var g_dir_bld_ns: std.atomic.Value(u64) = .init(0);
var g_dir_sched_ns: std.atomic.Value(u64) = .init(0);
var g_dir_enc_ns: std.atomic.Value(u64) = .init(0);
var g_dir_wait_ns: std.atomic.Value(u64) = .init(0);
var g_dir_gpu_hw_us: std.atomic.Value(u64) = .init(0);
var g_dir_mat_ns: std.atomic.Value(u64) = .init(0);
var g_qs_profile_done_66: std.atomic.Value(bool) = .init(false);
var g_qs_profile_done_69: std.atomic.Value(bool) = .init(false);
var g_qs_profile_done_83: std.atomic.Value(bool) = .init(false);
var g_qs_profile_done_89: std.atomic.Value(bool) = .init(false);
var g_qs_profile_done_16: std.atomic.Value(bool) = .init(false);

var g_prof_calls: std.atomic.Value(u64) = .init(0);
var g_prof_sync_ns: std.atomic.Value(u64) = .init(0);
var g_prof_wrap_ns: std.atomic.Value(u64) = .init(0);
var g_prof_enc_ns: std.atomic.Value(u64) = .init(0);
var g_prof_commit_ns: std.atomic.Value(u64) = .init(0);
var g_prof_gpu_ns: std.atomic.Value(u64) = .init(0);
var g_prof_gpu_hw_us: std.atomic.Value(u64) = .init(0);
var g_prof_mat_ns: std.atomic.Value(u64) = .init(0);
var g_prof_mat_bytes: std.atomic.Value(u64) = .init(0);

var g_df2_calls: std.atomic.Value(u64) = .init(0);
var g_df2_sync_ns: std.atomic.Value(u64) = .init(0);
var g_df2_wrap_ns: std.atomic.Value(u64) = .init(0);
var g_df2_enc_ns: std.atomic.Value(u64) = .init(0);
var g_df2_commit_ns: std.atomic.Value(u64) = .init(0);
var g_df2_gpu_ns: std.atomic.Value(u64) = .init(0);
var g_df2_gpu_hw_us: std.atomic.Value(u64) = .init(0);
var g_df2_mat_ns: std.atomic.Value(u64) = .init(0);

fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn parseBoolEnv(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
}

fn parseUsizeEnv(name: [*:0]const u8, default_val: usize) usize {
    const raw = std.c.getenv(name) orelse return default_val;
    const sp = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.fmt.parseInt(usize, sp, 10) catch default_val;
}

pub fn enabledAll() bool {
    if (comptime builtin.os.tag != .macos) return false;
    const c = g_qs_all.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER");
    g_qs_all.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn enabledDf2() bool {
    if (enabledAll()) return true;
    if (comptime builtin.os.tag != .macos) return false;
    const c = g_qs_df2.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER_DF2");
    g_qs_df2.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn enabledTrunk() bool {
    if (enabledAll()) return true;
    if (comptime builtin.os.tag != .macos) return false;
    const c = g_qs_trunk.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER_TRUNK");
    g_qs_trunk.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn logEnabled() bool {
    const c = g_qs_log.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER_LOG");
    g_qs_log.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn verifyParityEnabled() bool {
    const c = g_qs_verify_parity.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER_VERIFY_PARITY");
    g_qs_verify_parity.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn profileEnabled() bool {
    const c = g_qs_profile.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QUICKSILVER_PROFILE");
    g_qs_profile.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn serialReplayEnabled() bool {
    const c = g_qs_serial.load(.monotonic);
    if (c != 0) return c == 2;
    const on = parseBoolEnv("MLX_SERVE_QWEN4_QS_SERIAL");
    g_qs_serial.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn directEnabled() bool {
    if (!enabledTrunk()) return false;
    const c = g_qs_direct.load(.monotonic);
    if (c != 0) return c == 2;
    const raw = std.c.getenv("MLX_SERVE_QWEN4_QS_DIRECT");
    const on = if (raw) |r| blk_d: {
        const sp = std.mem.trim(u8, std.mem.span(r), " \t\r\n");
        break :blk_d !(std.mem.eql(u8, sp, "0") or std.ascii.eqlIgnoreCase(sp, "false"));
    } else true;
    g_qs_direct.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn logFail(comptime tag: []const u8, detail: []const u8) c_int {
    if (logEnabled()) {
        raw_kit.log.info("[quicksilver-fail] {s}: {s}\n", .{ tag, detail });
    }
    return -1;
}

pub fn logFailErr(comptime tag: []const u8, err: anyerror) c_int {
    if (logEnabled()) {
        raw_kit.log.info("[quicksilver-fail] {s}: {s}\n", .{ tag, @errorName(err) });
    }
    return -1;
}

pub fn anyEnabled() bool {
    return enabledAll() or enabledDf2() or enabledTrunk();
}

pub fn setAllOverrideForTest(val: u8) u8 {
    return g_qs_all.swap(val, .monotonic);
}

pub fn setDf2OverrideForTest(val: u8) u8 {
    return g_qs_df2.swap(val, .monotonic);
}

pub fn setTrunkOverrideForTest(val: u8) u8 {
    return g_qs_trunk.swap(val, .monotonic);
}

// ── Global Lazy Quicksilver Context + Shared Arenas (DF2 64 MiB, Trunk 512 MiB) ─

pub const ArenaDomain = enum {
    df2,
    trunk,
};

var g_ctx_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_ctx: ?qs.Context = null;

var g_df2_arena_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_df2_arena: ?ext.Arena = null;
var g_df2_cap_arena: ?ext.Arena = null;

var g_trunk_arena_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_trunk_arena: ?ext.Arena = null;
var g_trunk_cap_arena: ?ext.Arena = null;
var g_direct_const_arena: ?ext.Arena = null;
var g_direct_replay: ?ext.ReplayGraph = null;
var g_direct_ring_idx: u8 = 0;

fn getReusableCapArena(ctx: *qs.Context, domain: ArenaDomain, min_bytes: usize) ext.Error!*ext.Arena {
    // Caller MUST already hold `locked.mu` (`g_df2_arena_mu` or `g_trunk_arena_mu`).
    // NOTE: Do NOT add `cap_arena` to `ctx.residency`! Both `compileGraph` and `DirectSession`
    // compact all GPU bindings onto `locked.arena` before replay; leaving a 3.5-4 GiB scratchpad
    // in the global residency set adds massive IOGPU page-wiring latency to EVERY command buffer!
    const slot = if (domain == .df2) &g_df2_cap_arena else &g_trunk_cap_arena;
    if (slot.*) |*existing| {
        if (existing.capacity() >= min_bytes) {
            try existing.reset();
            return existing;
        }
        existing.deinit();
        slot.* = null;
    }
    slot.* = try ctx.createArena(min_bytes);
    return &slot.*.?;
}

fn getReusableDirectConstArena(ctx: *qs.Context) ext.Error!*ext.Arena {
    // Caller MUST already hold `g_trunk_arena_mu`.
    if (g_direct_const_arena) |*existing| {
        try existing.reset();
        return existing;
    }
    g_direct_const_arena = try ctx.createArena(8 * 1024 * 1024);
    ctx.makeBufferResident(g_direct_const_arena.?.buf.raw);
    ctx.commitResidency();
    return &g_direct_const_arena.?;
}

pub fn getContext() ext.Error!*qs.Context {
    _ = std.c.pthread_mutex_lock(&g_ctx_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ctx_mu);
    if (g_ctx == null) {
        g_ctx = try qs.Context.init(std.heap.c_allocator);
    }
    return &g_ctx.?;
}

fn lockDomainArena(ctx: *qs.Context, domain: ArenaDomain) ext.Error!struct { mu: *std.c.pthread_mutex_t, arena: *ext.Arena } {
    const mu = if (domain == .df2) &g_df2_arena_mu else &g_trunk_arena_mu;
    _ = std.c.pthread_mutex_lock(mu);
    errdefer _ = std.c.pthread_mutex_unlock(mu);
    const slot = if (domain == .df2) &g_df2_arena else &g_trunk_arena;
    if (slot.* == null) {
        const default_mb: usize = if (domain == .df2) 256 else 1024;
        const mb = parseUsizeEnv("MLX_SERVE_QWEN4_QS_ARENA_MB", default_mb);
        slot.* = try ctx.createArena(@max(mb, 16) * 1024 * 1024);
        ctx.makeBufferResident(slot.*.?.buf.raw);
        ctx.commitResidency();
    }
    return .{ .mu = mu, .arena = &slot.*.? };
}

/// Evict any cached `WrapCache` pages covering `[ptr, ptr + nbytes)` (call on weight/pool unload).
pub fn invalidateExternalRange(ptr: *const anyopaque, nbytes: usize) void {
    _ = std.c.pthread_mutex_lock(&g_ctx_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_ctx_mu);
    if (g_ctx) |*ctx| {
        ctx.invalidateExternalRange(ptr, nbytes);
    }
}

var g_pin_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_pin_counts: std.AutoHashMapUnmanaged(qs.buffer.WrapKey, u32) = .empty;

/// Internal refcounted pin helper; when `commit_now == false`, caller must invoke `ctx.commitResidency()`.
fn pinPersistentArrayInner(arr: raw_mlx.mlx_array, commit_now: bool) ?qs.buffer.WrappedView {
    if (!anyEnabled() or arr.ctx == null or isQsArray(arr)) return null;
    const ctx = getContext() catch return null;
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    var avail: bool = false;
    if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) {
        // NEVER synchronously `mlx_array_eval` here: eager MLX drain-tail rounds (`lanes < 64`)
        // publish lazy persistent GDN states while the GPU pipeline is in flight, and forcing 30
        // serial `mlx_array_eval` calls destroys overlap (+8..10 ms/round on B=64 Hard TUI!).
        // Already-materialized pools (`TrunkGroupKvPool`, `Dflash2GroupKvPool`, Quicksilver
        // 1-Graph GDN states) have `avail == true` and pin immediately in ~5 ns.
        return null;
    }
    const dt_raw = raw_mlx.mlx_array_dtype(arr);
    const dt = toQsDType(dt_raw) catch return null;
    const ptr = mlxDataPtr(arr, dt_raw) orelse return null;
    const nb = raw_mlx.mlx_array_size(arr) * dt.byteSize();
    if (nb == 0) return null;
    const bounds = qs.buffer.WrapCache.computePageBounds(@intFromPtr(ptr), nb);
    const key: qs.buffer.WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

    _ = std.c.pthread_mutex_lock(&g_pin_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_pin_mu);
    if (g_pin_counts.getPtr(key)) |cnt| {
        if (ctx.wraps.lookupExternal(ptr, nb)) |existing| {
            cnt.* +|= 1;
            return existing;
        }
        // Fallback if evicted externally: re-wrap below and keep refcount >= 1.
        const view = ctx.wraps.wrapExternal(ctx.dev, ptr, nb) catch return null;
        ctx.makeBufferResident(view.mtl_buf);
        if (commit_now) ctx.commitResidency();
        cnt.* +|= 1;
        return view;
    }
    const view = ctx.wraps.wrapExternal(ctx.dev, ptr, nb) catch return null;
    ctx.makeBufferResident(view.mtl_buf);
    if (commit_now) ctx.commitResidency();
    g_pin_counts.put(std.heap.c_allocator, key, 1) catch {
        invalidateExternalRange(ptr, nb);
        return null;
    };
    return view;
}

/// Explicitly pin a long-lived persistent GPU pool array (`TrunkGroupKvPool`, `Dflash2GroupKvPool`,
/// `PersistGdnLayer.ssm_state`) into `WrapCache` + `MTLResidencySet` so replay incurs zero IOGPU
/// page-table wiring. Refcounted per page span so per-round clone+swap+free (`publishPersistGdnCommit`)
/// is a 5-ns no-op instead of evicting and re-committing residency every round.
/// MUST be paired with `unpinPersistentArray` strictly BEFORE `mlx_array_free`!
pub fn pinPersistentArray(arr: raw_mlx.mlx_array) void {
    _ = pinPersistentArrayInner(arr, true);
}

pub const PinnedRange = struct {
    page_base: usize = 0,
    page_len: usize = 0,
};

fn computeArraySpanBytes(arr: raw_mlx.mlx_array, dt: ext.DType) ?usize {
    const elem_count = raw_mlx.mlx_array_size(arr);
    if (elem_count == 0) return 0;
    const ndim = raw_mlx.mlx_array_ndim(arr);
    if (ndim == 0) return dt.byteSize();
    if (ndim > ext.types.MAX_DIMS) return null;
    const sp = raw_mlx.mlx_array_shape(arr);
    const st = raw_mlx.mlx_array_strides(arr);
    var max_elem_off: u64 = 0;
    for (0..ndim) |i| {
        const d_i: c_int = sp[i];
        if (d_i < 0) return null;
        const s_isize: isize = @bitCast(st[i]);
        if (s_isize < 0) return null;
        if (d_i > 1) {
            const ext_u: u64 = @intCast(d_i - 1);
            const str_u: u64 = @intCast(s_isize);
            const dim_off = std.math.mul(u64, ext_u, str_u) catch return null;
            max_elem_off = std.math.add(u64, max_elem_off, dim_off) catch return null;
        }
    }
    const span_elems = std.math.add(u64, max_elem_off, 1) catch return null;
    const span_u64 = std.math.mul(u64, span_elems, @as(u64, dt.byteSize())) catch return null;
    return std.math.cast(usize, span_u64);
}

/// Request-scoped strided-span pinning (e.g. `SlotState` non-pooled `kv_view.k/v` on 16K p01):
/// pins the exact physical strided span of `arr` into `WrapCache` + `MTLResidencySet` so repeated
/// rounds incur zero `newBufferWithBytesNoCopy` and zero IOGPU page-table wiring. Caller MUST call
/// `unpinArraySpan` on `SlotState.reset()` / `deinit()` and `commitPinnedResidency()` if any call
/// returned `true`.
pub fn pinArraySpan(arr: raw_mlx.mlx_array, slot_rec: *PinnedRange) bool {
    if (!anyEnabled() or arr.ctx == null or isQsArray(arr)) return false;
    const ctx = getContext() catch return false;
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    var avail: bool = false;
    if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) return false;
    const dt_raw = raw_mlx.mlx_array_dtype(arr);
    const dt = toQsDType(dt_raw) catch return false;
    const ptr = mlxDataPtr(arr, dt_raw) orelse return false;
    const span_b = computeArraySpanBytes(arr, dt) orelse return false;
    if (span_b == 0) return false;
    const bounds = qs.buffer.WrapCache.computePageBounds(@intFromPtr(ptr), span_b);
    if (slot_rec.page_base == bounds.base and slot_rec.page_len == bounds.len) return false;

    if (slot_rec.page_len > 0) unpinArraySpan(slot_rec);

    const key: qs.buffer.WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };
    _ = std.c.pthread_mutex_lock(&g_pin_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_pin_mu);
    if (g_pin_counts.getPtr(key)) |cnt| {
        if (ctx.wraps.lookupExternal(ptr, span_b) == null) {
            const view = ctx.wraps.wrapExternal(ctx.dev, ptr, span_b) catch return false;
            ctx.makeBufferResident(view.mtl_buf);
            cnt.* +|= 1;
            slot_rec.* = .{ .page_base = bounds.base, .page_len = bounds.len };
            return true;
        }
        cnt.* +|= 1;
        slot_rec.* = .{ .page_base = bounds.base, .page_len = bounds.len };
        return false;
    }
    const view = ctx.wraps.wrapExternal(ctx.dev, ptr, span_b) catch return false;
    ctx.makeBufferResident(view.mtl_buf);
    g_pin_counts.put(std.heap.c_allocator, key, 1) catch {
        invalidateExternalRange(ptr, span_b);
        return false;
    };
    slot_rec.* = .{ .page_base = bounds.base, .page_len = bounds.len };
    return true;
}

pub fn unpinArraySpan(slot_rec: *PinnedRange) void {
    if (slot_rec.page_len == 0) return;
    const key: qs.buffer.WrapKey = .{ .page_base = slot_rec.page_base, .page_len = slot_rec.page_len };
    const ptr: *const anyopaque = @ptrFromInt(slot_rec.page_base);
    const len = slot_rec.page_len;
    slot_rec.* = .{};

    _ = std.c.pthread_mutex_lock(&g_pin_mu);
    var should_evict = true;
    if (g_pin_counts.getPtr(key)) |cnt| {
        if (cnt.* > 1) {
            cnt.* -= 1;
            should_evict = false;
        } else {
            _ = g_pin_counts.remove(key);
        }
    }
    _ = std.c.pthread_mutex_unlock(&g_pin_mu);
    if (should_evict) invalidateExternalRange(ptr, len);
}

pub fn commitPinnedResidency() void {
    if (!anyEnabled()) return;
    const ctx = getContext() catch return;
    ctx.commitResidency();
}

/// Decrement refcount and evict a pinned persistent GPU pool array from `WrapCache` + `MTLResidencySet`
/// when its last pin is released, strictly BEFORE freeing it.
pub fn unpinPersistentArray(arr: raw_mlx.mlx_array) void {
    if (!anyEnabled() or arr.ctx == null or isQsArray(arr)) return;
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    var avail: bool = false;
    if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) return;
    const dt_raw = raw_mlx.mlx_array_dtype(arr);
    const dt = toQsDType(dt_raw) catch return;
    const ptr = mlxDataPtr(arr, dt_raw) orelse return;
    const nb = raw_mlx.mlx_array_size(arr) * dt.byteSize();
    if (nb == 0) return;
    const bounds = qs.buffer.WrapCache.computePageBounds(@intFromPtr(ptr), nb);
    const key: qs.buffer.WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

    _ = std.c.pthread_mutex_lock(&g_pin_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_pin_mu);
    if (g_pin_counts.getPtr(key)) |cnt| {
        if (cnt.* > 1) {
            cnt.* -= 1;
            return;
        }
        _ = g_pin_counts.remove(key);
    } else {
        return;
    }
    invalidateExternalRange(ptr, nb);
}

// ── Always-On Kernel & Config Metadata Mirror (0 GPU cost when idle) ─────────

const KernelMeta = struct {
    gen: u64 = 0,
    name: []u8,
    input_names: [][]u8,
    output_names: [][]u8,
    source: []u8,
    header: []u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,

    fn deinit(self: *KernelMeta, a: Allocator) void {
        a.free(self.name);
        for (self.input_names) |s| a.free(s);
        a.free(self.input_names);
        for (self.output_names) |s| a.free(s);
        a.free(self.output_names);
        a.free(self.source);
        a.free(self.header);
    }
};

const OutSpec = struct {
    shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: ext.DType = .bfloat16,
};

const ConfigMeta = struct {
    grid: [3]u32 = .{ 1, 1, 1 },
    tg: [3]u32 = .{ 1, 1, 1 },
    outputs: std.ArrayListUnmanaged(OutSpec) = .empty,
    templates: std.ArrayListUnmanaged(ext.custom_kernel.TemplateBinding) = .empty,
    template_names: std.ArrayListUnmanaged([]u8) = .empty,
    init_value: ?f32 = null,

    fn deinit(self: *ConfigMeta, a: Allocator) void {
        self.outputs.deinit(a);
        self.templates.deinit(a);
        for (self.template_names.items) |s| a.free(s);
        self.template_names.deinit(a);
    }
};

var g_meta_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_kernel_gen_seq: u64 = 1;
var g_kernels: std.AutoHashMapUnmanaged(usize, KernelMeta) = .empty;
var g_configs: std.AutoHashMapUnmanaged(usize, ConfigMeta) = .empty;

const CkFastEntry = struct {
    pso: ext.Pipeline,
    shape_infos: [31]ext.custom_kernel.ShapeInfo = @splat(.{}),
    n_ins: u8 = 0,
    write_in_mask: u32 = 0,
};
var g_ck_fast_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_ck_fast_cache: std.AutoHashMapUnmanaged(u64, CkFastEntry) = .empty;

pub fn toQsDType(dt: raw_mlx.mlx_dtype) ext.Error!ext.DType {
    return switch (dt) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
        else => ext.Error.InvalidDType,
    };
}

pub fn fromQsDType(dt: ext.DType) raw_mlx.mlx_dtype {
    return switch (dt) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
    };
}

fn copyVecStrings(a: Allocator, v: raw_mlx.mlx_vector_string) ?[][]u8 {
    if (v.ctx == null) return a.alloc([]u8, 0) catch null;
    const cv: mlx_c.mlx_vector_string = .{ .ctx = v.ctx };
    const n = mlx_c.mlx_vector_string_size(cv);
    const out = a.alloc([]u8, n) catch return null;
    var got: usize = 0;
    for (0..n) |i| {
        var cstr: [*c]u8 = null;
        if (mlx_c.mlx_vector_string_get(&cstr, cv, i) != 0 or cstr == null) {
            for (out[0..got]) |s| a.free(s);
            a.free(out);
            return null;
        }
        out[i] = a.dupe(u8, std.mem.span(cstr)) catch {
            for (out[0..got]) |s| a.free(s);
            a.free(out);
            return null;
        };
        got = i + 1;
    }
    return out;
}

pub fn recordKernelNew(
    handle: raw_mlx.mlx_fast_metal_kernel,
    name: [*:0]const u8,
    input_names: raw_mlx.mlx_vector_string,
    output_names: raw_mlx.mlx_vector_string,
    source: [*:0]const u8,
    header: [*:0]const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) void {
    const key = @intFromPtr(handle.ctx orelse return);
    const a = std.heap.c_allocator;
    const in_s = copyVecStrings(a, input_names) orelse return;
    const out_s = copyVecStrings(a, output_names) orelse {
        for (in_s) |s| a.free(s);
        a.free(in_s);
        return;
    };
    const nm = a.dupe(u8, std.mem.span(name)) catch {
        for (in_s) |s| a.free(s);
        a.free(in_s);
        for (out_s) |s| a.free(s);
        a.free(out_s);
        return;
    };
    const src = a.dupe(u8, std.mem.span(source)) catch {
        a.free(nm);
        for (in_s) |s| a.free(s);
        a.free(in_s);
        for (out_s) |s| a.free(s);
        a.free(out_s);
        return;
    };
    const hdr = a.dupe(u8, std.mem.span(header)) catch {
        a.free(src);
        a.free(nm);
        for (in_s) |s| a.free(s);
        a.free(in_s);
        for (out_s) |s| a.free(s);
        a.free(out_s);
        return;
    };
    const meta: KernelMeta = .{
        .name = nm,
        .input_names = in_s,
        .output_names = out_s,
        .source = src,
        .header = hdr,
        .ensure_row_contiguous = ensure_row_contiguous,
        .atomic_outputs = atomic_outputs,
    };
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    g_kernel_gen_seq += 1;
    var meta_with_gen = meta;
    meta_with_gen.gen = g_kernel_gen_seq;
    if (g_kernels.fetchRemove(key)) |old| {
        var old_v = old.value;
        old_v.deinit(a);
    }
    g_kernels.put(a, key, meta_with_gen) catch {
        var m = meta_with_gen;
        m.deinit(a);
    };
}

/// Note: intentionally retains metadata on free because `metal_launch` deduplicates host-owned
/// handles (`MLX_SERVE_QWEN4_MLXLCA=1`) and keeps them alive for other callers. Metadata is
/// replaced cleanly whenever a pointer address is reused in `recordKernelNew`.
pub fn recordKernelFree(_: raw_mlx.mlx_fast_metal_kernel) void {}

pub fn recordConfigNew(handle: raw_mlx.mlx_fast_metal_kernel_config) void {
    const key = @intFromPtr(handle.ctx orelse return);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.fetchRemove(key)) |old| {
        var old_v = old.value;
        old_v.deinit(std.heap.c_allocator);
    }
    g_configs.put(std.heap.c_allocator, key, .{}) catch {};
}

pub fn recordConfigFree(handle: raw_mlx.mlx_fast_metal_kernel_config) void {
    const key = @intFromPtr(handle.ctx orelse return);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.fetchRemove(key)) |old| {
        var old_v = old.value;
        old_v.deinit(std.heap.c_allocator);
    }
}

pub fn recordConfigSetGrid(handle: raw_mlx.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) void {
    const key = @intFromPtr(handle.ctx orelse return);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        cfg.grid = .{ @intCast(@max(x, 0)), @intCast(@max(y, 0)), @intCast(@max(z, 0)) };
    }
}

pub fn recordConfigSetThreadGroup(handle: raw_mlx.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) void {
    const key = @intFromPtr(handle.ctx orelse return);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        cfg.tg = .{ @intCast(@max(x, 0)), @intCast(@max(y, 0)), @intCast(@max(z, 0)) };
    }
}

pub fn recordConfigSetInitValue(handle: raw_mlx.mlx_fast_metal_kernel_config, val: f32) void {
    const key = @intFromPtr(handle.ctx orelse return);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        cfg.init_value = val;
    }
}

pub fn recordConfigAddOutputArg(
    handle: raw_mlx.mlx_fast_metal_kernel_config,
    shape: [*]const c_int,
    size: usize,
    dtype: raw_mlx.mlx_dtype,
) void {
    const key = @intFromPtr(handle.ctx orelse return);
    if (size > ext.types.MAX_DIMS) return;
    const dt = toQsDType(dtype) catch return;
    var spec: OutSpec = .{ .ndim = @intCast(size), .dtype = dt };
    for (0..size) |i| spec.shape[i] = @intCast(shape[i]);
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        cfg.outputs.append(std.heap.c_allocator, spec) catch {};
    }
}

pub fn recordConfigAddTemplateInt(handle: raw_mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: c_int) void {
    const key = @intFromPtr(handle.ctx orelse return);
    const a = std.heap.c_allocator;
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        const nm = a.dupe(u8, std.mem.span(name)) catch return;
        cfg.template_names.append(a, nm) catch {
            a.free(nm);
            return;
        };
        cfg.templates.append(a, .{ .name = nm, .value = .{ .int = @intCast(val) } }) catch {};
    }
}

pub fn recordConfigAddTemplateBool(handle: raw_mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) void {
    const key = @intFromPtr(handle.ctx orelse return);
    const a = std.heap.c_allocator;
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        const nm = a.dupe(u8, std.mem.span(name)) catch return;
        cfg.template_names.append(a, nm) catch {
            a.free(nm);
            return;
        };
        cfg.templates.append(a, .{ .name = nm, .value = .{ .bool_ = val } }) catch {};
    }
}

pub fn recordConfigAddTemplateDtype(handle: raw_mlx.mlx_fast_metal_kernel_config, name: [*:0]const u8, dtype: raw_mlx.mlx_dtype) void {
    const key = @intFromPtr(handle.ctx orelse return);
    const dt = toQsDType(dtype) catch return;
    const a = std.heap.c_allocator;
    _ = std.c.pthread_mutex_lock(&g_meta_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
    if (g_configs.getPtr(key)) |cfg| {
        const nm = a.dupe(u8, std.mem.span(name)) catch return;
        cfg.template_names.append(a, nm) catch {
            a.free(nm);
            return;
        };
        cfg.templates.append(a, .{ .name = nm, .value = .{ .dtype = dt } }) catch {};
    }
}

// ── Thread-Local Capture Session & Odd-Tagged Handle Invariant ───────────────

pub inline fn isQsPtr(p: ?*anyopaque) bool {
    const raw = p orelse return false;
    return (@intFromPtr(raw) & 1) != 0;
}

pub inline fn isQsArray(arr: raw_mlx.mlx_array) bool {
    return isQsPtr(arr.ctx);
}

pub inline fn isQsVec(vec: raw_mlx.mlx_vector_array) bool {
    return isQsPtr(vec.ctx);
}

inline fn encodeIdx(idx: usize) *anyopaque {
    return @ptrFromInt(((idx + 1) << 1) | 1);
}

inline fn decodeIdx(p: *anyopaque) usize {
    return (@intFromPtr(p) >> 1) - 1;
}

const SlotEntry = struct {
    tensor: ext.Tensor = .{},
    strides_u: [ext.types.MAX_DIMS]usize = @splat(0),
    alive: bool = true,

    fn setTensor(self: *SlotEntry, t: ext.Tensor) void {
        self.tensor = t;
        for (0..ext.types.MAX_DIMS) |i| {
            self.strides_u[i] = if (i < t.ndim and t.strides[i] >= 0) @intCast(t.strides[i]) else 0;
        }
        self.alive = true;
    }
};

const SLOT_CHUNK_SIZE: usize = 256;

/// Pointer-stable 2-level fixed-chunk slab (Zig 0.17 compatible, zero pointer relocation on growth).
const SlotSlab = struct {
    chunks: std.ArrayListUnmanaged(*[SLOT_CHUNK_SIZE]SlotEntry) = .empty,
    len: usize = 0,

    fn deinit(self: *SlotSlab, a: Allocator) void {
        for (self.chunks.items) |ch| a.destroy(ch);
        self.chunks.deinit(a);
        self.len = 0;
    }

    fn addOne(self: *SlotSlab, a: Allocator) ext.Error!*SlotEntry {
        const idx = self.len;
        const ci = idx / SLOT_CHUNK_SIZE;
        const off = idx % SLOT_CHUNK_SIZE;
        if (ci >= self.chunks.items.len) {
            const ch = a.create([SLOT_CHUNK_SIZE]SlotEntry) catch return ext.Error.OutOfMemory;
            self.chunks.append(a, ch) catch {
                a.destroy(ch);
                return ext.Error.OutOfMemory;
            };
        }
        self.len = idx + 1;
        return &self.chunks.items[ci][off];
    }

    fn at(self: *SlotSlab, idx: usize) *SlotEntry {
        return &self.chunks.items[idx / SLOT_CHUNK_SIZE][idx % SLOT_CHUNK_SIZE];
    }
};

const TraceRec = struct {
    cmd_idx: usize,
    name: [48]u8,
    name_len: u8,
    grid: [3]u32,
    tg: [3]u32,
    out_t: ext.Tensor,
};

const ArenaAlloc = struct {
    old_off: usize,
    size: usize,
    first_cmd: u32 = std.math.maxInt(u32),
    last_cmd: u32 = 0,
    new_off: usize = 0,
    used: bool = false,
};

const Session = struct {
    ctx: *qs.Context,
    arena: *ext.Arena,
    const_arena: *ext.Arena,
    owned_const_bufs: *std.ArrayListUnmanaged(ext.Buffer),
    enc: *ext.Encoder,
    stream: raw_mlx.mlx_stream,
    ephemeral_out: ?*std.ArrayListUnmanaged(*anyopaque) = null,
    /// Pointer-stable chunk slab so `mlx_array_shape` / `mlx_array_strides` pointers NEVER move!
    slots: SlotSlab = .{},
    vecs: std.ArrayListUnmanaged(std.ArrayListUnmanaged(raw_mlx.mlx_array)) = .empty,
    trace: std.ArrayListUnmanaged(TraceRec) = .empty,
    arena_allocs: std.ArrayListUnmanaged(ArenaAlloc) = .empty,
    prof_meta_ns: u64 = 0,
    prof_resv_ns: u64 = 0,
    prof_disp_ns: u64 = 0,
    prof_eval_ns: u64 = 0,
    prof_eval_cnt: u32 = 0,
    prof_ck_cnt: u32 = 0,

    fn deinit(self: *Session) void {
        const a = std.heap.c_allocator;
        self.slots.deinit(a);
        for (self.vecs.items) |*v| v.deinit(a);
        self.vecs.deinit(a);
        self.trace.deinit(a);
        self.arena_allocs.deinit(a);
    }

    fn allocArenaTensor(self: *Session, dims: []const i32, dt: ext.DType) ext.Error!ext.Tensor {
        const t = try self.arena.allocTensor(dims, dt);
        const sz = ext.types.alignUp(@max(t.nbytes(), 16), qs.arena.ARENA_ALIGN);
        self.arena_allocs.append(std.heap.c_allocator, .{
            .old_off = t.byte_offset,
            .size = sz,
        }) catch return ext.Error.OutOfMemory;
        return t;
    }

    fn recordTrace(self: *Session, name: []const u8, grid: [3]u32, tg: [3]u32, out_t: ext.Tensor) void {
        if (!verifyParityEnabled() and !profileEnabled()) return;
        var rec: TraceRec = .{
            .cmd_idx = self.enc.dispatch_count,
            .name = @splat(0),
            .name_len = @intCast(@min(name.len, 48)),
            .grid = grid,
            .tg = tg,
            .out_t = out_t,
        };
        @memcpy(rec.name[0..rec.name_len], name[0..rec.name_len]);
        self.trace.append(std.heap.c_allocator, rec) catch {};
    }

    fn allocSlot(self: *Session, t: ext.Tensor) ext.Error!raw_mlx.mlx_array {
        const idx = self.slots.len;
        const entry = try self.slots.addOne(std.heap.c_allocator);
        entry.* = .{};
        entry.setTensor(t);
        return .{ .ctx = encodeIdx(idx) };
    }

    fn getSlot(self: *Session, arr: raw_mlx.mlx_array) ?*SlotEntry {
        if (!isQsArray(arr)) return null;
        const idx = decodeIdx(arr.ctx.?);
        if (idx >= self.slots.len) return null;
        return self.slots.at(idx);
    }

    fn allocVec(self: *Session) ext.Error!raw_mlx.mlx_vector_array {
        const idx = self.vecs.items.len;
        self.vecs.append(std.heap.c_allocator, .empty) catch return ext.Error.OutOfMemory;
        return .{ .ctx = encodeIdx(idx) };
    }

    fn getVec(self: *Session, vec: raw_mlx.mlx_vector_array) ?*std.ArrayListUnmanaged(raw_mlx.mlx_array) {
        if (!isQsVec(vec)) return null;
        const idx = decodeIdx(vec.ctx.?);
        if (idx >= self.vecs.items.len) return null;
        return &self.vecs.items[idx];
    }
};

threadlocal var tls_session: ?*Session = null;

pub inline fn inSession() bool {
    return tls_session != null;
}

// ── External MLX Array -> Zero-Copy Quicksilver Tensor Seam ──────────────────

fn mlxDataPtr(arr: raw_mlx.mlx_array, dt: raw_mlx.mlx_dtype) ?*const anyopaque {
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    return switch (dt) {
        .bfloat16 => @ptrCast(raw_mlx.mlx_array_data_bfloat16(arr)),
        .float16 => @ptrCast(raw_mlx.mlx_array_data_float16(arr)),
        .float32 => @ptrCast(raw_mlx.mlx_array_data_float32(arr)),
        .int32 => @ptrCast(raw_mlx.mlx_array_data_int32(arr)),
        .uint32 => @ptrCast(raw_mlx.mlx_array_data_uint32(arr)),
        .uint16 => @ptrCast(raw_mlx.mlx_array_data_uint16(arr)),
        .uint8 => @ptrCast(raw_mlx.mlx_array_data_uint8(arr)),
        .uint64 => @ptrCast(raw_mlx.mlx_array_data_uint64(arr)),
        .bool_ => @ptrCast(raw_mlx.mlx_array_data_bool(arr)),
        .int8 => @ptrCast(mlx_c.mlx_array_data_int8(ca)),
        .int16 => @ptrCast(mlx_c.mlx_array_data_int16(ca)),
        .int64 => @ptrCast(mlx_c.mlx_array_data_int64(ca)),
        else => null,
    };
}

/// Wraps a static model weight (cached in `ctx.wraps`) OR a dynamic per-step input (ephemeral one-shot
/// wrapper pushed to `ephemeral_out`, never polluting `ctx.wraps` or risking stale physical pages!).
fn wrapExternalMlxArray(
    ctx: *qs.Context,
    arr: raw_mlx.mlx_array,
    ephemeral_out: ?*std.ArrayListUnmanaged(*anyopaque),
) ext.Error!ext.Tensor {
    if (arr.ctx == null) return ext.Error.InvalidShape;
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    var avail: bool = false;
    if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) {
        const te0 = if (logEnabled()) monoNs() else 0;
        if (raw_mlx.mlx_array_eval(arr) != 0) return ext.Error.BufferWrapFailed;
        if (logEnabled()) {
            if (tls_session) |ts| {
                ts.prof_eval_ns += monoNs() - te0;
                ts.prof_eval_cnt += 1;
            }
        }
    }
    const dt_raw = raw_mlx.mlx_array_dtype(arr);
    const dt = try toQsDType(dt_raw);
    const ndim = raw_mlx.mlx_array_ndim(arr);
    if (ndim > ext.types.MAX_DIMS) return ext.Error.InvalidShape;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (ndim > 0) {
        const sp = raw_mlx.mlx_array_shape(arr);
        for (0..ndim) |i| {
            dims[i] = std.math.cast(i32, sp[i]) orelse return ext.Error.InvalidShape;
            if (dims[i] < 0) return ext.Error.InvalidShape;
        }
    }
    const ptr = mlxDataPtr(arr, dt_raw) orelse return ext.Error.BufferWrapFailed;
    var t = try ext.Tensor.initContiguous(null, 0, @ptrCast(@constCast(ptr)), dims[0..ndim], dt);
    const nb = t.nbytes();
    const elem_count = t.elemCount();

    // Read actual strides BEFORE wrapping so strided views cover the full physical span
    // and negative strides fail cleanly rather than panicking or reading OOB on GPU.
    var span_bytes: usize = if (elem_count == 0) 0 else nb;
    if (ndim > 0) {
        const st = raw_mlx.mlx_array_strides(arr);
        var max_elem_off: u64 = 0;
        for (0..ndim) |i| {
            const s_isize: isize = @bitCast(st[i]);
            if (s_isize < 0) return ext.Error.InvalidShape;
            const s_i64: i64 = std.math.cast(i64, s_isize) orelse return ext.Error.InvalidShape;
            t.strides[i] = s_i64;
            if (elem_count > 0 and dims[i] > 1) {
                const extent: u64 = @intCast(dims[i] - 1);
                const stride_u: u64 = @intCast(s_i64);
                const dim_off = std.math.mul(u64, extent, stride_u) catch return ext.Error.InvalidShape;
                max_elem_off = std.math.add(u64, max_elem_off, dim_off) catch return ext.Error.InvalidShape;
            }
        }
        if (elem_count > 0) {
            const span_elems = std.math.add(u64, max_elem_off, 1) catch return ext.Error.InvalidShape;
            const span_u64 = std.math.mul(u64, span_elems, @as(u64, dt.byteSize())) catch return ext.Error.InvalidShape;
            const computed = std.math.cast(usize, span_u64) orelse return ext.Error.InvalidShape;
            // Exact physical strided span (handles contiguous, strided slices, AND 0-stride broadcast views!).
            span_bytes = computed;
        }
    }

    if (ephemeral_out) |eph| {
        // Hit ONLY explicitly pinned persistent pool buffers (`TrunkGroupKvPool`, `Dflash2GroupKvPool`,
        // `PersistGdnLayer.ssm_state`) or static model weights — NEVER cache transient MLX buffers
        // that `BufferCache` can evict/recycle, guaranteeing 100% zero stale-page hazard!
        if (ctx.wraps.lookupExternal(ptr, span_bytes)) |hit| {
            t.mtl_buf = hit.mtl_buf;
            t.byte_offset = hit.byte_offset;
        } else {
            const view = try ext.Buffer.wrapExternalNoCopy(ctx.dev, ptr, span_bytes);
            eph.append(std.heap.c_allocator, view.mtl_buf) catch {
                ext.Buffer.releaseRaw(ctx.dev.vt, view.mtl_buf);
                return ext.Error.OutOfMemory;
            };
            t.mtl_buf = view.mtl_buf;
            t.byte_offset = view.byte_offset;
        }
    } else {
        const prev_cnt = ctx.wraps.count();
        const view = try ctx.wraps.wrapExternal(ctx.dev, ptr, span_bytes);
        if (ctx.wraps.count() != prev_cnt) {
            ctx.makeBufferResident(view.mtl_buf);
        }
        t.mtl_buf = view.mtl_buf;
        t.byte_offset = view.byte_offset;
    }
    return t;
}

fn copyConstToSession(sess: *Session, dims: []const i32, dt: ext.DType, src_ptr: ?*const anyopaque, nb: usize) ext.Error!ext.Tensor {
    if (nb > 0 and src_ptr == null) return ext.Error.BufferWrapFailed;
    const t: ext.Tensor = if (nb <= 64 * 1024)
        (sess.const_arena.allocTensor(dims, dt) catch blk_own: {
            var buf = try sess.ctx.allocBuffer(@max(nb, 16));
            const bt = buf.asTensor(dims, dt) catch |err| {
                buf.deinit();
                return err;
            };
            sess.owned_const_bufs.append(std.heap.c_allocator, buf) catch {
                buf.deinit();
                return ext.Error.OutOfMemory;
            };
            break :blk_own bt;
        })
    else blk_big: {
        var buf = try sess.ctx.allocBuffer(@max(nb, 16));
        const bt = buf.asTensor(dims, dt) catch |err| {
            buf.deinit();
            return err;
        };
        sess.owned_const_bufs.append(std.heap.c_allocator, buf) catch {
            buf.deinit();
            return ext.Error.OutOfMemory;
        };
        break :blk_big bt;
    };
    if (nb > 0) {
        const src_b: [*]const u8 = @ptrCast(src_ptr.?);
        @memcpy(t.host_ptr.?[0..nb], src_b[0..nb]);
    }
    return t;
}

fn resolveTensor(sess: *Session, arr: raw_mlx.mlx_array) ext.Error!ext.Tensor {
    if (isQsArray(arr)) {
        const slot = sess.getSlot(arr) orelse return ext.Error.InvalidShape;
        return slot.tensor;
    }
    if (arr.ctx == null) return ext.Error.InvalidShape;
    // Copy small row-contiguous external arrays (<= 64 KiB: transient `makeI32Params`, `g_dummy_*`
    // static caches, scalars, small norm weights) into per-graph `const_arena` so:
    //  1) freeing transient `mlx_array_new_data` buffers never leaves dangling pointers in `WrapCache`,
    //  2) `mlx_array_new_*` can stay real `mlx_array`s and NEVER poison module-level static caches!
    const ca: mlx_c.mlx_array = .{ .ctx = arr.ctx };
    var avail: bool = false;
    if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) {
        const te0 = if (logEnabled()) monoNs() else 0;
        if (raw_mlx.mlx_array_eval(arr) != 0) return ext.Error.BufferWrapFailed;
        if (logEnabled()) {
            if (tls_session) |ts| {
                ts.prof_eval_ns += monoNs() - te0;
                ts.prof_eval_cnt += 1;
            }
        }
    }
    const dt_raw = raw_mlx.mlx_array_dtype(arr);
    const dt = try toQsDType(dt_raw);
    const ndim = raw_mlx.mlx_array_ndim(arr);
    if (ndim <= ext.types.MAX_DIMS) {
        var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        var ok_dims = true;
        if (ndim > 0) {
            const sp = raw_mlx.mlx_array_shape(arr);
            for (0..ndim) |i| {
                dims[i] = std.math.cast(i32, sp[i]) orelse {
                    ok_dims = false;
                    break;
                };
                if (dims[i] < 0) {
                    ok_dims = false;
                    break;
                }
            }
        }
        if (ok_dims) {
            var tmp = try ext.Tensor.initContiguous(null, 0, null, dims[0..ndim], dt);
            const nb = tmp.nbytes();
            if (nb <= 64 * 1024) {
                var is_rc = true;
                if (ndim > 0 and tmp.elemCount() > 0) {
                    const st = raw_mlx.mlx_array_strides(arr);
                    var expected_st: i64 = 1;
                    var i: usize = ndim;
                    while (i > 0) {
                        i -= 1;
                        const s_isize: isize = @bitCast(st[i]);
                        if (dims[i] > 1 and s_isize != expected_st) {
                            is_rc = false;
                            break;
                        }
                        expected_st *= @as(i64, dims[i]);
                    }
                }
                if (is_rc) {
                    const ptr = mlxDataPtr(arr, dt_raw);
                    return copyConstToSession(sess, dims[0..ndim], dt, ptr, nb);
                }
            }
        }
    }
    // Large or strided external tensor:
    // - During `compileGraph` (`ephemeral_out == null`): static model weight -> cached in `WrapCache`!
    // - During `DirectSession` (`ephemeral_out != null`): hits `WrapCache.lookupExternal` for all
    //   cached weights/pinned pools in 5 ns, wraps transient tensors ephemerally (zero stale-page risk!).
    return wrapExternalMlxArray(sess.ctx, arr, sess.ephemeral_out);
}

fn ensureContiguousTensor(sess: *Session, t: ext.Tensor) ext.Error!ext.Tensor {
    if (t.isRowContiguous() and t.inline_ptr == null) return t;
    const dst = try sess.allocArenaTensor(t.shapeSlice(), t.dtype);
    if (t.inline_ptr) |ip| {
        const nb = dst.nbytes();
        if (nb > 0) {
            const src_b: [*]const u8 = @ptrCast(ip);
            @memcpy(dst.host_ptr.?[0..nb], src_b[0..nb]);
        }
        return dst;
    }
    try ext.ops.copyStrided(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, t, dst);
    return dst;
}

// ── Materialize Quicksilver Output Back to `mlx_array` ───────────────────────

fn materializeToMlx(t: ext.Tensor) ext.Error!raw_mlx.mlx_array {
    const dt = fromQsDType(t.dtype);
    var shape_c: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..t.ndim) |i| shape_c[i] = @intCast(t.shape[i]);
    const data_ptr: ?*const anyopaque = if (t.host_ptr) |hp| @ptrCast(hp) else t.inline_ptr;
    if (t.nbytes() > 0 and data_ptr == null) return ext.Error.BufferAllocFailed;
    const out = raw_mlx.mlx_array_new_data(data_ptr, &shape_c, @intCast(t.ndim), dt);
    if (out.ctx == null) return ext.Error.OutOfMemory;
    return out;
}

// ── Compiled Quicksilver Graph Handle (Drop-In for `precompiled_graph.Graph`) ─

const MAX_PATCH_TENSORS: usize = 512;
const OUT_POOL_RING_LEN: usize = 2;
const OUT_POOL_MIN_BYTES: usize = 16 * 1024;

const OutPoolKey = struct {
    domain: ArenaDomain,
    ordinal: u16,
    dtype: ext.DType,
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
};

const SharedOutPoolSlot = struct {
    arrs: [OUT_POOL_RING_LEN]raw_mlx.mlx_array,
    tensors: [OUT_POOL_RING_LEN]ext.Tensor,
    ptrs: [OUT_POOL_RING_LEN]usize,
};

var g_shared_out_pool_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_shared_out_pool: std.AutoHashMapUnmanaged(OutPoolKey, SharedOutPoolSlot) = .empty;

const OutPoolEntry = struct {
    out_idx: usize,
    patch_id: u16,
    arrs: [OUT_POOL_RING_LEN]raw_mlx.mlx_array,
    tensors: [OUT_POOL_RING_LEN]ext.Tensor,
    ptrs: [OUT_POOL_RING_LEN]usize,
};

pub const QsGraph = struct {
    domain: ArenaDomain,
    const_arena: ext.Arena,
    owned_const_bufs: std.ArrayListUnmanaged(ext.Buffer) = .empty,
    replay: ext.ReplayGraph,
    in_count: usize,
    in_specs: []ext.Tensor = &.{},
    out_specs: []ext.Tensor,
    out_pool: []OutPoolEntry = &.{},
    out_pool_map: []i16 = &.{},
    ring_idx: u8 = 0,
    use_concurrent: bool = false,
    n_waves: u32 = 0,
    arena_hw: usize,

    pub fn deinit(self: *QsGraph) void {
        const a = std.heap.c_allocator;
        // Note: `out_pool` buffers are owned by `g_shared_out_pool` so `ns` buckets share
        // one resident 2-slot ping-pong ring with zero duplicate residency-set entries.
        if (self.out_pool.len > 0) a.free(self.out_pool);
        if (self.out_pool_map.len > 0) a.free(self.out_pool_map);
        if (getContext()) |ctx| {
            ctx.evictBufferResident(self.const_arena.buf.raw);
            for (self.owned_const_bufs.items) |b| ctx.evictBufferResident(b.raw);
            ctx.commitResidency();
        } else |_| {}
        if (self.in_specs.len > 0) a.free(self.in_specs);
        if (self.out_specs.len > 0) a.free(self.out_specs);
        self.replay.deinit();
        for (self.owned_const_bufs.items) |*b| b.deinit();
        self.owned_const_bufs.deinit(a);
        self.const_arena.deinit();
        a.destroy(self);
    }

    pub fn cmdCount(self: *const QsGraph) usize {
        return self.replay.cmdCount();
    }

    pub fn arenaHighWater(self: *const QsGraph) usize {
        return self.arena_hw;
    }

    pub fn numOutputs(self: *const QsGraph) usize {
        return self.out_specs.len;
    }

    fn hasZeroStrideBroadcast(t: ext.Tensor) bool {
        for (0..t.ndim) |d| {
            if (t.shape[d] > 1 and t.strides[d] == 0) return true;
        }
        return false;
    }

    fn matchesExpectedLayout(got: ext.Tensor, expected: ext.Tensor) bool {
        if (got.dtype != expected.dtype or got.ndim != expected.ndim) return false;
        for (0..expected.ndim) |d| {
            if (got.shape[d] != expected.shape[d]) return false;
            if (expected.shape[d] > 1 and got.strides[d] != expected.strides[d]) return false;
        }
        return true;
    }

    /// Zero-allocation steady-state replay of all captured Metal dispatches in 1 CB!
    pub fn runIntoBuf(
        self: *QsGraph,
        inputs: []const raw_mlx.mlx_array,
        out_buf: []raw_mlx.mlx_array,
        stream: raw_mlx.mlx_stream,
    ) !usize {
        if (inputs.len != self.in_count) return error.InvalidInputCount;
        if (self.out_specs.len > out_buf.len) return error.PrecompiledGraphOutputOverflow;

        const do_time = logEnabled();
        const t0 = if (do_time) monoNs() else 0;
        // Ensure all boundary inputs produced by MLX are available in unified memory.
        // For `.df2` (independent `df2_kv_pool` + `pool.sync`), evaluate ONLY unavailable inputs
        // in one batch instead of blind `mlx_synchronize(stream)` so DFlash2 doesn't stall 4-6 ms
        // waiting on unrelated trunk GDN/KV/PLE commit ops sitting on MLX's stream!
        if (self.domain == .df2) {
            var uneval: [256]raw_mlx.mlx_array = undefined;
            var n_un: usize = 0;
            for (inputs) |in_a| {
                if (in_a.ctx == null) continue;
                const ca: mlx_c.mlx_array = .{ .ctx = in_a.ctx };
                var avail: bool = false;
                if (mlx_c._mlx_array_is_available(&avail, ca) != 0 or !avail) {
                    if (n_un < uneval.len) {
                        uneval[n_un] = in_a;
                        n_un += 1;
                    }
                }
            }
            if (n_un > 0) {
                const ev = raw_mlx.mlx_vector_array_new_data(&uneval, n_un);
                defer _ = raw_mlx.mlx_vector_array_free(ev);
                _ = raw_mlx.mlx_eval(ev);
            }
        } else {
            _ = raw_mlx.mlx_synchronize(stream);
        }
        const t1 = if (do_time) monoNs() else 0;
        const ctx = try getContext();
        const locked = try lockDomainArena(ctx, self.domain);
        defer _ = std.c.pthread_mutex_unlock(locked.mu);

        var patch_buf: [MAX_PATCH_TENSORS]ext.Tensor = undefined;
        const total_patch = inputs.len + self.out_pool.len;
        if (total_patch > patch_buf.len) return error.TooManyInputs;
        var ephemeral: std.ArrayListUnmanaged(*anyopaque) = .empty;
        var owned_contig: std.ArrayListUnmanaged(raw_mlx.mlx_array) = .empty;
        defer {
            for (ephemeral.items) |raw_b| ext.Buffer.releaseRaw(ctx.dev.vt, raw_b);
            ephemeral.deinit(std.heap.c_allocator);
            for (owned_contig.items) |ca| _ = raw_mlx.mlx_array_free(ca);
            owned_contig.deinit(std.heap.c_allocator);
        }

        const prev_wraps_run = ctx.wraps.count();
        for (inputs, 0..) |in_a, i| {
            const expected = self.in_specs[i];
            var wrapped = try wrapExternalMlxArray(ctx, in_a, &ephemeral);
            if (!matchesExpectedLayout(wrapped, expected) and expected.isRowContiguous() and
                wrapped.dtype == expected.dtype and wrapped.ndim == expected.ndim and
                std.mem.eql(i32, wrapped.shape[0..expected.ndim], expected.shape[0..expected.ndim]))
            {
                // Input arrived with 0-stride broadcast or non-contiguous view while graph expects
                // canonical row-contiguous layout: materialize a contiguous copy on CPU/MLX stream.
                var contig_a = raw_mlx.mlx_array_new();
                if (raw_mlx.mlx_contiguous(&contig_a, in_a, false, stream) != 0) {
                    _ = raw_mlx.mlx_array_free(contig_a);
                    return error.InvalidShape;
                }
                if (raw_mlx.mlx_array_eval(contig_a) != 0) {
                    _ = raw_mlx.mlx_array_free(contig_a);
                    return error.InvalidShape;
                }
                owned_contig.append(std.heap.c_allocator, contig_a) catch {
                    _ = raw_mlx.mlx_array_free(contig_a);
                    return error.OutOfMemory;
                };
                wrapped = try wrapExternalMlxArray(ctx, contig_a, &ephemeral);
            }
            if (!matchesExpectedLayout(wrapped, expected)) {
                if (logEnabled()) {
                    raw_kit.log.info(
                        "[quicksilver-fail] runIntoBuf layout mismatch in[{d}]: got(dt={s},nd={d},sh={any},st={any}) exp(dt={s},nd={d},sh={any},st={any})\n",
                        .{
                            i,
                            @tagName(wrapped.dtype),
                            wrapped.ndim,
                            wrapped.shape[0..wrapped.ndim],
                            wrapped.strides[0..wrapped.ndim],
                            @tagName(expected.dtype),
                            expected.ndim,
                            expected.shape[0..expected.ndim],
                            expected.strides[0..expected.ndim],
                        },
                    );
                }
                return error.InvalidShape;
            }
            patch_buf[i] = wrapped;
        }
        if (ctx.wraps.count() != prev_wraps_run) {
            ctx.commitResidency();
        }

        // Select a ping-pong ring slot guaranteed disjoint from every live input pointer!
        var slot: usize = self.ring_idx;
        if (self.out_pool.len > 0) {
            var chosen: ?usize = null;
            for (0..OUT_POOL_RING_LEN) |attempt| {
                const cand = (slot + attempt) % OUT_POOL_RING_LEN;
                var collides = false;
                outer_chk: for (self.out_pool) |ent| {
                    const p_cand = ent.ptrs[cand];
                    for (patch_buf[0..inputs.len]) |in_t| {
                        if (in_t.host_ptr) |hp| {
                            if (@intFromPtr(hp) == p_cand) {
                                collides = true;
                                break :outer_chk;
                            }
                        }
                    }
                }
                if (!collides) {
                    chosen = cand;
                    break;
                }
            }
            slot = chosen orelse return error.InvalidShape;
            self.ring_idx = @intCast((slot + 1) % OUT_POOL_RING_LEN);
            for (self.out_pool) |ent| {
                patch_buf[ent.patch_id] = ent.tensors[slot];
            }
        }
        const t2 = if (do_time) monoNs() else 0;

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var enc = if (self.use_concurrent) try cb.beginComputeConcurrent() else try cb.beginCompute();
        var enc_ended = false;
        errdefer if (!enc_ended) enc.end();

        try self.replay.replay(&enc, patch_buf[0..total_patch]);
        enc.end();
        enc_ended = true;
        const t2a = if (do_time) monoNs() else 0;
        try cb.commitAsync();
        const t2b = if (do_time) monoNs() else 0;
        const timing = try cb.wait();
        const t3 = if (do_time) monoNs() else 0;

        var got: usize = 0;
        errdefer for (out_buf[0..got]) |*a| {
            if (a.ctx != null) {
                _ = raw_mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        };
        var out_bytes_sum: u64 = 0;
        for (self.out_specs, 0..) |spec, i| {
            const pmap = if (i < self.out_pool_map.len) self.out_pool_map[i] else -1;
            if (pmap >= 0) {
                // Zero-copy O(1) MLX handle clone pointing directly at the resident ring buffer!
                var cloned = raw_mlx.mlx_array_new();
                if (raw_mlx.mlx_array_set(&cloned, self.out_pool[@intCast(pmap)].arrs[slot]) != 0) {
                    _ = raw_mlx.mlx_array_free(cloned);
                    return error.OutOfMemory;
                }
                out_buf[i] = cloned;
                got = i + 1;
                continue;
            }
            const actual_t = if (spec.patch_id) |pid| blk_p: {
                const src_p = patch_buf[pid];
                var pt = spec;
                pt.mtl_buf = src_p.mtl_buf;
                pt.byte_offset = src_p.byte_offset + spec.patch_rel_offset;
                pt.host_ptr = if (src_p.host_ptr) |hp| hp + spec.patch_rel_offset else null;
                pt.inline_ptr = if (src_p.inline_ptr) |ip| @ptrFromInt(@intFromPtr(ip) + spec.patch_rel_offset) else null;
                break :blk_p pt;
            } else spec;
            out_bytes_sum += actual_t.nbytes();
            out_buf[i] = try materializeToMlx(actual_t);
            got = i + 1;
        }
        if (do_time) {
            const t4 = monoNs();
            if (self.domain == .trunk) {
                _ = g_prof_sync_ns.fetchAdd(t1 - t0, .monotonic);
                _ = g_prof_wrap_ns.fetchAdd(t2 - t1, .monotonic);
                _ = g_prof_enc_ns.fetchAdd(t2a - t2, .monotonic);
                _ = g_prof_commit_ns.fetchAdd(t2b - t2a, .monotonic);
                _ = g_prof_gpu_ns.fetchAdd(t3 - t2b, .monotonic);
                _ = g_prof_gpu_hw_us.fetchAdd(@intFromFloat(@max(timing.elapsedMs(), 0.0) * 1000.0), .monotonic);
                _ = g_prof_mat_ns.fetchAdd(t4 - t3, .monotonic);
                _ = g_prof_mat_bytes.fetchAdd(out_bytes_sum, .monotonic);
                const is_1graph = self.cmdCount() >= 200;
                const period: u64 = if (is_1graph) 10 else 110;
                const cnt = g_prof_calls.fetchAdd(1, .monotonic) + 1;
                if (cnt % period == 0) {
                    const s_ms = @as(f64, @floatFromInt(g_prof_sync_ns.swap(0, .monotonic))) / 1e6;
                    const w_ms = @as(f64, @floatFromInt(g_prof_wrap_ns.swap(0, .monotonic))) / 1e6;
                    const e_ms = @as(f64, @floatFromInt(g_prof_enc_ns.swap(0, .monotonic))) / 1e6;
                    const c_ms = @as(f64, @floatFromInt(g_prof_commit_ns.swap(0, .monotonic))) / 1e6;
                    const g_ms = @as(f64, @floatFromInt(g_prof_gpu_ns.swap(0, .monotonic))) / 1e6;
                    const hw_ms = @as(f64, @floatFromInt(g_prof_gpu_hw_us.swap(0, .monotonic))) / 1e3;
                    const m_ms = @as(f64, @floatFromInt(g_prof_mat_ns.swap(0, .monotonic))) / 1e6;
                    const mb = @as(f64, @floatFromInt(g_prof_mat_bytes.swap(0, .monotonic))) / (1024.0 * 1024.0);
                    raw_kit.log.info(
                        "[qs-round-break] per-round ({s}, cmds={d}, pooled={d}): sync={d:.2}ms wrap={d:.2}ms enc={d:.2}ms commit={d:.2}ms wait={d:.2}ms (gpu_hw={d:.2}ms) mat={d:.2}ms ({d:.1} MiB) tot={d:.2}ms\n",
                        .{ if (is_1graph) "1-graph" else "11-seg", self.cmdCount(), self.out_pool.len, s_ms / 10.0, w_ms / 10.0, e_ms / 10.0, c_ms / 10.0, g_ms / 10.0, hw_ms / 10.0, m_ms / 10.0, mb / 10.0, (s_ms + w_ms + e_ms + c_ms + g_ms + m_ms) / 10.0 },
                    );
                }
            } else {
                _ = g_df2_sync_ns.fetchAdd(t1 - t0, .monotonic);
                _ = g_df2_wrap_ns.fetchAdd(t2 - t1, .monotonic);
                _ = g_df2_enc_ns.fetchAdd(t2a - t2, .monotonic);
                _ = g_df2_commit_ns.fetchAdd(t2b - t2a, .monotonic);
                _ = g_df2_gpu_ns.fetchAdd(t3 - t2b, .monotonic);
                _ = g_df2_gpu_hw_us.fetchAdd(@intFromFloat(@max(timing.elapsedMs(), 0.0) * 1000.0), .monotonic);
                _ = g_df2_mat_ns.fetchAdd(t4 - t3, .monotonic);
                const cnt = g_df2_calls.fetchAdd(1, .monotonic) + 1;
                if (cnt % 10 == 0) {
                    const s_ms = @as(f64, @floatFromInt(g_df2_sync_ns.swap(0, .monotonic))) / 1e6;
                    const w_ms = @as(f64, @floatFromInt(g_df2_wrap_ns.swap(0, .monotonic))) / 1e6;
                    const e_ms = @as(f64, @floatFromInt(g_df2_enc_ns.swap(0, .monotonic))) / 1e6;
                    const c_ms = @as(f64, @floatFromInt(g_df2_commit_ns.swap(0, .monotonic))) / 1e6;
                    const g_ms = @as(f64, @floatFromInt(g_df2_gpu_ns.swap(0, .monotonic))) / 1e6;
                    const hw_ms = @as(f64, @floatFromInt(g_df2_gpu_hw_us.swap(0, .monotonic))) / 1e3;
                    const m_ms = @as(f64, @floatFromInt(g_df2_mat_ns.swap(0, .monotonic))) / 1e6;
                    raw_kit.log.info(
                        "[qs-df2-break] per-round (cmds={d}, pooled={d}): sync={d:.2}ms wrap={d:.2}ms enc={d:.2}ms commit={d:.2}ms wait={d:.2}ms (gpu_hw={d:.2}ms) mat={d:.2}ms tot={d:.2}ms\n",
                        .{ self.cmdCount(), self.out_pool.len, s_ms / 10.0, w_ms / 10.0, e_ms / 10.0, c_ms / 10.0, g_ms / 10.0, hw_ms / 10.0, m_ms / 10.0, (s_ms + w_ms + e_ms + c_ms + g_ms + m_ms) / 10.0 },
                    );
                }
            }
        }
        return self.out_specs.len;
    }
};

const DirectSegKey = struct {
    model_hash: u64,
    seg_hash: u64,
};

const DirectSegInSig = struct {
    dtype: ext.DType,
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,

    fn fromTensor(t: ext.Tensor) DirectSegInSig {
        var sh: [ext.types.MAX_DIMS]i32 = @splat(0);
        var st: [ext.types.MAX_DIMS]i64 = @splat(0);
        for (0..t.ndim) |d| {
            sh[d] = t.shape[d];
            st[d] = t.strides[d];
        }
        return .{ .dtype = t.dtype, .ndim = t.ndim, .shape = sh, .strides = st };
    }
};

const DirectSegOutKind = enum(u8) { seg_arena, input_patch, external };

const DirectSegOutSpec = struct {
    kind: DirectSegOutKind,
    idx: u32,
    delta: usize,
    ext_mtl_buf: ?*anyopaque = null,
    ext_host_ptr: ?[*]u8 = null,
    dtype: ext.DType,
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,
};

const CachedDirectSeg = struct {
    in_sigs: []DirectSegInSig,
    alloc_sizes: []usize,
    cmds: []qs.replay.DispatchCmd,
    bindings: []qs.replay.SlotBinding,
    binding_alloc_rel: []i32,
    bytes_pool: []u8,
    const_buf: ?ext.Buffer = null,
    owned_const_bufs: []ext.Buffer = &.{},
    out_specs: []DirectSegOutSpec,
    layout_bytes: []u8,

    fn deinit(self: *CachedDirectSeg, alloc: std.mem.Allocator) void {
        alloc.free(self.in_sigs);
        alloc.free(self.alloc_sizes);
        alloc.free(self.cmds);
        alloc.free(self.bindings);
        alloc.free(self.binding_alloc_rel);
        alloc.free(self.bytes_pool);
        if (self.const_buf) |*cb| cb.deinit();
        for (self.owned_const_bufs) |*b| b.deinit();
        if (self.owned_const_bufs.len > 0) alloc.free(self.owned_const_bufs);
        alloc.free(self.out_specs);
        alloc.free(self.layout_bytes);
    }
};

const MAX_DIRECT_SEG_CACHE: usize = 2048;
var g_direct_seg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_direct_seg_cache: std.AutoHashMapUnmanaged(DirectSegKey, CachedDirectSeg) = .empty;

/// Evicts and frees every cached direct segment belonging to `model_hash` on model unload so
/// raw `MTLBuffer` weight pointers can never outlive `LoadedModel` or alias via heap-address ABA.
pub fn evictDirectSegCacheForModel(model_hash: u64) void {
    const alloc = std.heap.c_allocator;
    _ = std.c.pthread_mutex_lock(&g_direct_seg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_direct_seg_mu);
    while (true) {
        var found: ?DirectSegKey = null;
        var it = g_direct_seg_cache.keyIterator();
        while (it.next()) |kp| {
            if (kp.model_hash == model_hash) {
                found = kp.*;
                break;
            }
        }
        const k = found orelse break;
        if (g_direct_seg_cache.fetchRemove(k)) |kv| {
            var seg = kv.value;
            seg.deinit(alloc);
        }
    }
}
var g_dir_unpooled_bytes: std.atomic.Value(u64) = .init(0);
var g_dir_unpooled_cnt: std.atomic.Value(u64) = .init(0);
var g_dir_splice_hits: std.atomic.Value(u64) = .init(0);
var g_dir_splice_misses: std.atomic.Value(u64) = .init(0);
var g_dir_eval_ns: std.atomic.Value(u64) = .init(0);
var g_dir_eval_cnt: std.atomic.Value(u64) = .init(0);
var g_dir_eph_cnt: std.atomic.Value(u64) = .init(0);
var g_dir_profiled: std.atomic.Value(u32) = .init(0);
var g_dir_reject_logged: std.atomic.Value(u32) = .init(0);

/// One-shot 40-layer direct Metal session (`DirectSession`): records/splices an entire multi-segment
/// forward pass (including Sparse QSA, dynamic batch sizes, drain tails, `W > 8`) into ONE
/// record-only `ReplayGraph`, runs optimal BFS concurrent scheduling (`MTLDispatchTypeConcurrent`)
/// + wave-aware liveness compaction onto resident `locked.arena`, executes ALL 40 layers in ONE
/// Metal command buffer (zero inter-segment `mlx_synchronize` / `cb.wait`), and writes large outputs
/// directly into `g_shared_out_pool` (zero CPU memcpy!).
pub const DirectSession = struct {
    ctx: *qs.Context,
    locked_mu: *std.c.pthread_mutex_t,
    locked_arena: *ext.Arena,
    domain: ArenaDomain,
    cap_arena: *ext.Arena,
    const_arena: *ext.Arena,
    owned_const_bufs: std.ArrayListUnmanaged(ext.Buffer) = .empty,
    replay: *ext.ReplayGraph,
    enc: ext.Encoder,
    sess: Session,
    prev_sess: ?*Session,
    stream: raw_mlx.mlx_stream,
    ephemeral: std.ArrayListUnmanaged(*anyopaque) = .empty,
    t0_ns: u64 = 0,
    t_sync_ns: u64 = 0,

    pub fn begin(domain: ArenaDomain, stream: raw_mlx.mlx_stream, est_bytes: usize) !*DirectSession {
        const do_t = logEnabled();
        const t0 = if (do_t) monoNs() else 0;
        _ = raw_mlx.mlx_synchronize(stream);
        const t1 = if (do_t) monoNs() else 0;

        const ctx = try getContext();
        const locked = try lockDomainArena(ctx, domain);
        errdefer _ = std.c.pthread_mutex_unlock(locked.mu);

        const cap_arena = try getReusableCapArena(ctx, domain, est_bytes);
        const const_arena = try getReusableDirectConstArena(ctx);
        const alloc = std.heap.c_allocator;
        if (g_direct_replay == null) {
            g_direct_replay = ext.ReplayGraph.init(alloc);
        } else {
            g_direct_replay.?.clear();
        }
        const replay = &g_direct_replay.?;

        const ds = try alloc.create(DirectSession);
        ds.* = .{
            .ctx = ctx,
            .locked_mu = locked.mu,
            .locked_arena = locked.arena,
            .domain = domain,
            .cap_arena = cap_arena,
            .const_arena = const_arena,
            .replay = replay,
            .enc = .{ .vt = ctx.dev.vt, .raw = null },
            .sess = undefined,
            .prev_sess = tls_session,
            .stream = stream,
            .t0_ns = t0,
            .t_sync_ns = t1,
        };
        ds.enc.attachRecorder(replay);
        ds.sess = .{
            .ctx = ctx,
            .arena = cap_arena,
            .const_arena = const_arena,
            .owned_const_bufs = &ds.owned_const_bufs,
            .enc = &ds.enc,
            .stream = stream,
            .ephemeral_out = &ds.ephemeral,
        };
        tls_session = &ds.sess;
        return ds;
    }

    /// Segment-spliced `DirectSession` dispatch: on a cache hit for `(model_hash, seg_hash)` with
    /// matching input shapes/strides/dtypes, splices the pre-recorded segment commands directly into
    /// `self.replay` in ~0.03 ms (0.33 ms for all 11 segments!), eliminating per-round Zig/MLX graph
    /// rebuild overhead (`10-16 ms -> 0.4 ms`) while still fusing seamlessly with live external QSA!
    pub fn spliceOrRecord(
        self: *DirectSession,
        model_hash: u64,
        seg_hash: u64,
        allow_cache: bool,
        comptime CtxType: type,
        ctx_ptr: *CtxType,
        comptime build_fn: fn (*CtxType, []const raw_mlx.mlx_array) anyerror![]raw_mlx.mlx_array,
        inputs: []const raw_mlx.mlx_array,
        layout_bytes_out: []u8,
    ) ![]raw_mlx.mlx_array {
        const alloc = std.heap.c_allocator;

        // 1. Resolve all segment inputs FIRST (while `ephemeral_out` is active so transient MLX
        //    buffers never enter `ctx.wraps`) and mix their exact `(dtype, ndim, shape, strides)`
        //    signatures into `dkey.seg_hash` so distinct input layouts NEVER collide in cache!
        var in_t_buf: [256]ext.Tensor = undefined;
        var in_sig_buf: [256]DirectSegInSig = undefined;
        const can_key = inputs.len <= in_t_buf.len;
        var full_seg_hash = seg_hash;
        if (can_key) {
            for (inputs, 0..) |in_a, ii| {
                const t = try resolveTensor(&self.sess, in_a);
                in_t_buf[ii] = t;
                in_sig_buf[ii] = DirectSegInSig.fromTensor(t);
            }
            full_seg_hash = std.hash.Wyhash.hash(seg_hash, std.mem.sliceAsBytes(in_sig_buf[0..inputs.len]));
        }
        const dkey: DirectSegKey = .{ .model_hash = model_hash, .seg_hash = full_seg_hash };

        // 2. Fast path: cache hit in `g_direct_seg_cache` (guarded by `g_direct_seg_mu`).
        if (can_key) {
            _ = std.c.pthread_mutex_lock(&g_direct_seg_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_direct_seg_mu);
            if (g_direct_seg_cache.getPtr(dkey)) |seg| {
                if (seg.in_sigs.len == inputs.len and seg.layout_bytes.len == layout_bytes_out.len) {
                    var sig_ok = true;
                    for (0..inputs.len) |ii| {
                        if (!std.meta.eql(seg.in_sigs[ii], in_sig_buf[ii])) {
                            sig_ok = false;
                            break;
                        }
                    }
                    if (sig_ok) {
                        const n_allocs = seg.alloc_sizes.len;
                        const new_offs = try alloc.alloc(usize, n_allocs);
                        defer alloc.free(new_offs);
                        for (seg.alloc_sizes, 0..) |sz, ai| {
                            const ab = try self.cap_arena.allocBytes(sz);
                            try self.sess.arena_allocs.append(alloc, .{ .old_off = ab.byte_offset, .size = sz });
                            new_offs[ai] = ab.byte_offset;
                        }

                        const bytes_base = self.replay.bytes_pool.items.len;
                        if (seg.bytes_pool.len > 0) {
                            try self.replay.bytes_pool.appendSlice(alloc, seg.bytes_pool);
                        }
                        const bind_base = self.replay.bindings.items.len;
                        const cap_raw = self.cap_arena.buf.raw;
                        try self.replay.bindings.ensureUnusedCapacity(alloc, seg.bindings.len);
                        for (seg.bindings, 0..) |b_src, bi| {
                            var b = b_src;
                            const rel_a = seg.binding_alloc_rel[bi];
                            if (rel_a >= 0) {
                                b.kind = .buffer;
                                b.mtl_buf = cap_raw;
                                b.offset_or_len = new_offs[@intCast(rel_a)] + b.offset_or_len;
                            } else if (b.kind == .patch_tensor) {
                                const it = in_t_buf[b.patch_id];
                                b.kind = .buffer;
                                b.mtl_buf = it.mtl_buf;
                                b.offset_or_len = it.byte_offset + b.offset_or_len;
                            } else if (b.kind == .inline_bytes) {
                                b.bytes_pool_off += @intCast(bytes_base);
                            }
                            self.replay.bindings.appendAssumeCapacity(b);
                        }
                        try self.replay.cmds.ensureUnusedCapacity(alloc, seg.cmds.len);
                        for (seg.cmds) |c_src| {
                            var c = c_src;
                            c.binding_start += @intCast(bind_base);
                            self.replay.cmds.appendAssumeCapacity(c);
                        }

                        const outs = try alloc.alloc(raw_mlx.mlx_array, seg.out_specs.len);
                        errdefer alloc.free(outs);
                        const cap_ptr = self.cap_arena.buf.ptr;
                        for (seg.out_specs, 0..) |os, oi| {
                            var t: ext.Tensor = .{
                                .mtl_buf = null,
                                .host_ptr = null,
                                .byte_offset = 0,
                                .dtype = os.dtype,
                                .ndim = os.ndim,
                                .shape = os.shape,
                                .strides = os.strides,
                            };
                            switch (os.kind) {
                                .seg_arena => {
                                    t.mtl_buf = cap_raw;
                                    t.byte_offset = new_offs[os.idx] + os.delta;
                                    t.host_ptr = if (cap_ptr) |p| p + t.byte_offset else null;
                                },
                                .input_patch => {
                                    const it = in_t_buf[os.idx];
                                    t.mtl_buf = it.mtl_buf;
                                    t.byte_offset = it.byte_offset + os.delta;
                                    t.host_ptr = if (it.host_ptr) |p| p + os.delta else null;
                                },
                                .external => {
                                    t.mtl_buf = os.ext_mtl_buf;
                                    t.byte_offset = os.delta;
                                    t.host_ptr = os.ext_host_ptr;
                                },
                            }
                            outs[oi] = try self.sess.allocSlot(t);
                        }
                        @memcpy(layout_bytes_out, seg.layout_bytes);
                        if (logEnabled()) _ = g_dir_splice_hits.fetchAdd(1, .monotonic);
                        return outs;
                    }
                }
            }
        }

        if (logEnabled()) _ = g_dir_splice_misses.fetchAdd(1, .monotonic);

        // 3. Miss: temporarily clear `ephemeral_out` during `build_fn` so all static model weights
        //    (~24 GiB!) are cached ONCE in `ctx.wraps` + `ctx.residency` instead of re-wrapped!
        const try_cache = allow_cache and can_key and blk_tc: {
            _ = std.c.pthread_mutex_lock(&g_direct_seg_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_direct_seg_mu);
            break :blk_tc g_direct_seg_cache.count() < MAX_DIRECT_SEG_CACHE and !g_direct_seg_cache.contains(dkey);
        };
        if (!try_cache) {
            if (can_key) {
                var live_in_slots: [256]raw_mlx.mlx_array = undefined;
                for (in_t_buf[0..inputs.len], 0..) |t, ii| live_in_slots[ii] = try self.sess.allocSlot(t);
                const prev_eph = self.sess.ephemeral_out;
                const wraps_before = self.ctx.wraps.count();
                self.sess.ephemeral_out = null;
                defer {
                    self.sess.ephemeral_out = prev_eph;
                    if (self.ctx.wraps.count() != wraps_before) self.ctx.commitResidency();
                }
                const outs = try build_fn(ctx_ptr, live_in_slots[0..inputs.len]);
                @memcpy(layout_bytes_out, std.mem.asBytes(&ctx_ptr.layout));
                return outs;
            }
            const outs = try build_fn(ctx_ptr, inputs);
            @memcpy(layout_bytes_out, std.mem.asBytes(&ctx_ptr.layout));
            return outs;
        }

        // 4. Cacheable miss: tag inputs with `patch_id = 0..n_in`, record once with
        //    `ephemeral_out = null`, save `CachedDirectSeg`, and resolve `.patch_tensor` live!
        var tagged_in_buf: [256]raw_mlx.mlx_array = undefined;
        var has_zero_bcast = false;
        for (in_t_buf[0..inputs.len], 0..) |t, ii| {
            if (QsGraph.hasZeroStrideBroadcast(t)) has_zero_bcast = true;
            var t_tag = t;
            t_tag.patch_id = @intCast(ii);
            t_tag.patch_rel_offset = 0;
            tagged_in_buf[ii] = try self.sess.allocSlot(t_tag);
        }
        if (has_zero_bcast) {
            var live_in_slots: [256]raw_mlx.mlx_array = undefined;
            for (in_t_buf[0..inputs.len], 0..) |t, ii| live_in_slots[ii] = try self.sess.allocSlot(t);
            const prev_eph = self.sess.ephemeral_out;
            const wraps_before = self.ctx.wraps.count();
            self.sess.ephemeral_out = null;
            defer {
                self.sess.ephemeral_out = prev_eph;
                if (self.ctx.wraps.count() != wraps_before) self.ctx.commitResidency();
            }
            const outs = try build_fn(ctx_ptr, live_in_slots[0..inputs.len]);
            @memcpy(layout_bytes_out, std.mem.asBytes(&ctx_ptr.layout));
            return outs;
        }

        const cmd0 = self.replay.cmds.items.len;
        const bind0 = self.replay.bindings.items.len;
        const bytes0 = self.replay.bytes_pool.items.len;
        const alloc0 = self.sess.arena_allocs.items.len;
        const const0 = self.const_arena.offset;
        const oc0 = self.owned_const_bufs.items.len;
        const eph0 = self.ephemeral.items.len;

        const outs = blk_rec: {
            const prev_eph = self.sess.ephemeral_out;
            const wraps_before = self.ctx.wraps.count();
            self.sess.ephemeral_out = null;
            defer {
                self.sess.ephemeral_out = prev_eph;
                if (self.ctx.wraps.count() != wraps_before) self.ctx.commitResidency();
            }
            break :blk_rec try build_fn(ctx_ptr, tagged_in_buf[0..inputs.len]);
        };
        @memcpy(layout_bytes_out, std.mem.asBytes(&ctx_ptr.layout));

        const cmd1 = self.replay.cmds.items.len;
        const bind1 = self.replay.bindings.items.len;
        const bytes1 = self.replay.bytes_pool.items.len;
        const alloc1 = self.sess.arena_allocs.items.len;
        const const1 = self.const_arena.offset;
        const oc1 = self.owned_const_bufs.items.len;
        const cap_raw = self.cap_arena.buf.raw;
        const const_raw = self.const_arena.buf.raw;
        const seg_allocs = self.sess.arena_allocs.items[alloc0..alloc1];

        var can_store = (self.ephemeral.items.len == eph0) and (outs.len > 0);
        var reject_why: []const u8 = if (self.ephemeral.items.len != eph0) "ephemeral" else if (outs.len == 0) "no_outs" else "ok";
        if (can_store) {
            for (self.replay.bindings.items[bind0..bind1]) |b| {
                if (b.kind == .buffer) {
                    if (b.mtl_buf == cap_raw) {
                        if (findArenaAlloc(seg_allocs, b.offset_or_len) == null) {
                            can_store = false;
                            reject_why = "bind_cap_outside";
                            break;
                        }
                    } else if (b.mtl_buf == const_raw and b.offset_or_len < const0) {
                        can_store = false;
                        reject_why = "bind_const_before";
                        break;
                    }
                }
            }
        }
        if (can_store) {
            for (outs) |oa| {
                const slot_ent = self.sess.getSlot(oa) orelse {
                    can_store = false;
                    reject_why = "out_not_slot";
                    break;
                };
                const t = slot_ent.tensor;
                if (t.patch_id == null and t.mtl_buf == cap_raw) {
                    if (findArenaAlloc(seg_allocs, t.byte_offset) == null) {
                        can_store = false;
                        reject_why = "out_cap_outside";
                        break;
                    }
                } else if (t.patch_id == null and t.mtl_buf == const_raw) {
                    can_store = false;
                    reject_why = "out_const";
                    break;
                }
            }
        }
        if (!can_store and logEnabled() and g_dir_reject_logged.fetchAdd(1, .monotonic) < 12) {
            raw_kit.log.info("[qs-splice-nostore] why={s} eph_delta={d} outs={d}\n", .{
                reject_why, self.ephemeral.items.len - eph0, outs.len,
            });
        }

        if (can_store) {
            self.storeCachedDirectSeg(
                dkey,
                in_t_buf[0..inputs.len],
                seg_allocs,
                cmd0,
                cmd1,
                bind0,
                bind1,
                bytes0,
                bytes1,
                const0,
                const1,
                oc0,
                oc1,
                outs,
                layout_bytes_out,
            ) catch {};
        }

        // Resolve all `.patch_tensor` bindings in `[bind0..bind1]` back to live `in_t_buf` tensors
        // so THIS round executes cleanly in `executeAndMaterialize`!
        for (self.replay.bindings.items[bind0..bind1]) |*b| {
            if (b.kind == .patch_tensor) {
                const it = in_t_buf[b.patch_id];
                b.kind = .buffer;
                b.mtl_buf = it.mtl_buf;
                b.offset_or_len = it.byte_offset + b.offset_or_len;
            }
        }
        for (outs) |oa| {
            if (self.sess.getSlot(oa)) |slot_ent| {
                if (slot_ent.tensor.patch_id) |pid| {
                    const it = in_t_buf[pid];
                    const delta = slot_ent.tensor.patch_rel_offset;
                    slot_ent.tensor.patch_id = null;
                    slot_ent.tensor.patch_rel_offset = 0;
                    slot_ent.tensor.mtl_buf = it.mtl_buf;
                    slot_ent.tensor.byte_offset = it.byte_offset + delta;
                    slot_ent.tensor.host_ptr = if (it.host_ptr) |p| p + delta else null;
                }
            }
        }
        return outs;
    }

    fn storeCachedDirectSeg(
        self: *DirectSession,
        dkey: DirectSegKey,
        in_ts: []const ext.Tensor,
        seg_allocs: []const ArenaAlloc,
        cmd0: usize,
        cmd1: usize,
        bind0: usize,
        bind1: usize,
        bytes0: usize,
        bytes1: usize,
        const0: usize,
        const1: usize,
        oc0: usize,
        oc1: usize,
        outs: []const raw_mlx.mlx_array,
        layout_bytes: []const u8,
    ) !void {
        const alloc = std.heap.c_allocator;
        const n_cmds = cmd1 - cmd0;
        const n_binds = bind1 - bind0;
        const n_bytes = bytes1 - bytes0;
        const n_const = const1 - const0;
        const cap_raw = self.cap_arena.buf.raw;
        const const_raw = self.const_arena.buf.raw;

        const in_sigs = try alloc.alloc(DirectSegInSig, in_ts.len);
        errdefer alloc.free(in_sigs);
        for (in_ts, 0..) |t, ii| in_sigs[ii] = DirectSegInSig.fromTensor(t);

        const alloc_sizes = try alloc.alloc(usize, seg_allocs.len);
        errdefer alloc.free(alloc_sizes);
        for (seg_allocs, 0..) |a, ai| alloc_sizes[ai] = a.size;

        var seg_const_buf: ?ext.Buffer = null;
        errdefer if (seg_const_buf) |*b| b.deinit();
        var need_commit = false;
        if (n_const > 0) {
            var cb = try self.ctx.allocBuffer(@max(n_const, 16));
            errdefer cb.deinit();
            const src_ptr = self.const_arena.buf.ptr orelse return error.InvalidShape;
            const dst_ptr = cb.ptr orelse return error.InvalidShape;
            @memcpy(dst_ptr[0..n_const], src_ptr[const0..const1]);
            self.ctx.makeBufferResident(cb.raw);
            need_commit = true;
            seg_const_buf = cb;
        }

        const n_oc = oc1 - oc0;
        var seg_owned_const: []ext.Buffer = &.{};
        if (n_oc > 0) {
            seg_owned_const = try alloc.alloc(ext.Buffer, n_oc);
            for (0..n_oc) |i| {
                const b = self.owned_const_bufs.items[oc0 + i];
                seg_owned_const[i] = b;
                self.ctx.makeBufferResident(b.raw);
                need_commit = true;
            }
            self.owned_const_bufs.items.len = oc0;
        }
        errdefer {
            for (seg_owned_const) |*b| b.deinit();
            if (seg_owned_const.len > 0) alloc.free(seg_owned_const);
        }
        if (need_commit) self.ctx.commitResidency();

        const cmds = try alloc.alloc(qs.replay.DispatchCmd, n_cmds);
        errdefer alloc.free(cmds);
        for (self.replay.cmds.items[cmd0..cmd1], 0..) |c_src, ci| {
            var c = c_src;
            c.binding_start -= @intCast(bind0);
            cmds[ci] = c;
        }

        const bindings = try alloc.alloc(qs.replay.SlotBinding, n_binds);
        errdefer alloc.free(bindings);
        const binding_alloc_rel = try alloc.alloc(i32, n_binds);
        errdefer alloc.free(binding_alloc_rel);
        for (self.replay.bindings.items[bind0..bind1], 0..) |b_src, bi| {
            var b = b_src;
            var rel_a: i32 = -1;
            if (b.kind == .buffer) {
                if (b.mtl_buf == cap_raw) {
                    const ai = findArenaAlloc(seg_allocs, b.offset_or_len) orelse return error.InvalidShape;
                    rel_a = @intCast(ai);
                    b.offset_or_len = b.offset_or_len - seg_allocs[ai].old_off;
                    b.mtl_buf = null;
                } else if (b.mtl_buf == const_raw) {
                    b.mtl_buf = seg_const_buf.?.raw;
                    b.offset_or_len -= const0;
                }
            } else if (b.kind == .inline_bytes) {
                b.bytes_pool_off -= @intCast(bytes0);
            }
            bindings[bi] = b;
            binding_alloc_rel[bi] = rel_a;
        }

        const bytes_pool = try alloc.alloc(u8, n_bytes);
        errdefer alloc.free(bytes_pool);
        if (n_bytes > 0) @memcpy(bytes_pool, self.replay.bytes_pool.items[bytes0..bytes1]);

        const out_specs = try alloc.alloc(DirectSegOutSpec, outs.len);
        errdefer alloc.free(out_specs);
        for (outs, 0..) |oa, oi| {
            const slot_ent = self.sess.getSlot(oa) orelse return error.InvalidShape;
            const t = slot_ent.tensor;
            if (t.patch_id) |pid| {
                out_specs[oi] = .{
                    .kind = .input_patch,
                    .idx = pid,
                    .delta = t.patch_rel_offset,
                    .dtype = t.dtype,
                    .ndim = t.ndim,
                    .shape = t.shape,
                    .strides = t.strides,
                };
            } else if (t.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(seg_allocs, t.byte_offset) orelse return error.InvalidShape;
                out_specs[oi] = .{
                    .kind = .seg_arena,
                    .idx = @intCast(ai),
                    .delta = t.byte_offset - seg_allocs[ai].old_off,
                    .dtype = t.dtype,
                    .ndim = t.ndim,
                    .shape = t.shape,
                    .strides = t.strides,
                };
            } else {
                out_specs[oi] = .{
                    .kind = .external,
                    .idx = 0,
                    .delta = t.byte_offset,
                    .ext_mtl_buf = t.mtl_buf,
                    .ext_host_ptr = t.host_ptr,
                    .dtype = t.dtype,
                    .ndim = t.ndim,
                    .shape = t.shape,
                    .strides = t.strides,
                };
            }
        }

        const lb_copy = try alloc.alloc(u8, layout_bytes.len);
        errdefer alloc.free(lb_copy);
        @memcpy(lb_copy, layout_bytes);

        const new_seg: CachedDirectSeg = .{
            .in_sigs = in_sigs,
            .alloc_sizes = alloc_sizes,
            .cmds = cmds,
            .bindings = bindings,
            .binding_alloc_rel = binding_alloc_rel,
            .bytes_pool = bytes_pool,
            .const_buf = seg_const_buf,
            .owned_const_bufs = seg_owned_const,
            .out_specs = out_specs,
            .layout_bytes = lb_copy,
        };
        {
            _ = std.c.pthread_mutex_lock(&g_direct_seg_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_direct_seg_mu);
            if (try g_direct_seg_cache.fetchPut(alloc, dkey, new_seg)) |old_kv| {
                var old_seg = old_kv.value;
                old_seg.deinit(alloc);
            }
        }
    }

    fn cleanup(self: *DirectSession) void {
        const alloc = std.heap.c_allocator;
        for (self.ephemeral.items) |raw_b| ext.Buffer.releaseRaw(self.ctx.dev.vt, raw_b);
        self.ephemeral.deinit(alloc);
        for (self.owned_const_bufs.items) |*b| b.deinit();
        self.owned_const_bufs.deinit(alloc);
        self.sess.deinit();
        self.replay.clear();
        self.cap_arena.reset() catch |err| {
            if (err == error.Busy) @panic("DirectSession.cleanup: cap_arena still held by an uncommitted command buffer");
        };
        self.const_arena.reset() catch |err| {
            if (err == error.Busy) @panic("DirectSession.cleanup: const_arena still held by an uncommitted command buffer");
        };
        const mu = self.locked_mu;
        alloc.destroy(self);
        _ = std.c.pthread_mutex_unlock(mu);
    }

    pub fn abort(self: *DirectSession, out_ptrs: []const *raw_mlx.mlx_array) void {
        tls_session = self.prev_sess;
        for (out_ptrs) |p| {
            if (isQsArray(p.*)) p.* = .{ .ctx = null };
        }
        self.cleanup();
    }

    pub fn executeAndMaterialize(self: *DirectSession, out_ptrs: []const *raw_mlx.mlx_array) !void {
        const alloc = std.heap.c_allocator;
        const do_t = logEnabled();
        const t_bld = if (do_t) monoNs() else 0;

        // 1. Collect unique `QsArray` output slots while still in session so any non-contiguous
        //    output can emit `copyStrided` onto the same `ReplayGraph` before replay!
        var ptr_to_uniq = try alloc.alloc(i32, out_ptrs.len);
        defer alloc.free(ptr_to_uniq);
        @memset(ptr_to_uniq, -1);

        var uniq_slot_ids: std.ArrayListUnmanaged(usize) = .empty;
        defer uniq_slot_ids.deinit(alloc);
        var uniq_specs: std.ArrayListUnmanaged(ext.Tensor) = .empty;
        defer uniq_specs.deinit(alloc);

        errdefer {
            tls_session = self.prev_sess;
            for (out_ptrs) |p| {
                if (isQsArray(p.*)) p.* = .{ .ctx = null };
            }
            self.cleanup();
        }

        const UniqKey = struct {
            mtl_buf: ?*anyopaque,
            byte_offset: usize,
            dtype: ext.DType,
            ndim: u8,
            shape: [ext.types.MAX_DIMS]i32,
            strides: [ext.types.MAX_DIMS]i64,
        };
        var uniq_keys: std.ArrayListUnmanaged(UniqKey) = .empty;
        defer uniq_keys.deinit(alloc);

        for (out_ptrs, 0..) |p, pi| {
            if (!isQsArray(p.*)) continue;
            const s_idx = decodeIdx(p.ctx.?);
            const slot_ent = self.sess.getSlot(p.*) orelse return error.InvalidShape;
            const t_raw = slot_ent.tensor;
            var sh_k: [ext.types.MAX_DIMS]i32 = @splat(0);
            var st_k: [ext.types.MAX_DIMS]i64 = @splat(0);
            for (0..t_raw.ndim) |d| {
                sh_k[d] = t_raw.shape[d];
                st_k[d] = t_raw.strides[d];
            }
            const uk: UniqKey = .{
                .mtl_buf = t_raw.mtl_buf,
                .byte_offset = t_raw.byte_offset,
                .dtype = t_raw.dtype,
                .ndim = t_raw.ndim,
                .shape = sh_k,
                .strides = st_k,
            };
            var found: i32 = -1;
            for (uniq_slot_ids.items, 0..) |uid, ui| {
                if (uid == s_idx or std.meta.eql(uniq_keys.items[ui], uk)) {
                    found = @intCast(ui);
                    break;
                }
            }
            if (found >= 0) {
                ptr_to_uniq[pi] = found;
            } else {
                const t = if (t_raw.isRowContiguous())
                    t_raw
                else
                    try ensureContiguousTensor(&self.sess, t_raw);
                const ui: i32 = @intCast(uniq_slot_ids.items.len);
                try uniq_slot_ids.append(alloc, s_idx);
                try uniq_keys.append(alloc, uk);
                try uniq_specs.append(alloc, t);
                ptr_to_uniq[pi] = ui;
            }
        }

        // Exit session now so MLX materialization & shared output pool calls go to real libmlxc!
        tls_session = self.prev_sess;

        const use_conc = !serialReplayEnabled();
        const sched = try scheduleConcurrentGraph(
            self.replay,
            self.sess.arena_allocs.items,
            self.cap_arena.buf.raw,
            0,
            use_conc,
        );
        defer alloc.free(sched.cmd_waves);

        // 2. Promote large unaliased `cap_arena` outputs (>= 64 KiB) directly into `g_shared_out_pool`
        //    so GPU writes straight into resident MLX buffers (zero CPU memcpy on `B=64` Hard TUI!).
        const out_specs = uniq_specs.items;
        const out_pool_arrs = try alloc.alloc(raw_mlx.mlx_array, out_specs.len);
        defer alloc.free(out_pool_arrs);
        @memset(out_pool_arrs, .{ .ctx = null });

        var patch_buf: [MAX_PATCH_TENSORS]ext.Tensor = undefined;
        var n_pooled: usize = 0;

        if (self.replay.cmdCount() >= 200 and out_specs.len > 0 and self.sess.arena_allocs.items.len > 0) {
            const allocs = self.sess.arena_allocs.items;
            const cap_raw = self.cap_arena.buf.raw;
            const alloc_patch = try alloc.alloc(u16, allocs.len);
            defer alloc.free(alloc_patch);
            @memset(alloc_patch, 0);

            const out_ref_cnt = try alloc.alloc(u16, allocs.len);
            defer alloc.free(out_ref_cnt);
            @memset(out_ref_cnt, 0);
            for (out_specs) |os| {
                if (os.mtl_buf == cap_raw and os.patch_id == null) {
                    if (findArenaAlloc(allocs, os.byte_offset)) |ai| out_ref_cnt[ai] +|= 1;
                }
            }

            // Collect set of live input MTLBuffers referenced by this graph so we never alias an input!
            var live_in_bufs: std.AutoHashMapUnmanaged(usize, void) = .empty;
            defer live_in_bufs.deinit(alloc);
            for (self.replay.bindings.items) |b| {
                if (b.kind == .buffer) {
                    if (b.mtl_buf) |mb| {
                        if (mb != cap_raw and mb != self.const_arena.buf.raw) {
                            live_in_bufs.put(alloc, @intFromPtr(mb), {}) catch {};
                        }
                    }
                }
            }

            const ShapeKey = struct { dtype: ext.DType, ndim: u8, shape: [ext.types.MAX_DIMS]i32 };
            var shape_ord: std.AutoHashMapUnmanaged(ShapeKey, u16) = .empty;
            defer shape_ord.deinit(alloc);

            var new_residency = false;
            const pref_slot: usize = g_direct_ring_idx;
            g_direct_ring_idx = @intCast((pref_slot + 1) % OUT_POOL_RING_LEN);

            _ = std.c.pthread_mutex_lock(&g_shared_out_pool_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_shared_out_pool_mu);

            for (out_specs, 0..) |*os, oi| {
                if (n_pooled >= MAX_PATCH_TENSORS) break;
                if (os.mtl_buf != cap_raw or os.patch_id != null) continue;
                if (!os.isRowContiguous() or os.host_ptr == null) continue;
                const nb = os.nbytes();
                if (nb < 16 * 1024) continue;
                const ai = findArenaAlloc(allocs, os.byte_offset) orelse continue;
                if (out_ref_cnt[ai] != 1) continue;
                if (os.byte_offset != allocs[ai].old_off) continue;
                const expected_sz = ext.types.alignUp(@max(nb, 16), qs.arena.ARENA_ALIGN);
                if (expected_sz != allocs[ai].size) continue;

                var shape_norm: [ext.types.MAX_DIMS]i32 = @splat(0);
                for (0..os.ndim) |d| shape_norm[d] = os.shape[d];
                const sk: ShapeKey = .{ .dtype = os.dtype, .ndim = os.ndim, .shape = shape_norm };
                const ord_ent = shape_ord.getOrPut(alloc, sk) catch break;
                const ord: u16 = if (ord_ent.found_existing) blk_o: {
                    ord_ent.value_ptr.* += 1;
                    break :blk_o ord_ent.value_ptr.*;
                } else blk_o0: {
                    ord_ent.value_ptr.* = 0;
                    break :blk_o0 0;
                };
                const pkey: OutPoolKey = .{
                    .domain = self.domain,
                    .ordinal = ord,
                    .dtype = os.dtype,
                    .ndim = os.ndim,
                    .shape = shape_norm,
                };
                const shared_slot: SharedOutPoolSlot = if (g_shared_out_pool.get(pkey)) |hit| hit else blk_new: {
                    var shape_c: [ext.types.MAX_DIMS]c_int = @splat(0);
                    for (0..os.ndim) |d| shape_c[d] = @intCast(os.shape[d]);
                    const dt_mlx = fromQsDType(os.dtype);
                    var ns: SharedOutPoolSlot = .{
                        .arrs = @splat(.{ .ctx = null }),
                        .tensors = @splat(.{}),
                        .ptrs = @splat(0),
                    };
                    var ok_e = true;
                    for (0..OUT_POOL_RING_LEN) |si| {
                        const arr = raw_mlx.mlx_array_new_data(os.host_ptr, &shape_c, @intCast(os.ndim), dt_mlx);
                        if (arr.ctx == null) {
                            ok_e = false;
                            break;
                        }
                        ns.arrs[si] = arr;
                        const view = pinPersistentArrayInner(arr, false) orelse {
                            ok_e = false;
                            break;
                        };
                        const data_ptr = mlxDataPtr(arr, dt_mlx) orelse {
                            ok_e = false;
                            break;
                        };
                        var t = os.*;
                        t.mtl_buf = view.mtl_buf;
                        t.byte_offset = view.byte_offset;
                        t.host_ptr = @ptrCast(@constCast(data_ptr));
                        t.inline_ptr = null;
                        t.patch_id = null;
                        t.patch_rel_offset = 0;
                        if (raw_mlx.mlx_array_size(arr) != os.elemCount()) {
                            ok_e = false;
                            break;
                        }
                        ns.tensors[si] = t;
                        ns.ptrs[si] = @intFromPtr(data_ptr);
                    }
                    if (!ok_e) {
                        for (0..OUT_POOL_RING_LEN) |si| {
                            if (ns.arrs[si].ctx != null) {
                                unpinPersistentArray(ns.arrs[si]);
                                _ = raw_mlx.mlx_array_free(ns.arrs[si]);
                            }
                        }
                        continue;
                    }
                    g_shared_out_pool.put(alloc, pkey, ns) catch {
                        for (0..OUT_POOL_RING_LEN) |si| {
                            unpinPersistentArray(ns.arrs[si]);
                            _ = raw_mlx.mlx_array_free(ns.arrs[si]);
                        }
                        continue;
                    };
                    new_residency = true;
                    break :blk_new ns;
                };

                // Pick ring slot guaranteed disjoint from all live input buffers!
                var chosen_slot: ?usize = null;
                for (0..OUT_POOL_RING_LEN) |attempt| {
                    const cand = (pref_slot + attempt) % OUT_POOL_RING_LEN;
                    const mb_u = @intFromPtr(shared_slot.tensors[cand].mtl_buf.?);
                    if (!live_in_bufs.contains(mb_u)) {
                        chosen_slot = cand;
                        break;
                    }
                }
                const slot = chosen_slot orelse continue;
                const pid: u16 = @intCast(n_pooled);
                patch_buf[pid] = shared_slot.tensors[slot];
                out_pool_arrs[oi] = shared_slot.arrs[slot];
                alloc_patch[ai] = pid + 1;
                os.mtl_buf = null;
                n_pooled += 1;
            }
            if (new_residency) self.ctx.commitResidency();
            if (n_pooled > 0) {
                for (self.replay.bindings.items) |*b| {
                    if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                        const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return error.InvalidShape;
                        const tagged_pid = alloc_patch[ai];
                        if (tagged_pid != 0) {
                            b.kind = .patch_tensor;
                            b.mtl_buf = null;
                            b.patch_id = tagged_pid - 1;
                            b.offset_or_len = b.offset_or_len - allocs[ai].old_off;
                        }
                    }
                }
            }
        }

        // 2.5. Wave-aware liveness compaction: pack ALL remaining `cap_arena` scratch bindings onto
        //      compact resident SLC-hot `locked_arena` (~5-45 MiB instead of 3.5 GiB cold `cap_arena`!).
        var compacted_hw: usize = 0;
        if (self.sess.arena_allocs.items.len > 0) {
            compacted_hw = try compactGraphArena(
                self.replay,
                out_specs,
                self.sess.arena_allocs.items,
                sched.cmd_waves,
                self.cap_arena.buf.raw,
                self.locked_arena,
            );
        }
        const t_sched = if (do_t) monoNs() else 0;

        // 3. Execute ALL 40 layers in ONE concurrent Metal command buffer!
        var cb = try self.ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var enc = if (use_conc) try cb.beginComputeConcurrent() else try cb.beginCompute();
        var enc_ended = false;
        errdefer if (!enc_ended) enc.end();
        try self.replay.replay(&enc, patch_buf[0..n_pooled]);
        enc.end();
        enc_ended = true;
        const t_enc = if (do_t) monoNs() else 0;
        const timing = try cb.commitAndWait();
        const t_wait = if (do_t) monoNs() else 0;

        if (profileEnabled() and self.replay.cmdCount() >= 200 and g_dir_profiled.fetchAdd(1, .monotonic) < 2) {
            profileDirectCmds(self.ctx, self.replay, &self.sess, patch_buf[0..n_pooled]);
        }

        // 4. Materialize each unique output slot ONCE (zero-copy handle clone if pooled!).
        const mat_arrs = try alloc.alloc(raw_mlx.mlx_array, out_specs.len);
        defer alloc.free(mat_arrs);
        @memset(mat_arrs, .{ .ctx = null });
        var mat_claimed = try alloc.alloc(bool, out_specs.len);
        defer alloc.free(mat_claimed);
        @memset(mat_claimed, false);
        errdefer for (mat_arrs, 0..) |a, mi| {
            if (!mat_claimed[mi] and a.ctx != null) _ = raw_mlx.mlx_array_free(a);
        };

        var unpooled_n: u64 = 0;
        var unpooled_b: u64 = 0;
        for (out_specs, 0..) |spec, oi| {
            if (out_pool_arrs[oi].ctx != null) {
                var cloned = raw_mlx.mlx_array_new();
                if (raw_mlx.mlx_array_set(&cloned, out_pool_arrs[oi]) != 0) {
                    _ = raw_mlx.mlx_array_free(cloned);
                    return error.OutOfMemory;
                }
                mat_arrs[oi] = cloned;
            } else {
                unpooled_n += 1;
                unpooled_b += spec.nbytes();
                mat_arrs[oi] = try materializeToMlx(spec);
            }
        }

        // Write materialized arrays back into caller's `*Array` pointers (dedup clones safely!).
        for (out_ptrs, 0..) |p, pi| {
            const ui_i = ptr_to_uniq[pi];
            if (ui_i < 0) continue;
            const ui: usize = @intCast(ui_i);
            if (!mat_claimed[ui]) {
                p.* = mat_arrs[ui];
                mat_claimed[ui] = true;
            } else {
                var cloned = raw_mlx.mlx_array_new();
                if (raw_mlx.mlx_array_set(&cloned, mat_arrs[ui]) != 0) {
                    _ = raw_mlx.mlx_array_free(cloned);
                    return error.OutOfMemory;
                }
                p.* = cloned;
            }
        }

        if (do_t) {
            const t_end = monoNs();
            _ = g_dir_sync_ns.fetchAdd(self.t_sync_ns - self.t0_ns, .monotonic);
            _ = g_dir_bld_ns.fetchAdd(t_bld - self.t_sync_ns, .monotonic);
            _ = g_dir_sched_ns.fetchAdd(t_sched - t_bld, .monotonic);
            _ = g_dir_enc_ns.fetchAdd(t_enc - t_sched, .monotonic);
            _ = g_dir_wait_ns.fetchAdd(t_wait - t_enc, .monotonic);
            _ = g_dir_gpu_hw_us.fetchAdd(@intFromFloat(@max(timing.elapsedMs(), 0.0) * 1000.0), .monotonic);
            _ = g_dir_mat_ns.fetchAdd(t_end - t_wait, .monotonic);
            _ = g_dir_unpooled_bytes.fetchAdd(unpooled_b, .monotonic);
            _ = g_dir_unpooled_cnt.fetchAdd(unpooled_n, .monotonic);
            _ = g_dir_eval_ns.fetchAdd(self.sess.prof_eval_ns, .monotonic);
            _ = g_dir_eval_cnt.fetchAdd(self.sess.prof_eval_cnt, .monotonic);
            _ = g_dir_eph_cnt.fetchAdd(self.ephemeral.items.len, .monotonic);
            const cnt = g_dir_calls.fetchAdd(1, .monotonic) + 1;
            if (cnt % 10 == 0) {
                const s_ms = @as(f64, @floatFromInt(g_dir_sync_ns.swap(0, .monotonic))) / 1e6;
                const b_ms = @as(f64, @floatFromInt(g_dir_bld_ns.swap(0, .monotonic))) / 1e6;
                const sc_ms = @as(f64, @floatFromInt(g_dir_sched_ns.swap(0, .monotonic))) / 1e6;
                const e_ms = @as(f64, @floatFromInt(g_dir_enc_ns.swap(0, .monotonic))) / 1e6;
                const w_ms = @as(f64, @floatFromInt(g_dir_wait_ns.swap(0, .monotonic))) / 1e6;
                const hw_ms = @as(f64, @floatFromInt(g_dir_gpu_hw_us.swap(0, .monotonic))) / 1e3;
                const m_ms = @as(f64, @floatFromInt(g_dir_mat_ns.swap(0, .monotonic))) / 1e6;
                const up_mb = @as(f64, @floatFromInt(g_dir_unpooled_bytes.swap(0, .monotonic))) / (1024.0 * 1024.0);
                const up_n = g_dir_unpooled_cnt.swap(0, .monotonic);
                const sp_h = g_dir_splice_hits.swap(0, .monotonic);
                const sp_m = g_dir_splice_misses.swap(0, .monotonic);
                const ev_ms = @as(f64, @floatFromInt(g_dir_eval_ns.swap(0, .monotonic))) / 1e6;
                const ev_n = g_dir_eval_cnt.swap(0, .monotonic);
                const eph_n = g_dir_eph_cnt.swap(0, .monotonic);
                const arena_mb = @as(f64, @floatFromInt(compacted_hw)) / (1024.0 * 1024.0);
                raw_kit.log.info(
                    "[qs-direct-break] per-round (cmds={d}, waves={d}, pooled={d}, arena={d:.1}MiB, splice={d}/{d}, eph={d}): sync={d:.2}ms bld={d:.2}ms (eval={d:.2}ms/{d}) sched={d:.2}ms enc={d:.2}ms wait={d:.2}ms (gpu_hw={d:.2}ms) mat={d:.2}ms ({d}t/{d:.1}MiB) tot={d:.2}ms\n",
                    .{ self.replay.cmdCount(), sched.n_waves, n_pooled, arena_mb, sp_h, sp_h + sp_m, eph_n / 10, s_ms / 10.0, b_ms / 10.0, ev_ms / 10.0, ev_n / 10, sc_ms / 10.0, e_ms / 10.0, w_ms / 10.0, hw_ms / 10.0, m_ms / 10.0, up_n / 10, up_mb / 10.0, (s_ms + b_ms + sc_ms + e_ms + w_ms + m_ms) / 10.0 },
                );
            }
        }
        self.cleanup();
    }
};

/// Captures `build_fn` into a `QsGraph` (compiling PSOs + executing step 1 in 1 CB + recording ReplayGraph).
pub fn compileGraph(
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const raw_mlx.mlx_array) anyerror![]raw_mlx.mlx_array,
    sample_inputs: []const raw_mlx.mlx_array,
    stream: raw_mlx.mlx_stream,
    domain: ArenaDomain,
) !*QsGraph {
    if (sample_inputs.len > 256) return error.TooManyInputs;
    _ = raw_mlx.mlx_synchronize(stream);
    const ctx = try getContext();
    const alloc = std.heap.c_allocator;

    const tc0 = if (logEnabled()) monoNs() else 0;
    const locked = try lockDomainArena(ctx, domain);
    defer _ = std.c.pthread_mutex_unlock(locked.mu);
    try locked.arena.reset();

    // Reuse one persistent capture scratch arena per domain (sized lazily by input count) so
    // capturing ~150 segment/graph shapes NEVER allocates+frees 4 GiB MTLBuffers per capture!
    const cap_bytes: usize = if (domain == .df2)
        256 * 1024 * 1024
    else if (sample_inputs.len < 40)
        64 * 1024 * 1024
    else if (sample_inputs.len < 150)
        256 * 1024 * 1024
    else
        3584 * 1024 * 1024;
    const cap_arena = try getReusableCapArena(ctx, domain, cap_bytes);
    const tc1 = if (logEnabled()) monoNs() else 0;

    const const_bytes: usize = if (sample_inputs.len < 40) 512 * 1024 else 4 * 1024 * 1024;
    const g = try alloc.create(QsGraph);
    errdefer alloc.destroy(g);
    g.* = .{
        .domain = domain,
        .const_arena = try ctx.createArena(const_bytes),
        .replay = ext.ReplayGraph.init(alloc),
        .in_count = sample_inputs.len,
        .in_specs = &.{},
        .out_specs = &.{},
        .arena_hw = 0,
    };
    errdefer {
        if (g.out_pool.len > 0) alloc.free(g.out_pool);
        if (g.out_pool_map.len > 0) alloc.free(g.out_pool_map);
        if (g.in_specs.len > 0) alloc.free(g.in_specs);
        if (g.out_specs.len > 0) alloc.free(g.out_specs);
        g.replay.deinit();
        for (g.owned_const_bufs.items) |*b| b.deinit();
        g.owned_const_bufs.deinit(alloc);
        g.const_arena.deinit();
    }

    var ephemeral: std.ArrayListUnmanaged(*anyopaque) = .empty;
    var cap_contig: std.ArrayListUnmanaged(raw_mlx.mlx_array) = .empty;
    defer {
        for (ephemeral.items) |raw_b| ext.Buffer.releaseRaw(ctx.dev.vt, raw_b);
        ephemeral.deinit(alloc);
        for (cap_contig.items) |ca| _ = raw_mlx.mlx_array_free(ca);
        cap_contig.deinit(alloc);
    }

    var cb = try ctx.beginCommandBuffer(true);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    var enc_ended = false;
    errdefer if (!enc_ended) enc.end();
    enc.attachRecorder(&g.replay);

    var sess: Session = .{
        .ctx = ctx,
        .arena = cap_arena,
        .const_arena = &g.const_arena,
        .owned_const_bufs = &g.owned_const_bufs,
        .enc = &enc,
        .stream = stream,
    };
    defer sess.deinit();

    const in_specs = try alloc.alloc(ext.Tensor, sample_inputs.len);
    g.in_specs = in_specs;
    const tagged_ins = try alloc.alloc(raw_mlx.mlx_array, sample_inputs.len);
    defer alloc.free(tagged_ins);
    for (sample_inputs, 0..) |in_a, i| {
        var t = try wrapExternalMlxArray(ctx, in_a, &ephemeral);
        if (QsGraph.hasZeroStrideBroadcast(t)) {
            // Never bake a 0-stride broadcast (e.g. `mlx_zeros` initial SSM state) into `ReplayGraph`:
            // materialize canonical row-contiguous dense layout so replay with live states matches!
            var contig_a = raw_mlx.mlx_array_new();
            if (raw_mlx.mlx_contiguous(&contig_a, in_a, false, stream) != 0) {
                _ = raw_mlx.mlx_array_free(contig_a);
                return error.InvalidShape;
            }
            if (raw_mlx.mlx_array_eval(contig_a) != 0) {
                _ = raw_mlx.mlx_array_free(contig_a);
                return error.InvalidShape;
            }
            cap_contig.append(alloc, contig_a) catch {
                _ = raw_mlx.mlx_array_free(contig_a);
                return error.OutOfMemory;
            };
            t = try wrapExternalMlxArray(ctx, contig_a, &ephemeral);
        }
        in_specs[i] = t;
        t.patch_id = @intCast(i);
        t.patch_rel_offset = 0;
        tagged_ins[i] = try sess.allocSlot(t);
    }

    const pso_before = ctx.pipelines.count();
    const prev_sess = tls_session;
    tls_session = &sess;
    const raw_outs = build_fn(ctx_ptr, tagged_ins) catch |err| {
        tls_session = prev_sess;
        return err;
    };
    tls_session = prev_sess;
    defer {
        for (raw_outs) |oa| {
            if (!isQsArray(oa) and oa.ctx != null) _ = raw_mlx.mlx_array_free(oa);
        }
        alloc.free(raw_outs);
    }

    // Ensure every captured output is row-contiguous before ending the command buffer so
    // `materializeToMlx` always copies valid row-major memory on every replay!
    const out_specs = try alloc.alloc(ext.Tensor, raw_outs.len);
    errdefer alloc.free(out_specs);
    for (raw_outs, 0..) |oa, i| {
        const t = try resolveTensor(&sess, oa);
        out_specs[i] = if (t.isRowContiguous()) t else try ensureContiguousTensor(&sess, t);
    }

    enc.end();
    enc_ended = true;
    const tc2 = if (logEnabled()) monoNs() else 0;
    const timing = try cb.commitAndWait();
    const tc3 = if (logEnabled()) monoNs() else 0;

    g.out_specs = out_specs;
    const raw_hw = cap_arena.used();

    // Verify parity BEFORE remapping & freeing `cap_arena` so step 1 outputs are compared directly!
    if (verifyParityEnabled()) {
        if (g.cmdCount() == 66) {
            for (sess.trace.items) |rec| {
                const t = rec.out_t;
                const hp = t.host_ptr orelse continue;
                const n = t.elemCount();
                var nans: usize = 0;
                var infs: usize = 0;
                var max_abs: f64 = 0.0;
                var first_v: f64 = 0.0;
                switch (t.dtype) {
                    .bfloat16 => {
                        const p: [*]const u16 = @ptrCast(@alignCast(hp));
                        if (n > 0) first_v = ext.bf16ToF32(p[0]);
                        for (0..n) |k| {
                            const f: f64 = ext.bf16ToF32(p[k]);
                            if (std.math.isNan(f)) {
                                nans += 1;
                            } else if (std.math.isInf(f)) {
                                infs += 1;
                            } else {
                                max_abs = @max(max_abs, @abs(f));
                            }
                        }
                    },
                    .float32 => {
                        const p: [*]const f32 = @ptrCast(@alignCast(hp));
                        if (n > 0) first_v = p[0];
                        for (0..n) |k| {
                            const f: f64 = p[k];
                            if (std.math.isNan(f)) {
                                nans += 1;
                            } else if (std.math.isInf(f)) {
                                infs += 1;
                            } else {
                                max_abs = @max(max_abs, @abs(f));
                            }
                        }
                    },
                    else => {},
                }
                if (nans > 0 or infs > 0) {
                    raw_kit.log.info(
                        "[qs-trace] cmd={d:2} {s} dt={s} sh={any} g={any} tg={any} nans={d} infs={d} max={d:.4} v0={d:.4}\n",
                        .{ rec.cmd_idx, rec.name[0..rec.name_len], @tagName(t.dtype), t.shape[0..t.ndim], rec.grid, rec.tg, nans, infs, max_abs, first_v },
                    );
                }
            }
        }
        verifyGraphParity(CtxType, ctx_ptr, build_fn, g, sample_inputs, stream, domain);
    }

    // Schedule BFS concurrent waves + exact RAW/WAW/WAR barriers BEFORE `promotePooledOutputs`
    // and `compactGraphArena`, so concurrent dispatches overlap on the 80-core GPU with zero
    // data races and zero arena aliasing across same-wave intermediates!
    const use_conc = !serialReplayEnabled();
    const sched = try scheduleConcurrentGraph(&g.replay, sess.arena_allocs.items, cap_arena.buf.raw, g.in_count, use_conc);
    defer alloc.free(sched.cmd_waves);
    g.use_concurrent = use_conc;
    g.n_waves = sched.n_waves;

    // Promote large unaliased `cap_arena` outputs (>= 16 KiB) of 1-Graph 40L (`cmds >= 200`) into
    // a shared 2-slot ping-pong resident MLX output pool BEFORE `compactGraphArena`.
    try promotePooledOutputs(ctx, g, &g.replay, out_specs, sess.arena_allocs.items, cap_arena.buf.raw);
    const tc4 = if (logEnabled()) monoNs() else 0;

    // Compact dead intermediate allocations via exact wave-level liveness intervals and remap
    // every binding + out_spec from temporary `cap_arena` onto permanent `locked.arena`!
    g.arena_hw = try compactGraphArena(&g.replay, out_specs, sess.arena_allocs.items, sched.cmd_waves, cap_arena.buf.raw, locked.arena);
    const tc5 = if (logEnabled()) monoNs() else 0;

    // Pin all static buffers referenced by this ReplayGraph (arena, const_arena, model weights)
    // into the Metal queue's permanent MTLResidencySet once so replay incurs zero IOGPU re-pinning!
    ctx.makeBufferResident(locked.arena.buf.raw);
    ctx.makeBufferResident(g.const_arena.buf.raw);
    for (g.owned_const_bufs.items) |ob| ctx.makeBufferResident(ob.raw);
    for (g.replay.bindings.items) |b| {
        if (b.kind == .buffer) {
            if (b.mtl_buf) |mb| ctx.makeBufferResident(mb);
        }
    }
    ctx.commitResidency();
    const tc6 = if (logEnabled()) monoNs() else 0;

    if (logEnabled()) {
        const pso_after = ctx.pipelines.count();
        raw_kit.log.info(
            "[quicksilver] captured graph ({s}): cmds={d} (waves={d}), inputs={d}, outputs={d} (pooled={d}), arena_hw={d} KiB (raw={d} KiB), gpu={d:.3} ms [cap={d:.1} bld={d:.1} (ck={d} meta={d:.1} resv={d:.1} eval={d:.1}/{d} disp={d:.1} pso+{d}) wait={d:.1} pool={d:.1} cmp={d:.1} res={d:.1} ms]\n",
            .{
                @tagName(domain),
                g.cmdCount(),
                g.n_waves,
                g.in_count,
                g.out_specs.len,
                g.out_pool.len,
                g.arenaHighWater() / 1024,
                raw_hw / 1024,
                timing.elapsedMs(),
                @as(f64, @floatFromInt(tc1 - tc0)) / 1e6,
                @as(f64, @floatFromInt(tc2 - tc1)) / 1e6,
                sess.prof_ck_cnt,
                @as(f64, @floatFromInt(sess.prof_meta_ns)) / 1e6,
                @as(f64, @floatFromInt(sess.prof_resv_ns)) / 1e6,
                @as(f64, @floatFromInt(sess.prof_eval_ns)) / 1e6,
                sess.prof_eval_cnt,
                @as(f64, @floatFromInt(sess.prof_disp_ns)) / 1e6,
                pso_after -| pso_before,
                @as(f64, @floatFromInt(tc3 - tc2)) / 1e6,
                @as(f64, @floatFromInt(tc4 - tc3)) / 1e6,
                @as(f64, @floatFromInt(tc5 - tc4)) / 1e6,
                @as(f64, @floatFromInt(tc6 - tc5)) / 1e6,
            },
        );
    }
    if (profileEnabled()) {
        const nc = g.cmdCount();
        const do_prof = (nc == 66 and !g_qs_profile_done_66.swap(true, .monotonic)) or
            (nc == 69 and !g_qs_profile_done_69.swap(true, .monotonic)) or
            (nc == 83 and !g_qs_profile_done_83.swap(true, .monotonic)) or
            ((nc == 89 or nc == 90) and !g_qs_profile_done_89.swap(true, .monotonic)) or
            (nc == 16 and !g_qs_profile_done_16.swap(true, .monotonic));
        if (do_prof) {
            profileGraphCmds(ctx, g, &sess);
        }
    }
    return g;
}

fn promotePooledOutputs(
    ctx: *qs.Context,
    g: *QsGraph,
    replay: *ext.ReplayGraph,
    out_specs: []ext.Tensor,
    allocs: []const ArenaAlloc,
    cap_raw: *anyopaque,
) ext.Error!void {
    const a_mem = std.heap.c_allocator;
    const out_map = a_mem.alloc(i16, out_specs.len) catch return ext.Error.OutOfMemory;
    @memset(out_map, -1);
    g.out_pool_map = out_map;
    // Only pool 1-Graph 40L (`cmds >= 200`): `11-seg` segments copy < 0.3 MiB (`0.05 ms`) and
    // pooling ~150 segment shapes would bloat `MTLResidencySet` for zero benefit!
    if (replay.cmdCount() < 200 or out_specs.len == 0 or allocs.len == 0) return;

    // Map `alloc_idx -> patch_id` (0 means not promoted; otherwise `patch_id + 1`).
    const alloc_patch = a_mem.alloc(u16, allocs.len) catch return ext.Error.OutOfMemory;
    defer a_mem.free(alloc_patch);
    @memset(alloc_patch, 0);

    // Count how many out_specs reference each `cap_raw` allocation; skip any aliased allocation.
    const out_ref_cnt = a_mem.alloc(u16, allocs.len) catch return ext.Error.OutOfMemory;
    defer a_mem.free(out_ref_cnt);
    @memset(out_ref_cnt, 0);
    for (out_specs) |os| {
        if (os.mtl_buf == cap_raw and os.patch_id == null) {
            if (findArenaAlloc(allocs, os.byte_offset)) |ai| {
                out_ref_cnt[ai] +|= 1;
            }
        }
    }

    // Track per-shape ordinal within this graph so `ns=1, 2, 3...` share ONE resident 2-slot ring!
    const ShapeKey = struct {
        dtype: ext.DType,
        ndim: u8,
        shape: [ext.types.MAX_DIMS]i32,
    };
    var shape_ord: std.AutoHashMapUnmanaged(ShapeKey, u16) = .empty;
    defer shape_ord.deinit(a_mem);

    var pool_list: std.ArrayListUnmanaged(OutPoolEntry) = .empty;
    errdefer pool_list.deinit(a_mem);

    _ = std.c.pthread_mutex_lock(&g_shared_out_pool_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_shared_out_pool_mu);

    for (out_specs, 0..) |*os, oi| {
        if (g.in_count + pool_list.items.len >= MAX_PATCH_TENSORS) break;
        if (os.mtl_buf != cap_raw or os.patch_id != null) continue;
        if (!os.isRowContiguous() or os.host_ptr == null) continue;
        const nb = os.nbytes();
        if (nb < OUT_POOL_MIN_BYTES) continue;
        const ai = findArenaAlloc(allocs, os.byte_offset) orelse continue;
        if (out_ref_cnt[ai] != 1) continue;
        if (os.byte_offset != allocs[ai].old_off) continue;
        const expected_sz = ext.types.alignUp(@max(nb, 16), qs.arena.ARENA_ALIGN);
        if (expected_sz != allocs[ai].size) continue;

        var shape_norm: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..os.ndim) |d| shape_norm[d] = os.shape[d];
        const sk: ShapeKey = .{ .dtype = os.dtype, .ndim = os.ndim, .shape = shape_norm };
        const ord_ent = shape_ord.getOrPut(a_mem, sk) catch return ext.Error.OutOfMemory;
        const ord: u16 = if (ord_ent.found_existing) blk_o: {
            ord_ent.value_ptr.* += 1;
            break :blk_o ord_ent.value_ptr.*;
        } else blk_o0: {
            ord_ent.value_ptr.* = 0;
            break :blk_o0 0;
        };

        const pkey: OutPoolKey = .{
            .domain = g.domain,
            .ordinal = ord,
            .dtype = os.dtype,
            .ndim = os.ndim,
            .shape = shape_norm,
        };
        const pid: u16 = @intCast(g.in_count + pool_list.items.len);

        const shared_slot: SharedOutPoolSlot = if (g_shared_out_pool.get(pkey)) |hit| hit else blk_new: {
            var shape_c: [ext.types.MAX_DIMS]c_int = @splat(0);
            for (0..os.ndim) |d| shape_c[d] = @intCast(os.shape[d]);
            const dt_mlx = fromQsDType(os.dtype);
            var ns: SharedOutPoolSlot = .{
                .arrs = @splat(.{ .ctx = null }),
                .tensors = @splat(.{}),
                .ptrs = @splat(0),
            };
            var ok_entry = true;
            for (0..OUT_POOL_RING_LEN) |si| {
                const arr = raw_mlx.mlx_array_new_data(os.host_ptr, &shape_c, @intCast(os.ndim), dt_mlx);
                if (arr.ctx == null) {
                    ok_entry = false;
                    break;
                }
                ns.arrs[si] = arr;
                const view = pinPersistentArrayInner(arr, false) orelse {
                    ok_entry = false;
                    break;
                };
                const data_ptr = mlxDataPtr(arr, dt_mlx) orelse {
                    ok_entry = false;
                    break;
                };
                var t = os.*;
                t.mtl_buf = view.mtl_buf;
                t.byte_offset = view.byte_offset;
                t.host_ptr = @ptrCast(@constCast(data_ptr));
                t.inline_ptr = null;
                t.patch_id = null;
                t.patch_rel_offset = 0;
                if (raw_mlx.mlx_array_size(arr) != os.elemCount()) {
                    ok_entry = false;
                    break;
                }
                ns.tensors[si] = t;
                ns.ptrs[si] = @intFromPtr(data_ptr);
            }
            if (!ok_entry) {
                for (0..OUT_POOL_RING_LEN) |si| {
                    if (ns.arrs[si].ctx != null) {
                        unpinPersistentArray(ns.arrs[si]);
                        _ = raw_mlx.mlx_array_free(ns.arrs[si]);
                    }
                }
                continue;
            }
            g_shared_out_pool.put(a_mem, pkey, ns) catch {
                for (0..OUT_POOL_RING_LEN) |si| {
                    unpinPersistentArray(ns.arrs[si]);
                    _ = raw_mlx.mlx_array_free(ns.arrs[si]);
                }
                continue;
            };
            break :blk_new ns;
        };

        const entry: OutPoolEntry = .{
            .out_idx = oi,
            .patch_id = pid,
            .arrs = shared_slot.arrs,
            .tensors = shared_slot.tensors,
            .ptrs = shared_slot.ptrs,
        };
        const pool_idx = pool_list.items.len;
        pool_list.append(a_mem, entry) catch return ext.Error.OutOfMemory;
        alloc_patch[ai] = pid + 1;
        out_map[oi] = @intCast(pool_idx);
        os.mtl_buf = null;
        os.host_ptr = null;
        os.patch_id = pid;
        os.patch_rel_offset = 0;
    }

    if (pool_list.items.len == 0) {
        pool_list.deinit(a_mem);
        return;
    }

    // Rewrite every ReplayGraph binding targeting a promoted `cap_raw` allocation to `.patch_tensor`.
    for (replay.bindings.items) |*b| {
        if (b.kind == .buffer and b.mtl_buf == cap_raw) {
            const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return ext.Error.InvalidShape;
            const tagged_pid = alloc_patch[ai];
            if (tagged_pid != 0) {
                b.kind = .patch_tensor;
                b.mtl_buf = null;
                b.patch_id = tagged_pid - 1;
                b.offset_or_len = b.offset_or_len - allocs[ai].old_off;
            }
        }
    }

    g.out_pool = pool_list.toOwnedSlice(a_mem) catch return ext.Error.OutOfMemory;
    _ = ctx;
}

const ScheduleResult = struct {
    cmd_waves: []u32,
    n_waves: u32,
};

/// Optimal BFS level-order concurrent scheduler with exact RAW/WAW/WAR dependency barriers.
/// - `cap_arena` allocations and dynamic `.patch_tensor` inputs use recorded read (`!b.is_write`)
///   vs write (`b.is_write`) edges derived from `ext.custom_kernel.effectiveWriteInMask` / op binding
///   read-write contracts (preserving in-place mutations like `gdnVerifyTreeBatchLazyCommitInplace`,
///   trunk/df2 pool imports, and `df2_kv` ring writes with exact RAW/WAW/WAR barriers).
/// - Static model weights / `const_arena` / `inline_bytes` are immutable read-only (zero barriers!).
/// Returns `cmd_waves[ci]` (strictly ordered barrier wave per command) for hazard-free arena compaction.
fn scheduleConcurrentGraph(
    replay: *ext.ReplayGraph,
    allocs: []const ArenaAlloc,
    cap_raw: *anyopaque,
    in_count: usize,
    enable_concurrent: bool,
) ext.Error!ScheduleResult {
    const a_mem = std.heap.c_allocator;
    const n_cmds = replay.cmds.items.len;
    const cmd_waves = a_mem.alloc(u32, n_cmds) catch return ext.Error.OutOfMemory;
    errdefer a_mem.free(cmd_waves);
    if (n_cmds == 0) return .{ .cmd_waves = cmd_waves, .n_waves = 0 };

    if (!enable_concurrent) {
        for (0..n_cmds) |ci| cmd_waves[ci] = @intCast(ci);
        return .{ .cmd_waves = cmd_waves, .n_waves = @intCast(n_cmds) };
    }

    const n_res = allocs.len + in_count;
    const last_write_lvl = a_mem.alloc(i32, n_res) catch return ext.Error.OutOfMemory;
    defer a_mem.free(last_write_lvl);
    @memset(last_write_lvl, -1);

    const max_read_lvl = a_mem.alloc(i32, n_res) catch return ext.Error.OutOfMemory;
    defer a_mem.free(max_read_lvl);
    @memset(max_read_lvl, -1);

    const orig_lvl = a_mem.alloc(i32, n_cmds) catch return ext.Error.OutOfMemory;
    defer a_mem.free(orig_lvl);

    for (replay.cmds.items, 0..) |cmd, ci| {
        var lvl: i32 = 0;
        if (cmd.barrier_before and ci > 0) {
            lvl = @max(lvl, orig_lvl[ci - 1] + 1);
        }
        const start = cmd.binding_start;
        const end = start + cmd.binding_count;
        for (replay.bindings.items[start..end]) |b| {
            var res_id: usize = undefined;
            var is_w: bool = true;
            if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                res_id = findArenaAlloc(allocs, b.offset_or_len) orelse return ext.Error.InvalidShape;
                is_w = b.is_write;
            } else if (b.kind == .patch_tensor) {
                if (b.patch_id >= in_count) return ext.Error.InvalidShape;
                res_id = allocs.len + b.patch_id;
                is_w = b.is_write;
            } else {
                continue;
            }
            if (is_w) {
                if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
                if (max_read_lvl[res_id] >= 0) lvl = @max(lvl, max_read_lvl[res_id] + 1);
            } else {
                if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
            }
        }
        orig_lvl[ci] = lvl;
        for (replay.bindings.items[start..end]) |b| {
            var res_id: usize = undefined;
            var is_w: bool = true;
            if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                res_id = findArenaAlloc(allocs, b.offset_or_len) orelse return ext.Error.InvalidShape;
                is_w = b.is_write;
            } else if (b.kind == .patch_tensor) {
                res_id = allocs.len + b.patch_id;
                is_w = b.is_write;
            } else {
                continue;
            }
            if (is_w) {
                if (lvl > last_write_lvl[res_id]) last_write_lvl[res_id] = lvl;
            } else {
                if (lvl > max_read_lvl[res_id]) max_read_lvl[res_id] = lvl;
            }
        }
    }

    // Stably sort commands by `(orig_lvl[idx], idx)` (BFS level order, 100% deterministic!).
    const perm = a_mem.alloc(usize, n_cmds) catch return ext.Error.OutOfMemory;
    defer a_mem.free(perm);
    for (0..n_cmds) |i| perm[i] = i;
    const PermSort = struct {
        lvls: []const i32,
        pub fn lessThan(self: @This(), lhs: usize, rhs: usize) bool {
            if (self.lvls[lhs] != self.lvls[rhs]) return self.lvls[lhs] < self.lvls[rhs];
            return lhs < rhs;
        }
    };
    std.mem.sort(usize, perm, PermSort{ .lvls = orig_lvl }, PermSort.lessThan);

    const sorted_cmds = a_mem.alloc(ext.replay.DispatchCmd, n_cmds) catch return ext.Error.OutOfMemory;
    defer a_mem.free(sorted_cmds);
    var max_wave: u32 = 0;
    for (perm, 0..) |orig_i, k| {
        var c = replay.cmds.items[orig_i];
        const w: u32 = @intCast(orig_lvl[orig_i]);
        c.barrier_before = (k > 0 and orig_lvl[orig_i] > orig_lvl[perm[k - 1]]);
        sorted_cmds[k] = c;
        cmd_waves[k] = w;
        if (w > max_wave) max_wave = w;
    }
    @memcpy(replay.cmds.items, sorted_cmds);
    return .{ .cmd_waves = cmd_waves, .n_waves = max_wave + 1 };
}

fn findArenaAlloc(allocs: []const ArenaAlloc, off: usize) ?usize {
    var lo: usize = 0;
    var hi: usize = allocs.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const a = allocs[mid];
        if (off < a.old_off) {
            hi = mid;
        } else if (off >= a.old_off + a.size) {
            lo = mid + 1;
        } else {
            return mid;
        }
    }
    return null;
}

fn compactGraphArena(
    replay: *ext.ReplayGraph,
    out_specs: []ext.Tensor,
    allocs: []ArenaAlloc,
    cmd_waves: []const u32,
    cap_raw: *anyopaque,
    target_arena: *ext.Arena,
) ext.Error!usize {
    const a_mem = std.heap.c_allocator;
    // 1. Compute exact [first_wave, last_wave] liveness interval for every allocation in `cap_raw`.
    for (replay.cmds.items, 0..) |cmd, ci| {
        const w_u32: u32 = cmd_waves[ci];
        const start = cmd.binding_start;
        const end = start + cmd.binding_count;
        for (replay.bindings.items[start..end]) |b| {
            if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return ext.Error.InvalidShape;
                allocs[ai].used = true;
                if (w_u32 < allocs[ai].first_cmd) allocs[ai].first_cmd = w_u32;
                if (w_u32 > allocs[ai].last_cmd) allocs[ai].last_cmd = w_u32;
            }
        }
    }
    for (out_specs) |os| {
        if (os.mtl_buf == cap_raw) {
            const ai = findArenaAlloc(allocs, os.byte_offset) orelse return ext.Error.InvalidShape;
            allocs[ai].used = true;
            if (allocs[ai].first_cmd == std.math.maxInt(u32)) allocs[ai].first_cmd = 0;
            allocs[ai].last_cmd = std.math.maxInt(u32);
        }
    }

    // 2. Sort used allocation indices by (first_cmd, old_off) for greedy first-fit interval packing.
    var order: std.ArrayListUnmanaged(usize) = .empty;
    defer order.deinit(a_mem);
    for (allocs, 0..) |al, i| {
        if (al.used) order.append(a_mem, i) catch return ext.Error.OutOfMemory;
    }
    const SortCtx = struct {
        allocs: []const ArenaAlloc,
        pub fn lessThan(self: @This(), lhs: usize, rhs: usize) bool {
            const a = self.allocs[lhs];
            const b = self.allocs[rhs];
            if (a.first_cmd != b.first_cmd) return a.first_cmd < b.first_cmd;
            return a.old_off < b.old_off;
        }
    };
    std.mem.sort(usize, order.items, SortCtx{ .allocs = allocs }, SortCtx.lessThan);

    const LiveBlock = struct {
        start: usize,
        end: usize,
        last_cmd: u32,
    };
    var active: std.ArrayListUnmanaged(LiveBlock) = .empty;
    defer active.deinit(a_mem);

    const target_cap = target_arena.capacity();
    var compacted_hw: usize = 0;
    for (order.items) |ai| {
        const cur = &allocs[ai];
        // Expire any block strictly dead BEFORE `cur.first_cmd` (strict `<` prevents aliasing
        // an input and output of the same dispatch!).
        var w: usize = 0;
        for (active.items) |blk| {
            if (blk.last_cmd >= cur.first_cmd) {
                active.items[w] = blk;
                w += 1;
            }
        }
        active.items.len = w;

        // Find lowest 256-byte-aligned gap `[cand, cand + cur.size)` (active is kept sorted by `start`).
        var cand: usize = 0;
        var insert_pos: usize = active.items.len;
        for (active.items, 0..) |blk, bi| {
            if (cand + cur.size <= blk.start) {
                insert_pos = bi;
                break;
            }
            if (blk.end > cand) {
                cand = ext.types.alignUp(blk.end, qs.arena.ARENA_ALIGN);
            }
        }
        const cand_end = std.math.add(usize, cand, cur.size) catch return ext.Error.ArenaOutOfMemory;
        if (cand_end > target_cap) return ext.Error.ArenaOutOfMemory;
        cur.new_off = cand;
        if (cand_end > compacted_hw) compacted_hw = cand_end;
        active.insert(a_mem, insert_pos, .{
            .start = cand,
            .end = cand_end,
            .last_cmd = cur.last_cmd,
        }) catch return ext.Error.OutOfMemory;
    }

    // 3. Remap every ReplayGraph binding + out_spec from `cap_raw` -> `target_arena.buf.raw`.
    const dst_raw = target_arena.buf.raw;
    const dst_ptr = target_arena.buf.ptr;
    for (replay.bindings.items) |*b| {
        if (b.kind == .buffer and b.mtl_buf == cap_raw) {
            const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return ext.Error.InvalidShape;
            const delta = b.offset_or_len - allocs[ai].old_off;
            b.mtl_buf = dst_raw;
            b.offset_or_len = allocs[ai].new_off + delta;
        }
    }
    for (out_specs) |*os| {
        if (os.mtl_buf == cap_raw) {
            const ai = findArenaAlloc(allocs, os.byte_offset) orelse return ext.Error.InvalidShape;
            const delta = os.byte_offset - allocs[ai].old_off;
            os.mtl_buf = dst_raw;
            os.byte_offset = allocs[ai].new_off + delta;
            os.host_ptr = if (dst_ptr) |p| p + os.byte_offset else null;
        }
    }
    return compacted_hw;
}

fn profileDirectCmds(ctx: *qs.Context, replay: *ext.ReplayGraph, sess: *Session, patches: []const ext.Tensor) void {
    const a = std.heap.c_allocator;
    const Bucket = struct { name: [48]u8, name_len: usize, cnt: u32, ms: f64, max_ms: f64, grid: [3]u32, tg: [3]u32 };
    var buckets: std.ArrayListUnmanaged(Bucket) = .empty;
    defer buckets.deinit(a);
    var total_ms: f64 = 0.0;
    for (replay.cmds.items, 0..) |cmd, ci| {
        var single = ext.ReplayGraph.init(a);
        defer single.deinit();
        single.cmds.append(a, .{
            .pso = cmd.pso,
            .binding_start = 0,
            .binding_count = cmd.binding_count,
            .barrier_before = false,
            .use_threadgroups = cmd.use_threadgroups,
            .grid = cmd.grid,
            .tg = cmd.tg,
            .tgmem_len = cmd.tgmem_len,
            .tgmem_idx = cmd.tgmem_idx,
        }) catch continue;
        const bstart = cmd.binding_start;
        const bend = bstart + cmd.binding_count;
        single.bindings.appendSlice(a, replay.bindings.items[bstart..bend]) catch continue;
        single.bytes_pool.appendSlice(a, replay.bytes_pool.items) catch continue;
        var pcb = ctx.beginCommandBuffer(true) catch continue;
        var penc = pcb.beginCompute() catch {
            pcb.release();
            continue;
        };
        single.replay(&penc, patches) catch {
            penc.end();
            pcb.release();
            continue;
        };
        penc.end();
        const pt = pcb.commitAndWait() catch continue;
        const ms = @max(pt.elapsedMs(), 0.0);
        total_ms += ms;
        var kname: []const u8 = "unknown";
        for (sess.trace.items) |tr| {
            if (tr.cmd_idx == ci) {
                kname = tr.name[0..tr.name_len];
                break;
            }
        }
        var found = false;
        for (buckets.items) |*bk| {
            if (std.mem.eql(u8, bk.name[0..bk.name_len], kname)) {
                bk.cnt += 1;
                bk.ms += ms;
                if (ms > bk.max_ms) {
                    bk.max_ms = ms;
                    bk.grid = cmd.grid;
                    bk.tg = cmd.tg;
                }
                found = true;
                break;
            }
        }
        if (!found) {
            var b: Bucket = .{ .name = @splat(0), .name_len = @min(kname.len, 48), .cnt = 1, .ms = ms, .max_ms = ms, .grid = cmd.grid, .tg = cmd.tg };
            @memcpy(b.name[0..b.name_len], kname[0..b.name_len]);
            buckets.append(a, b) catch {};
        }
    }
    const Sorter = struct {
        fn less(_: void, lhs: Bucket, rhs: Bucket) bool {
            return lhs.ms > rhs.ms;
        }
    };
    std.mem.sort(Bucket, buckets.items, {}, Sorter.less);
    raw_kit.log.info("[qs-direct-prof] cmds={d} sum_gpu={d:.2}ms (top 20 kernels):\n", .{ replay.cmdCount(), total_ms });
    for (buckets.items[0..@min(buckets.items.len, 20)]) |bk| {
        raw_kit.log.info("  {s:<44} cnt={d:4} tot={d:6.2}ms avg={d:5.3}ms max={d:5.3}ms g={any} tg={any}\n", .{
            bk.name[0..bk.name_len], bk.cnt, bk.ms, bk.ms / @as(f64, @floatFromInt(bk.cnt)), bk.max_ms, bk.grid, bk.tg,
        });
    }
}

fn profileGraphCmds(ctx: *qs.Context, g: *QsGraph, sess: *Session) void {
    // Replay each command in its own CB to measure exact per-kernel GPU time!
    var total_ms: f64 = 0.0;
    for (g.replay.cmds.items, 0..) |cmd, ci| {
        var single = ext.ReplayGraph.init(std.heap.c_allocator);
        defer single.deinit();
        single.cmds.append(std.heap.c_allocator, .{
            .pso = cmd.pso,
            .binding_start = 0,
            .binding_count = cmd.binding_count,
            .barrier_before = false,
            .use_threadgroups = cmd.use_threadgroups,
            .grid = cmd.grid,
            .tg = cmd.tg,
            .tgmem_len = cmd.tgmem_len,
            .tgmem_idx = cmd.tgmem_idx,
        }) catch continue;
        const bstart = cmd.binding_start;
        const bend = bstart + cmd.binding_count;
        single.bindings.appendSlice(std.heap.c_allocator, g.replay.bindings.items[bstart..bend]) catch continue;
        single.bytes_pool.appendSlice(std.heap.c_allocator, g.replay.bytes_pool.items) catch continue;

        var pcb = ctx.beginCommandBuffer(true) catch continue;
        var penc = pcb.beginCompute() catch {
            pcb.release();
            continue;
        };
        var prof_patches: [MAX_PATCH_TENSORS]ext.Tensor = undefined;
        const n_pp = g.in_specs.len + g.out_pool.len;
        if (n_pp > prof_patches.len) continue;
        @memcpy(prof_patches[0..g.in_specs.len], g.in_specs);
        for (g.out_pool) |ent| {
            prof_patches[ent.patch_id] = ent.tensors[0];
        }
        single.replay(&penc, prof_patches[0..n_pp]) catch {
            penc.end();
            pcb.release();
            continue;
        };
        penc.end();
        const pt = pcb.commitAndWait() catch continue;
        const ms = pt.elapsedMs();
        total_ms += ms;
        var nm: []const u8 = "qs_builtin";
        for (sess.trace.items) |rec| {
            if (rec.cmd_idx == ci + 1) {
                nm = rec.name[0..rec.name_len];
                break;
            }
        }
        if (ms >= 0.030) {
            raw_kit.log.info(
                "[qs-prof] ncmds={d} cmd={d:2} gpu={d:.3} ms {s} utg={} g={any} tg={any}\n",
                .{ g.cmdCount(), ci, ms, nm, cmd.use_threadgroups, cmd.grid, cmd.tg },
            );
        }
    }
    raw_kit.log.info("[qs-prof] ncmds={d} SUM_PER_CMD={d:.3} ms\n", .{ g.cmdCount(), total_ms });
}

fn verifyGraphParity(
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const raw_mlx.mlx_array) anyerror![]raw_mlx.mlx_array,
    g: *QsGraph,
    sample_inputs: []const raw_mlx.mlx_array,
    stream: raw_mlx.mlx_stream,
    domain: ArenaDomain,
) void {
    const alloc = std.heap.c_allocator;
    // Note: `compileGraph` already holds `locked.mu`, so release-free replay would deadlock!
    // Read `g.out_specs` directly (which holds the exact GPU output of step 1 from `compileGraph`!).
    const n_out = g.out_specs.len;
    const qs_outs = alloc.alloc(raw_mlx.mlx_array, n_out) catch return;
    defer {
        for (qs_outs) |a| if (a.ctx != null) {
            _ = raw_mlx.mlx_array_free(a);
        };
        alloc.free(qs_outs);
    }
    @memset(qs_outs, .{ .ctx = null });
    for (g.out_specs, 0..) |spec, i| {
        const actual_t = if (spec.patch_id) |pid| blk_p: {
            const src_p = g.in_specs[pid];
            var pt = spec;
            pt.host_ptr = if (src_p.host_ptr) |hp| hp + spec.patch_rel_offset else null;
            pt.inline_ptr = if (src_p.inline_ptr) |ip| @ptrFromInt(@intFromPtr(ip) + spec.patch_rel_offset) else null;
            break :blk_p pt;
        } else spec;
        qs_outs[i] = materializeToMlx(actual_t) catch return;
    }

    const ref_outs = build_fn(ctx_ptr, sample_inputs) catch |err| {
        raw_kit.log.info("[quicksilver-parity] ({s}) ref build_fn failed: {s}\n", .{ @tagName(domain), @errorName(err) });
        return;
    };
    defer {
        for (ref_outs) |a| if (a.ctx != null) {
            _ = raw_mlx.mlx_array_free(a);
        };
        alloc.free(ref_outs);
    }
    const ev_vec = raw_mlx.mlx_vector_array_new_data(ref_outs.ptr, ref_outs.len);
    defer _ = raw_mlx.mlx_vector_array_free(ev_vec);
    _ = raw_mlx.mlx_eval(ev_vec);
    _ = raw_mlx.mlx_synchronize(stream);

    if (ref_outs.len != n_out) {
        raw_kit.log.info("[quicksilver-parity] ({s}) OUT COUNT MISMATCH qs={d} ref={d}\n", .{ @tagName(domain), n_out, ref_outs.len });
        return;
    }

    var n_mismatch_outs: usize = 0;
    for (0..n_out) |i| {
        var rc_ref = raw_mlx.mlx_array_new();
        defer _ = raw_mlx.mlx_array_free(rc_ref);
        if (raw_mlx.mlx_contiguous(&rc_ref, ref_outs[i], false, stream) != 0) continue;
        _ = raw_mlx.mlx_array_eval(rc_ref);
        var rc_qs = raw_mlx.mlx_array_new();
        defer _ = raw_mlx.mlx_array_free(rc_qs);
        if (raw_mlx.mlx_contiguous(&rc_qs, qs_outs[i], false, stream) != 0) continue;
        _ = raw_mlx.mlx_array_eval(rc_qs);

        const dt_q = raw_mlx.mlx_array_dtype(rc_qs);
        const dt_r = raw_mlx.mlx_array_dtype(rc_ref);
        const sz_q = raw_mlx.mlx_array_size(rc_qs);
        const sz_r = raw_mlx.mlx_array_size(rc_ref);
        if (dt_q != dt_r or sz_q != sz_r) {
            n_mismatch_outs += 1;
            raw_kit.log.info("[quicksilver-parity] ({s}) out[{d}] META MISMATCH qs(dt={s},sz={d}) ref(dt={s},sz={d})\n", .{
                @tagName(domain), i, @tagName(dt_q), sz_q, @tagName(dt_r), sz_r,
            });
            continue;
        }
        if (sz_q == 0) continue;
        var max_diff: f64 = 0.0;
        var diffs: usize = 0;
        var first_idx: usize = 0;
        var first_q: f64 = 0.0;
        var first_r: f64 = 0.0;
        var q_nans: usize = 0;
        var r_nans: usize = 0;
        switch (dt_q) {
            .bfloat16 => {
                const pq = raw_mlx.mlx_array_data_bfloat16(rc_qs) orelse continue;
                const pr = raw_mlx.mlx_array_data_bfloat16(rc_ref) orelse continue;
                for (0..sz_q) |k| {
                    const fq: f64 = ext.bf16ToF32(pq[k]);
                    const fr: f64 = ext.bf16ToF32(pr[k]);
                    if (std.math.isNan(fq)) q_nans += 1;
                    if (std.math.isNan(fr)) r_nans += 1;
                    if (pq[k] != pr[k]) {
                        const d = if (std.math.isNan(fq) or std.math.isNan(fr)) std.math.inf(f64) else @abs(fq - fr);
                        if (diffs == 0) {
                            first_idx = k;
                            first_q = fq;
                            first_r = fr;
                        }
                        if (d > max_diff) max_diff = d;
                        diffs += 1;
                    }
                }
            },
            .float32 => {
                const pq = raw_mlx.mlx_array_data_float32(rc_qs) orelse continue;
                const pr = raw_mlx.mlx_array_data_float32(rc_ref) orelse continue;
                for (0..sz_q) |k| {
                    const fq: f64 = pq[k];
                    const fr: f64 = pr[k];
                    if (std.math.isNan(fq)) q_nans += 1;
                    if (std.math.isNan(fr)) r_nans += 1;
                    const bq: u32 = @bitCast(pq[k]);
                    const br: u32 = @bitCast(pr[k]);
                    if (bq != br) {
                        const d = if (std.math.isNan(fq) or std.math.isNan(fr)) std.math.inf(f64) else @abs(fq - fr);
                        if (diffs == 0) {
                            first_idx = k;
                            first_q = fq;
                            first_r = fr;
                        }
                        if (d > max_diff) max_diff = d;
                        diffs += 1;
                    }
                }
            },
            .int32 => {
                const pq = raw_mlx.mlx_array_data_int32(rc_qs) orelse continue;
                const pr = raw_mlx.mlx_array_data_int32(rc_ref) orelse continue;
                for (0..sz_q) |k| {
                    if (pq[k] != pr[k]) {
                        if (diffs == 0) {
                            first_idx = k;
                            first_q = @floatFromInt(pq[k]);
                            first_r = @floatFromInt(pr[k]);
                        }
                        max_diff = @max(max_diff, @abs(@as(f64, @floatFromInt(pq[k])) - @as(f64, @floatFromInt(pr[k]))));
                        diffs += 1;
                    }
                }
            },
            .uint32 => {
                const pq = raw_mlx.mlx_array_data_uint32(rc_qs) orelse continue;
                const pr = raw_mlx.mlx_array_data_uint32(rc_ref) orelse continue;
                for (0..sz_q) |k| {
                    if (pq[k] != pr[k]) {
                        if (diffs == 0) {
                            first_idx = k;
                            first_q = @floatFromInt(pq[k]);
                            first_r = @floatFromInt(pr[k]);
                        }
                        max_diff = @max(max_diff, @abs(@as(f64, @floatFromInt(pq[k])) - @as(f64, @floatFromInt(pr[k]))));
                        diffs += 1;
                    }
                }
            },
            else => {},
        }
        if (diffs > 0 or q_nans > 0) {
            n_mismatch_outs += 1;
            const nd = raw_mlx.mlx_array_ndim(rc_qs);
            const sh = raw_mlx.mlx_array_shape(rc_qs);
            raw_kit.log.info(
                "[quicksilver-parity] ({s}) out[{d}] DIFF dt={s} sh={any} diffs={d}/{d} max={d:.6} q_nan={d} r_nan={d} first[{d}](qs={d:.6},ref={d:.6})\n",
                .{ @tagName(domain), i, @tagName(dt_q), sh[0..nd], diffs, sz_q, max_diff, q_nans, r_nans, first_idx, first_q, first_r },
            );
        }
    }
    if (n_mismatch_outs == 0) {
        raw_kit.log.info("[quicksilver-parity] ({s}) cmds={d} outs={d}: 0-ULP EXACT MATCH!\n", .{ @tagName(domain), g.cmdCount(), n_out });
    }
}

// ── Intercepted `sdk_mlx_wrap.zig` Entry Points (Active Only in Session) ─────

pub fn hookArrayNew() ?raw_mlx.mlx_array {
    const sess = tls_session orelse return null;
    return sess.allocSlot(.{}) catch null;
}

pub fn hookArrayFree(arr: raw_mlx.mlx_array) bool {
    if (!isQsArray(arr)) return false;
    if (tls_session) |sess| {
        if (sess.getSlot(arr)) |slot| slot.alive = false;
    }
    return true;
}

pub fn hookArraySet(dst: *raw_mlx.mlx_array, src: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    if (!isQsArray(dst.*) and !isQsArray(src)) return null;
    const t = resolveTensor(sess, src) catch |err| return logFailErr("hookArraySet.resolveTensor", err);
    return assignSlot(sess, dst, t);
}

// Always let `mlx_array_new_data/float/int/bool` create real host `mlx_array`s so module-level
// lazy constant caches (e.g., `turbonax` `g_dummy_blocks`, `g_dummy_dep`) are NEVER poisoned by
// ephemeral session-scoped Quicksilver handles; `resolveTensor` copies small constants (<= 64 KiB)
// safely into per-graph `const_arena` on capture!
pub fn hookArrayNewData(_: ?*const anyopaque, _: [*]const c_int, _: c_int, _: raw_mlx.mlx_dtype) ?raw_mlx.mlx_array {
    return null;
}

pub fn hookArrayNewFloat(_: f32) ?raw_mlx.mlx_array {
    return null;
}

pub fn hookArrayNewInt(_: c_int) ?raw_mlx.mlx_array {
    return null;
}

pub fn hookArrayNewBool(_: bool) ?raw_mlx.mlx_array {
    return null;
}

pub fn hookArrayEval(arr: raw_mlx.mlx_array) bool {
    return isQsArray(arr) or inSession();
}

pub fn hookEval(vec: raw_mlx.mlx_vector_array) bool {
    return isQsVec(vec) or inSession();
}

pub fn hookTransposeAxes(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, axes: [*]const c_int, axes_num: usize) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookTransposeAxes.resolveTensor", err);
    if (axes_num != src.ndim) return logFail("hookTransposeAxes", "axes_num != src.ndim");
    var dst = src;
    var seen_mask: u8 = 0;
    for (0..src.ndim) |i| {
        const raw_ax: i64 = @intCast(axes[i]);
        const norm_ax: i64 = if (raw_ax < 0) @as(i64, src.ndim) + raw_ax else raw_ax;
        if (norm_ax < 0 or norm_ax >= src.ndim) return logFail("hookTransposeAxes", "axis out of bounds");
        const ax: usize = @intCast(norm_ax);
        const bit: u8 = @as(u8, 1) << @intCast(ax);
        if ((seen_mask & bit) != 0) return logFail("hookTransposeAxes", "duplicate axis");
        seen_mask |= bit;
        dst.shape[i] = src.shape[ax];
        dst.strides[i] = src.strides[ax];
    }
    return assignSlot(sess, res, dst);
}

fn readUnaligned(comptime T: type, ptr: [*]const u8) T {
    var val: T = undefined;
    @memcpy(std.mem.asBytes(&val), ptr[0..@sizeOf(T)]);
    return val;
}

pub fn hookFull(res: *raw_mlx.mlx_array, shape: [*]const c_int, shape_num: usize, vals: raw_mlx.mlx_array, dtype: raw_mlx.mlx_dtype) ?c_int {
    const sess = tls_session orelse return null;
    if (shape_num > ext.types.MAX_DIMS) return logFail("hookFull", "shape_num > MAX_DIMS");
    const dt = toQsDType(dtype) catch |err| return logFailErr("hookFull.toQsDType", err);
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..shape_num) |i| {
        dims[i] = std.math.cast(i32, shape[i]) orelse return logFail("hookFull", "dim cast overflow");
        if (dims[i] < 0) return logFail("hookFull", "negative dim");
    }
    const vt = resolveTensor(sess, vals) catch |err| return logFailErr("hookFull.resolveTensor", err);
    // Only bake static host-known scalar constants (never dynamic inputs or unexecuted scratch intermediates!).
    if (vt.patch_id != null or vt.mtl_buf == sess.arena.buf.raw or vt.elemCount() != 1) {
        return logFail("hookFull", "vals not static scalar constant");
    }
    const hp = vt.host_ptr orelse return logFail("hookFull", "vals host_ptr is null");
    const dst = sess.allocArenaTensor(dims[0..shape_num], dt) catch |err| return logFailErr("hookFull.allocTensor", err);

    switch (dt) {
        .bfloat16, .float32 => {
            const fill_f: f32 = switch (vt.dtype) {
                .float32 => readUnaligned(f32, hp),
                .bfloat16 => ext.bf16ToF32(readUnaligned(u16, hp)),
                .int32 => @floatFromInt(readUnaligned(i32, hp)),
                .uint32 => @floatFromInt(readUnaligned(u32, hp)),
                else => return logFail("hookFull", "unsupported vals dtype for float fill"),
            };
            if (dt == .bfloat16) {
                ext.ops.fillBf16(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, dst, fill_f) catch |err| return logFailErr("hookFull.fillBf16", err);
            } else {
                ext.ops.fillF32(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, dst, fill_f) catch |err| return logFailErr("hookFull.fillF32", err);
            }
        },
        .int32, .uint32 => {
            const fill_u: u32 = switch (vt.dtype) {
                .int32, .uint32 => readUnaligned(u32, hp),
                .float32 => blk_f: {
                    const fv = readUnaligned(f32, hp);
                    if (!std.math.isFinite(fv)) return logFail("hookFull", "non-finite float for int fill");
                    if (dt == .int32) {
                        if (fv < -2147483648.0 or fv > 2147483520.0) return logFail("hookFull", "float out of int32 range");
                        break :blk_f @bitCast(@as(i32, @intFromFloat(fv)));
                    } else {
                        if (fv < 0.0 or fv > 4294967040.0) return logFail("hookFull", "float out of uint32 range");
                        break :blk_f @intFromFloat(fv);
                    }
                },
                else => return logFail("hookFull", "unsupported vals dtype for int fill"),
            };
            ext.ops.fillU32(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, dst, fill_u) catch |err| return logFailErr("hookFull.fillU32", err);
        },
        else => return logFail("hookFull", "unsupported target dtype"),
    }
    return assignSlot(sess, res, dst);
}

pub fn hookArrayDtype(arr: raw_mlx.mlx_array) ?raw_mlx.mlx_dtype {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return fromQsDType(slot.tensor.dtype);
}

pub fn hookArrayNdim(arr: raw_mlx.mlx_array) ?usize {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return slot.tensor.ndim;
}

pub fn hookArraySize(arr: raw_mlx.mlx_array) ?usize {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return slot.tensor.elemCount();
}

pub fn hookArrayItemsize(arr: raw_mlx.mlx_array) ?usize {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return slot.tensor.dtype.byteSize();
}

pub fn hookArrayShape(arr: raw_mlx.mlx_array) ?[*]const c_int {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return @ptrCast(&slot.tensor.shape[0]);
}

pub fn hookArrayStrides(arr: raw_mlx.mlx_array) ?[*]const usize {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return &slot.strides_u;
}

pub fn hookArrayIsRowContiguous(arr: raw_mlx.mlx_array) ?bool {
    const sess = tls_session orelse return null;
    const slot = sess.getSlot(arr) orelse return null;
    return slot.tensor.isRowContiguous();
}

pub fn hookVecNew() ?raw_mlx.mlx_vector_array {
    const sess = tls_session orelse return null;
    return sess.allocVec() catch null;
}

pub fn hookVecNewData(data: [*]const raw_mlx.mlx_array, size: usize) ?raw_mlx.mlx_vector_array {
    const sess = tls_session orelse return null;
    const v = sess.allocVec() catch return null;
    const list = sess.getVec(v).?;
    list.appendSlice(std.heap.c_allocator, data[0..size]) catch return null;
    return v;
}

pub fn hookVecAppend(vec: raw_mlx.mlx_vector_array, val: raw_mlx.mlx_array) ?c_int {
    if (!isQsVec(vec)) return null;
    const sess = tls_session orelse return logFail("hookVecAppend", "no active session");
    const list = sess.getVec(vec) orelse return logFail("hookVecAppend", "invalid qs vec");
    list.append(std.heap.c_allocator, val) catch |err| return logFailErr("hookVecAppend.append", err);
    return 0;
}

pub fn hookVecSize(vec: raw_mlx.mlx_vector_array) ?usize {
    if (!isQsVec(vec)) return null;
    const sess = tls_session orelse return 0;
    const list = sess.getVec(vec) orelse return 0;
    return list.items.len;
}

pub fn hookVecGet(res: *raw_mlx.mlx_array, vec: raw_mlx.mlx_vector_array, idx: usize) ?c_int {
    if (isQsVec(vec)) {
        const sess = tls_session orelse return logFail("hookVecGet", "no active session");
        const list = sess.getVec(vec) orelse return logFail("hookVecGet", "invalid qs vec");
        if (idx >= list.items.len) return logFail("hookVecGet", "idx out of bounds");
        const t = resolveTensor(sess, list.items[idx]) catch |err| return logFailErr("hookVecGet.resolveTensor", err);
        return assignSlot(sess, res, t);
    }
    const sess = tls_session orelse return null;
    if (vec.ctx == null) return logFail("hookVecGet", "external vec ctx is null");
    var tmp = raw_mlx.mlx_array_new();
    defer _ = raw_mlx.mlx_array_free(tmp);
    if (raw_mlx.mlx_vector_array_get(&tmp, vec, idx) != 0) return logFail("hookVecGet", "raw mlx_vector_array_get failed");
    const t = resolveTensor(sess, tmp) catch |err| return logFailErr("hookVecGet.resolveTensorExt", err);
    return assignSlot(sess, res, t);
}

pub fn hookVecFree(vec: raw_mlx.mlx_vector_array) bool {
    return isQsVec(vec);
}

/// Inside a Quicksilver session, all dispatches are encoded in strict program order onto a
/// single serial `MTLComputeCommandEncoder`, so `mlx_depends(inputs, deps)` is an identity pass-through.
pub fn hookDepends(
    res: *raw_mlx.mlx_vector_array,
    inputs: raw_mlx.mlx_vector_array,
    dependencies: raw_mlx.mlx_vector_array,
) ?c_int {
    const sess = tls_session orelse return null;
    if (dependencies.ctx == null) return logFail("hookDepends", "dependencies ctx is null");
    const out_vec = sess.allocVec() catch |err| return logFailErr("hookDepends.allocVec", err);
    const out_list = sess.getVec(out_vec).?;
    if (sess.getVec(inputs)) |in_list| {
        out_list.appendSlice(std.heap.c_allocator, in_list.items) catch |err| return logFailErr("hookDepends.appendSlice", err);
    } else {
        if (isQsVec(inputs) or inputs.ctx == null) return logFail("hookDepends", "invalid inputs vec");
        const n = raw_mlx.mlx_vector_array_size(inputs);
        for (0..n) |i| {
            var elem = raw_mlx.mlx_array_new();
            defer _ = raw_mlx.mlx_array_free(elem);
            if (raw_mlx.mlx_vector_array_get(&elem, inputs, i) != 0) return logFail("hookDepends", "raw mlx_vector_array_get failed");
            const t = resolveTensor(sess, elem) catch |err| return logFailErr("hookDepends.resolveExt", err);
            const h = sess.allocSlot(t) catch |err| return logFailErr("hookDepends.allocSlot", err);
            out_list.append(std.heap.c_allocator, h) catch |err| return logFailErr("hookDepends.appendExt", err);
        }
    }
    if (res.ctx != null and !isQsVec(res.*)) {
        _ = raw_mlx.mlx_vector_array_free(res.*);
    }
    res.* = out_vec;
    return 0;
}

fn assignSlot(sess: *Session, res: *raw_mlx.mlx_array, t: ext.Tensor) c_int {
    const handle = sess.allocSlot(t) catch |err| return logFailErr("assignSlot.allocSlot", err);
    if (res.ctx != null and !isQsArray(res.*)) {
        _ = raw_mlx.mlx_array_free(res.*);
    }
    res.* = handle;
    return 0;
}

pub fn hookFastMetalKernelApply(
    res: *raw_mlx.mlx_vector_array,
    kernel: raw_mlx.mlx_fast_metal_kernel,
    inputs: raw_mlx.mlx_vector_array,
    config: raw_mlx.mlx_fast_metal_kernel_config,
) ?c_int {
    const sess = tls_session orelse return null;
    const k_key = @intFromPtr(kernel.ctx orelse return logFail("hookFastMetalKernelApply", "kernel.ctx is null"));
    const c_key = @intFromPtr(config.ctx orelse return logFail("hookFastMetalKernelApply", "config.ctx is null"));

    var out_specs: [16]OutSpec = undefined;
    var n_outs: usize = 0;
    var tmpls: [32]ext.custom_kernel.TemplateBinding = undefined;
    var n_tmpls: usize = 0;
    var grid: [3]u32 = .{ 1, 1, 1 };
    var tg: [3]u32 = .{ 1, 1, 1 };
    var init_val: ?f32 = null;
    var ensure_rc: bool = false;
    var k_gen: u64 = 0;
    var k_name_buf: [64]u8 = @splat(0);
    var k_name_len: usize = 0;
    var tmpl_hash: u64 = 0;

    const do_p = logEnabled();
    const tp0 = if (do_p) monoNs() else 0;
    {
        _ = std.c.pthread_mutex_lock(&g_meta_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
        const km = g_kernels.get(k_key) orelse return logFail("hookFastMetalKernelApply", "kernel not found in g_kernels");
        const cm = g_configs.get(c_key) orelse return logFail("hookFastMetalKernelApply", "config not found in g_configs");
        if (km.input_names.len > 31 or km.output_names.len > 16) {
            return logFail("hookFastMetalKernelApply", "too many kernel io names");
        }
        if (cm.outputs.items.len > out_specs.len or cm.templates.items.len > tmpls.len) {
            return logFail("hookFastMetalKernelApply", "too many outputs or templates");
        }
        k_gen = km.gen;
        k_name_len = @min(km.name.len, k_name_buf.len);
        @memcpy(k_name_buf[0..k_name_len], km.name[0..k_name_len]);
        ensure_rc = km.ensure_row_contiguous;
        n_outs = cm.outputs.items.len;
        for (cm.outputs.items, 0..) |os, i| out_specs[i] = os;
        n_tmpls = cm.templates.items.len;
        var th = std.hash.Wyhash.init(0x5153_434b_4641_5354); // "QSCKFAST"
        th.update(std.mem.asBytes(&k_key));
        th.update(std.mem.asBytes(&k_gen));
        for (cm.templates.items, 0..) |tb, i| {
            tmpls[i] = tb;
            const nlen: u32 = @intCast(tb.name.len);
            th.update(std.mem.asBytes(&nlen));
            th.update(tb.name);
            switch (tb.value) {
                .int => |v| {
                    th.update(&.{1});
                    th.update(std.mem.asBytes(&v));
                },
                .bool_ => |b| {
                    th.update(&.{ 2, @intFromBool(b) });
                },
                .dtype => |dt| {
                    th.update(&.{ 3, @intFromEnum(dt) });
                },
            }
        }
        tmpl_hash = th.final();
        grid = cm.grid;
        tg = cm.tg;
        init_val = cm.init_value;
    }
    const tp1 = if (do_p) monoNs() else 0;

    var in_tensors: [31]ext.Tensor = undefined;
    var n_ins: usize = 0;
    if (sess.getVec(inputs)) |list| {
        n_ins = list.items.len;
        if (n_ins > in_tensors.len) return logFail("hookFastMetalKernelApply", "too many input tensors");
        for (list.items, 0..) |a, i| {
            var it = resolveTensor(sess, a) catch |err| return logFailErr("hookFastMetalKernelApply.resolveIn", err);
            if (ensure_rc and !it.isRowContiguous()) {
                it = ensureContiguousTensor(sess, it) catch |err| return logFailErr("hookFastMetalKernelApply.ensureContigIn", err);
            }
            in_tensors[i] = it;
        }
    } else {
        if (isQsVec(inputs) or inputs.ctx == null) return logFail("hookFastMetalKernelApply", "invalid inputs vec");
        const n = raw_mlx.mlx_vector_array_size(inputs);
        n_ins = n;
        if (n_ins > in_tensors.len) return logFail("hookFastMetalKernelApply", "too many external input tensors");
        for (0..n) |i| {
            var elem = raw_mlx.mlx_array_new();
            defer _ = raw_mlx.mlx_array_free(elem);
            if (raw_mlx.mlx_vector_array_get(&elem, inputs, i) != 0) return logFail("hookFastMetalKernelApply", "raw mlx_vector_array_get failed");
            var it = resolveTensor(sess, elem) catch |err| return logFailErr("hookFastMetalKernelApply.resolveExtIn", err);
            if (ensure_rc and !it.isRowContiguous()) {
                it = ensureContiguousTensor(sess, it) catch |err| return logFailErr("hookFastMetalKernelApply.ensureContigExtIn", err);
            }
            in_tensors[i] = it;
        }
    }
    const tp2 = if (do_p) monoNs() else 0;

    var out_tensors: [16]ext.Tensor = undefined;
    for (0..n_outs) |i| {
        out_tensors[i] = sess.allocArenaTensor(out_specs[i].shape[0..out_specs[i].ndim], out_specs[i].dtype) catch |err| return logFailErr("hookFastMetalKernelApply.allocOut", err);
    }

    // Build exact signature hash matching `custom_kernel.generateSource` inputs (`k_key`, `k_gen`,
    // `tmpls`, each input's `(dtype, ndim==0, elemCount < MAX_CONSTANT_ARRAY_SIZE)`, each output's `dtype`).
    var fh = std.hash.Wyhash.init(tmpl_hash);
    const n_ins_u8: u8 = @intCast(n_ins);
    const n_outs_u8: u8 = @intCast(n_outs);
    fh.update(&.{ n_ins_u8, n_outs_u8 });
    for (in_tensors[0..n_ins]) |in_t| {
        const flags: u8 = (@as(u8, @intFromBool(in_t.ndim == 0)) << 0) |
            (@as(u8, @intFromBool(in_t.elemCount() < ext.custom_kernel.MAX_CONSTANT_ARRAY_SIZE)) << 1);
        fh.update(&.{ @intFromEnum(in_t.dtype), flags });
    }
    for (out_tensors[0..n_outs]) |out_t| {
        fh.update(&.{@intFromEnum(out_t.dtype)});
    }
    const fast_key = fh.final();

    var cached_opt: ?CkFastEntry = null;
    {
        _ = std.c.pthread_mutex_lock(&g_ck_fast_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_ck_fast_mu);
        cached_opt = g_ck_fast_cache.get(fast_key);
    }

    const entry: CkFastEntry = if (cached_opt) |hit| hit else blk_miss: {
        // Cold miss: snapshot full kernel strings once, run `generateSource` + `getOrCompile`, and cache!
        var tmp_arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer tmp_arena.deinit();
        const tmp_a = tmp_arena.allocator();
        var desc: ext.custom_kernel.KernelDesc = undefined;
        var in_name_slices: [31][]const u8 = undefined;
        var out_name_slices: [16][]const u8 = undefined;
        var tmpls_duped: [32]ext.custom_kernel.TemplateBinding = undefined;
        {
            _ = std.c.pthread_mutex_lock(&g_meta_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_meta_mu);
            const km = g_kernels.get(k_key) orelse return logFail("hookFastMetalKernelApply", "kernel vanished on miss");
            const cm = g_configs.get(c_key) orelse return logFail("hookFastMetalKernelApply", "config vanished on miss");
            for (km.input_names, 0..) |s, i| in_name_slices[i] = tmp_a.dupe(u8, s) catch |err| return logFailErr("hookFastMetalKernelApply.dupeIn", err);
            for (km.output_names, 0..) |s, i| out_name_slices[i] = tmp_a.dupe(u8, s) catch |err| return logFailErr("hookFastMetalKernelApply.dupeOut", err);
            desc = .{
                .name = tmp_a.dupe(u8, km.name) catch |err| return logFailErr("hookFastMetalKernelApply.dupeName", err),
                .input_names = in_name_slices[0..km.input_names.len],
                .output_names = out_name_slices[0..km.output_names.len],
                .source = tmp_a.dupe(u8, km.source) catch |err| return logFailErr("hookFastMetalKernelApply.dupeSource", err),
                .header = tmp_a.dupe(u8, km.header) catch |err| return logFailErr("hookFastMetalKernelApply.dupeHeader", err),
                .atomic_outputs = km.atomic_outputs,
            };
            for (cm.templates.items, 0..) |tb, i| {
                var tb_copy = tb;
                tb_copy.name = tmp_a.dupe(u8, tb.name) catch |err| return logFailErr("hookFastMetalKernelApply.dupeTmpl", err);
                tmpls_duped[i] = tb_copy;
            }
        }
        var gen = ext.custom_kernel.generateSource(
            std.heap.c_allocator,
            desc,
            in_tensors[0..n_ins],
            out_tensors[0..n_outs],
            tmpls_duped[0..n_tmpls],
        ) catch |err| return logFailErr("hookFastMetalKernelApply.generateSource", err);
        defer gen.deinit(std.heap.c_allocator);

        const pso = sess.ctx.pipelines.getOrCompile(
            sess.ctx.dev,
            gen.source,
            gen.fn_name_z,
            desc.math_mode,
        ) catch |err| {
            if (logEnabled()) {
                raw_kit.log.info("[quicksilver-fail] hookFastMetalKernelApply.getOrCompile ({s}): {s} | {s}\n", .{ desc.name, @errorName(err), ext.lastError() });
            }
            return -1;
        };
        // Delegate writable-input detection to Quicksilver's single-owner fail-closed scanner
        // (respects `// @qs_write_inputs:` annotations when available and catches C-style `(device T*)` casts).
        const write_in_mask = if (@hasDecl(ext.custom_kernel, "effectiveWriteInMask"))
            ext.custom_kernel.effectiveWriteInMask(desc)
        else
            ext.custom_kernel.computeWriteInMaskDesc(desc);
        var ce: CkFastEntry = .{ .pso = pso, .n_ins = @intCast(n_ins), .write_in_mask = write_in_mask };
        for (0..n_ins) |i| ce.shape_infos[i] = gen.shape_infos[i];
        {
            _ = std.c.pthread_mutex_lock(&g_ck_fast_mu);
            defer _ = std.c.pthread_mutex_unlock(&g_ck_fast_mu);
            g_ck_fast_cache.put(std.heap.c_allocator, fast_key, ce) catch {};
        }
        break :blk_miss ce;
    };

    // Fast-path bind + dispatch (zero MSL regeneration, zero string duping, zero Wyhash over source!).
    if (init_val) |iv| {
        for (out_tensors[0..n_outs]) |out_t| {
            ext.ops.fillAny(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, out_t, iv) catch |err| return logFailErr("hookFastMetalKernelApply.fillInit", err);
        }
        sess.enc.memoryBarrierBuffers();
    }
    sess.enc.setPipeline(entry.pso);
    var slot: u32 = 0;
    for (in_tensors[0..n_ins], 0..) |in_t, i| {
        const is_in_write = (entry.write_in_mask == 0xFFFF_FFFF) or
            ((i < 31) and ((entry.write_in_mask & (@as(u32, 1) << @as(u5, @intCast(i)))) != 0));
        if (is_in_write) {
            sess.enc.setTensor(in_t, slot) catch |err| return logFailErr("hookFastMetalKernelApply.setIn", err);
        } else {
            sess.enc.setTensorReadOnly(in_t, slot) catch |err| return logFailErr("hookFastMetalKernelApply.setIn", err);
        }
        slot += 1;
        if (in_t.ndim > 0) {
            if (entry.shape_infos[i].has_shape) {
                sess.enc.setBytes(@ptrCast(&in_t.shape[0]), @as(usize, in_t.ndim) * @sizeOf(i32), slot) catch |err| return logFailErr("hookFastMetalKernelApply.setShape", err);
                slot += 1;
            }
            if (entry.shape_infos[i].has_strides) {
                sess.enc.setBytes(@ptrCast(&in_t.strides[0]), @as(usize, in_t.ndim) * @sizeOf(i64), slot) catch |err| return logFailErr("hookFastMetalKernelApply.setStrides", err);
                slot += 1;
            }
            if (entry.shape_infos[i].has_ndim) {
                const nd: i32 = @intCast(in_t.ndim);
                sess.enc.setValue(i32, &nd, slot) catch |err| return logFailErr("hookFastMetalKernelApply.setNdim", err);
                slot += 1;
            }
        }
    }
    for (out_tensors[0..n_outs]) |out_t| {
        sess.enc.setTensor(out_t, slot) catch |err| return logFailErr("hookFastMetalKernelApply.setOut", err);
        slot += 1;
    }
    sess.enc.dispatchThreads(grid, tg) catch |err| return logFailErr("hookFastMetalKernelApply.dispatch", err);

    if (do_p) {
        const tp3 = monoNs();
        sess.prof_meta_ns += tp1 - tp0;
        sess.prof_resv_ns += tp2 - tp1;
        sess.prof_disp_ns += tp3 - tp2;
        sess.prof_ck_cnt += 1;
    }

    for (0..n_outs) |i| {
        sess.recordTrace(k_name_buf[0..k_name_len], grid, tg, out_tensors[i]);
    }
    const out_vec = sess.allocVec() catch |err| return logFailErr("hookFastMetalKernelApply.allocVec", err);
    const out_list = sess.getVec(out_vec).?;
    for (0..n_outs) |i| {
        const handle = sess.allocSlot(out_tensors[i]) catch |err| return logFailErr("hookFastMetalKernelApply.allocSlot", err);
        out_list.append(std.heap.c_allocator, handle) catch |err| return logFailErr("hookFastMetalKernelApply.appendOut", err);
    }
    if (res.ctx != null and !isQsVec(res.*)) {
        _ = raw_mlx.mlx_vector_array_free(res.*);
    }
    res.* = out_vec;
    return 0;
}

pub fn hookReshape(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, shape: [*]const c_int, shape_num: usize) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookReshape.resolveTensor", err);
    if (shape_num > ext.types.MAX_DIMS) return logFail("hookReshape", "shape_num > MAX_DIMS");
    if (!src.isRowContiguous()) {
        src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookReshape.ensureContiguous", err);
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var infer_idx: ?usize = null;
    var prod: usize = 1;
    for (0..shape_num) |i| {
        if (shape[i] == -1) {
            if (infer_idx != null) return logFail("hookReshape", "multiple -1 dims");
            infer_idx = i;
        } else {
            if (shape[i] < 0) return logFail("hookReshape", "negative dim");
            dims[i] = std.math.cast(i32, shape[i]) orelse return logFail("hookReshape", "dim cast overflow");
            prod = std.math.mul(usize, prod, @intCast(dims[i])) catch |err| return logFailErr("hookReshape.mul", err);
        }
    }
    if (infer_idx) |ii| {
        if (prod == 0 or (src.elemCount() % prod) != 0) return logFail("hookReshape", "incompatible inferred dim");
        dims[ii] = std.math.cast(i32, src.elemCount() / prod) orelse return logFail("hookReshape", "inferred dim overflow");
    }
    const reshaped = src.reshape(dims[0..shape_num]) catch |err| return logFailErr("hookReshape.reshape", err);
    return assignSlot(sess, res, reshaped);
}

pub fn hookView(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, dtype: raw_mlx.mlx_dtype) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookView.resolveTensor", err);
    const dst_dt = toQsDType(dtype) catch |err| return logFailErr("hookView.toQsDType", err);
    if (!src.isRowContiguous()) {
        src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookView.ensureContiguous", err);
    }
    const src_bs = src.dtype.byteSize();
    const dst_bs = dst_dt.byteSize();
    if (src.ndim == 0) {
        if (src_bs != dst_bs) return logFail("hookView", "0d byteSize mismatch");
        var out = src;
        out.dtype = dst_dt;
        return assignSlot(sess, res, out);
    }
    const last_dim = std.math.cast(usize, src.shape[src.ndim - 1]) orelse return logFail("hookView", "last_dim cast overflow");
    const last_bytes = std.math.mul(usize, last_dim, src_bs) catch |err| return logFailErr("hookView.mul", err);
    if (dst_bs == 0 or (last_bytes % dst_bs) != 0) return logFail("hookView", "last_bytes not divisible by dst_bs");
    var dims = src.shape;
    dims[src.ndim - 1] = std.math.cast(i32, last_bytes / dst_bs) orelse return logFail("hookView", "new last_dim overflow");
    var out = ext.Tensor.initContiguous(src.mtl_buf, src.byte_offset, src.host_ptr, dims[0..src.ndim], dst_dt) catch |err| return logFailErr("hookView.initContiguous", err);
    out.inline_ptr = src.inline_ptr;
    out.patch_id = src.patch_id;
    out.patch_rel_offset = src.patch_rel_offset;
    return assignSlot(sess, res, out);
}

pub fn hookSqueeze(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookSqueeze.resolveTensor", err);
    var dst = src;
    var nd: u8 = 0;
    for (0..src.ndim) |i| {
        if (src.shape[i] != 1) {
            dst.shape[nd] = src.shape[i];
            dst.strides[nd] = src.strides[i];
            nd += 1;
        }
    }
    dst.ndim = nd;
    return assignSlot(sess, res, dst);
}

pub fn hookExpandDims(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, axis: c_int) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookExpandDims.resolveTensor", err);
    if (src.ndim >= ext.types.MAX_DIMS) return logFail("hookExpandDims", "ndim >= MAX_DIMS");
    const new_nd: i32 = @as(i32, src.ndim) + 1;
    const ax_i = if (axis < 0) axis + new_nd else axis;
    if (ax_i < 0 or ax_i >= new_nd) return logFail("hookExpandDims", "axis out of bounds");
    const ax: usize = @intCast(ax_i);
    var dst = src;
    dst.ndim = @intCast(new_nd);
    var si: usize = 0;
    for (0..dst.ndim) |i| {
        if (i == ax) {
            dst.shape[i] = 1;
            dst.strides[i] = if (si < src.ndim) src.strides[si] * @as(i64, src.shape[si]) else 1;
        } else {
            dst.shape[i] = src.shape[si];
            dst.strides[i] = src.strides[si];
            si += 1;
        }
    }
    return assignSlot(sess, res, dst);
}

pub fn hookSlice(
    res: *raw_mlx.mlx_array,
    a: raw_mlx.mlx_array,
    start: [*]const c_int,
    start_num: usize,
    stop: [*]const c_int,
    stop_num: usize,
    strides: [*]const c_int,
    strides_num: usize,
) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookSlice.resolveTensor", err);
    if (start_num != src.ndim or stop_num != src.ndim or strides_num != src.ndim) {
        return logFail("hookSlice", "start/stop/strides count != ndim");
    }
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var st_i: [ext.types.MAX_DIMS]i32 = @splat(0);
    var sp_i: [ext.types.MAX_DIMS]i32 = @splat(0);
    var is_empty = false;
    for (0..src.ndim) |i| {
        if (strides[i] != 1) return logFail("hookSlice", "stride != 1");
        var s0 = start[i];
        var s1 = stop[i];
        const dim_i = src.shape[i];
        if (s0 < 0) s0 += dim_i;
        if (s1 < 0) s1 += dim_i;
        s0 = std.math.clamp(s0, 0, dim_i);
        s1 = std.math.clamp(s1, s0, dim_i);
        st_i[i] = s0;
        sp_i[i] = s1;
        out_dims[i] = s1 - s0;
        if (out_dims[i] == 0) is_empty = true;
    }

    // Fast path 1: contiguous slice (zero-copy byte offset!).
    // A slice is row-contiguous iff `src` is row-contiguous AND no partial slice appears inside
    // any outer output dimension > 1.
    var is_contig = src.isRowContiguous();
    var seen_gt1_outer = false;
    var elem_off: usize = 0;
    for (0..src.ndim) |i| {
        if (src.strides[i] < 0) return logFail("hookSlice", "negative src stride");
        if (!is_empty) {
            const term = std.math.mul(usize, @intCast(st_i[i]), @intCast(src.strides[i])) catch |err| return logFailErr("hookSlice.offMul", err);
            elem_off = std.math.add(usize, elem_off, term) catch |err| return logFailErr("hookSlice.offAdd", err);
        }
        const is_partial = (st_i[i] != 0 or sp_i[i] != src.shape[i]);
        if (is_partial and seen_gt1_outer) {
            is_contig = false;
        }
        if (out_dims[i] > 1) seen_gt1_outer = true;
    }
    if (is_contig) {
        const delta_bytes = std.math.mul(usize, elem_off, src.dtype.byteSize()) catch |err| return logFailErr("hookSlice.deltaBytes", err);
        var view = ext.Tensor.initContiguous(
            src.mtl_buf,
            src.byte_offset + delta_bytes,
            if (src.host_ptr) |hp| hp + delta_bytes else null,
            out_dims[0..src.ndim],
            src.dtype,
        ) catch |err| return logFailErr("hookSlice.initContiguous", err);
        if (src.inline_ptr) |ip| {
            view.inline_ptr = @ptrFromInt(@intFromPtr(ip) + delta_bytes);
        }
        view.patch_id = src.patch_id;
        view.patch_rel_offset = src.patch_rel_offset + delta_bytes;
        return assignSlot(sess, res, view);
    }

    // Fast path 2: 3D row-contiguous batched draft-row slice `[B, q_start:q_stop, H]`.
    if (src.isRowContiguous() and src.inline_ptr == null and
        src.ndim == 3 and src.dtype == .bfloat16 and
        st_i[0] == 0 and sp_i[0] == src.shape[0] and st_i[2] == 0 and sp_i[2] == src.shape[2])
    {
        const dst = sess.allocArenaTensor(out_dims[0..3], .bfloat16) catch |err| return logFailErr("hookSlice.allocFast3d", err);
        ext.ops.stridedSliceCopyBf16(
            sess.ctx.dev,
            &sess.ctx.pipelines,
            sess.enc,
            src,
            dst,
            @intCast(src.shape[0]),
            @intCast(src.shape[1]),
            @intCast(st_i[1]),
            @intCast(out_dims[1]),
            @intCast(src.shape[2]),
        ) catch |err| return logFailErr("hookSlice.stridedSliceCopyBf16", err);
        return assignSlot(sess, res, dst);
    }

    // General path: materialize inline if needed, then strided copy kernel!
    const base_src = if (src.inline_ptr != null) (ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookSlice.ensureContigInline", err)) else src;
    var base_elem_off: usize = 0;
    if (!is_empty) {
        for (0..base_src.ndim) |i| {
            if (base_src.strides[i] < 0) return logFail("hookSlice", "negative base_src stride");
            const term = std.math.mul(usize, @intCast(st_i[i]), @intCast(base_src.strides[i])) catch |err| return logFailErr("hookSlice.baseOffMul", err);
            base_elem_off = std.math.add(usize, base_elem_off, term) catch |err| return logFailErr("hookSlice.baseOffAdd", err);
        }
    }
    const delta_bytes = std.math.mul(usize, base_elem_off, base_src.dtype.byteSize()) catch |err| return logFailErr("hookSlice.baseDeltaBytes", err);
    var strided_src = base_src;
    strided_src.byte_offset += delta_bytes;
    if (strided_src.host_ptr) |hp| strided_src.host_ptr = hp + delta_bytes;
    if (strided_src.patch_id != null) strided_src.patch_rel_offset += delta_bytes;
    for (0..base_src.ndim) |i| strided_src.shape[i] = out_dims[i];
    const dst = sess.allocArenaTensor(out_dims[0..base_src.ndim], base_src.dtype) catch |err| return logFailErr("hookSlice.allocGeneral", err);
    ext.ops.copyStrided(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, strided_src, dst) catch |err| return logFailErr("hookSlice.copyStrided", err);
    return assignSlot(sess, res, dst);
}

pub fn hookContiguous(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookContiguous.resolveTensor", err);
    if (src.isRowContiguous() and src.inline_ptr == null) return assignSlot(sess, res, src);
    const dst = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookContiguous.ensureContiguous", err);
    return assignSlot(sess, res, dst);
}

pub fn hookCopy(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    const src = resolveTensor(sess, a) catch |err| return logFailErr("hookCopy.resolveTensor", err);
    if (src.ndim == 0) {
        const src_1d = src.reshape(&.{1}) catch |err| return logFailErr("hookCopy.reshape1d", err);
        const dst_1d = sess.allocArenaTensor(&.{1}, src.dtype) catch |err| return logFailErr("hookCopy.alloc1d", err);
        ext.ops.copyStrided(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src_1d, dst_1d) catch |err| return logFailErr("hookCopy.copyStrided1d", err);
        const dst_0d = dst_1d.reshape(&.{}) catch |err| return logFailErr("hookCopy.reshape0d", err);
        return assignSlot(sess, res, dst_0d);
    }
    const dst = sess.allocArenaTensor(src.shapeSlice(), src.dtype) catch |err| return logFailErr("hookCopy.allocTensor", err);
    ext.ops.copyStrided(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src, dst) catch |err| return logFailErr("hookCopy.copyStrided", err);
    return assignSlot(sess, res, dst);
}

pub fn hookTakeAxis(res: *raw_mlx.mlx_array, table: raw_mlx.mlx_array, ids: raw_mlx.mlx_array, axis: c_int) ?c_int {
    const sess = tls_session orelse return null;
    if (axis != 0) return logFail("hookTakeAxis", "axis != 0");
    var tbl = resolveTensor(sess, table) catch |err| return logFailErr("hookTakeAxis.resolveTable", err);
    var id_t = resolveTensor(sess, ids) catch |err| return logFailErr("hookTakeAxis.resolveIds", err);
    if (tbl.ndim != 2) return logFail("hookTakeAxis", "table ndim != 2");
    if (@as(usize, id_t.ndim) + 1 > ext.types.MAX_DIMS) return logFail("hookTakeAxis", "out ndim > MAX_DIMS");
    if (!tbl.isRowContiguous()) tbl = ensureContiguousTensor(sess, tbl) catch |err| return logFailErr("hookTakeAxis.ensureContigTable", err);
    if (!id_t.isRowContiguous()) id_t = ensureContiguousTensor(sess, id_t) catch |err| return logFailErr("hookTakeAxis.ensureContigIds", err);
    if (id_t.dtype == .uint32) id_t.dtype = .int32;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..id_t.ndim) |i| out_dims[i] = id_t.shape[i];
    out_dims[id_t.ndim] = tbl.shape[1];
    const out_nd: usize = @as(usize, id_t.ndim) + 1;
    const dst = sess.allocArenaTensor(out_dims[0..out_nd], tbl.dtype) catch |err| return logFailErr("hookTakeAxis.allocTensor", err);
    ext.ops.embedTake(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, tbl, id_t, dst) catch |err| return logFailErr("hookTakeAxis.embedTake", err);
    return assignSlot(sess, res, dst);
}

pub fn hookTile(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, reps: [*]const c_int, reps_num: usize) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookTile.resolveTensor", err);
    if (reps_num != src.ndim) return logFail("hookTile", "reps_num != src.ndim");
    var tile_axis: ?usize = null;
    var rep_val: u32 = 1;
    var out_dims: [ext.types.MAX_DIMS]i32 = src.shape;
    for (0..src.ndim) |i| {
        if (reps[i] < 1) return logFail("hookTile", "rep < 1");
        if (reps[i] > 1) {
            if (tile_axis != null) return logFail("hookTile", "multiple tiled axes");
            tile_axis = i;
            rep_val = std.math.cast(u32, reps[i]) orelse return logFail("hookTile", "rep_val cast overflow");
            const rep_i32 = std.math.cast(i32, reps[i]) orelse return logFail("hookTile", "rep_i32 cast overflow");
            out_dims[i] = std.math.mul(i32, src.shape[i], rep_i32) catch |err| return logFailErr("hookTile.outDimMul", err);
        }
    }
    if (tile_axis == null) return assignSlot(sess, res, src);
    if (!src.isRowContiguous()) src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookTile.ensureContiguous", err);
    const ax = tile_axis.?;
    var outer: u32 = 1;
    for (0..ax) |i| {
        const d_u32 = std.math.cast(u32, src.shape[i]) orelse return logFail("hookTile", "outer dim cast overflow");
        outer = std.math.mul(u32, outer, d_u32) catch |err| return logFailErr("hookTile.outerMul", err);
    }
    var inner: u32 = 1;
    for (ax..src.ndim) |i| {
        const d_u32 = std.math.cast(u32, src.shape[i]) orelse return logFail("hookTile", "inner dim cast overflow");
        inner = std.math.mul(u32, inner, d_u32) catch |err| return logFailErr("hookTile.innerMul", err);
    }
    const dst = sess.allocArenaTensor(out_dims[0..src.ndim], src.dtype) catch |err| return logFailErr("hookTile.allocTensor", err);
    ext.ops.tileBf16(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src, dst, outer, inner, rep_val) catch |err| return logFailErr("hookTile.tileBf16", err);
    return assignSlot(sess, res, dst);
}

pub fn hookFastRmsNorm(res: *raw_mlx.mlx_array, x: raw_mlx.mlx_array, w: raw_mlx.mlx_array, eps: f32) ?c_int {
    const sess = tls_session orelse return null;
    var xt = resolveTensor(sess, x) catch |err| return logFailErr("hookFastRmsNorm.resolveX", err);
    if (!xt.isRowContiguous()) xt = ensureContiguousTensor(sess, xt) catch |err| return logFailErr("hookFastRmsNorm.ensureContigX", err);
    var wt: ?ext.Tensor = if (w.ctx != null) (resolveTensor(sess, w) catch |err| return logFailErr("hookFastRmsNorm.resolveW", err)) else null;
    if (wt) |w_val| {
        if (!w_val.isRowContiguous()) wt = ensureContiguousTensor(sess, w_val) catch |err| return logFailErr("hookFastRmsNorm.ensureContigW", err);
    }
    const dst = sess.allocArenaTensor(xt.shapeSlice(), xt.dtype) catch |err| return logFailErr("hookFastRmsNorm.allocTensor", err);
    ext.ops.rmsNorm(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, xt, wt, dst, eps) catch |err| return logFailErr("hookFastRmsNorm.rmsNorm", err);
    return assignSlot(sess, res, dst);
}

pub fn hookMatmul(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    var at = resolveTensor(sess, a) catch |err| return logFailErr("hookMatmul.resolveA", err);
    const bt = resolveTensor(sess, b) catch |err| return logFailErr("hookMatmul.resolveB", err);
    if (at.ndim < 2 or bt.ndim != 2) return logFail("hookMatmul", "unsupported ndim (need a>=2, b==2)");
    if (!at.isRowContiguous()) at = ensureContiguousTensor(sess, at) catch |err| return logFailErr("hookMatmul.ensureContigA", err);
    var out_dims = at.shape;
    out_dims[at.ndim - 1] = bt.shape[1];
    const dst = sess.allocArenaTensor(out_dims[0..at.ndim], at.dtype) catch |err| return logFailErr("hookMatmul.allocTensor", err);
    // Detect transposed 2D view `W^T` (`strides = [1, K]`, `K > 1`) -> use vectorized `bf16GemmNt`!
    if (bt.shape[0] > 1 and bt.strides[0] == 1 and bt.strides[1] == bt.shape[0]) {
        var w_nk = ext.Tensor.initContiguous(bt.mtl_buf, bt.byte_offset, bt.host_ptr, &.{ bt.shape[1], bt.shape[0] }, bt.dtype) catch |err| return logFailErr("hookMatmul.initContigNt", err);
        w_nk.patch_id = bt.patch_id;
        w_nk.patch_rel_offset = bt.patch_rel_offset;
        ext.ops.bf16GemmNt(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, at, w_nk, dst) catch |err| return logFailErr("hookMatmul.bf16GemmNt", err);
        sess.recordTrace("qs_bf16_gemm_nt", .{ 0, 0, 0 }, .{ 0, 0, 0 }, dst);
    } else {
        const b_rc = if (bt.isRowContiguous()) bt else (ensureContiguousTensor(sess, bt) catch |err| return logFailErr("hookMatmul.ensureContigB", err));
        ext.ops.bf16GemmNn(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, at, b_rc, dst) catch |err| return logFailErr("hookMatmul.bf16GemmNn", err);
        sess.recordTrace("qs_bf16_gemm_nn", .{ 0, 0, 0 }, .{ 0, 0, 0 }, dst);
    }
    return assignSlot(sess, res, dst);
}

pub fn hookQuantizedMatmul(
    res: *raw_mlx.mlx_array,
    x: raw_mlx.mlx_array,
    w: raw_mlx.mlx_array,
    scales: raw_mlx.mlx_array,
    biases: raw_mlx.mlx_array,
    transpose: bool,
    group_size: raw_mlx.mlx_optional_int,
    bits: raw_mlx.mlx_optional_int,
    mode: ?[*:0]const u8,
) ?c_int {
    const sess = tls_session orelse return null;
    if (mode) |m_str| {
        if (!std.mem.eql(u8, std.mem.span(m_str), "affine")) return logFail("hookQuantizedMatmul", "mode != affine");
    }
    const gs = if (group_size.has_value) group_size.value else 64;
    const b = if (bits.has_value) bits.value else 4;
    if (!transpose or gs != 64 or (b != 4 and b != 2)) {
        if (logEnabled()) {
            raw_kit.log.info("[quicksilver-fail] hookQuantizedMatmul: unsupported transpose={any} gs={d} bits={d}\n", .{ transpose, gs, b });
        }
        return -1;
    }
    var xt = resolveTensor(sess, x) catch |err| return logFailErr("hookQuantizedMatmul.resolveX", err);
    var wt = resolveTensor(sess, w) catch |err| return logFailErr("hookQuantizedMatmul.resolveW", err);
    var st = resolveTensor(sess, scales) catch |err| return logFailErr("hookQuantizedMatmul.resolveScales", err);
    var bt = resolveTensor(sess, biases) catch |err| return logFailErr("hookQuantizedMatmul.resolveBiases", err);
    if (xt.ndim < 2 or wt.ndim != 2) return logFail("hookQuantizedMatmul", "unsupported ndim");
    if (xt.dtype != .bfloat16 or st.dtype != .bfloat16 or bt.dtype != .bfloat16) {
        return logFail("hookQuantizedMatmul", "unsupported non-bf16 dtype");
    }
    if (!xt.isRowContiguous()) xt = ensureContiguousTensor(sess, xt) catch |err| return logFailErr("hookQuantizedMatmul.ensureContigX", err);
    if (!wt.isRowContiguous()) wt = ensureContiguousTensor(sess, wt) catch |err| return logFailErr("hookQuantizedMatmul.ensureContigW", err);
    if (!st.isRowContiguous()) st = ensureContiguousTensor(sess, st) catch |err| return logFailErr("hookQuantizedMatmul.ensureContigScales", err);
    if (!bt.isRowContiguous()) bt = ensureContiguousTensor(sess, bt) catch |err| return logFailErr("hookQuantizedMatmul.ensureContigBiases", err);
    var out_dims = xt.shape;
    out_dims[xt.ndim - 1] = wt.shape[0];
    const dst = sess.allocArenaTensor(out_dims[0..xt.ndim], xt.dtype) catch |err| return logFailErr("hookQuantizedMatmul.allocTensor", err);

    const bits_u: u32 = @intCast(b);
    const pack_u: u32 = 32 / bits_u;
    const N_u: u32 = @intCast(wt.shape[0]);
    const K_u: u32 = @as(u32, @intCast(wt.shape[1])) * pack_u;
    const M_u: u32 = if (K_u > 0) @intCast(xt.elemCount() / K_u) else 0;
    const scratch_bytes = qs.mlx_nax_qmm.scratchBytesNeeded(
        sess.ctx.dev,
        M_u,
        N_u,
        K_u,
        bits_u,
        xt.byte_offset,
        wt.byte_offset,
        st.byte_offset,
    );
    var scratch_opt: ?ext.Tensor = null;
    if (scratch_bytes > 0) {
        const s_len = std.math.cast(i32, scratch_bytes) orelse return logFail("hookQuantizedMatmul", "scratch size overflow");
        scratch_opt = sess.allocArenaTensor(&.{s_len}, .uint8) catch |err| return logFailErr("hookQuantizedMatmul.allocScratch", err);
    }
    if (b == 4) {
        ext.ops.q4G64GemmWithScratch(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, xt, wt, st, bt, dst, scratch_opt) catch |err| return logFailErr("hookQuantizedMatmul.q4G64GemmWithScratch", err);
    } else {
        ext.ops.q2G64GemmWithScratch(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, xt, wt, st, bt, dst, scratch_opt) catch |err| return logFailErr("hookQuantizedMatmul.q2G64GemmWithScratch", err);
    }
    return assignSlot(sess, res, dst);
}

pub fn hookConcatenateAxis(res: *raw_mlx.mlx_array, arrays: raw_mlx.mlx_vector_array, axis: c_int) ?c_int {
    const sess = tls_session orelse return null;
    const alloc = std.heap.c_allocator;
    const n: usize = if (sess.getVec(arrays)) |list|
        list.items.len
    else blk_ext: {
        if (isQsVec(arrays) or arrays.ctx == null) return logFail("hookConcatenateAxis", "invalid arrays vec");
        break :blk_ext raw_mlx.mlx_vector_array_size(arrays);
    };
    if (n == 0) return logFail("hookConcatenateAxis", "empty arrays vec");
    const ts = alloc.alloc(ext.Tensor, n) catch |err| return logFailErr("hookConcatenateAxis.allocTs", err);
    defer alloc.free(ts);

    if (sess.getVec(arrays)) |list| {
        for (list.items, 0..) |a, i| {
            var it = resolveTensor(sess, a) catch |err| return logFailErr("hookConcatenateAxis.resolveIn", err);
            if (!it.isRowContiguous()) it = ensureContiguousTensor(sess, it) catch |err| return logFailErr("hookConcatenateAxis.ensureContigIn", err);
            ts[i] = it;
        }
    } else {
        for (0..n) |i| {
            var elem = raw_mlx.mlx_array_new();
            defer _ = raw_mlx.mlx_array_free(elem);
            if (raw_mlx.mlx_vector_array_get(&elem, arrays, i) != 0) return logFail("hookConcatenateAxis", "raw mlx_vector_array_get failed");
            var it = resolveTensor(sess, elem) catch |err| return logFailErr("hookConcatenateAxis.resolveExtIn", err);
            if (!it.isRowContiguous()) it = ensureContiguousTensor(sess, it) catch |err| return logFailErr("hookConcatenateAxis.ensureContigExtIn", err);
            ts[i] = it;
        }
    }
    if (n == 1) return assignSlot(sess, res, ts[0]);
    const nd: i32 = @intCast(ts[0].ndim);
    const ax_i = if (axis < 0) axis + nd else axis;
    if (ax_i < 0 or ax_i >= nd) return logFail("hookConcatenateAxis", "axis out of bounds");
    const ax: usize = @intCast(ax_i);
    var cur = ts[0];
    for (1..n) |i| {
        const nxt = ts[i];
        if (nxt.ndim != cur.ndim or nxt.dtype != cur.dtype) return logFail("hookConcatenateAxis", "ndim or dtype mismatch");
        for (0..cur.ndim) |d| {
            if (d != ax and nxt.shape[d] != cur.shape[d]) return logFail("hookConcatenateAxis", "shape mismatch on non-concat axis");
        }
        var outer: u32 = 1;
        for (0..ax) |d| {
            const d_u32 = std.math.cast(u32, cur.shape[d]) orelse return logFail("hookConcatenateAxis", "outer dim cast overflow");
            outer = std.math.mul(u32, outer, d_u32) catch |err| return logFailErr("hookConcatenateAxis.outerMul", err);
        }
        var inner: u32 = 1;
        for (ax + 1..cur.ndim) |d| {
            const d_u32 = std.math.cast(u32, cur.shape[d]) orelse return logFail("hookConcatenateAxis", "inner dim cast overflow");
            inner = std.math.mul(u32, inner, d_u32) catch |err| return logFailErr("hookConcatenateAxis.innerMul", err);
        }
        var out_dims = cur.shape;
        out_dims[ax] = std.math.add(i32, cur.shape[ax], nxt.shape[ax]) catch |err| return logFailErr("hookConcatenateAxis.outDimAdd", err);
        const cur_ax = std.math.cast(u32, cur.shape[ax]) orelse return logFail("hookConcatenateAxis", "cur_ax cast overflow");
        const nxt_ax = std.math.cast(u32, nxt.shape[ax]) orelse return logFail("hookConcatenateAxis", "nxt_ax cast overflow");
        const out_t = sess.allocArenaTensor(out_dims[0..cur.ndim], cur.dtype) catch |err| return logFailErr("hookConcatenateAxis.allocTensor", err);
        ext.ops.concatAxis2(
            sess.ctx.dev,
            &sess.ctx.pipelines,
            sess.enc,
            cur,
            nxt,
            out_t,
            outer,
            cur_ax,
            nxt_ax,
            inner,
        ) catch |err| return logFailErr("hookConcatenateAxis.concatAxis2", err);
        cur = out_t;
    }
    return assignSlot(sess, res, cur);
}

pub fn hookAstype(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, dtype: raw_mlx.mlx_dtype) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookAstype.resolveTensor", err);
    const dt = toQsDType(dtype) catch |err| return logFailErr("hookAstype.toQsDType", err);
    if (src.dtype == dt) return assignSlot(sess, res, src);
    if (!src.isRowContiguous()) src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookAstype.ensureContiguous", err);
    const dst = sess.allocArenaTensor(src.shapeSlice(), dt) catch |err| return logFailErr("hookAstype.allocTensor", err);
    ext.ops.cast(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src, dst) catch |err| return logFailErr("hookAstype.cast", err);
    return assignSlot(sess, res, dst);
}

pub fn hookZeros(res: *raw_mlx.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: raw_mlx.mlx_dtype) ?c_int {
    const sess = tls_session orelse return null;
    if (shape_num > ext.types.MAX_DIMS) return logFail("hookZeros", "shape_num > MAX_DIMS");
    const dt = toQsDType(dtype) catch |err| return logFailErr("hookZeros.toQsDType", err);
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..shape_num) |i| {
        dims[i] = std.math.cast(i32, shape[i]) orelse return logFail("hookZeros", "dim cast overflow");
        if (dims[i] < 0) return logFail("hookZeros", "negative dim");
    }
    const dst = sess.allocArenaTensor(dims[0..shape_num], dt) catch |err| return logFailErr("hookZeros.allocTensor", err);
    ext.ops.fillAny(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, dst, 0.0) catch |err| return logFailErr("hookZeros.fillAny", err);
    return assignSlot(sess, res, dst);
}

pub fn hookAdd(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array) ?c_int {
    return hookElemwise(res, a, b, .add);
}

pub fn hookSubtract(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array) ?c_int {
    return hookElemwise(res, a, b, .sub);
}

pub fn hookMultiply(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array) ?c_int {
    return hookElemwise(res, a, b, .mul);
}

pub fn hookDivide(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array) ?c_int {
    return hookElemwise(res, a, b, .div);
}

fn hookElemwise(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, b: raw_mlx.mlx_array, comptime op: ext.ops.ElemOp) ?c_int {
    const tag = "hookElemwise." ++ @tagName(op);
    const sess = tls_session orelse return null;
    const at = resolveTensor(sess, a) catch |err| return logFailErr(tag ++ ".resolveA", err);
    const bt = resolveTensor(sess, b) catch |err| return logFailErr(tag ++ ".resolveB", err);
    const out_nd: usize = @max(at.ndim, bt.ndim);
    if (out_nd == 0 or out_nd > ext.types.MAX_DIMS) return logFail(tag, "out_nd == 0 or > MAX_DIMS");
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
    for (0..out_nd) |i| {
        const da: i32 = if (i + at.ndim >= out_nd) at.shape[i + at.ndim - out_nd] else 1;
        const db: i32 = if (i + bt.ndim >= out_nd) bt.shape[i + bt.ndim - out_nd] else 1;
        if (da == db) {
            out_dims[i] = da;
        } else if (da == 1) {
            out_dims[i] = db;
        } else if (db == 1) {
            out_dims[i] = da;
        } else {
            return logFail(tag, "broadcast shape mismatch");
        }
    }
    const dst = sess.allocArenaTensor(out_dims[0..out_nd], at.dtype) catch |err| return logFailErr(tag ++ ".allocTensor", err);
    ext.ops.elemwiseBroadcast(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, at, bt, dst, op) catch |err| return logFailErr(tag ++ ".elemwiseBroadcast", err);
    return assignSlot(sess, res, dst);
}

pub fn hookSigmoid(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookSigmoid.resolveTensor", err);
    if (!src.isRowContiguous()) src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookSigmoid.ensureContiguous", err);
    const dst = sess.allocArenaTensor(src.shapeSlice(), src.dtype) catch |err| return logFailErr("hookSigmoid.allocTensor", err);
    ext.ops.sigmoid(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src, dst) catch |err| return logFailErr("hookSigmoid.sigmoid", err);
    return assignSlot(sess, res, dst);
}

pub fn hookArgmaxAxis(res: *raw_mlx.mlx_array, a: raw_mlx.mlx_array, axis: c_int, keepdims: bool) ?c_int {
    const sess = tls_session orelse return null;
    var src = resolveTensor(sess, a) catch |err| return logFailErr("hookArgmaxAxis.resolveTensor", err);
    if (src.ndim == 0) return logFail("hookArgmaxAxis", "0d input");
    const ax_i = if (axis < 0) axis + @as(c_int, src.ndim) else axis;
    if (ax_i != @as(c_int, src.ndim) - 1) return logFail("hookArgmaxAxis", "axis != last dim");
    if (!src.isRowContiguous()) src = ensureContiguousTensor(sess, src) catch |err| return logFailErr("hookArgmaxAxis.ensureContiguous", err);
    const V = src.shape[src.ndim - 1];
    if (V <= 0) return logFail("hookArgmaxAxis", "V <= 0");
    const B: i32 = std.math.cast(i32, src.elemCount() / @as(usize, @intCast(V))) orelse return logFail("hookArgmaxAxis", "B cast overflow");
    const src_2d = src.reshape(&.{ B, V }) catch |err| return logFailErr("hookArgmaxAxis.reshape", err);
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd: usize = if (keepdims) src.ndim else src.ndim - 1;
    for (0..src.ndim - 1) |i| out_dims[i] = src.shape[i];
    if (keepdims) out_dims[src.ndim - 1] = 1;
    const dst_i32 = sess.allocArenaTensor(out_dims[0..out_nd], .int32) catch |err| return logFailErr("hookArgmaxAxis.allocDst", err);
    const vals_f32 = sess.allocArenaTensor(&.{B}, .float32) catch |err| return logFailErr("hookArgmaxAxis.allocVals", err);
    ext.llm.greedyArgmax(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, src_2d, dst_i32, vals_f32) catch |err| return logFailErr("hookArgmaxAxis.greedyArgmax", err);
    var dst_u32 = dst_i32;
    dst_u32.dtype = .uint32;
    return assignSlot(sess, res, dst_u32);
}

pub fn hookFastSdpa(
    res: *raw_mlx.mlx_array,
    q: raw_mlx.mlx_array,
    k: raw_mlx.mlx_array,
    v: raw_mlx.mlx_array,
    scale: f32,
    mask_mode: ?[*:0]const u8,
) ?c_int {
    const sess = tls_session orelse return null;
    var qt = resolveTensor(sess, q) catch |err| return logFailErr("hookFastSdpa.resolveQ", err);
    var kt = resolveTensor(sess, k) catch |err| return logFailErr("hookFastSdpa.resolveK", err);
    var vt = resolveTensor(sess, v) catch |err| return logFailErr("hookFastSdpa.resolveV", err);
    if (qt.ndim != 4 or kt.ndim != 4 or vt.ndim != 4) return logFail("hookFastSdpa", "ndim != 4");
    if (!qt.isRowContiguous()) qt = ensureContiguousTensor(sess, qt) catch |err| return logFailErr("hookFastSdpa.ensureContigQ", err);
    const kv_d = kt.shape[3];
    const kv_strided_ok = struct {
        fn check(t: ext.Tensor, d: i32) bool {
            if (t.strides[3] != 1) return false;
            if (t.strides[0] < 0 or t.strides[1] < 0 or t.strides[2] < 0) return false;
            if (d == 256) {
                if ((t.byte_offset & 7) != 0) return false;
                if ((t.strides[0] & 3) != 0 or (t.strides[1] & 3) != 0 or (t.strides[2] & 3) != 0) return false;
            }
            return true;
        }
    }.check;
    if (!kv_strided_ok(kt, kv_d)) kt = ensureContiguousTensor(sess, kt) catch |err| return logFailErr("hookFastSdpa.ensureContigK", err);
    if (!kv_strided_ok(vt, kv_d)) vt = ensureContiguousTensor(sess, vt) catch |err| return logFailErr("hookFastSdpa.ensureContigV", err);
    const is_causal = if (mask_mode) |mm| blk_mm: {
        const s = std.mem.span(mm);
        if (s.len == 0) break :blk_mm false;
        if (std.mem.eql(u8, s, "causal")) break :blk_mm true;
        return logFail("hookFastSdpa", "unsupported mask_mode");
    } else false;
    const sk = std.math.cast(u32, kt.shape[2]) orelse return logFail("hookFastSdpa", "sk cast overflow");
    const sq = std.math.cast(u32, qt.shape[2]) orelse return logFail("hookFastSdpa", "sq cast overflow");
    if (is_causal and sk < sq) return logFail("hookFastSdpa", "causal sk < sq");
    const causal_off: u32 = if (is_causal) sk - sq else 0;
    const dst = sess.allocArenaTensor(qt.shapeSlice(), qt.dtype) catch |err| return logFailErr("hookFastSdpa.allocTensor", err);
    const n_splits: u32 = if (sk > 64) @min(@as(u32, 64), (sk + 63) / 64) else 1;
    if (n_splits > 1) {
        const b_i: i32 = qt.shape[0];
        const hq_i: i32 = qt.shape[1];
        const sq_i: i32 = qt.shape[2];
        const d_i: i32 = qt.shape[3];
        const ns_i: i32 = @intCast(n_splits);
        const pm = sess.allocArenaTensor(&.{ b_i * hq_i, sq_i, ns_i }, .float32) catch |err| return logFailErr("hookFastSdpa.allocPm", err);
        const pl = sess.allocArenaTensor(&.{ b_i * hq_i, sq_i, ns_i }, .float32) catch |err| return logFailErr("hookFastSdpa.allocPl", err);
        const po = sess.allocArenaTensor(&.{ b_i * hq_i, sq_i, ns_i, d_i }, .float32) catch |err| return logFailErr("hookFastSdpa.allocPo", err);
        ext.ops.denseSdpaSplitKBf16(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, qt, kt, vt, pm, pl, po, dst, scale, is_causal, causal_off, n_splits) catch |err| return logFailErr("hookFastSdpa.denseSdpaSplitKBf16", err);
    } else {
        ext.ops.denseSdpaBf16(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, qt, kt, vt, dst, scale, is_causal, causal_off) catch |err| return logFailErr("hookFastSdpa.denseSdpaBf16", err);
    }
    return assignSlot(sess, res, dst);
}

/// High-level `ext.llm` MoE router hook (`logits [..., E]` bf16 -> `inds [..., K]` i32, `scores [..., K]` dt).
pub fn hookMoeRouteTopK(
    logits: raw_mlx.mlx_array,
    k: c_int,
    dt: raw_mlx.mlx_dtype,
) ?struct { inds: raw_mlx.mlx_array, scores: raw_mlx.mlx_array } {
    const sess = tls_session orelse return null;
    if (k <= 0 or k > 16) return null;
    var lt = resolveTensor(sess, logits) catch return null;
    if (lt.ndim < 2 or lt.dtype != .bfloat16) return null;
    if (!lt.isRowContiguous()) lt = ensureContiguousTensor(sess, lt) catch return null;

    const E = lt.shape[lt.ndim - 1];
    if (E <= 0 or E > 512) return null;
    const M: i32 = std.math.cast(i32, lt.elemCount() / @as(usize, @intCast(E))) orelse return null;
    const lt_2d = lt.reshape(&.{ M, E }) catch return null;

    const want_dt = toQsDType(dt) catch return null;
    const direct_dt: ext.DType = if (want_dt == .bfloat16) .bfloat16 else .float32;
    var out_dims = lt.shape;
    out_dims[lt.ndim - 1] = @intCast(k);
    const out_ids = sess.allocArenaTensor(out_dims[0..lt.ndim], .int32) catch return null;
    const out_w_direct = sess.allocArenaTensor(out_dims[0..lt.ndim], direct_dt) catch return null;

    ext.llm.moeRouteTopK(
        sess.ctx.dev,
        &sess.ctx.pipelines,
        sess.enc,
        lt_2d,
        null,
        out_ids,
        out_w_direct,
        .{ .top_k = @intCast(k), .use_sigmoid = false, .renorm = true, .route_scale = 1.0 },
    ) catch return null;

    const out_scores = if (want_dt == direct_dt) out_w_direct else blk_c: {
        const cast_t = sess.allocArenaTensor(out_dims[0..lt.ndim], want_dt) catch return null;
        ext.ops.cast(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, out_w_direct, cast_t) catch return null;
        break :blk_c cast_t;
    };

    var out_ids_u32 = out_ids;
    out_ids_u32.dtype = .uint32;
    const ids_h = sess.allocSlot(out_ids_u32) catch return null;
    const sc_h = sess.allocSlot(out_scores) catch return null;
    return .{ .inds = ids_h, .scores = sc_h };
}

/// High-level `ext.llm` fused joined SwiGLU (`gate_up [..., 2*I]` bf16 -> `out [..., I]` bf16).
pub fn hookFusedSwigluJoined(gate_up: raw_mlx.mlx_array) ?raw_mlx.mlx_array {
    const sess = tls_session orelse return null;
    var gu = resolveTensor(sess, gate_up) catch return null;
    if (gu.ndim == 0 or gu.dtype != .bfloat16) return null;
    if (!gu.isRowContiguous()) gu = ensureContiguousTensor(sess, gu) catch return null;
    const two_i = gu.shape[gu.ndim - 1];
    if (two_i <= 0 or (two_i & 1) != 0) return null;
    var out_dims = gu.shape;
    out_dims[gu.ndim - 1] = @divExact(two_i, 2);
    const dst = sess.allocArenaTensor(out_dims[0..gu.ndim], .bfloat16) catch return null;
    ext.llm.fusedSwiglu(sess.ctx.dev, &sess.ctx.pipelines, sess.enc, gu, dst) catch return null;
    return sess.allocSlot(dst) catch null;
}
