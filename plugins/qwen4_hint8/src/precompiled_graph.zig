//! Dynamic MLX Metal Precompiled Graph (`mlx_precompiled_graph*`) integration for qwen4_hint8.
//!
//! Resolves the 6 base `mlx_precompiled_graph*` C ABI symbols (plus optional 7th
//! `mlx_precompiled_graph_run_lazy`) at runtime via `dlsym` so the plugin keeps zero ABI
//! breakage on older `mlx-serve` hosts that do not yet export them.
//!
//! Environment controls:
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH=1`: enable inter-QSA segment precompiled graphs (solo B=1, default OFF).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH=1`: enable inter-QSA segment precompiled graphs (batched B>=2, default OFF).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_DFLASH2=1`: enable DFlash2 draft model precompiled graphs (`B=1` & `B=64`, default OFF).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_LAZY=0|1`: enable coalesced-CB lazy replay (`mlx_precompiled_graph_run_lazy`, default ON whenever exported).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_HYBRID_KICK=1`: run Segment 0 eagerly via `runIntoBuf(..., true)` to wake GPU early while keeping Segments 1..N coalesced via `runLazyIntoBuf` (default OFF).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BRANCH_TREE=1`: allow solo `B=1` branching-tree verify (`!is_linear` with PLE) to execute inside `PrecompiledGraph` via `pleDilatedConvAddTree` (default OFF).
//! - `MLX_SERVE_QWEN4_PG_DENSE_1GRAPH=1`: enable 1-graph 40-layer dense verify precompiled graph (both solo `B=1` and batched `B>=2`, default OFF).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_EARLY_KICK=<int>`: early CB kick op threshold (`0..4096`, default `0`).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_FUSION=1`: allow MLX elementwise fusion during capture (default `0` for 0-ULP parity).
//! - `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_LOG=1`: log per-segment capture stats (ops, arena bytes, inputs/outputs, ms).

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const metal_launch = kit.metal_launch;
const qs_b = kit.quicksilver_bridge;

pub const MlxPrecompiledGraph = extern struct {
    ctx: ?*anyopaque = null,
};

pub const Stats = struct {
    num_ops: usize = 0,
    arena_bytes: usize = 0,
    num_inputs: usize = 0,
    num_outputs: usize = 0,
};

const NewFn = *const fn () callconv(.c) MlxPrecompiledGraph;
const FreeFn = *const fn (MlxPrecompiledGraph) callconv(.c) c_int;
const CompileFn = *const fn (
    *MlxPrecompiledGraph,
    mlx.mlx_closure,
    mlx.mlx_vector_array,
    mlx.mlx_stream,
    bool,
    bool,
) callconv(.c) c_int;
const RunFn = *const fn (
    *mlx.mlx_vector_array,
    MlxPrecompiledGraph,
    mlx.mlx_vector_array,
    bool,
) callconv(.c) c_int;
const RunIntoFn = *const fn (
    MlxPrecompiledGraph,
    mlx.mlx_vector_array,
    mlx.mlx_vector_array,
    bool,
) callconv(.c) c_int;
const RunLazyFn = *const fn (
    *mlx.mlx_vector_array,
    MlxPrecompiledGraph,
    mlx.mlx_vector_array,
) callconv(.c) c_int;
const StatsFn = *const fn (
    MlxPrecompiledGraph,
    *usize,
    *usize,
    *usize,
    *usize,
) callconv(.c) c_int;

const Symbols = struct {
    new_fn: NewFn,
    free_fn: FreeFn,
    compile_fn: CompileFn,
    run_fn: RunFn,
    run_into_fn: ?RunIntoFn = null,
    stats_fn: StatsFn,
    run_lazy_fn: ?RunLazyFn = null,
};

pub const max_early_kick_ops: c_int = 4096;

var g_sym_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_sym_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=unavailable, 2=available
var g_syms: Symbols = undefined;

var g_enabled_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_batch_enabled_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_df2_enabled_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_lazy_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_hybrid_kick_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_branch_tree_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_dense_1graph_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_early_kick_flag: std.atomic.Value(i32) = .init(-1); // -1=unset, 0..4096
var g_batch_min_hits_flag: std.atomic.Value(i32) = .init(-1); // -1=unset, 1..4096 (default 6)
var g_fusion_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_log_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on

pub fn parseBoolEnv(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
}

pub fn parseBoolEnvDefaultOn(raw_opt: ?[]const u8) bool {
    const raw = raw_opt orelse return true;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return true;
    return !(std.mem.eql(u8, trimmed, "0") or std.ascii.eqlIgnoreCase(trimmed, "false"));
}

pub fn parseEarlyKick(raw_opt: ?[]const u8) c_int {
    const raw = raw_opt orelse return 0;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return 0;
    const parsed = std.fmt.parseInt(i64, trimmed, 10) catch return 0;
    if (parsed <= 0) return 0;
    if (parsed >= max_early_kick_ops) return max_early_kick_ops;
    return @intCast(parsed);
}

pub const has_native_graph: bool = kit.has_quicksilver and @hasDecl(kit.qs.mlx, "NativeGraph");
pub const has_native_direct: bool = kit.has_quicksilver and @hasDecl(kit.qs.mlx, "NativeDirectSession");

fn parseEnvOptBool(name: [*:0]const u8) ?bool {
    const raw = std.c.getenv(name) orelse return null;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (trimmed.len == 0) return null;
    if (std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true")) return true;
    if (std.mem.eql(u8, trimmed, "0") or std.ascii.eqlIgnoreCase(trimmed, "false")) return false;
    return null;
}

pub fn isEnabled() bool {
    if (kit.zeroMlxEnabled()) {
        const cached_z = g_enabled_flag.load(.monotonic);
        if (cached_z != 0) return cached_z == 2;
        if (parseEnvOptBool("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH")) |explicit| {
            g_enabled_flag.store(if (explicit) 2 else 1, .monotonic);
            return explicit;
        }
        // Under ZERO_MLX=1, auto-engage wave-scheduled NativeGraph replay by default
        // (explicit `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH=0` still disables it above).
        const auto_on = isAvailableFor(.trunk);
        g_enabled_flag.store(if (auto_on) 2 else 1, .monotonic);
        return auto_on;
    }
    if (qs_b.enabledTrunk()) return true;
    const cached = g_enabled_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_enabled_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isEnabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setOverrideForTest(prev);`.
pub fn setOverrideForTest(val: u8) u8 {
    return g_enabled_flag.swap(val, .monotonic);
}

pub fn isBatchEnabled() bool {
    if (kit.zeroMlxEnabled()) {
        const cached_z = g_batch_enabled_flag.load(.monotonic);
        if (cached_z != 0) return cached_z == 2;
        if (parseEnvOptBool("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH")) |explicit| {
            g_batch_enabled_flag.store(if (explicit) 2 else 1, .monotonic);
            return explicit;
        }
        // Under ZERO_MLX=1, auto-engage wave-scheduled NativeGraph replay by default
        // (explicit `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH=0` still disables it above).
        const auto_on = isAvailableFor(.trunk);
        g_batch_enabled_flag.store(if (auto_on) 2 else 1, .monotonic);
        return auto_on;
    }
    if (qs_b.enabledTrunk()) return true;
    const cached = g_batch_enabled_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_batch_enabled_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isBatchEnabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setBatchOverrideForTest(prev);`.
pub fn setBatchOverrideForTest(val: u8) u8 {
    return g_batch_enabled_flag.swap(val, .monotonic);
}

pub fn isDflash2Enabled() bool {
    if (kit.zeroMlxEnabled()) {
        const cached_z = g_df2_enabled_flag.load(.monotonic);
        if (cached_z != 0) return cached_z == 2;
        if (parseEnvOptBool("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_DFLASH2")) |explicit| {
            g_df2_enabled_flag.store(if (explicit) 2 else 1, .monotonic);
            return explicit;
        }
        const auto_on = isAvailableFor(.df2) and
            ((parseEnvOptBool("MLX_SERVE_QWEN4_QUICKSILVER") orelse false) or
                (parseEnvOptBool("MLX_SERVE_QWEN4_QUICKSILVER_DF2") orelse false));
        g_df2_enabled_flag.store(if (auto_on) 2 else 1, .monotonic);
        return auto_on;
    }
    if (qs_b.enabledDf2()) return true;
    const cached = g_df2_enabled_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_DFLASH2")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_df2_enabled_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isDflash2Enabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setDflash2OverrideForTest(prev);`.
pub fn setDflash2OverrideForTest(val: u8) u8 {
    return g_df2_enabled_flag.swap(val, .monotonic);
}

pub fn isLazyEnabled() bool {
    const cached = g_lazy_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_LAZY")) |raw|
        parseBoolEnvDefaultOn(std.mem.span(raw))
    else
        true;
    g_lazy_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isLazyEnabled()` / `isLazyAvailable()` env gate for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setLazyOverrideForTest(prev);`.
pub fn setLazyOverrideForTest(val: u8) u8 {
    return g_lazy_flag.swap(val, .monotonic);
}

pub fn isHybridKickEnabled() bool {
    const cached = g_hybrid_kick_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_HYBRID_KICK")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_hybrid_kick_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isHybridKickEnabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setHybridKickOverrideForTest(prev);`.
pub fn setHybridKickOverrideForTest(val: u8) u8 {
    return g_hybrid_kick_flag.swap(val, .monotonic);
}

pub fn isBranchTreeEnabled() bool {
    const cached = g_branch_tree_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BRANCH_TREE")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_branch_tree_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isBranchTreeEnabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setBranchTreeOverrideForTest(prev);`.
pub fn setBranchTreeOverrideForTest(val: u8) u8 {
    return g_branch_tree_flag.swap(val, .monotonic);
}

pub fn isDense1GraphEnabled() bool {
    const cached = g_dense_1graph_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PG_DENSE_1GRAPH")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_dense_1graph_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Overrides `isDense1GraphEnabled()` for unit/GPU tests (`0`=unset, `1`=force off, `2`=force on).
/// Returns the previous cached state for `defer _ = setDense1GraphOverrideForTest(prev);`.
pub fn setDense1GraphOverrideForTest(val: u8) u8 {
    return g_dense_1graph_flag.swap(val, .monotonic);
}

pub fn earlyKickOps() c_int {
    const cached = g_early_kick_flag.load(.monotonic);
    if (cached >= 0) return @intCast(cached);
    const val: c_int = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_EARLY_KICK")) |raw|
        parseEarlyKick(std.mem.span(raw))
    else
        0;
    g_early_kick_flag.store(@intCast(val), .monotonic);
    return val;
}

/// Minimum number of hits on a batched `(B, W, ...)` shape before capturing a PrecompiledGraph
/// (`MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH_MIN_HITS`, default `6`). Prevents tail-drain single-use
/// batch sizes (`B=63..2`) from wasting capture time while compiling steady-state `B=64` once.
pub fn batchMinHits() u32 {
    const cached = g_batch_min_hits_flag.load(.monotonic);
    if (cached > 0) return @intCast(cached);
    var val: i32 = 6;
    if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH_MIN_HITS")) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.fmt.parseInt(i64, trimmed, 10)) |parsed| {
            if (parsed <= 1) {
                val = 1;
            } else if (parsed >= 4096) {
                val = 4096;
            } else {
                val = @intCast(parsed);
            }
        } else |_| {}
    }
    g_batch_min_hits_flag.store(val, .monotonic);
    return @intCast(val);
}

pub fn setBatchMinHitsOverrideForTest(val: i32) i32 {
    return g_batch_min_hits_flag.swap(val, .monotonic);
}

pub fn allowFusion() bool {
    const cached = g_fusion_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_FUSION")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_fusion_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

pub fn logEnabled() bool {
    const cached = g_log_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_LOG")) |raw|
        parseBoolEnv(std.mem.span(raw))
    else
        false;
    g_log_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

fn lookupMacSym(name: [*:0]const u8) ?*anyopaque {
    if (comptime builtin.os.tag != .macos) return null;
    if (std.c.dlopen(null, .{ .LAZY = true })) |h| {
        defer _ = std.c.dlclose(h);
        if (std.c.dlsym(h, name)) |sym| return sym;
    }
    if (std.c.dlopen("libmlxc.dylib", .{ .LAZY = true, .NOLOAD = true })) |h| {
        defer _ = std.c.dlclose(h);
        if (std.c.dlsym(h, name)) |sym| return sym;
    }
    return null;
}

fn getSymbols() ?*const Symbols {
    // Under Zero-MLX, never dlopen libmlxc or touch host libmlx precompiled-graph hooks.
    if (kit.zeroMlxEnabled()) return null;
    const st = g_sym_state.load(.acquire);
    if (st == 2) return &g_syms;
    if (st == 1) return null;

    _ = std.c.pthread_mutex_lock(&g_sym_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_sym_mu);

    const st2 = g_sym_state.load(.acquire);
    if (st2 == 2) return &g_syms;
    if (st2 == 1) return null;

    const p_new = lookupMacSym("mlx_precompiled_graph_new");
    const p_free = lookupMacSym("mlx_precompiled_graph_free");
    const p_compile = lookupMacSym("mlx_precompile_graph");
    const p_run = lookupMacSym("mlx_precompiled_graph_run");
    const p_run_into = lookupMacSym("mlx_precompiled_graph_run_into");
    const p_stats = lookupMacSym("mlx_precompiled_graph_stats");
    const p_run_lazy = lookupMacSym("mlx_precompiled_graph_run_lazy");

    if (p_new != null and p_free != null and p_compile != null and
        p_run != null and p_stats != null)
    {
        g_syms = .{
            .new_fn = @ptrCast(@alignCast(p_new.?)),
            .free_fn = @ptrCast(@alignCast(p_free.?)),
            .compile_fn = @ptrCast(@alignCast(p_compile.?)),
            .run_fn = @ptrCast(@alignCast(p_run.?)),
            .run_into_fn = if (p_run_into) |pri| @ptrCast(@alignCast(pri)) else null,
            .stats_fn = @ptrCast(@alignCast(p_stats.?)),
            .run_lazy_fn = if (p_run_lazy) |pl| @ptrCast(@alignCast(pl)) else null,
        };
        g_sym_state.store(2, .release);
        return &g_syms;
    }

    g_sym_state.store(1, .release);
    return null;
}

pub const GraphKind = enum {
    generic,
    df2,
    trunk,
};

fn qsActiveFor(kind: GraphKind) bool {
    return switch (kind) {
        .generic => qs_b.enabledAll(),
        .df2 => qs_b.enabledDf2(),
        .trunk => qs_b.enabledTrunk(),
    };
}

/// Returns true iff native Zero-MLX Quicksilver graph/direct execution is available for `kind`
/// (when `kit.zeroMlxEnabled()`), OR legacy Quicksilver bridge / `mlx_precompiled_graph*` symbols are resolved.
pub fn isAvailableFor(kind: GraphKind) bool {
    if (kit.zeroMlxEnabled()) {
        return switch (kind) {
            .trunk => has_native_graph or (has_native_direct and qs_b.directEnabled()),
            .df2, .generic => has_native_graph,
        };
    }
    if (qsActiveFor(kind)) return true;
    return getSymbols() != null;
}

/// Returns true iff Quicksilver direct Metal is globally enabled OR the 6 base `mlx_precompiled_graph*` symbols are resolved.
pub fn isAvailable() bool {
    return isAvailableFor(.generic);
}

/// Returns true iff coalesced-CB lazy replay is available and enabled for `kind`:
/// - Under Zero-MLX (`kit.zeroMlxEnabled()`): true when `NativeGraph` is compiled in and
///   `MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_LAZY` is not `"0"` / `"false"` (replays directly into
///   `ActiveStream`'s open concurrent encoder via `replayIntoOpenStream`).
/// - Under Stock MLX: true iff `mlx_precompiled_graph_run_lazy` is resolved in `libmlxc`,
///   Quicksilver bridge is not handling `kind`, and `isLazyEnabled()` is true.
pub fn isLazyAvailableFor(kind: GraphKind) bool {
    if (kit.zeroMlxEnabled()) {
        if (comptime !has_native_graph) return false;
        return isLazyEnabled();
    }
    if (qsActiveFor(kind)) return false;
    const syms = getSymbols() orelse return false;
    if (syms.run_lazy_fn == null) return false;
    return isLazyEnabled();
}

pub fn isLazyAvailable() bool {
    return isLazyAvailableFor(.generic);
}

const NativeGraphHandle = if (has_native_graph) struct {
    const Ng = kit.qs.mlx.NativeGraph;
    ptr: *Ng,

    fn compile(
        comptime CtxType: type,
        ctx_ptr: *CtxType,
        comptime build_fn: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
        sample_inputs: []const mlx.mlx_array,
        _: mlx.mlx_stream,
    ) !@This() {
        const alloc = std.heap.c_allocator;
        const ng = try alloc.create(Ng);
        ng.* = Ng.init(alloc);
        errdefer {
            ng.deinit();
            alloc.destroy(ng);
        }

        try ng.beginCaptureDefault();
        errdefer ng.abortCapture();

        const bound_ins = try alloc.alloc(kit.qs.mlx.mlx_array, sample_inputs.len);
        defer alloc.free(bound_ins);
        @memset(bound_ins, .{ .ctx = null });
        defer for (bound_ins) |a| {
            if (a.ctx != null) _ = kit.qs.mlx.mlx_array_free(a);
        };

        for (sample_inputs, 0..) |sa, i| {
            bound_ins[i] = try ng.bindDynamic(.{ .ctx = sa.ctx });
        }

        const raw_ins: []const mlx.mlx_array = @ptrCast(bound_ins);
        const outs = try build_fn(ctx_ptr, raw_ins);
        defer {
            for (outs) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            }
            alloc.free(outs);
        }

        const qs_outs: []const kit.qs.mlx.mlx_array = @ptrCast(outs);
        try ng.finalizeCapture(qs_outs);
        return .{ .ptr = ng };
    }

    fn deinit(self: @This()) void {
        self.ptr.deinit();
        std.heap.c_allocator.destroy(self.ptr);
    }

    fn stats(self: @This()) Stats {
        return .{
            .num_ops = self.ptr.cmdCount(),
            .arena_bytes = self.ptr.compactedArenaBytes(),
            .num_inputs = self.ptr.in_count,
            .num_outputs = self.ptr.out_specs.items.len,
        };
    }

    fn numOutputs(self: @This()) usize {
        return self.ptr.out_specs.items.len;
    }

    fn runIntoBuf(
        self: @This(),
        inputs: []const mlx.mlx_array,
        out_buf: []mlx.mlx_array,
        async_run: bool,
        _: mlx.mlx_stream,
    ) !usize {
        const n_out = self.ptr.out_specs.items.len;
        if (out_buf.len < n_out) return error.OutputBufferTooSmall;
        const qs_ins: []const kit.qs.mlx.mlx_array = @ptrCast(inputs);
        const qs_outs: []kit.qs.mlx.mlx_array = @ptrCast(out_buf[0..n_out]);
        if (!async_run) {
            _ = try self.ptr.replayAndWait(qs_ins, qs_outs);
        } else if (isHybridKickEnabled()) {
            _ = try self.ptr.replayIntoOpenStreamAndFlush(qs_ins, qs_outs);
        } else {
            _ = try self.ptr.replayIntoOpenStream(qs_ins, qs_outs);
        }
        return n_out;
    }

    fn runLazyIntoBuf(
        self: @This(),
        inputs: []const mlx.mlx_array,
        out_buf: []mlx.mlx_array,
        _: mlx.mlx_stream,
    ) !usize {
        const n_out = self.ptr.out_specs.items.len;
        if (out_buf.len < n_out) return error.OutputBufferTooSmall;
        const qs_ins: []const kit.qs.mlx.mlx_array = @ptrCast(inputs);
        const qs_outs: []kit.qs.mlx.mlx_array = @ptrCast(out_buf[0..n_out]);
        _ = try self.ptr.replayIntoOpenStream(qs_ins, qs_outs);
        return n_out;
    }
} else struct {
    fn compile(
        comptime CtxType: type,
        _: *CtxType,
        comptime _: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
        _: []const mlx.mlx_array,
        _: mlx.mlx_stream,
    ) !@This() {
        return error.PrecompiledGraphUnavailable;
    }
    fn deinit(_: @This()) void {}
    fn stats(_: @This()) Stats {
        return .{};
    }
    fn numOutputs(_: @This()) usize {
        return 0;
    }
    fn runIntoBuf(_: @This(), _: []const mlx.mlx_array, _: []mlx.mlx_array, _: bool, _: mlx.mlx_stream) !usize {
        return error.PrecompiledGraphUnavailable;
    }
    fn runLazyIntoBuf(_: @This(), _: []const mlx.mlx_array, _: []mlx.mlx_array, _: mlx.mlx_stream) !usize {
        return error.PrecompiledGraphUnavailable;
    }
};

pub const Graph = struct {
    raw: MlxPrecompiledGraph = .{ .ctx = null },
    qs_graph: ?*qs_b.QsGraph = null,
    native_graph: ?NativeGraphHandle = null,
    qs_stream: mlx.mlx_stream = .{ .ctx = null },

    pub fn isValid(self: Graph) bool {
        return self.native_graph != null or self.qs_graph != null or self.raw.ctx != null;
    }

    pub fn deinit(self: *Graph) void {
        if (self.native_graph) |ng| {
            ng.deinit();
            self.native_graph = null;
        }
        if (self.qs_graph) |qg| {
            qg.deinit();
            self.qs_graph = null;
        }
        if (self.raw.ctx != null) {
            if (getSymbols()) |syms| {
                _ = syms.free_fn(self.raw);
            }
            self.raw = .{ .ctx = null };
        }
    }

    pub fn stats(self: Graph) !Stats {
        if (self.native_graph) |ng| {
            return ng.stats();
        }
        if (self.qs_graph) |qg| {
            return .{
                .num_ops = qg.cmdCount(),
                .arena_bytes = qg.arenaHighWater(),
                .num_inputs = qg.in_count,
                .num_outputs = qg.numOutputs(),
            };
        }
        if (kit.zeroMlxEnabled()) return error.InvalidPrecompiledGraph;
        const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;
        if (self.raw.ctx == null) return error.InvalidPrecompiledGraph;
        var out: Stats = .{};
        try mlx.check(syms.stats_fn(
            self.raw,
            &out.num_ops,
            &out.arena_bytes,
            &out.num_inputs,
            &out.num_outputs,
        ));
        return out;
    }

    /// Replays the precompiled graph into caller-provided `out_buf` (zero heap allocation).
    /// Returns the number of populated output arrays in `out_buf[0..n]`; caller owns each array.
    pub fn runIntoBuf(
        self: Graph,
        inputs: []const mlx.mlx_array,
        out_buf: []mlx.mlx_array,
        async_run: bool,
    ) !usize {
        if (self.native_graph) |ng| {
            return ng.runIntoBuf(inputs, out_buf, async_run, self.qs_stream);
        }
        if (self.qs_graph) |qg| {
            return qg.runIntoBuf(inputs, out_buf, self.qs_stream);
        }
        if (kit.zeroMlxEnabled()) return error.PrecompiledGraphUnavailable;
        const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;
        if (self.raw.ctx == null) return error.InvalidPrecompiledGraph;

        const in_vec = if (inputs.len > 0)
            mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len)
        else
            mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(in_vec);

        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);

        mlx.check(syms.run_fn(&out_vec, self.raw, in_vec, async_run)) catch |err| {
            metal_launch.dropHostLatchedError();
            return err;
        };

        const n = mlx.mlx_vector_array_size(out_vec);
        if (n > out_buf.len) return error.PrecompiledGraphOutputOverflow;

        var got: usize = 0;
        errdefer {
            for (out_buf[0..got]) |*a| {
                if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }
        }
        for (0..n) |i| {
            out_buf[i] = mlx.mlx_array_new();
            got = i + 1;
            try mlx.check(mlx.mlx_vector_array_get(&out_buf[i], out_vec, i));
        }
        return n;
    }

    /// Replays the precompiled graph as a lazy MLX graph node into caller-provided `out_buf`
    /// (coalesced-CB lazy replay + zero-alloc output reuse) when `isLazyAvailable()` is true.
    /// Falls back cleanly to `runIntoBuf(inputs, out_buf, true)` when `run_lazy` is absent or disabled.
    pub fn runLazyIntoBuf(
        self: Graph,
        inputs: []const mlx.mlx_array,
        out_buf: []mlx.mlx_array,
    ) !usize {
        if (self.native_graph) |ng| {
            return ng.runLazyIntoBuf(inputs, out_buf, self.qs_stream);
        }
        if (self.qs_graph) |qg| {
            return qg.runIntoBuf(inputs, out_buf, self.qs_stream);
        }
        if (kit.zeroMlxEnabled()) return error.PrecompiledGraphUnavailable;
        const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;
        if (self.raw.ctx == null) return error.InvalidPrecompiledGraph;
        const lazy_fn = syms.run_lazy_fn orelse return self.runIntoBuf(inputs, out_buf, true);
        if (!isLazyEnabled()) return self.runIntoBuf(inputs, out_buf, true);

        const in_vec = if (inputs.len > 0)
            mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len)
        else
            mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(in_vec);

        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);

        mlx.check(lazy_fn(&out_vec, self.raw, in_vec)) catch |err| {
            metal_launch.dropHostLatchedError();
            return err;
        };

        const n = mlx.mlx_vector_array_size(out_vec);
        if (n > out_buf.len) return error.PrecompiledGraphOutputOverflow;

        var got: usize = 0;
        errdefer {
            for (out_buf[0..got]) |*a| {
                if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }
        }
        for (0..n) |i| {
            out_buf[i] = mlx.mlx_array_new();
            got = i + 1;
            try mlx.check(mlx.mlx_vector_array_get(&out_buf[i], out_vec, i));
        }
        return n;
    }

    /// Replays the precompiled graph, returning a newly allocated slice of output arrays.
    /// Caller owns both every `mlx_array` element and the returned slice (`alloc.free`).
    pub fn run(
        self: Graph,
        alloc: std.mem.Allocator,
        inputs: []const mlx.mlx_array,
        async_run: bool,
    ) ![]mlx.mlx_array {
        if (self.native_graph) |ng| {
            const n = ng.numOutputs();
            const out_slice = try alloc.alloc(mlx.mlx_array, n);
            @memset(out_slice, .{ .ctx = null });
            errdefer {
                for (out_slice) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                }
                alloc.free(out_slice);
            }
            _ = try ng.runIntoBuf(inputs, out_slice, async_run, self.qs_stream);
            return out_slice;
        }
        if (self.qs_graph) |qg| {
            const n = qg.numOutputs();
            const out_slice = try alloc.alloc(mlx.mlx_array, n);
            @memset(out_slice, .{ .ctx = null });
            errdefer {
                for (out_slice) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                }
                alloc.free(out_slice);
            }
            _ = try qg.runIntoBuf(inputs, out_slice, self.qs_stream);
            return out_slice;
        }
        if (kit.zeroMlxEnabled()) return error.PrecompiledGraphUnavailable;
        const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;
        if (self.raw.ctx == null) return error.InvalidPrecompiledGraph;

        const in_vec = if (inputs.len > 0)
            mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len)
        else
            mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(in_vec);

        var out_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);

        mlx.check(syms.run_fn(&out_vec, self.raw, in_vec, async_run)) catch |err| {
            metal_launch.dropHostLatchedError();
            return err;
        };

        const n = mlx.mlx_vector_array_size(out_vec);
        const out_slice = try alloc.alloc(mlx.mlx_array, n);
        @memset(out_slice, .{ .ctx = null });
        errdefer {
            for (out_slice) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            }
            alloc.free(out_slice);
        }
        for (0..n) |i| {
            out_slice[i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&out_slice[i], out_vec, i));
        }
        return out_slice;
    }

    /// Replays the precompiled graph directly into pre-allocated output arrays.
    pub fn runInto(
        self: Graph,
        inputs: []const mlx.mlx_array,
        outputs: []const mlx.mlx_array,
        async_run: bool,
    ) !void {
        if (self.native_graph != null or self.qs_graph != null or kit.zeroMlxEnabled()) return error.PrecompiledGraphUnavailable;
        const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;
        if (self.raw.ctx == null) return error.InvalidPrecompiledGraph;

        const in_vec = if (inputs.len > 0)
            mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len)
        else
            mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(in_vec);

        const out_vec = if (outputs.len > 0)
            mlx.mlx_vector_array_new_data(outputs.ptr, outputs.len)
        else
            mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(out_vec);

        const run_into_fn = syms.run_into_fn orelse return error.PrecompiledGraphUnavailable;
        try mlx.check(run_into_fn(self.raw, in_vec, out_vec, async_run));
    }
};

/// Traces and precompiles `build_fn` for `sample_inputs` on stream `s` using the configured
/// `allowFusion()` policy. `build_fn` must return a slice allocated with `std.heap.c_allocator`
/// whose array handles are owned by the returned slice (freed after MLX copies them into the
/// closure's output vector).
pub fn compile(
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
    sample_inputs: []const mlx.mlx_array,
    s: mlx.mlx_stream,
    early_kick_ops: c_int,
) !Graph {
    return compileWithOptsFor(.generic, CtxType, ctx_ptr, build_fn, sample_inputs, s, allowFusion(), early_kick_ops);
}

pub fn compileFor(
    kind: GraphKind,
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
    sample_inputs: []const mlx.mlx_array,
    s: mlx.mlx_stream,
    early_kick_ops: c_int,
) !Graph {
    return compileWithOptsFor(kind, CtxType, ctx_ptr, build_fn, sample_inputs, s, allowFusion(), early_kick_ops);
}

pub fn compileWithOpts(
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
    sample_inputs: []const mlx.mlx_array,
    s: mlx.mlx_stream,
    allow_fusion: bool,
    early_kick_ops: c_int,
) !Graph {
    return compileWithOptsFor(.generic, CtxType, ctx_ptr, build_fn, sample_inputs, s, allow_fusion, early_kick_ops);
}

pub fn compileWithOptsFor(
    kind: GraphKind,
    comptime CtxType: type,
    ctx_ptr: *CtxType,
    comptime build_fn: fn (*CtxType, []const mlx.mlx_array) anyerror![]mlx.mlx_array,
    sample_inputs: []const mlx.mlx_array,
    s: mlx.mlx_stream,
    allow_fusion: bool,
    early_kick_ops: c_int,
) !Graph {
    if (kit.zeroMlxEnabled()) {
        if (comptime has_native_graph) {
            const ng = try NativeGraphHandle.compile(CtxType, ctx_ptr, build_fn, sample_inputs, s);
            return .{ .native_graph = ng, .qs_stream = s };
        }
        return error.PrecompiledGraphUnavailable;
    }
    if (qsActiveFor(kind)) {
        const domain: qs_b.ArenaDomain = if (kind == .df2) .df2 else .trunk;
        const qg = try qs_b.compileGraph(CtxType, ctx_ptr, build_fn, sample_inputs, s, domain);
        return .{ .qs_graph = qg, .qs_stream = s };
    }
    const syms = getSymbols() orelse return error.PrecompiledGraphUnavailable;

    const Wrapper = struct {
        ctx: *CtxType,
        last_err: ?anyerror = null,

        fn callback(
            res: *mlx.mlx_vector_array,
            in_vec: mlx.mlx_vector_array,
            payload: ?*anyopaque,
        ) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            const n_in = mlx.mlx_vector_array_size(in_vec);
            const in_slice = std.heap.c_allocator.alloc(mlx.mlx_array, n_in) catch |err| {
                self.last_err = err;
                return -1;
            };
            defer std.heap.c_allocator.free(in_slice);
            @memset(in_slice, .{ .ctx = null });
            defer for (in_slice) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a);
            };
            for (0..n_in) |i| {
                in_slice[i] = mlx.mlx_array_new();
                mlx.check(mlx.mlx_vector_array_get(&in_slice[i], in_vec, i)) catch |err| {
                    self.last_err = err;
                    return -1;
                };
            }
            const outs = build_fn(self.ctx, in_slice) catch |err| {
                self.last_err = err;
                return -1;
            };
            defer {
                for (outs) |a| {
                    if (a.ctx != null) _ = mlx.mlx_array_free(a);
                }
                std.heap.c_allocator.free(outs);
            }
            res.* = if (outs.len > 0)
                mlx.mlx_vector_array_new_data(outs.ptr, outs.len)
            else
                mlx.mlx_vector_array_new();
            return 0;
        }
    };

    var wrap: Wrapper = .{ .ctx = ctx_ptr };
    const cls = mlx.mlx_closure_new_func_payload(&Wrapper.callback, @ptrCast(&wrap), null);
    defer _ = mlx.mlx_closure_free(cls);

    const sample_vec = if (sample_inputs.len > 0)
        mlx.mlx_vector_array_new_data(sample_inputs.ptr, sample_inputs.len)
    else
        mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(sample_vec);

    var raw_g = syms.new_fn();
    metal_launch.enterPgCapture();
    defer metal_launch.exitPgCapture();
    _ = early_kick_ops;
    const rc = syms.compile_fn(&raw_g, cls, sample_vec, s, allow_fusion, true);
    if (rc != 0) {
        if (raw_g.ctx != null) _ = syms.free_fn(raw_g);
        var err_buf: [256]u8 = undefined;
        const mlx_msg = mlx.takeError(&err_buf);
        kit.metal_launch.dropHostLatchedError();
        if (logEnabled()) {
            log.info("[qwen4_hint8] precompiled_graph compile failed (rc={d}, err={s}, mlx={s})\n", .{
                rc,
                if (wrap.last_err) |e| @errorName(e) else "none",
                mlx_msg orelse "none",
            });
        }
        if (wrap.last_err) |err| return err;
        return error.PrecompiledGraphCompileFailed;
    }
    if (raw_g.ctx == null) return error.PrecompiledGraphCompileFailed;
    return .{ .raw = raw_g };
}

// ── Per-Model Thread-Safe Segment Graph Cache ──

pub const max_seg_lin_layers: usize = 32;
pub const max_seg_full_layers: usize = 16;
pub const max_seg_df2_taps: usize = 8;
pub const max_seg_inputs: usize = 256;
pub const max_seg_outputs: usize = 256;

pub const ModelFingerprint = struct {
    layers_ptr: usize = 0,
    layers_len: usize = 0,
    embed_ctx: ?*anyopaque = null,
    s_ctx: ?*anyopaque = null,
    layer0_norm_ctx: ?*anyopaque = null,

    pub fn eql(a: ModelFingerprint, b: ModelFingerprint) bool {
        return a.layers_ptr == b.layers_ptr and
            a.layers_len == b.layers_len and
            a.embed_ctx == b.embed_ctx and
            a.s_ctx == b.s_ctx and
            a.layer0_norm_ctx == b.layer0_norm_ctx;
    }
};

pub const SegmentKey = struct {
    extra: u64 = 0,
    flags_a: u32 = 0,
    flags_b: u32 = 0,
    seg_idx: u16 = 0,
    batch_rows: u16 = 1,
    w_rows: u16 = 1,
    kind: u8 = 0, // 0 = solo B=1 verify, 1 = group batched verify, 2 = solo 1-graph dense, 3 = group 1-graph dense
    qsa_mode: u8 = 0, // 0 = no QSA, 1 = QSA fused idx_q, 2 = QSA sliced idx_qk

    pub fn hash(self: SegmentKey) u64 {
        var h = std.hash.Wyhash.init(0x517cc1b727220a95);
        std.hash.autoHash(&h, self);
        return h.final();
    }

    pub fn eql(a: SegmentKey, b: SegmentKey) bool {
        return a.extra == b.extra and
            a.flags_a == b.flags_a and
            a.flags_b == b.flags_b and
            a.seg_idx == b.seg_idx and
            a.batch_rows == b.batch_rows and
            a.w_rows == b.w_rows and
            a.kind == b.kind and
            a.qsa_mode == b.qsa_mode;
    }
};

pub const LinCaptureIdx = struct {
    conv_input: i16 = -1,
    k: i16 = -1,
    v: i16 = -1,
    gb: i16 = -1,
    final_conv: i16 = -1,
    final_ssm: i16 = -1,
    root_ssm: i16 = -1,
    root_ssm_scale: i16 = -1,
    root_ssm_sync: i16 = -1,
};

pub const FullCaptureIdx = struct {
    k_rope: i16 = -1,
    v_t: i16 = -1,
    k_raw: i16 = -1,
};

pub const Df2TapIdx = struct {
    cap_idx: u8 = 0,
    out_idx: u16 = 0,
};

pub const SegLayout = struct {
    n_inputs: u16 = 0,
    n_outputs: u16 = 0,
    n_lin: u8 = 0,
    n_full: u8 = 0,
    n_df2_taps: u8 = 0,
    ple_conv_cat: i16 = -1,
    ple_batch_gvn: i16 = -1,
    lin_caps: [max_seg_lin_layers]LinCaptureIdx = @splat(.{}),
    full_caps: [max_seg_full_layers]FullCaptureIdx = @splat(.{}),
    df2_taps: [max_seg_df2_taps]Df2TapIdx = @splat(.{}),
    // Non-final segment outputs (Full-Attn Pre-QSA boundary):
    h_idx: i16 = -1,
    pre_a_inj_idx: i16 = -1,
    j_all_fast_idx: i16 = -1,
    q_rope_idx: i16 = -1,
    k_rope_idx: i16 = -1,
    v_t_idx: i16 = -1,
    k_raw_idx: i16 = -1,
    pre_q_idx_idx: i16 = -1,
    idx_qk_arr_idx: i16 = -1,
    // Final segment outputs (Mixer + LM Head):
    logits_idx: i16 = -1,
    stream_h_idx: i16 = -1,
};

pub const CachedSegment = struct {
    unsupported: bool = false,
    graph: Graph = .{},
    layout: SegLayout = .{},

    pub fn deinit(self: *CachedSegment) void {
        self.graph.deinit();
        self.unsupported = false;
    }
};

pub const LookupResult = union(enum) {
    hit: CachedSegment,
    unsupported: void,
    cache_full: void,
    miss: void,
};

pub const max_model_entries: usize = 768;
pub const max_df2_entries: usize = 256;
pub const max_batch_hits: usize = 4096;
pub const max_blocked_entries: usize = 512;

fn pruneBatchHitsMap(comptime K: type, map: *std.AutoHashMapUnmanaged(K, u32), min_hits: u32) void {
    var kept: std.AutoHashMapUnmanaged(K, u32) = .{};
    var it = map.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* >= min_hits) {
            kept.put(std.heap.c_allocator, kv.key_ptr.*, kv.value_ptr.*) catch {
                kept.deinit(std.heap.c_allocator);
                map.clearRetainingCapacity();
                return;
            };
        }
    }
    map.deinit(std.heap.c_allocator);
    map.* = kept;
}

pub const ModelGraphCache = struct {
    fp: ModelFingerprint,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(SegmentKey, CachedSegment) = .{},
    batch_hits: std.AutoHashMapUnmanaged(u64, u32) = .{},
    batch_inplace_blocked: std.AutoHashMapUnmanaged(u64, void) = .{},
    solo_inplace_blocked: std.AutoHashMapUnmanaged(u64, void) = .{},
    cap_logged: bool = false,

    /// Returns true once `shape_key` has been observed at least `batchMinHits()` times,
    /// avoiding one-off capture storms on transient tail-drain batch sizes (`B=63..2`).
    pub fn shouldEngageBatch(self: *ModelGraphCache, shape_key: u64) bool {
        const min_hits = batchMinHits();
        if (min_hits <= 1) return true;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.batch_hits.getPtr(shape_key)) |cnt| {
            if (cnt.* < min_hits) cnt.* += 1;
            return cnt.* >= min_hits;
        }
        if (self.batch_hits.count() >= max_batch_hits) {
            pruneBatchHitsMap(u64, &self.batch_hits, min_hits);
            if (self.batch_hits.count() >= max_batch_hits) return false;
        }
        self.batch_hits.put(std.heap.c_allocator, shape_key, 1) catch return false;
        return 1 >= min_hits;
    }

    pub fn isBatchInplaceBlocked(self: *ModelGraphCache, shape_key: u64) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.batch_inplace_blocked.count() >= max_blocked_entries) return true;
        return self.batch_inplace_blocked.contains(shape_key);
    }

    pub fn markBatchInplaceBlocked(self: *ModelGraphCache, shape_key: u64) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.batch_inplace_blocked.contains(shape_key)) return;
        if (self.batch_inplace_blocked.count() >= max_blocked_entries) return;
        self.batch_inplace_blocked.put(std.heap.c_allocator, shape_key, {}) catch {};
    }

    pub fn isSoloInplaceBlocked(self: *ModelGraphCache, shape_key: u64) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.solo_inplace_blocked.count() >= max_blocked_entries) return true;
        return self.solo_inplace_blocked.contains(shape_key);
    }

    pub fn markSoloInplaceBlocked(self: *ModelGraphCache, shape_key: u64) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.solo_inplace_blocked.contains(shape_key)) return;
        if (self.solo_inplace_blocked.count() >= max_blocked_entries) return;
        self.solo_inplace_blocked.put(std.heap.c_allocator, shape_key, {}) catch {};
    }

    /// Returns true if the cache has enough free slots to admit `n_new` additional segments
    /// without exceeding `max_model_entries`.
    pub fn hasHeadroomFor(self: *ModelGraphCache, n_new: usize) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const used: usize = self.map.count();
        if (n_new > max_model_entries or used > max_model_entries - n_new) {
            if (!self.cap_logged) {
                self.cap_logged = true;
                log.info("[qwen4_hint8] PrecompiledGraph ModelGraphCache reached cap ({d} entries, used={d}, need={d}); falling back to eager for additional shapes\n", .{
                    max_model_entries, used, n_new,
                });
            }
            return false;
        }
        return true;
    }

    pub fn lookup(self: *ModelGraphCache, key: SegmentKey) LookupResult {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |entry| {
            if (entry.unsupported) return .unsupported;
            return .{ .hit = entry };
        }
        if (self.map.count() >= max_model_entries) {
            if (!self.cap_logged) {
                self.cap_logged = true;
                log.info("[qwen4_hint8] PrecompiledGraph ModelGraphCache reached cap ({d} entries); falling back to eager for additional shapes\n", .{max_model_entries});
            }
            return .cache_full;
        }
        return .miss;
    }

    pub fn putCompiled(self: *ModelGraphCache, key: SegmentKey, graph: Graph, layout: SegLayout) !CachedSegment {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |existing| {
            if (!existing.unsupported) {
                var dup_g = graph;
                dup_g.deinit();
                return existing;
            }
        } else if (self.map.count() >= max_model_entries) {
            if (!self.cap_logged) {
                self.cap_logged = true;
                log.info("[qwen4_hint8] PrecompiledGraph ModelGraphCache reached cap ({d} entries); falling back to eager for additional shapes\n", .{max_model_entries});
            }
            return error.PrecompiledGraphCacheFull;
        }
        const entry: CachedSegment = .{
            .unsupported = false,
            .graph = graph,
            .layout = layout,
        };
        try self.map.put(std.heap.c_allocator, key, entry);
        return entry;
    }

    pub fn markUnsupported(self: *ModelGraphCache, key: SegmentKey) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.contains(key)) return;
        if (self.map.count() >= max_model_entries) return;
        self.map.put(std.heap.c_allocator, key, .{ .unsupported = true }) catch {};
    }

    pub fn deinit(self: *ModelGraphCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |val| {
            val.deinit();
        }
        self.map.deinit(std.heap.c_allocator);
        self.batch_hits.deinit(std.heap.c_allocator);
        self.batch_inplace_blocked.deinit(std.heap.c_allocator);
        self.solo_inplace_blocked.deinit(std.heap.c_allocator);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

var g_cache_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_cache_reg: std.AutoHashMapUnmanaged(usize, *ModelGraphCache) = .{};

pub fn getOrCreateModelCache(model_ptr: usize, fp: ModelFingerprint) !*ModelGraphCache {
    var stale: ?*ModelGraphCache = null;
    defer if (stale) |st| {
        st.deinit();
        std.heap.c_allocator.destroy(st);
    };

    _ = std.c.pthread_mutex_lock(&g_cache_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_cache_reg_mu);

    if (g_cache_reg.get(model_ptr)) |existing| {
        if (existing.fp.eql(fp)) return existing;
        _ = g_cache_reg.remove(model_ptr);
        stale = existing;
    }

    const entry = try std.heap.c_allocator.create(ModelGraphCache);
    errdefer std.heap.c_allocator.destroy(entry);
    entry.* = .{ .fp = fp };
    try g_cache_reg.put(std.heap.c_allocator, model_ptr, entry);
    return entry;
}

/// Frees all cached precompiled graphs associated with `model_ptr` (called from `model.freeCompiledDecode`).
pub fn freeForModel(m: *const anyopaque) void {
    const key = @intFromPtr(m);
    var old_entry: ?*ModelGraphCache = null;
    {
        _ = std.c.pthread_mutex_lock(&g_cache_reg_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_cache_reg_mu);
        if (g_cache_reg.fetchRemove(key)) |kv| {
            old_entry = kv.value;
        }
    }
    if (old_entry) |entry| {
        entry.deinit();
        std.heap.c_allocator.destroy(entry);
    }
}

/// Returns true if `arr` is row-contiguous (or scalar / empty).
pub fn isRowContiguous(arr: mlx.mlx_array) bool {
    if (arr.ctx == null) return true;
    const ndim = mlx.mlx_array_ndim(arr);
    if (ndim == 0) return true;
    const st = mlx.mlx_array_strides(arr);
    const sh = mlx.getShape(arr);
    if (ndim == 1) return st[0] == 1 or sh[0] <= 1;
    var expected: usize = 1;
    var i: usize = ndim;
    while (i > 0) {
        i -= 1;
        if (sh[i] < 0) return false;
        const dim: usize = @intCast(sh[i]);
        if (dim > 1 and st[i] != expected) return false;
        expected *= dim;
    }
    return true;
}

/// Returns true if `arr` is either unevaluated (no materialized strides yet) or row-contiguous.
pub fn isRowContiguousIfAvailable(arr: mlx.mlx_array) bool {
    if (arr.ctx == null) return true;
    if (kit.zeroMlxEnabled()) return isRowContiguous(arr);
    var avail = false;
    if (mlx._mlx_array_is_available(&avail, arr) != 0 or !avail) return true;
    return isRowContiguous(arr);
}

/// Asynchronously schedules any unevaluated input arrays on their MLX stream before
/// `compile` or `runIntoBuf` so external input buffers are ready without blocking the CPU.
pub fn ensureInputsScheduled(inputs: []const mlx.mlx_array) void {
    if (kit.zeroMlxEnabled()) return;
    var pend_buf: [max_seg_inputs]mlx.mlx_array = undefined;
    var n_pend: usize = 0;
    for (inputs) |a| {
        if (a.ctx == null) continue;
        var avail = false;
        if (mlx._mlx_array_is_available(&avail, a) != 0 or !avail) {
            pend_buf[n_pend] = a;
            n_pend += 1;
            if (n_pend == pend_buf.len) {
                const vec = mlx.mlx_vector_array_new_data(&pend_buf, n_pend);
                defer _ = mlx.mlx_vector_array_free(vec);
                const rc = mlx.mlx_async_eval(vec);
                if (rc != 0) log.warn("[qwen4_hint8] precompiled_graph mlx_async_eval returned rc={d}\n", .{rc});
                n_pend = 0;
            }
        }
    }
    if (n_pend > 0) {
        const vec = mlx.mlx_vector_array_new_data(&pend_buf, n_pend);
        defer _ = mlx.mlx_vector_array_free(vec);
        const rc = mlx.mlx_async_eval(vec);
        if (rc != 0) log.warn("[qwen4_hint8] precompiled_graph mlx_async_eval returned rc={d}\n", .{rc});
    }
}

// ── Per-DFlash2Weights Thread-Safe Draft Graph Cache ──

pub const Dflash2Fingerprint = struct {
    layers_ptr: usize = 0,
    layers_len: usize = 0,
    hidden_norm_ctx: ?*anyopaque = null,
    norm_ctx: ?*anyopaque = null,
    s_ctx: ?*anyopaque = null,
    sel_pred_ctx: ?*anyopaque = null,

    pub fn eql(a: Dflash2Fingerprint, b: Dflash2Fingerprint) bool {
        return a.layers_ptr == b.layers_ptr and
            a.layers_len == b.layers_len and
            a.hidden_norm_ctx == b.hidden_norm_ctx and
            a.norm_ctx == b.norm_ctx and
            a.s_ctx == b.s_ctx and
            a.sel_pred_ctx == b.sel_pred_ctx;
    }
};

pub const Dflash2Key = struct {
    embed_ctx: usize = 0,
    lm_head_ctx: usize = 0,
    q2_ctx: usize = 0,
    flags_a: u32 = 0,
    flags_b: u32 = 0,
    cap: u32 = 0, // solo: state.cap; batch pool: pool.ring_cap
    sm_dim0: u32 = 0,
    pool_cap: u16 = 0, // solo: 0; batch pool: pool.cap
    batch: u16 = 1, // solo: 1; batch pool: b_cnt
    q_len: u16 = 0,
    eff_drafts: u16 = 0,
    splits: u16 = 1,
    top_k: u16 = 0,
    early_kick: u16 = 0,
    kind: u8 = 0, // 0 = solo candidates, 1 = batch pooled lazy, 2 = batch pooled lazy fork, 3 = solo prefix pass-2 candidates

    pub fn hash(self: Dflash2Key) u64 {
        var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
        std.hash.autoHash(&h, self);
        return h.final();
    }

    pub fn eql(a: Dflash2Key, b: Dflash2Key) bool {
        return a.embed_ctx == b.embed_ctx and
            a.lm_head_ctx == b.lm_head_ctx and
            a.q2_ctx == b.q2_ctx and
            a.flags_a == b.flags_a and
            a.flags_b == b.flags_b and
            a.cap == b.cap and
            a.sm_dim0 == b.sm_dim0 and
            a.pool_cap == b.pool_cap and
            a.batch == b.batch and
            a.q_len == b.q_len and
            a.eff_drafts == b.eff_drafts and
            a.splits == b.splits and
            a.top_k == b.top_k and
            a.early_kick == b.early_kick and
            a.kind == b.kind;
    }
};

pub const Dflash2CachedEntry = struct {
    unsupported: bool = false,
    graph: Graph = .{},
    n_inputs: u16 = 0,
    n_outputs: u16 = 0,
    top_k: u16 = 0,

    pub fn deinit(self: *Dflash2CachedEntry) void {
        self.graph.deinit();
        self.unsupported = false;
    }
};

pub const Dflash2LookupResult = union(enum) {
    hit: Dflash2CachedEntry,
    unsupported: void,
    cache_full: void,
    miss: void,
};

pub const Dflash2GraphCache = struct {
    fp: Dflash2Fingerprint,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(Dflash2Key, Dflash2CachedEntry) = .{},
    batch_hits: std.AutoHashMapUnmanaged(Dflash2Key, u32) = .{},
    cap_logged: bool = false,

    /// Returns true once `key` has been observed at least `batchMinHits()` times (or is already compiled).
    pub fn shouldEngageBatch(self: *Dflash2GraphCache, key: Dflash2Key) bool {
        const min_hits = batchMinHits();
        if (min_hits <= 1) return true;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |entry| {
            return !entry.unsupported;
        }
        if (self.batch_hits.getPtr(key)) |cnt| {
            if (cnt.* < min_hits) cnt.* += 1;
            return cnt.* >= min_hits;
        }
        if (self.batch_hits.count() >= max_batch_hits) {
            pruneBatchHitsMap(Dflash2Key, &self.batch_hits, min_hits);
            if (self.batch_hits.count() >= max_batch_hits) return false;
        }
        self.batch_hits.put(std.heap.c_allocator, key, 1) catch return false;
        return 1 >= min_hits;
    }

    pub fn entryCount(self: *Dflash2GraphCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }

    pub fn lookup(self: *Dflash2GraphCache, key: Dflash2Key) Dflash2LookupResult {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |entry| {
            if (entry.unsupported) return .unsupported;
            return .{ .hit = entry };
        }
        if (self.map.count() >= max_df2_entries) {
            if (!self.cap_logged) {
                self.cap_logged = true;
                log.info("[qwen4_hint8] PrecompiledGraph Dflash2GraphCache reached cap ({d} entries); falling back to eager for additional shapes\n", .{max_df2_entries});
            }
            return .cache_full;
        }
        return .miss;
    }

    pub fn putCompiled(
        self: *Dflash2GraphCache,
        key: Dflash2Key,
        graph: Graph,
        n_inputs: u16,
        n_outputs: u16,
        top_k: u16,
    ) !Dflash2CachedEntry {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |existing| {
            if (!existing.unsupported) {
                var dup_g = graph;
                dup_g.deinit();
                return existing;
            }
        } else if (self.map.count() >= max_df2_entries) {
            if (!self.cap_logged) {
                self.cap_logged = true;
                log.info("[qwen4_hint8] PrecompiledGraph Dflash2GraphCache reached cap ({d} entries); falling back to eager for additional shapes\n", .{max_df2_entries});
            }
            return error.PrecompiledGraphCacheFull;
        }
        const entry: Dflash2CachedEntry = .{
            .unsupported = false,
            .graph = graph,
            .n_inputs = n_inputs,
            .n_outputs = n_outputs,
            .top_k = top_k,
        };
        try self.map.put(std.heap.c_allocator, key, entry);
        return entry;
    }

    pub fn markUnsupported(self: *Dflash2GraphCache, key: Dflash2Key) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.contains(key)) return;
        if (self.map.count() >= max_df2_entries) return;
        self.map.put(std.heap.c_allocator, key, .{ .unsupported = true }) catch {};
    }

    pub fn deinit(self: *Dflash2GraphCache) void {
        var it = self.map.valueIterator();
        while (it.next()) |val| {
            val.deinit();
        }
        self.map.deinit(std.heap.c_allocator);
        self.batch_hits.deinit(std.heap.c_allocator);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }
};

var g_df2_cache_reg_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_df2_cache_reg: std.AutoHashMapUnmanaged(usize, *Dflash2GraphCache) = .{};

pub fn getOrCreateDflash2Cache(w_ptr: usize, fp: Dflash2Fingerprint) !*Dflash2GraphCache {
    var stale: ?*Dflash2GraphCache = null;
    defer if (stale) |st| {
        st.deinit();
        std.heap.c_allocator.destroy(st);
    };

    _ = std.c.pthread_mutex_lock(&g_df2_cache_reg_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_df2_cache_reg_mu);

    if (g_df2_cache_reg.get(w_ptr)) |existing| {
        if (existing.fp.eql(fp)) return existing;
        _ = g_df2_cache_reg.remove(w_ptr);
        stale = existing;
    }

    const entry = try std.heap.c_allocator.create(Dflash2GraphCache);
    errdefer std.heap.c_allocator.destroy(entry);
    entry.* = .{ .fp = fp };
    try g_df2_cache_reg.put(std.heap.c_allocator, w_ptr, entry);
    return entry;
}

/// Frees all cached DFlash2 precompiled graphs associated with `w` (called from `Dflash2Weights.deinit`
/// and `model.freeCompiledDecode`). Safe to call multiple times.
pub fn freeForDflash2(w: *const anyopaque) void {
    const key = @intFromPtr(w);
    var old_entry: ?*Dflash2GraphCache = null;
    {
        _ = std.c.pthread_mutex_lock(&g_df2_cache_reg_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_df2_cache_reg_mu);
        if (g_df2_cache_reg.fetchRemove(key)) |kv| {
            old_entry = kv.value;
        }
    }
    if (old_entry) |entry| {
        entry.deinit();
        std.heap.c_allocator.destroy(entry);
    }
}

pub fn logDflash2CaptureStats(
    kind_label: []const u8,
    batch: u16,
    q_len: u16,
    splits: u16,
    st: Stats,
    capture_ns: u64,
) void {
    if (!logEnabled()) return;
    log.info(
        "[qwen4_hint8] PrecompiledGraph DFlash2 captured kind={s} B={d} Q={d} splits={d} ops={d} arena={d:.2}MiB in={d} out={d} capture={d:.2}ms\n",
        .{
            kind_label,
            batch,
            q_len,
            splits,
            st.num_ops,
            @as(f64, @floatFromInt(st.arena_bytes)) / (1024.0 * 1024.0),
            st.num_inputs,
            st.num_outputs,
            @as(f64, @floatFromInt(capture_ns)) / 1e6,
        },
    );
}

pub fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn logCaptureStats(seg_idx: u16, w_rows: u16, st: Stats, capture_ns: u64) void {
    if (!logEnabled()) return;
    log.info(
        "[qwen4_hint8] PrecompiledGraph captured seg={d} W={d} ops={d} arena={d:.2}MiB in={d} out={d} capture={d:.2}ms\n",
        .{
            seg_idx,
            w_rows,
            st.num_ops,
            @as(f64, @floatFromInt(st.arena_bytes)) / (1024.0 * 1024.0),
            st.num_inputs,
            st.num_outputs,
            @as(f64, @floatFromInt(capture_ns)) / 1e6,
        },
    );
}

pub fn logCaptureStatsBatch(seg_idx: u16, batch_rows: u16, w_rows: u16, st: Stats, capture_ns: u64) void {
    if (!logEnabled()) return;
    log.info(
        "[qwen4_hint8] PrecompiledGraph captured batch seg={d} B={d} W={d} ops={d} arena={d:.2}MiB in={d} out={d} capture={d:.2}ms\n",
        .{
            seg_idx,
            batch_rows,
            w_rows,
            st.num_ops,
            @as(f64, @floatFromInt(st.arena_bytes)) / (1024.0 * 1024.0),
            st.num_inputs,
            st.num_outputs,
            @as(f64, @floatFromInt(capture_ns)) / 1e6,
        },
    );
}

// ── MLX-free Unit Tests ──

test "qwen4_hint8: precompiled_graph env parsing and test override" {
    const testing = std.testing;
    try testing.expect(!parseBoolEnv(null));
    try testing.expect(!parseBoolEnv(""));
    try testing.expect(!parseBoolEnv("0"));
    try testing.expect(!parseBoolEnv("false"));
    try testing.expect(parseBoolEnv("1"));
    try testing.expect(parseBoolEnv(" 1 \n"));
    try testing.expect(parseBoolEnv("true"));
    try testing.expect(parseBoolEnv("TRUE"));

    try testing.expectEqual(@as(c_int, 0), parseEarlyKick(null));
    try testing.expectEqual(@as(c_int, 0), parseEarlyKick(""));
    try testing.expectEqual(@as(c_int, 0), parseEarlyKick("-5"));
    try testing.expectEqual(@as(c_int, 0), parseEarlyKick("not_a_number"));
    try testing.expectEqual(@as(c_int, 16), parseEarlyKick("16"));
    try testing.expectEqual(@as(c_int, 64), parseEarlyKick(" 64 "));
    try testing.expectEqual(max_early_kick_ops, parseEarlyKick("999999"));

    const prev_qs_all = qs_b.setAllOverrideForTest(1);
    defer _ = qs_b.setAllOverrideForTest(prev_qs_all);
    const prev_qs_df2 = qs_b.setDf2OverrideForTest(1);
    defer _ = qs_b.setDf2OverrideForTest(prev_qs_df2);
    const prev_qs_tr = qs_b.setTrunkOverrideForTest(1);
    defer _ = qs_b.setTrunkOverrideForTest(prev_qs_tr);

    const prev = setOverrideForTest(2);
    defer _ = setOverrideForTest(prev);
    try testing.expect(isEnabled());
    _ = setOverrideForTest(1);
    try testing.expect(!isEnabled());

    const prev_b = setBatchOverrideForTest(2);
    defer _ = setBatchOverrideForTest(prev_b);
    try testing.expect(isBatchEnabled());
    _ = setBatchOverrideForTest(1);
    try testing.expect(!isBatchEnabled());

    const prev_df2 = setDflash2OverrideForTest(2);
    defer _ = setDflash2OverrideForTest(prev_df2);
    try testing.expect(isDflash2Enabled());
    _ = setDflash2OverrideForTest(1);
    try testing.expect(!isDflash2Enabled());

    try testing.expect(parseBoolEnvDefaultOn(null));
    try testing.expect(parseBoolEnvDefaultOn(""));
    try testing.expect(parseBoolEnvDefaultOn("1"));
    try testing.expect(parseBoolEnvDefaultOn("true"));
    try testing.expect(!parseBoolEnvDefaultOn("0"));
    try testing.expect(!parseBoolEnvDefaultOn(" 0 \n"));
    try testing.expect(!parseBoolEnvDefaultOn("false"));
    try testing.expect(!parseBoolEnvDefaultOn("FALSE"));

    const prev_lazy = setLazyOverrideForTest(2);
    defer _ = setLazyOverrideForTest(prev_lazy);
    try testing.expect(isLazyEnabled());
    _ = setLazyOverrideForTest(1);
    try testing.expect(!isLazyEnabled());
    try testing.expect(!isLazyAvailable());
}

test "qwen4_hint8: precompiled_graph Dflash2Key hashing and Dflash2GraphCache lifecycle" {
    const testing = std.testing;
    const k1: Dflash2Key = .{
        .embed_ctx = 0x1111,
        .lm_head_ctx = 0x2222,
        .q2_ctx = 0x3333,
        .flags_a = 0x00ff,
        .flags_b = 0x0012,
        .cap = 2080,
        .sm_dim0 = 248320,
        .pool_cap = 64,
        .batch = 64,
        .q_len = 4,
        .eff_drafts = 3,
        .splits = 1,
        .top_k = 16,
        .early_kick = 0,
        .kind = 2,
    };
    const k2 = k1;
    var k3 = k1;
    k3.splits = 2;
    var k4 = k1;
    k4.kind = 1;
    var k5 = k1;
    k5.q2_ctx = 0;

    try testing.expect(k1.eql(k2));
    try testing.expectEqual(k1.hash(), k2.hash());
    try testing.expect(!k1.eql(k3));
    try testing.expect(!k1.eql(k4));
    try testing.expect(!k1.eql(k5));
    try testing.expect(k1.hash() != k3.hash());
    try testing.expect(k1.hash() != k4.hash());
    try testing.expect(k1.hash() != k5.hash());

    const dummy_w: u64 = 0xcafebabe;
    const fp1: Dflash2Fingerprint = .{
        .layers_ptr = 0x4000,
        .layers_len = 5,
    };
    const fp2: Dflash2Fingerprint = .{
        .layers_ptr = 0x5000,
        .layers_len = 5,
    };
    defer freeForDflash2(&dummy_w);

    const cache1 = try getOrCreateDflash2Cache(@intFromPtr(&dummy_w), fp1);
    try testing.expect(cache1.lookup(k1) == .miss);

    cache1.markUnsupported(k1);
    try testing.expect(cache1.lookup(k1) == .unsupported);

    // Same fingerprint returns same cache with existing tombstone.
    const cache1_again = try getOrCreateDflash2Cache(@intFromPtr(&dummy_w), fp1);
    try testing.expectEqual(cache1, cache1_again);
    try testing.expect(cache1_again.lookup(k1) == .unsupported);

    // putCompiled overwrites `.unsupported` tombstone with valid entry.
    const put_res = try cache1_again.putCompiled(k1, .{}, 18, 4, 16);
    try testing.expect(!put_res.unsupported);
    try testing.expectEqual(@as(u16, 18), put_res.n_inputs);
    try testing.expectEqual(@as(u16, 4), put_res.n_outputs);
    try testing.expectEqual(@as(u16, 16), put_res.top_k);
    switch (cache1_again.lookup(k1)) {
        .hit => |h_ent| {
            try testing.expectEqual(@as(u16, 4), h_ent.n_outputs);
            try testing.expectEqual(@as(u16, 16), h_ent.top_k);
        },
        else => return error.TestUnexpectedResult,
    }

    // markUnsupported never overwrites an existing valid entry.
    cache1_again.markUnsupported(k1);
    try testing.expect(cache1_again.lookup(k1) == .hit);

    // Changed fingerprint evicts stale cache cleanly.
    const cache2 = try getOrCreateDflash2Cache(@intFromPtr(&dummy_w), fp2);
    try testing.expect(cache2.lookup(k1) == .miss);

    freeForDflash2(&dummy_w);
    freeForDflash2(&dummy_w);
}

test "qwen4_hint8: precompiled_graph SegmentKey hashing and equality" {
    const testing = std.testing;
    const k1: SegmentKey = .{
        .seg_idx = 3,
        .batch_rows = 1,
        .w_rows = 8,
        .kind = 0,
        .qsa_mode = 1,
        .flags_a = 0x1234,
        .flags_b = 0x5678,
        .extra = 42,
    };
    const k2 = k1;
    var k3 = k1;
    k3.w_rows = 16;
    var k4 = k1;
    k4.qsa_mode = 2;
    var k5 = k1;
    k5.kind = 1;
    k5.batch_rows = 64;

    try testing.expect(k1.eql(k2));
    try testing.expectEqual(k1.hash(), k2.hash());
    try testing.expect(!k1.eql(k3));
    try testing.expect(!k1.eql(k4));
    try testing.expect(!k1.eql(k5));
    try testing.expect(k1.hash() != k3.hash());
    try testing.expect(k1.hash() != k4.hash());
    try testing.expect(k1.hash() != k5.hash());
}

test "qwen4_hint8: precompiled_graph ModelGraphCache lifecycle and fingerprint eviction" {
    const testing = std.testing;
    const dummy_model: u64 = 0xdeadbeef;
    const fp1: ModelFingerprint = .{
        .layers_ptr = 0x1000,
        .layers_len = 40,
    };
    const fp2: ModelFingerprint = .{
        .layers_ptr = 0x2000,
        .layers_len = 40,
    };
    defer freeForModel(&dummy_model);

    const cache1 = try getOrCreateModelCache(@intFromPtr(&dummy_model), fp1);
    const key: SegmentKey = .{ .seg_idx = 0, .w_rows = 8 };
    try testing.expect(cache1.lookup(key) == .miss);

    cache1.markUnsupported(key);
    try testing.expect(cache1.lookup(key) == .unsupported);

    // Solo in-place GDN blocklist tracks blocked shape keys cleanly.
    const solo_sk: u64 = 0x0008_0015;
    try testing.expect(!cache1.isSoloInplaceBlocked(solo_sk));
    cache1.markSoloInplaceBlocked(solo_sk);
    try testing.expect(cache1.isSoloInplaceBlocked(solo_sk));

    // Same fingerprint returns same cache with existing entry.
    const cache1_again = try getOrCreateModelCache(@intFromPtr(&dummy_model), fp1);
    try testing.expectEqual(cache1, cache1_again);
    try testing.expect(cache1_again.lookup(key) == .unsupported);

    // putCompiled overwrites an `.unsupported` tombstone with a valid entry.
    const put_res = try cache1_again.putCompiled(key, .{}, .{ .n_inputs = 2, .n_outputs = 3 });
    try testing.expect(!put_res.unsupported);
    try testing.expectEqual(@as(u16, 3), put_res.layout.n_outputs);
    switch (cache1_again.lookup(key)) {
        .hit => |h_ent| try testing.expectEqual(@as(u16, 3), h_ent.layout.n_outputs),
        else => return error.TestUnexpectedResult,
    }

    // Changed fingerprint evicts stale cache cleanly.
    const cache2 = try getOrCreateModelCache(@intFromPtr(&dummy_model), fp2);
    try testing.expect(cache2.lookup(key) == .miss);

    freeForModel(&dummy_model);
    // Double free is a safe no-op.
    freeForModel(&dummy_model);
}

test "qwen4_hint8: precompiled_graph safe fallback when symbols are absent" {
    const testing = std.testing;
    if (!isAvailable()) {
        var g: Graph = .{};
        try testing.expect(!g.isValid());
        try testing.expectError(error.PrecompiledGraphUnavailable, g.stats());
        var out_buf: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        try testing.expectError(error.PrecompiledGraphUnavailable, g.runIntoBuf(&.{}, &out_buf, true));
        try testing.expectError(error.PrecompiledGraphUnavailable, g.runLazyIntoBuf(&.{}, &out_buf));
        try testing.expect(!isLazyAvailable());
        g.deinit();
    }
}

test "qwen4_hint8: precompiled_graph isHybridKickEnabled defaults OFF and honors test override" {
    const testing = std.testing;
    const prev = setHybridKickOverrideForTest(0);
    defer _ = setHybridKickOverrideForTest(prev);
    if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_HYBRID_KICK") == null) {
        try testing.expect(!isHybridKickEnabled());
    }
    _ = setHybridKickOverrideForTest(2);
    try testing.expect(isHybridKickEnabled());
    _ = setHybridKickOverrideForTest(1);
    try testing.expect(!isHybridKickEnabled());
}

test "qwen4_hint8: precompiled_graph isBranchTreeEnabled defaults OFF and honors test override" {
    const testing = std.testing;
    const prev = setBranchTreeOverrideForTest(0);
    defer _ = setBranchTreeOverrideForTest(prev);
    if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BRANCH_TREE") == null) {
        try testing.expect(!isBranchTreeEnabled());
    }
    _ = setBranchTreeOverrideForTest(2);
    try testing.expect(isBranchTreeEnabled());
    _ = setBranchTreeOverrideForTest(1);
    try testing.expect(!isBranchTreeEnabled());
}

test "qwen4_hint8: precompiled_graph isDense1GraphEnabled defaults OFF and honors test override" {
    const testing = std.testing;
    const prev = setDense1GraphOverrideForTest(0);
    defer _ = setDense1GraphOverrideForTest(prev);
    if (std.c.getenv("MLX_SERVE_QWEN4_PG_DENSE_1GRAPH") == null) {
        try testing.expect(!isDense1GraphEnabled());
    }
    _ = setDense1GraphOverrideForTest(2);
    try testing.expect(isDense1GraphEnabled());
    _ = setDense1GraphOverrideForTest(1);
    try testing.expect(!isDense1GraphEnabled());

    var lay: SegLayout = .{ .n_full = 10 };
    lay.full_caps[0] = .{ .k_rope = 1, .v_t = 2, .k_raw = 3 };
    try testing.expectEqual(@as(u8, 10), lay.n_full);
    try testing.expectEqual(@as(i16, 1), lay.full_caps[0].k_rope);
    try testing.expectEqual(@as(i16, -1), lay.full_caps[9].k_rope);

    const k_solo: SegmentKey = .{ .seg_idx = 4, .batch_rows = 1, .w_rows = 8, .kind = 2 };
    const k_grp: SegmentKey = .{ .seg_idx = 4, .batch_rows = 64, .w_rows = 4, .kind = 3 };
    try testing.expect(!k_solo.eql(k_grp));
    try testing.expect(k_solo.hash() != k_grp.hash());
}

test "qwen4_hint8: precompiled_graph cache entry, batch_hits, and blocked-shape caps" {
    const testing = std.testing;
    const prev_mh = setBatchMinHitsOverrideForTest(6);
    defer _ = setBatchMinHitsOverrideForTest(prev_mh);
    const min_hits = batchMinHits();
    try testing.expectEqual(@as(u32, 6), min_hits);

    // 1. ModelGraphCache map cap (max_model_entries), headroom check, and blocked-shape caps.
    {
        var mc: ModelGraphCache = .{ .fp = .{ .layers_ptr = 0x10, .layers_len = 40 } };
        defer mc.deinit();

        try testing.expect(mc.hasHeadroomFor(max_model_entries));
        for (0..max_model_entries) |i| {
            const k: SegmentKey = .{ .seg_idx = @intCast(i), .w_rows = 4 };
            try testing.expect(mc.lookup(k) == .miss);
            _ = try mc.putCompiled(k, .{}, .{ .n_inputs = 1, .n_outputs = 1 });
        }
        try testing.expectEqual(@as(u32, max_model_entries), mc.map.count());
        try testing.expect(!mc.hasHeadroomFor(1));

        // Existing entries still hit; new unseen keys report .cache_full without growing map.
        const first_k: SegmentKey = .{ .seg_idx = 0, .w_rows = 4 };
        try testing.expect(mc.lookup(first_k) == .hit);
        const overflow_k: SegmentKey = .{ .seg_idx = @intCast(max_model_entries + 1), .w_rows = 4 };
        try testing.expect(mc.lookup(overflow_k) == .cache_full);
        try testing.expectError(error.PrecompiledGraphCacheFull, mc.putCompiled(overflow_k, .{}, .{}));
        mc.markUnsupported(overflow_k);
        try testing.expectEqual(@as(u32, max_model_entries), mc.map.count());

        // Blocked-shape maps cap at max_blocked_entries and conservatively return true when full.
        for (0..max_blocked_entries) |bi| {
            const sk: u64 = @intCast(bi + 1);
            try testing.expect(!mc.isBatchInplaceBlocked(sk));
            try testing.expect(!mc.isSoloInplaceBlocked(sk));
            mc.markBatchInplaceBlocked(sk);
            mc.markSoloInplaceBlocked(sk);
        }
        try testing.expectEqual(@as(u32, max_blocked_entries), mc.batch_inplace_blocked.count());
        try testing.expectEqual(@as(u32, max_blocked_entries), mc.solo_inplace_blocked.count());
        const unseen_sk: u64 = 0xdeadbeef;
        try testing.expect(mc.isBatchInplaceBlocked(unseen_sk));
        try testing.expect(mc.isSoloInplaceBlocked(unseen_sk));
        mc.markBatchInplaceBlocked(unseen_sk);
        mc.markSoloInplaceBlocked(unseen_sk);
        try testing.expectEqual(@as(u32, max_blocked_entries), mc.batch_inplace_blocked.count());
        try testing.expectEqual(@as(u32, max_blocked_entries), mc.solo_inplace_blocked.count());

        // batch_hits prunes cold entries (< min_hits) once reaching max_batch_hits while preserving hot keys.
        const hot_sk: u64 = 0x7777_0001;
        for (0..@as(usize, min_hits)) |_| _ = mc.shouldEngageBatch(hot_sk);
        try testing.expect(mc.shouldEngageBatch(hot_sk));
        for (0..max_batch_hits) |hi| {
            const cold_sk: u64 = @intCast(hi + 100);
            try testing.expect(!mc.shouldEngageBatch(cold_sk));
        }
        // After pruning 4095 cold entries on overflow and inserting the final cold key, count is exactly 2.
        try testing.expectEqual(@as(u32, 2), mc.batch_hits.count());
        try testing.expect(mc.shouldEngageBatch(hot_sk));
    }

    // 2. Dflash2GraphCache map cap (max_df2_entries) and batch_hits pruning.
    {
        var dc: Dflash2GraphCache = .{ .fp = .{ .layers_ptr = 0x20, .layers_len = 5 } };
        defer dc.deinit();

        for (0..max_df2_entries) |i| {
            const dk: Dflash2Key = .{ .cap = @intCast(i + 1), .batch = 1, .q_len = 4 };
            try testing.expect(dc.lookup(dk) == .miss);
            _ = try dc.putCompiled(dk, .{}, 8, 2, 16);
        }
        try testing.expectEqual(@as(u32, max_df2_entries), dc.map.count());

        const first_dk: Dflash2Key = .{ .cap = 1, .batch = 1, .q_len = 4 };
        try testing.expect(dc.lookup(first_dk) == .hit);
        const overflow_dk: Dflash2Key = .{ .cap = @intCast(max_df2_entries + 99), .batch = 1, .q_len = 4 };
        try testing.expect(dc.lookup(overflow_dk) == .cache_full);
        try testing.expectError(error.PrecompiledGraphCacheFull, dc.putCompiled(overflow_dk, .{}, 8, 2, 16));
        dc.markUnsupported(overflow_dk);
        try testing.expectEqual(@as(u32, max_df2_entries), dc.map.count());

        const hot_dk: Dflash2Key = .{ .cap = 99999, .batch = 16, .q_len = 4 };
        for (0..@as(usize, min_hits)) |_| _ = dc.shouldEngageBatch(hot_dk);
        try testing.expect(dc.shouldEngageBatch(hot_dk));
        for (0..max_batch_hits) |hi| {
            const cold_dk: Dflash2Key = .{ .cap = @intCast(100000 + hi), .batch = 8, .q_len = 4 };
            try testing.expect(!dc.shouldEngageBatch(cold_dk));
        }
        try testing.expectEqual(@as(u32, 2), dc.batch_hits.count());
        try testing.expect(dc.shouldEngageBatch(hot_dk));
    }
}
