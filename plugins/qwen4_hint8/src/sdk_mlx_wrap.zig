//! Single-seam wrapper module over the mlx-serve plugin kit (`mlx_serve_raw`).
//!
//! Passed as `mlx_serve` to `qwen4_hint8` and as `sdk` to `turbonax` in `build.zig`, so 100% of
//! MLX array, stream, device, weight, block, and custom Metal kernel calls from both
//! `qwen4_hint8` and `turbonax` route through this single seam:
//! - `MLX_SERVE_QWEN4_ZERO_MLX=1` (or `QWEN4_ZERO_MLX=1`, when built with `-Dquicksilver`):
//!   100% Native Quicksilver Metal 4 runtime (`qs.mlx`, `native_blocks`, `NativeWeightSource`,
//!   `NativeSlotCache`) with ZERO `libmlx` compute/weights/KV calls.
//! - Legacy mode (`=0`, default until cutover):
//!   Stock `mlx_serve_raw` + `Host.kernel`/`mlxlc` (`metal_launch`) + optional Quicksilver bridge.

const std = @import("std");
const raw = @import("mlx_serve_raw");
const mlx_c = @import("mlx_c");
const qs_options = @import("qs_options");

pub const has_quicksilver: bool = qs_options.has_quicksilver;
pub const qs = if (has_quicksilver) @import("quicksilver") else struct {};
pub const metal_launch = @import("metal_launch.zig");
const raw_qs_b = @import("quicksilver_bridge");

var g_zero_mlx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on
var g_native_direct_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on

/// Zero-MLX-aware `kit.quicksilver_bridge` seam:
/// - When `!zeroMlxEnabled()`: delegates 100% verbatim to `raw_qs_b` (legacy `libmlx` bridge).
/// - When `zeroMlxEnabled()`: NEVER touches `raw_qs_b` / `mlx_c` / `WrapCache`; routes
///   `DirectSession` to `qs.mlx.NativeDirectSession` (single Metal 4 CB + encoder per round)
///   whenever `@hasDecl(qs.mlx, "NativeDirectSession")` is present, and turns all `WrapCache`
///   pin/unpin hooks into zero-cost no-ops.
pub const quicksilver_bridge = struct {
    pub const ArenaDomain = raw_qs_b.ArenaDomain;
    pub const QsGraph = raw_qs_b.QsGraph;
    pub const PinnedRange = raw_qs_b.PinnedRange;

    pub const has_native_direct: bool = has_quicksilver and @hasDecl(qs.mlx, "NativeDirectSession");
    pub const has_native_graph: bool = has_quicksilver and @hasDecl(qs.mlx, "NativeGraph");

    pub fn evictDirectSegCacheForModel(model_hash: u64) void {
        raw_qs_b.evictDirectSegCacheForModel(model_hash);
    }

    const NativeDirectHolder = if (has_native_direct) struct {
        const Nds = qs.mlx.NativeDirectSession;

        // Heap-allocated so `Nds` keeps a stable address while `tls_session = &nds.session` is live.
        inner: *Nds,

        fn start(_: raw.mlx.mlx_stream, _: usize) !@This() {
            const box = try std.heap.c_allocator.create(Nds);
            errdefer std.heap.c_allocator.destroy(box);
            box.* = Nds.init();
            try box.begin(null);
            return .{ .inner = box };
        }

        fn spliceOrRecord(
            self: *@This(),
            model_hash: u64,
            seg_hash: u64,
            allow_cache: bool,
            comptime CtxType: type,
            ctx_ptr: *CtxType,
            comptime build_fn: fn (*CtxType, []const raw.mlx.mlx_array) anyerror![]raw.mlx.mlx_array,
            inputs: []const raw.mlx.mlx_array,
            layout_bytes_out: []u8,
        ) ![]raw.mlx.mlx_array {
            _ = .{ self, model_hash, seg_hash, allow_cache };
            const outs = try build_fn(ctx_ptr, inputs);
            if (layout_bytes_out.len > 0 and @hasField(CtxType, "layout")) {
                @memcpy(layout_bytes_out, std.mem.asBytes(&ctx_ptr.layout));
            }
            return outs;
        }

        fn finish(self: *@This(), _: []const *raw.mlx.mlx_array) !void {
            defer {
                self.inner.deinit();
                std.heap.c_allocator.destroy(self.inner);
            }
            _ = try self.inner.commitAsync();
        }

        fn abort(self: *@This(), _: []const *raw.mlx.mlx_array) void {
            self.inner.deinit();
            std.heap.c_allocator.destroy(self.inner);
        }
    } else struct {
        fn start(_: raw.mlx.mlx_stream, _: usize) !@This() {
            return error.PrecompiledGraphUnavailable;
        }
        fn spliceOrRecord(
            _: *@This(),
            _: u64,
            _: u64,
            _: bool,
            comptime CtxType: type,
            _: *CtxType,
            comptime _: fn (*CtxType, []const raw.mlx.mlx_array) anyerror![]raw.mlx.mlx_array,
            _: []const raw.mlx.mlx_array,
            _: []u8,
        ) ![]raw.mlx.mlx_array {
            return error.PrecompiledGraphUnavailable;
        }
        fn finish(_: *@This(), _: []const *raw.mlx.mlx_array) !void {}
        fn abort(_: *@This(), _: []const *raw.mlx.mlx_array) void {}
    };

    pub const DirectSession = struct {
        impl: union(enum) {
            raw: *raw_qs_b.DirectSession,
            native: NativeDirectHolder,
        },

        pub fn begin(domain: ArenaDomain, stream: raw.mlx.mlx_stream, est_bytes: usize) !*DirectSession {
            if (zeroMlxEnabled()) {
                if (comptime has_native_direct) {
                    var holder = try NativeDirectHolder.start(stream, est_bytes);
                    errdefer holder.abort(&.{});
                    const box = try std.heap.c_allocator.create(DirectSession);
                    box.* = .{ .impl = .{ .native = holder } };
                    return box;
                }
                return error.PrecompiledGraphUnavailable;
            }
            const ds = try raw_qs_b.DirectSession.begin(domain, stream, est_bytes);
            errdefer ds.abort(&.{});
            const box = try std.heap.c_allocator.create(DirectSession);
            box.* = .{ .impl = .{ .raw = ds } };
            return box;
        }

        pub fn spliceOrRecord(
            self: *DirectSession,
            model_hash: u64,
            seg_hash: u64,
            allow_cache: bool,
            comptime CtxType: type,
            ctx_ptr: *CtxType,
            comptime build_fn: fn (*CtxType, []const raw.mlx.mlx_array) anyerror![]raw.mlx.mlx_array,
            inputs: []const raw.mlx.mlx_array,
            layout_bytes_out: []u8,
        ) ![]raw.mlx.mlx_array {
            return switch (self.impl) {
                .raw => |ds| ds.spliceOrRecord(model_hash, seg_hash, allow_cache, CtxType, ctx_ptr, build_fn, inputs, layout_bytes_out),
                .native => |*nh| nh.spliceOrRecord(model_hash, seg_hash, allow_cache, CtxType, ctx_ptr, build_fn, inputs, layout_bytes_out),
            };
        }

        pub fn executeAndMaterialize(self: *DirectSession, out_ptrs: []const *raw.mlx.mlx_array) !void {
            defer std.heap.c_allocator.destroy(self);
            switch (self.impl) {
                .raw => |ds| try ds.executeAndMaterialize(out_ptrs),
                .native => |*nh| try nh.finish(out_ptrs),
            }
        }

        pub fn abort(self: *DirectSession, out_ptrs: []const *raw.mlx.mlx_array) void {
            defer std.heap.c_allocator.destroy(self);
            switch (self.impl) {
                .raw => |ds| ds.abort(out_ptrs),
                .native => |*nh| nh.abort(out_ptrs),
            }
        }
    };

    pub fn directEnabled() bool {
        if (zeroMlxEnabled()) {
            if (comptime !has_native_direct) return false;
            const cached = g_native_direct_flag.load(.monotonic);
            if (cached != 0) return cached == 2;
            // Default OFF under ZERO_MLX=1 so the 11-segment wave-scheduled NativeGraph replay
            // (`build = 0.55 ms` vs Stock `3.23 ms`, verify already faster than Stock at W=4/6)
            // is not bypassed by eager DirectSession (`+31.4 tok/s` verified on p01).
            // Set `MLX_SERVE_QWEN4_QS_DIRECT=1` explicitly to opt into eager DirectSession.
            const on = if (std.c.getenv("MLX_SERVE_QWEN4_QS_DIRECT")) |r| blk_nd: {
                const sp = std.mem.trim(u8, std.mem.span(r), " \t\r\n");
                break :blk_nd std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
            } else false;
            g_native_direct_flag.store(if (on) 2 else 1, .monotonic);
            return on;
        }
        return raw_qs_b.directEnabled();
    }

    pub fn compileGraph(
        comptime CtxType: type,
        ctx_ptr: *CtxType,
        comptime build_fn: fn (*CtxType, []const raw.mlx.mlx_array) anyerror![]raw.mlx.mlx_array,
        sample_inputs: []const raw.mlx.mlx_array,
        stream: raw.mlx.mlx_stream,
        domain: ArenaDomain,
    ) !*QsGraph {
        if (zeroMlxEnabled()) return error.PrecompiledGraphUnavailable;
        return raw_qs_b.compileGraph(CtxType, ctx_ptr, build_fn, sample_inputs, stream, domain);
    }

    pub inline fn enabledAll() bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.enabledAll();
    }
    pub inline fn enabledDf2() bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.enabledDf2();
    }
    pub inline fn enabledTrunk() bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.enabledTrunk();
    }
    pub inline fn anyEnabled() bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.anyEnabled();
    }
    pub fn logEnabled() bool {
        return raw_qs_b.logEnabled();
    }
    pub fn logFail(comptime tag: []const u8, detail: []const u8) c_int {
        return raw_qs_b.logFail(tag, detail);
    }
    pub fn logFailErr(comptime tag: []const u8, err: anyerror) c_int {
        return raw_qs_b.logFailErr(tag, err);
    }
    pub inline fn inSession() bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.inSession();
    }
    pub inline fn isQsArray(arr: raw.mlx.mlx_array) bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.isQsArray(arr);
    }
    pub inline fn isQsVec(vec: raw.mlx.mlx_vector_array) bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.isQsVec(vec);
    }
    pub fn setAllOverrideForTest(val: u8) u8 {
        return raw_qs_b.setAllOverrideForTest(val);
    }
    pub fn setDf2OverrideForTest(val: u8) u8 {
        return raw_qs_b.setDf2OverrideForTest(val);
    }
    pub fn setTrunkOverrideForTest(val: u8) u8 {
        return raw_qs_b.setTrunkOverrideForTest(val);
    }
    pub fn invalidateExternalRange(ptr: *const anyopaque, nbytes: usize) void {
        if (zeroMlxEnabled()) return;
        raw_qs_b.invalidateExternalRange(ptr, nbytes);
    }
    pub fn pinPersistentArray(arr: raw.mlx.mlx_array) void {
        if (zeroMlxEnabled()) return;
        raw_qs_b.pinPersistentArray(arr);
    }
    pub fn unpinPersistentArray(arr: raw.mlx.mlx_array) void {
        if (zeroMlxEnabled()) return;
        raw_qs_b.unpinPersistentArray(arr);
    }
    pub fn pinArraySpan(arr: raw.mlx.mlx_array, slot_rec: *PinnedRange) bool {
        if (zeroMlxEnabled()) return false;
        return raw_qs_b.pinArraySpan(arr, slot_rec);
    }
    pub fn unpinArraySpan(slot_rec: *PinnedRange) void {
        if (zeroMlxEnabled()) return;
        raw_qs_b.unpinArraySpan(slot_rec);
    }
    pub fn commitPinnedResidency() void {
        if (zeroMlxEnabled()) return;
        raw_qs_b.commitPinnedResidency();
    }
    pub inline fn hookMoeRouteTopK(logits: raw.mlx.mlx_array, k: c_int, dt: raw.mlx.mlx_dtype) ?struct { inds: raw.mlx.mlx_array, scores: raw.mlx.mlx_array } {
        if (zeroMlxEnabled()) return null;
        const r = raw_qs_b.hookMoeRouteTopK(logits, k, dt) orelse return null;
        return .{ .inds = r.inds, .scores = r.scores };
    }
    pub inline fn hookFusedSwigluJoined(both: raw.mlx.mlx_array) ?raw.mlx.mlx_array {
        if (zeroMlxEnabled()) return null;
        return raw_qs_b.hookFusedSwigluJoined(both);
    }
};

fn parseEnvBool(raw_val: ?[*:0]const u8) bool {
    const p = raw_val orelse return false;
    const sp = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    return std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
}

/// Returns true when 100% Native Metal (Zero-MLX) execution is enabled via
/// `MLX_SERVE_QWEN4_ZERO_MLX=1` or `QWEN4_ZERO_MLX=1` (always `false` when built without `-Dquicksilver`).
pub fn zeroMlxEnabled() bool {
    if (comptime !has_quicksilver) return false;
    const cached = g_zero_mlx_flag.load(.monotonic);
    if (cached != 0) return cached == 2;
    const on = parseEnvBool(std.c.getenv("MLX_SERVE_QWEN4_ZERO_MLX")) or
        parseEnvBool(std.c.getenv("QWEN4_ZERO_MLX"));
    g_zero_mlx_flag.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Clears the cached Zero-MLX flag so one-shot `env_file.loadDefaultsForPack` overrides
/// (e.g. `MLX_SERVE_QWEN4_PROFILE=hint4l_fast`) take effect even if `config.parse(..., stub=true)`
/// probed `zeroMlxEnabled()` earlier during model discovery.
pub fn resetZeroMlxCache() void {
    g_zero_mlx_flag.store(0, .monotonic);
}

/// Test-only override for `g_zero_mlx_flag` (`0`=unset, `1`=off, `2`=on); returns previous raw state.
pub fn setZeroMlxOverrideForTest(val: u8) u8 {
    return g_zero_mlx_flag.swap(val, .monotonic);
}

/// Kit `mlx_c` C-ABI helpers not wrapped by `mlx_serve_raw.mlx` (used ONLY when `!zeroMlxEnabled()`
/// or inside `importEdgeArray` at the host ABI boundary).
const raw_extern = struct {
    inline fn toC(arr: raw.mlx.mlx_array) mlx_c.mlx_array {
        return .{ .ctx = arr.ctx };
    }
    inline fn mlx_array_data_int8(arr: raw.mlx.mlx_array) ?[*]const i8 {
        return mlx_c.mlx_array_data_int8(toC(arr));
    }
    inline fn mlx_array_data_int16(arr: raw.mlx.mlx_array) ?[*]const i16 {
        return mlx_c.mlx_array_data_int16(toC(arr));
    }
    inline fn mlx_array_data_int64(arr: raw.mlx.mlx_array) ?[*]const i64 {
        return mlx_c.mlx_array_data_int64(toC(arr));
    }
    inline fn _mlx_array_is_row_contiguous(res: *bool, arr: raw.mlx.mlx_array) c_int {
        return mlx_c._mlx_array_is_row_contiguous(res, toC(arr));
    }
};

// Re-export the plugin kit top-level namespaces verbatim (identical Zig types & modules).
pub const abi = raw.abi;
pub const sdk = raw.sdk;
pub const host = raw.host;
pub const dylib = raw.dylib;
pub const generation = raw.generation;
pub const wav = raw.wav;
pub const ane = raw.ane;
pub const mlx_ops = raw.mlx_ops;
pub const mlx_array = raw.mlx_array;
pub const log = raw.log;
pub const startup_work = raw.startup_work;
pub const mlx_scope = raw.mlx_scope;
pub const system = raw.system;
pub const streamed = raw.streamed;
pub const foreign = raw.foreign;
pub const bases = raw.bases;
pub const bill = raw.bill;
pub const outside_model = raw.outside_model;
pub const mlx_kernels = raw.mlx_kernels;
pub const mlx_state = raw.mlx_state;
pub const util = raw.util;
pub const quant = raw.quant;
pub const config = raw.config;
pub const tokenizer = raw.tokenizer;
pub const spec = raw.spec;
pub const vision = raw.vision;
pub const testing = raw.testing;
pub const nax_host = raw.nax_host;

/// Overridden `kit.blocks` namespace: delegates 100% natively through `mlx` when `zeroMlxEnabled()`,
/// and verbatim to `raw.blocks` otherwise.
pub const blocks = @import("native_blocks.zig").Blocks(mlx, raw.blocks, zeroMlxEnabled, mlx_device);

/// Overridden `kit.mlx_device` namespace: queries Quicksilver's native Metal `DeviceInfo` when
/// `zeroMlxEnabled()` with zero `libmlx` device calls.
pub const mlx_device = struct {
    const raw_dev = raw.mlx_device;

    pub const DeviceGen = raw_dev.DeviceGen;
    pub const Device = raw_dev.Device;
    pub const Probes = raw_dev.Probes;
    pub const naxArchGeneration = raw_dev.naxArchGeneration;
    pub const naxArchSupportedFrom = raw_dev.naxArchSupportedFrom;
    pub const naxArchIsG17 = raw_dev.naxArchIsG17;
    pub const macosVersionAtLeast = raw_dev.macosVersionAtLeast;
    pub const naxAvailableFrom = raw_dev.naxAvailableFrom;
    pub const naxStatusFrom = raw_dev.naxStatusFrom;
    pub const macosProductVersion = raw_dev.macosProductVersion;
    pub const forceGpuFamilyFallback = raw_dev.forceGpuFamilyFallback;
    pub const tf32ValueOn = raw_dev.tf32ValueOn;
    pub const totalMemBytes = raw_dev.totalMemBytes;
    pub const deviceFrom = raw_dev.deviceFrom;

    pub fn gpuArchitecture(buf: []u8) ?[]const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const ctx = qs.mlx.getContext() catch return null;
                const arch = ctx.deviceArchName(buf);
                return if (arch.len == 0) null else arch;
            }
        }
        return raw_dev.gpuArchitecture(buf);
    }

    pub fn naxAvailable() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                if (raw_dev.forceGpuFamilyFallback()) return false;
                const ctx = qs.mlx.getContext() catch return false;
                return ctx.dev.info.supportsNax();
            }
        }
        return raw_dev.naxAvailable();
    }

    pub fn computeNaxAvailable() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return naxAvailable();
        }
        return raw_dev.computeNaxAvailable();
    }

    pub fn deviceGeneration() DeviceGen {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                var buf: [128]u8 = undefined;
                const parsed = raw_dev.naxArchGeneration(gpuArchitecture(&buf) orelse "");
                return .{ .gen = parsed.gen, .phone = parsed.phone };
            }
        }
        return raw_dev.deviceGeneration();
    }

    pub fn naxStatus() []const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                var arch_buf: [128]u8 = undefined;
                const arch = gpuArchitecture(&arch_buf) orelse "";
                var ver_buf: [64]u8 = undefined;
                const ver = raw_dev.macosProductVersion(&ver_buf) orelse "";
                return raw_dev.naxStatusFrom(arch, ver);
            }
        }
        return raw_dev.naxStatus();
    }

    pub fn tf32Matmul() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return naxAvailable();
        }
        return raw_dev.tf32Matmul();
    }

    pub fn device() Device {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                var arch_buf: [128]u8 = undefined;
                var ver_buf: [64]u8 = undefined;
                return raw_dev.deviceFrom(.{
                    .arch = gpuArchitecture(&arch_buf) orelse "",
                    .os_ver = raw_dev.macosProductVersion(&ver_buf) orelse "",
                    .nax = naxAvailable(),
                    .ram_bytes = raw_dev.totalMemBytes(),
                    .gpu_cores = raw.system.gpuCoreCount(),
                    .cuda_cc = .{ 0, 0 },
                });
            }
        }
        return raw_dev.device();
    }
};

/// Native single-file safetensors map backed by Quicksilver `SlabPool`-owned `qs.mlx.mlx_array`s
/// so `dflash2.zig` can call `defer arr_map.deinit()` safely while retaining cloned/contiguous
/// tensors without any `libmlx` calls or use-after-unmap hazards.
const NativeSingleFileWeights = if (has_quicksilver) struct {
    allocator: std.mem.Allocator,
    map: std.StringHashMapUnmanaged(mlx.mlx_array) = .empty,

    pub fn load(allocator: std.mem.Allocator, abs_path: []const u8) !@This() {
        var sf = try qs.SafetensorsFile.open(allocator, abs_path);
        defer sf.deinit(null);

        var out: @This() = .{ .allocator = allocator, .map = .empty };
        errdefer out.deinit();

        var it = sf.entries.iterator();
        while (it.next()) |ent| {
            const tm = ent.value_ptr.*;
            const dt = tm.dtype orelse return error.UnsupportedDType;
            const raw_bytes = sf.getBytes(tm.name) orelse return error.InvalidSafetensors;
            var sh: [8]c_int = @splat(0);
            for (0..tm.ndim) |i| sh[i] = @intCast(tm.shape[i]);
            const q_arr = qs.mlx.mlx_array_new_data(
                if (raw_bytes.len > 0) @ptrCast(raw_bytes.ptr) else null,
                &sh,
                @intCast(tm.ndim),
                qs.mlx.fromQsDType(dt),
            );
            if (q_arr.ctx == null) return error.OutOfMemory;
            errdefer _ = qs.mlx.mlx_array_free(q_arr);

            const key_dup = try allocator.dupe(u8, tm.name);
            errdefer allocator.free(key_dup);
            try out.map.put(allocator, key_dup, .{ .ctx = q_arr.ctx });
        }
        if (out.map.count() == 0) return error.NoWeightFiles;
        return out;
    }

    pub fn get(self: *const @This(), name: []const u8) ?mlx.mlx_array {
        return self.map.get(name);
    }

    pub fn count(self: *const @This()) usize {
        return self.map.count();
    }

    pub fn deinit(self: *@This()) void {
        var it = self.map.iterator();
        while (it.next()) |ent| {
            if (ent.value_ptr.ctx != null) _ = qs.mlx.mlx_array_free(.{ .ctx = ent.value_ptr.ctx });
            self.allocator.free(ent.key_ptr.*);
        }
        self.map.deinit(self.allocator);
        self.map = .empty;
    }
} else struct {
    pub fn load(_: std.mem.Allocator, _: []const u8) !@This() {
        return error.QuicksilverDisabled;
    }
    pub fn get(_: *const @This(), _: []const u8) ?mlx.mlx_array {
        return null;
    }
    pub fn count(_: *const @This()) usize {
        return 0;
    }
    pub fn deinit(_: *@This()) void {}
};

/// Overridden `kit.weights` namespace: routes `weights.load.loadWeightsSingleFile` natively
/// through Quicksilver when `zeroMlxEnabled()` (used by `dflash2.zig`).
pub const weights = struct {
    pub const resident = raw.weights.resident;
    pub const lora = raw.weights.lora;
    pub const shard = raw.weights.shard;

    pub const load = struct {
        pub const LoadOpts = raw.weights.load.LoadOpts;
        pub const KeepKey = raw.weights.load.KeepKey;
        pub const Owners = raw.weights.load.Owners;
        pub const Carriers = raw.weights.load.Carriers;
        pub const indexOwners = raw.weights.load.indexOwners;
        pub const loadWeights = raw.weights.load.loadWeights;
        pub const loadWeightsOpt = raw.weights.load.loadWeightsOpt;
        pub const loadWeightsWithVision = raw.weights.load.loadWeightsWithVision;
        pub const loadWeightsFromOpenDir = raw.weights.load.loadWeightsFromOpenDir;
        pub const loadWeightsFile = raw.weights.load.loadWeightsFile;

        pub const Weights = union(enum) {
            raw_w: raw.weights.load.Weights,
            native_w: NativeSingleFileWeights,

            pub fn get(self: *const Weights, name: []const u8) ?mlx.mlx_array {
                return switch (self.*) {
                    .raw_w => |*w| w.get(name),
                    .native_w => |*w| w.get(name),
                };
            }

            pub fn count(self: *const Weights) usize {
                return switch (self.*) {
                    .raw_w => |*w| w.count(),
                    .native_w => |*w| w.count(),
                };
            }

            pub fn deinit(self: *Weights) void {
                switch (self.*) {
                    .raw_w => |*w| w.deinit(),
                    .native_w => |*w| w.deinit(),
                }
            }
        };

        pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
            if (comptime has_quicksilver) {
                if (zeroMlxEnabled()) {
                    return .{ .native_w = try NativeSingleFileWeights.load(allocator, abs_path) };
                }
            }
            return .{ .raw_w = try raw.weights.load.loadWeightsSingleFile(allocator, abs_path) };
        }
    };
};

// ── Explicit Host <-> Plugin ABI Edge Marshallers (Zero-MLX Boundary ONLY) ───

/// Imports a `raw.mlx.mlx_array` arriving from `mlx-serve` across the plugin ABI into a fresh
/// Quicksilver `qs.mlx.mlx_array` (returned as `mlx.mlx_array`). Borrows `raw_arr`.
pub fn importEdgeArray(raw_arr: raw.mlx.mlx_array) !mlx.mlx_array {
    if (raw_arr.ctx == null) return .{ .ctx = null };
    if (comptime has_quicksilver) {
        var avail: bool = false;
        if (raw.mlx._mlx_array_is_available(&avail, raw_arr) != 0 or !avail) {
            try raw.mlx.check(raw.mlx.mlx_array_eval(raw_arr));
        }

        var src_arr = raw_arr;
        var owned_contig = false;
        defer if (owned_contig) {
            _ = raw.mlx.mlx_array_free(src_arr);
        };

        var is_contig: bool = false;
        if (raw_extern._mlx_array_is_row_contiguous(&is_contig, raw_arr) != 0 or !is_contig) {
            var c_arr = raw.mlx.mlx_array_new();
            errdefer _ = raw.mlx.mlx_array_free(c_arr);
            const s_raw = raw.mlx.gpuStream();
            defer _ = raw.mlx.mlx_stream_free(s_raw);
            try raw.mlx.check(raw.mlx.mlx_contiguous(&c_arr, raw_arr, false, s_raw));
            try raw.mlx.check(raw.mlx.mlx_array_eval(c_arr));
            src_arr = c_arr;
            owned_contig = true;
        }

        const ndim = raw.mlx.mlx_array_ndim(src_arr);
        if (ndim > 8) return error.InvalidEdgeRank;
        var sh_buf: [8]c_int = @splat(0);
        if (ndim > 0) {
            const sp = raw.mlx.mlx_array_shape(src_arr);
            for (0..ndim) |i| sh_buf[i] = sp[i];
        }

        const dt = raw.mlx.mlx_array_dtype(src_arr);
        const elem_cnt = raw.mlx.mlx_array_size(src_arr);
        const data_ptr: ?*const anyopaque = if (elem_cnt == 0) null else switch (dt) {
            .bool_ => @ptrCast(raw.mlx.mlx_array_data_bool(src_arr) orelse return error.EdgeArrayUnreadable),
            .uint8 => @ptrCast(raw.mlx.mlx_array_data_uint8(src_arr) orelse return error.EdgeArrayUnreadable),
            .uint16 => @ptrCast(raw.mlx.mlx_array_data_uint16(src_arr) orelse return error.EdgeArrayUnreadable),
            .uint32 => @ptrCast(raw.mlx.mlx_array_data_uint32(src_arr) orelse return error.EdgeArrayUnreadable),
            .uint64 => @ptrCast(raw.mlx.mlx_array_data_uint64(src_arr) orelse return error.EdgeArrayUnreadable),
            .int8 => @ptrCast(raw_extern.mlx_array_data_int8(src_arr) orelse return error.EdgeArrayUnreadable),
            .int16 => @ptrCast(raw_extern.mlx_array_data_int16(src_arr) orelse return error.EdgeArrayUnreadable),
            .int32 => @ptrCast(raw.mlx.mlx_array_data_int32(src_arr) orelse return error.EdgeArrayUnreadable),
            .int64 => @ptrCast(raw_extern.mlx_array_data_int64(src_arr) orelse return error.EdgeArrayUnreadable),
            .float16 => @ptrCast(raw.mlx.mlx_array_data_float16(src_arr) orelse return error.EdgeArrayUnreadable),
            .float32 => @ptrCast(raw.mlx.mlx_array_data_float32(src_arr) orelse return error.EdgeArrayUnreadable),
            .bfloat16 => @ptrCast(raw.mlx.mlx_array_data_bfloat16(src_arr) orelse return error.EdgeArrayUnreadable),
            else => return error.UnsupportedEdgeDType,
        };

        const qs_dt: qs.mlx.mlx_dtype = @enumFromInt(@intFromEnum(dt));
        const q_arr = qs.mlx.mlx_array_new_data(data_ptr, &sh_buf, @intCast(ndim), qs_dt);
        if (q_arr.ctx == null) return error.OutOfMemory;
        return .{ .ctx = q_arr.ctx };
    } else {
        return raw_arr;
    }
}

const SuppressMaskCacheSlot = struct {
    raw_data_ptr: usize = 0,
    elem_cnt: usize = 0,
    raw_hold: raw.mlx.mlx_array = .{ .ctx = null },
    qs_hold: qs.mlx.mlx_array = .{ .ctx = null },
};

var g_suppress_cache_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_suppress_cache: [8]SuppressMaskCacheSlot = @splat(.{});
var g_suppress_cache_next: usize = 0;

/// Identity-preserving Zero-MLX edge import for read-only `suppress_mask` (`[vocab] bool`).
/// Retaining `raw_hold` guarantees no other Stock MLX array can reuse `raw_data_ptr` while cached,
/// so returning a refcounted share of `qs_hold` preserves exact buffer-address identity across rounds
/// (`draft_overlap.maskKey()` hits 100% instead of allocating a fresh buffer and dropping every draft)
/// while also eliminating the per-round 248 KB host->GPU copy.
pub fn importEdgeSuppressMask(raw_arr: raw.mlx.mlx_array) !mlx.mlx_array {
    if (raw_arr.ctx == null) return .{ .ctx = null };
    if (comptime has_quicksilver) {
        var avail: bool = false;
        if (raw.mlx._mlx_array_is_available(&avail, raw_arr) != 0 or !avail) {
            try raw.mlx.check(raw.mlx.mlx_array_eval(raw_arr));
        }
        var is_contig: bool = false;
        const dt = raw.mlx.mlx_array_dtype(raw_arr);
        const ndim = raw.mlx.mlx_array_ndim(raw_arr);
        const elem_cnt = raw.mlx.mlx_array_size(raw_arr);
        if (dt == .bool_ and ndim == 1 and elem_cnt > 0 and
            raw_extern._mlx_array_is_row_contiguous(&is_contig, raw_arr) == 0 and is_contig)
        {
            if (raw.mlx.mlx_array_data_bool(raw_arr)) |raw_ptr| {
                const key_ptr = @intFromPtr(raw_ptr);
                {
                    _ = std.c.pthread_mutex_lock(&g_suppress_cache_mu);
                    defer _ = std.c.pthread_mutex_unlock(&g_suppress_cache_mu);
                    for (&g_suppress_cache) |*slot| {
                        if (slot.qs_hold.ctx != null and slot.raw_data_ptr == key_ptr and slot.elem_cnt == elem_cnt) {
                            var dup = qs.mlx.mlx_array_new();
                            if (qs.mlx.mlx_array_set(&dup, slot.qs_hold) == 0 and dup.ctx != null) {
                                return .{ .ctx = dup.ctx };
                            }
                            _ = qs.mlx.mlx_array_free(dup);
                        }
                    }
                }
                const imported = try importEdgeArray(raw_arr);
                errdefer _ = qs.mlx.mlx_array_free(.{ .ctx = imported.ctx });
                var raw_hold = raw.mlx.mlx_array_new();
                var qs_hold = qs.mlx.mlx_array_new();
                if (raw.mlx.mlx_array_set(&raw_hold, raw_arr) == 0 and raw_hold.ctx != null and
                    qs.mlx.mlx_array_set(&qs_hold, .{ .ctx = imported.ctx }) == 0 and qs_hold.ctx != null)
                {
                    var evict_raw: raw.mlx.mlx_array = .{ .ctx = null };
                    var evict_qs: qs.mlx.mlx_array = .{ .ctx = null };
                    var hit_dup: qs.mlx.mlx_array = .{ .ctx = null };
                    {
                        _ = std.c.pthread_mutex_lock(&g_suppress_cache_mu);
                        defer _ = std.c.pthread_mutex_unlock(&g_suppress_cache_mu);
                        // Re-check for a concurrent insert of the same key.
                        var found_existing = false;
                        for (&g_suppress_cache) |*slot| {
                            if (slot.qs_hold.ctx != null and slot.raw_data_ptr == key_ptr and slot.elem_cnt == elem_cnt) {
                                found_existing = true;
                                var dup = qs.mlx.mlx_array_new();
                                if (qs.mlx.mlx_array_set(&dup, slot.qs_hold) == 0 and dup.ctx != null) {
                                    hit_dup = dup;
                                } else {
                                    _ = qs.mlx.mlx_array_free(dup);
                                }
                                break;
                            }
                        }
                        if (found_existing) {
                            evict_raw = raw_hold;
                            evict_qs = qs_hold;
                        } else {
                            const idx = g_suppress_cache_next % g_suppress_cache.len;
                            g_suppress_cache_next +%= 1;
                            evict_raw = g_suppress_cache[idx].raw_hold;
                            evict_qs = g_suppress_cache[idx].qs_hold;
                            g_suppress_cache[idx] = .{
                                .raw_data_ptr = key_ptr,
                                .elem_cnt = elem_cnt,
                                .raw_hold = raw_hold,
                                .qs_hold = qs_hold,
                            };
                        }
                    }
                    if (evict_raw.ctx != null) _ = raw.mlx.mlx_array_free(evict_raw);
                    if (evict_qs.ctx != null) _ = qs.mlx.mlx_array_free(evict_qs);
                    if (hit_dup.ctx != null) {
                        _ = qs.mlx.mlx_array_free(.{ .ctx = imported.ctx });
                        return .{ .ctx = hit_dup.ctx };
                    }
                } else {
                    if (raw_hold.ctx != null) _ = raw.mlx.mlx_array_free(raw_hold);
                    if (qs_hold.ctx != null) _ = qs.mlx.mlx_array_free(qs_hold);
                }
                return imported;
            }
        }
        return importEdgeArray(raw_arr);
    } else {
        return raw_arr;
    }
}

/// Drains all pinned host/Quicksilver suppress-mask cache slots (called from `serve.unload()`).
/// Safe even if other instances hold cloned shares because each caller retains its own refcount.
pub fn clearSuppressMaskCache() void {
    if (comptime !has_quicksilver) return;
    var drained: [8]SuppressMaskCacheSlot = @splat(.{});
    {
        _ = std.c.pthread_mutex_lock(&g_suppress_cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_suppress_cache_mu);
        drained = g_suppress_cache;
        g_suppress_cache = @splat(.{});
        g_suppress_cache_next = 0;
    }
    for (drained) |slot| {
        if (slot.raw_hold.ctx != null) _ = raw.mlx.mlx_array_free(slot.raw_hold);
        if (slot.qs_hold.ctx != null) _ = qs.mlx.mlx_array_free(slot.qs_hold);
    }
}

/// Exports a Quicksilver `qs.mlx.mlx_array` (passed as `mlx.mlx_array`) into a fresh
/// `raw.mlx.mlx_array` for `mlx-serve` to consume (e.g. logits / hidden / captured / draft_probs).
/// Borrows `qs_arr`; caller frees `qs_arr`.
pub fn exportEdgeArray(qs_arr: mlx.mlx_array) !raw.mlx.mlx_array {
    if (qs_arr.ctx == null) return .{ .ctx = null };
    if (comptime has_quicksilver) {
        var src_qs: qs.mlx.mlx_array = .{ .ctx = qs_arr.ctx };
        var owned_contig = false;
        defer if (owned_contig) {
            _ = qs.mlx.mlx_array_free(src_qs);
        };

        var is_contig: bool = false;
        if (qs.mlx._mlx_array_is_row_contiguous(&is_contig, src_qs) != 0 or !is_contig) {
            var c_qs = qs.mlx.mlx_array_new();
            errdefer _ = qs.mlx.mlx_array_free(c_qs);
            if (qs.mlx.mlx_contiguous(&c_qs, src_qs, false, qs.mlx.gpuStream()) != 0) {
                return error.MlxError;
            }
            src_qs = c_qs;
            owned_contig = true;
        }

        const ndim = qs.mlx.mlx_array_ndim(src_qs);
        if (ndim > 8) return error.InvalidEdgeRank;
        var sh_buf: [8]c_int = @splat(0);
        if (ndim > 0) {
            const sp = qs.mlx.mlx_array_shape(src_qs);
            for (0..ndim) |i| sh_buf[i] = sp[i];
        }

        const dt: raw.mlx.mlx_dtype = @enumFromInt(@intFromEnum(qs.mlx.mlx_array_dtype(src_qs)));
        const elem_cnt = qs.mlx.mlx_array_size(src_qs);
        const data_ptr: ?*const anyopaque = if (elem_cnt == 0)
            null
        else
            @ptrCast(qs.mlx.mlx_array_data_raw(src_qs) orelse return error.EdgeArrayUnreadable);

        const out_raw = raw.mlx.mlx_array_new_data(data_ptr, &sh_buf, @intCast(ndim), dt);
        if (out_raw.ctx == null) return error.OutOfMemory;
        return out_raw;
    } else {
        return qs_arr;
    }
}

/// Frees a `raw.mlx.mlx_array` created by `exportEdgeArray` (e.g. on partial-export cleanup).
pub fn freeEdgeArray(raw_arr: raw.mlx.mlx_array) void {
    if (raw_arr.ctx != null) _ = raw.mlx.mlx_array_free(raw_arr);
}

/// Wrapped `kit.mlx` namespace: identical types and signatures to `raw.mlx`.
/// - When `zeroMlxEnabled()` is true: 100% of calls route directly to `qs.mlx.*` (ZERO `libmlx`
///   calls, ZERO `metal_launch`/`mlxlc` calls, ZERO `quicksilver_bridge` tag calls).
/// - When `zeroMlxEnabled()` is false: routes custom Metal kernels through `metal_launch` and
///   optional `quicksilver_bridge` capture sessions, falling back to `raw.mlx`.
pub const mlx = struct {
    const base = raw.mlx;
    const qs_b = raw_qs_b;

    comptime {
        if (has_quicksilver) {
            std.debug.assert(@sizeOf(base.mlx_array) == @sizeOf(qs.mlx.mlx_array) and @alignOf(base.mlx_array) == @alignOf(qs.mlx.mlx_array));
            std.debug.assert(@sizeOf(base.mlx_stream) == @sizeOf(qs.mlx.mlx_stream) and @alignOf(base.mlx_stream) == @alignOf(qs.mlx.mlx_stream));
            std.debug.assert(@sizeOf(base.mlx_device) == @sizeOf(qs.mlx.mlx_device) and @alignOf(base.mlx_device) == @alignOf(qs.mlx.mlx_device));
            std.debug.assert(@sizeOf(base.mlx_device_info) == @sizeOf(qs.mlx.mlx_device_info) and @alignOf(base.mlx_device_info) == @alignOf(qs.mlx.mlx_device_info));
            std.debug.assert(@sizeOf(base.mlx_device_type) == @sizeOf(qs.mlx.mlx_device_type) and @alignOf(base.mlx_device_type) == @alignOf(qs.mlx.mlx_device_type));
            std.debug.assert(@sizeOf(base.mlx_string) == @sizeOf(qs.mlx.mlx_string) and @alignOf(base.mlx_string) == @alignOf(qs.mlx.mlx_string));
            std.debug.assert(@sizeOf(base.mlx_vector_array) == @sizeOf(qs.mlx.mlx_vector_array) and @alignOf(base.mlx_vector_array) == @alignOf(qs.mlx.mlx_vector_array));
            std.debug.assert(@sizeOf(base.mlx_vector_string) == @sizeOf(qs.mlx.mlx_vector_string) and @alignOf(base.mlx_vector_string) == @alignOf(qs.mlx.mlx_vector_string));
            std.debug.assert(@sizeOf(base.mlx_closure) == @sizeOf(qs.mlx.mlx_closure) and @alignOf(base.mlx_closure) == @alignOf(qs.mlx.mlx_closure));
            std.debug.assert(@sizeOf(base.mlx_fast_metal_kernel) == @sizeOf(qs.mlx.mlx_fast_metal_kernel));
            std.debug.assert(@sizeOf(base.mlx_fast_metal_kernel_config) == @sizeOf(qs.mlx.mlx_fast_metal_kernel_config));
        }
    }

    inline fn toQsArr(a: base.mlx_array) qs.mlx.mlx_array {
        return .{ .ctx = a.ctx };
    }
    inline fn fromQsArr(a: qs.mlx.mlx_array) base.mlx_array {
        return .{ .ctx = a.ctx };
    }
    inline fn toQsArrPtr(p: *base.mlx_array) *qs.mlx.mlx_array {
        return @ptrCast(p);
    }
    inline fn toQsStream(s: base.mlx_stream) qs.mlx.mlx_stream {
        return .{ .ctx = s.ctx };
    }
    inline fn fromQsStream(s: qs.mlx.mlx_stream) base.mlx_stream {
        return .{ .ctx = s.ctx };
    }
    inline fn toQsStreamPtr(p: *base.mlx_stream) *qs.mlx.mlx_stream {
        return @ptrCast(p);
    }
    inline fn toQsDev(d: base.mlx_device) qs.mlx.mlx_device {
        return .{ .ctx = d.ctx };
    }
    inline fn fromQsDev(d: qs.mlx.mlx_device) base.mlx_device {
        return .{ .ctx = d.ctx };
    }
    inline fn toQsDevPtr(p: *base.mlx_device) *qs.mlx.mlx_device {
        return @ptrCast(p);
    }
    inline fn toQsDevInfo(d: base.mlx_device_info) qs.mlx.mlx_device_info {
        return .{ .ctx = d.ctx };
    }
    inline fn fromQsDevInfo(d: qs.mlx.mlx_device_info) base.mlx_device_info {
        return .{ .ctx = d.ctx };
    }
    inline fn toQsDevInfoPtr(p: *base.mlx_device_info) *qs.mlx.mlx_device_info {
        return @ptrCast(p);
    }
    inline fn toQsDevType(dt: base.mlx_device_type) qs.mlx.mlx_device_type {
        return @enumFromInt(@intFromEnum(dt));
    }
    inline fn toQsDevTypePtr(p: *base.mlx_device_type) *qs.mlx.mlx_device_type {
        return @ptrCast(p);
    }
    inline fn toQsStr(s: base.mlx_string) qs.mlx.mlx_string {
        return .{ .ctx = s.ctx };
    }
    inline fn fromQsStr(s: qs.mlx.mlx_string) base.mlx_string {
        return .{ .ctx = s.ctx };
    }
    inline fn toQsStrPtr(p: *base.mlx_string) *qs.mlx.mlx_string {
        return @ptrCast(p);
    }
    inline fn toQsVec(v: base.mlx_vector_array) qs.mlx.mlx_vector_array {
        return .{ .ctx = v.ctx };
    }
    inline fn fromQsVec(v: qs.mlx.mlx_vector_array) base.mlx_vector_array {
        return .{ .ctx = v.ctx };
    }
    inline fn toQsVecPtr(p: *base.mlx_vector_array) *qs.mlx.mlx_vector_array {
        return @ptrCast(p);
    }
    inline fn toQsVecStr(v: base.mlx_vector_string) qs.mlx.mlx_vector_string {
        return .{ .ctx = v.ctx };
    }
    inline fn fromQsVecStr(v: qs.mlx.mlx_vector_string) base.mlx_vector_string {
        return .{ .ctx = v.ctx };
    }
    inline fn toQsKern(k: base.mlx_fast_metal_kernel) qs.mlx.mlx_fast_metal_kernel {
        return .{ .ctx = k.ctx };
    }
    inline fn fromQsKern(k: qs.mlx.mlx_fast_metal_kernel) base.mlx_fast_metal_kernel {
        return .{ .ctx = k.ctx };
    }
    inline fn toQsCfg(c: base.mlx_fast_metal_kernel_config) qs.mlx.mlx_fast_metal_kernel_config {
        return .{ .ctx = c.ctx };
    }
    inline fn fromQsCfg(c: qs.mlx.mlx_fast_metal_kernel_config) base.mlx_fast_metal_kernel_config {
        return .{ .ctx = c.ctx };
    }
    inline fn toQsCls(c: base.mlx_closure) qs.mlx.mlx_closure {
        return .{ .ctx = c.ctx };
    }
    inline fn fromQsCls(c: qs.mlx.mlx_closure) base.mlx_closure {
        return .{ .ctx = c.ctx };
    }
    inline fn toQsClsPtr(p: *base.mlx_closure) *qs.mlx.mlx_closure {
        return @ptrCast(p);
    }
    inline fn toQsMapArr(m: base.mlx_map_string_to_array) qs.mlx.mlx_map_string_to_array {
        return .{ .ctx = m.ctx };
    }
    inline fn fromQsMapArr(m: qs.mlx.mlx_map_string_to_array) base.mlx_map_string_to_array {
        return .{ .ctx = m.ctx };
    }
    inline fn toQsMapStr(m: base.mlx_map_string_to_string) qs.mlx.mlx_map_string_to_string {
        return .{ .ctx = m.ctx };
    }
    inline fn fromQsMapStr(m: qs.mlx.mlx_map_string_to_string) base.mlx_map_string_to_string {
        return .{ .ctx = m.ctx };
    }
    inline fn toQsDtype(dt: base.mlx_dtype) qs.mlx.mlx_dtype {
        return @enumFromInt(@intFromEnum(dt));
    }
    inline fn fromQsDtype(dt: qs.mlx.mlx_dtype) base.mlx_dtype {
        return @enumFromInt(@intFromEnum(dt));
    }
    inline fn toQsOptInt(o: base.mlx_optional_int) qs.mlx.mlx_optional_int {
        return .{ .value = o.value, .has_value = o.has_value };
    }
    inline fn toQsOptFloat(o: base.mlx_optional_float) qs.mlx.mlx_optional_float {
        return .{ .value = o.value, .has_value = o.has_value };
    }
    inline fn toQsOptDtype(o: base.mlx_optional_dtype) qs.mlx.mlx_optional_dtype {
        return .{ .value = toQsDtype(o.value), .has_value = o.has_value };
    }

    // ── Custom Metal Kernel Seam ─────────────────────────────────────────────

    var g_qs_kern_names_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var g_qs_kern_names: std.AutoHashMapUnmanaged(usize, []u8) = .{};

    fn recordQsKernelName(ctx: ?*anyopaque, name: [*:0]const u8) void {
        const key = @intFromPtr(ctx orelse return);
        const dup = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return;
        _ = std.c.pthread_mutex_lock(&g_qs_kern_names_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_qs_kern_names_mu);
        const prev = g_qs_kern_names.fetchPut(std.heap.c_allocator, key, dup) catch {
            std.heap.c_allocator.free(dup);
            if (g_qs_kern_names.fetchRemove(key)) |stale| std.heap.c_allocator.free(stale.value);
            return;
        };
        if (prev) |old| std.heap.c_allocator.free(old.value);
    }

    fn forgetQsKernelName(ctx: ?*anyopaque) void {
        const key = @intFromPtr(ctx orelse return);
        _ = std.c.pthread_mutex_lock(&g_qs_kern_names_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_qs_kern_names_mu);
        if (g_qs_kern_names.fetchRemove(key)) |old| {
            std.heap.c_allocator.free(old.value);
        }
    }

    fn lookupQsKernelName(ctx: ?*anyopaque, buf: []u8) []const u8 {
        const key = @intFromPtr(ctx orelse return "<null>");
        _ = std.c.pthread_mutex_lock(&g_qs_kern_names_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_qs_kern_names_mu);
        const s = g_qs_kern_names.get(key) orelse return "<unknown>";
        const n = @min(s.len, buf.len);
        @memcpy(buf[0..n], s[0..n]);
        return buf[0..n];
    }

    pub fn mlx_fast_metal_kernel_new(
        name: [*:0]const u8,
        input_names: base.mlx_vector_string,
        output_names: base.mlx_vector_string,
        source: [*:0]const u8,
        header: [*:0]const u8,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) base.mlx_fast_metal_kernel {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const k = fromQsKern(qs.mlx.mlx_fast_metal_kernel_new(
                    name,
                    toQsVecStr(input_names),
                    toQsVecStr(output_names),
                    source,
                    header,
                    ensure_row_contiguous,
                    atomic_outputs,
                ));
                recordQsKernelName(k.ctx, name);
                return k;
            }
        }
        const k = metal_launch.mlx_fast_metal_kernel_new(
            name,
            input_names,
            output_names,
            source,
            header,
            ensure_row_contiguous,
            atomic_outputs,
        );
        qs_b.recordKernelNew(k, name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
        return k;
    }

    pub fn mlx_fast_metal_kernel_free(k: base.mlx_fast_metal_kernel) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                forgetQsKernelName(k.ctx);
                return qs.mlx.mlx_fast_metal_kernel_free(toQsKern(k));
            }
        }
        qs_b.recordKernelFree(k);
        return metal_launch.mlx_fast_metal_kernel_free(k);
    }

    pub fn mlx_fast_metal_kernel_apply(
        res: *base.mlx_vector_array,
        kernel: base.mlx_fast_metal_kernel,
        inputs: base.mlx_vector_array,
        cfg: base.mlx_fast_metal_kernel_config,
        stream: base.mlx_stream,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const rc = qs.mlx.mlx_fast_metal_kernel_apply(
                    toQsVecPtr(res),
                    toQsKern(kernel),
                    toQsVec(inputs),
                    toQsCfg(cfg),
                    toQsStream(stream),
                );
                if (rc != 0) {
                    var nbuf: [128]u8 = undefined;
                    const kname = lookupQsKernelName(kernel.ctx, &nbuf);
                    raw.log.err("[qwen4_hint8][zero-mlx] mlx_fast_metal_kernel_apply failed: rc={d} kernel={s}\n", .{ rc, kname });
                }
                return rc;
            }
        }
        if (qs_b.hookFastMetalKernelApply(res, kernel, inputs, cfg)) |rc| return rc;
        return metal_launch.mlx_fast_metal_kernel_apply(res, kernel, inputs, cfg, stream);
    }

    pub fn mlx_fast_metal_kernel_config_new() base.mlx_fast_metal_kernel_config {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsCfg(qs.mlx.mlx_fast_metal_kernel_config_new());
        }
        const c = base.mlx_fast_metal_kernel_config_new();
        qs_b.recordConfigNew(c);
        return c;
    }

    pub fn mlx_fast_metal_kernel_config_free(c: base.mlx_fast_metal_kernel_config) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_free(toQsCfg(c));
        }
        qs_b.recordConfigFree(c);
        return base.mlx_fast_metal_kernel_config_free(c);
    }

    pub fn mlx_fast_metal_kernel_config_add_output_arg(
        c: base.mlx_fast_metal_kernel_config,
        shape: [*]const c_int,
        size: usize,
        dtype: base.mlx_dtype,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_output_arg(toQsCfg(c), shape, size, toQsDtype(dtype));
        }
        qs_b.recordConfigAddOutputArg(c, shape, size, dtype);
        return base.mlx_fast_metal_kernel_config_add_output_arg(c, shape, size, dtype);
    }

    pub fn mlx_fast_metal_kernel_config_set_grid(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_grid(toQsCfg(c), x, y, z);
        }
        qs_b.recordConfigSetGrid(c, x, y, z);
        return base.mlx_fast_metal_kernel_config_set_grid(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_thread_group(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_thread_group(toQsCfg(c), x, y, z);
        }
        qs_b.recordConfigSetThreadGroup(c, x, y, z);
        return base.mlx_fast_metal_kernel_config_set_thread_group(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_init_value(c: base.mlx_fast_metal_kernel_config, val: f32) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_init_value(toQsCfg(c), val);
        }
        qs_b.recordConfigSetInitValue(c, val);
        return base.mlx_fast_metal_kernel_config_set_init_value(c, val);
    }

    pub fn mlx_fast_metal_kernel_config_set_verbose(c: base.mlx_fast_metal_kernel_config, verbose: bool) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_verbose(toQsCfg(c), verbose);
        }
        return base.mlx_fast_metal_kernel_config_set_verbose(c, verbose);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_int(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: c_int) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_template_arg_int(toQsCfg(c), name, val);
        }
        qs_b.recordConfigAddTemplateInt(c, name, val);
        return base.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(toQsCfg(c), name, val);
        }
        qs_b.recordConfigAddTemplateBool(c, name, val);
        return base.mlx_fast_metal_kernel_config_add_template_arg_bool(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, dtype: base.mlx_dtype) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(toQsCfg(c), name, toQsDtype(dtype));
        }
        qs_b.recordConfigAddTemplateDtype(c, name, dtype);
        return base.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, name, dtype);
    }

    // ── Device, Stream, Memory, String & Error Helpers ───────────────────────

    pub fn check(ret: c_int) !void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.check(ret);
        }
        return base.check(ret);
    }

    pub fn checkError() !void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                if (qs.mlx.errorPending()) return error.MlxError;
                return;
            }
        }
        return base.checkError();
    }

    pub fn checkErrorDecode() !void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                if (qs.mlx.errorPending()) return error.MlxError;
                return;
            }
        }
        return base.checkErrorDecode();
    }

    pub fn installErrorHandler() void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                qs.mlx.installErrorHandler();
                return;
            }
        }
        base.installErrorHandler();
    }

    pub fn errorPending() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.errorPending();
        }
        return base.errorPending();
    }

    pub fn takeError(buf: []u8) ?[]const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.takeError(buf);
        }
        return base.takeError(buf);
    }

    pub fn dropLatchedErrorUnless(had_error: bool) void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                qs.mlx.dropLatchedErrorUnless(had_error);
                return;
            }
        }
        base.dropLatchedErrorUnless(had_error);
    }

    pub fn latchErrorForTest(msg: [:0]const u8) void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                qs.mlx.latchErrorForTest(msg);
                return;
            }
        }
        base.latchErrorForTest(msg);
    }

    pub fn armLatchingFaultForTest(k: u64) void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                qs.mlx.armLatchingFaultForTest(k);
                return;
            }
        }
        base.armLatchingFaultForTest(k);
    }

    pub fn latchingFaultFiredForTest() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.latchingFaultFiredForTest();
        }
        return base.latchingFaultFiredForTest();
    }

    pub fn mlx_set_error_handler(handler: base.mlx_error_handler_func, data: ?*anyopaque, dtor: ?*const fn (?*anyopaque) callconv(.c) void) void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                qs.mlx.mlx_set_error_handler(handler, data, dtor);
                return;
            }
        }
        base.mlx_set_error_handler(handler, data, dtor);
    }

    pub fn drainGpu() void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                _ = qs.mlx.mlx_synchronize(qs.mlx.gpuStream());
                return;
            }
        }
        base.drainGpu();
    }

    pub fn mlx_metal_is_available(res: *bool) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_metal_is_available(res);
        }
        return base.mlx_metal_is_available(res);
    }

    pub fn metalKernelsAvailable() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return !qs.mlx.noGpuBackend();
        }
        return base.metalKernelsAvailable();
    }

    pub fn noGpuBackend() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.noGpuBackend();
        }
        return base.noGpuBackend();
    }

    pub fn streamOnGpuDevice(s: base.mlx_stream) bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.streamOnGpuDevice(toQsStream(s));
        }
        return base.streamOnGpuDevice(s);
    }

    pub fn streamIsGpu(s: base.mlx_stream) bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.streamIsGpu(toQsStream(s));
        }
        return base.streamIsGpu(s);
    }

    pub fn gpuStream() base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.gpuStream());
        }
        return base.gpuStream();
    }

    pub fn weightLoadStream() base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.gpuStream());
        }
        return base.weightLoadStream();
    }

    pub fn virtualGpu() bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.virtualGpu();
        }
        return base.virtualGpu();
    }

    pub fn maxBufferLength() usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.maxBufferLength();
        }
        return base.maxBufferLength();
    }

    pub fn maxRecommendedWorkingSet() usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.maxRecommendedWorkingSet();
        }
        return base.maxRecommendedWorkingSet();
    }

    pub fn mlx_device_new() base.mlx_device {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsDev(qs.mlx.mlx_device_new());
        }
        return base.mlx_device_new();
    }

    pub fn mlx_device_new_type(dtype: base.mlx_device_type, index: c_int) base.mlx_device {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsDev(qs.mlx.mlx_device_new_type(toQsDevType(dtype), index));
        }
        return base.mlx_device_new_type(dtype, index);
    }

    pub fn mlx_device_free(dev: base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_free(toQsDev(dev));
        }
        return base.mlx_device_free(dev);
    }

    pub fn mlx_device_is_available(avail: *bool, dev: base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_is_available(avail, toQsDev(dev));
        }
        return base.mlx_device_is_available(avail, dev);
    }

    pub fn mlx_device_get_type(dtype: *base.mlx_device_type, dev: base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_get_type(toQsDevTypePtr(dtype), toQsDev(dev));
        }
        return base.mlx_device_get_type(dtype, dev);
    }

    pub fn mlx_get_default_device(dev: *base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_get_default_device(toQsDevPtr(dev));
        }
        return base.mlx_get_default_device(dev);
    }

    pub fn mlx_set_default_device(dev: base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_set_default_device(toQsDev(dev));
        }
        return base.mlx_set_default_device(dev);
    }

    pub fn mlx_device_info_new() base.mlx_device_info {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsDevInfo(qs.mlx.mlx_device_info_new());
        }
        return base.mlx_device_info_new();
    }

    pub fn mlx_device_info_free(info: base.mlx_device_info) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_info_free(toQsDevInfo(info));
        }
        return base.mlx_device_info_free(info);
    }

    pub fn mlx_device_info_get(info: *base.mlx_device_info, dev: base.mlx_device) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_info_get(toQsDevInfoPtr(info), toQsDev(dev));
        }
        return base.mlx_device_info_get(info, dev);
    }

    pub fn mlx_device_info_get_size(res: *usize, info: base.mlx_device_info, key: [*:0]const u8) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_info_get_size(res, toQsDevInfo(info), key);
        }
        return base.mlx_device_info_get_size(res, info, key);
    }

    pub fn mlx_device_info_get_string(res: *[*:0]const u8, info: base.mlx_device_info, key: [*:0]const u8) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_device_info_get_string(res, toQsDevInfo(info), key);
        }
        return base.mlx_device_info_get_string(res, info, key);
    }

    pub fn mlx_default_gpu_stream_new() base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.mlx_default_gpu_stream_new());
        }
        return base.mlx_default_gpu_stream_new();
    }

    pub fn mlx_default_cpu_stream_new() base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.mlx_default_cpu_stream_new());
        }
        return base.mlx_default_cpu_stream_new();
    }

    pub fn mlx_stream_new() base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.mlx_stream_new());
        }
        return base.mlx_stream_new();
    }

    pub fn mlx_stream_new_device(dev: base.mlx_device) base.mlx_stream {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStream(qs.mlx.mlx_stream_new_device(toQsDev(dev)));
        }
        return base.mlx_stream_new_device(dev);
    }

    pub fn mlx_stream_set(dst: *base.mlx_stream, src: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stream_set(toQsStreamPtr(dst), toQsStream(src));
        }
        return base.mlx_stream_set(dst, src);
    }

    pub fn mlx_stream_equal(lhs: base.mlx_stream, rhs: base.mlx_stream) bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stream_equal(toQsStream(lhs), toQsStream(rhs));
        }
        return base.mlx_stream_equal(lhs, rhs);
    }

    pub fn mlx_stream_get_device(dev: *base.mlx_device, stream: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stream_get_device(toQsDevPtr(dev), toQsStream(stream));
        }
        return base.mlx_stream_get_device(dev, stream);
    }

    pub fn mlx_stream_free(s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stream_free(toQsStream(s));
        }
        return base.mlx_stream_free(s);
    }

    pub fn mlx_synchronize(s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_synchronize(toQsStream(s));
        }
        return base.mlx_synchronize(s);
    }

    pub fn mlx_clear_cache() c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_clear_cache();
        }
        return base.mlx_clear_cache();
    }

    pub fn mlx_set_cache_limit(res: *usize, limit: usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_set_cache_limit(res, limit);
        }
        return base.mlx_set_cache_limit(res, limit);
    }

    pub fn mlx_set_memory_limit(res: *usize, limit: usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_set_memory_limit(res, limit);
        }
        return base.mlx_set_memory_limit(res, limit);
    }

    pub fn mlx_set_wired_limit(res: *usize, limit: usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_set_wired_limit(res, limit);
        }
        return base.mlx_set_wired_limit(res, limit);
    }

    pub fn mlx_get_active_memory(res: *usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_get_active_memory(res);
        }
        return base.mlx_get_active_memory(res);
    }

    pub fn mlx_get_cache_memory(res: *usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_get_cache_memory(res);
        }
        return base.mlx_get_cache_memory(res);
    }

    pub fn mlx_get_peak_memory(res: *usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_get_peak_memory(res);
        }
        return base.mlx_get_peak_memory(res);
    }

    pub fn mlx_reset_peak_memory() c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_reset_peak_memory();
        }
        return base.mlx_reset_peak_memory();
    }

    pub fn mlx_string_new() base.mlx_string {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsStr(qs.mlx.mlx_string_new());
        }
        return base.mlx_string_new();
    }

    pub fn mlx_string_data(str: base.mlx_string) [*:0]const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_string_data(toQsStr(str));
        }
        return base.mlx_string_data(str);
    }

    pub fn mlx_string_free(str: base.mlx_string) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_string_free(toQsStr(str));
        }
        return base.mlx_string_free(str);
    }

    pub fn mlx_version(str: *base.mlx_string) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_version(toQsStrPtr(str));
        }
        return base.mlx_version(str);
    }

    pub fn mlx_vector_string_new() base.mlx_vector_string {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVecStr(qs.mlx.mlx_vector_string_new());
        }
        return base.mlx_vector_string_new();
    }

    pub fn mlx_vector_string_new_data(data: [*]const [*:0]const u8, size: usize) base.mlx_vector_string {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVecStr(qs.mlx.mlx_vector_string_new_data(@ptrCast(data), size));
        }
        return base.mlx_vector_string_new_data(data, size);
    }

    pub fn mlx_vector_string_free(vec: base.mlx_vector_string) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_string_free(toQsVecStr(vec));
        }
        return base.mlx_vector_string_free(vec);
    }

    pub fn mlx_closure_new_func_payload(
        fun: *const fn (*base.mlx_vector_array, base.mlx_vector_array, ?*anyopaque) callconv(.c) c_int,
        payload: ?*anyopaque,
        dtor: ?*const fn (?*anyopaque) callconv(.c) void,
    ) base.mlx_closure {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsCls(qs.mlx.mlx_closure_new_func_payload(@ptrCast(fun), payload, dtor));
        }
        return base.mlx_closure_new_func_payload(fun, payload, dtor);
    }

    pub fn mlx_closure_free(cls: base.mlx_closure) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_closure_free(toQsCls(cls));
        }
        return base.mlx_closure_free(cls);
    }

    pub fn mlx_compile(res: *base.mlx_closure, fun: base.mlx_closure, shapeless: bool) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_compile(toQsClsPtr(res), toQsCls(fun), shapeless);
        }
        return base.mlx_compile(res, fun, shapeless);
    }

    pub fn mlx_detail_compile_clear_cache(cache: base.mlx_compile_cache) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_detail_compile_clear_cache(.{ .ctx = cache.ctx });
        }
        return base.mlx_detail_compile_clear_cache(cache);
    }

    pub fn mlx_map_string_to_array_new() base.mlx_map_string_to_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsMapArr(qs.mlx.mlx_map_string_to_array_new());
        }
        return base.mlx_map_string_to_array_new();
    }

    pub fn mlx_map_string_to_array_free(map: base.mlx_map_string_to_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_free(toQsMapArr(map));
        }
        return base.mlx_map_string_to_array_free(map);
    }

    pub fn mlx_map_string_to_string_new() base.mlx_map_string_to_string {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsMapStr(qs.mlx.mlx_map_string_to_string_new());
        }
        return base.mlx_map_string_to_string_new();
    }

    pub fn mlx_map_string_to_string_free(map: base.mlx_map_string_to_string) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_string_free(toQsMapStr(map));
        }
        return base.mlx_map_string_to_string_free(map);
    }

    pub fn mlx_random_seed(seed: u64) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_seed(seed);
        }
        return base.mlx_random_seed(seed);
    }

    // ── Array & Compute Ops ──────────────────────────────────────────────────

    pub fn getShape(a: base.mlx_array) []const c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.getShape(toQsArr(a));
        }
        if (qs_b.isQsArray(a)) {
            const p = qs_b.hookArrayShape(a) orelse return &.{};
            const n = qs_b.hookArrayNdim(a) orelse return &.{};
            return p[0..n];
        }
        return base.getShape(a);
    }

    pub fn mlx_array_new() base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new());
        }
        if (qs_b.inSession()) return qs_b.hookArrayNew() orelse .{ .ctx = null };
        return base.mlx_array_new();
    }

    pub fn mlx_array_free(a: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_free(toQsArr(a));
        }
        if (qs_b.hookArrayFree(a)) return 0;
        return base.mlx_array_free(a);
    }

    pub fn mlx_array_set(dst: *base.mlx_array, src: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_set(toQsArrPtr(dst), toQsArr(src));
        }
        if (qs_b.hookArraySet(dst, src)) |rc| return rc;
        if (qs_b.isQsArray(dst.*) or qs_b.isQsArray(src)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_set(dst, src);
    }

    pub fn mlx_array_new_data(data: ?*const anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_data(data, shape, dim, toQsDtype(dtype)));
        }
        if (qs_b.hookArrayNewData(data, shape, dim, dtype)) |a| return a;
        return base.mlx_array_new_data(data, shape, dim, dtype);
    }

    pub fn mlx_array_new_float(val: f32) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_float(val));
        }
        if (qs_b.hookArrayNewFloat(val)) |a| return a;
        return base.mlx_array_new_float(val);
    }

    pub fn mlx_array_new_int(val: c_int) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_int(val));
        }
        if (qs_b.hookArrayNewInt(val)) |a| return a;
        return base.mlx_array_new_int(val);
    }

    pub fn mlx_array_new_bool(val: bool) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_bool(val));
        }
        if (qs_b.hookArrayNewBool(val)) |a| return a;
        return base.mlx_array_new_bool(val);
    }

    pub fn mlx_array_eval(a: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_eval(toQsArr(a));
        }
        if (qs_b.hookArrayEval(a)) return 0;
        return base.mlx_array_eval(a);
    }

    pub fn mlx_eval(v: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_eval(toQsVec(v));
        }
        if (qs_b.hookEval(v)) return 0;
        return base.mlx_eval(v);
    }

    pub fn mlx_async_eval(v: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_async_eval(toQsVec(v));
        }
        if (qs_b.hookEval(v)) return 0;
        return base.mlx_async_eval(v);
    }

    pub fn mlx_transpose_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_transpose_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, toQsStream(s));
        }
        if (qs_b.hookTransposeAxes(res, a, axes, axes_num)) |rc| return rc;
        return base.mlx_transpose_axes(res, a, axes, axes_num, s);
    }

    pub fn mlx_full(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, vals: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_full(toQsArrPtr(res), shape, shape_num, toQsArr(vals), toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.hookFull(res, shape, shape_num, vals, dtype)) |rc| return rc;
        return base.mlx_full(res, shape, shape_num, vals, dtype, s);
    }

    pub fn mlx_array_dtype(a: base.mlx_array) base.mlx_dtype {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsDtype(qs.mlx.mlx_array_dtype(toQsArr(a)));
        }
        if (qs_b.hookArrayDtype(a)) |dt| return dt;
        return base.mlx_array_dtype(a);
    }

    pub fn mlx_array_ndim(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_ndim(toQsArr(a));
        }
        if (qs_b.hookArrayNdim(a)) |n| return n;
        return base.mlx_array_ndim(a);
    }

    pub fn mlx_array_size(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_size(toQsArr(a));
        }
        if (qs_b.hookArraySize(a)) |n| return n;
        return base.mlx_array_size(a);
    }

    pub fn mlx_array_itemsize(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_itemsize(toQsArr(a));
        }
        if (qs_b.hookArrayItemsize(a)) |n| return n;
        return base.mlx_array_itemsize(a);
    }

    pub fn mlx_array_shape(a: base.mlx_array) [*]const c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_shape(toQsArr(a));
        }
        if (qs_b.hookArrayShape(a)) |p| return p;
        return base.mlx_array_shape(a);
    }

    pub fn mlx_array_strides(a: base.mlx_array) [*]const usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_strides(toQsArr(a));
        }
        if (qs_b.hookArrayStrides(a)) |p| return p;
        return base.mlx_array_strides(a);
    }

    pub fn mlx_vector_array_new() base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new());
        }
        if (qs_b.inSession()) return qs_b.hookVecNew() orelse .{ .ctx = null };
        return base.mlx_vector_array_new();
    }

    pub fn mlx_vector_array_new_data(data: [*]const base.mlx_array, size: usize) base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new_data(@ptrCast(data), size));
        }
        if (qs_b.inSession()) return qs_b.hookVecNewData(data, size) orelse .{ .ctx = null };
        return base.mlx_vector_array_new_data(data, size);
    }

    pub fn mlx_vector_array_new_value(val: base.mlx_array) base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new_value(toQsArr(val)));
        }
        if (qs_b.inSession() or qs_b.isQsArray(val)) {
            const arr = [_]base.mlx_array{val};
            return qs_b.hookVecNewData(&arr, 1) orelse .{ .ctx = null };
        }
        return base.mlx_vector_array_new_value(val);
    }

    pub fn mlx_vector_array_append_value(vec: base.mlx_vector_array, val: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_append_value(toQsVec(vec), toQsArr(val));
        }
        if (qs_b.hookVecAppend(vec, val)) |rc| return rc;
        if (qs_b.isQsArray(val) or qs_b.isQsVec(vec)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_vector_array_append_value(vec, val);
    }

    pub fn mlx_vector_array_size(vec: base.mlx_vector_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_size(toQsVec(vec));
        }
        if (qs_b.hookVecSize(vec)) |n| return n;
        return base.mlx_vector_array_size(vec);
    }

    pub fn mlx_vector_array_get(res: *base.mlx_array, vec: base.mlx_vector_array, idx: usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_get(toQsArrPtr(res), toQsVec(vec), idx);
        }
        if (qs_b.hookVecGet(res, vec, idx)) |rc| return rc;
        if (qs_b.isQsArray(res.*) or qs_b.isQsVec(vec)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_vector_array_get(res, vec, idx);
    }

    pub fn mlx_vector_array_free(vec: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_free(toQsVec(vec));
        }
        if (qs_b.hookVecFree(vec)) return 0;
        return base.mlx_vector_array_free(vec);
    }

    pub fn mlx_reshape(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_reshape(toQsArrPtr(res), toQsArr(a), shape, shape_num, toQsStream(s));
        }
        if (qs_b.hookReshape(res, a, shape, shape_num)) |rc| return rc;
        return base.mlx_reshape(res, a, shape, shape_num, s);
    }

    pub fn mlx_view(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_view(toQsArrPtr(res), toQsArr(a), toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.hookView(res, a, dtype)) |rc| return rc;
        return base.mlx_view(res, a, dtype, s);
    }

    pub fn mlx_squeeze(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_squeeze(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.hookSqueeze(res, a)) |rc| return rc;
        return base.mlx_squeeze(res, a, s);
    }

    pub fn mlx_expand_dims(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_expand_dims(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        if (qs_b.hookExpandDims(res, a, axis)) |rc| return rc;
        return base.mlx_expand_dims(res, a, axis, s);
    }

    pub fn mlx_copy(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_copy(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.hookCopy(res, a)) |rc| return rc;
        return base.mlx_copy(res, a, s);
    }

    pub fn mlx_slice(
        res: *base.mlx_array,
        a: base.mlx_array,
        start: [*]const c_int,
        start_num: usize,
        stop: [*]const c_int,
        stop_num: usize,
        strides: [*]const c_int,
        strides_num: usize,
        s: base.mlx_stream,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                return qs.mlx.mlx_slice(toQsArrPtr(res), toQsArr(a), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
            }
        }
        if (qs_b.hookSlice(res, a, start, start_num, stop, stop_num, strides, strides_num)) |rc| return rc;
        return base.mlx_slice(res, a, start, start_num, stop, stop_num, strides, strides_num, s);
    }

    pub fn mlx_contiguous(res: *base.mlx_array, a: base.mlx_array, allow_col_major: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_contiguous(toQsArrPtr(res), toQsArr(a), allow_col_major, toQsStream(s));
        }
        if (qs_b.hookContiguous(res, a)) |rc| return rc;
        return base.mlx_contiguous(res, a, allow_col_major, s);
    }

    pub fn mlx_take_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), axis, toQsStream(s));
        }
        if (qs_b.hookTakeAxis(res, a, indices, axis)) |rc| return rc;
        return base.mlx_take_axis(res, a, indices, axis, s);
    }

    pub fn mlx_embed_take_tile(
        res: *base.mlx_array,
        table: base.mlx_array,
        indices: base.mlx_array,
        tile_copies: c_int,
        out_dims: [*]const c_int,
        out_ndim: usize,
        s: base.mlx_stream,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                return qs.mlx.mlx_embed_take_tile(
                    toQsArrPtr(res),
                    toQsArr(table),
                    toQsArr(indices),
                    tile_copies,
                    out_dims,
                    out_ndim,
                    toQsStream(s),
                );
            }
        }
        return -1;
    }

    pub fn mlx_tile(res: *base.mlx_array, a: base.mlx_array, reps: [*]const c_int, reps_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_tile(toQsArrPtr(res), toQsArr(a), reps, reps_num, toQsStream(s));
        }
        if (qs_b.hookTile(res, a, reps, reps_num)) |rc| return rc;
        return base.mlx_tile(res, a, reps, reps_num, s);
    }

    pub fn mlx_fast_rms_norm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rms_norm(toQsArrPtr(res), toQsArr(x), toQsArr(w), eps, toQsStream(s));
        }
        if (qs_b.hookFastRmsNorm(res, x, w, eps)) |rc| return rc;
        return base.mlx_fast_rms_norm(res, x, w, eps, s);
    }

    pub fn mlx_matmul(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_matmul(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.hookMatmul(res, a, b)) |rc| return rc;
        return base.mlx_matmul(res, a, b, s);
    }

    pub fn mlx_quantized_matmul(
        res: *base.mlx_array,
        x: base.mlx_array,
        w: base.mlx_array,
        scales: base.mlx_array,
        biases: base.mlx_array,
        transpose: bool,
        group_size: base.mlx_optional_int,
        bits: base.mlx_optional_int,
        mode: [*:0]const u8,
        s: base.mlx_stream,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                return qs.mlx.mlx_quantized_matmul(
                    toQsArrPtr(res),
                    toQsArr(x),
                    toQsArr(w),
                    toQsArr(scales),
                    toQsArr(biases),
                    transpose,
                    toQsOptInt(group_size),
                    toQsOptInt(bits),
                    mode,
                    toQsStream(s),
                );
            }
        }
        if (qs_b.hookQuantizedMatmul(res, x, w, scales, biases, transpose, group_size, bits, mode)) |rc| return rc;
        return base.mlx_quantized_matmul(res, x, w, scales, biases, transpose, group_size, bits, mode, s);
    }

    pub fn mlx_concatenate_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_concatenate_axis(toQsArrPtr(res), toQsVec(arrays), axis, toQsStream(s));
        }
        if (qs_b.hookConcatenateAxis(res, arrays, axis)) |rc| return rc;
        return base.mlx_concatenate_axis(res, arrays, axis, s);
    }

    pub fn mlx_astype(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_astype(toQsArrPtr(res), toQsArr(a), toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.hookAstype(res, a, dtype)) |rc| return rc;
        return base.mlx_astype(res, a, dtype, s);
    }

    pub fn mlx_empty(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_empty")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_empty(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), toQsStream(s));
        }
        return mlx_zeros(res, shape, shape_num, dtype, s);
    }

    pub fn mlx_zeros(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_zeros(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.hookZeros(res, shape, shape_num, dtype)) |rc| return rc;
        return base.mlx_zeros(res, shape, shape_num, dtype, s);
    }

    pub fn mlx_add(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_add(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.hookAdd(res, a, b)) |rc| return rc;
        return base.mlx_add(res, a, b, s);
    }

    pub fn mlx_subtract(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_subtract(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.hookSubtract(res, a, b)) |rc| return rc;
        return base.mlx_subtract(res, a, b, s);
    }

    pub fn mlx_multiply(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_multiply(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.hookMultiply(res, a, b)) |rc| return rc;
        return base.mlx_multiply(res, a, b, s);
    }

    pub fn mlx_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_divide(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.hookDivide(res, a, b)) |rc| return rc;
        return base.mlx_divide(res, a, b, s);
    }

    pub fn mlx_sigmoid(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sigmoid(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.hookSigmoid(res, a)) |rc| return rc;
        return base.mlx_sigmoid(res, a, s);
    }

    pub fn mlx_argmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argmax_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.hookArgmaxAxis(res, a, axis, keepdims)) |rc| return rc;
        return base.mlx_argmax_axis(res, a, axis, keepdims, s);
    }

    pub fn mlx_fast_scaled_dot_product_attention(
        res: *base.mlx_array,
        queries: base.mlx_array,
        keys: base.mlx_array,
        values: base.mlx_array,
        scale: f32,
        mask_mode: [*:0]const u8,
        mask_arr: base.mlx_array,
        sinks: base.mlx_array,
        force_fused: bool,
        s: base.mlx_stream,
    ) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                return qs.mlx.mlx_fast_scaled_dot_product_attention(
                    toQsArrPtr(res),
                    toQsArr(queries),
                    toQsArr(keys),
                    toQsArr(values),
                    scale,
                    mask_mode,
                    toQsArr(mask_arr),
                    toQsArr(sinks),
                    force_fused,
                    toQsStream(s),
                );
            }
        }
        if (qs_b.inSession()) {
            if (mask_arr.ctx != null or sinks.ctx != null) return qs_b.logFail(@src().fn_name, "mask_arr or sinks non-null in session");
            if (qs_b.hookFastSdpa(res, queries, keys, values, scale, mask_mode)) |rc| return rc;
            return qs_b.logFail(@src().fn_name, "hookFastSdpa returned null");
        }
        return base.mlx_fast_scaled_dot_product_attention(res, queries, keys, values, scale, mask_mode, mask_arr, sinks, force_fused, s);
    }

    pub fn mlx_logsumexp_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logsumexp_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logsumexp_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_tanh(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_tanh(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_tanh(res, a, s);
    }
    pub fn mlx_where(res: *base.mlx_array, cond: base.mlx_array, x: base.mlx_array, y: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_where(toQsArrPtr(res), toQsArr(cond), toQsArr(x), toQsArr(y), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_where(res, cond, x, y, s);
    }
    pub fn mlx_argpartition_axis(res: *base.mlx_array, a: base.mlx_array, kth: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argpartition_axis(toQsArrPtr(res), toQsArr(a), kth, axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_argpartition_axis(res, a, kth, axis, s);
    }
    pub fn mlx_take_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take_along_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_take_along_axis(res, a, indices, axis, s);
    }
    pub fn mlx_sum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sum_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sum_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_softmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, precise: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_softmax_axis(toQsArrPtr(res), toQsArr(a), axis, precise, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_softmax_axis(res, a, axis, precise, s);
    }
    pub fn mlx_negative(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_negative(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_negative(res, a, s);
    }
    pub fn mlx_argsort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argsort_axis(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_argsort_axis(res, a, axis, s);
    }
    pub fn mlx_floor_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_floor_divide(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_floor_divide(res, a, b, s);
    }
    pub fn mlx_broadcast_to(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_broadcast_to(toQsArrPtr(res), toQsArr(a), shape, shape_num, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_broadcast_to(res, a, shape, shape_num, s);
    }
    pub fn mlx_stack_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stack_axis(toQsArrPtr(res), toQsVec(arrays), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_stack_axis(res, arrays, axis, s);
    }
    pub fn mlx_exp(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_exp(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_exp(res, a, s);
    }
    pub fn mlx_rsqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_rsqrt(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_rsqrt(res, a, s);
    }
    pub fn mlx_sqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sqrt(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sqrt(res, a, s);
    }
    pub fn mlx_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_equal(res, a, b, s);
    }
    pub fn mlx_greater(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_greater(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_greater(res, a, b, s);
    }
    pub fn mlx_less(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_less(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_less(res, a, b, s);
    }
    pub fn mlx_maximum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_maximum(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_maximum(res, a, b, s);
    }
    pub fn mlx_minimum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_minimum(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_minimum(res, a, b, s);
    }
    pub fn mlx_gather_mm(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_gather_mm(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsArr(lhs_indices), toQsArr(rhs_indices), sorted_indices, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_gather_mm(res, a, b, lhs_indices, rhs_indices, sorted_indices, s);
    }
    pub fn mlx_gather_qmm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, transpose: bool, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_gather_qmm(toQsArrPtr(res), toQsArr(x), toQsArr(w), toQsArr(scales), toQsArr(biases), toQsArr(lhs_indices), toQsArr(rhs_indices), transpose, toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), sorted_indices, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_gather_qmm(res, x, w, scales, biases, lhs_indices, rhs_indices, transpose, group_size, bits, mode, global_scale, sorted_indices, s);
    }
    pub fn mlx_topk_axis(res: *base.mlx_array, a: base.mlx_array, k: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_topk_axis(toQsArrPtr(res), toQsArr(a), k, axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_topk_axis(res, a, k, axis, s);
    }
    pub fn mlx_sort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sort_axis(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sort_axis(res, a, axis, s);
    }
    pub fn mlx_dequantize(res: *base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_dequantize(toQsArrPtr(res), toQsArr(w), toQsArr(scales), toQsArr(biases), toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), toQsOptDtype(dtype), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_dequantize(res, w, scales, biases, group_size, bits, mode, global_scale, dtype, s);
    }
    pub fn mlx_quantize(res: *base.mlx_vector_array, w: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_quantize(toQsVecPtr(res), toQsArr(w), toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_quantize(res, w, group_size, bits, mode, global_scale, s);
    }
    pub fn mlx_conv1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_conv1d(toQsArrPtr(res), toQsArr(input), toQsArr(weight), stride, padding, dilation, groups, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv1d(res, input, weight, stride, padding, dilation, groups, s);
    }
    pub fn mlx_transpose(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_transpose(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_transpose(res, a, s);
    }
    pub fn mlx_swapaxes(res: *base.mlx_array, a: base.mlx_array, axis1: c_int, axis2: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_swapaxes(toQsArrPtr(res), toQsArr(a), axis1, axis2, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_swapaxes(res, a, axis1, axis2, s);
    }
    pub fn mlx_split(res: *base.mlx_vector_array, a: base.mlx_array, num_splits: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_split(toQsVecPtr(res), toQsArr(a), num_splits, axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_split(res, a, num_splits, axis, s);
    }
    pub fn mlx_pad(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, low_pad: [*]const c_int, low_pad_num: usize, high_pad: [*]const c_int, high_pad_num: usize, pad_value: base.mlx_array, mode: [*:0]const u8, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_pad(toQsArrPtr(res), toQsArr(a), axes, axes_num, low_pad, low_pad_num, high_pad, high_pad_num, toQsArr(pad_value), mode, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_pad(res, a, axes, axes_num, low_pad, low_pad_num, high_pad, high_pad_num, pad_value, mode, s);
    }
    pub fn mlx_depends(res: *base.mlx_vector_array, inputs: base.mlx_vector_array, dependencies: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_depends(toQsVecPtr(res), toQsVec(inputs), toQsVec(dependencies));
        }
        if (qs_b.hookDepends(res, inputs, dependencies)) |rc| return rc;
        return base.mlx_depends(res, inputs, dependencies);
    }
    pub fn mlx_as_strided(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, strides: [*]const i64, strides_num: usize, offset: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_as_strided(toQsArrPtr(res), toQsArr(a), shape, shape_num, strides, strides_num, offset, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_as_strided(res, a, shape, shape_num, strides, strides_num, offset, s);
    }
    pub fn mlx_ones(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_ones(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_ones(res, shape, shape_num, dtype, s);
    }
    pub fn mlx_arange(res: *base.mlx_array, start: f64, stop: f64, step: f64, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_arange(toQsArrPtr(res), start, stop, step, toQsDtype(dtype), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_arange(res, start, stop, step, dtype, s);
    }
    pub fn mlx_put_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_put_along_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsArr(values), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_put_along_axis(res, a, indices, values, axis, s);
    }
    pub fn mlx_scatter_add_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_scatter_add_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsArr(values), axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_scatter_add_axis(res, a, indices, values, axis, s);
    }
    pub fn _mlx_array_is_available(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx._mlx_array_is_available(res, toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) {
            res.* = false;
            return 0;
        }
        return base._mlx_array_is_available(res, arr);
    }
    pub fn _mlx_array_is_row_contiguous(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx._mlx_array_is_row_contiguous(res, toQsArr(arr));
        }
        if (qs_b.hookArrayIsRowContiguous(arr)) |rc| {
            res.* = rc;
            return 0;
        }
        return raw_extern._mlx_array_is_row_contiguous(res, arr);
    }
    pub fn arrayIsAvailable(arr: base.mlx_array) bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.arrayIsAvailable(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return false;
        if (@hasDecl(base, "arrayIsAvailable")) {
            return base.arrayIsAvailable(arr);
        }
        var ready = false;
        return base._mlx_array_is_available(&ready, arr) == 0 and ready;
    }
    pub fn arrayStridesIfAvailable(arr: base.mlx_array) ?[*]const usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.arrayStridesIfAvailable(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return qs_b.hookArrayStrides(arr);
        if (@hasDecl(base, "arrayStridesIfAvailable")) {
            return base.arrayStridesIfAvailable(arr);
        }
        if (!arrayIsAvailable(arr)) return null;
        return base.mlx_array_strides(arr);
    }
    pub fn mlx_array_data_bfloat16(arr: base.mlx_array) ?[*]const u16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_bfloat16(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_bfloat16(arr);
    }
    pub fn mlx_array_data_bool(arr: base.mlx_array) ?[*]const bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_bool(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_bool(arr);
    }
    pub fn mlx_array_data_float16(arr: base.mlx_array) ?[*]const f16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_float16(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_float16(arr);
    }
    pub fn mlx_array_data_float32(arr: base.mlx_array) ?[*]const f32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_float32(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_float32(arr);
    }
    pub fn mlx_array_data_int32(arr: base.mlx_array) ?[*]const i32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_int32(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_int32(arr);
    }
    pub fn mlx_array_data_int64(arr: base.mlx_array) ?[*]const i64 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_int64(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return raw_extern.mlx_array_data_int64(arr);
    }
    pub fn mlx_array_data_uint16(arr: base.mlx_array) ?[*]const u16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint16(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint16(arr);
    }
    pub fn mlx_array_data_uint32(arr: base.mlx_array) ?[*]const u32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint32(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint32(arr);
    }
    pub fn mlx_array_data_uint64(arr: base.mlx_array) ?[*]const u64 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint64(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint64(arr);
    }
    pub fn mlx_array_data_uint8(arr: base.mlx_array) ?[*]const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint8(toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint8(arr);
    }
    pub fn mlx_array_item_bool(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_bool(res, toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_bool(res, arr);
    }
    pub fn mlx_array_item_float32(res: *f32, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_float32(res, toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_float32(res, arr);
    }
    pub fn mlx_array_item_int32(res: *i32, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_int32(res, toQsArr(arr));
        }
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_int32(res, arr);
    }
    pub fn mlx_slice_update(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_slice_update(toQsArrPtr(res), toQsArr(src), toQsArr(update), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_slice_update(res, src, update, start, start_num, stop, stop_num, strides, strides_num, s);
    }
    pub fn hasSliceUpdateInplace() bool {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_slice_update_inplace")) {
            return zeroMlxEnabled();
        }
        return false;
    }
    pub fn mlx_slice_update_inplace(dst: base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_slice_update_inplace")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_slice_update_inplace(toQsArr(dst), toQsArr(update), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
        }
        _ = .{ dst, update, start, start_num, stop, stop_num, strides, strides_num, s };
        return -1;
    }
    pub fn mlx_slice_update_dynamic(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_slice_update_dynamic(toQsArrPtr(res), toQsArr(src), toQsArr(update), toQsArr(start), axes, axes_num, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_slice_update_dynamic(res, src, update, start, axes, axes_num, s);
    }
    pub fn mlx_fast_rope(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: c_int, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rope(toQsArrPtr(res), toQsArr(x), dims, traditional, toQsOptFloat(base_f), scale, offset, toQsArr(freqs), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_rope(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_fast_rope_dynamic(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: base.mlx_array, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rope_dynamic(toQsArrPtr(res), toQsArr(x), dims, traditional, toQsOptFloat(base_f), scale, toQsArr(offset), toQsArr(freqs), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_rope_dynamic(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_abs(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_abs(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_abs(res, a, s);
    }
    pub fn mlx_addmm(res: *base.mlx_array, c_in: base.mlx_array, a: base.mlx_array, b: base.mlx_array, alpha: f32, beta: f32, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_addmm(toQsArrPtr(res), toQsArr(c_in), toQsArr(a), toQsArr(b), alpha, beta, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_addmm(res, c_in, a, b, alpha, beta, s);
    }
    pub fn mlx_all(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_all(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_all(res, a, keepdims, s);
    }
    pub fn mlx_any_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_any_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_any_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_arctan2(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_arctan2(res, a, b, s);
    }
    pub fn mlx_array_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, equal_nan: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), equal_nan, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_equal(res, a, b, equal_nan, s);
    }
    pub fn mlx_array_new_complex(real_val: f32, imag_val: f32) base.mlx_array {
        if (zeroMlxEnabled()) return .{ .ctx = null };
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return .{ .ctx = null };
        }
        return base.mlx_array_new_complex(real_val, imag_val);
    }
    pub fn mlx_array_new_data_managed_payload(data: *anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype, payload: ?*anyopaque, dtor: *const fn (?*anyopaque) callconv(.c) void) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_data_managed_payload(data, shape, dim, toQsDtype(dtype), payload, dtor));
        }
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return .{ .ctx = null };
        }
        return base.mlx_array_new_data_managed_payload(data, shape, dim, dtype, payload, dtor);
    }
    pub fn mlx_array_tostring(str: *base.mlx_string, arr: base.mlx_array) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession() or qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_tostring(str, arr);
    }
    pub fn mlx_bitwise_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_bitwise_and(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_bitwise_and(res, a, b, s);
    }
    pub fn mlx_bitwise_xor(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_bitwise_xor(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_bitwise_xor(res, a, b, s);
    }
    pub fn mlx_ceil(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_ceil(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_ceil(res, a, s);
    }
    pub fn mlx_clip(res: *base.mlx_array, a: base.mlx_array, a_min: base.mlx_array, a_max: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_clip(toQsArrPtr(res), toQsArr(a), toQsArr(a_min), toQsArr(a_max), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_clip(res, a, a_min, a_max, s);
    }
    pub fn mlx_closure_apply(res: *base.mlx_vector_array, cls: base.mlx_closure, input: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_closure_apply(toQsVecPtr(res), toQsCls(cls), toQsVec(input));
        }
        if (qs_b.inSession() or qs_b.isQsVec(input) or qs_b.isQsVec(res.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_closure_apply(res, cls, input);
    }
    pub fn mlx_conv2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, groups, s);
    }
    pub fn mlx_conv3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, groups, s);
    }
    pub fn mlx_conv_general(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: [*]const c_int, stride_num: usize, padding_lo: [*]const c_int, padding_lo_num: usize, padding_hi: [*]const c_int, padding_hi_num: usize, kernel_dilation: [*]const c_int, kernel_dilation_num: usize, input_dilation: [*]const c_int, input_dilation_num: usize, groups: c_int, flip: bool, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_general(res, input, weight, stride, stride_num, padding_lo, padding_lo_num, padding_hi, padding_hi_num, kernel_dilation, kernel_dilation_num, input_dilation, input_dilation_num, groups, flip, s);
    }
    pub fn mlx_conv_transpose1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, output_padding: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose1d(res, input, weight, stride, padding, dilation, output_padding, groups, s);
    }
    pub fn mlx_conv_transpose2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, output_padding_0: c_int, output_padding_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, output_padding_0, output_padding_1, groups, s);
    }
    pub fn mlx_conv_transpose3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, output_padding_0: c_int, output_padding_1: c_int, output_padding_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, output_padding_0, output_padding_1, output_padding_2, groups, s);
    }
    pub fn mlx_cos(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cos(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cos(res, a, s);
    }
    pub fn mlx_cummax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cummax_axis(toQsArrPtr(res), toQsArr(a), axis, reverse, inclusive, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cummax_axis(res, a, axis, reverse, inclusive, s);
    }
    pub fn mlx_cumsum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cumsum_axis(toQsArrPtr(res), toQsArr(a), axis, reverse, inclusive, toQsOptDtype(dtype), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cumsum_axis(res, a, axis, reverse, inclusive, dtype, s);
    }
    pub fn mlx_distributed_all_gather(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_all_gather(res, x, group, s);
    }
    pub fn mlx_distributed_all_sum(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_all_sum(res, x, group, s);
    }
    pub fn mlx_distributed_recv(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_recv(res, shape, shape_num, dtype, src, group, s);
    }
    pub fn mlx_distributed_recv_like(res: *base.mlx_array, x: base.mlx_array, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_recv_like(res, x, src, group, s);
    }
    pub fn mlx_distributed_send(res: *base.mlx_array, x: base.mlx_array, dst: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_send(res, x, dst, group, s);
    }
    pub fn mlx_einsum(res: *base.mlx_array, subscripts: [*:0]const u8, operands: base.mlx_vector_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_einsum(res, subscripts, operands, s);
    }
    pub fn mlx_erf(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_erf(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_erf(res, a, s);
    }
    pub fn mlx_fast_cuda_kernel_apply(outputs: *base.mlx_vector_array, cls: base.mlx_fast_cuda_kernel, inputs: base.mlx_vector_array, cfg: base.mlx_fast_cuda_kernel_config, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession() or qs_b.isQsVec(inputs) or qs_b.isQsVec(outputs.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_cuda_kernel_apply(outputs, cls, inputs, cfg, s);
    }
    pub fn mlx_fast_layer_norm(res: *base.mlx_array, x: base.mlx_array, weight: base.mlx_array, bias: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_layer_norm(res, x, weight, bias, eps, s);
    }
    pub fn mlx_fft_irfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fft_irfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_fft_rfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fft_rfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_floor(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_floor(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_floor(res, a, s);
    }
    pub fn mlx_from_fp8(res: *base.mlx_array, x: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_from_fp8(res, x, dtype, s);
    }
    pub fn mlx_greater_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_greater_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_greater_equal(res, a, b, s);
    }
    pub fn mlx_hadamard_transform(res: *base.mlx_array, a: base.mlx_array, scale: base.mlx_optional_float, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_hadamard_transform(res, a, scale, s);
    }
    pub fn mlx_imag(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_imag(res, a, s);
    }
    pub fn mlx_isfinite(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_isfinite(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_isfinite(res, a, s);
    }
    pub fn mlx_left_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_left_shift(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_left_shift(res, a, b, s);
    }
    pub fn mlx_less_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_less_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_less_equal(res, a, b, s);
    }
    pub fn mlx_log(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log(res, a, s);
    }
    pub fn mlx_log1p(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log1p(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log1p(res, a, s);
    }
    pub fn mlx_log2(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log2(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log2(res, a, s);
    }
    pub fn mlx_logaddexp(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logaddexp(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logaddexp(res, a, b, s);
    }
    pub fn mlx_logical_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_and(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_and(res, a, b, s);
    }
    pub fn mlx_logical_not(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_not(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_not(res, a, s);
    }
    pub fn mlx_logical_or(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_or(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_or(res, a, b, s);
    }
    pub fn mlx_map_string_to_array_get(value: *base.mlx_array, map: base.mlx_map_string_to_array, key: [*:0]const u8) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_get(toQsArrPtr(value), toQsMapArr(map), key);
        }
        if (qs_b.inSession() or qs_b.isQsArray(value.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_get(value, map, key);
    }
    pub fn mlx_map_string_to_array_insert(map: base.mlx_map_string_to_array, key: [*:0]const u8, value: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_insert(toQsMapArr(map), key, toQsArr(value));
        }
        if (qs_b.inSession() or qs_b.isQsArray(value)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_insert(map, key, value);
    }
    pub fn mlx_map_string_to_array_iterator_next(key: anytype, value: *base.mlx_array, it: base.mlx_map_string_to_array_iterator) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession() or qs_b.isQsArray(value.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_iterator_next(key, value, it);
    }
    pub fn mlx_max(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_max(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_max(res, a, keepdims, s);
    }
    pub fn mlx_max_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_max_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_max_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean(res, a, keepdims, s);
    }
    pub fn mlx_mean_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_min_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_min_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_min_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_power(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_power(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_power(res, a, b, s);
    }
    pub fn mlx_print_graph(os: anytype, namer: base.mlx_node_namer, outputs: base.mlx_vector_array) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession() or qs_b.isQsVec(outputs)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_print_graph(os, namer, outputs);
    }
    pub fn mlx_random_bits(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, width: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_bits(toQsArrPtr(res), shape, shape_num, width, toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_bits(res, shape, shape_num, width, key, s);
    }
    pub fn mlx_random_categorical(res: *base.mlx_array, logits: base.mlx_array, axis: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_categorical(toQsArrPtr(res), toQsArr(logits), axis, toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_categorical(res, logits, axis, key, s);
    }
    pub fn mlx_random_key(res: *base.mlx_array, seed: u64) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_key(toQsArrPtr(res), seed);
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_key(res, seed);
    }
    pub fn mlx_random_normal(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, loc: f32, scale: f32, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_normal(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), loc, scale, toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_normal(res, shape, shape_num, dtype, loc, scale, key, s);
    }
    pub fn mlx_random_randint(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_randint(toQsArrPtr(res), toQsArr(low), toQsArr(high), shape, shape_num, toQsDtype(dtype), toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_randint(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_random_split(res_0: *base.mlx_array, res_1: *base.mlx_array, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_split(toQsArrPtr(res_0), toQsArrPtr(res_1), toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_split(res_0, res_1, key, s);
    }
    pub fn mlx_random_uniform(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_uniform(toQsArrPtr(res), toQsArr(low), toQsArr(high), shape, shape_num, toQsDtype(dtype), toQsArr(key), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_uniform(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_real(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_real(res, a, s);
    }
    pub fn mlx_remainder(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_remainder(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_remainder(res, a, b, s);
    }
    pub fn mlx_repeat_axis(res: *base.mlx_array, arr: base.mlx_array, repeats: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_repeat_axis(toQsArrPtr(res), toQsArr(arr), repeats, axis, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_repeat_axis(res, arr, repeats, axis, s);
    }
    pub fn mlx_right_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_right_shift(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_right_shift(res, a, b, s);
    }
    pub fn mlx_round(res: *base.mlx_array, a: base.mlx_array, decimals: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_round(toQsArrPtr(res), toQsArr(a), decimals, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_round(res, a, decimals, s);
    }
    pub fn mlx_save_safetensors(file: [*:0]const u8, param: base.mlx_map_string_to_array, metadata: base.mlx_map_string_to_string) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_save_safetensors(file, param, metadata);
    }
    pub fn mlx_sign(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sign(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sign(res, a, s);
    }
    pub fn mlx_sin(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sin(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sin(res, a, s);
    }
    pub fn mlx_square(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_square(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_square(res, a, s);
    }
    pub fn mlx_std(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_std(res, a, keepdims, ddof, s);
    }
    pub fn mlx_std_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_std_axes(res, a, axes, axes_num, keepdims, ddof, s);
    }
    pub fn mlx_sum(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sum(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sum(res, a, keepdims, s);
    }
    pub fn mlx_take(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_take(res, a, indices, s);
    }
    pub fn mlx_to_fp8(res: *base.mlx_array, x: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_to_fp8(res, x, s);
    }
    pub fn mlx_topk(res: *base.mlx_array, a: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_topk(toQsArrPtr(res), toQsArr(a), k, toQsStream(s));
        }
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_topk(res, a, k, s);
    }
    pub fn mlx_tril(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_tril(res, x, k, s);
    }
    pub fn mlx_triu(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_triu(res, x, k, s);
    }
    pub fn mlx_var_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_var_axis(res, a, axis, keepdims, ddof, s);
    }
    pub fn evalFields(value: anytype) !void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                try qs.mlx.check(qs.mlx.mlx_eval(.{ .ctx = null }));
                return;
            }
        }
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.evalFields(value);
    }
    pub fn stackEvaluated(parts: []const base.mlx_array, s: base.mlx_stream) !base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const vec = mlx_vector_array_new_data(parts.ptr, parts.len);
                defer _ = mlx_vector_array_free(vec);
                try check(mlx_eval(vec));
                var out = mlx_array_new();
                errdefer _ = mlx_array_free(out);
                try check(mlx_stack_axis(&out, vec, 0, s));
                try check(mlx_array_eval(out));
                return out;
            }
        }
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.stackEvaluated(parts, s);
    }
    pub fn toGpuPool(arr: base.mlx_array) !base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return arr;
        }
        if (qs_b.inSession() or qs_b.isQsArray(arr)) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.toGpuPool(arr);
    }
    pub fn weightsInDeviceMemory() bool {
        if (zeroMlxEnabled()) return false;
        return base.weightsInDeviceMemory();
    }
    pub fn weightsInGpuPool() bool {
        if (zeroMlxEnabled()) return false;
        return base.weightsInGpuPool();
    }
    pub fn cudaAvailable() bool {
        if (zeroMlxEnabled()) return false;
        return base.cudaAvailable();
    }
    pub fn cudaIntegrated() bool {
        if (zeroMlxEnabled()) return false;
        return base.cudaIntegrated();
    }
    pub const mlx_load_safetensors = base.mlx_load_safetensors;

    // Passthrough re-exports of `raw.mlx` (types, constants, and pure non-MLX helpers only).
    pub const DtypeStep = base.DtypeStep;
    pub const DtypeTrace = base.DtypeTrace;
    pub const MLX_FFT_NORM_BACKWARD = base.MLX_FFT_NORM_BACKWARD;
    pub const WiredLine = base.WiredLine;
    pub const WiredMode = base.WiredMode;
    pub const WiredPolicyResult = base.WiredPolicyResult;
    pub const WiredResidency = base.WiredResidency;
    pub const applyWiredPolicy = base.applyWiredPolicy;
    pub const armLatchingFaultWithForTest = base.armLatchingFaultWithForTest;
    pub const cudaComputeCapability = base.cudaComputeCapability;
    pub const cudaDllSearchPath = base.cudaDllSearchPath;
    pub const cudaHomeDefault = base.cudaHomeDefault;
    pub const dtypeBytes = base.dtypeBytes;
    pub const dtypeStep = base.dtypeStep;
    pub const dtypeTraceArm = base.dtypeTraceArm;
    pub const exportCudaHome = base.exportCudaHome;
    pub const exportPtxCacheDir = base.exportPtxCacheDir;
    pub const fault = base.fault;
    pub const fault_chunk = base.fault_chunk;
    pub const fault_step = base.fault_step;
    pub const freeDeviceMemory = base.freeDeviceMemory;
    pub const gpuContextLost = base.gpuContextLost;
    pub const kernelReleaseIsWsl = base.kernelReleaseIsWsl;
    pub const latch_shared = base.latch_shared;
    pub const latchedErrorIs = base.latchedErrorIs;
    pub const logWired = base.logWired;
    pub const mlxErrorIsContextLost = base.mlxErrorIsContextLost;
    pub const mlxErrorIsGpuTimeout = base.mlxErrorIsGpuTimeout;
    pub const mlxErrorIsMemory = base.mlxErrorIsMemory;
    pub const mlx_array = base.mlx_array;
    pub const mlx_closure = base.mlx_closure;
    pub const mlx_compile_cache = base.mlx_compile_cache;
    pub const mlx_cuda_is_available = base.mlx_cuda_is_available;
    pub const mlx_device = base.mlx_device;
    pub const mlx_device_info = base.mlx_device_info;
    pub const mlx_device_type = base.mlx_device_type;
    pub const mlx_distributed_group = base.mlx_distributed_group;
    pub const mlx_distributed_group_free = base.mlx_distributed_group_free;
    pub const mlx_distributed_group_get_rank = base.mlx_distributed_group_get_rank;
    pub const mlx_distributed_group_get_size = base.mlx_distributed_group_get_size;
    pub const mlx_distributed_group_new = base.mlx_distributed_group_new;
    pub const mlx_distributed_init = base.mlx_distributed_init;
    pub const mlx_distributed_is_available = base.mlx_distributed_is_available;
    pub const mlx_dtype = base.mlx_dtype;
    pub const mlx_error_handler_func = base.mlx_error_handler_func;
    pub const mlx_fast_cuda_kernel = base.mlx_fast_cuda_kernel;
    pub const mlx_fast_cuda_kernel_config = base.mlx_fast_cuda_kernel_config;
    pub const mlx_fast_cuda_kernel_config_add_output_arg = base.mlx_fast_cuda_kernel_config_add_output_arg;
    pub const mlx_fast_cuda_kernel_config_add_template_arg_dtype = base.mlx_fast_cuda_kernel_config_add_template_arg_dtype;
    pub const mlx_fast_cuda_kernel_config_add_template_arg_int = base.mlx_fast_cuda_kernel_config_add_template_arg_int;
    pub const mlx_fast_cuda_kernel_config_free = base.mlx_fast_cuda_kernel_config_free;
    pub const mlx_fast_cuda_kernel_config_new = base.mlx_fast_cuda_kernel_config_new;
    pub const mlx_fast_cuda_kernel_config_set_grid = base.mlx_fast_cuda_kernel_config_set_grid;
    pub const mlx_fast_cuda_kernel_config_set_thread_group = base.mlx_fast_cuda_kernel_config_set_thread_group;
    pub const mlx_fast_cuda_kernel_free = base.mlx_fast_cuda_kernel_free;
    pub const mlx_fast_cuda_kernel_new = base.mlx_fast_cuda_kernel_new;
    pub const mlx_fast_metal_kernel = base.mlx_fast_metal_kernel;
    pub const mlx_fast_metal_kernel_config = base.mlx_fast_metal_kernel_config;
    pub const mlx_fft_norm = base.mlx_fft_norm;
    pub const mlx_io_reader = base.mlx_io_reader;
    pub const mlx_io_reader_free = base.mlx_io_reader_free;
    pub const mlx_io_reader_new = base.mlx_io_reader_new;
    pub const mlx_io_vtable = base.mlx_io_vtable;
    pub const mlx_load_safetensors_reader = base.mlx_load_safetensors_reader;
    pub const mlx_map_string_to_array = base.mlx_map_string_to_array;
    pub const mlx_map_string_to_array_iterator = base.mlx_map_string_to_array_iterator;
    pub const mlx_map_string_to_array_iterator_free = base.mlx_map_string_to_array_iterator_free;
    pub const mlx_map_string_to_array_iterator_new = base.mlx_map_string_to_array_iterator_new;
    pub const mlx_map_string_to_string = base.mlx_map_string_to_string;
    pub const mlx_map_string_to_string_get = base.mlx_map_string_to_string_get;
    pub const mlx_map_string_to_string_insert = base.mlx_map_string_to_string_insert;
    pub const mlx_node_namer = base.mlx_node_namer;
    pub const mlx_node_namer_free = base.mlx_node_namer_free;
    pub const mlx_node_namer_new = base.mlx_node_namer_new;
    pub const mlx_optional_dtype = base.mlx_optional_dtype;
    pub const mlx_optional_float = base.mlx_optional_float;
    pub const mlx_optional_int = base.mlx_optional_int;
    pub const mlx_stream = base.mlx_stream;
    pub const mlx_string = base.mlx_string;
    pub const mlx_vector_array = base.mlx_vector_array;
    pub const mlx_vector_string = base.mlx_vector_string;
    pub const peekErrorName = base.peekErrorName;
    pub const prefillKeepsCudaGraphs = base.prefillKeepsCudaGraphs;
    pub const ptxCacheDir = base.ptxCacheDir;
    pub const resetDtypeTraceForTest = base.resetDtypeTraceForTest;
    pub const resetFaultChunkForTest = base.resetFaultChunkForTest;
    pub const resetGpuContextLostForTest = base.resetGpuContextLostForTest;
    pub const setCudaGraphs = base.setCudaGraphs;
    pub const stampId = base.stampId;
    pub const takeErrorIf = base.takeErrorIf;
    pub const weightLoadOnGpu = base.weightLoadOnGpu;
    pub const wiredCap = base.wiredCap;
    pub const wiredFitTarget = base.wiredFitTarget;
    pub const wiredResidency = base.wiredResidency;
    pub const wired_limit_shared = base.wired_limit_shared;
    pub const wired_line_shared = base.wired_line_shared;
};
