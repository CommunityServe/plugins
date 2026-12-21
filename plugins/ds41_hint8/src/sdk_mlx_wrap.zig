//! Single-seam wrapper module over the mlx-serve plugin kit (`mlx_serve_raw`).
//!
//! Passed as `mlx_serve` to `ds41_hint8` (and `gpu-test`) and as `sdk` to `turbonax` in
//! `build.zig`, so 100% of MLX array, stream, device, weight, block, and custom Metal kernel
//! calls route through this single seam:
//! - `DS41_HINT8_ZERO_MLX=1` (or legacy `NVFP4_DS41_ZERO_MLX=1` / `DS41_ZERO_MLX=1`, when built with `-Dquicksilver`):
//!   100% Native Quicksilver Metal 4 runtime (`qs.mlx`, zero-copy `mmap` safetensors in
//!   `native_weights.zig`, native `blocks`/`quant`/`mlx_array`/`mlx_scope`/`mlx_device`) with
//!   ZERO `libmlx` compute/weight/KV calls.
//! - Default (`=0`, or built without `-Dquicksilver`):
//!   100% unchanged Stock MLX `0.33.0` (`mlx_serve_raw`).

const std = @import("std");
const raw = @import("mlx_serve_raw");
const mlx_c = @import("mlx_c");
const qs_options = @import("qs_options");
const native_weights = @import("native_weights.zig");

pub const has_quicksilver: bool = qs_options.has_quicksilver;
pub const qs = if (has_quicksilver) @import("quicksilver") else struct {};

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

var g_zero_mlx_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_zero_mlx_flag: std.atomic.Value(u8) = .init(0); // 0=unset, 1=off, 2=on

fn parseEnvBool(raw_val: ?[*:0]const u8) bool {
    const p = raw_val orelse return false;
    const sp = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    return std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
}

fn envUnsetOrEmpty(name: [*:0]const u8) bool {
    const p = std.c.getenv(name) orelse return true;
    return std.mem.trim(u8, std.mem.span(p), " \t\r\n").len == 0;
}

fn getenvPrefixed(comptime suffix: []const u8) ?[*:0]const u8 {
    return std.c.getenv("DS41_HINT8_" ++ suffix) orelse std.c.getenv("NVFP4_DS41_" ++ suffix);
}

/// Applies the measured Zero-MLX runtime defaults (`QUICKSILVER_MATH_ORDER=mlx` and `TNX_QUANT_FAST=1`)
/// when unset or empty so a user who sets only `DS41_HINT8_ZERO_MLX=1` runs the exact measured release setup.
/// Caller holds `g_zero_mlx_mu`. Explicit non-empty user values in either env var always win.
fn applyZeroMlxRuntimeDefaultsLocked() void {
    if (envUnsetOrEmpty("QUICKSILVER_MATH_ORDER")) {
        _ = setenv("QUICKSILVER_MATH_ORDER", "mlx", 1);
        if (comptime has_quicksilver and @hasDecl(qs, "types") and @hasDecl(qs.types, "setMathOrder")) {
            qs.types.setMathOrder(.mlx);
        }
    }
    if (envUnsetOrEmpty("TNX_QUANT_FAST")) {
        _ = setenv("TNX_QUANT_FAST", "1", 1);
    }
}

/// Returns true when 100% Native Metal (Zero-MLX) execution is enabled via
/// `DS41_HINT8_ZERO_MLX=1` (or legacy `NVFP4_DS41_ZERO_MLX=1` / `DS41_ZERO_MLX=1`;
/// always `false` when built without `-Dquicksilver`).
pub fn zeroMlxEnabled() bool {
    if (comptime !has_quicksilver) return false;
    const cached = g_zero_mlx_flag.load(.acquire);
    if (cached != 0) return cached == 2;
    _ = std.c.pthread_mutex_lock(&g_zero_mlx_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_zero_mlx_mu);
    const again = g_zero_mlx_flag.load(.acquire);
    if (again != 0) return again == 2;
    const on = blk: {
        if (std.c.getenv("DS41_HINT8_ZERO_MLX")) |raw_v| {
            const sp = std.mem.trim(u8, std.mem.span(raw_v), " \t\r\n");
            if (sp.len > 0) break :blk parseEnvBool(raw_v);
        }
        if (std.c.getenv("NVFP4_DS41_ZERO_MLX")) |raw_v| {
            const sp = std.mem.trim(u8, std.mem.span(raw_v), " \t\r\n");
            if (sp.len > 0) break :blk parseEnvBool(raw_v);
        }
        break :blk parseEnvBool(std.c.getenv("DS41_ZERO_MLX"));
    };
    if (on) applyZeroMlxRuntimeDefaultsLocked();
    g_zero_mlx_flag.store(if (on) 2 else 1, .release);
    return on;
}

/// True when `DS41_HINT8_EXACT` (or legacy `NVFP4_DS41_EXACT`) is set to any non-zero value (e.g. `1` or `solo`).
pub fn exactNonZero() bool {
    const p = getenvPrefixed("EXACT") orelse return false;
    const t = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
    return t.len > 0 and !std.mem.eql(u8, t, "0");
}

/// Single owner for Zero-MLX's 6 default-on lossy int8 paths (`DS41_HINT8_HINT8_HEAD`,
/// `DS41_HINT8_PF_WOA_HINT8`, `DS41_HINT8_PF_ENGRAM_HINT8`, `DS41_HINT8_FLASH_I8`,
/// `DS41_HINT8_PF_IDX_I8`, `DS41_HINT8_PF_MOE_I8`). Returns true only when `DS41_HINT8_ZERO_MLX=1`
/// AND neither `DS41_HINT8_EXACT` (any non-zero value, e.g. `1` or `solo`) nor explicit
/// `DS41_HINT8_PRECISION=lossless` is set (legacy `NVFP4_DS41_*` aliases apply equally).
pub fn zeroMlxLossyDefaultsAllowed() bool {
    if (!zeroMlxEnabled()) return false;
    if (exactNonZero()) return false;
    if (getenvPrefixed("PRECISION")) |p| {
        const t = std.mem.trim(u8, std.mem.span(p), " \t\r\n");
        if (std.mem.eql(u8, t, "lossless")) return false;
    }
    return true;
}

/// Kit `mlx_c` C-ABI helpers not exposed directly on `mlx_serve_raw.mlx`
/// (used ONLY when `!zeroMlxEnabled()` or inside `hostArrayToNative` at the host ABI boundary).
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
pub const log = raw.log;
pub const system = raw.system;
pub const streamed = raw.streamed;
pub const foreign = raw.foreign;
pub const bases = raw.bases;
pub const bill = raw.bill;
pub const outside_model = raw.outside_model;
pub const mlx_kernels = raw.mlx_kernels;
pub const util = raw.util;
pub const tokenizer = raw.tokenizer;
pub const spec = raw.spec;
pub const vision = struct {
    pub const qwen_vision = struct {
        const rqv = raw.vision.qwen_vision;
        pub const FACTOR = rqv.FACTOR;
        pub const MIN_PIXELS = rqv.MIN_PIXELS;
        pub const MAX_PIXELS = rqv.MAX_PIXELS;
        pub const Resized = rqv.Resized;
        pub const ENGINE_MAX_PIXELS = rqv.ENGINE_MAX_PIXELS;
        pub const PixelBounds = rqv.PixelBounds;
        pub const effectivePixelBounds = rqv.effectivePixelBounds;
        pub const roundHalfEven = rqv.roundHalfEven;
        pub const smartResizeImage = rqv.smartResizeImage;
        pub const smartResizeDefault = rqv.smartResizeDefault;
        pub const Filter = rqv.Filter;
        pub const resampleWeightMatrix = rqv.resampleWeightMatrix;
        pub const resizeRgbBicubicFloatChw = rqv.resizeRgbBicubicFloatChw;
        pub const resizeRgbBicubicNormalizedChw = rqv.resizeRgbBicubicNormalizedChw;
        pub const resizeRgbNormalizedChw = rqv.resizeRgbNormalizedChw;
        pub const resizeInterleavedPil = rqv.resizeInterleavedPil;
        pub const imageTokenCount = rqv.imageTokenCount;
        pub const buildPixelValuesVideo = rqv.buildPixelValuesVideo;
        pub const buildPixelValues = rqv.buildPixelValues;
        pub const QwenVision = rqv.QwenVision;
        pub const fillVisionRope = rqv.fillVisionRope;
        pub const VISION_PREFIXES = rqv.VISION_PREFIXES;
        pub const PatchProjLayout = rqv.PatchProjLayout;
        pub const patchProjLayout = rqv.patchProjLayout;
        pub const budgetSize = rqv.budgetSize;
        pub const sampledFrame = rqv.sampledFrame;
        pub const UnitImage = rqv.UnitImage;
        pub const resizeToUnitChw = rqv.resizeToUnitChw;
        pub const budgetPixels = rqv.budgetPixels;
        pub const readBinF32 = rqv.readBinF32;

        pub fn resolveVisionPrefix(w: *const weights.resident.Weights) ?[]const u8 {
            var buf: [256]u8 = undefined;
            for (VISION_PREFIXES) |p| {
                const key = std.fmt.bufPrint(&buf, "{s}patch_embed.proj.weight", .{p}) catch unreachable;
                if (w.get(key) != null) return p;
            }
            return null;
        }

        pub fn visionRopeTables(allocator: std.mem.Allocator, grid_h: u32, grid_w: u32, merge: u32, head_dim: u32, theta: f64) !struct { cos: mlx.mlx_array, sin: mlx.mlx_array } {
            if (!zeroMlxEnabled()) {
                const t = try rqv.visionRopeTables(allocator, grid_h, grid_w, merge, head_dim, theta);
                return .{ .cos = t.cos, .sin = t.sin };
            }
            const n: usize = @as(usize, grid_h) * grid_w;
            const cos_buf = try allocator.alloc(f32, n * head_dim);
            defer allocator.free(cos_buf);
            const sin_buf = try allocator.alloc(f32, n * head_dim);
            defer allocator.free(sin_buf);
            rqv.fillVisionRope(cos_buf, sin_buf, grid_h, grid_w, merge, head_dim, theta);
            const shape = [_]c_int{ @intCast(n), 1, @intCast(head_dim) };
            const cos_arr = mlx.mlx_array_new_data(cos_buf.ptr, &shape, 3, .float32);
            if (cos_arr.ctx == null) return error.OutOfMemory;
            errdefer _ = mlx.mlx_array_free(cos_arr);
            const sin_arr = mlx.mlx_array_new_data(sin_buf.ptr, &shape, 3, .float32);
            if (sin_arr.ctx == null) return error.OutOfMemory;
            return .{ .cos = cos_arr, .sin = sin_arr };
        }
    };
};
pub const testing = raw.testing;
pub const startup_work = if (@hasDecl(raw, "startup_work")) raw.startup_work else struct {};
pub const config = if (@hasDecl(raw, "config")) raw.config else struct {};
pub const nax_host = if (@hasDecl(raw, "nax_host")) raw.nax_host else struct {};

// ── Explicit Host <-> Plugin ABI Edge Marshallers (Zero-MLX Boundary ONLY) ───

/// Imports a host `libmlxc` `raw.mlx.mlx_array` arriving from `mlx-serve` across the plugin ABI
/// into a fresh Quicksilver `qs.mlx.mlx_array` (returned as `mlx.mlx_array`). Borrows `host_arr`.
pub fn hostArrayToNative(host_arr: raw.mlx.mlx_array) !raw.mlx.mlx_array {
    if (host_arr.ctx == null) return .{ .ctx = null };
    if (comptime has_quicksilver) {
        var avail: bool = false;
        if (raw.mlx._mlx_array_is_available(&avail, host_arr) != 0 or !avail) {
            try raw.mlx.check(raw.mlx.mlx_array_eval(host_arr));
        }

        var src_arr = host_arr;
        var owned_contig = false;
        defer if (owned_contig) {
            _ = raw.mlx.mlx_array_free(src_arr);
        };

        var is_contig: bool = false;
        if (raw_extern._mlx_array_is_row_contiguous(&is_contig, host_arr) != 0 or !is_contig) {
            var c_arr = raw.mlx.mlx_array_new();
            errdefer _ = raw.mlx.mlx_array_free(c_arr);
            const s_raw = raw.mlx.gpuStream();
            defer _ = raw.mlx.mlx_stream_free(s_raw);
            try raw.mlx.check(raw.mlx.mlx_contiguous(&c_arr, host_arr, false, s_raw));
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
        return host_arr;
    }
}

/// Exports a Quicksilver native array into a fresh host `libmlxc` `raw.mlx.mlx_array`
/// for `mlx-serve` to consume (e.g. logits, draft_probs, vision rows, aux snapshot tensors).
/// Evaluates a batch of native arrays in a single GPU synchronization so subsequent
/// `nativeArrayToHost` calls pay zero extra GPU waits (used by sampled `verify` and batched `verifyGroup`).
pub fn nativeEvalBatch(arrs: []const raw.mlx.mlx_array) !void {
    if (comptime has_quicksilver) {
        if (!zeroMlxEnabled() or arrs.len == 0) return;
        var qs_buf: [32]qs.mlx.mlx_array = undefined;
        var n: usize = 0;
        for (arrs) |a| {
            if (a.ctx == null) continue;
            if (n < qs_buf.len) {
                qs_buf[n] = .{ .ctx = a.ctx };
                n += 1;
            } else {
                const v = qs.mlx.mlx_vector_array_new_data(&qs_buf, n);
                defer _ = qs.mlx.mlx_vector_array_free(v);
                if (qs.mlx.mlx_eval(v) != 0) return error.MlxError;
                qs_buf[0] = .{ .ctx = a.ctx };
                n = 1;
            }
        }
        if (n > 0) {
            const v = qs.mlx.mlx_vector_array_new_data(&qs_buf, n);
            defer _ = qs.mlx.mlx_vector_array_free(v);
            if (qs.mlx.mlx_eval(v) != 0) return error.MlxError;
        }
    }
}

/// Synchronizes GPU writes before reading back. Borrows `nat_arr`; caller frees `nat_arr`.
pub fn nativeArrayToHost(nat_arr: raw.mlx.mlx_array) !raw.mlx.mlx_array {
    if (nat_arr.ctx == null) return .{ .ctx = null };
    if (comptime has_quicksilver) {
        var src_qs: qs.mlx.mlx_array = .{ .ctx = nat_arr.ctx };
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

        if (qs.mlx.mlx_array_eval(src_qs) != 0) return error.MlxError;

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
        return nat_arr;
    }
}

/// Frees a host `raw.mlx.mlx_array` created by `nativeArrayToHost` (e.g. on partial-export cleanup).
pub fn freeEdgeArray(host_arr: raw.mlx.mlx_array) void {
    if (host_arr.ctx != null) _ = raw.mlx.mlx_array_free(host_arr);
}

const SuppressMaskCacheSlot = struct {
    raw_data_ptr: usize = 0,
    elem_cnt: usize = 0,
    raw_hold: raw.mlx.mlx_array = .{ .ctx = null },
    qs_hold: if (has_quicksilver) qs.mlx.mlx_array else raw.mlx.mlx_array = .{ .ctx = null },
};

var g_suppress_cache_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_suppress_cache: [8]SuppressMaskCacheSlot = @splat(.{});
var g_suppress_cache_next: usize = 0;

/// Identity-preserving Zero-MLX edge import for read-only `suppress_mask` (`[vocab] bool`).
/// Caches the imported native mask by host data pointer while pinning `raw_hold` so the host
/// buffer address cannot be recycled, avoiding a per-round host->GPU copy.
pub fn importEdgeSuppressMask(raw_arr: raw.mlx.mlx_array) !raw.mlx.mlx_array {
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
                const imported = try hostArrayToNative(raw_arr);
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
        return hostArrayToNative(raw_arr);
    } else {
        return raw_arr;
    }
}

/// Drains all pinned host/Quicksilver suppress-mask cache slots (called from `unload()`).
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

// ── Quicksilver Direct Primitives (replacing MLX-private HostGpu & steel) ───

/// One-row quantized matvec (`qs.mlx.qsRowQmv`), replacing `HostGpu.row_qmv` under Zero-MLX.
pub fn qsRowQmv(
    res: *raw.mlx.mlx_array,
    x: raw.mlx.mlx_array,
    w: raw.mlx.mlx_array,
    scales: raw.mlx.mlx_array,
    biases: raw.mlx.mlx_array,
    group_size: c_int,
    bits: c_int,
    mode: [*:0]const u8,
    s: raw.mlx.mlx_stream,
) c_int {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            if (comptime @hasDecl(qs.mlx, "qsRowQmv")) {
                return qs.mlx.qsRowQmv(
                    @ptrCast(res),
                    .{ .ctx = x.ctx },
                    .{ .ctx = w.ctx },
                    .{ .ctx = scales.ctx },
                    .{ .ctx = biases.ctx },
                    group_size,
                    bits,
                    mode,
                    .{ .ctx = s.ctx },
                );
            }
            return qs.mlx.mlx_quantized_matmul(
                @ptrCast(res),
                .{ .ctx = x.ctx },
                .{ .ctx = w.ctx },
                .{ .ctx = scales.ctx },
                .{ .ctx = biases.ctx },
                true,
                .{ .value = group_size, .has_value = true },
                .{ .value = bits, .has_value = true },
                mode,
                .{ .ctx = s.ctx },
            );
        }
    }
    _ = .{ res, x, w, scales, biases, group_size, bits, mode, s };
    return -1;
}

/// Uninitialized GPU buffer allocation (`qs.mlx.qsAllocUninit`), replacing `HostGpu.alloc_uninit` under Zero-MLX.
pub fn qsAllocUninit(
    res: *raw.mlx.mlx_array,
    shape: [*]const c_int,
    ndim: usize,
    dtype: raw.mlx.mlx_dtype,
) c_int {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            const qs_dt: qs.mlx.mlx_dtype = @enumFromInt(@intFromEnum(dtype));
            if (comptime @hasDecl(qs.mlx, "qsAllocUninit")) {
                return qs.mlx.qsAllocUninit(@ptrCast(res), shape, ndim, qs_dt);
            }
            if (comptime @hasDecl(qs.mlx, "mlx_empty")) {
                return qs.mlx.mlx_empty(@ptrCast(res), shape, ndim, qs_dt, qs.mlx.gpuStream());
            }
            return qs.mlx.mlx_zeros(@ptrCast(res), shape, ndim, qs_dt, qs.mlx.gpuStream());
        }
    }
    _ = .{ res, shape, ndim, dtype };
    return -1;
}

/// Hand-written Metal 4 NAX widening NT GEMM (`y f32 [M, N] = a [M, K] @ b [N, K]^T`),
/// bypassing `mlx_steel_sources` completely under Zero-MLX.
pub fn qsGemmNtWiden(
    res: *raw.mlx.mlx_array,
    a: raw.mlx.mlx_array,
    b: raw.mlx.mlx_array,
    kblk: u32,
    s: raw.mlx.mlx_stream,
) c_int {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            if (comptime @hasDecl(qs.mlx, "qsGemmNtWiden")) {
                return qs.mlx.qsGemmNtWiden(
                    @ptrCast(res),
                    .{ .ctx = a.ctx },
                    .{ .ctx = b.ctx },
                    kblk,
                    .{ .ctx = s.ctx },
                );
            }
            // Fallback when Quicksilver checkout predates `qsGemmNtWiden`: f32 widening matmul.
            const qs_s: qs.mlx.mlx_stream = .{ .ctx = s.ctx };
            var af = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(af);
            if (qs.mlx.mlx_astype(&af, .{ .ctx = a.ctx }, .float32, qs_s) != 0) return -1;
            var bf = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(bf);
            if (qs.mlx.mlx_astype(&bf, .{ .ctx = b.ctx }, .float32, qs_s) != 0) return -1;
            var bt = qs.mlx.mlx_array_new();
            defer _ = qs.mlx.mlx_array_free(bt);
            if (qs.mlx.mlx_transpose(&bt, bf, qs_s) != 0) return -1;
            return qs.mlx.mlx_matmul(@ptrCast(res), af, bt, qs_s);
        }
    }
    _ = .{ res, a, b, kblk, s };
    return -1;
}

pub fn qsWideReserveAvailable() bool {
    if (comptime has_quicksilver) {
        return zeroMlxEnabled() and @hasDecl(qs.mlx, "qsWideReserve");
    }
    return false;
}

pub fn qsWideReserve(min: usize, sizes: ?[*]const usize, n: usize) c_int {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            if (comptime @hasDecl(qs.mlx, "qsWideReserve")) {
                return qs.mlx.qsWideReserve(min, sizes, n);
            }
        }
    }
    return -1;
}

pub fn qsWideReserveStats(out: [*]usize, n: usize) void {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            if (comptime @hasDecl(qs.mlx, "qsWideReserveStats")) {
                qs.mlx.qsWideReserveStats(out, n);
                return;
            }
        }
    }
    for (0..n) |i| out[i] = 0;
}

pub fn qsWideReservePlant(alias: c_int) void {
    if (comptime has_quicksilver) {
        if (zeroMlxEnabled()) {
            if (comptime @hasDecl(qs.mlx, "qsWideReservePlant")) {
                qs.mlx.qsWideReservePlant(alias);
            }
        }
    }
}

// ── Wrapped `kit.mlx_device` ─────────────────────────────────────────────────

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
    pub var device_gen_override: ?DeviceGen = null;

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
        if (device_gen_override) |g| return g;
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

// ── Wrapped `kit.mlx_state` ──────────────────────────────────────────────────

pub const mlx_state = struct {
    const raw_st = raw.mlx_state;
    pub const mlxCacheLimitBytes = raw_st.mlxCacheLimitBytes;
    pub const mlxCacheLimitFromEnv = raw_st.mlxCacheLimitFromEnv;
    pub const applyMlxInt8Pin = raw_st.applyMlxInt8Pin;

    pub fn applyMlxCacheLimit() void {
        if (zeroMlxEnabled()) {
            const raw_env: ?[]const u8 = if (std.c.getenv("MLX_SERVE_CACHE_LIMIT")) |p| std.mem.span(p) else null;
            const cap = raw_st.mlxCacheLimitFromEnv(raw_env, raw.system.getTotalMemBytes());
            if (cap == 0 and raw_env == null) return;
            var prev: usize = 0;
            _ = mlx.mlx_set_cache_limit(&prev, @intCast(cap));
            return;
        }
        raw_st.applyMlxCacheLimit();
    }
};

// ── Wrapped `kit.mlx_array` ──────────────────────────────────────────────────

pub const mlx_array = struct {
    const raw_arr = raw.mlx_array;

    pub fn takeContig(s: mlx.mlx_stream, src: mlx.mlx_array, idx: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.takeContig(s, src, idx, axis);
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_take_axis(&view, src, idx, axis, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_contiguous(&out, view, false, s));
        return out;
    }

    pub fn materializedOwnedCopy(s: mlx.mlx_stream, x: mlx.mlx_array) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.materializedOwnedCopy(s, x);
        var zero = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zero);
        const scalar_shape = [_]c_int{1};
        try mlx.check(mlx.mlx_zeros(&zero, &scalar_shape, 0, mlx.mlx_array_dtype(x), s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, x, zero, s));
        return out;
    }

    pub fn concatAxis0(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.concatAxis0(s, parts);
        const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
        return out;
    }

    pub fn axisView(s: mlx.mlx_stream, arr: mlx.mlx_array, axis: usize, i: usize) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.axisView(s, arr, axis, i);
        const shape = mlx.getShape(arr);
        var start: [8]c_int = @splat(0);
        var stop: [8]c_int = @splat(0);
        const strides: [8]c_int = @splat(1);
        for (0..shape.len) |d| stop[d] = shape[d];
        start[axis] = @intCast(i);
        stop[axis] = @intCast(i + 1);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, arr, &start, @intCast(shape.len), &stop, @intCast(shape.len), &strides, @intCast(shape.len), s));
        return out;
    }

    pub fn concatAxis1(s: mlx.mlx_stream, parts: []const mlx.mlx_array) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.concatAxis1(s, parts);
        const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 1, s));
        return out;
    }

    pub fn concatRows(parts: []const mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.concatRows(parts, s);
        const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    pub fn scalarOf(val: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.scalarOf(val, dt, s);
        const raw_f = mlx.mlx_array_new_float(val);
        defer _ = mlx.mlx_array_free(raw_f);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, raw_f, dt, s));
        return out;
    }

    pub fn bf16Scalar(val: f32, s: mlx.mlx_stream) mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.bf16Scalar(val, s);
        const f32_arr = mlx.mlx_array_new_float(val);
        defer _ = mlx.mlx_array_free(f32_arr);
        var bf16_arr = mlx.mlx_array_new();
        _ = mlx.mlx_astype(&bf16_arr, f32_arr, .bfloat16, s);
        return bf16_arr;
    }

    pub inline fn lastDim(x: mlx.mlx_array) ?u32 {
        if (x.ctx == null) return null;
        const shape = mlx.getShape(x);
        if (shape.len == 0) return null;
        const d = shape[shape.len - 1];
        return if (d > 0) @as(u32, @intCast(d)) else null;
    }

    pub fn transposeBf16Weight(w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.transposeBf16Weight(w, s);
        const ndim = mlx.getShape(w).len;
        var perm: [8]c_int = undefined;
        for (0..ndim) |i| perm[i] = @intCast(i);
        perm[ndim - 2] = @intCast(ndim - 1);
        perm[ndim - 1] = @intCast(ndim - 2);
        var w_t = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(w_t);
        try mlx.check(mlx.mlx_transpose_axes(&w_t, w, &perm, @intCast(ndim), s));
        return w_t;
    }

    pub fn sliceLastDim(arr: mlx.mlx_array, start: c_int, stop: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
        if (!zeroMlxEnabled()) return raw_arr.sliceLastDim(arr, start, stop, s);
        const sh = mlx.getShape(arr);
        if (sh.len != 3) return error.BadShape;
        const st = [_]c_int{ 0, 0, start };
        const en = [_]c_int{ sh[0], sh[1], stop };
        const strides = [_]c_int{ 1, 1, 1 };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_slice(&out, arr, &st, 3, &en, 3, &strides, 3, s));
        return out;
    }
};

// ── Wrapped `kit.mlx_scope` ──────────────────────────────────────────────────

pub const mlx_scope = struct {
    const A = mlx.mlx_array;
    const S = mlx.mlx_stream;

    pub const Scope = struct {
        a: std.mem.Allocator,
        s: S,
        items: std.ArrayList(A) = .empty,

        pub fn init(a: std.mem.Allocator, s: S) Scope {
            return .{ .a = a, .s = s };
        }
        pub fn deinit(self: *Scope) void {
            for (self.items.items) |x| _ = mlx.mlx_array_free(x);
            self.items.deinit(self.a);
        }
        pub fn keep(self: *Scope, x: A) !A {
            self.items.append(self.a, x) catch |e| {
                _ = mlx.mlx_array_free(x);
                return e;
            };
            return x;
        }
        pub fn res(self: *Scope, rc: c_int, o: *const A) !A {
            if (rc != 0) {
                _ = mlx.mlx_array_free(o.*);
                return error.MlxError;
            }
            return self.keep(o.*);
        }
        pub fn out(_: *Scope, x: A) A {
            var o = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&o, x);
            return o;
        }
        pub fn add(sc: *Scope, x: A, y: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_add(&o, x, y, sc.s), &o);
        }
        pub fn sub(sc: *Scope, x: A, y: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_subtract(&o, x, y, sc.s), &o);
        }
        pub fn mul(sc: *Scope, x: A, y: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_multiply(&o, x, y, sc.s), &o);
        }
        pub fn scalar(sc: *Scope, v: f32) !A {
            return sc.keep(mlx.mlx_array_new_float(v));
        }
        pub fn addS(sc: *Scope, x: A, v: f32) !A {
            return sc.add(x, try sc.scalar(v));
        }
        pub fn mulS(sc: *Scope, x: A, v: f32) !A {
            return sc.mul(x, try sc.scalar(v));
        }
        pub fn matmul(sc: *Scope, x: A, y: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_matmul(&o, x, y, sc.s), &o);
        }
        pub fn tanh(sc: *Scope, x: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_tanh(&o, x, sc.s), &o);
        }
        pub fn sigmoid(sc: *Scope, x: A) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_sigmoid(&o, x, sc.s), &o);
        }
        pub fn silu(sc: *Scope, x: A) !A {
            return sc.mul(x, try sc.sigmoid(x));
        }
        pub fn astype(sc: *Scope, x: A, dt: mlx.mlx_dtype) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_astype(&o, x, dt, sc.s), &o);
        }
        pub fn reshape(sc: *Scope, x: A, shape: []const c_int) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, sc.s), &o);
        }
        pub fn transpose(sc: *Scope, x: A, axes: []const c_int) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_transpose_axes(&o, x, axes.ptr, axes.len, sc.s), &o);
        }
        pub fn broadcast(sc: *Scope, x: A, shape: []const c_int) !A {
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_broadcast_to(&o, x, shape.ptr, shape.len, sc.s), &o);
        }
        pub fn slice(sc: *Scope, x: A, axis: usize, start: c_int, stop: c_int) !A {
            const sh = mlx.getShape(x);
            var lo: [8]c_int = @splat(0);
            var hi: [8]c_int = undefined;
            const st: [8]c_int = @splat(1);
            @memcpy(hi[0..sh.len], sh);
            lo[axis] = start;
            hi[axis] = stop;
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_slice(&o, x, &lo, sh.len, &hi, sh.len, &st, sh.len, sc.s), &o);
        }
        pub fn concat(sc: *Scope, xs: []const A, axis: c_int) !A {
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (xs) |x| _ = mlx.mlx_vector_array_append_value(vec, x);
            var o = mlx.mlx_array_new();
            return sc.res(mlx.mlx_concatenate_axis(&o, vec, axis, sc.s), &o);
        }
    };
};

// ── Wrapped `kit.quant` ──────────────────────────────────────────────────────
// Routes `quant.params` shape/dtype queries through our wrapped `mlx` so Zero-MLX weight
// geometry resolution NEVER touches `raw.mlx` on Quicksilver handles!

pub const quant = struct {
    pub const layout = raw.quant.layout;
    pub const outside = raw.quant.outside;
    pub const gguf = struct {
        const rg = raw.quant.gguf;
        pub const root = rg.root;
        pub const quants = rg.quants;
        pub const claim = rg.claim;
        pub const contract = rg.contract;
        pub const deepseek41 = rg.deepseek41;

        pub const kernels = struct {
            const rk = rg.kernels;
            pub const GgmlType = rk.GgmlType;
            pub const Error = rk.Error;
            pub const MATVEC_MAX_ROWS = rk.MATVEC_MAX_ROWS;
            pub const Split = rk.Split;
            pub const splitLayout = rk.splitLayout;
            pub const isSplit = rk.isSplit;
            pub const rowBytes = rk.rowBytes;
            pub const packRows = rk.packRows;
            pub const TILE_MAX_ROWS = rk.TILE_MAX_ROWS;
            pub const blocksFor = rk.blocksFor;
            pub const headerFor = rk.headerFor;
            pub const Kind = rk.Kind;
            pub const matvecRows = rk.matvecRows;
            pub const rowsPerInstance = rk.rowsPerInstance;
            pub const SIMDGROUPS = rk.SIMDGROUPS;
            pub const SIMD_WIDTH = rk.SIMD_WIDTH;
            pub const MIN_SIMDGROUPS = rk.MIN_SIMDGROUPS;
            pub const gridOf = rk.gridOf;
            pub const preludeFor = rk.preludeFor;
            pub const source = rk.source;
            pub const inputNames = rk.inputNames;
            pub const kernelHeader = rk.kernelHeader;
            pub const pluginSource = rk.pluginSource;
            pub const pluginHeader = rk.pluginHeader;
            pub const all_types = rk.all_types;
            pub const Const = rk.Const;
            pub const layoutConsts = rk.layoutConsts;
            pub const run_starts_source = rk.run_starts_source;
            pub const RUN_TILE_ROWS = rk.RUN_TILE_ROWS;
            pub const GATHER_RPT = rk.GATHER_RPT;
            pub const GATHER_SIMDGROUPS = rk.GATHER_SIMDGROUPS;
            pub const GATHER_DOWN_SG = rk.GATHER_DOWN_SG;
            pub const GATHER_DOWN_RPT = rk.GATHER_DOWN_RPT;
            pub const SharedTail = rk.SharedTail;
            pub const available = rk.available;
            pub const backendHasKernels = rk.backendHasKernels;
            pub const matvecRpt = rk.matvecRpt;
            pub const Info = rk.Info;

            pub fn sentinel(info: Info, s: mlx.mlx_stream) !mlx.mlx_array {
                if (!zeroMlxEnabled()) return rk.sentinel(info, s);
                const id: c_int = @intCast(@intFromEnum(info.ty) + 1);
                const shape: []const c_int = if (info.tiled) |t| &.{ id, t.nk, t.r } else &.{id};
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, .bool_, s));
                try mlx.check(mlx.mlx_array_eval(out));
                return out;
            }

            pub fn infoOf(w: mlx.mlx_array, sc: mlx.mlx_array) ?Info {
                if (!zeroMlxEnabled()) return rk.infoOf(w, sc);
                if (sc.ctx == null or w.ctx == null) return null;
                if (mlx.mlx_array_dtype(sc) != .bool_ or mlx.mlx_array_dtype(w) != .uint8) return null;
                const sh = mlx.getShape(sc);
                if ((sh.len != 1 and sh.len != 3) or sh[0] <= 0) return null;
                const ty: GgmlType = @enumFromInt(@as(u32, @intCast(sh[0] - 1)));
                return .{ .ty = ty, .tiled = if (sh.len == 3) .{ .nk = sh[1], .r = sh[2] } else null };
            }

            pub fn pluginKernel(comptime name: [:0]const u8, comptime ins: []const [*:0]const u8, comptime body: [:0]const u8, comptime header: [:0]const u8, ty: GgmlType) Error!mlx.mlx_fast_metal_kernel {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.pluginKernel(name, ins, body, header, ty);
            }

            pub fn linear(info: Info, x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.linear(info, x, w, s);
            }

            pub fn gatherLinear(info: Info, x: mlx.mlx_array, w: mlx.mlx_array, lhs_idx: mlx.mlx_array, rhs_idx: mlx.mlx_array, sorted: bool, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.gatherLinear(info, x, w, lhs_idx, rhs_idx, sorted, s);
            }

            pub fn runStarts(ids: mlx.mlx_array, e: c_int, per: c_int, out: *[2]mlx.mlx_array, s: mlx.mlx_stream) !void {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.runStarts(ids, e, per, out, s);
            }

            pub fn gatherSwiGLU(gate: Info, up: Info, x: mlx.mlx_array, wg: mlx.mlx_array, wu: mlx.mlx_array, rhs_idx: mlx.mlx_array, sigtab: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
                if (zeroMlxEnabled()) return null;
                return rk.gatherSwiGLU(gate, up, x, wg, wu, rhs_idx, sigtab, s);
            }

            pub fn gatherDownReduce(info: Info, x: mlx.mlx_array, w: mlx.mlx_array, rhs_idx: mlx.mlx_array, wts: mlx.mlx_array, shared: ?SharedTail, s: mlx.mlx_stream) !?mlx.mlx_array {
                if (zeroMlxEnabled()) return null;
                return rk.gatherDownReduce(info, x, w, rhs_idx, wts, shared, s);
            }

            pub fn gatherNaxSwiGLU(gate: Info, up: Info, x: mlx.mlx_array, wg: mlx.mlx_array, wu: mlx.mlx_array, ids: mlx.mlx_array, wts: mlx.mlx_array, lim: mlx.mlx_array, s: mlx.mlx_stream) !?mlx.mlx_array {
                if (zeroMlxEnabled()) return null;
                return rk.gatherNaxSwiGLU(gate, up, x, wg, wu, ids, wts, lim, s);
            }

            pub fn dequantize(ty: GgmlType, w: mlx.mlx_array, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.dequantize(ty, w, dtype, s);
            }

            pub fn matvec(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.matvec(ty, x, w, s);
            }

            pub fn matmat(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.matmat(ty, x, w, s);
            }

            pub fn dequantMatmul(ty: GgmlType, x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return error.UnsupportedType;
                return rk.dequantMatmul(ty, x, w, s);
            }
        };
    };

    pub const params = struct {
        const rp = raw.quant.params;
        pub const BITS_CACHE_CAP = rp.BITS_CACHE_CAP;
        pub const QuantParams = rp.QuantParams;
        pub const QuantParamsCache = rp.QuantParamsCache;
        pub const BitsCache = rp.BitsCache;
        pub const QuantMode = rp.QuantMode;

        fn fpQuantModeFor(bits: u32, group_size: u32) ?QuantMode {
            if (bits == 8 and group_size == 32) return .mxfp8;
            if (bits == 4 and group_size == 32) return .mxfp4;
            if (bits == 4 and group_size == 16) return .nvfp4;
            return null;
        }

        fn fpParamsFromGeometry(model: QuantParams, w_cols: u32, s_cols: u32, in_dim: u32) ?QuantParams {
            if (w_cols == 0 or s_cols == 0 or in_dim == 0) return null;
            const packed_bits = w_cols * 32;
            if (packed_bits % in_dim != 0 or in_dim % s_cols != 0) return null;
            const bits = packed_bits / in_dim;
            const group_size = in_dim / s_cols;
            if (bits == model.bits and group_size == model.group_size) return null;
            const mode = fpQuantModeFor(bits, group_size) orelse return null;
            return .{ .bits = bits, .group_size = group_size, .mode = mode };
        }

        pub fn affineParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: u32) ?QuantParams {
            if (!zeroMlxEnabled()) return rp.affineParamsFromGeometry(w, sc, in_dim);
            if (sc.ctx == null or in_dim == 0) return null;
            const w_shape = mlx.getShape(w);
            const s_shape = mlx.getShape(sc);
            if (w_shape.len < 2 or s_shape.len < 2) return null;
            const w_cols: u32 = @intCast(w_shape[w_shape.len - 1]);
            const s_cols: u32 = @intCast(s_shape[s_shape.len - 1]);
            if (w_cols == 0 or s_cols == 0) return null;
            if ((w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0) return null;
            const bits = (w_cols * 32) / in_dim;
            const gs = in_dim / s_cols;
            switch (bits) {
                2, 3, 4, 5, 6, 8 => {},
                else => return null,
            }
            switch (gs) {
                32, 64, 128 => {},
                else => return null,
            }
            return .{ .bits = bits, .group_size = gs, .mode = .affine };
        }

        pub fn quantParamsFromGeometry(w: mlx.mlx_array, sc: mlx.mlx_array, biases_present: bool, in_dim: u32) ?QuantParams {
            if (!zeroMlxEnabled()) return rp.quantParamsFromGeometry(w, sc, biases_present, in_dim);
            if (sc.ctx == null or in_dim == 0) return null;
            if (biases_present or mlx.mlx_array_dtype(sc) != .uint8) {
                return affineParamsFromGeometry(w, sc, in_dim);
            }
            const w_shape = mlx.getShape(w);
            const s_shape = mlx.getShape(sc);
            if (w_shape.len < 2 or s_shape.len < 2) return null;
            const w_cols: u32 = @intCast(w_shape[w_shape.len - 1]);
            const s_cols: u32 = @intCast(s_shape[s_shape.len - 1]);
            if (w_cols == 0 or s_cols == 0) return null;
            if ((w_cols * 32) % in_dim != 0 or in_dim % s_cols != 0) return null;
            const mode = fpQuantModeFor((w_cols * 32) / in_dim, in_dim / s_cols) orelse return null;
            return .{ .bits = (w_cols * 32) / in_dim, .group_size = in_dim / s_cols, .mode = mode };
        }

        pub fn detectQuantBits(w: mlx.mlx_array, sc: mlx.mlx_array, group_size: u32) u32 {
            if (!zeroMlxEnabled()) return rp.detectQuantBits(w, sc, group_size);
            const w_shape = mlx.getShape(w);
            const s_shape = mlx.getShape(sc);
            if (w_shape.len < 2 or s_shape.len < 2) return 4;
            const w_cols: u32 = @intCast(w_shape[w_shape.len - 1]);
            const s_cols: u32 = @intCast(s_shape[s_shape.len - 1]);
            if (s_cols == 0) return 4;
            return (w_cols * 32) / (s_cols * group_size);
        }

        pub fn computeQuantParams(model: QuantParams, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) QuantParams {
            if (!zeroMlxEnabled()) return rp.computeQuantParams(model, w, sc, in_dim);
            const w_shape = mlx.getShape(w);
            const s_shape = mlx.getShape(sc);
            const w_cols: u32 = if (w_shape.len >= 2) @intCast(w_shape[w_shape.len - 1]) else 0;
            const s_cols: u32 = if (s_shape.len >= 2) @intCast(s_shape[s_shape.len - 1]) else 0;

            if (mlx.mlx_array_dtype(sc) == .bool_) return .{ .bits = model.bits, .group_size = model.group_size, .mode = .gguf };
            if (mlx.mlx_array_dtype(sc) == .uint8) {
                if (model.mode != .affine) {
                    if (in_dim) |in| {
                        if (fpParamsFromGeometry(model, w_cols, s_cols, in)) |qp| return qp;
                    } else if (s_cols > 0 and (w_cols * 32) % s_cols == 0) {
                        const per_group = (w_cols * 32) / s_cols;
                        const bits: u32 = if (per_group == 256) 8 else 4;
                        const gs = per_group / bits;
                        if (fpQuantModeFor(bits, gs)) |mode| return .{ .bits = bits, .group_size = gs, .mode = mode };
                    }
                    return model;
                }
                const gs: u32 = if (w_cols > 0 and s_cols > 0) (w_cols * 32) / (s_cols * 8) else 32;
                return .{ .bits = 8, .group_size = gs, .mode = .mxfp8 };
            }

            if (model.mode == .affine) {
                if (in_dim) |in| {
                    if (affineParamsFromGeometry(w, sc, in)) |qp| return qp;
                }
                return .{
                    .bits = detectQuantBits(w, sc, model.group_size),
                    .group_size = model.group_size,
                    .mode = .affine,
                };
            }

            if (in_dim) |in| {
                if (in > 0 and s_cols > 0 and w_cols > 0) {
                    return .{ .bits = (w_cols * 32) / in, .group_size = in / s_cols, .mode = .affine };
                }
            }
            if (w_cols > 0 and s_cols > 0) {
                const ratio = (w_cols * 32) / s_cols;
                return .{ .bits = @max(ratio / 64, 1), .group_size = 64, .mode = .affine };
            }
            return .{ .bits = 8, .group_size = 64, .mode = .affine };
        }

        pub fn quantParamsOrDense(model: QuantParams, w: mlx.mlx_array, sc: mlx.mlx_array, in_dim: ?u32) QuantParams {
            if (sc.ctx == null) return model;
            return computeQuantParams(model, w, sc, in_dim);
        }
    };
};

// ── Wrapped `kit.weights` ────────────────────────────────────────────────────
// Routes ALL safetensors weight loading (`loadWeightsOpt`, `loadSafetensorsFile`,
// `loadWeightsFile`, `loadWeightsSingleFile`, `Weights.deinit`, etc.) natively through
// zero-copy `mmap` (`native_weights.zig`) when `zeroMlxEnabled()`, while keeping Stock MLX
// behavior 100% unchanged when `!zeroMlxEnabled()`.

pub const weights = struct {
    pub const shard = raw.weights.shard;
    pub const lora = if (@hasDecl(raw.weights, "lora")) raw.weights.lora else struct {};

    pub const resident = struct {
        const rr = raw.weights.resident;
        pub const indexShardSet = rr.indexShardSet;
        pub const freeShardSet = rr.freeShardSet;

        pub const Weights = struct {
            map: std.StringHashMap(mlx.mlx_array),
            allocator: std.mem.Allocator,
            w8: raw.blocks.dit.w8a8.Overlay = .{},

            pub fn init(allocator: std.mem.Allocator) Weights {
                return .{
                    .map = std.StringHashMap(mlx.mlx_array).init(allocator),
                    .allocator = allocator,
                };
            }

            fn fromRaw(rw: rr.Weights) Weights {
                return .{
                    .map = rw.map,
                    .allocator = rw.allocator,
                    .w8 = rw.w8,
                };
            }

            pub fn deinit(self: *Weights) void {
                var it = self.map.iterator();
                while (it.next()) |entry| {
                    _ = mlx.mlx_array_free(entry.value_ptr.*);
                    self.allocator.free(entry.key_ptr.*);
                }
                self.map.deinit();
                self.w8.deinit(self.allocator);
            }

            pub fn get(self: *const Weights, name: []const u8) ?mlx.mlx_array {
                return self.map.get(name);
            }

            pub fn source(self: *const Weights) raw.abi.quant.Source {
                return .{ .ctx = @constCast(self), .get = getIn };
            }

            fn getIn(ctx: ?*anyopaque, name: raw.abi.quant.Str) callconv(.c) raw.abi.quant.Array {
                const self: *const Weights = @ptrCast(@alignCast(ctx.?));
                return .{ .ctx = (self.get(name.slice()) orelse return .{}).ctx };
            }

            pub fn replace(self: *Weights, name: []const u8, arr: mlx.mlx_array) void {
                if (self.map.getPtr(name)) |p| {
                    _ = mlx.mlx_array_free(p.*);
                    p.* = arr;
                }
            }

            pub fn dropPrefix(self: *Weights, prefix: []const u8) void {
                var found = true;
                while (found) {
                    found = false;
                    var it = self.map.iterator();
                    while (it.next()) |e| if (std.mem.startsWith(u8, e.key_ptr.*, prefix)) {
                        self.remove(e.key_ptr.*);
                        found = true;
                        break;
                    };
                }
            }

            pub fn dropBlock(self: *Weights, comptime fmt: []const u8, idx: usize) void {
                var buf: [128]u8 = undefined;
                self.dropPrefix(std.fmt.bufPrint(&buf, fmt, .{idx}) catch return);
            }

            pub fn put(self: *Weights, name: []const u8, arr: mlx.mlx_array) !void {
                if (self.map.contains(name)) return self.replace(name, arr);
                const key = try self.allocator.dupe(u8, name);
                errdefer self.allocator.free(key);
                try self.map.put(key, arr);
            }

            pub fn remove(self: *Weights, name: []const u8) void {
                const kv = self.map.fetchRemove(name) orelse return;
                _ = mlx.mlx_array_free(kv.value);
                self.allocator.free(kv.key);
            }

            pub fn removeArray(self: *Weights, arr: mlx.mlx_array) bool {
                var it = self.map.iterator();
                while (it.next()) |e| if (e.value_ptr.ctx == arr.ctx) {
                    self.remove(e.key_ptr.*);
                    return true;
                };
                return false;
            }

            pub fn replaceArray(self: *Weights, arr: mlx.mlx_array, with: mlx.mlx_array) bool {
                var it = self.map.valueIterator();
                while (it.next()) |v| if (v.ctx == arr.ctx) {
                    _ = mlx.mlx_array_free(v.*);
                    v.* = with;
                    return true;
                };
                return false;
            }

            pub fn count(self: *const Weights) u32 {
                return @intCast(self.map.count());
            }
        };

        pub const Resident = struct {
            weights: Weights,

            pub fn adopt(w: Weights) Resident {
                return .{ .weights = w };
            }

            pub fn deinit(self: *Resident) void {
                self.weights.deinit();
            }

            pub fn source(self: *const Resident) raw.abi.quant.Source {
                return .{ .ctx = @constCast(self), .get = get, .resident = true, .release = release, .replace = replace };
            }

            /// When `!zeroMlxEnabled()`, safely delegates to `raw.weights.resident.Resident.take`
            /// (preserving exact host struct layout) and adopts its map.
            /// When `zeroMlxEnabled()`, returns `null` so the plugin loads shards zero-copy natively.
            pub fn take(src: *const raw.abi.quant.Source) ?Weights {
                if (zeroMlxEnabled()) return null;
                const raw_w = rr.Resident.take(src) orelse return null;
                return Weights.fromRaw(raw_w);
            }

            fn get(ctx: ?*anyopaque, name: raw.abi.quant.Str) callconv(.c) raw.abi.quant.Array {
                const self: *const Resident = @ptrCast(@alignCast(ctx.?));
                const a = self.weights.get(name.slice()) orelse return .{};
                return .{ .ctx = a.ctx };
            }

            fn release(ctx: ?*anyopaque, a: raw.abi.quant.Array) callconv(.c) bool {
                const self: *Resident = @ptrCast(@alignCast(ctx.?));
                return self.weights.removeArray(.{ .ctx = a.ctx });
            }

            fn replace(ctx: ?*anyopaque, a: raw.abi.quant.Array, with: raw.abi.quant.Array) callconv(.c) bool {
                const self: *Resident = @ptrCast(@alignCast(ctx.?));
                return self.weights.replaceArray(.{ .ctx = a.ctx }, .{ .ctx = with.ctx });
            }
        };

        pub fn loadWeightsFile(allocator: std.mem.Allocator, model_dir: []const u8, file: []const u8) !Weights {
            if (comptime has_quicksilver) {
                if (zeroMlxEnabled()) {
                    var w = Weights.init(allocator);
                    errdefer w.deinit();
                    const path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, file });
                    defer allocator.free(path);
                    try native_weights.loadSingleFileNative(mlx, allocator, &w, path);
                    log.info("[weights/qs] loaded {d} tensors zero-copy from {s}\n", .{ w.count(), file });
                    return w;
                }
            }
            return Weights.fromRaw(try rr.loadWeightsFile(allocator, model_dir, file));
        }
    };

    pub const load = struct {
        const rl = raw.weights.load;
        pub const Weights = resident.Weights;
        pub const loadWeightsFile = resident.loadWeightsFile;
        pub const LoadOpts = rl.LoadOpts;
        pub const KeepKey = rl.KeepKey;
        pub const Owners = rl.Owners;
        pub const Carriers = rl.Carriers;
        pub const indexOwners = rl.indexOwners;
        pub const dsv41DropsKey = rl.dsv41DropsKey;
        pub const dsv41VisionKey = rl.dsv41VisionKey;
        pub const dsv41_text_prefix = rl.dsv41_text_prefix;
        pub const keepsTensor = rl.keepsTensor;
        pub const shouldKeepWeightKey = rl.shouldKeepWeightKey;
        pub const narrowsLoadedF16 = rl.narrowsLoadedF16;
        pub const narrowsLoadedF32Norm = rl.narrowsLoadedF32Norm;
        pub const narrow1dDefault = rl.narrow1dDefault;
        pub const narrow1dEnabled = rl.narrow1dEnabled;
        pub const reportF16Narrowing = rl.reportF16Narrowing;
        pub const qwen4NormNeedsFold = rl.qwen4NormNeedsFold;

        const HeaderEntry = struct {
            key: []const u8,
            is_packed: bool,
        };

        fn readSafetensorsHeader(io: std.Io, dir: std.Io.Dir, name: []const u8, buf: []u8) ?[]const u8 {
            const f = dir.openFile(io, name, .{}) catch return null;
            defer f.close(io);
            var len_buf: [8]u8 = undefined;
            if (f.readPositionalAll(io, &len_buf, 0) catch 0 != 8) return null;
            const hlen: usize = @intCast(std.mem.readInt(u64, &len_buf, .little));
            if (hlen == 0 or hlen > buf.len) return null;
            if (f.readPositionalAll(io, buf[0..hlen], 8) catch 0 != hlen) return null;
            return buf[0..hlen];
        }

        fn headerWeights(arena: std.mem.Allocator, raw_hdr: []const u8) []const HeaderEntry {
            var parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw_hdr, .{}) catch return &.{};
            if (parsed != .object) return &.{};
            var out: std.ArrayList(HeaderEntry) = .empty;
            var it = parsed.object.iterator();
            while (it.next()) |e| {
                const k = e.key_ptr.*;
                if (!std.mem.endsWith(u8, k, ".weight")) continue;
                const dt = if (e.value_ptr.* == .object) e.value_ptr.object.get("dtype") else null;
                const affine = dt != null and dt.? == .string and
                    (std.mem.eql(u8, dt.?.string, "U32") or std.mem.eql(u8, dt.?.string, "U8"));
                out.append(arena, .{ .key = k, .is_packed = affine }) catch return out.items;
            }
            return out.items;
        }

        fn foldCarrier(arena: std.mem.Allocator, car: *Carriers, e: HeaderEntry, shard_name: []const u8, owners: *const Owners) void {
            const k = e.key;
            if (car.getPtr(k)) |vp| {
                if (vp.* == null) return;
                const prior = vp.*.?;
                if (std.mem.eql(u8, prior, shard_name)) return;
                if (owners.get(k)) |own| {
                    vp.* = if (std.mem.eql(u8, own, shard_name) or std.mem.eql(u8, prior, own)) own else null;
                    return;
                }
                if (e.is_packed) {
                    vp.* = arena.dupe(u8, shard_name) catch return;
                    return;
                }
                vp.* = prior;
                return;
            }
            const dup_k = arena.dupe(u8, k) catch return;
            const dup_shard = arena.dupe(u8, shard_name) catch return;
            car.put(arena, dup_k, dup_shard) catch return;
        }

        pub fn viewByteAffineWeights(w: *Weights, s: mlx.mlx_stream) !void {
            var buf: [512]u8 = undefined;
            var it = w.map.iterator();
            while (it.next()) |e| {
                const key = e.key_ptr.*;
                if (!std.mem.endsWith(u8, key, ".weight") or mlx.mlx_array_dtype(e.value_ptr.*) != .uint8) continue;
                const shape = mlx.getShape(e.value_ptr.*);
                if (shape.len == 0 or @rem(shape[shape.len - 1], 4) != 0) continue;
                const base = key[0 .. key.len - ".weight".len];
                const scales = std.fmt.bufPrint(&buf, "{s}.scales", .{base}) catch continue;
                if (w.map.get(scales) == null) continue;
                const biases = std.fmt.bufPrint(&buf, "{s}.biases", .{base}) catch continue;
                if (w.map.get(biases) == null) continue;
                var words = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(words);
                try mlx.check(mlx.mlx_view(&words, e.value_ptr.*, .uint32, s));
                _ = mlx.mlx_array_free(e.value_ptr.*);
                e.value_ptr.* = words;
            }
        }

        pub fn loadSafetensorsFile(
            allocator: std.mem.Allocator,
            w: *Weights,
            path: [*:0]const u8,
            s: mlx.mlx_stream,
            opts: LoadOpts,
        ) !void {
            if (comptime has_quicksilver) {
                if (zeroMlxEnabled()) {
                    try native_weights.loadSafetensorsNative(mlx, rl, allocator, w, path, s, opts);
                    return;
                }
            }
            var raw_w: raw.weights.resident.Weights = .{ .map = w.map, .allocator = w.allocator, .w8 = w.w8 };
            defer {
                w.map = raw_w.map;
                w.w8 = raw_w.w8;
            }
            try rl.loadSafetensorsFile(allocator, &raw_w, path, s, opts);
        }

        pub fn loadWeightsSingleFile(allocator: std.mem.Allocator, abs_path: []const u8) !Weights {
            if (comptime has_quicksilver) {
                if (zeroMlxEnabled()) {
                    var w = Weights.init(allocator);
                    errdefer w.deinit();
                    try native_weights.loadSingleFileNative(mlx, allocator, &w, abs_path);
                    if (w.count() == 0) return error.NoWeightFiles;
                    return w;
                }
            }
            return Weights.fromRaw(try rl.loadWeightsSingleFile(allocator, abs_path));
        }

        pub fn loadWeights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
            return loadWeightsOpt(io, allocator, model_dir, .{});
        }

        pub fn loadWeightsWithVision(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) !Weights {
            return loadWeightsOpt(io, allocator, model_dir, .{ .vision = true });
        }

        pub fn loadWeightsOpt(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, opts: LoadOpts) !Weights {
            if (!zeroMlxEnabled()) {
                return Weights.fromRaw(try rl.loadWeightsOpt(io, allocator, model_dir, opts));
            }
            var dir = try std.Io.Dir.openDirAbsolute(io, model_dir, .{ .iterate = true });
            defer dir.close(io);
            return loadWeightsFromOpenDir(io, allocator, dir, model_dir, opts);
        }

        pub fn loadWeightsFromOpenDir(io: std.Io, allocator: std.mem.Allocator, dir: std.Io.Dir, model_dir: []const u8, opts: LoadOpts) !Weights {
            if (!zeroMlxEnabled()) {
                return Weights.fromRaw(try rl.loadWeightsFromOpenDir(io, allocator, dir, model_dir, opts));
            }
            var w = Weights.init(allocator);
            errdefer w.deinit();

            const s = mlx.weightLoadStream();
            defer _ = mlx.mlx_stream_free(s);

            var referenced = resident.indexShardSet(io, dir);
            defer if (referenced) |*r| resident.freeShardSet(r);

            var scan_arena = std.heap.ArenaAllocator.init(allocator);
            defer scan_arena.deinit();
            var owners: ?Owners = indexOwners(io, scan_arena.allocator(), dir);
            var kept_shards: ?std.StringHashMapUnmanaged(void) = null;
            if (opts.keep_key) |kk| if (owners) |o| {
                var ks: std.StringHashMapUnmanaged(void) = .empty;
                var oit = o.iterator();
                while (oit.next()) |e| {
                    if (kk.keep(kk.ctx, e.key_ptr.*)) try ks.put(scan_arena.allocator(), e.value_ptr.*, {});
                }
                kept_shards = ks;
            };
            var carriers: Carriers = .empty;
            var hbuf: []u8 = &.{};
            if (owners) |_| hbuf = scan_arena.allocator().alloc(u8, 1 << 20) catch hbuf;

            if (owners) |_| {
                var hd = dir.iterate();
                while (hd.next(io) catch null) |entry| {
                    if (entry.kind != .file and entry.kind != .sym_link) continue;
                    if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
                    if (referenced) |r| if (!r.contains(entry.name)) continue;
                    if (kept_shards) |ks| if (!ks.contains(entry.name)) continue;
                    if (hbuf.len > 0) {
                        if (readSafetensorsHeader(io, dir, entry.name, hbuf)) |hdr| {
                            for (headerWeights(scan_arena.allocator(), hdr)) |e| {
                                foldCarrier(scan_arena.allocator(), &carriers, e, entry.name, &owners.?);
                            }
                        }
                    }
                }
            }

            var file_count: u32 = 0;
            var it = dir.iterate();
            while (try it.next(io)) |entry| {
                if (entry.kind != .file and entry.kind != .sym_link) continue;
                if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
                if (referenced) |r| if (!r.contains(entry.name)) {
                    log.warn("skipping {s}: not named by model.safetensors.index.json\n", .{entry.name});
                    continue;
                };
                if (kept_shards) |ks| if (!ks.contains(entry.name)) continue;

                const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, entry.name }, 0);
                defer allocator.free(path);

                log.info("Loading {s} (zero-copy mmap)...\n", .{entry.name});
                var shard_opts = opts;
                shard_opts.shard = entry.name;
                if (owners) |*o| {
                    shard_opts.owners = o;
                    shard_opts.carriers = &carriers;
                }
                try loadSafetensorsFile(allocator, &w, path, s, shard_opts);
                file_count += 1;
            }
            if (opts.modelopt) if (referenced) |r| {
                var kit_it = r.keyIterator();
                while (kit_it.next()) |name| {
                    if (std.mem.indexOfScalar(u8, name.*, '/') == null or std.mem.indexOf(u8, name.*, "..") != null) continue;
                    if (kept_shards) |ks| if (!ks.contains(name.*)) continue;
                    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, name.* }, 0);
                    defer allocator.free(path);
                    log.info("Loading {s} (zero-copy mmap)...\n", .{name.*});
                    var shard_opts = opts;
                    shard_opts.shard = name.*;
                    if (owners) |*o| {
                        shard_opts.owners = o;
                        shard_opts.carriers = &carriers;
                    }
                    try loadSafetensorsFile(allocator, &w, path, s, shard_opts);
                    file_count += 1;
                }
            };

            if (w.count() == 0) {
                log.err("no usable weights loaded from {s} ({d} *.safetensors file(s) found)\n", .{ model_dir, file_count });
                return error.NoWeightFiles;
            }

            try viewByteAffineWeights(&w, s);
            log.info("Loaded {d} weights from {d} file(s) [Zero-MLX]\n", .{ w.count(), file_count });
            if (!opts.defer_qwen4_norms) reportF16Narrowing();
            return w;
        }

        pub fn dequantizeSmall(
            w: *mlx.mlx_array,
            sc: *mlx.mlx_array,
            bi: *mlx.mlx_array,
            in_dim: u32,
            owned: *std.ArrayList(mlx.mlx_array),
            allocator: std.mem.Allocator,
            s: mlx.mlx_stream,
        ) !void {
            if (!zeroMlxEnabled()) return rl.dequantizeSmall(w, sc, bi, in_dim, owned, allocator, s);
            if (sc.ctx == null or bi.ctx == null) return;
            const qp = quant.params.affineParamsFromGeometry(w.*, sc.*, in_dim) orelse return;
            var d = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(d);
            try mlx.check(mlx.mlx_dequantize(&d, w.*, sc.*, bi.*, mlx.mlx_optional_int.some(@intCast(qp.group_size)), mlx.mlx_optional_int.some(@intCast(qp.bits)), "affine", .{ .ctx = null }, .{ .value = mlx.mlx_array_dtype(sc.*), .has_value = true }, s));
            try mlx.check(mlx.mlx_array_eval(d));
            try owned.append(allocator, d);
            w.* = d;
            sc.* = .{ .ctx = null };
            bi.* = .{ .ctx = null };
        }
    };
};

// ── Wrapped `kit.blocks` ─────────────────────────────────────────────────────
// Native Quicksilver implementations for every `kit.blocks.*` call reached by `ds41_hint8`:
// `blocks.embedding.gatherQuantizedRows`, `blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable`,
// `blocks.moe.verify_kernels.moePrefillRoutePack`, `blocks.mlp.activations.clampedSwiGLU`,
// `blocks.mlp.fused_activations.{sigmoidTableFor,swigluSigTable,fusedSwiGLU,fusedClampedSwiGLU}`,
// and `blocks.hc.hc_prefill.sigmoidTable`. Delegates verbatim to `raw.blocks.*` when `!zeroMlxEnabled()`.

fn f32ToBf16Bits(x: f32) u16 {
    if (std.math.isNan(x)) return 0x7fc0;
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) >= 0x7f800000) return @intCast(u >> 16);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% 0x7fff +% lsb;
    return @intCast(rounded >> 16);
}

fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact MLX Metal `Sigmoid<bfloat16_t>` rounding (0-ULP bit-identical across all 65,536 patterns).
fn bf16SigmoidBits(bits: u16) u16 {
    const x = bf16BitsToF32(bits);
    if (std.math.isNan(x)) return 0x7fc0;
    const ax = @abs(x);
    const ex = bf16BitsToF32(f32ToBf16Bits(@exp(ax)));
    const den = bf16BitsToF32(f32ToBf16Bits(1.0 + ex));
    const y_b = f32ToBf16Bits(1.0 / den);
    if (x < 0.0) return y_b;
    return f32ToBf16Bits(1.0 - bf16BitsToF32(y_b));
}

fn f16SigmoidBits(bits: u16) u16 {
    const x_h: f16 = @bitCast(bits);
    if (std.math.isNan(x_h)) return 0x7e00;
    const x_f: f32 = @floatCast(x_h);
    const ex_h: f16 = @floatCast(@exp(@abs(x_f)));
    const den_h: f16 = @as(f16, 1.0) + ex_h;
    const y_h: f16 = @as(f16, 1.0) / den_h;
    const out_h: f16 = if (x_h < 0.0) y_h else (@as(f16, 1.0) - y_h);
    return @bitCast(out_h);
}

pub const blocks = struct {
    const rb = raw.blocks;
    pub const norms = rb.norms;
    pub const conv = rb.conv;
    pub const ssm = rb.ssm;
    pub const schedulers = rb.schedulers;
    pub const vae = rb.vae;
    pub const dit = rb.dit;
    pub const qmm = rb.qmm;
    pub const rope = rb.rope;
    pub const attention = rb.attention;
    pub const gdn = rb.gdn;
    pub const kda = rb.kda;

    pub const embedding = struct {
        pub fn gatherQuantizedRows(
            s: mlx.mlx_stream,
            w: mlx.mlx_array,
            scales: mlx.mlx_array,
            biases: mlx.mlx_array,
            ids: mlx.mlx_array,
            group_size: u32,
            bits: u32,
            mode: quant.params.QuantMode,
            global_scale: mlx.mlx_array,
            out_dtype: mlx.mlx_optional_dtype,
        ) !mlx.mlx_array {
            if (!zeroMlxEnabled()) {
                return rb.embedding.gatherQuantizedRows(s, w, scales, biases, ids, group_size, bits, mode, global_scale, out_dtype);
            }
            var taken_w = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_w);
            try mlx.check(mlx.mlx_take_axis(&taken_w, w, ids, 0, s));

            var taken_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_s);
            try mlx.check(mlx.mlx_take_axis(&taken_s, scales, ids, 0, s));

            var taken_b = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(taken_b);
            if (biases.ctx != null) {
                try mlx.check(mlx.mlx_take_axis(&taken_b, biases, ids, 0, s));
            }

            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_dequantize(
                &out,
                taken_w,
                taken_s,
                taken_b,
                mlx.mlx_optional_int.some(@intCast(group_size)),
                mlx.mlx_optional_int.some(@intCast(bits)),
                mode.cstr(),
                global_scale,
                out_dtype,
                s,
            ));
            return out;
        }
    };

    pub const linear = struct {
        pub const fused_rows = rb.linear.fused_rows;
        pub const prefill_dq_gemm = rb.linear.prefill_dq_gemm;
        pub const qmatmul = rb.linear.qmatmul;
        pub const qmv_rows = rb.linear.qmv_rows;
        pub const verify_projection = rb.linear.verify_projection;
        pub const verify_qmm = rb.linear.verify_qmm;

        pub const verify_qmm_nax = struct {
            const rv = rb.linear.verify_qmm_nax;
            pub const VQMM_NAX_HEADER = rv.VQMM_NAX_HEADER;
            pub const naxMinMForBits = rv.naxMinMForBits;
            pub const verifyQmmNaxEnabledForMFrom = rv.verifyQmmNaxEnabledForMFrom;

            pub fn verifyQmmNaxAvailable() bool {
                if (zeroMlxEnabled()) return mlx_device.naxAvailable();
                return rv.verifyQmmNaxAvailable();
            }

            pub fn verifyQmmNaxEnabledForM(m: c_int, K: c_int, N: c_int) bool {
                if (zeroMlxEnabled()) return verifyQmmNaxAvailable();
                return rv.verifyQmmNaxEnabledForM(m, K, N);
            }
        };
    };

    pub const mlp = struct {
        pub const dense = rb.mlp.dense;
        pub const gelu = rb.mlp.gelu;

        pub const fused_activations = struct {
            const rfa = rb.mlp.fused_activations;
            pub const SWIGLU_SOURCE = rfa.SWIGLU_SOURCE;
            pub const SWIGLU_CLAMP_SOURCE = rfa.SWIGLU_CLAMP_SOURCE;
            pub const TABLE_MUL_SOURCE = rfa.TABLE_MUL_SOURCE;
            pub const swigluFusedEnabled = rfa.swigluFusedEnabled;

            var qs_sig_tables_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
            var qs_sig_tables: [2]?mlx.mlx_array = .{ null, null };

            pub fn sigmoidTableFor(s: mlx.mlx_stream, dt: mlx.mlx_dtype) !mlx.mlx_array {
                if (!zeroMlxEnabled()) return rfa.sigmoidTableFor(s, dt);
                const slot: usize = switch (dt) {
                    .bfloat16 => 0,
                    .float16 => 1,
                    else => return error.UnsupportedSwigluDtype,
                };
                _ = std.c.pthread_mutex_lock(&qs_sig_tables_mu);
                defer _ = std.c.pthread_mutex_unlock(&qs_sig_tables_mu);
                if (qs_sig_tables[slot]) |t| return t;
                const N: usize = 1 << 16;
                const buf = try std.heap.c_allocator.alloc(u16, N);
                defer std.heap.c_allocator.free(buf);
                for (buf, 0..) |*dst, i| {
                    const bits: u16 = @intCast(i);
                    dst.* = if (dt == .bfloat16) bf16SigmoidBits(bits) else f16SigmoidBits(bits);
                }
                const sh = [_]c_int{@intCast(N)};
                const table = mlx.mlx_array_new_data(@ptrCast(buf.ptr), &sh, 1, dt);
                if (table.ctx == null) return error.OutOfMemory;
                qs_sig_tables[slot] = table;
                return table;
            }

            pub fn swigluSigTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype, allocator: std.mem.Allocator) !mlx.mlx_array {
                if (!zeroMlxEnabled()) return rfa.swigluSigTable(s, dt, allocator);
                return sigmoidTableFor(s, dt);
            }

            pub fn fusedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array) !?mlx.mlx_array {
                if (!zeroMlxEnabled()) return rfa.fusedSwiGLU(s, gate, up);
                var sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sig);
                try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
                var silu = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(silu);
                try mlx.check(mlx.mlx_multiply(&silu, gate, sig, s));
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_multiply(&out, silu, up, s));
                return out;
            }

            pub fn fusedClampedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array, limit: f32) !?mlx.mlx_array {
                if (!zeroMlxEnabled()) return rfa.fusedClampedSwiGLU(s, gate, up, limit);
                // Fall back to native `activations.clampedSwiGLU` in caller.
                return null;
            }
        };

        pub const activations = struct {
            const ra = rb.mlp.activations;
            pub const swigluClampLimit = ra.swigluClampLimit;
            pub const HiddenAct = ra.HiddenAct;

            pub fn clampedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array, limit: f32) !mlx.mlx_array {
                if (!zeroMlxEnabled()) return ra.clampedSwiGLU(s, gate, up, limit);
                const dt = mlx.mlx_array_dtype(gate);
                const hi = try mlx_array.scalarOf(limit, dt, s);
                defer _ = mlx.mlx_array_free(hi);
                const lo = try mlx_array.scalarOf(-limit, dt, s);
                defer _ = mlx.mlx_array_free(lo);
                var g = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g);
                try mlx.check(mlx.mlx_minimum(&g, gate, hi, s));
                var u = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(u);
                try mlx.check(mlx.mlx_clip(&u, up, lo, hi, s));
                var sig = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sig);
                try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
                var act = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(act);
                try mlx.check(mlx.mlx_multiply(&act, g, sig, s));
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_multiply(&out, act, u, s));
                return out;
            }
        };
    };

    pub const hc = struct {
        pub const hc_decode2 = rb.hc.hc_decode2;

        pub const hc_prefill = struct {
            const rhp = rb.hc.hc_prefill;
            pub const max_seq = rhp.max_seq;
            pub const Pending = rhp.Pending;
            pub const Norm = rhp.Norm;

            pub fn sigmoidTable(s: mlx.mlx_stream) !mlx.mlx_array {
                if (zeroMlxEnabled()) return mlp.fused_activations.sigmoidTableFor(s, .bfloat16);
                return rhp.sigmoidTable(s);
            }
        };
    };

    pub const moe = struct {
        pub const decode = rb.moe.decode;
        pub const down_reduce = rb.moe.down_reduce;
        pub const expert_sum = rb.moe.expert_sum;
        pub const experts = rb.moe.experts;
        pub const gather_qmm_nax = rb.moe.gather_qmm_nax;
        pub const gather_qmv = rb.moe.gather_qmv;
        pub const gather_qmv_rows = rb.moe.gather_qmv_rows;
        pub const moe_affine4 = rb.moe.moe_affine4;
        pub const moe_fp4 = rb.moe.moe_fp4;
        pub const router_kernel = rb.moe.router_kernel;
        pub const routing = rb.moe.routing;
        pub const weights = rb.moe.weights;

        pub const verify_kernels = struct {
            const rvk = rb.moe.verify_kernels;
            pub const VERIFY_EXPERT_REUSE_SOURCE = rvk.VERIFY_EXPERT_REUSE_SOURCE;
            pub const VERIFY_EXPERT_REDUCE_SOURCE = rvk.VERIFY_EXPERT_REDUCE_SOURCE;
            pub const VERIFY_ROUTE_PACK_SOURCE = rvk.VERIFY_ROUTE_PACK_SOURCE;
            pub const PREFILL_ROUTE_HIST_SOURCE = rvk.PREFILL_ROUTE_HIST_SOURCE;
            pub const PREFILL_ROUTE_SCAN_SOURCE = rvk.PREFILL_ROUTE_SCAN_SOURCE;
            pub const PREFILL_ROUTE_SCATTER_SOURCE = rvk.PREFILL_ROUTE_SCATTER_SOURCE;

            pub const VerifyRoutePack = struct {
                inverse: mlx.mlx_array = .{},
                sorted: mlx.mlx_array = .{},
                lhs: mlx.mlx_array = .{},
                pub fn deinit(self: *VerifyRoutePack) void {
                    inline for (.{ "inverse", "sorted", "lhs" }) |name| {
                        if (@field(self, name).ctx != null) _ = mlx.mlx_array_free(@field(self, name));
                    }
                }
            };

            const PREFILL_ROUTE_BLOCK: c_int = 256;
            var qs_route_kernels_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
            var qs_route_kernels: [3]?mlx.mlx_fast_metal_kernel = .{ null, null, null };

            fn getRouteKernel(slot: usize, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
                _ = std.c.pthread_mutex_lock(&qs_route_kernels_mu);
                defer _ = std.c.pthread_mutex_unlock(&qs_route_kernels_mu);
                if (qs_route_kernels[slot]) |k| return k;
                const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
                defer _ = mlx.mlx_vector_string_free(iv);
                const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
                defer _ = mlx.mlx_vector_string_free(ov);
                const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, source, "", true, false);
                if (k.ctx == null) return error.MetalKernelCompileFailed;
                qs_route_kernels[slot] = k;
                return k;
            }

            fn runRouteKernel(s: mlx.mlx_stream, k: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, outs: []const *mlx.mlx_array) !void {
                const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
                defer _ = mlx.mlx_vector_array_free(iv);
                var ov = mlx.mlx_vector_array_new();
                defer _ = mlx.mlx_vector_array_free(ov);
                try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
                for (outs, 0..) |out, i| try mlx.check(mlx.mlx_vector_array_get(out, ov, i));
            }

            pub fn moePrefillRoutePack(s: mlx.mlx_stream, ids: mlx.mlx_array, top_k: c_int, experts_n: c_int) !?VerifyRoutePack {
                if (!zeroMlxEnabled()) {
                    const r = (try rvk.moePrefillRoutePack(s, ids, top_k, experts_n)) orelse return null;
                    return .{ .inverse = r.inverse, .sorted = r.sorted, .lhs = r.lhs };
                }
                if (!mlx.streamIsGpu(s) or ids.ctx == null or mlx.mlx_array_dtype(ids) != .uint32) return null;
                if (top_k < 1 or experts_n < 1 or experts_n > 1024) return null;
                const shape = mlx.getShape(ids);
                if (shape.len != 1 or @mod(shape[0], top_k) != 0 or @divTrunc(shape[0], top_k) <= 32) return null;
                const n = shape[0];
                const n_blocks = @divTrunc(n + PREFILL_ROUTE_BLOCK - 1, PREFILL_ROUTE_BLOCK);
                const hist = try getRouteKernel(0, "prefill_route_hist", &.{"ids"}, &.{"counts"}, PREFILL_ROUTE_HIST_SOURCE);
                const scan = try getRouteKernel(1, "prefill_route_scan", &.{"counts"}, &.{"offsets"}, PREFILL_ROUTE_SCAN_SOURCE);
                const scatter = try getRouteKernel(2, "prefill_route_scatter", &.{ "ids", "offsets" }, &.{ "inverse", "sorted", "lhs" }, PREFILL_ROUTE_SCATTER_SOURCE);
                const table = [_]c_int{n_blocks * experts_n};

                var cfgs: [3]mlx.mlx_fast_metal_kernel_config = undefined;
                var built: usize = 0;
                defer for (cfgs[0..built]) |cfg| {
                    _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                };
                for (&cfgs, 0..) |*cfg, i| {
                    cfg.* = mlx.mlx_fast_metal_kernel_config_new();
                    built += 1;
                    if (i < 2) {
                        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg.*, &table, 1, .uint32));
                    } else {
                        for (0..3) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg.*, shape.ptr, 1, .uint32));
                    }
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg.*, if (i == 1) 256 else n_blocks * PREFILL_ROUTE_BLOCK, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg.*, 256, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg.*, "E", experts_n));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg.*, "TOPK", top_k));
                }

                var counts = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(counts);
                try runRouteKernel(s, hist, &.{ids}, cfgs[0], &.{&counts});

                var offsets = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(offsets);
                try runRouteKernel(s, scan, &.{counts}, cfgs[1], &.{&offsets});

                var result: VerifyRoutePack = .{ .inverse = mlx.mlx_array_new(), .sorted = mlx.mlx_array_new(), .lhs = mlx.mlx_array_new() };
                errdefer result.deinit();
                try runRouteKernel(s, scatter, &.{ ids, offsets }, cfgs[2], &.{ &result.inverse, &result.sorted, &result.lhs });
                return result;
            }
        };
    };
};

// ── Wrapped `kit.mlx` ────────────────────────────────────────────────────────
// Identical types and signatures to `raw.mlx`:
// - When `zeroMlxEnabled()`: dispatches 100% of calls directly to `qs.mlx.*`.
// - When `!zeroMlxEnabled()`: delegates 100% verbatim to `raw.mlx.*`.

pub const mlx = struct {
    const base = raw.mlx;

    pub var op_count: std.atomic.Value(u64) = .init(0);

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
            std.debug.assert(std.enums.values(base.mlx_dtype).len == std.enums.values(qs.mlx.mlx_dtype).len);
            for (std.enums.values(base.mlx_dtype)) |v| {
                std.debug.assert(@intFromEnum(v) == @intFromEnum(@field(qs.mlx.mlx_dtype, @tagName(v))));
            }
            std.debug.assert(std.enums.values(base.mlx_device_type).len == std.enums.values(qs.mlx.mlx_device_type).len);
            for (std.enums.values(base.mlx_device_type)) |v| {
                std.debug.assert(@intFromEnum(v) == @intFromEnum(@field(qs.mlx.mlx_device_type, @tagName(v))));
            }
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

    pub const DtypeTrace = struct {
        path: []const u8,
        on: bool,
        last: base.mlx_dtype,

        pub fn begin(path: []const u8, h: base.mlx_array, weight: ?base.mlx_array) DtypeTrace {
            const on = base.dtypeTraceArm(path);
            const d = mlx_array_dtype(h);
            if (on) {
                const wd = if (weight) |w| @tagName(mlx_array_dtype(w)) else "none";
                log.info("[dtype-trace] {s}: residual in = {s}, first weight = {s}\n", .{ path, @tagName(d), wd });
            }
            return .{ .path = path, .on = on, .last = d };
        }

        pub fn layer(self: *DtypeTrace, h: base.mlx_array, layer_idx: usize) void {
            if (!self.on) return;
            const d = mlx_array_dtype(h);
            const step = base.dtypeStep(self.last, d);
            if (step == .quiet) return;
            log.info("[dtype-trace] {s}: residual {s} at layer {d}: {s} -> {s}\n", .{ self.path, @tagName(step), layer_idx, @tagName(self.last), @tagName(d) });
            self.last = d;
        }

        pub fn end(self: *DtypeTrace, h: base.mlx_array) void {
            if (!self.on) return;
            const d = mlx_array_dtype(h);
            log.info("[dtype-trace] {s}: residual out = {s}\n", .{ self.path, @tagName(d) });
            self.last = d;
        }
    };

    // ── Custom Metal Kernel Seam ─────────────────────────────────────────────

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
                return fromQsKern(qs.mlx.mlx_fast_metal_kernel_new(
                    name,
                    toQsVecStr(input_names),
                    toQsVecStr(output_names),
                    source,
                    header,
                    ensure_row_contiguous,
                    atomic_outputs,
                ));
            }
        }
        return base.mlx_fast_metal_kernel_new(name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
    }

    pub fn mlx_fast_metal_kernel_free(k: base.mlx_fast_metal_kernel) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_free(toQsKern(k));
        }
        return base.mlx_fast_metal_kernel_free(k);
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
                return qs.mlx.mlx_fast_metal_kernel_apply(
                    toQsVecPtr(res),
                    toQsKern(kernel),
                    toQsVec(inputs),
                    toQsCfg(cfg),
                    toQsStream(stream),
                );
            }
        }
        return base.mlx_fast_metal_kernel_apply(res, kernel, inputs, cfg, stream);
    }

    pub fn mlx_fast_metal_kernel_config_new() base.mlx_fast_metal_kernel_config {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsCfg(qs.mlx.mlx_fast_metal_kernel_config_new());
        }
        return base.mlx_fast_metal_kernel_config_new();
    }

    pub fn mlx_fast_metal_kernel_config_free(c: base.mlx_fast_metal_kernel_config) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_free(toQsCfg(c));
        }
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
        return base.mlx_fast_metal_kernel_config_add_output_arg(c, shape, size, dtype);
    }

    pub fn mlx_fast_metal_kernel_config_set_grid(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_grid(toQsCfg(c), x, y, z);
        }
        return base.mlx_fast_metal_kernel_config_set_grid(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_thread_group(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_thread_group(toQsCfg(c), x, y, z);
        }
        return base.mlx_fast_metal_kernel_config_set_thread_group(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_init_value(c: base.mlx_fast_metal_kernel_config, val: f32) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_set_init_value(toQsCfg(c), val);
        }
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
        return base.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(toQsCfg(c), name, val);
        }
        return base.mlx_fast_metal_kernel_config_add_template_arg_bool(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, dtype: base.mlx_dtype) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(toQsCfg(c), name, toQsDtype(dtype));
        }
        return base.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, name, dtype);
    }

    // ── Device, Stream, Memory, String & Error Helpers ───────────────────────

    pub fn check(ret: c_int) !void {
        _ = op_count.fetchAdd(1, .monotonic);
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

    pub fn mlx_map_string_to_string_insert(map: base.mlx_map_string_to_string, key: [*:0]const u8, value: [*:0]const u8) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_map_string_to_string_insert")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_string_insert(toQsMapStr(map), key, value);
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_map_string_to_string_insert(map, key, value);
    }

    pub fn mlx_map_string_to_string_get(value: *[*:0]const u8, map: base.mlx_map_string_to_string, key: [*:0]const u8) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_map_string_to_string_get")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_string_get(value, toQsMapStr(map), key);
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_map_string_to_string_get(value, map, key);
    }

    pub fn mlx_map_string_to_array_iterator_new(map: base.mlx_map_string_to_array) base.mlx_map_string_to_array_iterator {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_map_string_to_array_iterator_new")) {
            if (zeroMlxEnabled()) {
                const it = qs.mlx.mlx_map_string_to_array_iterator_new(toQsMapArr(map));
                return .{ .ctx = it.ctx, .map_ctx = it.map_ctx };
            }
        }
        if (zeroMlxEnabled()) return .{ .ctx = null, .map_ctx = null };
        return base.mlx_map_string_to_array_iterator_new(map);
    }

    pub fn mlx_map_string_to_array_iterator_free(it: base.mlx_map_string_to_array_iterator) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_map_string_to_array_iterator_free")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_iterator_free(.{ .ctx = it.ctx, .map_ctx = it.map_ctx });
        }
        if (zeroMlxEnabled()) return 0;
        return base.mlx_map_string_to_array_iterator_free(it);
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
        return base.getShape(a);
    }

    pub fn mlx_array_new() base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new());
        }
        return base.mlx_array_new();
    }

    pub fn mlx_array_free(a: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_free(toQsArr(a));
        }
        return base.mlx_array_free(a);
    }

    pub fn mlx_array_set(dst: *base.mlx_array, src: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_set(toQsArrPtr(dst), toQsArr(src));
        }
        return base.mlx_array_set(dst, src);
    }

    pub fn mlx_array_new_data(data: ?*const anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_data(data, shape, dim, toQsDtype(dtype)));
        }
        return base.mlx_array_new_data(data, shape, dim, dtype);
    }

    /// Zero-copy uninitialized host-writable array for Quicksilver Zero-MLX CPU decoders (e.g.
    /// Engram `hint4xlRows`), avoiding an intermediate `mmap` + `@memcpy` + `munmap`.
    /// Returns `.{ .ctx = null }` when Stock MLX is active or allocation fails.
    pub fn qsArrayAllocUninitialized(shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.qsArrayAllocUninitialized(shape, dim, toQsDtype(dtype)));
        }
        return .{ .ctx = null };
    }

    pub fn mlx_array_new_float(val: f32) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_float(val));
        }
        return base.mlx_array_new_float(val);
    }

    pub fn mlx_array_new_int(val: c_int) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_int(val));
        }
        return base.mlx_array_new_int(val);
    }

    pub fn mlx_array_new_bool(val: bool) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_bool(val));
        }
        return base.mlx_array_new_bool(val);
    }

    pub fn mlx_array_eval(a: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_eval(toQsArr(a));
        }
        return base.mlx_array_eval(a);
    }

    pub fn mlx_eval(v: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_eval(toQsVec(v));
        }
        return base.mlx_eval(v);
    }

    pub fn mlx_async_eval(v: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_async_eval(toQsVec(v));
        }
        return base.mlx_async_eval(v);
    }

    pub fn mlx_transpose_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_transpose_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, toQsStream(s));
        }
        return base.mlx_transpose_axes(res, a, axes, axes_num, s);
    }

    pub fn mlx_full(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, vals: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_full(toQsArrPtr(res), shape, shape_num, toQsArr(vals), toQsDtype(dtype), toQsStream(s));
        }
        return base.mlx_full(res, shape, shape_num, vals, dtype, s);
    }

    pub fn mlx_array_dtype(a: base.mlx_array) base.mlx_dtype {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsDtype(qs.mlx.mlx_array_dtype(toQsArr(a)));
        }
        return base.mlx_array_dtype(a);
    }

    pub fn mlx_array_ndim(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_ndim(toQsArr(a));
        }
        return base.mlx_array_ndim(a);
    }

    pub fn mlx_array_size(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_size(toQsArr(a));
        }
        return base.mlx_array_size(a);
    }

    pub fn mlx_array_itemsize(a: base.mlx_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_itemsize(toQsArr(a));
        }
        return base.mlx_array_itemsize(a);
    }

    pub fn mlx_array_shape(a: base.mlx_array) [*]const c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_shape(toQsArr(a));
        }
        return base.mlx_array_shape(a);
    }

    pub fn mlx_array_strides(a: base.mlx_array) [*]const usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_strides(toQsArr(a));
        }
        return base.mlx_array_strides(a);
    }

    pub fn mlx_vector_array_new() base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new());
        }
        return base.mlx_vector_array_new();
    }

    pub fn mlx_vector_array_new_data(data: [*]const base.mlx_array, size: usize) base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new_data(@ptrCast(data), size));
        }
        return base.mlx_vector_array_new_data(data, size);
    }

    pub fn mlx_vector_array_new_value(val: base.mlx_array) base.mlx_vector_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsVec(qs.mlx.mlx_vector_array_new_value(toQsArr(val)));
        }
        return base.mlx_vector_array_new_value(val);
    }

    pub fn mlx_vector_array_append_value(vec: base.mlx_vector_array, val: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_append_value(toQsVec(vec), toQsArr(val));
        }
        return base.mlx_vector_array_append_value(vec, val);
    }

    pub fn mlx_vector_array_size(vec: base.mlx_vector_array) usize {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_size(toQsVec(vec));
        }
        return base.mlx_vector_array_size(vec);
    }

    pub fn mlx_vector_array_get(res: *base.mlx_array, vec: base.mlx_vector_array, idx: usize) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_get(toQsArrPtr(res), toQsVec(vec), idx);
        }
        return base.mlx_vector_array_get(res, vec, idx);
    }

    pub fn mlx_vector_array_free(vec: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_vector_array_free(toQsVec(vec));
        }
        return base.mlx_vector_array_free(vec);
    }

    pub fn mlx_reshape(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_reshape(toQsArrPtr(res), toQsArr(a), shape, shape_num, toQsStream(s));
        }
        return base.mlx_reshape(res, a, shape, shape_num, s);
    }

    pub fn mlx_view(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_view(toQsArrPtr(res), toQsArr(a), toQsDtype(dtype), toQsStream(s));
        }
        return base.mlx_view(res, a, dtype, s);
    }

    pub fn mlx_squeeze(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_squeeze(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_squeeze(res, a, s);
    }

    pub fn mlx_expand_dims(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_expand_dims(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        return base.mlx_expand_dims(res, a, axis, s);
    }

    pub fn mlx_copy(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_copy(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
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
        return base.mlx_slice(res, a, start, start_num, stop, stop_num, strides, strides_num, s);
    }

    pub fn mlx_contiguous(res: *base.mlx_array, a: base.mlx_array, allow_col_major: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_contiguous(toQsArrPtr(res), toQsArr(a), allow_col_major, toQsStream(s));
        }
        return base.mlx_contiguous(res, a, allow_col_major, s);
    }

    pub fn mlx_take_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), axis, toQsStream(s));
        }
        return base.mlx_take_axis(res, a, indices, axis, s);
    }

    pub fn mlx_tile(res: *base.mlx_array, a: base.mlx_array, reps: [*]const c_int, reps_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_tile(toQsArrPtr(res), toQsArr(a), reps, reps_num, toQsStream(s));
        }
        return base.mlx_tile(res, a, reps, reps_num, s);
    }

    pub fn mlx_fast_rms_norm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rms_norm(toQsArrPtr(res), toQsArr(x), toQsArr(w), eps, toQsStream(s));
        }
        return base.mlx_fast_rms_norm(res, x, w, eps, s);
    }

    pub fn mlx_fast_layer_norm(res: *base.mlx_array, x: base.mlx_array, weight: base.mlx_array, bias: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_fast_layer_norm")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_layer_norm(toQsArrPtr(res), toQsArr(x), toQsArr(weight), toQsArr(bias), eps, toQsStream(s));
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_fast_layer_norm(res, x, weight, bias, eps, s);
    }

    pub fn mlx_matmul(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_matmul(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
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
        return base.mlx_quantized_matmul(res, x, w, scales, biases, transpose, group_size, bits, mode, s);
    }

    pub fn mlx_concatenate_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_concatenate_axis(toQsArrPtr(res), toQsVec(arrays), axis, toQsStream(s));
        }
        return base.mlx_concatenate_axis(res, arrays, axis, s);
    }

    pub fn mlx_astype(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_astype(toQsArrPtr(res), toQsArr(a), toQsDtype(dtype), toQsStream(s));
        }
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
        return base.mlx_zeros(res, shape, shape_num, dtype, s);
    }

    pub fn mlx_add(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_add(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_add(res, a, b, s);
    }

    pub fn mlx_subtract(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_subtract(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_subtract(res, a, b, s);
    }

    pub fn mlx_multiply(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_multiply(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_multiply(res, a, b, s);
    }

    pub fn mlx_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_divide(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_divide(res, a, b, s);
    }

    pub fn mlx_sigmoid(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sigmoid(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_sigmoid(res, a, s);
    }

    pub fn mlx_argmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argmax_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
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
        return base.mlx_fast_scaled_dot_product_attention(res, queries, keys, values, scale, mask_mode, mask_arr, sinks, force_fused, s);
    }

    pub fn mlx_logsumexp_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logsumexp_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        return base.mlx_logsumexp_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_tanh(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_tanh(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_tanh(res, a, s);
    }
    pub fn mlx_where(res: *base.mlx_array, cond: base.mlx_array, x: base.mlx_array, y: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_where(toQsArrPtr(res), toQsArr(cond), toQsArr(x), toQsArr(y), toQsStream(s));
        }
        return base.mlx_where(res, cond, x, y, s);
    }
    pub fn mlx_argpartition_axis(res: *base.mlx_array, a: base.mlx_array, kth: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argpartition_axis(toQsArrPtr(res), toQsArr(a), kth, axis, toQsStream(s));
        }
        return base.mlx_argpartition_axis(res, a, kth, axis, s);
    }
    pub fn mlx_take_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take_along_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), axis, toQsStream(s));
        }
        return base.mlx_take_along_axis(res, a, indices, axis, s);
    }
    pub fn mlx_sum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sum_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        return base.mlx_sum_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        return base.mlx_mean_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_softmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, precise: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_softmax_axis(toQsArrPtr(res), toQsArr(a), axis, precise, toQsStream(s));
        }
        return base.mlx_softmax_axis(res, a, axis, precise, s);
    }
    pub fn mlx_negative(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_negative(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_negative(res, a, s);
    }
    pub fn mlx_argsort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_argsort_axis(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        return base.mlx_argsort_axis(res, a, axis, s);
    }
    pub fn mlx_floor_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_floor_divide(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_floor_divide(res, a, b, s);
    }
    pub fn mlx_broadcast_to(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_broadcast_to(toQsArrPtr(res), toQsArr(a), shape, shape_num, toQsStream(s));
        }
        return base.mlx_broadcast_to(res, a, shape, shape_num, s);
    }
    pub fn mlx_stack_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_stack_axis(toQsArrPtr(res), toQsVec(arrays), axis, toQsStream(s));
        }
        return base.mlx_stack_axis(res, arrays, axis, s);
    }
    pub fn mlx_exp(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_exp(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_exp(res, a, s);
    }
    pub fn mlx_rsqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_rsqrt(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_rsqrt(res, a, s);
    }
    pub fn mlx_sqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sqrt(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_sqrt(res, a, s);
    }
    pub fn mlx_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_equal(res, a, b, s);
    }
    pub fn mlx_greater(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_greater(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_greater(res, a, b, s);
    }
    pub fn mlx_less(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_less(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_less(res, a, b, s);
    }
    pub fn mlx_maximum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_maximum(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_maximum(res, a, b, s);
    }
    pub fn mlx_minimum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_minimum(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_minimum(res, a, b, s);
    }
    pub fn mlx_gather_mm(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_gather_mm(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsArr(lhs_indices), toQsArr(rhs_indices), sorted_indices, toQsStream(s));
        }
        return base.mlx_gather_mm(res, a, b, lhs_indices, rhs_indices, sorted_indices, s);
    }
    pub fn mlx_gather_qmm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, transpose: bool, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_gather_qmm(toQsArrPtr(res), toQsArr(x), toQsArr(w), toQsArr(scales), toQsArr(biases), toQsArr(lhs_indices), toQsArr(rhs_indices), transpose, toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), sorted_indices, toQsStream(s));
        }
        return base.mlx_gather_qmm(res, x, w, scales, biases, lhs_indices, rhs_indices, transpose, group_size, bits, mode, global_scale, sorted_indices, s);
    }
    pub fn mlx_topk_axis(res: *base.mlx_array, a: base.mlx_array, k: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_topk_axis(toQsArrPtr(res), toQsArr(a), k, axis, toQsStream(s));
        }
        return base.mlx_topk_axis(res, a, k, axis, s);
    }
    pub fn mlx_sort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sort_axis(toQsArrPtr(res), toQsArr(a), axis, toQsStream(s));
        }
        return base.mlx_sort_axis(res, a, axis, s);
    }
    pub fn mlx_dequantize(res: *base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_dequantize(toQsArrPtr(res), toQsArr(w), toQsArr(scales), toQsArr(biases), toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), toQsOptDtype(dtype), toQsStream(s));
        }
        return base.mlx_dequantize(res, w, scales, biases, group_size, bits, mode, global_scale, dtype, s);
    }
    pub fn mlx_quantize(res: *base.mlx_vector_array, w: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_quantize(toQsVecPtr(res), toQsArr(w), toQsOptInt(group_size), toQsOptInt(bits), mode, toQsArr(global_scale), toQsStream(s));
        }
        return base.mlx_quantize(res, w, group_size, bits, mode, global_scale, s);
    }
    pub fn mlx_conv1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_conv1d(toQsArrPtr(res), toQsArr(input), toQsArr(weight), stride, padding, dilation, groups, toQsStream(s));
        }
        return base.mlx_conv1d(res, input, weight, stride, padding, dilation, groups, s);
    }
    pub fn mlx_transpose(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_transpose(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_transpose(res, a, s);
    }
    pub fn mlx_swapaxes(res: *base.mlx_array, a: base.mlx_array, axis1: c_int, axis2: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_swapaxes(toQsArrPtr(res), toQsArr(a), axis1, axis2, toQsStream(s));
        }
        return base.mlx_swapaxes(res, a, axis1, axis2, s);
    }
    pub fn mlx_split(res: *base.mlx_vector_array, a: base.mlx_array, num_splits: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_split(toQsVecPtr(res), toQsArr(a), num_splits, axis, toQsStream(s));
        }
        return base.mlx_split(res, a, num_splits, axis, s);
    }
    pub fn mlx_pad(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, low_pad: [*]const c_int, low_pad_num: usize, high_pad: [*]const c_int, high_pad_num: usize, pad_value: base.mlx_array, mode: [*:0]const u8, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_pad(toQsArrPtr(res), toQsArr(a), axes, axes_num, low_pad, low_pad_num, high_pad, high_pad_num, toQsArr(pad_value), mode, toQsStream(s));
        }
        return base.mlx_pad(res, a, axes, axes_num, low_pad, low_pad_num, high_pad, high_pad_num, pad_value, mode, s);
    }
    pub fn mlx_depends(res: *base.mlx_vector_array, inputs: base.mlx_vector_array, dependencies: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_depends(toQsVecPtr(res), toQsVec(inputs), toQsVec(dependencies));
        }
        return base.mlx_depends(res, inputs, dependencies);
    }
    pub fn mlx_as_strided(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, strides: [*]const i64, strides_num: usize, offset: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_as_strided(toQsArrPtr(res), toQsArr(a), shape, shape_num, strides, strides_num, offset, toQsStream(s));
        }
        return base.mlx_as_strided(res, a, shape, shape_num, strides, strides_num, offset, s);
    }
    pub fn mlx_ones(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_ones(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), toQsStream(s));
        }
        return base.mlx_ones(res, shape, shape_num, dtype, s);
    }
    pub fn mlx_arange(res: *base.mlx_array, start: f64, stop: f64, step: f64, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_arange(toQsArrPtr(res), start, stop, step, toQsDtype(dtype), toQsStream(s));
        }
        return base.mlx_arange(res, start, stop, step, dtype, s);
    }
    pub fn mlx_put_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_put_along_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsArr(values), axis, toQsStream(s));
        }
        return base.mlx_put_along_axis(res, a, indices, values, axis, s);
    }
    pub fn mlx_scatter_add_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_scatter_add_axis(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsArr(values), axis, toQsStream(s));
        }
        return base.mlx_scatter_add_axis(res, a, indices, values, axis, s);
    }
    pub fn _mlx_array_is_available(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx._mlx_array_is_available(res, toQsArr(arr));
        }
        return base._mlx_array_is_available(res, arr);
    }
    pub fn _mlx_array_is_row_contiguous(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx._mlx_array_is_row_contiguous(res, toQsArr(arr));
        }
        return raw_extern._mlx_array_is_row_contiguous(res, arr);
    }
    pub fn arrayIsAvailable(arr: base.mlx_array) bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.arrayIsAvailable(toQsArr(arr));
        }
        if (@hasDecl(base, "arrayIsAvailable")) {
            return base.arrayIsAvailable(arr);
        }
        var ready = false;
        return base._mlx_array_is_available(&ready, arr) == 0 and ready;
    }
    pub fn mlx_array_data_bfloat16(arr: base.mlx_array) ?[*]const u16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_bfloat16(toQsArr(arr));
        }
        return base.mlx_array_data_bfloat16(arr);
    }
    pub fn mlx_array_data_bool(arr: base.mlx_array) ?[*]const bool {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_bool(toQsArr(arr));
        }
        return base.mlx_array_data_bool(arr);
    }
    pub fn mlx_array_data_float16(arr: base.mlx_array) ?[*]const f16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_float16(toQsArr(arr));
        }
        return base.mlx_array_data_float16(arr);
    }
    pub fn mlx_array_data_float32(arr: base.mlx_array) ?[*]const f32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_float32(toQsArr(arr));
        }
        return base.mlx_array_data_float32(arr);
    }
    pub fn mlx_array_data_int32(arr: base.mlx_array) ?[*]const i32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_int32(toQsArr(arr));
        }
        return base.mlx_array_data_int32(arr);
    }
    pub fn mlx_array_data_int64(arr: base.mlx_array) ?[*]const i64 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_int64(toQsArr(arr));
        }
        return raw_extern.mlx_array_data_int64(arr);
    }
    pub fn mlx_array_data_uint16(arr: base.mlx_array) ?[*]const u16 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint16(toQsArr(arr));
        }
        return base.mlx_array_data_uint16(arr);
    }
    pub fn mlx_array_data_uint32(arr: base.mlx_array) ?[*]const u32 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint32(toQsArr(arr));
        }
        return base.mlx_array_data_uint32(arr);
    }
    pub fn mlx_array_data_uint64(arr: base.mlx_array) ?[*]const u64 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint64(toQsArr(arr));
        }
        return base.mlx_array_data_uint64(arr);
    }
    pub fn mlx_array_data_uint8(arr: base.mlx_array) ?[*]const u8 {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_data_uint8(toQsArr(arr));
        }
        return base.mlx_array_data_uint8(arr);
    }
    pub fn mlx_array_item_bool(res: *bool, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_bool(res, toQsArr(arr));
        }
        return base.mlx_array_item_bool(res, arr);
    }
    pub fn mlx_array_item_float32(res: *f32, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_float32(res, toQsArr(arr));
        }
        return base.mlx_array_item_float32(res, arr);
    }
    pub fn mlx_array_item_int32(res: *i32, arr: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_item_int32(res, toQsArr(arr));
        }
        return base.mlx_array_item_int32(res, arr);
    }
    pub fn mlx_slice_update(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_slice_update(toQsArrPtr(res), toQsArr(src), toQsArr(update), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
        }
        return base.mlx_slice_update(res, src, update, start, start_num, stop, stop_num, strides, strides_num, s);
    }
    /// In-place slice update under Zero-MLX (no full-tensor allocation/copy); falls back to
    /// `mlx_slice_update` on Stock MLX (where lazy graph donation already does it in-place).
    pub fn qs_slice_update_donate(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                if (comptime @hasDecl(qs.mlx, "qsSliceUpdateDonate")) {
                    return qs.mlx.qsSliceUpdateDonate(toQsArrPtr(res), toQsArr(src), toQsArr(update), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
                }
            }
        }
        return mlx_slice_update(res, src, update, start, start_num, stop, stop_num, strides, strides_num, s);
    }
    /// Unconditional in-place slice update for append-only buffers whose written range `[start..stop)`
    /// is strictly disjoint from any live prefix views (e.g. `Rows.append`).
    pub fn qs_slice_update_inplace_append(dst: *base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                if (comptime @hasDecl(qs.mlx, "mlx_slice_update_inplace")) {
                    return qs.mlx.mlx_slice_update_inplace(toQsArr(dst.*), toQsArr(update), start, start_num, stop, stop_num, strides, strides_num, toQsStream(s));
                }
            }
        }
        var up = mlx_array_new();
        const rc = mlx_slice_update(&up, dst.*, update, start, start_num, stop, stop_num, strides, strides_num, s);
        if (rc != 0) {
            _ = mlx_array_free(up);
            return rc;
        }
        _ = mlx_array_free(dst.*);
        dst.* = up;
        return 0;
    }
    pub fn mlx_slice_update_dynamic(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_slice_update_dynamic(toQsArrPtr(res), toQsArr(src), toQsArr(update), toQsArr(start), axes, axes_num, toQsStream(s));
        }
        return base.mlx_slice_update_dynamic(res, src, update, start, axes, axes_num, s);
    }
    pub fn mlx_fast_rope(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: c_int, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rope(toQsArrPtr(res), toQsArr(x), dims, traditional, toQsOptFloat(base_f), scale, offset, toQsArr(freqs), toQsStream(s));
        }
        return base.mlx_fast_rope(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_fast_rope_dynamic(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: base.mlx_array, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_fast_rope_dynamic(toQsArrPtr(res), toQsArr(x), dims, traditional, toQsOptFloat(base_f), scale, toQsArr(offset), toQsArr(freqs), toQsStream(s));
        }
        return base.mlx_fast_rope_dynamic(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_abs(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_abs(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_abs(res, a, s);
    }
    pub fn mlx_addmm(res: *base.mlx_array, c_in: base.mlx_array, a: base.mlx_array, b: base.mlx_array, alpha: f32, beta: f32, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_addmm(toQsArrPtr(res), toQsArr(c_in), toQsArr(a), toQsArr(b), alpha, beta, toQsStream(s));
        }
        return base.mlx_addmm(res, c_in, a, b, alpha, beta, s);
    }
    pub fn mlx_all(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_all(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        return base.mlx_all(res, a, keepdims, s);
    }
    pub fn mlx_any_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_any_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, keepdims, toQsStream(s));
        }
        return base.mlx_any_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_arctan2(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_arctan2(res, a, b, s);
    }
    pub fn mlx_array_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, equal_nan: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_array_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), equal_nan, toQsStream(s));
        }
        return base.mlx_array_equal(res, a, b, equal_nan, s);
    }
    pub fn mlx_array_new_complex(real_val: f32, imag_val: f32) base.mlx_array {
        if (zeroMlxEnabled()) return .{ .ctx = null };
        return base.mlx_array_new_complex(real_val, imag_val);
    }
    pub fn mlx_array_new_data_managed_payload(data: *anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype, payload: ?*anyopaque, dtor: *const fn (?*anyopaque) callconv(.c) void) base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return fromQsArr(qs.mlx.mlx_array_new_data_managed_payload(data, shape, dim, toQsDtype(dtype), payload, dtor));
        }
        return base.mlx_array_new_data_managed_payload(data, shape, dim, dtype, payload, dtor);
    }
    pub fn mlx_array_tostring(str: *base.mlx_string, arr: base.mlx_array) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_array_tostring(str, arr);
    }
    pub fn mlx_bitwise_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_bitwise_and(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_bitwise_and(res, a, b, s);
    }
    pub fn mlx_bitwise_xor(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_bitwise_xor(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_bitwise_xor(res, a, b, s);
    }
    pub fn mlx_ceil(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_ceil(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_ceil(res, a, s);
    }
    pub fn mlx_clip(res: *base.mlx_array, a: base.mlx_array, a_min: base.mlx_array, a_max: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_clip(toQsArrPtr(res), toQsArr(a), toQsArr(a_min), toQsArr(a_max), toQsStream(s));
        }
        return base.mlx_clip(res, a, a_min, a_max, s);
    }
    pub fn mlx_closure_apply(res: *base.mlx_vector_array, cls: base.mlx_closure, input: base.mlx_vector_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_closure_apply(toQsVecPtr(res), toQsCls(cls), toQsVec(input));
        }
        return base.mlx_closure_apply(res, cls, input);
    }
    pub fn mlx_conv2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, groups, s);
    }
    pub fn mlx_conv3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, groups, s);
    }
    pub fn mlx_conv_general(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: [*]const c_int, stride_num: usize, padding_lo: [*]const c_int, padding_lo_num: usize, padding_hi: [*]const c_int, padding_hi_num: usize, kernel_dilation: [*]const c_int, kernel_dilation_num: usize, input_dilation: [*]const c_int, input_dilation_num: usize, groups: c_int, flip: bool, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv_general(res, input, weight, stride, stride_num, padding_lo, padding_lo_num, padding_hi, padding_hi_num, kernel_dilation, kernel_dilation_num, input_dilation, input_dilation_num, groups, flip, s);
    }
    pub fn mlx_conv_transpose1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, output_padding: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv_transpose1d(res, input, weight, stride, padding, dilation, output_padding, groups, s);
    }
    pub fn mlx_conv_transpose2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, output_padding_0: c_int, output_padding_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv_transpose2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, output_padding_0, output_padding_1, groups, s);
    }
    pub fn mlx_conv_transpose3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, output_padding_0: c_int, output_padding_1: c_int, output_padding_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_conv_transpose3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, output_padding_0, output_padding_1, output_padding_2, groups, s);
    }
    pub fn mlx_cos(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cos(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_cos(res, a, s);
    }
    pub fn mlx_cummax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cummax_axis(toQsArrPtr(res), toQsArr(a), axis, reverse, inclusive, toQsStream(s));
        }
        return base.mlx_cummax_axis(res, a, axis, reverse, inclusive, s);
    }
    pub fn mlx_cumsum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_cumsum_axis(toQsArrPtr(res), toQsArr(a), axis, reverse, inclusive, toQsOptDtype(dtype), toQsStream(s));
        }
        return base.mlx_cumsum_axis(res, a, axis, reverse, inclusive, dtype, s);
    }
    pub fn mlx_distributed_all_gather(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_distributed_all_gather(res, x, group, s);
    }
    pub fn mlx_distributed_all_sum(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_distributed_all_sum(res, x, group, s);
    }
    pub fn mlx_distributed_recv(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_distributed_recv(res, shape, shape_num, dtype, src, group, s);
    }
    pub fn mlx_distributed_recv_like(res: *base.mlx_array, x: base.mlx_array, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_distributed_recv_like(res, x, src, group, s);
    }
    pub fn mlx_distributed_send(res: *base.mlx_array, x: base.mlx_array, dst: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_distributed_send(res, x, dst, group, s);
    }
    pub fn mlx_einsum(res: *base.mlx_array, subscripts: [*:0]const u8, operands: base.mlx_vector_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_einsum(res, subscripts, operands, s);
    }
    pub fn mlx_erf(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_erf(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_erf(res, a, s);
    }
    pub fn mlx_fast_cuda_kernel_apply(outputs: *base.mlx_vector_array, cls: base.mlx_fast_cuda_kernel, inputs: base.mlx_vector_array, cfg: base.mlx_fast_cuda_kernel_config, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_fast_cuda_kernel_apply(outputs, cls, inputs, cfg, s);
    }
    pub fn mlx_fft_irfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_fft_irfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_fft_rfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_fft_rfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_floor(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_floor(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_floor(res, a, s);
    }
    pub fn mlx_from_fp8(res: *base.mlx_array, x: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_from_fp8")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_from_fp8(toQsArrPtr(res), toQsArr(x), toQsDtype(dtype), toQsStream(s));
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_from_fp8(res, x, dtype, s);
    }
    pub fn mlx_greater_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_greater_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_greater_equal(res, a, b, s);
    }
    pub fn mlx_hadamard_transform(res: *base.mlx_array, a: base.mlx_array, scale: base.mlx_optional_float, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_hadamard_transform(res, a, scale, s);
    }
    pub fn mlx_imag(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_imag(res, a, s);
    }
    pub fn mlx_isfinite(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_isfinite(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_isfinite(res, a, s);
    }
    pub fn mlx_left_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_left_shift(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_left_shift(res, a, b, s);
    }
    pub fn mlx_less_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_less_equal(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_less_equal(res, a, b, s);
    }
    pub fn mlx_log(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_log(res, a, s);
    }
    pub fn mlx_log1p(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log1p(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_log1p(res, a, s);
    }
    pub fn mlx_log2(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_log2(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_log2(res, a, s);
    }
    pub fn mlx_logaddexp(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logaddexp(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_logaddexp(res, a, b, s);
    }
    pub fn mlx_logical_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_and(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_logical_and(res, a, b, s);
    }
    pub fn mlx_logical_not(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_not(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_logical_not(res, a, s);
    }
    pub fn mlx_logical_or(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_logical_or(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_logical_or(res, a, b, s);
    }
    pub fn mlx_map_string_to_array_get(value: *base.mlx_array, map: base.mlx_map_string_to_array, key: [*:0]const u8) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_get(toQsArrPtr(value), toQsMapArr(map), key);
        }
        return base.mlx_map_string_to_array_get(value, map, key);
    }
    pub fn mlx_map_string_to_array_insert(map: base.mlx_map_string_to_array, key: [*:0]const u8, value: base.mlx_array) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_map_string_to_array_insert(toQsMapArr(map), key, toQsArr(value));
        }
        return base.mlx_map_string_to_array_insert(map, key, value);
    }
    pub fn mlx_map_string_to_array_iterator_next(key: anytype, value: *base.mlx_array, it: base.mlx_map_string_to_array_iterator) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_map_string_to_array_iterator_next(key, value, it);
    }
    pub fn mlx_max(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_max(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        return base.mlx_max(res, a, keepdims, s);
    }
    pub fn mlx_max_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_max_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        return base.mlx_max_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        return base.mlx_mean(res, a, keepdims, s);
    }
    pub fn mlx_mean_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_mean_axes(toQsArrPtr(res), toQsArr(a), axes, axes_num, keepdims, toQsStream(s));
        }
        return base.mlx_mean_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_min_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_min_axis(toQsArrPtr(res), toQsArr(a), axis, keepdims, toQsStream(s));
        }
        return base.mlx_min_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_power(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_power(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_power(res, a, b, s);
    }
    pub fn mlx_print_graph(os: anytype, namer: base.mlx_node_namer, outputs: base.mlx_vector_array) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_print_graph(os, namer, outputs);
    }
    pub fn mlx_random_bits(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, width: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_bits(toQsArrPtr(res), shape, shape_num, width, toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_bits(res, shape, shape_num, width, key, s);
    }
    pub fn mlx_random_categorical(res: *base.mlx_array, logits: base.mlx_array, axis: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_categorical(toQsArrPtr(res), toQsArr(logits), axis, toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_categorical(res, logits, axis, key, s);
    }
    pub fn mlx_random_key(res: *base.mlx_array, seed: u64) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_key(toQsArrPtr(res), seed);
        }
        return base.mlx_random_key(res, seed);
    }
    pub fn mlx_random_normal(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, loc: f32, scale: f32, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_normal(toQsArrPtr(res), shape, shape_num, toQsDtype(dtype), loc, scale, toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_normal(res, shape, shape_num, dtype, loc, scale, key, s);
    }
    pub fn mlx_random_randint(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_randint(toQsArrPtr(res), toQsArr(low), toQsArr(high), shape, shape_num, toQsDtype(dtype), toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_randint(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_random_split(res_0: *base.mlx_array, res_1: *base.mlx_array, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_split(toQsArrPtr(res_0), toQsArrPtr(res_1), toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_split(res_0, res_1, key, s);
    }
    pub fn mlx_random_uniform(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_random_uniform(toQsArrPtr(res), toQsArr(low), toQsArr(high), shape, shape_num, toQsDtype(dtype), toQsArr(key), toQsStream(s));
        }
        return base.mlx_random_uniform(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_real(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_real(res, a, s);
    }
    pub fn mlx_remainder(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_remainder(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_remainder(res, a, b, s);
    }
    pub fn mlx_repeat_axis(res: *base.mlx_array, arr: base.mlx_array, repeats: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_repeat_axis(toQsArrPtr(res), toQsArr(arr), repeats, axis, toQsStream(s));
        }
        return base.mlx_repeat_axis(res, arr, repeats, axis, s);
    }
    pub fn mlx_right_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_right_shift(toQsArrPtr(res), toQsArr(a), toQsArr(b), toQsStream(s));
        }
        return base.mlx_right_shift(res, a, b, s);
    }
    pub fn mlx_round(res: *base.mlx_array, a: base.mlx_array, decimals: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_round(toQsArrPtr(res), toQsArr(a), decimals, toQsStream(s));
        }
        return base.mlx_round(res, a, decimals, s);
    }
    pub fn mlx_save_safetensors(file: [*:0]const u8, param: base.mlx_map_string_to_array, metadata: base.mlx_map_string_to_string) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_save_safetensors")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_save_safetensors(file, toQsMapArr(param), toQsMapStr(metadata));
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_save_safetensors(file, param, metadata);
    }
    pub fn mlx_sign(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sign(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_sign(res, a, s);
    }
    pub fn mlx_sin(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sin(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_sin(res, a, s);
    }
    pub fn mlx_square(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_square(toQsArrPtr(res), toQsArr(a), toQsStream(s));
        }
        return base.mlx_square(res, a, s);
    }
    pub fn mlx_std(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_std(res, a, keepdims, ddof, s);
    }
    pub fn mlx_std_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_std_axes(res, a, axes, axes_num, keepdims, ddof, s);
    }
    pub fn mlx_sum(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_sum(toQsArrPtr(res), toQsArr(a), keepdims, toQsStream(s));
        }
        return base.mlx_sum(res, a, keepdims, s);
    }
    pub fn mlx_take(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_take(toQsArrPtr(res), toQsArr(a), toQsArr(indices), toQsStream(s));
        }
        return base.mlx_take(res, a, indices, s);
    }
    pub fn mlx_to_fp8(res: *base.mlx_array, x: base.mlx_array, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "mlx_to_fp8")) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_to_fp8(toQsArrPtr(res), toQsArr(x), toQsStream(s));
        }
        if (zeroMlxEnabled()) return -1;
        return base.mlx_to_fp8(res, x, s);
    }
    pub fn mlx_topk(res: *base.mlx_array, a: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return qs.mlx.mlx_topk(toQsArrPtr(res), toQsArr(a), k, toQsStream(s));
        }
        return base.mlx_topk(res, a, k, s);
    }
    pub fn mlx_tril(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_tril(res, x, k, s);
    }
    pub fn mlx_triu(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_triu(res, x, k, s);
    }
    pub fn mlx_var_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        return base.mlx_var_axis(res, a, axis, keepdims, ddof, s);
    }
    fn appendFields(vec: base.mlx_vector_array, value: anytype) void {
        const T = @TypeOf(value);
        if (T == base.mlx_array) {
            if (value.ctx != null) _ = mlx_vector_array_append_value(vec, value);
            return;
        }
        switch (@typeInfo(T)) {
            .@"struct" => |st| inline for (st.field_names) |name| appendFields(vec, @field(value, name)),
            .optional => if (value) |v| appendFields(vec, v),
            .array => for (value) |v| appendFields(vec, v),
            .pointer => |p| if (p.size == .slice) for (value) |v| appendFields(vec, v),
            else => {},
        }
    }

    pub fn evalFields(value: anytype) !void {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const vec = mlx_vector_array_new();
                defer _ = mlx_vector_array_free(vec);
                appendFields(vec, value);
                try check(mlx_eval(vec));
                return;
            }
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
        return base.stackEvaluated(parts, s);
    }
    pub fn toGpuPool(arr: base.mlx_array) !base.mlx_array {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) return arr;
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
    pub fn mlx_load_safetensors(res_0: *base.mlx_map_string_to_array, res_1: *base.mlx_map_string_to_string, file: [*:0]const u8, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        const load_fn = base.mlx_load_safetensors;
        return load_fn(res_0, res_1, file, s);
    }

    pub fn mlx_load_safetensors_reader(res_0: *base.mlx_map_string_to_array, res_1: *base.mlx_map_string_to_string, in_stream: base.mlx_io_reader, s: base.mlx_stream) c_int {
        if (zeroMlxEnabled()) return -1;
        const load_fn = base.mlx_load_safetensors_reader;
        return load_fn(res_0, res_1, in_stream, s);
    }

    const WIRED_SLACK_BYTES: usize = 64 << 20;

    fn setWiredLimitNative(limit: usize) usize {
        var prev: usize = 0;
        _ = mlx_set_wired_limit(&prev, limit);
        return prev;
    }

    fn activeMemoryNative() usize {
        if (raw.system.memoryOverrides().mlx) |m| return @intCast(m.active);
        var active: usize = 0;
        _ = mlx_get_active_memory(&active);
        return active;
    }

    fn wiredLimitCapNative(active: usize) ?usize {
        const max_rec = maxRecommendedWorkingSet();
        if (max_rec == 0) return null;
        const device_ws = raw.system.workingSetFor(raw.system.memoryOverrides().static_ceiling, max_rec);
        const prev_wired: u64 = if (comptime has_quicksilver)
            (if (qs.mlx.getContext()) |ctx| ctx.wiredLimitBytes() else |_| 0)
        else
            0;
        return base.wiredCap(device_ws, @as(u64, active), prev_wired, raw.system.tryGetLoadRoomBytes());
    }

    pub fn wiredResidency() ?base.WiredResidency {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const ctx = qs.mlx.getContext() catch return null;
                const wired: usize = @intCast(ctx.residentBytes());
                const tracked: usize = if (@hasDecl(@TypeOf(ctx.*), "trackedBytes"))
                    @intCast(ctx.trackedBytes())
                else
                    wired;
                const limit: usize = @intCast(ctx.wiredLimitBytes());
                return .{
                    .tracked = tracked,
                    .wired = wired,
                    .limit = limit,
                    .refresh_ms = null,
                };
            }
        }
        return base.wiredResidency();
    }

    pub fn applyWiredPolicy() base.WiredPolicyResult {
        if (comptime has_quicksilver) {
            if (zeroMlxEnabled()) {
                const env_val: ?[]const u8 = if (std.c.getenv("MLX_SERVE_WIRED")) |p| std.mem.span(p) else null;
                // Unconditional residency under Zero-MLX: never allow MLX_SERVE_WIRED=off to tear down
                // weight residency; clamp .off to .max so weights always stay wired before Model ready.
                const raw_mode = base.WiredMode.fromEnv(env_val);
                const mode: base.WiredMode = if (raw_mode == .off) .max else raw_mode;
                var r: base.WiredPolicyResult = blk: {
                    if (noGpuBackend()) break :blk .{ .mode = mode, .target = null };
                    switch (mode) {
                        .off => unreachable,
                        .max => {
                            const active = activeMemoryNative();
                            const target = wiredLimitCapNative(active) orelse break :blk .{ .mode = mode, .target = null };
                            _ = setWiredLimitNative(target);
                            break :blk .{ .mode = mode, .target = target };
                        },
                        .fit => {
                            _ = mlx_clear_cache();
                            const active = activeMemoryNative();
                            const cap = wiredLimitCapNative(active) orelse break :blk .{ .mode = mode, .target = null };
                            const target = base.wiredFitTarget(active, WIRED_SLACK_BYTES, cap) orelse
                                break :blk .{ .mode = mode, .target = null };
                            // Resize directly (no destructive zero-evict pass); qs_queue_set_wired_limit
                            // promotes any QS_NO_SET entries and commits all dirty residency sets.
                            _ = setWiredLimitNative(target);
                            break :blk .{ .mode = mode, .target = target };
                        },
                    }
                };
                qs.mlx.commitResidency();
                if (r.target != null) r.residency = wiredResidency();
                _ = base.logWired(r);
                return r;
            }
        }
        return base.applyWiredPolicy();
    }

    // Passthrough re-exports of `raw.mlx` (types, constants, and pure non-MLX helpers).
    pub const DtypeStep = base.DtypeStep;
    pub const MLX_FFT_NORM_BACKWARD = base.MLX_FFT_NORM_BACKWARD;
    pub const WiredLine = base.WiredLine;
    pub const WiredMode = base.WiredMode;
    pub const WiredPolicyResult = base.WiredPolicyResult;
    pub const WiredResidency = base.WiredResidency;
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
    pub const mlx_map_string_to_array = base.mlx_map_string_to_array;
    pub const mlx_map_string_to_array_iterator = base.mlx_map_string_to_array_iterator;
    pub const mlx_map_string_to_string = base.mlx_map_string_to_string;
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
    pub fn takeErrorIf(needle: []const u8) bool {
        if (comptime has_quicksilver and @hasDecl(qs.mlx, "takeErrorIf")) {
            if (zeroMlxEnabled()) return qs.mlx.takeErrorIf(needle);
        }
        if (zeroMlxEnabled()) return false;
        return base.takeErrorIf(needle);
    }
    pub const weightLoadOnGpu = base.weightLoadOnGpu;
    pub const wiredCap = base.wiredCap;
    pub const wiredFitTarget = base.wiredFitTarget;
    pub const wired_limit_shared = base.wired_limit_shared;
    pub const wired_line_shared = base.wired_line_shared;
};
