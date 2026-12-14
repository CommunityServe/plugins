//! Single-seam Metal kernel launch cache (`Host.kernel` + `HostGpu.launch` / `mlxlc`) shared by
//! `qwen4_hint8` and `turbonax` via `sdk_mlx_wrap.zig`.
//!
//! When `serve.zig:load()` binds the server's `Host` table and `MLX_SERVE_QWEN4_MLXLCA=1` is set
//! (opt-in default OFF until live A/B verified), all `mlx_fast_metal_kernel_{new,free,apply}` calls
//! from both `qwen4_hint8` and `turbonax` route through `Host.kernel` + `HostGpu.launch`
//! (`mlxlc_apply`), avoiding per-launch Metal source regeneration and `std::hash` churn with
//! 0-ULP bit-for-bit identical execution.
//!
//! When unbound (default OFF, standalone `gpu-test`, `mlx-free-test`, non-macOS, or older host ABI
//! without `Host.kernel`/`HostGpu.launch`), all calls transparently fall back to stock
//! `mlx_serve.mlx`.

const std = @import("std");
const builtin = @import("builtin");
const raw_kit = @import("mlx_serve_raw");
const raw_mlx = raw_kit.mlx;
const mlx_c = @import("mlx_c");

const max_names = 64;

pub const has_host_launch = @hasDecl(raw_kit, "abi") and
    @hasDecl(raw_kit.abi, "host") and
    @hasDecl(raw_kit.abi, "common") and
    @hasDecl(raw_kit.abi.host, "Host") and
    @hasDecl(raw_kit.abi.host, "HostGpu") and
    @hasDecl(raw_kit.abi.host, "KernelDesc") and
    @hasField(raw_kit.abi.host.Host, "kernel") and
    @hasField(raw_kit.abi.host.Host, "gpu") and
    @hasField(raw_kit.abi.host.HostGpu, "launch");

const HostPtr = if (has_host_launch) *const raw_kit.abi.host.Host else *const anyopaque;

/// Process-lifetime host table pointer bound on model load; atomic release/acquire so concurrent
/// inference or reload threads never observe a torn pointer. Never cleared on `unload()` because
/// the server's `Host` table and its cached kernels outlive individual model instances (preventing
/// double-free in `mlx_fast_metal_kernel_free` or races with another loaded model instance).
var g_host: std.atomic.Value(?HostPtr) = .init(null);
var g_kernel_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_host_kernels: std.AutoHashMapUnmanaged(usize, raw_mlx.mlx_fast_metal_kernel) = .empty;
var g_host_kernels_overflow: std.atomic.Value(bool) = .init(false);
var g_logged_engaged: std.atomic.Value(bool) = .init(false);
threadlocal var g_pg_capture_depth: u32 = 0;

/// Temporarily bypass host `mlxlc` on the current thread ONLY during `precompile_graph()`
/// capture so CustomKernel dispatches record through libmlx's CommandEncoder hooks while
/// keeping full `mlxlc` speed for prefill, commit, and eager tail-drain rounds.
pub fn enterPgCapture() void {
    g_pg_capture_depth += 1;
}

pub fn exitPgCapture() void {
    if (g_pg_capture_depth > 0) g_pg_capture_depth -= 1;
}

fn anyPgEnvEnabled() bool {
    const pg_solo = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH")) |p| parseEnabledValue(std.mem.span(p)) else false;
    const pg_batch = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_BATCH")) |p| parseEnabledValue(std.mem.span(p)) else false;
    const pg_df2 = if (std.c.getenv("MLX_SERVE_QWEN4_PRECOMPILED_GRAPH_DFLASH2")) |p| parseEnabledValue(std.mem.span(p)) else false;
    return pg_solo or pg_batch or pg_df2;
}

/// Clears any host-latched MLX error after a recoverable opt-in failure (such as a PrecompiledGraph
/// capture fallback to eager) so the server scheduler does not abort the request.
pub fn dropHostLatchedError() void {
    if (comptime has_host_launch and @hasField(raw_kit.abi.host.Host, "latch_drop_unless")) {
        if (g_host.load(.acquire)) |h| {
            h.latch_drop_unless(h.ctx, false);
        }
    }
}

/// Parse `MLX_SERVE_QWEN4_MLXLCA`: default OFF unless explicitly `"1"` or `"true"`.
pub fn parseEnabledValue(raw_val: ?[]const u8) bool {
    const val = raw_val orelse return false;
    const sp = std.mem.trim(u8, val, " \t\r\n");
    return std.mem.eql(u8, sp, "1") or std.ascii.eqlIgnoreCase(sp, "true");
}

pub fn enabled() bool {
    const raw_env = std.c.getenv("MLX_SERVE_QWEN4_MLXLCA");
    const raw_slice = if (raw_env) |p| std.mem.span(p) else null;
    if (raw_slice) |s| {
        const sp = std.mem.trim(u8, s, " \t\r\n");
        if (std.mem.eql(u8, sp, "2")) return true;
    }
    return parseEnabledValue(raw_slice);
}

pub fn isBound() bool {
    return g_host.load(.acquire) != null;
}

/// Validate that `raw_host` is a non-null `Host` table whose `size` and `version` match the kit
/// ABI and cover `kernel` + `gpu`, and whose `HostGpu` `size` and `version` cover `launch`.
pub fn validateHost(raw_host: ?*const anyopaque) ?HostPtr {
    if (!has_host_launch) return null;
    const raw_ptr = raw_host orelse return null;
    const abi_host = raw_kit.abi.host;
    const h: *const abi_host.Host = @ptrCast(@alignCast(raw_ptr));
    const need_host = @offsetOf(abi_host.Host, "gpu") + @sizeOf(@FieldType(abi_host.Host, "gpu"));
    if (h.size < need_host) return null;
    if (@hasDecl(abi_host, "version") and @hasField(abi_host.Host, "version")) {
        if (h.version != abi_host.version) return null;
    }
    const g = h.gpu;
    const need_gpu = @offsetOf(abi_host.HostGpu, "launch") + @sizeOf(@FieldType(abi_host.HostGpu, "launch"));
    if (g.size < need_gpu) return null;
    if (@hasDecl(abi_host, "gpu_version") and @hasField(abi_host.HostGpu, "version")) {
        if (g.version != abi_host.gpu_version) return null;
    }
    return h;
}

/// Bind the server's `Host` table from `LoadCtx.host`. Returns true if `mlxlc` is engaged.
/// Safe to call repeatedly across multiple model loads; no-op when null, disabled, non-macOS,
/// or on an incompatible host ABI lacking `Host.kernel` + `HostGpu.launch`.
pub fn bindHost(raw_host: ?*const anyopaque) bool {
    if (!has_host_launch or builtin.os.tag != .macos) return false;
    if (raw_host == null) return false;
    if (!enabled()) return false;
    const h = validateHost(raw_host) orelse return false;
    g_host.store(h, .release);
    if (!g_logged_engaged.swap(true, .acq_rel)) {
        raw_kit.log.info("[qwen4_hint8] engaged mlxlc Host.kernel launch cache\n", .{});
    }
    return true;
}

pub fn kernelDigest(
    source: []const u8,
    header: []const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    inputs: []const raw_kit.abi.common.Str,
    outputs: []const raw_kit.abi.common.Str,
) u64 {
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(header);
    hasher.update(&.{0});
    hasher.update(source);
    hasher.update(&.{ @intFromBool(ensure_row_contiguous), @intFromBool(atomic_outputs) });
    for (inputs) |item| {
        hasher.update(&.{0});
        hasher.update(item.slice());
    }
    hasher.update(&.{1});
    for (outputs) |item| {
        hasher.update(&.{0});
        hasher.update(item.slice());
    }
    return hasher.final();
}

fn extractNames(
    v: raw_mlx.mlx_vector_string,
    out: *[max_names]raw_kit.abi.common.Str,
) ?[]const raw_kit.abi.common.Str {
    if (v.ctx == null) return out[0..0];
    const cv: mlx_c.mlx_vector_string = .{ .ctx = v.ctx };
    const count = mlx_c.mlx_vector_string_size(cv);
    if (count > out.len) return null;
    for (out[0..count], 0..) |*slot, idx| {
        var ptr: [*c]u8 = null;
        if (mlx_c.mlx_vector_string_get(&ptr, cv, idx) != 0 or ptr == null) return null;
        slot.* = .of(std.mem.span(ptr));
    }
    return out[0..count];
}

/// Drop-in replacement for `mlx_serve.mlx.mlx_fast_metal_kernel_new` routing through
/// `Host.kernel` (`mlxlc_kernel_new`) when bound, with transparent fallback to stock `raw_mlx`.
pub fn mlx_fast_metal_kernel_new(
    name: [*:0]const u8,
    input_names: raw_mlx.mlx_vector_string,
    output_names: raw_mlx.mlx_vector_string,
    source: [*:0]const u8,
    header: [*:0]const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) raw_mlx.mlx_fast_metal_kernel {
    if (has_host_launch and g_pg_capture_depth == 0) {
        if (g_host.load(.acquire)) |h| {
            var in_buf: [max_names]raw_kit.abi.common.Str = undefined;
            var out_buf: [max_names]raw_kit.abi.common.Str = undefined;
            if (extractNames(input_names, &in_buf)) |ins| {
                if (extractNames(output_names, &out_buf)) |outs| {
                    const nm = std.mem.span(name);
                    const src = std.mem.span(source);
                    const hdr = std.mem.span(header);
                    const desc: raw_kit.abi.host.KernelDesc = .{
                        .ensure_row_contiguous = ensure_row_contiguous,
                        .atomic_outputs = atomic_outputs,
                        .digest = kernelDigest(src, hdr, ensure_row_contiguous, atomic_outputs, ins, outs),
                        .name = .of(nm),
                        .source = .of(src),
                        .header = .of(hdr),
                        .inputs = .of(ins),
                        .outputs = .of(outs),
                    };
                    const need_pair = anyPgEnvEnabled();
                    _ = std.c.pthread_mutex_lock(&g_kernel_mu);
                    const k_ctx = h.kernel(h.ctx, &desc);
                    if (k_ctx) |ptr| {
                        if (g_host_kernels.getOrPut(std.heap.c_allocator, @intFromPtr(ptr))) |gop| {
                            if (!gop.found_existing) {
                                gop.value_ptr.* = if (need_pair)
                                    raw_mlx.mlx_fast_metal_kernel_new(
                                        name,
                                        input_names,
                                        output_names,
                                        source,
                                        header,
                                        ensure_row_contiguous,
                                        atomic_outputs,
                                    )
                                else
                                    .{ .ctx = null };
                            }
                        } else |_| {
                            g_host_kernels_overflow.store(true, .release);
                        }
                    }
                    _ = std.c.pthread_mutex_unlock(&g_kernel_mu);
                    if (k_ctx != null) return .{ .ctx = k_ctx };
                }
            }
        }
    }
    return raw_mlx.mlx_fast_metal_kernel_new(
        name,
        input_names,
        output_names,
        source,
        header,
        ensure_row_contiguous,
        atomic_outputs,
    );
}

/// Drop-in replacement for `mlx_serve.mlx.mlx_fast_metal_kernel_free`: handles owned by the
/// server's `Host.kernel` cache are kept for the process; any kernel created via stock `raw_mlx`
/// (including unbound or fallback kernels) is freed normally.
pub fn mlx_fast_metal_kernel_free(cls: raw_mlx.mlx_fast_metal_kernel) c_int {
    const ptr = cls.ctx orelse return 0;
    if (has_host_launch) {
        if (g_host_kernels_overflow.load(.acquire)) return 0;
        _ = std.c.pthread_mutex_lock(&g_kernel_mu);
        const host_owned = g_host_kernels.contains(@intFromPtr(ptr));
        _ = std.c.pthread_mutex_unlock(&g_kernel_mu);
        if (host_owned) return 0;
    }
    return raw_mlx.mlx_fast_metal_kernel_free(cls);
}

/// Drop-in replacement for `mlx_serve.mlx.mlx_fast_metal_kernel_apply` routing through
/// `HostGpu.launch` (`mlxlc_apply`) when bound. Every config field (`output_shapes`,
/// `output_dtypes`, `grid`, `thread_group`, `template_args`, `init_value`, `verbose`) is passed
/// through intact inside `config.ctx` to `mlxlc_apply`.
pub fn mlx_fast_metal_kernel_apply(
    outputs: *raw_mlx.mlx_vector_array,
    cls: raw_mlx.mlx_fast_metal_kernel,
    inputs: raw_mlx.mlx_vector_array,
    config: raw_mlx.mlx_fast_metal_kernel_config,
    s: raw_mlx.mlx_stream,
) c_int {
    if (has_host_launch and cls.ctx != null) {
        if (g_pg_capture_depth > 0) {
            _ = std.c.pthread_mutex_lock(&g_kernel_mu);
            const paired_opt = g_host_kernels.get(@intFromPtr(cls.ctx.?));
            _ = std.c.pthread_mutex_unlock(&g_kernel_mu);
            if (paired_opt) |paired| {
                if (paired.ctx != null) {
                    return raw_mlx.mlx_fast_metal_kernel_apply(outputs, paired, inputs, config, s);
                }
            }
            // If cls was created directly via raw_mlx during capture (not in g_host_kernels), apply directly.
            if (paired_opt == null) {
                return raw_mlx.mlx_fast_metal_kernel_apply(outputs, cls, inputs, config, s);
            }
        }
        if (g_host.load(.acquire)) |h| {
            const g = h.gpu;
            var out_vec: raw_kit.abi.host.VectorArray = .{ .ctx = outputs.ctx };
            const verdict = g.launch(
                g.ctx,
                &out_vec,
                cls.ctx,
                .{ .ctx = inputs.ctx },
                .{ .ctx = config.ctx },
                .{ .ctx = s.ctx },
            );
            outputs.* = .{ .ctx = out_vec.ctx };
            if (verdict.isOk()) return 0;
            if (verdict.code != .unsupported) return -1;
        }
    }
    return raw_mlx.mlx_fast_metal_kernel_apply(outputs, cls, inputs, config, s);
}
