//! The C symbols a kit's expert streamer calls by name on mlx-serve before #1481 (82f8b266: its event gate, its slot
//! buffers' allocation and alias, its read pool's Metal completion), which mlx-serve serves from C++ shims over MLX's
//! private headers (sdk/weights/streamed/csrc: mlx_event_shim.cpp, mlx_alloc_shim.cpp, q3_event_shim.mm), as this
//! plugin's own, each over the host table the plugin keeps at its load (`sdk.host`), which serves them from those same
//! shims; with none kept, every call refuses. plugin.zig compiles this file only on such a kit: from #1481 on, the
//! kit's streamer reaches the table itself, and the kit's build fails a dylib that defines or imports these names.

const std = @import("std");
const kit = @import("mlx_serve");
const host = kit.abi.host;
const common = kit.abi.common;
const mlx = kit.mlx;

var last_error: [256:0]u8 = @splat(0);

const gpu = @import("mlx_stream").sdk.host.gpu;

fn fail(comptime op: []const u8, v: common.Verdict) c_int {
    const text = std.fmt.bufPrint(last_error[0 .. last_error.len - 1], op ++ ": {s}", .{v.why.slice()}) catch op;
    last_error[text.len] = 0;
    return -1;
}

fn noTable(comptime op: []const u8) c_int {
    const text = op ++ ": the server handed this load no host table";
    @memcpy(last_error[0..text.len], text);
    last_error[text.len] = 0;
    return -1;
}

fn arrays(xs: [*]const mlx.mlx_array) [*]const common.Array {
    return @ptrCast(xs);
}

// ── mlx_event_shim.cpp ──

/// The event shim's ABI version: the one these shims implement, which must be the streamer's
/// (the kit's `streamed.expert.event` `abi_version`).
const event_abi = 2026092801;
comptime {
    if (kit.streamed.expert.event.abi_version != event_abi) @compileError("the expert streamer's event ABI changed: re-check src/host_shims.zig against mlx-serve's mlx_event_shim.cpp");
}

export fn dsv41ev_abi() i32 {
    return event_abi;
}

export fn dsv41ev_create_metal(start: u64, object: *u64) i32 {
    const g = gpu() orelse return noTable("event_metal");
    var ev: host.Event = .{};
    const v = g.event_metal(g.ctx, start, &ev);
    if (!v.isOk()) return fail("event_metal", v);
    object.* = ev.object;
    return ev.id;
}

export fn dsv41ev_create_host(word: *i64, timeout_ns: i64) i32 {
    const g = gpu() orelse return noTable("event_host");
    var ev: host.Event = .{};
    const v = g.event_host(g.ctx, word, timeout_ns, &ev);
    if (!v.isOk()) return fail("event_host", v);
    return ev.id;
}

export fn dsv41ev_wait(xs: [*]const mlx.mlx_array, n: usize, event: i32, value: u64, deps: ?[*]const mlx.mlx_array, n_deps: usize, track_inputs: bool, s: mlx.mlx_stream, outs: [*]mlx.mlx_array) c_int {
    const g = gpu() orelse return noTable("wait");
    const d: ?[*]const common.Array = if (deps) |p| arrays(p) else null;
    const v = g.wait(g.ctx, arrays(xs), n, event, value, d, n_deps, track_inputs, .{ .ctx = s.ctx }, @ptrCast(outs));
    return if (v.isOk()) 0 else fail("wait", v);
}

export fn dsv41ev_signal(xs: [*]const mlx.mlx_array, n: usize, event: i32, value: u64, s: mlx.mlx_stream, outs: [*]mlx.mlx_array) c_int {
    const g = gpu() orelse return noTable("signal");
    const v = g.signal(g.ctx, arrays(xs), n, event, value, .{ .ctx = s.ctx }, @ptrCast(outs));
    return if (v.isOk()) 0 else fail("signal", v);
}

export fn dsv41ev_value(event: i32) u64 {
    const g = gpu() orelse return 0;
    return g.event_value(g.ctx, event);
}

export fn dsv41ev_stats(out: *[8]i64) void {
    const g = gpu() orelse {
        out.* = @splat(0);
        return;
    };
    var st: host.EventStats = .{};
    g.event_stats(g.ctx, &st);
    out.* = .{ st.gpu_waits, st.gpu_signals, st.host_ready, st.host_blocked, st.host_timeouts, st.host_wait_ns, st.cpu_passthrough, st.events };
}

export fn dsv41ev_last_error() [*:0]const u8 {
    return &last_error;
}

// ── mlx_alloc_shim.cpp ──

export fn dsv41_alloc_uninit(out: *mlx.mlx_array, shape: [*]const c_int, ndim: usize, dtype: mlx.mlx_dtype) c_int {
    const g = gpu() orelse return noTable("alloc_uninit");
    const v = g.alloc_uninit(g.ctx, @ptrCast(shape), ndim, @intFromEnum(dtype), @ptrCast(out));
    return if (v.isOk()) 0 else fail("alloc_uninit", v);
}

/// The bank pool (the stream's `BankPool`): `out` an evaluated array of `dtype` over `base`'s bytes from `offset`, its
/// own buffer (the host's `HostGpu.alias`).
export fn dsv41_alloc_alias(out: *mlx.mlx_array, base: mlx.mlx_array, offset: u64, shape: [*]const c_int, ndim: usize, dtype: mlx.mlx_dtype) c_int {
    const g = gpu() orelse return noTable("alloc_alias");
    const v = g.alias(g.ctx, .{ .ctx = base.ctx }, offset, @ptrCast(shape), ndim, @intFromEnum(dtype), @ptrCast(out));
    return if (v.isOk()) 0 else fail("alloc_alias", v);
}

// ── q3_event_shim.mm ──

/// The read pool's completion (q3_lookahead4_exl3.c), from its worker threads: the host's `event_set` hands the value to
/// the MTLSharedEvent, as the shim's `setSignaledValue:` does.
export fn q3ld_mtl_signal(event: ?*anyopaque, value: u64) void {
    const g = gpu() orelse return;
    g.event_set(g.ctx, .{ .kind = .metal, .object = @intFromPtr(event) }, value);
}
