//! `Config.router_nax`: each MoE layer keeps its router fp16 as stored, transposed once at load to `[hidden, E]` (the
//! layout of the f32 copy the switch off holds; `loadWeight`), with no f32 copy, and the router's f32 logits read it in
//! the kernel MLX runs for the f32 matmul on that shape, with only the weight load changed (each fp16 widened in
//! registers to the f32 the copy holds), so the logits are the switch-off path's bit for bit:
//! - one row (decode): MLX's own f32 gemv on an f32 view of the weight made in the call (`astype`): MLX's kernel on the
//!   copy's values, no f32 copy held, no kernel of ours;
//! - 2 ..= 6 rows (verify) where MLX takes its split-K NAX GEMM (TF32 on, the shape's case 3 of
//!   mlx/backend/metal/matmul.cpp `steel_matmul_axpby`): `kernels/nax_splitk.metal`, MLX's `gemm_splitk_nax` at MLX's
//!   tiles and partitions (`splitkPlan`), the B tiles of a lean threadgroup loaded `prefetch` steps ahead, then MLX's
//!   `gemm_splitk_accum` (two launches, as MLX's);
//! - anything else (TF32 off, more rows, a shape MLX sends elsewhere, off a GPU stream): MLX's own matmul on an f32
//!   view of the weight (`astype`, the values of the copy in its layout), bit for bit.
//! `route` and `routeKit` take the logits unchanged (`model.routerLogits`). A layer whose stored router is not fp16, or
//! whose copy does not start 16-byte aligned, keeps the f32 copy (one load line counts them).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const device = kit.mlx_device;
const lane_qmm = kit.blocks.qmm.lane_qmm;
const kvb_mix = @import("kvb_mix.zig");
const kernelSource = @import("kernels.zig").source;

const Array = ops.Array;
const Graph = ops.Graph;
const gpa = std.heap.c_allocator;

/// The most rows the split-K kernel takes: the verify's.
pub const max_rows: c_int = 6;

/// The planted faults for the red checks (tests only): the partition boundary one 32-wide K step late; each
/// partition's first 32-wide K step skipped; the lean loop's B tile used one step late; the partitions summed last to
/// first (two partitions: the same sums, IEEE addition commutes); the load seeing every copy as not 16-byte aligned
/// (`loadWeight`'s fallback).
pub const Fault = enum(c_int) { none = 0, split = 1, skip = 2, late = 3, accum_order = 4, misaligned = 5 };
pub var fault: Fault = .none;

/// K steps the lean loop loads ahead (`kvb_lean_loop`'s PF): the fastest depth of 0, 2, 3 and 4 at Hy4's router, rows
/// 2 to 6, on an Apple M5 Max.
pub const prefetch: c_int = 2;

/// Launches since the process started (the tests count them): the split-K GEMM, its sum; and the calls that took MLX's
/// matmul on the f32 view.
pub var gemm_runs: u64 = 0;
pub var accum_runs: u64 = 0;
pub var mlx_runs: u64 = 0;

pub const Route = enum { splitk, mlx };

/// MLX's f32 `matmul` of `[m, k]` by a row-contiguous `[k, n]` (no batch) for this process (`tf32`: MLX's `use_nax`
/// for f32): `m` = 1 its gemv (on the f32 view), `m` 2 ..= `max_rows` its NAX split-K (case 3; case 1 needs NAX off,
/// case 2 a non-f32 output, the wide gemv a transposed b). MLX-free.
pub fn route(m: c_int, n: c_int, k: c_int, tf32: bool) Route {
    if (m < 2 or m > max_rows or !tf32) return .mlx;
    const mx = @max(m, n);
    return if (k >= 3 * mx or (mx <= 1024 and k > 2 * mx)) .splitk else .mlx;
}

/// MLX's split-K NAX launch for an `[m, n]` output over `k` on a device whose architecture ends in `dc`
/// (matmul.cpp `steel_gemm_splitk_axpby_nax`): tiles, swizzle, partition size and count. MLX-free.
pub const Plan = struct { bm: c_int, bn: c_int, bk: c_int, wm: c_int, wn: c_int, swizzle_log: c_int, part: c_int, parts: c_int };

pub fn splitkPlan(dc: u8, m: c_int, n: c_int, k: c_int) Plan {
    var p: Plan = .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swizzle_log = 0, .part = 4096, .parts = 0 };
    if (dc == 'd') {
        if (m <= 2048 and n <= 2048) {
            p = .{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .swizzle_log = 0, .part = 2048, .parts = 0 };
        } else if (n > m) {
            p.bm = 128;
            p.bn = 64;
            p.wm = 4;
            p.wn = 2;
        } else {
            p.bm = 64;
            p.bn = 128;
            p.wm = 2;
            p.wn = 4;
        }
    }
    if (@divTrunc(m + n, 2) < 512 or k <= 4096) {
        p.bm = 64;
        p.bn = 64;
        p.bk = 256;
        p.wm = 2;
        p.wn = 2;
    }
    if (k <= 1024) {
        p.part = @divTrunc(k, 2);
    } else if (k <= 2048) {
        p.part = 1024;
    } else if (k <= 4096) {
        p.part = 2048;
    }
    p.parts = @divTrunc(k + p.part - 1, p.part);
    const tm = @divTrunc(m + p.bm - 1, p.bm);
    p.swizzle_log = if (tm <= 3) 0 else 1;
    if (dc == 'd') p.swizzle_log = if (m > n) 0 else 1;
    return p;
}

/// Whether `w`'s data starts 16-byte aligned (the lean loop's 64-bit fp16 loads take it so). `w` must be evaluated; an
/// array without data counts as not aligned.
pub fn aligned16(w: Array) bool {
    const p = mlx.mlx_array_data_float16(w) orelse return false;
    return @intFromPtr(p) % 16 == 0 and fault != .misaligned;
}

/// One MoE layer's router under the switch: the stored `[E, hidden]` `stored` transposed to an fp16 `[hidden, E]` of
/// its own in `g` (evaluated), or null where the switch keeps the f32 copy (the stored router not a 2-D fp16, or
/// the copy not 16-byte aligned; the arrays made here are freed).
pub fn loadWeight(g: *Graph, stored: Array) !?Array {
    if (ops.dtype(stored) != .float16 or ops.shape(stored).len != 2) return null;
    const t = try g.transpose(stored, &.{ 1, 0 });
    const w = try g.contiguous(t);
    try ops.eval(w);
    g.drop(t);
    if (aligned16(w)) return w;
    g.drop(w);
    return null;
}

/// The router's f32 logits `[T, E]` of `flat` `[T, hidden]` f32 over `w` fp16 `[hidden, E]` (`loadWeight`'s): the
/// switch-off path's `matmul(flat, f32 copy)` bit for bit (the module's doc).
pub fn logits(g: *Graph, flat: Array, w: Array) !Array {
    const xs = ops.shape(flat);
    const ws = ops.shape(w);
    const ok = mlx.streamIsGpu(g.s) and xs.len == 2 and ws.len == 2 and xs[1] == ws[0] and ops.dtype(flat) == .float32 and ops.dtype(w) == .float16;
    const r: Route = if (ok) route(xs[0], ws[1], xs[1], device.tf32Matmul()) else .mlx;
    switch (r) {
        .splitk => return splitk(g, flat, w, xs[0], xs[1], ws[1]),
        .mlx => {
            mlx_runs += 1;
            return g.matmul(flat, try g.astype(w, .float32));
        },
    }
}

const KVB_NAX_SOURCE = kernelSource("kvb_nax.metal");
const SPLITK_SOURCE = kernelSource("nax_splitk.metal");
const gemm_body = "kvb_nax_splitk<M, K, N, BM, BN, BK, WM, WN, SW, KP, PF, FAULT>(x, w, out, simdgroup_index_in_threadgroup, threadgroup_position_in_grid);\n";
const accum_body = "kvb_splitk_accum<M, N, NP, FAULT>(parts, out, thread_position_in_grid);\n";

var gemm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var accum_kernel: ?mlx.mlx_fast_metal_kernel = null;
var header: ?[:0]const u8 = null;
var said = false;

/// MLX's steel NAX headers, then kvb_nax.metal's loop and loads, then nax_splitk.metal.
fn splitkHeader() ![:0]const u8 {
    if (header) |h| return h;
    const h = try std.mem.concatWithSentinel(gpa, u8, &[_][]const u8{ try lane_qmm.prefillHeader(), KVB_NAX_SOURCE, SPLITK_SOURCE }, 0);
    header = h;
    return h;
}

fn kernelFor(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, src: [*:0]const u8, hdr: [*:0]const u8, row_contiguous: bool) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const outs = [_][*:0]const u8{"out"};
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, hdr, row_contiguous, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = k;
    return k;
}

/// `kern` over `inputs` with `cfg`; the one output, adopted by `g`.
fn apply(g: *Graph, kern: mlx.mlx_fast_metal_kernel, inputs: []const Array, cfg: mlx.mlx_fast_metal_kernel_config) !Array {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, g.s));
    var a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return g.adopt(a);
}

fn intArgs(cfg: mlx.mlx_fast_metal_kernel_config, args: anytype) !void {
    inline for (args) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
}

/// 2 ..= `max_rows` rows: MLX's split-K GEMM into its partitions `[parts, M, N]`, then their sum `[M, N]`.
fn splitk(g: *Graph, flat: Array, w: Array, m: c_int, k: c_int, n: c_int) !Array {
    const p = splitkPlan(kvb_mix.devc(), m, n, k);
    const hdr = try splitkHeader();
    const gk = try kernelFor(&gemm_kernel, "hy4f_router_nax", &.{ "x", "w" }, gemm_body, hdr, true);
    const ak = try kernelFor(&accum_kernel, "hy4f_router_accum", &.{"parts"}, accum_body, hdr, true);
    const tn = @divTrunc(n + p.bn - 1, p.bn);
    const tm = @divTrunc(m + p.bm - 1, p.bm);
    const tile = @as(c_int, 1) << @intCast(p.swizzle_log);
    const tgs = 32 * p.wm * p.wn;
    const gemm_fault: c_int = switch (fault) {
        .split, .skip, .late => @intFromEnum(fault),
        else => 0,
    };
    const parts = blk: {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ p.parts, m, n }, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tn * tile * tgs, @divTrunc(tm + tile - 1, tile), p.parts));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tgs, 1, 1));
        try intArgs(cfg, .{ .{ "M", m }, .{ "K", k }, .{ "N", n }, .{ "BM", p.bm }, .{ "BN", p.bn }, .{ "BK", p.bk }, .{ "WM", p.wm }, .{ "WN", p.wn }, .{ "SW", p.swizzle_log }, .{ "KP", p.part }, .{ "PF", prefetch }, .{ "FAULT", gemm_fault } });
        break :blk try apply(g, gk, &.{ flat, w }, cfg);
    };
    gemm_runs += 1;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, n }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, n, m, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(n, 256), 1, 1));
    try intArgs(cfg, .{ .{ "M", m }, .{ "N", n }, .{ "NP", p.parts }, .{ "FAULT", @as(c_int, @intFromBool(fault == .accum_order)) * 4 } });
    const out = try apply(g, ak, &.{parts}, cfg);
    accum_runs += 1;
    if (!said) {
        said = true;
        kit.log.info("hy4f: the router's logits on MLX's split-K NAX GEMM reading fp16 ({d} rows, {d} x {d}, {d} partitions of {d}, {d} steps ahead)\n", .{ m, k, n, p.parts, p.part, prefetch });
    }
    return out;
}

// ── MLX-free tests ──

const testing = std.testing;

test "hy4f routernax: the route is MLX's for an f32 matmul by a row-contiguous [K, N]: one row its gemv on the f32 view, 2 ..= 6 rows its NAX split-K where MLX takes it with TF32 on, else MLX" {
    // one row: MLX's gemv on the f32 view
    try testing.expectEqual(Route.mlx, route(1, 512, 3072, true));
    try testing.expectEqual(Route.mlx, route(1, 512, 3072, false));
    try testing.expectEqual(Route.mlx, route(1, 8, 32, false));
    // Hy4's router [3072 -> 512]: K 3072 >= 3 x 512 at every verify width
    for (2..7) |m| {
        try testing.expectEqual(Route.splitk, route(@intCast(m), 512, 3072, true));
        try testing.expectEqual(Route.mlx, route(@intCast(m), 512, 3072, false));
    }
    try testing.expectEqual(Route.mlx, route(7, 512, 3072, true));
    // the proof packs' routers [32 -> 8] and [32 -> 6]
    try testing.expectEqual(Route.mlx, route(1, 8, 32, true));
    try testing.expectEqual(Route.splitk, route(6, 6, 32, true));
    // MLX's case 3 bounds: K >= 3 max(M, N), or max <= 1024 and K > 2 max; otherwise its regular NAX GEMM
    try testing.expectEqual(Route.mlx, route(2, 512, 1024, true));
    try testing.expectEqual(Route.splitk, route(2, 512, 1025, true));
    try testing.expectEqual(Route.mlx, route(2, 2048, 4096, true));
    try testing.expectEqual(Route.splitk, route(2, 2048, 6144, true));
}

test "hy4f routernax: the split-K launch is MLX's: Hy4's router on an M5 Max, 64 x 64 x 256 tiles over 2 x 2 simdgroups, 2 partitions of 2048; the proof's K 32 in 2 of 16" {
    for (2..7) |m| {
        try testing.expectEqual(Plan{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .swizzle_log = 0, .part = 2048, .parts = 2 }, splitkPlan('s', @intCast(m), 512, 3072));
    }
    try testing.expectEqual(Plan{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .swizzle_log = 0, .part = 16, .parts = 2 }, splitkPlan('s', 6, 8, 32));
    // the large-device route: swizzled when M <= N
    try testing.expectEqual(Plan{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .swizzle_log = 1, .part = 2048, .parts = 2 }, splitkPlan('d', 6, 512, 3072));
    // past K 4096 with a wide output: MLX's 128 x 128 x 512 and partitions of 4096, swizzled past 3 row tiles
    try testing.expectEqual(Plan{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4, .swizzle_log = 1, .part = 4096, .parts = 3 }, splitkPlan('s', 600, 600, 12000));
    try testing.expectEqual(Plan{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2, .swizzle_log = 0, .part = 1024, .parts = 2 }, splitkPlan('s', 2, 64, 2048));
}
