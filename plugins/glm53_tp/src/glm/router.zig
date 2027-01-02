//! Which experts a prompt's tokens take, and their weights: three launches at the release's geometry, MLX's own ops at
//! any other. All returned handles belong to the caller's graph.
//! copied_from: mlx-serve src/plugins/glm5_next/router.zig at b41c29277 (trimmed).
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const device = kit.mlx_device;
const Array = mlx.mlx_array;
const fp = @import("../fp8/fp8_dynamic.zig");
pub const Result = struct { ids: Array, weights: Array, routes: ?fp.Routes = null };
pub const eps = 1e-20;

/// The stock F32 matmul these launches match reduces another way with TF32 off.
pub fn available(s: mlx.mlx_stream) bool {
    return device.naxAvailable() and device.tf32Matmul() and mlx.streamIsGpu(s);
}

/// Whether the launches serve `x` `[rows, width]` over the stored router `raw` `[experts, width]` and top `k`.
pub fn eligible(x: Array, raw: Array, k: c_int) bool {
    const rows = mlx.getShape(x)[0];
    return rows > 16 and rows <= fp.max_rows and k == 8 and mlx.getShape(x)[1] == 4096 and
        std.mem.eql(c_int, mlx.getShape(raw), &.{ 288, 4096 }) and
        mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(raw) == .bfloat16;
}

pub fn stock(g: *Graph, row: Array, wide: Array, bias: Array, k: c_int, scale: f32) !Result {
    return choose(g, try g.matmul(try g.astype(row, .float32), wide), bias, k, scale);
}

pub fn choose(g: *Graph, logits: Array, bias: Array, k: c_int, scale: f32) !Result {
    const scores = try g.sigmoid(logits);
    const order = try g.argsort(try g.neg(try g.add(scores, bias)), -1);
    const ids = try g.sliceAxis(order, 1, 0, k);
    const picked = try g.takeAlong(scores, ids, -1);
    const denom = try g.addScalar(try g.sum(picked, -1, true), eps);
    return .{ .ids = ids, .weights = try g.mulScalar(try g.div(picked, denom), scale) };
}

pub const Stage = struct {
    name: [:0]const u8,
    inputs: []const [*:0]const u8,
    outputs: []const [*:0]const u8,
    body: [:0]const u8,
    header: [:0]const u8 = "",
    threads: c_int = 288,
    param: enum { tie, tile, none } = .none,
};

pub const route = Stage{
    .name = "glm53tp_route",
    .param = .tie,
    .inputs = &.{ "x", "w", "bias", "params" },
    .outputs = &.{ "ids", "weights", "mask" },
    .body = @embedFile("kernels/route.metal"),
    .header = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n",
};
pub const table = Stage{
    .name = "glm53tp_route_table",
    .param = .tile,
    .inputs = &.{"mask"},
    .outputs = &.{ "bits", "before", "offs", "tiles" },
    .body = @embedFile("kernels/route_table.metal"),
};
pub const place = Stage{
    .name = "glm53tp_route_place",
    .inputs = &.{ "ids", "bits", "before", "offs" },
    .outputs = &.{"order"},
    .body = @embedFile("kernels/route_place.metal"),
    .threads = 128,
};

const Output = struct { []const c_int, mlx.mlx_dtype };

fn KernelCache(comptime stage: Stage) type {
    return struct {
        const name = stage.name;
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
}

fn dispatch(g: *Graph, comptime stage: Stage, args: [stage.inputs.len]Array, grid: c_int, outputs: [stage.outputs.len]Output, param: c_int) ![stage.outputs.len]Array {
    const cache = KernelCache(stage);
    if (cache.kernel == null) {
        const iv = mlx.mlx_vector_string_new_data(stage.inputs.ptr, stage.inputs.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(stage.outputs.ptr, stage.outputs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new(cache.name, iv, ov, stage.body, stage.header, true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        cache.kernel = k;
    }
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outputs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, stage.threads, 1, 1));
    switch (stage.param) {
        .tie => try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, "WRONG_TIE", param != 0)),
        .tile => try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE", param)),
        .none => {},
    }
    const iv = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, cache.kernel.?, iv, cfg, g.s));
    var result: [stage.outputs.len]Array = undefined;
    for (&result, 0..) |*a, i| {
        var v = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&v, ov, i));
        a.* = try g.adopt(v);
    }
    return result;
}

/// `stock` at the geometry `eligible` names, with the slots already sorted by expert for `path`.
pub fn fused(g: *Graph, x: Array, raw: Array, bias: Array, scale: f32, path: fp.Path, wrong_tie: bool) !Result {
    if (!eligible(x, raw, 8) or mlx.mlx_array_dtype(bias) != .float32 or mlx.mlx_array_size(bias) != 288) return error.InvalidFp8Routes;
    const rows = mlx.getShape(x)[0];
    const blocks = @divTrunc(rows + 31, 32);
    const params = try g.adopt(mlx.mlx_array_new_data(&[_]f32{ scale, eps }, &.{2}, 1, .float32));
    const selected = try dispatch(g, route, .{ x, raw, bias, params }, @divTrunc(rows + 15, 16) * route.threads, .{
        .{ &.{ rows, 8 }, .uint32 }, .{ &.{ rows, 8 }, .float32 }, .{ &.{ 9, rows }, .uint32 },
    }, @intFromBool(wrong_tie));
    const runs = try dispatch(g, table, .{selected[2]}, table.threads, .{
        .{ &.{ 288, blocks }, .uint32 }, .{ &.{ 288, blocks }, .uint32 }, .{ &.{289}, .int32 }, .{ &.{289}, .int32 },
    }, path.tile());
    const order = try dispatch(g, place, .{ selected[0], runs[0], runs[1], runs[2] }, rows * 8, .{.{ &.{rows * 8}, .uint32 }}, 0);
    return .{ .ids = selected[0], .weights = selected[1], .routes = .{
        .ids = try g.reshape(selected[0], &.{rows * 8}),
        .order = order[0],
        .rows = rows,
        .top = 8,
        .starts = .{ runs[2], runs[3] },
        .experts = 288,
        .path = path,
    } };
}

test "glm53_tp: a prompt's fused routes match MLX ids, weights, stable slots and tables byte for byte" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!device.naxAvailable() or !device.tf32Matmul()) return error.SkipZigTest;
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    const t = std.testing;
    const bf16 = kit.testing.kernel_contract.spec.toBf16;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(112);
    const rand = prng.random();
    const w = try t.allocator.alloc(u16, 288 * 4096);
    defer t.allocator.free(w);
    for (w) |*v| v.* = bf16(rand.floatNorm(f32) / 64);
    var bias: [288]f32 = undefined;
    for (&bias) |*v| v.* = rand.float(f32) / 4;
    bias[287] = 2;
    // The first row ties across SIMD lanes and across groups of 32.
    for ([_]usize{ 1, 4, 33, 65, 128, 202, 244, 273 }) |e| bias[e] = 0.375;
    for ([_]c_int{ 17, 35, 1023, 2048, 2049, 4096, 8192, 1365, 1366 }) |n| {
        var g = Graph.init(t.allocator, s);
        defer g.deinit();
        const data = try t.allocator.alloc(u16, @as(usize, @intCast(n)) * 4096);
        defer t.allocator.free(data);
        for (data) |*v| v.* = bf16(rand.floatNorm(f32));
        @memset(data[0..4096], 0);
        if (n == 1365 or n == 1366) {
            // Expert 287's second logit is zero with split K and one with a single accumulator.
            @memset(data[4096..8192], bf16(1));
            const last = w[287 * 4096 ..];
            @memset(last, 0);
            last[0] = bf16(0x1p26);
            last[2048] = bf16(-0x1p26);
            last[3968] = bf16(1);
        }
        const x = try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ n, 4096 }, 2, .bfloat16));
        const raw = try g.adopt(mlx.mlx_array_new_data(w.ptr, &.{ 288, 4096 }, 2, .bfloat16));
        const b = try g.adopt(mlx.mlx_array_new_data(&bias, &.{288}, 1, .float32));
        const wide = try g.transpose(try g.astype(raw, .float32), &.{ 1, 0 });
        const scale: f32 = if (n == 35) 1.75 else 2.5;
        const want = try stock(&g, x, wide, b, 8, scale);
        const reference = try fp.Routes.initFor(want.ids, 288, .direct, s);
        defer reference.deinit();
        const got = try fused(&g, x, raw, b, scale, .direct, false);
        const runs = got.routes.?;
        try kit.mlx_ops.expectBitEqual(got.ids, want.ids);
        try kit.mlx_ops.expectBitEqual(got.weights, want.weights);
        try kit.mlx_ops.expectBitEqual(runs.ids, reference.ids);
        try kit.mlx_ops.expectBitEqual(runs.order.?, reference.order.?);
        for (runs.starts.?, reference.starts.?) |a, v| try kit.mlx_ops.expectBitEqual(a, v);
        if (n == 17) {
            const ids = mlx.mlx_array_data_uint32(got.ids).?;
            try t.expectEqualSlices(u32, &.{ 287, 1, 4, 33, 65, 128, 202, 244 }, ids[0..8]);
            for (0..17) |i| try t.expectEqual(287, ids[8 * i]);
            for ([_]bool{ false, true }) |wrong_tie| {
                const control = try fused(&g, x, raw, if (wrong_tie) b else try g.zeros(&.{288}, .float32), scale, .direct, wrong_tie);
                try kit.mlx_ops.eval(control.ids);
                try t.expect(!std.mem.eql(u32, ids[0..8], mlx.mlx_array_data_uint32(control.ids).?[0..8]));
            }
        }
    }
}
