//! The pinned Split-K product must match independent one-row MLX matmuls.
//! copied_from: mlx-serve src/plugins/glm5_next/sparse_contract.zig at b41c29277 (trimmed).
const std = @import("std");
const t = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const kc = kit.testing.kernel_contract;
const metal = kc.metal;
const spec = kc.spec;
const sparse = @import("rows.zig");
const Array = mlx.mlx_array;
const stride = 32 * 512;

var split = metal.Launch{
    .name = "glm53tp_sparse_split",
    .inputs = sparse.split_inputs,
    .outputs = &.{"out"},
    .source = sparse.split_source,
    .tg_bytes = 0,
    .min_gen = 17,
    .offline = false,
};
const sum = metal.Launch{
    .name = "glm53tp_sparse_sum",
    .inputs = sparse.sum_inputs,
    .outputs = &.{"out"},
    .source = sparse.sum_source,
    .tg_bytes = 0,
    .min_gen = 17,
};

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    z: spec.Shape = undefined,
    args: [2]Array = undefined,
    control: bool = false,

    pub fn deinit(c: *Case) void {
        c.rig.deinit();
    }
    pub fn geometry(c: *const Case, z: spec.Shape) ?metal.Geometry {
        if (z.rows < 1 or z.rows > 16 or z.n != 512 or z.k != 2051) return null;
        const r: c_int = @intCast(z.rows);
        if (c.launch == &split) {
            var geo = metal.Geometry{ .grid = .{ 32 * 32, 2, 2 * r }, .tg = .{ 32, 2, 2 } };
            geo.out(&.{ r, 2, 32, 512 }, .float32);
            return geo;
        }
        var geo = metal.Geometry{ .grid = .{ 512, 32, r }, .tg = .{ 32, 32, 1 } };
        geo.out(&.{ r, 32, 512 }, .bfloat16);
        return geo;
    }

    pub fn prepare(c: *Case, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        const r: c_int = @intCast(z.rows);
        var rng = std.Random.DefaultPrng.init(seed);
        if (c.launch == &sum) {
            const x = try c.rig.a.alloc(f32, z.rows * 2 * stride);
            defer c.rig.a.free(x);
            for (x, 0..) |*v, i| v.* = if (fill == .stress)
                (if (i / stride % 2 == 0) @as(f32, 4097) else -4096)
            else
                rng.random().floatNorm(f32);
            if (fill == .nonfinite) {
                x[0] = std.math.nan(f32);
                x[1] = std.math.inf(f32);
                x[2] = -std.math.inf(f32);
                x[3] = x[1];
                x[stride + 3] = x[2];
            }
            c.args[0] = try c.rig.inputRaw(.float32, &.{ r, 2, 32, 512 }, std.mem.sliceAsBytes(x));
            c.args[1] = try c.rig.input(.int32, &.{1}, &.{2});
            return true;
        }
        const w = try c.rig.a.alloc(u16, z.rows * 32 * 2051);
        defer c.rig.a.free(w);
        const keys = try c.rig.a.alloc(u16, z.rows * 2051 * 512);
        defer c.rig.a.free(keys);
        @memset(w, 0);
        for (0..z.rows * 32) |h| {
            const p = w[h * 2051 ..];
            p[0] = spec.toBf16(4096);
            p[32] = spec.toBf16(1);
            p[64] = spec.toBf16(-4096);
            p[2047] = spec.toBf16(@floatFromInt(h % 32));
            p[2048] = spec.toBf16(2);
            p[2049] = spec.toBf16(3);
            p[2050] = spec.toBf16(4);
        }
        if (fill == .random) {
            rng.random().bytes(std.mem.sliceAsBytes(keys));
            for (keys) |*v| v.* = (v.* & 0x83ff) | 0x3800;
        } else @memset(keys, spec.toBf16(1));
        if (fill == .nonfinite) {
            keys[0] = spec.toBf16(std.math.nan(f32));
            keys[1] = spec.toBf16(std.math.inf(f32));
            keys[2] = spec.toBf16(-std.math.inf(f32));
            keys[3] = keys[1];
            keys[32 * 512 + 3] = keys[2];
        }
        c.args[0] = try c.rig.inputRaw(.bfloat16, &.{ r, 32, 2051 }, std.mem.sliceAsBytes(w));
        c.args[1] = try c.rig.inputRaw(.bfloat16, &.{ r, 2051, 512 }, std.mem.sliceAsBytes(keys));
        return true;
    }

    pub fn run(c: *Case) !void {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        var args = c.args;
        if (c.control and c.z.rows >= 2) {
            const keys = args[1];
            args[1] = try g.concat(&.{
                try g.sliceAxis(keys, 0, 1, 2),
                try g.sliceAxis(keys, 0, 0, 1),
                try g.sliceAxis(keys, 0, 2, @intCast(c.z.rows)),
            }, 0);
        }
        try c.rig.launch(c.launch, c.geometry(c.z).?, &args);
    }

    pub fn count(c: *const Case) usize {
        return c.z.rows * stride * @as(usize, if (c.launch == &split) 2 else 1);
    }

    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        if (c.launch == &sum) {
            const x = mlx.mlx_array_data_float32(c.args[0]).?;
            for (want, mag, 0..) |*v, *m, i| {
                const j = i + i / stride * stride;
                const a: f64 = x[j];
                const b: f64 = x[j + stride];
                v.* = a + b;
                m.* = @abs(a) + @abs(b);
            }
            return;
        }
        const w = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        const keys = mlx.mlx_array_data_bfloat16(c.args[1]).?;
        for (want, mag, 0..) |*v, *m, i| {
            const row = i / (2 * stride);
            const head = i / 512 % 32;
            const cols: []const usize = if (i / stride % 2 == 0) &.{ 0, 32, 64, 2047 } else &.{ 2048, 2049, 2050 };
            v.* = 0;
            m.* = 0;
            for (cols) |k| {
                const a: f64 = spec.fromBf16(w[(row * 32 + head) * 2051 + k]);
                const b: f64 = spec.fromBf16(keys[(row * 2051 + k) * 512 + i % 512]);
                v.* += a * b;
                m.* += @abs(a * b);
            }
        }
    }

    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        if (c.launch == &sum) return @memset(out, spec.sumIn(acc, order, &.{ 4097, -4096 }));
        const w = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        var terms: [2051]f64 = undefined;
        for (0..32) |h| {
            for (&terms, 0..) |*v, i| v.* = spec.fromBf16(w[h * 2051 + i]);
            for (0..c.z.rows) |r| {
                const start = r * 2 * stride + h * 512;
                @memset(out[start..][0..512], spec.sumIn(acc, order, terms[0..2048]));
                @memset(out[start + stride ..][0..512], spec.sumIn(acc, order, terms[2048..]));
            }
        }
    }
};

fn depth(_: spec.Shape) usize {
    return 2048;
}
fn sumDepth(_: spec.Shape) usize {
    return 1;
}

pub fn register(set: *kc.Set) !void {
    split.header = try sparse.splitHeader();
    inline for (.{ &split, &sum, &split }, 0..) |l, i| {
        try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = l, .control = i == 2 }, .{
            .name = "glm53_tp: sparse " ++ switch (i) {
                0 => "split",
                1 => "sum",
                2 => "swapped keys control",
                else => unreachable,
            },
            .accum = .f32,
            .nax = true,
            .out = if (i == 1) .bf16 else .f32,
            .depth = if (i == 1) sumDepth else depth,
            .served = &.{ .{ .rows = 3, .n = 512, .k = 2051 }, .{ .rows = 1, .n = 512, .k = 2051 }, .{ .rows = 16, .n = 512, .k = 2051 } },
        }, if (i == 2) .shapes else null);
    }
}

test "glm53_tp: sparse rows contract and swapped keys control" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(2, tally.passed);
    try t.expectEqual(1, tally.caught);
    for ([_]*const metal.Launch{ &split, &sum }) |l| {
        var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = l };
        defer c.deinit();
        try t.expect(try c.prepare(.{ .rows = 3, .n = 512, .k = 2051 }, .random, 11));
        try c.run();
        var g = Graph.init(t.allocator, c.rig.stream());
        defer g.deinit();
        const actual = if (l == &split) try sparse.splitParts(&g, c.args[0], c.args[1]) else try sparse.sumParts(&g, c.args[0]);
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{actual}));
    }
}

fn words(x: Array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(x));
    return (mlx.mlx_array_data_bfloat16(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
}

// Splitting at 1024 loses the unit after the cancellation. Splitting at 2048 preserves it.
fn checkSplit(g: *Graph) !void {
    const data = try t.allocator.alloc(u16, 2051 * 512);
    defer t.allocator.free(data);
    @memset(data, 0);
    data[0] = spec.toBf16(0x1p26);
    data[1024 * 512] = spec.toBf16(-0x1p26);
    data[1056 * 512] = spec.toBf16(1);
    const keys = try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ 1, 2051, 512 }, 3, .bfloat16));
    const weights = try g.ones(&.{ 1, 32, 2051 }, .bfloat16);
    const want = try words(try g.matmul(weights, keys));
    try t.expectEqual(spec.toBf16(1), want[0]);
    try t.expectEqualSlices(u16, want, try words(try sparse.sumParts(g, try sparse.splitParts(g, weights, keys))));
}

test "glm53_tp: sparse rows contract matches one-row mlx_matmul words at widths 1 to 16" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    try checkSplit(&g);
    const data = try t.allocator.alloc(u16, 4100 * 512 + 16 * stride);
    defer t.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(456);
    for (data) |*v| v.* = spec.toBf16(rng.random().floatNorm(f32));
    const latent = try g.adopt(mlx.mlx_array_new_data(data.ptr, &.{ 1, 1, 4100, 512 }, 4, .bfloat16));
    const q = try g.adopt(mlx.mlx_array_new_data(data[4100 * 512 ..].ptr, &.{ 16, 32, 512 }, 3, .bfloat16));
    var ids: [16 * 2051]i32 = undefined;
    var expected: [16]Array = undefined;
    for (&expected, 0..) |*out, i| {
        const row = ids[i * 2051 ..][0..2051];
        for (row[0..2048], 0..) |*id, j| id.* = @intCast(4 * (j / 4 + i) + j % 4);
        for (row[2048..], 0..) |*id, j| id.* = if (j < i % 4) @intCast(4096 + j) else -1;
        const r: c_int = @intCast(i);
        const query = try g.reshape(try g.sliceAxis(q, 0, r, r + 1), &.{ 1, 32, 1, 512 });
        const idx = try g.fromSlice(i32, row, &.{ 1, 1, 2051 });
        out.* = try g.adopt(try @import("glm5_next.zig").sparseLatentAttention(s, query, latent, idx, 0.0625, 64));
    }
    const want = try words(try g.concat(&expected, 0));
    for (1..17) |n| {
        var step = g.scope();
        defer step.deinit();
        const rows: c_int = @intCast(n);
        const idx = try step.fromSlice(i32, ids[0 .. n * 2051], &.{ 1, rows, 2051 });
        const actual = try sparse.attendPicked(&step, try step.sliceAxis(q, 0, 0, rows), latent, idx, 0.0625);
        try t.expectEqualSlices(u16, want[0 .. n * stride], try words(actual));
    }
}
