//! Word comparisons against independent one-row MLX calls at GLM rank dimensions.
//! copied_from: mlx-serve src/plugins/glm5_next/bf16_rows_contract.zig at b41c29277 (trimmed).
const std = @import("std");
const t = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const kc = kit.testing.kernel_contract;
const spec = kc.spec;
const metal = kc.metal;
const bf = @import("rows.zig");
const Array = mlx.mlx_array;

const launch = metal.Launch{
    .name = "glm53tp_bf16_rows",
    .inputs = bf.inputs,
    .outputs = &.{"out"},
    .source = bf.dense_source,
    .tg_bytes = 0,
    .m1 = 256,
    .m2 = 256,
};

fn random(rng: std.Random, data: []u16) void {
    rng.bytes(std.mem.sliceAsBytes(data));
    for (data) |*v| v.* = (v.* & 0x83ff) | 0x3800;
}

// Lane zero sums (2^26 - 2^26) + 1. gemv_wide groups the last two terms and loses the 1.
fn plant(x: []u16, w: []u16, k: usize) void {
    @memset(x[0..k], 0);
    for ([_]usize{ 0, 1024, 1152 }) |i| x[i] = spec.toBf16(1);
    @memset(w[0 .. 2 * k], 0);
    w[0] = spec.toBf16(0x1p26);
    w[1024] = spec.toBf16(-0x1p26);
    w[1152] = spec.toBf16(1);
    w[k] = spec.toBf16(0.5);
}

fn serial(g: *Graph, x: Array, wt: Array) !Array {
    const sh = mlx.getShape(x);
    const axis = sh.len - 2;
    var parts: [bf.max_rows]Array = undefined;
    const rows = parts[0..@intCast(sh[axis])];
    for (rows, 0..) |*p, i| {
        const r: c_int = @intCast(i);
        p.* = try g.matmul(try g.sliceAxis(x, axis, r, r + 1), wt);
    }
    return g.concat(rows, @intCast(axis));
}

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &launch,
    z: spec.Shape = undefined,
    args: [2]Array = undefined,
    wide: bool,

    pub fn deinit(c: *Case) void {
        c.rig.deinit();
    }
    pub fn geometry(_: *const Case, z: spec.Shape) ?metal.Geometry {
        if (z.rows < 1 or z.rows > bf.max_rows or !bf.denseServes(z.k, z.n)) return null;
        var geo = metal.Geometry{ .grid = .{ @as(c_int, @intCast(z.n)) * bf.threadsPerOutput(z.rows), 1, 1 }, .tg = .{ 256, 1, 1 } };
        geo.out(&.{ @intCast(z.rows), @intCast(z.n) }, .bfloat16);
        geo.int("R", z.rows);
        geo.int("K", z.k);
        geo.int("N", z.n);
        return geo;
    }
    pub fn prepare(c: *Case, shape: spec.Shape, mode: spec.Fill, seed: u64) !bool {
        var z = shape;
        if (mode == .nonfinite) z.rows = 4;
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        const x = try c.rig.a.alloc(u16, z.rows * z.k);
        defer c.rig.a.free(x);
        const w = try c.rig.a.alloc(u16, z.n * z.k);
        defer c.rig.a.free(w);
        var rng = std.Random.DefaultPrng.init(seed);
        switch (mode) {
            .random => {
                random(rng.random(), x);
                random(rng.random(), w);
                if (z.k >= 2048) plant(x, w, z.k);
            },
            .nonfinite => {
                @memset(x, spec.toBf16(1));
                @memset(w, spec.toBf16(1));
                w[0] = spec.toBf16(std.math.nan(f32));
                w[z.k] = spec.toBf16(std.math.inf(f32));
                w[2 * z.k] = spec.toBf16(-std.math.inf(f32));
                w[3 * z.k] = w[z.k];
                w[3 * z.k + 1] = w[2 * z.k];
            },
            .stress => {
                @memset(x, 0);
                @memset(w, spec.toBf16(1));
                for (0..z.rows) |i| {
                    x[i * z.k] = spec.toBf16(4096);
                    x[i * z.k + 32] = spec.toBf16(1);
                    x[i * z.k + 64] = spec.toBf16(-4096);
                }
            },
        }
        c.args = .{
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows), @intCast(z.k) }, std.mem.sliceAsBytes(x)),
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.n), @intCast(z.k) }, std.mem.sliceAsBytes(w)),
        };
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Case) usize {
        return c.z.rows * c.z.n;
    }
    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const x = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        const w = mlx.mlx_array_data_bfloat16(c.args[1]).?;
        for (want, mag, 0..) |*v, *m, i| {
            v.* = 0;
            m.* = 0;
            for (0..c.z.k) |j| {
                const a: f64 = spec.fromBf16(x[i / c.z.n * c.z.k + j]);
                const b: f64 = spec.fromBf16(w[i % c.z.n * c.z.k + j]);
                v.* += a * b;
                m.* += @abs(a * b);
            }
        }
    }
    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        // Every stress row is identical and every weight is one.
        const x = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        const terms = try c.rig.a.alloc(f64, c.z.k);
        defer c.rig.a.free(terms);
        for (terms, 0..) |*a, i| a.* = spec.fromBf16(x[i]);
        @memset(out, spec.sumIn(acc, order, terms));
    }
    pub fn replaced(c: *Case) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const wt = try g.transpose(c.args[1], &.{ 1, 0 });
        const y = if (c.wide) try g.matmul(c.args[0], wt) else try serial(&g, c.args[0], wt);
        return c.rig.bytesOf(&.{y});
    }
};

fn depth(z: spec.Shape) usize {
    return z.k / 32 + 5;
}

pub fn register(set: *kc.Set) !void {
    inline for (.{ false, true }) |wide| {
        try set.add(Case, .{ .rig = metal.Rig.init(set.a), .wide = wide }, .{
            .name = "glm53_tp: exact BF16 rows" ++ if (wide) " gemv_wide control" else "",
            .accum = .f32,
            .depth = depth,
            .out = .bf16,
            .replaces = if (wide) "MLX gemv_wide" else "one-row MLX matmuls",
            .nax = wide,
            .served = &.{
                .{ .rows = 2, .n = 4096, .k = 4096 },
                .{ .rows = 3, .n = 12288, .k = 4096 },
                .{ .rows = 4, .n = 4096, .k = 1536 },
                .{ .rows = 1, .n = 4096, .k = 128 },
                .{ .rows = 8, .n = 4096, .k = 128 },
                .{ .rows = 9, .n = 4096, .k = 128 },
                .{ .rows = 16, .n = 4096, .k = 128 },
                .{ .rows = 4, .n = 77440, .k = 4096 },
            },
            .tiles = .{ .{ .size = 4 }, .{ .size = 32, .min = 4096, .step = 32 }, .{ .size = 128, .min = 128, .step = 128 } },
        }, if (wide) .shapes else null);
    }
}

test "glm53_tp: exact BF16 rows kernel contract and wrapper bytes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    if (kit.mlx_device.naxAvailable()) try t.expectEqual(1, tally.caught);
    const c: *Case = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    try t.expect(try c.prepare(.{ .rows = 3, .n = 4096, .k = 4096 }, .random, 11));
    try c.run();
    var g = Graph.init(t.allocator, c.rig.stream());
    defer g.deinit();
    const wt = try g.transpose(c.args[1], &.{ 1, 0 });
    const out = try g.adopt(try (bf.Dense{ .s = g.s, .wt = wt }).run(c.args[0]));
    try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
}

fn words(y: Array) ![]const u16 {
    try mlx.check(mlx.mlx_array_eval(y));
    try metal.latched();
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    return (mlx.mlx_array_data_bfloat16(y) orelse return error.NoData)[0..mlx.mlx_array_size(y)];
}

fn greedy(g: *Graph, y: Array) !u32 {
    const ids = try g.argmax(y, -1, false);
    try mlx.check(mlx.mlx_array_eval(ids));
    return (mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0];
}

const Projection = struct { k: c_int, n: c_int, heads: c_int = 1 };

fn compare(s: mlx.mlx_stream, p: Projection) !void {
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const k: usize = @intCast(p.k);
    const n: usize = @intCast(p.n);
    const h: usize = @intCast(p.heads);
    const x = try t.allocator.alloc(u16, bf.max_rows * h * k);
    defer t.allocator.free(x);
    const w = try t.allocator.alloc(u16, h * n * k);
    defer t.allocator.free(w);
    var rng = std.Random.DefaultPrng.init(5345 + n);
    random(rng.random(), x);
    random(rng.random(), w);
    const head = n == 77440;
    if (head) plant(x, w, k);
    const xs = [_]c_int{ 1, p.heads, bf.max_rows, p.k };
    const ws: []const c_int = if (h == 1) &.{ p.n, p.k } else &.{ p.heads, p.n, p.k };
    const raw = try g.adopt(mlx.mlx_array_new_data(w.ptr, ws.ptr, @intCast(ws.len), .bfloat16));
    const wt = try g.call(mlx.mlx_swapaxes, .{ raw, -1, -2 });
    const data = try g.adopt(mlx.mlx_array_new_data(x.ptr, &xs, 4, .bfloat16));
    const fast = h == 1 and bf.denseServes(k, n);
    for (1..bf.max_rows + 1) |rows| {
        var step = g.scope();
        defer step.deinit();
        const r: c_int = @intCast(rows);
        const part = try step.sliceAxis(data, 2, 0, r);
        const a = if (h == 1) try step.reshape(part, &.{ 1, r, p.k }) else part;
        const want = try serial(&step, a, wt);
        const got = try step.adopt(try bf.dense(s, a, wt));
        try t.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        const ref = try words(want);
        try t.expectEqualSlices(u16, ref, try words(got));
        if (fast) try t.expectEqualSlices(u16, ref, try words(try step.adopt(try (bf.Dense{ .s = s, .wt = wt }).run(a))));
        if (head) {
            try t.expectEqual(0, try greedy(&step, want));
            try t.expectEqual(0, try greedy(&step, got));
            if (rows > 1 and rows <= 4 and kit.mlx_device.deviceGeneration().gen >= 15) {
                const wide = try step.matmul(a, wt);
                try t.expect(!std.mem.eql(u16, ref, try words(wide)));
                try t.expectEqual(1, try greedy(&step, wide));
            }
        }
    }
}

test "glm53_tp: exact BF16 rows match one-row MLX words and greedy IDs at rank sizes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    // QKV, output, low-rank gates, indexer, per-head DSA, layer 45 input and half the vocabulary.
    for ([_]Projection{
        .{ .k = 4096, .n = 12288 },
        .{ .k = 4096, .n = 4096 },
        .{ .k = 4096, .n = 128 },
        .{ .k = 4096, .n = 32 },
        .{ .k = 128, .n = 4096 },
        .{ .k = 1536, .n = 4096 },
        .{ .heads = 32, .k = 256, .n = 512 },
        .{ .heads = 32, .k = 512, .n = 256 },
        .{ .k = 8192, .n = 4096 },
        .{ .k = 4096, .n = 77440 },
    }) |p| try compare(s, p);
}

test "glm53_tp: copy rounds cover each output once in one BF16 dispatch" {
    const case: Case = undefined;
    for (1..17) |r| {
        const geo = case.geometry(.{ .rows = r, .k = 4096, .n = 12288 }) orelse return error.KernelDeclined;
        const outputs: usize = if (r <= 4) 4 else if (r <= 8) 2 else 1;
        try t.expectEqual(12288, @divExact(geo.grid[0], 32) * @as(c_int, @intCast(outputs)));
    }
    try t.expect(case.geometry(.{ .rows = 17, .k = 4096, .n = 4096 }) == null);
}
