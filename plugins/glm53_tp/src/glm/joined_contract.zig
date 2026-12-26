//! Joined verify projections against MLX's independent single-query calls.
//! copied_from: mlx-serve src/plugins/glm5_next/joined_contract.zig at b41c29277 (trimmed).
const std = @import("std");
const t = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const Array = mlx.mlx_array;
const kc = kit.testing.kernel_contract;
const metal = kc.metal;
const spec = kc.spec;
const joined = @import("rows.zig");

const heads = metal.Launch{
    .name = "glm53tp_join_heads",
    .inputs = joined.inputs,
    .outputs = &.{"out"},
    .source = joined.heads_source,
    .tg_bytes = 0,
    .m1 = 128,
    .m2 = 128,
};
const narrow = metal.Launch{
    .name = "glm53tp_join_narrow",
    .inputs = joined.narrow_inputs,
    .outputs = &.{"out"},
    .source = joined.narrow_source,
    .tg_bytes = 8 * 8 * 4 * 4,
    .m1 = 256,
    .m2 = 256,
};
const widths = [_]usize{ 128, 128, 32 };

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    z: spec.Shape = undefined,
    args: [4]Array = undefined,
    wide: bool = false,

    pub fn deinit(c: *Case) void {
        c.rig.deinit();
    }
    pub fn geometry(c: *const Case, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0) return null;
        const rows: c_int = @intCast(z.rows);
        if (c.launch == &narrow) {
            if (z.k != 4096 or z.n != 288 or z.rows > 8) return null;
            var geo = metal.Geometry{ .grid = .{ 72 * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
            geo.out(&.{rows * 288}, .bfloat16);
            geo.int("R", z.rows);
            return geo;
        }
        if (z.rows > 16 or !((z.k == 256 and z.n == 512) or (z.k == 512 and z.n == 256))) return null;
        const outs: usize = if (rows <= 4) 4 else if (rows <= 8) 2 else 1;
        var geo = metal.Geometry{ .grid = .{ @intCast(32 * z.n / outs), 32, 1 }, .tg = .{ 128, 1, 1 } };
        geo.out(&.{ rows, 32, @intCast(z.n) }, .bfloat16);
        geo.int("R", z.rows);
        geo.int("K", z.k);
        geo.int("N", z.n);
        return geo;
    }

    pub fn prepare(c: *Case, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        const h: usize = if (c.launch == &heads) 32 else 1;
        const x = try c.rig.a.alloc(u16, z.rows * h * z.k);
        defer c.rig.a.free(x);
        const w = try c.rig.a.alloc(u16, h * z.n * z.k);
        defer c.rig.a.free(w);
        switch (fill) {
            .random => {
                var rng = std.Random.DefaultPrng.init(seed);
                for ([_][]u16{ x, w }) |buf| {
                    rng.random().bytes(std.mem.sliceAsBytes(buf));
                    for (buf) |*v| v.* = (v.* & 0x83ff) | 0x3800;
                }
                // A wide dot groups the last two products, losing the unit.
                const next: usize = if (h == 1) 1024 else 128;
                @memset(x[0..z.k], 0);
                @memset(w[0..z.k], 0);
                for ([_]usize{ 0, next, next + 1 }, [_]f32{ 0x1p26, -0x1p26, 1 }) |i, v| {
                    x[i] = spec.toBf16(1);
                    w[i] = spec.toBf16(v);
                }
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
                for (0..z.rows * h) |i| {
                    x[i * z.k] = spec.toBf16(4096);
                    x[i * z.k + 32] = spec.toBf16(1);
                    x[i * z.k + 64] = spec.toBf16(-4096);
                }
            },
        }
        const rows: c_int = @intCast(z.rows);
        const k: c_int = @intCast(z.k);
        if (h == 32) {
            c.args[0] = try c.rig.inputRaw(.bfloat16, &.{ rows, 32, k }, std.mem.sliceAsBytes(x));
            c.args[1] = try c.rig.inputRaw(.bfloat16, &.{ 32, @intCast(z.n), k }, std.mem.sliceAsBytes(w));
        } else {
            c.args[0] = try c.rig.inputRaw(.bfloat16, &.{ 1, rows, k }, std.mem.sliceAsBytes(x));
            for (widths, 0..) |n, i| c.args[i + 1] = try c.rig.inputRaw(.bfloat16, &.{ @intCast(n), k }, std.mem.sliceAsBytes(w[i * 128 * z.k ..][0 .. n * z.k]));
        }
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Case) usize {
        return c.z.rows * c.z.n * @as(usize, if (c.launch == &heads) 32 else 1);
    }
    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        const x = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        const z = c.z;
        for (want, mag, 0..) |*v, *m, i| {
            const bank = if (c.launch == &heads) 0 else i / (128 * z.rows);
            const row = if (c.launch == &heads) i % (32 * z.n) else i % widths[bank];
            const input = if (c.launch == &heads) i / z.n else (i - bank * 128 * z.rows) / widths[bank];
            const w = mlx.mlx_array_data_bfloat16(c.args[bank + 1]).?;
            v.* = 0;
            m.* = 0;
            for (0..z.k) |j| {
                const a: f64 = spec.fromBf16(x[input * z.k + j]);
                const b: f64 = spec.fromBf16(w[row * z.k + j]);
                v.* += a * b;
                m.* += @abs(a * b);
            }
        }
    }
    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const x = mlx.mlx_array_data_bfloat16(c.args[0]).?;
        var terms: [4096]f64 = undefined;
        for (terms[0..c.z.k], 0..) |*v, i| v.* = spec.fromBf16(x[i]);
        @memset(out, spec.sumIn(acc, order, terms[0..c.z.k]));
    }

    fn baseline(c: *Case, g: *Graph, rows: c_int) ![]const u8 {
        var parts: [16]Array = undefined;
        const span = parts[0..if (c.wide) 1 else @as(usize, @intCast(rows))];
        if (c.launch == &heads) {
            const w = try g.transpose(c.args[1], &.{ 0, 2, 1 });
            for (span, 0..) |*part, i| {
                const r: c_int = @intCast(i);
                const x = try g.sliceAxis(c.args[0], 0, r, if (c.wide) rows else r + 1);
                const q = try g.contiguous(try g.transpose(x, &.{ 1, 0, 2 }));
                part.* = try g.transpose(try g.matmul(q, w), &.{ 1, 0, 2 });
            }
            return c.rig.bytesOf(&.{try g.concat(span, 0)});
        }
        var result: [3]Array = undefined;
        for (&result, c.args[1..]) |*y, w| {
            const wt = try g.transpose(w, &.{ 1, 0 });
            for (span, 0..) |*part, i| {
                const r: c_int = @intCast(i);
                const x = try g.sliceAxis(c.args[0], 1, r, if (c.wide) rows else r + 1);
                part.* = try g.matmul(x, wt);
            }
            y.* = try g.concat(span, 1);
        }
        return c.rig.bytesOf(&result);
    }
    pub fn replaced(c: *Case) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        return c.baseline(&g, @intCast(c.z.rows));
    }
};

fn depth(z: spec.Shape) usize {
    return if (z.k == 4096) 16 + 5 + 7 else z.k / 32 + 5;
}

const shapes = [_]spec.Shape{
    .{ .rows = 3, .n = 512, .k = 256 },
    .{ .rows = 3, .n = 256, .k = 512 },
    .{ .rows = 3, .n = 288, .k = 4096 },
};

pub fn register(set: *kc.Set) !void {
    inline for (.{ &heads, &narrow }) |launch| {
        inline for (.{ false, true }) |wide| {
            try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = launch, .wide = wide }, .{
                .name = "glm53_tp: joined " ++ (if (launch == &heads) "heads" else "narrow") ++ if (wide) " wide control" else "",
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .replaces = if (wide) "MLX gemv_wide" else "one-row MLX matmuls",
                .nax = wide,
                .served = if (launch == &heads) &.{ shapes[0], shapes[1], .{ .rows = 16, .n = 512, .k = 256 } } else &.{ shapes[2], .{ .rows = 8, .n = 288, .k = 4096 } },
                .tiles = .{ .{ .size = 8 }, .{}, .{} },
            }, if (wide) .shapes else null);
        }
    }
}

test "glm53_tp: joined projections cover every output with one SIMD group or one K split" {
    for (shapes, 0..) |z, i| {
        const c = Case{ .rig = undefined, .launch = if (i < 2) &heads else &narrow };
        var shape = z;
        for (1..17) |r| {
            shape.rows = r;
            if (i == 2 and r > 8) {
                try t.expect(c.geometry(shape) == null);
                continue;
            }
            const geo = c.geometry(shape).?;
            if (i == 2) {
                try t.expectEqual(288, @divExact(geo.grid[0], 256) * 4);
            } else {
                try t.expectEqual(32, geo.grid[1]);
                try t.expectEqual(z.n, @as(usize, @intCast(geo.grid[0])) / @as(usize, @intCast(joined.threadsPerOutput(r))));
            }
        }
    }
}

test "glm53_tp: joined projections contract, split and one-row MLX words" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(2, tally.passed);
    if (kit.mlx_device.naxAvailable()) try t.expectEqual(2, tally.caught);
    for (shapes, 0..) |z, i| {
        var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = if (i < 2) &heads else &narrow };
        defer c.deinit();
        try t.expect(try c.prepare(z, .random, 11));
        try c.run();
        var g = Graph.init(t.allocator, c.rig.stream());
        defer g.deinit();
        const axis: usize = if (i < 2) 0 else 1;
        var shape = mlx.getShape(c.args[0])[0..3].*;
        shape[axis] = 13;
        const extra = try t.allocator.alloc(f32, 13 * mlx.mlx_array_size(c.args[0]) / 3);
        defer t.allocator.free(extra);
        var rng = std.Random.DefaultPrng.init(452);
        for (extra) |*v| v.* = rng.random().floatNorm(f32);
        const tail = try g.astype(try g.fromSlice(f32, extra, &shape), .bfloat16);
        const input = try g.concat(&.{ c.args[0], tail }, @intCast(axis));
        c.args[0] = input;
        for (1..17) |r| {
            var step = g.scope();
            defer step.deinit();
            const rows: c_int = @intCast(r);
            const got = if (i < 2)
                try c.rig.bytesOf(&.{try joined.heads(&step, try step.sliceAxis(input, 0, 0, rows), c.args[1])})
            else blk: {
                var la: kit.bases.kda_hybrid.trunk.Kda = undefined;
                inline for (.{ "z", "a", "b" }, 1..) |field, j| {
                    @field(la, field) = .{ .w = try step.transpose(c.args[j], &.{ 1, 0 }) };
                }
                const x = try step.sliceAxis(input, 1, 0, rows);
                const y = try joined.gates(&step, x, &la) orelse return error.KernelDeclined;
                break :blk try c.rig.bytesOf(&y);
            };
            const actual = try t.allocator.dupe(u8, got);
            defer t.allocator.free(actual);
            if (r == z.rows) try t.expectEqualSlices(u8, c.rig.outputBytes(), actual);
            try t.expectEqualSlices(u8, try c.baseline(&step, rows), actual);
        }
    }
}
