//! One token's routing kernels against the MLX ops they replace, and the prefetch against its own bytes.
//! copied_from: mlx-serve src/plugins/glm5_next/{decode_contract,contract}.zig at b41c29277 (trimmed).
const std = @import("std");
const t = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const kc = kit.testing.kernel_contract;
const metal = kc.metal;
const spec = kc.spec;
const dec = @import("one_row.zig");
const router = @import("router.zig");
const prefetch = @import("prefetch.zig");
const Array = mlx.mlx_array;

const Stage = enum { router1, route1, combine1 };
const Fault = enum { none, bias, high_id, reverse, skip_round };
const launches = [_]metal.Launch{
    .{ .name = "glm53tp_router1", .inputs = dec.router_inputs, .outputs = &.{"out"}, .source = dec.router_source, .tg_bytes = 0, .m1 = 32, .m2 = 32 },
    .{ .name = "glm53tp_route1", .inputs = dec.route_inputs, .outputs = dec.route_outputs, .source = dec.route_source, .tg_bytes = 0, .m1 = 32, .m2 = 32 },
    .{ .name = "glm53tp_combine1", .inputs = dec.combine_inputs, .outputs = &.{"out"}, .source = dec.combine_source, .tg_bytes = 0, .m1 = 128, .m2 = 128 },
};

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    stage: Stage,
    fault: Fault,
    z: spec.Shape = undefined,
    args: [3]Array = undefined,
    values: []f64 = &.{},

    pub fn deinit(c: *Case) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Case, z: spec.Shape) ?metal.Geometry {
        const n: c_int = @intCast(z.n);
        const k: c_int = @intCast(z.k);
        const grid: c_int = switch (c.stage) {
            .router1 => 32 * n,
            .route1 => 32,
            .combine1 => @divExact(n, 4),
        };
        const tg = if (c.stage == .combine1) @min(grid, 128) else 32;
        var geo = metal.Geometry{ .grid = .{ grid, 1, 1 }, .tg = .{ tg, 1, 1 } };
        switch (c.stage) {
            .router1 => {
                geo.out(&.{ @intCast(z.rows), n }, .float32);
                geo.int("WIDTH", k);
                geo.dtype("T", .bfloat16);
                geo.int("ROWS", z.rows);
                geo.int("EXPERTS", n);
            },
            .route1 => {
                geo.out(&.{ 1, k }, .uint32);
                geo.out(&.{ 1, k }, .float32);
                geo.int("EXPERTS", n);
                geo.int("TOP", k);
            },
            .combine1 => {
                geo.out(&.{ 1, n }, .bfloat16);
                geo.int("TOP", k);
            },
        }
        return geo;
    }
    pub fn prepare(c: *Case, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.z = z;
        const n: c_int = @intCast(z.n);
        const k: c_int = @intCast(z.k);
        const len = switch (c.stage) {
            .router1 => (z.n + z.rows) * z.k,
            .route1 => 2 * z.n,
            .combine1 => (z.k + 1) * z.n + z.k,
        };
        c.rig.a.free(c.values);
        c.values = &.{};
        c.values = try c.rig.a.alloc(f64, len);
        const v = c.values;
        var prng = std.Random.DefaultPrng.init(seed);
        for (v) |*x| x.* = prng.random().floatNorm(f32);
        switch (c.stage) {
            .router1 => {
                const w = v[z.rows * z.k ..];
                for (v[0 .. z.rows * z.k]) |*x| x.* = spec.roundTo(.bf16, x.*);
                if (fill == .stress) {
                    @memset(v[0 .. z.rows * z.k], 1);
                    @memset(w, 0);
                    w[0] = 4096;
                    w[1] = 1;
                } else if (fill == .nonfinite) {
                    w[0] = std.math.nan(f64);
                    w[z.k] = std.math.inf(f64);
                    w[2 * z.k] = -std.math.inf(f64);
                }
                c.args[0] = try c.rig.input(.bfloat16, &.{ @intCast(z.rows), k }, v[0 .. z.rows * z.k]);
                c.args[1] = try c.rig.input(.float32, &.{ n, k }, w);
            },
            .route1 => {
                const bias = v[z.n..];
                for (bias) |*x| x.* *= 0.02;
                if (fill == .stress or c.fault == .reverse) {
                    @memset(bias, 0);
                    @memset(v[0..z.n], if (fill == .stress) -1000 else -18);
                    v[0] = 0;
                    if (fill == .stress) v[1] = -10;
                } else if (fill == .nonfinite) {
                    v[0] = std.math.nan(f64);
                    v[1] = std.math.inf(f64);
                    v[2] = -std.math.inf(f64);
                } else if (c.fault == .high_id) @memset(v, 0);
                c.args[0] = try c.rig.input(.float32, &.{ 1, n }, v[0..z.n]);
                c.args[1] = try c.rig.input(.float32, &.{n}, bias);
                c.args[2] = try c.rig.scalar(2.5);
            },
            .combine1 => {
                const d = v[z.k..];
                if (fill == .stress) {
                    @memset(v[0..z.k], 1);
                    @memset(d, 0);
                    d[0] = 4096;
                    d[z.n] = 1;
                    d[7 * z.n] = -4096;
                } else if (fill == .nonfinite) {
                    d[0] = std.math.nan(f64);
                    d[1] = std.math.inf(f64);
                    d[2] = -std.math.inf(f64);
                }
                c.args[0] = try c.rig.input(.float32, &.{ k + 1, n }, d);
                c.args[1] = try c.rig.input(.float32, &.{ 1, k }, v[0..z.k]);
            },
        }
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Case) usize {
        return switch (c.stage) {
            .route1 => 2 * c.z.k,
            .router1 => c.z.rows * c.z.n,
            .combine1 => c.z.n,
        };
    }
    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        const z = c.z;
        const v = c.values;
        const d = v[if (c.stage == .router1) z.rows * z.k else z.k..];
        @memset(mag, 0);
        if (c.stage == .route1) {
            // Gate 4 selects 0.5, sigmoid(-10) and six zeros. Gate 1 uses MLX's stable NaN order.
            const small = 1 / (1 + @exp(@as(f64, 10)));
            for (0..z.k) |j| {
                want[j] = @floatFromInt(j);
                const score: f64 = if (j == 0) 0.5 else if (j == 1) small else 0;
                want[z.k + j] = score / (0.5 + small) * 2.5;
            }
            return;
        }
        for (want, mag, 0..) |*w, *m, i| {
            w.* = 0;
            for (0..z.k) |j| {
                const x = if (c.stage == .router1) d[(i % z.n) * z.k + j] else spec.roundTo(.bf16, d[j * z.n + i]);
                const term = x * v[(i / z.n) * z.k + j];
                w.* += term;
                m.* += @abs(term);
            }
            if (c.stage == .combine1) w.* = spec.roundTo(.bf16, w.*) + spec.roundTo(.bf16, d[z.k * z.n + i]);
        }
    }
    pub fn simulate(c: *Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        @memset(out, 0);
        switch (c.stage) {
            .router1 => out[0] = spec.sumIn(acc, order, &.{ 4096, 1 }),
            .combine1 => out[0] = spec.sumIn(acc, order, &.{ 4096, 1, 0, 0, 0, 0, 0, -4096 }),
            .route1 => {
                const scores = [_]f64{ 0.5, 1 / (1 + @exp(@as(f64, 10))), 0, 0, 0, 0, 0, 0 };
                const sum = spec.sumIn(acc, order, &scores);
                for (scores, 0..) |x, i| {
                    out[i] = @floatFromInt(i);
                    out[8 + i] = x / sum * 2.5;
                }
            },
        }
    }
    pub fn check(c: *Case, _: spec.Gate) !?[]const u8 {
        const got = c.rig.outputBytes();
        if (c.stage == .route1) return if (std.mem.eql(u8, got, try c.replaced())) null else "NaN selection differs from MLX";
        const buf = try c.rig.a.alloc(f64, c.count() * 2);
        defer c.rig.a.free(buf);
        const want = buf[0..c.count()];
        try c.reference(want, buf[c.count()..]);
        for (want, 0..) |v, i| {
            const x = spec.read(if (c.stage == .router1) .f32 else .bf16, got, i);
            if (spec.classOf(x) != spec.classOf(v)) return "nonfinite projection or combine class";
        }
        return null;
    }
    pub fn replaced(c: *Case) ![]const u8 {
        return c.bytes(false);
    }
    fn bytes(c: *Case, wrapper: bool) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const x = c.args[0];
        const w = c.args[1];
        const k: c_int = @intCast(c.z.k);
        switch (c.stage) {
            .router1 => {
                const wt = try g.transpose(w, &.{ 1, 0 });
                if (wrapper) return c.rig.bytesOf(&.{try dec.logits(&g, x, wt)});
                var rows: [16]Array = undefined;
                for (rows[0..c.z.rows], 0..) |*row, i| {
                    const r: c_int = @intCast(i);
                    row.* = try g.matmul(try g.astype(try g.sliceAxis(x, 0, r, r + 1), .float32), wt);
                }
                return c.rig.bytesOf(rows[0..c.z.rows]);
            },
            .route1 => {
                const sel = if (wrapper) try dec.choose(&g, x, w, k, 2.5) else try router.choose(&g, x, w, k, 2.5);
                if (c.fault == .none) return c.rig.bytesOf(&.{ sel.ids, sel.weights });
                const scores = try g.sigmoid(x);
                const picks = try g.takeAlong(if (c.fault == .bias) try g.add(scores, w) else scores, sel.ids, -1);
                const rev = try g.adopt(mlx.mlx_array_new_data(&[_]u32{ 7, 6, 5, 4, 3, 2, 1, 0 }, &.{ 1, 8 }, 2, .uint32));
                const terms = if (c.fault == .reverse) try g.takeAlong(picks, rev, -1) else picks;
                const denom = try g.addScalar(try g.sum(terms, -1, true), 1e-20);
                const weights = try g.mulScalar(try g.div(picks, denom), 2.5);
                const ids = if (c.fault == .high_id) try g.adopt(mlx.mlx_array_new_data(&[_]u32{ 287, 286, 285, 284, 283, 282, 281, 280 }, &.{ 1, 8 }, 2, .uint32)) else sel.ids;
                return c.rig.bytesOf(&.{ ids, weights });
            },
            .combine1 => {
                if (c.fault == .skip_round) {
                    const down = try g.astype(try g.astype(x, .bfloat16), .float32);
                    const products = try g.mul(try g.sliceAxis(down, 0, 0, k), try g.reshape(w, &.{ k, 1 }));
                    const y = try g.add(try g.sum(products, 0, true), try g.sliceAxis(down, 0, k, k + 1));
                    return c.rig.bytesOf(&.{try g.astype(y, .bfloat16)});
                }
                const out = if (wrapper) try dec.combine(&g, x, w) else try dec.combineOps(&g, x, w);
                return c.rig.bytesOf(&.{out});
            },
        }
    }
};

fn depth(z: spec.Shape) usize {
    return z.k;
}

fn register(set: *kc.Set) !void {
    inline for (.{ Stage.router1, Stage.route1, Stage.combine1 }) |stage| {
        const z: spec.Shape = switch (stage) {
            .router1 => .{ .rows = 1, .n = 288, .k = 4096 },
            .route1 => .{ .rows = 1, .n = 288, .k = 8 },
            .combine1 => .{ .rows = 1, .n = 4096, .k = 8 },
        };
        inline for (std.enums.values(Fault)) |fault| {
            if (fault != .none and stage != (if (fault == .skip_round) Stage.combine1 else Stage.route1)) continue;
            try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = &launches[@backingInt(stage)], .stage = stage, .fault = fault }, .{
                .name = "glm53_tp " ++ @tagName(stage) ++ if (fault == .none) "" else " " ++ @tagName(fault),
                .accum = .f32,
                .depth = depth,
                .out = if (stage == .combine1) .bf16 else .f32,
                .outs = if (stage == .route1) &.{ .{ .elem = .u32, .count = depth }, .{ .elem = .f32, .count = depth } } else &.{},
                .ops = if (stage == .route1) 4 else 0,
                .nan = if (stage == .route1) .{ .stated = "stable order with NaN keys last" } else .propagate,
                .replaces = "the MLX ops",
                .served = if (stage == .router1) &.{ z, .{ .rows = 3, .n = 288, .k = 4096 }, .{ .rows = 16, .n = 288, .k = 4096 } } else &.{z},
            }, if (fault == .none) null else .shapes);
        }
    }
}

test "glm53_tp: one token's routing kernels pass the kernel contract and catch four planted faults" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(3, tally.passed);
    try t.expectEqual(4, tally.caught);
    for (set.kernels.items) |kernel| {
        if (kernel.control != null) continue;
        const c: *Case = @ptrCast(@alignCast(kernel.ctx));
        try t.expect(try c.prepare(kernel.spec.served[0], .random, 11));
        try c.run();
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.bytes(true));
    }
}

fn compareRoute(rig: *metal.Rig, logits: []const f32, bias: []const f32, k: c_int) !void {
    rig.reset();
    var g = Graph.init(t.allocator, rig.stream());
    defer g.deinit();
    const x = try rig.inputRaw(.float32, &.{ 1, @intCast(logits.len) }, std.mem.sliceAsBytes(logits));
    const b = try rig.inputRaw(.float32, &.{@intCast(bias.len)}, std.mem.sliceAsBytes(bias));
    const ref = try router.choose(&g, x, b, k, 2.5);
    const got = try dec.choose(&g, x, b, k, 2.5);
    const want = try t.allocator.dupe(u8, try rig.bytesOf(&.{ ref.ids, ref.weights }));
    defer t.allocator.free(want);
    try t.expectEqualSlices(u8, want, try rig.bytesOf(&.{ got.ids, got.weights }));
}

test "glm53_tp: route1 preserves score bits and stable order through ties and nonfinite keys" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(12345);
    var x: [288]f32 = undefined;
    var bias: [288]f32 = undefined;
    for (0..16) |_| {
        for (&x, &bias) |*v, *b| {
            v.* = prng.random().floatNorm(f32) * 3;
            b.* = prng.random().floatNorm(f32) * 0.02;
        }
        try compareRoute(&rig, &x, &bias, 8);
    }
    @memset(&bias, 0);
    @memset(&x, 0);
    try compareRoute(&rig, &x, &bias, 8);
    for (&x, 0..) |*v, i| if (i % 2 == 0) {
        v.* = -0.0;
    };
    try compareRoute(&rig, &x, &bias, 8);
    for (0..7) |i| x[287 - i * 32] = 100;
    try compareRoute(&rig, &x, &bias, 8);
    x[0] = std.math.nan(f32);
    x[1] = -std.math.inf(f32);
    x[2] = std.math.inf(f32);
    bias[287] = std.math.nan(f32);
    try compareRoute(&rig, &x, &bias, 8);
    @memset(&bias, 0);
    @memset(&x, -1000);
    try compareRoute(&rig, &x, &bias, 8);
    @memset(&x, std.math.nan(f32));
    x[250] = -10;
    bias[250] = -std.math.inf(f32);
    try compareRoute(&rig, &x, &bias, 8);
    try compareRoute(&rig, &.{ -12, 0, 3 }, &.{ 0.2, 0, -0.1 }, 2);
}

test "glm53_tp: router1 matches every MLX column for random and signed zero rows" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(476);
    const mat = try t.allocator.alloc(f32, 4096 * 288);
    defer t.allocator.free(mat);
    for (mat) |*v| v.* = prng.random().floatNorm(f32);
    const w = try rig.inputRaw(.float32, &.{ 288, 4096 }, std.mem.sliceAsBytes(mat));
    var x: [4096]f32 = undefined;
    for (0..5) |run| {
        for (&x, 0..) |*v, i| v.* = if (run != 0) prng.random().floatNorm(f32) else if (i % 2 == 0) -0.0 else 0.0;
        var g = Graph.init(t.allocator, rig.stream());
        defer g.deinit();
        const row = try rig.inputRaw(.float32, &.{ 1, 4096 }, std.mem.sliceAsBytes(&x));
        const wt = try g.transpose(w, &.{ 1, 0 });
        for ([_]mlx.mlx_dtype{ .float32, .bfloat16 }) |dt| {
            const input = try g.astype(row, dt);
            const ref = try g.matmul(try g.astype(input, .float32), wt);
            const got = try dec.logits(&g, input, wt);
            const want = try t.allocator.dupe(u8, try rig.bytesOf(&.{ref}));
            defer t.allocator.free(want);
            try t.expectEqualSlices(u8, want, try rig.bytesOf(&.{got}));
        }
    }
}

test "glm53_tp: combine1 rounds the routed sum before adding the shared row" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var rig = metal.Rig.init(t.allocator);
    defer rig.deinit();
    var g = Graph.init(t.allocator, rig.stream());
    defer g.deinit();
    var data: [9 * 4096]f32 = @splat(0);
    data[0] = 1;
    data[4096] = 0x1p-8;
    data[8 * 4096] = -1;
    // At column 1 cancellation exposes the product's last bit if it contracts into the add.
    data[1] = -1.0078125;
    data[2 * 4096 + 1] = 1.0078125;
    var weights: [8]f32 = @splat(1);
    weights[2] += 0x1p-23;
    const d = try rig.inputRaw(.float32, &.{ 9, 4096 }, std.mem.sliceAsBytes(&data));
    const w = try rig.inputRaw(.float32, &.{ 1, 8 }, std.mem.sliceAsBytes(&weights));
    const ref = try dec.combineOps(&g, d, w);
    const got = try dec.combine(&g, d, w);
    const want = try t.allocator.dupe(u8, try rig.bytesOf(&.{ref}));
    defer t.allocator.free(want);
    try t.expectEqualSlices(u8, want, try rig.bytesOf(&.{got}));
    try t.expectEqual(0, spec.read(.bf16, want, 0));
    try t.expectEqual(0x1p-8, data[0] + data[4096] + data[8 * 4096]);
    try t.expectEqual(0x1p-23, spec.read(.bf16, want, 1));
    const fused = @mulAdd(f32, data[2 * 4096 + 1], weights[2], data[1]);
    try t.expect(spec.roundTo(.bf16, fused) != spec.read(.bf16, want, 1));
}

test "glm53_tp: router rows match serial logits and catch a shifted row" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &launches[0], .stage = .router1, .fault = .none };
    defer c.deinit();
    for (2..17) |n| {
        try t.expect(try c.prepare(.{ .rows = n, .n = 288, .k = 4096 }, .random, n));
        var g = Graph.init(t.allocator, c.rig.stream());
        defer g.deinit();
        const wt = try g.transpose(c.args[1], &.{ 1, 0 });
        const got = try dec.logits(&g, c.args[0], wt);
        const bytes = try t.allocator.dupe(u8, try c.rig.bytesOf(&.{got}));
        defer t.allocator.free(bytes);
        try t.expectEqual(n * 288 * 4, bytes.len);
        for (0..n) |i| {
            const r: c_int = @intCast(i);
            const ref = try dec.logits(&g, try g.sliceAxis(c.args[0], 0, r, r + 1), wt);
            const want = try c.rig.bytesOf(&.{ref});
            try t.expectEqualSlices(u8, want, bytes[i * want.len ..][0..want.len]);
            if (i > 0) try t.expect(!std.mem.eql(u8, want, bytes[0..want.len]));
        }
    }
}

const read_launch = metal.Launch{
    .name = "glm53tp_kda_prefetch",
    .inputs = prefetch.inputs,
    .outputs = prefetch.outputs,
    .source = prefetch.source,
    .contiguous = false,
    .tg_bytes = 32,
    .m1 = 256,
    .m2 = 256,
};

const Read = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &read_launch,
    z: spec.Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    expected: []u32 = &.{},
    control: bool,

    pub fn deinit(c: *Read) void {
        c.rig.a.free(c.expected);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Read, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0) return null;
        const groups: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ groups * 256, 1, 1 }, .tg = .{ 256, 1, 1 }, .poison = 0 };
        g.out(&.{groups}, .uint32);
        return g;
    }
    pub fn prepare(c: *Read, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.expected);
        c.expected = &.{};
        c.expected = try c.rig.a.alloc(u32, z.rows);
        const words = try c.rig.a.alloc(u32, z.rows * 16384);
        defer c.rig.a.free(words);
        var rng = std.Random.DefaultPrng.init(seed);
        rng.random().bytes(std.mem.sliceAsBytes(words));
        if (fill == .nonfinite) words[0..2].* = .{ 0x7fc07f80, 0xff807fc1 };
        for (c.expected, 0..) |*sum, i| {
            sum.* = 0;
            for (words[i * 16384 ..][0..16384]) |word| sum.* +%= word;
        }
        if (c.control and fill == .random) words[words.len - 1] ^= 1;
        c.args = .{
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows * 8), 4096 }, std.mem.sliceAsBytes(words)),
            try c.rig.input(.float32, &.{8}, &@as([8]f64, @splat(1))),
        };
        return true;
    }
    pub fn run(c: *Read) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Read) usize {
        return c.expected.len;
    }
    pub fn reference(c: *const Read, want: []f64, mag: []f64) !void {
        for (want, c.expected) |*v, w| v.* = @floatFromInt(w);
        @memset(mag, 0);
    }
    pub fn check(c: *Read, _: spec.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.expected))) null else "64 KiB checksum differs";
    }
};

test "glm53_tp: the prefetch sums every word of its groups and catches one altered in the last" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    inline for (.{ false, true }) |control| {
        try set.add(Read, .{ .rig = metal.Rig.init(set.a), .control = control }, .{
            .name = "glm53_tp KDA prefetch" ++ if (control) " altered tail" else "",
            .accum = .none,
            .depth = depth,
            .out = .u32,
            .nan = .{ .stated = "read BF16 payloads as raw words" },
            .served = &.{ .{ .rows = 1, .n = 1, .k = 16384 }, .{ .rows = 384, .n = 1, .k = 16384 } },
        }, if (control) .shapes else null);
    }
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(1, tally.caught);
    const c: *Read = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    for (set.kernels.items[0].spec.served) |z| {
        try t.expect(try c.prepare(z, .random, 7));
        try c.run();
        const out = try prefetch.read(c.rig.stream(), c.args[0], c.args[1], @intCast(z.rows));
        defer _ = mlx.mlx_array_free(out);
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
    }
}
