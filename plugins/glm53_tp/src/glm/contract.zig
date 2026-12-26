//! Contracts of the layer loop's own kernels: the fused hyper-connection step, the prompt router, the sparse attention's
//! pool selection and the routed experts' weighted sum.
//! copied_from: mlx-serve src/plugins/glm5_next/{mhc_contract,router_contract,dsa_select_contract,contract}.zig at
//! b41c29277 (trimmed).
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Graph = ops.Graph;
const kc = kit.testing.kernel_contract;
const spec = kc.spec;
const metal = kc.metal;
const hc = @import("glm5_next.zig");
const router = @import("router.zig");
const combine = @import("combine.zig");
const Array = mlx.mlx_array;
const t = std.testing;

const mixes_launch = metal.Launch{
    .name = "glm53tp_hc_expand_mixes",
    .inputs = hc.fused_inputs,
    .outputs = hc.fused_outputs,
    .source = hc.MIXES_SOURCE,
    .header = hc.FUSED_HEADER,
    .tg_bytes = (8 * 8 * 24 + 8 * 32 + 8) * 4,
    .m1 = 256,
    .m2 = 256,
};

fn streamCount(z: spec.Shape) usize {
    return z.rows * z.k;
}

fn mixCount(z: spec.Shape) usize {
    return z.rows * z.n;
}

const Mixes = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &mixes_launch,
    control: bool,
    z: spec.Shape = undefined,
    args: [7]Array = undefined,
    eps: f32 = undefined,
    values: []f64 = &.{},

    pub fn deinit(c: *Mixes) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Mixes, z: spec.Shape) ?metal.Geometry {
        if (z.n != 24 or z.k % 64 != 0) return null;
        const rows: c_int = @intCast(z.rows);
        const d: c_int = @intCast(z.k / 4);
        var g = metal.Geometry{ .grid = .{ hc.mixesGroups(rows) * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, rows, 24 }, .float32);
        g.out(&.{ 1, rows, 4, d }, .bfloat16);
        g.dtype("T", .bfloat16);
        g.int("HC", 4);
        g.int("D", d);
        g.int("SG", 8);
        g.dtype("X", .float32);
        g.int("PLANT", @intFromBool(c.control));
        return g;
    }
    fn parts(c: *const Mixes) [5][]f64 {
        const rows = c.z.rows;
        const stream = c.values[0..streamCount(c.z)];
        const x = c.values[stream.len..][0 .. stream.len / 4];
        const gates = c.values[stream.len + x.len ..];
        return .{ stream, x, gates[0 .. rows * 4], gates[rows * 4 .. rows * 20], gates[rows * 20 ..] };
    }
    pub fn prepare(c: *Mixes, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.values);
        c.values = &.{};
        c.values = try c.rig.a.alloc(f64, streamCount(z) * 5 / 4 + z.rows * 20 + z.n * z.k);
        const res, const x, const post, const comb, const weights = c.parts();
        var rng = std.Random.DefaultPrng.init(seed);
        for (c.values) |*v| v.* = rng.random().floatNorm(f32);
        for (res) |*v| v.* = spec.roundTo(.bf16, v.*);
        c.eps = 1e-5;
        if (fill == .stress) {
            @memset(res, 0);
            @memset(x, 1);
            @memset(post, 1);
            @memset(weights, 0);
            for (0..z.n) |i| {
                weights[i * z.k] = 4096;
                weights[i * z.k + 1] = 1;
                weights[(i + 1) * z.k - 1] = -4096;
            }
            c.eps = 0;
        } else if (fill == .nonfinite) {
            x[0] = std.math.nan(f64);
            x[z.k / 4] = std.math.inf(f64);
            x[z.k / 2] = -std.math.inf(f64);
        }
        const rows: c_int = @intCast(z.rows);
        const d: c_int = @intCast(z.k / 4);
        c.args = .{
            try c.rig.input(.bfloat16, &.{ 1, rows, 4, d }, res),
            try c.rig.input(.float32, &.{ 24, 4 * d }, weights),
            try c.rig.inputRaw(.int32, &.{}, std.mem.asBytes(&rows)),
            try c.rig.input(.float32, &.{1}, &.{c.eps}),
            try c.rig.input(.float32, &.{ 1, rows, d }, x),
            try c.rig.input(.float32, &.{ 1, rows, 4 }, post),
            try c.rig.input(.float32, &.{ 1, rows, 4, 4 }, comb),
        };
        return true;
    }
    pub fn run(c: *Mixes) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Mixes) usize {
        return streamCount(c.z) + mixCount(c.z);
    }
    pub fn reference(c: *const Mixes, want: []f64, mag: []f64) !void {
        const z = c.z;
        const d = z.k / 4;
        const res, const x, const post, const comb, const weights = c.parts();
        const stream = want[mixCount(z)..];
        for (0..z.rows) |r| {
            const row = stream[r * z.k ..][0..z.k];
            var ss: f64 = 0;
            for (row, 0..) |*v, i| {
                const col = i % d;
                const h = i / d;
                var e: f64 = 0;
                for (0..4) |j| e += comb[16 * r + 4 * j + h] * res[r * z.k + j * d + col];
                v.* = spec.roundTo(.bf16, e + post[r * 4 + h] * spec.roundTo(.bf16, x[r * d + col]));
                ss += v.* * v.*;
            }
            for (want[r * z.n ..][0..z.n], 0..) |*m, i| {
                var dot: f64 = 0;
                for (row, weights[i * z.k ..][0..z.k]) |v, w| dot += v * w;
                m.* = dot / @sqrt(ss / @as(f64, @floatFromInt(z.k)) + c.eps);
            }
        }
        for (mag, want) |*v, w| v.* = @abs(w);
    }
    pub fn simulate(c: *const Mixes, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const dot = spec.sumIn(acc, order, c.parts()[4][0..c.z.k]);
        @memset(out[0..mixCount(c.z)], dot);
        @memset(out[mixCount(c.z)..], 1);
    }
    fn collapsed(c: *const Mixes) hc.Collapsed {
        return .{ .x = c.args[4], .post = c.args[5], .comb = c.args[6] };
    }
    pub fn replaced(c: *Mixes) ![]const u8 {
        const s = c.rig.stream();
        const stream = try hc.expand(s, c.args[4], c.args[0], &c.collapsed());
        defer _ = mlx.mlx_array_free(stream);
        const m = try hc.mixes(s, stream, c.args[1], c.eps);
        defer _ = mlx.mlx_array_free(m);
        return c.rig.bytesOf(&.{ m, stream });
    }
};

fn mixDepth(z: spec.Shape) usize {
    return z.k + 5;
}

fn registerMixes(set: *kc.Set) !void {
    inline for (.{ false, true }) |control| {
        try set.add(Mixes, .{ .rig = metal.Rig.init(set.a), .control = control }, .{
            .name = "glm53_tp fused hyper-connections" ++ if (control) " unrounded mixes" else "",
            .accum = .f32,
            .depth = mixDepth,
            .ops = 4,
            .out = .f32,
            .outs = &.{ .{ .elem = .f32, .count = mixCount }, .{ .elem = .bf16, .count = streamCount } },
            .replaces = "expand then pair mixes",
            .tiles = .{ .{ .size = 8, .min = 17 }, .{}, .{} },
            .served = &.{ .{ .rows = 17, .n = 24, .k = 512 }, .{ .rows = 32, .n = 24, .k = 16384 } },
        }, if (control) .shapes else null);
    }
}

test "glm53_tp: the fused hyper-connection step matches expand then mixes, and its control does not" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerMixes(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(1, tally.caught);
    const c: *Mixes = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    const s = c.rig.stream();
    for (set.kernels.items[0].spec.served) |z| {
        try t.expect(try c.prepare(z, .random, 77));
        try c.run();
        const got = try hc.expandMixes(s, c.args[4], c.args[0], &c.collapsed(), c.args[1], c.eps);
        defer _ = mlx.mlx_array_free(got.stream);
        defer _ = mlx.mlx_array_free(got.mixes);
        try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{ got.mixes, got.stream }));
    }
    for ([_]c_int{ 4096, 8192 }) |rows| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            var g = Graph.init(t.allocator, s);
            defer g.deinit();
            const res = try repeatRows(&g, c.args[0], rows);
            const x = try g.astype(try repeatRows(&g, c.args[4], rows), dt);
            const gates = hc.Collapsed{ .x = x, .post = try repeatRows(&g, c.args[5], rows), .comb = try repeatRows(&g, c.args[6], rows) };
            const old = try g.adopt(try hc.expand(s, x, res, &gates));
            const want = try g.adopt(try hc.mixes(s, old, c.args[1], c.eps));
            const got = try hc.expandMixes(s, x, res, &gates, c.args[1], c.eps);
            try ops.expectBitEqual(try g.adopt(got.stream), old);
            try ops.expectBitEqual(try g.adopt(got.mixes), want);
        }
    }
}

fn repeatRows(g: *Graph, a: Array, rows: c_int) !Array {
    const sh = mlx.getShape(a);
    var dims: [4]c_int = undefined;
    @memcpy(dims[0..sh.len], sh);
    dims[0] = @divTrunc(rows + sh[1] - 1, sh[1]);
    const v = try g.broadcast(a, dims[0..sh.len]);
    dims[1] *= dims[0];
    dims[0] = 1;
    return g.sliceAxis(try g.reshape(v, dims[0..sh.len]), 1, 0, rows);
}

fn stageLaunch(comptime stage: router.Stage, bytes: u32) metal.Launch {
    return .{ .name = stage.name, .inputs = stage.inputs, .outputs = stage.outputs, .source = stage.body, .header = stage.header, .tg_bytes = bytes, .offline = false, .min_gen = 17 };
}

const select_launch = stageLaunch(router.route, 16 * 288 * 4);
const table_launch = stageLaunch(router.table, 288 * 4);
const place_launch = stageLaunch(router.place, 0);

fn routeSlots(z: spec.Shape) usize {
    return z.rows * 8;
}

fn masks(z: spec.Shape) usize {
    return z.rows * 9;
}

const Route = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &select_launch,
    wrong_tie: bool,
    z: spec.Shape = undefined,
    args: [4]Array = undefined,

    pub fn deinit(c: *Route) void {
        c.rig.deinit();
    }
    pub fn geometry(c: *const Route, z: spec.Shape) ?metal.Geometry {
        const n: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ @divTrunc(n + 15, 16) * 288, 1, 1 }, .tg = .{ 288, 1, 1 } };
        g.out(&.{ n, 8 }, .uint32);
        g.out(&.{ n, 8 }, .float32);
        g.out(&.{ 9, n }, .uint32);
        g.flag("WRONG_TIE", c.wrong_tie);
        return g;
    }
    pub fn prepare(c: *Route, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.z = z;
        const x = try c.rig.a.alloc(u16, z.rows * 4096);
        defer c.rig.a.free(x);
        const w = try c.rig.a.alloc(u16, 288 * 4096);
        defer c.rig.a.free(w);
        var bias: [288]f32 = @splat(0);
        if (fill == .stress) {
            @memset(x, spec.toBf16(1));
            @memset(w, 0);
            w[0] = spec.toBf16(4096);
            w[1] = spec.toBf16(1);
            w[2] = spec.toBf16(-4096);
        } else {
            var prng = std.Random.DefaultPrng.init(seed);
            const r = prng.random();
            for (x) |*v| v.* = spec.toBf16(r.floatNorm(f32));
            for (w) |*v| v.* = spec.toBf16(r.floatNorm(f32) / 64);
            @memset(x[0..4096], 0);
            if (fill == .nonfinite) {
                x[4096] = spec.toBf16(std.math.nan(f32));
                x[8192] = spec.toBf16(std.math.inf(f32));
                x[12288] = spec.toBf16(-std.math.inf(f32));
                bias[0] = std.math.nan(f32);
                bias[1] = -std.math.inf(f32);
            }
        }
        c.args = .{
            try c.rig.inputRaw(.bfloat16, &.{ @intCast(z.rows), 4096 }, std.mem.sliceAsBytes(x)),
            try c.rig.inputRaw(.bfloat16, &.{ 288, 4096 }, std.mem.sliceAsBytes(w)),
            try c.rig.inputRaw(.float32, &.{288}, std.mem.asBytes(&bias)),
            try c.rig.input(.float32, &.{2}, &.{ 2.5, router.eps }),
        };
        return true;
    }
    pub fn run(c: *Route) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn count(c: *const Route) usize {
        return 25 * c.z.rows;
    }
    pub fn replaced(c: *Route) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const wide = try g.transpose(try g.astype(c.args[1], .float32), &.{ 1, 0 });
        const r = try router.stock(&g, c.args[0], wide, c.args[2], 8, 2.5);
        const ids = try g.contiguous(r.ids);
        try mlx.check(mlx.mlx_array_eval(ids));
        const values = mlx.mlx_array_data_uint32(ids) orelse return error.NoData;
        const mask = try c.rig.a.alloc(u32, c.z.rows * 9);
        defer c.rig.a.free(mask);
        @memset(mask, 0);
        for (values[0..routeSlots(c.z)], 0..) |e, i| mask[(e / 32) * c.z.rows + i / 8] |= @as(u32, 1) << @truncate(e);
        const bits = try g.adopt(mlx.mlx_array_new_data(mask.ptr, &.{ 9, @intCast(c.z.rows) }, 2, .uint32));
        return c.rig.bytesOf(&.{ ids, r.weights, bits });
    }
    pub fn check(c: *Route, _: spec.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, c.rig.outputBytes(), try c.replaced())) return "NaN selection, weights or masks differ from MLX";
        return null;
    }
    pub fn reference(c: *Route, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try c.simulate(.none, .sequential, want);
    }
    // Only the first dot is nonzero. Its cancellation changes the first weight at lower precision.
    pub fn simulate(c: *Route, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        var terms: [4096]f64 = @splat(0);
        terms[0..3].* = .{ 4096, 1, -4096 };
        const score = 1 / (1 + @exp(-spec.sumIn(acc, order, &terms)));
        const n = routeSlots(c.z);
        for (0..n) |i| {
            out[i] = @floatFromInt(i % 8);
            out[n + i] = (if (i % 8 == 0) score else 0.5) / (score + 3.5) * 2.5;
        }
        @memset(out[2 * n ..], 0);
        @memset(out[2 * n ..][0..c.z.rows], 255);
    }
};

const Buckets = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    z: spec.Shape = undefined,
    args: [4]Array = undefined,
    expected: []u32 = &.{},

    pub fn deinit(c: *Buckets) void {
        c.rig.a.free(c.expected);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Buckets, z: spec.Shape) ?metal.Geometry {
        const n: c_int = @intCast(z.rows);
        if (c.launch == &place_launch) {
            var g = metal.Geometry{ .grid = .{ n * 8, 1, 1 }, .tg = .{ 128, 1, 1 } };
            g.out(&.{n * 8}, .uint32);
            return g;
        }
        var g = metal.Geometry{ .grid = .{ 288, 1, 1 }, .tg = .{ 288, 1, 1 } };
        for (0..2) |_| g.out(&.{ 288, @divTrunc(n + 31, 32) }, .uint32);
        for (0..2) |_| g.out(&.{289}, .int32);
        g.int("TILE", z.k);
        return g;
    }
    pub fn prepare(c: *Buckets, z: spec.Shape, _: spec.Fill, seed: u64) !bool {
        c.rig.reset();
        c.z = z;
        const n = z.rows;
        const nb = (n + 31) / 32;
        var arena = std.heap.ArenaAllocator.init(c.rig.a);
        defer arena.deinit();
        const a = arena.allocator();
        const ids = try a.alloc(u32, n * 8);
        const mask = try a.alloc(u32, 9 * n);
        @memset(mask, 0);
        const data = try a.alloc(u32, 2 * nb * 288 + 2 * 289);
        @memset(data, 0);
        const bits = data[0 .. 288 * nb];
        const before = data[bits.len..][0..bits.len];
        const offs = data[2 * bits.len ..][0..289];
        const tiles = data[2 * bits.len + 289 ..];
        var prng = std.Random.DefaultPrng.init(seed);
        for (0..n) |r| {
            const start = prng.random().uintLessThan(u32, 287);
            for (0..8) |j| {
                const e = if (j == 0) 287 else (start + @as(u32, @intCast(j))) % 287;
                ids[r * 8 + j] = e;
                mask[e / 32 * n + r] |= @as(u32, 1) << @truncate(e);
                bits[e * nb + r / 32] |= @as(u32, 1) << @truncate(r);
                offs[e + 1] += 1;
            }
        }
        for (0..288) |e| {
            var total: u32 = 0;
            for (0..nb) |b| {
                before[e * nb + b] = total;
                total += @popCount(bits[e * nb + b]);
            }
            const len = offs[e + 1];
            tiles[e + 1] = tiles[e] + @as(u32, @intCast((len + z.k - 1) / z.k));
            offs[e + 1] += offs[e];
        }
        c.rig.a.free(c.expected);
        c.expected = &.{};
        if (c.launch == &table_launch) {
            c.args[0] = try c.rig.inputRaw(.uint32, &.{ 9, @intCast(n) }, std.mem.sliceAsBytes(mask));
            c.expected = try c.rig.a.dupe(u32, data);
        } else {
            const shape = [_]c_int{ 288, @intCast(nb) };
            c.args = .{
                try c.rig.inputRaw(.uint32, &.{ @intCast(n), 8 }, std.mem.sliceAsBytes(ids)),
                try c.rig.inputRaw(.uint32, &shape, std.mem.sliceAsBytes(bits)),
                try c.rig.inputRaw(.uint32, &shape, std.mem.sliceAsBytes(before)),
                try c.rig.inputRaw(.int32, &.{289}, std.mem.sliceAsBytes(offs)),
            };
            c.expected = try c.rig.a.alloc(u32, ids.len);
            for (ids, 0..) |e, slot| {
                c.expected[offs[e]] = @intCast(slot);
                offs[e] += 1;
            }
        }
        return true;
    }
    pub fn run(c: *Buckets) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, c.args[0..c.launch.inputs.len]);
    }
    pub fn count(c: *const Buckets) usize {
        return c.expected.len;
    }
    pub fn reference(c: *Buckets, want: []f64, mag: []f64) !void {
        for (want, c.expected) |*v, e| v.* = @floatFromInt(e);
        @memset(mag, 0);
    }
    pub fn check(c: *Buckets, _: spec.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, c.rig.outputBytes(), std.mem.sliceAsBytes(c.expected))) return "stable expert buckets differ";
        return null;
    }
};

fn routeDepth(z: spec.Shape) usize {
    return z.k + 8;
}

fn registerRoute(set: *kc.Set) !void {
    inline for (.{ false, true }) |wrong| {
        try set.add(Route, .{ .rig = metal.Rig.init(set.a), .wrong_tie = wrong }, .{
            .name = "glm53_tp route selection" ++ if (wrong) " upper lane" else "",
            .nax = true,
            .accum = .f32,
            .ops = 16,
            .depth = routeDepth,
            .out = .u32,
            .outs = &.{ .{ .elem = .u32, .count = routeSlots }, .{ .elem = .f32, .count = routeSlots }, .{ .elem = .u32, .count = masks } },
            .nan = .{ .stated = "NaNs sort after all numeric keys, with equal keys in expert order" },
            .replaces = "MLX sigmoid, biased argsort and normalization",
            .tiles = .{ .{ .size = 16 }, .{}, .{} },
            .served = &.{ .{ .rows = 17, .n = 288, .k = 4096 }, .{ .rows = 35, .n = 288, .k = 4096 } },
        }, if (wrong) .shapes else null);
    }
    inline for (.{ &table_launch, &place_launch }) |l| {
        try set.add(Buckets, .{ .rig = metal.Rig.init(set.a), .launch = l }, .{
            .name = "glm53_tp " ++ l.name,
            .nax = true,
            .accum = .none,
            .depth = routeDepth,
            .out = .u32,
            .nan = .{ .stated = "integer masks and slot indices" },
            .tiles = .{ .{ .size = 32 }, .{}, .{} },
            .served = &.{ .{ .rows = 35, .n = 288, .k = 16 }, .{ .rows = 2049, .n = 288, .k = 32 }, .{ .rows = 8192, .n = 288, .k = 32 } },
        }, null);
    }
}

test "glm53_tp: route selection, table and place pass the kernel contract and catch reversed ties" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    if (!kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerRoute(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 992, &tally);
    try t.expectEqual(3, tally.passed);
    try t.expectEqual(1, tally.caught);
}

fn fillScores(scores: []f32, pools: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(std.mem.sliceAsBytes(scores));
    for (0..scores.len / pools) |r| {
        const row = scores[r * pools ..][0..pools];
        for (row, 0..) |*x, i| {
            const random: f32 = @floatFromInt(@as(i32, @bitCast(x.*)) >> 8);
            x.* = switch (r) {
                0 => if (i == pools - 1) 2 else 1,
                1 => if (i == pools - 1) @bitCast(@as(u32, 0x3f800001)) else 1,
                2 => if (i == 0) std.math.nan(f32) else if (i == 1) -std.math.inf(f32) else random,
                3 => if (i < 9) std.math.inf(f32) else if (i % 2 == 0) std.math.nan(f32) else -std.math.nan(f32),
                4 => 7,
                5...9 => if (i < ([_]usize{ 0, 1, 511, 512, 513 })[r - 5]) random else -1e30,
                10 => if (i % 2 == 0) -0.0 else 0.0,
                11 => random,
                else => if (i % 10 == 0) 0 else random,
            };
        }
    }
}

const pools_launch = metal.Launch{
    .name = "glm53tp_dsa_select",
    .inputs = &.{ "scores", "dims" },
    .outputs = &.{"out"},
    .source = hc.select_source,
    .header = hc.select_header,
    .tg_bytes = (256 + 3 + 8 + 8) * 4,
    .m1 = 256,
    .m2 = 256,
};

const Pools = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &pools_launch,
    plant: enum { none, extra_tie, skip_byte },
    z: spec.Shape = undefined,
    args: [2]mlx.mlx_array = undefined,
    scores: []f32 = &.{},

    pub fn deinit(c: *Pools) void {
        c.rig.a.free(c.scores);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Pools, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0 or z.k != 512 or z.n <= z.k) return null;
        const rows: c_int = @intCast(z.rows);
        var g = metal.Geometry{ .grid = .{ rows * 256, 1, 1 }, .tg = .{ 256, 1, 1 } };
        g.out(&.{ 1, rows, 512 }, .int32);
        g.flag("EXTRA_TIE", c.plant == .extra_tie);
        g.int("PASSES", if (c.plant == .skip_byte) @as(u32, 3) else 4);
        return g;
    }
    pub fn prepare(c: *Pools, z: spec.Shape, _: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.scores);
        c.scores = &.{};
        c.scores = try c.rig.a.alloc(f32, z.rows * z.n);
        fillScores(c.scores, z.n, seed);
        c.args = .{
            try c.rig.inputRaw(.float32, &.{ 1, @intCast(z.rows), @intCast(z.n) }, std.mem.sliceAsBytes(c.scores)),
            try c.rig.input(.int32, &.{1}, &.{@floatFromInt(z.n)}),
        };
        return true;
    }
    pub fn count(c: *const Pools) usize {
        return c.z.rows * 512;
    }
    pub fn run(c: *Pools) !void {
        try c.rig.launch(c.launch, c.geometry(c.z).?, &c.args);
    }
    pub fn replaced(c: *Pools) ![]const u8 {
        const ids = try hc.sortPools(c.rig.stream(), c.args[0], 512);
        defer _ = mlx.mlx_array_free(ids);
        return c.rig.bytesOf(&.{ids});
    }
    fn higher(row: []const f32, a: u32, b: u32) bool {
        const x: f64 = row[a];
        const y: f64 = row[b];
        if (std.math.isNan(x)) return std.math.isNan(y) and a < b;
        return std.math.isNan(y) or x > y or (x == y and a < b);
    }
    pub fn reference(c: *Pools, want: []f64, mag: []f64) !void {
        const ids = try c.rig.a.alloc(u32, c.z.n);
        defer c.rig.a.free(ids);
        @memset(mag, 0);
        for (0..c.z.rows) |r| {
            for (ids, 0..) |*id, i| id.* = @intCast(i);
            std.mem.sortUnstable(u32, ids, c.scores[r * ids.len ..], higher);
            std.mem.sortUnstable(u32, ids[0..512], {}, std.sort.asc(u32));
            for (ids[0..512], want[r * 512 ..][0..512]) |id, *v| v.* = @floatFromInt(id);
        }
    }
    pub fn check(c: *Pools, _: spec.Gate) !?[]const u8 {
        const buf = try c.rig.a.alloc(f64, 2 * c.count());
        defer c.rig.a.free(buf);
        try c.reference(buf[0..c.count()], buf[c.count()..]);
        for (buf[0..c.count()], 0..) |v, i| {
            if (v != spec.read(.u32, c.rig.outputBytes(), i)) return "pool order differs from score descending, NaNs last, lower ID first";
        }
        return null;
    }
};

fn noDepth(_: spec.Shape) usize {
    return 0;
}

fn registerPools(set: *kc.Set) !void {
    inline for (std.enums.values(@FieldType(Pools, "plant"))) |plant| {
        try set.add(Pools, .{ .rig = metal.Rig.init(set.a), .plant = plant }, .{
            .name = "glm53_tp pool selection " ++ @tagName(plant),
            .accum = .none,
            .depth = noDepth,
            .out = .u32,
            .nan = .{ .stated = "NaNs follow all numeric scores, ties use the lower pool ID" },
            .replaces = "negative, argpartition, slice, cast and ID sort",
            .tiles = .{ .{}, .{ .size = 1024, .min = 513 }, .{} },
            .served = &.{ .{ .rows = 17, .n = 513, .k = 512 }, .{ .rows = 35, .n = 2049, .k = 512 } },
        }, if (plant == .none) null else .shapes);
    }
}

test "glm53_tp: the pool contract permits the eight-row nonfinite check" {
    const c = Pools{ .rig = metal.Rig.init(t.allocator), .plant = .none };
    try t.expect(c.geometry(.{ .rows = 8, .n = 513, .k = 512 }) != null);
    try t.expect(c.geometry(.{ .rows = 17, .n = 512, .k = 512 }) == null);
    var scores: [8 * 513]f32 = undefined;
    fillScores(&scores, 513, 7);
    try t.expect(std.math.isNan(scores[2 * 513]));
    try t.expectEqual(-std.math.inf(f32), scores[2 * 513 + 1]);
    try t.expectEqual(std.math.inf(f32), scores[3 * 513]);
}

test "glm53_tp: the pool contract catches an extra tie and a missing histogram pass" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerPools(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 53, &tally);
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        const c: *Pools = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |z| {
            try t.expect(try c.prepare(z, .random, 7));
            try c.run();
            const out = try hc.selectPools(c.rig.stream(), c.args[0]);
            defer _ = mlx.mlx_array_free(out);
            try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
        }
    }
}

test "glm53_tp: pool selection matches partition bytes at every pool and query width" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const pending = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(pending);
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]usize{ 513, 1024, 2047, 2048, 2049, 8190, 16384, 65536 }) |pools| {
        for ([_]usize{ 17, 35, 2048 }) |rows| {
            var g = ops.Graph.init(t.allocator, s);
            defer g.deinit();
            const scores = try t.allocator.alloc(f32, rows * pools);
            defer t.allocator.free(scores);
            fillScores(scores, pools, 53);
            const x = try g.fromSlice(f32, scores, &.{ 1, @intCast(rows), @intCast(pools) });
            const want = try g.adopt(try hc.sortPools(s, x, 512));
            const got = try g.adopt(try hc.selectPools(s, x));
            try ops.expectBitEqual(got, want);
        }
    }
}

const combine_launch = metal.Launch{
    .name = "glm53tp_fp8_combine",
    .inputs = combine.inputs,
    .outputs = &.{"out"},
    .source = combine.source,
    .header = "",
    .tg_bytes = 0,
    .m1 = 128,
    .m2 = 128,
};

const Combine = struct {
    rig: metal.Rig,
    launch: *const metal.Launch = &combine_launch,
    dt: mlx.mlx_dtype,
    control: bool,
    z: spec.Shape = undefined,
    args: [3]mlx.mlx_array = undefined,
    values: []f64 = &.{},

    pub fn deinit(c: *Combine) void {
        c.rig.a.free(c.values);
        c.rig.deinit();
    }
    pub fn geometry(c: *const Combine, z: spec.Shape) ?metal.Geometry {
        if (z.rows < 2 or z.k < 1 or z.k > 8 or z.n % 4 != 0) return null;
        const rows: c_int = @intCast(z.rows);
        const n: c_int = @intCast(z.n);
        const groups = @divExact(n, 4);
        var g = metal.Geometry{ .grid = .{ groups, rows, 1 }, .tg = .{ @min(groups, 128), 1, 1 } };
        g.out(&.{ rows, n }, c.dt);
        g.int("TOP", z.k);
        g.dtype("T", c.dt);
        return g;
    }
    pub fn prepare(c: *Combine, z: spec.Shape, fill: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        c.z = z;
        c.rig.a.free(c.values);
        c.values = &.{};
        const slots = z.rows * z.k;
        c.values = try c.rig.a.alloc(f64, slots * z.n + slots + c.count());
        const down = c.values[0 .. slots * z.n];
        const weights = c.values[down.len..][0..slots];
        const shared = c.values[down.len + slots ..];
        var prng = std.Random.DefaultPrng.init(seed);
        for (c.values) |*v| v.* = prng.random().floatNorm(f32);
        if (fill == .stress) {
            @memset(weights, 1);
            @memset(shared, -4096);
            @memset(down, 0);
            for (0..z.rows) |r| {
                const row = down[r * z.k * z.n ..];
                @memset(row[0..z.n], 4096);
                @memset(row[z.n..][0..z.n], 1);
            }
        } else if (fill == .nonfinite) {
            down[0] = std.math.nan(f64);
            weights[z.k] = std.math.inf(f64);
            shared[2 * z.n] = -std.math.inf(f64);
        }
        const rows: c_int = @intCast(z.rows);
        const n: c_int = @intCast(z.n);
        const k: c_int = @intCast(z.k);
        c.args = .{
            try c.rig.input(.float32, &.{ rows * k, n }, down),
            try c.rig.input(.float32, &.{ rows, k }, weights),
            try c.rig.input(.float32, &.{ rows, n }, shared),
        };
        return true;
    }
    pub fn run(c: *Combine) !void {
        var args = c.args;
        if (c.control) args[1] = args[2];
        try c.rig.launch(c.launch, c.geometry(c.z).?, &args);
    }
    pub fn count(c: *const Combine) usize {
        return c.z.rows * c.z.n;
    }
    pub fn reference(c: *const Combine, want: []f64, mag: []f64) !void {
        const z = c.z;
        const weights = c.values[c.count() * z.k ..];
        for (want, mag, 0..) |*v, *m, i| {
            v.* = 0;
            m.* = 0;
            for (0..z.k) |j| {
                const slot = i / z.n * z.k + j;
                const p = c.values[slot * z.n + i % z.n] * weights[slot];
                v.* += p;
                m.* += @abs(p);
            }
            const shared = weights[z.rows * z.k + i];
            v.* += shared;
            m.* += @abs(shared);
        }
    }
    pub fn simulate(c: *const Combine, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        const terms = [_]f64{ 4096, 1, 0, 0, 0, 0, 0, 0 };
        @memset(out, spec.sumIn(acc, order, terms[0..c.z.k]) - 4096);
    }
    pub fn replaced(c: *Combine) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        const n: c_int = @intCast(c.z.rows);
        const k: c_int = @intCast(c.z.k);
        const weighted = try g.mul(try g.reshape(c.args[0], &.{ n, k, -1 }), try g.reshape(c.args[1], &.{ n, k, 1 }));
        return c.rig.bytesOf(&.{try g.astype(try g.add(try g.sum(weighted, 1, false), c.args[2]), c.dt)});
    }
};

fn combineDepth(z: spec.Shape) usize {
    return z.k + 1;
}

fn registerCombine(set: *kc.Set) !void {
    inline for (.{ mlx.mlx_dtype.bfloat16, mlx.mlx_dtype.float32 }) |dt| {
        inline for (.{ false, true }) |control| {
            try set.add(Combine, .{ .rig = metal.Rig.init(set.a), .dt = dt, .control = control }, .{
                .name = "glm53_tp combine " ++ @tagName(dt) ++ if (control) " wrong weights" else "",
                .accum = .f32,
                .depth = combineDepth,
                .out = if (dt == .float32) .f32 else .bf16,
                .replaces = "weighted sum plus shared and cast",
                .tiles = .{ .{}, .{ .size = 512, .min = 128, .step = 128 }, .{} },
                .served = &.{ .{ .rows = 17, .n = 128, .k = 2 }, .{ .rows = 35, .n = 4096, .k = 8 } },
            }, if (control) .shapes else null);
        }
    }
}

test "glm53_tp: the weighted expert sum passes the kernel contract in BF16 and F32" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try registerCombine(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    try t.expectEqual(2, tally.passed);
    try t.expectEqual(2, tally.caught);
    for (set.kernels.items) |k| {
        if (k.control != null) continue;
        const c: *Combine = @ptrCast(@alignCast(k.ctx));
        for (k.spec.served) |z| {
            try t.expect(try c.prepare(z, .random, 7));
            try c.run();
            const out = try combine.launch(c.rig.stream(), c.args[0], c.args[1], c.args[2], c.dt);
            defer _ = mlx.mlx_array_free(out);
            try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&.{out}));
        }
    }
}
