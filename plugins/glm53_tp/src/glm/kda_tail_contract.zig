//! The KDA tail against the two MLX GEMVs and the kit's three launches it replaces.
//! copied_from: mlx-serve src/plugins/glm5_next/kda_tail_contract.zig at b41c29277 (trimmed).
const std = @import("std");
const t = std.testing;
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const kc = kit.testing.kernel_contract;
const metal = kc.metal;
const spec = kc.spec;
const fused = kit.blocks.gdn.decode_fused;
const recur = kit.blocks.kda.recurrence;
const tail = @import("kda_tail.zig");
const Array = mlx.mlx_array;
const H = 32;
const D = 128;
const W = H * D;
const C = 3 * W;
const lb = -5;
const eps = 1e-6;

const Chain = struct { result: [3]Array, a: Array, z: Array };

fn five(g: *Graph, x: tail.Inputs) !Chain {
    const a = try g.matmul(x.a1, try g.transpose(x.a2, &.{ 1, 0 }));
    const z = try g.matmul(x.z1, try g.transpose(x.z2, &.{ 1, 0 }));
    const pre = try fused.gdnPreworkFused(g.s, .{
        .qkv = x.qkv,
        .qkv_off = 0,
        .qkv_stride = C,
        .a = a,
        .a_off = 0,
        .a_stride = H,
        .b = x.b_in,
        .b_off = 0,
        .b_stride = H,
        .A_log = x.A_log,
        .dt_bias = x.dt_bias,
        .conv_state = x.conv_state,
        .conv_w = x.conv_w,
        .q_scale = try g.scalar(1.0 / 128.0, .bfloat16),
        .k_scale = try g.scalar(@sqrt(1.0 / 128.0), .bfloat16),
        .qk_eps = 1e-6 / 128.0,
        .hk = H,
        .hv = H,
        .dk = D,
        .dv = D,
        .seq = 1,
        .gate = false,
        .g_dtype = .float32,
    }) orelse return error.PreworkDeclined;
    defer inline for (.{ pre.q, pre.k, pre.v, pre.g, pre.beta }) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const window = try g.adopt(pre.conv_state);
    const cores = kit.system.gpuCoreCount();
    const plan = recur.planFor(H, D, @intCast(cores)) orelse recur.planFor(H, D, 64).?;
    const r = try recur.recurAt(g.s, pre.q, pre.k, pre.v, a, pre.beta, x.A_log, x.dt_bias, lb, x.state_in, plan);
    defer _ = mlx.mlx_array_free(r.y);
    const state = try g.adopt(r.state);
    const y = try fused.gdnNormGateFused(g.s, r.y, z, 0, W, x.norm_w, x.eps, false, H, D, 1, 1) orelse return error.NormGateDeclined;
    return .{ .result = .{ try g.adopt(y), window, state }, .a = a, .z = z };
}

const Fault = enum { none, single_round, reorder, unrounded_a };
fn pipeline(comptime fault: Fault) metal.Launch {
    return .{
        .name = "glm53tp_kda_tail_" ++ @tagName(fault),
        .inputs = &tail.inputs,
        .outputs = &tail.outputs,
        .source = tail.source,
        .header = switch (fault) {
            .none => "",
            .single_round => "#define SINGLE_ROUND 1\n",
            .reorder => "#define REORDER 1\n",
            .unrounded_a => "#define UNROUNDED_A 1\n",
        },
        .tg_bytes = 2052 + @as(u32, if (fault == .unrounded_a) 256 else 0),
        .adapts = true,
    };
}
const projections = blk: {
    var p = pipeline(.none);
    p.name = "glm53tp_kda_tail_gates";
    p.header = "#define SAVE_GATES 1\n";
    p.outputs = &.{ "out", "conv_out", "state_out", "a_out", "z_out" };
    break :blk p;
};

fn bf(v: f64) f64 {
    return spec.roundTo(.bf16, v);
}
fn random(r: std.Random, values: []f64, scale: f64) void {
    for (values) |*v| v.* = bf((r.float(f32) * 2 - 1) * scale);
}

const Data = struct {
    qkv: [C]f64,
    conv: [3 * C]f64,
    weights: [4 * C]f64,
    a1: [D]f64,
    z1: [D]f64,
    b: [H]f64,
    a2: [W * D]f64,
    z2: [W * D]f64,
    alog: [H]f64,
    dt: [W]f64,
    state: [W * D]f64,
    norm: [D]f64,

    fn row(d: *Data, rng: std.Random, step: usize) void {
        const scale: f64 = switch (step % 8) {
            2 => 128,
            3 => 0x1p-30,
            else => 1,
        };
        random(rng, &d.qkv, 1);
        random(rng, &d.a1, scale);
        random(rng, &d.z1, scale);
        random(rng, &d.b, scale);
        if (step % 8 == 4) {
            for (0..D) |i| {
                d.a1[i] = spec.fromBf16(@intCast(i));
                d.z1[i] = spec.fromBf16(@intCast(i + 0x8000));
                d.qkv[W + i] = d.z1[i];
            }
            @memcpy(&d.b, d.a1[0..H]);
        }
    }

    fn underflow(d: *Data) void {
        @memset(std.mem.asBytes(d), 0);
        d.a1[0..2].* = .{ 1, 1 };
        d.z1[0] = 1;
        d.z1[64] = 1;
        for (0..W) |j| {
            const h = j / D;
            const i = j % D;
            const sign: f64 = if (h % 2 == 0) 1 else -1;
            const tiny = sign * spec.fromBf16(@intCast(i));
            const normal = sign * spec.fromBf16(@intCast(128 + i));
            // Cancel normals within a GEMV lane and across lanes, covering both signs.
            d.a2[j * D] = normal;
            d.a2[j * D + 1] = -sign * 0x1p-126;
            d.z2[j * D] = -normal;
            d.z2[j * D + 64] = sign * 0x1p-126;

            d.conv[C + j] = tiny;
            d.conv[2 * C + j] = -tiny;
            // Mix unit and small channels so the last Q/K scale can underflow.
            const mixed = if (i % 2 == 0) 8 * normal else 1;
            d.qkv[j] = if (h < 2) mixed else 1;
            d.qkv[W + j] = if (h == 2 or h == 3) mixed else 0;
            d.qkv[2 * W + j] = if (h < 2) tiny else if (i % 2 == 0) 1 else normal;
            for (0..3) |p| d.weights[(p * W + j) * 4 + 3] = 1;
            // Isolate decay with a zero key, including both sides of the F32 boundary.
            d.state[j * D + i] = switch (h / 2) {
                1 => 0,
                2 => sign * 0x1p-149,
                3 => sign * 0x1.fffffcp-127,
                4 => sign * 0x1p-126,
                5 => sign * 0x1p-122,
                else => sign,
            };
            d.norm[i] = if (i % 2 == 0) 1 else @abs(normal);
        }
    }

    fn fill(d: *Data, mode: spec.Fill, seed: u64) void {
        if (mode == .stress) {
            @memset(std.mem.asBytes(d), 0);
            @memset(&d.a1, 1);
            @memset(&d.dt, -1);
            @memset(&d.state, 1);
            @memset(&d.norm, 1);
            for (0..W) |j| @memcpy(d.a2[j * D ..][0..3], &[_]f64{ 4096, 1, -4096 });
            return;
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        d.row(rng, 0);
        random(rng, &d.conv, 1);
        random(rng, &d.weights, 0.75);
        random(rng, &d.a2, 0.25);
        random(rng, &d.z2, 0.25);
        random(rng, &d.norm, 1.5);
        inline for (.{ &d.alog, &d.dt, &d.state }) |v| {
            for (v) |*x| x.* = rng.float(f32) * 2 - 1;
        }
        if (mode == .nonfinite) {
            const inf = std.math.inf(f64);
            d.qkv[0] = std.math.nan(f64);
            d.qkv[D] = inf;
            d.qkv[D + 1] = -inf;
            d.conv[C + 2 * D] = -inf;
            d.state[D * D * 3] = inf;
            d.a2[D * D * 4] = std.math.nan(f64);
        }
    }

    fn bind(d: *Data, r: *metal.Rig) !tail.Inputs {
        return .{
            .qkv = try r.input(.bfloat16, &.{ 1, 1, C }, &d.qkv),
            .conv_state = try r.input(.bfloat16, &.{ 1, 3, C }, &d.conv),
            .conv_w = try r.input(.bfloat16, &.{ C, 4, 1 }, &d.weights),
            .a1 = try r.input(.bfloat16, &.{ 1, 1, D }, &d.a1),
            .z1 = try r.input(.bfloat16, &.{ 1, 1, D }, &d.z1),
            .b_in = try r.input(.bfloat16, &.{ 1, 1, H }, &d.b),
            .a2 = try r.input(.bfloat16, &.{ W, D }, &d.a2),
            .z2 = try r.input(.bfloat16, &.{ W, D }, &d.z2),
            .A_log = try r.input(.float32, &.{H}, &d.alog),
            .dt_bias = try r.input(.float32, &.{W}, &d.dt),
            .state_in = try r.input(.float32, &.{ 1, H, D, D }, &d.state),
            .norm_w = try r.input(.bfloat16, &.{D}, &d.norm),
            .lower_bound = try r.scalar(lb),
            .eps = try r.scalar(eps),
        };
    }
};

const Case = struct {
    rig: metal.Rig,
    launch: *const metal.Launch,
    data: ?*Data = null,
    x: tail.Inputs = undefined,
    rows: usize = 1,

    pub fn deinit(c: *Case) void {
        if (c.data) |d| c.rig.a.destroy(d);
        c.rig.deinit();
    }
    pub fn geometry(_: *const Case, z: spec.Shape) ?metal.Geometry {
        if (z.rows == 0 or z.rows > 16 or z.n != W or z.k != D) return null;
        const n: c_int = @intCast(z.rows);
        var geo = metal.Geometry{ .grid = .{ H * 1024, 1, 1 }, .tg = .{ 1024, 1, 1 } };
        geo.out(&.{ 1, n, W }, .bfloat16);
        geo.out(&.{ 1, if (n == 1) 3 else n + 3, C }, .bfloat16);
        geo.out(&.{ n, H, D, D }, .float32);
        geo.int("HEADS", H);
        geo.int("WINDOW", @intFromBool(n > 1));
        return geo;
    }
    pub fn prepare(c: *Case, z: spec.Shape, mode: spec.Fill, seed: u64) !bool {
        if (c.geometry(z) == null) return false;
        c.rig.reset();
        if (c.data == null) c.data = try c.rig.a.create(Data);
        c.data.?.fill(mode, seed);
        const d = c.data.?;
        c.x = try d.bind(&c.rig);
        c.rows = z.rows;
        if (c.rows > 1) {
            inline for (.{ "qkv", "a1", "z1", "b_in" }, .{ &d.qkv, &d.a1, &d.z1, &d.b }) |key, row| {
                const v = try c.rig.a.alloc(f64, row.len * c.rows);
                defer c.rig.a.free(v);
                for (0..c.rows) |i| @memcpy(v[i * row.len ..][0..row.len], row);
                @field(c.x, key) = try c.rig.input(.bfloat16, &.{ 1, @intCast(c.rows), row.len }, v);
            }
        }
        return true;
    }
    pub fn run(c: *Case) !void {
        try c.rig.launch(c.launch, c.geometry(.{ .rows = c.rows, .n = W, .k = D }).?, &c.x.arrays());
    }
    pub fn replaced(c: *Case) ![]const u8 {
        var g = Graph.init(c.rig.a, c.rig.stream());
        defer g.deinit();
        if (c.rows == 1) return c.rig.bytesOf(&(try five(&g, c.x)).result);
        var row = c.x;
        var results: [33]Array = undefined;
        results[c.rows] = try g.concat(&.{ c.x.conv_state, c.x.qkv }, 1);
        for (0..c.rows) |i| {
            const r: c_int = @intCast(i);
            inline for (.{ "qkv", "a1", "z1", "b_in" }) |key| @field(row, key) = try g.sliceAxis(@field(c.x, key), 1, r, r + 1);
            const base = try five(&g, row);
            results[i] = base.result[0];
            row.conv_state = base.result[1];
            row.state_in = base.result[2];
            results[c.rows + 1 + i] = row.state_in;
        }
        return c.rig.bytesOf(results[0 .. 2 * c.rows + 1]);
    }
    pub fn count(c: *const Case) usize {
        const z = spec.Shape{ .rows = c.rows, .n = W, .k = D };
        return bf16Count(z) + stateCount(z);
    }
    pub fn reference(c: *const Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        const d = c.data.?;
        if (c.rows == 1) return oracle(d, want);
        const conv = want[c.rows * W ..][0 .. (c.rows + 3) * C];
        @memcpy(conv[0 .. 3 * C], &d.conv);
        const states = want[c.rows * W + conv.len ..];
        var prev: []const f64 = &d.state;
        for (0..c.rows) |i| {
            @memcpy(conv[(i + 3) * C ..][0..C], &d.qkv);
            const state = states[i * W * D ..][0 .. W * D];
            oracleStep(d, conv[i * C ..][0 .. 3 * C], prev, want[i * W ..][0..W], state);
            prev = state;
        }
    }
    pub fn simulate(c: *const Case, acc: spec.Accum, order: spec.Order, out: []f64) !void {
        // Only the forget projection is nonzero on the stress input. All its rows are identical.
        const a = spec.sumIn(acc, order, c.data.?.a2[0..D]);
        @memset(out[0 .. W + 3 * C], 0);
        @memset(out[W + 3 * C ..], @exp(lb * sigmoid(bf(a) - 1)));
    }
};

const shape = spec.Shape{ .rows = 1, .n = W, .k = D };
fn depth(_: spec.Shape) usize {
    return D;
}
fn bf16Count(z: spec.Shape) usize {
    return z.rows * W + (if (z.rows > 1) z.rows + 3 else 3) * C;
}
fn stateCount(z: spec.Shape) usize {
    return z.rows * W * D;
}

fn register(set: *kc.Set) !void {
    inline for (std.enums.values(Fault)) |fault| {
        const launch = comptime &pipeline(fault);
        try set.add(Case, .{ .rig = metal.Rig.init(set.a), .launch = launch }, .{
            .name = "glm53_tp KDA tail " ++ @tagName(fault),
            .accum = .f32,
            .depth = depth,
            .ops = 5,
            .out = .bf16,
            .outs = &.{ .{ .elem = .bf16, .count = bf16Count }, .{ .elem = .f32, .count = stateCount } },
            .replaces = "a2, z2, prework, per-core recurrence and gated norm",
            .served = if (fault == .none) &.{ shape, .{ .rows = 2, .n = W, .k = D }, .{ .rows = 16, .n = W, .k = D } } else &.{shape},
        }, if (fault == .none) null else .shapes);
    }
}

fn sigmoid(v: f64) f64 {
    return 1 / (1 + @exp(-v));
}

fn dot(x: []const f64, w: []const f64) f64 {
    var sum: f64 = 0;
    for (x, w) |a, b| sum += a * b;
    return sum;
}

fn oracle(d: *const Data, out: []f64) void {
    @memcpy(out[W..][0 .. 2 * C], d.conv[C..]);
    @memcpy(out[W + 2 * C ..][0..C], &d.qkv);
    oracleStep(d, &d.conv, &d.state, out[0..W], out[W + 3 * C ..]);
}

fn oracleStep(d: *const Data, conv: []const f64, prev: []const f64, out: []f64, next: []f64) void {
    for (0..H) |h| {
        var q: [D]f64 = undefined;
        var k: [D]f64 = undefined;
        var v: [D]f64 = undefined;
        for ([_]*[D]f64{ &q, &k, &v }, 0..) |act, part| {
            for (act, 0..) |*x, j| {
                const ch = part * W + h * D + j;
                const c = bf(dot(&.{ conv[ch], conv[C + ch], conv[2 * C + ch], d.qkv[ch] }, d.weights[4 * ch ..][0..4]));
                x.* = bf(c * bf(sigmoid(c)));
            }
            if (part == 2) continue;
            const inv = 1 / @sqrt(dot(act, act) / D + 1e-6 / 128.0);
            const scale = bf(if (part == 0) 1.0 / 128.0 else @sqrt(1.0 / 128.0));
            for (act) |*x| x.* = bf(scale * bf(x.* * inv));
        }
        var gate: [D]f64 = undefined;
        for (&gate, 0..) |*x, j| {
            const ch = h * D + j;
            const a = bf(dot(&d.a1, d.a2[ch * D ..][0..D]));
            x.* = @exp(lb * sigmoid(@exp(d.alog[h]) * (a + d.dt[ch])));
        }
        const beta = bf(sigmoid(d.b[h]));
        const y = out[h * D ..][0..D];
        for (y, 0..) |*x, j| {
            const i = (h * D + j) * D;
            const state = next[i..][0..D];
            for (state, prev[i..][0..D], gate) |*u, s, g| u.* = s * g;
            const delta = (v[j] - dot(state, &k)) * beta;
            for (state, k) |*u, key| u.* += key * delta;
            x.* = bf(dot(state, &q));
        }
        const inv = 1 / @sqrt(dot(y, y) / D + eps);
        for (y, 0..) |*x, j| {
            const z = bf(dot(&d.z1, d.z2[(h * D + j) * D ..][0..D]));
            x.* = bf(bf(d.norm[j] * bf(x.* * inv)) * bf(sigmoid(z)));
        }
    }
}

test "glm53_tp: KDA tail stress distinguishes both narrow sums in all orders" {
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &pipeline(.none) };
    defer c.deinit();
    c.data = try t.allocator.create(Data);
    const buf = try t.allocator.alloc(f64, 2 * c.count());
    defer t.allocator.free(buf);
    const want = buf[0..c.count()];
    const got = buf[c.count()..];
    c.data.?.fill(.stress, 0);
    oracle(c.data.?, want);
    for (std.enums.values(spec.Order)) |order| {
        try c.simulate(.f32, order, got);
        try t.expectEqualSlices(f64, want, got);
        for ([_]spec.Accum{ .f16, .bf16 }) |acc| {
            try c.simulate(acc, order, got);
            try t.expect(@abs(got[W + 3 * C] - want[W + 3 * C]) > 0.1);
        }
    }
}

test "glm53_tp: KDA nonfinite gate reads the same five states as serial steps" {
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &pipeline(.none), .rows = 5 };
    defer c.deinit();
    c.data = try t.allocator.create(Data);
    const d = c.data.?;
    d.fill(.nonfinite, 47);
    const buf = try t.allocator.alloc(f64, 2 * c.count());
    defer t.allocator.free(buf);
    const all = buf[0..c.count()];
    const row = buf[c.count()..][0 .. W + 3 * C + W * D];
    try c.reference(all, buf[c.count()..]);
    const conv = all[c.rows * W ..][0 .. (3 + c.rows) * C];
    try t.expectEqualSlices(f64, &d.conv, conv[0 .. 3 * C]);
    const states = all[c.rows * W + conv.len ..];
    for (0..c.rows) |i| {
        oracle(d, row);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(row[0..W]), std.mem.sliceAsBytes(all[i * W ..][0..W]));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(row[W + 3 * C ..]), std.mem.sliceAsBytes(states[i * W * D ..][0 .. W * D]));
        @memcpy(&d.conv, row[W..][0 .. 3 * C]);
        @memcpy(&d.state, row[W + 3 * C ..]);
    }
}

test "glm53_tp: KDA tail kernel contract and three planted faults" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var set = kc.Set.init(t.allocator);
    defer set.deinit();
    try register(&set);
    var tally: kc.gates.Tally = .{};
    try kc.gates.runAll(t.allocator, set.kernels.items, 47, &tally);
    if (tally.skipped == 4) return error.SkipZigTest;
    try t.expectEqual(1, tally.passed);
    try t.expectEqual(3, tally.caught);
    const c: *Case = @ptrCast(@alignCast(set.kernels.items[0].ctx));
    try t.expect(try c.prepare(shape, .random, 11));
    try c.run();
    var g = Graph.init(t.allocator, c.rig.stream());
    defer g.deinit();
    const actual = try tail.launch(&g, H, c.x);
    try t.expectEqualSlices(u8, c.rig.outputBytes(), try c.rig.bytesOf(&actual));
}

fn bytes(x: Array) ![]const u8 {
    const ptr = mlx.mlx_array_data_uint8(x) orelse return error.NoData;
    return ptr[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)];
}

fn same(step: usize, name: []const u8, want: Array, got: Array) !void {
    try t.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    try t.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    const size = mlx.mlx_array_itemsize(want);
    if (std.mem.indexOfDiff(u8, try bytes(want), try bytes(got))) |i| {
        std.debug.print("KDA tail step {d}, {s} differs at word {d}\n", .{ step, name, i / size });
        return error.KdaTailMismatch;
    }
}

fn compareStep(c: *Case, g: *Graph, base: *tail.Inputs, i: usize) !void {
    const want = try five(g, base.*);
    const got = try tail.launch(g, H, c.x);
    try kit.mlx_ops.evalMany(&(want.result ++ got));
    for (want.result, got, [_][]const u8{ "output", "conv", "state" }) |a, b, name| try same(i, name, a, b);
    var geo = c.geometry(shape).?;
    geo.out(&.{ 1, 1, W }, .bfloat16);
    geo.out(&.{ 1, 1, W }, .bfloat16);
    try c.rig.launch(c.launch, geo, &c.x.arrays());
    try same(i, "a2", want.a, c.rig.output(3));
    try same(i, "z2", want.z, c.rig.output(4));
    base.conv_state = want.result[1];
    base.state_in = want.result[2];
    c.x.conv_state = got[1];
    c.x.state_in = got[2];
}

test "glm53_tp: KDA tail matches all five launches on subnormals and cancellation" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &projections };
    defer c.deinit();
    c.data = try t.allocator.create(Data);
    c.data.?.underflow();
    c.x = try c.data.?.bind(&c.rig);
    var g = Graph.init(t.allocator, c.rig.stream());
    defer g.deinit();
    var base = c.x;
    try compareStep(&c, &g, &base, 0);
}

test "glm53_tp: KDA tail and gate projections match all five launches for 32 steps" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &projections };
    defer c.deinit();
    var prng = std.Random.DefaultPrng.init(5345);
    for ([_]bool{ true, false }) |cold| {
        try t.expect(try c.prepare(shape, .random, prng.random().int(u64)));
        var g = Graph.init(t.allocator, c.rig.stream());
        defer g.deinit();
        if (cold) {
            c.x.conv_state = try g.zeros(&.{ 1, 3, C }, .bfloat16);
            c.x.state_in = try g.zeros(&.{ 1, H, D, D }, .float32);
        }
        var base = c.x;
        for (0..32) |i| {
            const d = c.data.?;
            d.row(prng.random(), i);
            c.x.qkv = try c.rig.input(.bfloat16, &.{ 1, 1, C }, &d.qkv);
            c.x.a1 = try c.rig.input(.bfloat16, &.{ 1, 1, D }, &d.a1);
            c.x.z1 = try c.rig.input(.bfloat16, &.{ 1, 1, D }, &d.z1);
            c.x.b_in = try c.rig.input(.bfloat16, &.{ 1, 1, H }, &d.b);
            base.qkv = c.x.qkv;
            base.a1 = c.x.a1;
            base.z1 = c.x.z1;
            base.b_in = c.x.b_in;
            try compareStep(&c, &g, &base, i);
        }
    }
}

test "glm53_tp: KDA rows keep every slow-gate state and convolution window" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var c = Case{ .rig = metal.Rig.init(t.allocator), .launch = &pipeline(.none) };
    defer c.deinit();
    c.data = try t.allocator.create(Data);
    const d = c.data.?;
    d.fill(.random, 781);
    @memset(&d.dt, -6);
    @memset(&d.alog, 0);
    var g = Graph.init(t.allocator, c.rig.stream());
    defer g.deinit();
    const base = try d.bind(&c.rig);
    var one = base;
    var rng = std.Random.DefaultPrng.init(782);
    var serial: [16][3]Array = undefined;
    var fields: [4][16]Array = undefined;
    const keys = .{ "qkv", "a1", "z1", "b_in" };
    for (&serial, 0..) |*row, i| {
        d.row(rng.random(), 0);
        inline for (keys, .{ &d.qkv, &d.a1, &d.z1, &d.b }, &fields) |key, values, *field| {
            field[i] = try c.rig.input(.bfloat16, &.{ 1, 1, values.len }, values);
            @field(one, key) = field[i];
        }
        row.* = try tail.launch(&g, H, one);
        try kit.mlx_ops.evalMany(row);
        one.conv_state = row[1];
        one.state_in = row[2];
    }
    for (2..17) |n| {
        var scope = Graph.init(t.allocator, g.s);
        defer scope.deinit();
        var x = base;
        inline for (keys, &fields) |key, *field| @field(x, key) = try scope.concat(field[0..n], 1);
        const got = try tail.launch(&scope, H, x);
        try kit.mlx_ops.evalMany(&got);
        for (serial[0..n], 0..) |want, i| {
            const j: c_int = @intCast(i);
            const views = [_]Array{
                try scope.sliceAxis(got[0], 1, j, j + 1),
                try scope.sliceAxis(got[1], 1, j + 1, j + 4),
                try scope.sliceAxis(got[2], 0, j, j + 1),
            };
            try kit.mlx_ops.evalMany(&views);
            for (want, views, [_][]const u8{ "output", "conv", "state" }) |a, b, name| try same(i, name, a, b);
        }
        // One state written, the others replayed: the same words.
        const last = try tail.late(&scope, H, x);
        const layer: tail.Weights = .{ .conv_w = x.conv_w, .a2 = x.a2, .A_log = x.A_log, .dt_bias = x.dt_bias };
        const end = [_]Array{ last[0], last[1], try tail.lastState(&scope, H, last[2]) };
        const all: c_int = @intCast(n);
        const full = [_]Array{ got[0], got[1], try scope.contiguous(try scope.sliceAxis(got[2], 0, all - 1, all)) };
        try kit.mlx_ops.evalMany(&(end ++ full));
        for (full, end, [_][]const u8{ "late output", "late conv", "late state" }) |b, l, name| try same(n, name, b, l);
        for (1..n) |keep| {
            const state = try tail.back(&scope, &layer, H, x.state_in, last[1], last[2], @intCast(keep), lb);
            try mlx.check(mlx.mlx_array_eval(state));
            try same(keep, "replayed state", serial[keep - 1][2], state);
        }
        // Give the second row the stale convolution window but the correct recurrent state.
        if (n == 2) {
            var stale = base;
            stale.state_in = serial[0][2];
            inline for (keys, &fields) |key, *field| @field(stale, key) = field[1];
            const wrong = try tail.launch(&scope, H, stale);
            try mlx.check(mlx.mlx_array_eval(wrong[0]));
            try t.expect(!std.mem.eql(u8, try bytes(serial[1][0]), try bytes(wrong[0])));
        }
    }
}
