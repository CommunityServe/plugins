//! The one-launch GDP decode row (`kernels.gdpDecode`) against the kernels it replaces, across slots, and where
//! `gdp.forward` picks it. The float64 reference of the same block is `contract.zig`'s `DecodeRow`.
//! copied_from: mlx-serve src/plugins/nemochonk/gdp_test.zig at 18091d328, imports rewired to the plugin kit.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const abi = @import("mlx_serve").abi.plugin;
const cache = @import("sdk/test_cache.zig");
const device = @import("mlx_serve").mlx_device;
const Stopwatch = @import("mlx_serve").util.io_util.Stopwatch;
const config = @import("../config.zig");
const gdp = @import("gdp.zig");
const kernels = @import("kernels.zig");
const levers = @import("levers.zig");
const weights = @import("weights.zig");
const Profile = @import("profile.zig");
const plugin = @import("../plugin.zig");
const proof = @import("proof_test.zig");
const conformance = @import("mlx_serve").testing.conformance;

const A = mlx.mlx_array;
const testing = std.testing;

pub const Rows = struct { flat: A, conv: A, state: A };

/// Today's separate stages over `projected` `[1, T, 772 * H]`: gates, conv, recurrence, gated norm.
pub fn chain(sc: *Scope, projected: A, conv: A, state: A, w: kernels.GdpDecodeWeights) !Rows {
    const h: c_int = @intCast(mlx.mlx_array_size(w.exp_a));
    const gates = try gdp.gatesF32(sc, try sc.slice(projected, 2, 768 * h, 769 * h), try sc.slice(projected, 2, 769 * h, 772 * h), w.exp_a, w.dt_bias, w.floor, h, 3);
    const c = try kernels.gdpConvSiluL2(sc, conv, projected, w.conv_w, h, 128, 64, 3);
    const r = try kernels.gdpHouseholderPrefill(sc, c.q_hat, c.k_hat, c.v_act, gates.decay, gates.beta, state);
    return .{ .flat = try kernels.rmsNormGatedPostStrided(sc, r.y, projected, 704 * h, w.o_norm, w.eps, .bfloat16), .conv = c.new_conv, .state = r.state };
}

fn noMetal() bool {
    return mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable();
}

fn uniform(sc: *Scope, rng: std.Random, shape: []const c_int, lo: f32, hi: f32, dt: mlx.mlx_dtype) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try sc.a.alloc(f32, n);
    defer sc.a.free(buf);
    for (buf) |*x| x.* = lo + (hi - lo) * rng.float(f32);
    const f = try sc.fromF32(buf, shape);
    const x = if (dt == .float32) f else try sc.astype(f, dt);
    try mlx.check(mlx.mlx_array_eval(x));
    return x;
}

/// A projected row as `in_proj` leaves it: q, k, v and gate channels, then decay and beta logits on both sides of their bends.
fn projection(sc: *Scope, rng: std.Random, rows: c_int, h: c_int) !A {
    return sc.concat(&.{
        try uniform(sc, rng, &.{ 1, rows, 768 * h }, -2, 2, .bfloat16),
        try uniform(sc, rng, &.{ 1, rows, h }, -8, 24, .bfloat16),
        try uniform(sc, rng, &.{ 1, rows, 3 * h }, -40, 10, .bfloat16),
    }, 2);
}

fn randomWeights(sc: *Scope, rng: std.Random, h: c_int, floor: ?f32) !kernels.GdpDecodeWeights {
    return .{
        .conv_w = try uniform(sc, rng, &.{ 704 * h, 4, 1 }, -0.5, 0.5, .float32),
        .exp_a = try uniform(sc, rng, &.{h}, 0.01, 2, .float32),
        .dt_bias = try uniform(sc, rng, &.{h}, -1, 1, .float32),
        .o_norm = try uniform(sc, rng, &.{ 1, 1, h, 64 }, 0.5, 1.5, .float32),
        .floor = floor,
        .eps = 1e-5,
    };
}

fn host(sc: *Scope, x: A) ![]const u8 {
    var raw = mlx.mlx_array_new();
    const c = try sc.res(mlx.mlx_contiguous(&raw, x, false, sc.s), &raw);
    try mlx.check(mlx.mlx_array_eval(c));
    const data = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
    return data[0 .. mlx.mlx_array_size(c) * mlx.mlx_array_itemsize(c)];
}

/// Bit equality, saying which output left it, where, and by how many F32 or BF16 steps at most.
fn expectBits(sc: *Scope, what: []const u8, want: A, got: A) !void {
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    const a = try host(sc, want);
    const b = try host(sc, got);
    if (std.mem.eql(u8, a, b)) return;
    var differ: usize = 0;
    var worst: i64 = 0;
    switch (mlx.mlx_array_dtype(want)) {
        inline .float32, .bfloat16 => |dt| {
            const I = if (dt == .float32) i32 else i16;
            const size = @sizeOf(I);
            for (0..a.len / size) |i| {
                const d = ordered(I, a[i * size ..][0..size]) - ordered(I, b[i * size ..][0..size]);
                differ += @intFromBool(d != 0);
                worst = @max(worst, @as(i64, @intCast(@abs(d))));
            }
        },
        else => {},
    }
    std.debug.print("nemochonk gdp decode: {s} differs in {d} values, by up to {d} steps, first at byte {d}\n", .{ what, differ, worst, std.mem.indexOfDiff(u8, a, b).? });
    return error.BitsDiffer;
}

/// A float's place on the number line, so a difference counts representable values.
fn ordered(comptime I: type, raw: *const [@sizeOf(I)]u8) i64 {
    const v: i64 = std.mem.readInt(I, raw, .little);
    return if (v < 0) std.math.minInt(I) - v else v;
}

fn expectRows(sc: *Scope, want: Rows, flat: A, conv: A, state: A) !void {
    try expectBits(sc, "the conv tail", want.conv, conv);
    try expectBits(sc, "the state", want.state, state);
    try expectBits(sc, "the output row", want.flat, flat);
}

test "nemochonk gdp decode: one launch keeps the four stages' bits for 40 steps after a prefill" {
    if (noMetal()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x12b);
    const rng = prng.random();
    for ([_]c_int{ 12, 20, 24, 40 }, [_]?f32{ null, -20, null, -20 }) |h, floor| {
        var keep = Scope.init(testing.allocator, mlx.gpuStream());
        defer keep.deinit();
        const w = try randomWeights(&keep, rng, h, floor);
        // 20 rows take the blocked prefill kernel, so the first step also crosses that seam.
        const zero_conv = try keep.zeros(&.{ 1, 3, 704 * h }, .bfloat16);
        const zero_state = try keep.zeros(&.{ 1, h, 64, 128 }, .float32);
        var old = try chain(&keep, try projection(&keep, rng, 20, h), zero_conv, zero_state, w);
        try mlx.evalFields(old);
        var conv = old.conv;
        var state = old.state;
        for (0..40) |step| {
            const p = try projection(&keep, rng, 1, h);
            old = try chain(&keep, p, old.conv, old.state, w);
            const new = try kernels.gdpDecode(&keep, p, &.{conv}, &.{state}, w);
            conv = new.conv[0];
            state = new.state[0];
            try mlx.evalFields(.{ old, new });
            if (step == 0 or step == 1 or step == 39) expectRows(&keep, old, new.flat, conv, state) catch |e| {
                std.debug.print("at {d} heads, step {d}\n", .{ h, step + 1 });
                return e;
            };
            keep.releaseExcept(&.{ old.conv, old.state, conv, state, w.conv_w, w.exp_a, w.dt_bias, w.o_norm });
        }
    }
}

test "nemochonk gdp decode: gates keep their bits at the softplus bend, the decay floor and far logits" {
    if (noMetal()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(20);
    const rng = prng.random();
    const decay = [_]f32{ -90, -60, -20, -1, 0, 1, 10, 19.875, 20, 20.125, 25, 60 };
    const beta = [_]f32{ -120, -90, -40, -17, -9, -1, 0, 1, 9, 17, 40, 120 };
    const h = decay.len;
    var logits: [4 * h]f32 = undefined;
    @memcpy(logits[0..h], &decay);
    for (logits[h..], 0..) |*x, i| x.* = beta[i % h];
    var w = try randomWeights(&sc, rng, h, null);
    w.dt_bias = try sc.zeros(&.{h}, .float32);
    const tail = try sc.astype(try sc.fromF32(&logits, &.{ 1, 1, 4 * h }), .bfloat16);
    const p = try sc.concat(&.{ try uniform(&sc, rng, &.{ 1, 1, 768 * h }, -2, 2, .bfloat16), tail }, 2);
    const conv = try uniform(&sc, rng, &.{ 1, 3, 704 * h }, -2, 2, .bfloat16);
    const state = try uniform(&sc, rng, &.{ 1, h, 64, 128 }, -1, 1, .float32);
    // At unit A the floor of -20 binds past the bend only; at 0.01 it never does.
    for ([_]f32{ 1, 0.01 }) |a| {
        const as: [h]f32 = @splat(a);
        w.exp_a = try sc.fromF32(&as, &.{h});
        for ([_]?f32{ null, -20 }) |floor| {
            w.floor = floor;
            const new = try kernels.gdpDecode(&sc, p, &.{conv}, &.{state}, w);
            try expectRows(&sc, try chain(&sc, p, conv, state, w), new.flat, new.conv[0], new.state[0]);
        }
    }
}

/// The kernel's gate text alone over `logits` `[1, T, H]`, head by head: the decays, or the betas.
fn gateProbe(sc: *Scope, comptime body: [:0]const u8, logits: A, bias: A, exp_a: A) !A {
    const names = [_][*:0]const u8{ "x", "bias", "exp_a" };
    const iv = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const out = [_][*:0]const u8{"out"};
    const ov = mlx.mlx_vector_string_new_data(&out, out.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("nemochonk_gdp_gate_probe", iv, ov, body, kernels.GDP_GATES, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const sh = mlx.getShape(logits);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, sh[2], sh[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, sh[2], 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "H", sh[2]));
    const args = [_]A{ logits, bias, exp_a };
    const av = mlx.mlx_vector_array_new_data(&args, args.len);
    defer _ = mlx.mlx_vector_array_free(av);
    var rv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(rv);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&rv, k, av, cfg, sc.s));
    var raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_vector_array_get(&raw, rv, 0), &raw);
}

test "nemochonk gdp decode: the kernel's gates equal MLX's ops for every finite BF16 logit" {
    if (noMetal()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(65536);
    const rng = prng.random();
    const h = 48;
    // Each pattern meets a new head, so a new bias and A, in every round.
    var vals: [65280 / h * h]f32 = undefined;
    var n: usize = 0;
    for (0..65536) |i| {
        const x: f32 = @bitCast(@as(u32, @intCast(i)) << 16);
        if (std.math.isFinite(x) and n < vals.len) {
            vals[n] = x;
            n += 1;
        }
    }
    try testing.expectEqual(vals.len, n);
    const zero = try sc.zeros(&.{h}, .float32);
    for (0..8) |round| {
        std.mem.rotate(f32, &vals, round);
        const x = try sc.astype(try sc.fromF32(&vals, &.{ 1, vals.len / h, h }), .bfloat16);
        const bias = try uniform(&sc, rng, &.{h}, -2, 2, .float32);
        const exp_a = try uniform(&sc, rng, &.{h}, 0.001, 4, .float32);
        // MLX's ops take the three betas a head side by side, so the same logits serve as H / 3 heads' betas.
        const want = try gdp.gatesF32(&sc, x, x, exp_a, bias, -20, h / 3, 3);
        const decay = try gateProbe(&sc, "const uint2 p = thread_position_in_grid.xy; out[p.y * H + p.x] = nc_decay(float(x[p.y * H + p.x]), bias[p.x], exp_a[p.x], -20.0f);", x, bias, exp_a);
        const beta = try gateProbe(&sc, "const uint2 p = thread_position_in_grid.xy; out[p.y * H + p.x] = nc_beta(float(x[p.y * H + p.x]));", x, zero, zero);
        try expectBits(&sc, "a decay", want.decay, decay);
        try expectBits(&sc, "a beta", try sc.reshape(want.beta, &.{ 1, vals.len / h, h }), beta);
    }
}

test "nemochonk levers: a prompt's gates in one launch give the bits of MLX's ops" {
    if (noMetal()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x6a7e);
    const rng = prng.random();
    for ([_]struct { t: c_int, h: c_int, col: c_int, floor: ?f32 }{
        .{ .t = 2048, .h = 48, .col = 768 * 48, .floor = -20 },
        .{ .t = 17, .h = 24, .col = 5, .floor = null },
    }) |c| {
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const end = c.col + 4 * c.h;
        const p = try uniform(&sc, rng, &.{ 1, c.t, end + 3 }, -30, 30, .bfloat16);
        const exp_a = try uniform(&sc, rng, &.{c.h}, 0.001, 4, .float32);
        const bias = try uniform(&sc, rng, &.{c.h}, -2, 2, .float32);
        const want = try gdp.gatesF32(&sc, try sc.slice(p, 2, c.col, c.col + c.h), try sc.slice(p, 2, c.col + c.h, end), exp_a, bias, c.floor, c.h, 3);
        const got = try kernels.gdpGates(&sc, p, c.col, exp_a, bias, c.floor, 3);
        try expectBits(&sc, "a decay", want.decay, got.decay);
        try expectBits(&sc, "a beta", want.beta, got.beta);
    }
}

test "nemochonk levers: a draft check's rows give one-row steps' bits and the state after each" {
    if (noMetal()) return error.SkipZigTest;
    const h = 20;
    var prng = std.Random.DefaultPrng.init(0x7e41f);
    const rng = prng.random();
    for ([_]c_int{ 1, 4, 9 }) |rows| {
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const w = try randomWeights(&sc, rng, h, -20);
        const p = try projection(&sc, rng, rows, h);
        var conv = try uniform(&sc, rng, &.{ 1, 3, 704 * h }, -2, 2, .bfloat16);
        var state = try uniform(&sc, rng, &.{ 1, h, 64, 128 }, -1, 1, .float32);
        const gates = try gdp.gatesF32(&sc, try sc.slice(p, 2, 768 * h, 769 * h), try sc.slice(p, 2, 769 * h, 772 * h), w.exp_a, w.dt_bias, w.floor, h, 3);
        const got = (try kernels.gdpVerifyRows(&sc, conv, p, w.conv_w, gates, state)) orelse return error.NotServed;
        for (0..@intCast(rows)) |i| {
            const t: c_int = @intCast(i);
            const c = try kernels.gdpConvSiluL2(&sc, conv, try sc.slice(p, 1, t, t + 1), w.conv_w, h, 128, 64, 3);
            const r = try kernels.gdpHouseholderPrefill(&sc, c.q_hat, c.k_hat, c.v_act, try sc.slice(gates.decay, 1, t, t + 1), try sc.slice(gates.beta, 1, t, t + 1), state);
            try expectBits(&sc, "a row", r.y, try sc.slice(got.rec.y, 1, t, t + 1));
            try expectBits(&sc, "the state after it", r.state, try sc.reshape(try sc.slice(got.rec.state_seq, 0, t, t + 1), &.{ 1, h, 64, 128 }));
            conv = c.new_conv;
            state = r.state;
        }
        try expectBits(&sc, "the conv tail", conv, got.conv);
        try expectBits(&sc, "the last state", state, got.rec.state);
    }
}

test "nemochonk gdp decode: a draft check's rows of every slot in one launch are one-row steps, with the state after each" {
    if (noMetal()) return error.SkipZigTest;
    const h = 20;
    var prng = std.Random.DefaultPrng.init(0xc4ec);
    const rng = prng.random();
    for ([_]struct { usize, c_int }{ .{ 1, 1 }, .{ 1, 4 }, .{ 2, 2 }, .{ 4, 2 }, .{ 4, 5 }, .{ 1, 15 } }) |shape| {
        const slots, const rows = shape;
        const n: c_int = @intCast(slots);
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const w = try randomWeights(&sc, rng, h, -20);
        const p = try projection(&sc, rng, n * rows, h);
        var conv: [4]A = undefined;
        var state: [4]A = undefined;
        for (&conv, &state) |*c, *s| {
            c.* = try uniform(&sc, rng, &.{ 1, 3, 704 * h }, -2, 2, .bfloat16);
            s.* = try uniform(&sc, rng, &.{ 1, h, 64, 128 }, -1, 1, .float32);
        }
        const got = try kernels.gdpCheck(&sc, p, conv[0..slots], state[0..slots], w, rows);
        for (0..slots) |i| {
            const from = @as(c_int, @intCast(i)) * rows;
            const mine = try sc.slice(p, 1, from, from + rows);
            try expectBits(&sc, "the conv input", try sc.concat(&.{ conv[i], try sc.slice(mine, 2, 0, 704 * h) }, 1), got.conv[i]);
            var c = conv[i];
            var s = state[i];
            for (0..@intCast(rows)) |r| {
                const t: c_int = @intCast(r);
                const one = try kernels.gdpDecode(&sc, try sc.slice(mine, 1, t, t + 1), &.{c}, &.{s}, w);
                try expectBits(&sc, "a row", one.flat, try sc.slice(got.flat, 1, from + t, from + t + 1));
                try expectBits(&sc, "the state after it", one.state[0], try sc.reshape(try sc.slice(got.state[i], 0, t, t + 1), &.{ 1, h, 64, 128 }));
                c = one.conv[0];
                s = one.state[0];
            }
        }
    }
}

/// Which of a head's 64 x 128 state values differ, as a pattern: every column of every row points at the decay, every
/// column of some rows at an L2 norm or beta, one row at a value, one column at a key.
const Spread = struct {
    cells: usize = 0,
    rows: usize = 0,
    cols: usize = 0,
    steps: i64 = 0,

    fn of(want: []const u8, got: []const u8) Spread {
        var s: Spread = .{};
        var cols: [128]bool = @splat(false);
        for (0..64) |r| {
            var any = false;
            for (&cols, 0..) |*col, c| {
                const at = (r * 128 + c) * 4;
                const d = ordered(i32, want[at..][0..4]) - ordered(i32, got[at..][0..4]);
                if (d == 0) continue;
                s.cells += 1;
                s.steps = @max(s.steps, @as(i64, @intCast(@abs(d))));
                any = true;
                col.* = true;
            }
            s.rows += @intFromBool(any);
        }
        for (cols) |c| s.cols += @intFromBool(c);
        return s;
    }
};

test "nemochonk gdp decode: thousands of heads at four slots keep the four stages' bits" {
    if (noMetal()) return error.SkipZigTest;
    const h = 40;
    const rounds = 40;
    var keep = Scope.init(testing.allocator, mlx.gpuStream());
    defer keep.deinit();
    var prng = std.Random.DefaultPrng.init(0x4510);
    const rng = prng.random();
    var conv: [4]A = undefined;
    var state: [4]A = undefined;
    for (&conv, &state) |*c, *s| {
        c.* = try uniform(&keep, rng, &.{ 1, 3, 704 * h }, -2, 2, .bfloat16);
        s.* = try uniform(&keep, rng, &.{ 1, h, 64, 128 }, -1, 1, .float32);
    }
    var bad: usize = 0;
    for (0..rounds) |round| {
        var sc = Scope.init(testing.allocator, keep.s);
        defer sc.deinit();
        const w = try randomWeights(&sc, rng, h, -20);
        const p = try projection(&sc, rng, 4, h);
        const logits = try sc.astype(try sc.slice(p, 2, 768 * h, 772 * h), .float32);
        try mlx.evalFields(.{ logits, w.dt_bias });
        const new = try kernels.gdpDecode(&sc, p, &conv, &state, w);
        for (0..4) |i| {
            const at: c_int = @intCast(i);
            const old = try chain(&sc, try sc.slice(p, 1, at, at + 1), conv[i], state[i], w);
            try expectBits(&sc, "the conv tail", old.conv, new.conv[i]);
            const want = [_][]const u8{ try host(&sc, old.state), try host(&sc, old.flat) };
            const got = [_][]const u8{ try host(&sc, new.state[i]), try host(&sc, try sc.slice(new.flat, 1, at, at + 1)) };
            for (0..h) |j| {
                const s = Spread.of(want[0][j * 32768 ..][0..32768], got[0][j * 32768 ..][0..32768]);
                const flat = std.mem.eql(u8, want[1][j * 128 ..][0..128], got[1][j * 128 ..][0..128]);
                if (s.cells == 0 and flat) continue;
                bad += 1;
                if (bad > 12) continue;
                const v = mlx.mlx_array_data_float32(logits).?[i * 4 * h ..][0 .. 4 * h];
                std.debug.print("nemochonk gdp decode: round {d} slot {d} head {d}: {d} state values in {d} rows and {d} columns differ by up to {d} steps, output row {s}; decay input {d}, betas {d} {d} {d}\n", .{ round, i, j, s.cells, s.rows, s.cols, s.steps, if (flat) "equal" else "differs", v[j] + mlx.mlx_array_data_float32(w.dt_bias).?[j], v[h + 3 * j], v[h + 3 * j + 1], v[h + 3 * j + 2] });
            }
        }
    }
    if (bad == 0) return;
    std.debug.print("nemochonk gdp decode: {d} of {d} heads differ\n", .{ bad, rounds * 4 * h });
    return error.BitsDiffer;
}

test "nemochonk gdp decode: a slot's bits do not depend on the slots beside it" {
    if (noMetal()) return error.SkipZigTest;
    const a = testing.allocator;
    const h = 20;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(16);
    const rng = prng.random();
    const dw = try randomWeights(&sc, rng, h, -20);
    const w: weights.GdpWeights = .{ .conv_w_f32 = dw.conv_w, .exp_a = dw.exp_a, .dt_bias = dw.dt_bias, .o_norm_f32 = dw.o_norm };
    const cfg: config.Config = .{ .gdp_num_heads = h, .gdp_decay_lower_bound = -20 };
    for ([_]usize{ 1, 2, 3, 4, 5, 16 }) |n| {
        var both: [2][16]cache.TestCache = undefined;
        var handles: [2][16]abi.Handle = undefined;
        for (&both, &handles) |*set, *hs| for (set, hs) |*c, *hd| {
            c.* = try .init(a, 1);
            hd.* = c.handle();
        };
        defer for (&both) |*set| for (set) |*c| c.deinit();
        // Slot i has read i rows more than slot 0; every third from slot 1 is new and has no state yet.
        for (0..n) |i| if (i % 3 != 1) {
            const pre = try chain(&sc, try projection(&sc, rng, @intCast(i + 1), h), try sc.zeros(&.{ 1, 3, 704 * h }, .bfloat16), try sc.zeros(&.{ 1, h, 64, 128 }, .float32), dw);
            for (&handles) |*hs| {
                try testing.expect(cache.ops.set_state(hs[i], 0, .conv, .{ .ctx = pre.conv.ctx }).isOk());
                try testing.expect(cache.ops.set_state(hs[i], 0, .ssm, .{ .ctx = pre.state.ctx }).isOk());
            }
        };
        var parts: [16]A = undefined;
        for (0..3) |_| {
            const p = try projection(&sc, rng, @intCast(n), h);
            // `projection` joins along channels, so a slot's row is a slice of it.
            const joined = try gdp.decodeRows(&sc, &cfg, &w, p, 1, false, &cache.ops, handles[0][0..n], 0, &parts, null);
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(n), h * 64 }, mlx.getShape(joined));
            for (0..n) |i| {
                const at: c_int = @intCast(i);
                const alone = try gdp.decodeRows(&sc, &cfg, &w, try sc.slice(p, 1, at, at + 1), 1, false, &cache.ops, handles[1][i..][0..1], 0, &parts, null);
                try expectBits(&sc, "a slot's row", alone, try sc.slice(joined, 1, at, at + 1));
                try expectBits(&sc, "a slot's tail", both[1][i].layers[0].conv, both[0][i].layers[0].conv);
                try expectBits(&sc, "a slot's state", both[1][i].layers[0].ssm, both[0][i].layers[0].ssm);
            }
        }
    }
}

test "nemochonk gdp decode: only a one-row BF16 step without capture at the shipped geometry fits one launch" {
    defer levers.active = .{};
    levers.active = levers.stock;
    const cfg: config.Config = .{ .gdp_num_heads = 20 };
    try testing.expect(gdp.oneLaunch(&cfg, 1, false, .bfloat16, .bfloat16));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, true, .bfloat16, .bfloat16));
    try testing.expect(!gdp.oneLaunch(&cfg, 2, false, .bfloat16, .bfloat16));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, false, .float32, .bfloat16));
    try testing.expect(!gdp.oneLaunch(&cfg, 1, false, .bfloat16, .float32));
    inline for (.{ "gdp_qk_head_dim", "gdp_v_head_dim", "gdp_num_householder", "gdp_conv_kernel" }) |field| {
        var other = cfg;
        @field(other, field) += 1;
        try testing.expect(!gdp.oneLaunch(&other, 1, false, .bfloat16, .bfloat16));
    }
}

test "nemochonk gdp decode: no head count launches a grid the M5 Ultra deals in two passes" {
    const ultra: device.Device = .{ .gen = 17, .dies = 2, .gpu_cores = 80 };
    // Heads a rank: 12 and 24 on Nano, 10, 20 and 40 on Flash.
    for ([_]c_int{ 10, 12, 20, 24, 40 }, [_][3]c_int{ .{ 10, 80, 40 }, .{ 12, 80, 80 }, .{ 80, 40, 80 }, .{ 80, 80, 96 }, .{ 40, 80, 160 } }) |h, want| {
        for ([_]c_int{ 1, 2, 4 }, want) |slots, groups| try testing.expectEqual(groups, kernels.gdpDecodeGroups(h * slots, ultra));
    }
    for ([_]device.Device{ .{ .gen = 17, .gpu_cores = 40 }, .{ .gen = 17, .dies = 2, .gpu_cores = 64 }, .{ .gen = 15, .dies = 2, .gpu_cores = 80 }, .{} }) |other| {
        for (1..200) |busy| try testing.expectEqual(@as(c_int, @intCast(busy)), kernels.gdpDecodeGroups(@intCast(busy), other));
    }
}

test "nemochonk gdp decode: empty groups leave every output's bits" {
    if (noMetal()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(80);
    const rng = prng.random();
    const h = 20;
    const w = try randomWeights(&sc, rng, h, -20);
    var conv: [4]A = undefined;
    var state: [4]A = undefined;
    for (&conv, &state) |*c, *s| {
        c.* = try uniform(&sc, rng, &.{ 1, 3, 704 * h }, -2, 2, .bfloat16);
        s.* = try uniform(&sc, rng, &.{ 1, h, 64, 128 }, -1, 1, .float32);
    }
    for ([_]usize{ 1, 2, 4 }) |n| {
        const busy: c_int = @intCast(h * n);
        const p = try projection(&sc, rng, @intCast(n), h);
        const own = try kernels.gdpDecodeOn(&sc, p, conv[0..n], state[0..n], w, busy);
        for ([_]c_int{ busy + 1, busy + 60 }) |groups| {
            const filled = try kernels.gdpDecodeOn(&sc, p, conv[0..n], state[0..n], w, groups);
            try expectBits(&sc, "the output row", own.flat, filled.flat);
            for (0..n) |i| {
                try expectBits(&sc, "the conv tail", own.conv[i], filled.conv[i]);
                try expectBits(&sc, "the state", own.state[i], filled.state[i]);
            }
        }
    }
}

/// One arm of the meter: the four separate stages (`groups` 0), or the one launch on a grid of `groups`.
const Arm = struct { groups: c_int, us: [METER_ROUNDS]f64 = undefined };
const METER_ROUNDS = 24;
const METER_WARM = 4;
const METER_STEPS = 256;

/// A chain of dependent decode rows on one arm, in us a row. Each row reads the last one's states and takes its output
/// row for gates, so no launch overlaps the next; the graph is built before the clock starts.
fn meterChain(a: std.mem.Allocator, s: mlx.mlx_stream, projected: A, conv0: []const A, state0: []const A, w: kernels.GdpDecodeWeights, groups: c_int) !f64 {
    var sc = Scope.init(a, s);
    defer sc.deinit();
    const n = conv0.len;
    const h: c_int = @intCast(mlx.mlx_array_size(w.exp_a));
    var conv: [4]A = undefined;
    var state: [4]A = undefined;
    @memcpy(conv[0..n], conv0);
    @memcpy(state[0..n], state0);
    var p = projected;
    for (0..METER_STEPS) |_| {
        var flat: A = undefined;
        if (groups == 0) {
            var rows: [4]A = undefined;
            for (rows[0..n], conv[0..n], state[0..n], 0..) |*row, *c, *st, i| {
                const r = try chain(&sc, try sc.slice(p, 1, @intCast(i), @intCast(i + 1)), c.*, st.*, w);
                row.* = r.flat;
                c.* = r.conv;
                st.* = r.state;
            }
            flat = if (n == 1) rows[0] else try sc.concat(rows[0..n], 1);
        } else {
            const r = try kernels.gdpDecodeOn(&sc, p, conv[0..n], state[0..n], w, groups);
            flat = r.flat;
            conv = r.conv;
            state = r.state;
        }
        p = try sc.concat(&.{ try sc.slice(projected, 2, 0, 704 * h), flat, try sc.slice(projected, 2, 768 * h, 772 * h) }, 2);
        var held: [9]A = undefined;
        held[0] = p;
        @memcpy(held[1..][0..n], conv[0..n]);
        @memcpy(held[1 + n ..][0..n], state[0..n]);
        sc.releaseExcept(held[0 .. 1 + 2 * n]);
    }
    const clock = Stopwatch.init(testing.io);
    try mlx.evalFields(.{ p, conv[0..n], state[0..n] });
    return @as(f64, @floatFromInt(clock.read())) / 1000 / METER_STEPS;
}

test "nemochonk gdp decode: launches bind fewer buffers than Metal's 31 at every slot count" {
    inline for (.{ 1, 2, 4 }, .{ 10, 14, 22 }) |slots, want| {
        const ins = comptime kernels.gdpDecodeInputs(slots);
        const outs = comptime kernels.gdpDecodeOutputs(slots);
        try testing.expectEqual(want, ins.len + outs.len);
        // MLX binds another buffer for each shape, stride or ndim the text names.
        for (ins) |name| for ([_][]const u8{ "_shape", "_strides", "_ndim" }) |suffix| {
            var buf: [64]u8 = undefined;
            const named = try std.fmt.bufPrint(&buf, "{s}{s}", .{ name, suffix });
            try testing.expect(std.mem.indexOf(u8, kernels.GDP_DECODE_SOURCE, named) == null);
        };
    }
}

test "nemochonk gdp decode: verify, prefill, F32 and unfused projections keep the separate kernels" {
    if (noMetal()) return error.SkipZigTest;
    const a = testing.allocator;
    const h = 4;
    const hidden = 64;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(4);
    const rng = prng.random();
    const dw = try randomWeights(&sc, rng, h, null);
    const all = try uniform(&sc, rng, &.{ hidden, 772 * h }, -0.1, 0.1, .bfloat16);
    const wo: weights.Linear = .{ .w = try uniform(&sc, rng, &.{ 64 * h, hidden }, -0.1, 0.1, .bfloat16) };
    const fused: weights.GdpWeights = .{ .in_proj = .{ .w = all }, .wo = wo, .conv_w_f32 = dw.conv_w, .exp_a = dw.exp_a, .dt_bias = dw.dt_bias, .o_norm_f32 = dw.o_norm };
    var split = fused;
    split.in_proj = .{};
    var at: c_int = 0;
    inline for (.{ "wq", "wk", "wv", "wo_gate", "w_decay", "w_beta" }, .{ 128, 384, 192, 64, 1, 3 }) |name, width| {
        @field(split, name) = .{ .w = try sc.slice(all, 1, at, at + width * h) };
        at += width * h;
    }
    const cfg: config.Config = .{ .gdp_num_heads = h, .hidden_size = hidden };
    const Case = struct { w: *const weights.GdpWeights = undefined, slots: usize = 1, rows: c_int = 1, capture: bool = false, together: bool = false, dt: mlx.mlx_dtype = .bfloat16, launches: usize = 0 };
    defer levers.active = .{};
    for ([_]Case{
        .{ .w = &fused, .launches = 1 },
        .{ .w = &fused, .slots = 3, .launches = 2 },
        .{ .w = &fused, .slots = 5, .launches = 2 },
        .{ .w = &fused, .slots = 16, .launches = 4 },
        .{ .w = &fused, .capture = true },
        .{ .w = &fused, .rows = 2 },
        .{ .w = &fused, .rows = 20 },
        .{ .w = &fused, .slots = 2, .rows = 2, .capture = true },
        .{ .w = &fused, .slots = 7, .rows = 2, .capture = true, .together = true, .launches = 3 },
        .{ .w = &fused, .rows = 16, .capture = true, .together = true },
        .{ .w = &fused, .dt = .float32 },
        .{ .w = &split },
    }) |c| {
        var caches: [16]cache.TestCache = undefined;
        var handles: [16]abi.Handle = undefined;
        for (&caches, &handles) |*x, *hd| {
            x.* = try .init(a, 1);
            hd.* = x.handle();
        }
        defer for (&caches) |*x| x.deinit();
        var parts: [16]A = undefined;
        var p: Profile = .{ .clock = Stopwatch.init(testing.io) };
        defer p.deinit();
        levers.active.users = c.together;
        const x = try uniform(&sc, rng, &.{ @intCast(c.slots), c.rows, hidden }, -1, 1, c.dt);
        const y = try gdp.forward(&sc, &cfg, c.w, x, &cache.ops, handles[0..c.slots], 0, c.capture, parts[0..c.slots], .{}, &p);
        try testing.expectEqualSlices(c_int, &.{ @intCast(c.slots), c.rows, hidden }, mlx.getShape(y));
        try mlx.evalFields(y);
        try testing.expectEqual(c.launches, p.kernels.gdp_decode);
        try testing.expectEqual(c.launches, p.calls[@backingInt(Profile.Stage.gdp_decode)]);
        const old = p.calls[@backingInt(Profile.Stage.gdp_gated_norm)];
        try testing.expectEqual(@as(usize, if (c.launches == 0) 1 else 0), old);
    }
}

test "nemochonk gdp decode: a served prefill then decode on the GPU matches one prefill of the whole prompt" {
    if (noMetal()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var pack = try conformance.Loaded.openWith(testing.io, a, "nemochonk", &plugin.table, try plugin.fixtureWith(a, 1, .{ .dtype = .BF16, .topk = 64, .gdp_qk_dim = 128, .gdp_v_dim = 64, .mxfp4_experts = true, .moe_intermediate = 128 }), .{ .gpu = true });
    defer pack.close();
    const m: *plugin.Model = @ptrCast(@alignCast(pack.model));
    const v = m.cfg.vocab_size;
    var tokens: [24]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 23 + 5) % v);
    var whole = try cache.TestCache.init(testing.allocator, m.cfg.num_blocks);
    defer whole.deinit();
    var steps = try cache.TestCache.init(testing.allocator, m.cfg.num_blocks);
    defer steps.deinit();
    const want = try logitsOf(a, m, &whole, &tokens, 0, 0);
    _ = try logitsOf(a, m, &steps, tokens[0..17], 0, 0);
    for (17..tokens.len) |pos| {
        const got = try logitsOf(a, m, &steps, tokens[pos..][0..1], @intCast(pos), 1);
        const row = want[pos * v ..][0..v];
        try proof.expectLogitParity(got, row, v, try proof.cosineAndMaxDiff(got, row));
    }
}

/// Every row's logits of one forward, which must have run `launches` one-launch GDP rows.
fn logitsOf(a: std.mem.Allocator, m: *plugin.Model, state: *cache.TestCache, tokens: []const u32, pos: u32, launches: usize) ![]const f32 {
    var p: Profile = .{ .clock = Stopwatch.init(testing.io) };
    defer p.deinit();
    var out: abi.ForwardOut = .{};
    try plugin.runForward(m, &.{
        .mode = if (pos == 0) .prefill else .decode,
        .rows = @intCast(tokens.len),
        .tokens = .of(tokens),
        .logits = .all_rows,
        .slots = .of(&.{0}),
        .positions = .of(&.{pos}),
        .caches = .of(&.{state.handle()}),
        .cache_ops = &cache.ops,
    }, &cache.ops, &out, &p);
    if (out.hidden.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = out.hidden.ctx });
    const logits = try conformance.consumeF32(a, out.logits);
    try testing.expectEqual(launches, p.kernels.gdp_decode);
    return logits;
}
