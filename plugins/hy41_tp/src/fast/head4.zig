//! The head's likeliest token without its whole product. A second copy holds the upper halves of the head's 8-bit codes: from it every column gets a coarse
//! score, which is off by `far` times the row's length at most. The coarse leader is scored in full, and then every column that the bound does not rule
//! out, with `head_row`'s statements and so in its words. The best of these is the best of all, the first of equal ones, as `small.pickRow` finds it.
//! A head of BF16 numbers has no codes to halve: the copy gives each group of 64 a scale and 16 steps of its own, and `plain_row`'s statements score.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Array = l.Array;
const group = l.Packed.group;

/// What stands beside a head of `n` columns of `k` 8-bit codes or BF16 numbers.
pub const Upper = struct {
    /// The codes' upper halves, 8 a word, u32 `[n, k / 8]`.
    w: Array,
    /// The scales and biases that go with `w`, BF16 `[n, k / 64]` each. Null: the head's own.
    steps: ?[2]Array = null,
    /// F32 `[n]`: a column's score in full and its coarse one lie no further apart than this times the row's length.
    far: Array,
    /// No column blocked, bool `[n]`.
    free: Array,

    /// Its bytes beside 8-bit codes (`coded`) or BF16 numbers; 0 where the kernels do not serve such a head.
    pub fn bytes(n: u64, k: u64, coded: bool) u64 {
        return if (n == 0 or n % group != 0 or k % 512 != 0) 0 else n * (k / 2 + 4 + 1 + if (coded) 0 else k / group * 4);
    }

    /// Reads the head on the CPU. `g` owns the arrays. Null where a column's bound is too wide to be of use.
    pub fn of(g: *l.Graph, m: l.Packed) !?Upper {
        const n: usize = @intCast(ops.shape(m.w)[0]);
        const coded = m.scales.ctx != null;
        const k: usize = @intCast(if (coded) ops.shape(m.scales)[1] * group else ops.shape(m.w)[1]);
        if (bytes(n, k, coded) == 0 or !m.supports(@intCast(n), @intCast(k))) return error.WeightLayout;
        for ([_]Array{ m.w, m.scales, m.biases }) |x| if (x.ctx != null) try ops.eval(x);
        const codes: []const u8 = if (coded) std.mem.sliceAsBytes((mlx.mlx_array_data_uint32(m.w) orelse return error.NoData)[0 .. n * k / 4]) else &.{};
        const numbers: []const u16 = if (coded) &.{} else (mlx.mlx_array_data_bfloat16(m.w) orelse return error.NoData)[0 .. n * k];
        const steps = try g.a.alloc(u16, 2 * n * k / group);
        defer g.a.free(steps);
        const scales, const biases = .{ steps[0 .. n * k / group], steps[n * k / group ..] };
        if (coded) for ([_][]u16{ scales, biases }, [_]Array{ m.scales, m.biases }) |to, x|
            @memcpy(to, (mlx.mlx_array_data_bfloat16(x) orelse return error.NoData)[0..to.len]);
        const words = try g.a.alloc(u32, n * k / 8);
        defer g.a.free(words);
        const far = try g.a.alloc(f32, n);
        defer g.a.free(far);
        const free = try g.a.alloc(bool, n);
        defer g.a.free(free);
        @memset(free, false);
        for (far, 0..) |*o, i| {
            var left: f64 = 0;
            var all: f64 = 0;
            for (0..k / group) |j| {
                const at = i * k / group + j;
                var c: Codes = undefined;
                var x: [2]f64 = undefined;
                if (coded) {
                    c = codes[at * group ..][0..group].*;
                    x = wrong(c, wide(scales[at]), wide(biases[at]));
                } else c, scales[at], biases[at], x = stepped(numbers[at * group ..][0..group]) orelse return null;
                const two: @Vector(group / 2, u16) = @bitCast(c >> @splat(4));
                const halves: @Vector(group / 2, u8) = @truncate(two | two >> @splat(4));
                words[at * group / 8 ..][0 .. group / 8].* = @bitCast(halves);
                left += x[0];
                all += x[1];
            }
            // Both sums' roundings: at most 7 + 8 + 2 + k / 256 + 31 a side, under 140 of 2^-24 = 8.4e-6 of the summands' length for k <= 5120.
            o.* = std.math.nextAfter(f32, @floatCast((@sqrt(left) + 1e-5 * @sqrt(all)) * (1 + 1e-6)), std.math.inf(f32));
            // Room for what the GPU flushes to 0 on the way, under 1e-33 a score: the shortest row that the bound serves has a length of 1e-10.
            o.* += 1e-20;
            // The kernels' numbers stay finite for a row of up to 1e15.
            if (!(o.* < 1e6)) return null;
        }
        const rows: c_int = @intCast(n);
        const sh = [_]c_int{ rows, @intCast(k / group) };
        return .{
            .w = try g.fromSlice(u32, words, &.{ rows, @intCast(k / 8) }),
            .steps = if (coded) null else .{ try g.adopt(mlx.mlx_array_new_data(scales.ptr, &sh, 2, .bfloat16)), try g.adopt(mlx.mlx_array_new_data(biases.ptr, &sh, 2, .bfloat16)) },
            .far = try g.fromSlice(f32, far, &.{rows}),
            .free = try g.fromSlice(bool, free, &.{rows}),
        };
    }
};

const Codes = @Vector(group, u8);

/// Of a group's 64 numbers: the squares' sum of what the upper halves leave out, and of the most that a summand can be. Whole numbers but for the scale.
fn wrong(c: Codes, s: f64, b: f64) [2]f64 {
    const Wide = @Vector(group, u32);
    const low: Wide = c & @as(Codes, @splat(15));
    const high: Wide = @as(Wide, c) + @as(Wide, @splat(8));
    const n = struct {
        fn n(x: Wide) f64 {
            return @floatFromInt(@reduce(.Add, x));
        }
    }.n;
    const left = n(low * low) - 15 * n(low) + group * 7.5 * 7.5;
    return .{ s * s * left, s * s * n(high * high) + 2 * @abs(s * b) * n(high) + group * b * b };
}

/// 16 even steps from the least to the largest of a group's numbers, as codes whose upper half counts them (the lower is 0), the scale and the bias
/// that give a step's middle, and `wrong`'s two sums. Null where a number is none, or no bound would be of use.
fn stepped(numbers: *const [group]u16) ?struct { Codes, u16, u16, [2]f64 } {
    const F = @Vector(group, f32);
    const D = @Vector(group, f64);
    const x: F = @bitCast(@as(@Vector(group, u32), numbers.*) << @splat(16));
    // False for a NaN too.
    if (!@reduce(.And, @abs(x) < @as(F, @splat(1e6)))) return null;
    const low = @reduce(.Min, x);
    const scale = narrow((@reduce(.Max, x) - low) / 256);
    const bias = narrow(low + @as(f32, @floatCast(wide(scale))) / 2);
    const s, const b = .{ wide(scale), wide(bias) };
    // The kernel reads a step `h` as 16 s h + 7.5 s + b.
    const first: D = @splat(7.5 * s + b);
    const v: D = @floatCast(x);
    const h = if (s == 0) @as(D, @splat(0)) else @min(@max(@round((v - first) / @as(D, @splat(16 * s))), @as(D, @splat(0))), @as(D, @splat(15)));
    const off = @abs(v - (h * @as(D, @splat(16 * s)) + first));
    // Neither a coarse summand nor the number itself is larger than this.
    const most = (h * @as(D, @splat(16)) + @as(D, @splat(8))) * @as(D, @splat(s)) + @as(D, @splat(@abs(b))) + off;
    const steps: Codes = @intFromFloat(h);
    return .{ steps << @splat(4), scale, bias, .{ @reduce(.Add, off * off), @reduce(.Add, most * most) } };
}

fn wide(u: u16) f64 {
    return @as(f32, @bitCast(@as(u32, u) << 16));
}

/// The nearest BF16 number, the even one of two.
fn narrow(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + (u >> 16 & 1)) >> 16);
}

pub const Kernels = struct {
    coarse: l.Kernel = .{ .name = "hy41tp_head4_coarse", .inputs = &.{ "x", "w4", "s", "b" }, .outputs = &.{"near"}, .body = @embedFile("kernels/head4_coarse.metal") },
    lead: l.Kernel = .{ .name = "hy41tp_head4_lead", .inputs = &.{ "near", "blocked", "x", "w", "s", "b" }, .outputs = &.{"bar"}, .body = @embedFile("kernels/head4_lead.metal"), .header = score },
    rest: l.Kernel = .{ .name = "hy41tp_head4_rest", .inputs = &.{ "near", "bar", "far", "blocked", "x", "w", "s", "b" }, .outputs = &.{"best"}, .body = @embedFile("kernels/head4_rest.metal"), .header = score },
    lead_bf16: l.Kernel = .{ .name = "hy41tp_head4_lead_bf16", .inputs = &.{ "near", "blocked", "x", "w" }, .outputs = &.{"bar"}, .body = @embedFile("kernels/head4_lead.metal"), .header = score_bf16 },
    rest_bf16: l.Kernel = .{ .name = "hy41tp_head4_rest_bf16", .inputs = &.{ "near", "bar", "far", "blocked", "x", "w" }, .outputs = &.{"best"}, .body = @embedFile("kernels/head4_rest.metal"), .header = score_bf16 },
    last: l.Kernel = .{ .name = "hy41tp_head4_last", .inputs = &.{ "best", "from" }, .outputs = &.{"out"}, .body = @embedFile("kernels/head4_last.metal") },

    const score = @embedFile("kernels/head4_score.metal");
    const score_bf16 = @embedFile("kernels/head4_score_bf16.metal");
};
pub var kernels: Kernels = .{};

/// Every column's coarse score of the row `x`, F32 `[n]`.
pub fn coarse(g: *l.Graph, m: l.Packed, u: Upper, x: Array) !Array {
    const n, const k = .{ ops.shape(u.w)[0], ops.shape(u.w)[1] * 8 };
    const scales, const biases = u.steps orelse .{ m.scales, m.biases };
    return (try l.launch(g, &kernels.coarse, &.{ x, u.w, scales, biases }, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{.{ "K", k }}, 1, .{.{ &.{n}, .float32 }}))[0];
}

/// `small.pickRow` of `m`'s product with the row `x`, `blocked` columns (bool `[n]`) left out: F32 `[1, 4]`. A NaN never
/// wins; where nothing does, the best is minus infinity at column 0, as there. Null where it does not serve the call.
pub fn pick(g: *l.Graph, m: l.Packed, u: Upper, x: Array, blocked: ?Array, from: f32) !?Array {
    const n, const k = .{ ops.shape(u.w)[0], ops.shape(u.w)[1] * 8 };
    const shut = blocked orelse u.free;
    const coded = u.steps == null;
    if (!l.ready(g.s) or !l.is(x, .bfloat16, &.{ 1, k }) or !l.is(shut, .bool_, &.{n}) or !(if (coded) m.has(&.{n}, k, 8) else m.plain(n, k))) return null;
    const one: l.Grid = .{ .grid = .{ 1024, 1, 1 }, .group = 1024 };
    const sizes = [_]l.Int{ .{ "K", k }, .{ "N", n } };
    const near = try coarse(g, m, u, x);
    // BF16 numbers have no scales and biases, the last two of each launch.
    const less: usize = if (coded) 0 else 2;
    const lead = [_]Array{ near, shut, x, m.w, m.scales, m.biases };
    const bar = (try l.launch(g, if (coded) &kernels.lead else &kernels.lead_bf16, lead[0 .. lead.len - less], one, &sizes, 1, .{.{ &.{2}, .float32 }}))[0];
    const rest = [_]Array{ near, bar, u.far, shut, x, m.w, m.scales, m.biases };
    const best = (try l.launch(g, if (coded) &kernels.rest else &kernels.rest_bf16, rest[0 .. rest.len - less], .{ .grid = .{ n, 1, 1 }, .group = 64 }, sizes[0..1], 1, .{.{ &.{@divExact(n, 32) * 2}, .float32 }}))[0];
    return (try l.launch(g, &kernels.last, &.{ best, try g.fromSlice(f32, &.{from}, &.{1}) }, one, sizes[1..], 1, .{.{ &.{ 1, 4 }, .float32 }}))[0];
}
