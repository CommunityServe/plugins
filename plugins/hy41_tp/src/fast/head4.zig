//! The head's likeliest token without its whole product. A second copy holds the upper halves of the head's 8-bit codes: from it every column gets a coarse
//! score, which is off by `far` times the row's length at most. The coarse leader is scored in full, and then every column that the bound does not rule
//! out, with `head_row`'s statements and so in its words. The best of these is the best of all, the first of equal ones, as `small.pickRow` finds it.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const Array = l.Array;
const group = l.Packed.group;

/// What stands beside a head of `n` columns of `k` 8-bit codes.
pub const Upper = struct {
    /// The codes' upper halves, 8 a word, u32 `[n, k / 8]`.
    w: Array,
    /// F32 `[n]`: a column's score in full and its coarse one lie no further apart than this times the row's length.
    far: Array,
    /// No column blocked, bool `[n]`.
    free: Array,

    /// Its bytes; 0 where the kernels do not serve such a head.
    pub fn bytes(n: u64, k: u64) u64 {
        return if (n == 0 or n % group != 0 or k % 512 != 0) 0 else n * (k / 2 + 4 + 1);
    }

    /// Reads the head's codes on the CPU. `g` owns the arrays. Null where a column's bound is too wide to be of use.
    pub fn of(g: *l.Graph, m: l.Packed) !?Upper {
        const n: usize, const k: usize = .{ @intCast(ops.shape(m.w)[0]), @intCast(ops.shape(m.scales)[1] * group) };
        if (bytes(n, k) == 0 or !m.has(&.{@intCast(n)}, @intCast(k), 8)) return error.WeightLayout;
        for ([_]Array{ m.w, m.scales, m.biases }) |x| try ops.eval(x);
        const codes = std.mem.sliceAsBytes((mlx.mlx_array_data_uint32(m.w) orelse return error.NoData)[0 .. n * k / 4]);
        const scales = (mlx.mlx_array_data_bfloat16(m.scales) orelse return error.NoData)[0 .. n * k / group];
        const biases = (mlx.mlx_array_data_bfloat16(m.biases) orelse return error.NoData)[0 .. n * k / group];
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
                const c: Codes = codes[at * group ..][0..group].*;
                const two: @Vector(group / 2, u16) = @bitCast(c >> @splat(4));
                const halves: @Vector(group / 2, u8) = @truncate(two | two >> @splat(4));
                words[at * group / 8 ..][0 .. group / 8].* = @bitCast(halves);
                const x = wrong(c, wide(scales[at]), wide(biases[at]));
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
        return .{ .w = try g.fromSlice(u32, words, &.{ rows, @intCast(k / 8) }), .far = try g.fromSlice(f32, far, &.{rows}), .free = try g.fromSlice(bool, free, &.{rows}) };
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

fn wide(u: u16) f64 {
    return @as(f32, @bitCast(@as(u32, u) << 16));
}

pub const Kernels = struct {
    coarse: l.Kernel = .{ .name = "hy41tp_head4_coarse", .inputs = &.{ "x", "w4", "s", "b" }, .outputs = &.{"near"}, .body = @embedFile("kernels/head4_coarse.metal") },
    lead: l.Kernel = .{ .name = "hy41tp_head4_lead", .inputs = &.{ "near", "blocked", "x", "w", "s", "b" }, .outputs = &.{"bar"}, .body = @embedFile("kernels/head4_lead.metal"), .header = score },
    rest: l.Kernel = .{ .name = "hy41tp_head4_rest", .inputs = &.{ "near", "bar", "far", "blocked", "x", "w", "s", "b" }, .outputs = &.{"best"}, .body = @embedFile("kernels/head4_rest.metal"), .header = score },
    last: l.Kernel = .{ .name = "hy41tp_head4_last", .inputs = &.{ "best", "from" }, .outputs = &.{"out"}, .body = @embedFile("kernels/head4_last.metal") },

    const score = @embedFile("kernels/head4_score.metal");
};
pub var kernels: Kernels = .{};

/// Every column's coarse score of the row `x`, F32 `[n]`.
pub fn coarse(g: *l.Graph, m: l.Packed, u: Upper, x: Array) !Array {
    const n, const k = .{ ops.shape(u.w)[0], ops.shape(u.w)[1] * 8 };
    return (try l.launch(g, &kernels.coarse, &.{ x, u.w, m.scales, m.biases }, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{.{ "K", k }}, 1, .{.{ &.{n}, .float32 }}))[0];
}

/// `small.pickRow` of `m`'s product with the row `x`, `blocked` columns (bool `[n]`) left out: F32 `[1, 4]`. A NaN never
/// wins; where nothing does, the best is minus infinity at column 0, as there. Null where it does not serve the call.
pub fn pick(g: *l.Graph, m: l.Packed, u: Upper, x: Array, blocked: ?Array, from: f32) !?Array {
    const n, const k = .{ ops.shape(u.w)[0], ops.shape(u.w)[1] * 8 };
    const shut = blocked orelse u.free;
    if (!l.ready(g.s) or !l.is(x, .bfloat16, &.{ 1, k }) or !l.is(shut, .bool_, &.{n}) or !m.has(&.{n}, k, 8)) return null;
    const one: l.Grid = .{ .grid = .{ 1024, 1, 1 }, .group = 1024 };
    const sizes = [_]l.Int{ .{ "K", k }, .{ "N", n } };
    const near = try coarse(g, m, u, x);
    const bar = (try l.launch(g, &kernels.lead, &.{ near, shut, x, m.w, m.scales, m.biases }, one, &sizes, 1, .{.{ &.{2}, .float32 }}))[0];
    const best = (try l.launch(g, &kernels.rest, &.{ near, bar, u.far, shut, x, m.w, m.scales, m.biases }, .{ .grid = .{ n, 1, 1 }, .group = 64 }, sizes[0..1], 1, .{.{ &.{@divExact(n, 32) * 2}, .float32 }}))[0];
    return (try l.launch(g, &kernels.last, &.{ best, try g.fromSlice(f32, &.{from}, &.{1}) }, one, sizes[1..], 1, .{.{ &.{ 1, 4 }, .float32 }}))[0];
}
