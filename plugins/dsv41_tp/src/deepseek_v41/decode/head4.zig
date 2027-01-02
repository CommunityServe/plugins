//! A rank's best token of a lone row without the head's whole product, as Hy4.1's `fast/head4.zig`. A second copy holds the upper halves of the
//! head's 8-bit codes: from it every column gets a coarse score, which is off by `far` times the row's length at most. The coarse leader is scored in
//! full, and then every column that the bound does not rule out: from the pack's own BF16 weights (`HeadPart.own`), against which `far` is then taken, or
//! with a rounded head in the words of MLX's product. The best of these is the best of all, the first of equal ones, as `ends.best` finds it.
//!
//! With `Share` the ranks also tell each other what their coarse leaders reach, while they already score the rest: a column that cannot reach the higher of
//! the two is no candidate for the token. No launch waits for that, so a floor that comes late costs time and no word.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");
const ends = @import("ends.zig");
const inside = @import("../inside.zig");
const kernelSource = @import("../../kernel_text.zig").source;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const Handle = mlx.mlx_fast_metal_kernel;
const none = A{ .ctx = null };
/// The columns' inputs that share a scale and a bias.
const group = 64;
/// The numbers a rank tells the other: `bar` and zeros (dec_head4_lead_ring.metal).
const told = 4;

/// What stands beside a head of `n` columns of `k` 8-bit codes.
pub const Upper = struct {
    /// The codes' upper halves, 8 a word, u32 `[n, k / 8]`.
    w: A,
    /// F32 `[n]`: a column's score, the pack's own or that of the 8-bit codes before its rounding to 16 bits, and its coarse one lie no further apart than
    /// this times the row's length.
    far: A,

    /// Its bytes; 0 where the kernels do not serve such a head.
    pub fn bytes(n: u64, k: u64) u64 {
        return if (n < 1024 or n % group != 0 or k == 0 or k > 5120 or k % 512 != 0) 0 else n * (k / 2 + 4);
    }

    /// Reads the codes of `lin`, the rank's head, on the CPU, and the BF16 weights `own` that they were made from where those give the scores. `m` owns
    /// the arrays. Null: not served.
    pub fn of(m: *dsv41.Dsv41Model, lin: *const dsv41.Lin, own: ?A) !?Upper {
        if (lin.w.ctx == null or lin.s.ctx == null or lin.b.ctx == null or lin.qp.bits != 8 or lin.qp.group_size != group or lin.qp.mode != .affine) return null;
        const shape = mlx.getShape(lin.w);
        if (shape.len != 2) return null;
        const n: usize, const k: usize = .{ @intCast(shape[0]), @intCast(shape[1] * 4) };
        if (bytes(n, k) == 0 or !ends.is(lin.s, .bfloat16, &.{ n, k / group }) or !ends.is(lin.b, .bfloat16, &.{ n, k / group })) return null;
        if (own) |w| if (!ends.is(w, .bfloat16, &.{ n, k })) return null;
        try dsv41.evalAll(&.{ lin.w, lin.s, lin.b, own orelse lin.w });
        const exact: ?[]const u16 = if (own) |w| (mlx.mlx_array_data_bfloat16(w) orelse return error.NoData)[0 .. n * k] else null;
        const codes = std.mem.sliceAsBytes((mlx.mlx_array_data_uint32(lin.w) orelse return error.NoData)[0 .. n * k / 4]);
        const scales = (mlx.mlx_array_data_bfloat16(lin.s) orelse return error.NoData)[0 .. n * k / group];
        const biases = (mlx.mlx_array_data_bfloat16(lin.b) orelse return error.NoData)[0 .. n * k / group];
        const words = try m.gpa.alloc(u32, n * k / 8);
        defer m.gpa.free(words);
        const far = try m.gpa.alloc(f32, n);
        defer m.gpa.free(far);
        for (far, 0..) |*o, i| {
            var left: f64 = 0;
            var all: f64 = 0;
            for (0..k / group) |j| {
                const at = i * k / group + j;
                const c: Codes = codes[at * group ..][0..group].*;
                const two: @Vector(group / 2, u16) = @bitCast(c >> @splat(4));
                const halves: @Vector(group / 2, u8) = @truncate(two | two >> @splat(4));
                words[at * group / 8 ..][0 .. group / 8].* = @bitCast(halves);
                const x = if (exact) |w| wrongOwn(c, wide(scales[at]), wide(biases[at]), w[at * group ..][0..group]) else wrong(c, wide(scales[at]), wide(biases[at]));
                left += x[0];
                all += x[1];
            }
            // Both sums' roundings: at most 7 + 8 + 2 + k / 256 + 31 a side, and k / 128 + 2 + 31 for the pack's own weights, with those of the comparison
            // under 145 of 2^-24 = 8.7e-6 of the summands' length for k <= 5120.
            o.* = std.math.nextAfter(f32, @floatCast((@sqrt(left) + 1e-5 * @sqrt(all)) * (1 + 1e-6)), std.math.inf(f32));
            // The kernels' numbers stay finite for a row of up to 1e15.
            if (!(o.* < 1e6)) return null;
        }
        return .{
            .w = try m.own(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ @intCast(n), @intCast(k / 8) }, 2, .uint32)),
            .far = try m.own(mlx.mlx_array_new_data(far.ptr, &[_]c_int{@intCast(n)}, 1, .float32)),
        };
    }
};

const Codes = @Vector(group, u8);

/// Of a group's 64 numbers: the squares' sum of what the upper halves leave out, and of the most that a summand can be. Whole numbers but for the scale.
fn wrong(c: Codes, s: f64, b: f64) [2]f64 {
    const Wide = @Vector(group, u32);
    const low: Wide = c & @as(Codes, @splat(15));
    const high: Wide = @as(Wide, c) + @as(Wide, @splat(8));
    const sum = struct {
        fn sum(x: Wide) f64 {
            return @floatFromInt(@reduce(.Add, x));
        }
    }.sum;
    const left = sum(low * low) - 15 * sum(low) + group * 7.5 * 7.5;
    return .{ s * s * left, s * s * sum(high * high) + 2 * @abs(s * b) * sum(high) + group * b * b };
}

/// `wrong` against the BF16 weights `w` that the codes were made from, whatever their rounding did.
fn wrongOwn(c: Codes, s: f64, b: f64, w: *const [group]u16) [2]f64 {
    const F = @Vector(group, f64);
    const sum = struct {
        fn sum(x: F) f64 {
            const parts: [8]@Vector(group / 8, f64) = @bitCast(x);
            var all = parts[0];
            for (parts[1..]) |p| all += p;
            return @reduce(.Add, all);
        }
    }.sum;
    const bits: @Vector(group, u32) = @as(@Vector(group, u16), w.*);
    const own: F = @as(@Vector(group, f32), @bitCast(bits << @splat(16)));
    const high: F = @floatFromInt(c & @as(Codes, @splat(240)));
    const left = own - ((high + @as(F, @splat(7.5))) * @as(F, @splat(s)) + @as(F, @splat(b)));
    return .{ sum(left * left), wrong(c, s, b)[1] + sum(own * own) };
}

fn wide(u: u16) f64 {
    return @as(f32, @bitCast(@as(u32, u) << 16));
}

test "dsv41_tp head: the bound against the pack's weights covers the row that hits the look hardest, and the one against the codes does not" {
    var rng: std.Random.DefaultPrng = .init(5);
    var short: usize = 0;
    for (0..200) |_| {
        var w: [group]u16 = undefined;
        for (&w) |*o| o.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32) * 0.02)) >> 16);
        var low = std.math.inf(f64);
        var high = -low;
        for (w) |x| {
            low = @min(low, wide(x));
            high = @max(high, wide(x));
        }
        const s = (high - low) / 255;
        var codes: [group]u8 = undefined;
        // A row along the look's error meets its whole length.
        var error2: f64 = 0;
        for (&codes, w) |*c, x| {
            c.* = @trunc(@round((wide(x) - low) / s));
            const d = wide(x) - ((@as(f64, c.* & 240) + 7.5) * s + low);
            error2 += d * d;
        }
        try std.testing.expect(wrongOwn(codes, s, low, &w)[0] >= error2 * (1 - 1e-12));
        short += @intFromBool(wrong(codes, s, low)[0] < error2 * (1 - 1e-6));
    }
    try std.testing.expect(short > 50);
}

pub const SCORE = kernelSource("plugins/deepseek_v41/kernels/dec_head4_score.metal");
/// A launch's name, inputs, outputs and texts.
pub const Text = struct { name: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8 = "" };
pub const COARSE: Text = .{ .name = "dsv41tp_dec_head4_coarse", .ins = &.{ "x", "w4", "s", "b" }, .outs = &.{"near"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_coarse.metal") };
pub const LEAD: Text = .{ .name = "dsv41tp_dec_head4_lead", .ins = &.{ "near", "blocked", "x", "w", "s", "b" }, .outs = &.{"bar"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_lead.metal"), .header = SCORE };
pub const REST: Text = .{ .name = "dsv41tp_dec_head4_rest", .ins = &.{ "near", "bar", "far", "blocked", "x", "w", "s", "b" }, .outs = &.{"best"}, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_rest.metal"), .header = SCORE };
pub const LAST: Text = .{ .name = "dsv41tp_dec_head4_last", .ins = &.{"best"}, .outs = &.{ "out", "full" }, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_last.metal") };
/// `LEAD` whose `bar` crosses to the CPU, and `REST` that takes both ranks' from it. `REST_PAIR` only looks whether they are there, so it is not a text
/// that waits (`inside.build`).
pub const LEAD_RING: Text = .{ .name = "dsv41tp_dec_head4_lead_ring", .ins = LEAD.ins, .outs = LEAD.outs, .header = PAIR, .source = dsv41.patched(LEAD.source, own_bar, kernelSource("plugins/deepseek_v41/kernels/dec_head4_lead_ring.metal")) };
pub const REST_PAIR: Text = .{ .name = "dsv41tp_dec_head4_rest_pair", .ins = REST.ins ++ [_][*:0]const u8{"both"}, .outs = REST.outs, .header = PAIR, .source = kernelSource("plugins/deepseek_v41/kernels/dec_head4_rest_pair.metal") };
const LINK = inside.HEADER ++ kernelSource("plugins/deepseek_v41/kernels/dec_head4_pair.metal");
const PAIR = LINK ++ SCORE;
/// The same launches that score from the pack's BF16 weights, in f32: a column has to reach the leader's score itself, for nothing rounds it to 16 bits.
pub const SCORE_OWN = kernelSource("plugins/deepseek_v41/kernels/dec_head4_score_own.metal");
pub const LEAD_OWN = scoredFrom(LEAD, SCORE_OWN);
pub const REST_OWN = scoredFrom(REST, SCORE_OWN);
pub const LEAD_RING_OWN = scoredFrom(LEAD_RING, LINK ++ SCORE_OWN);
pub const REST_PAIR_OWN = scoredFrom(REST_PAIR, LINK ++ SCORE_OWN);

fn scoredFrom(comptime t: Text, comptime header: [:0]const u8) Text {
    const less = "y - metal::abs(y) * 0.0078126f";
    const leads = comptime std.mem.indexOf(u8, t.source, less) != null;
    return comptime .{ .name = t.name ++ "_own", .ins = t.ins, .outs = t.outs, .source = if (leads) dsv41.patched(t.source, less, "y") else t.source, .header = header };
}

const own_bar =
    \\  bar[0] = y - metal::abs(y) * 0.0078126f;
    \\  bar[1] = high > -INFINITY && sq > 1e-20f && sq < 1e30f ? metal::sqrt(sq) * 1.00001f : -1.0f;
    \\
;

pub fn build(t: Text) !Handle {
    return dsv41.buildKernel(t.name, t.ins, t.outs, t.source, t.header);
}

pub const Kernels = struct {
    coarse: Handle,
    lead: Handle,
    rest: Handle,
    last: Handle,
    lead_ring: Handle,
    rest_pair: Handle,

    /// `own`: for a head with the pack's BF16 weights beside it (`HeadPart.own`).
    pub fn init(comptime own: bool) !Kernels {
        return .{
            .coarse = try build(COARSE),
            .lead = try build(if (own) LEAD_OWN else LEAD),
            .rest = try build(if (own) REST_OWN else REST),
            .last = try build(LAST),
            .lead_ring = try build(if (own) LEAD_RING_OWN else LEAD_RING),
            .rest_pair = try build(if (own) REST_PAIR_OWN else REST_PAIR),
        };
    }

    pub fn deinit(k: Kernels) void {
        for ([_]Handle{ k.coarse, k.lead, k.rest, k.last, k.lead_ring, k.rest_pair }) |h| _ = mlx.mlx_fast_metal_kernel_free(h);
    }
};

/// The first two launches: every column's coarse score F32 `[n]`; and F32 `[2]`, what a column has to reach and the row's length, -1 where the bound
/// does not hold. `rings`: that array is about to cross to the CPU, and has two zeros behind.
pub fn look(sc: *Scope, k: *const Kernels, part: *const dsv41.HeadPart, u: Upper, x: A, mask: A, rings: bool) ![2]A {
    const n, const d = .{ part.hi - part.lo, @as(usize, @intCast(mlx.getShape(u.w)[1] * 8)) };
    const masked = mask.ctx != null;
    const near = try ends.launch(sc, k.coarse, &.{ x, u.w, part.lin.s, part.lin.b }, .{ .shape = .{ n, 0 }, .dims = 1, .dt = .float32 }, n * 8, 64, .{.{ "K", d }});
    // Without a mask the kernels do not read `blocked`.
    const bar = try ends.launch(sc, if (rings) k.lead_ring else k.lead, &.{ near, if (masked) mask else x, x, scoredBy(part), part.lin.s, part.lin.b }, .{ .shape = .{ if (rings) told else 2, 0 }, .dims = 1, .dt = .float32 }, 1024, 1024, .{ .{ "K", d }, .{ "N", n }, .{ "LO", part.lo }, .{ "MASKED", @as(usize, @intFromBool(masked)) } });
    return .{ near, bar };
}

/// The weights that give a column's score: the kernels are `Kernels.init`'s for the same.
fn scoredBy(part: *const dsv41.HeadPart) A {
    return if (part.own) |o| o.w else part.lin.w;
}

/// Gathers both ranks' `bar` F32 `[4]` in rank order, F32 `[8]`: one call more on the link, so both ranks give it or neither.
pub const Share = *const fn (bar: A) anyerror!A;

/// Whether this MLX has kernels that look at a fence themselves.
pub fn canShare() bool {
    return inside.counts() != null;
}

pub const Best = struct {
    /// `ends.best`'s words. With `Share` they are so on the rank that holds the pair's best; the other's score is lower, or equal where its columns come
    /// second.
    best: A,
    /// The columns scored in full, F32 `[1]`.
    full: A,
};

/// `ends.best` of the head's product with the normed row `x`. A NaN never wins; where nothing does, the best is minus infinity at column 0, as there.
/// Null: not served, for one rank as for the other.
pub fn pick(sc: *Scope, k: *const Kernels, part: *const dsv41.HeadPart, u: Upper, x: A, mask: A, share: ?Share) !?Best {
    const n, const d = .{ part.hi - part.lo, @as(usize, @intCast(mlx.getShape(u.w)[1] * 8)) };
    const masked = mask.ctx != null;
    std.debug.assert(share == null or part.size == 2);
    if (!ends.is(u.far, .float32, &.{n}) or !ends.is(x, .bfloat16, &.{ 1, d })) return null;
    if (masked and (!ends.covers(mask, part) or mlx.getShape(mask)[0] < part.rows * part.size)) return null;
    const near, const bar = try look(sc, k, part, u, x, mask, share != null);
    const both = if (share) |gather| try sc.keep(try gather(bar)) else none;
    if (both.ctx != null and !ends.is(both, .float32, &.{2 * told})) return error.HeadFloorShape;
    const ins = [_]A{ near, bar, u.far, if (masked) mask else x, x, scoredBy(part), part.lin.s, part.lin.b, both };
    const some = try ends.launch(sc, if (share != null) k.rest_pair else k.rest, ins[0 .. ins.len - @intFromBool(share == null)], .{ .shape = .{ n / 32 * 3, 0 }, .dims = 1, .dt = .float32 }, n, 64, .{ .{ "K", d }, .{ "LO", part.lo }, .{ "MASKED", @as(usize, @intFromBool(masked)) } });
    const best, const full = try ends.launches(2, sc, k.last, &.{some}, .{ .{ .shape = .{ 1, 2 }, .dt = .float32 }, .{ .shape = .{ 1, 0 }, .dims = 1, .dt = .float32 } }, 1024, 1024, .{.{ "N", n }});
    // No launch waits for `both`, so the last one may end before the CPU writes it: a node on the link's stream, behind the gather, holds its buffer.
    return .{ .best = if (share != null) (try sc.beside(both, best))[1] else best, .full = full };
}

/// How many columns each of a request's plain steps scored in full.
pub const Scored = struct {
    /// A reply of fewer steps tells nothing.
    const enough = 32;
    /// The last step's, which may still run.
    last: A = none,
    full: std.ArrayList(u32) = .empty,
    /// The steps whose halves shared their floors.
    shared: u32 = 0,

    /// Takes a step's count. The host has read the token of the step before by now, and so can read that one's.
    pub fn add(s: *Scored, gpa: std.mem.Allocator, count: A, shared: bool) !void {
        s.shared += @intFromBool(shared);
        try s.read(gpa);
        dsv41.hold(&s.last, count);
    }

    /// A count that is not there belongs to a step that failed: nothing waits for it.
    fn read(s: *Scored, gpa: std.mem.Allocator) !void {
        if (s.last.ctx == null) return;
        defer dsv41.hold(&s.last, none);
        var there = false;
        if (mlx._mlx_array_is_available(&there, s.last) != 0 or !there) return;
        try s.full.append(gpa, @intFromFloat((mlx.mlx_array_data_float32(s.last) orelse return error.NoData)[0]));
    }

    /// The request's line at its end. `steps`: its plain steps; one that ran twice counts twice in the rest of the line.
    pub fn end(s: *Scored, gpa: std.mem.Allocator, slot: u32, steps: u32) void {
        if (steps < enough) return;
        s.read(gpa) catch {};
        const v = s.full.items;
        std.mem.sort(u32, v, {}, std.sort.asc(u32));
        const median, const largest = if (v.len == 0) .{ 0, 0 } else .{ v[v.len / 2], v[v.len - 1] };
        kit.log.info("[head] slot={d} short {d} of {d} steps, columns in full: median {d}, largest {d}, floors shared {d}\n", .{ slot, v.len, steps, median, largest, s.shared });
    }

    pub fn deinit(s: *Scored, gpa: std.mem.Allocator) void {
        dsv41.hold(&s.last, none);
        s.full.deinit(gpa);
    }
};

test "dsv41_tp lone row, head: the copy's bytes, and no copy for a head the kernels do not serve" {
    try std.testing.expectEqual(64640 * 2564, Upper.bytes(64640, 5120));
    for ([_][2]u64{ .{ 64640, 5000 }, .{ 64650, 5120 }, .{ 64640, 5632 }, .{ 512, 5120 }, .{ 0, 5120 }, .{ 64640, 0 } }) |x| try std.testing.expectEqual(0, Upper.bytes(x[0], x[1]));
}
