//! `DSV41TP_EXPERT_VOTE`, the plugin's one setting. Off by default, because it is lossy: a grouped round reads fewer
//! experts, and a reply then depends on the requests it shares a round with.
//!
//! Every row routes as usual first. An expert stays when a row has it among its `best` strongest picks or two rows picked
//! it. The rows then route again with the other experts last, so a row's strongest picks never move, and a weak pick no
//! other row shares moves to the row's next best expert that is read anyway. The weights are normalized over the new picks.
//! From `from` rows on a second rule also moves weak picks that only two rows share.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const dsv41 = @import("deepseek_v41.zig");
const testing = std.testing;

const Kernel = mlx.mlx_fast_metal_kernel;

/// `ROUTE_SOURCE` with every expert `picks` does not keep put behind the kept ones. They stay in reach for a row with
/// fewer than K kept experts.
///
/// Each threadgroup counts the picks once, a thread every so many of them: an expert's rows, a strong pick as more than `ALONE`.
const SOURCE = dsv41.patched(dsv41.patched(dsv41.ROUTE_SOURCE, "float s = 0.0f, v = -INFINITY;\n",
    \\threadgroup atomic_uint t_rows[1024];
    \\atomic_store_explicit(&t_rows[e], 0u, memory_order_relaxed);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int i = e; i < int(picks_shape[0]) * K; i += int(threads_per_threadgroup.x)) {
    \\  const uint p = picks[i];
    \\  if (p < uint(E)) atomic_fetch_add_explicit(&t_rows[p], i % K < BEST ? uint(ALONE) + 1u : 1u, memory_order_relaxed);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\float s = 0.0f, v = -INFINITY;
    \\
), "  t_s[e] = s;\n",
    \\  t_s[e] = s;
    \\  if (atomic_load_explicit(&t_rows[e], memory_order_relaxed) <= uint(ALONE)) v -= 10000.0f;
    \\
);

pub fn build() !Kernel {
    return dsv41.buildKernel("dsv41tp_route_vote", &.{ "logits", "bias", "scal", "picks" }, &.{ "idx", "wts" }, SOURCE, "");
}

/// What one round routes by: a row's `best` strongest picks stay, and an expert at most `alone` rows picked moves.
pub const Rule = struct { best: usize, alone: usize = 1 };

pub const Setting = struct {
    /// The picks a row always keeps; 0: no vote.
    best: u8 = 0,
    /// The picks a row keeps from `from` rows on, where picks two rows share move too; 0: one rule for all rounds.
    pairs: u8 = 0,
    from: u8 = 0,

    pub fn requested() Setting {
        return parse(environment());
    }

    /// One line at load for a value that turns the vote off, which a round would not show.
    pub fn logUnusable() void {
        const value = environment();
        if (unusable(value)) log.warn("[dsv41_tp] DSV41TP_EXPERT_VOTE={s} cannot be used: the vote is off\n", .{value});
    }

    fn environment() []const u8 {
        return if (std.c.getenv("DSV41TP_EXPERT_VOTE")) |v| std.mem.span(v) else "";
    }

    fn unusable(value: []const u8) bool {
        return value.len > 0 and parse(value).best == 0;
    }

    /// "3", or "3,1,65" with the second rule's picks and the rows it starts at. One to 5 picks, 33 to 128 rows; anything
    /// else turns the vote off.
    fn parse(value: []const u8) Setting {
        var parts = std.mem.splitScalar(u8, value, ',');
        var s: Setting = .{ .best = number(parts.next().?, 1, 5) orelse return .{} };
        if (parts.next()) |p| {
            s.pairs = number(p, 1, 5) orelse return .{};
            s.from = number(parts.next() orelse "", 33, 128) orelse return .{};
        }
        return if (parts.next() == null) s else .{};
    }

    fn number(v: []const u8, least: u8, most: u8) ?u8 {
        const n = std.fmt.parseInt(u8, v, 10) catch return null;
        return if (n >= least and n <= most) n else null;
    }

    pub fn rule(s: Setting, rows: usize) Rule {
        return if (s.pairs > 0 and rows >= s.from) .{ .best = s.pairs, .alone = 2 } else .{ .best = s.best };
    }

    /// Both ranks route alike only under the same setting: the load check compares this.
    pub fn word(s: Setting) i32 {
        return @as(i32, s.from) << 16 | @as(i32, s.pairs) << 8 | s.best;
    }
};

var engaged: [2][2]bool = @splat(@splat(false));

/// Logs the first round each rule routed, a draft's apart from the trunk's.
pub fn note(rows: usize, r: Rule, rank: usize, draft: bool) void {
    const seen = &engaged[@intFromBool(draft)][r.alone - 1];
    if (seen.*) return;
    seen.* = true;
    log.info("[dsv41-expert-vote] {s} engaged rows={d} best={d} alone={d} rank={d}\n", .{ if (draft) "drafts" else "LOSSY", rows, r.best, r.alone, rank });
}

test "expert vote: one to five protected picks turn it on, and only wide rounds move pairs" {
    for ([_][]const u8{ "", "0", "6", "-1", "true", "3x", ",", "3,", ",2", "3,2", "3,0,65", "0,2,65", "3,6,65", "3,2,1", "3,2,32", "3,2,129", "3,2,", "3,1,65,3", "3, 2, 65" }) |v| try testing.expectEqual(Setting{}, Setting.parse(v));
    try testing.expectEqual(Setting{ .best = 1 }, Setting.parse("1"));
    try testing.expectEqual(Setting{ .best = 5 }, Setting.parse("5"));
    const both: Setting = .parse("3,1,65");
    try testing.expectEqual(Setting{ .best = 3, .pairs = 1, .from = 65 }, both);
    for ([_]usize{ 33, 64 }) |n| try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, both.rule(n));
    for ([_]usize{ 65, 128, 160, 384 }) |n| {
        try testing.expectEqual(Rule{ .best = 1, .alone = 2 }, both.rule(n));
        try testing.expectEqual(Rule{ .best = 3, .alone = 1 }, Setting.parse("3").rule(n));
    }
    try testing.expectEqual(0, Setting.parse("").word());
    const settings = [_][]const u8{ "", "1", "3", "3,1,65", "3,1,66", "3,2,65", "2,1,65" };
    for (settings, 0..) |a, i| for (settings[0..i]) |b| try testing.expect(Setting.parse(a).word() != Setting.parse(b).word());
}

test "expert vote: a value that is set and gives no vote is unusable, an empty one is not" {
    for ([_][]const u8{ "0", "6", "3x", "3,2", "3,1,65,3", "3, 1, 65" }) |v| try testing.expect(Setting.unusable(v));
    for ([_][]const u8{ "", "3", "3,1,65" }) |v| try testing.expect(!Setting.unusable(v));
}

const t_rows = 384;
const t_experts = 384;
const t_k = 6;
const Picks = [t_rows][t_k]u32;

/// One row's picks on the CPU, the experts outside `keep` last.
fn pick(z: []const f32, bias: []const f32, keep: ?*const [t_experts]bool, out: *[t_k]u32) void {
    for (out, 0..) |*o, r| {
        var top = -std.math.inf(f64);
        for (z, bias, 0..) |x, b, e| {
            if (std.mem.indexOfScalar(u32, out[0..r], @intCast(e)) != null) continue;
            const v = @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(@as(f64, x))))) + b - @as(f64, if (keep) |k| (if (k[e]) 0 else 10000) else 0);
            if (v > top) {
                top = v;
                o.* = @intCast(e);
            }
        }
    }
}

fn kept(picks: []const [t_k]u32, rule: Rule) [t_experts]bool {
    var rows: [t_experts]usize = @splat(0);
    var keep: [t_experts]bool = @splat(false);
    for (picks) |row| for (row, 0..) |e, r| {
        rows[e] += 1;
        if (r < rule.best or rows[e] > rule.alone) keep[e] = true;
    };
    return keep;
}

/// Logits with a few popular experts, as real rounds have.
fn draw(rnd: std.Random, z: *[t_rows][t_experts]f32, bias: *[t_experts]f32) void {
    var popular: [t_experts]f32 = undefined;
    for (&popular, bias) |*p, *b| {
        p.* = rnd.floatNorm(f32) - 2;
        b.* = 0.05 * rnd.floatNorm(f32);
    }
    for (z) |*row| for (row, popular) |*x, p| {
        x.* = p + 1.2 * rnd.floatNorm(f32);
    };
}

fn used(picks: *const Picks) usize {
    var seen: std.StaticBitSet(t_experts) = .empty;
    for (picks) |row| for (row) |e| seen.set(e);
    return seen.count();
}

test "expert vote: strong and shared picks stay, weak picks of one to three rows move to an expert that is read" {
    var prng: std.Random.DefaultPrng = .init(11);
    var z: [t_rows][t_experts]f32 = undefined;
    var bias: [t_experts]f32 = undefined;
    draw(prng.random(), &z, &bias);
    var before: Picks = undefined;
    for (&z, &before) |*row, *p| pick(row, &bias, null, p);
    for (1..6) |best| for (1..4) |alone| {
        const keep = kept(&before, .{ .best = best, .alone = alone });
        var after: Picks = undefined;
        for (&z, &after) |*row, *p| pick(row, &bias, &keep, p);
        try testing.expect(used(&after) < used(&before));
        for (before, after) |b, a| {
            try testing.expectEqualSlices(u32, b[0..best], a[0..best]);
            for (b) |e| if (keep[e]) try testing.expect(std.mem.indexOfScalar(u32, &a, e) != null);
            for (a, 0..) |e, r| try testing.expect(keep[e] and std.mem.indexOfScalar(u32, a[0..r], e) == null);
        }
    };
}

test "expert vote: the launch routes as the rule does, and a row short of kept experts still gets six" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    const kern = try build();
    defer _ = mlx.mlx_fast_metal_kernel_free(kern);
    const plain = try dsv41.buildKernel("dsv41tp_route", &.{ "logits", "bias", "scal" }, &.{ "idx", "wts" }, dsv41.ROUTE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(plain);
    var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng: std.Random.DefaultPrng = .init(23);
    var z: [t_rows][t_experts]f32 = undefined;
    var bias: [t_experts]f32 = undefined;
    draw(prng.random(), &z, &bias);
    for ([_]usize{ 33, 128, 193, 256, t_rows }) |rows| for ([_]Rule{ .{ .best = 1 }, .{ .best = 3 }, .{ .best = 5 }, .{ .best = 2, .alone = 2 }, .{ .best = 4, .alone = 2 }, .{ .best = 1, .alone = 3 } }) |rule| {
        const logits = try sc.keep(mlx.mlx_array_new_data(&z, &[_]c_int{ @intCast(rows), t_experts }, 2, .float32));
        const gate: dsv41.Gate = .{ .bias = try sc.keep(mlx.mlx_array_new_data(&bias, &[_]c_int{ 1, t_experts }, 2, .float32)), .scale = 2.5, .k = t_k, .norm = true };
        const first = try dsv41.routeOn(&sc, plain, gate, logits, null);
        const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .rule = rule });
        try dsv41.evalAll(&.{ first.idx, second.idx, second.wts });
        var before: Picks = undefined;
        for (z[0..rows], before[0..rows]) |*row, *p| pick(row, &bias, null, p);
        const keep = kept(before[0..rows], rule);
        const a = mlx.mlx_array_data_uint32(first.idx).?;
        const b = mlx.mlx_array_data_uint32(second.idx).?;
        const w = mlx.mlx_array_data_float32(second.wts).?;
        for (0..rows) |i| {
            var want: [t_k]u32 = undefined;
            pick(&z[i], &bias, &keep, &want);
            try testing.expectEqualSlices(u32, &before[i], a[i * t_k ..][0..t_k]);
            try testing.expectEqualSlices(u32, &want, b[i * t_k ..][0..t_k]);
            var sum: f32 = 0;
            for (w[i * t_k ..][0..t_k]) |v| sum += v;
            try testing.expectApproxEqAbs(2.5, sum, 1e-4);
        }
    };
    // Every row has the same best pick and shares no other, so one expert is kept and five picks come from the rest.
    const wide = 40;
    var alone: [wide][t_experts]f32 = @splat(@splat(-20));
    for (&alone, 0..) |*row, i| {
        row[0] = 9;
        for (0..t_k - 1) |j| row[1 + i * (t_k - 1) + j] = @floatFromInt(8 - j);
    }
    const none: [t_experts]f32 = @splat(0);
    const logits = try sc.keep(mlx.mlx_array_new_data(&alone, &[_]c_int{ wide, t_experts }, 2, .float32));
    const gate: dsv41.Gate = .{ .bias = try sc.keep(mlx.mlx_array_new_data(&none, &[_]c_int{ 1, t_experts }, 2, .float32)), .scale = 2.5, .k = t_k, .norm = true };
    const first = try dsv41.routeOn(&sc, plain, gate, logits, null);
    const second = try dsv41.routeOn(&sc, kern, gate, logits, .{ .picks = first.idx, .rule = .{ .best = 1 } });
    try dsv41.evalAll(&.{ first.idx, second.idx });
    const a = mlx.mlx_array_data_uint32(first.idx).?[0 .. wide * t_k];
    try testing.expectEqualSlices(u32, a, mlx.mlx_array_data_uint32(second.idx).?[0 .. wide * t_k]);
}
