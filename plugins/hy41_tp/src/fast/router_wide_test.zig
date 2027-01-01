//! `router_wide` at the release's widths against a float64 result from the same numbers, and the choice of it.

const std = @import("std");
const kit = @import("mlx_serve");
const wide = @import("router_wide.zig");
const experts = @import("experts.zig");
const ff = @import("../experts.zig");
const forms = @import("../forms.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const t = std.testing;
const hidden = 3072;
const bank = 512;

fn numbers(comptime T: type, x: l.Array) ![]const T {
    try kit.mlx.check(kit.mlx.mlx_array_eval(x));
    const data = if (T == u32) kit.mlx.mlx_array_data_uint32(x) else kit.mlx.mlx_array_data_float32(x);
    return data.?[0..kit.mlx.mlx_array_size(x)];
}

/// How many of `got`'s numbers of the rows `which` are further from the float64 sum than F32 sums of their terms may be.
fn off(got: []const f32, w: []const f32, x: []const f32, which: []const usize) usize {
    var n: usize = 0;
    for (which) |r| for (0..bank) |e| {
        var want: f64 = 0;
        var size: f64 = 0;
        for (w[e * hidden ..][0..hidden], x[r * hidden ..][0..hidden]) |a, b| {
            want += @as(f64, a) * b;
            size += @abs(@as(f64, a) * b);
        }
        // A number that is none counts too.
        n += @intFromBool(!(@abs(got[r * bank + e] - want) <= 1e-6 * size));
    };
    return n;
}

test "hy41_tp gpu router_wide: every width gives the float64 sums to F32's rounding, and a planted fault does not" {
    try tk.needNax();
    var host = tk.Host.init(197);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(wide.most * hidden, 1);
    // Whole tiles, half ones (up to 16 rows) and single rows behind them.
    for ([_]usize{ 33, 48, 49, 64, 97, 126, 128, 144, 161, 192, 257, 384 }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const router = try tk.bf16Array(&g, w, &.{ bank, hidden });
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ @intCast(rows), hidden });
        const which = [_]usize{ 0, 15, 16, 31, 32, rows / 2, (rows - 1) / 32 * 32, rows - 1 };
        const y = (try wide.affinities(&g, router, row)) orelse return error.Declined;
        try t.expect(l.is(y, .float32, &.{ @intCast(rows), bank }));
        const got = try numbers(f32, y);
        try t.expectEqual(0, off(got, w, x, &which));
        // The rows between those: beside today's product. Both are within 1e-6 of a sum of sizes near 39.
        const today = try numbers(f32, try ff.affinities(&g, try g.astype(router, .float32), try g.astype(row, .float32)));
        for (got, today) |a, b| try t.expectApproxEqAbs(b, a, 1e-4);
        for ([_][2][]const u8{
            // Every tile multiplies the first one's rows. A row left out would not do: a reused buffer can hold its right numbers.
            .{ "x + size_t(r0) * K", "x" },
            .{ "p < SPLIT; ++p", "p < SPLIT - 1; ++p" },
        }) |fault| {
            const held = wide.kernel;
            wide.kernel = try host.faulty(&held, fault[0], fault[1]);
            defer wide.kernel = held;
            try t.expect(off(try numbers(f32, (try wide.affinities(&g, router, row)) orelse return error.Declined), w, x, &which) > 0);
        }
    }
}

test "hy41_tp gpu router_wide: picks and weights keep their words on the plain path and the same experts on the matrix units" {
    try tk.needNax();
    var host = tk.Host.init(22);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(385 * hidden, 1);
    const bias = try host.normal(bank, 0.05);
    var cfg: @import("../../config.zig").Config = undefined;
    cfg.num_experts_per_tok = experts.topk;
    cfg.routed_scaling_factor = 3.998;
    for ([_]usize{ 32, 33, 128, 192, 384, 385 }) |rows| {
        errdefer std.debug.print("{d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const r: c_int = @intCast(rows);
        var m: ff.Experts = undefined;
        m.narrow = try tk.bf16Array(&g, w, &.{ bank, hidden });
        m.router = try g.astype(m.narrow.?, .float32);
        m.bias = try g.fromSlice(f32, bias, &.{bank});
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ r, hidden });
        const plain = (try experts.route(&g, try ff.affinities(&g, m.router, try g.astype(row, .float32)), m.bias, 3.998)) orelse return error.Declined;
        const served = rows >= 22 and rows <= 384;
        for ([_]bool{ false, true }) |large| {
            const on = served and (rows <= 32 or large);
            try t.expectEqual(on, wide.takes(rows, large));
            const to = try ff.route(&g, &cfg, &m, row, large);
            const ids = try numbers(u32, to.ids);
            if (!on) {
                try t.expectEqualSlices(u32, try numbers(u32, plain.ids), ids);
                try t.expectEqualSlices(f32, try numbers(f32, plain.weights), try numbers(f32, to.weights));
                continue;
            }
            // The order within a row's 16 may differ where two are equal to F32's rounding, and so may the last of them.
            var other: usize = 0;
            for (0..rows) |i| for (ids[i * experts.topk ..][0..experts.topk]) |e| {
                other += @intFromBool(std.mem.indexOfScalar(u32, (try numbers(u32, plain.ids))[i * experts.topk ..][0..experts.topk], e) == null);
            };
            try t.expect(other <= 1);
        }
    }
}

test "hy41_tp router_wide: 9 to 21 join, all groups use tiles at 22 to 32, larger groups through 384" {
    for (0..386) |r| {
        try t.expectEqual(r > 8 and r <= 21, experts.joinedRoute(r));
        for (1..7) |users| try t.expectEqual(r >= 22 and r <= (if (users <= 4) @as(usize, 32) else 384), wide.takes(r, forms.large(users)));
    }
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const router = try g.zeros(&.{ bank, hidden }, .bfloat16);
    const rows = try g.zeros(&.{ 40, hidden }, .bfloat16);
    const none: ?l.Array = null;
    try t.expectEqual(none, try wide.affinities(&g, try g.astype(router, .float32), rows));
    try t.expectEqual(none, try wide.affinities(&g, router, try g.astype(rows, .float32)));
    try t.expectEqual(none, try wide.affinities(&g, router, try g.zeros(&.{ 21, hidden }, .bfloat16)));
    try t.expectEqual(none, try wide.affinities(&g, try g.zeros(&.{ bank, 320 }, .bfloat16), try g.zeros(&.{ 40, 320 }, .bfloat16)));
}

test "hy41_tp gpu router_wide: router words through 21 and matrix unit sums from 22, checked against float64" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    var host = tk.Host.init(197);
    defer host.deinit();
    const w = try host.normal(bank * hidden, 0.02);
    const x = try host.normal(32 * hidden, 1);
    const bias = try host.normal(bank, 0.05);
    var cfg: @import("../../config.zig").Config = undefined;
    cfg.num_experts_per_tok = experts.topk;
    cfg.routed_scaling_factor = 3.998;
    for (17..33) |rows| {
        errdefer std.debug.print("router {d} rows\n", .{rows});
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var m: ff.Experts = undefined;
        m.narrow = try tk.bf16Array(&g, w, &.{ bank, hidden });
        m.router = try g.astype(m.narrow.?, .float32);
        m.bias = try g.fromSlice(f32, bias, &.{bank});
        const row = try tk.bf16Array(&g, x[0 .. rows * hidden], &.{ @intCast(rows), hidden });
        forms.probe = .{ .old = if (rows <= 21) .route else .wide };
        const plain = try ff.route(&g, &cfg, &m, row, true);
        try t.expectEqual(0, forms.probe.route + forms.probe.wide);
        const old = try numbers(u32, plain.ids);
        forms.probe = .{};
        const to = try ff.route(&g, &cfg, &m, row, true);
        try t.expectEqual(@as(usize, @intFromBool(rows <= 21)), forms.probe.route);
        try t.expectEqual(@as(usize, @intFromBool(rows >= 22)), forms.probe.wide);
        const ids = try numbers(u32, to.ids);
        if (rows <= 21) {
            try t.expectEqualSlices(u32, old, ids);
            try t.expectEqualSlices(f32, try numbers(f32, plain.weights), try numbers(f32, to.weights));
            for (try numbers(u32, to.twice.?), ids) |twice, id| try t.expectEqual(2 * id, twice);
        } else {
            const logits = (try wide.affinities(&g, m.narrow.?, row)) orelse return error.Declined;
            try t.expectEqual(0, off(try numbers(f32, logits), w, x, &.{ 0, 16, rows - 1 }));
            const want = (try experts.route(&g, logits, m.bias, 3.998)) orelse return error.Declined;
            try t.expectEqualSlices(u32, try numbers(u32, want.ids), ids);
            try t.expectEqualSlices(f32, try numbers(f32, want.weights), try numbers(f32, to.weights));
            var other: usize = 0;
            for (0..rows) |i| for (ids[i * experts.topk ..][0..experts.topk]) |e| {
                other += @intFromBool(std.mem.indexOfScalar(u32, old[i * experts.topk ..][0..experts.topk], e) == null);
            };
            try t.expect(other <= 1);
        }
    }
}
