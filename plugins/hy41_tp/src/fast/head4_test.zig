//! `head4.pick` against the head's whole product and `small.pickRow`, on rows made to be hard for it.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const head = @import("head.zig");
const head4 = @import("head4.zig");
const small = @import("small.zig");
const tk = @import("testkit.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const t = std.testing;
const inf = std.math.inf(f32);

const Case = struct { name: []const u8, x: []f32, blocked: ?[]bool = null };

/// A head with three equal columns, 41, 73 and 700, and its rows.
const Rows = struct {
    m: tk.Matrix,
    cases: std.ArrayList(Case) = .empty,

    const n = 1024;
    const k = 512;
    /// Columns made the best one while their coarse score is as wrong as the bound allows.
    const hidden = [_]usize{ 5, 300, 900, 1023 };

    fn init(h: *tk.Host) !Rows {
        const m = try h.matrix(n, k, 8, 1);
        for ([_]usize{ 73, 700 }) |c| {
            @memcpy(m.codes[c * k ..][0..k], m.codes[41 * k ..][0..k]);
            for ([_][]f32{ m.scales, m.biases }) |x| @memcpy(x[c * k / 64 ..][0 .. k / 64], x[41 * k / 64 ..][0 .. k / 64]);
        }
        m.pack();
        var r: Rows = .{ .m = m };
        for ([_]f32{ 0.01, 1, 30 }) |spread| try r.add(h, "drawn", try h.normal(k, spread));
        for ([_]f32{ 0.4, -0.4 }) |s| try r.add(h, "three equal columns", try r.along(h, 41, s));
        try r.add(h, "the first of the equal ones blocked", try r.along(h, 41, 0.4));
        r.last().blocked = try shut(h, &.{41});
        try r.add(h, "the best column blocked", try r.along(h, 5, 0.4));
        r.last().blocked = try shut(h, &.{5});
        try r.add(h, "a third of the columns blocked", try h.normal(k, 1));
        const some = try shut(h, &.{});
        for (some, 0..) |*b, i| b.* = i % 3 == 0;
        r.last().blocked = some;
        try r.add(h, "every column blocked", try h.normal(k, 1));
        const all = try shut(h, &.{});
        @memset(all, true);
        r.last().blocked = all;
        for (hidden) |c| try r.add(h, "hidden", try r.hide(h, c));
        const none = try h.alloc(f32, k);
        @memset(none, 0);
        try r.add(h, "zeros", none);
        // On either side of the shortest and the longest row that the bound serves, 1e-10 and 1e15.
        for ([_]f32{ 1e-10, 1e15 }) |length| {
            try r.add(h, "just within the limits", try measured(h, if (length < 1) 1.02 * length else 0.98 * length));
            try r.add(h, "squares just past the limits", try measured(h, if (length < 1) 0.98 * length else 1.02 * length));
        }
        // Past it every column stays open.
        try r.add(h, "numbers below the normal ones", try h.normal(k, 1e-39));
        try r.add(h, "squares that vanish", try h.normal(k, 1e-25));
        try r.add(h, "squares past F32", try h.normal(k, 1e25));
        for ([_]f32{ std.math.nan(f32), inf, -inf }) |odd| {
            const x = try h.normal(k, 1);
            x[77] = odd;
            try r.add(h, "a NaN or infinite number", x);
        }
        // Some of the scores pass F32's largest number, then all of them.
        for ([_]f32{ 1e35, 2e35, 1e36 }) |spread| try r.add(h, "scores past F32", try h.normal(k, spread));
        return r;
    }

    /// A drawn row of `length`.
    fn measured(h: *tk.Host, length: f32) ![]f32 {
        const x = try h.normal(k, 1);
        var sq: f32 = 0;
        for (x) |v| sq += v * v;
        for (x) |*v| v.* = tk.bf16(v.* * (length / @sqrt(sq)));
        return x;
    }

    fn add(r: *Rows, h: *tk.Host, name: []const u8, x: []f32) !void {
        try r.cases.append(h.arena.allocator(), .{ .name = name, .x = x });
    }

    fn last(r: *Rows) *Case {
        return &r.cases.items[r.cases.items.len - 1];
    }

    fn shut(h: *tk.Host, columns: []const usize) ![]bool {
        const b = try h.alloc(bool, n);
        @memset(b, false);
        for (columns) |c| b[c] = true;
        return b;
    }

    /// Column `c` times `s`, and some noise.
    fn along(r: *const Rows, h: *tk.Host, c: usize, s: f32) ![]f32 {
        const x = try h.normal(k, 0.02);
        for (x, 0..) |*v, j| v.* = tk.bf16(v.* + s * @as(f32, @floatCast(r.m.at(c, j))));
        return x;
    }

    /// A row that lies along what column `c`'s coarse form leaves out, turned towards the column until it is just the best.
    fn hide(r: *const Rows, h: *tk.Host, c: usize) ![]f32 {
        var left: [k]f64 = undefined;
        var own: [k]f64 = undefined;
        for (&left, &own, 0..) |*e, *u, j| {
            e.* = (7.5 - @as(f64, @floatFromInt(r.m.codes[c * k + j] & 15))) * r.m.scales[(c * k + j) / 64];
            u.* = r.m.at(c, j);
        }
        for ([_]*[k]f64{ &left, &own }) |v| {
            var sum: f64 = 0;
            for (v) |a| sum += a * a;
            for (v) |*a| a.* /= @sqrt(sum);
        }
        // Each column's scores with both parts: the best is found without another product.
        var most: f64 = 0;
        const at_own = r.m.dot(c, &own);
        const at_left = r.m.dot(c, &left);
        for (0..n) |i| {
            if (i == c) continue;
            // g own - 40 left: column c wins from this g on.
            const gain = at_own - r.m.dot(i, &own);
            if (gain > 0) most = @max(most, 40 * (at_left - r.m.dot(i, &left)) / gain);
        }
        const x = try h.alloc(f32, k);
        for (x, left, own) |*v, e, u| v.* = tk.bf16(@floatCast(most * 1.002 * u - 40 * e));
        return x;
    }
};

const Got = struct { score: f32, column: f32 };

fn read(y: l.Array, g: *l.Graph) !Got {
    const c = try g.contiguous(y);
    try ops.eval(c);
    const v = mlx.mlx_array_data_float32(c) orelse return error.NoData;
    return .{ .score = v[0], .column = v[1] };
}

/// Today's best of the row and `head4`'s.
fn both(g: *l.Graph, w: l.Packed, u: head4.Upper, c: Case, from: f32) ![2]Got {
    const n = ops.shape(w.w)[0];
    const x = try tk.bf16Array(g, c.x, &.{ 1, @intCast(c.x.len) });
    const blocked: ?l.Array = if (c.blocked) |b| try g.fromSlice(bool, b, &.{n}) else null;
    var logits = try head.times(g, w, x, 8);
    if (blocked) |b| logits = try g.where(b, try g.scalarLike(logits, -inf), logits);
    return .{ try read((try small.pickRow(g, logits, from)) orelse return error.Declined, g), try read((try head4.pick(g, w, u, x, blocked, from)) orelse return error.Declined, g) };
}

test "hy41_tp gpu one row, head4: the score and the column of the whole product, also of equal, blocked, hidden and infinite ones" {
    try tk.needNax();
    var h = tk.Host.init(80);
    defer h.deinit();
    const rows: Rows = try .init(&h);
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    const w = try rows.m.arrays(&held, &.{Rows.n});
    const u: head4.Upper = (try head4.Upper.of(&held, w)).?;
    var hid: usize = 0;
    for (rows.cases.items) |c| for ([_]f32{ 0, 60416 }) |from| {
        var g = held.scope();
        defer g.deinit();
        const r = try both(&g, w, u, c, from);
        errdefer std.debug.print("{s}: {any}\n", .{ c.name, r });
        try t.expect(std.meta.eql(r[0], r[1]));
        if (std.mem.eql(u8, c.name, "every column blocked")) try t.expectEqual(Got{ .score = -inf, .column = from }, r[1]);
        // A NaN is no score: with every one a NaN both say the first column.
        if (std.mem.startsWith(u8, c.name, "a NaN") and std.math.isNan(c.x[77])) try t.expectEqual(Got{ .score = -inf, .column = from }, r[1]);
        if (std.mem.eql(u8, c.name, "hidden") and from == 0) {
            try t.expectEqual(@as(f32, @floatFromInt(Rows.hidden[hid])), r[1].column);
            hid += 1;
        }
    };
    try t.expectEqual(Rows.hidden.len, hid);
}

/// How far the coarse scores of `x` lie from the scores in full, at most, as a part of each column's bound.
fn worst(g: *l.Graph, w: l.Packed, u: head4.Upper, x: []const f32) !f64 {
    const row = try tk.bf16Array(g, x, &.{ 1, Rows.k });
    var length: f64 = 0;
    for (x) |v| length += @as(f64, tk.bf16(v)) * tk.bf16(v);
    var got: [3][]const f32 = undefined;
    for (&got, [_]l.Array{ try head.times(g, w, row, 8), try head4.coarse(g, w, u, row), u.far }) |*o, y| {
        const c = try g.contiguous(y);
        try ops.eval(c);
        o.* = (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..Rows.n];
    }
    var most: f64 = 0;
    for (got[0], got[1], got[2]) |full, near, far| most = @max(most, @abs(@as(f64, full) - near) / (far * @sqrt(length)));
    return most;
}

test "hy41_tp gpu one row, head4: no column's coarse score lies further off than its bound, also for the rows along what it leaves out" {
    try tk.needNax();
    var h = tk.Host.init(84);
    defer h.deinit();
    const m = try h.matrix(Rows.n, Rows.k, 8, 0.05);
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    const w = try m.arrays(&held, &.{Rows.n});
    const u: head4.Upper = (try head4.Upper.of(&held, w)).?;
    const swapped = try h.faulty(&head4.kernels.coarse, "(c >> (4 * j)) & 15u", "(c >> (4 * (j ^ 1))) & 15u");
    const was = head4.kernels.coarse;
    defer head4.kernels.coarse = was;
    // Drawn rows, then for every 16th column the row that its upper halves are the most wrong for.
    for (0..8 + Rows.n / 16) |i| {
        var g = held.scope();
        defer g.deinit();
        const x = try h.normal(Rows.k, 1);
        if (i >= 8) for (x, 0..) |*v, j| {
            const at = (i - 8) * 16 * Rows.k + j;
            v.* = tk.bf16((@as(f32, @floatFromInt(m.codes[at] & 15)) - 7.5) * m.scales[at / 64]);
        };
        head4.kernels.coarse = was;
        const most = try worst(&g, w, u, x);
        errdefer std.debug.print("row {d}: {d:.5} of the bound\n", .{ i, most });
        try t.expect(most <= 1);
        // Half the bound would not hold: only the rows made for it show that. A neighbour's half byte breaks the whole one.
        if (i >= 8) try t.expect(most > 0.99);
        head4.kernels.coarse = swapped;
        try t.expect(try worst(&g, w, u, x) > 1);
    }
}

test "hy41_tp gpu one row, head4: a rank's half of the release's head" {
    try tk.needNax();
    var h = tk.Host.init(81);
    defer h.deinit();
    const n, const k = .{ 60416, 3072 };
    const m = try h.matrix(n, k, 8, 0.05);
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    const w = try m.arrays(&held, &.{n});
    const io = std.Io.Threaded.global_single_threaded.io();
    const from = kit.util.io_util.nowMsMonotonic(io);
    const u: head4.Upper = (try head4.Upper.of(&held, w)).?;
    std.debug.print("head4: the copy of a rank's half of the release's head is made in {d} ms\n", .{kit.util.io_util.nowMsMonotonic(io) - from});
    for (0..6) |i| {
        var g = held.scope();
        defer g.deinit();
        const x = try h.normal(k, 1);
        // Some rows lean to a column, as a text's do.
        if (i % 2 == 1) for (x, 0..) |*v, j| {
            v.* = tk.bf16(v.* + 6 * @as(f32, @floatCast(m.at(i * 10_007, j))));
        };
        const r = try both(&g, w, u, .{ .name = "", .x = x }, 60416);
        errdefer std.debug.print("row {d}: {any}\n", .{ i, r });
        try t.expect(std.meta.eql(r[0], r[1]));
    }
}

test "hy41_tp gpu one row, head4: planted faults give another score or column" {
    try tk.needNax();
    var h = tk.Host.init(80);
    defer h.deinit();
    const rows: Rows = try .init(&h);
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    const w = try rows.m.arrays(&held, &.{Rows.n});
    const u: head4.Upper = (try head4.Upper.of(&held, w)).?;
    inline for ([_]struct { []const u8, []const u8, []const u8 }{
        .{ "coarse", "(c >> (4 * j)) & 15u", "(c >> (4 * (j ^ 1))) & 15u" },
        .{ "lead", "top && !blocked[n]", "top" },
        .{ "rest", "metal::fma(far[n0], bar[1], near[n0])", "near[n0]" },
        .{ "rest", "metal::fma(far[n0], bar[1], near[n0])", "metal::fma(0.5f * far[n0], bar[1], near[n0])" },
        .{ "rest", "wins && !blocked[n0]", "wins" },
        .{ "rest", "bar[1] < 0.0f || ", "" },
        .{ "rest", "open &= open - 1u;", "open &= open - 1u; open &= open - 1u;" },
        .{ "last", "simd_min(top == most ? place : 0xFFFFFFFFu)", "simd_max(top == most ? place : 0u)" },
    }) |f| {
        const kernel = &@field(head4.kernels, f[0]);
        const was = kernel.*;
        kernel.* = try h.faulty(&was, f[1], f[2]);
        defer kernel.* = was;
        var seen: usize = 0;
        for (rows.cases.items) |c| {
            var g = held.scope();
            defer g.deinit();
            const r = try both(&g, w, u, c, 0);
            seen += @intFromBool(!std.meta.eql(r[0], r[1]));
        }
        errdefer std.debug.print("not seen: {s}: {s}\n", .{ f[0], f[2] });
        try t.expect(seen > 0);
    }
}

test "hy41_tp gpu one row, head4: the columns that cannot win are not scored in full, and all are where the bound does not hold" {
    try tk.needNax();
    var h = tk.Host.init(80);
    defer h.deinit();
    const rows: Rows = try .init(&h);
    var held = l.Graph.init(t.allocator, tk.stream());
    defer held.deinit();
    const w = try rows.m.arrays(&held, &.{Rows.n});
    const u: head4.Upper = (try head4.Upper.of(&held, w)).?;
    // With the scores in full turned round the lowest column wins, if it is among those scored.
    const was = head4.kernels.rest;
    head4.kernels.rest = try h.faulty(&was, "HEAD4_SCORE(n, y)", "HEAD4_SCORE(n, y) y = -y;");
    defer head4.kernels.rest = was;
    for (rows.cases.items) |c| {
        const drawn = std.mem.eql(u8, c.name, "drawn");
        if (!drawn and !std.mem.startsWith(u8, c.name, "squares that")) continue;
        var g = held.scope();
        defer g.deinit();
        const x = try tk.bf16Array(&g, c.x, &.{ 1, Rows.k });
        const lowest = try read((try small.pickRow(&g, try g.mulScalar(try head.times(&g, w, x, 8), -1), 0)) orelse return error.Declined, &g);
        const got = try read((try head4.pick(&g, w, u, x, null, 0)) orelse return error.Declined, &g);
        errdefer std.debug.print("{s}: {any}, the lowest {any}\n", .{ c.name, got, lowest });
        try t.expectEqual(!drawn, std.meta.eql(lowest, got));
    }
}

test "hy41_tp one row, head4: a column without a use for its bound gives no copy" {
    var h = tk.Host.init(83);
    defer h.deinit();
    const m = try h.matrix(64, 512, 8, 0.05);
    m.scales[9] = 1e7;
    m.pack();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    try t.expectEqual(null, try head4.Upper.of(&g, try m.arrays(&g, &.{64})));
}

test "hy41_tp one row, head4: the gpu copy holds the codes' upper halves, and no row's score lies further from its coarse one than the bound" {
    var h = tk.Host.init(82);
    defer h.deinit();
    const n, const k = .{ 64, 512 };
    const m = try h.matrix(n, k, 8, 0.05);
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const u: head4.Upper = (try head4.Upper.of(&g, try m.arrays(&g, &.{n}))).?;
    const words = (mlx.mlx_array_data_uint32(u.w) orelse return error.NoData)[0 .. n * k / 8];
    const far = (mlx.mlx_array_data_float32(u.far) orelse return error.NoData)[0..n];
    for (m.codes, 0..) |c, i| try t.expectEqual(c >> 4, words[i / 8] >> @intCast(i % 8 * 4) & 15);
    for (far, 0..) |bound, i| {
        // The row along what is left out is the worst there is: it comes to the bound but for the room for rounding.
        var sq: f64 = 0;
        for (0..k) |j| {
            const e = (@as(f64, @floatFromInt(m.codes[i * k + j] & 15)) - 7.5) * m.scales[(i * k + j) / 64];
            sq += e * e;
        }
        try t.expect(bound > @sqrt(sq) and bound < 1.001 * @sqrt(sq));
    }
    try t.expectEqual(0, head4.Upper.bytes(60416, 3000));
    try t.expectEqual(93_101_056, head4.Upper.bytes(60416, 3072));
}
