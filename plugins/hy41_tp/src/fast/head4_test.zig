//! `head4.pick` against the head's whole product and `small.pickRow`, on rows made to be hard for it.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const head = @import("head.zig");
const head4 = @import("head4.zig");
const plain = @import("plain.zig");
const Matrix = @import("../weights.zig").Matrix;
const small = @import("small.zig");
const tk = @import("testkit.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const t = std.testing;
const inf = std.math.inf(f32);

/// A head of 8-bit codes, or of the BF16 numbers nearest to theirs, and its copy.
const Head = struct {
    w: l.Packed,
    u: head4.Upper,

    fn of(g: *l.Graph, m: *const tk.Matrix, bf16: bool) !Head {
        const p = try m.arrays(g, &.{@intCast(m.n)});
        var e: Matrix = .{ .w = p.w, .s = p.scales, .b = p.biases, .bits = 8 };
        if (bf16) try e.expandHead(g);
        const w: l.Packed = if (bf16) (Matrix{ .w = e.head_bf16.? }).codes() else p;
        return .{ .w = w, .u = (try head4.Upper.of(g, w)).? };
    }

    fn logits(d: *const Head, g: *l.Graph, x: l.Array) !l.Array {
        if (d.u.steps == null) return head.times(g, d.w, x, 8);
        return (try plain.logits(g, x, d.w.w)) orelse error.Declined;
    }

    /// The kernel that `head4.pick` launches as `name`.
    fn kernel(d: *const Head, comptime name: []const u8) *l.Kernel {
        if (comptime !@hasField(head4.Kernels, name ++ "_bf16")) return &@field(head4.kernels, name);
        return if (d.u.steps == null) &@field(head4.kernels, name) else &@field(head4.kernels, name ++ "_bf16");
    }
};

/// A head's numbers, and by how much the coarse form of each is larger.
const Numbers = struct {
    own: []f64,
    over: []f64,

    fn of(g: *l.Graph, h: *tk.Host, m: ?*const tk.Matrix, w: l.Packed, u: head4.Upper) !Numbers {
        const words = (mlx.mlx_array_data_uint32(u.w) orelse return error.NoData)[0..mlx.mlx_array_size(u.w)];
        const r: Numbers = .{ .own = try h.alloc(f64, words.len * 8), .over = try h.alloc(f64, words.len * 8) };
        const scales, const biases = u.steps orelse .{ w.scales, w.biases };
        const s = try tk.words(g, scales);
        const b = try tk.words(g, biases);
        const bf16 = if (u.steps != null) try tk.words(g, w.w) else null;
        for (r.own, r.over, 0..) |*v, *o, i| {
            v.* = if (bf16) |x| tk.fromBf16(x[i]) else m.?.at(i / m.?.k, i % m.?.k);
            const step: f64 = @floatFromInt(words[i / 8] >> @intCast(i % 8 * 4) & 15);
            o.* = (16 * step + 7.5) * tk.fromBf16(s[i / 64]) + tk.fromBf16(b[i / 64]) - v.*;
        }
        return r;
    }
};

fn dot(a: []const f64, b: []const f64) f64 {
    var sum: f64 = 0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

const Case = struct { name: []const u8, x: []f32, blocked: ?[]bool = null };

/// A head with three equal columns, 41, 73 and 700, and its rows.
const Rows = struct {
    head: Head,
    numbers: Numbers,
    cases: std.ArrayList(Case) = .empty,

    const n = 1024;
    const k = 512;
    /// Columns made the best one while their coarse score is as wrong as the bound allows.
    const hidden = [_]usize{ 5, 300, 900, 1023 };

    /// `g` holds the arrays.
    fn init(g: *l.Graph, h: *tk.Host, bf16: bool) !Rows {
        const m = try h.matrix(n, k, 8, 1);
        for ([_]usize{ 73, 700 }) |c| {
            @memcpy(m.codes[c * k ..][0..k], m.codes[41 * k ..][0..k]);
            for ([_][]f32{ m.scales, m.biases }) |x| @memcpy(x[c * k / 64 ..][0 .. k / 64], x[41 * k / 64 ..][0 .. k / 64]);
        }
        m.pack();
        const d: Head = try .of(g, &m, bf16);
        var r: Rows = .{ .head = d, .numbers = try .of(g, h, &m, d.w, d.u) };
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
        for (x, r.numbers.own[c * k ..][0..k]) |*v, u| v.* = tk.bf16(v.* + s * @as(f32, @floatCast(u)));
        return x;
    }

    /// A row that lies along what column `c`'s coarse form leaves out, turned towards the column until it is just the best.
    fn hide(r: *const Rows, h: *tk.Host, c: usize) ![]f32 {
        const all = r.numbers.own;
        var left: [k]f64 = r.numbers.over[c * k ..][0..k].*;
        var own: [k]f64 = all[c * k ..][0..k].*;
        for ([_]*[k]f64{ &left, &own }) |v| {
            const length = @sqrt(dot(v, v));
            for (v) |*a| a.* /= length;
        }
        // Each column's scores with both parts: the best is found without another product.
        var most: f64 = 0;
        const at_own = dot(all[c * k ..][0..k], &own);
        const at_left = dot(all[c * k ..][0..k], &left);
        for (0..n) |i| {
            if (i == c) continue;
            // g own - 40 left: column c wins from this g on.
            const gain = at_own - dot(all[i * k ..][0..k], &own);
            if (gain > 0) most = @max(most, 40 * (at_left - dot(all[i * k ..][0..k], &left)) / gain);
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
fn both(g: *l.Graph, d: *const Head, c: Case, from: f32) ![2]Got {
    const n = ops.shape(d.w.w)[0];
    const x = try tk.bf16Array(g, c.x, &.{ 1, @intCast(c.x.len) });
    const blocked: ?l.Array = if (c.blocked) |b| try g.fromSlice(bool, b, &.{n}) else null;
    var logits = try d.logits(g, x);
    if (blocked) |b| logits = try g.where(b, try g.scalarLike(logits, -inf), logits);
    return .{ try read((try small.pickRow(g, logits, from)) orelse return error.Declined, g), try read((try head4.pick(g, d.w, d.u, x, blocked, from)) orelse return error.Declined, g) };
}

test "hy41_tp gpu one row, head4: the score and the column of the whole product, also of equal, blocked, hidden and infinite ones" {
    try tk.needNax();
    for ([_]bool{ false, true }) |bf16| {
        var h = tk.Host.init(80);
        defer h.deinit();
        var held = l.Graph.init(t.allocator, tk.stream());
        defer held.deinit();
        const rows: Rows = try .init(&held, &h, bf16);
        var hid: usize = 0;
        for (rows.cases.items) |c| for ([_]f32{ 0, 60416 }) |from| {
            var g = held.scope();
            defer g.deinit();
            const r = try both(&g, &rows.head, c, from);
            errdefer std.debug.print("{s}, BF16 {}: {any}\n", .{ c.name, bf16, r });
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
}

/// How far the coarse scores of `x` lie from the scores in full, at most, as a part of each column's bound.
fn worst(g: *l.Graph, d: *const Head, x: []const f32) !f64 {
    const row = try tk.bf16Array(g, x, &.{ 1, Rows.k });
    var length: f64 = 0;
    for (x) |v| length += @as(f64, tk.bf16(v)) * tk.bf16(v);
    var got: [3][]const f32 = undefined;
    for (&got, [_]l.Array{ try d.logits(g, row), try head4.coarse(g, d.w, d.u, row), d.u.far }) |*o, y| {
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
    for ([_]bool{ false, true }) |bf16| {
        var h = tk.Host.init(84);
        defer h.deinit();
        const m = try h.matrix(Rows.n, Rows.k, 8, 0.05);
        var held = l.Graph.init(t.allocator, tk.stream());
        defer held.deinit();
        const d: Head = try .of(&held, &m, bf16);
        const numbers: Numbers = try .of(&held, &h, &m, d.w, d.u);
        const swapped = try h.faulty(&head4.kernels.coarse, "(c >> (4 * j)) & 15u", "(c >> (4 * (j ^ 1))) & 15u");
        const was = head4.kernels.coarse;
        defer head4.kernels.coarse = was;
        // Drawn rows, then for every 16th column the row that its upper halves are the most wrong for.
        for (0..8 + Rows.n / 16) |i| {
            var g = held.scope();
            defer g.deinit();
            const x = try h.normal(Rows.k, 1);
            if (i >= 8) for (x, numbers.over[(i - 8) * 16 * Rows.k ..][0..Rows.k]) |*v, o| {
                v.* = tk.bf16(@floatCast(-o));
            };
            head4.kernels.coarse = was;
            const most = try worst(&g, &d, x);
            errdefer std.debug.print("row {d}, BF16 {}: {d:.5} of the bound\n", .{ i, bf16, most });
            try t.expect(most <= 1);
            // Half the bound would not hold: only the rows made for it show that. A neighbour's half byte breaks the whole one.
            if (i >= 8) try t.expect(most > 0.99);
            head4.kernels.coarse = swapped;
            try t.expect(try worst(&g, &d, x) > 1);
        }
    }
}

test "hy41_tp gpu one row, head4: a rank's half of the release's head" {
    try tk.needNax();
    var h = tk.Host.init(81);
    defer h.deinit();
    const n, const k = .{ 60416, 3072 };
    const m = try h.matrix(n, k, 8, 0.05);
    for ([_]bool{ false, true }) |bf16| {
        var held = l.Graph.init(t.allocator, tk.stream());
        defer held.deinit();
        const io = std.Io.Threaded.global_single_threaded.io();
        const from = kit.util.io_util.nowMsMonotonic(io);
        const d: Head = try .of(&held, &m, bf16);
        std.debug.print("head4: a rank's half of the release's head and its copy, BF16 {}: {d} ms\n", .{ bf16, kit.util.io_util.nowMsMonotonic(io) - from });
        for (0..6) |i| {
            var g = held.scope();
            defer g.deinit();
            const x = try h.normal(k, 1);
            // Some rows lean to a column, as a text's do.
            if (i % 2 == 1) for (x, 0..) |*v, j| {
                v.* = tk.bf16(v.* + 6 * @as(f32, @floatCast(m.at(i * 10_007, j))));
            };
            const r = try both(&g, &d, .{ .name = "", .x = x }, 60416);
            errdefer std.debug.print("row {d}, BF16 {}: {any}\n", .{ i, bf16, r });
            try t.expect(std.meta.eql(r[0], r[1]));
        }
    }
}

test "hy41_tp gpu one row, head4: planted faults give another score or column" {
    try tk.needNax();
    for ([_]bool{ false, true }) |bf16| {
        var h = tk.Host.init(80);
        defer h.deinit();
        var held = l.Graph.init(t.allocator, tk.stream());
        defer held.deinit();
        const rows: Rows = try .init(&held, &h, bf16);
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
            const kernel = rows.head.kernel(f[0]);
            const was = kernel.*;
            kernel.* = try h.faulty(&was, f[1], f[2]);
            defer kernel.* = was;
            var seen: usize = 0;
            for (rows.cases.items) |c| {
                var g = held.scope();
                defer g.deinit();
                const r = try both(&g, &rows.head, c, 0);
                seen += @intFromBool(!std.meta.eql(r[0], r[1]));
            }
            errdefer std.debug.print("not seen, BF16 {}: {s}: {s}\n", .{ bf16, f[0], f[2] });
            try t.expect(seen > 0);
        }
    }
}

test "hy41_tp gpu one row, head4: the columns that cannot win are not scored in full, and all are where the bound does not hold" {
    try tk.needNax();
    for ([_]bool{ false, true }) |bf16| {
        var h = tk.Host.init(80);
        defer h.deinit();
        var held = l.Graph.init(t.allocator, tk.stream());
        defer held.deinit();
        const rows: Rows = try .init(&held, &h, bf16);
        const d = &rows.head;
        // With the scores in full turned round the lowest column wins, if it is among those scored.
        const kernel = d.kernel("rest");
        const was = kernel.*;
        kernel.* = try h.faulty(&was, "HEAD4_SCORE(n, y)", "HEAD4_SCORE(n, y) y = -y;");
        defer kernel.* = was;
        for (rows.cases.items) |c| {
            const drawn = std.mem.eql(u8, c.name, "drawn");
            if (!drawn and !std.mem.startsWith(u8, c.name, "squares that")) continue;
            var g = held.scope();
            defer g.deinit();
            const x = try tk.bf16Array(&g, c.x, &.{ 1, Rows.k });
            const lowest = try read((try small.pickRow(&g, try g.mulScalar(try d.logits(&g, x), -1), 0)) orelse return error.Declined, &g);
            const got = try read((try head4.pick(&g, d.w, d.u, x, null, 0)) orelse return error.Declined, &g);
            errdefer std.debug.print("{s}: {any}, the lowest {any}\n", .{ c.name, got, lowest });
            try t.expectEqual(!drawn, std.meta.eql(lowest, got));
        }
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
    try t.expectEqual(0, head4.Upper.bytes(60416, 3000, true));
    try t.expectEqual(93_101_056, head4.Upper.bytes(60416, 3072, true));
}

test "hy41_tp one row, head4: BF16 numbers get 16 steps a group, each number the nearest one, and a bound that holds" {
    var h = tk.Host.init(85);
    defer h.deinit();
    const n, const k = .{ 64, 512 };
    const x = try h.normal(n * k, 0.02);
    // Groups of zeros, of one number, off zero, and with a number far from the others.
    @memset(x[0..64], 0);
    @memset(x[64..128], tk.bf16(0.3));
    for (x[128..192]) |*v| v.* = tk.bf16(v.* + 5);
    x[200] = -3;
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const w: l.Packed = .{ .w = try tk.bf16Array(&g, x, &.{ n, k }), .scales = .{}, .biases = .{} };
    const u = (try head4.Upper.of(&g, w)).?;
    var held: usize = 0;
    for ([_]l.Array{ u.w, u.steps.?[0], u.steps.?[1], u.far, u.free }) |a| held += mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a);
    try t.expectEqual(head4.Upper.bytes(n, k, false), held);
    try t.expectEqual(104_700_928, head4.Upper.bytes(60416, 3072, false));
    const r: Numbers = try .of(&g, &h, null, w, u);
    const scales = try tk.words(&g, u.steps.?[0]);
    for (x, r.own, r.over, 0..) |v, own, over, i| {
        errdefer std.debug.print("number {d}: {d}, {d} over\n", .{ i, own, over });
        try t.expectEqual(v, @as(f32, @floatCast(own)));
        // Half a step, and what the scale and the bias lose as BF16: 2^-8 of 240 and of 256 scales, 0.62 in all.
        try t.expect(@abs(over) <= 0.63 * 16 * tk.fromBf16(scales[i / 64]));
    }
    const far = (mlx.mlx_array_data_float32(u.far) orelse return error.NoData)[0..n];
    for (far, 0..) |bound, i| {
        const off = r.over[i * k ..][0..k];
        // The room for rounding goes by the numbers' size, and row 0 has the large ones.
        const most: f64 = if (i == 0) 1.003 else 1.001;
        errdefer std.debug.print("row {d}: {d} against {d}\n", .{ i, bound, @sqrt(dot(off, off)) });
        try t.expect(bound > @sqrt(dot(off, off)) and bound < most * @sqrt(dot(off, off)));
    }
    for ([_]f32{ std.math.nan(f32), inf, -inf, 1e7 }) |odd| {
        x[700] = odd;
        try t.expectEqual(null, try head4.Upper.of(&g, .{ .w = try tk.bf16Array(&g, x, &.{ n, k }), .scales = .{}, .biases = .{} }));
    }
}
