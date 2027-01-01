//! A lone row's token without the head's whole product (deepseek_v41/decode/head4.zig), on a made head of the release's width: against the pick of the
//! whole product, with planted faults, and the bound that says which columns may be left out. On a Mac's GPU only.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const dspark = @import("deepseek_v41/dspark.zig");
const dkern = @import("deepseek_v41/decode/decode.zig");
const inside = @import("deepseek_v41/inside.zig");
const inside_test = @import("inside_test.zig");
const lone_test = @import("lone_test.zig");
const Bench = lone_test.Bench;
const differs = lone_test.differs;
const expectSame = lone_test.expectSame;
const testing = std.testing;

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const gpa = std.heap.c_allocator;
const head4 = dkern.head4;
const inf = std.math.inf(f32);

/// A rank's half of a made head, held in the codes a load makes, and its upper halves. Of its columns 41, 73, 700, 1033 and 1524 are the same. `own`: the
/// scores come from BF16 weights that round to those codes (`HeadPart.own`).
fn Half(comptime P: type, comptime own: bool) type {
    return struct {
        const Self = @This();
        const COARSE = head4.COARSE;
        const LEAD = if (own) head4.LEAD_OWN else head4.LEAD;
        const REST = if (own) head4.REST_OWN else head4.REST;
        const REST_PAIR = if (own) head4.REST_PAIR_OWN else head4.REST_PAIR;
        const k = 5120;
        /// `open`: the bound does not hold for such a row.
        const Case = struct { name: []const u8, x: A, mask: A = .{ .ctx = null }, open: bool = false };

        b: Bench(P) = undefined,
        /// Owns the upper halves alone.
        m: dsv41.Dsv41Model = undefined,
        sc: Scope = undefined,
        part: dsv41.HeadPart = undefined,
        kern: head4.Kernels = undefined,
        codes: []u8 = undefined,
        scales: []u16 = undefined,
        biases: []u16 = undefined,
        /// The BF16 weights.
        exact: []u16 = &.{},
        kern16: dkern.head16.Kernels = undefined,

        fn open(h: *Self, comptime pack: anytype, n: usize, rank: usize) !void {
            try h.b.open(pack);
            errdefer h.b.close();
            const r = h.b.rnd.random();
            const words = try gpa.alloc(u32, n * k / 4);
            errdefer gpa.free(words);
            h.codes = std.mem.sliceAsBytes(words);
            r.bytes(h.codes);
            h.scales = try gpa.alloc(u16, n * k / 64);
            errdefer gpa.free(h.scales);
            h.biases = try gpa.alloc(u16, n * k / 64);
            errdefer gpa.free(h.biases);
            // Scales of 2^-11 to 2^-10, and biases that put a column's middle near zero.
            for (h.scales, h.biases) |*s, *o| {
                s.* = 0x3A00 + @as(u16, r.int(u7));
                o.* = 0xBD80 + @as(u16, r.int(u7));
            }
            for ([_]usize{ 73, 700, 1033, 1524 }) |c| if (c < n) {
                @memcpy(h.codes[c * k ..][0..k], h.codes[41 * k ..][0..k]);
                for ([_][]u16{ h.scales, h.biases }) |x| @memcpy(x[c * k / 64 ..][0 .. k / 64], x[41 * k / 64 ..][0 .. k / 64]);
            };
            if (own) {
                h.exact = try gpa.alloc(u16, n * k);
                for (h.exact, h.codes, 0..) |*w, c, i| {
                    const s, const o = .{ number(h.scales[i / 64]), number(h.biases[i / 64]) };
                    // Up to half a step beside its code, and cut to 16 bits.
                    const v = s * (@as(f32, @floatFromInt(c)) + r.float(f32) - 0.5) + o;
                    w.* = @truncate(@as(u32, @bitCast(v)) >> 16);
                }
                for ([_]usize{ 73, 700, 1033, 1524 }) |c| if (c < n) @memcpy(h.exact[c * k ..][0..k], h.exact[41 * k ..][0..k]);
            }
            errdefer if (own) gpa.free(h.exact);
            h.sc = h.b.scope();
            errdefer h.sc.deinit();
            const rows: c_int = @intCast(n);
            const lin: dsv41.Lin = .{
                .w = try h.sc.keep(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ rows, k / 4 }, 2, .uint32)),
                .s = try h.sc.keep(mlx.mlx_array_new_data(h.scales.ptr, &[_]c_int{ rows, k / 64 }, 2, .bfloat16)),
                .b = try h.sc.keep(mlx.mlx_array_new_data(h.biases.ptr, &[_]c_int{ rows, k / 64 }, 2, .bfloat16)),
                .qp = .{ .bits = 8, .group_size = 64 },
            };
            h.m = h.b.m;
            h.m.owned = .empty;
            errdefer h.free();
            h.kern16 = try .init();
            errdefer h.kern16.deinit();
            h.part = .{ .lin = lin, .lo = rank * n, .hi = (rank + 1) * n, .rows = n, .size = 2 };
            if (own) h.part.own = .{ .w = try h.sc.keep(mlx.mlx_array_new_data(h.exact.ptr, &[_]c_int{ rows, k }, 2, .bfloat16)), .kern = &h.kern16 };
            h.part.upper = try head4.Upper.of(&h.m, &lin, if (h.part.own) |o| o.w else null) orelse return error.Declined;
            h.kern = try .init(own);
        }

        fn free(h: *Self) void {
            for (h.m.owned.items) |x| _ = mlx.mlx_array_free(x);
            h.m.owned.deinit(h.m.gpa);
        }

        fn close(h: *Self) void {
            h.kern.deinit();
            h.kern16.deinit();
            h.free();
            if (own) gpa.free(h.exact);
            h.sc.deinit();
            gpa.free(h.biases);
            gpa.free(h.scales);
            gpa.free(@as([]align(4) u8, @alignCast(h.codes)));
            h.b.close();
        }

        /// A row's scores in F32. Of the codes the product of the same numbers in F32: the sums before their rounding, as the rounding shows.
        fn sums(sc: *Scope, part: *const dsv41.HeadPart, x: A) !A {
            if (part.own) |*o| return o.scores(sc, x);
            var floats = part.lin;
            floats.s = try sc.astype(floats.s, .float32);
            floats.b = try sc.astype(floats.b, .float32);
            return floats.apply(sc, try sc.astype(x, .float32));
        }

        fn number(u: u16) f32 {
            return @bitCast(@as(u32, u) << 16);
        }

        /// Weight `j` of column `c`, and what its coarse form is too high by.
        fn at(h: *const Self, c: usize, j: usize) [2]f64 {
            const g = (c * k + j) / 64;
            const code = h.codes[c * k + j];
            const s: f64 = number(h.scales[g]);
            const mine = if (own) @as(f64, number(h.exact[c * k + j])) else s * @as(f64, @floatFromInt(code)) + number(h.biases[g]);
            return .{ mine, s * (@as(f64, @floatFromInt(code & 240)) + 7.5) + number(h.biases[g]) - mine };
        }

        fn row(sc: *Scope, x: *const [k]f32) !A {
            return sc.astype(try sc.keep(mlx.mlx_array_new_data(x, &[_]c_int{ 1, k }, 2, .float32)), .bfloat16);
        }

        /// Column `c` times `s`, and noise of `spread`.
        fn along(h: *Self, sc: *Scope, c: usize, s: f32, spread: f32) !A {
            var x: [k]f32 = undefined;
            for (&x, 0..) |*v, j| v.* = spread * h.b.rnd.random().floatNorm(f32) + s * @as(f32, @floatCast(h.at(c, j)[0]));
            return row(sc, &x);
        }

        /// A row of length 40 along what column `c`'s upper halves leave out: no other of its length has a coarse score further off.
        fn worst(h: *const Self, sc: *Scope, c: usize) !A {
            var x: [k]f32 = undefined;
            for (&x, 0..) |*v, j| v.* = @floatCast(h.at(c, j)[1]);
            var sq: f64 = 0;
            for (x) |v| sq += @as(f64, v) * v;
            for (&x) |*v| v.* = @floatCast(v.* * 40 / @sqrt(sq));
            return row(sc, &x);
        }

        /// The same with the other sign, turned towards the column until it is just the best: its coarse score is as much too low as can be.
        fn hidden(h: *const Self, sc: *Scope, c: usize) !A {
            var ahead: [k]f64 = undefined;
            var left: [k]f64 = undefined;
            for (&ahead, &left, 0..) |*u, *e, j| u.*, e.* = h.at(c, j);
            for ([_]*[k]f64{ &ahead, &left }) |v| {
                var sq: f64 = 0;
                for (v) |a| sq += a * a;
                for (v) |*a| a.* /= @sqrt(sq);
            }
            const n = h.part.rows;
            const Dots = struct {
                fn of(half: *const Self, i: usize, x: [2]*const [k]f64) [2]f64 {
                    var d: [2]f64 = @splat(0);
                    for (0..k) |j| {
                        const w = half.at(i, j)[0];
                        for (&d, x) |*o, v| o.* += w * v[j];
                    }
                    return d;
                }
            };
            const mine = Dots.of(h, c, .{ &ahead, &left });
            var most: f64 = 0;
            for (0..n) |i| {
                if (i == c) continue;
                const its = Dots.of(h, i, .{ &ahead, &left });
                // g ahead - 40 left: column c wins from this g on.
                if (mine[0] > its[0]) most = @max(most, 40 * (mine[1] - its[1]) / (mine[0] - its[0]));
            }
            var x: [k]f32 = undefined;
            // A score is rounded to 16 bits: a little more, for a lead that shows.
            for (&x, ahead, left) |*v, u, e| v.* = @floatCast(most * 1.05 * u - 40 * e);
            return row(sc, &x);
        }

        fn blocks(h: *const Self, sc: *Scope, shut: []const usize, every: usize) !A {
            const v = try gpa.alloc(bool, 2 * h.part.rows);
            defer gpa.free(v);
            for (v, 0..) |*o, i| o.* = every > 0 and i % every == 0;
            for (shut) |c| v[h.part.lo + c] = true;
            return sc.keep(mlx.mlx_array_new_data(v.ptr, &[_]c_int{@intCast(v.len)}, 1, .bool_));
        }

        fn cases(h: *Self, sc: *Scope) ![29]Case {
            const nan = std.math.nan(f32);
            var c: [29]Case = undefined;
            for (c[0..3], [_]f32{ 0.01, 1, 30 }) |*o, spread| o.* = .{ .name = "drawn", .x = try h.along(sc, 0, 0, spread) };
            c[3] = .{ .name = "three equal columns", .x = try h.along(sc, 41, 8, 0.02) };
            c[4] = .{ .name = "three equal columns", .x = try h.along(sc, 41, -8, 0.02) };
            c[5] = .{ .name = "the first of the equal ones blocked", .x = c[3].x, .mask = try h.blocks(sc, &.{41}, 0) };
            c[6] = .{ .name = "the best column blocked", .x = try h.along(sc, 5, 8, 0.02), .mask = try h.blocks(sc, &.{5}, 0) };
            c[7] = .{ .name = "a third of the columns blocked", .x = c[1].x, .mask = try h.blocks(sc, &.{}, 3) };
            c[8] = .{ .name = "every column blocked", .x = c[1].x, .mask = try h.blocks(sc, &.{}, 1) };
            for (c[9..13], [_]usize{ 5, 300, 900, 1023 }) |*o, i| o.* = .{ .name = "hidden", .x = try h.hidden(sc, i), .mask = try h.blocks(sc, &.{0}, 0) };
            c[13] = .{ .name = "zeros", .x = try sc.zeros(&.{ 1, k }, .bfloat16), .open = true };
            // Past what the bound serves: every column stays open. Then some of the scores pass the largest number, then all.
            for (c[14..19], [_]f32{ 1e-25, 1e25, 1e35, 3e35, 1e36 }) |*o, spread| o.* = .{ .name = "squares that vanish or overflow", .x = try h.along(sc, 0, 0, spread), .open = true };
            for (c[19..22], [_]f32{ nan, inf, -inf }) |*o, odd| {
                var x: [k]f32 = undefined;
                for (&x) |*v| v.* = h.b.rnd.random().floatNorm(f32);
                x[77] = odd;
                o.* = .{ .name = "a NaN or infinite number", .x = try row(sc, &x), .open = true };
            }
            for (c[22..24]) |*o| o.* = .{ .name = "drawn, one blocked", .x = try h.along(sc, 0, 0, 1), .mask = try h.blocks(sc, &.{7}, 0) };
            // On either side of the shortest and the longest row that the bound serves, 1e-10 and 1e15, and a row of numbers below the normal ones.
            for (c[24..26], [_]f32{ 1.55e-12, 1.3e13 }) |*o, spread| o.* = .{ .name = "just within the limits", .x = try h.along(sc, 0, 0, spread) };
            for (c[26..29], [_]f32{ 1.25e-12, 1.5e13, 1e-39 }) |*o, spread| o.* = .{ .name = "squares that vanish or overflow", .x = try h.along(sc, 0, 0, spread), .open = true };
            return c;
        }

        /// `ends.best` of the whole product, where a NaN never wins.
        fn whole(h: *const Self, sc: *Scope, c: Case) !A {
            return try dkern.ends.best(sc, h.b.m.dec.ends.best, &h.part, try dsv41.vocabPart(sc, &h.part, c.x), c.mask) orelse error.Declined;
        }

        /// Wider steps' `localBest` gives the same best, but where some score is a NaN: MLX's argmax can hand that on.
        fn agreed(h: *const Self, sc: *Scope, c: Case) !void {
            const want = try h.whole(sc, c);
            const wider = try dspark.localBest(sc, &h.part, try dsv41.vocabPart(sc, &h.part, c.x), c.mask);
            if (try differs(&.{want}, &.{wider}) == null) return;
            const a, const b_ = .{ mlx.mlx_array_data_float32(want).?[0..2], mlx.mlx_array_data_float32(wider).?[0..2] };
            std.debug.print("head4: {s}: a lone step's best is {d} at {d}, a wider one's {d} at {d}\n", .{ c.name, a[0], a[1], b_[0], b_[1] });
            try testing.expect(std.math.isNan(b_[0]) and !std.math.isNan(a[0]));
        }

        /// Whether the case's best is the whole product's, both words of it.
        fn same(h: *const Self, sc: *Scope, c: Case) !bool {
            const got = try head4.pick(sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask, null) orelse return error.Declined;
            return try differs(&.{try h.whole(sc, c)}, &.{got.best}) == null;
        }

        /// Whether the bound rules a case's columns out: not for a row that it does not serve, whose columns all stay open. And the count of those scored
        /// in full: all that are not blocked, or fewer.
        fn ruled(h: *const Self, sc: *Scope, c: Case) !void {
            const bar = (try head4.look(sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask, false))[1];
            const got = (try head4.pick(sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask, null)).?;
            try dsv41.evalAll(&.{ bar, got.full });
            const full = mlx.mlx_array_data_float32(got.full).?[0];
            const rows: f32 = @floatFromInt(h.part.rows);
            if (c.open) try testing.expectEqual(rows, full) else if (std.mem.eql(u8, c.name, "every column blocked")) try testing.expectEqual(0, full) else try testing.expect(full >= 1 and full <= rows);
            const all = c.open or std.mem.eql(u8, c.name, "every column blocked");
            errdefer std.debug.print("head4: {s}: the row's length is {d}\n", .{ c.name, mlx.mlx_array_data_float32(bar).?[1] });
            try testing.expectEqual(all, mlx.mlx_array_data_float32(bar).?[1] < 0);
        }
    };
}

/// The best of the head's whole product and its column by the four launches: drawn rows, equal, blocked and hidden columns, and numbers past the bound's
/// reach, on either rank's part of a mask.
pub fn short(comptime P: type, comptime pack: anytype, comptime own: bool) !void {
    for (0..2) |rank| {
        var h: Half(P, own) = .{};
        try h.open(pack, 1024, rank);
        defer h.close();
        var sc = h.b.scope();
        defer sc.deinit();
        for (try h.cases(&sc), 0..) |c, i| {
            errdefer std.debug.print("head4: case {d}, {s}, rank {d}\n", .{ i, c.name, rank });
            try h.agreed(&sc, c);
            try h.ruled(&sc, c);
            try testing.expect(try h.same(&sc, c));
        }
        // The hidden columns do win, though their coarse scores say otherwise.
        for ((try h.cases(&sc))[9..13], [_]f32{ 5, 300, 900, 1023 }) |c, column| {
            const got = (try head4.pick(&sc, &h.kern, &h.part, h.part.upper.?, c.x, c.mask, null)).?;
            try dsv41.evalAll(&.{got.best});
            try testing.expectEqual(column, mlx.mlx_array_data_float32(got.best).?[1]);
        }
        // Rows and masks of another kind go to the whole head.
        const x = try h.along(&sc, 0, 0, 1);
        for ([_][2]A{ .{ try sc.astype(x, .float32), .{ .ctx = null } }, .{ try sc.concat(&.{ x, x }, 0), .{ .ctx = null } }, .{ x, try sc.zeros(&.{100}, .bool_) } }) |bad| {
            try testing.expect(try head4.pick(&sc, &h.kern, &h.part, h.part.upper.?, bad[0], bad[1], null) == null);
        }
    }
}

/// Each text of the pick alone that Metal refuses: what the load says of it, and the whole head's token by the way that is left.
pub fn unmade(comptime P: type, comptime pack: anytype) !void {
    // The next test in this process must not find the planted error.
    defer _ = mlx.takeErrorIf("Unable to build metal library");
    var h: Half(P, false) = .{};
    try h.open(pack, 1024, 0);
    defer h.close();
    const m = &h.m;
    m.head_part = h.part;
    m.dec.head4 = h.kern;
    const own = m.dec;
    const pairs = head4.canShare();
    var held = h.b.scope();
    defer held.deinit();
    held.lone = true;
    const x = try h.along(&held, 41, 8, 0.02);
    const logits = try dsv41.vocabPart(&held, &m.head_part, x);
    const mask = try held.zeros(&.{2048}, .bool_);
    const want = [_]A{try dspark.greedyHead(&held, m, logits, mask)};
    try dsv41.evalAll(&want);
    const bad = "no such word;\n";
    const ends = dkern.ends;
    inline for (.{ "", "coarse", "lead", "rest", "last", "lead_ring", "rest_pair", "best", "token" }) |name| {
        errdefer std.debug.print("head4: the text that is not made: {s}\n", .{name});
        const whole = comptime std.mem.eql(u8, name, "best");
        const ring = comptime std.mem.eql(u8, name, "lead_ring") or std.mem.eql(u8, name, "rest_pair");
        const plain = comptime std.mem.eql(u8, name, "lead") or std.mem.eql(u8, name, "rest");
        const token = comptime std.mem.eql(u8, name, "token");
        const always = comptime std.mem.eql(u8, name, "coarse") or std.mem.eql(u8, name, "last");
        m.dec = own;
        defer m.dec = own;
        dsv41.dropUpper(m);
        if (!whole) m.head_part.upper = try head4.Upper.of(m, &m.head_part.lin, null) orelse return error.Declined;
        const kern: mlx.mlx_fast_metal_kernel = if (comptime name.len == 0) .{ .ctx = null } else if (whole)
            try dsv41.buildKernel("dsv41tp_dec_best_unmade", &ends.BEST_INS, &.{"best"}, bad ++ ends.BEST_SOURCE, "")
        else if (token)
            try dsv41.buildKernel("dsv41tp_dec_token_unmade", &ends.TOKEN_INS, &.{"id"}, bad ++ ends.TOKEN_SOURCE, "")
        else blk: {
            const t: head4.Text = comptime @field(.{ .coarse = head4.COARSE, .lead = head4.LEAD, .rest = head4.REST, .last = head4.LAST, .lead_ring = head4.LEAD_RING, .rest_pair = head4.REST_PAIR }, name);
            break :blk try dsv41.buildKernel(t.name ++ "_unmade", t.ins, t.outs, bad ++ t.source, t.header);
        };
        defer if (kern.ctx != null) {
            _ = mlx.mlx_fast_metal_kernel_free(kern);
        };
        if (comptime whole or token) @field(m.dec.ends, name) = kern else if (comptime name.len > 0) @field(m.dec.head4, name) = kern;
        m.dec.made = .{};
        try dsv41.warmPick(m, pairs);
        // The other rank cannot share, as `shareAs` finds it.
        if (pairs) try dsv41.warmPick(m, false);
        const stays = !whole and !always and !plain;
        try testing.expectEqual(stays, m.head_part.upper != null);
        try testing.expectEqual(dsv41.Made{ .pair = !(pairs and (ring or always)), .best = !whole, .token = !token }, m.dec.made);
        var sc = h.b.scope();
        defer sc.deinit();
        sc.lone = true;
        try expectSame(&want, &.{try dspark.greedyHead(&sc, m, logits, mask)});
        if (stays) {
            const got = (try head4.pick(&sc, &m.dec.head4, &m.head_part, m.head_part.upper.?, x, mask, null)).?;
            try expectSame(&.{(try ends.best(&sc, own.ends.best, &m.head_part, logits, mask)).?}, &.{got.best});
        }
    }
}

fn planted(comptime t: head4.Text, comptime from: []const u8, comptime to: []const u8) head4.Text {
    const own = comptime std.mem.indexOf(u8, t.source, from) != null;
    return comptime .{
        .name = t.name ++ "_fault",
        .ins = t.ins,
        .outs = t.outs,
        .source = if (own) dsv41.patched(t.source, from, to) else t.source,
        .header = if (own) t.header else dsv41.patched(t.header, from, to),
    };
}
const neighbour = planted(head4.COARSE, "(c >> (4 * j)) & 15u", "(c >> (4 * (j ^ 1))) & 15u");

/// Each planted fault gives another score or column in some case.
pub fn shortFaults(comptime P: type, comptime pack: anytype, comptime own: bool) !void {
    const H = Half(P, own);
    var h: H = .{};
    try h.open(pack, 1024, 1);
    defer h.close();
    var sc = h.b.scope();
    defer sc.deinit();
    const all = try h.cases(&sc);
    inline for (.{
        .{ "coarse", neighbour },
        .{ "lead", planted(H.LEAD, "v > top && !(MASKED && blocked[LO + n] != 0)", "v > top") },
        .{ "lead", planted(H.LEAD, "blocked[LO + n]", "blocked[n]") },
        .{ "rest", planted(H.REST, "metal::fma(far[n0], bar[1], near[n0])", "near[n0]") },
        .{ "rest", planted(H.REST, "metal::fma(far[n0], bar[1], near[n0])", "metal::fma(0.5f * far[n0], bar[1], near[n0])") },
        .{ "rest", planted(H.REST, "wins && !(MASKED && blocked[uint(LO) + n0] != 0)", "wins") },
        .{ "rest", planted(H.REST, "bar[1] < 0.0f || ", "") },
        .{ "rest", planted(H.REST, "open &= open - 1u;", "open &= open - 1u; open &= open - 1u;") },
        // The last step of a score: its rounding, or a number of its neighbour's.
        .{ "rest", if (own) planted(H.REST, "float4(wp[1]), float4(xp[1])", "float4(wp[1]), float4(xp[0])") else planted(H.REST, "float(bfloat(simd_sum(res)))", "simd_sum(res)") },
        .{ "last", planted(head4.LAST, "simd_min(top == most ? place : 0xFFFFFFFFu)", "simd_max(top == most ? place : 0u)") },
    }, 0..) |f, i| {
        const slot = &@field(h.kern, f[0]);
        const held = slot.*;
        defer slot.* = held;
        slot.* = try head4.build(f[1]);
        defer _ = mlx.mlx_fast_metal_kernel_free(slot.*);
        var seen: usize = 0;
        for (all) |c| seen += @intFromBool(!try h.same(&sc, c));
        errdefer std.debug.print("head4: fault {d}, in {s}, not seen\n", .{ i, f[0] });
        try testing.expect(seen > 0);
    }
}

/// The ranks' halves of one made head of 2,048 columns, each with `head4.Share`: the pair's best against the whole head's.
fn Halves(comptime P: type, comptime own: bool) type {
    return struct {
        const Self = @This();
        const n = 1024;
        /// When the pair's floor comes. `there`: with the launch. `crosses`: by the CPU, as fast as MLX goes, or behind an add of so many rows.
        const Link = union(enum) { none, there, crosses: c_int };
        const links = [_]Link{ .none, .there, .{ .crosses = 0 }, .{ .crosses = 1 << 12 }, .{ .crosses = 1 << 16 } };
        /// What the next `gather` does.
        const Meet = struct {
            var cpu: mlx.mlx_stream = undefined;
            var sc: *Scope = undefined;
            var rank: usize = 0;
            var other: A = undefined;
            var link: Link = .there;
            /// In place of this step's.
            var stale: ?A = null;

            fn gather(bar: A) !A {
                if (stale) |x| return sc.out(x);
                const s = if (link == .there) sc.s else cpu;
                var mine = bar;
                if (link == .crosses and link.crosses > 0) {
                    var o = mlx.mlx_array_new();
                    const zeros = try sc.res(mlx.mlx_zeros(&o, &[_]c_int{ link.crosses, 4 }, 2, .float32, cpu), &o);
                    var y = mlx.mlx_array_new();
                    const many = try sc.res(mlx.mlx_add(&y, bar, zeros, cpu), &y);
                    var z = mlx.mlx_array_new();
                    const row = try sc.res(mlx.mlx_slice(&z, many, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 4 }, 2, &[_]c_int{ 1, 1 }, 2, cpu), &z);
                    var r = mlx.mlx_array_new();
                    mine = try sc.res(mlx.mlx_reshape(&r, row, &[_]c_int{4}, 1, cpu), &r);
                }
                const v = mlx.mlx_vector_array_new_data(&if (rank == 0) [2]A{ mine, other } else [2]A{ other, mine }, 2);
                defer _ = mlx.mlx_vector_array_free(v);
                var both = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_concatenate_axis(&both, v, 0, s));
                return both;
            }
        };
        const Got = struct { score: f32, column: f32, full: [2]f32, tie: bool, both: A };

        whole: Half(P, own) = .{},
        part: [2]dsv41.HeadPart = undefined,

        fn open(p: *Self, comptime pack: anytype) !void {
            try p.whole.open(pack, 2 * n, 0);
            errdefer p.whole.close();
            try inside_test.needFastFences();
            if (!head4.canShare()) return error.MlxWithoutThePatch;
            const sc = &p.whole.sc;
            const lin, const up = .{ p.whole.part.lin, p.whole.part.upper.? };
            for (&p.part, 0..) |*o, r| {
                const lo, const hi = .{ r * n, (r + 1) * n };
                o.* = .{ .lin = lin, .lo = lo, .hi = hi, .rows = n, .size = 2, .upper = .{ .w = try rows(sc, up.w, lo, hi), .far = try rows(sc, up.far, lo, hi) } };
                inline for (.{ "w", "s", "b" }) |f| @field(o.lin, f) = try rows(sc, @field(lin, f), lo, hi);
                if (p.whole.part.own) |all| o.own = .{ .w = try rows(sc, all.w, lo, hi), .kern = &p.whole.kern16 };
                try dsv41.evalAll(&.{ o.lin.w, o.lin.s, o.lin.b, o.upper.?.w, o.upper.?.far, if (o.own) |mine| mine.w else o.lin.w });
            }
            Meet.cpu = mlx.mlx_default_cpu_stream_new();
        }

        fn close(p: *Self) void {
            _ = mlx.mlx_stream_free(Meet.cpu);
            p.whole.close();
        }

        fn rows(sc: *Scope, x: A, lo: usize, hi: usize) !A {
            return sc.slice(x, 0, @intCast(lo), @intCast(hi));
        }

        const Case = struct { c: Half(P, own).Case, near_bound: bool = false };

        fn cases(p: *Self, sc: *Scope) ![36]Case {
            const h = &p.whole;
            var all: [36]Case = undefined;
            for (all[0..29], try h.cases(sc)) |*o, c| o.* = .{ .c = c };
            // As near a bound as one can be: an equal column of the other half then lies a rounding away from the floor.
            for (all[29..33], [_]f32{ 8, 6.3, 5.1, -7.7 }) |*o, s| o.* = .{ .c = .{ .name = "equal columns in both halves", .x = try h.along(sc, 41, s, 0.02) }, .near_bound = true };
            all[33] = .{ .c = .{ .name = "hidden", .x = try h.hidden(sc, 1300) } };
            var first: [n]usize = undefined;
            for (&first, 0..) |*o, i| o.* = i;
            all[34] = .{ .c = .{ .name = "rank 0 all blocked, its first column the highest", .x = try h.along(sc, 0, 8, 0.02), .mask = try h.blocks(sc, &first, 0) } };
            all[35] = .{ .c = .{ .name = "the best in the second half", .x = try h.along(sc, 1700, 8, 0.02) } };
            return all;
        }

        /// The pair's best over `link`.
        fn best(p: *Self, sc: *Scope, of: Case, link: Link) !Got {
            const c, const kern = .{ of.c, &p.whole.kern };
            var bars: [2]A = undefined;
            var ups: [2]head4.Upper = undefined;
            for (&p.part, &bars, &ups) |*part, *bar, *up| {
                up.* = part.upper.?;
                const near, bar.* = try head4.look(sc, kern, part, up.*, c.x, c.mask, true);
                try dsv41.evalAll(&.{ near, bar.* });
                if (of.near_bound) up.far = try nearest(sc, part, c.x, near, bar.*);
            }
            Meet.sc, Meet.link = .{ sc, link };
            var got: [2]head4.Best = undefined;
            var share: ?head4.Share = &Meet.gather;
            if (link == .none) share = null;
            for (&p.part, &ups, &got, 0..) |*part, up, *o, r| {
                Meet.rank, Meet.other = .{ r, bars[1 - r] };
                o.* = try head4.pick(sc, kern, part, up, c.x, c.mask, share) orelse return error.Declined;
            }
            const before = inside.counts().?;
            try dsv41.evalAll(&.{ got[0].best, got[1].best, got[0].full, got[1].full });
            const then = inside.counts().?;
            const each: u64 = if (link == .crosses and Meet.stale == null) 2 else 0;
            try testing.expectEqual([2]u64{ each, each }, [2]u64{ then[0] - before[0], then[1] - before[1] });
            const a, const b = .{ mlx.mlx_array_data_float32(got[0].best).?[0..2], mlx.mlx_array_data_float32(got[1].best).?[0..2] };
            const w = b[0] > a[0];
            const it = if (w) b else a;
            Meet.rank, Meet.other, Meet.link = .{ 0, bars[1], .there };
            const both = if (Meet.stale == null) try sc.keep(try Meet.gather(bars[0])) else none;
            return .{ .score = it[0], .column = it[1] + if (w) @as(f32, n) else 0, .full = .{ mlx.mlx_array_data_float32(got[0].full).?[0], mlx.mlx_array_data_float32(got[1].full).?[0] }, .tie = a[0] == b[0] and a[0] > -inf, .both = both };
        }

        const none = A{ .ctx = null };

        /// A bound that holds for the row `x` alone and hardly more.
        fn nearest(sc: *Scope, part: *const dsv41.HeadPart, x: A, near: A, bar: A) !A {
            const full = try Half(P, own).sums(sc, part, x);
            try dsv41.evalAll(&.{full});
            const length = mlx.mlx_array_data_float32(bar).?[1];
            try testing.expect(length > 0);
            var bound: [n]f32 = undefined;
            for (&bound, mlx.mlx_array_data_float32(full).?[0..n], mlx.mlx_array_data_float32(near).?[0..n]) |*o, a, b| o.* = @abs(a - b) / length * 1.00001 + 1e-9;
            return sc.keep(mlx.mlx_array_new_data(&bound, &[_]c_int{n}, 1, .float32));
        }

        fn same(p: *Self, sc: *Scope, of: Case, g: Got) !bool {
            const want = try p.whole.whole(sc, of.c);
            try dsv41.evalAll(&.{want});
            const w = mlx.mlx_array_data_float32(want).?[0..2];
            return @as(u32, @bitCast(w[0])) == @as(u32, @bitCast(g.score)) and w[1] == g.column;
        }
    };
}

/// The pair's token is the whole head's whenever the shared floor comes, and the floor leaves columns out.
pub fn shared(comptime P: type, comptime pack: anytype, comptime own: bool) !void {
    const H = Halves(P, own);
    var p: H = .{};
    try p.open(pack);
    defer p.close();
    var held = p.whole.b.scope();
    defer held.deinit();
    var open: [H.links.len]f64 = @splat(0);
    var ties: usize = 0;
    var bad: usize = 0;
    for (try p.cases(&held), 0..) |c, i| for (H.links, &open) |link, *sum| for (0..if (link == .crosses) 4 else 1) |_| {
        var sc = p.whole.b.scope();
        defer sc.deinit();
        const g = try p.best(&sc, c, link);
        sum.* += g.full[0] + g.full[1];
        ties += @intFromBool(g.tie);
        if (try p.same(&sc, c, g)) continue;
        std.debug.print("head4: shared floor: other words: case {d}, {s}, {any}: {d} at {d}\n", .{ i, c.c.name, link, g.score, g.column });
        bad += 1;
    };
    for (open[2..]) |*x| x.* /= 4;
    std.debug.print("head4: columns in full of all cases: own floors {d}, the pair's there at once {d}, by the CPU {d}, later {d}, late {d}; {d} ties\n", .{ open[0], open[1], open[2], open[3], open[4], ties });
    try testing.expectEqual(0, bad);
    try testing.expect(ties > 0);
    try testing.expect(open[1] < open[0]);
    for (open[2..]) |x| try testing.expect(x >= open[1] and x <= open[0]);
}

/// A floor one step too high, that of the last step, that of a rank without a leader, and another column's bound give other words.
pub fn sharedFaults(comptime P: type, comptime pack: anytype, comptime own: bool) !void {
    const H = Halves(P, own);
    const REST_PAIR = Half(P, own).REST_PAIR;
    var p: H = .{};
    try p.open(pack);
    defer p.close();
    var held = p.whole.b.scope();
    defer held.deinit();
    const all = try p.cases(&held);
    defer H.Meet.stale = null;
    var seen: usize = 0;
    var last: ?A = null;
    for (all) |c| {
        var sc = p.whole.b.scope();
        defer sc.deinit();
        H.Meet.stale = null;
        const right = try p.best(&sc, c, .there);
        try dsv41.evalAll(&.{right.both});
        if (last) |x| {
            H.Meet.stale = x;
            seen += @intFromBool(!try p.same(&sc, c, try p.best(&sc, c, .there)));
        }
        last = try held.keep(held.out(right.both));
    }
    H.Meet.stale = null;
    std.debug.print("head4: the floor of the last step: seen in {d} cases\n", .{seen});
    try testing.expect(seen > 0);
    inline for (.{
        planted(REST_PAIR, "at > most) most = at;", "at > most) most = at + metal::abs(at) * 0.0079f;"),
        planted(REST_PAIR, "head4_word(both + 4 * r + 1) >= 0.0f && ", ""),
        planted(REST_PAIR, "open &= simd_sum(reach >= most_of_both ? 1u << uint(lane) : 0u);", "open &= simd_sum(reach >= most_of_both ? 1u << uint(lane ^ 1) : 0u);"),
    }, 0..) |text, i| {
        const slot = &p.whole.kern.rest_pair;
        const right = slot.*;
        defer slot.* = right;
        slot.* = try head4.build(text);
        defer _ = mlx.mlx_fast_metal_kernel_free(slot.*);
        seen = 0;
        for (all) |c| {
            var sc = p.whole.b.scope();
            defer sc.deinit();
            seen += @intFromBool(!try p.same(&sc, c, try p.best(&sc, c, .there)));
        }
        std.debug.print("head4: shared floor, fault {d}: seen in {d} cases\n", .{ i, seen });
        try testing.expect(seen > 0);
    }
}

/// The bound itself, which the proof stands on: for every column of a rank's half, the score before its rounding to 16 bits lies within it of the coarse
/// one, for drawn rows and for the worst there are. That the words are the same shows this only where a column just misses it.
pub fn shortBound(comptime P: type, comptime pack: anytype, comptime own: bool) !void {
    const n = 64640;
    const drawn = 32;
    const columns = [_]usize{ 0, 20_011, 41_999, n - 1 };
    var h: Half(P, own) = .{};
    try h.open(pack, n, 0);
    defer h.close();
    const right = h.kern.coarse;
    const wrong = try head4.build(neighbour);
    defer _ = mlx.mlx_fast_metal_kernel_free(wrong);
    defer h.kern.coarse = right;
    var most: [2][2]f64 = @splat(@splat(0));
    var broken: usize = 0;
    for (0..drawn + columns.len) |i| {
        var sc = h.b.scope();
        defer sc.deinit();
        const x = if (i < drawn) try h.along(&sc, 1009 * i, if (i % 2 == 1) 8 else 0, 1) else try h.worst(&sc, columns[i - drawn]);
        const full = try Half(P, own).sums(&sc, &h.part, x);
        if (!own) try expectSame(&.{try h.part.lin.apply(&sc, x)}, &.{try sc.astype(full, .bfloat16)});
        for ([_]mlx.mlx_fast_metal_kernel{ right, wrong }, &most, 0..) |kern, *top, fault| {
            h.kern.coarse = kern;
            const near, const bar = try head4.look(&sc, &h.kern, &h.part, h.part.upper.?, x, .{ .ctx = null }, false);
            try dsv41.evalAll(&.{ full, near, bar });
            const length: f64 = mlx.mlx_array_data_float32(bar).?[1];
            try testing.expect(length > 0);
            var share: f64 = 0;
            for (mlx.mlx_array_data_float32(full).?[0..n], mlx.mlx_array_data_float32(near).?[0..n], mlx.mlx_array_data_float32(h.part.upper.?.far).?[0..n]) |a, c, bound| {
                const s = @abs(@as(f64, a) - c) / (length * bound);
                share = if (std.math.isFinite(s)) @max(share, s) else inf;
            }
            const kind = &top[@intFromBool(i >= drawn)];
            kind.* = @max(kind.*, share);
            if (fault == 1 and i < drawn and share > 1) broken += 1;
        }
    }
    std.debug.print("head4: of the bound, drawn rows use {d:.4} at most, the worst rows {d:.4}; with a neighbour's half byte {d:.2} and {d:.2}\n", .{ most[0][0], most[0][1], most[1][0], most[1][1] });
    for (most[0]) |s| try testing.expect(s <= 1);
    // Half the bound does not hold: the worst rows need nearly all of it.
    try testing.expect(most[0][1] / 0.5 > 1.9);
    // Nor does the bound for halves taken from the neighbour, for any drawn row.
    try testing.expectEqual(drawn, broken);
}
