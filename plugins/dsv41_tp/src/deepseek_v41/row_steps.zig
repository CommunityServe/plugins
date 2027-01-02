//! What a round of many requests takes by its rows and requests, learned from the rounds this server runs, MLX-free. The matrix unit works in
//! tiles of 16 rows: on two M5 Ultra with 28 requests a row inside a tile cost nothing that could be measured, the first one past it 8.5 ms.
//! `round.toStep` weighs drafts against that staircase.
//!
//! Both ranks must hold the same price to the bit, and their clocks differ. Each rank's time of a round crosses in three bytes that the first
//! table's exchange of the next round leaves free (`tell`, `told`), and both learn rank 0's. The price belongs to the loaded model: another load
//! starts without one.

const std = @import("std");
const kit = @import("mlx_serve");
const rounds = kit.spec.rounds;
const round_forms = @import("round_forms.zig");

/// Rows a step holds.
pub const tile = 16;
/// The fewest requests whose rounds are priced even with low_steps off.
pub const least = 17;
pub fn serves(slots: usize) bool {
    return slots >= least or (slots >= 13 and round_forms.on(.low_steps));
}

const parts = 4;
const Vec = [parts]f64;

/// A straight line in the requests and the rows, and a jump at each step, followed as they drift (a Kalman filter).
pub const Price = struct {
    /// The first rounds compile: only the least of their times counts, as the level to start from.
    const first = 8;
    /// Milliseconds: at 24 requests and 96 rows, for 8 requests more, for 16 rows of one step, for a step.
    at: Vec = @splat(0),
    /// How unsure `at` is, in ms squared.
    doubt: [parts]Vec = blk: {
        var d: [parts]Vec = @splat(@splat(0));
        for (0..parts) |i| d[i][i] = start[i];
        break :blk d;
    },
    seen: u32 = 0,
    /// The round whose time is on its way. It waits there while fewer requests write, whose rounds carry no time.
    last: ?struct { slots: usize, rows: usize } = null,
    /// This rank's time of it, in hundredths of a ms.
    word: u24 = 0,

    const start: Vec = .{ 400, 100, 25, 100 };
    /// What each may drift by a round.
    const drift: Vec = .{ 0.01, 0.01, 0.002, 0.002 };
    /// The spread of one round's time about the line, squared.
    const noise = 9.0;
    /// A round further off than so many spreads was held up by something else and counts as that far off.
    const far = 4.0;
    /// How well the difference of two widths must be known to choose between them, in ms squared.
    const sure = 1.0;

    fn place(slots: usize, rows: usize) Vec {
        const n: f64 = @floatFromInt(slots);
        const r: f64 = @floatFromInt(rows);
        const steps: f64 = @floatFromInt((rows + tile - 1) / tile);
        return .{ 1, (n - 24) / 8, (r - 96) / tile, steps - 6 };
    }

    fn spread(p: *const Price, x: Vec) struct { Vec, f64 } {
        var px: Vec = @splat(0);
        var s: f64 = 0;
        for (&px, p.doubt, x) |*to, line, xi| {
            for (line, x) |d, xj| to.* += d * xj;
            s += to.* * xi;
        }
        return .{ px, s };
    }

    /// A round of `rows` rows. More rows never cost less.
    pub fn ms(p: *const Price, slots: usize, rows: usize) f64 {
        const x = place(slots, rows);
        return p.at[0] + p.at[1] * x[1] + @max(0, p.at[2]) * x[2] + @max(0, p.at[3]) * x[3];
    }

    /// Whether the rounds so far tell what `a` rows cost against `b`. Rounds that all end on a step say nothing about the rows inside one: then
    /// this turns false in time, a few rounds keep their own width, and those tell.
    pub fn knows(p: *const Price, slots: usize, a: usize, b: usize) bool {
        if (p.seen <= first) return false;
        var x = place(slots, a);
        for (&x, place(slots, b)) |*to, y| to.* -= y;
        return p.spread(x)[1] <= sure and p.ms(slots, @min(a, b)) > 0;
    }

    /// What one row more costs, its share of the steps included.
    pub fn row(p: *const Price) f64 {
        return (@max(0, p.at[2]) + @max(0, p.at[3])) / tile;
    }

    /// Whether the rounds so far tell what a step of rows costs, and to a twentieth what so many requests take at `rows` rows.
    pub fn tells(p: *const Price, slots: usize, rows: usize) bool {
        const off = p.ms(slots, rows) / 20;
        return p.knows(slots, rows + tile, rows) and p.spread(place(slots, rows))[1] <= off * off;
    }

    pub fn learn(p: *Price, slots: usize, rows: usize, took: f64) void {
        p.seen +|= 1;
        if (p.seen <= first) {
            p.at[0] = if (p.seen == 1) took else @min(p.at[0], took);
            return;
        }
        for (0..parts) |i| if (p.doubt[i][i] + drift[i] <= start[i]) {
            p.doubt[i][i] += drift[i];
        };
        const x = place(slots, rows);
        const px, const known = p.spread(x);
        const s = known + noise;
        var off = took;
        for (p.at, x) |a, xi| off -= a * xi;
        off = std.math.clamp(off, -far * @sqrt(s), far * @sqrt(s));
        for (0..parts) |i| {
            p.at[i] += px[i] * off / s;
            for (0..parts) |j| p.doubt[i][j] -= px[i] * px[j] / s;
        }
    }

    /// A round ended on this rank after `ns`. Both ranks call it for the same rounds.
    pub fn ran(p: *Price, slots: usize, rows: usize, ns: i64) void {
        p.last = .{ .slots = slots, .rows = rows };
        p.word = @intCast(std.math.clamp(@divTrunc(ns, 10 * std.time.ns_per_us), 1, std.math.maxInt(u24)));
    }

    /// Puts the time into this rank's packet, whose first byte says whether its rows were read. The next three are free. 0: there is none.
    pub fn tell(p: *const Price, packet: []u8) void {
        std.mem.writeInt(u24, packet[1..4], if (p.last == null) 0 else p.word, .little);
    }

    /// Both ranks' packets are here. Rank 0's time is the one that counts, and only where both ranks timed the round: else neither learns.
    pub fn told(p: *Price, wire: []const u8) void {
        const word = std.mem.readInt(u24, wire[1..4], .little);
        const other = std.mem.readInt(u24, wire[wire.len / 2 ..][1..4], .little);
        const l = p.last orelse return;
        p.last = null;
        if (word != 0 and other != 0) p.learn(l.slots, l.rows, @as(f64, @floatFromInt(word)) / 100);
    }
};

/// What the choice by steps cut from the rule's drafts of a round or added to them, and how many of those matched: a log line a round with the diag
/// token `round-gaps`. A draft that was cut is compared with the words that came in its place.
pub const Look = struct {
    const Ids = [rounds.MAX_DRAFTS]u32;
    const most = @import("round.zig").max_slots;
    /// Of a request: drafts that did not run, from the place `pos` on.
    const Left = struct { slot: u32 = 0, pos: usize = 0, n: u32 = 0, ids: Ids = undefined };
    pub const Lane = struct { slot: u32, rule: u32, new: u32, ids: Ids, chance: [rounds.MAX_DRAFTS]f32 };
    pub const Sum = struct {
        /// Drafts, what they were expected to match, and what is known to have matched in this round.
        n: u32 = 0,
        chance: f32 = 0,
        hit: u32 = 0,
    };
    pub const Line = struct { rule: usize = 0, new: usize = 0, kept: u32 = 0, cut: Sum = .{}, add: Sum = .{}, was_hit: u32 = 0, was_open: u32 = 0 };

    lanes: [most]Lane = undefined,
    n: usize = 0,
    left: [most]Left = @splat(.{}),

    /// Request `i` kept `keep` drafts, `next` follows them; its next round starts at `pos`. Returns what is known now.
    fn close(l: *Look, i: usize, keep: u32, next: u32, pos: usize, line: *Line) void {
        const a = &l.lanes[i];
        const lo = @min(a.rule, a.new);
        const hi = @max(a.rule, a.new);
        line.rule += 1 + a.rule;
        line.new += 1 + a.new;
        line.kept += keep;
        // The words behind this round's first one, against what the round before left out.
        const was = &l.left[i];
        if (was.n > 0 and was.slot == a.slot and was.pos + 1 + keep == pos) {
            var k: u32 = 0;
            while (k < was.n and k < keep + 1 and was.ids[k] == (if (k < keep) a.ids[k] else next)) k += 1;
            line.was_hit += k;
            if (k == keep + 1) line.was_open += was.n - k;
        } else line.was_open += was.n;
        was.* = .{};
        const to = if (a.new < a.rule) &line.cut else &line.add;
        to.n += hi - lo;
        for (a.chance[lo..hi]) |c| to.chance += c;
        if (a.new == hi) {
            to.hit += keep -| lo;
        } else if (keep == lo and a.ids[lo] == next) {
            to.hit += 1;
            was.* = .{ .slot = a.slot, .pos = pos, .n = hi - lo - 1 };
            @memcpy(was.ids[0..was.n], a.ids[lo + 1 .. hi]);
        }
    }

    pub fn end(l: *Look, rank: u32, keeps: []const u32, nexts: []const u32, places: []const usize, price: *const Price, ns: i64) Line {
        var line: Line = .{};
        for (0..l.n, keeps, nexts, places) |i, keep, next, pos| l.close(i, keep, next, pos, &line);
        for (l.left[l.n..]) |*was| was.* = .{};
        kit.log.info("[row-steps] rank={d} slots={d} rule={d} new={d} kept={d} ms={d:.2} cut={d} cut_p={d:.2} cut_hit={d} add={d} add_p={d:.2} add_hit={d} was_hit={d} was_open={d} ms_rule={d:.2} ms_new={d:.2} step={d:.2} row={d:.3} seen={d}\n", .{
            rank,         l.n,             line.rule,                line.new,                line.kept,       @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms,
            line.cut.n,   line.cut.chance, line.cut.hit,             line.add.n,              line.add.chance, line.add.hit,
            line.was_hit, line.was_open,   price.ms(l.n, line.rule), price.ms(l.n, line.new), price.at[3],     price.at[2] / tile,
            price.seen,
        });
        l.n = 0;
        return line;
    }
};

const testing = std.testing;

/// For tests: a price that is sure of a staircase, `level` ms at 96 rows.
pub fn stairs(level: f64, row: f64, step: f64) Price {
    return .{ .at = .{ level, 0, row * tile, step }, .seen = 100, .doubt = @splat(@splat(0)) };
}

/// A made-up machine for tests: ms of a round, a stall now and then.
pub const Machine = struct {
    rng: std.Random.DefaultPrng = .init(41),
    base: f64 = 48,
    row: f64 = 0.03,
    step: f64 = 8,

    pub fn exact(k: *const Machine, slots: usize, rows: usize) f64 {
        return k.base + 0.3 * @as(f64, @floatFromInt(slots)) + k.row * @as(f64, @floatFromInt(rows)) + k.step * @as(f64, @floatFromInt((rows + tile - 1) / tile));
    }

    pub fn round(k: *Machine, slots: usize, rows: usize) f64 {
        const r = k.rng.random();
        return k.exact(slots, rows) + 3 * r.floatNorm(f64) + @as(f64, if (r.uintLessThan(u32, 25) == 0) 40 else 0);
    }
};

test "dsv41_tp row steps: low_steps extends the enabled rule from 17 requests down to 13" {
    defer round_forms.use(round_forms.all);
    round_forms.use(round_forms.all);
    for (0..33) |n| try testing.expectEqual(n >= 13, serves(n));
    round_forms.use(0);
    for (0..33) |n| try testing.expectEqual(n >= 17, serves(n));
}

test "dsv41_tp row steps: the first rounds at 13 to 16 seed the price before a width can change" {
    for (13..least) |n| {
        try testing.expect(serves(n));
        var p: Price = .{};
        for (0..Price.first) |i| {
            p.ran(n, 49, @intCast((100 - i) * std.time.ns_per_ms));
            var wire: [8]u8 = @splat(0);
            p.tell(wire[0..4]);
            p.tell(wire[4..]);
            p.told(&wire);
            try testing.expectEqual(i + 1, p.seen);
            try testing.expectEqual(@as(f64, @floatFromInt(100 - i)), p.at[0]);
            try testing.expect(!p.knows(n, 49, 48));
        }
    }
}

test "dsv41_tp row steps: the price finds a staircase through noise, stalls and a first compile, and follows it when it moves" {
    var k: Machine = .{};
    var p: Price = .{};
    const r = k.rng.random();
    p.learn(28, 97, 2600);
    for (0..Price.first - 1) |_| {
        try testing.expect(!p.knows(28, 97, 96));
        p.learn(28, 97, k.round(28, 97));
    }
    for ([_]f64{ 8, 3, 0, 8 }) |step| {
        k.step = step;
        for (0..900) |_| {
            const n = r.intRangeAtMost(usize, least, 32);
            const rows = n + r.intRangeAtMost(usize, 20, 90);
            p.learn(n, rows, k.round(n, rows));
        }
        for ([_][3]usize{ .{ 28, 97, 96 }, .{ 20, 70, 64 }, .{ 32, 113, 112 }, .{ 28, 97, 112 } }) |c| {
            try testing.expect(p.knows(c[0], c[1], c[2]));
            const want = k.exact(c[0], c[1]) - k.exact(c[0], c[2]);
            try testing.expectApproxEqAbs(want, p.ms(c[0], c[1]) - p.ms(c[0], c[2]), 1.5);
        }
        try testing.expectApproxEqAbs(k.exact(28, 100), p.ms(28, 100), 5);
    }
}

test "dsv41_tp row steps: rounds that all end on a step leave the rows inside one unknown again" {
    var k: Machine = .{};
    var p: Price = .{};
    for (0..200) |i| p.learn(28, 80 + i * 7 % 40, k.round(28, 80 + i * 7 % 40));
    try testing.expect(p.knows(28, 97, 96));
    var rounds_: usize = 0;
    while (p.knows(28, 97, 96)) : (rounds_ += 1) {
        const rows: usize = if (rounds_ % 2 == 0) 96 else 112;
        p.learn(28, rows, k.round(28, rows));
        if (rounds_ > 5000) return error.NeverLooksAgain;
    }
    try testing.expect(rounds_ > 100);
    // What it held on to meanwhile is still right, and a few rounds of other widths settle it.
    try testing.expectApproxEqAbs(k.exact(28, 97) - k.exact(28, 96), p.ms(28, 97) - p.ms(28, 96), 2);
    for (0..12) |i| p.learn(28, 98 + i, k.round(28, 98 + i));
    try testing.expect(p.knows(28, 97, 96));
}

test "dsv41_tp row steps: both ranks learn rank 0's clock from the exchange, whatever their own says" {
    var k: Machine = .{};
    var ranks: [2]Price = @splat(.{});
    const r = k.rng.random();
    for (0..400) |i| {
        const n = r.intRangeAtMost(usize, least, 32);
        const rows = n + r.intRangeAtMost(usize, 20, 90);
        const ms = k.round(n, rows);
        // A round without a price of its own: the exchange behind it says nothing.
        if (i % 7 != 3) for (&ranks, [_]f64{ ms, ms * 1.3 + 1 }) |*p, own| p.ran(n, rows, @intFromFloat(own * std.time.ns_per_ms));
        var wire: [2 * 12]u8 = @splat(0);
        for (&ranks, 0..) |*p, rank| {
            const packet = wire[rank * 12 ..][0..12];
            @memset(packet[4..], 0xa5);
            p.tell(packet);
            // The status and the rows are left alone.
            try testing.expect(packet[0] == 0 and std.mem.allEqual(u8, packet[4..], 0xa5));
        }
        for (&ranks) |*p| p.told(&wire);
        try testing.expect(std.meta.eql(ranks[0].at, ranks[1].at) and std.meta.eql(ranks[0].doubt, ranks[1].doubt) and ranks[0].seen == ranks[1].seen);
        // Another exchange before the next round ends brings nothing twice.
        const seen = ranks[0].seen;
        for (&ranks) |*p| p.told(&wire);
        try testing.expectEqual(seen, ranks[0].seen);
    }
    try testing.expectEqual(343, ranks[0].seen);
    // Only one of the two timed the round: neither learns, so they cannot come apart.
    for (0..2) |lone| {
        ranks[lone].ran(28, 97, 500 * std.time.ns_per_ms);
        var wire: [2 * 12]u8 = @splat(0);
        for (&ranks, 0..) |*p, rank| p.tell(wire[rank * 12 ..][0..12]);
        for (&ranks) |*p| p.told(&wire);
        for (ranks) |p| try testing.expect(p.seen == 343 and p.last == null);
    }
    try testing.expectApproxEqAbs(8, ranks[1].at[3], 1.5);
}

test "dsv41_tp row steps: the look counts the cut and the added drafts that matched, also those that never ran" {
    var ids: [rounds.MAX_DRAFTS]u32 = @splat(0);
    ids[0..5].* = .{ 11, 12, 13, 14, 15 };
    const half: [rounds.MAX_DRAFTS]f32 = @splat(0.5);
    const p: Price = .{};
    var l: Look = .{};
    const lanes = [_]Look.Lane{
        .{ .slot = 7, .rule = 4, .new = 1, .ids = ids, .chance = half },
        .{ .slot = 9, .rule = 1, .new = 4, .ids = ids, .chance = half },
        .{ .slot = 3, .rule = 1, .new = 3, .ids = ids, .chance = half },
        .{ .slot = 4, .rule = 2, .new = 2, .ids = ids, .chance = half },
    };
    @memcpy(l.lanes[0..4], &lanes);
    l.n = 4;
    // 7 keeps its one and goes on with the first of the three cut; 9 keeps two of the three added, 3 both, 4 has none.
    const a = l.end(0, &.{ 1, 3, 3, 2 }, &.{ 12, 99, 98, 97 }, &.{ 106, 208, 306, 407 }, &p, 1);
    try testing.expectEqual(Look.Line{ .rule = 12, .new = 14, .kept = 9, .cut = .{ .n = 3, .chance = 1.5, .hit = 1 }, .add = .{ .n = 5, .chance = 2.5, .hit = 4 } }, a);
    // The next round of 7 keeps none and goes on with the second: nobody will know about the third. Of its own cut ones nothing matched.
    @memcpy(l.lanes[0..4], &lanes);
    l.n = 4;
    const b = l.end(0, &.{ 0, 0, 0, 0 }, &.{ 13, 1, 1, 1 }, &.{ 107, 209, 307, 408 }, &p, 1);
    try testing.expectEqual(Look.Line{ .rule = 12, .new = 14, .cut = .{ .n = 3, .chance = 1.5 }, .add = .{ .n = 5, .chance = 2.5 }, .was_hit = 1, .was_open = 1 }, b);
    // Another request in 7's place is not compared with what 7 left.
    @memcpy(l.lanes[0..4], &lanes);
    l.n = 4;
    _ = l.end(0, &.{ 1, 0, 0, 0 }, &.{ 12, 1, 1, 1 }, &.{ 109, 210, 308, 409 }, &p, 1);
    @memcpy(l.lanes[0..4], &lanes);
    l.lanes[0].slot = 8;
    l.n = 4;
    const c = l.end(0, &.{ 0, 0, 0, 0 }, &.{ 13, 1, 1, 1 }, &.{ 110, 211, 309, 410 }, &p, 1);
    try testing.expectEqual(0, c.was_hit);
}
