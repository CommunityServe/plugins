//! What a draft round decides, MLX-free: the drafts it verifies and the ones it keeps. Both ranks decide alike: every input
//! is gathered or the host's own, and no clock is read.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;
const row_steps = @import("row_steps.zig");

/// The most requests a round groups.
pub const max_slots = 32;

/// The most it groups without the matrix-unit experts.
pub const default_slots = 16;

/// The most drafts a round verifies: they and the committed token fit the window ring's slack.
pub const max_drafts = rounds.MAX_DRAFTS;

/// Drafts with the drafter's confidence in each, in 0..1 (none for drafts the host copied from the context).
pub const Block = struct {
    n: u32 = 0,
    ids: [max_drafts]u32 = @splat(0),
    sure: [max_drafts]f32 = @splat(0),
};

/// Size the staged proposals so a full group can verify in one expert pass.
/// Reserve the committed row of each slot. Copied runs can still be longer.
pub fn stageWidth(block: usize, slots: usize, rows: usize) usize {
    std.debug.assert(slots != 0 and rows >= 2 * slots);
    return @min(block, rows / slots - 1);
}

/// The rows the stages draft for. A round of one expert pass drafts what it verifies. A wider one drafts up to twice
/// that, and `fit` keeps the likeliest.
pub fn stageRows(limit: usize, pass: usize) usize {
    return if (limit > pass) 2 * limit else limit;
}

test "dsv41_tp round: wide groups draft fewer tokens each, sixteen requests the whole block" {
    for ([_]struct { usize, usize, usize }{ .{ 16, 64, 3 }, .{ 16, 128, 5 }, .{ 32, 128, 5 } }) |c|
        try testing.expectEqual(c[2], stageWidth(5, c[0], stageRows(c[1], 64)));
}

test "dsv41_tp round: leave one committed row per slot in a full expert pass" {
    try testing.expectEqual(5, stageWidth(5, 1, 64));
    try testing.expectEqual(5, stageWidth(5, 10, 64));
    try testing.expectEqual(4, stageWidth(5, 11, 64));
    try testing.expectEqual(3, stageWidth(5, 16, 64));
    try testing.expectEqual(2, stageWidth(2, 16, 64));
}

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

/// The leading drafts of `ids` a round may verify: at most `cap`, and none from a stop id on, which ends the turn.
pub fn allowed(ids: []const u32, cap: u32, stops: []const u32) u32 {
    const most = @min(ids.len, cap, max_drafts);
    for (ids[0..most], 0..) |id, k| if (std.mem.indexOfScalar(u32, stops, id) != null) return @intCast(k);
    return @intCast(most);
}

/// How many of a block's first `n` drafts to verify: the count that buys the most expected tokens a ms by `round_ms`
/// (`Forward.round_ms`: a round's cost by its drafts; not timed: all of them).
pub fn worth(b: *const Block, n: u32, calib: *const rounds.Calibration, round_ms: []const f32) u32 {
    if (round_ms.len < n + 1) return n;
    var p: [max_drafts]f32 = undefined;
    for (b.sure[0..n], p[0..n]) |c, *o| o.* = calib.probability(c);
    var costs: rounds.Costs = @splat(std.math.inf(f32));
    @memcpy(costs[1 .. n + 2], round_ms[0 .. n + 1]);
    return rounds.chooseRows(p[0..n], &costs).rows - 1;
}

/// The leading `drafts` the trunk picked itself: `best[k]` is its token after row k, so `best[kept]` is the next one.
pub fn kept(best: []const i32, drafts: []const u32) u32 {
    var n: u32 = 0;
    while (n < drafts.len and best[n] == @as(i32, @intCast(drafts[n]))) n += 1;
    return n;
}

const testing = std.testing;

test "dsv41_tp round: the kept drafts are the trunk's own leading picks" {
    const best = [_]i32{ 9, 2, 4 };
    try testing.expectEqual(2, kept(&best, &.{ 9, 2 }));
    try testing.expectEqual(1, kept(&best, &.{ 9, 3 }));
    try testing.expectEqual(0, kept(&best, &.{ 8, 2 }));
    try testing.expectEqual(0, kept(&best, &.{}));
}

test "dsv41_tp round: a verify holds no draft past the host's cap, the ring's slack or a stop id" {
    const ids: [20]u32 = @splat(3);
    try testing.expectEqual(max_drafts, allowed(&ids, 100, &.{}));
    try testing.expectEqual(4, allowed(&ids, 4, &.{7}));
    try testing.expectEqual(0, allowed(&ids, 0, &.{}));
    try testing.expectEqual(2, allowed(&.{ 1, 2, 7, 3 }, 9, &.{ 5, 7 }));
    try testing.expectEqual(0, allowed(&.{ 7, 3 }, 9, &.{7}));
}

test "dsv41_tp round: drafts are verified while their confidence pays for their rows, all of them untimed" {
    const calib: rounds.Calibration = .{ .head = true };
    var b: Block = .{ .n = 5 };
    @memcpy(b.sure[0..5], &[_]f32{ 0.95, 0.9, 0.1, 0.95, 0.95 });
    const ms = [_]f32{ 16, 19, 22, 25, 28, 31 };
    try testing.expectEqual(5, worth(&b, 5, &calib, &.{}));
    try testing.expectEqual(2, worth(&b, 5, &calib, &ms));
    try testing.expectEqual(1, worth(&b, 1, &calib, ms[0..2]));
    @memset(&b.sure, 0.01);
    try testing.expectEqual(0, worth(&b, 5, &calib, &ms));
    try testing.expectEqual(0, worth(&b, 0, &calib, &ms));
}

/// An extra verify row is useful only if all earlier proposals in this slot
/// survive. Marginal probabilities therefore decrease along each prefix.
pub const Offer = struct {
    n: u32,
    chance: [max_drafts]f32 = undefined,
    keep: u32 = 0,

    pub fn from(block: *const Block, calib: ?*const rounds.Calibration, copies: *const rounds.CopyStats) Offer {
        var offer: Offer = .{ .n = block.n };
        var p: f32 = 1;
        for (block.sure[0..block.n], offer.chance[0..block.n]) |sure, *next| {
            p *= if (calib) |c| c.probability(sure) else copies.probability(rounds.CopyStats.STRONG);
            next.* = p;
        }
        return offer;
    }
};

/// Rows a greedy round takes whatever their chance, and what one more costs: on two M5 Ultra a round of 128 rows takes about 103 ms
/// and one of 384 about 226, the second by kernels timed alone. Between them the time grows evenly.
pub const sure_rows = 128;
const row_ms: f32 = 0.48;

fn roundMs(rows: usize) f32 {
    return 103 + row_ms * (@as(f32, @floatFromInt(rows)) - sure_rows);
}

/// The offer whose next draft is likeliest to be reached and kept. Null: every draft has its row.
fn likeliest(offers: []Offer) ?*Offer {
    var best: ?*Offer = null;
    for (offers) |*o| {
        if (o.keep == o.n) continue;
        if (best) |prev| {
            const a = o.chance[o.keep];
            const b = prev.chance[prev.keep];
            if (a < b or (a == b and o.keep >= prev.keep)) continue;
        }
        best = o;
    }
    return best;
}

/// Spend spare rows on the most likely surviving prefixes. Reserve each
/// committed token. Break ties by shorter prefix, then stable request order.
/// Past `sure` rows a draft must also earn its row: tokens a second have to rise.
pub fn fit(offers: []Offer, limit: usize, sure: usize) void {
    std.debug.assert(offers.len <= limit);
    var tokens: f32 = @floatFromInt(offers.len);
    for (offers.len..limit) |rows| {
        const winner = likeliest(offers) orelse break;
        const chance = winner.chance[winner.keep];
        if (rows >= sure and chance * roundMs(rows) <= row_ms * tokens) break;
        tokens += chance;
        winner.keep += 1;
    }
}

/// Where a round of many requests ends: at the `own` rows of the rules above, back at the step behind it, or on at the next one.
pub const End = enum { own, down, up };

/// Gives the rows of the end that buys the most expected tokens a ms to the likeliest drafts, one to each request first. `own` wins a tie, and
/// where the price of the two others is not known yet. Null: nothing is known, the round keeps its widths.
/// It reads what was known before the round's drafts are checked, so a sampled reply keeps its law.
pub fn toStep(offers: []Offer, own: usize, limit: usize, price: *const row_steps.Price) ?End {
    const n = offers.len;
    std.debug.assert(n > 0 and own >= n and own <= limit);
    const tile = row_steps.tile;
    const down = own / tile * tile;
    const up = @min(limit, (own + tile - 1) / tile * tile);
    if (!price.knows(n, own, if (down < own and down >= n) down else up)) return null;
    var keeps: std.EnumArray(End, [max_slots]u32) = .initUndefined();
    var end: End = .own;
    var best: f64 = 0;
    var tokens: f64 = @floatFromInt(n);
    for (offers) |*o| o.keep = 0;
    var rows = n;
    while (true) : (rows += 1) {
        const winner = if (rows < up) likeliest(offers) else null;
        // The drafts can run out short of the next step.
        const at: ?End = if (rows == own) .own else if (rows == down) .down else if (winner == null) .up else null;
        if (at) |e| if (e == .own or price.knows(n, own, rows)) {
            for (offers, keeps.getPtr(e)[0..n]) |o, *k| k.* = o.keep;
            const rate = tokens / price.ms(n, rows);
            if (rate > best or (rate == best and e == .own)) {
                best = rate;
                end = e;
            }
        };
        const o = winner orelse break;
        tokens += o.chance[o.keep];
        o.keep += 1;
    }
    for (offers, keeps.getPtr(end)[0..n]) |*o, k| o.keep = k;
    return end;
}

/// Falling chances for tests, stage drafts and long copies mixed.
fn someOffers(r: std.Random, offers: []Offer, most: u32) void {
    for (offers) |*o| {
        o.* = .{ .n = r.uintAtMost(u32, most) };
        var p: f32 = 1;
        const good = r.float(f32);
        for (o.chance[0..o.n]) |*c| {
            // Some are equal: ties.
            p *= if (r.uintLessThan(u32, 4) == 0) 1 else 1 - (1 - good) * r.float(f32);
            c.* = p;
        }
    }
}

fn expected(offers: []const Offer, keeps: []const u32) f64 {
    var t: f64 = @floatFromInt(offers.len);
    for (offers, keeps) |o, k| for (o.chance[0..k]) |c| {
        t += c;
    };
    return t;
}

test "dsv41_tp row steps: no other widths at the three ends buy more tokens a ms, by trying all of them" {
    var rng: std.Random.DefaultPrng = .init(7);
    const r = rng.random();
    var ends: std.EnumArray(End, u32) = .initFill(0);
    for (0..400) |_| {
        const n = 4;
        const most = 9;
        var offers: [n]Offer = undefined;
        someOffers(r, &offers, most);
        // Today's widths: any that the offers hold.
        var own: usize = n;
        for (offers) |o| own += r.uintAtMost(u32, o.n);
        const limit = @max(own, r.intRangeAtMost(usize, 20, 40));
        const price = row_steps.stairs(200, r.float(f64) * 0.8, r.float(f64) * 20);
        const down = own / 16 * 16;
        const up = @min(limit, (own + 15) / 16 * 16);
        // The most tokens of any widths with so many rows.
        var by_rows: [n + n * most + 1]f64 = @splat(0);
        var offered: usize = n;
        for (offers) |o| offered += o.n;
        var w: [n]u32 = @splat(0);
        all: while (true) {
            var rows: usize = n;
            for (w) |k| rows += k;
            by_rows[rows] = @max(by_rows[rows], expected(&offers, &w));
            for (&w, offers) |*k, o| {
                if (k.* < o.n) {
                    k.* += 1;
                    continue :all;
                }
                k.* = 0;
            }
            break;
        }
        var best: f64 = 0;
        for ([_]usize{ own, if (down >= n) down else own, @min(up, offered) }) |rows| best = @max(best, by_rows[rows] / price.ms(n, rows));
        const end = toStep(&offers, own, limit, &price).?;
        var keeps: [n]u32 = undefined;
        var rows: usize = n;
        for (offers, &keeps) |o, *k| {
            try testing.expect(o.keep <= o.n);
            k.* = o.keep;
            rows += o.keep;
        }
        try testing.expectEqual(switch (end) {
            .own => own,
            .down => down,
            .up => @min(up, offered),
        }, rows);
        try testing.expectApproxEqRel(best, expected(&offers, &keeps) / price.ms(n, rows), 1e-6);
        ends.getPtr(end).* += 1;
    }
    for (std.enums.values(End)) |e| try testing.expect(ends.get(e) >= 20);
}

test "dsv41_tp row steps: a draft's chance is that it and all before it match, for the stages' and for copies" {
    const calib: rounds.Calibration = .{ .head = true };
    const copies: rounds.CopyStats = .{};
    var b: Block = .{ .n = 3 };
    b.sure[0..3].* = .{ 0.5, 0.9, 0.4 };
    const stage = Offer.from(&b, &calib, &copies);
    for (stage.chance[0..3], [_]f32{ 0.5, 0.45, 0.18 }) |c, want| try testing.expectApproxEqAbs(want, c, 1e-6);
    const copy = Offer.from(&b, null, &copies);
    for (copy.chance[0..3], [_]f32{ 0.9, 0.81, 0.729 }) |c, want| try testing.expectApproxEqAbs(want, c, 1e-6);
}

test "dsv41_tp row steps: low groups choose the same prefixes before any drawn ids are read" {
    const price = row_steps.stairs(110, 0.35, 5.3);
    const calib: rounds.Calibration = .{ .head = true };
    const copies: rounds.CopyStats = .{};
    var b: Block = .{ .n = 5 };
    b.sure[0..5].* = .{ 0.95, 0.9, 0.05, 0.05, 0.05 };
    for (13..17) |n| {
        var offers: [16]Offer = undefined;
        var widths: [16]u32 = undefined;
        for (0..2) |pass| {
            for (offers[0..n], 0..) |*o, i| {
                @memset(&b.ids, @intCast(pass * n + i));
                o.* = .from(&b, &calib, &copies);
            }
            try testing.expectEqual(null, toStep(offers[0..n], 49, 128, &.{}));
            try testing.expectEqual(.down, toStep(offers[0..n], 49, 128, &price).?);
            var rows = n;
            for (offers[0..n], widths[0..n]) |o, *w| {
                if (pass == 0) w.* = o.keep else try testing.expectEqual(w.*, o.keep);
                rows += o.keep;
            }
            try testing.expectEqual(48, rows);
        }
    }
}

test "dsv41_tp row steps: a round keeps its widths until the price is known, and each request its row" {
    var offers: [28]Offer = @splat(.{ .n = 5 });
    for (&offers) |*o| o.chance[0..5].* = .{ 0.9, 0.7, 0.2, 0.1, 0.05 };
    try testing.expectEqual(null, toStep(&offers, 97, 384, &.{}));
    const price = row_steps.stairs(110, 0.03, 8);
    // One row past the step goes back, at two chances in ten; at four, the fifteen places left are worth more than the way back.
    try testing.expectEqual(.down, toStep(&offers, 97, 384, &price).?);
    var good = offers;
    for (&good) |*o| o.chance[2] = 0.4;
    try testing.expectEqual(.up, toStep(&good, 97, 384, &price).?);
    // On a step already; and with no room above and too many requests for the step below.
    try testing.expectEqual(.own, toStep(&offers, 96, 384, &price).?);
    var wide: [32]Offer = @splat(offers[0]);
    for (&wide) |*o| @memset(o.chance[0..5], 0.001);
    try testing.expectEqual(.down, toStep(&wide, 40, 384, &price).?);
    for (wide) |o| try testing.expectEqual(0, o.keep);
    var few: [18]Offer = @splat(wide[0]);
    try testing.expect(toStep(&few, 20, 20, &price).? != .down);
    // A flat price without steps: nothing to go back for, every likely draft fits.
    try testing.expect(toStep(&offers, 97, 384, &row_steps.stairs(110, 0, 0)).? == .up);
}

/// `count` rounds on a made-up machine that the choice runs and `price` learns from: its tokens a ms against those of the rule's widths. The drafts match
/// `bias` times as often as believed.
fn gainOf(k: *row_steps.Machine, price: *row_steps.Price, bias: f32, first: usize, count: usize) f64 {
    const r = k.rng.random();
    var got: [2][2]f64 = @splat(@splat(0));
    for (0..count) |i| {
        const n = first + i / 250;
        var offers: [32]Offer = undefined;
        someOffers(r, offers[0..n], 5);
        // As `worth` cuts: each draft must earn a fixed chance.
        var rule: [32]u32 = undefined;
        var own = n;
        for (offers[0..n], rule[0..n]) |*o, *w| {
            w.* = 0;
            while (w.* < o.n and o.chance[w.*] > 0.22) w.* += 1;
            own += w.*;
        }
        const known = toStep(offers[0..n], own, 384, price) != null;
        var keeps: [32]u32 = undefined;
        var rows = n;
        for (offers[0..n], rule[0..n], keeps[0..n]) |o, w, *to| {
            to.* = if (known) o.keep else w;
            rows += to.*;
        }
        for (&got, [_][]const u32{ rule[0..n], keeps[0..n] }, [_]usize{ own, rows }) |*g, widths, total| {
            g[0] += @as(f64, @floatFromInt(n)) + bias * (expected(offers[0..n], widths) - @as(f64, @floatFromInt(n)));
            g[1] += k.exact(n, total);
        }
        price.learn(n, rows, k.round(n, rows));
    }
    return got[1][0] / got[1][1] / (got[0][0] / got[0][1]);
}

test "dsv41_tp row steps: in a loop on a made-up machine the choice gains where there are steps, and loses nothing where there are none" {
    for ([_]struct { step: f64, row: f64, bias: f32, least: f64, most: f64 }{
        .{ .step = 8, .row = 0.03, .bias = 1, .least = 1.02, .most = 1.10 },
        // The drafts match less, or more, than the rule and the choice both believe.
        .{ .step = 8, .row = 0.03, .bias = 0.8, .least = 1.01, .most = 1.10 },
        .{ .step = 8, .row = 0.03, .bias = 1.15, .least = 1.01, .most = 1.10 },
        .{ .step = 0, .row = 0.5, .bias = 1, .least = 0.995, .most = 1.05 },
    }) |c| {
        var k: row_steps.Machine = .{ .step = c.step, .row = c.row };
        var price: row_steps.Price = .{};
        const gain = gainOf(&k, &price, c.bias, 17, 3000);
        errdefer std.debug.print("step {d}, bias {d}: {d:.4}\n", .{ c.step, c.bias, gain });
        try testing.expect(gain > c.least and gain < c.most);
    }
}

test "dsv41_tp row steps: a price that is old when many write again costs little until it has caught up" {
    // Fewer than 17 wrote for long, whose rounds teach nothing. Meanwhile the chats grew or went, and a step costs more, less or nothing.
    for ([_]struct { base: f64, step: f64, row: f64 = 0.03, later: f64 = 1.005 }{
        .{ .base = 48, .step = 8 },
        .{ .base = 108, .step = 11 },
        .{ .base = 20, .step = 5 },
        .{ .base = 80, .step = 0, .row = 0.5, .later = 0.995 },
    }) |c| {
        var k: row_steps.Machine = .{};
        var price: row_steps.Price = .{};
        _ = gainOf(&k, &price, 1, 28, 500);
        k.base = c.base;
        k.step = c.step;
        k.row = c.row;
        const soon = gainOf(&k, &price, 1, 28, 100);
        _ = gainOf(&k, &price, 1, 28, 300);
        const later = gainOf(&k, &price, 1, 28, 500);
        errdefer std.debug.print("base {d}, step {d}: {d:.4} in the first 100 rounds, {d:.4} later\n", .{ c.base, c.step, soon, later });
        try testing.expect(soon > 0.99 and later > c.later);
    }
}

test "dsv41_tp round: a long copy competes with the probability of reaching a stage row" {
    const calib: rounds.Calibration = .{ .head = true };
    const stats: rounds.CopyStats = .{};
    var stage: Block = .{ .n = 3 };
    @memcpy(stage.sure[0..3], &[_]f32{ 0.99, 0.5, 1 });
    var offers = [_]Offer{ Offer.from(&stage, &calib, &stats), Offer.from(&.{ .n = 8 }, null, &stats), .{ .n = 0 } };
    fit(&offers, 7, 7);
    try testing.expectEqual(1, offers[0].keep);
    try testing.expectEqual(3, offers[1].keep);
    try testing.expectEqual(0, offers[2].keep);
}

test "dsv41_tp round: identical copied runs share one full expert pass equally" {
    var offers: [default_slots]Offer = @splat(Offer.from(&.{ .n = max_drafts }, null, &.{}));
    fit(&offers, 64, 64);
    for (offers) |o| try testing.expectEqual(3, o.keep);
}

test "dsv41_tp round: past 128 rows a likely draft gets a row, a doubtful one does not" {
    for ([_]struct { f32, usize }{ .{ 0.99, 384 }, .{ 0.5, sure_rows } }) |c| {
        var offers: [32]Offer = undefined;
        for (&offers) |*o| {
            o.* = .{ .n = 15 };
            for (o.chance[0..15], 1..) |*x, k| x.* = std.math.pow(f32, c[0], @floatFromInt(k));
        }
        fit(&offers, 384, sure_rows);
        var rows: usize = offers.len;
        for (offers) |o| rows += o.keep;
        try testing.expectEqual(c[1], rows);
    }
}

test "dsv41_tp round: spare rows go to the slots whose drafts are likeliest to survive" {
    const calib: rounds.Calibration = .{ .head = true };
    const stats: rounds.CopyStats = .{};
    var offers: [default_slots]Offer = undefined;
    for (&offers, 0..) |*o, i| {
        var b: Block = .{ .n = 5 };
        @memset(b.sure[0..5], if (i < 8) 0.99 else 0.6);
        o.* = .from(&b, &calib, &stats);
    }
    fit(&offers, 80, 80);
    var rows: usize = offers.len;
    for (offers, 0..) |o, i| {
        rows += o.keep;
        if (i < 8) try testing.expectEqual(5, o.keep) else try testing.expect(o.keep < 5);
    }
    try testing.expectEqual(80, rows);
}
