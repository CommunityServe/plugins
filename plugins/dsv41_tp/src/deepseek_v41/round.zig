//! What a draft round decides, MLX-free: the drafts it verifies and the ones it keeps. Both ranks decide alike: every input
//! is gathered or the host's own, and no clock is read.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;
const row_steps = @import("row_steps.zig");

/// The most requests a round groups where `DSV41TP_GROUP` asks for so many.
pub const max_slots = 192;

/// The most it groups unless that is set.
pub const usual_slots = 32;

/// A setting that no build knows: both ranks refuse it together (`LoadOptions.group`).
pub const unknown_width = std.math.maxInt(u8);
var width: u8 = usual_slots;

/// Reads `DSV41TP_GROUP` for this load.
pub fn read() u8 {
    return configure(if (std.c.getenv("DSV41TP_GROUP")) |v| std.mem.span(v) else null);
}

fn configure(v: ?[]const u8) u8 {
    width = usual_slots;
    const asked = std.fmt.parseInt(u8, v orelse return width, 10) catch return unknown_width;
    if (asked < usual_slots or asked > max_slots) return unknown_width;
    width = asked;
    return asked;
}

/// The most requests this load groups with the matrix-unit experts.
pub fn groupWidth() usize {
    return width;
}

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

/// How many tokens the stages draft for each of `slots` requests, for rounds of up to `limit` rows. Past the usual width their rows stay in one
/// launch of the experts, which holds as many as a round.
pub fn draftWidth(block: usize, slots: usize, limit: usize, pass: usize) usize {
    if (slots <= usual_slots) return stageWidth(block, slots, stageRows(limit, pass));
    return @max(1, @min(block, limit / slots));
}

test "dsv41_tp round: past 32 requests the stages' rows stay in one launch, and each request has a draft" {
    for ([_][2]usize{ .{ 32, 5 }, .{ 33, 5 }, .{ 48, 5 }, .{ 64, 5 }, .{ 76, 5 }, .{ 77, 4 }, .{ 96, 4 }, .{ 97, 3 }, .{ 128, 3 }, .{ 129, 2 }, .{ 192, 2 } }) |c|
        try testing.expectEqual(c[1], draftWidth(5, c[0], 384, 64));
    for (1..usual_slots + 1) |n| try testing.expectEqual(stageWidth(5, n, stageRows(384, 64)), draftWidth(5, n, 384, 64));
    for (usual_slots + 1..max_slots + 1) |n| try testing.expect(n * draftWidth(5, n, 384, 64) <= 384);
}

test "dsv41_tp round: the group is 32 wide unless DSV41TP_GROUP asks for more, and a width out of range is refused" {
    defer _ = configure(null);
    for ([_]struct { ?[]const u8, u8 }{ .{ null, 32 }, .{ "32", 32 }, .{ "48", 48 }, .{ "64", 64 }, .{ "192", 192 } }) |c| {
        try testing.expectEqual(c[1], configure(c[0]));
        try testing.expectEqual(c[1], groupWidth());
    }
    for ([_][]const u8{ "", "0", "31", "x", "300", std.fmt.comptimePrint("{d}", .{max_slots + 1}) }) |bad| {
        try testing.expectEqual(unknown_width, configure(bad));
        try testing.expectEqual(usual_slots, groupWidth());
    }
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
/// Past `sure` rows a draft must also earn its row: tokens a second have to rise, by `price` or else by the constants above.
pub fn fit(offers: []Offer, limit: usize, sure: usize, price: ?*const row_steps.Price) void {
    std.debug.assert(offers.len <= limit);
    const row: f32 = if (price) |p| @floatCast(p.row()) else row_ms;
    var tokens: f32 = @floatFromInt(offers.len);
    for (offers.len..limit) |rows| {
        const winner = likeliest(offers) orelse break;
        const chance = winner.chance[winner.keep];
        if (rows >= sure) {
            const ms: f32 = if (price) |p| @floatCast(p.ms(offers.len, rows)) else roundMs(rows);
            if (chance * ms <= row * tokens) break;
        }
        tokens += chance;
        winner.keep += 1;
    }
}

/// The price `fit` goes by in place of its constants, which were measured with 32 requests: a round of 64 takes 139 ms and not 115, one of
/// 128 takes 190 and not 158, so they refuse drafts that pay. Null up to 32 requests and until the rounds tell.
/// Both ranks hold the same price to the bit (`row_steps`), and so the same plan.
pub fn learnedLevel(slots: usize, price: *const row_steps.Price) ?*const row_steps.Price {
    return if (slots > usual_slots and price.tells(slots, sure_rows)) price else null;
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
    fit(&offers, 7, 7, null);
    try testing.expectEqual(1, offers[0].keep);
    try testing.expectEqual(3, offers[1].keep);
    try testing.expectEqual(0, offers[2].keep);
}

test "dsv41_tp round: identical copied runs share one full expert pass equally" {
    var offers: [default_slots]Offer = @splat(Offer.from(&.{ .n = max_drafts }, null, &.{}));
    fit(&offers, 64, 64, null);
    for (offers) |o| try testing.expectEqual(3, o.keep);
}

test "dsv41_tp round: past 128 rows a likely draft gets a row, a doubtful one does not" {
    for ([_]struct { f32, usize }{ .{ 0.99, 384 }, .{ 0.5, sure_rows } }) |c| {
        var offers: [32]Offer = undefined;
        for (&offers) |*o| {
            o.* = .{ .n = 15 };
            for (o.chance[0..15], 1..) |*x, k| x.* = std.math.pow(f32, c[0], @floatFromInt(k));
        }
        fit(&offers, 384, sure_rows, null);
        var rows: usize = offers.len;
        for (offers) |o| rows += o.keep;
        try testing.expectEqual(c[1], rows);
    }
}

/// What the price had learned in a load on two M5 Ultra (types-172101, 1 January 2027): ms of a round of 128 rows, of a row more, of a step.
const Learned = struct {
    n: u32,
    ms: f64,
    row: f64,
    step: f64,

    fn price(l: Learned) row_steps.Price {
        return .{ .at = .{ l.ms - 32 * l.row - 2 * l.step, 0, l.row * row_steps.tile, l.step }, .seen = 400, .doubt = @splat(@splat(0)) };
    }
};
const learned_prices = [_]Learned{
    .{ .n = 32, .ms = 114.1, .row = 0.405, .step = 0.515 },
    .{ .n = 48, .ms = 118.7, .row = 0.452, .step = 1.043 },
    .{ .n = 64, .ms = 125.1, .row = 0.346, .step = 1.600 },
    .{ .n = 96, .ms = 133.7, .row = 0.305, .step = 1.530 },
    .{ .n = 128, .ms = 136.7, .row = 0.252, .step = 3.100 },
};

fn rowsOf(offers: []const Offer) usize {
    var rows = offers.len;
    for (offers) |o| rows += o.keep;
    return rows;
}

const full = 384;

/// The widths of a round of up to `full` rows as the plugin deals them: the rule, then the step.
fn planned(offers: []Offer, price: *const row_steps.Price) usize {
    for (offers) |*o| o.keep = 0;
    fit(offers, full, sure_rows, learnedLevel(offers.len, price));
    const own = rowsOf(offers);
    _ = toStep(offers, own, full, price);
    return own;
}

test "dsv41_tp learned level: where a round of 32 to 128 requests ends, by hand from a load's prices" {
    // Every request brings the same falling chances. A draft needs (ms of a row) x (words so far) / (ms so far).
    for (learned_prices, [_]struct { chance: [4]f32, constants: usize, learned: usize }{
        // Up to 32 requests nothing changes. By its learned price the fourth needed 0.40 and the round would go on to 160.
        .{ .chance = .{ 0.9, 0.8, 0.6, 0.48 }, .constants = 128, .learned = 128 },
        // At 128 rows the second needs 0.50 by the constants, 0.46 by the price; the third is hopeless here and below.
        .{ .chance = .{ 0.9, 0.48, 0.3, 0.1 }, .constants = 128, .learned = 144 },
        // 0.57 against 0.43.
        .{ .chance = .{ 0.9, 0.5, 0.3, 0.1 }, .constants = 128, .learned = 192 },
        // At 192 rows 0.65 against 0.46.
        .{ .chance = .{ 0.9, 0.55, 0.3, 0.1 }, .constants = 192, .learned = 288 },
        // At 256 rows 0.71 against 0.56. The third would still pay at 384, where the round is full.
        .{ .chance = .{ 0.9, 0.62, 0.61, 0.6 }, .constants = 256, .learned = 384 },
    }) |l, c| {
        var offers: [128]Offer = undefined;
        for (offers[0..l.n]) |*o| {
            o.* = .{ .n = 4 };
            o.chance[0..4].* = c.chance;
        }
        const price = l.price();
        // Until the rounds tell, the constants.
        for ([_]*const row_steps.Price{ &.{}, &price }, [_]usize{ c.constants, c.learned }) |p, want| {
            errdefer std.debug.print("{d} requests: {d} rows, not {d}\n", .{ l.n, rowsOf(offers[0..l.n]), want });
            try testing.expectEqual(want, planned(offers[0..l.n], p));
            try testing.expectEqual(want, rowsOf(offers[0..l.n]));
        }
    }
}

test "dsv41_tp learned level: it is for over 32 requests and waits for a price that tells" {
    const price = learned_prices[2].price();
    for (1..max_slots + 1) |n| try testing.expectEqual(n > 32, learnedLevel(n, &price) != null);
    try testing.expectEqual(null, learnedLevel(64, &.{}));
    // The steps are known and the requests' share is not: 64 of them are five shares from where the price starts.
    var far = price;
    far.doubt[1][1] = 4;
    try testing.expect(far.knows(64, 144, 128) and learnedLevel(64, &far) == null);
    far.doubt[1][1] = 1;
    try testing.expect(learnedLevel(64, &far) != null);
}

test "dsv41_tp learned level: two ranks with unlike clocks plan alike, never over 384 rows, and up to 32 requests by the constants" {
    var rng: std.Random.DefaultPrng = .init(23);
    const r = rng.random();
    var ranks: [2]row_steps.Price = @splat(.{});
    var changed: usize = 0;
    var went: usize = 0;
    for (0..1200) |i| {
        // The group grows as in a load; then any width.
        const n = if (i < 1000) ([_]usize{ 32, 48, 64, 96, 128 })[i / 200] else r.intRangeAtMost(usize, 1, max_slots);
        var offers: [3][max_slots]Offer = undefined;
        someOffers(r, offers[0][0..n], 5);
        for (offers[1..]) |*o| @memcpy(o[0..n], offers[0][0..n]);
        fit(offers[2][0..n], full, sure_rows, null);
        // The rule of the constants once more, over all chances from the best down: they fall along each request's drafts.
        var chances: [5 * max_slots]f32 = undefined;
        var all: usize = 0;
        for (offers[2][0..n]) |o| for (o.chance[0..o.n]) |c| {
            chances[all] = c;
            all += 1;
        };
        std.mem.sort(f32, chances[0..all], {}, std.sort.desc(f32));
        var rows = n;
        var tokens: f32 = @floatFromInt(n);
        for (chances[0..all]) |c| {
            if (rows == 384 or (rows >= 128 and c * (103 + 0.48 * (@as(f32, @floatFromInt(rows)) - 128)) <= 0.48 * tokens)) break;
            tokens += c;
            rows += 1;
        }
        try testing.expectEqual(rows, rowsOf(offers[2][0..n]));
        went += @intFromBool(learnedLevel(n, &ranks[0]) != null);
        for (offers[0..2], &ranks) |*o, *price| {
            const own = planned(o[0..n], price);
            try testing.expect(own <= 384 and rowsOf(o[0..n]) <= 384);
            if (n <= 32) try testing.expectEqual(rows, own);
            if (price == &ranks[0]) changed += @intFromBool(own != rows);
        }
        for (offers[0][0..n], offers[1][0..n]) |a, b| try testing.expectEqual(a.keep, b.keep);
        const run = rowsOf(offers[0][0..n]);
        // The load's fit, and a second clock that runs differently.
        const ms = 52.5 + 0.225 * @as(f64, @floatFromInt(n)) + 0.453 * @as(f64, @floatFromInt(run)) + 3 * r.floatNorm(f64);
        for (&ranks, [_]f64{ ms, 1.4 * ms + 9 }) |*p, own| p.ran(n, run, @intFromFloat(own * std.time.ns_per_ms));
        var wire: [8]u8 = @splat(0);
        for (&ranks, 0..) |*p, rank| p.tell(wire[4 * rank ..][0..4]);
        for (&ranks) |*p| p.told(&wire);
    }
    errdefer std.debug.print("went by the price {d} times, changed {d}\n", .{ went, changed });
    try testing.expect(went > 850 and changed > 300);
}

test "dsv41_tp round: however many drafts pay, a round has 384 rows, and each request keeps its own" {
    // Rows that cost next to nothing: by this price every draft pays.
    const cheap = row_steps.stairs(100, 1e-6, 0);
    for ([_]usize{ 32, 33, 64, 128, 129, 191, max_slots }) |n| for ([_]usize{ full, 256 }) |limit| for ([_]?*const row_steps.Price{ null, learnedLevel(n, &cheap) }, 0..) |price, i| {
        try testing.expectEqual(i == 1 and n > usual_slots, price != null);
        var offers: [max_slots]Offer = undefined;
        for (offers[0..n]) |*o| {
            o.* = .{ .n = max_drafts };
            @memset(o.chance[0..max_drafts], 1);
        }
        // More sure drafts than rows: 32 requests bring 512 rows, 192 bring 3,072. The constants stop where the words outweigh the time.
        fit(offers[0..n], limit, sure_rows, price);
        if (price != null) try testing.expectEqual(limit, rowsOf(offers[0..n])) else try testing.expect(rowsOf(offers[0..n]) <= limit);
        var most: u32 = 0;
        var least: u32 = max_drafts;
        for (offers[0..n]) |o| {
            most = @max(most, o.keep);
            least = @min(least, o.keep);
        }
        try testing.expect(most - least <= 1);
        _ = toStep(offers[0..n], rowsOf(offers[0..n]), limit, &cheap);
        try testing.expect(rowsOf(offers[0..n]) <= limit);
    };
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
    fit(&offers, 80, 80, null);
    var rows: usize = offers.len;
    for (offers, 0..) |o, i| {
        rows += o.keep;
        if (i < 8) try testing.expectEqual(5, o.keep) else try testing.expect(o.keep < 5);
    }
    try testing.expectEqual(80, rows);
}
