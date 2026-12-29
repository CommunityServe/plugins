//! What a draft round decides, MLX-free: the drafts it verifies and the ones it keeps. Both ranks decide alike: every input
//! is gathered or the host's own, and no clock is read.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;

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

/// Spend spare rows on the most likely surviving prefixes. Reserve each
/// committed token. Break ties by shorter prefix, then stable request order.
/// Past `sure` rows a draft must also earn its row: tokens a second have to rise.
pub fn fit(offers: []Offer, limit: usize, sure: usize) void {
    std.debug.assert(offers.len <= limit);
    var tokens: f32 = @floatFromInt(offers.len);
    for (offers.len..limit) |rows| {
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
        const winner = best orelse break;
        const chance = winner.chance[winner.keep];
        if (rows >= sure and chance * roundMs(rows) <= row_ms * tokens) break;
        tokens += chance;
        winner.keep += 1;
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
