//! The rows a round of several requests reads: each one's committed token, then the drafts likeliest to stay, as many as
//! give the most tokens a ms. Both ranks hold the same counts, and no clock is read: they choose alike.

const std = @import("std");
const rounds = @import("mlx_serve").spec.rounds;

/// The most requests of a round.
pub const max_requests = 32;
/// The most rows it reads: the widest block of 16 requests. What a round's rows cost keeps it narrower, for 32 too.
pub const max_rows = 256;
/// The most drafts of one request, guessed or copied.
pub const max_drafts = rounds.MAX_DRAFTS;
/// The widest round whose rows each get the words they have alone.
const exact_rows = rounds.MAX_ROWS;
/// Groups of up to this many keep to `exact_rows`.
const exact_requests = 3;
/// How far a larger group's drafts must beat its plain round: chances and costs are estimates, a plain round is not.
const clear_gain = 1.15;
/// The rounds between two at which a larger group's requests that stopped guessing try one guess. All do in the same
/// round, as all wait for it, and the number is odd: groups that draft in turn each come to theirs.
const retry_every = 31;
/// The requests whose records are kept: with more of them alive than a round takes, groups draft in turn.
const max_records = 4 * max_requests;

/// A round's time by its rows, in ms, on two M5 Ultra over Thunderbolt. One rank's part is measured up to 256 rows: a
/// further one costs 1.06 ms from 64 to 96, 0.50 behind them. The link's part is an estimate. Only the ratios matter.
const Cost = struct {
    fixed: f32,
    row: f32,

    const exact: Cost = .{ .fixed = 15, .row = 4.4 };
    const wide: Cost = .{ .fixed = 91, .row = 1.22 };
    /// By then nearly every expert is read, and a further row adds its own arithmetic alone.
    const crowd: Cost = .{ .fixed = 148.6, .row = 0.62 };
    const crowd_rows = 96;

    fn of(rows: usize) f32 {
        const c: Cost = if (rows <= exact_rows) exact else if (rows <= crowd_rows) wide else crowd;
        return c.fixed + c.row * @as(f32, @floatFromInt(rows));
    }
};

/// The drafts one request could verify.
pub const Offer = struct {
    /// The chance that a draft stays, and so do all before it.
    chance: [max_drafts]f32 = undefined,
    n: usize,
    /// The round reads the first one, whatever it brings.
    must: bool = false,
    /// How many of them the round reads.
    take: usize = 0,

    /// `each[k]`: the chance of draft k where those before it stayed.
    fn init(each: []const f32) Offer {
        var o: Offer = .{ .n = each.len };
        var all: f32 = 1;
        for (each, o.chance[0..each.len]) |p, *chance| {
            all *= p;
            chance.* = all;
        }
        return o;
    }
};

/// The most rows a round of `requests` reads. A request's bill holds the states of `exact_rows` of them.
pub fn limit(requests: usize) usize {
    return if (requests <= exact_requests) exact_rows else @min(max_rows, requests * exact_rows);
}

/// Fills every offer's `take`.
pub fn share(offers: []Offer) void {
    var order: [max_rows]u8 = undefined;
    var n: usize = 0;
    var paid: usize = 0;
    var tokens: f32 = @floatFromInt(offers.len);
    var best = tokens / Cost.of(offers.len);
    if (offers.len > exact_requests) best *= clear_gain;
    for (offers, 0..) |*o, i| if (o.must) {
        tokens += o.chance[0];
        o.take = 1;
        order[n] = @intCast(i);
        n += 1;
    };
    paid = n;
    while (offers.len + n < limit(offers.len)) {
        const i = likeliest(offers) orelse break;
        tokens += offers[i].chance[offers[i].take];
        offers[i].take += 1;
        order[n] = @intCast(i);
        n += 1;
        const rate = tokens / Cost.of(offers.len + n);
        if (rate > best) {
            best = rate;
            paid = n;
        }
    }
    for (order[paid..n]) |i| offers[i].take -= 1;
}

/// The offer with the likeliest next draft; of equal ones the first with the fewest taken.
fn likeliest(offers: []const Offer) ?usize {
    var best: ?usize = null;
    for (offers, 0..) |*o, i| {
        if (o.take == o.n) continue;
        const b = &offers[
            best orelse {
                best = i;
                continue;
            }
        ];
        const a, const c = .{ o.chance[o.take], b.chance[b.take] };
        if (a > c or (a == c and o.take < b.take)) best = i;
    }
    return best;
}

/// What the rounds of one request kept.
pub const Record = struct {
    /// The host's id of the request; null: free.
    request: ?u32 = null,
    /// The turn that asked for it last.
    used: u64 = 0,
    guesses: rounds.Acceptance = .{ .prior = rounds.Acceptance.GREEDY },
    copies: rounds.CopyStats = .{},
    /// Its guesses up to the first refused one of each round, and those kept, over far more rounds than `guesses` holds.
    tested: f32 = 0,
    kept: f32 = 0,

    /// The share of them a round that guesses leaves.
    const long_keep = 0.99;
    /// The guesses the first prior is worth.
    const first_weight = 6;

    pub const Kind = enum { guess, copy };

    /// `sampled`: this round's guesses are drawn. The host says so only with the rounds that guess.
    pub fn offer(r: *Record, kind: Kind, n: usize, sampled: bool, round: Round) Offer {
        var each: [max_drafts]f32 = undefined;
        var must = false;
        switch (kind) {
            .guess => {
                const first: f32 = if (sampled) rounds.Acceptance.SAMPLED else rounds.Acceptance.GREEDY;
                r.guesses.prior = first;
                if (round.requests > exact_requests) {
                    // One that stopped guessing keeps its odds, and goes on after a retry while its guesses are kept.
                    r.guesses.prior = (r.kept + first_weight * first) / (r.tested + first_weight);
                    must = n > 0 and (round.retry or r.guesses.last_full orelse false);
                }
                r.guesses.fill(each[0..n]);
            },
            // The host copies only where a long stretch before agrees.
            .copy => @memset(each[0..n], r.copies.probability(rounds.CopyStats.STRONG)),
        }
        var o: Offer = .init(each[0..n]);
        o.must = must;
        return o;
    }

    pub fn learn(r: *Record, kind: Kind, read: u32, kept: u32) void {
        switch (kind) {
            // Without a guess the counts fade, so the request guesses again.
            .guess => if (read == 0) r.guesses.idle() else {
                r.guesses.observe(read, kept, kept == read);
                r.tested = r.tested * long_keep + @as(f32, @floatFromInt(@min(read, kept + 1)));
                r.kept = r.kept * long_keep + @as(f32, @floatFromInt(kept));
            },
            .copy => if (read > 0) r.copies.observe(rounds.CopyStats.STRONG, read, kept),
        }
    }
};

/// What the offers of a round's requests depend on beside their own records.
pub const Round = struct {
    requests: usize,
    /// Those that stopped guessing try one guess.
    retry: bool = false,
};

/// The records of the requests that draft together.
pub const Book = struct {
    records: [max_records]Record = @splat(.{}),
    turn: u64 = 0,
    rounds: u64 = 0,

    pub fn next(b: *Book, requests: usize) Round {
        b.rounds += 1;
        return .{ .requests = requests, .retry = b.rounds % retry_every == 0 };
    }

    /// `request`'s record; a new one takes a free place, or that of the record asked for the longest ago.
    pub fn of(b: *Book, request: u32) *Record {
        b.turn += 1;
        var oldest = &b.records[0];
        const found = for (&b.records) |*r| {
            if (r.request == request) break r;
            if (r.used < oldest.used) oldest = r;
        } else null;
        const r = found orelse new: {
            oldest.* = .{ .request = request };
            break :new oldest;
        };
        r.used = b.turn;
        return r;
    }

    /// `request` has ended; its id may name another one.
    pub fn release(b: *Book, request: u32) void {
        for (&b.records) |*r| if (r.request == request) {
            r.* = .{};
        };
    }
};

const testing = std.testing;

fn alike(comptime n: usize, each: []const f32) [n]Offer {
    return @splat(.init(each));
}

fn rowsOf(offers: []const Offer) usize {
    var n: usize = offers.len;
    for (offers) |o| n += o.take;
    return n;
}

test "glm53_tp: a full group reads three guesses each where nearly all stay, two where fewer do, none where few do" {
    for ([_]struct { [3]f32, usize }{
        .{ .{ 0.96, 0.96, 0.96 }, 3 },
        .{ .{ 0.72, 0.58, 0.45 }, 2 },
        .{ .{ 0.2, 0.2, 0.2 }, 0 },
    }) |c| {
        inline for (.{ 16, max_requests }) |n| {
            var offers = alike(n, &c[0]);
            share(&offers);
            for (offers) |o| try testing.expectEqual(c[1], o.take);
        }
    }
}

test "glm53_tp: a round never reads more than its rows, and up to three requests stay within an exact one" {
    const long: [max_drafts]f32 = @splat(0.99);
    inline for (.{ 16, max_requests }) |n| {
        var most = alike(n, &long);
        share(&most);
        try testing.expectEqual(max_rows, rowsOf(&most));
    }
    try testing.expectEqual(4 * exact_rows, limit(4));
    inline for (.{ 2, 3 }) |n| {
        var few = alike(n, &long);
        share(&few);
        try testing.expectEqual(exact_rows, rowsOf(&few));
        for (few) |o| try testing.expect(o.take >= exact_rows / n - 1);
    }
}

test "glm53_tp: the drafts likeliest to stay are read first, whoever offers them" {
    const copy: [max_drafts]f32 = @splat(0.98);
    var offers = alike(16, &.{ 0.9, 0.2, 0.2 });
    for (offers[0..4]) |*o| o.* = .init(&copy);
    offers[15] = .init(&.{});
    share(&offers);
    try testing.expect(rowsOf(&offers) <= max_rows);
    for (offers[0..4]) |o| try testing.expectEqual(max_drafts, o.take);
    for (offers[4..15]) |o| try testing.expectEqual(1, o.take);
    try testing.expectEqual(0, offers[15].take);
}

test "glm53_tp: requests that copy leave the others of a full group their guesses" {
    const copy: [max_drafts]f32 = @splat(0.98);
    var offers = alike(16, &.{ 0.8, 0.8, 0.8 });
    for (offers[0..5]) |*o| o.* = .init(&copy);
    share(&offers);
    for (offers[0..5]) |o| try testing.expectEqual(max_drafts, o.take);
    for (offers[5..]) |o| try testing.expectEqual(3, o.take);
}

test "glm53_tp: a draft too unsure for a round of 64 rows is read in a crowded one" {
    for ([_]struct { usize, usize }{ .{ 3, 3 }, .{ 5, 7 } }) |c| {
        var each: [7]f32 = @splat(0.999);
        each[c[0]] = 0.45;
        var offers = alike(16, each[0 .. c[0] + 2]);
        share(&offers);
        for (offers) |o| try testing.expectEqual(c[1], o.take);
    }
}

test "glm53_tp: a round's time never falls with its rows" {
    for (1..max_rows) |n| try testing.expect(Cost.of(n) < Cost.of(n + 1));
}

test "glm53_tp: a request's record follows its own rounds, and a new request starts afresh" {
    const few: Round = .{ .requests = 2 };
    var b: Book = .{};
    for (0..20) |_| {
        b.of(1).learn(.guess, 3, 0);
        b.of(2).learn(.guess, 3, 3);
        b.of(2).learn(.copy, 4, 0);
    }
    try testing.expect(b.of(1).offer(.guess, 1, false, few).chance[0] < 0.2);
    try testing.expect(b.of(2).offer(.guess, 3, false, few).chance[2] > 0.8);
    try testing.expect(b.of(2).offer(.copy, 1, false, few).chance[0] < 0.4);
    // The first one ends, and its id names another request.
    b.release(1);
    for ([_]Round{ few, .{ .requests = max_requests } }) |x| try testing.expectApproxEqAbs(rounds.Acceptance.GREEDY, b.of(1).offer(.guess, 1, false, x).chance[0], 1e-6);
    try testing.expect(b.of(2).offer(.copy, 1, false, few).chance[0] < 0.4);
    // One that made no guess for a while tries again.
    const r = b.of(3);
    for (0..20) |_| r.learn(.guess, 1, 0);
    for (0..64) |_| r.learn(.guess, 0, 0);
    try testing.expect(r.offer(.guess, 1, false, few).chance[0] > 0.6);
}

test "glm53_tp: in a larger group a request whose guesses were refused tries one again, not three, at the group's retry" {
    var r: Record = .{};
    for (0..20) |_| r.learn(.guess, 3, 0);
    for (0..200) |_| r.learn(.guess, 0, 0);
    for ([_]usize{ 4, 8, 16, max_requests }) |n| for ([_]bool{ false, true }) |retry| {
        var offers: [max_requests]Offer = undefined;
        for (offers[0..n]) |*o| o.* = r.offer(.guess, 3, false, .{ .requests = n, .retry = retry });
        share(offers[0..n]);
        for (offers[0..n]) |o| try testing.expectEqual(@intFromBool(retry), o.take);
    };
}

test "glm53_tp: a larger group whose guesses seldom stay reads plain rounds, and drafts again once its text turns easy" {
    // The chance of each guess where those before it stayed.
    const poor = [_]f32{ 0.59, 0.42, 0.43 };
    const easy = [_]f32{ 0.95, 0.93, 0.93 };
    var prng: std.Random.DefaultPrng = .init(7);
    // Among 32 a further row is so cheap that even these guesses pay.
    for ([_]usize{ 4, 8, 16 }) |n| {
        var b: Book = .{};
        var drafted: [2]usize = @splat(0);
        for (0..600) |turn| {
            const stays = if (turn < 300) &poor else &easy;
            const round = b.next(n);
            var offers: [max_requests]Offer = undefined;
            for (offers[0..n], 0..) |*o, id| o.* = b.of(@intCast(id)).offer(.guess, 3, false, round);
            share(offers[0..n]);
            const drafts = rowsOf(offers[0..n]) - n;
            if (turn < 300) drafted[0] += @intFromBool(drafts > 0);
            if (turn >= 500) drafted[1] += @intFromBool(drafts >= 2 * n);
            for (offers[0..n], 0..) |o, id| {
                var kept: u32 = 0;
                while (kept < o.take and prng.random().float(f32) < stays[kept]) kept += 1;
                b.of(@intCast(id)).learn(.guess, @intCast(o.take), kept);
            }
        }
        try testing.expect(drafted[0] < 130);
        try testing.expect(drafted[1] > 30);
    }
}

test "glm53_tp: requests that draft in turn, more than one round takes, each keep their record" {
    var b: Book = .{};
    const alive = 2 * max_requests;
    for (0..20) |_| for (0..alive) |id| b.of(@intCast(id)).learn(.guess, 3, 0);
    for (0..alive) |id| try testing.expect(b.of(@intCast(id)).offer(.guess, 1, false, .{ .requests = max_requests }).chance[0] < 0.2);
}

test "glm53_tp: a sampled request's first guesses start from a sampled one's odds, whatever its rounds before read" {
    for ([_]struct { Record.Kind, u32 }{ .{ .copy, 4 }, .{ .guess, 0 } }) |before| {
        var r: Record = .{};
        _ = r.offer(before[0], before[1], false, .{ .requests = max_requests });
        r.learn(before[0], before[1], before[1]);
        try testing.expectApproxEqAbs(rounds.Acceptance.SAMPLED, r.offer(.guess, 1, true, .{ .requests = max_requests }).chance[0], 1e-6);
    }
}
