//! How many drafts of each request a round reads: those likeliest to stay, whoever offers them, as many as give the most tokens a ms. No
//! clock is read and nothing of the model is known here, so all ranks that are given the same numbers choose alike.
//! copied_from: plugins/glm53_tp/src/budget.zig (`Offer`, `share`; the costs come from the caller).

const std = @import("std");
const kit = @import("mlx_serve");

/// The most drafts of one request.
pub const max_drafts = kit.abi.plugin.max_round_tokens - 1;

/// The drafts one request could have read.
pub const Offer = struct {
    /// The chance that a draft stays, and so do all before it.
    chance: [max_drafts]f32 = undefined,
    n: usize,
    /// How many of them the round reads.
    take: usize = 0,

    /// `each[k]`: the chance of draft k where those before it stayed.
    pub fn init(each: []const f32) Offer {
        var o: Offer = .{ .n = each.len };
        var all: f32 = 1;
        for (each, o.chance[0..each.len]) |p, *chance| {
            all *= p;
            chance.* = all;
        }
        return o;
    }
};

/// Fills every new offer's `take`. `ms[r]` is what a round of `r` rows takes; it reads fewer rows than `ms` has entries.
pub fn share(offers: []Offer, ms: []const f32) void {
    var tokens: f32 = @floatFromInt(offers.len);
    var best = tokens / ms[offers.len];
    var paid: usize = 0;
    // A wider round can pay where the next width does not, so the first loss ends nothing.
    for (offers.len + 1..ms.len, 1..) |rows, n| {
        const o = likeliest(offers) orelse break;
        tokens += o.chance[o.take];
        o.take += 1;
        if (tokens / ms[rows] > best) {
            best = tokens / ms[rows];
            paid = n;
        }
    }
    for (offers) |*o| o.take = 0;
    for (0..paid) |_| likeliest(offers).?.take += 1;
}

/// The offer with the likeliest next draft; of equal ones the first with the fewest taken.
fn likeliest(offers: []Offer) ?*Offer {
    var best: ?*Offer = null;
    for (offers) |*o| {
        if (o.take == o.n) continue;
        if (best) |b| {
            const p, const q = .{ o.chance[o.take], b.chance[b.take] };
            if (p < q or (p == q and o.take >= b.take)) continue;
        }
        best = o;
    }
    return best;
}

const testing = std.testing;

fn taken(comptime n: usize, offers: *[n]Offer, ms: []const f32) [n]usize {
    for (offers) |*o| o.take = 0;
    share(offers, ms);
    var out: [n]usize = undefined;
    for (&out, offers) |*t, o| t.* = o.take;
    return out;
}

test "hy41_tp: a round reads the likeliest drafts of all its requests, while a row brings more than it costs" {
    const flat = [_]f32{ 0, 10, 11, 12, 13, 14, 15, 16, 17 };
    var alone = [_]Offer{.init(&.{ 0.9, 0.8, 0.05, 0.9 })};
    try testing.expectEqual([_]usize{2}, taken(1, &alone, &flat));
    var three = [_]Offer{ .init(&.{ 0.5, 0.5 }), .init(&.{ 0.95, 0.95, 0.95, 0.95 }), .init(&.{}) };
    try testing.expectEqual([_]usize{ 1, 4, 0 }, taken(3, &three, &flat));
    // No more rows than there are costs.
    try testing.expectEqual([_]usize{ 0, 1, 0 }, taken(3, &three, flat[0..5]));
    // A row that costs a whole round is never worth one that may not stay.
    try testing.expectEqual([_]usize{ 0, 0, 0 }, taken(3, &three, &.{ 0, 10, 20, 30, 40, 50, 60 }));
    // The third row alone does not pay, both together do.
    var step = [_]Offer{.init(&.{ 0.6, 0.98 })};
    try testing.expectEqual([_]usize{2}, taken(1, &step, &.{ 0, 10, 17, 17 }));
    // Equal ones share evenly.
    var alike: [4]Offer = @splat(.init(&.{ 0.9, 0.9, 0.9 }));
    for (&alike) |*o| o.chance = @splat(0.9);
    try testing.expectEqual([_]usize{ 1, 1, 1, 1 }, taken(4, &alike, flat[0..9]));
}
