//! What one user's draft round hands the GPU before the host has read the round before. Both ranks choose by what both hold alike, so their link calls stay in one order.
//!   off:    trunk | wait | drafter | wait | trunk
//!   freed:  trunk, drafter | wait | trunk        the GPU counts the drafts that stay
//! Layer 0 of the next round behind the drafter lost 76 us a round on code on two M5 Ultra (28 December 2026), so the round waits for its drafts.

const std = @import("std");
const log = @import("mlx_serve").log;

pub const Parts = packed struct(u8) {
    /// The next drafts go out behind the trunk, from the accept count on the GPU (`dspark.freeAfter`). Same words.
    freed: bool = false,
    /// The drafter's five rows run on the joined projections and output that several requests' drafts take. The drafts may be others, and
    /// with them a round's rows. A pack without those formats keeps the drafter's own launches.
    joined: bool = false,
    _: u6 = 0,
};

pub const shipped: Parts = .{ .freed = true, .joined = true };
const Reference = if (@import("builtin").is_test) struct {
    var parts: Parts = shipped;
} else void;

/// This load's. Rounds come from one thread.
var all: Counts = .{};
var told: Counts = .{};

pub fn reset() void {
    all = .{};
    told = .{};
}

pub fn on() Parts {
    return if (@import("builtin").is_test) Reference.parts else shipped;
}

/// The reference model can finish the trunk before it starts a draft.
pub fn set(to: Parts) void {
    Reference.parts = to;
    reset();
}

/// Work submitted early. All that was begun is taken or thrown.
pub const Early = struct {
    /// Rounds behind which it could go out.
    could: u32 = 0,
    begun: u32 = 0,
    taken: u32 = 0,
    thrown: u32 = 0,
    /// The GPU's token or place was not the host's. Never.
    wrong: u32 = 0,

    pub fn whole(e: Early) bool {
        return e.taken + e.thrown == e.begun and e.wrong == 0;
    }
};

pub const Counts = struct {
    drafts: Early = .{},
    /// A lone request's drafter layers on the joined launches.
    joined: u32 = 0,
};

pub fn counts() *Counts {
    return &all;
}

fn less(a: anytype, b: @TypeOf(a)) @TypeOf(a) {
    var out = a;
    inline for (@typeInfo(@TypeOf(a)).@"struct".field_names) |f| @field(out, f) = if (@TypeOf(@field(a, f)) == u32) @field(a, f) - @field(b, f) else less(@field(a, f), @field(b, f));
    return out;
}

/// A request ended, or with null the load. What requests beside each other did stands in the line of the first to end.
pub fn end(slot: ?u32) void {
    const c = if (slot == null) all else less(all, told);
    told = all;
    if (c.drafts.begun + c.joined == 0) return;
    const d = &c.drafts;
    const line = "[gap] {s} {d}: drafts could {d} begun {d} taken {d} thrown {d} wrong {d}, joined {d}\n";
    const args = .{ if (slot == null) "load" else "slot", slot orelse 0, d.could, d.begun, d.taken, d.thrown, d.wrong, c.joined };
    if (slot == null) log.info(line, args) else log.debug(line, args);
}

test "dsv41_tp gaps: a count lost, taken twice or not the host's shows, and a request's line holds its own" {
    const t = std.testing;
    defer set(shipped);
    const good: Early = .{ .could = 6, .begun = 5, .taken = 4, .thrown = 1 };
    try t.expect(good.whole());
    inline for (.{ "begun", "taken", "thrown", "wrong" }) |f| {
        var bad = good;
        @field(bad, f) += 1;
        try t.expect(!bad.whole());
    }
    set(shipped);
    all = .{ .drafts = good, .joined = 7 };
    end(4);
    all.joined += 3;
    try t.expectEqual(Counts{ .joined = 3 }, less(all, told));
}
