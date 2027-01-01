//! The rows of the group round whose trunk this thread builds. The same launches also serve drafts, prompt pieces, cuts
//! of a larger batch and writers hosted by a prompt: those keep their own forms.
//! Two ranks can run on separate threads in the same process.
const std = @import("std");

const Round = struct { rows: usize = 0, hosted: bool = false };
threadlocal var now: Round = .{};

pub fn enter(slots: usize, rows: usize, inside_prompt: bool) Round {
    const saved = now;
    now = if (inside_prompt or saved.hosted) .{ .hosted = true } else .{ .rows = if (slots >= 2) rows else 0 };
    return saved;
}

pub fn leave(saved: Round) void {
    now = saved;
}

pub fn hosted() bool {
    return now.hosted;
}

/// The router's dot product in eight parts of K: another order of the f32 sum.
pub fn routerInEight(rows: usize) bool {
    return rows == now.rows and rows >= 56 and rows <= 95;
}

/// A layer's stream mixes by simdgroup, the same words.
pub fn mixesBySimdgroup(rows: usize) bool {
    return rows == now.rows and rows >= 37 and rows <= 40;
}

test "dsv41_tp trunk: only a whole launch of a group's own round takes the forms" {
    const t = std.testing;
    for ([_]usize{ 1, 2, 8, 32 }) |slots| for (1..130) |rows| {
        const saved = enter(slots, rows, false);
        defer leave(saved);
        try t.expectEqual(slots > 1 and rows >= 56 and rows <= 95, routerInEight(rows));
        try t.expectEqual(slots > 1 and rows >= 37 and rows <= 40, mixesBySimdgroup(rows));
        try t.expect(!routerInEight(rows - 1) and !mixesBySimdgroup(rows - 1));
        // A prompt's guests, and what they start.
        const guest = enter(slots, rows, true);
        const nested = enter(slots, rows, false);
        try t.expect(hosted() and !routerInEight(rows) and !mixesBySimdgroup(rows));
        leave(nested);
        leave(guest);
        try t.expectEqual(slots > 1 and rows >= 56 and rows <= 95, routerInEight(rows));
    };
    try t.expect(!hosted());
}
