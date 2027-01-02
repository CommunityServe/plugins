//! How often a draft stays when the drafter says how sure it is of it, counted over all requests of this load. The drafter says 0.85 where 0.62
//! stay (`out/sure/sampled.jsonl`, 19,994 places). Every rank sees the same rounds, so all count alike.

const std = @import("std");

/// Bands of what the drafter says.
const edges = [_]f32{ 0.3, 0.5, 0.65, 0.8, 0.9, 0.96, 0.99 };
const bands = edges.len + 1;

fn band(says: f32) usize {
    var n: usize = 0;
    for (edges) |e| n += @intFromBool(says >= e);
    return n;
}

/// One kind of draft: drawn from the drafter's odds, or its best word.
pub const Counts = struct {
    /// The sum of what the drafter said of the drafts whose place was reached, and how many stayed. It begins with 100 of the recorded ones a band.
    said: [bands]f32 = .{ 20, 41, 58, 73, 85, 93, 97.7, 99.8 },
    kept: [bands]f32 = .{ 14.3, 23.6, 34, 45.7, 61.5, 76.7, 89.1, 98.9 },

    /// The chance that a draft the drafter is `says` sure of stays, behind others that did.
    pub fn of(c: *const Counts, says: f32) f32 {
        const b = band(says);
        return @min(0.999, says * c.kept[b] / c.said[b]);
    }

    /// A round read drafts the drafter was `sure` of, and kept the first `accepted`. Nothing is learned behind the first that went.
    pub fn learn(c: *Counts, sure: []const f32, accepted: u32) void {
        for (sure, 0..) |s, k| {
            const b = band(s);
            c.said[b] += s;
            c.kept[b] += @floatFromInt(@intFromBool(k < accepted));
            // The last 4,000 or so count.
            if (c.said[b] > 4000) for ([_]*f32{ &c.said[b], &c.kept[b] }) |x| {
                x.* /= 2;
            };
            if (k == accepted) break;
        }
    }
};

test "hy41_tp: a draft's chance follows what stayed of those the drafter was as sure of" {
    const testing = std.testing;
    var c: Counts = .{};
    try testing.expectApproxEqAbs(0.62, c.of(0.86), 0.01);
    // What the drafter is surer of stays likelier within a band.
    try testing.expect(c.of(0.89) > c.of(0.81));
    const other = c.of(0.7);
    // The second goes: the third, behind it, teaches nothing.
    for (0..2000) |_| c.learn(&.{ 0.85, 0.85, 0.7 }, 1);
    try testing.expectApproxEqAbs(0.5, c.of(0.85), 0.01);
    try testing.expectEqual(other, c.of(0.7));
    for (0..20000) |_| c.learn(&.{0.85}, 1);
    try testing.expectApproxEqAbs(0.999, c.of(0.85), 0.002);
}
