//! What the launches of a command buffer may bind in a group's round. MLX ends a buffer past 50 x 2^20 numbers, and each attention launch over
//! eight chats of 13K tokens or more binds that much, as does one chat of 100K: nearly every launch was submitted by itself. Same words.
const std = @import("std");

/// The limit in MLX's unit of 2^20 numbers. The rows of 28 chats of 31K stay below it, a layer's experts do not: their launches go to the GPU
/// at once, as with MLX's own.
pub const mb = 512;
/// For tests: the groups' rounds that asked.
pub var asked: u32 = 0;

/// Whether a round of `slots` requests raises the limit.
pub fn serves(slots: usize) bool {
    if (slots < 2) return false;
    asked +|= 1;
    return true;
}

test "dsv41_tp tables: only grouped rounds raise the limit" {
    for (0..33) |n| try std.testing.expectEqual(n > 1, serves(n));
}
