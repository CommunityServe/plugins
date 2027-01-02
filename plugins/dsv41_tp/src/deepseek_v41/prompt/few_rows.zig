//! The experts of a prompt's piece of few rows: its last 128, which alone run the upper half of the layers, a short prompt, a label. They take the
//! launches of a step of many users (`dsv41.moeFused`), which read each expert once for all its rows. The formula and the number formats are the same.
//! The sums run in another order and round once a row, where the prompt's launches round what each expert adds.
const std = @import("std");
const log = @import("mlx_serve").log;
const dsv41 = @import("../deepseek_v41.zig");

/// The limit with a riding round. Measured on 29 December, on one Mac, with the experts that rows of 28 chats picked: 1,761 to 1,952 against 2,443 to 2,722 us a
/// layer at 128 rows, 2,253 to 2,430 against 2,859 to 3,177 at 192. With even picks also 4,595 against 5,335 at 384.
pub const most = 192;
/// A prompt alone can use the round kernel's plan limit.
pub const alone_most = @import("../decode/moe_nax.zig").max_rows;
// Only tests run the same shape through the prompt's reference gathers.
const Reference = if (@import("builtin").is_test) struct {
    var gathers = false;
} else void;

/// For tests: the calls that went this way.
pub var ran: u32 = 0;

/// For tests.
pub fn set(to: bool) void {
    Reference.gathers = !to;
    ran = 0;
}

/// Up to `region_rows` a prompt runs a step's launches as it is.
pub fn serves(rows: usize) bool {
    return (!@import("builtin").is_test or !Reference.gathers) and rows > dsv41.region_rows and rows <= most;
}

/// Keep the joint launch policy independent of the width of the riding round.
pub fn extended(rows: usize, riding: bool) bool {
    return (!@import("builtin").is_test or !Reference.gathers) and !riding and rows > most and rows <= alone_most;
}

pub fn note(rows: usize) void {
    if (ran == 0) log.info("[dsv41-prompt-end] a prompt's {d} rows take the experts' launches of a step\n", .{rows});
    ran +|= 1;
}

test "dsv41_tp prompt end: step experts serve 17 through 192 rows, or through 384 alone" {
    const t = std.testing;
    defer set(true);
    try t.expectEqual(384, alone_most);
    for ([_]bool{ true, false }) |use_step| {
        set(use_step);
        for (0..alone_most + 65) |n| {
            try t.expectEqual(use_step and n >= 17 and n <= 192, serves(n));
            try t.expectEqual(use_step and n >= 193 and n <= 384, extended(n, false));
            try t.expect(!extended(n, true));
        }
    }
}
