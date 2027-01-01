//! The launches of few rows: 2 to 6 of one user's draft round, and the plain step of 2 to 4 users. Each form serves the row counts it was faster at. Draft rounds of several users keep the launches they had: they have more rows,
//! and from 7 on the forms lose.

const std = @import("std");

/// The rows the texts are made for.
pub const least = 2;
pub const most = 6;

/// The most rows of each form. Stream, router and picks in one launch (`dsv41.ffnPreOne`), in the words of today's launches:
const router_most = 6;
/// wo_b on vectors (decode/wo_b_rows.zig), in the words a row has alone:
const output_most = 5;
/// wq_b on twice the threadgroups, in the same words, the drafter's launches too:
const query_most = 3;
/// Several users with a row each take the router and the output above and the fused projections of a solo round, whose rows have the words of a lone
/// step's. 2 and 4 users were faster by 8 %. At 8 the projections, two launches there, lost 0.4 ms a step and the other two showed no sure gain.
const users_most = 4;

/// Row tests also run the generic products used at other widths.
const Reference = if (@import("builtin").is_test) struct {
    pub var generic = false;
} else void;

pub fn set(to: bool) void {
    Reference.generic = !to;
}

fn serves(top: usize, rows: usize) bool {
    return (!@import("builtin").is_test or !Reference.generic) and rows >= least and rows <= top;
}

/// Several users' step with a row each: a plain one.
pub fn users(rows: usize, slots: usize) bool {
    return slots > 1 and rows == slots and serves(users_most, rows);
}

pub fn router(rows: usize, slots: usize) bool {
    return if (slots == 1) serves(router_most, rows) else users(rows, slots);
}

pub fn query(rows: usize) bool {
    return serves(query_most, rows);
}

pub fn output(rows: usize, slots: usize) bool {
    return if (slots == 1) serves(output_most, rows) else users(rows, slots);
}

test "dsv41_tp rows: each form serves its own counts, and the generic reference takes every width" {
    const t = std.testing;
    defer set(true);
    for ([_]bool{ false, true }) |x| {
        set(x);
        for (0..most + 3) |n| {
            try t.expectEqual(x and n >= 2 and n <= 6, router(n, 1));
            try t.expectEqual(x and n >= 2 and n <= 5, output(n, 1));
            try t.expectEqual(x and n >= 2 and n <= 3, query(n));
            for (2..most + 3) |slots| for ([_]bool{ users(n, slots), router(n, slots), output(n, slots) }) |on_here|
                try t.expectEqual(x and n == slots and n <= 4, on_here);
            try t.expect(!users(n, 1));
        }
    }
}
