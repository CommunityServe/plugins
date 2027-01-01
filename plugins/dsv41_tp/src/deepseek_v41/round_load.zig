//! For tests: what the last round of drafts carried. A release keeps none of it.

const std = @import("std");

pub const on = @import("builtin").is_test;

/// Why a request's drafts were checked against the best token.
pub const Old = enum { mask, filter, greedy, copy, cap, missed };

pub const Load = struct {
    slots: usize = 0,
    /// Requests drafted early whose drafts the round took.
    reused: usize = 0,
    /// The next drafts began on the GPU behind this trunk.
    early: usize = 0,
    offered: usize = 0,
    kept: usize = 0,
    refused: usize = 0,
    old: usize = 0,
    why: std.EnumArray(Old, usize) = .initFill(0),

    pub fn fallback(l: *Load, why: Old) void {
        l.old += 1;
        l.why.getPtr(why).* += 1;
    }
};

pub var load: Load = .{};
