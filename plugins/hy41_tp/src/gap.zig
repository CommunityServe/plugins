//! What a draft round does while the GPU still has the drafter's or the trunk's work, so that the GPU never waits for the host to read. Both ranks
//! load the same plugin and choose by what both hold alike, so their link calls stay in one order.
//!   neither:  trunk .. H | wait | drafter | wait | E S0 S1 .. H
//!   start:    trunk .. H | wait | drafter E S0 | S1 .. H          the round's rows are chosen while the GPU has layer 0
//!   behind:   trunk .. H drafter | wait | E S0 S1 .. H            the GPU counts the drafts that stay
//! With `start` the rows the round then does not choose go no further than layer 0. A round of fewer rows is rounded there as that of all.

const std = @import("std");
const kit = @import("mlx_serve");

/// The most requests whose rounds do this.
pub const most_users = 4;

/// For tests: a fault to be found.
pub var fault: enum { none, count, never, no_drafts } = .none;

pub fn on(users: usize) bool {
    return users <= most_users and (!@import("builtin").is_test or fault != .never);
}

// Tests compare the same layer-0 rounding against drafts computed synchronously.
pub fn drafts(users: usize) bool {
    return on(users) and (!@import("builtin").is_test or fault != .no_drafts);
}

pub const Count = struct {
    /// Rounds, whichever way.
    rounds: u64 = 0,
    /// `start`: layer 0 handed over, and gone on behind; those handed over before the drafts were there; rounds that went on with fewer rows, and
    /// the rows left out.
    begun: u64 = 0,
    taken: u64 = 0,
    ahead: u64 = 0,
    cut: u64 = 0,
    rows: u64 = 0,
    /// `behind`: drafts handed over behind the trunk; those a later round read; those let go; rounds that had to go the other way.
    drafted: u64 = 0,
    read: u64 = 0,
    thrown: u64 = 0,
    left: u64 = 0,

    fn tell(n: *const Count, what: []const u8, id: u32) void {
        kit.log.debug("[gap] {s}={d} rounds {d} begun {d} taken {d} thrown {d} ahead {d} cut {d} rows {d} drafted {d} read {d} unread {d} left {d}\n", .{ what, id, n.rounds, n.begun, n.taken, n.begun - n.taken, n.ahead, n.cut, n.rows, n.drafted, n.read, n.thrown, n.left });
    }

    fn since(n: Count, was: Count) Count {
        var out: Count = undefined;
        inline for (@typeInfo(Count).@"struct".field_names) |f| @field(out, f) = @field(n, f) - @field(was, f);
        return out;
    }
};

/// One load's counts. What requests beside each other did stands in the line of the first to end.
pub const Counts = struct {
    all: Count = .{},
    told: Count = .{},

    pub fn request(c: *Counts, slot: u32) void {
        const n = c.all.since(c.told);
        c.told = c.all;
        if (n.begun + n.drafted > 0) n.tell("slot", slot);
    }

    pub fn load(c: *const Counts) void {
        if (c.all.begun + c.all.drafted > 0) c.all.tell("load", 0);
    }
};

/// What a round of more requests took from the caches ahead of its drafts: one array per indexed layer and slot that might complete a group, one
/// history per slot. Tests read it.
pub const Prepared = struct {
    open_made: usize = 0,
    open_used: usize = 0,
    history_made: usize = 0,
    history_used: usize = 0,
};
