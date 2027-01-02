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
    /// Plain rounds of a group: those begun behind the one before, and those of them that a round took.
    plain: u64 = 0,
    led: u64 = 0,

    fn tell(n: *const Count, what: []const u8, id: u32) void {
        kit.log.debug("[gap] {s}={d} rounds {d} begun {d} taken {d} thrown {d} ahead {d} cut {d} rows {d} drafted {d} read {d} unread {d} left {d} plain {d} led {d}\n", .{ what, id, n.rounds, n.begun, n.taken, n.begun - n.taken, n.ahead, n.cut, n.rows, n.drafted, n.read, n.thrown, n.left, n.plain, n.led });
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
        if (n.begun + n.drafted + n.plain > 0) n.tell("slot", slot);
    }

    pub fn load(c: *const Counts) void {
        if (c.all.begun + c.all.drafted + c.all.plain > 0) c.all.tell("load", 0);
    }
};

pub const Trace = struct {
    enabled: bool = false,
    seq: u64 = 0,

    pub fn init() Trace {
        var it = std.mem.tokenizeAny(u8, if (std.c.getenv("MLX_SERVE_DIAG")) |v| std.mem.span(v) else return .{}, ", ");
        while (it.next()) |x| if (std.mem.eql(u8, x, "round-gaps")) return .{ .enabled = true };
        return .{};
    }

    fn now() i64 {
        return kit.util.io_util.nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
    }

    pub fn begin(t: *const Trace, users: usize) ?i64 {
        return if (t.enabled and users > 1) now() else null;
    }

    pub fn ended(t: *Trace, began: i64, rank: u32, lanes: anytype, outs: []const kit.abi.plugin.ForwardOut) void {
        const end = now();
        var rows: usize = 0;
        var tokens: usize = 0;
        var asked: usize = 0;
        var offered: usize = 0;
        var kept: usize = 0;
        var copies: usize = 0;
        var ahead: usize = 0;
        var led: usize = 0;
        for (lanes, outs) |*l, *out| {
            rows += out.round.rows;
            tokens += out.round.n;
            copies += @intFromBool(l.from == .host);
            ahead += @intFromBool(l.ahead);
            led = @intFromBool(l.before != null);
            if (l.draw_row != null) {
                asked += 1;
                offered += l.n;
                kept += out.round.accepted;
            }
        }
        kit.log.info("[hy-round] rank={d} seq={d} begin={d} us={d} slots={d} rows={d} tokens={d} asked={d} offered={d} kept={d} copy={d} ahead={d} led={d}\n", .{
            rank, t.seq, began, end - began, lanes.len, rows, tokens, asked, offered, kept, copies, ahead, led,
        });
        t.seq += 1;
    }
};
