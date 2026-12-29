//! Work submitted before the host has read what a step picked. Both ranks do it or neither.
//! A lone greedy request's plain step is then a round without drafts: one wait, and the first layers of the next step behind the head.
//! It answers as without them.
//!
//! The order of the link calls, alike on both ranks. `E`: a table's rows (gather), `S`: a layer's two sums, `H`: the head (gather).
//!   off:  E1 S0 S1 .. H | wait, wait | E1 S0 ..
//!   on:   EN SN .. H S0' E1' S1' .. | wait | SN ..   (': the next step's first N layers; E1' is a late row, late_rows.zig)
//!   on, sampled:   EN SN .. R I S0' E1' S1' .. | wait | SN ..   (R: the whole row, I: rank 0's token)
//! Early work is asked for by what both ranks hold alike (the plan, the gathered picks), and it is submitted whether or not
//! the next call takes it, so an end, a cancellation or a second request leaves no collective half met.

const std = @import("std");
const kit = @import("mlx_serve");
const inside = @import("inside.zig");

/// The most layers of the next plain step that are begun ahead (`Dsv41Model.ahead`).
pub const most_ahead = 4;
/// For tests: a link that runs a call when the graph is built. The late row must then be given before it is asked for.
pub var eager_link = false;
/// For tests: the host waits for the begun layers before it looks at the pick, as MLX may make it.
pub var host_waits = false;

/// Whether the server this library is built for asks the drafter for plain steps (`plain_rounds`). Without that they come as
/// forwards, which begin nothing.
pub const hooked = @hasField(kit.abi.plugin.NativeDrafter, "plain_rounds");

/// Whether that server also hands its sampler to a step (`Forward.sampler`).
pub const samples = hooked and @hasField(kit.abi.plugin.NativeDrafter, "plain_sampled");
pub const Sampler = if (samples) kit.abi.plugin.Sampler else anyopaque;

/// Whether it sends the plain steps of several requests as one round (`plain_group`).
pub const groups = samples and @hasField(kit.abi.plugin.NativeDrafter, "plain_group");

/// Whether no step follows from this request's pick.
pub fn endsHere(f: *const kit.abi.plugin.Forward) bool {
    return if (comptime groups) f.endsHere() else false;
}

pub fn samplerOf(f: *const kit.abi.plugin.Forward) ?*const Sampler {
    return if (comptime samples) f.samplerOf() else null;
}

var setting = false;
var draws = false;
var joint = false;

/// The load calls it before the ranks compare.
pub fn begin() void {
    unasked = .{};
    setting = hooked;
    draws = samples;
    joint = groups;
}

/// Whether several requests' plain steps are one round: the picks in the step, one wait, and the first layers of the next step behind the head.
/// Never on a server that does not send them so.
pub fn together() bool {
    return groups and setting and joint;
}

/// For tests.
pub fn setTogether(to: bool) void {
    joint = to;
}

/// Whether sampled requests take the same plain steps. Rank 0's word alone counts, for the other
/// rank runs what it is sent.
pub fn sampled() bool {
    return draws and setting;
}

/// For tests.
pub fn setSampled(to: bool) void {
    draws = to;
}

pub fn on() bool {
    return setting;
}

/// Whether the server that loaded this library asks for plain steps. Only what it does tells: one older than `plain_rounds` reads past the field,
/// and nothing it hands to a load names its version. It sends each plain step as a forward.
pub const Unasked = struct {
    asked: bool = false,
    steps: u32 = 0,

    /// So many steps of one row come as forwards before the log says so. A server that knows the field does not ask for a request with
    /// penalties, a grammar or log-probabilities either, so the line says what was seen, not what the server is.
    pub const enough = 32;

    /// The forward `f` of the server's own comes. True once a load, on the rank the server asks, if it asked for nothing until then.
    pub fn step(u: *Unasked, f: *const Forward, rank: u32) bool {
        if (u.asked or rank != 0 or u.steps == enough) return false;
        if (f.mode == .prefill or f.rows != 1 or f.slots.len > 1 or ofPrompt(f)) return false;
        u.steps += 1;
        return u.steps == enough;
    }
};

const Forward = kit.abi.plugin.Forward;

/// Whether `f` is a prompt's, as far as the server says it: the call of an older one ends before the field.
fn ofPrompt(f: *const Forward) bool {
    return f.size >= @offsetOf(Forward, "prefill") + @sizeOf(bool) and f.prefill;
}
/// This load's.
pub var unasked: Unasked = .{};

/// What one request's plain steps did with the work submitted early. One that was begun and not taken was thrown away.
pub const Tally = struct {
    pub const Count = struct { ran: u32 = 0, begun: u32 = 0, taken: u32 = 0 };
    step: Count = .{},
    /// Its plain steps beside other requests', as one round of them all.
    group: Count = .{},
    /// The layers all of them began.
    layers: u32 = 0,
    /// Steps that ran twice, for want of a late row.
    again: u32 = 0,
    crossed: inside.Count = .{},

    /// The request's lines at its end, where plain steps begin early.
    pub fn end(t: *const Tally, slot: u32) void {
        const s = t.step;
        const g = t.group;
        if (setting and g.ran > 0) kit.log.info("[start] slot={d} beside others: steps={d} begun={d} taken={d} thrown={d} again={d}\n", .{ slot, g.ran, g.begun, g.taken, g.begun - g.taken, t.again });
        if (!setting or s.ran == 0) return;
        kit.log.debug("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} layers={d} again={d}\n", .{ slot, s.ran, s.begun, s.taken, s.begun - s.taken, t.layers, t.again });
        t.crossed.end(s.ran);
    }
};

/// For tests.
pub fn set(to: bool) void {
    setting = to;
}

test "dsv41_tp start: a server that never asks for plain steps is told once, one that asked and the other rank never" {
    const t = std.testing;
    const f = oneRow;
    var old: Unasked = .{};
    for (1..Unasked.enough) |_| try t.expect(!old.step(&f, 0));
    try t.expect(old.step(&f, 0));
    for (0..3 * Unasked.enough) |_| try t.expect(!old.step(&f, 0));
    var new: Unasked = .{};
    for (1..Unasked.enough) |_| try t.expect(!new.step(&f, 0));
    new.asked = true;
    for (0..3 * Unasked.enough) |_| try t.expect(!new.step(&f, 0));
    var other: Unasked = .{};
    for (0..3 * Unasked.enough) |_| try t.expect(!other.step(&f, 1));
}

const oneRow: Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(&.{7}), .slots = .of(&.{1}), .positions = .of(&.{5}) };

test "dsv41_tp start: only a step of one request and one row counts, not a prompt whole or its last row" {
    const t = std.testing;
    var fs: [6]Forward = @splat(oneRow);
    fs[1].mode = .batched_rows;
    // An older server ends the call before the field: what lies there is not its word.
    fs[2].prefill = true;
    fs[2].size = @offsetOf(Forward, "prefill");
    fs[3].prefill = true;
    fs[4].rows = 2;
    fs[5].slots = .of(&.{ 1, 2 });
    for (fs, [_]u32{ 1, 1, 1, 0, 0, 0 }) |f, want| {
        var u: Unasked = .{};
        _ = u.step(&f, 0);
        try t.expectEqual(want, u.steps);
    }
    var u: Unasked = .{};
    var whole = oneRow;
    whole.mode = .prefill;
    _ = u.step(&whole, 0);
    try t.expectEqual(0, u.steps);
}
