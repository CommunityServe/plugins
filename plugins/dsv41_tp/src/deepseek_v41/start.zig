//! Work submitted before the host has read what a step picked.
//! A lone greedy request's plain step is then a round without drafts: one wait, and the first layers of the next step behind the head.
//! It answers as without them.
//!
//! The order of the link calls, alike on both ranks. `E`: a table's rows (gather), `S`: a layer's two sums, `H`: the head (gather).
//!   without the hook:  E1 S0 S1 .. H | wait, wait | E1 S0 ..
//!   greedy:   EN SN .. H S0' E1' S1' .. | wait | SN ..   (': the next step's first N layers; E1' is a late row, late_rows.zig)
//!   sampled:   EN SN .. R I S0' E1' S1' .. | wait | SN ..   (R: the whole row, I: rank 0's token)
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

// Only the fixture can model a host that lacks the plain-step callbacks.
const testing_host = if (@import("builtin").is_test) struct {
    var plain = true;
    var grouped = true;
} else void;

pub fn on() bool {
    return hooked and (!@import("builtin").is_test or testing_host.plain);
}

pub fn together() bool {
    return groups and on() and (!@import("builtin").is_test or testing_host.grouped);
}

/// What this library goes without, as the server it is built for does not have it, for one line of the log. Empty: nothing.
pub const without: []const u8 = blk: {
    const abi = kit.abi.plugin;
    var s: []const u8 = "";
    if (!hooked) s = s ++ ", plain_rounds (no plain step begins early)" else if (!groups) s = s ++ ", plain_group (plain steps of several requests do not begin early)";
    if (!@hasField(abi.ModelTable, "forward_company")) s = s ++ ", forward_company (nobody writes while a prompt is read)";
    if (!@hasField(abi.AuxHooks, "begin_prompt_at")) s = s ++ ", begin_prompt_at (a prompt is kept up to its last token only)";
    if (!@hasDecl(kit, "shared_rows")) s = s ++ ", shared_rows (every kept prompt has a copy of its rows)" else if (!@hasField(abi.AuxHooks, "held_bytes")) s = s ++ ", held_bytes (rows that kept prompts share are billed to each)";
    if (!inside.known) s = s ++ ", fence_inside (MLX waits for the link between two launches)";
    break :blk if (s.len > 0) s[2..] else s;
};

pub fn set(to: bool) void {
    testing_host.plain = to;
}

pub fn setTogether(to: bool) void {
    testing_host.grouped = to;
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

    /// The request's lines at its end.
    pub fn end(t: *const Tally, slot: u32) void {
        const s = t.step;
        const g = t.group;
        if (g.ran > 0) kit.log.info("[start] slot={d} beside others: steps={d} begun={d} taken={d} thrown={d} again={d}\n", .{ slot, g.ran, g.begun, g.taken, g.begun - g.taken, t.again });
        if (s.ran == 0) return;
        kit.log.debug("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} layers={d} again={d}\n", .{ slot, s.ran, s.begun, s.taken, s.begun - s.taken, t.layers, t.again });
        t.crossed.end(s.ran);
    }
};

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

test "dsv41_tp start: the load names each hook that its server lacks, and nothing where all are there" {
    const t = std.testing;
    try t.expectEqual(hooked and groups and inside.known, std.mem.indexOf(u8, without, "plain_") == null and std.mem.indexOf(u8, without, "fence_inside") == null);
    if (@hasField(kit.abi.plugin.ModelTable, "forward_company") and hooked and groups and inside.known) try t.expectEqual(0, without.len);
}
