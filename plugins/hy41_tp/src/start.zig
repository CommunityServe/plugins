//! One request's plain step waits for the GPU once, and the first `layers` layers of the next one run behind it, from the pick on the GPU: while its
//! queue runs empty the next hand-over begins about 0.2 ms late.
//!
//! The two ranks use the same build and submit the same link calls. `E`: the tables' rows (gather), `S`: a layer's two
//! sums, `H`: the pick (gather).
//!   off:                   E S0 S1 .. H | wait | E S0 S1 .. H
//!   with N layers begun:   SN .. H E' S0' .. S(N-1)' | wait | SN .. H E' S0' .. S(N-1)'     (': of the next step)
//!   the same, sampled:     SN .. R I E' S0' .. S(N-1)' | wait | the same     (R: the whole row, I: rank 0's token)
//! What is begun is asked for by what both ranks hold alike and always runs to its end, so a stop, a cancellation or a second request
//! leaves no call half met.
//! The numbers stay too: the same arrays are computed by the same launches.

const std = @import("std");
const kit = @import("mlx_serve");
const streams = @import("streams.zig");
const waits = @import("fast/waits.zig");

const mlx = kit.mlx;
const A = mlx.mlx_array;

/// Whether the server this library is built for asks the drafter for plain steps (`plain_rounds`). Without that they come as forwards, which
/// begin nothing: these servers cannot start the next step early.
pub const hooked = @hasField(kit.abi.plugin.NativeDrafter, "plain_rounds");

/// Whether that server also hands its sampler to a step (`Forward.sampler`).
pub const samples = hooked and @hasField(kit.abi.plugin.NativeDrafter, "plain_sampled");

/// What this library goes without, as the server it is built for does not have it, for one line of the log. Empty: nothing.
pub const without: []const u8 = blk: {
    var s: []const u8 = "";
    if (!hooked) s = s ++ ", plain_rounds (no plain step begins early)" else if (!samples) s = s ++ ", plain_sampled (only greedy plain steps begin early)";
    if (!@hasField(kit.abi.plugin.PassHooks, "keeps_pool")) s = s ++ ", keeps_pool (each pass of a prompt makes its buffers anew)";
    if (!@hasDecl(kit.blocks, "fence_inside")) s = s ++ ", fence_inside (MLX waits for the link between two launches)";
    break :blk if (s.len > 0) s[2..] else s;
};

/// Whether no step follows from this request's pick.
pub fn endsHere(f: *const Forward) bool {
    return if (comptime @hasDecl(Forward, "endsHere")) f.endsHere() else false;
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

/// The most layers of a plain step that begin ahead of it.
pub const most_layers = 4;
/// How many do. Tests compare with fewer. It joins link calls: both ranks must have the same.
pub var layers: u32 = most_layers;

/// The most requests whose plain round begins the next one (`Rounds.goesOnPlain`): one row each, so as many as the forms of few rows serve.
pub const most_users = 8;

/// One request's row of a step that was begun.
pub const Seat = struct {
    slot: u32,
    /// Tokens before its row, and the row's token once the host knows it.
    at: u32,
    id: u32 = 0,
    /// The token before its row, and the two before it where the host knows both.
    before: u32,
    past: ?[2]u32,
};

/// A plain step's first layers, submitted before the host knew its token: what the layers behind read of them.
///
/// Their caches grow, and MLX copies a cache whole if an append meets a read in flight. The host cuts the rows these wrote off again, as it
/// cuts refused drafts, and the step that takes this writes them once more when the reads are long over, with a hand-over in
/// its middle. Behind its last layer the next step's appends would come while the GPU still has the launch that orders the writes, which holds the
/// caches: MLX then copies them.
pub const Begun = struct {
    /// Of each request, in the order of its rows.
    seats: [most_users]Seat = undefined,
    users: usize = 0,
    /// Layers 0 to `layers` - 1 are here.
    layers: u32 = 1,
    /// The streams behind the last of them; `norm` is the weights'.
    x: streams.Streams = .{ .h = .{}, .gates = .{}, .y = .{}, .norm = .{} },
    found: A = .{},
    /// `indexer.openRows`, the slice this owner's.
    open: []A = &.{},
    /// `drafter.Side.picks` of these layers, the slice this owner's.
    picks: []?A = &.{},
    /// Each layer's index row, if it has one.
    index: [most_layers]A = @splat(.{}),
    /// What each layer's cache takes of the row.
    row: [most_layers][2]A = @splat(@splat(.{})),

    pub fn who(b: *const Begun) []const Seat {
        return b.seats[0..b.users];
    }

    /// Whether the plain step of these lanes, each `slot`, `at` and its token first in `ids`, is the one that was begun.
    pub fn fits(b: *const Begun, lanes: anytype) bool {
        if (b.users != lanes.len) return false;
        for (b.who(), lanes) |*s, *l| if (l.n != 0 or s.slot != l.slot or s.at != l.at or s.id != l.ids[0]) return false;
        return true;
    }

    pub fn holds(b: *const Begun, slot: u32) bool {
        for (b.who()) |*s| if (s.slot == slot) return true;
        return false;
    }

    pub fn deinit(b: *Begun, a: std.mem.Allocator) void {
        for ([_]A{ b.x.h, b.x.gates, b.x.y, b.found }) |x| free(x);
        for (b.index, b.row) |i, row| for ([_]A{ i, row[0], row[1] }) |x| free(x);
        for (b.open) |x| free(x);
        for (b.picks) |p| if (p) |x| free(x);
        a.free(b.open);
        a.free(b.picks);
    }

    fn free(x: A) void {
        if (x.ctx != null) _ = mlx.mlx_array_free(x);
    }
};

/// What became of one request's plain steps. One that was begun and not taken was thrown away.
pub const Tally = struct {
    steps: u32 = 0,
    begun: u32 = 0,
    taken: u32 = 0,
    /// Layers of the last one begun.
    layers: u32 = 0,
    crossed: waits.Count = .{},

    /// The request's line at its end.
    pub fn end(t: *const Tally, slot: u32) void {
        if (t.steps > 0) kit.log.debug("[start] slot={d} steps={d} begun={d} taken={d} thrown={d} layers={d}\n", .{ slot, t.steps, t.begun, t.taken, t.begun - t.taken, t.layers });
        t.crossed.end(t.steps);
    }
};

test "hy41_tp start: a server that never asks for plain steps is told once, one that asked and the other rank never" {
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

test "hy41_tp start: only a step of one request and one row counts, not a prompt whole or its last row" {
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
