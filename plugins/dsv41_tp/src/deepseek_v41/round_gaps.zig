//! Where the host's time in a draft round goes: one log line a round and rank with the diag token `round-gaps` of
//! `MLX_SERVE_DIAG`. Clock reads only, on the thread that builds the round; nothing here waits for the GPU.

const std = @import("std");
const trial = @import("trial.zig");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

/// The ends of a round's parts, in the order they pass. A round without one gives it no time.
pub const Mark = enum {
    /// The drafts the host copied and those submitted early are placed. From here on it waits for the drafter.
    placed,
    /// The drafter's picks are read.
    picks,
    /// Every slot's drafts are cut to the rows the round takes.
    chosen,
    /// The Engram rows of every token are hashed.
    hashed,
    /// The thread that reads them has started.
    reading,
    /// Layer 0's first projections are with the GPU: it has work again.
    first,
    /// Layer 0's experts are with the GPU.
    experts,
    /// This rank's rows of the first table are read.
    packet,
    /// Both ranks' rows are here.
    table,
    /// The trunk and its head are with the GPU.
    built,
    /// The trunk's picks are read.
    trunk,
    /// Every slot is settled on its accepted drafts.
    settled,
    /// The next round's drafter is with the GPU.
    drafted,
};
const marks = std.enums.values(Mark).len;

pub const Old = enum { mask, filter, greedy, copy, cap, missed };

/// What a round carried.
pub const Load = struct {
    slots: usize = 0,
    rows: usize = 0,
    /// Slots the host copied for.
    copied: usize = 0,
    /// Slots drafted early whose drafts the round took.
    reused: usize = 0,
    /// The next drafts began on the GPU behind this trunk.
    early: usize = 0,
    /// Slots drafted inside the round.
    late: usize = 0,
    tokens: usize = 0,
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

var state: enum { unread, off, on } = .unread;
/// Nanoseconds; 0: not passed.
var at: [marks]i64 = @splat(0);
var entered: i64 = 0;
var left: i64 = 0;
var pool_left: usize = 0;
var pool_entered: usize = 0;
/// When the reader thread was done with the first and the second table.
var tables_read: [2]std.atomic.Value(i64) = @splat(.init(0));
/// Of the second table's rows, how many in a hundred the page cache did not hold before; -1: not known.
var second_cold: std.atomic.Value(i32) = .init(-1);
pub var load: Load = .{};

fn listed(tokens: []const u8) bool {
    var it = std.mem.splitScalar(u8, tokens, ',');
    while (it.next()) |t| if (std.mem.eql(u8, t, "round-gaps")) return true;
    return false;
}

pub fn on() bool {
    if (state == .unread) state = if (std.c.getenv("MLX_SERVE_DIAG")) |v| (if (listed(std.mem.span(v))) .on else .off) else .off;
    return state == .on;
}

pub fn enableForTest(enable: bool) void {
    std.debug.assert(@import("builtin").is_test);
    state = if (enable) .on else .unread;
}

pub fn now() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

/// Bytes MLX keeps for reuse: a host that cleared them between two rounds shows here.
fn pool() usize {
    var n: usize = 0;
    _ = mlx.mlx_get_cache_memory(&n);
    return n;
}

pub fn begin() void {
    if (!on()) return;
    entered = now();
    pool_entered = pool();
    at = @splat(0);
    for (&tables_read) |*t| t.store(0, .monotonic);
    second_cold.store(-1, .monotonic);
    load = .{};
}

/// The first pass of a round counts: later layers read tables too.
pub fn mark(m: Mark) void {
    if (state == .on and at[@backingInt(m)] == 0) at[@backingInt(m)] = now();
}

/// For the reader thread: whether its extra looks are wanted.
pub fn counting() bool {
    return state == .on;
}

/// On the reader thread, behind the rows of table `k`, of which `cold` in a hundred were not in the page cache.
pub fn tableRead(k: usize, cold: ?u32) void {
    if (state != .on) return;
    if (cold) |share| second_cold.store(@intCast(share), .monotonic);
    tables_read[k].store(now(), .monotonic);
}

fn between(from: i64, to: i64) f64 {
    return if (from == 0 or to == 0) 0 else @as(f64, @floatFromInt(to - from)) / std.time.ns_per_ms;
}

/// Milliseconds of each part: from the last mark that passed to its own.
fn parts(start: i64, ends: *const [marks]i64) [marks]f64 {
    var out: [marks]f64 = @splat(0);
    var last = start;
    for (ends, &out) |t, *ms| if (t != 0) {
        ms.* = @as(f64, @floatFromInt(t - last)) / std.time.ns_per_ms;
        last = t;
    };
    return out;
}

/// `host`: from the end of the round before to this one, the server's own work (and on rank 1 the wait for its message).
/// `read`: the first table's rows, from the start of the reading; `read2`: the second's behind them, `cold2` in a hundred
/// not in the page cache. They run beside the parts.
pub fn end(rank: u32, hosted: bool) void {
    std.debug.assert(counting());
    var buf: [1536]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    writeRound(&w, rank, hosted) catch return;
    kit.log.info("[round-gaps] {s}\n", .{w.buffered()});
    pool_left = pool();
    left = now();
}

fn writeRound(w: *std.Io.Writer, rank: u32, hosted: bool) !void {
    try w.print("rank={d} slots={d} rows={d} copied={d} early={d} reused={d} late={d} pool_mb={d}>{d} host={d:.2}", .{
        rank, load.slots, load.rows, load.copied, load.early, load.reused, load.late, pool_left >> 20, pool_entered >> 20, between(left, entered),
    });
    if (hosted) {
        // A prompt can reverse the order of the writer marks and share the reader timestamps.
        try w.writeAll(" hosted=1");
    } else {
        for (parts(entered, &at), 0..) |ms, k| try w.print(" {t}={d:.2}", .{ @as(Mark, @fromBackingInt(@intCast(k))), ms });
        const done = [2]i64{ tables_read[0].load(.monotonic), tables_read[1].load(.monotonic) };
        try w.print(" read={d:.2} read2={d:.2} cold2={d}", .{ between(at[@backingInt(Mark.reading)], done[0]), between(done[0], done[1]), second_cold.load(.monotonic) });
    }
    if (trial.listens()) {
        try w.print(" mask=0x{x} block={d} read_rows={d} pass={d:.2} took=0x{x}", .{
            trial.mask(), trial.block(), if (hosted) trial.observed.rows else 0, between(entered, at[@backingInt(Mark.drafted)]), trial.observed.took,
        });
    }
    const why = load.why;
    try w.print(" tokens={d} drawn_offered={d} drawn_kept={d} drawn_refused={d} old_slots={d} drawn_missed={d}" ++
        " old_why=mask:{d}/filter:{d}/greedy:{d}/copy:{d}/cap:{d}/missed:{d}", .{
        load.tokens, load.offered, load.kept, load.refused, load.old, why.get(.missed), why.get(.mask), why.get(.filter), why.get(.greedy), why.get(.copy), why.get(.cap), why.get(.missed),
    });
}

test "round gaps: a part that did not pass takes no time, and the parts add up to the round" {
    var ends: [marks]i64 = @splat(0);
    ends[@backingInt(Mark.placed)] = 3_000_000;
    ends[@backingInt(Mark.first)] = 5_500_000;
    ends[@backingInt(Mark.drafted)] = 9_000_000;
    const got = parts(1_000_000, &ends);
    try std.testing.expectEqual(2.0, got[@backingInt(Mark.placed)]);
    try std.testing.expectEqual(0.0, got[@backingInt(Mark.picks)]);
    try std.testing.expectEqual(2.5, got[@backingInt(Mark.first)]);
    var sum: f64 = 0;
    for (got) |ms| sum += ms;
    try std.testing.expectEqual(8.0, sum);
}

test "round gaps: only its own token turns the line on" {
    try std.testing.expect(listed("step-trace,round-gaps"));
    for ([_][]const u8{ "", "round-gaps=0", "round", "step-trace" }) |s| try std.testing.expect(!listed(s));
}

test "round gaps: a hosted round reports its counts without phase or reader times" {
    const saved = load;
    defer load = saved;
    load = .{ .slots = 28, .rows = 91, .tokens = 69, .offered = 63, .kept = 41, .reused = 27 };
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeRound(&w, 0, true);
    for ([_][]const u8{ "hosted=1", "slots=28", "rows=91", "tokens=69", "drawn_offered=63", "drawn_kept=41", "reused=27" }) |field|
        try std.testing.expect(std.mem.indexOf(u8, w.buffered(), field) != null);
    const phases = [_][]const u8{ " first=", " experts=", " packet=", " read=", " read2=", " cold2=" };
    for (phases) |field| try std.testing.expect(std.mem.indexOf(u8, w.buffered(), field) == null);
    w = .fixed(&buf);
    try writeRound(&w, 0, false);
    for (phases) |field| try std.testing.expect(std.mem.indexOf(u8, w.buffered(), field) != null);
}
