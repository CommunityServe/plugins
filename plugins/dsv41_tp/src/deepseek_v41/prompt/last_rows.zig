//! A prompt's last rows in the pass of the rows before them. The server keeps a prompt's state some tokens before its end, and those tokens ran as a
//! pass of their own through every layer, which reads nearly every expert again and crosses every sum again for four rows. Here they ride in the last
//! chunk, and the state to keep is cut out behind it (`Cut`): the windows have a ring's slack behind their rows, the pooled rows and keys only grow,
//! and the open groups are held as the chunk passes them. Each row sees the rows it sees in a pass of its own. Which launches it takes, and so how
//! its sums round, follows from the chunk's rows.

const std = @import("std");
const trial = @import("../trial.zig");
const kit = @import("mlx_serve");
const log = kit.log;
const mlx = kit.mlx;
const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };

const Reference = if (@import("builtin").is_test) struct {
    var own_pass = false;
} else void;

/// For tests: the prompts that went this way, and the rows that rode.
pub var ran: [2]u32 = .{ 0, 0 };
/// For tests: a fault, the decoder's replay without the rows on top.
pub var short_replay = false;

/// For tests.
pub fn set(to: bool) void {
    Reference.own_pass = !to;
    ran = .{ 0, 0 };
}

pub fn on() bool {
    return !@import("builtin").is_test or !Reference.own_pass;
}

pub fn note(rows: usize) void {
    if (trial.listens()) trial.observed.rode = rows;
    if (ran[0] == 0) log.info("[dsv41-last-rows] a prompt's last {d} rows ride in the pass before them\n", .{rows});
    ran[0] +|= 1;
    ran[1] +|= @intCast(rows);
}

/// Where a prompt's last chunk leaves the state to keep: its rows behind `at` ride.
pub const Cut = struct {
    at: usize,
    pools: []Pool,

    /// A layer's pool at `at`: its closed groups, and the kv and gate row of the open one.
    pub const Pool = struct { closed: usize, kv: A = none, gate: A = none };

    pub fn init(gpa: std.mem.Allocator, ratios: []const u8, at: usize) !Cut {
        const pools = try gpa.alloc(Pool, ratios.len);
        for (pools, ratios) |*p, r| p.* = .{ .closed = if (r == 0) 0 else at / r };
        return .{ .at = at, .pools = pools };
    }

    pub fn deinit(c: *Cut, gpa: std.mem.Allocator) void {
        for (c.pools) |*p| for ([_]*A{ &p.kv, &p.gate }) |x| dsv41.hold(x, none);
        gpa.free(c.pools);
    }

    /// Layer `li` pools the rows `proj` at `p0`, kv beside gate. In pairs the group open at `at` is the row before it alone.
    pub fn mark(c: *const Cut, sc: *dsv41.Scope, li: usize, ratio: usize, proj: A, p0: usize) !void {
        const rows: usize = @intCast(mlx.getShape(proj)[0]);
        if (ratio != 2 or c.at % 2 == 0 or c.at <= p0 or c.at > p0 + rows) return;
        const width = @divExact(@as(usize, @intCast(mlx.getShape(proj)[1])), 2);
        const row = try sc.slice(proj, 0, c.at - 1 - p0, c.at - p0);
        dsv41.hold(&c.pools[li].kv, try sc.slice(row, 1, 0, width));
        dsv41.hold(&c.pools[li].gate, try sc.slice(row, 1, width, 2 * width));
    }
};

test "dsv41_tp last rows: a pool's open row is held whichever launch passes it, a closed group leaves none" {
    const t = std.testing;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = dsv41.Scope.init(t.allocator, s);
    defer sc.deinit();
    // Row k is k in kv and 100 + k in gate.
    const kv = try sc.astype(try sc.reshape(try sc.arange(0, 12), &.{ 12, 1 }), .float32);
    const proj = try sc.concat(&.{ try sc.broadcast(kv, &.{ 12, 3 }), try sc.broadcast(try sc.add(kv, try sc.f(100)), &.{ 12, 3 }) }, 1);
    const first = 7;
    for (first + 1..first + 12) |at| for ([_]usize{ 1, 4, 5, 12 }) |span| {
        var c = try Cut.init(t.allocator, &.{ 0, 1, 2 }, at);
        defer c.deinit(t.allocator);
        try t.expectEqual(0, c.pools[0].closed);
        try t.expectEqual(at, c.pools[1].closed);
        try t.expectEqual(at / 2, c.pools[2].closed);
        var lo: usize = 0;
        while (lo < 12) : (lo += span) {
            const part = try sc.slice(proj, 0, lo, @min(12, lo + span));
            for (0..3) |li| try c.mark(&sc, li, li, part, first + lo);
        }
        try t.expect(c.pools[1].kv.ctx == null);
        const open = c.pools[2];
        try t.expectEqual(at % 2 == 1, open.kv.ctx != null);
        if (open.kv.ctx == null) continue;
        for ([_]A{ open.kv, open.gate }, [_]usize{ 0, 100 }) |x, plus| {
            const own = try sc.add(x, try sc.f(0));
            try dsv41.evalAll(&.{own});
            try t.expectEqualSlices(f32, &@as([3]f32, @splat(@floatFromInt(at - 1 - first + plus))), mlx.mlx_array_data_float32(own).?[0..3]);
        }
    };
}
