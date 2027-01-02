//! The last prompt chunk and a writers' round share only expert launches.
//! Each keeps its own attention, index, state and reductions. Changing the rows of an expert launch can change rounding.
//! Both ranks must agree before the host can call back into the plugin.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const log = kit.log;
const mlx = kit.mlx;
const A = mlx.mlx_array;

pub const available = @hasField(abi.ModelTable, "forward_company");

/// Tests of the trunk can still run against a kit without the hook.
pub const Company = if (@hasDecl(abi, "Company")) abi.Company else extern struct {
    ctx: ?*anyopaque = null,
    decoding: u32 = 0,
    round: *const fn (ctx: ?*anyopaque) callconv(.c) abi.Verdict,
};

/// Shorter chunks use step launches, where no round can join.
/// Only tests lower these thresholds.
pub var least_writers: usize = 8;
pub var least_rows: usize = 17;

/// What the ranks compare for a setting that is neither 0 nor 1.
const unknown: u8 = 255;

var setting = true;
/// The rounds that rode in every layer, and their rows.
pub var ran: [2]u32 = .{ 0, 0 };

/// Reads the variable; the load calls it before the ranks compare.
pub fn read() u8 {
    const v = std.c.getenv("DSV41TP_RIDE_ROUNDS");
    return configure(if (v) |p| std.mem.span(p) else null);
}

fn configure(v: ?[]const u8) u8 {
    set(false);
    setting = if (v) |value| 1 == std.fmt.parseInt(u1, value, 10) catch return unknown else true;
    return @intFromBool(setting);
}

/// For tests.
pub fn set(to: bool) void {
    setting = to;
    ran = .{ 0, 0 };
}

pub fn on() bool {
    return setting;
}

/// Whether a prompt's last chunk of `rows` rows asks for a round of `writers` requests.
pub fn asks(writers: usize, rows: usize) bool {
    return writers >= least_writers and rows >= least_rows and on();
}

/// A round of `rows` rows that a prompt's chunk took through `rode` of `layers` layers.
pub fn note(rows: usize, rode: usize, layers: usize) void {
    if (rode < layers) return log.warn("[dsv41-ride-rounds] a prompt's pass took a round through {d} of {d} layers\n", .{ rode, layers });
    if (ran[0] == 0) log.info("[dsv41-ride-rounds] a round of {d} rows runs in a prompt's pass\n", .{rows});
    ran[0] +|= 1;
    ran[1] +|= @intCast(rows);
}

/// A round whose layers run inside a prompt's chunk.
pub const Rider = struct {
    ctx: *anyopaque,
    rows: usize,
    /// The layer it waits at; the model's layers once it is through.
    next: usize = 0,
    /// Builds layer `next` up to its experts: their input, routes and weights.
    front: *const fn (ctx: *anyopaque, li: usize) anyerror![3]A,
    /// This rank's expert part of the round's rows: the layer's end. `now`: it goes to the GPU at once, else with the next layer's front.
    back: *const fn (ctx: *anyopaque, li: usize, part: A, now: bool) anyerror!void,
};

/// A prompt's last chunk, which the next round's trunk runs inside itself, or whoever holds it afterwards.
pub const Chunk = struct {
    ctx: *anyopaque,
    run: *const fn (ctx: *anyopaque) anyerror!void,
    state: enum { waits, broken, done } = .waits,

    /// Broken until it is through: a round that fails inside takes the prompt with it.
    pub fn go(c: *Chunk) !void {
        std.debug.assert(c.state == .waits);
        c.state = .broken;
        try c.run(c.ctx);
        c.state = .done;
    }

    /// Behind the company's turn: the chunk runs alone where no round took it.
    pub fn finish(c: *Chunk) !void {
        switch (c.state) {
            .waits => try c.go(),
            .broken => return error.Dsv41RiddenChunk,
            .done => {},
        }
    }
};

test "dsv41_tp ride rounds: on unless set to zero, for many writers and a prompt of some rows" {
    const t = std.testing;
    defer set(true);
    try t.expectEqual(1, configure(null));
    try t.expect(asks(least_writers, least_rows));
    try t.expect(!asks(least_writers - 1, 3000));
    try t.expect(!asks(28, least_rows - 1));
    try t.expectEqual(0, configure("0"));
    try t.expect(!asks(28, 3000));
    try t.expectEqual(1, configure("1"));
    try t.expect(asks(28, 3000));
    for ([_][]const u8{ "", "2", "-1", "on", "300" }) |bad| {
        const refused = configure(bad);
        try t.expectEqual(unknown, refused);
        try t.expectEqual(3, @as(u2, @truncate(refused)));
        try t.expect(!asks(28, 3000));
    }
}

test "dsv41_tp ride rounds: at least eight writers and a chunk of at least 17 rows" {
    defer set(true);
    for ([_]bool{ true, false }) |allow| {
        set(allow);
        for ([_]usize{ 0, 7, 8, 28 }) |writers| {
            for ([_]usize{ 0, 1, 16, 17, 18, 192, 255, 256, 3000 }) |rows| {
                try std.testing.expectEqual(allow and writers >= 8 and rows >= 17, asks(writers, rows));
            }
        }
    }
}

test "dsv41_tp ride rounds: a prompt's chunk runs once, inside the round or behind it, and never again after a failure" {
    const t = std.testing;
    const Runs = struct {
        n: usize = 0,
        fails: bool = false,

        fn run(ctx: *anyopaque) anyerror!void {
            const r: *@This() = @ptrCast(@alignCast(ctx));
            r.n += 1;
            if (r.fails) return error.Planted;
        }
    };
    for ([_]bool{ false, true }) |inside| {
        var runs: Runs = .{};
        var chunk: Chunk = .{ .ctx = &runs, .run = &Runs.run };
        if (inside) try chunk.go();
        try chunk.finish();
        try t.expectEqual(1, runs.n);
    }
    var runs: Runs = .{ .fails = true };
    var chunk: Chunk = .{ .ctx = &runs, .run = &Runs.run };
    try t.expectError(error.Planted, chunk.go());
    try t.expectError(error.Dsv41RiddenChunk, chunk.finish());
    try t.expectEqual(1, runs.n);
}
