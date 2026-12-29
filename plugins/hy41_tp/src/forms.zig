//! What a pass does otherwise than the plainest way, each a form of its own. All are on, on every rank: some change the
//! order of the link's calls or a call's size, and the ranks must round alike. Tests leave some out.

const std = @import("std");
const kit = @import("mlx_serve");

pub const Form = enum(u4) {
    /// Passes of 2 to 8 rows, a draft round of one request or a step of as many: the router, the pick and the weights of all rows in one launch, from
    /// the router's BF16 numbers (`fast.experts.routeRows`).
    route = 2,
    /// The same passes: the GPU gets the first layer and every fourth behind it, not each.
    fourth = 4,
    /// Passes of 2 to 8 rows and the drafter's blocks: 8-bit products by a vector kernel that gives each row the words it has alone
    /// (`fast.Packed.many`). Another rounding than without it: there MLX has a kernel of its own for 2 to 5 rows, and from 6 on the matrix unit has another.
    many = 5,
    /// A lone block's drafts are picked one after the other in four launches and the confidence's few each (`fast.small.Chain`), not in some twenty.
    chain = 6,
    /// The experts of 5 rows of one request on the vector units, as those of 2 to 4, not in tiles. Another rounding than without it: the one 2 to 4 have.
    near = 7,
    /// Passes of 2 to 8 rows on a pair: the launch that reads a sum of all rows waits for the link itself (`fast.waits`), as one row's does.
    inside = 9,
    /// The same passes: the streams' launch makes the new streams a second time in place of reading them back (`hc_row_one.metal`), as one row's does.
    again = 10,
    /// A draft round's start and layer 0 go to the GPU behind its drafts, before the host reads them (`gap.zig`).
    start = 11,
    /// The next round's drafts go to the GPU behind the trunk's picks, before the host reads those (`gap.zig`).
    behind = 12,
};

pub const Mask = u16;

pub fn mask(comptime forms: []const Form) Mask {
    comptime var out: Mask = 0;
    inline for (forms) |f| out |= 1 << @intFromEnum(f);
    return out;
}

pub const every: Mask = mask(std.enums.values(Form));
/// Those that change a number's last places. The others keep every word.
pub const rounding: Mask = mask(&.{ .many, .near });

var active: Mask = every;

pub fn on(f: Form) bool {
    return active >> @intFromEnum(f) & 1 != 0;
}

/// For tests: these alone.
pub fn set(to: Mask) void {
    active = to;
}

pub fn own() Mask {
    return active;
}

pub const most_rows = 8;

pub fn few(rows: usize) bool {
    return rows > 1 and rows <= most_rows;
}

/// Whether a pass of `rows` takes `f`, one of the forms for a few rows. One row alone has them in its own launches; more rows never do.
pub fn takes(f: Form, rows: usize) bool {
    return few(rows) and on(f);
}

/// What passes of 2 to 8 rows launched. Totals of the process, whose GPU calls come from one thread; a test with two ranks looks at each alone.
pub const Count = struct {
    /// By the rows that go behind layer 0.
    passes: u64 = 0,
    rows: u64 = 0,
    /// Layers of a few rows. One that goes on with its last row alone is not in it.
    layers: u64 = 0,
    /// `route`'s launches.
    routed: u64 = 0,
    /// `many`'s products.
    many: u64 = 0,
    /// Hand-overs inside the passes.
    handed: u64 = 0,
    /// Streams' launches that waited for the link, and those that made the streams twice.
    waited: u64 = 0,
    twice: u64 = 0,
    /// Layers' experts for 5 rows of one request by `near`.
    nears: u64 = 0,
    /// Drafts of blocks alone, and those picked by `chain`.
    drafts: u64 = 0,
    chained: u64 = 0,

    pub fn since(n: Count, was: Count) Count {
        var out: Count = undefined;
        inline for (@typeInfo(Count).@"struct".field_names) |f| @field(out, f) = @field(n, f) - @field(was, f);
        return out;
    }
};
pub var count: Count = .{};

/// A pass goes on with `rows`.
pub fn pass(rows: usize) void {
    if (!few(rows)) return;
    count.passes += 1;
    count.rows += rows;
}

/// Adds to `count`, of a pass of `rows` alone.
pub fn ran(comptime what: std.meta.FieldEnum(Count), rows: usize) void {
    if (few(rows)) @field(count, @tagName(what)) += 1;
}

/// A line at a request's end: what ran since the line before. Requests beside each other share theirs.
pub fn tell(slot: u32) void {
    const S = struct {
        var was: Count = .{};
    };
    const n = count.since(S.was);
    S.was = count;
    if (n.passes > 0) kit.log.debug("[rows] slot={d} passes {d} rows {d} layers {d} routed {d} many {d} handed {d} waited {d} twice {d} nears {d} drafts {d} chained {d}\n", .{ slot, n.passes, n.rows, n.layers, n.routed, n.many, n.handed, n.waited, n.twice, n.nears, n.drafts, n.chained });
}

test "hy41_tp forms: only 2 to 8 rows ask" {
    defer set(every);
    set(mask(&.{.route}));
    for ([_]struct { usize, bool }{ .{ 0, false }, .{ 1, false }, .{ 2, true }, .{ 8, true }, .{ 9, false } }) |x| {
        try std.testing.expectEqual(x[1], takes(.route, x[0]));
        try std.testing.expect(!takes(.fourth, x[0]));
    }
}
