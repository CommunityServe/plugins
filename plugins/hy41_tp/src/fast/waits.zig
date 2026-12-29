//! The launches of one row that wait for the ranks' sum themselves, in place of MLX's launch in front of them. The texts are those of the launches
//! they take the place of, behind `kernels/sum_wait.metal` and with `landed` for `y`. Same words. Like the products that ring (`Packed.ringing`) they
//! need a server whose MLX has the patch `mlx-metal-fence-inside` and which starts with `MLX_METAL_FAST_SYNCH=1`.
//!
//! MLX starts a launch that waits when all launches before it are over. So of three readers of one sum the second would wait for the first, not run beside
//! it: where a layer begins with three (`five.zig`) they are one launch.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");

pub const header = if (l.rings) kit.blocks.fence_inside.HEADER else "";
pub const prologue = @embedFile("kernels/sum_wait.metal");

/// The arrays that crossed so since the process began, those waited for and those rung for. Null: this server's MLX has no such kernels.
pub fn counts() ?[2]u64 {
    return if (comptime l.rings) kit.blocks.fence_inside.counts() else null;
}

/// For tests: whether the trunk leaves the sums of one row to their readers, whatever MLX has.
pub var forced: ?bool = null;
/// For tests: the sums left to their readers, and of these the ones handed over before their reader was built, for which MLX waits after all.
pub var used: struct { sums: u64 = 0, handed: u64 = 0 } = .{};

pub fn on() bool {
    return forced orelse (counts() != null);
}

/// What crossed inside the launches during one request, and the longest wait of any launch since the last such line.
pub const Count = struct {
    /// Plain steps of a reply that are enough to tell.
    const enough = 32;
    var warned = false;
    from: ?[2]u64 = null,
    owed: u64 = 0,

    /// Before the request's first plain step. `owed`: the sums of one such step.
    pub fn begin(c: *Count, owed: usize) void {
        c.from = counts();
        c.owed = owed;
    }

    /// At its end. Another request's steps in between are in the numbers too.
    pub fn end(c: *const Count, steps: u32) void {
        if (comptime !l.rings) return;
        const was = c.from orelse return;
        if (steps < enough) return;
        const now = counts() orelse return;
        const waited, const rung = .{ now[0] - was[0], now[1] - was[1] };
        const owed = c.owed * steps;
        if (kit.blocks.fence_inside.longest()) |w|
            kit.log.info("hy41_tp: inside the launches: of {d} sums in {d} steps {d} rung for, {d} waited for; {f}\n", .{ owed, steps, rung, waited, w })
        else
            kit.log.info("hy41_tp: inside the launches: of {d} sums in {d} steps {d} rung for, {d} waited for\n", .{ owed, steps, rung, waited });
        if (warned) return;
        const what = missing(rung, waited, owed) orelse return;
        warned = true;
        std.log.warn("hy41_tp: launches {s} the link themselves for under half of the sums, though this server's MLX can: without MLX_METAL_FAST_SYNCH=1 they do for none", .{what});
    }

    fn missing(rung: u64, waited: u64, owed: u64) ?[]const u8 {
        const few_rung, const few_waited = .{ 2 * rung < owed, 2 * waited < owed };
        if (!few_rung and !few_waited) return null;
        return if (few_rung and few_waited) "rang and waited for" else if (few_rung) "rang for" else "waited for";
    }
};

test "hy41_tp one row, inside: a reply in which launches rang or waited themselves for under half of the sums is told by name" {
    const t = std.testing;
    try t.expectEqual(null, Count.missing(82, 41, 82));
    try t.expectEqualStrings("rang for", Count.missing(40, 82, 82).?);
    try t.expectEqualStrings("waited for", Count.missing(82, 40, 82).?);
    try t.expectEqualStrings("rang and waited for", Count.missing(0, 0, 82).?);
}

/// `text`, which reads `y` as each `reads[k][0]`, so many times, with `reads[k][1]` for it, and the wait in front of `at`.
pub fn waiting(comptime text: []const u8, comptime at: []const u8, comptime reads: []const struct { []const u8, []const u8, usize }) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var out: []const u8 = text;
        for (reads) |r| out = replaced(out, r[0], r[1], r[2]);
        return l.edited(out, at, prologue ++ at);
    }
}

/// `text` with `to` in place of each `from`, of which it holds `n`.
pub fn replaced(comptime text: []const u8, comptime from: []const u8, comptime to: []const u8, comptime n: usize) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var out: []const u8 = "";
        var rest: []const u8 = text;
        var found: usize = 0;
        while (std.mem.indexOf(u8, rest, from)) |i| : (found += 1) {
            out = out ++ rest[0..i] ++ to;
            rest = rest[i + from.len ..];
        }
        if (found != n) @compileError("the kernel's text holds \"" ++ from ++ "\" another number of times");
        const whole = (out ++ rest).* ++ [_:0]u8{};
        return &whole;
    }
}
