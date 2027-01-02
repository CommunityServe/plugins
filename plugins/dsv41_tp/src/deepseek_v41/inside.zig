//! The launches of a lone row at both ends of the ranks' sums: those that make a part tell the CPU themselves that it is there, those that read
//! the sum wait for it themselves. Without that MLX puts a launch of its own behind the one and before the other. Same words.
//!
//! It needs a server whose MLX has the patch `mlx-metal-fence-inside` and which starts with `MLX_METAL_FAST_SYNCH=1`; elsewhere MLX's launches run
//! as before, so the ranks need not be alike. Only a kernel's own array crosses so: a view, or a `Depends` between a launch and the link, gives
//! MLX's way back.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const buildKernel = @import("deepseek_v41.zig").buildKernel;

/// Whether the kit this library is built with has such kernels.
pub const known = @hasDecl(kit.blocks, "fence_inside");
const fence = if (known) kit.blocks.fence_inside else struct {
    pub const Fences = struct { rings: []const []const u8 = &.{}, waits: []const []const u8 = &.{} };
};

/// What goes before the header of a kernel that rings or waits itself.
pub const HEADER = if (known) fence.HEADER else "";

/// For tests: MLX's launches for one end or the other.
pub var rings_off = false;
pub var waits_off = false;

/// The arrays that crossed so since the process began, those waited for and those rung for. Null: this MLX has no such kernels.
pub fn counts() ?[2]u64 {
    return if (comptime known) fence.counts() else null;
}

pub fn rings() bool {
    return !rings_off and counts() != null;
}

pub fn waits() bool {
    return !waits_off and counts() != null;
}

/// `buildKernel` of a text that rings or waits itself: refused where the text does not serve the fences `f` says. Empty without such a kit.
pub fn build(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, comptime src: [:0]const u8, comptime header: [:0]const u8, f: fence.Fences) !mlx.mlx_fast_metal_kernel {
    if (comptime !known) return .{ .ctx = null };
    try fence.check(src, f);
    return buildKernel(name, ins, outs, src, HEADER ++ header);
}

/// What crossed so during one request, and the longest wait of any launch since the last such line.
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
        if (comptime !known) return;
        const was = c.from orelse return;
        if (steps < enough) return;
        const now = counts() orelse return;
        const waited, const rung = .{ now[0] - was[0], now[1] - was[1] };
        const owed = c.owed * steps;
        if (fence.longest()) |l|
            kit.log.info("dsv41_tp: inside the launches: of {d} sums in {d} steps {d} rung for, {d} waited for; {f}\n", .{ owed, steps, rung, waited, l })
        else
            kit.log.info("dsv41_tp: inside the launches: of {d} sums in {d} steps {d} rung for, {d} waited for\n", .{ owed, steps, rung, waited });
        if (warned) return;
        const what = missing(rung, waited, owed) orelse return;
        warned = true;
        std.log.warn("dsv41_tp: launches {s} the link themselves for under half of the sums, though this server's MLX can: without MLX_METAL_FAST_SYNCH=1 they do for none", .{what});
    }

    fn missing(rung: u64, waited: u64, owed: u64) ?[]const u8 {
        const few_rung, const few_waited = .{ 2 * rung < owed, 2 * waited < owed };
        if (!few_rung and !few_waited) return null;
        return if (few_rung and few_waited) "rang and waited for" else if (few_rung) "rang for" else "waited for";
    }
};

test "dsv41_tp lone row, inside: a reply in which launches rang or waited themselves for under half of the sums is told by name" {
    const t = std.testing;
    try t.expectEqual(null, Count.missing(80, 40, 80));
    try t.expectEqualStrings("rang for", Count.missing(39, 80, 80).?);
    try t.expectEqualStrings("waited for", Count.missing(80, 39, 80).?);
    try t.expectEqualStrings("rang and waited for", Count.missing(0, 0, 80).?);
}
