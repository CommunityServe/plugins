//! Sorted tiles of one-copy 4-bit blocks. Unlike the long-prompt reader in
//! expert_blocks, multiply codes directly and keep the plan's rounding.
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const experts = @import("experts.zig");
const Array = l.Array;

var kernel: l.Kernel = .{
    .name = "hy41tp_expert_short",
    .inputs = &.{ "x", "w", "s", "b", "tiles", "tile_count", "lim", "rmap" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/expert_short.metal"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

pub fn serves(w: *const experts.Weights, d: anytype, apart: bool) bool {
    return d.r >= 129 and d.r <= experts.round_plan_rows and !apart and w.blocks_only and w.blocks == null and w.bits == 4 and
        d.experts <= 512 and @rem(d.experts, 128) == 0 and experts.planFits(d.r, d.experts) and
        @import("expert_blocks.zig").tile_inputs == 64 and @rem(d.k, 64) == 0 and @rem(d.n, 64) == 0 and
        experts.partsOf(d.k) <= 4 and experts.partsOf(d.n) <= 4;
}

/// Each product scans the sorted ids on the device. Only the first gathers x by
/// the row map. Down consumes, and produces, a row per sorted slot.
pub fn product(g: *l.Graph, x: Array, bank: l.Packed, ids: Array, row: ?Array, n: c_int, lim: Array) !Array {
    const shape = kit.mlx_ops.shape;
    const k = shape(x)[1];
    const m = shape(ids)[0];
    const tiles = try kit.blocks.moe.gather_qmm_nax.scanTiles(ids, m, shape(bank.w)[0], 16, g.s);
    defer tiles.deinit();
    const parts = experts.partsOf(k);
    const threads = parts * 32;
    const args = [_]Array{ x, bank.w, bank.scales, bank.biases, tiles.tiles, tiles.count, lim, row orelse ids };
    return (try l.launch(g, &kernel, &args, .{
        .grid = .{ tiles.max_tiles * @divExact(n, 32) * threads, 1, 1 },
        .group = threads,
    }, &.{ .{ "K", k }, .{ "N", n }, .{ "PARTS", parts }, .{ "GATED", @intFromBool(row != null) } }, 1, .{.{ &.{ m, n }, .bfloat16 }}))[0];
}

test {
    _ = @import("short_test.zig");
}
