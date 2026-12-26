//! Reads the matrices a rank multiplies by next while the ranks' sum is on the link, so that they are in the GPU's cache when it is there.
//! The kernel is that of mlx-serve's GLM-5.3 (see NOTICE), over three matrices.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

var kernel: l.Kernel = .{
    .name = "hy41_ahead",
    .inputs = &.{ "first", "second", "third", "producer" },
    .outputs = &.{"sums"},
    .body = @embedFile("kernels/ahead.metal"),
};

/// Where each matrix ends, in the launch's groups of 64 KiB. A rest of less is left out.
fn groups(next: *const [3]l.Array) [3]c_int {
    var ends: [3]c_int = undefined;
    var n: usize = 0;
    for (next, &ends) |x, *end| {
        n += kit.mlx.mlx_array_size(x) * kit.mlx.mlx_array_itemsize(x) >> 16;
        end.* = @intCast(n);
    }
    return ends;
}

/// A sum of each group's words, read once `producer` is computed. Null without a GPU, or for matrices of less than a group.
pub fn read(g: *l.Graph, next: *const [3]l.Array, producer: l.Array) !?l.Array {
    const ends = groups(next);
    if (!kit.mlx.streamIsGpu(g.s) or ends[2] == 0) return null;
    const args = [_]l.Array{ next[0], next[1], next[2], producer };
    return (try l.launch(g, &kernel, &args, .{ .grid = .{ ends[2] * 256, 1, 1 }, .group = 256 }, &.{ .{ "A", ends[0] }, .{ "B", ends[1] } }, 1, .{.{ ends[2..], .uint32 }}))[0];
}

const t = std.testing;

test "hy41_tp ahead: whole groups of each matrix, one matrix behind the other" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const next = [_]l.Array{ try g.zeros(&.{ 1024, 768 }, .uint32), try g.zeros(&.{ 576, 768 }, .uint32), try g.zeros(&.{ 512, 3072 }, .float32) };
    try t.expectEqual([3]c_int{ 48, 75, 171 }, groups(&next));
    const small: [3]l.Array = @splat(try g.zeros(&.{16383}, .uint32));
    try t.expectEqual(null, try read(&g, &small, next[0]));
}

test "hy41_tp gpu ahead: each group's sum is that of its own words" {
    try tk.needNax();
    var h = tk.Host.init(9);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    // 2, 1 and 3 whole groups, the second with a rest.
    var want: [6]u32 = @splat(0);
    var next: [3]l.Array = undefined;
    var at: usize = 0;
    for (&next, [_]usize{ 32768, 20480, 49152 }) |*x, n| {
        const words = try h.alloc(u32, n);
        h.prng.random().bytes(std.mem.sliceAsBytes(words));
        for (words[0 .. n / 16384 * 16384], 0..) |v, i| want[at + i / 16384] +%= v;
        at += n / 16384;
        x.* = try g.fromSlice(u32, words, &.{@intCast(n)});
    }
    const got = (try read(&g, &next, try g.zeros(&.{1}, .float32))).?;
    try kit.mlx_ops.eval(got);
    try t.expectEqualSlices(u32, &want, kit.mlx.mlx_array_data_uint32(got).?[0..6]);
}
