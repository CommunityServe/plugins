//! Ordinary BF16 projections. The same dot products as the vocabulary head with one rounding at the output.
//! A one-row projection going to the link can also signal the CPU as the affine product does.
const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const ops = kit.mlx_ops;
const Array = l.Array;

const row = @embedFile("kernels/plain_row.metal");
const store = "if (lane == 0) y[size_t(r) * N + n0 + c] = s;";
const inputs = [_][*:0]const u8{ "x", "w" };
var row_kernel: l.Kernel = .{
    .name = "hy41tp_plain_row",
    .inputs = &inputs,
    .outputs = &.{"y"},
    .body = l.edited(row, store, "if (lane == 0) y[size_t(r) * N + n0 + c] = bfloat(s);"),
};
var tile_kernel: l.Kernel = .{
    .name = "hy41tp_plain_tile",
    .inputs = &inputs,
    .outputs = &.{"y"},
    .body = l.edited(@embedFile("kernels/plain_tile.metal"), "+ fn + i % 4] = acc[i];", "+ fn + i % 4] = bfloat(acc[i]);"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

/// Only this text mentions a fence. Every group writes its pairs coherently before its first thread signals.
var ring_kernel: l.Kernel = .{
    .name = "hy41tp_plain_ring",
    .inputs = &inputs,
    .outputs = &.{"y"},
    .header = if (l.rings) kit.blocks.fence_inside.HEADER else "",
    .body = l.edited(l.edited(row, "float4 acc[C][R];", "threadgroup bfloat block[2 * C];\nfloat4 acc[C][R];"), store, "if (lane == 0) block[simdgroup_index_in_threadgroup * C + c] = bfloat(s);") ++ @embedFile("kernels/plain_ring.metal"),
};

pub const Use = enum { ordinary, ring };
const Cut = struct { columns: c_int, fours: c_int };
const one = Cut{ .columns = 1, .fours = 2 };
const two = Cut{ .columns = 2, .fours = 2 };
const four = Cut{ .columns = 4, .fours = 2 };
const short = Cut{ .columns = 2, .fours = 1 };

/// One to eight rows. Empty choices stay with MLX, including the drafter's low vector by itself and the shortest KV projections.
fn cut(r: c_int, n: c_int, k: c_int) ?Cut {
    if (r > 8 or n < 512) return null;
    if (k == 128) return if (r == 1) null else short;
    if (@rem(k, 256) != 0) return null;
    // The rank's two products sent across the link, o_proj and the feed-forward close.
    if (n == 3072 and (k == 2304 or k == 4096 or k == 8192)) return if (r <= 2) four else short;
    if (r == 1) {
        if (n == 3072 and k >= 6144) return null;
        if (n == 1536 or k == 1536 or n == 6144) return two;
        if (n == 4096 or n == 8192) return four;
        return one;
    }
    if (r >= 5 or n < 1024) return null;
    if (r == 2 and n >= 4096 and k >= 3072) return null;
    return if (r == 2 and n == 1536) two else one;
}

const Tile = struct { count: c_int, split: c_int };
/// At 64 rows and below MLX already takes a fast path. Small output counts need more groups on K.
/// The largest shared array is seven tiles of 32 x 32 F32, or 28 KiB.
fn tile(r: c_int, n: c_int, k: c_int) ?Tile {
    if (r < 65 or r > 384 or n < 512 or @rem(n, 32) != 0 or k < 1024) return null;
    if (n <= 1536) return if (r <= 256) .{ .count = 1, .split = 8 } else null;
    if (n > 8192) return if (r <= 96) .{ .count = 3, .split = 1 } else null;
    if (r <= 96 and n == 3072) return .{ .count = 1, .split = 4 };
    if (r <= 128 and n == 3072 and k == 4096) return .{ .count = 1, .split = 8 };
    if (r <= 192) return .{ .count = @divTrunc(r + 31, 32), .split = 2 };
    if (r <= 256 and n == 3072) return .{ .count = 2, .split = 4 };
    return .{ .count = 4, .split = 1 };
}

fn rows(g: *l.Graph, x: Array, w: Array, r: c_int, n: c_int, by: Cut, use: Use) !Array {
    const kernel = if (use == .ring) &ring_kernel else &row_kernel;
    const grid: l.Grid = .{ .grid = .{ @divExact(n, by.columns) * 32, 1, 1 }, .group = 64 };
    const ints = [_]l.Int{ .{ "R", r }, .{ "C", by.columns }, .{ "H", by.fours } };
    return (try l.launch(g, kernel, &.{ x, w }, grid, &ints, 1, .{.{ &.{ r, n }, .bfloat16 }}))[0];
}

fn tiles(g: *l.Graph, x: Array, w: Array, r: c_int, n: c_int, k: c_int, by: Tile) !Array {
    const group = 32 * by.count * by.split;
    const groups = @divExact(n, 32) * @divTrunc(r + 32 * by.count - 1, 32 * by.count);
    const ints = [_]l.Int{ .{ "TILES", by.count }, .{ "SPLIT", by.split }, .{ "N", n }, .{ "K", k } };
    return (try l.launch(g, &tile_kernel, &.{ x, w }, .{ .grid = .{ groups * group, 1, 1 }, .group = group }, &ints, 1, .{.{ &.{ r, n }, .bfloat16 }}))[0];
}

var warmed: std.AutoHashMapUnmanaged([2]c_int, void) = .empty;

/// The load itself does not visit every width at which Metal first compiles a text.
fn warm(g: *l.Graph, w: Array, n: c_int, k: c_int) !void {
    if ((try warmed.getOrPut(std.heap.c_allocator, .{ n, k })).found_existing) return;
    for (1..9) |i| {
        const r: c_int = @intCast(i);
        const by = cut(r, n, k) orelse continue;
        var tmp = g.scope();
        defer tmp.deinit();
        try ops.eval(try rows(&tmp, try tmp.zeros(&.{ r, k }, .bfloat16), w, r, n, by, .ordinary));
    }
    var previous: ?Tile = null;
    for ([_]c_int{ 65, 97, 129, 161, 193, 257 }) |r| {
        const by = tile(r, n, k) orelse continue;
        if (previous) |old| if (old.count == by.count and old.split == by.split) continue;
        previous = by;
        var tmp = g.scope();
        defer tmp.deinit();
        try ops.eval(try tiles(&tmp, try tmp.zeros(&.{ r, k }, .bfloat16), w, r, n, k, by));
    }
}

pub fn product(g: *l.Graph, x: Array, p: l.Packed, use: Use) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 2 or p.w.ctx == null or ops.shape(p.w).len != 2) return null;
    const r, const k = sh[0..2].*;
    const n = ops.shape(p.w)[0];
    if (r < 1 or n < 8 or @rem(n, 8) != 0 or k < 128 or @rem(k, 128) != 0) return null;
    if (!p.plain(n, k) or !l.is(x, .bfloat16, sh) or !l.ready(g.s)) return null;
    if (use == .ring and (!l.rings or r != 1 or kit.blocks.fence_inside.counts() == null)) return null;
    if (l.warms) try warm(g, p.w, n, k);
    if (cut(r, n, k)) |by| return try rows(g, x, p.w, r, n, by, use);
    if (tile(r, n, k)) |by| return try tiles(g, x, p.w, r, n, k, by);
    return null;
}
