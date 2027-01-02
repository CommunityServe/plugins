//! A prompt's experts at 1,280 to 6,143 rows a call, 20 to 95 an expert: they run on the one-buffer schedule that the wider calls have, whose
//! matrix-unit calls read the weights, and in the down pass the rows too, from memory. The double-buffered one copies both into registers first. The
//! depth order and the roundings are the same. Calls through 2,048 rows read the next 128 inputs' weights ahead.
//! From 3,072 to 6,143 rows the two gathers and the counting sort all use 96 rows per tile.
const std = @import("std");
const log = @import("mlx_serve").log;

/// The rows of a tile, and whether the next weights are read ahead.
pub const Tile = struct { bm: c_int, look: bool };

/// By the rows of a call, up to and with `last`. Both gathers and the counting sort before them ask here.
const table = [_]struct { first: c_int, last: c_int, tile: Tile }{
    .{ .first = 1280, .last = 2048, .tile = .{ .bm = 64, .look = true } },
    .{ .first = 2049, .last = 3071, .tile = .{ .bm = 64, .look = false } },
    .{ .first = 3072, .last = 6143, .tile = .{ .bm = 96, .look = false } },
};

/// Null where the double-buffered schedule stays.
pub fn of(rows: c_int) ?Tile {
    for (table) |l| if (rows >= l.first and rows <= l.last) return l.tile;
    return null;
}

var logged = false;

pub fn note(pairs: c_int) void {
    if (!logged) log.info("[dsv41-one-buffer] a prompt's experts on the one-buffer schedule: {d} pairs of row and expert\n", .{pairs});
    logged = true;
}

test "dsv41_tp one buffer: weights read ahead through 2,048 rows, 96 rows per tile from 3,072 through 6,143" {
    const t = std.testing;
    for ([_]c_int{ 255, 256, 512, 1024, 1279, 6144 }) |rows| try t.expectEqual(null, of(rows));
    for ([_]c_int{ 1280, 1536, 1537, 2048, 2049, 3071, 3072, 6143 }) |rows|
        try t.expectEqual(Tile{ .bm = if (rows < 3072) 64 else 96, .look = rows <= 2048 }, of(rows).?);
}
