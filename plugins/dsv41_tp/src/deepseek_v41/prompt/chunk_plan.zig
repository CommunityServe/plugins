//! A prompt chunk's plan: a chunk whose Engram rows the page cache holds runs whole (`warm`), with nothing to read behind
//! a lead, and a chunk's halves are cut where they pad the fewest expert rows (`cut`).
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/chunk_plan.zig at 60ae12c3 (trimmed).

const std = @import("std");
const seq_split = @import("seq_split.zig");

/// Positions of a chunk the lead decision samples.
pub const probe_tokens = 256;

/// The `i`-th of `n` evenly spaced positions of a chunk of `rows` rows.
pub fn position(rows: usize, n: usize, i: usize) usize {
    return (2 * i + 1) * rows / (2 * n);
}

/// From how many rows that the drive has to bring a chunk sends a lead ahead. A missing row costs about 70 us, the lead hides half of them, and it costs
/// about 100 ms from 4,500 to 8,000 rows, since each piece is a pass of its own (measured apart; the border is calculated from them).
pub const drive_rows: usize = 3072;

/// Whether a chunk of `rows` rows runs whole whose sample found `cached` of `sampled` rows of the first Engram table in the page cache.
pub fn warm(cached: usize, sampled: usize, rows: usize) bool {
    return sampled > 0 and (sampled - cached) * rows < sampled * drive_rows;
}

/// Added expert rows. The last `tail` rows of half B keep their original call width.
pub fn padded(rows: usize, at: usize, tail: usize, shape: anytype) usize {
    const b = rows - at - tail;
    return (shape.expertRows(at) - at) + (shape.expertRows(b) - b);
}

/// The cut that pads the fewest expert rows, over those that keep both ranks' GEMM class and halves of up to `half_max`
/// rows (`seq_split.halfMax`). On equal padding balance the halves, rounding a tied middle span into half A.
pub fn cut(rows: usize, span: usize, tail: usize, shape: anytype, half_max: usize) ?usize {
    if (rows < 6144 or rows > 2 * half_max) return null;
    var best: ?usize = null;
    var best_pad: usize = std.math.maxInt(usize);
    var longest: usize = rows;
    var at = span;
    while (at < rows and at <= half_max) : (at += span) {
        if (!seq_split.validCut(rows, span, at, half_max) or !shape.fits(at)) continue;
        // Half B holds the retained tail whole; wide halves let the cut pass its start.
        if (tail > rows - at) continue;
        const pad = padded(rows, at, tail, shape);
        const length = @max(at, rows - at);
        if (pad < best_pad or (pad == best_pad and length <= longest)) {
            best = at;
            best_pad = pad;
            longest = length;
        }
    }
    return best;
}

// ── tests ──

/// The release's geometry: an expert call's padded rows by its own, and the rows a rank needs for the router's regular
/// GEMM.
const ReleaseShape = struct {
    rows: usize,
    span: usize = 256,

    pub fn expertRows(s: ReleaseShape, n: usize) usize {
        if (n == 0 or (n >= 3072 and n % s.span == 0)) return n;
        return if (n <= 4096) 4096 else if (n <= 8192) 8192 else (n + s.span - 1) / s.span * s.span;
    }

    pub fn fits(s: ReleaseShape, at: usize) bool {
        return seq_split.Rows.init(@min(at, s.rows - at), s.span, 0).width >= 1707;
    }
};

test "dsv41 plan: a chunk runs whole while the drive has to bring fewer than 3,072 of its rows" {
    // Rows of the chunk, held of 100 sampled: whole from the second number on.
    for ([_][2]usize{ .{ 4096, 26 }, .{ 4496, 32 }, .{ 5596, 46 }, .{ 6196, 51 }, .{ 8192, 63 }, .{ 16384, 82 }, .{ 32768, 91 } }) |case| {
        const rows, const from = case;
        for (0..101) |held| try std.testing.expectEqual(held >= from, warm(held, 100, rows));
    }
    try std.testing.expect(!warm(0, 0, 4496));
}

test "dsv41 plan: the cut minimizes padded expert rows" {
    // Chunk rows, retained expert rows, cut, padding.
    for ([_][4]usize{
        .{ 10718, 0, 6656, 34 }, .{ 11351, 0, 7424, 169 }, .{ 6656, 0, 3328, 0 }, .{ 6417, 0, 3328, 1007 },
        .{ 13000, 0, 4864, 56 },
    }) |case| {
        const rows, const tail, const at, const pad = case;
        const shape: ReleaseShape = .{ .rows = rows };
        try std.testing.expectEqual(@as(?usize, at), cut(rows, shape.span, tail, shape, seq_split.moe_rows));
        try std.testing.expectEqual(pad, padded(rows, at, tail, shape));
    }
    for ([_]usize{ 6144, 6400, 16385 }) |rows|
        try std.testing.expectEqual(null, cut(rows, 256, 0, ReleaseShape{ .rows = rows }, seq_split.moe_rows));
}
