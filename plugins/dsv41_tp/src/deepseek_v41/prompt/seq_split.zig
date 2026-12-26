//! Span ownership for a two-rank sequence-parallel prompt.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/seq_split.zig at 60ae12c3 (trimmed).

const std = @import("std");

/// Each rank owns contiguous attention spans. Both ranks use the same padded width for row-local work and collectives.
pub const Rows = struct {
    start: usize,
    end: usize,
    width: usize,

    pub fn init(rows: usize, span: usize, rank: usize) Rows {
        std.debug.assert(rows > span and rank < 2);
        const spans = (rows + span - 1) / span;
        const width = ((spans + 1) / 2) * span;
        return .{ .start = rank * width, .end = if (rank == 0) width else rows, .width = width };
    }

    pub fn len(r: Rows) usize {
        return r.end - r.start;
    }
};

/// Default rows per prompt MoE call and the largest scheduled half of a chunk of up to 16384 rows.
pub const moe_rows: usize = 8192;

/// The largest half of a wider chunk. A wider MoE call runs the 8192-row call's
/// tile plans, so a row's words are the same, and it leaves fewer expert tiles part empty.
pub const wide_half_rows: usize = 4 * moe_rows;

/// The tail ride: the engine's bound for the tail it merges into a prompt's last chunk
/// (`TAIL_MERGE_MAX`). At 8192-row chunks a tail under it never runs as a step of its own: the merged chunk leads with
/// half its rows and the tail rides the rest. A longer one is a chunk of its own.
pub const ride_rows: usize = 512;

/// The largest half of a chunk of `rows` rows.
pub fn halfMax(rows: usize) usize {
    return if (rows > 2 * moe_rows) wide_half_rows else moe_rows;
}

/// Whether a cut at `cut` falls between two spans and leaves two halves longer than a span and at most `half_max` rows.
pub fn validCut(rows: usize, span: usize, cut: usize, half_max: usize) bool {
    if (cut >= rows or cut % span != 0) return false;
    return @min(cut, rows - cut) > span and @max(cut, rows - cut) <= half_max;
}

/// The word a packed gather moves its parts as: the widest of 8, 4, 2 and 1 bytes that divides every part's size.
/// MLX's concatenate copies one element a GPU thread, so wider words copy faster.
pub fn wordBytes(part_bytes: []const usize) usize {
    var w: usize = 8;
    for (part_bytes) |n| {
        while (n % w != 0) w /= 2;
    }
    return w;
}

/// Where rank `rank`'s words of part `j` start in a packed gather's result (`words[j]`: part j's words on one rank).
/// Rank 0 sends part 0 last and rank 1 sends it first. The ranks' rows of part 0 are then one run of the result, in
/// row order, and are read in place.
pub fn packedAt(words: []const usize, j: usize, rank: usize) usize {
    var total: usize = 0;
    for (words) |n| total += n;
    if (j == 0) return if (rank == 0) total - words[0] else total;
    var before: usize = 0;
    for (words[1..j]) |n| before += n;
    return if (rank == 0) before else total + words[0] + before;
}

/// The pieces a split layer's attention sum crosses in. Piece i holds the same `run` spans of each rank's half, so one
/// reduce-scatter gives each rank its own rows of the piece. A piece crosses once rank 1's last span of it has run,
/// under the attention of the spans after it.
pub const Pieces = struct {
    span: usize,
    /// Spans in a rank's half (rank 0 owns that many, rank 1 the rest).
    half: usize,
    /// Spans in the chunk.
    spans: usize,
    run: usize,

    pub fn init(chunk_rows: usize, span: usize, width: usize, run: usize) Pieces {
        std.debug.assert(run > 0 and width % span == 0);
        return .{ .span = span, .half = width / span, .spans = (chunk_rows + span - 1) / span, .run = run };
    }

    pub fn count(p: Pieces) usize {
        return (p.half + p.run - 1) / p.run;
    }

    /// Piece `i`'s rows in a rank's half, from the half's first row. Rank 1's last rows of it can be padding.
    pub fn rows(p: Pieces, i: usize) [2]usize {
        return .{ i * p.run * p.span, @min((i + 1) * p.run, p.half) * p.span };
    }

    /// Rank `rank`'s spans of piece `i` in the chunk. Rank 1 can hold fewer than rank 0, or none.
    pub fn spansOf(p: Pieces, i: usize, rank: usize) [2]usize {
        const a, const b = p.rows(i);
        const first = rank * p.half;
        return .{ @min(first + a / p.span, p.spans), @min(first + b / p.span, p.spans) };
    }

    /// The piece span `k` of the chunk is in.
    pub fn pieceOf(p: Pieces, k: usize) usize {
        return (if (k < p.half) k else k - p.half) / p.run;
    }

    /// Whether piece `i` of a chunk of `chunk_rows` rows holds as many spans of rank 1's half as of rank 0's, each of
    /// `span` rows: its rows then join with no padding, and none of them is a short last span's.
    pub fn full(p: Pieces, i: usize, chunk_rows: usize) bool {
        const lo0, const hi0 = p.spansOf(i, 0);
        const lo1, const hi1 = p.spansOf(i, 1);
        return hi1 - lo1 == hi0 - lo0 and hi1 * p.span <= chunk_rows;
    }

    /// How many pieces are whole once span `k` has run. Both ranks ask after every span, so they issue each piece at
    /// the same point.
    pub fn readyAfter(p: Pieces, k: usize) usize {
        var n: usize = 0;
        while (n < p.count()) : (n += 1) {
            const lo, const hi = p.spansOf(n, 1);
            const last = if (hi > lo) hi - 1 else p.spans - 1;
            if (last > k) break;
        }
        return n;
    }
};

// ── tests ──

test "dsv41 seq split: each span has one owner and both ranks transfer the same width" {
    const span = 256;
    // Past 8192 rows: a 16384-row chunk, one with a merged tail, and an odd last chunk of a prompt cut at 16384.
    // The last two are a wide chunk and a wide chunk with a ragged second half.
    for ([_]usize{ 257, 480, 511, 512, 513, 8191, 8192, 11352, 16384, 16384 + 511, 27735, 32768, 44119, 65536 }) |rows| {
        const a = Rows.init(rows, span, 0);
        const b = Rows.init(rows, span, 1);
        try std.testing.expectEqual(a.width, b.width);
        try std.testing.expectEqual(a.end, b.start);
        try std.testing.expectEqual(@as(usize, 0), b.start % span);
        try std.testing.expectEqual(rows, b.end);
        try std.testing.expect(b.len() > 0 and b.len() <= a.width);
        try std.testing.expectEqual(a.len(), a.width);
    }
}

test "dsv41 seq pack: the word divides every part, and two ranks' buffers unpack to each part's rows in rank order" {
    try std.testing.expectEqual(@as(usize, 8), wordBytes(&.{ 4096 * 1280 * 2, 4096 * 512 * 2, 4096 * 6 * 4 }));
    try std.testing.expectEqual(@as(usize, 4), wordBytes(&.{ 7 * 5 * 4, 16 }));
    try std.testing.expectEqual(@as(usize, 2), wordBytes(&.{ 9 * 5 * 2, 64 }));
    try std.testing.expectEqual(@as(usize, 1), wordBytes(&.{ 8, 3 }));

    // Each word is tagged with its rank, part and place. A rank's buffer holds its parts in the order it sends them.
    const Tag = struct { rank: u8, part: u8, at: u16 };
    for ([_][]const usize{ &.{5}, &.{ 7, 3 }, &.{ 4, 1, 6, 2 } }) |words| {
        var total: usize = 0;
        for (words) |n| total += n;
        var got: [64]Tag = undefined;
        for (0..2) |rank| {
            var at = rank * total;
            const order: [2][]const usize = if (rank == 0) .{ words[1..], words[0..1] } else .{ words[0..1], words[1..] };
            const first: [2]usize = if (rank == 0) .{ 1, 0 } else .{ 0, 1 };
            for (order, first) |run, j0| for (run, j0..) |n, j| {
                for (0..n) |i| got[at + i] = .{ .rank = @intCast(rank), .part = @intCast(j), .at = @intCast(i) };
                at += n;
            };
        }
        for (words, 0..) |n, j| for (0..2) |rank| {
            const at = packedAt(words, j, rank);
            for (0..n) |i| try std.testing.expectEqual(Tag{ .rank = @intCast(rank), .part = @intCast(j), .at = @intCast(i) }, got[at + i]);
        };
        // Part 0's halves touch: rank 1's rows follow rank 0's with no copy.
        try std.testing.expectEqual(packedAt(words, 0, 0) + words[0], packedAt(words, 0, 1));
    }
}

test "dsv41 seq sum: every span is in one piece, a piece crosses after its last span and in order, and the pieces tile a half" {
    const span = 256;
    for ([_]usize{ 257, 480, 511, 512, 513, 1281, 2048, 8191, 8192, 11352, 16384, 16384 + 511, 27735, 32768, 44119, 65536 }) |rows| for ([_]usize{ 1, 2, 3, 4, 8, 16, 31 }) |run| {
        const width = Rows.init(rows, span, 0).width;
        const p = Pieces.init(rows, span, width, run);
        var seen: [256]u8 = @splat(0);
        var at: usize = 0;
        for (0..p.count()) |i| {
            const a, const b = p.rows(i);
            try std.testing.expectEqual(at, a);
            try std.testing.expect(b > a and (b - a) % span == 0);
            at = b;
            // Rank 0's spans of a piece are whole, and rank 1's are the same spans of its half or fewer.
            const lo0, const hi0 = p.spansOf(i, 0);
            const lo1, const hi1 = p.spansOf(i, 1);
            try std.testing.expectEqual((b - a) / span, hi0 - lo0);
            try std.testing.expect(hi1 - lo1 <= hi0 - lo0 and hi1 <= p.spans);
            if (hi1 > lo1) try std.testing.expectEqual(lo0 + p.half, lo1);
            for (lo0..hi0) |k| seen[k] += 1;
            for (lo1..hi1) |k| seen[k] += 1;
        }
        try std.testing.expectEqual(width, at);
        for (seen[0..p.spans]) |n| try std.testing.expectEqual(@as(u8, 1), n);
        var issued: usize = 0;
        for (0..p.spans) |k| {
            const ready = p.readyAfter(k);
            try std.testing.expect(ready >= issued);
            for (issued..ready) |i| for (0..2) |rank| {
                const lo, const hi = p.spansOf(i, rank);
                if (hi > lo) try std.testing.expect(hi - 1 <= k);
            };
            issued = ready;
        }
        try std.testing.expectEqual(p.count(), issued);
        // No piece crosses before rank 1's first span has run.
        try std.testing.expectEqual(@as(usize, 0), p.readyAfter(p.half - 1));
    };
}
