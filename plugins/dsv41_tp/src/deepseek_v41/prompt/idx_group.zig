//! A wide prompt layer's indexer spans in groups. Std only: the MLX side is in deepseek_v41.zig's `wideLayer`.
//!
//! An index layer runs its indexer once a 256-row attention span, and a span holds `[span, nb]` cells of scratch until its
//! picks are made: the f32 scores, and in the layers after the candidate source the candidate mask (bool) and the masked
//! scores (f32), 9 bytes a cell at most (`cell_bytes`). The layer's spans are built before the layer is evaluated, and MLX
//! frees a span's scratch only once the GPU has run its picks, so a long prompt's layer would hold tens of gigabytes.
//! `groupSpans` is how many spans the layer builds before it evaluates their picks: all of them while the layer's scratch
//! fits in `bound_bytes`, else the most spans that fit, at least one. Only where the evaluation is cut moves.
//!
//! The split: a tensor group's ranks hold the same index queries and keys, so each scores only its own rows of a span
//! and one all-gather a group hands every rank all the picks (`partRows`, deepseek_v41.zig's `idxSplitGroup`). A rank's
//! rows are whole score tiles of the span, so its launch runs the threadgroups the span's own launch runs over those
//! rows (the wide NAX scorers: a simdgroup a row), on the same inputs: the picks are the same int32 words. A span that
//! does not divide so is scored whole by every rank, as without the split.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/idx_group.zig at 60ae12c3 (trimmed).

const std = @import("std");

/// The most indexer scratch a wide layer holds at once (2.5 GiB).
pub const bound_bytes: u64 = 5 << 29;
/// A cell's most scratch bytes: the f32 scores, the bool candidate mask and the f32 masked scores.
pub const cell_bytes: u64 = 9;
/// The spans of `n_spans` (each `span` rows, `nb` compressed positions their indexer scores) a wide layer builds before it
/// evaluates their picks.
pub fn groupSpans(n_spans: usize, span: usize, nb: usize) usize {
    const per: u64 = @as(u64, span) * nb * cell_bytes;
    if (per == 0 or @as(u64, n_spans) * per <= bound_bytes) return n_spans;
    return @intCast(@max(1, bound_bytes / per));
}

/// Whether span `k` (0-based) of `n_spans` ends a group of `g` before the layer's own evaluation: its picks and the ones
/// before it in the group are evaluated there (the last group is the layer's own evaluation).
pub fn endsGroup(k: usize, g: usize, n_spans: usize) bool {
    return g < n_spans and (k + 1) % g == 0 and k + 1 < n_spans;
}

/// Whether wide prefill emits compact int32 candidate block IDs so later index layers score only the `kb * bs`
/// candidate keys instead of all `nb` keys.
pub fn gatherWideOn(nb: usize, bs: usize, kb: usize, topk: usize) bool {
    if (bs == 0 or kb == 0) return false;
    return @as(u128, nb) * 2 > @as(u128, 3) * kb * bs and @as(u128, kb - 1) * bs >= topk;
}

/// The query rows of one tile of the matrix-unit scorer (`idx_nax.metal`'s BM past 16 rows, `idxNaxGeom`). The wide NAX
/// scorers run a simdgroup a row, the tiled and scalar scorers and the top-k one threadgroup a row.
pub const tile_rows: usize = 32;

/// The rows each of `ranks` tensor ranks scores of a span of `rows` rows whose last row sees `nb` groups, 0 where every
/// rank scores the whole span: rank `i` takes rows [i * part, (i + 1) * part), whole tiles, so the picks are the span's
/// own. A span keeping fewer than `topk` picks a row (fewer groups seen) is scored whole.
pub fn partRows(rows: usize, nb: usize, topk: usize, ranks: usize) usize {
    if (ranks < 2 or nb < topk or rows % (ranks * tile_rows) != 0) return 0;
    return rows / ranks;
}

/// A tensor pair's split span that sees fewer keys than this keeps its own count: its score matrix is a few megabytes,
/// and the step past a class would be a larger share of it.
pub const pad_min_keys: usize = 8192;
/// The scorers' key tile. A padded count is an odd number of them.
pub const tile_keys: usize = 32;

/// The keys a tensor pair's split span's scores are made over: `nb` (what its last row sees) rounded up to its class
/// (an eighth of the power of two at or below it) plus a key tile, else the last odd count of tiles in `present`. A
/// chunk asks for few sizes, which MLX's pool hands back; an odd count keeps rows off one cache index.
pub fn padKeys(nb: usize, present: usize) usize {
    if (nb < pad_min_keys or present <= nb) return nb;
    const class = std.math.floorPowerOfTwo(usize, nb) / 8;
    const up = (nb + class - 1) / class * class + tile_keys;
    if (up <= present) return up;
    const last = ((present / tile_keys - 1) | 1) * tile_keys;
    return if (last >= nb) last else nb;
}

// ── tests ──

const testing = std.testing;

test "idx_group: a chunk's spans share a few padded key counts, each an odd count of key tiles within the keys present" {
    // A 32768-row chunk ending at 262144 keys (ratio 2): each span sees 128 keys more. The class is past the keys
    // present, so every span but the last takes the last odd count of key tiles; the last sees every key.
    for (0..127) |k| try testing.expectEqual(@as(usize, 262144 - 32), padKeys(262144 - 16384 + (k + 1) * 128, 262144));
    try testing.expectEqual(@as(usize, 262144), padKeys(262144, 262144));
    // A short position: a class boundary plus a tile while it fits, then the last odd count.
    try testing.expectEqual(@as(usize, 53248 + 32), padKeys(49280, 65536));
    try testing.expectEqual(@as(usize, 61440 + 32), padKeys(61440, 65536));
    try testing.expectEqual(@as(usize, 65536 - 32), padKeys(61568, 65536));
    // Nothing to pad into, or a span under the least count: its own keys.
    try testing.expectEqual(@as(usize, 16000), padKeys(16000, 16000));
    try testing.expectEqual(@as(usize, 16000), padKeys(16000, 100));
    try testing.expectEqual(@as(usize, 16000), padKeys(16000, 16016));
    try testing.expectEqual(@as(usize, 8064), padKeys(8064, 1 << 20));
    try testing.expectEqual(@as(usize, 0), padKeys(0, 4096));
}
