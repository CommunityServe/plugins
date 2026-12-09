//! Pure policy helpers for the plugin: the prefix-checkpoint LRU shape and the MTP yield
//! policy. Kept MLX-free (struct types only) so `zig build test` covers them.

const std = @import("std");
const c = @import("mlx_c");
const state_mod = @import("state.zig");
const A = c.mlx_array;

/// Cross-request prefix checkpoints (bounded LRU): a finished request's state is kept so the next
/// request whose prompt extends it resumes instead of re-prefilling the shared prefix.
pub const prefix_cache_entries = 2;
pub const prefix_cache_min_tokens: u32 = 512;
pub const prefix_cache_max_tokens: u32 = 32768;

pub const Checkpoint = struct {
    /// The committed prefix the state stands at, exactly (the lookup compares these).
    tokens: []u32 = &.{},
    state: state_mod.State = .{ .layers = &.{} },
    draft_keys: []A = &.{},
    draft_offset: u32 = 0,
    draft_rows: u32 = 0,
    /// LRU stamp.
    used: u64 = 0,
    /// Slots resuming from this entry: it must not be evicted while they read its tokens.
    pins: u32 = 0,
};

/// The longest checkpoint whose visible tokens match this prompt chunk (its tail is verified as
/// the later chunks arrive).
pub fn pick(entries: []const Checkpoint, chunk: []const u32) ?u32 {
    if (chunk.len == 0) return null;
    var best: ?u32 = null;
    for (entries, 0..) |*cp, i| {
        if (cp.tokens.len == 0) continue;
        const n = @min(cp.tokens.len, chunk.len);
        if (!std.mem.eql(u32, cp.tokens[0..n], chunk[0..n])) continue;
        if (best == null or cp.tokens.len > entries[best.?].tokens.len) best = @intCast(i);
    }
    return best;
}

pub const Yield = struct { ema: u32, skip: u32 };

/// One round's acceptance accounting: the estimate blends toward this round's kept drafts, and
/// while it stays under a context-rising bar the plain stretch doubles (8..64 rounds).
pub fn yieldUpdate(acc_ema: u32, skip: u32, accepted: u32, p0: u32) Yield {
    const min_tenths: u32 = @min(60, 15 + p0 * 15 / 8192);
    const ema = (3 * acc_ema + accepted * 10) / 4;
    return .{
        .ema = ema,
        .skip = if (ema < min_tenths) @min(64, @max(8, skip * 2)) else 0,
    };
}

// ── tests ──

const testing = std.testing;

test "policy pick: longest matching prefix wins, empty and mismatching entries never do" {
    var t0 = [_]u32{ 1, 2, 3 };
    var t1 = [_]u32{ 1, 2, 3, 4, 5 };
    var t2 = [_]u32{ 9, 9 };
    var entries = [_]Checkpoint{
        .{ .tokens = &t0 },
        .{ .tokens = &t1 },
        .{ .tokens = &t2 },
        .{},
    };
    try testing.expectEqual(@as(?u32, 1), pick(&entries, &.{ 1, 2, 3, 4, 5, 6 }));
    // Both leading entries match a 2-token chunk; the longer one wins.
    try testing.expectEqual(@as(?u32, 1), pick(&entries, &.{ 1, 2 }));
    try testing.expectEqual(@as(?u32, null), pick(&entries, &.{ 7, 7, 7 }));
    try testing.expectEqual(@as(?u32, null), pick(&entries, &.{}));
    entries[1].tokens = &t0;
    try testing.expectEqual(@as(?u32, 0), pick(&entries, &.{ 1, 2, 3, 4 }));
}

test "policy yield: unproductive rounds double the plain stretch to its cap, a paying round resets it" {
    // EMA starts at 20 (2.0/round); accepting nothing decays it under the short-context bar (15).
    var y = yieldUpdate(20, 0, 0, 0);
    try testing.expectEqual(@as(u32, 15), y.ema);
    try testing.expectEqual(@as(u32, 0), y.skip); // 15 is not < 15 yet
    y = yieldUpdate(y.ema, y.skip, 0, 0);
    try testing.expectEqual(@as(u32, 8), y.skip);
    y = yieldUpdate(y.ema, y.skip, 0, 0);
    try testing.expectEqual(@as(u32, 16), y.skip);
    y = yieldUpdate(0, 32, 0, 0);
    try testing.expectEqual(@as(u32, 64), y.skip);
    // Once the estimate is back over the bar, the plain stretch resets.
    y = yieldUpdate(60, 64, 6, 32768);
    try testing.expectEqual(@as(u32, 60), y.ema);
    try testing.expectEqual(@as(u32, 0), y.skip);
}

test "policy yield: the bar rises with context" {
    // At 32k the bar is 60 tenths (6.0/round): keeping 3 drafts (EMA 30 from 0... blended)
    // does not clear it, keeping 6 does.
    const low = yieldUpdate(40, 8, 3, 32768);
    try testing.expect(low.skip > 0);
    const high = yieldUpdate(70, 8, 6, 32768);
    try testing.expectEqual(@as(u32, 0), high.skip);
}
