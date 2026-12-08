//! Qwen4's prompt passes behind the engine's `abi.PassHooks`: an explicit `--prefill-chunk` is the pass width, so a
//! prompt up to that many rows prefills in one pass. Without this hook the engine's `boundedPrefillChunk` caps an hd-256
//! MoE's chunk at 8192 rows (4096 off the long-context gate) whatever the flag asks, and a 17.7K-token prompt runs three
//! passes, each streaming every expert again. Without the flag the engine's ladder stands, as before.
//!
//! The engine bills each pass with its own prefill estimator (this plugin's `Bill` prices no prompt), at the width the
//! forward runs.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

pub const hooks = abi.PassHooks{ .widest = &widest, .chunk = &chunk };

/// `PassHooks.widest`: the explicit `--prefill-chunk`, no wider than the context; 0 (the engine's ladder) without one.
fn widest(_: *const abi.Parsed, _: u64, context: u64, explicit: u32, _: u32) callconv(.c) u32 {
    return widestOf(context, explicit);
}

pub fn widestOf(context: u64, explicit: u32) u32 {
    if (explicit == 0) return 0;
    if (context == 0) return explicit;
    return @intCast(@min(@as(u64, explicit), context));
}

/// `PassHooks.chunk`: 0, the engine's cut at the pinned pass (its tail merge included).
fn chunk(_: *const abi.Parsed, _: u64, _: u32) callconv(.c) u32 {
    return 0;
}

test "qwen4_hint8: passes: an explicit --prefill-chunk is the pass, no wider than the context; none leaves the ladder" {
    try std.testing.expectEqual(@as(u32, 18432), widestOf(32768, 18432));
    try std.testing.expectEqual(@as(u32, 9216), widestOf(9216, 18432));
    try std.testing.expectEqual(@as(u32, 18432), widestOf(0, 18432));
    try std.testing.expectEqual(@as(u32, 0), widestOf(32768, 0));
}
