//! This model's own cap on MLX's pool of freed buffers. The server widens the pool of a tensor group to a sixteenth of the
//! memory, at most 16 GB, before it loads the plugin; plugin and server share one MLX, so the plugin can take it back.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;

/// The cap of a server without that rule.
pub const bytes: usize = 8 << 30;

/// Lowers a wider cap to `bytes`, never raises one, and leaves a cap alone that the user set. Returns what `restore` needs.
pub fn lower() ?usize {
    if (std.c.getenv("MLX_SERVE_CACHE_LIMIT") != null) return null;
    const before = set(bytes) orelse return null;
    if (before > bytes) {
        log.info("[nemochonk_tp] MLX buffer-pool cap {d} MB for this model (was {d} MB)\n", .{ bytes >> 20, before >> 20 });
        return before;
    }
    _ = set(before);
    return null;
}

/// Puts the cap back that `lower` found, unless somebody has changed it since.
pub fn restore(before: ?usize) void {
    const now = set(before orelse return) orelse return;
    if (now != bytes) _ = set(now);
}

/// The cap before the call, null when MLX refuses.
fn set(cap: usize) ?usize {
    var before: usize = 0;
    return if (mlx.mlx_set_cache_limit(&before, cap) == 0) before else null;
}

test "own pool: a wider cap is lowered and put back, a smaller or a changed one stays" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or std.c.getenv("MLX_SERVE_CACHE_LIMIT") != null) return error.SkipZigTest;
    const start = set(2 * bytes).?;
    defer _ = set(start);
    const wide = lower();
    try std.testing.expectEqual(@as(?usize, 2 * bytes), wide);
    try std.testing.expectEqual(@as(?usize, bytes), set(bytes));
    restore(wide);
    try std.testing.expectEqual(@as(?usize, 2 * bytes), set(bytes / 2));
    try std.testing.expectEqual(@as(?usize, null), lower());
    try std.testing.expectEqual(@as(?usize, bytes / 2), set(3 * bytes));
    restore(wide);
    try std.testing.expectEqual(@as(?usize, 3 * bytes), set(3 * bytes));
}
