//! mlx-serve's accelerator registry (#1401's `sdk/accel/outside.zig`) as the copied runner reaches it here: the one
//! accelerator is this plugin's own (`src/fast/accel.zig`), linked in, so the claimant is a constant and nothing
//! registers. The interface the runner calls (`src/vendor/accel_abi.zig`) is #1401's, now internal to this plugin.

const std = @import("std");
const abi = @import("../vendor/accel_abi.zig");
const fast = @import("../fast/accel.zig");

/// This plugin's accelerator where it claims `model_type` (Inkling 2), else null.
pub fn claimant(model_type: []const u8, config_json: []const u8) ?*const abi.AccelTable {
    return if (fast.table.claims(.of(model_type), .of(config_json)) == .no) null else &fast.table;
}

test "inkling2_fast accel: the runner's accelerator is this plugin's, for Inkling 2 only" {
    try std.testing.expect(claimant("inkling2_loop", "").? == &fast.table);
    try std.testing.expect(claimant("inkling_mm_model", "") == null);
}
