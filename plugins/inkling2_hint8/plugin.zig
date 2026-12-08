//! CommunityServe plugin root for Inkling 2 (`inkling2_loop`): fused Metal/NAX engine
//! with INT8 (`cached` / `PF_INT8`) acceleration via `mlx_serve` + `turbonax`.
//! Built against the pure public `mlx_serve` plugin kit + `turbonax`.

const std = @import("std");
const kit = @import("mlx_serve");
const sdk = kit.sdk;
const abi = kit.abi.plugin;

pub const config = @import("config.zig");
const registry = @import("src/settings.zig");
pub const engine = @import("src/inkling2/engine.zig");
pub const hint8 = @import("src/hint8.zig");
pub const gpu_tests = @import("src/gpu_tests.zig");

pub const version = "0.2.0";

pub const plugin = config.plugin;

pub fn conformanceFixture(_: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = &.{} };
}

pub const table = blk: {
    var t = engine.table;
    t.name = abi.Str.of(plugin.name);
    // A kit with the warm-key hook takes the settings' key; an older kit's table has no such field.
    if (@hasField(abi.ModelTable, "warm_key")) t.warm_key = &warmKey;
    break :blk t;
};

/// The host's warm key (`ModelTable.warm_key`): a hash of the settings that choose this load's kernels
/// (`settings.warmKey`), 0 at the defaults.
fn warmKey(p: *const abi.Parsed) callconv(.c) u64 {
    return registry.warmKey(&config.of(p).settings);
}

comptime {
    sdk.plugin.checkOptions("plugin inkling2_hint8", plugin);
}

test {
    _ = config;
    _ = gpu_tests;
    _ = @import("src/settings.zig");
    _ = @import("src/inkling2/load_plan.zig");
    _ = @import("src/inkling2/experts_i8.zig");
    _ = @import("src/inkling2/pf_int8.zig");
    _ = @import("src/inkling2/kernels.zig");
    _ = @import("src/inkling2/engine.zig");
    _ = @import("src/inkling2/layers.zig");
    _ = @import("src/inkling2/dflash2.zig");
    _ = @import("src/compat/w8a8_grouped.zig");
}

test "mlx-free: relnax_q8 per-row scale length, K blocks and fwht128 norm" {
    const relnax_q8 = @import("src/inkling2/relnax_q8.zig");
    try std.testing.expect(relnax_q8.isPerRowQ(relnax_q8.qScaleLen(24, 256), 24, 256));
    try std.testing.expectEqual(@as(c_int, 288), relnax_q8.kBlocks(9215));
    var vec: [128]f32 = undefined;
    var norm0: f64 = 0.0;
    for (0..128) |i| {
        vec[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13);
        norm0 += @as(f64, vec[i]) * @as(f64, vec[i]);
    }
    relnax_q8.fwht128(&vec);
    var norm1: f64 = 0.0;
    for (vec) |v| norm1 += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqAbs(norm0, norm1, 1e-4);
}
