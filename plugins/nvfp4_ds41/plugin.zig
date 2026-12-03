//! nvfp4_ds41: DeepSeek-V4.1-Flash on NVIDIA's NVFP4 checkpoint (converted by scripts/dsv41_nvfp4_pack.py), on the
//! runner of mlx-serve PR 1256 copied into src/ds41/ (scripts/sync-ds41.sh, NOTICE). The table is the copied runner's
//! with this plugin's name, claim and parse (config.zig), DSpark behind the engine's served-drafter seam
//! (src/drafter.zig), and the server's GPU internals reached through its host table (src/host_shims.zig). The runner's
//! switches are this plugin's options, `NVFP4_DS41_<NAME>` (src/ds41/levers.zig).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");
const runner = @import("src/ds41/plugin.zig");
const levers = @import("src/ds41/levers.zig");
const drafter = @import("src/drafter.zig");
const host_shims = @import("src/host_shims.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "nvfp4_ds41",
    .kind = .model,
    .claims = &config.model_types,
    .options = &options,
};

/// The options the manifest declares: the precision, the stack switches and every lever row (src/ds41/levers.zig).
const options = blk: {
    const Option = kit.sdk.plugin.Option;
    var out: []const Option = &.{
        .{ .name = "NVFP4_DS41_PRECISION", .kind = .text, .default = "lossless", .help = "lossless (default) or lossy: lossy adds the LOSSY levers (README, Precision)" },
    };
    for ([_][]const u8{ "PREFILL", "ATTENTION", "DECODE", "SPEC", "MEMORY" }) |st| {
        out = out ++ [_]Option{.{ .name = "NVFP4_DS41_STACK_" ++ st, .kind = .bool, .default = "1", .help = "0: every default-on lever of this stack takes its =0 path" }};
    }
    @setEvalBranchQuota(100_000);
    for (levers.rows) |r| out = out ++ [_]Option{.{
        .name = levers.prefix ++ r.name,
        .kind = switch (r.kind) {
            .on, .off => .bool,
            .setting => .text,
        },
        .default = switch (r.kind) {
            .on => "1",
            .off => "0",
            .setting => "",
        },
        .help = r.what,
    }};
    const final = out[0..out.len].*;
    break :blk final;
};

pub const table = blk: {
    var t = runner.table;
    t.name = abi.Str.of(plugin.name);
    t.claims = config.claims;
    t.parse = &config.parse;
    t.load = &load;
    t.release_slot = &releaseSlot;
    t.spec = &spec;
    break :blk t;
};

const spec = blk: {
    var s = runner.table.spec.?.*;
    s.native_drafter = &drafter.native_drafter;
    break :blk s;
};

/// The copied runner's load, once the server's host table is kept for the GPU shims.
fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    _ = host_shims.install(ctx.host);
    return runner.table.load(ctx, out);
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    drafter.released(slot);
    runner.table.release_slot.?(mp, slot);
}

/// The tiny pack the conformance suite runs (the copied runner's).
pub const conformanceFixture = runner.conformanceFixture;

test {
    _ = config;
    _ = runner;
    _ = drafter;
}
