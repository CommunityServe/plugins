//! inkling2_fast: Inkling 2 (thinkingmachines/Inkling-2-Mini, `inkling2_loop`) on the runner of mlx-serve PR 1401 with
//! PR 1396's long-context decode read, copied into src/ink2/ (scripts/sync-inkling2.sh, NOTICE), and every speed path
//! of that work: the exact ones (#1330's prompt paths, the DFlash2 fusions) and the order-class reads (the tensor-unit
//! prompt read, the tiled message gates, the one-row global read) on by default, and the folded prompt tail and the
//! lossy ones (PF_INT8, TRUNK_Q8, MARKOV_Q8) behind their switches (src/fast/, folded in from inkling2_int8). The
//! table is the copied runner's with this plugin's name, claim and parse (config.zig). Installing it is the opt-in:
//! it serves every Inkling 2 pack in place of mlx-serve's in-tree inkling2, and its default text may differ from it.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");
const runner = @import("src/ink2/plugin.zig");
const fast = @import("src/fast/accel.zig");

/// Shown at install and in Settings.
pub const version = "0.1.0";

pub const plugin = kit.sdk.Plugin{
    .name = "inkling2_fast",
    .kind = .model,
    .claims = &config.model_types,
    .options = &options,
};

/// The copied runner's own switches (src/env.zig, `INKLING2_FAST_<NAME>`), then the fast paths' (src/fast/options.zig).
/// `MLX_SERVE_INKLING2_PF_INT8` keeps its mlx-serve name and is set in the server's environment (an `MLX_` name cannot
/// be an option).
const options = [_]kit.sdk.plugin.Option{
    .{ .name = "INKLING2_FAST_FUSED", .kind = .bool, .default = "1", .help = "The one-row step kernels (0: the op chain; no drafter and no batched slots then)" },
    .{ .name = "INKLING2_FAST_TREE", .kind = .bool, .default = "1", .help = "The DFlash2 GPU draft tree and fused accept (0: chain verify)" },
    .{ .name = "INKLING2_FAST_PIPELINES_AT_LOAD", .kind = .text, .default = "", .help = "The folder of the first kernel launches replayed at load (empty: ~/.mlx-serve/inkling2_fast; 0: none)" },
} ++ fast.config.options;

pub const table = blk: {
    var t = runner.table;
    t.name = abi.Str.of(plugin.name);
    t.claims = &config.claims;
    t.parse = &config.parse;
    break :blk t;
};

/// The tiny pack the conformance suite runs (the copied runner's).
pub const conformanceFixture = runner.conformanceFixture;

test {
    _ = config;
    _ = runner;
    _ = fast;
    _ = @import("src/shims/native.zig");
    _ = @import("src/shims/accel_outside.zig");
}

// Bar: on the Metal device, every kernel the copied runner registers passes the kit's gates 1-4 and every planted
// control goes red, as mlx-serve's own contract run holds them.
test "gpu-ink2: kernel contract gates 1-4 on every kernel the copied runner registers" {
    const mlx = kit.mlx;
    const kc = kit.testing.kernel_contract;
    if (!@import("builtin").os.tag.isDarwin() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var set = kc.Set.init(a);
    defer set.deinit();
    try @import("src/ink2/contract.zig").register(&set);
    var t: kc.gates.Tally = .{};
    try kc.gates.runAll(a, set.kernels.items, 0xc0de, &t);
    std.debug.print("SUMMARY inkling2_fast kernel contract: {d}/{d} kernels pass gates 1-4, {d} known findings, {d}/{d} controls red, {d} need NAX\n", .{ t.passed, t.kernels, t.known, t.caught, t.controls, t.skipped });
    try std.testing.expectEqual(@as(usize, 0), t.problems());
}

test "inkling2_fast: the manifest's options name every switch once, the order-class reads on, the prompt tail fold and the lossy paths off" {
    const t = std.testing;
    for (options, 0..) |o, i| {
        try t.expect(std.mem.startsWith(u8, o.name, "INKLING2_FAST_"));
        for (options[i + 1 ..]) |p| try t.expect(!std.mem.eql(u8, o.name, p.name));
    }
    for ([_][]const u8{ "INKLING2_FAST_RELNAX", "INKLING2_FAST_GATE_MM" }) |n| {
        for (options) |o| if (std.mem.eql(u8, o.name, n)) try t.expectEqualStrings("1", o.default);
    }
    for ([_][]const u8{ "INKLING2_FAST_PROMPT_TAIL", "INKLING2_FAST_TRUNK_Q8", "INKLING2_FAST_MARKOV_Q8" }) |n| {
        for (options) |o| if (std.mem.eql(u8, o.name, n)) try t.expectEqualStrings("0", o.default);
    }
}
