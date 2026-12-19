//! Standalone CommunityServe model plugin entrypoint for Qwen4-35B-A3B (BF16 + uniform HINT8).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;

pub const config = @import("config.zig");
pub const env_file = @import("src/env_file.zig");
pub const precision_line = @import("src/precision_line.zig");
pub const serve = @import("src/serve.zig");
pub const hint8_linear = @import("src/hint8_linear.zig");
pub const hint8_moe = @import("src/hint8_moe.zig");
pub const ple_table = @import("src/ple_table.zig");
pub const ple = @import("src/ple.zig");
pub const ple_gpu_gather = @import("src/ple_gpu_gather.zig");
pub const hc = @import("src/hc.zig");
pub const gdn = @import("src/gdn.zig");
pub const attn = @import("src/attn.zig");
pub const load = @import("src/load.zig");
pub const model = @import("src/model.zig");
pub const mtp = @import("src/mtp.zig");
pub const dflash2 = @import("src/dflash2.zig");
pub const passes = @import("src/passes.zig");
pub const wide_reserve = @import("src/wide_reserve.zig");
pub const precompiled_graph = @import("src/precompiled_graph.zig");
pub const group_planner = @import("src/group_planner.zig");

pub const version = "0.1.0";
pub const plugin = config.plugin;

pub const table: abi.ModelTable = blk: {
    var t: abi.ModelTable = .{
        .name = abi.Str.of(plugin.name),
        .claims = config.claims,
        .parse = &config.parse,
        .free_parsed = &config.freeParsed,
        .bill = &serve.bill,
        .load = &serve.load,
        .unload = &serve.unload,
        .forward = &serve.forward,
        .release_slot = &serve.releaseSlot,
        .cache = &.{ .layout = &serve.layout },
        .spec = &.{ .native_drafter = &.{
            .step = &serve.draftStep,
            .verify = &serve.draftVerify,
            .finish = &serve.draftFinish,
            .active = &serve.draftActive,
            .verify_group = &serve.draftVerifyGroup,
            .finish_group = &serve.draftFinishGroup,
            .group_width = &serve.draftGroupWidth,
            .step_group = &serve.draftStepGroup,
        } },
        .weights = &.{ .keep_key = &serve.keepKey, .resident_bytes = &serve.residentBytes },
        .passes = &passes.hooks,
    };
    if (@hasField(abi.ModelTable, "forward_group")) t.forward_group = &serve.forwardGroup;
    break :blk t;
};

pub fn conformanceFixture(a: std.mem.Allocator) !kit.sdk.fixture.Fixture {
    _ = a;
    return error.NoFixture;
}

comptime {
    _ = config;
    _ = env_file;
    _ = precision_line;
    _ = passes;
    if (@import("builtin").is_test) {
        _ = serve;
        _ = ple_table;
        _ = gdn;
        _ = @import("src/dflash2.zig");
        _ = @import("src/hc.zig");
        _ = @import("src/hint8_linear.zig");
        _ = @import("src/hint8_moe.zig");
        _ = @import("src/mtp.zig");
        _ = @import("src/draft_overlap.zig");
        _ = wide_reserve;
        _ = precompiled_graph;
        _ = group_planner;
        _ = ple_gpu_gather;
        if (@import("qs_options").has_quicksilver) {
            _ = @import("src/native_weights.zig");
        }
    }
    _ = @import("src/gpu_tests.zig");
}
