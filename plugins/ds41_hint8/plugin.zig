//! ds41_hint8: DeepSeek-V4.1-Flash (HINT8-E4-N4, DeepSeek 1214, and NVIDIA NVFP4; converted by
//! scripts/dsv41_nvfp4_pack.py), on the runner of mlx-serve PR 1256 copied into src/ds41/ (scripts/sync-ds41.sh,
//! NOTICE). The table is the copied runner's with this plugin's name, claim and parse (config.zig), DSpark behind the
//! engine's served-drafter seam
//! (src/drafter.zig: solo and group rounds, the round policy, the prompt's draft vocabulary, the lossy typical pair),
//! the prompt passes it sizes and cuts itself (src/passes.zig, `abi.PassHooks`), and the server's GPU internals reached
//! through the process's host table (`Host.process()`). The runner's switches are this plugin's options, `DS41_HINT8_<NAME>`
//! (src/ds41/levers.zig; legacy `NVFP4_DS41_<NAME>` aliases remain supported as fallbacks).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
pub const config = @import("config.zig");
const runner = @import("src/ds41/plugin.zig");
const levers = @import("src/ds41/levers.zig");
const drafter = @import("src/drafter.zig");
const passes = @import("src/passes.zig");

/// Shown at install and in Settings.
pub const version = "0.4.0";

pub const plugin = kit.sdk.Plugin{
    .name = "ds41_hint8",
    .kind = .model,
    .claims = &config.model_types,
    .options = &options,
};

/// The options the manifest declares: the precision, the stack switches and every lever row (src/ds41/levers.zig).
const options = blk: {
    const Option = kit.sdk.plugin.Option;
    var out: []const Option = &.{
        .{ .name = "DS41_HINT8_PRECISION", .kind = .text, .default = "lossless", .help = "lossless (default; under ZERO_MLX=1, explicit =lossless turns off all 6 default-on int8 paths) or lossy: lossy adds the LOSSY levers (README, Precision)" },
        .{ .name = "DS41_HINT8_ZERO_MLX", .kind = .bool, .default = "0", .help = "1: run natively on Quicksilver Metal 4 with zero libmlx calls; defaults QUICKSILVER_MATH_ORDER=mlx, TNX_QUANT_FAST=1, and 6 int8 paths (disabled by PRECISION=lossless or EXACT=1)" },
    };
    for ([_][]const u8{ "PREFILL", "ATTENTION", "DECODE", "SPEC", "MEMORY" }) |st| {
        out = out ++ [_]Option{.{ .name = "DS41_HINT8_STACK_" ++ st, .kind = .bool, .default = "1", .help = "0: every default-on lever of this stack takes its =0 path" }};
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
    t.unload = &unload;
    t.release_slot = &releaseSlot;
    t.forward = &forward;
    t.cache = &cache;
    t.spec = &spec;
    t.passes = &passes.hooks;
    t.ready = &ready;
    break :blk t;
};

/// The copied runner's cache hooks, its prompt hooks first noting the prompt for the draft vocabulary.
const cache = blk: {
    var c = runner.table.cache.*;
    c.resume_prompt = &resumePrompt;
    c.aux = &aux;
    break :blk c;
};

const aux = blk: {
    var a = runner.table.cache.aux.?.*;
    a.begin_prompt = &beginPrompt;
    break :blk a;
};

const spec = blk: {
    var s = runner.table.spec.?.*;
    s.native_drafter = &drafter.native_drafter;
    break :blk s;
};

/// The copied runner's load, on a host whose table has `HostGpu.row_qmv`. A load split across Macs (a
/// two-Mac pair's layers, a tensor rank) is refused by name: the engine joins only its in-tree deepseek_v41 to a cluster
/// (`cluster/distributed.zig`), so this plugin's ranks would never hear from each other.
fn load(ctx: *const abi.LoadCtx, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    if (ctx.size >= @offsetOf(abi.LoadCtx, "tp_size") + @sizeOf(u32) and (ctx.pair_remote.count > 0 or ctx.tp_size > 0)) {
        out.* = abi.Verdict.refuse(.unsupported, "ds41_hint8 serves one Mac: tensor parallel and the two-Mac pair run on mlx-serve's in-tree deepseek_v41");
        return null;
    }
    if (!kit.zeroMlxEnabled()) {
        const h = kit.host.Host.of(ctx.host) catch |e| {
            out.* = abi.Verdict.named(.unsupported, @errorName(e));
            return null;
        };
        if (h.rowQmv() == null) {
            out.* = abi.Verdict.refuse(.unsupported, "ds41_hint8 needs the server's HostGpu.row_qmv: update mlx-serve");
            return null;
        }
    }
    return runner.table.load(ctx, out);
}

fn unload(mp: *anyopaque) callconv(.c) void {
    drafter.unloaded(mp);
    runner.table.unload(mp);
}

/// Unconditional load-ready boundary (`plugin_driver.ready`, called right before `Model ready`
/// regardless of `--warmup-full` or `MLX_SERVE_DSV4_DSPARK`): arm `keep_wide` if not yet armed
/// and commit every tracked GPU weight and reserve buffer into `MTLResidencySet`.
fn ready(mp: *anyopaque) callconv(.c) void {
    _ = mp;
    passes.armOnce();
    _ = kit.mlx.applyWiredPolicy();
}

fn releaseSlot(mp: *anyopaque, slot: u32) callconv(.c) void {
    drafter.released(mp, slot);
    runner.table.release_slot.?(mp, slot);
}

/// The copied runner's forward. A prompt pass first arms `DS41_HINT8_PF_KEEP_WIDE`'s reserve at the pinned pass
/// (`passes.armOnce`, once a load, on the inference thread); a plain decode step is a plain tick of its slots' round
/// policy (`drafter.plainTicks`).
fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const prompt = f.mode == .prefill or (f.size >= @offsetOf(abi.Forward, "prefill") + @sizeOf(bool) and f.prefill);
    if (prompt) passes.armOnce();
    const v = runner.table.forward(mp, f, out);
    if (v.isOk() and !prompt and (f.mode == .decode or f.mode == .batched_rows)) drafter.plainTicks(mp, f.slots.slice());
    return v;
}

fn resumePrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), media_rows: abi.Array) callconv(.c) u64 {
    drafter.notePrompt(mp, slot, prompt.slice());
    return runner.table.cache.resume_prompt.?(mp, slot, prompt, media_rows);
}

fn beginPrompt(mp: *anyopaque, slot: u32, prompt: abi.Span(u32), rows: abi.Array, restored_at: u64, capture: bool) callconv(.c) abi.Verdict {
    const v = runner.table.cache.aux.?.begin_prompt(mp, slot, prompt, rows, restored_at, capture);
    // After the runner took it: a slot already released (no state) records nothing.
    if (v.isOk()) drafter.notePrompt(mp, slot, prompt.slice());
    return v;
}

/// The tiny pack the conformance suite runs (the copied runner's).
pub const conformanceFixture = runner.conformanceFixture;

test {
    _ = config;
    _ = @import("src/env.zig");
    _ = runner;
    _ = @import("src/kld_test.zig");
    _ = @import("src/load.zig");
    _ = @import("src/composition.zig");
    _ = @import("src/pack_dir.zig");
    _ = drafter;
    _ = passes;
    _ = @import("src/pack_test.zig");
    _ = @import("src/phase_prof.zig");
    _ = @import("src/ds41/prompt/pf_int8_plan_test.zig");
    _ = @import("src/ds41/prompt/hint8_trunk_test.zig");
    _ = @import("src/ds41/prompt/hint8_epi_test.zig");
    _ = @import("src/hint8_pack.zig");
    _ = @import("src/hint8_pack_test.zig");
    _ = @import("src/engram_hint4xl.zig");
    _ = @import("src/engram_hint4xl_gpu_test.zig");
    _ = @import("src/nax/root.zig");
    _ = @import("src/fp/fp4.zig");
}
