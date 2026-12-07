//! inkling2_fast's claim and parse, MLX-free. It serves every Inkling 2 pack (`model_type` inkling2_loop) that
//! mlx-serve's in-tree inkling2 serves: installing the plugin is the opt-in. The in-tree runner claims by
//! `model_type`, a tie a built-in wins, so this claim ranks one higher (`.by_marker`) on the same type and nothing
//! else; uninstall or disable the plugin and the in-tree runner serves the same packs again. The parse is the copied
//! runner's (`src/ink2/config.zig`), and it asks the engine for the prompt tail fold where the plugin's switch says
//! so (`INKLING2_FAST_PROMPT_TAIL`, off by default; the engine honors it on NAX only).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const ink = @import("src/ink2/config.zig");
const fast = @import("src/fast/options.zig");

pub const model_types = ink.model_types;

pub const Config = ink.Config;
pub const of = ink.of;
pub const freeParsed = ink.freeParsed;

/// Every Inkling 2 pack, one rank above the in-tree runner's claim by type.
pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = config_json;
    _ = dir;
    return if (std.mem.eql(u8, model_type.slice(), model_types[0])) .by_marker else .no;
}

/// The copied runner's parse, then the prompt tail schedule of this plugin's switch (a bad value folds nothing; the
/// load then refuses it by name).
pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    const v = ink.parse(dir, config_json, settings_json, span, stub, out);
    if (v.isOk()) out.caps.folds_prompt_tail = promptTail(fast.fromEnv());
    return v;
}

fn promptTail(o: fast.Error!fast.Options) bool {
    const opts = o catch return false;
    return opts.prompt_tail;
}

test "inkling2_fast claim: every Inkling 2 pack, one rank above a claim by type, and nothing else" {
    const t = std.testing;
    const empty = kit.sdk.fixture.MemDir{ .files = &.{} };
    const dir = empty.packDir();
    try t.expectEqual(abi.Claim.by_marker, claims(.of("inkling2_loop"), .of("{}"), &dir));
    try t.expect(@intFromEnum(claims(.of("inkling2_loop"), .of("{}"), &dir)) > @intFromEnum(abi.Claim.by_type));
    try t.expectEqual(abi.Claim.no, claims(.of("inkling_mm_model"), .of("{}"), &dir));
    try t.expectEqual(abi.Claim.no, claims(.of(""), .of("{}"), &dir));
}

test "inkling2_fast parse: the prompt tail fold follows the switch, off by default, off on a bad value" {
    try std.testing.expect(!promptTail(.{}));
    try std.testing.expect(promptTail(.{ .prompt_tail = true }));
    try std.testing.expect(!promptTail(error.Inkling2FastSwitchNotABool));
}
