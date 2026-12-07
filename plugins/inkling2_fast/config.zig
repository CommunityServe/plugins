//! inkling2_fast's claim and parse, MLX-free. It serves every Inkling 2 pack (`model_type` inkling2_loop) that
//! mlx-serve's in-tree inkling2 serves but a HINT8 pack (inkling2_hint8's): installing the plugin is the opt-in. The
//! in-tree runner claims by `model_type`, a tie a built-in wins, so this claim ranks one higher (`.by_marker`) on the
//! same type and nothing else; uninstall or disable the plugin and the in-tree runner serves the same packs again. The
//! parse is the copied runner's (`src/ink2/config.zig`), and it asks the engine for the prompt tail fold where the
//! plugin's switch says so (`INKLING2_FAST_PROMPT_TAIL`, off by default; the engine honors it on NAX only).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const ink = @import("src/ink2/config.zig");
const fast = @import("src/fast/options.zig");

pub const model_types = ink.model_types;

pub const Config = ink.Config;
pub const of = ink.of;
pub const freeParsed = ink.freeParsed;

/// Every Inkling 2 pack but a HINT8 one, one rank above the in-tree runner's claim by type. A HINT8 pack is
/// inkling2_hint8's: that plugin claims it `.by_marker` too, and mlx-serve refuses a tie at the top rank.
pub fn claims(model_type: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = dir;
    if (!std.mem.eql(u8, model_type.slice(), model_types[0])) return .no;
    return if (hint8Pack(config_json.slice())) .no else .by_marker;
}

/// Whether config.json carries the HINT8 standard's marker: a top-level `hint8_quant` object, any `format`. A config
/// that does not parse, or a `hint8_quant` that is not an object, is no marker: the claim stands and the parse decides.
fn hint8Pack(config_json: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return false;
    if (doc != .object) return false;
    const q = doc.object.get("hint8_quant") orelse return false;
    return q == .object;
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

/// A HINT8 pack's config.json: the one inkling2_hint8's claim test reads (its `src/testdata/`, same bytes).
const hint8_claim_config = @embedFile("src/testdata/hint8_rf_claim_config.json");

test "inkling2_fast claim: a HINT8 pack (a top-level hint8_quant object, any format) is declined" {
    const t = std.testing;
    const empty = kit.sdk.fixture.MemDir{ .files = &.{} };
    const dir = empty.packDir();
    try t.expectEqual(abi.Claim.no, claims(.of("inkling2_loop"), .of(hint8_claim_config), &dir));
    try t.expectEqual(abi.Claim.no, claims(.of("inkling2_loop"), .of("{\"model_type\":\"inkling2_loop\",\"hint8_quant\":{\"format\":\"hint8-other\"}}"), &dir));
    try t.expectEqual(abi.Claim.no, claims(.of("inkling2_loop"), .of("{\"model_type\":\"inkling2_loop\",\"hint8_quant\":{}}"), &dir));
}

test "inkling2_fast claim: a plain Inkling 2 config is still claimed at by_marker, a quantization_config beside it or not" {
    const t = std.testing;
    const empty = kit.sdk.fixture.MemDir{ .files = &.{} };
    const dir = empty.packDir();
    try t.expectEqual(abi.Claim.by_marker, claims(.of("inkling2_loop"), .of(ink.fixture_config), &dir));
    const release = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"},\"text_config\":{\"model_type\":\"inkling2_loop\"}}";
    try t.expectEqual(abi.Claim.by_marker, claims(.of("inkling2_loop"), .of(release), &dir));
}

test "inkling2_fast claim: a hint8_quant that is not a top-level object, or a config that does not parse, keeps the claim" {
    const t = std.testing;
    const empty = kit.sdk.fixture.MemDir{ .files = &.{} };
    const dir = empty.packDir();
    for ([_][]const u8{
        "{\"model_type\":\"inkling2_loop\",\"hint8_quant\":\"hint8-rf\"}",
        "{\"model_type\":\"inkling2_loop\",\"hint8_quant\":null}",
        "{\"model_type\":\"inkling2_loop\",\"hint8_quant\":[{\"format\":\"hint8-rf\"}]}",
        "{\"model_type\":\"inkling2_loop\",\"hint8_quant\":true}",
        "{\"model_type\":\"inkling2_loop\",\"text_config\":{\"hint8_quant\":{\"format\":\"hint8-rf\"}}}",
        "[{\"hint8_quant\":{\"format\":\"hint8-rf\"}}]",
        "{\"model_type\":\"inkling2_loop\",\"hint8_quant\":{",
        "",
    }) |json| try t.expectEqual(abi.Claim.by_marker, claims(.of("inkling2_loop"), .of(json), &dir));
}

test "inkling2_fast parse: the prompt tail fold follows the switch, off by default, off on a bad value" {
    try std.testing.expect(!promptTail(.{}));
    try std.testing.expect(promptTail(.{ .prompt_tail = true }));
    try std.testing.expect(!promptTail(error.Inkling2FastSwitchNotABool));
}
