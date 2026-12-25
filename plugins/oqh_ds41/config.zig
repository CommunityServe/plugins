//! The plugin's claim, validation and bill, MLX-free. It claims oQh trellis v2 packs (a `quantization_config`
//! with `quant_method` oqh_trellis_ds41, as the pack patch writes it) on a DeepSeek-V4.1 pack, plus the pack's
//! own `omlx_oqh` version 2 marker; mlx-serve's deepseek_v41 serves the pack and reads trellis weights through it.

const std = @import("std");
const abi = @import("mlx_serve").abi.quant;

/// The `quantization_config.quant_method` this plugin claims.
pub const marker = "oqh_trellis_ds41";
/// The oQh format version served (trellis-coded linears and experts).
pub const format_version = 2;

const Block = struct { quant_method: []const u8 = "", format_version: u32 = 0 };

fn parseBlock(json: []const u8) ?Block {
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    return std.json.parseFromSliceLeaky(Block, fba.allocator(), json, .{ .ignore_unknown_fields = true }) catch null;
}

/// The block's format version; null when it is not this plugin's block.
pub fn versionOf(block_json: []const u8) ?u32 {
    const b = parseBlock(block_json) orelse return null;
    if (!std.mem.eql(u8, b.quant_method, marker)) return null;
    return b.format_version;
}

/// The pack's `omlx_oqh.version`; null when absent or unparseable.
pub fn oqhVersion(config_json: []const u8) ?u32 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const S = struct {
        omlx_oqh: struct { version: u32 = 0 } = .{},
    };
    const c = std.json.parseFromSliceLeaky(S, arena.allocator(), config_json, .{ .ignore_unknown_fields = true }) catch return null;
    return if (c.omlx_oqh.version != 0) c.omlx_oqh.version else null;
}

fn isDsv41(config_json: []const u8) bool {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const S = struct { model_type: []const u8 = "" };
    const c = std.json.parseFromSliceLeaky(S, arena.allocator(), config_json, .{ .ignore_unknown_fields = true }) catch return false;
    return std.mem.eql(u8, c.model_type, "deepseek_v41");
}

pub fn claims(block_json: abi.Str, config_json: abi.Str) callconv(.c) abi.Claim {
    if (versionOf(block_json.slice()) == null) return .no;
    if (!isDsv41(config_json.slice())) return .no;
    return .by_marker;
}

pub fn validate(block_json: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Verdict {
    _ = dir;
    const v = versionOf(block_json.slice()) orelse return abi.Verdict.refuse(.unsupported, "oqh_ds41: not an oqh_trellis_ds41 block");
    if (v != format_version) return abi.Verdict.refuse(.unsupported, "oqh_ds41: block format_version is not 2");
    if (oqhVersion(config_json.slice()) != format_version) return abi.Verdict.refuse(.unsupported, "oqh_ds41: the pack is not oQh format version 2 (omlx_oqh.version)");
    return .ok;
}

/// Stored bytes plus the dense dequantized-weight cache the plugin builds at load (16 GiB allowance).
pub fn bill(block_json: abi.Str, model_dir: abi.Str, stored: u64) callconv(.c) u64 {
    _ = block_json;
    _ = model_dir;
    return stored + (16 << 30);
}

// ── tests ──

const testing = std.testing;

const cfg_v2 = "{\"model_type\":\"deepseek_v41\",\"omlx_oqh\":{\"version\":2,\"tensors\":{}}}";
const block_v2 = "{\"quant_method\":\"oqh_trellis_ds41\",\"format_version\":2}";

test "oqh_ds41 config: claims its marker on a DeepSeek-V4.1 oQh v2 pack only" {
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(block_v2), .of(cfg_v2)));
    try testing.expectEqual(abi.Claim.no, claims(.of(block_v2), .of("{\"model_type\":\"qwen4_exp\",\"omlx_oqh\":{\"version\":2}}")));
    try testing.expectEqual(abi.Claim.no, claims(.of("{\"quant_method\":\"exl3\",\"codebook\":\"mul1\"}"), .of(cfg_v2)));
    try testing.expectEqual(abi.Claim.no, claims(.of("{"), .of(cfg_v2)));
}

test "oqh_ds41 config: validates format version 2 on both markers, refuses others by name" {
    const dir: abi.PackDir = undefined;
    try testing.expect(validate(.of(block_v2), .of(cfg_v2), &dir).isOk());
    // Block version wrong.
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of("{\"quant_method\":\"oqh_trellis_ds41\",\"format_version\":1}"), .of(cfg_v2), &dir).code);
    // Pack marker missing.
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of(block_v2), .of("{\"model_type\":\"deepseek_v41\"}"), &dir).code);
    // Pack marker wrong version.
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of(block_v2), .of("{\"model_type\":\"deepseek_v41\",\"omlx_oqh\":{\"version\":1}}"), &dir).code);
    // Not our block at all.
    try testing.expectEqual(abi.Verdict.Code.unsupported, validate(.of("{\"bits\":4}"), .of(cfg_v2), &dir).code);
}
