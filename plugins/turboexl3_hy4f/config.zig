//! The plugin's claim, validation and bill, MLX-free. It claims exllamav3's `quantization_config` (`quant_method` exl3,
//! `codebook` mcg or mul1) on a Hy4-flash pack (`model_type` hy_v4_flash); the model plugin `hy4f` runs the forward and
//! reads the pack's EXL3 linears and resident routed experts through this plugin. The codebook is the pack's: every
//! linear decodes with it and must carry its marker. The routed SwiGLU's clamp (exllamav3's form, after the SiLU) comes
//! from `text_config.swiglu_limit`.

const std = @import("std");
const abi = @import("mlx_serve").abi.quant;

/// The most layers and experts a pack may name.
pub const max_layers = 256;
pub const max_experts = 4096;

/// The EXL3 codebooks the plugin serves, by exllamav3's names (`-cb`): mcg (OpensourceWTF/Hy4-flash-exl3's packs) and
/// mul1 (turboderp/Hy4-flash-exl3's). Each linear of a pack carries its codebook's marker `<base>.<name>` (I32 []).
pub const Codebook = enum { mcg, mul1 };

/// The codebook of an exllamav3 block (`quant_method` exl3) that names one the plugin serves; null for any other block.
pub fn codebookOf(block_json: []const u8) ?Codebook {
    const Block = struct { quant_method: []const u8 = "", codebook: []const u8 = "" };
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const b = std.json.parseFromSliceLeaky(Block, fba.allocator(), block_json, .{ .ignore_unknown_fields = true }) catch return null;
    if (!std.mem.eql(u8, b.quant_method, "exl3")) return null;
    for ([_]Codebook{ .mcg, .mul1 }) |cb| if (std.mem.eql(u8, b.codebook, @tagName(cb))) return cb;
    return null;
}

/// What the plugin reads from the pack's `text_config`: the routed MoE's geometry (the experts run at the latent width
/// `routed_expert_hidden_size`, between `routed_expert_down_proj` and `routed_expert_up_proj`) and the clamp.
pub const Hy4 = struct {
    layers: u32,
    /// The latent width the routed experts read and write.
    routed_hidden: u32,
    inter: u32,
    experts: u32,
    top_k: u32,
    /// min(silu(g), L) * clamp(u, -L, L) on the routed experts; a whole number 1..128 (turboexl3's clamp).
    swiglu_limit: u32,
};

pub const ParseError = error{ Hy4ConfigUnreadable, Hy4NotHy4, Hy4ConfigField, Hy4SwigluLimit };

fn uint(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    if (x != .integer or x.integer <= 0) return null;
    return std.math.cast(u32, x.integer);
}

fn float(v: ?std.json.Value) ?f64 {
    const x = v orelse return null;
    return switch (x) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// `config_json` as a Hy4-flash pack this plugin reads.
pub fn hy4Of(config_json: []const u8) ParseError!Hy4 {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return error.Hy4ConfigUnreadable;
    if (doc != .object) return error.Hy4ConfigUnreadable;
    const mt = doc.object.get("model_type") orelse return error.Hy4NotHy4;
    if (mt != .string or !std.mem.eql(u8, mt.string, "hy_v4_flash")) return error.Hy4NotHy4;
    const tv = doc.object.get("text_config") orelse return error.Hy4ConfigField;
    if (tv != .object) return error.Hy4ConfigField;
    const t = tv.object;
    const lim = float(t.get("swiglu_limit")) orelse return error.Hy4SwigluLimit;
    if (!(lim >= 1 and lim <= 128 and @floor(lim) == lim)) return error.Hy4SwigluLimit;
    const c: Hy4 = .{
        .layers = uint(t.get("num_hidden_layers")) orelse return error.Hy4ConfigField,
        .routed_hidden = uint(t.get("routed_expert_hidden_size")) orelse return error.Hy4ConfigField,
        .inter = uint(t.get("moe_intermediate_size")) orelse return error.Hy4ConfigField,
        .experts = uint(t.get("n_routed_experts")) orelse return error.Hy4ConfigField,
        .top_k = uint(t.get("num_experts_per_tok")) orelse return error.Hy4ConfigField,
        .swiglu_limit = @intFromFloat(lim),
    };
    if (c.layers > max_layers or c.experts > max_experts or c.top_k > c.experts or c.top_k > 32 or
        c.routed_hidden % 128 != 0 or c.inter % 128 != 0 or c.routed_hidden > 1 << 16 or c.inter > 1 << 16) return error.Hy4ConfigField;
    return c;
}

/// A layer's one rate as turboexl3 carries it, n (the trellis's last axis: 16 K halfwords a tile), from its gate, up and
/// down trellis widths: turboexl3 runs a bank at one rate, so a layer whose three projections differ, or a width
/// turboexl3's `format.Rate.fromN` does not admit (an even n from 16 to 128: K1 to K8, whole or fractional, e.g. n 40 =
/// K2.5), is null.
pub fn layerRate(widths: [3]u64) ?u32 {
    const n = widths[0];
    if (n % 2 != 0 or n < 16 or n > 128) return null;
    for (widths[1..]) |w| if (w != n) return null;
    return @intCast(n);
}

/// By marker: an mcg or mul1 exllamav3 block on a Hy4-flash config. The rest of the config is `validate`'s, so a pack
/// this plugin cannot serve is refused by name, not left to another arch.
pub fn claims(block_json: abi.Str, config_json: abi.Str) callconv(.c) abi.Claim {
    if (codebookOf(block_json.slice()) == null) return .no;
    if (hy4Of(config_json.slice())) |_| {} else |e| switch (e) {
        error.Hy4ConfigField, error.Hy4SwigluLimit => {},
        error.Hy4ConfigUnreadable, error.Hy4NotHy4 => return .no,
    }
    return .by_marker;
}

pub const PackError = error{Exl3CodebookUnsupported} || ParseError;

/// What `checkPack` reads: the pack's codebook and its config's routed geometry and clamp.
pub const Pack = struct { codebook: Codebook, hy4: Hy4 };

/// The pack against what the plugin serves: an mcg or mul1 codebook, the config's routed geometry and clamp.
pub fn checkPack(block_json: []const u8, config_json: []const u8) PackError!Pack {
    const cb = codebookOf(block_json) orelse return error.Exl3CodebookUnsupported;
    return .{ .codebook = cb, .hy4 = try hy4Of(config_json) };
}

pub fn validate(block_json: abi.Str, config_json: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Verdict {
    _ = dir;
    _ = checkPack(block_json.slice(), config_json.slice()) catch |e| return switch (e) {
        inline else => |x| abi.Verdict.refuse(.unsupported, "turboexl3_hy4f: " ++ @errorName(x)),
    };
    return .ok;
}

/// Resident as the pack stores it: every EXL3 linear keeps its trellis, suh and svh at their stored bytes (the routed
/// experts' stack views the I16 trellis as u16, the same bytes, and `load_bank` lets the source drop each expert's own
/// copy once stacked), so the resident bytes are the stored bytes of the shards the model loads.
pub fn bill(block_json: abi.Str, model_dir: abi.Str, stored: u64) callconv(.c) u64 {
    _ = block_json;
    _ = model_dir;
    return stored;
}

/// TURBOEXL3_HY4F_DEC_T1S's value (the routed MUL1 decode's subnormal byte sums, turboexl3 `Config.decode_t1s`): on
/// when unset or "1"; "0" turns it off (a diagnosis: route 3's texts, the same bytes); anything else is refused.
pub fn t1sOf(env: ?[]const u8) error{BadT1s}!bool {
    const p = env orelse return true;
    if (std.mem.eql(u8, p, "1")) return true;
    if (std.mem.eql(u8, p, "0")) return false;
    return error.BadT1s;
}

/// TURBOEXL3_HY4F_PF_T1S's value (the routed prompt GEMMs' MUL1 byte sums from their subnormal pair sums, turboexl3
/// `Config.pf_t1s`): unset 2 (t 2^-24 into the matrix units, the served default since CONTROL-T3); "1" (t 2^-10) or "2",
/// the same bytes; "0" off (the earlier kernels, a diagnosis); anything else is refused (turboexl3's planted fault 3 is
/// the tests' own, never an env value).
pub fn pfT1sOf(env: ?[]const u8) error{BadPfT1s}!u8 {
    const p = env orelse return 2;
    if (std.mem.eql(u8, p, "0")) return 0;
    if (std.mem.eql(u8, p, "1")) return 1;
    if (std.mem.eql(u8, p, "2")) return 2;
    return error.BadPfT1s;
}

// ── tests ──

const testing = std.testing;

/// The 2.25bpw pack's config.json, cut to model_type, the text_config fields the plugin reads and its quantization_config.
pub const fixture_config =
    \\{"model_type": "hy_v4_flash", "text_config": {"num_hidden_layers": 42, "hidden_size": 3072,
    \\ "routed_expert_hidden_size": 1536, "moe_intermediate_size": 1536, "n_routed_experts": 512,
    \\ "num_experts_per_tok": 16, "swiglu_limit": 10.0},
    \\ "quantization_config": {"quant_method": "exl3", "version": "1.6.7", "bits": 2.24, "head_bits": 6, "codebook": "mcg"}}
;
pub const fixture_block = "{\"quant_method\": \"exl3\", \"version\": \"1.6.7\", \"bits\": 2.24, \"head_bits\": 6, \"codebook\": \"mcg\"}";

/// turboderp/Hy4-flash-exl3's sc_2.00bpw config.json (dc1f8bf9), cut the same way: its quantization_config as published.
pub const fixture_config_mul1 =
    \\{"model_type": "hy_v4_flash", "text_config": {"num_hidden_layers": 42, "hidden_size": 3072,
    \\ "routed_expert_hidden_size": 1536, "moe_intermediate_size": 1536, "n_routed_experts": 512,
    \\ "num_experts_per_tok": 16, "swiglu_limit": 10.0},
    \\ "quantization_config": {"quant_method": "exl3", "version": "1.6.7", "bits": 2.14, "head_bits": 4, "calibration": {"rows": 384, "cols": 4096}, "out_scales": "auto", "codebook": "mul1", "vision_bits": 6, "mtp_bits": 2}}
;
pub const fixture_block_mul1 = "{\"quant_method\": \"exl3\", \"version\": \"1.6.7\", \"bits\": 2.14, \"head_bits\": 4, \"calibration\": {\"rows\": 384, \"cols\": 4096}, \"out_scales\": \"auto\", \"codebook\": \"mul1\", \"vision_bits\": 6, \"mtp_bits\": 2}";

/// A fixture's config and block by codebook
pub fn fixtureOf(cb: Codebook) struct { config: []const u8, block: []const u8 } {
    return switch (cb) {
        .mcg => .{ .config = fixture_config, .block = fixture_block },
        .mul1 => .{ .config = fixture_config_mul1, .block = fixture_block_mul1 },
    };
}

test "turboexl3_hy4f config: claims an mcg or mul1 exllamav3 block on a Hy4-flash pack by marker and reads its codebook and routed geometry; declines every other block or model" {
    const hy4: Hy4 = .{ .layers = 42, .routed_hidden = 1536, .inter = 1536, .experts = 512, .top_k = 16, .swiglu_limit = 10 };
    for ([_]Codebook{ .mcg, .mul1 }) |cb| {
        const fx = fixtureOf(cb);
        try testing.expectEqual(abi.Claim.by_marker, claims(.of(fx.block), .of(fx.config)));
        try testing.expectEqual(Pack{ .codebook = cb, .hy4 = hy4 }, try checkPack(fx.block, fx.config));
    }
    try testing.expectEqual(@as(?Codebook, .mul1), codebookOf("{\"quant_method\": \"exl3\", \"codebook\": \"mul1\"}"));
    const mul2 = "{\"quant_method\": \"exl3\", \"codebook\": \"mul2\"}";
    const other = "{\"model_type\": \"inkling2\", \"text_config\": {}}";
    for ([_][2][]const u8{
        .{ mul2, fixture_config },
        .{ "{\"quant_method\": \"exl3\"}", fixture_config },
        .{ "{\"quant_method\": \"fp8\", \"codebook\": \"mcg\"}", fixture_config },
        .{ "{\"quant_method\": \"fp8\", \"codebook\": \"mul1\"}", fixture_config_mul1 },
        .{ "{", fixture_config },
        .{ fixture_block, other },
        .{ fixture_block, "{" },
        .{ fixture_block, "[]" },
    }) |c| try testing.expectEqual(abi.Claim.no, claims(.of(c[0]), .of(c[1])));
}

test "turboexl3_hy4f config: a claimed pack it cannot serve is refused by name; a layer's rate is one n turboexl3 admits" {
    const fixture = @import("mlx_serve").sdk.fixture;
    const none: fixture.MemDir = .{ .files = &.{} };
    const nd = none.packDir();
    try testing.expect(validate(.of(fixture_block), .of(fixture_config), &nd).isOk());
    const bare = "{\"model_type\": \"hy_v4_flash\", \"text_config\": {}}";
    try testing.expectEqual(abi.Claim.by_marker, claims(.of(fixture_block), .of(bare)));
    try testing.expectEqualStrings("turboexl3_hy4f: Hy4SwigluLimit", validate(.of(fixture_block), .of(bare), &nd).why.slice());
    const frac = "{\"model_type\": \"hy_v4_flash\", \"text_config\": {\"swiglu_limit\": 10.5}}";
    try testing.expectEqualStrings("turboexl3_hy4f: Hy4SwigluLimit", validate(.of(fixture_block), .of(frac), &nd).why.slice());
    const lim = "{\"model_type\": \"hy_v4_flash\", \"text_config\": {\"swiglu_limit\": 10}}";
    try testing.expectEqualStrings("turboexl3_hy4f: Hy4ConfigField", validate(.of(fixture_block), .of(lim), &nd).why.slice());
    try testing.expect(validate(.of(fixture_block_mul1), .of(fixture_config_mul1), &nd).isOk());
    try testing.expectEqualStrings("turboexl3_hy4f: Exl3CodebookUnsupported", validate(.of("{\"quant_method\": \"exl3\", \"codebook\": \"mul2\"}"), .of(fixture_config), &nd).why.slice());
    try testing.expectEqual(@as(?u32, 16), layerRate(.{ 16, 16, 16 }));
    try testing.expectEqual(@as(?u32, 32), layerRate(.{ 32, 32, 32 }));
    try testing.expectEqual(@as(?u32, 64), layerRate(.{ 64, 64, 64 }));
    try testing.expectEqual(@as(?u32, 128), layerRate(.{ 128, 128, 128 }));
    try testing.expectEqual(@as(?u32, 40), layerRate(.{ 40, 40, 40 })); // K2.5, turboderp's sc_2.50bpw routed experts
    try testing.expectEqual(@as(?u32, 36), layerRate(.{ 36, 36, 36 })); // K2.25
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 32, 32, 48 }));
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 40, 40, 32 }));
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 49, 49, 49 })); // odd: a tile short of a whole word
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 14, 14, 14 }));
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 130, 130, 130 }));
    try testing.expectEqual(@as(?u32, null), layerRate(.{ 0, 0, 0 }));
}

test "turboexl3_hy4f config: TURBOEXL3_HY4F_DEC_T1S unset or 1 is on; 0 is off; anything else is refused" {
    try testing.expect(try t1sOf(null));
    try testing.expect(try t1sOf("1"));
    try testing.expect(!try t1sOf("0"));
    for ([_][]const u8{ "", "x", "16", "on", "0 " }) |bad| try testing.expectError(error.BadT1s, t1sOf(bad));
}

test "turboexl3_hy4f config: TURBOEXL3_HY4F_PF_T1S unset is 2 (on by default); 0 is off; 1 and 2 are its variants; anything else (3 included) is refused" {
    try testing.expectEqual(@as(u8, 2), try pfT1sOf(null));
    try testing.expectEqual(@as(u8, 0), try pfT1sOf("0"));
    try testing.expectEqual(@as(u8, 1), try pfT1sOf("1"));
    try testing.expectEqual(@as(u8, 2), try pfT1sOf("2"));
    for ([_][]const u8{ "", "3", "x", "on", "1 " }) |bad| try testing.expectError(error.BadPfT1s, pfT1sOf(bad));
}
