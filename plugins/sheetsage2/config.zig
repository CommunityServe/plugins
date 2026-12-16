//! SheetSage2 claims, caps, request parsing, config parsing and memory bills: MLX-free (discovery and admission run
//! them with no device).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const model_types = [_][]const u8{"sheetsage2"};

pub const claims = kit.sdk.mediaClaimsByType(&model_types);

pub const required_file = "model.safetensors";
pub const modality: abi.Modality = .decision;

/// Maximum decoded WAV payload accepted per request (64 MiB ~ 6 min of 48 kHz 24-bit stereo).
pub const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_AUDIO_B64_BYTES: usize = (MAX_AUDIO_BYTES / 3 + 2) * 4;
pub const MAX_DURATION_SECONDS: f64 = 600.0;

/// MERT-v2-FullSong bf16 resident weight estimate when loaded from sibling `m-a-p/MERT-v2-FullSong`.
const MERT2_BF16_BYTES: u64 = 1_300_000_000;
/// Peak activation + KV cache upper bound for one 300 s transcription window at full width.
const FULL_WINDOW_PEAK_BYTES: u64 = 512 * 1024 * 1024;

/// Parsed checkpoint geometry from `config.json` (both published `m-a-p/SheetSage2` and tiny fixtures).
pub const ModelConfig = struct {
    // BART decoder
    vocab_size: u32 = 31678,
    hidden_size: u32 = 512,
    intermediate_size: u32 = 2048,
    decoder_layers: u32 = 6,
    num_attention_heads: u32 = 8,
    max_output_seq_len: u32 = 5120,
    lora_alpha: f32 = 128.0,
    lora_rank: f32 = 64.0,

    // MERT-v2-FullSong encoder (`backbone_config`)
    enc_hidden_size: u32 = 1024,
    enc_intermediate_size: u32 = 4096,
    enc_num_hidden_layers: u32 = 24,
    enc_num_attention_heads: u32 = 16,
    conv_depthwise_kernel_size: u32 = 31,
    layer_norm_eps: f32 = 1e-5,
    subsampling_layer_norm_eps: f32 = 1e-6,
    rotary_embedding_base: f32 = 10000.0,
    subsampling_channels: [3]u32 = .{ 128, 512, 1024 },
    subsampling_depths: [3]u32 = .{ 3, 4, 5 },

    pub fn parse(a: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, a, json_bytes, .{}) catch return error.InvalidConfig;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;
        const root = parsed.value.object;

        var cfg: ModelConfig = .{};
        if (root.get("vocab_size")) |v| cfg.vocab_size = try readU32(v, 31678, 65536);
        if (root.get("hidden_size")) |v| cfg.hidden_size = try readU32(v, 8, 4096);
        if (root.get("intermediate_size")) |v| cfg.intermediate_size = try readU32(v, 8, 16384);
        if (root.get("decoder_layers")) |v| cfg.decoder_layers = try readU32(v, 1, 32);
        if (root.get("num_attention_heads")) |v| cfg.num_attention_heads = try readU32(v, 1, 64);
        if (root.get("max_output_seq_len")) |v| cfg.max_output_seq_len = try readU32(v, 16, 16384);
        if (root.get("lora_alpha")) |v| cfg.lora_alpha = try readF32(v, 0.0, 4096.0);
        if (root.get("lora_rank")) |v| cfg.lora_rank = try readF32(v, 1.0, 1024.0);

        if (root.get("backbone_config")) |bv| {
            if (bv != .object) return error.InvalidConfig;
            const bc = bv.object;
            if (bc.get("hidden_size")) |v| cfg.enc_hidden_size = try readU32(v, 8, 4096);
            if (bc.get("intermediate_size")) |v| cfg.enc_intermediate_size = try readU32(v, 8, 16384);
            if (bc.get("num_hidden_layers")) |v| cfg.enc_num_hidden_layers = try readU32(v, 1, 64);
            if (bc.get("num_attention_heads")) |v| cfg.enc_num_attention_heads = try readU32(v, 1, 64);
            if (bc.get("conv_depthwise_kernel_size")) |v| cfg.conv_depthwise_kernel_size = try readU32(v, 1, 127);
            if (bc.get("layer_norm_eps")) |v| cfg.layer_norm_eps = try readF32(v, 1e-12, 1.0);
            if (bc.get("subsampling_layer_norm_eps")) |v| cfg.subsampling_layer_norm_eps = try readF32(v, 1e-12, 1.0);
            if (bc.get("rotary_embedding_base")) |v| cfg.rotary_embedding_base = try readF32(v, 10.0, 1e8);
            if (bc.get("subsampling_channels")) |v| cfg.subsampling_channels = try readU32Triple(v, 8, 4096);
            if (bc.get("subsampling_depths")) |v| cfg.subsampling_depths = try readU32Triple(v, 1, 16);
        }

        if (cfg.hidden_size % cfg.num_attention_heads != 0) return error.InvalidConfig;
        if (cfg.enc_hidden_size % cfg.enc_num_attention_heads != 0) return error.InvalidConfig;
        if (cfg.conv_depthwise_kernel_size % 2 == 0) return error.InvalidConfig;
        if (cfg.subsampling_channels[2] != cfg.enc_hidden_size) return error.InvalidConfig;
        return cfg;
    }

    fn readU32(v: std.json.Value, lo: u32, hi: u32) !u32 {
        if (v != .integer or v.integer < lo or v.integer > hi) return error.InvalidConfig;
        return @intCast(v.integer);
    }

    fn readF32(v: std.json.Value, lo: f32, hi: f32) !f32 {
        const f: f64 = switch (v) {
            .float => |x| x,
            .integer => |x| @floatFromInt(x),
            else => return error.InvalidConfig,
        };
        if (!std.math.isFinite(f) or f < lo or f > hi) return error.InvalidConfig;
        return @floatCast(f);
    }

    fn readU32Triple(v: std.json.Value, lo: u32, hi: u32) ![3]u32 {
        if (v != .array or v.array.items.len != 3) return error.InvalidConfig;
        return .{
            try readU32(v.array.items[0], lo, hi),
            try readU32(v.array.items[1], lo, hi),
            try readU32(v.array.items[2], lo, hi),
        };
    }
};

/// A transcription request body, bounds-checked before any decode or MLX work.
pub const Body = struct {
    audio: []const u8,
    melody_only: bool = false,

    pub const ParseResult = union(enum) {
        ok: Body,
        bad: []const u8,
    };

    /// Parses `json_bytes` using `a` (caller frees `parsed` via `std.json.Parsed` or an arena).
    pub fn parse(a: std.mem.Allocator, json_bytes: []const u8) ParseResult {
        const parsed = std.json.parseFromSlice(std.json.Value, a, json_bytes, .{}) catch
            return .{ .bad = "invalid JSON body" };
        if (parsed.value != .object) return .{ .bad = "request body must be a JSON object" };
        const obj = parsed.value.object;

        const audio_val = obj.get("audio") orelse return .{ .bad = "missing 'audio' (base64-encoded WAV)" };
        if (audio_val != .string) return .{ .bad = "'audio' must be a base64-encoded WAV string" };
        const audio = std.mem.trim(u8, audio_val.string, " \t\r\n");
        if (audio.len == 0) return .{ .bad = "empty 'audio'" };
        if (audio.len > MAX_AUDIO_B64_BYTES) return .{ .bad = "'audio' exceeds the 64 MiB WAV limit" };

        var melody_only = false;
        if (obj.get("melody_only")) |mv| {
            if (mv != .bool) return .{ .bad = "'melody_only' must be a boolean" };
            melody_only = mv.bool;
        }

        return .{ .ok = .{ .audio = audio, .melody_only = melody_only } };
    }
};

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

/// Resident weight upper bound: SheetSage2 + MERT-v2-FullSong (in-pack `mert2/` or published sibling estimate).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    const ss = dir.fileBytes(required_file);
    const in_pack_mert = dir.fileBytes("mert2/model.safetensors");
    if (in_pack_mert > 0) return ss + in_pack_mert;
    return ss + MERT2_BF16_BYTES;
}

/// Per-request activation + KV cache peak for one 300 s window.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = m;
    _ = body;
    // Tiny conformance fixtures carry an in-pack `mert2/model.safetensors` under 16 MiB.
    const in_pack_mert = dir.fileBytes("mert2/model.safetensors");
    if (in_pack_mert > 0 and in_pack_mert < 16 * 1024 * 1024) return 32 * 1024 * 1024;
    return FULL_WINDOW_PEAK_BYTES;
}

// ── tests ──

const testing = std.testing;

test "sheetsage2 config: claims sheetsage2 and leaves other types unclaimed" {
    const dir: abi.PackDir = undefined;
    try testing.expectEqual(abi.Claim.by_type, claims(.of("sheetsage2"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.of("mert2"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.of("acemusic"), &dir));
    try testing.expectEqual(abi.Claim.no, claims(.of("qwen3"), &dir));
}

test "sheetsage2 config: ModelConfig parses published geometry and refuses malformed values" {
    const full_json =
        \\{"model_type":"sheetsage2","vocab_size":31678,"hidden_size":512,"intermediate_size":2048,
        \\"decoder_layers":6,"num_attention_heads":8,"max_output_seq_len":5120,"lora_alpha":128.0,"lora_rank":64,
        \\"backbone_config":{"hidden_size":1024,"intermediate_size":4096,"num_hidden_layers":24,"num_attention_heads":16,
        \\"conv_depthwise_kernel_size":31,"subsampling_channels":[128,512,1024],"subsampling_depths":[3,4,5]}}
    ;
    const cfg = try ModelConfig.parse(testing.allocator, full_json);
    try testing.expectEqual(@as(u32, 31678), cfg.vocab_size);
    try testing.expectEqual(@as(u32, 512), cfg.hidden_size);
    try testing.expectEqual(@as(u32, 6), cfg.decoder_layers);
    try testing.expectEqual(@as(u32, 24), cfg.enc_num_hidden_layers);
    try testing.expectEqual(@as(u32, 1024), cfg.subsampling_channels[2]);

    // Bad cases: indivisible heads, even conv kernel, mismatched final subsampling channel.
    try testing.expectError(error.InvalidConfig, ModelConfig.parse(testing.allocator, "{\"hidden_size\":512,\"num_attention_heads\":7}"));
    try testing.expectError(error.InvalidConfig, ModelConfig.parse(testing.allocator, "{\"backbone_config\":{\"conv_depthwise_kernel_size\":30}}"));
    try testing.expectError(error.InvalidConfig, ModelConfig.parse(testing.allocator, "{\"backbone_config\":{\"hidden_size\":1024,\"subsampling_channels\":[128,256,512]}}"));
}

test "sheetsage2 config: Body.parse validates fields by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    inline for (.{
        .{ "{", "invalid JSON body" },
        .{ "[]", "request body must be a JSON object" },
        .{ "{}", "missing 'audio' (base64-encoded WAV)" },
        .{ "{\"audio\":123}", "'audio' must be a base64-encoded WAV string" },
        .{ "{\"audio\":\"   \"}", "empty 'audio'" },
        .{ "{\"audio\":\"AAAA\",\"melody_only\":\"yes\"}", "'melody_only' must be a boolean" },
    }) |c| {
        try testing.expectEqualStrings(c[1], Body.parse(a, c[0]).bad);
    }

    const ok = Body.parse(a, "{\"audio\":\"UklGRg==\",\"melody_only\":true}").ok;
    try testing.expectEqualStrings("UklGRg==", ok.audio);
    try testing.expect(ok.melody_only);
}
