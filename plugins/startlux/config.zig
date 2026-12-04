//! StartLux's claim, caps and bills, MLX-free: a qwen3_5 pack told from a chat model by `decision_config.json` with a
//! bidirectional prompt (an Instant pack; an AutoThink pack is causal and stays a chat model). A marker claim outranks
//! qwen3_5's type claim.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const model_types = [_][]const u8{"startlux"};

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = model_type;
    return if (isInstant(dir)) .by_marker else .no;
}

/// `decision_config.json` present, no other `prompt_format` (Torchcast's has its own plugin), and the prompt read
/// both ways: its `prompt_attention`, else `config.json`'s `jev_prompt_attention` (the key the training pipeline writes).
pub fn isInstant(dir: *const abi.PackDir) bool {
    if (!dir.has("decision_config.json")) return false;
    var buf: [64 * 1024]u8 = undefined;
    var why: abi.Verdict = .{};
    if (dir.readFile("decision_config.json", &buf, &why)) |text| {
        if (attentionIn(text, "prompt_attention")) |mode| return std.mem.eql(u8, mode, "bidirectional");
        if (attentionIn(text, "prompt_format") != null) return false;
    }
    const cfg = dir.readFile("config.json", &buf, &why) orelse return false;
    const mode = attentionIn(cfg, "jev_prompt_attention") orelse return false;
    return std.mem.eql(u8, mode, "bidirectional");
}

/// The string at top-level `key` of a JSON object, or null; the value is one of a few short words, so the parse runs
/// in a fixed buffer.
fn attentionIn(json: []const u8, comptime key: []const u8) ?[]const u8 {
    const C = struct {
        var buf: [256 * 1024]u8 = undefined;
    };
    var fba = std.heap.FixedBufferAllocator.init(&C.buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), json, .{}) catch return null;
    if (v != .object) return null;
    const x = v.object.get(key) orelse return null;
    if (x != .string) return null;
    if (std.mem.eql(u8, x.string, "bidirectional")) return "bidirectional";
    if (std.mem.eql(u8, x.string, "causal")) return "causal";
    return "other";
}

pub fn caps(dir: *const abi.PackDir, out: *abi.MediaCaps) callconv(.c) void {
    _ = dir;
    out.* = .{};
}

/// The weights as stored (every `.safetensors` at the pack's root).
pub fn billLoad(dir: *const abi.PackDir, m: *const abi.Machine) callconv(.c) u64 {
    _ = m;
    var buf: [16 * 1024]u8 = undefined;
    var it = dir.entries("", &buf) orelse return 0;
    var total: u64 = 0;
    while (it.next()) |name| {
        if (std.mem.endsWith(u8, name, ".safetensors")) total += dir.fileBytes(name);
    }
    return total;
}

/// Bytes per prompt token of one forward: the hidden rows a layer keeps alive (residual, norms, q/k/v and gate, the
/// MLP's two intermediate rows) in bf16, with room for the attention's own buffers.
pub const bytes_per_token: u64 = 256 * 1024;

/// One prompt at a time runs, the longest at most every byte of the body plus the fixed frame (a token is at least a
/// byte), capped by the host's prompt limit.
pub fn billRequest(dir: *const abi.PackDir, m: *const abi.Machine, body: abi.Str) callconv(.c) u64 {
    _ = .{ dir, m };
    const tokens: u64 = @min(body.slice().len + 512, 32 * 1024 + 512);
    return tokens * bytes_per_token;
}

// ── tests ──

const testing = std.testing;

test {
    _ = @import("decide.zig");
}

test "startlux config: the attention word is read from the key it names, anything else is not bidirectional" {
    try testing.expectEqualStrings("bidirectional", attentionIn("{\"prompt_attention\":\"bidirectional\"}", "prompt_attention").?);
    try testing.expectEqualStrings("causal", attentionIn("{\"jev_prompt_attention\":\"causal\"}", "jev_prompt_attention").?);
    try testing.expect(attentionIn("{\"prompt_attention\":1}", "prompt_attention") == null);
    try testing.expect(attentionIn("{", "prompt_attention") == null);
    try testing.expectEqualStrings("other", attentionIn("{\"prompt_attention\":\"both\"}", "prompt_attention").?);
}

test "startlux config: a request is billed by its body, capped at the prompt limit" {
    const dir: abi.PackDir = undefined;
    try testing.expectEqual(@as(u64, (10 + 512) * bytes_per_token), billRequest(&dir, &.{}, .of("0123456789")));
}
