//! Torchcast's claim, caps and bills, MLX-free: a qwen3_5 pack told from a chat model by `decision_config.json` naming
//! the "jev_render_v3" prompt read with full attention both ways. A marker claim outranks qwen3_5's type claim.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;

pub const model_types = [_][]const u8{"torchcast"};

pub fn claims(model_type: abi.Str, dir: *const abi.PackDir) callconv(.c) abi.Claim {
    _ = model_type;
    if (!dir.has("decision_config.json")) return .no;
    var buf: [64 * 1024]u8 = undefined;
    var why: abi.Verdict = .{};
    const text = dir.readFile("decision_config.json", &buf, &why) orelse return .no;
    return if (isTorchcast(text)) .by_marker else .no;
}

/// `prompt_format` "jev_render_v3" and `attention_mode` "noncausal_full_attention" (`model.py` refuses any other).
pub fn isTorchcast(json: []const u8) bool {
    const C = struct {
        var buf: [256 * 1024]u8 = undefined;
    };
    var fba = std.heap.FixedBufferAllocator.init(&C.buf);
    const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), json, .{}) catch return false;
    if (v != .object) return false;
    return stringIs(v.object, "prompt_format", "jev_render_v3") and stringIs(v.object, "attention_mode", "noncausal_full_attention");
}

fn stringIs(o: std.json.ObjectMap, key: []const u8, want: []const u8) bool {
    const x = o.get(key) orelse return false;
    return x == .string and std.mem.eql(u8, x.string, want);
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

test "torchcast config: claimed by the prompt format and full attention together, not by either alone" {
    try testing.expect(isTorchcast("{\"prompt_format\":\"jev_render_v3\",\"attention_mode\":\"noncausal_full_attention\"}"));
    try testing.expect(!isTorchcast("{\"prompt_format\":\"jev_render_v3\"}"));
    try testing.expect(!isTorchcast("{\"prompt_format\":\"jev_render_v4\",\"attention_mode\":\"noncausal_full_attention\"}"));
    try testing.expect(!isTorchcast("{\"prompt_attention\":\"bidirectional\"}"));
    try testing.expect(!isTorchcast("{"));
}

test "torchcast config: a request is billed by its body, capped at the prompt limit" {
    const dir: abi.PackDir = undefined;
    try testing.expectEqual(@as(u64, (10 + 512) * bytes_per_token), billRequest(&dir, &.{}, .of("0123456789")));
}
