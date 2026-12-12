//! The plugin's request key tables, MLX-free. They list what the host consumes for any speech route and what
//! `step` reads. They also list the keys other engines serve that this one refuses by name, each with the pointer
//! that says why, and the lookups that decide which refusal a key gets.

const std = @import("std");
const abi = @import("mlx_serve").abi.media;

/// Keys this plugin must not refuse. The host consumes some of them for any speech route: routing, SSE, output
/// format and rate. The plugin reads the rest itself. `step` refuses any other key by name.
pub const consumed_keys = [_][]const u8{
    "model", "stream", "response_format", "speed", // host
    "input",            "text",               "ref_audio",          "language", // plugin
    "emotion",          "emo_alpha",          "use_random",         "emotion_ref_audio",
    "auto_emotion",     "use_emo_text",       "emo_text",           "temperature",
    "top_p",            "top_k",              "repetition_penalty", "diffusion_steps",
    "cfg_rate",         "duration_factor",    "max_mel_tokens",     "max_text_tokens_per_segment",
    "interval_silence", "text_normalization", "seed",
};

/// A key other engines serve that this plugin does not. `step` refuses it by name with the pointer that says why.
pub const not_ours = [_]struct { key: []const u8, pointer: []const u8 }{
    .{ .key = "voice", .pointer = "IndexTTS-2.5 has no speaker slots" },
    .{ .key = "instructions", .pointer = "IndexTTS-2.5 takes no voice-design instructions" },
    .{ .key = "instruction", .pointer = "IndexTTS-2.5 takes no voice-design instructions" },
    .{ .key = "ref_text", .pointer = "the speaker cache carries the reference; no transcript is read" },
    .{ .key = "max_frames", .pointer = "IndexTTS-2.5 budgets codes with 'max_mel_tokens'" },
    .{ .key = "use_gpt_latent", .pointer = "not supported (reference default is false)" },
};

/// The field that selects Qwen text-to-emotion, or null when the request selects none. A boolean flag selects it
/// only when it is true, and `emo_text` is itself a trigger. Both the request parser and the request bill use this
/// one rule.
pub fn qwenTrigger(o: std.json.ObjectMap) ?[]const u8 {
    for ([_][]const u8{ "auto_emotion", "use_emo_text" }) |key| {
        if (o.get(key)) |value| if (value == .bool and value.bool) return key;
    }
    if (o.get("emo_text")) |value| if (value == .string) return "emo_text";
    if (o.get("emotion")) |value| {
        if (value == .string and std.ascii.eqlIgnoreCase(value.string, "auto-qwen")) return "emotion";
    }
    return null;
}

pub fn keyPointer(k: []const u8) ?[]const u8 {
    for (not_ours) |n| if (std.mem.eql(u8, k, n.key)) return n.pointer;
    return null;
}

pub fn knownKey(k: []const u8) bool {
    for (consumed_keys) |c| if (std.mem.eql(u8, k, c)) return true;
    return false;
}

const testing = std.testing;

test "request keys: a not-ours key names itself and points at the reason" {
    var buf: [512]u8 = undefined;
    var len: usize = 0;
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const v = req.refuseFmt(
        .unsupported,
        "indextts25 does not know this field",
        "'{s}' is not supported by indextts25 ({s})",
        .{ "voice", keyPointer("voice").? },
    );
    try testing.expectEqualStrings("'voice' is not supported by indextts25 (IndexTTS-2.5 has no speaker slots)", buf[0..len]);
    try testing.expect(v.code == .unsupported);
    try testing.expect(keyPointer("voice") != null);
    try testing.expect(keyPointer("input") == null);
    for ([_][]const u8{ "auto_emotion", "use_emo_text", "emo_text" }) |key| {
        try testing.expect(knownKey(key));
        try testing.expect(keyPointer(key) == null);
    }
    try testing.expect(knownKey("max_mel_tokens") and !knownKey("max_frames"));
}
