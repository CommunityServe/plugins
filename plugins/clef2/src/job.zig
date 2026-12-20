//! copied_from: src/sdk/decision/job.zig@d6aeb8e6
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.media;
const json = kit.decision.json;
const mlx = kit.mlx;
const Verdict = abi.Verdict;

pub fn maxLength(value: ?std.json.Value, ceiling: usize) !usize {
    const v = value orelse return @min(16384, ceiling);
    // Decision JSON preserves numeric literals as text.
    if (v != .number_string) return error.BadMaxLength;
    const n = std.fmt.parseInt(usize, v.number_string, 10) catch return error.BadMaxLength;
    if (n == 0 or n > ceiling) return error.BadMaxLength;
    return n;
}

/// The request bounds in force, from `LoadCtx.settings_json` (`MLX_SERVE_LAYA_MAX_QUESTIONS` /
/// `_MAX_INPUT_TOKENS` on the host); a missing or non-positive value keeps the default.
pub const Limits = struct {
    max_questions: usize = 64,
    max_input_tokens: usize = 32 * 1024,

    pub fn parse(settings_json: []const u8) Limits {
        var l: Limits = .{};
        var buf: [1024]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&buf);
        const v = std.json.parseFromSliceLeaky(std.json.Value, fba.allocator(), settings_json, .{}) catch return l;
        if (v != .object) return l;
        inline for (.{ "max_questions", "max_input_tokens" }) |k| if (v.object.get(k)) |x| {
            if (x == .integer and x.integer > 0) @field(l, k) = @intCast(x.integer);
        };
        return l;
    }
};

/// `{"state": <string|object|array>, "questions": {id: {...}}, ...}`; `parsed` owns the values.
pub const Body = struct {
    parsed: std.json.Parsed(std.json.Value),
    state: std.json.Value,
    questions: std.json.Value,

    pub fn deinit(self: *Body) void {
        self.parsed.deinit();
    }

    pub fn get(self: *const Body, key: []const u8) ?std.json.Value {
        return self.parsed.value.object.get(key);
    }
};

/// `pre` checks a backend's own field before the shared ones (Clef's `truncate`), as the endpoint always has.
pub fn parse(a: std.mem.Allocator, body: []const u8, comptime pre: ?fn (std.json.ObjectMap) ?Verdict) union(enum) { ok: Body, bad: Verdict } {
    json.checkJsonDepth(body) catch |err| return .{ .bad = Verdict.named(.unsupported, json.errorMessage(err).?) };
    var parsed = json.parseRequestJson(a, body) catch return .{ .bad = Verdict.refuse(.unsupported, "request body is not valid JSON") };
    if (parsed.value != .object) {
        parsed.deinit();
        return .{ .bad = Verdict.refuse(.unsupported, "request body must be a JSON object") };
    }
    const obj = parsed.value.object;
    if (pre) |f| if (f(obj)) |v| {
        parsed.deinit();
        return .{ .bad = v };
    };
    const state = obj.get("state") orelse {
        parsed.deinit();
        return .{ .bad = Verdict.refuse(.unsupported, "missing 'state'") };
    };
    const questions = obj.get("questions") orelse {
        parsed.deinit();
        return .{ .bad = Verdict.refuse(.unsupported, "missing 'questions'") };
    };
    return .{ .ok = .{ .parsed = parsed, .state = state, .questions = questions } };
}

/// The refusal for a failed parse or predict: the limits in force, then the backend's named errors, else the failure.
pub fn refusal(req: *const abi.Request, l: Limits, err: anyerror, comptime errorMessage: fn (anyerror) ?[]const u8) Verdict {
    return switch (err) {
        error.TooManyQuestions => req.refuseFmt(.unsupported, "too many questions in one request (MLX_SERVE_LAYA_MAX_QUESTIONS)", "too many questions in one request (limit {d}, MLX_SERVE_LAYA_MAX_QUESTIONS)", .{l.max_questions}),
        error.TooManyInputTokens => req.refuseFmt(.unsupported, "the questions total too many input tokens (MLX_SERVE_LAYA_MAX_INPUT_TOKENS); split them over several requests", "the questions total more than {d} input tokens (MLX_SERVE_LAYA_MAX_INPUT_TOKENS); split them over several requests", .{l.max_input_tokens}),
        else => if (errorMessage(err)) |m| Verdict.named(.unsupported, m) else Verdict.refuse(if (err == error.OutOfMemory or mlx.gpuContextLost()) .busy else .failed, "decision forward failed"),
    };
}

const testing = std.testing;

test "decision job: the body's shape is refused by name before any engine runs; the limits name their values" {
    inline for (.{
        .{ "[1]", "request body must be a JSON object" },
        .{ "{\"questions\":{}}", "missing 'state'" },
        .{ "{\"state\":\"s\"}", "missing 'questions'" },
        .{ "{", "request body is not valid JSON" },
    }) |c| try testing.expectEqualStrings(c[1], parse(testing.allocator, c[0], null).bad.why.slice());

    var buf: [256]u8 = undefined;
    var len: usize = 0;
    const req: abi.Request = .{ .body = .{}, .message = .{ .ptr = &buf, .cap = buf.len, .len = &len } };
    const l = Limits.parse("{\"max_questions\":3,\"max_input_tokens\":0,\"batch_window_us\":0}");
    try testing.expectEqual(@as(usize, 32 * 1024), l.max_input_tokens);
    _ = refusal(&req, l, error.TooManyQuestions, json.errorMessage);
    try testing.expectEqualStrings("too many questions in one request (limit 3, MLX_SERVE_LAYA_MAX_QUESTIONS)", buf[0..len]);
    _ = refusal(&req, l, error.TooManyInputTokens, json.errorMessage);
    try testing.expectEqualStrings("the questions total more than 32768 input tokens (MLX_SERVE_LAYA_MAX_INPUT_TOKENS); split them over several requests", buf[0..len]);
    try testing.expectEqualStrings(json.errorMessage(error.NestingTooDeep).?, refusal(&req, l, error.NestingTooDeep, json.errorMessage).why.slice());
    try testing.expectEqual(Verdict.Code.failed, refusal(&req, l, error.Unexpected, json.errorMessage).code);
}

test "clef2: max_length can exceed the default but must fit the server limit" {
    const t = std.testing;
    try t.expectEqual(16384, try maxLength(null, 32768));
    try t.expectEqual(1024, try maxLength(null, 1024));
    try t.expectEqual(24576, try maxLength(.{ .number_string = "24576" }, 32768));
    try t.expectEqual(32768, try maxLength(.{ .number_string = "32768" }, 32768));
}

test "clef2: max_length rejects non-integers and values outside the range" {
    for ([_][]const u8{ "0", "-1", "3.5", "1e2", "4097", "18446744073709551616" }) |n|
        try std.testing.expectError(error.BadMaxLength, maxLength(.{ .number_string = n }, 4096));
    try std.testing.expectError(error.BadMaxLength, maxLength(.{ .string = "64" }, 4096));
    try std.testing.expectError(error.BadMaxLength, maxLength(.null, 4096));
}
