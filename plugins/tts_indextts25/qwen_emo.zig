//! Original Zig port of the Qwen emotion-output parser. The reference semantics and name tables are in
//! `mlx_indextts/qwen_emotion.py` (`EMOTION_ORDER`, `CN_TO_EN`, `EN_ALIASES`, `MELANCHOLIC_WORDS`,
//! `clamp_score`, `normalize_emotion_dict`, `parse_qwen_emotion_output`). The final total normalization is
//! `_normalize_emotion_total` in `mlx_indextts/runtime.py`. The loose-pair scanner reproduces the reference's
//! leftmost, non-overlapping lazy regular-expression matches without a regex dependency.

const std = @import("std");

pub const order = [8][]const u8{ "happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm" };
pub const system_prompt = "文本情感分类";
pub const eos_id: u32 = 151643;
pub const max_new_tokens: usize = 128;
/// The refusal bound. A prompt past it is refused by name, never truncated.
pub const max_prompt_tokens: usize = 1024;
/// The refusal for a pack that ships no classifier, the three files `config.qwen_emotion_files` names.
pub const no_model_message = "Qwen emotion ('auto_emotion', 'use_emo_text', 'emo_text' or 'emotion' \"auto-qwen\") needs a pack with qwen_emotion/config.json, model.safetensors and tokenizer.json";
/// The refusal for a prompt past `max_prompt_tokens`. `{d}` takes the limit.
pub const prompt_too_long_fmt = "'emo_text' or 'input' renders to more than {d} Qwen prompt tokens; shorten the classified text (the limit is {d} tokens)";

/// Renders the pack's chat template. The caller owns the returned slice.
pub fn renderPrompt(allocator: std.mem.Allocator, text: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "System: {s}<|endoftext|>\nHuman: {s}<|endoftext|>\nAssistant:", .{ system_prompt, text });
}

/// Parses model output and normalizes its total. The caller owns nothing.
pub fn parse(raw: []const u8, text_input: []const u8) [8]f32 {
    var weights: [8]f64 = @splat(0);
    const content = trimWhitespace(raw);
    if (content.len != 0) {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const allocator = arena.allocator();

        var candidate = content;
        if (std.mem.indexOfScalar(u8, content, '{')) |open| {
            if (std.mem.lastIndexOfScalar(u8, content, '}')) |close| {
                candidate = if (open <= close) content[open .. close + 1] else content[0..0];
            }
        }

        if (std.json.parseFromSlice(std.json.Value, allocator, candidate, .{
            .duplicate_field_behavior = .use_last,
        })) |parsed_value| {
            var parsed = parsed_value;
            defer parsed.deinit();
            if (parsed.value == .object) {
                var members = parsed.value.object.iterator();
                while (members.next()) |member| {
                    if (emotionIndex(cleanKey(member.key_ptr.*))) |index| {
                        weights[index] = clampScore(jsonNumber(member.value_ptr.*));
                    }
                }
            }
        } else |_| {
            loosePairs(allocator, content, &weights) catch return .{ 0, 0, 0, 0, 0, 0, 0, 1 };
        }
    }

    if (hasMelancholicWord(text_input)) std.mem.swap(f64, &weights[2], &weights[5]);
    var all_zero = true;
    for (weights) |weight| all_zero = all_zero and weight <= 0;
    if (all_zero) weights[7] = 1;
    return normalizeTotal(weights);
}

fn jsonNumber(value: std.json.Value) f64 {
    return switch (value) {
        .integer => |number| @floatFromInt(number),
        .float => |number| number,
        .number_string, .string => |string| std.fmt.parseFloat(f64, trimWhitespace(string)) catch 0,
        .bool => |boolean| if (boolean) 1 else 0,
        else => 0,
    };
}

fn clampScore(number: f64) f64 {
    if (std.math.isNan(number)) return 1.2;
    return @max(0, @min(1.2, number));
}

fn cleanKey(key: []const u8) []const u8 {
    const whitespace_stripped = trimWhitespace(key);
    const double_quote_stripped = std.mem.trim(u8, whitespace_stripped, "\"");
    return std.mem.trim(u8, double_quote_stripped, "'");
}

fn emotionIndex(key: []const u8) ?usize {
    const chinese = [8][]const u8{ "高兴", "愤怒", "悲伤", "恐惧", "反感", "低落", "惊讶", "自然" };
    for (chinese, 0..) |name, index| {
        if (std.mem.eql(u8, key, name)) return index;
    }
    const Alias = struct { name: []const u8, index: usize };
    const aliases = [_]Alias{
        .{ .name = "happy", .index = 0 },
        .{ .name = "joy", .index = 0 },
        .{ .name = "joyful", .index = 0 },
        .{ .name = "angry", .index = 1 },
        .{ .name = "anger", .index = 1 },
        .{ .name = "sad", .index = 2 },
        .{ .name = "sadness", .index = 2 },
        .{ .name = "afraid", .index = 3 },
        .{ .name = "fear", .index = 3 },
        .{ .name = "fearful", .index = 3 },
        .{ .name = "disgusted", .index = 4 },
        .{ .name = "disgust", .index = 4 },
        .{ .name = "melancholic", .index = 5 },
        .{ .name = "melancholy", .index = 5 },
        .{ .name = "depressed", .index = 5 },
        .{ .name = "surprised", .index = 6 },
        .{ .name = "surprise", .index = 6 },
        .{ .name = "calm", .index = 7 },
        .{ .name = "neutral", .index = 7 },
        .{ .name = "natural", .index = 7 },
    };
    for (aliases) |alias| {
        if (std.ascii.eqlIgnoreCase(key, alias.name)) return alias.index;
    }
    return null;
}

fn hasMelancholicWord(text: []const u8) bool {
    if (std.mem.indexOf(u8, text, "低落") != null) return true;
    const words = [_][]const u8{ "melancholy", "melancholic", "depression", "depressed", "gloomy" };
    for (words) |word| {
        if (std.ascii.findIgnoreCase(text, word) != null) return true;
    }
    return false;
}

fn normalizeTotal(weights: [8]f64) [8]f32 {
    var total: f64 = 0;
    for (weights) |weight| total += @max(0, weight);
    if (total <= 0) return .{ 0, 0, 0, 0, 0, 0, 0, 1 };

    var normalized: [8]f32 = undefined;
    for (weights, 0..) |weight, index| normalized[index] = round4(@max(0, weight) / total);
    return normalized;
}

fn round4(value: f64) f32 {
    var buffer: [128]u8 = undefined;
    const formatted = std.fmt.bufPrint(&buffer, "{d:.4}", .{value}) catch unreachable;
    return @floatCast(std.fmt.parseFloat(f64, formatted) catch unreachable);
}

const Pair = struct { key: []const u8, value: f64 };

fn loosePairs(allocator: std.mem.Allocator, content: []const u8, weights: *[8]f64) !void {
    // A dictionary keeps a key's first position and replaces its value on later pairs (qwen_emotion.py `parse_qwen_emotion_output`).
    var pairs: std.ArrayList(Pair) = .empty;
    var position: usize = 0;
    while (nextLooseMatch(content, position)) |match| {
        const key = trimWhitespace(match.key);
        var replaced = false;
        for (pairs.items) |*pair| {
            if (std.mem.eql(u8, pair.key, key)) {
                pair.value = match.value;
                replaced = true;
                break;
            }
        }
        if (!replaced) try pairs.append(allocator, .{ .key = key, .value = match.value });
        position = match.end;
    }
    for (pairs.items) |pair| {
        if (emotionIndex(cleanKey(pair.key))) |index| weights[index] = clampScore(pair.value);
    }
}

const LooseMatch = struct { key: []const u8, value: f64, end: usize };

fn nextLooseMatch(content: []const u8, from: usize) ?LooseMatch {
    var start = from;
    while (start < content.len) : (start += characterLen(content[start..])) {
        if (!looseKeyCharacter(content[start..])) continue;
        var key_end = start + characterLen(content[start..]);
        while (true) {
            if (looseTail(content, key_end)) |tail| {
                return .{ .key = content[start..key_end], .value = tail.value, .end = tail.end };
            }
            if (key_end >= content.len or !looseKeyCharacter(content[key_end..])) break;
            key_end += characterLen(content[key_end..]);
        }
    }
    return null;
}

fn looseTail(content: []const u8, key_end: usize) ?struct { value: f64, end: usize } {
    var position = key_end;
    if (position < content.len and content[position] == '"') position += 1;
    while (position < content.len) {
        const width = whitespaceLen(content[position..]);
        if (width == 0) break;
        position += width;
    }
    if (position < content.len and content[position] == ':') {
        position += 1;
    } else if (std.mem.startsWith(u8, content[position..], "：")) {
        position += "：".len;
    } else {
        return null;
    }
    while (position < content.len) {
        const width = whitespaceLen(content[position..]);
        if (width == 0) break;
        position += width;
    }

    const number_start = position;
    if (position < content.len and (content[position] == '+' or content[position] == '-')) position += 1;
    const digits_start = position;
    while (position < content.len and std.ascii.isDigit(content[position])) position += 1;
    if (position == digits_start) return null;
    if (position < content.len and content[position] == '.') {
        const dot = position;
        position += 1;
        const fraction_start = position;
        while (position < content.len and std.ascii.isDigit(content[position])) position += 1;
        if (position == fraction_start) position = dot;
    }
    const value = std.fmt.parseFloat(f64, content[number_start..position]) catch return null;
    return .{ .value = value, .end = position };
}

fn looseKeyCharacter(remaining: []const u8) bool {
    return switch (remaining[0]) {
        '"', ':', ',', '{', '}', '\n' => false,
        else => !std.mem.startsWith(u8, remaining, "，") and !std.mem.startsWith(u8, remaining, "。"),
    };
}

fn characterLen(remaining: []const u8) usize {
    const width = std.unicode.utf8ByteSequenceLength(remaining[0]) catch return 1;
    return if (width <= remaining.len) width else 1;
}

fn trimWhitespace(text: []const u8) []const u8 {
    var start: usize = 0;
    while (start < text.len) {
        const width = whitespaceLen(text[start..]);
        if (width == 0) break;
        start += width;
    }
    var end = text.len;
    while (end > start) {
        var last = end - 1;
        while (last > start and (text[last] & 0xc0) == 0x80) last -= 1;
        const width = whitespaceLen(text[last..end]);
        if (width == 0 or last + width != end) break;
        end = last;
    }
    return text[start..end];
}

fn whitespaceLen(remaining: []const u8) usize {
    const width = characterLen(remaining);
    const codepoint = std.unicode.utf8Decode(remaining[0..width]) catch return 0;
    const whitespace = switch (codepoint) {
        0x09...0x0d, 0x1c...0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
    return if (whitespace) width else 0;
}

const ParseCase = struct { raw: []const u8, text: []const u8, expected: [8]f32 };

fn expectParse(case: ParseCase) !void {
    const actual = parse(case.raw, case.text);
    for (case.expected, actual) |expected, value| try std.testing.expectEqual(expected, value);
}

test "parse reference table" {
    const cases = [_]ParseCase{
        .{ .raw = "{\n    \"愤怒\":0.85,\n    \"高兴\":0.00,\n    \"恐惧\":0.05,\n    \"反感\":0.05,\n    \"悲伤\":0.02,\n    \"低落\":0.02,\n    \"惊讶\":0.01,\n    \"自然\":0.00\n}\n", .text = "你怎麼可以這樣對我！", .expected = .{ 0, 0.85, 0.02, 0.05, 0.05, 0.02, 0.01, 0 } },
        .{ .raw = "{\n    \"愤怒\":0.00,\n    \"高兴\":0.00,\n    \"恐惧\":0.00,\n    \"反感\":0.00,\n    \"低落\":0.00,\n    \"悲伤\":0.00,\n    \"惊讶\":0.00,\n    \"自然\":1.00\n}", .text = "x", .expected = .{ 0, 0, 0, 0, 0, 0, 0, 1 } },
        .{ .raw = "{\n    \"愤怒\" : 0.00,\n    \"高兴\" : 0.00,\n    \"恐惧\" : 0.00,\n    \"反感\" : 0.9500,\n    \"低落\" : 0.00,\n    \"悲伤\" : 0.00,\n    \"惊讶\" : 0.00,\n    \"自然\" : 0.0500\n}", .text = "這湯也太鹹了吧", .expected = .{ 0, 0, 0, 0, 0.95, 0, 0, 0.05 } },
        .{ .raw = "", .text = "任何文字", .expected = .{ 0, 0, 0, 0, 0, 0, 0, 1 } },
        .{ .raw = "Here is the result: {\"高兴\": 0.9, \"自然\": 0.1} done", .text = "今天天氣真好", .expected = .{ 0.9, 0, 0, 0, 0, 0, 0, 0.1 } },
        .{ .raw = "[1, 2, 3]", .text = "x", .expected = .{ 0, 0, 0, 0, 0, 0, 0, 1 } },
        .{ .raw = "{\"surprise\": 0.5, \"joy\": 0.5}", .text = "wow", .expected = .{ 0.5, 0, 0, 0, 0, 0, 0.5, 0 } },
        .{ .raw = "{\"高兴\": \"0.70\", \"自然\": \"0.30\"}", .text = "x", .expected = .{ 0.7, 0, 0, 0, 0, 0, 0, 0.3 } },
        .{ .raw = "{\"高兴\": 2.0, \"愤怒\": -1.0, \"自然\": 0.0}", .text = "x", .expected = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .raw = "{\"悲伤\": 0.8, \"低落\": 0.2}", .text = "我覺得很低落", .expected = .{ 0, 0, 0.2, 0, 0, 0.8, 0, 0 } },
        .{ .raw = "{\"sad\": 0.8, \"melancholic\": 0.2}", .text = "I feel melancholy today", .expected = .{ 0, 0, 0.2, 0, 0, 0.8, 0, 0 } },
        .{ .raw = "{\"悲伤\": 0.8, \"低落\": 0.2}", .text = "我家的狗走丟了", .expected = .{ 0, 0, 0.8, 0, 0, 0.2, 0, 0 } },
        .{ .raw = "{\"foo\": 0.9, \"bar\": 0.1}", .text = "x", .expected = .{ 0, 0, 0, 0, 0, 0, 0, 1 } },
        .{ .raw = "{\"高兴\": \"high\", \"自然\": 0.5}", .text = "x", .expected = .{ 0, 0, 0, 0, 0, 0, 0, 1 } },
        .{ .raw = "高兴：0.6，自然：0.4", .text = "x", .expected = .{ 0.6, 0, 0, 0, 0, 0, 0, 0.4 } },
        .{ .raw = "{\"高兴\": 0.6, \"自然\": 0.", .text = "x", .expected = .{ 1, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .raw = "{\"高兴\"：0.6, \"自然\"：0.4}", .text = "x", .expected = .{ 0.6, 0, 0, 0, 0, 0, 0, 0.4 } },
    };
    for (cases) |case| try expectParse(case);
}

test "renderPrompt reference table" {
    const cases = [_]struct { text: []const u8, expected: []const u8 }{
        .{ .text = "今天天氣真好，我們一起去散步吧。", .expected = "System: 文本情感分类<|endoftext|>\nHuman: 今天天氣真好，我們一起去散步吧。<|endoftext|>\nAssistant:" },
        .{ .text = "I can't believe it's already 2026! Let's go.", .expected = "System: 文本情感分类<|endoftext|>\nHuman: I can't believe it's already 2026! Let's go.<|endoftext|>\nAssistant:" },
        .{ .text = "", .expected = "System: 文本情感分类<|endoftext|>\nHuman: <|endoftext|>\nAssistant:" },
    };
    for (cases) |case| {
        const actual = try renderPrompt(std.testing.allocator, case.text);
        defer std.testing.allocator.free(actual);
        try std.testing.expectEqualStrings(case.expected, actual);
    }
}

test "first three oracle outputs" {
    const cases = [_]ParseCase{
        .{ .raw = "{\n    \"愤怒\":0.00,\n    \"高兴\":0.90,\n    \"恐惧\":0.00,\n    \"反感\":0.00,\n    \"低落\":0.00,\n    \"悲伤\":0.00,\n    \"惊讶\":0.05,\n    \"自然\":0.05\n}", .text = "今天天氣真好，我們一起去散步吧。", .expected = .{ 0.9, 0, 0, 0, 0, 0, 0.05, 0.05 } },
        .{ .raw = "{\n    \"愤怒\":0.85,\n    \"高兴\":0.00,\n    \"恐惧\":0.05,\n    \"反感\":0.05,\n    \"悲伤\":0.02,\n    \"低落\":0.02,\n    \"惊讶\":0.01,\n    \"自然\":0.00\n}\n", .text = "你怎麼可以這樣對我！", .expected = .{ 0, 0.85, 0.02, 0.05, 0.05, 0.02, 0.01, 0 } },
        .{ .raw = "{\n    \"愤怒\":0.01,\n    \"高兴\":0.00,\n    \"恐惧\":0.01,\n    \"反感\":0.01,\n    \"低落\":0.10,\n    \"悲伤\":0.85,\n    \"惊讶\":0.01,\n    \"自然\":0.01\n}", .text = "我家的狗昨天走丟了，找了整天都找不到。", .expected = .{ 0, 0.01, 0.85, 0.01, 0.01, 0.1, 0.01, 0.01 } },
    };
    for (cases) |case| try expectParse(case);
}

test "NaN follows reference clamping" {
    try expectParse(.{ .raw = "{\"happy\": \"nan\"}", .text = "x", .expected = .{ 1, 0, 0, 0, 0, 0, 0, 0 } });
}

test "duplicate keys keep the last value" {
    try expectParse(.{ .raw = "{\"happy\": 0.1, \"happy\": \"0.9\", \"calm\": 0.1}", .text = "x", .expected = .{ 0.9, 0, 0, 0, 0, 0, 0, 0.1 } });
    try expectParse(.{ .raw = "{\"happy\": 0.1, \"happy\": 0.9, \"calm\": 0.1", .text = "x", .expected = .{ 0.9, 0, 0, 0, 0, 0, 0, 0.1 } });
    try expectParse(.{ .raw = "{\"happy\": 0.1, \"joy\": 0.2, \"happy\": 0.3, \"calm\": 0.8}", .text = "x", .expected = .{ 0.2, 0, 0, 0, 0, 0, 0, 0.8 } });
    try expectParse(.{ .raw = "{\"happy\": 0.1, \"joy\": 0.2, \"happy\": 0.3, \"calm\": 0.8", .text = "x", .expected = .{ 0.2, 0, 0, 0, 0, 0, 0, 0.8 } });
}
