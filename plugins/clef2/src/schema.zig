//! copied_from: src/plugins/clef/clef.zig@e64c777a
const std = @import("std");
const djson = @import("mlx_serve").decision.json;
const V = std.json.Value;
const Allocator = std.mem.Allocator;

const MAX_OPTIONS = 255;
const MAX_RENDER_BYTES = 1 << 20;
pub const QType = enum { noul, choice, score };

fn less(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

fn json(a: Allocator, out: *std.ArrayList(u8), value: V, depth: usize) !void {
    if (depth > djson.MAX_JSON_DEPTH) return error.NestingTooDeep;
    switch (value) {
        .object => |obj| {
            const keys = try a.dupe([]const u8, obj.keys());
            defer a.free(keys);
            std.mem.sort([]const u8, keys, {}, less);
            try out.append(a, '{');
            for (keys, 0..) |key, i| {
                if (i != 0) try out.append(a, ',');
                try djson.wireString(a, out, key);
                try out.append(a, ':');
                try json(a, out, obj.get(key).?, depth + 1);
            }
            try out.append(a, '}');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |v, i| {
                if (i != 0) try out.append(a, ',');
                try json(a, out, v, depth + 1);
            }
            try out.append(a, ']');
        },
        .string => |s| try djson.wireString(a, out, s),
        .number_string => |s| try djson.pyNumber(a, out, s),
        .float => |f| try djson.pyFloat(a, out, f),
        .integer => |i| try out.print(a, "{d}", .{i}),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .null => try out.appendSlice(a, "null"),
    }
    if (out.items.len > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
}

pub fn render(a: Allocator, value: V) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (value == .string) try out.appendSlice(a, value.string) else try json(a, &out, value, 0);
    if (out.items.len > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
    if (!std.unicode.utf8ValidateSlice(out.items)) return error.LoneSurrogate;
    return out.toOwnedSlice(a);
}

pub fn truthy(v: V) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .string => |s| s.len != 0,
        .array => |s| s.items.len != 0,
        .object => |s| s.count() != 0,
        .integer => |n| n != 0,
        .float => |n| n != 0,
        .number_string => |n| (std.fmt.parseFloat(f64, n) catch 1) != 0,
    };
}

pub const Option = struct { id: []u8, text: []u8, description: V, order: usize };
pub const Question = struct {
    id: []const u8,
    t: QType,
    instruction: []u8,
    options: []Option,

    fn deinit(self: *Question, a: Allocator) void {
        a.free(self.instruction);
        for (self.options) |o| {
            a.free(o.id);
            a.free(o.text);
        }
        a.free(self.options);
    }
};

pub const Questions = struct {
    qs: []Question,

    pub fn init(a: Allocator, v: V, max_questions: usize) !Questions {
        if (v != .object or v.object.count() == 0) return error.ClefNoQuestions;
        if (v.object.count() > max_questions) return error.TooManyQuestions;
        var qs: std.ArrayList(Question) = .empty;
        errdefer {
            for (qs.items) |*q| q.deinit(a);
            qs.deinit(a);
        }
        var it = v.object.iterator();
        var size: usize = 0;
        while (it.next()) |entry| {
            var q = try parseQuestion(a, entry.key_ptr.*, entry.value_ptr.*);
            errdefer q.deinit(a);
            size += q.id.len + q.instruction.len;
            for (q.options) |o| size += o.text.len;
            if (size > MAX_RENDER_BYTES) return error.ClefRenderTooLarge;
            try qs.append(a, q);
        }
        return .{ .qs = try qs.toOwnedSlice(a) };
    }

    pub fn deinit(self: *Questions, a: Allocator) void {
        for (self.qs) |*q| q.deinit(a);
        a.free(self.qs);
    }
};

fn makeOption(a: Allocator, id: []const u8, description: V, order: usize) !Option {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    try text.append(a, '{');
    if (description != .null) {
        try text.appendSlice(a, "\"description\":");
        try json(a, &text, description, 0);
        try text.append(a, ',');
    }
    try text.appendSlice(a, "\"option_id\":");
    try djson.wireString(a, &text, id);
    try text.append(a, '}');
    if (!std.unicode.utf8ValidateSlice(text.items)) return error.LoneSurrogate;
    const owned_id = try a.dupe(u8, id);
    errdefer a.free(owned_id);
    return .{ .id = owned_id, .text = try text.toOwnedSlice(a), .description = description, .order = order };
}

fn optionLess(_: void, x: Option, y: Option) bool {
    return less({}, x.id, y.id);
}

fn parseQuestion(a: Allocator, id: []const u8, v: V) !Question {
    if (v != .object or id.len == 0 or !std.unicode.utf8ValidateSlice(id)) return error.ClefBadQuestion;
    const tv = v.object.get("type") orelse return error.ClefBadType;
    if (tv != .string) return error.ClefBadType;
    const t = std.meta.stringToEnum(QType, tv.string) orelse return error.ClefBadType;
    const criteria = v.object.get("criteria") orelse .null;
    switch (t) {
        .noul => if (criteria != .null and criteria != .object) {
            return error.ClefNoulCriteria;
        },
        .choice => if (criteria != .object or criteria.object.count() == 0 or criteria.object.count() > MAX_OPTIONS) {
            return error.ClefChoiceCriteria;
        },
        .score => if (criteria != .array or criteria.array.items.len == 0 or criteria.array.items.len > MAX_OPTIONS) {
            return error.ClefScoreCriteria;
        },
    }
    var instruction = v.object.get("instructions") orelse .null;
    const missing = instruction == .null or (instruction == .string and instruction.string.len == 0);
    if (missing) instruction = .{ .string = id };
    const instr = try render(a, instruction);
    errdefer a.free(instr);
    var opts: std.ArrayList(Option) = .empty;
    errdefer {
        for (opts.items) |o| {
            a.free(o.id);
            a.free(o.text);
        }
        opts.deinit(a);
    }
    const count: usize = switch (t) {
        .noul => 2,
        .choice => criteria.object.count(),
        .score => criteria.array.items.len,
    };
    try opts.ensureTotalCapacityPrecise(a, count);
    switch (t) {
        .noul => {
            for ([_][]const u8{ "true", "false" }, [_][]const u8{ "The proposition is true or the answer is yes.", "The proposition is false or the answer is no." }, 0..) |key, desc, i| {
                const d = if (criteria == .object) criteria.object.get(key) orelse V{ .string = desc } else V{ .string = desc };
                opts.appendAssumeCapacity(try makeOption(a, key, d, i));
            }
        },
        .choice => {
            var it = criteria.object.iterator();
            while (it.next()) |entry| opts.appendAssumeCapacity(try makeOption(a, entry.key_ptr.*, entry.value_ptr.*, opts.items.len));
            std.mem.sort(Option, opts.items, {}, optionLess);
        },
        .score => for (criteria.array.items, 0..) |desc, i| {
            var buf: [32]u8 = undefined;
            opts.appendAssumeCapacity(try makeOption(a, try std.fmt.bufPrint(&buf, "{d}", .{i}), desc, i));
        },
    }
    return .{ .id = id, .t = t, .instruction = instr, .options = try opts.toOwnedSlice(a) };
}

pub fn appendAnswers(a: Allocator, out: *std.ArrayList(u8), qs: []const Question, probabilities: []const []const f64) !void {
    try out.append(a, '{');
    for (qs, probabilities, 0..) |q, probs, qi| {
        if (qi != 0) try out.append(a, ',');
        try djson.wireString(a, out, q.id);
        try out.print(a, ":{{\"type\":\"{s}\",", .{@tagName(q.t)});
        if (q.t == .noul) {
            try out.print(a, "\"noul\":{d}}}", .{djson.roundProb(probs[0])});
            continue;
        }
        var best: usize = 0;
        for (probs, 0..) |p, i| if (p > probs[best] or (p == probs[best] and q.options[i].order < q.options[best].order)) {
            best = i;
        };
        if (q.t == .choice) {
            try out.appendSlice(a, "\"choice\":");
            try djson.wireString(a, out, q.options[best].id);
        } else {
            var score: f64 = 0;
            for (probs, 0..) |p, i| score += @as(f64, @floatFromInt(i)) * p;
            try out.print(a, "\"score\":{d},\"legend\":{{", .{djson.roundProb(score)});
            for (q.options, 0..) |o, i| {
                if (i != 0) try out.append(a, ',');
                try djson.wireString(a, out, o.id);
                try out.append(a, ':');
                try json(a, out, o.description, 0);
            }
            try out.append(a, '}');
        }
        try out.print(a, ",\"confidence\":{d},\"probabilities\":{{", .{djson.roundProb(probs[best])});
        for (0..q.options.len) |order| {
            for (q.options, 0..) |o, i| if (o.order == order) {
                if (order != 0) try out.append(a, ',');
                try djson.wireString(a, out, o.id);
                try out.print(a, ":{d}", .{djson.roundProb(probs[i])});
                break;
            };
        }
        try out.appendSlice(a, "}}");
    }
    try out.append(a, '}');
}

pub const HeadConfig = struct {
    hidden_size: c_int,
    width: c_int,
    routing_layers: usize,
    layers: usize,
    heads: c_int,
    feedforward: c_int,

    pub fn validate(self: HeadConfig, hidden: u32) !void {
        if (self.hidden_size != hidden or self.width <= 0 or self.width > 8192 or self.heads <= 0 or @rem(self.width, self.heads) != 0 or
            self.feedforward <= 0 or self.feedforward > 65536 or self.routing_layers > 32 or self.layers == 0 or self.layers > 32) return error.ClefBadHeadConfig;
    }
};

pub fn errorMessage(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ClefNoQuestions => "questions must be a non-empty object",
        error.ClefBadQuestion => "each question must have a non-empty id and instruction",
        error.ClefBadType => "question type must be noul, choice, or score",
        error.ClefNoulCriteria => "noul criteria must be an object",
        error.ClefChoiceCriteria => "choice criteria must be an object with 1 to 255 options",
        error.ClefScoreCriteria => "score criteria must be an array with 1 to 255 levels",
        error.ClefRenderTooLarge => "rendered state or schema exceeds 1 MiB",
        error.ClefReservedToken => "state and questions must not contain reserved vision tokens",
        error.ClefImageTooLarge => "images exceed the source pixel limit",
        error.ClefVisionMemory => "image grids exceed the available vision working set",
        error.ClefBadImages => "images must contain up to 16 valid base64 images or image data URLs",
        error.ClefNoVision => "this Clef checkpoint has no vision tower",
        error.ClefVideosUnsupported => "videos are not supported by the Clef HTTP API",
        error.ClefMediaOptionsUnsupported => "media_kwargs is not supported; images use the checkpoint's preprocessing settings",
        error.ClefImageUrlUnsupported => "remote image URLs are not supported; send a base64 image or data URL",
        else => null,
    };
}

test "clef2: rendering, option ordering and confidence follow the joint schema contract" {
    const a = std.testing.allocator;
    const p = try djson.parseRequestJson(a, "{\"q\":{\"type\":\"choice\",\"criteria\":{\"z\":null,\"a\":{\"z\":2,\"a\":\"é\"}}},\"s\":{\"type\":\"score\",\"criteria\":[\"low\",\"high\"]}}");
    defer p.deinit();
    var qs = try Questions.init(a, p.value, 64);
    defer qs.deinit(a);
    try std.testing.expectEqualStrings("q", qs.qs[0].instruction);
    try std.testing.expectEqualStrings("{\"description\":{\"a\":\"é\",\"z\":2},\"option_id\":\"a\"}", qs.qs[0].options[0].text);
    try std.testing.expectEqualStrings("{\"option_id\":\"z\"}", qs.qs[0].options[1].text);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendAnswers(a, &out, qs.qs, &.{ &.{ 0.5, 0.5 }, &.{ 0.25, 0.75 } });
    const answer = try std.json.parseFromSlice(V, a, out.items, .{});
    defer answer.deinit();
    const q = answer.value.object.get("q").?.object;
    try std.testing.expectEqualStrings("z", q.get("choice").?.string);
    try std.testing.expectEqual(@as(f64, 0.5), q.get("confidence").?.float);
    const s = answer.value.object.get("s").?.object;
    try std.testing.expectEqual(@as(f64, 0.75), s.get("score").?.float);
    try std.testing.expectEqual(@as(f64, 0.75), s.get("confidence").?.float);
}

test "clef2: only null and empty string instructions fall back to the field id in Clef-2" {
    const a = std.testing.allocator;
    const p = try djson.parseRequestJson(a,
        \\{"a":{"type":"noul","instructions":false},"b":{"type":"noul","instructions":0},
        \\ "c":{"type":"noul","instructions":[]},"d":{"type":"noul","instructions":{}},
        \\ "e":{"type":"noul","instructions":null},"f":{"type":"noul","instructions":""}}
    );
    defer p.deinit();
    var qs = try Questions.init(a, p.value, 64);
    defer qs.deinit(a);
    for (qs.qs, [_][]const u8{ "false", "0", "[]", "{}", "e", "f" }) |q, want|
        try std.testing.expectEqualStrings(want, q.instruction);
}

test "clef2: reject malformed schemas before inference" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "{\"q\":{\"type\":\"choice\",\"criteria\":[]}}", "{\"q\":{\"type\":\"score\",\"criteria\":{}}}", "{\"q\":{\"type\":\"noul\",\"criteria\":2}}", "{\"q\":null}", "{}" }) |body| {
        const p = try djson.parseRequestJson(a, body);
        defer p.deinit();
        if (Questions.init(a, p.value, 64)) |result| {
            var qs = result;
            qs.deinit(a);
            return error.ExpectedInvalidSchema;
        } else |err| try std.testing.expect(errorMessage(err) != null);
    }
}

fn checkSchemaAllocation(a: Allocator) !void {
    const parsed = try djson.parseRequestJson(a, "{\"q\":{\"type\":\"choice\",\"criteria\":{\"a\":null,\"b\":\"second\"}},\"s\":{\"type\":\"score\",\"criteria\":[\"low\",\"high\"]}}");
    defer parsed.deinit();
    var qs = try Questions.init(a, parsed.value, 64);
    defer qs.deinit(a);
    var answer: std.ArrayList(u8) = .empty;
    defer answer.deinit(a);
    try appendAnswers(a, &answer, qs.qs, &.{ &.{ 0.25, 0.75 }, &.{ 0.75, 0.25 } });
}

test "clef2: schema allocation failures release partial questions and answers" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkSchemaAllocation, .{});
}

test "clef2: reject incompatible head geometry before allocating the model" {
    const valid = HeadConfig{ .hidden_size = 4096, .width = 1024, .routing_layers = 2, .layers = 4, .heads = 16, .feedforward = 4096 };
    try valid.validate(4096);
    try std.testing.expectError(error.ClefBadHeadConfig, valid.validate(5120));
    for ([_]c_int{ 0, -1, 3, 2048 }) |heads| {
        var invalid = valid;
        invalid.heads = heads;
        try std.testing.expectError(error.ClefBadHeadConfig, invalid.validate(4096));
    }
}
