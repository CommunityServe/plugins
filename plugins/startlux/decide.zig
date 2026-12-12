//! StartLux-Decision's request, prompt, read-out and answers, MLX-free: a port of the reference package
//! (github.com/StartLuxLabs/StartLux-Decision `startlux_decide/{prompt,readout,pipeline,controls}.py`). Every string
//! that reaches the prompt is part of the trained format: changing one changes the answers. The reference oracle
//! (`fixtures/cases.json`) pins the prompts, token ids and probabilities.

const std = @import("std");

pub const SYSTEM = "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only.";
pub const MAX_OPTIONS = 26;
pub const MAX_LEVELS = 10;
pub const ANNOTATE_MIN = 8;
pub const NOUL_INSTRUCTIONS = "Which answer fits the evidence?";
pub const NONE_OPTION = "None of the above";
pub const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub const FRAME_HEAD = "<|im_start|>system\n" ++ SYSTEM ++ "<|im_end|>\n<|im_start|>user\n";
pub const FRAME_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

pub const QType = enum { choice, score, noul };

/// `decision_config.json`: the read-out temperature per type, the letters' token ids, the knock-out of long lists.
pub const Folder = struct {
    temperature: [3]f64 = .{ 1.0, 1.0, 1.0 },
    letter_ids: ?[MAX_OPTIONS]u32 = null,
    wide_group: usize = 25,
    wide_keep: usize = 3,
    wide_residual: f64 = 1e-3,

    pub fn temp(self: *const Folder, t: QType) f64 {
        return self.temperature[@intFromEnum(t)];
    }

    /// `modelcfg.load_model_folder`'s checks on an Instant folder.
    pub fn parse(a: std.mem.Allocator, json: []const u8) !Folder {
        const v = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return error.StartluxBadDecisionConfig;
        if (v != .object) return error.StartluxBadDecisionConfig;
        const o = v.object;
        var f: Folder = .{};
        const temps = o.get("temperature_by_type") orelse return error.StartluxBadDecisionConfig;
        if (temps != .object) return error.StartluxBadDecisionConfig;
        var it = temps.object.iterator();
        while (it.next()) |kv| {
            const t = std.meta.stringToEnum(QType, kv.key_ptr.*) orelse return error.StartluxBadDecisionConfig;
            const x = number(kv.value_ptr.*) orelse return error.StartluxBadDecisionConfig;
            if (!(x > 0) or !std.math.isFinite(x)) return error.StartluxBadDecisionConfig;
            f.temperature[@intFromEnum(t)] = x;
        }
        if (o.get("max_options_per_pass")) |m| if (m != .integer or m.integer != MAX_OPTIONS) return error.StartluxBadDecisionConfig;
        if (o.get("letter_token_ids")) |l| if (l != .null) {
            if (l != .array or l.array.items.len != MAX_OPTIONS) return error.StartluxBadDecisionConfig;
            var letter_ids: [MAX_OPTIONS]u32 = undefined;
            for (l.array.items, &letter_ids) |x, *id| {
                if (x != .integer or x.integer < 0 or x.integer > std.math.maxInt(u32)) return error.StartluxBadDecisionConfig;
                id.* = @intCast(x.integer);
            }
            f.letter_ids = letter_ids;
        };
        if (o.get("wide_choice")) |w| if (w != .null) {
            if (w != .object) return error.StartluxBadDecisionConfig;
            if (w.object.get("group")) |g| f.wide_group = try boundedInt(g, 2, MAX_OPTIONS);
            if (w.object.get("keep")) |k| f.wide_keep = try boundedInt(k, 1, f.wide_group);
            if (w.object.get("residual")) |r| {
                const x = number(r) orelse return error.StartluxBadDecisionConfig;
                if (!(x >= 0 and x < 1)) return error.StartluxBadDecisionConfig;
                f.wide_residual = x;
            }
        };
        if (f.wide_keep > f.wide_group) return error.StartluxBadDecisionConfig;
        if (o.get("auto_think") != null) return error.StartluxNotInstant;
        // A `prompt_format` names another renderer (Torchcast's "jev_render_v3"), served by its own plugin.
        if (o.get("prompt_format")) |pf| if (pf != .null) return error.StartluxUnknownPromptFormat;
        return f;
    }
};

fn boundedInt(v: std.json.Value, lo: usize, hi: usize) !usize {
    if (v != .integer or v.integer < lo or v.integer > hi) return error.StartluxBadDecisionConfig;
    return @intCast(v.integer);
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch null,
        else => null,
    };
}

// ── Python text helpers ──

/// Python `str.isspace()` for one code point.
fn isSpacePy(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// Python `str.strip()`.
pub fn stripPy(s: []const u8) []const u8 {
    var start: usize = 0;
    while (start < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[start]) catch break;
        if (start + n > s.len) break;
        const cp = std.unicode.utf8Decode(s[start .. start + n]) catch break;
        if (!isSpacePy(cp)) break;
        start += n;
    }
    var end = s.len;
    while (end > start) {
        var i = end - 1;
        while (i > start and s[i] & 0xC0 == 0x80) i -= 1;
        const cp = std.unicode.utf8Decode(s[i..end]) catch break;
        if (!isSpacePy(cp)) break;
        end = i;
    }
    return s[start..end];
}

/// `prompt._norm`: runs of whitespace, `_` and `-` become one space, stripped, lowercased (ASCII).
fn norm(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    var in_run = false;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        const end = @min(i + n, s.len);
        const cp = std.unicode.utf8Decode(s[i..end]) catch s[i];
        if (isSpacePy(cp) or cp == '_' or cp == '-') {
            if (!in_run) try out.append(a, ' ');
            in_run = true;
        } else {
            in_run = false;
            for (s[i..end]) |b| try out.append(a, std.ascii.toLower(b));
        }
        i = end;
    }
    return @constCast(stripPy(out.items));
}

/// `prompt._BARE`: an id that is a bare letter or number ("A", "(b)", "2.", "option 3", "opt_12"), case-insensitive.
pub fn isBare(id: []const u8) bool {
    var s = id;
    if (std.ascii.startsWithIgnoreCase(s, "option") or std.ascii.startsWithIgnoreCase(s, "opt")) {
        s = s[if (std.ascii.startsWithIgnoreCase(s, "option")) 6 else 3..];
        if (s.len > 0 and (s[0] == '_' or s[0] == ' ')) s = s[1..];
        if (digitsOnly(s, 1, 3)) return true;
        s = id;
    }
    if (s.len > 0 and s[0] == '(') s = s[1..];
    if (s.len > 0 and (s[s.len - 1] == ')' or s[s.len - 1] == '.')) s = s[0 .. s.len - 1];
    if (s.len == 1 and std.ascii.isAlphabetic(s[0])) return true;
    return digitsOnly(s, 1, 3);
}

fn digitsOnly(s: []const u8, lo: usize, hi: usize) bool {
    if (s.len < lo or s.len > hi) return false;
    for (s) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

/// Python `float.__repr__`: the shortest round-trip digits, fixed between 1e-4 and 1e16, else `d.ddde+XX`.
pub fn pyFloat(a: std.mem.Allocator, out: *std.ArrayList(u8), x: f64) !void {
    if (std.math.isNan(x)) return out.appendSlice(a, "NaN");
    if (std.math.isInf(x)) return out.appendSlice(a, if (x > 0) "Infinity" else "-Infinity");
    if (x == 0) return out.appendSlice(a, if (std.math.signbit(x)) "-0.0" else "0.0");
    var buf: [64]u8 = undefined;
    const sci = try std.fmt.bufPrint(&buf, "{e}", .{@abs(x)});
    const e_at = std.mem.indexOfScalar(u8, sci, 'e').?;
    const exp = try std.fmt.parseInt(i32, sci[e_at + 1 ..], 10);
    var digits_buf: [32]u8 = undefined;
    var nd: usize = 0;
    for (sci[0..e_at]) |c| if (c != '.') {
        digits_buf[nd] = c;
        nd += 1;
    };
    const d = digits_buf[0..nd];
    if (x < 0) try out.append(a, '-');
    if (exp >= -4 and exp < 16) {
        if (exp >= 0) {
            const int_len: usize = @intCast(exp + 1);
            if (d.len <= int_len) {
                try out.appendSlice(a, d);
                try out.appendNTimes(a, '0', int_len - d.len);
                try out.appendSlice(a, ".0");
            } else {
                try out.appendSlice(a, d[0..int_len]);
                try out.append(a, '.');
                try out.appendSlice(a, d[int_len..]);
            }
        } else {
            try out.appendSlice(a, "0.");
            try out.appendNTimes(a, '0', @intCast(-exp - 1));
            try out.appendSlice(a, d);
        }
    } else {
        try out.append(a, d[0]);
        if (d.len > 1) {
            try out.append(a, '.');
            try out.appendSlice(a, d[1..]);
        }
        try out.print(a, "e{c}{d:0>2}", .{ @as(u8, if (exp < 0) '-' else '+'), @abs(exp) });
    }
}

/// A JSON string as `json.dumps(..., ensure_ascii=False)` writes it.
pub fn jsonString(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(a, "\\\""),
        '\\' => try out.appendSlice(a, "\\\\"),
        '\n' => try out.appendSlice(a, "\\n"),
        '\r' => try out.appendSlice(a, "\\r"),
        '\t' => try out.appendSlice(a, "\\t"),
        0x08 => try out.appendSlice(a, "\\b"),
        0x0C => try out.appendSlice(a, "\\f"),
        0...0x07, 0x0B, 0x0E...0x1F => try out.print(a, "\\u{x:0>4}", .{c}),
        else => try out.append(a, c),
    };
    try out.append(a, '"');
}

/// A number as Python reads and writes it back: an integer as written (Python ints are exact), a float by its repr.
fn jsonNumber(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .integer => |i| try out.print(a, "{d}", .{i}),
        .float => |f| try pyFloat(a, out, f),
        .number_string => |s| if (std.json.isNumberFormattedLikeAnInteger(s))
            try out.appendSlice(a, if (std.mem.eql(u8, s, "-0")) "0" else s)
        else
            try pyFloat(a, out, std.fmt.parseFloat(f64, s) catch std.math.inf(f64)),
        else => unreachable,
    }
}

/// `json.dumps(v, ensure_ascii=False)`: `", "` and `": "` separators.
pub fn dumps(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer, .float, .number_string => try jsonNumber(a, out, v),
        .string => |s| try jsonString(a, out, s),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |x, i| {
                if (i > 0) try out.appendSlice(a, ", ");
                try dumps(a, out, x);
            }
            try out.append(a, ']');
        },
        .object => |o| {
            try out.append(a, '{');
            var it = o.iterator();
            var i: usize = 0;
            while (it.next()) |kv| : (i += 1) {
                if (i > 0) try out.appendSlice(a, ", ");
                try jsonString(a, out, kv.key_ptr.*);
                try out.appendSlice(a, ": ");
                try dumps(a, out, kv.value_ptr.*);
            }
            try out.append(a, '}');
        },
    }
}

/// Python `repr` of a JSON value, for the messages that quote one.
fn pyRepr(a: std.mem.Allocator, v: std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    switch (v) {
        .null => try out.appendSlice(a, "None"),
        .bool => |b| try out.appendSlice(a, if (b) "True" else "False"),
        .string => |s| {
            try out.append(a, '\'');
            for (s) |c| switch (c) {
                '\'' => try out.appendSlice(a, "\\'"),
                '\\' => try out.appendSlice(a, "\\\\"),
                '\n' => try out.appendSlice(a, "\\n"),
                else => try out.append(a, c),
            };
            try out.append(a, '\'');
        },
        .integer, .float, .number_string => try jsonNumber(a, &out, v),
        else => try dumps(a, &out, v),
    }
    return out.items;
}

/// Python `str()` of an option given in a list.
fn pyStr(a: std.mem.Allocator, v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => pyRepr(a, v),
    };
}

// ── Rows (prompt.py) ──

pub const Option = struct { id: []const u8, criterion: ?[]const u8 };

pub const Row = struct {
    t: QType,
    instructions: []const u8,
    options: []const Option,
    /// The last option is the extra `NONE_OPTION`.
    none_option: bool = false,
};

/// `prompt.annotate_indices`: arrays of at least 8 carry each element's index.
fn annotate(a: std.mem.Allocator, v: std.json.Value) !std.json.Value {
    switch (v) {
        .array => |arr| {
            var out = std.json.Array.init(a);
            for (arr.items, 0..) |x, i| {
                const inner = try annotate(a, x);
                if (arr.items.len < ANNOTATE_MIN) {
                    try out.append(inner);
                    continue;
                }
                var o: std.json.ObjectMap = .empty;
                try o.put(a, "_index", .{ .integer = @intCast(i) });
                if (inner == .object) {
                    var it = inner.object.iterator();
                    while (it.next()) |kv| try o.put(a, kv.key_ptr.*, kv.value_ptr.*);
                } else try o.put(a, "value", inner);
                try out.append(.{ .object = o });
            }
            return .{ .array = out };
        },
        .object => |obj| {
            var o: std.json.ObjectMap = .empty;
            var it = obj.iterator();
            while (it.next()) |kv| try o.put(a, kv.key_ptr.*, try annotate(a, kv.value_ptr.*));
            return .{ .object = o };
        },
        else => return v,
    }
}

/// `prompt.state_text`: a string as it is, nothing for an empty value, any other JSON compact with array indices.
pub fn stateText(a: std.mem.Allocator, state: std.json.Value) ![]const u8 {
    switch (state) {
        .string => |s| return s,
        .null => return "",
        .object => |o| if (o.count() == 0) return "",
        .array => |l| if (l.items.len == 0) return "",
        else => {},
    }
    var out: std.ArrayList(u8) = .empty;
    try dumps(a, &out, try annotate(a, state));
    return out.items;
}

/// `prompt.value_text`: a description or instruction as text, stripped; null when empty.
fn valueText(a: std.mem.Allocator, v: ?std.json.Value) !?[]const u8 {
    const x = v orelse return null;
    if (x == .null) return null;
    const s: []const u8 = if (x == .string) x.string else blk: {
        var out: std.ArrayList(u8) = .empty;
        try dumps(a, &out, x);
        break :blk out.items;
    };
    const t = stripPy(s);
    return if (t.len == 0) null else t;
}

/// What a refused request says (the reference's `RequestError` text).
pub const Refusal = struct {
    msg: []const u8 = "",
};

fn refuse(r: *Refusal, a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) error{ StartluxRefused, OutOfMemory } {
    r.msg = try std.fmt.allocPrint(a, fmt, args);
    return error.StartluxRefused;
}

/// `dict.get(k, default)`: the key's value when present, null included.
fn getOr(o: std.json.ObjectMap, key: []const u8, other: []const u8) ?std.json.Value {
    return o.get(key) orelse o.get(other);
}

/// The type of a question spec ("choice" when absent; "bool" is "noul"); null for an unknown one.
fn specType(spec: std.json.ObjectMap) ?QType {
    const tv = spec.get("type") orelse return .choice;
    if (tv != .string) return null;
    if (std.mem.eql(u8, tv.string, "bool")) return .noul;
    return std.meta.stringToEnum(QType, tv.string);
}

/// `pipeline.choice_criteria`: a list of options read as `{str(option): null}` (first wins on a repeat).
fn choiceCriteria(a: std.mem.Allocator, spec: std.json.ObjectMap) !?std.json.ObjectMap {
    const crit = getOr(spec, "criteria", "options") orelse return null;
    switch (crit) {
        .object => |o| return o,
        .array => |l| {
            var o: std.json.ObjectMap = .empty;
            for (l.items) |x| {
                const k = try pyStr(a, x);
                if (!o.contains(k)) try o.put(a, k, .null);
            }
            return o;
        },
        else => return null,
    }
}

/// `prompt.score_keys`: numeric keys ascending (a stable sort), otherwise as given.
fn scoreKeys(a: std.mem.Allocator, o: std.json.ObjectMap) ![]const []const u8 {
    const keys = try a.dupe([]const u8, o.keys());
    const Key = struct { k: []const u8, x: f64 };
    const ks = try a.alloc(Key, keys.len);
    for (keys, ks) |k, *e| e.* = .{ .k = k, .x = std.fmt.parseFloat(f64, stripPy(k)) catch return keys };
    std.mem.sort(Key, ks, {}, struct {
        fn lt(_: void, l: Key, r: Key) bool {
            return l.x < r.x;
        }
    }.lt);
    for (ks, keys) |e, *k| k.* = e.k;
    return keys;
}

/// `prompt.from_systemone` then `prompt.validate_row`: one question rendered, `criteria` overriding the spec's.
pub fn fromSystemone(a: std.mem.Allocator, r: *Refusal, spec: std.json.ObjectMap, criteria: ?std.json.ObjectMap, allow_none: bool) !Row {
    const t = specType(spec) orelse return refuse(r, a, "unknown question type {s}: use choice, noul or score", .{try pyRepr(a, spec.get("type").?)});
    var ins: []const u8 = (try valueText(a, getOr(spec, "instructions", "question"))) orelse "";
    var opts: std.ArrayList(Option) = .empty;
    var none_option = false;
    switch (t) {
        .choice => {
            const crit = criteria orelse (try choiceCriteria(a, spec)) orelse
                return refuse(r, a, "a choice question needs criteria: {{option: description or null}} or a list of options", .{});
            var it = crit.iterator();
            while (it.next()) |kv| try opts.append(a, .{ .id = kv.key_ptr.*, .criterion = try valueText(a, kv.value_ptr.*) });
            if (allow_none) {
                const want = try norm(a, NONE_OPTION);
                for (opts.items) |o| if (std.mem.eql(u8, try norm(a, o.id), want))
                    return refuse(r, a, "allow_none adds the option \"" ++ NONE_OPTION ++ "\" itself: remove the option of that name or leave allow_none out", .{});
                try opts.append(a, .{ .id = NONE_OPTION, .criterion = null });
                none_option = true;
            }
        },
        .score => {
            const crit = getOr(spec, "criteria", "options") orelse .null;
            switch (crit) {
                .object => |o| for (try scoreKeys(a, o), 0..) |k, i| try opts.append(a, .{ .id = try std.fmt.allocPrint(a, "{d}", .{i}), .criterion = try valueText(a, o.get(k).?) }),
                .array => |l| for (l.items, 0..) |x, i| try opts.append(a, .{ .id = try std.fmt.allocPrint(a, "{d}", .{i}), .criterion = try valueText(a, x) }),
                else => return refuse(r, a, "a score question needs criteria: a list of levels, lowest first", .{}),
            }
        },
        .noul => {
            const crit = getOr(spec, "criteria", "options");
            const c: ?std.json.ObjectMap = if (crit) |x| (if (x == .object) x.object else null) else null;
            try opts.append(a, .{ .id = "true", .criterion = try valueText(a, if (c) |o| o.get("true") else null) });
            try opts.append(a, .{ .id = "false", .criterion = try valueText(a, if (c) |o| o.get("false") else null) });
            if (ins.len == 0) ins = NOUL_INSTRUCTIONS;
        },
    }
    const row: Row = .{ .t = t, .instructions = ins, .options = opts.items, .none_option = none_option };
    try validate(a, r, row);
    return row;
}

fn validate(a: std.mem.Allocator, r: *Refusal, row: Row) !void {
    if (stripPy(row.instructions).len == 0) return refuse(r, a, "instructions are required for choice and score questions", .{});
    const n = row.options.len;
    if (n < 2 or n > MAX_OPTIONS) return refuse(r, a, "a question needs 2 to {d} options in one pass, got {d}", .{ MAX_OPTIONS, n });
    for (row.options, 0..) |o, i| {
        const len = std.unicode.utf8CountCodepoints(o.id) catch o.id.len;
        if (stripPy(o.id).len == 0 or std.mem.indexOfAny(u8, o.id, "\r\n") != null or len > 200)
            return refuse(r, a, "bad option id {s}: ids must be non-empty single-line strings of at most 200 characters", .{try pyRepr(a, .{ .string = o.id })});
        for (row.options[0..i]) |p| if (std.mem.eql(u8, p.id, o.id)) return refuse(r, a, "duplicate option id", .{});
    }
    if (row.t == .score and n > MAX_LEVELS) return refuse(r, a, "a score question needs 2 to {d} levels, got {d}", .{ MAX_LEVELS, n });
}

/// `prompt.option_lines`.
fn optionLines(a: std.mem.Allocator, out: *std.ArrayList(u8), row: Row) !void {
    const extra: ?usize = if (row.none_option) row.options.len - 1 else null;
    const listed = row.options[0 .. extra orelse row.options.len];
    var hide = row.t == .choice;
    if (hide) for (listed) |o| {
        if (!isBare(o.id) or o.criterion == null) hide = false;
    };
    for (row.options, 0..) |o, k| {
        if (k > 0) try out.append(a, '\n');
        const name: []const u8 = if (row.t == .noul) (if (std.mem.eql(u8, o.id, "true")) "yes" else "no") else o.id;
        try out.print(a, "{c}) ", .{LETTERS[k]});
        if (hide and k != extra) {
            try out.appendSlice(a, o.criterion.?);
        } else if (o.criterion == null or stripPy(o.criterion.?).len == 0 or std.mem.eql(u8, try norm(a, o.criterion.?), try norm(a, name))) {
            try out.appendSlice(a, name);
        } else {
            try out.print(a, "{s}: {s}", .{ name, o.criterion.? });
        }
    }
}

/// The user turn of a question (`prompt.messages`), stripped as the chat template trims it.
pub fn content(a: std.mem.Allocator, state: []const u8, row: Row) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "Evidence:\n");
    try out.appendSlice(a, if (stripPy(state).len > 0) state else "(none)");
    try out.appendSlice(a, "\n\nQuestion: ");
    try out.appendSlice(a, stripPy(row.instructions));
    try out.appendSlice(a, "\nOptions:\n");
    try optionLines(a, &out, row);
    return stripPy(out.items);
}

// ── The request (controls.py, pipeline.py) ──

pub const Controls = struct {
    allow_none: bool = false,
    none_check: bool = true,
};

fn flag(a: std.mem.Allocator, r: *Refusal, body: std.json.ObjectMap, comptime name: []const u8, dflt: bool) !bool {
    const v = body.get(name) orelse return dflt;
    if (v == .null) return dflt;
    if (v != .bool) return refuse(r, a, name ++ " must be true or false, not {s}", .{try pyRepr(a, v)});
    return v.bool;
}

fn fraction(a: std.mem.Allocator, r: *Refusal, body: std.json.ObjectMap, comptime name: []const u8) !void {
    const v = body.get(name) orelse return;
    if (v == .null) return;
    const x = number(v);
    if (x == null or !std.math.isFinite(x.?) or x.? < 0 or x.? > 1)
        return refuse(r, a, name ++ " must be a number from 0 to 1, not {s}", .{try pyRepr(a, v)});
}

/// `controls.parse_controls` for an Instant model (it never thinks); the thought settings are checked and unused.
pub fn controls(a: std.mem.Allocator, r: *Refusal, body: std.json.ObjectMap) !Controls {
    if (body.get("think_mode")) |v| if (v != .null) {
        const modes = [_][]const u8{ "auto", "never", "always", "hybrid", "plain", "think" };
        const ok = v == .string and for (modes) |m| {
            if (std.mem.eql(u8, v.string, m)) break true;
        } else false;
        if (!ok) return refuse(r, a, "think_mode must be one of auto, never, always (or hybrid, plain, think), not {s}", .{try pyRepr(a, v)});
        if (!std.mem.eql(u8, v.string, "never") and !std.mem.eql(u8, v.string, "plain"))
            return refuse(r, a, "this is an Instant model: it answers in one pass and does not think; leave think_mode out or set it to \"never\" (thinking needs an AutoThink model)", .{});
    };
    try fraction(a, r, body, "gate");
    try fraction(a, r, body, "mix");
    if (body.get("think_budget")) |v| if (v != .null and (v != .integer or v.integer < 1))
        return refuse(r, a, "think_budget must be an integer of at least 1, not {s}", .{try pyRepr(a, v)});
    if (body.get("thought_generation")) |v| if (v != .null) {
        const ok = v == .string and (std.mem.eql(u8, v.string, "auto") or std.mem.eql(u8, v.string, "chunked") or std.mem.eql(u8, v.string, "stream"));
        if (!ok) return refuse(r, a, "thought_generation must be one of auto, stream, chunked, not {s}", .{try pyRepr(a, v)});
        if (std.mem.eql(u8, v.string, "stream"))
            return refuse(r, a, "this engine does not stream thoughts (vLLM 0.31 or later does): leave thought_generation out or set it to \"chunked\"", .{});
    };
    const c: Controls = .{ .allow_none = try flag(a, r, body, "allow_none", false), .none_check = try flag(a, r, body, "none_check", true) };
    if (try flag(a, r, body, "return_details", false) or try flag(a, r, body, "return_thought", false))
        return refuse(r, a, "return_details and return_thought are not served by mlx-serve: leave them out", .{});
    if (body.get("images")) |v| if (!(v == .null or (v == .array and v.array.items.len == 0)))
        return refuse(r, a, "the mlx-serve engine of this server reads text only: send the evidence without images", .{});
    return c;
}

/// One question ready to run (`pipeline._Question`).
pub const Question = struct {
    key: []const u8,
    spec: std.json.ObjectMap,
    kind: union(enum) {
        /// A choice with one option and no extra option: answered without the model.
        only: []const u8,
        row: Row,
        /// Over 26 options: near-equal groups read first, the finalists in one more pass.
        knockout: struct { crit: std.json.ObjectMap, groups: []const Row },
    },
    none: bool = false,
    /// `allow_none`: the choice may be null (with `none_check` alone it may not).
    null_ok: bool = false,
};

/// `pipeline.knockout_groups`: consecutive groups of at most `group`, sizes differing by at most one.
pub fn knockoutGroups(a: std.mem.Allocator, n: usize, group: usize) ![]const [2]usize {
    const count = (n + group - 1) / group;
    const size = n / count;
    const extra = n % count;
    const out = try a.alloc([2]usize, count);
    var start: usize = 0;
    for (out, 0..) |*g, i| {
        const end = start + size + @intFromBool(i < extra);
        g.* = .{ start, end };
        start = end;
    }
    return out;
}

fn subset(a: std.mem.Allocator, crit: std.json.ObjectMap, keys: []const []const u8) !std.json.ObjectMap {
    var o: std.json.ObjectMap = .empty;
    for (keys) |k| try o.put(a, k, crit.get(k).?);
    return o;
}

/// `Decider.prepare`: every question checked and rendered before any model call.
pub fn prepare(a: std.mem.Allocator, r: *Refusal, folder: *const Folder, questions: std.json.Value, ctl: Controls, max_questions: usize) ![]Question {
    if (questions != .object or questions.object.count() == 0) return refuse(r, a, "questions must be a non-empty object", .{});
    if (questions.object.count() > max_questions) return error.TooManyQuestions;
    var out: std.ArrayList(Question) = .empty;
    var it = questions.object.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (kv.value_ptr.* != .object) return refuse(r, a, "a question must be an object", .{});
        const spec = kv.value_ptr.object;
        var none = ctl.allow_none;
        const is_choice = if (spec.get("type")) |t| t == .string and std.mem.eql(u8, t.string, "choice") else true;
        if (is_choice) if (spec.get("allow_none")) |v| if (v != .null) {
            if (v != .bool) return refuse(r, a, "allow_none must be true or false, not {s}", .{try pyRepr(a, v)});
            none = v.bool;
        };
        var q = prepareOne(a, r, folder, key, spec, none or ctl.none_check) catch |e| {
            if (e == error.StartluxRefused) r.msg = try std.fmt.allocPrint(a, "questions.{s}: {s}", .{ key, r.msg });
            return e;
        };
        q.null_ok = none and q.none;
        try out.append(a, q);
    }
    return out.items;
}

fn prepareOne(a: std.mem.Allocator, r: *Refusal, folder: *const Folder, key: []const u8, spec: std.json.ObjectMap, allow_none: bool) !Question {
    const is_choice = if (spec.get("type")) |t| t == .string and std.mem.eql(u8, t.string, "choice") else true;
    const none = allow_none and is_choice;
    if (is_choice) if (try choiceCriteria(a, spec)) |crit| {
        if (crit.count() == 1 and !none) return .{ .key = key, .spec = spec, .kind = .{ .only = crit.keys()[0] } };
        if (crit.count() > MAX_OPTIONS - @as(usize, @intFromBool(none))) {
            const bounds = try knockoutGroups(a, crit.count(), folder.wide_group);
            const groups = try a.alloc(Row, bounds.len);
            for (bounds, groups) |b, *g| g.* = try fromSystemone(a, r, spec, try subset(a, crit, crit.keys()[b[0]..b[1]]), false);
            return .{ .key = key, .spec = spec, .kind = .{ .knockout = .{ .crit = crit, .groups = groups } }, .none = none };
        }
        return .{ .key = key, .spec = spec, .kind = .{ .row = try fromSystemone(a, r, spec, crit, none) }, .none = none };
    };
    return .{ .key = key, .spec = spec, .kind = .{ .row = try fromSystemone(a, r, spec, null, none) }, .none = none };
}

// ── Read-out and answers (readout.py) ──

/// `readout.probabilities`: softmax(z / temperature).
pub fn probabilities(a: std.mem.Allocator, z: []const f64, temperature: f64) ![]f64 {
    var m = z[0];
    for (z) |x| m = @max(m, x);
    const p = try a.alloc(f64, z.len);
    var s: f64 = 0;
    for (z, p) |x, *e| {
        e.* = @exp((x - m) / temperature);
        s += e.*;
    }
    for (p) |*e| e.* /= s;
    return p;
}

pub fn choiceConfidence(p: []const f64) f64 {
    const n: f64 = @floatFromInt(p.len);
    if (p.len < 2) return 1.0;
    var top = p[0];
    for (p) |x| top = @max(top, x);
    return @min(1.0, @max(0.0, (n * top - 1) / (n - 1)));
}

fn argmax(p: []const f64) usize {
    var best: usize = 0;
    for (p, 0..) |v, i| if (v > p[best]) {
        best = i;
    };
    return best;
}

pub fn scoreConfidence(p: []const f64) f64 {
    const n: f64 = @floatFromInt(p.len);
    const m: f64 = @floatFromInt(argmax(p));
    var spread: f64 = 0;
    var even: f64 = 0;
    for (p, 0..) |v, i| {
        const fi: f64 = @floatFromInt(i);
        spread += v * @abs(fi - m);
        even += @abs(fi - (n - 1) / 2);
    }
    even /= n;
    return if (even != 0) @max(0.0, 1 - spread / even) else 1.0;
}

/// An answer's probabilities keyed in order.
pub const Dist = struct {
    keys: []const []const u8,
    p: []const f64,
};

/// `pipeline.knockout_finalists`: each group's `keep` best (stable on ties), the `max_options` best overall past that.
pub fn finalists(a: std.mem.Allocator, groups: []const Row, reads: []const []const f64, keep: usize, max_options: usize) !struct { first: Dist, finalists: []const []const u8 } {
    var keys: std.ArrayList([]const u8) = .empty;
    var ps: std.ArrayList(f64) = .empty;
    var fin: std.ArrayList(usize) = .empty;
    for (groups, reads) |g, p| {
        const base = keys.items.len;
        for (g.options, p) |o, v| {
            try keys.append(a, o.id);
            try ps.append(a, v);
        }
        const idx = try a.alloc(usize, p.len);
        for (idx, 0..) |*x, i| x.* = i;
        std.mem.sort(usize, idx, p, struct {
            fn gt(pp: []const f64, l: usize, r: usize) bool {
                return pp[l] > pp[r];
            }
        }.gt);
        for (idx[0..@min(keep, idx.len)]) |i| try fin.append(a, base + i);
    }
    if (fin.items.len > max_options) {
        std.mem.sort(usize, fin.items, ps.items, struct {
            fn gt(pp: []const f64, l: usize, r: usize) bool {
                return pp[l] > pp[r];
            }
        }.gt);
        fin.items.len = max_options;
    }
    const names = try a.alloc([]const u8, fin.items.len);
    for (fin.items, names) |i, *n| n.* = keys.items[i];
    return .{ .first = .{ .keys = keys.items, .p = ps.items }, .finalists = names };
}

/// `pipeline.knockout_combine`: the finalists share 1 - residual as in the final round, the others the residual in
/// proportion to their first-round probability.
pub fn combine(a: std.mem.Allocator, final: Dist, first: Dist, residual: f64) !Dist {
    var keys: std.ArrayList([]const u8) = .empty;
    var ps: std.ArrayList(f64) = .empty;
    for (final.keys, final.p) |k, v| {
        try keys.append(a, k);
        try ps.append(a, v * (1 - residual));
    }
    var mass: f64 = 0;
    for (first.keys, first.p) |k, v| if (indexOf(final.keys, k) == null) {
        mass += v;
    };
    if (mass == 0) mass = 1.0;
    for (first.keys, first.p) |k, v| if (indexOf(final.keys, k) == null) {
        try keys.append(a, k);
        try ps.append(a, residual * v / mass);
    };
    var z: f64 = 0;
    for (ps.items) |v| z += v;
    for (ps.items) |*v| v.* /= z;
    return .{ .keys = keys.items, .p = ps.items };
}

fn indexOf(keys: []const []const u8, k: []const u8) ?usize {
    for (keys, 0..) |x, i| if (std.mem.eql(u8, x, k)) return i;
    return null;
}

/// `readout.split_none`: the listed options renormalised, the extra option's probability, and whether it beats every
/// listed one.
pub fn splitNone(a: std.mem.Allocator, p: []const f64) !struct { listed: []f64, none: f64, abstain: bool } {
    const real = try a.dupe(f64, p[0 .. p.len - 1]);
    const none = p[p.len - 1];
    var total: f64 = 0;
    var top = real[0];
    for (real) |v| {
        total += v;
        top = @max(top, v);
    }
    for (real) |*v| v.* = if (total > 0) v.* / total else 1.0 / @as(f64, @floatFromInt(real.len));
    return .{ .listed = real, .none = none, .abstain = none > top };
}

/// One answer as JSON (`readout.answer` / `choice_answer`).
pub fn writeChoice(a: std.mem.Allocator, out: *std.ArrayList(u8), d: Dist, none: ?f64, abstain: bool) !void {
    try out.appendSlice(a, "{\"type\": \"choice\", \"choice\": ");
    if (abstain) try out.appendSlice(a, "null") else try jsonString(a, out, d.keys[argmax(d.p)]);
    try out.appendSlice(a, ", \"confidence\": ");
    try pyFloat(a, out, choiceConfidence(d.p));
    try out.appendSlice(a, ", \"probabilities\": {");
    for (d.keys, d.p, 0..) |k, v, i| {
        if (i > 0) try out.appendSlice(a, ", ");
        try jsonString(a, out, k);
        try out.appendSlice(a, ": ");
        try pyFloat(a, out, v);
    }
    try out.append(a, '}');
    if (none) |x| {
        try out.appendSlice(a, ", \"none_probability\": ");
        try pyFloat(a, out, x);
    }
    try out.append(a, '}');
}

pub fn writeNoul(a: std.mem.Allocator, out: *std.ArrayList(u8), p_true: f64) !void {
    try out.appendSlice(a, "{\"type\": \"noul\", \"noul\": ");
    try pyFloat(a, out, p_true);
    try out.append(a, '}');
}

/// A score answer: the expected level, its confidence, the legend from the spec's own levels, per-level probabilities.
pub fn writeScore(a: std.mem.Allocator, out: *std.ArrayList(u8), spec: std.json.ObjectMap, p: []const f64) !void {
    var s: f64 = 0;
    for (p, 0..) |v, i| s += @as(f64, @floatFromInt(i)) * v;
    try out.appendSlice(a, "{\"type\": \"score\", \"score\": ");
    try pyFloat(a, out, s);
    try out.appendSlice(a, ", \"confidence\": ");
    try pyFloat(a, out, scoreConfidence(p));
    try out.appendSlice(a, ", \"legend\": {");
    const levels: []const std.json.Value = switch (getOr(spec, "criteria", "options") orelse .null) {
        .array => |l| l.items,
        .object => |o| blk: {
            const keys = try scoreKeys(a, o);
            const vals = try a.alloc(std.json.Value, keys.len);
            for (keys, vals) |k, *v| v.* = o.get(k).?;
            break :blk vals;
        },
        else => &.{},
    };
    for (p, 0..) |_, i| {
        if (i > 0) try out.appendSlice(a, ", ");
        try out.print(a, "\"{d}\": ", .{i});
        if (i < levels.len) try dumps(a, out, levels[i]) else try out.print(a, "\"{d}\"", .{i});
    }
    try out.appendSlice(a, "}, \"probabilities\": {");
    for (p, 0..) |v, i| {
        if (i > 0) try out.appendSlice(a, ", ");
        try out.print(a, "\"{d}\": ", .{i});
        try pyFloat(a, out, v);
    }
    try out.appendSlice(a, "}}");
}

/// What a question's read-out returns: one logit per listed letter, and the prompt's token count.
pub const Read = struct { z: []const f64, tokens: usize };

/// One question, answered (`Decider._run` for an Instant model): `reader.read(prompt_content, k)` is one forward.
/// Appends its answer JSON to `out` and returns the input tokens it read.
pub fn answer(a: std.mem.Allocator, out: *std.ArrayList(u8), folder: *const Folder, state: []const u8, q: Question, reader: anytype) !usize {
    switch (q.kind) {
        .only => |id| {
            try writeChoice(a, out, .{ .keys = &.{id}, .p = &.{1.0} }, null, false);
            return 0;
        },
        else => {},
    }
    var tokens: usize = 0;
    var row: Row = undefined;
    var first: ?Dist = null;
    switch (q.kind) {
        .row => |rw| row = rw,
        .knockout => |ko| {
            const reads = try a.alloc([]const f64, ko.groups.len);
            for (ko.groups, reads) |g, *p| {
                const rd = try reader.read(try content(a, state, g), g.options.len);
                tokens += rd.tokens;
                p.* = try probabilities(a, rd.z, folder.temp(.choice));
            }
            const f = try finalists(a, ko.groups, reads, folder.wide_keep, MAX_OPTIONS - @as(usize, @intFromBool(q.none)));
            first = f.first;
            var r: Refusal = .{};
            row = try fromSystemone(a, &r, q.spec, try subset(a, ko.crit, f.finalists), q.none);
        },
        .only => unreachable,
    }
    const rd = try reader.read(try content(a, state, row), row.options.len);
    tokens += rd.tokens;
    const p = try probabilities(a, rd.z, folder.temp(row.t));
    if (q.none) {
        const s = try splitNone(a, p);
        const listed: Dist = .{ .keys = try ids(a, row.options[0 .. row.options.len - 1]), .p = s.listed };
        try writeChoice(a, out, if (first) |f| try combine(a, listed, f, folder.wide_residual) else listed, s.none, s.abstain and q.null_ok);
    } else switch (row.t) {
        .noul => try writeNoul(a, out, p[0]),
        .score => try writeScore(a, out, q.spec, p),
        .choice => {
            const d: Dist = .{ .keys = try ids(a, row.options), .p = p };
            try writeChoice(a, out, if (first) |f| try combine(a, d, f, folder.wide_residual) else d, null, false);
        },
    }
    return tokens;
}

fn ids(a: std.mem.Allocator, opts: []const Option) ![]const []const u8 {
    const out = try a.alloc([]const u8, opts.len);
    for (opts, out) |o, *k| k.* = o.id;
    return out;
}

// ── tests ──

const testing = std.testing;

fn parseObj(a: std.mem.Allocator, json: []const u8) !std.json.ObjectMap {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{})).object;
}

test "startlux decide: Python float repr" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = .{ .{ 0.1, "0.1" }, .{ 1.0, "1.0" }, .{ 1e16, "1e+16" }, .{ 1.5e16, "1.5e+16" }, .{ 1e-05, "1e-05" }, .{ 0.0001, "0.0001" }, .{ 123456789.5, "123456789.5" }, .{ -2.5e-7, "-2.5e-07" }, .{ 1234567890123456.0, "1234567890123456.0" } };
    inline for (cases) |c| {
        var out: std.ArrayList(u8) = .empty;
        try pyFloat(a, &out, c[0]);
        try testing.expectEqualStrings(c[1], out.items);
    }
}

test "startlux decide: a JSON state is json.dumps with array indices from eight items" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"a\":[1,2],\"b\":[{\"x\":1},2,3,4,5,6,7,\"ü\"],\"c\":1.10}", .{});
    try testing.expectEqualStrings(
        "{\"a\": [1, 2], \"b\": [{\"_index\": 0, \"x\": 1}, {\"_index\": 1, \"value\": 2}, {\"_index\": 2, \"value\": 3}, {\"_index\": 3, \"value\": 4}, {\"_index\": 4, \"value\": 5}, {\"_index\": 5, \"value\": 6}, {\"_index\": 6, \"value\": 7}, {\"_index\": 7, \"value\": \"ü\"}], \"c\": 1.1}",
        try stateText(a, v),
    );
    try testing.expectEqualStrings("", try stateText(a, .null));
}

test "startlux decide: bare ids are hidden only when every listed option has a description" {
    try testing.expect(isBare("A") and isBare("(b)") and isBare("2.") and isBare("option 3") and isBare("opt_12") and isBare("Option12"));
    try testing.expect(!isBare("AB") and !isBare("1234") and !isBare("option") and !isBare("refund"));
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: Refusal = .{};
    const spec = try parseObj(a, "{\"instructions\":\"Capital?\",\"criteria\":{\"A\":\"Paris\",\"B\":\"Rome\"}}");
    try testing.expectEqualStrings("Evidence:\n(none)\n\nQuestion: Capital?\nOptions:\nA) Paris\nB) Rome\nC) None of the above", try content(a, "", try fromSystemone(a, &r, spec, null, true)));
    const mixed = try parseObj(a, "{\"instructions\":\" Team? \",\"criteria\":{\"billing\":\"money\",\"sales\":null,\"support\":\"Support\"}}");
    try testing.expectEqualStrings("Evidence:\nmail\n\nQuestion: Team?\nOptions:\nA) billing: money\nB) sales\nC) support", try content(a, "mail", try fromSystemone(a, &r, mixed, null, false)));
}

test "startlux decide: noul and score rows, levels in numeric key order" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: Refusal = .{};
    const noul = try parseObj(a, "{\"type\":\"bool\",\"criteria\":{\"true\":\"urgent\",\"false\":null}}");
    try testing.expectEqualStrings("Evidence:\ns\n\nQuestion: Which answer fits the evidence?\nOptions:\nA) yes: urgent\nB) no", try content(a, "s", try fromSystemone(a, &r, noul, null, false)));
    const score = try parseObj(a, "{\"type\":\"score\",\"instructions\":\"How urgent?\",\"criteria\":{\"10\":\"high\",\"2\":\"low\",\"5\":\"mid\"}}");
    try testing.expectEqualStrings("Evidence:\ns\n\nQuestion: How urgent?\nOptions:\nA) 0: low\nB) 1: mid\nC) 2: high", try content(a, "s", try fromSystemone(a, &r, score, null, false)));
}

test "startlux decide: malformed questions are refused with the reference's words" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const folder: Folder = .{};
    const cases = .{
        .{ "{}", "questions must be a non-empty object" },
        .{ "{\"q\":{\"type\":\"rank\",\"instructions\":\"x\"}}", "questions.q: unknown question type 'rank': use choice, noul or score" },
        .{ "{\"q\":{\"instructions\":\"x\"}}", "questions.q: a choice question needs criteria: {option: description or null} or a list of options" },
        .{ "{\"q\":{\"criteria\":[\"a\",\"b\"]}}", "questions.q: instructions are required for choice and score questions" },
        .{ "{\"q\":{\"instructions\":\"x\",\"criteria\":[\"a\",\"None of the above\"]}}", "questions.q: allow_none adds the option \"None of the above\" itself: remove the option of that name or leave allow_none out" },
        .{ "{\"q\":{\"type\":\"score\",\"instructions\":\"x\",\"criteria\":[1,2,3,4,5,6,7,8,9,10,11]}}", "questions.q: a score question needs 2 to 10 levels, got 11" },
        .{ "{\"q\":{\"instructions\":\"x\",\"allow_none\":1,\"criteria\":[\"a\",\"b\"]}}", "allow_none must be true or false, not 1" },
    };
    inline for (cases) |c| {
        var r: Refusal = .{};
        const qs = try std.json.parseFromSliceLeaky(std.json.Value, a, c[0], .{});
        try testing.expectError(error.StartluxRefused, prepare(a, &r, &folder, qs, .{}, 64));
        try testing.expectEqualStrings(c[1], r.msg);
    }
}

test "startlux decide: thinking, details and images are refused by name; flags default as the server's" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var r: Refusal = .{};
    const c = try controls(a, &r, try parseObj(a, "{\"think_mode\":\"never\"}"));
    try testing.expect(c.none_check and !c.allow_none);
    try testing.expectError(error.StartluxRefused, controls(a, &r, try parseObj(a, "{\"think_mode\":\"auto\"}")));
    try testing.expect(std.mem.startsWith(u8, r.msg, "this is an Instant model"));
    try testing.expectError(error.StartluxRefused, controls(a, &r, try parseObj(a, "{\"images\":[\"x\"]}")));
    try testing.expectError(error.StartluxRefused, controls(a, &r, try parseObj(a, "{\"return_details\":true}")));
    try testing.expectError(error.StartluxRefused, controls(a, &r, try parseObj(a, "{\"none_check\":\"yes\"}")));
    try testing.expectEqualStrings("none_check must be true or false, not 'yes'", r.msg);
}

test "startlux decide: knock-out groups, finalists and the residual share" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g = try knockoutGroups(a, 30, 25);
    try testing.expectEqual(@as(usize, 2), g.len);
    try testing.expectEqual([2]usize{ 0, 15 }, g[0]);
    try testing.expectEqual([2]usize{ 15, 30 }, g[1]);
    const first: Dist = .{ .keys = &.{ "a", "b", "c", "d" }, .p = &.{ 0.4, 0.1, 0.3, 0.2 } };
    const d = try combine(a, .{ .keys = &.{ "c", "a" }, .p = &.{ 0.75, 0.25 } }, first, 0.001);
    try testing.expectEqualStrings("c", d.keys[0]);
    try testing.expectApproxEqAbs(0.75 * 0.999, d.p[0], 1e-12);
    try testing.expectApproxEqAbs(0.001 * 0.1 / 0.3, d.p[2], 1e-12);
}

test "startlux decide: answers through a fake read-out: none_check reports none_probability, allow_none may abstain" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const folder: Folder = .{};
    const Fake = struct {
        z: []const f64,
        pub fn read(self: @This(), _: []const u8, k: usize) !Read {
            return .{ .z = self.z[0..k], .tokens = 10 };
        }
    };
    var r: Refusal = .{};
    const qs = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"t\":{\"instructions\":\"x\",\"criteria\":[\"a\",\"b\"]},\"n\":{\"type\":\"noul\"}}", .{});
    const prepared = try prepare(a, &r, &folder, qs, .{}, 64);
    const only = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"o\":{\"criteria\":[\"only\"]}}", .{});
    const single = try prepare(a, &r, &folder, only, .{ .none_check = false }, 64);
    var out: std.ArrayList(u8) = .empty;
    try testing.expectEqual(@as(usize, 10), try answer(a, &out, &folder, "s", prepared[0], Fake{ .z = &.{ 0, 0, 5 } }));
    try testing.expect(std.mem.indexOf(u8, out.items, "\"choice\": \"a\"") != null and std.mem.indexOf(u8, out.items, "none_probability") != null);
    out.clearRetainingCapacity();
    _ = try answer(a, &out, &folder, "s", prepared[1], Fake{ .z = &.{ 0, 0 } });
    try testing.expectEqualStrings("{\"type\": \"noul\", \"noul\": 0.5}", out.items);
    out.clearRetainingCapacity();
    try testing.expectEqual(@as(usize, 0), try answer(a, &out, &folder, "s", single[0], Fake{ .z = &.{} }));
    try testing.expectEqualStrings("{\"type\": \"choice\", \"choice\": \"only\", \"confidence\": 1.0, \"probabilities\": {\"only\": 1.0}}", out.items);

    const abstain = try prepare(a, &r, &folder, qs, .{ .allow_none = true }, 64);
    out.clearRetainingCapacity();
    _ = try answer(a, &out, &folder, "s", abstain[0], Fake{ .z = &.{ 0, 0, 5 } });
    try testing.expect(std.mem.indexOf(u8, out.items, "\"choice\": null") != null);
}

fn expectSameJson(want: std.json.Value, got: std.json.Value) !void {
    switch (want) {
        .object => |w| {
            try testing.expect(got == .object);
            try testing.expectEqual(w.count(), got.object.count());
            var it = w.iterator();
            while (it.next()) |kv| try expectSameJson(kv.value_ptr.*, got.object.get(kv.key_ptr.*) orelse return error.MissingKey);
        },
        .string => |s| try testing.expectEqualStrings(s, got.string),
        .null => try testing.expect(got == .null),
        .bool => |b| try testing.expectEqual(b, got.bool),
        else => try testing.expectApproxEqAbs(number(want).?, number(got).?, 1e-9),
    }
}

// Bar: every prompt we build is one the reference read, and its own letter logits through our read-out give its
// answers (to 1e-9) and its token count.
test "startlux decide: the reference's prompts, read with its own logits, give its answers" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try std.json.parseFromSliceLeaky(std.json.Value, a, @embedFile("fixtures/cases.json"), .{});
    const Fixture = struct {
        reads: []const std.json.Value,
        pub fn read(self: @This(), c: []const u8, k: usize) !Read {
            const prompt = try std.mem.concat(testing.allocator, u8, &.{ FRAME_HEAD, c, FRAME_TAIL });
            defer testing.allocator.free(prompt);
            for (self.reads) |r| if (std.mem.eql(u8, r.object.get("prompt").?.string, prompt)) {
                const zs = r.object.get("z").?.array.items;
                try testing.expectEqual(k, zs.len);
                const z = try testing.allocator.alloc(f64, k);
                for (zs, z) |x, *o| o.* = number(x).?;
                zbufs.append(testing.allocator, z) catch unreachable;
                return .{ .z = z, .tokens = r.object.get("ids").?.array.items.len };
            };
            std.debug.print("not a reference prompt:\n{s}\n", .{prompt});
            return error.PromptNotInFixture;
        }
        var zbufs: std.ArrayList([]f64) = .empty;
    };
    defer {
        for (Fixture.zbufs.items) |z| testing.allocator.free(z);
        Fixture.zbufs.deinit(testing.allocator);
    }
    const folder: Folder = .{ .temperature = .{ 1.1014, 1.1374, 1.3396 } };
    for (fx.object.get("cases").?.array.items) |c| {
        const body = c.object.get("body").?.object;
        var r: Refusal = .{};
        const ctl = try controls(a, &r, body);
        const state = try stateText(a, body.get("state").?);
        const qs = try prepare(a, &r, &folder, body.get("questions").?, ctl, 64);
        const want = c.object.get("answers").?.object;
        var tokens: usize = 0;
        for (qs) |q| {
            var out: std.ArrayList(u8) = .empty;
            tokens += try answer(a, &out, &folder, state, q, Fixture{ .reads = c.object.get("reads").?.array.items });
            try expectSameJson(want.get(q.key).?, try std.json.parseFromSliceLeaky(std.json.Value, a, out.items, .{}));
        }
        try testing.expectEqual(@as(usize, @intCast(c.object.get("usage").?.object.get("input_tokens").?.integer)), tokens);
    }
}

test "startlux decide: a folder naming another prompt_format is not read as StartLux" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try testing.expectError(error.StartluxUnknownPromptFormat, Folder.parse(arena.allocator(), "{\"temperature_by_type\": {}, \"prompt_format\": \"jev_render_v3\"}"));
}
