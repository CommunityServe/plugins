//! Qwen byte-level BPE tokenizer (tokenizer.json): added special tokens, Qwen2 regex
//! pretokenizer (ASCII + common Unicode approximation), GPT-2 byte encoder, merge ranks.
//! Also builds the JSON caption and chat wrapper the reference pipeline tokenizes.

const std = @import("std");

const AddedTok = struct { content: []const u8, id: u32 };

const ByteEnc = struct {
    buf: [256][4]u8,
    len: [256]u8,
};

fn gpt2ByteEnc() ByteEnc {
    var enc: ByteEnc = undefined;
    var used: [256]bool = @splat(false);
    // identity bytes: 33..126, 161..172, 174..255
    for (0..256) |b| {
        if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255)) used[b] = true;
    }
    var n: u21 = 0;
    for (0..256) |b| {
        const cp: u21 = if (used[b]) @intCast(b) else blk: {
            const c: u21 = 256 + n;
            n += 1;
            break :blk c;
        };
        var tmp: [4]u8 = undefined;
        const l = std.unicode.utf8Encode(cp, &tmp) catch 1;
        @memcpy(enc.buf[b][0..l], tmp[0..l]);
        enc.len[b] = @intCast(l);
    }
    return enc;
}

const CLS = enum { letter, number, space, crlf, other };

fn isUnicodeSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn cpClass(cp: u21) CLS {
    if (cp == '\r' or cp == '\n') return .crlf;
    if (isUnicodeSpace(cp)) return .space;
    if (cp >= '0' and cp <= '9') return .number;
    // ASCII letters
    if ((cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z')) return .letter;
    if (cp < 0x80) return .other;
    // Common Unicode letter ranges (approximate \p{L}); numbers handled broadly too.
    if ((cp >= 0x00C0 and cp <= 0x02AF) or (cp >= 0x0370 and cp <= 0x1FFF) or
        (cp >= 0x2C00 and cp <= 0x2FEF) or (cp >= 0x3040 and cp <= 0xD7FF) or
        (cp >= 0xF900 and cp <= 0xFDCF) or (cp >= 0xFDF0 and cp <= 0xFFEF) or
        (cp >= 0x10000 and cp <= 0x1FFFF)) return .letter;
    if (cp >= 0x1C50 and cp <= 0x1CBF) return .number;
    return .other;
}

fn decodeCp(text: []const u8, i: usize) struct { cp: u21, n: usize } {
    const l = std.unicode.utf8ByteSequenceLength(text[i]) catch return .{ .cp = text[i], .n = 1 };
    if (i + l > text.len) return .{ .cp = text[i], .n = 1 };
    const cp = std.unicode.utf8Decode(text[i..][0..l]) catch return .{ .cp = text[i], .n = 1 };
    return .{ .cp = cp, .n = l };
}

pub const Tokenizer = struct {
    vocab: std.StringHashMap(u32),
    merges: std.StringHashMap(u32), // "left right" -> rank
    added: []AddedTok,
    enc: ByteEnc,
    a: std.mem.Allocator,

    pub fn load(a: std.mem.Allocator, json_bytes: []const u8) !Tokenizer {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        const root = parsed.value.object;
        var vocab = std.StringHashMap(u32).init(a);
        const model = root.getPtr("model").?;
        const mv = model.object.get("vocab").?.object;
        var it = mv.iterator();
        while (it.next()) |e| try vocab.put(e.key_ptr.*, @intCast(e.value_ptr.*.integer));
        var merges = std.StringHashMap(u32).init(a);
        const ml = model.object.get("merges").?.array;
        for (ml.items, 0..) |m, i| {
            switch (m) {
                .string => |s| try merges.put(s, @intCast(i)),
                .array => |arr| {
                    if (arr.items.len >= 2) {
                        const key = try std.fmt.allocPrint(a, "{s} {s}", .{ arr.items[0].string, arr.items[1].string });
                        try merges.put(key, @intCast(i));
                    }
                },
                else => {},
            }
        }
        var added = std.ArrayList(AddedTok).empty;
        if (root.get("added_tokens")) |at| {
            for (at.array.items) |tok| {
                const o = tok.object;
                const content = o.get("content").?.string;
                const id: u32 = @intCast(o.get("id").?.integer);
                try added.append(a, .{ .content = content, .id = id });
            }
        }
        // longest first so prefix matches prefer the longer special token
        const items = try added.toOwnedSlice(a);
        std.mem.sort(AddedTok, items, {}, struct {
            fn lt(_: void, x: AddedTok, y: AddedTok) bool {
                return x.content.len > y.content.len;
            }
        }.lt);
        return .{ .vocab = vocab, .merges = merges, .added = items, .enc = gpt2ByteEnc(), .a = a };
    }

    pub fn encode(self: *const Tokenizer, text: []const u8) ![]u32 {
        var arena = std.heap.ArenaAllocator.init(self.a);
        defer arena.deinit();
        const aa = arena.allocator();
        var out = std.ArrayList(u32).empty;
        var pos: usize = 0;
        while (pos < text.len) {
            // next added special token match
            var best: ?AddedTok = null;
            var best_at: usize = text.len;
            for (self.added) |tok| {
                if (std.mem.indexOfPos(u8, text, pos, tok.content)) |idx| {
                    if (idx < best_at) {
                        best_at = idx;
                        best = tok;
                    }
                }
            }
            const plain_end = if (best != null) best_at else text.len;
            if (plain_end > pos) try self.encodePlain(aa, text[pos..plain_end], &out);
            if (best) |tok| {
                try out.append(self.a, tok.id);
                pos = plain_end + tok.content.len;
            } else pos = text.len;
        }
        return out.toOwnedSlice(self.a);
    }

    fn encodePlain(self: *const Tokenizer, aa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            i = self.nextChunk(text, i);
            if (i == start) i += 1;
            try self.encodeChunk(aa, text[start..i], out);
        }
    }

    /// Approximates the Qwen2 pretokenizer regex; returns the end byte of the chunk at `i`.
    fn nextChunk(self: *const Tokenizer, text: []const u8, i: usize) usize {
        _ = self;
        const c0 = decodeCp(text, i);
        // 1. contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0.cp == '\'') {
            const rest = text[i + 1 ..];
            const opts = [_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" };
            for (opts) |o| {
                if (rest.len >= o.len) {
                    var ok = true;
                    for (o, 0..) |ch, k| {
                        if (std.ascii.toLower(rest[k]) != ch) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok) return i + 1 + o.len;
                }
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        var j = i;
        const cl0 = cpClass(c0.cp);
        if (cl0 == .letter) {
            j = i + c0.n;
            while (j < text.len) {
                const c = decodeCp(text, j);
                if (cpClass(c.cp) != .letter) break;
                j += c.n;
            }
            return j;
        }
        if (cl0 != .crlf and cl0 != .number) {
            // optional single char followed by letters
            const c1 = if (i + c0.n < text.len) decodeCp(text, i + c0.n) else null;
            if (c1 != null and cpClass(c1.?.cp) == .letter) {
                j = i + c0.n + c1.?.n;
                while (j < text.len) {
                    const c = decodeCp(text, j);
                    if (cpClass(c.cp) != .letter) break;
                    j += c.n;
                }
                return j;
            }
        }
        // 3. \p{N} single
        if (cl0 == .number) return i + c0.n;
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            var k = i;
            if (c0.cp == ' ') k = i + 1;
            if (k < text.len) {
                const ck = decodeCp(text, k);
                if (cpClass(ck.cp) == .other) {
                    var e = k + ck.n;
                    while (e < text.len) {
                        const c = decodeCp(text, e);
                        if (cpClass(c.cp) != .other) break;
                        e += c.n;
                    }
                    while (e < text.len) {
                        const c = decodeCp(text, e);
                        if (cpClass(c.cp) != .crlf) break;
                        e += c.n;
                    }
                    return e;
                }
            }
        }
        // whitespace rules
        if (cl0 == .space or cl0 == .crlf) {
            var w = i;
            var last_nl: ?usize = null;
            while (w < text.len) {
                const c = decodeCp(text, w);
                if (cpClass(c.cp) != .space and cpClass(c.cp) != .crlf) break;
                if (cpClass(c.cp) == .crlf) last_nl = w + c.n;
                w += c.n;
            }
            // 5. \s*[\r\n]+
            if (last_nl) |ln| return ln;
            // 6. \s+(?!\S)
            if (w >= text.len) return w;
            if (w > i) {
                // matches all but the last whitespace char when followed by non-space
                const ns = c0.n;
                if (w - ns > i) return w - ns;
                // single whitespace followed by non-space: 7. \s+
                return w;
            }
            return i + c0.n;
        }
        // Fallback: one codepoint
        return i + c0.n;
    }

    fn encodeChunk(self: *const Tokenizer, aa: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        // initial symbols: one GPT-2 byte-encoded unicode string per byte
        var syms = std.ArrayList([]const u8).empty;
        for (chunk) |b| {
            const l = self.enc.len[b];
            const s = try aa.alloc(u8, l);
            @memcpy(s, self.enc.buf[b][0..l]);
            try syms.append(aa, s);
        }
        while (syms.items.len > 1) {
            var best: ?usize = null;
            var best_rank: u32 = std.math.maxInt(u32);
            for (0..syms.items.len - 1) |j| {
                const key = try std.fmt.allocPrint(aa, "{s} {s}", .{ syms.items[j], syms.items[j + 1] });
                if (self.merges.get(key)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best = j;
                    }
                }
            }
            const j = best orelse break;
            const merged = try std.fmt.allocPrint(aa, "{s}{s}", .{ syms.items[j], syms.items[j + 1] });
            _ = syms.orderedRemove(j + 1);
            syms.items[j] = merged;
        }
        for (syms.items) |s| {
            if (self.vocab.get(s)) |id| try out.append(self.a, id);
        }
    }
};

// ── caption + chat wrapper (mirrors server.py caption_from_prompt / pipeline._tokenize) ──

fn appendHex4(out: *std.ArrayList(u8), a: std.mem.Allocator, v: u21) !void {
    const hex = "0123456789abcdef";
    try out.appendSlice(a, "\\u");
    try out.append(a, hex[@intCast((v >> 12) & 15)]);
    try out.append(a, hex[@intCast((v >> 8) & 15)]);
    try out.append(a, hex[@intCast((v >> 4) & 15)]);
    try out.append(a, hex[@intCast(v & 15)]);
}

fn appendPyJsonString(out: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try out.append(a, '"');
    var i: usize = 0;
    while (i < s.len) {
        const c = decodeCp(s, i);
        i += c.n;
        switch (c.cp) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0C => try out.appendSlice(a, "\\f"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (c.cp < 0x20) {
                    try appendHex4(out, a, c.cp);
                } else if (c.cp < 0x80) {
                    try out.append(a, @intCast(c.cp));
                } else if (c.cp <= 0xFFFF) {
                    try appendHex4(out, a, c.cp);
                } else {
                    const v = c.cp - 0x10000;
                    const hi: u21 = 0xD800 + (v >> 10);
                    const lo: u21 = 0xDC00 + (v & 0x3FF);
                    try appendHex4(out, a, hi);
                    try appendHex4(out, a, lo);
                }
            },
        }
    }
    try out.append(a, '"');
}

/// server.py caption_from_prompt(prompt), serialized with Python json.dumps defaults.
pub fn buildCaption(a: std.mem.Allocator, prompt: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"high_level_description\": ");
    try appendPyJsonString(&out, a, prompt);
    try out.appendSlice(a, ", \"style_description\": {\"aesthetics\": \"clean, high quality\", \"lighting\": \"soft natural light\", \"photo\": \"natural photographic style\", \"medium\": \"photograph\", \"color_palette\": [\"#C8642C\", \"#3B3026\"]}, \"compositional_deconstruction\": {\"background\": \"Simple, uncluttered background consistent with the subject.\", \"elements\": [{\"type\": \"obj\", \"bbox\": [100, 100, 900, 900], \"desc\": ");
    try appendPyJsonString(&out, a, prompt);
    try out.appendSlice(a, "}]}}");
    return out.toOwnedSlice(a);
}

/// pipeline._tokenize text wrapper for text-to-image (add_generation_prompt=true).
pub fn wrapChat(a: std.mem.Allocator, caption: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n", .{caption});
}

const tiny_tokenizer_json =
    \\{"model":{"vocab":{"Ġ":0,"h":1,"i":2,"hi":3,"!":4,"Ġ!":5,"'":6,"s":7,"'s":8,"t":9,"a":10,"b":11},"merges":[["h","i"],["Ġ","!"],["'","s"]]},"added_tokens":[{"content":"<|im_end|>","id":99}]}
;

test "byte-level BPE, pretokenizer splits and added special tokens" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try Tokenizer.load(a, tiny_tokenizer_json);
    const cases = [_]struct { text: []const u8, want: []const u32 }{
        .{ .text = " hi", .want = &.{ 0, 3 } },
        .{ .text = "it's", .want = &.{ 2, 9, 8 } },
        .{ .text = " !", .want = &.{5} },
        .{ .text = "a<|im_end|>b", .want = &.{ 10, 99, 11 } },
    };
    for (cases) |c| {
        const got = try tok.encode(c.text);
        try std.testing.expectEqualSlices(u32, c.want, got);
    }
}

test "caption JSON escaping matches Python json.dumps (ensure_ascii, default separators)" {
    const a = std.testing.allocator;
    const cap = try buildCaption(a, "he said \"hi\"\n\tcafé");
    defer a.free(cap);
    const want_head = "{\"high_level_description\": \"he said \\\"hi\\\"\\n\\tcaf\\u00e9\", \"style_description\": {\"aesthetics\": \"clean, high quality\", \"lighting\": \"soft natural light\", \"photo\": \"natural photographic style\", \"medium\": \"photograph\", \"color_palette\": [\"#C8642C\", \"#3B3026\"]}, \"compositional_deconstruction\": {\"background\": \"Simple, uncluttered background consistent with the subject.\", \"elements\": [{\"type\": \"obj\", \"bbox\": [100, 100, 900, 900], \"desc\": ";
    try std.testing.expect(std.mem.startsWith(u8, cap, want_head));
    try std.testing.expect(std.mem.endsWith(u8, cap, "\"}]}}"));
    const chat = try wrapChat(a, cap);
    defer a.free(chat);
    try std.testing.expect(std.mem.startsWith(u8, chat, "<|im_start|>user\n"));
    try std.testing.expect(std.mem.endsWith(u8, chat, "<|im_end|>\n<|im_start|>assistant\n"));
}
