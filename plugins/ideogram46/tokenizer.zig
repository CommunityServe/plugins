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
    parsed: std.json.Parsed(std.json.Value),
    vocab: std.StringHashMap(u32),
    merges: std.StringHashMap(u32), // "left right" -> rank
    merge_keys_owned: std.ArrayListUnmanaged([]u8),
    added: []AddedTok,
    enc: ByteEnc,
    a: std.mem.Allocator,

    pub fn load(a: std.mem.Allocator, json_bytes: []const u8) !Tokenizer {
        var parsed = std.json.parseFromSlice(std.json.Value, a, json_bytes, .{}) catch return error.InvalidTokenizer;
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.InvalidTokenizer;
        const root = parsed.value.object;
        const model_val = root.get("model") orelse return error.InvalidTokenizer;
        if (model_val != .object) return error.InvalidTokenizer;
        const vocab_val = model_val.object.get("vocab") orelse return error.InvalidTokenizer;
        if (vocab_val != .object) return error.InvalidTokenizer;
        var vocab = std.StringHashMap(u32).init(a);
        errdefer vocab.deinit();
        var vit = vocab_val.object.iterator();
        while (vit.next()) |e| {
            if (e.value_ptr.* != .integer) return error.InvalidTokenizer;
            const iv = e.value_ptr.*.integer;
            if (iv < 0 or iv > std.math.maxInt(u32)) return error.InvalidTokenizer;
            try vocab.put(e.key_ptr.*, @intCast(iv));
        }
        const merges_val = model_val.object.get("merges") orelse return error.InvalidTokenizer;
        if (merges_val != .array) return error.InvalidTokenizer;
        var merges = std.StringHashMap(u32).init(a);
        errdefer merges.deinit();
        var owned: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer {
            for (owned.items) |k| a.free(k);
            owned.deinit(a);
        }
        for (merges_val.array.items, 0..) |m, i| {
            if (i > std.math.maxInt(u32)) return error.InvalidTokenizer;
            const rank: u32 = @intCast(i);
            switch (m) {
                .string => |s| try merges.put(s, rank),
                .array => |arr| {
                    if (arr.items.len != 2 or arr.items[0] != .string or arr.items[1] != .string) return error.InvalidTokenizer;
                    const key = try std.fmt.allocPrint(a, "{s} {s}", .{ arr.items[0].string, arr.items[1].string });
                    errdefer a.free(key);
                    if (merges.getPtr(key)) |slot| {
                        slot.* = rank;
                        a.free(key);
                    } else {
                        try merges.put(key, rank);
                        try owned.append(a, key);
                    }
                },
                else => return error.InvalidTokenizer,
            }
        }
        var added = std.ArrayList(AddedTok).empty;
        errdefer added.deinit(a);
        if (root.get("added_tokens")) |at| {
            if (at != .array) return error.InvalidTokenizer;
            for (at.array.items) |tok| {
                if (tok != .object) return error.InvalidTokenizer;
                const o = tok.object;
                const cv = o.get("content") orelse return error.InvalidTokenizer;
                const idv = o.get("id") orelse return error.InvalidTokenizer;
                if (cv != .string or idv != .integer) return error.InvalidTokenizer;
                if (cv.string.len == 0 or idv.integer < 0 or idv.integer > std.math.maxInt(u32)) return error.InvalidTokenizer;
                try added.append(a, .{ .content = cv.string, .id = @intCast(idv.integer) });
            }
        }
        const items = try added.toOwnedSlice(a);
        errdefer a.free(items);
        // longest first so prefix matches prefer the longer special token
        std.mem.sort(AddedTok, items, {}, struct {
            fn lt(_: void, x: AddedTok, y: AddedTok) bool {
                return x.content.len > y.content.len;
            }
        }.lt);
        return .{
            .parsed = parsed,
            .vocab = vocab,
            .merges = merges,
            .merge_keys_owned = owned,
            .added = items,
            .enc = gpt2ByteEnc(),
            .a = a,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.vocab.deinit();
        self.merges.deinit();
        for (self.merge_keys_owned.items) |k| self.a.free(k);
        self.merge_keys_owned.deinit(self.a);
        self.a.free(self.added);
        self.parsed.deinit();
    }

    pub fn encode(self: *const Tokenizer, text: []const u8) ![]u32 {
        var arena = std.heap.ArenaAllocator.init(self.a);
        defer arena.deinit();
        const aa = arena.allocator();
        var out = std.ArrayList(u32).empty;
        errdefer out.deinit(self.a);
        var scratch = std.ArrayList(u8).empty;
        defer scratch.deinit(self.a);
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
            if (plain_end > pos) try self.encodePlain(aa, text[pos..plain_end], &scratch, &out);
            if (best) |tok| {
                try out.append(self.a, tok.id);
                pos = plain_end + tok.content.len;
            } else pos = text.len;
        }
        return out.toOwnedSlice(self.a);
    }

    fn encodePlain(self: *const Tokenizer, aa: std.mem.Allocator, text: []const u8, scratch: *std.ArrayList(u8), out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            const start = i;
            i = self.nextChunk(text, i);
            if (i == start) i += 1;
            try self.encodeChunk(aa, text[start..i], scratch, out);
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
                const ns = c0.n;
                if (w - ns > i) return w - ns;
                return w;
            }
            return i + c0.n;
        }
        return i + c0.n;
    }

    const PairCand = struct {
        rank: u32,
        left: u32,
        right: u32,
        lv: u32,
        rv: u32,
    };

    const Node = struct {
        text: []const u8,
        prev: i32 = -1,
        next: i32 = -1,
        version: u32 = 0,
        alive: bool = true,
    };

    fn candLess(x: PairCand, y: PairCand) bool {
        if (x.rank != y.rank) return x.rank < y.rank;
        if (x.left != y.left) return x.left < y.left;
        return x.right < y.right;
    }

    fn heapPush(h: *std.ArrayListUnmanaged(PairCand), aa: std.mem.Allocator, c: PairCand) !void {
        try h.append(aa, c);
        var i = h.items.len - 1;
        while (i > 0) {
            const p = (i - 1) / 2;
            if (!candLess(h.items[i], h.items[p])) break;
            std.mem.swap(PairCand, &h.items[i], &h.items[p]);
            i = p;
        }
    }

    fn heapPop(h: *std.ArrayListUnmanaged(PairCand)) ?PairCand {
        if (h.items.len == 0) return null;
        const top = h.items[0];
        const last = h.pop().?;
        if (h.items.len > 0) {
            h.items[0] = last;
            var i: usize = 0;
            while (true) {
                const l = i * 2 + 1;
                const r = l + 1;
                var best = i;
                if (l < h.items.len and candLess(h.items[l], h.items[best])) best = l;
                if (r < h.items.len and candLess(h.items[r], h.items[best])) best = r;
                if (best == i) break;
                std.mem.swap(PairCand, &h.items[i], &h.items[best]);
                i = best;
            }
        }
        return top;
    }

    fn pairRank(self: *const Tokenizer, left: []const u8, right: []const u8, scratch: *std.ArrayList(u8)) !?u32 {
        scratch.clearRetainingCapacity();
        try scratch.appendSlice(self.a, left);
        try scratch.append(self.a, ' ');
        try scratch.appendSlice(self.a, right);
        return self.merges.get(scratch.items);
    }

    fn pushPair(self: *const Tokenizer, nodes: []Node, l: i32, r: i32, heap: *std.ArrayListUnmanaged(PairCand), aa: std.mem.Allocator, scratch: *std.ArrayList(u8)) !void {
        if (l < 0 or r < 0) return;
        const li: usize = @intCast(l);
        const ri: usize = @intCast(r);
        if (!nodes[li].alive or !nodes[ri].alive) return;
        if (nodes[li].next != r) return;
        if (try self.pairRank(nodes[li].text, nodes[ri].text, scratch)) |rank| {
            try heapPush(heap, aa, .{ .rank = rank, .left = @intCast(l), .right = @intCast(r), .lv = nodes[li].version, .rv = nodes[ri].version });
        }
    }

    fn encodeChunk(self: *const Tokenizer, aa: std.mem.Allocator, chunk: []const u8, scratch: *std.ArrayList(u8), out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;
        const nodes = try aa.alloc(Node, chunk.len);
        for (chunk, 0..) |b, i| {
            const l = self.enc.len[b];
            nodes[i] = .{
                .text = self.enc.buf[b][0..l],
                .prev = if (i == 0) -1 else @intCast(i - 1),
                .next = if (i + 1 < chunk.len) @intCast(i + 1) else -1,
            };
        }
        var heap: std.ArrayListUnmanaged(PairCand) = .empty;
        for (0..chunk.len - 1) |i| try self.pushPair(nodes, @intCast(i), @intCast(i + 1), &heap, aa, scratch);
        while (heapPop(&heap)) |cand| {
            const li: usize = cand.left;
            const ri: usize = cand.right;
            if (ri >= nodes.len or li >= nodes.len) continue;
            if (!nodes[li].alive or !nodes[ri].alive) continue;
            if (nodes[li].next != @as(i32, @intCast(ri))) continue;
            if (nodes[li].version != cand.lv or nodes[ri].version != cand.rv) continue;
            const merged = try std.fmt.allocPrint(aa, "{s}{s}", .{ nodes[li].text, nodes[ri].text });
            nodes[li].text = merged;
            nodes[li].version += 1;
            nodes[li].next = nodes[ri].next;
            if (nodes[ri].next >= 0) nodes[@intCast(nodes[ri].next)].prev = @intCast(li);
            nodes[ri].alive = false;
            // Only the pairs touching the merged node changed.
            try self.pushPair(nodes, nodes[li].prev, @intCast(li), &heap, aa, scratch);
            try self.pushPair(nodes, @intCast(li), nodes[li].next, &heap, aa, scratch);
        }
        var idx: i32 = 0;
        while (idx >= 0) {
            const ni: usize = @intCast(idx);
            if (self.vocab.get(nodes[ni].text)) |id| try out.append(self.a, id);
            idx = nodes[ni].next;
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

test "malformed tokenizer JSON is a named error, not a trap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad = [_][]const u8{
        "{}",
        "{\"model\":[]}",
        "{\"model\":{\"vocab\":[]}}",
        "{\"model\":{\"vocab\":{\"a\":\"x\"},\"merges\":[]}}",
        "{\"model\":{\"vocab\":{},\"merges\":[[\"a\"]]}}",
        "{\"model\":{\"vocab\":{},\"merges\":[]},\"added_tokens\":[{\"content\":\"\",\"id\":1}]}",
        "{\"model\":{\"vocab\":{},\"merges\":[]},\"added_tokens\":[{\"content\":\"x\",\"id\":-1}]}",
    };
    for (bad) |s| {
        try std.testing.expectError(error.InvalidTokenizer, Tokenizer.load(a, s));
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
