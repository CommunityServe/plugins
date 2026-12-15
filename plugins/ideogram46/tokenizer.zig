//! Minimal Qwen2 BPE: loads tokenizer.json (vocab + merges), greedy longest-match with
//! merge application. Enough for prompt encoding; no decoding needed.

const std = @import("std");

pub const Tokenizer = struct {
    vocab: std.StringHashMap(u32),
    merges: std.StringHashMap(u32), // "a b" -> rank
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
            const s = m.string;
            try merges.put(s, @intCast(i));
        }
        return .{ .vocab = vocab, .merges = merges, .a = a };
    }

    pub fn encode(self: *const Tokenizer, text: []const u8) ![]u32 {
        var out = std.ArrayList(u32).empty;
        // split into words on whitespace (Qwen2 pre-tokenizer is regex; whitespace split is close enough for prompts)
        var it = std.mem.tokenizeAny(u8, text, " \t\n\r");
        while (it.next()) |word| {
            const ids = try self.encodeWord(word);
            try out.appendSlice(self.a, ids);
            self.a.free(ids);
        }
        return out.toOwnedSlice(self.a);
    }

    fn encodeWord(self: *const Tokenizer, word: []const u8) ![]u32 {
        // greedy: split into chars, then repeatedly merge the adjacent pair with the lowest rank
        var syms = std.ArrayList([]const u8).empty;
        var i: usize = 0;
        while (i < word.len) {
            const l = std.unicode.utf8ByteSequenceLength(word[i]) catch 1;
            try syms.append(self.a, word[i..][0..l]);
            i += l;
        }
        while (syms.items.len > 1) {
            var best: ?usize = null;
            var best_rank: u32 = std.math.maxInt(u32);
            for (0..syms.items.len - 1) |j| {
                const key = try std.fmt.allocPrint(self.a, "{s} {s}", .{ syms.items[j], syms.items[j + 1] });
                if (self.merges.get(key)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best = j;
                    }
                }
                self.a.free(key);
            }
            const j = best orelse break;
            const merged = try std.fmt.allocPrint(self.a, "{s}{s}", .{ syms.items[j], syms.items[j + 1] });
            _ = syms.orderedRemove(j + 1);
            syms.items[j] = merged;
        }
        var out = std.ArrayList(u32).empty;
        for (syms.items) |s| {
            const id = self.vocab.get(s) orelse continue;
            try out.append(self.a, id);
        }
        return out.toOwnedSlice(self.a);
    }
};