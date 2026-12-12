//! The text frontend, stage 1. It runs tiktoken byte-BPE over `multilingual_zh_ja_yue_char_del.tiktoken` with
//! the GPT-2 split regex and the specials appended after the ranks, as `tokenizer_v25.py` and
//! `text_frontend_v25.py` do. Each batch carries one segment, and its `"<|lang|> text"` becomes BPE ids with
//! the stop_text id 1 appended. The `normalizer_v25` subset runs when the request leaves `text_normalization` on.
//!
//! Ported numerics, hand-rolled where Python uses a regex.
//!   `_load_encoding` in `tokenizer_v25.py`: the ranks as base64 token to rank, and the specials appended after
//!   the ranks in the reference order, which is 2 header, 99 language, 11 audio events, 4 emotions, 6 transcript,
//!   30 SPECIAL_TOKEN_N, 20 TTS vocals and 1501 timestamps at i*0.02. The explicit n_vocab is the vocab_size the
//!   manifest states. Published that is 60 509, the 58 836 ranks plus all 1 673 specials. The conformance
//!   fixture states 300, and the table truncates at its tail. A vocab_size the table cannot fill is refused by
//!   name.
//!   `resolve_v25_language`, `split_text_by_tokens` and `prepare_v25_tokens` in `text_frontend_v25.py`: the
//!   language resolve for zh, en and auto, the v25 normalizer callable, the lowercase for zh and en, the
//!   `<text|pron>` annotations, the `<|x|>` uppercase scrub, the `"<|lang|> "` prefix, the trailing stop_text,
//!   and the budget split. In the split, protected spans stay atomic, punctuation stays with its part, overruns
//!   split per character and the chunks pack greedily.
//!   `IndexTTS25TextNormalizer.__call__` in `normalizer_v25.py`, with `EMOJI_RANGES`, `remove_emoji` and the
//!   class `TextNormalizer` in `normalize.py`: the basic, TN-less subset.

const std = @import("std");
const config = @import("config.zig");

pub const Lang = config.Lang;

/// One speakable segment. It holds the token ids, the text tokens with stop_text appended, and the language row
/// of `lang_embedding.weight` that its `<|lang|>` marker selects.
pub const Segment = struct {
    ids: []const u32,
    lang_id: u32,
};

/// The reference `LANGUAGE_CODES` from `tokenizer_v25.py`, and `LANGUAGE_IDS` is this index.
/// The first 99 name the `<|lang|>` specials.
pub const lang_codes = [_][]const u8{
    "en",     "zh",   "de",      "es",    "ru",    "ko",     "fr", "ja", "pt", "tr",
    "pl",     "ca",   "nl",      "ar",    "sv",    "it",     "id", "hi", "fi", "vi",
    "he",     "uk",   "el",      "ms",    "cs",    "ro",     "da", "hu", "ta", "no",
    "th",     "ur",   "hr",      "bg",    "lt",    "la",     "mi", "ml", "cy", "sk",
    "te",     "fa",   "lv",      "bn",    "sr",    "az",     "sl", "kn", "et", "mk",
    "br",     "eu",   "is",      "hy",    "ne",    "mn",     "bs", "kk", "sq", "sw",
    "gl",     "mr",   "pa",      "si",    "km",    "sn",     "yo", "so", "af", "oc",
    "ka",     "be",   "tg",      "sd",    "gu",    "am",     "yi", "lo", "uz", "fo",
    "ht",     "ps",   "tk",      "nn",    "mt",    "sa",     "lb", "my", "bo", "tl",
    "mg",     "as",   "tt",      "haw",   "ln",    "ha",     "ba", "jw", "su", "yue",
    "minnan", "wuyu", "dialect", "zh/en", "en/zh", "common",
};
pub const num_language_specials: usize = 99;

const audio_events = [_][]const u8{ "ASR", "AED", "SER", "Speech", "/Speech", "BGM", "/BGM", "Laughter", "/Laughter", "Applause", "/Applause" };
const emotions = [_][]const u8{ "HAPPY", "SAD", "ANGRY", "NEUTRAL" };
const transcript_specials = [_][]const u8{ "translate", "transcribe", "startoflm", "startofprev", "nospeech", "notimestamps" };
const tts_vocals = [_][]const u8{ "TTS/B", "TTS/O", "TTS/Q", "TTS/A", "TTS/CO", "TTS/CL", "TTS/H" };
pub const full_specials: usize = 2 + num_language_specials + audio_events.len + emotions.len +
    transcript_specials.len + 30 + tts_vocals.len + 13 + 1501;

/// The specials a pack's vocab must hold: `endoftext`, `startoftranscript`, `en` and `zh`.
const required_specials: usize = 4;

comptime {
    std.debug.assert(full_specials == 1673);
}

/// The k-th special's inner name, as `_special_token_strings` in `tokenizer_v25.py` lists them. Static rows
/// return literals. The 1501 timestamps, `<|0.00|>` … `<|30.00|>`, format into `buf` with exact integer math,
/// since i*0.02 to two decimals is i*2 hundredths.
fn specialName(k: usize, buf: []u8) []const u8 {
    if (k == 0) return "endoftext";
    if (k == 1) return "startoftranscript";
    if (k < 2 + num_language_specials) return lang_codes[k - 2];
    var at = 2 + num_language_specials;
    if (k < at + audio_events.len) return audio_events[k - at];
    at += audio_events.len;
    if (k < at + emotions.len) return emotions[k - at];
    at += emotions.len;
    if (k < at + transcript_specials.len) return transcript_specials[k - at];
    at += transcript_specials.len;
    if (k < at + 30) return std.fmt.bufPrint(buf, "SPECIAL_TOKEN_{d}", .{k - at + 1}) catch unreachable;
    at += 30;
    if (k < at + tts_vocals.len) return tts_vocals[k - at];
    at += tts_vocals.len;
    if (k < at + 13) return std.fmt.bufPrint(buf, "TTS/SP{d:0>2}", .{k - at + 1}) catch unreachable;
    at += 13;
    const hundredths = (k - at) * 2;
    return std.fmt.bufPrint(buf, "{d}.{d:0>2}", .{ hundredths / 100, hundredths % 100 }) catch unreachable;
}

const default_tokenizer_name = "multilingual_zh_ja_yue_char_del.tiktoken"; // model_version.V25_TOKENIZER
const default_vocab: usize = 60509; // model_version.V25_TEXT_VOCAB_SIZE

const max_rank_sent: u32 = std.math.maxInt(u32);

pub const Frontend = struct {
    /// Owns the rank keys, the truncated specials' strings and both maps' storage. The maps are unmanaged on
    /// purpose. `self.arena.allocator()` inside `load` or `loadBytes` addresses the frame-local `self`, and a
    /// managed map would keep writing through it after the return.
    arena: std.heap.ArenaAllocator,
    ranks: std.StringHashMapUnmanaged(u32),
    /// Maps a full special string, `<|endoftext|>`, `<|zh|>` or any other, to its id. The table is truncated at
    /// the pack's vocab.
    specials: std.StringHashMapUnmanaged(u32),
    cfg: config.Config,
    n_vocab: usize,
    /// Where the specials start, `max(len(ranks), max_rank + 1)`. The two terms are identical on the dense
    /// published table, and the toy fixture's sparse ranks push it past "hi"'s rank.
    first_special: usize,
    stop_text: u32,

    /// Reads `model_dir/<tokenizer filename from the manifest>` on the host, with no MLX.
    pub fn load(io: std.Io, alloc: std.mem.Allocator, model_dir: []const u8, cfg: *const config.Config) !Frontend {
        var self = Frontend{
            .arena = std.heap.ArenaAllocator.init(alloc),
            .ranks = .empty,
            .specials = .empty,
            .cfg = cfg.*,
            .n_vocab = 0,
            .first_special = 0,
            .stop_text = cfg.stop_text,
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();

        // The `tokenizer` block of `model_manifest.json`, which `build_v25_manifest` in `model_manifest.py`
        // writes, names the file and the vocab the specials table fills.
        const m = config.readManifest(io, a, model_dir) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound, error.BadPackConfig => config.Manifest{},
            else => return error.BadTokenizer,
        };
        const name = m.tokenizer_name orelse default_tokenizer_name;
        const want: usize = m.tokenizer_vocab orelse default_vocab;

        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ model_dir, name });
        const f = std.Io.Dir.openFileAbsolute(io, path, .{}) catch return error.BadTokenizer;
        defer f.close(io);
        var rb: [4096]u8 = undefined;
        var rs = f.reader(io, &rb);
        const bytes = rs.interface.allocRemaining(a, .limited(8 << 20)) catch return error.BadTokenizer;
        try self.loadRanksAndSpecials(a, bytes, want);
        return self;
    }

    /// Test entry point that builds from `.tiktoken` text directly, with no io and no files.
    pub fn loadBytes(alloc: std.mem.Allocator, tiktoken_text: []const u8, want_vocab: usize) !Frontend {
        var self = Frontend{
            .arena = std.heap.ArenaAllocator.init(alloc),
            .ranks = .empty,
            .specials = .empty,
            .cfg = .{},
            .n_vocab = 0,
            .first_special = 0,
            .stop_text = 1,
        };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        try self.loadRanksAndSpecials(a, tiktoken_text, want_vocab);
        return self;
    }

    pub fn deinit(self: *Frontend) void {
        self.arena.deinit();
        self.* = undefined;
    }

    fn loadRanksAndSpecials(self: *Frontend, a: std.mem.Allocator, bytes: []const u8, want: usize) !void {
        // Each `.tiktoken` line is `<base64 token> <rank>`, as `_load_encoding` in `tokenizer_v25.py` reads
        // them. base64 cannot contain a space, so the last space separates the pair.
        var max_rank: u64 = 0;
        var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
        while (lines.next()) |line_raw| {
            const line = std.mem.trimEnd(u8, line_raw, "\r ");
            if (line.len == 0) continue;
            const sp = std.mem.lastIndexOfScalar(u8, line, ' ') orelse return error.BadTokenizer;
            const rank_txt = std.mem.trimStart(u8, line[sp + 1 ..], " ");
            if (rank_txt.len == 0) return error.BadTokenizer;
            const rank = std.fmt.parseInt(u32, rank_txt, 10) catch return error.BadTokenizer;
            const n = std.base64.standard.Decoder.calcSizeForSlice(line[0..sp]) catch {
                // The published file carries one bare "=" line, rank 48474. The reference loads it through
                // base64's lenient mode as a token of zero bytes, which BPE cannot use. Skipping it keeps every
                // id identical, because the specials still start at max(len(ranks), max_rank + 1).
                continue;
            };
            const key = try a.alloc(u8, n);
            std.base64.standard.Decoder.decode(key, line[0..sp]) catch {
                a.free(key);
                return error.BadTokenizer;
            };
            const gop = try self.ranks.getOrPut(a, key);
            if (gop.found_existing) {
                a.free(key);
            }
            gop.value_ptr.* = rank; // a dict comprehension keeps the rank of the last line for a repeated token
            max_rank = @max(max_rank, rank);
        }
        const first: usize = @max(self.ranks.count(), @as(usize, @intCast(max_rank + 1)));
        if (want < first + required_specials) return error.BadTokenizer;
        const special_count = want - first;
        if (special_count > full_specials) return error.BadTokenizer;
        self.first_special = first;
        self.n_vocab = want;
        var buf: [32]u8 = undefined;
        for (0..special_count) |k| {
            const inner = specialName(k, &buf);
            const full = try std.fmt.allocPrint(a, "<|{s}|>", .{inner});
            try self.specials.put(a, full, @intCast(first + k));
        }
    }

    /// Splits `text` into speakable segments. Each holds at most `max_tokens_per_segment` text tokens, with a
    /// published default of 120, and `alloc` owns the ids. Free each segment's ids, then the slice. `normalize`
    /// runs the v25 normalizer subset the request leaves on. Even with it off, the clean punctuation pass and
    /// the zh/en/ja lowercase still apply, because the reference runs the clean pass unconditionally and the
    /// pipeline lowercases before the encode. `auto` resolves to zh or en from the text's script, returns
    /// error.UnsupportedLanguage when it resolves to neither, and returns error.EmptyText for blank text.
    /// Upstream refuses empty text by name as well.
    pub fn segment(
        self: *Frontend,
        alloc: std.mem.Allocator,
        text: []const u8,
        lang: Lang,
        max_tokens_per_segment: u32,
        normalize: bool,
    ) ![]Segment {
        var call_arena = std.heap.ArenaAllocator.init(alloc);
        defer call_arena.deinit();
        const a = call_arena.allocator();

        const resolved = try resolveLanguage(text, lang);

        var prepared = try normalizeText(a, text, normalize);
        prepared = try toLower(a, prepared);
        prepared = try applyAnnotations(a, prepared);
        prepared = try scrubSpecials(a, prepared);

        const prefix = switch (resolved.lang) {
            .zh => "<|zh|> ",
            .en => "<|en|> ",
            else => unreachable,
        };
        var scratch: std.ArrayList(u32) = .empty;
        defer scratch.deinit(a);
        try self.encodeText(a, prefix, &scratch);
        const prefix_tokens: i64 = @intCast(scratch.items.len);
        scratch.clearRetainingCapacity();

        // `split_text_by_tokens` in `text_frontend_v25.py` computes max(1, min(max_tokens, capacity - 2) - prefix),
        // where the reference's `text_position_capacity`, 602 published, is `max_text_tokens` plus 2.
        const cap: i64 = @min(@as(i64, max_tokens_per_segment), @as(i64, self.cfg.max_text_tokens));
        const budget: usize = @intCast(@max(1, cap - prefix_tokens));

        const ranges = try self.splitByTokens(a, prepared, budget, &scratch);
        const out = try alloc.alloc(Segment, ranges.len);
        var done: usize = 0;
        errdefer {
            for (out[0..done]) |s| alloc.free(s.ids);
            alloc.free(out);
        }
        for (ranges, 0..) |r, i| {
            const combined = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, prepared[r[0]..r[1]] });
            scratch.clearRetainingCapacity();
            try self.encodeText(a, combined, &scratch);
            const ids = try alloc.alloc(u32, scratch.items.len + 1);
            @memcpy(ids[0..scratch.items.len], scratch.items);
            ids[scratch.items.len] = self.stop_text;
            out[i] = .{ .ids = ids, .lang_id = resolved.lang_id };
            done = i + 1;
        }
        return out;
    }

    /// Mirrors tiktoken `encode(…, allowed_special="all")`. It splits on embedded special strings, then runs
    /// the GPT-2 split regex and the byte-pair merge over each remainder.
    pub fn encodeText(self: *Frontend, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var plain_start: usize = 0;
        var i: usize = 0;
        while (i + 1 < text.len) {
            if (text[i] == '<' and text[i + 1] == '|') {
                if (std.mem.indexOfPos(u8, text, i + 2, "|>")) |close| {
                    if (self.specials.get(text[i .. close + 2])) |id| {
                        try self.encodePlain(a, text[plain_start..i], out);
                        try out.append(a, id);
                        i = close + 2;
                        plain_start = i;
                        continue;
                    }
                }
            }
            i += 1;
        }
        try self.encodePlain(a, text[plain_start..], out);
    }

    /// The GPT-2 split pattern, hand-rolled over a unicode class classifier as `_PATTERN` in `tokenizer_v25.py`
    /// gives it, then a byte-pair merge per piece.
    fn encodePlain(self: *Frontend, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < text.len) {
            // 1. `'s|'t|'re|'ve|'m|'ll|'d`, case-sensitive and tried first.
            if (text[i] == '\'' and i + 1 < text.len) {
                const rest = text[i + 1 ..];
                const cl = [_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" };
                var matched: usize = 0;
                for (cl) |c| {
                    if (std.mem.startsWith(u8, rest, c)) {
                        matched = 1 + c.len;
                        break;
                    }
                }
                if (matched > 0) {
                    try self.bpe(a, text[i .. i + matched], out);
                    i += matched;
                    continue;
                }
            }
            // 2–4. ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`. One optional ASCII space attaches to a run of
            // letters, digits or other non-space characters.
            const cp0 = decodeCp(text, i);
            if (cp0.cp == ' ' and i + 1 < text.len) {
                const cls = classOf(decodeCp(text, i + 1).cp);
                if (cls != .whitespace) {
                    const run_end = runEnd(text, i + 1, cls);
                    try self.bpe(a, text[i..run_end], out);
                    i = run_end;
                    continue;
                }
            } else if (cp0.cp != ' ' and classOf(cp0.cp) != .whitespace) {
                const run_end = runEnd(text, i, classOf(cp0.cp));
                try self.bpe(a, text[i..run_end], out);
                i = run_end;
                continue;
            }
            // 5–6. `\s+(?!\S)` keeps all but the run's final whitespace character when a non-space character
            // follows. That final character attaches to the next word. A trailing run, or a one-character run
            // before a word, falls to `\s+`.
            var run: usize = 0;
            var last_cp_bytes: usize = 0;
            while (i + run < text.len and classOf(decodeCp(text, i + run).cp) == .whitespace) {
                last_cp_bytes = cpLen(text, i + run);
                run += last_cp_bytes;
            }
            if (i + run >= text.len) {
                try self.bpe(a, text[i .. i + run], out);
                i += run;
            } else if (run > cpLen(text, i)) {
                const keep = run - last_cp_bytes;
                try self.bpe(a, text[i .. i + keep], out);
                i += keep;
            } else {
                try self.bpe(a, text[i .. i + cp0.len], out);
                i += cp0.len;
            }
        }
    }

    /// tiktoken's byte-pair merge over one piece, as `_byte_pair_merge` does it. It repeatedly merges the
    /// adjacent pair whose combined bytes have the lowest rank. `pair[i]` caches the rank of the span
    /// `starts[i] .. starts[i+2]`, which is what merging parts i and i+1 would form.
    fn bpe(self: *Frontend, a: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (piece.len == 0) return;
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var pair: std.ArrayList(u32) = .empty;
        defer pair.deinit(a);
        try starts.ensureTotalCapacity(a, piece.len + 1);
        try pair.ensureTotalCapacity(a, piece.len + 1);
        for (0..piece.len) |i| {
            starts.appendAssumeCapacity(i);
            pair.appendAssumeCapacity(if (i + 2 <= piece.len) self.rankOf(piece[i .. i + 2]) else max_rank_sent);
        }
        starts.appendAssumeCapacity(piece.len);
        pair.appendAssumeCapacity(max_rank_sent);

        while (true) {
            var best: u32 = max_rank_sent;
            var best_at: usize = 0;
            var found = false;
            for (pair.items[0 .. pair.items.len - 1], 0..) |r, i| {
                if (r < best) {
                    best = r;
                    best_at = i;
                    found = true;
                }
            }
            if (!found) break;
            _ = starts.orderedRemove(best_at + 1);
            _ = pair.orderedRemove(best_at + 1);
            if (best_at > 0) {
                pair.items[best_at - 1] = self.rankOf(piece[starts.items[best_at - 1]..starts.items[best_at + 1]]);
            }
            if (best_at + 2 < starts.items.len) {
                pair.items[best_at] = self.rankOf(piece[starts.items[best_at]..starts.items[best_at + 2]]);
            } else {
                pair.items[best_at] = max_rank_sent;
            }
        }
        for (0..starts.items.len - 1) |i| {
            const r = self.rankOf(piece[starts.items[i]..starts.items[i + 1]]);
            if (r == max_rank_sent) return error.BadTextByte;
            try out.append(a, r);
        }
    }

    fn rankOf(self: *Frontend, key: []const u8) u32 {
        return self.ranks.get(key) orelse max_rank_sent;
    }

    fn countOf(self: *Frontend, a: std.mem.Allocator, text: []const u8, scratch: *std.ArrayList(u32)) usize {
        scratch.clearRetainingCapacity();
        self.encodeText(a, text, scratch) catch return std.math.maxInt(usize);
        return scratch.items.len;
    }

    /// `split_text_by_tokens` in `text_frontend_v25.py`. Protected annotation spans stay atomic. Text that is
    /// not protected splits after the punctuation set, and each delimiter stays with its part. Overlong runs
    /// split per character, and the chunks pack greedily under the budget. Returns [start, end) pairs into `text`.
    /// `a` is also the allocator `scratch` was built with.
    fn splitByTokens(
        self: *Frontend,
        a: std.mem.Allocator,
        text: []const u8,
        budget: usize,
        scratch: *std.ArrayList(u32),
    ) ![]const [2]usize {
        if (self.countOf(a, text, scratch) <= budget) {
            const all = try a.alloc([2]usize, 1);
            all[0] = .{ 0, text.len };
            return all;
        }
        var chunks: std.ArrayList([2]usize) = .empty;
        var i: usize = 0;
        while (i < text.len) {
            if (protectedSpan(text, i)) |end| {
                try chunks.append(a, .{ i, end });
                i = end;
                continue;
            }
            const piece_end = nextProtectedStart(text, i);
            var part_start = i;
            var j = i;
            while (j < piece_end) {
                const d = decodeCp(text, j);
                j += d.len;
                if (j < piece_end and isSplitPunctCp(d.cp)) {
                    try self.pushChunk(a, text, part_start, j, budget, scratch, &chunks);
                    part_start = j;
                }
            }
            try self.pushChunk(a, text, part_start, piece_end, budget, scratch, &chunks);
            i = piece_end;
        }
        var segments: std.ArrayList([2]usize) = .empty;
        var cur: ?[2]usize = null;
        for (chunks.items) |c| {
            if (cur) |cu| {
                if (self.countOf(a, text[cu[0]..c[1]], scratch) > budget) {
                    try segments.append(a, cu);
                    cur = c;
                    continue;
                }
                cur = .{ cu[0], c[1] };
            } else cur = c;
        }
        if (cur) |cu| try segments.append(a, cu);
        if (segments.items.len == 0) {
            const all = try a.alloc([2]usize, 1);
            all[0] = .{ 0, text.len };
            return all;
        }
        return segments.items;
    }

    fn pushChunk(
        self: *Frontend,
        a: std.mem.Allocator,
        text: []const u8,
        s: usize,
        e: usize,
        budget: usize,
        scratch: *std.ArrayList(u32),
        chunks: *std.ArrayList([2]usize),
    ) !void {
        if (s == e) return;
        if (self.countOf(a, text[s..e], scratch) <= budget) {
            try chunks.append(a, .{ s, e });
            return;
        }
        var cur_start = s;
        var cur: usize = 0;
        var j = s;
        while (j < e) {
            const cl = cpLen(text, j);
            if (cur > 0 and self.countOf(a, text[cur_start .. j + cl], scratch) > budget) {
                try chunks.append(a, .{ cur_start, j });
                cur_start = j;
                cur = cl;
            } else {
                cur += cl;
            }
            j += cl;
        }
        if (cur > 0) try chunks.append(a, .{ cur_start, e });
    }
};

const Resolved = struct { lang: Lang, lang_id: u32 };

/// Resolves the language as `resolve_v25_language` in `text_frontend_v25.py` does. A request for zh or en wins.
/// `auto` reads the text's script and refuses anything but Han or plain Latin.
fn resolveLanguage(text: []const u8, requested: Lang) !Resolved {
    if (requested != .auto) {
        return switch (requested) {
            .zh => .{ .lang = .zh, .lang_id = langId("zh") },
            .en => .{ .lang = .en, .lang_id = langId("en") },
            else => error.UnsupportedLanguage,
        };
    }
    var any = false;
    var has_arabic = false;
    var has_kana = false;
    var has_han = false;
    var has_es = false;
    var has_latin = false;
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        i += d.len;
        if (classOf(d.cp) != .whitespace) any = true;
        has_arabic = has_arabic or isArabicCp(d.cp);
        has_kana = has_kana or isKanaCp(d.cp);
        has_han = has_han or isHanFrontCp(d.cp);
        has_es = has_es or isSpanishCp(d.cp);
        has_latin = has_latin or (d.cp >= 'a' and d.cp <= 'z') or (d.cp >= 'A' and d.cp <= 'Z');
    }
    if (!any) return error.EmptyText;
    const distinctive_script_families: u8 = @as(u8, @intFromBool(has_arabic)) + @intFromBool(has_kana or has_han);
    if (distinctive_script_families > 1) return error.UnsupportedLanguage;
    if (has_arabic) return error.UnsupportedLanguage;
    if (has_kana) return error.UnsupportedLanguage;
    if (has_han) return .{ .lang = .zh, .lang_id = langId("zh") };
    if (has_es) return error.UnsupportedLanguage;
    if (has_latin) return .{ .lang = .en, .lang_id = langId("en") };
    return error.UnsupportedLanguage;
}

fn langId(code: []const u8) u32 {
    for (lang_codes, 0..) |c, i| {
        if (std.mem.eql(u8, c, code)) return @intCast(i);
    }
    unreachable;
}

const Cp = struct { cp: u21, len: usize };

fn decodeCp(text: []const u8, i: usize) Cp {
    const b = text[i];
    const l = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = 0x1000 + @as(u21, b), .len = 1 };
    if (i + l > text.len) return .{ .cp = 0x1000 + @as(u21, b), .len = 1 };
    const cp = std.unicode.utf8Decode(text[i .. i + l]) catch return .{ .cp = 0x1000 + @as(u21, b), .len = 1 };
    return .{ .cp = cp, .len = l };
}

fn cpLen(text: []const u8, i: usize) usize {
    const l = std.unicode.utf8ByteSequenceLength(text[i]) catch return 1;
    if (i + l > text.len) return 1;
    return l;
}

fn cpAt(text: []const u8, i: usize) u21 {
    return decodeCp(text, i).cp;
}

const Class = enum { letter, digit, other, whitespace };

fn classOf(cp: u21) Class {
    if (isWhitespaceCp(cp)) return .whitespace;
    if (isLetterCp(cp)) return .letter;
    if (isDigitCp(cp)) return .digit;
    return .other;
}

/// Python's whitespace, which is Unicode White_Space plus U+001C to U+001F. It is what `re`'s `\s` matches on a
/// `str` and what `str.strip()` removes.
fn isWhitespaceCp(cp: u21) bool {
    return (cp >= 0x09 and cp <= 0x0d) or (cp >= 0x1c and cp <= 0x20) or cp == 0x85 or cp == 0xa0 or cp == 0x1680 or
        (cp >= 0x2000 and cp <= 0x200a) or cp == 0x2028 or cp == 0x2029 or cp == 0x202f or
        cp == 0x205f or cp == 0x3000;
}

/// `\p{L}` over the scripts this contract accepts: Latin in ASCII, the Latin-1 supplement and the fullwidth
/// forms, Greek and Cyrillic, plus the CJK ideographs, kana and Hangul.
fn isLetterCp(cp: u21) bool {
    if (cp < 0x80) return (cp >= 'a' and cp <= 'z') or (cp >= 'A' and cp <= 'Z');
    if (cp >= 0xc0 and cp <= 0xff) return cp != 0xd7 and cp != 0xf7; // À-ÿ minus × ÷
    if (cp >= 0x100 and cp <= 0x17f) return true; // Latin Extended-A
    if (cp >= 0x370 and cp <= 0x3ff) return true; // Greek
    if (cp >= 0x400 and cp <= 0x52f) return true; // Cyrillic + supplement
    if (cp >= 0xff21 and cp <= 0xff3a) return true; // fullwidth A-Z
    if (cp >= 0xff41 and cp <= 0xff5a) return true; // fullwidth a-z
    if (cp >= 0x3040 and cp <= 0x30ff) return true; // kana
    if (cp >= 0x1100 and cp <= 0x11ff) return true; // Hangul Jamo
    if (cp >= 0x3130 and cp <= 0x318f) return true; // Hangul Compatibility Jamo
    if (cp >= 0xac00 and cp <= 0xd7a3) return true; // Hangul syllables
    return isCjkIdeographCp(cp);
}

/// `CJK_RANGES` in `normalize.py`, the ideographs including compatibility forms.
fn isCjkIdeographCp(cp: u21) bool {
    return (cp >= 0x4e00 and cp <= 0x9fff) or (cp >= 0x3400 and cp <= 0x4dbf) or
        (cp >= 0x20000 and cp <= 0x2a6df) or (cp >= 0x2a700 and cp <= 0x2b73f) or
        (cp >= 0x2b740 and cp <= 0x2b81f) or (cp >= 0x2b820 and cp <= 0x2ceaf) or
        (cp >= 0x2ceb0 and cp <= 0x2ebef) or (cp >= 0xf900 and cp <= 0xfaff) or
        (cp >= 0x2f800 and cp <= 0x2fa1f);
}

fn isDigitCp(cp: u21) bool {
    return (cp >= '0' and cp <= '9') or (cp >= 0xff10 and cp <= 0xff19);
}

fn isKanaCp(cp: u21) bool {
    return cp >= 0x3040 and cp <= 0x30ff;
}

/// The Han pattern of the frontend's language resolve, `[\u3400-\u4dbf\u4e00-\u9fff]`. It is narrower than
/// `is_cjk_char` in `normalize.py` by design.
fn isHanFrontCp(cp: u21) bool {
    return (cp >= 0x3400 and cp <= 0x4dbf) or (cp >= 0x4e00 and cp <= 0x9fff);
}

fn isArabicCp(cp: u21) bool {
    return (cp >= 0x600 and cp <= 0x6ff) or (cp >= 0x750 and cp <= 0x77f) or (cp >= 0x8a0 and cp <= 0x8ff);
}

fn isSpanishCp(cp: u21) bool {
    return switch (cp) {
        0xe1, 0xe9, 0xed, 0xf3, 0xfa, 0xfc, 0xf1, 0xbf, 0xa1, 0xc1, 0xc9, 0xcd, 0xd3, 0xda, 0xdc, 0xd1 => true,
        else => false,
    };
}

fn runEnd(text: []const u8, start: usize, cls: Class) usize {
    var i = start;
    while (i < text.len) {
        const d = decodeCp(text, i);
        if (classOf(d.cp) != cls) break;
        i += d.len;
    }
    return i;
}

const MapEntry = struct { key: []const u8, repl: []const u8, cps: usize };

const MapPair = struct { key: []const u8, repl: []const u8 };

/// The keys of `TextNormalizer.CHAR_REP_MAP` in `normalize.py`, in insertion order. The source's two `""": "'"`
/// rows parse in Python as one triple-quoted garbage key that spans a newline and the 8-space indent. That key
/// is reproduced verbatim so that the replacements match.
const raw_char_map = [_]MapPair{
    .{ .key = "：", .repl = "," },
    .{ .key = "；", .repl = "," },
    .{ .key = ";", .repl = "," },
    .{ .key = "，", .repl = "," },
    .{ .key = "。", .repl = "." },
    .{ .key = "！", .repl = "!" },
    .{ .key = "？", .repl = "?" },
    .{ .key = "\n", .repl = " " },
    .{ .key = "·", .repl = "-" },
    .{ .key = "、", .repl = "," },
    .{ .key = "...", .repl = "…" },
    .{ .key = ",,,", .repl = "…" },
    .{ .key = "，，，", .repl = "…" },
    .{ .key = "……", .repl = "…" },
    .{ .key = ": \"'\",\n        ", .repl = "'" },
    .{ .key = "'", .repl = "'" },
    .{ .key = "\"", .repl = "'" },
    .{ .key = "（", .repl = "'" },
    .{ .key = "）", .repl = "'" },
    .{ .key = "(", .repl = "'" },
    .{ .key = ")", .repl = "'" },
    .{ .key = "《", .repl = "'" },
    .{ .key = "》", .repl = "'" },
    .{ .key = "【", .repl = "'" },
    .{ .key = "】", .repl = "'" },
    .{ .key = "[", .repl = "'" },
    .{ .key = "]", .repl = "'" },
    .{ .key = "—", .repl = "-" },
    .{ .key = "～", .repl = "-" },
    .{ .key = "~", .repl = "-" },
    .{ .key = "「", .repl = "'" },
    .{ .key = "」", .repl = "'" },
    .{ .key = ":", .repl = "," },
};

/// `TextNormalizer.ZH_CHAR_REP_MAP` in `normalize.py`: the row that replaces `$` with `.` first, then the char map.
const raw_zh_map = blk: {
    var m: [raw_char_map.len + 1]MapPair = undefined;
    m[0] = .{ .key = "$", .repl = "." };
    for (raw_char_map, 0..) |e, i| m[i + 1] = e;
    break :blk m;
};

/// Sorts longest key first, counted in codepoints, and stays stable on ties. This is the replacement order of the
/// wrapper's `sorted(CHAR_REP_MAP, key=len, reverse=True)`.
fn sortedMap(comptime raw: anytype) [raw.len]MapEntry {
    var m: [raw.len]MapEntry = undefined;
    for (raw, 0..) |e, i| {
        var n: usize = 0;
        var j: usize = 0;
        while (j < e.key.len) : (j += cpLen(e.key, j)) n += 1;
        m[i] = .{ .key = e.key, .repl = e.repl, .cps = n };
    }
    for (1..m.len) |i| {
        const cur = m[i];
        var j = i;
        while (j > 0 and m[j - 1].cps < cur.cps) : (j -= 1) m[j] = m[j - 1];
        m[j] = cur;
    }
    return m;
}

const clean_map = sortedMap(&raw_char_map);
const zh_map = sortedMap(&raw_zh_map);

fn applyMap(a: std.mem.Allocator, text: []const u8, comptime map: []const MapEntry) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    outer: while (i < text.len) {
        for (map) |e| {
            if (std.mem.startsWith(u8, text[i..], e.key)) {
                try out.appendSlice(a, e.repl);
                i += e.key.len;
                continue :outer;
            }
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

/// The emoji ranges of `EMOJI_RANGES` in `normalize.py`. Each hit becomes a space.
const emoji_ranges = [_][2]u21{
    .{ 0x1f600, 0x1f64f }, .{ 0x1f300, 0x1f5ff }, .{ 0x1f680, 0x1f6ff }, .{ 0x1f1e0, 0x1f1ff },
    .{ 0x2600, 0x26ff },   .{ 0x2700, 0x27bf },   .{ 0x1f900, 0x1f9ff }, .{ 0x1fa00, 0x1faff },
    .{ 0xfe00, 0xfe0f },   .{ 0x200d, 0x200d },
};

fn isEmojiCp(cp: u21) bool {
    for (emoji_ranges) |r| {
        if (cp >= r[0] and cp <= r[1]) return true;
    }
    return false;
}

fn stripEmoji(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        if (isEmojiCp(d.cp)) {
            try out.append(a, ' ');
        } else {
            try out.appendSlice(a, text[i .. i + d.len]);
        }
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

/// The regex `(what|where|who|which|how|t?here|it|s?he|that|this)'s` under IGNORECASE is replaced with `\1 is`.
/// The words are mutually exclusive at any one position, so a flat table over the expanded alternatives reproduces
/// the regex's leftmost match.
const contraction_words = [_][]const u8{ "what", "where", "who", "which", "how", "there", "here", "it", "she", "he", "that", "this" };

fn expandContractions(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    outer: while (i < text.len) {
        for (contraction_words) |word| {
            const n = word.len;
            if (i + n + 2 > text.len) continue;
            if (!eqAtCi(text, i, word)) continue;
            if (text[i + n] != '\'' or !ciB(text, i + n + 1, 's')) continue;
            try out.appendSlice(a, text[i .. i + n]);
            try out.appendSlice(a, " is");
            i += n + 2;
            continue :outer;
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

fn hasAlpha(text: []const u8) bool {
    for (text) |c| {
        if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z')) return true;
    }
    return false;
}

fn hasHan46(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        if (d.cp >= 0x4e00 and d.cp <= 0x9fff) return true;
        i += d.len;
    }
    return false;
}

/// `text.strip() == ""`, which is how upstream's empty check in `stream` in `generate_v25.py` reads it. An invalid
/// byte is not whitespace.
pub fn isBlank(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        if (classOf(d.cp) != .whitespace) return false;
        i += d.len;
    }
    return true;
}

/// Returns the end of `text` once its trailing whitespace is gone, which is `.rstrip()` over this file's
/// whitespace class.
fn rstripEnd(text: []const u8) usize {
    var end = text.len;
    while (end > 0) {
        const last = lastCpStart(text[0..end]);
        if (classOf(cpAt(text, last)) != .whitespace) break;
        end = last;
    }
    return end;
}

fn lastCpStart(text: []const u8) usize {
    var i = text.len - 1;
    while (i > 0 and (text[i] & 0xC0) == 0x80) i -= 1;
    return i;
}

/// The v25 normalizer callable, `IndexTTS25TextNormalizer.__call__` in `normalizer_v25.py`. The CHAR_REP_MAP
/// pass runs even when normalization is off. The zh/en branch, `TextNormalizer.normalize` in `normalize.py`,
/// runs the basic TN-less subset: emoji, contractions, the protection passes, then the map again with the zh row
/// that replaces `$` with `.`. Inside that branch the route between zh and en is `_use_chinese` applied to the
/// post-contraction text. That is one decision, as in the reference.
pub fn normalizeText(a: std.mem.Allocator, text: []const u8, enabled: bool) ![]u8 {
    if (isBlank(text)) return a.dupe(u8, "");
    var t = try applyMap(a, text, &clean_map);
    if (!enabled) return t;
    t = try stripEmoji(a, t);
    t = try expandContractions(a, t);
    // `_use_chinese` in `normalize.py`
    const use_zh = hasHan46(t) or !hasAlpha(t) or hasPinyin(t);
    t = try applyProtections(a, t, use_zh);
    if (use_zh) {
        t = try applyMap(a, t, &zh_map);
    } else {
        t = try applyMap(a, t, &clean_map);
    }
    return t;
}

fn applyProtections(a: std.mem.Allocator, t: []u8, use_zh: bool) ![]u8 {
    if (!use_zh) {
        const tech = try saveTechTerms(a, t);
        return restoreTechTerms(a, tech.text, tech.any);
    }
    const text: []const u8 = t[0..rstripEnd(t)];
    const tech = try saveTechTerms(a, text);
    const pinyin = try savePinyinTones(a, tech.text);
    const named = try saveNames(a, pinyin.text);
    var out = try restoreSpans(a, named.text, named.saved, "<n_", false);
    out = try restoreSpans(a, out, pinyin.saved, "<pinyin_", true);
    return restoreTechTerms(a, out, tech.any);
}

/// The text with its tech terms' hyphens swapped for `<H>`. `any` is false when the text had no term.
const TechTerms = struct { text: []u8, any: bool };

/// `[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+`, the pattern of `TextNormalizer.TECH_TERM_PATTERN` in `normalize.py`.
/// Hyphenated terms get their inner hyphens swapped for `<H>`. They are restored later with the whitespace around
/// them collapsed.
fn saveTechTerms(a: std.mem.Allocator, text: []const u8) !TechTerms {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var any = false;
    var i: usize = 0;
    while (i < text.len) {
        if (!std.ascii.isAlphabetic(text[i])) {
            const l = cpLen(text, i);
            try out.appendSlice(a, text[i .. i + l]);
            i += l;
            continue;
        }
        var j = i + 1;
        while (j < text.len and std.ascii.isAlphanumeric(text[j])) j += 1;
        var groups: usize = 0;
        while (j < text.len and text[j] == '-') {
            var k = j + 1;
            while (k < text.len and std.ascii.isAlphanumeric(text[k])) k += 1;
            if (k == j + 1) break;
            groups += 1;
            j = k;
        }
        if (groups == 0) {
            try out.appendSlice(a, text[i..j]);
            i = j;
            continue;
        }
        for (text[i..j]) |ch| {
            if (ch == '-') {
                try out.appendSlice(a, "<H>");
            } else {
                try out.append(a, ch);
            }
        }
        i = j;
        any = true;
    }
    return .{ .text = try out.toOwnedSlice(a), .any = any };
}

/// `re.sub(r'\s*<H>\s*', '-', text)` as `_restore_tech_terms` in `normalize.py` runs it. The reference skips it
/// unless it protected a term. When it runs, every `<H>`, the user's own included, collapses with the whitespace
/// on both sides into one hyphen.
fn restoreTechTerms(a: std.mem.Allocator, text: []u8, any: bool) ![]u8 {
    if (!any) return text;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "<H>")) {
            out.shrinkRetainingCapacity(rstripEnd(out.items));
            try out.append(a, '-');
            i += 3;
            while (i < text.len) {
                const d = decodeCp(text, i);
                if (classOf(d.cp) != .whitespace) break;
                i += d.len;
            }
            continue;
        }
        const l = cpLen(text, i);
        try out.appendSlice(a, text[i .. i + l]);
        i += l;
    }
    return out.toOwnedSlice(a);
}

/// Pinyin tones, from `TextNormalizer.PINYIN_TONE_PATTERN`, `_save_pinyin_tones` and `_restore_pinyin_tones` in
/// `normalize.py`: the initials and finals tables, then the matcher.
const pinyin_initials = "bpmfdtnlgkhjqxzcsryw";

fn isPinyinInitial(c: u8) bool {
    const lc = std.ascii.toLower(c);
    for (pinyin_initials) |p| {
        if (p == lc) return true;
    }
    return false;
}

fn asciiCiByte(c: u8) u8 {
    return std.ascii.toLower(c);
}

fn eqAtCi(text: []const u8, i: usize, word: []const u8) bool {
    if (i + word.len > text.len) return false;
    for (word, 0..) |w, k| {
        if (asciiCiByte(text[i + k]) != w) return false;
    }
    return true;
}

fn ciB(text: []const u8, i: usize, c: u8) bool {
    return i < text.len and asciiCiByte(text[i]) == c;
}

fn isToneDigit(text: []const u8, i: usize) bool {
    return i < text.len and text[i] >= '1' and text[i] <= '5';
}

fn matchUuml(text: []const u8, i: usize) usize {
    if (i + 1 < text.len and text[i] == 0xc3 and (text[i + 1] == 0xbc or text[i + 1] == 0x9c)) return 2;
    return 0;
}

/// Matches one char of [uüv] and returns its length. 0 means no match.
fn matchUv(text: []const u8, i: usize) usize {
    if (ciB(text, i, 'u') or ciB(text, i, 'v')) return 1;
    return matchUuml(text, i);
}

/// Matches one char of [aeiouüv] and returns its length. 0 means no match.
fn matchVowel(text: []const u8, i: usize) usize {
    if (i < text.len) {
        const c = asciiCiByte(text[i]);
        if (c == 'a' or c == 'e' or c == 'i' or c == 'o' or c == 'u' or c == 'v') return 1;
    }
    return matchUuml(text, i);
}

/// The pinyin finals, in pattern order, each anchored by a required tone digit, `(final)([1-5])`. The regex
/// backtracks across the alternation and the digit decides.
fn finalWithDigit(text: []const u8, at: usize) ?usize {
    // [aeiouüv] is tried first, as the pattern lists it.
    {
        const l = matchVowel(text, at);
        if (l > 0 and isToneDigit(text, at + l)) return at + l;
    }
    if (finalPair(text, at, 'a', 'i')) |e| return e; // [ae]i
    {
        // u[aio]
        if (ciB(text, at, 'u') and at + 1 < text.len) {
            const c = asciiCiByte(text[at + 1]);
            if ((c == 'a' or c == 'i' or c == 'o') and isToneDigit(text, at + 2)) return at + 2;
        }
    }
    if (finalPair(text, at, 'a', 'o')) |e| return e; // ao
    if (finalPair(text, at, 'o', 'u')) |e| return e; // ou
    {
        // i[aue]
        if (ciB(text, at, 'i') and at + 1 < text.len) {
            const c = asciiCiByte(text[at + 1]);
            if ((c == 'a' or c == 'u' or c == 'e') and isToneDigit(text, at + 2)) return at + 2;
        }
    }
    {
        // [uüv]e
        const l = matchUv(text, at);
        if (l > 0 and ciB(text, at + l, 'e') and isToneDigit(text, at + l + 1)) return at + l + 1;
    }
    {
        // [uüv]ang? tries ang before an, because the `?` is greedy.
        const l = matchUv(text, at);
        if (l > 0 and ciB(text, at + l, 'a') and ciB(text, at + l + 1, 'n') and ciB(text, at + l + 2, 'g')) {
            if (isToneDigit(text, at + l + 3)) return at + l + 3;
        }
        if (l > 0 and ciB(text, at + l, 'a') and ciB(text, at + l + 1, 'n')) {
            if (isToneDigit(text, at + l + 2)) return at + l + 2;
        }
    }
    {
        // uai
        if (ciB(text, at, 'u') and ciB(text, at + 1, 'a') and ciB(text, at + 2, 'i')) {
            if (isToneDigit(text, at + 3)) return at + 3;
        }
    }
    {
        // [aeiuv]n
        if (at < text.len) {
            const c = asciiCiByte(text[at]);
            const vowel = (c == 'a' or c == 'e' or c == 'i' or c == 'u' or c == 'v') or matchUuml(text, at) > 0;
            if (vowel and ciB(text, at + 1, 'n') and isToneDigit(text, at + 2)) return at + 2;
        }
    }
    {
        // [aeio]ng
        if (at < text.len) {
            const c = asciiCiByte(text[at]);
            if ((c == 'a' or c == 'e' or c == 'i' or c == 'o') and ciB(text, at + 1, 'n') and ciB(text, at + 2, 'g')) {
                if (isToneDigit(text, at + 3)) return at + 3;
            }
        }
    }
    {
        // ia[no]
        if (ciB(text, at, 'i') and ciB(text, at + 1, 'a')) {
            if ((ciB(text, at + 2, 'n') or ciB(text, at + 2, 'o')) and isToneDigit(text, at + 3)) return at + 3;
        }
    }
    {
        // i[ao]ng
        if (ciB(text, at, 'i') and at + 1 < text.len) {
            const c = asciiCiByte(text[at + 1]);
            if ((c == 'a' or c == 'o') and ciB(text, at + 2, 'n') and ciB(text, at + 3, 'g')) {
                if (isToneDigit(text, at + 4)) return at + 4;
            }
        }
    }
    return null;
}

fn finalPair(text: []const u8, at: usize, c0: u8, c1: u8) ?usize {
    if (!ciB(text, at, c0)) return null;
    if (at + 1 < text.len and asciiCiByte(text[at + 1]) == c1 and isToneDigit(text, at + 2)) return at + 2;
    return null;
}

/// Matches `(?<![a-z])((?:[initial])?(?:finals)|ng|er)([1-5])` under IGNORECASE. It tries with the optional
/// initial first, greedily, then without, then the bare ng/er rows. The returned length includes the tone digit,
/// as the regex match does.
fn pinyinMatchAt(text: []const u8, i: usize) ?usize {
    if (i > 0 and std.ascii.isAlphabetic(text[i - 1])) return null;
    if (eqAtCi(text, i, "zh") or eqAtCi(text, i, "ch") or eqAtCi(text, i, "sh")) {
        if (finalWithDigit(text, i + 2)) |digit_at| return digit_at + 1 - i;
    } else if (i < text.len and isPinyinInitial(text[i])) {
        if (finalWithDigit(text, i + 1)) |digit_at| return digit_at + 1 - i;
    }
    if (finalWithDigit(text, i)) |digit_at| return digit_at + 1 - i;
    if ((eqAtCi(text, i, "ng") or eqAtCi(text, i, "er")) and isToneDigit(text, i + 2)) return 3;
    return null;
}

fn hasPinyin(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (pinyinMatchAt(text, i) != null) return true;
    }
    return false;
}

/// Text with its protected spans set aside: `saved` lists them in first-seen order.
const SavedSpans = struct { text: []u8, saved: [][]const u8 };

/// The reference builds placeholders as `chr(ord('a') + i)`. Python never truncates, so past `z` the placeholder's
/// codepoint keeps increasing. Distinct matches are bounded by the syllable table, well under a thousand, so the
/// codepoint always encodes.
fn placeholderLetter(buf: *[4]u8, k: usize) []const u8 {
    const cp: u21 = @intCast(97 + k);
    const n = std.unicode.utf8Encode(cp, buf) catch unreachable;
    return buf[0..n];
}

fn saveSpans(a: std.mem.Allocator, text: []const u8, saved: []const []const u8, comptime tag: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        var hit: ?usize = null;
        for (saved, 0..) |span, k| {
            if (std.mem.startsWith(u8, text[i..], span)) {
                hit = k;
                break;
            }
        }
        if (hit) |k| {
            try out.appendSlice(a, tag);
            var lb: [4]u8 = undefined;
            try out.appendSlice(a, placeholderLetter(&lb, k));
            try out.append(a, '>');
            i += saved[k].len;
            continue;
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

fn restoreSpans(a: std.mem.Allocator, text: []const u8, saved: []const []const u8, comptime tag: []const u8, comptime pinyin: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        var hit: ?usize = null;
        for (saved, 0..) |_, k| {
            var lb: [4]u8 = undefined;
            var ph: [tag.len + 5]u8 = undefined;
            const ph_s = std.fmt.bufPrint(&ph, "{s}{s}>", .{ tag, placeholderLetter(&lb, k) }) catch unreachable;
            if (std.mem.startsWith(u8, text[i..], ph_s)) {
                hit = k;
                break;
            }
        }
        if (hit) |k| {
            const span = if (pinyin) try jqxToV(a, saved[k]) else saved[k];
            for (span) |c| try out.append(a, if (pinyin) std.ascii.toUpper(c) else c);
            var lb: [4]u8 = undefined;
            i += tag.len + placeholderLetter(&lb, k).len + 1;
            continue;
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

fn savePinyinTones(a: std.mem.Allocator, text: []const u8) !SavedSpans {
    var found: std.ArrayList([]const u8) = .empty;
    errdefer found.deinit(a);
    var seen: std.StringHashMap(void) = .init(a);
    defer seen.deinit();
    {
        var i: usize = 0;
        while (i < text.len) : (i += 1) {
            const len = pinyinMatchAt(text, i) orelse continue;
            const m = text[i .. i + len];
            const gop = try seen.getOrPut(m);
            if (!gop.found_existing) try found.append(a, try a.dupe(u8, m));
            i += len - 1;
        }
    }
    const saved = try found.toOwnedSlice(a);
    return .{ .text = try saveSpans(a, text, saved, "<pinyin_"), .saved = saved };
}

/// `re.sub(r"([jqx])[uü](n|e|an)*(\d)", r"\g<1>v\g<2>\g<3>", pinyin, IGNORECASE)`.
fn jqxToV(a: std.mem.Allocator, pinyin: []const u8) ![]u8 {
    var i: usize = 0;
    while (i < pinyin.len) : (i += 1) {
        const c = asciiCiByte(pinyin[i]);
        if (c != 'j' and c != 'q' and c != 'x') continue;
        const u_len = matchUuml(pinyin, i + 1);
        if (u_len == 0 and !ciB(pinyin, i + 1, 'u')) continue;
        const u_at = i + 1;
        const u_real_len = if (u_len > 0) u_len else 1;
        var m = u_at + u_real_len;
        while (m < pinyin.len) {
            const mc = asciiCiByte(pinyin[m]);
            if (mc == 'n' or mc == 'e') {
                m += 1;
            } else if (eqAtCi(pinyin, m, "an")) {
                m += 2;
            } else break;
        }
        if (isToneDigit(pinyin, m)) {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            try out.appendSlice(a, pinyin[0..u_at]);
            try out.append(a, 'v');
            try out.appendSlice(a, pinyin[u_at + u_real_len ..]);
            return out.toOwnedSlice(a);
        }
    }
    return a.dupe(u8, pinyin);
}

/// `[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}`, the pattern of `TextNormalizer.NAME_PATTERN` in `normalize.py`.
/// By the time this runs, the map pass has already turned · and — into -, so the separator here is a plain hyphen.
fn saveNames(a: std.mem.Allocator, text: []const u8) !SavedSpans {
    var found: std.ArrayList([]const u8) = .empty;
    errdefer found.deinit(a);
    var seen: std.StringHashMap(void) = .init(a);
    defer seen.deinit();
    var i: usize = 0;
    while (i < text.len) {
        if (!isHan46At(text, i)) {
            i += cpLen(text, i);
            continue;
        }
        var j = i;
        while (j < text.len and isHan46At(text, j)) j += cpLen(text, j);
        var groups: usize = 0;
        while (groups < 2 and j < text.len and text[j] == '-') {
            var k = j + 1;
            const han_start = k;
            while (k < text.len and isHan46At(text, k)) k += cpLen(text, k);
            if (k == han_start) break;
            groups += 1;
            j = k;
        }
        if (groups == 0) {
            i = j;
            continue;
        }
        const name = text[i..j];
        const gop = try seen.getOrPut(name);
        if (!gop.found_existing) try found.append(a, try a.dupe(u8, name));
        i = j;
    }
    const saved = try found.toOwnedSlice(a);
    return .{ .text = try saveSpans(a, text, saved, "<n_"), .saved = saved };
}

fn isHan46At(text: []const u8, i: usize) bool {
    const cp = cpAt(text, i);
    return cp >= 0x4e00 and cp <= 0x9fff;
}

/// `.lower()` or `.upper()` in place over the accepted scripts, ASCII, Latin-1 and fullwidth letters. Each case
/// range steps by 0x20, except × and ÷.
fn changeCase(text: []u8, comptime lower: bool) void {
    const ranges: []const [3]u21 = if (lower)
        &.{ .{ 'A', 'Z', 0 }, .{ 0xc0, 0xde, 0xd7 }, .{ 0xff21, 0xff3a, 0 } }
    else
        &.{ .{ 'a', 'z', 0 }, .{ 0xe0, 0xfe, 0xf7 }, .{ 0xff41, 0xff5a, 0 } };
    const delta: i32 = if (lower) 0x20 else -0x20;
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        var cp = d.cp;
        for (ranges) |r| {
            if (cp >= r[0] and cp <= r[1] and cp != r[2]) {
                cp = @intCast(@as(i32, cp) + delta);
                break;
            }
        }
        if (cp != d.cp) {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
            if (n == d.len) @memcpy(text[i .. i + n], buf[0..n]);
        }
        i += d.len;
    }
}

fn toLower(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const out = try a.dupe(u8, text);
    changeCase(out, true);
    return out;
}

const Annotation = struct { repl: []u8, end: usize };

/// `<text|pron>` becomes `<|SPECIAL_TOKEN_1|>PRON<|SPECIAL_TOKEN_1|>` as `apply_pronunciation_annotations` in
/// `text_frontend_v25.py` does it, with SPECIAL_TOKEN_2 when the word carries Han. A kana pronunciation goes in
/// as ` pron `. The word is `[^|>\n]+`. The pronunciation, `[^>\n]+`, stops at the first `>` or newline, and only
/// that `>` closes it.
fn applyAnnotations(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '<') {
            if (annotationAt(a, text, i)) |rep| {
                try out.appendSlice(a, rep.repl);
                i = rep.end;
                continue;
            }
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

fn annotationAt(a: std.mem.Allocator, text: []const u8, i: usize) ?Annotation {
    var j = i + 1;
    var word_end: ?usize = null;
    while (j < text.len) : (j += cpLen(text, j)) {
        const c = text[j];
        if (c == '|') {
            word_end = j;
            break;
        }
        if (c == '>' or c == '\n') return null;
    }
    const we = word_end orelse return null;
    if (we == i + 1) return null;
    const close = std.mem.indexOfAnyPos(u8, text, we + 1, ">\n") orelse return null;
    if (text[close] != '>' or close == we + 1) return null;
    var word_has_han = false;
    {
        var x = i + 1;
        while (x < we) : (x += cpLen(text, x)) {
            if (isHanFrontCp(cpAt(text, x))) word_has_han = true;
        }
    }
    const pron = a.dupe(u8, text[we + 1 .. close]) catch return null;
    changeCase(pron, false);
    var out: std.ArrayList(u8) = .empty;
    const marker: u32 = if (word_has_han) 2 else 1;
    if (isAllKana(pron)) {
        out.print(a, " {s} ", .{pron}) catch return null;
    } else {
        out.print(a, "<|SPECIAL_TOKEN_{d}|>{s}<|SPECIAL_TOKEN_{d}|>", .{ marker, pron, marker }) catch return null;
    }
    return .{ .repl = out.toOwnedSlice(a) catch return null, .end = close + 1 };
}

fn isAllKana(text: []const u8) bool {
    if (text.len == 0) return false;
    var i: usize = 0;
    while (i < text.len) {
        const d = decodeCp(text, i);
        if (!isKanaCp(d.cp)) return false;
        i += d.len;
    }
    return true;
}

/// `<|x|>` uppercases its content, as `prepare_v25_tokens` in `text_frontend_v25.py` does, so a user-written
/// lowercase special stops matching the specials table and encodes as plain text. Tokens already in uppercase
/// pass through. The content is `[^|]+`. The first `|` after `<|` must sit right before the `>`, or this `<|` is
/// left alone.
fn scrubSpecials(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '<' and i + 1 < text.len and text[i + 1] == '|') {
            if (std.mem.indexOfScalarPos(u8, text, i + 2, '|')) |bar| {
                if (bar > i + 2 and bar + 1 < text.len and text[bar + 1] == '>') {
                    try out.appendSlice(a, "<|");
                    const inner = try a.dupe(u8, text[i + 2 .. bar]);
                    changeCase(inner, false);
                    try out.appendSlice(a, inner);
                    try out.appendSlice(a, "|>");
                    i = bar + 2;
                    continue;
                }
            }
        }
        const d = decodeCp(text, i);
        try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

/// `<|SPECIAL_TOKEN_(\d+)|>…<|SPECIAL_TOKEN_(same)|>` is atomic in the split. The span may not cross a newline,
/// because `.*?` matches anything else, non-greedily.
fn protectedSpan(text: []const u8, i: usize) ?usize {
    const head = "<|SPECIAL_TOKEN_";
    if (!std.mem.startsWith(u8, text[i..], head)) return null;
    var j = i + head.len;
    const digits_start = j;
    while (j < text.len and text[j] >= '0' and text[j] <= '9') j += 1;
    if (j == digits_start) return null;
    if (!std.mem.startsWith(u8, text[j..], "|>")) return null;
    const marker = text[i .. j + 2];
    const region_end = std.mem.indexOfScalarPos(u8, text, j + 2, '\n') orelse text.len;
    const close = std.mem.indexOfPos(u8, text[0..region_end], j + 2, marker) orelse return null;
    return close + marker.len;
}

fn nextProtectedStart(text: []const u8, i: usize) usize {
    var j = i;
    while (j < text.len) {
        if (protectedSpan(text, j)) |_| return j;
        j += cpLen(text, j);
    }
    return text.len;
}

/// `_PUNCTUATION_SPLIT`'s lookbehind set: [，。！？、；：,\.!?;:\n]
fn isSplitPunctCp(cp: u21) bool {
    return switch (cp) {
        ',', '.', '!', '?', ';', ':', '\n', 0xff0c, 0x3002, 0xff01, 0xff1f, 0x3001, 0xff1a => true,
        else => false,
    };
}

const testing = std.testing;

const fixture = @import("fixture.zig");

const fixture_vocab: usize = fixture.fx_text_vocab; // the toy manifest's tokenizer.vocab_size
// ids on the fixture table: first_special 257, so en is 259 and zh 260, space 32, "hi" 256, stop 1.
const fx_en: u32 = 259;
const fx_zh: u32 = 260;

fn fxFrontend(a: std.mem.Allocator) !Frontend {
    return Frontend.loadBytes(a, fixture.fixture_tiktoken, fixture_vocab);
}

fn idsOf(a: std.mem.Allocator, fe: *Frontend, text: []const u8, lang: Lang, normalize: bool) ![]const u32 {
    const segs = try fe.segment(a, text, lang, 120, normalize);
    defer a.free(segs);
    try testing.expectEqual(@as(usize, 1), segs.len);
    return a.dupe(u32, segs[0].ids);
}

test "frontend: ranks round-trip and the specials table truncates at the pack vocab" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();
    try testing.expectEqual(@as(usize, 256), fe.ranks.count());
    try testing.expectEqual(@as(usize, 257), fe.first_special);
    try testing.expectEqual(@as(usize, fixture_vocab), fe.n_vocab);
    try testing.expectEqual(@as(u32, 257), fe.specials.get("<|endoftext|>").?);
    try testing.expectEqual(@as(u32, 258), fe.specials.get("<|startoftranscript|>").?);
    try testing.expectEqual(@as(u32, fx_en), fe.specials.get("<|en|>").?);
    try testing.expectEqual(@as(u32, fx_zh), fe.specials.get("<|zh|>").?);
    try testing.expectEqual(@as(u32, 261), fe.specials.get("<|de|>").?);
    // The truncation drops the tail. SPECIAL_TOKEN_1 sits at index 122, and a 300 vocab holds only 43 specials.
    try testing.expect(fe.specials.get("<|SPECIAL_TOKEN_1|>") == null);
    try testing.expectEqual(@as(u32, 32), fe.ranks.get(" ").?);
    try testing.expectEqual(@as(u32, 256), fe.ranks.get("hi").?);
}

noinline fn builtOffFrame(alloc: std.mem.Allocator) !Frontend {
    return Frontend.loadBytes(alloc, fixture.fixture_tiktoken, fixture_vocab);
}

noinline fn scribbleStack() void {
    var buf: [64 << 10]u8 = undefined;
    @memset(&buf, 0xA5);
    std.mem.doNotOptimizeAway(&buf);
}

test "frontend: a Frontend built in a returned frame still takes writes and reads" {
    var fe = try builtOffFrame(testing.allocator);
    defer fe.deinit();
    // The builder's frame is dead and `scribbleStack` has overwritten it, so a map that kept an allocator from
    // that frame would allocate through garbage. The fixture loads 256 ranks and 43 specials, and 600 new keys
    // overflow both tables' capacities, so the loop allocates. A stack layout that keeps the dead frame outside
    // the 64 KiB lets such a map pass. The unmanaged maps never read that frame.
    scribbleStack();
    const a = fe.arena.allocator();
    for (0..600) |i| {
        const key = try std.fmt.allocPrint(a, "later{d}", .{i});
        try fe.ranks.put(a, key, @intCast(i));
        try fe.specials.put(a, key, @intCast(i + 1));
    }
    try testing.expectEqual(@as(u32, 599), fe.ranks.get("later599").?);
    try testing.expectEqual(@as(u32, 600), fe.specials.get("later599").?);
    try testing.expectEqual(@as(u32, 256), fe.ranks.get("hi").?);
}

test "frontend: a vocab wider than ranks plus all specials is refused" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = fixture.fixture_tiktoken;
    try testing.expectError(error.BadTokenizer, Frontend.loadBytes(a, text, 200000));
    // 258 is too small to hold endoftext, startoftranscript, en and zh after the ranks.
    try testing.expectError(error.BadTokenizer, Frontend.loadBytes(a, text, 258));
}

test "frontend: pretokenizer parity on the toy table (hand-derived ids)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();

    // "hi" under auto resolves to en from its Latin letters. The prefix is `<|en|> `, then "hi" merges to 256,
    // then stop 1.
    try testing.expectEqualSlices(u32, &.{ fx_en, 32, 256, 1 }, try idsOf(a, &fe, "hi", .auto, true));
    // Pure 中文 under auto resolves to zh from its Han characters. Each CJK character is three byte-identity ids.
    try testing.expectEqualSlices(
        u32,
        &.{ fx_zh, 32, 228, 189, 160, 229, 165, 189, 1 },
        try idsOf(a, &fe, "你好", .auto, true),
    );
    // Numbers: ` ?\p{N}+` attaches the space to the digit run.
    try testing.expectEqualSlices(u32, &.{ fx_en, 32, 49, 50, 51, 1 }, try idsOf(a, &fe, "123", .en, true));
    // Mixed text: letters first, with the "hi" pair merging to 256 on the toy table, then CJK letters, then the
    // full stop, which the zh pass maps to '.'.
    try testing.expectEqualSlices(
        u32,
        &.{ fx_zh, 32, 256, 228, 189, 160, 229, 165, 189, 46, 1 },
        try idsOf(a, &fe, "hi你好。", .auto, true),
    );
    // Heavy punctuation: the contraction keeps `'s` attached, and `,` goes alone.
    try testing.expectEqualSlices(
        u32,
        &.{ fx_en, 32, 256, 39, 115, 44, 1 },
        try idsOf(a, &fe, "hi's,", .en, true),
    );
    {
        const segs = try fe.segment(a, "hi", .auto, 120, true);
        defer {
            for (segs) |s| a.free(s.ids);
            a.free(segs);
        }
        try testing.expectEqual(@as(u32, 0), segs[0].lang_id);
    }
    {
        const segs = try fe.segment(a, "你好", .zh, 120, true);
        defer {
            for (segs) |s| a.free(s.ids);
            a.free(segs);
        }
        try testing.expectEqual(@as(u32, 1), segs[0].lang_id);
    }
}

test "frontend: non zh/en scripts and blank auto text refuse by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();
    try testing.expectError(error.UnsupportedLanguage, fe.segment(a, "こんにちは", .auto, 120, true));
    try testing.expectError(error.UnsupportedLanguage, fe.segment(a, "مرحبا", .auto, 120, true));
    try testing.expectError(error.UnsupportedLanguage, fe.segment(a, "123", .auto, 120, true));
    try testing.expectError(error.UnsupportedLanguage, fe.segment(a, "你好こんにちは", .auto, 120, true));
    try testing.expectError(error.EmptyText, fe.segment(a, "   ", .auto, 120, true));
    // An explicit language skips the script check, as in the reference.
    {
        const segs = try fe.segment(a, "123", .en, 120, true);
        defer {
            for (segs) |s| a.free(s.ids);
            a.free(segs);
        }
        try testing.expectEqual(@as(usize, 1), segs.len);
    }
}

test "frontend: the budget splits at punctuation, keeps delimiters, packs greedily" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();

    // "a." x 70, with the zh pass mapping 。 to '.', gives 2-token parts. At budget 118 a segment holds 59 parts.
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    for (0..70) |_| try text.appendSlice(a, "a。");
    const segs = try fe.segment(a, text.items, .zh, 120, true);
    defer {
        for (segs) |s| a.free(s.ids);
        a.free(segs);
    }
    try testing.expectEqual(@as(usize, 2), segs.len);
    try testing.expectEqual(@as(usize, 2 + 59 * 2 + 1), segs[0].ids.len);
    try testing.expectEqual(@as(usize, 2 + 11 * 2 + 1), segs[1].ids.len);
    try testing.expectEqual(@as(u32, 46), segs[0].ids[segs[0].ids.len - 2]);
    var wall: std.ArrayList(u8) = .empty;
    defer wall.deinit(a);
    try wall.appendNTimes(a, 'a', 200);
    const segs2 = try fe.segment(a, wall.items, .en, 120, true);
    defer {
        for (segs2) |s| a.free(s.ids);
        a.free(segs2);
    }
    try testing.expectEqual(@as(usize, 2), segs2.len);
    try testing.expectEqual(@as(usize, 2 + 118 + 1), segs2[0].ids.len);
    try testing.expectEqual(@as(usize, 2 + 82 + 1), segs2[1].ids.len);
}

test "frontend: the normalizer subset matches the reference outputs" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { in: []const u8, enabled: bool, want: []const u8 }{
        .{ .in = "你好😊世界", .enabled = true, .want = "你好 世界" },
        .{ .in = "It's fine, she's here.", .enabled = true, .want = "It is fine, she is here." },
        .{ .in = "What's this? That's it, it's done.", .enabled = true, .want = "What is this? That is it, it is done." },
        .{ .in = "测试：一、二；三。！", .enabled = true, .want = "测试,一,二,三.!" },
        .{ .in = "He said \"hi\" and ‘bye’…", .enabled = true, .want = "He said 'hi' and ‘bye’…" },
        .{ .in = "共12345元，约3.5%。", .enabled = true, .want = "共12345元,约3.5%." },
        .{ .in = "F5-TTS 和 GPT-5-nano 不错。", .enabled = true, .want = "F5-TTS 和 GPT-5-nano 不错." },
        .{ .in = "wo3 ai4 ni3", .enabled = true, .want = "WO3 AI4 NI3" },
        .{ .in = "ju3 zi5 xu1", .enabled = true, .want = "JV3 ZI5 XV1" },
        .{ .in = "It's：你好😊", .enabled = false, .want = "It's,你好😊" },
        .{ .in = "line1\nline2", .enabled = true, .want = "line1 line2" },
        .{ .in = "我喜欢Hello World，你呢？", .enabled = true, .want = "我喜欢Hello World,你呢?" },
        .{ .in = "   ", .enabled = true, .want = "" },
        .{ .in = "价格$50", .enabled = true, .want = "价格.50" },
        .{ .in = "张三·李四来了", .enabled = true, .want = "张三-李四来了" },
        .{ .in = "  你好，世界  ", .enabled = true, .want = "  你好,世界" },
        .{ .in = "  hello world  ", .enabled = true, .want = "  hello world  " },
        .{ .in = "F5-TTS and GPT-5-nano.", .enabled = true, .want = "F5-TTS and GPT-5-nano." },
        .{ .in = "x😀y⚡z✂w‍q", .enabled = true, .want = "x y z w q" },
        .{ .in = "ni3 hao3 ma1", .enabled = true, .want = "NI3 HAO3 MA1" },
        .{ .in = "It's: 42, isn't it?", .enabled = false, .want = "It's, 42, isn't it?" },
        .{ .in = "In 2024, 3.5% rose.", .enabled = true, .want = "In 2024, 3.5% rose." },
        // The second map pass merges again the dots that the first pass created.
        .{ .in = "等等……再等等。。。", .enabled = true, .want = "等等…再等等…" },
    };
    for (cases) |c| {
        const got = try normalizeText(a, c.in, c.enabled);
        try testing.expectEqualStrings(c.want, got);
    }
}

test "frontend: annotations, scrub and specials ride the segment" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();
    // `<字|zi4>` with zh: the word carries Han, so the marker is SPECIAL_TOKEN_2. The fixture vocab of 300
    // truncates before the SPECIAL_TOKEN rows, so the markers encode as plain text bytes.
    const segs = try fe.segment(a, "<字|zi4>", .zh, 120, true);
    defer {
        for (segs) |s| a.free(s.ids);
        a.free(segs);
    }
    try testing.expectEqual(@as(usize, 1), segs.len);
    // prepared = `<|SPECIAL_TOKEN_2|>ZI4<|SPECIAL_TOKEN_2|>`
    const ids = segs[0].ids;
    try testing.expectEqual(@as(u32, fx_zh), ids[0]);
    try testing.expectEqual(@as(u32, 32), ids[1]);
    try testing.expectEqual(@as(u32, 60), ids[2]);
    try testing.expect(std.mem.indexOf(u32, ids, &.{90}) != null);
}

// Parity against the published tokenizer table. The expectations come from the reference tiktoken and normalizer
// chain.

/// The published table, read from the pack directory that `INDEXTTS25_TEST_TOKENIZER` names. An unset variable
/// or a directory without the tokenizer file skips the test. Text that does not parse fails it.
fn publishedFrontend(a: std.mem.Allocator) !Frontend {
    const dir = std.c.getenv("INDEXTTS25_TEST_TOKENIZER") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.span(dir), default_tokenizer_name });
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, std.Io.Limit.limited(8 << 20)) catch |e| switch (e) {
        error.FileNotFound, error.NotDir => return error.SkipZigTest,
        else => return e,
    };
    return Frontend.loadBytes(a, bytes, default_vocab);
}

test "frontend: pretokenizer parity samples against the published table" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try publishedFrontend(a);
    defer fe.deinit();
    try testing.expectEqual(@as(usize, 60509), fe.n_vocab);
    try testing.expectEqual(@as(usize, 58836), fe.first_special);

    const cases = [_]struct {
        text: []const u8,
        lang: Lang,
        normalize: bool,
        want: []const u32,
    }{
        // "你好😊世界", zh, normalization on, becomes "你好 世界"
        .{ .text = "你好😊世界", .lang = .zh, .normalize = true, .want = &.{ 58839, 220, 48934, 50371, 220, 48721, 53743, 1 } },
        // "It's fine, she's here.", en, normalization on, becomes "it is fine, she is here."
        .{ .text = "It's fine, she's here.", .lang = .en, .normalize = true, .want = &.{ 58838, 309, 307, 2478, 11, 750, 307, 510, 13, 1 } },
        // "测试：一、二；三。！", zh, normalization on, becomes "测试,一,二,三.!"
        .{ .text = "测试：一、二；三。！", .lang = .zh, .normalize = true, .want = &.{ 58839, 220, 52879, 56443, 11, 48706, 11, 48793, 11, 48711, 13, 0, 1 } },
        // "共12345元，约3.5%。", zh, normalization on
        .{ .text = "共12345元，约3.5%。", .lang = .zh, .normalize = true, .want = &.{ 58839, 220, 49191, 4714, 18, 8324, 49160, 11, 54844, 18, 13, 20, 6754, 1 } },
        // "ju3 zi5 xu1", zh, normalization on, becomes "jv3 zi5 xv1"
        .{ .text = "ju3 zi5 xu1", .lang = .zh, .normalize = true, .want = &.{ 58839, 361, 85, 18, 710, 72, 20, 2026, 85, 16, 1 } },
        // "  spaced   out  text ", en, normalization on, with the whitespace lookahead
        .{ .text = "  spaced   out  text ", .lang = .en, .normalize = true, .want = &.{ 58838, 220, 220, 42253, 220, 220, 484, 220, 2476, 220, 1 } },
        // "Hello world!", en, normalization off: the en branch lowercases
        .{ .text = "Hello world!", .lang = .en, .normalize = false, .want = &.{ 58838, 7627, 1002, 0, 1 } },
        // "Hello你好world世界。", zh, normalization off: the lowercase applies, and the always-on clean pass maps 。 to '.'
        .{ .text = "Hello你好world世界。", .lang = .zh, .normalize = false, .want = &.{ 58839, 7627, 48934, 50371, 12938, 48721, 53743, 13, 1 } },
        // "hello <|zh|> world", en, normalization off: the scrub uppercases the injected lowercase language marker,
        // so it encodes as plain text
        .{ .text = "hello <|zh|> world", .lang = .en, .normalize = false, .want = &.{ 58838, 7627, 2616, 91, 57, 39, 91, 29, 1002, 1 } },
        // "这个<字|zi4>很好", zh, normalization on: the annotation wraps SPECIAL_TOKEN_2
        .{ .text = "这个<字|zi4>很好", .lang = .zh, .normalize = true, .want = &.{ 58839, 220, 56987, 48738, 58959, 57, 40, 19, 58959, 51089, 50371, 1 } },
        // "say <foo|bar> now", en, normalization on: SPECIAL_TOKEN_1
        .{ .text = "say <foo|bar> now", .lang = .en, .normalize = true, .want = &.{ 58838, 584, 220, 58958, 33, 1895, 58958, 586, 1 } },
        // "Wait... really?! Yes; no, maybe: ok~", en, normalization on
        .{ .text = "Wait... really?! Yes; no, maybe: ok~", .lang = .en, .normalize = true, .want = &.{ 58838, 1696, 1260, 534, 3500, 2081, 11, 572, 11, 1310, 11, 3111, 12, 1 } },
        // "我喜欢Hello World，你呢？", zh, normalization on
        .{ .text = "我喜欢Hello World，你呢？", .lang = .zh, .normalize = true, .want = &.{ 58839, 220, 51405, 49860, 52581, 675, 1909, 1002, 11, 48934, 49661, 30, 1 } },
        // "don't stop, he's here; she's there", en, normalization off: the always-on clean pass maps `;` to `,`
        .{ .text = "don't stop, he's here; she's there", .lang = .en, .normalize = false, .want = &.{ 58838, 500, 380, 1588, 11, 415, 311, 510, 11, 750, 311, 456, 1 } },
        // "你好，世界！", zh, normalization off: the clean pass maps ， to , and ！ to !
        .{ .text = "你好，世界！", .lang = .zh, .normalize = false, .want = &.{ 58839, 220, 48934, 50371, 11, 48721, 53743, 0, 1 } },
        // "In 2024, prices rose 3.5% (about $50) — really!", en, normalization off: the lowercase applies, and the
        // always-on clean pass turns the parentheses into apostrophes and the em dash into a hyphen.
        .{ .text = "In 2024, prices rose 3.5% (about $50) — really!", .lang = .en, .normalize = false, .want = &.{ 58838, 294, 43654, 11, 7774, 10690, 805, 13, 20, 4, 922, 21390, 1844, 2789, 6, 359, 534, 0, 1 } },
    };
    for (cases) |c| {
        const got = try idsOf(a, &fe, c.text, c.lang, c.normalize);
        try testing.expectEqualSlices(u32, c.want, got);
    }
}

test "frontend: loads through a real model_dir with the manifest naming the file" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "multilingual_zh_ja_yue_char_del.tiktoken", .data = fixture.fixture_tiktoken });
    try tmp.dir.writeFile(io, .{ .sub_path = "model_manifest.json", .data =
        \\{"model_family":"IndexTTS","model_version":"2.5",
        \\ "tokenizer":{"filename":"multilingual_zh_ja_yue_char_del.tiktoken","type":"tiktoken","vocab_size":300}}
    });
    var root_buf: [512]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const dir = try std.fmt.allocPrint(a, "{s}", .{root_buf[0..root_len]});
    var fe = try Frontend.load(io, a, dir, &.{});
    defer fe.deinit();
    try testing.expectEqual(@as(usize, fixture_vocab), fe.n_vocab);
    try testing.expectEqual(@as(u32, fx_en), fe.specials.get("<|en|>").?);
    tmp.dir.deleteFile(io, "multilingual_zh_ja_yue_char_del.tiktoken") catch {};
    try testing.expectError(error.BadTokenizer, Frontend.load(io, a, dir, &.{}));
}

test "frontend: an annotation closes at the first `>` after its `|`" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // `<あ|か>` closes at its own `>` and `b>c` follows. A kana pronunciation goes in as ` か `, which keeps
    // the ids free of marker bytes.
    var fe = try fxFrontend(a);
    defer fe.deinit();
    try testing.expectEqualSlices(u32, &.{ 260, 32, 97, 32, 227, 129, 139, 32, 98, 62, 99, 1 }, try idsOf(a, &fe, "a<あ|か>b>c", .zh, true));
    // Two on one line, each closed by its own `>`, give four SPECIAL_TOKEN_2 markers, id 58959.
    var real = try publishedFrontend(a);
    defer real.deinit();
    try testing.expectEqualSlices(
        u32,
        &.{ 58839, 220, 56987, 48738, 58959, 57, 40, 19, 58959, 51089, 50371, 11, 58959, 39, 12162, 17, 58959, 49298, 48774, 48714, 57578, 1 },
        try idsOf(a, &real, "这个<字|zi4>很好，<行|hang2>列也不错", .zh, true),
    );
}

/// The fixture table plus three merges that the published one carries inside a multi-byte character. ` \xc2` is
/// 1811 there, `\xe2\x80` is 913 and ` \xe2\x80` is 1059. A split that falls inside such a character shows only
/// through a merge.
const merge_fixture_tiktoken = fixture.fixture_tiktoken ++ "IMI= 257\n4oA= 258\nIOKA 259\n";

test "frontend: a whitespace run before a word keeps its last character, not its last byte" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // " \u{00a0}x" and " \u{2003}x" en: `\s+(?!\S)` leaves the NBSP and the em space to their own `\s+` piece.
    var fe = try Frontend.loadBytes(a, merge_fixture_tiktoken, 303);
    defer fe.deinit();
    try testing.expectEqualSlices(u32, &.{ 262, 32, 32, 194, 160, 120, 1 }, try idsOf(a, &fe, " \u{00a0}x", .en, true));
    try testing.expectEqualSlices(u32, &.{ 262, 32, 32, 258, 131, 120, 1 }, try idsOf(a, &fe, " \u{2003}x", .en, true));
    var real = try publishedFrontend(a);
    defer real.deinit();
    try testing.expectEqualSlices(u32, &.{ 58838, 220, 220, 126, 254, 87, 1 }, try idsOf(a, &real, " \u{00a0}x", .en, true));
    try testing.expectEqualSlices(u32, &.{ 58838, 220, 220, 913, 225, 87, 1 }, try idsOf(a, &real, " \u{2003}x", .en, true));
}

test "frontend: a tech placeholder collapses only when a term was protected" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();
    // No hyphenated term: the reference skips the restore, and the user's `<H>` stays.
    try testing.expectEqualSlices(u32, &.{ 259, 32, 117, 115, 101, 32, 116, 104, 101, 32, 60, 104, 62, 32, 116, 97, 103, 1 }, try idsOf(a, &fe, "Use the <H> tag", .en, true));
    // With `zero-shot` protected the restore runs and absorbs whitespace of any width around `<H>`.
    try testing.expectEqualSlices(
        u32,
        &.{ 259, 32, 117, 115, 101, 32, 116, 104, 101, 45, 116, 97, 103, 44, 32, 105, 116, 32, 105, 115, 32, 122, 101, 114, 111, 45, 115, 104, 111, 116, 46, 1 },
        try idsOf(a, &fe, "Use the\u{00a0}<H>\u{2003}tag, it is zero-shot.", .en, true),
    );
    var real = try publishedFrontend(a);
    defer real.deinit();
    try testing.expectEqualSlices(u32, &.{ 58838, 764, 264, 2616, 71, 29, 6079, 1 }, try idsOf(a, &real, "Use the <H> tag", .en, true));
    try testing.expectEqualSlices(u32, &.{ 58838, 764, 264, 12, 24338, 11, 309, 307, 3983, 12, 17952, 13, 1 }, try idsOf(a, &real, "Use the\u{00a0}<H>\u{2003}tag, it is zero-shot.", .en, true));
}

test "frontend: a special scrub needs a pipe-free inner name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fe = try fxFrontend(a);
    defer fe.deinit();
    // `[^|]+` stops at the first `|`, which `x` follows, so nothing is uppercased.
    try testing.expectEqualSlices(u32, &.{ 259, 32, 60, 124, 122, 104, 124, 120, 124, 62, 1 }, try idsOf(a, &fe, "<|zh|x|>", .en, true));
    var real = try publishedFrontend(a);
    defer real.deinit();
    try testing.expectEqualSlices(u32, &.{ 58838, 2616, 91, 39622, 91, 87, 91, 29, 1 }, try idsOf(a, &real, "<|zh|x|>", .en, true));
}

test "frontend: the zh branch drops trailing whitespace of any width" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The reference rstrips before it protects, so an ideographic space does not survive.
    var fe = try fxFrontend(a);
    defer fe.deinit();
    try testing.expectEqualSlices(u32, &.{ 260, 32, 228, 189, 160, 229, 165, 189, 1 }, try idsOf(a, &fe, "你好\u{3000}", .zh, true));
    var real = try publishedFrontend(a);
    defer real.deinit();
    try testing.expectEqualSlices(u32, &.{ 58839, 220, 48934, 50371, 1 }, try idsOf(a, &real, "你好\u{3000}", .zh, true));
}
