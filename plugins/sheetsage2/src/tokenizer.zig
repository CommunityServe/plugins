//! SheetSage2 v1 multitask event vocabulary (`tokenization_sheetsage2.py`).
//! Pure integer range offsets (31,678 tokens, zero external vocab files), pinned
//! against the checkpoint's SHA-256 `vocab_fingerprint` ("5ba3325af0344c7f").

const std = @import("std");

pub const EXPECTED_FINGERPRINT = "5ba3325af0344c7f";
pub const AUDIO_LENGTH_SECONDS: f64 = 300.0;
pub const TIME_HZ: u32 = 100;
pub const N_TIME_TOKENS: u32 = 30_000;
pub const PROMPT_CAPACITY: u32 = 256;
pub const MAX_SUBBEAT_SHIFT: u32 = 256;
pub const N_EIGHTH_POSITIONS: u32 = 256;

pub const PAD_TOKEN: u32 = 0;
pub const SOS_TOKEN: u32 = 1;
pub const EOS_TOKEN: u32 = 2;
pub const OUT_TOKEN: u32 = 3;

pub const PROMPT_START: u32 = 4;
pub const PROMPT_END: u32 = PROMPT_START + PROMPT_CAPACITY; // 260

pub const SUBBEAT_SHIFT_START: u32 = PROMPT_END; // 260
pub const SUBBEAT_SHIFT_END: u32 = SUBBEAT_SHIFT_START + MAX_SUBBEAT_SHIFT + 1; // 517

pub const TIME_START: u32 = SUBBEAT_SHIFT_END; // 517
pub const TIME_END: u32 = TIME_START + N_TIME_TOKENS; // 30517

pub const METER_DENOMINATORS = [_]u32{ 1, 2, 4, 8, 16, 32 };
pub const N_METER_NUMERATORS: u32 = 32;
pub const METER_START: u32 = TIME_END; // 30517
pub const METER_END: u32 = METER_START + N_METER_NUMERATORS * METER_DENOMINATORS.len; // 30709

pub const EIGHTH_POS_START: u32 = METER_END; // 30709
pub const EIGHTH_POS_END: u32 = EIGHTH_POS_START + N_EIGHTH_POSITIONS; // 30965

pub const STRUCTURE_LABELS = [_][]const u8{
    "silence",              "intro",               "outro",                  "verse",
    "chorus",               "bridge",              "pre-chorus",             "post-chorus",
    "interlude",            "fade-out",            "loop",                   "rap",
    "preshot",              "irregular",           "instrumental",           "intro and verse",
    "pre-chorus and chorus", "verse and pre-chorus", "solo",                  "theme",
    "development",          "variation",           "pre-outro",
};
pub const STRUCTURE_START: u32 = EIGHTH_POS_END; // 30965
pub const STRUCTURE_END: u32 = STRUCTURE_START + STRUCTURE_LABELS.len; // 30988

pub const KEY_START: u32 = STRUCTURE_END; // 30988
pub const KEY_END: u32 = KEY_START + 24; // 31012

pub const MAJMIN_CHORD_START: u32 = KEY_END; // 31012
pub const MAJMIN_CHORD_END: u32 = MAJMIN_CHORD_START + 25; // 31037

pub const CHROMATIC_SHARPS = [_][]const u8{
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
};

pub const FULL_CHORD_QUALITIES = [_][]const u8{
    "maj",  "min",  "dim",     "aug",   "maj7",
    "min7", "7",    "hdim7",   "dim7",  "minmaj7",
    "sus2", "sus4", "sus4(b7)", "maj6", "min6",
};

pub const N_FULL_CHORDS: u32 = 361;
pub const FULL_CHORD_START: u32 = MAJMIN_CHORD_END; // 31037
pub const FULL_CHORD_END: u32 = FULL_CHORD_START + N_FULL_CHORDS; // 31398

pub const PITCH_START: u32 = FULL_CHORD_END; // 31398
pub const PITCH_END: u32 = PITCH_START + 256; // 31654

pub const DURATION_TEMPLATES = [_]u32{
    1,   2,   3,   4,   6,   8,    12,   16,   24,   32,   48,   64,
    96,  128, 192, 256, 384, 512,  768,  1024, 1536, 2048, 3072, 4096,
};
pub const DURATION_START: u32 = PITCH_END; // 31654
pub const DURATION_END: u32 = DURATION_START + DURATION_TEMPLATES.len; // 31678
pub const VOCAB_SIZE: u32 = DURATION_END; // 31678

pub const PROMPT_NAMES = [_][]const u8{
    "timestamp",    "downbeat_meter", "structure", "key",
    "chord_majmin", "chord_full",     "melody_vocal", "melody_full",
};

/// Default full-task prompt prefix: `<|sos|> timestamp downbeat_meter structure key chord_full melody_full <|out|>`.
pub const FULL_PROMPT_PREFIX = [_]u32{
    SOS_TOKEN,
    PROMPT_START + 0, // timestamp
    PROMPT_START + 1, // downbeat_meter
    PROMPT_START + 2, // structure
    PROMPT_START + 3, // key
    PROMPT_START + 5, // chord_full
    PROMPT_START + 7, // melody_full
    OUT_TOKEN,
};

pub const TokenKind = enum {
    pad,
    sos,
    eos,
    out,
    prompt,
    subbeat_shift,
    time,
    meter,
    eighth_position,
    structure,
    key,
    chord_majmin,
    chord_full,
    pitch,
    duration,
    invalid,
};

pub fn tokenKind(tok: u32) TokenKind {
    if (tok >= SUBBEAT_SHIFT_START and tok < SUBBEAT_SHIFT_END) return .subbeat_shift;
    if (tok >= TIME_START and tok < TIME_END) return .time;
    if (tok >= METER_START and tok < METER_END) return .meter;
    if (tok >= EIGHTH_POS_START and tok < EIGHTH_POS_END) return .eighth_position;
    if (tok >= STRUCTURE_START and tok < STRUCTURE_END) return .structure;
    if (tok >= KEY_START and tok < KEY_END) return .key;
    if (tok >= MAJMIN_CHORD_START and tok < MAJMIN_CHORD_END) return .chord_majmin;
    if (tok >= FULL_CHORD_START and tok < FULL_CHORD_END) return .chord_full;
    if (tok >= PITCH_START and tok < PITCH_END) return .pitch;
    if (tok >= DURATION_START and tok < DURATION_END) return .duration;
    if (tok >= PROMPT_START and tok < PROMPT_START + PROMPT_NAMES.len) return .prompt;
    return switch (tok) {
        PAD_TOKEN => .pad,
        SOS_TOKEN => .sos,
        EOS_TOKEN => .eos,
        OUT_TOKEN => .out,
        else => .invalid,
    };
}

pub fn meterOf(tok: u32) struct { num: u32, den: u32 } {
    const idx = tok - METER_START;
    return .{
        .num = @intCast((idx / METER_DENOMINATORS.len) + 1),
        .den = METER_DENOMINATORS[idx % METER_DENOMINATORS.len],
    };
}

pub fn inversionsFor(quality: []const u8) []const []const u8 {
    if (std.mem.eql(u8, quality, "maj")) return &.{ "/2", "/3", "/5" };
    if (std.mem.eql(u8, quality, "min")) return &.{ "/2", "/b3", "/5" };
    if (std.mem.eql(u8, quality, "maj7")) return &.{ "/3", "/5", "/7" };
    if (std.mem.eql(u8, quality, "min7")) return &.{ "/b3", "/5", "/b7" };
    if (std.mem.eql(u8, quality, "7")) return &.{ "/3", "/5", "/b7" };
    return &.{};
}

/// Formats full-chord label for `index` in `0..N_FULL_CHORDS` into `buf`.
pub fn fullChordLabel(index: u32, buf: []u8) []const u8 {
    if (index == 0) return "N";
    var rem: u32 = index - 1;
    for (FULL_CHORD_QUALITIES) |q| {
        const invs = inversionsFor(q);
        const per_root: u32 = @intCast(invs.len + 1);
        const block = per_root * 12;
        if (rem < block) {
            const root = CHROMATIC_SHARPS[rem / per_root];
            const inv_idx = rem % per_root;
            const inv: []const u8 = if (inv_idx < invs.len) invs[inv_idx] else "";
            return std.fmt.bufPrint(buf, "{s}:{s}{s}", .{ root, q, inv }) catch "N";
        }
        rem -= block;
    }
    return "N";
}

/// Canonical key label (`C:major`, `Bb:major`, `F#:minor`, ...) for `key_id` in `0..24`.
pub fn keyLabel(key_id: u32) []const u8 {
    const major = [_][]const u8{
        "C:major", "Db:major", "D:major", "Eb:major", "E:major", "F:major",
        "F#:major", "G:major", "Ab:major", "A:major", "Bb:major", "B:major",
    };
    const minor = [_][]const u8{
        "C:minor", "C#:minor", "D:minor", "D#:minor", "E:minor", "F:minor",
        "F#:minor", "G:minor", "G#:minor", "A:minor", "Bb:minor", "B:minor",
    };
    return if (key_id < 12) major[key_id] else minor[key_id - 12];
}

pub fn appendSubbeatShift(a: std.mem.Allocator, out: *std.ArrayList(u32), shift_in: u32) !void {
    var shift = shift_in;
    while (shift > MAX_SUBBEAT_SHIFT) {
        try out.append(a, SUBBEAT_SHIFT_START + MAX_SUBBEAT_SHIFT);
        shift -= MAX_SUBBEAT_SHIFT;
    }
    try out.append(a, SUBBEAT_SHIFT_START + shift);
}

pub const MelodyNote = struct {
    pitch: u8,
    track: u8, // 0 = Vocal, 1 = Ins
    duration_bin: u8,
    duration_steps: u32,
    end_time: f64 = 0,
};

pub const DecodedEvent = struct {
    subbeat: u32,
    global_subbeat: u32 = 0,
    time: f64 = 0,
    timestamp: ?f64 = null,
    meter_num: ?u32 = null,
    meter_den: ?u32 = null,
    eighth_pos: ?u32 = null,
    structure: ?u32 = null,
    key: ?u32 = null,
    chord: ?u32 = null,
    /// Raw tokens per field for lossless overlap prefix re-encoding.
    timestamp_tok: ?u32 = null,
    meter_tok: ?u32 = null,
    eighth_tok: ?u32 = null,
    structure_tok: ?u32 = null,
    key_tok: ?u32 = null,
    chord_tok: ?u32 = null,
    melody: std.ArrayList(MelodyNote) = .empty,
    melody_toks: std.ArrayList(u32) = .empty,

    pub fn deinit(e: *DecodedEvent, a: std.mem.Allocator) void {
        e.melody.deinit(a);
        e.melody_toks.deinit(a);
    }

    pub fn clone(e: *const DecodedEvent, a: std.mem.Allocator) !DecodedEvent {
        var out = e.*;
        out.melody = .empty;
        out.melody_toks = .empty;
        errdefer out.deinit(a);
        try out.melody.appendSlice(a, e.melody.items);
        try out.melody_toks.appendSlice(a, e.melody_toks.items);
        return out;
    }
};

/// Decodes a SheetSage2 generated token sequence into time-ordered events.
pub fn decodeSequence(a: std.mem.Allocator, tokens: []const u32) !std.ArrayList(DecodedEvent) {
    var events: std.ArrayList(DecodedEvent) = .empty;
    errdefer {
        for (events.items) |*e| e.deinit(a);
        events.deinit(a);
    }
    const out_idx = std.mem.indexOfScalar(u32, tokens, OUT_TOKEN) orelse return error.MissingOutToken;
    var pos: usize = out_idx + 1;
    var subbeat: u32 = 0;

    while (pos < tokens.len) {
        const tok = tokens[pos];
        if (tok == EOS_TOKEN or tok == PAD_TOKEN) break;

        var saw_shift = false;
        while (pos < tokens.len and tokenKind(tokens[pos]) == .subbeat_shift) : (pos += 1) {
            subbeat += tokens[pos] - SUBBEAT_SHIFT_START;
            saw_shift = true;
        }
        if (pos >= tokens.len or tokens[pos] == EOS_TOKEN or tokens[pos] == PAD_TOKEN) break;

        var ev: DecodedEvent = .{ .subbeat = subbeat, .global_subbeat = subbeat };
        errdefer ev.deinit(a);
        var has_payload = false;
        var pending_pitches: std.ArrayList(u32) = .empty;
        defer pending_pitches.deinit(a);

        while (pos < tokens.len) {
            const t = tokens[pos];
            const kind = tokenKind(t);
            if (kind == .subbeat_shift or kind == .eos or kind == .pad) break;
            pos += 1;
            has_payload = true;
            switch (kind) {
                .time => {
                    ev.timestamp = @as(f64, @floatFromInt(t - TIME_START)) / @as(f64, TIME_HZ);
                    ev.timestamp_tok = t;
                },
                .meter => {
                    const m = meterOf(t);
                    ev.meter_num = m.num;
                    ev.meter_den = m.den;
                    ev.meter_tok = t;
                },
                .eighth_position => {
                    ev.eighth_pos = t - EIGHTH_POS_START;
                    ev.eighth_tok = t;
                },
                .structure => {
                    ev.structure = t - STRUCTURE_START;
                    ev.structure_tok = t;
                },
                .key => {
                    ev.key = t - KEY_START;
                    ev.key_tok = t;
                },
                .chord_full => {
                    ev.chord = t - FULL_CHORD_START;
                    ev.chord_tok = t;
                },
                .pitch => {
                    try pending_pitches.append(a, t);
                    try ev.melody_toks.append(a, t);
                },
                .duration => {
                    const bin: u8 = @intCast(t - DURATION_START);
                    const steps = DURATION_TEMPLATES[bin];
                    try ev.melody_toks.append(a, t);
                    for (pending_pitches.items) |pt| {
                        const raw = pt - PITCH_START;
                        try ev.melody.append(a, .{
                            .pitch = @intCast(raw % 128),
                            .track = if (raw >= 128) 1 else 0,
                            .duration_bin = bin,
                            .duration_steps = steps,
                        });
                    }
                    pending_pitches.clearRetainingCapacity();
                },
                else => {},
            }
        }
        if (has_payload) {
            try events.append(a, ev);
        } else {
            ev.deinit(a);
            if (!saw_shift) break;
        }
    }
    return events;
}

/// Computes the 16-hex-char SHA-256 vocabulary fingerprint matching `SheetSage2Tokenizer._compute_fingerprint`.
pub fn vocabFingerprint(a: std.mem.Allocator) ![16]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "{\"appended_token_blocks\":[],\"audio_length_seconds\":300.0,\"duration_templates\":[");
    for (DURATION_TEMPLATES, 0..) |d, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "{d}", .{d});
    }
    try buf.appendSlice(a, "],\"event_field_order\":[\"timestamp\",\"rhythm\",\"structure\",\"key\",\"chord\",\"melody\"],\"full_chord_labels\":[");
    var cbuf: [32]u8 = undefined;
    for (0..N_FULL_CHORDS) |i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "\"{s}\"", .{fullChordLabel(@intCast(i), &cbuf)});
    }
    try buf.appendSlice(a, "],\"majmin_chord_labels\":[\"N\"");
    for (CHROMATIC_SHARPS) |r| try buf.print(a, ",\"{s}:maj\"", .{r});
    for (CHROMATIC_SHARPS) |r| try buf.print(a, ",\"{s}:min\"", .{r});
    try buf.appendSlice(a, "],\"meter_pairs\":[");
    var first_m = true;
    for (1..N_METER_NUMERATORS + 1) |num| {
        for (METER_DENOMINATORS) |den| {
            if (!first_m) try buf.append(a, ',');
            first_m = false;
            try buf.print(a, "[{d},{d}]", .{ num, den });
        }
    }
    try buf.print(a, "],\"n_tokens\":{d},\"prompt_capacity\":{d},\"prompt_names\":[", .{ VOCAB_SIZE, PROMPT_CAPACITY });
    for (PROMPT_NAMES, 0..) |p, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "\"{s}\"", .{p});
    }
    try buf.appendSlice(a, "],\"schema_version\":\"v1\",\"structure_labels\":[");
    for (STRUCTURE_LABELS, 0..) |s, i| {
        if (i > 0) try buf.append(a, ',');
        try buf.print(a, "\"{s}\"", .{s});
    }
    try buf.print(a, "],\"time_hz\":{d}}}", .{TIME_HZ});

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf.items, &digest, .{});
    const hex = std.fmt.bytesToHex(digest[0..8], .lower);
    return hex;
}

// ── tests ──

const testing = std.testing;

test "acemusic sheetsage tokenizer: vocab size and SHA-256 fingerprint match m-a-p/SheetSage2" {
    try testing.expectEqual(@as(u32, 31678), VOCAB_SIZE);
    const fp = try vocabFingerprint(testing.allocator);
    try testing.expectEqualStrings(EXPECTED_FINGERPRINT, &fp);
}

test "acemusic sheetsage tokenizer: decodeSequence parses shifts, fields, and polyphonic pitches" {
    const seq = [_]u32{
        SOS_TOKEN, PROMPT_START + 0, OUT_TOKEN,
        SUBBEAT_SHIFT_START + 4,
        TIME_START + 150, // 1.50s
        METER_START + 14, // num=3, den=4 -> (3-1)*6 + 2 = 14
        EIGHTH_POS_START + 0,
        STRUCTURE_START + 3, // verse
        KEY_START + 0, // C:major
        FULL_CHORD_START + 1, // C:maj/2
        PITCH_START + 60,
        PITCH_START + 128 + 64,
        DURATION_START + 3, // 4 steps
        EOS_TOKEN,
    };
    var events = try decodeSequence(testing.allocator, &seq);
    defer {
        for (events.items) |*e| e.deinit(testing.allocator);
        events.deinit(testing.allocator);
    }
    try testing.expectEqual(@as(usize, 1), events.items.len);
    const e = events.items[0];
    try testing.expectEqual(@as(u32, 4), e.subbeat);
    try testing.expectApproxEqAbs(@as(f64, 1.5), e.timestamp.?, 1e-9);
    try testing.expectEqual(@as(?u32, 3), e.meter_num);
    try testing.expectEqual(@as(?u32, 4), e.meter_den);
    try testing.expectEqual(@as(usize, 2), e.melody.items.len);
    try testing.expectEqual(@as(u8, 60), e.melody.items[0].pitch);
    try testing.expectEqual(@as(u8, 0), e.melody.items[0].track);
    try testing.expectEqual(@as(u8, 64), e.melody.items[1].pitch);
    try testing.expectEqual(@as(u8, 1), e.melody.items[1].track);
    try testing.expectEqual(@as(u32, 4), e.melody.items[0].duration_steps);
}
