//! SheetSage2 key-aware chord spelling, beat/interval export, and two-voice ABC score builder
//! (`chord_spelling_sheetsage2.py`, `exports_sheetsage2.py`, `notation_sheetsage2.py`).

const std = @import("std");
const tok = @import("tokenizer.zig");

const SUBBEAT_DIVISION: usize = 4;
const LETTERS = "CDEFGAB";
const NATURAL_PC = [_]i32{ 0, 2, 4, 5, 7, 9, 11 }; // C D E F G A B
const CIRCLE_OF_FIFTH_INV = [_]i32{ 1, 3, 5, 0, 2, 4, 6 };
const MAJOR_SCALE_FIFTHS = [_]i32{ 0, 2, 4, -1, 1, 3, 5 };
const SHARP_NAMES = [_][]const u8{ "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
const FLAT_NAMES = [_][]const u8{ "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B" };

const KEY_MAJOR_SPELLING = [_][]const u8{
    "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B",
};

const KeySig = struct { name: []const u8, acc: i8 };
const KEY_SIGS = [_]KeySig{
    .{ .name = "C", .acc = 0 },   .{ .name = "G", .acc = 1 },   .{ .name = "D", .acc = 2 },
    .{ .name = "A", .acc = 3 },   .{ .name = "E", .acc = 4 },   .{ .name = "B", .acc = 5 },
    .{ .name = "F#", .acc = 6 },  .{ .name = "C#", .acc = 7 },  .{ .name = "F", .acc = -1 },
    .{ .name = "Bb", .acc = -2 }, .{ .name = "Eb", .acc = -3 }, .{ .name = "Ab", .acc = -4 },
    .{ .name = "Db", .acc = -5 }, .{ .name = "Gb", .acc = -6 }, .{ .name = "Cb", .acc = -7 },
    .{ .name = "Am", .acc = 0 },  .{ .name = "Em", .acc = 1 },  .{ .name = "Bm", .acc = 2 },
    .{ .name = "F#m", .acc = 3 }, .{ .name = "C#m", .acc = 4 }, .{ .name = "G#m", .acc = 5 },
    .{ .name = "D#m", .acc = 6 }, .{ .name = "A#m", .acc = 7 }, .{ .name = "Dm", .acc = -1 },
    .{ .name = "Gm", .acc = -2 }, .{ .name = "Cm", .acc = -3 }, .{ .name = "Fm", .acc = -4 },
    .{ .name = "Bbm", .acc = -5 }, .{ .name = "Ebm", .acc = -6 }, .{ .name = "Abm", .acc = -7 },
};

fn keySigAccidentals(key: []const u8) !i8 {
    for (KEY_SIGS) |ks| if (std.mem.eql(u8, ks.name, key)) return ks.acc;
    return error.UnsupportedKey;
}

/// Key-relative chromatic spelling table indexed by `acc + 7` (`0..14`) and `pitch % 12`.
const KEY_REL_NAMES = [15][12][]const u8{
    .{ "C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "Bbb", "Bb", "Cb" }, // -7
    .{ "C", "Db", "D", "Eb", "Fb", "F", "Gb", "G", "Ab", "A", "Bb", "Cb" },   // -6
    .{ "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "Cb" },    // -5
    .{ "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B" },     // -4
    .{ "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" },     // -3
    .{ "C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B" },     // -2
    .{ "C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B" },     // -1
    .{ "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "Bb", "B" },     //  0
    .{ "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" },     // +1
    .{ "C", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B" },    // +2
    .{ "B#", "C#", "D", "D#", "E", "E#", "F#", "G", "G#", "A", "A#", "B" },   // +3
    .{ "B#", "C#", "D", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B" }, // +4
    .{ "B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "A", "A#", "B" }, // +5
    .{ "B#", "C#", "C##", "D#", "E", "E#", "F#", "F##", "G#", "G##", "A#", "B" }, // +6
    .{ "B#", "C#", "C##", "D#", "D##", "E#", "F#", "F##", "G#", "G##", "A#", "B" }, // +7
};

const PitchParts = struct { pc: i32, letter: usize, acc: i32 };

fn parsePitch(s: []const u8) !PitchParts {
    if (s.len == 0) return error.BadPitch;
    const li = std.mem.indexOfScalar(u8, LETTERS, s[0]) orelse return error.BadPitch;
    var acc: i32 = 0;
    for (s[1..]) |c| {
        if (c == '#') acc += 1 else if (c == 'b') acc -= 1 else return error.BadPitch;
    }
    return .{ .pc = @mod(NATURAL_PC[li] + acc, 12), .letter = li, .acc = acc };
}

fn qualityToAbc(q: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, q, "maj")) return "";
    if (std.mem.eql(u8, q, "min")) return "m";
    if (std.mem.eql(u8, q, "dim")) return "dim";
    if (std.mem.eql(u8, q, "aug")) return "aug";
    if (std.mem.eql(u8, q, "7")) return "7";
    if (std.mem.eql(u8, q, "maj7")) return "maj7";
    if (std.mem.eql(u8, q, "min7")) return "m7";
    if (std.mem.eql(u8, q, "dim7")) return "dim7";
    if (std.mem.eql(u8, q, "hdim7")) return "m7b5";
    if (std.mem.eql(u8, q, "sus4")) return "sus4";
    if (std.mem.eql(u8, q, "sus2")) return "sus2";
    if (std.mem.eql(u8, q, "maj6")) return "6";
    if (std.mem.eql(u8, q, "min6")) return "m6";
    if (std.mem.eql(u8, q, "sus4(b7)")) return "7sus4";
    if (std.mem.eql(u8, q, "minmaj7")) return "m(maj7)";
    return null;
}

/// Chord tone (degree_idx 0..6, acc_offset) templates for `correctChordSpelling`.
fn qualityChroma(q: []const u8) [12]u8 {
    if (std.mem.eql(u8, q, "maj")) return .{ 2, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0 };
    if (std.mem.eql(u8, q, "min")) return .{ 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0 };
    if (std.mem.eql(u8, q, "aug")) return .{ 2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 };
    if (std.mem.eql(u8, q, "dim")) return .{ 2, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0 };
    if (std.mem.eql(u8, q, "sus4")) return .{ 2, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0 };
    if (std.mem.eql(u8, q, "sus4(b7)")) return .{ 2, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0 };
    if (std.mem.eql(u8, q, "sus2")) return .{ 2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0 };
    if (std.mem.eql(u8, q, "7")) return .{ 2, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0 };
    if (std.mem.eql(u8, q, "maj7")) return .{ 2, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1 };
    if (std.mem.eql(u8, q, "min7")) return .{ 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0 };
    if (std.mem.eql(u8, q, "minmaj7")) return .{ 2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    if (std.mem.eql(u8, q, "maj6")) return .{ 2, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0 };
    if (std.mem.eql(u8, q, "min6")) return .{ 2, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0 };
    if (std.mem.eql(u8, q, "dim7")) return .{ 2, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0 };
    if (std.mem.eql(u8, q, "hdim7")) return .{ 2, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0 };
    return .{ 2, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0 };
}

const DEFAULT_DEG = [_][2]i32{
    .{ 0, 0 }, .{ 1, -1 }, .{ 1, 0 }, .{ 2, -1 }, .{ 2, 0 }, .{ 3, 0 },
    .{ 4, -1 }, .{ 4, 0 }, .{ 4, 1 }, .{ 5, 0 }, .{ 6, -1 }, .{ 6, 0 },
};

/// Enharmonically respells a chord root under the local key (`correct_chord_spelling`).
pub fn correctChordSpelling(a: std.mem.Allocator, label: []const u8, key_label: []const u8) ![]u8 {
    if (std.mem.eql(u8, label, "N") or std.mem.eql(u8, label, "X")) return a.dupe(u8, label);
    const kcolon = std.mem.indexOfScalar(u8, key_label, ':') orelse return a.dupe(u8, label);
    const key_root = try parsePitch(key_label[0..kcolon]);
    const is_minor = std.mem.eql(u8, key_label[kcolon + 1 ..], "minor");
    const scale_pc: usize = @intCast(@mod(key_root.pc - (if (is_minor) @as(i32, 9) else 0), 12));
    const maj_key = try parsePitch(KEY_MAJOR_SPELLING[scale_pc]);
    const key_pos = CIRCLE_OF_FIFTH_INV[maj_key.letter] + maj_key.acc * 7;

    var base = label;
    var inv: []const u8 = "";
    if (std.mem.indexOfScalar(u8, label, '/')) |sl| {
        base = label[0..sl];
        inv = label[sl + 1 ..];
    }
    const colon = std.mem.indexOfScalar(u8, base, ':') orelse return a.dupe(u8, label);
    const root_p = try parsePitch(base[0..colon]);
    const quality = base[colon + 1 ..];
    const chroma = qualityChroma(quality);
    const is_dim7 = std.mem.eql(u8, quality, "dim7");

    var best_letter: usize = 0;
    var best_acc: i32 = 0;
    var best_score: i32 = std.math.maxInt(i32);
    for (0..7) |li| {
        const acc = @mod(root_p.pc - NATURAL_PC[li] + 6, 12) - 6;
        const root_pos = CIRCLE_OF_FIFTH_INV[li] + acc * 7;
        var score: i32 = 0;
        var first = true;
        for (0..12) |c| {
            if (chroma[c] == 0) continue;
            const deg = if (is_dim7 and c == 9) [2]i32{ 6, -2 } else DEFAULT_DEG[c];
            const tone_l: usize = @intCast(@mod(@as(i32, @intCast(li)) + deg[0], 7));
            const tone_pos = root_pos + MAJOR_SCALE_FIFTHS[@intCast(deg[0])] + deg[1] * 7;
            const tone_acc = @divFloor(tone_pos - CIRCLE_OF_FIFTH_INV[tone_l], 7);
            const sp_pos = CIRCLE_OF_FIFTH_INV[tone_l] + tone_acc * 7;
            const diff = @as(i32, @intCast(@abs(sp_pos - (key_pos + 2)))) - 3;
            const rel = @max(diff, 0);
            score += rel;
            if (first) {
                score += rel;
                first = false;
            }
        }
        if (score < best_score) {
            best_score = score;
            best_letter = li;
            best_acc = acc;
        }
    }
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.append(a, LETTERS[best_letter]);
    if (best_acc < 0) {
        var k: i32 = 0;
        while (k < -best_acc) : (k += 1) try buf.append(a, 'b');
    } else if (best_acc > 0) {
        var k: i32 = 0;
        while (k < best_acc) : (k += 1) try buf.append(a, '#');
    }
    try buf.append(a, ':');
    try buf.appendSlice(a, quality);
    if (inv.len > 0) {
        try buf.append(a, '/');
        try buf.appendSlice(a, inv);
    }
    return buf.toOwnedSlice(a);
}

fn bassDegreeToPitch(a: std.mem.Allocator, root: []const u8, deg_text: []const u8) ![]u8 {
    if (parsePitch(deg_text)) |_| return a.dupe(u8, deg_text) else |_| {}
    var i: usize = 0;
    var deg_acc: i32 = 0;
    while (i < deg_text.len and (deg_text[i] == '#' or deg_text[i] == 'b')) : (i += 1) {
        deg_acc += if (deg_text[i] == '#') 1 else -1;
    }
    const deg = std.fmt.parseInt(i32, deg_text[i..], 10) catch return error.BadChord;
    const rp = try parsePitch(root);
    const interval = NATURAL_PC[@intCast(@mod(deg - 1, 7))] + 12 * @divFloor(deg - 1, 7) + deg_acc;
    const target_pc: usize = @intCast(@mod(rp.pc + interval, 12));
    const target_l: usize = @intCast(@mod(@as(i32, @intCast(rp.letter)) + deg - 1, 7));
    const diff = @mod(@as(i32, @intCast(target_pc)) - NATURAL_PC[target_l] + 6, 12) - 6;
    if (diff >= -2 and diff <= 2) {
        const acc_str: []const u8 = switch (diff) {
            -2 => "bb",
            -1 => "b",
            0 => "",
            1 => "#",
            2 => "##",
            else => unreachable,
        };
        return std.fmt.allocPrint(a, "{c}{s}", .{ LETTERS[target_l], acc_str });
    }
    const use_sharp = std.mem.indexOfScalar(u8, root, '#') != null or std.mem.indexOfScalar(u8, deg_text, '#') != null;
    return a.dupe(u8, if (use_sharp) SHARP_NAMES[target_pc] else FLAT_NAMES[target_pc]);
}

pub fn chordSymbolToAbc(a: std.mem.Allocator, chord: []const u8) !?[]u8 {
    if (chord.len == 0 or std.mem.eql(u8, chord, "N") or std.mem.eql(u8, chord, "X") or std.mem.eql(u8, chord, "?")) return null;
    const colon = std.mem.indexOfScalar(u8, chord, ':') orelse return error.BadChord;
    const root = chord[0..colon];
    const desc = chord[colon + 1 ..];
    var quality = desc;
    var bass: ?[]const u8 = null;
    if (std.mem.indexOfScalar(u8, desc, '/')) |sl| {
        quality = desc[0..sl];
        bass = desc[sl + 1 ..];
    }
    const q_abc = qualityToAbc(quality) orelse return error.BadChord;
    if (bass) |b| {
        const bp = try bassDegreeToPitch(a, root, b);
        defer a.free(bp);
        return try std.fmt.allocPrint(a, "{s}{s}/{s}", .{ root, q_abc, bp });
    }
    return try std.fmt.allocPrint(a, "{s}{s}", .{ root, q_abc });
}

pub fn keySymbolToAbc(a: std.mem.Allocator, key: []const u8) ![]u8 {
    const colon = std.mem.indexOfScalar(u8, key, ':') orelse return a.dupe(u8, key);
    const root = key[0..colon];
    const mode = key[colon + 1 ..];
    const minor = std.mem.eql(u8, mode, "minor");
    const suffix: []const u8 = if (minor) "m" else "";
    const cand = try std.fmt.allocPrint(a, "{s}{s}", .{ root, suffix });
    if (keySigAccidentals(cand)) |_| return cand else |_| a.free(cand);
    const rp = try parsePitch(root);
    const pc: usize = @intCast(rp.pc);
    const flat = std.mem.indexOfScalar(u8, root, 'b') != null;
    const primary = if (flat) FLAT_NAMES[pc] else SHARP_NAMES[pc];
    const alt = if (flat) SHARP_NAMES[pc] else FLAT_NAMES[pc];
    const c1 = try std.fmt.allocPrint(a, "{s}{s}", .{ primary, suffix });
    if (keySigAccidentals(c1)) |_| return c1 else |_| a.free(c1);
    return try std.fmt.allocPrint(a, "{s}{s}", .{ alt, suffix });
}

fn keyAccidentalsArray(key: []const u8) ![7]i8 {
    const count = try keySigAccidentals(key);
    var acc: [7]i8 = @splat(0);
    const order: []const u8 = if (count > 0) "FCGDAEB" else "BEADGCF";
    const n: usize = @intCast(@abs(count));
    const val: i8 = if (count > 0) 1 else -1;
    for (order[0..n]) |c| acc[std.mem.indexOfScalar(u8, LETTERS, c).?] = val;
    return acc;
}

fn noteToAbc(a: std.mem.Allocator, midi_pitch: i32, key_acc: [7]i8, meas_acc: *[7]?i8) ![]u8 {
    var sum: i32 = 0;
    for (key_acc) |v| sum += v;
    const pitch_name = KEY_REL_NAMES[@intCast(sum + 7)][@intCast(@mod(midi_pitch, 12))];
    const letter_ch = pitch_name[0];
    const acc_s = pitch_name[1..];
    const acc_num: i8 = if (acc_s.len == 0) 0 else if (std.mem.eql(u8, acc_s, "#")) 1 else if (std.mem.eql(u8, acc_s, "##")) 2 else if (std.mem.eql(u8, acc_s, "b")) -1 else -2;
    var octave = @divFloor(midi_pitch - 60, 12);
    if (@mod(midi_pitch, 12) == 11 and acc_num == -1) octave += 1 else if (@mod(midi_pitch, 12) == 0 and acc_num == 1) octave -= 1;
    const li = std.mem.indexOfScalar(u8, LETTERS, letter_ch).?;
    const cur = meas_acc[li] orelse key_acc[li];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    if (cur != acc_num) {
        meas_acc[li] = acc_num;
        const mark: []const u8 = switch (acc_num) {
            -2 => "__",
            -1 => "_",
            0 => "=",
            1 => "^",
            2 => "^^",
            else => unreachable,
        };
        try out.appendSlice(a, mark);
    }
    if (octave > 0) {
        try out.append(a, std.ascii.toLower(letter_ch));
        var k: i32 = 1;
        while (k < octave) : (k += 1) try out.append(a, '\'');
    } else {
        try out.append(a, letter_ch);
        var k: i32 = 0;
        while (k > octave) : (k -= 1) try out.append(a, ',');
    }
    return out.toOwnedSlice(a);
}

const Beat = struct { time: f64, beat_id: u32, num: u32, den: u32 };
const Measure = struct {
    start_beat: usize,
    end_beat: usize,
    num: u32,
    den: u32,
    abc_num: u32,
    abc_den: u32,
    pad_before: bool = false,
};
const Interval = struct { start: f64, end: f64, label: []const u8 };
const NoteSpan = struct { start: f64, end: f64, pitch: u8, track: u8 };

fn gcd(a_in: u32, b_in: u32) u32 {
    var x = a_in;
    var y = b_in;
    while (y != 0) {
        const t = x % y;
        x = y;
        y = t;
    }
    return x;
}

fn lcm(a_in: u32, b_in: u32) u32 {
    return (a_in / gcd(a_in, b_in)) * b_in;
}

fn quantizeIdx(bounds: []const f64, t: f64) usize {
    var lo: usize = 0;
    var hi: usize = bounds.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (bounds[mid] < t) lo = mid + 1 else hi = mid;
    }
    return lo;
}

fn modeFirst(vals: []const u32) u32 {
    var best = vals[0];
    var best_c: usize = 0;
    for (vals) |v| {
        var c: usize = 0;
        for (vals) |u| if (u == v) {
            c += 1;
        };
        if (c > best_c) {
            best_c = c;
            best = v;
        }
    }
    return best;
}

const SUPPORTED_DURS = [_]u32{ 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1 };

fn appendDurationTokens(a: std.mem.Allocator, out: *std.ArrayList(u8), prefix: []const u8, note: []const u8, dur_in: u32, tie_out: bool) !void {
    var rem = dur_in;
    var first = true;
    while (rem > 0) {
        var chunk: u32 = 1;
        for (SUPPORTED_DURS) |d| {
            if (d <= rem) {
                chunk = d;
                break;
            }
        }
        rem -= chunk;
        const cont = !std.mem.eql(u8, note, "z") and (rem > 0 or tie_out);
        if (first) try out.appendSlice(a, prefix);
        first = false;
        try out.appendSlice(a, note);
        if (chunk > 1) try out.print(a, "{d}", .{chunk});
        if (cont) try out.append(a, '-');
    }
}

/// Converts stitched SheetSage2 decoded events into a validated two-voice ABC lead sheet.
/// When `melody_only` is true, chord symbols are omitted while both Vocal and Ins melodies are retained.
pub fn generateAbc(
    a: std.mem.Allocator,
    events: []const tok.DecodedEvent,
    duration: f64,
    melody_only: bool,
) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();

    // 1. Collect beats (`rhythm_rows`).
    var beats: std.ArrayList(Beat) = .empty;
    var cur_num: ?u32 = null;
    var cur_den: ?u32 = null;
    for (events) |ev| {
        if (ev.meter_num) |n| cur_num = n;
        if (ev.meter_den) |d| cur_den = d;
        if (ev.eighth_pos) |ep| {
            if (cur_num != null and cur_den != null) {
                const prod = ep * cur_den.?;
                if (prod % 8 == 0) {
                    const pos = prod / 8;
                    if (pos < cur_num.?) {
                        if (beats.items.len == 0 or ev.time > beats.items[beats.items.len - 1].time) {
                            try beats.append(ar, .{ .time = ev.time, .beat_id = pos + 1, .num = cur_num.?, .den = cur_den.? });
                        }
                    }
                }
            }
        }
    }
    if (beats.items.len < 2) return error.TooFewBeats;

    // 2. Collect raw melody notes and clip overlaps per voice (`notation_notes`).
    var raw_notes: std.ArrayList(NoteSpan) = .empty;
    for (events) |ev| {
        for (ev.melody.items) |n| {
            const end_t = @min(duration, n.end_time);
            if (end_t > ev.time) try raw_notes.append(ar, .{ .start = ev.time, .end = end_t, .pitch = n.pitch, .track = n.track });
        }
    }
    var notes: std.ArrayList(NoteSpan) = .empty;
    for ([_]u8{ 0, 1 }) |tr| {
        var tr_notes: std.ArrayList(NoteSpan) = .empty;
        for (raw_notes.items) |n| if (n.track == tr) try tr_notes.append(ar, n);
        std.mem.sort(NoteSpan, tr_notes.items, {}, struct {
            fn lt(_: void, x: NoteSpan, y: NoteSpan) bool {
                if (x.start != y.start) return x.start < y.start;
                if (x.pitch != y.pitch) return x.pitch < y.pitch;
                return x.end < y.end;
            }
        }.lt);
        for (tr_notes.items, 0..) |*n, i| {
            if (i + 1 < tr_notes.items.len and n.end > tr_notes.items[i + 1].start + 1e-6) {
                n.end = tr_notes.items[i + 1].start;
            }
            if (n.end > n.start + 1e-6) try notes.append(ar, n.*);
        }
    }

    // Extend final beat boundary to cover song duration / last note.
    const tail_start = beats.items.len -| 9;
    var diffs: [8]f64 = undefined;
    const nd = beats.items.len - 1 - tail_start;
    for (0..nd) |k| diffs[k] = beats.items[tail_start + k + 1].time - beats.items[tail_start + k].time;
    std.mem.sort(f64, diffs[0..nd], {}, std.sort.asc(f64));
    const period = if (nd % 2 == 1) diffs[nd / 2] else 0.5 * (diffs[nd / 2 - 1] + diffs[nd / 2]);
    if (!(period > 0)) return error.InvalidBeats;
    var max_end = duration;
    for (notes.items) |n| if (n.end > max_end) {
        max_end = n.end;
    };
    while (beats.items[beats.items.len - 1].time < max_end - 1e-6) {
        const prev = beats.items[beats.items.len - 1];
        try beats.append(ar, .{
            .time = prev.time + period,
            .beat_id = (prev.beat_id % prev.num) + 1,
            .num = prev.num,
            .den = prev.den,
        });
    }

    // 3. Collect key, chord, and structure intervals.
    var raw_keys: std.ArrayList(Interval) = .empty;
    var raw_chords: std.ArrayList(Interval) = .empty;
    var raw_structs: std.ArrayList(Interval) = .empty;
    for (events) |ev| {
        if (ev.key) |k| try raw_keys.append(ar, .{ .start = ev.time, .end = duration, .label = tok.keyLabel(k) });
        if (!melody_only) {
            if (ev.chord) |c| {
                var cbuf: [32]u8 = undefined;
                const s = try ar.dupe(u8, tok.fullChordLabel(c, &cbuf));
                try raw_chords.append(ar, .{ .start = ev.time, .end = duration, .label = s });
            }
        }
        if (ev.structure) |st| try raw_structs.append(ar, .{ .start = ev.time, .end = duration, .label = tok.STRUCTURE_LABELS[st] });
    }
    if (raw_keys.items.len == 0) return error.NoKeyDecoded;
    for ([_]*std.ArrayList(Interval){ &raw_keys, &raw_chords, &raw_structs }) |list| {
        for (list.items, 0..) |*iv, i| {
            iv.end = if (i + 1 < list.items.len) list.items[i + 1].start else duration;
        }
    }

    // Key-aware chord spelling.
    if (!melody_only) {
        for (raw_chords.items) |*ch| {
            if (ch.end <= ch.start) continue;
            const mid = 0.5 * (ch.start + ch.end);
            var key_lbl = raw_keys.items[raw_keys.items.len - 1].label;
            for (raw_keys.items[0 .. raw_keys.items.len - 1]) |k| {
                if (mid <= k.end) {
                    key_lbl = k.label;
                    break;
                }
            }
            ch.label = try correctChordSpelling(ar, ch.label, key_lbl);
        }
    }
    for (raw_keys.items) |*k| k.label = try keySymbolToAbc(ar, k.label);

    // 4. Infer measures from downbeats (`infer_measures`).
    var downbeats: std.ArrayList(usize) = .empty;
    for (beats.items, 0..) |b, i| if (b.beat_id == 1) try downbeats.append(ar, i);
    if (downbeats.items.len == 0) return error.NoDownbeat;

    var measures: std.ArrayList(Measure) = .empty;
    const Span = struct { s: usize, e: usize, partial: bool };
    var spans: std.ArrayList(Span) = .empty;
    if (downbeats.items[0] > 0) try spans.append(ar, .{ .s = 0, .e = downbeats.items[0], .partial = false });
    for (0..downbeats.items.len - 1) |i| try spans.append(ar, .{ .s = downbeats.items[i], .e = downbeats.items[i + 1], .partial = false });
    if (downbeats.items[downbeats.items.len - 1] < beats.items.len - 1) {
        try spans.append(ar, .{ .s = downbeats.items[downbeats.items.len - 1], .e = beats.items.len - 1, .partial = true });
    }
    for (spans.items) |sp| {
        const cnt: u32 = @intCast(sp.e - sp.s);
        const dens = try ar.alloc(u32, cnt);
        const nums = try ar.alloc(u32, cnt);
        for (beats.items[sp.s..sp.e], 0..) |b, k| {
            dens[k] = b.den;
            nums[k] = b.num;
        }
        const den = modeFirst(dens);
        const decl_num = modeFirst(nums);
        var uniform_num = true;
        for (nums) |n| if (n != decl_num) {
            uniform_num = false;
        };
        var uniform_den = true;
        for (dens) |d| if (d != den) {
            uniform_den = false;
        };
        const pad_final = sp.partial and uniform_num and uniform_den and decl_num >= cnt;
        try measures.append(ar, .{
            .start_beat = sp.s,
            .end_beat = sp.e,
            .num = cnt,
            .den = den,
            .abc_num = if (pad_final) decl_num else cnt,
            .abc_den = den,
        });
    }
    if (measures.items.len >= 2) {
        const m0 = &measures.items[0];
        const m1 = measures.items[1];
        if (@as(f64, @floatFromInt(m0.num)) / @as(f64, @floatFromInt(m0.den)) <
            @as(f64, @floatFromInt(m1.abc_num)) / @as(f64, @floatFromInt(m1.abc_den)))
        {
            m0.abc_num = m1.abc_num;
            m0.abc_den = m1.abc_den;
            m0.pad_before = true;
        }
    }

    // 5. Build subbeat grid (`_build_grid`).
    const n_intervals = beats.items.len - 1;
    const n_sub = n_intervals * SUBBEAT_DIVISION + 1;
    const sub_times = try ar.alloc(f64, n_sub);
    const sub_dens = try ar.alloc(u32, n_sub);
    var total_quarters: f64 = 0.0;
    const beat_dens = try ar.alloc(u32, n_intervals);
    for (measures.items) |m| @memset(beat_dens[m.start_beat..m.end_beat], m.den);
    for (0..n_intervals) |bi| {
        const t0 = beats.items[bi].time;
        const t1 = beats.items[bi + 1].time;
        const den = beat_dens[bi];
        const qstep = 4.0 / @as(f64, @floatFromInt(den)) / @as(f64, SUBBEAT_DIVISION);
        for (0..SUBBEAT_DIVISION) |s| {
            const idx = bi * SUBBEAT_DIVISION + s;
            sub_times[idx] = t0 + (t1 - t0) * @as(f64, @floatFromInt(s)) / @as(f64, SUBBEAT_DIVISION);
            sub_dens[idx] = den;
            total_quarters += qstep;
        }
    }
    sub_times[n_sub - 1] = beats.items[n_intervals].time;
    sub_dens[n_sub - 1] = beat_dens[n_intervals - 1];
    const bounds = try ar.alloc(f64, n_sub - 1);
    for (0..n_sub - 1) |k| bounds[k] = 0.5 * (sub_times[k] + sub_times[k + 1]);

    // Quantize voices, keys, chords, structures.
    const voices: [2][]i32 = .{ try ar.alloc(i32, n_sub), try ar.alloc(i32, n_sub) };
    @memset(voices[0], 0);
    @memset(voices[1], 0);
    for (notes.items) |n| {
        const s0 = @min(quantizeIdx(bounds, n.start), n_sub - 1);
        const s1 = @min(quantizeIdx(bounds, n.end), n_sub - 1);
        if (s1 <= s0) continue;
        const v = voices[n.track];
        const sustain: i32 = @as(i32, n.pitch) * 2 + 2;
        @memset(v[s0..s1], sustain);
        v[s0] = sustain + 1;
    }

    const key_arr = try ar.alloc([]const u8, n_sub);
    @memset(key_arr, raw_keys.items[0].label);
    for (raw_keys.items) |iv| {
        if (iv.end <= iv.start) continue;
        const s0 = @min(quantizeIdx(bounds, @max(sub_times[0], iv.start)), n_sub - 1);
        const s1 = @min(quantizeIdx(bounds, @min(sub_times[n_sub - 1], iv.end)), n_sub - 1);
        if (s1 > s0) @memset(key_arr[s0..s1], iv.label);
    }
    if (n_sub > 1) key_arr[n_sub - 1] = key_arr[n_sub - 2];

    const chord_arr = try ar.alloc([]const u8, n_sub);
    @memset(chord_arr, "N");
    if (!melody_only) {
        for (raw_chords.items) |iv| {
            if (iv.end <= iv.start) continue;
            const s0 = @min(quantizeIdx(bounds, @max(sub_times[0], iv.start)), n_sub - 1);
            const s1 = @min(quantizeIdx(bounds, @min(sub_times[n_sub - 1], iv.end)), n_sub - 1);
            if (s1 > s0) @memset(chord_arr[s0..s1], iv.label);
        }
        if (n_sub > 1) chord_arr[n_sub - 1] = chord_arr[n_sub - 2];
    }

    const StructEv = struct { t: usize, label: []const u8 };
    var struct_evs: std.ArrayList(StructEv) = .empty;
    for (raw_structs.items) |iv| {
        if (iv.end <= iv.start) continue;
        const st = @min(quantizeIdx(bounds, @max(sub_times[0], iv.start)), n_sub - 1);
        try struct_evs.append(ar, .{ .t = st, .label = iv.label });
    }

    // 6. Compute L:1/unit_den and Q:1/4=bpm.
    var unit_den: u32 = 1;
    for (measures.items) |m| {
        unit_den = lcm(unit_den, m.den * @as(u32, SUBBEAT_DIVISION));
        unit_den = lcm(unit_den, m.abc_den * @as(u32, SUBBEAT_DIVISION));
    }
    const span_sec = sub_times[n_sub - 1] - sub_times[0];
    const tempo: u32 = if (span_sec > 0) @intFromFloat(@round(total_quarters / span_sec * 60.0)) else 120;

    // 7. Serialize header and measure groups (`score_to_abc`).
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const m0 = measures.items[0];
    try out.print(
        a,
        "X:1\nT:\nM:{d}/{d}\nL:1/{d}\nQ:1/4={d}\n" ++
            "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n" ++
            "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n" ++
            "K:{s}\n",
        .{ m0.abc_num, m0.abc_den, unit_den, tempo, key_arr[m0.start_beat * SUBBEAT_DIVISION] },
    );

    // Group up to 4 measures, breaking on meter, key, or structure changes.
    var gi: usize = 0;
    var active_num = m0.abc_num;
    var active_den = m0.abc_den;
    var active_key = key_arr[m0.start_beat * SUBBEAT_DIVISION];
    var active_struct: []const u8 = "";

    while (gi < measures.items.len) {
        const g_start = gi;
        const first_m = measures.items[g_start];
        const meter_changed = first_m.abc_num != active_num or first_m.abc_den != active_den;
        const fk = key_arr[first_m.start_beat * SUBBEAT_DIVISION];
        const key_changed = !std.mem.eql(u8, fk, active_key);

        // Emit any new structure comments at the start of this group.
        for (struct_evs.items) |se| {
            if (se.t >= first_m.start_beat * SUBBEAT_DIVISION and se.t < first_m.end_beat * SUBBEAT_DIVISION) {
                if (!std.mem.eql(u8, se.label, active_struct)) {
                    try out.print(a, "% {s}\n", .{se.label});
                    active_struct = se.label;
                }
            }
        }
        active_num = first_m.abc_num;
        active_den = first_m.abc_den;
        active_key = key_arr[first_m.end_beat * SUBBEAT_DIVISION - 1];
        gi += 1;

        while (gi < measures.items.len and gi - g_start < 4) {
            const m = measures.items[gi];
            const mk = key_arr[m.start_beat * SUBBEAT_DIVISION];
            var has_new_struct = false;
            for (struct_evs.items) |se| {
                if (se.t >= m.start_beat * SUBBEAT_DIVISION and se.t < m.end_beat * SUBBEAT_DIVISION and !std.mem.eql(u8, se.label, active_struct)) {
                    has_new_struct = true;
                    break;
                }
            }
            if (m.abc_num != active_num or m.abc_den != active_den or !std.mem.eql(u8, mk, active_key) or has_new_struct) break;
            active_key = key_arr[m.end_beat * SUBBEAT_DIVISION - 1];
            gi += 1;
        }

        const g_measures = measures.items[g_start..gi];
        for ([_][]const u8{ "Vocal", "Ins" }, 0..) |vid, vi| {
            try out.print(a, "V: {s}\n", .{vid});
            if (meter_changed) try out.print(a, "M:{d}/{d}\n", .{ first_m.abc_num, first_m.abc_den });
            if (key_changed) try out.print(a, "K:{s}\n", .{fk});

            var rest_run: usize = 0;
            for (g_measures) |m| {
                const bar = try renderMeasure(ar, voices[vi], key_arr, chord_arr, sub_dens, vi == 0, m, unit_den);
                if (isPlainRestMeasure(bar)) {
                    rest_run += 1;
                } else {
                    if (rest_run > 0) {
                        if (rest_run == 1) try out.appendSlice(a, "Z|") else try out.print(a, "Z{d}|", .{rest_run});
                        rest_run = 0;
                    }
                    try out.appendSlice(a, bar);
                    try out.append(a, '|');
                }
            }
            if (rest_run > 0) {
                if (rest_run == 1) try out.appendSlice(a, "Z|") else try out.print(a, "Z{d}|", .{rest_run});
            }
            try out.append(a, '\n');
        }
    }
    return out.toOwnedSlice(a);
}

fn isPlainRestMeasure(bar: []const u8) bool {
    if (bar.len == 0) return false;
    var i: usize = 0;
    while (i < bar.len) {
        if (bar[i] != 'z') return false;
        i += 1;
        while (i < bar.len and std.ascii.isDigit(bar[i])) i += 1;
    }
    return true;
}

fn sameSegment(v0: i32, v1: i32) bool {
    if (v0 == 0) return v1 == 0;
    return v1 == (@divFloor(v0, 2) - 1) * 2 + 2;
}

fn renderMeasure(
    ar: std.mem.Allocator,
    voice: []const i32,
    key_arr: []const []const u8,
    chord_arr: []const []const u8,
    sub_dens: []const u32,
    show_chords: bool,
    m: Measure,
    unit_den: u32,
) ![]u8 {
    const start_t = m.start_beat * SUBBEAT_DIVISION;
    const end_t = m.end_beat * SUBBEAT_DIVISION;
    var cur_key = key_arr[start_t];
    var key_acc = try keyAccidentalsArray(cur_key);
    var meas_acc: [7]?i8 = @splat(null);

    const actual_units = m.num * unit_den / m.den;
    const abc_units = m.abc_num * unit_den / m.abc_den;
    const pad_units = abc_units -| actual_units;
    var lead_pad: u32 = if (m.pad_before) pad_units else 0;
    var trail_pad: u32 = if (m.pad_before) 0 else pad_units;

    var out: std.ArrayList(u8) = .empty;
    var t = start_t;
    while (t < end_t) {
        var next_t = end_t;
        for (t + 1..end_t) |p| {
            if (!sameSegment(voice[t], voice[p]) or
                !std.mem.eql(u8, key_arr[p], key_arr[p - 1]) or
                (show_chords and !std.mem.eql(u8, chord_arr[p], chord_arr[p - 1])))
            {
                next_t = p;
                break;
            }
        }
        var prefix: std.ArrayList(u8) = .empty;
        if (t > start_t and !std.mem.eql(u8, key_arr[t], cur_key)) {
            cur_key = key_arr[t];
            key_acc = try keyAccidentalsArray(cur_key);
            meas_acc = @splat(null);
            try prefix.print(ar, "[K:{s}]", .{cur_key});
        }
        if (show_chords and (t == start_t or !std.mem.eql(u8, chord_arr[t], chord_arr[t - 1]))) {
            if (try chordSymbolToAbc(ar, chord_arr[t])) |ct| {
                try prefix.print(ar, "\"{s}\"", .{ct});
            }
        }
        const val = voice[t];
        const note_text: []const u8 = if (val == 0) "z" else try noteToAbc(ar, @divFloor(val, 2) - 1, key_acc, &meas_acc);
        var dur: u32 = 0;
        for (sub_dens[t..next_t]) |d| dur += unit_den / (d * @as(u32, SUBBEAT_DIVISION));

        if (t == start_t and lead_pad > 0) {
            if (val == 0 and prefix.items.len == 0) {
                dur += lead_pad;
            } else {
                try appendDurationTokens(ar, &out, "", "z", lead_pad, false);
            }
            lead_pad = 0;
        }
        if (val == 0 and next_t == end_t and trail_pad > 0) {
            dur += trail_pad;
            trail_pad = 0;
        }
        const tie_out = val > 0 and next_t < voice.len and sameSegment(val, voice[next_t]);
        try appendDurationTokens(ar, &out, prefix.items, note_text, dur, tie_out);
        t = next_t;
    }
    if (trail_pad > 0) try appendDurationTokens(ar, &out, "", "z", trail_pad, false);
    return out.toOwnedSlice(ar);
}

// ── tests ──

const testing = std.testing;

test "acemusic sheetsage notation: chord spelling and two-voice ABC output respect melody_only" {
    const a = testing.allocator;
    const sp = try correctChordSpelling(a, "A#:maj", "Bb:major");
    defer a.free(sp);
    try testing.expectEqualStrings("Bb:maj", sp);

    // Build a 1-bar 4/4 C-major synthetic event sequence (120 BPM = 0.5s/beat).
    var events: [5]tok.DecodedEvent = .{
        .{ .subbeat = 0, .time = 0.0, .meter_num = 4, .meter_den = 4, .eighth_pos = 0, .key = 0, .chord = 1, .structure = 3 },
        .{ .subbeat = 4, .time = 0.5, .eighth_pos = 2 },
        .{ .subbeat = 8, .time = 1.0, .eighth_pos = 4 },
        .{ .subbeat = 12, .time = 1.5, .eighth_pos = 6 },
        .{ .subbeat = 16, .time = 2.0, .eighth_pos = 0 },
    };
    try events[0].melody.append(a, .{ .pitch = 60, .track = 0, .duration_bin = 3, .duration_steps = 4, .end_time = 0.5 });
    defer events[0].deinit(a);

    const full = try generateAbc(a, &events, 2.0, false);
    defer a.free(full);
    try testing.expect(std.mem.indexOf(u8, full, "M:4/4\nL:1/16\nQ:1/4=120\n") != null);
    try testing.expect(std.mem.indexOf(u8, full, "K:C\n") != null);
    try testing.expect(std.mem.indexOf(u8, full, "% verse\n") != null);
    try testing.expect(std.mem.indexOf(u8, full, "\"C/D\"C4z12|") != null);
    try testing.expect(std.mem.indexOf(u8, full, "V: Ins\nZ|") != null);

    const mel_only = try generateAbc(a, &events, 2.0, true);
    defer a.free(mel_only);
    try testing.expect(std.mem.indexOf(u8, mel_only, "\"C/D\"") == null);
    try testing.expect(std.mem.indexOf(u8, mel_only, "C4z12|") != null);
}
