//! EMA Lightning's text frontend: written Turkish in, the model's alphabet out.
//!
//! The engine calls `alphabet(spoken(text), vocab)`. `spoken` first runs `clean` (the reference's
//! UNSAFE control/bidi characters become spaces, invalid UTF-8 is dropped), then reads numbers,
//! decimals, percentages, clock times, ordinals and lira amounts aloud in Turkish words; it
//! replaces the reference's normalizer-tr. Notation it does not recognise is left as written
//! (the alphabet step then drops its digits). `alphabet` ports frontend.py's `alphabet`.

const std = @import("std");

const Out = std.ArrayList(u8);

// ---------------------------------------------------------------- UTF-8

const Cp = struct { cp: u21, len: usize };

/// The code point at `s[i]`, or null for a malformed or overlong sequence.
fn decode(s: []const u8, i: usize) ?Cp {
    const b0 = s[i];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    const len: usize = if (b0 >= 0xC2 and b0 <= 0xDF) 2 else if (b0 >= 0xE0 and b0 <= 0xEF) 3 else if (b0 >= 0xF0 and b0 <= 0xF4) 4 else return null;
    if (i + len > s.len) return null;
    var cp: u21 = @intCast(b0 & (@as(u8, 0x7F) >> @intCast(len)));
    for (s[i + 1 .. i + len]) |b| {
        if (b & 0xC0 != 0x80) return null;
        cp = (cp << 6) | (b & 0x3F);
    }
    const min: u21 = switch (len) {
        2 => 0x80,
        3 => 0x800,
        else => 0x10000,
    };
    if (cp < min or cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF)) return null;
    return .{ .cp = cp, .len = len };
}

fn appendCp(a: std.mem.Allocator, out: *Out, cp: u21) !void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
    try out.appendSlice(a, buf[0..n]);
}

/// The code point ending just before `s[i]` (s is valid UTF-8), or null at the start.
fn prevCp(s: []const u8, i: usize) ?u21 {
    if (i == 0) return null;
    var k = i - 1;
    while (k > 0 and i - k < 4 and s[k] & 0xC0 == 0x80) k -= 1;
    const d = decode(s, k) orelse return null;
    return if (k + d.len == i) d.cp else null;
}

/// A letter or digit: a number glued to one (H2O, A4, 3ü) is not read.
fn isWordCp(cp: u21) bool {
    if (cp < 0x80) return std.ascii.isAlphanumeric(@intCast(cp));
    return (cp >= 0xC0 and cp <= 0x24F and cp != 0xD7 and cp != 0xF7) or
        (cp >= 0x370 and cp <= 0x58F) or (cp >= 0x1E00 and cp <= 0x1EFF);
}

fn isLowerCp(cp: u21) bool {
    if (cp < 0x80) return cp >= 'a' and cp <= 'z';
    return (cp >= 0xDF and cp <= 0xFF and cp != 0xF7) or cp == 0x11F or cp == 0x131 or cp == 0x15F;
}

// ---------------------------------------------------------------- clean

fn isUnsafe(cp: u21) bool {
    return cp <= 0x08 or (cp >= 0x0B and cp <= 0x1F) or (cp >= 0x7F and cp <= 0x9F) or cp == 0x061C or
        cp == 0x200E or cp == 0x200F or (cp >= 0x202A and cp <= 0x202E) or (cp >= 0x2066 and cp <= 0x2069);
}

/// frontend.py's UNSAFE characters become spaces; malformed UTF-8 bytes are dropped.
pub fn clean(a: std.mem.Allocator, text: []const u8) ![]u8 {
    var out: Out = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, text.len);
    var i: usize = 0;
    while (i < text.len) {
        const d = decode(text, i) orelse {
            i += 1;
            continue;
        };
        if (isUnsafe(d.cp)) try out.append(a, ' ') else try out.appendSlice(a, text[i .. i + d.len]);
        i += d.len;
    }
    return out.toOwnedSlice(a);
}

// ---------------------------------------------------------------- number words

const ones = [_][]const u8{ "", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz" };
const tens = [_][]const u8{ "", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan" };
const digit_words = [_][]const u8{ "sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz" };

fn word(a: std.mem.Allocator, out: *Out, start: usize, w: []const u8) !void {
    if (out.items.len > start) try out.append(a, ' ');
    try out.appendSlice(a, w);
}

fn hundreds(a: std.mem.Allocator, out: *Out, start: usize, n: u64) !void {
    const h = n / 100;
    if (h > 1) try word(a, out, start, ones[h]);
    if (h > 0) try word(a, out, start, "yüz");
    if ((n / 10) % 10 > 0) try word(a, out, start, tens[(n / 10) % 10]);
    if (n % 10 > 0) try word(a, out, start, ones[n % 10]);
}

/// Turkish cardinal: "bin", never "bir bin"; "yüz", never "bir yüz"; but "bir milyon".
fn cardinal(a: std.mem.Allocator, out: *Out, n: u64) !void {
    if (n == 0) return out.appendSlice(a, "sıfır");
    const start = out.items.len;
    const scales = [_]struct { v: u64, w: []const u8 }{
        .{ .v = 1_000_000_000_000, .w = "trilyon" }, .{ .v = 1_000_000_000, .w = "milyar" },
        .{ .v = 1_000_000, .w = "milyon" },          .{ .v = 1000, .w = "bin" },
    };
    var rest = n;
    for (scales) |sc| {
        const g = rest / sc.v;
        rest %= sc.v;
        if (g == 0) continue;
        if (!(g == 1 and sc.v == 1000)) try hundreds(a, out, start, g);
        try word(a, out, start, sc.w);
    }
    if (rest > 0) try hundreds(a, out, start, rest);
}

fn digitsAloud(a: std.mem.Allocator, out: *Out, digits: []const u8) !void {
    for (digits, 0..) |c, k| {
        if (k > 0) try out.append(a, ' ');
        try out.appendSlice(a, digit_words[c - '0']);
    }
}

const ordinal_of = [_][2][]const u8{
    .{ "sıfır", "sıfırıncı" },
    .{ "bir", "birinci" },
    .{ "iki", "ikinci" },
    .{ "üç", "üçüncü" },
    .{ "dört", "dördüncü" },
    .{ "beş", "beşinci" },
    .{ "altı", "altıncı" },
    .{ "yedi", "yedinci" },
    .{ "sekiz", "sekizinci" },
    .{ "dokuz", "dokuzuncu" },
    .{ "on", "onuncu" },
    .{ "yirmi", "yirminci" },
    .{ "otuz", "otuzuncu" },
    .{ "kırk", "kırkıncı" },
    .{ "elli", "ellinci" },
    .{ "altmış", "altmışıncı" },
    .{ "yetmiş", "yetmişinci" },
    .{ "seksen", "sekseninci" },
    .{ "doksan", "doksanıncı" },
    .{ "yüz", "yüzüncü" },
    .{ "bin", "bininci" },
    .{ "milyon", "milyonuncu" },
    .{ "milyar", "milyarıncı" },
    .{ "trilyon", "trilyonuncu" },
};

fn ordinal(a: std.mem.Allocator, out: *Out, n: u64) !void {
    const start = out.items.len;
    try cardinal(a, out, n);
    const last = if (std.mem.lastIndexOfScalar(u8, out.items[start..], ' ')) |k| start + k + 1 else start;
    for (ordinal_of) |e| {
        if (std.mem.eql(u8, out.items[last..], e[0])) {
            out.shrinkRetainingCapacity(last);
            return out.appendSlice(a, e[1]);
        }
    }
    unreachable;
}

// ---------------------------------------------------------------- spoken

/// An integer as written: plain digits, or '.'-grouped thousands (1.250.000).
const Int = struct {
    /// null when the run is read digit by digit (a leading zero, or past trilyon).
    value: ?u64,
    src: []const u8,

    fn parse(s: []const u8) ?Int {
        if (s.len == 0) return null;
        if (std.mem.indexOfScalar(u8, s, '.') == null) {
            if ((s.len > 1 and s[0] == '0') or s.len > 15) return .{ .value = null, .src = s };
            return .{ .value = std.fmt.parseInt(u64, s, 10) catch unreachable, .src = s };
        }
        var v: u64 = 0;
        var count: usize = 0;
        var it = std.mem.splitScalar(u8, s, '.');
        var k: usize = 0;
        while (it.next()) |g| : (k += 1) {
            const ok = if (k == 0) g.len >= 1 and g.len <= 3 and g[0] != '0' else g.len == 3;
            count += g.len;
            if (!ok or count > 15) return null;
            for (g) |c| v = v * 10 + (c - '0');
        }
        return .{ .value = v, .src = s };
    }

    fn say(r: Int, a: std.mem.Allocator, out: *Out) !void {
        if (r.value) |v| return cardinal(a, out, v);
        try digitsAloud(a, out, r.src);
    }
};

fn startsWithAt(s: []const u8, i: usize, needle: []const u8) bool {
    return i <= s.len and std.mem.startsWith(u8, s[i..], needle);
}

fn endsWithBefore(s: []const u8, i: usize, needle: []const u8) bool {
    return std.mem.endsWith(u8, s[0..i], needle);
}

const lira_sign = "₺";

/// "saat " (any case) right before `i`, as a word of its own.
fn afterSaat(s: []const u8, i: usize) bool {
    if (i < 5 or s[i - 1] != ' ') return false;
    if (!std.ascii.eqlIgnoreCase(s[i - 5 .. i - 1], "saat")) return false;
    const p = prevCp(s, i - 5) orelse return true;
    return !isWordCp(p);
}

/// A suffix glued by an apostrophe (3'te, 14:30'da): the apostrophe goes, the letters stay.
fn apostropheSuffix(s: []const u8, j: usize) ?struct { start: usize, end: usize } {
    const q: usize = if (startsWithAt(s, j, "'")) 1 else if (startsWithAt(s, j, "’")) 3 else return null;
    var k = j + q;
    while (k < s.len) {
        const d = decode(s, k) orelse break;
        if (!isLowerCp(d.cp)) break;
        k += d.len;
    }
    return if (k > j + q) .{ .start = j + q, .end = k } else null;
}

/// A suffix written after TL harmonises with "te-le"; after "lira" its front vowels turn back.
fn liraSuffix(a: std.mem.Allocator, out: *Out, suffix: []const u8) !void {
    var i: usize = 0;
    while (i < suffix.len) {
        const d = decode(suffix, i).?;
        const cp: u21 = switch (d.cp) {
            'e' => 'a',
            'i' => 0x131,
            0xF6 => 'o',
            0xFC => 'u',
            else => d.cp,
        };
        try appendCp(a, out, cp);
        i += d.len;
    }
}

/// Reads the numeric token starting at `s[i]` into `out`; returns where copying resumes.
/// `vf` is where the bytes `out` holds verbatim begin (a prefix sign is popped only from those).
fn number(a: std.mem.Allocator, out: *Out, s: []const u8, i: usize, vf: usize) !usize {
    var j = i;
    while (j < s.len) {
        if (std.ascii.isDigit(s[j])) {
            j += 1;
        } else if (std.mem.indexOfScalar(u8, separators, s[j]) != null and j + 1 < s.len and std.ascii.isDigit(s[j + 1])) {
            j += 1;
        } else break;
    }
    const tok = s[i..j];
    const glued_prev = if (prevCp(s, i)) |p| isWordCp(p) else false;
    const glued_next = j < s.len and isWordCp((decode(s, j) orelse Cp{ .cp = ' ', .len = 1 }).cp);
    if (glued_prev or glued_next) {
        // H2O, A4, 10kg: digit by digit, set apart from the letters
        if (glued_prev) try out.append(a, ' ');
        try spell(a, out, tok, true);
        if (glued_next) try out.append(a, ' ');
        return j;
    }

    // clock time: H(H):MM, or H(H).MM right after "saat"
    if (tok.len >= 4 and tok.len <= 5) {
        const sep = tok.len - 3;
        const c = tok[sep];
        if ((c == ':' or (c == '.' and afterSaat(s, i))) and
            std.mem.indexOfAny(u8, tok[0..sep], separators) == null and std.mem.indexOfAny(u8, tok[sep + 1 ..], separators) == null)
        {
            const h = std.fmt.parseInt(u8, tok[0..sep], 10) catch unreachable;
            const m = std.fmt.parseInt(u8, tok[sep + 1 ..], 10) catch unreachable;
            const clock = h <= 23 and m <= 59;
            // a colon out of clock range still reads both halves, as normalizer-tr does
            if (clock or c == ':') {
                try cardinal(a, out, h);
                if (m > 0 or !clock) {
                    try out.append(a, ' ');
                    try cardinal(a, out, m);
                }
                return glue(a, out, s, j);
            }
        }
    }

    if (Date.parse(tok)) |dt| {
        try cardinal(a, out, dt.day);
        try out.append(a, ' ');
        try out.appendSlice(a, months[dt.month - 1]);
        try out.append(a, ' ');
        try cardinal(a, out, dt.year);
        return glue(a, out, s, j);
    }

    // integer or decimal; any other shape is read with its separators
    const comma = std.mem.indexOfScalar(u8, tok, ',');
    if (std.mem.indexOfAny(u8, tok, ":-/") != null) return spelled(a, out, s, tok, j);
    if (comma) |cpos| if (std.mem.indexOfAnyPos(u8, tok, cpos + 1, ".,") != null) return spelled(a, out, s, tok, j);
    const int_src = tok[0 .. comma orelse tok.len];
    const int = Int.parse(int_src) orelse return spelled(a, out, s, tok, j);
    const frac: ?[]const u8 = if (comma) |cpos| tok[cpos + 1 ..] else null;

    const neg = i >= 1 and s[i - 1] == '-' and i - 1 >= vf and
        (i == 1 or s[i - 2] == ' ' or s[i - 2] == '\t' or s[i - 2] == '\n' or s[i - 2] == '(' or s[i - 2] == '[');
    const pct_pre = !neg and i >= 1 and s[i - 1] == '%' and i - 1 >= vf and
        (prevCp(s, i - 1) == null or !isWordCp(prevCp(s, i - 1).?));
    const pct_suf = !pct_pre and j < s.len and s[j] == '%';
    const lira_pre: usize = if (pct_pre or neg) 0 else if (endsWithBefore(s, i, lira_sign) and i - 3 >= vf)
        3
    else if (endsWithBefore(s, i, lira_sign ++ " ") and i - 4 >= vf) 4 else 0;
    const lira_suf: usize = if (pct_suf) 0 else if (startsWithAt(s, j, lira_sign))
        3
    else if (startsWithAt(s, j, " " ++ lira_sign))
        4
    else if (startsWithAt(s, j, " TL") and (j + 3 == s.len or !isWordCp((decode(s, j + 3) orelse Cp{ .cp = ' ', .len = 1 }).cp))) 3 else 0;
    const kurus_ok = frac == null or frac.?.len <= 2;
    const money = (lira_pre > 0 or lira_suf > 0) and !pct_pre;

    if (neg) out.shrinkRetainingCapacity(out.items.len - 1);
    if (pct_pre) out.shrinkRetainingCapacity(out.items.len - 1);
    if (money and lira_pre > 0) out.shrinkRetainingCapacity(out.items.len - lira_pre);
    if (pct_pre or pct_suf) try out.appendSlice(a, "yüzde ");
    if (neg) try out.appendSlice(a, "eksi ");

    if (money) {
        const kurus: u64 = if (frac) |f| switch (f.len) {
            1 => (f[0] - '0') * 10,
            2 => (f[0] - '0') * 10 + (f[1] - '0'),
            else => 0,
        } else 0;
        const zero_lira = if (int.value) |v| v == 0 else false;
        if (!kurus_ok) {
            try int.say(a, out);
            try out.appendSlice(a, " virgül ");
            try digitsAloud(a, out, frac.?);
            try out.appendSlice(a, " lira");
        } else if (!(zero_lira and kurus > 0)) {
            try int.say(a, out);
            try out.appendSlice(a, " lira");
        }
        if (kurus > 0) {
            if (!zero_lira) try out.append(a, ' ');
            try cardinal(a, out, kurus);
            try out.appendSlice(a, " kuruş");
        }
        var end = j + lira_suf;
        if (lira_suf == 3 and s[j] == ' ') {
            // "TL'ye": the suffix follows lira's vowels
            if (apostropheSuffix(s, end)) |sx| {
                try liraSuffix(a, out, s[sx.start..sx.end]);
                return sx.end;
            }
        }
        if (lira_suf == 0) end = j;
        return glue(a, out, s, end);
    }

    if (frac) |f| {
        try int.say(a, out);
        try out.appendSlice(a, " virgül ");
        try digitsAloud(a, out, f);
        return glue(a, out, s, j + @intFromBool(pct_suf));
    }

    // ordinal: "3. kat"
    if (!neg and !pct_pre and !pct_suf and int.value != null and startsWithAt(s, j, ". ") and j + 2 < s.len) {
        if (decode(s, j + 2)) |d| {
            if (isLowerCp(d.cp)) {
                try ordinal(a, out, int.value.?);
                return j + 1;
            }
        }
    }
    try int.say(a, out);
    return glue(a, out, s, j + @intFromBool(pct_suf));
}

const separators = ".,:-/";
const months = [_][]const u8{ "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık" };

/// d.m.yyyy, dd/mm/yyyy or yyyy-mm-dd, with a real day (1-31) and month (1-12).
const Date = struct {
    day: u8,
    month: u8,
    year: u64,

    fn parse(tok: []const u8) ?Date {
        const sep_at = std.mem.indexOfAny(u8, tok, "./-") orelse return null;
        const sep = tok[sep_at];
        var parts: [3][]const u8 = undefined;
        var it = std.mem.splitScalar(u8, tok, sep);
        var n: usize = 0;
        while (it.next()) |part| : (n += 1) {
            if (n == 3 or std.mem.indexOfAny(u8, part, separators) != null) return null;
            parts[n] = part;
        }
        if (n != 3) return null;
        const d, const m, const y = if (sep == '-') .{ parts[2], parts[1], parts[0] } else .{ parts[0], parts[1], parts[2] };
        const short_ok = if (sep == '-') d.len == 2 and m.len == 2 else d.len <= 2 and m.len <= 2;
        if (!short_ok or y.len != 4 or y[0] == '0') return null;
        const day = std.fmt.parseInt(u8, d, 10) catch return null;
        const month = std.fmt.parseInt(u8, m, 10) catch return null;
        if (day < 1 or day > 31 or month < 1 or month > 12) return null;
        return .{ .day = day, .month = month, .year = std.fmt.parseInt(u64, y, 10) catch return null };
    }
};

/// A digit token no rule reads: each digit group aloud, each separator as its name.
fn spell(a: std.mem.Allocator, out: *Out, tok: []const u8, digitwise: bool) !void {
    var k: usize = 0;
    while (k < tok.len) {
        if (k > 0) try out.append(a, ' ');
        if (!std.ascii.isDigit(tok[k])) {
            try out.appendSlice(a, switch (tok[k]) {
                '.' => "nokta",
                ',' => "virgül",
                ':' => "iki nokta",
                '-' => "tire",
                else => "eğik çizgi",
            });
            k += 1;
            continue;
        }
        var e = k;
        while (e < tok.len and std.ascii.isDigit(tok[e])) e += 1;
        const g = tok[k..e];
        if (digitwise or (g.len > 1 and g[0] == '0') or g.len > 15)
            try digitsAloud(a, out, g)
        else
            try cardinal(a, out, std.fmt.parseInt(u64, g, 10) catch unreachable);
        k = e;
    }
}

fn spelled(a: std.mem.Allocator, out: *Out, s: []const u8, tok: []const u8, j: usize) !usize {
    try spell(a, out, tok, false);
    return glue(a, out, s, j);
}

/// After a spoken number an apostrophe suffix is glued on (3'te → üçte).
fn glue(a: std.mem.Allocator, out: *Out, s: []const u8, j: usize) !usize {
    const sx = apostropheSuffix(s, j) orelse return j;
    try out.appendSlice(a, s[sx.start..sx.end]);
    return sx.end;
}

/// Runs `clean`, then reads numbers aloud in Turkish words. Only fails with OutOfMemory.
pub fn spoken(a: std.mem.Allocator, text: []const u8) ![]u8 {
    const s = try clean(a, text);
    defer a.free(s);
    var out: Out = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, s.len + s.len / 2);
    var i: usize = 0;
    var vf: usize = 0;
    while (i < s.len) {
        if (std.ascii.isDigit(s[i])) {
            i = try number(a, &out, s, i, vf);
            vf = i;
        } else {
            try out.append(a, s[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(a);
}

// ---------------------------------------------------------------- alphabet

/// Latin-1 U+00C0..U+00FF after lowercasing and NFKD: the base letter, 'T' = a Turkish
/// letter kept whole, '0' = no decomposition (the lowercased letter itself).
const latin1_fold = "aaaaaa0Teeeeiiii0nooooT00uuuTy00" ++ "aaaaaa0Teeeeiiii0nooooT00uuuTy0y";
/// Latin Extended-A U+0100..U+017F: base letter, 'T' Turkish, '0' none, '#' a two-letter NFKD.
const ext_a_fold = "aaaaaa" ++ "cccccccc" ++ "dd" ++ "00" ++ "eeeeeeeeee" ++ "ggTTgggg" ++ "hh" ++ "00" ++
    "iiiiiiii" ++ "iT" ++ "##" ++ "jj" ++ "kk" ++ "0" ++ "llllll" ++ "##" ++ "00" ++ "nnnnnn" ++ "#" ++ "00" ++
    "oooooo" ++ "00" ++ "rrrrrr" ++ "ssssTTss" ++ "tttt" ++ "00" ++ "uuuuuuuuuuuu" ++ "ww" ++ "yyy" ++ "zzzzzz" ++ "s";

comptime {
    std.debug.assert(latin1_fold.len == 0x40);
    std.debug.assert(ext_a_fold.len == 0x80);
}

/// Python's lower() over Latin Extended-A.
fn extALower(cp: u21) u21 {
    if ((cp >= 0x100 and cp <= 0x137) or (cp >= 0x14A and cp <= 0x177)) return cp | 1;
    if ((cp >= 0x139 and cp <= 0x148) or (cp >= 0x179 and cp <= 0x17E)) return if (cp & 1 == 1) cp + 1 else cp;
    if (cp == 0x178) return 0xFF;
    return cp;
}

/// One input code point as frontend.py's alphabet sees it: typography, Turkish lowercasing,
/// NFKD with combining marks dropped. Writes the result into `buf`; empty = becomes a space.
fn fold(cp: u21, buf: *[3]u21) []const u21 {
    const one = struct {
        fn f(b: *[3]u21, c: u21) []const u21 {
            b[0] = c;
            return b[0..1];
        }
    }.f;
    switch (cp) {
        0x2019, 0x2018, 0x2BC, 0xB4, '`' => return one(buf, '\''),
        0x201C, 0x201D, 0x201E, 0xAB, 0xBB => return one(buf, '"'),
        0x2013, 0x2014, 0x2212 => return one(buf, '-'),
        0x2026 => {
            buf.* = .{ '.', '.', '.' };
            return buf[0..3];
        },
        'I' => return one(buf, 0x131),
        'A'...'H', 'J'...'Z' => return one(buf, cp + 32),
        0xA0, 0xA8, 0xAF, 0xB8, 0x2000...0x200A, 0x202F, 0x205F, 0x3000 => return one(buf, ' '),
        0xAA => return one(buf, 'a'),
        0xBA => return one(buf, 'o'),
        0xB2 => return one(buf, '2'),
        0xB3 => return one(buf, '3'),
        0xB9 => return one(buf, '1'),
        0x300...0x36F => return buf[0..0],
        0xC0...0xFF => {
            const lower: u21 = if (cp <= 0xDE and cp != 0xD7) cp | 0x20 else cp;
            return switch (latin1_fold[cp - 0xC0]) {
                'T', '0' => one(buf, lower),
                else => |c| one(buf, c),
            };
        },
        0x100...0x17F => {
            return switch (ext_a_fold[cp - 0x100]) {
                'T', '0' => one(buf, extALower(cp)),
                '#' => switch (cp) {
                    0x132, 0x133 => blk: {
                        buf[0] = 'i';
                        buf[1] = 'j';
                        break :blk buf[0..2];
                    },
                    0x13F, 0x140 => blk: {
                        buf[0] = 'l';
                        buf[1] = 0xB7;
                        break :blk buf[0..2];
                    },
                    else => blk: { // U+0149
                        buf[0] = 0x2BC;
                        buf[1] = 'n';
                        break :blk buf[0..2];
                    },
                },
                else => |c| one(buf, c),
            };
        },
        0xFB00...0xFB06 => {
            const lig = [_][]const u8{ "ff", "fi", "fl", "ffi", "ffl", "st", "st" };
            const l = lig[cp - 0xFB00];
            for (l, 0..) |c, k| buf[k] = c;
            return buf[0..l.len];
        },
        0xFF01...0xFF5E => {
            const c = cp - 0xFEE0;
            return one(buf, if (c >= 'A' and c <= 'Z') c + 32 else c);
        },
        else => return one(buf, cp),
    }
}

fn inVocab(cp: u21, vocab: []const []const u8) bool {
    var b: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &b) catch return false;
    for (vocab) |v| if (std.mem.eql(u8, v, b[0..n])) return true;
    return false;
}

/// frontend.py's `alphabet`: every character becomes its folded form when all of it is in
/// `vocab`, else a space; whitespace runs collapse to one space and the ends are trimmed.
pub fn alphabet(a: std.mem.Allocator, text: []const u8, vocab: []const []const u8) ![]u8 {
    var out: Out = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, text.len);
    var i: usize = 0;
    while (i < text.len) {
        const d = decode(text, i) orelse Cp{ .cp = 0xFFFD, .len = 1 };
        i += d.len;
        var buf: [3]u21 = undefined;
        const f = fold(d.cp, &buf);
        var keep = f.len > 0;
        for (f) |c| keep = keep and inVocab(c, vocab);
        for (f) |c| {
            const space = !keep or c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0B or c == 0x0C;
            if (space) {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(a, ' ');
                if (!keep) break;
            } else try appendCp(a, &out, c);
        }
        if (f.len == 0 and out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(a, ' ');
    }
    if (out.items.len > 0 and out.items[out.items.len - 1] == ' ') out.shrinkRetainingCapacity(out.items.len - 1);
    return out.toOwnedSlice(a);
}

// ---------------------------------------------------------------- tests

const t = std.testing;

fn expectSpoken(input: []const u8, want: []const u8) !void {
    const got = try spoken(t.allocator, input);
    defer t.allocator.free(got);
    try t.expectEqualStrings(want, got);
}

const test_vocab = [_][]const u8{ "<pad>", "<unk>", " ", "!", "\"", "%", "&", "'", "(", ")", ",", "-", ".", "/", ":", ";", "?", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "ç", "ö", "ü", "ğ", "ı", "ş" };

fn expectAlphabet(input: []const u8, want: []const u8) !void {
    const got = try alphabet(t.allocator, input, &test_vocab);
    defer t.allocator.free(got);
    try t.expectEqualStrings(want, got);
}

test "ema normalize: cardinals read with Turkish grammar" {
    try expectSpoken("0", "sıfır");
    try expectSpoken("10", "on");
    try expectSpoken("11", "on bir");
    try expectSpoken("100", "yüz");
    try expectSpoken("101", "yüz bir");
    try expectSpoken("1000", "bin");
    try expectSpoken("1001", "bin bir");
    try expectSpoken("2026", "iki bin yirmi altı");
    try expectSpoken("1.000", "bin");
    try expectSpoken("1.000.000", "bir milyon");
    try expectSpoken("1.000.000.000", "bir milyar");
    try expectSpoken("1.250.000", "bir milyon iki yüz elli bin");
    try expectSpoken("999999999999", "dokuz yüz doksan dokuz milyar dokuz yüz doksan dokuz milyon dokuz yüz doksan dokuz bin dokuz yüz doksan dokuz");
    try expectSpoken("12 Ekim 2026", "on iki Ekim iki bin yirmi altı");
    try expectSpoken("2-3", "iki tire üç");
}

test "ema normalize: decimals, negatives, percentages" {
    try expectSpoken("3,5", "üç virgül beş");
    try expectSpoken("0,05", "sıfır virgül sıfır beş");
    try expectSpoken("-7", "eksi yedi");
    try expectSpoken("sıcaklık -3,25 derece", "sıcaklık eksi üç virgül iki beş derece");
    try expectSpoken("%25", "yüzde yirmi beş");
    try expectSpoken("25%", "yüzde yirmi beş");
    try expectSpoken("%3,5 arttı", "yüzde üç virgül beş arttı");
    try expectSpoken("%25'lik", "yüzde yirmi beşlik");
    try expectSpoken("3'te", "üçte");
}

test "ema normalize: clock times" {
    try expectSpoken("14:30", "on dört otuz");
    try expectSpoken("23:59", "yirmi üç elli dokuz");
    try expectSpoken("14:00", "on dört");
    try expectSpoken("00:00", "sıfır");
    try expectSpoken("09:05", "dokuz beş");
    try expectSpoken("saat 10.32", "saat on otuz iki");
    try expectSpoken("Saat 9.05'te", "Saat dokuz beşte");
    // out of range: both halves read, as normalizer-tr does; not clock-shaped: the colon is spoken
    try expectSpoken("24:00", "yirmi dört sıfır");
    try expectSpoken("12:60", "on iki altmış");
    try expectSpoken("2:1", "iki iki nokta bir");
    try expectSpoken("12:30:45", "on iki iki nokta otuz iki nokta kırk beş");
    try expectSpoken("3.14", "üç nokta on dört");
}

test "ema normalize: ordinals before a word" {
    try expectSpoken("3. kat", "üçüncü kat");
    try expectSpoken("1. sınıf", "birinci sınıf");
    try expectSpoken("4. yüzyıl", "dördüncü yüzyıl");
    try expectSpoken("6. gün", "altıncı gün");
    try expectSpoken("40. yıl", "kırkıncı yıl");
    try expectSpoken("100. yıl", "yüzüncü yıl");
    try expectSpoken("2. ve 3. sınıf", "ikinci ve üçüncü sınıf");
    try expectSpoken("1.000.000. ziyaretçi", "bir milyonuncu ziyaretçi");
    // a capital after the period may end a sentence: cardinal, period kept
    try expectSpoken("Sonuç 3. Sonra", "Sonuç üç. Sonra");
    try expectSpoken("bitti 5.", "bitti beş.");
}

test "ema normalize: lira amounts" {
    try expectSpoken("1.249,90 TL", "bin iki yüz kırk dokuz lira doksan kuruş");
    try expectSpoken("50 TL", "elli lira");
    try expectSpoken("1 TL", "bir lira");
    try expectSpoken("10,5 TL", "on lira elli kuruş");
    try expectSpoken("1.000,00 TL", "bin lira");
    try expectSpoken("0,05 TL", "beş kuruş");
    try expectSpoken("-5 TL", "eksi beş lira");
    try expectSpoken("₺50", "elli lira");
    try expectSpoken("₺ 1.250", "bin iki yüz elli lira");
    try expectSpoken("99,99 ₺", "doksan dokuz lira doksan dokuz kuruş");
    try expectSpoken("25 TL'ye", "yirmi beş liraya");
    try expectSpoken("25 TL'den", "yirmi beş liradan");
    try expectSpoken("10.000 TL ödendi", "on bin lira ödendi");
    // three fraction digits is no kuruş: the decimal is read, then lira
    try expectSpoken("1,999 TL", "bir virgül dokuz dokuz dokuz lira");
    try expectSpoken("5 TLX", "beş TLX");
}

test "ema normalize: dates" {
    try expectSpoken("12.10.2026", "on iki Ekim iki bin yirmi altı");
    try expectSpoken("1.2.2026", "bir Şubat iki bin yirmi altı");
    try expectSpoken("01.02.2026'da", "bir Şubat iki bin yirmi altıda");
    try expectSpoken("31.12.1999", "otuz bir Aralık bin dokuz yüz doksan dokuz");
    try expectSpoken("12/10/2026", "on iki Ekim iki bin yirmi altı");
    try expectSpoken("2026-10-12", "on iki Ekim iki bin yirmi altı");
    // not a day, a month or a four-digit year: read with its separators
    try expectSpoken("32.10.2026", "otuz iki nokta on nokta iki bin yirmi altı");
    try expectSpoken("12.13.2026", "on iki nokta on üç nokta iki bin yirmi altı");
    try expectSpoken("12.10.26", "on iki nokta on nokta yirmi altı");
}

test "ema normalize: unrecognised numbers are read with their separators" {
    try expectSpoken("", "");
    try expectSpoken("?!.,;:", "?!.,;:");
    try expectSpoken("İSTANBUL", "İSTANBUL");
    try expectSpoken("sürüm 1.2.3", "sürüm bir nokta iki nokta üç");
    try expectSpoken("10.32", "on nokta otuz iki");
    try expectSpoken("1.0000", "bir nokta sıfır sıfır sıfır sıfır");
    try expectSpoken("05.06", "sıfır beş nokta sıfır altı");
    try expectSpoken("15.00", "on beş nokta sıfır sıfır");
    try expectSpoken("1,2,3", "bir virgül iki virgül üç");
    try expectSpoken("10-20-30", "on tire yirmi tire otuz");
    try expectSpoken("3/4 oranında", "üç eğik çizgi dört oranında");
    try expectSpoken("2026/10/12", "iki bin yirmi altı eğik çizgi on eğik çizgi on iki");
    // digits glued to letters are read digit by digit, the letters kept as written
    try expectSpoken("COVID19 H2O A4", "COVID bir dokuz H iki O A dört");
    try expectSpoken("v1.2.3 x86 10kg", "v bir nokta iki nokta üç x sekiz altı bir sıfır kg");
    try expectSpoken("F16 uçağı", "F bir altı uçağı");
    // a phone-like run (leading zero, or past trilyon) is read digit by digit
    try expectSpoken("05321234567", "sıfır beş üç iki bir iki üç dört beş altı yedi");
    try expectSpoken("1234567890123456", "bir iki üç dört beş altı yedi sekiz dokuz sıfır bir iki üç dört beş altı");
}

test "ema normalize: unsafe control and bidi characters become spaces" {
    try expectSpoken("a\x00b\x1fc\x7fd", "a b c d");
    try expectSpoken("a\u{200e}b\u{202e}c\u{2066}d\u{061c}e\u{0085}f", "a b c d e f");
    try expectSpoken("a\tb\nc", "a\tb\nc");
    // invalid UTF-8 is dropped, as the reference's encode("ignore") does
    try expectSpoken("a\xffb", "ab");
}

test "ema normalize: spoken and alphabet never fail on odd bytes" {
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const pool = "0123456789.,:/%-₺TL' aİ\xff";
    var buf: [64]u8 = undefined;
    for (0..2000) |_| {
        const n = r.uintLessThan(usize, buf.len);
        for (buf[0..n]) |*b| b.* = pool[r.uintLessThan(usize, pool.len)];
        const got = try spoken(t.allocator, buf[0..n]);
        defer t.allocator.free(got);
        // a digit left in place would go silent in the alphabet step
        try t.expect(std.mem.indexOfAny(u8, got, "0123456789") == null);
        const ab = try alphabet(t.allocator, buf[0..n], &test_vocab);
        t.allocator.free(ab);
    }
}

test "ema alphabet: Turkish lowercasing" {
    try expectAlphabet("İSTANBUL", "istanbul");
    try expectAlphabet("Işık", "ışık");
    try expectAlphabet("ÇĞÖŞÜ çğöşü", "çğöşü çğöşü");
    try expectAlphabet("KIRMIZI", "kırmızı");
}

test "ema alphabet: foreign accents fold, the rest becomes space" {
    try expectAlphabet("café", "cafe");
    try expectAlphabet("Ñandú Œuvre Łódź", "nandu uvre odz");
    try expectAlphabet("naïve ÅNGSTRÖM", "naive angström");
    try expectAlphabet("ĳ ſ ª", "ij s a");
    try expectAlphabet("ﬁne Ｈｉ", "fine hi");
    try expectAlphabet("中文 abc", "abc");
    try expectAlphabet("x2y", "x y");
}

test "ema alphabet: typography, vocab filter, whitespace" {
    try expectAlphabet("“Merhaba” — dedi… ‘tamam’", "\"merhaba\" - dedi... 'tamam'");
    try expectAlphabet("  a\t\n b  ", "a b");
    try expectAlphabet("", "");
    try expectAlphabet("@#$*", "");
    try expectAlphabet("a<pad>b", "a pad b");
    try expectAlphabet("a\u{00a0}b", "a b");
    // a decomposed ö keeps its base and drops the bare mark, as the reference does
    try expectAlphabet("o\u{0308}n", "o n");
}

test "ema frontend: spoken then alphabet" {
    const s = try spoken(t.allocator, "Saat 14:30'da 3. kata %25 indirimle 1.249,90 TL ödedİM.");
    defer t.allocator.free(s);
    const got = try alphabet(t.allocator, s, &test_vocab);
    defer t.allocator.free(got);
    try t.expectEqualStrings("saat on dört otuzda üçüncü kata yüzde yirmi beş indirimle bin iki yüz kırk dokuz lira doksan kuruş ödedim.", got);
}
