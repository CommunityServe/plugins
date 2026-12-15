//! EMA Lightning (Canberk Aslan, Apache-2.0): Turkish letters in, 64-dim latents at 25 Hz out in four distilled
//! steps, 48 kHz audio out of a HiFi-GAN decoder. A port of the reference package's `model.py`, `decoder.py`,
//! `engine.py` and `chunker.py` for one unpadded piece at a time: every mask the reference carries is all ones here.

const std = @import("std");

/// The reference's per-word and per-piece frame caps (`engine.py`).
pub const MAX_WORD_FRAMES = 250;
pub const MAX_FRAMES = 3000;

// ── config ──

pub const DecoderConfig = struct {
    latent_dim: u32 = 64,
    ch: u32 = 256,
    rates: []const u32 = &.{ 8, 6, 5, 2, 2, 2 },
    kernels: []const u32 = &.{ 16, 12, 10, 4, 4, 4 },
    rb_kernels: []const u32 = &.{ 3, 5, 9 },
    rb_dilations: []const []const u32 = &.{ &.{ 1, 3, 5 }, &.{ 1, 3, 5 }, &.{ 1, 3, 5 } },
    sample_rate: u32 = 48000,

    pub fn hop(c: DecoderConfig) u32 {
        var h: u32 = 1;
        for (c.rates) |r| h *= r;
        return h;
    }
};

/// The converter's config.json; defaults are the reference's `cfg.get` fallbacks.
pub const Config = struct {
    d: u32,
    n_layers: u32,
    n_heads: u32,
    latent_dim: u32 = 64,
    text_conv: u32 = 4,
    text_attn: u32 = 2,
    align_heads: u32 = 4,
    pos_scale: f32 = 24.0,
    lookback: i32 = 1,
    lookahead: i32 = 1,
    dur_hidden: u32 = 256,
    letter_pos: bool = false,
    shared_ada: bool = true,
    ff_mult: u32 = 4,
    times: []const f32,
    vocab: []const []const u8,
    decoder: DecoderConfig = .{},

    pub fn ffHidden(c: Config) u32 {
        return c.d * c.ff_mult * 2 / 3;
    }
};

/// Parses and bounds-checks an untrusted config; strings and slices live in `arena`.
pub fn parseConfig(arena: std.mem.Allocator, json: []const u8) !Config {
    const c = std.json.parseFromSliceLeaky(Config, arena, json, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return error.EmaConfig;
    if (c.text_attn != 0) return error.EmaTextAttention;
    if (!c.shared_ada) return error.EmaUnsharedAda;
    const dc = c.decoder;
    const ok = within(c.d, 2, 4096) and within(c.n_layers, 1, 64) and within(c.n_heads, 1, 64) and c.d % c.n_heads == 0 and
        (c.d / c.n_heads) % 2 == 0 and within(c.align_heads, 1, 64) and c.d % c.align_heads == 0 and
        (c.d / c.align_heads) % 2 == 0 and within(c.latent_dim, 1, 1024) and c.text_conv <= 64 and
        within(c.dur_hidden, 1, 8192) and within(c.ff_mult, 1, 16) and c.ffHidden() >= 1 and
        c.lookback >= 0 and c.lookahead >= 0 and std.math.isFinite(c.pos_scale) and
        within(c.times.len, 1, 64) and within(c.vocab.len, 2, 1024) and
        dc.latent_dim == c.latent_dim and within(dc.ch, 1, 4096) and within(dc.rates.len, 1, 12) and
        dc.kernels.len == dc.rates.len and (dc.ch >> @intCast(dc.rates.len)) >= 1 and within(dc.sample_rate, 8000, 192000) and
        within(dc.rb_kernels.len, 1, 8) and dc.rb_dilations.len == dc.rb_kernels.len;
    if (!ok) return error.EmaConfig;
    for (c.times) |t| if (!(t >= 0 and t < 1)) return error.EmaConfig;
    for (dc.rates, dc.kernels) |r, k| if (!within(r, 1, 64) or k < r or k > 128) return error.EmaConfig;
    if (dc.hop() > 1 << 16) return error.EmaConfig;
    for (dc.rb_kernels, dc.rb_dilations) |k, ds| {
        if (k % 2 == 0 or k > 63 or !within(ds.len, 1, 8)) return error.EmaConfig;
        for (ds) |d| if (!within(d, 1, 64)) return error.EmaConfig;
    }
    for (c.vocab[2..]) |sym| {
        const n = std.unicode.utf8ByteSequenceLength(if (sym.len > 0) sym[0] else 0) catch return error.EmaConfig;
        if (n != sym.len) return error.EmaConfig;
        _ = std.unicode.utf8Decode(sym) catch return error.EmaConfig;
    }
    return c;
}

fn within(x: anytype, lo: @TypeOf(x), hi: @TypeOf(x)) bool {
    return x >= lo and x <= hi;
}

// ── letters (`Engine.piece`) ──

/// Symbol to id; anything else reads as `<unk>` (1), as `stoi.get(ch, 1)` does.
pub const Vocab = struct {
    map: std.AutoHashMapUnmanaged(u21, i32) = .empty,

    /// Entries 0 and 1 are `<pad>` and `<unk>`; every other entry is one character (`parseConfig` checks).
    pub fn init(a: std.mem.Allocator, symbols: []const []const u8) !Vocab {
        var v: Vocab = .{};
        errdefer v.deinit(a);
        for (symbols[2..], 2..) |sym, i| try v.map.put(a, std.unicode.utf8Decode(sym) catch return error.EmaConfig, @intCast(i));
        return v;
    }

    pub fn deinit(v: *Vocab, a: std.mem.Allocator) void {
        v.map.deinit(a);
    }

    pub fn id(v: *const Vocab, c: u21) i32 {
        return v.map.get(c) orelse 1;
    }
};

pub const Letters = struct {
    ids: []i32,
    /// The word of each letter; a word owns the spaces after it.
    cw: []i32,
    /// The first letter of that word.
    wstart: []i32,
    words: usize,

    pub fn deinit(l: Letters, a: std.mem.Allocator) void {
        a.free(l.ids);
        a.free(l.cw);
        a.free(l.wstart);
    }
};

pub fn letters(a: std.mem.Allocator, text: []const u8, vocab: *const Vocab) !Letters {
    const cps = try codepoints(a, text);
    defer a.free(cps);
    const n = cps.len;
    const ids = try a.alloc(i32, n);
    errdefer a.free(ids);
    const cw = try a.alloc(i32, n);
    errdefer a.free(cw);
    const wstart = try a.alloc(i32, n);
    var w: i32 = 0;
    var start: i32 = 0;
    var started = false;
    for (cps, 0..) |c, i| {
        ids[i] = vocab.id(c);
        // A word starts at a non-space after a space; word 0 always starts at letter 0, as `bounds` does.
        const opens = c != ' ' and (i == 0 or cps[i - 1] == ' ');
        if (opens and started) {
            w += 1;
            start = @intCast(i);
        }
        started = started or opens;
        cw[i] = w;
        wstart[i] = start;
    }
    return .{ .ids = ids, .cw = cw, .wstart = wstart, .words = @intCast(w + 1) };
}

// ── timeline (host) ──

/// `torch.round`: half to even.
pub fn roundHalfToEven(x: f32) f32 {
    const r = @round(x);
    return if (@abs(x - @trunc(x)) == 0.5 and @mod(r, 2) != 0) r - std.math.sign(x) else r;
}

/// Frames per word: the letters' durations summed per word in f32, rounded half to even, clamped to [1, 250].
pub fn wordCounts(a: std.mem.Allocator, dur: []const f32, cw: []const i32, words: usize) ![]u32 {
    const sums = try a.alloc(f32, words);
    defer a.free(sums);
    @memset(sums, 0);
    for (dur, cw) |d, w| sums[@intCast(w)] += d;
    const n = try a.alloc(u32, words);
    for (n, sums) |*o, x| o.* = @intFromFloat(std.math.clamp(roundHalfToEven(x), 1, MAX_WORD_FRAMES));
    return n;
}

pub const Timeline = struct {
    /// The word of each frame.
    fw: []i32,
    /// Each frame's position inside its word, in [0, 1).
    fp: []f32,
};

/// `engine.plan`'s frame timeline, cut at `MAX_FRAMES`.
pub fn timeline(a: std.mem.Allocator, counts: []const u32) !Timeline {
    var total: usize = 0;
    for (counts) |n| total += n;
    const frames = @min(total, MAX_FRAMES);
    const fw = try a.alloc(i32, frames);
    errdefer a.free(fw);
    const fp = try a.alloc(f32, frames);
    var t: usize = 0;
    for (counts, 0..) |n, w| for (0..n) |j| {
        if (t == frames) break;
        fw[t] = @intCast(w);
        fp[t] = @floatCast(@as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n)));
        t += 1;
    };
    return .{ .fw = fw, .fp = fp };
}

/// What the aligner reads besides the text features, built on the host from the durations and the timeline.
pub const AlignInputs = struct {
    /// Letter and frame positions on one axis, already scaled by `pos_scale`.
    cg: []f32,
    fg: []f32,
    /// [T, L]: squared distance (unscaled positions) and the lookback/lookahead window.
    dist2: []f32,
    allow: []bool,
    allowf: []f32,
};

/// `sound_stage`'s `cp` (each letter's place inside its word) and the aligner's `cg`/`fg`, `dist2` and `allow`.
pub fn alignInputs(a: std.mem.Allocator, cfg: Config, dur: []const f32, lt: Letters, tl: Timeline) !AlignInputs {
    const L = dur.len;
    const T = tl.fw.len;
    const c = try a.alloc(f32, L);
    defer a.free(c);
    const done = try a.alloc(f32, L);
    defer a.free(done);
    const total = try a.alloc(f32, L);
    defer a.free(total);
    @memset(total, 0);
    // torch's CPU cumsum accumulates f32 in f64; scatter_add accumulates in f32.
    var acc: f64 = 0;
    for (dur, c, done, lt.cw) |d, *ci, *di, w| {
        ci.* = @max(d, 1e-4);
        acc += ci.*;
        di.* = @floatCast(acc);
        total[@intCast(w)] += ci.*;
    }
    const cg = try a.alloc(f32, L);
    const fg = try a.alloc(f32, T);
    // `wlen` has a slot per letter (`n_words = L`), most of them empty and clamped to 1, as the reference's does.
    const wlen = try a.alloc(f32, L);
    defer a.free(wlen);
    @memset(wlen, 0);
    for (lt.cw) |w| wlen[@intCast(w)] += 1;
    const woff = try a.alloc(f32, L);
    defer a.free(woff);
    var off: f32 = 0;
    for (wlen, woff) |*n, *o| {
        n.* = @max(n.*, 1);
        off += n.*;
        o.* = off - n.*;
    }
    for (0..L) |i| {
        const w: usize = @intCast(lt.cw[i]);
        const before = done[@intCast(lt.wstart[i])] - c[@intCast(lt.wstart[i])];
        const cp = std.math.clamp((done[i] - before - 0.5 * c[i]) / @max(total[w], 1e-8), 0.0, 1.0);
        cg[i] = if (cfg.letter_pos) woff[w] + cp * wlen[w] else @as(f32, @floatFromInt(w)) + cp;
    }
    for (tl.fw, tl.fp, fg) |w, p, *o| {
        const wi: usize = @intCast(w);
        o.* = if (cfg.letter_pos) woff[wi] + p * wlen[wi] else @as(f32, @floatFromInt(w)) + p;
    }
    const dist2 = try a.alloc(f32, T * L);
    const allow = try a.alloc(bool, T * L);
    const allowf = try a.alloc(f32, T * L);
    for (0..T) |t| for (0..L) |l| {
        const d = fg[t] - cg[l];
        dist2[t * L + l] = d * d;
        const rel = lt.cw[l] - tl.fw[t];
        allow[t * L + l] = rel >= -cfg.lookback and rel <= cfg.lookahead;
        allowf[t * L + l] = if (allow[t * L + l]) 1 else 0;
    };
    for (cg) |*x| x.* *= cfg.pos_scale;
    for (fg) |*x| x.* *= cfg.pos_scale;
    return .{ .cg = cg, .fg = fg, .dist2 = dist2, .allow = allow, .allowf = allowf };
}

/// `rope(pos, dim)`: cos and sin tables [n, dim], the angle halves repeated.
pub fn ropeTables(a: std.mem.Allocator, pos: []const f32, dim: usize) ![2][]f32 {
    const half = dim / 2;
    const cos = try a.alloc(f32, pos.len * dim);
    errdefer a.free(cos);
    const sin = try a.alloc(f32, pos.len * dim);
    for (pos, 0..) |p, n| for (0..half) |i| {
        const inv = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(half)));
        const ang = p * inv;
        cos[n * dim + i] = @cos(ang);
        cos[n * dim + half + i] = @cos(ang);
        sin[n * dim + i] = @sin(ang);
        sin[n * dim + half + i] = @sin(ang);
    };
    return .{ cos, sin };
}

/// The reference's per-piece seed (`api._pieces`).
pub fn pieceSeed(seed: u64, i: usize) u64 {
    return @intCast((@as(u128, seed) * 1_000_003 + i) % (@as(u128, 1) << 63));
}

// ── chunker (`chunker.py`) ──

pub const SENTENCE_PAUSE: f32 = 0.25;
pub const CLAUSE_PAUSE: f32 = 0.12;

/// One pass of the model: its text (UTF-8, in the model's alphabet) and the seconds of silence after it.
pub const Piece = struct { text: []u8, pause: f32 };

pub fn freePieces(a: std.mem.Allocator, pieces: []Piece) void {
    for (pieces) |p| a.free(p.text);
    a.free(pieces);
}

/// `chunk(text, speed)`: text that fits in about ten seconds stays one piece; longer text is cut at the last
/// sentence end, else clause mark, else space inside each window, else exactly at the limit. Every piece ends on a
/// sentence end; the last one has no pause.
pub fn chunk(a: std.mem.Allocator, text: []const u8, speed: f64) ![]Piece {
    const cps = try codepoints(a, text);
    defer a.free(cps);
    const limit: usize = @intFromFloat(@min(250.0, 18.0 * 10.0 * speed));
    var out: std.ArrayList(Piece) = .empty;
    errdefer {
        for (out.items) |p| a.free(p.text);
        out.deinit(a);
    }
    var rest = strip(cps);
    while (rest.len > 0) {
        var cut = rest.len;
        var pause: f32 = 0;
        if (rest.len > limit) {
            cut = limit;
            for ([_]Cut{ .sentence, .clause, .word }) |kind| if (lastCut(rest, limit, kind)) |e| {
                cut = e;
                pause = if (kind == .sentence) SENTENCE_PAUSE else CLAUSE_PAUSE;
                break;
            };
        }
        const piece = strip(rest[0..cut]);
        rest = strip(rest[cut..]);
        if (!hasLetter(piece)) continue;
        try out.append(a, .{ .text = try finish(a, piece), .pause = pause });
    }
    if (out.items.len > 0) out.items[out.items.len - 1].pause = 0;
    return out.toOwnedSlice(a);
}

const Cut = enum { sentence, clause, word };

/// The end of the last match of the cut's pattern in `rest[0..limit+1]`: `[.!?]+["')]*(?= )`, `[,;:](?= )`,
/// `\S(?= )`. Every match ends right before a space, so the ends are the spaces whose left side fits the pattern.
fn lastCut(rest: []const u21, limit: usize, kind: Cut) ?usize {
    var e = @min(limit, rest.len - 1);
    while (e > 0) : (e -= 1) {
        if (rest[e] != ' ') continue;
        const ok = switch (kind) {
            .sentence => blk: {
                var j = e;
                while (j > 0 and isAny(rest[j - 1], "\"')")) j -= 1;
                break :blk j > 0 and isAny(rest[j - 1], ".!?");
            },
            .clause => isAny(rest[e - 1], ",;:"),
            .word => !isSpace(rest[e - 1]),
        };
        if (ok) return e;
    }
    return null;
}

/// `finish`: a piece already ending on a sentence end (before closing quotes) stays; else its trailing `,;:- ` go
/// and a period ends it.
fn finish(a: std.mem.Allocator, piece: []const u21) ![]u8 {
    var j = piece.len;
    while (j > 0 and isAny(piece[j - 1], "\"')")) j -= 1;
    const ends = j > 0 and isAny(piece[j - 1], ".!?");
    var n = piece.len;
    if (!ends) while (n > 0 and isAny(piece[n - 1], ",;:- ")) {
        n -= 1;
    };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    for (piece[0..n]) |c| {
        var buf: [4]u8 = undefined;
        try out.appendSlice(a, buf[0..(std.unicode.utf8Encode(c, &buf) catch unreachable)]);
    }
    if (!ends) try out.append(a, '.');
    return out.toOwnedSlice(a);
}

fn isAny(c: u21, comptime set: []const u8) bool {
    return c < 0x80 and std.mem.indexOfScalar(u8, set, @intCast(c)) != null;
}

/// Python's `str.isspace`, as far as the model's alphabet can carry it.
fn isSpace(c: u21) bool {
    return switch (c) {
        ' ', '\t', '\n', 0x0b, 0x0c, '\r', 0x1c...0x1f, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

fn strip(s: []const u21) []const u21 {
    var lo: usize = 0;
    var hi = s.len;
    while (lo < hi and isSpace(s[lo])) lo += 1;
    while (hi > lo and isSpace(s[hi - 1])) hi -= 1;
    return s[lo..hi];
}

/// `[^\W\d_]` over the model's alphabet: an ASCII letter or a Latin letter past U+00BF.
fn hasLetter(s: []const u21) bool {
    for (s) |c| if (std.ascii.isAlphabetic(if (c < 0x80) @intCast(c) else 0) or (c >= 0xc0 and c != 0xd7 and c != 0xf7 and c < 0x2000)) return true;
    return false;
}

/// UTF-8 to codepoints; an invalid byte is dropped (the frontend already decoded with `errors="ignore"`).
fn codepoints(a: std.mem.Allocator, text: []const u8) ![]u21 {
    var out: std.ArrayList(u21) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch {
            i += 1;
            continue;
        };
        if (i + n > text.len) break;
        const c = std.unicode.utf8Decode(text[i .. i + n]) catch {
            i += 1;
            continue;
        };
        try out.append(a, c);
        i += n;
    }
    return out.toOwnedSlice(a);
}

// ── model ──

const normalize = @import("normalize.zig");
const ops = @import("mlx_serve").mlx_ops;
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const resident = @import("mlx_serve").weights.resident;
const timestep = @import("mlx_serve").blocks.dit.timestep;
const gelu = @import("mlx_serve").blocks.mlp.gelu;
const layerNorm = @import("mlx_serve").blocks.norms.layer_norm_f32.layerNormF32;
const modulate = @import("mlx_serve").blocks.dit.modulate.modulate;

const Graph = ops.Graph;
const Array = ops.Array;
const Weights = resident.Weights;

/// Intermediates for the parity oracles, owned by the caller once filled; nothing here runs on the normal path.
pub const Trace = struct {
    h: ?[]f32 = null,
    dur: ?[]f32 = null,
    counts: ?[]u32 = null,
    cond: ?[]f32 = null,
    latents: ?[]f32 = null,

    pub fn deinit(t: *Trace, a: std.mem.Allocator) void {
        inline for (.{ "h", "dur", "cond", "latents" }) |f| if (@field(t, f)) |x| a.free(x);
        if (t.counts) |x| a.free(x);
    }
};

pub const PieceOpts = struct {
    /// [steps, frames, latent_dim] noise to start from instead of MLX's seeded normal (the oracles feed torch's).
    noise: ?[]const f32 = null,
    trace: ?*Trace = null,
};

pub const Model = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    vocab: Vocab,
    /// The acoustic model and the decoder, conv weights already in MLX's [out, k, in] layout.
    w: Weights,
    dw: Weights,
    s: ops.Stream,

    pub fn load(io: std.Io, a: std.mem.Allocator, dir: []const u8, s: ops.Stream) !*Model {
        const m = try a.create(Model);
        errdefer a.destroy(m);
        m.* = .{ .a = a, .arena = .init(a), .cfg = undefined, .vocab = .{}, .w = undefined, .dw = undefined, .s = s };
        errdefer m.arena.deinit();
        const ar = m.arena.allocator();
        var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
        defer d.close(io);
        m.cfg = try parseConfig(ar, try d.readFileAlloc(io, "config.json", ar, .limited(1 << 20)));
        m.vocab = try Vocab.init(a, m.cfg.vocab);
        errdefer m.vocab.deinit(a);
        m.w = try resident.loadWeightsFile(a, dir, "model.safetensors");
        errdefer m.w.deinit();
        m.dw = try resident.loadWeightsFile(a, dir, "decoder.safetensors");
        errdefer m.dw.deinit();
        try m.prepare();
        log.info("[ema] ready: {d} + {d} tensors, {d} Hz\n", .{ m.w.count(), m.dw.count(), m.cfg.decoder.sample_rate });
        return m;
    }

    pub fn deinit(m: *Model) void {
        m.w.deinit();
        m.dw.deinit();
        m.vocab.deinit(m.a);
        m.arena.deinit();
        m.a.destroy(m);
    }

    /// Checks the shapes the forward relies on, moves convs to MLX's layout, and makes every weight resident.
    fn prepare(m: *Model) !void {
        const c = m.cfg;
        const dc = c.decoder;
        try expectShape(&m.w, "text.emb.weight", &.{ @intCast(c.vocab.len), @intCast(c.d) });
        try expectShape(&m.w, "in_proj.weight", &.{ @intCast(c.d), @intCast(c.latent_dim) });
        try expectShape(&m.w, "ada_shared.1.weight", &.{ @intCast(6 * c.d), @intCast(c.d) });
        try expectShape(&m.w, "blocks.0.ff.w1.weight", &.{ @intCast(c.ffHidden()), @intCast(c.d) });
        try expectShape(&m.w, "chardur.net.0.weight", &.{ @intCast(c.dur_hidden), @intCast(c.d), 3 });
        try expectShape(&m.dw, "pre.weight", &.{ @intCast(dc.ch), @intCast(dc.latent_dim), 7 });
        var buf: [96]u8 = undefined;
        try expectShape(&m.w, try std.fmt.bufPrint(&buf, "blocks.{d}.ada_offset", .{c.n_layers - 1}), &.{ 6, @intCast(c.d) });

        const ls = mlx.weightLoadStream();
        defer _ = mlx.mlx_stream_free(ls);
        const nc = &[_]c_int{ 0, 2, 1 };
        for (0..c.text_conv) |i| try relayout(&m.w, m.a, ls, try std.fmt.bufPrint(&buf, "text.conv.{d}.dw.weight", .{i}), nc);
        try relayout(&m.w, m.a, ls, "chardur.net.0.weight", nc);
        try relayout(&m.w, m.a, ls, "chardur.net.4.weight", nc);
        try relayout(&m.dw, m.a, ls, "pre.weight", nc);
        try relayout(&m.dw, m.a, ls, "post.weight", nc);
        for (dc.rates, dc.kernels, 0..) |_, k, i| {
            const name = try std.fmt.bufPrint(&buf, "ups.{d}.weight", .{i});
            try expectShape(&m.dw, name, &.{ @intCast(dc.ch >> @intCast(i)), @intCast(dc.ch >> @intCast(i + 1)), @intCast(k) });
            try relayout(&m.dw, m.a, ls, name, &.{ 1, 2, 0 });
        }
        for (0..dc.rates.len * dc.rb_kernels.len) |b| for (dc.rb_dilations[b % dc.rb_kernels.len], 0..) |_, j| {
            try relayout(&m.dw, m.a, ls, try std.fmt.bufPrint(&buf, "blocks.{d}.convs1.{d}.weight", .{ b, j }), nc);
            try relayout(&m.dw, m.a, ls, try std.fmt.bufPrint(&buf, "blocks.{d}.convs2.{d}.weight", .{ b, j }), nc);
        };
        inline for (.{ &m.w, &m.dw }) |ws| {
            var all: std.ArrayList(Array) = .empty;
            defer all.deinit(m.a);
            var it = ws.map.valueIterator();
            while (it.next()) |x| try all.append(m.a, x.*);
            try ops.evalMany(all.items);
        }
    }

    fn get(ws: *const Weights, comptime fmt: []const u8, args: anytype) !Array {
        var buf: [96]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.EmaMissingWeight;
        return ws.get(name) orelse {
            log.err("[ema] missing tensor {s}\n", .{name});
            return error.EmaMissingWeight;
        };
    }

    fn p(m: *const Model, comptime fmt: []const u8, args: anytype) !Array {
        return get(&m.w, fmt, args);
    }

    fn q(m: *const Model, comptime fmt: []const u8, args: anytype) !Array {
        return get(&m.dw, fmt, args);
    }

    fn lin(m: *const Model, g: *Graph, x: Array, comptime name: []const u8, args: anytype, bias: bool) !Array {
        return g.linear(x, try m.p(name ++ ".weight", args), if (bias) try m.p(name ++ ".bias", args) else null);
    }

    // ── text stage ──

    /// Letters to text features h [1, L, d] and durations [1, L] in frames (before `speed`).
    fn textStage(m: *const Model, g: *Graph, ids: []const i32) !struct { h: Array, dur: Array } {
        var c = g.scope();
        defer c.deinit();
        const L: c_int = @intCast(ids.len);
        const d: c_int = @intCast(m.cfg.d);
        var x = try c.reshape(try c.take(try m.p("text.emb.weight", .{}), try c.fromSlice(i32, ids, &.{L}), 0), &.{ 1, L, d });
        for (0..m.cfg.text_conv) |i| x = try m.convNext(&c, x, i);
        const h = try layerNorm(&c, x, try m.p("text.norm.weight", .{}), try m.p("text.norm.bias", .{}), 1e-5, .float32);
        return .{ .h = try g.keep(h), .dur = try g.keep(try m.duration(&c, h)) };
    }

    fn convNext(m: *const Model, g: *Graph, x: Array, i: usize) !Array {
        var c = g.scope();
        defer c.deinit();
        const d: c_int = @intCast(m.cfg.d);
        var y = try c.add(try c.conv1d(x, try m.p("text.conv.{d}.dw.weight", .{i}), 1, 3, 1, d), try m.p("text.conv.{d}.dw.bias", .{i}));
        y = try layerNorm(&c, y, try m.p("text.conv.{d}.norm.weight", .{i}), try m.p("text.conv.{d}.norm.bias", .{i}), 1e-5, .float32);
        y = try m.lin(&c, try gelu.geluErf(&c, try m.lin(&c, y, "text.conv.{d}.pw1", .{i}, true)), "text.conv.{d}.pw2", .{i}, true);
        return g.keep(try c.add(x, try c.mul(try m.p("text.conv.{d}.gamma", .{i}), y)));
    }

    /// `Duration`: two conv + SiLU + GroupNorm(1) stages, then expm1 of the clamped log duration.
    fn duration(m: *const Model, g: *Graph, h: Array) !Array {
        var c = g.scope();
        defer c.deinit();
        var x = try c.add(try c.conv1d(h, try m.p("chardur.net.0.weight", .{}), 1, 1, 1, 1), try m.p("chardur.net.0.bias", .{}));
        x = try groupNorm1(&c, try c.silu(x), try m.p("chardur.net.2.weight", .{}), try m.p("chardur.net.2.bias", .{}));
        x = try c.add(try c.conv1d(x, try m.p("chardur.net.4.weight", .{}), 1, 1, 1, 1), try m.p("chardur.net.4.bias", .{}));
        x = try groupNorm1(&c, try c.silu(x), try m.p("chardur.net.6.weight", .{}), try m.p("chardur.net.6.bias", .{}));
        const logd = try c.minimum(try m.lin(&c, x, "chardur.out", .{}, true), try c.scalar(6.0, .float32));
        const dur = try c.maximum(try c.addScalar(try c.exp(logd), -1.0), try c.scalar(1e-3, .float32));
        const sh = ops.shape(dur);
        return g.keep(try c.reshape(dur, &.{ sh[0], sh[1] }));
    }

    // ── sound stage ──

    /// `Aligner`: one learned frame query per frame attending to its word's letters and the next and previous ones.
    fn aligner(m: *const Model, g: *Graph, h: Array, in: AlignInputs) !Array {
        var c = g.scope();
        defer c.deinit();
        const H: c_int = @intCast(m.cfg.align_heads);
        const dh: c_int = @intCast(m.cfg.d / m.cfg.align_heads);
        const L: c_int = @intCast(in.cg.len);
        const T: c_int = @intCast(in.fg.len);
        const ta = c.a;
        const ft = try ropeTables(ta, in.fg, @intCast(dh));
        defer for (ft) |t| ta.free(t);
        const lt = try ropeTables(ta, in.cg, @intCast(dh));
        defer for (lt) |t| ta.free(t);

        const fq = try m.lin(&c, try m.p("aligner.frame_q", .{}), "aligner.q", .{}, false);
        var qh = try c.transpose(try c.reshape(fq, &.{ 1, 1, H, dh }), &.{ 0, 2, 1, 3 });
        qh = try ropeApply(&c, qh, try c.fromSlice(f32, ft[0], &.{ 1, 1, T, dh }), try c.fromSlice(f32, ft[1], &.{ 1, 1, T, dh }));
        var kh = try c.splitHeads(try m.lin(&c, h, "aligner.k", .{}, false), H, dh);
        kh = try ropeApply(&c, kh, try c.fromSlice(f32, lt[0], &.{ 1, 1, L, dh }), try c.fromSlice(f32, lt[1], &.{ 1, 1, L, dh }));
        const vh = try c.splitHeads(try m.lin(&c, h, "aligner.v", .{}, false), H, dh);

        var logits = try c.matmul(qh, try c.transpose(kh, &.{ 0, 1, 3, 2 }));
        logits = try c.mul(try c.div(logits, try c.scalar(@sqrt(@as(f32, @floatFromInt(dh))), .float32)), try c.exp(try m.p("aligner.log_temp", .{})));
        const sig = try c.exp(try m.p("aligner.log_sigma", .{}));
        const sig2 = try c.reshape(try c.mul(sig, sig), &.{ 1, H, 1, 1 });
        const bw = try c.reshape(try m.p("aligner.bias_w", .{}), &.{ 1, H, 1, 1 });
        const dist2 = try c.fromSlice(f32, in.dist2, &.{ 1, 1, T, L });
        logits = try c.sub(logits, try c.div(try c.mul(bw, dist2), try c.mulScalar(sig2, 2.0)));
        const masked = try c.where(try c.fromSlice(bool, in.allow, &.{ 1, 1, T, L }), logits, try c.scalar(-1e4, .float32));
        const attn = try c.mul(try c.softmax(masked, -1, true), try c.fromSlice(f32, in.allowf, &.{ 1, 1, T, L }));
        return g.keep(try m.lin(&c, try c.mergeHeads(try c.matmul(attn, vh)), "aligner.o", .{}, false));
    }

    /// The DiT velocity at time `t` (`Acoustic.backbone`), x and cond [1, T, *], rope tables [1, 1, T, dh].
    fn backbone(m: *const Model, g: *Graph, x: Array, cond: Array, t: f32, cos: Array, sin: Array) !Array {
        var c = g.scope();
        defer c.deinit();
        const d: c_int = @intCast(m.cfg.d);
        var feats: [256]f32 = undefined;
        timestep.sinusoid(f32, &feats, t * 1000.0, .cos_first);
        const te = try m.lin(&c, try c.silu(try m.lin(&c, try c.fromSlice(f32, &feats, &.{ 1, 256 }), "t_embed.mlp.0", .{}, true)), "t_embed.mlp.2", .{}, true);
        const bc = try c.reshape(try m.lin(&c, try c.silu(te), "ada_shared.1", .{}, true), &.{ 6, d });
        var h = try c.add(try m.lin(&c, x, "in_proj", .{}, true), cond);
        for (0..m.cfg.n_layers) |i| h = try m.ditBlock(&c, h, bc, i, cos, sin);
        const so = try m.lin(&c, try c.silu(te), "ada_out.1", .{}, true);
        const shift = try c.sliceAxis(so, 1, 0, d);
        const scale = try c.sliceAxis(so, 1, d, 2 * d);
        const y = try modulate(&c, try layerNorm(&c, h, null, null, 1e-6, .float32), scale, shift, .float32);
        return g.keep(try m.lin(&c, y, "out_proj", .{}, true));
    }

    fn ditBlock(m: *const Model, g: *Graph, x: Array, bc: Array, i: usize, cos: Array, sin: Array) !Array {
        var c = g.scope();
        defer c.deinit();
        const pp = try c.add(bc, try m.p("blocks.{d}.ada_offset", .{i}));
        var r: [6]Array = undefined;
        for (&r, 0..) |*row, j| row.* = try c.sliceAxis(pp, 0, @intCast(j), @intCast(j + 1));
        var h = x;
        const ya = try modulate(&c, try layerNorm(&c, h, null, null, 1e-6, .float32), r[1], r[0], .float32);
        h = try c.add(h, try c.mul(r[2], try m.attention(&c, ya, i, cos, sin)));
        const yf = try modulate(&c, try layerNorm(&c, h, null, null, 1e-6, .float32), r[4], r[3], .float32);
        const ff = try m.lin(&c, try c.mul(try c.silu(try m.lin(&c, yf, "blocks.{d}.ff.w1", .{i}, false)), try m.lin(&c, yf, "blocks.{d}.ff.w3", .{i}, false)), "blocks.{d}.ff.w2", .{i}, false);
        return g.keep(try c.add(h, try c.mul(r[5], ff)));
    }

    fn attention(m: *const Model, g: *Graph, x: Array, i: usize, cos: Array, sin: Array) !Array {
        var c = g.scope();
        defer c.deinit();
        const d: c_int = @intCast(m.cfg.d);
        const H: c_int = @intCast(m.cfg.n_heads);
        const dh = @divExact(d, H);
        const qkv = try m.lin(&c, x, "blocks.{d}.attn.qkv", .{i}, false);
        const qh = try ropeApply(&c, try c.splitHeads(try c.sliceAxis(qkv, 2, 0, d), H, dh), cos, sin);
        const kh = try ropeApply(&c, try c.splitHeads(try c.sliceAxis(qkv, 2, d, 2 * d), H, dh), cos, sin);
        const vh = try c.splitHeads(try c.sliceAxis(qkv, 2, 2 * d, 3 * d), H, dh);
        const o = try c.sdpa(qh, kh, vh, 1.0 / @sqrt(@as(f32, @floatFromInt(dh))), .none);
        return g.keep(try m.lin(&c, try c.mergeHeads(o), "blocks.{d}.attn.proj", .{i}, false));
    }

    /// The distilled sampler: each step jumps to the clean estimate, then re-noises to the next time.
    fn sample(m: *const Model, g: *Graph, cond: Array, noise: Array, T: c_int) !Array {
        const lat: c_int = @intCast(m.cfg.latent_dim);
        const dh: usize = m.cfg.d / m.cfg.n_heads;
        const pos = try m.a.alloc(f32, @intCast(T));
        defer m.a.free(pos);
        for (pos, 0..) |*x, i| x.* = @floatFromInt(i);
        const tabs = try ropeTables(m.a, pos, dh);
        defer for (tabs) |t| m.a.free(t);
        const sh = &[_]c_int{ 1, 1, T, @intCast(dh) };
        const cos = try g.fromSlice(f32, tabs[0], sh);
        const sin = try g.fromSlice(f32, tabs[1], sh);
        const times = m.cfg.times;
        var x = try g.reshape(try g.sliceAxis(noise, 0, 0, 1), &.{ 1, T, lat });
        var x1 = x;
        for (times, 0..) |t, k| {
            x1 = try g.add(x, try g.mulScalar(try m.backbone(g, x, cond, t, cos, sin), 1.0 - t));
            if (k + 1 < times.len) {
                const tn = times[k + 1];
                const nk = try g.reshape(try g.sliceAxis(noise, 0, @intCast(k + 1), @intCast(k + 2)), &.{ 1, T, lat });
                x = try g.add(try g.mulScalar(nk, 1.0 - tn), try g.mulScalar(x1, tn));
                try ops.eval(x);
            }
        }
        return x1;
    }

    // ── decoder ──

    /// Latents [1, T, latent] to audio [1, T * hop, 1] in one unpadded pass.
    fn decode(m: *const Model, g: *Graph, z: Array) !Array {
        const dc = m.cfg.decoder;
        var x = try conv(g, z, try m.q("pre.weight", .{}), try m.q("pre.bias", .{}), 3, 1);
        const nk = dc.rb_kernels.len;
        for (dc.rates, dc.kernels, 0..) |r, k, i| {
            var c = g.scope();
            defer c.deinit();
            const up = try c.convTranspose1d(try leaky(&c, x, 0.1), try m.q("ups.{d}.weight", .{i}), @intCast(r), @intCast((k - r) / 2), 1, 0, 1);
            const y = try c.add(up, try m.q("ups.{d}.bias", .{i}));
            var acc: ?Array = null;
            for (dc.rb_kernels, dc.rb_dilations, 0..) |rk, dils, j| {
                const b = try m.resBlock(&c, y, i * nk + j, rk, dils);
                acc = if (acc) |s| try c.add(s, b) else b;
            }
            x = try g.keep(try c.div(acc.?, try c.scalar(@floatFromInt(nk), .float32)));
            try ops.eval(x);
        }
        // `F.leaky_relu` with no slope: 0.01. An odd `kernel - rate` stage runs long; the tail past frames * hop goes.
        const y = try g.tanh(try conv(g, try leaky(g, x, 0.01), try m.q("post.weight", .{}), try m.q("post.bias", .{}), 3, 1));
        return g.sliceAxis(y, 1, 0, ops.shape(z)[1] * @as(c_int, @intCast(dc.hop())));
    }

    fn resBlock(m: *const Model, g: *Graph, x0: Array, b: usize, k: u32, dils: []const u32) !Array {
        var c = g.scope();
        defer c.deinit();
        var x = x0;
        for (dils, 0..) |d, j| {
            const ci: c_int = @intCast(k);
            const di: c_int = @intCast(d);
            const y = try leaky(&c, try conv(&c, try leaky(&c, x, 0.1), try m.q("blocks.{d}.convs1.{d}.weight", .{ b, j }), try m.q("blocks.{d}.convs1.{d}.bias", .{ b, j }), @divTrunc(ci * di - di, 2), di), 0.1);
            x = try c.add(x, try conv(&c, y, try m.q("blocks.{d}.convs2.{d}.weight", .{ b, j }), try m.q("blocks.{d}.convs2.{d}.bias", .{ b, j }), @divTrunc(ci - 1, 2), 1));
        }
        return g.keep(x);
    }

    // ── one piece ──

    /// One piece of alphabet text to f32 audio at the decoder's rate, `frames * hop` samples (owned by the caller).
    pub fn speakPiece(m: *const Model, text: []const u8, speed: f32, seed: u64, opts: PieceOpts) ![]f32 {
        var arena = std.heap.ArenaAllocator.init(m.a);
        defer arena.deinit();
        const ha = arena.allocator();
        const lt = try letters(ha, text, &m.vocab);
        if (lt.ids.len == 0) return error.EmaEmptyInput;
        var g = Graph.init(m.a, m.s);
        defer g.deinit();

        const ts = try m.textStage(&g, lt.ids);
        const dur = try g.div(ts.dur, try g.scalar(speed, .float32));
        try ops.evalMany(&.{ ts.h, dur });
        const dur_h = try hostF32(ha, dur);
        const counts = try wordCounts(ha, dur_h, lt.cw, lt.words);
        const tl = try timeline(ha, counts);
        const T: c_int = @intCast(tl.fw.len);
        const cond = try m.aligner(&g, ts.h, try alignInputs(ha, m.cfg, dur_h, lt, tl));
        try ops.eval(cond);

        const steps: c_int = @intCast(m.cfg.times.len);
        const lat: c_int = @intCast(m.cfg.latent_dim);
        const shape = [_]c_int{ steps, T, lat };
        const noise = if (opts.noise) |n| blk: {
            if (n.len != @as(usize, @intCast(steps * T * lat))) return error.EmaNoiseShape;
            break :blk try g.fromSlice(f32, n, &shape);
        } else try g.call(mlx.mlx_random_normal, .{ &shape, shape.len, .float32, 0.0, 1.0, try g.call(mlx.mlx_random_key, .{seed}) });
        const latents = try m.sample(&g, cond, noise, T);
        try ops.eval(latents);
        const audio = try m.decode(&g, latents);
        try ops.eval(audio);

        if (opts.trace) |t| {
            t.h = try hostF32(m.a, ts.h);
            t.dur = try m.a.dupe(f32, dur_h);
            t.counts = try m.a.dupe(u32, counts);
            t.cond = try hostF32(m.a, cond);
            t.latents = try hostF32(m.a, latents);
        }
        return hostF32(m.a, audio);
    }

    /// The pieces `text` is spoken in: the frontend (`normalize.zig`), then the chunker.
    pub fn plan(m: *const Model, a: std.mem.Allocator, text: []const u8, speed: f32) ![]Piece {
        const said = try normalize.spoken(a, text);
        defer a.free(said);
        const clean = try normalize.alphabet(a, said, m.cfg.vocab);
        defer a.free(clean);
        return chunk(a, clean, speed);
    }

    /// Samples of silence after a piece (`round(pause * RATE)`).
    pub fn pauseSamples(m: *const Model, pause: f32) usize {
        return @intFromFloat(@round(@as(f64, pause) * @as(f64, @floatFromInt(m.cfg.decoder.sample_rate))));
    }

    /// The whole text to audio, piece after piece with each piece's pause (owned by the caller).
    pub fn synthesize(m: *const Model, text: []const u8, speed: f32, seed: u64) ![]f32 {
        const pieces = try m.plan(m.a, text, speed);
        defer freePieces(m.a, pieces);
        if (pieces.len == 0) return error.EmaEmptyInput;
        var out: std.ArrayList(f32) = .empty;
        errdefer out.deinit(m.a);
        for (pieces, 0..) |pc, i| {
            const audio = try m.speakPiece(pc.text, speed, pieceSeed(seed, i), .{});
            defer m.a.free(audio);
            try out.appendSlice(m.a, audio);
            try out.appendNTimes(m.a, 0, m.pauseSamples(pc.pause));
        }
        return out.toOwnedSlice(m.a);
    }
};

fn expectShape(ws: *const Weights, name: []const u8, want: []const c_int) !void {
    const x = ws.get(name) orelse {
        log.err("[ema] missing tensor {s}\n", .{name});
        return error.EmaMissingWeight;
    };
    if (!std.mem.eql(c_int, ops.shape(x), want)) {
        log.err("[ema] {s} has another shape than the config says\n", .{name});
        return error.EmaWeightShape;
    }
}

/// Replaces a weight with its contiguous transpose on the load stream.
fn relayout(ws: *Weights, a: std.mem.Allocator, s: ops.Stream, name: []const u8, axes: []const c_int) !void {
    const x = ws.get(name) orelse {
        log.err("[ema] missing tensor {s}\n", .{name});
        return error.EmaMissingWeight;
    };
    var g = Graph.init(a, s);
    defer g.deinit();
    const t = try g.contiguous(try g.transpose(x, axes));
    try ops.eval(t);
    ws.replace(name, g.escape(t));
}

/// conv1d (channels last) + bias.
fn conv(g: *Graph, x: Array, w: Array, b: Array, pad: c_int, dil: c_int) !Array {
    var c = g.scope();
    defer c.deinit();
    return g.keep(try c.add(try c.conv1d(x, w, 1, pad, dil, 1), b));
}

fn leaky(g: *Graph, x: Array, slope: f32) !Array {
    var c = g.scope();
    defer c.deinit();
    return g.keep(try c.maximum(x, try c.mulScalar(x, slope)));
}

/// `masked_group_norm` with nothing masked: GroupNorm(1, C) over every position and channel of [1, L, C].
fn groupNorm1(g: *Graph, x: Array, w: Array, b: Array) !Array {
    var c = g.scope();
    defer c.deinit();
    const sh = ops.shape(x);
    const flat = try c.reshape(x, &.{ 1, sh[1] * sh[2] });
    const mean = try c.reshape(try c.mean(flat, -1, true), &.{ 1, 1, 1 });
    const xc = try c.sub(x, mean);
    const v = try c.reshape(try c.mean(try c.reshape(try c.mul(xc, xc), &.{ 1, sh[1] * sh[2] }), -1, true), &.{ 1, 1, 1 });
    const y = try c.div(xc, try c.sqrt(try c.addScalar(v, 1e-5)));
    return g.keep(try c.add(try c.mul(y, w), b));
}

/// `apply_rope`: x·cos + rotate_half(x)·sin over the last axis.
fn ropeApply(g: *Graph, x: Array, cos: Array, sin: Array) !Array {
    var c = g.scope();
    defer c.deinit();
    const sh = ops.shape(x);
    const dh = sh[sh.len - 1];
    const half = @divExact(dh, 2);
    const lo = try c.sliceAxis(x, sh.len - 1, 0, half);
    const hi = try c.sliceAxis(x, sh.len - 1, half, dh);
    const rot = try c.concat(&.{ try c.neg(hi), lo }, @intCast(sh.len - 1));
    return g.keep(try c.add(try c.mul(x, cos), try c.mul(rot, sin)));
}

/// `x` evaluated and copied to the host as f32.
fn hostF32(a: std.mem.Allocator, x: Array) ![]f32 {
    var g = Graph.init(a, mlx.mlx_default_cpu_stream_new());
    defer {
        g.deinit();
        _ = mlx.mlx_stream_free(g.s);
    }
    const y = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(y);
    const n = mlx.mlx_array_size(y);
    const ptr = mlx.mlx_array_data_float32(y) orelse return error.EmaReadFailed;
    return a.dupe(f32, ptr[0..n]);
}

// ── tests ──

const testing = std.testing;

/// The converter's layout at a tiny size (the conformance pack's).
pub const tiny_config =
    \\{"model_type":"ema_lightning","d":16,"n_layers":1,"n_heads":2,"latent_dim":4,"text_conv":1,"text_attn":0,
    \\ "align_heads":2,"pos_scale":4.0,"lookback":1,"lookahead":1,"dur_hidden":8,"letter_pos":true,"shared_ada":true,
    \\ "times":[0.0,0.25,0.5,0.75],
    \\ "vocab":["<pad>","<unk>"," ","!","\"","%","&","'","(",")",",","-",".","/",":",";","?","a","b","c","d","e","f","g",
    \\ "h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z","ç","ö","ü","ğ","ı","ş"],
    \\ "decoder":{"latent_dim":4,"ch":8,"rates":[2,2],"kernels":[4,4],"rb_kernels":[3],"rb_dilations":[[1,3]],"sample_rate":48000}}
;

test "ema config: the converter's fields parse; what the port does not serve is refused by name" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = try parseConfig(a, tiny_config);
    try testing.expectEqual(@as(u32, 16), c.d);
    try testing.expectEqual(@as(usize, 49), c.vocab.len);
    try testing.expectEqualStrings("ş", c.vocab[48]);
    try testing.expectEqualSlices(f32, &.{ 0, 0.25, 0.5, 0.75 }, c.times);
    try testing.expectEqual(@as(u32, 4), c.decoder.hop());
    try testing.expectEqual(@as(u32, 42), c.ffHidden());
    try testing.expect(c.letter_pos);

    const swap = struct {
        fn f(al: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
            return std.mem.replaceOwned(u8, al, tiny_config, from, to);
        }
    }.f;
    try testing.expectError(error.EmaTextAttention, parseConfig(a, try swap(a, "\"text_attn\":0", "\"text_attn\":2")));
    try testing.expectError(error.EmaUnsharedAda, parseConfig(a, try swap(a, "\"shared_ada\":true", "\"shared_ada\":false")));
    try testing.expectError(error.EmaConfig, parseConfig(a, try swap(a, "\"n_heads\":2", "\"n_heads\":3")));
    try testing.expectError(error.EmaConfig, parseConfig(a, try swap(a, "\"kernels\":[4,4]", "\"kernels\":[4,1]")));
    try testing.expectError(error.EmaConfig, parseConfig(a, try swap(a, "\"rb_kernels\":[3]", "\"rb_kernels\":[4]")));
    try testing.expectError(error.EmaConfig, parseConfig(a, try swap(a, "\"times\":[0.0,0.25,0.5,0.75]", "\"times\":[]")));
    try testing.expectError(error.EmaConfig, parseConfig(a, try swap(a, "\"<unk>\",\" \"", "\"<unk>\",\"ab\"")));
    try testing.expectError(error.EmaConfig, parseConfig(a, "{\"d\":-1}"));
}

test "ema letters: ids from the vocab (unknown = 1), each word owning the spaces after it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const c = try parseConfig(arena.allocator(), tiny_config);
    var v = try Vocab.init(testing.allocator, c.vocab);
    defer v.deinit(testing.allocator);
    const l = try letters(testing.allocator, "çay 1 iç.", &v);
    defer l.deinit(testing.allocator);
    try testing.expectEqualSlices(i32, &.{ 43, 17, 41, 2, 1, 2, 25, 43, 12 }, l.ids);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0, 1, 1, 2, 2, 2 }, l.cw);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 0, 0, 4, 4, 6, 6, 6 }, l.wstart);
    try testing.expectEqual(@as(usize, 3), l.words);
}

test "ema timeline: torch's round is half to even" {
    for ([_][2]f32{ .{ 0.5, 0 }, .{ 1.5, 2 }, .{ 2.5, 2 }, .{ 3.5, 4 }, .{ 2.4999, 2 }, .{ 2.5001, 3 }, .{ -0.5, 0 } }) |c|
        try testing.expectEqual(c[1], roundHalfToEven(c[0]));
}

test "ema timeline: word frames round half to even and clamp to [1, 250]" {
    const a = testing.allocator;
    // word 0: 1.25 + 1.25 = 2.5 -> 2; word 1: 0.2 -> 0 -> 1; word 2: 300 -> 250; word 3: 3.5 -> 4.
    const dur = [_]f32{ 1.25, 1.25, 0.2, 150, 150, 3.5 };
    const cw = [_]i32{ 0, 0, 1, 2, 2, 3 };
    const n = try wordCounts(a, &dur, &cw, 4);
    defer a.free(n);
    try testing.expectEqualSlices(u32, &.{ 2, 1, 250, 4 }, n);
}

test "ema timeline: every frame names its word and its place in it, cut at 3000 frames" {
    const a = testing.allocator;
    const t = try timeline(a, &.{ 2, 3 });
    defer a.free(t.fw);
    defer a.free(t.fp);
    try testing.expectEqualSlices(i32, &.{ 0, 0, 1, 1, 1 }, t.fw);
    try testing.expectEqualSlices(f32, &.{ 0, 0.5, 0, 1.0 / 3.0, 2.0 / 3.0 }, t.fp);

    var many: [13]u32 = @splat(250);
    const long = try timeline(a, &many);
    defer a.free(long.fw);
    defer a.free(long.fp);
    try testing.expectEqual(@as(usize, MAX_FRAMES), long.fw.len);
    try testing.expectEqual(@as(i32, 11), long.fw[MAX_FRAMES - 1]);
    try testing.expectEqual(@as(f32, 249.0 / 250.0), long.fp[MAX_FRAMES - 1]);
}

inline fn rep(comptime s: []const u8, comptime n: usize) []const u8 {
    comptime var out: []const u8 = "";
    inline for (0..n) |_| out = out ++ s;
    return out;
}

fn expectPieces(text: []const u8, speed: f64, want: []const struct { []const u8, f32 }) !void {
    const got = try chunk(testing.allocator, text, speed);
    defer freePieces(testing.allocator, got);
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try testing.expectEqualStrings(w[0], g.text);
        try testing.expectEqual(w[1], g.pause);
    }
}

test "ema chunker: a short text is one piece ending on a sentence end" {
    try expectPieces("merhaba, nasılsınız", 1.0, &.{.{ "merhaba, nasılsınız.", 0 }});
    try expectPieces("  tamam  ", 1.0, &.{.{ "tamam.", 0 }});
    try expectPieces("ne dersin?", 4.0, &.{.{ "ne dersin?", 0 }});
    try expectPieces("...", 1.0, &.{});
    try expectPieces("", 1.0, &.{});
}

test "ema chunker: long text cuts at a sentence end, then a clause mark, then a space" {
    const clause = "bu ikinci cümle biraz daha uzun olacak ve devam edecek, gerçekten uzun bir cümle ";
    try expectPieces("bu birinci cümle. " ++ rep(clause, 3), 1.0, &.{
        .{ "bu birinci cümle.", SENTENCE_PAUSE },
        .{ "bu ikinci cümle biraz daha uzun olacak ve devam edecek, gerçekten uzun bir cümle bu ikinci cümle biraz daha uzun olacak ve devam edecek.", CLAUSE_PAUSE },
        .{ "gerçekten uzun bir cümle bu ikinci cümle biraz daha uzun olacak ve devam edecek, gerçekten uzun bir cümle.", 0 },
    });
    const word13 = rep("kelime ", 12) ++ "kelime.";
    try expectPieces(rep("kelime ", 60), 0.5, &.{
        .{ word13, CLAUSE_PAUSE }, .{ word13, CLAUSE_PAUSE }, .{ word13, CLAUSE_PAUSE }, .{ word13, CLAUSE_PAUSE },
        .{ rep("kelime ", 7) ++ "kelime.", 0 },
    });
    try expectPieces(rep("çok güzel bir gün; hava ", 10) ++ "bitti", 1.0, &.{
        .{ rep("çok güzel bir gün; hava ", 6) ++ "çok güzel bir gün.", CLAUSE_PAUSE },
        .{ "hava " ++ rep("çok güzel bir gün; hava ", 3) ++ "bitti.", 0 },
    });
}

test "ema chunker: a sentence end may close quotes; no space at all cuts at the limit" {
    try expectPieces(rep("evet! \"dedi.\" ", 30), 1.0, &.{
        .{ rep("evet! \"dedi.\" ", 12) ++ "evet!", SENTENCE_PAUSE },
        .{ rep("\"dedi.\" evet! ", 12) ++ "\"dedi.\"", SENTENCE_PAUSE },
        .{ rep("evet! \"dedi.\" ", 4) ++ "evet! \"dedi.\"", 0 },
    });
    try expectPieces(rep("a", 300), 1.0, &.{ .{ rep("a", 180) ++ ".", 0 }, .{ rep("a", 120) ++ ".", 0 } });
}

test "ema seeds: each piece's seed is the reference's (seed * 1000003 + i) mod 2^63" {
    try testing.expectEqual(@as(u64, 2), pieceSeed(0, 2));
    try testing.expectEqual(@as(u64, 7_000_022), pieceSeed(7, 1));
    try testing.expectEqual(@as(u64, (((1 << 63) - 1) * 1_000_003) % (1 << 63)), pieceSeed((1 << 63) - 1, 0));
}

// ── parity oracles (env-gated): `scripts/dump_ema_fixtures.py`, EMA_TEST_MODEL + EMA_FIXTURES ──

const env = struct {
    fn get(comptime name: @TypeOf(.enum_literal)) ?[*:0]const u8 {
        return std.c.getenv(@tagName(name));
    }
};

fn readBlob(comptime T: type, a: std.mem.Allocator, dir: []const u8, name: []const u8) ![]T {
    var d = try std.Io.Dir.openDirAbsolute(testing.io, dir, .{});
    defer d.close(testing.io);
    const bytes = try d.readFileAlloc(testing.io, name, a, .limited(1 << 28));
    defer a.free(bytes);
    const out = try a.alloc(T, bytes.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. out.len * @sizeOf(T)]);
    return out;
}

/// Cosine and rms(got) / rms(want), printed; the bar is cosine >= 0.999 and the rms ratio within 1%.
fn expectParity(stage: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var dot: f64 = 0;
    var gg: f64 = 0;
    var ww: f64 = 0;
    for (got, want) |x, y| {
        dot += @as(f64, x) * y;
        gg += @as(f64, x) * x;
        ww += @as(f64, y) * y;
    }
    const cos = dot / @sqrt(gg * ww);
    const rms = @sqrt(gg / ww);
    std.debug.print("ema oracle {s}: 1 - cosine {e:.2}, rms_ratio - 1 {e:.2}\n", .{ stage, 1.0 - cos, rms - 1.0 });
    try testing.expect(cos >= 0.999);
    try testing.expect(@abs(rms - 1.0) <= 0.01);
}

test "ema oracle: text features, durations, timeline, cond, latents and audio match the reference" {
    const model_dir = std.mem.span(env.get(.EMA_TEST_MODEL) orelse return error.SkipZigTest);
    const fx = std.mem.span(env.get(.EMA_FIXTURES) orelse return error.SkipZigTest);
    const a = testing.allocator;
    const s = if (mlx.noGpuBackend()) mlx.mlx_default_cpu_stream_new() else mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const m = try Model.load(testing.io, a, model_dir, s);
    defer m.deinit();

    var md = try std.Io.Dir.openDirAbsolute(testing.io, fx, .{});
    defer md.close(testing.io);
    const meta_raw = try md.readFileAlloc(testing.io, "meta.json", a, .limited(1 << 16));
    defer a.free(meta_raw);
    const meta = try std.json.parseFromSlice(struct { text: []const u8 }, a, meta_raw, .{ .ignore_unknown_fields = true });
    defer meta.deinit();

    const noise = try readBlob(f32, a, fx, "noise.bin");
    defer a.free(noise);
    var tr: Trace = .{};
    defer tr.deinit(a);
    const audio = try m.speakPiece(meta.value.text, 1.0, 0, .{ .noise = noise, .trace = &tr });
    defer a.free(audio);

    const ids = try readBlob(i32, a, fx, "ids.bin");
    defer a.free(ids);
    const lt = try letters(a, meta.value.text, &m.vocab);
    defer lt.deinit(a);
    try testing.expectEqualSlices(i32, ids, lt.ids);
    const counts = try readBlob(i32, a, fx, "counts.bin");
    defer a.free(counts);
    try testing.expectEqual(counts.len, tr.counts.?.len);
    for (counts, tr.counts.?) |w, g| try testing.expectEqual(@as(u32, @intCast(w)), g);

    inline for (.{ .{ "h", "h.bin" }, .{ "dur", "dur.bin" }, .{ "cond", "cond.bin" }, .{ "latents", "latents.bin" } }) |st| {
        const want = try readBlob(f32, a, fx, st[1]);
        defer a.free(want);
        try expectParity(st[0], @field(tr, st[0]).?, want);
    }
    const want_audio = try readBlob(f32, a, fx, "audio.bin");
    defer a.free(want_audio);
    try expectParity("audio", audio, want_audio);
}
