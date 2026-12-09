//! Breeze-TTS-2 backend (`model_type: breeze_tts`).
//!
//! A multi-codebook TTS stack. A dense pack runs as stored, and a quantized pack's linears stay
//! quantized. The stages are:
//!   the text ids become T5Gemma2 text-encoder conditioning, with a table gathered on the host,
//!   the Qwen3 backbone emits codebook-0 at 12.5 Hz,
//!   `depth_decoder` fills codebooks 1..15 for each frame, in a local depth span,
//!   the Mimi codec (`vendored/mimi_codec.zig`) turns the codes into 24 kHz PCM.
//!
//! The frame loop runs on the host, with one device step per frame. Sampling runs on the host in numpy
//! order, from `Rng`, so a run is deterministic. The audio-table and TE-table boundaries are gathered on
//! the host, and the backbone and depth forwards run on the device. Voice cloning encodes the reference
//! WAV with the Mimi encoder, which loads on first use.

const std = @import("std");
const log = @import("mlx_serve").log;
const mlx = @import("mlx_serve").mlx;
const model_mod = @import("mlx_serve").weights.load;
const tokenizer_mod = @import("mlx_serve").tokenizer;
const tts = @import("vendored/mimi_codec.zig");
const dequant = @import("vendored/dequantize_quantized.zig");
const wav_mod = @import("mlx_serve").wav;
const residual_norm = @import("mlx_serve").blocks.norms.residual_norm;
const fused_activations = @import("mlx_serve").blocks.mlp.fused_activations;
const qk_norm_rope = @import("mlx_serve").blocks.rope.qk_norm_rope;
const gelu = @import("mlx_serve").blocks.mlp.gelu;
const mlx_ops = @import("mlx_serve").mlx_ops;

const Weights = model_mod.Weights;
const S = mlx.mlx_stream;
pub const cfg_mod = @import("config.zig");
pub const Config = cfg_mod.Config;

const FRAME_RATE: f64 = 12.5;
const CHARS_PER_SEC: f64 = 15.0;
const FRAME_HEADROOM: f64 = 3.0;

/// A request `voice` names a slot S0..S9 (case-insensitive), nothing else.
pub fn voiceSlotValid(name: []const u8) bool {
    if (name.len != 2) return false;
    if (name[0] != 'S' and name[0] != 's') return false;
    return name[1] >= '0' and name[1] <= '9';
}

pub fn estimateFrames(units: usize, req_max: ?u32, max_frames: u32) u32 {
    const est: f64 = @as(f64, @floatFromInt(units)) / CHARS_PER_SEC * FRAME_RATE * FRAME_HEADROOM + 4.0;
    var frames: u32 = @intFromFloat(@ceil(est));
    if (req_max) |m| frames = @min(frames, m);
    return @min(frames, max_frames);
}

/// The speakable-character units of a string, 1 for each ASCII char and 3 for each non-ASCII char.
pub fn speakUnits(s: []const u8) usize {
    var units: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        units += if (n == 1) @as(usize, 1) else 3;
        i += @min(n, s.len - i);
    }
    return units;
}

fn segmentFits(overhead: usize, toks: usize, units: usize, max_seq: usize, max_frames: u32) bool {
    const f: f64 = @ceil(@as(f64, @floatFromInt(units)) / CHARS_PER_SEC * FRAME_RATE * 1.15);
    const need = if (f >= 1e9) std.math.maxInt(u32) else @as(u32, @intFromFloat(f));
    return overhead + toks + need + 16 <= max_seq and need <= max_frames;
}

/// The frames a segment may add: its estimate less what the finished segments spent, under the request's
/// ceiling. Zero ends the request. `max_frames` and the pack's cap count the whole request, which is what
/// admission priced, and not each segment on its own.
pub fn segmentCeiling(spent: usize, estimate: u32, budget: u32) usize {
    if (spent >= budget) return 0;
    return @min(@as(usize, estimate), @as(usize, budget) - spent);
}

const MAX_SENT_UNITS: usize = 1400;

fn splitSentences(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList([]const u8)) !void {
    var start: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        const step = @min(n, text.len - i);
        const r: u21 = if (step == 1) text[i] else (std.unicode.utf8Decode(text[i..][0..step]) catch 0xFFFF);
        if (r == '.' or r == '!' or r == '?' or r == 0x3002 or r == 0xFF01 or r == 0xFF1F) {
            var end = i + step;
            if (r < 0x80) {
                var j = end;
                while (j < text.len and std.ascii.isWhitespace(text[j])) j += 1;
                if (j > end) end = j;
            }
            try appendSentence(allocator, std.mem.trim(u8, text[start..end], " \t\r\n"), out);
            start = end;
            i = end;
            continue;
        }
        i += step;
    }
    try appendSentence(allocator, std.mem.trim(u8, text[start..], " \t\r\n"), out);
}

fn appendSentence(allocator: std.mem.Allocator, s: []const u8, out: *std.ArrayList([]const u8)) !void {
    var rest = s;
    var rem = speakUnits(rest);
    while (rem > MAX_SENT_UNITS) {
        var units: usize = 0;
        var cut: usize = 0;
        var ws_cut: usize = 0;
        var ws_units: usize = 0;
        var i: usize = 0;
        while (i < rest.len) {
            const n = std.unicode.utf8ByteSequenceLength(rest[i]) catch 1;
            const step = @min(n, rest.len - i);
            if (step == 1 and std.ascii.isWhitespace(rest[i])) {
                ws_cut = i + step;
                ws_units = units;
            }
            units += if (step == 1) @as(usize, 1) else 3;
            i += step;
            if (units >= MAX_SENT_UNITS) break;
        }
        cut = i;
        if (ws_cut > 0 and ws_cut < cut and ws_units > MAX_SENT_UNITS / 2) {
            cut = ws_cut;
            units = ws_units;
        }
        var piece = rest[0..cut];
        while (piece.len > 0 and (piece[piece.len - 1] & 0xC0) == 0x80) piece = piece[0 .. piece.len - 1];
        if (piece.len > 0) try out.append(allocator, piece);
        rest = std.mem.trim(u8, rest[cut..], " \t\r\n");
        rem = speakUnits(rest);
    }
    if (rest.len > 0) try out.append(allocator, rest);
}

pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        var z = seed ^ 0xA5A5_5A5A_1234_9876;
        if (z == 0) z = 1;
        return .{ .state = z };
    }

    pub fn nextF32(self: *Rng) f32 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z = z ^ (z >> 31);
        return @as(f32, @floatFromInt(z >> 40)) * (1.0 / 16777216.0);
    }
};

pub const Temp = struct { t: f32 = 0.9, top_k: u32 = 50 };

pub const SampleOpts = struct {
    suppress_from: u32 = 0,
    suppress_to: u32 = 0,
    history: []const u32 = &[_]u32{},
    rep: f32 = 1.0,
};

/// A categorical sampler in numpy order. It applies temperature, then top-k, then draws from the
/// multinomial. Top-k works by a value threshold at the k-th highest logit. A temperature of 0 or less gives
/// the argmax. `scratch`, `order` and `seen` are at least n long and belong to the caller. Every engine brings
/// its own, so two engines in one process never share a row.
pub fn sampleToken(rng: *Rng, logits: []const f32, temp: Temp, scratch: []f32, order: []usize, seen: []bool, opts: SampleOpts) usize {
    const n = logits.len;
    @memcpy(scratch[0..n], logits);
    if (opts.history.len > 0 and opts.rep != 1.0) {
        @memset(seen[0..n], false);
        for (opts.history) |tok| {
            if (tok >= n) continue;
            if (seen[tok]) continue;
            seen[tok] = true;
            scratch[tok] = if (scratch[tok] > 0) scratch[tok] / opts.rep else scratch[tok] * opts.rep;
        }
    }
    if (opts.suppress_to > opts.suppress_from) {
        var i: usize = opts.suppress_from;
        while (i < @min(opts.suppress_to, @as(u32, @intCast(n)))) : (i += 1) scratch[i] = -std.math.inf(f32);
    }
    if (temp.t <= 0) {
        var best: usize = 0;
        var bv: f32 = -std.math.inf(f32);
        for (scratch[0..n], 0..) |v, i| {
            if (v > bv) {
                bv = v;
                best = i;
            }
        }
        return best;
    }
    for (scratch[0..n]) |*v| v.* /= temp.t;

    if (temp.top_k > 0 and temp.top_k < n) {
        for (order[0..n], 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order[0..n], scratch, struct {
            fn lt(sc: []const f32, a: usize, b: usize) bool {
                return sc[a] > sc[b];
            }
        }.lt);
        const thr = scratch[order[temp.top_k - 1]];
        var i: usize = temp.top_k;
        while (i < n) : (i += 1) {
            if (scratch[order[i]] < thr) scratch[order[i]] = -std.math.inf(f32);
        }
    }

    var maxv: f32 = -std.math.inf(f32);
    for (scratch[0..n]) |v| maxv = @max(maxv, v);
    var sum: f64 = 0;
    for (scratch[0..n]) |*v| {
        if (std.math.isInf(v.*) and v.* < 0) {
            v.* = 0;
            continue;
        }
        const e: f64 = @exp(@as(f64, @floatCast(v.*)) - @as(f64, @floatCast(maxv)));
        v.* = @floatCast(e);
        sum += e;
    }
    if (sum <= 0) return 0;

    const r = @as(f64, @floatCast(rng.nextF32())) * sum;
    var acc: f64 = 0;
    for (scratch[0..n], 0..) |v, i| {
        acc += @as(f64, @floatCast(v));
        if (r < acc) return i;
    }
    return n - 1;
}

fn weightOf(w: *const Weights, key: []const u8) !mlx.mlx_array {
    return w.get(key) orelse {
        log.err("[breeze] MISSING WEIGHT: {s}\n", .{key});
        return error.MissingBreezeWeight;
    };
}

fn t16(arr: mlx.mlx_array, s: S) !mlx.mlx_array {
    var t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, arr, &[_]c_int{ 1, 0 }, 2, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, t, .bfloat16, s));
    return out;
}

fn ownT16(w: *const Weights, s: S, key: []const u8) !mlx.mlx_array {
    return t16(try weightOf(w, key), s);
}

fn ownF16(w: *const Weights, s: S, key: []const u8) !mlx.mlx_array {
    const arr = try weightOf(w, key);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, arr, .bfloat16, s));
    return out;
}

fn ownF32Table(w: *const Weights, s: S, key: []const u8, rows: usize, cols: usize) !mlx.mlx_array {
    const arr = try weightOf(w, key);
    const shp = mlx.getShape(arr);
    if (shp.len != 2 or @as(usize, @intCast(shp[0])) != rows or @as(usize, @intCast(shp[1])) != cols) {
        log.err("[breeze] {s} is {any}, the config asks for {d}x{d}\n", .{ key, shp, rows, cols });
        return error.BadPackConfig;
    }
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, arr, .float32, s));
    return out;
}

/// The TE's T5Gemma2 norm weights are zero-centred, so the norm scales by 1 + w.
fn ownF16Plus1(w: *const Weights, s: S, key: []const u8) !mlx.mlx_array {
    const arr = try weightOf(w, key);
    var f32arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32arr);
    try mlx.check(mlx.mlx_astype(&f32arr, arr, .float32, s));
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    return addM(f32arr, one, s);
}

fn borrowedF32(data: []const f32, shape: []const c_int) mlx.mlx_array {
    return mlx.mlx_array_new_data(@ptrCast(@constCast(data.ptr)), shape.ptr, @intCast(shape.len), .float32);
}

const null_arr = mlx.mlx_array{ .ctx = null };

fn evalHost(s: S, arr: mlx.mlx_array, out: []f32) !void {
    var f32arr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32arr);
    try mlx.check(mlx.mlx_astype(&f32arr, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32arr));
    const data = mlx.mlx_array_data_float32(f32arr) orelse return error.NoData;
    @memcpy(out, data[0..out.len]);
}

fn evalHostRows(s: S, arr: mlx.mlx_array, out: []f32, rows: usize, cols: usize) !void {
    const block: usize = 4096;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += block) {
        const r1 = @min(r0 + block, rows);
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, arr, &.{ @intCast(r0), 0 }, 2, &.{ @intCast(r1), @intCast(cols) }, 2, &.{ 1, 1 }, 2, s));
        try evalHost(s, view, out[r0 * cols ..][0 .. (r1 - r0) * cols]);
    }
}

inline fn mm(x: mlx.mlx_array, w_t: mlx.mlx_array, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_matmul(&r, x, w_t, s));
    return r;
}

inline fn addM(a: mlx.mlx_array, b: mlx.mlx_array, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&r, a, b, s));
    return r;
}

inline fn rmsn(x: mlx.mlx_array, g: mlx.mlx_array, eps: f32, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rms_norm(&r, x, g, eps, s));
    return r;
}

inline fn reshape(x: mlx.mlx_array, shape: []const c_int, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_reshape(&r, x, shape.ptr, @intCast(shape.len), s));
    return r;
}

inline fn transpose(x: mlx.mlx_array, axes: []const c_int, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_transpose_axes(&r, x, axes.ptr, @intCast(axes.len), s));
    return r;
}

fn siluArr(x: mlx.mlx_array, s: S) !mlx.mlx_array {
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, s));
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&r, x, sig, s));
    return r;
}

/// `mlx_fast_rope`'s `traditional` flag. True rotates the adjacent pair 2i, 2i + 1 of each head
/// dimension. False rotates the pair i, i + half, the rotation of HF's `rotate_half` and of Meta's
/// LLaMA code.
const rope_traditional: bool = false;

/// `position_scale` multiplies the positions, which the TE's full layers use.
fn ropeApply(x: mlx.mlx_array, theta: f64, position_scale: f64, off: c_int, hd: c_int, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_fast_rope(&r, x, hd, rope_traditional, .{ .value = @floatCast(theta), .has_value = true }, @floatCast(position_scale), off, null_arr, s));
    return r;
}

const QkNormed = struct { q: mlx.mlx_array, k: mlx.mlx_array };

fn qkNorm(q4: mlx.mlx_array, k4: mlx.mlx_array, L: usize, qh: c_int, kh: c_int, hd: c_int, qn: mlx.mlx_array, kn: mlx.mlx_array, eps: f32, s: S) !QkNormed {
    const q4f = try reshape(q4, &[_]c_int{ @intCast(L * @as(usize, @intCast(qh))), hd }, s);
    const q4n1 = try rmsn(q4f, qn, eps, s);
    _ = mlx.mlx_array_free(q4f);
    const q4n = try reshape(q4n1, &[_]c_int{ 1, @intCast(L), qh, hd }, s);
    _ = mlx.mlx_array_free(q4n1);
    _ = mlx.mlx_array_free(q4);
    const k4f = try reshape(k4, &[_]c_int{ @intCast(L * @as(usize, @intCast(kh))), hd }, s);
    const k4n1 = try rmsn(k4f, kn, eps, s);
    _ = mlx.mlx_array_free(k4f);
    const k4n = try reshape(k4n1, &[_]c_int{ 1, @intCast(L), kh, hd }, s);
    _ = mlx.mlx_array_free(k4n1);
    _ = mlx.mlx_array_free(k4);
    return .{ .q = q4n, .k = k4n };
}

/// `mlx_fast_scaled_dot_product_attention`'s `force_fused`. False leaves the kernel to MLX. The kit's
/// `blocks.attention.sdpa` states that true throws where MLX has no fused kernel for the shape, eight
/// query rows or fewer among them, and a decode step has one row.
const sdpa_force_fused: bool = false;

fn sdpa(q4: mlx.mlx_array, k4: mlx.mlx_array, v4: mlx.mlx_array, scale: f32, mask: mlx.mlx_array, s: S) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    const mode: [*:0]const u8 = if (mask.ctx == null) "causal" else "array";
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&r, q4, k4, v4, scale, mode, mask, null_arr, sdpa_force_fused, s));
    return r;
}

pub const KV = struct {
    k: mlx.mlx_array = null_arr,
    v: mlx.mlx_array = null_arr,
};

fn kvReset(kv: []KV) void {
    for (kv) |*e| {
        if (e.k.ctx != null) _ = mlx.mlx_array_free(e.k);
        if (e.v.ctx != null) _ = mlx.mlx_array_free(e.v);
        e.k.ctx = null;
        e.v.ctx = null;
    }
}

fn concat2(s: S, a: mlx.mlx_array, b: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    if (a.ctx == null) return b;
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_vector_array_append_value(vec, a));
    try mlx.check(mlx.mlx_vector_array_append_value(vec, b));
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_concatenate_axis(&r, vec, axis, s));
    return r;
}

const q8_group = 64;

/// A linear weight the engine holds quantized, in the layout MLX reads. `w` packs `bits` bits a value
/// into u32, with the shape `[out, in * bits / 32]`, or `[parts, out, ...]` for a stacked group.
/// `scales` holds one entry per `group` inputs, with the shape `[out, in / group]`, and an affine
/// weight's `biases` do too.
const QW = struct {
    w: mlx.mlx_array = null_arr,
    scales: mlx.mlx_array = null_arr,
    biases: mlx.mlx_array = null_arr,
    bits: c_int = 8,
    group: c_int = q8_group,
    mode: [*:0]const u8 = "affine",
};

const Weight = union(enum) {
    none,
    dense: mlx.mlx_array,
    quant: QW,

    fn free(w: *Weight) void {
        switch (w.*) {
            .none => {},
            .dense => |d| _ = mlx.mlx_array_free(d),
            .quant => |q| {
                inline for (.{ q.w, q.scales, q.biases }) |x| {
                    if (x.ctx != null) _ = mlx.mlx_array_free(x);
                }
            },
        }
        w.* = .none;
    }

    fn proj(w: Weight, x: mlx.mlx_array, s: S) !mlx.mlx_array {
        switch (w) {
            .none => return error.MissingBreezeWeight,
            .dense => |d| return mm(x, d, s),
            .quant => |q| {
                var r = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(r);
                const group = mlx.mlx_optional_int.some(q.group);
                const bits = mlx.mlx_optional_int.some(q.bits);
                try mlx.check(mlx.mlx_quantized_matmul(&r, x, q.w, q.scales, q.biases, true, group, bits, q.mode, s));
                return r;
            },
        }
    }
};

const QLayer = struct {
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    eps: f32,
    theta: f64,
    q: Weight = .none,
    k: Weight = .none,
    v: Weight = .none,
    kv: Weight = .none,
    qkv: Weight = .none,
    o: Weight,
    qn: mlx.mlx_array,
    kn: mlx.mlx_array,
    gate: Weight = .none,
    up: Weight = .none,
    gu: Weight = .none,
    down: Weight,
    in_ln: mlx.mlx_array,
    post_ln: mlx.mlx_array,
    pre_ff: mlx.mlx_array,
    post_attn: mlx.mlx_array = null_arr,
    eps_arr: mlx.mlx_array = null_arr,

    fn freeHandles(l: *QLayer) void {
        inline for (.{ &l.q, &l.k, &l.v, &l.kv, &l.qkv, &l.o, &l.gate, &l.up, &l.gu, &l.down }) |w| w.free();
        inline for (.{ l.qn, l.kn, l.in_ln, l.post_ln, l.pre_ff, l.post_attn, l.eps_arr }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
        l.* = .{ .head_dim = 0, .q_dim = 0, .kv_dim = 0, .eps = 0, .theta = 0, .o = .none, .down = .none, .qn = null_arr, .kn = null_arr, .in_ln = null_arr, .post_ln = null_arr, .pre_ff = null_arr };
    }
};

const Qkv = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

fn sliceAll(s: S, comptime rank: usize, x: mlx.mlx_array, start: [rank]c_int, stop: [rank]c_int) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&r, x, &start, rank, &stop, rank, &@as([rank]c_int, @splat(1)), rank, s));
    return r;
}

fn projectQkv(s: S, lw: *const QLayer, xn: mlx.mlx_array, L: usize) !Qkv {
    defer _ = mlx.mlx_array_free(xn);
    const Li: c_int = @intCast(L);
    const hd: c_int = @intCast(lw.head_dim);
    const n: c_int = @intCast(lw.kv_dim);
    const qh: c_int = @intCast(@divExact(lw.q_dim, lw.head_dim));
    const kh: c_int = @intCast(@divExact(lw.kv_dim, lw.head_dim));
    if (lw.qkv != .none) {
        const rows: c_int = @intCast(@divExact(lw.q_dim, lw.kv_dim) + 2);
        const out = try lw.qkv.proj(xn, s);
        const qk = try sliceAll(s, 3, out, .{ 0, 0, 0 }, .{ rows - 1, Li, n });
        const v = try sliceAll(s, 3, out, .{ rows - 1, 0, 0 }, .{ rows, Li, n });
        _ = mlx.mlx_array_free(out);
        const v4 = try reshape(v, &.{ 1, Li, kh, hd }, s);
        _ = mlx.mlx_array_free(v);
        const qkt = try transpose(qk, &.{ 1, 0, 2 }, s);
        _ = mlx.mlx_array_free(qk);
        const qk2 = try reshape(qkt, &.{ 1, Li, (rows - 1) * n }, s);
        _ = mlx.mlx_array_free(qkt);
        const qk4 = try reshape(qk2, &.{ 1, Li, qh + kh, hd }, s);
        _ = mlx.mlx_array_free(qk2);
        const q4 = try sliceAll(s, 4, qk4, .{ 0, 0, 0, 0 }, .{ 1, Li, qh, hd });
        const k4 = try sliceAll(s, 4, qk4, .{ 0, 0, qh, 0 }, .{ 1, Li, qh + kh, hd });
        _ = mlx.mlx_array_free(qk4);
        return .{ .q = q4, .k = k4, .v = v4 };
    }
    const q = try lw.q.proj(xn, s);
    const q4 = try reshape(q, &.{ 1, Li, qh, hd }, s);
    _ = mlx.mlx_array_free(q);
    if (lw.kv != .none) {
        const out = try lw.kv.proj(xn, s);
        const k = try sliceAll(s, 3, out, .{ 0, 0, 0 }, .{ 1, Li, n });
        const v = try sliceAll(s, 3, out, .{ 1, 0, 0 }, .{ 2, Li, n });
        _ = mlx.mlx_array_free(out);
        const k4 = try reshape(k, &.{ 1, Li, kh, hd }, s);
        _ = mlx.mlx_array_free(k);
        const v4 = try reshape(v, &.{ 1, Li, kh, hd }, s);
        _ = mlx.mlx_array_free(v);
        return .{ .q = q4, .k = k4, .v = v4 };
    }
    const k = try lw.k.proj(xn, s);
    const k4 = try reshape(k, &.{ 1, Li, kh, hd }, s);
    _ = mlx.mlx_array_free(k);
    const v = try lw.v.proj(xn, s);
    const v4 = try reshape(v, &.{ 1, Li, kh, hd }, s);
    _ = mlx.mlx_array_free(v);
    return .{ .q = q4, .k = k4, .v = v4 };
}

const AddNorm = struct { sum: mlx.mlx_array, normed: mlx.mlx_array };

fn addNorm(s: S, a: mlx.mlx_array, b: mlx.mlx_array, w: mlx.mlx_array, eps: f32, eps_arr: mlx.mlx_array) !AddNorm {
    if (eps_arr.ctx != null) {
        if (try residual_norm.fusedAddRmsNorm(s, a, b, w, eps_arr)) |r| return .{ .sum = r.sum, .normed = r.normed };
    }
    const sum = try addM(a, b, s);
    errdefer _ = mlx.mlx_array_free(sum);
    return .{ .sum = sum, .normed = try rmsn(sum, w, eps, s) };
}

fn attnBlock(s: S, lw: *const QLayer, xn: mlx.mlx_array, L: usize, theta: f64, pos_scale: f64, mask: mlx.mlx_array, kv_save: ?*KV) !mlx.mlx_array {
    const p = try projectQkv(s, lw, xn, L);
    var q4 = p.q;
    var k4 = p.k;
    const v4 = p.v;
    defer _ = mlx.mlx_array_free(v4);
    const hd: c_int = @intCast(lw.head_dim);
    const qh: c_int = @intCast(@divExact(lw.q_dim, lw.head_dim));
    const kh: c_int = @intCast(@divExact(lw.kv_dim, lw.head_dim));
    if (lw.qn.ctx != null and mlx.getShape(lw.qn)[0] > 0) {
        const n = try qkNorm(q4, k4, L, qh, kh, hd, lw.qn, lw.kn, lw.eps, s);
        q4 = n.q;
        k4 = n.k;
    }
    defer _ = mlx.mlx_array_free(q4);
    defer _ = mlx.mlx_array_free(k4);
    const qt = try transpose(q4, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(qt);
    const kt = try transpose(k4, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(kt);
    const vt = try transpose(v4, &[_]c_int{ 0, 2, 1, 3 }, s);
    var vt_owned = true;
    errdefer if (vt_owned) {
        _ = mlx.mlx_array_free(vt);
    };
    const qr = try ropeApply(qt, theta, pos_scale, 0, hd, s);
    defer _ = mlx.mlx_array_free(qr);
    const kr = try ropeApply(kt, theta, pos_scale, 0, hd, s);
    var kr_owned = true;
    errdefer if (kr_owned) {
        _ = mlx.mlx_array_free(kr);
    };
    const att = try sdpa(qr, kr, vt, @as(f32, @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(lw.head_dim))))), mask, s);
    defer _ = mlx.mlx_array_free(att);
    if (kv_save) |ks| {
        ks.* = .{ .k = kr, .v = vt };
    } else {
        _ = mlx.mlx_array_free(kr);
        _ = mlx.mlx_array_free(vt);
    }
    kr_owned = false;
    vt_owned = false;
    const at = try transpose(att, &[_]c_int{ 0, 2, 1, 3 }, s);
    defer _ = mlx.mlx_array_free(at);
    const af = try reshape(at, &[_]c_int{ 1, @intCast(L), @intCast(lw.q_dim) }, s);
    defer _ = mlx.mlx_array_free(af);
    return lw.o.proj(af, s);
}

const Tail = struct { sum: mlx.mlx_array, mlp: mlx.mlx_array };

fn mlpDown(s: S, lw: *const QLayer, x: mlx.mlx_array, o: mlx.mlx_array, L: usize) !Tail {
    const ar = try addNorm(s, x, o, lw.post_ln, lw.eps, lw.eps_arr);
    _ = mlx.mlx_array_free(x);
    _ = mlx.mlx_array_free(o);
    const gu = try lw.gu.proj(ar.normed, s);
    _ = mlx.mlx_array_free(ar.normed);
    const Li: c_int = @intCast(L);
    const ffn: c_int = mlx.getShape(gu)[2];
    const g4 = try sliceAll(s, 3, gu, .{ 0, 0, 0 }, .{ 1, Li, ffn });
    const up4 = try sliceAll(s, 3, gu, .{ 1, 0, 0 }, .{ 2, Li, ffn });
    _ = mlx.mlx_array_free(gu);
    const g = try reshape(g4, &.{ 1, Li, ffn }, s);
    _ = mlx.mlx_array_free(g4);
    const u = try reshape(up4, &.{ 1, Li, ffn }, s);
    _ = mlx.mlx_array_free(up4);
    const act = if (try fused_activations.fusedSwiGLU(s, g, u)) |sg| sg else blk: {
        const gs = try siluArr(g, s);
        defer _ = mlx.mlx_array_free(gs);
        break :blk try mulEl(s, gs, u);
    };
    _ = mlx.mlx_array_free(g);
    _ = mlx.mlx_array_free(u);
    errdefer _ = mlx.mlx_array_free(ar.sum);
    const mlp = try lw.down.proj(act, s);
    _ = mlx.mlx_array_free(act);
    return .{ .sum = ar.sum, .mlp = mlp };
}

fn tailAddNorm(s: S, layers: []const QLayer, norm: mlx.mlx_array, lidx: usize, sum: mlx.mlx_array, mlp: mlx.mlx_array) !AddNorm {
    const w = if (lidx + 1 < layers.len) layers[lidx + 1].in_ln else norm;
    const r = try addNorm(s, sum, mlp, w, layers[lidx].eps, layers[lidx].eps_arr);
    _ = mlx.mlx_array_free(sum);
    _ = mlx.mlx_array_free(mlp);
    return r;
}

fn hostRow16(s: S, row: []const f32, hidden: usize) !mlx.mlx_array {
    const x = borrowedF32(row, &[_]c_int{ 1, 1, @intCast(hidden) });
    var x16 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&x16, x, .bfloat16, s));
    _ = mlx.mlx_array_free(x);
    return x16;
}

fn takeRow(s: S, x: mlx.mlx_array, i: usize) !mlx.mlx_array {
    var row = mlx.mlx_array_new();
    const shp = mlx.getShape(x);
    try mlx.check(mlx.mlx_slice(&row, x, &.{ 0, @intCast(i), 0 }, 3, &.{ 1, @intCast(i + 1), shp[2] }, 3, &.{ 1, 1, 1 }, 3, s));
    return row;
}

/// A full forward pass over a host [L, hidden] f32 span, through the layers and the final norm. It
/// returns the last row as bf16 `[1, 1, hidden]`. With `kv_save`, every layer's roped k and v move into it.
fn qwenForward(s: S, layers: []const QLayer, norm: mlx.mlx_array, x_host: []const f32, L: usize, hidden: usize, kv_save: ?[]KV) !mlx.mlx_array {
    const x = borrowedF32(x_host, &[_]c_int{ 1, @intCast(L), @intCast(hidden) });
    var x16 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&x16, x, .bfloat16, s));
    _ = mlx.mlx_array_free(x);
    return qwenForward16(s, layers, norm, x16, L, kv_save);
}

fn qwenForward16(s: S, layers: []const QLayer, norm: mlx.mlx_array, x_in: mlx.mlx_array, L: usize, kv_save: ?[]KV) !mlx.mlx_array {
    if (layers.len == 0) {
        const row = try takeRow(s, x_in, L - 1);
        _ = mlx.mlx_array_free(x_in);
        return row;
    }
    var x = x_in;
    var xn = try rmsn(x, layers[0].in_ln, layers[0].eps, s);
    for (layers, 0..) |lw, lidx| {
        const o = try attnBlock(s, &lw, xn, L, lw.theta, 1.0, null_arr, if (kv_save) |ks| &ks[lidx] else null);
        const t = try mlpDown(s, &lw, x, o, L);
        const nx = try tailAddNorm(s, layers, norm, lidx, t.sum, t.mlp);
        x = nx.sum;
        xn = nx.normed;
    }
    _ = mlx.mlx_array_free(x);
    const row = try takeRow(s, xn, L - 1);
    _ = mlx.mlx_array_free(xn);
    return row;
}

fn evalChecked(a: mlx.mlx_array) !void {
    const vec = mlx.mlx_vector_array_new_value(a);
    defer _ = mlx.mlx_vector_array_free(vec);
    if (mlx.mlx_eval(vec) != 0) return error.MlxError;
}

/// One decode step. It takes the bf16 `[1, 1, hidden]` row `x_in`, which it consumes, at position `pos`,
/// through the layers and the final norm, and returns bf16 `[1, 1, hidden]`. The step attends to the
/// filled prefix of `kv`. `kv_sync` true evaluates each layer's cache right after its append, which is
/// two syncs per layer. `kv_sync` false leaves the step unevaluated until its first read.
fn qwenStep(s: S, layers: []const QLayer, norm: mlx.mlx_array, x_in: mlx.mlx_array, pos: c_int, kv: []KV, kv_sync: bool) !mlx.mlx_array {
    if (layers.len == 0) return x_in;
    const eps = layers[0].eps;
    var x = x_in;
    var xn = try rmsn(x, layers[0].in_ln, eps, s);

    for (layers, 0..) |lw, lidx| {
        const att = try stepQkv(s, &lw, xn, pos);
        const pk = kv[lidx].k;
        const pv = kv[lidx].v;
        const kc = try concat2(s, kv[lidx].k, att.k, 2);
        const vc = try concat2(s, kv[lidx].v, att.v, 2);
        const attn = try sdpa(att.q, kc, vc, @as(f32, @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(lw.head_dim))))), null_arr, s);
        _ = mlx.mlx_array_free(att.q);
        if (kc.ctx != att.k.ctx) _ = mlx.mlx_array_free(att.k);
        if (vc.ctx != att.v.ctx) _ = mlx.mlx_array_free(att.v);
        if (pk.ctx != null) _ = mlx.mlx_array_free(pk);
        if (pv.ctx != null) _ = mlx.mlx_array_free(pv);
        kv[lidx].k = kc;
        kv[lidx].v = vc;
        if (kv_sync) {
            try evalChecked(kc);
            try evalChecked(vc);
        }
        defer _ = mlx.mlx_array_free(attn);
        const at = try transpose(attn, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(at);
        const af = try reshape(at, &[_]c_int{ 1, 1, @intCast(lw.q_dim) }, s);
        defer _ = mlx.mlx_array_free(af);
        const o = try lw.o.proj(af, s);
        const t = try mlpDown(s, &lw, x, o, 1);
        const nx = try tailAddNorm(s, layers, norm, lidx, t.sum, t.mlp);
        x = nx.sum;
        xn = nx.normed;
    }
    _ = mlx.mlx_array_free(x);
    return xn;
}

const Attn = struct { q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array };

fn stepQkv(s: S, lw: *const QLayer, xn: mlx.mlx_array, pos: c_int) !Attn {
    defer _ = mlx.mlx_array_free(xn);
    const hd: c_int = @intCast(lw.head_dim);
    const n: c_int = @intCast(lw.kv_dim);
    const qh: c_int = @intCast(@divExact(lw.q_dim, lw.head_dim));
    const kh: c_int = @intCast(@divExact(lw.kv_dim, lw.head_dim));
    if (lw.qkv != .none) {
        const rows: c_int = @intCast(@divExact(lw.q_dim, lw.kv_dim) + 2);
        const out = try lw.qkv.proj(xn, s);
        const qk = try sliceAll(s, 3, out, .{ 0, 0, 0 }, .{ rows - 1, 1, n });
        const v = try sliceAll(s, 3, out, .{ rows - 1, 0, 0 }, .{ rows, 1, n });
        _ = mlx.mlx_array_free(out);
        const qk4 = try reshape(qk, &.{ 1, qh + kh, 1, hd }, s);
        _ = mlx.mlx_array_free(qk);
        const qrk = try ropeApply(qk4, lw.theta, 1.0, pos, hd, s);
        _ = mlx.mlx_array_free(qk4);
        const qs = try sliceAll(s, 4, qrk, .{ 0, 0, 0, 0 }, .{ 1, qh, 1, hd });
        const ks = try sliceAll(s, 4, qrk, .{ 0, qh, 0, 0 }, .{ 1, qh + kh, 1, hd });
        _ = mlx.mlx_array_free(qrk);
        const vt = try reshape(v, &.{ 1, kh, 1, hd }, s);
        _ = mlx.mlx_array_free(v);
        return .{ .q = qs, .k = ks, .v = vt };
    }
    const q = try lw.q.proj(xn, s);
    defer _ = mlx.mlx_array_free(q);
    var k: mlx.mlx_array = undefined;
    var vt: mlx.mlx_array = undefined;
    if (lw.kv != .none) {
        const out = try lw.kv.proj(xn, s);
        const ks = try sliceAll(s, 3, out, .{ 0, 0, 0 }, .{ 1, 1, n });
        const vs = try sliceAll(s, 3, out, .{ 1, 0, 0 }, .{ 2, 1, n });
        _ = mlx.mlx_array_free(out);
        k = try reshape(ks, &.{ 1, 1, n }, s);
        _ = mlx.mlx_array_free(ks);
        vt = try reshape(vs, &.{ 1, kh, 1, hd }, s);
        _ = mlx.mlx_array_free(vs);
    } else {
        const kk = try lw.k.proj(xn, s);
        k = try reshape(kk, &.{ 1, 1, n }, s);
        _ = mlx.mlx_array_free(kk);
        const vv = try lw.v.proj(xn, s);
        vt = try reshape(vv, &.{ 1, kh, 1, hd }, s);
        _ = mlx.mlx_array_free(vv);
    }
    var qr = null_arr;
    var kr = null_arr;
    errdefer {
        if (qr.ctx != null) _ = mlx.mlx_array_free(qr);
        if (kr.ctx != null) _ = mlx.mlx_array_free(kr);
    }
    var fused = false;
    if (lw.qn.ctx != null and mlx.getShape(lw.qn)[0] > 0) {
        const angles = try qk_norm_rope.ropeAngleRow(s, hd, .{ .value = @floatCast(lw.theta), .has_value = true }, null_arr, pos, std.heap.c_allocator);
        defer _ = mlx.mlx_array_free(angles);
        if (try qk_norm_rope.fusedQkNormRope(s, q, k, lw.qn, lw.kn, angles, null, lw.eps_arr, qh, kh, hd)) |pair| {
            qr = pair[0];
            kr = pair[1];
            fused = true;
        }
    }
    if (!fused) {
        var q4 = try reshape(q, &[_]c_int{ 1, 1, qh, hd }, s);
        var k4 = try reshape(k, &[_]c_int{ 1, 1, kh, hd }, s);
        if (lw.qn.ctx != null and mlx.getShape(lw.qn)[0] > 0) {
            const nq = try qkNorm(q4, k4, 1, qh, kh, hd, lw.qn, lw.kn, lw.eps, s);
            q4 = nq.q;
            k4 = nq.k;
        }
        const qt = try transpose(q4, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(qt);
        const kt = try transpose(k4, &[_]c_int{ 0, 2, 1, 3 }, s);
        defer _ = mlx.mlx_array_free(kt);
        qr = try ropeApply(qt, lw.theta, 1.0, pos, hd, s);
        kr = try ropeApply(kt, lw.theta, 1.0, pos, hd, s);
        _ = mlx.mlx_array_free(q4);
        _ = mlx.mlx_array_free(k4);
    }
    _ = mlx.mlx_array_free(k);
    return .{ .q = qr, .k = kr, .v = vt };
}

fn mulEl(s: S, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&r, a, b, s));
    return r;
}

const Te = struct {
    layers: []QLayer,
    norm: mlx.mlx_array,
    table: []const f32,
    hidden: usize,
    vocab: usize,
    window: usize,
    theta_full: f64,
    factor_full: f64,
    eps: f32,
    full_layers: [16]u32,

    fn isFullLayer(te: *const Te, i: usize) bool {
        const n: u32 = @intCast(i);
        for (te.full_layers) |f| if (f == n) return true;
        return false;
    }

    fn load(cfg: *const Config, w: *const Weights, s: S, alloc: std.mem.Allocator) !Te {
        const layers = try alloc.alloc(QLayer, cfg.te_layers);
        for (layers, 0..) |*L, i| {
            const p = try std.fmt.allocPrint(alloc, "text_encoder.layers.{d}.", .{i});
            defer alloc.free(p);
            var k: [256]u8 = undefined;
            const q_w = try ownT16(w, s, layerKey(&k, "{s}self_attn.q_proj.weight", p));
            const k_w = try ownT16(w, s, layerKey(&k, "{s}self_attn.k_proj.weight", p));
            L.* = .{
                .head_dim = cfg.te_head_dim,
                .q_dim = @intCast(mlx.getShape(q_w)[1]),
                .kv_dim = @intCast(mlx.getShape(k_w)[1]),
                .eps = cfg.te_rms_eps,
                .theta = cfg.te_theta_slide,
                .q = .{ .dense = q_w },
                .k = .{ .dense = k_w },
                .v = .{ .dense = try ownT16(w, s, layerKey(&k, "{s}self_attn.v_proj.weight", p)) },
                .o = .{ .dense = try ownT16(w, s, layerKey(&k, "{s}self_attn.o_proj.weight", p)) },
                .qn = try ownF16Plus1(w, s, layerKey(&k, "{s}self_attn.q_norm.weight", p)),
                .kn = try ownF16Plus1(w, s, layerKey(&k, "{s}self_attn.k_norm.weight", p)),
                .gate = .{ .dense = try ownT16(w, s, layerKey(&k, "{s}mlp.gate_proj.weight", p)) },
                .up = .{ .dense = try ownT16(w, s, layerKey(&k, "{s}mlp.up_proj.weight", p)) },
                .down = .{ .dense = try ownT16(w, s, layerKey(&k, "{s}mlp.down_proj.weight", p)) },
                .in_ln = try ownF16Plus1(w, s, layerKey(&k, "{s}pre_self_attn_layernorm.weight", p)),
                .post_ln = try ownF16Plus1(w, s, layerKey(&k, "{s}post_feedforward_layernorm.weight", p)),
                .pre_ff = try ownF16Plus1(w, s, layerKey(&k, "{s}pre_feedforward_layernorm.weight", p)),
                .post_attn = try ownF16Plus1(w, s, layerKey(&k, "{s}post_self_attn_layernorm.weight", p)),
                .eps_arr = mlx.mlx_array_new_float(cfg.te_rms_eps),
            };
        }
        return .{
            .layers = layers,
            .norm = try ownF16Plus1(w, s, "text_encoder.norm.weight"),
            .table = &[_]f32{},
            .hidden = cfg.te_hidden,
            .vocab = cfg.te_vocab,
            .window = cfg.te_window,
            .theta_full = cfg.te_theta_full,
            .factor_full = cfg.te_factor_full,
            .eps = cfg.te_rms_eps,
            .full_layers = cfg.te_full_layers,
        };
    }

    fn loadTable(cfg: *const Config, w: *const Weights, s: S, alloc: std.mem.Allocator) ![]const f32 {
        const arr = w.get("text_encoder.embed_tokens.weight") orelse return error.MissingBreezeWeight;
        const n: usize = @intCast(cfg.te_vocab);
        const h: usize = @intCast(cfg.te_hidden);
        const shp = mlx.getShape(arr);
        if (shp.len != 2 or @as(usize, @intCast(shp[0])) < n or @as(usize, @intCast(shp[1])) != h) {
            log.err("[breeze] text_encoder.embed_tokens.weight is {any}, the config asks for {d} rows of {d}\n", .{ shp, n, h });
            return error.BadPackConfig;
        }
        const out = try alloc.alloc(f32, n * h);
        errdefer alloc.free(out);
        try evalHostRows(s, arr, out, n, h);
        const scale: f32 = @floatCast(@sqrt(@as(f64, @floatFromInt(h))));
        for (0..n) |r| {
            const dst = out[r * h ..][0..h];
            if (r == cfg.eoi_token_id) {
                @memset(dst, 0);
            } else {
                for (dst) |*dv| dv.* *= scale;
            }
        }
        return out;
    }
};

fn teCond(alloc: std.mem.Allocator, s: S, te: *const Te, ids: []const u32, out: []f32) !void {
    const L = ids.len;
    var buf = alloc.alloc(f32, L * te.hidden) catch return error.OutOfMemory;
    defer alloc.free(buf);
    for (ids, 0..) |id, i| {
        if (id >= te.vocab) return error.TokenBeyondTeVocab;
        @memcpy(buf[i * te.hidden ..][0..te.hidden], te.table[@as(usize, id) * te.hidden ..][0..te.hidden]);
    }
    const sh = [_]c_int{ 1, @intCast(L), @intCast(te.hidden) };
    var x = borrowedF32(buf, &sh);

    for (te.layers, 0..) |lw, li| {
        const full = te.isFullLayer(li);
        const theta = if (full) te.theta_full else lw.theta;
        const p_scale = if (full) (1.0 / te.factor_full) else 1.0;
        const mask = if (full) try teFullMask(s, L) else try teLocalMask(s, L, te.window);
        const mask_live = mask.ctx != null;
        defer {
            if (mask_live) _ = mlx.mlx_array_free(mask);
        }
        // The sdk's `fusedQkNormRope` is decode-only. It takes one row and a head_dim of 128 at most, so
        // the TE's prefill runs the composed chain instead.
        const xn = try rmsn(x, lw.in_ln, te.eps, s);
        const o = try attnBlock(s, &lw, xn, L, theta, p_scale, mask, null);
        defer _ = mlx.mlx_array_free(o);
        const on = try rmsn(o, lw.post_attn, te.eps, s);
        defer _ = mlx.mlx_array_free(on);
        const h1 = try addM(x, on, s);
        defer _ = mlx.mlx_array_free(h1);
        const hn = try rmsn(h1, lw.pre_ff, te.eps, s);
        defer _ = mlx.mlx_array_free(hn);
        const g = try lw.gate.proj(hn, s);
        defer _ = mlx.mlx_array_free(g);
        const u = try lw.up.proj(hn, s);
        defer _ = mlx.mlx_array_free(u);
        const act = blk: {
            var graph = mlx_ops.Graph.init(alloc, s);
            defer graph.deinit();
            break :blk graph.escape(try gelu.geluTanh(&graph, g, .float32, gelu.SQRT_2_PI));
        };
        defer _ = mlx.mlx_array_free(act);
        const gu = try mulEl(s, act, u);
        defer _ = mlx.mlx_array_free(gu);
        const dn = try lw.down.proj(gu, s);
        defer _ = mlx.mlx_array_free(dn);
        const dnn = try rmsn(dn, lw.post_ln, te.eps, s);
        defer _ = mlx.mlx_array_free(dnn);
        const x_prev = x;
        x = try addM(h1, dnn, s);
        _ = mlx.mlx_array_free(x_prev);
    }
    const x_norm_prev = x;
    const xn = try rmsn(x, te.norm, te.eps, s);
    defer _ = mlx.mlx_array_free(xn);
    _ = mlx.mlx_array_free(x_norm_prev);
    const last = try reshape(xn, &[_]c_int{ @intCast(L), @intCast(te.hidden) }, s);
    defer _ = mlx.mlx_array_free(last);
    try evalHost(s, last, out);
}

fn teFullMask(s: S, L: usize) !mlx.mlx_array {
    const buf = std.heap.page_allocator.alloc(f32, L * L) catch return null_arr;
    defer std.heap.page_allocator.free(buf);
    @memset(buf, 0);
    const h = borrowedF32(buf, &[_]c_int{ 1, 1, @intCast(L), @intCast(L) });
    defer _ = mlx.mlx_array_free(h);
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&r, h, .bfloat16, s));
    return r;
}

fn teLocalMask(s: S, L: usize, window: usize) !mlx.mlx_array {
    const buf = std.heap.page_allocator.alloc(f32, L * L) catch return null_arr;
    defer std.heap.page_allocator.free(buf);
    const left = (window + 1) / 2;
    const right = window / 2 + 1;
    for (0..L) |i| {
        for (0..L) |j| {
            const allowed = (j <= i and i - j < left) or (j > i and j - i < right);
            buf[i * L + j] = if (allowed) 0 else -std.math.inf(f32);
        }
    }
    const h = borrowedF32(buf, &[_]c_int{ 1, 1, @intCast(L), @intCast(L) });
    defer _ = mlx.mlx_array_free(h);
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&r, h, .bfloat16, s));
    return r;
}

fn readTable(s: S, w: *const Weights, key: []const u8, out: []f32, expect_rows: usize, expect_cols: usize) !void {
    const arr = try weightOf(w, key);
    const shp = mlx.getShape(arr);
    if (shp.len != 2 or @as(usize, @intCast(shp[0])) != expect_rows or @as(usize, @intCast(shp[1])) != expect_cols) {
        log.err("[breeze] {s} is {d}x{d}, the config asks for {d}x{d}\n", .{ key, shp[0], shp[1], expect_rows, expect_cols });
        return error.BadPackConfig;
    }
    try evalHostRows(s, arr, out, expect_rows, expect_cols);
}

fn colF32(s: S, hidden: mlx.mlx_array, in_dim: usize) !mlx.mlx_array {
    const col = try reshape(hidden, &[_]c_int{ @intCast(in_dim), 1 }, s);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, col, .float32, s));
    _ = mlx.mlx_array_free(col);
    return out;
}

fn headRow(s: S, w: mlx.mlx_array, hidden: mlx.mlx_array, in_dim: usize, out: []f32) !void {
    const col = try colF32(s, hidden, in_dim);
    defer _ = mlx.mlx_array_free(col);
    const logits = try mm(w, col, s);
    defer _ = mlx.mlx_array_free(logits);
    try evalHost(s, logits, out);
}

fn projectedRow(s: S, w: mlx.mlx_array, col: mlx.mlx_array) !mlx.mlx_array {
    const y = try mm(w, col, s);
    defer _ = mlx.mlx_array_free(y);
    const row = try reshape(y, &[_]c_int{ 1, 1, -1 }, s);
    var row16 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&row16, row, .bfloat16, s));
    _ = mlx.mlx_array_free(row);
    return row16;
}

fn projectTeRows(cond: []const f32, wt: []const f32, n: usize, th: usize, bh: usize, stream: []f32, row: usize) usize {
    var r = row;
    for (0..n) |t| {
        projHost(cond[t * th ..][0..th], wt, th, bh, stream[r * bh ..][0..bh]);
        r += 1;
    }
    return r;
}

pub const Request = struct {
    text: []const u8 = "",
    voice: ?[]const u8 = null,
    instruction: ?[]const u8 = null,
    /// The decoded reference WAV that the Mimi encoder turns into a clone's ref frames. The engine borrows it.
    ref_audio: ?wav_mod.Decoded = null,
    /// The transcript of ref_audio, required whenever ref_audio is present.
    ref_text: ?[]const u8 = null,
    max_frames: ?u32 = null,
    seed: ?u64 = null,
};

/// A test's window on the sampler. `observe` sees every step, with the codebook, the raw logits of its
/// head and the token taken. When `pick` is set, it answers in place of the engine's seeded sampler.
pub const Probe = struct {
    user: *anyopaque,
    observe: *const fn (user: *anyopaque, cb: usize, logits: []const f32, token: u32) void,
    pick: ?*const fn (user: *anyopaque, cb: usize, logits: []const f32) u32 = null,
};

/// The controls of streaming synthesis. `emit` receives f32 PCM slices in completion order. The slices do
/// not overlap and cover the full utterance once.
pub const StreamSpec = struct {
    emit: *const fn (user: *anyopaque, pcm: []const f32) void,
    emit_user: *anyopaque,
    /// The number of completed frames between two emits. 0 decodes the whole utterance once, at the end.
    chunk_frames: u32 = 12,
    /// Checked before each frame. A true result aborts with error.Cancelled.
    cancel: ?*const fn (ctx: *anyopaque) bool = null,
    cancel_user: ?*anyopaque = null,
    probe: ?*const Probe = null,
};

/// Decodes frames `first..n` of `codes`, a flat `[n][n_cb]` table, and hands `st.emit` their samples in
pub fn decodeRange(codec: *tts.CodecDecoder, allocator: std.mem.Allocator, codes: []const u32, n: usize, first: usize, n_cb: usize, st: StreamSpec) !void {
    const s = codec.s;
    const views = try allocator.alloc([]const u32, n);
    defer allocator.free(views);
    for (0..n) |t| views[t] = codes[t * n_cb ..][0..n_cb];
    const hidden = try codec.decodeFront(views);
    defer _ = mlx.mlx_array_free(hidden);
    const samples_per_frame = codec.samplesPerFrame();
    const width = mlx.getShape(hidden)[2];
    var a = first;
    while (a < n) {
        const count = @min(cfg_mod.decode_slice_frames, n - a);
        const context = @min(cfg_mod.decode_context_frames, a);
        var cache_limit_before: usize = 0;
        try mlx.check(mlx.mlx_set_cache_limit(&cache_limit_before, cfg_mod.decode_cache_limit_bytes));
        defer {
            var ignored: usize = 0;
            _ = mlx.mlx_set_cache_limit(&ignored, cache_limit_before);
        }
        const dec = try codec.decodeWave(try sliceRows(s, hidden, a - context, a + count, width));
        defer allocator.free(dec);
        st.emit(st.emit_user, dec[context * samples_per_frame ..]);
        a += count;
    }
}

fn sliceRows(s: S, x: mlx.mlx_array, start: usize, stop: usize, width: c_int) !mlx.mlx_array {
    const from = [_]c_int{ 0, @intCast(start), 0 };
    const to = [_]c_int{ 1, @intCast(stop), width };
    const stride = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, x, &from, 3, &to, 3, &stride, 3, s));
    return out;
}

const FrameSampler = struct {
    rng: *Rng,
    eng: *Engine,
    hist: []const u32,
    max_code: u32,
    cbv: usize,
    probe: ?*const Probe,

    fn take(self: FrameSampler, cb: usize, logits: []f32) u32 {
        const token = if (self.probe) |p| if (p.pick) |pick| pick(p.user, cb, logits) else self.sample(cb, logits) else self.sample(cb, logits);
        if (self.probe) |p| p.observe(p.user, cb, logits, token);
        return token;
    }

    fn sample(self: FrameSampler, cb: usize, logits: []f32) u32 {
        const e = self.eng;
        const opts: SampleOpts = .{
            .suppress_from = self.max_code,
            .suppress_to = @intCast(self.cbv),
            .history = if (cb == 0) self.hist else &.{},
            .rep = 1.1,
        };
        return @intCast(sampleToken(self.rng, logits, .{}, e.scratch, e.order, e.hist_seen, opts));
    }
};

/// The position of the depth decoder's step for codebook `cb`. The span the decoder reads is
/// `[backbone_hidden_proj, emb(cb0), …, emb(cb − 1)]`, so the row that predicts `cb` is the span's last
/// row. The reference runs the whole span at positions 0..cb; the cache holds its first two rows at 0 and 1.
inline fn depthStepPos(cb: usize) c_int {
    return @intCast(cb);
}

fn takeMxfp4Stacks(w: *Weights, allocator: std.mem.Allocator, s: S, b_dims: LayerDims, d_dims: LayerDims) !struct { b: []QLayer, d: []QLayer } {
    const b = try loadQLayers("backbone_model.layers.{d}.", w, allocator, s, b_dims, .mxfp4);
    errdefer freeLayers(allocator, b);
    const d = try loadQLayers("depth_decoder.model.layers.{d}.", w, allocator, s, d_dims, .mxfp4);
    errdefer freeLayers(allocator, d);
    w.dropPrefix("backbone_model.layers.");
    w.dropPrefix("depth_decoder.model.layers.");
    return .{ .b = b, .d = d };
}

pub const Engine = struct {
    alloc: std.mem.Allocator,
    stream: S,
    cfg: Config,
    tok: @import("mlx_serve").tokenizer.Tokenizer,
    te: Te,
    te_proj: mlx.mlx_array,
    b_layers: []QLayer,
    b_norm: mlx.mlx_array,
    d_layers: []QLayer,
    d_norm: mlx.mlx_array,
    d_proj: mlx.mlx_array,
    lm_head: mlx.mlx_array,
    heads: []mlx.mlx_array,
    bkv: []KV,
    dkv: []KV,
    bkv_len: usize = 0,
    audio_table: []f32,
    codec: tts.CodecDecoder,
    scratch: []f32,
    order: []usize,
    hist_seen: []bool,
    model_dir: []const u8 = "",
    io: std.Io = undefined,
    mimi: ?*tts.MimiEncoder = null,

    pub fn load(io: std.Io, allocator: std.mem.Allocator, s: S, model_dir: []const u8) !*Engine {
        if (model_dir.len == 0 or !std.fs.path.isAbsolute(model_dir)) return error.InvalidModelDir;

        const cfg = cfg_mod.readPackConfig(io, allocator, model_dir) catch |e| {
            log.err("[breeze] {s} config.json refused: {s}\n", .{ model_dir, @errorName(e) });
            return e;
        };
        const cb_lm = @as(usize, cfg.lmHeadRows());

        var self = try allocator.create(Engine);
        errdefer allocator.destroy(self);

        var w = try model_mod.loadWeights(io, allocator, model_dir);
        defer w.deinit();
        const linears: Linears = if (cfg.quant_mode == .none) .dense else if (cfg.nativeLinears()) .mxfp4 else .affine8;
        const b_dims: LayerDims = .{
            .count = cfg.b_layers,
            .qk_norm = true,
            .head_dim = cfg.b_head_dim,
            .eps = cfg.b_rms_eps,
            .theta = cfg.b_theta,
        };
        const d_dims: LayerDims = .{
            .count = cfg.d_layers,
            .head_dim = cfg.d_head_dim,
            .eps = cfg.d_rms_eps,
            .theta = cfg.d_theta,
        };
        var b_layers: []QLayer = &.{};
        var d_layers: []QLayer = &.{};
        errdefer freeLayers(allocator, b_layers);
        errdefer freeLayers(allocator, d_layers);
        if (linears == .mxfp4) {
            const stacks = try takeMxfp4Stacks(&w, allocator, s, b_dims, d_dims);
            b_layers = stacks.b;
            d_layers = stacks.d;
            log.info("[breeze] backbone and depth decoder linears kept mxfp4 (4-bit, group 32)\n", .{});
        }
        if (cfg.quant_mode != .none) {
            const n = dequant.dequantizeQuantized(&w, .{
                .bits = cfg.quant_bits,
                .group_size = cfg.quant_group,
                .mode = @tagName(cfg.quant_mode),
            }, s) catch |e| {
                log.err("[breeze] {s} dequantize failed: {s}\n", .{ model_dir, @errorName(e) });
                return e;
            };
            log.info("[breeze] dequantized {d} tensors ({s} {d}-bit group {d})\n", .{ n, @tagName(cfg.quant_mode), cfg.quant_bits, cfg.quant_group });
        }

        var te = try Te.load(&cfg, &w, s, allocator);
        errdefer allocator.free(te.layers);
        te.table = try Te.loadTable(&cfg, &w, s, allocator);
        errdefer allocator.free(te.table);

        const n_cb: usize = @intCast(cfg.num_codebooks);
        const cbv: usize = @intCast(cfg.cbVocab());
        const lm_head = try ownF32Table(&w, s, "lm_head.weight", cb_lm, cfg.b_hidden);
        errdefer _ = mlx.mlx_array_free(lm_head);
        const heads = try allocator.alloc(mlx.mlx_array, n_cb - 1);
        errdefer allocator.free(heads);
        @memset(heads, null_arr);
        errdefer {
            for (heads) |h| _ = mlx.mlx_array_free(h);
        }
        {
            const key = "depth_decoder.codebooks_head.weight";
            const arr = w.get(key) orelse return error.MissingBreezeWeight;
            const shp = mlx.getShape(arr);
            if (shp.len != 3 or @as(usize, @intCast(shp[0])) != n_cb - 1 or
                (@as(usize, @intCast(shp[1])) != cbv and @as(usize, @intCast(shp[2])) != cbv))
            {
                log.err("[breeze] {s} is {any}, the config asks for {d} heads over a vocab of {d}\n", .{ key, shp, n_cb - 1, cbv });
                return error.BadPackConfig;
            }
            const table = if (@as(usize, @intCast(shp[1])) != cbv)
                try transpose(arr, &[_]c_int{ 0, 2, 1 }, s)
            else
                arr;
            defer {
                if (table.ctx != arr.ctx) _ = mlx.mlx_array_free(table);
            }
            const strides = [_]c_int{ 1, 1, 1 };
            for (heads, 0..) |*h, i| {
                const stop = [_]c_int{ @intCast(i + 1), @intCast(cbv), @intCast(cfg.d_hidden) };
                var view = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(view);
                try mlx.check(mlx.mlx_slice(&view, table, &.{ @intCast(i), 0, 0 }, 3, &stop, 3, &strides, 3, s));
                var f = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(f);
                try mlx.check(mlx.mlx_astype(&f, view, .float32, s));
                h.* = try reshape(f, &[_]c_int{ @intCast(cbv), @intCast(cfg.d_hidden) }, s);
                try mlx.check(mlx.mlx_array_eval(h.*));
            }
        }

        const audio_table = try allocator.alloc(f32, n_cb * cbv * cfg.b_hidden);
        errdefer allocator.free(audio_table);
        try readTable(s, &w, "depth_decoder.model.embed_tokens.weight", audio_table, n_cb * cbv, cfg.b_hidden);

        if (linears != .mxfp4) {
            b_layers = try loadQLayers("backbone_model.layers.{d}.", &w, allocator, s, b_dims, linears);
            d_layers = try loadQLayers("depth_decoder.model.layers.{d}.", &w, allocator, s, d_dims, linears);
        }
        self.* = .{
            .alloc = allocator,
            .stream = s,
            .cfg = cfg,
            .tok = try tokenizer_mod.loadTokenizer(io, allocator, model_dir),
            .te = te,
            .te_proj = undefined,
            .model_dir = try allocator.dupe(u8, model_dir),
            .io = io,
            .mimi = null,
            .b_layers = b_layers,
            .b_norm = try ownF16(&w, s, "backbone_model.norm.weight"),
            .d_layers = d_layers,
            .d_norm = try ownF16(&w, s, "depth_decoder.model.norm.weight"),
            .d_proj = try ownF32Table(&w, s, "depth_decoder.model.inputs_embeds_projector.weight", cfg.d_hidden, cfg.b_hidden),
            .lm_head = lm_head,
            .heads = heads,
            .audio_table = audio_table,
            .codec = blk: {
                const tok_dir = try std.fmt.allocPrint(allocator, "{s}/audio_tokenizer", .{model_dir});
                defer allocator.free(tok_dir);
                break :blk try tts.loadCodecDecoderFrom(io, allocator, s, tok_dir);
            },
            .scratch = try allocator.alloc(f32, cb_lm),
            .order = try allocator.alloc(usize, cb_lm),
            .hist_seen = try allocator.alloc(bool, cb_lm),
            .bkv_len = 0,
            .bkv = try allocator.alloc(KV, cfg.b_layers),
            .dkv = try allocator.alloc(KV, cfg.d_layers),
        };
        @memset(self.bkv, .{});
        @memset(self.dkv, .{});
        errdefer {
            allocator.free(self.scratch);
            allocator.free(self.order);
            allocator.free(self.hist_seen);
        }
        self.te_proj = try ownT16(&w, s, "text_encoder_proj.weight");
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const a = self.alloc;
        self.tok.deinit();
        self.codec.deinit();
        kvReset(self.bkv);
        kvReset(self.dkv);
        a.free(self.bkv);
        a.free(self.dkv);
        a.free(self.te.table);
        for (self.te.layers) |*l| l.freeHandles();
        a.free(self.te.layers);
        for (self.b_layers) |*l| l.freeHandles();
        a.free(self.b_layers);
        for (self.d_layers) |*l| l.freeHandles();
        a.free(self.d_layers);
        _ = mlx.mlx_array_free(self.b_norm);
        _ = mlx.mlx_array_free(self.d_norm);
        _ = mlx.mlx_array_free(self.d_proj);
        _ = mlx.mlx_array_free(self.te_proj);
        _ = mlx.mlx_array_free(self.lm_head);
        for (self.heads) |h| _ = mlx.mlx_array_free(h);
        a.free(self.heads);
        a.free(self.hist_seen);
        a.free(self.audio_table);
        if (self.mimi) |m| {
            m.deinit();
            a.destroy(m);
        }
        a.free(self.model_dir);
        a.free(self.scratch);
        a.free(self.order);
        a.destroy(self);
    }

    pub fn sampleRate(self: *const Engine) u32 {
        return self.codec.cfg.sampling_rate;
    }

    fn enc(self: *Engine, out: *std.ArrayList(u32), text: []const u8) !void {
        const ids = try self.tok.encode(self.alloc, text);
        defer self.alloc.free(ids);
        try out.appendSlice(self.alloc, ids);
    }

    /// Streaming synthesis. Each emitted chunk is prefix-exact with the final causal decode, which means
    /// that decoding a chunk gives the same PCM as the matching prefix of the final decode. The PCM leaves
    /// through `st.emit`.
    pub fn synthesizeStream(
        self: *Engine,
        allocator: std.mem.Allocator,
        req: Request,
        st: StreamSpec,
    ) !void {
        if (req.text.len == 0) return error.EmptyText;
        const clone = req.ref_audio != null;
        if (clone and (req.ref_text == null or req.ref_text.?.len == 0)) return error.CloneMissingRefText;
        var rng = Rng.init(req.seed orelse 42);

        const bos: u32 = self.cfg.bos_token_id;
        var seg1: std.ArrayList(u32) = .empty;
        defer seg1.deinit(allocator);
        var seg2: std.ArrayList(u32) = .empty;
        defer seg2.deinit(allocator);
        try seg1.append(allocator, bos);
        if (req.voice) |v| {
            if (!voiceSlotValid(v)) return error.UnknownVoice;
            try seg1.append(allocator, self.cfg.speaker_base + @as(u32, v[1] - '0'));
        }
        if (clone) {
            try self.enc(&seg1, req.ref_text.?);
            // Every text segment is encoded with its own BOS, because the reference tokenizer applies
            // add_special_tokens=True per segment. So the target-text segment must open with BOS too.
            try seg2.append(allocator, bos);
            if (req.voice) |v| {
                if (!voiceSlotValid(v)) return error.UnknownVoice;
                try seg2.append(allocator, self.cfg.speaker_base + @as(u32, v[1] - '0'));
            }
            if (req.instruction) |ins| {
                try seg2.append(allocator, self.cfg.ins_bos_id);
                try self.enc(&seg2, ins);
                try seg2.append(allocator, self.cfg.ins_eos_id);
            }
        } else {
            if (req.instruction) |ins| {
                try seg1.append(allocator, self.cfg.ins_bos_id);
                try self.enc(&seg1, ins);
                try seg1.append(allocator, self.cfg.ins_eos_id);
            }
        }

        var ref_frames: std.ArrayList([]u32) = .empty;
        defer for (ref_frames.items) |f| allocator.free(f);
        if (clone) {
            const d = req.ref_audio.?;
            if (d.channels == 0 or d.channels > 2) return error.UnsupportedRefRate;
            const downmixed: ?[]f32 = if (d.channels == 2) blk: {
                const m = try allocator.alloc(f32, d.pcm.len / 2);
                for (0..m.len) |i| m[i] = (d.pcm[i * 2] + d.pcm[i * 2 + 1]) / 2;
                break :blk m;
            } else null;
            defer if (downmixed) |m| allocator.free(m);
            var pcm = downmixed orelse d.pcm;
            var resampled: ?[]f32 = null;
            defer if (resampled) |r| allocator.free(r);
            if (d.sample_rate != self.sampleRate()) {
                if (d.sample_rate != 16000) return error.UnsupportedRefRate;
                resampled = try wav_mod.resampleLinear(allocator, pcm, 1, d.sample_rate, self.sampleRate());
                pcm = resampled.?;
            }
            if (self.mimi == null) {
                const tok_dir = try std.fs.path.join(allocator, &.{ self.model_dir, "audio_tokenizer" });
                defer allocator.free(tok_dir);
                const enc2 = try allocator.create(tts.MimiEncoder);
                errdefer allocator.destroy(enc2);
                enc2.* = try tts.loadMimiEncoder(self.io, allocator, self.stream, tok_dir);
                self.mimi = enc2;
            }
            const fr = try self.mimi.?.encodeSamples(pcm);
            defer allocator.free(fr);
            for (fr) |f| try ref_frames.append(allocator, f);
        }

        const trimmed = std.mem.trim(u8, req.text, " \t\r\n");
        if (trimmed.len == 0) return error.EmptyText;

        var seg_texts: std.ArrayList([]const u8) = .empty;
        defer {
            for (seg_texts.items) |s| allocator.free(s);
            seg_texts.deinit(allocator);
        }
        const overhead = seg1.items.len +
            (if (clone) seg2.items.len + ref_frames.items.len + 1 else 0);
        var whole_toks: std.ArrayList(u32) = .empty;
        defer whole_toks.deinit(allocator);
        try self.enc(&whole_toks, trimmed);
        if (segmentFits(overhead, whole_toks.items.len, speakUnits(trimmed), self.cfg.max_seq, self.cfg.max_frames)) {
            try seg_texts.append(allocator, try allocator.dupe(u8, trimmed));
        } else {
            var sentences: std.ArrayList([]const u8) = .empty;
            defer sentences.deinit(allocator);
            try splitSentences(allocator, trimmed, &sentences);
            var pack: std.ArrayList(u32) = .empty;
            defer pack.deinit(allocator);
            var p_start: usize = 0;
            var p_toks: usize = 0;
            var p_units: usize = 0;
            for (sentences.items, 0..) |sent, si| {
                pack.clearRetainingCapacity();
                try self.enc(&pack, sent);
                const s_units = speakUnits(sent);
                if (si > p_start and !segmentFits(overhead, p_toks + pack.items.len, p_units + s_units, self.cfg.max_seq, self.cfg.max_frames)) {
                    try seg_texts.append(allocator, try std.mem.join(allocator, " ", sentences.items[p_start..si]));
                    p_start = si;
                    p_toks = 0;
                    p_units = 0;
                }
                p_toks += pack.items.len;
                p_units += s_units;
            }
            try seg_texts.append(allocator, try std.mem.join(allocator, " ", sentences.items[p_start..]));
        }

        const bh: usize = self.cfg.b_hidden;
        const dh: usize = self.cfg.d_hidden;
        const th: usize = self.cfg.te_hidden;
        const n_cb: usize = @intCast(self.cfg.num_codebooks);
        const cbv: usize = @intCast(self.cfg.cbVocab());
        const cb_lm: usize = @intCast(self.cfg.lmHeadRows());
        const stride: usize = @intCast(self.cfg.audio_vocab_size);
        const cb_eos: u32 = self.cfg.lmEosRow();
        const max_seq: usize = @intCast(self.cfg.max_seq);
        const max_code = self.cfg.codebook_size;

        var frames: std.ArrayListUnmanaged(u32) = .empty;
        defer frames.deinit(allocator);
        var hist: std.ArrayList(u32) = .empty;
        defer hist.deinit(allocator);

        const emb_row = allocator.alloc(f32, bh) catch return error.OutOfMemory;
        defer allocator.free(emb_row);
        const logits = allocator.alloc(f32, cb_lm) catch return error.OutOfMemory;
        defer allocator.free(logits);
        const frame_row: [cfg_mod.frame_codebooks]u32 = @splat(0);

        var seg_i: usize = 0;
        while (seg_i < seg_texts.items.len) : (seg_i += 1) {
            const seg_text = seg_texts.items[seg_i];

            var toks: std.ArrayList(u32) = .empty;
            defer toks.deinit(allocator);
            try self.enc(&toks, seg_text);

            var s1: std.ArrayList(u32) = .empty;
            defer s1.deinit(allocator);
            var s2: std.ArrayList(u32) = .empty;
            defer s2.deinit(allocator);
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(allocator);
            try s1.appendSlice(allocator, seg1.items);
            if (clone) {
                try s2.appendSlice(allocator, seg2.items);
                try s2.appendSlice(allocator, toks.items);
                try ids.appendSlice(allocator, s1.items);
                for (0..ref_frames.items.len) |_| try ids.append(allocator, self.cfg.audio_token_id);
                try ids.append(allocator, self.cfg.audio_eos_prompt_id);
                try ids.appendSlice(allocator, s2.items);
            } else {
                try s1.appendSlice(allocator, toks.items);
                try ids.appendSlice(allocator, s1.items);
            }

            const text_len = ids.items.len;
            const ceiling = segmentCeiling(frames.items.len / n_cb, estimateFrames(speakUnits(seg_text), req.max_frames, self.cfg.max_frames), @min(req.max_frames orelse self.cfg.max_frames, self.cfg.max_frames));
            if (ceiling == 0) break;
            var frames_cap: usize = ceiling;
            if (text_len < max_seq and frames_cap > max_seq - text_len)
                frames_cap = max_seq - text_len;
            const total = text_len + frames_cap;
            if (total > max_seq) return error.PromptTooLongForFrameBudget;

            var cond = allocator.alloc(f32, @max(s1.items.len, s2.items.len) * th) catch return error.OutOfMemory;
            defer allocator.free(cond);
            var stream = allocator.alloc(f32, total * bh) catch return error.OutOfMemory;
            defer allocator.free(stream);
            @memset(stream, 0);
            {
                const wt = allocator.alloc(f32, th * bh) catch return error.OutOfMemory;
                defer allocator.free(wt);
                try evalHost(self.stream, self.te_proj, wt);
                var row: usize = 0;
                try teCond(allocator, self.stream, &self.te, s1.items, cond[0 .. s1.items.len * th]);
                row = projectTeRows(cond[0 .. s1.items.len * th], wt, s1.items.len, th, bh, stream, row);
                if (clone) {
                    for (ref_frames.items) |f| {
                        frameEmbed(self.audio_table, bh, stride, f, max_code, emb_row);
                        @memcpy(stream[row * bh ..][0..bh], emb_row);
                        row += 1;
                    }
                    frameEmbed(self.audio_table, bh, stride, &frame_row, max_code, emb_row);
                    @memcpy(stream[row * bh ..][0..bh], emb_row);
                    row += 1;
                    try teCond(allocator, self.stream, &self.te, s2.items, cond[0 .. s2.items.len * th]);
                    row = projectTeRows(cond[0 .. s2.items.len * th], wt, s2.items.len, th, bh, stream, row);
                }
            }

            kvReset(self.bkv);
            var frame_i: usize = 0;
            while (frame_i < frames_cap) : (frame_i += 1) {
                if (st.cancel) |cb| {
                    if (st.cancel_user) |u| {
                        if (cb(u)) return error.Cancelled;
                    }
                }
                const hn = if (frame_i == 0) blk: {
                    const h = try qwenForward(self.stream, self.b_layers, self.b_norm, stream[0 .. text_len * bh], text_len, bh, self.bkv);
                    self.bkv_len = text_len;
                    break :blk h;
                } else blk: {
                    const x = try hostRow16(self.stream, stream[(text_len + frame_i - 1) * bh ..][0..bh], bh);
                    const h = try qwenStep(self.stream, self.b_layers, self.b_norm, x, @intCast(self.bkv_len), self.bkv, false);
                    self.bkv_len += 1;
                    break :blk h;
                };
                defer _ = mlx.mlx_array_free(hn);
                const sampler = FrameSampler{ .rng = &rng, .eng = self, .hist = hist.items, .max_code = max_code, .cbv = cbv, .probe = st.probe };
                try headRow(self.stream, self.lm_head, hn, bh, logits);
                var frame: [cfg_mod.frame_codebooks]u32 = undefined;
                frame[0] = sampler.take(0, logits[0..cb_lm]);
                if (frame[0] == cb_eos) {
                    break;
                }

                const h_col = try colF32(self.stream, hn, bh);
                const r0 = try projectedRow(self.stream, self.d_proj, h_col);
                _ = mlx.mlx_array_free(h_col);
                @memcpy(emb_row, self.audio_table[@as(usize, @min(frame[0], @as(u32, @intCast(cbv - 1)))) * bh ..][0..bh]);
                const e0 = borrowedF32(emb_row, &[_]c_int{ @intCast(bh), 1 });
                const r1 = try projectedRow(self.stream, self.d_proj, e0);
                _ = mlx.mlx_array_free(e0);
                const x2 = try concat2(self.stream, r0, r1, 1);
                _ = mlx.mlx_array_free(r0);
                _ = mlx.mlx_array_free(r1);
                const hp = try qwenForward16(self.stream, self.d_layers, self.d_norm, x2, 2, self.dkv);
                try headRow(self.stream, self.heads[0], hp, dh, logits[0..cbv]);
                _ = mlx.mlx_array_free(hp);
                frame[1] = sampler.take(1, logits[0..cbv]);
                var cb: usize = 2;
                while (cb < n_cb) : (cb += 1) {
                    const code = frame[cb - 1];
                    @memcpy(emb_row, self.audio_table[(@as(usize, cb - 1) * stride + @as(usize, @min(code, @as(u32, @intCast(cbv - 1))))) * bh ..][0..bh]);
                    const e = borrowedF32(emb_row, &[_]c_int{ @intCast(bh), 1 });
                    const x = try projectedRow(self.stream, self.d_proj, e);
                    _ = mlx.mlx_array_free(e);
                    const h = try qwenStep(self.stream, self.d_layers, self.d_norm, x, depthStepPos(cb), self.dkv, false);
                    try headRow(self.stream, self.heads[cb - 1], h, dh, logits[0..cbv]);
                    _ = mlx.mlx_array_free(h);
                    frame[cb] = sampler.take(cb, logits[0..cbv]);
                }
                kvReset(self.dkv);
                if (frame_i % 4 == 3) {
                    _ = mlx.mlx_clear_cache();
                }
                try hist.append(allocator, frame[0]);
                frameEmbed(self.audio_table, bh, stride, &frame, max_code, emb_row);
                @memcpy(stream[(text_len + frame_i) * bh ..][0..bh], emb_row);
                try frames.appendSlice(allocator, &frame);
                const n = frames.items.len / n_cb;
                const k = st.chunk_frames;
                if (k > 0 and n % k == 0) try decodeRange(&self.codec, allocator, frames.items, n, n - k, n_cb, st);
            }
        }

        const n = frames.items.len / n_cb;
        if (n == 0) return error.NoFramesEmitted;

        const k = st.chunk_frames;
        const rem = if (k == 0) n else n % k;
        if (rem > 0) try decodeRange(&self.codec, allocator, frames.items, n, n - rem, n_cb, st);
    }
};

fn frameEmbed(table: []const f32, width: usize, stride: usize, codes: []const u32, max_code: u32, out: []f32) void {
    @memset(out, 0);
    for (codes, 0..) |code, cb| {
        const c = @min(code, max_code);
        const row = table[(@as(usize, cb) * stride + @as(usize, c)) * width ..][0..width];
        for (out, row) |*o, rv| o.* += rv;
    }
}

/// `out[o] = Σ_i x[i] · w[o·in + i]`, with `w` the host f32 read of an `ownT16` weight. Its raw buffer
/// is in base [out, in] order.
inline fn projHost(x: []const f32, w: []const f32, in: usize, out_ch: usize, out: []f32) void {
    for (0..out_ch) |o| {
        var acc: f32 = 0;
        var i: usize = 0;
        while (i < in) : (i += 1) acc += x[i] * w[o * in + i];
        out[o] = acc;
    }
}

const Linears = enum { dense, affine8, mxfp4 };

const linear_names = [_][]const u8{
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
};

const LayerDims = struct {
    count: usize,
    qk_norm: bool = false,
    head_dim: usize,
    eps: f32,
    theta: f64,
};

fn layerKey(buf: *[256]u8, comptime fmt: []const u8, p: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, fmt, .{p}) catch unreachable;
}

fn loadQLayers(comptime prefix_fmt: []const u8, w: *const Weights, alloc: std.mem.Allocator, s: S, d: LayerDims, linears: Linears) ![]QLayer {
    const layers = try alloc.alloc(QLayer, d.count);
    errdefer alloc.free(layers);
    for (layers, 0..) |*L, i| {
        errdefer {
            for (layers[0..i]) |*done| done.freeHandles();
        }
        const p = try std.fmt.allocPrint(alloc, prefix_fmt, .{i});
        defer alloc.free(p);
        var k: [256]u8 = undefined;
        const per: usize = if (linears == .mxfp4) 8 else 1;
        var a: [linear_names.len]mlx.mlx_array = undefined;
        var sc: [linear_names.len]mlx.mlx_array = @splat(null_arr);
        for (linear_names, 0..) |name, j| a[j] = try weightOf(w, std.fmt.bufPrint(&k, "{s}{s}.weight", .{ p, name }) catch unreachable);
        const in_dim: usize = @as(usize, @intCast(mlx.getShape(a[0])[1])) * per;
        const q_dim: usize = @intCast(mlx.getShape(a[0])[0]);
        const kv_dim: usize = @intCast(mlx.getShape(a[1])[0]);
        const ffn: usize = @intCast(mlx.getShape(a[4])[0]);
        if (@as(usize, @intCast(mlx.getShape(a[2])[0])) != kv_dim or @as(usize, @intCast(mlx.getShape(a[5])[0])) != ffn) {
            log.err("[breeze] layer {s}: k/v widths {d}/{d}, gate/up {d}/{d}; each pair must match\n", .{ p, kv_dim, mlx.getShape(a[2])[0], ffn, mlx.getShape(a[5])[0] });
            return error.BadPackConfig;
        }
        // A 4-bit weight reads a group of 32 inputs by one 8-bit exponent.
        if (linears == .mxfp4) {
            for (linear_names, 0..) |name, j| {
                sc[j] = try weightOf(w, std.fmt.bufPrint(&k, "{s}{s}.scales", .{ p, name }) catch unreachable);
                const ws = mlx.getShape(a[j]);
                const ss = mlx.getShape(sc[j]);
                const shaped = ws.len == 2 and ss.len == 2 and @rem(ws[1], 4) == 0 and ss[0] == ws[0] and ss[1] * 4 == ws[1] and
                    mlx.mlx_array_dtype(a[j]) == .uint32 and mlx.mlx_array_dtype(sc[j]) == .uint8;
                if (!shaped) {
                    log.err("[breeze] layer {s}{s}: weight {any} with scales {any}; a 4-bit mxfp4 linear is [out, in / 8] u32 beside [out, in / 32] u8\n", .{ p, name, ws, ss });
                    return error.BadPackConfig;
                }
            }
        }
        if (linears == .affine8 and (in_dim % q8_group != 0 or q_dim % q8_group != 0 or ffn % q8_group != 0)) {
            log.err("[breeze] layer {s}: widths in {d}, q {d}, ffn {d}; an 8-bit weight needs each a multiple of {d}\n", .{ p, in_dim, q_dim, ffn, q8_group });
            return error.BadPackConfig;
        }
        // Without qk-norm, q is stacked over k and v in kv_dim-wide slices, so a step needs one matmul
        // and one RoPE. With qk-norm, the sdk's fused kernel takes q and k apart, so only k and v stack.
        const one_matmul = !d.qk_norm and q_dim % kv_dim == 0;
        const in_c: c_int = @intCast(in_dim);
        const kv_c: c_int = @intCast(kv_dim);
        const ffn_c: c_int = @intCast(ffn);
        var q: Weight = .none;
        var kv: Weight = .none;
        var qkv: Weight = .none;
        var o: Weight = .none;
        var gu: Weight = .none;
        var down: Weight = .none;
        errdefer {
            inline for (.{ &q, &kv, &qkv, &o, &gu, &down }) |hw| hw.free();
        }
        switch (linears) {
            .mxfp4 => {
                if (one_matmul) {
                    const rows: c_int = @intCast(@divExact(q_dim, kv_dim));
                    const qw = try reshape(a[0], &.{ rows, kv_c, @intCast(in_dim / 8) }, s);
                    defer _ = mlx.mlx_array_free(qw);
                    const qs = try reshape(sc[0], &.{ rows, kv_c, @intCast(in_dim / 32) }, s);
                    defer _ = mlx.mlx_array_free(qs);
                    qkv = .{ .quant = try fusePacked(s, &.{ qw, a[1], a[2] }, &.{ qs, sc[1], sc[2] }) };
                } else {
                    q = .{ .quant = try fusePacked(s, &.{a[0]}, &.{sc[0]}) };
                    kv = .{ .quant = try fusePacked(s, &.{ a[1], a[2] }, &.{ sc[1], sc[2] }) };
                }
                o = .{ .quant = try fusePacked(s, &.{a[3]}, &.{sc[3]}) };
                gu = .{ .quant = try fusePacked(s, &.{ a[4], a[5] }, &.{ sc[4], sc[5] }) };
                down = .{ .quant = try fusePacked(s, &.{a[6]}, &.{sc[6]}) };
            },
            .affine8 => {
                if (one_matmul) {
                    const q3 = try reshape(a[0], &.{ @intCast(@divExact(q_dim, kv_dim)), kv_c, in_c }, s);
                    defer _ = mlx.mlx_array_free(q3);
                    qkv = .{ .quant = try quantize8(s, &.{ q3, a[1], a[2] }) };
                } else {
                    q = .{ .quant = try quantize8(s, &.{a[0]}) };
                    kv = .{ .quant = try quantize8(s, &.{ a[1], a[2] }) };
                }
                o = .{ .quant = try quantize8(s, &.{a[3]}) };
                gu = .{ .quant = try quantize8(s, &.{ a[4], a[5] }) };
                down = .{ .quant = try quantize8(s, &.{a[6]}) };
            },
            .dense => {
                if (one_matmul) {
                    const q_t = try t16(a[0], s);
                    const q3 = try reshape(q_t, &.{ in_c, @intCast(@divExact(q_dim, kv_dim)), kv_c }, s);
                    _ = mlx.mlx_array_free(q_t);
                    defer _ = mlx.mlx_array_free(q3);
                    qkv = .{ .dense = try stackWeights(s, &.{ try transpose(q3, &.{ 1, 0, 2 }, s), try t16(a[1], s), try t16(a[2], s) }, in_c, kv_c) };
                } else {
                    q = .{ .dense = try t16(a[0], s) };
                    kv = .{ .dense = try stackWeights(s, &.{ try t16(a[1], s), try t16(a[2], s) }, in_c, kv_c) };
                }
                o = .{ .dense = try t16(a[3], s) };
                gu = .{ .dense = try stackWeights(s, &.{ try t16(a[4], s), try t16(a[5], s) }, in_c, ffn_c) };
                down = .{ .dense = try t16(a[6], s) };
            },
        }
        L.* = .{
            .head_dim = d.head_dim,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .eps = d.eps,
            .theta = d.theta,
            .q = q,
            .kv = kv,
            .qkv = qkv,
            .o = o,
            .qn = if (d.qk_norm) try ownF16(w, s, layerKey(&k, "{s}self_attn.q_norm.weight", p)) else null_arr,
            .kn = if (d.qk_norm) try ownF16(w, s, layerKey(&k, "{s}self_attn.k_norm.weight", p)) else null_arr,
            .gu = gu,
            .down = down,
            .in_ln = try ownF16(w, s, layerKey(&k, "{s}input_layernorm.weight", p)),
            .post_ln = try ownF16(w, s, layerKey(&k, "{s}post_attention_layernorm.weight", p)),
            .pre_ff = null_arr,
            .eps_arr = mlx.mlx_array_new_float(d.eps),
        };
    }
    return layers;
}

fn stackWeights(s: S, parts: []const mlx.mlx_array, in: c_int, n: c_int) !mlx.mlx_array {
    const out = if (parts.len == 1) try reshape(parts[0], &.{ 1, in, n }, s) else try stackParts(s, parts);
    for (parts) |p| _ = mlx.mlx_array_free(p);
    return out;
}

fn stackParts(s: S, parts: []const mlx.mlx_array) !mlx.mlx_array {
    if (parts.len == 1) return parts[0];
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (parts) |p| {
        const shp = mlx.getShape(p);
        const grouped = shp.len == 3;
        const v = if (grouped) p else try reshape(p, &.{ 1, shp[0], shp[1] }, s);
        defer if (!grouped) {
            _ = mlx.mlx_array_free(v);
        };
        try mlx.check(mlx.mlx_vector_array_append_value(vec, v));
    }
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    try evalChecked(out);
    return out;
}

fn ownRef(s: S, a: mlx.mlx_array) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_astype(&r, a, mlx.mlx_array_dtype(a), s));
    return r;
}

fn quantize8(s: S, parts: []const mlx.mlx_array) !QW {
    const stacked = try stackParts(s, parts);
    defer if (parts.len > 1) {
        _ = mlx.mlx_array_free(stacked);
    };
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, stacked, .bfloat16, s));
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, bf, mlx.mlx_optional_int.some(q8_group), mlx.mlx_optional_int.some(8), "affine", .{ .ctx = null }, s));
    var out = QW{};
    errdefer {
        inline for (.{ out.w, out.scales, out.biases }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.w, qv, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.scales, qv, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.biases, qv, 2));
    const ev = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ev);
    for ([_]mlx.mlx_array{ out.w, out.scales, out.biases }) |x| try mlx.check(mlx.mlx_vector_array_append_value(ev, x));
    if (mlx.mlx_eval(ev) != 0) return error.MlxError;
    return out;
}

fn fusePacked(s: S, ws: []const mlx.mlx_array, scales: []const mlx.mlx_array) !QW {
    var out = QW{ .bits = 4, .group = 32, .mode = "mxfp4" };
    errdefer {
        inline for (.{ out.w, out.scales }) |x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x);
        }
    }
    if (ws.len == 1) {
        const w = try ownRef(s, ws[0]);
        errdefer _ = mlx.mlx_array_free(w);
        out.scales = try ownRef(s, scales[0]);
        out.w = w;
    } else {
        out.w = try stackParts(s, ws);
        out.scales = try stackParts(s, scales);
    }
    return out;
}

fn freeLayers(alloc: std.mem.Allocator, layers: []QLayer) void {
    for (layers) |*L| L.freeHandles();
    alloc.free(layers);
}

test "voice slot validation" {
    try std.testing.expect(voiceSlotValid("S0"));
    try std.testing.expect(voiceSlotValid("s7"));
    try std.testing.expect(!voiceSlotValid("S10"));
    try std.testing.expect(!voiceSlotValid("S"));
    try std.testing.expect(!voiceSlotValid("V0"));
}

test "estimateFrames clamp" {
    const a = estimateFrames(300, null, 1500);
    try std.testing.expect(a > 0);
    try std.testing.expect(a <= 1500);
    const b = estimateFrames(300, 50, 1500);
    try std.testing.expectEqual(@as(u32, 50), @min(b, 50));
}

test "splitSentences latin, cjk, hard split" {
    var out: std.ArrayList([]const u8) = .empty;
    const al = std.testing.allocator;
    defer out.deinit(al);
    try splitSentences(al, "Hello there. How are you?   Fine! trailing tail", &out);
    try std.testing.expectEqual(@as(usize, 4), out.items.len);
    try std.testing.expectEqualStrings("Hello there.", out.items[0]);
    try std.testing.expectEqualStrings("How are you?", out.items[1]);
    try std.testing.expectEqualStrings("Fine!", out.items[2]);
    try std.testing.expectEqualStrings("trailing tail", out.items[3]);

    out.clearRetainingCapacity();
    try splitSentences(al, "今天天氣不錯。我們出去走走！", &out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualStrings("今天天氣不錯。", out.items[0]);
    try std.testing.expectEqualStrings("我們出去走走！", out.items[1]);

    out.clearRetainingCapacity();
    const big = comptime blk: {
        @setEvalBranchQuota(20000);
        var s: []const u8 = "";
        for (0..400) |_| s = s ++ "word ";
        break :blk s;
    };
    try splitSentences(al, big, &out);
    try std.testing.expect(out.items.len >= 2);
    for (out.items) |s| {
        try std.testing.expect(s.len > 0);
        try std.testing.expect(speakUnits(s) <= MAX_SENT_UNITS + 3);
    }
}

test "segmentFits window + cap" {
    try std.testing.expect(segmentFits(4, 300, 1178, 2048, 1500));
    try std.testing.expect(!segmentFits(4, 400, 2500, 2048, 1500));
    try std.testing.expect(!segmentFits(4, 2045, 1, 2048, 1500));
}

test "segmentCeiling counts every segment's frames" {
    try std.testing.expectEqual(@as(usize, 12), segmentCeiling(0, 12, 12));
    try std.testing.expectEqual(@as(usize, 2), segmentCeiling(10, 12, 12));
    try std.testing.expectEqual(@as(usize, 0), segmentCeiling(12, 12, 12));
    try std.testing.expectEqual(@as(usize, 5), segmentCeiling(40, 5, 100));
}

test "sampler deterministic + temp0 argmax" {
    const logits = [_]f32{ 0.1, 5.0, 0.2, 0.3 };
    var scratch: [4]f32 = undefined;
    var order: [4]usize = undefined;
    var seen: [4]bool = undefined;
    var r1 = Rng.init(7);
    var r2 = Rng.init(7);
    const g1 = sampleToken(&r1, &logits, .{ .t = 0 }, &scratch, &order, &seen, .{});
    try std.testing.expectEqual(@as(usize, 1), g1);
    var s2: [4]f32 = undefined;
    var o2: [4]usize = undefined;
    var seen2: [4]bool = undefined;
    const a = sampleToken(&r1, &logits, .{}, &scratch, &order, &seen, .{});
    const b = sampleToken(&r2, &logits, .{}, &s2, &o2, &seen2, .{});
    try std.testing.expectEqual(a, b);
}

test "sampler history penalty: the caller's seen rows, cleared on every call" {
    const logits = [_]f32{ 6.0, 1.0, 3.0 };
    var scratch: [3]f32 = undefined;
    var order: [3]usize = undefined;
    var r = Rng.init(1);
    var fresh: [3]bool = undefined;
    var stale = [_]bool{ true, true, true };
    const twice = SampleOpts{ .history = &.{ 0, 0 }, .rep = 2.0 };
    try std.testing.expectEqual(@as(usize, 0), sampleToken(&r, &logits, .{ .t = 0 }, &scratch, &order, &fresh, twice));
    try std.testing.expectEqual(@as(usize, 0), sampleToken(&r, &logits, .{ .t = 0 }, &scratch, &order, &stale, twice));
    try std.testing.expectEqual(@as(usize, 2), sampleToken(&r, &logits, .{ .t = 0 }, &scratch, &order, &fresh, .{ .history = &.{0}, .rep = 3.0 }));
}

test "projHost reads the weight in [out, in] order" {
    const x = [_]f32{ 10, 20, 30 };
    var out: [2]f32 = undefined;
    projHost(&x, &.{ 1, 2, 3, 4, 5, 6 }, 3, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 140, 320 }, &out);
    projHost(&x, &.{ 0, 0, 0, 0, 0, 1 }, 3, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0, 30 }, &out);
}

test "frameEmbed sums table rows" {
    const table = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 0, 0, 0, 10, 20, 30, 40, 50, 60, 70, 80 };
    var out = [_]f32{ 9, 9, 9, 9 };
    frameEmbed(&table, 4, 3, &.{ 1, 9 }, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 55, 66, 77, 88 }, &out);
}

test "breeze forward releases temporary device arrays" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const values: [32]f32 = @splat(1);
    const norm = borrowedF32(&values, &.{32});
    defer _ = mlx.mlx_array_free(norm);
    const weights: [3 * 32 * 32]f32 = @splat(0.01);
    const pair = borrowedF32(&weights, &.{ 2, 32, 32 });
    defer _ = mlx.mlx_array_free(pair);
    const q = borrowedF32(weights[0..1024], &.{ 32, 32 });
    defer _ = mlx.mlx_array_free(q);
    const triple = borrowedF32(weights[0 .. 3 * 32 * 32], &.{ 3, 32, 32 });
    defer _ = mlx.mlx_array_free(triple);
    const layouts = [_]QLayer{
        .{
            .head_dim = 32,
            .q_dim = 32,
            .kv_dim = 32,
            .eps = 1e-6,
            .theta = 10000,
            .q = .{ .dense = q },
            .kv = .{ .dense = pair },
            .o = .{ .dense = pair },
            .qn = null_arr,
            .kn = null_arr,
            .gu = .{ .dense = pair },
            .down = .{ .dense = pair },
            .in_ln = norm,
            .post_ln = norm,
            .pre_ff = null_arr,
        },
        .{
            .head_dim = 32,
            .q_dim = 32,
            .kv_dim = 32,
            .eps = 1e-6,
            .theta = 10000,
            .qkv = .{ .dense = triple },
            .o = .{ .dense = pair },
            .qn = null_arr,
            .kn = null_arr,
            .gu = .{ .dense = pair },
            .down = .{ .dense = pair },
            .in_ln = norm,
            .post_ln = norm,
            .pre_ff = null_arr,
        },
    };
    for (&layouts) |*layer| {
        for ([_]bool{ false, true }) |decode| {
            var before: usize = 0;
            for (0..33) |i| {
                if (decode) {
                    var kv = [_]KV{.{}};
                    defer {
                        if (kv[0].k.ctx != null) _ = mlx.mlx_array_free(kv[0].k);
                        if (kv[0].v.ctx != null) _ = mlx.mlx_array_free(kv[0].v);
                    }
                    const h = try qwenStep(s, &.{layer.*}, norm, try hostRow16(s, &values, 32), 0, &kv, true);
                    _ = mlx.mlx_array_free(h);
                } else {
                    const h = try qwenForward(s, &.{layer.*}, norm, &values, 1, 32, null);
                    _ = mlx.mlx_array_free(h);
                }
                try mlx.check(mlx.mlx_synchronize(s));
                if (i == 0) try mlx.check(mlx.mlx_get_active_memory(&before));
            }
            var after: usize = 0;
            try mlx.check(mlx.mlx_get_active_memory(&after));
            try std.testing.expectEqual(before, after);
        }
    }
}

test "a depth step at its codebook's position equals the full span's last row" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const hidden = 32;
    const kv_dim = 16;
    const ffn = 2 * hidden;
    const alloc = std.testing.allocator;
    const ones: [hidden]f32 = @splat(1);
    const norm = borrowedF32(&ones, &.{hidden});
    defer _ = mlx.mlx_array_free(norm);
    var w = Weights.init(alloc);
    defer w.deinit();
    var host = std.heap.ArenaAllocator.init(alloc);
    defer host.deinit();
    for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |name| {
        const key = try std.fmt.allocPrint(alloc, "layers.0.{s}.weight", .{name});
        try w.map.put(key, borrowedF32(&ones, &.{hidden}));
    }
    const Linear = struct { name: []const u8, out: usize, in: usize, gain: f32 = 1 };
    for ([_]Linear{
        .{ .name = "self_attn.q_proj.weight", .out = hidden, .in = hidden, .gain = 6 },
        .{ .name = "self_attn.k_proj.weight", .out = kv_dim, .in = hidden, .gain = 6 },
        .{ .name = "self_attn.v_proj.weight", .out = kv_dim, .in = hidden },
        .{ .name = "self_attn.o_proj.weight", .out = hidden, .in = hidden },
        .{ .name = "mlp.gate_proj.weight", .out = ffn, .in = hidden },
        .{ .name = "mlp.up_proj.weight", .out = ffn, .in = hidden },
        .{ .name = "mlp.down_proj.weight", .out = hidden, .in = ffn },
    }, 0..) |lin, j| {
        const vals = try host.allocator().alloc(f32, lin.out * lin.in);
        for (vals, 0..) |*v, i| v.* = twinWeight(i + 977 * j) * lin.gain;
        const key = try std.fmt.allocPrint(alloc, "layers.0.{s}", .{lin.name});
        try w.map.put(key, borrowedF32(vals, &.{ @intCast(lin.out), @intCast(lin.in) }));
    }
    const layers = try loadQLayers("layers.{d}.", &w, alloc, s, .{ .count = 1, .head_dim = kv_dim, .eps = 1e-6, .theta = 100 }, .dense);
    defer freeLayers(alloc, layers);
    const n = 4;
    var rows: [(n + 1) * hidden]f32 = undefined;
    for (&rows, 0..) |*v, i| v.* = twinActivation(i);
    var full: [hidden]f32 = undefined;
    {
        const last = try qwenForward(s, layers, norm, &rows, n + 1, hidden, null);
        defer _ = mlx.mlx_array_free(last);
        try evalHost(s, last, &full);
    }
    const cached = struct {
        fn last(stream: S, ls: []const QLayer, nm: mlx.mlx_array, rs: []const f32, count: usize, hid: usize, off: c_int) !mlx.mlx_array {
            std.debug.assert(ls.len == 1);
            var kv = [_]KV{.{}};
            defer kvReset(&kv);
            const first = try qwenForward(stream, ls, nm, rs[0 .. 2 * hid], 2, hid, &kv);
            _ = mlx.mlx_array_free(first);
            var h: mlx.mlx_array = undefined;
            for (2..count + 1) |cb| {
                const x = try hostRow16(stream, rs[cb * hid ..][0..hid], hid);
                h = try qwenStep(stream, ls, nm, x, depthStepPos(cb) + off, &kv, true);
            }
            return h;
        }
    }.last;
    const err = struct {
        fn of(x: []const f32, y: []const f32) f32 {
            var e: f32 = 0;
            for (x, y) |p, q| e = @max(e, @abs(p - q));
            return e;
        }
    }.of;
    var scale: f32 = 0;
    for (full) |v| scale = @max(scale, @abs(v));
    var rel: [4]f32 = undefined;
    for ([_]c_int{ -2, -1, 0, 1 }, 0..) |off, i| {
        const out = try cached(s, layers, norm, &rows, n, hidden, off);
        defer _ = mlx.mlx_array_free(out);
        var got: [hidden]f32 = undefined;
        try evalHost(s, out, &got);
        rel[i] = err(&full, &got) / scale;
        std.debug.print("\ndepth step shifted {d:>2} from its codebook's position: largest error {d:.7} of the largest activation\n", .{ off, rel[i] });
    }
    try std.testing.expect(rel[2] <= 0.0005);
    for ([_]usize{ 0, 1, 3 }) |i| try std.testing.expect(rel[i] >= 0.003);
}

fn twinWeight(i: usize) f32 {
    return @as(f32, @floatFromInt((i * 7919) % 2001)) / 5000 - 0.2;
}

fn twinActivation(i: usize) f32 {
    return @as(f32, @floatFromInt((i * 17 + i / 31 * 7) % 13)) / 6 - 1;
}

/// Each quantized twin's largest error against the dense layer, relative to the largest activation. The
/// measured error over these weights is 0.014 and 0.018 for 8-bit, and 0.39 and 0.40 for 4-bit.
const affine8_tol: f32 = 0.05;
const mxfp4_tol: f32 = 0.5;

test "a quantized pack's layer matches its dense twin in both layouts, and frees" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const alloc = std.testing.allocator;
    const hidden = 64;
    const ffn = 128;
    const head = 128;
    const q_dim = 2 * head;
    const kv_dim = head;
    var w = Weights.init(alloc);
    defer w.deinit();
    const ones: [hidden]f32 = @splat(1);
    const qk: [head]f32 = @splat(1);
    for ([_][]const u8{ "input_layernorm", "post_attention_layernorm" }) |name| {
        const key = try std.fmt.allocPrint(alloc, "layers.0.{s}.weight", .{name});
        try w.map.put(key, borrowedF32(&ones, &.{hidden}));
    }
    for ([_][]const u8{ "self_attn.q_norm", "self_attn.k_norm" }) |name| {
        const key = try std.fmt.allocPrint(alloc, "layers.0.{s}.weight", .{name});
        try w.map.put(key, borrowedF32(&qk, &.{head}));
    }
    var host = std.heap.ArenaAllocator.init(alloc);
    defer host.deinit();
    const Linear = struct { name: []const u8, out: usize, in: usize };
    for ([_]Linear{
        .{ .name = "self_attn.q_proj.weight", .out = q_dim, .in = hidden },
        .{ .name = "self_attn.k_proj.weight", .out = kv_dim, .in = hidden },
        .{ .name = "self_attn.v_proj.weight", .out = kv_dim, .in = hidden },
        .{ .name = "self_attn.o_proj.weight", .out = hidden, .in = q_dim },
        .{ .name = "mlp.gate_proj.weight", .out = ffn, .in = hidden },
        .{ .name = "mlp.up_proj.weight", .out = ffn, .in = hidden },
        .{ .name = "mlp.down_proj.weight", .out = hidden, .in = ffn },
    }) |lin| {
        const vals = try host.allocator().alloc(f32, lin.out * lin.in);
        for (vals, 0..) |*v, i| v.* = twinWeight(i);
        const key = try std.fmt.allocPrint(alloc, "layers.0.{s}", .{lin.name});
        try w.map.put(key, borrowedF32(vals, &.{ @intCast(lin.out), @intCast(lin.in) }));
    }
    var wq = Weights.init(alloc);
    defer wq.deinit();
    var wit = w.map.iterator();
    while (wit.next()) |e| {
        const key = e.key_ptr.*;
        const base = key[0 .. key.len - ".weight".len];
        var linear = false;
        for (linear_names) |name| {
            if (std.mem.endsWith(u8, base, name)) linear = true;
        }
        const wkey = try alloc.dupe(u8, key);
        if (!linear) {
            try wq.map.put(wkey, try ownRef(s, e.value_ptr.*));
            continue;
        }
        var bf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bf);
        try mlx.check(mlx.mlx_astype(&bf, e.value_ptr.*, .bfloat16, s));
        var qv = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(qv);
        try mlx.check(mlx.mlx_quantize(&qv, bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", .{ .ctx = null }, s));
        var qparts = [_]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
        for (&qparts, 0..) |*x, j| {
            try mlx.check(mlx.mlx_vector_array_get(x, qv, @intCast(j)));
        }
        for (qparts) |x| {
            try evalChecked(x);
        }
        const skey = try std.fmt.allocPrint(alloc, "{s}.scales", .{base});
        try wq.map.put(wkey, qparts[0]);
        try wq.map.put(skey, qparts[1]);
    }
    const norm = borrowedF32(&ones, &.{hidden});
    defer _ = mlx.mlx_array_free(norm);
    const n = 3;
    var x: [n * hidden]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = twinActivation(i);
    const Twin = struct {
        fn run(st: S, map: *const Weights, qmap: *const Weights, al: std.mem.Allocator, dims: LayerDims, linears: Linears, nrm: mlx.mlx_array, xin: []const f32, steps: usize, width: usize, out_a: []f32, out_b: []f32, tol: f32) !void {
            const dense = try loadQLayers("layers.{d}.", map, al, st, dims, .dense);
            defer freeLayers(al, dense);
            const quant = try loadQLayers("layers.{d}.", if (linears == .mxfp4) qmap else map, al, st, dims, linears);
            defer freeLayers(al, quant);
            try std.testing.expect(dense[0].o == .dense and quant[0].o == .quant);
            if (linears == .mxfp4) try fused(st, qmap, &quant[0], xin[0..width]);
            var before: usize = 0;
            for (0..2) |round| {
                if (round == 1) {
                    try mlx.check(mlx.mlx_synchronize(st));
                    try mlx.check(mlx.mlx_get_active_memory(&before));
                }
                const fd = try qwenForward(st, dense, nrm, xin, steps, width, null);
                defer _ = mlx.mlx_array_free(fd);
                const fq = try qwenForward(st, quant, nrm, xin, steps, width, null);
                defer _ = mlx.mlx_array_free(fq);
                try evalHost(st, fd, out_a);
                try evalHost(st, fq, out_b);
                try near(out_a, out_b, tol);
                {
                    var kvd = [_]KV{.{}};
                    var kvq = [_]KV{.{}};
                    defer for ([_]*KV{ &kvd[0], &kvq[0] }) |kv| {
                        if (kv.k.ctx != null) _ = mlx.mlx_array_free(kv.k);
                        if (kv.v.ctx != null) _ = mlx.mlx_array_free(kv.v);
                    };
                    for (0..steps) |pos| {
                        const row = xin[pos * width ..][0..width];
                        const hd = try qwenStep(st, dense, nrm, try hostRow16(st, row, width), @intCast(pos), &kvd, true);
                        defer _ = mlx.mlx_array_free(hd);
                        const hq = try qwenStep(st, quant, nrm, try hostRow16(st, row, width), @intCast(pos), &kvq, true);
                        defer _ = mlx.mlx_array_free(hq);
                        if (pos == steps - 1) {
                            try evalHost(st, hd, out_a);
                            try evalHost(st, hq, out_b);
                        }
                    }
                }
                try near(out_a, out_b, tol);
            }
            try mlx.check(mlx.mlx_synchronize(st));
            var after: usize = 0;
            try mlx.check(mlx.mlx_get_active_memory(&after));
            try std.testing.expectEqual(before, after);
        }

        fn fused(st: S, map: *const Weights, L: *const QLayer, row: []const f32) !void {
            const xin = borrowedF32(row, &.{ 1, 1, @intCast(row.len) });
            defer _ = mlx.mlx_array_free(xin);
            for ([_]*const Weight{ &L.gu, &L.qkv }) |fw| {
                if (fw.* == .none) continue;
                const names: []const []const u8 = if (fw == &L.qkv)
                    &.{ "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj" }
                else
                    &.{ "mlp.gate_proj", "mlp.up_proj" };
                var outs: [8]mlx.mlx_array = @splat(null_arr);
                var count: usize = 0;
                defer for (outs) |y| {
                    if (y.ctx != null) _ = mlx.mlx_array_free(y);
                };
                var k: [256]u8 = undefined;
                for (names) |name| {
                    const pw = map.get(layerKey(&k, "layers.0.{s}.weight", name)) orelse return error.MissingBreezeWeight;
                    const ps = map.get(layerKey(&k, "layers.0.{s}.scales", name)) orelse return error.MissingBreezeWeight;
                    const blocks: usize = if (fw == &L.qkv and std.mem.eql(u8, name, "self_attn.q_proj")) @divExact(L.q_dim, L.kv_dim) else 1;
                    const rows = if (blocks == 1) @as(usize, @intCast(mlx.getShape(pw)[0])) else L.kv_dim;
                    for (0..blocks) |b| {
                        const lo: c_int = @intCast(b * rows);
                        const hi: c_int = @intCast((b + 1) * rows);
                        var wv = mlx.mlx_array_new();
                        var sv = mlx.mlx_array_new();
                        const whole = std.math.maxInt(c_int);
                        try mlx.check(mlx.mlx_slice(&wv, pw, &.{ lo, 0 }, 2, &.{ hi, whole }, 2, &.{ 1, 1 }, 2, st));
                        try mlx.check(mlx.mlx_slice(&sv, ps, &.{ lo, 0 }, 2, &.{ hi, whole }, 2, &.{ 1, 1 }, 2, st));
                        const one = Weight{ .quant = .{ .w = wv, .scales = sv, .bits = 4, .group = 32, .mode = "mxfp4" } };
                        outs[count] = try one.proj(xin, st);
                        count += 1;
                        _ = mlx.mlx_array_free(wv);
                        _ = mlx.mlx_array_free(sv);
                    }
                }
                const ref = try stackParts(st, outs[0..count]);
                defer _ = mlx.mlx_array_free(ref);
                const got = try fw.proj(xin, st);
                defer _ = mlx.mlx_array_free(got);
                const total = count * @as(usize, @intCast(mlx.getShape(ref)[2]));
                var ra: [8 * 128]f32 = undefined;
                var rb: [8 * 128]f32 = undefined;
                try evalHost(st, ref, ra[0..total]);
                try evalHost(st, got, rb[0..total]);
                try std.testing.expectEqualSlices(f32, ra[0..total], rb[0..total]);
            }
        }

        fn near(xa: []const f32, xb: []const f32, tol: f32) !void {
            var top: f32 = 0;
            var diff: f32 = 0;
            for (xa, xb) |p, qq| {
                top = @max(top, @abs(p));
                diff = @max(diff, @abs(p - qq));
            }
            try std.testing.expect(diff <= tol * top);
        }
    };
    for ([_]LayerDims{
        .{ .count = 1, .head_dim = head, .eps = 1e-6, .theta = 10000 },
        .{ .count = 1, .qk_norm = true, .head_dim = head, .eps = 1e-6, .theta = 10000 },
    }) |d| {
        var a: [hidden]f32 = undefined;
        var b: [hidden]f32 = undefined;
        for ([_]struct { linears: Linears, tol: f32 }{
            .{ .linears = .affine8, .tol = affine8_tol },
            .{ .linears = .mxfp4, .tol = mxfp4_tol },
        }) |twin| {
            // The first run brings up whatever MLX keeps per kernel. A second run must give it all back.
            try Twin.run(s, &w, &wq, alloc, d, twin.linears, norm, &x, n, hidden, &a, &b, twin.tol);
            var start: usize = 0;
            try mlx.check(mlx.mlx_synchronize(s));
            try mlx.check(mlx.mlx_get_active_memory(&start));
            try Twin.run(s, &w, &wq, alloc, d, twin.linears, norm, &x, n, hidden, &a, &b, twin.tol);
            try mlx.check(mlx.mlx_synchronize(s));
            var freed: usize = 0;
            try mlx.check(mlx.mlx_get_active_memory(&freed));
            try std.testing.expectEqual(start, freed);
        }
    }
}

// Within one 16-bit step: on another length the kernels add in another order, which moves a sample
// by up to 1.1e-5. Without the context, the stack's left edge moves one by up to 0.65.
test "a ranged decode equals one decode of the whole table" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const dir = fixture("BREEZE_MODEL") orelse return error.SkipZigTest;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const alloc = std.testing.allocator;
    const tok_dir = try std.fmt.allocPrint(alloc, "{s}/audio_tokenizer", .{dir});
    defer alloc.free(tok_dir);
    var dec = try tts.loadCodecDecoderFrom(std.Io.Threaded.global_single_threaded.io(), alloc, s, tok_dir);
    defer dec.deinit();
    const n_cb = cfg_mod.frame_codebooks;
    const samples_per_frame = dec.samplesPerFrame();
    const Sink = struct {
        fn emit(user: *anyopaque, pcm: []const f32) void {
            const list: *std.ArrayList(f32) = @ptrCast(@alignCast(user));
            list.appendSlice(std.testing.allocator, pcm) catch @panic("OutOfMemory");
        }
    };
    var rng: u64 = 0x9E3779B97F4A7C15;
    for ([_]usize{ 5, 64, 142 }) |n| {
        const codes = try alloc.alloc(u32, n * n_cb);
        defer alloc.free(codes);
        for (codes) |*c| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            c.* = @intCast((rng >> 33) % 256);
        }
        const views = try alloc.alloc([]const u32, n);
        defer alloc.free(views);
        for (views, 0..) |*v, t| v.* = codes[t * n_cb ..][0..n_cb];
        const full = try dec.decodeSlice(views);
        defer alloc.free(full);
        _ = mlx.mlx_clear_cache();
        var got: std.ArrayList(f32) = .empty;
        defer got.deinit(alloc);
        const st = StreamSpec{ .emit = &Sink.emit, .emit_user = &got };
        for ([_]usize{ 0, 1, 7, 13, 40, 111 }) |first| {
            if (first >= n) continue;
            got.clearRetainingCapacity();
            try decodeRange(&dec, alloc, codes, n, first, n_cb, st);
            const want = full[first * samples_per_frame .. n * samples_per_frame];
            try std.testing.expectEqual(want.len, got.items.len);
            for (want, got.items) |x, y| try std.testing.expectApproxEqAbs(x, y, 1.0 / 32768.0);
        }
    }
}

test "live synthesize (BREEZE_MODEL)" {
    const dir = fixture("BREEZE_MODEL") orelse return error.SkipZigTest;
    const alloc = std.testing.allocator;
    var engine = try Engine.load(std.Io.Threaded.global_single_threaded.io(), alloc, mlx.mlx_default_gpu_stream_new(), dir);
    defer engine.deinit();
    var samples: usize = 0;
    const Count = struct {
        fn emit(user: *anyopaque, pcm: []const f32) void {
            const n: *usize = @ptrCast(@alignCast(user));
            n.* += pcm.len;
        }
    };
    const st = StreamSpec{ .emit = &Count.emit, .emit_user = &samples };
    try engine.synthesizeStream(alloc, .{ .text = "Hello world, this is Breeze speaking.", .voice = "S0", .seed = 1 }, st);
    try std.testing.expect(samples > 0);
}

const oracle_frame0_cb0: u32 = 259;

test "mimi encoder parity vs oracle (MIMI_ENCODE)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const tok_dir = fixture("MIMI_ENCODE") orelse return error.SkipZigTest;
    const wav_path = fixture("MIMI_WAV") orelse "fixtures/mimi_clip.wav";
    const oracle_path = fixture("MIMI_ORACLE") orelse "fixtures/mimi_codes.bin";

    const alloc = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();

    const wav_bytes = try tts.readBytes(io, alloc, wav_path, 1 << 30);
    defer alloc.free(wav_bytes);
    const d = try wav_mod.decode(alloc, wav_bytes);
    defer alloc.free(d.pcm);

    var enc = try tts.loadMimiEncoder(io, alloc, s, tok_dir);
    defer enc.deinit();
    const frames = try enc.encodeSamples(d.pcm);
    defer {
        for (frames) |f| alloc.free(f);
        alloc.free(frames);
    }

    const oracle = try tts.readBytes(io, alloc, oracle_path, 1 << 20);
    defer alloc.free(oracle);
    const n_frames = oracle.len / (16 * 2);
    try std.testing.expectEqual(n_frames, frames.len);
    // Frame 0 sits at the left-pad edge, where the accumulation order of torch and of MLX can flip a
    // near-tie codebook pick.
    var mism: usize = 0;
    for (frames, 0..) |row, t| {
        if (t == 0) continue;
        for (0..16) |q| {
            const ov = @as(u16, oracle[t * 32 + q * 2]) | (@as(u16, oracle[t * 32 + q * 2 + 1]) << 8);
            if (ov != row[q]) {
                mism += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 0), mism);
    try std.testing.expectEqual(oracle_frame0_cb0, frames[0][0]);
}

fn fixture(comptime name: [:0]const u8) ?[:0]const u8 {
    return if (std.c.getenv(name.ptr)) |v| std.mem.span(v) else null;
}

const ParityCase = struct { name: []const u8, req: Request };

fn parityCases(alloc: std.mem.Allocator, io: std.Io, ref_wav_path: []const u8) ![4]ParityCase {
    const ref = try wav_mod.decode(alloc, try tts.readBytes(io, alloc, ref_wav_path, 16 << 20));
    return .{
        .{ .name = "zh_short", .req = .{ .text = "今天天氣真好，我們一起去散步吧！", .voice = "S0", .seed = 42 } },
        .{ .name = "en_short", .req = .{ .text = "Hello world, this is Breeze speaking.", .voice = "S0", .seed = 1 } },
        .{ .name = "zh_long", .req = .{
            .text = "接下來的日子，願你所做的事情都順利，也願你有時間好好休息。有空的時候就去散步、看看書，生活不需要一直趕路。",
            .voice = "S3",
            .seed = 7,
        } },
        .{ .name = "zh_clone", .req = .{
            .text = "今天天氣真好，我們一起去散步吧！",
            .ref_audio = ref,
            .ref_text = "接下來的日子，願你所做的事情都順利，也願你有時間好好休息。",
            .seed = 42,
        } },
    };
}

const Trace = struct {
    alloc: std.mem.Allocator,
    codes: ?[]const u32 = null,
    pcm: std.ArrayListUnmanaged(f32) = .empty,
    tokens: std.ArrayListUnmanaged(u32) = .empty,
    logits: std.ArrayListUnmanaged(f32) = .empty,

    fn deinit(t: *Trace) void {
        t.pcm.deinit(t.alloc);
        t.tokens.deinit(t.alloc);
        t.logits.deinit(t.alloc);
    }

    fn emit(user: *anyopaque, pcm: []const f32) void {
        const t: *Trace = @ptrCast(@alignCast(user));
        t.pcm.appendSlice(t.alloc, pcm) catch @panic("out of memory");
    }

    fn observe(user: *anyopaque, cb: usize, logits: []const f32, token: u32) void {
        _ = cb;
        const t: *Trace = @ptrCast(@alignCast(user));
        t.tokens.append(t.alloc, token) catch @panic("out of memory");
        t.logits.appendSlice(t.alloc, logits) catch @panic("out of memory");
    }

    fn pick(user: *anyopaque, cb: usize, logits: []const f32) u32 {
        _ = cb;
        _ = logits;
        const t: *Trace = @ptrCast(@alignCast(user));
        return t.codes.?[t.tokens.items.len];
    }
};

fn paritySynth(e: *Engine, t: *Trace, req: Request) !void {
    const probe = Probe{ .user = t, .observe = &Trace.observe, .pick = if (t.codes != null) &Trace.pick else null };
    try e.synthesizeStream(t.alloc, req, .{ .emit = &Trace.emit, .emit_user = t, .probe = &probe });
}

fn parityPath(alloc: std.mem.Allocator, dir: []const u8, name: []const u8, ext: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "{s}/{s}{s}", .{ dir, name, ext });
}

fn writeNumbers(io: std.Io, path: []const u8, comptime T: type, items: []const T) !void {
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = std.mem.sliceAsBytes(items) });
}

fn readNumbers(io: std.Io, comptime T: type, alloc: std.mem.Allocator, path: []const u8) ![]T {
    const bytes = try tts.readBytes(io, alloc, path, 4 << 30);
    if (bytes.len % @sizeOf(T) != 0) return error.BadOracleFile;
    const out = try alloc.alloc(T, bytes.len / @sizeOf(T));
    for (out, 0..) |*v, i| v.* = @bitCast(bytes[i * @sizeOf(T) ..][0..@sizeOf(T)].*);
    return out;
}

const KlStep = struct { kl: f64, top: bool };

fn klStep(p: []const f32, q: []const f32, codes: usize, eos: ?usize, t: f32) KlStep {
    const at = struct {
        fn f(i: usize, n: usize, e: usize) usize {
            return if (i < n) i else e;
        }
    }.f;
    const n = codes + @intFromBool(eos != null);
    const e = eos orelse 0;
    var lp: [8192]f64 = undefined;
    var lq: [8192]f64 = undefined;
    var pm: f32 = -std.math.inf(f32);
    var qm: f32 = -std.math.inf(f32);
    var pi: usize = 0;
    var qi: usize = 0;
    for (0..n) |i| {
        const a = p[at(i, codes, e)] / t;
        const b = q[at(i, codes, e)] / t;
        if (a > pm) {
            pm = a;
            pi = i;
        }
        if (b > qm) {
            qm = b;
            qi = i;
        }
    }
    var sp: f64 = 0;
    var sq: f64 = 0;
    for (0..n) |i| {
        lp[i] = @exp(@as(f64, p[at(i, codes, e)] / t) - pm);
        lq[i] = @exp(@as(f64, q[at(i, codes, e)] / t) - qm);
        sp += lp[i];
        sq += lq[i];
    }
    var kl: f64 = 0;
    for (0..n) |i| {
        const pp = lp[i] / sp;
        if (pp > 0) kl += pp * (@log(pp) - @log(lq[i] / sq));
    }
    return .{ .kl = kl, .top = pi == qi };
}

const KlStats = struct {
    vals: std.ArrayListUnmanaged(f64) = .empty,
    top: usize = 0,

    fn add(self: *KlStats, alloc: std.mem.Allocator, s: KlStep) !void {
        try self.vals.append(alloc, s.kl);
        self.top += @intFromBool(s.top);
    }

    fn line(self: *KlStats, alloc: std.mem.Allocator) ![]u8 {
        const v = self.vals.items;
        std.mem.sort(f64, v, {}, std.sort.asc(f64));
        var sum: f64 = 0;
        for (v) |x| sum += x;
        return std.fmt.allocPrint(alloc, "KL mean {d:.5} p95 {d:.5} max {d:.5} nats, argmax agrees {d}/{d}", .{
            sum / @as(f64, @floatFromInt(v.len)), v[v.len * 95 / 100], v[v.len - 1], self.top, v.len,
        });
    }
};

test "live parity record (BREEZE_PARITY_RECORD)" {
    const dir = fixture("BREEZE_PARITY_RECORD") orelse return error.SkipZigTest;
    const pack = fixture("BREEZE_MODEL") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    const e = try Engine.load(io, alloc, stream, pack);
    defer e.deinit();
    std.Io.Dir.createDirAbsolute(io, dir, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
    for (try parityCases(alloc, io, fixture("BREEZE_REF_WAV") orelse "bench/ref_zh.wav")) |c| {
        var trace = Trace{ .alloc = alloc };
        defer trace.deinit();
        try paritySynth(e, &trace, c.req);
        try std.testing.expect(trace.tokens.items.len > 0);
        try writeNumbers(io, try parityPath(alloc, dir, c.name, ".tokens"), u32, trace.tokens.items);
        try writeNumbers(io, try parityPath(alloc, dir, c.name, ".logits"), f32, trace.logits.items);
        const wav = try wav_mod.encodePcm16Mono(alloc, trace.pcm.items, e.sampleRate());
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try parityPath(alloc, dir, c.name, ".wav"), .data = wav });
    }
}

test "live parity vs oracle (BREEZE_PARITY_ORACLE)" {
    const oracle = fixture("BREEZE_PARITY_ORACLE") orelse return error.SkipZigTest;
    const pack = fixture("BREEZE_MODEL") orelse return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const out = if (fixture("BREEZE_PARITY_OUT")) |o| o else try std.fmt.allocPrint(alloc, "{s}/new", .{oracle});
    const stream = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    const e = try Engine.load(io, alloc, stream, pack);
    defer e.deinit();
    std.Io.Dir.createDirAbsolute(io, out, .default_dir) catch |err| switch (err) {
        error.PathAlreadyExists => {},
        else => return err,
    };
    const cb_lm = e.cfg.lmHeadRows();
    const cbv = e.cfg.cbVocab();
    const codes: usize = e.cfg.codebook_size;
    const t = (Temp{}).t;
    var lines: std.ArrayListUnmanaged([]const u8) = .empty;
    var exact_all = true;
    for (try parityCases(alloc, io, fixture("BREEZE_REF_WAV") orelse "bench/ref_zh.wav")) |c| {
        const o_tokens = try readNumbers(io, u32, alloc, try parityPath(alloc, oracle, c.name, ".tokens"));
        const o_logits = try readNumbers(io, f32, alloc, try parityPath(alloc, oracle, c.name, ".logits"));
        var free = Trace{ .alloc = alloc };
        try paritySynth(e, &free, c.req);
        const f_tokens = free.tokens.items;
        const common = @min(o_tokens.len, f_tokens.len);
        var first_diff: usize = 0;
        while (first_diff < common and o_tokens[first_diff] == f_tokens[first_diff]) first_diff += 1;
        const exact = o_tokens.len == f_tokens.len and first_diff == common;
        exact_all = exact_all and exact;
        const wav = try wav_mod.encodePcm16Mono(alloc, free.pcm.items, e.sampleRate());
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try parityPath(alloc, out, c.name, ".wav"), .data = wav });

        var lock = Trace{ .alloc = alloc, .codes = o_tokens };
        try paritySynth(e, &lock, c.req);
        try std.testing.expectEqualSlices(u32, o_tokens, lock.tokens.items);
        try std.testing.expectEqual(o_logits.len, lock.logits.items.len);
        var bb = KlStats{};
        var dp = KlStats{};
        var off: usize = 0;
        for (0..lock.tokens.items.len) |step| {
            const cb = step % 16;
            const len = if (cb == 0) cb_lm else cbv;
            const s = klStep(o_logits[off..][0..len], lock.logits.items[off..][0..len], codes, if (cb == 0) e.cfg.lmEosRow() else null, t);
            off += len;
            try (if (cb == 0) &bb else &dp).add(alloc, s);
        }
        const frames = o_tokens.len / 16;
        try lines.append(alloc, if (exact)
            try std.fmt.allocPrint(alloc, "{s}: tokens exact, {d} frames", .{ c.name, frames })
        else if (first_diff < common)
            try std.fmt.allocPrint(alloc, "{s}: tokens diverge at frame {d}, codebook {d}: oracle {d}, this build {d} ({d} frames against {d})", .{
                c.name, first_diff / 16, first_diff % 16, o_tokens[first_diff], f_tokens[first_diff], f_tokens.len / 16, frames,
            })
        else
            try std.fmt.allocPrint(alloc, "{s}: one run is longer ({d} frames against {d}), every shared token equal", .{ c.name, f_tokens.len / 16, frames }));
        try lines.append(alloc, try std.fmt.allocPrint(alloc, "{s}: lockstep on the oracle's codes: backbone {s}; depth {s}", .{
            c.name, try bb.line(alloc), try dp.line(alloc),
        }));
    }
    const text = try std.mem.join(alloc, "\n", lines.items);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = try parityPath(alloc, out, "parity", ".txt"), .data = text });
    std.debug.print("\n{s}\n", .{text});
    if (fixture("BREEZE_PARITY_CROSS_PACK") == null) try std.testing.expect(exact_all);
}
