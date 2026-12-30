//! Qwen3-VL text encoder (text-only path): 36 decoder layers, hidden 4096, 32 heads,
//! 8 KV heads, head_dim 128, rope theta 5e6. Captures post-layer hidden states at the
//! 13 tap layers and concatenates them (13 * 4096 = 53248 = the DiT's llm_features_dim).

const std = @import("std");
const c = @import("mlx_c");
const ig = @import("ideogram46.zig");

const A = c.mlx_array;
const S = c.mlx_stream;

const HIDDEN: u32 = 4096;
const HEADS: u32 = 32;
const KV_HEADS: u32 = 8;
const HEAD_DIM: u32 = 128;
const NLAYERS: u32 = 36;
const INTER: u32 = 12288;
const ROPE_THETA: f32 = 5_000_000;

fn chk(rc: c_int) !void {
    if (rc != 0) return error.Mlx;
}
inline fn free(a: A) void {
    ig.tmpFree(a);
}
inline fn tr(a: A) A {
    return ig.track(a);
}
inline fn addA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_add(&o, a, b, s));
    return tr(o);
}
inline fn mulA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_multiply(&o, a, b, s));
    return tr(o);
}
inline fn astype(x: A, dt: c.mlx_dtype, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_astype(&o, x, dt, s));
    return tr(o);
}
fn rmsNorm(x: A, w: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_fast_rms_norm(&o, x, w, 1e-6, s));
    return tr(o);
}
/// `w` is stored transposed (in, out) at load time (dequantT).
fn linearW(x: A, w: A, b: ?A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_matmul(&o, x, w, s));
    _ = tr(o);
    if (b) |bb| return addA(o, bb, s);
    return o;
}
fn siluA(x: A, s: S) !A {
    return ig.siluA(x, s);
}
fn sdpa(q: A, k: A, v: A, s: S) !A {
    var o = c.mlx_array_new();
    const none = c.mlx_array_new();
    try chk(c.mlx_fast_scaled_dot_product_attention(&o, q, k, v, 0.08838834764831845, "causal", none, none, false, s));
    _ = tr(none);
    return tr(o);
}
fn reshape(x: A, shape: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return tr(o);
}
fn transpose(x: A, axes: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return tr(o);
}
fn concat(arrs: []const A, axis: c_int, s: S) !A {
    const vec = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(vec);
    for (arrs) |a| _ = c.mlx_vector_array_append_value(vec, a);
    var o = c.mlx_array_new();
    try chk(c.mlx_concatenate_axis(&o, vec, axis, s));
    return tr(o);
}
fn take(table: A, idx: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_take_axis(&o, table, idx, 0, s));
    return tr(o);
}

const Layer = struct {
    in_g: A, post_g: A,
    qw: A, kw: A, vw: A, ow: A,
    qn: A, kn: A,
    gw: A, uw: A, dw: A,
};

fn emptyLayer() Layer {
    return .{
        .in_g = .{}, .post_g = .{},
        .qw = .{}, .kw = .{}, .vw = .{}, .ow = .{},
        .qn = .{}, .kn = .{},
        .gw = .{}, .uw = .{}, .dw = .{},
    };
}
fn freeLayer(l: *Layer) void {
    ig.freeOwned(&l.qw);
    ig.freeOwned(&l.kw);
    ig.freeOwned(&l.vw);
    ig.freeOwned(&l.ow);
    ig.freeOwned(&l.gw);
    ig.freeOwned(&l.uw);
    ig.freeOwned(&l.dw);
}

pub const TextEncoder = struct {
    w: *const ig.Weights,
    embed: A,
    final_norm: A,
    layers: []Layer,

    pub fn deinit(self: *TextEncoder) void {
        for (self.layers) |*l| freeLayer(l);
        if (self.layers.len > 0) std.heap.c_allocator.free(self.layers);
        self.layers = &.{};
    }

    pub fn load(w: *const ig.Weights, s: S) !TextEncoder {
        const a = std.heap.c_allocator;
        const layers = try a.alloc(Layer, NLAYERS);
        for (layers) |*l| l.* = emptyLayer();
        var t = TextEncoder{ .w = w, .embed = .{}, .final_norm = .{}, .layers = layers };
        errdefer t.deinit();
        const H = struct {
            fn get(ww: *const ig.Weights, aa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !A {
                const key = try std.fmt.allocPrint(aa, fmt, args);
                defer aa.free(key);
                return ww.need(key);
            }
            fn dequant(ww: *const ig.Weights, ss: S, aa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !A {
                const key = try std.fmt.allocPrint(aa, fmt, args);
                defer aa.free(key);
                return ig.dequantT(ww, key, ss);
            }
        };
        for (layers, 0..) |*l, i| {
            const p = try std.fmt.allocPrint(a, "language_model.layers.{d}.", .{i});
            defer a.free(p);
            l.in_g = try H.get(w, a, "{s}input_layernorm.weight", .{p});
            l.post_g = try H.get(w, a, "{s}post_attention_layernorm.weight", .{p});
            l.qw = try H.dequant(w, s, a, "{s}self_attn.q_proj.weight", .{p});
            l.kw = try H.dequant(w, s, a, "{s}self_attn.k_proj.weight", .{p});
            l.vw = try H.dequant(w, s, a, "{s}self_attn.v_proj.weight", .{p});
            l.ow = try H.dequant(w, s, a, "{s}self_attn.o_proj.weight", .{p});
            l.qn = try H.get(w, a, "{s}self_attn.q_norm.weight", .{p});
            l.kn = try H.get(w, a, "{s}self_attn.k_norm.weight", .{p});
            l.gw = try H.dequant(w, s, a, "{s}mlp.gate_proj.weight", .{p});
            l.uw = try H.dequant(w, s, a, "{s}mlp.up_proj.weight", .{p});
            l.dw = try H.dequant(w, s, a, "{s}mlp.down_proj.weight", .{p});
        }
        t.embed = try w.need("language_model.embed_tokens.weight");
        t.final_norm = try w.need("language_model.norm.weight");
        return t;
    }

    /// ids: (L,) i32. Returns (1, L, 53248) bf16: the 13 tap stacks concatenated.
    pub fn encode(self: *const TextEncoder, ids: A, s: S) !A {
        var shb: [8]c_int = undefined; const nsh = ig.shapeOf(ids, &shb); const sh = shb[0..nsh];
        const L = sh[0];
        // rope cos/sin for positions 0..L-1 (text positions are equal across mrope axes)
        const pos = try arangeI(@intCast(L), s);
        const rs = try ropeCS(pos, @intCast(L), s);
        const emb = try take(self.embed, ids, s); // (L, 4096)
        var x = try reshape(emb, &.{ 1, @intCast(L), @intCast(HIDDEN) }, s);
        _ = c.mlx_array_eval(x);
        ig.tmpKeepEval(&.{x});
        var taps: [ig.N_TAPS]A = undefined;
        var x_is_tap = false;
        for (self.layers, 0..) |*l, i| {
            const nx = try layerFwd(l, x, rs.cos, rs.sin, s);
            _ = c.mlx_array_eval(nx);
            const nx_is_tap = inlineTaps(i);
            if (nx_is_tap) taps[tapIdx(i)] = nx;
            ig.tmpKeepEval(&.{nx});
            if (!x_is_tap) ig.tmpFree(x);
            x = nx;
            x_is_tap = nx_is_tap;
        }
        // pipeline._encode_text stacks taps as (B, L, H, num_taps) then flattens:
        // taps are the fastest-varying axis (channel = hidden * 13 + tap).
        const vec = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(vec);
        for (taps) |t| _ = c.mlx_vector_array_append_value(vec, t);
        var st = c.mlx_array_new();
        try chk(c.mlx_stack_axis(&st, vec, 3, s)); // (1, L, HIDDEN, N_TAPS)
        _ = tr(st);
        const out32 = try reshape(st, &.{ 1, @intCast(L), @intCast(ig.N_TAPS * HIDDEN) }, s);
        const out = try astype(out32, ig.DT_BF16, s);
        _ = c.mlx_array_eval(out);
        ig.tmpKeepEval(&.{out});
        if (!x_is_tap) ig.tmpFree(x);
        for (taps) |t| ig.tmpFree(t);
        ig.tmpFree(rs.cos);
        ig.tmpFree(rs.sin);
        return out;
    }
};

fn inlineTaps(i: usize) bool {
    inline for (ig.TAP_LAYERS, 0..) |t, j| {
        if (i == t) {
            _ = j;
            return true;
        }
    }
    return false;
}
fn tapIdx(i: usize) usize {
    inline for (ig.TAP_LAYERS, 0..) |t, j| {
        if (i == t) return j;
    }
    unreachable;
}

fn layerFwd(l: *const Layer, x: A, cos: A, sin: A, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = ig.shapeOf(x, &shb); const sh = shb[0..nsh];
    const L = sh[1];
    const h = try rmsNorm(x, l.in_g, s);
    const q_lin = try linearW(h, l.qw, null, s);
    const k_lin = try linearW(h, l.kw, null, s);
    const v_lin = try linearW(h, l.vw, null, s);
    const q = try transpose(try reshape(q_lin, &.{ 1, @intCast(L), @intCast(HEADS), @intCast(HEAD_DIM) }, s), &.{ 0, 2, 1, 3 }, s);
    const k = try transpose(try reshape(k_lin, &.{ 1, @intCast(L), @intCast(KV_HEADS), @intCast(HEAD_DIM) }, s), &.{ 0, 2, 1, 3 }, s);
    const v = try transpose(try reshape(v_lin, &.{ 1, @intCast(L), @intCast(KV_HEADS), @intCast(HEAD_DIM) }, s), &.{ 0, 2, 1, 3 }, s);
    const qn = try rmsNorm(q, l.qn, s);
    const kn = try rmsNorm(k, l.kn, s);
    const qr = try addA(try mulA(qn, cos, s), try mulA(try rotHalf(qn, s), sin, s), s);
    const kr = try addA(try mulA(kn, cos, s), try mulA(try rotHalf(kn, s), sin, s), s);
    const kr4 = try repeatAxis(kr, 4, 1, s);
    const v4 = try repeatAxis(v, 4, 1, s);
    const att = try sdpa(qr, kr4, v4, s);
    const proj = try linearW(try reshape(try transpose(att, &.{ 0, 2, 1, 3 }, s), &.{ 1, @intCast(L), @intCast(HIDDEN) }, s), l.ow, null, s);
    const x2 = try addA(x, proj, s);
    const n2 = try rmsNorm(x2, l.post_g, s);
    const mlp = try linearW(try mulA(try siluA(try linearW(n2, l.gw, null, s), s), try linearW(n2, l.uw, null, s), s), l.dw, null, s);
    return addA(x2, mlp, s);
}

fn rotHalf(x: A, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = ig.shapeOf(x, &shb); const sh = shb[0..nsh];
    const h = @divTrunc(sh[sh.len - 1], 2);
    var los: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var his: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const st: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const n: usize = @intCast(sh.len);
    for (0..n) |i| his[i] = sh[i];
    los[n - 1] = 0;
    his[n - 1] = h;
    var lo = c.mlx_array_new();
    try chk(c.mlx_slice(&lo, x, &los, n, &his, n, &st, n, s));
    los[n - 1] = h;
    his[n - 1] = @intCast(sh[sh.len - 1]);
    var hi = c.mlx_array_new();
    try chk(c.mlx_slice(&hi, x, &los, n, &his, n, &st, n, s));
    var neg = c.mlx_array_new();
    try chk(c.mlx_negative(&neg, hi, s));
    const o = try concat(&.{ neg, lo }, @intCast(n - 1), s);
    free(lo); free(hi); free(neg);
    return o;
}

fn arangeI(n: u64, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_arange(&o, 0, @floatFromInt(n), 1, ig.DT_I32, s));
    return tr(o);
}

const RopeCS = struct { cos: A, sin: A };
fn ropeCS(pos: A, L: u64, s: S) !RopeCS {
    const pf = try astype(pos, ig.DT_F32, s);
    const e = try mulA(try reshape(pf, &.{ 1, @intCast(L), 1 }, s), try reshape(try freqTable(s), &.{ 1, 1, @intCast(HEAD_DIM / 2) }, s), s);
    var cs = c.mlx_array_new();
    var sn = c.mlx_array_new();
    try chk(c.mlx_cos(&cs, e, s));
    try chk(c.mlx_sin(&sn, e, s));
    const cs2 = try astype(try concat(&.{ cs, cs }, 2, s), ig.DT_BF16, s);
    const sn2 = try astype(try concat(&.{ sn, sn }, 2, s), ig.DT_BF16, s);
    _ = c.mlx_array_eval(cs2);
    _ = c.mlx_array_eval(sn2);
    ig.tmpKeepEval(&.{ cs2, sn2 });
    free(cs);
    free(sn);
    return .{ .cos = cs2, .sin = sn2 };
}
fn freqTable(s: S) !A {
    var ar = c.mlx_array_new();
    try chk(c.mlx_arange(&ar, 0, @floatFromInt(HEAD_DIM), 2, ig.DT_F32, s));
    var neg = c.mlx_array_new();
    const sc = c.mlx_array_new_float(-@as(f32, 15.4249485) / @as(f32, @floatFromInt(HEAD_DIM)));
    try chk(c.mlx_multiply(&neg, ar, sc, s));
    var o = c.mlx_array_new();
    try chk(c.mlx_exp(&o, neg, s));
    free(ar);
    free(neg);
    free(sc);
    return tr(o);
}
fn repeatAxis(x: A, n: c_int, axis: c_int, s: S) !A {
    var o = c.mlx_array_new();
    if (c.mlx_repeat_axis(&o, x, n, axis, s) != 0) return error.Mlx;
    return tr(o);
}
