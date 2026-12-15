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
    _ = c.mlx_array_free(a);
}
inline fn addA(a: A, b: A, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_add(&o, a, b, s));
    return o;
}
inline fn mulA(a: A, b: A, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_multiply(&o, a, b, s));
    return o;
}
inline fn astype(x: A, dt: c.mlx_dtype, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_astype(&o, x, dt, s));
    return o;
}
fn rmsNorm(x: A, w: A, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_fast_rms_norm(&o, x, w, 1e-6, s));
    return o;
}
fn linearW(x: A, w: A, b: ?A, s: S) !A {
    var o: A = undefined;
    const wt = try transpose(w, &.{ 1, 0 }, s);
    try chk(c.mlx_matmul(&o, x, wt, s));
    if (b) |bb| return addA(o, bb, s);
    return o;
}
fn siluA(x: A, s: S) !A {
    return ig.siluA(x, s);
}
fn sdpa(q: A, k: A, v: A, s: S) !A {
    var o: A = undefined;
    const none = c.mlx_array_new();
    try chk(c.mlx_fast_scaled_dot_product_attention(&o, q, k, v, 0.08838834764831845, "causal", none, none, false, s));
    return o;
}
fn reshape(x: A, shape: []const c_int, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return o;
}
fn transpose(x: A, axes: []const c_int, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return o;
}
fn concat(arrs: []const A, axis: c_int, s: S) !A {
    const vec = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(vec);
    for (arrs) |a| _ = c.mlx_vector_array_append_value(vec, a);
    var o: A = undefined;
    try chk(c.mlx_concatenate_axis(&o, vec, axis, s));
    return o;
}
fn take(table: A, idx: A, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_take(&o, table, idx, s));
    return o;
}

const Layer = struct {
    in_g: A, post_g: A,
    qw: A, kw: A, vw: A, ow: A,
    qn: A, kn: A,
    gw: A, uw: A, dw: A,
};

pub const TextEncoder = struct {
    w: *const ig.Weights,
    embed: A,
    final_norm: A,
    layers: []Layer,

    pub fn load(w: *const ig.Weights, s: S) !TextEncoder {
        _ = s;
        const a = std.heap.c_allocator;
        const layers = try a.alloc(Layer, NLAYERS);
        for (layers, 0..) |*l, i| {
            const p = try std.fmt.allocPrint(a, "language_model.layers.{d}.", .{i});
            defer a.free(p);
            l.* = .{
                .in_g = try w.need(try std.fmt.allocPrint(a, "{s}input_layernorm.weight", .{p})),
                .post_g = try w.need(try std.fmt.allocPrint(a, "{s}post_attention_layernorm.weight", .{p})),
                .qw = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.q_proj.weight", .{p})),
                .kw = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.k_proj.weight", .{p})),
                .vw = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.v_proj.weight", .{p})),
                .ow = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.o_proj.weight", .{p})),
                .qn = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.q_norm.weight", .{p})),
                .kn = try w.need(try std.fmt.allocPrint(a, "{s}self_attn.k_norm.weight", .{p})),
                .gw = try w.need(try std.fmt.allocPrint(a, "{s}mlp.gate_proj.weight", .{p})),
                .uw = try w.need(try std.fmt.allocPrint(a, "{s}mlp.up_proj.weight", .{p})),
                .dw = try w.need(try std.fmt.allocPrint(a, "{s}mlp.down_proj.weight", .{p})),
            };
        }
        return .{
            .w = w,
            .embed = try w.need("language_model.embed_tokens.weight"),
            .final_norm = try w.need("language_model.norm.weight"),
            .layers = layers,
        };
    }

    /// ids: (L,) i32. Returns (1, L, 53248) bf16: the 13 tap stacks concatenated.
    pub fn encode(self: *const TextEncoder, ids: A, s: S) !A {
        var shb: [8]c_int = undefined; const nsh = ig.shapeOf(ids, &shb); const sh = shb[0..nsh];
        const L = sh[0];
        const emb = try take(self.embed, ids, s); // (L, 4096)
        var x = try reshape(emb, &.{ 1, @intCast(L), @intCast(HIDDEN) }, s);
        // rope cos/sin for positions 0..L-1 (text positions are equal across mrope axes)
        const pos = try arangeI(@intCast(L), s);
        const rs = try ropeCS(pos, @intCast(L), s);
        var taps: [ig.N_TAPS]A = undefined;
        for (self.layers, 0..) |*l, i| {
            x = try layerFwd(l, x, rs.cos, rs.sin, s);
            if (inlineTaps(i)) taps[tapIdx(i)] = x;
        }
        return concat(&taps, 2, s);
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
    const q = try reshape(try transpose(try reshape(try linearW(h, l.qw, null, s), &.{ 0, 2, 1, 3 }, s), &.{ 1, @intCast(HEADS), @intCast(L), @intCast(HEAD_DIM) }, s), &.{ 1, @intCast(HEADS), @intCast(L), @intCast(HEAD_DIM) }, s);
    const k = try reshape(try linearW(h, l.kw, null, s), &.{ 1, @intCast(KV_HEADS), @intCast(L), @intCast(HEAD_DIM) }, s);
    const v = try reshape(try linearW(h, l.vw, null, s), &.{ 1, @intCast(KV_HEADS), @intCast(L), @intCast(HEAD_DIM) }, s);
    const qn = try rmsNorm(q, l.qn, s);
    const kn = try rmsNorm(k, l.kn, s);
    const qr = try addA(try mulA(qn, cos, s), try mulA(try rotHalf(qn, s), sin, s), s);
    const kr = try addA(try mulA(kn, cos, s), try mulA(try rotHalf(kn, s), sin, s), s);
    const att = try sdpa(qr, kr, v, s);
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
    var lo: A = undefined;
    try chk(c.mlx_slice(&lo, x, &los, n, &his, n, &st, n, s));
    los[n - 1] = h;
    his[n - 1] = @intCast(sh[sh.len - 1]);
    var hi: A = undefined;
    try chk(c.mlx_slice(&hi, x, &los, n, &his, n, &st, n, s));
    var neg: A = undefined;
    try chk(c.mlx_negative(&neg, hi, s));
    const o = try concat(&.{ neg, lo }, @intCast(n - 1), s);
    free(lo); free(hi); free(neg);
    return o;
}

fn arangeI(n: u64, s: S) !A {
    var o: A = undefined;
    try chk(c.mlx_arange(&o, 0, @floatFromInt(n), 1, ig.DT_I32, s));
    return o;
}

const RopeCS = struct { cos: A, sin: A };
fn ropeCS(pos: A, L: u64, s: S) !RopeCS {
    const pf = try astype(pos, ig.DT_F32, s);
    const e = try mulA(try reshape(pf, &.{ 1, @intCast(L), 1 }, s), try reshape(try freqTable(s), &.{ 1, 1, @intCast(HEAD_DIM) }, s), s);
    var cs: A = undefined;
    var sn: A = undefined;
    try chk(c.mlx_cos(&cs, e, s));
    try chk(c.mlx_sin(&sn, e, s));
    return .{ .cos = cs, .sin = sn };
}
fn freqTable(s: S) !A {
    var ar: A = undefined;
    try chk(c.mlx_arange(&ar, 0, @floatFromInt(HEAD_DIM), 1, ig.DT_F32, s));
    var neg: A = undefined;
    const sc = c.mlx_array_new_float(-@log(ROPE_THETA) / @as(f32, @floatFromInt(HEAD_DIM)));
    try chk(c.mlx_multiply(&neg, ar, sc, s));
    var o: A = undefined;
    try chk(c.mlx_exp(&o, neg, s));
    free(ar); free(neg); free(sc);
    return o;
}