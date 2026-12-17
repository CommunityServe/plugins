//! Ideogram 4.6 dev engine: the 34-layer adaLN DiT (port of koldo2k's mlx_ideogram46.py),
//! logit-normal flow-match sampler (V4_6_TURBO_12: 12 steps, mu 1.25, std 2.25, alpha 0.25),
//! mrope, and the hooks the media table drives. Text encoder and VAE ride the host's packs.

const std = @import("std");
const kit = @import("mlx_serve");
const c = @import("mlx_c");

pub const config = @import("config.zig");

const A = c.mlx_array;
const S = c.mlx_stream;

// constants (ideogram4/constants.py)
const SEQ_PAD: i32 = -1;
pub const OUT_IMG: i32 = 2;
pub const LLM_TOK: i32 = 3;
const REF_LAT: i32 = 5;
pub const IMG_POS_OFFSET: i32 = 65536;
pub const TAP_LAYERS = [_]u32{ 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 };
pub const N_TAPS: usize = TAP_LAYERS.len;

// model geometry (transformer/config.json)
pub const HEADS: u32 = 18;
pub const HEAD_DIM: u32 = 256;
pub const EMB: u32 = HEADS * HEAD_DIM; // 4608
pub const INTER: u32 = 12288;
pub const ADALN: u32 = 512;
pub const IN_CH: u32 = 128;
pub const REF_IN_CH: u32 = 512;
pub const LLM_DIM: u32 = 53248; // 4096 * 13 taps
pub const LAYERS: u32 = 34;
const NORM_EPS: f32 = 1e-5;
pub const ROPE_THETA: f32 = 5_000_000;
const MROPE_SECTIONS = [_]u32{ 24, 20, 20 };

// sampler (V4_6_TURBO_12)
pub const NUM_STEPS: u32 = 12;
const MU: f32 = 1.25;
const STD: f32 = 2.25;
pub const ALPHA: f32 = 0.25;

// geometry: patch_size 2, ae_scale 8 -> 16 px per image-token side; latent 32ch.
pub const PATCH: u32 = 2;
pub const AE_SCALE: u32 = 8;
pub const PX_PER_TOKEN: u32 = PATCH * AE_SCALE; // 16
pub const AE_CH: u32 = 32;

// ── temporary handle tracking ──
// An mlx_array handle keeps its buffer alive past eval; runtime temporaries are
// registered here and released at block/stage boundaries via tmpKeepEval.
threadlocal var tmp_list: std.ArrayListUnmanaged(A) = .empty;
threadlocal var tmp_on: bool = false;

pub fn trackOn() void {
    tmp_on = true;
}
pub fn track(a: A) A {
    if (tmp_on and a.ctx != null) tmp_list.append(std.heap.c_allocator, a) catch {};
    return a;
}
pub fn tmpFree(a: A) void {
    if (a.ctx == null) return;
    if (tmp_on) {
        for (tmp_list.items, 0..) |it, i| {
            if (it.ctx == a.ctx) {
                _ = tmp_list.swapRemove(i);
                break;
            }
        }
    }
    _ = c.mlx_array_free(a);
}
/// Frees every tracked handle whose ctx is not in `keep`, then clears the list.
/// Kept handles stay alive (and untracked) for the caller to own/free.
pub fn tmpKeepEval(keep: []const A) void {
    for (tmp_list.items) |it| {
        var kept = false;
        for (keep) |k| {
            if (k.ctx == it.ctx) {
                kept = true;
                break;
            }
        }
        if (!kept) _ = c.mlx_array_free(it);
    }
    tmp_list.clearRetainingCapacity();
}
pub fn tmpDropAll() void {
    for (tmp_list.items) |it| _ = c.mlx_array_free(it);
    tmp_list.clearRetainingCapacity();
}
/// Frees an owned mlx_array handle and nulls it (safe on empty handles).
pub fn freeOwned(p: *A) void {
    if (p.ctx != null) {
        _ = c.mlx_array_free(p.*);
        p.* = .{};
    }
}

// ── mlx primitives (C API) ──

// C enum mlx_dtype is an int in the raw header; values per include/mlx/c/array.h.
pub const DT_BOOL: c.mlx_dtype = 0;
pub const DT_U8: c.mlx_dtype = 1;
pub const DT_I32: c.mlx_dtype = 7;
pub const DT_F16: c.mlx_dtype = 9;
pub const DT_F32: c.mlx_dtype = 10;
pub const DT_BF16: c.mlx_dtype = 12;

fn chk(rc: c_int) !void {
    if (rc != 0) return error.Mlx;
}
inline fn free(a: A) void {
    tmpFree(a);
}
inline fn addA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_add(&o, a, b, s));
    return track(o);
}
inline fn mulA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_multiply(&o, a, b, s));
    return track(o);
}
inline fn reshape(x: A, shape: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return track(o);
}
inline fn transpose(x: A, axes: []const c_int, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return track(o);
}
inline fn astype(x: A, dt: c.mlx_dtype, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_astype(&o, x, dt, s));
    return track(o);
}
fn concat(arrs: []const A, axis: c_int, s: S) !A {
    const vec = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(vec);
    for (arrs) |a| _ = c.mlx_vector_array_append_value(vec, a);
    var o = c.mlx_array_new();
    try chk(c.mlx_concatenate_axis(&o, vec, axis, s));
    return track(o);
}
/// `w` is stored transposed (in, out) at load time (see dequantT).
fn linearW(x: A, w: A, b: ?A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_matmul(&o, x, w, s));
    _ = track(o);
    if (b) |bb| return addA(o, bb, s);
    return o;
}
fn sdpa(q: A, k: A, v: A, scale: f32, s: S) !A {
    var o = c.mlx_array_new();
    const none = c.mlx_array_new();
    try chk(c.mlx_fast_scaled_dot_product_attention(&o, q, k, v, scale, "", none, none, false, s));
    _ = track(none);
    return track(o);
}
fn rmsNorm(x: A, w: A, eps: f32, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_fast_rms_norm(&o, x, w, eps, s));
    return track(o);
}
fn layerNorm(x: A, eps: f32, s: S) !A {
    var o = c.mlx_array_new();
    var shb: [8]c_int = undefined;
    const nsh = shapeOf(x, &shb);
    const D = shb[nsh - 1];
    const dt = c.mlx_array_dtype(x);
    const sh = [_]c_int{D};
    var w = c.mlx_array_new();
    var b = c.mlx_array_new();
    try chk(c.mlx_ones(&w, &sh, 1, dt, s));
    try chk(c.mlx_zeros(&b, &sh, 1, dt, s));
    try chk(c.mlx_fast_layer_norm(&o, x, w, b, eps, s));
    free(w);
    free(b);
    return track(o);
}
fn expA(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_exp(&o, x, s));
    return track(o);
}
fn sinA(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_sin(&o, x, s));
    return track(o);
}
fn cosA(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_cos(&o, x, s));
    return track(o);
}
fn tanhA(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_tanh(&o, x, s));
    return track(o);
}
fn negA(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_negative(&o, x, s));
    return track(o);
}
pub fn siluA(x: A, s: S) !A {
    // x * sigmoid(x), dtype-preserving (no f32 scalar promotion).
    var sg = c.mlx_array_new();
    try chk(c.mlx_sigmoid(&sg, x, s));
    _ = track(sg);
    return mulA(x, sg, s);
}
/// A scalar in `x`'s dtype (avoid bf16 + f32 promotion).
pub fn scalarLike(x: A, v: f32, s: S) !A {
    const f = c.mlx_array_new_float(v);
    defer free(f);
    var o = c.mlx_array_new();
    try chk(c.mlx_astype(&o, f, c.mlx_array_dtype(x), s));
    return track(o);
}
fn divA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_divide(&o, a, b, s));
    return track(o);
}
fn scalarA(v: f32, s: S) !A {
    _ = s;
    return track(c.mlx_array_new_float(v));
}
fn intA(v: i32) A {
    return track(c.mlx_array_new_int(v));
}
fn onesA(n: usize, s: S) !A {
    var o = c.mlx_array_new();
    const sh = [_]c_int{@intCast(n)};
    try chk(c.mlx_ones(&o, &sh, 1, DT_BF16, s));
    return track(o);
}
fn zerosLike(x: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_zeros_like(&o, x, s));
    return track(o);
}
fn sliceLast(x: A, lo: c_int, hi: c_int, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = shapeOf(x, &shb); const sh = shb[0..nsh];
    var los: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var his: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const st: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const n: usize = @intCast(sh.len);
    for (0..n) |i| his[i] = sh[i];
    los[n - 1] = lo;
    his[n - 1] = hi;
    var o = c.mlx_array_new();
    try chk(c.mlx_slice(&o, x, &los, n, &his, n, &st, n, s));
    return track(o);
}
fn sliceAxis(x: A, axis: usize, lo: c_int, hi: c_int, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = shapeOf(x, &shb); const sh = shb[0..nsh];
    var los: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var his: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const st: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const n: usize = @intCast(sh.len);
    for (0..n) |i| his[i] = sh[i];
    los[axis] = lo;
    his[axis] = hi;
    var o = c.mlx_array_new();
    try chk(c.mlx_slice(&o, x, &los, n, &his, n, &st, n, s));
    return track(o);
}
fn rotHalf(x: A, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = shapeOf(x, &shb); const sh = shb[0..nsh];
    const h = @divTrunc(sh[sh.len - 1], 2);
    const lo = try sliceLast(x, 0, h, s);
    const hi = try sliceLast(x, h, @intCast(sh[sh.len - 1]), s);
    const nh = try negA(hi, s);
    free(hi);
    return concat(&.{ nh, lo }, @intCast(sh.len - 1), s);
}

/// Acklam's inverse normal CDF (the schedule's ndtri; MPS has no kernel either).
fn ndtriF(u: f32) f32 {
    const a = [_]f32{ -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00 };
    const b = [_]f32{ -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01 };
    const cc = [_]f32{ -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00 };
    const d = [_]f32{ 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00 };
    const p = 0.02425;
    if (u < p) {
        const q = @sqrt(-2 * @log(u));
        return (((((cc[0] * q + cc[1]) * q + cc[2]) * q + cc[3]) * q + cc[4]) * q + cc[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (u > 1 - p) {
        const q = @sqrt(-2 * @log(1 - u));
        return -(((((cc[0] * q + cc[1]) * q + cc[2]) * q + cc[3]) * q + cc[4]) * q + cc[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    const q = u - 0.5;
    const r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

fn scheduleT(u: f32) f32 {
    const y = MU + STD * ndtriF(u);
    return 1 - 1 / (1 + @exp(-y));
}

pub fn shapeOf(x: A, out: *[8]c_int) usize {
    const nd = c.mlx_array_ndim(x);
    const p = c.mlx_array_shape(x);
    for (0..nd) |i| out[i] = p[i];
    return nd;
}

// ── weights ──

pub const Weights = struct {
    files: [8]kit.weights.load.Weights = undefined,
    nfiles: usize = 0,
    /// Borrowed handles into the per-file maps (the maps own them).
    pub fn get(self: *const Weights, key: []const u8) ?A {
        for (self.files[0..self.nfiles]) |*f| {
            if (f.get(key)) |a| return A{ .ctx = a.ctx };
        }
        return null;
    }
    pub fn need(self: *const Weights, key: []const u8) !A {
        return self.get(key) orelse error.MissingWeight;
    }
    pub fn deinit(self: *Weights) void {
        for (self.files[0..self.nfiles]) |*f| f.deinit();
        self.nfiles = 0;
    }
};

pub fn loadSafetensors(dir: []const u8, sub: []const u8, cpu: S) !Weights {
    _ = cpu;
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = std.heap.c_allocator;
    var w = Weights{};
    var buf: [512]u8 = undefined;
    // One kit weight map per safetensors file; Weights.get probes each.
    const comps = [_][]const u8{ sub, "text_encoder", "vae" };
    const stems = [_][]const u8{ "diffusion_pytorch_model", "model" };
    for (comps) |comp| {
        for (stems) |stem| {
            var i: u32 = 1;
            while (i <= 2) : (i += 1) {
                const path = try std.fmt.bufPrint(&buf, "{s}/{s}/{s}-0000{d}-of-00002.safetensors", .{ dir, comp, stem, i });
                std.Io.Dir.cwd().access(io, path, .{}) catch continue;
                if (w.nfiles >= w.files.len) break;
                const kw = kit.weights.load.loadWeightsSingleFile(gpa, path) catch continue;
                w.files[w.nfiles] = kw;
                w.nfiles += 1;
            }
            const single = try std.fmt.bufPrint(&buf, "{s}/{s}/{s}.safetensors", .{ dir, comp, stem });
            std.Io.Dir.cwd().access(io, single, .{}) catch continue;
            if (w.nfiles >= w.files.len) break;
            const kw = kit.weights.load.loadWeightsSingleFile(gpa, single) catch continue;
            w.files[w.nfiles] = kw;
            w.nfiles += 1;
        }
    }
    if (w.nfiles == 0) return error.NoShards;
    return w;
}

/// fp8 (e4m3) + per-row scale -> bf16 (load_transformer's dequant path).
/// The kit's C API has no fp8 dtype and mlx_from_fp8/mlx_dequantize fault on
/// this pack's arrays, so decode e4m3 through a 256-entry f32 table on CPU.
fn e4m3Table() [256]f32 {
    var t: [256]f32 = undefined;
    for (&t, 0..) |*e, i| {
        const sgn: f32 = if (i & 0x80 != 0) -1 else 1;
        const exp = (i >> 3) & 0xF;
        const m: f32 = @floatFromInt(i & 0x7);
        e.* = if (exp == 0)
            sgn * (m / 8) * 0.015625 // 2^-6 subnormal
        else if (exp == 15 and m == 7)
            std.math.nan(f32)
        else
            sgn * (1 + m / 8) * @exp2(@as(f32, @floatFromInt(exp)) - 7);
    }
    return t;
}

fn bf16Bits(f: f32) u16 {
    const b: u32 = @bitCast(f);
    if ((b & 0x7F800000) == 0x7F800000) return @intCast(b >> 16);
    const r = b +% 0x7FFF +% ((b >> 16) & 1);
    return @intCast(r >> 16);
}

const Deq = struct { a: A, owned: bool };

fn dequantFp8(w: *const Weights, key: []const u8, s: S) !Deq {
    _ = s;
    const v = try w.need(key);
    const nd = c.mlx_array_ndim(v);
    if (nd < 1 or nd > 8) return error.UnsupportedFp8Layout;
    const sh = c.mlx_array_shape(v);
    var dims: [8]c_int = undefined;
    var n: usize = 1;
    for (0..nd) |i| {
        if (sh[i] <= 0) return error.UnsupportedFp8Layout;
        dims[i] = sh[i];
        n = std.math.mul(usize, n, @intCast(sh[i])) catch return error.UnsupportedFp8Layout;
    }
    const rows: usize = @intCast(sh[0]);
    if (rows == 0 or n == 0 or n % rows != 0) return error.UnsupportedFp8Layout;
    const cols = n / rows;
    if (c.mlx_array_size(v) != n) return error.UnsupportedFp8Layout;
    const isz = c.mlx_array_itemsize(v);
    if (isz != 1 and isz != 2) return error.UnsupportedFp8Layout;

    const sk = try std.fmt.allocPrint(std.heap.c_allocator, "{s}_scale", .{key});
    defer std.heap.c_allocator.free(sk);
    const scale = w.get(sk) orelse {
        // A non-fp8 (e.g. bf16) tensor without a scale is used as-is.
        if (isz == 2) return .{ .a = v, .owned = false };
        return error.UnsupportedScaleLayout;
    };
    if (isz != 1) return error.UnsupportedFp8Layout;
    _ = c.mlx_array_eval(v);
    _ = c.mlx_array_eval(scale);
    const sdt = c.mlx_array_dtype(scale);
    if (c.mlx_array_ndim(scale) != 1) return error.UnsupportedScaleLayout;
    const ssh = c.mlx_array_shape(scale);
    if (@as(usize, @intCast(ssh[0])) != rows) return error.UnsupportedScaleLayout;
    if (c.mlx_array_size(scale) != rows) return error.UnsupportedScaleLayout;
    const ssz = c.mlx_array_itemsize(scale);
    if (sdt != DT_F32 and sdt != DT_BF16) return error.UnsupportedScaleLayout;
    if ((sdt == DT_F32 and ssz != 4) or (sdt == DT_BF16 and ssz != 2)) return error.UnsupportedScaleLayout;

    const src = c.mlx_array_data_uint8(v) orelse return error.NoData;
    const tbl = e4m3Table();
    const out = try std.heap.c_allocator.alloc(u16, n);
    errdefer std.heap.c_allocator.free(out);
    if (sdt == DT_F32) {
        const sp = c.mlx_array_data_float32(scale) orelse return error.NoData;
        for (0..rows) |r| {
            const sc = sp[r];
            for (0..cols) |j| {
                out[r * cols + j] = bf16Bits(tbl[src[r * cols + j]] * sc);
            }
        }
    } else {
        const raw16 = c.mlx_array_data_uint8(scale) orelse return error.NoData;
        const sp16: [*]const u16 = @ptrCast(@alignCast(raw16));
        for (0..rows) |r| {
            const sc: f32 = @bitCast(@as(u32, sp16[r]) << 16);
            for (0..cols) |j| {
                out[r * cols + j] = bf16Bits(tbl[src[r * cols + j]] * sc);
            }
        }
    }
    const res = c.mlx_array_new_data(out.ptr, &dims, @intCast(nd), DT_BF16);
    std.heap.c_allocator.free(out);
    return .{ .a = res, .owned = true };
}

/// Dequantize an fp8 linear weight and materialize it transposed to (in, out)
/// once at load time, so forward passes need no per-call weight transpose.
pub fn dequantT(w: *const Weights, key: []const u8, s: S) !A {
    var dq = try dequantFp8(w, key, s);
    errdefer if (dq.owned) freeOwned(&dq.a);
    var o = c.mlx_array_new();
    errdefer freeOwned(&o);
    const ax = [_]c_int{ 1, 0 };
    try chk(c.mlx_transpose_axes(&o, dq.a, &ax, 2, s));
    _ = c.mlx_array_eval(o);
    if (dq.owned) freeOwned(&dq.a);
    return o;
}

fn takeA(table: A, idx: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_take_axis(&o, table, idx, 0, s));
    return o;
}

// ── DiT ──

const QWeight = struct { wq: A, scales: A, biases: A };

fn emptyQ() QWeight {
    return .{ .wq = .{}, .scales = .{}, .biases = .{} };
}
fn freeQ(q: *QWeight) void {
    freeOwned(&q.wq);
    freeOwned(&q.scales);
    freeOwned(&q.biases);
}

/// Dequantize an fp8 linear weight and quantize it to MLX affine int8 (group 64),
/// matching the reference MLX transformer's bits=8 quantization of layers.*.
fn dequantQ(w: *const Weights, key: []const u8, s: S) !QWeight {
    var dq = try dequantFp8(w, key, s);
    errdefer if (dq.owned) freeOwned(&dq.a);
    var qv = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(qv);
    const none = A{ .ctx = null };
    try chk(c.mlx_quantize(&qv, dq.a, .{ .value = 64, .has_value = true }, .{ .value = 8, .has_value = true }, "affine", none, s));
    var q = emptyQ();
    errdefer freeQ(&q);
    try chk(c.mlx_vector_array_get(&q.wq, qv, 0));
    try chk(c.mlx_vector_array_get(&q.scales, qv, 1));
    try chk(c.mlx_vector_array_get(&q.biases, qv, 2));
    _ = c.mlx_array_eval(q.wq);
    _ = c.mlx_array_eval(q.scales);
    _ = c.mlx_array_eval(q.biases);
    if (dq.owned) freeOwned(&dq.a);
    return q;
}

fn linearWQ(x: A, q: QWeight, b: ?A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_quantized_matmul(&o, x, q.wq, q.scales, q.biases, true, .{ .value = 64, .has_value = true }, .{ .value = 8, .has_value = true }, "affine", s));
    _ = track(o);
    if (b) |bb| return addA(o, bb, s);
    return o;
}

const Block = struct {
    qkv_w: QWeight, o_w: QWeight, nq_w: A, nk_w: A,
    w1: QWeight, w2: QWeight, w3: QWeight,
    an1: A, fn1: A, an2: A, fn2: A,
    ada_w: QWeight, ada_b: A,
};

fn emptyBlock() Block {
    return .{
        .qkv_w = emptyQ(), .o_w = emptyQ(), .nq_w = .{}, .nk_w = .{},
        .w1 = emptyQ(), .w2 = emptyQ(), .w3 = emptyQ(),
        .an1 = .{}, .fn1 = .{}, .an2 = .{}, .fn2 = .{},
        .ada_w = emptyQ(), .ada_b = .{},
    };
}
/// Frees only the arrays this plugin owns (dequantized/quantized weights);
/// borrowed handles are left to the weight maps.
fn freeBlock(b: *Block) void {
    freeQ(&b.qkv_w);
    freeQ(&b.o_w);
    freeQ(&b.w1);
    freeQ(&b.w2);
    freeQ(&b.w3);
    freeQ(&b.ada_w);
}

pub const Dit = struct {
    input_proj_w: A, input_proj_b: A,
    ref_proj_w: A, ref_proj_b: A,
    llm_norm_w: A, llm_proj_w: A, llm_proj_b: A,
    te_in_w: A, te_in_b: A, te_out_w: A, te_out_b: A,
    adaln_w: A, adaln_b: A,
    img_ind_w: A, ref_ind_w: A,
    blocks: []Block,
    fin_lin_w: A, fin_lin_b: A, fin_ada_w: A, fin_ada_b: A,

    fn empty(blocks: []Block) Dit {
        return .{
            .input_proj_w = .{}, .input_proj_b = .{},
            .ref_proj_w = .{}, .ref_proj_b = .{},
            .llm_norm_w = .{}, .llm_proj_w = .{}, .llm_proj_b = .{},
            .te_in_w = .{}, .te_in_b = .{}, .te_out_w = .{}, .te_out_b = .{},
            .adaln_w = .{}, .adaln_b = .{},
            .img_ind_w = .{}, .ref_ind_w = .{},
            .blocks = blocks,
            .fin_lin_w = .{}, .fin_lin_b = .{}, .fin_ada_w = .{}, .fin_ada_b = .{},
        };
    }

    pub fn deinit(self: *Dit) void {
        for (self.blocks) |*b| freeBlock(b);
        if (self.blocks.len > 0) std.heap.c_allocator.free(self.blocks);
        self.blocks = &.{};
        freeOwned(&self.input_proj_w);
        freeOwned(&self.ref_proj_w);
        freeOwned(&self.llm_proj_w);
        freeOwned(&self.te_in_w);
        freeOwned(&self.te_out_w);
        freeOwned(&self.adaln_w);
        freeOwned(&self.fin_lin_w);
        freeOwned(&self.fin_ada_w);
    }

    pub fn load(w: *const Weights, s: S) !Dit {
        const a = std.heap.c_allocator;
        const blocks = try a.alloc(Block, LAYERS);
        for (blocks) |*b| b.* = emptyBlock();
        var d = Dit.empty(blocks);
        errdefer d.deinit();
        for (blocks, 0..) |*b, i| {
            const p = try std.fmt.allocPrint(a, "layers.{d}.", .{i});
            defer a.free(p);
            const k = struct {
                fn get(ww: *const Weights, aa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !A {
                    const key = try std.fmt.allocPrint(aa, fmt, args);
                    defer aa.free(key);
                    return ww.need(key);
                }
                fn dequant(ww: *const Weights, ss: S, aa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !A {
                    const key = try std.fmt.allocPrint(aa, fmt, args);
                    defer aa.free(key);
                    return dequantT(ww, key, ss);
                }
                fn quant(ww: *const Weights, ss: S, aa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !QWeight {
                    const key = try std.fmt.allocPrint(aa, fmt, args);
                    defer aa.free(key);
                    return dequantQ(ww, key, ss);
                }
            };
            b.qkv_w = try k.quant(w, s, a, "{s}attention.qkv.weight", .{p});
            b.o_w = try k.quant(w, s, a, "{s}attention.o.weight", .{p});
            b.nq_w = try k.get(w, a, "{s}attention.norm_q.weight", .{p});
            b.nk_w = try k.get(w, a, "{s}attention.norm_k.weight", .{p});
            b.w1 = try k.quant(w, s, a, "{s}feed_forward.w1.weight", .{p});
            b.w2 = try k.quant(w, s, a, "{s}feed_forward.w2.weight", .{p});
            b.w3 = try k.quant(w, s, a, "{s}feed_forward.w3.weight", .{p});
            b.an1 = try k.get(w, a, "{s}attention_norm1.weight", .{p});
            b.fn1 = try k.get(w, a, "{s}ffn_norm1.weight", .{p});
            b.an2 = try k.get(w, a, "{s}attention_norm2.weight", .{p});
            b.fn2 = try k.get(w, a, "{s}ffn_norm2.weight", .{p});
            b.ada_w = try k.quant(w, s, a, "{s}adaln_modulation.weight", .{p});
            b.ada_b = try k.get(w, a, "{s}adaln_modulation.bias", .{p});
        }
        d.input_proj_w = try dequantT(w, "input_proj.weight", s);
        d.input_proj_b = try w.need("input_proj.bias");
        d.ref_proj_w = try dequantT(w, "ref_latent_proj.weight", s);
        d.ref_proj_b = try w.need("ref_latent_proj.bias");
        d.llm_norm_w = try w.need("llm_cond_norm.weight");
        d.llm_proj_w = try dequantT(w, "llm_cond_proj.weight", s);
        d.llm_proj_b = try w.need("llm_cond_proj.bias");
        d.te_in_w = try dequantT(w, "t_embedding.mlp_in.weight", s);
        d.te_in_b = try w.need("t_embedding.mlp_in.bias");
        d.te_out_w = try dequantT(w, "t_embedding.mlp_out.weight", s);
        d.te_out_b = try w.need("t_embedding.mlp_out.bias");
        d.adaln_w = try dequantT(w, "adaln_proj.weight", s);
        d.adaln_b = try w.need("adaln_proj.bias");
        d.img_ind_w = try w.need("embed_image_indicator.weight");
        d.ref_ind_w = try w.need("reference_latent_indicator.weight");
        d.fin_lin_w = try dequantT(w, "final_layer.linear.weight", s);
        d.fin_lin_b = try w.need("final_layer.linear.bias");
        d.fin_ada_w = try dequantT(w, "final_layer.adaln_modulation.weight", s);
        d.fin_ada_b = try w.need("final_layer.adaln_modulation.bias");
        return d;
    }

    /// static_part: everything independent of x and t, once per image.
    /// llm: (1, L, 53248) text-only features (text tokens are the prefix); ind: (total,) i32.
    pub fn staticPart(self: *const Dit, llm: A, ind: A, s: S) !struct { h: A, m_out: A } {
        var shb: [8]c_int = undefined;
        _ = shapeOf(ind, &shb);
        const total: c_int = shb[0];
        _ = shapeOf(llm, &shb);
        const L: c_int = shb[1];
        const n_img: c_int = total - L;
        // Project only the text rows; image positions are exactly zero before indicators,
        // instead of projecting the zero-padded image rows too.
        const normed = try rmsNorm(llm, self.llm_norm_w, 1e-6, s);
        const h_text = try linearW(normed, self.llm_proj_w, self.llm_proj_b, s);
        const zsh = [_]c_int{ 1, n_img, EMB };
        var zero: A = c.mlx_array_new();
        try chk(c.mlx_zeros(&zero, &zsh, 3, DT_BF16, s));
        _ = track(zero);
        var h = try concat(&.{ h_text, zero }, 1, s);
        free(zero);
        const dims3 = [_]c_int{ 1, total, 1 };
        const m_out = try eqA(ind, intA(OUT_IMG), s);
        const m_ref = try eqA(ind, intA(REF_LAT), s);
        const m_out_i = try astype(m_out, DT_I32, s);
        const m_ref_i = try astype(m_ref, DT_I32, s);
        const dsh = [_]c_int{ 1, total, EMB };
        const h1 = try addA(h, try reshape(try gatherA(self.img_ind_w, m_out_i, s), &dsh, s), s);
        h = try addA(h1, try reshape(try gatherA(self.ref_ind_w, m_ref_i, s), &dsh, s), s);
        free(m_out_i);
        free(m_ref_i);
        const m_out_ret = try astype(try reshape(m_out, &dims3, s), DT_BF16, s);
        free(m_out);
        _ = c.mlx_array_eval(h);
        _ = c.mlx_array_eval(m_out_ret);
        tmpKeepEval(&.{ h, m_out_ret });
        return .{ .h = h, .m_out = m_out_ret };
    }

    pub fn forward(self: *const Dit, x: A, t: A, static: A, m_out: A, cos: A, sin: A, s: S) !A {
        const xm = try mulA(x, m_out, s);
        const ip = try linearW(xm, self.input_proj_w, self.input_proj_b, s);
        var h = try addA(static, try mulA(ip, m_out, s), s);
        const te = try embedScalar(t, self, s);
        const ada_raw = try linearW(te, self.adaln_w, self.adaln_b, s);
        const ada = try siluA(ada_raw, s);
        // Build the whole 34-layer graph lazily, releasing block handles as we go,
        // and evaluate once per step like the reference MLX transformer.
        tmpKeepEval(&.{ h, ada });
        for (self.blocks) |*b| {
            const nh = try blockFwd(b, h, cos, sin, ada, s);
            tmpKeepEval(&.{ nh, ada });
            tmpFree(h);
            h = nh;
        }
        const ln = try layerNorm(h, 1e-6, s);
        const fmod = try linearW(try siluA(ada, s), self.fin_ada_w, self.fin_ada_b, s);
        const one = try onesA(1, s);
        const mod = try addA(one, fmod, s);
        const out = try linearW(try mulA(ln, mod, s), self.fin_lin_w, self.fin_lin_b, s);
        const outf = try astype(out, DT_F32, s);
        tmpKeepEval(&.{outf});
        _ = c.mlx_array_eval(outf);
        tmpFree(h);
        tmpFree(ada);
        return outf;
    }
};

fn eqA(a: A, b: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_equal(&o, a, b, s));
    return track(o);
}
fn gatherA(table: A, idx: A, s: S) !A {
    var o = c.mlx_array_new();
    try chk(c.mlx_take_axis(&o, table, idx, 0, s));
    return track(o);
}

fn embedScalar(t: A, d: *const Dit, s: S) !A {
    const half = EMB / 2;
    var ar = c.mlx_array_new();
    try chk(c.mlx_arange(&ar, 0.0, @floatFromInt(half), 1.0, DT_F32, s));
    const neg = try mulA(ar, try scalarA(-@as(f32, 9.2103404) / @as(f32, @floatFromInt(half - 1)), s), s);
    const freq = try expA(neg, s);
    free(ar); free(neg);
    const t1e4 = try mulA(t, try scalarA(1e4, s), s);
    const e = try mulA(try reshape(t1e4, &.{ 1, 1 }, s), try reshape(freq, &.{ 1, half }, s), s);
    const sn = try sinA(e, s);
    const cs = try cosA(e, s);
    const cat = try concat(&.{ sn, cs }, 1, s);
    const e_bf = try astype(cat, DT_BF16, s);
    // EmbedScalar: mlp_out(silu(mlp_in(e)))
    const h = try linearW(e_bf, d.te_in_w, d.te_in_b, s);
    const hs = try siluA(h, s);
    return linearW(hs, d.te_out_w, d.te_out_b, s);
}

fn blockFwd(b: *const Block, x: A, cos: A, sin: A, ada: A, s: S) !A {
    const mod = try linearWQ(ada, b.ada_w, b.ada_b, s);
    const q: c_int = @intCast(EMB);
    const s_msa = try sliceLast(mod, 0, q, s);
    const g_msa = try sliceLast(mod, q, 2 * q, s);
    const s_mlp = try sliceLast(mod, 2 * q, 3 * q, s);
    const g_mlp = try sliceLast(mod, 3 * q, 4 * q, s);
    const one = try onesA(1, s);
    const n1 = try rmsNorm(x, b.an1, NORM_EPS, s);
    const x1 = try mulA(n1, try addA(one, s_msa, s), s);
    const att = try attnPart(b, x1, cos, sin, s);
    var h = try addA(x, try mulA(try tanhA(g_msa, s), try rmsNorm(att, b.an2, NORM_EPS, s), s), s);
    const n2 = try rmsNorm(h, b.fn1, NORM_EPS, s);
    const x2 = try mulA(n2, try addA(one, s_mlp, s), s);
    const mlp = try mlpPart(b, x2, s);
    h = try addA(h, try mulA(try tanhA(g_mlp, s), try rmsNorm(mlp, b.fn2, NORM_EPS, s), s), s);
    return h;
}

fn attnPart(b: *const Block, x: A, cos: A, sin: A, s: S) !A {
    var shb: [8]c_int = undefined; const nsh = shapeOf(x, &shb); const sh = shb[0..nsh];
    const L = sh[1];
    const qkv = try linearWQ(x, b.qkv_w, null, s);
    const r = try reshape(qkv, &.{ 1, @intCast(L), 3, @intCast(HEADS), @intCast(HEAD_DIM) }, s);
    const d4 = [_]c_int{ 1, @intCast(L), @intCast(HEADS), @intCast(HEAD_DIM) };
    const q = try transpose(try reshape(try sliceAxis(r, 2, 0, 1, s), &d4, s), &.{ 0, 2, 1, 3 }, s);
    const k = try transpose(try reshape(try sliceAxis(r, 2, 1, 2, s), &d4, s), &.{ 0, 2, 1, 3 }, s);
    const v = try transpose(try reshape(try sliceAxis(r, 2, 2, 3, s), &d4, s), &.{ 0, 2, 1, 3 }, s);
    const qn = try rmsNorm(q, b.nq_w, 1e-5, s);
    const kn = try rmsNorm(k, b.nk_w, 1e-5, s);
    const qr = try addA(try mulA(qn, cos, s), try mulA(try rotHalf(qn, s), sin, s), s);
    const kr = try addA(try mulA(kn, cos, s), try mulA(try rotHalf(kn, s), sin, s), s);
    const out = try sdpa(qr, kr, v, 0.0625, s);
    const back = try reshape(try transpose(out, &.{ 0, 2, 1, 3 }, s), &.{ 1, @intCast(L), @intCast(EMB) }, s);
    return linearWQ(back, b.o_w, null, s);
}

fn mlpPart(b: *const Block, x: A, s: S) !A {
    const g = try siluA(try linearWQ(x, b.w1, null, s), s);
    const u = try linearWQ(x, b.w3, null, s);
    return linearWQ(try mulA(g, u, s), b.w2, null, s);
}

// ── rope (mrope: 3 axes, sections 24/20/20 of head_dim/2) ──

/// Interleaved mRoPE as in modeling_ideogram4_6.py: 128 freqs (head_dim/2); the first 60
/// interleave H (idx 1 mod 3) and W (idx 2 mod 3), the rest read the t axis. emb is
/// duplicated to the full head_dim. Returns cos/sin (1, L, 1, HEAD_DIM).
pub fn ropeCosSin(pos: A, s: S) !struct { cos: A, sin: A } {
    var shb: [8]c_int = undefined;
    const nsh = shapeOf(pos, &shb);
    _ = nsh;
    const L = shb[1];
    const F = try freqTable(s); // (128,)
    var freqs: [3]A = undefined;
    for (0..3) |ax| {
        const p = try sliceAxis(pos, 2, @intCast(ax), @intCast(ax + 1), s); // (1,L,1)
        const pf = try astype(p, DT_F32, s);
        freqs[ax] = try mulA(pf, try reshape(F, &.{ 1, 1, @intCast(HEAD_DIM / 2) }, s), s);
    }
    const a0 = try stridedLast(freqs[0], 0, 60, 3, s); // 20
    const a1 = try stridedLast(freqs[1], 1, 60, 3, s); // 20
    const a2 = try stridedLast(freqs[2], 2, 60, 3, s); // 20
    const vec = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(vec);
    _ = c.mlx_vector_array_append_value(vec, a0);
    _ = c.mlx_vector_array_append_value(vec, a1);
    _ = c.mlx_vector_array_append_value(vec, a2);
    var st: A = c.mlx_array_new();
    try chk(c.mlx_stack_axis(&st, vec, 3, s)); // (1,L,20,3)
    _ = track(st);
    const inter = try reshape(st, &.{ 1, @intCast(L), 60 }, s);
    const tail = try sliceAxis(freqs[0], 2, 60, 128, s);
    const ft = try concat(&.{ inter, tail }, 2, s); // (1,L,128)
    const emb = try concat(&.{ ft, ft }, 2, s); // (1,L,256)
    const cs = try cosA(emb, s);
    const sn = try sinA(emb, s);
    // Reference casts the f32 rotary table to bf16 before attention.
    const rcos = try astype(try reshape(cs, &.{ 1, 1, @intCast(L), @intCast(HEAD_DIM) }, s), DT_BF16, s);
    const rsin = try astype(try reshape(sn, &.{ 1, 1, @intCast(L), @intCast(HEAD_DIM) }, s), DT_BF16, s);
    _ = c.mlx_array_eval(rcos);
    _ = c.mlx_array_eval(rsin);
    tmpKeepEval(&.{ rcos, rsin });
    return .{ .cos = rcos, .sin = rsin };
}

fn stridedLast(x: A, start: c_int, stop: c_int, stride: c_int, s: S) !A {
    var shb: [8]c_int = undefined;
    const n = shapeOf(x, &shb);
    var los: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var his: [8]c_int = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var sts: [8]c_int = .{ 1, 1, 1, 1, 1, 1, 1, 1 };
    for (0..n) |i| his[i] = shb[i];
    los[n - 1] = start;
    his[n - 1] = stop;
    sts[n - 1] = stride;
    var o = c.mlx_array_new();
    try chk(c.mlx_slice(&o, x, &los, n, &his, n, &sts, n, s));
    return track(o);
}

fn freqTable(s: S) !A {
    var ar2 = c.mlx_array_new();
    try chk(c.mlx_arange(&ar2, 0.0, @floatFromInt(HEAD_DIM), 2.0, DT_F32, s));
    const neg = try mulA(ar2, try scalarA(-@as(f32, 15.4249485) / @as(f32, @floatFromInt(HEAD_DIM)), s), s);
    const o = try expA(neg, s);
    free(ar2); free(neg);
    return o;
}

/// Schedule t-values for the 12-step run, resolution-aware mean (alpha shift).
pub fn stepTs(width: u32, height: u32, n: u32, buf: []f32) void {
    const mean = MU + ALPHA * @log(@as(f32, @floatFromInt(width * height)) / (512 * 512));
    for (0..n) |i| {
        const uu1 = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(n));
        const uu0 = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n));
        buf[i * 2] = scheduleTm(uu1, mean);
        buf[i * 2 + 1] = scheduleTm(uu0, mean);
    }
}
fn scheduleTm(u: f32, mean: f32) f32 {
    const t_min: f32 = 1.0 / (1.0 + @exp(0.5 * 18.0));
    const t_max: f32 = 1.0 / (1.0 + @exp(0.5 * -15.0));
    if (u >= 1.0) return t_min;
    if (u <= 0.0) return t_max;
    const y = mean + STD * ndtriF(u);
    var t: f32 = 1 - 1 / (1 + @exp(-y));
    if (t < t_min) t = t_min;
    if (t > t_max) t = t_max;
    return t;
}
