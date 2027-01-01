//! The small-M GEMV (`src/small_gemv.zig`) on the Metal device, against the float64 sum and against MLX's matmul:
//! `Config.dfly_gemv`'s drafter linears at every shape, at 1 ..= 6 rows of seeded data, in bf16 (our packs) and in fp16
//! (the turboderp repack's decoded drafter). The bar is the kernel's own f32 summation bound, then its rounding to the
//! inputs' dtype T: for a sum s (float64) of products p_k,
//!   |y - s| <= e + ulp_T(|s| + e) / 2,   e = (d + 1) * 2^-24 * sum_k |p_k|,
//! d the longest chain of roundings to any output (one fma per element a lane takes, 31 for simd_sum in any order over
//! its 32 lanes, the simdgroups' partials): each fma rounds once (a bf16 or an fp16 product is exact in f32 anyway: 8 + 8
//! and 11 + 11 significand bits). MLX's y is counted against the kernel's (differing words, the largest distance in
//! T ulps) and measured against the same bound at d = in (any order; printed, not held: it is the matmul the kernel
//! replaces). The red checks: a wrong split of `in` (chunks summed twice) and a dropped row miss the bar; in fp16 also
//! the sum rounded to bf16 (the wrong output class).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const gt = @import("gpu_tests.zig");
const dg = @import("small_gemv.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Graph = ops.Graph;
const Array = ops.Array;

const Shape = struct { name: []const u8, in: u32, out: u32 };

/// The drafter's linears at Hy4-flash's geometry (hidden 3072, 32 heads of 256, q_lora 1024, kv_a 512 + 64, MLP 9216,
/// the hidden correction 3072 wide), one entry per distinct `[out, in]`; then two of the fixture's kind: a row length
/// not a multiple of 8 (the guarded loads; the proof drafter's MLP down) and an output count not a multiple of the
/// rows a threadgroup takes (the clamped rows).
const drafter_shapes = [_]Shape{
    .{ .name = "q_a", .in = 3072, .out = 1024 },
    .{ .name = "q_b", .in = 1024, .out = 8192 },
    .{ .name = "kv_a", .in = 3072, .out = 576 },
    .{ .name = "linear_gate", .in = 3072, .out = 8192 },
    .{ .name = "o_proj", .in = 8192, .out = 3072 },
    .{ .name = "mlp_gate/up", .in = 3072, .out = 9216 },
    .{ .name = "mlp_down", .in = 9216, .out = 3072 },
    .{ .name = "eh_proj/hc_gate/up", .in = 6144, .out = 3072 },
    .{ .name = "hc_down", .in = 3072, .out = 3072 },
    .{ .name = "proof_mlp_down", .in = 20, .out = 32 },
    .{ .name = "odd", .in = 36, .out = 10 },
};

const rows_max: usize = @intCast(dg.max_rows);

test "hy4f gpu: fast vocabulary projection keeps float32 output for eight rows" {
    if (gt.skip()) return error.SkipZigTest;
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const x = try g.ones(&.{ 8, 64 }, .bfloat16);
    var raw: [4 * 64]f32 = @splat(1);
    raw[0] = 1.125;
    const w = try g.astype(try g.fromSlice(f32, &raw, &.{ 4, 64 }), .bfloat16);
    const y = (try dg.gemvF32(&g, x, w)).?;
    try testing.expectEqual(ops.Dtype.float32, ops.dtype(y));
    try ops.eval(y);
    const output = mlx.mlx_array_data_float32(y) orelse return error.NoData;
    for (0..8) |i| try testing.expectEqualSlices(f32, &.{ 64.125, 64, 64, 64 }, output[i * 4 ..][0..4]);
}

/// The dtype a case runs in: both inputs and the output's rounding.
const Kind = enum {
    bf16,
    fp16,
    fn dtype(k: Kind) ops.Dtype {
        return if (k == .bf16) .bfloat16 else .float16;
    }
};

/// SplitMix64.
const Rng = struct {
    s: u64,
    fn next(r: *Rng) u64 {
        r.s +%= 0x9e3779b97f4a7c15;
        var z = r.s;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }
    /// A bf16 of either sign, magnitude in [2^-7, 2): exponent 120 ..= 127, a random mantissa.
    fn bf16(r: *Rng) u16 {
        const b = r.next();
        return @truncate(((b & 1) << 15) | ((120 + ((b >> 1) & 7)) << 7) | ((b >> 4) & 0x7f));
    }
    /// An fp16 of either sign, magnitude in [2^-7, 2): exponent 8 ..= 15, a random mantissa.
    fn fp16(r: *Rng) u16 {
        const b = r.next();
        return @truncate(((b & 1) << 15) | ((8 + ((b >> 1) & 7)) << 10) | ((b >> 4) & 0x3ff));
    }
    fn of(r: *Rng, k: Kind) u16 {
        return if (k == .bf16) r.bf16() else r.fp16();
    }
};

/// A host value of kind `k` (its bits as u16) as float64.
fn val(k: Kind, v: u16) f64 {
    return if (k == .bf16) @as(f32, @bitCast(@as(u32, v) << 16)) else @as(f16, @bitCast(v));
}

/// The kind's unit in the last place at |v|: bf16's 7 fraction bits (normal floor 2^-126), fp16's 10 (normal floor
/// 2^-14, its subnormals' 2^-24 below it).
fn ulpOf(k: Kind, v: f64) f64 {
    const frac: u64 = if (k == .bf16) 7 else 10;
    const floor: f64 = if (k == .bf16) 0x1p-126 else 0x1p-14;
    const bits: u64 = @bitCast(@max(@abs(v), floor));
    const e: u64 = (bits >> 52) & 0x7ff;
    return @bitCast((e - frac) << 52);
}

/// An f32's place in f32's order (+0 and -0 both 0), for distances in ulps.
fn ordF32(v: f32) i64 {
    const b: u32 = @bitCast(v);
    const mag: i64 = b & 0x7fffffff;
    return if (b & 0x80000000 != 0) -mag else mag;
}

/// The bar at the float64 sum `s` with `abs` = sum |p_k| over a chain of `depth` roundings and the output's (to `k`).
fn bar(k: Kind, s: f64, abs: f64, depth: f64) f64 {
    const e = (depth + 1) * 0x1p-24 * abs;
    return e + ulpOf(k, @abs(s) + e) / 2;
}

/// The kernel's longest rounding chain at `m` rows and `[out, in]` of bf16 (`dg.plan`'s split).
fn kernelDepth(m: usize, in: u32, out: u32) f64 {
    const p = dg.plan(@intCast(m), @intCast(out));
    const sgs: u32 = @intCast(p.simdgroups);
    const e: u32 = 8;
    const chunks = (in + e - 1) / e;
    const per_lane = (chunks + 32 * sgs - 1) / (32 * sgs);
    return @floatFromInt(e * per_lane + 31 + sgs);
}

/// The float64 sums and sums of |products| of the 6 seeded rows `x` against `w` `[out, in]` (of kind `k`), `[6 * out]`
/// each.
fn reference(a: std.mem.Allocator, k: Kind, x: []const u16, w: []const u16, in: usize, out: usize) !struct { sum: []f64, abs: []f64 } {
    const V = @Vector(8, f64);
    const nv = (in + 7) / 8;
    const xv = try a.alloc(V, rows_max * nv);
    for (0..rows_max) |m| for (0..nv) |c| {
        var t: [8]f64 = @splat(0);
        for (0..8) |j| if (c * 8 + j < in) {
            t[j] = val(k, x[m * in + c * 8 + j]);
        };
        xv[m * nv + c] = t;
    };
    const sum = try a.alloc(f64, rows_max * out);
    const abs = try a.alloc(f64, rows_max * out);
    for (0..out) |o| {
        var s: [rows_max]V = @splat(@splat(0));
        var b: [rows_max]V = @splat(@splat(0));
        const row = w[o * in ..][0..in];
        for (0..nv) |c| {
            var t: [8]f64 = @splat(0);
            for (0..8) |j| if (c * 8 + j < in) {
                t[j] = val(k, row[c * 8 + j]);
            };
            const wv: V = t;
            for (0..rows_max) |m| {
                const pr = xv[m * nv + c] * wv;
                s[m] += pr;
                b[m] += @abs(pr);
            }
        }
        for (0..rows_max) |m| {
            sum[m * out + o] = @reduce(.Add, s[m]);
            abs[m * out + o] = @reduce(.Add, b[m]);
        }
    }
    return .{ .sum = sum, .abs = abs };
}

/// The array `[rows, cols]` of kind `k` of host bits `h`, owned by `g`.
fn hostArray(g: *Graph, k: Kind, h: []const u16, r: usize, cols: usize) !Array {
    const sh = [_]c_int{ @intCast(r), @intCast(cols) };
    return g.adopt(mlx.mlx_array_new_data(h.ptr, &sh, 2, k.dtype()));
}

fn hostF32(x: Array) ![]const f32 {
    return (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..mlx.mlx_array_size(x)];
}

/// The largest |y - s| / bar over `y` `[m, out]` at `depth`.
fn worst(k: Kind, y: []const f32, sum: []const f64, abs: []const f64, depth: f64) f64 {
    var r: f64 = 0;
    for (y, sum[0..y.len], abs[0..y.len]) |v, s, ab| r = @max(r, @abs(@as(f64, v) - s) / bar(k, s, ab, depth));
    return r;
}

/// The kernel's y `[m, out]` for the first `m` rows of `x` (the fault in force), f32 on the host (in `a`).
fn kernelY(a: std.mem.Allocator, k: Kind, x: []const u16, w: Array, m: usize, in: usize) ![]f32 {
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const y = try dg.gemv(&g, try hostArray(&g, k, x[0 .. m * in], m, in), w);
    try ops.eval(y);
    return a.dupe(f32, try hostF32(y));
}

/// One shape of kind `k` at 1 ..= 6 rows against the float64 sum and MLX's matmul, then the red checks where `in` >=
/// 1024. Seeded x and w: values of kind `k` over [2^-7, 2) either sign.
fn shapeCase(rng: *Rng, k: Kind, sh: Shape) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const in: usize = sh.in;
    const out: usize = sh.out;
    const xh = try a.alloc(u16, rows_max * in);
    const wh = try a.alloc(u16, out * in);
    for (xh) |*v| v.* = rng.of(k);
    for (wh) |*v| v.* = rng.of(k);
    const want = try reference(a, k, xh, wh, in, out);
    var wg = Graph.init(gpa, mlx.gpuStream());
    defer wg.deinit();
    const w = try hostArray(&wg, k, wh, out, in);
    for (1..rows_max + 1) |m| {
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const x = try hostArray(&g, k, xh[0 .. m * in], m, in);
        try testing.expectEqual(@as(?c_int, @as(c_int, @intCast(m))), dg.rows(x, w));
        const y = try dg.gemv(&g, x, w);
        const ym = try g.astype(try g.linear(x, w, null), .float32);
        try ops.evalMany(&.{ y, ym });
        const y_sh = [_]c_int{ @intCast(m), @intCast(out) };
        try testing.expectEqualSlices(c_int, &y_sh, ops.shape(y));
        const yk = try hostF32(y);
        const yl = try hostF32(ym);
        const n = m * out;
        const depth = kernelDepth(m, sh.in, sh.out);
        const wk = worst(k, yk, want.sum[0..n], want.abs[0..n], depth);
        const wl = worst(k, yl, want.sum[0..n], want.abs[0..n], @floatFromInt(in));
        // one ulp of T in f32's order: 2^16 (bf16) or 2^13 (fp16) f32 places, at normal values
        const per_ulp: i64 = if (k == .bf16) 65536 else 8192;
        var differ: usize = 0;
        var ulps: i64 = 0;
        for (yk, yl) |p, q| {
            differ += @intFromBool(@as(u32, @bitCast(p)) != @as(u32, @bitCast(q)));
            ulps = @max(ulps, @divTrunc(@as(i64, @intCast(@abs(ordF32(p) - ordF32(q)))), per_ulp));
        }
        std.debug.print("hy4f small gemv {s} shape={s} in={d} out={d} M={d} depth={d} kernel_err/bar={d:.4} mlx_err/bar(any order)={d:.4} mlx_differ={d}/{d} max_ulp={d}\n", .{ @tagName(k), sh.name, in, out, m, depth, wk, wl, differ, n, ulps });
        try testing.expect(wk <= 1);
    }
    // the red checks at 6 rows (and the dropped row at 1): each misses the bar somewhere
    if (in < 1024) return;
    defer dg.fault = .none;
    for ([_]dg.Fault{ .k_split, .dropped_row, .bf16_out }) |f| for ([_]usize{ 1, rows_max }) |m| {
        if (f == .k_split and m == 1) continue;
        if (f == .bf16_out and k != .fp16) continue;
        dg.fault = f;
        const yf = try kernelY(a, k, xh, w, m, in);
        dg.fault = .none;
        const r = worst(k, yf, want.sum[0 .. m * out], want.abs[0 .. m * out], kernelDepth(m, sh.in, sh.out));
        std.debug.print("hy4f small gemv red {s} shape={s} M={d} fault={s} err/bar={d:.2}\n", .{ @tagName(k), sh.name, m, @tagName(f), r });
        try testing.expect(r > 1);
    };
}

// Bar: the module's doc. Every drafter shape at 1 ..= 6 rows within the kernel's bar; MLX's y against the any-order
// bar, the words where the two differ and their largest distance in bf16 ulps printed.
test "hy4f gpu: dfly gemv: every drafter shape at 1 ..= 6 rows matches the float64 sum within the f32-summation bar; MLX's matmul counted against it; a wrong split of in and a dropped row miss the bar" {
    if (gt.skip()) return error.SkipZigTest;
    var rng: Rng = .{ .s = 0x5eed_d1f1 };
    for (drafter_shapes) |sh| try shapeCase(&rng, .bf16, sh);
}

// The fp16 form (the turboderp repack's drafter: its EXL3 projections decoded to fp16), the same bar with fp16's
// rounding: every drafter shape at 1 ..= 6 rows within it, MLX's fp16 matmul counted against it; red checks as in bf16
// and the sum rounded to bf16 (the wrong output class), each missing the bar.
test "hy4f gpu: dfly gemv f16: every drafter shape at 1 ..= 6 rows of fp16 matches the float64 sum within the f32-summation bar at fp16's rounding; MLX's matmul counted against it; a wrong split of in, a dropped row and a bf16 output miss the bar" {
    if (gt.skip()) return error.SkipZigTest;
    var rng: Rng = .{ .s = 0x5eed_f160 };
    for (drafter_shapes) |sh| try shapeCase(&rng, .fp16, sh);
}

// What the kernel does not take: mixed dtypes (bf16 with fp16 either way, f32 with bf16), f32, a 7th row, an input width
// other than the weight's, a 3-D weight. `rows` is null and `gemv` refuses by name (the callers keep MLX's matmul
// there). fp16 with fp16 is taken.
test "hy4f gpu: small gemv refuses mixed dtypes, f32, 7 rows, a mismatched width and a 3-D weight, and takes fp16 with fp16" {
    if (gt.skip()) return error.SkipZigTest;
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const w = try g.zeros(&.{ 16, 32 }, .bfloat16);
    const wf = try g.zeros(&.{ 16, 32 }, .float32);
    const cases = [_][2]Array{
        .{ try g.zeros(&.{ 2, 32 }, .bfloat16), wf },
        .{ try g.zeros(&.{ 2, 32 }, .float32), w },
        .{ try g.zeros(&.{ 2, 32 }, .float32), wf },
        .{ try g.zeros(&.{ 2, 32 }, .float16), w },
        .{ try g.zeros(&.{ 2, 32 }, .bfloat16), try g.zeros(&.{ 16, 32 }, .float16) },
        .{ try g.zeros(&.{ 7, 32 }, .bfloat16), w },
        .{ try g.zeros(&.{ 1, 7, 32 }, .bfloat16), w },
        .{ try g.zeros(&.{ 2, 24 }, .bfloat16), w },
        .{ try g.zeros(&.{ 2, 32 }, .bfloat16), try g.zeros(&.{ 1, 16, 32 }, .bfloat16) },
    };
    for (cases) |cs| {
        try testing.expectEqual(@as(?c_int, null), dg.rows(cs[0], cs[1]));
        try testing.expectError(error.Hy4fSmallGemvShape, dg.gemv(&g, cs[0], cs[1]));
    }
    // a leading batch of 6 rows is taken, shaped as its input; fp16 with fp16 too
    const y = try dg.gemv(&g, try g.zeros(&.{ 2, 3, 32 }, .bfloat16), w);
    try testing.expectEqualSlices(c_int, &.{ 2, 3, 16 }, ops.shape(y));
    const wh = try g.zeros(&.{ 16, 32 }, .float16);
    try testing.expectEqual(@as(?c_int, 6), dg.rows(try g.zeros(&.{ 6, 32 }, .float16), wh));
    const yh = try dg.gemv(&g, try g.zeros(&.{ 1, 32 }, .float16), wh);
    try testing.expectEqualSlices(c_int, &.{ 1, 16 }, ops.shape(yh));
    try testing.expectEqual(ops.Dtype.float32, ops.dtype(yh));
}
