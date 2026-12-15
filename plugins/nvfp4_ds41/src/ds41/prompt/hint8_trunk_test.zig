//! `NVFP4_DS41_PF_INT8=5` (pf_int8.zig): the HINT8-RF trunk (`I8-H256-RF`) against the HINT8 standard (int8-paper
//! `draft/hint8-hint4l-standard.md`: Retrofit sources, Rotation, Quantizer, Accumulation and fold), written here on the
//! host from the standard's text (`Std`), at the release's shapes:
//!   H1. the load's weights (`hint8Of`: TurboNAX convertLinear from the MXFP8 rows) equal the standard's codes and
//!       scales bit for bit at every site's [N, K];
//!   H2. the convert at MXFP8 scale byte 0 (2^-127, a subnormal f32) and the e4m3 edge codes;
//!   H3. the activations (`quantizeAct`: TurboNAX quantizeI8) equal the standard's codes and scales bit for bit at
//!       every site's K and at M = 8,191 (a KLD pass) and 16,384 (the standard cell);
//!   H4. each site's GEMM (`applyHint8`) equals the standard's fold of the standard's codes bit for bit (sampled rows,
//!       every column), and its float64 distance stays under a bound the planted input (rows a row late) breaks;
//!   H5. the bill: a level-5 load builds what `residentBytes` bills, a 1,200-row prompt runs it, a planted builder fails.
//! Two plants must disagree with what the kernels give: the rotation with its butterflies' bits taken high to low (where a
//! block's sums round: H2, H3), and the scale as a x f32(1/127) instead of a / 127 (H1, H3).
//! The oracle and the host helpers are public for the producer-epilogue tests (hint8_epi_test.zig).

const std = @import("std");
const env = @import("../../env.zig");
const mlx = @import("mlx_serve").mlx;
const device = @import("mlx_serve").mlx_device;
const dsv41 = @import("../deepseek_v41.zig");
const pfint8 = @import("pf_int8.zig");
const fixture = @import("../decode/fixture.zig");

const testing = std.testing;
const A = mlx.mlx_array;
const Slot = pfint8.Slot;

pub fn skip() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu() or !device.naxAvailable();
}

/// The release's [N, K] of each site (design 3.2).
fn releaseShape(s: Slot) [2]usize {
    return switch (s) {
        .q_kv => .{ 1792, 5120 },
        .wq_b => .{ 32768, 1280 },
        .wo_b => .{ 5120, 8192 },
        .shared_gu => .{ 4608, 5120 },
        .shared_down => .{ 5120, 2304 },
    };
}

// ── the HINT8 standard on the host ──

pub const Std = struct {
    /// The scale floor: the f32 nearest 1e-20.
    pub const floor: f32 = @bitCast(@as(u32, 0x1E3CE508));
    /// f32(1/sqrt(256)).
    const inv_sqrt256: f32 = @bitCast(@as(u32, 0x3D800000));

    /// `standard`: the standard. The plants: `reversed`, the butterflies bit 7 down to 0 (the same transform in real
    /// arithmetic, other f32 roundings where a block's sums round: never on MXFP8 rows, whose block sums are exact in
    /// f32); `reciprocal`, s = a x f32(1/127) in place of a / 127 (named non-conforming in the Quantizer section).
    pub const Variant = enum { standard, reversed, reciprocal };
    const recip127: f32 = 1.0 / 127.0;

    pub fn splitmix64(k: u64) u64 {
        var z = k +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    /// H256 on one row, in place, in f32: column k times sigma[k] (-1 where splitmix64(k) is odd), the butterflies of
    /// each 256-block, then every value once times f32(1/16).
    pub fn rotate(row: []f32, variant: Variant) void {
        for (row, 0..) |*v, k| {
            if (splitmix64(k) & 1 != 0) v.* = -v.*;
        }
        var base: usize = 0;
        while (base < row.len) : (base += 256) {
            const b = row[base..][0..256];
            for (0..8) |jj| {
                const j: u3 = @intCast(if (variant != .reversed) jj else 7 - jj);
                const step = @as(usize, 1) << j;
                for (0..256) |i| {
                    if (i & step != 0) continue;
                    const p = b[i];
                    const r = b[i + step];
                    b[i] = p + r;
                    b[i + step] = p - r;
                }
            }
        }
        for (row) |*v| v.* *= inv_sqrt256;
    }

    /// rint: round half to even.
    fn rint(x: f32) f32 {
        if (@abs(x - @trunc(x)) == 0.5) return 2 * @round(x / 2);
        return @round(x);
    }

    /// The RF quantizer on one rotated row: s = max(a / 127, floor), inv = 1 / s (each one correctly rounded f32
    /// division), q = clamp(rint(f32(v x inv)), -127, 127). Returns s.
    pub fn quantRow(v: []const f32, q: []i8, variant: Variant) f32 {
        var a: f32 = 0;
        for (v) |x| a = @max(a, @abs(x));
        const s = @max(if (variant == .reciprocal) a * recip127 else a / 127.0, floor);
        const inv = 1.0 / s;
        for (v, q) |x, *o| o.* = @intFromFloat(std.math.clamp(rint(x * inv), -127.0, 127.0));
        return s;
    }

    /// e4m3(b): sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 subnormal. NaN codes (0x7F, 0xFF) are
    /// outside the format.
    pub fn e4m3(b: u8) f32 {
        const e: i32 = (b >> 3) & 15;
        const m: f32 = @floatFromInt(b & 7);
        const mag = if (e == 0) std.math.ldexp(m, -9) else std.math.ldexp(8 + m, e - 10);
        return if (b & 0x80 != 0) -mag else mag;
    }

    /// The MXFP8 retrofit: x[k] = 2^(e[k/32] - 127) x e4m3(b[k]), exact; e = 0 is 2^-127 (kept subnormal).
    pub fn mxfp8Row(w: []const u32, e: []const u8, out: []f32) void {
        for (out, 0..) |*x, k| {
            const b: u8 = @truncate(w[k / 4] >> @intCast(8 * (k % 4)));
            x.* = std.math.ldexp(e4m3(b), @as(i32, e[k / 32]) - 127);
        }
    }

    /// T = bf16, round to nearest even.
    pub fn bf16(x: f32) u16 {
        const b: u32 = @bitCast(x);
        return @truncate((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
    }

    /// The RF reference fold of a row of codes `qx` (scale `xs`) and a weight row `qw` (scale `ws`), as bf16:
    /// y = T((float(C) x xs) x ws), C the exact int32 sum.
    pub fn fold(qx: []const i8, xs: f32, qw: []const i8, ws: f32) u16 {
        var c: i32 = 0;
        for (qx, qw) |a, b| c += @as(i32, a) * b;
        return bf16((@as(f32, @floatFromInt(c)) * xs) * ws);
    }
};

test "dsv41 pf int8 hint8 standard oracle: e4m3 edge values, the floor, rint and a known rotation" {
    try testing.expectEqual(@as(f32, 448), Std.e4m3(0x7E));
    try testing.expectEqual(@as(f32, -448), Std.e4m3(0xFE));
    try testing.expectEqual(std.math.ldexp(@as(f32, 1), -9), Std.e4m3(0x01));
    try testing.expectEqual(std.math.ldexp(@as(f32, 1), -6), Std.e4m3(0x08));
    try testing.expectEqual(@as(u32, 0x00400000), @as(u32, @bitCast(std.math.ldexp(Std.e4m3(0x38), -127)))); // 1 x 2^-127
    try testing.expectEqual(@as(f32, 2), Std.rint(2.5));
    try testing.expectEqual(@as(f32, 4), Std.rint(3.5));
    try testing.expectEqual(@as(f32, -2), Std.rint(-2.5));
    try testing.expectEqual(@as(f32, 3), Std.rint(2.6));
    // A unit spike at column 0 rotates to sigma[0] / 16 in every place of its block.
    var row: [256]f32 = @splat(0);
    row[0] = 1;
    Std.rotate(&row, .standard);
    const s0: f32 = if (Std.splitmix64(0) & 1 == 0) 1 else -1;
    for (row) |v| try testing.expectEqual(s0 / 16, v);
    var q: [256]i8 = undefined;
    _ = Std.quantRow(&row, &q, .standard);
    for (q) |c| try testing.expectEqual(@as(i8, if (s0 > 0) 127 else -127), c);
    const zero: [256]f32 = @splat(0);
    try testing.expectEqual(@as(u32, 0x1E3CE508), @as(u32, @bitCast(Std.quantRow(&zero, &q, .standard))));
}

// ── host copies ──

pub fn hostBytes(sc: *dsv41.Scope, a: A) ![]u8 {
    const v = if (mlx.mlx_array_dtype(a) == .uint8) a else try sc.view(a, .uint8);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, v, false, sc.s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_uint8(c) orelse return error.NoData;
    return testing.allocator.dupe(u8, p[0..mlx.mlx_array_size(c)]);
}

pub fn hostU32(sc: *dsv41.Scope, a: A) ![]u32 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, a, false, sc.s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_uint32(c) orelse return error.NoData;
    return testing.allocator.dupe(u32, p[0..mlx.mlx_array_size(c)]);
}

/// bf16 `a`'s bits.
pub fn hostU16(sc: *dsv41.Scope, a: A) ![]u16 {
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, try sc.view(a, .uint16), false, sc.s));
    try mlx.check(mlx.mlx_array_eval(c));
    const p = mlx.mlx_array_data_uint16(c) orelse return error.NoData;
    return testing.allocator.dupe(u16, p[0..mlx.mlx_array_size(c)]);
}

pub fn i8s(b: []const u8) []const i8 {
    return @ptrCast(b);
}

pub fn bitsEq(a: f32, b: f32) bool {
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b));
}

/// An operand quantized by `Std`, RF: codes [rows, K] and a scale a row.
pub const Ref = struct {
    q: []i8,
    s: []f32,

    pub fn deinit(r: *Ref) void {
        testing.allocator.free(r.q);
        testing.allocator.free(r.s);
    }
};

/// Codes and scales of `rows` x `k` row values given by `rowOf(ctx, r, out)`, by `variant`.
pub fn reference(variant: Std.Variant, rows: usize, k: usize, ctx: anytype, comptime rowOf: fn (@TypeOf(ctx), usize, []f32) void) !Ref {
    const gpa = testing.allocator;
    const q = try gpa.alloc(i8, rows * k);
    errdefer gpa.free(q);
    const s = try gpa.alloc(f32, rows);
    errdefer gpa.free(s);
    const row = try gpa.alloc(f32, k);
    defer gpa.free(row);
    for (0..rows) |r| {
        rowOf(ctx, r, row);
        Std.rotate(row, variant);
        s[r] = Std.quantRow(row, q[r * k ..][0..k], variant);
    }
    return .{ .q = q, .s = s };
}

pub const Diff = struct { codes: usize = 0, scales: usize = 0 };

/// Codes and scales of a kernel (`q` [rows, K], `s` [rows]) against a reference over its rows.
pub fn diff(q: []const i8, s: []const f32, ref: *const Ref) Diff {
    var d: Diff = .{};
    for (q[0..ref.q.len], ref.q) |a, b| d.codes += @intFromBool(a != b);
    for (s[0..ref.s.len], ref.s) |a, b| d.scales += @intFromBool(!bitsEq(a, b));
    return d;
}

/// The two plants' distances from what a kernel gave.
pub const Plants = struct {
    rev: Diff = .{},
    rcp: Diff = .{},

    pub fn add(p: *Plants, o: Plants) void {
        p.rev.codes += o.rev.codes;
        p.rev.scales += o.rev.scales;
        p.rcp.codes += o.rcp.codes;
        p.rcp.scales += o.rcp.scales;
    }

    /// The plants of the first `rows` rows of a kernel's `q`, `s` over the rows `rowOf(ctx, ..)` gives.
    pub fn over(q: []const i8, s: []const f32, rows: usize, k: usize, ctx: anytype, comptime rowOf: fn (@TypeOf(ctx), usize, []f32) void) !Plants {
        var p: Plants = .{};
        for ([_]Std.Variant{ .reversed, .reciprocal }, [_]*Diff{ &p.rev, &p.rcp }) |v, pd| {
            var ref = try reference(v, rows, k, ctx, rowOf);
            defer ref.deinit();
            pd.* = diff(q, s, &ref);
        }
        return p;
    }
};

/// An MXFP8 weight's rows on the host.
pub const MxRows = struct {
    w: []const u32,
    e: []const u8,
    k: usize,

    pub fn row(self: MxRows, r: usize, out: []f32) void {
        Std.mxfp8Row(self.w[r * (self.k / 4) ..][0 .. self.k / 4], self.e[r * (self.k / 32) ..][0 .. self.k / 32], out);
    }
};

/// A bf16 operand's rows on the host.
pub const Bf16Rows = struct {
    x: []const u16,
    k: usize,

    pub fn row(self: Bf16Rows, r: usize, out: []f32) void {
        for (out, self.x[r * self.k ..][0..self.k]) |*o, b| o.* = @bitCast(@as(u32, b) << 16);
    }
};

/// Weight `l` converted by `hint8Of` against the standard: every code and scale equal (checked here); the plants'
/// differences returned for the caller's check.
fn checkConvert(sc: *dsv41.Scope, l: *const dsv41.Lin, label: []const u8) !Plants {
    const gpa = testing.allocator;
    const sh = mlx.getShape(l.w);
    const n: usize = @intCast(sh[0]);
    const k: usize = @as(usize, @intCast(sh[1])) * 4;
    const w = try hostU32(sc, l.w);
    defer gpa.free(w);
    const e = try hostBytes(sc, l.s);
    defer gpa.free(e);
    const src: MxRows = .{ .w = w, .e = e, .k = k };
    var h = (try pfint8.hint8Of(sc, l)) orelse return error.TestUnexpectedResult;
    defer h.deinit();
    try testing.expect(h.n == n and h.k == k);
    const q = try hostBytes(sc, h.q);
    defer gpa.free(q);
    const s = try dsv41.hostF32(h.s);
    defer gpa.free(s);
    var std_ref = try reference(.standard, n, k, src, MxRows.row);
    defer std_ref.deinit();
    try testing.expectEqual(std_ref.s.len, s.len);
    const d = diff(i8s(q), s, &std_ref);
    const p = try Plants.over(i8s(q), s, n, k, src, MxRows.row);
    std.debug.print("[hint8] convert {s} [{d}, {d}] " ++ pfint8.FORMAT_NAME ++ ": {d} of {d} codes and {d} of {d} scales differ from the standard; plants: reversed order {d} codes {d} scales, a x (1/127) {d} codes {d} scales\n", .{ label, n, k, d.codes, q.len, d.scales, s.len, p.rev.codes, p.rev.scales, p.rcp.codes, p.rcp.scales });
    try testing.expectEqual(Diff{}, d);
    return p;
}

// The release-shape MXFP8 rows sum exactly in f32 inside a 256-block, so the reversed-order plant cannot differ there
// (reported, not required; H2's wide-exponent rows and H3's activations require it); the reciprocal-scale plant must.
test "dsv41 pf int8 hint8 H1: the load's HINT8-RF weights (convertLinear from the MXFP8 rows) equal the standard's codes and scales bit for bit at every site's release shape; the planted a x (1/127) scale does not" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(20);
    var sc = dsv41.Scope.init(gpa, fx.m.s);
    defer sc.deinit();
    var p: Plants = .{};
    for (std.enums.values(Slot)) |s| {
        const l = pfint8.slotLin(ly, s) orelse return error.TestUnexpectedResult;
        const sh = mlx.getShape(l.w);
        const nk = releaseShape(s);
        try testing.expect(@as(usize, @intCast(sh[0])) == nk[0] and @as(usize, @intCast(sh[1])) * 4 == nk[1]);
        p.add(try checkConvert(&sc, l, pfint8.slotName(s)));
    }
    try testing.expect(p.rcp.codes + p.rcp.scales > 0);
}

test "dsv41 pf int8 hint8 H2: the MXFP8 to HINT8-RF convert at scale byte 0 (2^-127, subnormal) and the e4m3 edge codes equals the standard's; a row of byte-0 scales takes the floor and codes 0" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const n = 8;
    const k = 5120;
    // Every e4m3 code but the two NaNs, in turn.
    const codes = comptime blk: {
        var c: [254]u8 = undefined;
        var i: usize = 0;
        for (0..256) |b| {
            if (b == 0x7F or b == 0xFF) continue;
            c[i] = @intCast(b);
            i += 1;
        }
        break :blk c;
    };
    var wb: [n * k]u8 = undefined;
    var eb: [n * (k / 32)]u8 = undefined;
    for (0..n) |r| for (0..k) |c| {
        const g = c / 32;
        wb[r * k + c] = switch (r) {
            1 => if (c % 2 == 0) 0x7E else 0xFE, // the largest magnitudes, under byte 0
            4 => if (c % 2 == 0) 0x00 else 0x80, // +0 and -0
            5 => @intCast(1 + c % 7 + (c % 2) * 0x80), // the e4m3 subnormals
            else => codes[(c * 37 + r * 11) % codes.len],
        };
        eb[r * (k / 32) + g] = switch (r) {
            0, 1 => 0, // every group 2^-127
            2 => if (g < 8) 0 else 127, // the first 256-block at 2^-127, the rest at 2^0
            3 => 1, // 2^-126, the smallest normal
            4, 5 => 127,
            6 => 200,
            else => @intCast((g * 13) % 200), // 0 .. 199 across the row
        };
    };
    var w32: [n * k / 4]u32 = undefined;
    for (&w32, 0..) |*x, i| x.* = std.mem.readInt(u32, wb[i * 4 ..][0..4], .little);
    const wa = mlx.mlx_array_new_data(&w32, &[_]c_int{ n, k / 4 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(wa);
    const ea = mlx.mlx_array_new_data(&eb, &[_]c_int{ n, k / 32 }, 2, .uint8);
    defer _ = mlx.mlx_array_free(ea);
    const l: dsv41.Lin = .{ .w = wa, .s = ea, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const plants = try checkConvert(&sc, &l, "scale-byte-0 rows");
    var h = (try pfint8.hint8Of(&sc, &l)).?;
    defer h.deinit();
    const q = try hostBytes(&sc, h.q);
    defer gpa.free(q);
    const s = try dsv41.hostF32(h.s);
    defer gpa.free(s);
    // Rows 0 and 1 (every scale byte 0) and row 4 (+0 and -0): the floor, codes 0. (A flushed 2^-127 would give the
    // same: the values sit far under the floor x 127.)
    for ([_]usize{ 0, 1, 4 }) |r| {
        try testing.expectEqual(@as(u32, 0x1E3CE508), @as(u32, @bitCast(s[r])));
        for (q[r * k ..][0..k]) |c| try testing.expectEqual(@as(u8, 0), c);
    }
    for (s) |v| try testing.expect(std.math.isFinite(v) and v > 0);
    // Rows 6 and 7 span exponents wide enough that a block's sums round: the reversed-order plant must differ.
    try testing.expect(plants.rev.codes + plants.rev.scales > 0);
}

/// Edge rows `activations` puts first.
pub const n_edge = 8;

/// `[m, k]` bf16 activations: `n_edge` edge rows (0: zero; 1: a spike of 1,000 and one of -3; 2: bf16 subnormals of
/// both signs; 3-7: full bf16 mantissas over exponents 2^-20 to 2^20, where a block's sums round, so the rotation's
/// order shows) over N(0, 1) rows. The caller frees.
pub fn activations(fx: *fixture.Fixture, sc: *dsv41.Scope, m: usize, k: usize) !A {
    const gpa = testing.allocator;
    const edge = try gpa.alloc(u16, n_edge * k);
    defer gpa.free(edge);
    @memset(edge, 0);
    edge[k + 7] = 0x447A; // 1,000
    edge[2 * k - 1] = 0xC040; // -3
    for (edge[2 * k ..][0..k], 0..) |*b, c| b.* = @intCast(1 + c % 127 + (c % 2) * 0x8000);
    for (3..n_edge) |r| for (edge[r * k ..][0..k], 0..) |*b, c| {
        const h = c * 2654435761 + r * 40503;
        const exp: usize = 107 + (h >> 7) % 41; // 2^-20 .. 2^20
        b.* = @intCast(((h >> 3) % 2) << 15 | exp << 7 | (h >> 11) % 128);
    };
    const e = mlx.mlx_array_new_data(edge.ptr, &[_]c_int{ n_edge, @intCast(k) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(e);
    const rest = try sc.keep(try fx.normal(&.{ @intCast(m - n_edge), @intCast(k) }, .bfloat16, 0, 1));
    var o = mlx.mlx_array_new();
    const vec = mlx.mlx_vector_array_new_data(&[_]A{ e, rest }, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, sc.s));
    try mlx.check(mlx.mlx_array_eval(o));
    return o;
}

pub const pass_rows = [_]usize{ 8191, 16384 };
const site_ks = [_]usize{ 5120, 1280, 8192, 2304 };

/// A kernel's RF activation codes `q` [m, k] and scales `s` [m] against the standard over every row, and both plants
/// over the first 512 rows (the wide edge rows among them); prints, checks equality and returns the plants.
pub fn checkAct(label: []const u8, x16: []const u16, m: usize, k: usize, q: []const i8, s: []const f32) !Plants {
    const src: Bf16Rows = .{ .x = x16, .k = k };
    var std_ref = try reference(.standard, m, k, src, Bf16Rows.row);
    defer std_ref.deinit();
    try testing.expectEqual(std_ref.s.len, s.len);
    try testing.expectEqual(std_ref.q.len, q.len);
    const d = diff(q, s, &std_ref);
    const pr = 512;
    const p = try Plants.over(q, s, pr, k, src, Bf16Rows.row);
    std.debug.print("[hint8] {s} [{d}, {d}] " ++ pfint8.FORMAT_NAME ++ ": {d} of {d} codes and {d} of {d} scales differ from the standard; plants (first {d} rows): reversed order {d} codes {d} scales, a x (1/127) {d} codes {d} scales\n", .{ label, m, k, d.codes, q.len, d.scales, s.len, pr, p.rev.codes, p.rev.scales, p.rcp.codes, p.rcp.scales });
    try testing.expectEqual(Diff{}, d);
    return p;
}

test "dsv41 pf int8 hint8 H3: the activations (quantizeI8, a separate pass) equal the standard's codes and scales bit for bit at every site's K, at 8,191 and 16,384 rows; the planted wrong-order rotation and a x (1/127) scale do not" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    var rcp_total: usize = 0;
    for (pass_rows) |m| for (site_ks) |k| {
        var sc = dsv41.Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        const x = try sc.keep(try activations(fx, &sc, m, k));
        const xb = try hostU16(&sc, x);
        defer gpa.free(xb);
        var xq = try pfint8.quantizeAct(&sc, x);
        defer xq.deinit();
        const q = try hostBytes(&sc, xq.q);
        defer gpa.free(q);
        const s = try dsv41.hostF32(xq.s);
        defer gpa.free(s);
        const p = try checkAct("activations quantizeI8", xb, m, k, i8s(q), s);
        rcp_total += p.rcp.codes + p.rcp.scales;
        try testing.expect(p.rev.codes + p.rev.scales > 0);
        // The edge rows: the zero row and the subnormal row take the floor and codes 0.
        for ([_]usize{ 0, 2 }) |r| {
            try testing.expectEqual(@as(u32, 0x1E3CE508), @as(u32, @bitCast(s[r])));
            for (q[r * k ..][0..k]) |c| try testing.expectEqual(@as(u8, 0), c);
        }
    };
    try testing.expect(rcp_total > 0);
}

/// Relative l2 of `y` against `t`.
fn relL2(y: []const f64, t: []const f64) f64 {
    var e: f64 = 0;
    var n: f64 = 0;
    for (y, t) |a, b| {
        e += (a - b) * (a - b);
        n += b * b;
    }
    return @sqrt(e / n);
}

/// The float64 distance bound of H4: HINT8-RF at these shapes sits near 0.9-1.0% on N(0, 1) inputs (gate 1717); a GEMM
/// reading the wrong rows sits near 140%.
const l2_bound = 0.03;

test "dsv41 pf int8 hint8 H4: each site's GEMM (applyHint8) equals the standard's fold of the standard's codes bit for bit at 8,191 and 16,384 rows and sits under the float64 bound; the planted input (rows a row late) fails both" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const fx = try fixture.Fixture.init(gpa, .{ .lo = 20, .hi = 21, .experts = 8, .ctx = 0 });
    defer fx.deinit();
    const ly = fx.layer(20);
    for (std.enums.values(Slot)) |site| {
        var sc = dsv41.Scope.init(gpa, fx.m.s);
        defer sc.deinit();
        const l = pfint8.slotLin(ly, site).?;
        const n: usize = @intCast(mlx.getShape(l.w)[0]);
        const k: usize = @as(usize, @intCast(mlx.getShape(l.w)[1])) * 4;
        const w = try hostU32(&sc, l.w);
        defer gpa.free(w);
        const e = try hostBytes(&sc, l.s);
        defer gpa.free(e);
        const wsrc: MxRows = .{ .w = w, .e = e, .k = k };
        // The exact weight in float64, row-major [n, k].
        const wx = try gpa.alloc(f64, n * k);
        defer gpa.free(wx);
        {
            const row = try gpa.alloc(f32, k);
            defer gpa.free(row);
            for (0..n) |r| {
                wsrc.row(r, row);
                for (wx[r * k ..][0..k], row) |*o, v| o.* = v;
            }
        }
        var wr = try reference(.standard, n, k, wsrc, MxRows.row);
        defer wr.deinit();
        var h = (try pfint8.hint8Of(&sc, l)).?;
        defer h.deinit();

        for (pass_rows) |m| {
            const x = try sc.keep(try activations(fx, &sc, m, k));
            const xb = try hostU16(&sc, x);
            defer gpa.free(xb);
            const xsrc: Bf16Rows = .{ .x = xb, .k = k };
            const rows = [_]usize{ 0, 1, 2, 4095, m - 2, m - 1 };
            var ids: [rows.len]i32 = undefined;
            for (&ids, rows) |*d, r| d.* = @intCast(r);
            const idx = try sc.ints(&ids, &.{rows.len});
            // float64 truth over the sampled rows, every column.
            const t = try gpa.alloc(f64, rows.len * n);
            defer gpa.free(t);
            {
                const xr = try gpa.alloc(f32, k);
                defer gpa.free(xr);
                for (rows, 0..) |r, i| {
                    xsrc.row(r, xr);
                    for (0..n) |j| {
                        var acc: f64 = 0;
                        for (xr, wx[j * k ..][0..k]) |a, b| acc += @as(f64, a) * b;
                        t[i * n + j] = acc;
                    }
                }
            }
            // The served exact path (MLX's mxfp8 matmul), for the record.
            const ex = try dsv41.hostF32(try sc.take(try l.apply(&sc, x), idx, 0));
            defer gpa.free(ex);
            const ex64 = try gpa.alloc(f64, ex.len);
            defer gpa.free(ex64);
            for (ex64, ex) |*o, v| o.* = v;
            const exact_l2 = relL2(ex64, t);

            // The standard's codes of the sampled rows, and its fold.
            const SampleRows = struct {
                src: Bf16Rows,
                rows: []const usize,
                fn row(self: @This(), i: usize, out: []f32) void {
                    self.src.row(self.rows[i], out);
                }
            };
            var xr = try reference(.standard, rows.len, k, SampleRows{ .src = xsrc, .rows = &rows }, SampleRows.row);
            defer xr.deinit();
            const want = try gpa.alloc(u16, rows.len * n);
            defer gpa.free(want);
            for (0..rows.len) |i| for (0..n) |j| {
                want[i * n + j] = Std.fold(xr.q[i * k ..][0..k], xr.s[i], wr.q[j * k ..][0..k], wr.s[j]);
            };
            for ([_]bool{ false, true }) |plant| {
                if (plant and m != pass_rows[0]) continue;
                pfint8.trunk_plant = plant;
                defer pfint8.trunk_plant = false;
                const y = (try pfint8.applyHint8(&sc, &h, x, .bfloat16, pfint8.slotName(site))) orelse return error.TestUnexpectedResult;
                const got = try hostU16(&sc, try sc.take(y, idx, 0));
                defer gpa.free(got);
                var moved: usize = 0;
                for (got, want) |a, b| moved += @intFromBool(a != b);
                const y64 = try gpa.alloc(f64, got.len);
                defer gpa.free(y64);
                for (y64, got) |*o, b| o.* = @as(f32, @bitCast(@as(u32, b) << 16));
                const l2 = relL2(y64, t);
                std.debug.print("[hint8] gemm {s} [{d}, {d}] M={d} " ++ pfint8.FORMAT_NAME ++ "{s}: {d} of {d} outputs differ from the standard's fold; float64 rel l2 {e:.4} (served exact path {e:.4}; bound {d})\n", .{ pfint8.slotName(site), n, k, m, if (plant) " PLANTED rows a row late" else "", moved, got.len, l2, exact_l2, l2_bound });
                if (plant) {
                    try testing.expect(moved > 0);
                    try testing.expect(!(l2 <= l2_bound));
                } else {
                    try testing.expectEqual(@as(usize, 0), moved);
                    try testing.expect(l2 <= l2_bound);
                }
            }
        }
    }
}

fn tokens(n: usize, salt: usize, vocab: usize) ![]u32 {
    const p = try testing.allocator.alloc(u32, n);
    for (p, 0..) |*t, i| t.* = @intCast((i * 7919 + salt * 104729 + 11) % vocab);
    return p;
}

test "dsv41 pf int8 hint8 H5: level 5 loads the encoder layers' five sites on HINT8-RF as the bill says, a 1,200-row prompt runs them, nothing is built after load, and a builder planted one layer past the plan fails the load" {
    if (skip()) return error.SkipZigTest;
    const gpa = testing.allocator;
    const lv = env.override(.NVFP4_DS41_PF_INT8, "5");
    defer lv.restore();
    const live = pfint8.live.load(.monotonic);
    {
        const fx = try fixture.Fixture.initFull(gpa, 8, 1024, 50);
        defer fx.deinit();
        const t = &fx.m.trunk8;
        try testing.expect(t.plan.hint8());
        try testing.expectEqual(@as(usize, 3), t.plan.layers);
        try testing.expectEqual(@as(usize, 15), t.count());
        try testing.expectEqual(pfint8.residentBytes(&fx.m.cfg), t.bytes());
        try testing.expect(t.bytes() > 0);
        for (t.w) |*e| if (e.*) |*x| try testing.expect(x.* == .hint8);
        const p = try tokens(1200, 0, fx.m.vocab);
        defer gpa.free(p);
        const calls = pfint8.trunk_calls.load(.monotonic);
        try dsv41.reset(fx.m, gpa);
        const y = try dsv41.extendResumable(fx.m, gpa, p, null);
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        try testing.expect(pfint8.trunk_calls.load(.monotonic) > calls);
        try testing.expectEqual(live + 15, pfint8.live.load(.monotonic));
    }
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
    pfint8.plan_plant = true;
    defer pfint8.plan_plant = false;
    try testing.expectError(error.Dsv41Int8OverBill, fixture.Fixture.initFull(gpa, 8, 1024, 60));
    try testing.expectEqual(live, pfint8.live.load(.monotonic));
}
