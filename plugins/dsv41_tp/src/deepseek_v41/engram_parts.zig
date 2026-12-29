//! The Engram projection of up to `max_rows` rows, half of its outputs on each rank of a pair: the halves are gathered once.
//!
//! The words are the whole product's. MLX runs one mxfp8 row whose K is a multiple of 256 on `fp_qmv_fast` whatever the
//! number of outputs N (quantized.cpp `dispatch_qmm_t`: below six rows no choice reads N): a simdgroup computes 4 outputs, lane
//! l adds columns 8 l + 256 i in the order of i, then `simd_sum`. N sets the number of threadgroups, and a multiple of 8 fills
//! them. So a half starts and ends at a multiple of `tile`; any other weight keeps the whole product.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const Lin = dsv41.Lin;

/// The outputs of one of MLX's threadgroups.
pub const tile = 8;

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn outputs(l: *const Lin) usize {
    return @intCast(mlx.getShape(l.w)[0]);
}

/// Whether `ranks` equal parts of `l`'s outputs over one row have the whole product's words.
fn cuts(l: *const Lin, ranks: usize) bool {
    if (l.s.ctx == null or l.b.ctx != null or l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return false;
    const w = mlx.getShape(l.w);
    return w.len == 2 and @mod(w[1] * 4, 256) == 0 and outputs(l) % (tile * ranks) == 0;
}

fn oneRow(x: A) bool {
    const sh = mlx.getShape(x);
    return sh.len == 2 and sh[0] == 1;
}

/// Outputs `[lo, hi)` of `l`: a view of the weight's rows.
pub fn view(sc: *Scope, l: *const Lin, lo: usize, hi: usize) !Lin {
    std.debug.assert(lo % tile == 0 and hi % tile == 0 and lo < hi);
    return .{ .w = try sc.slice(l.w, 0, lo, hi), .s = try sc.slice(l.s, 0, lo, hi), .qp = l.qp };
}

/// The part of `l` that rank `rank` of `ranks` computes; null, on every rank alike, where all compute the whole product.
pub fn mine(sc: *Scope, l: *const Lin, rank: usize, ranks: usize) !?Lin {
    if (ranks < 2 or !cuts(l, ranks)) return null;
    const n = outputs(l) / ranks;
    return try view(sc, l, rank * n, (rank + 1) * n);
}

/// The most rows of a step that take halves. The product reads the whole weight at any width.
pub const max_rows = 8;

/// The rows `[R, ranks * n]` from each rank's part `[R, n]`, which `stream` holds behind the sums before it (`halved`).
pub fn join(sc: *Scope, m: *const dsv41.Dsv41Model, part: A, stream: A) !A {
    const sh = mlx.getShape(part);
    const all = try dsv41.tpGather(sc, (try sc.beside(stream, part))[1]);
    const ranks = ci(m.tp.size);
    return sc.reshape(try sc.transpose(try sc.reshape(all, &.{ ranks, sh[0], sh[1] }), &.{ 1, 0, 2 }), &.{ sh[0], ranks * sh[1] });
}

/// The whole product over the row `x` from each rank's `half` (`mine`); `stream`, the hidden state the row is for, holds the
/// gather behind the sums before it on both ranks, whatever order MLX walks the graph in. Null for more rows.
pub fn halved(sc: *Scope, half: *const Lin, x: A, stream: A) !?A {
    if (!oneRow(x)) return null;
    return try sc.reshape(try dsv41.tpGather(sc, (try sc.beside(stream, try half.apply(sc, x)))[1]), &.{ 1, -1 });
}

const testing = std.testing;

pub const Sample = struct { l: Lin, x: A };

/// An mxfp8 weight `[n, k]` without infinities and a bf16 row `[1, k]`, evaluated. For tests.
pub fn sample(sc: *Scope, rnd: std.Random, n: usize, k: usize) !Sample {
    const gpa = std.heap.c_allocator;
    const codes = try gpa.alloc(u32, n * k / 4);
    defer gpa.free(codes);
    for (codes) |*c| c.* = rnd.int(u32) & 0xBFBFBFBF;
    const scales = try gpa.alloc(u8, n * k / 32);
    defer gpa.free(scales);
    for (scales) |*s| s.* = 0x76 + @as(u8, rnd.int(u2));
    const row = try gpa.alloc(u16, k);
    defer gpa.free(row);
    for (row) |*v| v.* = (rnd.int(u16) & 0x83FF) + 0x3C00;
    return .{ .l = .{
        .w = try sc.keep(mlx.mlx_array_new_data(codes.ptr, &[_]c_int{ ci(n), ci(k / 4) }, 2, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &[_]c_int{ ci(n), ci(k / 32) }, 2, .uint8)),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    }, .x = try sc.keep(mlx.mlx_array_new_data(row.ptr, &[_]c_int{ 1, ci(k) }, 2, .bfloat16)) };
}

test "dsv41_tp engram halves: only a one-row mxfp8 product whose tiles divide is cut" {
    var sc = Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    var rnd: std.Random.DefaultPrng = .init(1);
    const a = try sample(&sc, rnd.random(), 32, 256);
    try testing.expect(cuts(&a.l, 2) and oneRow(a.x));
    try testing.expect(!oneRow(try sc.concat(&.{ a.x, a.x }, 0)));
    try testing.expect(!cuts(&.{ .w = a.l.w }, 2));
    const odd = try sample(&sc, rnd.random(), 24, 256);
    try testing.expect(cuts(&odd.l, 1) and !cuts(&odd.l, 2));
    const narrow = try sample(&sc, rnd.random(), 32, 128);
    try testing.expect(!cuts(&narrow.l, 2));
}
