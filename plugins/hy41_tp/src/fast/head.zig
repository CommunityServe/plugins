//! The output head's product: 8-bit codes, summed and returned in F32, since neighbouring logits of 16 and more tie in BF16. No kernel of its
//! own: MLX has one for the matrix unit, but takes it from 12 rows on. A few rows are quicker by its vector kernel, and nearer.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const ops = kit.mlx_ops;
const Array = l.Array;

/// Rows a product has at least, but for a few.
pub const least = 16;

/// `x` `[R, k]` times the matrix `w` of 8 bits, F32 `[R, n]`.
pub fn times(g: *l.Graph, w: l.Packed, x: Array, bits: c_int) !Array {
    const rows, const k = ops.shape(x)[0..2].*;
    const wide = try g.astype(x, .float32);
    if (rows <= l.Packed.few or rows >= least) return g.qmm(wide, w.w, w.scales, w.biases, l.Packed.group, bits);
    const full = try g.concat(&.{ wide, try g.zeros(&.{ least - rows, k }, .float32) }, 0);
    return g.sliceAxis(try g.qmm(full, w.w, w.scales, w.biases, l.Packed.group, bits), 0, 0, rows);
}

const t = std.testing;

/// Holds every `step`th output of `rows` rows to a float64 sum.
fn check(h: *tk.Host, m: *const tk.Matrix, rows: usize, step: usize, near: f64) !void {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try h.normal(rows * m.k, 1);
    const r: c_int = @intCast(rows);
    const w = try m.arrays(&g, &.{@intCast(m.n)});
    const in = try tk.bf16Array(&g, x, &.{ r, @intCast(m.k) });
    const out = try times(&g, w, in, 8);
    try t.expect(l.is(out, .float32, &.{ r, @intCast(m.n) }));
    const got = try floats(&g, out);
    const row = try h.alloc(f64, m.k);
    var far: f64 = 0;
    var size: f64 = 0;
    for (0..rows) |i| {
        for (row, x[i * m.k ..][0..m.k]) |*o, v| o.* = v;
        var n: usize = 0;
        while (n < m.n) : (n += step) {
            const want = m.dot(n, row);
            far += (got[i * m.n + n] - want) * (got[i * m.n + n] - want);
            size += want * want;
        }
    }
    errdefer std.debug.print("{d} rows: {e}\n", .{ rows, @sqrt(far / size) });
    try t.expect(@sqrt(far / size) < near);
}

fn floats(g: *l.Graph, x: Array) ![]const f32 {
    const c = try g.contiguous(x);
    try ops.eval(c);
    return (kit.mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..kit.mlx.mlx_array_size(c)];
}

test "hy41_tp head: any number of rows" {
    var h = tk.Host.init(5);
    defer h.deinit();
    const m = try h.matrix(128, 192, 8, 0.05);
    for ([_]usize{ 1, 5, 6, 15, 16, 17 }) |rows| try check(&h, &m, rows, 1, 1e-5);
}

test "hy41_tp gpu head: a rank's half of the vocabulary at 1 to 128 rows" {
    try tk.needNax();
    var h = tk.Host.init(5);
    defer h.deinit();
    const m = try h.matrix(60416, 3072, 8, 0.05);
    for ([_]usize{ 1, 2, 5 }) |rows| try check(&h, &m, rows, 97, 1e-5);
    // The matrix unit reads F32 with 11 bits of its 24.
    for ([_]usize{ 6, 16, 128 }) |rows| try check(&h, &m, rows, 97, 1e-3);
}
