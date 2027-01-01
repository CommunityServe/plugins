//! The output head's product: 8-bit codes, summed and returned in F32, since neighbouring logits of 16 and more tie in BF16. No kernel of its
//! own: MLX has one for the matrix unit, but takes it from 12 rows on. A few rows are quicker by its vector kernel, and nearer.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const forms = @import("../forms.zig");
const tk = @import("testkit.zig");

const ops = kit.mlx_ops;
const Array = l.Array;

/// Rows a product has at least, but for a few.
pub const least = 16;

/// `x` `[R, k]` times the matrix `w` of 8 bits, F32 `[R, n]`.
pub fn times(g: *l.Graph, w: l.Packed, x: Array, bits: c_int) !Array {
    const rows, const k = ops.shape(x)[0..2].*;
    if (rows == 1) if (try row(g, w, x, bits)) |y| return y;
    const wide = try g.astype(x, .float32);
    // Padding avoided repeated reads of the codes. At six through eight
    // rows this MLX's F32 vector sums are both faster and nearer to float64.
    if (rows <= l.Packed.few or rows >= least or (rows <= 8 and bits == 8 and k == 3072 and forms.enabled(.head))) {
        const y = try g.qmm(wide, w.w, w.scales, w.biases, l.Packed.group, bits);
        forms.launched(.head);
        return y;
    }
    const full = try g.concat(&.{ wide, try g.zeros(&.{ least - rows, k }, .float32) }, 0);
    return g.sliceAxis(try g.qmm(full, w.w, w.scales, w.biases, l.Packed.group, bits), 0, 0, rows);
}

pub var row_kernel: l.Kernel = .{ .name = "hy41tp_head_row", .inputs = &.{ "x", "w", "s", "b" }, .outputs = &.{"out"}, .body = @embedFile("kernels/head_row.metal") };

/// `times` for one row in the words of MLX's product. That one takes numbers of one type alone, so MLX writes all scales and biases out in F32
/// before each. Null where it does not serve the call.
pub fn row(g: *l.Graph, w: l.Packed, x: Array, bits: c_int) !?Array {
    const sh = ops.shape(x);
    if (bits != 8 or sh.len != 2 or sh[0] != 1 or ops.shape(w.w).len != 2) return null;
    const n = ops.shape(w.w)[0];
    // MLX multiplies other shapes by another kernel.
    if (@rem(sh[1], 512) != 0 or @rem(n, 8) != 0 or !l.is(x, .bfloat16, sh) or !w.has(&.{n}, sh[1], 8) or !l.ready(g.s)) return null;
    const out = try l.launch(g, &row_kernel, &.{ x, w.w, w.scales, w.biases }, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{.{ "K", sh[1] }}, 1, .{.{ &.{ 1, n }, .float32 }});
    return out[0];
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
    const line = try h.alloc(f64, m.k);
    var far: f64 = 0;
    var size: f64 = 0;
    for (0..rows) |i| {
        for (line, x[i * m.k ..][0..m.k]) |*o, v| o.* = v;
        var n: usize = 0;
        while (n < m.n) : (n += step) {
            const want = m.dot(n, line);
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
    const saved = forms.probe;
    defer forms.probe = saved;
    for ([_]usize{ 1, 2, 5 }) |rows| try check(&h, &m, rows, 97, 1e-5);
    for (6..9) |r| {
        forms.probe = .{ .old = .head };
        try check(&h, &m, r, 97, 1e-3);
        try t.expectEqual(0, forms.probe.head);
        forms.probe = .{};
        try check(&h, &m, r, 97, 1e-5);
        try t.expectEqual(1, forms.probe.head);
    }
    // The matrix unit reads F32 with 11 bits of its 24.
    for ([_]usize{ 9, 16, 128 }) |rows| try check(&h, &m, rows, 97, 1e-3);
}

test "hy41_tp gpu head: the head's product of one row has the words of MLX's" {
    try tk.needNax();
    var h = tk.Host.init(6);
    defer h.deinit();
    const m = try h.matrix(60416, 3072, 8, 0.05);
    for ([_]f32{ 0.01, 1, 30 }) |spread| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const w = try m.arrays(&g, &.{60416});
        const x = try tk.bf16Array(&g, try h.normal(3072, spread), &.{ 1, 3072 });
        const wide = try g.astype(x, .float32);
        const long = try floats(&g, try g.qmm(wide, w.w, w.scales, w.biases, l.Packed.group, 8));
        try t.expectEqualSlices(u32, @ptrCast(long), @ptrCast(try floats(&g, (try row(&g, w, x, 8)) orelse return error.Declined)));
        // The fault: a byte's neighbour.
        const held = row_kernel;
        row_kernel = try h.faulty(&held, "(c >> 16) & 255u", "(c >> 8) & 255u");
        defer row_kernel = held;
        try t.expect(!std.mem.eql(u32, @ptrCast(long), @ptrCast(try floats(&g, (try row(&g, w, x, 8)) orelse return error.Declined))));
    }
}
