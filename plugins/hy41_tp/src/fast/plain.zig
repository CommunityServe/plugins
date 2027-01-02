//! A BF16 vocabulary matrix and BF16 input rows, F32 logits. MLX's mixed product would widen the whole matrix to F32.
//! A SIMD group reads weights once for up to twelve rows. Larger rounds use the matrix units.
const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const ops = kit.mlx_ops;
const Array = l.Array;

const inputs = [_][*:0]const u8{ "x", "w" };
var row_kernel: l.Kernel = .{
    .name = "hy41tp_plain_logits",
    .inputs = &inputs,
    .outputs = &.{"y"},
    .body = @embedFile("kernels/plain_row.metal"),
};
var tile_kernel: l.Kernel = .{
    .name = "hy41tp_plain_logits_tile",
    .inputs = &inputs,
    .outputs = &.{"y"},
    .body = @embedFile("kernels/plain_tile.metal"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

const few = 12;

/// The vocabulary head only. For other input types preserve Matrix.logits' conversion and product in MLX.
pub fn logits(g: *l.Graph, x: Array, w: Array) !?Array {
    const sh = ops.shape(x);
    if (sh.len != 2 or ops.shape(w).len != 2) return null;
    const r, const k = sh[0..2].*;
    const n = ops.shape(w)[0];
    if (r < 1 or n < 32 or @rem(n, 32) != 0 or k < 128 or @rem(k, 128) != 0) return null;
    if (!l.is(w, .bfloat16, &.{ n, k }) or !l.is(x, .bfloat16, sh) or !l.ready(g.s)) return null;
    if (l.warms) try warm(g, w, n, k);
    return try product(g, x, w, r, n, k);
}

fn product(g: *l.Graph, x: Array, w: Array, r: c_int, n: c_int, k: c_int) !Array {
    const out = [1]l.Out{.{ &.{ r, n }, .float32 }};
    if (r <= few) {
        const c: c_int = if (r == 2) 2 else 1;
        const h: c_int = if (r <= 4 and @rem(k, 256) == 0) 2 else 1;
        const grid: l.Grid = .{ .grid = .{ @divExact(n, c) * 32, 1, 1 }, .group = 64 };
        return (try l.launch(g, &row_kernel, &.{ x, w }, grid, &.{ .{ "R", r }, .{ "C", c }, .{ "H", h } }, 1, out))[0];
    }
    // With few tiles, let four or two SIMD groups share the K loop. Each extra split takes 4 KiB per tile.
    const split: c_int = if (r <= 32) 4 else if (r <= 64) 2 else 1;
    const count = @min(4, @divTrunc(r + 31, 32));
    const group = 32 * count * split;
    const groups = @divExact(n, 32) * @divTrunc(r + 32 * count - 1, 32 * count);
    const ints = [_]l.Int{ .{ "TILES", count }, .{ "SPLIT", split }, .{ "N", n }, .{ "K", k } };
    return (try l.launch(g, &tile_kernel, &.{ x, w }, .{ .grid = .{ groups * group, 1, 1 }, .group = group }, &ints, 1, out))[0];
}

var warmed: ?[2]c_int = null;

/// A load can miss some counts of rows that a later draft uses. Compile every text once on the rank's own head.
fn warm(g: *l.Graph, w: Array, n: c_int, k: c_int) !void {
    if (warmed) |sh| if (sh[0] == n and sh[1] == k) return;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 33, 65, 97 }) |r| {
        var tmp = g.scope();
        defer tmp.deinit();
        try ops.eval(try product(&tmp, try tmp.zeros(&.{ r, k }, .bfloat16), w, r, n, k));
    }
    warmed = .{ n, k };
}

const t = std.testing;
const tk = @import("testkit.zig");
const Matrix = @import("../weights.zig").Matrix;

fn floats(g: *l.Graph, a: Array) ![]const f32 {
    const x = try g.contiguous(a);
    try ops.eval(x);
    return (kit.mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..kit.mlx.mlx_array_size(x)];
}

test "hy41_tp BF16 logits: leave mixed types and short axes to MLX" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try g.zeros(&.{ 1, 512 }, .bfloat16);
    const w = try g.zeros(&.{ 64, 512 }, .bfloat16);
    const m: Matrix = .{ .w = try g.astype(w, .float32) };
    try t.expect(try logits(&g, x, m.w) == null);
    try t.expect(try logits(&g, try g.astype(x, .float32), w) == null);
    try t.expect(try logits(&g, x, try g.zeros(&.{ 63, 512 }, .bfloat16)) == null);
    try t.expect(try logits(&g, x, try g.zeros(&.{ 64, 384 }, .bfloat16)) == null);
    try t.expect(try logits(&g, try g.reshape(x, &.{ 1, 1, 512 }), w) == null);
    try t.expect(l.is(try m.logits(&g, x), .float32, &.{ 1, 64 }));
}

test "hy41_tp gpu BF16 logits: all vector widths, tiles, odd tails and a changed weight" {
    try tk.needNax();
    var h = tk.Host.init(457);
    defer h.deinit();
    const n = 96;
    const k = 512;
    const w = try h.alloc(f32, n * k);
    for (w) |*v| v.* = if (h.prng.random().boolean()) 1 else -1;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 32, 33, 64, 65, 116, 129, 384 }) |r| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const in = try h.alloc(f32, @as(usize, @intCast(r)) * k);
        for (in) |*v| v.* = if (h.prng.random().boolean()) 0.5 else -0.5;
        // A non-BF16 sum catches a stray narrowing of the scores.
        for (0..@intCast(r)) |i| in[i * k] = 0.0009765625;
        const x = try tk.bf16Array(&g, in, &.{ r, k });
        const m: Matrix = .{ .w = try tk.bf16Array(&g, w, &.{ n, k }) };
        const truth = try m.each(&g, try g.astype(x, .float32));
        const want = try floats(&g, truth);
        const scores = try logits(&g, x, m.w) orelse return error.Declined;
        try t.expectEqualSlices(f32, want, try floats(&g, scores));
        w[0] += 1024;
        const bad: Matrix = .{ .w = try tk.bf16Array(&g, w, &.{ n, k }) };
        w[0] -= 1024;
        const got = try floats(&g, try bad.logits(&g, x));
        for (0..@intCast(r)) |i| try t.expect(got[i * n] != want[i * n]);
    }
}

const trial = @import("../trial.zig");
const forms = @import("../forms.zig");

fn expanded(g: *l.Graph, data: tk.Matrix) !Matrix {
    const p = try data.arrays(g, &.{@intCast(data.n)});
    var m: Matrix = .{ .w = p.w, .s = p.scales, .b = p.biases, .bits = 8 };
    try m.expandHead(g);
    return m;
}

test "hy41_tp BF16 head: every affine word rounds once and a changed code is visible" {
    var h = tk.Host.init(9041);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const data = try h.matrix(96, 512, 8, 0.02);
    const m = try expanded(&g, data);
    try t.expect(l.is(m.head_bf16.?, .bfloat16, &.{ 96, 512 }));
    const got = try tk.words(&g, m.head_bf16.?);
    // A basis input makes each F32 logit of the shipped code product one weight.
    const basis = try h.alloc(f32, data.k * data.k);
    @memset(basis, 0);
    for (0..data.k) |j| basis[j * data.k + j] = 1;
    const eye = try tk.bf16Array(&g, basis, &.{ 512, 512 });
    const direct = try floats(&g, try @import("head.zig").times(&g, m.codes(), eye, 8));
    var differs: usize = 0;
    for (got, data.codes, 0..) |u, code, i| {
        const mul = data.scales[i / 64] * @as(f32, @floatFromInt(code));
        const bias = data.biases[i / 64];
        const want = tk.bf16(mul + bias);
        try t.expectEqual(want, tk.fromBf16(u));
        try t.expectEqual(tk.bf16(direct[i % data.k * data.n + i / data.k]), tk.fromBf16(u));
        differs += @intFromBool(want != tk.bf16(tk.bf16(mul) + bias));
    }
    try t.expect(differs > 0);
    const fault = got.len - 65;
    data.codes[fault] ^= 128;
    data.pack();
    const bad = try expanded(&g, data);
    const other = try tk.words(&g, bad.head_bf16.?);
    for (got, other, 0..) |a, b, i| try t.expectEqual(i == fault, a != b);
}

test "hy41_tp BF16 head: the codes and expanded rows give the same F32 products for exactly representable weights" {
    const n = 96;
    const k = 512;
    var h = tk.Host.init(111);
    defer h.deinit();
    const data = try h.matrix(n, k, 8, 1);
    @memset(data.scales, 0x1p-8);
    @memset(data.biases, -0.5);
    trial.load(true);
    defer trial.load(false);
    const before = forms.heads;
    var served: usize = 0;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 16, 33, 65, 116, 192, 384 }) |r| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const m = try expanded(&g, data);
        const input = try h.alloc(f32, @as(usize, @intCast(r)) * k);
        for (input) |*v| v.* = if (h.prng.random().boolean()) 1 else -1;
        const x = try tk.bf16Array(&g, input, &.{ r, k });
        const plain: Matrix = .{ .w = m.head_bf16.? };
        try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 0 }, 0, 7));
        const want = try floats(&g, try m.logits(&g, x));
        const off = forms.heads;
        try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, 1 << 6 }, 0, 7));
        try t.expectEqualSlices(f32, want, try floats(&g, try m.logits(&g, x)));
        const use = r > 1 and l.ready(g.s);
        served += @intFromBool(use);
        try t.expectEqual(off.expanded + @as(u64, @intFromBool(use)), forms.heads.expanded);
        try t.expectEqual(off.codes + @as(u64, @intFromBool(!use)), forms.heads.codes);
        // This product really reads the expanded rows even on CPU, where plain.logits declines.
        try t.expectEqualSlices(f32, want, try floats(&g, try plain.logits(&g, x)));
        try t.expectEqualSlices(f32, want, try floats(&g, try m.logits(&g, try g.astype(x, .float32))));
    }
    try t.expect(forms.heads.codes > before.codes);
    if (served > 0) {
        try t.expectEqual(15, served);
        try t.expectEqual(before.pack + 16, forms.heads.pack);
    } else try t.expectEqual(before.mlx + 16, forms.heads.mlx);
}

test "hy41_tp gpu BF16 head: a missing launch fails even if the fallback gives the same logits" {
    try tk.needNax();
    var h = tk.Host.init(63);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const m = try expanded(&g, try h.matrix(64, 512, 8, 0.01));
    trial.load(true);
    defer trial.load(false);
    const many: [2]kit.abi.plugin.Forward = @splat(std.mem.zeroes(kit.abi.plugin.Forward));
    try t.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 2, 0, 1 << 6 }, 0, 8));
    const before = forms.heads;
    for (0..4) |_| {
        trial.round(&many);
        for ([_]c_int{ 1, 2, 7, 33 }) |r| {
            const x = try g.zeros(&.{ r, 512 }, .bfloat16);
            try ops.eval(try m.logits(&g, x));
        }
    }
    try t.expectEqual(before.codes + 10, forms.heads.codes);
    try t.expectEqual(before.expanded + 6, forms.heads.expanded);
}
