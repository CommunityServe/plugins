//! A wide round's output projections with the MXFP8 codes fed straight to the matrix unit, where MLX's
//! product unpacks every weight first. Only the order of the sums differs. The same loop over bf16 weights
//! serves the router and the query projections.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const kernelSource = @import("../../kernel_text.zig").source;
const dsv41 = @import("../deepseek_v41.zig");
const nax = @import("moe_nax.zig");
const testing = std.testing;

const A = mlx.mlx_array;

/// The rows it takes. MLX's product serves fewer.
pub const least = 33;
pub const most = nax.max_rows;

const HEADER = kernelSource("plugins/deepseek_v41/kernels/dec_wide_proj_header.metal");
const SOURCE = kernelSource("plugins/deepseek_v41/kernels/dec_wide_proj.metal");

/// The rows from which the router takes the matrix units. At 64 the launch it replaces is faster.
pub const least_router = 96;
/// The rows from which the query projections do: the fewest they were timed at.
pub const least_query = 40;

/// `text` with every pair of `swaps` replaced.
fn swapped(comptime text: [:0]const u8, comptime swaps: []const [2][]const u8) [:0]const u8 {
    comptime {
        var t = text;
        for (swaps) |s| t = dsv41.patched(t, s[0], s[1]);
        return t;
    }
}

/// The loop over bf16 weights: no codes, no scales.
const DENSE_HEADER = swapped(HEADER, &.{
    .{ "inline void dec_wide_dot(const device half* x, const device uchar* w,", "inline void dec_wide_dot(const device bfloat* x, const device bfloat* w," },
    .{ "tensor<device half, ext, tensor_inline> a((device half*)x", "tensor<device bfloat, ext, tensor_inline> a((device bfloat*)x" },
    .{ "tensor<device metal::metal_fp8_e4m3_format, ext, tensor_inline> b((device uchar*)w", "tensor<device bfloat, ext, tensor_inline> b((device bfloat*)w" },
});
const DENSE_SOURCE = swapped(SOURCE, &.{
    .{ "const device half* xp = x +", "const device bfloat* xp = x +" },
    .{ "const device uchar* wp = (const device uchar*)w + first * K;", "const device bfloat* wp = w + first * K;" },
    .{ "  // four scales each\n", "\n" },
    .{ "const device uchar4* sp[8];\n#pragma unroll\nfor (uint j = 0; j < 8; ++j) sp[j] = (const device uchar4*)(scales + (first + j / 4 * 16 + fn + j % 4) * (K / 32));\n", "" },
    .{ "  uchar4 e[8];\n#pragma unroll\n  for (uint j = 0; j < 8; ++j) e[j] = sp[j][q];\n", "" },
    .{ "    float s[8];\n#pragma unroll\n    for (uint j = 0; j < 8; ++j) s[j] = as_type<float>(e[j][b] == 0 ? 0x400000u : uint(e[j][b]) << 23);\n", "" },
    .{ "acc[i] += c[i] * s[(i / 8) % 2 * 4 + i % 4];", "acc[i] += c[i];" },
});

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Parts of K, a simdgroup each: short parts let a small launch's groups finish together, more rows need fewer.
fn splitOf(k: usize, rows: usize) usize {
    return if (k < 2048) 1 else if (k < 4096 or rows > 96) 2 else 4;
}

pub const Kernel = struct {
    codes: mlx.mlx_fast_metal_kernel,
    dense: mlx.mlx_fast_metal_kernel,

    pub fn build() !Kernel {
        const codes = try dsv41.buildKernel("dsv41tp_dec_wide_proj", &.{ "x", "w", "scales" }, &.{"y"}, SOURCE, HEADER);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(codes);
        return .{ .codes = codes, .dense = try dsv41.buildKernel("dsv41tp_dec_wide_dense", &.{ "x", "w" }, &.{"y"}, DENSE_SOURCE, DENSE_HEADER) };
    }

    pub fn deinit(self: Kernel) void {
        for ([_]mlx.mlx_fast_metal_kernel{ self.codes, self.dense }) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
    }

    /// The router's f32 logits of the bf16 rows `x` over the bf16 weight `w`, or null where the launch does not serve them.
    pub fn router(self: Kernel, sc: *dsv41.Scope, w: A, x: A) !?A {
        return self.product(sc, w, x, least_router, 4, .float32);
    }

    /// `l` over the bf16 rows `x` by the copy of its weight a load keeps, or null without one or where the launch does not serve them.
    pub fn kept(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
        if (l.kept.ctx == null) return null;
        const s = mlx.getShape(x);
        if (s.len != 2) return null;
        return self.product(sc, l.kept, x, least_query, splitOf(@intCast(s[1]), @intCast(s[0])), .bfloat16);
    }

    /// `x` `[rows, k]` by `w` `[n, k]`, both bf16, K in `split` parts.
    fn product(self: Kernel, sc: *dsv41.Scope, w: A, x: A, from: usize, split: usize, out: mlx.mlx_dtype) !?A {
        const s = mlx.getShape(x);
        const t = mlx.getShape(w);
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .bfloat16 or s.len != 2 or t.len != 2 or s[1] != t[1]) return null;
        const p: Shape = .{ .groups = 1, .rows = @intCast(s[0]), .k = @intCast(s[1]), .n = @intCast(t[0]), .split = split };
        if (p.rows < from or p.rows > most or p.k % (128 * split) != 0 or p.n % 32 != 0) return null;
        const h = try sc.reshape(x, &.{ 1, ci(p.rows), ci(p.k) });
        return try launch(self.dense, sc, &.{ h, w }, 2, out, p);
    }

    /// `l` over `x` `[rows, k]` or `[groups, rows, k]` in bf16, or null where the launch does not serve them.
    pub fn apply(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
        const s = mlx.getShape(x);
        const w = mlx.getShape(l.w);
        if (l.s.ctx == null or l.b.ctx != null or l.qp.mode != .mxfp8 or l.qp.bits != 8 or l.qp.group_size != 32) return null;
        if (mlx.mlx_array_dtype(x) != .bfloat16 or s.len != w.len or (s.len != 2 and s.len != 3)) return null;
        const rows: usize = @intCast(s[s.len - 2]);
        const k: usize = @intCast(s[s.len - 1]);
        const n: usize = @intCast(w[w.len - 2]);
        const groups: usize = if (s.len == 3) @intCast(s[0]) else 1;
        if (rows < least or rows > most or k % 128 != 0 or n % 32 != 0 or w[w.len - 1] != ci(k / 4)) return null;
        if (s.len == 3 and w[0] != s[0]) return null;
        const h = try sc.astype(try sc.reshape(x, &.{ ci(groups), ci(rows), ci(k) }), .float16);
        return try launch(self.codes, sc, &.{ h, l.w, l.s }, s.len, .bfloat16, .{ .groups = groups, .rows = rows, .k = k, .n = n, .split = splitOf(k, rows) });
    }

    const Shape = struct { groups: usize, rows: usize, k: usize, n: usize, split: usize };

    /// `axes`: 3 with the groups in front, else 2.
    fn launch(kern: mlx.mlx_fast_metal_kernel, sc: *dsv41.Scope, ins: []const A, axes: usize, out: mlx.mlx_dtype, p: Shape) !A {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const shape = if (axes == 3) [_]c_int{ ci(p.groups), ci(p.rows), ci(p.n) } else [_]c_int{ ci(p.rows), ci(p.n), 0 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, axes, out));
        const threads = 32 * p.split;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(p.groups * (p.n / 32) * ((p.rows + 31) / 32) * threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
        for ([_]struct { [*:0]const u8, usize }{ .{ "K", p.k }, .{ "N", p.n }, .{ "SPLIT", p.split } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", out));
        const iv = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
        var y = mlx.mlx_array_new();
        return sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
    }
};

/// Synthetic MXFP8 weights without NaN codes, evaluated.
fn weights(sc: *dsv41.Scope, groups: usize, n: usize, k: usize) !dsv41.Lin {
    const w = [_]c_int{ ci(groups), ci(n), ci(k / 4) };
    const s = [_]c_int{ ci(groups), ci(n), ci(k / 32) };
    const from: usize = @intFromBool(groups == 1);
    const l: dsv41.Lin = .{
        .w = try sc.keep(try nax.maskBits(sc, w[from..], 3, try sc.u(0xBFBFBFBF))),
        .s = try nax.scaleBytes(sc, s[from..], 4),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    };
    try dsv41.evalAll(&.{ l.w, l.s });
    return l;
}

fn inputs(sc: *dsv41.Scope, groups: usize, rows: usize, k: usize) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    const shape = [_]c_int{ ci(groups), ci(rows), ci(k) };
    const from: usize = @intFromBool(groups == 1);
    try mlx.check(mlx.mlx_random_normal(&x, shape[from..].ptr, shape.len - from, .bfloat16, 0, 0.5, key, sc.s));
    const h = try sc.keep(x);
    try dsv41.evalAll(&.{h});
    return h;
}

/// MLX's product, whatever the rows.
fn product(sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_quantized_matmul(&o, x, l.w, l.s, l.b, true, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), l.qp.mode.cstr(), sc.s), &o);
}

const Case = struct { groups: usize = 1, n: usize, k: usize };

test "wide proj: declines what it does not serve" {
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    const none: Kernel = .{ .codes = undefined, .dense = undefined };
    const w = try sc.ones(&.{ 32, 32 }, .uint32);
    const l: dsv41.Lin = .{ .w = w, .s = w, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
    for ([_][]const c_int{ &.{ 32, 128 }, &.{ most + 1, 128 }, &.{ 64, 64 }, &.{ 2, 64, 128 } }) |shape| try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(shape, .bfloat16)));
    try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(&.{ 64, 128 }, .float32)));
    try testing.expectEqual(null, try none.apply(&sc, &.{ .w = w }, try sc.ones(&.{ 64, 128 }, .bfloat16)));
    var other = l;
    other.qp.bits = 4;
    try testing.expectEqual(null, try none.apply(&sc, &other, try sc.ones(&.{ 64, 128 }, .bfloat16)));
    try testing.expectEqual(null, try none.kept(&sc, &l, try sc.ones(&.{ 256, 128 }, .bfloat16)));
    var copied = l;
    copied.kept = try sc.ones(&.{ 32, 128 }, .bfloat16);
    try testing.expectEqual(null, try none.kept(&sc, &copied, try sc.ones(&.{ least_query - 1, 128 }, .bfloat16)));
    const gate = try sc.ones(&.{ 384, 512 }, .bfloat16);
    for ([_][]const c_int{ &.{ least_router - 1, 512 }, &.{ most + 1, 512 }, &.{ 256, 1024 } }) |shape| try testing.expectEqual(null, try none.router(&sc, gate, try sc.ones(shape, .bfloat16)));
    try testing.expectEqual(null, try none.router(&sc, gate, try sc.ones(&.{ 256, 512 }, .float32)));
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 384, 512 }, .float32), try sc.ones(&.{ 256, 512 }, .bfloat16)));
    // K has to fall into four whole parts, the columns into whole tiles.
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 384, 640 }, .bfloat16), try sc.ones(&.{ 256, 640 }, .bfloat16)));
    try testing.expectEqual(null, try none.router(&sc, try sc.ones(&.{ 40, 512 }, .bfloat16), try sc.ones(&.{ 256, 512 }, .bfloat16)));
}

test "wide proj: the bf16 loop decodes nothing and reads no scale" {
    for ([_][]const u8{ "scales", "uchar", "half*", "fp8" }) |word| for ([_][]const u8{ DENSE_SOURCE, DENSE_HEADER }) |text| {
        const body = if (std.mem.indexOf(u8, text, "inline void")) |at| text[at..] else text[std.mem.indexOf(u8, text, "const uint lane").?..];
        try testing.expect(std.mem.indexOf(u8, body, word) == null);
    };
}

test "wide proj: matches MLX's product to rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = try Kernel.build();
    defer k.deinit();
    // One part, two parts and groups.
    for ([_]Case{ .{ .n = 256, .k = 1280 }, .{ .n = 64, .k = 2176 }, .{ .groups = 4, .n = 64, .k = 4096 } }) |p| try check(testing.allocator, k, p);
}

fn check(gpa: std.mem.Allocator, k: Kernel, p: Case) !void {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    const l = try weights(&sc, p.groups, p.n, p.k);
    for ([_]usize{ 33, 48, 49, 64, 85, 96, 113, 128, 160, 192, 193, 256, 320, 384 }) |rows| {
        const x = try inputs(&sc, p.groups, rows, p.k);
        const want = try product(&sc, &l, x);
        const got = try k.apply(&sc, &l, x) orelse return error.WideDeclined;
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        const e = try nax.compare(&sc, want, got, p.groups * rows, p.n);
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.01);
    }
}

test "wide proj: a kept bf16 weight matches MLX's product over its codes to rounding, at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = try Kernel.build();
    defer k.deinit();
    // The latent and window projection, and the query heads.
    for ([_]Case{ .{ .n = 1792, .k = 5120 }, .{ .n = 512, .k = 1280 } }) |p| {
        var held = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
        defer held.deinit();
        var l = try weights(&held, 1, p.n, p.k);
        l.kept = try l.dense(&held, .bfloat16);
        try dsv41.evalAll(&.{l.kept});
        for (least_query..most + 1) |rows| {
            var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
            defer sc.deinit();
            const x = try inputs(&sc, 1, rows, p.k);
            const want = try product(&sc, &l, x);
            const got = try k.kept(&sc, &l, x) orelse return error.KeptDeclined;
            try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
            const e = try nax.compare(&sc, want, got, rows, p.n);
            try testing.expect(e.control > 0.5);
            try testing.expect(e.worst < 0.01);
        }
    }
}

test "wide proj: the router's logits match an f32 product to rounding, at every width" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const k = try Kernel.build();
    defer k.deinit();
    var held = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
    defer held.deinit();
    const w = try inputs(&held, 1, 384, 5120);
    for (least_router..most + 1) |rows| {
        var sc = dsv41.Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const x = try sc.op1(mlx.mlx_negative, try inputs(&sc, 1, rows, 5120));
        const want = try sc.matmul(try sc.astype(x, .float32), try sc.t2(try sc.astype(w, .float32)));
        const got = try k.router(&sc, w, x) orelse return error.RouterDeclined;
        try testing.expectEqual(.float32, mlx.mlx_array_dtype(got));
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        const e = try nax.compare(&sc, want, got, rows, 384);
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.001);
    }
}
