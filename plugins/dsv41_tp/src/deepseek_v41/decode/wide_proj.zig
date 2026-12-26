//! A wide round's output projections with the MXFP8 codes fed straight to the matrix unit, where MLX's
//! product unpacks every weight first. Only the order of the sums differs. The query and latent projections gain nothing.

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

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// Parts of K, a simdgroup each: short parts let a small launch's groups finish together, more rows need fewer.
fn splitOf(k: usize, rows: usize) usize {
    return if (k < 2048) 1 else if (k < 4096 or rows > 96) 2 else 4;
}

pub const Kernel = struct {
    handle: mlx.mlx_fast_metal_kernel,

    pub fn build() !Kernel {
        return .{ .handle = try dsv41.buildKernel("dsv41tp_dec_wide_proj", &.{ "x", "w", "scales" }, &.{"y"}, SOURCE, HEADER) };
    }

    pub fn deinit(self: Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(self.handle);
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
        return try self.launch(sc, l, h, s, .{ .groups = groups, .rows = rows, .k = k, .n = n, .split = splitOf(k, rows) });
    }

    const Shape = struct { groups: usize, rows: usize, k: usize, n: usize, split: usize };

    fn launch(self: Kernel, sc: *dsv41.Scope, l: *const dsv41.Lin, h: A, like: []const c_int, p: Shape) !A {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const shape = if (like.len == 3) [_]c_int{ ci(p.groups), ci(p.rows), ci(p.n) } else [_]c_int{ ci(p.rows), ci(p.n), 0 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, like.len, .bfloat16));
        const threads = 32 * p.split;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(p.groups * (p.n / 32) * ((p.rows + 31) / 32) * threads), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
        for ([_]struct { [*:0]const u8, usize }{ .{ "K", p.k }, .{ "N", p.n }, .{ "SPLIT", p.split } }) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], ci(t[1])));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ h, l.w, l.s }, 3);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, self.handle, iv, cfg, sc.s));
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
    const none: Kernel = .{ .handle = undefined };
    const w = try sc.ones(&.{ 32, 32 }, .uint32);
    const l: dsv41.Lin = .{ .w = w, .s = w, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
    for ([_][]const c_int{ &.{ 32, 128 }, &.{ 129, 128 }, &.{ 64, 64 }, &.{ 2, 64, 128 } }) |shape| try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(shape, .bfloat16)));
    try testing.expectEqual(null, try none.apply(&sc, &l, try sc.ones(&.{ 64, 128 }, .float32)));
    try testing.expectEqual(null, try none.apply(&sc, &.{ .w = w }, try sc.ones(&.{ 64, 128 }, .bfloat16)));
    var other = l;
    other.qp.bits = 4;
    try testing.expectEqual(null, try none.apply(&sc, &other, try sc.ones(&.{ 64, 128 }, .bfloat16)));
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
    for ([_]usize{ 33, 48, 49, 64, 85, 96, 113, 128 }) |rows| {
        const x = try inputs(&sc, p.groups, rows, p.k);
        const want = try product(&sc, &l, x);
        const got = try k.apply(&sc, &l, x) orelse return error.WideDeclined;
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        const e = try nax.compare(&sc, want, got, p.groups * rows, p.n);
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.01);
    }
}
