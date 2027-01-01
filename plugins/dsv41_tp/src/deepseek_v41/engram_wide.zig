//! A wide round's Engram projection on MLX's matrix-unit product. `qmv_twin` repeats MLX's one-row
//! words on the shader cores, which takes far longer. Only the rounding differs.
//! Every rank computes the whole projection, so all must take the same path.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");
const qmv = @import("decode/qmv_twin.zig");
const nax = @import("decode/moe_nax.zig");
const testing = std.testing;

const A = mlx.mlx_array;

/// The fewest rows that take MLX's 64-row tile.
const least = 33;

/// `l` over `x`, or null where the twin keeps the call.
pub fn project(sc: *dsv41.Scope, l: *const dsv41.Lin, x: A) !?A {
    if (l.s.ctx == null or mlx.getShape(x)[0] < least) return null;
    return try l.apply(sc, x);
}

/// Synthetic MXFP8 weights without NaN codes, `[n, k]`, evaluated: the twin takes loaded weights only.
fn weights(sc: *dsv41.Scope, n: c_int, k: c_int) !dsv41.Lin {
    const l: dsv41.Lin = .{
        .w = try sc.keep(try nax.maskBits(sc, &.{ n, @divExact(k, 4) }, 3, try sc.u(0xBFBFBFBF))),
        .s = try nax.scaleBytes(sc, &.{ n, @divExact(k, 32) }, 4),
        .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 },
    };
    try dsv41.evalAll(&.{ l.w, l.s });
    return l;
}

fn inputs(sc: *dsv41.Scope, rows: c_int, k: c_int) !A {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, 5));
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_normal(&x, &[_]c_int{ rows, k }, 2, .bfloat16, 0, 0.5, key, sc.s));
    return sc.keep(x);
}

test "engram wide: the twin keeps plain weights and up to 32 rows" {
    var sc = dsv41.Scope.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer sc.deinit();
    const x = try sc.ones(&.{ 32, 64 }, .bfloat16);
    try testing.expectEqual(null, try project(&sc, &.{ .w = x, .s = x }, x));
    const wide = try sc.ones(&.{ 80, 64 }, .bfloat16);
    try testing.expectEqual(null, try project(&sc, &.{ .w = x }, wide));
}

test "engram wide: matches the twin to rounding" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu()) return error.SkipZigTest;
    try check(testing.allocator, 1280, 1024);
    if (@import("mlx_serve").mlx_device.naxAvailable()) try check(testing.allocator, 1280, 6144);
}

fn check(gpa: std.mem.Allocator, n: c_int, k: c_int) !void {
    var sc = dsv41.Scope.init(gpa, mlx.gpuStream());
    defer sc.deinit();
    var twin = try qmv.Twin.build();
    defer twin.deinit();
    const l = try weights(&sc, n, k);
    const x = try inputs(&sc, 128, k);
    for ([_]usize{ 33, 48, 64, 80, 96, 128 }) |rows| {
        const h = try sc.slice(x, 0, 0, rows);
        const want = try sc.keep(try twin.linear(sc.s, h, l.w, l.s) orelse return error.TwinDeclined);
        const got = try project(&sc, &l, h) orelse return error.WideDeclined;
        try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
        const e = try nax.compare(&sc, want, got, rows, @intCast(n));
        std.debug.print("[engram-wide] check rows={d} worst_row_rms={d:.7} equal={d:.5} control={d:.3}\n", .{ rows, e.worst, e.equal, e.control });
        try testing.expect(e.control > 0.5);
        try testing.expect(e.worst < 0.01);
    }
}
