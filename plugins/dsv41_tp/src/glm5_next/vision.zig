//! The linears, 2-D rope and GELU the vision tower shares with GLM's.
//! copied_from: mlx-serve src/plugins/glm5_next/vision.zig at 60ae12c3 (trimmed).

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const scalarOf = @import("mlx_serve").mlx_array.scalarOf;
const params_mod = @import("mlx_serve").quant.params;

/// A linear: dense `w [out, in]`, or quantized with its params solved from geometry.
pub const Lin = struct {
    w: mlx.mlx_array,
    scales: mlx.mlx_array = .{ .ctx = null },
    biases: mlx.mlx_array = .{ .ctx = null },
    bias: mlx.mlx_array = .{ .ctx = null },
    qp: ?params_mod.QuantParams = null,
};

/// A dense or quantized `x @ w.T`, plus the bias when the linear has one.
pub fn linear(x: mlx.mlx_array, l: Lin, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    if (l.qp) |qp| {
        try mlx.check(mlx.mlx_quantized_matmul(&out, x, l.w, l.scales, l.biases, true, mlx.mlx_optional_int.some(@intCast(qp.group_size)), mlx.mlx_optional_int.some(@intCast(qp.bits)), qp.mode.cstr(), s));
    } else {
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, l.w, s));
        try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
    }
    if (l.bias.ctx != null) {
        var biased = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&biased, out, l.bias, s));
        replace(&out, biased);
    }
    return out;
}

/// `x*cos + rotate_half(x)*sin` in f32, back in `x`'s dtype. `x` is `[N, heads, hd]`, tables `[N, 1, hd]`.
pub fn rope2d(x: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const shape = mlx.getShape(x);
    const half = @divExact(shape[2], 2);
    var x32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x32);
    try mlx.check(mlx.mlx_astype(&x32, x, .float32, s));
    var x1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x1);
    try mlx.check(mlx.mlx_slice(&x1, x32, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ shape[0], shape[1], half }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_slice(&x2, x32, &[_]c_int{ 0, 0, half }, 3, &[_]c_int{ shape[0], shape[1], shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_negative(&x2, x2, s));
    var rot = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rot);
    {
        const parts = [_]mlx.mlx_array{ x2, x1 };
        const vec = mlx.mlx_vector_array_new_data(&parts, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&rot, vec, -1, s));
    }
    var a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_multiply(&a, x32, cos, s));
    try mlx.check(mlx.mlx_multiply(&rot, rot, sin, s));
    try mlx.check(mlx.mlx_add(&a, a, rot, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, a, mlx.mlx_array_dtype(x), s));
    return out;
}

/// Exact `gelu`: `x * (1 + erf(x / sqrt(2))) / 2`.
pub fn geluErf(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const dt = mlx.mlx_array_dtype(x);
    const inv_sqrt2 = try scalarOf(0.7071067811865476, dt, s);
    defer _ = mlx.mlx_array_free(inv_sqrt2);
    const one = try scalarOf(1.0, dt, s);
    defer _ = mlx.mlx_array_free(one);
    const half = try scalarOf(0.5, dt, s);
    defer _ = mlx.mlx_array_free(half);
    var t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_multiply(&t, x, inv_sqrt2, s));
    try mlx.check(mlx.mlx_erf(&t, t, s));
    try mlx.check(mlx.mlx_add(&t, t, one, s));
    try mlx.check(mlx.mlx_multiply(&t, x, t, s));
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&out, t, half, s));
    return out;
}

pub fn replace(dst: *mlx.mlx_array, next: mlx.mlx_array) void {
    _ = mlx.mlx_array_free(dst.*);
    dst.* = next;
}

pub fn appendLin(allocator: std.mem.Allocator, list: *std.ArrayList(mlx.mlx_array), l: Lin) !void {
    for ([_]mlx.mlx_array{ l.w, l.scales, l.biases, l.bias }) |a| {
        if (a.ctx != null) try list.append(allocator, a);
    }
}
