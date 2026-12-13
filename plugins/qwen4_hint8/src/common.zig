//! Shared lightweight MLX helpers for qwen4_hint8 (norms, activations, scalars, tensor naming).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;

pub const Array = mlx.mlx_array;
pub const Stream = mlx.mlx_stream;
pub const Dtype = mlx.mlx_dtype;

pub fn formatZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    if (buf.len == 0) return error.NoSpaceLeft;
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

pub fn freeArr(a: *Array) void {
    if (a.ctx != null) {
        _ = mlx.mlx_array_free(a.*);
        a.* = .{ .ctx = null };
    }
}

pub fn arrayNbytes(a: Array) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

pub fn cloneArr(a: Array) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_set(&out, a));
    return out;
}

pub fn scalarOf(val: f32, dt: Dtype, s: Stream) !Array {
    const f = mlx.mlx_array_new_float(val);
    if (dt == .float32) return f;
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    return out;
}

pub fn silu(x: Array, s: Stream) !Array {
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, x, sig, s));
    return out;
}

pub fn rmsNorm(x: Array, w: Array, eps: f32, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return out;
}

/// Grouped RMSNorm over `[B, S, hc * hidden]` -> `[B, S, hc, hidden]` with weight `[hc, hidden]`.
pub fn hcGroupNorm(x: Array, norm_w: Array, ones_hidden: Array, hc: c_int, hidden: c_int, eps: f32, batch: c_int, seq_len: c_int, s: Stream) !Array {
    const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
    var x4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x4);
    try mlx.check(mlx.mlx_reshape(&x4, x, &shape4, 4, s));
    var n4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(n4);
    try mlx.check(mlx.mlx_fast_rms_norm(&n4, x4, ones_hidden, eps, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, n4, norm_w, s));
    return out;
}

/// Thread-local guard marking multi-stream batched verify / batched draft (`B >= 2`) so
/// multi-stream small-M kernels never fire during single-stream (`B=1`) short-prompt prefill.
threadlocal var g_multi_stream_group: bool = false;

pub fn inMultiStreamGroup() bool {
    return g_multi_stream_group;
}

pub fn setMultiStreamGroup(on: bool) bool {
    const prev = g_multi_stream_group;
    g_multi_stream_group = on;
    return prev;
}
