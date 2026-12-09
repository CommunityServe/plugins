//! Shared lightweight MLX helpers for qwen4_hint8 (norms, activations, scalars, tensor naming).

const std = @import("std");
const kit = @import("mlx_serve");
const own = kit.own;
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

/// Moves a record that owns handles out of `p`: returns its value and takes every handle `p` holds
/// (`own.take`), so a guard on `p` (`defer p.deinit()`) frees nothing. The record form of `own.take`, for a
/// record handed to another owner. A record with a pointer or slice field is refused at compile time,
/// because the copy and `p` would both own what it points to.
pub fn moveOut(p: anytype) @TypeOf(p.*) {
    const v = p.*;
    takeHandles(@TypeOf(p.*), p);
    return v;
}

fn takeHandles(comptime T: type, p: *T) void {
    if (T == Array) {
        _ = own.take(p);
        return;
    }
    switch (@typeInfo(T)) {
        .@"struct" => |st| inline for (st.field_names, st.field_types, st.field_attrs) |name, FT, attrs| {
            if (!attrs.@"comptime") takeHandles(FT, &@field(p.*, name));
        },
        .@"union" => switch (p.*) {
            inline else => |*pl| takeHandles(@TypeOf(pl.*), pl),
        },
        .optional => |o| if (p.*) |*pl| takeHandles(o.child, pl),
        .array => |a| for (p) |*e| takeHandles(a.child, e),
        .pointer => @compileError("moveOut: " ++ @typeName(T) ++ " is a pointer; the copy would share what it points to"),
        else => {},
    }
}

pub fn arrayNbytes(a: Array) u64 {
    if (a.ctx == null) return 0;
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

pub fn cloneArr(a: Array) !Array {
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_array_set(&out, a));
    return own.take(&out).unwrap();
}

pub fn scalarOf(val: f32, dt: Dtype, s: Stream) !Array {
    var f = mlx.mlx_array_new_float(val);
    defer own.drop(&f);
    if (dt == .float32) return own.take(&f).unwrap();
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    return own.take(&out).unwrap();
}

pub fn silu(x: Array, s: Stream) !Array {
    var sig = mlx.mlx_array_new();
    defer own.drop(&sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, x, s));
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_multiply(&out, x, sig, s));
    return own.take(&out).unwrap();
}

pub fn rmsNorm(x: Array, w: Array, eps: f32, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, eps, s));
    return own.take(&out).unwrap();
}

/// Grouped RMSNorm over `[B, S, hc * hidden]` -> `[B, S, hc, hidden]` with weight `[hc, hidden]`.
pub fn hcGroupNorm(x: Array, norm_w: Array, ones_hidden: Array, hc: c_int, hidden: c_int, eps: f32, batch: c_int, seq_len: c_int, s: Stream) !Array {
    const shape4 = [_]c_int{ batch, seq_len, hc, hidden };
    var x4 = mlx.mlx_array_new();
    defer own.drop(&x4);
    try mlx.check(mlx.mlx_reshape(&x4, x, &shape4, 4, s));
    var n4 = mlx.mlx_array_new();
    defer own.drop(&n4);
    try mlx.check(mlx.mlx_fast_rms_norm(&n4, x4, ones_hidden, eps, s));
    var out = mlx.mlx_array_new();
    defer own.drop(&out);
    try mlx.check(mlx.mlx_multiply(&out, n4, norm_w, s));
    return own.take(&out).unwrap();
}
