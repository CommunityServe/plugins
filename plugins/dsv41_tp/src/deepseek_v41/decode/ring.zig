//! One row into a layer's window ring, by one launch in place of MLX's two.
//!
//! MLX writes into a buffer only if nothing else holds it, and a launch holds what it reads until its command buffer is done (MLX's
//! `gpu::eval`). A step's attention reads the ring as it was (`attnFresh`), so the write behind it always takes a new buffer: MLX copies the
//! whole ring, waits, and writes the row. Here every thread takes its numbers from the ring or from the row.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;

/// Numbers a thread copies.
const each = 32;

pub const SOURCE =
    \\const uint t = thread_position_in_grid.x, at = t * 32, row = at / uint(W);
    \\const device T* from = row == uint(slot[0]) ? fresh + (at - row * uint(W)) : ring + at;
    \\for (uint i = 0; i < 32; i += 4) *(device vec<T, 4>*)(out + at + i) = *(const device vec<T, 4>*)(from + i);
;
pub const INS = [_][*:0]const u8{ "ring", "fresh", "slot" };
pub const OUTS = [_][*:0]const u8{"out"};

pub fn build() !mlx.mlx_fast_metal_kernel {
    return dsv41.buildKernel("dsv41tp_dec_ring", &INS, &OUTS, SOURCE, "");
}

/// `ring`'s rows with the row `fresh` `[1, width]` at position `p0`, as `Ring.write` leaves them. Null: not served.
pub fn put(sc: *Scope, kern: mlx.mlx_fast_metal_kernel, ring: *const dsv41.Ring, fresh: A, p0: usize) !?A {
    if (!mlx.streamIsGpu(sc.s) or ring.width % each != 0 or ring.cap == 0) return null;
    const shape = [_]c_int{ @intCast(ring.cap), @intCast(ring.width) };
    if (mlx.mlx_array_dtype(ring.buf) != .bfloat16 or mlx.mlx_array_dtype(fresh) != .bfloat16) return null;
    if (!std.mem.eql(c_int, mlx.getShape(ring.buf), &shape) or !std.mem.eql(c_int, mlx.getShape(fresh), &.{ 1, shape[1] })) return null;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &shape, 2, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @intCast(ring.cap * ring.width / each), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "W", shape[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ins = [_]A{ ring.buf, fresh, try sc.ints(&.{@intCast(p0 % ring.cap)}, &.{1}) };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, sc.s));
    var y = mlx.mlx_array_new();
    return try sc.res(mlx.mlx_vector_array_get(&y, ov, 0), &y);
}
