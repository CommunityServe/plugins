//! One custom Metal kernel launch, as mlx-serve's inkling2 makes them (`kernels.launchGrid` at d163e053f): the
//! kernel built once from its text, its outputs, grid, threadgroup and template arguments per call, the outputs
//! owned by the caller's `Graph`.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = ops.Dtype;

pub const Kernel = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8 = "",
    /// False = the kernel walks its inputs' strides itself (a view is not copied).
    contiguous: bool = true,
    built: ?mlx.mlx_fast_metal_kernel = null,
};

pub const TArg = union(enum) { dtype: Dtype, int: c_int, flag: bool };
pub const Out = struct { shape: []const c_int, dtype: Dtype };
pub const TArgs = []const struct { [*:0]const u8, TArg };

/// `outs` of `k` over `grid` threads in threadgroups of `tg`, owned by `g`.
pub fn launchGrid(g: *Graph, k: *Kernel, inputs: []const Array, comptime n: usize, outs: [n]Out, grid: [3]c_int, tg: [3]c_int, targs: TArgs) ![n]Array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg[0], tg[1], tg[2]));
    for (targs) |t| switch (t[1]) {
        .dtype => |d| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t[0], d)),
        .int => |v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t[0], v)),
        .flag => |v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_bool(cfg, t[0], v)),
    };
    const kernel = k.built orelse blk: {
        const ins_v = mlx.mlx_vector_string_new_data(k.ins.ptr, k.ins.len);
        defer _ = mlx.mlx_vector_string_free(ins_v);
        const outs_v = mlx.mlx_vector_string_new_data(k.outs.ptr, k.outs.len);
        defer _ = mlx.mlx_vector_string_free(outs_v);
        const made = mlx.mlx_fast_metal_kernel_new(k.name, ins_v, outs_v, k.source, k.header, k.contiguous, false);
        if (made.ctx == null) return error.MetalKernelCompileFailed;
        k.built = made;
        break :blk made;
    };
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, g.s));
    var res: [n]Array = undefined;
    for (&res, 0..) |*r, i| {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&o, ov, i));
        r.* = try g.adopt(o);
    }
    return res;
}

/// `launchGrid` over a 1-D grid.
pub fn launch(g: *Graph, k: *Kernel, inputs: []const Array, comptime n: usize, outs: [n]Out, grid: c_int, tg: c_int, targs: TArgs) ![n]Array {
    return launchGrid(g, k, inputs, n, outs, .{ grid, 1, 1 }, .{ tg, 1, 1 }, targs);
}

/// An ABI array as the kit's.
pub fn arr(x: kit.abi.common.Array) Array {
    return .{ .ctx = x.ctx };
}

/// A kit array as the ABI's.
pub fn abiArr(x: Array) kit.abi.common.Array {
    return .{ .ctx = x.ctx };
}
