//! This plugin's own Metal kernels: made once, launched as a step of a graph.

const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;

const Array = mlx.mlx_array;

pub const Kernel = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    source: [:0]const u8,
    header: [:0]const u8,
    out: [*:0]const u8 = "y",
    /// What the source calls the numbers' type.
    dtype: [*:0]const u8 = "T",
    /// A second output, U32 and this many wide, that the source writes and only itself reads.
    spare: ?struct { [*:0]const u8, c_int } = null,
    made: ?mlx.mlx_fast_metal_kernel = null,

    fn get(k: *Kernel) !mlx.mlx_fast_metal_kernel {
        if (k.made) |x| return x;
        const ins = mlx.mlx_vector_string_new_data(k.ins.ptr, k.ins.len);
        defer _ = mlx.mlx_vector_string_free(ins);
        const names = [_][*:0]const u8{ k.out, if (k.spare) |x| x[0] else k.out };
        const outs = mlx.mlx_vector_string_new_data(&names, if (k.spare == null) 1 else 2);
        defer _ = mlx.mlx_vector_string_free(outs);
        const x = mlx.mlx_fast_metal_kernel_new(k.name, ins, outs, k.source, k.header, true, false);
        if (x.ctx == null) return error.MetalKernelCompileFailed;
        k.made = x;
        return x;
    }
};

pub const Int = struct { [*:0]const u8, c_int };

/// One launch of `k`, whose source knows the numbers' type `dt` as `k.dtype`, and what it writes.
pub fn launch(g: *Graph, k: *Kernel, ins: []const Array, out: []const c_int, dt: mlx.mlx_dtype, grid: [3]c_int, team: [3]c_int, ints: []const Int) !Array {
    return launchAs(g, k, ins, out, dt, dt, grid, team, ints);
}

/// `launch` for a kernel whose output has a type of its own.
pub fn launchAs(g: *Graph, k: *Kernel, ins: []const Array, out: []const c_int, to: mlx.mlx_dtype, dt: mlx.mlx_dtype, grid: [3]c_int, team: [3]c_int, ints: []const Int) !Array {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, out.ptr, out.len, to));
    if (k.spare) |x| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ out[0], x[1] }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, team[0], team[1], team[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, k.dtype, dt));
    for (ints) |i| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, i[0], i[1]));
    const in = mlx.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_array_free(in);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try k.get(), in, cfg, g.s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, outs, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return g.adopt(y);
}
