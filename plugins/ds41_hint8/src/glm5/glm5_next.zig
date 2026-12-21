//! Cut from mlx-serve src/plugins/glm5_next/glm5_next.zig by scripts/sync_ds41.py: only what the runner names.

const std = @import("std");
const kernelSource = @import("../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;

pub const HC: c_int = 4;

pub const Collapsed = struct {
    /// [B, S, D] in the stream's dtype: the sublayer input before its norm.
    x: mlx.mlx_array,
    /// f32 [B, S, HC]
    post: mlx.mlx_array,
    /// f32 [B, S, HC, HC]
    comb: mlx.mlx_array,

    pub fn deinit(self: *Collapsed) void {
        for ([_]mlx.mlx_array{ self.x, self.post, self.comb }) |a| _ = mlx.mlx_array_free(a);
    }
};

/// `post * x + comb^T @ stream` in f32, one thread per 4 columns of a row (all HC streams).
const EXPAND_SOURCE = kernelSource("plugins/glm5_next/kernels/expand.metal");

var expand_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `post * x + comb^T @ stream`, in f32, back to the stream's dtype: the new stream.
pub fn expand(s: mlx.mlx_stream, x: mlx.mlx_array, stream: mlx.mlx_array, c: *const Collapsed) !mlx.mlx_array {
    if (!mlx.streamIsGpu(s)) return expandOps(s, x, stream, c);
    const sh = mlx.getShape(stream);
    const dt = mlx.mlx_array_dtype(stream);
    const kern = expand_kernel orelse blk: {
        const ins = [_][*:0]const u8{ "x", "res", "post", "comb" };
        const outs = [_][*:0]const u8{"out"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const k = mlx.mlx_fast_metal_kernel_new("glm5_hc_expand", iv, ov, EXPAND_SOURCE, "", true, false);
        if (k.ctx == null) return error.MetalKernelCompileFailed;
        expand_kernel = k;
        break :blk k;
    };
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_astype(&xc, x, dt, s));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, sh.ptr, sh.len, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divTrunc(sh[3], 4), sh[0] * sh[1], 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, @min(256, @divTrunc(sh[3], 4)), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", HC));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", sh[3]));
    const inputs = [_]mlx.mlx_array{ xc, stream, c.post, c.comb };
    const iv = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// `expand` as MLX ops: post * x + comb^T @ stream as f32 multiply-adds (no TF32 matmul),
/// rounded once to the stream's dtype.
fn expandOps(s: mlx.mlx_stream, x: mlx.mlx_array, stream: mlx.mlx_array, c: *const Collapsed) !mlx.mlx_array {
    var sc = Scope.init(std.heap.page_allocator, s);
    defer sc.deinit();
    const sh = mlx.getShape(stream);
    const sf = try sc.astype(stream, .float32);
    var out = try sc.mul(try sc.reshape(c.post, &.{ sh[0], sh[1], HC, 1 }), try sc.reshape(try sc.astype(x, .float32), &.{ sh[0], sh[1], 1, sh[3] }));
    for (0..HC) |j| {
        const jc: c_int = @intCast(j);
        const comb_j = try sc.reshape(try sc.slice(c.comb, 2, jc, jc + 1), &.{ sh[0], sh[1], HC, 1 });
        out = try sc.add(out, try sc.mul(comb_j, try sc.slice(sf, 2, jc, jc + 1)));
    }
    return sc.out(try sc.astype(out, mlx.mlx_array_dtype(stream)));
}

