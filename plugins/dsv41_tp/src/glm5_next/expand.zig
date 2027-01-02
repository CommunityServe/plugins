//! The hyper-connection expand of mlx-serve's GLM-5-Next, which DeepSeek-V4.1's stream runs on.
//! copied_from: mlx-serve src/plugins/glm5_next/glm5_next.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const inside = @import("../deepseek_v41/inside.zig");
const Scope = @import("mlx_serve").mlx_scope.Scope;

pub const HC: c_int = 4;

/// How a sublayer's output `[B, S, D]` joins the stream.
pub const Collapsed = struct {
    /// f32 [B, S, HC]
    post: mlx.mlx_array,
    /// f32 [B, S, HC, HC]
    comb: mlx.mlx_array,
};

/// `post * x + comb^T @ stream` in f32, one thread per 4 columns of a row (all HC streams).
const EXPAND_SOURCE = kernelSource("plugins/glm5_next/kernels/expand.metal");

/// `EXPAND_SOURCE` of one row that waits itself for `x`, a sum of the ranks.
pub const EXPAND_WAIT_SOURCE = @import("../deepseek_v41/deepseek_v41.zig").patched(
    EXPAND_SOURCE,
    "const float4 xv = float4(*(const device vec<T, 4>*)(x + (size_t)row * D + 4 * d4));",
    kernelSource("plugins/glm5_next/kernels/expand_wait.metal"),
);

var expand_kernel: ?mlx.mlx_fast_metal_kernel = null;
/// `EXPAND_WAIT_SOURCE`, built at its first launch. Public so that a test can put a faulty one here.
pub var wait_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `post * x + comb^T @ stream`, in f32, back to the stream's dtype: the new stream.
pub fn expand(s: mlx.mlx_stream, x: mlx.mlx_array, stream: mlx.mlx_array, c: *const Collapsed) !mlx.mlx_array {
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
    return launch(kern, s, x, stream, c);
}

/// `expand` of one bf16 row on `EXPAND_WAIT_SOURCE`, for a server where `inside.waits()`: the same words. `x` `[1, D]` is the sum itself; a
/// view would cross in its place. Null for another shape.
pub fn expandWaiting(s: mlx.mlx_stream, x: mlx.mlx_array, stream: mlx.mlx_array, c: *const Collapsed) !?mlx.mlx_array {
    const sh = mlx.getShape(stream);
    if (sh[0] * sh[1] != 1 or @rem(sh[3], 4) != 0 or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(stream) != .bfloat16) return null;
    if (wait_kernel == null) wait_kernel = try inside.build("glm5_hc_expand_wait", &.{ "x", "res", "post", "comb" }, &.{"out"}, EXPAND_WAIT_SOURCE, "", .{ .waits = &.{"x"} });
    return try launch(wait_kernel.?, s, x, stream, c);
}

fn launch(kern: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream, x: mlx.mlx_array, stream: mlx.mlx_array, c: *const Collapsed) !mlx.mlx_array {
    const sh = mlx.getShape(stream);
    const dt = mlx.mlx_array_dtype(stream);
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
