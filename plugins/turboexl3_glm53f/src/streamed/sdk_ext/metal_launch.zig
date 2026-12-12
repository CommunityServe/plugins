//! The plugin's one seam for MLX custom Metal kernels (every arch: DeepSeek V4.1's EXL3 texts, MiMo's decode and prompt
//! texts, GLM-5.3's and GLM-5.3-Flash's): mlx-c's `mlx_fast_metal_kernel_new` / `_free` / `_apply`, same signatures and
//! contracts, through the host table the plugin keeps at its load (its `kernel` and `HostGpu.launch`, mlx-serve's
//! launch cache, csrc/mlx_launch_cache.inc; mlx-c's own with no table kept). A kernel made here keeps a launch cache:
//! each variant (template arguments, input dtypes and address classes, output dtypes) runs MLX's own apply until MLX
//! has built its library, then launches MLX's cached pipeline directly, without regenerating and rehashing the kernel's
//! source on every call (the pinned MLX's per-launch cost). Same pipeline, same arguments: bit-identical results.
//! Grid, threadgroup and output shapes are read from the config on every launch, as MLX's; a config with an init value
//! always runs MLX's apply.

const std = @import("std");
const kit = @import("mlx_serve");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const common = kit.abi.common;

extern "c" fn mlx_vector_string_size(vec: mlx.mlx_vector_string) usize;
extern "c" fn mlx_vector_string_get(res: *?[*:0]const u8, vec: mlx.mlx_vector_string, idx: usize) c_int;

/// The most input or output names one kernel takes.
const max_names = 32;

/// The server's kernel of the text (one per name and text for the process, launched through its pipeline once MLX has
/// built it); mlx-c's own with no table kept.
pub fn mlx_fast_metal_kernel_new(name: [*c]const u8, input_names: mlx.mlx_vector_string, output_names: mlx.mlx_vector_string, source: [*c]const u8, header: [*c]const u8, ensure_row_contiguous: bool, atomic_outputs: bool) mlx.mlx_fast_metal_kernel {
    const nm = std.mem.span(name);
    const src = std.mem.span(source);
    const hdr = std.mem.span(header);
    const h = sdk.host.get() orelse return mlx.mlx_fast_metal_kernel_new(nm.ptr, input_names, output_names, src.ptr, hdr.ptr, ensure_row_contiguous, atomic_outputs);
    var ins: [max_names]common.Str = undefined;
    var outs: [max_names]common.Str = undefined;
    const n_in = names(input_names, &ins) orelse return .{};
    const n_out = names(output_names, &outs) orelse return .{};
    const desc: kit.abi.host.KernelDesc = .{
        .ensure_row_contiguous = ensure_row_contiguous,
        .atomic_outputs = atomic_outputs,
        .digest = kit.host.digest(src, hdr),
        .name = .of(nm),
        .source = .of(src),
        .header = .of(hdr),
        .inputs = .of(ins[0..n_in]),
        .outputs = .of(outs[0..n_out]),
    };
    return .{ .ctx = h.kernel(&desc) };
}

fn names(v: mlx.mlx_vector_string, out: *[max_names]common.Str) ?usize {
    const n = mlx_vector_string_size(v);
    if (n > max_names) return null;
    for (out[0..n], 0..) |*o, i| {
        var p: ?[*:0]const u8 = null;
        if (mlx_vector_string_get(&p, v, i) != 0) return null;
        o.* = .of(std.mem.span(p orelse return null));
    }
    return n;
}

/// The server keeps its kernels for the process; mlx-c's own are freed.
pub fn mlx_fast_metal_kernel_free(k: mlx.mlx_fast_metal_kernel) void {
    if (sdk.host.get() == null) _ = mlx.mlx_fast_metal_kernel_free(k);
}

/// `mlx_fast_metal_kernel_apply`'s contract through the server's launcher (`HostGpu.launch`): 0, or -1 refused.
pub fn mlx_fast_metal_kernel_apply(outputs: *mlx.mlx_vector_array, k: mlx.mlx_fast_metal_kernel, inputs: mlx.mlx_vector_array, config: mlx.mlx_fast_metal_kernel_config, stream: mlx.mlx_stream) c_int {
    const g = sdk.host.gpu() orelse return mlx.mlx_fast_metal_kernel_apply(outputs, k, inputs, config, stream);
    return if (g.launch(g.ctx, @ptrCast(outputs), k.ctx, .{ .ctx = inputs.ctx }, .{ .ctx = config.ctx }, .{ .ctx = stream.ctx }).isOk()) 0 else -1;
}
