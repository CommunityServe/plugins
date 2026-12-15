//! Single-seam wrapper module over the mlx-serve plugin kit (`mlx_serve_raw`).
//!
//! Passed as `mlx_serve` to `qwen4_hint8` and as `sdk` to `turbonax` in `build.zig`, so 100% of
//! custom Metal kernel creation, free, and apply calls from both `qwen4_hint8` and `turbonax`
//! share one `metal_launch` host binding and route through `Host.kernel` + `HostGpu.launch`
//! (`mlxlc_apply`) when served inside `mlx-serve`.

const raw = @import("mlx_serve_raw");
pub const metal_launch = @import("metal_launch.zig");
pub const quicksilver_bridge = @import("quicksilver_bridge");

// Re-export the plugin kit top-level namespaces verbatim (identical Zig types & modules).
pub const abi = raw.abi;
pub const sdk = raw.sdk;
pub const host = raw.host;
pub const dylib = raw.dylib;
pub const generation = raw.generation;
pub const wav = raw.wav;
pub const ane = raw.ane;
pub const mlx_ops = raw.mlx_ops;
pub const mlx_array = raw.mlx_array;
pub const log = raw.log;
pub const startup_work = raw.startup_work;
pub const mlx_scope = raw.mlx_scope;
pub const system = raw.system;
pub const mlx_device = raw.mlx_device;
pub const streamed = raw.streamed;
pub const foreign = raw.foreign;
pub const bases = raw.bases;
pub const bill = raw.bill;
pub const outside_model = raw.outside_model;
pub const mlx_kernels = raw.mlx_kernels;
pub const mlx_state = raw.mlx_state;
pub const util = raw.util;
pub const quant = raw.quant;
pub const weights = raw.weights;
pub const config = raw.config;
pub const tokenizer = raw.tokenizer;
pub const spec = raw.spec;
pub const vision = raw.vision;
pub const testing = raw.testing;
pub const blocks = raw.blocks;
pub const nax_host = raw.nax_host;

/// Wrapped `kit.mlx` namespace: identical types and functions to `raw.mlx`, except
/// `mlx_fast_metal_kernel_{new,free,apply}` route through `metal_launch` (`Host.kernel` +
/// `HostGpu.launch` when bound, stock `raw.mlx` fallback when unbound).
pub const mlx = struct {
    const base = raw.mlx;
    const qs_b = quicksilver_bridge;

    // Intercepted custom Metal kernel seam (Host.kernel/mlxlc + Quicksilver direct Metal).
    pub fn mlx_fast_metal_kernel_new(
        name: [*:0]const u8,
        input_names: base.mlx_vector_string,
        output_names: base.mlx_vector_string,
        source: [*:0]const u8,
        header: [*:0]const u8,
        ensure_row_contiguous: bool,
        atomic_outputs: bool,
    ) base.mlx_fast_metal_kernel {
        const k = metal_launch.mlx_fast_metal_kernel_new(
            name,
            input_names,
            output_names,
            source,
            header,
            ensure_row_contiguous,
            atomic_outputs,
        );
        qs_b.recordKernelNew(k, name, input_names, output_names, source, header, ensure_row_contiguous, atomic_outputs);
        return k;
    }

    pub fn mlx_fast_metal_kernel_free(k: base.mlx_fast_metal_kernel) c_int {
        qs_b.recordKernelFree(k);
        return metal_launch.mlx_fast_metal_kernel_free(k);
    }

    pub fn mlx_fast_metal_kernel_apply(
        res: *base.mlx_vector_array,
        kernel: base.mlx_fast_metal_kernel,
        inputs: base.mlx_vector_array,
        cfg: base.mlx_fast_metal_kernel_config,
        stream: base.mlx_stream,
    ) c_int {
        if (qs_b.hookFastMetalKernelApply(res, kernel, inputs, cfg)) |rc| return rc;
        return metal_launch.mlx_fast_metal_kernel_apply(res, kernel, inputs, cfg, stream);
    }

    pub fn mlx_fast_metal_kernel_config_new() base.mlx_fast_metal_kernel_config {
        const c = base.mlx_fast_metal_kernel_config_new();
        qs_b.recordConfigNew(c);
        return c;
    }

    pub fn mlx_fast_metal_kernel_config_free(c: base.mlx_fast_metal_kernel_config) c_int {
        qs_b.recordConfigFree(c);
        return base.mlx_fast_metal_kernel_config_free(c);
    }

    pub fn mlx_fast_metal_kernel_config_add_output_arg(
        c: base.mlx_fast_metal_kernel_config,
        shape: [*]const c_int,
        size: usize,
        dtype: base.mlx_dtype,
    ) c_int {
        qs_b.recordConfigAddOutputArg(c, shape, size, dtype);
        return base.mlx_fast_metal_kernel_config_add_output_arg(c, shape, size, dtype);
    }

    pub fn mlx_fast_metal_kernel_config_set_grid(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        qs_b.recordConfigSetGrid(c, x, y, z);
        return base.mlx_fast_metal_kernel_config_set_grid(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_thread_group(c: base.mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) c_int {
        qs_b.recordConfigSetThreadGroup(c, x, y, z);
        return base.mlx_fast_metal_kernel_config_set_thread_group(c, x, y, z);
    }

    pub fn mlx_fast_metal_kernel_config_set_init_value(c: base.mlx_fast_metal_kernel_config, val: f32) c_int {
        qs_b.recordConfigSetInitValue(c, val);
        return base.mlx_fast_metal_kernel_config_set_init_value(c, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_int(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: c_int) c_int {
        qs_b.recordConfigAddTemplateInt(c, name, val);
        return base.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) c_int {
        qs_b.recordConfigAddTemplateBool(c, name, val);
        return base.mlx_fast_metal_kernel_config_add_template_arg_bool(c, name, val);
    }

    pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(c: base.mlx_fast_metal_kernel_config, name: [*:0]const u8, dtype: base.mlx_dtype) c_int {
        qs_b.recordConfigAddTemplateDtype(c, name, dtype);
        return base.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, name, dtype);
    }

    // Session-scoped Quicksilver intercepts (zero cost outside active Quicksilver capture session).
    pub fn getShape(a: base.mlx_array) []const c_int {
        if (qs_b.isQsArray(a)) {
            const p = qs_b.hookArrayShape(a) orelse return &.{};
            const n = qs_b.hookArrayNdim(a) orelse return &.{};
            return p[0..n];
        }
        return base.getShape(a);
    }

    pub fn mlx_array_new() base.mlx_array {
        if (qs_b.inSession()) return qs_b.hookArrayNew() orelse .{ .ctx = null };
        return base.mlx_array_new();
    }

    pub fn mlx_array_free(a: base.mlx_array) c_int {
        if (qs_b.hookArrayFree(a)) return 0;
        return base.mlx_array_free(a);
    }

    pub fn mlx_array_set(dst: *base.mlx_array, src: base.mlx_array) c_int {
        if (qs_b.hookArraySet(dst, src)) |rc| return rc;
        if (qs_b.isQsArray(dst.*) or qs_b.isQsArray(src)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_set(dst, src);
    }

    pub fn mlx_array_new_data(data: ?*const anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype) base.mlx_array {
        if (qs_b.hookArrayNewData(data, shape, dim, dtype)) |a| return a;
        return base.mlx_array_new_data(data, shape, dim, dtype);
    }

    pub fn mlx_array_new_float(val: f32) base.mlx_array {
        if (qs_b.hookArrayNewFloat(val)) |a| return a;
        return base.mlx_array_new_float(val);
    }

    pub fn mlx_array_new_int(val: c_int) base.mlx_array {
        if (qs_b.hookArrayNewInt(val)) |a| return a;
        return base.mlx_array_new_int(val);
    }

    pub fn mlx_array_new_bool(val: bool) base.mlx_array {
        if (qs_b.hookArrayNewBool(val)) |a| return a;
        return base.mlx_array_new_bool(val);
    }

    pub fn mlx_array_eval(a: base.mlx_array) c_int {
        if (qs_b.hookArrayEval(a)) return 0;
        return base.mlx_array_eval(a);
    }

    pub fn mlx_eval(v: base.mlx_vector_array) c_int {
        if (qs_b.hookEval(v)) return 0;
        return base.mlx_eval(v);
    }

    pub fn mlx_async_eval(v: base.mlx_vector_array) c_int {
        if (qs_b.hookEval(v)) return 0;
        return base.mlx_async_eval(v);
    }

    pub fn mlx_transpose_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.hookTransposeAxes(res, a, axes, axes_num)) |rc| return rc;
        return base.mlx_transpose_axes(res, a, axes, axes_num, s);
    }

    pub fn mlx_full(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, vals: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.hookFull(res, shape, shape_num, vals, dtype)) |rc| return rc;
        return base.mlx_full(res, shape, shape_num, vals, dtype, s);
    }

    pub fn mlx_array_dtype(a: base.mlx_array) base.mlx_dtype {
        if (qs_b.hookArrayDtype(a)) |dt| return dt;
        return base.mlx_array_dtype(a);
    }

    pub fn mlx_array_ndim(a: base.mlx_array) usize {
        if (qs_b.hookArrayNdim(a)) |n| return n;
        return base.mlx_array_ndim(a);
    }

    pub fn mlx_array_size(a: base.mlx_array) usize {
        if (qs_b.hookArraySize(a)) |n| return n;
        return base.mlx_array_size(a);
    }

    pub fn mlx_array_itemsize(a: base.mlx_array) usize {
        if (qs_b.hookArrayItemsize(a)) |n| return n;
        return base.mlx_array_itemsize(a);
    }

    pub fn mlx_array_shape(a: base.mlx_array) [*]const c_int {
        if (qs_b.hookArrayShape(a)) |p| return p;
        return base.mlx_array_shape(a);
    }

    pub fn mlx_array_strides(a: base.mlx_array) [*]const usize {
        if (qs_b.hookArrayStrides(a)) |p| return p;
        return base.mlx_array_strides(a);
    }

    pub fn mlx_vector_array_new() base.mlx_vector_array {
        if (qs_b.inSession()) return qs_b.hookVecNew() orelse .{ .ctx = null };
        return base.mlx_vector_array_new();
    }

    pub fn mlx_vector_array_new_data(data: [*]const base.mlx_array, size: usize) base.mlx_vector_array {
        if (qs_b.inSession()) return qs_b.hookVecNewData(data, size) orelse .{ .ctx = null };
        return base.mlx_vector_array_new_data(data, size);
    }

    pub fn mlx_vector_array_new_value(val: base.mlx_array) base.mlx_vector_array {
        if (qs_b.inSession() or qs_b.isQsArray(val)) {
            const arr = [_]base.mlx_array{val};
            return qs_b.hookVecNewData(&arr, 1) orelse .{ .ctx = null };
        }
        return base.mlx_vector_array_new_value(val);
    }

    pub fn mlx_vector_array_append_value(vec: base.mlx_vector_array, val: base.mlx_array) c_int {
        if (qs_b.hookVecAppend(vec, val)) |rc| return rc;
        if (qs_b.isQsArray(val) or qs_b.isQsVec(vec)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_vector_array_append_value(vec, val);
    }

    pub fn mlx_vector_array_size(vec: base.mlx_vector_array) usize {
        if (qs_b.hookVecSize(vec)) |n| return n;
        return base.mlx_vector_array_size(vec);
    }

    pub fn mlx_vector_array_get(res: *base.mlx_array, vec: base.mlx_vector_array, idx: usize) c_int {
        if (qs_b.hookVecGet(res, vec, idx)) |rc| return rc;
        if (qs_b.isQsArray(res.*) or qs_b.isQsVec(vec)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_vector_array_get(res, vec, idx);
    }

    pub fn mlx_vector_array_free(vec: base.mlx_vector_array) c_int {
        if (qs_b.hookVecFree(vec)) return 0;
        return base.mlx_vector_array_free(vec);
    }

    pub fn mlx_reshape(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.hookReshape(res, a, shape, shape_num)) |rc| return rc;
        return base.mlx_reshape(res, a, shape, shape_num, s);
    }

    pub fn mlx_view(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.hookView(res, a, dtype)) |rc| return rc;
        return base.mlx_view(res, a, dtype, s);
    }

    pub fn mlx_squeeze(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookSqueeze(res, a)) |rc| return rc;
        return base.mlx_squeeze(res, a, s);
    }

    pub fn mlx_expand_dims(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.hookExpandDims(res, a, axis)) |rc| return rc;
        return base.mlx_expand_dims(res, a, axis, s);
    }

    pub fn mlx_copy(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookCopy(res, a)) |rc| return rc;
        return base.mlx_copy(res, a, s);
    }

    pub fn mlx_slice(
        res: *base.mlx_array,
        a: base.mlx_array,
        start: [*]const c_int,
        start_num: usize,
        stop: [*]const c_int,
        stop_num: usize,
        strides: [*]const c_int,
        strides_num: usize,
        s: base.mlx_stream,
    ) c_int {
        if (qs_b.hookSlice(res, a, start, start_num, stop, stop_num, strides, strides_num)) |rc| return rc;
        return base.mlx_slice(res, a, start, start_num, stop, stop_num, strides, strides_num, s);
    }

    pub fn mlx_contiguous(res: *base.mlx_array, a: base.mlx_array, allow_col_major: bool, s: base.mlx_stream) c_int {
        if (qs_b.hookContiguous(res, a)) |rc| return rc;
        return base.mlx_contiguous(res, a, allow_col_major, s);
    }

    pub fn mlx_take_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.hookTakeAxis(res, a, indices, axis)) |rc| return rc;
        return base.mlx_take_axis(res, a, indices, axis, s);
    }

    pub fn mlx_tile(res: *base.mlx_array, a: base.mlx_array, reps: [*]const c_int, reps_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.hookTile(res, a, reps, reps_num)) |rc| return rc;
        return base.mlx_tile(res, a, reps, reps_num, s);
    }

    pub fn mlx_fast_rms_norm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (qs_b.hookFastRmsNorm(res, x, w, eps)) |rc| return rc;
        return base.mlx_fast_rms_norm(res, x, w, eps, s);
    }

    pub fn mlx_matmul(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookMatmul(res, a, b)) |rc| return rc;
        return base.mlx_matmul(res, a, b, s);
    }

    pub fn mlx_quantized_matmul(
        res: *base.mlx_array,
        x: base.mlx_array,
        w: base.mlx_array,
        scales: base.mlx_array,
        biases: base.mlx_array,
        transpose: bool,
        group_size: base.mlx_optional_int,
        bits: base.mlx_optional_int,
        mode: [*:0]const u8,
        s: base.mlx_stream,
    ) c_int {
        if (qs_b.hookQuantizedMatmul(res, x, w, scales, biases, transpose, group_size, bits, mode)) |rc| return rc;
        return base.mlx_quantized_matmul(res, x, w, scales, biases, transpose, group_size, bits, mode, s);
    }

    pub fn mlx_concatenate_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.hookConcatenateAxis(res, arrays, axis)) |rc| return rc;
        return base.mlx_concatenate_axis(res, arrays, axis, s);
    }

    pub fn mlx_astype(res: *base.mlx_array, a: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.hookAstype(res, a, dtype)) |rc| return rc;
        return base.mlx_astype(res, a, dtype, s);
    }

    pub fn mlx_zeros(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.hookZeros(res, shape, shape_num, dtype)) |rc| return rc;
        return base.mlx_zeros(res, shape, shape_num, dtype, s);
    }

    pub fn mlx_add(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookAdd(res, a, b)) |rc| return rc;
        return base.mlx_add(res, a, b, s);
    }

    pub fn mlx_subtract(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookSubtract(res, a, b)) |rc| return rc;
        return base.mlx_subtract(res, a, b, s);
    }

    pub fn mlx_multiply(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookMultiply(res, a, b)) |rc| return rc;
        return base.mlx_multiply(res, a, b, s);
    }

    pub fn mlx_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookDivide(res, a, b)) |rc| return rc;
        return base.mlx_divide(res, a, b, s);
    }

    pub fn mlx_sigmoid(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.hookSigmoid(res, a)) |rc| return rc;
        return base.mlx_sigmoid(res, a, s);
    }

    pub fn mlx_argmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.hookArgmaxAxis(res, a, axis, keepdims)) |rc| return rc;
        return base.mlx_argmax_axis(res, a, axis, keepdims, s);
    }

    pub fn mlx_fast_scaled_dot_product_attention(
        res: *base.mlx_array,
        queries: base.mlx_array,
        keys: base.mlx_array,
        values: base.mlx_array,
        scale: f32,
        mask_mode: [*:0]const u8,
        mask_arr: base.mlx_array,
        sinks: base.mlx_array,
        force_fused: bool,
        s: base.mlx_stream,
    ) c_int {
        if (qs_b.inSession()) {
            if (mask_arr.ctx != null or sinks.ctx != null) return qs_b.logFail(@src().fn_name, "mask_arr or sinks non-null in session");
            if (qs_b.hookFastSdpa(res, queries, keys, values, scale, mask_mode)) |rc| return rc;
            return qs_b.logFail(@src().fn_name, "hookFastSdpa returned null");
        }
        return base.mlx_fast_scaled_dot_product_attention(res, queries, keys, values, scale, mask_mode, mask_arr, sinks, force_fused, s);
    }

    // Session-abort safety guards for unimplemented MLX ops reachable from decode/DF2 fallbacks:
    // prevents any odd-tagged `QsArray` handle from ever escaping into raw `libmlxc` (clean capture abort instead of segfault).
    pub fn mlx_logsumexp_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logsumexp_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_tanh(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_tanh(res, a, s);
    }
    pub fn mlx_where(res: *base.mlx_array, cond: base.mlx_array, x: base.mlx_array, y: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_where(res, cond, x, y, s);
    }
    pub fn mlx_argpartition_axis(res: *base.mlx_array, a: base.mlx_array, kth: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_argpartition_axis(res, a, kth, axis, s);
    }
    pub fn mlx_take_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_take_along_axis(res, a, indices, axis, s);
    }
    pub fn mlx_sum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sum_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_softmax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, precise: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_softmax_axis(res, a, axis, precise, s);
    }
    pub fn mlx_negative(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_negative(res, a, s);
    }
    pub fn mlx_argsort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_argsort_axis(res, a, axis, s);
    }
    pub fn mlx_floor_divide(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_floor_divide(res, a, b, s);
    }
    pub fn mlx_broadcast_to(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_broadcast_to(res, a, shape, shape_num, s);
    }
    pub fn mlx_stack_axis(res: *base.mlx_array, arrays: base.mlx_vector_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_stack_axis(res, arrays, axis, s);
    }
    pub fn mlx_exp(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_exp(res, a, s);
    }
    pub fn mlx_rsqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_rsqrt(res, a, s);
    }
    pub fn mlx_sqrt(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sqrt(res, a, s);
    }
    pub fn mlx_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_equal(res, a, b, s);
    }
    pub fn mlx_greater(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_greater(res, a, b, s);
    }
    pub fn mlx_less(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_less(res, a, b, s);
    }
    pub fn mlx_maximum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_maximum(res, a, b, s);
    }
    pub fn mlx_minimum(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_minimum(res, a, b, s);
    }
    pub fn mlx_gather_mm(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_gather_mm(res, a, b, lhs_indices, rhs_indices, sorted_indices, s);
    }
    pub fn mlx_gather_qmm(res: *base.mlx_array, x: base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, lhs_indices: base.mlx_array, rhs_indices: base.mlx_array, transpose: bool, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, sorted_indices: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_gather_qmm(res, x, w, scales, biases, lhs_indices, rhs_indices, transpose, group_size, bits, mode, global_scale, sorted_indices, s);
    }
    pub fn mlx_topk_axis(res: *base.mlx_array, a: base.mlx_array, k: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_topk_axis(res, a, k, axis, s);
    }
    pub fn mlx_sort_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sort_axis(res, a, axis, s);
    }
    pub fn mlx_dequantize(res: *base.mlx_array, w: base.mlx_array, scales: base.mlx_array, biases: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_dequantize(res, w, scales, biases, group_size, bits, mode, global_scale, dtype, s);
    }
    pub fn mlx_quantize(res: *base.mlx_vector_array, w: base.mlx_array, group_size: base.mlx_optional_int, bits: base.mlx_optional_int, mode: [*:0]const u8, global_scale: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_quantize(res, w, group_size, bits, mode, global_scale, s);
    }
    pub fn mlx_conv1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv1d(res, input, weight, stride, padding, dilation, groups, s);
    }
    pub fn mlx_transpose(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_transpose(res, a, s);
    }
    pub fn mlx_swapaxes(res: *base.mlx_array, a: base.mlx_array, axis1: c_int, axis2: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_swapaxes(res, a, axis1, axis2, s);
    }
    pub fn mlx_split(res: *base.mlx_vector_array, a: base.mlx_array, num_splits: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_split(res, a, num_splits, axis, s);
    }
    pub fn mlx_pad(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, low_pad: [*]const c_int, low_pad_num: usize, high_pad: [*]const c_int, high_pad_num: usize, pad_value: base.mlx_array, mode: [*:0]const u8, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_pad(res, a, axes, axes_num, low_pad, low_pad_num, high_pad, high_pad_num, pad_value, mode, s);
    }
    pub fn mlx_depends(res: *base.mlx_vector_array, inputs: base.mlx_vector_array, dependencies: base.mlx_vector_array) c_int {
        if (qs_b.hookDepends(res, inputs, dependencies)) |rc| return rc;
        return base.mlx_depends(res, inputs, dependencies);
    }
    pub fn mlx_as_strided(res: *base.mlx_array, a: base.mlx_array, shape: [*]const c_int, shape_num: usize, strides: [*]const i64, strides_num: usize, offset: usize, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_as_strided(res, a, shape, shape_num, strides, strides_num, offset, s);
    }
    pub fn mlx_ones(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_ones(res, shape, shape_num, dtype, s);
    }
    pub fn mlx_arange(res: *base.mlx_array, start: f64, stop: f64, step: f64, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_arange(res, start, stop, step, dtype, s);
    }
    pub fn mlx_put_along_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_put_along_axis(res, a, indices, values, axis, s);
    }
    pub fn mlx_scatter_add_axis(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, values: base.mlx_array, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_scatter_add_axis(res, a, indices, values, axis, s);
    }
    pub fn _mlx_array_is_available(res: *bool, arr: base.mlx_array) c_int {
        if (qs_b.isQsArray(arr)) {
            res.* = false;
            return 0;
        }
        return base._mlx_array_is_available(res, arr);
    }
    pub fn arrayIsAvailable(arr: base.mlx_array) bool {
        if (qs_b.isQsArray(arr)) return false;
        if (@hasDecl(base, "arrayIsAvailable")) {
            return base.arrayIsAvailable(arr);
        }
        var ready = false;
        return base._mlx_array_is_available(&ready, arr) == 0 and ready;
    }
    pub fn arrayStridesIfAvailable(arr: base.mlx_array) ?[*]const usize {
        if (qs_b.isQsArray(arr)) return qs_b.hookArrayStrides(arr);
        if (@hasDecl(base, "arrayStridesIfAvailable")) {
            return base.arrayStridesIfAvailable(arr);
        }
        if (!arrayIsAvailable(arr)) return null;
        return base.mlx_array_strides(arr);
    }
    pub fn mlx_array_data_bfloat16(arr: base.mlx_array) ?[*]const u16 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_bfloat16(arr);
    }
    pub fn mlx_array_data_bool(arr: base.mlx_array) ?[*]const bool {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_bool(arr);
    }
    pub fn mlx_array_data_float16(arr: base.mlx_array) ?[*]const f16 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_float16(arr);
    }
    pub fn mlx_array_data_float32(arr: base.mlx_array) ?[*]const f32 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_float32(arr);
    }
    pub fn mlx_array_data_int32(arr: base.mlx_array) ?[*]const i32 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_int32(arr);
    }
    pub fn mlx_array_data_uint16(arr: base.mlx_array) ?[*]const u16 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint16(arr);
    }
    pub fn mlx_array_data_uint32(arr: base.mlx_array) ?[*]const u32 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint32(arr);
    }
    pub fn mlx_array_data_uint64(arr: base.mlx_array) ?[*]const u64 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint64(arr);
    }
    pub fn mlx_array_data_uint8(arr: base.mlx_array) ?[*]const u8 {
        if (qs_b.isQsArray(arr)) return null;
        return base.mlx_array_data_uint8(arr);
    }
    pub fn mlx_array_item_bool(res: *bool, arr: base.mlx_array) c_int {
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_bool(res, arr);
    }
    pub fn mlx_array_item_float32(res: *f32, arr: base.mlx_array) c_int {
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_float32(res, arr);
    }
    pub fn mlx_array_item_int32(res: *i32, arr: base.mlx_array) c_int {
        if (qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_item_int32(res, arr);
    }
    pub fn mlx_slice_update(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: [*]const c_int, start_num: usize, stop: [*]const c_int, stop_num: usize, strides: [*]const c_int, strides_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_slice_update(res, src, update, start, start_num, stop, stop_num, strides, strides_num, s);
    }
    pub fn mlx_slice_update_dynamic(res: *base.mlx_array, src: base.mlx_array, update: base.mlx_array, start: base.mlx_array, axes: [*]const c_int, axes_num: usize, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_slice_update_dynamic(res, src, update, start, axes, axes_num, s);
    }
    pub fn mlx_fast_rope(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: c_int, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_rope(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_fast_rope_dynamic(res: *base.mlx_array, x: base.mlx_array, dims: c_int, traditional: bool, base_f: base.mlx_optional_float, scale: f32, offset: base.mlx_array, freqs: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_rope_dynamic(res, x, dims, traditional, base_f, scale, offset, freqs, s);
    }
    pub fn mlx_abs(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_abs(res, a, s);
    }
    pub fn mlx_addmm(res: *base.mlx_array, c_in: base.mlx_array, a: base.mlx_array, b: base.mlx_array, alpha: f32, beta: f32, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_addmm(res, c_in, a, b, alpha, beta, s);
    }
    pub fn mlx_all(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_all(res, a, keepdims, s);
    }
    pub fn mlx_any_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_any_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_arctan2(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_arctan2(res, a, b, s);
    }
    pub fn mlx_array_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, equal_nan: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_equal(res, a, b, equal_nan, s);
    }
    pub fn mlx_array_new_complex(real_val: f32, imag_val: f32) base.mlx_array {
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return .{ .ctx = null };
        }
        return base.mlx_array_new_complex(real_val, imag_val);
    }
    pub fn mlx_array_new_data_managed_payload(data: *anyopaque, shape: [*]const c_int, dim: c_int, dtype: base.mlx_dtype, payload: ?*anyopaque, dtor: *const fn (?*anyopaque) callconv(.c) void) base.mlx_array {
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return .{ .ctx = null };
        }
        return base.mlx_array_new_data_managed_payload(data, shape, dim, dtype, payload, dtor);
    }
    pub fn mlx_array_tostring(str: *base.mlx_string, arr: base.mlx_array) c_int {
        if (qs_b.inSession() or qs_b.isQsArray(arr)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_array_tostring(str, arr);
    }
    pub fn mlx_bitwise_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_bitwise_and(res, a, b, s);
    }
    pub fn mlx_bitwise_xor(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_bitwise_xor(res, a, b, s);
    }
    pub fn mlx_ceil(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_ceil(res, a, s);
    }
    pub fn mlx_clip(res: *base.mlx_array, a: base.mlx_array, a_min: base.mlx_array, a_max: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_clip(res, a, a_min, a_max, s);
    }
    pub fn mlx_closure_apply(res: *base.mlx_vector_array, cls: base.mlx_closure, input: base.mlx_vector_array) c_int {
        if (qs_b.inSession() or qs_b.isQsVec(input) or qs_b.isQsVec(res.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_closure_apply(res, cls, input);
    }
    pub fn mlx_conv2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, groups, s);
    }
    pub fn mlx_conv3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, groups, s);
    }
    pub fn mlx_conv_general(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: [*]const c_int, stride_num: usize, padding_lo: [*]const c_int, padding_lo_num: usize, padding_hi: [*]const c_int, padding_hi_num: usize, kernel_dilation: [*]const c_int, kernel_dilation_num: usize, input_dilation: [*]const c_int, input_dilation_num: usize, groups: c_int, flip: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_general(res, input, weight, stride, stride_num, padding_lo, padding_lo_num, padding_hi, padding_hi_num, kernel_dilation, kernel_dilation_num, input_dilation, input_dilation_num, groups, flip, s);
    }
    pub fn mlx_conv_transpose1d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride: c_int, padding: c_int, dilation: c_int, output_padding: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose1d(res, input, weight, stride, padding, dilation, output_padding, groups, s);
    }
    pub fn mlx_conv_transpose2d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, padding_0: c_int, padding_1: c_int, dilation_0: c_int, dilation_1: c_int, output_padding_0: c_int, output_padding_1: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose2d(res, input, weight, stride_0, stride_1, padding_0, padding_1, dilation_0, dilation_1, output_padding_0, output_padding_1, groups, s);
    }
    pub fn mlx_conv_transpose3d(res: *base.mlx_array, input: base.mlx_array, weight: base.mlx_array, stride_0: c_int, stride_1: c_int, stride_2: c_int, padding_0: c_int, padding_1: c_int, padding_2: c_int, dilation_0: c_int, dilation_1: c_int, dilation_2: c_int, output_padding_0: c_int, output_padding_1: c_int, output_padding_2: c_int, groups: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_conv_transpose3d(res, input, weight, stride_0, stride_1, stride_2, padding_0, padding_1, padding_2, dilation_0, dilation_1, dilation_2, output_padding_0, output_padding_1, output_padding_2, groups, s);
    }
    pub fn mlx_cos(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cos(res, a, s);
    }
    pub fn mlx_cummax_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cummax_axis(res, a, axis, reverse, inclusive, s);
    }
    pub fn mlx_cumsum_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: base.mlx_optional_dtype, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_cumsum_axis(res, a, axis, reverse, inclusive, dtype, s);
    }
    pub fn mlx_distributed_all_gather(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_all_gather(res, x, group, s);
    }
    pub fn mlx_distributed_all_sum(res: *base.mlx_array, x: base.mlx_array, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_all_sum(res, x, group, s);
    }
    pub fn mlx_distributed_recv(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_recv(res, shape, shape_num, dtype, src, group, s);
    }
    pub fn mlx_distributed_recv_like(res: *base.mlx_array, x: base.mlx_array, src: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_recv_like(res, x, src, group, s);
    }
    pub fn mlx_distributed_send(res: *base.mlx_array, x: base.mlx_array, dst: c_int, group: base.mlx_distributed_group, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_distributed_send(res, x, dst, group, s);
    }
    pub fn mlx_einsum(res: *base.mlx_array, subscripts: [*:0]const u8, operands: base.mlx_vector_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_einsum(res, subscripts, operands, s);
    }
    pub fn mlx_erf(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_erf(res, a, s);
    }
    pub fn mlx_fast_cuda_kernel_apply(outputs: *base.mlx_vector_array, cls: base.mlx_fast_cuda_kernel, inputs: base.mlx_vector_array, cfg: base.mlx_fast_cuda_kernel_config, s: base.mlx_stream) c_int {
        if (qs_b.inSession() or qs_b.isQsVec(inputs) or qs_b.isQsVec(outputs.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_cuda_kernel_apply(outputs, cls, inputs, cfg, s);
    }
    pub fn mlx_fast_layer_norm(res: *base.mlx_array, x: base.mlx_array, weight: base.mlx_array, bias: base.mlx_array, eps: f32, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fast_layer_norm(res, x, weight, bias, eps, s);
    }
    pub fn mlx_fft_irfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fft_irfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_fft_rfft(res: *base.mlx_array, a: base.mlx_array, n: c_int, axis: c_int, norm: base.mlx_fft_norm, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_fft_rfft(res, a, n, axis, norm, s);
    }
    pub fn mlx_floor(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_floor(res, a, s);
    }
    pub fn mlx_from_fp8(res: *base.mlx_array, x: base.mlx_array, dtype: base.mlx_dtype, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_from_fp8(res, x, dtype, s);
    }
    pub fn mlx_greater_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_greater_equal(res, a, b, s);
    }
    pub fn mlx_hadamard_transform(res: *base.mlx_array, a: base.mlx_array, scale: base.mlx_optional_float, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_hadamard_transform(res, a, scale, s);
    }
    pub fn mlx_imag(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_imag(res, a, s);
    }
    pub fn mlx_isfinite(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_isfinite(res, a, s);
    }
    pub fn mlx_left_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_left_shift(res, a, b, s);
    }
    pub fn mlx_less_equal(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_less_equal(res, a, b, s);
    }
    pub fn mlx_log(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log(res, a, s);
    }
    pub fn mlx_log1p(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log1p(res, a, s);
    }
    pub fn mlx_log2(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_log2(res, a, s);
    }
    pub fn mlx_logaddexp(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logaddexp(res, a, b, s);
    }
    pub fn mlx_logical_and(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_and(res, a, b, s);
    }
    pub fn mlx_logical_not(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_not(res, a, s);
    }
    pub fn mlx_logical_or(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_logical_or(res, a, b, s);
    }
    pub fn mlx_map_string_to_array_get(value: *base.mlx_array, map: base.mlx_map_string_to_array, key: [*:0]const u8) c_int {
        if (qs_b.inSession() or qs_b.isQsArray(value.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_get(value, map, key);
    }
    pub fn mlx_map_string_to_array_insert(map: base.mlx_map_string_to_array, key: [*:0]const u8, value: base.mlx_array) c_int {
        if (qs_b.inSession() or qs_b.isQsArray(value)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_insert(map, key, value);
    }
    pub fn mlx_map_string_to_array_iterator_next(key: anytype, value: *base.mlx_array, it: base.mlx_map_string_to_array_iterator) c_int {
        if (qs_b.inSession() or qs_b.isQsArray(value.*)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_map_string_to_array_iterator_next(key, value, it);
    }
    pub fn mlx_max(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_max(res, a, keepdims, s);
    }
    pub fn mlx_max_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_max_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_mean(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean(res, a, keepdims, s);
    }
    pub fn mlx_mean_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_mean_axes(res, a, axes, axes_num, keepdims, s);
    }
    pub fn mlx_min_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_min_axis(res, a, axis, keepdims, s);
    }
    pub fn mlx_power(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_power(res, a, b, s);
    }
    pub fn mlx_print_graph(os: anytype, namer: base.mlx_node_namer, outputs: base.mlx_vector_array) c_int {
        if (qs_b.inSession() or qs_b.isQsVec(outputs)) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_print_graph(os, namer, outputs);
    }
    pub fn mlx_random_bits(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, width: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_bits(res, shape, shape_num, width, key, s);
    }
    pub fn mlx_random_categorical(res: *base.mlx_array, logits: base.mlx_array, axis: c_int, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_categorical(res, logits, axis, key, s);
    }
    pub fn mlx_random_key(res: *base.mlx_array, seed: u64) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_key(res, seed);
    }
    pub fn mlx_random_normal(res: *base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, loc: f32, scale: f32, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_normal(res, shape, shape_num, dtype, loc, scale, key, s);
    }
    pub fn mlx_random_randint(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_randint(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_random_split(res_0: *base.mlx_array, res_1: *base.mlx_array, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_split(res_0, res_1, key, s);
    }
    pub fn mlx_random_uniform(res: *base.mlx_array, low: base.mlx_array, high: base.mlx_array, shape: [*]const c_int, shape_num: usize, dtype: base.mlx_dtype, key: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_random_uniform(res, low, high, shape, shape_num, dtype, key, s);
    }
    pub fn mlx_real(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_real(res, a, s);
    }
    pub fn mlx_remainder(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_remainder(res, a, b, s);
    }
    pub fn mlx_repeat_axis(res: *base.mlx_array, arr: base.mlx_array, repeats: c_int, axis: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_repeat_axis(res, arr, repeats, axis, s);
    }
    pub fn mlx_right_shift(res: *base.mlx_array, a: base.mlx_array, b: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_right_shift(res, a, b, s);
    }
    pub fn mlx_round(res: *base.mlx_array, a: base.mlx_array, decimals: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_round(res, a, decimals, s);
    }
    pub fn mlx_save_safetensors(file: [*:0]const u8, param: base.mlx_map_string_to_array, metadata: base.mlx_map_string_to_string) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_save_safetensors(file, param, metadata);
    }
    pub fn mlx_sign(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sign(res, a, s);
    }
    pub fn mlx_sin(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sin(res, a, s);
    }
    pub fn mlx_square(res: *base.mlx_array, a: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_square(res, a, s);
    }
    pub fn mlx_std(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_std(res, a, keepdims, ddof, s);
    }
    pub fn mlx_std_axes(res: *base.mlx_array, a: base.mlx_array, axes: [*]const c_int, axes_num: usize, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_std_axes(res, a, axes, axes_num, keepdims, ddof, s);
    }
    pub fn mlx_sum(res: *base.mlx_array, a: base.mlx_array, keepdims: bool, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_sum(res, a, keepdims, s);
    }
    pub fn mlx_take(res: *base.mlx_array, a: base.mlx_array, indices: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_take(res, a, indices, s);
    }
    pub fn mlx_to_fp8(res: *base.mlx_array, x: base.mlx_array, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_to_fp8(res, x, s);
    }
    pub fn mlx_topk(res: *base.mlx_array, a: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_topk(res, a, k, s);
    }
    pub fn mlx_tril(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_tril(res, x, k, s);
    }
    pub fn mlx_triu(res: *base.mlx_array, x: base.mlx_array, k: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_triu(res, x, k, s);
    }
    pub fn mlx_var_axis(res: *base.mlx_array, a: base.mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: base.mlx_stream) c_int {
        if (qs_b.inSession()) return qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
        return base.mlx_var_axis(res, a, axis, keepdims, ddof, s);
    }
    pub fn evalFields(value: anytype) !void {
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.evalFields(value);
    }
    pub fn stackEvaluated(parts: []const base.mlx_array, s: base.mlx_stream) !base.mlx_array {
        if (qs_b.inSession()) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.stackEvaluated(parts, s);
    }
    pub fn toGpuPool(arr: base.mlx_array) !base.mlx_array {
        if (qs_b.inSession() or qs_b.isQsArray(arr)) {
            _ = qs_b.logFail(@src().fn_name, "unhooked MLX op in session");
            return error.MlxError;
        }
        return base.toGpuPool(arr);
    }

    // Passthrough re-exports of `raw.mlx` (types, constants, and non-array helpers only).
    pub const DtypeStep = base.DtypeStep;
    pub const DtypeTrace = base.DtypeTrace;
    pub const MLX_FFT_NORM_BACKWARD = base.MLX_FFT_NORM_BACKWARD;
    pub const WiredLine = base.WiredLine;
    pub const WiredMode = base.WiredMode;
    pub const WiredPolicyResult = base.WiredPolicyResult;
    pub const WiredResidency = base.WiredResidency;
    pub const applyWiredPolicy = base.applyWiredPolicy;
    pub const armLatchingFaultForTest = base.armLatchingFaultForTest;
    pub const armLatchingFaultWithForTest = base.armLatchingFaultWithForTest;
    pub const check = base.check;
    pub const checkError = base.checkError;
    pub const checkErrorDecode = base.checkErrorDecode;
    pub const cudaAvailable = base.cudaAvailable;
    pub const cudaComputeCapability = base.cudaComputeCapability;
    pub const cudaDllSearchPath = base.cudaDllSearchPath;
    pub const cudaHomeDefault = base.cudaHomeDefault;
    pub const cudaIntegrated = base.cudaIntegrated;
    pub const drainGpu = base.drainGpu;
    pub const dropLatchedErrorUnless = base.dropLatchedErrorUnless;
    pub const dtypeBytes = base.dtypeBytes;
    pub const dtypeStep = base.dtypeStep;
    pub const dtypeTraceArm = base.dtypeTraceArm;
    pub const errorPending = base.errorPending;
    pub const exportCudaHome = base.exportCudaHome;
    pub const exportPtxCacheDir = base.exportPtxCacheDir;
    pub const fault = base.fault;
    pub const fault_chunk = base.fault_chunk;
    pub const fault_step = base.fault_step;
    pub const freeDeviceMemory = base.freeDeviceMemory;
    pub const gpuContextLost = base.gpuContextLost;
    pub const gpuStream = base.gpuStream;
    pub const installErrorHandler = base.installErrorHandler;
    pub const kernelReleaseIsWsl = base.kernelReleaseIsWsl;
    pub const latchErrorForTest = base.latchErrorForTest;
    pub const latch_shared = base.latch_shared;
    pub const latchedErrorIs = base.latchedErrorIs;
    pub const latchingFaultFiredForTest = base.latchingFaultFiredForTest;
    pub const logWired = base.logWired;
    pub const maxBufferLength = base.maxBufferLength;
    pub const maxRecommendedWorkingSet = base.maxRecommendedWorkingSet;
    pub const metalKernelsAvailable = base.metalKernelsAvailable;
    pub const mlxErrorIsContextLost = base.mlxErrorIsContextLost;
    pub const mlxErrorIsGpuTimeout = base.mlxErrorIsGpuTimeout;
    pub const mlxErrorIsMemory = base.mlxErrorIsMemory;
    pub const mlx_array = base.mlx_array;
    pub const mlx_clear_cache = base.mlx_clear_cache;
    pub const mlx_closure = base.mlx_closure;
    pub const mlx_closure_free = base.mlx_closure_free;
    pub const mlx_closure_new_func_payload = base.mlx_closure_new_func_payload;
    pub const mlx_compile = base.mlx_compile;
    pub const mlx_compile_cache = base.mlx_compile_cache;
    pub const mlx_cuda_is_available = base.mlx_cuda_is_available;
    pub const mlx_default_cpu_stream_new = base.mlx_default_cpu_stream_new;
    pub const mlx_default_gpu_stream_new = base.mlx_default_gpu_stream_new;
    pub const mlx_detail_compile_clear_cache = base.mlx_detail_compile_clear_cache;
    pub const mlx_device = base.mlx_device;
    pub const mlx_device_free = base.mlx_device_free;
    pub const mlx_device_get_type = base.mlx_device_get_type;
    pub const mlx_device_info = base.mlx_device_info;
    pub const mlx_device_info_free = base.mlx_device_info_free;
    pub const mlx_device_info_get = base.mlx_device_info_get;
    pub const mlx_device_info_get_size = base.mlx_device_info_get_size;
    pub const mlx_device_info_get_string = base.mlx_device_info_get_string;
    pub const mlx_device_info_new = base.mlx_device_info_new;
    pub const mlx_device_is_available = base.mlx_device_is_available;
    pub const mlx_device_new = base.mlx_device_new;
    pub const mlx_device_new_type = base.mlx_device_new_type;
    pub const mlx_device_type = base.mlx_device_type;
    pub const mlx_distributed_group = base.mlx_distributed_group;
    pub const mlx_distributed_group_free = base.mlx_distributed_group_free;
    pub const mlx_distributed_group_get_rank = base.mlx_distributed_group_get_rank;
    pub const mlx_distributed_group_get_size = base.mlx_distributed_group_get_size;
    pub const mlx_distributed_group_new = base.mlx_distributed_group_new;
    pub const mlx_distributed_init = base.mlx_distributed_init;
    pub const mlx_distributed_is_available = base.mlx_distributed_is_available;
    pub const mlx_dtype = base.mlx_dtype;
    pub const mlx_error_handler_func = base.mlx_error_handler_func;
    pub const mlx_fast_cuda_kernel = base.mlx_fast_cuda_kernel;
    pub const mlx_fast_cuda_kernel_config = base.mlx_fast_cuda_kernel_config;
    pub const mlx_fast_cuda_kernel_config_add_output_arg = base.mlx_fast_cuda_kernel_config_add_output_arg;
    pub const mlx_fast_cuda_kernel_config_add_template_arg_dtype = base.mlx_fast_cuda_kernel_config_add_template_arg_dtype;
    pub const mlx_fast_cuda_kernel_config_add_template_arg_int = base.mlx_fast_cuda_kernel_config_add_template_arg_int;
    pub const mlx_fast_cuda_kernel_config_free = base.mlx_fast_cuda_kernel_config_free;
    pub const mlx_fast_cuda_kernel_config_new = base.mlx_fast_cuda_kernel_config_new;
    pub const mlx_fast_cuda_kernel_config_set_grid = base.mlx_fast_cuda_kernel_config_set_grid;
    pub const mlx_fast_cuda_kernel_config_set_thread_group = base.mlx_fast_cuda_kernel_config_set_thread_group;
    pub const mlx_fast_cuda_kernel_free = base.mlx_fast_cuda_kernel_free;
    pub const mlx_fast_cuda_kernel_new = base.mlx_fast_cuda_kernel_new;
    pub const mlx_fast_metal_kernel = base.mlx_fast_metal_kernel;
    pub const mlx_fast_metal_kernel_config = base.mlx_fast_metal_kernel_config;
    pub const mlx_fast_metal_kernel_config_set_verbose = base.mlx_fast_metal_kernel_config_set_verbose;
    pub const mlx_fft_norm = base.mlx_fft_norm;
    pub const mlx_get_active_memory = base.mlx_get_active_memory;
    pub const mlx_get_cache_memory = base.mlx_get_cache_memory;
    pub const mlx_get_default_device = base.mlx_get_default_device;
    pub const mlx_get_peak_memory = base.mlx_get_peak_memory;
    pub const mlx_io_reader = base.mlx_io_reader;
    pub const mlx_io_reader_free = base.mlx_io_reader_free;
    pub const mlx_io_reader_new = base.mlx_io_reader_new;
    pub const mlx_io_vtable = base.mlx_io_vtable;
    pub const mlx_load_safetensors = base.mlx_load_safetensors;
    pub const mlx_load_safetensors_reader = base.mlx_load_safetensors_reader;
    pub const mlx_map_string_to_array = base.mlx_map_string_to_array;
    pub const mlx_map_string_to_array_free = base.mlx_map_string_to_array_free;
    pub const mlx_map_string_to_array_iterator = base.mlx_map_string_to_array_iterator;
    pub const mlx_map_string_to_array_iterator_free = base.mlx_map_string_to_array_iterator_free;
    pub const mlx_map_string_to_array_iterator_new = base.mlx_map_string_to_array_iterator_new;
    pub const mlx_map_string_to_array_new = base.mlx_map_string_to_array_new;
    pub const mlx_map_string_to_string = base.mlx_map_string_to_string;
    pub const mlx_map_string_to_string_free = base.mlx_map_string_to_string_free;
    pub const mlx_map_string_to_string_get = base.mlx_map_string_to_string_get;
    pub const mlx_map_string_to_string_insert = base.mlx_map_string_to_string_insert;
    pub const mlx_map_string_to_string_new = base.mlx_map_string_to_string_new;
    pub const mlx_metal_is_available = base.mlx_metal_is_available;
    pub const mlx_node_namer = base.mlx_node_namer;
    pub const mlx_node_namer_free = base.mlx_node_namer_free;
    pub const mlx_node_namer_new = base.mlx_node_namer_new;
    pub const mlx_optional_dtype = base.mlx_optional_dtype;
    pub const mlx_optional_float = base.mlx_optional_float;
    pub const mlx_optional_int = base.mlx_optional_int;
    pub const mlx_random_seed = base.mlx_random_seed;
    pub const mlx_reset_peak_memory = base.mlx_reset_peak_memory;
    pub const mlx_set_cache_limit = base.mlx_set_cache_limit;
    pub const mlx_set_default_device = base.mlx_set_default_device;
    pub const mlx_set_error_handler = base.mlx_set_error_handler;
    pub const mlx_set_memory_limit = base.mlx_set_memory_limit;
    pub const mlx_set_wired_limit = base.mlx_set_wired_limit;
    pub const mlx_stream = base.mlx_stream;
    pub const mlx_stream_equal = base.mlx_stream_equal;
    pub const mlx_stream_free = base.mlx_stream_free;
    pub const mlx_stream_get_device = base.mlx_stream_get_device;
    pub const mlx_stream_new = base.mlx_stream_new;
    pub const mlx_stream_new_device = base.mlx_stream_new_device;
    pub const mlx_stream_set = base.mlx_stream_set;
    pub const mlx_string = base.mlx_string;
    pub const mlx_string_data = base.mlx_string_data;
    pub const mlx_string_free = base.mlx_string_free;
    pub const mlx_string_new = base.mlx_string_new;
    pub const mlx_synchronize = base.mlx_synchronize;
    pub const mlx_vector_array = base.mlx_vector_array;
    pub const mlx_vector_string = base.mlx_vector_string;
    pub const mlx_vector_string_free = base.mlx_vector_string_free;
    pub const mlx_vector_string_new = base.mlx_vector_string_new;
    pub const mlx_vector_string_new_data = base.mlx_vector_string_new_data;
    pub const mlx_version = base.mlx_version;
    pub const noGpuBackend = base.noGpuBackend;
    pub const peekErrorName = base.peekErrorName;
    pub const prefillKeepsCudaGraphs = base.prefillKeepsCudaGraphs;
    pub const ptxCacheDir = base.ptxCacheDir;
    pub const resetDtypeTraceForTest = base.resetDtypeTraceForTest;
    pub const resetFaultChunkForTest = base.resetFaultChunkForTest;
    pub const resetGpuContextLostForTest = base.resetGpuContextLostForTest;
    pub const setCudaGraphs = base.setCudaGraphs;
    pub const stampId = base.stampId;
    pub const streamIsGpu = base.streamIsGpu;
    pub const streamOnGpuDevice = base.streamOnGpuDevice;
    pub const takeError = base.takeError;
    pub const takeErrorIf = base.takeErrorIf;
    pub const virtualGpu = base.virtualGpu;
    pub const weightLoadOnGpu = base.weightLoadOnGpu;
    pub const weightLoadStream = base.weightLoadStream;
    pub const weightsInDeviceMemory = base.weightsInDeviceMemory;
    pub const weightsInGpuPool = base.weightsInGpuPool;
    pub const wiredCap = base.wiredCap;
    pub const wiredFitTarget = base.wiredFitTarget;
    pub const wiredResidency = base.wiredResidency;
    pub const wired_limit_shared = base.wired_limit_shared;
    pub const wired_line_shared = base.wired_line_shared;
};
