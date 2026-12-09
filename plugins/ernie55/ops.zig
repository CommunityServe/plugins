//! Thin mlx-c plumbing shared by the forward: an arena of live arrays for one step and the ops the layers use.

const std = @import("std");
const c = @import("mlx_c");

pub const A = c.mlx_array;
pub const S = c.mlx_stream;
const gpa = std.heap.c_allocator;

pub fn shape(a: A) []const c_int {
    const n = c.mlx_array_ndim(a);
    return c.mlx_array_shape(a)[0..n];
}

/// One forward's arrays, freed together. Every op result is tracked here.
pub const Graph = struct {
    s: S,
    live: std.ArrayList(A) = .empty,

    pub fn init(s: S) Graph {
        return .{ .s = s };
    }
    pub fn deinit(g: *Graph) void {
        for (g.live.items) |x| _ = c.mlx_array_free(x);
        g.live.deinit(gpa);
    }
    fn keep(g: *Graph, a: A) !A {
        try g.live.append(gpa, a);
        return a;
    }
    /// Adopts an array this code owns into the graph's arena (freed at deinit).
    pub fn track(g: *Graph, a: A) !A {
        return g.keep(a);
    }
    /// `f(&out, args..., stream)`; the result lives until `deinit`.
    pub fn op(g: *Graph, comptime f: anytype, args: anytype) !A {
        var r = c.mlx_array_new();
        if (@call(.auto, f, .{&r} ++ args ++ .{g.s}) != 0) {
            _ = c.mlx_array_free(r);
            // The failing call's array operands, so an MLX shape refusal names its op.
            inline for (args) |arg| {
                const T = @TypeOf(arg);
                if (T == A) {
                    if (arg.ctx != null) {
                        const nd = c.mlx_array_ndim(arg);
                        std.log.err("ernie55: {s} operand shape {any}", .{ @typeName(@TypeOf(f)), c.mlx_array_shape(arg)[0..nd] });
                    }
                } else if (T == []const c_int) {
                    std.log.err("ernie55: {s} dims {any}", .{ @typeName(@TypeOf(f)), arg });
                } else if (T == c.mlx_vector_array) {
                    for (0..c.mlx_vector_array_size(arg)) |i| {
                        var a = c.mlx_array_new();
                        defer _ = c.mlx_array_free(a);
                        if (c.mlx_vector_array_get(&a, arg, @intCast(i)) != 0) continue;
                        if (a.ctx == null) continue;
                        const nd = c.mlx_array_ndim(a);
                        std.log.err("ernie55: {s} input[{d}] shape {any}", .{ @typeName(@TypeOf(f)), i, c.mlx_array_shape(a)[0..nd] });
                    }
                }
            }
            return error.MlxOpFailed;
        }
        return g.keep(r);
    }

    // random
    /// A PRNG key from `seed` (the graph owns it).
    pub fn randomKey(g: *Graph, seed: u64) !A {
        var r = c.mlx_array_new();
        if (c.mlx_random_key(&r, seed) != 0) {
            _ = c.mlx_array_free(r);
            return error.MlxOpFailed;
        }
        return g.keep(r);
    }
    /// One draw along `axis` of `logits` under `key` (uint32 ids).
    pub fn randomCategorical(g: *Graph, logits: A, axis: c_int, key: A) !A {
        return g.op(c.mlx_random_categorical, .{ logits, axis, key });
    }

    pub fn scalar(g: *Graph, v: f32) !A {
        return g.keep(c.mlx_array_new_float32(v));
    }
    pub fn equalsShape(g: *Graph, a: A, dims: []const c_int) !A {
        return g.op(c.mlx_reshape, .{ a, dims.ptr, dims.len });
    }

    // elementwise
    pub fn add(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_add, .{ a, b });
    }
    pub fn sub(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_subtract, .{ a, b });
    }
    pub fn mul(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_multiply, .{ a, b });
    }
    pub fn div(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_divide, .{ a, b });
    }
    pub fn matmul(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_matmul, .{ a, b });
    }
    pub fn sigmoid(g: *Graph, a: A) !A {
        return g.op(c.mlx_sigmoid, .{a});
    }
    pub fn tanh(g: *Graph, a: A) !A {
        return g.op(c.mlx_tanh, .{a});
    }
    pub fn exp(g: *Graph, a: A) !A {
        return g.op(c.mlx_exp, .{a});
    }
    pub fn sqrt(g: *Graph, a: A) !A {
        return g.op(c.mlx_sqrt, .{a});
    }
    pub fn square(g: *Graph, a: A) !A {
        return g.op(c.mlx_square, .{a});
    }
    pub fn maximum(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_maximum, .{ a, b });
    }
    pub fn minimum(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_minimum, .{ a, b });
    }
    pub fn abs(g: *Graph, a: A) !A {
        return g.op(c.mlx_abs, .{a});
    }
    pub fn lessEqual(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_less_equal, .{ a, b });
    }
    pub fn less(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_less, .{ a, b });
    }
    pub fn greater(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_greater, .{ a, b });
    }
    pub fn greaterEqual(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_greater_equal, .{ a, b });
    }
    pub fn negative(g: *Graph, a: A) !A {
        return g.op(c.mlx_negative, .{a});
    }
    pub fn logicalAnd(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_logical_and, .{ a, b });
    }
    pub fn floorDivide(g: *Graph, a: A, b: A) !A {
        return g.op(c.mlx_floor_divide, .{ a, b });
    }
    /// A u32 array of `vals` with `dims` (the data is copied).
    pub fn fromU32(g: *Graph, vals: []const u32, dims: []const c_int) !A {
        return g.keep(c.mlx_array_new_data(vals.ptr, dims.ptr, @intCast(dims.len), c.MLX_UINT32));
    }
    pub fn scalarInt(g: *Graph, v: c_int) !A {
        var val = v;
        const dims = [_]c_int{1};
        return g.keep(c.mlx_array_new_data(&val, &dims, 1, c.MLX_INT32));
    }
    pub fn einsum(g: *Graph, subs: [*:0]const u8, arrays: []const A) !A {
        const vec = c.mlx_vector_array_new_data(arrays.ptr, arrays.len);
        defer _ = c.mlx_vector_array_free(vec);
        return g.op(c.mlx_einsum, .{ subs, vec });
    }
    pub fn where(g: *Graph, cond: A, a: A, b: A) !A {
        return g.op(c.mlx_where, .{ cond, a, b });
    }

    // reductions
    pub fn meanAxis(g: *Graph, a: A, axis: c_int, keepdims: bool) !A {
        return g.op(c.mlx_mean_axis, .{ a, axis, keepdims });
    }
    pub fn sumAxis(g: *Graph, a: A, axis: c_int, keepdims: bool) !A {
        return g.op(c.mlx_sum_axis, .{ a, axis, keepdims });
    }
    pub fn maxAxis(g: *Graph, a: A, axis: c_int, keepdims: bool) !A {
        return g.op(c.mlx_max_axis, .{ a, axis, keepdims });
    }
    pub fn softmaxAxis(g: *Graph, a: A, axis: c_int, precise: bool) !A {
        return g.op(c.mlx_softmax_axis, .{ a, axis, precise });
    }

    // shape
    pub fn reshape(g: *Graph, a: A, dims: []const c_int) !A {
        return g.op(c.mlx_reshape, .{ a, dims.ptr, dims.len });
    }
    pub fn transposeAxes(g: *Graph, a: A, axes: []const c_int) !A {
        return g.op(c.mlx_transpose_axes, .{ a, axes.ptr, axes.len });
    }
    pub fn swapaxes(g: *Graph, a: A, x1: c_int, x2: c_int) !A {
        return g.op(c.mlx_swapaxes, .{ a, x1, x2 });
    }
    pub fn expandDims(g: *Graph, a: A, axis: c_int) !A {
        return g.op(c.mlx_expand_dims, .{ a, axis });
    }
    pub fn broadcastTo(g: *Graph, a: A, dims: []const c_int) !A {
        return g.op(c.mlx_broadcast_to, .{ a, dims.ptr, dims.len });
    }
    pub fn flatten(g: *Graph, a: A, start: c_int, end: c_int) !A {
        return g.op(c.mlx_flatten, .{ a, start, end });
    }
    pub fn astype(g: *Graph, a: A, dtype: c.mlx_dtype) !A {
        return g.op(c.mlx_astype, .{ a, dtype });
    }
    pub fn takeAxis(g: *Graph, a: A, idx: A, axis: c_int) !A {
        return g.op(c.mlx_take_axis, .{ a, idx, axis });
    }
    pub fn takeAlongAxis(g: *Graph, a: A, idx: A, axis: c_int) !A {
        return g.op(c.mlx_take_along_axis, .{ a, idx, axis });
    }
    pub fn argmaxAxis(g: *Graph, a: A, axis: c_int, keepdims: bool) !A {
        return g.op(c.mlx_argmax_axis, .{ a, axis, keepdims });
    }
    pub fn argpartitionAxis(g: *Graph, a: A, kth: c_int, axis: c_int) !A {
        return g.op(c.mlx_argpartition_axis, .{ a, kth, axis });
    }
    pub fn argsortAxis(g: *Graph, a: A, axis: c_int) !A {
        return g.op(c.mlx_argsort_axis, .{ a, axis });
    }
    pub fn slice(g: *Graph, a: A, start: []const c_int, stop: []const c_int, strides: []const c_int) !A {
        return g.op(c.mlx_slice, .{ a, start.ptr, start.len, stop.ptr, stop.len, strides.ptr, strides.len });
    }
    pub fn concatenateAxis(g: *Graph, arrays: []const A, axis: c_int) !A {
        const vec = c.mlx_vector_array_new_data(arrays.ptr, arrays.len);
        defer _ = c.mlx_vector_array_free(vec);
        return g.op(c.mlx_concatenate_axis, .{ vec, axis });
    }
    /// `out.len` = `indices.len` + 1 sections of `a` along `axis`.
    pub fn splitSections(g: *Graph, a: A, indices: []const c_int, axis: c_int, out: []A) !void {
        var vec = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(vec);
        if (c.mlx_split_sections(&vec, a, indices.ptr, indices.len, axis, g.s) != 0) return error.MlxOpFailed;
        for (out, 0..) |*o, i| {
            var r = c.mlx_array_new();
            if (c.mlx_vector_array_get(&r, vec, i) != 0) {
                _ = c.mlx_array_free(r);
                return error.MlxOpFailed;
            }
            o.* = try g.keep(r);
        }
    }

    /// Forces the graph up to `a` (debug/parity bisection).
    pub fn force(g: *Graph, a: A) void {
        _ = g;
        forceAll(&.{a});
    }

    /// Evaluates several arrays in ONE call: whichever array the graph reaches second is already
    /// computed, so a branch read later (a tap feeding the draft head) never re-runs the trunk.
    pub fn forceAll(list: []const A) void {
        if (list.len == 0) return;
        const vec = c.mlx_vector_array_new_data(list.ptr, list.len);
        _ = c.mlx_eval(vec);
        _ = c.mlx_vector_array_free(vec);
    }

    /// A bool mask as an additive one in `dtype` (0 kept, -inf masked), which SDPA accepts beside bf16.
    pub fn additiveMask(g: *Graph, mask: A, dtype: c.mlx_dtype) !A {
        const zero = try g.scalar(0);
        const neg = try g.scalar(-std.math.inf(f32));
        return g.astype(try g.where(mask, zero, neg), dtype);
    }

    pub fn fastRmsNorm(g: *Graph, x: A, weight: ?A, eps: f32) !A {
        const w = if (weight) |w| w else c.mlx_array{ .ctx = null };
        return g.op(c.mlx_fast_rms_norm, .{ x, w, eps });
    }

    pub fn fastLayerNorm(g: *Graph, x: A, weight: A, bias: A, eps: f32) !A {
        return g.op(c.mlx_fast_layer_norm, .{ x, weight, bias, eps });
    }

    /// `logits + t0*relu(r0-logits) + t1*relu(logits-r1) + t2*relu(r2-logits)^2 + t3*relu(logits-r3)^2`
    pub fn multimax(g: *Graph, logits: A, ranges: A, ts: A) !A {
        const zero = try g.scalar(0);
        const r = [_]A{ try g.slice(ranges, &.{0}, &.{1}, &.{1}), try g.slice(ranges, &.{1}, &.{2}, &.{1}), try g.slice(ranges, &.{2}, &.{3}, &.{1}), try g.slice(ranges, &.{3}, &.{4}, &.{1}) };
        const t = [_]A{ try g.slice(ts, &.{0}, &.{1}, &.{1}), try g.slice(ts, &.{1}, &.{2}, &.{1}), try g.slice(ts, &.{2}, &.{3}, &.{1}), try g.slice(ts, &.{3}, &.{4}, &.{1}) };
        const low = try g.maximum(try g.sub(r[0], logits), zero);
        const high = try g.maximum(try g.sub(logits, r[1]), zero);
        const low2 = try g.square(try g.maximum(try g.sub(r[2], logits), zero));
        const high2 = try g.square(try g.maximum(try g.sub(logits, r[3]), zero));
        var out = try g.add(logits, try g.mul(t[0], low));
        out = try g.add(out, try g.mul(t[1], high));
        out = try g.add(out, try g.mul(t[2], low2));
        return g.add(out, try g.mul(t[3], high2));
    }
};
