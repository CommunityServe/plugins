//! mHC hyper-connections (ERNIE 5.5's residual replacement), ported from the LeanZero reference
//! (`deepseek_v4_hyper_connection.py`: `_hc_ops`, `hc_expand`, `HyperHead`) with ERNIE's RMS factor
//! `1 / (sqrt(mean(x^2)) + eps)` for the pre-mix and vLLM's `rsqrt(mean + eps)` for the head.
//!
//! The two per-layer steps are also traced once into MLX-compiled closures (weights as inputs, so one
//! compiled function serves every layer): MLX fuses the elementwise chain into far fewer kernels, which is
//! what a decode step is bound by. The plain-op form stays as the fallback and the definition.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const A = c.mlx_array;

pub const HyperConnection = struct {
    hc_mult: u32,
    iters: u32,
    eps: f32,
    norm_eps: f32,
    fn_: A,
    base: A,
    scale: A,

    pub const Pre = struct { collapsed: A, post: A, comb: A };

    /// The pre mix: collapse the streams to one hidden row and return the post/comb mixes the expand reads.
    pub fn pre(self: *const HyperConnection, g: *ops.Graph, x: A) !Pre {
        // Compiled per input shape (MLX caches each): one trace per prompt chunk width.
        if (Fns.ensure(self, g.s)) return self.preCompiled(g, x) catch {
            Fns.noteFailure();
            return self.preOps(g, x);
        };
        return self.preOps(g, x);
    }

    /// Put a sublayer's output back into the streams: `post * x + comb^T * residual`.
    pub fn expand(self: *const HyperConnection, g: *ops.Graph, x: A, residual: A, post: A, comb: A) !A {
        if (Fns.ensure(self, g.s)) return self.expandCompiled(g, x, residual, post, comb) catch {
            Fns.noteFailure();
            return self.expandOps(g, x, residual, post, comb);
        };
        return self.expandOps(g, x, residual, post, comb);
    }

    fn preOps(self: *const HyperConnection, g: *ops.Graph, x: A) !Pre {
        return preMix(g, x, self.fn_, self.base, self.scale, self.hc_mult, self.iters, self.eps, self.norm_eps);
    }

    fn expandOps(self: *const HyperConnection, g: *ops.Graph, x: A, residual: A, post: A, comb: A) !A {
        _ = self;
        return expandMix(g, x, residual, post, comb);
    }

    fn preCompiled(self: *const HyperConnection, g: *ops.Graph, x: A) !Pre {
        const ins = [_]A{ x, self.fn_, self.base, self.scale };
        var out: [3]A = undefined;
        try applyClosure(g, Fns.pre_c.?, &ins, &out);
        return .{ .collapsed = out[0], .post = out[1], .comb = out[2] };
    }

    fn expandCompiled(self: *const HyperConnection, g: *ops.Graph, x: A, residual: A, post: A, comb: A) !A {
        _ = self;
        const ins = [_]A{ x, residual, post, comb };
        var out: [1]A = undefined;
        try applyClosure(g, Fns.exp_c.?, &ins, &out);
        return out[0];
    }
};

/// Applies a compiled closure and adopts its outputs into the graph.
fn applyClosure(g: *ops.Graph, cls: c.mlx_closure, ins: []const A, out: []A) !void {
    const vec = c.mlx_vector_array_new_data(ins.ptr, ins.len);
    defer _ = c.mlx_vector_array_free(vec);
    var res = c.mlx_vector_array_new();
    defer _ = c.mlx_vector_array_free(res);
    if (c.mlx_closure_apply(&res, cls, vec) != 0) return error.MlxOpFailed;
    for (out, 0..) |*o, i| {
        o.* = c.mlx_array_new();
        if (c.mlx_vector_array_get(o, res, i) != 0) return error.MlxOpFailed;
        o.* = try g.track(o.*);
    }
}

/// The one compiled pair, shared by every layer (the weights arrive as closure inputs).
const Fns = struct {
    var pre_c: ?c.mlx_closure = null;
    var exp_c: ?c.mlx_closure = null;
    
    var hc_mult: u32 = 0;
    var iters: u32 = 0;
    var eps: f32 = 0;
    var norm_eps: f32 = 0;
    var stream: c.mlx_stream = .{ .ctx = null };
    /// A failed apply latches the plain-op path (logged once) instead of retrying every layer.
    var failed: bool = false;
    /// Compiled-closure fallbacks since load, for the meters line.
    pub var fallbacks: u64 = 0;

    fn noteFailure() void {
        fallbacks += 1;
        if (!failed) {
            failed = true;
            std.log.err("ernie55: compiled hyper-connection failed; using plain ops", .{});
        }
    }

    /// Releases the compiled pair (model unload).
    pub fn deinit() void {
        if (pre_c) |cl| _ = c.mlx_closure_free(cl);
        if (exp_c) |cl| _ = c.mlx_closure_free(cl);
        pre_c = null;
        exp_c = null;
        hc_mult = 0;
        iters = 0;
        stream = .{ .ctx = null };
        failed = false;
        fallbacks = 0;
    }

    fn ensure(self: *const HyperConnection, s: c.mlx_stream) bool {
        if (failed) return false;
        if (pre_c != null and exp_c != null and hc_mult == self.hc_mult and iters == self.iters and
            eps == self.eps and norm_eps == self.norm_eps and stream.ctx == s.ctx)
        {
            return true;
        }
        if (pre_c) |cl| _ = c.mlx_closure_free(cl);
        if (exp_c) |cl| _ = c.mlx_closure_free(cl);
        pre_c = null;
        exp_c = null;
        hc_mult = self.hc_mult;
        iters = self.iters;
        eps = self.eps;
        norm_eps = self.norm_eps;
        stream = s;

        const raw_pre = c.mlx_closure_new_func(&preClosure);
        var compiled_pre = c.mlx_closure_new();
        const rc_pre = c.mlx_compile(&compiled_pre, raw_pre, false);
        _ = c.mlx_closure_free(raw_pre);
        if (rc_pre != 0) {
            _ = c.mlx_closure_free(compiled_pre);
            return false;
        }
        pre_c = compiled_pre;

        const raw_exp = c.mlx_closure_new_func(&expClosure);
        var compiled_exp = c.mlx_closure_new();
        const rc_exp = c.mlx_compile(&compiled_exp, raw_exp, false);
        _ = c.mlx_closure_free(raw_exp);
        if (rc_exp != 0) {
            _ = c.mlx_closure_free(compiled_exp);
            return false;
        }
        exp_c = compiled_exp;
        return true;
    }
};

fn preClosure(res: [*c]c.mlx_vector_array, inputs: c.mlx_vector_array) callconv(.c) c_int {
    var in: [4]A = undefined;
    for (&in, 0..) |*a, i| {
        a.* = c.mlx_array_new();
        if (c.mlx_vector_array_get(a, inputs, i) != 0) return 1;
    }
    defer {
        for (in) |a| _ = c.mlx_array_free(a);
    }
    var g = ops.Graph.init(Fns.stream);
    defer g.deinit();
    const out = preMix(&g, in[0], in[1], in[2], in[3], Fns.hc_mult, Fns.iters, Fns.eps, Fns.norm_eps) catch return 1;
    const outs = [_]A{ out.collapsed, out.post, out.comb };
    if (c.mlx_vector_array_set_data(res, &outs, 3) != 0) return 1;
    return 0;
}

fn expClosure(res: [*c]c.mlx_vector_array, inputs: c.mlx_vector_array) callconv(.c) c_int {
    var in: [4]A = undefined;
    for (&in, 0..) |*a, i| {
        a.* = c.mlx_array_new();
        if (c.mlx_vector_array_get(a, inputs, i) != 0) return 1;
    }
    defer {
        for (in) |a| _ = c.mlx_array_free(a);
    }
    var g = ops.Graph.init(Fns.stream);
    defer g.deinit();
    const out = expandMix(&g, in[0], in[1], in[2], in[3]) catch return 1;
    const outs = [_]A{out};
    if (c.mlx_vector_array_set_data(res, &outs, 1) != 0) return 1;
    return 0;
}

/// The pre mix as a plain function (the closure's body and the fallback).
fn preMix(g: *ops.Graph, x: A, fn_: A, base: A, scale: A, hc: u32, iters: u32, eps: f32, norm_eps: f32) !HyperConnection.Pre {
    const hcm: c_int = @intCast(hc);
    const mix: c_int = @intCast((2 + hc) * hc);
    const y = try g.astype(x, c.MLX_FLOAT32);
    const flat = try g.flatten(y, 2, 3);
    const rms = try g.sqrt(try g.meanAxis(try g.square(flat), -1, true));
    const dot = try g.matmul(flat, try g.transposeAxes(fn_, &.{ 1, 0 }));
    const mixes = try g.div(dot, try g.add(rms, try g.scalar(norm_eps)));

    var parts: [3]A = undefined;
    try g.splitSections(mixes, &.{ hcm, 2 * hcm }, -1, &parts);
    const s0 = try g.slice(scale, &.{0}, &.{1}, &.{1});
    const s1 = try g.slice(scale, &.{1}, &.{2}, &.{1});
    const s2 = try g.slice(scale, &.{2}, &.{3}, &.{1});
    const pre_mix = try g.add(try g.sigmoid(try g.add(try g.mul(parts[0], s0), try g.slice(base, &.{0}, &.{hcm}, &.{1}))), try g.scalar(eps));
    const post = try g.mul(try g.sigmoid(try g.add(try g.mul(parts[1], s1), try g.slice(base, &.{hcm}, &.{2 * hcm}, &.{1}))), try g.scalar(2.0));

    const xs = ops.shape(x);
    const b: c_int = xs[0];
    const l: c_int = xs[1];
    var comb = try g.reshape(parts[2], &.{ b, l, hcm, hcm });
    comb = try g.add(try g.mul(comb, s2), try g.reshape(try g.slice(base, &.{2 * hcm}, &.{mix}, &.{1}), &.{ hcm, hcm }));
    comb = try g.add(try g.softmaxAxis(comb, -1, true), try g.scalar(eps));
    comb = try g.div(comb, try g.add(try g.sumAxis(comb, -2, true), try g.scalar(eps)));
    var it: u32 = 1;
    while (it < iters) : (it += 1) {
        comb = try g.div(comb, try g.add(try g.sumAxis(comb, -1, true), try g.scalar(eps)));
        comb = try g.div(comb, try g.add(try g.sumAxis(comb, -2, true), try g.scalar(eps)));
    }
    const collapsed = try g.astype(try g.sumAxis(try g.mul(try g.expandDims(pre_mix, 3), y), 2, false), c.mlx_array_dtype(x));
    return .{ .collapsed = collapsed, .post = post, .comb = comb };
}

fn expandMix(g: *ops.Graph, x: A, residual: A, post: A, comb: A) !A {
    const y = try g.mul(try g.expandDims(post, 3), try g.expandDims(x, 2));
    const r = try g.matmul(try g.swapaxes(comb, -1, -2), try g.astype(residual, c.MLX_FLOAT32));
    return g.astype(try g.add(y, r), c.mlx_array_dtype(x));
}

/// Compiled-closure fallbacks since load (for the meters line).
pub fn closureFallbacks() u64 {
    return Fns.fallbacks;
}

/// Releases the compiled HC functions (called when the model unloads).
pub fn deinitCompiled() void {
    Fns.deinit();
}

pub const Head = struct {
    hc_mult: u32,
    norm_eps: f32,
    hc_eps: f32,
    fn_: A,
    base: A,
    scale: A,

    /// `(sigmoid(mixes * scale + base) + eps) . streams`, the model's final collapse.
    pub fn call(g: *ops.Graph, self: *const Head, x: A) !A {
        const y = try g.astype(x, c.MLX_FLOAT32);
        const flat = try g.flatten(y, 2, 3);
        const z = try g.fastRmsNorm(flat, null, self.norm_eps);
        const mixes = try g.matmul(z, try g.transposeAxes(self.fn_, &.{ 1, 0 }));
        const pre_mix = try g.add(try g.sigmoid(try g.add(try g.mul(mixes, self.scale), self.base)), try g.scalar(self.hc_eps));
        return g.astype(try g.sumAxis(try g.mul(try g.expandDims(pre_mix, 3), y), 2, false), c.mlx_array_dtype(x));
    }
};
