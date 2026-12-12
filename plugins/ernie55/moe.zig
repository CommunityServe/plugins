//! ERNIE 5.5's FFN stack, ported from the LeanZero reference: SiTU-GLU (`SituAndMul`), the dense MLP (layer 0
//! and the shared expert), and the latent MoE (two sigmoid routers, bias for selection, learnable per-expert
//! scale, experts in the latent space, latent norm before the down projection).
//!
//! The MoE is also traced into MLX-compiled closures for one-row steps, keyed by weight layout: the weights
//! arrive as closure inputs, so one compiled function serves every layer of a given layout.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const weights = @import("weights.zig");
const A = c.mlx_array;
const gpa = std.heap.c_allocator;

/// `beta*tanh(g/beta)*sigmoid(g) * linear_beta*tanh(u/linear_beta)`, in fp32, cast back to `up`'s dtype.
pub fn situGlu(g: *ops.Graph, up: A, gate: A, beta: f32, linear_beta: f32) !A {
    const dt = c.mlx_array_dtype(up);
    const gf = try g.astype(gate, c.MLX_FLOAT32);
    const uf = try g.astype(up, c.MLX_FLOAT32);
    var gg = try g.mul(try g.tanh(try g.div(gf, try g.scalar(beta))), try g.scalar(beta));
    gg = try g.mul(gg, try g.sigmoid(gf));
    var uu = uf;
    if (linear_beta != 0) uu = try g.mul(try g.tanh(try g.div(uf, try g.scalar(linear_beta))), try g.scalar(linear_beta));
    return g.astype(try g.mul(gg, uu), dt);
}

pub const DenseMlp = struct {
    gate: weights.Linear,
    up: weights.Linear,
    down: weights.Linear,
    beta: f32,
    linear_beta: f32,

    pub fn call(self: *const DenseMlp, g: *ops.Graph, x: A) !A {
        const h = try situGlu(g, try self.up.call(g, x), try self.gate.call(g, x), self.beta, self.linear_beta);
        return self.down.call(g, h);
    }
};

/// The routed expert bank `[E, out, in]` per projection, dense or MXFP4.
pub const Experts = struct {
    gate: A,
    gate_scales: A = .{ .ctx = null },
    gate_biases: A = .{ .ctx = null },
    up: A,
    up_scales: A = .{ .ctx = null },
    up_biases: A = .{ .ctx = null },
    down: A,
    down_scales: A = .{ .ctx = null },
    down_biases: A = .{ .ctx = null },
    quantized: bool = false,
    mode: weights.Mode = .mxfp4,
    bits: u32 = 4,
    group: u32 = 32,
    beta: f32 = 4,
    linear_beta: f32 = 25,

    /// `x` [B,L,latent], `inds` [B,L,topk] -> [B,L,topk,latent].
    pub fn call(self: *const Experts, g: *ops.Graph, x: A, inds: A) !A {
        const xs = ops.shape(x);
        const is = ops.shape(inds);
        const n: c_int = xs[0] * xs[1];
        const latent: c_int = xs[2];
        const topk: c_int = is[2];
        const xr = try g.reshape(x, &.{ n, 1, latent });
        const ir = try g.reshape(inds, &.{ n, topk });
        const lhs = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(n)), 1.0, c.MLX_INT32 }), &.{ n, 1 });
        // One gather per projection over all top-k slots (the indices carry the slot axis):
        // out is [N, topk, 1, out].
        const gi = try self.linear(g, xr, self.gate, self.gate_scales, self.gate_biases, lhs, ir);
        const ui = try self.linear(g, xr, self.up, self.up_scales, self.up_biases, lhs, ir);
        const act = try situGlu(g, ui, gi, self.beta, self.linear_beta);
        const inter: c_int = ops.shape(act)[3];
        const flat = try g.reshape(act, &.{ n * topk, 1, inter });
        const fl = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(n * topk)), 1.0, c.MLX_INT32 }), &.{ n * topk, 1 });
        const iflat = try g.reshape(ir, &.{ n * topk, 1 });
        const down = try self.linear(g, flat, self.down, self.down_scales, self.down_biases, fl, iflat);
        return g.reshape(down, &.{ xs[0], xs[1], topk, latent });
    }

    fn linear(self: *const Experts, g: *ops.Graph, x: A, w: A, sc: A, bi: A, lhs: A, idx: A) !A {
        if (!self.quantized) {
            // gather_mm gathers rows of `b` and multiplies as `a @ b[idx]`: the pack stores [E, out, in].
            return g.op(c.mlx_gather_mm, .{ x, try g.swapaxes(w, -1, -2), lhs, idx, false });
        }
        return g.op(c.mlx_gather_qmm, .{
            x,
            w,
            sc,
            bi,
            lhs,
            idx,
            true,
            c.mlx_optional_int{ .value = @intCast(self.group), .has_value = true },
            c.mlx_optional_int{ .value = @intCast(self.bits), .has_value = true },
            weights.modeString(self.mode),
            A{ .ctx = null },
            false,
        });
    }
};

pub const LatentMoe = struct {
    top_k: u32,
    norm_topk: bool,
    n_experts: u32,
    eps: f32,
    gate_w: A,
    scale_param: A,
    bias: A,
    fc1: weights.Linear,
    latent_norm: A,
    fc2: weights.Linear,
    experts: Experts,
    shared: DenseMlp,

    pub fn route(self: *const LatentMoe, g: *ops.Graph, x: A) !struct { inds: A, w: A } {
        const logits = try g.matmul(try g.astype(x, c.MLX_FLOAT32), try g.transposeAxes(self.gate_w, &.{ 1, 0 }));
        const e: c_int = @intCast(self.n_experts);
        const ls = ops.shape(logits);
        const b: c_int = ls[0];
        const l: c_int = ls[1];
        var parts: [2]A = undefined;
        try g.splitSections(logits, &.{e}, -1, &parts);
        const scores = try g.add(try g.sigmoid(parts[0]), try g.sigmoid(parts[1]));
        const biased = try g.add(scores, self.bias);
        const neg = try g.op(c.mlx_negative, .{biased});
        const kth: c_int = @intCast(self.top_k - 1);
        const part = try g.argpartitionAxis(neg, kth, -1);
        const topk: c_int = @intCast(self.top_k);
        const inds = try g.slice(part, &.{ 0, 0, 0 }, &.{ b, l, topk }, &.{ 1, 1, 1 });
        var w = try g.takeAlongAxis(scores, inds, -1);
        if (self.norm_topk) w = try g.div(w, try g.sumAxis(w, -1, true));
        w = try g.mul(w, try g.takeAxis(self.scale_param, inds, 0));
        return .{ .inds = inds, .w = w };
    }

    /// The plain-op implementation (also the compiled closure's body).
    fn core(self: *const LatentMoe, g: *ops.Graph, x: A) !A {
        const r = try self.route(g, x);
        const latent = try self.fc1.call(g, x);
        const y = try self.experts.call(g, latent, r.inds);
        const scaled = try g.mul(try g.astype(y, c.MLX_FLOAT32), try g.expandDims(r.w, 3));
        var routed = try g.sumAxis(scaled, -2, false);
        routed = try g.astype(routed, c.mlx_array_dtype(y));
        routed = try self.fc2.call(g, try g.fastRmsNorm(routed, self.latent_norm, self.eps));
        const shared = try self.shared.call(g, x);
        return g.add(routed, try g.astype(shared, c.mlx_array_dtype(x)));
    }

    pub fn forward(self: *const LatentMoe, g: *ops.Graph, x: A) !A {
        // Compiled per input shape (MLX caches each trace): decode steps, batched ticks and
        // prefill chunks alike. Measured: prefill +6% at 9k, batched decode wall -4% at 6 slots.
        if (Fns.ensure(self, g.s)) return self.compiled(g, x) catch {
            Fns.noteFailure();
            return self.core(g, x);
        };
        return self.core(g, x);
    }

    fn compiled(self: *const LatentMoe, g: *ops.Graph, x: A) !A {
        var ins: std.ArrayList(A) = .empty;
        defer ins.deinit(gpa);
        try ins.append(gpa, x);
        try pushLinear(&ins, self.fc1);
        try pushExperts(&ins, self.experts);
        try pushLinear(&ins, self.fc2);
        try pushLinear(&ins, self.shared.gate);
        try pushLinear(&ins, self.shared.up);
        try pushLinear(&ins, self.shared.down);
        for ([_]A{ self.gate_w, self.scale_param, self.bias, self.latent_norm }) |a| try ins.append(gpa, a);
        const vec = c.mlx_vector_array_new_data(ins.items.ptr, ins.items.len);
        defer _ = c.mlx_vector_array_free(vec);
        var res = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(res);
        if (c.mlx_closure_apply(&res, Fns.cls.?, vec) != 0) return error.MlxOpFailed;
        var o = c.mlx_array_new();
        if (c.mlx_vector_array_get(&o, res, 0) != 0) return error.MlxOpFailed;
        return g.track(o);
    }

    /// Rebuilds this MoE's weight handles from a closure input list (the order `compiled` pushes).
    fn fromArgs(self: *const LatentMoe, args: []const A) LatentMoe {
        var cur: usize = 0;
        var m = self.*;
        m.fc1 = takeLinear(&self.fc1, args, &cur);
        m.experts = takeExperts(&self.experts, args, &cur);
        m.fc2 = takeLinear(&self.fc2, args, &cur);
        m.shared.gate = takeLinear(&self.shared.gate, args, &cur);
        m.shared.up = takeLinear(&self.shared.up, args, &cur);
        m.shared.down = takeLinear(&self.shared.down, args, &cur);
        m.gate_w = args[cur];
        m.scale_param = args[cur + 1];
        m.bias = args[cur + 2];
        m.latent_norm = args[cur + 3];
        return m;
    }
};

fn pushLinear(list: *std.ArrayList(A), l: weights.Linear) !void {
    try list.append(gpa, l.w);
    if (l.mode != .dense) try list.append(gpa, l.scales);
    if (l.mode == .affine) try list.append(gpa, l.biases);
}

fn takeLinear(t: *const weights.Linear, args: []const A, cur: *usize) weights.Linear {
    var l = t.*;
    l.w = args[cur.*];
    l.scales = .{ .ctx = null };
    l.biases = .{ .ctx = null };
    cur.* += 1;
    if (l.mode != .dense) {
        l.scales = args[cur.*];
        cur.* += 1;
    }
    if (l.mode == .affine) {
        l.biases = args[cur.*];
        cur.* += 1;
    }
    return l;
}

fn pushExperts(list: *std.ArrayList(A), e: Experts) !void {
    for ([_][3]A{
        .{ e.gate, e.gate_scales, e.gate_biases },
        .{ e.up, e.up_scales, e.up_biases },
        .{ e.down, e.down_scales, e.down_biases },
    }) |triple| {
        try list.append(gpa, triple[0]);
        if (e.quantized) {
            try list.append(gpa, triple[1]);
            if (e.mode == .affine) try list.append(gpa, triple[2]);
        }
    }
}

fn takeExperts(t: *const Experts, args: []const A, cur: *usize) Experts {
    var e = t.*;
    inline for (.{ "gate", "up", "down" }) |nm| {
        @field(e, nm) = args[cur.*];
        cur.* += 1;
        @field(e, nm ++ "_scales") = .{ .ctx = null };
        @field(e, nm ++ "_biases") = .{ .ctx = null };
        if (e.quantized) {
            @field(e, nm ++ "_scales") = args[cur.*];
            cur.* += 1;
            if (e.mode == .affine) {
                @field(e, nm ++ "_biases") = args[cur.*];
                cur.* += 1;
            }
        }
    }
    return e;
}

/// The compiled MoE closures, one per weight layout, shared by every layer of that layout.
const Fns = struct {
    /// One layout per process (every layer of a model shares it): a second layout falls back to plain ops.
    var sig: u64 = 0;
    var has: bool = false;
    var stream: c.mlx_stream = .{ .ctx = null };
    /// The template the traced closure reads its scalars from; kept while the closure lives.
    var tracing: ?*const LatentMoe = null;
    var cls: ?c.mlx_closure = null;
    /// A failed apply latches the plain-op path (logged once) instead of retrying every layer.
    var failed: bool = false;
    /// Compiled-closure fallbacks since load, for the meters line.
    pub var fallbacks: u64 = 0;

    fn noteFailure() void {
        fallbacks += 1;
        if (!failed) {
            failed = true;
            std.log.err("ernie55: compiled MoE failed; using plain ops", .{});
        }
    }

    fn sigOf(self: *const LatentMoe) u64 {
        var h: u64 = 1469598103934665603;
        const mix = struct {
            fn f(x: u64, v: u64) u64 {
                return (x ^ v) *% 1099511628211;
            }
        }.f;
        inline for (.{ self.fc1, self.fc2, self.shared.gate, self.shared.up, self.shared.down }) |l| {
            h = mix(h, @intFromEnum(l.mode));
            h = mix(h, l.bits);
            h = mix(h, l.group);
        }
        h = mix(h, @intFromEnum(self.experts.mode));
        h = mix(h, self.experts.bits);
        h = mix(h, self.experts.group);
        h = mix(h, self.top_k);
        h = mix(h, self.n_experts);
        h = mix(h, @intFromBool(self.norm_topk));
        h = mix(h, @as(u32, @bitCast(self.eps)));
        h = mix(h, @as(u32, @bitCast(self.experts.beta)));
        h = mix(h, @as(u32, @bitCast(self.experts.linear_beta)));
        return h;
    }

    fn ensure(self: *const LatentMoe, s: c.mlx_stream) bool {
        if (failed) return false;
        const want = sigOf(self);
        if (has) return if (want == sig) true else false;
        stream = s;
        tracing = self;
        const raw = c.mlx_closure_new_func(&closure);
        var compiled = c.mlx_closure_new();
        const rc = c.mlx_compile(&compiled, raw, false);
        _ = c.mlx_closure_free(raw);
        if (rc != 0) {
            _ = c.mlx_closure_free(compiled);
            tracing = null;
            return false;
        }
        sig = want;
        has = true;
        cls = compiled;
        return true;
    }

    /// Releases every compiled MoE (model unload).
    pub fn deinit() void {
        if (cls) |cl| _ = c.mlx_closure_free(cl);
        cls = null;
        has = false;
        sig = 0;
        tracing = null;
        failed = false;
        fallbacks = 0;
    }
};

/// Compiled-closure fallbacks since load (for the meters line).
pub fn closureFallbacks() u64 {
    return Fns.fallbacks;
}

/// Releases the compiled MoE functions.
pub fn deinitCompiled() void {
    Fns.deinit();
}

fn closure(res: [*c]c.mlx_vector_array, inputs: c.mlx_vector_array) callconv(.c) c_int {
    const self = Fns.tracing orelse return 1;
    const count = c.mlx_vector_array_size(inputs);
    if (count < 1 or count > 64) return 1;
    var args: [64]A = undefined;
    for (0..count) |i| {
        args[i] = c.mlx_array_new();
        if (c.mlx_vector_array_get(&args[i], inputs, i) != 0) return 1;
    }
    defer {
        for (args[0..count]) |a| _ = c.mlx_array_free(a);
    }
    var g = ops.Graph.init(Fns.stream);
    defer g.deinit();
    const m = self.fromArgs(args[1..count]);
    const y = m.core(&g, args[0]) catch return 1;
    const outs = [_]A{y};
    if (c.mlx_vector_array_set_data(res, &outs, 1) != 0) return 1;
    return 0;
}
