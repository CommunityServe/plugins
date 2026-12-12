//! HCA attention (ERNIE 5.5's compressed layers), ported from the LeanZero reference `HCAAttention`:
//! q/kv low-rank projections, a 128-token compressor pooling entries, sliding-window + pooled SDPA with a
//! sink, the VHA head mix, grouped `wo_a`, and the output gate. The cache path (`state.HcaState`) keeps the
//! local window, the pooled entries and the compressor's unfinished window, so a decode step reads them
//! instead of replaying the prompt.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const rope_mod = @import("rope.zig");
const weights = @import("weights.zig");
const state = @import("state.zig");
const A = c.mlx_array;
const gpa = std.heap.c_allocator;

pub const Compressor = struct {
    compress_ratio: u32,
    head_dim: u32,
    wkv: weights.Linear,
    wgate: weights.Linear,
    ape: A,
    norm: A,
    norm_eps: f32,
    rope: rope_mod.Rope,

    /// Turns projected rows `kv`/`gate` [1, L, d] into pooled entries: every window they complete is appended to
    /// `cache` and the whole pool `[1, 1, P, head_dim]` comes back (null before the first entry). Without a cache
    /// only this call's complete windows are pooled and the unfinished tail is dropped. The projections are the
    /// caller's (`Hca.latent`), so a batched tick projects every slot's rows in one matmul.
    pub fn consume(self: *const Compressor, g: *ops.Graph, kv: A, gate: A, offset: c_int, cache: ?*state.HcaState) !?A {
        const xs = ops.shape(kv);
        const l: c_int = xs[1];
        const d: c_int = xs[2];
        const ratio: c_int = @intCast(self.compress_ratio);

        var ready_kv: A = undefined;
        var ready_gate: A = undefined;
        var pool_base: c_int = 0;
        var nready: c_int = 0;

        if (cache) |st| {
            const part_n: c_int = @intCast(st.part_n);
            const total = part_n + l;
            nready = @divTrunc(total, ratio) * ratio;
            const flat_kv = try g.reshape(kv, &.{ l, d });
            const flat_gate = try g.reshape(gate, &.{ l, d });
            const joined_kv = if (st.part_n == 0) flat_kv else try g.concatenateAxis(&.{ st.part_kv, flat_kv }, 0);
            const joined_gate = if (st.part_n == 0) flat_gate else try g.concatenateAxis(&.{ st.part_gate, flat_gate }, 0);
            if (nready > 0) {
                ready_kv = try g.slice(joined_kv, &.{ 0, 0 }, &.{ nready, d }, &.{ 1, 1 });
                ready_gate = try g.slice(joined_gate, &.{ 0, 0 }, &.{ nready, d }, &.{ 1, 1 });
                pool_base = offset - part_n;
            }
            const rem = total - nready;
            if (rem > 0) {
                if (nready == 0) {
                    // No window completed: the joined rows are the part, no slicing needed.
                    st.setPart(joined_kv, joined_gate, @intCast(rem));
                } else {
                    st.setPart(
                        try g.slice(joined_kv, &.{ nready, 0 }, &.{ total, d }, &.{ 1, 1 }),
                        try g.slice(joined_gate, &.{ nready, 0 }, &.{ total, d }, &.{ 1, 1 }),
                        @intCast(rem),
                    );
                }
            } else {
                st.setPart(state.empty, state.empty, 0);
            }
        } else {
            nready = @divTrunc(l, ratio) * ratio;
            ready_kv = try g.slice(kv, &.{ 0, 0, 0 }, &.{ 1, nready, d }, &.{ 1, 1, 1 });
            ready_gate = try g.slice(gate, &.{ 0, 0, 0 }, &.{ 1, nready, d }, &.{ 1, 1, 1 });
            pool_base = offset;
        }

        if (nready > 0) {
            const nwin: c_int = @divTrunc(nready, ratio);
            const kvw = try g.reshape(ready_kv, &.{ 1, nwin, ratio, d });
            const gw = try g.reshape(ready_gate, &.{ 1, nwin, ratio, d });
            const wf = try g.softmaxAxis(try g.add(try g.astype(gw, c.MLX_FLOAT32), self.ape), -2, false);
            const w = try g.astype(wf, c.mlx_array_dtype(kv));
            var pooled = try g.sumAxis(try g.mul(kvw, w), -2, false); // [1, nwin, d]
            pooled = try g.fastRmsNorm(pooled, self.norm, self.norm_eps);
            // Pooled entry i sits at window base i*ratio; Rope.apply divides the offset by its freq scale.
            const roped = try rope_mod.Rope.apply(g, &self.rope, try g.expandDims(pooled, 1), pool_base, false);
            if (cache) |st| {
                const rows = try g.reshape(roped, &.{ @intCast(nwin), d });
                return st.appendPooled(g, rows, @intCast(nwin), d);
            }
            return roped;
        }
        if (cache) |st| return st.pooledView(g, d);
        return null;
    }
};

pub const Hca = struct {
    compress_ratio: u32,
    n_heads: u32,
    head_dim: u32,
    o_groups: u32,
    o_lora_rank: u32,
    eps: f32,
    window: u32,
    scale: f32,

    wq_a: weights.Linear,
    q_norm: A,
    wq_b: weights.Linear,
    wkv: weights.Linear,
    kv_norm: A,
    wo_a: weights.MultiLinear,
    wo_b: weights.Linear,
    o_gate: weights.Linear,
    attn_sink: A,
    vha_u: A,
    vha_v: A,
    rope: rope_mod.Rope,
    compressor: ?Compressor = null,

    /// The row-shared projections of `x` [1, total, hidden]: the matmuls a batched tick would
    /// otherwise repeat for every slot. Norms, head layout and RoPE stay per slot.
    pub const Latent = struct {
        /// The normalized q low-rank latent (`wq_a` then `q_norm`): `wq_b` and the output gate both read it.
        qr: A,
        /// The query projection (`wq_b`), [1, total, heads*head_dim].
        q: A,
        /// The single-head kv projection (`wkv`), [1, total, head_dim].
        kv: A,
        /// The compressor's key/value and gate projections, when the layer has one.
        ckv: ?A = null,
        cgate: ?A = null,

        /// The rows `start .. start + rows` of every projection: slot-major rows are contiguous.
        pub fn rows(self: *const Latent, g: *ops.Graph, start: c_int, nrows: c_int) !Latent {
            var r: Latent = .{
                .qr = try rowSlice(g, self.qr, start, nrows),
                .q = try rowSlice(g, self.q, start, nrows),
                .kv = try rowSlice(g, self.kv, start, nrows),
            };
            if (self.ckv) |a| r.ckv = try rowSlice(g, a, start, nrows);
            if (self.cgate) |a| r.cgate = try rowSlice(g, a, start, nrows);
            return r;
        }
    };

    pub fn latent(self: *const Hca, g: *ops.Graph, x: A) !Latent {
        var out: Latent = .{
            .qr = try g.fastRmsNorm(try self.wq_a.call(g, x), self.q_norm, self.eps),
            .q = undefined,
            .kv = try self.wkv.call(g, x),
        };
        out.q = try self.wq_b.call(g, out.qr);
        if (self.compressor) |*comp| {
            out.ckv = try comp.wkv.call(g, x);
            out.cgate = try comp.wgate.call(g, x);
        }
        return out;
    }

    const Qk = struct { q: A, kv: A };

    /// The per-slot half of the projection: q/kv norms, head layout, RoPE at `offset`.
    fn projectLatent(self: *const Hca, g: *ops.Graph, lat: Latent, offset: c_int) !Qk {
        const xs = ops.shape(lat.qr);
        const b: c_int = xs[0];
        const l: c_int = xs[1];
        const h: c_int = @intCast(self.n_heads);
        const d: c_int = @intCast(self.head_dim);
        var q = try g.reshape(lat.q, &.{ b, l, h, d });
        q = try g.transposeAxes(q, &.{ 0, 2, 1, 3 });
        q = try g.fastRmsNorm(q, null, self.eps);
        q = try rope_mod.Rope.apply(g, &self.rope, q, offset, false);
        var kv = try g.reshape(try g.fastRmsNorm(lat.kv, self.kv_norm, self.eps), &.{ b, 1, l, d });
        kv = try rope_mod.Rope.apply(g, &self.rope, kv, offset, false);
        return .{ .q = q, .kv = kv };
    }

    /// The per-slot attention core: cache the keys, pool the compressor's entries, SDPA. Returns the
    /// raw head output [1, H, L, D] for `outMix` / `outProj`.
    pub fn forwardAttention(self: *const Hca, g: *ops.Graph, lat: Latent, offset: c_int, mask: ?A, cache: ?*state.HcaState) !A {
        const qk = try self.projectLatent(g, lat, offset);
        const l: c_int = ops.shape(qk.kv)[2];
        const d: c_int = @intCast(self.head_dim);
        var kv = qk.kv;
        if (cache) |st| kv = try st.pushKeys(g, kv, self.window, l, d);

        const pooled = try self.compressor.?.consume(g, lat.ckv.?, lat.cgate.?, offset, cache);
        if (pooled) |pl| kv = try g.concatenateAxis(&.{ kv, pl }, 2);

        const m = mask orelse state.empty;
        const sinks = try g.astype(self.attn_sink, c.mlx_array_dtype(qk.q));
        return g.op(c.mlx_fast_scaled_dot_product_attention, .{
            qk.q, kv, kv, self.scale, "array", m, sinks, false,
        });
    }

    /// VHA head mix: the row-shared first half of the output path.
    pub fn outMix(self: *const Hca, g: *ops.Graph, o: A) !A {
        if (Fns.ensure(self, g.s)) return self.outMixCompiled(g, o) catch {
            Fns.noteFailure();
            return vhaMix(g, o, self.vha_u, self.vha_v);
        };
        return vhaMix(g, o, self.vha_u, self.vha_v);
    }

    fn outMixCompiled(self: *const Hca, g: *ops.Graph, o: A) !A {
        const ins = [_]A{ o, self.vha_u, self.vha_v };
        const vec = c.mlx_vector_array_new_data(&ins, ins.len);
        defer _ = c.mlx_vector_array_free(vec);
        var res = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(res);
        if (c.mlx_closure_apply(&res, Fns.mix_c.?, vec) != 0) return error.MlxOpFailed;
        var out = c.mlx_array_new();
        if (c.mlx_vector_array_get(&out, res, 0) != 0) return error.MlxOpFailed;
        return g.track(out);
    }

    /// The inverse RoPE at the slot's offset: the one per-slot step of the output path.
    pub fn outRope(self: *const Hca, g: *ops.Graph, mixed: A, offset: c_int) !A {
        return rope_mod.Rope.apply(g, &self.rope, mixed, offset, true);
    }

    /// The row-shared rest of the output path: grouped `wo_a`, the gate off the normalized q
    /// latent, `wo_b`. `roped` is [1, H, L, D] and `qr` the normalized q latent over the same L
    /// rows, so a batched tick passes every lane's rows at once.
    pub fn outProj(self: *const Hca, g: *ops.Graph, roped: A, qr: A) !A {
        if (Fns.ensure(self, g.s)) return self.outProjCompiled(g, roped, qr) catch {
            Fns.noteFailure();
            return self.outProjOps(g, roped, qr);
        };
        return self.outProjOps(g, roped, qr);
    }

    fn outProjCompiled(self: *const Hca, g: *ops.Graph, roped: A, qr: A) !A {
        var ins: std.ArrayList(A) = .empty;
        defer ins.deinit(gpa);
        try ins.append(gpa, roped);
        try ins.append(gpa, qr);
        try ins.append(gpa, self.wo_a.w);
        try weights.pushInputs(&ins, self.o_gate);
        try weights.pushInputs(&ins, self.wo_b);
        const vec = c.mlx_vector_array_new_data(ins.items.ptr, ins.items.len);
        defer _ = c.mlx_vector_array_free(vec);
        var res = c.mlx_vector_array_new();
        defer _ = c.mlx_vector_array_free(res);
        if (c.mlx_closure_apply(&res, Fns.proj_c.?, vec) != 0) return error.MlxOpFailed;
        var out = c.mlx_array_new();
        if (c.mlx_vector_array_get(&out, res, 0) != 0) return error.MlxOpFailed;
        return g.track(out);
    }

    fn outProjOps(self: *const Hca, g: *ops.Graph, roped: A, qr: A) !A {
        const os = ops.shape(roped);
        const b: c_int = os[0];
        const l: c_int = os[2];
        const d: c_int = @intCast(self.head_dim);
        const gh: c_int = @intCast(self.n_heads / self.o_groups);
        const groups: c_int = @intCast(self.o_groups);
        const grouped = try g.reshape(roped, &.{ b, groups, gh, l, d });
        const prepared = try g.flatten(try g.transposeAxes(grouped, &.{ 0, 1, 3, 2, 4 }), 3, 4);
        var z = try self.wo_a.call(g, prepared);
        z = try g.flatten(try g.transposeAxes(z, &.{ 0, 2, 1, 3 }), 2, 3);
        z = try g.mul(z, try g.sigmoid(try self.o_gate.call(g, qr)));
        return self.wo_b.call(g, z);
    }

    /// The whole output path over an attention output `[1, H, L, D]` (the serial path).
    pub fn output(self: *const Hca, g: *ops.Graph, qr: A, o: A, offset: c_int) !A {
        const mixed = try self.outMix(g, o);
        const roped = try self.outRope(g, mixed, offset);
        return self.outProj(g, roped, qr);
    }

    /// `x` [1, L, hidden] -> attention output [1, L, hidden]. `mask` must cover `local keys + pooled`;
    /// null means every key is visible (a decode step with a full window).
    pub fn forward(self: *const Hca, g: *ops.Graph, x: A, offset: c_int, mask: ?A, cache: ?*state.HcaState) !A {
        const lat = try self.latent(g, x);
        const out = try self.forwardAttention(g, lat, offset, mask, cache);
        return self.output(g, lat.qr, out, offset);
    }

    /// A draft context's keys: committed rows of `x`, roped at their absolute positions.
    pub fn contextKeys(self: *const Hca, g: *ops.Graph, x: A, start: c_int) !A {
        const xs = ops.shape(x);
        const d: c_int = @intCast(self.head_dim);
        const kv = try g.reshape(try g.fastRmsNorm(try self.wkv.call(g, x), self.kv_norm, self.eps), &.{ xs[0], 1, xs[1], d });
        return rope_mod.Rope.apply(g, &self.rope, kv, start, false);
    }

    /// Draft-stage attention: the context keys plus this block's own rows, no mask, no compressor.
    pub fn block(self: *const Hca, g: *ops.Graph, x: A, context: ?A, offset: c_int) !A {
        const lat = try self.latent(g, x);
        const qr = lat.qr;
        const qk = try self.projectLatent(g, lat, offset);
        const keys = if (context) |ctx| try g.concatenateAxis(&.{ ctx, qk.kv }, 2) else qk.kv;
        const sinks = try g.astype(self.attn_sink, c.mlx_array_dtype(qk.q));
        const out = try g.op(c.mlx_fast_scaled_dot_product_attention, .{
            qk.q, keys, keys, self.scale, "array", state.empty, sinks, false,
        });
        return self.output(g, qr, out, offset);
    }

    /// The sliding-window causal block for the local keys (absolute positions
    /// `offset + L - local_len .. offset + L - 1`), then the pooled entries each query has passed.
    pub fn buildMask(self: *const Hca, g: *ops.Graph, l: c_int, local_len: c_int, p: c_int, offset: c_int) !A {
        const qpos = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(l)), 1.0, c.MLX_INT32 }), &.{l});
        const qabs = try g.add(try g.expandDims(qpos, 1), try g.scalarInt(offset)); // [l, 1]
        const kpos = try g.op(c.mlx_arange, .{
            @as(f64, @floatFromInt(offset + l - local_len)), @as(f64, @floatFromInt(offset + l)), 1.0, c.MLX_INT32,
        });
        const krow = try g.reshape(kpos, &.{ 1, local_len });
        const causal = try g.lessEqual(krow, qabs);
        const in_window = try g.greater(krow, try g.sub(qabs, try g.scalarInt(@intCast(self.window))));
        const local = try g.logicalAnd(causal, in_window);
        if (p == 0) return g.reshape(local, &.{ 1, 1, l, local_len });
        const prow = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(p)), 1.0, c.MLX_INT32 }), &.{ 1, p });
        const passed = try g.floorDivide(try g.add(qabs, try g.scalarInt(1)), try g.scalarInt(@intCast(self.compress_ratio)));
        const pooled = try g.less(prow, passed);
        return g.reshape(try g.concatenateAxis(&.{ local, pooled }, 1), &.{ 1, 1, l, local_len + p });
    }
};

/// Rows `start .. start + rows` of a [1, total, width] projection.
pub fn rowSlice(g: *ops.Graph, a: A, start: c_int, rows: c_int) !A {
    const s = ops.shape(a);
    return g.slice(a, &.{ 0, start, 0 }, &.{ s[0], start + rows, s[2] }, &.{ 1, 1, 1 });
}

/// The compiled output-path closures (one per weight layout, shared by every layer): the VHA
/// mix and the grouped output projection trace once and apply per shape. The inverse RoPE
/// between them stays outside (its offset scalar would bake into a trace).
const Fns = struct {
    var mix_c: ?c.mlx_closure = null;
    var proj_c: ?c.mlx_closure = null;
    var sig: u64 = 0;
    var has: bool = false;
    var stream: c.mlx_stream = .{ .ctx = null };
    /// The template the traced closures read their dims from; kept while they live.
    var tracing: ?*const Hca = null;
    /// A failed apply latches the plain-op path (logged once) instead of retrying every layer.
    var failed: bool = false;
    /// Compiled-closure fallbacks since load, for the meters line.
    pub var fallbacks: u64 = 0;

    fn noteFailure() void {
        fallbacks += 1;
        if (!failed) {
            failed = true;
            std.log.err("ernie55: compiled attention output failed; using plain ops", .{});
        }
    }

    fn sigOf(self: *const Hca, s: c.mlx_stream) u64 {
        var h: u64 = 1469598103934665603;
        const mix = struct {
            fn f(x: u64, v: u64) u64 {
                return (x ^ v) *% 1099511628211;
            }
        }.f;
        h = mix(h, @intFromEnum(self.wo_a.mode));
        for ([_]weights.Linear{ self.o_gate, self.wo_b }) |l| {
            h = mix(h, @intFromEnum(l.mode));
            h = mix(h, l.bits);
            h = mix(h, l.group);
        }
        h = mix(h, self.n_heads);
        h = mix(h, self.o_groups);
        h = mix(h, self.head_dim);
        h = mix(h, @intFromPtr(s.ctx));
        return h;
    }

    fn ensure(self: *const Hca, s: c.mlx_stream) bool {
        if (failed) return false;
        if (self.wo_a.mode != .dense) return false;
        const want = sigOf(self, s);
        if (has) return want == sig;
        stream = s;
        tracing = self;
        const raw_mix = c.mlx_closure_new_func(&mixClosure);
        var compiled_mix = c.mlx_closure_new();
        const rc_mix = c.mlx_compile(&compiled_mix, raw_mix, false);
        _ = c.mlx_closure_free(raw_mix);
        if (rc_mix != 0) {
            _ = c.mlx_closure_free(compiled_mix);
            tracing = null;
            return false;
        }
        const raw_proj = c.mlx_closure_new_func(&projClosure);
        var compiled_proj = c.mlx_closure_new();
        const rc_proj = c.mlx_compile(&compiled_proj, raw_proj, false);
        _ = c.mlx_closure_free(raw_proj);
        if (rc_proj != 0) {
            _ = c.mlx_closure_free(compiled_mix);
            _ = c.mlx_closure_free(compiled_proj);
            tracing = null;
            return false;
        }
        sig = want;
        has = true;
        mix_c = compiled_mix;
        proj_c = compiled_proj;
        return true;
    }

    /// Releases the compiled output closures (model unload).
    pub fn deinit() void {
        if (mix_c) |cl| _ = c.mlx_closure_free(cl);
        if (proj_c) |cl| _ = c.mlx_closure_free(cl);
        mix_c = null;
        proj_c = null;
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

/// Releases the compiled attention-output functions.
pub fn deinitCompiled() void {
    Fns.deinit();
}

fn mixClosure(res: [*c]c.mlx_vector_array, inputs: c.mlx_vector_array) callconv(.c) c_int {
    var in: [3]A = undefined;
    for (&in, 0..) |*a, i| {
        a.* = c.mlx_array_new();
        if (c.mlx_vector_array_get(a, inputs, @intCast(i)) != 0) return 1;
    }
    defer for (in) |a| {
        _ = c.mlx_array_free(a);
    };
    var g = ops.Graph.init(Fns.stream);
    defer g.deinit();
    const out = vhaMix(&g, in[0], in[1], in[2]) catch return 1;
    const outs = [_]A{out};
    return if (c.mlx_vector_array_set_data(res, &outs, 1) != 0) @as(c_int, 1) else 0;
}

fn projClosure(res: [*c]c.mlx_vector_array, inputs: c.mlx_vector_array) callconv(.c) c_int {
    const self = Fns.tracing orelse return 1;
    const count = c.mlx_vector_array_size(inputs);
    if (count < 3 or count > 16) return 1;
    var args: [16]A = undefined;
    for (args[0..count], 0..) |*a, i| {
        a.* = c.mlx_array_new();
        if (c.mlx_vector_array_get(a, inputs, @intCast(i)) != 0) return 1;
    }
    defer for (args[0..count]) |a| {
        _ = c.mlx_array_free(a);
    };
    var g = ops.Graph.init(Fns.stream);
    defer g.deinit();
    var cur: usize = 2;
    var wo_a = self.wo_a;
    wo_a.w = args[cur];
    cur += 1;
    const o_gate = weights.takeInput(&self.o_gate, args[0..count], &cur);
    const wo_b = weights.takeInput(&self.wo_b, args[0..count], &cur);
    var hca = self.*;
    hca.wo_a = wo_a;
    hca.o_gate = o_gate;
    hca.wo_b = wo_b;
    const out = hca.outProjOps(&g, args[0], args[1]) catch return 1;
    const outs = [_]A{out};
    return if (c.mlx_vector_array_set_data(res, &outs, 1) != 0) @as(c_int, 1) else 0;
}

/// `o + V (U^T o)` in fp32, the VHA head mix.
pub fn vhaMix(g: *ops.Graph, o: A, u: A, v: A) !A {
    const of = try g.astype(o, c.MLX_FLOAT32);
    const uf = try g.astype(u, c.MLX_FLOAT32);
    const vf = try g.astype(v, c.MLX_FLOAT32);
    const z = try g.einsum("hr,bhld->brld", &.{ uf, of });
    const t = try g.einsum("hr,brld->bhld", &.{ vf, z });
    return g.astype(try g.add(of, t), c.mlx_array_dtype(o));
}
