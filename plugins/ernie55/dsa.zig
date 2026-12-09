//! DSA attention (the MLA + lightning-indexer layers, every 7th), ported from the LeanZero reference
//! `DSAAttention`: q/kv low-rank MLA, interleaved RoPE on the trailing rope dims, sink SDPA over the latent,
//! VHA, and the output gate. The cache (`state.DsaState`) keeps the latent, rope and indexer keys. Past
//! window + top-k each query reads only its indexer top-k older keys plus its window: a decode step runs
//! the absorbed form over gathered rows, a prompt chunk the gathered block form.

const std = @import("std");
const c = @import("mlx_c");
const ops = @import("ops.zig");
const rope_mod = @import("rope.zig");
const weights = @import("weights.zig");
const attn = @import("attn.zig");
const state = @import("state.zig");
const A = c.mlx_array;

/// Prompt chunks switch to indexer-gathered attention only past this context: below it the dense
/// block is faster (the gathered width, top-k + window, is not yet much smaller than S). Measured on
/// M3 Ultra: dense wins at 36k (215 vs 164 tok/s with the old 16k threshold) and at 72k (151 vs 109),
/// so the threshold sits where the quadratic dense block starts to dominate everything else. A var so
/// the parity harness can exercise the sparse path on a tiny prompt.
pub var sparse_prefill_min_ctx: c_int = 131072;

/// The lightning indexer: one k per position (LayerNorm + partial RoPE), q from the q latent, score
/// `sum_h w_h relu(q_h . k)`. Keys are kept for the whole sequence; the top-k of the scores picks what
/// each query reads.
pub const Indexer = struct {
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    weights_scale: f32,
    wq_b: weights.Linear,
    wk: weights.Linear,
    weights_proj: weights.Linear,
    k_norm_w: A,
    k_norm_b: A,
    rope: rope_mod.Rope,

    /// [1, L, head_dim] roped index keys from the projected rows `k_proj`.
    pub fn keys(self: *const Indexer, g: *ops.Graph, k_proj: A, offset: c_int) !A {
        const xs = ops.shape(k_proj);
        const hd: c_int = @intCast(self.head_dim);
        var k = try g.fastLayerNorm(k_proj, self.k_norm_w, self.k_norm_b, self.eps);
        k = try g.reshape(k, &.{ 1, 1, xs[1], hd });
        return rope_mod.Rope.apply(g, &self.rope, k, offset, false);
    }

    /// [1, 1, L, S] f32 index scores over `index_keys` [1, 1, S, head_dim], from the projected rows
    /// `q_proj` (the indexer's q) and `w_proj` (its per-position head weights).
    pub fn scores(self: *const Indexer, g: *ops.Graph, q_proj: A, w_proj: A, index_keys: A, offset: c_int) !A {
        const xs = ops.shape(q_proj);
        const b: c_int = xs[0];
        const l: c_int = xs[1];
        const h: c_int = @intCast(self.n_heads);
        const hd: c_int = @intCast(self.head_dim);
        var q = try g.reshape(q_proj, &.{ b, l, h, hd });
        q = try g.transposeAxes(q, &.{ 0, 2, 1, 3 });
        q = try rope_mod.Rope.apply(g, &self.rope, q, offset, false);
        q = try g.astype(q, c.mlx_array_dtype(index_keys));
        const k = try g.swapaxes(index_keys, -1, -2); // [1, 1, hd, S]
        var w = try g.astype(w_proj, c.MLX_FLOAT32);
        w = try g.mul(w, try g.scalar(self.weights_scale));
        w = try g.transposeAxes(w, &.{ 0, 2, 1 }); // [1, h, L]
        w = try g.expandDims(w, 3); // [1, h, L, 1]
        // Head groups so each product is no larger than the keys it reads (the reference's split).
        const group: c_int = @max(1, @min(h, @divTrunc(hd, l)));
        var total: A = undefined;
        var hh: c_int = 0;
        while (hh < h) : (hh += group) {
            const gq = try g.slice(q, &.{ 0, hh, 0, 0 }, &.{ b, hh + group, l, hd }, &.{ 1, 1, 1, 1 });
            const gw = try g.slice(w, &.{ 0, hh, 0, 0 }, &.{ b, hh + group, l, 1 }, &.{ 1, 1, 1, 1 });
            const prod = try g.matmul(gq, k);
            const relu = try g.maximum(try g.astype(prod, c.MLX_FLOAT32), try g.scalar(0));
            const term = try g.sumAxis(try g.mul(relu, gw), 1, true);
            total = if (hh == 0) term else try g.add(total, term);
        }
        return total;
    }
};

pub const Dsa = struct {
    n_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    eps: f32,
    scale: f32,
    window: u32,
    index_topk: u32,

    q_a_proj: weights.Linear,
    q_a_layernorm: A,
    q_b_proj: weights.Linear,
    kv_a_proj_with_mqa: weights.Linear,
    kv_a_layernorm: A,
    embed_q: weights.MultiLinear,
    unembed_out: weights.MultiLinear,
    o_proj: weights.Linear,
    o_gate: weights.Linear,
    attn_sink: A,
    vha_u: A,
    vha_v: A,
    rope: rope_mod.Rope,
    indexer: Indexer,

    const Sel = struct { rows: A, ok: A };


    /// The row-shared projections of `x` [1, total, hidden]: the matmuls a batched tick would
    /// otherwise repeat for every slot. RoPE, the cache and the indexer selection stay per slot.
    pub const Latent = struct {
        /// The normalized q low-rank latent (`q_a_proj` then its LayerNorm).
        qr: A,
        /// The output gate off `qr`.
        gate: A,
        /// The query projection (`q_b_proj`), [1, total, heads*(nope+rope)].
        q: A,
        /// The kv projection with the rope tail (`kv_a_proj_with_mqa`), [1, total, kv_lora+rope].
        kvd: A,
        /// The indexer's key / query / weight projections.
        idx_k: A,
        idx_q: A,
        idx_w: A,

        /// The rows `start .. start + rows` of every projection: slot-major rows are contiguous.
        pub fn rows(self: *const Latent, g: *ops.Graph, start: c_int, nrows: c_int) !Latent {
            return .{
                .qr = try attn.rowSlice(g, self.qr, start, nrows),
                .gate = try attn.rowSlice(g, self.gate, start, nrows),
                .q = try attn.rowSlice(g, self.q, start, nrows),
                .kvd = try attn.rowSlice(g, self.kvd, start, nrows),
                .idx_k = try attn.rowSlice(g, self.idx_k, start, nrows),
                .idx_q = try attn.rowSlice(g, self.idx_q, start, nrows),
                .idx_w = try attn.rowSlice(g, self.idx_w, start, nrows),
            };
        }
    };

    pub fn latent(self: *const Dsa, g: *ops.Graph, x: A) !Latent {
        const qr = try g.fastRmsNorm(try self.q_a_proj.call(g, x), self.q_a_layernorm, self.eps);
        return .{
            .qr = qr,
            .gate = try self.o_gate.call(g, qr),
            .q = try self.q_b_proj.call(g, qr),
            .kvd = try self.kv_a_proj_with_mqa.call(g, x),
            .idx_k = try self.indexer.wk.call(g, x),
            .idx_q = try self.indexer.wq_b.call(g, qr),
            .idx_w = try self.indexer.weights_proj.call(g, x),
        };
    }

    /// The per-slot attention core: RoPE, cache append, indexer selection, SDPA. Returns the raw
    /// head output [1, H, L, v_head_dim] for `output`.
    pub fn forwardAttention(self: *const Dsa, g: *ops.Graph, lat: Latent, offset: c_int, mask: ?A, cache: ?*state.DsaState) !A {
        const xs = ops.shape(lat.qr);
        const b: c_int = xs[0];
        const l: c_int = xs[1];
        const h: c_int = @intCast(self.n_heads);
        const qhd: c_int = @intCast(self.qk_nope_head_dim + self.qk_rope_head_dim);
        const klen: c_int = @intCast(self.kv_lora_rank);
        const rlen: c_int = @intCast(self.qk_rope_head_dim);
        const ilen: c_int = @intCast(self.indexer.head_dim);

        const qfull = try g.reshape(lat.q, &.{ b, l, h, qhd });
        const q = try g.transposeAxes(qfull, &.{ 0, 2, 1, 3 });
        const kv_splits = [_]c_int{klen};
        var kv_parts: [2]A = undefined;
        try g.splitSections(lat.kvd, &kv_splits, -1, &kv_parts);
        const latent_new = try g.fastRmsNorm(kv_parts[0], self.kv_a_layernorm, self.eps); // [1, L, kv]
        const k_pe = try g.transposeAxes(try g.reshape(kv_parts[1], &.{ b, l, 1, rlen }), &.{ 0, 2, 1, 3 });

        const q_splits = [_]c_int{@intCast(self.qk_nope_head_dim)};
        var q_parts: [2]A = undefined;
        try g.splitSections(q, &q_splits, -1, &q_parts);
        const q_pe = try rope_mod.Rope.apply(g, &self.rope, q_parts[1], offset, false);
        var kpe = try rope_mod.Rope.apply(g, &self.rope, k_pe, offset, false);
        var kv_latent = try g.expandDims(latent_new, 1); // [1, 1, L, kv]
        var index_keys: ?A = null;
        var kup_view: A = state.empty;
        var vup_view: A = state.empty;
        var s: c_int = l;

        if (cache) |st| {
            const idx_new = try self.indexer.keys(g, lat.idx_k, offset); // [1, 1, L, id]
            // The dense prompt path re-projects every cached latent through embed_q/unembed_out
            // on each chunk (O(S) per chunk); maintain those projections in the state instead,
            // appended once per row. Only while the dense path is the one ahead, bounded so the
            // cache cannot outgrow the sparse threshold's own context range.
            const s_pre: c_int = @as(c_int, @intCast(st.n)) + l;
            const select_pre = s_pre - @as(c_int, @intCast(self.window)) > @as(c_int, @intCast(self.index_topk));
            const dense_ahead = l > 1 and !(select_pre and s_pre > sparse_prefill_min_ctx) and s_pre <= 262144;
            var k_rows: A = state.empty;
            var v_rows: A = state.empty;
            if (dense_ahead) {
                const lat3 = try g.expandDims(latent_new, 1); // [1, 1, L, kv]
                const k_new = try self.embed_q.callNoTranspose(g, lat3); // [1, heads, L, nope]
                const v_new = try self.unembed_out.call(g, lat3); // [1, heads, L, v]
                const ks = ops.shape(k_new);
                const vs = ops.shape(v_new);
                k_rows = try g.reshape(try g.transposeAxes(k_new, &.{ 0, 2, 1, 3 }), &.{ l, ks[1] * ks[3] });
                v_rows = try g.reshape(try g.transposeAxes(v_new, &.{ 0, 2, 1, 3 }), &.{ l, vs[1] * vs[3] });
            }
            const views = try st.append(g,
                try g.reshape(latent_new, &.{ l, klen }),
                try g.reshape(kpe, &.{ l, rlen }),
                try g.reshape(idx_new, &.{ l, ilen }),
                k_rows, v_rows,
                l, klen, rlen, ilen);
            kv_latent = views.latent;
            kpe = views.kpe;
            index_keys = views.index;
            kup_view = views.k_up;
            vup_view = views.v_up;
            s = views.n;
        }

        const select = index_keys != null and s - @as(c_int, @intCast(self.window)) > @as(c_int, @intCast(self.index_topk));
        const q_pe_scaled = try g.astype(try g.mul(q_pe, try g.scalar(self.scale)), c.mlx_array_dtype(q_pe));
        const sinks = try g.astype(self.attn_sink, c.mlx_array_dtype(q));

        var out: A = undefined;
        if (l == 1) {
            var latent_v = kv_latent;
            var kpe_v = kpe;
            var sel_ok: ?A = null;
            if (select) {
                const sel = try self.attendedRows(g, lat, index_keys.?, mask, offset, s, l);
                const rflat = try g.reshape(sel.rows, &.{@intCast(ops.shape(sel.rows)[1])});
                latent_v = try gatherRows(g, kv_latent, rflat);
                kpe_v = try gatherRows(g, kpe, rflat);
                sel_ok = sel.ok;
            }
            var pe_scores = try g.matmul(q_pe_scaled, try g.swapaxes(kpe_v, -1, -2));
            if (sel_ok) |ok| {
                pe_scores = try g.add(pe_scores, try g.additiveMask(try g.reshape(ok, &.{ 1, 1, 1, @intCast(ops.shape(ok)[1]) }), c.mlx_array_dtype(pe_scores)));
            } else if (mask) |m| {
                pe_scores = try g.add(pe_scores, try g.additiveMask(m, c.mlx_array_dtype(pe_scores)));
            }
            const q_abs = try self.embed_q.call(g, q_parts[0]);
            out = try g.op(c.mlx_fast_scaled_dot_product_attention, .{
                q_abs, latent_v, latent_v, self.scale, "array", pe_scores, sinks, false,
            });
            out = try self.unembed_out.call(g, out);
        } else if (select and s > sparse_prefill_min_ctx) {
            out = try self.sparseBlock(g, lat, q_parts[0], q_pe, kv_latent, kpe, index_keys.?, mask, offset, s, l);
        } else {
            var pe_scores = try g.matmul(q_pe_scaled, try g.swapaxes(kpe, -1, -2));
            if (mask) |m| pe_scores = try g.add(pe_scores, try g.additiveMask(m, c.mlx_array_dtype(pe_scores)));
            const k = if (kup_view.ctx != null) blk: {
                const hs = ops.shape(kup_view); // [1, 1, S, heads*nope]
                break :blk try g.transposeAxes(try g.reshape(kup_view, &.{ 1, hs[2], h, @intCast(self.qk_nope_head_dim) }), &.{ 0, 2, 1, 3 });
            } else try self.embed_q.callNoTranspose(g, kv_latent);
            const v = if (vup_view.ctx != null) blk: {
                const hs = ops.shape(vup_view);
                break :blk try g.transposeAxes(try g.reshape(vup_view, &.{ 1, hs[2], h, @intCast(self.v_head_dim) }), &.{ 0, 2, 1, 3 });
            } else try self.unembed_out.call(g, kv_latent);
            out = try g.op(c.mlx_fast_scaled_dot_product_attention, .{
                q_parts[0], k, v, self.scale, "array", pe_scores, sinks, false,
            });
        }
        return out;
    }

    /// The row-shared output path: VHA, the gate and `o_proj` over [1, H, L, v_head_dim], with the
    /// gate [1, L, heads*v_head_dim] over the same rows.
    pub fn output(self: *const Dsa, g: *ops.Graph, o: A, gate: A) !A {
        const os = ops.shape(o);
        const b: c_int = os[0];
        const l: c_int = os[2];
        const h: c_int = @intCast(self.n_heads);
        var out = try attn.vhaMix(g, o, self.vha_u, self.vha_v);
        out = try g.reshape(try g.transposeAxes(out, &.{ 0, 2, 1, 3 }), &.{ b, l, h * @as(c_int, @intCast(self.v_head_dim)) });
        out = try g.mul(out, try g.sigmoid(gate));
        return self.o_proj.call(g, out);
    }

    /// `x` [1, L, hidden] -> [1, L, hidden]. `mask` is the causal block over the cached keys (`[1,1,L,S]`),
    /// null on a one-row step, where every cached key is visible.
    pub fn forward(self: *const Dsa, g: *ops.Graph, x: A, offset: c_int, mask: ?A, cache: ?*state.DsaState) !A {
        const lat = try self.latent(g, x);
        const out = try self.forwardAttention(g, lat, offset, mask, cache);
        return self.output(g, out, lat.gate);
    }

    /// A prompt chunk above window + top-k: every query attends its gathered rows with an explicit
    /// sink-joined softmax (one block; the adaptive prompt chunk bounds the transient).
    fn sparseBlock(self: *const Dsa, g: *ops.Graph, lat: Latent, q_nope: A, q_pe: A, kv_latent: A, kpe: A, index_keys: A, mask: ?A, offset: c_int, s: c_int, l: c_int) !A {
        const h: c_int = @intCast(self.n_heads);
        const klen: c_int = @intCast(self.kv_lora_rank);
        const rlen: c_int = @intCast(self.qk_rope_head_dim);
        const sel = try self.attendedRows(g, lat, index_keys, mask, offset, s, l);
        const width: c_int = ops.shape(sel.rows)[1];
        const latent2 = try g.reshape(kv_latent, &.{ s, klen });
        const rope2 = try g.reshape(kpe, &.{ s, rlen });
        const rflat = try g.reshape(sel.rows, &.{ l * width });
        const g_lat = try g.reshape(try g.takeAxis(latent2, rflat, 0), &.{ l, width, klen });
        const g_rope = try g.reshape(try g.takeAxis(rope2, rflat, 0), &.{ l, width, rlen });

        const q_abs = try g.transposeAxes(try self.embed_q.call(g, q_nope), &.{ 0, 2, 1, 3 }); // [1,L,H,kv]
        const q_rope = try g.transposeAxes(try g.astype(try g.mul(q_pe, try g.scalar(self.scale)), c.mlx_array_dtype(q_pe)), &.{ 0, 2, 1, 3 });
        // One fused SDPA over the gathered rows (batch = queries, heads broadcast over the
        // gathered latent): the rope scores and the selection validity ride as the additive
        // mask, exactly the decode path's absorbed form — no [L,H,width] logits materialized.
        const q_b = try g.reshape(q_abs, &.{ l, h, 1, klen }); // [L,H,1,kv]
        const k_b = try g.expandDims(g_lat, 1); // [L,1,width,kv]
        const pe = try g.matmul(try g.reshape(q_rope, &.{ l, h, 1, rlen }), try g.swapaxes(try g.expandDims(g_rope, 1), -1, -2)); // [L,H,1,width]
        const ok = try g.reshape(sel.ok, &.{ l, 1, 1, width });
        const attn_mask = try g.add(pe, try g.additiveMask(ok, c.mlx_array_dtype(pe)));
        const sinks = try g.astype(self.attn_sink, c.mlx_array_dtype(q_abs));
        const o_b = try g.op(c.mlx_fast_scaled_dot_product_attention, .{
            q_b, k_b, k_b, self.scale, "array", attn_mask, sinks, false,
        }); // [L,H,1,kv]
        const o = try g.reshape(o_b, &.{ 1, l, h, klen }); // [1,L,H,kv]
        // Back to the value space, as the dense path's `unembed_out(latent)` does.
        return self.unembed_out.call(g, try g.transposeAxes(o, &.{ 0, 2, 1, 3 })); // [1,H,L,v]
    }

    /// The cache slots each query attends: the indexer's top-k older keys, then the window (newest
    /// last), with a validity flag per slot.
    fn attendedRows(self: *const Dsa, g: *ops.Graph, lat: Latent, index_keys: A, mask: ?A, offset: c_int, s: c_int, l: c_int) !Sel {
        const hw: c_int = @intCast(self.window);
        const k: c_int = @min(@as(c_int, @intCast(self.index_topk)), s);
        const scores = try self.indexer.scores(g, lat.idx_q, lat.idx_w, index_keys, offset); // [1,1,L,S]
        const qpos = try g.reshape(try g.op(c.mlx_arange, .{
            @as(f64, @floatFromInt(offset)), @as(f64, @floatFromInt(offset + l)), 1.0, c.MLX_INT32,
        }), &.{ l, 1 });
        const key = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(s)), 1.0, c.MLX_INT32 }), &.{ 1, s });
        var causal = try g.lessEqual(key, qpos); // [L, S]
        var older = try g.lessEqual(key, try g.sub(qpos, try g.scalarInt(hw)));
        if (mask) |m| {
            const mr = try g.reshape(m, &.{ l, s });
            causal = try g.logicalAnd(causal, mr);
            older = try g.logicalAnd(older, mr);
        }
        const older4 = try g.reshape(older, &.{ 1, 1, l, s });
        const masked = try g.where(older4, scores, try g.scalar(-std.math.inf(f32)));
        const top = try g.argpartitionAxis(try g.negative(masked), k - 1, -1);
        const topk = try g.slice(top, &.{ 0, 0, 0, 0 }, &.{ 1, 1, l, k }, &.{ 1, 1, 1, 1 });
        const top_ok = try g.reshape(try g.takeAlongAxis(older4, topk, -1), &.{ l, k });
        // Each query's window: query position - window + 1 .. query position.
        const win = try g.add(
            try g.sub(qpos, try g.scalarInt(hw - 1)),
            try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(hw)), 1.0, c.MLX_INT32 }), &.{ 1, hw }),
        ); // [L, window]
        const win_ok = try g.greaterEqual(win, try g.scalarInt(0));
        const win_clamped = try g.maximum(win, try g.scalarInt(0));
        return .{
            .rows = try g.concatenateAxis(&.{ try g.reshape(topk, &.{ l, k }), win_clamped }, 1),
            .ok = try g.concatenateAxis(&.{ top_ok, win_ok }, 1),
        };
    }
};

/// Rows of a [1, 1, S, D] cache at `rows` [W] -> [1, 1, W, D].
fn gatherRows(g: *ops.Graph, a: A, rows: A) !A {
    const as = ops.shape(a);
    const d: c_int = as[3];
    const flat = try g.reshape(a, &.{ as[2], d });
    const picked = try g.takeAxis(flat, rows, 0);
    return g.reshape(picked, &.{ 1, 1, @intCast(ops.shape(rows)[0]), d });
}

/// Causal block of L queries at `offset` over `offset + L` keys.
pub fn causalMask(g: *ops.Graph, l: c_int, offset: c_int) !A {
    const qpos = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(l)), 1.0, c.MLX_INT32 }), &.{l, 1});
    const kpos = try g.reshape(try g.op(c.mlx_arange, .{ 0.0, @as(f64, @floatFromInt(l + offset)), 1.0, c.MLX_INT32 }), &.{ 1, l + offset });
    const qabs = try g.add(qpos, try g.scalarInt(offset));
    const m = try g.lessEqual(kpos, qabs);
    return g.reshape(m, &.{ 1, 1, l, l + offset });
}
