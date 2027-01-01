//! A float64 DFly2 drafter on the CPU, for the proofs, MLX-free: written from vLLM main 8e45c458
//! (`vllm/models/hy_v4/nvidia/dfly.py`, `dfly_speculator.py`, `dfly_inputs.py`, `model.py` `_forward_normal`,
//! `attention.py`, and `vllm/models/hy_v4_flash/dfly_config.py`), over the float64 target's state
//! (`reference.runState`). Attention runs in the expanded form (kv_b applied to every key), as `reference.zig` does,
//! not the runner's absorbed one. Weights are row-major `[out][in]` as `dfly.safetensors` stores them.

const std = @import("std");
const config = @import("../config.zig");
const ref = @import("reference.zig");
const Config = config.Config;

pub const Layer = struct {
    in_norm: []f64,
    post_norm: []f64,
    q_a: []f64,
    q_a_norm: []f64,
    q_b: []f64,
    kv_a: []f64,
    kv_a_norm: []f64,
    kv_b: []f64,
    gate: []f64,
    o: []f64,
    post_proj_norm: []f64,
    sinks: []f64,
    mlp_gate: []f64,
    mlp_up: []f64,
    mlp_down: []f64,
};

pub const Weights = struct {
    layers: []Layer,
    enorm: []f64,
    hnorm: []f64,
    eh: []f64,
    fgate: []f64,
    fgate1: []f64 = &.{},
    fgate2: []f64 = &.{},
    hidden_norm: []f64,
    embed_norm: []f64,
    hc_gate: []f64,
    hc_up: []f64,
    hc_down: []f64,
    lc_out: []f64 = &.{},
    lc_scale: []f64 = &.{},
    confidence_weight: []f64 = &.{},
    confidence_bias: []f64 = &.{},
    final_norm: []f64,
};

/// The planted defects the drafter's proofs must catch (each one changes the drafted logits).
pub const Mutation = enum { none, no_sink, all_history, no_correction, no_fusion, sliding_theta, rope_halves };

pub const Draft = struct {
    /// The drafts, `k` of them.
    tokens: []u32,
    /// Each draft step's logits (the target's head on the corrected hidden).
    logits: [][]f64,
    /// The block's final normed hidden rows (`final_norm(hidden + residual)`), `dfly_block` of them.
    hidden: [][]f64,
    confidence: ?[]f64 = null,
};

fn argmax(x: []const f64) u32 {
    var b: usize = 0;
    for (x, 0..) |v, i| if (v > x[b]) {
        b = i;
    };
    return @intCast(b);
}

/// One draft from the source row at position `p` (the last committed token's) with bonus `t1`: the block
/// `[t1, mask x 5]` at `p + 1 ..`, slot 0 fused with the target's hidden there (`HYV4DFlyFusion`), the layers'
/// `(hidden, residual)` pairs (`_forward_normal`), `final_norm(hidden + residual)`, then `k` steps of the hidden
/// correction and the target's head (`HYV4DFlyQueryModel.forward`). Draft layer i reads target layer `kv_layers[i]`'s
/// latent at positions `<= p` that target layer `index_layers[i]` selected for row p (all of them below the
/// threshold), then the block's own rows causally (`_build_dfly_reuse_indices_kernel`).
pub fn draft(a: std.mem.Allocator, c: *const Config, w: *const ref.Weights, dw: *const Weights, st: *const ref.State, p: usize, t1: u32, k: usize, mut: Mutation) !Draft {
    const d = c.dfly.?;
    const hs = c.hidden_size;
    const nb = d.queryRows();
    const from_anchor = d.logit_correction != null;
    const p0 = p + 1;
    const eps: f64 = c.rms_norm_eps;
    const x = try a.alloc([]f64, nb);
    for (x, 0..) |*row, j| row.* = try a.dupe(f64, w.embed[@as(usize, if (j == 0) t1 else d.mask_id) * hs ..][0..hs]);
    if (mut != .no_fusion) {
        const cat = try std.mem.concat(a, f64, &.{ try ref.rmsNorm(a, x[0], dw.enorm, eps), try ref.rmsNorm(a, st.hidden[p], dw.hnorm, eps) });
        const fused = try ref.matvec(a, dw.eh, cat);
        for (x[0], fused, dw.fgate) |*v, f, g| v.* += g * f;
        if (from_anchor) {
            for (x[1], fused, dw.fgate1) |*v, f, g| v.* += g * f;
            for (x[2], fused, dw.fgate2) |*v, f, g| v.* += g * f;
        }
    }
    var res: ?[][]f64 = null;
    for (dw.layers[0..d.layers], 0..) |*ly, i| {
        if (res) |r| for (x, r) |xr, rr| for (xr, rr) |*v, u| {
            v.* += u;
        };
        const r = try a.alloc([]f64, nb);
        for (r, x) |*rr, xr| rr.* = try a.dupe(f64, xr);
        const xn = try a.alloc([]f64, nb);
        for (xn, x) |*o, xr| o.* = try ref.rmsNorm(a, xr, ly.in_norm, eps);
        const att = try attention(a, c, ly, st, d.kv_layers[i], d.index_layers[i], xn, p0, mut);
        for (x, att, r) |xr, ar, rr| for (xr, ar, rr) |*v, av, rv| {
            v.* = av + rv;
        };
        for (r, x) |*rr, xr| rr.* = try a.dupe(f64, xr);
        for (x) |*xr| {
            const xm = try ref.rmsNorm(a, xr.*, ly.post_norm, eps);
            const g = try ref.matvec(a, ly.mlp_gate, xm);
            const u = try ref.matvec(a, ly.mlp_up, xm);
            for (g, u) |*gv, uv| gv.* = ref.silu(gv.*) * uv;
            xr.* = try ref.matvec(a, ly.mlp_down, g);
        }
        res = r;
    }
    const hidden = try a.alloc([]f64, nb);
    for (hidden, x, res.?) |*o, xr, rr| {
        const sum = try a.alloc(f64, hs);
        for (sum, xr, rr) |*s, u, v| s.* = u + v;
        o.* = try ref.rmsNorm(a, sum, dw.final_norm, eps);
    }
    const out: Draft = .{
        .tokens = try a.alloc(u32, k),
        .logits = try a.alloc([]f64, k),
        .hidden = hidden,
        .confidence = if (from_anchor) try a.alloc(f64, k) else null,
    };
    var prev = t1;
    for (0..k) |s| {
        const hk = hidden[s + @intFromBool(!from_anchor)];
        const corr = try a.dupe(f64, hk);
        const low = if (d.logit_correction) |lc| try a.alloc(f64, lc.rank) else null;
        if (low) |row| @memset(row, 0);
        if (mut != .no_correction) {
            const cat = try std.mem.concat(a, f64, &.{ try ref.rmsNorm(a, hk, dw.hidden_norm, eps), try ref.rmsNorm(a, w.embed[@as(usize, prev) * hs ..][0..hs], dw.embed_norm, eps) });
            const g = try ref.matvec(a, dw.hc_gate, cat);
            const u = try ref.matvec(a, dw.hc_up, cat);
            for (g, u) |*gv, uv| gv.* = ref.silu(gv.*) * uv;
            const delta = try ref.matvec(a, dw.hc_down, g);
            if (low) |row| {
                for (row, delta) |*v, dv| v.* = dv * dw.lc_scale[s];
            } else {
                for (corr, delta) |*v, dv| v.* += dv;
            }
        }
        out.logits[s] = try ref.matvec(a, w.lm_head, corr);
        if (low) |row| {
            const delta = try ref.matvec(a, dw.lc_out, row);
            for (out.logits[s], delta) |*v, dv| v.* += dv;
            const features = try std.mem.concat(a, f64, &.{ hk, row });
            const confidence = try ref.matvec(a, dw.confidence_weight, features);
            out.confidence.?[s] = 1 / (1 + @exp(-(confidence[0] + dw.confidence_bias[0])));
        }
        prev = argmax(out.logits[s]);
        out.tokens[s] = prev;
    }
    return out;
}

/// Draft layer `ly` on the block's normed rows `xn` at positions `p0 ..`: MLA with its own weights (rope at the indexed
/// layers' theta, GPT-J pairs, scale qk^-0.5, one sink per head), over target layer `kvl`'s history at `il`'s selection
/// and the block's own rows causally; the per-element sigmoid gate, o_proj, post_proj_norm.
fn attention(a: std.mem.Allocator, c: *const Config, ly: *const Layer, st: *const ref.State, kvl: usize, il: usize, xn: []const []f64, p0: usize, mut: Mutation) ![][]f64 {
    const heads = c.heads;
    const nope = c.qk_nope;
    const rp = c.qk_rope;
    const qk = nope + rp;
    const vh = c.v_head;
    const lat = c.kv_lora_rank;
    const eps: f64 = c.rms_norm_eps;
    const nb = xn.len;
    const theta: f64 = if (mut == .sliding_theta) c.theta_sliding else c.theta_indexed;
    const rmut: ref.Mutation = if (mut == .rope_halves) .rope_halves else .none;
    // the block's own latents and roped keys
    const bc = try a.alloc([]f64, nb);
    const bk = try a.alloc([]f64, nb);
    for (xn, 0..) |xr, j| {
        const ckv = try ref.matvec(a, ly.kv_a, xr);
        bc[j] = try ref.rmsNorm(a, ckv[0..lat], ly.kv_a_norm, eps);
        bk[j] = try a.dupe(f64, ckv[lat .. lat + rp]);
        ref.rope(bk[j], @floatFromInt(p0 + j), theta, rmut);
    }
    const sel = if (mut == .all_history) null else st.sel[il][p0 - 1];
    const kvdim = nope + vh;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(qk)));
    const out = try a.alloc([]f64, nb);
    const kb = try a.alloc(f64, kvdim);
    for (xn, 0..) |xr, j| {
        const q_resid = try ref.rmsNorm(a, try ref.matvec(a, ly.q_a, xr), ly.q_a_norm, eps);
        const q = try ref.matvec(a, ly.q_b, q_resid);
        for (0..heads) |h| ref.rope(q[h * qk + nope ..][0..rp], @floatFromInt(p0 + j), theta, rmut);
        // keys: the selected history, then the block's rows up to this one
        const nk = p0 + j + 1;
        const cs = try a.alloc([]const f64, nk);
        const ks = try a.alloc([]const f64, nk);
        const ok = try a.alloc(bool, nk);
        for (0..nk) |t| {
            if (t < p0) {
                cs[t] = st.cache.c[kvl][t * lat ..][0..lat];
                ks[t] = st.cache.kpe[kvl][t * rp ..][0..rp];
                ok[t] = if (sel) |s| s[t] else true;
            } else {
                cs[t] = bc[t - p0];
                ks[t] = bk[t - p0];
                ok[t] = true;
            }
        }
        const o = try a.alloc(f64, heads * vh);
        @memset(o, 0);
        const scores = try a.alloc(f64, nk);
        for (0..heads) |h| {
            const qh = q[h * qk ..][0..qk];
            var mx: f64 = if (mut == .no_sink) -std.math.inf(f64) else ly.sinks[h];
            for (0..nk) |t| if (ok[t]) {
                for (0..nope) |e| kb[e] = ref.dot(ly.kv_b[(h * kvdim + e) * lat ..][0..lat], cs[t]);
                scores[t] = (ref.dot(qh[0..nope], kb[0..nope]) + ref.dot(qh[nope..qk], ks[t])) * scale;
                mx = @max(mx, scores[t]);
            };
            var den: f64 = if (mut == .no_sink) 0 else @exp(ly.sinks[h] - mx);
            for (0..nk) |t| if (ok[t]) {
                den += @exp(scores[t] - mx);
            };
            const oh = o[h * vh ..][0..vh];
            for (0..nk) |t| if (ok[t]) {
                const wt = @exp(scores[t] - mx) / den;
                for (0..vh) |e| oh[e] += wt * ref.dot(ly.kv_b[(h * kvdim + nope + e) * lat ..][0..lat], cs[t]);
            };
        }
        const gate = try ref.matvec(a, ly.gate, xr);
        for (o, gate) |*v, gv| v.* *= ref.sigmoid(gv);
        out[j] = try ref.rmsNorm(a, try ref.matvec(a, ly.o, o), ly.post_proj_norm, eps);
    }
    return out;
}

// ── the drafter's proof geometry ──

/// The drafter proofs' config.json: the target proof geometry (`reference.proof_config_json`) on 5 layers (indexed 0,
/// 2, 4), and a 2-layer drafter reading target KV layers 2 and 4 at the selections of layers 4 and 2 (crossed, so a
/// mix-up of the two lists shows), a 20-wide MLP and a 24-wide hidden correction.
pub const proof_config_json =
    \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash",
    \\"dfly_num_hidden_layers":2,"dfly_mask_token_id":255,"dfly_mtp_fusion":"slot0","dfly_target_index_topk":12,
    \\"dfly_context_local_window":null,"dfly_enable_hidden_correction":true,"dfly_target_kv_layers":[2,4],
    \\"dfly_target_index_layer":[4,2],"dfly_intermediate_size":20,"dfly_hidden_correction_intermediate_size":24,
    \\"text_config":{
    \\"vocab_size":260,"hidden_size":32,"num_hidden_layers":5,"rms_norm_eps":1e-05,"eos_token_id":256,
    \\"bos_token_id":257,"pad_token_id":258,"max_position_embeddings":4096,
    \\"layer_types":["deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention"],
    \\"swa_pattern":[0,1,0,1,0],"mlp_layer_types":["dense","sparse","sparse","sparse","sparse"],
    \\"num_attention_heads":2,"swa_num_attention_heads":3,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,
    \\"qk_rope_head_dim":4,"v_head_dim":8,"swa_qk_nope_head_dim":8,"swa_qk_rope_head_dim":4,"swa_v_head_dim":8,
    \\"sliding_window":6,"rope_parameters":{"sliding_attention":{"rope_theta":100,"rope_type":"default"},
    \\"deepseek_sparse_attention":{"rope_theta":10000,"rope_type":"default"}},
    \\"compressed_indexer_num_attention_heads":2,"compressed_indexer_head_dim":8,"compressed_indexer_compress_ratio":4,
    \\"compressed_indexer_group_topk":3,"compressed_indexer_candidate_topk":12,"compressed_indexer_key_pooling":"gated",
    \\"use_compressed_indexer":true,"compressed_indexer_skip_fine_select":true,"gated_mla":true,"learnable_sink":true,
    \\"sandwich_norm":true,"gating_type":"elementwise","hidden_act":"silu","hc_mult":4,"hc_eps":1e-06,
    \\"hc_magnitude":2.0,"intermediate_size":24,"moe_intermediate_size":8,"routed_expert_hidden_size":12,
    \\"n_routed_experts":6,"num_experts_per_tok":2,"n_shared_experts":1,"n_group":1,"topk_group":1,
    \\"routed_scaling_factor":2.5,"swiglu_limit":0.3,"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,
    \\"norm_topk_prob":true,"engram_layer_ids":[]}}
;

pub fn proofConfig() Config {
    return proofConfigOf(proof_config_json);
}

/// The geometry a drafter proof config.json (`proof_config_json` or a variant of it) parses to.
pub fn proofConfigOf(json: []const u8) Config {
    const kit = @import("mlx_serve");
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: kit.abi.plugin.Parsed = .{};
    var o = config.options;
    o.dfly = true;
    if (!config.parseWith(&dir, kit.abi.plugin.Str.of(json), .{}, null, true, o, &p).isOk()) unreachable;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// Seeded drafter weights at `c`'s geometry (`c.dfly`): projections uniform in +-1/sqrt(in) x a gain, norms near 1.
pub fn randomWeights(a: std.mem.Allocator, c: *const Config, seed: u64) !Weights {
    const d = c.dfly.?;
    var rng: ref.Rng = .{ .r = std.Random.DefaultPrng.init(seed) };
    const hs: usize = c.hidden_size;
    const P = struct {
        fn m(r: *ref.Rng, al: std.mem.Allocator, out: usize, in: usize, gain: f64) ![]f64 {
            return r.vec(al, out * in, gain / @sqrt(@as(f64, @floatFromInt(in))), 0);
        }
        fn nrm(r: *ref.Rng, al: std.mem.Allocator, n: usize) ![]f64 {
            return r.vec(al, n, 0.2, 1);
        }
    };
    const heads: usize = c.heads;
    const layers = try a.alloc(Layer, d.layers);
    for (layers) |*ly| ly.* = .{
        .in_norm = try P.nrm(&rng, a, hs),
        .post_norm = try P.nrm(&rng, a, hs),
        .q_a = try P.m(&rng, a, c.q_lora_rank, hs, 1.5),
        .q_a_norm = try P.nrm(&rng, a, c.q_lora_rank),
        .q_b = try P.m(&rng, a, heads * c.qkHead(), c.q_lora_rank, 2.5),
        .kv_a = try P.m(&rng, a, c.kv_lora_rank + c.qk_rope, hs, 1.5),
        .kv_a_norm = try P.nrm(&rng, a, c.kv_lora_rank),
        .kv_b = try P.m(&rng, a, heads * (c.qk_nope + c.v_head), c.kv_lora_rank, 2.5),
        .gate = try P.m(&rng, a, heads * c.v_head, hs, 1.5),
        .o = try P.m(&rng, a, hs, heads * c.v_head, 1.5),
        .post_proj_norm = try P.nrm(&rng, a, hs),
        .sinks = try rng.vec(a, heads, 1.0, 0.5),
        .mlp_gate = try P.m(&rng, a, d.mlp, hs, 1.5),
        .mlp_up = try P.m(&rng, a, d.mlp, hs, 1.5),
        .mlp_down = try P.m(&rng, a, hs, d.mlp, 1.5),
    };
    const correction_width = if (d.logit_correction) |lc| lc.intermediate_size else d.hc_inter;
    const correction_output = if (d.logit_correction) |lc| lc.rank else hs;
    var out: Weights = .{
        .layers = layers,
        .enorm = try P.nrm(&rng, a, hs),
        .hnorm = try P.nrm(&rng, a, hs),
        .eh = try P.m(&rng, a, hs, 2 * hs, 1.5),
        .fgate = try rng.vec(a, hs, 0.5, 0.5),
        .hidden_norm = try P.nrm(&rng, a, hs),
        .embed_norm = try P.nrm(&rng, a, hs),
        .hc_gate = try P.m(&rng, a, correction_width, 2 * hs, 1.5),
        .hc_up = try P.m(&rng, a, correction_width, 2 * hs, 1.5),
        .hc_down = try P.m(&rng, a, correction_output, correction_width, 1.5),
        .final_norm = try P.nrm(&rng, a, hs),
    };
    if (d.logit_correction) |lc| {
        out.fgate1 = try rng.vec(a, hs, 0.5, -0.4);
        out.fgate2 = try rng.vec(a, hs, 0.5, 0.3);
        out.lc_out = try P.m(&rng, a, c.vocab_size, lc.rank, 0.7);
        out.lc_scale = try rng.vec(a, config.dfly21_drafts, 1.1, 0.5);
        out.confidence_weight = try P.m(&rng, a, 1, hs + lc.rank, 1.0);
        out.confidence_bias = try a.dupe(f64, &.{0.23});
    }
    return out;
}

const Tensor = @import("mlx_serve").sdk.fixture.Tensor;

/// `dw` as `dfly.safetensors`' tensors (f32), in `config.dflyTensors`' names and shapes, plus a `confidence_head` the
/// drafter must not read.
pub fn packTensors(a: std.mem.Allocator, c: *const Config, dw: *const Weights) ![]const Tensor {
    const want = try config.dflyTensors(a, c, &c.dfly.?);
    var out: std.ArrayList(Tensor) = .empty;
    for (want) |t| {
        const data = blk: {
            if (std.mem.indexOfScalar(u8, t.name, '.')) |dot| if (std.fmt.parseInt(usize, t.name[0..dot], 10)) |l| {
                const ly = &dw.layers[l];
                const leaf = t.name[dot + 1 ..];
                inline for (.{
                    .{ "input_layernorm.weight", "in_norm" },           .{ "post_attention_layernorm.weight", "post_norm" },
                    .{ "mlp.gate_proj.weight", "mlp_gate" },            .{ "mlp.up_proj.weight", "mlp_up" },
                    .{ "mlp.down_proj.weight", "mlp_down" },            .{ "self_attn.q_a_proj.weight", "q_a" },
                    .{ "self_attn.q_a_layernorm.weight", "q_a_norm" },  .{ "self_attn.q_b_proj.weight", "q_b" },
                    .{ "self_attn.kv_a_proj_with_mqa.weight", "kv_a" }, .{ "self_attn.kv_a_layernorm.weight", "kv_a_norm" },
                    .{ "self_attn.kv_b_proj.weight", "kv_b" },          .{ "self_attn.linear_gate.weight", "gate" },
                    .{ "self_attn.o_proj.weight", "o" },                .{ "self_attn.post_proj_norm.weight", "post_proj_norm" },
                    .{ "self_attn.learnable_sink_param", "sinks" },
                }) |m| if (std.mem.eql(u8, leaf, m[0])) break :blk @field(ly, m[1]);
                return error.UnknownDflyTensor;
            } else |_| {};
            inline for (.{
                .{ "mtp_fusion.enorm.weight", "enorm" },                    .{ "mtp_fusion.hnorm.weight", "hnorm" },
                .{ "mtp_fusion.eh_proj.weight", "eh" },                     .{ "mtp_fusion.gate", "fgate" },
                .{ "hidden_correction.hidden_norm.weight", "hidden_norm" }, .{ "hidden_correction.embed_norm.weight", "embed_norm" },
                .{ "hidden_correction.gate_proj.weight", "hc_gate" },       .{ "hidden_correction.up_proj.weight", "hc_up" },
                .{ "hidden_correction.down_proj.weight", "hc_down" },       .{ "final_norm.weight", "final_norm" },
                .{ "mtp_fusion.gate1", "fgate1" },                          .{ "mtp_fusion.gate2", "fgate2" },
                .{ "logit_correction.hidden_norm.weight", "hidden_norm" },  .{ "logit_correction.embed_norm.weight", "embed_norm" },
                .{ "logit_correction.gate_proj.weight", "hc_gate" },        .{ "logit_correction.up_proj.weight", "hc_up" },
                .{ "logit_correction.down_proj.weight", "hc_down" },        .{ "logit_correction.out_proj.weight", "lc_out" },
                .{ "logit_correction.slot_scale", "lc_scale" },             .{ "confidence_head.proj.weight", "confidence_weight" },
                .{ "confidence_head.proj.bias", "confidence_bias" },
            }) |m| if (std.mem.eql(u8, t.name, m[0])) break :blk @field(dw, m[1]);
            return error.UnknownDflyTensor;
        };
        const f = try a.alloc(f32, data.len);
        for (f, data) |*o, v| o.* = @floatCast(v);
        const shape: []const u64 = if (t.rank == 1) &.{t.shape[0]} else &.{ t.shape[0], t.shape[1] };
        try out.append(a, .{ .name = try std.mem.concat(a, u8, &.{ config.dfly_prefix, t.name }), .shape = try a.dupe(u64, shape), .data = f });
    }
    if (c.dfly.?.logit_correction == null) {
        // The older fixture includes a confidence head the original drafter ignores.
        const junk = try a.alloc(f32, c.hidden_size);
        for (junk, 0..) |*v, i| v.* = 9.0 * @sin(@as(f32, @floatFromInt(i)));
        try out.append(a, .{ .name = config.dfly_prefix ++ "confidence_head.proj.weight", .shape = try a.dupe(u64, &.{ 1, c.hidden_size }), .data = junk });
    }
    return out.toOwnedSlice(a);
}

// ── the reference's own checks (MLX-free) ──

pub const tol = ref.tol;

fn logitGap(x: Draft, y: Draft) f64 {
    var m: f64 = 0;
    for (x.logits, y.logits) |rx, ry| for (rx, ry) |u, v| {
        m = @max(m, @abs(u - v));
    };
    return m;
}

test "hy4f reference: the drafter's proof config parses to a 2-layer drafter on crossed target layers" {
    const c = proofConfig();
    const d = c.dfly.?;
    try std.testing.expectEqual(@as(u32, 2), d.layers);
    try std.testing.expectEqualSlices(u32, &.{ 2, 4 }, d.kv_layers[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 4, 2 }, d.index_layers[0..2]);
    try std.testing.expectEqual(@as(u32, 20), d.mlp);
    try std.testing.expectEqual(@as(u32, 24), d.hc_inter);
}

test "hy4f reference: the drafter is deterministic, reads the selection past the threshold, and each planted defect moves its logits past ten times the bar" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = proofConfig();
    const w = try ref.randomWeights(a, &c, 7);
    const dw = try randomWeights(a, &c, 11);
    var st: ref.State = undefined;
    const toks = &ref.proof_tokens;
    _ = try ref.runState(a, &c, &w, toks, .none, &st);
    const p = toks.len - 1;
    // past the threshold both index layers selected, and dropped some history at the source row
    for ([_]usize{ 2, 4 }) |il| {
        const s = st.sel[il][p].?;
        try std.testing.expectEqual(p + 1, s.len);
        try std.testing.expect(std.mem.count(bool, s, &.{false}) > 0);
    }
    const t1: u32 = 101;
    const base = try draft(a, &c, &w, &dw, &st, p, t1, config.dfly_drafts, .none);
    const again = try draft(a, &c, &w, &dw, &st, p, t1, config.dfly_drafts, .none);
    try std.testing.expectEqual(@as(f64, 0), logitGap(base, again));
    for (base.logits) |row| for (row) |v| try std.testing.expect(std.math.isFinite(v));
    inline for (@typeInfo(Mutation).@"enum".field_names) |name| {
        const mut = @field(Mutation, name);
        if (mut != .none) {
            const got = try draft(a, &c, &w, &dw, &st, p, t1, config.dfly_drafts, mut);
            const gap = logitGap(base, got);
            if (gap <= 10 * tol) std.debug.print("hy4f reference: drafter defect {s} moves the logits by {e} only\n", .{ name, gap });
            try std.testing.expect(gap > 10 * tol);
        }
    }
}
