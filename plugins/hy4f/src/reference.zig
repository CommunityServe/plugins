//! A float64 Hy4-flash text model on the CPU, for the proofs: written from exllamav3's `hy_v4_flash` forward (the
//! parity oracle; `HyV4Attention._indexer_groups`, `HyV4HyperConnection`, `HyperHead`) and transformers'
//! `modeling_hy_v4_flash.py`, one position at a time with its own latent history, MLX-free. Attention runs in the
//! expanded form (kv_b applied to every key, as `expand_kv` does), not the runner's absorbed one, so the two are
//! independent. Weights are row-major `[out][in]` as the pack stores them; the fixture's tensor names are the pack's.
//! Engram is not modelled here (the proof config has none; the Engram module carries its own proofs).

const std = @import("std");
const Config = @import("../config.zig").Config;
const H4 = @import("../config.zig").hc_streams;

pub const Hc = struct { fn_: []f64, base: []f64, scale: []f64 };

pub const Layer = struct {
    attn_hc: Hc,
    mlp_hc: Hc,
    in_norm: []f64,
    post_attn_norm: []f64,
    q_a: []f64,
    q_a_norm: []f64,
    q_b: []f64,
    /// `[kv_lora + rope][H]`; the fixture stores `kv_a_pad` more rows after them, as the pack pads kv_a.
    kv_a: []f64,
    kv_a_norm: []f64,
    /// `[heads x (nope + v)][kv_lora]`.
    kv_b: []f64,
    gate: []f64,
    o: []f64,
    post_proj_norm: []f64,
    sinks: []f64,
    // the indexer (indexed layers)
    iq: []f64 = &.{},
    ihw: []f64 = &.{},
    itk: []f64 = &.{},
    itk_norm: []f64 = &.{},
    ikv: []f64 = &.{},
    ikg: []f64 = &.{},
    iape: []f64 = &.{},
    ikey_norm: []f64 = &.{},
    // the dense MLP (layer 0)
    d_gate: []f64 = &.{},
    d_up: []f64 = &.{},
    d_down: []f64 = &.{},
    d_norm: []f64 = &.{},
    // the MoE
    router: []f64 = &.{},
    bias: []f64 = &.{},
    down_r: []f64 = &.{},
    up_r: []f64 = &.{},
    /// `[E][I][R]`, `[E][I][R]`, `[E][R][I]`.
    e_gate: []f64 = &.{},
    e_up: []f64 = &.{},
    e_down: []f64 = &.{},
    sh_gate: []f64 = &.{},
    sh_up: []f64 = &.{},
    sh_down: []f64 = &.{},
    combine_norm: []f64 = &.{},
};

pub const Weights = struct {
    embed: []f64,
    hc_head: Hc,
    norm: []f64,
    lm_head: []f64,
    layers: []Layer,
};

/// Rows the fixture pads kv_a with (the pack stores kv_a at 640 outputs for 576).
pub const kv_a_pad = 4;

/// The planted defects the proofs must catch (each one changes the output).
pub const Mutation = enum { none, no_sink, rope_halves, own_group_competes, dense_past_threshold, no_clamp };

/// Per-sequence state: every position's latent, roped key and indexer token key per layer.
pub const Cache = struct {
    c: [][]f64,
    kpe: [][]f64,
    tk: [][]f64,
};

pub fn dot(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0;
    for (a, b) |x, y| s += x * y;
    return s;
}

/// `y = W x`, `W` `[out][in]`.
pub fn matvec(a: std.mem.Allocator, w: []const f64, x: []const f64) ![]f64 {
    const out = w.len / x.len;
    const y = try a.alloc(f64, out);
    for (y, 0..) |*o, i| o.* = dot(w[i * x.len ..][0..x.len], x);
    return y;
}

pub fn rmsNorm(a: std.mem.Allocator, x: []const f64, w: ?[]const f64, eps: f64) ![]f64 {
    const r = 1.0 / @sqrt(dot(x, x) / @as(f64, @floatFromInt(x.len)) + eps);
    const y = try a.alloc(f64, x.len);
    for (y, x, 0..) |*o, v, i| o.* = v * r * (if (w) |ww| ww[i] else 1.0);
    return y;
}

pub fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn silu(x: f64) f64 {
    return x * sigmoid(x);
}

/// Rope over `x` in place at position `p`: GPT-J pairs (2i, 2i+1) at frequency theta^(-2i/d), or (i, i + d/2)
/// under `rope_halves` (the planted defect).
pub fn rope(x: []f64, p: f64, theta: f64, mut: Mutation) void {
    const d = x.len;
    const half = d / 2;
    for (0..half) |i| {
        const f = std.math.pow(f64, theta, -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(d)));
        const ang = p * f;
        const ia = if (mut == .rope_halves) i else 2 * i;
        const ib = if (mut == .rope_halves) i + half else 2 * i + 1;
        const x0 = x[ia];
        const x1 = x[ib];
        x[ia] = x0 * @cos(ang) - x1 * @sin(ang);
        x[ib] = x0 * @sin(ang) + x1 * @cos(ang);
    }
}

pub const Mix = struct { y: []f64, post: [H4]f64 };

/// A site's collapse (`HyV4HyperConnection.mix_norm`): `streams` `[4][H]`.
pub fn hcMix(a: std.mem.Allocator, c: *const Config, hc: *const Hc, streams: []const f64) !Mix {
    const hs = c.hidden_size;
    const r = 1.0 / @sqrt(dot(streams, streams) / @as(f64, @floatFromInt(streams.len)) + c.rms_norm_eps);
    var out: Mix = .{ .y = try a.alloc(f64, hs), .post = undefined };
    var pre: [H4]f64 = undefined;
    for (0..H4) |i| {
        const mp = dot(hc.fn_[i * streams.len ..][0..streams.len], streams) * r;
        const mq = dot(hc.fn_[(H4 + i) * streams.len ..][0..streams.len], streams) * r;
        pre[i] = sigmoid(mp * hc.scale[0] + hc.base[i]) + c.hc_eps;
        out.post[i] = c.hc_magnitude * sigmoid(mq * hc.scale[1] + hc.base[H4 + i]) + c.hc_eps;
    }
    for (out.y, 0..) |*o, j| {
        var acc: f64 = 0;
        for (0..H4) |i| acc += pre[i] * streams[i * hs + j];
        o.* = acc;
    }
    return out;
}

pub fn hcApply(streams: []f64, post: [H4]f64, y: []const f64) void {
    const hs = y.len;
    for (0..H4) |i| for (0..hs) |j| {
        streams[i * hs + j] += post[i] * y[j];
    };
}

/// `hc_head` (`HyperHead`): the streams collapsed by pre alone, `[H]`.
pub fn hcHead(a: std.mem.Allocator, c: *const Config, hc: *const Hc, streams: []const f64) ![]f64 {
    const hs = c.hidden_size;
    const r = 1.0 / @sqrt(dot(streams, streams) / @as(f64, @floatFromInt(streams.len)) + c.rms_norm_eps);
    const y = try a.alloc(f64, hs);
    @memset(y, 0);
    for (0..H4) |i| {
        const pre = sigmoid(dot(hc.fn_[i * streams.len ..][0..streams.len], streams) * r * hc.scale[0] + hc.base[i]) + c.hc_eps;
        for (0..hs) |j| y[j] += pre * streams[i * hs + j];
    }
    return y;
}

/// The indexer's groups a query at `p` may read past the threshold: a mask over groups `0 ..= p / ratio`.
fn indexerGroups(a: std.mem.Allocator, c: *const Config, ly: *const Layer, cache: *const Cache, l: usize, x: []const f64, q_resid: []const f64, p: usize, mut: Mutation) ![]bool {
    const r = c.idx_ratio;
    const nh = c.idx_heads;
    const hd = c.idx_head_dim;
    const rp = c.qk_rope;
    const keys_n = p + 1;
    const groups = keys_n / r;
    const own = p / r;
    // the complete groups' keys
    const gk = try a.alloc(f64, groups * hd);
    for (0..groups) |gi| {
        const vals = try a.alloc(f64, r * hd);
        const gates = try a.alloc(f64, r * hd);
        for (0..r) |sl| {
            const tk = cache.tk[l][(gi * r + sl) * hd ..][0..hd];
            @memcpy(vals[sl * hd ..][0..hd], try matvec(a, ly.ikv, tk));
            const gt = try matvec(a, ly.ikg, tk);
            for (0..hd) |j| gates[sl * hd + j] = gt[j] + ly.iape[sl * hd + j];
        }
        const pooled = try a.alloc(f64, hd);
        for (0..hd) |j| {
            var mx: f64 = -std.math.inf(f64);
            for (0..r) |sl| mx = @max(mx, gates[sl * hd + j]);
            var den: f64 = 0;
            var num: f64 = 0;
            for (0..r) |sl| {
                const e = @exp(gates[sl * hd + j] - mx);
                den += e;
                num += e * vals[sl * hd + j];
            }
            pooled[j] = num / den;
        }
        const key = try rmsNorm(a, pooled, ly.ikey_norm, c.rms_norm_eps);
        rope(key[hd - rp ..], @floatFromInt(gi * r), c.theta_indexed, mut);
        @memcpy(gk[gi * hd ..][0..hd], key);
    }
    const qi = try matvec(a, ly.iq, q_resid);
    for (0..nh) |h| rope(qi[h * hd + hd - rp ..][0..rp], @floatFromInt(p), c.theta_indexed, mut);
    const hw = try matvec(a, ly.ihw, x);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(nh * hd)));
    const logits = try a.alloc(f64, groups);
    for (logits, 0..) |*lg, gi| {
        var s: f64 = 0;
        for (0..nh) |h| s += hw[h] * scale * @max(0, dot(qi[h * hd ..][0..hd], gk[gi * hd ..][0..hd]));
        lg.* = s;
    }
    // visible: groups before the query's own (`own_group_competes`: its own too, when complete)
    const vis_end = if (mut == .own_group_competes) @min(own + 1, groups) else @min(own, groups);
    const k = @min(c.idx_group_topk - 1, groups);
    const mask = try a.alloc(bool, own + 1);
    @memset(mask, false);
    // the top k of the visible groups (all of them when k covers them; masked groups past them read nothing new)
    const order = try a.alloc(usize, vis_end);
    for (order, 0..) |*o, i| o.* = i;
    const Ctx = struct {
        lg: []const f64,
        fn lt(ctx: @This(), x0: usize, x1: usize) bool {
            return ctx.lg[x0] > ctx.lg[x1];
        }
    };
    std.mem.sort(usize, order, Ctx{ .lg = logits }, Ctx.lt);
    for (order[0..@min(k, vis_end)]) |gi| mask[gi] = true;
    if (mut != .own_group_competes) mask[own] = true;
    if (mut == .own_group_competes and own >= groups) mask[own] = true; // an incomplete own group cannot compete
    return mask;
}

/// Layer `l`'s attention for one token at `p` (its K/V already appended): `x` the normed input, f64 `[H]`. `sel_out`
/// receives the indexer's selection over positions `0 ..= p` past the threshold (null: every key read).
fn attention(a: std.mem.Allocator, c: *const Config, ly: *const Layer, cache: *const Cache, l: usize, x: []const f64, q_resid: []const f64, p: usize, mut: Mutation, sel_out: ?*?[]bool) ![]f64 {
    const heads = c.headsOf(@intCast(l));
    const nope = c.qk_nope;
    const rp = c.qk_rope;
    const qk = nope + rp;
    const vh = c.v_head;
    const lat = c.kv_lora_rank;
    const indexed = c.indexed[l];
    const q = try matvec(a, ly.q_b, q_resid);
    for (0..heads) |h| rope(q[h * qk + nope ..][0..rp], @floatFromInt(p), c.thetaOf(@intCast(l)), mut);
    // the keys this query reads
    const allowed = try a.alloc(bool, p + 1);
    for (allowed, 0..) |*al, j| al.* = if (indexed) true else p - j < c.sliding_window;
    if (indexed and p + 1 > c.candidate() and mut != .dense_past_threshold) {
        const gm = try indexerGroups(a, c, ly, cache, l, x, q_resid, p, mut);
        for (allowed, 0..) |*al, j| al.* = gm[j / c.idx_ratio];
        if (sel_out) |so| so.* = allowed;
    }
    const kvdim = nope + vh;
    const out = try a.alloc(f64, heads * vh);
    @memset(out, 0);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(qk)));
    const scores = try a.alloc(f64, p + 1);
    const kb = try a.alloc(f64, kvdim);
    for (0..heads) |h| {
        const qh = q[h * qk ..][0..qk];
        var mx: f64 = if (mut == .no_sink) -std.math.inf(f64) else ly.sinks[h];
        for (0..p + 1) |j| {
            if (!allowed[j]) continue;
            const cj = cache.c[l][j * lat ..][0..lat];
            for (0..nope) |d| kb[d] = dot(ly.kv_b[(h * kvdim + d) * lat ..][0..lat], cj);
            const s = (dot(qh[0..nope], kb[0..nope]) + dot(qh[nope..qk], cache.kpe[l][j * rp ..][0..rp])) * scale;
            scores[j] = s;
            mx = @max(mx, s);
        }
        var den: f64 = if (mut == .no_sink) 0 else @exp(ly.sinks[h] - mx);
        for (0..p + 1) |j| if (allowed[j]) {
            den += @exp(scores[j] - mx);
        };
        const oh = out[h * vh ..][0..vh];
        for (0..p + 1) |j| if (allowed[j]) {
            const w = @exp(scores[j] - mx) / den;
            const cj = cache.c[l][j * lat ..][0..lat];
            for (0..vh) |d| oh[d] += w * dot(ly.kv_b[(h * kvdim + nope + d) * lat ..][0..lat], cj);
        };
    }
    const gate = try matvec(a, ly.gate, x);
    for (out, gate) |*o, gv| o.* *= sigmoid(gv);
    return matvec(a, ly.o, out);
}

fn swiglu(gv: f64, uv: f64, limit: f64) f64 {
    if (!(limit > 0)) return silu(gv) * uv;
    return @min(silu(gv), limit) * std.math.clamp(uv, -limit, limit);
}

fn mlp(a: std.mem.Allocator, c: *const Config, ly: *const Layer, l: usize, x: []const f64, mut: Mutation) ![]f64 {
    if (c.dense_mlp[l]) {
        const g = try matvec(a, ly.d_gate, x);
        const u = try matvec(a, ly.d_up, x);
        for (g, u) |*gv, uv| gv.* = silu(gv.*) * uv;
        return matvec(a, ly.d_down, g);
    }
    const e_n = c.num_experts;
    const k = c.top_k;
    const scores = try matvec(a, ly.router, x);
    for (scores) |*s| s.* = sigmoid(s.*);
    const chosen = try a.alloc(usize, e_n);
    for (chosen, 0..) |*o, i| o.* = i;
    const Ctx = struct {
        s: []const f64,
        b: []const f64,
        fn lt(ctx: @This(), x0: usize, x1: usize) bool {
            return ctx.s[x0] + ctx.b[x0] > ctx.s[x1] + ctx.b[x1];
        }
    };
    std.mem.sort(usize, chosen, Ctx{ .s = scores, .b = ly.bias }, Ctx.lt);
    var den: f64 = 1e-20;
    for (chosen[0..k]) |e| den += scores[e];
    const lat = try matvec(a, ly.down_r, x);
    const rh = c.routed_hidden;
    const mi = c.moe_intermediate_size;
    const sum = try a.alloc(f64, rh);
    @memset(sum, 0);
    const limit: f64 = if (mut == .no_clamp) 0 else c.swiglu_limit;
    for (chosen[0..k]) |e| {
        const w = scores[e] / den * c.routed_scale;
        const g = try matvec(a, ly.e_gate[e * mi * rh ..][0 .. mi * rh], lat);
        const u = try matvec(a, ly.e_up[e * mi * rh ..][0 .. mi * rh], lat);
        for (g, u) |*gv, uv| gv.* = swiglu(gv.*, uv, limit);
        const y = try matvec(a, ly.e_down[e * rh * mi ..][0 .. rh * mi], g);
        for (sum, y) |*s, yv| s.* += w * yv;
    }
    const up = try matvec(a, ly.up_r, sum);
    const sg = try matvec(a, ly.sh_gate, x);
    const su = try matvec(a, ly.sh_up, x);
    for (sg, su) |*gv, uv| gv.* = silu(gv.*) * uv;
    const sh = try matvec(a, ly.sh_down, sg);
    for (up, sh) |*o, v| o.* += v;
    return up;
}

/// What a run leaves for the drafter's proofs: every position's latent, roped key and token key per layer (`cache`),
/// final normed hidden (`hidden[p]`, the head's input) and, per indexed layer, the selection at each position
/// (`sel[l][p]`, over `0 ..= p`; null where every key was read).
pub const State = struct { cache: Cache, hidden: [][]f64, sel: [][]?[]bool };

/// Every position's logits for `tokens` from position 0.
pub fn run(a: std.mem.Allocator, c: *const Config, w: *const Weights, tokens: []const u32, mut: Mutation) ![][]f64 {
    return runFull(a, c, w, tokens, mut, null);
}

/// `run`, its state into `st` (allocated in `a`).
pub fn runState(a: std.mem.Allocator, c: *const Config, w: *const Weights, tokens: []const u32, mut: Mutation, st: ?*State) ![][]f64 {
    return runFull(a, c, w, tokens, mut, st);
}

/// An Engram update the reference applies at the start of each Engram layer `l` (`Config.engram`, before its attention
/// HC, as the runner's `model.layer`), to position `p`'s streams (`[4 x hidden]`, stream-major): the Engram module's own
/// float64 reference (engram/gpu_test.zig `ProofEngram`).
pub const EngramRef = struct {
    ctx: *const anyopaque,
    apply: *const fn (ctx: *const anyopaque, l: usize, p: usize, streams: []f64) void,
};

/// `runState`, with no Engram.
pub fn runFull(a: std.mem.Allocator, c: *const Config, w: *const Weights, tokens: []const u32, mut: Mutation, st: ?*State) ![][]f64 {
    return runEngram(a, c, w, tokens, mut, st, null);
}

/// `runFull` with `eng` applied at the config's Engram layers (none: a config without them, or `eng` null).
pub fn runEngram(a: std.mem.Allocator, c: *const Config, w: *const Weights, tokens: []const u32, mut: Mutation, st: ?*State, eng: ?EngramRef) ![][]f64 {
    const n = c.num_hidden_layers;
    const hs = c.hidden_size;
    const lat = c.kv_lora_rank;
    const rp = c.qk_rope;
    var cache: Cache = .{ .c = try a.alloc([]f64, n), .kpe = try a.alloc([]f64, n), .tk = try a.alloc([]f64, n) };
    for (0..n) |l| {
        cache.c[l] = try a.alloc(f64, tokens.len * lat);
        cache.kpe[l] = try a.alloc(f64, tokens.len * rp);
        cache.tk[l] = try a.alloc(f64, tokens.len * c.idx_head_dim);
    }
    const out = try a.alloc([]f64, tokens.len);
    if (st) |sp| {
        sp.* = .{ .cache = cache, .hidden = try a.alloc([]f64, tokens.len), .sel = try a.alloc([]?[]bool, n) };
        for (sp.sel) |*sl| {
            sl.* = try a.alloc(?[]bool, tokens.len);
            @memset(sl.*, null);
        }
    }
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for (tokens, 0..) |tok, p| {
        _ = arena.reset(.retain_capacity);
        const t = arena.allocator();
        const streams = try t.alloc(f64, H4 * hs);
        for (0..H4) |i| @memcpy(streams[i * hs ..][0..hs], w.embed[tok * hs ..][0..hs]);
        for (w.layers, 0..) |*ly, l| {
            if (eng) |e| if (c.engram[l]) e.apply(e.ctx, l, p, streams);
            const am = try hcMix(t, c, &ly.attn_hc, streams);
            const x = try rmsNorm(t, am.y, ly.in_norm, c.rms_norm_eps);
            const q_resid = try rmsNorm(t, try matvec(t, ly.q_a, x), ly.q_a_norm, c.rms_norm_eps);
            const ckv = try matvec(t, ly.kv_a, x);
            @memcpy(cache.c[l][p * lat ..][0..lat], try rmsNorm(t, ckv[0..lat], ly.kv_a_norm, c.rms_norm_eps));
            const kpe = cache.kpe[l][p * rp ..][0..rp];
            @memcpy(kpe, ckv[lat .. lat + rp]);
            rope(kpe, @floatFromInt(p), c.thetaOf(@intCast(l)), mut);
            if (c.indexed[l]) @memcpy(cache.tk[l][p * c.idx_head_dim ..][0..c.idx_head_dim], try rmsNorm(t, try matvec(t, ly.itk, x), ly.itk_norm, c.rms_norm_eps));
            var sel: ?[]bool = null;
            const att = try attention(t, c, ly, &cache, l, x, q_resid, p, mut, &sel);
            if (st) |sp| if (sel) |sl| {
                sp.sel[l][p] = try a.dupe(bool, sl);
            };
            hcApply(streams, am.post, try rmsNorm(t, att, ly.post_proj_norm, c.rms_norm_eps));
            const mm = try hcMix(t, c, &ly.mlp_hc, streams);
            const xm = try rmsNorm(t, mm.y, ly.post_attn_norm, c.rms_norm_eps);
            const y = try mlp(t, c, ly, l, xm, mut);
            hcApply(streams, mm.post, try rmsNorm(t, y, if (c.dense_mlp[l]) ly.d_norm else ly.combine_norm, c.rms_norm_eps));
        }
        const h = try rmsNorm(t, try hcHead(t, c, &w.hc_head, streams), w.norm, c.rms_norm_eps);
        if (st) |sp| sp.hidden[p] = try a.dupe(f64, h);
        out[p] = try a.dupe(f64, try matvec(t, w.lm_head, h));
    }
    return out;
}

// ── the proof geometry ──

/// The proofs' config.json: an f32 pack, as it says (`torch_dtype`, the activation dtype the engine reads); 4 layers
/// (indexed with the dense MLP, sliding, indexed, sliding; MoE past layer 0), an indexer threshold of 12 keys (3 groups
/// of 4), a window of 6, a routed clamp that binds, no Engram.
pub const proof_config_json =
    \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","torch_dtype":"float32","text_config":{
    \\"vocab_size":260,"hidden_size":32,"num_hidden_layers":4,"rms_norm_eps":1e-05,"eos_token_id":256,
    \\"bos_token_id":257,"pad_token_id":258,"max_position_embeddings":4096,
    \\"layer_types":["deepseek_sparse_attention","sliding_attention","deepseek_sparse_attention","sliding_attention"],
    \\"swa_pattern":[0,1,0,1],"mlp_layer_types":["dense","sparse","sparse","sparse"],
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
    return configOf(proof_config_json);
}

/// The geometry a proof config.json parses to.
pub fn configOf(json: []const u8) Config {
    const kit = @import("mlx_serve");
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: kit.abi.plugin.Parsed = .{};
    const cfg = @import("../config.zig");
    if (!cfg.parse(&dir, kit.abi.plugin.Str.of(json), .{}, null, true, &p).isOk()) unreachable;
    defer cfg.freeParsed(&p);
    return cfg.of(&p).*;
}

/// 30 tokens: past the indexer's 12-key threshold by 18, past the window of 6.
pub const proof_tokens = [_]u32{ 257, 72, 101, 108, 108, 111, 44, 32, 119, 111, 114, 108, 100, 33, 32, 84, 104, 105, 115, 32, 105, 115, 32, 72, 121, 52, 46, 32, 79, 75 };

pub const Rng = struct {
    r: std.Random.DefaultPrng,
    pub fn vec(self: *Rng, a: std.mem.Allocator, n: usize, scale: f64, center: f64) ![]f64 {
        const v = try a.alloc(f64, n);
        for (v) |*x| x.* = center + scale * (self.r.random().float(f64) * 2 - 1);
        return v;
    }
};

/// Seeded weights at `c`'s geometry: projections uniform in +-1/sqrt(in) (x `gain`), norms near 1.
pub fn randomWeights(a: std.mem.Allocator, c: *const Config, seed: u64) !Weights {
    var rng: Rng = .{ .r = std.Random.DefaultPrng.init(seed) };
    const hs: usize = c.hidden_size;
    const P = struct {
        fn m(r: *Rng, al: std.mem.Allocator, out: usize, in: usize, gain: f64) ![]f64 {
            return r.vec(al, out * in, gain / @sqrt(@as(f64, @floatFromInt(in))), 0);
        }
        fn nrm(r: *Rng, al: std.mem.Allocator, n: usize) ![]f64 {
            return r.vec(al, n, 0.2, 1);
        }
        fn hc(r: *Rng, al: std.mem.Allocator, mixes: usize, h: usize, scales: usize) !Hc {
            return .{ .fn_ = try m(r, al, mixes, H4 * h, 1.5), .base = try r.vec(al, mixes, 0.5, 0), .scale = try r.vec(al, scales, 0.3, 1) };
        }
    };
    const layers = try a.alloc(Layer, c.num_hidden_layers);
    for (layers, 0..) |*ly, li| {
        const l: u32 = @intCast(li);
        const heads: usize = c.headsOf(l);
        const qk: usize = c.qkHead();
        const lat: usize = c.kv_lora_rank;
        const vh: usize = c.v_head;
        ly.* = .{
            .attn_hc = try P.hc(&rng, a, 2 * H4, hs, 2),
            .mlp_hc = try P.hc(&rng, a, 2 * H4, hs, 2),
            .in_norm = try P.nrm(&rng, a, hs),
            .post_attn_norm = try P.nrm(&rng, a, hs),
            .q_a = try P.m(&rng, a, c.q_lora_rank, hs, 1.5),
            .q_a_norm = try P.nrm(&rng, a, c.q_lora_rank),
            .q_b = try P.m(&rng, a, heads * qk, c.q_lora_rank, 2.5),
            .kv_a = try P.m(&rng, a, lat + c.qk_rope, hs, 1.5),
            .kv_a_norm = try P.nrm(&rng, a, lat),
            .kv_b = try P.m(&rng, a, heads * (c.qk_nope + vh), lat, 2.5),
            .gate = try P.m(&rng, a, heads * vh, hs, 1.5),
            .o = try P.m(&rng, a, hs, heads * vh, 1.5),
            .post_proj_norm = try P.nrm(&rng, a, hs),
            .sinks = try rng.vec(a, heads, 1.0, 0.5),
        };
        if (c.indexed[l]) {
            const hd: usize = c.idx_head_dim;
            ly.iq = try P.m(&rng, a, c.idx_heads * hd, c.q_lora_rank, 2);
            ly.ihw = try P.m(&rng, a, c.idx_heads, hs, 2);
            ly.itk = try P.m(&rng, a, hd, hs, 1.5);
            ly.itk_norm = try P.nrm(&rng, a, hd);
            ly.ikv = try P.m(&rng, a, hd, hd, 1.5);
            ly.ikg = try P.m(&rng, a, hd, hd, 3);
            ly.iape = try rng.vec(a, c.idx_ratio * hd, 1.0, 0);
            ly.ikey_norm = try P.nrm(&rng, a, hd);
        }
        if (c.dense_mlp[l]) {
            ly.d_gate = try P.m(&rng, a, c.intermediate_size, hs, 1.5);
            ly.d_up = try P.m(&rng, a, c.intermediate_size, hs, 1.5);
            ly.d_down = try P.m(&rng, a, hs, c.intermediate_size, 1.5);
            ly.d_norm = try P.nrm(&rng, a, hs);
        } else {
            const e_n: usize = c.num_experts;
            const rh: usize = c.routed_hidden;
            const mi: usize = c.moe_intermediate_size;
            ly.router = try P.m(&rng, a, e_n, hs, 2);
            ly.bias = try rng.vec(a, e_n, 0.1, 0);
            ly.down_r = try P.m(&rng, a, rh, hs, 1.5);
            ly.up_r = try P.m(&rng, a, hs, rh, 1.5);
            ly.e_gate = try P.m(&rng, a, e_n * mi, rh, 2);
            ly.e_up = try P.m(&rng, a, e_n * mi, rh, 2);
            ly.e_down = try P.m(&rng, a, e_n * rh, mi, 1.5);
            ly.sh_gate = try P.m(&rng, a, mi, hs, 1.5);
            ly.sh_up = try P.m(&rng, a, mi, hs, 1.5);
            ly.sh_down = try P.m(&rng, a, hs, mi, 1.5);
            ly.combine_norm = try P.nrm(&rng, a, hs);
        }
    }
    return .{
        .embed = try rng.vec(a, c.vocab_size * hs, 1.0, 0),
        .hc_head = try P.hc(&rng, a, H4, hs, 1),
        .norm = try P.nrm(&rng, a, hs),
        .lm_head = try P.m(&rng, a, c.vocab_size, hs, 3),
        .layers = layers,
    };
}

const Tensor = @import("mlx_serve").sdk.fixture.Tensor;

/// `w` as the pack's tensors (f32), every projection a dense `.weight`; kv_a padded by `kv_a_pad` rows as the pack's.
pub fn packTensors(a: std.mem.Allocator, c: *const Config, w: *const Weights) ![]const Tensor {
    var out: std.ArrayList(Tensor) = .empty;
    const hs: u64 = c.hidden_size;
    const T = struct {
        a: std.mem.Allocator,
        out: *std.ArrayList(Tensor),
        fn add(p: @This(), comptime fmt: []const u8, args: anytype, shape: []const u64, data: []const f64) !void {
            const f = try p.a.alloc(f32, data.len);
            for (f, data) |*d, x| d.* = @floatCast(x);
            try p.out.append(p.a, .{ .name = try std.fmt.allocPrint(p.a, fmt, args), .shape = try p.a.dupe(u64, shape), .data = f });
        }
        fn hc(p: @This(), comptime pre: []const u8, args: anytype, h: *const Hc, in: u64) !void {
            try p.add(pre ++ "_fn", args, &.{ h.base.len, in }, h.fn_);
            try p.add(pre ++ "_base", args, &.{h.base.len}, h.base);
            try p.add(pre ++ "_scale", args, &.{h.scale.len}, h.scale);
        }
    };
    const p: T = .{ .a = a, .out = &out };
    try p.add("model.embed_tokens.weight", .{}, &.{ c.vocab_size, hs }, w.embed);
    try p.hc("model.hc_head.hc_head", .{}, &w.hc_head, H4 * hs);
    try p.add("model.norm.weight", .{}, &.{hs}, w.norm);
    try p.add("lm_head.weight", .{}, &.{ c.vocab_size, hs }, w.lm_head);
    for (w.layers, 0..) |*ly, li| {
        const l: u32 = @intCast(li);
        const heads: u64 = c.headsOf(l);
        const lat: u64 = c.kv_lora_rank;
        const vh: u64 = c.v_head;
        const L = "model.layers.{d}.";
        try p.hc(L ++ "hc_attn_layer.hc_pre.hc", .{l}, &ly.attn_hc, H4 * hs);
        try p.hc(L ++ "hc_mlp_layer.hc_pre.hc", .{l}, &ly.mlp_hc, H4 * hs);
        try p.add(L ++ "input_layernorm.weight", .{l}, &.{hs}, ly.in_norm);
        try p.add(L ++ "post_attention_layernorm.weight", .{l}, &.{hs}, ly.post_attn_norm);
        const A = L ++ "self_attn.";
        try p.add(A ++ "q_a_proj.weight", .{l}, &.{ c.q_lora_rank, hs }, ly.q_a);
        try p.add(A ++ "q_a_layernorm.weight", .{l}, &.{c.q_lora_rank}, ly.q_a_norm);
        try p.add(A ++ "q_b_proj.weight", .{l}, &.{ heads * c.qkHead(), c.q_lora_rank }, ly.q_b);
        // kv_a padded as the pack stores it: the extra rows are noise the forward must not read
        const pad = try a.alloc(f64, ly.kv_a.len + kv_a_pad * hs);
        @memcpy(pad[0..ly.kv_a.len], ly.kv_a);
        for (pad[ly.kv_a.len..], 0..) |*x, i| x.* = 7.0 * @sin(@as(f64, @floatFromInt(i)));
        try p.add(A ++ "kv_a_proj_with_mqa.weight", .{l}, &.{ lat + c.qk_rope + kv_a_pad, hs }, pad);
        try p.add(A ++ "kv_a_layernorm.weight", .{l}, &.{lat}, ly.kv_a_norm);
        try p.add(A ++ "kv_b_proj.weight", .{l}, &.{ heads * (c.qk_nope + vh), lat }, ly.kv_b);
        try p.add(A ++ "linear_gate.weight", .{l}, &.{ heads * vh, hs }, ly.gate);
        try p.add(A ++ "o_proj.weight", .{l}, &.{ hs, heads * vh }, ly.o);
        try p.add(A ++ "post_proj_norm.weight", .{l}, &.{hs}, ly.post_proj_norm);
        try p.add(A ++ "learnable_sink_param", .{l}, &.{heads}, ly.sinks);
        if (c.indexed[l]) {
            const X = A ++ "compressed_indexer.";
            const hd: u64 = c.idx_head_dim;
            try p.add(X ++ "query_projection.weight", .{l}, &.{ c.idx_heads * hd, c.q_lora_rank }, ly.iq);
            try p.add(X ++ "head_weight_projection.weight", .{l}, &.{ c.idx_heads, hs }, ly.ihw);
            try p.add(X ++ "token_key_projection.weight", .{l}, &.{ hd, hs }, ly.itk);
            try p.add(X ++ "token_key_norm.weight", .{l}, &.{hd}, ly.itk_norm);
            try p.add(X ++ "key_value_projection.weight", .{l}, &.{ hd, hd }, ly.ikv);
            try p.add(X ++ "key_gate_projection.weight", .{l}, &.{ hd, hd }, ly.ikg);
            try p.add(X ++ "intra_group_ape", .{l}, &.{ c.idx_ratio, hd }, ly.iape);
            try p.add(X ++ "key_norm.weight", .{l}, &.{hd}, ly.ikey_norm);
        }
        const M = L ++ "mlp.";
        if (c.dense_mlp[l]) {
            try p.add(M ++ "gate_proj.weight", .{l}, &.{ c.intermediate_size, hs }, ly.d_gate);
            try p.add(M ++ "up_proj.weight", .{l}, &.{ c.intermediate_size, hs }, ly.d_up);
            try p.add(M ++ "down_proj.weight", .{l}, &.{ hs, c.intermediate_size }, ly.d_down);
            try p.add(M ++ "post_fc2_norm.weight", .{l}, &.{hs}, ly.d_norm);
        } else {
            const rh: u64 = c.routed_hidden;
            const mi: u64 = c.moe_intermediate_size;
            try p.add(M ++ "gate.weight", .{l}, &.{ c.num_experts, hs }, ly.router);
            try p.add(M ++ "gate.e_score_correction_bias", .{l}, &.{c.num_experts}, ly.bias);
            try p.add(M ++ "routed_expert_down_proj.weight", .{l}, &.{ rh, hs }, ly.down_r);
            try p.add(M ++ "routed_expert_up_proj.weight", .{l}, &.{ hs, rh }, ly.up_r);
            for (0..c.num_experts) |e| {
                try p.add(M ++ "experts.{d}.gate_proj.weight", .{ l, e }, &.{ mi, rh }, ly.e_gate[e * mi * rh ..][0 .. mi * rh]);
                try p.add(M ++ "experts.{d}.up_proj.weight", .{ l, e }, &.{ mi, rh }, ly.e_up[e * mi * rh ..][0 .. mi * rh]);
                try p.add(M ++ "experts.{d}.down_proj.weight", .{ l, e }, &.{ rh, mi }, ly.e_down[e * rh * mi ..][0 .. rh * mi]);
            }
            try p.add(M ++ "shared_experts.gate_proj.weight", .{l}, &.{ mi, hs }, ly.sh_gate);
            try p.add(M ++ "shared_experts.up_proj.weight", .{l}, &.{ mi, hs }, ly.sh_up);
            try p.add(M ++ "shared_experts.down_proj.weight", .{l}, &.{ hs, mi }, ly.sh_down);
            try p.add(M ++ "combine_output_norm.weight", .{l}, &.{hs}, ly.combine_norm);
        }
    }
    return out.toOwnedSlice(a);
}

// ── the reference's own checks (MLX-free) ──

fn maxGap(x: []const []f64, y: []const []f64) f64 {
    var m: f64 = 0;
    for (x, y) |rx, ry| for (rx, ry) |u, v| {
        m = @max(m, @abs(u - v));
    };
    return m;
}

/// The bar the GPU proofs hold the runner to (`gpu_tests.tol`); each planted defect must move the logits past ten times it.
pub const tol: f64 = 5e-4;

test "hy4f reference: the proof config parses to the proof geometry" {
    const c = proofConfig();
    try std.testing.expectEqual(@as(u32, 4), c.num_hidden_layers);
    try std.testing.expect(c.indexed[0] and !c.indexed[1] and c.indexed[2] and !c.indexed[3]);
    try std.testing.expect(c.dense_mlp[0] and !c.dense_mlp[1]);
    try std.testing.expectEqual(@as(u32, 12), c.candidate());
    try std.testing.expect(proof_tokens.len > c.candidate() + 4 * c.idx_ratio);
}

test "hy4f reference: one run is deterministic, finite, and the indexer selects past its threshold" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = proofConfig();
    const w = try randomWeights(a, &c, 7);
    const x = try run(a, &c, &w, &proof_tokens, .none);
    const y = try run(a, &c, &w, &proof_tokens, .none);
    try std.testing.expectEqual(@as(f64, 0), maxGap(x, y));
    for (x) |row| for (row) |v| try std.testing.expect(std.math.isFinite(v));
    // below the threshold every key is read: the logits there match the dense run
    const d = try run(a, &c, &w, &proof_tokens, .dense_past_threshold);
    try std.testing.expectEqual(@as(f64, 0), maxGap(x[0..c.candidate()], d[0..c.candidate()]));
}

test "hy4f reference: each planted defect moves the logits past ten times the bar" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = proofConfig();
    const w = try randomWeights(a, &c, 7);
    const base = try run(a, &c, &w, &proof_tokens, .none);
    inline for (@typeInfo(Mutation).@"enum".field_names) |name| {
        const mut = @field(Mutation, name);
        if (mut != .none) {
            const got = try run(a, &c, &w, &proof_tokens, mut);
            const gap = maxGap(base, got);
            if (gap <= 10 * tol) std.debug.print("hy4f reference: defect {s} moves the logits by {e} only\n", .{ name, gap });
            try std.testing.expect(gap > 10 * tol);
        }
    }
}
