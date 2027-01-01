//! Hy4-flash's forward on the kit's `Graph`, one slot at a time: the 4-stream hyper-connections (iHC), gated MLA with
//! one learned sink per head run absorbed on the latent cache, the compressed indexer past `candidate` keys, the 512-key sliding layers, the latent MoE and the head. References: exllamav3 `hy_v4_flash` (the parity oracle) and
//! transformers `modeling_hy_v4_flash.py`; `reference.zig` is its float64 copy.
//! Numerics: the streams, the hyper-connections, attention scores and softmax, the router and the indexer in f32; the
//! projections' inputs in the activation dtype (`Model.act`), as exllamav3 hands them fp16.
//! copied_from: CommunityServe/plugins plugins/inkling2/src/model.zig (the layer loop's scopes and evals,
//! `attendPieces`' query blocking, the dense experts, the head's tail rows); mlx-serve
//! src/plugins/glm5_next/glm5_next.zig@c60de411 `collapseOps` / `expandOps` (the iHC mix and residual, trimmed to the
//! 8 mixes Hy4 has: no Sinkhorn, `post` scaled by `hc_magnitude` + eps). The indexer is written from exllamav3's
//! `_indexer_groups` (own group always recalled, groups >= own masked, the top `group_topk - 1` complete groups,
//! fp32 pooling); its selection runs as a token mask on the attention scores. `Config.idx_cache` keeps the pooled
//! group keys in the slot's cache instead of pooling every group on every forward (`cachedGroupKeys`);
//! `Model.idx_kernels` runs the selection's top-k and expansion in GLM's kernels
//! (`selectKernels`, `idx_sel.zig`).
//! `Model.hc_fused` runs the hyper-connections on `hc.zig`'s kernels (`slotFused`).
//! `Model.kvb_mix` runs decode's and verify's absorb and un-absorb on kv_b as stored, `Model.kvb_pf`
//! a prompt chunk's, its absorb and the query's concat in one launch (`kvbMatmul`, `kvbQuery`,
//! `kvb_mix.zig`).
//! `Config.gate_fused` runs an attention layer's output gate at a prompt's rows in its EXL3 linear's
//! finish (`gate_fused.zig`).
//! `Config.swiglu_fused` runs the shared expert's and the dense MLP's SwiGLU at a prompt's rows in
//! its EXL3 up linear's finish (`swiglu_fused.zig`).
//! `Config.qb_rope_fused` runs an attention layer's q_b at a prompt's rows with its rope in its
//! EXL3 linear's finish (`qb_rope.zig`).
//! `Config.router_nax` keeps each MoE router fp16 as stored, its logits in the kernel MLX runs
//! for the f32 copy with the fp16 widened in registers, bit for bit (`routerLogits`, `router_nax.zig`).
//! `Config.addnorm_fused` runs the add of the routed experts' up and the MLP post-norm in the
//! shared expert's down's finish at a prompt's rows (`norm_fused.zig`).
//! `Config.qnorm_fused` runs the q norm and q_b's prepare in q_a's finish at a prompt's rows,
//! q_b reading the prepared rows (`norm_fused.zig`, `qProj`).
//! `Config.kvnorm_fused` runs the kv norm and k_pe's rope in kv_a's finish at a prompt's rows
//! (`norm_fused.zig`, `kvProj`).
//! `Config.down_prep_fused` (with `Config.swiglu_fused`) has the shared expert's SwiGLU finish
//! write the down linear's prepared rows at a prompt's rows, the down reading them (`norm_fused.zig`, `downOf`,
//! `downPrepAt`).
//! `Config.gate_prep_fused` (with `Config.gate_fused`) has the gate's finish write o_proj's
//! prepared rows at a prompt's rows, o_proj reading them by `linear`'s prefill tail with pg2 (`norm_fused.zig`).
//! Every one of these is on in the plugin's configuration (`config.Options.served`); off, the composed MLX ops run,
//! which each is proved against.

const std = @import("std");
const kit = @import("mlx_serve");
const AffineKv = @import("affine_kv.zig").Affine;
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const moe = kit.bases.blocks.moe;
const router_kernel = kit.blocks.moe.router_kernel;
const config_mod = @import("../config.zig");
const Config = config_mod.Config;
const bill_kit = @import("bill_kit.zig");
const dump = @import("dump.zig");
const engram = @import("engram_hook.zig");
const pf_reuse = @import("pf_reuse.zig");
const idx_sel = @import("idx_sel.zig");
const hc_mod = @import("hc.zig");
const sparse_sk = @import("sparse_sk.zig");
const vattn = @import("vattn.zig");
const kvb_mix = @import("kvb_mix.zig");
const router_nax = @import("router_nax.zig");
const small_gemv = @import("small_gemv.zig");
const gate_fused = @import("gate_fused.zig");
const swiglu_fused = @import("swiglu_fused.zig");
const qb_rope = @import("qb_rope.zig");
const norm_fused = @import("norm_fused.zig");
const t3 = @import("turboexl3");

pub const Array = ops.Array;
pub const Graph = ops.Graph;
pub const Dtype = ops.Dtype;
/// The SDK's projection: dense `[in, out]`, or one an outside quant plugin runs (`ext`).
pub const Linear = @FieldType(moe.Moe.Weights, "router");

const gpa = std.heap.c_allocator;
const H4: c_int = config_mod.hc_streams;
const neg_big: f32 = -1e30;

/// One hyper-connection site's f32 tensors: `fn_t` `[4 x hidden, mixes]` (the stored `[mixes, 4 x hidden]`
/// transposed), `base` `[mixes]`, `scale` `[2]` (a site: pre, post) or `[1]` (the head); `fn_rows` the stored
/// `[mixes, 4 x hidden]` itself, loaded for the fused path only.
pub const Hc = struct { fn_t: Array, base: Array, scale: Array, fn_rows: Array = .{ .ctx = null } };

/// An indexed layer's compressed indexer, every weight f32, each projection `[in, out]`.
pub const Indexer = struct {
    q: Array, // [q_lora, idx_heads x idx_dim]
    hw: Array, // [hidden, idx_heads]
    tk: Array, // [hidden, idx_dim]
    tk_norm: Array,
    kv: Array, // [idx_dim, idx_dim]
    kg: Array,
    ape: Array, // [ratio, idx_dim]
    key_norm: Array,
    /// The query projection as stored, bf16 or fp16 `[idx_heads x idx_dim, q_lora]`, kept under `Config.idx_qbf16` (else
    /// empty).
    q16: Array = .{},
};

pub const Attn = struct {
    q_a: Linear,
    q_a_norm: Array,
    q_b: Linear,
    kv_a: Linear,
    kv_a_norm: Array,
    /// kv_b's k rows per head `[1, H, nope, kv_lora]` and its v rows transposed `[1, H, kv_lora, v]`, as stored (fp16 in a
    /// pack); the forward computes in f32.
    wk: Array,
    wv_t: Array,
    gate: Linear,
    o: Linear,
    post_norm: Array,
    /// f32 `[1, H, 1, 1]`.
    sinks: Array,
    indexer: ?Indexer = null,
};

/// Routed experts held dense (`[E, out, in]` f32 each): the fixture's.
pub const DenseExperts = struct { gate: Array, up: Array, down: Array };

pub const Moe = struct {
    /// f32 `[hidden, E]` (`routerLogits`); under `Config.router_nax` fp16
    /// `[hidden, E]` (the stored router transposed, no f32 copy: `router_nax.loadWeight`; a layer it does not take keeps
    /// the f32). `bias` f32 `[E]`.
    router: Array,
    bias: Array,
    down_r: Linear,
    up_r: Linear,
    /// The quant plugin's experts (`kit.bases.blocks.moe`'s format banks), or dense ones.
    experts: moe.Moe.Weights,
    dense: ?DenseExperts = null,
    sh_gate: Linear,
    sh_up: Linear,
    sh_down: Linear,
    post_norm: Array,
};

pub const Dense = struct { gate: Linear, up: Linear, down: Linear, post_norm: Array };

pub const Mlp = union(enum) { dense: Dense, moe: Moe };

pub const Layer = struct {
    indexed: bool,
    heads: u32,
    theta: f32,
    attn_hc: Hc,
    mlp_hc: Hc,
    in_norm: Array,
    post_attn_norm: Array,
    attn: Attn,
    mlp: Mlp,
};

pub const Model = struct {
    cfg: Config,
    s: ops.Stream,
    /// The projections' input dtype (bf16 for a pack, f32 for the proofs).
    act: Dtype,
    /// `[V, H]` as stored.
    embed: Array,
    embed_quant: ?Linear = null,
    hc_head: Hc,
    norm: Array,
    head: Linear,
    fast_head: Array = .{},
    layers: []Layer,
    /// One attention piece's score bytes (the proofs set it small to cut a prompt into many pieces).
    attn_piece_bytes: u64 = config_mod.attn_piece_bytes,
    /// The hyper-connections on `hc.zig`'s kernels.
    hc_fused: bool = false,
    /// Attention reads only the keys each query may see (`attendSparse`).
    attn_sparse: bool = false,
    /// The sparse path's query block on the sliding band and the causal prefix.
    sparse_rows: c_int = @intCast(config_mod.sparse_rows),
    /// With `attn_sparse`, the prompt route on one kernel per layer
    /// kind (`sparse_sk`: f32 q, keys and P on the tensor units as MLX's f32 matmuls run there under TF32) where the
    /// device, MLX's TF32 setting and the geometry allow; off: the f32 MLX ops route only.
    sparse_sk: bool = false,
    /// (`Config.sk_occ`; exact: the base kernel's words) with `sparse_sk`, the layout its
    /// prompt kernel runs in (`sparse_sk.Occ`).
    sk_occ: sparse_sk.Occ = .{},
    /// A defect planted in the `sk_occ` layout by its red checks (tests only).
    sk_occ_fault: sparse_sk.OccFault = .none,
    /// A planted fault for the sparse path's red checks (tests only).
    sparse_fault: SparseFault = .none,
    /// (Exact) with `attn_sparse`, a decode or verify forward's core (1 to
    /// `vattn.max_rows` rows) runs its scale, mask, sink and softmax in one launch between MLX's two matmuls
    /// (`vattn.probs`: the composed ops' words): the sliding band on a full window (`foldedCoreWindow`) and the
    /// indexer's gathered rows (`gatherCoreSelOn`).
    verify_attn: bool = false,
    /// A planted fault in `vattn`'s launch for its red checks (tests only).
    vattn_fault: vattn.Fault = .none,
    /// With `pf_host`, a decode or verify forward's indexer
    /// query side in one launch (`verifyLogits`: the composed ops' words).
    verify_idx: bool = false,
    /// A planted fault in `vattn.qprep` for its red checks (tests only).
    vidx_fault: vattn.QFault = .none,
    /// A planted fault in `Config.idx_s2`'s score launch for its red checks (tests only).
    s2_fault: idx_sel.S2Fault = .none,
    /// A planted fault in `Config.idx_qbf16`'s projection for its red checks (tests only).
    qbf16_fault: idx_sel.QFault = .none,
    /// With `verify_attn`, the gathered core's score and PV
    /// matmuls on the indexer's cache rows in place (`gatherCoreSelOn`: MLX's NAX GEMM with only B's load changed).
    verify_gemm: bool = false,
    /// A planted fault in the gathered GEMMs for their red checks (tests only).
    vgemm_fault: vattn.GemmFault = .none,
    /// The fewest groups `cachedGroupKeys` pools in one call (the proofs set it small so that the fixture's few groups
    /// still keep some).
    idx_pool_groups: c_int = pool_min_groups,
    /// The selection's top-k and expansion in one launch (the same tokens); off, the composed selection.
    idx_kernels: bool = false,
    /// A planted fault in the kernels' selection (tests only).
    idx_fault: idx_sel.Fault = .none,
    /// (Exact) the gathered selection (`selectRows`) by the indexer's logits in one
    /// pass (`idx_sel.headSum`) and the top-k launch (`idx_sel.topk`), its pieces handed to the GPU `Switches.sel_depth`
    /// (default 1) ahead of the host's wait (`selectRows`).
    pf_host: bool = false,
    /// The absorb (`q_nope x W_uk`) and un-absorb (`o_lat x W_uv`) read kv_b's halves
    /// as stored (fp16) in the kernel, f32 activations and accumulation (`kvb_mix.matmul`: the f32 path's values bit for
    /// bit); off: f32 matmuls on an f32 cast of kv_b made every forward.
    kvb_mix: bool = false,
    rowwise_verify: bool = false,
    /// The same past `kvb_mix.verify_max_rows` rows (prompt chunks), the absorb writing
    /// the attention's query whole (`kvb_mix.absorbCat`).
    kvb_pf: bool = false,
    /// (With `hc_fused`, exact) a site's hyper-connection in one dispatch
    /// (`hc.onepass`: the pending expand, mixes, gates, collapse and input norm) on prompt forwards of
    /// `hc.mixes_min_rows` rows and up (`hc.onepassExact`: the composed words there), the expand left to the next site;
    /// shorter prompts and the decode and verify windows keep the composed path.
    hc_onepass: bool = false,
};

/// The sparse path's planted faults: no sink in the softmax, a window one key wider, the own group dropped.
pub const SparseFault = enum { none, no_sink, window_plus_one, no_own_group };

/// `x @ w` with kv_b's half `w`: on kv_b as stored in f32 (`Model.kvb_mix` for decode and verify rows, `Model.kvb_pf` for
/// prompt chunks, where `kvb_mix.matmul` serves: the next form's bits), or in f32 on `w` cast up.
fn kvbMatmul(m: *const Model, g: *Graph, x: Array, w: Array) !Array {
    if (m.kvb_mix or m.kvb_pf) if (try kvb_mix.matmul(g, x, w, kvbSwitches(m))) |y| return y;
    return g.matmul(x, try f32s(g, w));
}

/// The kv_b options: `Model.kvb_mix`, `Model.kvb_pf`, `Config.kvb_tile` (the prompt chunks' launches
/// on `kvb_mix`'s tile kernel, the same words) and `Config.kvb_occ` (the un-absorb's launches in that
/// kernel's 32-bit offset variant, `tile_occ`, the same words).
fn kvbSwitches(m: *const Model) kvb_mix.Switches {
    return .{ .mix = m.kvb_mix, .pf = m.kvb_pf, .tile = m.cfg.kvb_tile, .tile_occ = m.cfg.kvb_occ, .half = m.cfg.pf_kvb_half, .bf16 = m.cfg.bf16_kvb, .rowwise = m.rowwise_verify };
}

/// The absorbed attention's query `[1, H, S, kv_lora + rope]`: the nope part through kv_b's k half beside the roped
/// part; a prompt chunk's in one launch under `Model.kvb_pf` (`kvb_mix.absorbCat`, the same values).
fn kvbQuery(m: *const Model, g: *Graph, q_nope: Array, q_pe: Array, wk: Array) !Array {
    if (m.kvb_pf) if (try kvb_mix.absorbCat(g, q_nope, wk, q_pe, kvbSwitches(m))) |q| return q;
    return g.concat(&.{ try kvbMatmul(m, g, q_nope, wk), q_pe }, 3);
}

/// The un-absorb `o_lat x W_uv` `[1, H, S, v]` as `kvbMatmul` computes it, and where kv_b's kernel served it, the rows it
/// wrote (`kvb_mix.matmulRows`: `[1, S, H, v]` row-major, of which `o` is the transposed view), which `Config.gate_fused`'s
/// gate finish reads where they lie.
const Unabsorbed = struct { o: Array, rows: ?Array = null };

fn kvbUnabsorb(m: *const Model, g: *Graph, x: Array, w: Array) !Unabsorbed {
    if (m.kvb_mix or m.kvb_pf) if (try kvb_mix.matmulRows(g, x, w, kvbSwitches(m))) |r| return .{ .o = try g.transpose(r, &.{ 0, 2, 1, 3 }), .rows = r };
    return .{ .o = try kvbMatmul(m, g, x, w) };
}

// ── helpers ──

pub fn f32s(g: *Graph, x: Array) !Array {
    return castTo(g, x, .float32);
}

fn castTo(g: *Graph, x: Array, dt: Dtype) !Array {
    return if (ops.dtype(x) == dt) x else g.astype(x, dt);
}

fn proj(g: *Graph, l: *const Linear, x: Array) !Array {
    return f32s(g, try l.forward(g, x));
}

/// RMSNorm over the last axis in f32 with an f32 weight.
pub fn norm(g: *Graph, x: Array, w: Array, eps: f32) !Array {
    return g.rmsNorm(try f32s(g, x), w, eps);
}

/// GPT-J (interleaved pairs) rope over the last axis of `x` `[..., rows, dims]`, row `i` at position
/// `scale * (offset + i)`.
pub fn ropeGptj(g: *Graph, x: Array, base: f32, scale: f32, offset: c_int) !Array {
    const d = ops.shape(x)[ops.shape(x).len - 1];
    return g.call(mlx.mlx_fast_rope, .{ x, d, true, mlx.mlx_optional_float.some(base), scale, offset, Array{} });
}

fn iota(g: *Graph, start: c_int, n: c_int) !Array {
    return g.arange(@floatFromInt(start), @floatFromInt(start + n), 1, .int32);
}

// ── hyper-connections ──

pub const Mixed = struct { y: Array, post: Array };

/// A site's collapse: the f32 streams `[1, S, 4, H]` RMS-scaled and mixed into 8 weights, `pre` collapsing the streams
/// into the sublayer input `y` `[1, S, H]`, `post` `[1, S, 4]` weighting its output back (`HyV4HyperConnection`).
pub fn hcMix(c: *const Config, g: *Graph, hc: *const Hc, streams: Array) !Mixed {
    const sh = ops.shape(streams);
    const s = sh[1];
    const hs = sh[3];
    const flat = try g.reshape(streams, &.{ 1, s, H4 * hs });
    const r = try g.rsqrt(try g.addScalar(try g.mean(try g.square(flat), -1, true), c.rms_norm_eps));
    const mix = try g.mul(try g.matmul(flat, hc.fn_t), r);
    const pre_z = try g.add(try g.mul(try g.sliceAxis(mix, 2, 0, H4), try g.sliceAxis(hc.scale, 0, 0, 1)), try g.sliceAxis(hc.base, 0, 0, H4));
    const post_z = try g.add(try g.mul(try g.sliceAxis(mix, 2, H4, 2 * H4), try g.sliceAxis(hc.scale, 0, 1, 2)), try g.sliceAxis(hc.base, 0, H4, 2 * H4));
    const pre = try g.addScalar(try g.sigmoid(pre_z), c.hc_eps);
    const post = try g.addScalar(try g.mulScalar(try g.sigmoid(post_z), c.hc_magnitude), c.hc_eps);
    const y = try g.sum(try g.mul(try g.reshape(pre, &.{ 1, s, H4, 1 }), streams), 2, false);
    return .{ .y = y, .post = post };
}

/// The residual: `streams + post * y` per stream.
pub fn hcApply(g: *Graph, streams: Array, post: Array, y: Array) !Array {
    const sh = ops.shape(streams);
    return g.add(streams, try g.mul(try g.reshape(post, &.{ 1, sh[1], H4, 1 }), try g.reshape(y, &.{ 1, sh[1], 1, sh[3] })));
}

/// `hc_head`: the streams collapsed by `pre` alone (`HYV4FlashHyperHead`), `[1, S, H]` f32.
pub fn hcHead(c: *const Config, g: *Graph, hc: *const Hc, streams: Array) !Array {
    const sh = ops.shape(streams);
    const s = sh[1];
    const flat = try g.reshape(streams, &.{ 1, s, H4 * sh[3] });
    const r = try g.rsqrt(try g.addScalar(try g.mean(try g.square(flat), -1, true), c.rms_norm_eps));
    const mix = try g.mul(try g.matmul(flat, hc.fn_t), r);
    const pre = try g.addScalar(try g.sigmoid(try g.add(try g.mul(mix, hc.scale), hc.base)), c.hc_eps);
    return g.sum(try g.mul(try g.reshape(pre, &.{ 1, s, H4, 1 }), streams), 2, false);
}

// ── the indexer ──

/// The complete groups' keys from the cached token keys `tks` `[T, idx_dim]` f32: gated pooling over each group's
/// `ratio` slots in f32, `key_norm`, the last `rope` dims roped at the group's first position. `[G, idx_dim]`.
pub fn groupKeys(c: *const Config, g: *Graph, ix: *const Indexer, tks: Array) !Array {
    const r: c_int = @intCast(c.idx_ratio);
    const groups = @divTrunc(ops.shape(tks)[0], r);
    return groupKeysAt(c, g, ix, try g.sliceAxis(tks, 0, 0, groups * r), 0);
}

/// `groupKeys` of the token keys `rows` `[n x ratio, idx_dim]`, groups `g0 .. g0 + n` of the sequence. `[n, idx_dim]`.
pub fn groupKeysAt(c: *const Config, g: *Graph, ix: *const Indexer, rows: Array, g0: c_int) !Array {
    const r: c_int = @intCast(c.idx_ratio);
    const hd: c_int = @intCast(c.idx_head_dim);
    const rope: c_int = @intCast(c.qk_rope);
    const groups = @divTrunc(ops.shape(rows)[0], r);
    const grouped = try g.reshape(rows, &.{ groups, r, hd });
    const vals = try g.matmul(grouped, ix.kv);
    const gates = try g.add(try g.matmul(grouped, ix.kg), ix.ape);
    const pooled = try g.sum(try g.mul(vals, try g.softmax(gates, 1, true)), 1, false);
    const key = try g.rmsNorm(pooled, ix.key_norm, c.rms_norm_eps);
    const kr = try ropeGptj(g, try g.reshape(try g.sliceAxis(key, 1, hd - rope, hd), &.{ 1, groups, rope }), c.theta_indexed, @floatFromInt(r), g0);
    return g.concat(&.{ try g.sliceAxis(key, 1, 0, hd - rope), try g.reshape(kr, &.{ groups, rope }) }, 1);
}

/// The fewest groups `cachedGroupKeys` pools in one call (`Model.idx_pool_groups`; fewer only where the sequence has
/// fewer): 64 groups are 256 rows. Whatever it is set to, a call pools more than `idx_dim / ratio` groups: at or below
/// `idx_dim` rows MLX runs an f32 matmul with K = `idx_dim` (128) as split-K when TF32 is off, which sums in another
/// order than the regular kernel a whole-context `groupKeys` runs.
pub const pool_min_groups: c_int = 64;

/// `groupKeys` with the pooled keys kept in the slot's cache (`Config.idx_cache`): layer `l`'s `.ssm` state, f32
/// `[G, idx_dim]`. A group's key depends on its `ratio` token keys alone, so the cached groups wholly before this
/// forward's first row `p0` still hold; groups past that (a verify's rejected drafts, a state left ahead of a
/// truncated or restored cache) are dropped. Where a group completes, the last `min_groups` or more groups are
/// pooled afresh from the cache's token keys `tks` `[T, idx_dim]` by `groupKeysAt` (the same ops, dtype and order as
/// `groupKeys`, so the keys are bit-identical to it) and the state replaced; otherwise the state is returned as held.
/// `kv_start` is the view's first position: the keys must start at 0. `min_groups`: `Model.idx_pool_groups`.
pub fn cachedGroupKeys(c: *const Config, g: *Graph, ix: *const Indexer, cops: *const abi.CacheOps, cache: abi.Handle, l: u32, tks: Array, kv_start: c_int, p0: c_int, min_groups: c_int) !Array {
    return cachedGroupKeysView(c, g, ix, cops, cache, l, tks, kv_start, p0, min_groups, null);
}

fn cachedGroupKeysView(c: *const Config, g: *Graph, ix: *const Indexer, cops: *const abi.CacheOps, cache: abi.Handle, l: u32, tks: Array, kv_start: c_int, p0: c_int, min_groups: c_int, packed_kv: ?AffineKv) !Array {
    if (kv_start != 0) return error.Hy4fIdxCacheKeysNotFromZero;
    const r: c_int = @intCast(c.idx_ratio);
    const hd: c_int = @intCast(c.idx_head_dim);
    const groups = @divTrunc(ops.shape(tks)[0], r);
    const st: Array = .{ .ctx = cops.state(cache, l, .ssm).ctx };
    var have: c_int = 0;
    if (st.ctx != null) {
        const sh = ops.shape(st);
        if (sh.len != 2 or sh[1] != hd or ops.dtype(st) != .float32) return error.Hy4fIdxCacheStateShape;
        have = sh[0];
    }
    const valid = @min(have, @divTrunc(p0, r));
    var keys: Array = undefined;
    if (valid == groups) {
        if (have == groups) return st;
        keys = try g.sliceAxis(st, 0, 0, groups);
    } else {
        const lo: c_int = @max(0, @min(valid, groups - @max(min_groups, @divTrunc(hd, r) + 1)));
        const rows = try f32s(g, if (packed_kv) |a| try a.indexRows(g, lo * r, groups * r) else try g.sliceAxis(tks, 0, lo * r, groups * r));
        // `Config.idx_poolf`: the re-pool and the concat in one launch (the same words), where it serves
        const pooled = if (c.idx_poolf) try idx_sel.poolKeys(g, if (lo > 0) st else null, lo, rows, ix.kv, ix.kg, ix.ape, ix.key_norm, c.rms_norm_eps, c.theta_indexed, r, @intCast(c.qk_rope)) else null;
        keys = pooled orelse blk: {
            const fresh = try groupKeysAt(c, g, ix, rows, lo);
            break :blk if (lo == 0) fresh else try g.concat(&.{ try g.sliceAxis(st, 0, 0, lo), fresh }, 0);
        };
    }
    if (!cops.set_state(cache, l, .ssm, .{ .ctx = keys.ctx }).isOk()) return error.CacheStateRefused;
    return keys;
}

/// `cachedGroupKeys`' keys under `Config.idx_pooli`: `keys` the first G rows (the complete groups) of `all`, the kept
/// buffer itself, which the selection's score launch reads whole (`idx_sel.s2LogitsOn`).
pub const GroupKeys = struct { keys: Array, all: ?Array = null };

/// Tests only: a planted extra reference on the kept buffer before its update, so MLX cannot donate it (the slice
/// update then copies it whole: the donation-identity check's red).
pub var pooli_hold_fault: bool = false;
var pooli_held: mlx.mlx_array = .{ .ctx = null };
/// The in-place updates since the load (tests read them).
pub var pooli_updates: u64 = 0;
/// Tests only: the written-groups guard off (the red check's planted fault: every row before `p0` taken as written).
pub var pooli_guard_off: bool = false;
var said_pooli = false;

/// The groups written into each kept buffer (`cachedGroupKeysInPlace`'s guard), by cache and layer: the buffer's data
/// address once seen evaluated (a donated update keeps it), else the handle the cache returned after the update (the
/// next forward's state before its first eval). A state that matches neither (a restore, an engine's copy, an update
/// MLX copied, a new cache) counts as written to none: every group re-pooled.
const PooliKey = struct { cache: usize, layer: u32 };
const PooliEntry = struct { addr: usize, ctx: usize, written: c_int };
var pooli_written: std.AutoHashMapUnmanaged(PooliKey, PooliEntry) = .empty;

fn ptrWord(p: ?*anyopaque) usize {
    return if (p) |q| @intFromPtr(q) else 0;
}

/// An evaluated f32 array's data address, 0 where it is not evaluated yet.
fn dataAddr(x: Array) usize {
    var done = false;
    _ = mlx._mlx_array_is_available(&done, x);
    if (!done) return 0;
    return if (mlx.mlx_array_data_float32(x)) |d| @intFromPtr(d) else 0;
}

/// The groups the kept buffer `st` holds as written (`pooli_written`), 0 where it is not known (tests read it).
pub fn pooliWritten(cache: abi.Handle, l: u32, st: Array) c_int {
    const e = pooli_written.getPtr(.{ .cache = ptrWord(cache), .layer = l }) orelse return 0;
    const addr = dataAddr(st);
    if (addr != 0 and addr == e.addr) return e.written;
    if (ptrWord(st.ctx) == e.ctx) {
        // the state this layer's last update left (not yet seen evaluated): its address from now on
        if (addr != 0) e.addr = addr;
        return e.written;
    }
    return 0;
}

/// Tests only: the planted reference dropped.
pub fn pooliReleaseHeld() void {
    if (pooli_held.ctx != null) _ = mlx.mlx_array_free(pooli_held);
    pooli_held = .{ .ctx = null };
}

/// `cachedGroupKeys` in place (`Config.idx_pooli`, `Config.idx_pooli`): layer `l`'s `.ssm` state is a buffer f32
/// `[capacity, idx_dim]` whose first rows are the kept group keys; where a group completes, only the re-pooled groups
/// (`cachedGroupKeys`' rows from `lo`, by `idx_sel.poolFresh` under `Config.idx_poolf`, else `groupKeysAt`: the same
/// words) are written into it by MLX's slice update, which takes the buffer over (donation: its only reference is the
/// update's, the cache's replaced) instead of copying it. The groups wholly before this forward's first row `p0` hold as
/// in `cachedGroupKeys`; rows past them (a verify's rejected drafts, a state ahead of a truncated or restored cache) are
/// written over when their groups complete again and never read before (the keys are the first G rows). The groups
/// before `p0` are taken only as far as this buffer is known to hold them written (`pooliWritten`: the served state's
/// row count, kept host-side by cache and layer; a state the plugin did not leave counts as none), so a restore or an
/// engine's copy re-pools. The buffer holds at least G rows (`growGroupKeys` grows it before the forward's graph, never
/// inside it); a new one (the first forward past the threshold, a grown one) re-pools every group.
pub fn cachedGroupKeysInPlace(c: *const Config, g: *Graph, ix: *const Indexer, cops: *const abi.CacheOps, cache: abi.Handle, l: u32, tks: Array, kv_start: c_int, p0: c_int, min_groups: c_int) !GroupKeys {
    return cachedGroupKeysInPlaceView(c, g, ix, cops, cache, l, tks, kv_start, p0, min_groups, null);
}

fn cachedGroupKeysInPlaceView(c: *const Config, g: *Graph, ix: *const Indexer, cops: *const abi.CacheOps, cache: abi.Handle, l: u32, tks: Array, kv_start: c_int, p0: c_int, min_groups: c_int, packed_kv: ?AffineKv) !GroupKeys {
    if (kv_start != 0) return error.Hy4fIdxCacheKeysNotFromZero;
    const r: c_int = @intCast(c.idx_ratio);
    const hd: c_int = @intCast(c.idx_head_dim);
    const groups = @divTrunc(ops.shape(tks)[0], r);
    const buf: Array = .{ .ctx = cops.state(cache, l, .ssm).ctx };
    var cap: c_int = 0;
    if (buf.ctx != null) {
        const sh = ops.shape(buf);
        if (sh.len != 2 or sh[1] != hd or ops.dtype(buf) != .float32) return error.Hy4fIdxCacheStateShape;
        cap = sh[0];
    }
    // the groups before `p0`, as far as this buffer is known to hold them written (the served state's row count)
    const written = if (buf.ctx != null) (if (pooli_guard_off) cap else pooliWritten(cache, l, buf)) else 0;
    const valid = @min(@min(cap, written), @divTrunc(p0, r));
    if (cap < groups) return error.Hy4fIdxKeysNotGrown;
    if (valid >= groups) return .{ .keys = try g.sliceAxis(buf, 0, 0, groups), .all = buf };
    // the address a donated update keeps (0: a new buffer, or one not evaluated yet)
    const in_addr: usize = if (buf.ctx != null and cap >= groups) dataAddr(buf) else 0;
    const lo: c_int = @max(0, @min(valid, groups - @max(min_groups, @divTrunc(hd, r) + 1)));
    const rows = try f32s(g, if (packed_kv) |a| try a.indexRows(g, lo * r, groups * r) else try g.sliceAxis(tks, 0, lo * r, groups * r));
    const pooled = if (c.idx_poolf) try idx_sel.poolFresh(g, lo, rows, ix.kv, ix.kg, ix.ape, ix.key_norm, c.rms_norm_eps, c.theta_indexed, r, @intCast(c.qk_rope)) else null;
    const fresh = pooled orelse try groupKeysAt(c, g, ix, rows, lo);
    if (pooli_hold_fault) {
        pooliReleaseHeld();
        pooli_held = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&pooli_held, buf);
    }
    const upd = try g.sliceUpdate(buf, fresh, &.{ lo, 0 }, &.{ groups, hd });
    if (!cops.set_state(cache, l, .ssm, .{ .ctx = upd.ctx }).isOk()) return error.CacheStateRefused;
    try pooli_written.put(gpa, .{ .cache = ptrWord(cache), .layer = l }, .{ .addr = in_addr, .ctx = ptrWord(cops.state(cache, l, .ssm).ctx), .written = groups });
    pooli_updates += 1;
    if (!said_pooli) {
        said_pooli = true;
        kit.log.info("hy4f: the kept group keys written in place engaged ({d} groups afresh at {d} of {d} in a buffer of {d})\n", .{ groups - lo, lo, groups, ops.shape(upd)[0] });
    }
    return .{ .keys = try g.sliceAxis(upd, 0, 0, groups), .all = upd };
}

/// The step before a forward whose keys end at `end` (`slot`): each indexed layer's kept group keys' buffer
/// (`Config.idx_pooli`) grown to the block rule at the forward's groups (`bill_kit.blockStoreRows`, the rows the
/// bill prices: `config.groupKeysBytes`) where it holds fewer, each new buffer evaluated before the next, so no buffer
/// grows inside the forward's graph. A new buffer is written to none (`pooliWritten`): the forward re-pools every group
/// into it. Nothing at or below the threshold, where the forward drops the keys.
pub fn growGroupKeys(c: *const Config, s: ops.Stream, cops: *const abi.CacheOps, cache: abi.Handle, end: u32) !void {
    if (!c.idx_cache or !c.idx_pooli or end <= c.candidate()) return;
    for (c.indexed[0..c.num_hidden_layers], 0..) |ix, li| if (ix) try growGroupKeysLayer(c, s, cops, cache, @intCast(li), end);
}

/// `growGroupKeys` on indexed layer `l`. A state of another shape is left to the forward, which refuses it by name.
pub fn growGroupKeysLayer(c: *const Config, s: ops.Stream, cops: *const abi.CacheOps, cache: abi.Handle, l: u32, end: u32) !void {
    const hd: c_int = @intCast(c.idx_head_dim);
    const rows: c_int = @intCast(bill_kit.blockStoreRows(end / c.idx_ratio));
    const st: Array = .{ .ctx = cops.state(cache, l, .ssm).ctx };
    if (st.ctx != null) {
        const sh = ops.shape(st);
        if (sh.len != 2 or sh[1] != hd or ops.dtype(st) != .float32 or sh[0] >= rows) return;
    }
    var g = Graph.init(gpa, s);
    defer g.deinit();
    const buf = try g.zeros(&.{ rows, hd }, .float32);
    try ops.eval(buf);
    if (!cops.set_state(cache, l, .ssm, .{ .ctx = buf.ctx }).isOk()) return error.CacheStateRefused;
    // written to none, by its own address: MLX may give the new buffer the address an earlier buffer of this cache and
    // layer had, which the guard would otherwise take for that buffer's writes
    try pooli_written.put(gpa, .{ .cache = ptrWord(cache), .layer = l }, .{ .addr = dataAddr(buf), .ctx = ptrWord(cops.state(cache, l, .ssm).ctx), .written = 0 });
}

/// A forward on indexed layer `l` that reads no group keys (`Config.idx_cache`) clears the kept ones: the keys it
/// appends would otherwise be missed by `cachedGroupKeys`' check on a later forward.
fn dropGroupKeys(cops: *const abi.CacheOps, cache: abi.Handle, l: u32) !void {
    if (cops.state(cache, l, .ssm).ctx == null) return;
    if (!cops.set_state(cache, l, .ssm, .{}).isOk()) return error.CacheStateRefused;
}

/// The indexer's query side for queries from `qpos0`: `q` `[nh, n, hd]` f32 (the last `rope` dims roped at each query's
/// position) and the head weights' projection `hw` `[n, nh]` f32, before its scale. `x` `[n, H]` is the attention input,
/// `q_resid` `[n, q_lora]` the q_a-normed query, both f32.
pub const IdxQuery = struct { q: Array, hw: Array };

pub fn indexerQuery(c: *const Config, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, qpos0: c_int) !IdxQuery {
    const q = try indexerQueryFrom(g, try g.matmul(q_resid, ix.q), @intCast(c.idx_heads), @intCast(c.idx_head_dim), @intCast(c.qk_rope), c.theta_indexed, qpos0);
    return .{ .q = q, .hw = try g.matmul(x, ix.hw) };
}

/// `indexerQuery`'s `q` from the query projection's output `qm` `[n, nh x hd]` f32: the heads first, the last `rope`
/// dims roped at the queries' positions from `qpos0` (base `theta`). `[nh, n, hd]`.
pub fn indexerQueryFrom(g: *Graph, qm: Array, nh: c_int, hd: c_int, rope: c_int, theta: f32, qpos0: c_int) !Array {
    const n = ops.shape(qm)[0];
    const qi = try g.transpose(try g.reshape(qm, &.{ n, nh, hd }), &.{ 1, 0, 2 });
    const qr = try ropeGptj(g, try g.sliceAxis(qi, 2, hd - rope, hd), theta, 1, qpos0);
    return g.concat(&.{ try g.sliceAxis(qi, 2, 0, hd - rope), qr }, 2);
}

/// `headSumLogits`' head weights from `indexerQuery`'s `hw` `[n, nh]`: times `scale`, transposed. `[nh, n, 1]`.
pub fn headWeights(g: *Graph, hw: Array, scale: f32) !Array {
    const n = ops.shape(hw)[0];
    const nh = ops.shape(hw)[1];
    return g.reshape(try g.transpose(try g.mulScalar(hw, scale), &.{ 1, 0 }), &.{ nh, n, 1 });
}

/// The head weights' scale, `idx_heads^-0.5 x idx_head_dim^-0.5` as one f32.
pub fn idxScale(c: *const Config) f32 {
    return 1.0 / @sqrt(@as(f32, @floatFromInt(c.idx_heads * c.idx_head_dim)));
}

/// The indexer's logits `[n, G]` f32 of the queries against the complete groups' keys `keys` (`groupKeys`) in MLX ops:
/// `sum_h hw_h x scale x relu(q_h . key)`.
pub fn indexerLogits(c: *const Config, g: *Graph, iq: IdxQuery, keys: Array) !Array {
    const nh: c_int = @intCast(c.idx_heads);
    const n = ops.shape(iq.q)[1];
    const scores = try g.maximum(try g.matmul(iq.q, try g.transpose(keys, &.{ 1, 0 })), try g.scalar(0, .float32)); // [nh, n, G]
    const hw = try g.reshape(try g.transpose(try g.mulScalar(iq.hw, idxScale(c)), &.{ 1, 0 }), &.{ nh, n, 1 });
    return g.sum(try g.mul(scores, hw), 0, false); // [n, G]
}

/// An indexer selection's top groups: `top` `[n, k]` (argpartition's order, a masked group possible where fewer
/// than `k` are visible), each query's own group `own` `[n, 1]` int32.
const Top = struct { top: Array, own: Array, k: c_int };

/// The top `group_topk - 1` of the complete groups before each query (`_indexer_groups`) by their `logits` `[n, G]`
/// (queries from `qpos0`).
pub fn topFromLogits(c: *const Config, g: *Graph, logits: Array, qpos0: c_int) !Top {
    const n = ops.shape(logits)[0];
    const groups = ops.shape(logits)[1];
    const r: c_int = @intCast(c.idx_ratio);
    const qpos = try g.reshape(try iota(g, qpos0, n), &.{ n, 1 });
    const own = try g.call(mlx.mlx_floor_divide, .{ qpos, try g.scalar(@floatFromInt(r), .int32) }); // [n, 1]
    const gid = try g.reshape(try iota(g, 0, groups), &.{ 1, groups });
    const visible = try g.less(gid, own);
    const masked = try g.where(visible, logits, try g.scalar(-std.math.inf(f32), .float32));
    const k = @min(@as(c_int, @intCast(c.idx_group_topk)) - 1, groups);
    const top = try g.sliceAxis(try g.argpartition(try g.neg(masked), k - 1, 1), 1, 0, k); // [n, k]
    return .{ .top = top, .own = own, .k = k };
}

/// The indexer's top groups for queries `q0 .. q0 + n` (positions from `qpos0`): `x` `[n, H]` is the attention input,
/// `q_resid` `[n, q_lora]` the q_a-normed query, both f32; `keys` the complete groups' keys (`groupKeys`).
fn indexerTop(c: *const Config, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int) !Top {
    return topFromLogits(c, g, try indexerLogits(c, g, try indexerQuery(c, g, ix, x, q_resid, qpos0), keys), qpos0);
}

/// The tokens `j0 .. j0 + len` of the `t` cached a selection `tp` reads, as a `[n, len]` bool mask: its top groups and
/// each query's own group.
pub fn maskFromTop(c: *const Config, g: *Graph, tp: Top, t: c_int, j0: c_int, len: c_int) !Array {
    const n = ops.shape(tp.top)[0];
    const r: c_int = @intCast(c.idx_ratio);
    const gc = @divTrunc(t + r - 1, r);
    const ones = try g.ones(&.{ n, tp.k }, .bool_);
    const picked = try g.call(mlx.mlx_put_along_axis, .{ try g.zeros(&.{ n, gc }, .bool_), try g.astype(tp.top, .int32), ones, @as(c_int, 1) });
    const own_hot = try g.equal(try g.reshape(try iota(g, 0, gc), &.{ 1, gc }), tp.own);
    const gmask = try g.call(mlx.mlx_logical_or, .{ picked, own_hot }); // [n, Gc]
    const tok_group = try g.call(mlx.mlx_floor_divide, .{ try iota(g, j0, len), try g.scalar(@floatFromInt(r), .int32) });
    return g.take(gmask, tok_group, 1);
}

/// The tokens queries `q0 .. q0 + n` (positions from `qpos0`) may read on an indexed layer past the threshold, as a
/// `[n, T]` bool mask (`maskFromTop` of `indexerTop`): the composed path.
pub fn selectMask(c: *const Config, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int, t: c_int) !Array {
    return selectMaskSlice(c, g, ix, x, q_resid, keys, qpos0, t, 0, t);
}

/// `selectMask`'s tokens `j0 .. j0 + len` of the `t` cached, as a `[n, len]` bool mask.
pub fn selectMaskSlice(c: *const Config, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int, t: c_int, j0: c_int, len: c_int) !Array {
    return maskFromTop(c, g, try indexerTop(c, g, ix, x, q_resid, keys, qpos0), t, j0, len);
}

/// `selectMask`'s tokens in GLM's kernels (`Model.idx_kernels`, `idx_sel`): the logits as `indexerLogits` computes them,
/// then the top-k and expansion in one launch, as an index list
/// `[n, (group_topk) x ratio]` (-1 unused: the layout `idx_sel.Picked` gives) and, with `want_mask`, the `[n, t]` mask.
/// A sparse attention reads the list (valid where >= 0); the masked attention the mask. On the GPU only.
pub fn selectKernels(m: *const Model, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int, t: c_int, want_mask: bool) !idx_sel.Picked {
    const c = &m.cfg;
    const iq = try indexerQuery(c, g, ix, x, q_resid, qpos0);
    const logits = try indexerLogits(c, g, iq, keys);
    const k = idx_sel.selK(c.idx_group_topk, ops.shape(keys)[0]) + @intFromBool(m.idx_fault == .k_plus_one);
    return idx_sel.topk(g, logits, qpos0, t, k, @intCast(c.idx_ratio), want_mask, m.idx_fault);
}

/// A gathered selection: `idx` `[n, W]` int32 into the cached rows, `valid` `[n, W]` bool.
pub const Picks = struct { idx: Array, valid: Array };

/// The rows queries from `qpos0` read on an indexed layer past the threshold (`indexerTop`'s arguments), as gather
/// indices into the `t` cached rows: `idx` `[n, W]` int32 (`W = (k + 1) x ratio`: the top groups' slots in ascending
/// group order, then the own group's) and `valid` `[n, W]` bool (a top group at or past the own group, and an own
/// group's slot past the query, read nothing; their indices are clamped into the cache). `drop_own` plants the red
/// check's fault: the own group dropped.
pub fn selectGather(c: *const Config, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int, t: c_int, drop_own: bool) !Picks {
    const n = ops.shape(x)[0];
    const r: c_int = @intCast(c.idx_ratio);
    const tp = try indexerTop(c, g, ix, x, q_resid, keys, qpos0);
    const k = tp.k;
    const rs = try g.scalar(@floatFromInt(r), .int32);
    const slots = try g.reshape(try iota(g, 0, r), &.{ 1, 1, r });
    const top = try g.call(mlx.mlx_sort_axis, .{ try g.astype(tp.top, .int32), @as(c_int, 1) }); // [n, k] ascending
    const tok = try g.reshape(try g.add(try g.mul(try g.reshape(top, &.{ n, k, 1 }), rs), slots), &.{ n, k * r });
    const gvalid = try g.reshape(try g.broadcast(try g.reshape(try g.less(top, tp.own), &.{ n, k, 1 }), &.{ n, k, r }), &.{ n, k * r });
    const own_tok = try g.add(try g.mul(tp.own, rs), try g.reshape(slots, &.{ 1, r })); // [n, r]
    const qpos = try g.reshape(try iota(g, qpos0, n), &.{ n, 1 });
    var ovalid = try g.call(mlx.mlx_less_equal, .{ own_tok, qpos });
    if (drop_own) ovalid = try g.zeros(&.{ n, r }, .bool_);
    const idx = try g.minimum(try g.concat(&.{ tok, own_tok }, 1), try g.scalar(@floatFromInt(t - 1), .int32));
    return .{ .idx = idx, .valid = try g.concat(&.{ gvalid, ovalid }, 1) };
}

/// `selectGather`'s `idx` and `valid` (`Model.pf_host`, on the GPU) from the same logits (`indexerLogits`' ops, the
/// heads' weighted sum in one pass: `idx_sel.headSum`) by the top-k launch (`idx_sel.topk`, the tokens
/// `selectGather`'s argpartition keeps, ties to the lower group): the kept groups' slots in ascending group order,
/// then the own group's, so a valid slot holds the same token at the same column. An invalid slot reads row 0 (its
/// weight in the softmax is exactly 0, as `selectGather`'s clamped row's). `sparse_fault = .no_own_group` plants
/// the kernel's own-group drop.
/// `keys_all` is the keys' buffer (`Config.idx_pooli`: `keys` its first rows; null: `keys` itself), which the score
/// launch reads whole under `Config.idx_s2`.
pub fn selectTopkOn(m: *const Model, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, keys_all: ?Array, qpos0: c_int, t: c_int) !Picks {
    const c = &m.cfg;
    if (m.cfg.idx_s2 and m.verify_idx and ops.shape(x)[0] <= vattn.max_rows) if (try s2Select(m, g, ix, x, q_resid, keys, keys_all, qpos0, t)) |pk| return pk;
    const vl = if (m.verify_idx and ops.shape(x)[0] <= vattn.max_rows) try verifyLogits(m, g, ix, x, q_resid, keys, qpos0) else null;
    const logits = vl orelse blk: {
        const iq = try indexerQuery(c, g, ix, x, q_resid, qpos0);
        break :blk (try headSumLogits(c, g, iq, keys)) orelse try indexerLogits(c, g, iq, keys);
    };
    const fault: idx_sel.Fault = if (m.sparse_fault == .no_own_group) .drop_own else m.idx_fault;
    const k = idx_sel.selK(c.idx_group_topk, ops.shape(keys)[0]) + @intFromBool(fault == .k_plus_one);
    const pk = try idx_sel.topk(g, logits, qpos0, t, k, @intCast(c.idx_ratio), false, fault);
    pf_host_stats.topk += 1;
    const zero = try g.scalar(0, .int32);
    return .{ .idx = try g.maximum(pk.idx, zero), .valid = try g.call(mlx.mlx_greater_equal, .{ pk.idx, zero }) };
}

/// `indexerLogits` with its relu, head weights and head sum in one launch (`idx_sel.headSum`, the same words); null
/// where the launch declines.
pub fn headSumLogits(c: *const Config, g: *Graph, iq: IdxQuery, keys: Array) !?Array {
    const scores = try g.matmul(iq.q, try g.transpose(keys, &.{ 1, 0 })); // [nh, n, G]
    const out = (try idx_sel.headSum(g, scores, try headWeights(g, iq.hw, idxScale(c)))) orelse return null;
    pf_host_stats.headsum += 1;
    return out;
}

/// A decode or verify forward's indexer q projection `q_resid @ Wq`: under `Config.idx_qbf16` from
/// the stored bf16 or fp16 weight where `idx_sel.qProj` serves (2 to 8 rows; the same words), else MLX's matmul on the f32 copy.
fn idxQm(m: *const Model, g: *Graph, ix: *const Indexer, q_resid: Array) !Array {
    if (m.cfg.idx_qbf16) if (try idx_sel.qProj(g, q_resid, ix.q16, m.qbf16_fault)) |y| return y;
    return g.matmul(q_resid, ix.q);
}

/// `selectTopkOn`'s picks for decode and verify rows under `Config.idx_s2` (with `Model.verify_idx`):
/// `verifyLogits`' two projections and `vattn.qprep`, then the score GEMM with the heads' sum in one launch
/// (`idx_sel.s2LogitsOn`) and the top-k writing the clamped slots and validity (`idx_sel.topkCv`): the served path's
/// words at every step. Null where a launch declines (the caller runs the served path; checked before any launch).
fn s2Select(m: *const Model, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, keys_all: ?Array, qpos0: c_int, t: c_int) !?Picks {
    const c = &m.cfg;
    const nh: c_int = @intCast(c.idx_heads);
    const hd: c_int = @intCast(c.idx_head_dim);
    if (!idx_sel.s2Serves(nh, hd, ops.shape(x)[0]) or !idx_sel.s2Device() or !mlx.streamIsGpu(g.s)) return null;
    const qp = (try vattn.qprep(g, try idxQm(m, g, ix, q_resid), try g.matmul(x, ix.hw), idxScale(c), qpos0, nh, hd, @intCast(c.qk_rope), c.theta_indexed, m.vidx_fault)) orelse return null;
    const logits = (try idx_sel.s2LogitsOn(g, qp.q, qp.w, keys_all orelse keys, ops.shape(keys)[0], m.s2_fault)) orelse return null;
    const fault: idx_sel.Fault = if (m.sparse_fault == .no_own_group) .drop_own else m.idx_fault;
    const k = idx_sel.selK(c.idx_group_topk, ops.shape(keys)[0]) + @intFromBool(fault == .k_plus_one);
    const pk = try idx_sel.topkCv(g, logits, qpos0, t, k, @intCast(c.idx_ratio), fault);
    pf_host_stats.topk += 1;
    return .{ .idx = pk.idx, .valid = pk.valid };
}

/// `headSumLogits` of `indexerQuery` for decode and verify rows (`Model.verify_idx`, `Model.verify_idx`): the two
/// projections as `indexerQuery` runs them, then their rope, concat, scale and transpose in one launch (`vattn.qprep`,
/// the composed ops' words), the score matmul as `headSumLogits` runs it (MLX folds its 16 heads into the GEMM's rows
/// itself: matmul.cpp's batch collapse, the keys' batch stride 0) and the heads' sum (`idx_sel.headSum`). Null where a
/// launch declines.
fn verifyLogits(m: *const Model, g: *Graph, ix: *const Indexer, x: Array, q_resid: Array, keys: Array, qpos0: c_int) !?Array {
    const c = &m.cfg;
    const nh: c_int = @intCast(c.idx_heads);
    const qp = (try vattn.qprep(g, try idxQm(m, g, ix, q_resid), try g.matmul(x, ix.hw), idxScale(c), qpos0, nh, @intCast(c.idx_head_dim), @intCast(c.qk_rope), c.theta_indexed, m.vidx_fault)) orelse return null;
    const scores = try g.matmul(qp.q, try g.transpose(keys, &.{ 1, 0 })); // [nh, n, G]
    const out = (try idx_sel.headSum(g, scores, try g.reshape(qp.w, &.{ nh, ops.shape(x)[0], 1 }))) orelse return null;
    pf_host_stats.headsum += 1;
    return out;
}

/// `Model.pf_host`'s launches since the load (the proofs read them): `selectTopkOn` calls, their one-pass logits, the
/// selection pieces handed to the GPU without the host's wait (`commits`), and of those (`selectRows`): the host's
/// waits for an earlier piece; the hand-overs at which an earlier piece not yet waited for was still on the GPU
/// (`overlapped`) and the most such pieces (`running_max`, at most `Switches.sel_depth`); the host's ns building the
/// pieces' graphs, handing them over (MLX's encode and commit) and waiting.
pub var pf_host_stats: struct {
    topk: u64 = 0,
    headsum: u64 = 0,
    commits: u64 = 0,
    waits: u64 = 0,
    overlapped: u64 = 0,
    running_max: u64 = 0,
    build_ns: u64 = 0,
    handover_ns: u64 = 0,
    wait_ns: u64 = 0,
} = .{};

extern "c" fn clock_gettime_nsec_np(clock_id: c_uint) u64;
const clock_uptime_raw: c_uint = 8;

/// `xs` (their graph) handed to the GPU without the host's wait.
fn handOver(xs: []const Array) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_async_eval(v));
}

// ── attention ──

/// The query rows of one attention piece.
fn queryChunk(heads: c_int, keys: c_int, budget: u64) c_int {
    return @intCast(config_mod.pieceRows(@intCast(heads), @intCast(keys), budget));
}

/// `keys_all` (`Config.idx_pooli`): the kept buffer `keys` are the first rows of, read whole by the score launch.
pub const Sel = struct { ix: *const Indexer, x: Array, q_resid: Array, keys: Array, keys_all: ?Array = null };

/// What a forward keeps of the indexer for the drafter (`dfly.zig`): for each target layer `layers[j]`, the rows `from ..`
/// of its selection `[rows, keys]` bool into `out[j]`, kept in `g`; left null where the layer read every key (below the
/// threshold).
pub const SelCap = struct { g: *Graph, layers: []const u32, from: c_int, out: []Array };

/// One layer's share of a `SelCap`.
const SelOut = struct { g: *Graph, from: c_int, out: *Array };

/// A `SelOut`'s rows from the gathered selection of every query (`selectRows`: `idx` `[S, W]` where `valid`), as the
/// `[S - from, t]` bool mask `attendPieces` keeps: each row's gathered tokens (the mask's tokens a causal query reads;
/// the drafter reads only those).
fn capturePicks(cp: SelOut, g: *Graph, idx: Array, valid: Array, t: c_int) !void {
    const s = ops.shape(idx)[0];
    if (s <= cp.from) return;
    const w = ops.shape(idx)[1];
    const n = s - cp.from;
    // invalid slots write to a spare column past the keys, so no slot clears another's token
    const at = try g.where(try g.sliceAxis(valid, 0, cp.from, s), try g.sliceAxis(idx, 0, cp.from, s), try g.scalar(@floatFromInt(t), .int32));
    const hot = try g.call(mlx.mlx_put_along_axis, .{ try g.zeros(&.{ n, t + 1 }, .bool_), at, try g.ones(&.{ n, w }, .bool_), @as(c_int, 1) });
    cp.out.* = try cp.g.keep(try g.sliceAxis(hot, 1, 0, t));
}

/// The absorbed attention core over query pieces: `qcat` `[1, H, S, kv_lora + rope]` (the absorbed nope part beside
/// the roped part), `keys` `[1, 1, T, kv_lora + rope]` and `latent` `[1, 1, T, kv_lora]` f32, the keys' first position
/// `kv_start`, the queries' `pos`. A sliding layer reads its last `window` keys, its own included; `sel` restricts an
/// indexed layer to the indexer's tokens. Scores over 1/sqrt(qk head) and the head's sink in the softmax's
/// denominator. `extra` `[S, T]` bool further restricts each query (the drafter's history); `cap` keeps the selection's
/// rows. Returns the latent output `[1, H, S, kv_lora]`.
pub fn attendPieces(m: *const Model, g: *Graph, qcat: Array, keys: Array, latent: Array, sinks: Array, pos: c_int, kv_start: c_int, window: ?u32, sel: ?Sel, extra: ?Array, cap: ?SelOut) !Array {
    const c = &m.cfg;
    const nh = ops.shape(qcat)[1];
    const s = ops.shape(qcat)[2];
    const t = ops.shape(keys)[2];
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qkHead())));
    const keys_t = try g.transpose(keys, &.{ 0, 1, 3, 2 });
    const kpos = try g.reshape(try iota(g, kv_start, t), &.{ 1, t });
    const qc = queryChunk(nh, t + 1, m.attn_piece_bytes);
    const several = qc < s;
    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(gpa);
    var caps: std.ArrayList(Array) = .empty;
    defer caps.deinit(gpa);
    var q0: c_int = 0;
    while (q0 < s) : (q0 += qc) {
        const q1 = @min(s, q0 + qc);
        const n = q1 - q0;
        var piece = g.scope();
        defer piece.deinit();
        const p = &piece;
        const qpos = try p.reshape(try iota(p, pos + q0, n), &.{ n, 1 });
        var allowed = try p.call(mlx.mlx_less_equal, .{ kpos, qpos }); // [n, T]
        if (window) |w| allowed = try p.call(mlx.mlx_logical_and, .{ allowed, try p.less(try p.sub(qpos, kpos), try p.scalar(@floatFromInt(w), .int32)) });
        if (sel) |sl| {
            const xs = try p.sliceAxis(sl.x, 0, q0, q1);
            const qs = try p.sliceAxis(sl.q_resid, 0, q0, q1);
            const sm = if (m.idx_kernels and mlx.streamIsGpu(p.s))
                (try selectKernels(m, p, sl.ix, xs, qs, sl.keys, pos + q0, t, true)).mask.?
            else
                try selectMask(c, p, sl.ix, xs, qs, sl.keys, pos + q0, t);
            if (cap) |cp| if (q1 > cp.from) try caps.append(gpa, try cp.g.keep(try p.sliceAxis(sm, 0, @max(cp.from, q0) - q0, n)));
            allowed = try p.call(mlx.mlx_logical_and, .{ allowed, sm });
        }
        if (extra) |ex| allowed = try p.call(mlx.mlx_logical_and, .{ allowed, try p.sliceAxis(ex, 0, q0, q1) });
        const scores = try p.mulScalar(try p.matmul(try p.sliceAxis(qcat, 2, q0, q1), keys_t), scale); // [1, H, n, T]
        const masked = try p.where(try p.reshape(allowed, &.{ 1, 1, n, t }), scores, try p.scalar(neg_big, .float32));
        const withsink = try p.concat(&.{ masked, try p.broadcast(sinks, &.{ 1, nh, n, 1 }) }, 3);
        const probs = try p.sliceAxis(try p.softmax(withsink, 3, true), 3, 0, t);
        const o = try p.matmul(probs, latent);
        const kept = try g.keep(o);
        if (several) try ops.eval(kept);
        try outs.append(gpa, kept);
    }
    if (cap) |cp| if (caps.items.len > 0) {
        cp.out.* = if (caps.items.len == 1) caps.items[0] else try cp.g.concat(caps.items, 0);
    };
    return if (outs.items.len == 1) outs.items[0] else g.concat(outs.items, 2);
}

/// `attendPieces` reading only the keys each query may see (`Model.attn_sparse`), never a dense mask of the indexer's
/// selection, on the cache's rows as stored (`keys` `[1, 1, T, 576]` in the cache dtype, the latent its first 512), in
/// f32 MLX ops: an indexed layer past the threshold gathers each
/// query's selected rows (`selectGather`, `gatherCore`); a block of queries reads the slice from its first query's
/// window start (sliding) or the first key (indexed, below the threshold: the dense prefix) to its last query, its heads
/// folded into the GEMM's rows (`foldedCore`, bit-identical to the base path's core on the same keys). The dense prefix
/// does not take MLX's sdpa: at 576-wide keys MLX runs no fused kernel, its composed form reads every key for every
/// query, and it sums in another order than the base path (the two differ by rounding on the core, which the 2048-key
/// selection then amplifies). With `Model.sparse_sk` a prompt forward (more than `nax_min_rows` rows) takes `attendSk`
/// first (f32, the f32 matmuls' precision).
fn attendSparse(m: *const Model, g: *Graph, qcat: Array, keys: Array, packed_kv: ?AffineKv, sinks: Array, pos: c_int, kv_start: c_int, window: ?u32, sel: ?Sel, cap: ?SelOut) !Array {
    const c = &m.cfg;
    const nh = ops.shape(qcat)[1];
    const s = ops.shape(qcat)[2];
    const t = ops.shape(keys)[2];
    const dk = ops.shape(keys)[3];
    const lat: c_int = @intCast(c.kv_lora_rank);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.qkHead())));
    const fault = m.sparse_fault;
    const w: ?c_int = if (window) |wv| @as(c_int, @intCast(wv)) + @intFromBool(fault == .window_plus_one) else null;
    const sk = if (fault == .no_sink) try g.broadcast(try g.scalar(neg_big, .float32), ops.shape(sinks)) else sinks;
    const r: c_int = @intCast(c.idx_ratio);
    const prompt = s > nax_min_rows;
    if (prompt and m.sparse_sk and sparse_sk.serves(nh, lat, dk) and ops.shape(qcat)[3] == dk and sparse_sk.cacheType(ops.dtype(keys))) {
        if (try attendSk(m, g, qcat, keys, sk, pos, t, w, sel, cap, scale)) |o| return o;
    }
    const gather = sel != null;
    const picks = if (sel) |sl| try selectRows(m, g, sl, nh, pos, t) else null;
    if (cap) |cp| if (picks) |pk| try capturePicks(cp, g, pk.idx, pk.valid, t);
    const width: c_int = if (sel) |sl| (@min(@as(c_int, @intCast(c.idx_group_topk)) - 1, ops.shape(sl.keys)[0]) + 1) * r else 0;
    const rows: c_int = if (gather) gatherRows(nh, width, dk + lat, m.attn_piece_bytes) else @min(m.sparse_rows, queryChunk(nh, (if (w) |wv| m.sparse_rows + wv else t) + 1, m.attn_piece_bytes));
    const several = rows < s;
    // `Model.verify_attn`: decode and verify rows on the GPU take `vattn`'s launch between the core's matmuls
    const vrows = m.verify_attn and s <= vattn.max_rows and mlx.streamIsGpu(g.s);
    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(gpa);
    var q0: c_int = 0;
    while (q0 < s) : (q0 += rows) {
        const q1 = @min(s, q0 + rows);
        const n = q1 - q0;
        var piece = g.scope();
        defer piece.deinit();
        const p = &piece;
        const q = try p.sliceAxis(qcat, 2, q0, q1);
        const o = if (picks) |pk| blk: {
            const pi = try p.sliceAxis(pk.idx, 0, q0, q1);
            const pv = try p.sliceAxis(pk.valid, 0, q0, q1);
            // Keep absolute indices for capture. Only remap the local attention tile.
            const count = n * ops.shape(pi)[1];
            const compact = packed_kv != null and !prompt and count < t;
            const bank = if (compact) try packed_kv.?.selected(p, pi) else keys;
            const ids = if (compact) try p.reshape(try p.arange(0, @floatFromInt(count), 1, .int32), ops.shape(pi)) else pi;
            if (vrows) if (try gatherCoreSelOn(p, q, bank, lat, sk, ids, pv, scale, m.vattn_fault, m.verify_gemm, m.vgemm_fault)) |v| break :blk v;
            break :blk try gatherCore(p, q, bank, lat, sk, ids, pv, scale);
        } else blk: {
            // the block's keys: from its first query's window start (sliding) or the first key, through its last query
            const j1 = pos + q1 - kv_start;
            const j0: c_int = if (w) |wv| @max(0, pos + q0 - (wv - 1) - kv_start) else 0;
            const kb = try f32s(p, try p.sliceAxis(keys, 2, j0, j1));
            // `Model.verify_attn`: a full window only, so the launch's key count is `window - 1 + n`
            if (vrows) if (w) |wv| if (j1 - j0 == wv - 1 + n) if (try foldedCoreWindow(p, q, kb, lat, sk, pos + q0, kv_start + j0, wv, scale, m.vattn_fault)) |v| break :blk v;
            break :blk try foldedCore(p, q, kb, lat, sk, try windowAllowed(p, pos + q0, kv_start + j0, n, j1 - j0, w), scale);
        };
        const kept = try g.keep(o);
        if (several) try ops.eval(kept);
        try outs.append(gpa, kept);
    }
    return if (outs.items.len == 1) outs.items[0] else g.concat(outs.items, 2);
}

/// `attendSparse`'s prompt route on `sparse_sk` (`Model.sparse_sk`): the slots are the window's (`w`, computed in the
/// kernel), the indexer's rows (`sel`: `selectRows`, the drafter's capture kept as the gathered route keeps it), or
/// below the threshold every row up to the query's own (an indexed layer's view then holds at most the threshold's
/// keys; null if not). `sinks` `[1, H, 1, 1]`. In `Model.sk_occ`'s layout of the kernel (the same words).
fn attendSk(m: *const Model, g: *Graph, qcat: Array, keys: Array, sinks: Array, pos: c_int, t: c_int, w: ?c_int, sel: ?Sel, cap: ?SelOut, scale: f32) !?Array {
    const nh = ops.shape(qcat)[1];
    const mode: sparse_sk.Mode = if (w != null) .window else if (sel != null) .index else .causal;
    const below: c_int = @intCast(m.cfg.candidate());
    if (mode == .causal and t > below) return null;
    const idx: ?Array = if (mode == .index) blk: {
        const pick = try selectRows(m, g, sel.?, nh, pos, t);
        if (cap) |cp| try capturePicks(cp, g, pick.idx, pick.valid, t);
        break :blk try g.where(pick.valid, pick.idx, try g.scalar(-1, .int32));
    } else null;
    const slots: c_int = if (idx) |ix| ops.shape(ix)[1] else if (w) |wv| wv else below;
    const sk = try g.reshape(sinks, &.{nh});
    // the kernel in `sk_occ`'s layout (the base kernel's words); the base kernel where the layout declines (its 32-bit
    // offsets past 2^32 elements)
    if (!m.sk_occ.base()) if (try sparse_sk.attendOcc(g, qcat, keys, mode, idx, slots, sk, scale, m.sk_occ, m.sk_occ_fault)) |o| return o;
    return (try sparse_sk.attend(g, qcat, keys, mode, idx, slots, sk, scale)) orelse return error.Hy4fSparseSkRefused;
}

/// The absorbed core with the heads folded into the GEMM's rows: `q` `[1, H, n, D]` against one key set `keys`
/// `[1, 1, L, D]` (the latent its first `lat` values) where `allowed` `[n, L]`, the head's sink in the softmax's
/// denominator. `[1, H, n, lat]`.
/// copied_from: CommunityServe/plugins plugins/glm53f/src/glm5_next.zig `latentAttendFolded` and
/// `latentCausalMask` (the verify rows folded with the heads, a per-row mask); edits: Graph ops, the sink column, the
/// latent the keys' first `lat` values, -1e30 for a masked key, any `allowed` (the window's or the causal one).
pub fn foldedCore(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, allowed: Array, scale: f32) !Array {
    const f = try foldedScores(g, q, keys);
    const scores = try g.mulScalar(f.raw, scale); // [1, H n, L]
    const valid = try g.reshape(try g.broadcast(try g.reshape(allowed, &.{ 1, f.n, f.l }), &.{ f.nh, f.n, f.l }), &.{ 1, f.nh * f.n, f.l });
    const masked = try g.where(valid, scores, try g.scalar(neg_big, .float32));
    const sk = try g.reshape(try g.broadcast(try g.reshape(sinks, &.{ f.nh, 1, 1 }), &.{ f.nh, f.n, 1 }), &.{ 1, f.nh * f.n, 1 });
    return foldedOut(g, f, try g.softmax(try g.concat(&.{ masked, sk }, 2), 2, true), lat);
}

/// `foldedCore`'s score matmul before its scale: `raw` `[1, H n, L]` (`q`'s heads folded into the GEMM's rows) and the
/// keys `k2` `[1, L, D]`.
const Folded = struct { k2: Array, raw: Array, nh: c_int, n: c_int, l: c_int };

fn foldedScores(g: *Graph, q: Array, keys: Array) !Folded {
    const nh = ops.shape(q)[1];
    const n = ops.shape(q)[2];
    const dk = ops.shape(q)[3];
    const l = ops.shape(keys)[2];
    const k2 = try g.reshape(keys, &.{ 1, l, dk });
    const raw = try g.matmul(try g.reshape(q, &.{ 1, nh * n, dk }), try g.transpose(k2, &.{ 0, 2, 1 }));
    return .{ .k2 = k2, .raw = raw, .nh = nh, .n = n, .l = l };
}

/// `foldedCore`'s PV matmul on the softmax output `sm` `[1, H n, L + 1]` (the sink last). `[1, H, n, lat]`.
fn foldedOut(g: *Graph, f: Folded, sm: Array, lat: c_int) !Array {
    const o = try g.matmul(try g.sliceAxis(sm, 2, 0, f.l), try g.sliceAxis(f.k2, 2, 0, lat)); // [1, H n, lat]
    return g.reshape(o, &.{ 1, f.nh, f.n, lat });
}

/// `foldedCore` on a full sliding window (`Model.verify_attn`, decode and verify rows): the keys `keys` `[1, 1, L, D]`
/// from position `kpos0`, the queries from `qpos0`, each reading the keys at or before it within `w`; the scale, mask,
/// sink and softmax in one launch (`vattn.probs`: the composed ops' words), the two matmuls `foldedCore`'s. Null where
/// the launch declines. `[1, H, n, lat]`.
pub fn foldedCoreWindow(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, qpos0: c_int, kpos0: c_int, w: c_int, scale: f32, fault: vattn.Fault) !?Array {
    const f = try foldedScores(g, q, keys);
    const sm = (try vattn.probs(g, f.raw, sinks, scale, f.nh, f.n, .{ .window = .{ .qpos0 = qpos0, .kpos0 = kpos0, .w = w } }, fault)) orelse return null;
    return try foldedOut(g, f, sm, lat);
}

/// The keys `[0, l)` from position `kpos0` that `n` queries from `qpos0` may read: at or before the query, and within
/// `window` keys of it (its own included) where given. `[n, l]` bool.
pub fn windowAllowed(g: *Graph, qpos0: c_int, kpos0: c_int, n: c_int, l: c_int, window: ?c_int) !Array {
    const kpos = try g.reshape(try iota(g, kpos0, l), &.{ 1, l });
    const qpos = try g.reshape(try iota(g, qpos0, n), &.{ n, 1 });
    var allowed = try g.call(mlx.mlx_less_equal, .{ kpos, qpos }); // [n, l]
    if (window) |wv| allowed = try g.call(mlx.mlx_logical_and, .{ allowed, try g.less(try g.sub(qpos, kpos), try g.scalar(@floatFromInt(wv), .int32)) });
    return allowed;
}

/// Prompt forwards wider than this many rows take the tensor units' route (glm53f's threshold).
pub const nax_min_rows: c_int = @intCast(config_mod.prompt_min_rows);

/// Every query's selected rows on an indexed layer past the threshold (`selectGather`): `idx` `[S, W]` int32 and
/// `valid` `[S, W]`, the selection run in the base path's attention pieces of rows (`queryChunk` at `t + 1` keys), so
/// the indexer's matmuls see the same row blocks as the base path's and pick the same groups. Several pieces: each is
/// evaluated before the next is built; under `Model.pf_host` (on the GPU) each piece is
/// `selectTopkOn`'s and is handed to the GPU without the host's wait, the host then waiting for the piece
/// `Switches.sel_depth` (`Config.sw.sel_depth`, d) before it (1: the piece before), so the GPU runs up to d pieces while
/// the host builds the next and at most d + 1 pieces' transients are live (the working set prices them:
/// `config.promptBytes`). The same kernels in the same order on one stream: where the host waits moves no value. The wait is on the piece's own event (MLX's `eval` of a scheduled array waits for the
/// array alone), so no later piece is waited for with it.
pub fn selectRows(m: *const Model, g: *Graph, sl: Sel, nh: c_int, pos: c_int, t: c_int) !Picks {
    const c = &m.cfg;
    const s = ops.shape(sl.x)[0];
    const rows = queryChunk(nh, t + 1, m.attn_piece_bytes);
    const host = m.pf_host and mlx.streamIsGpu(g.s);
    const depth: usize = @max(c.sw.sel_depth, 1);
    var idx: std.ArrayList(Array) = .empty;
    defer idx.deinit(gpa);
    var valid: std.ArrayList(Array) = .empty;
    defer valid.deinit(gpa);
    var q0: c_int = 0;
    while (q0 < s) : (q0 += rows) {
        const q1 = @min(s, q0 + rows);
        const t0 = clock_gettime_nsec_np(clock_uptime_raw);
        var piece = g.scope();
        defer piece.deinit();
        const p = &piece;
        const xs = try p.sliceAxis(sl.x, 0, q0, q1);
        const qs = try p.sliceAxis(sl.q_resid, 0, q0, q1);
        const pick = if (host) try selectTopkOn(m, p, sl.ix, xs, qs, sl.keys, sl.keys_all, pos + q0, t) else try selectGather(c, p, sl.ix, xs, qs, sl.keys, pos + q0, t, m.sparse_fault == .no_own_group);
        const ki = try g.keep(pick.idx);
        const kv = try g.keep(pick.valid);
        if (rows < s) {
            if (host) {
                const t1 = clock_gettime_nsec_np(clock_uptime_raw);
                try handOver(&.{ ki, kv });
                const t2 = clock_gettime_nsec_np(clock_uptime_raw);
                pf_host_stats.commits += 1;
                pf_host_stats.build_ns += t1 - t0;
                pf_host_stats.handover_ns += t2 - t1;
                // the pieces handed over and not yet waited for that are still on the GPU (a probe, no wait)
                const open = @min(depth, idx.items.len);
                var running: u64 = 0;
                for (idx.items[idx.items.len - open ..]) |a| {
                    var done = false;
                    _ = mlx._mlx_array_is_available(&done, a);
                    running += @intFromBool(!done);
                }
                pf_host_stats.running_max = @max(pf_host_stats.running_max, running);
                pf_host_stats.overlapped += @intFromBool(running > 0);
                if (idx.items.len >= depth) {
                    const w = idx.items.len - depth;
                    try ops.evalMany(&.{ idx.items[w], valid.items[w] });
                    pf_host_stats.waits += 1;
                    pf_host_stats.wait_ns += clock_gettime_nsec_np(clock_uptime_raw) - t2;
                }
            } else try ops.evalMany(&.{ ki, kv });
        }
        try idx.append(gpa, ki);
        try valid.append(gpa, kv);
    }
    if (idx.items.len == 1) return .{ .idx = idx.items[0], .valid = valid.items[0] };
    return .{ .idx = try g.concat(idx.items, 0), .valid = try g.concat(valid.items, 0) };
}

/// Query rows of one gathered piece at `w` slots of `d` gathered values (keys and their latent part) and `heads`
/// heads: the gathered rows and about six score-sized copies within `budget`.
fn gatherRows(heads: c_int, w: c_int, d: c_int, budget: u64) c_int {
    return @intCast(config_mod.gatherRows(@intCast(heads), @intCast(w), @intCast(d), budget));
}

/// The absorbed core over gathered rows: query `i` of `q` `[1, H, n, D]` f32 reads the cached rows `idx[i]` (`[n, W]`
/// int32 into `keys` `[1, 1, T, D]` in the cache dtype, whose first `lat` values are the latent; the gathered rows in
/// f32) where `valid` `[n, W]`, the head's sink in the softmax's denominator. `[1, H, n, lat]`.
/// copied_from: mlx-serve src/plugins/glm5_next/glm5_next.zig@c60de411 `sparseLatentAttention` (the per-query gather
/// and fold into the batch axis) and `latentAttendFolded` (the folded GEMMs); edits: Graph ops, separate key and
/// latent widths (the latent the gathered rows' first `lat` values), the sink column, -1e30 for an invalid slot.
pub fn gatherCore(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, idx: Array, valid: Array, scale: f32) !Array {
    const gs = try gatherScores(g, q, keys, idx);
    const scores = try g.mulScalar(gs.raw, scale); // [n, H, W]
    const masked = try g.where(try g.reshape(valid, &.{ gs.n, 1, gs.w }), scores, try g.scalar(neg_big, .float32));
    const withsink = try g.concat(&.{ masked, try g.broadcast(try g.reshape(sinks, &.{ 1, gs.nh, 1 }), &.{ gs.n, gs.nh, 1 }) }, 2);
    return gatherOut(g, gs, try g.softmax(withsink, 2, true), lat);
}

/// `gatherCore`'s gathered rows `rows` `[n, W, D]` f32 and its score matmul before the scale, `raw` `[n, H, W]`.
const Gathered = struct { rows: Array, raw: Array, nh: c_int, n: c_int, w: c_int };

fn gatherScores(g: *Graph, q: Array, keys: Array, idx: Array) !Gathered {
    const nh = ops.shape(q)[1];
    const n = ops.shape(q)[2];
    const dk = ops.shape(q)[3];
    const t = ops.shape(keys)[2];
    const w = ops.shape(idx)[1];
    const rows = try f32s(g, try g.reshape(try g.take(try g.reshape(keys, &.{ t, dk }), try g.reshape(idx, &.{n * w}), 0), &.{ n, w, dk }));
    const qn = try g.transpose(try g.reshape(q, &.{ nh, n, dk }), &.{ 1, 0, 2 }); // [n, H, D]
    const raw = try g.matmul(qn, try g.transpose(rows, &.{ 0, 2, 1 })); // [n, H, W]
    return .{ .rows = rows, .raw = raw, .nh = nh, .n = n, .w = w };
}

/// `gatherCore`'s PV matmul on the softmax output `sm` `[n, H, W + 1]` (the sink last). `[1, H, n, lat]`.
fn gatherOut(g: *Graph, gs: Gathered, sm: Array, lat: c_int) !Array {
    const o = try g.matmul(try g.sliceAxis(sm, 2, 0, gs.w), try g.sliceAxis(gs.rows, 2, 0, lat)); // [n, H, lat]
    return g.transpose(try g.reshape(o, &.{ 1, gs.n, gs.nh, lat }), &.{ 0, 2, 1, 3 });
}

/// `gatherCore` with its scale, mask, sink and softmax in one launch (`Model.verify_attn`, decode and verify rows;
/// `vattn.probs`: the composed ops' words), the take and the two matmuls `gatherCore`'s. Null where the launch
/// declines. `[1, H, n, lat]`.
/// With `gemm` (`Model.verify_gemm`, `vattn.gemmServes`' rows): the score and PV matmuls on the cache
/// rows in place (`vattn.gatherScores`, `vattn.gatherPv`: MLX's NAX GEMM with only B's load changed), no `take`; the
/// composed form where they decline. `gfault`: their planted faults (tests only).
pub fn gatherCoreSelOn(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, idx: Array, valid: Array, scale: f32, fault: vattn.Fault, gemm: bool, gfault: vattn.GemmFault) !?Array {
    if (gemm) if (try gatherCoreGemm(g, q, keys, lat, sinks, idx, valid, scale, fault, gfault)) |o| return o;
    const gs = try gatherScores(g, q, keys, idx);
    const sm = (try vattn.probs(g, gs.raw, sinks, scale, gs.nh, gs.n, .{ .sel = valid }, fault)) orelse return null;
    return try gatherOut(g, gs, sm, lat);
}

fn gatherCoreGemm(g: *Graph, q: Array, keys: Array, lat: c_int, sinks: Array, idx: Array, valid: Array, scale: f32, fault: vattn.Fault, gfault: vattn.GemmFault) !?Array {
    const nh = ops.shape(q)[1];
    const n = ops.shape(q)[2];
    const dk = ops.shape(q)[3];
    const t = ops.shape(keys)[2];
    if (!vattn.gemmServes(n) or ops.dtype(q) != .float32 or !sparse_sk.cacheType(ops.dtype(keys))) return null;
    const k2 = try g.reshape(keys, &.{ t, dk });
    const raw = (try vattn.gatherScores(g, try g.reshape(q, &.{ nh, n, dk }), k2, idx, gfault)) orelse return null; // [n, H, W]
    const sm = (try vattn.probs(g, raw, sinks, scale, nh, n, .{ .sel = valid }, fault)) orelse return null;
    const o = (try vattn.gatherPv(g, sm, k2, idx, lat, gfault)) orelse return null; // [n, H, lat]
    return try g.transpose(try g.reshape(o, &.{ 1, n, nh, lat }), &.{ 0, 2, 1, 3 });
}

/// `qProj`'s output: q_resid f32 `[1, S, q_lora]` (null under `Config.qnorm_fused` on a sliding layer, which never reads it),
/// q_b's f32 output (`[1, S, H qk]`, or `[S, H qk]` from prepared rows) and whether its rope dims are roped already
const QProj = struct { q_resid: Array, q: Array, roped: bool };

/// The query's projections on `x` (`act`): q_a, the q norm (q_resid), its cast and q_b. `Config.qb_rope_fused`
/// (qb_rope.zig): at a prompt's rows q_b's EXL3 linear with each head's rope dims roped in its finish, q f32 (the chain's
/// words); q_pe is then a view of it. `Config.qnorm_fused` (norm_fused.zig `qnorm`): at a prompt's rows q_a's finish runs
/// the norm and q_b's prepare, q_b (or its rope finish) reading the prepared rows. Otherwise the chain: q_a, its f32
/// copy, the norm, the cast, q_b and its f32 copy (the caller ropes the strided slice).
fn qProj(m: *const Model, g: *Graph, ly: *const Layer, x: Array, pos: u32) !QProj {
    const c = &m.cfg;
    const a = &ly.attn;
    const qk = c.qk_nope + c.qk_rope;
    if (c.qnorm_fused and c.qb_rope_fused) if (try norm_fused.qnorm(g, &a.q_a, x, a.q_a_norm, c.rms_norm_eps, &a.q_b, m.act, ly.indexed)) |r| {
        const qf: ?Array = if (c.qb_rope_fused) try qb_rope.runPrepared(g, &a.q_b, r.xp, m.act, ly.theta, pos, qk, c.qk_rope) else null;
        return .{ .q_resid = r.q orelse .{}, .q = qf orelse try norm_fused.prepared(g, &a.q_b, r.xp, m.act), .roped = qf != null };
    };
    const q_resid = try norm(g, try proj(g, &a.q_a, x), a.q_a_norm, c.rms_norm_eps);
    const qx = try g.astype(q_resid, m.act);
    const qf: ?Array = if (c.qb_rope_fused) try qb_rope.run(g, &a.q_b, qx, ly.theta, pos, qk, c.qk_rope) else null;
    return .{ .q_resid = q_resid, .q = qf orelse try proj(g, &a.q_b, qx), .roped = qf != null };
}

/// The latent and the key's rope part on `x` (`act`): c_kv f32 `[1, 1, S, lat]` and k_pe f32 `[1, 1, S, rope]`. kv_a is
/// stored padded (640 outputs in the pack): the first lat + rope are the projection's. `Config.kvnorm_fused`
/// (norm_fused.zig `kvnorm`): at a prompt's rows kv_a's finish runs the kv norm and k_pe's rope. Otherwise the chain:
/// kv_a, its f32 copy, the latent's slice and norm, the rope part's slice and rope.
fn kvProj(m: *const Model, g: *Graph, ly: *const Layer, x: Array, pos: u32) !struct { c_kv: Array, k_pe: Array } {
    const c = &m.cfg;
    const a = &ly.attn;
    const lat: c_int = @intCast(c.kv_lora_rank);
    const rope: c_int = @intCast(c.qk_rope);
    const s = ops.shape(x)[1];
    if (c.kvnorm_fused) if (try norm_fused.kvnorm(g, &a.kv_a, x, a.kv_a_norm, c.rms_norm_eps, c.kv_lora_rank, c.qk_rope, ly.theta, pos, m.act)) |r|
        return .{ .c_kv = try g.reshape(r.c_kv, &.{ 1, 1, s, lat }), .k_pe = try g.reshape(r.k_pe, &.{ 1, 1, s, rope }) };
    const ckv = try g.sliceAxis(try proj(g, &a.kv_a, x), 2, 0, lat + rope);
    const c_kv = try g.reshape(try norm(g, try g.sliceAxis(ckv, 2, 0, lat), a.kv_a_norm, c.rms_norm_eps), &.{ 1, 1, s, lat });
    const k_pe = try ropeGptj(g, try g.reshape(try g.sliceAxis(ckv, 2, lat, lat + rope), &.{ 1, 1, s, rope }), ly.theta, 1, @intCast(pos));
    return .{ .c_kv = c_kv, .k_pe = k_pe };
}

/// Layer `l`'s attention on `x` `[1, S, H]` (the input_layernorm'd collapse, in `act`) from position `pos`: the
/// projections, the latent cache's append and view, the core (below), the per-element sigmoid gate and o_proj.
/// f32 `[1, S, H]` (post_proj_norm is the hyper-connection's).
fn attention(m: *const Model, g: *Graph, ly: *const Layer, l: u32, cops: *const abi.CacheOps, cache: abi.Handle, x: Array, pos: u32, cap: ?*SelCap) !Array {
    const c = &m.cfg;
    const a = &ly.attn;
    const nh: c_int = @intCast(ly.heads);
    const nope: c_int = @intCast(c.qk_nope);
    const rope: c_int = @intCast(c.qk_rope);
    const qk: c_int = nope + rope;
    const lat: c_int = @intCast(c.kv_lora_rank);
    const vh: c_int = @intCast(c.v_head);
    const s = ops.shape(x)[1];
    const p0: c_int = @intCast(pos);

    const qq = try qProj(m, g, ly, x, pos);
    const q_resid = qq.q_resid; // [1, S, q_lora] f32 (the indexer's; under `Config.qnorm_fused` on the indexed layers alone)
    const q = try g.transpose(try g.reshape(qq.q, &.{ 1, s, nh, qk }), &.{ 0, 2, 1, 3 });
    const q_nope = try g.sliceAxis(q, 3, 0, nope);
    const q_pe = if (qq.roped) try g.sliceAxis(q, 3, nope, qk) else try ropeGptj(g, try g.sliceAxis(q, 3, nope, qk), ly.theta, 1, p0);
    const kv = try kvProj(m, g, ly, x, pos);
    const c_kv = kv.c_kv;
    const k_pe = kv.k_pe;

    var view: abi.KvView = .{};
    const st: abi.Stream = .{ .ctx = g.s.ctx };
    // Store both halves at the width the host was billed. Pool and accumulate in f32.
    const kv_dt: Dtype = switch (config_mod.kvDtype(c)) {
        .bf16 => .bfloat16,
        .f16 => .float16,
        else => .float32,
    };
    var xf: Array = .{};
    if (ly.indexed) {
        const ix = &a.indexer.?;
        xf = try g.reshape(try f32s(g, x), &.{ s, -1 });
        const tk = try g.rmsNorm(try g.matmul(xf, ix.tk), ix.tk_norm, c.rms_norm_eps);
        const k = try castTo(g, try g.concat(&.{ c_kv, k_pe }, 3), kv_dt);
        const tkc = try castTo(g, try g.reshape(tk, &.{ 1, 1, s, -1 }), kv_dt);
        if (!cops.append(cache, l, .{ .ctx = k.ctx }, .{ .ctx = tkc.ctx }, 0, st, &view).isOk()) return error.CacheAppendRefused;
    } else {
        const keep: u32 = c.sliding_window - 1 + @as(u32, @intCast(s));
        const ck = try castTo(g, c_kv, kv_dt);
        const kp = try castTo(g, k_pe, kv_dt);
        if (!cops.append_ring(cache, l, .{ .ctx = ck.ctx }, .{ .ctx = kp.ctx }, keep, c.sliding_window, c.ring(), st, &view).isOk()) return error.CacheAppendRefused;
    }
    defer cops.release(&view);
    const packed_kv = if (c.requires_affine_experts) try AffineKv.from(&view) else null;
    if (l == 0 and pos == 0 and c.requires_affine_experts) {
        if (packed_kv) |pk| {
            kit.log.info("hy4f: cache view affine {d}-bit group {d}\n", .{ pk.bits, pk.group });
        } else kit.log.info("hy4f: cache view {s}\n", .{@tagName(ops.dtype(.{ .ctx = view.k.ctx }))});
    }
    const rk: Array = .{ .ctx = view.k.ctx };
    const rv: Array = .{ .ctx = view.v.ctx };
    const t = ops.shape(rk)[2];
    const kv_start = p0 + s - t;

    var sel: ?Sel = null;
    if (ly.indexed and pos + @as(u32, @intCast(s)) > c.candidate()) {
        const ix = &a.indexer.?;
        // Cached pooling widens only the rows it needs. Avoid a full-history cast per token.
        const tks = try g.reshape(if (c.idx_cache) rv else try f32s(g, rv), &.{ t, -1 });
        const gk: GroupKeys = if (c.idx_cache and c.idx_pooli)
            try cachedGroupKeysInPlaceView(c, g, ix, cops, cache, l, tks, kv_start, p0, m.idx_pool_groups, packed_kv)
        else
            .{ .keys = if (c.idx_cache) try cachedGroupKeysView(c, g, ix, cops, cache, l, tks, kv_start, p0, m.idx_pool_groups, packed_kv) else try groupKeys(c, g, ix, tks) };
        sel = .{ .ix = ix, .x = xf, .q_resid = try g.reshape(q_resid, &.{ s, -1 }), .keys = gk.keys, .keys_all = gk.all };
    } else if (ly.indexed and c.idx_cache) try dropGroupKeys(cops, cache, l);
    const window: ?u32 = if (ly.indexed) null else c.sliding_window;
    // the drafter's capture: this layer's selection rows (the first entry naming it; later ones share it)
    var first: ?usize = null;
    if (cap) |cp| for (cp.layers, 0..) |cl, j| if (cl == l and first == null) {
        first = j;
    };
    const sel_out: ?SelOut = if (first) |j| .{ .g = cap.?.g, .from = cap.?.from, .out = &cap.?.out[j] } else null;
    // The core: the absorbed core, on `Model.attn_sparse`'s selected keys or the base path's masked pieces. kv_b in f32.
    // the un-absorb's own rows where kv_b's kernel wrote them ([1, S, H, v]; o their transposed view): `Config.gate_fused`'s
    // gate finish reads o there
    var o_rows: ?Array = null;
    const o = blk: {
        const qcat = try kvbQuery(m, g, q_nope, q_pe, a.wk); // [1, H, S, lat + rope]
        const o_lat = if (m.attn_sparse)
            try attendSparse(m, g, qcat, if (ly.indexed) rk else try g.concat(&.{ rk, rv }, 3), packed_kv, a.sinks, p0, kv_start, window, sel, sel_out)
        else pieces: {
            const vk = try f32s(g, rk);
            const vv = try f32s(g, rv);
            const keys = if (ly.indexed) vk else try g.concat(&.{ vk, vv }, 3);
            const latent = if (ly.indexed) try g.sliceAxis(vk, 3, 0, lat) else vk;
            break :pieces try attendPieces(m, g, qcat, keys, latent, a.sinks, p0, kv_start, window, sel, null, sel_out);
        };
        const un = try kvbUnabsorb(m, g, o_lat, a.wv_t); // [1, H, S, v]
        o_rows = un.rows;
        break :blk un.o;
    };
    if (first) |j| for (cap.?.layers[j + 1 ..], cap.?.out[j + 1 ..]) |cl, *ob| if (cl == l) {
        ob.* = cap.?.out[j];
    };
    // `Config.gate_fused` (gate_fused.zig): at a prompt's rows the gate's EXL3 linear, MLX's sigmoid and the product with o
    // in one finish, o read where it lies (kv_b's kernel's rows, else o's own layout) and the product in `act`, o_proj's
    // input as it is (the chain's words); otherwise the chain below
    // `Config.gate_prep_fused` (norm_fused.zig `gatePrep`): the same finish writing o_proj's prepared rows, o_proj
    // continuing from them by `linear`'s prefill tail (pg2 and split K at its tiles: `norm_fused.prepared`)
    if (c.gate_fused and c.gate_prep_fused) if (try norm_fused.gatePrep(g, &a.gate, x, o, o_rows, &a.o, m.act)) |xp| return norm_fused.prepared(g, &a.o, xp, m.act);
    if (c.gate_fused) if (try gate_fused.run(g, &a.gate, x, o, o_rows, m.act)) |fused| return proj(g, &a.o, fused);
    const flat = try g.reshape(try g.transpose(o, &.{ 0, 2, 1, 3 }), &.{ 1, s, nh * vh });
    const gated = try g.mul(flat, try g.sigmoid(try proj(g, &a.gate, x)));
    const out = try proj(g, &a.o, try g.astype(gated, m.act));
    return out;
}

// ── the MLP ──

/// A router's choice: `inds` `[T, k]` uint32, `scores` `[T, k]` f32.
pub const Routes = struct { inds: Array, scores: Array };

/// The router's f32 logits `[T, E]` of `flat` `[T, hidden]` f32. `router` `[hidden, E]` (the load's transpose): MLX's
/// matmul; fp16 (`Config.router_nax`, `router_nax.loadWeight`): `router_nax.logits`, the same values bit for bit.
pub fn routerLogits(g: *Graph, flat: Array, router: Array) !Array {
    if (ops.dtype(router) == .float16) return router_nax.logits(g, flat, router);
    return g.matmul(flat, router);
}

/// The tests' tap on every MoE layer's choice in forward order (`Routes.inds`, a new reference each; the tests free
/// them); null outside them.
pub var route_tap: ?*std.ArrayList(mlx.mlx_array) = null;

/// The router in f32 (`HYV4FlashTopkRouter`, one group): sigmoid scores, the top-k of score + bias, the unbiased
/// scores renormalized and scaled.
pub fn route(g: *Graph, x: Array, router: Array, bias: Array, k: c_int, scale: f32) !Routes {
    const xs = ops.shape(x);
    const flat = try g.reshape(try f32s(g, x), &.{ -1, xs[xs.len - 1] });
    const scores = try g.sigmoid(try routerLogits(g, flat, router));
    const order = try g.argpartition(try g.neg(try g.add(scores, bias)), k - 1, -1);
    const inds = try g.sliceAxis(order, 1, 0, k);
    const picked = try g.takeAlong(scores, inds, 1);
    const den = try g.addScalar(try g.sum(picked, -1, true), 1e-20);
    return .{ .inds = try g.astype(inds, .uint32), .scores = try g.mulScalar(try g.div(picked, den), scale) };
}

/// `Switches.router_kit`: `route` on the kit's fused router (`moeRouterTopK` at `.sigmoid_bias`, one launch over the
/// same f32 logits): MLX's sigmoid (the two-sided form, precise exp), + bias for the choice, the top-k by the largest
/// choice (the lowest index on a tie) in descending order, the unbiased scores over their sequential sum + 1e-20,
/// x `scale`, f32. Null where the kernel declines (off a GPU stream, more than 2048 experts or 32 routes).
pub fn routeKit(g: *Graph, x: Array, router: Array, bias: Array, k: c_int, scale: f32) !?Routes {
    const xs = ops.shape(x);
    const flat = try g.reshape(try f32s(g, x), &.{ -1, xs[xs.len - 1] });
    const logits = try routerLogits(g, flat, router);
    const r = (try router_kernel.moeRouterTopK(g.s, logits, bias, k, .sigmoid_bias, true, scale, .float32, 0, 0, null)) orelse return null;
    const inds = g.adopt(r.inds) catch |e| {
        _ = mlx.mlx_array_free(r.norm_scores);
        return e;
    };
    return .{ .inds = inds, .scores = try g.adopt(r.norm_scores) };
}

/// exllamav3's routed SwiGLU in f32: `min(silu(g), L) * clamp(u, -L, L)`; L = 0 is the plain SwiGLU.
pub fn swigluOut(g: *Graph, gate: Array, up: Array, limit: f32) !Array {
    const gf = try f32s(g, gate);
    const uf = try f32s(g, up);
    const sg = try g.mul(gf, try g.sigmoid(gf));
    if (!(limit > 0)) return g.mul(sg, uf);
    const lim = try g.scalar(limit, .float32);
    return g.mul(try g.minimum(sg, lim), try g.call(mlx.mlx_clip, .{ uf, try g.scalar(-limit, .float32), lim }));
}

/// Dense routed experts: each routed pair's clamped SwiGLU, summed by the routes' weights in f32. `x` `[T, D]`.
fn denseExperts(g: *Graph, d: *const DenseExperts, x: Array, inds: Array, scores: Array, k: c_int, limit: f32) !Array {
    const t = ops.shape(x)[0];
    const dim = ops.shape(x)[1];
    const ids = try g.reshape(inds, &.{t * k});
    const xr = try g.reshape(try g.repeat(x, k, 0), &.{ t * k, 1, dim });
    const gate = try g.matmul(xr, try g.transpose(try g.take(d.gate, ids, 0), &.{ 0, 2, 1 }));
    const up = try g.matmul(xr, try g.transpose(try g.take(d.up, ids, 0), &.{ 0, 2, 1 }));
    const y = try g.matmul(try swigluOut(g, gate, up, limit), try g.transpose(try g.take(d.down, ids, 0), &.{ 0, 2, 1 }));
    return g.sum(try g.mul(try g.reshape(y, &.{ t, k, dim }), try g.reshape(scores, &.{ t, k, 1 })), 1, false);
}

/// An MLP's f32 output `[1, S, H]`, `normed` where the down's finish applied the MLP post-norm already
/// (`Config.addnorm_fused`, norm_fused.zig): the caller's norm runs only where it did not (`postNorm`).
pub const Sub = struct { y: Array, normed: bool = false };

/// `sub` after its post-norm `w`: the caller's norm, or none where the finish applied it
fn postNorm(g: *Graph, sub: Sub, w: Array, eps: f32) !Array {
    return if (sub.normed) sub.y else norm(g, sub.y, w, eps);
}

/// The MLP post-norm the shared expert's down finish may run (`downOf`): its weight, and the routed experts' up as its
/// linear gives it, added before it
const Post = struct { w: Array, add: Array };

/// The down linear on its input `src` (`h` in `act`, or its prepared rows under `Config.down_prep_fused`): with `post` (the
/// shared expert's), under `Config.addnorm_fused` at a prompt's rows with the add and the MLP post-norm in its finish
/// (normed); else its f32 output for the caller's add and norm (the chain, or `linear`'s prefill tail from the prepared
/// rows)
fn downOf(m: *const Model, g: *Graph, down: *const Linear, src: norm_fused.Src, post: ?Post) !Sub {
    if (post) |pn| if (m.cfg.addnorm_fused) if (try norm_fused.rms(g, &norm_fused.addnorm, down, src, m.act, pn.add, pn.w, m.cfg.rms_norm_eps)) |y| return .{ .y = y, .normed = true };
    return .{ .y = switch (src) {
        .x => |h| try proj(g, down, h),
        .xp => |xp| try norm_fused.prepared(g, down, xp, m.act),
    } };
}

/// The SwiGLU sites: layer 0's dense MLP and each layer's shared expert
pub const MlpSite = enum { dense, shared };

/// Where `Config.down_prep_fused` runs: the shared expert (its down then takes the add and the post-norm), not
/// layer 0's dense MLP (pg2 on its plain rows is faster there).
pub fn downPrepAt(site: MlpSite) bool {
    return site == .shared;
}

/// Layer 0's dense MLP or the shared expert on `x` (`act`): `down(act(swigluOut(gate(x), up(x), 0)))`, f32 (`downOf`:
/// after the add and the MLP post-norm `post` where the down's finish ran them). Under `Config.swiglu_fused`
/// (swiglu_fused.zig) at a prompt's rows, with the gate and up turboexl3_hy4f EXL3 linears, the SwiGLU runs in up's
/// finish and the down linear reads its h as it is (the chain's words); otherwise the chain, on the same gate y.
fn swigluMlp(m: *const Model, g: *Graph, site: MlpSite, gate: *const Linear, up: *const Linear, down: *const Linear, x: Array, post: ?Post) !Sub {
    const gy = try gate.forward(g, x);
    if (m.cfg.swiglu_fused) {
        // `Config.down_prep_fused` at its sites (`downPrepAt`): the SwiGLU finish writes the down linear's prepared rows
        if (m.cfg.down_prep_fused) {
            if (!downPrepAt(site)) {
                norm_fused.down_prep_dense_skipped += 1;
            } else if (try norm_fused.downPrep(g, gate, up, down, x, gy, m.act)) |xp| return downOf(m, g, down, .{ .xp = xp }, post);
        }
        if (try swiglu_fused.run(g, gate, up, x, gy, m.act)) |h| return downOf(m, g, down, .{ .x = h }, post);
    }
    return downOf(m, g, down, .{ .x = try g.astype(try swigluOut(g, try f32s(g, gy), try proj(g, up, x), 0), m.act) }, post);
}

/// The MLP on `x` `[1, S, H]` (`act`): layer 0's dense SwiGLU, or the latent MoE (the router and the shared expert on
/// the full width, the routed experts between `routed_expert_down_proj` and `routed_expert_up_proj`). f32 `[1, S, H]`,
/// before the sandwich norm (the caller's) or after it where the down's finish ran it (`Sub.normed`).
fn mlp(m: *const Model, g: *Graph, ly: *const Layer, x: Array) !Sub {
    const c = &m.cfg;
    switch (ly.mlp) {
        .dense => |*d| {
            const y = try swigluMlp(m, g, .dense, &d.gate, &d.up, &d.down, x, null);
            return y;
        },
        .moe => |*e| {
            const s = ops.shape(x)[1];
            const k: c_int = @intCast(c.top_k);
            const r = (if (c.sw.router_kit) try routeKit(g, x, e.router, e.bias, k, c.routed_scale) else null) orelse try route(g, x, e.router, e.bias, k, c.routed_scale);
            if (route_tap) |t| {
                var ref = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&ref, r.inds);
                t.append(gpa, ref) catch |err| {
                    _ = mlx.mlx_array_free(ref);
                    return err;
                };
            }
            const lat = try g.astype(try proj(g, &e.down_r, x), m.act); // [1, S, routed]
            const routed = if (e.dense) |*d|
                try denseExperts(g, d, try g.reshape(try f32s(g, lat), &.{ s, -1 }), r.inds, r.scores, k, c.swiglu_limit)
            else
                try moe.routedSum(&e.experts, g, lat, try g.reshape(r.inds, &.{ 1, s, k }), try g.reshape(try g.astype(r.scores, m.act), &.{ 1, s, k }));
            // the routed experts' up as its linear gives it (`act`): `Config.addnorm_fused`'s add reads it, the chain its f32 copy
            const up_y = try e.up_r.forward(g, try g.astype(try g.reshape(routed, &.{ 1, s, -1 }), m.act));
            const up = try f32s(g, up_y);
            const shared = try swigluMlp(m, g, .shared, &e.sh_gate, &e.sh_up, &e.sh_down, x, .{ .w = e.post_norm, .add = up_y });
            if (shared.normed) return shared;
            return .{ .y = try g.add(up, shared.y) };
        },
    }
}

// ── one slot ──

/// One slot's `rows` tokens from `pos`: the final normed hidden `[rows, H]` f32. `ids` `[rows]` uint32; `fwd` the
/// forward's Engram rows (null: no Engram served); `cap` the indexer's selection rows the drafter keeps (null: none).
/// `HY4F_DUMP_EVERY`'s line a forward (dump.zig): the fused finishes' calls and refusals (gate_fused, qb_rope,
/// swiglu_fused; and norm_fused.zig's: the add-norm, q norm, kv norm, down prepare and gate prepare finishes) and
/// this plugin's turboexl3 pg2 launches (the finishes' launches under `Config.pg2_arms`), this forward's (the counts since
/// the last line) and since load. Counted as the graph is built, so this forward's calls.
var dump_last: [17]u64 = @splat(0);

fn dumpArms(pos: u32, rows: c_int) void {
    const nf = norm_fused;
    const now = [_]u64{ gate_fused.calls, gate_fused.declined, qb_rope.calls, qb_rope.declined, swiglu_fused.calls, swiglu_fused.declined, t3.pgemm.calls.get().*.load(.monotonic), nf.addnorm.calls, nf.addnorm.declined, nf.qnorm_count.calls, nf.qnorm_count.declined, nf.kvnorm_count.calls, nf.kvnorm_count.declined, nf.down_prep.calls, nf.down_prep.declined, nf.gate_prep.calls, nf.gate_prep.declined };
    var d: [now.len]u64 = undefined;
    for (&d, now, dump_last) |*o, n, l| o.* = n - l;
    dump_last = now;
    kit.log.info("hy4f: dump arms pos={d} rows={d} this forward: gate {d} declined {d}, qrope {d} declined {d}, swiglu {d} declined {d}, pg2 launches {d}; norms: addnorm {d} declined {d}, qnorm {d} declined {d}, kvnorm {d} declined {d}, down_prep {d} declined {d}, gate_prep {d} declined {d}; since load: pg2 launches {d}\n", .{ pos, rows, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], d[16], now[6] });
}

/// Tests only: called before each layer of a forward (`l` its index) and before the head (`l` = the layer count), at
/// prompt cadence 0 after the layer before has been evaluated: the working-set attribution's probe
/// (src/ws_attr_test.zig).
pub var layer_probe: ?*const fn (l: u32) void = null;

pub fn embedRows(m: *const Model, g: *Graph, ids: Array) !Array {
    if (m.embed_quant) |*table| return kit.bases.blocks.embed.gatherRows(g, table, ids, m.act);
    return g.take(m.embed, ids, 0);
}

pub fn slot(m: *const Model, parent: *Graph, cops: *const abi.CacheOps, cache: abi.Handle, ids: Array, pos: u32, fwd: ?engram.Fwd, cap: ?*SelCap) !Array {
    // the kept group keys' buffers grown in their own step, before this forward's graph
    try growGroupKeys(&m.cfg, m.s, cops, cache, pos + @as(u32, @intCast(ops.shape(ids)[0])));
    defer inflightDone();
    if (m.hc_fused) return slotFused(m, parent, cops, cache, ids, pos, fwd, cap);
    const c = &m.cfg;
    const hs: c_int = @intCast(c.hidden_size);
    const s: c_int = @intCast(ops.shape(ids)[0]);
    const dump_dir = dump.dir(pos);
    var streams = blk: {
        var t = parent.scope();
        defer t.deinit();
        const e = try f32s(&t, try t.reshape(try embedRows(m, &t, ids), &.{ 1, s, 1, hs }));
        break :blk try parent.keep(try t.contiguous(try t.broadcast(e, &.{ 1, s, H4, hs })));
    };
    // The streams between layers: each layer's output lives in its own graph until the next layer has read it.
    var held = parent.scope();
    defer held.deinit();
    // `Switches.reuse`: a prompt forward's runs of same-kind layers hold their buffers in MLX's cache.
    pf_reuse.begin(c, s > 1, @intCast(s), pos);
    defer pf_reuse.end(c);
    for (m.layers, 0..) |*ly, li| {
        const l: u32 = @intCast(li);
        if (layer_probe) |f| f(l);
        pf_reuse.layer(c, l);
        var next = parent.scope();
        streams = layer(m, &next, ly, l, cops, cache, streams, pos, fwd, cap) catch |e| {
            next.deinit();
            return e;
        };
        held.deinit();
        held = next;
        if (dump_dir) |d| if (dump.wants(l)) {
            var nb: [32]u8 = undefined;
            try dump.write(d, pos, try std.fmt.bufPrint(&nb, "layer{d}", .{l}), try held.reshape(streams, &.{ s, H4 * hs }), m.s);
        };
    }
    if (layer_probe) |f| f(@intCast(m.layers.len));
    var t = parent.scope();
    defer t.deinit();
    const y = try hcHead(c, &t, &m.hc_head, streams);
    const normed = try norm(&t, try t.reshape(y, &.{ s, hs }), m.norm, c.rms_norm_eps);
    if (dump_dir) |d| {
        try dump.write(d, pos, "final", normed, m.s);
        if (dump.every()) dumpArms(pos, s);
    }
    return parent.keep(normed);
}

/// Layer `l` on the streams `[1, S, 4, H]` f32 entering it: Engram (where the layer has one), the attention site,
/// the MLP site. The streams leaving it, kept in `parent`.
pub fn layer(m: *const Model, parent: *Graph, ly: *const Layer, l: u32, cops: *const abi.CacheOps, cache: abi.Handle, input: Array, pos: u32, fwd: ?engram.Fwd, cap: ?*SelCap) !Array {
    const c = &m.cfg;
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const s = ops.shape(input)[1];
    var streams = input;
    if (c.engram[l]) {
        streams = try engram.apply(fwd, g, l, streams);
    }
    const am = try hcMix(c, g, &ly.attn_hc, streams);
    const xa = try g.astype(try norm(g, am.y, ly.in_norm, c.rms_norm_eps), m.act);
    const a = try attention(m, g, ly, l, cops, cache, xa, pos, cap);
    streams = try hcApply(g, streams, am.post, try norm(g, a, ly.attn.post_norm, c.rms_norm_eps));
    const mm = try hcMix(c, g, &ly.mlp_hc, streams);
    const xm = try g.astype(try norm(g, mm.y, ly.post_attn_norm, c.rms_norm_eps), m.act);
    const y = try mlp(m, g, ly, xm);
    const post_norm = switch (ly.mlp) {
        .dense => |d| d.post_norm,
        .moe => |e| e.post_norm,
    };
    const out = try hcApply(g, streams, mm.post, try postNorm(g, y, post_norm, c.rms_norm_eps));
    // A prompt layer's output evaluated before the next layer is built, or handed to the GPU (`Switches.cadence`);
    // affine decode uses the same bounded overlap. The attribution probe evaluates each layer for its own peak.
    if (s > 1 or config_mod.pipelineDecode(c)) try promptEnd(c, &.{out}) else if (layer_probe != null) try ops.eval(out);
    return parent.keep(out);
}

/// The prompt pass's evals since the load, by kind (the switch's proofs read them): evaluated with the host's wait,
/// handed to the GPU without it.
pub var pf_evals: struct { waits: u64 = 0, commits: u64 = 0, depth_waits: u64 = 0 } = .{};

/// A prompt layer's end, `Switches.cadence` (`Config.sw.cadence`), on its output `outs` (the streams; on the fused
/// path's one-launch rows the pending expand's three arrays). 0: `outs` evaluated, the host waiting for it. 1:
/// `outs` handed to the GPU without the wait at every layer (as glm53f's prompt cadence does), so the GPU runs a
/// layer while the host builds the next. The same arrays by the same kernels in the same order on one stream: where the
/// graph is cut moves no value. The host waits where it reads a value (an attention call's pieces, the engine's read
/// of the logits). Under 1 a committed layer's buffers stay held until its GPU work completes, so the depth is bounded:
/// before it commits a layer the host waits for the layer `config.prompt_inflight` + 1 layers back (layer l - k before
/// layer l + 1, as `Switches.sel_depth` bounds the selection pieces), so at most k + 1 layers' work is in flight, which
/// the working set prices (`config.forwardBytes`).
/// copied_from: CommunityServe/plugins plugins/glm53f/src/table_forward.zig (the cadence test at :120,
/// `evalWith` and `asyncEval` at :652-674) and plugins/turboexl3_glm53f/src/tail_eval.zig (`due`, `commit`);
/// edits: no conv states (the Engram history is a host value written after the forward), one switch for both.
fn promptEnd(c: *const Config, outs: []const Array) !void {
    if (c.sw.cadence == 1) {
        // the oldest committed layer waited for once k + 1 are on the GPU, so this one makes at most k + 1
        if (inflight_n == inflight.len) {
            const e = &inflight[0];
            try ops.evalMany(e.outs[0..e.n]);
            e.free();
            std.mem.copyForwards(Inflight, inflight[0 .. inflight.len - 1], inflight[1..]);
            inflight_n -= 1;
            pf_evals.depth_waits += 1;
        }
        try commit(outs);
        var e: Inflight = .{ .n = @min(outs.len, 3) };
        for (outs[0..e.n], e.outs[0..e.n]) |o, *r| r.* = try newRef(o);
        inflight[inflight_n] = e;
        inflight_n += 1;
        return;
    }
    pf_evals.waits += 1;
    return if (outs.len == 1) ops.eval(outs[0]) else ops.evalMany(outs);
}

/// One committed layer's outputs, a reference each (`promptEnd`).
const Inflight = struct {
    outs: [3]Array = undefined,
    n: usize = 0,
    fn free(e: *Inflight) void {
        for (e.outs[0..e.n]) |o| _ = mlx.mlx_array_free(.{ .ctx = o.ctx });
        e.n = 0;
    }
};

/// The layers committed and not yet waited for, oldest first (at most `config.prompt_inflight` + 1).
var inflight: [config_mod.prompt_inflight + 1]Inflight = @splat(.{});
var inflight_n: usize = 0;

/// A new reference on `x`.
fn newRef(x: Array) !Array {
    var r = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&r, .{ .ctx = x.ctx }));
    return .{ .ctx = r.ctx };
}

/// A forward's end: the references on its committed layers dropped (the arrays stay until their work completes).
fn inflightDone() void {
    for (inflight[0..inflight_n]) |*e| e.free();
    inflight_n = 0;
}

/// `outs` (their graph) handed to the GPU without the host's wait.
fn commit(outs: []const Array) !void {
    const v = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_async_eval(v));
    if (pf_evals.commits == 0) kit.log.info("hy4f: overlapping GPU execution with preparation of the next layer\n", .{});
    pf_evals.commits += 1;
}

// ── the fused hyper-connections (`Model.hc_fused`) ──

/// The streams between two sublayers on the fused path: whole `[1, S, 4, H]` f32, or (up to `hc.pre_max_rows` rows) the
/// streams with the last sublayer's expand still pending.
pub const Streams = union(enum) { full: Array, deferred: hc_mod.Deferred };

fn hcEps(c: *const Config) hc_mod.Eps {
    return .{ .hc_rms = c.rms_norm_eps, .norm = c.rms_norm_eps, .hc = c.hc_eps, .magnitude = c.hc_magnitude };
}

/// The whole streams `st` stands for.
fn whole(g: *Graph, st: Streams) !Array {
    return switch (st) {
        .full => |a| a,
        .deferred => |d| hc_mod.materialize(g, d),
    };
}

/// A site's sublayer input (normed by `nw`, in `act`) and what its expand needs: the post gates and the input stream.
const Site = struct { x: Array, post: Array, h: Array };

/// A site's collapse: one launch (`hc.pre`, or `hc.onepass` under `Model.hc_onepass` where it serves; each also writes
/// a pending expand) on `one`, else the mixes, the collapse launch and the norm.
fn siteIn(m: *const Model, g: *Graph, st: Streams, hc: *const Hc, nw: Array, one: bool) !Site {
    const c = &m.cfg;
    if (one and onepassOn(m, st)) {
        const p = switch (st) {
            .full => |a| try hc_mod.onepass(g, a, null, hc, nw, m.act, hcEps(c)),
            .deferred => |d| try hc_mod.onepass(g, null, d, hc, nw, m.act, hcEps(c)),
        };
        return .{ .x = p.normed, .post = p.post, .h = p.h };
    }
    if (one) {
        const p = switch (st) {
            .full => |a| try hc_mod.pre(g, a, null, hc, nw, m.act, hcEps(c), false),
            .deferred => |d| try hc_mod.pre(g, null, d, hc, nw, m.act, hcEps(c), false),
        };
        return .{ .x = p.normed, .post = p.post, .h = p.h };
    }
    const sw = try whole(g, st);
    const cl = try hc_mod.collapse(g, sw, try hc_mod.mixes(g, sw, hc, hcEps(c), false), hc, hcEps(c), false);
    return .{ .x = try g.astype(try norm(g, cl.y, nw, c.rms_norm_eps), m.act), .post = cl.post, .h = sw };
}

/// Whether a site on `st` takes `hc.onepass` (`Model.hc_onepass`).
fn onepassOn(m: *const Model, st: Streams) bool {
    if (!m.hc_onepass) return false;
    const h = switch (st) {
        .full => |a| a,
        .deferred => |d| d.h,
    };
    return hc_mod.onepassExact(m.s, ops.shape(h), ops.dtype(h));
}

/// The streams after a site whose sublayer gave `y` (after its post norm): the expand left to the next `hc.pre` on
/// `one`, else applied.
fn siteOut(g: *Graph, one: bool, in: Site, y: Array) !Streams {
    if (one) return .{ .deferred = .{ .y = y, .post = in.post, .h = in.h } };
    return .{ .full = try hc_mod.expand(g, in.h, in.post, y) };
}

fn keepStreams(g: *Graph, st: Streams) !Streams {
    return switch (st) {
        .full => |a| .{ .full = try g.keep(a) },
        .deferred => |d| .{ .deferred = .{ .y = try g.keep(d.y), .post = try g.keep(d.post), .h = try g.keep(d.h) } },
    };
}

/// `slot` with the fused hyper-connections: up to `hc.pre_max_rows` rows each site is one launch (the expand deferred
/// into the next), else mixes, collapse and expand launches.
fn slotFused(m: *const Model, parent: *Graph, cops: *const abi.CacheOps, cache: abi.Handle, ids: Array, pos: u32, fwd: ?engram.Fwd, cap: ?*SelCap) !Array {
    const c = &m.cfg;
    const hs: c_int = @intCast(c.hidden_size);
    const s: c_int = @intCast(ops.shape(ids)[0]);
    const dump_dir = dump.dir(pos);
    const streams = blk: {
        var t = parent.scope();
        defer t.deinit();
        const e = try f32s(&t, try t.reshape(try embedRows(m, &t, ids), &.{ 1, s, 1, hs }));
        break :blk try parent.keep(try t.contiguous(try t.broadcast(e, &.{ 1, s, H4, hs })));
    };
    const pre1 = hc_mod.rowsServe(m.s, &.{ 1, s, H4, hs }, .float32);
    // the sites' expands deferred: `hc.pre`'s rows, or `hc.onepass`' (`Model.hc_onepass`)
    const one = pre1 or (m.hc_onepass and hc_mod.onepassExact(m.s, &.{ 1, s, H4, hs }, .float32));
    var st: Streams = .{ .full = streams };
    var held = parent.scope();
    defer held.deinit();
    // `Switches.reuse`, as `slot`.
    pf_reuse.begin(c, s > 1, @intCast(s), pos);
    defer pf_reuse.end(c);
    for (m.layers, 0..) |*ly, li| {
        const l: u32 = @intCast(li);
        if (layer_probe) |f| f(l);
        pf_reuse.layer(c, l);
        var next = parent.scope();
        st = layerFused(m, &next, ly, l, cops, cache, st, pos, fwd, one, cap) catch |e| {
            next.deinit();
            return e;
        };
        held.deinit();
        held = next;
        if (dump_dir) |d| if (dump.wants(l)) {
            var nb: [32]u8 = undefined;
            try dump.write(d, pos, try std.fmt.bufPrint(&nb, "layer{d}", .{l}), try held.reshape(try whole(&held, st), &.{ s, H4 * hs }), m.s);
        };
    }
    if (layer_probe) |f| f(@intCast(m.layers.len));
    var t = parent.scope();
    defer t.deinit();
    const ep = hcEps(c);
    const normed = if (pre1) blk: {
        const p = switch (st) {
            .full => |a| try hc_mod.pre(&t, a, null, &m.hc_head, m.norm, .float32, ep, true),
            .deferred => |d| try hc_mod.pre(&t, null, d, &m.hc_head, m.norm, .float32, ep, true),
        };
        break :blk try t.reshape(p.normed, &.{ s, hs });
    } else blk: {
        const sw = try whole(&t, st);
        const cl = try hc_mod.collapse(&t, sw, try hc_mod.mixes(&t, sw, &m.hc_head, ep, true), &m.hc_head, ep, true);
        break :blk try norm(&t, try t.reshape(cl.y, &.{ s, hs }), m.norm, c.rms_norm_eps);
    };
    if (dump_dir) |d| {
        try dump.write(d, pos, "final", normed, m.s);
        if (dump.every()) dumpArms(pos, s);
    }
    return parent.keep(normed);
}

/// `layer` with the fused hyper-connections, on and to `Streams`.
fn layerFused(m: *const Model, parent: *Graph, ly: *const Layer, l: u32, cops: *const abi.CacheOps, cache: abi.Handle, input: Streams, pos: u32, fwd: ?engram.Fwd, one: bool, cap: ?*SelCap) !Streams {
    const c = &m.cfg;
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var st = input;
    // An Engram layer adds to the whole streams: the pending expand is written first.
    if (c.engram[l]) {
        const sw = if (hc_mod.fault == .stale_engram and st == .deferred) st.deferred.h else try whole(g, st);
        st = .{ .full = try engram.apply(fwd, g, l, sw) };
    }
    const ai = try siteIn(m, g, st, &ly.attn_hc, ly.in_norm, one);
    const a = try attention(m, g, ly, l, cops, cache, ai.x, pos, cap);
    const an = try norm(g, a, ly.attn.post_norm, c.rms_norm_eps);
    st = try siteOut(g, one, ai, an);
    const mi = try siteIn(m, g, st, &ly.mlp_hc, ly.post_attn_norm, one);
    const y = try mlp(m, g, ly, mi.x);
    const post_norm = switch (ly.mlp) {
        .dense => |d| d.post_norm,
        .moe => |e| e.post_norm,
    };
    const yn = try postNorm(g, y, post_norm, c.rms_norm_eps);
    st = try siteOut(g, one, mi, yn);
    // A prompt layer's end as `layer`'s (`promptEnd`: evaluated, or handed to the GPU under `Switches.cadence`); affine
    // decode uses the same bounded overlap. The attribution probe evaluates each layer for its own peak.
    if (ops.shape(ai.x)[1] > 1 or config_mod.pipelineDecode(c)) switch (st) {
        .full => |w| try promptEnd(c, &.{w}),
        .deferred => |d| try promptEnd(c, &.{ d.y, d.post, d.h }),
    } else if (layer_probe != null) switch (st) {
        .full => |w| try ops.eval(w),
        .deferred => |d| try ops.evalMany(&.{ d.y, d.post, d.h }),
    };
    return keepStreams(parent, st);
}

/// The head over `h` `[R, H]` f32: f32 logits `[R, vocab]`.
pub fn head(m: *const Model, parent: *Graph, h: Array) !Array {
    var t = parent.scope();
    defer t.deinit();
    const x = try t.astype(h, m.act);
    if (m.fast_head.ctx != null and mlx.streamIsGpu(t.s)) {
        if (try small_gemv.gemvF32(&t, x, m.fast_head)) |y| return parent.keep(y);
    }
    return parent.keep(try proj(&t, &m.head, x));
}
