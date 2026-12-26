//! DSA Sparse MQA Attention (`*` mixer) + Lightning Indexer (completely NoPE):
//! - MQA (`1` KV head, `head_dim = 256`, `sm_scale = 1 / sqrt(head_dim)`)
//! - Packs `[K, k_idx]` into `CacheOps.append` (`k_dim = head_dim + index_head_dim` when `.full`, else `head_dim`)
//! - Dense causal SDPA when `T_all <= index_topk` or `sharing == .off`
//! - Exact Lightning Indexer top-`index_topk` causal selection + sparse MQA attention when `T_all > index_topk`
//! - Supports `sharing`: `.full` (computes & publishes top-k), `.shared` (reuses prior `.full` top-k), `.off` (dense).
//! copied_from: mlx-serve src/plugins/nemochonk/dsa.zig at 18091d328, imports rewired to the plugin kit, tests left out.

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const fusedSdpa256Prefill = @import("mlx_serve").blocks.attention.attn256.fusedSdpa256Prefill;
const config = @import("../config.zig");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const levers = @import("levers.zig");
const prompt_kernels = @import("prompt_kernels.zig");
const decode_rows = @import("decode_rows.zig");
const Rank = @import("tp.zig").Rank;

const Array = mlx.mlx_array;
const ProfileHook = @import("profile.zig").Hook;
const INDEXER_Q_TILE: c_int = 512;

fn selectTile(sc: *Scope, q: Array, keys: Array, col: c_int, wp: Array, scale: f32, offset: c_int, k_top: c_int, profile: ProfileHook) !Array {
    const nax = if (levers.active.score == .nax) try prompt_kernels.scoreNax(sc, q, keys, col, wp, scale, offset) else null;
    const scores = nax orelse try kernels.dsaIndexerScoresProfile(sc, q, keys, col, wp, scale, offset, profile);
    if (levers.active.top == .count) if (try prompt_kernels.pickTop(sc, scores, k_top)) |indices| return indices;
    const neg_scores = try sc.neg(scores);
    var part_raw = mlx.mlx_array_new();
    const part = try sc.res(mlx.mlx_argpartition_axis(&part_raw, neg_scores, k_top - 1, -1, sc.s), &part_raw);
    return sc.slice(part, 1, 0, k_top);
}

/// Compute Lightning Indexer top-`k_top` causal token indices `[T, k_top]` (uint32) in FP32.
/// Tiles query rows in blocks of `INDEXER_Q_TILE` so score buffers stay bounded (`<= 32 MB` at 16K ctx).
fn selectIndexerTopk(
    sc: *Scope,
    cfg: *const config.Config,
    ix: *const weights.IndexerWeights,
    x: Array,
    wp_pre: ?Array,
    view_k: Array,
    k_col_offset: c_int,
    offset: c_int,
    t: c_int,
    profile: ProfileHook,
) !Array {
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const k_top: c_int = @intCast(cfg.dsa_topk);

    // q_idx = wq_b(LayerNorm(x, q_input_norm, eps_idx)) -> [T, H_idx, D_idx]
    var qn_raw = mlx.mlx_array_new();
    const q_in = try sc.res(mlx.mlx_fast_layer_norm(&qn_raw, x, ix.q_input_norm_w, ix.q_input_norm_b, cfg.dsa_norm_eps, sc.s), &qn_raw);
    const q_proj = try ix.wq_b.forward(sc, q_in);
    const q_3d = try sc.reshape(q_proj, &.{ t, h_idx, d_idx });

    // weights_proj(x) -> [1, T, H_idx]; fused kernel applies `1 / sqrt(D_idx * H_idx)` + causal mask.
    const wp = wp_pre orelse try ix.weights_proj.forward(sc, x);
    const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.dsa_index_head_dim * cfg.dsa_index_heads)));

    if (t <= INDEXER_Q_TILE) {
        return selectTile(sc, q_3d, view_k, k_col_offset, wp, w_scale, offset, k_top, profile);
    }

    const n_tiles: usize = @intCast(@divTrunc(t + INDEXER_Q_TILE - 1, INDEXER_Q_TILE));
    const parts = try sc.a.alloc(Array, n_tiles);
    defer sc.a.free(parts);
    var q0: c_int = 0;
    var ci: usize = 0;
    while (q0 < t) : (ci += 1) {
        const q1 = @min(q0 + INDEXER_Q_TILE, t);
        const q_tile = try sc.slice(q_3d, 0, q0, q1);
        const w_tile = try sc.slice(wp, 1, q0, q1);
        parts[ci] = try selectTile(sc, q_tile, view_k, k_col_offset, w_tile, w_scale, offset + q0, k_top, profile);
        q0 = q1;
    }
    return sc.concat(parts, 0);
}

const Projections = struct {
    x: Array,
    q: Array,
    k: Array,
    v: Array,
    wp: ?Array,
};

fn slotSlice(sc: *Scope, arr: Array, slots: usize, idx: usize) !Array {
    if (slots == 1) return arr;
    const start: c_int = @intCast(idx);
    return sc.slice(arr, 0, start, start + 1);
}

/// The projections of `input` `[B, T, H]`, with the indexer's keys packed behind `k` where the layer has its own.
fn project(sc: *Scope, cfg: *const config.Config, spec: config.BlockSpec, w: *const weights.DsaWeights, input: Array) !Projections {
    const sh = mlx.getShape(input);
    const b: c_int = sh[0];
    const t: c_int = sh[1];
    const h_q: c_int = @intCast(cfg.num_attention_heads);
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const h_idx: c_int = @intCast(cfg.dsa_index_heads);

    // 1. Batched QKV (+ optional indexer wk & weights_proj) projections (NoPE).
    const q_dim = h_q * hd;
    const kv_dim = h_kv * hd;
    var q_raw: Array = undefined;
    var k_raw: Array = undefined;
    var v_raw: Array = undefined;
    var ik_raw_pre: ?Array = null;
    var wp_pre: ?Array = null;
    if (w.qkv_proj.w.ctx != null) {
        const all = try w.qkv_proj.forward(sc, input);
        const qkv_end = q_dim + 2 * kv_dim;
        q_raw = try sc.slice(all, 2, 0, q_dim);
        k_raw = try sc.slice(all, 2, q_dim, q_dim + kv_dim);
        v_raw = try sc.slice(all, 2, q_dim + kv_dim, qkv_end);
        if (w.qkv_includes_idx) {
            ik_raw_pre = try sc.slice(all, 2, qkv_end, qkv_end + d_idx);
            wp_pre = try sc.slice(all, 2, qkv_end + d_idx, qkv_end + d_idx + h_idx);
        }
    } else {
        q_raw = try w.wq.forward(sc, input);
        k_raw = try w.wk.forward(sc, input);
        v_raw = try w.wv.forward(sc, input);
    }

    const k = try sc.transpose(try sc.reshape(k_raw, &.{ b, t, h_kv, hd }), &.{ 0, 2, 1, 3 });
    const v = try sc.transpose(try sc.reshape(v_raw, &.{ b, t, h_kv, hd }), &.{ 0, 2, 1, 3 });

    // 2. Pack indexer K into `k` across the whole batch when `sharing == .full`.
    const k_to_cache = if (spec.dsa_sharing == .full) blk: {
        const ix = &w.indexer.?;
        const ik_raw = ik_raw_pre orelse try ix.wk.forward(sc, input);
        var ikn_raw = mlx.mlx_array_new();
        const ikn = try sc.res(mlx.mlx_fast_layer_norm(&ikn_raw, ik_raw, ix.k_norm_w, ix.k_norm_b, cfg.dsa_norm_eps, sc.s), &ikn_raw);
        const ikn_cast = if (mlx.mlx_array_dtype(ikn) == mlx.mlx_array_dtype(k)) ikn else try sc.astype(ikn, mlx.mlx_array_dtype(k));
        const ik_4d = try sc.reshape(ikn_cast, &.{ b, h_kv, t, d_idx });
        break :blk try sc.concat(&.{ k, ik_4d }, 3);
    } else k;
    return .{ .x = input, .q = q_raw, .k = k_to_cache, .v = v, .wp = wp_pre };
}

/// Project the batch together. Each slot has its own KV length and shared indexer result.
pub fn forward(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    input: Array,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    positions: []const u32,
    topk: []?Array,
    parts: []Array,
    rank: Rank,
    profile: ProfileHook,
) !Array {
    const sh = mlx.getShape(input);
    const t: c_int = sh[1];
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const proj = try project(sc, cfg, spec, w, input);
    if (levers.active.users and spec.dsa_sharing != .off and h_kv == 1 and hd == 256 and t <= decode_rows.MAX_ROWS and
        caches.len <= decode_rows.MAX_USERS and mlx.mlx_array_dtype(proj.q) == .bfloat16 and kernels.useMetal(sc.s))
        return rank.projectSum(sc, &w.wo, try attendTogether(sc, cfg, spec, w, proj, ops, caches, layer, positions, topk, profile));
    for (caches, positions, 0..) |cache, pos, i| {
        parts[i] = try attend(sc, cfg, spec, w, proj, caches.len, i, ops, cache, layer, pos, &topk[i], profile);
        if (profile) |p| try p.end(.dsa_attention, parts[i]);
    }
    return rank.projectSum(sc, &w.wo, if (caches.len == 1) parts[0] else try sc.concat(parts, 0));
}

/// `attend` for the new rows of every user: all cache appends first, then one launch over all of them.
fn attendTogether(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    proj: Projections,
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    layer: u32,
    positions: []const u32,
    topk: []?Array,
    profile: ProfileHook,
) !Array {
    const t: c_int = mlx.getShape(proj.q)[1];
    const k_top: c_int = @intCast(cfg.dsa_topk);
    var views: [decode_rows.MAX_USERS]abi.KvView = undefined;
    var held: usize = 0;
    defer for (views[0..held]) |*view| ops.release(view);
    for (caches, 0..) |cache, i| {
        const k = try slotSlice(sc, proj.k, caches.len, i);
        const v = try slotSlice(sc, proj.v, caches.len, i);
        views[i] = .{};
        if (!ops.append(cache, layer, .{ .ctx = k.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = sc.s.ctx }, &views[i]).isOk())
            return error.CacheOpFailed;
        held += 1;
    }
    var users: [decode_rows.MAX_USERS]decode_rows.User = undefined;
    for (views[0..held], positions, 0..) |view, pos, i| {
        const keys: Array = .{ .ctx = view.k.ctx };
        const sparse = mlx.getShape(keys)[2] > k_top;
        if (spec.dsa_sharing == .full) {
            if (topk[i]) |prev| _ = mlx.mlx_array_free(prev);
            topk[i] = null;
            if (sparse) {
                const x = try slotSlice(sc, proj.x, caches.len, i);
                const wp = if (proj.wp) |all| try slotSlice(sc, all, caches.len, i) else null;
                topk[i] = sc.out(try selectIndexerTopk(sc, cfg, &w.indexer.?, x, wp, keys, @intCast(cfg.head_dim), @intCast(pos), t, profile));
            }
        }
        users[i] = .{
            .keys = keys,
            .values = .{ .ctx = view.v.ctx },
            .picks = if (sparse) topk[i] orelse return error.MissingSharedIndexerTopk else null,
        };
    }
    const out = try decode_rows.attend(sc, proj.q, users[0..held], k_top, 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim))));
    if (profile) |p| try p.end(.dsa_attention, out);
    return out;
}

/// A request's new rows in a `[1, R, H]` input the requests lie in one after the other.
pub const Tail = struct { cache: abi.Handle, first: u32, rows: u32 };

/// The head's layer over the rows of several requests: every row joins its request's cache, and only the last one of each
/// attends: `[tails, 1, H]`. With `attends` off no row does, and nothing comes back.
pub fn forwardTails(
    sc: *Scope,
    cfg: *const config.Config,
    w: *const weights.DsaWeights,
    input: Array,
    ops: *const abi.CacheOps,
    tails: []const Tail,
    attends: bool,
    rank: Rank,
) !Array {
    const spec: config.BlockSpec = .{ .mixer = .dsa, .dsa_sharing = .full };
    const proj = try project(sc, cfg, spec, w, input);
    const k_top: c_int = @intCast(cfg.dsa_topk);
    const hd: c_int = @intCast(cfg.head_dim);
    const dt = mlx.mlx_array_dtype(proj.q);
    const together = cfg.num_key_value_heads == 1 and hd == 256 and dt == .bfloat16 and kernels.useMetal(sc.s);
    if (tails.len > decode_rows.MAX_USERS) return error.TooManyUsers;
    var parts: [decode_rows.MAX_USERS]Array = undefined;
    var users: [decode_rows.MAX_USERS]decode_rows.User = undefined;
    var views: [decode_rows.MAX_USERS]abi.KvView = undefined;
    var held: usize = 0;
    defer for (views[0..held]) |*seen| ops.release(seen);
    for (tails, 0..) |t, i| {
        const lo: c_int = @intCast(t.first);
        const hi: c_int = @intCast(t.first + t.rows);
        const held_before: u32 = @intCast(ops.len(t.cache, 0));
        const own: Projections = .{
            .x = try sc.slice(proj.x, 1, lo, hi),
            .q = try sc.slice(proj.q, 1, lo, hi),
            .k = try sc.slice(proj.k, 2, lo, hi),
            .v = try sc.slice(proj.v, 2, lo, hi),
            .wp = if (proj.wp) |all| try sc.slice(all, 1, lo, hi) else null,
        };
        if (attends and !together) {
            var topk: ?Array = null;
            defer if (topk) |x| {
                _ = mlx.mlx_array_free(x);
            };
            const y = try attend(sc, cfg, spec, w, own, 1, 0, ops, t.cache, 0, held_before, &topk, null);
            parts[i] = try sc.slice(y, 1, hi - lo - 1, hi - lo);
            continue;
        }
        views[i] = .{};
        if (!ops.append(t.cache, 0, .{ .ctx = own.k.ctx }, .{ .ctx = own.v.ctx }, 0, .{ .ctx = sc.s.ctx }, &views[i]).isOk())
            return error.CacheOpFailed;
        held += 1;
        if (!attends) continue;
        const keys: Array = .{ .ctx = views[i].k.ctx };
        const all = mlx.getShape(keys)[2];
        parts[i] = try sc.slice(own.q, 1, hi - lo - 1, hi - lo);
        const last_x = try sc.slice(own.x, 1, hi - lo - 1, hi - lo);
        const last_wp = if (own.wp) |x| try sc.slice(x, 1, hi - lo - 1, hi - lo) else null;
        users[i] = .{
            .keys = keys,
            .values = .{ .ctx = views[i].v.ctx },
            .picks = if (all > k_top) try selectIndexerTopk(sc, cfg, &w.indexer.?, last_x, last_wp, keys, hd, all - 1, 1, null) else null,
        };
    }
    if (!attends) return .{};
    const joined = if (tails.len == 1) parts[0] else try sc.concat(parts[0..tails.len], 0);
    const y = if (together) try decode_rows.attend(sc, joined, users[0..tails.len], k_top, 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)))) else joined;
    return rank.projectSum(sc, &w.wo, y);
}

fn attend(
    sc: *Scope,
    cfg: *const config.Config,
    spec: config.BlockSpec,
    w: *const weights.DsaWeights,
    proj: Projections,
    slots: usize,
    slot_i: usize,
    ops: *const abi.CacheOps,
    cache: abi.Handle,
    layer: u32,
    offset: u32,
    shared_topk: *?Array,
    profile: ProfileHook,
) !Array {
    const q_raw = try slotSlice(sc, proj.q, slots, slot_i);
    const k_to_cache = try slotSlice(sc, proj.k, slots, slot_i);
    const v = try slotSlice(sc, proj.v, slots, slot_i);
    const t: c_int = mlx.getShape(q_raw)[1];
    const h_q: c_int = @intCast(cfg.num_attention_heads);
    const h_kv: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const d_idx: c_int = @intCast(cfg.dsa_index_head_dim);
    const sm_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const none = Array{ .ctx = null };

    var view: abi.KvView = .{};
    if (!ops.append(cache, layer, .{ .ctx = k_to_cache.ctx }, .{ .ctx = v.ctx }, 0, .{ .ctx = sc.s.ctx }, &view).isOk())
        return error.CacheOpFailed;
    defer ops.release(&view);

    const view_k: Array = .{ .ctx = view.k.ctx };
    const view_v: Array = .{ .ctx = view.v.ctx };
    const t_all: c_int = mlx.getShape(view_k)[2];
    if (profile) |p| try p.end(.dsa_input, .{ q_raw, view_k, view_v, proj.wp });

    // 3. Attention: dense causal SDPA when `T_all <= topk` or `sharing == .off`; sparse top-k MQA otherwise.
    const use_sparse = spec.dsa_sharing != .off and t_all > @as(c_int, @intCast(cfg.dsa_topk));
    if (spec.dsa_sharing == .full) {
        if (shared_topk.*) |prev| _ = mlx.mlx_array_free(prev);
        shared_topk.* = null;
        if (use_sparse) {
            const x_slot = try slotSlice(sc, proj.x, slots, slot_i);
            const wp_slot = if (proj.wp) |all| try slotSlice(sc, all, slots, slot_i) else null;
            const idx = try selectIndexerTopk(sc, cfg, &w.indexer.?, x_slot, wp_slot, view_k, hd, @intCast(offset), t, profile);
            shared_topk.* = sc.out(idx);
            if (profile) |p| try p.end(.dsa_index, idx);
        }
    }
    if (use_sparse and t > 1) {
        // Fused sparse MQA prefill: zero k_sel/v_sel/logits/probs materialization, reads packed `view_k` directly.
        if (h_kv != 1) return error.SparseMultiKvHeadUnsupported;
        const sel = shared_topk.* orelse return error.MissingSharedIndexerTopk;
        const q_bthd = try sc.reshape(q_raw, &.{ 1, t, h_q, hd });
        if (profile) |p| p.kernels.sparse_mqa += 1;
        const out_bthd = try kernels.sparsePrefillLever(sc, q_bthd, view_k, view_v, sel, @intCast(offset), sm_scale, levers.active.mqa);
        return sc.reshape(out_bthd, &.{ 1, t, h_q * hd });
    }

    const q = try sc.transpose(try sc.reshape(q_raw, &.{ 1, t, h_q, hd }), &.{ 0, 2, 1, 3 });
    const k_all = if (spec.dsa_sharing == .full) try sc.slice(view_k, 3, 0, hd) else view_k;
    const attn = if (!use_sparse) blk: {
        const k_stride_aligned = spec.dsa_sharing != .full or @rem(hd + d_idx, 8) == 0;
        if (t > 1 and t_all == @as(c_int, @intCast(offset)) + t and k_stride_aligned) {
            if (try fusedSdpa256Prefill(sc.s, q, k_all, view_v, sm_scale, 0)) |fa| {
                if (profile) |p| p.kernels.fused_256 += 1;
                break :blk try sc.keep(fa);
            }
        }
        if (profile) |p| p.kernels.stock_sdpa += 1;
        var a_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_all, view_v, sm_scale, if (t > 1) "causal" else "", none, none, false, sc.s), &a_raw);
    } else blk: {
        // Decode fast path (`t == 1`): gather `[1, h_kv, k_top, hd]` and attend with fused SDPA.
        if (profile) |p| p.kernels.sparse_decode += 1;
        const k_top: c_int = @intCast(cfg.dsa_topk);
        const sel = shared_topk.* orelse return error.MissingSharedIndexerTopk;
        const idx_1d = try sc.reshape(sel, &.{k_top});
        var ks_raw = mlx.mlx_array_new();
        const k_sel = try sc.res(mlx.mlx_take_axis(&ks_raw, k_all, idx_1d, 2, sc.s), &ks_raw);
        var vs_raw = mlx.mlx_array_new();
        const v_sel = try sc.res(mlx.mlx_take_axis(&vs_raw, view_v, idx_1d, 2, sc.s), &vs_raw);
        if (profile) |p| p.kernels.stock_sdpa += 1;
        var a_raw = mlx.mlx_array_new();
        break :blk try sc.res(mlx.mlx_fast_scaled_dot_product_attention(&a_raw, q, k_sel, v_sel, sm_scale, "", none, none, false, sc.s), &a_raw);
    };

    return sc.reshape(try sc.transpose(attn, &.{ 0, 2, 1, 3 }), &.{ 1, t, h_q * hd });
}
