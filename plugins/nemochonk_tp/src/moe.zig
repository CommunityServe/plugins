//! NemoChonk Dense Clamped-ReLU² FFN (`-`) and Shortcut Latent MoE (`E`):
//! - `clamped_relu2(z, C=16.0) = relu(C * tanh(z / C))^2` (BF16 rounds the clamp before squaring)
//! - Dense FFN: `w2(clamped_relu2(w1(x)))`
//! - Shortcut Latent MoE:
//!   - Shared expert reads post-mixer `ffn_in`
//!   - FP32 router reads pre-mixer `shortcut_in`: `scores = sigmoid(logits)`, top-k selected on `scores + bias` (Nano `.score`)
//!     or `logits + bias` (Flash `.logit`), weights ALWAYS from unbiased `sigmoid(logits)` normalized * `routed_scale`
//!   - `routed_expert_down_proj(shortcut_in)` -> 512 non-gated `clamped_relu2` MXFP4/MLX/dense experts -> weighted sum ->
//!     `RMSNorm(routed_expert_norm)` -> `routed_expert_up_proj`.
//! copied_from: mlx-serve src/plugins/nemochonk/moe.zig at 18091d328, imports rewired to the plugin kit.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const gatherExpertMm = @import("mlx_serve").blocks.moe.experts.gatherExpertMm;
const gather_qmm_nax = @import("sdk/gather_qmm_nax.zig");
const router_kernel = @import("mlx_serve").blocks.moe.router_kernel;
const gate_gemm = @import("sdk/gate_gemm.zig");
const log = @import("mlx_serve").log;
const prompt_kernels = @import("prompt_kernels.zig");
const verify_kernels = @import("mlx_serve").blocks.moe.verify_kernels;
const verifyQmmNaxAvailable = @import("mlx_serve").blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable;
const config = @import("../config.zig");
const weights = @import("weights.zig");
const levers = @import("levers.zig");
const Rank = @import("tp.zig").Rank;
const kernels = @import("kernels.zig");
const packed_row = @import("packed_row.zig");

const Array = mlx.mlx_array;
const ProfileHook = @import("profile.zig").Hook;

/// Widest step that launches its picks unsorted. Sorting costs five launches, and at 8 rows of 10 picks over 512
/// experts uniform routing shares only 5 of 80 weight reads. A row's bits are the same either way.
pub const UNSORTED_MAX_TOKENS = 8;
pub var unsorted_max: c_int = UNSORTED_MAX_TOKENS; // tests narrow it
/// Widest step that reads each active expert once per `kernels.EXPERT_RUN_ROWS` rows; wider ones take the NAX tiles.
pub const EXPERT_RUNS_MAX_TOKENS = 32;

const ExpertPath = enum { picks, runs, prompt };

fn expertPath(n_tok: c_int, total: c_int, n_exp: c_int, nax_sorted: bool) ExpertPath {
    // Off-NAX, stock `gather_qmm(..., sorted=true)` falls back to per-row `gather_qmv` below 4 rows/expert.
    if (n_tok <= unsorted_max or (!nax_sorted and total < 4 * n_exp)) return .picks;
    return if (nax_sorted and n_tok <= EXPERT_RUNS_MAX_TOKENS) .runs else .prompt;
}

pub fn clampedRelu2(sc: *Scope, z: Array, clamp_scale: f32, out_dt: mlx.mlx_dtype) !Array {
    return kernels.clampedRelu2(sc, z, clamp_scale, out_dt);
}

/// Non-gated 2-layer Clamped-ReLU² FFN: `w2(clamped_relu2(w1(x), C))`.
pub fn forwardDense(sc: *Scope, w: *const weights.DenseFfnWeights, x: Array, clamp_scale: f32, rank: Rank, profile: ProfileHook) !Array {
    return rank.projectSum(sc, &w.w2, try denseAct(sc, w, x, clamp_scale, profile));
}

fn denseAct(sc: *Scope, w: *const weights.DenseFfnWeights, x: Array, clamp_scale: f32, profile: ProfileHook) !Array {
    const h = try w.w1.forward(sc, x);
    if (profile) |p| try p.end(.dense_w1, h);
    const act = try clampedRelu2(sc, h, clamp_scale, mlx.mlx_array_dtype(x));
    if (profile) |p| try p.end(.dense_activation, act);
    return act;
}

pub fn gatherBank(sc: *Scope, x: Array, bank: *const weights.ExpertBank, rhs_idx: Array, sorted: bool) !Array {
    return gather(sc, x, bank, rhs_idx, sorted, null, .w1);
}

fn gather(sc: *Scope, x: Array, bank: *const weights.ExpertBank, rhs_idx: Array, sorted: bool, profile: ProfileHook, comptime proj: enum { w1, w2 }) !Array {
    if (!sorted and mlx.getShape(rhs_idx)[0] <= EXPERT_RUNS_MAX_TOKENS) {
        if (try kernels.mxExpertPicks(sc, x, bank, rhs_idx, null)) |out| {
            if (profile) |p| p.kernels.expert_picks += 1;
            return out;
        }
    }
    var out = mlx.mlx_array_new();
    gatherExpertMm(&out, x, bank.w, bank.s, bank.b, .{}, rhs_idx, bank.bits, bank.group_size, bank.mode, sorted, sc.s) catch |e| {
        _ = mlx.mlx_array_free(out);
        return e;
    };
    if (profile) |p| switch (proj) {
        .w1 => p.kernels.gather_expert_mm_w1 += 1,
        .w2 => p.kernels.gather_expert_mm_w2 += 1,
    };
    return sc.keep(out);
}

/// Group-limited selection masking on `[N, E]` keys when `n_group > 1` and `topk_group < n_group`.
fn applyGroupLimit(sc: *Scope, keys: Array, n_tok: c_int, n_exp: c_int, n_group: c_int, topk_group: c_int) !Array {
    const per_g = @divExact(n_exp, n_group);
    const grouped = try sc.reshape(keys, &.{ n_tok, n_group, per_g });
    var gmax_raw = mlx.mlx_array_new();
    const g_score = try sc.res(mlx.mlx_max_axis(&gmax_raw, grouped, -1, false, sc.s), &gmax_raw); // [N, G]
    const neg_gs = try sc.neg(g_score);
    var gp_raw = mlx.mlx_array_new();
    const gp = try sc.res(mlx.mlx_argpartition_axis(&gp_raw, neg_gs, topk_group - 1, -1, sc.s), &gp_raw);
    const drop_g = try sc.slice(gp, 1, topk_group, n_group); // [N, G - topk_group]
    // Build [N, G] mask: compare group indices against kept groups.
    const keep_g = try sc.slice(gp, 1, 0, topk_group); // [N, topk_group]
    _ = drop_g;
    var gr_raw = mlx.mlx_array_new();
    const g_ids = try sc.reshape(
        try sc.res(mlx.mlx_arange(&gr_raw, 0.0, @floatFromInt(n_group), 1.0, .uint32, sc.s), &gr_raw),
        &.{ 1, n_group, 1 },
    );
    const keep_3d = try sc.reshape(keep_g, &.{ n_tok, 1, topk_group });
    var eq_raw = mlx.mlx_array_new();
    const eq = try sc.res(mlx.mlx_equal(&eq_raw, g_ids, keep_3d, sc.s), &eq_raw); // [N, G, topk_group]
    const eq_i = try sc.astype(eq, .int32);
    var sum_raw = mlx.mlx_array_new();
    const sum_kept = try sc.res(mlx.mlx_sum_axis(&sum_raw, eq_i, -1, true, sc.s), &sum_raw); // [N, G, 1]
    const zero_i = try sc.keep(mlx.mlx_array_new_int(0));
    var any_raw = mlx.mlx_array_new();
    const kept = try sc.res(mlx.mlx_greater(&any_raw, sum_kept, zero_i, sc.s), &any_raw); // [N, G, 1] bool
    const neg_inf = try sc.scalar(-std.math.inf(f32));
    var masked_raw = mlx.mlx_array_new();
    const masked = try sc.res(mlx.mlx_where(&masked_raw, kept, grouped, neg_inf, sc.s), &masked_raw);
    return sc.reshape(masked, &.{ n_tok, n_exp });
}

const Routes = struct { ids: Array, weights: Array };

fn route(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, s_flat: Array, profile: ProfileHook) !Routes {
    const n_tok = mlx.getShape(s_flat)[0];
    const n_exp: c_int = @intCast(cfg.num_experts);
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const narrow: ?Array = if (w.gate_rows.ctx == null) null else switch (levers.active.router) {
        .stock, .fused => null,
        .rows => if (n_tok <= packed_row.MAX_ROWS and kernels.useMetal(sc.s)) try kernels.lmHeadBf16F32(sc, s_flat, w.gate_rows) else null,
        .tiles => try packed_row.stored(sc, s_flat, w.gate_rows, .float32),
    };
    const stored = if (w.gate_rows.ctx != null and narrow == null) try gate_gemm.router(sc.s, s_flat, w.gate_rows, verifyQmmNaxAvailable()) else null;
    const logits = narrow orelse if (stored) |y| try sc.keep(y) else blk: {
        const s_f32 = if (mlx.mlx_array_dtype(s_flat) == .float32) s_flat else try sc.astype(s_flat, .float32);
        break :blk try sc.matmul(s_f32, w.gate_f32_t);
    };
    if (cfg.n_group == 1 and cfg.use_load_balancing_bias and w.router_biases.ctx != null and (k > 1 or !cfg.norm_topk_prob)) {
        const mode: router_kernel.RouterMode = switch (cfg.router_bias_space) {
            .score => .sigmoid_bias,
            .logit => .logit_bias,
        };
        if (try fusedRoute(sc, cfg, logits, w.router_biases, mode, profile)) |first| {
            const vote = levers.active.vote;
            if (!vote.serves(n_tok) or k <= vote.best) return first;
            const bias = (try prompt_kernels.expertVote(sc, first.ids, w.router_biases, vote)) orelse return first;
            noteVote(n_tok, vote);
            return (try fusedRoute(sc, cfg, logits, bias, mode, profile)) orelse first;
        }
    }
    const scores = try sc.sigmoid(logits); // [N, E] f32

    var keys = switch (cfg.router_bias_space) {
        .score => scores,
        .logit => logits,
    };
    if (cfg.use_load_balancing_bias and w.router_biases.ctx != null) {
        keys = try sc.add(keys, w.router_biases);
    }
    if (cfg.n_group > 1 and cfg.topk_group < cfg.n_group) {
        keys = try applyGroupLimit(sc, keys, n_tok, n_exp, @intCast(cfg.n_group), @intCast(cfg.topk_group));
    }

    const neg_keys = try sc.neg(keys);
    var part_raw = mlx.mlx_array_new();
    const part = try sc.res(mlx.mlx_argpartition_axis(&part_raw, neg_keys, k - 1, -1, sc.s), &part_raw);
    const topk_ids = try sc.slice(part, 1, 0, k); // [N, K] uint32

    // Weights ALWAYS come from unbiased `sigmoid(logits)`.
    var tw_raw = mlx.mlx_array_new();
    const topk_w = try sc.res(mlx.mlx_take_along_axis(&tw_raw, scores, topk_ids, -1, sc.s), &tw_raw);
    return normalize(sc, cfg, topk_ids, topk_w);
}

/// The router's picks, strongest first, and their weights in one launch; null where the kernel cannot run.
fn fusedRoute(sc: *Scope, cfg: *const config.Config, logits: Array, bias: Array, mode: router_kernel.RouterMode, profile: ProfileHook) !?Routes {
    const r = (try router_kernel.moeRouterTopK(sc.s, logits, bias, @intCast(cfg.num_experts_per_tok), mode, cfg.norm_topk_prob, cfg.routed_scaling_factor, .float32, 1, 1, null)) orelse return null;
    const ids = sc.keep(r.inds) catch |err| {
        _ = mlx.mlx_array_free(r.norm_scores);
        return err;
    };
    if (profile) |p| p.kernels.fused_routers += 1;
    return .{ .ids = ids, .weights = try sc.keep(r.norm_scores) };
}

var vote_noted = false;

fn noteVote(rows: c_int, vote: levers.Vote) void {
    if (vote_noted) return;
    vote_noted = true;
    log.info("[nemochonk_tp] LOSSY expert vote engaged rows={d} best={d} alone={d}\n", .{ rows, vote.best, vote.alone });
}

fn normalize(sc: *Scope, cfg: *const config.Config, topk_ids: Array, raw: Array) !Routes {
    var topk_w = raw;
    if (cfg.norm_topk_prob) {
        var sum_raw = mlx.mlx_array_new();
        const w_sum = try sc.res(mlx.mlx_sum_axis(&sum_raw, topk_w, -1, true, sc.s), &sum_raw);
        const eps = try sc.scalar(1e-20);
        var den_raw = mlx.mlx_array_new();
        const denom = try sc.res(mlx.mlx_maximum(&den_raw, w_sum, eps, sc.s), &den_raw);
        topk_w = try sc.div(topk_w, denom);
    }
    if (cfg.routed_scaling_factor != 1.0) {
        topk_w = try sc.mulS(topk_w, cfg.routed_scaling_factor);
    }
    return .{ .ids = topk_ids, .weights = topk_w };
}

/// Forward one Shortcut Latent MoE sublayer:
/// - `shortcut_in` `[B, T, H]`: pre-mixer residual readout + `shortcut_moe_pre_norm` (feeds router + routed experts)
/// - `ffn_in` `[B, T, H]`: post-mixer residual readout + `ffn_norm` (feeds shared expert).
pub fn forwardMoe(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, shortcut_in: Array, ffn_in: Array) !Array {
    return forwardMoeRank(sc, cfg, w, shortcut_in, ffn_in, .{}, null, null);
}

pub fn forwardMoeRank(
    sc: *Scope,
    cfg: *const config.Config,
    w: *const weights.MoeWeights,
    shortcut_in: Array,
    ffn_in: Array,
    rank: Rank,
    ready: ?Routed,
    profile: ProfileHook,
) !Array {
    const sh = mlx.getShape(shortcut_in);
    const b: c_int = sh[0];
    const t: c_int = sh[1];
    const h: c_int = sh[2];
    const n_tok: c_int = b * t;
    const act_dt = mlx.mlx_array_dtype(ffn_in);
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const latent: c_int = @intCast(cfg.moe_latent_size);

    // 1. Shared expert on post-mixer `ffn_in`.
    var shared_out: ?Array = if (w.shared) |*shw|
        try rank.projectPartial(sc, &shw.w2, try denseAct(sc, shw, ffn_in, cfg.activation_tanh_clamp_scale, null))
    else
        null;

    if (profile) |p| if (shared_out) |so| try p.end(.moe_shared, so);

    const wide = rank.f32Partials();
    const routed = ready orelse try routedPartial(sc, cfg, w, shortcut_in, act_dt, rank, profile);
    var y_lat_f32 = routed.part;

    // Reduce both partials together before the nonlinear latent norm.
    if (rank.active()) {
        if (routed.summed) {
            if (shared_out) |shared| shared_out = try rank.sum(sc, shared);
        } else if (shared_out) |shared| {
            const shared_f32 = try sc.astype(shared, .float32);
            const width = if (wide) k * latent else latent;
            const lat = try sc.reshape(y_lat_f32, &.{ b, t, width });
            const both = try rank.sum(sc, try sc.concat(&.{ shared_f32, lat }, 2));
            shared_out = try sc.astype(try sc.slice(both, 2, 0, h), act_dt);
            y_lat_f32 = try sc.reshape(try sc.slice(both, 2, h, h + width), &.{ n_tok, width });
        } else {
            y_lat_f32 = try rank.sum(sc, y_lat_f32);
        }
    }
    // One device rounds each expert's w2 before weighting. Keep those rows separate through the simulated sum.
    if (wide) {
        const complete = try sc.reshape(y_lat_f32, &.{ n_tok, k, latent });
        y_lat_f32 = try weightExperts(sc, try sc.astype(complete, act_dt), routed.weights);
    }
    const norm_dt = mlx.mlx_array_dtype(w.expert_norm);
    const y_lat = if (norm_dt == .float32) y_lat_f32 else try sc.astype(y_lat_f32, norm_dt);
    const y_normed = try sc.rms(y_lat, w.expert_norm, cfg.rms_norm_eps);
    const routed_out = try w.up_proj.forward(sc, try sc.reshape(y_normed, &.{ b, t, latent }));

    const so = shared_out orelse return routed_out;
    return sc.add(routed_out, if (mlx.mlx_array_dtype(so) == act_dt) so else try sc.astype(so, act_dt));
}

/// `part` is this rank's share, before the sum unless `summed`; `weights` the `[N, K, 1]` expert weights.
pub const Routed = struct { part: Array, weights: Array, summed: bool = false };

/// The routed experts' part, from the router to the weighted sum. It reads only the stream from before the mixer,
/// so `forwardMoeRank` also takes it `ready`.
pub fn routedPartial(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, shortcut_in: Array, act_dt: mlx.mlx_dtype, rank: Rank, profile: ProfileHook) !Routed {
    const sh = mlx.getShape(shortcut_in);
    const n_tok = sh[0] * sh[1];
    const h = sh[2];
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const latent: c_int = @intCast(cfg.moe_latent_size);

    // 2. FP32 router on pre-mixer `shortcut_in` (single batched matmul + fused top-k/norm).
    const s_flat = try sc.reshape(shortcut_in, &.{ n_tok, h });
    const routed = try route(sc, cfg, w, s_flat, profile);
    if (profile) |p| {
        try p.end(.moe_router, routed);
        p.routes[p.n_routes] = sc.out(routed.ids);
        p.n_routes += 1;
    }
    const topk_ids = routed.ids;
    const topk_w = routed.weights;
    const topk_w3 = try sc.reshape(topk_w, &.{ n_tok, k, 1 }); // [N, K, 1] f32

    // 3. Latent down-projection + routed non-gated Clamped-ReLU² experts.
    const z = try sc.reshape(try w.down_proj.forward(sc, shortcut_in), &.{ n_tok, latent }); // [N, latent]
    if (profile) |p| try p.end(.moe_down, z);
    const part = try expertSum(sc, cfg, w, z, topk_ids, topk_w3, act_dt, rank, profile);
    const alone = rank.active() and levers.active.splits(n_tok);
    return .{ .part = if (alone) try rank.sum(sc, part) else part, .weights = topk_w3, .summed = alone };
}

/// `routedPartial`, submitted now: it runs beside the mixer's sum, which an `eager` rank has already submitted.
pub fn routedUnderSum(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, shortcut_in: Array, rank: Rank) !Routed {
    var eager = rank;
    eager.eager = true;
    const routed = try routedPartial(sc, cfg, w, shortcut_in, mlx.mlx_array_dtype(shortcut_in), eager, null);
    if (!routed.summed) try @import("tp.zig").submit(&.{routed.part});
    return routed;
}

fn expertAct(sc: *Scope, h1: Array, scale: f32, dt: mlx.mlx_dtype, profile: ProfileHook) !Array {
    if (profile) |p| try p.end(.moe_w1, h1);
    const act = try clampedRelu2(sc, h1, scale, dt);
    if (profile) |p| try p.end(.moe_activation, act);
    return act;
}

/// The activation as a table for a kernel that stores through it, where the lever and the pack allow one.
fn actTable(sc: *Scope, cfg: *const config.Config, act_dt: mlx.mlx_dtype) !?Array {
    if (!levers.active.act or act_dt != .bfloat16 or cfg.activation_tanh_clamp_scale != kernels.RELU2_CLAMP or !kernels.useMetal(sc.s)) return null;
    return try kernels.relu2Table(sc);
}

/// Both projections of sorted rows, each active expert read once a run; null where a bank or the input does not fit.
fn expertRuns(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, z: Array, tok_idx: Array, sorted_ids: Array, found: ?gather_qmm_nax.Tiles, act_dt: mlx.mlx_dtype, profile: ProfileHook) !?Array {
    const total = mlx.getShape(sorted_ids)[0];
    if (mlx.mlx_array_dtype(sorted_ids) != .uint32) return null;
    const runs = found orelse try gather_qmm_nax.scanTiles(sorted_ids, total, @intCast(cfg.num_experts), kernels.EXPERT_RUN_ROWS, sc.s);
    defer if (found == null) runs.deinit();
    const table = try actTable(sc, cfg, act_dt);
    const h = (try kernels.mxExpertRuns(sc, z, &w.w1, tok_idx, true, runs, table)) orelse return null;
    const h_act = if (table != null) h else try expertAct(sc, h, cfg.activation_tanh_clamp_scale, act_dt, profile);
    const y = (try kernels.mxExpertRuns(sc, h_act, &w.w2, tok_idx, false, runs, null)) orelse return null;
    if (profile) |p| p.kernels.expert_runs += 2;
    return y;
}

pub fn expertSum(sc: *Scope, cfg: *const config.Config, w: *const weights.MoeWeights, z: Array, topk_ids: Array, topk_w3: Array, act_dt: mlx.mlx_dtype, rank: Rank, profile: ProfileHook) !Array {
    const wide = rank.f32Partials();
    const n_tok = mlx.getShape(z)[0];
    const latent = mlx.getShape(z)[1];
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const total = n_tok * k;
    const n_exp: c_int = @intCast(cfg.num_experts);
    const nax_avail = mlx.streamIsGpu(sc.s) and verifyQmmNaxAvailable();
    const nax_sorted = nax_avail and total >= 16 and w.w1.s.ctx != null and (w.w1.mode == .affine or w.w1.mode.isFp4());
    const path = expertPath(n_tok, total, n_exp, nax_sorted);
    const paths = &kernels.expert_paths;
    const read_once = paths.picks + paths.runs;
    var fused: ?Array = null;
    const y_experts = if (path == .picks) blk: {
        const x_rep = try sc.reshape(z, &.{ n_tok, 1, 1, latent });
        const table = if (n_tok <= EXPERT_RUNS_MAX_TOKENS) try actTable(sc, cfg, act_dt) else null;
        const activated = if (table) |t| try kernels.mxExpertPicks(sc, x_rep, &w.w1, topk_ids, t) else null;
        const h1_act = activated orelse try expertAct(sc, try gather(sc, x_rep, &w.w1, topk_ids, false, profile, .w1), cfg.activation_tanh_clamp_scale, act_dt, profile);
        const y2 = try gather(sc, if (wide) try sc.astype(h1_act, .float32) else h1_act, &w.w2, topk_ids, false, profile, .w2);
        if (profile) |p| try p.end(.moe_w2, y2);
        if (!wide and levers.active.weigh and total <= 320) {
            var in_order: [320]i32 = undefined;
            for (&in_order, 0..) |*at, i| at.* = @intCast(i);
            fused = try prompt_kernels.weighExperts(sc, try sc.reshape(y2, &.{ total, latent }), try sc.fromI32(in_order[0..@intCast(total)], &.{total}), topk_w3);
        }
        break :blk try sc.reshape(y2, &.{ n_tok, k, latent });
    } else blk: {
        // Global sort by expert id so grouped NAX / sorted gather streams each active expert once.
        const flat_ids = try sc.reshape(topk_ids, &.{total});
        const routed = if (path == .runs and !wide and levers.active.route) try prompt_kernels.expertRoute(sc, flat_ids, k, n_exp) else null;
        var route_pack = if (routed != null) null else (try verify_kernels.moeBatchedRoutePack(sc.s, flat_ids, k, n_exp)) orelse
            try verify_kernels.moePrefillRoutePack(sc.s, flat_ids, k, n_exp);
        defer if (route_pack) |*rp| rp.deinit();
        var shared_tiles: ?gather_qmm_nax.Tiles = null;
        var shared_tiles_bm: c_int = 0;
        defer if (shared_tiles) |tiles| tiles.deinit();

        var inv_order: Array = undefined;
        var sorted_ids: Array = undefined;
        var tok_idx: Array = undefined;
        if (routed) |r| {
            inv_order = r.inverse;
            sorted_ids = r.sorted;
            tok_idx = r.lhs;
        } else if (route_pack) |*rp| {
            if (profile) |p| p.kernels.route_packs += 1;
            shared_tiles = rp.tiles;
            rp.tiles = null;
            shared_tiles_bm = if (shared_tiles != null) 32 else 0;
            inv_order = rp.inverse;
            sorted_ids = rp.sorted;
            tok_idx = rp.lhs;
        } else {
            var ord_raw = mlx.mlx_array_new();
            const order = try sc.res(mlx.mlx_argsort_axis(&ord_raw, flat_ids, 0, sc.s), &ord_raw);
            var inv_raw = mlx.mlx_array_new();
            inv_order = try sc.res(mlx.mlx_argsort_axis(&inv_raw, order, 0, sc.s), &inv_raw);
            var sids_raw = mlx.mlx_array_new();
            sorted_ids = try sc.res(mlx.mlx_take_axis(&sids_raw, flat_ids, order, 0, sc.s), &sids_raw);
            const k_sc = try sc.keep(mlx.mlx_array_new_int(k));
            var tidx_raw = mlx.mlx_array_new();
            tok_idx = try sc.res(mlx.mlx_floor_divide(&tidx_raw, try sc.astype(order, .int32), k_sc, sc.s), &tidx_raw);
        }

        const y_sorted_raw = sorted_mm: {
            if (nax_sorted) {
                const x_tok = try sc.reshape(z, &.{ n_tok, 1, latent });
                const row_map = if (mlx.mlx_array_dtype(tok_idx) == .uint32) tok_idx else try sc.astype(tok_idx, .uint32);
                if (path == .runs and !wide and kernels.mxExpertFits(z, &w.w1)) {
                    if (try expertRuns(sc, cfg, w, z, row_map, sorted_ids, if (routed) |r| r.runs else null, act_dt, profile)) |y| break :sorted_mm y;
                }
                const w1_mx = w.w1.mode.isFp4();
                if (shared_tiles == null and mlx.mlx_array_dtype(sorted_ids) == .uint32 and
                    gather_qmm_nax.promptSupported(x_tok, w.w1.w, w.w1.s, w.w1.b, sorted_ids, w.w1.bits, w.w1.group_size, w1_mx, row_map))
                {
                    const w1_plan = gather_qmm_nax.plan(total, n_exp, latent, mlx.getShape(w.w1.w)[1], false);
                    shared_tiles = try gather_qmm_nax.scanTiles(sorted_ids, total, n_exp, w1_plan.bm, sc.s);
                    shared_tiles_bm = w1_plan.bm;
                }
                const table = try actTable(sc, cfg, act_dt);
                const activated = if (table) |t| try gather_qmm_nax.sortedGatherMappedActivated(x_tok, row_map, w.w1.w, w.w1.s, w.w1.b, sorted_ids, t, shared_tiles, shared_tiles_bm, w.w1.bits, w.w1.group_size, w1_mx, nax_avail, sc.s) else null;
                if (activated orelse try gather_qmm_nax.sortedGatherMappedPromptWithTiles(x_tok, row_map, w.w1.w, w.w1.s, w.w1.b, sorted_ids, shared_tiles, shared_tiles_bm, w.w1.bits, w.w1.group_size, w1_mx, nax_avail, sc.s)) |h1_raw| {
                    if (profile) |p| p.kernels.mapped_nax_w1 += 1;
                    const h1 = try sc.keep(h1_raw);
                    const h1_act = if (activated != null) h1 else try expertAct(sc, h1, cfg.activation_tanh_clamp_scale, act_dt, profile);
                    if (activated != null) if (profile) |p| try p.end(.moe_w1, h1);
                    if (wide) break :sorted_mm try gather(sc, try sc.astype(h1_act, .float32), &w.w2, sorted_ids, true, profile, .w2);
                    const y2_opt = if (w.w2.s.ctx != null and (w.w2.mode == .affine or w.w2.mode.isFp4()))
                        try gather_qmm_nax.sortedGatherPromptWithTiles(h1_act, w.w2.w, w.w2.s, w.w2.b, sorted_ids, shared_tiles, shared_tiles_bm, w.w2.bits, w.w2.group_size, w.w2.mode.isFp4(), nax_avail, sc.s)
                    else
                        null;
                    if (profile) |p| p.kernels.tiled_nax_w2 += @intFromBool(y2_opt != null);
                    break :sorted_mm if (y2_opt) |y2_raw| try sc.keep(y2_raw) else try gather(sc, h1_act, &w.w2, sorted_ids, true, profile, .w2);
                }
            }
            var xs_raw = mlx.mlx_array_new();
            const x_sorted = try sc.reshape(try sc.res(mlx.mlx_take_axis(&xs_raw, z, tok_idx, 0, sc.s), &xs_raw), &.{ total, 1, latent });
            const h1 = try gather(sc, x_sorted, &w.w1, sorted_ids, true, profile, .w1);
            const h1_act = try expertAct(sc, h1, cfg.activation_tanh_clamp_scale, act_dt, profile);
            break :sorted_mm try gather(sc, if (wide) try sc.astype(h1_act, .float32) else h1_act, &w.w2, sorted_ids, true, profile, .w2);
        };
        if (profile) |p| try p.end(.moe_w2, y_sorted_raw);
        const y_sorted = try sc.reshape(y_sorted_raw, &.{ total, latent });
        if (!wide and levers.active.weigh) fused = try prompt_kernels.weighExperts(sc, y_sorted, inv_order, topk_w3);
        if (fused != null) break :blk y_sorted;
        var yu_raw = mlx.mlx_array_new();
        const y_unsorted = try sc.res(mlx.mlx_take_axis(&yu_raw, y_sorted, inv_order, 0, sc.s), &yu_raw);
        break :blk try sc.reshape(y_unsorted, &.{ n_tok, k, latent });
    };

    if (n_tok > EXPERT_RUNS_MAX_TOKENS) paths.prompt += 2 else paths.other += 2 - @min(2, paths.picks + paths.runs - read_once);

    if (wide) {
        if (mlx.mlx_array_dtype(y_experts) != .float32) return error.RoundedExpertPartial;
        return sc.reshape(y_experts, &.{ n_tok, k * latent });
    }
    return fused orelse weightExperts(sc, y_experts, topk_w3);
}

fn weightExperts(sc: *Scope, y_experts: Array, topk_w3: Array) !Array {
    const y_f32 = if (mlx.mlx_array_dtype(y_experts) == .float32) y_experts else try sc.astype(y_experts, .float32);
    var sum_raw = mlx.mlx_array_new();
    return sc.res(mlx.mlx_sum_axis(&sum_raw, try sc.mul(y_f32, topk_w3), 1, false, sc.s), &sum_raw);
}

test "nemochonk Nano fused router preserves ordered ids and FP32 weights across decode, verify, and 24-user widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or mlx.cudaAvailable()) return error.SkipZigTest;
    const saved = router_kernel.moe_router_fused_override;
    defer router_kernel.moe_router_fused_override = saved;
    const s = mlx.gpuStream();
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var gate: [512]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(42);
    for (&gate) |*v| v.* = rng.random().float(f32) * 10 - 5;
    var bias: [512]f32 = @splat(0);
    @memset(bias[32..48], 0.125);
    const w: weights.MoeWeights = .{
        .gate_f32_t = try sc.keep(mlx.mlx_array_new_data(&gate, &.{ 1, 512 }, 2, .float32)),
        .router_biases = try sc.keep(mlx.mlx_array_new_data(&bias, &.{512}, 1, .float32)),
    };
    var rows: [24]f32 = undefined;
    rows[0] = 1.0;
    rows[1] = 0.0;
    rows[2] = -0.5;
    rows[3] = 2.0;
    for (rows[4..], 4..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.73) * 2.0;
    for ([_]config.RouterBiasSpace{ .score, .logit }) |space| {
        const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10, .routed_scaling_factor = 3.16, .router_bias_space = space };
        for ([_]c_int{ 1, 4, 8, 9, 24 }) |m| {
            const x = try sc.keep(mlx.mlx_array_new_data(&rows, &.{ m, 1 }, 2, .float32));
            router_kernel.moe_router_fused_override = false;
            const before = sc.items.items.len;
            const ref = try route(&sc, &cfg, &w, x, null);
            router_kernel.moe_router_fused_override = true;
            const start = sc.items.items.len;
            const got = try route(&sc, &cfg, &w, x, null);
            try std.testing.expect(sc.items.items.len - start < start - before);
            inline for (.{ "ids", "weights" }) |field| {
                try std.testing.expect(try @import("mlx_serve").testing.parity.qsaArraysAllEqual(@field(got, field), @field(ref, field), s));
            }
        }
    }
}

fn checkExpertClamp(s: mlx.mlx_stream, rows: c_int) !void {
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const cfg: config.Config = .{ .num_experts = 1, .num_experts_per_tok = 1 };
    // MXFP4 w1 maps every row to ones. The second group in w2 adds less than half a BF16 ulp.
    const words: [64 * 8]u32 = @splat(0x22222222);
    const scales: [64 * 2]u8 = @splat(127);
    const down: [64][2]u8 = @splat(.{ 127, 117 });
    const up: weights.ExpertBank = .{
        .w = try sc.keep(mlx.mlx_array_new_data(&words, &.{ 1, 64, 8 }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(&scales, &.{ 1, 64, 2 }, 3, .uint8)),
        .mode = .mxfp4,
        .group_size = 32,
        .bits = 4,
    };
    var w: weights.MoeWeights = .{ .w1 = up, .w2 = up };
    w.w2.s = try sc.keep(mlx.mlx_array_new_data(&down, &.{ 1, 64, 2 }, 3, .uint8));
    const ids = try sc.zeros(&.{ rows, 1 }, .uint32);
    const weight = try sc.addS(try sc.zeros(&.{ rows, 1, 1 }, .float32), 1);
    const x = try sc.addS(try sc.zeros(&.{ rows, 64 }, .float32), 1.0 / 64.0);
    const z = try sc.astype(x, .bfloat16);
    const parity = @import("mlx_serve").testing.parity;
    const got = try expertSum(&sc, &cfg, &w, z, ids, weight, .bfloat16, .{}, null);
    for (try parity.hostF32(got)) |v| try std.testing.expectEqual(@as(f32, 32), v);
    if (!mlx.streamIsGpu(s)) {
        const partial = try expertSum(&sc, &cfg, &w, z, ids, weight, .bfloat16, .{ .sim_f32_partials = true }, null);
        for (try parity.hostF32(partial)) |v| try std.testing.expectEqual(@as(f32, 32.03125), v);
        const wide = try expertSum(&sc, &cfg, &w, x, ids, weight, .float32, .{}, null);
        const c = 16 * std.math.tanh(@as(f32, 1.0 / 16.0));
        for (try parity.hostF32(wide)) |v| try std.testing.expectApproxEqAbs(c * c * 32.03125, v, 1e-4);
    }
}

test "nemochonk experts: clampedRelu2 before unsorted MXFP4 down projection" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try checkExpertClamp(s, 1);
}

test "nemochonk experts: clampedRelu2 before sorted MXFP4 down projection" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    try checkExpertClamp(s, 16);
}

test "nemochonk experts: clampedRelu2 before Metal MXFP4 decode and sorted prefill" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    try checkExpertClamp(s, 1);
    try checkExpertClamp(s, 16);
}

test "nemochonk experts: a step picks its launch by rows and device" {
    const E = 512;
    for (1..40) |n| {
        const rows: c_int = @intCast(n);
        const nax = expertPath(rows, rows * 10, E, true);
        try std.testing.expectEqual(@as(ExpertPath, if (n <= 8) .picks else if (n <= 32) .runs else .prompt), nax);
        try std.testing.expectEqual(ExpertPath.picks, expertPath(rows, rows * 10, E, false));
    }
    try std.testing.expectEqual(ExpertPath.prompt, expertPath(205, 2050, E, false));
    try std.testing.expectEqual(ExpertPath.prompt, expertPath(9, 90, 8, false));
}

pub fn packedBank(sc: *Scope, r: std.Random, experts: c_int, n: c_int, k: c_int) !weights.ExpertBank {
    const words = try sc.a.alloc(u32, @intCast(experts * n * @divExact(k, 8)));
    defer sc.a.free(words);
    r.bytes(std.mem.sliceAsBytes(words));
    const scales = try sc.a.alloc(u8, @divExact(words.len, 4));
    defer sc.a.free(scales);
    for (scales) |*v| v.* = r.intRangeAtMost(u8, 118, 124);
    return .{
        .w = try sc.keep(mlx.mlx_array_new_data(words.ptr, &[_]c_int{ experts, n, @divExact(k, 8) }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &[_]c_int{ experts, n, @divExact(k, 32) }, 3, .uint8)),
        .mode = .mxfp4,
        .group_size = 32,
        .bits = 4,
    };
}

pub fn randomArray(sc: *Scope, r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const buf = try sc.a.alloc(f32, n);
    defer sc.a.free(buf);
    for (buf) |*x| x.* = r.float(f32) * 2 - 1;
    const a = try sc.keep(mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32));
    return if (dtype == .float32) a else sc.astype(a, dtype);
}

/// Routed rows' counts by path through `expertSum` at `rows` tokens of 10 picks over 16 experts, 256 wide.
fn countPaths(s: mlx.mlx_stream, rows: c_int, affine: bool) !kernels.ExpertPaths {
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x12b0);
    const cfg: config.Config = .{ .num_experts = 16, .num_experts_per_tok = 10 };
    var w: weights.MoeWeights = .{ .w1 = try packedBank(&sc, prng.random(), 16, 256, 256), .w2 = try packedBank(&sc, prng.random(), 16, 256, 256) };
    if (affine) inline for (.{ "w1", "w2" }) |f| {
        const bank = &@field(w, f);
        bank.mode = .affine;
        bank.s = try sc.zeros(&.{ 16, 256, 8 }, .bfloat16);
        bank.b = bank.s;
    };
    var ids: [40 * 10]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 7 % 16);
    const before = kernels.expert_paths;
    const y = try expertSum(&sc, &cfg, &w, try randomArray(&sc, prng.random(), &.{ rows, 256 }, .bfloat16), try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ rows, 10 }, 2, .uint32)), try randomArray(&sc, prng.random(), &.{ rows, 10, 1 }, .float32), .bfloat16, .{}, null);
    try mlx.check(mlx.mlx_array_eval(y));
    try std.testing.expectEqualSlices(c_int, &.{ rows, 256 }, mlx.getShape(y));
    const now = kernels.expert_paths;
    return .{ .picks = now.picks - before.picks, .runs = now.runs - before.runs, .prompt = now.prompt - before.prompt, .other = now.other - before.other };
}

test "nemochonk experts: off Metal narrow steps count as other and wide ones as prompt" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    for ([_]c_int{ 1, 8, 9, 32 }) |rows| try std.testing.expectEqual(kernels.ExpertPaths{ .other = 2 }, try countPaths(s, rows, false));
    try std.testing.expectEqual(kernels.ExpertPaths{ .prompt = 2 }, try countPaths(s, 33, false));
}

test "nemochonk experts: Metal steps of 1 to 32 rows read each expert once, wider and affine ones do not" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const nax = verifyQmmNaxAvailable();
    for ([_]c_int{ 1, 2, 4, 8, 9, 16, 32, 33, 40 }) |rows| {
        // 10 picks over 16 experts reach MLX's sorted kernel from 7 rows, so off-NAX 9 to 32 rows keep it here.
        const want: kernels.ExpertPaths = if (rows > 32) .{ .prompt = 2 } else if (rows <= 8) .{ .picks = 2 } else if (nax) .{ .runs = 2 } else .{ .other = 2 };
        try std.testing.expectEqual(want, try countPaths(s, rows, false));
        try std.testing.expectEqual(kernels.ExpertPaths{ .other = if (rows > 32) 0 else 2, .prompt = if (rows > 32) 2 else 0 }, try countPaths(s, rows, true));
    }
}

test "nemochonk experts: a row's sum is the same bits alone and inside a 4, 9 or 16 row step" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x12b1);
    const rng = prng.random();
    const P = 10;
    var bank_sc = Scope.init(std.testing.allocator, s);
    defer bank_sc.deinit();
    // 512 experts: off-NAX every step stays on picks, as a served pack's does.
    const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = P };
    for ([_][2]c_int{ .{ 768, 256 }, .{ 1536, 768 } }) |geo| {
        const w: weights.MoeWeights = .{ .w1 = try packedBank(&bank_sc, rng, 512, geo[1], geo[0]), .w2 = try packedBank(&bank_sc, rng, 512, geo[0], geo[1]) };
        for ([_]enum { own, some, all }{ .own, .some, .all }) |sharing| for ([_]usize{ 4, 9, 16 }) |rows| {
            var sc = Scope.init(std.testing.allocator, s);
            defer sc.deinit();
            var ids: [16 * P]u32 = undefined;
            for (&ids, 0..) |*id, i| id.* = switch (sharing) {
                .own => @intCast(i * 3),
                .some => @intCast((i / P * 7 + i % P) % 24 * 21),
                .all => @intCast(i % P * 50),
            };
            const n: c_int = @intCast(rows);
            const z = try randomArray(&sc, rng, &.{ n, geo[0] }, .bfloat16);
            const id = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ n, P }, 2, .uint32));
            const weight = try randomArray(&sc, rng, &.{ n, P, 1 }, .float32);
            const before = kernels.expert_paths;
            const step = try expertSum(&sc, &cfg, &w, z, id, weight, .bfloat16, .{}, null);
            try std.testing.expectEqual(before.other, kernels.expert_paths.other);
            for (0..rows) |i| {
                const at: c_int = @intCast(i);
                const alone = try expertSum(&sc, &cfg, &w, try sc.slice(z, 0, at, at + 1), try sc.slice(id, 0, at, at + 1), try sc.slice(weight, 0, at, at + 1), .bfloat16, .{}, null);
                try @import("tp.zig").expectSameBits(&sc, alone, try sc.slice(step, 0, at, at + 1));
            }
        };
    }
}

test "nemochonk levers: the activation in the first projection's store gives the bits of its own launch" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer levers.active = .{};
    var prng = std.Random.DefaultPrng.init(0x12c2);
    const rng = prng.random();
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const cfg: config.Config = .{ .num_experts = 16, .num_experts_per_tok = 10 };
    const w: weights.MoeWeights = .{ .w1 = try packedBank(&sc, rng, 16, 256, 1024), .w2 = try packedBank(&sc, rng, 16, 1024, 256) };
    _ = try kernels.relu2Table(&sc);
    // 25, 40 and 100 rows an expert: each tile plan a prompt's first projection takes.
    for ([_]c_int{ 40, 64, 160 }) |rows| {
        var ids: [160 * 10]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(i * 7 % 16);
        const id = try sc.keep(mlx.mlx_array_new_data(&ids, &[_]c_int{ rows, 10 }, 2, .uint32));
        const z = try randomArray(&sc, rng, &.{ rows, 1024 }, .bfloat16);
        const weight = try randomArray(&sc, rng, &.{ rows, 10, 1 }, .float32);
        var outs: [2]Array = undefined;
        var made: [2]usize = undefined;
        for ([_]bool{ false, true }, &outs, &made) |act, *y, *n| {
            levers.active = levers.stock.with(.{ .act = act });
            const before = sc.items.items.len;
            y.* = try expertSum(&sc, &cfg, &w, z, id, weight, .bfloat16, .{}, null);
            n.* = sc.items.items.len - before;
        }
        try std.testing.expect(made[1] < made[0]);
        try @import("tp.zig").expectSameBits(&sc, outs[1], outs[0]);
    }
}

test "nemochonk levers: narrow router rows pick the F32 multiply's experts, with the same bits alone or together" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    defer levers.active = .{};
    levers.active = levers.stock.with(.{ .router = .rows });
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x12c4);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    const parity = @import("mlx_serve").testing.parity;
    const equal = parity.qsaArraysAllEqual;
    const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10 };
    const x = try randomArray(&sc, prng.random(), &.{ 4, 5632 }, .bfloat16);
    const gate = try randomArray(&sc, prng.random(), &.{ 512, 5632 }, .bfloat16);
    var w: weights.MoeWeights = .{ .gate_f32_t = try sc.transpose(try sc.astype(gate, .float32), &.{ 1, 0 }) };
    const want = try route(&sc, &cfg, &w, x, null);
    w.gate_rows = gate;
    const got = try route(&sc, &cfg, &w, x, null);
    try std.testing.expect(try equal(got.ids, want.ids, s));
    try std.testing.expect(parity.maxAbsDiff(try parity.hostF32(got.weights), try parity.hostF32(want.weights)) <= 1e-4);
    for (0..4) |i| {
        const at: c_int = @intCast(i);
        const alone = try route(&sc, &cfg, &w, try sc.slice(x, 0, at, at + 1), null);
        try std.testing.expect(try equal(alone.ids, try sc.slice(got.ids, 0, at, at + 1), s));
        try std.testing.expect(try equal(alone.weights, try sc.slice(got.weights, 0, at, at + 1), s));
    }
}

/// A row's strongest `k` experts by key on the CPU, those outside `keep` last.
fn hostPicks(keys: []const f32, keep: ?*const [512]bool, out: *[10]u32) void {
    for (out, 0..) |*o, r| {
        var top = -std.math.inf(f32);
        for (keys, 0..) |x, e| {
            const v = if (keep == null or keep.?[e]) x else x - 10000;
            if (v > top and std.mem.indexOfScalar(u32, out[0..r], @intCast(e)) == null) {
                top = v;
                o.* = @intCast(e);
            }
        }
    }
}

test "nemochonk levers: an expert vote keeps strong and shared picks and moves the others to an expert that is read" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    defer levers.active = .{};
    const parity = @import("mlx_serve").testing.parity;
    var sc = Scope.init(std.testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var prng = std.Random.DefaultPrng.init(0x12c5);
    const rng = prng.random();
    // Popular experts, as real steps have; the identity gate makes the input the logits, up to the multiply's rounding.
    var popular: [512]f32 = undefined;
    for (&popular) |*p| p.* = rng.floatNorm(f32) * 2 - 6;
    var z: [33][512]f32 = undefined;
    for (&z) |*row| for (row, popular) |*x, p| {
        x.* = p + rng.floatNorm(f32);
    };
    const zero: [512]f32 = @splat(0);
    const w: weights.MoeWeights = .{
        .gate_f32_t = try sc.keep(mlx.mlx_array_new_data(&eye(), &.{ 512, 512 }, 2, .float32)),
        .router_biases = try sc.keep(mlx.mlx_array_new_data(&zero, &.{512}, 1, .float32)),
    };
    const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10, .router_bias_space = .logit };
    for ([_]usize{ 8, 9, 16, 32, 33 }) |rows| for ([_]levers.Vote{ .{ .best = 4 }, .{ .best = 5, .alone = 2 }, .{ .best = 1, .alone = 3 } }) |vote| {
        const x = try sc.keep(mlx.mlx_array_new_data(&z, &.{ @intCast(rows), 512 }, 2, .float32));
        const logits = try parity.hostF32(try sc.matmul(x, w.gate_f32_t));
        var before: [33][10]u32 = undefined;
        var picked: [512]usize = @splat(0);
        var keep: [512]bool = @splat(false);
        for (before[0..rows], 0..) |*p, i| {
            hostPicks(logits[i * 512 ..][0..512], null, p);
            for (p, 0..) |e, r| {
                picked[e] += 1;
                if (r < vote.best or picked[e] > vote.alone) keep[e] = true;
            }
        }
        levers.active = levers.stock.with(.{ .vote = vote });
        const got = try route(&sc, &cfg, &w, x, null);
        const sums = try parity.hostF32(try sc.sumAxis(got.weights, 1));
        try mlx.check(mlx.mlx_array_eval(got.ids));
        const ids = mlx.mlx_array_data_uint32(got.ids).?;
        const voted = rows > 8 and rows <= 32;
        for (0..rows) |i| {
            var want: [10]u32 = undefined;
            hostPicks(logits[i * 512 ..][0..512], if (voted) &keep else null, &want);
            try std.testing.expectEqualSlices(u32, &want, ids[i * 10 ..][0..10]);
            try std.testing.expectApproxEqAbs(1, sums[i], 1e-5);
        }
        var kept: usize = 0;
        var all: usize = 0;
        for (keep, picked) |k, n| {
            kept += @intFromBool(k);
            all += @intFromBool(n != 0);
        }
        try std.testing.expect(kept < all);
    };
}

fn eye() [512 * 512]f32 {
    var out: [512 * 512]f32 = @splat(0);
    for (0..512) |i| out[i * 513] = 1;
    return out;
}

test "nemochonk levers: the router on the stored rows and weight gives the F32 multiply's bits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable() or !verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x12c3);
    const rng = prng.random();
    // Whole tiles as a prompt's half has them, ragged ones, and fewer rows than the launch takes.
    for ([_][2]c_int{ .{ 2048, 5632 }, .{ 1111, 1536 }, .{ 300, 5632 } }) |dims| {
        var sc = Scope.init(std.testing.allocator, s);
        defer sc.deinit();
        const cfg: config.Config = .{ .num_experts = 512, .num_experts_per_tok = 10 };
        const x = try randomArray(&sc, rng, &.{ dims[0], dims[1] }, .bfloat16);
        const gate = try randomArray(&sc, rng, &.{ 512, dims[1] }, .bfloat16);
        var w: weights.MoeWeights = .{ .gate_f32_t = try sc.transpose(try sc.astype(gate, .float32), &.{ 1, 0 }) };
        const want = try route(&sc, &cfg, &w, x, null);
        w.gate_rows = gate;
        const got = try route(&sc, &cfg, &w, x, null);
        inline for (.{ "ids", "weights" }) |field| {
            try std.testing.expect(try @import("mlx_serve").testing.parity.qsaArraysAllEqual(@field(got, field), @field(want, field), s));
        }
        const rows = try gate_gemm.router(s, x, gate, true) orelse {
            try std.testing.expectEqual(@as(c_int, 300), dims[0]);
            continue;
        };
        try @import("tp.zig").expectSameBits(&sc, try sc.keep(rows), try sc.matmul(try sc.astype(x, .float32), w.gate_f32_t));
    }
}
