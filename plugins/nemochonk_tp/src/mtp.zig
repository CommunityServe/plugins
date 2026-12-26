//! NemoChonk's MTP (Multi-Token Prediction) head, which `draft.zig` runs:
//! - Pairs post-final-norm trunk hidden `h` with the next token's `embed(ids)`
//! - `norm_strategy == .megatron`: `e = RMSNorm(embed, mtp_norm_e)`, `h = RMSNorm(hidden_in, mtp_norm_h)` (`.eagle`: raw)
//! - `x = mtp_linear(concat([e, h], axis=-1))` (`inputs_embeds` first, `hidden_states` second)
//! - Single-residual `mtp_layers.0`: NoPE DSA Sparse MQA (`sharing=.full`, layer 0 of head KV cache) + Shortcut Latent MoE
//!   (or dense Clamped-ReLU² FFN when `!is_moe`)
//! - Final `mtp_norm(residual + ffn_out)`: what the LM head reads, and the hidden row of the next draft step.
//! Loader copied_from: mlx-serve src/plugins/nemochonk/mtp.zig at 18091d328; the forward is this plugin's.

const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const config = @import("../config.zig");
const weights = @import("weights.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");
const Rank = @import("tp.zig").Rank;
const levers = @import("levers.zig");

/// Requests one head forward takes.
pub const MAX_LANES = 32;
const gpa = std.heap.c_allocator;
const Array = mlx.mlx_array;

pub const MtpHead = struct {
    mcfg: config.MtpConfig,
    /// Copy of trunk config with DSA parameters overridden from `mcfg`.
    dsa_cfg: config.Config,
    norm_e: Array = .{},
    norm_h: Array = .{},
    linear: weights.Linear = .{},
    attn_norm: Array = .{},
    dsa_w: weights.DsaWeights = .{},
    ffn_norm: Array = .{},
    shortcut_norm: Array = .{},
    ffn: weights.FfnWeights = .none,
    mtp_norm: Array = .{},

    /// Every weight the head holds, its configs aside.
    pub fn collect(self: *const MtpHead, list: *std.ArrayList(Array)) !void {
        inline for (@typeInfo(MtpHead).@"struct".field_names) |name| if (comptime !std.mem.eql(u8, name, "mcfg") and !std.mem.eql(u8, name, "dsa_cfg"))
            try weights.collectArrays(list, @field(self.*, name));
    }

    /// A rank's cut of the head, evaluated so it holds no source tensor.
    pub fn materialize(self: *const MtpHead) !void {
        var list: std.ArrayList(Array) = .empty;
        defer list.deinit(gpa);
        try self.collect(&list);
        try @import("mlx_serve").bases.tp.materializeArrays(list.items);
    }

    pub fn pack(self: *MtpHead, packer: *weights.Packer) !void {
        try packer.linear(&self.linear, true);
        try packer.attention(&self.dsa_w);
        try packer.ffn(&self.ffn);
    }

    pub fn deinit(self: *MtpHead) void {
        inline for (.{ self.norm_e, self.norm_h, self.attn_norm, self.ffn_norm, self.shortcut_norm, self.mtp_norm }) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        self.linear.deinit();
        self.dsa_w.deinit();
        self.ffn.deinit();
    }

    /// Load in-checkpoint `mtp_*` weights when `cfg.mtp` is present and weights exist in `ctx.weights`.
    /// Returns `null` cleanly when the pack has no MTP config or no MTP tensors. A tensor rank cuts the attention
    /// by query heads and the feed-forward by width as the trunk does (`cfg` whole, `local` the rank's sizes).
    pub fn load(ctx: *const abi.LoadCtx, cfg: *const config.Config, local: *const config.Config, rank: Rank) !?MtpHead {
        const mcfg = cfg.mtp orelse return null;
        const src = ctx.weights orelse return null;
        const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
        var r = weights.Reader.init(src, cfg, s);
        r.rank = rank;

        const lin_base: []const u8 = blk: {
            inline for (.{ "mtp_linear", "model.mtp_linear", "mtp.linear" }) |cand| {
                if (r.has(cand ++ ".weight")) break :blk cand;
            }
            return null;
        };

        var dsa_cfg = local.*;
        dsa_cfg.dsa_topk = mcfg.dsa_topk;
        dsa_cfg.dsa_index_heads = mcfg.dsa_index_heads;
        dsa_cfg.dsa_index_head_dim = mcfg.dsa_index_head_dim;
        dsa_cfg.dsa_norm_eps = mcfg.dsa_norm_eps;

        var h: MtpHead = .{ .mcfg = mcfg, .dsa_cfg = dsa_cfg };
        errdefer h.deinit();

        h.linear = try r.loadLinear(lin_base, cfg.hidden_size * 2);

        if (mcfg.norm_strategy == .megatron) {
            const ne_k: []const u8 = blk: {
                inline for (.{ "mtp_norm_e.weight", "model.mtp_norm_e.weight", "mtp.norm_e.weight" }) |c| {
                    if (r.has(c)) break :blk c;
                }
                return error.MissingWeight;
            };
            const nh_k: []const u8 = blk: {
                inline for (.{ "mtp_norm_h.weight", "model.mtp_norm_h.weight", "mtp.norm_h.weight" }) |c| {
                    if (r.has(c)) break :blk c;
                }
                return error.MissingWeight;
            };
            h.norm_e = try r.share(ne_k);
            h.norm_h = try r.share(nh_k);
        }

        const mn_k: []const u8 = blk: {
            inline for (.{ "mtp_norm.weight", "model.mtp_norm.weight", "mtp.norm.weight", "mtp.out_norm.weight" }) |c| {
                if (r.has(c)) break :blk c;
            }
            return error.MissingWeight;
        };
        h.mtp_norm = try r.share(mn_k);

        const lp = [_][]const u8{ "mtp_layers.0", "model.mtp_layers.0", "mtp.layers.0", "mtp.layer" };
        var kb: [256]u8 = undefined;

        h.attn_norm = try r.share(r.findKey(&kb, &lp, "attention_norm.weight") catch
            try r.findKey(&kb, &lp, "input_layernorm.weight"));

        // DSA Sparse MQA + Lightning Indexer (always full indexer on MTP layer 0).
        h.dsa_w = blk: {
            var dw: weights.DsaWeights = .{};
            errdefer dw.deinit();
            const q_dim = cfg.num_attention_heads * cfg.head_dim;
            dw.wq = try r.loadProjection(&lp, &.{ "attention.wq", "self_attn.wq", "self_attn.q_proj" }, .dsa_q, .rows, cfg.hidden_size, q_dim);
            dw.wk = try r.loadLinearOf(&lp, &.{ "attention.wk", "self_attn.wk", "self_attn.k_proj" }, cfg.hidden_size);
            dw.wv = try r.loadLinearOf(&lp, &.{ "attention.wv", "self_attn.wv", "self_attn.v_proj" }, cfg.hidden_size);
            dw.wo = try r.loadProjection(&lp, &.{ "attention.wo", "self_attn.o_proj" }, .dsa_o, .cols, q_dim, cfg.hidden_size);

            dw.indexer = iblk: {
                var ix: weights.IndexerWeights = .{};
                errdefer ix.deinit();
                ix.q_input_norm_w = try r.share(r.findKey(&kb, &lp, "attention.indexer.q_input_norm.weight") catch try r.findKey(&kb, &lp, "self_attn.indexer.q_input_norm.weight"));
                ix.q_input_norm_b = try r.share(r.findKey(&kb, &lp, "attention.indexer.q_input_norm.bias") catch try r.findKey(&kb, &lp, "self_attn.indexer.q_input_norm.bias"));
                ix.wq_b = r.loadLinearAny(&lp, "attention.indexer.wq_b", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.wq_b", cfg.hidden_size);
                ix.wk = r.loadLinearAny(&lp, "attention.indexer.wk", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.wk", cfg.hidden_size);
                ix.k_norm_w = try r.share(r.findKey(&kb, &lp, "attention.indexer.k_norm.weight") catch try r.findKey(&kb, &lp, "self_attn.indexer.k_norm.weight"));
                ix.k_norm_b = try r.share(r.findKey(&kb, &lp, "attention.indexer.k_norm.bias") catch try r.findKey(&kb, &lp, "self_attn.indexer.k_norm.bias"));
                ix.weights_proj = r.loadLinearAny(&lp, "attention.indexer.weights_proj", cfg.hidden_size) catch try r.loadLinearAny(&lp, "self_attn.indexer.weights_proj", cfg.hidden_size);
                break :iblk ix;
            };
            try weights.fuseDsaInputs(&dw, s);
            break :blk dw;
        };

        h.ffn_norm = try r.share(r.findKey(&kb, &lp, "ffn_norm.weight") catch
            try r.findKey(&kb, &lp, "post_attention_layernorm.weight"));

        if (mcfg.is_moe) {
            if (mcfg.shortcut_moe) {
                h.shortcut_norm = try r.share(try r.findKeyOf(&kb, &lp, &.{ "shortcut_moe_pre_norm.weight", "mlp.shortcut_norm.weight", "shortcut_pre_norm.weight" }));
            }
            h.ffn = .{ .moe = mblk: {
                var mw: weights.MoeWeights = .{};
                errdefer mw.deinit();

                const gk = r.findKey(&kb, &lp, "gate.weight") catch try r.findKey(&kb, &lp, "mlp.gate.weight");
                mw.gate_f32_t = gblk: {
                    const gf = try r.shareF32(gk);
                    defer _ = mlx.mlx_array_free(gf);
                    var gt = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(gt);
                    try mlx.check(mlx.mlx_transpose_axes(&gt, gf, &[_]c_int{ 1, 0 }, 2, s));
                    try mlx.check(mlx.mlx_array_eval(gt));
                    break :gblk gt;
                };
                if (cfg.use_load_balancing_bias) {
                    const bk = r.findKey(&kb, &lp, "router_biases") catch try r.findKey(&kb, &lp, "mlp.router_biases");
                    mw.router_biases = try r.shareF32(bk);
                }
                mw.down_proj = r.loadLinearAny(&lp, "routed_expert_down_proj", cfg.hidden_size) catch try r.loadLinearAny(&lp, "mlp.routed_expert_down_proj", cfg.hidden_size);
                mw.expert_norm = try r.share(r.findKey(&kb, &lp, "routed_expert_norm.weight") catch try r.findKey(&kb, &lp, "mlp.routed_expert_norm.weight"));
                mw.up_proj = r.loadLinearAny(&lp, "routed_expert_up_proj", cfg.moe_latent_size) catch try r.loadLinearAny(&lp, "mlp.routed_expert_up_proj", cfg.moe_latent_size);

                if (cfg.num_shared_experts > 0) {
                    const shared_inter = cfg.moe_intermediate_size * cfg.num_shared_experts;
                    mw.shared = sblk: {
                        var sh: weights.DenseFfnWeights = .{};
                        errdefer sh.deinit();
                        sh.w1 = try r.loadProjection(&lp, &.{ "shared_experts.w1", "mlp.shared_experts.w1" }, .ffn, .rows, cfg.hidden_size, shared_inter);
                        sh.w2 = try r.loadProjection(&lp, &.{ "shared_experts.w2", "mlp.shared_experts.w2" }, .ffn, .cols, shared_inter, cfg.hidden_size);
                        break :sblk sh;
                    };
                }
                mw.w1 = try r.loadExpertBank(&lp, "w1", cfg.moe_latent_size);
                mw.w2 = try r.loadExpertBank(&lp, "w2", cfg.moe_intermediate_size);
                break :mblk mw;
            } };
        } else {
            h.ffn = .{ .dense = dblk: {
                var df: weights.DenseFfnWeights = .{};
                errdefer df.deinit();
                df.w1 = try r.loadProjection(&lp, &.{ "feed_forward.w1", "ffn.ffn.w1", "mlp.w1" }, .ffn, .rows, cfg.hidden_size, cfg.intermediate_size);
                df.w2 = try r.loadProjection(&lp, &.{ "feed_forward.w2", "ffn.ffn.w2", "mlp.w2" }, .ffn, .cols, cfg.intermediate_size, cfg.hidden_size);
                break :dblk df;
            } };
        }

        return h;
    }
};

/// The head over rows of several requests (`dsa.Tail`): `ids` `[R]` are the tokens and `hidden` `[R, H]` the final trunk
/// rows before them (or the head's own last output). Every row joins its request's history. With `drafts` each request's
/// last row runs on: its normed output `[tails, 1, H]`, which the LM head and the next draft step read.
pub fn forwardTails(
    sc: *Scope,
    m: *const @import("../plugin.zig").Model,
    h: *const MtpHead,
    ids: Array,
    hidden: Array,
    ops: *const abi.CacheOps,
    tails: []const dsa.Tail,
    drafts: bool,
) !Array {
    const cfg = &m.cfg;
    const eps = cfg.rms_norm_eps;
    const rows = mlx.getShape(ids)[0];
    const dim: c_int = @intCast(cfg.hidden_size);
    const emb = try sc.reshape(try @import("../plugin.zig").embedIds(sc, m, ids), &.{ 1, rows, dim });
    const dt = mlx.mlx_array_dtype(emb);
    const trunk = try sc.reshape(if (mlx.mlx_array_dtype(hidden) == dt) hidden else try sc.astype(hidden, dt), &.{ 1, rows, dim });

    const megatron = h.mcfg.norm_strategy == .megatron;
    const e_in = if (megatron) try sc.rms(emb, h.norm_e, eps) else emb;
    const h_in = if (megatron) try sc.rms(trunk, h.norm_h, eps) else trunk;
    const x = try h.linear.forward(sc, try sc.concat(&.{ e_in, h_in }, 2));

    const moe_w: ?*const weights.MoeWeights = if (h.ffn == .moe) &h.ffn.moe else null;
    // The routed experts read the row from before the attention, so they run while its sum is on the link.
    const overlap = moe_w != null and h.mcfg.shortcut_moe and m.rank.active() and levers.active.overlap;
    var rank = m.rank;
    rank.eager = overlap;
    const attn = try dsa.forwardTails(sc, &h.dsa_cfg, &h.dsa_w, try sc.rms(x, h.attn_norm, eps), ops, tails, drafts, rank);
    if (!drafts) return .{};

    const last = if (tails.len == rows) try sc.reshape(x, &.{ rows, 1, dim }) else blk: {
        var at: [MAX_LANES]c_int = undefined;
        for (tails, at[0..tails.len]) |t, *a| a.* = @intCast(t.first + t.rows - 1);
        const index = try sc.fromI32(at[0..tails.len], &.{@intCast(tails.len)});
        break :blk try sc.reshape(try sc.takeAxis(x, index, 1), &.{ @intCast(tails.len), 1, dim });
    };
    const shortcut: ?Array = if (moe_w != null and h.mcfg.shortcut_moe) try sc.rms(last, h.shortcut_norm, eps) else null;
    const early: ?moe.Routed = if (overlap) try moe.routedUnderSum(sc, cfg, moe_w.?, shortcut.?, m.rank) else null;
    const mixed = try sc.add(last, attn);
    const ffn_in = try sc.rms(mixed, h.ffn_norm, eps);
    const out = switch (h.ffn) {
        .moe => |*mw| try moe.forwardMoeRank(sc, cfg, mw, shortcut orelse ffn_in, ffn_in, m.rank, early, null),
        .dense => |*df| try moe.forwardDense(sc, df, ffn_in, cfg.activation_tanh_clamp_scale, m.rank, null),
        .none => return error.MissingWeight,
    };
    return sc.rms(try sc.add(mixed, out), h.mtp_norm, eps);
}
