//! Amazon Ergo FFNs: 2-matrix ReLU^2 dense MLP (`down(relu(up(x))^2)`, layer 0) and MoE (layers 1..63) with FP32
//! `sigmoid_topk` routing (`scores + router_bias` selection, unbiased sum-normalized scaled weights), 2-matrix ReLU^2
//! MXFP4 routed experts, per-expert FP32 output RMSNorm (`expert_output_norm.scale[e]`), and a ReLU^2 shared expert
//! with FP32 output RMSNorm (`shared_expert_output_norm.scale`).

const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const routing = kit.blocks.moe.routing;
const router_kernel = kit.blocks.moe.router_kernel;
const verify_kernels = kit.blocks.moe.verify_kernels;
const gatherExpertMm = kit.blocks.moe.experts.gatherExpertMm;
const reluSquaredOp = kit.blocks.mlp.activations.reluSquaredOp;
const sup = @import("support.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = sup.Ctx;
const Linear = sup.Linear;
const Bank = sup.Bank;

fn relu2(parent: *Graph, x: Array) !Array {
    return parent.adopt(try reluSquaredOp(x, parent.s));
}

/// 2-matrix ReLU^2 dense MLP (`layers.0.feed_forward.{up,down}`).
pub const DenseMlp = struct {
    pub const Weights = struct {
        up: Linear,
        down: Linear,
        dist: ?abi.DistOps = null,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        var t = c.g.scope();
        defer t.deinit();
        const u = try w.up.forward(&t, x);
        const act = try relu2(&t, u);
        const out = try w.down.forward(&t, act);
        return c.g.keep(if (w.dist) |d| try sup.allSum(&t, d, out) else out);
    }
};

/// Routed ReLU^2 MoE with per-expert output RMSNorm + shared ReLU^2 expert with output RMSNorm.
pub const Moe = struct {
    pub const Weights = struct {
        /// FP32 `[hidden, experts]` router kernel (`gate_kernel` pre-cast at load for FP32 accumulation).
        router: Array,
        /// FP32 `[experts]` selection bias added to sigmoid scores.
        router_bias: Array,
        up: Bank,
        down: Bank,
        /// FP32 `[experts, hidden]` per-expert output RMSNorm scale.
        expert_output_norm: Array,
        /// Shared FP32 `[hidden]` ones vector for unit RMSNorm before multiplying `expert_output_norm[e]`.
        ones_h: Array,
        shared_up: Linear,
        shared_down: Linear,
        /// FP32 `[hidden]` shared expert output RMSNorm scale.
        shared_norm: Array,
        top_k: c_int,
        experts: c_int,
        inter: c_int,
        route_scale: f32,
        /// Tensor-parallel collective table when sharded across ranks (`world_size > 1`); null otherwise.
        dist: ?abi.DistOps = null,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        const parent = c.g;
        var t = parent.scope();
        defer t.deinit();
        const g = &t;

        const xs = ops.shape(x);
        const B = xs[0];
        const S = xs[1];
        const H = xs[2];
        const dt = ops.dtype(x);

        const logits = try g.matmul(try g.astype(x, .float32), w.router);
        const r = try route(w, g, logits, dt);
        const inds = r[0];
        const scores = r[1];
        const K = w.top_k;
        const bs = B * S;
        const total = bs * K;
        const flat = try g.reshape(inds, &.{total});
        const none = Array{ .ctx = null };

        // Compute local routed `down_raw` (`[total, H]`) and local shared `sh_raw` (`[B, S, H]`).
        // Under TP (`w.dist != null`), both partial projections are concatenated into one `[total + bs, H]`
        // buffer and reduced with a SINGLE `all_sum` before per-expert and shared output RMSNorms.
        var down_raw: Array = undefined;
        var norm_sel: Array = flat;
        var inv_opt: ?Array = null;
        if (bs == 1) {
            const x1 = try g.reshape(x, &.{ 1, 1, H });
            const up3 = try expertMm(g, x1, &w.up, none, flat, false);
            const act = try relu2(g, try g.reshape(up3, &.{ K, w.inter }));
            const down3 = try expertMm(g, try g.expandDims(act, -2), &w.down, none, flat, false);
            down_raw = try g.reshape(down3, &.{ K, H });
        } else {
            var inv: Array = undefined;
            var sorted_inds: Array = undefined;
            var lhs: Array = undefined;
            if (try verify_kernels.moePrefillRoutePack(g.s, flat, K, w.experts)) |p| {
                inv = g.adopt(p.inverse) catch |e| {
                    _ = mlx.mlx_array_free(p.sorted);
                    _ = mlx.mlx_array_free(p.lhs);
                    return e;
                };
                sorted_inds = g.adopt(p.sorted) catch |e| {
                    _ = mlx.mlx_array_free(p.lhs);
                    return e;
                };
                lhs = try g.adopt(p.lhs);
            } else {
                const order = try g.argsort(flat, 0);
                inv = try g.argsort(order, 0);
                sorted_inds = try g.take(flat, order, 0);
                lhs = try g.call(mlx.mlx_floor_divide, .{ order, try g.adopt(mlx.mlx_array_new_int(K)) });
            }
            const x_flat = try g.reshape(x, &.{ bs, H });
            const x_rep = try g.reshape(try g.take(x_flat, lhs, 0), &.{ total, 1, H });
            const up3 = try expertMm(g, x_rep, &w.up, none, sorted_inds, true);
            const act = try relu2(g, try g.reshape(up3, &.{ total, w.inter }));
            const down3 = try expertMm(g, try g.expandDims(act, -2), &w.down, none, sorted_inds, true);
            down_raw = try g.reshape(down3, &.{ total, H });
            norm_sel = sorted_inds;
            inv_opt = inv;
        }

        const sh_up = try w.shared_up.forward(g, x);
        const sh_act = try relu2(g, sh_up);
        var sh_raw = try w.shared_down.forward(g, sh_act);

        if (w.dist) |d| {
            const sh_2d = try g.reshape(sh_raw, &.{ bs, H });
            const packed_in = try g.concat(&.{ down_raw, sh_2d }, 0);
            const summed = try sup.allSum(g, d, packed_in);
            down_raw = try g.sliceAxis(summed, 0, 0, total);
            sh_raw = try g.reshape(try g.sliceAxis(summed, 0, total, total + bs), &.{ B, S, H });
        }

        const down_normed = try applyExpertNorm(g, down_raw, w.ones_h, w.expert_output_norm, norm_sel, c.shared.eps, dt);
        const experts_out = if (inv_opt) |inv|
            try g.reshape(try g.take(down_normed, inv, 0), &.{ B, S, K, H })
        else
            try g.reshape(down_normed, &.{ B, S, K, H });

        const w_f32 = try g.expandDims(try g.astype(scores, .float32), -1);
        const routed_sum = try g.astype(try g.sum(try g.mul(try g.astype(experts_out, .float32), w_f32), -2, false), dt);
        const sh_down = try g.astype(try g.rmsNorm(try g.astype(sh_raw, .float32), w.shared_norm, c.shared.eps), dt);
        return parent.keep(try g.add(routed_sum, sh_down));
    }
};

fn applyExpertNorm(parent: *Graph, y: Array, ones_h: Array, scale: Array, sel: Array, eps: f32, out_dt: ops.Dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const normed_unit = try t.rmsNorm(try t.astype(y, .float32), ones_h, eps);
    const s_sel = try t.take(scale, sel, 0);
    return parent.keep(try t.astype(try t.mul(normed_unit, s_sel), out_dt));
}

fn route(w: *const Moe.Weights, g: *Graph, logits: Array, out_dt: ops.Dtype) ![2]Array {
    const r = (try router_kernel.moeRouterTopK(g.s, logits, w.router_bias, w.top_k, .sigmoid_bias, true, w.route_scale, out_dt, 0, 0, null)) orelse
        try routing.hy3RoutingChain(logits, w.router_bias, w.top_k, true, w.route_scale, g.s);
    if (r.gate_logit.ctx != null) _ = mlx.mlx_array_free(r.gate_logit);
    const inds = g.adopt(r.inds) catch |e| {
        _ = mlx.mlx_array_free(r.norm_scores);
        return e;
    };
    const scores = try g.adopt(r.norm_scores);
    return .{ inds, if (ops.dtype(scores) != out_dt) try g.astype(scores, out_dt) else scores };
}

fn expertMm(parent: *Graph, x: Array, bank: *const Bank, lhs: Array, rhs: Array, is_sorted: bool) !Array {
    var t = parent.scope();
    defer t.deinit();
    var y = mlx.mlx_array_new();
    gatherExpertMm(&y, x, bank.w, bank.s, bank.b, lhs, rhs, bank.qp.bits, bank.qp.group_size, bank.qp.mode, is_sorted, t.s) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    return parent.keep(try t.adopt(y));
}
