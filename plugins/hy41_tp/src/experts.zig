//! A layer's feed-forward part: the dense SwiGLU, or 16 of 512 experts that work in a narrower latent space beside one shared expert that
//! does not. Each returns this rank's part; the ranks' sum goes through the layer's output norm.

const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");
const declined = @import("declined.zig");
const forms = @import("forms.zig");
const weights = @import("weights.zig");
const Config = @import("../config.zig").Config;

const mlx = kit.mlx;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Matrix = weights.Matrix;
const Reader = weights.Reader;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;

/// `gate_up`: the gate's rows, then the up's.
pub const SwiGlu = struct {
    gate_up: Matrix,
    down: Matrix,

    pub fn read(r: *const Reader, i: usize) !SwiGlu {
        const at = "model.layers.{d}.mlp.";
        return .{ .gate_up = try r.joined(at ++ "gate_proj", at ++ "up_proj", .{i}, 0), .down = try r.matrix(at ++ "down_proj", .{i}) };
    }
};

pub fn dense(g: *Graph, m: *const SwiGlu, x: A) !A {
    return m.down.times(g, try gated(g, try m.gate_up.times(g, x)));
}

pub fn gated(g: *Graph, both: A) !A {
    const n = @divExact(shape(both)[1], 2);
    return g.mul(try g.silu(try g.sliceAxis(both, 1, 0, n)), try g.sliceAxis(both, 1, n, 2 * n));
}

/// `gate_up`: each expert's gate rows, then its up rows.
pub const Experts = struct {
    router: A,
    /// The same in BF16, where the pack has it so, for a row alone: half the bytes. More rows go through MLX's F32 products.
    narrow: ?A,
    bias: A,
    latent: Matrix,
    gate_up: Matrix,
    down: Matrix,
    /// The shared expert's gate rows, then its up rows.
    shared: Matrix,
    /// From the experts' latent sum and the shared expert's inner numbers beside it to the stream.
    close: Matrix,
    /// `gate_up` and `down` once more, where the load has room for them.
    blocks: ?fast.experts.Blocks,

    pub fn read(r: *const Reader, i: usize) !Experts {
        const at = "model.layers.{d}.mlp.";
        const n: c_int = @intCast(r.cfg.n_routed_experts);
        const k: c_int = @intCast(r.cfg.routed_expert_hidden_size);
        const inner: c_int = @intCast(r.cfg.moe_intermediate_size / r.tp.world_size);
        const gate_up = try (try r.matrices(at ++ "experts.gate_up_proj", at ++ "experts.gate_up_proj", .{i})).as(r.g, &.{ n, 2, inner });
        const down = try (try r.matrices(at ++ "experts.down_proj", at ++ "experts.down_proj", .{i})).as(r.g, &.{ n, k });
        const router, const narrow = try r.both(at ++ "gate.weight", .{i});
        return .{
            .router = router,
            .narrow = narrow,
            .bias = try r.get(at ++ "gate.e_score_correction_bias", .{i}),
            .latent = try r.matrix(at ++ "routed_expert_down_proj", .{i}),
            .gate_up = gate_up,
            .down = down,
            .shared = try r.joined(at ++ "shared_experts.gate_proj", at ++ "shared_experts.up_proj", .{i}, 0),
            .close = try r.joined(at ++ "routed_expert_up_proj", at ++ "shared_experts.down_proj", .{i}, 1),
            .blocks = if (r.blocks) .{ .gate_up = try r.blocked(gate_up), .down = try r.blocked(down) } else null,
        };
    }

    /// The router's numbers that `rows` rows read.
    fn routerOf(m: *const Experts, rows: usize) A {
        return if (rows == 1) m.narrow orelse m.router else m.router;
    }

    pub fn codes(m: *const Experts, limit: f32) fast.experts.Weights {
        return .{ .latent = m.latent.codes(), .shared = m.shared.codes(), .close = m.close.codes(), .gate_up = m.gate_up.codes(), .down = m.down.codes(), .bits = m.gate_up.bits, .limit = limit, .blocks = m.blocks };
    }

    /// What it multiplies `rows` rows by before the experts are known.
    pub fn next(m: *const Experts, rows: usize) [3]A {
        return .{ m.routerOf(rows), m.latent.w, m.shared.w };
    }
};

/// For tests: is shown each call's picks.
pub var watch: ?*const fn (A) anyerror!void = null;

/// `apart`: each row of `x` is another request's.
pub fn experts(g: *Graph, cfg: *const Config, m: *const Experts, x: A, apart: bool) !A {
    const to = try route(g, cfg, m, x);
    if (watch) |f| try f(to.ids);
    const w = m.codes(cfg.swiglu_limit);
    if (try fast.experts.half(g, &w, x, to, apart)) |y| return y;
    declined.note(.experts, fast.experts.refusal(g.s, &w, x, to.ids, to.weights));
    const rows = shape(x)[0];
    const beside = try m.shared.times(g, x);
    const low = try fast.experts.behindShared(g, try m.latent.times(g, x), beside);
    const sh = shape(m.gate_up.w);
    const inner = sh[2];
    const both = try (try m.gate_up.as(g, &.{ sh[0], 2 * inner })).picked(g, try g.reshape(low, &.{ rows, 1, 1, -1 }), to.ids);
    const most = try g.scalarLike(both, cfg.swiglu_limit);
    const gate = try g.silu(try g.minimum(try g.sliceAxis(both, 3, 0, inner), most));
    const up = try g.call(mlx.mlx_clip, .{ try g.sliceAxis(both, 3, inner, 2 * inner), try g.neg(most), most });
    const each = try m.down.picked(g, try g.mul(gate, up), to.ids);
    const routed = try g.sum(try g.mul(try g.reshape(each, &.{ rows, shape(to.ids)[1], -1 }), try g.expandDims(to.weights, 2)), 1, false);
    return m.close.times(g, try g.concat(&.{ try g.astype(routed, dtype(x)), try gated(g, beside) }, 1));
}

/// F32 `x @ router.T`. A few rows go as a batch of vectors: one launch in which each keeps the kernel, and so the words, that it has alone.
/// MLX's product of two matrices takes longer for them than for one row and reads no less.
pub fn affinities(g: *Graph, router: A, x: A) !A {
    const r, const d = shape(x)[0..2].*;
    if (r > 32) return g.matmul(x, try g.transpose(router, &.{ 1, 0 }));
    return g.reshape(try g.matmul(router, try g.reshape(x, &.{ r, d, 1 })), &.{ r, shape(router)[0] });
}

/// Each row's experts and their weights in F32, `[rows, picks]`. The bias takes part in the choice only.
pub fn route(g: *Graph, cfg: *const Config, m: *const Experts, x: A) !fast.experts.Route {
    const k: c_int = @intCast(cfg.num_experts_per_tok);
    const rows: usize = @intCast(shape(x)[0]);
    if (k == fast.experts.topk and forms.takes(.route, rows)) if (m.narrow) |narrow| if (try fast.experts.routeRows(g, narrow, x, m.bias, cfg.routed_scaling_factor)) |to| {
        forms.ran(.routed, rows);
        return to;
    };
    if (k == fast.experts.topk) if (try fast.experts.routeRow(g, m.routerOf(rows), x, m.bias, cfg.routed_scaling_factor)) |to| return to;
    const logits = try affinities(g, m.router, try g.astype(x, .float32));
    if (k == fast.experts.topk) {
        if (try fast.experts.route(g, logits, m.bias, cfg.routed_scaling_factor)) |to| return to;
        declined.note(.route, fast.experts.routeRefusal(g.s, logits, m.bias));
    }
    const scores = try g.sigmoid(logits);
    const ids = try g.sliceAxis(try g.argpartition(try g.neg(try g.add(scores, m.bias)), k - 1, 1), 1, 0, k);
    const own = try g.takeAlong(scores, ids, 1);
    const share = try g.div(own, try g.addScalar(try g.sum(own, 1, true), 1e-20));
    return .{ .ids = ids, .weights = try g.mulScalar(share, cfg.routed_scaling_factor) };
}
