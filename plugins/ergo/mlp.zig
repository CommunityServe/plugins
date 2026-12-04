//! Amazon Ergo FFNs: 2-matrix ReLU^2 dense MLP (`down(relu(up(x))^2)`, layer 0) and MoE (layers 1..63) with FP32
//! `sigmoid_topk` routing (`scores + router_bias` selection, unbiased sum-normalized scaled weights), 2-matrix ReLU^2
//! MXFP4 or EXL3 (`mul1`) routed experts, per-expert FP32 output RMSNorm (`expert_output_norm.scale[e]`), and a ReLU^2
//! shared expert with FP32 output RMSNorm (`shared_expert_output_norm.scale`).

const kit = @import("mlx_serve");
const sushi_exl3 = @import("sushi_exl3");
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
    pub const Experts = union(enum) {
        mxfp4: struct { up: Bank, down: Bank },
        exl3: struct { up: sushi_exl3.Proj, down: sushi_exl3.Proj, tile_major: bool = false },
    };

    pub const Weights = struct {
        /// FP32 `[hidden, experts]` router kernel (`gate_kernel` pre-cast at load for FP32 accumulation).
        router: Array,
        /// FP32 `[experts]` selection bias added to sigmoid scores.
        router_bias: Array,
        experts_bank: Experts,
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
        /// Expert-parallel range `[ep_start, ep_start + ep_count)` when `ep_count > 0`; 0 = TP/non-EP.
        ep_start: c_int = 0,
        ep_count: c_int = 0,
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

        const logits = if (ops.dtype(w.router) == .bfloat16)
            if (sup.fusedGlueEnabled() and dt == .bfloat16 and mlx.streamIsGpu(g.s) and B == 1 and S >= 1 and S <= 16 and @rem(H, 4) == 0 and H >= 4)
                try ergoRouterBf16Mr(g, x, w.router, S, H, w.experts)
            else
                try g.matmul(try g.astype(x, .float32), try g.astype(try g.transpose(w.router, &.{ 1, 0 }), .float32))
        else
            try g.matmul(try g.astype(x, .float32), w.router);
        const r = try route(w, g, logits, dt);
        const inds = r[0];
        const scores = r[1];
        sup.Prof.markPair(.router, inds, scores);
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

        switch (w.experts_bank) {
            .mxfp4 => |eb| {
                if (bs == 1) {
                    const x1 = try g.reshape(x, &.{ 1, 1, H });
                    const up3 = try expertMm(g, x1, &eb.up, none, flat, false);
                    const act = try relu2(g, try g.reshape(up3, &.{ K, w.inter }));
                    const down3 = try expertMm(g, try g.expandDims(act, -2), &eb.down, none, flat, false);
                    down_raw = try g.reshape(down3, &.{ K, H });
                } else {
                    const pack = try packSortedRoute(g, flat, K, w.experts);
                    const x_flat = try g.reshape(x, &.{ bs, H });
                    const x_rep = try g.reshape(try g.take(x_flat, pack.lhs, 0), &.{ total, 1, H });
                    const up3 = try expertMm(g, x_rep, &eb.up, none, pack.sorted, true);
                    const act = try relu2(g, try g.reshape(up3, &.{ total, w.inter }));
                    const down3 = try expertMm(g, try g.expandDims(act, -2), &eb.down, none, pack.sorted, true);
                    down_raw = try g.reshape(down3, &.{ total, H });
                    norm_sel = pack.sorted;
                    inv_opt = pack.inv;
                }
            },
            .exl3 => |eb| {
                sushi_exl3.kernels.setDecodeParams(.mul1);
                const tile_order: sushi_exl3.kernels.TileOrder = if (eb.tile_major) .tile_major else .pack;
                const is_ep = w.ep_count > 0;
                const ep_lim: c_int = if (is_ep) w.ep_count else 0x7fffffff;
                if (bs == 1) {
                    const flat_u32 = if (ops.dtype(flat) == .uint32) flat else try g.astype(flat, .uint32);
                    const slots_use = if (is_ep)
                        try ergoEpMapSlots(g, flat_u32, total, w.ep_start, w.ep_count, 0xffffffff)
                    else
                        flat_u32;
                    const x_in = try g.reshape(x, &.{H});
                    const can_one_row = sushi_exl3.kernels.oneRowCoopServes(@divExact(H, 16), @divExact(w.inter, 16)) and
                        sushi_exl3.kernels.oneRowCoopServes(@divExact(w.inter, 16), @divExact(H, 16));
                    const use_one_row = (is_ep or eb.tile_major or sup.exl3OneRowEnabled()) and can_one_row;
                    if (is_ep and !use_one_row) return error.InvalidExl3Shape;
                    const prep_up = try g.adopt(if (use_one_row)
                        try ergoPrepareLane(g.s, x_in, eb.up.suh, slots_use, H, total, ep_lim)
                    else
                        try sushi_exl3.kernels.prepareIndexed(g.s, x_in, eb.up.suh, slots_use));
                    sup.Prof.mark(.routed_prep, prep_up);
                    const up_inner = try g.adopt(if (use_one_row)
                        try sushi_exl3.kernels.downLaneCoopOrdered(g.s, prep_up, eb.up.trellis, slots_use, true, tile_order)
                    else
                        try sushi_exl3.kernels.indexedGemvCoopF16(g.s, prep_up, eb.up.trellis, slots_use));
                    sup.Prof.mark(.routed_up, up_inner);
                    const prep_down = try g.adopt(try ergoExl3Relu2Bridge(g.s, up_inner, eb.up.svh, eb.down.suh, slots_use, w.inter, total, use_one_row, ep_lim));
                    sup.Prof.mark(.routed_brg, prep_down);
                    const down_inner = try g.adopt(if (use_one_row)
                        try sushi_exl3.kernels.downLaneCoopOrdered(g.s, prep_down, eb.down.trellis, slots_use, true, tile_order)
                    else
                        try sushi_exl3.kernels.indexedGemvCoopF16(g.s, prep_down, eb.down.trellis, slots_use));
                    sup.Prof.mark(.routed_dn, down_inner);
                    down_raw = try g.adopt(if (is_ep)
                        try ergoFinishEp(g.s, down_inner, eb.down.svh, slots_use, H, total, ep_lim)
                    else
                        try sushi_exl3.kernels.finishIndexedAs(g.s, down_inner, eb.down.svh, slots_use, dt));
                    sup.Prof.mark(.routed_fin, down_raw);
                    if (is_ep) norm_sel = slots_use;
                } else {
                    const flat_u32 = if (ops.dtype(flat) == .uint32) flat else try g.astype(flat, .uint32);
                    const slots_src = if (is_ep)
                        try ergoEpMapSlots(g, flat_u32, total, w.ep_start, w.ep_count, @intCast(w.ep_count))
                    else
                        flat_u32;
                    const win_experts: c_int = if (is_ep) w.ep_count else w.experts;
                    const win: c_int = if (bs <= 16) 16 else sushi_exl3.kernels.gemmWindowRows();
                    const aligned = sushi_exl3.kernels.gemmWindowAligned();
                    const use_gpu_win = aligned and win_experts > 0 and win_experts <= sushi_exl3.sorted_windows.GPU_WINDOW_MAX_EXPERTS;
                    if (is_ep and !use_gpu_win) return error.InvalidExl3Shape;
                    if (use_gpu_win) {
                        const order = try g.argsort(slots_src, 0);
                        const order_i = if (ops.dtype(order) == .int32) order else try g.astype(order, .int32);
                        const sorted_u32 = try g.take(slots_src, order, 0);
                        const lhs = try g.call(mlx.mlx_floor_divide, .{ order_i, try g.adopt(mlx.mlx_array_new_int(K)) });
                        const x_flat = try g.reshape(x, &.{ bs, H });
                        const x_rep_2d = try g.take(x_flat, lhs, 0);
                        const gpu_meta = try sushi_exl3.sorted_windows.buildGpuWindowTable(g.s, sorted_u32, order_i, total, win, win_experts);
                        defer _ = mlx.mlx_array_free(gpu_meta.table.starts);
                        defer _ = mlx.mlx_array_free(gpu_meta.table.nlives);
                        const inv = try g.adopt(gpu_meta.inverse);
                        const tab: sushi_exl3.kernels.WindowTable = .{
                            .starts = gpu_meta.table.starts,
                            .nlives = gpu_meta.table.nlives,
                            .nwin = @min(gpu_meta.table.nwin, total),
                        };
                        const prep_up = try g.adopt(if (is_ep)
                            try ergoPrepare2dEp(g.s, x_rep_2d, eb.up.suh, sorted_u32, H, total, ep_lim)
                        else
                            try sushi_exl3.kernels.prepareIndexed(g.s, x_rep_2d, eb.up.suh, sorted_u32));
                        const up_inner = try g.adopt(try sushi_exl3.kernels.innerGemmSortedTableOrdered(g.s, prep_up, eb.up.trellis, sorted_u32, win, true, tab, tile_order));
                        const prep_down = try g.adopt(try ergoExl3Relu2Bridge(g.s, up_inner, eb.up.svh, eb.down.suh, sorted_u32, w.inter, total, false, ep_lim));
                        const down_inner = try g.adopt(try sushi_exl3.kernels.innerGemmSortedTableOrdered(g.s, prep_down, eb.down.trellis, sorted_u32, win, true, tab, tile_order));
                        down_raw = try g.adopt(if (is_ep)
                            try ergoFinishEp(g.s, down_inner, eb.down.svh, sorted_u32, H, total, ep_lim)
                        else
                            try sushi_exl3.kernels.finishIndexedAs(g.s, down_inner, eb.down.svh, sorted_u32, dt));
                        norm_sel = sorted_u32;
                        inv_opt = inv;
                    } else {
                        const pack = try packSortedRoute(g, flat, K, w.experts);
                        const sorted_u32 = if (ops.dtype(pack.sorted) == .uint32) pack.sorted else try g.astype(pack.sorted, .uint32);
                        const x_flat = try g.reshape(x, &.{ bs, H });
                        const x_rep_2d = try g.take(x_flat, pack.lhs, 0);
                        const tab = try sushi_exl3.kernels.gemmWindowTable(g.s, sorted_u32, total, win, aligned);
                        defer _ = mlx.mlx_array_free(tab.starts);
                        defer _ = mlx.mlx_array_free(tab.nlives);
                        const prep_up = try g.adopt(try sushi_exl3.kernels.prepareIndexed(g.s, x_rep_2d, eb.up.suh, sorted_u32));
                        const up_inner = try g.adopt(try sushi_exl3.kernels.innerGemmSortedTableOrdered(g.s, prep_up, eb.up.trellis, sorted_u32, win, aligned, tab, tile_order));
                        const prep_down = try g.adopt(try ergoExl3Relu2Bridge(g.s, up_inner, eb.up.svh, eb.down.suh, sorted_u32, w.inter, total, false, ep_lim));
                        const down_inner = try g.adopt(try sushi_exl3.kernels.innerGemmSortedTableOrdered(g.s, prep_down, eb.down.trellis, sorted_u32, win, aligned, tab, tile_order));
                        down_raw = try g.adopt(try sushi_exl3.kernels.finishIndexedAs(g.s, down_inner, eb.down.svh, sorted_u32, dt));
                        norm_sel = pack.sorted;
                        inv_opt = pack.inv;
                    }
                }
            },
        }

        const sh_up = try w.shared_up.forward(g, x);
        const sh_act = try relu2(g, sh_up);
        sup.Prof.mark(.shared_up, sh_act);
        var sh_raw = try w.shared_down.forward(g, sh_act);
        sup.Prof.mark(.shared_dn, sh_raw);

        if (w.ep_count > 0) {
            // Expert-parallel path: each rank reduces its local full-width experts BEFORE all_sum,
            // packing only [routed_local (bs, H), sh_raw (bs, H)] = [2*bs, H] (4.5x smaller RDMA).
            const sel_u32 = if (ops.dtype(norm_sel) == .uint32) norm_sel else try g.astype(norm_sel, .uint32);
            const inv_u32 = if (inv_opt) |inv|
                (if (ops.dtype(inv) == .uint32) inv else try g.astype(inv, .uint32))
            else
                sel_u32;
            var routed_local = try ergoEpRoutedSumFused(
                g,
                down_raw,
                w.expert_output_norm,
                sel_u32,
                scores,
                inv_u32,
                bs,
                H,
                K,
                w.ep_count,
                inv_opt != null,
                c.shared.eps,
            );
            sup.Prof.mark(.moe_epil, routed_local);
            if (w.dist) |d| {
                const sh_2d = try g.reshape(sh_raw, &.{ bs, H });
                const packed_in = try g.concat(&.{ routed_local, sh_2d }, 0);
                const summed = try sup.allSum(g, d, packed_in);
                sup.Prof.mark(.moe_allsum, summed);
                routed_local = try g.sliceAxis(summed, 0, 0, bs);
                sh_raw = try g.reshape(try g.sliceAxis(summed, 0, bs, 2 * bs), &.{ B, S, H });
            }
            const sh_down = try g.astype(try g.rmsNorm(try g.astype(sh_raw, .float32), w.shared_norm, c.shared.eps), dt);
            const routed_out = if (ops.dtype(routed_local) == dt) routed_local else try g.astype(routed_local, dt);
            return parent.keep(try g.add(try g.reshape(routed_out, &.{ B, S, H }), sh_down));
        }

        if (w.dist) |d| {
            const sh_2d = try g.reshape(sh_raw, &.{ bs, H });
            const packed_in = try g.concat(&.{ down_raw, sh_2d }, 0);
            const summed = try sup.allSum(g, d, packed_in);
            sup.Prof.mark(.moe_allsum, summed);
            down_raw = try g.sliceAxis(summed, 0, 0, total);
            sh_raw = try g.reshape(try g.sliceAxis(summed, 0, total, total + bs), &.{ B, S, H });
        }

        if (sup.fusedGlueEnabled() and dt == .bfloat16 and ops.dtype(down_raw) == .bfloat16 and ops.dtype(sh_raw) == .bfloat16 and mlx.streamIsGpu(g.s) and B == 1 and @rem(H, 4) == 0 and H >= 128 and K >= 1 and K <= 16) {
            const sel_u32 = if (ops.dtype(norm_sel) == .uint32) norm_sel else try g.astype(norm_sel, .uint32);
            const inv_u32 = if (inv_opt) |inv|
                (if (ops.dtype(inv) == .uint32) inv else try g.astype(inv, .uint32))
            else
                sel_u32;
            const out_fused = try ergoMoeEpilogueFused(
                g,
                down_raw,
                sh_raw,
                w.expert_output_norm,
                w.shared_norm,
                sel_u32,
                scores,
                inv_u32,
                S,
                H,
                K,
                inv_opt != null,
                c.shared.eps,
            );
            sup.Prof.mark(.moe_epil, out_fused);
            return parent.keep(out_fused);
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

const SortedRoutePack = struct {
    inv: Array,
    sorted: Array,
    lhs: Array,
};

fn packSortedRoute(g: *Graph, flat: Array, K: c_int, experts: c_int) !SortedRoutePack {
    if (try verify_kernels.moePrefillRoutePack(g.s, flat, K, experts)) |p| {
        const inv = g.adopt(p.inverse) catch |e| {
            _ = mlx.mlx_array_free(p.sorted);
            _ = mlx.mlx_array_free(p.lhs);
            return e;
        };
        const sorted = g.adopt(p.sorted) catch |e| {
            _ = mlx.mlx_array_free(p.lhs);
            return e;
        };
        const lhs = try g.adopt(p.lhs);
        return .{ .inv = inv, .sorted = sorted, .lhs = lhs };
    }
    const order = try g.argsort(flat, 0);
    const inv = try g.argsort(order, 0);
    const sorted = try g.take(flat, order, 0);
    const lhs = try g.call(mlx.mlx_floor_divide, .{ order, try g.adopt(mlx.mlx_array_new_int(K)) });
    return .{ .inv = inv, .sorted = sorted, .lhs = lhs };
}

/// Fused EXL3 ReLU^2 bridge: finishes `up_proj` (`H128 * sc * up_svh[e]`), applies `relu(v)^2`, and prepares
/// `down_proj` (`* down_suh[e]`, `H128 * sc`, stored as `F16 [nslots, dim]`) in a single Metal dispatch.
const ERGO_EXL3_RELU2_BRIDGE_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(E_LIM)) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(DIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(DIM) + base;
    \\const float sc = 0.08838834764831845f;
    \\float4 v = float4(
    \\  float(up_inner[xb + lane]),
    \\  float(up_inner[xb + lane + 32u]),
    \\  float(up_inner[xb + lane + 64u]),
    \\  float(up_inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\const float u0 = max((s0 + s2) * sc * float(up_svh[sb + lane]), 0.0f);
    \\const float u1 = max((s1 + s3) * sc * float(up_svh[sb + lane + 32u]), 0.0f);
    \\const float u2 = max((s0 - s2) * sc * float(up_svh[sb + lane + 64u]), 0.0f);
    \\const float u3 = max((s1 - s3) * sc * float(up_svh[sb + lane + 96u]), 0.0f);
    \\v = float4(
    \\  (u0 * u0) * float(down_suh[sb + lane]),
    \\  (u1 * u1) * float(down_suh[sb + lane + 32u]),
    \\  (u2 * u2) * float(down_suh[sb + lane + 64u]),
    \\  (u3 * u3) * float(down_suh[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\y[xb + lane] = half((s0 + s2) * sc);
    \\y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\y[xb + lane + 96u] = half((s1 - s3) * sc);
;

const BridgeKey = struct { dim: c_int, nslots: c_int, ep_lim: c_int };

const BridgeCfgCache = struct {
    const cap = 32;
    keys: [cap]?BridgeKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const BridgeCfgCache, key: BridgeKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.dim == key.dim and v.nslots == key.nslots and v.ep_lim == key.ep_lim) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *BridgeCfgCache, key: BridgeKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

const ERGO_PREPARE_LANE_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(E_LIM)) return;
    \\const uint base = block * 128u;
    \\const size_t yb = (size_t)slot * (size_t)(DIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(DIM) + base;
    \\float4 v = float4(
    \\  float(x[base + lane]) * float(suh[sb + lane]),
    \\  float(x[base + lane + 32u]) * float(suh[sb + lane + 32u]),
    \\  float(x[base + lane + 64u]) * float(suh[sb + lane + 64u]),
    \\  float(x[base + lane + 96u]) * float(suh[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\const float sc = 0.08838834764831845f;
    \\const uint lslot = ((lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u));
    \\y[yb + lslot] = half((s0 + s2) * sc);
    \\y[yb + lslot + 32u] = half((s1 + s3) * sc);
    \\y[yb + lslot + 64u] = half((s0 - s2) * sc);
    \\y[yb + lslot + 96u] = half((s1 - s3) * sc);
;

const ERGO_EXL3_RELU2_BRIDGE_LANE_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(E_LIM)) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(DIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(DIM) + base;
    \\const float sc = 0.08838834764831845f;
    \\float4 v = float4(
    \\  float(up_inner[xb + lane]),
    \\  float(up_inner[xb + lane + 32u]),
    \\  float(up_inner[xb + lane + 64u]),
    \\  float(up_inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\const float u0 = max((s0 + s2) * sc * float(up_svh[sb + lane]), 0.0f);
    \\const float u1 = max((s1 + s3) * sc * float(up_svh[sb + lane + 32u]), 0.0f);
    \\const float u2 = max((s0 - s2) * sc * float(up_svh[sb + lane + 64u]), 0.0f);
    \\const float u3 = max((s1 - s3) * sc * float(up_svh[sb + lane + 96u]), 0.0f);
    \\v = float4(
    \\  (u0 * u0) * float(down_suh[sb + lane]),
    \\  (u1 * u1) * float(down_suh[sb + lane + 32u]),
    \\  (u2 * u2) * float(down_suh[sb + lane + 64u]),
    \\  (u3 * u3) * float(down_suh[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\const uint lslot = ((lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u));
    \\y[xb + lslot] = half((s0 + s2) * sc);
    \\y[xb + lslot + 32u] = half((s1 + s3) * sc);
    \\y[xb + lslot + 64u] = half((s0 - s2) * sc);
    \\y[xb + lslot + 96u] = half((s1 - s3) * sc);
;

var prepare_lane_kernel: ?mlx.mlx_fast_metal_kernel = null;
var prepare_lane_cfgs: BridgeCfgCache = .{};
var relu2_bridge_kernel: ?mlx.mlx_fast_metal_kernel = null;
var relu2_bridge_lane_kernel: ?mlx.mlx_fast_metal_kernel = null;
var relu2_bridge_cfgs: BridgeCfgCache = .{};

fn ergoPrepareLane(s: mlx.mlx_stream, x_in: Array, suh: Array, slots: Array, dim: c_int, nslots: c_int, ep_lim: c_int) !Array {
    if (dim <= 0 or @rem(dim, 128) != 0 or nslots <= 0) return error.InvalidExl3Shape;
    const key: BridgeKey = .{ .dim = dim, .nslots = nslots, .ep_lim = ep_lim };
    const cfg = prepare_lane_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * @divExact(dim, 128), nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_LIM", ep_lim));
        prepare_lane_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "suh", "slots" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(
        &prepare_lane_kernel,
        "ergo_exl3_prepare_lane",
        &ins,
        &outs,
        ERGO_PREPARE_LANE_SOURCE,
        "",
    );
    const ov = try sushi_exl3.kernels.applyOuts(s, kernel, &.{ x_in, suh, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

fn ergoExl3Relu2Bridge(
    s: mlx.mlx_stream,
    up_inner: Array,
    up_svh: Array,
    down_suh: Array,
    slots: Array,
    dim: c_int,
    nslots: c_int,
    lane_order: bool,
    ep_lim: c_int,
) !Array {
    if (dim <= 0 or @rem(dim, 128) != 0 or nslots <= 0) return error.InvalidExl3Shape;
    const key: BridgeKey = .{ .dim = dim, .nslots = nslots, .ep_lim = ep_lim };
    const cfg = relu2_bridge_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * @divExact(dim, 128), nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_LIM", ep_lim));
        relu2_bridge_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "up_inner", "up_svh", "down_suh", "slots" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = if (lane_order)
        try sushi_exl3.kernels.getNamedKernel(
            &relu2_bridge_lane_kernel,
            "ergo_exl3_relu2_bridge_lane",
            &ins,
            &outs,
            ERGO_EXL3_RELU2_BRIDGE_LANE_SOURCE,
            "",
        )
    else
        try sushi_exl3.kernels.getNamedKernel(
            &relu2_bridge_kernel,
            "ergo_exl3_relu2_bridge",
            &ins,
            &outs,
            ERGO_EXL3_RELU2_BRIDGE_SOURCE,
            "",
        );
    const ov = try sushi_exl3.kernels.applyOuts(s, kernel, &.{ up_inner, up_svh, down_suh, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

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

/// Fused MoE epilogue: per-expert FP32 output RMSNorm + optional sorted-to-unsorted remap + weighted routed sum
/// + shared expert FP32 output RMSNorm + residual branch addition in one vectorized float4 Metal dispatch.
const ERGO_MOE_EPILOGUE_SOURCE: [:0]const u8 =
    \\uint row = uint(threadgroup_position_in_grid.x);
    \\uint tid = uint(thread_index_in_threadgroup);
    \\constexpr uint H = uint(HIDDEN);
    \\constexpr uint H4 = H / 4u;
    \\constexpr uint K = uint(TOP_K);
    \\constexpr uint TGS = 256u;
    \\threadgroup float tg_sum[8];
    \\threadgroup float inv_r[K + 1u];
    \\threadgroup uint eids[K];
    \\threadgroup uint src_idx[K];
    \\threadgroup float wts[K];
    \\if (tid < K) {
    \\  const uint slot = row * K + tid;
    \\  const uint src = (USE_INV != 0) ? uint(inv_map[slot]) : slot;
    \\  src_idx[tid] = src;
    \\  eids[tid] = uint(sel[src]);
    \\  wts[tid] = float(scores[slot]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float eps = eps_in[0];
    \\const device bfloat4* dr4 = (const device bfloat4*)down_raw;
    \\const device bfloat4* sh4 = (const device bfloat4*)sh_raw;
    \\const device float4* en4  = (const device float4*)exp_norm;
    \\const device float4* sn4  = (const device float4*)sh_norm;
    \\device bfloat4* out4      = (device bfloat4*)out;
    \\for (uint k = 0; k <= K; k++) {
    \\  const size_t base4 = (k < K) ? (size_t)src_idx[k] * H4 : (size_t)row * H4;
    \\  float sq = 0.0f;
    \\  if (k < K) {
    \\    for (uint i = tid; i < H4; i += TGS) {
    \\      const float4 v = float4(dr4[base4 + i]);
    \\      sq += dot(v, v);
    \\    }
    \\  } else {
    \\    for (uint i = tid; i < H4; i += TGS) {
    \\      const float4 v = float4(sh4[base4 + i]);
    \\      sq += dot(v, v);
    \\    }
    \\  }
    \\  const float s = simd_sum(sq);
    \\  if (thread_index_in_simdgroup == 0) tg_sum[simdgroup_index_in_threadgroup] = s;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simdgroup_index_in_threadgroup == 0) {
    \\    const float x = (thread_index_in_simdgroup < 8) ? tg_sum[thread_index_in_simdgroup] : 0.0f;
    \\    const float r = simd_sum(x);
    \\    if (thread_index_in_simdgroup == 0) inv_r[k] = rsqrt(r * (1.0f / float(H)) + eps);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\const size_t sh_base4 = (size_t)row * H4;
    \\for (uint i = tid; i < H4; i += TGS) {
    \\  float4 acc = float4(0.0f);
    \\  for (uint k = 0; k < K; k++) {
    \\    const float4 v = float4(dr4[(size_t)src_idx[k] * H4 + i]) * inv_r[k] * en4[(size_t)eids[k] * H4 + i];
    \\    acc += float4(bfloat4(v)) * wts[k];
    \\  }
    \\  const float4 sh_v = float4(sh4[sh_base4 + i]) * inv_r[K] * sn4[i];
    \\  out4[sh_base4 + i] = bfloat4(float4(bfloat4(acc)) + float4(bfloat4(sh_v)));
    \\}
;

const MoeEpKey = struct { h: c_int, k: c_int, s: c_int, use_inv: bool };

const MoeEpCfgCache = struct {
    const cap = 32;
    keys: [cap]?MoeEpKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const MoeEpCfgCache, key: MoeEpKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.h == key.h and v.k == key.k and v.s == key.s and v.use_inv == key.use_inv) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *MoeEpCfgCache, key: MoeEpKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

var moe_ep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var moe_ep_cfgs: MoeEpCfgCache = .{};

fn ergoMoeEpilogueFused(
    g: *Graph,
    down_raw: Array,
    sh_raw: Array,
    exp_norm: Array,
    sh_norm: Array,
    sel: Array,
    scores: Array,
    inv_map: Array,
    s_rows: c_int,
    hidden: c_int,
    top_k: c_int,
    use_inv: bool,
    eps: f32,
) !Array {
    const key: MoeEpKey = .{ .h = hidden, .k = top_k, .s = s_rows, .use_inv = use_inv };
    const cfg = moe_ep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ 1, s_rows, hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, s_rows * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP_K", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "USE_INV", if (use_inv) 1 else 0));
        moe_ep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "down_raw", "sh_raw", "exp_norm", "sh_norm", "sel", "scores", "inv_map", "eps_in" };
    const outs = [_][*:0]const u8{"out"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(
        &moe_ep_kernel,
        "ergo_moe_epilogue",
        &ins,
        &outs,
        ERGO_MOE_EPILOGUE_SOURCE,
        "",
    );
    const eps_slice = [_]f32{eps};
    const eps_arr = try g.fromSlice(f32, &eps_slice, &.{1});
    const ov = try sushi_exl3.kernels.applyOuts(g.s, kernel, &.{ down_raw, sh_raw, exp_norm, sh_norm, sel, scores, inv_map, eps_arr }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return g.adopt(out);
}

/// Multi-row BF16-weight FP32-accum router GEMV (`[1, S, H] x [E, H]^T -> [1, S, E]` FP32, `S <= 16`).
/// Reads each expert's BF16 row once across all `S` rows and accumulates exact FP32 dot products.
const ERGO_ROUTER_BF16_MR_SOURCE: [:0]const u8 =
    \\uint e = uint(threadgroup_position_in_grid.x);
    \\uint tid = uint(thread_index_in_threadgroup);
    \\constexpr uint H4 = uint(HIDDEN) / 4u;
    \\constexpr uint S = uint(ROWS);
    \\constexpr uint TGS = 128u;
    \\threadgroup float tg_sum[4];
    \\const device bfloat4* x4 = (const device bfloat4*)x;
    \\const device bfloat4* w4 = (const device bfloat4*)w_t + (size_t)e * H4;
    \\float acc[S];
    \\for (uint r = 0u; r < S; r++) acc[r] = 0.0f;
    \\for (uint i = tid; i < H4; i += TGS) {
    \\  const float4 wv = float4(w4[i]);
    \\  for (uint r = 0u; r < S; r++) {
    \\    acc[r] += dot(float4(x4[(size_t)r * H4 + i]), wv);
    \\  }
    \\}
    \\for (uint r = 0u; r < S; r++) {
    \\  const float s = simd_sum(acc[r]);
    \\  if (thread_index_in_simdgroup == 0u) tg_sum[simdgroup_index_in_threadgroup] = s;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simdgroup_index_in_threadgroup == 0u) {
    \\    const float v = (thread_index_in_simdgroup < 4u) ? tg_sum[thread_index_in_simdgroup] : 0.0f;
    \\    const float res = simd_sum(v);
    \\    if (thread_index_in_simdgroup == 0u) out[(size_t)r * uint(EXPERTS) + e] = res;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

const RouterMrKey = struct { h: c_int, e: c_int, s: c_int };

const RouterMrCfgCache = struct {
    const cap = 32;
    keys: [cap]?RouterMrKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const RouterMrCfgCache, key: RouterMrKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.h == key.h and v.e == key.e and v.s == key.s) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *RouterMrCfgCache, key: RouterMrKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

var router_mr_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_mr_cfgs: RouterMrCfgCache = .{};

fn ergoRouterBf16Mr(g: *Graph, x: Array, w_t: Array, s_rows: c_int, hidden: c_int, experts: c_int) !Array {
    const key: RouterMrKey = .{ .h = hidden, .e = experts, .s = s_rows };
    const cfg = router_mr_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ 1, s_rows, experts };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, experts * 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "EXPERTS", experts));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS", s_rows));
        router_mr_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "w_t" };
    const outs = [_][*:0]const u8{"out"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(
        &router_mr_kernel,
        "ergo_router_bf16_mr",
        &ins,
        &outs,
        ERGO_ROUTER_BF16_MR_SOURCE,
        "",
    );
    const ov = try sushi_exl3.kernels.applyOuts(g.s, kernel, &.{ x, w_t }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return g.adopt(out);
}

const ERGO_EP_MAP_SLOTS_SOURCE: [:0]const u8 =
    \\uint i = uint(thread_position_in_grid.x);
    \\const uint e = uint(slots[i]);
    \\const uint s = uint(params[0]);
    \\const uint n = uint(params[1]);
    \\out[i] = (e >= s && e < s + n) ? (e - s) : uint(params[2]);
;

const EpMapKey = struct { n: c_int };
const EpMapCfgCache = struct {
    const cap = 32;
    keys: [cap]?EpMapKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const EpMapCfgCache, key: EpMapKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.n == key.n) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *EpMapCfgCache, key: EpMapKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

var ep_map_kernel: ?mlx.mlx_fast_metal_kernel = null;
var ep_map_cfgs: EpMapCfgCache = .{};

fn ergoEpMapSlots(g: *Graph, flat_u32: Array, total: c_int, ep_start: c_int, ep_count: c_int, sentinel: u32) !Array {
    const key: EpMapKey = .{ .n = total };
    const cfg = ep_map_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{total};
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 1, .uint32));
        const tg: c_int = @min(total, 256);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, total, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg, 1, 1));
        ep_map_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "slots", "params" };
    const outs = [_][*:0]const u8{"out"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(&ep_map_kernel, "ergo_ep_map_slots", &ins, &outs, ERGO_EP_MAP_SLOTS_SOURCE, "");
    const params_data = [_]u32{ @intCast(ep_start), @intCast(ep_count), sentinel };
    const params_arr = try g.fromSlice(u32, &params_data, &.{3});
    const ov = try sushi_exl3.kernels.applyOuts(g.s, kernel, &.{ flat_u32, params_arr }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return g.adopt(out);
}

const ERGO_PREPARE_2D_EP_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(E_LIM)) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(DIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(DIM) + base;
    \\float4 v = float4(
    \\  float(x[xb + lane]) * float(suh[sb + lane]),
    \\  float(x[xb + lane + 32u]) * float(suh[sb + lane + 32u]),
    \\  float(x[xb + lane + 64u]) * float(suh[sb + lane + 64u]),
    \\  float(x[xb + lane + 96u]) * float(suh[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\const float sc = 0.08838834764831845f;
    \\y[xb + lane] = half((s0 + s2) * sc);
    \\y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\y[xb + lane + 96u] = half((s1 - s3) * sc);
;

var prepare_2d_ep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var prepare_2d_ep_cfgs: BridgeCfgCache = .{};

fn ergoPrepare2dEp(s: mlx.mlx_stream, x_2d: Array, suh: Array, slots: Array, dim: c_int, nslots: c_int, ep_lim: c_int) !Array {
    if (dim <= 0 or @rem(dim, 128) != 0 or nslots <= 0) return error.InvalidExl3Shape;
    const key: BridgeKey = .{ .dim = dim, .nslots = nslots, .ep_lim = ep_lim };
    const cfg = prepare_2d_ep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * @divExact(dim, 128), nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_LIM", ep_lim));
        prepare_2d_ep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "suh", "slots" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(&prepare_2d_ep_kernel, "ergo_exl3_prepare_2d_ep", &ins, &outs, ERGO_PREPARE_2D_EP_SOURCE, "");
    const ov = try sushi_exl3.kernels.applyOuts(s, kernel, &.{ x_2d, suh, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

const ERGO_FINISH_EP_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(E_LIM)) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(DIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(DIM) + base;
    \\float4 v = float4(
    \\  float(inner[xb + lane]),
    \\  float(inner[xb + lane + 32u]),
    \\  float(inner[xb + lane + 64u]),
    \\  float(inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\const float sc = 0.08838834764831845f;
    \\y[xb + lane] = bfloat((s0 + s2) * sc * float(svh[sb + lane]));
    \\y[xb + lane + 32u] = bfloat((s1 + s3) * sc * float(svh[sb + lane + 32u]));
    \\y[xb + lane + 64u] = bfloat((s0 - s2) * sc * float(svh[sb + lane + 64u]));
    \\y[xb + lane + 96u] = bfloat((s1 - s3) * sc * float(svh[sb + lane + 96u]));
;

var finish_ep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var finish_ep_cfgs: BridgeCfgCache = .{};

fn ergoFinishEp(s: mlx.mlx_stream, inner: Array, svh: Array, slots: Array, dim: c_int, nslots: c_int, ep_lim: c_int) !Array {
    if (dim <= 0 or @rem(dim, 128) != 0 or nslots <= 0) return error.InvalidExl3Shape;
    const key: BridgeKey = .{ .dim = dim, .nslots = nslots, .ep_lim = ep_lim };
    const cfg = finish_ep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * @divExact(dim, 128), nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_LIM", ep_lim));
        finish_ep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "inner", "svh", "slots" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(&finish_ep_kernel, "ergo_exl3_finish_ep_bf16", &ins, &outs, ERGO_FINISH_EP_SOURCE, "");
    const ov = try sushi_exl3.kernels.applyOuts(s, kernel, &.{ inner, svh, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return out;
}

/// Fused EP local routed reduction: for each row, applies FP32 per-expert RMSNorm + weighted sum
/// ONLY over local experts (`eid < E_LOCAL`), outputting `[S, H]` BF16 ready for `[2*S, H]` all_sum.
const ERGO_EP_ROUTED_SUM_SOURCE: [:0]const u8 =
    \\uint row = uint(threadgroup_position_in_grid.x);
    \\uint tid = uint(thread_index_in_threadgroup);
    \\constexpr uint H = uint(HIDDEN);
    \\constexpr uint H4 = H / 4u;
    \\constexpr uint K = uint(TOP_K);
    \\constexpr uint EL = uint(E_LOCAL);
    \\constexpr uint TGS = 256u;
    \\threadgroup float tg_sum[8];
    \\threadgroup float inv_r[K];
    \\threadgroup uint eids[K];
    \\threadgroup uint src_idx[K];
    \\threadgroup float wts[K];
    \\if (tid < K) {
    \\  const uint slot = row * K + tid;
    \\  const uint src = (USE_INV != 0) ? uint(inv_map[slot]) : slot;
    \\  src_idx[tid] = src;
    \\  eids[tid] = uint(sel[src]);
    \\  wts[tid] = float(scores[slot]);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float eps = eps_in[0];
    \\const device bfloat4* dr4 = (const device bfloat4*)down_raw;
    \\const device float4* en4  = (const device float4*)exp_norm;
    \\device bfloat4* out4      = (device bfloat4*)out;
    \\for (uint k = 0; k < K; k++) {
    \\  if (eids[k] >= EL) continue;
    \\  const size_t base4 = (size_t)src_idx[k] * H4;
    \\  float sq = 0.0f;
    \\  for (uint i = tid; i < H4; i += TGS) {
    \\    const float4 v = float4(dr4[base4 + i]);
    \\    sq += dot(v, v);
    \\  }
    \\  const float s = simd_sum(sq);
    \\  if (thread_index_in_simdgroup == 0) tg_sum[simdgroup_index_in_threadgroup] = s;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simdgroup_index_in_threadgroup == 0) {
    \\    const float x = (thread_index_in_simdgroup < 8) ? tg_sum[thread_index_in_simdgroup] : 0.0f;
    \\    const float r = simd_sum(x);
    \\    if (thread_index_in_simdgroup == 0) inv_r[k] = rsqrt(r * (1.0f / float(H)) + eps);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\const size_t out_base4 = (size_t)row * H4;
    \\for (uint i = tid; i < H4; i += TGS) {
    \\  float4 acc = float4(0.0f);
    \\  for (uint k = 0; k < K; k++) {
    \\    if (eids[k] >= EL) continue;
    \\    const float4 v = float4(dr4[(size_t)src_idx[k] * H4 + i]) * inv_r[k] * en4[(size_t)eids[k] * H4 + i];
    \\    acc += float4(bfloat4(v)) * wts[k];
    \\  }
    \\  out4[out_base4 + i] = bfloat4(acc);
    \\}
;

const EpSumKey = struct { h: c_int, k: c_int, s: c_int, el: c_int, use_inv: bool };
const EpSumCfgCache = struct {
    const cap = 32;
    keys: [cap]?EpSumKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const EpSumCfgCache, key: EpSumKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.h == key.h and v.k == key.k and v.s == key.s and v.el == key.el and v.use_inv == key.use_inv) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *EpSumCfgCache, key: EpSumKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

var ep_sum_kernel: ?mlx.mlx_fast_metal_kernel = null;
var ep_sum_cfgs: EpSumCfgCache = .{};

fn ergoEpRoutedSumFused(
    g: *Graph,
    down_raw: Array,
    exp_norm: Array,
    sel: Array,
    scores: Array,
    inv_map: Array,
    s_rows: c_int,
    hidden: c_int,
    top_k: c_int,
    ep_local: c_int,
    use_inv: bool,
    eps: f32,
) !Array {
    const key: EpSumKey = .{ .h = hidden, .k = top_k, .s = s_rows, .el = ep_local, .use_inv = use_inv };
    const cfg = ep_sum_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_sh = [_]c_int{ s_rows, hidden };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_sh, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, s_rows * 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HIDDEN", hidden));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOP_K", top_k));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "E_LOCAL", ep_local));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "USE_INV", if (use_inv) 1 else 0));
        ep_sum_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "down_raw", "exp_norm", "sel", "scores", "inv_map", "eps_in" };
    const outs = [_][*:0]const u8{"out"};
    const kernel = try sushi_exl3.kernels.getNamedKernel(&ep_sum_kernel, "ergo_ep_routed_sum", &ins, &outs, ERGO_EP_ROUTED_SUM_SOURCE, "");
    const eps_slice = [_]f32{eps};
    const eps_arr = try g.fromSlice(f32, &eps_slice, &.{1});
    const ov = try sushi_exl3.kernels.applyOuts(g.s, kernel, &.{ down_raw, exp_norm, sel, scores, inv_map, eps_arr }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    return g.adopt(out);
}
