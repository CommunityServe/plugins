//! Amazon Ergo attention: fused `wqkv` split `[Q | K | V]`, per-head FP32 `q_norm`/`k_norm` (`eps=1e-12`) cast back
//! to branch dtype, 3:1 hybrid SWA with interleaved GPT-J FP64-angle/FP32-table RoPE vs global NoPE (with optional
//! `global_attention_scale`), and dense `wo`.

const std = @import("std");
const kit = @import("mlx_serve");
const sushi_exl3 = @import("sushi_exl3");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const sdpa = kit.blocks.attention.sdpa;
const kvq = kit.blocks.attention.kv_quant_attn;
const sup = @import("support.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = sup.Ctx;
const Memo = sup.Memo;
const Linear = sup.Linear;
const kv = sup.kv;
const sliding = sup.sliding;

const perm = [_]c_int{ 0, 2, 1, 3 };

pub const Attention = struct {
    pub const Weights = struct {
        wqkv: Linear,
        wo: Linear,
        /// Per-head FP32 RMSNorm weights `[head_dim]`.
        q_norm: Array,
        k_norm: Array,
        heads: c_int,
        kv_heads: c_int,
        head_dim: c_int,
        scale: f32,
        rope_base: f64,
        /// Precomputed FP64 inverse frequencies `[head_dim / 2]` (`1 / rope_base^(2k / head_dim)`).
        inv_freq: []const f64 = &.{},
        /// Global NoPE layer when true; sliding window + interleaved RoPE when false.
        global: bool,
        /// `sqrt(global_attention_scale)` on global layers when configured, else 1.0.
        global_qk_scale: f32 = 1.0,
        /// Sliding window size on local layers; 0 on global layers.
        window: u32 = 0,
        /// Ring rows kept by the KV cache on sliding layers; 0 on global layers.
        ring: u32 = 0,
        /// Tensor-parallel collective table when sharded across ranks (`world_size > 1`); null otherwise.
        dist: ?abi.DistOps = null,
    };

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (c.mode == .batched_rows) return error.BatchedRowsUnsupported;
        const g = c.g;
        const s = c.rows;
        const offset: c_int = @intCast(c.offset());
        const dt = ops.dtype(x);

        const qkv_raw = try w.wqkv.forward(g, x);
        sup.Prof.mark(.wqkv, qkv_raw);
        var q: Array = undefined;
        var k: Array = undefined;
        var v: Array = undefined;
        if (sup.fusedGlueEnabled() and w.head_dim == 128 and dt == .bfloat16 and mlx.streamIsGpu(g.s)) {
            const use_rope = !w.global;
            const use_gscale = w.global and w.global_qk_scale != 1.0;
            const angles = if (use_rope)
                try ropeAngles(c, w.head_dim, w.rope_base, w.inv_freq, c.offset(), s)
            else
                [2]Array{ w.q_norm, w.q_norm };
            const qkv_out = try ergoQkvPrepFused(
                g,
                qkv_raw,
                w.q_norm,
                w.k_norm,
                angles[0],
                angles[1],
                c.shared.eps,
                w.global_qk_scale,
                w.heads,
                w.kv_heads,
                s,
                use_rope,
                use_gscale,
            );
            q = qkv_out[0];
            k = qkv_out[1];
            v = qkv_out[2];
        } else {
            const total_heads = w.heads + 2 * w.kv_heads;
            const qkv = try g.reshape(qkv_raw, &.{ 1, s, total_heads, w.head_dim });
            const q_raw = try g.sliceAxis(qkv, 2, 0, w.heads);
            const k_raw = try g.sliceAxis(qkv, 2, w.heads, w.heads + w.kv_heads);
            const v_raw = try g.sliceAxis(qkv, 2, w.heads + w.kv_heads, total_heads);

            // ErgoRMSNorm: compute in FP32 with FP32 norm weights, cast back to branch dtype.
            const q_normed = try g.astype(try g.rmsNorm(try g.astype(q_raw, .float32), w.q_norm, c.shared.eps), dt);
            const k_normed = try g.astype(try g.rmsNorm(try g.astype(k_raw, .float32), w.k_norm, c.shared.eps), dt);

            q = try g.transpose(q_normed, &perm);
            k = try g.transpose(k_normed, &perm);
            v = try g.transpose(v_raw, &perm);

            if (!w.global) {
                const angles = try ropeAngles(c, w.head_dim, w.rope_base, w.inv_freq, c.offset(), s);
                q = try applyInterleavedRopeF32(g, q, angles[0], angles[1], dt);
                k = try applyInterleavedRopeF32(g, k, angles[0], angles[1], dt);
            } else if (w.global_qk_scale != 1.0) {
                q = try g.mulScalar(q, w.global_qk_scale);
                k = try g.mulScalar(k, w.global_qk_scale);
            }
        }
        sup.Prof.markPair(.qkv_prep, q, k);

        const total_kv = offset + s;
        const sv = sliding.view(w.window, w.head_dim, total_kv, s);
        var view = try kv.appendSliding(c, c.cache(), k, v, if (w.window > 0) sv.span else 0, w.window, w.ring);
        defer kv.release(c, &view);
        const dv = kv.dense(view);
        const kv_len: c_int = ops.shape(dv.k)[2];

        var mode: [:0]const u8 = if (c.wide()) "causal" else "";
        var mask: Array = .{};
        if (w.window > 0) {
            const sw: c_int = @intCast(w.window);
            if (c.wide()) {
                if (total_kv > sw) {
                    mode = "array";
                    mask = try sliding.bandOnce(c, s, kv_len, sw);
                }
            } else if (kv_len > sw) {
                mode = "array";
                mask = try sliding.decodeOnce(c, kv_len, sw);
            }
        }

        const extra = c.wide() and c.mask_add.ctx != null;
        if (extra) {
            mode = "array";
            mask = if (w.window > 0)
                try g.add(try sliding.bandOnce(c, s, kv_len, @intCast(w.window)), c.mask_add)
            else
                c.mask_add;
        }

        var out: ?Array = null;
        if (!extra and view.packed_reads and kvq.kvAttnFusedEligible(&dv, s)) {
            out = try sup.ownOpt(g, try kvq.qkvAttnDecodeKernel(g.s, q, &dv, w.scale, mode, mask));
            if (out != null) kvq.logKvAttnFusedEngaged(&dv, q, s);
        } else if (!extra and view.packed_reads and kvq.kvAttnVerifyEligible(&dv, s)) {
            out = try sup.ownOpt(g, try kvq.qkvAttnVerifyKernel(g.s, q, &dv, w.scale, mode));
        }
        if (out == null) {
            if (std.mem.eql(u8, mode, "causal")) {
                out = try sup.ownOpt(g, try sdpa.splitCausalSdpa(g.s, q, dv.k, dv.v, w.scale));
                if (out == null) out = try sup.sdpaRaw(g, q, dv.k, dv.v, w.scale, "causal", .{}, sdpa.sdpaForceFused(q, dv.k));
            } else if (std.mem.eql(u8, mode, "array")) {
                out = try sup.sdpaRaw(g, q, dv.k, dv.v, w.scale, "array", mask, false);
            } else {
                out = try sup.sdpaRaw(g, q, dv.k, dv.v, w.scale, "", .{}, false);
            }
        }
        sup.Prof.mark(.kv_sdpa, out.?);
        const proj = try w.wo.forward(g, try g.mergeHeads(out.?));
        sup.Prof.mark(.wo, proj);
        if (w.dist) |d| {
            const summed = try sup.allSum(g, d, proj);
            sup.Prof.mark(.attn_allsum, summed);
            return summed;
        }
        return proj;
    }
};

/// Precomputes correctly-rounded f32 `inv_freq[k] = f32(1.0 / f32(pow(rope_base, 2*k / head_dim)))` widened to f64
/// (`k in 0..head_dim/2`), matching `modeling_ergo.py`'s float32 `inv_freq` widened to float64 before `position_ids * inv_freq`.
pub fn fillInvFreq(out: []f64, head_dim: u32, rope_base: f64) void {
    const d_f: f64 = @floatFromInt(head_dim);
    for (out, 0..) |*slot, k| {
        const exp: f64 = @as(f64, @floatFromInt(2 * k)) / d_f;
        const p32: f32 = @floatCast(std.math.pow(f64, rope_base, exp));
        const inv32: f32 = 1.0 / p32;
        slot.* = @as(f64, inv32);
    }
}

/// Builds `[1, 1, rows, head_dim/2]` FP32 `cos`/`sin` tables from FP64 angles (`f64 -> f32`, matching
/// `modeling_ergo.py:118` where `x` is the FP32 `embed_tokens` residual), memoized once per forward across sliding layers.
pub fn ropeAngles(c: *Ctx, head_dim: c_int, rope_base: f64, inv_freq_opt: []const f64, offset: u32, rows: c_int) ![2]Array {
    const theta_bits: i64 = @bitCast(rope_base);
    const cos_key: Memo.Key = .{ .what = .angles, .n = .{ 0, offset, rows, head_dim, 0, theta_bits, 0 } };
    const sin_key: Memo.Key = .{ .what = .angles, .n = .{ 1, offset, rows, head_dim, 0, theta_bits, 0 } };
    if (c.recall(cos_key)) |cos_arr| if (c.recall(sin_key)) |sin_arr| return .{ cos_arr, sin_arr };

    const half: usize = @intCast(@divExact(head_dim, 2));
    var inv_stack: [256]f64 = undefined;
    const inv: []const f64 = if (inv_freq_opt.len == half) inv_freq_opt else blk: {
        fillInvFreq(inv_stack[0..half], @intCast(head_dim), rope_base);
        break :blk inv_stack[0..half];
    };

    const s_len: usize = @intCast(rows);
    const n_elems = s_len * half;
    var cos_stack: [512]f32 = undefined;
    var sin_stack: [512]f32 = undefined;
    const use_heap = n_elems > cos_stack.len;
    const cos_buf: []f32 = if (use_heap) try c.g.a.alloc(f32, n_elems) else cos_stack[0..n_elems];
    defer if (use_heap) c.g.a.free(cos_buf);
    const sin_buf: []f32 = if (use_heap) try c.g.a.alloc(f32, n_elems) else sin_stack[0..n_elems];
    defer if (use_heap) c.g.a.free(sin_buf);

    for (0..s_len) |row| {
        const pos: f64 = @floatFromInt(@as(u64, offset) + row);
        const base_idx = row * half;
        for (0..half) |k| {
            const theta = pos * inv[k];
            cos_buf[base_idx + k] = @floatCast(@cos(theta));
            sin_buf[base_idx + k] = @floatCast(@sin(theta));
        }
    }

    const sh = [_]c_int{ 1, 1, rows, @intCast(half) };
    const cos_arr = try c.remember(cos_key, try c.g.fromSlice(f32, cos_buf, &sh));
    const sin_arr = try c.remember(sin_key, try c.g.fromSlice(f32, sin_buf, &sh));
    return .{ cos_arr, sin_arr };
}

/// Applies interleaved GPT-J RoPE (`(x_even * cos - x_odd * sin, x_odd * cos + x_even * sin)`) in FP32 and casts back to `out_dt`.
pub fn applyInterleavedRopeF32(parent: *Graph, x: Array, cos_arr: Array, sin_arr: Array, out_dt: ops.Dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const sh = ops.shape(x);
    const half: c_int = @divExact(sh[3], 2);
    const x32 = try t.astype(x, .float32);
    const pairs = try t.reshape(x32, &.{ sh[0], sh[1], sh[2], half, 2 });
    const x_even = try t.reshape(try t.sliceAxis(pairs, 4, 0, 1), &.{ sh[0], sh[1], sh[2], half });
    const x_odd = try t.reshape(try t.sliceAxis(pairs, 4, 1, 2), &.{ sh[0], sh[1], sh[2], half });
    const r_even = try t.sub(try t.mul(x_even, cos_arr), try t.mul(x_odd, sin_arr));
    const r_odd = try t.add(try t.mul(x_odd, cos_arr), try t.mul(x_even, sin_arr));
    const stacked = try t.concat(&.{ try t.expandDims(r_even, 4), try t.expandDims(r_odd, 4) }, 4);
    const out32 = try t.reshape(stacked, &.{ sh[0], sh[1], sh[2], sh[3] });
    return parent.keep(try t.astype(out32, out_dt));
}

/// Fused QKV split + FP32 per-head RMSNorm + [1, H, S, 128] transpose + interleaved GPT-J RoPE / global scale.
const ERGO_QKV_PREP_SOURCE: [:0]const u8 =
    \\uint head = uint(threadgroup_position_in_grid.x);
    \\uint row  = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\constexpr uint HQ = uint(H_Q);
    \\constexpr uint HKV = uint(H_KV);
    \\constexpr uint TH = HQ + 2u * HKV;
    \\constexpr uint D = 128u;
    \\const size_t in_base = ((size_t)row * TH + head) * D;
    \\if (head < HQ + HKV) {
    \\  const bool is_q = head < HQ;
    \\  const device float* nw = is_q ? q_norm : k_norm;
    \\  float4 v = float4(
    \\    float(qkv[in_base + lane * 4u + 0u]),
    \\    float(qkv[in_base + lane * 4u + 1u]),
    \\    float(qkv[in_base + lane * 4u + 2u]),
    \\    float(qkv[in_base + lane * 4u + 3u]));
    \\  const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\  const float inv = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + params[0]);
    \\  v = float4(
    \\    v.x * inv * nw[lane * 4u + 0u],
    \\    v.y * inv * nw[lane * 4u + 1u],
    \\    v.z * inv * nw[lane * 4u + 2u],
    \\    v.w * inv * nw[lane * 4u + 3u]);
    \\  if constexpr (USE_ROPE != 0) {
    \\    v = float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
    \\    const size_t ab = (size_t)row * 64u + lane * 2u;
    \\    const float c0 = cos_t[ab + 0u], s0 = sin_t[ab + 0u];
    \\    const float c1 = cos_t[ab + 1u], s1 = sin_t[ab + 1u];
    \\    v = float4(
    \\      v.x * c0 - v.y * s0,
    \\      v.y * c0 + v.x * s0,
    \\      v.z * c1 - v.w * s1,
    \\      v.w * c1 + v.z * s1);
    \\  } else if constexpr (USE_GSCALE != 0) {
    \\    v = float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w))) * params[1];
    \\  }
    \\  if (is_q) {
    \\    const size_t ob = ((size_t)head * uint(S_ROWS) + row) * D;
    \\    q_out[ob + lane * 4u + 0u] = bfloat(v.x);
    \\    q_out[ob + lane * 4u + 1u] = bfloat(v.y);
    \\    q_out[ob + lane * 4u + 2u] = bfloat(v.z);
    \\    q_out[ob + lane * 4u + 3u] = bfloat(v.w);
    \\  } else {
    \\    const uint kh = head - HQ;
    \\    const size_t ob = ((size_t)kh * uint(S_ROWS) + row) * D;
    \\    k_out[ob + lane * 4u + 0u] = bfloat(v.x);
    \\    k_out[ob + lane * 4u + 1u] = bfloat(v.y);
    \\    k_out[ob + lane * 4u + 2u] = bfloat(v.z);
    \\    k_out[ob + lane * 4u + 3u] = bfloat(v.w);
    \\  }
    \\} else {
    \\  const uint vh = head - (HQ + HKV);
    \\  const size_t ob = ((size_t)vh * uint(S_ROWS) + row) * D;
    \\  v_out[ob + lane * 4u + 0u] = qkv[in_base + lane * 4u + 0u];
    \\  v_out[ob + lane * 4u + 1u] = qkv[in_base + lane * 4u + 1u];
    \\  v_out[ob + lane * 4u + 2u] = qkv[in_base + lane * 4u + 2u];
    \\  v_out[ob + lane * 4u + 3u] = qkv[in_base + lane * 4u + 3u];
    \\}
;

const QkvPrepKey = struct { hq: c_int, hkv: c_int, s: c_int, rope: bool, gscale: bool };

const QkvPrepCfgCache = struct {
    const cap = 32;
    keys: [cap]?QkvPrepKey = @splat(null),
    cfgs: [cap]mlx.mlx_fast_metal_kernel_config = undefined,
    next: usize = 0,

    fn get(self: *const QkvPrepCfgCache, key: QkvPrepKey) ?mlx.mlx_fast_metal_kernel_config {
        for (self.keys, 0..) |k, i| {
            if (k) |v| if (v.hq == key.hq and v.hkv == key.hkv and v.s == key.s and v.rope == key.rope and v.gscale == key.gscale) return self.cfgs[i];
        }
        return null;
    }

    fn put(self: *QkvPrepCfgCache, key: QkvPrepKey, cfg: mlx.mlx_fast_metal_kernel_config) void {
        if (self.keys[self.next] != null) _ = mlx.mlx_fast_metal_kernel_config_free(self.cfgs[self.next]);
        self.keys[self.next] = key;
        self.cfgs[self.next] = cfg;
        self.next = (self.next + 1) % cap;
    }
};

var qkv_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var qkv_prep_cfgs: QkvPrepCfgCache = .{};

fn ergoQkvPrepFused(
    g: *Graph,
    qkv_raw: Array,
    q_norm: Array,
    k_norm: Array,
    cos_t: Array,
    sin_t: Array,
    eps: f32,
    gscale: f32,
    hq: c_int,
    hkv: c_int,
    s_rows: c_int,
    use_rope: bool,
    use_gscale: bool,
) ![3]Array {
    const key: QkvPrepKey = .{ .hq = hq, .hkv = hkv, .s = s_rows, .rope = use_rope, .gscale = use_gscale };
    const cfg = qkv_prep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ 1, hq, s_rows, 128 };
        const kv_sh = [_]c_int{ 1, hkv, s_rows, 128 };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &kv_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &kv_sh, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, (hq + 2 * hkv) * 32, s_rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_Q", hq));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "H_KV", hkv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "S_ROWS", s_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "USE_ROPE", if (use_rope) 1 else 0));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "USE_GSCALE", if (use_gscale) 1 else 0));
        qkv_prep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "qkv", "q_norm", "k_norm", "cos_t", "sin_t", "params" };
    const outs = [_][*:0]const u8{ "q_out", "k_out", "v_out" };
    const kernel = try sushi_exl3.kernels.getNamedKernel(
        &qkv_prep_kernel,
        "ergo_qkv_prep",
        &ins,
        &outs,
        ERGO_QKV_PREP_SOURCE,
        "",
    );
    const params_slice = [_]f32{ eps, gscale };
    const params_arr = try g.fromSlice(f32, &params_slice, &.{2});
    const ov = try sushi_exl3.kernels.applyOuts(g.s, kernel, &.{ qkv_raw, q_norm, k_norm, cos_t, sin_t, params_arr }, cfg, 3);
    defer _ = mlx.mlx_vector_array_free(ov);
    var res: [3]Array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    var adopted: usize = 0;
    errdefer for (res[adopted..]) |a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a);
    };
    for (&res, 0..) |*slot, idx| {
        try mlx.check(mlx.mlx_vector_array_get(slot, ov, idx));
        slot.* = try g.adopt(slot.*);
        adopted += 1;
    }
    return res;
}
