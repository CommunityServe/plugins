//! Fused Metal kernels of the deepseek_v41 decode and prefill path, each replacing a chain of MLX ops of
//! `dsv41_model.zig` (the composed path, which stays the reference of every test below).
//! Ported from mlx-serve's `deepseek_v41.zig` (MIT) and adapted to the original checkpoint layout: routed
//! experts are `mxfp4` banks with separate gate and up, the shared expert and the trunk are `mxfp8`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const nax_gate = @import("../nax_gate.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

// ── launching ────────────────────────────────────────────────────────────

const Tmpl = struct { name: [*:0]const u8, v: c_int };
const TDtype = struct { name: [*:0]const u8, dt: mlx.mlx_dtype };
const OutSpec = struct { shape: []const c_int, dt: mlx.mlx_dtype };

/// A kernel's source and signature; the pipeline is built on first use.
pub const Def = struct {
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [:0]const u8,
    header: [:0]const u8 = "",
    built: ?mlx.mlx_fast_metal_kernel = null,
};

const Grid = [3]usize;

pub fn launch(sc: *Scope, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    const k = try qat_mod.kernelNew(&def.built, def.name, def.ins, def.outs, def.source, def.header);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o.shape.ptr, o.shape.len, o.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(grid[0]), ci(grid[1]), ci(grid[2])));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg[0]), ci(tg[1]), ci(tg[2])));
    for (ints) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, t.name, t.v));
    for (dts) |t| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, t.name, t.dt));
    try qat_mod.applyKernel(sc, k, inputs, cfg, result);
}

pub fn f32Const(sc: *Scope, vals: []const f32) !A {
    return sc.floats(vals, &.{ci(vals.len)});
}

// ── routed and shared experts ────────────────────────────────────────────

/// Dot products of `R` rows of each of `NB` banks (`w0`/`s0`, then `w1`/`s1`) against `x` (K wide) on one
/// simdgroup, a lane taking packed words `lane, lane + 32, ...`. `FP4`: mxfp4 (e2m1 nibbles, eight a word, low
/// first); else mxfp8 (e4m3 bytes, four a word). One e8m0 scale per 32 columns; `rows` index every bank alike.
const EXPERT_HEADER =
    \\inline float dsv41_e2m1(uint n) {
    \\  const uint m = n & 7u, e = m >> 1, f = m & 1u;
    \\  const float v = e == 0u ? 0.5f * float(f) : (1.0f + 0.5f * float(f)) * float(1u << (e - 1u));
    \\  return (n & 8u) ? -v : v;
    \\}
    \\inline float dsv41_e4m3(uint b) {
    \\  const ushort v = ushort(b & 127u);
    \\  const ushort u = ushort((v << 7) | (((v + 1) >> 7) << 14) | ((b >> 7) << 15));
    \\  return float(as_type<half>(u)) * 256.0f;
    \\}
    \\inline float dsv41_e8m0(uint e) {
    \\  return as_type<float>(e == 0u ? 0x400000u : (e << 23));
    \\}
    \\template <int K, int R, int NB, bool FP4, typename X>
    \\inline void dsv41_dots(const device uint32_t* w0, const device uint8_t* s0, const device uint32_t* w1, const device uint8_t* s1,
    \\                       thread const size_t* rows, const device X* x, uint lane, thread float* acc) {
    \\  constexpr int VPW = FP4 ? 8 : 4;
    \\  constexpr int KP = K / VPW, KG = K / 32, KW = K / VPW;
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = 0.0f;
    \\  for (int pk = int(lane); pk < KP; pk += 32) {
    \\    const int kb = pk * VPW, gi = kb / 32;
    \\    float xp[VPW];
    \\    for (int i = 0; i < VPW; ++i) xp[i] = float(x[kb + i]);
    \\    for (int b = 0; b < NB; ++b) {
    \\      const device uint32_t* w = b == 0 ? w0 : w1;
    \\      const device uint8_t* sc = b == 0 ? s0 : s1;
    \\      for (int r = 0; r < R; ++r) {
    \\        const uint32_t q = w[rows[r] * KW + pk];
    \\        float d = 0.0f;
    \\        for (int i = 0; i < VPW; ++i) d += xp[i] * (FP4 ? dsv41_e2m1((q >> (4 * i)) & 15u) : dsv41_e4m3((q >> (8 * i)) & 255u));
    \\        acc[b * R + r] += dsv41_e8m0(uint(sc[rows[r] * KG + gi])) * d;
    \\      }
    \\    }
    \\  }
    \\  for (int i = 0; i < NB * R; ++i) acc[i] = metal::simd_sum(acc[i]);
    \\}
;

/// One token's routed gate and up (slots 0..TOPK-1, experts `inds`) and, as slot TOPK, the shared expert's; RPS
/// output rows a simdgroup. Each dot rounds to T where `gather_qmm` writes it, then the clamped SwiGLU times the
/// slot's routing weight (1 for the shared) in f32, rounded once to T.
const MOE_GU_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = thread_position_in_grid.y * RPS, e = thread_position_in_grid.z;
    \\float a[2 * RPS];
    \\size_t rows[RPS];
    \\if (e < TOPK) {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
    \\  dsv41_dots<K, RPS, 2, true>(gw, gs, uw, us, rows, x, lane, a);
    \\} else {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
    \\  dsv41_dots<K, RPS, 2, false>(sgw, sgs, suw, sus, rows, x, lane, a);
    \\}
    \\const float wt = e < TOPK ? wts[e] : 1.0f;
    \\if (lane == 0) for (int r = 0; r < RPS; ++r) {
    \\  float g = float(T(a[r])), u = float(T(a[RPS + r]));
    \\  if (lim[0] > 0.0f) { g = metal::min(g, lim[0]); u = metal::clamp(u, -lim[0], lim[0]); }
    \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
    \\  out[size_t(e) * N + n0 + r] = T((g * (g < 0.0f ? y : 1.0f - y)) * u * wt);
    \\}
;

/// One token's routed down projections summed in f32 in slot order, plus the shared expert's, rounded to T
/// where `moe` adds them, then the hyper-connection expand of the stream `res` into the new one; RPS rows a
/// simdgroup.
const MOE_DN_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const uint n0 = thread_position_in_grid.y * RPS;
    \\float tot[RPS], a[RPS];
    \\size_t rows[RPS];
    \\for (int r = 0; r < RPS; ++r) tot[r] = 0.0f;
    \\for (int e = 0; e < TOPK; ++e) {
    \\  for (int r = 0; r < RPS; ++r) rows[r] = size_t(inds[e]) * N + n0 + r;
    \\  dsv41_dots<K, RPS, 1, true>(dw, ds, dw, ds, rows, x + size_t(e) * K, lane, a);
    \\  for (int r = 0; r < RPS; ++r) tot[r] += float(T(a[r]));
    \\}
    \\for (int r = 0; r < RPS; ++r) rows[r] = n0 + r;
    \\dsv41_dots<K, RPS, 1, false>(sdw, sds, sdw, sds, rows, x + size_t(TOPK) * K, lane, a);
    \\if (lane == 0) for (int r = 0; r < RPS; ++r) {
    \\  const uint d = n0 + r;
    \\  const float y = float(T(tot[r] + float(T(a[r]))));
    \\  for (int i = 0; i < HC; ++i) {
    \\    float acc = 0.0f;
    \\    for (int j = 0; j < HC; ++j) acc = metal::fma(comb[j * HC + i], float(res[j * N + d]), acc);
    \\    out[i * N + d] = T(metal::fma(post[i], y, acc));
    \\  }
    \\}
;

/// A prefill MoE call's SwiGLU, one element a thread: row `r` of the sorted gate and up gathers `g` and `u`
/// (`[n, N]`) times its routing weight, the f32 math of `clampedSwiglu` in its order, rounded once to T.
const MOE_ACT_SOURCE =
    \\const uint i = thread_position_in_grid.x;
    \\const uint row = i / N;
    \\if (row >= uint(g_shape[0])) return;
    \\float gv = float(g[i]), uv = float(u[i]);
    \\if (lim[0] > 0.0f) { gv = metal::min(gv, lim[0]); uv = metal::clamp(uv, -lim[0], lim[0]); }
    \\const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
    \\out[i] = T(gv * (gv < 0.0f ? s : 1.0f - s) * uv * wts[row]);
;

/// A prefill MoE call's combine, one element a thread: the row's K sorted down rows (`inv` names them) summed in
/// f32 plus the shared expert, rounded once to T.
const MOE_COMBINE_SOURCE =
    \\const uint i = thread_position_in_grid.x;
    \\const uint row = i / D, c = i % D;
    \\if (row >= uint(sh_shape[0])) return;
    \\float acc = 0.0f;
    \\for (int j = 0; j < K; ++j) acc += float(dn[size_t(inv[row * K + j]) * D + c]);
    \\out[i] = T(acc + float(sh[i]));
;

var moe_gu_def = Def{ .name = "dsv41_moe_gu", .ins = &.{ "x", "gw", "gs", "uw", "us", "sgw", "sgs", "suw", "sus", "inds", "wts", "lim" }, .outs = &.{"out"}, .source = MOE_GU_SOURCE, .header = EXPERT_HEADER };
var moe_dn_def = Def{ .name = "dsv41_moe_dn", .ins = &.{ "x", "dw", "ds", "sdw", "sds", "inds", "res", "post", "comb" }, .outs = &.{"out"}, .source = MOE_DN_SOURCE, .header = EXPERT_HEADER };
var moe_act_def = Def{ .name = "dsv41_moe_act", .ins = &.{ "g", "u", "wts", "lim" }, .outs = &.{"out"}, .source = MOE_ACT_SOURCE };
var moe_combine_def = Def{ .name = "dsv41_moe_combine", .ins = &.{ "dn", "inv", "sh" }, .outs = &.{"out"}, .source = MOE_COMBINE_SOURCE };

/// Output rows a simdgroup in the decode MoE kernels.
const moe_rps = 2;

/// An mxfp4 bank (`w` u32 `[E, N, K / 8]`, `s` u8 `[E, N, K / 32]`) or an mxfp8 linear (`w` u32 `[N, K / 4]`).
pub const Quant = struct { w: A, s: A };

pub const Experts = struct { gate: Quant, up: Quant, down: Quant };
pub const SharedLins = struct { gate: Quant, up: Quant, down: Quant };

/// Whether the decode MoE kernels serve this geometry.
pub fn moeDecodeFits(k_in: usize, inter: usize) bool {
    return k_in % 32 == 0 and inter % 32 == 0 and inter % moe_rps == 0 and k_in % moe_rps == 0;
}

/// The routed and shared SwiGLU activations of one token `x` `[1, K]`: `[topk + 1, inter]`, the last row the
/// shared expert's. `inds` `[topk]` int32 bank slots, `wts` `[topk]` f32.
pub fn moeGateUp(sc: *Scope, x: A, e: Experts, sh: SharedLins, inds: A, wts: A, limit: f32) !A {
    const K = dim(x, 1);
    const N = dim(e.gate.w, 1);
    const topk = dim(inds, 0);
    const dt = mlx.mlx_array_dtype(x);
    const lim = try f32Const(sc, &.{limit});
    var o: [1]A = undefined;
    try launch(sc, &moe_gu_def, &.{ x, e.gate.w, e.gate.s, e.up.w, e.up.s, sh.gate.w, sh.gate.s, sh.up.w, sh.up.s, inds, wts, lim }, &.{.{ .shape = &.{ ci(topk + 1), ci(N) }, .dt = dt }}, .{ 32, N / moe_rps, topk + 1 }, .{ 32, 1, 1 }, &.{
        .{ .name = "RPS", .v = moe_rps }, .{ .name = "K", .v = ci(K) }, .{ .name = "N", .v = ci(N) }, .{ .name = "TOPK", .v = ci(topk) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// The new stream `[hc, D]` of one token: the routed down projections of `act` (from `moeGateUp`) and the
/// shared one summed, expanded into the stream `res` (`hc * D` values) by `post` `[hc]` and `comb` `[hc, hc]` (f32).
pub fn moeDownExpand(sc: *Scope, act: A, e: Experts, sh: SharedLins, inds: A, res: A, post: A, comb: A) !A {
    const K = dim(act, 1);
    const N = dim(e.down.w, 1);
    const topk = dim(inds, 0);
    const hc = mlx.mlx_array_size(res) / N;
    const dt = mlx.mlx_array_dtype(res);
    var o: [1]A = undefined;
    try launch(sc, &moe_dn_def, &.{ act, e.down.w, e.down.s, sh.down.w, sh.down.s, inds, res, post, comb }, &.{.{ .shape = &.{ ci(hc), ci(N) }, .dt = dt }}, .{ 32, N / moe_rps, 1 }, .{ 32, 1, 1 }, &.{
        .{ .name = "RPS", .v = moe_rps }, .{ .name = "K", .v = ci(K) }, .{ .name = "N", .v = ci(N) }, .{ .name = "TOPK", .v = ci(topk) }, .{ .name = "HC", .v = ci(hc) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// One thread an output element, 256 a threadgroup.
fn flatLaunch(sc: *Scope, def: *Def, inputs: []const A, shape: []const c_int, dt: mlx.mlx_dtype, total: usize, ints: []const Tmpl) !A {
    var o: [1]A = undefined;
    try launch(sc, def, inputs, &.{.{ .shape = shape, .dt = dt }}, .{ (total + 255) / 256 * 256, 1, 1 }, .{ 256, 1, 1 }, ints, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// `silu(g) * u * w` of a sorted prefill gather: `g`, `u` `[n, 1, N]`, `wts` `[n]` f32.
pub fn moeAct(sc: *Scope, g: A, u: A, wts: A, limit: f32) !A {
    const n = dim(g, 0);
    const N = dim(g, 2);
    return flatLaunch(sc, &moe_act_def, &.{ g, u, wts, try f32Const(sc, &.{limit}) }, &.{ ci(n), 1, ci(N) }, mlx.mlx_array_dtype(g), n * N, &.{.{ .name = "N", .v = ci(N) }});
}

/// The rows' routed sums and shared expert: `dn` `[n, D]` sorted down rows, `inv` `[n]` the rank of each
/// (row, slot) pair in the sort, `sh` `[L, D]`.
pub fn moeCombine(sc: *Scope, dn: A, inv: A, sh: A, k: usize) !A {
    const L = dim(sh, 0);
    const D = dim(sh, 1);
    return flatLaunch(sc, &moe_combine_def, &.{ dn, inv, sh }, &.{ ci(L), ci(D) }, mlx.mlx_array_dtype(sh), L * D, &.{ .{ .name = "D", .v = ci(D) }, .{ .name = "K", .v = ci(k) } });
}

// ── router, top-k, dense f32 ─────────────────────────────────────────────

/// Router logits `[L, E]` in f32 from rows `x`: one simdgroup an expert, 8 inputs a lane per step.
const GATE_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int e = threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup;
    \\const int l = threadgroup_position_in_grid.y;
    \\const int E = w_shape[0], D = w_shape[1];
    \\if (e >= E) return;
    \\const device auto* wr = w + size_t(e) * D;
    \\const device auto* xr = x + size_t(l) * D;
    \\float acc = 0.0f;
    \\for (int k = lane * 8; k < D; k += 256)
    \\  for (int j = 0; j < 8; ++j) acc += float(xr[k + j]) * float(wr[k + j]);
    \\acc = metal::simd_sum(acc);
    \\if (lane == 0) logits[size_t(l) * E + e] = acc;
;

/// One row a threadgroup, one expert a thread: sqrt-softplus scores, the bias-picked top K (lowest index on ties),
/// their scores normalized (NORM) and scaled by scal[0].
const ROUTE_SOURCE =
    \\const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int E = logits_shape[1];
    \\threadgroup float t_s[1024], t_v[32];
    \\threadgroup int t_i[32], t_pick[K];
    \\float s = 0.0f, v = -INFINITY;
    \\if (e < E) {
    \\  const float z = logits[size_t(l) * E + e];
    \\  const float y = metal::exp(-metal::abs(z)), yp = 1.0f + y;
    \\  const float lp = yp == 1.0f ? y : y * (metal::log(yp) / (yp - 1.0f));
    \\  s = metal::sqrt(metal::max(z, 0.0f) + lp);
    \\  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
    \\  t_s[e] = s;
    \\}
    \\for (int r = 0; r < K; ++r) {
    \\  const float bv = metal::simd_max(v);
    \\  const int bi = metal::simd_min(v == bv && e < E ? e : 0x7fffffff);
    \\  if (lane == 0) { t_v[sg] = bv; t_i[sg] = bi; }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (e == 0) {
    \\    const int nsg = (threads_per_threadgroup.x + 31) / 32;
    \\    float best = t_v[0]; int at = t_i[0];
    \\    for (int g = 1; g < nsg; ++g) if (t_v[g] > best || (t_v[g] == best && t_i[g] < at)) { best = t_v[g]; at = t_i[g]; }
    \\    t_pick[r] = at;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (e == t_pick[r]) v = -INFINITY;
    \\}
    \\if (e == 0) {
    \\  float sum = 0.0f;
    \\  for (int r = 0; r < K; ++r) sum += t_s[t_pick[r]];
    \\  const float div = NORM ? sum + 1e-20f : 1.0f;
    \\  for (int r = 0; r < K; ++r) {
    \\    idx[l * K + r] = uint(t_pick[r]);
    \\    wts[l * K + r] = t_s[t_pick[r]] / div * scal[0];
    \\  }
    \\}
;

/// The K largest of each row of `x` [L, n] f32 (K <= n), as their indices in ascending order, ties to the lower
/// index: a radix select of the order-preserving uint keys, 8 bits a pass, then one pass writing every key above
/// the threshold and the first ties. One threadgroup a row; the split variant runs it on G chunks of a row, then on
/// the chunks' candidates (ascending in the row's index, so a tie still goes to the lower index). A variant defines
/// `n`, `xr`, `ELEM(i)` (the key of element i) and `EMIT(p, i)` (pick p is element i).
const TOPK_BODY =
    \\threadgroup atomic_uint hist[256];
    \\threadgroup uint t_sel[2], t_part[TG / 32];
    \\const uint K = uint(kk[0]);
    \\uint prefix = 0, krem = K;
    \\for (int pass = 0; pass < 4; ++pass) {
    \\  const int shift = 24 - 8 * pass;
    \\  const uint hmask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
    \\  for (uint b = tid; b < 256; b += TG) atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  for (int i = int(tid); i < n; i += TG) {
    \\    const uint key = ELEM(i);
    \\    if ((key & hmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, metal::memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (sg == 0) {
    \\    uint c[8], tot = 0;
    \\    for (int j = 0; j < 8; ++j) { c[j] = atomic_load_explicit(&hist[255 - (lane * 8 + j)], metal::memory_order_relaxed); tot += c[j]; }
    \\    const uint before = metal::simd_prefix_exclusive_sum(tot);
    \\    const bool mine = before < krem && before + tot >= krem;
    \\    if (mine) {
    \\      uint acc = before;
    \\      int j = 0;
    \\      for (; j < 8; ++j) { if (acc + c[j] >= krem) break; acc += c[j]; }
    \\      t_sel[0] = prefix | (uint(255 - (lane * 8 + j)) << shift);
    \\      t_sel[1] = krem - acc;
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  prefix = t_sel[0];
    \\  krem = t_sel[1];
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\const int C = (n + TG - 1) / TG, i0 = int(tid) * C, i1 = metal::min(n, i0 + C);
    \\uint gt = 0, eq = 0;
    \\for (int i = i0; i < i1; ++i) { const uint key = ELEM(i); gt += key > prefix; eq += key == prefix; }
    \\uint s = metal::simd_prefix_exclusive_sum(eq);
    \\if (lane == 31) t_part[sg] = s + eq;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\uint off = 0;
    \\for (uint g = 0; g < sg; ++g) off += t_part[g];
    \\const uint eq_before = s + off;
    \\const uint take = eq_before >= krem ? 0u : metal::min(eq, krem - eq_before);
    \\const uint sel = gt + take;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\s = metal::simd_prefix_exclusive_sum(sel);
    \\if (lane == 31) t_part[sg] = s + sel;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\off = 0;
    \\for (uint g = 0; g < sg; ++g) off += t_part[g];
    \\uint pos = s + off, taken = 0;
    \\for (int i = i0; i < i1; ++i) {
    \\  const uint key = ELEM(i);
    \\  if (key > prefix || (key == prefix && taken < take)) {
    \\    taken += key == prefix;
    \\    EMIT(pos, i);
    \\    ++pos;
    \\  }
    \\}
;

const TOPK_PRE =
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
;

const TOPK_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = x_shape[1];
    \\const auto xr = x + size_t(l) * n;
    \\#define ELEM(i) dsv41_key(xr[i])
    \\#define EMIT(p, i) out[size_t(l) * K + (p)] = (i)
    \\
++ TOPK_BODY;

/// Chunk g of G of each row: its K picks as row indices, `[L, G * K]`; kk = {K, G}.
const TOPK_CHUNK_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.x, G = kk[1], N = x_shape[1];
    \\const size_t c0 = size_t(N) * g / G;
    \\const int n = int(size_t(N) * (g + 1) / G - c0);
    \\const auto xr = x + size_t(l) * N + c0;
    \\#define ELEM(i) dsv41_key(xr[i])
    \\#define EMIT(p, i) out[(size_t(l) * G + g) * kk[0] + (p)] = int(c0) + (i)
    \\
++ TOPK_BODY;

/// The K largest of each row of `x` among its candidate indices `ids` `[L, C]` (ascending).
const TOPK_MERGE_SOURCE = TOPK_PRE ++
    \\const int l = threadgroup_position_in_grid.y, n = ids_shape[1];
    \\const auto xr = x + size_t(l) * x_shape[1];
    \\const auto ir = ids + size_t(l) * n;
    \\#define ELEM(i) dsv41_key(xr[ir[i]])
    \\#define EMIT(p, i) out[size_t(l) * kk[0] + (p)] = ir[i]
    \\
++ TOPK_BODY;

const TOPK_HEADER =
    \\inline uint dsv41_key(float f) {
    \\  const uint u = as_type<uint>(f);
    \\  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    \\}
;

/// `x` [L, K] f32 times dense rows `w` [N, K] (any float dtype) in f32, RPS rows a simdgroup: the product the
/// reference computes after widening w.
const DENSE_F32X_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int n0 = thread_position_in_grid.y * RPS, l = thread_position_in_grid.z;
    \\const int K = x_shape[1], N = w_shape[0];
    \\float acc[RPS];
    \\for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;
    \\const device float* xr = x + size_t(l) * K;
    \\for (int k = int(lane) * 4; k < K; k += 128) {
    \\  const float4 xv = *(const device float4*)(xr + k);
    \\  for (int r = 0; r < RPS; ++r) {
    \\    const device auto* wr = w + size_t(n0 + r) * K + k;
    \\    acc[r] += xv.x * float(wr[0]) + xv.y * float(wr[1]) + xv.z * float(wr[2]) + xv.w * float(wr[3]);
    \\  }
    \\}
    \\for (int r = 0; r < RPS; ++r) {
    \\  const float v = metal::simd_sum(acc[r]);
    \\  if (lane == 0 && n0 + r < N) out[size_t(l) * N + n0 + r] = v;
    \\}
;

/// `ROUTE_SOURCE` beside the hc split of the row's mixes `z` (`HC_SPLIT_BODY`), which the router does not wait for or
/// feed: the grid's second threadgroup of a row is the split, so the two run on different cores as two launches did.
const ROUTE_SPLIT_SOURCE =
    \\if (threadgroup_position_in_grid.x == 1u) {
    \\#pragma clang fp contract(off)
    \\  if (simdgroup_index_in_threadgroup != 0u) return;
    \\  const int l = threadgroup_position_in_grid.y;
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\  return;
    \\}
++ ROUTE_SOURCE;

pub const VEC_LOAD_HEADER: [:0]const u8 =
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const device V* p) { return *(const device metal::vec<V, 4>*)p; }
    \\template <typename V> inline metal::vec<V, 4> dsv41_ld4(const constant V* p) { return *(const constant metal::vec<V, 4>*)p; }
    \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const device V* p) { return *(const device metal::vec<V, 8>*)p; }
    \\template <typename V> inline metal::vec<V, 8> dsv41_ld8(const constant V* p) { return *(const constant metal::vec<V, 8>*)p; }
    \\inline uint dsv41_ld_u32(const device uchar* p) { return *(const device uint*)p; }
    \\inline uint dsv41_ld_u32(const constant uchar* p) { return *(const constant uint*)p; }
    \\
;

pub const GATE_LOGITS_NAX_SOURCE: [:0]const u8 =
    \\constexpr int BM = 64, BN = 64, BK = 64;
    \\const uint tid = thread_index_in_threadgroup;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const int e0 = int(threadgroup_position_in_grid.x) * BN;
    \\const int l0 = int(threadgroup_position_in_grid.y) * BM;
    \\const int L = x_shape[0], D = x_shape[1], E = w_shape[0];
    \\const int sg_m = int(sg >> 1), sg_n = int(sg & 1);
    \\constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    32, 32, BK, false, true, false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\if (l0 + BM <= L && e0 + BN <= E && (D & (BK - 1)) == 0) {
    \\  auto dev_x = metal::tensor((device bfloat*)(x + size_t(l0 + sg_m * 32) * D), metal::dextents<int, 2>{D, 32}, metal::array<int, 2>{1, D});
    \\  auto dev_w = metal::tensor((device bfloat*)(w + size_t(e0 + sg_n * 32) * D), metal::dextents<int, 2>{D, 32}, metal::array<int, 2>{1, D});
    \\  using DT = metal::tensor<device bfloat, metal::extents<int, BK, 32>, metal::tensor_inline>;
    \\  auto acc = op.template get_destination_cooperative_tensor<DT, DT, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\  for (int k = 0; k < D; k += BK) {
    \\    auto sa = dev_x.template slice<BK, 32>(k, 0);
    \\    auto sb = dev_w.template slice<BK, 32>(k, 0);
    \\    op.run(sa, sb, acc);
    \\  }
    \\  auto dev_out = metal::tensor(logits + size_t(l0 + sg_m * 32) * E + e0 + sg_n * 32, metal::dextents<int, 2>{E, 32}, metal::array<int, 2>{1, E});
    \\  acc.store(dev_out.template slice<32, 32>(0, 0));
    \\  return;
    \\}
    \\union GateTg {
    \\  struct {
    \\    bfloat a[BM * BK];
    \\    bfloat b[BN * BK];
    \\  } ab;
    \\  float out[BM * BN];
    \\};
    \\alignas(16) threadgroup GateTg tg;
    \\auto ta_base = metal::tensor(tg.ab.a + sg_m * 32 * BK, metal::dextents<int, 2>{BK, 32}, metal::array<int, 2>{1, BK});
    \\auto tb_base = metal::tensor(tg.ab.b + sg_n * 32 * BK, metal::dextents<int, 2>{BK, 32}, metal::array<int, 2>{1, BK});
    \\auto sa = ta_base.template slice<BK, 32>(0, 0);
    \\auto sb = tb_base.template slice<BK, 32>(0, 0);
    \\auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
    \\const int row_l = int(tid >> 3);
    \\const int col_v = int(tid & 7) * 8;
    \\for (int k = 0; k < D; k += BK) {
    \\  const int gc = k + col_v;
    \\  const bool col_ok = (gc + 8 <= D);
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < 4; ++rr) {
    \\    const int r = row_l + rr * 16;
    \\    const int gr = l0 + r;
    \\    if (gr < L && col_ok) {
    \\      *(threadgroup uint4*)(tg.ab.a + r * BK + col_v) = *(const device uint4*)(x + size_t(gr) * D + gc);
    \\    } else if (gr < L && gc < D) {
    \\      for (int i = 0; i < 8; ++i) tg.ab.a[r * BK + col_v + i] = (gc + i < D) ? x[size_t(gr) * D + gc + i] : bfloat(0.0f);
    \\    } else {
    \\      *(threadgroup uint4*)(tg.ab.a + r * BK + col_v) = uint4(0u);
    \\    }
    \\    const int ge = e0 + r;
    \\    if (ge < E && col_ok) {
    \\      *(threadgroup uint4*)(tg.ab.b + r * BK + col_v) = *(const device uint4*)(w + size_t(ge) * D + gc);
    \\    } else if (ge < E && gc < D) {
    \\      for (int i = 0; i < 8; ++i) tg.ab.b[r * BK + col_v + i] = (gc + i < D) ? w[size_t(ge) * D + gc + i] : bfloat(0.0f);
    \\    } else {
    \\      *(threadgroup uint4*)(tg.ab.b + r * BK + col_v) = uint4(0u);
    \\    }
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  op.run(sa, sb, acc);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
    \\auto ot = metal::tensor(tg.out + sg_m * 32 * BN + sg_n * 32, metal::dextents<int, 2>{BN, 32}, metal::array<int, 2>{1, BN});
    \\acc.store(ot.template slice<32, 32>(0, 0));
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int idx = int(tid); idx < BM * BN; idx += 128) {
    \\  const int r = idx / BN, c = idx % BN;
    \\  if (l0 + r < L && e0 + c < E) logits[size_t(l0 + r) * E + e0 + c] = tg.out[idx];
    \\}
;

var gate_logits_nax_def = Def{ .name = "dsv41_gate_logits_nax", .ins = &.{ "x", "w" }, .outs = &.{"logits"}, .source = GATE_LOGITS_NAX_SOURCE, .header = ATTN_NAX_HEADER };
/// Whether `gateLogitsNax` serves `x` `[L, D]` and `w` `[E, D]` on NAX hardware with exact bf16*bf16->f32 precision.
pub fn gateLogitsNaxFits(x: A, w: A) bool {
    return mlx.getShape(x).len == 2 and mlx.getShape(w).len == 2 and dim(x, 1) == dim(w, 1) and
        nax_gate.verifyQmmNaxAvailable() and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(w) == .bfloat16 and
        dim(x, 0) > 0 and dim(x, 1) > 0 and dim(w, 0) > 0 and dim(x, 1) % 8 == 0;
}

/// Wide NAX router logits `[L, E]` f32 from `x` `[L, D]` bf16 and `w` `[E, D]` bf16.
pub fn gateLogitsNax(sc: *Scope, x: A, w: A) !A {
    if (!gateLogitsNaxFits(x, w)) return error.TensorShape;
    const L = dim(x, 0);
    const E = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &gate_logits_nax_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(E) }, .dt = .float32 }}, .{ ((E + 63) / 64) * 128, (L + 63) / 64, 1 }, .{ 128, 1, 1 }, &.{}, &.{}, &o);
    return o[0];
}

var gate_def = Def{ .name = "dsv41_gate", .ins = &.{ "x", "w" }, .outs = &.{"logits"}, .source = GATE_SOURCE };
var route_def = Def{ .name = "dsv41_route", .ins = &.{ "logits", "bias", "scal" }, .outs = &.{ "idx", "wts" }, .source = ROUTE_SOURCE };
var route_split_def = Def{ .name = "dsv41_route_split", .ins = &.{ "logits", "bias", "scal", "z", "eps" }, .outs = &.{ "idx", "wts", "pre", "post", "comb" }, .source = ROUTE_SPLIT_SOURCE };
var topk_def = Def{ .name = "dsv41_topk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_SOURCE, .header = TOPK_HEADER };
var topk_chunk_def = Def{ .name = "dsv41_topk_chunk", .ins = &.{ "x", "kk" }, .outs = &.{"out"}, .source = TOPK_CHUNK_SOURCE, .header = TOPK_HEADER };
var topk_merge_def = Def{ .name = "dsv41_topk_merge", .ins = &.{ "x", "ids", "kk" }, .outs = &.{"out"}, .source = TOPK_MERGE_SOURCE, .header = TOPK_HEADER };
var dense_f32x_def = Def{ .name = "dsv41_dense_f32x", .ins = &.{ "x", "w" }, .outs = &.{"out"}, .source = DENSE_F32X_SOURCE };

const gate_sgs = 8;
/// Threads a top-k threadgroup runs; `probeTopk` halves it where the GPU caps the kernel lower.
pub var topk_tg: usize = 1024;
const dense_f32x_rps = 4;

/// `x` `[L, D]` times the router rows `w` `[E, D]` in f32 (`D` a multiple of 8).
pub fn gateLogits(sc: *Scope, x: A, w: A) !A {
    const L = dim(x, 0);
    const E = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &gate_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(E) }, .dt = .float32 }}, .{ (E + gate_sgs - 1) / gate_sgs * 32, gate_sgs * L, 1 }, .{ 32, gate_sgs, 1 }, &.{.{ .name = "SGS", .v = gate_sgs }}, &.{}, &o);
    return o[0];
}

/// `logits` (f32 `[L, E]`, the router's pre-score output) rides along for a streamed layer's lossy pick.
pub const Routes = struct { idx: A, wts: A, logits: A = .{ .ctx = null } };

/// The `k` experts of each row of `logits` `[L, E]` (E <= 1024): picked by sqrt-softplus score plus `bias`
/// (`[1, E]` or `[L, E]`, f32), weighted by the unbiased score, normalized when `norm`, times `scale`.
pub fn route(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32) !Routes {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    const tg = (E + 31) / 32 * 32;
    var o: [2]A = undefined;
    try launch(sc, &route_def, &.{ logits, bias, try f32Const(sc, &.{scale}) }, &.{
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .float32 },
    }, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "K", .v = ci(k) }, .{ .name = "NORM", .v = @intFromBool(norm) } }, &.{}, &o);
    return .{ .idx = o[0], .wts = o[1] };
}

/// `route` and `hcSplitZ(z)` in one launch.
pub fn routeSplit(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32, z: A, hc: usize, iters: usize, eps: A) !struct { routes: Routes, split: HcSplit } {
    const L = dim(logits, 0);
    const E = dim(logits, 1);
    const tg = (E + 31) / 32 * 32;
    var o: [5]A = undefined;
    try launch(sc, &route_split_def, &.{ logits, bias, try f32Const(sc, &.{scale}), z, eps }, &.{
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .uint32 },
        .{ .shape = &.{ ci(L), ci(k) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    }, .{ 2 * tg, L, 1 }, .{ tg, 1, 1 }, &.{ .{ .name = "K", .v = ci(k) }, .{ .name = "NORM", .v = @intFromBool(norm) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
    return .{ .routes = .{ .idx = o[0], .wts = o[1] }, .split = .{ .pre = o[2], .post = o[3], .comb = o[4] } };
}

/// Chunks a row of `n` scores splits into for its top-k. Past these sizes one threadgroup a row leaves the GPU idle;
/// below them, or at a wide k, the merge costs what the split saves (`sushi-ubench run dsv41.topk`).
pub fn topkSplits(rows: usize, n: usize, k: usize) usize {
    if (rows > topk_split_rows or k > topk_split_max_k) return 1;
    return if (n >= (if (rows == 1) topk_split_min_n_one_row else topk_split_min_n)) topk_splits else 1;
}

const topk_split_rows = 16;
const topk_split_max_k = 512;
const topk_split_min_n_one_row: usize = 131072;
const topk_split_min_n: usize = 262144;
const topk_splits: usize = 8;

/// The indices of the `k` largest of each row of `x` `[L, n]` (f32), ascending, ties to the lower index.
pub fn topkIndices(sc: *Scope, x: A, k: usize) !A {
    return topkIndicesSplit(sc, x, k, topkSplits(dim(x, 0), dim(x, 1), k));
}

/// `topkIndices` over `splits` chunks of each row (1: one threadgroup a row); each chunk holds at least `k` scores.
pub fn topkIndicesSplit(sc: *Scope, x: A, k: usize, splits: usize) !A {
    const L = dim(x, 0);
    var o: [1]A = undefined;
    const tmpl: []const Tmpl = &.{.{ .name = "TG", .v = ci(topk_tg) }};
    const spec: []const OutSpec = &.{.{ .shape = &.{ ci(L), ci(k) }, .dt = .int32 }};
    // k rides in a buffer: as a template arg every index width up to index_topk was its own Metal compile.
    if (splits <= 1) {
        try launch(sc, &topk_def, &.{ x, try sc.ints(&.{ci(k)}, &.{1}) }, spec, .{ topk_tg, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &o);
        return o[0];
    }
    var cand: [1]A = undefined;
    try launch(sc, &topk_chunk_def, &.{ x, try sc.ints(&.{ ci(k), ci(splits) }, &.{2}) }, &.{.{ .shape = &.{ ci(L), ci(splits * k) }, .dt = .int32 }}, .{ topk_tg * splits, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &cand);
    try launch(sc, &topk_merge_def, &.{ x, cand[0], try sc.ints(&.{ci(k)}, &.{1}) }, spec, .{ topk_tg, L, 1 }, .{ topk_tg, 1, 1 }, tmpl, &.{}, &o);
    return o[0];
}

/// Whether `denseF32x` serves a `[N, K]` weight.
pub fn denseF32xFits(n: usize, k: usize) bool {
    return k % 128 == 0 and n % dense_f32x_rps == 0;
}

/// `x` `[L, K]` (f32) times the rows of `w` `[N, K]` widened to f32, summed in f32.
pub fn denseF32x(sc: *Scope, x: A, w: A) !A {
    const L = dim(x, 0);
    const N = dim(w, 0);
    var o: [1]A = undefined;
    try launch(sc, &dense_f32x_def, &.{ x, w }, &.{.{ .shape = &.{ ci(L), ci(N) }, .dt = .float32 }}, .{ 32, N / dense_f32x_rps, L }, .{ 32, 1, 1 }, &.{.{ .name = "RPS", .v = dense_f32x_rps }}, &.{}, &o);
    return o[0];
}

// ── rotary, kv row ───────────────────────────────────────────────────────

/// One element a thread: the last RD channels of each D-wide vector rotated by `pos[row] * freqs` (adjacent pairs,
/// `rotate`'s math uncontracted, cos and sin as MLX's), rounded to T, then QK's activation round trip over blocks
/// inside one simdgroup (0 none, 1 fp8 / 32 / ue8m0, 2 fp4 / 32 / ue8m0, 3 fp4 / 16 / e4m3), written as OT.
/// INV turns the rotation back.
const ROPE_TAIL_SOURCE =
    \\#pragma clang fp contract(off)
    \\const uint i = thread_position_in_grid.x;
    \\if (QK == 0 && i >= threads_per_grid.x) return;
++ ROPE_TAIL_BODY;

const ROPE_TAIL_BODY =
    \\const int c = i % D, row = i / ROW;
    \\const int head = D - RD;
    \\float r = float(x[i]);
    \\if (c >= head) {
    \\  const int p = (c - head) / 2;
    \\  const size_t b = i - (c - head) % 2;
    \\  const float x1 = float(x[b]), x2 = float(x[b + 1]);
    \\  const float theta = float(pos[row]) * freqs[p];
    \\  const float cs = metal::precise::cos(theta), sn = (INV ? -1.0f : 1.0f) * metal::precise::sin(theta);
    \\  r = float(T((c - head) % 2 == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    \\}
    \\if (QK != 0) {
    \\  float amax = metal::abs(r);
    \\  for (ushort m = (QK == 3 ? 8 : 16); m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  r = qat_round<QK - 1>(r, qat_scale<QK - 1>(amax));
    \\}
    \\out[i] = OT(T(r));
;

/// `kvRow` after its projection: MLX's rms_norm (four elements a thread, its accumulation order), the tail
/// rotation, then (QAT) the fp8 / 32 / ue8m0 round trip. One threadgroup a row.
const KV_ROW_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = threadgroup_position_in_grid.y;
    \\threadgroup float local_sums[32], inv_s[1];
++ KV_ROW_BODY;

const KV_ROW_BODY =
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const size_t base = size_t(l) * D;
    \\float xs[4], acc = 0.0f;
    \\for (int i = 0; i < 4; ++i) {
    \\  const int idx = int(t) * 4 + i;
    \\  xs[i] = idx < D ? float(x[base + idx]) : 0.0f;
    \\  acc = metal::fma(xs[i], xs[i], acc);
    \\}
    \\acc = metal::simd_sum(acc);
    \\if (sg == 0) local_sums[lane] = 0.0f;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (lane == 0) local_sums[sg] = acc;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (sg == 0) {
    \\  acc = metal::simd_sum(local_sums[lane]);
    \\  if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / float(D) + eps[0]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const float inv = inv_s[0];
    \\float r[4];
    \\for (int i = 0; i < 4; ++i) {
    \\  const int idx = int(t) * 4 + i;
    \\  r[i] = idx < D ? float(w[idx] * T(xs[i] * inv)) : 0.0f;
    \\}
    \\const int head = D - RD;
    \\for (int i = 0; i < 4; i += 2) {
    \\  const int idx = int(t) * 4 + i;
    \\  if (idx >= head && idx < D) {
    \\    const float theta = float(pos[l]) * freqs[(idx - head) / 2];
    \\    const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\    const float x1 = r[i], x2 = r[i + 1];
    \\    r[i] = float(T(x1 * cs - x2 * sn));
    \\    r[i + 1] = float(T(x1 * sn + x2 * cs));
    \\  }
    \\}
    \\if (QAT) {
    \\  float amax = 0.0f;
    \\  for (int i = 0; i < 4; ++i) amax = metal::max(amax, metal::abs(r[i]));
    \\  for (ushort m = 4; m > 0; m >>= 1) amax = metal::max(amax, metal::simd_shuffle_xor(amax, m));
    \\  const float s = qat_scale<0>(amax);
    \\  for (int i = 0; i < 4; ++i) r[i] = qat_round<0>(r[i], s);
    \\}
    \\for (int i = 0; i < 4; ++i) if (int(t) * 4 + i < D) out[base + int(t) * 4 + i] = T(r[i]);
;

/// `KV_ROW_BODY` over the window rows `kx` in the first threadgroups, one row a threadgroup, and `ROPE_TAIL_BODY` over the
/// queries `qx` in the rest (the row walk's barriers start first and overlap the rotation); the two read and write nothing
/// in common. QK is 0 and INV 0.
const ROPE_KV_SOURCE =
    \\#pragma clang fp contract(off)
    \\threadgroup float local_sums[32], inv_s[1];
    \\const uint tgid = threadgroup_position_in_grid.x, rows = kx_shape[0];
    \\if (tgid < rows) {
    \\  const int l = int(tgid);
    \\  const device T* x = kx;
    \\  device T* out = kout;
++ KV_ROW_BODY ++
    \\} else {
    \\  const uint i = (tgid - rows) * threads_per_threadgroup.x + thread_position_in_threadgroup.x;
    \\  if (i >= rows * ROW) return;
    \\  const device T* x = qx;
    \\  device T* out = qout;
++ ROPE_TAIL_BODY ++
    \\}
;

var rope_kv_def = Def{ .name = "dsv41_rope_kv", .ins = &.{ "qx", "kx", "w", "freqs", "pos", "eps" }, .outs = &.{ "qout", "kout" }, .source = ROPE_KV_SOURCE, .header = qat_mod.QAT_HEADER };
var rope_tail_def = Def{ .name = "dsv41_rope_tail", .ins = &.{ "x", "freqs", "pos" }, .outs = &.{"out"}, .source = ROPE_TAIL_SOURCE, .header = qat_mod.QAT_HEADER };
var kv_row_def = Def{ .name = "dsv41_kv_row", .ins = &.{ "x", "w", "freqs", "pos", "eps" }, .outs = &.{"out"}, .source = KV_ROW_SOURCE, .header = qat_mod.QAT_HEADER };

/// Which activation round trip follows a rotation (`Qat` of `dsv41_qat.zig`, or none).
pub const RopeQat = enum(c_int) { none = 0, fp8_ue8m0 = 1, fp4_ue8m0 = 2, fp4_e4m3 = 3 };

/// `x` `[L, D]` or `[L, H, D]` with its last `rd` channels rotated by `pos[row] * freqs` (`inverse` turns them
/// back), then `qat`'s round trip, in `x`'s dtype (`out_dt` if given).
pub fn ropeTail(sc: *Scope, x: A, freqs: A, pos: A, rd: usize, inverse: bool, qat: RopeQat, out_dt: ?mlx.mlx_dtype) !A {
    const n = mlx.mlx_array_size(x);
    const dt = mlx.mlx_array_dtype(x);
    const odt = out_dt orelse dt;
    const D = dim(x, -1);
    var o: [1]A = undefined;
    try launch(sc, &rope_tail_def, &.{ x, freqs, pos }, &.{.{ .shape = mlx.getShape(x), .dt = odt }}, .{ n, 1, 1 }, .{ @min(n, 256), 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "ROW", .v = ci(n / dim(x, 0)) },
        .{ .name = "QK", .v = @backingInt(qat) },
        .{ .name = "INV", .v = @intFromBool(inverse) },
    }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = odt } }, &o);
    return o[0];
}

/// `ropeTail(q, .none)` of the queries `q` `[L, H, D]` and `kvRow(kv)` of the window rows `kv` `[L, D]`, in one launch; the
/// two share the dtype and `D`.
pub fn ropeKv(sc: *Scope, q: A, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool) !struct { q: A, kv: A } {
    const n = mlx.mlx_array_size(q);
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const dt = mlx.mlx_array_dtype(kv);
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const qtgs = (n + tg - 1) / tg;
    var o: [2]A = undefined;
    try launch(sc, &rope_kv_def, &.{ q, kv, w, freqs, pos, try f32Const(sc, &.{eps}) }, &.{
        .{ .shape = mlx.getShape(q), .dt = dt },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
    }, .{ (qtgs + L) * tg, 1, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "ROW", .v = ci(n / dim(q, 0)) },
        .{ .name = "QK", .v = 0 },
        .{ .name = "INV", .v = 0 },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } }, &o);
    return .{ .q = o[0], .kv = o[1] };
}

/// Whether `kvRow` serves rows of `D` channels.
pub fn kvRowFits(d: usize) bool {
    return d % 32 == 0 and d <= 4096;
}

/// The projected window row `kv` `[L, D]`: rms-normed by `w`, its tail rotated at `pos[row]`, and (`qat`) the fp8
/// round trip.
pub fn kvRow(sc: *Scope, kv: A, w: A, freqs: A, pos: A, rd: usize, eps: f32, qat: bool) !A {
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    const dt = mlx.mlx_array_dtype(kv);
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    var o: [1]A = undefined;
    try launch(sc, &kv_row_def, &.{ kv, w, freqs, pos, try f32Const(sc, &.{eps}) }, &.{.{ .shape = &.{ ci(L), ci(D) }, .dt = dt }}, .{ tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "RD", .v = ci(rd) }, .{ .name = "D", .v = ci(D) }, .{ .name = "QAT", .v = @intFromBool(qat) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

// ── attention ────────────────────────────────────────────────────────────

/// Decode attention for one (row, head) per threadgroup: the window rows the query sees (read from the ring after
/// this step's write) then its selected compressed rows, f32 online softmax split over NSG simdgroups, the sink in
/// the denominator only. meta = {p0, L, K, window, cap, n_comp, ratio}; `topk` entries < 0 or >= n_comp are skipped,
/// and a row under a ratio splits only its own min(K, (pos + 1) / ratio) picks.
const ATTN_DEC_BODY =
    \\const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int i = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.x;
    \\const int p0 = meta[0], K = meta[2], window = meta[3], cap = meta[4], nc = meta[5];
    \\const int H = q_shape[1];
    \\constexpr int V = D / 32;
    \\const int pos = p0 + i;
    \\const int lo = metal::max(0, pos - window + 1);
    \\const int nw = pos - lo + 1;
    \\float qv[V], acc[V];
    \\for (int v = 0; v < V; ++v) { qv[v] = float(q[(i * H + h) * D + lane * V + v]); acc[v] = 0.0f; }
    \\float mx = -INFINITY, den = 0.0f;
    \\const float scale = scal[0];
    \\const int Ki = meta[6] > 0 ? metal::min(K, (pos + 1) / meta[6]) : K;
    \\const int S = int(threadgroups_per_grid.z), sp = threadgroup_position_in_grid.z, chunk = (nw + Ki + S - 1) / S;
    \\const int t_lo = sp * chunk, t_hi = metal::min(nw + Ki, t_lo + chunk);
    \\for (int t = t_lo + sg; t < t_hi; t += NSG) {
    \\  const device KT* row;
    \\  if (t < nw) row = ring + size_t((lo + t) % cap) * D;
    \\  else {
    \\    const int c = topk[i * K + t - nw];
    \\    if (c < 0 || c >= nc) continue;
    \\    row = comp + size_t(c) * D;
    \\  }
    \\  float kv[V], dot = 0.0f;
    \\  for (int v = 0; v < V; ++v) { kv[v] = float(row[lane * V + v]); dot += qv[v] * kv[v]; }
    \\  const float s = metal::simd_sum(dot) * scale;
    \\  const float nm = metal::max(mx, s);
    \\  const float corr = metal::precise::exp(mx - nm), p = metal::precise::exp(s - nm);
    \\  den = den * corr + p;
    \\  for (int v = 0; v < V; ++v) acc[v] = acc[v] * corr + p * kv[v];
    \\  mx = nm;
    \\}
    \\threadgroup float t_acc[NSG * D];
    \\threadgroup float t_mx[NSG], t_den[NSG];
    \\for (int v = 0; v < V; ++v) t_acc[sg * D + lane * V + v] = acc[v];
    \\if (lane == 0) { t_mx[sg] = mx; t_den[sg] = den; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
;
const ATTN_DEC_SOURCE = ATTN_DEC_BODY ++
    \\float M = sink[h];
    \\for (int g = 0; g < NSG; ++g) M = metal::max(M, t_mx[g]);
    \\float total = metal::precise::exp(sink[h] - M);
    \\float w[NSG];
    \\for (int g = 0; g < NSG; ++g) { w[g] = t_den[g] > 0.0f ? metal::precise::exp(t_mx[g] - M) : 0.0f; total += t_den[g] * w[g]; }
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) o += t_acc[g * D + d] * w[g];
    \\  OT ov = dsv41_unrope<OT, RD, D>(OT(o / total), d, p0 + i, freqs);
    \\  if (QAT != 0) ov = dsv41_fp8_store<OT>(ov);
    \\  out[(i * H + h) * D + d] = ov;
    \\}
;

/// The inverse rotation of the tail channel `d` of a head row the attention just wrote (`v`, at position `pos`):
/// pairs are adjacent lanes, so every lane of the simdgroup must call it. `P`: MLX passes a small input as a
/// constant pointer, else a device one.
const UNROPE_HEADER =
    \\template <typename OT, int RD, int D, typename P>
    \\inline OT dsv41_unrope(OT v, int d, int pos, P freqs) {
    \\  #pragma clang fp contract(off)
    \\  const float pv = metal::simd_shuffle_xor(float(v), ushort(1));
    \\  if (RD == 0 || d < D - RD) return v;
    \\  const bool even = (d - (D - RD)) % 2 == 0;
    \\  const float x1 = even ? float(v) : pv, x2 = even ? pv : float(v);
    \\  const float theta = float(pos) * freqs[(d - (D - RD)) / 2];
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  return OT(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs);
    \\}
;

/// UNROPE_HEADER and the fp8 activation round trip of a simdgroup's 32 channels (one dsv41_qat group), for the
/// kernels that write the heads attnOut rounds next.
const HEADS_HEADER = qat_mod.QAT_HEADER ++ UNROPE_HEADER ++
    \\template <typename OT>
    \\inline OT dsv41_fp8_store(OT v) {
    \\  #pragma clang fp contract(off)
    \\  #pragma clang fp reassociate(off)
    \\  const float s = qat_scale<0>(metal::simd_max(metal::fabs(float(v))));
    \\  return static_cast<OT>(qat_round<0>(float(v), s));
    \\}
;

/// `ATTN_DEC_SOURCE` over one of S splits of its rows: the split's max, sum and unnormalized output
/// (`ATTN_MERGE_SOURCE` finishes it).
const ATTN_SPLIT_SOURCE = ATTN_DEC_BODY ++
    \\float M = -INFINITY, l = 0.0f, w[NSG];
    \\for (int g = 0; g < NSG; ++g) M = metal::max(M, t_mx[g]);
    \\for (int g = 0; g < NSG; ++g) { w[g] = t_den[g] > 0.0f ? metal::precise::exp(t_mx[g] - M) : 0.0f; l += t_den[g] * w[g]; }
    \\const size_t base = (size_t(i) * H + h) * S + sp;
    \\for (int d = sg * 32 + lane; d < D; d += NSG * 32) {
    \\  float o = 0.0f;
    \\  for (int g = 0; g < NSG; ++g) o += t_acc[g * D + d] * w[g];
    \\  pacc[base * D + d] = o;
    \\}
    \\if (sg == 0 && lane == 0) { pm[base] = M; pl[base] = l; }
;

/// The S partials of one (row, head) `ATTN_SPLIT_SOURCE` wrote, merged with the sink in the denominator, then the
/// inverse rotation (as `ATTN_DEC_SOURCE` ends); one thread a channel.
const ATTN_MERGE_SOURCE =
    \\const int d = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.y, i = threadgroup_position_in_grid.z;
    \\const int H = pm_shape[1], S = pm_shape[2];
    \\const size_t base = (size_t(i) * H + h) * S;
    \\float M = sink[h];
    \\for (int j = 0; j < S; ++j) M = metal::max(M, pm[base + j]);
    \\float total = metal::precise::exp(sink[h] - M), o = 0.0f;
    \\for (int j = 0; j < S; ++j) {
    \\  const float w = pl[base + j] > 0.0f ? metal::precise::exp(pm[base + j] - M) : 0.0f;
    \\  total += pl[base + j] * w;
    \\  o += pacc[(base + j) * D + d] * w;
    \\}
    \\OT ov = dsv41_unrope<OT, RD, D>(OT(o / total), d, meta[0] + i, freqs);
    \\if (QAT != 0) ov = dsv41_fp8_store<OT>(ov);
    \\out[(size_t(i) * H + h) * D + d] = ov;
;

/// A wide span's softmax, one simdgroup per (row, head): the raw window scores `lw` [L*H, Wk] under the band
/// (query l sees columns (wp + l - window, wp + l]), the raw selected scores `lc` [L, H, K] where the pick is >= 0,
/// scaled by `scal` here in f32, max and sum in f32 with the sink in the denominator only, the normalized
/// probabilities written in `OT`. NJ columns a lane. meta = {wp, window, Wk, K}.
const ATTN_SOFTMAX_SOURCE =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int h = thread_position_in_grid.x / 32, l = thread_position_in_grid.y;
    \\const int H = sink_shape[1];
    \\const int wp = meta[0], window = meta[1], Wk = meta[2], K = meta[3];
    \\const int N = Wk + K;
    \\const float scale = scal[0];
    \\const size_t rw = size_t(l) * H + h;
    \\float s[NJ];
    \\float mx = -INFINITY;
    \\for (int j = 0; j < NJ; ++j) {
    \\  const int c = lane + 32 * j;
    \\  float v = -INFINITY;
    \\  if (c < Wk) { if (c <= wp + l && c + window > wp + l) v = scale * float(lw[rw * Wk + c]); }
    \\  else if (c < N) { if (topk[size_t(l) * K + c - Wk] >= 0) v = scale * float(lc[rw * K + c - Wk]); }
    \\  s[j] = v;
    \\  mx = metal::max(mx, v);
    \\}
    \\mx = metal::simd_max(mx);
    \\const float sk = sink[h];
    \\const float M = metal::max(mx, sk);
    \\float den = 0.0f;
    \\for (int j = 0; j < NJ; ++j) { const float p = metal::precise::exp(s[j] - M); s[j] = p; den += p; }
    \\den = metal::simd_sum(den) + metal::precise::exp(sk - M);
    \\const float inv = 1.0f / den;
    \\for (int j = 0; j < NJ; ++j) {
    \\  const int c = lane + 32 * j;
    \\  if (c < Wk) pw[rw * Wk + c] = OT(s[j] * inv);
    \\  else if (c < N) pc[rw * K + c - Wk] = OT(s[j] * inv);
    \\}
;

var attn_dec_def = Def{ .name = "dsv41_attn_decode", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SOURCE, .header = HEADS_HEADER };
var attn_split_def = Def{ .name = "dsv41_attn_split", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = ATTN_SPLIT_SOURCE };
var attn_merge_def = Def{ .name = "dsv41_attn_merge", .ins = &.{ "pacc", "pm", "pl", "sink", "meta", "freqs" }, .outs = &.{"out"}, .source = ATTN_MERGE_SOURCE, .header = HEADS_HEADER };
var attn_softmax_def = Def{ .name = "dsv41_attn_softmax", .ins = &.{ "lw", "lc", "topk", "sink", "meta", "scal" }, .outs = &.{ "pw", "pc" }, .source = ATTN_SOFTMAX_SOURCE };

const attn_dec_nsg = 8;

/// Threadgroups a (row, head) splits its `rows` (window + selected) into: one per 160 rows.
pub fn attnSplits(rows: usize) usize {
    return @max(1, @min(8, rows / 160));
}

pub const DecodeArgs = struct {
    /// `[L, H, D]` roped queries.
    q: A,
    /// The window ring `[cap, D]`, already holding this step's rows.
    ring: A,
    /// `[n_comp, D]` compressed rows with `topk` `[L, K]` int32 picks (-1 = none), or none.
    comp: A = sc_mod.none,
    topk: A = sc_mod.none,
    /// `[1, H, 1]` f32.
    sink: A,
    p0: usize,
    window: usize,
    scale: f32,
    /// The inverse rotation of the heads' tail (`rd` channels, `freqs`), or `rd` 0.
    freqs: A = sc_mod.none,
    rd: usize = 0,
    /// The heads leave through attnOut's fp8 round trip (groups of 32 channels).
    qat_fp8: bool = false,
    out_dt: mlx.mlx_dtype,
    /// The compression ratio the picks were made at: row i carries the min(K, (p0 + i + 1) / ratio) picks its one-row
    /// step would, and splits its columns as that step does. 0: every row carries K.
    ratio: usize = 0,
};

/// Whether `attnDecode` serves head rows of `d` channels.
pub fn attnDecodeFits(d: usize) bool {
    return d % 32 == 0 and d <= 1024;
}

/// The splits row `r` of the block takes: those of its one-row step.
fn rowSplits(a: DecodeArgs, K: usize, r: usize) usize {
    return attnSplits(a.window + if (a.ratio > 0) @min(K, (a.p0 + r + 1) / a.ratio) else K);
}

/// The heads `[L, H, D]` of a decode block, softmax over window and selected rows with the sink, inverse-rotated.
/// With `ratio` a row splits its columns as its one-row step does, so rows that take different split counts run as
/// separate launches.
pub fn attnDecode(sc: *Scope, a: DecodeArgs) !A {
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const L = dim(a.q, 0);
    var parts: [16]A = undefined;
    var np: usize = 0;
    var r0: usize = 0;
    while (r0 < L) {
        const s0 = rowSplits(a, K, r0);
        var r1 = r0 + 1;
        while (r1 < L and rowSplits(a, K, r1) == s0) r1 += 1;
        if (r0 == 0 and r1 == L) return attnDecodeSplit(sc, a, s0);
        var g = a;
        g.q = try sc.slice(a.q, 0, r0, r1);
        g.topk = try sc.slice(a.topk, 0, r0, r1);
        g.p0 = a.p0 + r0;
        parts[np] = try attnDecodeSplit(sc, g, s0);
        np += 1;
        r0 = r1;
    }
    return sc.concat(parts[0..np], 0);
}

pub fn attnDecodeSplit(sc: *Scope, a: DecodeArgs, splits: usize) !A {
    const L = dim(a.q, 0);
    const H = dim(a.q, 1);
    const D = dim(a.q, 2);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const kt = mlx.mlx_array_dtype(a.ring);
    const meta_v = [_]i32{ ci(a.p0), ci(L), ci(K), ci(a.window), ci(dim(a.ring, 0)), if (K > 0) ci(dim(a.comp, 0)) else 0, ci(a.ratio) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try f32Const(sc, &.{a.scale});
    const comp = if (K > 0) try sc.astype(a.comp, kt) else a.ring;
    const ids = if (K > 0) try sc.astype(a.topk, .int32) else meta;
    const freqs = if (a.rd > 0) a.freqs else try sc.zeros(&.{1}, .float32);
    const grid: Grid = .{ H * attn_dec_nsg * 32, L, splits };
    const tg: Grid = .{ attn_dec_nsg * 32, 1, 1 };
    // The split count is the grid's depth, read by the kernels, so a context crossing a split step compiles nothing.
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "NSG", .v = attn_dec_nsg } };
    if (splits == 1) {
        var o: [1]A = undefined;
        try launch(sc, &attn_dec_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &.{.{ .shape = &.{ ci(L), ci(H), ci(D) }, .dt = a.out_dt }}, grid, tg, &(common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) } }), &.{ .{ .name = "KT", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } }, &o);
        return o[0];
    }
    var parts: [3]A = undefined;
    try launch(sc, &attn_split_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal }, &.{
        .{ .shape = &.{ ci(L), ci(H), ci(splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
    }, grid, tg, &common, &.{.{ .name = "KT", .dt = kt }}, &parts);
    var o: [1]A = undefined;
    try launch(sc, &attn_merge_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &.{.{ .shape = &.{ ci(L), ci(H), ci(D) }, .dt = a.out_dt }}, .{ D, H, L }, .{ D, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

/// The most window + selected columns `attnWide` scores (NJ <= 32 floats a lane).
pub const attn_softmax_max_cols = 1024;

pub const Probs = struct { pw: A, pc: A };

/// Normalized f16 probabilities of a wide span: `lw` `[L * H, Wk]` raw window scores under the band that starts
/// at `wp`, `lc` `[L, H, K]` raw selected scores where `topk` `[L, K]` >= 0 (else `lw`, `topk` unread), `scale`
/// applied here in f32, the sink in the denominator only.
pub fn attnSoftmax(sc: *Scope, lw: A, lc: A, topk: A, sink: A, wp: usize, window: usize, scale: f32, L: usize, H: usize, K: usize) !Probs {
    const Wk = dim(lw, 1);
    const meta_v = [_]i32{ ci(wp), ci(window), ci(Wk), ci(K) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const h16 = mlx.mlx_dtype.float16;
    var o: [2]A = undefined;
    try launch(sc, &attn_softmax_def, &.{ lw, lc, if (K > 0) topk else meta, sink, meta, try f32Const(sc, &.{scale}) }, &.{
        .{ .shape = &.{ ci(L * H), ci(Wk) }, .dt = h16 },
        .{ .shape = &.{ ci(if (K > 0) L else 1), ci(if (K > 0) H else 1), ci(@max(K, 1)) }, .dt = h16 },
    }, .{ H * 32, L, 1 }, .{ @min(H * 32, 128), 1, 1 }, &.{.{ .name = "NJ", .v = ci((Wk + K + 127) / 128 * 4) }}, &.{.{ .name = "OT", .dt = h16 }}, &o);
    return .{ .pw = o[0], .pc = o[1] };
}

/// A wide span's attention with f16 GEMMs and the softmax kernel: `attnCore` with the window band starting at `wp`
/// (query i sees window rows (wp + i - window, wp + i]). The operands convert to f16 exactly (fp8/fp4 codes times
/// powers of two) and the keys are rms-normed, so nothing nears f16's maximum; q carries the power of two under
/// `scale` so the raw scores sit within 2x of the logits, and the kernel applies the rest in f32. Result `[L, H, D]`.
pub fn attnWide(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const h16 = mlx.mlx_dtype.float16;
    const pow2 = @exp2(@floor(@log2(scale)));
    const qh = try sc.astype(try sc.mul(q, try sc.astype(try sc.f(pow2), mlx.mlx_array_dtype(q))), h16);
    const kw = try sc.astype(keys_w, h16);
    const lw = try sc.matmul(try sc.reshape(qh, &.{ ci(L * H), ci(D) }), try sc.t2(kw));
    var g = sc_mod.none;
    var lc = lw;
    var picks = sc_mod.none;
    if (K > 0) {
        picks = try sc.astype(topk, .int32);
        g = try sc.take(try sc.astype(comp_rows, h16), try sc.maximum(picks, try sc.i(0)), 0);
        lc = try sc.matmul(qh, try sc.transpose(g, &.{ 0, 2, 1 }));
    }
    const p = try attnSoftmax(sc, lw, lc, picks, sink, wp, window, scale / pow2, L, H, K);
    var o = try sc.reshape(try sc.matmul(p.pw, kw), &.{ ci(L), ci(H), ci(D) });
    if (K > 0) o = try sc.add(o, try sc.matmul(p.pc, g));
    return sc.astype(o, out_dt);
}

/// A wide span's attention in one pass, one threadgroup a (query row, HB heads): the keys of row l (its band of
/// window rows from `wp`, then its K picked compressed rows by index, `topk` < 0 or >= nc skipped) stream through
/// threadgroup memory KT at a time, shared by the HB heads. Each of NSG simdgroups owns D / NSG channels of both
/// matrix products: it scores its channels (`S` partials, summed in simdgroup order) and accumulates its slice of
/// the output. The softmax is online in f32, seeded by the sink (max = sink, sum = 1, zero value), so rows with
/// no key leave 0. P reaches the bf16 matrix unit as a high and a low part, which keeps ~16 bits of it.
/// With EPI the heads leave as attnOut takes them: inverse-rotated at `meta[4] + l`, fp8-rounded (QAT) and written
/// `[og, L, GIN]`. meta = {wp, window, K, nc, pos0}.
const ATTN_FUSED_HEAD =
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
    \\constexpr int RT = HB / 8, DS = D / NSG, DT = DS / 8, KC = KT / 8, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
    \\const int d0 = int(sg) * DS;
    \\const short qid = short(lane) / 4;
    \\const short fm = (qid & 4) + ((short(lane) / 2) % 4), fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
    \\threadgroup T kt[KT * D];
    \\threadgroup float sp[NSG * HB * KT];
    \\threadgroup T ph[HB * KT], pl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\float m = sink[h0 + hh], lsum = 1.0f;
    \\const float scale = scal[0];
    \\metal::simdgroup_matrix<T, 8, 8> qf[RT][DT];
    \\metal::simdgroup_matrix<float, 8, 8> o[RT][DT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) {
    \\    metal::simdgroup_load(qf[r][d], q + (size_t(l) * H + h0 + r * 8) * D + d0 + d * 8, D);
    \\    o[r][d] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  }
    \\for (int t0 = 0; t0 < total; t0 += KT) {
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < KT) {
    \\    const int t = t0 + int(tid);
    \\    int src = -1;
    \\    if (t < nw) src = c0 + t;
    \\    else if (t < total) { const int c = topk[size_t(l) * K + t - nw]; if (c >= 0 && c < nc) src = -2 - c; }
    \\    rsrc[tid] = src;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  bool any = false;
    \\  for (int j = 0; j < KT; ++j) any = any || rsrc[j] != -1;
    \\  if (!any) continue;
;

/// The picked rows' tile load: `comp` holds them as bf16 rows, `topk` indexing its first `nc`.
const ATTN_FUSED_LOAD_ROWS =
    \\  for (int i = int(tid); i < KT * (D / 8); i += NT) {
    \\    const int j = i / (D / 8), cc = i % (D / 8), src = rsrc[j];
    \\    metal::uint4 v = metal::uint4(0);
    \\    if (src >= 0) v = ((const device metal::uint4*)(keys + size_t(src) * D))[cc];
    \\    else if (src != -1) v = ((const device metal::uint4*)(comp + size_t(-2 - src) * D))[cc];
    \\    ((threadgroup metal::uint4*)kt)[i] = v;
    \\  }
;

/// The same tile load from the compressed store as it is kept (`ccodes` `[rows, D / 2]`, `cscales` `[rows, D / G]`,
/// `qat_mod.packFp4`'s form): a picked row is decoded as `qat_mod.unpackFp4` does and lands in the tile as T.
const ATTN_FUSED_LOAD_FP4 =
    \\  for (int i = int(tid); i < KT * (D / 8); i += NT) {
    \\    const int j = i / (D / 8), cc = i % (D / 8), src = rsrc[j];
    \\    if (src < -1) {
    \\      const size_t row = size_t(-2 - src);
    \\      const device uchar* cp = ccodes + row * (D / 2) + cc * 4;
    \\      const float s = scale_of(uint(cscales[row * (D / G) + cc * 8 / G]), MODE);
    \\      #pragma clang loop unroll(full)
    \\      for (int e = 0; e < 8; ++e) {
    \\        const uint byte = uint(cp[e / 2]);
    \\        const uint code = (e & 1) ? byte >> 4 : byte & 15u;
    \\        const float v = E2M1[code & 7u] * s;
    \\        kt[j * D + cc * 8 + e] = static_cast<T>((code & 8u) ? -v : v);
    \\      }
    \\    } else {
    \\      metal::uint4 v = metal::uint4(0);
    \\      if (src >= 0) v = ((const device metal::uint4*)(keys + size_t(src) * D))[cc];
    \\      ((threadgroup metal::uint4*)kt)[i] = v;
    \\    }
    \\  }
;

const ATTN_FUSED_TAIL =
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  metal::simdgroup_matrix<float, 8, 8> s[RT][KC];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) s[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = 0; d < DT; ++d) {
    \\    metal::simdgroup_matrix<T, 8, 8> b[KC];
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) metal::simdgroup_load(b[c], kt + c * 8 * D + d0 + d * 8, D, metal::ulong2(0, 0), true);
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r)
    \\      #pragma clang loop unroll(full)
    \\      for (int c = 0; c < KC; ++c) metal::simdgroup_multiply_accumulate(s[r][c], qf[r][d], b[c], s[r][c]);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < KC; ++c) metal::simdgroup_store(s[r][c], sp + (int(sg) * HB + r * 8) * KT + c * 8, KT);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (rsrc[j] != -1) {
    \\      float a = 0.0f;
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + j];
    \\      v = a * scale;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax), corr = metal::precise::exp(m - mn);
    \\  float psum = 0.0f;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = metal::precise::exp(sv[jj] - mn);
    \\    const T hi = T(p);
    \\    psum += p;
    \\    ph[hh * KT + j] = hi;
    \\    pl[hh * KT + j] = T(p - float(hi));
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r) {
    \\    const float c = cr[r * 8 + fm];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      o[r][d].thread_elements()[0] *= c;
    \\      o[r][d].thread_elements()[1] *= c;
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < KC; ++c) {
    \\    metal::simdgroup_matrix<T, 8, 8> a_hi[RT], a_lo[RT];
    \\    #pragma clang loop unroll(full)
    \\    for (int r = 0; r < RT; ++r) {
    \\      metal::simdgroup_load(a_hi[r], ph + r * 8 * KT + c * 8, KT);
    \\      metal::simdgroup_load(a_lo[r], pl + r * 8 * KT + c * 8, KT);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      metal::simdgroup_matrix<T, 8, 8> v;
    \\      metal::simdgroup_load(v, kt + c * 8 * D + d0 + d * 8, D);
    \\      #pragma clang loop unroll(full)
    \\      for (int r = 0; r < RT; ++r) {
    \\        metal::simdgroup_multiply_accumulate(o[r][d], a_lo[r], v, o[r][d]);
    \\        metal::simdgroup_multiply_accumulate(o[r][d], a_hi[r], v, o[r][d]);
    \\      }
    \\    }
    \\  }
    \\}
    \\if (sub == 0) rl[hh] = 1.0f / lsum;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r) {
    \\  const float inv = rl[r * 8 + fm];
    \\  const int head = h0 + r * 8 + fm;
    \\  if (EPI) {
    \\    float v[DT][2];
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const auto e = o[r][d].thread_elements();
    \\      v[d][0] = float(OT(e[0] * inv));
    \\      v[d][1] = float(OT(e[1] * inv));
    \\      const int c = d0 + d * 8 + fn;
    \\      if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[d][0], v[d][1], meta[4] + l, freqs[(c - (D - RD)) / 2]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < DT / 4 && QAT; ++g) {
    \\      float amax = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int d = g * 4; d < g * 4 + 4; ++d) amax = metal::max(amax, metal::max(metal::abs(v[d][0]), metal::abs(v[d][1])));
    \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
    \\      const float sc = qat_scale<0>(amax);
    \\      #pragma clang loop unroll(full)
    \\      for (int d = g * 4; d < g * 4 + 4; ++d) {
    \\        v[d][0] = float(static_cast<OT>(qat_round<0>(v[d][0], sc)));
    \\        v[d][1] = float(static_cast<OT>(qat_round<0>(v[d][1], sc)));
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const int flat = head * D + d0 + d * 8 + fn;
    \\      device OT* dst = out + (size_t(flat / GIN) * q_shape[0] + l) * GIN + flat % GIN;
    \\      dst[0] = OT(v[d][0]);
    \\      dst[1] = OT(v[d][1]);
    \\    }
    \\  } else {
    \\    device OT* dst = out + (size_t(l) * H + head) * D + d0 + fn;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < DT; ++d) {
    \\      const auto e = o[r][d].thread_elements();
    \\      dst[d * 8] = OT(e[0] * inv);
    \\      dst[d * 8 + 1] = OT(e[1] * inv);
    \\    }
    \\  }
    \\}
;

/// The epilogue's rotation of one channel pair: `ROPE_TAIL_SOURCE`'s inverse rotation, rounded to T.
const ATTN_EPI_HEADER = qat_mod.QAT_HEADER ++
    \\template <typename T>
    \\inline void dsv41_rope_pair(thread float& a, thread float& b, int pos, float freq) {
    \\  #pragma clang fp contract(off)
    \\  const float theta = float(pos) * freq;
    \\  const float cs = metal::precise::cos(theta), sn = -metal::precise::sin(theta);
    \\  const float x1 = a, x2 = b;
    \\  a = float(T(x1 * cs - x2 * sn));
    \\  b = float(T(x1 * sn + x2 * cs));
    \\}
    \\
    \\inline void dsv41_qat_scale0_pair(float amax, thread float& sc, thread float& inv_sc) {
    \\  const float v = metal::max(amax, 1e-4f) * (1.0f / 448.0f);
    \\  const uint b = as_type<uint>(v);
    \\  const int e = metal::clamp(int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0) + 127, 1, 254);
    \\  sc = as_type<float>(uint(e) << 23);
    \\  inv_sc = (e < 254) ? as_type<float>(uint(254 - e) << 23) : (1.0f / sc);
    \\}
    \\template <typename OT>
    \\inline metal::vec<OT, 4> dsv41_qat_round0_vec4(float4 v, float s, float inv_s) {
    \\  const float4 t = metal::clamp(v * inv_s, float4(-448.0f), float4(448.0f));
    \\  const float4 a = metal::fabs(t);
    \\  const int4 e = metal::max(int4((as_type<uint4>(a) >> uint4(23)) & uint4(0xFFu)) - int4(127), int4(-6));
    \\  const float4 step = as_type<float4>(uint4(e + int4(124)) << uint4(23));
    \\  const float4 inv_step = as_type<float4>(uint4(int4(130) - e) << uint4(23));
    \\  const float4 r = metal::select(metal::min(metal::rint(a * inv_step) * step, float4(448.0f)), float4(0.0f), a == float4(0.0f));
    \\  const float4 o = metal::copysign(r, t) * s;
    \\  return metal::vec<OT, 4>(static_cast<OT>(o[0]), static_cast<OT>(o[1]), static_cast<OT>(o[2]), static_cast<OT>(o[3]));
    \\}
    \\
;

/// Fragments of the matrix units (MetalPerformancePrimitives `matmul2d`, as MLX's `steel/attn/nax.h`): a simdgroup
/// holds a 16 x 16 fragment as 8 elements, rows `dsv41_nax_r` (lane, i) and columns `dsv41_nax_c` (lane, i), four
/// contiguous columns a row. `dsv41_nax_mma` runs one 16 x N x KK multiply-accumulate on register fragments (one of N and
/// KK is 32): `a` is 16 x KK, `b` KK x N, a dimension of 32 two consecutive 16-wide fragments.
pub const ATTN_NAX_HEADER =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\inline short dsv41_nax_r(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 4) | ((short(lane) >> 1) & 3)) + (i >> 2) * 8; }
    \\inline short dsv41_nax_c(ushort lane, int i) { const short qid = short(lane) >> 2; return ((qid & 2) | (short(lane) & 1)) * 4 + (i & 3); }
    \\template <int N, int KK, typename AT, typename BT>
    \\inline void dsv41_nax_mma(thread float* c, thread const AT* a, thread const BT* b) {
    \\  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, N, KK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    \\  auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    \\  auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    \\  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KK / 2; ++i) ca[i] = a[i];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < KK * N / 32; ++i) cb[i] = b[i];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < N / 2; ++i) cc[i] = c[i];
    \\  op.run(ca, cb, cc);
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < N / 2; ++i) c[i] = cc[i];
    \\}
    \\
;

/// `ATTN_FUSED_HEAD` with both products on the matrix units: the scores as 16 heads x 16 keys over 32-channel steps,
/// P x V as 16 heads x 32 channels over the 16 keys. Only the summation order inside the products differs.
const ATTN_NAX_HEAD =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l = threadgroup_position_in_grid.y, h0 = threadgroup_position_in_grid.x * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1, total = nw + K;
    \\constexpr int DS = D / NSG, QS = DS / 32, OF = DS / 16, NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
    \\const int d0 = int(sg) * DS;
    \\threadgroup T kt[KT * D];
    \\threadgroup float sp[NSG * HB * KT];
    \\threadgroup T ph[HB * KT], pl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\threadgroup int rsrc[KT];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\float m = sink[h0 + hh], lsum = 1.0f;
    \\const float scale = scal[0];
    \\T qa[QS][16];
    \\float o[OF * 8];
    \\#pragma clang loop unroll(full)
    \\for (int ks = 0; ks < QS; ++ks)
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) qa[ks][i] = q[(size_t(l) * H + h0 + dsv41_nax_r(lane, i % 8)) * D + d0 + ks * 32 + (i / 8) * 16 + dsv41_nax_c(lane, i % 8)];
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < OF * 8; ++i) o[i] = 0.0f;
    \\for (int t0 = 0; t0 < total; t0 += KT) {
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  if (tid < KT) {
    \\    const int t = t0 + int(tid);
    \\    int src = -1;
    \\    if (t < nw) src = c0 + t;
    \\    else if (t < total) { const int c = topk[size_t(l) * K + t - nw]; if (c >= 0 && c < nc) src = -2 - c; }
    \\    rsrc[tid] = src;
    \\  }
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  bool any = false;
    \\  for (int j = 0; j < KT; ++j) any = any || rsrc[j] != -1;
    \\  if (!any) continue;
;

const ATTN_NAX_TAIL =
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float s[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 8; ++i) s[i] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int ks = 0; ks < QS; ++ks) {
    \\    T b[16];
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) b[i] = kt[dsv41_nax_c(lane, i % 8) * D + d0 + ks * 32 + (i / 8) * 16 + dsv41_nax_r(lane, i % 8)];
    \\    dsv41_nax_mma<16, 32>(s, qa[ks], b);
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 8; ++i) sp[(int(sg) * HB + dsv41_nax_r(lane, i)) * KT + dsv41_nax_c(lane, i)] = s[i];
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (rsrc[j] != -1) {
    \\      float a = 0.0f;
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + j];
    \\      v = a * scale;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax), corr = metal::precise::exp(m - mn);
    \\  float psum = 0.0f;
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = metal::precise::exp(sv[jj] - mn);
    \\    const T hi = T(p);
    \\    psum += p;
    \\    ph[hh * KT + j] = hi;
    \\    pl[hh * KT + j] = T(p - float(hi));
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < OF * 8; ++i) o[i] *= cr[dsv41_nax_r(lane, i % 8)];
    \\  T ah[8], al[8];
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 8; ++i) { ah[i] = ph[dsv41_nax_r(lane, i) * KT + dsv41_nax_c(lane, i)]; al[i] = pl[dsv41_nax_r(lane, i) * KT + dsv41_nax_c(lane, i)]; }
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < OF / 2; ++g) {
    \\    T b[16];
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < 2; ++f)
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 8; ++i) b[f * 8 + i] = kt[dsv41_nax_r(lane, i) * D + d0 + g * 32 + f * 16 + dsv41_nax_c(lane, i)];
    \\    dsv41_nax_mma<32, 16>(o + g * 16, al, b);
    \\    dsv41_nax_mma<32, 16>(o + g * 16, ah, b);
    \\  }
    \\}
    \\if (sub == 0) rl[hh] = 1.0f / lsum;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int cc0 = dsv41_nax_c(lane, 0);
    \\#pragma clang loop unroll(full)
    \\for (int hs = 0; hs < 2; ++hs) {
    \\  const int row = dsv41_nax_r(lane, hs * 4);
    \\  const float inv = rl[row];
    \\  const int head = h0 + row;
    \\  if (EPI) {
    \\    float v[OF][4];
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < OF; ++f) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) v[f][j] = float(OT(o[f * 8 + hs * 4 + j] * inv));
    \\      #pragma clang loop unroll(full)
    \\      for (int p = 0; p < 2; ++p) {
    \\        const int c = d0 + f * 16 + cc0 + p * 2;
    \\        if (RD > 0 && c >= D - RD) dsv41_rope_pair<OT>(v[f][p * 2], v[f][p * 2 + 1], meta[4] + l, freqs[(c - (D - RD)) / 2]);
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int g = 0; g < OF / 2 && QAT; ++g) {
    \\      float amax = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int f = g * 2; f < g * 2 + 2; ++f)
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) amax = metal::max(amax, metal::abs(v[f][j]));
    \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    \\      amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
    \\      const float sc = qat_scale<0>(amax);
    \\      #pragma clang loop unroll(full)
    \\      for (int f = g * 2; f < g * 2 + 2; ++f)
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) v[f][j] = float(static_cast<OT>(qat_round<0>(v[f][j], sc)));
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < OF; ++f) {
    \\      const int flat = head * D + d0 + f * 16 + cc0;
    \\      device OT* dst = out + (size_t(flat / GIN) * q_shape[0] + l) * GIN + flat % GIN;
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) dst[j] = OT(v[f][j]);
    \\    }
    \\  } else {
    \\    device OT* dst = out + (size_t(l) * H + head) * D + d0 + cc0;
    \\    #pragma clang loop unroll(full)
    \\    for (int f = 0; f < OF; ++f)
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) dst[f * 16 + j] = OT(o[f * 8 + hs * 4 + j] * inv);
    \\  }
    \\}
;

const ATTN_FUSED_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ ATTN_FUSED_LOAD_ROWS ++ ATTN_FUSED_TAIL;
const ATTN_FUSED_FP4_SOURCE: [:0]const u8 = ATTN_FUSED_HEAD ++ ATTN_FUSED_LOAD_FP4 ++ ATTN_FUSED_TAIL;
const ATTN_NAX_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ ATTN_FUSED_LOAD_ROWS ++ ATTN_NAX_TAIL;
const ATTN_NAX_FP4_SOURCE: [:0]const u8 = ATTN_NAX_HEAD ++ ATTN_FUSED_LOAD_FP4 ++ ATTN_NAX_TAIL;

var attn_fused_def = Def{ .name = "dsv41_attn_fused", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_SOURCE, .header = ATTN_EPI_HEADER };
var attn_fused_fp4_def = Def{ .name = "dsv41_attn_fused_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_FUSED_FP4_SOURCE, .header = ATTN_EPI_HEADER ++ qat_mod.PACK_HEADER };

var attn_nax_def = Def{ .name = "dsv41_attn_nax", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER };
var attn_nax_fp4_def = Def{ .name = "dsv41_attn_nax_fp4", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_FP4_SOURCE, .header = ATTN_NAX_HEADER ++ ATTN_EPI_HEADER ++ qat_mod.PACK_HEADER };

const ATTN_NAX_FP4_HELPER =
    \\inline half dsv41_e4m3_half(uint b) {
    \\  const uint e = (b >> 3) & 15u, m = b & 7u;
    \\  return e == 0u ? half(m) * half(0.001953125f) : as_type<half>(ushort(((e + 8u) << 10) | (m << 7)));
    \\}
    \\inline half4 dsv41_e2m1_half4(ushort p) {
    \\  const ushort4 nib = ushort4(p, p >> 4, p >> 8, p >> 12);
    \\  const ushort4 mag = nib & ushort4(7u);
    \\  const ushort4 lo = metal::select(ushort4(0x3800u) + (mag << ushort4(9u)), mag * ushort4(0x3800u), mag < ushort4(2u));
    \\  return as_type<half4>(lo | ((nib & ushort4(8u)) << ushort4(12u)));
    \\}
;
pub const ATTN_NAX_FP4_PACK_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++ "\n" ++ ATTN_NAX_FP4_HELPER;
pub const DEQUANT_COMP_FP4_SOURCE: [:0]const u8 =
    \\const uint gid = thread_position_in_grid.x;
    \\const uint nc = uint(ccodes_shape[0]);
    \\const uint chunks = uint(D / 32);
    \\const uint total = nc * chunks;
    \\if (gid >= total) return;
    \\const uint row = gid / chunks;
    \\const uint ch = gid % chunks;
    \\const uint4 pk = *(const device uint4*)(ccodes + size_t(row) * (D / 2) + ch * 16);
    \\uint sb0, sb1, sb2, sb3;
    \\if (G >= 32) {
    \\  sb0 = uint(cscales[size_t(row) * (D / G) + (ch * 32) / G]);
    \\  sb1 = sb0; sb2 = sb0; sb3 = sb0;
    \\} else if (G == 16) {
    \\  const ushort sc2 = *(const device ushort*)(cscales + size_t(row) * (D / 16) + ch * 2);
    \\  sb0 = sc2 & 255u; sb1 = sb0;
    \\  sb2 = sc2 >> 8; sb3 = sb2;
    \\} else {
    \\  const uint sc4 = *(const device uint*)(cscales + size_t(row) * (D / 8) + ch * 4);
    \\  sb0 = sc4 & 255u; sb1 = (sc4 >> 8) & 255u; sb2 = (sc4 >> 16) & 255u; sb3 = sc4 >> 24;
    \\}
    \\auto dec8 = [&](uint w, uint sb) -> metal::vec<T, 8> {
    \\  const half4 q0 = dsv41_e2m1_half4(ushort(w & 0xffffu));
    \\  const half4 q1 = dsv41_e2m1_half4(ushort(w >> 16));
    \\  if (MODE == 2) {
    \\    const half sc = dsv41_e4m3_half(sb);
    \\    const half4 h0 = q0 * sc, h1 = q1 * sc;
    \\    return metal::vec<T, 8>(
    \\      static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
    \\      static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
    \\  } else {
    \\    const float sc = scale_of(sb, MODE);
    \\    const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
    \\    return metal::vec<T, 8>(
    \\      static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
    \\      static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
    \\  }
    \\};
    \\device metal::vec<T, 8>* dst = (device metal::vec<T, 8>*)(out + size_t(row) * D + ch * 32);
    \\dst[0] = dec8(pk.x, sb0);
    \\dst[1] = dec8(pk.y, sb1);
    \\dst[2] = dec8(pk.z, sb2);
    \\dst[3] = dec8(pk.w, sb3);
;

var dequant_comp_fp4_def = Def{ .name = "dsv41_dequant_comp_fp4", .ins = &.{ "ccodes", "cscales" }, .outs = &.{"out"}, .source = DEQUANT_COMP_FP4_SOURCE, .header = VEC_LOAD_HEADER ++ ATTN_NAX_FP4_PACK_HEADER };
fn attnNaxKt32Source(comptime packed_comp: bool) [:0]const u8 {
    return
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l = int(threadgroup_position_in_grid.y), h0 = int(threadgroup_position_in_grid.x) * HB;
    \\const int wp = meta[0], window = meta[1], K = meta[2], nc = meta[3];
    \\const int H = q_shape[1];
    \\const int c1 = wp + l, c0 = metal::max(0, c1 - window + 1), nw = c1 - c0 + 1;
    \\constexpr int NT = NSG * 32, TPH = NT / HB, NJ = KT / TPH;
    \\const int DS = D / NSG, QS = DS / 32;
    \\const int d0 = int(sg) * DS;
    \\auto sw = [](int r) { return (r & 1) << 4; };
    \\alignas(16) threadgroup float sp[NSG * HB * KT];
    \\alignas(16) threadgroup metal::vec<T, 2> phl[HB * KT];
    \\threadgroup float cr[HB], rl[HB];
    \\const int hh = int(tid) / TPH, sub = int(tid) % TPH;
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\float m = float(sink[h0 + hh]) * LOG2E, lsum = 1.0f;
    \\const float scale = scal[0] * LOG2E;
    \\const short nr0 = dsv41_nax_r(lane, 0), nc0 = dsv41_nax_c(lane, 0);
    \\const short fcol = short(nc0 * 2);
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    \\auto qk_a0 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto qk_a1 = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto qk_b = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    \\using qk_at = metal::remove_addrspace_t<decltype(qk_a0)>;
    \\using qk_bt = metal::remove_addrspace_t<decltype(qk_b)>;
    \\auto pv_a = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
    \\auto pv_b = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
    \\using pv_at = metal::remove_addrspace_t<decltype(pv_a)>;
    \\using pv_bt = metal::remove_addrspace_t<decltype(pv_b)>;
    \\auto of0 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
    \\auto of1 = pv_op.template get_destination_cooperative_tensor<pv_at, pv_bt, float>();
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < 16; ++i) {
    \\  of0[i] = 0.0f;
    \\  if (QS > 1) of1[i] = 0.0f;
    \\}
    \\{
    \\  const auto q_b0 = q + (size_t(l) * H + h0 + int(nr0)) * D + d0 + int(fcol);
    \\  const auto q_b1 = q + (size_t(l) * H + h0 + int(nr0) + 8) * D + d0 + int(fcol);
    \\  const auto qa0 = dsv41_ld8(q_b0), qb0 = dsv41_ld8(q_b1);
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    qk_a0[j] = qa0[j]; qk_a0[4 + j] = qb0[j]; qk_a0[8 + j] = qa0[4 + j]; qk_a0[12 + j] = qb0[4 + j];
    \\  }
    \\  if (QS > 1) {
    \\    const auto qa1 = dsv41_ld8(q_b0 + 32), qb1 = dsv41_ld8(q_b1 + 32);
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      qk_a1[j] = qa1[j]; qk_a1[4 + j] = qb1[j]; qk_a1[8 + j] = qa1[4 + j]; qk_a1[12 + j] = qb1[4 + j];
    \\    }
    \\  }
    \\}
    \\const auto z8 = metal::vec<T, 8>(T(0));
    \\const int kd0 = d0 + int(fcol), kd1 = d0 + 32 + int(fcol);
    \\
    \\auto do_qk_softmax = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
    \\                         metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13,
    \\                         uint valid_mask) {
    \\  auto s_ct = qk_op.template get_destination_cooperative_tensor<qk_at, qk_bt, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) s_ct[i] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    qk_b[j] = u00[j]; qk_b[4 + j] = u01[j]; qk_b[8 + j] = u02[j]; qk_b[12 + j] = u03[j];
    \\    qk_b[16 + j] = u00[4 + j]; qk_b[20 + j] = u01[4 + j]; qk_b[24 + j] = u02[4 + j]; qk_b[28 + j] = u03[4 + j];
    \\  }
    \\  qk_op.run(qk_a0, qk_b, s_ct);
    \\  if (QS > 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      qk_b[j] = u10[j]; qk_b[4 + j] = u11[j]; qk_b[8 + j] = u12[j]; qk_b[12 + j] = u13[j];
    \\      qk_b[16 + j] = u10[4 + j]; qk_b[20 + j] = u11[4 + j]; qk_b[24 + j] = u12[4 + j]; qk_b[28 + j] = u13[4 + j];
    \\    }
    \\    qk_op.run(qk_a1, qk_b, s_ct);
    \\  }
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[0], s_ct[1], s_ct[2], s_ct[3]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + (int(nc0) ^ sw(int(nr0)))) = float4(s_ct[4], s_ct[5], s_ct[6], s_ct[7]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0)) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[8], s_ct[9], s_ct[10], s_ct[11]);
    \\  *(threadgroup float4*)(sp + (int(sg) * HB + int(nr0) + 8) * KT + ((16 + int(nc0)) ^ sw(int(nr0)))) = float4(s_ct[12], s_ct[13], s_ct[14], s_ct[15]);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float sv[NJ], tmax = -INFINITY;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    float v = -INFINITY;
    \\    if (((valid_mask >> j) & 1u) != 0u) {
    \\      float a = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < NSG; ++g) a += sp[(g * HB + hh) * KT + (j ^ sw(hh))];
    \\      v = a * scale;
    \\    }
    \\    sv[jj] = v;
    \\    tmax = metal::max(tmax, v);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(off)));
    \\  const float mn = metal::max(m, tmax);
    \\  const float corr = (m > -INFINITY) ? metal::exp2(m - mn) : 0.0f;
    \\  float psum = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (int jj = 0; jj < NJ; ++jj) {
    \\    const int j = sub + jj * TPH;
    \\    const float p = (sv[jj] > -INFINITY) ? metal::exp2(sv[jj] - mn) : 0.0f;
    \\    psum += p;
    \\    const T hi = T(p);
    \\    phl[hh * KT + (j ^ sw(hh))] = metal::vec<T, 2>(T(p - float(hi)), hi);
    \\  }
    \\  for (int off = TPH / 2; off > 0; off >>= 1) psum += metal::simd_shuffle_xor(psum, ushort(off));
    \\  lsum = lsum * corr + psum;
    \\  m = mn;
    \\  if (sub == 0) cr[hh] = corr;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  const float cr0 = cr[int(nr0)], cr1 = cr[int(nr0) + 8];
    \\  if (metal::simd_any(cr0 != 1.0f || cr1 != 1.0f)) {
    \\    #pragma clang loop unroll(full)
    \\    for (int h = 0; h < 2; ++h) {
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        of0[8 * h + j] *= cr0; of0[8 * h + 4 + j] *= cr1;
    \\        if (QS > 1) { of1[8 * h + j] *= cr0; of1[8 * h + 4 + j] *= cr1; }
    \\      }
    \\    }
    \\  }
    \\};
    \\
    \\auto do_pv_half = [&](int f, metal::vec<T, 8> w0, metal::vec<T, 8> w1, metal::vec<T, 8> w2, metal::vec<T, 8> w3) {
    \\  const metal::vec<T, 8> r0 = *(const threadgroup metal::vec<T, 8>*)(phl + int(nr0) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
    \\  const metal::vec<T, 8> r1 = *(const threadgroup metal::vec<T, 8>*)(phl + (int(nr0) + 8) * KT + ((f * 16 + int(nc0)) ^ sw(int(nr0))));
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    pv_a[j] = r0[2 * j]; pv_a[4 + j] = r1[2 * j];
    \\    pv_a[8 + j] = r0[2 * j + 1]; pv_a[12 + j] = r1[2 * j + 1];
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < 4; ++j) {
    \\    pv_b[j] = w0[j]; pv_b[4 + j] = w1[j]; pv_b[8 + j] = w0[4 + j]; pv_b[12 + j] = w1[4 + j];
    \\    pv_b[16 + j] = w0[j]; pv_b[20 + j] = w1[j]; pv_b[24 + j] = w0[4 + j]; pv_b[28 + j] = w1[4 + j];
    \\  }
    \\  pv_op.run(pv_a, pv_b, of0);
    \\  if (QS > 1) {
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      pv_b[j] = w2[j]; pv_b[4 + j] = w3[j]; pv_b[8 + j] = w2[4 + j]; pv_b[12 + j] = w3[4 + j];
    \\      pv_b[16 + j] = w2[j]; pv_b[20 + j] = w3[j]; pv_b[24 + j] = w2[4 + j]; pv_b[28 + j] = w3[4 + j];
    \\    }
    \\    pv_op.run(pv_a, pv_b, of1);
    \\  }
    \\};
    \\
    \\auto do_pv = [&](metal::vec<T, 8> u00, metal::vec<T, 8> u01, metal::vec<T, 8> u02, metal::vec<T, 8> u03,
    \\                 metal::vec<T, 8> u10, metal::vec<T, 8> u11, metal::vec<T, 8> u12, metal::vec<T, 8> u13) {
    \\  do_pv_half(0, u00, u01, u10, u11);
    \\  do_pv_half(1, u02, u03, u12, u13);
    \\};
    \\
    \\// Phase 1: contiguous sliding window [c0, c0 + nw)
    \\for (int t0 = 0; t0 < nw; t0 += KT) {
    \\  const int rem = nw - t0;
    \\  const uint valid_mask = rem >= KT ? 0xffffffffu : ((1u << uint(rem)) - 1u);
    \\  const int k0 = t0 + int(nr0), k1 = k0 + 8, k2 = k0 + 16, k3 = k0 + 24;
    \\  const auto u00 = k0 < nw ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd0) : z8;
    \\  const auto u01 = k1 < nw ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd0) : z8;
    \\  const auto u02 = k2 < nw ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd0) : z8;
    \\  const auto u03 = k3 < nw ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd0) : z8;
    \\  const auto u10 = (QS > 1 && k0 < nw) ? dsv41_ld8(keys + size_t(c0 + k0) * D + kd1) : z8;
    \\  const auto u11 = (QS > 1 && k1 < nw) ? dsv41_ld8(keys + size_t(c0 + k1) * D + kd1) : z8;
    \\  const auto u12 = (QS > 1 && k2 < nw) ? dsv41_ld8(keys + size_t(c0 + k2) * D + kd1) : z8;
    \\  const auto u13 = (QS > 1 && k3 < nw) ? dsv41_ld8(keys + size_t(c0 + k3) * D + kd1) : z8;
    \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
    \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
    \\}
    \\
    \\// Phase 2: selected compressed rows [0, K)
    \\for (int t0 = 0; t0 < K; t0 += KT) {
    \\  const int tk_idx = t0 + int(lane);
    \\  int cid = -1;
    \\  if (tk_idx < K) {
    \\    const int c = topk[size_t(l) * K + tk_idx];
    \\    if (c >= 0 && c < nc) cid = c;
    \\  }
    \\  const uint valid_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(cid >= 0)));
    \\  if (valid_mask == 0u) continue;
    \\  const int r0 = metal::simd_shuffle(cid, ushort(nr0));
    \\  const int r1 = metal::simd_shuffle(cid, ushort(nr0 + 8));
    \\  const int r2 = metal::simd_shuffle(cid, ushort(nr0 + 16));
    \\  const int r3 = metal::simd_shuffle(cid, ushort(nr0 + 24));
    \\
    ++ (if (packed_comp)
        \\  auto ld_fp4 = [&](int r, int kd) -> metal::vec<T, 8> {
        \\    if (r < 0) return z8;
        \\    const size_t row = size_t(r);
        \\    const uint pk = dsv41_ld_u32(ccodes + row * (D / 2) + kd / 2);
        \\    const half4 q0 = dsv41_e2m1_half4(ushort(pk & 0xffffu));
        \\    const half4 q1 = dsv41_e2m1_half4(ushort(pk >> 16));
        \\    if (MODE == 2) {
        \\      const half sc = dsv41_e4m3_half(uint(cscales[row * (D / G) + kd / G]));
        \\      const half4 h0 = q0 * sc, h1 = q1 * sc;
        \\      return metal::vec<T, 8>(
        \\        static_cast<T>(h0[0]), static_cast<T>(h0[1]), static_cast<T>(h0[2]), static_cast<T>(h0[3]),
        \\        static_cast<T>(h1[0]), static_cast<T>(h1[1]), static_cast<T>(h1[2]), static_cast<T>(h1[3]));
        \\    } else {
        \\      const float sc = scale_of(uint(cscales[row * (D / G) + kd / G]), MODE);
        \\      const float4 f0 = float4(q0) * sc, f1 = float4(q1) * sc;
        \\      return metal::vec<T, 8>(
        \\        static_cast<T>(f0[0]), static_cast<T>(f0[1]), static_cast<T>(f0[2]), static_cast<T>(f0[3]),
        \\        static_cast<T>(f1[0]), static_cast<T>(f1[1]), static_cast<T>(f1[2]), static_cast<T>(f1[3]));
        \\    }
        \\  };
        \\  const auto u00 = ld_fp4(r0, kd0), u01 = ld_fp4(r1, kd0), u02 = ld_fp4(r2, kd0), u03 = ld_fp4(r3, kd0);
        \\  const auto u10 = (QS > 1) ? ld_fp4(r0, kd1) : z8;
        \\  const auto u11 = (QS > 1) ? ld_fp4(r1, kd1) : z8;
        \\  const auto u12 = (QS > 1) ? ld_fp4(r2, kd1) : z8;
        \\  const auto u13 = (QS > 1) ? ld_fp4(r3, kd1) : z8;
        \\
    else
        \\  const auto u00 = r0 >= 0 ? dsv41_ld8(comp + size_t(r0) * D + kd0) : z8;
        \\  const auto u01 = r1 >= 0 ? dsv41_ld8(comp + size_t(r1) * D + kd0) : z8;
        \\  const auto u02 = r2 >= 0 ? dsv41_ld8(comp + size_t(r2) * D + kd0) : z8;
        \\  const auto u03 = r3 >= 0 ? dsv41_ld8(comp + size_t(r3) * D + kd0) : z8;
        \\  const auto u10 = (QS > 1 && r0 >= 0) ? dsv41_ld8(comp + size_t(r0) * D + kd1) : z8;
        \\  const auto u11 = (QS > 1 && r1 >= 0) ? dsv41_ld8(comp + size_t(r1) * D + kd1) : z8;
        \\  const auto u12 = (QS > 1 && r2 >= 0) ? dsv41_ld8(comp + size_t(r2) * D + kd1) : z8;
        \\  const auto u13 = (QS > 1 && r3 >= 0) ? dsv41_ld8(comp + size_t(r3) * D + kd1) : z8;
        \\
    ) ++
        \\  do_qk_softmax(u00, u01, u02, u03, u10, u11, u12, u13, valid_mask);
        \\  do_pv(u00, u01, u02, u03, u10, u11, u12, u13);
        \\}
        \\
        \\if (sub == 0) rl[hh] = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        \\// Precompute inverse-RoPE (cos, -sin) once across the threadgroup into dead `sp`, bit-exact with per-SG trig
        \\// while dropping `cs_tbl`/`sn_tbl` register pressure (RD <= D <= 512, so RD/2 <= NT = 256 fits in 1 pass).
        \\if (EPI && RD > 0 && int(tid) < RD / 2) {
        \\  #pragma clang fp contract(off)
        \\  const float theta = float(meta[4] + l) * freqs[tid];
        \\  sp[tid] = metal::precise::cos(theta);
        \\  sp[256 + tid] = -metal::precise::sin(theta);
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (EPI) {
        \\  const bool sg_rope = (RD > 0) && (d0 + DS > D - RD);
        \\  const int out_stride = q_shape[0], out_off = l;
        \\  auto emit_epi = [&](int ks, const thread auto& acc) {
        \\    #pragma clang loop unroll(full)
        \\    for (int hs = 0; hs < 2; ++hs) {
        \\      const int row = int(nr0) + hs * 8;
        \\      const float inv = rl[row];
        \\      const int head = h0 + row;
        \\      float v[8];
        \\      #pragma clang loop unroll(full)
        \\      for (int j = 0; j < 4; ++j) {
        \\        v[j] = float(OT(acc[hs * 4 + j] * inv));
        \\        v[4 + j] = float(OT(acc[8 + hs * 4 + j] * inv));
        \\      }
        \\      if (sg_rope) {
        \\        #pragma clang fp contract(off)
        \\        #pragma clang loop unroll(full)
        \\        for (int p = 0; p < 4; ++p) {
        \\          const int c = d0 + ks * 32 + int(fcol) + p * 2;
        \\          if (c >= D - RD) {
        \\            const float x1 = v[p * 2], x2 = v[p * 2 + 1];
        \\            const int rp = (c - (D - RD)) / 2;
        \\            const float cs = sp[rp], sn = sp[256 + rp];
        \\            v[p * 2] = float(OT(x1 * cs - x2 * sn));
        \\            v[p * 2 + 1] = float(OT(x1 * sn + x2 * cs));
        \\          }
        \\        }
        \\      }
        \\      metal::vec<OT, 4> b0, b1;
        \\      if (QAT) {
        \\        float amax = 0.0f;
        \\        #pragma clang loop unroll(full)
        \\        for (int j = 0; j < 8; ++j) amax = metal::max(amax, metal::abs(v[j]));
        \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        \\        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(8)));
        \\        float sc, inv_sc;
        \\        dsv41_qat_scale0_pair(amax, sc, inv_sc);
        \\        b0 = dsv41_qat_round0_vec4<OT>(float4(v[0], v[1], v[2], v[3]), sc, inv_sc);
        \\        b1 = dsv41_qat_round0_vec4<OT>(float4(v[4], v[5], v[6], v[7]), sc, inv_sc);
        \\      } else {
        \\        b0 = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3]));
        \\        b1 = metal::vec<OT, 4>(OT(v[4]), OT(v[5]), OT(v[6]), OT(v[7]));
        \\      }
        \\      const int flat = head * D + d0 + ks * 32 + int(fcol);
        \\      const int rem = flat % GIN;
        \\      if ((GIN & 7) == 0 && (rem & 7) == 0 && rem + 8 <= GIN) {
        \\        device OT* dst = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        \\        *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]);
        \\      } else {
        \\        const int flat1 = flat + 4;
        \\        device OT* dst0 = out + (size_t(flat / GIN) * out_stride + out_off) * GIN + rem;
        \\        device OT* dst1 = out + (size_t(flat1 / GIN) * out_stride + out_off) * GIN + flat1 % GIN;
        \\        *(device metal::vec<OT, 4>*)dst0 = b0;
        \\        *(device metal::vec<OT, 4>*)dst1 = b1;
        \\      }
        \\    }
        \\  };
        \\  emit_epi(0, of0);
        \\  if (QS > 1) emit_epi(1, of1);
        \\} else {
        \\  auto emit_plain = [&](int ks, const thread auto& acc) {
        \\    #pragma clang loop unroll(full)
        \\    for (int hs = 0; hs < 2; ++hs) {
        \\      const int row = int(nr0) + hs * 8;
        \\      const float inv = rl[row];
        \\      const int head = h0 + row;
        \\      device OT* dst = out + (size_t(l) * H + head) * D + d0 + ks * 32 + int(fcol);
        \\      *(device metal::vec<OT, 8>*)dst = metal::vec<OT, 8>(
        \\        OT(acc[hs * 4 + 0] * inv), OT(acc[hs * 4 + 1] * inv),
        \\        OT(acc[hs * 4 + 2] * inv), OT(acc[hs * 4 + 3] * inv),
        \\        OT(acc[8 + hs * 4 + 0] * inv), OT(acc[8 + hs * 4 + 1] * inv),
        \\        OT(acc[8 + hs * 4 + 2] * inv), OT(acc[8 + hs * 4 + 3] * inv));
        \\    }
        \\  };
        \\  emit_plain(0, of0);
        \\  if (QS > 1) emit_plain(1, of1);
        \\}
    ;
}

pub const ATTN_NAX_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(false);
pub const ATTN_NAX_FP4_KT32_SOURCE: [:0]const u8 = attnNaxKt32Source(true);
var attn_nax_kt32_def = Def{ .name = "dsv41_attn_nax_kt32", .ins = &.{ "q", "keys", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_KT32_SOURCE, .header = ATTN_NAX_HEADER ++ VEC_LOAD_HEADER ++ ATTN_EPI_HEADER };
var attn_nax_fp4_kt32_def = Def{ .name = "dsv41_attn_nax_fp4_kt32", .ins = &.{ "q", "keys", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_NAX_FP4_KT32_SOURCE, .header = ATTN_NAX_HEADER ++ VEC_LOAD_HEADER ++ ATTN_EPI_HEADER ++ ATTN_NAX_FP4_PACK_HEADER };

const fused_hb = 16;
const fused_nsg = 8;
const fused_kt = 16;

/// Whether `attnFused` serves `h` heads of `d` channels.
pub fn attnFusedFits(h: usize, d: usize) bool {
    return h % fused_hb == 0 and d % (fused_nsg * 8) == 0;
}

/// Whether `attnFused`'s matrix-unit arm (`nax`) serves `h` heads of `d` channels here: the simdgroup slices are whole
/// 32-channel steps and the GPU has the units.
pub fn attnNaxFits(h: usize, d: usize) bool {
    return attnFusedFits(h, d) and d % (fused_nsg * 32) == 0 and nax_gate.verifyQmmNaxAvailable();
}

/// What attnOut does to the heads before `wo_a`, done by the kernel's store: the tail's inverse rotation at
/// `pos0 + row`, the fp8 round trip (`qat`), and the `[og, L, H * D / og]` layout.
pub const Epilogue = struct { freqs: A, rd: usize, pos0: usize, qat: bool, og: usize };

/// Whether the store can hold an `Epilogue` for `h` heads of `d` channels: fp8 groups of 32 lie inside a simdgroup's slice.
pub fn attnEpilogueFits(h: usize, d: usize, og: usize) bool {
    return attnFusedFits(h, d) and d % (fused_nsg * 32) == 0 and (h * d) % og == 0 and (h * d / og) % 32 == 0;
}

/// `attnWide` without the intermediates or the f16: `attnCore`'s heads `[L, H, D]` for `q` `[L, H, D]` (bf16)
/// against the window rows `keys_w` (query i sees rows (wp + i - window, wp + i]) and the compressed rows
/// `comp_rows` it picked (`topk` `[L, K]`), f32 throughout past the bf16 operands. With `epi` they leave as attnOut
/// takes them. `nax` runs both products on the matrix units (`attnNaxFits` must hold): the sums' order changes.
pub fn attnFused(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, comp_rows: A, topk: A, scale: f32, out_dt: mlx.mlx_dtype, epi: ?Epilogue, nax: bool) !A {
    const dt = mlx.mlx_array_dtype(q);
    const K = if (comp_rows.ctx != null) dim(topk, 1) else 0;
    const keys = try sc.astype(keys_w, dt);
    const comp = if (K > 0) try sc.astype(comp_rows, dt) else keys;
    const picks = if (K > 0) try sc.astype(topk, .int32) else sc_mod.none;
    return attnFusedLaunch(sc, if (nax and useKt32(q)) &attn_nax_kt32_def else if (nax) &attn_nax_def else &attn_fused_def, sink, q, keys, &.{comp}, wp, window, K, if (K > 0) dim(comp_rows, 0) else 0, picks, scale, out_dt, &.{}, epi);
}

pub fn dequantCompFp4(sc: *Scope, codes: A, scales: A, d: usize, group: usize, mode: qat_mod.Qat, dt: mlx.mlx_dtype) !A {
    if (mlx.getShape(codes).len != 2 or mlx.getShape(scales).len != 2 or
        mlx.mlx_array_dtype(codes) != .uint8 or mlx.mlx_array_dtype(scales) != .uint8 or mode == .fp8_ue8m0) return error.TensorShape;
    const nc = dim(codes, 0);
    if (nc == 0 or d == 0 or d > std.math.maxInt(c_int) or d % 32 != 0 or group == 0 or
        (group != 8 and group != 16 and group % 32 != 0) or d % group != 0 or
        dim(codes, 1) != d / 2 or dim(scales, 0) != nc or dim(scales, 1) != d / group) return error.TensorShape;
    const total = try std.math.mul(usize, nc, d / 32);
    if (total > std.math.maxInt(c_int)) return error.TensorShape;
    var comp_bf: [1]A = undefined;
    try launch(sc, &dequant_comp_fp4_def, &.{ codes, scales }, &.{.{ .shape = &.{ ci(nc), ci(d) }, .dt = dt }}, .{ total, 1, 1 }, .{ @min(total, 256), 1, 1 }, &.{
        .{ .name = "D", .v = ci(d) },
        .{ .name = "G", .v = ci(group) },
        .{ .name = "MODE", .v = qat_mod.packMode(mode) },
    }, &.{.{ .name = "T", .dt = dt }}, &comp_bf);
    return comp_bf[0];
}

fn useKt32(q: A) bool {
    const d = dim(q, 2);
    return mlx.mlx_array_dtype(q) == .bfloat16 and (d == 256 or d == 512);
}

/// `attnFused` with the picked rows read where the compressed store keeps them: `codes` `[rows, D / 2]` and
/// `scales` `[rows, D / group]` (`qat_mod.packFp4`'s form), `topk` the ids into them. Each row is decoded as
/// `qat_mod.unpackFp4` does, so the heads are the bytes `attnFused` gives for the unpacked rows.
pub fn attnFusedPacked(sc: *Scope, sink: A, q: A, keys_w: A, wp: usize, window: usize, codes: A, scales: A, mode: qat_mod.Qat, group: usize, topk: A, scale: f32, out_dt: mlx.mlx_dtype, epi: ?Epilogue, nax: bool) !A {
    const d = dim(q, 2);
    const nc = dim(codes, 0);
    const n = dim(topk, 1);
    const kt32 = nax and useKt32(q) and (group == 16 or group == 32);
    if (kt32 and dim(q, 0) > 16 and n > 0 and nc > 0 and nc <= 131072 and dim(q, 0) * n >= 4 * nc) {
        const table = try dequantCompFp4(sc, codes, scales, d, group, mode, .bfloat16);
        return attnFused(sc, sink, q, keys_w, wp, window, table, topk, scale, out_dt, epi, true);
    }
    const keys = try sc.astype(keys_w, mlx.mlx_array_dtype(q));
    const extra = [_]Tmpl{ .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) } };
    return attnFusedLaunch(sc, if (kt32) &attn_nax_fp4_kt32_def else if (nax) &attn_nax_fp4_def else &attn_fused_fp4_def, sink, q, keys, &.{ codes, scales }, wp, window, dim(topk, 1), dim(codes, 0), try sc.astype(topk, .int32), scale, out_dt, &extra, epi);
}

/// `comp`: the picked rows' arrays, as `def` takes them; `picks`: `topk` as int32, none without picks.
fn attnFusedLaunch(sc: *Scope, def: *Def, sink: A, q: A, keys: A, comp: []const A, wp: usize, window: usize, K: usize, nc: usize, picks: A, scale: f32, out_dt: mlx.mlx_dtype, extra: []const Tmpl, epi: ?Epilogue) !A {
    const L = dim(q, 0);
    const H = dim(q, 1);
    const D = dim(q, 2);
    const meta_v = [_]i32{ ci(wp), ci(window), ci(K), ci(nc), if (epi) |e| ci(e.pos0) else 0 };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    var ins: [9]A = undefined;
    ins[0] = q;
    ins[1] = keys;
    @memcpy(ins[2..][0..comp.len], comp);
    var n = 2 + comp.len;
    for ([_]A{ if (picks.ctx != null) picks else meta, sink, meta, try f32Const(sc, &.{scale}), if (epi) |e| e.freqs else try f32Const(sc, &.{0}) }) |a| {
        ins[n] = a;
        n += 1;
    }
    var tmpl: [10]Tmpl = undefined;
    const og = if (epi) |e| e.og else 1;
    const base = [_]Tmpl{
        .{ .name = "D", .v = ci(D) },
        .{ .name = "HB", .v = fused_hb },
        .{ .name = "NSG", .v = fused_nsg },
        .{ .name = "KT", .v = if (def == &attn_nax_kt32_def or def == &attn_nax_fp4_kt32_def) 32 else fused_kt },
        .{ .name = "EPI", .v = @intFromBool(epi != null) },
        .{ .name = "RD", .v = if (epi) |e| ci(e.rd) else 0 },
        .{ .name = "QAT", .v = if (epi) |e| @intFromBool(e.qat) else 0 },
        .{ .name = "GIN", .v = ci(H * D / og) },
    };
    @memcpy(tmpl[0..base.len], &base);
    @memcpy(tmpl[base.len..][0..extra.len], extra);
    var o: [1]A = undefined;
    const out_shape: [3]c_int = if (epi != null) .{ ci(og), ci(L), ci(H * D / og) } else .{ ci(L), ci(H), ci(D) };
    try launch(sc, def, ins[0..n], &.{.{ .shape = &out_shape, .dt = out_dt }}, .{ H / fused_hb * fused_nsg * 32, L, 1 }, .{ fused_nsg * 32, 1, 1 }, tmpl[0 .. base.len + extra.len], &.{ .{ .name = "T", .dt = mlx.mlx_array_dtype(q) }, .{ .name = "OT", .dt = out_dt } }, &o);
    return o[0];
}

/// How far the matrix-unit arm's heads may sit from the SIMD arm's in the load's trial, as a fraction of the peak: both
/// are within 1.3e-5 of the f32 truth.
pub const attn_nax_bar: f64 = 3e-5;

/// One trial of the matrix-unit arm against the SIMD kernel at the model's head shape, over the plain kernel in f32 and
/// the packed one with its epilogue store: false when a launch fails or the heads differ by more than `bar` of the peak
/// (the epilogue's fp8 rounding may flip a value by a quantum, so its bar is 5000 x `bar`).
pub fn attnNaxProbe(a: std.mem.Allocator, h: usize, d: usize, rd: usize, og: usize, bar: f64) bool {
    const had = mlx.errorPending();
    const ok = attnNaxTrial(a, h, d, rd, og, bar) catch false;
    if (!ok) mlx.dropLatchedErrorUnless(had);
    return ok;
}

fn maxRelDiff(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
        peak = @max(peak, @abs(w));
    }
    return worst / peak;
}

fn attnNaxTrial(a: std.mem.Allocator, h: usize, d: usize, rd: usize, og: usize, bar: f64) !bool {
    if (!attnNaxFits(h, d)) return false;
    const L = 32;
    const wp = 40;
    const K = 48;
    const nc = 40;
    const window = 128;
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const bf16 = mlx.mlx_dtype.bfloat16;
    const q = try randn(&sc, &.{ L, ci(h), ci(d) }, bf16, 0x4a1, 1.5);
    const keys = try randn(&sc, &.{ wp + L, ci(d) }, bf16, 0x4a2, 1.5);
    const comp = try randn(&sc, &.{ nc, ci(d) }, bf16, 0x4a3, 1.5);
    const sink = try randn(&sc, &.{ ci(h), 1 }, bf16, 0x4a4, 1.0);
    var picks: [L * K]i32 = undefined;
    for (&picks, 0..) |*v, i| v.* = if (i % 5 == 3) -1 else @intCast((i * 7) % nc);
    const topk = try sc.ints(&picks, &.{ L, K });
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
    const plain = [2][]const f32{
        try sc_mod.hostF32(try attnFused(&sc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, false)),
        try sc_mod.hostF32(try attnFused(&sc, sink, q, keys, wp, window, comp, topk, scale, .float32, null, true)),
    };
    if (!(maxRelDiff(plain[1], plain[0]) <= bar)) return false;
    if (rd == 0 or !attnEpilogueFits(h, d, og)) return true;
    const pk = try qat_mod.packFp4(&sc, comp, .fp4_e4m3, 16);
    var f: [64]f32 = undefined;
    if (rd > 2 * f.len) return false;
    qat_mod.invFreqs(f[0 .. rd / 2], rd, 65536, 160000, 16, 32, 1);
    const freqs = try sc.floats(f[0 .. rd / 2], &.{ci(rd / 2)});
    const epi: Epilogue = .{ .freqs = freqs, .rd = rd, .pos0 = 30720, .qat = true, .og = og };
    var packed_heads: [2][]const f32 = undefined;
    for (&packed_heads, [_]bool{ false, true }) |*out, nax| {
        const y = try attnFusedPacked(&sc, sink, q, keys, wp, window, pk.codes, pk.scales, .fp4_e4m3, 16, topk, scale, .bfloat16, epi, nax);
        out.* = try sc_mod.hostF32(try sc.astype(y, .float32));
    }
    return maxRelDiff(packed_heads[1], packed_heads[0]) <= bar * 5000;
}

// ── indexer ──────────────────────────────────────────────────────────────

/// The indexer's scores `[L, nb]`: sum over heads of weight * relu(q_h . k_n), a weight being its projection times
/// `wsc`, keys read in their cached dtype, -inf past the groups row l's query sees ((p0 + l + 1) / ratio).
/// meta = {p0, ratio}.
const IDX_SCORE_FIRST =
    \\const int n = thread_position_in_grid.x, l = thread_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, tgn = threads_per_threadgroup.x;
;

const IDX_SCORE_SECOND =
    \\threadgroup float qs[IH * IHD];
    \\for (uint k = tid; k < IH * IHD; k += tgn) qs[k] = float(q[l * IH * IHD + k]);
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (n >= nb) return;
    \\float dots[IH];
    \\for (int h = 0; h < IH; ++h) dots[h] = 0.0f;
;

const IDX_SCORE_DOT =
    \\for (int j = 0; j < IHD; ++j) {
    \\  const float kv = KEY(j);
    \\  for (int h = 0; h < IH; ++h) dots[h] += qs[h * IHD + j] * kv;
    \\}
    \\float s = 0.0f;
    \\for (int h = 0; h < IH; ++h) s += (float(w[l * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
;

/// `IDX_SCORE_SECOND` with q in four-wide rows, for `IDX_SCORE_DOT4`.
const IDX_SCORE_SECOND4 =
    \\threadgroup float4 qs[IH * IHD / 4];
    \\for (uint k = tid; k < IH * IHD / 4; k += tgn) {
    \\  const device float* qp = q + size_t(l) * IH * IHD + 4 * k;
    \\  qs[k] = float4(qp[0], qp[1], qp[2], qp[3]);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (n >= nb) return;
    \\float dots[IH];
    \\for (int h = 0; h < IH; ++h) dots[h] = 0.0f;
;

/// `IDX_SCORE_DOT` reading four channels of q a threadgroup load: each head still adds channel j, j + 1, j + 2, j + 3 in
/// that order, so the scores keep their bits.
const IDX_SCORE_DOT4 =
    \\for (int j = 0; j < IHD; j += 4) {
    \\  const float k0 = KEY(j), k1 = KEY(j + 1), k2 = KEY(j + 2), k3 = KEY(j + 3);
    \\  for (int h = 0; h < IH; ++h) {
    \\    const float4 qv = qs[(h * IHD + j) / 4];
    \\    dots[h] += qv.x * k0;
    \\    dots[h] += qv.y * k1;
    \\    dots[h] += qv.z * k2;
    \\    dots[h] += qv.w * k3;
    \\  }
    \\}
    \\float s = 0.0f;
    \\for (int h = 0; h < IH; ++h) s += (float(w[l * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
;

const IDX_SCORE_TAIL =
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
;

const IDX_SCORE_LAST = IDX_SCORE_DOT ++ IDX_SCORE_TAIL;

const IDX_SCORE_SOURCE: [:0]const u8 = IDX_SCORE_FIRST ++
    \\const int nb = keys_shape[0];
    \\
++ IDX_SCORE_SECOND ++
    \\const device KT* kr = keys + size_t(n) * IHD;
    \\#define KEY(j) float(kr[j])
    \\
++ IDX_SCORE_LAST;

/// The same scores from packed index keys (`codes` `[nb, IHD / 2]`, `scales` `[nb, IHD / G]`, `qat_mod.packFp4`'s
/// form), each key value decoded as `qat_mod.unpackFp4` does, so no unpacked copy of the keys exists.
const IDX_SCORE_PACKED_SOURCE: [:0]const u8 = IDX_SCORE_FIRST ++
    \\const int nb = codes_shape[0];
    \\
++ IDX_SCORE_SECOND4 ++
    \\const auto kc = codes + size_t(n) * (IHD / 2);
    \\const auto ks = scales + size_t(n) * (IHD / G);
    \\#define KEY(j) dsv41_fp4_at(kc, ks, j, G, MODE)
    \\
++ IDX_SCORE_DOT4 ++ IDX_SCORE_TAIL;

/// The packed scores of candidate blocks only: score c of row l is key `blocks[l, c / BS] * BS + c % BS` (`blocks`
/// `[L, KB]` int32, ascending, < 0 = none), -inf for no block or a key the query cannot see. A key scores the bits it
/// does in `IDX_SCORE_PACKED_SOURCE`.
const IDX_GATHER_SOURCE: [:0]const u8 = IDX_SCORE_FIRST ++
    \\const int nb = blocks_shape[1] * BS;
    \\
++ IDX_SCORE_SECOND4 ++
    \\const int blk = blocks[l * blocks_shape[1] + n / BS];
    \\const int key = blk * BS + n % BS;
    \\if (blk < 0 || key >= (meta[0] + l + 1) / meta[1]) {
    \\  scores[size_t(l) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const auto kc = codes + size_t(key) * (IHD / 2);
    \\const auto ks = scales + size_t(key) * (IHD / G);
    \\#define KEY(j) dsv41_fp4_at(kc, ks, j, G, MODE)
    \\
++ IDX_SCORE_DOT4 ++
    \\scores[size_t(l) * nb + n] = s;
;

/// Key ids of the picks `pos` (`[L, K]` positions into a gathered score row) of `blocks`; ids of no block are past any query.
const CAND_KEYS_SOURCE =
    \\const int j = thread_position_in_grid.x, l = thread_position_in_grid.y;
    \\const int k = pos_shape[1];
    \\if (j >= k) return;
    \\const int p = pos[l * k + j];
    \\const int blk = blocks[l * blocks_shape[1] + p / BS];
    \\out[l * k + j] = blk < 0 ? 0x7fffffff : blk * BS + p % BS;
;

const IDX_PACKED_HEADER: [:0]const u8 = qat_mod.PACK_HEADER ++
    \\template <typename C, typename S>
    \\inline float dsv41_fp4_at(C codes, S scales, int j, int G, int MODE) {
    \\  const uint byte = uint(codes[j / 2]);
    \\  const uint code = (j & 1) ? byte >> 4 : byte & 15u;
    \\  const float v = E2M1[code & 7u] * scale_of(uint(scales[j / G]), MODE);
    \\  return (code & 8u) ? -v : v;
    \\}
;

/// `IDX_SCORE_SOURCE` for a wide block: one threadgroup a (query, KT-key tile), its four simdgroups each KT/4 keys x
/// every head on 8x8 matrix ops over the keys staged in threadgroup memory; a head tile is relu'd, weighted and
/// summed as it completes, so no [L, IH, nb] scratch. A tile the query cannot see is -inf without the work. `q`
/// arrives in the keys' dtype, so the cast is exact. meta = {p0, ratio, key offset}: `keys` may be a slice of a longer
/// key list starting at that offset.
const IDX_TILE_SOURCE =
    \\const int l = threadgroup_position_in_grid.y, n0 = threadgroup_position_in_grid.x * KT;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int nb = keys_shape[0];
    \\const int seen = (meta[0] + l + 1) / meta[1] - meta[2];
    \\const int end = metal::min(nb, n0 + KT);
    \\if (n0 >= seen) {
    \\  for (int n = n0 + int(tid); n < end; n += 128) scores[size_t(l) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\constexpr int RT = IH / 8, CT = KT / 32, C4 = IHD / 4;
    \\using T4 = metal::vec<T, 4>;
    \\threadgroup T kt[KT * IHD];
    \\threadgroup float wt[IH], red[4][64];
    \\for (uint i = tid; i < KT * C4; i += 128) {
    \\  const int n = n0 + int(i / C4);
    \\  ((threadgroup T4*)kt)[i] = n < nb ? ((const device T4*)keys)[size_t(n) * C4 + i % C4] : T4(0);
    \\}
    \\if (tid < IH) wt[tid] = float(w[size_t(l) * IH + tid]) * wsc[0];
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const device T* qr = q + size_t(l) * IH * IHD;
    \\const threadgroup T* kr = kt + sg * (KT / 4) * IHD;
    \\metal::simdgroup_matrix<float, 8, 8> acc[RT][CT];
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CT; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\for (int d = 0; d < IHD; d += 8) {
    \\  metal::simdgroup_matrix<T, 8, 8> a[RT], b[CT];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r) metal::simdgroup_load(a[r], qr + r * 8 * IHD + d, IHD);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CT; ++c) metal::simdgroup_load(b[c], kr + c * 8 * IHD + d, IHD, metal::ulong2(0, 0), true);
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < RT; ++r)
    \\    #pragma clang loop unroll(full)
    \\    for (int c = 0; c < CT; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
    \\}
    \\// A finished tile's rows are heads: relu, weight and sum them through this simdgroup's scratch.
    \\// Threadgroup barriers: on M1 a simdgroup barrier let lanes read the scratch before the store landed.
    \\const int col = lane & 7, row = (lane >> 3) * 2;
    \\float s[CT];
    \\#pragma clang loop unroll(full)
    \\for (int c = 0; c < CT; ++c) s[c] = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int r = 0; r < RT; ++r)
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < CT; ++c) {
    \\    metal::simdgroup_store(acc[r][c], red[sg], 8);
    \\    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\    float p = metal::max(red[sg][row * 8 + col], 0.0f) * wt[r * 8 + row] + metal::max(red[sg][(row + 1) * 8 + col], 0.0f) * wt[r * 8 + row + 1];
    \\    p += metal::simd_shuffle_xor(p, 8);
    \\    p += metal::simd_shuffle_xor(p, 16);
    \\    s[c] += p;
    \\    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  }
    \\if (lane < 8)
    \\  for (int c = 0; c < CT; ++c) {
    \\    const int n = n0 + int(sg) * (KT / 4) + c * 8 + col;
    \\    if (n < nb) scores[size_t(l) * nb + n] = n < seen ? s[c] : -INFINITY;
    \\  }
;

var idx_score_def = Def{ .name = "dsv41_index_scores", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SCORE_SOURCE };
var idx_packed_def = Def{ .name = "dsv41_index_scores_fp4", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_SCORE_PACKED_SOURCE, .header = IDX_PACKED_HEADER };
var idx_tile_def = Def{ .name = "dsv41_index_tile", .ins = &.{ "q", "keys", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_TILE_SOURCE };
var idx_gather_def = Def{ .name = "dsv41_index_scores_gather", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_GATHER_SOURCE, .header = IDX_PACKED_HEADER };
var cand_keys_def = Def{ .name = "dsv41_cand_keys", .ins = &.{ "pos", "blocks" }, .outs = &.{"out"}, .source = CAND_KEYS_SOURCE };

/// Keys one threadgroup of `indexScoresTile` scores for keys of `dt`: a slice scored at an offset must start on one.
pub fn indexKeyTile(dt: mlx.mlx_dtype) usize {
    return if (dt == .float32) 32 else 64;
}

/// Whether `indexScoresTile` serves `ih` heads of `ihd` channels (the matrix tiles need multiples of 8).
pub fn indexTileFits(ih: usize, ihd: usize, nb: usize) bool {
    return nb > 0 and ih % 8 == 0 and ih <= 128 and ihd % 8 == 0 and ihd % 4 == 0;
}

/// Scores `[L, nb]` of `q` `[L, IH, IHD]` (f32) against `keys` `[nb, IHD]`, one thread a key: the decode arm.
pub fn indexScores(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(sc, &idx_score_def, &.{ q, keys, w, meta, try f32Const(sc, &.{wscale}) }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(dim(q, 1)) }, .{ .name = "IHD", .v = ci(dim(q, 2)) },
    }, &.{.{ .name = "KT", .dt = mlx.mlx_array_dtype(keys) }}, &o);
    return o[0];
}

/// `indexScores` over packed keys (`codes`, `scales`: `packFp4`'s form of `mode` and `group`), the bits of the unpacked
/// keys' scores.
pub fn indexScoresPacked(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize) !A {
    const L = dim(q, 0);
    const nb = dim(codes, 0);
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(sc, &idx_packed_def, &.{ q, codes, scales, w, meta, try f32Const(sc, &.{wscale}) }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(dim(q, 1)) }, .{ .name = "IHD", .v = ci(dim(codes, 1) * 2) }, .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) },
    }, &.{}, &o);
    return o[0];
}

/// `indexScoresPacked` over the keys of `blocks` (`[L, KB]` int32 block ids of `bs` keys, ascending, < 0 = none) only:
/// `[L, KB * bs]`, column c the key `blocks[l, c / bs] * bs + c % bs`, each the bits the whole scan gives that key.
pub fn indexScoresGather(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize, blocks: A, bs: usize) !A {
    const L = dim(q, 0);
    const nc = dim(blocks, 1) * bs;
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    const tg: usize = 256;
    var o: [1]A = undefined;
    try launch(sc, &idx_gather_def, &.{ q, codes, scales, w, meta, try f32Const(sc, &.{wscale}), blocks }, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ (nc + tg - 1) / tg * tg, L, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(dim(q, 1)) }, .{ .name = "IHD", .v = ci(dim(codes, 1) * 2) }, .{ .name = "G", .v = ci(group) }, .{ .name = "MODE", .v = qat_mod.packMode(mode) }, .{ .name = "BS", .v = ci(bs) },
    }, &.{}, &o);
    return o[0];
}

/// The key ids of `pos` (`[L, K]` int32 columns of `indexScoresGather`'s scores): a block id of none maps to past any query.
pub fn candidateKeys(sc: *Scope, pos: A, blocks: A, bs: usize) !A {
    var o: [1]A = undefined;
    try launch(sc, &cand_keys_def, &.{ pos, blocks }, &.{.{ .shape = mlx.getShape(pos), .dt = .int32 }}, .{ (dim(pos, 1) + 255) / 256 * 256, dim(pos, 0), 1 }, .{ 256, 1, 1 }, &.{.{ .name = "BS", .v = ci(bs) }}, &.{}, &o);
    return o[0];
}

/// The packed scan's `q` for the matrix units: per (row, head) the values are n * 2^(e - e0) with n an integer of at most
/// 16 (FP4 q: at most 12), e the exponent of the group of 32 channels and e0 the head's largest, written as half in the
/// order the key fragments pair them (`dsv41_index_scores_nax`); `pq` is 2^e0. `sqr[l]` is the widest spread of e across
/// a head's groups, or 1000 when a group is not of that form (no FP4 grid, a range the products cannot hold) or a head
/// weight is out of the range its products stay normal in: such a row scores on the scalar loop.
const IDX_NAX_PREP_SOURCE =
    \\const int l = threadgroup_position_in_grid.x;
    \\const uint t = thread_index_in_threadgroup;
    \\const int h = int(t) / 4, g = int(t) % 4;
    \\threadgroup int emax[128], emin[128], bad[128], wbad[32], hs[32];
    \\const auto qp = q + (size_t(l) * 32 + h) * 128 + g * 32;
    \\float amax = 0.0f;
    \\for (int j = 0; j < 32; ++j) amax = metal::max(amax, metal::abs(qp[j]));
    \\int flag = (amax >= 0.0f && !metal::isinf(amax)) ? 0 : 1;
    \\const uint eb = (as_type<uint>(amax) >> 23) & 255u;
    \\const int ex = amax > 0.0f ? int(eb) - 127 : 0;
    \\const int eq = ex - 3;
    \\if (amax > 0.0f && (eb == 0u || eb == 255u || eq < -40 || eq > 40)) flag = 1;
    \\const float up = as_type<float>(uint(metal::clamp(130 - ex, 1, 254)) << 23);
    \\for (int j = 0; j < 32; ++j) {
    \\  const float v = qp[j] * up;
    \\  if (!(v == metal::rint(v)) || metal::abs(v) > 16.0f) flag = 1;
    \\}
    \\emax[t] = amax > 0.0f ? eq : -1000;
    \\emin[t] = amax > 0.0f ? eq : 1000;
    \\bad[t] = flag;
    \\if (t < 32) {
    \\  const float aw = metal::abs(float(w[size_t(l) * 32 + t]) * wsc[0]);
    \\  wbad[t] = (aw != 0.0f && !(aw >= as_type<float>(67u << 23) && aw <= as_type<float>(187u << 23))) ? 1 : 0;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\int mx = -1000, mn = 1000;
    \\for (int k = 0; k < 4; ++k) { mx = metal::max(mx, emax[h * 4 + k]); mn = metal::min(mn, emin[h * 4 + k]); }
    \\const int e0 = mx < mn ? 0 : mx;
    \\const float fold = amax > 0.0f ? as_type<float>(uint(metal::clamp(127 + eq - e0, 1, 254)) << 23) : 0.0f;
    \\for (int j = 0; j < 32; ++j)
    \\  qa[((size_t(l) * 32 + h) * 4 + g) * 32 + (j >> 2) + 8 * (j & 3)] = half(qp[j] * up * fold);
    \\if (g == 0) {
    \\  pq[size_t(l) * 32 + h] = as_type<float>(uint(e0 + 127) << 23);
    \\  hs[h] = mx < mn ? 0 : mx - mn;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (t == 0) {
    \\  int s = 0, b = 0;
    \\  for (int k = 0; k < 32; ++k) { s = metal::max(s, hs[k]); b |= wbad[k]; }
    \\  for (int k = 0; k < 128; ++k) b |= bad[k];
    \\  sqr[l] = b ? 1000 : s;
    \\}
;

/// `dsv41_index_scores_fp4`'s loop for one key of one row, `q` read in place: the keys the matrix form cannot hold.
const IDX_NAX_HEADER = IDX_PACKED_HEADER ++
    \\template <typename Q, typename C, typename S, typename W, typename WS>
    \\inline float dsv41_idx_scalar(Q qf, C codes, S scales, W w, WS wsc, int l, int key) {
    \\  const auto qr = qf + size_t(l) * 32 * 128;
    \\  const auto kc = codes + size_t(key) * 64;
    \\  const auto ks = scales + size_t(key) * 4;
    \\  float dots[32];
    \\  for (int h = 0; h < 32; ++h) dots[h] = 0.0f;
    \\  for (int j = 0; j < 128; j += 4) {
    \\    const float k0 = dsv41_fp4_at(kc, ks, j, 32, 1), k1 = dsv41_fp4_at(kc, ks, j + 1, 32, 1), k2 = dsv41_fp4_at(kc, ks, j + 2, 32, 1), k3 = dsv41_fp4_at(kc, ks, j + 3, 32, 1);
    \\    for (int h = 0; h < 32; ++h) {
    \\      const auto qp = qr + h * 128 + j;
    \\      const float4 qv = float4(qp[0], qp[1], qp[2], qp[3]);
    \\      dots[h] += qv.x * k0;
    \\      dots[h] += qv.y * k1;
    \\      dots[h] += qv.z * k2;
    \\      dots[h] += qv.w * k3;
    \\    }
    \\  }
    \\  float s = 0.0f;
    \\  for (int h = 0; h < 32; ++h) s += (float(w[l * 32 + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
    \\  return s;
    \\}
    \\
;

/// The packed scan on the matrix units, byte-identical to `dsv41_index_scores_fp4`. q and a key are, per group of 32
/// channels, an integer n (|n| <= 16 for q, <= 12 for keys: the doubled E2M1 code) times a power of two. Scaling each
/// group to its head's (q) or key's (key) largest, a head's dot is the sum of 128 products n * n' * 2^-d of integers
/// and a shift d of at most `sq` + the key's span: exact in half operands with f32 accumulation (products of at most
/// 9 bits, 128 of them, in units of 2^-9: at most 128 * 192 * 2^9 < 2^24) whatever the order of summing, so it is the
/// scalar loop's dot, and 2^(e0 + ek0) times it is exact too. The head sum then runs in the scalar kernel's order, on
/// the same products: a power of two moved from the dot to the head's weight leaves each product's value alone.
/// A key outside the span of 9 (or a scale byte out of range) takes the scalar loop.
///
/// A simdgroup holds one row's q fragments (heads 0-15 and 16-31, 4 groups of 32 channels, K ordered so a lane's four
/// K are four adjacent channels) and scores 32 keys a step as two 16-key units: the lane decodes its B fragment straight
/// from the codes. RB rows a threadgroup, SPR simdgroups a row, each taking 32-key steps SPR apart, IT steps a group.
/// The result for a column n is `-inf` past what its row sees. GATHER: columns are the keys of `blocks` (BS a block).
const IDX_NAX_COMMON =
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int l0 = threadgroup_position_in_grid.y * RB;
    \\const int L = qf_shape[0];
    \\threadgroup uint lut[256];
    \\threadgroup float wt[RB * 32], wtp[RB * SPR * 32];
    \\threadgroup float4 scr[RB * SPR * 256];
    \\for (uint i = tid; i < 256u; i += RB * SPR * 32) {
    \\  uint e[2];
    \\  for (uint hf = 0; hf < 2; ++hf) {
    \\    const uint nib = hf ? (i >> 4) : (i & 15u), mag = nib & 7u;
    \\    const uint x2 = mag < 4u ? mag : (2u + (mag & 1u)) << ((mag >> 1) - 1u);
    \\    e[hf] = uint(as_type<ushort>((nib & 8u) ? -half(x2) : half(x2)));
    \\  }
    \\  lut[i] = e[0] | (e[1] << 16);
    \\}
    \\for (uint i = tid; i < uint(RB * 32); i += RB * SPR * 32) {
    \\  const int ll = l0 + int(i) / 32;
    \\  wt[i] = ll < L ? float(w[size_t(ll) * 32 + i % 32]) * wsc[0] : 0.0f;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int rs = int(sg) / SPR, ks = int(sg) % SPR, l = l0 + rs;
    \\if (l >= L) return;
    \\const short r0 = dsv41_nax_r(lane, 0), cb = dsv41_nax_c(lane, 0);
    \\half a[4][2][16];
    \\#pragma clang loop unroll(full)
    \\for (int g = 0; g < 4; ++g)
    \\  #pragma clang loop unroll(full)
    \\  for (int hh = 0; hh < 2; ++hh)
    \\    #pragma clang loop unroll(full)
    \\    for (int i = 0; i < 16; ++i) a[g][hh][i] = qa[((size_t(l) * 32 + hh * 16 + dsv41_nax_r(lane, i % 8)) * 4 + g) * 32 + (i / 8) * 16 + dsv41_nax_c(lane, i % 8)];
    \\wtp[sg * 32 + lane] = wt[rs * 32 + lane] * pq[size_t(l) * 32 + lane];
    \\metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\const int sq = sqr[l];
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\threadgroup float4* sc4 = scr + sg * 256;
    \\threadgroup float* sc = (threadgroup float*)sc4;
    \\const threadgroup float* wr = wtp + sg * 32;
    \\const int tile0 = threadgroup_position_in_grid.x * (SPR * IT * 32);
    \\for (int it = 0; it < IT; ++it) {
    \\  const int n0 = tile0 + (it * SPR + ks) * 32;
    \\  if (n0 >= NC) break;
    \\  const int n = n0 + int(lane);
    \\  int mykey;
    \\  bool myvis;
    \\  COLUMN(n, myvis, mykey)
    \\  if (!simd_any(myvis)) {
    \\    if (n < NC) scores[size_t(l) * NC + n] = -INFINITY;
    \\    continue;
    \\  }
    \\  uint bg[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 4; ++g) bg[g] = uint(scales[size_t(mykey) * 4 + g]);
    \\  const uint bmin = metal::min(metal::min(bg[0], bg[1]), metal::min(bg[2], bg[3]));
    \\  const uint bmax = metal::max(metal::max(bg[0], bg[1]), metal::max(bg[2], bg[3]));
    \\  const bool slow = sq + int(bmax - bmin) > 9 || bmin < 88u || bmax > 168u;
    \\  const float kscale = as_type<float>((bmax - 1u) << 23);
    \\  uint hs[4];
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 4; ++g) hs[g] = (15u - metal::min(bmax - bg[g], 14u)) << 10;
    \\  const uint ps0 = hs[0] | (hs[1] << 16), ps1 = hs[2] | (hs[3] << 16);
    \\  for (int u = 0; u < 2; ++u) {
    \\    int key[4];
    \\    float kj[4];
    \\    half2 sv[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      const ushort col = ushort(16 * u + cb + j);
    \\      key[j] = metal::simd_shuffle(mykey, col);
    \\      kj[j] = metal::simd_shuffle(kscale, col);
    \\      const uint s0 = metal::simd_shuffle(ps0, col), s1 = metal::simd_shuffle(ps1, col);
    \\      sv[j][0] = half2(as_type<half>(ushort(s0 & 0xffffu)));
    \\      sv[j][1] = half2(as_type<half>(ushort(s0 >> 16)));
    \\      sv[j][2] = half2(as_type<half>(ushort(s1 & 0xffffu)));
    \\      sv[j][3] = half2(as_type<half>(ushort(s1 >> 16)));
    \\    }
    \\    half b[4][16];
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j)
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) {
    \\        const auto cp = codes + size_t(key[j]) * 64 + g * 16 + 2 * r0;
    \\        const half2 h0 = as_type<half2>(lut[uint(cp[0])]) * sv[j][g], h1 = as_type<half2>(lut[uint(cp[1])]) * sv[j][g];
    \\        b[g][j] = h0.x;
    \\        b[g][j + 4] = h0.y;
    \\        b[g][j + 8] = h1.x;
    \\        b[g][j + 12] = h1.y;
    \\      }
    \\    float c[2][8];
    \\    #pragma clang loop unroll(full)
    \\    for (int hh = 0; hh < 2; ++hh) {
    \\      #pragma clang loop unroll(full)
    \\      for (int i = 0; i < 8; ++i) c[hh][i] = 0.0f;
    \\      #pragma clang loop unroll(full)
    \\      for (int g = 0; g < 4; ++g) dsv41_nax_mma<16, 32>(c[hh], a[g][hh], b[g]);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (int rr = 0; rr < 4; ++rr)
    \\      sc4[(r0 + 8 * rr) * 8 + u * 4 + (cb >> 2)] = float4(
    \\        metal::max(c[rr >> 1][(rr & 1) * 4] * kj[0], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 1] * kj[1], 0.0f),
    \\        metal::max(c[rr >> 1][(rr & 1) * 4 + 2] * kj[2], 0.0f), metal::max(c[rr >> 1][(rr & 1) * 4 + 3] * kj[3], 0.0f));
    \\  }
    \\  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float s = 0.0f;
    \\  for (int h = 0; h < 32; ++h) s += wr[h] * sc[h * 32 + lane];
    \\  float res = -INFINITY;
    \\  if (myvis) res = slow ? dsv41_idx_scalar(qf, codes, scales, w, wsc, l, mykey) : s;
    \\  if (n < NC) scores[size_t(l) * NC + n] = res;
    \\  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;

const IDX_NAX_SOURCE: [:0]const u8 =
    \\const int NC = codes_shape[0];
    \\#define COLUMN(n, vis, key) { vis = (n) < NC && (n) < seen; key = metal::min((n), NC - 1); }
    \\
++ IDX_NAX_COMMON;

const IDX_NAX_GATHER_SOURCE: [:0]const u8 =
    \\const int NC = blocks_shape[1] * BS;
    \\#define COLUMN(n, vis, key) { const int blk = (n) < NC ? blocks[size_t(l) * blocks_shape[1] + (n) / BS] : -1; key = blk >= 0 ? blk * BS + (n) % BS : 0; vis = blk >= 0 && key < seen; }
    \\
++ IDX_NAX_COMMON;

var idx_nax_prep_def = Def{ .name = "dsv41_index_qprep", .ins = &.{ "q", "w", "wsc" }, .outs = &.{ "qa", "pq", "sqr" }, .source = IDX_NAX_PREP_SOURCE };
pub const IDX_NAX_WIDE_SOURCE: [:0]const u8 =
    \\using B4 = metal::vec<bfloat, 4>;
    \\constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = codes_shape[0];
    \\const int l0 = int(threadgroup_position_in_grid.y) * RB;
    \\const int l_max = metal::min(l0 + RB - 1, L - 1);
    \\const int it_n = meta[3];
    \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
    \\const int max_seen = (meta[0] + l_max + 1) / meta[1] - meta[2];
    \\if (tile0 >= max_seen) {
    \\  const int end = metal::min(nb, tile0 + it_n * KN);
    \\  for (int rr = l0; rr <= l_max; ++rr)
    \\    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\  return;
    \\}
    \\const short fm = dsv41_nax_r(lane, 0), fn = dsv41_nax_c(lane, 0);
    \\const float sc = wsc[0];
    \\int lr[R_PER_SG], seen[R_PER_SG];
    \\float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
    \\#pragma clang loop unroll(full)
    \\for (int rr = 0; rr < R_PER_SG; ++rr) {
    \\  lr[rr] = l0 + int(sg) + rr * 8;
    \\  if (lr[rr] < L) {
    \\    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1] - meta[2];
    \\    const size_t wb = size_t(lr[rr]) * 32;
    \\    w0[rr] = float(w[wb + fm]) * sc;
    \\    w1[rr] = float(w[wb + fm + 8]) * sc;
    \\    w2[rr] = float(w[wb + fm + 16]) * sc;
    \\    w3[rr] = float(w[wb + fm + 24]) * sc;
    \\  } else {
    \\    seen[rr] = 0;
    \\    w0[rr] = 0.0f; w1[rr] = 0.0f; w2[rr] = 0.0f; w3[rr] = 0.0f;
    \\  }
    \\}
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\alignas(16) threadgroup bfloat kt[2][KN * KSTR];
    \\const int k_local = int(tid) >> 3;
    \\const int c_sub = int(tid) & 7;
    \\const int g_sc = c_sub >> 1;
    \\auto load_raw = [&](int n0, thread uint& pk0, thread uint& pk1, thread uint& sb) {
    \\  const int kn = n0 + k_local;
    \\  if (kn < nb) {
    \\    const auto cp = codes + size_t(kn) * 64 + c_sub * 8;
    \\    pk0 = dsv41_ld_u32(cp);
    \\    pk1 = dsv41_ld_u32(cp + 4);
    \\    sb = uint(scales[size_t(kn) * 4 + g_sc]);
    \\  } else {
    \\    pk0 = 0u; pk1 = 0u; sb = 127u;
    \\  }
    \\};
    \\auto store_kt = [&](int buf, uint pk0, uint pk1, uint sb) {
    \\  threadgroup B4* dst = (threadgroup B4*)(kt[buf] + k_local * KSTR + c_sub * 16);
    \\  const float kf = as_type<float>(clamp(sb, 1u, 254u) << 23);
    \\  dst[0] = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf);
    \\  dst[1] = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf);
    \\  dst[2] = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf);
    \\  dst[3] = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf);
    \\};
    \\uint npk0 = 0u, npk1 = 0u, nsb = 127u;
    \\if (tile0 < nb) {
    \\  load_raw(tile0, npk0, npk1, nsb);
    \\  store_kt(0, npk0, npk1, nsb);
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + it * KN;
    \\  if (n0 >= nb) break;
    \\  if (n0 >= max_seen) {
    \\    const int end = metal::min(nb, tile0 + it_n * KN);
    \\    for (int rr = l0; rr <= l_max; ++rr)
    \\      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    \\    break;
    \\  }
    \\  const int buf = it & 1;
    \\  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
    \\  if (has_next) load_raw(n0 + KN, npk0, npk1, nsb);
    \\  auto kt_t = metal::tensor(kt[buf], metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, KSTR});
    \\  auto k0 = kt_t.template slice<128, 32>(0, 0);
    \\  #pragma clang loop unroll(full)
    \\  for (int rr = 0; rr < R_PER_SG; ++rr) {
    \\    const int l = lr[rr];
    \\    if (l < L) {
    \\      if (n0 >= seen[rr]) {
    \\        const int n = n0 + int(lane);
    \\        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
    \\      } else {
    \\        auto qt_t = metal::tensor((device bfloat*)(q + size_t(l) * 32 * 128), metal::dextents<int, 2>{128, 32}, metal::array<int, 2>{1, 128});
    \\        auto q0 = qt_t.template slice<128, 32>(0, 0);
    \\        auto c = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
    \\        qk_op.run(q0, k0, c);
    \\        #pragma clang loop unroll(full)
    \\        for (int u = 0; u < 2; ++u) {
    \\          float4 sv;
    \\          #pragma clang loop unroll(full)
    \\          for (int j = 0; j < 4; ++j) {
    \\            float acc = metal::max(c[u * 8 + j], 0.0f) * w0[rr]
    \\                      + metal::max(c[u * 8 + 4 + j], 0.0f) * w1[rr]
    \\                      + metal::max(c[16 + u * 8 + j], 0.0f) * w2[rr]
    \\                      + metal::max(c[16 + u * 8 + 4 + j], 0.0f) * w3[rr];
    \\            acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\            acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\            acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\            sv[j] = acc;
    \\          }
    \\          if (fm == 0) {
    \\            const int base_n = n0 + u * 16 + int(fn);
    \\            const size_t out_off = size_t(l) * nb + base_n;
    \\            if (base_n + 4 <= seen[rr] && base_n + 4 <= nb && (out_off & 3u) == 0u) {
    \\              *(device float4*)(scores + out_off) = sv;
    \\            } else {
    \\              #pragma clang loop unroll(full)
    \\              for (int j = 0; j < 4; ++j) {
    \\                const int n = base_n + j;
    \\                if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv[j] : -INFINITY;
    \\              }
    \\            }
    \\          }
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (has_next) store_kt(buf ^ 1, npk0, npk1, nsb);
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\}
;

/// Each of eight independent simdgroups scores one query row against its gathered FP4 keys.
pub const IDX_NAX_WIDE_GATHER_SOURCE: [:0]const u8 =
    \\using B4 = metal::vec<bfloat, 4>;
    \\using B8 = metal::vec<bfloat, 8>;
    \\constexpr int KN = 32;
    \\const uint sg = simdgroup_index_in_threadgroup;
    \\const ushort lane = thread_index_in_simdgroup;
    \\const int L = q_shape[0], nb = codes_shape[0], KB = blocks_shape[1], NC = KB * BS;
    \\const int l = int(threadgroup_position_in_grid.y) * 8 + int(sg);
    \\if (l >= L) return;
    \\const int seen = (meta[0] + l + 1) / meta[1];
    \\const int it_n = meta[2];
    \\const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
    \\const short fm = dsv41_nax_r(lane, 0), fn = dsv41_nax_c(lane, 0);
    \\const short fcol = short(fn * 2);
    \\const float sc_w = wsc[0];
    \\const size_t wb = size_t(l) * 32;
    \\const float w0 = float(w[wb + fm]) * sc_w;
    \\const float w1 = float(w[wb + fm + 8]) * sc_w;
    \\const float w2 = float(w[wb + fm + 16]) * sc_w;
    \\const float w3 = float(w[wb + fm + 24]) * sc_w;
    \\const device bfloat* qr = q + size_t(l) * 32 * 128 + int(fcol);
    \\const device bfloat* qh0 = qr + size_t(fm) * 128;
    \\const device bfloat* qh1 = qr + size_t(fm + 8) * 128;
    \\const device bfloat* qh2 = qr + size_t(fm + 16) * 128;
    \\const device bfloat* qh3 = qr + size_t(fm + 24) * 128;
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    \\using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    \\const int byte_off = int(fcol) >> 1;
    \\for (int it = 0; it < it_n; ++it) {
    \\  const int n0 = tile0 + it * KN;
    \\  if (n0 >= NC) break;
    \\  const int n_lane = n0 + int(lane);
    \\  int mykey = 0;
    \\  bool vis = false;
    \\  if (n_lane < NC) {
    \\    const int blk = blocks[size_t(l) * KB + n_lane / BS];
    \\    const size_t raw_k = size_t(uint(blk)) * size_t(BS) + size_t(n_lane % BS);
    \\    vis = blk >= 0 && raw_k < size_t(seen) && raw_k < size_t(nb);
    \\    mykey = vis ? int(raw_k) : 0;
    \\  }
    \\  const uint vis_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(vis)));
    \\  if (vis_mask == 0u) {
    \\    if (n_lane < NC) scores[size_t(l) * NC + n_lane] = -INFINITY;
    \\    continue;
    \\  }
    \\  const int k0 = metal::simd_shuffle(mykey, ushort(fm));
    \\  const int k1 = metal::simd_shuffle(mykey, ushort(fm + 8));
    \\  const int k2 = metal::simd_shuffle(mykey, ushort(fm + 16));
    \\  const int k3 = metal::simd_shuffle(mykey, ushort(fm + 24));
    \\  const uint sc_w0 = dsv41_ld_u32(scales + size_t(k0) * 4);
    \\  const uint sc_w1 = dsv41_ld_u32(scales + size_t(k1) * 4);
    \\  const uint sc_w2 = dsv41_ld_u32(scales + size_t(k2) * 4);
    \\  const uint sc_w3 = dsv41_ld_u32(scales + size_t(k3) * 4);
    \\  auto c0 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    \\  auto c1 = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    \\  #pragma clang loop unroll(full)
    \\  for (int i = 0; i < 16; ++i) { c0[i] = 0.0f; c1[i] = 0.0f; }
    \\  #pragma clang loop unroll(full)
    \\  for (int g = 0; g < 4; ++g) {
    \\    const int goff = byte_off + g * 16;
    \\    {
    \\      const uint pk0 = dsv41_ld_u32(codes + size_t(k0) * 64 + goff);
    \\      const uint pk1 = dsv41_ld_u32(codes + size_t(k1) * 64 + goff);
    \\      const uint sb0 = (sc_w0 >> uint(g * 8)) & 255u;
    \\      const uint sb1 = (sc_w1 >> uint(g * 8)) & 255u;
    \\      const float kf0 = as_type<float>(clamp(sb0, 1u, 254u) << 23);
    \\      const float kf1 = as_type<float>(clamp(sb1, 1u, 254u) << 23);
    \\      const B4 r0a = B4(float4(dsv41_e2m1_half4(ushort(pk0 & 0xffffu))) * kf0);
    \\      const B4 r0b = B4(float4(dsv41_e2m1_half4(ushort(pk0 >> 16))) * kf0);
    \\      const B4 r1a = B4(float4(dsv41_e2m1_half4(ushort(pk1 & 0xffffu))) * kf1);
    \\      const B4 r1b = B4(float4(dsv41_e2m1_half4(ushort(pk1 >> 16))) * kf1);
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        kb_ct[j] = r0a[j];      kb_ct[4 + j] = r1a[j];
    \\        kb_ct[16 + j] = r0b[j]; kb_ct[20 + j] = r1b[j];
    \\      }
    \\    }
    \\    {
    \\      const uint pk2 = dsv41_ld_u32(codes + size_t(k2) * 64 + goff);
    \\      const uint pk3 = dsv41_ld_u32(codes + size_t(k3) * 64 + goff);
    \\      const uint sb2 = (sc_w2 >> uint(g * 8)) & 255u;
    \\      const uint sb3 = (sc_w3 >> uint(g * 8)) & 255u;
    \\      const float kf2 = as_type<float>(clamp(sb2, 1u, 254u) << 23);
    \\      const float kf3 = as_type<float>(clamp(sb3, 1u, 254u) << 23);
    \\      const B4 r2a = B4(float4(dsv41_e2m1_half4(ushort(pk2 & 0xffffu))) * kf2);
    \\      const B4 r2b = B4(float4(dsv41_e2m1_half4(ushort(pk2 >> 16))) * kf2);
    \\      const B4 r3a = B4(float4(dsv41_e2m1_half4(ushort(pk3 & 0xffffu))) * kf3);
    \\      const B4 r3b = B4(float4(dsv41_e2m1_half4(ushort(pk3 >> 16))) * kf3);
    \\      #pragma clang loop unroll(full)
    \\      for (int j = 0; j < 4; ++j) {
    \\        kb_ct[8 + j] = r2a[j];  kb_ct[12 + j] = r3a[j];
    \\        kb_ct[24 + j] = r2b[j]; kb_ct[28 + j] = r3b[j];
    \\      }
    \\    }
    \\    {
    \\      const B8 v0 = *(const device B8*)(qh0 + g * 32);
    \\      const B8 v1 = *(const device B8*)(qh1 + g * 32);
    \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
    \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
    \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
    \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
    \\      qk_op.run(qa_ct, kb_ct, c0);
    \\    }
    \\    {
    \\      const B8 v0 = *(const device B8*)(qh2 + g * 32);
    \\      const B8 v1 = *(const device B8*)(qh3 + g * 32);
    \\      qa_ct[0] = v0[0]; qa_ct[1] = v0[1]; qa_ct[2] = v0[2]; qa_ct[3] = v0[3];
    \\      qa_ct[4] = v1[0]; qa_ct[5] = v1[1]; qa_ct[6] = v1[2]; qa_ct[7] = v1[3];
    \\      qa_ct[8] = v0[4]; qa_ct[9] = v0[5]; qa_ct[10] = v0[6]; qa_ct[11] = v0[7];
    \\      qa_ct[12] = v1[4]; qa_ct[13] = v1[5]; qa_ct[14] = v1[6]; qa_ct[15] = v1[7];
    \\      qk_op.run(qa_ct, kb_ct, c1);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int u = 0; u < 2; ++u) {
    \\    float4 sv;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < 4; ++j) {
    \\      float acc = metal::max(c0[u * 8 + j], 0.0f) * w0
    \\                + metal::max(c0[u * 8 + 4 + j], 0.0f) * w1
    \\                + metal::max(c1[u * 8 + j], 0.0f) * w2
    \\                + metal::max(c1[u * 8 + 4 + j], 0.0f) * w3;
    \\      acc += metal::simd_shuffle_xor(acc, ushort(2));
    \\      acc += metal::simd_shuffle_xor(acc, ushort(4));
    \\      acc += metal::simd_shuffle_xor(acc, ushort(16));
    \\      sv[j] = acc;
    \\    }
    \\    if (fm == 0) {
    \\      const int base_n = n0 + u * 16 + int(fn);
    \\      const uint nib = (vis_mask >> (u * 16 + int(fn))) & 15u;
    \\      const size_t out_off = size_t(l) * NC + base_n;
    \\      if (nib == 15u && base_n + 4 <= NC && (out_off & 3u) == 0u) {
    \\        *(device float4*)(scores + out_off) = sv;
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (int j = 0; j < 4; ++j) {
    \\          const int n = base_n + j;
    \\          if (n < NC) scores[size_t(l) * NC + n] = ((nib >> j) & 1u) ? sv[j] : -INFINITY;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
;

pub const IDX_NAX_WIDE_HEADER: [:0]const u8 = ATTN_NAX_HEADER ++ VEC_LOAD_HEADER ++ ATTN_NAX_FP4_HELPER;
var idx_nax_wide_def = Def{ .name = "dsv41_index_nax_wide", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_NAX_WIDE_SOURCE, .header = IDX_NAX_WIDE_HEADER };
var idx_nax_wide_gather_def = Def{ .name = "dsv41_index_nax_wide_gather", .ins = &.{ "q", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_NAX_WIDE_GATHER_SOURCE, .header = IDX_NAX_WIDE_HEADER };
fn checkWideIndex(q: A, codes: A, scales: A, w: A, p0: usize, ratio: usize) !void {
    if (mlx.getShape(q).len != 3 or mlx.getShape(codes).len != 2 or mlx.getShape(scales).len != 2 or mlx.getShape(w).len != 2 or
        mlx.mlx_array_dtype(codes) != .uint8 or mlx.mlx_array_dtype(scales) != .uint8 or
        dim(q, 0) == 0 or dim(q, 1) != 32 or dim(q, 2) != 128 or dim(codes, 0) == 0 or dim(codes, 1) != 64 or
        dim(scales, 0) != dim(codes, 0) or dim(scales, 1) != 4 or dim(w, 0) != dim(q, 0) or dim(w, 1) != 32 or
        ratio == 0 or ratio > std.math.maxInt(c_int) or p0 > std.math.maxInt(c_int) - dim(q, 0)) return error.TensorShape;
}

/// Direct-FP4 wide NAX prefill indexer (`IH = 32, IHD = 128, fp4_ue8m0 G = 32`), scoring `codes`/`scales` starting
/// at `key0` directly with `8` SGs (`RB = 24` rows/TG), double-buffered `16 KiB` TG `kt`, and `matmul2d(32, 32, 128)`.
pub fn indexScoresWideNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, key0: usize) !A {
    try checkWideIndex(q, codes, scales, w, p0, ratio);
    const L = dim(q, 0);
    const nb = dim(codes, 0);
    if (key0 > std.math.maxInt(c_int) - nb) return error.TensorShape;
    const q_bf = if (mlx.mlx_array_dtype(q) == .bfloat16) q else try sc.astype(q, .bfloat16);
    const row_blocks = (L + 23) / 24;
    const it: usize = blk: {
        var step: usize = 8;
        while (step > 1) {
            const nt = (nb + step * 32 - 1) / (step * 32);
            if (nt * row_blocks >= 160) break;
            step /= 2;
        }
        break :blk step;
    };
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(key0), ci(it) }, &.{4});
    const wsc = try f32Const(sc, &.{wscale});
    const tiles = (nb + it * 32 - 1) / (it * 32);
    var o: [1]A = undefined;
    try launch(sc, &idx_nax_wide_def, &.{ q_bf, codes, scales, w, meta, wsc }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ tiles * 256, row_blocks, 1 }, .{ 256, 1, 1 }, &.{}, &.{}, &o);
    return o[0];
}

/// Direct-FP4 wide NAX prefill gather indexer over candidate `blocks` `[L, KB]` (`bs` keys per block).
pub fn indexScoresWideGatherNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, blocks: A, bs: usize) !A {
    try checkWideIndex(q, codes, scales, w, p0, ratio);
    const L = dim(q, 0);
    if (mlx.getShape(blocks).len != 2 or mlx.mlx_array_dtype(blocks) != .int32 or dim(blocks, 0) != L or
        bs == 0 or dim(blocks, 1) == 0 or bs > std.math.maxInt(c_int) / dim(blocks, 1)) return error.TensorShape;
    const nc = dim(blocks, 1) * bs;
    const q_bf = if (mlx.mlx_array_dtype(q) == .bfloat16) q else try sc.astype(q, .bfloat16);
    const row_blocks = (L + 7) / 8;
    const it: usize = blk: {
        var step: usize = 16;
        while (step > 1) {
            const nt = (nc + step * 32 - 1) / (step * 32);
            if (nt * row_blocks >= 320) break;
            step /= 2;
        }
        break :blk step;
    };
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(it) }, &.{3});
    const wsc = try f32Const(sc, &.{wscale});
    const tiles = (nc + it * 32 - 1) / (it * 32);
    var o: [1]A = undefined;
    try launch(sc, &idx_nax_wide_gather_def, &.{ q_bf, codes, scales, w, meta, wsc, blocks }, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ tiles * 256, row_blocks, 1 }, .{ 256, 1, 1 }, &.{.{ .name = "BS", .v = ci(bs) }}, &.{}, &o);
    return o[0];
}

var idx_nax_def = Def{ .name = "dsv41_index_scores_nax", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc" }, .outs = &.{"scores"}, .source = IDX_NAX_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };
var idx_nax_gather_def = Def{ .name = "dsv41_index_scores_nax_gather", .ins = &.{ "qa", "pq", "sqr", "qf", "codes", "scales", "w", "meta", "wsc", "blocks" }, .outs = &.{"scores"}, .source = IDX_NAX_GATHER_SOURCE, .header = ATTN_NAX_HEADER ++ IDX_NAX_HEADER };

/// Whether `indexScoresPackedNax` and `indexScoresGatherNax` serve these packed keys: the release's 32 heads of 128
/// channels, UE8M0 scales over groups of 32, and the matrix units.
pub fn indexNaxFits(mode: qat_mod.Qat, group: usize, ih: usize, ihd: usize) bool {
    return mode == .fp4_ue8m0 and group == 32 and ih == 32 and ihd == 128 and nax_gate.verifyQmmNaxAvailable();
}

const NaxTiling = struct { rb: usize, spr: usize };

/// Rows and simdgroups a threadgroup takes for `rows` query rows: every simdgroup scores one row, and a lone row is
/// shared among several.
fn naxTiling(rows: usize) NaxTiling {
    return switch (rows) {
        1 => .{ .rb = 1, .spr = 6 },
        2 => .{ .rb = 2, .spr = 3 },
        3 => .{ .rb = 3, .spr = 2 },
        else => .{ .rb = @min(rows, 4), .spr = 1 },
    };
}

const nax_steps = 8;

fn naxScores(sc: *Scope, def: *Def, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, blocks: ?A, bs: usize) !A {
    const L = dim(q, 0);
    const nc = if (blocks) |b| dim(b, 1) * bs else dim(codes, 0);
    const meta = try sc.ints(&.{ ci(p0), ci(ratio) }, &.{2});
    var prep: [3]A = undefined;
    const wsc = try f32Const(sc, &.{wscale});
    try launch(sc, &idx_nax_prep_def, &.{ q, w, wsc }, &.{
        .{ .shape = &.{ ci(L), 32, 4, 32 }, .dt = .float16 }, .{ .shape = &.{ ci(L), 32 }, .dt = .float32 }, .{ .shape = &.{ci(L)}, .dt = .int32 },
    }, .{ L * 128, 1, 1 }, .{ 128, 1, 1 }, &.{}, &.{}, &prep);
    const t = naxTiling(L);
    const nsg = t.rb * t.spr;
    const tiles = (nc + t.spr * nax_steps * 32 - 1) / (t.spr * nax_steps * 32);
    var o: [1]A = undefined;
    const fixed = [_]A{ prep[0], prep[1], prep[2], q, codes, scales, w, meta, wsc };
    const ins: []const A = if (blocks) |b| &(fixed ++ [_]A{b}) else &fixed;
    try launch(sc, def, ins, &.{.{ .shape = &.{ ci(L), ci(nc) }, .dt = .float32 }}, .{ tiles * nsg * 32, (L + t.rb - 1) / t.rb, 1 }, .{ nsg * 32, 1, 1 }, &.{
        .{ .name = "RB", .v = ci(t.rb) }, .{ .name = "SPR", .v = ci(t.spr) }, .{ .name = "IT", .v = nax_steps }, .{ .name = "BS", .v = ci(bs) },
    }, &.{}, &o);
    return o[0];
}

/// `indexScoresPacked` on the matrix units, the same bits; `indexNaxFits` must hold and `q` be f32 `[L, 32, 128]`.
pub fn indexScoresPackedNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize) !A {
    std.debug.assert(indexNaxFits(mode, group, dim(q, 1), dim(q, 2)));
    return naxScores(sc, &idx_nax_def, q, codes, scales, w, wscale, p0, ratio, null, 0);
}

/// `indexScoresGather` on the matrix units, the same bits.
pub fn indexScoresGatherNax(sc: *Scope, q: A, codes: A, scales: A, w: A, wscale: f32, p0: usize, ratio: usize, mode: qat_mod.Qat, group: usize, blocks: A, bs: usize) !A {
    std.debug.assert(indexNaxFits(mode, group, dim(q, 1), dim(q, 2)));
    return naxScores(sc, &idx_nax_gather_def, q, codes, scales, w, wscale, p0, ratio, blocks, bs);
}

const E2M1_MAG = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// What a trial of the integer matrix arm scores against the scalar kernel: `rows` query rows over `nb` keys; row r of
/// the keys spans `key_cycle` group-exponent spreads (r % cycle binades between its groups) and a head of q spans
/// `q_cycle`; `q_cycle` 0 gives q no FP4 grid at all, `wide_row` makes the last query row span 15 binades, and every
/// `extreme_every`-th key is all +-6 so the integer partials reach their bound.
pub const IndexNaxSpec = struct { rows: usize, nb: usize, ratio: usize, key_cycle: usize, q_cycle: usize, extreme_every: usize = 0, wide_row: bool = false };

/// `n` rows of 128 channels: each group of 32 an FP4 grid times a power of two, the four groups' exponents spanning
/// `row % cycle` binades from `base`.
fn fp4GridRows(a: std.mem.Allocator, seed: u64, n: usize, base: i32, cycle: usize, extreme_every: usize) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const out = try a.alloc(f32, n * 128);
    for (0..n) |r| {
        const spread: u32 = @intCast(r % cycle);
        var e: [4]i32 = undefined;
        for (&e, 0..) |*x, g| x.* = base + @as(i32, @intCast(switch (g) {
            0 => 0,
            1 => spread,
            else => rnd.uintLessThan(u32, spread + 1),
        }));
        const extreme = extreme_every != 0 and r % extreme_every == 0;
        for (0..128) |c| {
            const mag = if (extreme) 7 else rnd.uintLessThan(usize, 8);
            const sign: f32 = if (!extreme and rnd.boolean()) -1 else 1;
            out[r * 128 + c] = sign * E2M1_MAG[mag] * std.math.pow(f32, 2, @floatFromInt(e[c / 32]));
        }
    }
    return out;
}

fn bitsEqual(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

/// Whether the integer matrix arm scores `spec`'s packed keys with the bits of the scalar kernel, over the whole scan
/// and over a gather of candidate blocks.
pub fn indexNaxTrial(a: std.mem.Allocator, spec: IndexNaxSpec) !bool {
    var sc = Scope.init(a, mlx.gpuStream());
    defer sc.deinit();
    const L = spec.rows;
    const nb = spec.nb;
    const keys_h = try fp4GridRows(a, 0x4e1, nb, -2, spec.key_cycle, spec.extreme_every);
    defer a.free(keys_h);
    const keys = try qat_mod.packFp4(&sc, try sc.floats(keys_h, &.{ ci(nb), 128 }), .fp4_ue8m0, 32);
    const q = if (spec.q_cycle > 0) blk: {
        const q_h = try fp4GridRows(a, 0x4e2, L * 32, -1, spec.q_cycle, spec.extreme_every);
        defer a.free(q_h);
        if (spec.wide_row) {
            const wide = try fp4GridRows(a, 0x4e3, 32, -1, 16, 0);
            defer a.free(wide);
            @memcpy(q_h[(L - 1) * 32 * 128 ..], wide);
        }
        break :blk try sc.floats(q_h, &.{ ci(L), 32, 128 });
    } else try sc.astype(try sc.astype(try randn(&sc, &.{ ci(L), 32, 128 }, .float32, 0x4e4, 1.5), .bfloat16), .float32);
    const w = try sc.astype(try randn(&sc, &.{ ci(L), 32 }, .float32, 0x4e5, 1.0), .bfloat16);
    const wscale: f32 = 1.0 / @sqrt(128.0) / @sqrt(32.0);
    const p0 = spec.ratio * (nb -| 20) -| 1;
    const want = try sc_mod.hostF32(try indexScoresPacked(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32));
    const got = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32));
    if (!bitsEqual(want, got)) return false;

    const bs = 8;
    const kb = @min(40, nb / bs);
    if (kb == 0) return true;
    const ids = try a.alloc(i32, L * kb);
    defer a.free(ids);
    for (0..L) |l| for (0..kb) |j| {
        ids[l * kb + j] = if (j + 5 >= kb) -1 else @intCast(j * (nb / bs / kb) + l % 3);
    };
    const blocks = try sc.ints(ids, &.{ ci(L), ci(kb) });
    const want_g = try sc_mod.hostF32(try indexScoresGather(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32, blocks, bs));
    const got_g = try sc_mod.hostF32(try indexScoresGatherNax(&sc, q, keys.codes, keys.scales, w, wscale, p0, spec.ratio, .fp4_ue8m0, 32, blocks, bs));
    return bitsEqual(want_g, got_g);
}

/// Whether the integer matrix arm scores packed keys of every kind a trial can hold (spans inside and outside its
/// bound, partials at the integer bound, a q off the FP4 grid) with the scalar kernel's bits on this GPU, over the whole
/// scan and a gather: false when a launch fails or a bit differs. Its row counts take every tiling, so every kernel variant
/// compiles at the load, not inside a request.
pub fn indexNaxProbe(a: std.mem.Allocator) bool {
    const had = mlx.errorPending();
    const ok = indexNaxProbeRun(a) catch false;
    if (!ok) mlx.dropLatchedErrorUnless(had);
    return ok;
}

fn indexNaxProbeRun(a: std.mem.Allocator) !bool {
    if (!indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return false;
    const specs = [_]IndexNaxSpec{
        .{ .rows = 1, .nb = 1537, .ratio = 1, .key_cycle = 7, .q_cycle = 4, .extreme_every = 13 },
        .{ .rows = 6, .nb = 1537, .ratio = 2, .key_cycle = 12, .q_cycle = 4, .extreme_every = 13 },
        .{ .rows = 2, .nb = 700, .ratio = 1, .key_cycle = 12, .q_cycle = 4, .wide_row = true },
        .{ .rows = 3, .nb = 700, .ratio = 1, .key_cycle = 9, .q_cycle = 4 },
    };
    for (specs) |spec| if (!try indexNaxTrial(a, spec)) return false;
    return true;
}

/// `indexScores` for a wide block on 8x8 matrix ops; `q` is cast to the keys' dtype. `keys` are the list's rows from
/// `key0` on, a multiple of the kernel's key tile, so a slice scores the bits the whole list's columns would.
pub fn indexScoresTile(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize, key0: usize) !A {
    const L = dim(q, 0);
    const nb = dim(keys, 0);
    const dt = mlx.mlx_array_dtype(keys);
    const kt = indexKeyTile(dt);
    std.debug.assert(key0 % kt == 0);
    const meta = try sc.ints(&.{ ci(p0), ci(ratio), ci(key0) }, &.{3});
    var o: [1]A = undefined;
    try launch(sc, &idx_tile_def, &.{ try sc.astype(q, dt), keys, w, meta, try f32Const(sc, &.{wscale}) }, &.{.{ .shape = &.{ ci(L), ci(nb) }, .dt = .float32 }}, .{ (nb + kt - 1) / kt * 128, L, 1 }, .{ 128, 1, 1 }, &.{
        .{ .name = "IH", .v = ci(dim(q, 1)) }, .{ .name = "IHD", .v = ci(dim(q, 2)) }, .{ .name = "KT", .v = ci(kt) },
    }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

// ── hyper-connections ────────────────────────────────────────────────────

/// A mix's index into the three scales (pre, post, comb) the checkpoint ships.
const HC_HEADER =
    \\template <int HC>
    \\inline int dsv41_scale_at(int m) { return m < HC ? 0 : (m < 2 * HC ? 1 : 2); }
;

/// `hcMixes`' projection: per row, the mixing logits of the flattened stream, rms-scaled, times scale plus base.
/// One threadgroup an R-row x M-mix tile, so each fn and stream load serves the tile; every (row, mix) dot keeps
/// `HC_STAGE_SOURCE`'s order (thread tid the terms k = tid + c * TG in c order, one simd sum, the simdgroups in
/// order), which is what makes the two agree to the bit.
const HC_MIX_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int m0 = threadgroup_position_in_grid.x * M, l0 = threadgroup_position_in_grid.y * R;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int N = fn_shape[1], MIX = fn_shape[0], L = x_shape[0];
    \\float d[R][M], ss[R];
    \\for (int r = 0; r < R; ++r) { ss[r] = 0.0f; for (int j = 0; j < M; ++j) d[r][j] = 0.0f; }
    \\for (int k = tid; k < N; k += TG) {
    \\  float fv[M];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < M; ++j) fv[j] = fn[size_t(m0 + j) * N + k];
    \\  #pragma clang loop unroll(full)
    \\  for (int r = 0; r < R; ++r) {
    \\    const float v = l0 + r < L ? float(x[size_t(l0 + r) * N + k]) : 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int j = 0; j < M; ++j) d[r][j] = metal::fma(v, fv[j], d[r][j]);
    \\    ss[r] = metal::fma(v, v, ss[r]);
    \\  }
    \\}
    \\threadgroup float t_d[R][M][TG / 32], t_s[R][TG / 32];
    \\for (int r = 0; r < R; ++r) {
    \\  for (int j = 0; j < M; ++j) { const float v = metal::simd_sum(d[r][j]); if (lane == 0) t_d[r][j][sg] = v; }
    \\  const float v = metal::simd_sum(ss[r]);
    \\  if (lane == 0) t_s[r][sg] = v;
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid < R * M) {
    \\  const int r = tid / M, j = tid % M;
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) { a += t_d[r][j][g]; b += t_s[r][g]; }
    \\  if (l0 + r < L) z[(l0 + r) * MIX + m0 + j] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[dsv41_scale_at<HC>(m0 + j)] + base[m0 + j];
    \\}
;

/// One hyper-connection stage as two kernels. The staggered collapse reads the PREVIOUS mix (`HC_PRE`), so in
/// `HC_STAGE_SOURCE` threadgroup 0 collapses and rms-norms the stream without waiting for this stage's mixes, while
/// threadgroups 1..MIX each take one mix's dot; the FFN side rebuilds the stream from the block output in every
/// threadgroup and threadgroup 0 stores it. The split (`HC_SPLIT_SOURCE`) is read only later, except where
/// `HC_STAGE_Z_SOURCE` derives the previous split itself.
const HC_STAGE_HEAD =
    \\#pragma clang fp contract(off)
    \\const uint role = threadgroup_position_in_grid.x;
    \\const int l = threadgroup_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int D = x_shape[2], N = fn_shape[1];
    \\threadgroup float t_a[TG / 32], t_b[TG / 32];
    \\const device auto* xr = x + size_t(l) * HC * D;
    \\float v[HC][ND];
    \\
;

const HC_STAGE_LOOP =
    \\for (int c = 0; c < ND; ++c) {
    \\  const int d = int(tid) + c * TG;
    \\  for (int i = 0; i < HC; ++i) v[i][c] = 0.0f;
;

/// The collapse weights are `cpre`.
const HC_COEF_PLAIN =
    \\#define HC_PRE(j) cpre[l * HC + (j)]
    \\
;

/// The previous split arrives as arrays.
const HC_COEF_ARRAYS = HC_COEF_PLAIN ++
    \\#define HC_POST(i) spost[l * HC + (i)]
    \\#define HC_COMB(j, i) scomb[l * HC * HC + (j) * HC + (i)]
    \\
;

/// The previous mixes `za` arrive unsplit: simdgroup 0 splits them into threadgroup memory.
const HC_COEF_Z =
    \\threadgroup float t_pre[HC], t_post[HC], t_comb[HC * HC];
    \\#define HC_PRE(j) t_pre[(j)]
    \\#define HC_POST(i) t_post[(i)]
    \\#define HC_COMB(j, i) t_comb[(j) * HC + (i)]
    \\#define HC_SPLIT_PRE(i, v) t_pre[(i)] = (v)
    \\#define HC_SPLIT_POST(i, v) t_post[(i)] = (v)
    \\#define HC_SPLIT_COMB(i, v) t_comb[(i)] = (v)
    \\if (sg == 0) {
    \\  const device float* zr = za + l * ((2 + HC) * HC);
++ "\n" ++ HC_SPLIT_BODY ++
    \\}
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
;

/// The stream is `x` itself.
const HC_STAGE_LOAD_PLAIN =
    \\  if (d < D) for (int i = 0; i < HC; ++i) v[i][c] = float(xr[i * D + d]);
    \\}
;

/// The stream is `hcExpand(x, y, previous split)`, rounded to T where the expand rounds it.
const HC_STAGE_LOAD_EXPAND =
    \\  if (d < D) {
    \\    float sv[HC];
    \\    for (int j = 0; j < HC; ++j) sv[j] = float(xr[j * D + d]);
    \\    const float yv = float(y[size_t(l) * D + d]);
    \\    for (int i = 0; i < HC; ++i) {
    \\      float acc = 0.0f;
    \\      for (int j = 0; j < HC; ++j) acc = metal::fma(HC_COMB(j, i), sv[j], acc);
    \\      const T o = T(metal::fma(HC_POST(i), yv, acc));
    \\      v[i][c] = float(o);
    \\      if (role == 0) x1[(size_t(l) * HC + i) * D + d] = o;
    \\    }
    \\  }
    \\}
;

const HC_STAGE_TAIL =
    \\if (role == 0) {
    \\  float cp[HC];
    \\  for (int j = 0; j < HC; ++j) cp[j] = HC_PRE(j);
    \\  float ss = 0.0f;
    \\  T hv[ND];
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND; ++c) {
    \\    float h = 0.0f;
    \\    for (int j = 0; j < HC; ++j) h += cp[j] * v[j][c];
    \\    hv[c] = T(h);
    \\    ss += float(hv[c]) * float(hv[c]);
    \\  }
    \\  ss = metal::simd_sum(ss);
    \\  if (lane == 0) t_a[sg] = ss;
    \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\  float tot = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];
    \\  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND; ++c) {
    \\    const int d = int(tid) + c * TG;
    \\    if (d < D) h_out[size_t(l) * D + d] = w[d] * T(float(hv[c]) * inv);
    \\  }
    \\  return;
    \\}
    \\const int m = int(role) - 1;
    \\const device float* fr = fn + size_t(m) * N;
    \\float dd = 0.0f, sq = 0.0f;
    \\#pragma clang loop unroll(full)
    \\for (int i = 0; i < HC; ++i)
    \\  #pragma clang loop unroll(full)
    \\  for (int c = 0; c < ND; ++c) {
    \\    const int d = int(tid) + c * TG;
    \\    const float u = v[i][c];
    \\    if (d < D) dd = metal::fma(u, fr[i * D + d], dd);
    \\    sq = metal::fma(u, u, sq);
    \\  }
    \\dd = metal::simd_sum(dd); sq = metal::simd_sum(sq);
    \\if (lane == 0) { t_a[sg] = dd; t_b[sg] = sq; }
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\if (tid == 0) {
    \\  float a = 0.0f, b = 0.0f;
    \\  for (int g = 0; g < TG / 32; ++g) { a += t_a[g]; b += t_b[g]; }
    \\  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[dsv41_scale_at<HC>(m)] + base[m];
    \\}
;

/// The hc split of the mixes `zr` (pre = sigmoid + eps, post = 2 sigmoid, Sinkhorn comb); one simdgroup a row, lane
/// a * HC + b holding comb[a][b] and each sum gathering its HC terms in the serial order. The includer declares
/// `lane` and `zr` and defines the stores `HC_SPLIT_PRE`, `HC_SPLIT_POST` and `HC_SPLIT_COMB`.
const HC_SPLIT_BODY =
    \\const float e = eps[1];
    \\if (lane < HC) {
    \\  HC_SPLIT_PRE(lane, 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + e);
    \\  HC_SPLIT_POST(lane, 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane])));
    \\}
    \\const bool act = lane < HC * HC;
    \\const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
    \\float v = zr[2 * HC + a * HC + b];
    \\float mx = metal::simd_shuffle(v, a * HC);
    \\for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    \\v = metal::precise::exp(v - mx);
    \\float sm = 0.0f;
    \\for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    \\v = v / sm + e;
    \\for (int t = 0; t < 2 * ITERS - 1; ++t) {
    \\  const bool rows = t % 2 == 1;
    \\  sm = 0.0f;
    \\  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
    \\  v = v / (sm + e);
    \\}
    \\if (act) HC_SPLIT_COMB(lane, v);
;

/// The split of row `l` of `z` into the output arrays.
const HC_SPLIT_GLOBAL =
    \\const uint lane = thread_index_in_simdgroup;
    \\const device float* zr = z + l * ((2 + HC) * HC);
    \\#define HC_SPLIT_PRE(i, v) pre[l * HC + (i)] = (v)
    \\#define HC_SPLIT_POST(i, v) post[l * HC + (i)] = (v)
    \\#define HC_SPLIT_COMB(i, v) comb[l * HC * HC + (i)] = (v)
    \\
;
const HC_SPLIT_SOURCE = "#pragma clang fp contract(off)\nconst int l = threadgroup_position_in_grid.y;\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY;

/// The hc split, then the stream collapsed with `cpre` (f32, rounded to T like `hcCollapse`) and rms-normed like
/// MLX's `rms_norm`. One threadgroup a row.
const HC_NORM_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int l = threadgroup_position_in_grid.y;
    \\const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
    \\const int D = x_shape[2];
    \\if (sg == 0) {
++ "\n" ++ HC_SPLIT_GLOBAL ++ HC_SPLIT_BODY ++
    \\}
    \\float cp[HC];
    \\for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
    \\float ss = 0.0f;
    \\for (int d = tid; d < D; d += TG) {
    \\  float h = 0.0f;
    \\  for (int j = 0; j < HC; ++j) h += cp[j] * float(x[(size_t(l) * HC + j) * D + d]);
    \\  const T hb = T(h);
    \\  h_out[size_t(l) * D + d] = hb;
    \\  ss += float(hb) * float(hb);
    \\}
    \\threadgroup float t_s[TG / 32];
    \\ss = metal::simd_sum(ss);
    \\if (thread_index_in_simdgroup == 0) t_s[sg] = ss;
    \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\float tot = 0.0f;
    \\for (int g = 0; g < TG / 32; ++g) tot += t_s[g];
    \\const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    \\for (int d = tid; d < D; d += TG) {
    \\  const size_t o = size_t(l) * D + d;
    \\  h_out[o] = w[d] * T(float(h_out[o]) * inv);
    \\}
;

const HC_STAGE_SOURCE = HC_STAGE_HEAD ++ HC_COEF_PLAIN ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_PLAIN ++ HC_STAGE_TAIL;
const HC_STAGE_X_SOURCE = HC_STAGE_HEAD ++ HC_COEF_ARRAYS ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;
const HC_STAGE_Z_SOURCE = HC_STAGE_HEAD ++ HC_COEF_Z ++ HC_STAGE_LOOP ++ HC_STAGE_LOAD_EXPAND ++ HC_STAGE_TAIL;

var hc_mix_def = Def{ .name = "dsv41_hc_mix", .ins = &.{ "x", "fn", "scale", "base", "eps" }, .outs = &.{"z"}, .source = HC_MIX_SOURCE, .header = HC_HEADER };
var hc_stage_def = Def{ .name = "dsv41_hc_stage", .ins = &.{ "x", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z" }, .source = HC_STAGE_SOURCE, .header = HC_HEADER };
var hc_stage_x_def = Def{ .name = "dsv41_hc_stage_x", .ins = &.{ "x", "y", "spost", "scomb", "cpre", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z", "x1" }, .source = HC_STAGE_X_SOURCE, .header = HC_HEADER };
var hc_stage_z_def = Def{ .name = "dsv41_hc_stage_z", .ins = &.{ "x", "y", "za", "w", "fn", "scale", "base", "eps" }, .outs = &.{ "h_out", "z", "x1" }, .source = HC_STAGE_Z_SOURCE, .header = HC_HEADER };
var hc_split_def = Def{ .name = "dsv41_hc_split", .ins = &.{ "z", "eps" }, .outs = &.{ "pre", "post", "comb" }, .source = HC_SPLIT_SOURCE };
var hc_norm_def = Def{ .name = "dsv41_hc_norm", .ins = &.{ "z", "x", "cpre", "w", "eps" }, .outs = &.{ "pre", "post", "comb", "h_out" }, .source = HC_NORM_SOURCE };

/// Threads a hyper-connection threadgroup runs; `probeHc` halves it where the GPU caps register-heavy kernels lower.
pub var hc_tg: usize = 1024;
/// The row x mix tile a `hcMix` threadgroup takes. Every tile gives the same bytes (each dot keeps its order); the
/// tile only moves the time, and `hc_mix_tile` is its test seam.
pub const HcMixTile = struct { rows: usize, cols: usize };
pub var hc_mix_tile: HcMixTile = .{ .rows = 2, .cols = 12 };

pub const HcWeights = struct { fn_w: A, scale: A, base: A };
pub const HcSplit = struct { pre: A, post: A, comb: A };
pub const HcStaged = struct { h: A, z: A, x1: A };
/// The previous mixes of a stage that expands: their split, or the mixes `z` it splits itself.
pub const HcPrev = union(enum) { split: HcSplit, z: struct { z: A, iters: usize } };
/// The stream `hcExpand(x, y, previous post, previous comb)` that a stage rebuilds in place of `x` and collapses with
/// the previous pre.
pub const HcExpand = struct { y: A, prev: HcPrev };

pub fn hcEps(sc: *Scope, rms_eps: f32, hc_eps: f32) !A {
    return f32Const(sc, &.{ rms_eps, hc_eps });
}

/// A decode-width stage: `h = rms(collapse(x, cpre))` and the mixes `z` `[L, mix]` of `x` (of the expanded stream
/// with `ex`, returned as `x1`).
pub fn hcStage(sc: *Scope, x: A, ex: ?HcExpand, cpre: A, norm_w: A, hw: HcWeights, eps: A) !HcStaged {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const D = dim(x, 2);
    const mix = dim(hw.fn_w, 0);
    const dt = mlx.mlx_array_dtype(x);
    const tg = hc_tg;
    var o: [3]A = undefined;
    const outs3 = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
        .{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 },
        .{ .shape = mlx.getShape(x), .dt = dt },
    };
    const ints = [_]Tmpl{ .{ .name = "TG", .v = ci(tg) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ND", .v = ci((D + tg - 1) / tg) } };
    const dts = [_]TDtype{.{ .name = "T", .dt = dt }};
    if (ex) |e| {
        const grid: Grid = .{ (mix + 1) * tg, L, 1 };
        const y = try sc.astype(e.y, dt);
        switch (e.prev) {
            .split => |sp| try launch(sc, &hc_stage_x_def, &.{ x, y, sp.post, sp.comb, sp.pre, norm_w, hw.fn_w, hw.scale, hw.base, eps }, &outs3, grid, .{ tg, 1, 1 }, &ints, &dts, &o),
            .z => |p| try launch(sc, &hc_stage_z_def, &.{ x, y, p.z, norm_w, hw.fn_w, hw.scale, hw.base, eps }, &outs3, grid, .{ tg, 1, 1 }, &(ints ++ [_]Tmpl{.{ .name = "ITERS", .v = ci(p.iters) }}), &dts, &o),
        }
        return .{ .h = o[0], .z = o[1], .x1 = o[2] };
    }
    try launch(sc, &hc_stage_def, &.{ x, cpre, norm_w, hw.fn_w, hw.scale, hw.base, eps }, outs3[0..2], .{ (mix + 1) * tg, L, 1 }, .{ tg, 1, 1 }, &ints, &dts, o[0..2]);
    return .{ .h = o[0], .z = o[1], .x1 = x };
}

/// The split of mixes `z` `[L, (2 + hc) * hc]` (scale and base already applied).
pub fn hcSplitZ(sc: *Scope, z: A, hc: usize, iters: usize, eps: A) !HcSplit {
    const L = dim(z, 0);
    var o: [3]A = undefined;
    try launch(sc, &hc_split_def, &.{ z, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
    }, .{ 32, L, 1 }, .{ 32, 1, 1 }, &.{ .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{}, &o);
    return .{ .pre = o[0], .post = o[1], .comb = o[2] };
}

/// The mixes `z` `[L, mix]` of the stream `x` `[L, hc, D]`, a tile of rows and mixes a threadgroup (wide blocks).
pub fn hcMix(sc: *Scope, x: A, hw: HcWeights, eps: A) !A {
    return hcMixTiled(sc, x, hw, eps, hc_mix_tile);
}

pub fn hcMixTiled(sc: *Scope, x: A, hw: HcWeights, eps: A, tile: HcMixTile) !A {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const mix = dim(hw.fn_w, 0);
    const cols = if (mix % tile.cols == 0) tile.cols else 1;
    std.debug.assert(tile.rows * cols <= hc_tg);
    var o: [1]A = undefined;
    try launch(sc, &hc_mix_def, &.{ x, hw.fn_w, hw.scale, hw.base, eps }, &.{.{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 }}, .{ mix / cols * hc_tg, (L + tile.rows - 1) / tile.rows, 1 }, .{ hc_tg, 1, 1 }, &.{
        .{ .name = "TG", .v = ci(hc_tg) }, .{ .name = "R", .v = ci(tile.rows) }, .{ .name = "M", .v = ci(cols) }, .{ .name = "HC", .v = ci(hc) },
    }, &.{}, &o);
    return o[0];
}

/// The split of `z` and `h = rms(collapse(x, cpre))`, one threadgroup a row.
pub fn hcNorm(sc: *Scope, z: A, x: A, cpre: A, norm_w: A, iters: usize, eps: A) !struct { sp: HcSplit, h: A } {
    const L = dim(x, 0);
    const hc = dim(x, 1);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    var o: [4]A = undefined;
    try launch(sc, &hc_norm_def, &.{ z, x, cpre, norm_w, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(D) }, .dt = dt },
    }, .{ hc_tg, L, 1 }, .{ hc_tg, 1, 1 }, &.{ .{ .name = "TG", .v = ci(hc_tg) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ITERS", .v = ci(iters) } }, &.{.{ .name = "T", .dt = dt }}, &o);
    return .{ .sp = .{ .pre = o[0], .post = o[1], .comb = o[2] }, .h = o[3] };
}

/// Whether `hcExpandFused` reproduces this GPU's `hcExpandOps` byte for byte; set by `probeHc`.
var hc_expand_tf32 = false;
var hc_expand_fp32 = false;

pub fn hcExpandProbed() bool {
    return hc_expand_tf32;
}

pub fn hcExpandServes(x: A) bool {
    return dim(x, 1) == 4 and (hc_expand_tf32 or (hc_expand_fp32 and dim(x, 0) > 16 and fp32ExpandFits(x)));
}

/// `hcExpand`'s op chain as one pass: `out[k] = post[k] * y + sum_j comb[j, k] * x[j]`. The chain's f32 matmul is
/// TF32-class on a NAX GPU: both operands keep their top 10 mantissa bits (truncated), the four products are exact, and
/// the sum is `(p0 + p1) + (p2 + p3)`; a GPU whose matmul is true f32 fails the probe and keeps the chain. `COPY` sets
/// how a thread maps to output: one element (`k` from the grid's z), or all HC copies of one column.
const HC_EXPAND_SOURCE =
    \\#pragma clang fp contract(off)
    \\const int d = int(thread_position_in_grid.x), l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d >= D) return;
    \\const size_t xo = size_t(l) * HC * D + d;
    \\float xv[HC];
    \\for (int j = 0; j < HC; ++j) xv[j] = as_type<float>(as_type<uint>(float(x[xo + size_t(j) * D])) & 0xFFFFE000u);
    \\const float yv = float(y[size_t(l) * D + d]);
    \\const int k0 = COPY ? int(thread_position_in_grid.z) : 0, k1 = COPY ? k0 + 1 : HC;
    \\for (int k = k0; k < k1; ++k) {
    \\  float p[HC];
    \\  for (int j = 0; j < HC; ++j) p[j] = as_type<float>(as_type<uint>(comb[l * HC * HC + j * HC + k]) & 0xFFFFE000u) * xv[j];
    \\  out[xo + size_t(k) * D] = T(post[l * HC + k] * yv + ((p[0] + p[1]) + (p[2] + p[3])));
    \\}
;

var hc_expand_def = Def{ .name = "dsv41_hc_expand", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_SOURCE };

/// `hcExpand` of four copies in one kernel, in `x`'s dtype, one thread an output element; valid only where
/// `hcExpandServes`.
pub const HC_EXPAND_V4_FP32_SOURCE: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const int d0 = int(thread_position_in_grid.x) * 8, l = int(thread_position_in_grid.y);
    \\const int D = x_shape[2];
    \\if (d0 >= D) return;
    \\const float4 pv = dsv41_ld4(post + size_t(l) * 4);
    \\const float4 c0 = dsv41_ld4(comb + size_t(l) * 16 + 0);
    \\const float4 c1 = dsv41_ld4(comb + size_t(l) * 16 + 4);
    \\const float4 c2 = dsv41_ld4(comb + size_t(l) * 16 + 8);
    \\const float4 c3 = dsv41_ld4(comb + size_t(l) * 16 + 12);
    \\if (sizeof(T) == 2 && (D & 7) == 0 && d0 + 8 <= D) {
    \\  const size_t xo = size_t(l) * 4 * D + d0;
    \\  const uint4 r0 = *(const device uint4*)(x + xo);
    \\  const uint4 r1 = *(const device uint4*)(x + xo + D);
    \\  const uint4 r2 = *(const device uint4*)(x + xo + 2 * D);
    \\  const uint4 r3 = *(const device uint4*)(x + xo + 3 * D);
    \\  const uint4 ry = *(const device uint4*)(y + size_t(l) * D + d0);
    \\  const uint w0[4] = { r0.x, r0.y, r0.z, r0.w };
    \\  const uint w1[4] = { r1.x, r1.y, r1.z, r1.w };
    \\  const uint w2[4] = { r2.x, r2.y, r2.z, r2.w };
    \\  const uint w3[4] = { r3.x, r3.y, r3.z, r3.w };
    \\  const uint wy[4] = { ry.x, ry.y, ry.z, ry.w };
    \\  uint oq[4][4];
    \\  #pragma clang loop unroll(full)
    \\  for (int p = 0; p < 4; ++p) {
    \\    const float2 fx0 = float2(as_type<float>(w0[p] << 16), as_type<float>(w0[p] & 0xffff0000u));
    \\    const float2 fx1 = float2(as_type<float>(w1[p] << 16), as_type<float>(w1[p] & 0xffff0000u));
    \\    const float2 fx2 = float2(as_type<float>(w2[p] << 16), as_type<float>(w2[p] & 0xffff0000u));
    \\    const float2 fx3 = float2(as_type<float>(w3[p] << 16), as_type<float>(w3[p] & 0xffff0000u));
    \\    const float2 fy  = float2(as_type<float>(wy[p] << 16), as_type<float>(wy[p] & 0xffff0000u));
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float2 p0 = c0[k] * fx0;
    \\      const float2 p1 = c1[k] * fx1;
    \\      const float2 p2 = c2[k] * fx2;
    \\      const float2 p3 = c3[k] * fx3;
    \\      const float2 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
    \\      const bfloat b0 = bfloat(res.x), b1 = bfloat(res.y);
    \\      oq[k][p] = uint(as_type<ushort>(b0)) | (uint(as_type<ushort>(b1)) << 16);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (int k = 0; k < 4; ++k) {
    \\    *(device uint4*)(out + xo + size_t(k) * D) = uint4(oq[k][0], oq[k][1], oq[k][2], oq[k][3]);
    \\  }
    \\  return;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int half_i = 0; half_i < 2; ++half_i) {
    \\  const int dc = d0 + half_i * 4;
    \\  if (dc < D) {
    \\    const size_t xo = size_t(l) * 4 * D + dc;
    \\    const auto x0 = dsv41_ld4(x + xo);
    \\    const auto x1 = dsv41_ld4(x + xo + D);
    \\    const auto x2 = dsv41_ld4(x + xo + 2 * D);
    \\    const auto x3 = dsv41_ld4(x + xo + 3 * D);
    \\    const auto yv = dsv41_ld4(y + size_t(l) * D + dc);
    \\    const float4 fx0 = float4(float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]));
    \\    const float4 fx1 = float4(float(x1[0]), float(x1[1]), float(x1[2]), float(x1[3]));
    \\    const float4 fx2 = float4(float(x2[0]), float(x2[1]), float(x2[2]), float(x2[3]));
    \\    const float4 fx3 = float4(float(x3[0]), float(x3[1]), float(x3[2]), float(x3[3]));
    \\    const float4 fy  = float4(float(yv[0]), float(yv[1]), float(yv[2]), float(yv[3]));
    \\    #pragma clang loop unroll(full)
    \\    for (int k = 0; k < 4; ++k) {
    \\      const float4 p0 = c0[k] * fx0;
    \\      const float4 p1 = c1[k] * fx1;
    \\      const float4 p2 = c2[k] * fx2;
    \\      const float4 p3 = c3[k] * fx3;
    \\      const float4 res = pv[k] * fy + ((p0 + p1) + (p2 + p3));
    \\      *(device metal::vec<T, 4>*)(out + xo + size_t(k) * D) = metal::vec<T, 4>(T(res.x), T(res.y), T(res.z), T(res.w));
    \\    }
    \\  }
    \\}
;

var hc_expand_v4_fp32_def = Def{ .name = "dsv41_hc_expand_v4_fp32", .ins = &.{ "x", "y", "post", "comb" }, .outs = &.{"out"}, .source = HC_EXPAND_V4_FP32_SOURCE, .header = VEC_LOAD_HEADER };

fn fp32ExpandFits(x: A) bool {
    const dt = mlx.mlx_array_dtype(x);
    return dim(x, 2) % 4 == 0 and (dt == .bfloat16 or dt == .float32);
}

pub fn hcExpandFused(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    if (hc_expand_fp32) {
        if (fp32ExpandFits(x) and mlx.mlx_array_dtype(x) == mlx.mlx_array_dtype(y)) return hcExpandFp32(sc, x, y, post, comb);
        return model.hcExpandOps(sc, x, y, post, comb);
    }
    return hcExpandLaunch(sc, x, y, post, comb, true);
}

fn hcExpandFp32(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    const dt = mlx.mlx_array_dtype(x);
    const chunks = (dim(x, 2) + 7) / 8;
    var o: [1]A = undefined;
    try launch(sc, &hc_expand_v4_fp32_def, &.{ x, y, post, comb }, &.{.{ .shape = mlx.getShape(x), .dt = dt }}, .{ (chunks + 255) / 256 * 256, dim(x, 0), 1 }, .{ 256, 1, 1 }, &.{}, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// The same bytes with a thread a column writing all four copies: the previous grid, kept for the microbench.
pub fn hcExpandPerColumn(sc: *Scope, x: A, y: A, post: A, comb: A) !A {
    return hcExpandLaunch(sc, x, y, post, comb, false);
}

fn hcExpandLaunch(sc: *Scope, x: A, y: A, post: A, comb: A, per_element: bool) !A {
    const L = dim(x, 0);
    const D = dim(x, 2);
    const dt = mlx.mlx_array_dtype(x);
    var o: [1]A = undefined;
    const grid: Grid = .{ (D + 255) / 256 * 256, L, if (per_element) 4 else 1 };
    try launch(sc, &hc_expand_def, &.{ x, y, post, comb }, &.{.{ .shape = mlx.getShape(x), .dt = dt }}, grid, .{ 256, 1, 1 }, &.{ .{ .name = "HC", .v = 4 }, .{ .name = "COPY", .v = @intFromBool(per_element) } }, &.{.{ .name = "T", .dt = dt }}, &o);
    return o[0];
}

/// Launches the top-k kernels (one threadgroup a row, and chunked) at `topk_tg` threads, halving it until they run.
pub fn probeTopk(gpa: std.mem.Allocator, s: mlx.mlx_stream) !void {
    while (true) {
        probeTopkOnce(gpa, s) catch |e| {
            if (e != error.MlxError or topk_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            topk_tg /= 2;
            continue;
        };
        return;
    }
}

fn probeTopkOnce(gpa: std.mem.Allocator, s: mlx.mlx_stream) !void {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const x = try sc.zeros(&.{ 1, 64 }, .float32);
    const one = try topkIndicesSplit(&sc, x, 4, 1);
    const split = try topkIndicesSplit(&sc, x, 4, 2);
    try sc_mod.evalAll(&.{ one, split });
}

/// Metal caps a register-heavy kernel's threadgroup below 1024 on some GPUs (M1, M2): launches every hyper-connection
/// kernel once at `hc_tg` threads and halves it until they run, then checks `hcExpandFused` against the chain.
pub fn probeHc(gpa: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, D: usize, iters: usize) !void {
    while (true) {
        probeHcOnce(gpa, s, hc, D, iters) catch |e| {
            if (e != error.MlxError or hc_tg <= 32 or !mlx.takeErrorIf("Thread group size")) return e;
            hc_tg /= 2;
            continue;
        };
        break;
    }
    hc_expand_tf32 = hc == 4 and probeHcExpand(gpa, s, D, false);
    hc_expand_fp32 = hc == 4 and D % 4 == 0 and !hc_expand_tf32 and probeHcExpand(gpa, s, D, true);
}

/// The fused expand against the chain on random streams of both dtypes at a wide and a narrow row count.
fn probeHcExpand(gpa: std.mem.Allocator, s: mlx.mlx_stream, D: usize, fp32: bool) bool {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    return probeHcExpandIn(&sc, D, fp32) catch blk: {
        var buf: [512]u8 = undefined;
        _ = mlx.takeError(&buf);
        break :blk false;
    };
}

fn probeHcExpandIn(sc: *Scope, D: usize, fp32: bool) !bool {
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5, 48 }) |L| {
        const d: c_int = ci(D);
        const x = try sc.astype(try randn(sc, &.{ L, 4, d }, .float32, 171, 1.5), dt);
        const y = try sc.astype(try randn(sc, &.{ L, d }, .float32, 172, 1.0), dt);
        const post = try randn(sc, &.{ L, 4 }, .float32, 173, 0.7);
        const comb = try randn(sc, &.{ L, 4, 4 }, .float32, 174, 0.5);
        const want = try sc_mod.hostF32(try sc.astype(try model.hcExpandOps(sc, x, y, post, comb), .float32));
        const got = try sc_mod.hostF32(try sc.astype(if (fp32) try hcExpandFp32(sc, x, y, post, comb) else try hcExpandLaunch(sc, x, y, post, comb, true), .float32));
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got))) return false;
    };
    return true;
}

fn probeHcOnce(gpa: std.mem.Allocator, s: mlx.mlx_stream, hc: usize, D: usize, iters: usize) !void {
    var sc = Scope.init(gpa, s);
    defer sc.deinit();
    const dt = mlx.mlx_dtype.bfloat16;
    const mix = (2 + hc) * hc;
    const x = try sc.zeros(&.{ 1, ci(hc), ci(D) }, dt);
    const hw = HcWeights{ .fn_w = try sc.zeros(&.{ ci(mix), ci(hc * D) }, .float32), .scale = try sc.zeros(&.{3}, .float32), .base = try sc.zeros(&.{ci(mix)}, .float32) };
    const cpre = try sc.zeros(&.{ 1, ci(hc) }, .float32);
    const w = try sc.zeros(&.{ci(D)}, dt);
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    const plain = try hcStage(&sc, x, null, cpre, w, hw, eps);
    const y = try sc.zeros(&.{ 1, ci(D) }, dt);
    const prev = HcSplit{ .pre = cpre, .post = try sc.zeros(&.{ 1, ci(hc) }, .float32), .comb = try sc.zeros(&.{ 1, ci(hc), ci(hc) }, .float32) };
    const expanded = try hcStage(&sc, x, .{ .y = y, .prev = .{ .split = prev } }, sc_mod.none, w, hw, eps);
    const expanded_z = try hcStage(&sc, x, .{ .y = y, .prev = .{ .z = .{ .z = plain.z, .iters = iters } } }, sc_mod.none, w, hw, eps);
    const wide_z = try hcMix(&sc, x, hw, eps);
    const wide = try hcNorm(&sc, wide_z, x, cpre, w, iters, eps);
    const sp = try hcSplitZ(&sc, plain.z, hc, iters, eps);
    try sc_mod.evalAll(&.{ plain.h, expanded.h, expanded.x1, expanded_z.h, expanded_z.x1, wide.h, wide.sp.comb, sp.comb });
}

// ── Engram ───────────────────────────────────────────────────────────────

/// The threads MLX's sum gives a contiguous row of `n` floats (`threadgroup_size_from_row_size`); at 64 or fewer one
/// thread adds the row in order (`row_reduce_small`).
fn mlxRowReduceThreads(n: usize) usize {
    if (n <= 64) return 1;
    if (n <= 512) return 32;
    if (n <= 1024) return 128;
    return @min(1024, ((n + 3) / 4 + 31) / 32 * 32);
}

/// `engramGateOps` for one (row l, copy j) of the stream `x` [L, hc, D], `kv` the `wkv` rows [L, (hc + 1) * D]: the
/// three row sums in MLX's order (`mlxRowReduceThreads`: each thread its 4-wide blocks then its tail, simd sums, then
/// the simdgroup partials), then every op of the chain in its order, uncontracted, so the bits are the chain's.
/// cst = {1 / D, eps, 1 / sqrt(D)}.
fn engramSource(comptime ablated: bool) [:0]const u8 {
    return
    \\#pragma clang fp contract(off)
    \\const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
    \\const int HC = qk_shape[0], D = qk_shape[1];
    \\const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
    \\using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;
    \\
    ++ (if (ablated)
        \\auto value = [&](float v, int c) { return float(KElem(v - projection[l] * dir[c])); };
        \\
    else
        \\auto value = [&](float v, int c) { return v; };
        \\
    ) ++
        \\threadgroup float part[3][32];
        \\threadgroup float gate_s;
        \\float sh = 0.0f, sk = 0.0f, sd = 0.0f;
        \\const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
        \\const bool cached = (D <= TG * 8);
        \\float h_buf[8];
        \\for (int b = 0; b <= blocks; ++b) {
        \\  const int c0 = b * TG * 4 + int(t) * 4;
        \\  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\  if (n == 4 && (D & 3) == 0) {
        \\    const metal::vec<OT, 4> xv = dsv41_ld4(x + xo + c0);
        \\    const metal::vec<KElem, 4> kv4 = dsv41_ld4(kv + ko + c0);
        \\    const float4 qv = dsv41_ld4(qk + size_t(j) * D + c0);
        \\    #pragma clang loop unroll(full)
        \\    for (int i = 0; i < 4; ++i) {
        \\      const float hv = float(xv[i]), kk = float(kv4[i]);
        \\      if (cached) h_buf[b * 4 + i] = hv;
        \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
        \\      const float p = hq * kk;
        \\      sh = h2 + sh;
        \\      sk = k2 + sk;
        \\      sd = p + sd;
        \\    }
        \\  } else {
        \\    for (int i = 0; i < n; ++i) {
        \\      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
        \\      if (cached) h_buf[b * 4 + i] = hv;
        \\      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
        \\      const float p = hq * kk;
        \\      sh = h2 + sh;
        \\      sk = k2 + sk;
        \\      sd = p + sd;
        \\    }
        \\  }
        \\}
        \\if (TG > 1) {
        \\  sh = metal::simd_sum(sh);
        \\  sk = metal::simd_sum(sk);
        \\  sd = metal::simd_sum(sd);
        \\}
        \\if (TG > 32) {
        \\  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  const bool own = int(t) < TG / 32;
        \\  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
        \\  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
        \\  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
        \\}
        \\if (t == 0) {
        \\  const float mh = sh * cst[0], mk = sk * cst[0];
        \\  const float eh = mh + cst[1], ek = mk + cst[1];
        \\  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
        \\  const float rr = rh * rk;
        \\  const float d1 = sd * rr;
        \\  const float dot = d1 * cst[2];
        \\  const float ad = metal::abs(dot);
        \\  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
        \\  const float s = dot < 0.0f ? -mg : mg;
        \\  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
        \\  gate_s = s < 0.0f ? y : 1.0f - y;
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const float g = gate_s;
        \\if (cached) {
        \\  for (int b = 0; b <= blocks; ++b) {
        \\    const int c0 = b * TG * 4 + int(t) * 4;
        \\    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
        \\    if (n == 4 && (D & 3) == 0) {
        \\      const metal::vec<KElem, 4> vv = dsv41_ld4(kv + vo + c0);
        \\      metal::vec<OT, 4> ov;
        \\      #pragma clang loop unroll(full)
        \\      for (int i = 0; i < 4; ++i) ov[i] = OT(h_buf[b * 4 + i] + g * value(float(vv[i]), c0 + i));
        \\      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
        \\    } else {
        \\      for (int i = 0; i < n; ++i) {
        \\        const float gv = g * value(float(kv[vo + c0 + i]), c0 + i);
        \\        out[xo + c0 + i] = OT(h_buf[b * 4 + i] + gv);
        \\      }
        \\    }
        \\  }
        \\} else {
        \\  for (int c = t; c < D; c += TG) {
        \\    const float gv = g * value(float(kv[vo + c]), c);
        \\    out[xo + c] = OT(float(x[xo + c]) + gv);
        \\  }
        \\}
    ;
}

var engram_def = Def{ .name = "dsv41_engram", .ins = &.{ "x", "kv", "qk", "cst" }, .outs = &.{"out"}, .source = engramSource(false), .header = VEC_LOAD_HEADER };
var engram_abl_def = Def{ .name = "dsv41_engram_abl", .ins = &.{ "x", "kv", "qk", "cst", "dir", "projection" }, .outs = &.{"out"}, .source = engramSource(true), .header = VEC_LOAD_HEADER };
/// The Engram gate on the stream `x` `[L, hc, D]` from the `wkv` rows `kv` and `qk` `[hc, D]` (f32): the stream plus
/// the gated shared value, in `x`'s dtype.
pub fn engramGate(sc: *Scope, x: A, kv: A, qk: A, eps: f32) !A {
    return engramGateWith(sc, x, kv, qk, eps, null);
}

pub fn engramGateWith(sc: *Scope, x: A, kv: A, qk: A, eps: f32, ab: ?struct { dir: A, projection: A }) !A {
    const D = dim(x, 2);
    const tg = mlxRowReduceThreads(D);
    const dt = mlx.mlx_array_dtype(x);
    const cst = try f32Const(sc, &.{ @floatCast(1.0 / @as(f64, @floatFromInt(D))), eps, 1.0 / @sqrt(@as(f32, @floatFromInt(D))) });
    var o: [1]A = undefined;
    const inputs = [_]A{ x, kv, qk, cst, if (ab) |a| a.dir else qk, if (ab) |a| a.projection else cst };
    try launch(sc, if (ab != null) &engram_abl_def else &engram_def, inputs[0..if (ab != null) @as(usize, 6) else 4], &.{.{ .shape = mlx.getShape(x), .dt = dt }}, .{ tg, dim(x, 1), dim(x, 0) }, .{ tg, 1, 1 }, &.{}, &.{.{ .name = "OT", .dt = dt }}, &o);
    return o[0];
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;
const model = @import("dsv41_model.zig");
const Config = @import("dsv41_config.zig").Config;

pub fn randn(sc: *Scope, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64, std_dev: f32) !A {
    var key = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_random_key(&key, seed));
    _ = try sc.keep(key);
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_random_normal(&o, shape.ptr, shape.len, dt, 0, std_dev, key, sc.s), &o);
}

fn quantize(sc: *Scope, w: A, bits: c_int, mode: [*:0]const u8) !Quant {
    var vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_quantize(&vec, w, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, sc_mod.none, sc.s));
    var q = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&q, vec, 0));
    _ = try sc.keep(q);
    var s = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&s, vec, 1));
    _ = try sc.keep(s);
    return .{ .w = q, .s = s };
}

/// The f32 values a quantized array stands for, exactly (e2m1/e4m3 times a power of two).
fn dequantHost(sc: *Scope, q: Quant, bits: c_int, mode: [*:0]const u8) ![]const f32 {
    var o = mlx.mlx_array_new();
    const d = try sc.res(mlx.mlx_dequantize(&o, q.w, q.s, sc_mod.none, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(bits), mode, sc_mod.none, .{ .value = .float32, .has_value = true }, sc.s), &o);
    return sc_mod.hostF32(d);
}

fn hostOf(sc: *Scope, a: A) ![]const f32 {
    return sc_mod.hostF32(try sc.astype(a, .float32));
}

/// Max |got - want| / peak(|want|), the error measure of every kernel test below.
fn relErr(got: []const f32, want: []const f64) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - w);
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

fn expectLe(label: []const u8, got: f64, bound: f64) !void {
    if (got <= bound) return;
    std.debug.print("{s}: {e} > {e}\n", .{ label, got, bound });
    return error.KernelOutsideBar;
}

const F32_ULP: f64 = 0x1p-23;
const NO_WORSE_ULPS = 16;

/// `got` is no worse than `reference` plus the rounding noise of two f32 results, both relative to the peak.
fn expectNoWorse(label: []const u8, got: f64, reference: f64) !void {
    return expectLe(label, got, reference + NO_WORSE_ULPS * F32_ULP);
}

fn relErrF(got: []const f32, want: []const f32) f64 {
    var peak: f64 = 1e-30;
    for (want) |v| peak = @max(peak, @abs(v));
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - @as(f64, w));
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
    }
    return worst / peak;
}

const FfnCase = struct {
    d: usize = 5120,
    inter: usize = 2304,
    experts: usize = 12,
    topk: usize = 6,
    hc: usize = 4,
    limit: f32 = 10,
};

const FfnData = struct {
    x: A,
    res: A,
    post: A,
    comb: A,
    idx: A,
    wts: A,
    e: Experts,
    sh: SharedLins,
    c: FfnCase,
};

fn ffnData(sc: *Scope, c: FfnCase, dt: mlx.mlx_dtype) !FfnData {
    const d: c_int = ci(c.d);
    const n: c_int = ci(c.inter);
    const E: c_int = ci(c.experts);
    const wstd: f32 = 0.05;
    const f32t = mlx.mlx_dtype.float32;
    const e = Experts{
        .gate = try quantize(sc, try randn(sc, &.{ E, n, d }, f32t, 11, wstd), 4, "mxfp4"),
        .up = try quantize(sc, try randn(sc, &.{ E, n, d }, f32t, 12, wstd), 4, "mxfp4"),
        .down = try quantize(sc, try randn(sc, &.{ E, d, n }, f32t, 13, wstd), 4, "mxfp4"),
    };
    const sh = SharedLins{
        .gate = try quantize(sc, try randn(sc, &.{ n, d }, f32t, 14, wstd), 8, "mxfp8"),
        .up = try quantize(sc, try randn(sc, &.{ n, d }, f32t, 15, wstd), 8, "mxfp8"),
        .down = try quantize(sc, try randn(sc, &.{ d, n }, f32t, 16, wstd), 8, "mxfp8"),
    };
    var picks: [8]i32 = undefined;
    var wv: [8]f32 = undefined;
    for (0..c.topk) |i| {
        picks[i] = @intCast((i * 5 + 3) % c.experts);
        wv[i] = 0.4 + 0.15 * @as(f32, @floatFromInt(i));
    }
    const hc: c_int = ci(c.hc);
    return .{
        .x = try sc.astype(try randn(sc, &.{ 1, d }, f32t, 17, 2.0), dt),
        .res = try sc.astype(try randn(sc, &.{ 1, hc, d }, f32t, 18, 1.5), dt),
        .post = try randn(sc, &.{ 1, hc }, f32t, 19, 0.7),
        .comb = try randn(sc, &.{ 1, hc, hc }, f32t, 20, 0.5),
        .idx = try sc.ints(picks[0..c.topk], &.{ 1, ci(c.topk) }),
        .wts = try sc.floats(wv[0..c.topk], &.{ 1, ci(c.topk) }),
        .e = e,
        .sh = sh,
        .c = c,
    };
}

/// The composed chain `dsv41_model.moe` and `block` run around one token's FFN: `routedSum`, the shared
/// expert, and the hyper-connection expand.
fn composedFfn(sc: *Scope, f: *const FfnData, dt: mlx.mlx_dtype) !A {
    var cfg = Config{};
    cfg.swiglu_limit = f.c.limit;
    const banks = model.BankSet{
        .gate = .{ .w = f.e.gate.w, .s = f.e.gate.s },
        .up = .{ .w = f.e.up.w, .s = f.e.up.s },
        .down = .{ .w = f.e.down.w, .s = f.e.down.s },
    };
    const routed = try model.routedSum(sc, &cfg, dt, f.x, banks, f.idx, f.wts);
    const g = try (model.Lin{ .w = f.sh.gate.w, .s = f.sh.gate.s }).apply(sc, f.x);
    const u = try (model.Lin{ .w = f.sh.up.w, .s = f.sh.up.s }).apply(sc, f.x);
    const sy = try (model.Lin{ .w = f.sh.down.w, .s = f.sh.down.s }).apply(sc, try sc.astype(try model.clampedSwiglu(sc, g, u, f.c.limit), dt));
    const y = try sc.astype(try sc.add(routed, try sc.astype(sy, .float32)), dt);
    return model.hcExpandOps(sc, f.res, y, f.post, f.comb);
}

/// The FFN in f64 from the exact dequantized weights and the same inputs, no rounding between stages.
fn truthFfn(sc: *Scope, f: *const FfnData, out: []f64) !void {
    const gpa = testing.allocator;
    const d = f.c.d;
    const n = f.c.inter;
    const hc = f.c.hc;
    const gw = try dequantHost(sc, f.e.gate, 4, "mxfp4");
    const uw = try dequantHost(sc, f.e.up, 4, "mxfp4");
    const dw = try dequantHost(sc, f.e.down, 4, "mxfp4");
    const sg = try dequantHost(sc, f.sh.gate, 8, "mxfp8");
    const su = try dequantHost(sc, f.sh.up, 8, "mxfp8");
    const sd = try dequantHost(sc, f.sh.down, 8, "mxfp8");
    const x = try hostOf(sc, f.x);
    const picks = try sc_mod.hostI32(f.idx);
    const wts = try sc_mod.hostF32(f.wts);
    const post = try sc_mod.hostF32(f.post);
    const comb = try sc_mod.hostF32(f.comb);
    const res = try hostOf(sc, f.res);
    const acts = try gpa.alloc(f64, (f.c.topk + 1) * n);
    defer gpa.free(acts);
    const swiglu = struct {
        fn at(g_: f64, u_: f64, lim: f64) f64 {
            const g = @min(g_, lim);
            const u = std.math.clamp(u_, -lim, lim);
            return g / (1.0 + @exp(-g)) * u;
        }
    }.at;
    for (0..f.c.topk + 1) |e| {
        const routed = e < f.c.topk;
        for (0..n) |r| {
            var g: f64 = 0;
            var u: f64 = 0;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * n + r) * d else r * d;
            const gp = if (routed) gw else sg;
            const up = if (routed) uw else su;
            for (0..d) |k| {
                g += @as(f64, x[k]) * gp[base + k];
                u += @as(f64, x[k]) * up[base + k];
            }
            acts[e * n + r] = swiglu(g, u, f.c.limit) * (if (routed) @as(f64, wts[e]) else 1.0);
        }
    }
    const y = try gpa.alloc(f64, d);
    defer gpa.free(y);
    for (0..d) |r| {
        var s: f64 = 0;
        for (0..f.c.topk + 1) |e| {
            const routed = e < f.c.topk;
            const base = if (routed) (@as(usize, @intCast(picks[e])) * d + r) * n else r * n;
            const wp = if (routed) dw else sd;
            for (0..n) |k| s += acts[e * n + k] * wp[base + k];
        }
        y[r] = s;
    }
    for (0..hc) |i| for (0..d) |c| {
        var acc: f64 = @as(f64, post[i]) * y[c];
        for (0..hc) |j| acc += @as(f64, comb[j * hc + i]) * res[j * d + c];
        out[i * d + c] = acc;
    };
}

fn kernelFfn(sc: *Scope, f: *const FfnData) !A {
    const inds = try sc.reshape(f.idx, &.{ci(f.c.topk)});
    const wts = try sc.reshape(f.wts, &.{ci(f.c.topk)});
    const act = try moeGateUp(sc, f.x, f.e, f.sh, inds, wts, f.c.limit);
    return moeDownExpand(sc, act, f.e, f.sh, inds, f.res, try sc.reshape(f.post, &.{ci(f.c.hc)}), try sc.reshape(f.comb, &.{ ci(f.c.hc), ci(f.c.hc) }));
}

test "dsv41 moe decode: the gate-up and down-expand kernels are no further from the f64 truth than the composed chain, f32 sums in another order" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const f = try ffnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, f.c.hc * f.c.d);
    defer testing.allocator.free(truth);
    try truthFfn(&sc, &f, truth);
    const want = try composedFfn(&sc, &f, .float32);
    const got = try kernelFfn(&sc, &f);
    const err_kernel = relErr(try hostOf(&sc, got), truth);
    const err_composed = relErr(try hostOf(&sc, want), truth);
    try expectLe("kernel vs truth", err_kernel, 1e-5);
    try expectNoWorse("kernel vs composed's error", err_kernel, err_composed);
}

test "dsv41 moe decode: in bf16 the kernels give the composed chain's stream to a few bf16 ulps" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const f = try ffnData(&sc, .{}, .bfloat16);
    const want = try hostOf(&sc, try composedFfn(&sc, &f, .bfloat16));
    const got = try hostOf(&sc, try kernelFfn(&sc, &f));
    try expectLe("kernel vs composed", relErrF(got, want), 1.0 / 128.0);
}

test "dsv41 gate: the router logits are no further from the f64 truth than the f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const D = 5120;
    const w = try randn(&sc, &.{ E, D }, .float32, 31, 0.05);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const x = try sc.astype(try randn(&sc, &.{ 3, D }, .float32, 32, 3.0), dt);
        const got = try hostOf(&sc, try gateLogits(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(try sc.astype(x, .float32), try sc.t2(w)));
        const xh = try hostOf(&sc, x);
        const wh = try sc_mod.hostF32(w);
        const truth = try testing.allocator.alloc(f64, 3 * E);
        defer testing.allocator.free(truth);
        for (0..3) |l| for (0..E) |e| {
            var s: f64 = 0;
            for (0..D) |k| s += @as(f64, xh[l * D + k]) * wh[e * D + k];
            truth[l * E + e] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn composedRoute(sc: *Scope, logits: A, bias: A, k: usize, norm: bool, scale: f32) !Routes {
    const scores = try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0)));
    const idx = try sc.astype(try sc.topkIdx(try sc.add(scores, bias), k), .int32);
    var wts = try sc.takeAlong(scores, idx, -1);
    if (norm and k > 1) wts = try sc.div(wts, try sc.add(try sc.sum(wts, -1, true), try sc.f(1e-20)));
    return .{ .idx = idx, .wts = try sc.mul(wts, try sc.f(scale)) };
}

test "dsv41 route: the experts are the composed chain's, their weights its scores to f32 rounding, with and without normalizing" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const E = 384;
    const K = 6;
    const L = 5;
    const logits = try randn(&sc, &.{ L, E }, .float32, 41, 2.5);
    const bias = try randn(&sc, &.{ 1, E }, .float32, 42, 0.3);
    for ([_]bool{ true, false }) |norm| {
        const want = try composedRoute(&sc, logits, bias, K, norm, 1.5);
        const got = try route(&sc, logits, bias, K, norm, 1.5);
        const gi = try sc_mod.hostI32(try sc.astype(got.idx, .int32));
        const wi = try sc_mod.hostI32(want.idx);
        const gw = try sc_mod.hostF32(got.wts);
        const ww = try sc_mod.hostF32(want.wts);
        for (0..L) |l| for (0..K) |r| {
            const e = gi[l * K + r];
            const at = for (0..K) |q| {
                if (wi[l * K + q] == e) break q;
            } else return error.RouteExpertMissing;
            try testing.expectApproxEqRel(ww[l * K + at], gw[l * K + r], 2e-6);
        };
    }
}

test "dsv41 route split: the router and the hc split in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const eps = try hcEps(&sc, 1e-6, 1e-6);
    for ([_]usize{ 384, 256, 40 }) |E| for ([_]usize{ 1, 2, 5, 16 }) |L| for ([_]f32{ 0.3, 4.0 }) |mag| {
        const logits = try randn(&sc, &.{ ci(L), ci(E) }, .float32, 41, 2.5);
        const bias = try randn(&sc, &.{ 1, ci(E) }, .float32, 42, 0.3);
        const z = try randn(&sc, &.{ ci(L), 24 }, .float32, 43, mag);
        const k: usize = if (E == 40) 4 else 6;
        const want_r = try route(&sc, logits, bias, k, true, 1.5);
        const want_s = try hcSplitZ(&sc, z, 4, 20, eps);
        const got = try routeSplit(&sc, logits, bias, k, true, 1.5, z, 4, 20, eps);
        try testing.expectEqualSlices(i32, try sc_mod.hostI32(try sc.astype(want_r.idx, .int32)), try sc_mod.hostI32(try sc.astype(got.routes.idx, .int32)));
        try expectBitEqual("route wts", try sc_mod.hostF32(got.routes.wts), try sc_mod.hostF32(want_r.wts));
        try expectBitEqual("split pre", try sc_mod.hostF32(got.split.pre), try sc_mod.hostF32(want_s.pre));
        try expectBitEqual("split post", try sc_mod.hostF32(got.split.post), try sc_mod.hostF32(want_s.post));
        try expectBitEqual("split comb", try sc_mod.hostF32(got.split.comb), try sc_mod.hostF32(want_s.comb));
    };
}

test "dsv41 topk: the picks are the k largest in index order, ties to the lower index" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const n = 1500;
    const k = 512;
    const x = try randn(&sc, &.{ 3, n }, .float32, 51, 1.0);
    const got = try sc_mod.hostI32(try topkIndices(&sc, x, k));
    const want = try sc_mod.hostI32(try sc.astype(try sc.topkIdx(x, k), .int32));
    for (0..3) |l| {
        const w = try testing.allocator.dupe(i32, want[l * k ..][0..k]);
        defer testing.allocator.free(w);
        std.mem.sort(i32, w, {}, std.sort.asc(i32));
        try testing.expectEqualSlices(i32, w, got[l * k ..][0..k]);
    }
    // Every score equal but four large ones and a -inf: the large ones, then the lowest indices.
    var tie: [n]f32 = @splat(1.0);
    for (n - 4..n) |i| tie[i] = 9.0;
    tie[7] = -std.math.inf(f32);
    const t = try sc_mod.hostI32(try topkIndices(&sc, try sc.floats(&tie, &.{ 1, n }), 10));
    try testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 4, 5, n - 4, n - 3, n - 2, n - 1 }, t[0..10]);
}

test "dsv41 topk: the picks do not depend on the threadgroup width" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeTopk(sc.a, sc.s);
    const widest = topk_tg;
    defer topk_tg = widest;
    const k = 100;
    const x = try randn(&sc, &.{ 3, 5000 }, .float32, 52, 1.0);
    const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
    defer testing.allocator.free(want);
    for ([_]usize{ 256, 512, 1024 }) |w| {
        if (w > widest) continue;
        topk_tg = w;
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 4)));
    }
}

test "dsv41 topk split: the chunked picks are the one-threadgroup picks on long rows, ties and -inf included" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const k = 512;
    var prng = std.Random.DefaultPrng.init(0x70b1);
    const rnd = prng.random();
    for ([_]usize{ 4099, 20000, 100003, 262144 }) |n| {
        const L = 3;
        const h = try testing.allocator.alloc(f32, L * n);
        defer testing.allocator.free(h);
        for (h[0..n]) |*v| v.* = rnd.floatNorm(f32);
        // Row 1: eight score levels, so ties run across every chunk edge and the pick cut falls inside one level.
        for (h[n .. 2 * n]) |*v| v.* = @floatFromInt(rnd.uintLessThan(u32, 8));
        // Row 2: all equal but a -inf run and a few large scores in the last chunk.
        @memset(h[2 * n ..][0..n], 1.0);
        @memset(h[2 * n ..][0 .. n / 3], -std.math.inf(f32));
        for (h[3 * n - 5 ..][0..5], 0..) |*v, i| v.* = 9.0 + @as(f32, @floatFromInt(i));
        const x = try sc.floats(h, &.{ L, @intCast(n) });
        const want = try testing.allocator.dupe(i32, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, 1)));
        defer testing.allocator.free(want);
        for ([_]usize{ 2, 3, 8, 32 }) |g| {
            if (n / g < k) continue;
            try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndicesSplit(&sc, x, k, g)));
        }
        try testing.expectEqualSlices(i32, want, try sc_mod.hostI32(try topkIndices(&sc, x, k)));
    }
}

test "dsv41 dense f32x: the product is no further from the f64 truth than the widened f32 matmul" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const N = 1024;
    const K = 5120;
    const x = try randn(&sc, &.{ 2, K }, .float32, 61, 2.0);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |wdt| {
        const w = try sc.astype(try randn(&sc, &.{ N, K }, .float32, 62, 0.04), wdt);
        const got = try hostOf(&sc, try denseF32x(&sc, x, w));
        const comp = try hostOf(&sc, try sc.matmul(x, try sc.t2(w)));
        const xh = try sc_mod.hostF32(x);
        const wh = try hostOf(&sc, w);
        const truth = try testing.allocator.alloc(f64, 2 * N);
        defer testing.allocator.free(truth);
        for (0..2) |l| for (0..N) |n| {
            var s: f64 = 0;
            for (0..K) |k| s += @as(f64, xh[l * K + k]) * wh[n * K + k];
            truth[l * N + n] = s;
        };
        try expectNoWorse("kernel vs truth", relErr(got, truth), relErr(comp, truth));
    }
}

fn expectBitEqual(label: []const u8, got: []const f32, want: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(g))) {
            std.debug.print("{s}[{d}]: want {e} got {e}\n", .{ label, i, w, g });
            return error.NotBitIdentical;
        }
    }
}

test "dsv41 moe act: the clamped SwiGLU times the routing weight is the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const n = 61;
    const N = 2304;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const g = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 71, 6.0), dt);
        const u = try sc.astype(try randn(&sc, &.{ n, 1, N }, .float32, 72, 6.0), dt);
        const w = try randn(&sc, &.{n}, .float32, 73, 0.5);
        const want = try sc.astype(try sc.mul(try model.clampedSwiglu(&sc, g, u, 10), try sc.reshape(w, &.{ n, 1, 1 })), dt);
        const got = try moeAct(&sc, g, u, w, 10);
        try expectBitEqual("moe act", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

test "dsv41 moe combine: unsort, the f32 sum over the slots and the shared add are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 37;
    const k = 6;
    const D = 5120;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 81));
        _ = try sc.keep(key);
        var picks = mlx.mlx_array_new();
        const lo = try sc.i(0);
        const hi = try sc.i(40);
        const flat = try sc.res(mlx.mlx_random_randint(&picks, lo, hi, &[_]c_int{L * k}, 1, .uint32, key, sc.s), &picks);
        var oo = mlx.mlx_array_new();
        const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
        var oi = mlx.mlx_array_new();
        const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
        const dn = try sc.astype(try randn(&sc, &.{ L * k, D }, .float32, 82, 1.0), dt);
        const sh = try sc.astype(try randn(&sc, &.{ L, D }, .float32, 83, 1.0), dt);
        const rows = try sc.reshape(try sc.take(dn, inv, 0), &.{ L, k, D });
        const want = try sc.astype(try sc.add(try sc.sum(try sc.astype(rows, .float32), 1, false), try sc.astype(sh, .float32)), dt);
        const got = try moeCombine(&sc, dn, inv, sh, k);
        try expectBitEqual("moe combine", try hostOf(&sc, got), try hostOf(&sc, want));
    }
}

fn ropeFreqs(sc: *Scope) !A {
    var f: [32]f32 = undefined;
    qat_mod.invFreqs(&f, 64, 65536, 160000, 16, 32, 1);
    return sc.floats(&f, &.{32});
}

fn positions(sc: *Scope, first: i32, n: usize, step: i32) !A {
    var p: [64]i32 = undefined;
    for (0..n) |i| p[i] = first + @as(i32, @intCast(i)) * step;
    return sc.ints(p[0..n], &.{ci(n)});
}

test "dsv41 rope tail: the rotation and the activation round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const cases = [_]struct { shape: []const c_int, qat: RopeQat, inverse: bool }{
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = false },
        .{ .shape = &.{ 5, 64, 512 }, .qat = .none, .inverse = true },
        .{ .shape = &.{ 7, 512 }, .qat = .fp8_ue8m0, .inverse = false },
        .{ .shape = &.{ 7, 512 }, .qat = .fp4_e4m3, .inverse = false },
        .{ .shape = &.{ 3, 64, 128 }, .qat = .fp4_ue8m0, .inverse = false },
    };
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for (cases) |c| {
        const rows: usize = @intCast(c.shape[0]);
        const x = try sc.astype(try randn(&sc, c.shape, .float32, 91, 3.0), dt);
        const pos = try positions(&sc, 1000, rows, 7);
        const rotated = try qat_mod.rotate(&sc, x, freqs, pos, 64, c.inverse);
        const want = switch (c.qat) {
            .none => rotated,
            .fp8_ue8m0 => try qat_mod.qat(&sc, rotated, .fp8_ue8m0, 32),
            .fp4_ue8m0 => try qat_mod.qat(&sc, rotated, .fp4_ue8m0, 32),
            .fp4_e4m3 => try qat_mod.qat(&sc, rotated, .fp4_e4m3, 16),
        };
        const got = try ropeTail(&sc, x, freqs, pos, 64, c.inverse, c.qat, null);
        try expectBitEqual("rope tail", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 kv row: the rms norm, rotation and fp8 round trip are the composed chain's, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| {
        const kv = try sc.astype(try randn(&sc, &.{ 9, 512 }, .float32, 92, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 93, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, 9, 1);
        const normed = try qat_mod.rotate(&sc, try sc.rms(kv, w, 1e-6), freqs, pos, 64, false);
        const want = if (qat) try qat_mod.qat(&sc, normed, .fp8_ue8m0, 32) else normed;
        const got = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("kv row", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 rope kv: the query rotation and the window row in one launch give the two kernels' bytes" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]bool{ true, false }) |qat| for ([_]usize{ 1, 2, 9, 47 }) |L| for ([_]c_int{ 64, 8 }) |H| {
        const li = ci(L);
        const q = try sc.astype(try randn(&sc, &.{ li, H, 512 }, .float32, 191, 3.0), dt);
        const kv = try sc.astype(try randn(&sc, &.{ li, 512 }, .float32, 192, 5.0), dt);
        const w = try sc.astype(try sc.add(try randn(&sc, &.{512}, .float32, 193, 0.3), try sc.f(1.0)), dt);
        const pos = try positions(&sc, 4000, L, 1);
        const want_q = try ropeTail(&sc, q, freqs, pos, 64, false, .none, null);
        const want_kv = try kvRow(&sc, kv, w, freqs, pos, 64, 1e-6, qat);
        const got = try ropeKv(&sc, q, kv, w, freqs, pos, 64, 1e-6, qat);
        try expectBitEqual("rope kv q", try hostOf(&sc, got.q), try hostOf(&sc, want_q));
        try expectBitEqual("rope kv row", try hostOf(&sc, got.kv), try hostOf(&sc, want_kv));
    };
}

const AttnCase = struct {
    heads: usize = 64,
    d: usize = 512,
    window: usize = 128,
    p0: usize = 300,
    n_comp: usize = 100,
    k: usize = 64,
};

const AttnData = struct { q: A, ring: A, comp: A, topk: A, sink: A, c: AttnCase };

fn attnData(sc: *Scope, c: AttnCase, dt: mlx.mlx_dtype) !AttnData {
    var picks: [512]i32 = undefined;
    for (0..c.k) |i| picks[i] = if (i % 11 == 5) -1 else @intCast((i * 7 + 3) % c.n_comp);
    return .{
        .q = try sc.astype(try randn(sc, &.{ 1, ci(c.heads), ci(c.d) }, .float32, 101, 1.5), dt),
        .ring = try sc.astype(try randn(sc, &.{ ci(c.window), ci(c.d) }, .float32, 102, 1.5), dt),
        .comp = try sc.astype(try randn(sc, &.{ ci(c.n_comp), ci(c.d) }, .float32, 103, 1.5), dt),
        .topk = try sc.ints(picks[0..c.k], &.{ 1, ci(c.k) }),
        .sink = try randn(sc, &.{ 1, ci(c.heads), 1 }, .float32, 104, 1.0),
        .c = c,
    };
}

fn decodeArgs(a: *const AttnData, dt: mlx.mlx_dtype, freqs: ?A) DecodeArgs {
    return .{
        .q = a.q,
        .ring = a.ring,
        .comp = a.comp,
        .topk = a.topk,
        .sink = a.sink,
        .p0 = a.c.p0,
        .window = a.c.window,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(a.c.d))),
        .freqs = freqs orelse sc_mod.none,
        .rd = if (freqs != null) 64 else 0,
        .out_dt = dt,
    };
}

/// The decode heads in f64 from the same f32/bf16 values, no rounding between stages.
fn truthAttn(sc: *Scope, a: *const AttnData, out: []f64) !void {
    const gpa = testing.allocator;
    const c = a.c;
    const q = try hostOf(sc, a.q);
    const ring = try hostOf(sc, a.ring);
    const comp = try hostOf(sc, a.comp);
    const picks = try sc_mod.hostI32(a.topk);
    const sink = try sc_mod.hostF32(a.sink);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.d)));
    const lo = if (c.p0 + 1 > c.window) c.p0 + 1 - c.window else 0;
    const rows = try gpa.alloc([]const f32, c.window + c.k);
    defer gpa.free(rows);
    var n: usize = 0;
    for (lo..c.p0 + 1) |p| {
        rows[n] = ring[(p % c.window) * c.d ..][0..c.d];
        n += 1;
    }
    for (picks[0..c.k]) |pk| if (pk >= 0) {
        rows[n] = comp[@as(usize, @intCast(pk)) * c.d ..][0..c.d];
        n += 1;
    };
    const w = try gpa.alloc(f64, n);
    defer gpa.free(w);
    for (0..c.heads) |h| {
        var mx: f64 = sink[h];
        for (rows[0..n], 0..) |r, i| {
            var s: f64 = 0;
            for (0..c.d) |d| s += @as(f64, q[h * c.d + d]) * r[d];
            w[i] = s * scale;
            mx = @max(mx, w[i]);
        }
        var den: f64 = @exp(@as(f64, sink[h]) - mx);
        for (w[0..n]) |*x| {
            x.* = @exp(x.* - mx);
            den += x.*;
        }
        for (0..c.d) |d| {
            var o: f64 = 0;
            for (rows[0..n], 0..) |r, i| o += w[i] * r[d];
            out[h * c.d + d] = o / den;
        }
    }
}

test "dsv41 decode attention: every split count is no further from the f64 truth than the composed core" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const a = try attnData(&sc, .{}, .float32);
    const truth = try testing.allocator.alloc(f64, a.c.heads * a.c.d);
    defer testing.allocator.free(truth);
    try truthAttn(&sc, &a, truth);
    // the composed core over the window rows in position order and the picked compressed rows
    const lo = a.c.p0 + 1 - a.c.window;
    var slots: [128]i32 = undefined;
    for (lo..a.c.p0 + 1, 0..) |p, i| slots[i] = @intCast(p % a.c.window);
    const keys_w = try sc.take(a.ring, try sc.ints(slots[0..a.c.window], &.{ci(a.c.window)}), 0);
    const band = try sc.broadcast(try sc.keep(mlx.mlx_array_new_bool(true)), &.{ 1, ci(a.c.window) });
    const comp = try hostOf(&sc, try model.attnCore(&sc, a.sink, a.q, keys_w, band, a.comp, a.topk, 1.0 / @sqrt(@as(f32, 512)), .float32));
    const err_comp = relErr(comp, truth);
    for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const got = try hostOf(&sc, try attnDecodeSplit(&sc, decodeArgs(&a, .float32, null), splits));
        try expectNoWorse("attn decode vs truth", relErr(got, truth), err_comp);
    }
}

test "dsv41 decode attention: the folded inverse rotation is the rotation of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 4 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        const plain = try attnDecodeSplit(&sc, decodeArgs(&a, dt, null), splits);
        const want = try qat_mod.rotate(&sc, plain, freqs, try positions(&sc, @intCast(a.c.p0), 1, 1), 64, true);
        const got = try attnDecodeSplit(&sc, decodeArgs(&a, dt, freqs), splits);
        try expectBitEqual("attn unrope", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: the folded fp8 round trip is the round trip of the heads, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 4, 5 }) |splits| {
        const a = try attnData(&sc, .{}, dt);
        var args = decodeArgs(&a, dt, freqs);
        const plain = try attnDecodeSplit(&sc, args, splits);
        const want = try qat_mod.qat(&sc, plain, .fp8_ue8m0, 32);
        args.qat_fp8 = true;
        const got = try attnDecodeSplit(&sc, args, splits);
        try expectBitEqual("attn fp8", try hostOf(&sc, got), try hostOf(&sc, want));
    };
}

test "dsv41 decode attention: a block of rows is the rows of single-row blocks, bit for bit, over a ring with slack" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const c: AttnCase = .{ .p0 = 300 };
    var a = try attnData(&sc, c, .bfloat16);
    a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 111, 1.5), .bfloat16);
    a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 112, 1.5), .bfloat16);
    var picks: [rows * 64]i32 = undefined;
    for (0..rows) |r| for (0..c.k) |i| {
        picks[r * c.k + i] = if ((i + r) % 11 == 5) -1 else @intCast((i * 7 + r * 5 + 3) % c.n_comp);
    };
    a.topk = try sc.ints(&picks, &.{ rows, ci(c.k) });
    var args = decodeArgs(&a, .bfloat16, freqs);
    const got = try hostOf(&sc, try attnDecode(&sc, args));
    const row = c.heads * c.d;
    for (0..rows) |r| {
        args.q = try sc.slice(a.q, 0, r, r + 1);
        args.topk = try sc.slice(a.topk, 0, r, r + 1);
        args.p0 = c.p0 + r;
        try expectBitEqual("attn rows", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
    }
}

test "dsv41 decode attention: a verify block's row is its one-row step's bits when the block carries more compressed picks (release shape, two splits)" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const freqs = try ropeFreqs(&sc);
    const rows = 6;
    const ratio = 1;
    // Rows at 188 cross from one split to two inside the block; at 200 every row takes two, split where its own picks end.
    for ([_]usize{ 188, 200 }) |p0| {
        const c: AttnCase = .{ .p0 = p0, .n_comp = (p0 + rows) / ratio };
        var a = try attnData(&sc, c, .bfloat16);
        a.q = try sc.astype(try randn(&sc, &.{ rows, ci(c.heads), ci(c.d) }, .float32, 121, 1.5), .bfloat16);
        a.ring = try sc.astype(try randn(&sc, &.{ ci(c.window + 16), ci(c.d) }, .float32, 122, 1.5), .bfloat16);
        // As the indexer hands them over below its cap: every reachable group in ascending order, -1 past the row's own.
        const kw = c.n_comp;
        var picks: [rows * 256]i32 = undefined;
        for (0..rows) |r| for (0..kw) |i| {
            picks[r * kw + i] = if (i < (p0 + r + 1) / ratio) @intCast(i) else -1;
        };
        a.topk = try sc.ints(picks[0 .. rows * kw], &.{ rows, ci(kw) });
        var args = decodeArgs(&a, .bfloat16, freqs);
        args.ratio = ratio;
        const got = try hostOf(&sc, try attnDecode(&sc, args));
        const row = c.heads * c.d;
        for (0..rows) |r| {
            const k = (p0 + r + 1) / ratio;
            args.q = try sc.slice(a.q, 0, r, r + 1);
            args.topk = try sc.slice(try sc.slice(a.topk, 0, r, r + 1), 1, 0, k);
            args.p0 = p0 + r;
            try expectBitEqual("attn verify row", got[r * row ..][0..row], try hostOf(&sc, try attnDecode(&sc, args)));
        }
    }
}

test "dsv41 wide attention: the f16 core gives the f32 chain's heads at the release's span shape" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const L = 256;
    const H = 64;
    const D = 512;
    const window = 128;
    const wp = 127;
    const K = 512;
    const n_comp = 700;
    const q = try sc.astype(try randn(&sc, &.{ L, H, D }, .float32, 111, 1.5), .bfloat16);
    const keys = try sc.astype(try randn(&sc, &.{ wp + L, D }, .float32, 112, 1.5), .bfloat16);
    const comp = try sc.astype(try randn(&sc, &.{ n_comp, D }, .float32, 113, 1.5), .bfloat16);
    const sink = try randn(&sc, &.{ 1, H, 1 }, .float32, 114, 1.0);
    var picks: [L * K]i32 = undefined;
    for (0..L) |l| for (0..K) |i| {
        picks[l * K + i] = if ((l + i) % 9 == 4) -1 else @intCast((i * 3 + l) % n_comp);
    };
    const topk = try sc.ints(&picks, &.{ L, K });
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const qpos = try sc.add(try sc.reshape(try sc.arange(0, L), &.{ L, 1 }), try sc.i(wp));
    const kpos = try sc.reshape(try sc.arange(0, wp + L), &.{ 1, wp + L });
    const band = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_less_equal, kpos, qpos), try sc.op2(mlx.mlx_greater, kpos, try sc.sub(qpos, try sc.i(window))));
    const want = try hostOf(&sc, try model.attnCore(&sc, sink, q, keys, band, comp, topk, scale, .bfloat16));
    const got = try hostOf(&sc, try attnWide(&sc, sink, q, keys, wp, window, comp, topk, scale, .bfloat16));
    try expectLe("f16 core vs f32 chain", relErrF(got, want), 1.0 / 64.0);
}

fn composedIndexScores(sc: *Scope, q: A, keys: A, w: A, wscale: f32, p0: usize, ratio: usize) !A {
    const L = dim(q, 0);
    const ih = dim(q, 1);
    const nb = dim(keys, 0);
    const weights = try sc.mul(try sc.astype(w, .float32), try sc.f(wscale));
    const dots = try sc.reshape(try sc.matmul(try sc.reshape(q, &.{ ci(L * ih), ci(dim(q, 2)) }), try sc.t2(try sc.astype(keys, .float32))), &.{ ci(L), ci(ih), ci(nb) });
    const s = try sc.sum(try sc.mul(try sc.maximum(dots, try sc.f(0)), try sc.expand(weights, 2)), 1, false);
    var lens: [64]i32 = undefined;
    for (0..L) |l| lens[l] = @intCast((p0 + l + 1) / ratio);
    const seen = try sc.ints(lens[0..L], &.{ ci(L), 1 });
    return sc.where(try sc.lt(try sc.reshape(try sc.arange(0, nb), &.{ 1, ci(nb) }), seen), s, try sc.f(-std.math.inf(f32)));
}

test "dsv41 index scores: the scalar and the matrix kernels are no further from the f64 truth than the composed chain, -inf past the groups seen" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 64;
    const IHD = 128;
    const nb = 1500;
    const ratio = 4;
    for ([_]struct { L: usize, p0: usize, tile: bool }{ .{ .L = 1, .p0 = 5000, .tile = false }, .{ .L = 40, .p0 = 5000, .tile = true }, .{ .L = 40, .p0 = 5000, .tile = false } }) |c| {
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(c.L), IH, IHD }, .float32, 121, 1.5), .bfloat16), .float32);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 122, 1.5), .bfloat16);
        const w = try sc.astype(try randn(&sc, &.{ ci(c.L), IH }, .float32, 123, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const got = try hostOf(&sc, if (c.tile) try indexScoresTile(&sc, q, keys, w, wscale, c.p0, ratio, 0) else try indexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const comp = try hostOf(&sc, try composedIndexScores(&sc, q, keys, w, wscale, c.p0, ratio));
        const qh = try sc_mod.hostF32(q);
        const kh = try hostOf(&sc, keys);
        const wh = try hostOf(&sc, w);
        const truth = try testing.allocator.alloc(f64, c.L * nb);
        defer testing.allocator.free(truth);
        var gv: std.ArrayList(f32) = .empty;
        defer gv.deinit(testing.allocator);
        var cv: std.ArrayList(f32) = .empty;
        defer cv.deinit(testing.allocator);
        var tv: std.ArrayList(f64) = .empty;
        defer tv.deinit(testing.allocator);
        for (0..c.L) |l| for (0..nb) |n| {
            const seen = (c.p0 + l + 1) / ratio;
            const i = l * nb + n;
            if (n >= seen) {
                try testing.expect(std.math.isNegativeInf(got[i]) and std.math.isNegativeInf(comp[i]));
                continue;
            }
            var s: f64 = 0;
            for (0..IH) |h| {
                var d: f64 = 0;
                for (0..IHD) |j| d += @as(f64, qh[(l * IH + h) * IHD + j]) * kh[n * IHD + j];
                s += @as(f64, wh[l * IH + h]) * wscale * @max(d, 0);
            }
            try gv.append(testing.allocator, got[i]);
            try cv.append(testing.allocator, comp[i]);
            try tv.append(testing.allocator, s);
        };
        try expectNoWorse("index scores vs truth", relErr(gv.items, tv.items), relErr(cv.items, tv.items));
    }
}

test "dsv41 index scores: key slices scored at their offset are the whole list's columns bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const IH = 32;
    const IHD = 128;
    const L = 40;
    const nb = 2000;
    const ratio = 2;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const q = try sc.astype(try randn(&sc, &.{ L, IH, IHD }, .float32, 141, 1.5), dt);
        const keys = try sc.astype(try randn(&sc, &.{ nb, IHD }, .float32, 142, 1.5), dt);
        const w = try sc.astype(try randn(&sc, &.{ L, IH }, .float32, 143, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, IHD)) / @sqrt(@as(f32, IH));
        const p0 = 1700;
        const whole = try hostOf(&sc, try indexScoresTile(&sc, q, keys, w, wscale, p0, ratio, 0));
        var t0: usize = 0;
        while (t0 < nb) : (t0 += 640) {
            const t1 = @min(nb, t0 + 640);
            const part = try hostOf(&sc, try indexScoresTile(&sc, q, try sc.slice(keys, 0, t0, t1), w, wscale, p0, ratio, t0));
            for (0..L) |l| for (t0..t1) |n| {
                try testing.expectEqual(@as(u32, @bitCast(whole[l * nb + n])), @as(u32, @bitCast(part[l * (t1 - t0) + n - t0])));
            };
        }
    }
}

test "dsv41 index scores: the scalar kernel over packed keys gives the unpacked keys' scores bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const ratio = 1;
    // A few keys, one scale byte a key: arrays MLX passes in the constant address space.
    for ([_]struct { ih: usize, ihd: usize }{ .{ .ih = 32, .ihd = 128 }, .{ .ih = 8, .ihd = 32 } }) |g| for ([_]usize{ 4, 1537 }) |nb| for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 2, 3, 4, 5, 8, 16 }) |L| {
        const x = try qat_mod.qat(&sc, try sc.astype(try randn(&sc, &.{ ci(nb), ci(g.ihd) }, .float32, 151, 2.0), dt), .fp4_ue8m0, 32);
        const packed_keys = try qat_mod.packFp4(&sc, x, .fp4_ue8m0, 32);
        const keys = try qat_mod.unpackFp4(&sc, packed_keys, .fp4_ue8m0, 32, dt);
        const q = try sc.astype(try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih), ci(g.ihd) }, .float32, 152, 1.5), .bfloat16), .float32);
        const w = try sc.astype(try randn(&sc, &.{ ci(L), ci(g.ih) }, .float32, 153, 1.0), .bfloat16);
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(g.ihd))) / @sqrt(@as(f32, @floatFromInt(g.ih)));
        const p0 = nb - 1;
        const want = try hostOf(&sc, try indexScores(&sc, q, keys, w, wscale, p0, ratio));
        const got = try hostOf(&sc, try indexScoresPacked(&sc, q, packed_keys.codes, packed_keys.scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    };
}

test "dsv41 index scores: the integer matrix kernel gives the packed scalar kernel's scores bit for bit" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    // key_cycle 7 keeps every key on the matrix path (spreads <= 6, q <= 3), 12 mixes in keys the scalar loop must take,
    // and a q without an FP4 grid or one 15 binades wide sends its row to the scalar loop whole.
    for ([_]usize{ 1, 4, 6, 16 }) |rows| for ([_]usize{ 1, 2 }) |ratio| for ([_]usize{ 7, 12 }) |key_cycle| {
        try testing.expect(try indexNaxTrial(testing.allocator, .{ .rows = rows, .nb = 1537, .ratio = ratio, .key_cycle = key_cycle, .q_cycle = 4, .extreme_every = 13 }));
    };
    for ([_]usize{ 1, 33, 4, 100 }) |nb| try testing.expect(try indexNaxTrial(testing.allocator, .{ .rows = 3, .nb = nb, .ratio = 1, .key_cycle = 10, .q_cycle = 4 }));
    try testing.expect(try indexNaxTrial(testing.allocator, .{ .rows = 4, .nb = 1537, .ratio = 1, .key_cycle = 12, .q_cycle = 0 }));
    try testing.expect(try indexNaxTrial(testing.allocator, .{ .rows = 4, .nb = 1537, .ratio = 2, .key_cycle = 12, .q_cycle = 4, .wide_row = true }));
}

test "dsv41 index scores: the integer matrix kernel gives the bits the scalar kernel gave on scans saved from a long-context decode (DSV41_INDEX_SCANS)" {
    try mlx.requireGpu();
    if (!mlx.streamIsGpu(mlx.gpuStream()) or !indexNaxFits(.fp4_ue8m0, 32, 32, 128)) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("DSV41_INDEX_SCANS") orelse return error.SkipZigTest);
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]u8{ 2, 8, 14, 20 }) |layer| for ([_]usize{ 4096, 32768, 131072, 262144, 524288 }) |pos| {
        const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/L{d}-pos{d}.safetensors", .{ dir, layer, pos }, 0);
        defer testing.allocator.free(path);
        var map = mlx.mlx_map_string_to_array_new();
        var md = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        defer _ = mlx.mlx_map_string_to_string_free(md);
        try mlx.check(mlx.mlx_load_safetensors(&map, &md, path.ptr, mlx.mlx_default_cpu_stream_new()));
        var got: [7]A = undefined;
        for (&got, [_][:0]const u8{ "scores", "q", "w", "codes", "scales", "meta", "wscale" }) |*g, key| {
            var arr = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_map_string_to_array_get(&arr, map, key.ptr));
            g.* = try sc.keep(arr);
        }
        const meta = try sc_mod.hostI32(got[5]);
        const q = try sc.astype(got[1], .float32);
        const w = try sc.astype(got[2], .bfloat16);
        const codes = try sc.astype(got[3], .uint8);
        const scales = try sc.astype(got[4], .uint8);
        const wscale = (try sc_mod.hostF32(try sc.astype(got[6], .float32)))[0];
        const p0: usize = @intCast(meta[0]);
        const ratio: usize = @intCast(meta[1]);
        const live = try sc_mod.hostF32(try sc.astype(got[0], .float32));
        const scalar = try sc_mod.hostF32(try indexScoresPacked(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        const matrix = try sc_mod.hostF32(try indexScoresPackedNax(&sc, q, codes, scales, w, wscale, p0, ratio, .fp4_ue8m0, 32));
        try testing.expect(bitsEqual(live, scalar));
        try testing.expect(bitsEqual(live, matrix));
    };
}

const HcData = struct { x: A, y: A, cpre: A, w: A, hw: HcWeights, prev: HcSplit, eps: A, L: usize, hc: usize, d: usize };

fn hcData(sc: *Scope, L: usize, dt: mlx.mlx_dtype) !HcData {
    const hc = 4;
    const D = 5120;
    // A load runs this probe; a GPU that caps the register-heavy kernels' threadgroups below 1024 needs it here too.
    try probeHc(sc.a, sc.s, hc, D, 20);
    const mix = (2 + hc) * hc;
    const f32t = mlx.mlx_dtype.float32;
    const l: c_int = ci(L);
    const cpre = try sc.op1(mlx.mlx_abs, try randn(sc, &.{ l, hc }, f32t, 133, 0.6));
    return .{
        .x = try sc.astype(try randn(sc, &.{ l, hc, D }, f32t, 131, 1.5), dt),
        .y = try sc.astype(try randn(sc, &.{ l, D }, f32t, 132, 1.0), dt),
        .cpre = cpre,
        .w = try sc.astype(try sc.add(try randn(sc, &.{D}, f32t, 134, 0.2), try sc.f(1.0)), dt),
        .hw = .{ .fn_w = try randn(sc, &.{ mix, hc * D }, f32t, 135, 0.02), .scale = try f32Const(sc, &.{ 0.3, 0.5, 0.7 }), .base = try randn(sc, &.{mix}, f32t, 136, 0.5) },
        .prev = .{ .pre = cpre, .post = try randn(sc, &.{ l, hc }, f32t, 137, 0.7), .comb = try randn(sc, &.{ l, hc, hc }, f32t, 138, 0.5) },
        .eps = try hcEps(sc, 1e-6, 1e-6),
        .L = L,
        .hc = hc,
        .d = D,
    };
}

/// `hcMixes`' projection and `rms(hcCollapse)` as the op chains of `dsv41_model.zig`.
fn composedHc(sc: *Scope, d: *const HcData, x: A) !struct { z: A, h: A } {
    const flat = try sc.reshape(try sc.astype(x, .float32), &.{ ci(d.L), ci(d.hc * d.d) });
    const rs = try sc.op1(mlx.mlx_rsqrt, try sc.add(try sc.mean(try sc.op1(mlx.mlx_square, flat), -1, true), try sc.f(1e-6)));
    const mixes = try sc.mul(try sc.matmul(flat, try sc.t2(d.hw.fn_w)), rs);
    const s0 = try sc.slice(d.hw.scale, 0, 0, 1);
    const s1 = try sc.slice(d.hw.scale, 0, 1, 2);
    const s2 = try sc.slice(d.hw.scale, 0, 2, 3);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), s0), try sc.slice(d.hw.base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), s1), try sc.slice(d.hw.base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), s2), try sc.slice(d.hw.base, 0, 8, 24)),
    }, 1);
    return .{ .z = z, .h = try sc.rms(try model.hcCollapse(sc, x, d.cpre), d.w, 1e-6) };
}

/// The same in f64 for row 0: z and h of the stream `x`.
fn truthHc(sc: *Scope, d: *const HcData, x: A, z: []f64, h: []f64) !void {
    const xh = try hostOf(sc, x);
    const fnw = try sc_mod.hostF32(d.hw.fn_w);
    const scale = try sc_mod.hostF32(d.hw.scale);
    const base = try sc_mod.hostF32(d.hw.base);
    const cpre = try sc_mod.hostF32(d.cpre);
    const w = try hostOf(sc, d.w);
    const N = d.hc * d.d;
    var ss: f64 = 0;
    for (xh[0..N]) |v| ss += @as(f64, v) * v;
    const rs = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(N)) + 1e-6);
    for (0..z.len) |m| {
        var a: f64 = 0;
        for (0..N) |k| a += @as(f64, xh[k]) * fnw[m * N + k];
        z[m] = a * rs * scale[if (m < 4) 0 else if (m < 8) 1 else 2] + base[m];
    }
    var hs: f64 = 0;
    for (0..d.d) |c| {
        var v: f64 = 0;
        for (0..d.hc) |j| v += @as(f64, cpre[j]) * xh[j * d.d + c];
        h[c] = v;
        hs += v * v;
    }
    const inv = 1.0 / @sqrt(hs / @as(f64, @floatFromInt(d.d)) + 1e-6);
    for (h, 0..) |*v, c| v.* = v.* * inv * w[c];
}

test "dsv41 hc stage: the mixes and the normed collapse are no further from the f64 truth than the chain, the expanded stream too" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 1, .float32);
    const z_truth = try testing.allocator.alloc(f64, 24);
    defer testing.allocator.free(z_truth);
    const h_truth = try testing.allocator.alloc(f64, d.d);
    defer testing.allocator.free(h_truth);
    const ref = try composedHc(&sc, &d, d.x);
    try truthHc(&sc, &d, d.x, z_truth, h_truth);
    const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
    try expectNoWorse("stage z", relErr(try hostOf(&sc, st.z), z_truth), relErr(try hostOf(&sc, ref.z), z_truth));
    try expectNoWorse("stage h", relErr(try hostOf(&sc, st.h), h_truth), relErr(try hostOf(&sc, ref.h), h_truth));
    // the expanded stream: the chain's `hcExpand`, then the same two outputs of its mixes
    const x1_ref = try model.hcExpandOps(&sc, d.x, d.y, d.prev.post, d.prev.comb);
    const sx = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = d.prev } }, d.cpre, d.w, d.hw, d.eps);
    const xh = try hostOf(&sc, d.x);
    const yh = try hostOf(&sc, d.y);
    const ph = try sc_mod.hostF32(d.prev.post);
    const ch = try sc_mod.hostF32(d.prev.comb);
    const x1_truth = try testing.allocator.alloc(f64, d.hc * d.d);
    defer testing.allocator.free(x1_truth);
    for (0..d.hc) |i| for (0..d.d) |c| {
        var acc: f64 = @as(f64, ph[i]) * yh[c];
        for (0..d.hc) |j| acc += @as(f64, ch[j * d.hc + i]) * xh[j * d.d + c];
        x1_truth[i * d.d + c] = acc;
    };
    try expectNoWorse("expanded stream", relErr(try hostOf(&sc, sx.x1), x1_truth), relErr(try hostOf(&sc, x1_ref), x1_truth));
    const ref1 = try composedHc(&sc, &d, x1_ref);
    try truthHc(&sc, &d, sx.x1, z_truth, h_truth);
    try expectNoWorse("expand stage z", relErr(try hostOf(&sc, sx.z), z_truth), relErr(try hostOf(&sc, ref1.z), z_truth));
    try expectNoWorse("expand stage h", relErr(try hostOf(&sc, sx.h), h_truth), relErr(try hostOf(&sc, ref1.h), h_truth));
}

test "dsv41 hc stage: in bf16 the stage gives the chain's normed collapse and expanded stream to bf16 ulps" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const d = try hcData(&sc, 1, .bfloat16);
    const x1_ref = try model.hcExpandOps(&sc, d.x, d.y, d.prev.post, d.prev.comb);
    const sx = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = d.prev } }, d.cpre, d.w, d.hw, d.eps);
    try expectLe("bf16 expanded stream", relErrF(try hostOf(&sc, sx.x1), try hostOf(&sc, x1_ref)), 1.0 / 128.0);
    const ref = try composedHc(&sc, &d, x1_ref);
    try expectLe("bf16 normed collapse", relErrF(try hostOf(&sc, sx.h), try hostOf(&sc, ref.h)), 1.0 / 64.0);
}

test "dsv41 hc stage: a stage that splits its previous mixes gives the split kernel's and the array stage's bytes" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const iters = 20;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 3, 16 }) |L| {
        const d = try hcData(&sc, L, dt);
        const za = try randn(&sc, &.{ ci(L), 24 }, .float32, 161, 2.0);
        const sp = try hcSplitZ(&sc, za, d.hc, iters, d.eps);
        const want = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .split = sp } }, sc_mod.none, d.w, d.hw, d.eps);
        const got = try hcStage(&sc, d.x, .{ .y = d.y, .prev = .{ .z = .{ .z = za, .iters = iters } } }, sc_mod.none, d.w, d.hw, d.eps);
        try expectBitEqual("stage z h", try hostOf(&sc, got.h), try hostOf(&sc, want.h));
        try expectBitEqual("stage z mixes", try sc_mod.hostF32(got.z), try sc_mod.hostF32(want.z));
        try expectBitEqual("stage z x1", try hostOf(&sc, got.x1), try hostOf(&sc, want.x1));
    };
}

test "dsv41 hc split: the lane-per-element split gives the thread-per-row split of the mixes" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const mixes = try randn(&sc, &.{ 37, 24 }, .float32, 141, 3.0);
    const scale = try f32Const(&sc, &.{ 0.3, 0.8, 1.1 });
    const base = try randn(&sc, &.{24}, .float32, 142, 1.0);
    const want = try qat_mod.hcSplitOps(&sc, mixes, scale, base, 20, 1e-6);
    const z = try sc.concat(&.{
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 0, 4), try sc.slice(scale, 0, 0, 1)), try sc.slice(base, 0, 0, 4)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 4, 8), try sc.slice(scale, 0, 1, 2)), try sc.slice(base, 0, 4, 8)),
        try sc.add(try sc.mul(try sc.slice(mixes, 1, 8, 24), try sc.slice(scale, 0, 2, 3)), try sc.slice(base, 0, 8, 24)),
    }, 1);
    const got = try hcSplitZ(&sc, z, 4, 20, try hcEps(&sc, 1e-6, 1e-6));
    inline for (.{ "pre", "post", "comb" }) |f| {
        const a = try sc_mod.hostF32(@field(got, f));
        const b = try sc_mod.hostF32(@field(want, f));
        for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-6);
    }
}

test "dsv41 hc wide: the mix and norm kernels give the decode stage's mixes, split and normed collapse, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
        const d = try hcData(&sc, 9, dt);
        const st = try hcStage(&sc, d.x, null, d.cpre, d.w, d.hw, d.eps);
        const sp = try hcSplitZ(&sc, st.z, 4, 20, d.eps);
        const z = try hcMix(&sc, d.x, d.hw, d.eps);
        const wide = try hcNorm(&sc, z, d.x, d.cpre, d.w, 20, d.eps);
        try expectBitEqual("hc mix z", try sc_mod.hostF32(z), try sc_mod.hostF32(st.z));
        try expectBitEqual("hc norm h", try hostOf(&sc, wide.h), try hostOf(&sc, st.h));
        try expectBitEqual("hc norm pre", try sc_mod.hostF32(wide.sp.pre), try sc_mod.hostF32(sp.pre));
        try expectBitEqual("hc norm post", try sc_mod.hostF32(wide.sp.post), try sc_mod.hostF32(sp.post));
        try expectBitEqual("hc norm comb", try sc_mod.hostF32(wide.sp.comb), try sc_mod.hostF32(sp.comb));
    }
}

test "dsv41 hc wide: the release mix tile gives the previous tile's mixes at the release shapes, bit for bit" {
    try mlx.requireGpu();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]usize{ 1, 3, 17, 512, 2048 }) |L| {
        var sc = Scope.init(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        const d = try hcData(&sc, L, dt);
        const want = try hcMixTiled(&sc, d.x, d.hw, d.eps, .{ .rows = 4, .cols = 6 });
        const got = try hcMix(&sc, d.x, d.hw, d.eps);
        try expectBitEqual("hc mix tile", try sc_mod.hostF32(got), try sc_mod.hostF32(want));
    };
}

test "dsv41 hc expand: the kernel gives the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    try probeHc(sc.a, sc.s, 4, 5120, 20);
    // The kernel reproduces a TF32-class matmul; where the GPU's is true f32 (relative error under 1e-5 of a stream
    // element) the load keeps the chain and there is nothing to compare.
    const tf32_class = blk: {
        const x = try sc.astype(try randn(&sc, &.{ 1, 4, 64 }, .float32, 185, 1.5), .float32);
        const comb = try randn(&sc, &.{ 1, 4, 4 }, .float32, 186, 0.5);
        const got = try hostOf(&sc, try model.hcExpandOps(&sc, x, try sc.zeros(&.{ 1, 64 }, .float32), try sc.zeros(&.{ 1, 4 }, .float32), comb));
        const xs = try hostOf(&sc, x);
        const cs = try hostOf(&sc, comb);
        var worst: f64 = 0;
        for (0..4) |k| for (0..64) |c| {
            var t: f64 = 0;
            for (0..4) |j| t += @as(f64, cs[j * 4 + k]) * xs[j * 64 + c];
            worst = @max(worst, @abs(got[k * 64 + c] - t) / @max(@abs(t), 1e-3));
        };
        break :blk worst > 1e-5;
    };
    if (!tf32_class) return;
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5120, 4096, 1000, 40 }) |D| for ([_]c_int{ 1, 3, 16, 17, 33, 100, 1000, 2048, 4096 }) |L| {
        var cs = Scope.init(testing.allocator, mlx.gpuStream());
        defer cs.deinit();
        const x = try cs.astype(try randn(&cs, &.{ L, 4, D }, .float32, 181, 1.5), dt);
        const y = try cs.astype(try randn(&cs, &.{ L, D }, .float32, 182, 1.0), dt);
        const post = try randn(&cs, &.{ L, 4 }, .float32, 183, 0.7);
        const comb = try randn(&cs, &.{ L, 4, 4 }, .float32, 184, 0.5);
        const want = try hostOf(&cs, try model.hcExpandOps(&cs, x, y, post, comb));
        const got = try hostOf(&cs, try hcExpandFused(&cs, x, y, post, comb));
        try expectBitEqual("hc expand", got, want);
    };
    try testing.expect(hc_expand_tf32);
}

test "dsv41 hc expand: a thread an element writes the bytes of a thread a column, at stream magnitudes" {
    try mlx.requireGpu();
    for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| for ([_]c_int{ 5120, 4096, 1000, 40 }) |D| for ([_]c_int{ 1, 2, 5, 17, 512 }) |L| {
        for ([_][2]f32{ .{ 1.5, 1.0 }, .{ 400.0, 60.0 }, .{ 1e-3, 1e-4 } }) |mag| {
            var cs = Scope.init(testing.allocator, mlx.gpuStream());
            defer cs.deinit();
            const x = try cs.astype(try randn(&cs, &.{ L, 4, D }, .float32, 191, mag[0]), dt);
            const y = try cs.astype(try randn(&cs, &.{ L, D }, .float32, 192, mag[1]), dt);
            const post = try randn(&cs, &.{ L, 4 }, .float32, 193, 0.7);
            const comb = try randn(&cs, &.{ L, 4, 4 }, .float32, 194, 0.5);
            const want = try hostOf(&cs, try hcExpandPerColumn(&cs, x, y, post, comb));
            const got = try hostOf(&cs, try hcExpandFused(&cs, x, y, post, comb));
            try expectBitEqual("hc expand grid", got, want);
        }
    };
}

test "dsv41 engram: the gate kernel writes the op chain's stream, bit for bit" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    var cfg = Config{};
    cfg.hc_mult = 4;
    cfg.eps = 1e-6;
    for ([_]struct { d: u32, L: usize }{ .{ .d = 5120, .L = 1 }, .{ .d = 5120, .L = 5 }, .{ .d = 1000, .L = 2 }, .{ .d = 128, .L = 3 }, .{ .d = 40, .L = 2 } }) |c| {
        cfg.dim = c.d;
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |dt| {
            const d: c_int = @intCast(c.d);
            const l: c_int = ci(c.L);
            const x = try sc.astype(try randn(&sc, &.{ l, 4, d }, .float32, 151, 1.5), dt);
            const kv = try sc.astype(try randn(&sc, &.{ l, 5 * d }, .float32, 152, 1.0), dt);
            const qk = try randn(&sc, &.{ 4, d }, .float32, 153, 0.8);
            const want = try model.engramGateOps(&sc, &cfg, qk, x, kv);
            const got = try engramGate(&sc, x, kv, qk, 1e-6);
            try expectBitEqual("engram gate", try hostOf(&sc, got), try hostOf(&sc, want));
        }
    }
}

test "dsv41 kernels: a new row count, pick count, split count or context width compiles no new Metal library" {
    try mlx.requireGpu();
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const keys = mlx.kernel_keys;
    _ = keys.trackForTest();
    const freqs = try ropeFreqs(&sc);
    const Arm = enum { rope, rope_qat, rope_kv, route_split, topk, qat, pack, attn };
    for (std.enums.values(Arm)) |arm| {
        var seen: usize = 0;
        // The first size builds the arm's libraries; every later size must reuse them (all of 8 rows or more: MLX binds
        // an input under 8 elements as `constant`, a second library per binding).
        for ([_]usize{ 9, 12, 13, 20 }, 0..) |n, i| {
            const before = keys.count();
            const out = switch (arm) {
                .rope => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 4, 128 }, .bfloat16, 1, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .none, null),
                .rope_qat => try ropeTail(&sc, try randn(&sc, &.{ ci(n), 128 }, .bfloat16, 2, 1.0), freqs, try positions(&sc, 9, n, 1), 64, false, .fp4_e4m3, null),
                .rope_kv => (try ropeKv(&sc, try randn(&sc, &.{ ci(n), 4, 512 }, .bfloat16, 6, 1.0), try randn(&sc, &.{ ci(n), 512 }, .bfloat16, 7, 1.0), try randn(&sc, &.{512}, .bfloat16, 8, 1.0), freqs, try positions(&sc, 9, n, 1), 64, 1e-6, true)).q,
                .route_split => (try routeSplit(&sc, try randn(&sc, &.{ ci(n), 64 }, .float32, 9, 1.0), try randn(&sc, &.{ 1, 64 }, .float32, 10, 1.0), 6, true, 1.0, try randn(&sc, &.{ ci(n), 24 }, .float32, 11, 1.0), 4, 20, try hcEps(&sc, 1e-6, 1e-6))).split.comb,
                .topk => try topkIndices(&sc, try randn(&sc, &.{ 2, 40 }, .float32, 3, 1.0), n),
                .qat => try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 4, 1.0), .fp8_ue8m0, 32),
                .pack => blk: {
                    const p = try qat_mod.packFp4(&sc, try qat_mod.qat(&sc, try randn(&sc, &.{ ci(n), 64 }, .bfloat16, 5, 1.0), .fp4_ue8m0, 32), .fp4_ue8m0, 32);
                    break :blk try qat_mod.unpackFp4(&sc, p, .fp4_ue8m0, 32, .bfloat16);
                },
                .attn => blk: {
                    const a = try attnData(&sc, .{ .k = 8 * n }, .bfloat16);
                    break :blk try attnDecodeSplit(&sc, decodeArgs(&a, .bfloat16, freqs), 2 + i);
                },
            };
            try mlx.check(mlx.mlx_array_eval(out));
            if (i == 0) seen = keys.count() - before else if (keys.count() != before) {
                std.debug.print("{t} at size {d} built {d} libraries after the first size's {d}: {s}\n", .{ arm, n, keys.count() - before, seen, keys.last() });
                return error.KernelRebuilt;
            }
        }
    }
}
