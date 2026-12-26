//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_ffn_pre_tail.metal at 60ae12c3 (trimmed).
// dec_ffn_pre, after hc_stage_head and hc_stage_load_expand: the FFN's hc stage, the router's logits and its top-k in
// one launch, each word the three launches' (hc_stage_tail, gate, route). Roles 0 .. MIX are hc_stage_tail's. A router
// role (MIX + 1 ..) rebuilds the normed row with role 0's own statements (the same threads, the same reduction), keeps
// it in threadgroup memory and runs gate.metal's lane sums, a simdgroup an expert, GE experts a threadgroup. The last
// router threadgroup of a row to arrive takes the top-k (route.metal's scores, picks, sums and weights): `counter` is
// the launch's own zeroed words, one a row. Logits cross threadgroups as relaxed atomics through L2: plain loads can
// hit another core's stale L1.
constexpr int MIX = (2 + HC) * HC;
const bool router = role > uint(MIX);
threadgroup T t_h[DD];
threadgroup float t_s[TG], t_v[TOPK * (TG / 32)];
threadgroup int t_i[TOPK * (TG / 32)];
threadgroup bool last;
if (role == 0 || router) {
  float cp[HC];
  for (int j = 0; j < HC; ++j) cp[j] = cpre[l * HC + j];
  float ss = 0.0f;
  T hv[ND];
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    float h = 0.0f;
    for (int j = 0; j < HC; ++j) h += cp[j] * v[j][c];
    hv[c] = T(h);
    ss += float(hv[c]) * float(hv[c]);
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) t_a[sg] = ss;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < TG / 32; ++g) tot += t_a[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    if (d < D) {
      const T hn = w[d] * T(float(hv[c]) * inv);
      if (role == 0) h_out[size_t(l) * D + d] = hn;
      else t_h[d] = hn;
    }
  }
  if (role == 0) return;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int E = gw_shape[0];
  const int e0 = ((int(role) - MIX - 1) * GE + int(sg)) * 1;
  if (int(sg) < GE && e0 < E) {
    float acc[1];
    for (int c = 0; c < 1; ++c) acc[c] = 0.0f;
    for (int k = lane * 8; k < D; k += 256)
      for (int j = 0; j < 8; ++j) {
        const float xv = float(t_h[k + j]);
        for (int c = 0; c < 1; ++c) acc[c] += xv * float(gw[size_t(min(e0 + c, E - 1)) * D + k + j]);
      }
    for (int c = 0; c < 1; ++c) {
      const float s = metal::simd_sum(acc[c]);
      if (lane == 0 && e0 + c < E) metal::atomic_store_explicit((device metal::atomic_float*)logits + size_t(l) * E + e0 + c, s, metal::memory_order_relaxed);
    }
  }
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
  threadgroup_barrier(metal::mem_flags::mem_device);
  if (tid == 0) {
    const uint old = metal::atomic_fetch_add_explicit((device metal::atomic_uint*)counter + l, 1u, metal::memory_order_relaxed);
    last = (old + 1u) == uint(NGT);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (!last) return;
  metal::atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
  // route.metal's picks, sums and weights from here, thread e expert e, with one barrier a pick: a simdgroup puts its
  // best biased score and its index in the pick's own slots, and behind the barrier every simdgroup reduces the slots
  // itself (the highest score, the lowest index among equals), so no thread scans them one by one.
  const int e = int(tid);
  const int qn = (E + 31) / 32;
  float s = 0.0f, rv = -INFINITY;
  if (e < E) {
    const float zl = metal::atomic_load_explicit((device metal::atomic_float*)logits + size_t(l) * E + e, metal::memory_order_relaxed);
    const float ey = metal::exp(-metal::abs(zl));
    const float lp = ey < 1e-4f ? ey * (1.0f - ey * (0.5f - ey / 3.0f)) : metal::log(1.0f + ey);
    s = metal::sqrt(metal::max(zl, 0.0f) + lp);
    rv = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
    t_s[e] = s;
  }
  int pk[TOPK];
  #pragma clang loop unroll(full)
  for (int r = 0; r < TOPK; ++r) {
    const float bv = metal::simd_max(rv);
    const int bi = metal::simd_min(rv == bv && e < E ? e : 0x7fffffff);
    if (lane == 0) { t_v[r * (TG / 32) + sg] = bv; t_i[r * (TG / 32) + sg] = bi; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float gl = int(lane) < qn ? t_v[r * (TG / 32) + lane] : -INFINITY;
    const int il = int(lane) < qn ? t_i[r * (TG / 32) + lane] : 0x7fffffff;
    const float gv = metal::simd_max(gl);
    const int pick = metal::simd_min(gl == gv ? il : 0x7fffffff);
    pk[r] = pick;
    if (e == pick) rv = -INFINITY;
  }
  if (e == 0) {
    float sum = 0.0f;
    for (int r = 0; r < TOPK; ++r) sum += t_s[pk[r]];
    const float div = NORM ? sum + 1e-20f : 1.0f;
    for (int r = 0; r < TOPK; ++r) {
      idx[l * TOPK + r] = uint(pk[r]);
      wts[l * TOPK + r] = t_s[pk[r]] / div * scal[0];
    }
  }
  return;
}
const int m = int(role) - 1;
const device float* fr = fn + size_t(m) * N;
float dd = 0.0f, sq = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < HC; ++i)
  #pragma clang loop unroll(full)
  for (int c = 0; c < ND; ++c) {
    const int d = int(tid) + c * TG;
    const float u = v[i][c];
    if (d < D) dd += u * fr[i * D + d];
    sq += u * u;
  }
dd = metal::simd_sum(dd); sq = metal::simd_sum(sq);
if (lane == 0) { t_a[sg] = dd; t_b[sg] = sq; }
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (tid == 0) {
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < TG / 32; ++g) { a += t_a[g]; b += t_b[g]; }
  z[l * ((2 + HC) * HC) + m] = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[m] + base[m];
}
