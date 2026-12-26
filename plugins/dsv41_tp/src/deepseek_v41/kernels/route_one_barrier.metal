//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/route_one_barrier.metal at 60ae12c3 (imports rewired to the plugin kit).
// route.metal's picks, sums and weights with one barrier a pick: a simdgroup puts its best biased score and its index
// in the pick's own slots, and behind the barrier every simdgroup reduces the slots itself (the highest score, the
// lowest index among equals), so no thread scans the simdgroups one by one and no second barrier hands the pick back.
const int e = thread_position_in_threadgroup.x, l = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int E = logits_shape[1];
const int qn = (threads_per_threadgroup.x + 31) / 32;
threadgroup float t_s[1024], t_v[K * 32];
threadgroup int t_i[K * 32];
float s = 0.0f, v = -INFINITY;
if (e < E) {
  const float z = logits[size_t(l) * E + e];
  const float y = metal::exp(-metal::abs(z));
  const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
  s = metal::sqrt(metal::max(z, 0.0f) + lp);
  v = s + bias[(bias_shape[0] == 1 ? 0 : l) * E + e];
  t_s[e] = s;
}
int pk[K];
#pragma clang loop unroll(full)
for (int r = 0; r < K; ++r) {
  const float bv = metal::simd_max(v);
  const int bi = metal::simd_min(v == bv && e < E ? e : 0x7fffffff);
  if (lane == 0) { t_v[r * 32 + sg] = bv; t_i[r * 32 + sg] = bi; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const float gl = int(lane) < qn ? t_v[r * 32 + lane] : -INFINITY;
  const int il = int(lane) < qn ? t_i[r * 32 + lane] : 0x7fffffff;
  const float gv = metal::simd_max(gl);
  const int pick = metal::simd_min(gl == gv ? il : 0x7fffffff);
  pk[r] = pick;
  if (e == pick) v = -INFINITY;
}
if (e == 0) {
  float sum = 0.0f;
  for (int r = 0; r < K; ++r) sum += t_s[pk[r]];
  const float div = NORM ? sum + 1e-20f : 1.0f;
  for (int r = 0; r < K; ++r) {
    idx[l * K + r] = uint(pk[r]);
    wts[l * K + r] = t_s[pk[r]] / div * scal[0];
  }
}
