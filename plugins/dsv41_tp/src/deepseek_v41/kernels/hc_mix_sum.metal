//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/hc_mix_sum.metal at 60ae12c3 (trimmed).
// hc_mix.metal's last statements over hc_mix_part.metal's simdgroup sums: thread (j, l) adds row l's mix j and square
// sums over g in order from 0, as the stock threadgroup adds its simdgroups' partials, and writes the mix.
// HC_SPLIT: a row's simdgroup then runs hc_split.metal's
// statements on the mixes it holds (lane k's mix for the split's `zr[k]`): pre, post and comb as hc_split writes them.
const int j = thread_position_in_grid.x, l = thread_position_in_grid.y;
const int MIX = part_shape[1], L = part_shape[0];
constexpr int G = TG / 32;
#ifdef HC_SPLIT
if (l >= L) return;
float zj = 0.0f;
if (j < MIX) {
#else
if (j >= MIX || l >= L) return;
{
#endif
  float a = 0.0f, b = 0.0f;
  for (int g = 0; g < G; ++g) { a += part[(size_t(l) * MIX + j) * G + g]; b += pss[size_t(l) * G + g]; }
  const float zv = a * metal::precise::rsqrt(b / float(N) + eps[0]) * scale[j] + base[j];
  z[l * MIX + j] = zv;
#ifdef HC_SPLIT
  zj = zv;
#endif
}
#ifdef HC_SPLIT
const uint lane = uint(j);
const float e = eps[1];
const float zpost = metal::simd_shuffle(zj, (HC + lane) % 32);
if (lane < HC) {
  pre[l * HC + lane] = 1.0f / (1.0f + metal::exp(-zj)) + e;
  post[l * HC + lane] = 2.0f / (1.0f + metal::exp(-zpost));
}
const bool act = lane < HC * HC;
const ushort ca = act ? lane / HC : 0, cb = act ? lane % HC : 0;
float v = metal::simd_shuffle(zj, 2 * HC + ca * HC + cb);
float mx = metal::simd_shuffle(v, ca * HC);
for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, ca * HC + k));
v = metal::exp(v - mx);
float sm = 0.0f;
for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, ca * HC + k);
v = v / sm + e;
for (int t = 0; t < 2 * ITERS - 1; ++t) {
  const bool rows = t % 2 == 1;
  sm = 0.0f;
  for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? ca * HC + k : k * HC + cb);
  v = v / (sm + e);
}
if (act) comb[l * HC * HC + lane] = v;
#endif
