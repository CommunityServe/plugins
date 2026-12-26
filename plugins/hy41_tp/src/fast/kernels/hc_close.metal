// hc_close: the second launch after hc_mix.metal, a threadgroup a row: the row's mixes joined from their parts, the gates, the gated sum of the
// streams and its norm. x and gates are hc_row.metal's.
// copied_from: as hc_mix.metal.
constexpr int HC = 4, K = HC * D, SG = 8, EACH = D / 4 / (SG * 32);
const int at = int(threadgroup_position_in_grid.x);
if (at >= stream_shape[0]) return;
const size_t row = at;
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = sg * 32 + lane;
threadgroup float mixed[9];
if (tid < 9) {
  float t = 0.0f;
  for (int q = 0; q < NT; ++q) t += parts[(row / 8 * NT + q) * 72 + row % 8 * 9 + tid];
  mixed[tid] = t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(mixed[8] / float(K) + eps[0]);
float p[HC];
for (int i = 0; i < HC; ++i) p[i] = 1.0f / (1.0f + metal::precise::exp(-(mixed[i] * inv * scale[0] + base[i]))) + eps[1];
float4 sum[EACH];
float sq = 0.0f;
for (int u = 0; u < EACH; ++u) {
  const device float4* h = (const device float4*)(stream + row * K) + (u * SG * 32 + tid);
  sum[u] = 0.0f;
  for (int i = 0; i < HC; ++i) sum[u] = fma(float4(p[i]), h[i * (D / 4)], sum[u]);
  sq += dot(sum[u], sum[u]);
}
sq = simd_sum(sq);
threadgroup float squares[SG];
if (lane == 0) squares[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
sq = 0.0f;
for (int q = 0; q < SG; ++q) sq += squares[q];
const float xinv = metal::precise::rsqrt(sq / float(D) + eps[0]);
for (int u = 0; u < EACH; ++u) {
  const int d = 4 * (u * SG * 32 + tid);
  for (int j = 0; j < 4; ++j) x[row * D + d + j] = bfloat(x_norm[d + j] * (sum[u][j] * xinv));
}
if (tid < 8) gates[row * 8 + tid] = tid < HC ? p[tid] : tid < MIX ? eps[2] / (1.0f + metal::precise::exp(-(mixed[tid] * inv * scale[1] + base[tid]))) + eps[1] : 0.0f;
