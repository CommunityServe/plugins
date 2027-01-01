// Down of a round's picked experts and the weighed sums, each expert read once (`q4k_jobs.metal`), then the shared expert's.
// grid (32, H, 1), threadgroup (32, 2, 1): a simdgroup is one output of every token.
constexpr uint PICKS = uint(TOKENS) * uint(TOPK);
constexpr uint SLOTS = uint(TOPK) + uint(SE);
const uint lane = thread_index_in_simdgroup;
const size_t row0 = size_t(thread_position_in_grid.y);
const device uint4* db = (const device uint4*)d_blocks;
float acc[TOKENS] = {0.0f};
float sacc[TOKENS] = {0.0f};
const uint count = jobs[2u * PICKS];
for (uint j = 0; j < count; ++j) {
  const size_t row = size_t(jobs[2u * j]) * H + row0;
  const uint slots = jobs[2u * j + 1u];
  for (int k = 0; k < I; k += 1024) {
    const int kk = k + int(lane) * 32;
    if (kk >= I) break;
    const float2 p = glm54_q4k(db, row * (I / 32) + kk / 32);
    float4 w[8];
    _Pragma("clang loop unroll(full)") for (int h = 0; h < 8; ++h) w[h] = glm54_four<4>(wd_q, row * (I / 16) + kk / 16 + h / 4, h & 3) * p.x + p.y;
    _Pragma("clang loop unroll(full)") for (uint t = 0; t < uint(TOKENS); ++t) {
      const uint e = (slots >> (4u * t)) & 15u;
      if (e == 15u) continue;
      const device T* xr = act + size_t(t * SLOTS + e) * I + kk;
      float d = 0.0f;
      _Pragma("clang loop unroll(full)") for (int h = 0; h < 8; ++h) d += dot(w[h], glm54_load4(xr + 4 * h));
      acc[t] += float(scores[t * uint(TOPK) + e]) * d;
    }
  }
}
constexpr int SI = SE * I;
for (int k = 0; k < SI; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk >= SI) break;
  const size_t sg = row0 * (SI / SGS) + kk / SGS;
  const float2 p = float2(float(sd_scales[sg]), float(sd_biases[sg]));
  float4 w[4];
  _Pragma("clang loop unroll(full)") for (int h = 0; h < 4; ++h) w[h] = glm54_four<SBITS>(sd_q, row0 * (SI / 16) + kk / 16, h) * p.x + p.y;
  _Pragma("clang loop unroll(full)") for (uint t = 0; t < uint(TOKENS); ++t) {
    const device T* xr = act + size_t(t * SLOTS + uint(TOPK)) * I + kk;
    _Pragma("clang loop unroll(full)") for (int h = 0; h < 4; ++h) sacc[t] += dot(w[h], glm54_load4(xr + 4 * h));
  }
}
_Pragma("clang loop unroll(full)") for (uint t = 0; t < uint(TOKENS); ++t) {
  const float v = simd_sum(acc[t]);
  const float sv = simd_sum(sacc[t]);
  if (lane == 0) y[size_t(t) * H + row0] = SE > 0 ? T(float(T(v)) + float(T(sv))) : T(v);
}
