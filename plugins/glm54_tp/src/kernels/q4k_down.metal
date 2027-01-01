// The kit's moe_affine4_downred over a Q4_K bank, for one token. grid (32, H, 1), threadgroup (32, 2, 1): every expert's
// down row times its share, then the shared expert's (SI inputs after the routed ones, affine groups of SGS) at 1.
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y);
const device uint4* db = (const device uint4*)d_blocks;
float acc = 0.0f;
float sacc = 0.0f;
for (int e = 0; e < TOPK; ++e) {
  const size_t row = size_t(inds[e]) * H + row0;
  const float sc = float(scores[e]);
  for (int k = 0; k < I; k += 512) {
    const int kk = k + int(lane) * 16;
    if (kk < I) {
      float xr[16];
      float xs = 0.0f;
      for (int i = 0; i < 16; ++i) { xr[i] = float(act[size_t(e) * I + kk + i]); xs += xr[i]; }
      const float2 p = glm54_q4k(db, row * (I / 32) + kk / 32);
      acc += sc * (p.x * mlxserve_aff_dot16<4>(wd_q, row * (I / 16) + kk / 16, xr) + p.y * xs);
    }
  }
}
for (int k = 0; k < SI; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < SI) {
    float xr[16];
    float xs = 0.0f;
    for (int i = 0; i < 16; ++i) { xr[i] = float(act[size_t(TOPK) * I + kk + i]); xs += xr[i]; }
    const size_t sg = size_t(row0) * (SI / SGS) + kk / SGS;
    const float sd = mlxserve_aff_dot16<SBITS>(sd_q, size_t(row0) * (SI / 16) + kk / 16, xr);
    sacc += float(sd_scales[sg]) * sd + float(sd_biases[sg]) * xs;
  }
}
const float v = simd_sum(acc);
const float sv = simd_sum(sacc);
if (lane == 0) y[row0] = T(float(T(v)) + float(T(sv)));
