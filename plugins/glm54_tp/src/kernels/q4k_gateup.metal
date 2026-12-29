// The kit's moe_affine4_gateup over Q4_K banks, for one token. grid (32, N, TOPK + SE), threadgroup (32, 2, 1): slot e is
// its e-th expert, and slots past TOPK are N rows each of the shared expert, in affine groups of SGS.
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y);
const uint e = thread_position_in_grid.z;
const bool sh = int(e) >= TOPK;
const size_t row = sh ? size_t(int(e) - TOPK) * N + row0 : size_t(inds[e]) * N + row0;
const device uint4* gb = (const device uint4*)g_blocks;
const device uint4* ub = (const device uint4*)u_blocks;
float ag = 0.0f;
float au = 0.0f;
for (int k = 0; k < K; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < K) {
    float xr[16];
    float xs = 0.0f;
    for (int i = 0; i < 16; ++i) { xr[i] = float(x[kk + i]); xs += xr[i]; }
    const size_t c = row * (K / 16) + kk / 16;
    float2 pg, pu;
    float dg, du;
    if (sh) {
      const size_t sg = row * (K / SGS) + kk / SGS;
      pg = float2(float(sg_scales[sg]), float(sg_biases[sg]));
      pu = float2(float(su_scales[sg]), float(su_biases[sg]));
      dg = mlxserve_aff_dot16<SBITS>(sg_q, c, xr);
      du = mlxserve_aff_dot16<SBITS>(su_q, c, xr);
    } else {
      const size_t g = row * (K / 32) + kk / 32;
      pg = glm54_q4k(gb, g);
      pu = glm54_q4k(ub, g);
      dg = mlxserve_aff_dot16<4>(wg_q, c, xr);
      du = mlxserve_aff_dot16<4>(wu_q, c, xr);
    }
    ag += pg.x * dg + pg.y * xs;
    au += pu.x * du + pu.y * xs;
  }
}
const float g = simd_sum(ag);
const float u = simd_sum(au);
if (lane == 0) {
  const T gt = T(g);
  y[size_t(e) * N + row0] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
}
