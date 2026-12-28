// The kit's moe_affine4_gateup over Q4_K banks. grid (32, N / ROWS, tokens x (TOPK + SE)), threadgroup (32, 2, 1): slot e
// of a token is its e-th expert, and slots past TOPK are N rows each of the shared expert, in affine groups of SGS.
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y) * ROWS;
const uint combo = thread_position_in_grid.z;
constexpr uint SLOTS = uint(TOPK + SE);
const uint tok = combo / SLOTS;
const uint e = combo % SLOTS;
const device T* xt = x + size_t(tok) * K;
const bool sh = int(e) >= TOPK;
const size_t row = sh ? size_t(int(e) - TOPK) * N + row0 : size_t(inds[size_t(tok) * TOPK + e]) * N + row0;
const device uint4* gb = (const device uint4*)g_blocks;
const device uint4* ub = (const device uint4*)u_blocks;
float ag[ROWS] = {0.0f};
float au[ROWS] = {0.0f};
for (int k = 0; k < K; k += 512) {
  const int kk = k + int(lane) * 16;
  if (kk < K) {
    float xr[16];
    float xs = 0.0f;
    for (int i = 0; i < 16; ++i) { xr[i] = float(xt[kk + i]); xs += xr[i]; }
    for (int r = 0; r < ROWS; ++r) {
      const size_t c = (row + r) * (K / 16) + kk / 16;
      float2 pg, pu;
      float dg, du;
      if (sh) {
        const size_t sg = (row + r) * (K / SGS) + kk / SGS;
        pg = float2(float(sg_scales[sg]), float(sg_biases[sg]));
        pu = float2(float(su_scales[sg]), float(su_biases[sg]));
        dg = mlxserve_aff_dot16<SBITS>(sg_q, c, xr);
        du = mlxserve_aff_dot16<SBITS>(su_q, c, xr);
      } else {
        const size_t g = (row + r) * (K / 32) + kk / 32;
        pg = glm54_q4k(gb, g);
        pu = glm54_q4k(ub, g);
        dg = mlxserve_aff_dot16<4>(wg_q, c, xr);
        du = mlxserve_aff_dot16<4>(wu_q, c, xr);
      }
      ag[r] += pg.x * dg + pg.y * xs;
      au[r] += pu.x * du + pu.y * xs;
    }
  }
}
for (int r = 0; r < ROWS; ++r) {
  const float g = simd_sum(ag[r]);
  const float u = simd_sum(au[r]);
  if (lane == 0) {
    const T gt = T(g);
    y[size_t(combo) * N + row0 + r] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
  }
}
