typedef bfloat T;
uint lane = thread_index_in_simdgroup;
uint n = thread_position_in_grid.y;
uint slot = thread_position_in_grid.z;
uint eid = inds[slot];
constexpr uint K = INNER;
constexpr uint N = OUTER;
constexpr uint K_by_gs = K / 64;
uint p = lane;
// 32 rows per block, eight words per row. The same lane returns four blocks later.
uint base = eid * (N * K_by_gs) + (n / 32) * (32 * K_by_gs) + (p / 8) * 32;
uint side = base + n % 32;
uint word = side * 8 + p % 8;
uint xbase = (slot / TOPK) * K + p * 8;

constexpr int IT = INNER / 256;
uint wg[IT];
uint wu[IT];
#pragma clang loop unroll(full)
for (int i = 0; i < IT; ++i) {
  wg[i] = wg_q[word + i * 1024];
  wu[i] = wu_q[word + i * 1024];
}
float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < IT; ++i) {
  float gate_scale = float(g_scales[side + i * 128]);
  float bg = float(g_biases[side + i * 128]);
  float su = float(u_scales[side + i * 128]);
  float bu = float(u_biases[side + i * 128]);
  for (int h = 0; h < 8; h += 4) {
    uint xi = xbase + i * 256 + h;
    float x0 = float(x[xi + 0]);
    float x1 = float(x[xi + 1]);
    float x2 = float(x[xi + 2]);
    float x3 = float(x[xi + 3]);
    uint qg = wg[i] >> (h * 4);
    g0 += x0 * (float((qg >> 0) & 15u) * gate_scale + bg);
    g1 += x1 * (float((qg >> 4) & 15u) * gate_scale + bg);
    g2 += x2 * (float((qg >> 8) & 15u) * gate_scale + bg);
    g3 += x3 * (float((qg >> 12) & 15u) * gate_scale + bg);
    uint qu = wu[i] >> (h * 4);
    u0 += x0 * (float((qu >> 0) & 15u) * su + bu);
    u1 += x1 * (float((qu >> 4) & 15u) * su + bu);
    u2 += x2 * (float((qu >> 8) & 15u) * su + bu);
    u3 += x3 * (float((qu >> 12) & 15u) * su + bu);
  }
}
float gv = (g0 + g1) + (g2 + g3);
float uv = (u0 + u1) + (u2 + u3);
float acc_g = simd_sum(gv);
float acc_u = simd_sum(uv);
if (lane == 0) {
  // Match the kit's BF16 rounds before clamping and before the product.
  T gt = T(acc_g);
  T ut = T(acc_u);
  if constexpr (LIMIT > 0) {
    const T lim = T(LIMIT);
    const T nlim = T(-LIMIT);
    gt = gt > lim ? lim : gt;
    ut = ut < nlim ? nlim : ut;
    ut = ut > lim ? lim : ut;
  }
  T sig = sigtab[as_type<ushort>(gt)];
  y[slot * N + n] = (gt * sig) * ut;
}
