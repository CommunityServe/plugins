//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/gate.metal at 60ae12c3 (bf16 widened as a type).
const uint lane = thread_index_in_simdgroup;
// EC experts a simdgroup: a lane keeps one sum an expert (the sum a simdgroup of its own adds), reading x once.
const int e0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * EC;
const int E = w_shape[0], D = w_shape[1];
if (e0 >= E) return;
if (BF != 0) {
  // bf16 x and w: eight values a load, widened by their bits (the float a bf16 value converts to), and RC rows of x
  // a simdgroup, so a gate row is read once for them.
  const int L = x_shape[0];
  const int l0 = threadgroup_position_in_grid.y * RC;
  float acc[RC][EC];
  for (int r = 0; r < RC; ++r)
    for (int c = 0; c < EC; ++c) acc[r][c] = 0.0f;
  for (int k = lane * 8; k < D; k += 256) {
    float xv[RC][8];
    for (int r = 0; r < RC; ++r) {
      const uint4 xq = *(const device uint4*)(x + size_t(min(l0 + r, L - 1)) * D + k);
      xv[r][0] = float(as_type<bfloat2>(xq.x).x);
      xv[r][1] = float(as_type<bfloat2>(xq.x).y);
      xv[r][2] = float(as_type<bfloat2>(xq.y).x);
      xv[r][3] = float(as_type<bfloat2>(xq.y).y);
      xv[r][4] = float(as_type<bfloat2>(xq.z).x);
      xv[r][5] = float(as_type<bfloat2>(xq.z).y);
      xv[r][6] = float(as_type<bfloat2>(xq.w).x);
      xv[r][7] = float(as_type<bfloat2>(xq.w).y);
    }
    for (int c = 0; c < EC; ++c) {
      const uint4 wq = *(const device uint4*)(w + size_t(min(e0 + c, E - 1)) * D + k);
      const float wv[8] = {float(as_type<bfloat2>(wq.x).x), float(as_type<bfloat2>(wq.x).y), float(as_type<bfloat2>(wq.y).x), float(as_type<bfloat2>(wq.y).y), float(as_type<bfloat2>(wq.z).x), float(as_type<bfloat2>(wq.z).y), float(as_type<bfloat2>(wq.w).x), float(as_type<bfloat2>(wq.w).y)};
      for (int r = 0; r < RC; ++r)
        for (int j = 0; j < 8; ++j) acc[r][c] += xv[r][j] * wv[j];
    }
  }
  for (int r = 0; r < RC; ++r)
    for (int c = 0; c < EC; ++c) {
      const float s = metal::simd_sum(acc[r][c]);
      if (lane == 0 && e0 + c < E && l0 + r < L) logits[size_t(l0 + r) * E + e0 + c] = s;
    }
} else {
  const int l = threadgroup_position_in_grid.y;
  const device auto* xr = x + size_t(l) * D;
  float acc[EC];
  for (int c = 0; c < EC; ++c) acc[c] = 0.0f;
  for (int k = lane * 8; k < D; k += 256)
    for (int j = 0; j < 8; ++j) {
      const float xv = float(xr[k + j]);
      for (int c = 0; c < EC; ++c) acc[c] += xv * float(w[size_t(min(e0 + c, E - 1)) * D + k + j]);
    }
  for (int c = 0; c < EC; ++c) {
    const float s = metal::simd_sum(acc[c]);
    if (lane == 0 && e0 + c < E) logits[size_t(l) * E + e0 + c] = s;
  }
}
