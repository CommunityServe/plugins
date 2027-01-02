// head_row: one row's logits x @ w^T in F32, 8 bits in groups of 64. The statements and their order are those of MLX's affine_qmv_fast in F32,
// so the words are too; MLX first writes every scale and bias out in F32. A threadgroup is 2 simdgroups of 4 outputs each.
#pragma METAL fp contract(off)
const int lane = int(thread_index_in_simdgroup);
const int row = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 4;
float res[4];
for (int r = 0; r < 4; ++r) res[r] = 0.0f;
for (int k = lane * 8; k < K; k += 256) {
  float v[8];
  float sum = 0.0f;
  for (int i = 0; i < 8; ++i) {
    v[i] = float(x[k + i]);
    sum = sum + v[i];
  }
  for (int r = 0; r < 4; ++r) {
    const size_t at = size_t(row + r) * K + k;
    float acc = 0.0f;
    for (int j = 0; j < 2; ++j) {
      const uint c = w[at / 4 + j];
      acc = metal::fma(v[j * 4], float(c & 255u), acc);
      acc = metal::fma(v[j * 4 + 1], float((c >> 8) & 255u), acc);
      acc = metal::fma(v[j * 4 + 2], float((c >> 16) & 255u), acc);
      acc = metal::fma(v[j * 4 + 3], float(c >> 24), acc);
    }
    res[r] = res[r] + metal::fma(float(s[at / 64]), acc, sum * float(b[at / 64]));
  }
}
for (int r = 0; r < 4; ++r) {
  const float y = simd_sum(res[r]);
  if (lane == 0) out[row + r] = y;
}
