// q_norm_b: one row's q_b @ rms_norm(x) in one launch, 8 bits in groups of 64. The statements and their order are those of MLX's
// rms_single_row and of its affine_qmv_fast behind it, so that the words are too. MLX sums the squares over K / 128 simdgroups; here each
// simdgroup makes all of those sums itself, one after the other. A threadgroup is 2 simdgroups of 4 outputs each.
#pragma METAL fp contract(off)
const int lane = int(thread_index_in_simdgroup);
float sums[K / 128];
for (int g = 0; g < K / 128; ++g) {
  float acc = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const float v = float(x[g * 128 + lane * 4 + i]);
    acc = metal::fma(v, v, acc);
  }
  sums[g] = simd_sum(acc);
}
const float all = simd_sum(lane < K / 128 ? sums[lane] : 0.0f);
const float inv = metal::precise::rsqrt(all / float(K) + eps[0]);

const int row = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 4;
float res[4];
for (int r = 0; r < 4; ++r) res[r] = 0.0f;
for (int k = lane * 8; k < K; k += 256) {
  float v[8];
  float sum = 0.0f;
  for (int i = 0; i < 8; ++i) {
    v[i] = float(bfloat(float(norm[k + i]) * float(bfloat(float(x[k + i]) * inv))));
    sum = sum + v[i];
  }
  for (int r = 0; r < 4; ++r) {
    const size_t at = size_t(row + r) * K + k;
#ifdef HY_BF16
    const device bfloat4* pair = (const device bfloat4*)w + at / 4;
    for (int j = 0; j < 2; ++j) {
      const float4 weights = float4(pair[j]);
      for (int z = 0; z < 4; ++z) res[r] = metal::fma(v[j * 4 + z], weights[z], res[r]);
    }
#else
    float acc = 0.0f;
    for (int j = 0; j < 2; ++j) {
      const uint c = w[at / 4 + j];
      acc = metal::fma(v[j * 4], float(c & 255u), acc);
      acc = metal::fma(v[j * 4 + 1], float((c >> 8) & 255u), acc);
      acc = metal::fma(v[j * 4 + 2], float((c >> 16) & 255u), acc);
      acc = metal::fma(v[j * 4 + 3], float(c >> 24), acc);
    }
    res[r] = res[r] + metal::fma(float(s[at / 64]), acc, sum * float(b[at / 64]));
#endif
  }
}
for (int r = 0; r < 4; ++r) {
  const float y = simd_sum(res[r]);
  if (lane == 0) out[row + r] = bfloat(y);
}
