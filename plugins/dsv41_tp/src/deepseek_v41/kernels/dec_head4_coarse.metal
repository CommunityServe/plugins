// dec_head4_coarse: a first look at one row's logits, F32 [N], from the upper four bits of the head's 8-bit codes, 8 codes a word. A code's lower half
// counts as its middle, 7.5. Scales and biases are those of the 8-bit codes. Groups and loops as MLX's quantized product.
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
    const uint c = w4[at / 8];
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) acc = metal::fma(v[j], float((c >> (4 * j)) & 15u), acc);
    const float step = float(s[at / 64]);
    res[r] = res[r] + metal::fma(16.0f * step, acc, sum * metal::fma(7.5f, step, float(b[at / 64])));
  }
}
for (int r = 0; r < 4; ++r) {
  const float y = simd_sum(res[r]);
  if (lane == 0) near[row + r] = y;
}
