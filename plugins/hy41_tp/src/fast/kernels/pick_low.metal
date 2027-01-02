// pick_low: the low vector a drafted token's logits are corrected by, [N]: scale[slot] (down (silu(gate) up)), where [gate, up] = row[slot] + token, K numbers
// each. The statements are those of MLX's launches one after the other, each result rounded to BF16, and of its affine_qmv_fast at 8 bits in groups of
// 64, so that the words are too. A threadgroup is 2 simdgroups of 4 outputs each; each makes the K products it reads itself.
#pragma METAL fp contract(off)
const int lane = int(thread_index_in_simdgroup);
const device bfloat* own = row + size_t(slot[0]) * (2 * K);
const int first = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 4;
float res[4];
for (int r = 0; r < 4; ++r) res[r] = 0.0f;
for (int k = lane * 8; k < K; k += 256) {
  float v[8];
  float sum = 0.0f;
  for (int i = 0; i < 8; ++i) {
    const bfloat g = own[k + i] + token[k + i];
    const bfloat u = own[K + k + i] + token[K + k + i];
    const auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
    const bfloat open = (g < 0) ? y : 1 - y;
    const bfloat silu = g * open;
    const bfloat x = silu * u;
    v[i] = float(x);
    sum = sum + v[i];
  }
  for (int r = 0; r < 4; ++r) {
    const size_t from = size_t(first + r) * K + k;
#ifdef HY_BF16
    const device bfloat4* pair = (const device bfloat4*)w + from / 4;
    for (int j = 0; j < 2; ++j) {
      const float4 weights = float4(pair[j]);
      for (int z = 0; z < 4; ++z) res[r] = metal::fma(v[j * 4 + z], weights[z], res[r]);
    }
#else
    float acc = 0.0f;
    for (int j = 0; j < 2; ++j) {
      const uint c = w[from / 4 + j];
      acc = metal::fma(v[j * 4], float(c & 255u), acc);
      acc = metal::fma(v[j * 4 + 1], float((c >> 8) & 255u), acc);
      acc = metal::fma(v[j * 4 + 2], float((c >> 16) & 255u), acc);
      acc = metal::fma(v[j * 4 + 3], float(c >> 24), acc);
    }
    res[r] = res[r] + metal::fma(float(s[from / 64]), acc, sum * float(b[from / 64]));
#endif
  }
}
for (int r = 0; r < 4; ++r) {
  const bfloat y = bfloat(simd_sum(res[r]));
  const bfloat low = y * scale[slot[0]];
  if (lane == 0) out[first + r] = low;
}
