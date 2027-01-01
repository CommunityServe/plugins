// five: an 8-bit matrix, groups of 64, times the five rows that the next sublayer's input is a weighted sum of: x_norm stream_in[i] for i = 0..3
// and x_norm y_norm y. They are there before hc_row begins, so this runs beside it; `five_join.metal` adds the products up. Each pair of
// codes is read once for the five. A simdgroup makes OUTS outputs, a lane eight neighbouring inputs of every 256; SGS simdgroups a threadgroup.
#pragma METAL fp contract(off)
constexpr int ROWS = 5;
const int lane = int(thread_index_in_simdgroup);
const int e = (int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup)) * OUTS;
float res[ROWS][OUTS];
#pragma clang loop unroll(full)
for (int i = 0; i < ROWS; ++i) {
  #pragma clang loop unroll(full)
  for (int o = 0; o < OUTS; ++o) res[i][o] = 0.0f;
}
#pragma clang loop unroll(disable)
for (int k = 8 * lane; k < D; k += 256) {
#ifdef HY_BF16
  bfloat4 weights[OUTS][2];
  #pragma clang loop unroll(full)
  for (int o = 0; o < OUTS; ++o) {
    const device bfloat4* pair = (const device bfloat4*)w + ((e + o) * D + k) / 4;
    weights[o][0] = pair[0];
    weights[o][1] = pair[1];
  }
#else
  uint2 codes[OUTS];
  float scale[OUTS], bias[OUTS];
  #pragma clang loop unroll(full)
  for (int o = 0; o < OUTS; ++o) {
    const int at = (e + o) * D + k;
    codes[o] = ((const device uint2*)w)[at / 8];
    scale[o] = float(s[at / 64]);
    bias[o] = float(b[at / 64]);
  }
#endif
  float dots[ROWS][OUTS], sums[ROWS];
  #pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; ++i) {
    sums[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (int o = 0; o < OUTS; ++o) dots[i][o] = 0.0f;
  }
  #pragma clang loop unroll(full)
  for (int j = 0; j < 8; ++j) {
    const int d = k + j;
    const float gamma = x_norm[d];
    float v[ROWS];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) v[i] = gamma * stream_in[i * D + d];
    v[4] = gamma * (y_norm[d] * float(y[d]));
    float code[OUTS];
    #pragma clang loop unroll(full)
#ifdef HY_BF16
    for (int o = 0; o < OUTS; ++o) code[o] = float(weights[o][j / 4][j & 3]);
#else
    for (int o = 0; o < OUTS; ++o) code[o] = float((codes[o][j / 4] >> (8 * (j & 3))) & 255u);
#endif
    #pragma clang loop unroll(full)
    for (int i = 0; i < ROWS; ++i) {
      sums[i] += v[i];
      #pragma clang loop unroll(full)
      for (int o = 0; o < OUTS; ++o) dots[i][o] = metal::fma(v[i], code[o], dots[i][o]);
    }
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < ROWS; ++i) {
    #pragma clang loop unroll(full)
#ifdef HY_BF16
    for (int o = 0; o < OUTS; ++o) res[i][o] += dots[i][o];
#else
    for (int o = 0; o < OUTS; ++o) res[i][o] += metal::fma(scale[o], dots[i][o], bias[o] * sums[i]);
#endif
  }
}
#pragma clang loop unroll(full)
for (int i = 0; i < ROWS; ++i) {
  #pragma clang loop unroll(full)
  for (int o = 0; o < OUTS; ++o) {
    const float z = metal::simd_sum(res[i][o]);
    if (lane == 0) out[i * N + e + o] = z;
  }
}
