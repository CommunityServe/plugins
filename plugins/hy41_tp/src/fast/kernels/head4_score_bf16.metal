// The score of column `n` in full from BF16 numbers, by one simdgroup: plain_row's statements for one row and one column, so its word.
#define HEAD4_SCORE(n, y)                                                          \
  float y;                                                                         \
  {                                                                                \
    float4 res = float4(0.0f);                                                     \
    for (int k = lane * 8; k < K; k += 256) {                                      \
      const device bfloat4* c = (const device bfloat4*)(w + size_t(n) * K + k);    \
      const device bfloat4* v = (const device bfloat4*)(x + k);                    \
      for (int j = 0; j < 2; ++j) res = metal::fma(float4(c[j]), float4(v[j]), res); \
    }                                                                              \
    y = simd_sum((res.x + res.y) + (res.z + res.w));                               \
  }
