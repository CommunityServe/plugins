// The score of column `n` by one simdgroup from the pack's BF16 weights, its sum in f32 as it is. `look`: as in dec_head4_score.metal.
#define HEAD4_SCORE_WITH(n, y, look)                                                        \
  float y;                                                                                  \
  {                                                                                         \
    float4 res = float4(0.0f);                                                              \
    for (int k = lane * 8; k < K; k += 256) {                                               \
      look                                                                                  \
      const device bfloat4* xp = (const device bfloat4*)(x + k);                            \
      const device bfloat4* wp = (const device bfloat4*)(w + size_t(n) * K + k);            \
      res = metal::fma(float4(wp[0]), float4(xp[0]), res);                                  \
      res = metal::fma(float4(wp[1]), float4(xp[1]), res);                                  \
    }                                                                                       \
    y = simd_sum((res.x + res.y) + (res.z + res.w));                                        \
  }
#define HEAD4_SCORE(n, y) HEAD4_SCORE_WITH(n, y, )
