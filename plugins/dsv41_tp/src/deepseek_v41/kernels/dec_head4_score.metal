// The score of column `n` in full, by one simdgroup: the statements of MLX's quantized product in their order and its rounding to 16 bits, so its word.
// `look`: statements before each of its rounds. One that ends them early leaves a `y` that is no score.
#define HEAD4_SCORE_WITH(n, y, look)                                           \
  float y;                                                                     \
  {                                                                            \
    float res = 0.0f;                                                          \
    for (int k = lane * 8; k < K; k += 256) {                                  \
      look                                                                     \
      float v[8];                                                              \
      float sum = 0.0f;                                                        \
      for (int i = 0; i < 8; ++i) {                                            \
        v[i] = float(x[k + i]);                                                \
        sum = sum + v[i];                                                      \
      }                                                                        \
      const size_t at = size_t(n) * K + k;                                     \
      float acc = 0.0f;                                                        \
      for (int j = 0; j < 2; ++j) {                                            \
        const uint c = w[at / 4 + j];                                          \
        acc = metal::fma(v[j * 4], float(c & 255u), acc);                      \
        acc = metal::fma(v[j * 4 + 1], float((c >> 8) & 255u), acc);           \
        acc = metal::fma(v[j * 4 + 2], float((c >> 16) & 255u), acc);          \
        acc = metal::fma(v[j * 4 + 3], float(c >> 24), acc);                   \
      }                                                                        \
      res = res + metal::fma(float(s[at / 64]), acc, sum * float(b[at / 64])); \
    }                                                                          \
    y = float(bfloat(simd_sum(res)));                                          \
  }
#define HEAD4_SCORE(n, y) HEAD4_SCORE_WITH(n, y, )
