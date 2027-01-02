// many_row: ROWS rows bf16 [ROWS, K] times an 8-bit matrix [N, K] in groups of 64, all rows on one read of the codes. Each row gets the words of MLX's
// kernel for one row (affine_qmv_fast, K a multiple of 256): the same sums in the same order, 8 numbers a lane, F32. A SIMD group makes 2 outputs.
#pragma METAL fp contract(off)
constexpr int OUT = 2, NSG = 2;
const int K = x_shape[1], N = w_shape[0];
const int lane = int(thread_index_in_simdgroup);
const int first = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * OUT;
const device uint2* codes = (const device uint2*)w;
const device bfloat4* xs = (const device bfloat4*)x;
float res[OUT][ROWS];
#pragma clang loop unroll(full)
for (int o = 0; o < OUT; ++o)
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS; ++r) res[o][r] = 0.0f;
for (int k = lane * 8; k < K; k += 256) {
  bfloat4 a[ROWS], b4[ROWS];
  float sum[ROWS];
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS; ++r) {
    const bfloat4 p = xs[(r * K + k) / 4], q = xs[(r * K + k) / 4 + 1];
    a[r] = p;
    b4[r] = q;
    sum[r] = 0.0f + float(p.x);
    sum[r] = sum[r] + float(p.y);
    sum[r] = sum[r] + float(p.z);
    sum[r] = sum[r] + float(p.w);
    sum[r] = sum[r] + float(q.x);
    sum[r] = sum[r] + float(q.y);
    sum[r] = sum[r] + float(q.z);
    sum[r] = sum[r] + float(q.w);
  }
#pragma clang loop unroll(full)
  for (int o = 0; o < OUT; ++o) {
    const size_t at = size_t(first + o) * K + k;
    const uint2 c = codes[at / 8];
    const float4 lo = float4(float(c.x & 255u), float((c.x >> 8) & 255u), float((c.x >> 16) & 255u), float(c.x >> 24));
    const float4 hi = float4(float(c.y & 255u), float((c.y >> 8) & 255u), float((c.y >> 16) & 255u), float(c.y >> 24));
    const float sc = float(scales[at / 64]), bi = float(biases[at / 64]);
#pragma clang loop unroll(full)
    for (int r = 0; r < ROWS; ++r) {
      float acc = float(a[r].x) * lo.x;
      acc = metal::fma(float(a[r].y), lo.y, acc);
      acc = metal::fma(float(a[r].z), lo.z, acc);
      acc = metal::fma(float(a[r].w), lo.w, acc);
      acc = metal::fma(float(b4[r].x), hi.x, acc);
      acc = metal::fma(float(b4[r].y), hi.y, acc);
      acc = metal::fma(float(b4[r].z), hi.z, acc);
      acc = metal::fma(float(b4[r].w), hi.w, acc);
      const float part = metal::fma(sc, acc, sum[r] * bi);
      res[o][r] = res[o][r] + part;
    }
  }
}
#pragma clang loop unroll(full)
for (int o = 0; o < OUT; ++o)
#pragma clang loop unroll(full)
  for (int r = 0; r < ROWS; ++r) {
    const float all = simd_sum(res[o][r]);
    if (lane == 0) y[r * N + first + o] = bfloat(all);
  }
