// Two columns per four lanes. Reuse each activation load and conversion
// across both, with one independent dot and scale accumulator per column.
// The shared expert's two columns have a simdgroup each, TOPK and TOPK + 1.
const uint r = threadgroup_position_in_grid.y;
const uint sgi = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint first = lane & 3u, c = lane >> 2;
const uint d0 = threadgroup_position_in_grid.x * 2 * NC;
threadgroup float part[2 * NC * (TOPK + 1)];
const device T* xs = x + metal::min(sgi, uint(TOPK)) * K;
float2 acc = float2(0.0f);
if (sgi >= uint(TOPK)) {
  acc.x = dec_fp4_down_shared<K, T>(sw, sscales, d0 + c + (sgi - uint(TOPK)) * NC, xs, first, 4u);
} else {
  const size_t row = size_t(inds[sgi]) * N + d0 + c;
  const device uint4* wp = (const device uint4*)w + row * (K / 32);
  const device uint8_t* sp = scales + row * (K / 32);
  constexpr int NEXT = NC * (K / 32);
  #pragma clang loop unroll(disable)
  for (uint u = first; u < K / 32; u += 4u) {
    const uint4 a = wp[u], b = wp[NEXT + u];
    const float2 factor = float2(dec_fp4_scale(uint(sp[u])), dec_fp4_scale(uint(sp[NEXT + u])));
    float2 dots = float2(0.0f);
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
      const uint4 xv = ((const device uint4*)xs)[4*u+k];
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const float2 w0 = dec_fp4_pair((a[k] >> (8*j)) & 255u);
        const float2 w1 = dec_fp4_pair((b[k] >> (8*j)) & 255u);
        dots = metal::fma(float2(dec_up_bf(xv[j], 0)), float2(w0.x, w1.x), dots);
        dots = metal::fma(float2(dec_up_bf(xv[j], 1)), float2(w0.y, w1.y), dots);
      }
    }
    acc = metal::fma(factor, dots, acc);
  }
}
acc.x += simd_shuffle_xor(acc.x, ushort(2));
acc.y += simd_shuffle_xor(acc.y, ushort(2));
acc.x += simd_shuffle_xor(acc.x, ushort(1));
acc.y += simd_shuffle_xor(acc.y, ushort(1));
if (first == 0) {
  if (sgi < uint(TOPK)) {
    part[c * (TOPK + 1) + sgi] = acc.x;
    part[(c + NC) * (TOPK + 1) + sgi] = acc.y;
  } else part[(c + (sgi - uint(TOPK)) * NC) * (TOPK + 1) + TOPK] = acc.x;
}
