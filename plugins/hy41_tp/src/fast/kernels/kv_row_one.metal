// kv_row_one: kv_row for one row, on 256 threads. Same words. The first simdgroup sums the latent's squares, the second turns the rotary part,
// and each thread norms two of the 512 latent numbers.
constexpr int LAT = 512, ROT = 64;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
threadgroup float norm;
const float2 v = float2(((const device bfloat2*)x)[tid]);
const float2 scale = ((const device float2*)w)[tid];
if (sg == 0) {
  float ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < LAT/32; ++j) {
    const int d = int(lane) + 32*j;
    ss = fma(float(x[d]), float(x[d]), ss);
  }
  const float inv = metal::precise::rsqrt(simd_sum(ss) / float(LAT) + eps[0]);
  if (lane == 0) norm = inv;
} else if (sg == 1) {
  const float x0 = float(x[LAT + 2 * lane]), x1 = float(x[LAT + 2 * lane + 1]);
  const float cs = rot[lane], sn = rot[ROT / 2 + lane];
  out[LAT + 2 * lane] = bfloat(x0 * cs - x1 * sn);
  out[LAT + 2 * lane + 1] = bfloat(x1 * cs + x0 * sn);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
((device bfloat2*)out)[tid] = bfloat2(scale * (v * norm));
