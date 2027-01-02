// kv_row_wide: kv_row with 256 threads a row, as kv_row_one has for a row alone: a simdgroup norms while another rotates, and every thread writes two
// values. The words are kv_row's.
constexpr int LAT = 512, ROT = 64, D = LAT + ROT;
const int r = int(threadgroup_position_in_grid.x);
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = thread_index_in_threadgroup;
const device bfloat* xr = x + size_t(r) * D;
device bfloat* yr = out + size_t(r) * D;
const device float* rr = rot + size_t(r) * ROT;
threadgroup float norm;
const float2 v = float2(float(xr[2 * tid]), float(xr[2 * tid + 1]));
const float2 scale = float2(w[2 * tid], w[2 * tid + 1]);
if (sg == 0) {
  float ss = 0.0f;
  #pragma clang loop unroll(full)
  for (int j = 0; j < LAT / 32; ++j) {
    const int d = int(lane) + 32 * j;
    ss = fma(float(xr[d]), float(xr[d]), ss);
  }
  const float inv = metal::precise::rsqrt(simd_sum(ss) / float(LAT) + eps[0]);
  if (lane == 0) norm = inv;
} else if (sg == 1) {
  const float x0 = float(xr[LAT + 2 * lane]), x1 = float(xr[LAT + 2 * lane + 1]);
  const float cs = rr[lane], sn = rr[ROT / 2 + lane];
  yr[LAT + 2 * lane] = bfloat(x0 * cs - x1 * sn);
  yr[LAT + 2 * lane + 1] = bfloat(x1 * cs + x0 * sn);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
yr[2 * tid] = bfloat(scale[0] * (v[0] * norm));
yr[2 * tid + 1] = bfloat(scale[1] * (v[1] * norm));
