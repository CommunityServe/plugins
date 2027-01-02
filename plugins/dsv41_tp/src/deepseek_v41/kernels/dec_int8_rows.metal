// dec_int8_rows: the rows of x [R, K] as int8 with one scale each, q = round(127 x / max |x|), and their squared lengths.
const uint r = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x, threads = threads_per_threadgroup.x;
const uint K = x_shape[1], sg = simdgroup_index_in_threadgroup;
threadgroup float2 part[32];
const device T* xp = x + size_t(r) * K;
float top = 0, sum = 0;
for (uint i = t; i < K; i += threads) {
  const float v = float(xp[i]);
  top = max(top, fabs(v));
  sum += v * v;
}
part[sg] = float2(simd_max(top), simd_sum(sum));
threadgroup_barrier(mem_flags::mem_threadgroup);
top = 1e-20f;
sum = 0;
for (uint i = 0; i < simdgroups_per_threadgroup; ++i) {
  top = max(top, part[i].x);
  sum += part[i].y;
}
for (uint i = t; i < K; i += threads) q[size_t(r) * K + i] = int8_t(rint(float(xp[i]) * (127.0f / top)));
if (t == 0) {
  s[r] = top / 127.0f;
  sq[r] = sum;
}
