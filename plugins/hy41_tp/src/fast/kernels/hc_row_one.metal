// hc_row_one: hc_row for one row. Same words. The last threadgroup makes the new streams a second time from the old ones and `y`, by the same
// statements, four numbers at once, and reads none of what the others wrote but their sums. So `stream` must not share `stream_in`'s buffer.
constexpr int HC = 4, K = HC * D, SL = K / NT, NSG = TPG / 32;
const int g = int(threadgroup_position_in_grid.x), tid = int(thread_index_in_threadgroup);
const size_t row = threadgroup_position_in_grid.y;
if (int(row) >= y_shape[0]) return;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;

threadgroup float ysum[NSG];
float ss = 0.0f;
for (int d = tid; d < D; d += TPG) {
  const float v = float(y[row * D + d]);
  ss = fma(v, v, ss);
}
ss = simd_sum(ss);
if (lane == 0) ysum[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
ss = 0.0f;
for (int q = 0; q < NSG; ++q) ss += ysum[q];
const float yinv = metal::precise::rsqrt(ss / float(D) + eps[0]);

float acc[MIX + 1];
for (int m = 0; m <= MIX; ++m) acc[m] = 0.0f;
for (int k = g * SL + tid; k < (g + 1) * SL; k += TPG) {
  const int i = k / D, d = k % D;
  const float v = fma(gates_in[row * 8 + HC + i], y_norm[d] * (float(y[row * D + d]) * yinv), stream_in[row * K + k]);
  atomic_store_explicit((device atomic_uint*)(stream + row * K + k), as_type<uint>(v), memory_order_relaxed);
  acc[MIX] = fma(v, v, acc[MIX]);
  for (int m = 0; m < MIX; ++m) acc[m] = fma(v, fn[m * K + k], acc[m]);
}
threadgroup float red[NSG][MIX + 1];
for (int m = 0; m <= MIX; ++m) {
  const float v = simd_sum(acc[m]);
  if (lane == 0) red[sg][m] = v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// What another threadgroup reads goes as atomics: a plain load can hit another core's stale cache.
if (tid <= MIX) {
  float t = 0.0f;
  for (int q = 0; q < NSG; ++q) t += red[q][tid];
  atomic_store_explicit((device atomic_float*)parts + (row * NT + g) * (MIX + 1) + tid, t, memory_order_relaxed);
}
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup_barrier(mem_flags::mem_device);
threadgroup bool last;
if (tid == 0) last = atomic_fetch_add_explicit((device atomic_uint*)counter + row, 1u, memory_order_relaxed) == uint(NT - 1);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!last) return;

atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup float all[NT * (MIX + 1)];
threadgroup float tot[MIX + 1];
for (int q = tid; q < NT * (MIX + 1); q += TPG) all[q] = atomic_load_explicit((device atomic_float*)parts + row * NT * (MIX + 1) + q, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid <= MIX) {
  float t = 0.0f;
  for (int q = 0; q < NT; ++q) t += all[q * (MIX + 1) + tid];
  tot[tid] = t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(tot[MIX] / float(K) + eps[0]);
float p[HC];
for (int i = 0; i < HC; ++i) p[i] = 1.0f / (1.0f + metal::precise::exp(-(tot[i] * inv * scale[0] + base[i]))) + eps[1];
constexpr int EACH = (D / 4 + TPG - 1) / TPG;
float4 sum[EACH];
ss = 0.0f;
for (int u = 0; u < EACH; ++u) {
  sum[u] = 0.0f;
  const int d = 4 * (u * TPG + tid);
  if (d >= D) break;
  const float4 yn = ((const device float4*)y_norm)[d / 4];
  const float4 yv = float4(((const device bfloat4*)y)[(row * D + d) / 4]);
  const float4 ny = yn * (yv * yinv);
  const device float4* prior = (const device float4*)(stream_in + row * K);
  #pragma clang loop unroll(full)
  for (int i = 0; i < HC; ++i) {
    const float4 v = fma(float4(gates_in[row * 8 + HC + i]), ny, prior[(i * D + d) / 4]);
    sum[u] = fma(float4(p[i]), v, sum[u]);
  }
  ss += dot(sum[u], sum[u]);
}
ss = simd_sum(ss);
if (lane == 0) ysum[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
ss = 0.0f;
for (int q = 0; q < NSG; ++q) ss += ysum[q];
const float xinv = metal::precise::rsqrt(ss / float(D) + eps[0]);
for (int u = 0; u < EACH; ++u) {
  const int d = 4 * (u * TPG + tid);
  if (d >= D) break;
  const float4 xn = ((const device float4*)x_norm)[d / 4];
  ((device bfloat4*)x)[(row * D + d) / 4] = bfloat4(xn * (sum[u] * xinv));
}
if (tid < 8) gates[row * 8 + tid] = tid < HC ? p[tid] : tid < MIX ? eps[2] / (1.0f + metal::precise::exp(-(tot[tid] * inv * scale[1] + base[tid]))) + eps[1] : 0.0f;
