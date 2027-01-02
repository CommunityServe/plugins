// hc_row: all that lies between two sublayers, up to 16 rows, in one launch. The last sublayer's output `y` is normed (`y_norm`) and added
// to the streams, h[r, i] = stream[r, i] + gates_in[r, 4 + i] norm(y[r]); the new streams are mixed, m = (fn h) / rms(h); their gated sum
// sum_i (sigmoid(m_i scale[0] + base[i]) + eps[1]) h_i is normed (`x_norm`) into `x`, the next sublayer's input. `gates` [R, 8] are those four
// and the next sublayer's own, eps[2] sigmoid(m_i scale[1] + base[i]) + eps[1] for i = 4..7. eps[0] is every norm's. MIX = 4, the head: the
// last four are zero.
// A row is NT threadgroups, each with a slice of every mix; the last to count itself in on the row's word does the rest.
// copied_from: the hy4f community plugin's hc_pre_body.metal, itself after mlx-serve's glm5_next and oMLX's `hc_pre_fused`; edits: the
// output norm of `y`, one stream form, a thread an element of the slice, the head by MIX alone.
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
  for (int i = 0; i < HC; ++i) {
    device atomic_uint* h = (device atomic_uint*)(stream + row * K + i * D + d);
    float4 v;
    for (int j = 0; j < 4; ++j) v[j] = as_type<float>(atomic_load_explicit(h + j, memory_order_relaxed));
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
  for (int j = 0; j < 4; ++j) x[row * D + d + j] = bfloat(x_norm[d + j] * (sum[u][j] * xinv));
}
if (tid < 8) gates[row * 8 + tid] = tid < HC ? p[tid] : tid < MIX ? eps[2] / (1.0f + metal::precise::exp(-(tot[tid] * inv * scale[1] + base[tid]))) + eps[1] : 0.0f;
