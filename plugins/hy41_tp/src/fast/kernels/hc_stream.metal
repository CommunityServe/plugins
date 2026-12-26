// hc_stream: the streams themselves after a sublayer, h[r, i] = stream[r, i] + gates_in[r, 4 + i] norm(y[r]), for a layer that adds to them.
// A threadgroup is a row.
constexpr int HC = 4, NSG = TPG / 32;
const int tid = int(thread_index_in_threadgroup);
const size_t row = threadgroup_position_in_grid.x;
threadgroup float squares[NSG];
float ss = 0.0f;
for (int d = tid; d < D; d += TPG) {
  const float v = float(y[row * D + d]);
  ss = fma(v, v, ss);
}
ss = simd_sum(ss);
if (thread_index_in_simdgroup == 0) squares[simdgroup_index_in_threadgroup] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
ss = 0.0f;
for (int q = 0; q < NSG; ++q) ss += squares[q];
const float inv = metal::precise::rsqrt(ss / float(D) + eps[0]);
for (int k = tid; k < HC * D; k += TPG) {
  const int d = k % D;
  stream[row * HC * D + k] = fma(gates_in[row * 8 + HC + k / D], y_norm[d] * (float(y[row * D + d]) * inv), stream_in[row * HC * D + k]);
}
