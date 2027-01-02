#pragma METAL fp contract(off)
// engram_gate: the streams of a row with the last sublayer's output and a table's part in them. A threadgroup of D / 4 threads makes one stream of one
// row, each thread four numbers of it; `MANY`: of several rows, a row's four streams one behind the other. out = h + add, h = stream_in + gate norm(y)
// as in hc_stream, add = main (sigmoid(sign(z) sqrt|z|) + scale), z the dot product of the normed key and the normed h, main = norm(value) gamma. Each
// sum adds in the order, and each number is rounded to BF16 where the launches do that it takes the place of (MLX's rms_norm, sum and elementwise
// kernels, and hc_stream).
constexpr int HC = 4, READS = 4, SGS = D / READS / 32, ADDERS = 256, ADDER_SGS = ADDERS / 32;
const int tid = int(thread_index_in_threadgroup), sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
const int group = int(threadgroup_position_in_grid.x), s = MANY ? group % HC : group, row = MANY ? group / HC : 0, first = READS * tid;
const size_t from = size_t(row) * D;
const device bfloat* key = s == 0 ? key0 : s == 1 ? key1 : s == 2 ? key2 : key3;
threadgroup float y_sums[ADDER_SGS], value_sums[32], key_sums[32], query_sums[32], dot_sums[32];
if (sg == 0) value_sums[lane] = key_sums[lane] = query_sums[lane] = dot_sums[lane] = 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

float v[READS], k[READS];
float vv = 0.0f, kk = 0.0f, yy = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < READS; ++i) {
  v[i] = float(bfloat(float(value[from + first + i]) + float(bias[first + i])));
  k[i] = float(bfloat(float(key[from + first + i]) + float(bias[(1 + s) * D + first + i])));
  vv = fma(v[i], v[i], vv);
  kk = fma(k[i], k[i], kk);
}
if (tid < ADDERS) for (int d = tid; d < D; d += ADDERS) yy = fma(float(y[from + d]), float(y[from + d]), yy);
vv = simd_sum(vv);
kk = simd_sum(kk);
yy = simd_sum(yy);
if (lane == 0) {
  value_sums[sg] = vv;
  key_sums[sg] = kk;
  if (sg < ADDER_SGS) y_sums[sg] = yy;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

yy = 0.0f;
for (int q = 0; q < ADDER_SGS; ++q) yy += y_sums[q];
const float y_inv = metal::precise::rsqrt(yy / float(D) + eps[0]);
const float v_inv = metal::precise::rsqrt(simd_sum(value_sums[lane]) / float(D) + eps[1]);
const float k_inv = metal::precise::rsqrt(simd_sum(key_sums[lane]) / float(D) + eps[1]);
float h[READS];
float hh = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < READS; ++i) {
  const int d = first + i;
  h[i] = fma(gates_in[row * 2 * HC + HC + s], y_norm[d] * (float(y[from + d]) * y_inv), stream_in[HC * from + s * D + d]);
  hh = fma(h[i], h[i], hh);
}
hh = simd_sum(hh);
if (lane == 0) query_sums[sg] = hh;
threadgroup_barrier(mem_flags::mem_threadgroup);

const float h_inv = metal::precise::rsqrt(simd_sum(query_sums[lane]) / float(D) + eps[1]);
float z = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < READS; ++i) {
  const int at = s * D + first + i;
  const float a = float(bfloat(float(key_norm[at]) * float(bfloat(k[i] * k_inv))));
  const float b = float(query_norm[at]) * (h[i] * h_inv);
  const float ab = a * b;
  z = ab + z;
}
z = simd_sum(z);
if (lane == 0) dot_sums[sg] = z;
threadgroup_barrier(mem_flags::mem_threadgroup);

z = simd_sum(dot_sums[lane]) * eps[2];
const float size = metal::abs(z);
const float root = metal::precise::sqrt(size > 1e-6f ? size : 1e-6f) * float(int(z > 0.0f) - int(z < 0.0f));
const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(root)));
const float gate = root < 0.0f ? e : 1.0f - e;
#pragma clang loop unroll(full)
for (int i = 0; i < READS; ++i) {
  const int d = first + i;
  const float main = float(bfloat(float(bfloat(v[i] * v_inv)) * float(gamma[d])));
  const float add = main * (gate + float(scale[s * D + d]));
  out[HC * from + s * D + d] = h[i] + (silent[row] ? 0.0f : add);
}
