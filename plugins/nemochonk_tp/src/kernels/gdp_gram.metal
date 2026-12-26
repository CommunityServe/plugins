// What a block of TB tokens needs that no value row changes, per head: `solve` (N x N) turns the keys' residuals into
// their corrections, `carry` (TB x N) turns corrections into each query's share, then the decays. Tokens past the end
// count as keys of zero and no decay.
constexpr int N = TB * Khh;
constexpr int V = N + TB;
constexpr int S4 = Dk / 4;
const int tid = int(thread_position_in_threadgroup.x);
const int hv = int(threadgroup_position_in_grid.y);
const int bi = int(threadgroup_position_in_grid.z);
const int t0 = bi * TB;
const int T_len = q_hat_shape[1];

threadgroup float4 x_s[V][S4];
threadgroup float4 w_s[V][N / 4];
for (int p = tid; p < V * S4; p += NT) {
  const int a = p / S4;
  const int c = p % S4;
  const int t = t0 + (a < N ? a / Khh : a - N);
  float4 x = float4(0.0f);
  if (t < T_len) {
    const size_t row = size_t(t) * size_t(H) + size_t(hv);
    const device float* src = a < N ? k_hat + (row * size_t(Khh) + size_t(a % Khh)) * size_t(Dk) : q_hat + row * size_t(Dk);
    x = float4(src[c * 4], src[c * 4 + 1], src[c * 4 + 2], src[c * 4 + 3]);
  }
  x_s[a][c] = x;
}
float g[TB];
for (int r = 0; r < TB; ++r)
  g[r] = t0 + r < T_len ? float(g_decay[long(t0 + r) * g_decay_strides[1] + long(hv) * g_decay_strides[2]]) : 1.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

// Each key's and query's product with the block's earlier keys, scaled by the decay between their tokens.
device float* w = gram + (size_t(bi) * size_t(H) + size_t(hv)) * size_t(V * N + TB + N);
for (int p = tid; p < V * N; p += NT) {
  const int a = p / N;
  const int c = p % N;
  const int t = a < N ? a / Khh : a - N;
  const int u = c / Khh;
  float d = 0.0f;
  if (a < N ? c < a : u <= t) {
    float4 s = float4(0.0f);
    for (int i = 0; i < S4; ++i) s = fma(x_s[a][i], x_s[c][i], s);
    d = (s.x + s.y) + (s.z + s.w);
    for (int r = u + 1; r <= t; ++r) d *= g[r];
  }
  reinterpret_cast<threadgroup float*>(w_s[a])[c] = d;
  if (a >= N) w[p] = d;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < N) {
  // Column `tid` of the inverse of (1 + beta * w), times beta: one forward substitution a thread.
  float4 col[N / 4];
  float b[N];
#pragma clang loop unroll(full)
  for (int a = 0; a < N; ++a) {
    const int t = t0 + a / Khh;
    b[a] = t < T_len ? float(beta[long(t) * beta_strides[1] + long(hv) * beta_strides[2] + long(a % Khh) * beta_strides[3]]) : 0.0f;
  }
#pragma clang loop unroll(full)
  for (int i = 0; i < N / 4; ++i) col[i] = float4(0.0f);
#pragma clang loop unroll(full)
  for (int a = 0; a < N; ++a) {
    float s = a == tid ? 1.0f : 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i * 4 < a; ++i) s -= dot(w_s[a][i], col[i]);
    col[a / 4][a % 4] = a < tid ? 0.0f : s * b[a];
  }
#pragma clang loop unroll(full)
  for (int a = 0; a < N; ++a) w[a * N + tid] = col[a / 4][a % 4];
}
// The decay from the block's start to each token, and from each key to the block's end.
if (tid < TB) {
  float d = 1.0f;
  for (int r = 0; r <= tid; ++r) d *= g[r];
  w[V * N + tid] = d;
}
if (tid < N) {
  float d = 1.0f;
  for (int r = tid / Khh + 1; r < TB; ++r) d *= g[r];
  w[V * N + TB + tid] = d;
}
