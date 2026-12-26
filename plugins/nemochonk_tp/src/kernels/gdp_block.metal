// TB tokens of the recurrence at once, for eight value rows, every step a multiply of 8x8 tiles: the state from before
// the block meets every key and query, `gram` turns the residuals into corrections, those are added to the state.
// The rows' columns are split over Q SIMD groups: the chain of dependent tiles, not the arithmetic, sets the time.
typedef simdgroup_float8x8 Tile;
constexpr int N = TB * Khh;
constexpr int V = N + TB;
constexpr int Q = 4;
constexpr int NT = 32 * Q;
constexpr int S4 = Dk / 4;
constexpr int W4 = (V * N + TB + N) / 4;
constexpr int D8 = Dk / 8 / Q;
constexpr int XP = V * S4 / NT;
constexpr int WP = (W4 + NT - 1) / NT;
static_assert(TB == 8 && Khh == 3 && Dk == 128, "24 keys and 8 queries are four tiles, a SIMD group's columns four more");
const int tid = int(thread_position_in_threadgroup.x);
const int hv = int(threadgroup_position_in_grid.z);
const int lane = tid % 32;
const int qr = tid / 32;
// This lane's two neighbours in a tile: row `m`, columns `n` and `n + 1`.
const int m = (lane / 4 & 4) + lane / 2 % 4;
const int n = (lane / 4 & 2) * 2 + lane % 2 * 2;
const int dv = int(threadgroup_position_in_grid.y) * 8 + m;
const int d0 = qr * D8 * 8;
const int T_len = q_hat_shape[1];
#define AT(M) reinterpret_cast<thread float2&>((M).thread_elements())
#define UNROLL _Pragma("clang loop unroll(full)")

threadgroup float4 x_s[V * S4];
threadgroup float4 w_s[W4];
threadgroup float2 p_s[Q][4][32];
const threadgroup float* x = reinterpret_cast<const threadgroup float*>(x_s);
const threadgroup float2* x2 = reinterpret_cast<const threadgroup float2*>(x_s);
const threadgroup float* w = reinterpret_cast<const threadgroup float*>(w_s);
const threadgroup float* c_w = w + V * N;
const threadgroup float* e_w = c_w + TB;

const size_t s_off = (size_t(hv) * size_t(Dv) + size_t(dv)) * size_t(Dk) + size_t(d0 + n);
Tile S[D8];
UNROLL for (int c = 0; c < D8; ++c) AT(S[c]) = float2(state_in[s_off + c * 8], state_in[s_off + c * 8 + 1]);

// Each round reads the block after the one it computes, so no step waits for device memory. Past the end all is zero.
float4 nx[XP], nw[WP];
float2 nv[3];
#define FETCH(t1) \
  UNROLL for (int i = 0; i < XP; ++i) { \
    const int a = (tid + i * NT) / S4; \
    const int c = (tid + i * NT) % S4 * 4; \
    const int t = (t1) + (a < N ? a / Khh : a - N); \
    nx[i] = float4(0.0f); \
    if (t < T_len) { \
      const size_t r = size_t(t) * size_t(H) + size_t(hv); \
      const device float* f = (a < N ? k_hat + (r * size_t(Khh) + size_t(a % Khh)) * size_t(Dk) : q_hat + r * size_t(Dk)) + c; \
      nx[i] = float4(f[0], f[1], f[2], f[3]); \
    } \
  } \
  UNROLL for (int i = 0; i < WP; ++i) if (tid + i * NT < W4 && (t1) < T_len) { \
    const device float* f = gram + (size_t((t1) / TB) * size_t(H) + size_t(hv)) * size_t(W4 * 4) + size_t((tid + i * NT) * 4); \
    nw[i] = float4(f[0], f[1], f[2], f[3]); \
  } \
  UNROLL for (int j = 0; j < 3; ++j) UNROLL for (int e = 0; e < 2; ++e) { \
    const int a = j * 8 + n + e; \
    const int t = (t1) + a / Khh; \
    nv[j][e] = t < T_len ? v_act[((size_t(t) * size_t(H) + size_t(hv)) * size_t(Khh) + size_t(a % Khh)) * size_t(Dv) + size_t(dv)] : 0.0f; \
  }
FETCH(0)
for (int t0 = 0; t0 < T_len; t0 += TB) {
  float2 v[3];
  {
    UNROLL for (int i = 0; i < XP; ++i) x_s[tid + i * NT] = nx[i];
    UNROLL for (int i = 0; i < WP; ++i) if (tid + i * NT < W4) w_s[tid + i * NT] = nw[i];
    UNROLL for (int j = 0; j < 3; ++j) v[j] = nv[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  FETCH(t0 + TB)

  Tile P[4], C[3], X, R[3], Y;
  UNROLL for (int j = 0; j < 4; ++j) AT(P[j]) = float2(0.0f);
  UNROLL for (int c = 0; c < D8; ++c) UNROLL for (int j = 0; j < 4; ++j) {
    const int at = (j * 8 + n) * Dk + d0 + c * 8 + m;
    AT(X) = float2(x[at], x[at + Dk]);
    simdgroup_multiply_accumulate(P[j], S[c], X, P[j]);
  }
  UNROLL for (int j = 0; j < 4; ++j) p_s[qr][j][lane] = AT(P[j]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  UNROLL for (int j = 0; j < 4; ++j)
    AT(P[j]) = (p_s[0][j][lane] + p_s[1][j][lane]) + (p_s[2][j][lane] + p_s[3][j][lane]);

  UNROLL for (int j = 0; j < 3; ++j) AT(R[j]) = v[j] - AT(P[j]) * float2(c_w[(j * 8 + n) / Khh], c_w[(j * 8 + n + 1) / Khh]);
  AT(Y) = AT(P[3]) * float2(c_w[n], c_w[n + 1]);
  UNROLL for (int i = 0; i < 3; ++i) {
    AT(C[i]) = float2(0.0f);
    UNROLL for (int j = 0; j <= i; ++j) {
      const int at = (i * 8 + n) * N + j * 8 + m;
      AT(X) = float2(w[at], w[at + N]);
      simdgroup_multiply_accumulate(C[i], R[j], X, C[i]);
    }
    const int at = (N + n) * N + i * 8 + m;
    AT(X) = float2(w[at], w[at + N]);
    simdgroup_multiply_accumulate(Y, C[i], X, Y);
    AT(C[i]) *= float2(e_w[i * 8 + n], e_w[i * 8 + n + 1]);
  }
  if (qr == 0) UNROLL for (int e = 0; e < 2; ++e) if (t0 + n + e < T_len)
    y[(size_t(t0 + n + e) * size_t(H) + size_t(hv)) * size_t(Dv) + size_t(dv)] = AT(Y)[e];

  UNROLL for (int c = 0; c < D8; ++c) {
    AT(S[c]) *= c_w[TB - 1];
    UNROLL for (int j = 0; j < 3; ++j) {
      AT(X) = x2[((j * 8 + m) * Dk + d0 + c * 8 + n) / 2];
      simdgroup_multiply_accumulate(S[c], C[j], X, S[c]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

UNROLL for (int c = 0; c < D8; ++c) {
  state_out[s_off + c * 8] = AT(S[c]).x;
  state_out[s_off + c * 8 + 1] = AT(S[c]).y;
}
#undef AT
#undef FETCH
#undef UNROLL
