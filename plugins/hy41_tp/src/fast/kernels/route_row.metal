// route_row: one row's router of 512 experts in one launch: the E logits x @ w^T in F32 from BF16 numbers, the 16 best by sigmoid + bias, their
// sigmoids, of which route_weights makes the weights, and their ids doubled, which name the experts' gates among the gate and up rows.
// The sums are those of MLX's F32 matrix by vector product (gemv.h: a lane takes 4 inputs of each 128, the lanes are added in halves); BF16
// numbers are the same in F32. The sigmoids are the statements of the kit's router (router.fmt.metal, sigmoid_bias), and the picks are its picks.
// A simdgroup sums two rows of the router and asks for four strips of 128 inputs before it uses the first. The last of the E / 8 threadgroups to
// count itself in picks.
#pragma METAL fp contract(off)
constexpr int NT = E / 8, PICKS = 16;
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = int(thread_index_in_threadgroup);
const int e0 = (int(threadgroup_position_in_grid.x) * 4 + sg) * 2;
float acc[2] = {0.0f, 0.0f};
const device bfloat4* xv = (const device bfloat4*)x + lane;
const device bfloat4* wv = (const device bfloat4*)w + e0 * (D / 4) + lane;
#pragma clang loop unroll(disable)
for (int block = 0; block < D / 4; block += 128) {
  bfloat4 v[4], a[4], b[4];
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const int k = block + 32 * i;
    v[i] = xv[k];
    a[i] = wv[k];
    b[i] = wv[k + D / 4];
  }
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    const float4 p = float4(v[i]), q = float4(a[i]), r = float4(b[i]);
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      acc[0] = metal::fma(q[j], p[j], acc[0]);
      acc[1] = metal::fma(r[j], p[j], acc[1]);
    }
  }
}
for (int r = 0; r < 2; ++r) {
  float s = acc[r];
  for (int n = 0; n < 5; ++n) s = s + simd_shuffle_xor(s, ushort(16 >> n));
  if (lane == 0) atomic_store_explicit((device atomic_float*)logits + e0 + r, s, memory_order_relaxed);
}
// What another threadgroup reads goes as atomics: a plain load can hit another core's stale cache.
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup_barrier(mem_flags::mem_device);
threadgroup bool last[1];
if (tid == 0) last[0] = atomic_fetch_add_explicit((device atomic_uint*)counter, 1u, memory_order_relaxed) == uint(NT - 1);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!last[0]) return;
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

// The 16 best by two rankings, of equal keys the lowest expert first. They lie in the 16 of the 64 groups of 8 neighbours whose best key is highest: a
// group left out has 16 others before it, each with a key that is higher, or equal with a lower expert. So the 64 best keys are ranked, then the 128
// keys of the 16 groups. A key that is no number counts as the lowest: beside it every rank is still given once, so each place is written, by one thread.
threadgroup float4 quads[E / 4];
threadgroup float4 peaks[NT / 4];
threadgroup float4 cand[32];
threadgroup float4 who[32];
threadgroup float raw[E];
threadgroup uint chosen[PICKS];
threadgroup uint best[PICKS];
threadgroup float* key = (threadgroup float*)quads;
for (int e = tid; e < E; e += 128) {
  const float l = atomic_load_explicit((device atomic_float*)logits + e, memory_order_relaxed);
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
  const float s = l < 0.0f ? y : 1.0f - y;
  const float k = s + bias[e];
  key[e] = k > -INFINITY ? k : -INFINITY;
  raw[e] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < NT) {
  float top = -INFINITY;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 8; ++i) top = metal::max(top, key[8 * tid + i]);
  ((threadgroup float*)peaks)[tid] = top;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < NT) {
  const float own = ((threadgroup float*)peaks)[tid];
  float n[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma clang loop unroll(disable)
  for (int q = 0; q < NT / 4; ++q) {
    const float4 v = peaks[q];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) n[i] += (v[i] > own || (v[i] == own && 4 * q + i < tid)) ? 1.0f : 0.0f;
  }
  const uint rank = uint((n[0] + n[1]) + (n[2] + n[3]));
  if (rank < uint(PICKS)) chosen[rank] = uint(tid);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint mine = metal::min(chosen[tid / 8], uint(NT - 1)) * 8u + uint(tid % 8);
const float own = key[mine], me = float(mine);
((threadgroup float*)cand)[tid] = own;
((threadgroup float*)who)[tid] = me;
threadgroup_barrier(mem_flags::mem_threadgroup);
float n[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma clang loop unroll(disable)
for (int q = 0; q < 32; q += 2) {
  #pragma clang loop unroll(full)
  for (int p = 0; p < 2; ++p) {
    const float4 v = cand[q + p], w = who[q + p];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) n[4 * p + i] += (v[i] > own || (v[i] == own && w[i] < me)) ? 1.0f : 0.0f;
  }
}
const uint rank = uint(((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7])));
if (rank < uint(PICKS)) best[rank] = mine;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
const uint pick = lane < PICKS ? metal::min(best[lane], uint(E - 1)) : 0u;
if (lane < PICKS) {
  ids[lane] = pick;
  twice[lane] = 2u * pick;
  sigmoids[lane] = raw[pick];
}
