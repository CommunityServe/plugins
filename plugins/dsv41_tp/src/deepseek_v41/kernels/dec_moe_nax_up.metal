// dec_moe_nax_up: `dec_moe_fp4_twin_up`'s output from the matrix units (dec_moe_nax_header.metal), up to 128 rows. Item
// u * (N / 16) + column block: u < SG the shared expert over 16 rows, then the entries of a plan of SPAN 16.
// PULL: a simdgroup takes its next item from the plan's counter, so the cores finish together. Else the grid holds one an item.
const uint lane = thread_index_in_simdgroup;
const uint quad = lane >> 2;
const uint fx = (quad & 2) | (lane & 1), fy = (quad & 4) | ((lane >> 1) & 3);
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint SG = (R + 15) / 16;
const uint V = plan[0];
const float l = lim[0];
constexpr uint CB = uint(N) / 16;
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// MLX takes the plan for an input. No other launch reads this word, and gate/up runs before the launches behind it.
device atomic_uint* next = (device atomic_uint*)(plan + 2 + 2 * S);
uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup;
for (;; item += sgs) {
  if (PULL) item = simd_broadcast_first(lane == 0 ? atomic_fetch_add_explicit(next, 1u, memory_order_relaxed) : 0u);
  if (item >= (V + SG) * CB) break;
  const uint u = item / CB, n0 = (item % CB) * 16;
  uint xr[2], slot[2];
  float wt[2];
  bool live[2];
  float acc[16];
  if (u < SG) {
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint r = 16 * u + fy + 8 * h;
      live[h] = r < R;
      xr[h] = min(r, R - 1);
      slot[h] = xr[h] * (TOPK + 1) + TOPK;
      wt[h] = 1.0f;
    }
    dec_nax_tile<true, K, N, T>(sw, sscales, n0, x, xr, live, fx, fy, acc);
  } else {
    const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint s = s0 + fy + 8 * h;
      live[h] = s < s1;
      const uint sl = plan[2 + S + min(s, s1 - 1)];
      xr[h] = sl / TOPK;
      slot[h] = xr[h] * (TOPK + 1) + sl % TOPK;
      wt[h] = wts[sl];
    }
    dec_nax_tile<false, K, N, T>(w, scales, size_t(inds[plan[2 + S + s0]]) * (2 * N) + n0, x, xr, live, fx, fy, acc);
  }
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    if (!live[h]) continue;
    vec<T, 4> y;
#pragma unroll
    for (uint j = 0; j < 4; ++j) y[j] = dec_up_act<T>(acc[4 * h + j], acc[8 + 4 * h + j], l, wt[h]);
    *(device vec<T, 4>*)(out + size_t(slot[h]) * N + n0 + 4 * fx) = y;
  }
}
