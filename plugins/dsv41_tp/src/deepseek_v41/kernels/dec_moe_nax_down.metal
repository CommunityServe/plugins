// dec_moe_nax_down: `dec_moe_fp4_twin_down`'s slot sums `parts` [R * (TOPK + 1), N] (f32, a row per slot of `x`) from the
// matrix units (dec_moe_nax_header.metal), up to 128 rows. Item u * (N / 32) + column block: u < SG the shared expert over
// 16 rows, then the entries of a plan of SPAN 16.
const uint lane = thread_index_in_simdgroup;
const uint quad = lane >> 2;
const uint fx = (quad & 2) | (lane & 1), fy = (quad & 4) | ((lane >> 1) & 3);
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint SG = (R + 15) / 16;
const uint V = plan[0];
constexpr uint CB = uint(N) / 32;
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (V + SG) * CB; item += sgs) {
  const uint u = item / CB, n0 = (item % CB) * 32;
  uint slot[2];
  bool live[2];
  float acc[16];
  if (u < SG) {
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint r = 16 * u + fy + 8 * h;
      live[h] = r < R;
      slot[h] = min(r, R - 1) * (TOPK + 1) + TOPK;
    }
    dec_nax_tile<true, K, 16, T>(sw, sscales, n0, x, slot, live, fx, fy, acc);
  } else {
    const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
#pragma unroll
    for (uint h = 0; h < 2; ++h) {
      const uint s = s0 + fy + 8 * h;
      live[h] = s < s1;
      const uint sl = plan[2 + S + min(s, s1 - 1)];
      slot[h] = sl / TOPK * (TOPK + 1) + sl % TOPK;
    }
    dec_nax_tile<false, K, 16, T>(w, scales, size_t(inds[plan[2 + S + s0]]) * N + n0, x, slot, live, fx, fy, acc);
  }
#pragma unroll
  for (uint h = 0; h < 2; ++h) {
    if (!live[h]) continue;
    device float4* y = (device float4*)(parts + size_t(slot[h]) * N + n0 + 4 * fx);
    y[0] = float4(acc[4 * h], acc[4 * h + 1], acc[4 * h + 2], acc[4 * h + 3]);
    y[4] = float4(acc[8 + 4 * h], acc[9 + 4 * h], acc[10 + 4 * h], acc[11 + 4 * h]);
  }
}
