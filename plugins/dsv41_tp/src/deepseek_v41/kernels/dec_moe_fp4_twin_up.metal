//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_moe_fp4_twin_up.metal at 60ae12c3 (trimmed).
// dec_moe_fp4_twin_up: `dec_moe_fp4_up` over up to 64 rows, expert-major. Item u * (N / CS) + column block: u < SG the
// shared expert over SRG rows, then the plan's entries over their slots, RG a pass. The grid's simdgroups take the items
// in turn; a pass decodes CS columns' codes once for all its rows.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
const uint SG = (R + SRG - 1) / SRG;
const float l = lim[0];
constexpr uint CB = uint(N) / uint(CS);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < (V + SG) * CB; item += sgs) {
  const uint u = item / CB;
  const uint n0 = (item % CB) * uint(CS);
  if (u < SG) {
    const uint r0 = u * SRG;
    dec_twin_up_shared_m<SRG, CS, K, N, TOPK, T>(sw, sscales, n0, x, r0, l, out, lane, min(R - r0, uint(SRG)));
    continue;
  }
  const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
  const size_t row = size_t(inds[plan[2 + S + s0]]) * (2 * N) + n0;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    uint sl[RG];
    float wt[RG];
    for (uint i = 0; i < uint(RG); ++i) {
      sl[i] = plan[2 + S + s + min(i, m - 1)];
      wt[i] = wts[sl[i]];
    }
    dec_twin_up_slots_m<RG, CS, K, N, TOPK, T>(w, scales, row, x, sl, wt, l, n0, out, lane, m);
  }
}
