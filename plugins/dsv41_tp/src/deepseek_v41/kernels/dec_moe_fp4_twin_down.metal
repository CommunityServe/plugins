//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_moe_fp4_twin_down.metal at 60ae12c3 (trimmed).
// dec_moe_fp4_twin_down: `dec_moe_fp4_down`'s slot sums over up to 64 rows, expert-major, into `parts`
// [R * (TOPK + 1), N] (f32, a row per slot of `x`). Item u * (N / (NC DC)) + column block: u < SG the shared expert
// over SRG rows' last slots, then the plan's entries over their slots; a lane sums DC columns of up to RG slots a pass.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0];
const uint S = R * TOPK;
const uint V = plan[0];
const uint SG = (R + SRG - 1) / SRG;
constexpr uint CB = uint(N) / uint(NC * DC);
const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
// The same items in one of two orders. By entry, for spread routes (over 560 entries a thousand slots) of 16 rows or
// more: a column block's SG shared passes, then the next V routed items entry by entry, whose passes load their codes
// 4 bank rows x 128 B at a time (`dec_twin_down_routed_l`). Else column block by column block, every entry in turn:
// narrower calls wait on one item's latency, which the first order lengthens.
const bool by_entry = R >= 16u && V * 1000u > S * 560u;
const uint EN = V + SG;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; item < EN * CB; item += sgs) {
  const uint b = item / EN, o = item % EN, j = b * V + o - SG;
  const bool routed = by_entry && o >= SG;
  const uint u = routed ? SG + j / CB : o;
  const uint cb = routed ? j % CB : b;
  const uint d0 = cb * uint(NC * DC);
  uint xr[RG];
  if (u < SG) {
    // SWIDE: the shared pass's lanes take 2 DC columns each, the first half of its items two column blocks.
    if (SWIDE != 0 && cb >= CB / 2) continue;
    const uint ds = 2 * cb * uint(NC * DC);
    const uint r0 = u * SRG, m = min(R - r0, uint(SRG));
    uint xs[SRG];
    for (uint i = 0; i < uint(SRG); ++i) xs[i] = (r0 + min(i, m - 1)) * (TOPK + 1) + TOPK;
    if (SWIDE != 0) {
      dec_twin_down_m<SRG, 2 * DC, K, N, NC, T>(true, sw, sscales, 0, ds, x, xs, parts, lane, m);
    } else {
      dec_twin_down_m<SRG, DC, K, N, NC, T>(true, sw, sscales, 0, d0, x, xs, parts, lane, m);
    }
    continue;
  }
  const uint s0 = plan[1 + u - SG], s1 = plan[2 + u - SG];
  const size_t row0 = size_t(inds[plan[2 + S + s0]]) * N + d0;
  for (uint s = s0; s < s1; s += RG) {
    const uint m = min(s1 - s, uint(RG));
    for (uint i = 0; i < uint(RG); ++i) {
      const uint sl = plan[2 + S + s + min(i, m - 1)];
      xr[i] = sl / TOPK * (TOPK + 1) + sl % TOPK;
    }
    dec_twin_down_m<RG, DC, K, N, NC, T>(false, w, scales, row0, d0, x, xr, parts, lane, m, by_entry);
  }
}
