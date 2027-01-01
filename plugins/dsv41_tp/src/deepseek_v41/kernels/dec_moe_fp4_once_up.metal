//! Kernel by bradleypeters, offered in CommunityServe/plugins#142 (see NOTICE).
// dec_moe_fp4_once_up: `dec_moe_fp4_up` for a few rows, each routed expert read once for up to RG of its slots. One simdgroup per (output
// column, slot) as there: an expert's first slot computes every slot that picks it, up to RG a pass, and the others return.
// A slot looks through the R * TOPK picks itself, so no plan launch runs before it. The same words as `dec_moe_fp4_up`.
const uint lane = thread_index_in_simdgroup;
const uint sg = thread_position_in_grid.x / 32;
constexpr uint S = uint(TOPK) * uint(R);
const uint u = sg % (S + 1);
const uint n0 = sg / (S + 1);
if (n0 >= uint(N)) return;
if (u == S) {
  dec_twin_up_shared<R, 1, K, N, TOPK, T>(sw, sscales, n0, x, 0, lim[0], out, lane);
  return;
}
const uint id = inds[u];
for (uint s = 0; s < u; ++s) if (inds[s] == id) return;
const size_t row = size_t(id) * (2 * N) + n0;
for (uint s = u; s < S;) {
  uint sl[RG];
  float wt[RG];
  uint m = 0;
  for (; s < S && m < uint(RG); ++s) if (inds[s] == id) {
    sl[m] = s;
    wt[m] = wts[s];
    ++m;
  }
  if (m == 0) break;
  dec_twin_up_slots_m<RG, 1, K, N, TOPK, T>(w, scales, row, x, sl, wt, lim[0], n0, out, lane, m);
}
