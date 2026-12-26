// idx_blocks_top: from the blocks idx_blocks kept, a row's 512 best, and of their 4,096 scores the K best: ids ascending, ties to the lower
// id, -1 behind them. One threadgroup of TG = 512 a row.
constexpr int BS = 8, KB = 512, E = KB * BS / TG;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y), n = scores_shape[1], end = meta[8 * row + 3], len = blocks_shape[1];
const device float* mine = scores + size_t(row) * n;
threadgroup atomic_uint hist[2 * 256 + 2];
threadgroup uint part[TG / 32];
threadgroup int best[KB];
uint thr, rem;
{
  uint kk[EPT], at[EPT];
  #pragma clang loop unroll(full)
  for (int e = 0; e < EPT; ++e) {
    const int s = (int(sg) * EPT + e) * 32 + int(lane);
    kk[e] = s < len ? keys[size_t(row) * len + s] : 0u;
  }
  idx_radix<TG, EPT>(kk, uint(KB), hist, tid, lane, thr, rem);
  idx_places<TG, EPT>(kk, thr, part, sg, lane, at);
  #pragma clang loop unroll(full)
  for (int e = 0; e < EPT; ++e) {
    const bool above = kk[e] > thr;
    const uint equal = at[e] & 0xFFFFu;
    if (!above && (kk[e] != thr || equal >= rem)) continue;
    best[(at[e] >> 16) + metal::min(equal, rem)] = kk[e] == 0 ? -1 : blocks[size_t(row) * len + (int(sg) * EPT + e) * 32 + int(lane)];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint kk[E], at[E];
int id[E];
#pragma clang loop unroll(full)
for (int e = 0; e < E; ++e) {
  const int s = (int(sg) * E + e) * 32 + int(lane), b = best[s / BS];
  id[e] = b < 0 ? -1 : b * BS + s % BS;
  kk[e] = b >= 0 && id[e] < end ? idx_key(mine[id[e]]) : 0u;
}
idx_radix<TG, E>(kk, uint(K), hist, tid, lane, thr, rem);
idx_places<TG, E>(kk, thr, part, sg, lane, at);
#pragma clang loop unroll(full)
for (int e = 0; e < E; ++e) {
  const bool above = kk[e] > thr;
  const uint equal = at[e] & 0xFFFFu;
  if (!above && (kk[e] != thr || equal >= rem)) continue;
  picks[size_t(row) * K + (at[e] >> 16) + metal::min(equal, rem)] = kk[e] == 0 ? -1 : id[e];
}
