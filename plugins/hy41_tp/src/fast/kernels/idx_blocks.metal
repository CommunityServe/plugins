// idx_blocks: a row's scores in blocks of 8. A threadgroup takes TG * EPT blocks, a block's key is its largest score's, and keeps the 512
// best, ids ascending, ties to the lower id, -1 (key 0) behind them. The K best scores of a row lie in its K best blocks.
constexpr int BS = 8, KB = 512;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int c = int(threadgroup_position_in_grid.x), row = int(threadgroup_position_in_grid.y), n = scores_shape[1];
const int end = meta[8 * row + 3], first = c * TG * EPT + int(sg) * EPT * 32 + int(lane);
const device float* mine = scores + size_t(row) * n;
const size_t to = (size_t(row) * threadgroups_per_grid.x + c) * KB;
threadgroup atomic_uint hist[2 * 256 + 2];
threadgroup uint part[TG / 32];
uint kk[EPT], at[EPT], thr, rem;
#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const int s = (first + 32 * e) * BS;
  uint m = 0u;
  #pragma clang loop unroll(full)
  for (int j = 0; j < BS; ++j) m = metal::max(m, s + j < end ? idx_key(mine[s + j]) : 0u);
  kk[e] = m;
}
idx_radix<TG, EPT>(kk, uint(KB), hist, tid, lane, thr, rem);
idx_places<TG, EPT>(kk, thr, part, sg, lane, at);
#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const bool above = kk[e] > thr;
  const uint equal = at[e] & 0xFFFFu;
  if (!above && (kk[e] != thr || equal >= rem)) continue;
  const size_t p = to + (at[e] >> 16) + metal::min(equal, rem);
  blocks[p] = kk[e] == 0 ? -1 : first + 32 * e;
  keys[p] = kk[e];
}
