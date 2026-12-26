// idx_top: the K best of the `scores` [R, n] of each row, ids ascending, ties to the lower id, -1 behind them where a row has fewer. A
// threadgroup takes TG * EPT scores of a row in registers; a longer row is cut into C of them, `picks` [R, C, K] and their scores `best`,
// and a later launch (MAPPED) picks among those, `ids` [R, n] their ids. Without MAPPED the ids are the places, below meta[8 r + 3].
// copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_topk.metal at 60ae12c3; edits: chunks of a row by the same body.
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int c = int(threadgroup_position_in_grid.x), row = int(threadgroup_position_in_grid.y), n = scores_shape[1];
const int end = MAPPED ? n : meta[8 * row + 3];
const int first = c * TG * EPT + int(sg) * EPT * 32 + int(lane);
const size_t from = size_t(row) * n, to = (size_t(row) * threadgroups_per_grid.x + c) * K;
threadgroup atomic_uint hist[2 * 256 + 2];
threadgroup uint part[TG / 32];
uint kk[EPT], at[EPT], thr, rem;
#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const int s = first + 32 * e;
  kk[e] = s < end && (!MAPPED || ids[from + s] >= 0) ? idx_key(scores[from + s]) : 0u;
}
idx_radix<TG, EPT>(kk, uint(K), hist, tid, lane, thr, rem);
idx_places<TG, EPT>(kk, thr, part, sg, lane, at);
#pragma clang loop unroll(full)
for (int e = 0; e < EPT; ++e) {
  const bool above = kk[e] > thr;
  const uint equal = at[e] & 0xFFFFu;
  if (!above && (kk[e] != thr || equal >= rem)) continue;
  const size_t p = to + (at[e] >> 16) + metal::min(equal, rem);
  const int s = first + 32 * e;
  picks[p] = kk[e] == 0 ? -1 : MAPPED ? ids[from + s] : s;
  best[p] = kk[e] == 0 ? 0.0f : scores[from + s];
}
