// dec_head4_lead: the score in full of the coarse leader among the columns that are not blocked. Every column of a higher or an equal score then lies, by its
// coarse score and its bound, at `bar[0]` or above. bar[1]: the row's length, rounded up; -1 where the bound does not hold, so that every column stays
// open: a row with a NaN, an infinite or a huge number, or one so small that its squares vanish. One threadgroup of 32 simdgroups.
#pragma METAL fp contract(off)
const int tid = int(thread_index_in_threadgroup), lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
threadgroup float tops[32];
threadgroup uint places[32];
threadgroup float squares[32];
float top = -INFINITY;
uint place = 0u;
for (int n = tid; n < N; n += 1024) {
  const float v = near[n];
  if (v > top && !(MASKED && blocked[LO + n] != 0)) {
    top = v;
    place = uint(n);
  }
}
float sq = 0.0f;
for (int i = tid; i < K; i += 1024) sq = metal::fma(float(x[i]), float(x[i]), sq);
const float most = simd_max(top);
const uint first = simd_min(top == most ? place : 0xFFFFFFFFu);
sq = simd_sum(sq);
if (lane == 0) {
  tops[sg] = most;
  places[sg] = first;
  squares[sg] = sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
top = tops[lane];
place = places[lane];
sq = simd_sum(squares[lane]);
const float high = simd_max(top);
const uint leader = simd_min(top == high ? place : 0xFFFFFFFFu);
HEAD4_SCORE(leader, y)
if (lane == 0) {
  // Two BF16 numbers lie at most a 128th apart: what rounds to y or higher lies above y less that.
  bar[0] = y - metal::abs(y) * 0.0078126f;
  bar[1] = high > -INFINITY && sq > 1e-20f && sq < 1e30f ? metal::sqrt(sq) * 1.00001f : -1.0f;
}
