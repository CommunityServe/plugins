// dec_head4_last: the best of the simdgroups' bests, the first of equal ones: out = [score, column] as dec_best's, full = how many were scored in full.
const int tid = int(thread_index_in_threadgroup), lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
float top = -INFINITY, sum = 0.0f;
uint place = 0u;
for (int i = tid; i < N / 32; i += 1024) {
  sum += best[i * 3 + 2];
  if (best[i * 3] > top) {
    top = best[i * 3];
    place = uint(best[i * 3 + 1]);
  }
}
threadgroup float tops[32];
threadgroup uint places[32];
threadgroup float sums[32];
const float most = simd_max(top);
const uint first = simd_min(top == most ? place : 0xFFFFFFFFu);
sum = simd_sum(sum);
if (lane == 0) {
  tops[sg] = most;
  places[sg] = first;
  sums[sg] = sum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
top = tops[lane];
place = places[lane];
sum = simd_sum(sums[lane]);
const float high = simd_max(top);
const uint winner = simd_min(top == high ? place : 0xFFFFFFFFu);
if (lane == 0) {
  out[0] = high;
  out[1] = float(winner);
  full[0] = sum;
}
