// head4_last: the best of the simdgroups' bests, the first of equal ones: out = [score, column + from, 0, 0], as pick_row's.
const int tid = int(thread_index_in_threadgroup), lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
float top = -INFINITY;
uint place = 0u;
for (int i = tid; i < N / 32; i += 1024) {
  if (best[i * 2] > top) {
    top = best[i * 2];
    place = uint(best[i * 2 + 1]);
  }
}
threadgroup float tops[32];
threadgroup uint places[32];
const float most = simd_max(top);
const uint first = simd_min(top == most ? place : 0xFFFFFFFFu);
if (lane == 0) {
  tops[sg] = most;
  places[sg] = first;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
top = tops[lane];
place = places[lane];
const float high = simd_max(top);
const uint winner = simd_min(top == high ? place : 0xFFFFFFFFu);
if (lane < 4) out[lane] = lane == 0 ? high : lane == 1 ? float(winner) + from[0] : 0.0f;
