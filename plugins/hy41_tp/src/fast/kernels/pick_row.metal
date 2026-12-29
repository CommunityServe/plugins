// pick_row: the largest of one row's N logits and its place, the first of equal ones, as F32: out = [logit, place + from, 0, 0].
// One threadgroup of 32 simdgroups. No logit is a NaN.
const int tid = int(thread_index_in_threadgroup), lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
float top = -INFINITY;
uint at = 0u;
for (int n = tid * 4; n < N; n += 4096) {
  for (int i = n; i < metal::min(n + 4, int(N)); ++i) {
    const float v = logits[i];
    if (v > top) {
      top = v;
      at = uint(i);
    }
  }
}
threadgroup float tops[32];
threadgroup uint places[32];
float most = simd_max(top);
uint place = simd_min(top == most ? at : 0xFFFFFFFFu);
if (lane == 0) {
  tops[sg] = most;
  places[sg] = place;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
top = tops[lane];
at = places[lane];
most = simd_max(top);
place = simd_min(top == most ? at : 0xFFFFFFFFu);
if (lane < 4) out[lane] = lane == 0 ? most : lane == 1 ? float(place) + from[0] : 0.0f;
