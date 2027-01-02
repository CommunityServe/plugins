// dec_int8_pick: each row's winner of the head as the BF16 weights score it, [R, 3] of score, column and how many columns were near. The int8 scores y only
// choose who is scored again: every column within `room` of their best. Rounding x and w to int8 moves a score by
// sqrt((sx^2 |w|^2 + sw^2 |x|^2) / 12), one standard deviation for errors spread evenly over a step. `room` gives the int8 leader
// and the true winner six each. A group is a row, a simdgroup scores one column at a time.
const uint r = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x, threads = threads_per_threadgroup.x;
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, sgs = simdgroups_per_threadgroup;
constexpr uint MOST = 64;
constexpr float LOW = -1e30f;
threadgroup float tops[32];
threadgroup uint ids[32];
threadgroup uint picks[MOST];
threadgroup atomic_uint found;
const device half* yp = y + size_t(r) * N;
float top = LOW;
for (uint c = t; c < uint(N); c += threads)
  if (!MASKED || !mask[LO + c]) top = max(top, float(yp[c]));
tops[sg] = simd_max(top);
threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
for (uint i = 0; i < 32; ++i)
  if (i < sgs) top = max(top, tops[i]);
float room = 12 * sqrt((sx[r] * sx[r] * limit[0] + limit[1] * sq[r]) / 12) + 0.002f * fabs(top);
uint count = 0, near = 0;
// More columns than fit: a narrower room, down to the leaders alone.
for (uint turn = 0; turn < 12; ++turn) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) atomic_store_explicit(&found, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < uint(N); c += threads)
    if (float(yp[c]) >= top - room && (!MASKED || !mask[LO + c])) {
      const uint i = atomic_fetch_add_explicit(&found, 1, memory_order_relaxed);
      if (i < MOST) picks[i] = c;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  count = atomic_load_explicit(&found, memory_order_relaxed);
  if (turn == 0) near = count;
  if (count <= MOST) break;
  room = turn == 10 ? 0 : room / 2;
}
const device vec<T, 4>* xr = (const device vec<T, 4>*)(x + size_t(r) * K);
float best = LOW;
uint id = 0;
for (uint i = sg; i < min(count, MOST); i += sgs) {
  const uint c = picks[i];
  const device vec<T, 4>* wr = (const device vec<T, 4>*)(w + size_t(c) * K);
  float sum = 0;
  for (uint k = lane; k < uint(K) / 4; k += threads_per_simdgroup) sum += dot(float4(xr[k]), float4(wr[k]));
  sum = simd_sum(sum);
  // The first column wins a tie, as in argmax.
  if (sum > best || (sum == best && c < id)) {
    best = sum;
    id = c;
  }
}
tops[sg] = best;
ids[sg] = id;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t == 0) {
  for (uint i = 0; i < sgs; ++i)
    if (tops[i] > best || (tops[i] == best && ids[i] < id)) {
      best = tops[i];
      id = ids[i];
    }
  out[size_t(r) * 3] = best;
  out[size_t(r) * 3 + 1] = float(id);
  out[size_t(r) * 3 + 2] = float(near);
}
