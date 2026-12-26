// expert_plan: the picks `ids` [R, TOPK] of up to ROWS rows, expert by expert, for passes of up to SPAN slots of one expert.
// S = R * TOPK slots. plan[0] = V, the passes; plan[1 + v] (v = 0..V) the first slot of pass v, then S; plan[2 + S + i] the slots
// (r * TOPK + j) by expert, each expert's in slot order. A slot's place is a popcount over the rows of its expert, so no thread walks every slot.
// copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_moe_fp4_twin_plan.metal at 60ae12c3; edits: a router names an expert once a row and
// only experts that exist, so the walk over repeated ones is gone; no counter.
// Past 192 rows the threadgroup's memory has no room for the picks, which are read twice then.
constexpr bool KEPT = ROWS <= 192;
constexpr uint BW = ROWS / 32;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n = ids_shape[0] * TOPK;
threadgroup uint keys[KEPT ? ROWS * TOPK : 1];
threadgroup uint first[E];
threadgroup uint2 sums[TPG / 32];
threadgroup atomic_uint rows[E * BW];
for (uint e = tid; e < uint(E) * BW; e += TPG) atomic_store_explicit(&rows[e], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = tid; i < n; i += TPG) {
  const uint key = uint(ids[i]), r = i / TOPK;
  if (KEPT) keys[i] = key;
  atomic_fetch_or_explicit(&rows[key * BW + (r >> 5)], 1u << (r & 31u), memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint2 total = uint2(0);
for (uint base = 0; base < uint(E); base += TPG) {
  const uint e = base + tid;
  uint c = 0;
  if (e < uint(E)) for (uint b = 0; b < BW; ++b) c += popcount(atomic_load_explicit(&rows[e * BW + b], memory_order_relaxed));
  const uint passes = (c + SPAN - 1) / SPAN;
  const uint2 pre = uint2(simd_prefix_exclusive_sum(c), simd_prefix_exclusive_sum(passes));
  const uint2 tot = uint2(simd_sum(c), simd_sum(passes));
  if (lane == 0) sums[sg] = tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 at = total + pre;
  for (uint j = 0; j < TPG / 32; ++j) {
    if (j < sg) at += sums[j];
    total += sums[j];
  }
  if (e < uint(E)) {
    first[e] = at.x;
    for (uint j = 0; j < passes; ++j) plan[1 + at.y + j] = at.x + j * SPAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0) {
  plan[0] = total.y;
  plan[1 + total.y] = total.x;
}
for (uint i = tid; i < n; i += TPG) {
  const uint key = KEPT ? keys[i] : uint(ids[i]), r = i / TOPK;
  uint before = 0;
  for (uint b = 0; b <= (r >> 5); ++b) {
    const uint v = atomic_load_explicit(&rows[key * BW + b], memory_order_relaxed);
    before += popcount(b < (r >> 5) ? v : v & ((1u << (r & 31u)) - 1u));
  }
  plan[2 + n + first[key] + before] = i;
}
