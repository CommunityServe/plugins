// A narrow step's picks sorted by expert, and the runs of up to BM rows the expert kernels read, in one launch.
// A thread owns an expert; a bit a pick keeps the picks of one expert in input order.
constexpr uint E = 512;
threadgroup atomic_uint picked[GROUPS][E];
threadgroup uint first[E], sums[E / 32];
const uint t = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint n = uint(ids_shape[0]);
for (uint g = 0; g < GROUPS; ++g) atomic_store_explicit(&picked[g][t], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = t; i < n; i += E) atomic_fetch_or_explicit(&picked[i / 32][ids[i]], 1u << (i % 32), memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);

// Rows and runs share one scan: neither count can reach 65536.
uint rows = 0;
for (uint g = 0; g < GROUPS; ++g) rows += popcount(atomic_load_explicit(&picked[g][t], memory_order_relaxed));
const uint runs = (rows + BM - 1) / BM;
const uint both = rows | (runs << 16);
uint at = simd_prefix_exclusive_sum(both);
const uint all = simd_sum(both);
if (simd_is_first()) sums[sg] = all;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint g = 0; g < sg; ++g) at += sums[g];
const uint row = at & 65535u, run = at >> 16;
first[t] = row;
for (uint r = 0; r < runs; ++r) {
  device uint* tile = tiles + 4 * (run + r);
  tile[0] = row + BM * r;
  tile[1] = t;
  tile[2] = min(uint(BM), rows - BM * r);
  tile[3] = 0;
}
if (t == E - 1) tile_count[0] = run + runs;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint i = t; i < n; i += E) {
  const uint id = ids[i], g = i / 32;
  uint to = first[id] + popcount(atomic_load_explicit(&picked[g][id], memory_order_relaxed) & ((1u << (i % 32)) - 1u));
  for (uint j = 0; j < g; ++j) to += popcount(atomic_load_explicit(&picked[j][id], memory_order_relaxed));
  inverse[i] = to;
  sorted[to] = id;
  lhs[to] = i / TOPK;
}
