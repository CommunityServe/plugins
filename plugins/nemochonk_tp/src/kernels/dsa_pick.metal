// One row a threadgroup. Ranks compare as unsigned integers: signed zeros are equal and NaN sorts last, as in MLX's sort.
constexpr int NT = 256;
constexpr int BINS = 2048;
const int cols = scores_shape[1];
const int row = int(threadgroup_position_in_grid.y);
const device float* src = scores + long(row) * cols;
const int tid = int(thread_position_in_threadgroup.x);
const int warp = int(simdgroup_index_in_threadgroup);

threadgroup atomic_uint hist[BINS];
threadgroup uint found[2];
threadgroup uint2 sums[NT / 32];

// The Kth largest rank, eleven bits at a time: the bin it falls in, then the ranks inside that bin.
uint cut = 0, need = TOPK, mask = 0;
for (int pass = 0; pass < 3; ++pass) {
  const int shift = pass == 0 ? 21 : (pass == 1 ? 10 : 0);
  const uint low = pass == 2 ? 1023u : 2047u;
  for (int b = tid; b < BINS; b += NT) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = tid * 4; j < cols; j += NT * 4) {
    const uint4 r = nc_ranks(src, j, cols);
    for (int i = 0; i < 4; ++i)
      if (j + i < cols && (r[i] & mask) == cut)
        atomic_fetch_add_explicit(&hist[(r[i] >> shift) & low], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Thread 0 holds the highest bins.
  uint mine[BINS / NT], total = 0;
  for (int i = 0; i < BINS / NT; ++i) {
    mine[i] = atomic_load_explicit(&hist[BINS - 1 - (tid * (BINS / NT) + i)], memory_order_relaxed);
    total += mine[i];
  }
  uint before = simd_prefix_exclusive_sum(total);
  const uint all = simd_sum(total);
  if (simd_is_first()) sums[warp] = uint2(all, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int w = 0; w < warp; ++w) before += sums[w].x;
  for (int i = 0; i < BINS / NT; ++i) {
    if (before < need && need <= before + mine[i]) {
      found[0] = cut | (uint(BINS - 1 - (tid * (BINS / NT) + i)) << shift);
      found[1] = need - before;
    }
    before += mine[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  cut = found[0];
  need = found[1];
  mask |= low << shift;
}

// Every thread owns a run of positions, so one scan places its winners in position order. Of the ranks equal to the
// cut, the first `need` win.
const int run = ((cols + NT * 4 - 1) / (NT * 4)) * 4;
const int first = tid * run, last = metal::min(first + run, cols);
uint2 count = uint2(0);
for (int j = first; j < last; j += 4) {
  const uint4 r = nc_ranks(src, j, cols);
  for (int i = 0; i < 4; ++i) if (j + i < last) count += uint2(r[i] > cut, r[i] == cut);
}
uint2 at = simd_prefix_exclusive_sum(count);
const uint2 whole = simd_sum(count);
if (simd_is_first()) sums[warp] = whole;
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int w = 0; w < warp; ++w) at += sums[w];

threadgroup ulong ranks[TOPK];
if (count.x + count.y > 0) for (int j = first; j < last; j += 4) {
  const uint4 r = nc_ranks(src, j, cols);
  for (int i = 0; i < 4; ++i) if (j + i < last && r[i] >= cut) {
    if (r[i] > cut || at.y < need) {
      const uint slot = at.x + metal::min(at.y, need);
      ranks[slot] = (ulong(r[i]) << 32) | ulong(~uint(j + i));
    }
    at += r[i] > cut ? uint2(1, 0) : uint2(0, 1);
  }
}

// The order of a stable argsort: rank down, then position up.
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int width = 2; width <= TOPK; width *= 2) for (int step = width / 2; step > 0; step /= 2) {
  for (int j = tid; j < TOPK / 2; j += NT) {
    const int i = j + (j & -step);
    const ulong a = ranks[i], b = ranks[i + step];
    if ((a < b) != bool(i & width)) {
      ranks[i] = b;
      ranks[i + step] = a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (int i = tid; i < TOPK; i += NT) out[long(row) * TOPK + i] = ~uint(ranks[i]);
