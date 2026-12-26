// The parts of idx_top.metal: order keys, the radix select over keys held in registers, and the places of what it selects.
// copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_topk_header.metal at 60ae12c3; edits: without its candidate blocks.

// Bigger float, bigger key (-0 below +0). 0 pads: no float maps to it.
inline uint idx_key(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The `krem`-th largest key of the threadgroup's registers: `thr`, and in `rem` how many of the keys equal to it the
// selection takes. Four 8-bit passes over two 256-bin histograms; `hist` is followed by two words through which one
// simdgroup hands each pass's digit to the rest.
template <int TG, int N>
inline void idx_radix(const thread uint (&kk)[N], uint krem, threadgroup atomic_uint* hist, uint tid, uint lane, thread uint& thr, thread uint& rem) {
  threadgroup atomic_uint* sel = hist + 512;
  for (uint b = tid; b < 256; b += TG) metal::atomic_store_explicit(hist + b, 0u, metal::memory_order_relaxed);
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  uint prefix = 0;
  for (uint pass = 0; pass < 4; ++pass) {
    const uint shift = 24 - 8 * pass;
    const uint hmask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8));
    threadgroup atomic_uint* h = hist + (pass & 1) * 256;
    threadgroup atomic_uint* next = hist + ((pass + 1) & 1) * 256;
    for (uint b = tid; b < 256; b += TG) metal::atomic_store_explicit(next + b, 0u, metal::memory_order_relaxed);
    #pragma clang loop unroll(full)
    for (int e = 0; e < N; ++e)
      if ((kk[e] & hmask) == prefix) metal::atomic_fetch_add_explicit(h + ((kk[e] >> shift) & 255u), 1u, metal::memory_order_relaxed);
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid < 32) {
      // Bins from 255 down, 8 a lane: the digit where the count from the top reaches krem.
      uint c[8], tot = 0;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) { c[j] = metal::atomic_load_explicit(h + (255u - (lane * 8 + j)), metal::memory_order_relaxed); tot += c[j]; }
      const uint before = metal::simd_prefix_exclusive_sum(tot);
      uint pk = 0;
      if (before < krem && krem <= before + tot) {
        uint acc = before, j = 0;
        for (; j < 7; ++j) { if (acc + c[j] >= krem) break; acc += c[j]; }
        pk = (acc << 8) | (255u - (lane * 8 + j));
      }
      pk = metal::simd_max(pk);
      if (lane == 0) metal::atomic_store_explicit(sel + (pass & 1), pk, metal::memory_order_relaxed);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const uint pk = metal::atomic_load_explicit(sel + (pass & 1), metal::memory_order_relaxed);
    prefix |= (pk & 255u) << shift;
    krem -= pk >> 8;
  }
  thr = prefix;
  rem = krem;
}

// Element e of a thread is number (simdgroup * N + e) * 32 + lane of the threadgroup's. `at[e]` is where the keys above `thr` and the first
// `rem` equal to it put element e, in that order: elements above before it << 16, equal ones before it.
template <int TG, int N>
inline void idx_places(const thread uint (&kk)[N], uint thr, threadgroup uint* part, uint sg, uint lane, thread uint (&at)[N]) {
  uint run = 0;
  #pragma clang loop unroll(full)
  for (int e = 0; e < N; ++e) {
    const uint v = (uint(kk[e] > thr) << 16) | uint(kk[e] == thr);
    at[e] = run + metal::simd_prefix_exclusive_sum(v);
    run += metal::simd_sum(v);
  }
  if (lane == 0) part[sg] = run;
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint pv = lane < TG / 32 ? part[lane] : 0u;
  const uint off = metal::simd_shuffle(metal::simd_prefix_exclusive_sum(pv), ushort(sg));
  #pragma clang loop unroll(full)
  for (int e = 0; e < N; ++e) at[e] += off;
}
