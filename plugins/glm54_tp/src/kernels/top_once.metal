// Goes before `top.metal`, in the same function. A sample of a row's scores gives a bound that about twice K of them
// reach. One reading of the row then writes those down in order, and the best K are found among them. Where fewer than
// K or more than CAP reach the bound, `top.metal` reads the whole row again and finds the same tokens.
threadgroup metal::atomic_uint bins[256];
threadgroup uint sums[TGS / 32];
threadgroup uint found[3];
{
  constexpr uint CAP = 8192u, SAMPLE = 4096u;
  const uint row = threadgroup_position_in_grid.y;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint held = (uint)scores_shape[2];
  const uint vb = bounds[row] > 0 ? (uint)bounds[row] : 0u;
  const auto sc = scores + (ulong)row * held; // `constant` under 8 elements
  device uint* ord = spare + (ulong)row * (2u * CAP);
  device uint* at = ord + CAP;
  if (vb > (uint)K) {
    uint bound = 0u;
    uint T = 0u, need_eq = 0u;
    uint n = 0u;
    // Once for the sample's bound, once for the row's own.
    for (uint turn = vb > CAP ? 0u : 1u; turn < 2u; ++turn) {
      uint need = (uint)K;
      if (turn == 0u) {
        const uint stride = vb / SAMPLE * 4u;
        for (uint i = tid; i < SAMPLE / 4u; i += TGS) {
          for (uint e = 0u; e < 4u; ++e) ord[i * 4u + e] = msv_qsa_ord(sc[i * stride + e]);
        }
        n = SAMPLE;
        need = metal::clamp((uint)(2ul * (ulong)K * SAMPLE / vb), 1u, SAMPLE);
      } else {
        n = 0u;
        for (uint base = 0u; base < vb && n <= CAP; base += TGS * 4u) {
          const uint i = base + tid * 4u;
          uint u[4];
          uint hit = 0u;
          for (uint e = 0u; e < 4u; ++e) {
            u[e] = i + e < vb ? msv_qsa_ord(sc[i + e]) : 0u;
            if (i + e < vb && u[e] >= bound) hit |= 1u << e;
          }
          const uint2 scan = msv_qsa_scan(metal::popcount(hit), 0u, lane, sg, (uint)TGS / 32u, sums);
          uint pos = n + scan.x;
          for (uint e = 0u; e < 4u; ++e) {
            if ((hit >> e & 1u) == 0u) continue;
            if (pos < CAP) {
              ord[pos] = u[e];
              at[pos] = i + e;
            }
            ++pos;
          }
          n += scan.y;
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (n < (uint)K || n > CAP) break;
      }
      threadgroup_barrier(metal::mem_flags::mem_device);

      // The `need`-th largest of `ord[0..n]`, 8 bits at a time.
      uint pref = 0u;
      for (uint fixed = 0u; fixed < 32u;) {
        for (uint b = tid; b < 256u; b += TGS) metal::atomic_store_explicit(&bins[b], 0u, metal::memory_order_relaxed);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += TGS) {
          const uint u = ord[i];
          if (fixed == 0u || u >> (32u - fixed) == pref) metal::atomic_fetch_add_explicit(&bins[u >> (24u - fixed) & 255u], 1u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint low = 256u - (lane + 1u) * 8u;
          uint c[8];
          uint all = 0u;
          for (uint j = 0u; j < 8u; ++j) all += c[j] = metal::atomic_load_explicit(&bins[low + j], metal::memory_order_relaxed);
          uint over = metal::simd_prefix_exclusive_sum(all);
          if (over < need && need <= over + all) {
            uint j = 7u;
            for (; over + c[j] < need; --j) over += c[j];
            found[0] = low + j;
            found[1] = over;
            found[2] = c[j];
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        pref = pref << 8u | found[0];
        need -= found[1];
        const bool whole = found[2] == need;
        fixed += 8u;
        T = fixed == 32u ? pref : pref << (32u - fixed);
        need_eq = need;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (whole) break;
      }
      bound = T;
      // The row's candidates go where the sample was read.
      threadgroup_barrier(metal::mem_flags::mem_device);
    }

    if (n >= (uint)K && n <= CAP) {
      device int* out = ids + (ulong)row * (uint)K;
      uint over = 0u, same = 0u;
      for (uint base = 0u; base < n; base += TGS) {
        const uint i = base + tid;
        const uint u = i < n ? ord[i] : 0u;
        const uint gt = i < n && u > T ? 1u : 0u;
        const uint eq = i < n && u == T ? 1u : 0u;
        const uint2 scan = msv_qsa_scan(gt, eq, lane, sg, (uint)TGS / 32u, sums);
        const uint before = same + (scan.x >> 16);
        const uint pos = over + (scan.x & 0xffffu) + metal::min(before, need_eq);
        if (gt != 0u || (eq != 0u && before < need_eq)) out[pos] = (int)at[i];
        over += scan.y & 0xffffu;
        same += scan.y >> 16;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      return;
    }
  }
}
