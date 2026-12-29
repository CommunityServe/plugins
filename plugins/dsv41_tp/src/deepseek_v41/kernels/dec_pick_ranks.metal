  // route.metal's scores, sums and weights from here, thread e expert e. The TOPK highest keys (score and bias), the lowest expert first among
  // equals, by two rankings: of the best keys of the groups of eight experts, then of the keys of the TOPK best groups. A group left out has TOPK
  // groups in front of it, each with a key that is higher, or equal with a lower expert. A key that is no number counts as the lowest: every rank is
  // still given once, so each place of pk is written, by one thread.
  const int e = int(tid);
  if (e < E) {
    const float zl = metal::atomic_load_explicit((device metal::atomic_float*)logits + e, metal::memory_order_relaxed);
    const float ey = metal::exp(-metal::abs(zl));
    const float lp = ey < 1e-4f ? ey * (1.0f - ey * (0.5f - ey / 3.0f)) : metal::log(1.0f + ey);
    const float s = metal::sqrt(metal::max(zl, 0.0f) + lp);
    const float k = s + bias[e];
    t_s[e] = s;
    ((threadgroup float*)keys)[e] = k > -INFINITY ? k : -INFINITY;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  #pragma clang loop unroll(disable)
  for (int pass = 0; pass < 2; ++pass) {
    // Places past the last group or key rank behind every other.
    float own = -INFINITY, me = INFINITY;
    if (pass == 0 && e < NGT) {
      const float4 a = keys[2 * e], b = keys[2 * e + 1];
      own = metal::max(metal::max(metal::max(a.x, a.y), metal::max(a.z, a.w)), metal::max(metal::max(b.x, b.y), metal::max(b.z, b.w)));
      me = float(e);
    }
    if (pass != 0 && e < 8 * KEPT) {
      const uint mine = metal::min(uint(pk[e / 8]), uint(NGT - 1)) * 8u + uint(e % 8);
      own = ((threadgroup float*)keys)[mine];
      me = float(mine);
    }
    if (e < RANKED) {
      ((threadgroup float*)cand)[e] = own;
      ((threadgroup float*)who)[e] = me;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (e < RANKED) {
      float n[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      #pragma clang loop unroll(disable)
      for (int q = 0; q < RANKED / 4; q += 2) {
        #pragma clang loop unroll(full)
        for (int p = 0; p < 2; ++p) {
          const float4 f = cand[q + p], w = who[q + p];
          #pragma clang loop unroll(full)
          for (int i = 0; i < 4; ++i) n[4 * p + i] += (f[i] > own || (f[i] == own && w[i] < me)) ? 1.0f : 0.0f;
        }
      }
      const int rank = int(((n[0] + n[1]) + (n[2] + n[3])) + ((n[4] + n[5]) + (n[6] + n[7])));
      if (rank < (pass == 0 ? KEPT : TOPK)) pk[rank] = int(me);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
  if (e < TOPK) {
    float sum = 0.0f;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < TOPK; ++r) sum += t_s[metal::min(uint(pk[r]), uint(E - 1))];
    const float div = NORM ? sum + 1e-20f : 1.0f;
    const uint pick = metal::min(uint(pk[e]), uint(E - 1));
    idx[e] = pick;
    wts[e] = t_s[pick] / div * scal[0];
  }
