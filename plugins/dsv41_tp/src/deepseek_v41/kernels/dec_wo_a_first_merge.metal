  // The merge below, in its order: the largest score by one reduction, a lane an exponential.
  {
    const float mx = metal::max(sink[h], metal::simd_max(peak));
    const float e = mass > 0.0f ? metal::exp(peak - mx) : 0.0f;
    float total = metal::exp(sink[h] - mx);
    float2 o = float2(0.0f);
    #pragma clang loop unroll(full)
    for (int j = 0; j < S; ++j) {
      const float wj = metal::simd_shuffle(e, ushort(j));
      total += metal::simd_shuffle(mass, ushort(j)) * wj;
      o += ask[j] * wj;
    }
    o /= total;
    if (tid >= (D - RD) / 2) {
      const float pos = float(meta[0]);
      const float t0 = pos * (1.0f / periods[tid - (D - RD) / 2]);
      const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0);
      o = float2(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0);
    }
    const int q = tid >> 1;
    ((threadgroup float2*)&xs[(q & 3) * 32 + (q >> 2)])[tid & 1] = o;
  }
