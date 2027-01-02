//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_moe_fp4_twin_header.metal at 60ae12c3 (trimmed).
// dec_moe_fp4_twin: the decode MoE's two launches traversed expert-major, so a call of up to 64 rows reads each routed
// expert of its union once. A pass decodes an expert's codes once for up to RG of its rows and runs, for each row, the
// statements `dec_moe_fp4_up` / `dec_moe_fp4_down` run for it: the same products, summed in the same order.
// The helpers take only the banks, x and the outputs as device pointers; a pass's slots and weights come in thread
// arrays, since MLX binds an input of fewer than 8 elements (one row's routes) in `constant`.

// The eight e2m1 codes of word `a` (code i in bits 4i..4i+3) as `dec_fp4_pair` decodes them, codes i and i + 4 a shift.
inline void dec_fp4_word(uint a, thread float (&v)[8]) {
  const float2 p0 = float2(as_type<half2>(((a << 9) & 0x0E000E00u) | ((a << 12) & 0x80008000u)));
  const float2 p1 = float2(as_type<half2>(((a << 5) & 0x0E000E00u) | ((a << 8) & 0x80008000u)));
  const float2 p2 = float2(as_type<half2>(((a << 1) & 0x0E000E00u) | ((a << 4) & 0x80008000u)));
  const float2 p3 = float2(as_type<half2>(((a >> 3) & 0x0E000E00u) | (a & 0x80008000u)));
  v[0] = p0.x;
  v[1] = p1.x;
  v[2] = p2.x;
  v[3] = p3.x;
  v[4] = p0.y;
  v[5] = p1.y;
  v[6] = p2.y;
  v[7] = p3.y;
}

// `dec_fp4_up_routed` for the M rows `xr` of x and the CS output columns from `row` (bank row row + j gate,
// acc[m][2j]; row + j + N up, acc[m][2j + 1]): a row's x is read once for every column, each word decoded once.
// From 3 slots a pass decodes a column's gate and up words before either row's products: the same statements in the order
// the GPU runs faster.
template <int M, int CS, int K, int N, typename T, typename X>
inline void dec_twin_up_routed(const device uint32_t* w, const device uint8_t* sc, size_t row, const device X* x, thread const uint* xr, uint lane, thread float (*acc)[2 * CS]) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const device uint4* wq = (const device uint4*)(w + row * KW) + lane;
  const device uint8_t* sq = sc + row * KG + lane;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = 0.0f;
#pragma unroll
  for (uint k = 0; k < UPL; ++k) {
    // Bank row of accumulator r: column r / 2, gate (r even) or up.
    uint4 q[2 * CS];
    float f[2 * CS];
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) {
      const uint at = uint(r / 2) + uint(r % 2) * uint(N);
      q[r] = wq[at * (KW / 4) + 32 * k];
      f[r] = dec_fp4_scale(uint(sq[at * KG + 32 * k]));
    }
    float d[M][2 * CS];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) d[m][r] = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float xf[M][8];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if constexpr (sizeof(X) == sizeof(float)) {
          // Four consecutive channels per lane. Two contiguous SIMD reads
          // feed exactly the eight products of the original packed word.
          const device float4* rowx = (const device float4*)(x + size_t(xr[m]) * K);
          const uint t = k * 256 + c * 64 + lane;
          const float4 lo = rowx[t], hi = rowx[t + 32];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            xf[m][i] = lo[i];
            xf[m][4 + i] = hi[i];
          }
        } else {
          const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[(32 * k + lane) * 4 + c];
          xf[m][0] = dec_up_bf(xq.x, 0);
          xf[m][1] = dec_up_bf(xq.x, 1);
          xf[m][2] = dec_up_bf(xq.y, 0);
          xf[m][3] = dec_up_bf(xq.y, 1);
          xf[m][4] = dec_up_bf(xq.z, 0);
          xf[m][5] = dec_up_bf(xq.z, 1);
          xf[m][6] = dec_up_bf(xq.w, 0);
          xf[m][7] = dec_up_bf(xq.w, 1);
        }
      }
      if constexpr (M >= 3) {
#pragma unroll
        for (int j = 0; j < CS; ++j) {
          float wg[8], wu[8];
          dec_fp4_word(q[2 * j][c], wg);
          dec_fp4_word(q[2 * j + 1][c], wu);
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) d[m][2 * j] = fma(xf[m][i], wg[i], d[m][2 * j]);
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) d[m][2 * j + 1] = fma(xf[m][i], wu[i], d[m][2 * j + 1]);
        }
      } else {
#pragma unroll
        for (int r = 0; r < 2 * CS; ++r) {
          float wv[8];
          dec_fp4_word(q[r][c], wv);
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) d[m][r] = fma(xf[m][i], wv[i], d[m][r]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < 2 * CS; ++r) acc[m][r] = fma(f[r], d[m][r], acc[m][r]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < 2 * CS; ++r) acc[m][r] = simd_sum(acc[m][r]);
}

// Output columns n0 .. n0 + CS - 1 of the M routed slots `slots` (slot s = row s / TOPK, pick s % TOPK, weight `wt`)
// through the expert whose gate row for column n0 is `row`.
template <int M, int CS, int K, int N, int TOPK, typename T, typename X>
inline void dec_twin_up_slots(const device uint32_t* w, const device uint8_t* sc, size_t row, const device X* x, thread const uint* slots, thread const float* wt, float lim, uint n0, device T* out, uint lane) {
  uint xr[M];
#pragma unroll
  for (int m = 0; m < M; ++m) xr[m] = slots[m] / TOPK;
  float acc[M][2 * CS];
  dec_twin_up_routed<M, CS, K, N, T>(w, sc, row, x, xr, lane, acc);
  // Lane m CS + j closes output (m, j): simd_sum leaves every lane the same sums, so any lane gives the same words, and
  // the closes run side by side.
  float g = 0.0f, u = 0.0f, ww = 0.0f;
  uint at = 0;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int j = 0; j < CS; ++j)
      if (lane == uint(m * CS + j)) {
        g = acc[m][2 * j];
        u = acc[m][2 * j + 1];
        ww = wt[m];
        at = (xr[m] * (TOPK + 1) + slots[m] % TOPK) * N + n0 + j;
      }
  if (lane < uint(M * CS)) out[at] = dec_up_act<T>(g, u, lim, ww);
}

// Output columns n0 .. n0 + CS - 1 of the shared expert's slot of rows r0 .. r0 + M - 1, a column at a time.
template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane) {
#pragma unroll
  for (int j = 0; j < CS; ++j) {
    float acc[M][2];
    dec_up_shared<M, K, N, T>(sw, ss, n0 + j, x + size_t(r0) * K, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int m = 0; m < M; ++m) out[((r0 + m) * (TOPK + 1) + TOPK) * N + n0 + j] = dec_up_act<T>(acc[m][0], acc[m][1], lim, 1.0f);
    }
  }
}

// The two up passes for a runtime count m (1..M): one instantiation a count, so a pass computes no row it drops.
template <int M, int CS, int K, int N, int TOPK, typename T, typename X>
inline void dec_twin_up_slots_m(const device uint32_t* w, const device uint8_t* sc, size_t row, const device X* x, thread const uint* slots, thread const float* wt, float lim, uint n0, device T* out, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_up_slots<M, CS, K, N, TOPK, T>(w, sc, row, x, slots, wt, lim, n0, out, lane);
  } else if constexpr (M > 1) {
    dec_twin_up_slots_m<M - 1, CS, K, N, TOPK, T>(w, sc, row, x, slots, wt, lim, n0, out, lane, m);
  }
}

template <int M, int CS, int K, int N, int TOPK, typename T>
inline void dec_twin_up_shared_m(const device uint32_t* sw, const device uint8_t* ss, uint n0, const device T* x, uint r0, float lim, device T* out, uint lane, uint m) {
  if (m == uint(M)) {
    dec_twin_up_shared<M, CS, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane);
  } else if constexpr (M > 1) {
    dec_twin_up_shared_m<M - 1, CS, K, N, TOPK, T>(sw, ss, n0, x, r0, lim, out, lane, m);
  }
}

// One unit of `dec_twin_down_routed`: the codes `qv` and scales `f` of unit u of a lane's DC rows against the M slots
// `xr`, added to `acc`.
template <int M, int DC, int K, typename T>
inline void dec_twin_down_unit(thread const uint4* qv, thread const float* f, const device T* x, thread const uint* xr, uint u, thread float (*acc)[DC]) {
  float d[M][DC];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) d[m][q] = 0.0f;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    float wv[DC][8];
#pragma unroll
    for (int q = 0; q < DC; ++q) dec_fp4_word(qv[q][cc], wv[q]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[u * 4 + cc];
      const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
      for (int q = 0; q < DC; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) d[m][q] = fma(xf[i], wv[q][i], d[m][q]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) acc[m][q] = fma(f[q], d[m][q], acc[m][q]);
}

// `dec_fp4_down_routed` for the M slots `xr` of x and the DC bank rows row0 + c + NC q (q < DC) a lane sums, then the
// launch's lane sums (`dec_moe_fp4_down`): lanes below NC hold column c + NC q of each slot.
template <int M, int DC, int K, int NC, typename T>
inline void dec_twin_down_routed(const device uint32_t* w, const device uint8_t* sc, size_t row0, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[DC]) {
  constexpr uint NU = K / 32, STEP = 32 / NC;
  const uint c = lane % NC;
  const device uint4* wp[DC];
  const device uint8_t* sp[DC];
#pragma unroll
  for (int q = 0; q < DC; ++q) {
    const size_t row = row0 + c + NC * q;
    wp[q] = (const device uint4*)(w + row * (K / 8));
    sp[q] = sc + row * (K / 32);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) acc[m][q] = 0.0f;
  for (uint u = lane / NC; u < NU; u += STEP) {
    uint4 qv[DC];
    float f[DC];
#pragma unroll
    for (int q = 0; q < DC; ++q) {
      qv[q] = wp[q][u];
      f[q] = dec_fp4_scale(uint(sp[q][u]));
    }
    dec_twin_down_unit<M, DC, K, T>(qv, f, x, xr, u, acc);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q)
#pragma unroll
      for (uint o = 16; o >= uint(NC); o >>= 1) acc[m][q] += simd_shuffle_xor(acc[m][q], o);
}

// A unit of a lane's two rows from their codes and scale bytes (`dec_twin_down_routed_l`).
template <int M, int K, typename T>
inline void dec_twin_down_step2(uint4 qa, uint4 qb, uint ea, uint eb, const device T* x, thread const uint* xr, uint u, thread float (*acc)[2]) {
  const float f[2] = {dec_fp4_scale(ea), dec_fp4_scale(eb)};
  const uint4 qv[2] = {qa, qb};
  dec_twin_down_unit<M, 2, K, T>(qv, f, x, xr, u, acc);
}

// `dec_twin_down_routed` for DC 2 and NC 8 with the codes loaded 4 bank rows x 128 B at a time: over a pair of steps
// (units 4 i .. 4 i + 7) load j takes rows 4 j .. 4 j + 3, lane L row 4 j + L / 8 and unit 4 i + L % 8 (rows 8-15:
// unit 4 i + (L % 8 ^ 4)), so a load reads whole 128-byte runs. Lane L sums the two chains of unit class g = L % 4 of
// rows ra = L / 8 (+ 8 where lane bit 2 is set) and ra + 4, each over `dec_twin_down_routed`'s units in its order: its own load
// holds a chain's step i, lane L ^ 4's its step i + 1. A row's four chains end in lanes 4 h .. 4 h + 3, so xor 2 then
// xor 1 adds them as its xor 16 then xor 8 do.
template <int M, int K, typename T>
inline void dec_twin_down_routed_l(const device uint32_t* w, const device uint8_t* sc, size_t row0, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[2]) {
  constexpr uint NU = K / 32, NS = NU / 4;
  const uint o = lane % 8, rr = lane / 8, g = lane % 4;
  const bool lo = o < 4;
  const uint ra = lo ? rr : 8 + rr, rb = ra + 4;
  const device uint4* wq = (const device uint4*)(w + row0 * (K / 8));
  const device uint8_t* sq = sc + row0 * (K / 32);
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.0f;
  for (uint i = 0; i + 1 < NS; i += 2) {
    const uint ul = 4 * i + o, uh = 4 * i + (o ^ 4u);
    const uint4 a0 = wq[rr * NU + ul], a1 = wq[(4 + rr) * NU + ul], a2 = wq[(8 + rr) * NU + uh], a3 = wq[(12 + rr) * NU + uh];
    const uint4 n1 = simd_shuffle_xor(lo ? a2 : a0, ushort(4)), n2 = simd_shuffle_xor(lo ? a3 : a1, ushort(4));
    const uint u0 = 4 * i + g;
    dec_twin_down_step2<M, K, T>(lo ? a0 : a2, lo ? a1 : a3, uint(sq[ra * NU + u0]), uint(sq[rb * NU + u0]), x, xr, u0, acc);
    dec_twin_down_step2<M, K, T>(n1, n2, uint(sq[ra * NU + u0 + 4]), uint(sq[rb * NU + u0 + 4]), x, xr, u0 + 4, acc);
  }
  if (NS % 2 == 1) {
    const uint u = 4 * (NS - 1) + g;
    dec_twin_down_step2<M, K, T>(wq[ra * NU + u], wq[rb * NU + u], uint(sq[ra * NU + u]), uint(sq[rb * NU + u]), x, xr, u, acc);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      acc[m][q] += simd_shuffle_xor(acc[m][q], ushort(2));
      acc[m][q] += simd_shuffle_xor(acc[m][q], ushort(1));
    }
}

// `dec_fp4_down_shared` likewise: the shared expert's down rows d0 + c + NC q (mxfp8) against the M slots `xr`.
template <int M, int DC, int K, int NC, typename T>
inline void dec_twin_down_shared(const device uint32_t* sw, const device uint8_t* ss, uint d0, const device T* x, thread const uint* xr, uint lane, thread float (*acc)[DC]) {
  constexpr uint NU = K / 32, STEP = 32 / NC;
  const uint c = lane % NC;
  const device uint4* wp[DC];
  const device uint8_t* sp[DC];
#pragma unroll
  for (int q = 0; q < DC; ++q) {
    const size_t row = d0 + c + NC * q;
    wp[q] = (const device uint4*)(sw + row * (K / 4));
    sp[q] = ss + row * (K / 32);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q) acc[m][q] = 0.0f;
  for (uint u = lane / NC; u < NU; u += STEP) {
    uint qs[DC][8];
    float f[DC];
#pragma unroll
    for (int q = 0; q < DC; ++q) {
      const uint4 q0 = wp[q][2 * u], q1 = wp[q][2 * u + 1];
      qs[q][0] = q0.x;
      qs[q][1] = q0.y;
      qs[q][2] = q0.z;
      qs[q][3] = q0.w;
      qs[q][4] = q1.x;
      qs[q][5] = q1.y;
      qs[q][6] = q1.z;
      qs[q][7] = q1.w;
      const uint e = uint(sp[q][u]);
      f[q] = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
    }
    float d[M][DC];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) d[m][q] = 0.0f;
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      float4 a[DC], b[DC];
#pragma unroll
      for (int q = 0; q < DC; ++q) {
        a[q] = dec_up_e4m3x4(qs[q][2 * cc]);
        b[q] = dec_up_e4m3x4(qs[q][2 * cc + 1]);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xq = ((const device uint4*)(x + size_t(xr[m]) * K))[u * 4 + cc];
        const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
#pragma unroll
        for (int q = 0; q < DC; ++q) {
          float dd = d[m][q];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dd = fma(xf[i], a[q][i], dd);
            dd = fma(xf[4 + i], b[q][i], dd);
          }
          d[m][q] = dd;
        }
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) acc[m][q] = fma(f[q], d[m][q], acc[m][q]);
  }
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int q = 0; q < DC; ++q)
#pragma unroll
      for (uint o = 16; o >= uint(NC); o >>= 1) acc[m][q] += simd_shuffle_xor(acc[m][q], o);
}

// The down passes over M part rows `xr` (each an x row: slot r (TOPK + 1) + j), shared or through the expert at row0,
// each slot's DC x NC columns from d0 written by the lanes below NC.
template <int M, int DC, int K, int N, int NC, typename T>
inline void dec_twin_down_pass(bool shared, const device uint32_t* w, const device uint8_t* sc, size_t row0, uint d0, const device T* x, thread const uint* xr, device float* parts, uint lane, bool ld) {
  if constexpr (DC == 2 && NC == 8 && (K / 32) % 4 == 0) {
    if (ld && !shared) {
      // The routed pass with whole-line loads (`dec_twin_down_routed_l`): lanes 4 h write their rows ra and ra + 4.
      float al[M][2];
      dec_twin_down_routed_l<M, K, T>(w, sc, row0, x, xr, lane, al);
      if (lane % 4 == 0) {
        const uint ra = (lane % 8 < 4 ? 0u : 8u) + lane / 8;
#pragma unroll
        for (int m = 0; m < M; ++m) {
          parts[size_t(xr[m]) * N + d0 + ra] = al[m][0];
          parts[size_t(xr[m]) * N + d0 + ra + 4] = al[m][1];
        }
      }
      return;
    }
  }
  float acc[M][DC];
  if (shared) {
    dec_twin_down_shared<M, DC, K, NC, T>(w, sc, d0, x, xr, lane, acc);
  } else {
    dec_twin_down_routed<M, DC, K, NC, T>(w, sc, row0, x, xr, lane, acc);
  }
  if (lane < uint(NC)) {
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int q = 0; q < DC; ++q) parts[size_t(xr[m]) * N + d0 + lane + NC * q] = acc[m][q];
  }
}

// The down pass for a runtime count m (1..M) of the part rows `xr`: the shared expert's, or the routed one's at row0.
template <int M, int DC, int K, int N, int NC, typename T>
inline void dec_twin_down_m(bool shared, const device uint32_t* w, const device uint8_t* sc, size_t row0, uint d0, const device T* x, thread const uint* xr, device float* parts, uint lane, uint m, bool ld = false) {
  if (m == uint(M)) {
    dec_twin_down_pass<M, DC, K, N, NC, T>(shared, w, sc, row0, d0, x, xr, parts, lane, ld);
  } else if constexpr (M > 1) {
    dec_twin_down_m<M - 1, DC, K, N, NC, T>(shared, w, sc, row0, d0, x, xr, parts, lane, m, ld);
  }
}
