//! copied_from: mlx-serve src/kernels/moe/gather_qmm_nax_mapped_header.metal at 60ae12c3 (trimmed).
// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
namespace omlx_gqmm {
template <typename T, short R>
METAL_FUNC void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const short i0) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device T* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

template <typename T, typename WT, int BKP, bool FULL>
METAL_FUNC void sub_step_map(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const threadgroup WT* ws,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    static_assert(kTN == 2 && kTK == 2, "one 16 x 32 x 32 call a row fragment");
    load_a_map<T, kTM>(Atile, xk, a_off, 0);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      mma_half<T, WT, BKP>(Dtile.frag_at(mm, 0), Dtile.frag_at(mm, 1), Atile.frag_at(mm, 0), Atile.frag_at(mm, 1), ws);
    }
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1>(Arow, xk, a_off, mm);
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          mma_half<T, WT, BKP>(Dtile.frag_at(mm, nn), Dtile.frag_at(mm, nn + 1), Arow.frag_at(0, 0), Arow.frag_at(0, 1), ws);
        }
      }
    }
  }
}

METAL_FUNC void map_rows(
    thread uint (&a_off)[kTM][2],
    const device uint32_t* rmap,
    const int row_start,
    const int tile_rows,
    const int m0,
    const int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(m0 + i * 16 + h * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

// EPI 1: silu(g) * u * row_wt[r]. EPI = 1 + L: the gate clamped above at L and u to [-L, L] first (a `swiglu_limit`).
// Each step rounds to T, as MLX's ops on the two bf16 gathers do; F32ACT: the clamp, SwiGLU and weight in f32 on the two
// rounded products, rounded once (MLX's f32 ops on the two gathers, cast back at the end).
template <typename T, int EPI, bool F32ACT, typename DTile>
METAL_FUNC void store_act(
    thread DTile& D, device T* y, const int ld, const int rows,
    const device T* sigtab, const device float* row_wt) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = i * 16 +
          h * 8 + sc.y;
      if (r < rows) {
        const float wt = row_wt[r];
        vec<T, 4> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          const short e = h * 4 + j;
          if constexpr (F32ACT) {
            float g = float(T(D.frag_at(i, 0)[e]));
            float u = float(T(D.frag_at(i, 1)[e]));
            if constexpr (EPI > 1) {
              // MLX's Minimum / Clip keep a NaN, as the bf16 arm's.
              g = g > float(EPI - 1) ? float(EPI - 1) : g;
              u = u < float(1 - EPI) ? float(1 - EPI) : u;
              u = u > float(EPI - 1) ? float(EPI - 1) : u;
            }
            const float s = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            v[j] = T(g * (g < 0.0f ? s : 1.0f - s) * u * wt);
            continue;
          }
          T g = T(D.frag_at(i, 0)[e]);
          T u = T(D.frag_at(i, 1)[e]);
          if constexpr (EPI > 1) {
            // MLX's Minimum / Clip: a NaN stays NaN (metal::min / max return the other operand).
            g = g > T(EPI - 1) ? T(EPI - 1) : g;
            u = u < T(1 - EPI) ? T(1 - EPI) : u;
            u = u > T(EPI - 1) ? T(EPI - 1) : u;
          }
          const T a = T(g * sigtab[as_type<ushort>(g)]);
          v[j] = T(float(T(a * u)) * wt);
        }
        *(device vec<T, 4>*)(y + size_t(r) * ld + sc.x) = v;
      }
    }
  }
}

template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI,
    bool F32ACT,
    bool LOOK>
METAL_FUNC void gather_mapped_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    const device uint8_t* up_w,
    thread Q& q,
    thread Q& up_q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const device T* sigtab,
    const int up_off,
    const device float* row_wt) {
  using WT = typename Q::WT;
  constexpr bool kPair = EPI > 0;
  static_assert(!kPair || ALIGN_N, "fused gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;
  const int y_out_col = kPair ? (y_col / 2) : y_col;

  // `up_off`: a gate/up bank fused along its rows (gate rows then up rows an expert) passes the up rows' offset.
  const size_t w_row = size_t(expert) * (kPair ? half_n + up_off : N) + w_col;
  q.advance(w_row * K_g);
  up_q.advance((w_row + up_off) * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, up_w + (w_row + up_off) * K_w, K, q, up_q, sgid * 32 + lane);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  y += size_t(row_start) * ldy + y_out_col;

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  map_rows(a_off, rmap, row_start, rows, int(tm), K);

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  const device T* xn = x;
  const threadgroup WT* ws = Ws + tn * BKP;

  // A row past the tile reads the tile's last row (map_rows) and is never stored, so both fragments run whole once each
  // holds a row.
  dispatch_bool(sgp_sm > 16, [&](auto kAlignedM) {
    if (LOOK && K_it > 0 && loads && row_live) loader.fetch(0);
    for (int k = 0; k < K_it; k++) {
      if (!LOOK && loads && row_live) loader.fetch(k);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Keep the next packed words and scales private across the four
      // 32-deep products. The next iteration's first barrier protects Ws.
      if (LOOK && k + 1 < K_it && loads && row_live) loader.fetch(k + 1);
      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
        if (sg_active) {
          sub_step_map<T, WT, BKP, kAlignedM.value>(
              Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
        }
      }
      xn += G::kBK;
    }

    if (!ALIGN_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          sub_step_map<T, WT, BKP, kAlignedM.value>(
              Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
        }
      }
    }

    if constexpr (kPair) {
      if (sg_active) {
        store_act<T, EPI, F32ACT>(
            Dtile, y + tm * ldy + tn / 2, ldy, int(sgp_sm), sigtab, row_wt + row_start + tm);
      }
    } else if (sgp_sm == kSM && sgp_sn == kSN) {
      Dtile.store(y + tm * N + tn, N);
    } else if (sg_active) {
      Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
    }
  });
}

template <typename T, typename Q, typename G, int EPI, bool F32ACT>
METAL_FUNC void gather_mapped_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    const device uint8_t* up_w,
    thread Q& q,
    thread Q& up_q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const device T* sigtab,
    const int up_off,
    const device float* row_wt) {
  using WT = typename Q::WT;
  static_assert(G::kBK == 64, "db runs 64-deep K steps");
  constexpr bool kPair = EPI > 0;
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  // `up_off`: a gate/up bank fused along its rows (gate rows then up rows an expert) passes the up rows' offset.
  const size_t w_row = size_t(expert) * (kPair ? half_n + up_off : N) + w_col;
  q.advance(w_row * K_g);
  up_q.advance((w_row + up_off) * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, up_w + (w_row + up_off) * K_w, K, q, up_q, sgid * 32 + lane);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);

  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);

  const short2 sc = BaseNAXFrag::get_coord();
  uint x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
          uint(sc.x);
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more && loads) {
      loader.fetch(kb + 1);
    }
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.template load<WT, BKP, 1>(wb + kk1);
      const int k = kb * G::kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = x + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI, F32ACT>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          sigtab,
          row_wt + row_start + m0);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}
} // namespace omlx_gqmm
