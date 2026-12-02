// `Model.kvb_mix`'s form past one row (and `Options.dfly_kvb16`'s: the drafter's kv_b, `B` bf16): kv_b's half `B` [H, K, N] (WT:
// fp16, or bf16 for the drafter; either widens to f32 exactly) times the f32 rows `A` [1, H, M, K] (runtime
// strides), f32 out [M, H, N], on the tensor units: per head the product MLX's NAX GEMM computes for `x @ w` on the f32
// copy of w with TF32 on. After MLX's steel NAX headers (kit `lane_qmm.prefillHeader`).
// copied_from: mlx-serve lib/mlx-src/mlx/backend/metal/kernels/steel/gemm/gemm_nax.h@c69303b0 `gemm_loop` and
// steel/gemm/kernels/steel_gemm_fused_nax.h@c69303b0 `gemm` (MLX, MIT), the non-transposed form MLX's
// `steel_matmul_regular_axpby_nax` launches for a batched f32 matmul. Edits: B read as fp16 into the same f32 tiles
// (NAXTile::load converts each element, exactly: the tiles MLX loads from its f32 copy, so the tile matmuls are
// MLX's); the shapes (K, N, heads) template constants, the rows M runtime (a prompt chunk's), MLX's tiles, swizzle
// and alignment as template arguments (BK the launcher's `fitK`: the same 32-wide K steps in the same order); A at runtime strides (`kvb_load_a`: MLX's load where the column stride is 1);
// the output [M, H, N] (row stride H x N, head offset N); no batch shape, axpby or output source; the planted faults (FAULT 1: the head stride one row short; 2: the accumulators rounded to fp16 after
// every tile matmul).

template <class Tile>
METAL_FUNC void kvb_load_a(thread Tile& t, const device float* src, const int ld, const int sk) {
  if (sk == 1) {
    t.load(src, ld);
    return;
  }
  const_for_loop<0, Tile::kTileRows, 1>([&](auto i) {
    const_for_loop<0, Tile::kTileCols, 1>([&](auto j) {
      Tile::NAXFrag_t::load(
          t.template frag_at<i.value, j.value>(), src, ld, sk, i * Int<Tile::kFragRows>{}, j * Int<Tile::kFragCols>{});
    });
  });
}

template <class Tile>
METAL_FUNC void kvb_load_a_safe(thread Tile& t, const device float* src, const int ld, const int sk, const short2 dims) {
  if (sk == 1) {
    t.load_safe(src, ld, dims);
    return;
  }
  const_for_loop<0, Tile::kTileRows, 1>([&](auto i) {
    const_for_loop<0, Tile::kTileCols, 1>([&](auto j) {
      Tile::NAXFrag_t::load_safe(
          t.template frag_at<i.value, j.value>(), src, ld, sk, dims.y, dims.x, i * Int<Tile::kFragRows>{},
          j * Int<Tile::kFragCols>{});
    });
  });
}

template <class Tile>
METAL_FUNC void kvb_fault_round(thread Tile& t) {
  thread float* e = t.elems();
  for (short i = 0; i < Tile::kElemsPerTile; i++) e[i] = float(half(e[i]));
}

template <short SM, short SN, short SK, short BK, bool kAlignedM, bool kAlignedN, bool kAlignedK, int FAULT, typename WT>
METAL_FUNC NAXTile<float, SM / 16, SN / 16> kvb_gemm_loop(
    const device float* A,
    const device WT* B,
    const int lda,
    const int sk,
    const int ldb,
    const int K,
    const int gemm_k_iterations_aligned,
    const short sgp_sm,
    const short sgp_sn) {
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  NAXTile<float, TM, TN> Dtile;
  Dtile.clear();

  const bool has_output = sgp_sm > 0 && sgp_sn > 0;

  int gemm_k_iterations_ = gemm_k_iterations_aligned;

  STEEL_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < gemm_k_iterations_; kk0++) {
    threadgroup_barrier(mem_flags::mem_none);
    if constexpr (!kAlignedM || !kAlignedN) {
      if (!has_output)
        continue;
    }

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<float, TM, TK> Atile;
      NAXTile<float, TK, TN> Btile;
      const int k = kk1;

      volatile int compiler_barrier;

      if constexpr (kAlignedM) {
        kvb_load_a(Atile, A + k * sk, lda, sk);
      } else {
        kvb_load_a_safe(Atile, A + k * sk, lda, sk, short2(SK, sgp_sm));
      }

      if constexpr (kAlignedN) {
        Btile.load(B + k * ldb, ldb);
      } else {
        Btile.load_safe(B + k * ldb, ldb, short2(sgp_sn, SK));
      }

      tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<false>{});
      if (FAULT == 2) kvb_fault_round(Dtile);

      (void)compiler_barrier;
    }

    A += BK * sk;
    B += BK * ldb;
  }

  if constexpr (!kAlignedK) {
    simdgroup_barrier(mem_flags::mem_none);
    if constexpr (!kAlignedM || !kAlignedN) {
      if (!has_output)
        return Dtile;
    }

    const short rem_bk = K - gemm_k_iterations_ * BK;

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < rem_bk; kk1 += SK) {
      NAXTile<float, TM, TK> Atile;
      NAXTile<float, TK, TN> Btile;

      const int k = kk1;
      const short psk = max(0, rem_bk - k);

      kvb_load_a_safe(Atile, A + k * sk, lda, sk, short2(psk, sgp_sm));
      Btile.load_safe(B + k * ldb, ldb, short2(sgp_sn, psk));

      tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<false>{});
      if (FAULT == 2) kvb_fault_round(Dtile);
    }
  }

  return Dtile;
}

// M = the rows (`A`'s shape [1, H, M, K]); MLX's GEMMParams from it and the constants (unswizzled tiles).
// PE = 0: the output [M, H, N]. PE > 0 (`Model.kvb_pf`'s absorb, the attention's query): the output [1, H, M, N + PE],
// each row's product beside its PE roped values copied from `pe` [1, H, M, PE] (the threadgroups of the first column
// tile copy their rows' values; the copy is exact). FAULT 3: a row's roped values taken from the next row.
template <int K, int N, int H, int BM, int BN, int BK, int WM, int WN, int swizzle_log, bool align_M, int PE, int FAULT, typename WT>
METAL_FUNC void kvb_nax(
    const device float* A,
    const constant int* xshape,
    const constant int64_t* xs,
    const device WT* B,
    const device float* pe,
    device float* D,
    uint simd_group_id,
    uint simd_lane,
    uint3 tid) {
  constexpr bool align_N = (N % BN) == 0;
  constexpr bool align_K = (K % BK) == 0;
  constexpr int tiles_n = (N + BN - 1) / BN;
  constexpr int gemm_k_iterations_aligned = K / BK;
  const int M = xshape[2];
  const int tiles_m = (M + BM - 1) / BM;
  const int lda = int(xs[2]);
  const int sk = int(xs[3]);
  const int ldb = N;
  constexpr int NC = N + PE;
  const int ldd = PE > 0 ? NC : H * N;

  // Find block
  const int tid_y = ((tid.y) << swizzle_log) + ((tid.x) & ((1 << swizzle_log) - 1));
  const int tid_x = (tid.x) >> swizzle_log;

  // Exit early if out of bounds
  if (tiles_n <= tid_x || tiles_m <= tid_y) {
    return;
  }

  A += xs[1] * int64_t(tid.z);
  B += size_t(FAULT == 1 ? K - 1 : K) * size_t(N) * tid.z;
  D += PE > 0 ? size_t(M) * NC * tid.z : size_t(N) * tid.z;

  threadgroup_barrier(mem_flags::mem_none);

  // Find block in A, B, D
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;

  if (PE > 0 && tid_x == 0) {
    // the block's rows' roped values, 4 floats a thread a step (128-bit loads and stores)
    const device float* src = pe + (size_t(tid.z) * M + c_row) * PE;
    device float* dst = D + size_t(c_row) * NC + N;
    const int nrow = min(BM, M - c_row);
    for (int i = int(simd_group_id * 32 + simd_lane); i < nrow * (PE / 4); i += WM * WN * 32) {
      const int r = i / (PE / 4);
      const int c = (i % (PE / 4)) * 4;
      const int rs = FAULT == 3 ? min(r + 1, nrow - 1) : r;
      *(device float4*)(dst + size_t(r) * NC + c) = *(const device float4*)(src + size_t(rs) * PE + c);
    }
  }
  const size_t c_row_long = size_t(c_row);
  const size_t c_col_long = size_t(c_col);

  A += int64_t(c_row_long) * lda;
  B += c_col_long;
  D += c_row_long * ldd + c_col_long;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const int sgp_sm_int = align_M ? int(SM) : min(int(SM), M - (c_row + tm));
  const short sgp_sm = short(sgp_sm_int);
  const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);

  const int sgp_sn_int = align_N ? int(SN) : min(int(SN), N - (c_col + tn));
  const short sgp_sn = short(sgp_sn_int);
  const bool is_unaligned_sn = align_N ? false : (sgp_sn != SN);

  A += int64_t(tm) * lda;
  B += tn;
  D += tm * ldd + tn;

  NAXTile<float, SM / 16, SN / 16> Dtile;

  dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
        Dtile = kvb_gemm_loop<SM, SN, SK, BK, kAlignedM.value, kAlignedN.value, kAlignedK.value, FAULT>(
            A, B, lda, sk, ldb, K, gemm_k_iterations_aligned, sgp_sm, sgp_sn);
        if ((kAlignedM.value || sgp_sm > 0) && (kAlignedN.value || sgp_sn > 0)) {
          if constexpr (kAlignedM && kAlignedN) {
            Dtile.store(D, int(ldd));
          } else {
            Dtile.store_safe(D, int(ldd), short2(sgp_sn, sgp_sm));
          }
        }
      });
    });
  });
}
