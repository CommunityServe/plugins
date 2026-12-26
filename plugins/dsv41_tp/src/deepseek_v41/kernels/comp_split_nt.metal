//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/comp_split_nt.metal at 60ae12c3 (imports rewired to the plugin kit).
    // A ratio-2 compressor's kv and gate projections of every span at once: y [L, N] f32 = a [L, K] by b [N, K] (the
    // loader's kv and gate rows joined), each element widened to T as it loads. MLX's chain per span is astype f32 and
    // its large-K NAX split (steel_gemm_splitk_nax.h `gemm_splitk_nax`, then `gemm_splitk_accum`):
    // partition p of PART k's from k = 0 through gemm_loop into its own f32 tile, then out = 0 and out += tile p for
    // p in order. Here a threadgroup runs its tile's partitions one after another and adds them the same way, so each
    // output's words are the chain's whatever the tile (each partition's k order is MLX's 16 x 32 x 16 MMA from its
    // first k) and whichever span holds the row (a row's words do not depend on the rows beside it).
    const int M = int(a_shape[0]);
    const int K = int(a_shape[1]);
    const int N = int(b_shape[0]);
    const int lda = K;
    const int ldb = K;
    const int ldd = N;
    const int tiles_n = (N + BN - 1) / BN;
    const int tiles_m = (M + BM - 1) / BM;
    const int swizzle_log = SWZ;
    constexpr bool align_M = AM != 0;
    const uint3 tid = threadgroup_position_in_grid;
    const uint simd_group_id = simdgroup_index_in_threadgroup;
    const int tid_y = ((tid.y) << swizzle_log) + ((tid.x) & ((1 << swizzle_log) - 1));
    const int tid_x = (tid.x) >> swizzle_log;
    if (tiles_n <= tid_x || tiles_m <= tid_y) {
      return;
    }
    const int c_row = tid_y * BM;
    const int c_col = tid_x * BN;
    // N is a multiple of BN (the wrapper's check): every tile is whole in N.
    const device TA* A = a + size_t(c_row) * lda;
    const device TB* B = b + size_t(c_col) * ldb;
    device float* D = y + size_t(c_row) * ldd + c_col;
    constexpr short SM = BM / WM;
    constexpr short SN = BN / WN;
    constexpr short SK = 32;
    constexpr short TM = SM / 16;
    constexpr short TN = SN / 16;
    const short tm = SM * (simd_group_id / WN);
    const short tn = SN * (simd_group_id % WN);
    const int sgp_sm_int = align_M ? int(SM) : min(int(SM), M - (c_row + tm));
    const short sgp_sm = short(sgp_sm_int);
    const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);
    const short sgp_sn = short(SN);
    A += tm * lda;
    B += tn * ldb;
    D += tm * ldd + tn;
    NAXTile<float, TM, TN> Otile;
    Otile.clear();
    for (int k_start = 0; k_start < K; k_start += PART) {
      const int part_k = min(K - k_start, int(PART));
      NAXTile<float, TM, TN> Dtile;
      dispatch_bool(part_k % BK == 0, [&](auto kAlignedK) {
        dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
          Dtile = f3_gemm_loop<T, TA, TB, SM, SN, SK, BK, false, true, kAlignedM.value, true, kAlignedK.value, float>(
              A + k_start, B + k_start, lda, ldb, part_k, part_k / BK, sgp_sm, sgp_sn);
        });
      });
      // gemm_splitk_accum's `out += C_split[offset]`, partition by partition.
      constexpr short kFrags = NAXTile<float, TM, TN>::kNumFrags;
      constexpr short kElems = NAXTile<float, TM, TN>::kElemsPerFrag;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kFrags; ++i) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kElems; ++j) {
          Otile.val_frags[i][j] += Dtile.val_frags[i][j];
        }
      }
    }
    if (align_M || sgp_sm > 0) {
      if (align_M || !is_unaligned_sm) {
        Otile.store(D, int(ldd));
      } else {
        Otile.store_safe(D, int(ldd), short2(sgp_sn, sgp_sm));
      }
    }
