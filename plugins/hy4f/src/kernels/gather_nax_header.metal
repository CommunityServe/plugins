// hy4f (`Model.verify_gemm`, TF32 on: src/vattn.zig `gatherScores` / `gatherPv`, kernels/gather_nax.metal): MLX's
// steel NAX `gemm_loop` with B's fragments read from the gathered cache rows in place, after MLX's steel NAX headers
// (kit `lane_qmm.prefillHeader`, as `Model.kvb_mix`'s kvb_nax.metal). The tensor op then sees the values it sees under
// MLX's `steel_gemm_fused_nax` on the composed path's `take` copy, in the same fragments and K order, and gives its
// bits.
// copied_from: MLX mlx/backend/metal/kernels/steel/gemm/gemm_nax.h@c69303b0 `gemm_loop` (MIT). Edits: T = float,
// transpose_a false; its B loads (`Btile.load`, `Btile.load_safe`) through `tile_load_gather`, which reads B's tile
// element (r, c) at keys[ridx[row0 + r] * LDK + col0 + c], the element MLX's `NAXFrag::load` / `load_safe` reads at
// that tile position of the gathered copy, with the same zeros past the limits; B's position kept as (row, column)
// integers in place of MLX's pointer steps; RSHIFT (tests only).
// ---- steel/gemm/gemm_nax.h `gemm_loop` with B gathered (the edits listed at the top)
// Copyright © 2025 Apple Inc. (MLX)

using namespace metal;

namespace mlx::steel {

// B's tile `t` (TR x TC fragments) of the gathered matrix whose row r is keys[ridx[r] * LDK ..]: the tile's first
// element is that matrix's (row0, col0). As `NAXTile::load` (SAFE false) and `NAXTile::load_safe(.., lim)` (SAFE true:
// elements at rows >= lim.y or columns >= lim.x are 0 and not read): each lane's two rows of four consecutive columns
// a fragment, at `BaseNAXFrag::get_coord`'s position. RSHIFT (tests only; 0 served): every row index that many lower,
// clamped at 0 (a planted wrong row).
template <typename T, short TR, short TC, bool SAFE, int LDK, int RSHIFT, typename CacheT>
METAL_FUNC void tile_load_gather(
    thread NAXTile<T, TR, TC>& t,
    const device CacheT* keys,
    const device int* ridx,
    const int row0,
    const int col0,
    const short2 lim) {
  const short2 sc = BaseNAXFrag::get_coord();
  const_for_loop<0, TR, 1>([&](auto ir) {
    const_for_loop<0, TC, 1>([&](auto ic) {
      thread auto& f = t.template frag_at<ir.value, ic.value>();
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
        const short r = short(ir.value * BaseNAXFrag::kFragRows) + sc.y + i * BaseNAXFrag::kElemRowsJump;
        const short c = short(ic.value * BaseNAXFrag::kFragCols) + sc.x;
        if (!SAFE || r < lim.y) {
          const int kr = RSHIFT == 0 ? ridx[row0 + r] : max(ridx[row0 + r] - RSHIFT, 0);
          const device CacheT* src = keys + size_t(kr) * size_t(LDK) + size_t(col0 + c);
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
            f[i * BaseNAXFrag::kElemCols + j] = (!SAFE || (c + j) < lim.x) ? static_cast<T>(src[j]) : T(0);
          }
        } else {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
            f[i * BaseNAXFrag::kElemCols + j] = T(0);
          }
        }
      }
    });
  });
}

// MLX's `gemm_loop` (T float, transpose_a false) with B the gathered matrix: transpose_b, B's rows are the output's
// columns (B's tile at rows brow0 .., columns k ..); otherwise B's rows are K (rows brow0 + k .., columns bcol0 ..).
template <
    short SM,
    short SN,
    short SK,
    short BK,
    bool transpose_b,
    bool kAlignedM,
    bool kAlignedN,
    bool kAlignedK,
    int LDK,
    int RSHIFT,
    typename AccumType, typename CacheT>
auto gemm_loop_gather(
    const device float* A,
    const device CacheT* keys,
    const device int* ridx,
    const int brow0,
    const int bcol0,
    int lda,
    int K,
    int gemm_k_iterations_aligned,
    const short sgp_sm,
    const short sgp_sn) {
  using T = float;
  constexpr bool transpose_a = false;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  constexpr int RA = transpose_a ? TK : TM;
  constexpr int CA = transpose_a ? TM : TK;

  constexpr int RB = transpose_b ? TN : TK;
  constexpr int CB = transpose_b ? TK : TN;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const bool has_output = sgp_sm > 0 && sgp_sn > 0;

  int gemm_k_iterations_ = gemm_k_iterations_aligned;
  // MLX's `B += transpose_b ? BK : BK * ldb` after each block: the gathered matrix's K position
  int kb = 0;

  STEEL_PRAGMA_NO_UNROLL
  for (int kk0 = 0; kk0 < gemm_k_iterations_; kk0++) {
    threadgroup_barrier(mem_flags::mem_none);
    if constexpr (!kAlignedM || !kAlignedN) {
      if (!has_output)
        continue;
    }

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<T, RA, CA> Atile;
      NAXTile<T, RB, CB> Btile;
      const int k = kk1;

      volatile int compiler_barrier;

      const int A_offset = transpose_a ? k * lda : k;
      const int r0 = transpose_b ? brow0 : brow0 + kb + k;
      const int gcol0 = transpose_b ? kb + k : bcol0;

      if constexpr (kAlignedM) {
        Atile.load(A + A_offset, lda);
      } else {
        const short rmax = transpose_a ? SK : sgp_sm;
        const short cmax = transpose_a ? sgp_sm : SK;
        Atile.load_safe(A + A_offset, lda, short2(cmax, rmax));
      }

      if constexpr (kAlignedN) {
        tile_load_gather<T, RB, CB, false, LDK, RSHIFT>(Btile, keys, ridx, r0, gcol0, short2(0, 0));
      } else {
        const short rmax = transpose_b ? sgp_sn : SK;
        const short cmax = transpose_b ? SK : sgp_sn;
        tile_load_gather<T, RB, CB, true, LDK, RSHIFT>(Btile, keys, ridx, r0, gcol0, short2(cmax, rmax));
      }

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});

      (void)compiler_barrier;
    }

    A += transpose_a ? (BK * lda) : BK;
    kb += BK;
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
      NAXTile<T, RA, CA> Atile;
      NAXTile<T, RB, CB> Btile;

      const int k = kk1;
      const short psk = max(0, rem_bk - k);

      const short2 Aklims =
          transpose_a ? short2(sgp_sm, psk) : short2(psk, sgp_sm);
      const short2 Bklims =
          transpose_b ? short2(psk, sgp_sn) : short2(sgp_sn, psk);

      const int A_offset = transpose_a ? k * lda : k;
      const int r0 = transpose_b ? brow0 : brow0 + kb + k;
      const int gcol0 = transpose_b ? kb + k : bcol0;

      Atile.load_safe(A + A_offset, lda, Aklims);
      tile_load_gather<T, RB, CB, true, LDK, RSHIFT>(Btile, keys, ridx, r0, gcol0, Bklims);

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});
    }
  }

  return Dtile;
}

} // namespace mlx::steel
