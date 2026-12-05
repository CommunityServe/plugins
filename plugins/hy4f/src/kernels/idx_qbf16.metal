// hy4f `Config.idx_qbf16` (src/idx_sel.zig `qProj`): a verify forward's indexer query projection `x @ Wq` (x f32 [R, K],
// R = 2 ..= 8 rows) read from the stored bf16 (F16 0) or fp16 (F16 1, the turboderp repack's decoded weight) weight
// `w` [N, K] (the pack's [out, in]) in place of the load's f32 copy [K, N]. The served path runs MLX's f32 matmul on that copy: with TF32 on, MLX's regular NAX GEMM
// (`steel_matmul_regular_axpby_nax`: M = R rows, no split K or thin form for an f32 output at these shapes), each
// simdgroup's 32 x 32 outputs by tile matmuls over K in 32-wide steps, A's rows loaded guarded, B's [32 x 32] tiles
// from the copy's rows. Here each simdgroup takes the same 32 x 32 outputs with the same tile matmuls in the same K
// order: A loaded as MLX loads it, B's tile values staged from the stored rows into threadgroup memory as the copy's
// [k][n] layout and loaded from there as MLX loads them from the copy. A bf16 or an fp16 widens to f32 exactly (the
// copy's own values), so every tile matmul sees MLX's operands and the words are the served path's.
// copied_from: MLX mlx/backend/metal/kernels/steel/gemm/gemm_nax.h@c69303b0 `gemm_loop` (MIT) by way of
// kernels/kvb_nax.metal (`Model.kvb_mix`: B read as fp16 into the same f32 tiles). Edits: one simdgroup a threadgroup
// (32 outputs columns), B staged 64 K values at a time from the stored rows (one 128-byte row segment a lane, 16-byte
// loads, widened in registers: bf16 the low half of each 32-bit word shifted up, then the high half; fp16 each word's
// two halves as a half2, low first) into [64][SN + 4] f32; the shapes R, K, N and the dtype F16 template constants;
// FAULT (tests only: 1 each staged column taken from the next output row; 2 the last 32-wide K step left out; 3 an
// fp16 weight widened as bf16). Threadgroups of 32 threads over N / 32 column tiles.

template <int R, int K, int N, int FAULT, int F16>
METAL_FUNC void hy4f_idx_qbf16(
    const device float* x,
    const device uint4* w,
    device float* y,
    threadgroup float* bs,
    uint lane,
    uint3 tid) {
  using namespace mlx::steel;
  constexpr short SM = 32;
  constexpr short SN = 32;
  constexpr short SK = 32;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr int KS = 64;
  constexpr int LDS = SN + 4;
  static_assert(R >= 2 && R <= 8 && K % KS == 0 && N % SN == 0, "verify rows; whole staging steps and column tiles");

  const int n0 = int(tid.x) * SN;
  // the lane's output row of the weight (its staged column)
  const int nrow = FAULT == 1 ? min(n0 + int(lane) + 1, N - 1) : n0 + int(lane);
  const device uint4* wr = w + size_t(nrow) * size_t(K / 8);

  NAXTile<float, TM, TN> Dt;
  Dt.clear();
  for (int k0 = 0; k0 < K; k0 += KS) {
    // stage W^T[k0 .. k0 + 64][n0 .. n0 + 32]: lane l writes column l from its row's 128 bytes (8 x 16-byte loads)
    STEEL_PRAGMA_UNROLL
    for (int v = 0; v < KS / 8; ++v) {
      const uint4 u = wr[k0 / 8 + v];
      const uint e[4] = {u.x, u.y, u.z, u.w};
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        float2 f;
        if (F16 == 1 && FAULT != 3) {
          f = float2(as_type<half2>(e[i]));
        } else {
          f = float2(as_type<float>(e[i] << 16), as_type<float>(e[i] & 0xFFFF0000u));
        }
        bs[(v * 8 + 2 * i) * LDS + int(lane)] = f.x;
        bs[(v * 8 + 2 * i + 1) * LDS + int(lane)] = f.y;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    STEEL_PRAGMA_NO_UNROLL
    for (int kk = 0; kk < KS; kk += SK) {
      if (FAULT == 2 && k0 + kk + SK >= K) break;
      NAXTile<float, TM, TK> At;
      NAXTile<float, TK, TN> Bt;
      At.load_safe(x + k0 + kk, K, short2(SK, short(R)));
      Bt.template load<float, LDS, 1>(bs + kk * LDS);
      tile_matmad_nax(Dt, At, metal::bool_constant<false>{}, Bt, metal::bool_constant<false>{});
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  Dt.store_safe(y + n0, N, short2(SN, short(R)));
}
