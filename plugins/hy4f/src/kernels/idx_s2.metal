// hy4f `Config.idx_s2` (src/idx_sel.zig `s2LogitsOn`): a decode or verify forward's indexer logits in one launch, the
// score GEMM with the heads' sum as its epilogue. The served path (`model.verifyLogits`) runs MLX's f32 matmul of the
// roped queries q [NH, R, D] and the group keys' transpose [D, G] (MLX collapses the NH x R rows into one GEMM: its
// regular NAX GEMM with TF32 on, `steel_matmul_regular_axpby_nax`; D = 128 below its BK, so the whole K runs in its
// guarded remainder loop, 32-wide steps in order), then `idx_sel.headSum` over the scores [NH, R, G]. Here one
// threadgroup takes all NH x R rows over BN of the G columns: each simdgroup's 32 x BN outputs by the same tile matmuls
// on the same fragments in the same K order (A = q rows, B = the keys' rows, transposed: MLX's loads and
// `tile_matmad_nax`), stored to threadgroup memory, then each (row, column) summed over the heads as
// kernels/idx_headsum.metal sums it (MLX's `maximum`, `multiply`, `sum` over axis 0 in MLX's order). So the scores
// never leave the threadgroup and the words are the served path's.
// copied_from: kernels/gather_nax_header.metal (MLX mlx/backend/metal/kernels/steel/gemm/gemm_nax.h@c69303b0
// `gemm_loop`'s remainder loop, MIT) and kernels/idx_headsum.metal. Edits: the shapes R, NH, D, BN template constants;
// B the keys in place (no gather); the output tile to threadgroup memory; the heads' sum per (row, column).
// Template ints: R (query rows, 1 ..= 8), NH (indexer heads, 16), DK (head dim, 128), BN (columns a threadgroup),
// TS (threadgroup floats: the padded rows x BN), FAULT (tests only: 1 the heads summed in reverse order, an order change
// only; 2 the last K step left out). Threadgroups of 32 x ceil(NH R / 32) threads over ceil(G / BN) columns tiles.

template <int R, int NH, int DK, int BN, int FAULT>
METAL_FUNC void hy4f_idx_s2(
    const device float* q,
    const device float* keys,
    const device float* w,
    device float* out,
    threadgroup float* ts,
    const int G,
    uint sgid,
    uint3 tid,
    uint tix) {
  using namespace mlx::steel;
  constexpr int M = NH * R;
  constexpr short SM = 32;
  constexpr short SN = BN;
  constexpr short SK = 32;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr int WM = (M + SM - 1) / SM;
  constexpr int NT = WM * 32;
  constexpr int Y = NH < 8 ? NH : 8;
  static_assert(DK % SK == 0 && BN % 16 == 0 && R >= 1 && R <= 8, "DK whole 32-wide K steps, BN whole fragments");

  const int c_col = int(tid.x) * BN;
  const short tm = SM * short(sgid);
  const short sgp_sm = short(min(int(SM), M - int(tm)));
  const short sgp_sn = short(min(int(SN), G - c_col));
  const device float* A = q + size_t(tm) * size_t(DK);
  const device float* B = keys + size_t(c_col) * size_t(DK);

  NAXTile<float, TM, TN> Dt;
  Dt.clear();
  // MLX's remainder loop (K = DK below its BK): each 32-wide step's tiles loaded guarded (the same values; zeros past the
  // rows and columns), the tile matmul with B transposed
  STEEL_PRAGMA_NO_UNROLL
  for (short k = 0; k < short(DK); k += SK) {
    if (FAULT == 2 && k + SK >= short(DK)) break;
    NAXTile<float, TM, TK> At;
    NAXTile<float, TN, TK> Bt;
    At.load_safe(A + k, DK, short2(SK, sgp_sm));
    Bt.load_safe(B + k, DK, short2(SK, sgp_sn));
    tile_matmad_nax(Dt, At, metal::bool_constant<false>{}, Bt, metal::bool_constant<true>{});
  }

  // the simdgroup's 32 x BN outputs to threadgroup memory at their rows (BaseNAXFrag's lane coordinates)
  const short2 sc = BaseNAXFrag::get_coord();
  const_for_loop<0, TM, 1>([&](auto ir) {
    const_for_loop<0, TN, 1>([&](auto ic) {
      thread auto& f = Dt.template frag_at<ir.value, ic.value>();
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
        const int r = int(tm) + int(ir.value * BaseNAXFrag::kFragRows) + sc.y + i * BaseNAXFrag::kElemRowsJump;
        const int c = int(ic.value * BaseNAXFrag::kFragCols) + sc.x;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) ts[r * BN + c + j] = f[i * BaseNAXFrag::kElemCols + j];
      }
    });
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // each (row, column): the heads' sum as idx_headsum.metal (MLX's col_reduce_small: Y partials, head h onto partial
  // h % Y in head order from 0, then the partials onto the first in order)
  for (int o = int(tix); o < R * BN; o += NT) {
    const int r = o / BN;
    const int c = o % BN;
    if (c_col + c >= G) continue;
    float t[Y];
    for (int y = 0; y < Y; ++y) t[y] = 0.0f;
    for (int hh = 0; hh < NH; ++hh) {
      const int h = FAULT == 1 ? NH - 1 - hh : hh;
      const float x = ts[(h * R + r) * BN + c];
      const float m = metal::isnan(x) ? x : (x > 0.0f ? x : 0.0f);
      const float p = metal::fma(m, w[h * R + r], -0.0f);
      t[hh % Y] = p + t[hh % Y];
    }
    float acc = t[0];
    for (int y = 1; y < Y; ++y) acc = t[y] + acc;
    out[size_t(r) * size_t(G) + size_t(c_col + c)] = acc;
  }
}
