// `Model.kvb_mix`'s one-row form: kv_b's half `w` [H, NK, NN] fp16 times the f32 vector `x` [1, H, 1, NK] (runtime
// strides), f32 out [1, H, NN]: per head the product MLX's `gemv_t` kernel computes for `x @ w` on the f32 copy of w.
// copied_from: mlx-serve lib/mlx-src/mlx/backend/metal/kernels/gemv.h@c69303b0 (MLX, MIT) `GEMVTKernel::run` with
// MLX's gemv_t launch values that fix an output's sums (BM = 1, TM = 4, SM thread rows as
// mlx/backend/metal/matmul.cpp `gemv_axbpy` picks them). Edits: the shapes (NK, NN) template constants; the matrix
// read as fp16 in one 128-bit load of 8 columns a thread row (TN = 8: a column's sums depend on SM and TM only, so
// every product and sum is MLX's, in MLX's order; fp16 to f32 is exact); the vector at its runtime strides; no axpby
// or bias; the planted faults (FAULT 1: the head stride one row short; 2: the accumulators rounded to fp16 after
// every product) and FMA 1 (the product-sum written as fma(), for the tests' comparator).
template <int NK, int NN, int BN, int SM, int FMA, int FAULT>
METAL_FUNC void kvb_gemv(
    const device float* x,
    const constant int64_t* xs,
    const device half* w,
    device float* out,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int TM = 4;
  constexpr int TN = 8;
  constexpr int SN = 32 / SM;
  constexpr int blockM = SM * TM;
  constexpr int blockN = BN * SN * TN;
  constexpr int n_iter = NK / blockM;
  constexpr int leftover = NK - n_iter * blockM;
  static_assert(NN % TN == 0 && NN >= TN, "8 columns a thread");

  const int h = int(tid.z);
  const device half* mat = w + size_t(h) * size_t(FAULT == 1 ? NK - 1 : NK) * size_t(NN);
  const device float* xh = x + int64_t(h) * xs[1];
  const int64_t sk = xs[3];

  float result[TN] = {0};
  float inter[TN];
  float v_coeff[TM];
  const int thrM = int(simd_lid) / SN;
  const int thrN = int(simd_lid) % SN;
  const int sgN = BN != 1 ? int(simd_gid) % BN : 0;

  int bm = thrM * TM;
  const int bn = (SN * sgN + thrN) * TN;
  int out_col = int(tid.x) * blockN + bn;

  if (out_col < NN) {
    out_col = out_col + TN < NN ? out_col : NN - TN;

    for (int i = 0; i < n_iter; ++i) {
      threadgroup_barrier(mem_flags::mem_none);
      for (int tm = 0; tm < TM; tm++) v_coeff[tm] = xh[int64_t(bm + tm) * sk];
      for (int tm = 0; tm < TM; tm++) {
        const uint4 u = *(const device uint4*)(mat + size_t(bm + tm) * NN + out_col);
        const half2 p0 = as_type<half2>(u.x), p1 = as_type<half2>(u.y), p2 = as_type<half2>(u.z), p3 = as_type<half2>(u.w);
        inter[0] = float(p0.x); inter[1] = float(p0.y); inter[2] = float(p1.x); inter[3] = float(p1.y);
        inter[4] = float(p2.x); inter[5] = float(p2.y); inter[6] = float(p3.x); inter[7] = float(p3.y);
        const float vc = v_coeff[tm];
        for (int tn = 0; tn < TN; tn++) {
          if (FMA) {
            result[tn] = fma(vc, inter[tn], result[tn]);
          } else {
            result[tn] += vc * inter[tn];
          }
          if (FAULT == 2) result[tn] = float(half(result[tn]));
        }
      }
      bm += blockM;
    }

    if (leftover > 0) {
      for (int tm = 0; tm < TM && bm + tm < NK; tm++) {
        v_coeff[tm] = xh[int64_t(bm + tm) * sk];
        for (int tn = 0; tn < TN; tn++) inter[tn] = float(mat[size_t(bm + tm) * NN + out_col + tn]);
        for (int tn = 0; tn < TN; tn++) {
          if (FMA) {
            result[tn] = fma(v_coeff[tm], inter[tn], result[tn]);
          } else {
            result[tn] += v_coeff[tm] * inter[tn];
          }
          if (FAULT == 2) result[tn] = float(half(result[tn]));
        }
      }
    }
  }

  // The simdgroup's thread rows summed as MLX sums them.
  for (int tn = 0; tn < TN; tn++) {
    for (ushort sm = (SM / 2); sm >= 1; sm >>= 1) {
      result[tn] += simd_shuffle_down(result[tn], SN * sm);
    }
  }

  if (thrM == 0 && out_col < NN) {
    device float* o = out + size_t(h) * NN + out_col;
    *(device float4*)o = float4(result[0], result[1], result[2], result[3]);
    *(device float4*)(o + 4) = float4(result[4], result[5], result[6], result[7]);
  }
}
