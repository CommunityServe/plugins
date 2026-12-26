//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/rows_twin_kept.metal at 60ae12c3 (adapted to one tile).
// Six rows of wo_b use one 16 x 32 tile, short MXFP8 dequantization and eight K partials.
// Each simdgroup accumulates one partial. Group zero adds them in MLX order.

using Frag = BaseNAXFrag;
using Wtype = bfloat;
constexpr int group_size = 32;
constexpr int WK = 8;
constexpr int BN = 32;
constexpr int BK = 128;
constexpr short TK = BK / 16;
constexpr short TN = BN / 16;
const int K = int(x_shape[1]);
const int M = int(x_shape[0]);
const int N = int(w_shape[0]);
const uint3 tid = threadgroup_position_in_grid;
const uint simd_gid = simdgroup_index_in_threadgroup;
const short2 coord = Frag::get_coord();
const short fm = coord.y;
const int k_lane = 8 * coord.x;
const int row_scales = K / group_size;
const int y_col = int(tid.x) * BN;
const int m0 = int(tid.y) * 16;
const device uint8_t* wl = (const device uint8_t*)w + (y_col + fm) * static_cast<int64_t>(K) + k_lane;
const device uint8_t* sl = scales + (y_col + fm) * static_cast<int64_t>(row_scales) + k_lane / group_size;
const device T* xl = x + (m0 + fm) * static_cast<int64_t>(K) + k_lane;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<T, Wtype, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<T, Wtype, float>();
auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

threadgroup float Ps[(WK - 1) * 16 * BN];
STEEL_PRAGMA_UNROLL
for (short i = 0; i < 16; i++) {
  c0[i] = 0.0f;
}
for (int k = int(simd_gid) * BK; k < K; k += WK * BK) {
  uint4 ws[TN][2][2];
  uint8_t ss[TN][2];
  STEEL_PRAGMA_UNROLL
  for (short n = 0; n < TN; n++) {
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; r++) {
      const int row = 16 * n + 8 * r;
      const device uint8_t* wt = wl + row * static_cast<int64_t>(K) + k;
      ws[n][r][0] = *(const device uint4*)(wt);
      ws[n][r][1] = *(const device uint4*)(wt + 16);
      ss[n][r] = sl[row * static_cast<int64_t>(row_scales) + k / group_size];
    }
  }
  STEEL_PRAGMA_UNROLL
  for (short f = 0; f < TK; f++) {
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < TN; n++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const vec<Wtype, 4> v = dsv41_rows_fp8_x4_short(ws[n][r][f / 4][f % 4], ss[n][r]);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          ct_b[8 * n + 4 * r + j] = v[j];
        }
      }
    }
    if (m0 < M) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int row = m0 + 8 * r + fm;
        vec<T, 4> v = vec<T, 4>(0);
        if (row < M) {
          v = *(const device vec<T, 4>*)(xl + 8 * r * static_cast<int64_t>(K) + k + 4 * f);
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          ct_a[4 * r + j] = v[j];
        }
      }
      op.run(ct_a, ct_b, c0);
    }
  }
}

NAXTile<float, 1, TN> D;
STEEL_PRAGMA_UNROLL
for (short i = 0; i < 8; i++) {
  D.val_frags[0][i] = c0[i];
  D.val_frags[1][i] = c0[8 + i];
}
dsv41_rows_store(D, Ps, y + y_col, m0, M, N, simd_gid);
#undef kernel
