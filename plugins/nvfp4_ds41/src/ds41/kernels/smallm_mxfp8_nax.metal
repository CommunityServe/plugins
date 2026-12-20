// @qs_write_inputs: none
// Shape-optimized Small-M MXFP8 (group_size=32) NAX GEMM for batched decode (`NVFP4_DS41_BATCH_MXFP8_NAX=1`).
// BM=16, BN=32, template NSG=4 or 8 (128 or 256 threads/TG, split-K across NSG simdgroups, K step=32 = 1 MXFP8 group).
// Register-only MXFP8 decode (zero weight SMEM, zero barriers inside K loop, 8/16 KiB SMEM for final partial sum).
// Supports both 2D (G=1: q_kv, wq_b, wo_b, shared_gu, shared_down, idx.wq_b, main_proj) and 3D grouped (G=8: wo_a) via grid.z.
// ROW_MAJOR_G=0: x [G, L, KD] -> y [G, L, N]. ROW_MAJOR_G=1 (G>1): x [L, G, KD] -> y [L, G * N] (zero-copy wo_a).
// Template ints: KD, N, G, FOLD, NSG, ROW_MAJOR_G, SWAP_GRID. Template dtypes: T (= bfloat16_t), OT (= bfloat16_t).

constexpr int BN = 32;
constexpr int KQ = KD / NSG;
static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8");
static_assert(KD % (NSG * 32) == 0, "KD must be multiple of NSG * 32");
static_assert(N % BN == 0, "N must be multiple of 32");

const int L = int(x_shape[(G > 1 && ROW_MAJOR_G == 0) ? 1 : 0]);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n0 = int(SWAP_GRID != 0 ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x) * BN;
const int r0 = int(SWAP_GRID != 0 ? threadgroup_position_in_grid.x : threadgroup_position_in_grid.y) * 16;
const uint g_idx = threadgroup_position_in_grid.z;
if (r0 >= L || n0 >= N || g_idx >= uint(G)) return;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

threadgroup float part[NSG][16][BN];

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
auto ca = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
for (short e = 0; e < 16; ++e) ca[e] = 0.0f;

const int k_base = int(sg) * KQ;
const int k0 = k_base + 2 * int(fn);
const device T* x_g = (ROW_MAJOR_G != 0) ? (x + size_t(g_idx) * size_t(KD)) : (x + size_t(g_idx) * size_t(L) * size_t(KD));
const size_t x_row_stride = (ROW_MAJOR_G != 0) ? (size_t(G) * size_t(KD)) : size_t(KD);
const device uint32_t* w_g = w + size_t(g_idx) * size_t(N) * size_t(KD / 4);
const device uint8_t* s_g = scales + size_t(g_idx) * size_t(N) * size_t(KD / 32);
device OT* y_g = (ROW_MAJOR_G != 0) ? (y + size_t(g_idx) * size_t(N)) : (y + size_t(g_idx) * size_t(L) * size_t(N));
const size_t y_row_stride = (ROW_MAJOR_G != 0) ? (size_t(G) * size_t(N)) : size_t(N);

const device T* xr[2];
for (short i = 0; i < 2; ++i) xr[i] = x_g + size_t(metal::min(r0 + fm + 8 * i, L - 1)) * x_row_stride + k0;

const device uint2* wr[2][2];
const device uint8_t* sr[2][2];
#pragma clang loop unroll(full)
for (short tn = 0; tn < 2; ++tn) {
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const size_t w_row = size_t(n0 + 16 * tn + fm + 8 * i);
    wr[tn][i] = (const device uint2*)(w_g + w_row * size_t(KD / 4) + size_t(k0 / 4));
    sr[tn][i] = s_g + w_row * size_t(KD / 32) + size_t(k_base / 32);
  }
}

constexpr int NG = KQ / 32;
auto cb = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
for (short e = 0; e < 16; ++e) cb[e] = 0.0f;

#pragma clang loop unroll_count(2)
for (int gi = 0; gi < NG; ++gi) {
  metal::vec<T, 8> xv[2];
  for (short i = 0; i < 2; ++i) xv[i] = *(const device metal::vec<T, 8>*)(xr[i] + gi * 32);

  T wv_hi[2][2][4];
#pragma unroll
  for (short tn = 0; tn < 2; ++tn) {
#pragma unroll
    for (short i = 0; i < 2; ++i) {
      const uint2 wq = wr[tn][i][gi * 4];
      const float2 sf = dsv41_e8m0<FOLD>(uint(sr[tn][i][gi]));
      const float4 f0 = dsv41_e4m3x4<FOLD>(wq.x);
      const float4 f1 = dsv41_e4m3x4<FOLD>(wq.y);
      float4 v0, v1;
      if constexpr (FOLD != 0) {
        v0 = f0 * sf.x;
        v1 = f1 * sf.x;
      } else {
        v0 = (f0 * sf.y) * sf.x;
        v1 = (f1 * sf.y) * sf.x;
      }
      b[tn * 8 + i * 4 + 0] = T(v0.x);
      b[tn * 8 + i * 4 + 1] = T(v0.y);
      b[tn * 8 + i * 4 + 2] = T(v0.z);
      b[tn * 8 + i * 4 + 3] = T(v0.w);
      wv_hi[tn][i][0] = T(v1.x);
      wv_hi[tn][i][1] = T(v1.y);
      wv_hi[tn][i][2] = T(v1.z);
      wv_hi[tn][i][3] = T(v1.w);
    }
  }
  for (short j = 0; j < 4; ++j) {
    a[j] = xv[0][j];
    a[4 + j] = xv[1][j];
  }
  op.run(a, b, ca);

#pragma clang loop unroll(full)
  for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) b[tn * 8 + i * 4 + j] = wv_hi[tn][i][j];
#pragma clang loop unroll(full)
  for (short j = 0; j < 4; ++j) {
    a[j] = xv[0][4 + j];
    a[4 + j] = xv[1][4 + j];
  }
  op.run(a, b, cb);
}

// XOR-swizzle column index by ((row & 7) << 2) to halve write-phase SMEM bank conflicts (8-way -> 4-way) with 0 extra SMEM bytes.
#pragma clang loop unroll(full)
for (short e = 0; e < 16; ++e) {
  const short tn = e >> 3, i = (e >> 2) & 1, j = e & 3;
  const short r_loc = fm + 8 * i;
  const short c_loc = 16 * tn + fn + j;
  part[sg][r_loc][c_loc ^ ((r_loc & 7) << 2)] = ca[e] + cb[e];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const uint t = sg * 32u + lane;
if (t < 128u) {
  const int rr = int(t) >> 3;
  const int row = r0 + rr;
  if (row < L) {
    const int h0 = 4 * (int(t) & 7);
    metal::vec<OT, 4> o;
#pragma unroll
    for (short k = 0; k < 4; ++k) {
      const int h = (h0 + k) ^ ((rr & 7) << 2);
      float s0 = (part[0][rr][h] + part[1][rr][h]) + (part[2][rr][h] + part[3][rr][h]);
      if constexpr (NSG == 8) {
        const float s1 = (part[4][rr][h] + part[5][rr][h]) + (part[6][rr][h] + part[7][rr][h]);
        s0 += s1;
      }
      o[k] = OT(s0);
    }
    *(device metal::vec<OT, 4>*)(y_g + size_t(row) * y_row_stride + size_t(n0 + h0)) = o;
  }
}
