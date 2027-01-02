// copied_from: mlx-serve src/plugins/glm5_next/kernels/sparse_split.metal at b41c29277.
// Copyright © 2026 Apple Inc.
// steel/gemm/kernels/steel_gemm_splitk_nax.h, gemm_splitk_nax<bfloat,64,64,256,2,2,false,false,float>.
const uint3 tid = threadgroup_position_in_grid;
const int linear_tid = tid.x;
const int tid_z = linear_tid / 16;
const int grid_x = linear_tid % 16;
const int tid_y = grid_x & 1;
const int tid_x = grid_x >> 1;
if (tid_y >= 1) return;

constexpr int M = 32, N = 512, K = 2051;
constexpr short SM = 32, SN = 32, SK = 32, BK = 256;
const int c_col = tid_x * 64;
const int k_start = 2048 * tid_z;
const int k_end = min(k_start + 2048, K);
const int partition_k_size = k_end - k_start;
const int partition_k_iters = partition_k_size / BK;
const bool partition_k_aligned = (partition_k_size % BK) == 0;

const short tm = SM * (simdgroup_index_in_threadgroup / 2);
const short tn = SN * (simdgroup_index_in_threadgroup % 2);
const short sgp_sm = short(min(int(SM), M - tm));
const device bfloat* A = weights + tid.z * M * K + k_start + tm * K;
const device bfloat* B = keys + tid.z * K * N + c_col + k_start * N + tn;
device float* C = out + (2 * tid.z + tid_z) * M * N + c_col + tm * N + tn;

NAXTile<float, 2, 2> Dtile;
dispatch_bool(partition_k_aligned, [&](auto kAlignedK) {
  dispatch_bool(sgp_sm == SM, [&](auto kAlignedM) {
    Dtile = gemm_loop<bfloat, SM, SN, SK, BK, false, false,
                      kAlignedM.value, true, kAlignedK.value, float>(
        A, B, K, N, partition_k_size, partition_k_iters, sgp_sm, SN);
  });
});

dispatch_bool(sgp_sm == SM, [&](auto kAlignedM) {
  if constexpr (kAlignedM) {
    Dtile.store(C, N);
  } else {
    Dtile.store_safe(C, N, short2(SN, sgp_sm));
  }
});
#undef kernel
