// copied_from: mlx-serve src/plugins/glm5_next/kernels/sparse_sum.metal at b41c29277.
// Copyright © 2024 Apple Inc.
// steel/gemm/kernels/steel_gemm_splitk.h, gemm_splitk_accum<float,bfloat>.
const uint3 gid = thread_position_in_grid;
const int k_partitions = parts[0];
constexpr int ldd = 512, partition_stride = 32 * ldd;
device bfloat* D = out + gid.z * partition_stride;
const device float* C_split = partials + gid.z * k_partitions * partition_stride;
D += gid.x + gid.y * size_t(ldd);
C_split += gid.x + gid.y * size_t(ldd);

size_t offset = 0;
float value = 0;
for (int i = 0; i < k_partitions; i++) {
  value += C_split[offset];
  offset += partition_stride;
}
D[0] = static_cast<bfloat>(value);
