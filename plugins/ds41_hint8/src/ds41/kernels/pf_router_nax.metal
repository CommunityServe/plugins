// @qs_write_inputs: none
// SPDX-License-Identifier: Apache-2.0
// Shape-optimized Metal 4.0 NAX BF16xBF16->F32 wide router & compressor GEMM for DeepSeek-V4.1:
//   - Router (`N_T=384, BN_T=384, K_T=5120, KBLK=0`): 1 TG covers ALL 384 cols (NSG=12), reading `x` ONCE.
//   - Compressor (`N_T=1024, BN_T=512|1024, K_T=5120, KBLK=1`): 1-2 TGs cover ALL 1024 cols (4x-8x less `x` reads).
//   - Zero SMEM, zero threadgroup barriers, static `extents<int, 32, BM_T>` on interior tiles.
//   - Fixed SK=32 `multiply_accumulate` loop: KBLK=0 matches MLX regular NAX 0-ULP; KBLK=1 (`BK=256` blocked sum)
//     matches `mlx_gemm_nt.metal` `kBlocked=true` 0-ULP.
// Template ints: BM_T (32 or 64), N_T, BN_T (multiple of 32, divides N_T), K_T (multiple of 32; 256 if KBLK=1), KBLK (0 or 1).

const int M = a_shape[0];
const int m0 = int(threadgroup_position_in_grid.x) * BM_T;
if (m0 >= M) return;

const int sg = int(simdgroup_index_in_threadgroup);
const int n0 = int(threadgroup_position_in_grid.y) * BN_T + sg * 32;
if (n0 >= N_T) return;

const int m_len = min(BM_T, M - m0);

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM_T,
    32,
    32,
    false,
    true,
    false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

const device bfloat16_t* a_base = a + size_t(m0) * size_t(K_T);
const device bfloat16_t* b_base = b + size_t(n0) * size_t(K_T);
device float* y_base = y + size_t(m0) * size_t(N_T) + size_t(n0);

if (m_len == BM_T) {
  using a_ext = extents<int, 32, BM_T>;
  using b_ext = extents<int, 32, 32>;
  using c_ext = extents<int, 32, BM_T>;
  using a_t = tensor<device bfloat16_t, a_ext, tensor_inline>;
  using b_t = tensor<device bfloat16_t, b_ext, tensor_inline>;
  using c_t = tensor<device float, c_ext, tensor_inline>;

  a_t tA0((device bfloat16_t*)a_base, a_ext(), array<int, 2>({1, K_T}));
  b_t tB0((device bfloat16_t*)b_base, b_ext(), array<int, 2>({1, K_T}));
  auto ct = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0, cap = ushort(ct.get_capacity()); i < cap; ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }

  if constexpr (KBLK != 0) {
    auto blk = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
    for (int k0 = 0; k0 < K_T; k0 += 256) {
#pragma clang loop unroll(full)
      for (ushort i = 0, cap = ushort(blk.get_capacity()); i < cap; ++i) {
        if (blk.is_valid_element(i)) blk[i] = 0.0f;
      }
      for (int dk = 0; dk < 256; dk += 32) {
        a_t tA((device bfloat16_t*)(a_base + size_t(k0 + dk)), a_ext(), array<int, 2>({1, K_T}));
        b_t tB((device bfloat16_t*)(b_base + size_t(k0 + dk)), b_ext(), array<int, 2>({1, K_T}));
        op.run(tA, tB, blk);
      }
#pragma clang loop unroll(full)
      for (ushort i = 0, cap = ushort(ct.get_capacity()); i < cap; ++i) {
        if (ct.is_valid_element(i)) ct[i] += blk[i];
      }
    }
  } else {
    for (int k = 0; k < K_T; k += 32) {
      a_t tA((device bfloat16_t*)(a_base + size_t(k)), a_ext(), array<int, 2>({1, K_T}));
      b_t tB((device bfloat16_t*)(b_base + size_t(k)), b_ext(), array<int, 2>({1, K_T}));
      op.run(tA, tB, ct);
    }
  }

  c_t tC(y_base, c_ext(), array<int, 2>({1, N_T}));
  ct.store(tC);
} else {
  using a_t = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>;
  using b_ext = extents<int, 32, 32>;
  using b_t = tensor<device bfloat16_t, b_ext, tensor_inline>;
  using c_t = tensor<device float, dextents<int32_t, 2>, tensor_inline>;

  a_t tA0((device bfloat16_t*)a_base, dextents<int32_t, 2>(32, m_len), array<int32_t, 2>({1, K_T}));
  b_t tB0((device bfloat16_t*)b_base, b_ext(), array<int, 2>({1, K_T}));
  auto ct = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
#pragma clang loop unroll(full)
  for (ushort i = 0, cap = ushort(ct.get_capacity()); i < cap; ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }

  if constexpr (KBLK != 0) {
    auto blk = op.template get_destination_cooperative_tensor<a_t, b_t, float>();
    for (int k0 = 0; k0 < K_T; k0 += 256) {
#pragma clang loop unroll(full)
      for (ushort i = 0, cap = ushort(blk.get_capacity()); i < cap; ++i) {
        if (blk.is_valid_element(i)) blk[i] = 0.0f;
      }
      for (int dk = 0; dk < 256; dk += 32) {
        a_t tA((device bfloat16_t*)(a_base + size_t(k0 + dk)), dextents<int32_t, 2>(32, m_len), array<int32_t, 2>({1, K_T}));
        b_t tB((device bfloat16_t*)(b_base + size_t(k0 + dk)), b_ext(), array<int, 2>({1, K_T}));
        op.run(tA, tB, blk);
      }
#pragma clang loop unroll(full)
      for (ushort i = 0, cap = ushort(ct.get_capacity()); i < cap; ++i) {
        if (ct.is_valid_element(i)) ct[i] += blk[i];
      }
    }
  } else {
    for (int k = 0; k < K_T; k += 32) {
      a_t tA((device bfloat16_t*)(a_base + size_t(k)), dextents<int32_t, 2>(32, m_len), array<int32_t, 2>({1, K_T}));
      b_t tB((device bfloat16_t*)(b_base + size_t(k)), b_ext(), array<int, 2>({1, K_T}));
      op.run(tA, tB, ct);
    }
  }

  c_t tC(y_base, dextents<int32_t, 2>(32, m_len), array<int32_t, 2>({1, N_T}));
  ct.store(tC);
}
