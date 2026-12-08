// Fused NAX bfloat16 split-input gate_down batched GEMM (NO_BOTH path):
// Computes Y [J, S, RANK] bf16 = inv0 * (A[j] @ W0^T) + inv1 * (B[j] @ W1^T)
// where W has shape [4, RANK, 2*D], W0 = W[FROM+j, :, 0..D-1], W1 = W[FROM+j, :, D..2*D-1],
// INV has shape [J, S, 2] float (inv0, inv1).
// Eliminates materializing and reading/writing BOTH [J, S, 2*D] (~21.5 GB on 22K prefill).
// Template args: D, RANK, FROM, BM, BN, NSG.
// Grid: ((RANK / BN) * 32 * NSG, ceil(S / BM), J), Threadgroup: (32 * NSG, 1, 1).

using namespace mpp::tensor_ops;

constexpr int NT = 32 * NSG;
static_assert(BM > 0 && BN % 16 == 0 && RANK % BN == 0 && (D % 4) == 0, "gate_down_nax_split geometry");

const uint tid = thread_position_in_threadgroup.x;
const int S = A_shape[1];
const int c0 = int(threadgroup_position_in_grid.x) * BN;
const int r0 = int(threadgroup_position_in_grid.y) * BM;
const int j = int(threadgroup_position_in_grid.z);
const int tile_rows = min(BM, S - r0);
if (tile_rows <= 0) return;

const size_t row_off = (size_t(j) * size_t(S) + size_t(r0)) * size_t(D);
const size_t w_base = (size_t(FROM + j) * size_t(RANK) + size_t(c0)) * size_t(2 * D);

tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
    (device bfloat*)A + row_off,
    dextents<int32_t, 2>(D, tile_rows),
    array<int32_t, 2>({1, D}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
    (device bfloat*)B + row_off,
    dextents<int32_t, 2>(D, tile_rows),
    array<int32_t, 2>({1, D}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW0(
    (device bfloat*)W + w_base,
    dextents<int32_t, 2>(D, BN),
    array<int32_t, 2>({1, 2 * D}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tW1(
    (device bfloat*)W + w_base + size_t(D),
    dextents<int32_t, 2>(D, BN),
    array<int32_t, 2>({1, 2 * D}));

constexpr auto desc = matmul2d_descriptor(
    BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cT0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW0), float>();
auto cT1 = op.template get_destination_cooperative_tensor<decltype(tB), decltype(tW1), float>();
op.run(tA, tW0, cT0);
op.run(tB, tW1, cT1);

threadgroup float inv0[BM];
threadgroup float inv1[BM];
for (int r = int(tid); r < tile_rows; r += NT) {
    const size_t base = (size_t(j) * size_t(S) + size_t(r0 + r)) * 2u;
    inv0[r] = float(INV[base]);
    inv1[r] = float(INV[base + 1u]);
}

threadgroup bfloat stg[BM * (BN + 8)] __attribute__((aligned(16)));
threadgroup_barrier(mem_flags::mem_threadgroup);
TNX_FOR_HELD(cT0, i, row_i, col_i) {
    if (row_i < tile_rows) {
        stg[row_i * (BN + 8) + col_i] = bfloat(cT0[i] * inv0[row_i] + cT1[i] * inv1[row_i]);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int e = int(tid); e < tile_rows * (BN / 4); e += NT) {
    const int lr = e / (BN / 4);
    const int lc = (e % (BN / 4)) * 4;
    *(device vec<bfloat, 4>*)(Y + ((size_t(j) * size_t(S) + size_t(r0 + lr)) * size_t(RANK) + size_t(c0 + lc))) =
        *(const threadgroup vec<bfloat, 4>*)(stg + lr * (BN + 8) + lc);
}
