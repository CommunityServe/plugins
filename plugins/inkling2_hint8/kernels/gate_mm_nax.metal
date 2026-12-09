// Fused NAX bfloat16->YT message-gate kernel (`gateAt` past `packed_rows` on NAX):
// Computes Y [J, S, D] YT = (1 - precise::tanh(ST @ F^T)) * A + precise::tanh(ST @ G^T) * MS
// using `mpp::tensor_ops::matmul2d` over ST [J, S, RANK] bf16 and F/G [J, D, RANK] bf16
// without materializing intermediate [J, S, D] projection tensors.
// Template args: YT, AT, D, RANK, BM, BN, NSG.
// Grid: ((D / BN) * 32 * NSG, ceil(S / BM), J), Threadgroup: (32 * NSG, 1, 1).

using namespace mpp::tensor_ops;

constexpr int NT = 32 * NSG;
constexpr int ER = (sizeof(YT) == 2 && BM == 64) ? 32 : 16;
constexpr int STRIDE = BN + 4;
static_assert(BM % ER == 0 && BN % 16 == 0 && D % BN == 0, "gate_mm_nax geometry");

const uint tid = thread_position_in_threadgroup.x;
const int S = ST_shape[1];
const int c0 = int(threadgroup_position_in_grid.x) * BN;
const int r0 = int(threadgroup_position_in_grid.y) * BM;
const int j = int(threadgroup_position_in_grid.z);
const int tile_rows = min(BM, S - r0);
if (tile_rows <= 0) return;

tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tST(
    (device bfloat*)ST + (size_t(j) * size_t(S) + size_t(r0)) * size_t(RANK),
    dextents<int32_t, 2>(RANK, tile_rows),
    array<int32_t, 2>({1, RANK}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tF(
    (device bfloat*)F + (size_t(j) * size_t(D) + size_t(c0)) * size_t(RANK),
    dextents<int32_t, 2>(RANK, BN),
    array<int32_t, 2>({1, RANK}));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tG(
    (device bfloat*)G + (size_t(j) * size_t(D) + size_t(c0)) * size_t(RANK),
    dextents<int32_t, 2>(RANK, BN),
    array<int32_t, 2>({1, RANK}));

constexpr auto desc = matmul2d_descriptor(
    BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
auto cF = op.template get_destination_cooperative_tensor<decltype(tST), decltype(tF), float>();
auto cG = op.template get_destination_cooperative_tensor<decltype(tST), decltype(tG), float>();
op.run(tST, tF, cF);
op.run(tST, tG, cG);

threadgroup YT sf[ER * STRIDE] __attribute__((aligned(16)));
threadgroup YT sg[ER * STRIDE] __attribute__((aligned(16)));
constexpr int VEC_PER_ROW = BN / 4;
constexpr int EPI_T = ER * VEC_PER_ROW;

for (int h = 0; h < BM / ER; ++h) {
    if (ER * h >= tile_rows) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TNX_FOR_HELD(cF, i, row_i, col_i) {
        const int r = row_i - ER * h;
        if (r >= 0 && r < ER) sf[r * STRIDE + col_i] = YT(cF[i]);
    }
    TNX_FOR_HELD(cG, i, row_i, col_i) {
        const int r = row_i - ER * h;
        if (r >= 0 && r < ER) sg[r * STRIDE + col_i] = YT(cG[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tid); e < EPI_T; e += NT) {
        const int lr = e / VEC_PER_ROW;
        const int lc = (e % VEC_PER_ROW) * 4;
        const int row = ER * h + lr;
        if (row < tile_rows) {
            const size_t off = (size_t(j) * size_t(S) + size_t(r0 + row)) * size_t(D) + size_t(c0 + lc);
            const float4 av = float4(*(const device vec<AT, 4>*)(A + off));
            const float4 mv = float4(*(const device vec<AT, 4>*)(MS + off));
            const float4 fv = float4(*(const threadgroup vec<YT, 4>*)(sf + lr * STRIDE + lc));
            const float4 gv = float4(*(const threadgroup vec<YT, 4>*)(sg + lr * STRIDE + lc));
            *(device vec<YT, 4>*)(Y + off) = vec<YT, 4>((float4(1.0f) - precise::tanh(fv)) * av + precise::tanh(gv) * mv);
        }
    }
}
