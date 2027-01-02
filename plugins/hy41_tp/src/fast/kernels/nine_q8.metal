// 9 to 16 rows. A group writes COLS outputs of all rows. One SIMD group
// per K slice, accumulating the same affine 64-input steps as lane_qmm.
// The released matrix's scales and biases stay in their ordinary order.
const int lane = int(thread_index_in_simdgroup);
const int sg = int(simdgroup_index_in_threadgroup);
const int R = x_shape[0], K = x_shape[1], N = w_shape[0];
const int n0 = int(threadgroup_position_in_grid.x) * COLS;
const int groups = K / 64;
constexpr int count = 16 * COLS / 32;
constexpr auto desc = matmul2d_descriptor(16, COLS, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> left((device bfloat*)x, dextents<int32_t, 2>(K, R));
tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> right((device uint8_t*)w, dextents<int32_t, 2>(K, N));
auto aa = left.slice(0, 0);
auto bb = right.slice(0, 0);
auto map0 = op.template get_destination_cooperative_tensor<decltype(aa), decltype(bb), float>();
int row[count], col[count];
#pragma clang loop unroll(full)
for (int i = 0; i < count; ++i) {
    auto coord = map0.get_multidimensional_index(i);
    col[i] = n0 + coord[0];
    row[i] = coord[1];
}
const int xr = lane / 2, half_row = lane & 1;
const device bfloat* xp = x + (xr < R ? xr : 0) * K + half_row * 32;
float acc[count] = {};
for (int g = sg * groups / SLICES; g < (sg + 1) * groups / SLICES; ++g) {
    auto a = left.slice(g * 64, 0);
    auto b = right.slice(g * 64, n0);
    auto dotp = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, dotp);
    float sum = 0.0f;
    if (xr < R) for (int j = 0; j < 32; ++j) sum += float(xp[g * 64 + j]);
    sum += simd_shuffle_xor(sum, ushort(1));
    #pragma clang loop unroll(full)
    for (int i = 0; i < count; ++i) {
        const int at = col[i] * groups + g;
        const float xs = simd_shuffle(sum, ushort(2 * row[i]));
        acc[i] = fma(float(scales[at]), dotp[i], fma(float(biases[at]), xs, acc[i]));
    }
}
threadgroup float part[(SLICES - 1) * count * 32];
if (sg > 0) for (int i = 0; i < count; ++i) part[((sg - 1) * count + i) * 32 + lane] = acc[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg != 0) return;
for (int j = 0; j < SLICES - 1; ++j)
    for (int i = 0; i < count; ++i) acc[i] += part[(j * count + i) * 32 + lane];
for (int i = 0; i < count; ++i)
    if (row[i] < R) y[row[i] * N + col[i]] = bfloat(acc[i]);
