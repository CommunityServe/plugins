// dec_head16_thin: y [R, N] f32 = x [R, K] w [N, K]^T, both BF16, on the matrix units for a round's rows. MLX's own product for up to 64 rows
// (steel_gemm_thin_nax.h, MLX 0.33) with its f32 sums as they are; rounded to BF16 they are its words. A simdgroup: 32 rows against 32 columns. It keeps 64 inputs of its rows in registers and
// the unit reads the weights from memory. The PARTS simdgroups of a threadgroup take turns in the inputs and add up at the end. The threadgroups of one
// block of columns run together and share the weights' reads.
using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using operand = metal::tensor<device bfloat, ext, metal::tensor_inline>;
using held = metal::tensor<threadgroup float, ext, metal::tensor_inline>;
const int R = int(x_shape[0]), tiles = (R + 31) / 32, at = int(threadgroup_position_in_grid.x), part = int(simdgroup_index_in_threadgroup);
const int n0 = at / tiles * 32;
int r0 = at % tiles * 32;
// The last tile moves back over whole rows and writes some of its neighbour's again, the same sums.
if (r0 + 32 > R && R >= 32) r0 = R - 32;
const int live = min(32, R - r0);
device bfloat* xp = (device bfloat*)(x + size_t(r0) * K);
device bfloat* wp = (device bfloat*)(w + size_t(n0) * K);
operand a(xp, ext(K, live), strides{1, K}), b(wp, ext(K, 32), strides{1, K});
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 64, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using slice_t = decltype(a.template slice<64, 32>(0, 0));
auto sum = op.template get_destination_cooperative_tensor<slice_t, slice_t, float>();
#pragma unroll
for (uint16_t i = 0; i < sum.get_capacity(); ++i) sum[i] = 0.0f;
auto rows = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
constexpr int TURNS = K / 64 / PARTS;
for (int q = 0; q < TURNS; ++q) {
  // The simdgroups stay near each other in the inputs, so that they find the same weights in the cache.
  if ((q & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
  const int k = (q * PARTS + part) * 64;
  if (live == 32) {
    auto as = a.template slice<64, 32>(k, 0);
    rows.load(as);
    auto bs = b.template slice<64, 32>(k, 0);
    op.run(rows, bs, sum);
  } else {
    // The operands end with the last row, and the unit leaves out the rest.
    operand short_a(xp + k, ext(64, live), strides{1, K}), short_b(wp + k, ext(64, 32), strides{1, K});
    op.run(short_a, short_b, sum);
  }
}
threadgroup float side[PARTS > 1 ? (PARTS - 1) * 1024 : 1];
if (part > 0) {
  held mine(side + (part - 1) * 1024, ext(32, 32), strides{1, 32});
  sum.store(mine);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part > 0) return;
for (int g = 0; g < PARTS - 1; ++g) {
  held its(side + g * 1024, ext(32, 32), strides{1, 32});
  auto more = op.template get_destination_cooperative_tensor<slice_t, slice_t, float>();
  more.load(its);
#pragma unroll
  for (uint16_t i = 0; i < sum.get_capacity(); ++i) sum[i] += more[i];
}
metal::tensor<device float, ext, metal::tensor_inline> out((device float*)y + size_t(r0) * N + n0, ext(32, live), strides{1, N});
if (live == 32) {
  auto whole = out.template slice<32, 32>(0, 0);
  sum.store(whole);
} else {
  sum.store(out);
}
