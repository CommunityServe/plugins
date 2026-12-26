// dec_int8_head: y [R, N] = x [R, K] w [N, K]^T, both int8, summed in int32 over all of K and scaled once. A simdgroup: 32 rows
// against 32 columns. The row tiles of a column block share a threadgroup, and so its weights' reads. The weights lie in tiles
// of 32 columns by 128 inputs, 4 KB each, so a tile is one run of memory.
const uint lane = thread_index_in_simdgroup;
const uint R = x_shape[0], n0 = threadgroup_position_in_grid.x * 32, r0 = simdgroup_index_in_threadgroup * 32;
if (r0 >= R) return;
const uint live = min(32u, R - r0);
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using ext = metal::dextents<int, 2>;
using operand = tensor<device int8_t, ext, tensor_inline>;
const metal::array<int, 2> xs{1, int(K)}, ws{1, 128};
device int8_t* xp = (device int8_t*)(x + size_t(r0) * K);
device int8_t* wp = (device int8_t*)(w + size_t(n0) * K);
using slice_t = decltype(operand(xp, ext(128, 32), xs).template slice<128, 32>(0, 0));
auto d = op.template get_destination_cooperative_tensor<slice_t, slice_t, int32_t>();
#pragma unroll
for (short i = 0; i < 32; ++i) d[i] = 0;
for (uint q = 0; q < uint(K) / 128; ++q) {
  // The last live row bounds the slice.
  operand a(xp + q * 128, ext(128, live), xs), b(wp + q * 4096, ext(128, 32), ws);
  auto as = a.template slice<128, 32>(0, 0);
  auto bs = b.template slice<128, 32>(0, 0);
  op.run(as, bs, d);
}
#pragma unroll
for (uint i = 0; i < 32; ++i) {
  const uint r = fm + 8 * (i / 16 * 2 + (i % 8) / 4), c = n0 + (i / 8) % 2 * 16 + fn + i % 4;
  if (r < live) y[size_t(r0 + r) * N + c] = half(float(d[i]) * (sx[r0 + r] * sw[c]));
}
