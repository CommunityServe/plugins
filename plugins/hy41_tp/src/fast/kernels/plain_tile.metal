// dec_head16: y [R, N] f32 = x [R, K] w [N, K]^T, both BF16, on the matrix units: the pack's own head for the rows of a round. A simdgroup: 32 rows against
// 32 columns over a SPLIT-th of the inputs, 128 at a time. A threadgroup: one block of columns and TILES tiles of rows, which share the weights' reads.
// The sums run in f32 and leave as they are.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tile = sg / uint(SPLIT), part = sg % uint(SPLIT);
const uint blocks = uint(N) / 32, at = threadgroup_position_in_grid.x;
const uint R = x_shape[0], n0 = at % blocks * 32, r0 = (at / blocks * uint(TILES) + tile) * 32;
const uint live = r0 < R ? min(32u, R - r0) : 0u;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using ext = metal::dextents<int, 2>;
using operand = tensor<device bfloat, ext, tensor_inline>;
const metal::array<int, 2> strides{1, int(K)};
device bfloat* xp = (device bfloat*)(x + size_t(r0) * K);
device bfloat* wp = (device bfloat*)(w + size_t(n0) * K);
using slice_t = decltype(operand(xp, ext(128, 32), strides).template slice<128, 32>(0, 0));
auto d = op.template get_destination_cooperative_tensor<slice_t, slice_t, float>();
#pragma unroll
for (short i = 0; i < 32; ++i) d[i] = 0.0f;
constexpr uint TURNS = uint(K) / 128;
if (live != 0u)
  for (uint q = part * TURNS / uint(SPLIT); q < (part + 1) * TURNS / uint(SPLIT); ++q) {
    // The last live row bounds the slice.
    operand a(xp + q * 128, ext(128, live), strides), b(wp + q * 128, ext(128, 32), strides);
    auto as = a.template slice<128, 32>(0, 0);
    auto bs = b.template slice<128, 32>(0, 0);
    op.run(as, bs, d);
  }
float acc[32];
#pragma unroll
for (short i = 0; i < 32; ++i) acc[i] = d[i];
threadgroup float side[SPLIT > 1 ? TILES * (SPLIT - 1) * 1024 : 1];
if (SPLIT > 1) {
  if (part != 0)
#pragma unroll
    for (uint i = 0; i < 32; ++i) side[(tile * uint(SPLIT - 1) + part - 1) * 1024 + lane * 32 + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part != 0) return;
  for (uint p = 0; p + 1 < uint(SPLIT); ++p)
#pragma unroll
    for (uint i = 0; i < 32; ++i) acc[i] += side[(tile * uint(SPLIT - 1) + p) * 1024 + lane * 32 + i];
}
#pragma unroll
for (uint i = 0; i < 32; ++i) {
  const uint r = fm + 8 * (i / 16 * 2 + (i % 8) / 4);
  if (r < live) y[size_t(r0 + r) * N + n0 + (i / 8) % 2 * 16 + fn + i % 4] = acc[i];
}
