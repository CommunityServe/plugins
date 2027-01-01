#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// 32 inputs of up to M rows against 32 weight rows, both read by the matrix unit itself. Element i of a lane: row fm + 8 h, column
// fn + 16 ((i / 8) % 2) + i % 4.
template <int M>
inline void router_dot(const device bfloat* x, const device bfloat* w, int k, int live, thread float* c) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(M, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  using ext = metal::dextents<int, 2>;
  const metal::array<int, 2> strides{1, k};
  // The last live row bounds the slice.
  tensor<device bfloat, ext, tensor_inline> a((device bfloat*)x, ext(32, live), strides);
  tensor<device bfloat, ext, tensor_inline> b((device bfloat*)w, ext(32, 32), strides);
  auto as = a.template slice<32, M>(0, 0);
  auto bs = b.template slice<32, 32>(0, 0);
  auto d = op.template get_destination_cooperative_tensor<decltype(as), decltype(bs), float>();
#pragma unroll
  for (short i = 0; i < M; ++i) d[i] = 0.0f;
  op.run(as, bs, d);
#pragma unroll
  for (short i = 0; i < M; ++i) c[i] = d[i];
}
