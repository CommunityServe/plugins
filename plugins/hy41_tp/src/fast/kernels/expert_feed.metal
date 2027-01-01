#include <metal_tensor>
// 32 inputs of 16 rows times 32 rows of an unpacked weight tile, PITCH numbers apart, added to `c0` and `c1`: one call with the inputs in the order that
// two calls of 16 have. The matrix unit reads the weight tile itself; that is faster than fragments of both sides.
namespace omlx_gqmm {
using Two = metal::dextents<int, 2>;
using Tile = tensor<threadgroup bfloat, Two, metal::tensor_inline>;
typedef metal::vec<float, 8> Sums;

// The rows as they lie in memory, K numbers apart.
template <int PITCH>
METAL_FUNC void fed_rows(thread Sums& c0, thread Sums& c1, const device bfloat* rows, const int K, const threadgroup bfloat* part) {
  constexpr auto how = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<how, metal::execution_simdgroup> op;
  tensor<device bfloat, Two, metal::tensor_inline> a_all((device bfloat*)rows, Two(32, 16), metal::array<int, 2>{1, K});
  Tile b_all((threadgroup bfloat*)part, Two(32, 32), metal::array<int, 2>{1, PITCH});
  auto a = a_all.template slice<32, 16>(0, 0);
  auto b = b_all.template slice<32, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c[i] = c0[i]; c[8 + i] = c1[i]; }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c0[i] = c[i]; c1[i] = c[8 + i]; }
}

// The rows as fragments of 16 inputs.
template <int PITCH>
METAL_FUNC void fed_tile(thread Sums& c0, thread Sums& c1, const thread metal::vec<bfloat, 8>& a0, const thread metal::vec<bfloat, 8>& a1, const threadgroup bfloat* part) {
  constexpr auto how = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<how, metal::execution_simdgroup> op;
  Tile b_all((threadgroup bfloat*)part, Two(32, 32), metal::array<int, 2>{1, PITCH});
  auto b = b_all.template slice<32, 32>(0, 0);
  auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, decltype(b), float>();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { a[i] = a0[i]; a[8 + i] = a1[i]; c[i] = c0[i]; c[8 + i] = c1[i]; }
  op.run(a, b, c);
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < 8; i++) { c0[i] = c[i]; c1[i] = c[8 + i]; }
}
} // namespace omlx_gqmm
