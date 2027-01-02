// absorb from the rows of kv_b that make keys, in BF16: out[r, h] = [q[r, h, 0:192] @ W_k[h], rope(q[r, h, 192:])]. The numbers carry their scale, so
// the query goes as it lies, in one piece, and one product takes the place of two. A threadgroup is ROWS rows of one head by NSG simdgroups of 32 of its
// 512 columns each. Rows past the call's read as zero, so a row's words depend neither on the rows beside it nor on ROWS.
// A head's rows begin APART rows behind those of the head before.
constexpr int KEY = 192, HEAD = 256, LAT = 512, ROT = 64, OUT = LAT + ROT;
const int R = q_shape[0], HQ = q_shape[1];
const int h = int(threadgroup_position_in_grid.y);
const int r0 = int(threadgroup_position_in_grid.z) * ROWS;
const int c0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * 32;
const int tid = int(thread_index_in_threadgroup);
threadgroup vec<bfloat, 4> piece[ROWS * KEY / 4];
for (int i = tid; i < ROWS * KEY / 4; i += 32 * NSG) {
  const int m = r0 + i / (KEY / 4);
  piece[i] = m < R ? ((const device vec<bfloat, 4>*)(q + size_t(m) * HQ + h * HEAD))[i % (KEY / 4)] : vec<bfloat, 4>(bfloat(0));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr auto desc = matmul2d_descriptor(ROWS, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> qt((threadgroup bfloat*)piece, dextents<int32_t, 2>(KEY, ROWS));
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> wt((device bfloat*)w + size_t(h) * APART * LAT + c0, dextents<int32_t, 2>(32, KEY), metal::array<int, 2>{1, LAT});
auto a0 = qt.template slice<64, ROWS>(0, 0);
auto b0 = wt.template slice<32, 64>(0, 0);
auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
float C[ROWS];
for (int e = 0; e < ROWS; ++e) C[e] = 0.0f;
for (int k = 0; k < KEY; k += 64) {
  auto a = qt.template slice<64, ROWS>(k, 0);
  auto b = wt.template slice<32, 64>(0, k);
  op.run(a, b, P);
  for (int e = 0; e < ROWS; ++e) C[e] += P[e];
}
const size_t stride = size_t(HQ / HEAD) * OUT;
for (int e = 0; e < ROWS; ++e) {
  auto ids = P.get_multidimensional_index(e);
  const int c = int(ids[0]), m = int(ids[1]);
  if (r0 + m < R) out[size_t(r0 + m) * stride + h * OUT + c0 + c] = bfloat(C[e]);
}
// The rotary channels, in one of the groups of these rows: `rot` holds a row's 32 cosines, then its 32 sines.
if (threadgroup_position_in_grid.x == 0) {
  for (int e = tid; e < ROWS * (ROT / 2); e += 32 * NSG) {
    const int m = r0 + e / (ROT / 2), p = e % (ROT / 2);
    if (m >= R) break;
    const device bfloat* x = q + (size_t(m) * HQ + h * HEAD + KEY + 2 * p);
    const float cs = rot[m * ROT + p], sn = rot[m * ROT + ROT / 2 + p];
    const float x0 = float(x[0]), x1 = float(x[1]);
    device bfloat* y = out + (size_t(m) * stride + h * OUT + LAT + 2 * p);
    y[0] = bfloat(x0 * cs - x1 * sn);
    y[1] = bfloat(x1 * cs + x0 * sn);
  }
}
