// A link of a timed chain that multiplies: the matrix unit work of expert.metal alone, for ROWS rows. A simdgroup takes 32 outputs over one of
// PARTS parts of their K inputs; it reads its own 4-bit codes, or those of the first TILES tiles again.
constexpr int GS = 64, KG = K / GS;
const uint sg = simdgroup_index_in_threadgroup;
const uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + sg;
const uint mine = item / PARTS % TILES, part = item % PARTS;
threadgroup bfloat rows_all[2 * ROWS * GS];
threadgroup bfloat* rows = rows_all + sg * (ROWS * GS);
for (uint i = thread_index_in_simdgroup; i < uint(ROWS * GS); i += 32) rows[i] = bfloat(float(i % 7));
simdgroup_barrier(mem_flags::mem_threadgroup);
constexpr auto desc = matmul2d_descriptor(ROWS, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, ROWS));
tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> codes((device uchar*)words + size_t(mine) * (16 * K), dextents<int32_t, 2>(K, 32));
float C[ROWS];
for (int e = 0; e < ROWS; ++e) C[e] = 0.0f;
for (int k = part * KG / PARTS; k < int((part + 1) * KG / PARTS); ++k) {
  auto b = codes.slice(k * GS, 0);
  auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  op.run(a, b, P);
  for (int e = 0; e < ROWS; ++e) C[e] += P[e];
}
float sum = 0.0f;
for (int e = 0; e < ROWS; ++e) sum += C[e];
sum = simd_sum(sum);
if (thread_index_in_simdgroup == 0) out[item] = sum;
