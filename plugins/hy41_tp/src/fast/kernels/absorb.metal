// absorb: each head's query moved to the space of the KV rows. out[r, h] = [q[r, h, 0:192] @ W_k[h], rope(q[r, h, 192:])],
// 512 latent numbers, then 64 rotated ones. W_k[h] is the first 192 of the head's 448 rows of kv_b, packed 8-bit with a
// (scale, bias) a group of 64 columns. The scale of a group belongs to the contracted side here, so it goes on q:
// sum_i q_i (s_i c_ij + b_i) = sum_i (q_i s_i) c_ij + sum_i q_i b_i. q_i s_i enters as two bf16 pieces: the codes are
// offset by their bias, and one piece's rounding would show in the difference.
// A threadgroup is 16 rows of one head and one column group; a simdgroup takes 32 of its columns. Rows past the call's
// read as zero, so a row's words do not depend on the rows beside it.
constexpr int KEY = 192, HEAD = 256, PER_HEAD = 448, LAT = 512, ROT = 64, OUT = LAT + ROT;
const int R = q_shape[0], HQ = q_shape[1];
const int g = int(threadgroup_position_in_grid.x), h = int(threadgroup_position_in_grid.y);
const int r0 = int(threadgroup_position_in_grid.z) * 16;
const int sg = int(simdgroup_index_in_threadgroup);
const int tid = int(thread_index_in_threadgroup);
#ifdef HY_BF16
// Only the head's 192 columns are needed. One piece, shared by both SIMD groups.
threadgroup bfloat piece[16 * KEY];
for (int i = tid; i < 16 * KEY / 4; i += 64) {
  const int m = r0 + i / (KEY / 4);
  const size_t j = size_t(m) * HQ + h * HEAD + (i % (KEY / 4)) * 4;
  ((threadgroup bfloat4*)piece)[i] = m < R ? ((const device bfloat4*)q)[j / 4] : bfloat4(bfloat(0));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#else
threadgroup bfloat piece[2 * 16 * KEY];
threadgroup float part[64];
threadgroup float shift[16];

// Four threads a row, 48 key channels each.
const int row = tid >> 2, i0 = (tid & 3) * (KEY / 4);
const bool live = r0 + row < R;
const device bfloat* qrow = q + (size_t(live ? r0 + row : 0) * HQ + h * HEAD);
float acc = 0.0f;
for (int i = i0; i < i0 + KEY / 4; ++i) {
  const size_t at = (size_t(h) * PER_HEAD + i) * (LAT / 64) + g;
  const float x = live ? float(qrow[i]) : 0.0f;
  const float v = x * float(s[at]);
  const bfloat hi = bfloat(v);
  piece[row * KEY + i] = hi;
  piece[(16 + row) * KEY + i] = bfloat(v - float(hi));
  acc = fma(x, float(b[at]), acc);
}
part[tid] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 16) shift[tid] = (part[4 * tid] + part[4 * tid + 1]) + (part[4 * tid + 2] + part[4 * tid + 3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

#endif
constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> hi_t(piece, dextents<int32_t, 2>(KEY, 16));
#ifdef HY_BF16
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> codes((device bfloat*)w + size_t(h) * PER_HEAD * LAT, dextents<int32_t, 2>(LAT, KEY));
#else
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> lo_t(piece + 16 * KEY, dextents<int32_t, 2>(KEY, 16));
tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> codes((device uint8_t*)w + size_t(h) * PER_HEAD * LAT, dextents<int32_t, 2>(LAT, KEY));
#endif
const int c0 = g * 64 + sg * 32;
auto a0 = hi_t.slice(0, 0);
auto b0 = codes.slice(c0, 0);
auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
float C[16];
for (int e = 0; e < 16; ++e) C[e] = 0.0f;
for (int k = 0; k < KEY; k += 64) {
  auto bk = codes.slice(c0, k);
  auto hk = hi_t.slice(k, 0);
  op.run(hk, bk, P);
  for (int e = 0; e < 16; ++e) C[e] += P[e];
#ifndef HY_BF16
  auto lk = lo_t.slice(k, 0);
  op.run(lk, bk, P);
  for (int e = 0; e < 16; ++e) C[e] += P[e];
#endif
}
const size_t stride = size_t(HQ / HEAD) * OUT;
for (int e = 0; e < 16; ++e) {
  auto ids = P.get_multidimensional_index(e);
  const int c = int(ids[0]), m = int(ids[1]);
#ifdef HY_BF16
  if (r0 + m < R) out[size_t(r0 + m) * stride + h * OUT + c0 + c] = bfloat(C[e]);
#else
  if (r0 + m < R) out[size_t(r0 + m) * stride + h * OUT + c0 + c] = bfloat(C[e] + shift[m]);
#endif
}

// The rotary channels, in one of the head's groups: `rot` holds a row's 32 cosines, then its 32 sines.
if (g == 0) {
  for (int e = tid; e < 16 * (ROT / 2); e += 64) {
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
