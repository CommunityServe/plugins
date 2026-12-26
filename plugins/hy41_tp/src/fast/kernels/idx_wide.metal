// idx_wide: idx_score's words for a prompt of one user. A threadgroup is 8 simdgroups of 4 rows, which read each key once for all 32 into
// threadgroup memory, and RUN neighbouring tiles of 32 groups. A product takes two rows' heads and all 128 numbers. `q` [R or R + 1, 16 * 128] is
// rotated already (idx_turn). The rows' positions rise, so the last of the 32 has the most groups. `n` (meta[4]) is the length of a row of
// `scores`: it may be longer than the groups; nothing is written from a row's own group on, and no key is read from the last row's own on.
constexpr int HEADS = 16, DIM = 128, GROUP = 4, RUN = 8, ROWS = 4, SGS = 8;
const uint lane = thread_index_in_simdgroup;
const int tid = int(thread_index_in_threadgroup), R = meta_shape[0];
const int top0 = int(threadgroup_position_in_grid.x) * SGS * ROWS, row0 = top0 + int(simdgroup_index_in_threadgroup) * ROWS;
const int n = meta[4], most = meta[8 * (metal::min(top0 + SGS * ROWS, R) - 1) + 3];
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
int g0 = int(threadgroup_position_in_grid.y) * RUN * 32;
const int stop = metal::min(most, g0 + RUN * 32);
if (g0 >= stop) return;

float weight[ROWS][2];
int groups[ROWS];
for (int r = 0; r < ROWS; ++r) {
  const int row = metal::min(row0 + r, R - 1);
  groups[r] = row0 + r < R ? meta[8 * row + 3] : 0;
  for (int i = 0; i < 2; ++i) weight[r][i] = float(w[row * HEADS + fm + 8 * i]);
}

// The tile in use and the next one: a thread carries 16 numbers of one key.
alignas(16) threadgroup bfloat kt[2][32 * DIM];
const int slot = tid >> 3, part = (tid & 7) * 16;
uint4 k0 = uint4(0u), k1 = uint4(0u);
if (g0 + slot < most) {
  const device uint4* src = (const device uint4*)(kv + (size_t(g0 + slot) * GROUP + GROUP - 1) * DIM + part);
  k0 = src[0];
  k1 = src[1];
}
((threadgroup uint4*)(kt[0] + slot * DIM + part))[0] = k0;
((threadgroup uint4*)(kt[0] + slot * DIM + part))[1] = k1;
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int buf = 0; g0 < stop; g0 += 32, buf ^= 1) {
  const bool more = g0 + 32 < stop;
  if (more) {
    k0 = uint4(0u);
    k1 = uint4(0u);
    if (g0 + 32 + slot < most) {
      const device uint4* src = (const device uint4*)(kv + (size_t(g0 + 32 + slot) * GROUP + GROUP - 1) * DIM + part);
      k0 = src[0];
      k1 = src[1];
    }
  }
  float part_of[ROWS][16];
  {
    using ext_t = metal::dextents<int, 2>;
    using str_t = metal::array<int, 2>;
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup bfloat, ext_t, metal::tensor_inline> keys(kt[buf], ext_t(128, 32), str_t{1, 128});
    auto k = keys.template slice<128, 32>(0, 0);
    _Pragma("clang loop unroll(full)")
    for (short p = 0; p < ROWS / 2; ++p) {
      const int row = row0 + 2 * p;
      if (row >= R) break;
      tensor<device bfloat, ext_t, metal::tensor_inline> two((device bfloat*)(q + size_t(row) * HEADS * DIM), ext_t(128, 32), str_t{1, 128});
      auto x = two.template slice<128, 32>(0, 0);
      auto c = op.template get_destination_cooperative_tensor<decltype(x), decltype(k), float>();
      op.run(x, k, c);
      for (short e = 0; e < 16; ++e) {
        part_of[2 * p][e] = c[e];
        part_of[2 * p + 1][e] = c[16 + e];
      }
    }
  }
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < ROWS; ++r) {
    for (short t = 0; t < 2; ++t) {
      float4 sum = 0.0f;
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) sum[j] += metal::max(part_of[r][8 * t + 4 * i + j], 0.0f) * weight[r][i];
      sum += simd_shuffle_xor(sum, ushort(2));
      sum += simd_shuffle_xor(sum, ushort(4));
      sum += simd_shuffle_xor(sum, ushort(16));
      if (fm == 0)
        for (short j = 0; j < 4; ++j)
          if (g0 + 16 * t + fn + j < groups[r]) scores[size_t(row0 + r) * n + g0 + 16 * t + fn + j] = sum[j];
    }
  }
  if (more) {
    ((threadgroup uint4*)(kt[buf ^ 1] + slot * DIM + part))[0] = k0;
    ((threadgroup uint4*)(kt[buf ^ 1] + slot * DIM + part))[1] = k1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
