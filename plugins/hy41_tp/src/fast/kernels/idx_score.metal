// idx_score: each row's score of every group before its own, sum_h w[r, h] relu(q[r, h] . key_g) over 16 heads of 128 numbers. A group's
// key is the index row of its last token. q's last 64 numbers a head are rotated here by `rot`, a row's 32 cosines and then its 32 sines.
// `scores` [R, n] holds nothing from a row's own group on. The factor all heads share is left out.
// meta, 8 ints a row: {user, .., .., groups before the row's own, n, ..}. A threadgroup is a simdgroup: ROWS rows of one user (1, or 4 of a
// prompt, which read each key once for all four) and every so many-th tile of 32 groups.
// copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_attn.metal at 60ae12c3, its scores; edits: 16 heads weighed and added up, several users.
constexpr int HEADS = 16, DIM = 128, ROT = 64, GROUP = 4, STEPS = DIM / 16;
static_assert(ROWS == 1 || ROWS == 4, "one or four rows");
const uint lane = thread_index_in_simdgroup;
const int row0 = int(threadgroup_position_in_grid.x) * ROWS, R = q_shape[0];
const int user = meta[8 * row0], n = meta[8 * row0 + 4];
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
auto a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
auto c2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
auto c3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();

// This lane's part of the queries: heads fm and fm + 8, four numbers of every sixteen. Rows past the call's have no groups.
bfloat mine[ROWS][STEPS][8];
float weight[ROWS][2];
int groups[ROWS], most = 0;
for (int r = 0; r < ROWS; ++r) {
  const int row = metal::min(row0 + r, R - 1);
  groups[r] = row0 + r < R ? meta[8 * row + 3] : 0;
  most = metal::max(most, groups[r]);
  for (int i = 0; i < 2; ++i) {
    const int h = fm + 8 * i;
    weight[r][i] = float(w[row * HEADS + h]);
    for (int s = 0; s < STEPS; ++s) {
      const int d = 16 * s + fn;
      const device bfloat* x = q + (size_t(row) * HEADS + h) * DIM + d;
      for (int j = 0; j < 4; j += 2) {
        float x0 = float(x[j]), x1 = float(x[j + 1]);
        if (d >= DIM - ROT) {
          const int p = (d - (DIM - ROT) + j) / 2;
          const float cs = rot[row * ROT + p], sn = rot[row * ROT + ROT / 2 + p], y0 = x0 * cs - x1 * sn;
          x1 = x1 * cs + x0 * sn;
          x0 = y0;
        }
        mine[r][s][4 * i + j] = bfloat(x0);
        mine[r][s][4 * i + j + 1] = bfloat(x1);
      }
    }
  }
}
for (int g0 = int(threadgroup_position_in_grid.y) * 32; g0 < most; g0 += int(threadgroups_per_grid.y) * 32) {
  const device bfloat* key[4];
  for (int t = 0; t < 4; ++t) key[t] = kv + (size_t(metal::min(g0 + 8 * t + fm, most - 1)) * GROUP + GROUP - 1) * DIM + fn;
  for (short e = 0; e < 16; ++e) {
    c0[e] = 0.0f;
    if constexpr (ROWS > 1) {
      c1[e] = 0.0f;
      c2[e] = 0.0f;
      c3[e] = 0.0f;
    }
  }
  for (int s = 0; s < STEPS; ++s) {
    for (short t = 0; t < 4; ++t)
      for (short j = 0; j < 4; ++j) b[4 * t + j] = key[t][16 * s + j];
    _Pragma("clang loop unroll(full)")
    for (short r = 0; r < ROWS; ++r) {
      for (short e = 0; e < 8; ++e) a[e] = mine[r][s][e];
      if (r == 0) op.run(a, b, c0);
      else if (r == 1) op.run(a, b, c1);
      else if (r == 2) op.run(a, b, c2);
      else op.run(a, b, c3);
    }
  }
  _Pragma("clang loop unroll(full)")
  for (short r = 0; r < ROWS; ++r) {
    // Elements 8 t + 4 i + j: head fm + 8 i, group g0 + 16 t + fn + j. The lanes that share fn hold the other heads.
    for (short t = 0; t < 2; ++t) {
      float4 sum = 0.0f;
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) {
          const short e = 8 * t + 4 * i + j;
          const float v = r == 0 ? float(c0[e]) : r == 1 ? float(c1[e]) : r == 2 ? float(c2[e]) : float(c3[e]);
          sum[j] += metal::max(v, 0.0f) * weight[r][i];
        }
      sum += simd_shuffle_xor(sum, ushort(2));
      sum += simd_shuffle_xor(sum, ushort(4));
      sum += simd_shuffle_xor(sum, ushort(16));
      if (fm == 0)
        for (short j = 0; j < 4; ++j)
          if (g0 + 16 * t + fn + j < groups[r]) scores[size_t(row0 + r) * n + g0 + 16 * t + fn + j] = sum[j];
    }
  }
}
