// attn_window: attn_read.metal's prompt form over a window, for ROWS neighbouring rows of one user (1, 2 or 4) and 16 of their heads a threadgroup, so
// that 16 ROWS queries share a load of the keys. Row i + 1 stands one token after row i: the threadgroup walks the rows' joined run of keys
// once, and a key outside a row's own window weighs nothing in it. Only the timing program and a test launch it.
// The work is spread as for one row: a simdgroup scores 32 keys of one row and owns four 16 x 32 parts of the sums, of all rows.
// q, meta, pacc, pm and pl are attn_read's for one split; the rows of a user's ring are `cap`.
constexpr int LAT = 512, WIDE = 576, BK = 128;
constexpr float SCALE = 0.0625f;
constexpr int PSG = 4 * ROWS, NPQ = 4 / ROWS;
static_assert(ROWS == 1 || ROWS == 2 || ROWS == 4, "four parts of the sums a simdgroup");

const int head0 = int(threadgroup_position_in_grid.x) * 16, q0 = int(threadgroup_position_in_grid.y) * ROWS;
const int H = q_shape[1], held = metal::min(q_shape[0] - q0, int(ROWS));
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int mine = int(sg) >> 2, quarter = int(sg) & 3;

const int first = meta[8 * q0 + 1], cap = meta[8 * q0 + 3];
// The own row's keys within the joined run; none for a row past the call's.
int from = 0, to = 0, keys = 0;
for (int j = 0; j < held; ++j) {
  const int a = (meta[8 * (q0 + j) + 1] - first + cap) % cap, z = a + meta[8 * (q0 + j) + 2];
  if (j == mine) {
    from = a;
    to = z;
  }
  keys = metal::max(keys, z);
}

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u;
threadgroup float red_max[ROWS][4][16];
threadgroup float red_sum[ROWS][4][16];
threadgroup half weights[ROWS][BK / 16][32 * 8];
// Key t of the joined run.
auto krow = [&](int t) -> const device bfloat* {
  const int s = first + t;
  return kv + size_t(s < cap ? s : s - cap) * WIDE;
};

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, execution_simdgroup> pv_op;
auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto sc = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto vb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
// Part p is row p / NPQ's, its columns 32 (sg NPQ + p % NPQ) on.
auto o0 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o1 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o2 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
auto o3 = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(vb)>, float>();
for (short e = 0; e < 16; ++e) {
  o0[e] = 0.0f;
  o1[e] = 0.0f;
  o2[e] = 0.0f;
  o3[e] = 0.0f;
}

const device bfloat* qr0 = q + (size_t(q0 + (mine < held ? mine : 0)) * H + head0 + fm) * WIDE + fn;
const device bfloat* qr1 = qr0 + 8 * WIDE;
float top[ROWS][2], total[2] = {0.0f, 0.0f};
for (short p = 0; p < ROWS; ++p) top[p][0] = top[p][1] = -INFINITY;
for (int t_lo = 0; t_lo < keys; t_lo += BK) {
  const int tile_keys = metal::min(keys - t_lo, int(BK)), at = t_lo + quarter * 32;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Scores of the own row: 16 heads x 32 keys.
  for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
  bool ok[2][4];
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) {
      const int t = at + tn * 16 + fn + j;
      ok[tn][j] = t >= from && t < to;
    }
  if (at < to && at + 32 > from) {
    const device bfloat* kr[2][2];
    for (short tn = 0; tn < 2; ++tn)
      for (short i = 0; i < 2; ++i) kr[tn][i] = krow(metal::min(at + tn * 16 + fm + i * 8, keys - 1)) + fn;
    _Pragma("clang loop unroll_count(4)")
    for (short kk = 0; kk < WIDE; kk += 16) {
      for (short j = 0; j < 4; ++j) {
        qa[j] = qr0[kk + j];
        qa[4 + j] = qr1[kk + j];
      }
      for (short tn = 0; tn < 2; ++tn)
        for (short i = 0; i < 2; ++i)
          for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
      qk_op.run(qa, kb, sc);
    }
  }
  for (short i = 0; i < 2; ++i) {
    float m = -INFINITY;
    for (short tn = 0; tn < 2; ++tn)
      for (short j = 0; j < 4; ++j) m = ok[tn][j] ? metal::max(m, float(sc[tn * 8 + i * 4 + j])) : m;
    m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
    m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
    if (row_writer) red_max[mine][quarter][fm + 8 * i] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Every row's largest score so far, and by how much it shrinks the sums so far; then the weights of the own row's keys.
  float shrink[ROWS][2], rs[2] = {0.0f, 0.0f};
  for (short p = 0; p < ROWS; ++p)
    for (short i = 0; i < 2; ++i) {
      const int r = fm + i * 8;
      const float m = metal::max(metal::max(red_max[p][0][r], red_max[p][1][r]), metal::max(red_max[p][2][r], red_max[p][3][r])) * SCALE;
      shrink[p][i] = m > top[p][i] ? metal::precise::exp(top[p][i] - m) : 1.0f;
      top[p][i] = metal::max(top[p][i], m);
    }
  for (short tn = 0; tn < 2; ++tn) {
    vec<half, 8> w;
    for (short i = 0; i < 2; ++i)
      for (short j = 0; j < 4; ++j) {
        const float e = ok[tn][j] ? metal::fast::exp(float(sc[tn * 8 + i * 4 + j]) * SCALE - top[mine][i]) : 0.0f;
        w[i * 4 + j] = half(e);
        rs[i] += e;
      }
    *(threadgroup vec<half, 8>*)(&weights[mine][quarter * 2 + tn][lane * 8]) = w;
  }
  for (short i = 0; i < 2; ++i) {
    rs[i] += simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    if (row_writer) red_sum[mine][quarter][fm + 8 * i] = rs[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The weighted sums of this simdgroup's columns, in every row.
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    total[i] = total[i] * shrink[mine][i] + (((red_sum[mine][0][r] + red_sum[mine][1][r]) + red_sum[mine][2][r]) + red_sum[mine][3][r]);
  }
  for (short e = 0; e < 16; ++e) {
    const short i = (e >> 2) & 1;
    o0[e] *= shrink[0][i];
    o1[e] *= shrink[1 / NPQ][i];
    o2[e] *= shrink[2 / NPQ][i];
    o3[e] *= shrink[3 / NPQ][i];
  }
  for (short ks = 0; ks < (tile_keys + 15) / 16; ++ks) {
    vec<half, 8> w[ROWS];
    for (short p = 0; p < ROWS; ++p) w[p] = *(const threadgroup vec<half, 8>*)(&weights[p][ks][lane * 8]);
    const device bfloat* v0 = krow(metal::min(t_lo + ks * 16 + fm, keys - 1)) + sg * (32 * NPQ) + fn;
    const device bfloat* v1 = krow(metal::min(t_lo + ks * 16 + fm + 8, keys - 1)) + sg * (32 * NPQ) + fn;
    _Pragma("clang loop unroll(full)")
    for (short np = 0; np < NPQ; ++np) {
      // One load of the keys for all rows.
      for (short tn = 0; tn < 2; ++tn)
        for (short j = 0; j < 4; ++j) {
          vb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
          vb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
        }
      _Pragma("clang loop unroll(full)")
      for (short p = 0; p < ROWS; ++p) {
        for (short e = 0; e < 8; ++e) pa[e] = w[p][e];
        const short part = p * NPQ + np;
        if (part == 0) pv_op.run(pa, vb, o0);
        else if (part == 1) pv_op.run(pa, vb, o1);
        else if (part == 2) pv_op.run(pa, vb, o2);
        else pv_op.run(pa, vb, o3);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read the tile's weights
}
for (short i = 0; i < 2; ++i)
  for (short p = 0; p < ROWS; ++p) {
    if (p >= held) break;
    const size_t at = size_t(q0 + p) * H + head0 + fm + i * 8;
    device bfloat* y = pacc + at * LAT + sg * (32 * NPQ) + fn;
    for (short np = 0; np < NPQ; ++np)
      for (short tn = 0; tn < 2; ++tn)
        for (short j = 0; j < 4; ++j) {
          const short e = tn * 8 + i * 4 + j, part = p * NPQ + np;
          y[np * 32 + tn * 16 + j] = bfloat(part == 0 ? float(o0[e]) : part == 1 ? float(o1[e]) : part == 2 ? float(o2[e]) : float(o3[e]));
        }
    if (p == mine && quarter == 0 && row_writer) {
      pm[at] = top[p][i];
      pl[at] = total[i];
    }
  }
