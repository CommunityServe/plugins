// attn_shared: attn_read's sums for rows of a user that read nearly the same keys, so that 4 rows x 16 heads share each load of one. A
// threadgroup is one tile of TILE keys (64 or 128) for them: a simdgroup for each 32 keys scores, all sixteen own 32 columns of the sums. A key
// that a row does not read weighs nothing in it, so the row's words depend on its tiles only, not on the rows beside it.
// meta, 16 ints for up to 4 rows: {user, the first one's row in the call, how many there are, key 0's place in the user's rows, their modulo, the
// first key that is in `own`, its row there, how many keys, 4 x a row's first key, 4 x the one after its last}; no row begins before the first
// one.
// own are KV rows that no cache holds yet; pacc, pm and pl are attn_read's, in BF16.
constexpr int LAT = 512, WIDE = 576, ROWS = 4, SCORERS = TILE / 32;
constexpr float SCALE = 0.0625f;

const int four = int(threadgroup_position_in_grid.y), sp = int(threadgroup_position_in_grid.z);
if (four >= meta_shape[0]) return;
const int head0 = int(threadgroup_position_in_grid.x) * 16;
const int H = q_shape[1], S = int(threadgroups_per_grid.z);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

const device int* fact = meta + 16 * four;
const int user = fact[0], q0 = fact[1], held = fact[2], first = fact[3], cap = fact[4], fresh = fact[5], own0 = fact[6], keys = fact[7], begin = fact[8];
int from[ROWS], to[ROWS];
for (short p = 0; p < ROWS; ++p) {
  from[p] = fact[8 + p];
  to[p] = p < held ? fact[12 + p] : 0;
}
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
const int t_lo = sp * TILE, tile_keys = metal::min(keys - t_lo, int(TILE));
// Key t; outside the rows' keys the nearest one.
auto krow = [&](int t) -> const device bfloat* {
  const int k = metal::clamp(t, begin, keys - 1);
  return k < fresh ? kv + size_t((first + k) % cap) * WIDE : own + size_t(own0 + k - fresh) * WIDE;
};

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u, scorer = sg < uint(SCORERS);
threadgroup float red_max[ROWS][SCORERS][16];
threadgroup float red_sum[ROWS][SCORERS][16];
threadgroup half weights[ROWS][TILE / 16][32 * 8];

constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<qk_desc, execution_simdgroup> qk_op;
auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto s0 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s1 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s2 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
auto s3 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
for (short e = 0; e < 16; ++e) {
  s0[e] = 0.0f;
  s1[e] = 0.0f;
  s2[e] = 0.0f;
  s3[e] = 0.0f;
}
// Scores of 32 keys in every row: one load of the keys for the four.
const int at = t_lo + int(sg) * 32;
if (scorer && at < keys && at + 32 > begin) {
  const device bfloat* kr[2][2];
  for (short tn = 0; tn < 2; ++tn)
    for (short i = 0; i < 2; ++i) kr[tn][i] = krow(at + tn * 16 + fm + i * 8) + fn;
  const device bfloat* qr = q + (size_t(q0) * H + head0 + fm) * WIDE + fn;
  for (short kk = 0; kk < WIDE; kk += 16) {
    for (short tn = 0; tn < 2; ++tn)
      for (short i = 0; i < 2; ++i)
        for (short j = 0; j < 4; ++j) kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
    _Pragma("clang loop unroll(full)")
    for (short p = 0; p < ROWS; ++p) {
      if (p >= held) break;
      const device bfloat* own_q = qr + size_t(p) * H * WIDE + kk;
      for (short j = 0; j < 4; ++j) {
        qa[j] = own_q[j];
        qa[4 + j] = own_q[8 * WIDE + j];
      }
      if (p == 0) qk_op.run(qa, kb, s0);
      else if (p == 1) qk_op.run(qa, kb, s1);
      else if (p == 2) qk_op.run(qa, kb, s2);
      else qk_op.run(qa, kb, s3);
    }
  }
}
float sc[ROWS][16];
for (short e = 0; e < 16; ++e) {
  sc[0][e] = float(s0[e]) * SCALE;
  sc[1][e] = float(s1[e]) * SCALE;
  sc[2][e] = float(s2[e]) * SCALE;
  sc[3][e] = float(s3[e]) * SCALE;
}
// Whether row p reads key `tn, j` of this thread.
auto ok = [&](short p, short tn, short j) -> bool {
  const int t = at + tn * 16 + fn + j;
  return scorer && t >= from[p] && t < to[p];
};

for (short p = 0; p < ROWS; ++p)
  for (short i = 0; i < 2; ++i) {
    float m = -INFINITY;
    for (short tn = 0; tn < 2; ++tn)
      for (short j = 0; j < 4; ++j) m = ok(p, tn, j) ? metal::max(m, sc[p][tn * 8 + i * 4 + j]) : m;
    m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
    m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
    if (row_writer && scorer) red_max[p][sg][fm + 8 * i] = m;
  }
threadgroup_barrier(mem_flags::mem_threadgroup);

float top[ROWS][2];
for (short p = 0; p < ROWS; ++p) {
  float rs[2] = {0.0f, 0.0f};
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    top[p][i] = red_max[p][0][r];
    for (short j = 1; j < SCORERS; ++j) top[p][i] = metal::max(top[p][i], red_max[p][j][r]);
  }
  if (scorer) for (short tn = 0; tn < 2; ++tn) {
    vec<half, 8> w;
    for (short i = 0; i < 2; ++i)
      for (short j = 0; j < 4; ++j) {
        const float e = ok(p, tn, j) ? metal::fast::exp(sc[p][tn * 8 + i * 4 + j] - top[p][i]) : 0.0f;
        w[i * 4 + j] = half(e);
        rs[i] += e;
      }
    *(threadgroup vec<half, 8>*)(&weights[p][sg * 2 + tn][lane * 8]) = w;
  }
  for (short i = 0; i < 2; ++i) {
    rs[i] += simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    if (row_writer && scorer) red_sum[p][sg][fm + 8 * i] = rs[i];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// The weighted sums of this simdgroup's columns, in every row.
constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<pv_desc, execution_simdgroup> pv_op;
auto pa = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
auto vb = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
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
for (short ks = metal::max(begin - t_lo, 0) / 16; ks < (tile_keys + 15) / 16; ++ks) {
  const device bfloat* v0 = krow(t_lo + ks * 16 + fm) + sg * 32 + fn;
  const device bfloat* v1 = krow(t_lo + ks * 16 + fm + 8) + sg * 32 + fn;
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) {
      vb[tn * 8 + j] = v0[tn * 16 + j];
      vb[tn * 8 + 4 + j] = v1[tn * 16 + j];
    }
  _Pragma("clang loop unroll(full)")
  for (short p = 0; p < ROWS; ++p) {
    if (p >= held) break;
    const vec<half, 8> w = *(const threadgroup vec<half, 8>*)(&weights[p][ks][lane * 8]);
    for (short e = 0; e < 8; ++e) pa[e] = w[e];
    if (p == 0) pv_op.run(pa, vb, o0);
    else if (p == 1) pv_op.run(pa, vb, o1);
    else if (p == 2) pv_op.run(pa, vb, o2);
    else pv_op.run(pa, vb, o3);
  }
}
for (short p = 0; p < ROWS; ++p) {
  if (p >= held) break;
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const size_t place = (size_t(q0 + p) * H + head0 + r) * S + sp;
    device bfloat* y = pacc + place * LAT + sg * 32 + fn;
    for (short tn = 0; tn < 2; ++tn)
      for (short j = 0; j < 4; ++j) {
        const short e = tn * 8 + i * 4 + j;
        y[tn * 16 + j] = bfloat(p == 0 ? float(o0[e]) : p == 1 ? float(o1[e]) : p == 2 ? float(o2[e]) : float(o3[e]));
      }
    if (sg == 0 && row_writer) {
      pm[place] = top[p][i];
      float sum = red_sum[p][0][r];
      for (short j = 1; j < SCORERS; ++j) sum += red_sum[p][j][r];
      pl[place] = sum;
    }
  }
}
