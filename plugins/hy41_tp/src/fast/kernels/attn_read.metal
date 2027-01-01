// attn_read: attention over the KV rows, up to 16 users in one launch, on the matrix units. A row's keys are a run of its own (`count` rows
// from `first`, modulo `cap`: the window, or the open group's tokens), then the picked groups of GROUP tokens, none (below zero) only
// behind the others. A threadgroup is one query row, 16 of its heads and every S-th tile of CHUNK keys from its own on, under a running
// softmax: few rows take S = all their tiles, a prompt's rows S = 1. Scores read a KV row's 576 numbers, the sums its first 512.
// meta, 8 ints a row: {user, first, count, cap, 0, 0, 0, 0}.
// pacc is the threadgroup's unnormalised weighted sum, of its array's type: F32 or for a prompt's many rows BF16, pm its largest score (-inf: no key) and
// pl its weight sum.
// copied_from: plugins/dsv41_tp/src/deepseek_v41/kernels/dec_attn.metal and dec_attn_users.metal; edits: KV rows of 576 numbers in one
// buffer a user, picks by group, tiles in turn as in the hy4f community plugin's sparse_sk.metal, the scale of 256-wide heads.
constexpr int LAT = 512, WIDE = 576, BK = 128;
constexpr float SCALE = 0.0625f;
// The 32-wide tiles of the sums a simdgroup owns: 1 of 16 simdgroups, or 4 of 4, which are the ones that score.
constexpr int NPQ = LAT / 32 / PSG;
static_assert(NPQ == 1 || NPQ == 4, "one or four tiles of the sums a simdgroup");
using Part = metal::conditional_t<sizeof(*pacc) == 4, float, bfloat>;

const int qi = int(threadgroup_position_in_grid.y), sp = int(threadgroup_position_in_grid.z);
if (qi >= q_shape[0]) return;
const int head0 = int(threadgroup_position_in_grid.x) * 16;
const int H = int(threadgroups_per_grid.x) * 16, S = int(threadgroups_per_grid.z);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;

const int user = meta[8 * qi], first = meta[8 * qi + 1], count = meta[8 * qi + 2], cap = meta[8 * qi + 3];
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
const int keys = count + GROUPS * GROUP;

const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u, scorer = sg < 4u;
threadgroup int sel[BK];
threadgroup float red_max[4][16];
threadgroup float red_sum[4][16];
threadgroup half weights[BK / 16][32 * 8];
auto krow = [&](int s) -> const device bfloat* { return kv + size_t(metal::max(s, 0)) * WIDE; };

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
  if constexpr (NPQ > 1) {
    o1[e] = 0.0f;
    o2[e] = 0.0f;
    o3[e] = 0.0f;
  }
}

const device bfloat* qr0 = q + (size_t(qi) * H + head0 + fm) * WIDE + fn;
const device bfloat* qr1 = qr0 + 8 * WIDE;
float top[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};
for (int t_lo = sp * CHUNK; t_lo < keys; t_lo += S * CHUNK) {
  const int tile_keys = metal::min(keys - t_lo, int(CHUNK));
  for (int j = int(tid); j < BK; j += 32 * PSG) {
    int s = -1;
    if (j < tile_keys) {
      const int t = t_lo + j;
      if (t < count) {
        s = (first + t) % cap;
      } else if (GROUPS > 0) {
        const int k = t - count, id = picks[qi * GROUPS + k / GROUP];
        if (id >= 0) s = id * GROUP + k % GROUP;
      }
    }
    sel[j] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sel[0] < 0) break;

  // Scores of key quarter sg: 16 heads x 32 keys.
  for (short e = 0; e < 16; ++e) sc[e] = 0.0f;
  bool ok[2][4];
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) ok[tn][j] = scorer && sel[sg * 32 + tn * 16 + fn + j] >= 0;
  if (scorer && int(sg) * 32 < tile_keys) {
    const device bfloat* kr[2][2];
    for (short tn = 0; tn < 2; ++tn)
      for (short i = 0; i < 2; ++i) kr[tn][i] = krow(sel[sg * 32 + tn * 16 + fm + i * 8]) + fn;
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
    if (row_writer && scorer) red_max[sg][fm + 8 * i] = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The tile's weights under the largest score so far, and by how much that shrinks the sums so far.
  float shrink[2], rs[2] = {0.0f, 0.0f};
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const float m = metal::max(metal::max(red_max[0][r], red_max[1][r]), metal::max(red_max[2][r], red_max[3][r])) * SCALE;
    shrink[i] = m > top[i] ? metal::precise::exp(top[i] - m) : 1.0f;
    top[i] = metal::max(top[i], m);
  }
  if (scorer) for (short tn = 0; tn < 2; ++tn) {
    vec<half, 8> p;
    for (short i = 0; i < 2; ++i)
      for (short j = 0; j < 4; ++j) {
        const float e = ok[tn][j] ? metal::fast::exp(float(sc[tn * 8 + i * 4 + j]) * SCALE - top[i]) : 0.0f;
        p[i * 4 + j] = half(e);
        rs[i] += e;
      }
    *(threadgroup vec<half, 8>*)(&weights[sg * 2 + tn][lane * 8]) = p;
  }
  for (short i = 0; i < 2; ++i) {
    rs[i] += simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += simd_shuffle_xor(rs[i], ushort(8));
    if (row_writer && scorer) red_sum[sg][fm + 8 * i] = rs[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // The weighted sums of this simdgroup's columns.
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    total[i] = total[i] * shrink[i] + (((red_sum[0][r] + red_sum[1][r]) + red_sum[2][r]) + red_sum[3][r]);
  }
  for (short e = 0; e < 16; ++e) {
    const float f = shrink[(e >> 2) & 1];
    o0[e] *= f;
    if constexpr (NPQ > 1) {
      o1[e] *= f;
      o2[e] *= f;
      o3[e] *= f;
    }
  }
  for (short ks = 0; ks < (tile_keys + 15) / 16; ++ks) {
    const vec<half, 8> p = *(const threadgroup vec<half, 8>*)(&weights[ks][lane * 8]);
    for (short e = 0; e < 8; ++e) pa[e] = p[e];
    const device bfloat* v0 = krow(sel[ks * 16 + fm]) + sg * (32 * NPQ) + fn;
    const device bfloat* v1 = krow(sel[ks * 16 + fm + 8]) + sg * (32 * NPQ) + fn;
    _Pragma("clang loop unroll(full)")
    for (short np = 0; np < NPQ; ++np) {
      for (short tn = 0; tn < 2; ++tn)
        for (short j = 0; j < 4; ++j) {
          vb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
          vb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
        }
      if (np == 0) pv_op.run(pa, vb, o0);
      else if (np == 1) pv_op.run(pa, vb, o1);
      else if (np == 2) pv_op.run(pa, vb, o2);
      else pv_op.run(pa, vb, o3);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read the tile's keys and weights
}
for (short i = 0; i < 2; ++i) {
  const size_t at = (size_t(qi) * H + head0 + fm + i * 8) * S + sp;
  device Part* y = pacc + at * LAT + sg * (32 * NPQ) + fn;
  for (short tn = 0; tn < 2; ++tn)
    for (short j = 0; j < 4; ++j) {
      const short e = tn * 8 + i * 4 + j;
      y[tn * 16 + j] = Part(o0[e]);
      if constexpr (NPQ > 1) {
        y[32 + tn * 16 + j] = Part(o1[e]);
        y[64 + tn * 16 + j] = Part(o2[e]);
        y[96 + tn * 16 + j] = Part(o3[e]);
      }
    }
  if (sg == 0 && row_writer) {
    pm[at] = top[i];
    pl[at] = total[i];
  }
}
