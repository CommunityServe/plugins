// INT8 NAX Flash Attention (`NVFP4_DS41_FLASH_I8`) for DeepSeek-V4.1 wide prompt spans (Apple10 Metal 4 MPP).
// Two entry points selected by `#ifdef FA_I8_QUANT_BODY`:
//   1. `dsv41_attn_quant_i8`: zero-SMEM, zero-barrier coalesced `uint4` row-wise BF16->INT8 quantizer for D=512
//      (16 threads/row, 32 elems/thread, optionally splices `qt` [M, 64] into dims 448..511 when `QT=1`,
//      emitting 1 scale [M, 1] when `SPLIT_ROPE=0` or 2 scales [M, 2] for nope[0..447] / rope[448..511] when `SPLIT_ROPE=1`).
//   2. `dsv41_attn_flash_i8`: 16x32x32 INT8xINT8->INT32 NAX QK (16 steps over D=512) + exact f32 online softmax +
//      per-32-key-slice INT8xINT8->INT32 NAX PV (4 steps per BK=128 block, 2x fewer sparse KV DRAM bytes, 2x NAX TOPS).
// @qs_write_inputs: none

#ifdef FA_I8_QUANT_BODY

const int M = x_shape[0];
const int row = int(thread_position_in_grid.y);
if (row >= M) return;
const uint sub = thread_position_in_threadgroup.x; // 0..15, each lane owns 32 contiguous dims

const device bfloat* src = (QT && sub >= 14u)
    ? (qt + size_t(row) * 64 + size_t(sub - 14u) * 32)
    : (x + size_t(row) * 512 + size_t(sub) * 32);

const device uint4* s4 = (const device uint4*)src;
const uint4 r0 = s4[0];
const uint4 r1 = s4[1];
const uint4 r2 = s4[2];
const uint4 r3 = s4[3];

float v[32];
const uint4 rs[4] = {r0, r1, r2, r3};
float am = 0.0f;
#pragma clang loop unroll(full)
for (short w = 0; w < 4; ++w) {
  const uint4 q = rs[w];
  const uint words[4] = {q.x, q.y, q.z, q.w};
#pragma clang loop unroll(full)
  for (short j = 0; j < 4; ++j) {
    const bfloat2 bp = as_type<bfloat2>(words[j]);
    const float f0 = float(bp.x);
    const float f1 = float(bp.y);
    v[w * 8 + j * 2 + 0] = f0;
    v[w * 8 + j * 2 + 1] = f1;
    am = metal::max(am, metal::max(metal::fabs(f0), metal::fabs(f1)));
  }
}

if constexpr (ROPE != 0) {
  if (sub >= 14u) {
    const int tok = row / rmeta[1];
    const float pos_f = float(tok + rmeta[0]);
    am = 0.0f;
#pragma clang loop unroll(full)
    for (short p = 0; p < 16; ++p) {
      const int pair_idx = int(sub - 14u) * 16 + int(p);
      const float theta = pos_f * (1.0f / periods[pair_idx]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float x1 = v[p * 2 + 0];
      const float x2 = v[p * 2 + 1];
      const float r0 = float(bfloat(x1 * cs - x2 * sn));
      const float r1 = float(bfloat(x1 * sn + x2 * cs));
      v[p * 2 + 0] = r0;
      v[p * 2 + 1] = r1;
      am = metal::max(am, metal::max(metal::fabs(r0), metal::fabs(r1)));
    }
  }
}

float am_use;
#if FA_I8_SPLIT_ROPE
float am0 = (sub < 14u) ? am : 0.0f;
am0 = metal::max(am0, metal::simd_shuffle_xor(am0, ushort(1)));
am0 = metal::max(am0, metal::simd_shuffle_xor(am0, ushort(2)));
am0 = metal::max(am0, metal::simd_shuffle_xor(am0, ushort(4)));
am0 = metal::max(am0, metal::simd_shuffle_xor(am0, ushort(8)));
float am1 = metal::max(am, metal::simd_shuffle_xor(am, ushort(1)));
am_use = (sub < 14u) ? am0 : am1;
if (sub == 0u) xs[size_t(row) * 2 + 0] = am0 * (1.0f / 127.0f);
if (sub == 14u) xs[size_t(row) * 2 + 1] = am1 * (1.0f / 127.0f);
#else
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(1)));
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(2)));
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(4)));
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(8)));
am_use = am;
if (sub == 0u) xs[size_t(row)] = am * (1.0f / 127.0f);
#endif

const float inv = (am_use > 0.0f) ? (127.0f / am_use) : 0.0f;
uint packed[8];
#pragma clang loop unroll(full)
for (short w = 0; w < 8; ++w) {
  const char4 c = char4(
      int8_t(metal::clamp(metal::rint(v[w * 4 + 0] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 1] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 2] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 3] * inv), -127.0f, 127.0f)));
  packed[w] = as_type<uint>(c);
}
device uint4* d4 = (device uint4*)(xq + size_t(row) * 512 + size_t(sub) * 32);
d4[0] = uint4(packed[0], packed[1], packed[2], packed[3]);
d4[1] = uint4(packed[4], packed[5], packed[6], packed[7]);

#else

#ifndef FA_I8_SPLIT_ROPE
#define FA_I8_SPLIT_ROPE 0
#endif
#ifndef FA_I8_PV_N64
#define FA_I8_PV_N64 0
#endif
#ifndef FA_I8_BK256
#define FA_I8_BK256 0
#endif
#ifndef FA_I8_EXP2
#define FA_I8_EXP2 0
#endif

constexpr int D = 512;
constexpr int BK = FA_I8_BK256 ? 256 : 128;
constexpr int P_SLICES = FA_I8_BK256 ? 8 : 4;
constexpr int NSG = 4 * HGN;
constexpr int RING = 1 << 30;

const int l = int(threadgroup_position_in_grid.y);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
const int H = meta[4];
const int NK = W + K;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;
const int hgl = int(sg) >> 2;
const int hg = int(threadgroup_position_in_grid.x) * HGN + hgl;
const int qq = int(sg) & 3;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const bool row_writer = (lane & 9u) == 0u;

threadgroup int sel[2][BK];
threadgroup float ks_tg0[2][BK];
#if FA_I8_SPLIT_ROPE
threadgroup float ks_tg1[2][BK];
#endif
threadgroup float red_max[NSG][16];
threadgroup float red_sum[NSG][16];
threadgroup float p_sc0[HGN][P_SLICES][16];
threadgroup int8_t p_tg0[HGN][P_SLICES][32 * 16];
#if FA_I8_SPLIT_ROPE
threadgroup float p_sc1[HGN][P_SLICES][16];
threadgroup int8_t p_tg1[HGN][P_SLICES][32 * 16];
#endif

auto krow_q = [&](int s) -> const device int8_t* {
  return s >= RING ? kw_q + size_t(s - RING) * D : comp_q + size_t(metal::max(s, 0)) * D;
};

constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
#if FA_I8_PV_N64
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
#else
constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
#endif
mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

auto qa = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto kb = qk_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto sc0 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, int>();
#if FA_I8_BK256 && FA_I8_SPLIT_ROPE
#error "FA_I8_BK256 and FA_I8_SPLIT_ROPE cannot both be enabled"
#endif

#if FA_I8_BK256
auto sc0_b = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, int>();
#endif
#if FA_I8_SPLIT_ROPE
auto sc1 = qk_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, int>();
#endif

auto pa = pv_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto pb = pv_op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto ti = pv_op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, int>();

#if FA_I8_PV_N64
float o0[32], o1[32];
#pragma clang loop unroll(full)
for (short e = 0; e < 32; ++e) {
  o0[e] = 0.0f;
  o1[e] = 0.0f;
}
#else
float o0[16], o1[16], o2[16], o3[16];
#pragma clang loop unroll(full)
for (short e = 0; e < 16; ++e) {
  o0[e] = 0.0f;
  o1[e] = 0.0f;
  o2[e] = 0.0f;
  o3[e] = 0.0f;
}
#endif

#if FA_I8_EXP2
constexpr float FA_LOG2E = 1.4426950408889634f;
const float scale = scal[0] * FA_LOG2E;
const int h0 = 16 * hg + fm;
float m_run[2] = {sink[h0] * FA_LOG2E, sink[h0 + 8] * FA_LOG2E};
#else
const float scale = scal[0];
const int h0 = 16 * hg + fm;
float m_run[2] = {sink[h0], sink[h0 + 8]};
#endif
float l_run[2] = {1.0f, 1.0f};
const size_t q_row0 = size_t(l) * H + h0;
const size_t q_row1 = q_row0 + 8;
const device int8_t* qr0 = q_q + q_row0 * D + fn;
const device int8_t* qr1 = q_q + q_row1 * D + fn;
#if FA_I8_SPLIT_ROPE
const float qs0[2] = {q_s[q_row0 * 2 + 0] * scale, q_s[q_row1 * 2 + 0] * scale};
const float qs1[2] = {q_s[q_row0 * 2 + 1] * scale, q_s[q_row1 * 2 + 1] * scale};
#else
const float qs0[2] = {q_s[q_row0] * scale, q_s[q_row1] * scale};
#endif

const int nb = (NK + BK - 1) / BK;
auto prefetch_sel = [&](int blk, int buf) {
  for (int idx_k = int(tid); idx_k < BK; idx_k += NSG * 32) {
    const int c = blk * BK + idx_k;
    int s = -1;
    if (c < W) {
      const int r = wp + l - (W - 1) + c;
      if (r >= 0 && r < Wk) s = RING | r;
    } else if (c < NK) {
      const int r = picks[size_t(l) * K + (c - W)];
      if (r >= 0) s = r;
    }
    sel[buf][idx_k] = s;
    if (s >= 0) {
#if FA_I8_SPLIT_ROPE
      const device float* sp = (s >= RING) ? (kw_s + size_t(s - RING) * 2) : (comp_s + size_t(s) * 2);
      ks_tg0[buf][idx_k] = sp[0];
      ks_tg1[buf][idx_k] = sp[1];
#else
      ks_tg0[buf][idx_k] = (s >= RING) ? kw_s[size_t(s - RING)] : comp_s[size_t(s)];
#endif
    } else {
      ks_tg0[buf][idx_k] = 0.0f;
#if FA_I8_SPLIT_ROPE
      ks_tg1[buf][idx_k] = 0.0f;
#endif
    }
  }
};
if (nb > 0) {
  prefetch_sel(0, 0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
for (int b = 0; b < nb; ++b) {
  const int sb = b & 1;

  // ---- S = Q K^T on INT8 NAX (16 steps over D=512)
#if FA_I8_BK256
#pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) {
    sc0[e] = 0;
    sc0_b[e] = 0;
  }
  const bool any_a = metal::simd_any(sel[sb][qq * 64 + int(lane)] >= 0);
  const bool any_b = metal::simd_any(sel[sb][qq * 64 + 32 + int(lane)] >= 0);
  if (any_a || any_b) {
    const device int8_t* kr[4][2];
#pragma clang loop unroll(full)
    for (short tn = 0; tn < 4; ++tn)
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i)
        kr[tn][i] = krow_q(sel[sb][qq * 64 + tn * 16 + fm + i * 8]) + fn;
    thread uint* qa_u = (thread uint*)&qa;
    thread uint* kb_u = (thread uint*)&kb;
    _Pragma("clang loop unroll_count(2)")
    for (short kk = 0; kk < D; kk += 32) {
      qa_u[0] = *(const device uint*)(qr0 + kk);
      qa_u[1] = *(const device uint*)(qr1 + kk);
      qa_u[2] = *(const device uint*)(qr0 + kk + 16);
      qa_u[3] = *(const device uint*)(qr1 + kk + 16);
      if (any_a) {
        kb_u[0] = *(const device uint*)(kr[0][0] + kk);
        kb_u[1] = *(const device uint*)(kr[0][1] + kk);
        kb_u[2] = *(const device uint*)(kr[1][0] + kk);
        kb_u[3] = *(const device uint*)(kr[1][1] + kk);
        kb_u[4] = *(const device uint*)(kr[0][0] + kk + 16);
        kb_u[5] = *(const device uint*)(kr[0][1] + kk + 16);
        kb_u[6] = *(const device uint*)(kr[1][0] + kk + 16);
        kb_u[7] = *(const device uint*)(kr[1][1] + kk + 16);
        qk_op.run(qa, kb, sc0);
      }
      if (any_b) {
        kb_u[0] = *(const device uint*)(kr[2][0] + kk);
        kb_u[1] = *(const device uint*)(kr[2][1] + kk);
        kb_u[2] = *(const device uint*)(kr[3][0] + kk);
        kb_u[3] = *(const device uint*)(kr[3][1] + kk);
        kb_u[4] = *(const device uint*)(kr[2][0] + kk + 16);
        kb_u[5] = *(const device uint*)(kr[2][1] + kk + 16);
        kb_u[6] = *(const device uint*)(kr[3][0] + kk + 16);
        kb_u[7] = *(const device uint*)(kr[3][1] + kk + 16);
        qk_op.run(qa, kb, sc0_b);
      }
    }
  }

  // ---- Dequantize 64 scores into f32, compute block max
  bool ok[4][4];
  float ksv0[4][4];
  float sf[32];
#pragma clang loop unroll(full)
  for (short tn = 0; tn < 4; ++tn)
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const int kc = qq * 64 + tn * 16 + fn + j;
      ok[tn][j] = sel[sb][kc] >= 0;
      ksv0[tn][j] = ks_tg0[sb][kc];
    }

  float bmx[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    float m = -INFINITY;
#pragma clang loop unroll(full)
    for (short tn = 0; tn < 4; ++tn)
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const short idx = tn * 8 + i * 4 + j;
        const int raw_s = (tn < 2) ? sc0[tn * 8 + i * 4 + j] : sc0_b[(tn - 2) * 8 + i * 4 + j];
        const float sv = float(raw_s) * qs0[i] * ksv0[tn][j];
        sf[idx] = sv;
        if (ok[tn][j]) m = metal::max(m, sv);
      }
    m = metal::max(m, metal::simd_shuffle_xor(m, ushort(1)));
    m = metal::max(m, metal::simd_shuffle_xor(m, ushort(8)));
    bmx[i] = m;
  }
  if (row_writer) {
    red_max[sg][fm] = bmx[0];
    red_max[sg][fm + 8] = bmx[1];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float mnew[2], alpha[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const int s0 = hgl * 4;
    const float bm = metal::max(
        metal::max(red_max[s0][r], red_max[s0 + 1][r]),
        metal::max(red_max[s0 + 2][r], red_max[s0 + 3][r]));
    mnew[i] = metal::max(m_run[i], bm);
#if FA_I8_EXP2
    alpha[i] = metal::exp2(m_run[i] - mnew[i]);
#else
    alpha[i] = metal::exp(m_run[i] - mnew[i]);
#endif
    m_run[i] = mnew[i];
  }

  // ---- Online softmax + 2x per-32-key-slice P*k_scale INT8 quantization
  float rs[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
  for (short half_k = 0; half_k < 2; ++half_k) {
    float pt0[16];
    float pmx0[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
          const short tn_full = half_k * 2 + tn;
          const short idx_full = tn_full * 8 + i * 4 + j;
          const short idx_loc = tn * 8 + i * 4 + j;
#if FA_I8_EXP2
          const float e = ok[tn_full][j] ? metal::exp2(sf[idx_full] - mnew[i]) : 0.0f;
#else
          const float e = ok[tn_full][j] ? metal::exp(sf[idx_full] - mnew[i]) : 0.0f;
#endif
          rs[i] += e;
          const float v0 = e * ksv0[tn_full][j];
          pt0[idx_loc] = v0;
          pmx0[i] = metal::max(pmx0[i], v0);
        }
    float pinv0[2];
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
      pmx0[i] = metal::max(pmx0[i], metal::simd_shuffle_xor(pmx0[i], ushort(1)));
      pmx0[i] = metal::max(pmx0[i], metal::simd_shuffle_xor(pmx0[i], ushort(8)));
      pinv0[i] = (pmx0[i] > 0.0f) ? (127.0f / pmx0[i]) : 0.0f;
    }
    const int p_slot = qq * 2 + int(half_k);
    if (row_writer) {
      p_sc0[hgl][p_slot][fm] = pmx0[0] * (1.0f / 127.0f);
      p_sc0[hgl][p_slot][fm + 8] = pmx0[1] * (1.0f / 127.0f);
    }
    uint pq[4];
#pragma clang loop unroll(full)
    for (short g = 0; g < 4; ++g) {
      const float iv = pinv0[g & 1];
      const char4 c = char4(
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 0] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 1] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 2] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 3] * iv), 0.0f, 127.0f)));
      pq[g] = as_type<uint>(c);
    }
    *(threadgroup uint4*)(&p_tg0[hgl][p_slot][lane * 16]) = uint4(pq[0], pq[1], pq[2], pq[3]);
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    rs[i] += metal::simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += metal::simd_shuffle_xor(rs[i], ushort(8));
  }
  if (row_writer) {
    red_sum[sg][fm] = rs[0];
    red_sum[sg][fm + 8] = rs[1];
  }
  if (b + 1 < nb) prefetch_sel(b + 1, sb ^ 1);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#else
#pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) sc0[e] = 0;
#if FA_I8_SPLIT_ROPE
#pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) sc1[e] = 0;
#endif
  if (metal::simd_any(sel[sb][qq * 32 + int(lane)] >= 0)) {
    const device int8_t* kr[2][2];
#pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
      for (short i = 0; i < 2; ++i)
        kr[tn][i] = krow_q(sel[sb][qq * 32 + tn * 16 + fm + i * 8]) + fn;

#if FA_I8_SPLIT_ROPE
    thread uint* qa_u = (thread uint*)&qa;
    thread uint* kb_u = (thread uint*)&kb;
    _Pragma("clang loop unroll_count(2)")
    for (short kk = 0; kk < 448; kk += 32) {
      qa_u[0] = *(const device uint*)(qr0 + kk);
      qa_u[1] = *(const device uint*)(qr1 + kk);
      qa_u[2] = *(const device uint*)(qr0 + kk + 16);
      qa_u[3] = *(const device uint*)(qr1 + kk + 16);
      kb_u[0] = *(const device uint*)(kr[0][0] + kk);
      kb_u[1] = *(const device uint*)(kr[0][1] + kk);
      kb_u[2] = *(const device uint*)(kr[1][0] + kk);
      kb_u[3] = *(const device uint*)(kr[1][1] + kk);
      kb_u[4] = *(const device uint*)(kr[0][0] + kk + 16);
      kb_u[5] = *(const device uint*)(kr[0][1] + kk + 16);
      kb_u[6] = *(const device uint*)(kr[1][0] + kk + 16);
      kb_u[7] = *(const device uint*)(kr[1][1] + kk + 16);
      qk_op.run(qa, kb, sc0);
    }
#pragma clang loop unroll(full)
    for (short kk = 448; kk < 512; kk += 32) {
      qa_u[0] = *(const device uint*)(qr0 + kk);
      qa_u[1] = *(const device uint*)(qr1 + kk);
      qa_u[2] = *(const device uint*)(qr0 + kk + 16);
      qa_u[3] = *(const device uint*)(qr1 + kk + 16);
      kb_u[0] = *(const device uint*)(kr[0][0] + kk);
      kb_u[1] = *(const device uint*)(kr[0][1] + kk);
      kb_u[2] = *(const device uint*)(kr[1][0] + kk);
      kb_u[3] = *(const device uint*)(kr[1][1] + kk);
      kb_u[4] = *(const device uint*)(kr[0][0] + kk + 16);
      kb_u[5] = *(const device uint*)(kr[0][1] + kk + 16);
      kb_u[6] = *(const device uint*)(kr[1][0] + kk + 16);
      kb_u[7] = *(const device uint*)(kr[1][1] + kk + 16);
      qk_op.run(qa, kb, sc1);
    }
#else
    thread uint* qa_u = (thread uint*)&qa;
    thread uint* kb_u = (thread uint*)&kb;
    _Pragma("clang loop unroll_count(2)")
    for (short kk = 0; kk < D; kk += 32) {
      qa_u[0] = *(const device uint*)(qr0 + kk);
      qa_u[1] = *(const device uint*)(qr1 + kk);
      qa_u[2] = *(const device uint*)(qr0 + kk + 16);
      qa_u[3] = *(const device uint*)(qr1 + kk + 16);
      kb_u[0] = *(const device uint*)(kr[0][0] + kk);
      kb_u[1] = *(const device uint*)(kr[0][1] + kk);
      kb_u[2] = *(const device uint*)(kr[1][0] + kk);
      kb_u[3] = *(const device uint*)(kr[1][1] + kk);
      kb_u[4] = *(const device uint*)(kr[0][0] + kk + 16);
      kb_u[5] = *(const device uint*)(kr[0][1] + kk + 16);
      kb_u[6] = *(const device uint*)(kr[1][0] + kk + 16);
      kb_u[7] = *(const device uint*)(kr[1][1] + kk + 16);
      qk_op.run(qa, kb, sc0);
    }
#endif
  }

  // ---- Dequantize scores into f32 (already multiplied by `scale`), compute block max
  bool ok[2][4];
  float ksv0[2][4];
#if FA_I8_SPLIT_ROPE
  float ksv1[2][4];
#endif
  float sf[16];
#pragma clang loop unroll(full)
  for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const int kc = qq * 32 + tn * 16 + fn + j;
      ok[tn][j] = sel[sb][kc] >= 0;
      ksv0[tn][j] = ks_tg0[sb][kc];
#if FA_I8_SPLIT_ROPE
      ksv1[tn][j] = ks_tg1[sb][kc];
#endif
    }

  float bmx[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    float m = -INFINITY;
#pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const short idx = tn * 8 + i * 4 + j;
#if FA_I8_SPLIT_ROPE
        const float sv = metal::fma(float(sc0[idx]) * qs0[i], ksv0[tn][j], float(sc1[idx]) * qs1[i] * ksv1[tn][j]);
#else
        const float sv = float(sc0[idx]) * qs0[i] * ksv0[tn][j];
#endif
        sf[idx] = sv;
        if (ok[tn][j]) m = metal::max(m, sv);
      }
    m = metal::max(m, metal::simd_shuffle_xor(m, ushort(1)));
    m = metal::max(m, metal::simd_shuffle_xor(m, ushort(8)));
    bmx[i] = m;
  }
  if (row_writer) {
    red_max[sg][fm] = bmx[0];
    red_max[sg][fm + 8] = bmx[1];
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float mnew[2], alpha[2];
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const int s0 = hgl * 4;
    const float bm = metal::max(
        metal::max(red_max[s0][r], red_max[s0 + 1][r]),
        metal::max(red_max[s0 + 2][r], red_max[s0 + 3][r]));
    mnew[i] = metal::max(m_run[i], bm);
#if FA_I8_EXP2
    alpha[i] = metal::exp2(m_run[i] - mnew[i]);
#else
    alpha[i] = metal::exp(m_run[i] - mnew[i]);
#endif
    m_run[i] = mnew[i];
  }

  // ---- Online softmax + per-32-key-slice P*k_scale INT8 quantization (ZERO extra barriers)
  float rs[2] = {0.0f, 0.0f};
  float pt0[16];
  float pmx0[2] = {0.0f, 0.0f};
#if FA_I8_SPLIT_ROPE
  float pt1[16];
  float pmx1[2] = {0.0f, 0.0f};
#endif
#pragma clang loop unroll(full)
  for (short tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
      for (short j = 0; j < 4; ++j) {
        const short idx = tn * 8 + i * 4 + j;
#if FA_I8_EXP2
        const float e = ok[tn][j] ? metal::exp2(sf[idx] - mnew[i]) : 0.0f;
#else
        const float e = ok[tn][j] ? metal::exp(sf[idx] - mnew[i]) : 0.0f;
#endif
        rs[i] += e;
        const float v0 = e * ksv0[tn][j];
        pt0[idx] = v0;
        pmx0[i] = metal::max(pmx0[i], v0);
#if FA_I8_SPLIT_ROPE
        const float v1 = e * ksv1[tn][j];
        pt1[idx] = v1;
        pmx1[i] = metal::max(pmx1[i], v1);
#endif
      }

  float pinv0[2];
#if FA_I8_SPLIT_ROPE
  float pinv1[2];
#endif
#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    rs[i] += metal::simd_shuffle_xor(rs[i], ushort(1));
    rs[i] += metal::simd_shuffle_xor(rs[i], ushort(8));
    pmx0[i] = metal::max(pmx0[i], metal::simd_shuffle_xor(pmx0[i], ushort(1)));
    pmx0[i] = metal::max(pmx0[i], metal::simd_shuffle_xor(pmx0[i], ushort(8)));
    pinv0[i] = (pmx0[i] > 0.0f) ? (127.0f / pmx0[i]) : 0.0f;
#if FA_I8_SPLIT_ROPE
    pmx1[i] = metal::max(pmx1[i], metal::simd_shuffle_xor(pmx1[i], ushort(1)));
    pmx1[i] = metal::max(pmx1[i], metal::simd_shuffle_xor(pmx1[i], ushort(8)));
    pinv1[i] = (pmx1[i] > 0.0f) ? (127.0f / pmx1[i]) : 0.0f;
#endif
  }
  if (row_writer) {
    red_sum[sg][fm] = rs[0];
    red_sum[sg][fm + 8] = rs[1];
    p_sc0[hgl][qq][fm] = pmx0[0] * (1.0f / 127.0f);
    p_sc0[hgl][qq][fm + 8] = pmx0[1] * (1.0f / 127.0f);
#if FA_I8_SPLIT_ROPE
    p_sc1[hgl][qq][fm] = pmx1[0] * (1.0f / 127.0f);
    p_sc1[hgl][qq][fm + 8] = pmx1[1] * (1.0f / 127.0f);
#endif
  }
  {
    uint pq[4];
#pragma clang loop unroll(full)
    for (short g = 0; g < 4; ++g) {
      const float iv = pinv0[g & 1];
      const char4 c = char4(
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 0] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 1] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 2] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt0[g * 4 + 3] * iv), 0.0f, 127.0f)));
      pq[g] = as_type<uint>(c);
    }
    *(threadgroup uint4*)(&p_tg0[hgl][qq][lane * 16]) = uint4(pq[0], pq[1], pq[2], pq[3]);
  }
#if FA_I8_SPLIT_ROPE
  {
    uint pq[4];
#pragma clang loop unroll(full)
    for (short g = 0; g < 4; ++g) {
      const float iv = pinv1[g & 1];
      const char4 c = char4(
          int8_t(metal::clamp(metal::rint(pt1[g * 4 + 0] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt1[g * 4 + 1] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt1[g * 4 + 2] * iv), 0.0f, 127.0f)),
          int8_t(metal::clamp(metal::rint(pt1[g * 4 + 3] * iv), 0.0f, 127.0f)));
      pq[g] = as_type<uint>(c);
    }
    *(threadgroup uint4*)(&p_tg1[hgl][qq][lane * 16]) = uint4(pq[0], pq[1], pq[2], pq[3]);
  }
#endif
  if (b + 1 < nb) prefetch_sel(b + 1, sb ^ 1);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#endif

#pragma clang loop unroll(full)
  for (short i = 0; i < 2; ++i) {
    const int r = fm + i * 8;
    const int s0 = hgl * 4;
    l_run[i] = l_run[i] * alpha[i] +
        (((red_sum[s0][r] + red_sum[s0 + 1][r]) + red_sum[s0 + 2][r]) + red_sum[s0 + 3][r]);
  }

  // ---- O = O * alpha + P V on INT8 NAX (4 steps per BK=128 block)
#if FA_I8_PV_N64
#pragma clang loop unroll(full)
  for (short e = 0; e < 32; ++e) {
    const float a = alpha[(e >> 2) & 1];
    o0[e] *= a;
    o1[e] *= a;
  }
  thread uint* pa_u = (thread uint*)&pa;
  thread uint* pb_u = (thread uint*)&pb;
  for (short ks = 0; ks < P_SLICES; ++ks) {
    if (!metal::simd_any(sel[sb][ks * 32 + int(lane)] >= 0)) continue;
    const uint4 pv0 = *(const threadgroup uint4*)(&p_tg0[hgl][ks][lane * 16]);
    pa_u[0] = pv0.x;
    pa_u[1] = pv0.y;
    pa_u[2] = pv0.z;
    pa_u[3] = pv0.w;
    float ps0_v = p_sc0[hgl][ks][fm];
    float ps1_v = p_sc0[hgl][ks][fm + 8];
    const device int8_t* v0 = krow_q(sel[sb][ks * 32 + fm]) + qq * 128 + fn;
    const device int8_t* v1 = krow_q(sel[sb][ks * 32 + fm + 8]) + qq * 128 + fn;
    const device int8_t* v2 = krow_q(sel[sb][ks * 32 + 16 + fm]) + qq * 128 + fn;
    const device int8_t* v3 = krow_q(sel[sb][ks * 32 + 24 + fm]) + qq * 128 + fn;

#define FA_I8_PV_N64_STEP(OO, NP, PS0, PS1)                                                      \
    {                                                                                            \
      const int bo = (NP) * 64;                                                                  \
      pb_u[0] = *(const device uint*)(v0 + bo + 0);                                              \
      pb_u[1] = *(const device uint*)(v1 + bo + 0);                                              \
      pb_u[2] = *(const device uint*)(v0 + bo + 16);                                             \
      pb_u[3] = *(const device uint*)(v1 + bo + 16);                                             \
      pb_u[4] = *(const device uint*)(v0 + bo + 32);                                             \
      pb_u[5] = *(const device uint*)(v1 + bo + 32);                                             \
      pb_u[6] = *(const device uint*)(v0 + bo + 48);                                             \
      pb_u[7] = *(const device uint*)(v1 + bo + 48);                                             \
      pb_u[8] = *(const device uint*)(v2 + bo + 0);                                              \
      pb_u[9] = *(const device uint*)(v3 + bo + 0);                                              \
      pb_u[10] = *(const device uint*)(v2 + bo + 16);                                            \
      pb_u[11] = *(const device uint*)(v3 + bo + 16);                                            \
      pb_u[12] = *(const device uint*)(v2 + bo + 32);                                            \
      pb_u[13] = *(const device uint*)(v3 + bo + 32);                                            \
      pb_u[14] = *(const device uint*)(v2 + bo + 48);                                            \
      pb_u[15] = *(const device uint*)(v3 + bo + 48);                                            \
      pv_op.run(pa, pb, ti);                                                                     \
      _Pragma("clang loop unroll(full)")                                                         \
      for (short e = 0; e < 32; ++e) {                                                           \
        OO[e] = metal::fma(float(ti[e]), ((e >> 2) & 1) ? (PS1) : (PS0), OO[e]);                 \
      }                                                                                          \
    }

    FA_I8_PV_N64_STEP(o0, 0, ps0_v, ps1_v)
#if FA_I8_SPLIT_ROPE
    if (qq == 3) {
      const uint4 pv1 = *(const threadgroup uint4*)(&p_tg1[hgl][ks][lane * 16]);
      pa_u[0] = pv1.x;
      pa_u[1] = pv1.y;
      pa_u[2] = pv1.z;
      pa_u[3] = pv1.w;
      ps0_v = p_sc1[hgl][ks][fm];
      ps1_v = p_sc1[hgl][ks][fm + 8];
    }
#endif
    FA_I8_PV_N64_STEP(o1, 1, ps0_v, ps1_v)
#undef FA_I8_PV_N64_STEP
  }
#else
#pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) {
    const float a = alpha[(e >> 2) & 1];
    o0[e] *= a;
    o1[e] *= a;
    o2[e] *= a;
    o3[e] *= a;
  }
  thread uint* pa_u = (thread uint*)&pa;
  thread uint* pb_u = (thread uint*)&pb;
  for (short ks = 0; ks < P_SLICES; ++ks) {
    if (!metal::simd_any(sel[sb][ks * 32 + int(lane)] >= 0)) continue;
    const uint4 pv0 = *(const threadgroup uint4*)(&p_tg0[hgl][ks][lane * 16]);
    pa_u[0] = pv0.x;
    pa_u[1] = pv0.y;
    pa_u[2] = pv0.z;
    pa_u[3] = pv0.w;
    float ps0_v = p_sc0[hgl][ks][fm];
    float ps1_v = p_sc0[hgl][ks][fm + 8];
    const device int8_t* v0 = krow_q(sel[sb][ks * 32 + fm]) + qq * 128 + fn;
    const device int8_t* v1 = krow_q(sel[sb][ks * 32 + fm + 8]) + qq * 128 + fn;
    const device int8_t* v2 = krow_q(sel[sb][ks * 32 + 16 + fm]) + qq * 128 + fn;
    const device int8_t* v3 = krow_q(sel[sb][ks * 32 + 24 + fm]) + qq * 128 + fn;

#define FA_I8_PV_STEP(OO, NP, PS0, PS1)                                                          \
    {                                                                                            \
      pb_u[0] = *(const device uint*)(v0 + (NP) * 32);                                           \
      pb_u[1] = *(const device uint*)(v1 + (NP) * 32);                                           \
      pb_u[2] = *(const device uint*)(v0 + (NP) * 32 + 16);                                      \
      pb_u[3] = *(const device uint*)(v1 + (NP) * 32 + 16);                                      \
      pb_u[4] = *(const device uint*)(v2 + (NP) * 32);                                           \
      pb_u[5] = *(const device uint*)(v3 + (NP) * 32);                                           \
      pb_u[6] = *(const device uint*)(v2 + (NP) * 32 + 16);                                      \
      pb_u[7] = *(const device uint*)(v3 + (NP) * 32 + 16);                                      \
      pv_op.run(pa, pb, ti);                                                                     \
      _Pragma("clang loop unroll(full)")                                                         \
      for (short e = 0; e < 16; ++e) {                                                           \
        OO[e] = metal::fma(float(ti[e]), ((e >> 2) & 1) ? (PS1) : (PS0), OO[e]);                 \
      }                                                                                          \
    }

    FA_I8_PV_STEP(o0, 0, ps0_v, ps1_v)
    FA_I8_PV_STEP(o1, 1, ps0_v, ps1_v)
#if FA_I8_SPLIT_ROPE
    if (qq == 3) {
      const uint4 pv1 = *(const threadgroup uint4*)(&p_tg1[hgl][ks][lane * 16]);
      pa_u[0] = pv1.x;
      pa_u[1] = pv1.y;
      pa_u[2] = pv1.z;
      pa_u[3] = pv1.w;
      ps0_v = p_sc1[hgl][ks][fm];
      ps1_v = p_sc1[hgl][ks][fm + 8];
    }
#endif
    FA_I8_PV_STEP(o2, 2, ps0_v, ps1_v)
    FA_I8_PV_STEP(o3, 3, ps0_v, ps1_v)
#undef FA_I8_PV_STEP
  }
#endif
}

// ---- epilogue: O / l, inverse RoPE on last RD dims, 8-byte coalesced store (regionTwin-compatible anchor)
const float inv[2] = {1.0f / l_run[0], 1.0f / l_run[1]};
const int L = meta[7], G = meta[8];
const int hgr = H / G;
const int head = D - RD;
const float pos = float(meta[6] + l);
auto dst_of = [&](int h, int d) -> device OT* {
  return o + (size_t(h / hgr) * L + l) * size_t(hgr * D) + size_t(h % hgr) * D + d;
};
#if FA_I8_PV_N64
#define FA4_STORE64(OO, NP)                                                                         \
  for (short e = 0; e < 32; e += 4) {                                                               \
    const short i = (e >> 2) & 1, tn = e >> 3;                                                      \
    const int d = qq * 128 + (NP) * 64 + tn * 16 + fn;                                              \
    const int h = h0 + i * 8;                                                                       \
    float v[4] = {OO[e] * inv[i], OO[e + 1] * inv[i], OO[e + 2] * inv[i], OO[e + 3] * inv[i]};      \
    if (d >= head)                                                                                  \
      for (short k = 0; k < 4; k += 2) {                                                            \
        const float theta = pos * (1.0f / periods[(d + k - head) / 2]);                             \
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);                     \
        const float ra = v[k] * cs - v[k + 1] * sn;                                                 \
        v[k + 1] = v[k] * sn + v[k + 1] * cs;                                                       \
        v[k] = ra;                                                                                  \
      }                                                                                             \
    *(device metal::vec<OT, 4>*)dst_of(h, d) = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3])); \
  }
FA4_STORE64(o0, 0)
FA4_STORE64(o1, 1)
#undef FA4_STORE64
#else
#define FA4_STORE(OO, NP)                                                                           \
  for (short e = 0; e < 16; e += 4) {                                                               \
    const short i = (e >> 2) & 1, tn = e >> 3;                                                      \
    const int d = qq * 128 + (NP) * 32 + tn * 16 + fn;                                              \
    const int h = h0 + i * 8;                                                                       \
    float v[4] = {OO[e] * inv[i], OO[e + 1] * inv[i], OO[e + 2] * inv[i], OO[e + 3] * inv[i]};      \
    if (d >= head)                                                                                  \
      for (short k = 0; k < 4; k += 2) {                                                            \
        const float theta = pos * (1.0f / periods[(d + k - head) / 2]);                             \
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);                     \
        const float ra = v[k] * cs - v[k + 1] * sn;                                                 \
        v[k + 1] = v[k] * sn + v[k + 1] * cs;                                                       \
        v[k] = ra;                                                                                  \
      }                                                                                             \
    *(device metal::vec<OT, 4>*)dst_of(h, d) = metal::vec<OT, 4>(OT(v[0]), OT(v[1]), OT(v[2]), OT(v[3])); \
  }
FA4_STORE(o0, 0)
FA4_STORE(o1, 1)
FA4_STORE(o2, 2)
FA4_STORE(o3, 3)
#undef FA4_STORE
#endif

#endif
