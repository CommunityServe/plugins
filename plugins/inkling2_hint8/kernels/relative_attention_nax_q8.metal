// SPDX-License-Identifier: Apache-2.0
// Fused INT8 NAX Q*K^T + BF16 P*V relative attention on Apple Silicon M5 NAX:
//   - Q and K are quantized per-16q-row (q_scale [HQ * NQ16]) or per-row (q_scale [HQ * L] / [HQ, L])
//     and per-32k-block (kq [1, HKV, S, 128] i8, k_scale [HKV * NK] f32).
//   - S = (Q @ K^T) * (q_s * k_s * scale * LOG2E) runs via int8 NAX matmul2d into int32 accumulators.
//   - Relative bias (rel @ relp), causal/window masking, online softmax, and P * V:
//     - default (PV_BF16=0, PV_Q8=0): f32 Stile * T V
//     - PV_BF16=1: bf16/half Ptile * T V
//     - PV_Q8=1: per-row quantized P [0..127] * per-(32k, 16d) INT8 V (vq + v_scale)
//   - Keeps 3-phase SPLIT_PLAIN structure (boundary -> pure plain -> causal/bias) + optional HOLD_Q.
#ifndef PV_BF16
#define PV_BF16 0
#endif
#ifndef PV_Q8
#define PV_Q8 0
#endif
#ifndef PAIR_K
#define PAIR_K 0
#endif
#ifndef NO_PV_BAR
#define NO_PV_BAR 0
#endif
#ifndef RESCALE_SKIP
#define RESCALE_SKIP 0
#endif
#ifndef PV_IK_OUTER
#define PV_IK_OUTER 0
#endif
#ifndef RESCALE_BAR
#define RESCALE_BAR 0
#endif
#ifndef INTERIOR_FAST
#define INTERIOR_FAST 0
#endif
#ifndef PAIR_K_OPT
#define PAIR_K_OPT 0
#endif
#ifndef TRIM_PTILE
#define TRIM_PTILE 0
#endif
#ifndef PV_SKIP
#define PV_SKIP 0
#endif
#ifndef V_ROT
#define V_ROT 0
#endif
#ifndef DT_PHASE2
#define DT_PHASE2 0
#endif
#if PV_SKIP && !NO_PV_BAR
static_assert(false, "PV_SKIP requires NO_PV_BAR=1 so zero-block skips cannot diverge across simdgroups at barriers");
#endif
#if RESCALE_BAR
#define PV_END_BARRIER() simdgroup_barrier(mem_flags::mem_none);
#else
#define PV_END_BARRIER()
#endif
static_assert(D == 128, "the P x V barrier and the pair MMAs assume head dim 128");
static_assert(BQ == 16 || BQ == 32 || BQ == 64 || BQ == 128, "BQ must be 16, 32, 64, or 128");
constexpr short kU = 16;
constexpr int BK = 32;
constexpr int TD = D / kU;
constexpr short TK = BK / kU;
constexpr float LOG2E = 1.44269504089f;
using otile_t = omlx_nax::NAXTile<float, 1, TD>;
using stile_t = omlx_nax::NAXTile<float, 1, TK>;
using sitile_t = omlx_nax::NAXTile<int, 1, TK>;
constexpr short kRowsPT = otile_t::kRowsPerThread;
static_assert(kRowsPT == 2 && stile_t::kFragThrRows == 2, "per-row q_scale indexing assumes 2 rows/thread");

const int L = sizes[0];
const int S = sizes[1];
const int start = key_start[0];
const uint3 tid = threadgroup_position_in_grid;
const int nq_tiles = (L + BQ - 1) / BQ;
int head;
int kv_head;
int q_tile;
if constexpr (GRID_ORD == 1) {
  kv_head = int(tid.z);
  head = kv_head * (HQ / HKV) + int(tid.x);
  q_tile = nq_tiles - 1 - int(tid.y);
} else if constexpr (GRID_ORD == 2) {
  head = int(tid.x);
  kv_head = head / (HQ / HKV);
  q_tile = nq_tiles - 1 - int(tid.y);
} else if constexpr (GRID_ORD == 3) {
  head = int(tid.y);
  kv_head = head / (HQ / HKV);
  q_tile = nq_tiles - 1 - int(tid.x);
} else if constexpr (GRID_ORD == 4) {
  head = int(tid.x);
  kv_head = head / (HQ / HKV);
  q_tile = int(tid.y);
} else if constexpr (GRID_ORD >= 5 && GRID_ORD <= 8) {
  constexpr int SWZ_Q = (GRID_ORD == 5) ? 4 : (GRID_ORD == 6) ? 8 : (GRID_ORD == 7) ? 64 : 128;
  constexpr int GQA = HQ / HKV;
  const int loc = int(tid.x);
  const int gqa_h = loc % GQA;
  const int q_in_strip = loc / GQA;
  kv_head = int(tid.y);
  head = kv_head * GQA + gqa_h;
  const int rev_q = int(tid.z) * SWZ_Q + q_in_strip;
  if (rev_q >= nq_tiles) return;
  q_tile = nq_tiles - 1 - rev_q;
} else if constexpr (GRID_ORD == 9) {
  constexpr int SWZ_Q = 16;
  constexpr int GQA = HQ / HKV;
  const int loc = int(tid.x);
  kv_head = int(tid.z);
  head = kv_head * GQA + (loc % GQA);
  const int rev_q = int(tid.y) * SWZ_Q + (loc / GQA);
  if (rev_q >= nq_tiles) return;
  q_tile = nq_tiles - 1 - rev_q;
} else if constexpr (GRID_ORD == 12 || GRID_ORD == 13) {
  constexpr int SWZ_Q = 8;
  constexpr int GQA = HQ / HKV;
  kv_head = int(tid.y);
  const int rev_q = int(tid.z) * SWZ_Q + int(tid.x);
  if (rev_q >= nq_tiles) return;
  q_tile = nq_tiles - 1 - rev_q;
  head = kv_head * GQA;
} else {
  head = int(tid.y);
  kv_head = head / (HQ / HKV);
  q_tile = int(tid.x);
}
const int q0 = q_tile * BQ;
const short sg = simdgroup_index_in_threadgroup;
constexpr short Q_SUB = BQ / kU;
short q_sub = sg;
if constexpr (GRID_ORD == 12 || GRID_ORD == 13) {
  const short gqa_h = sg / Q_SUB;
  q_sub = sg % Q_SUB;
  head += int(gqa_h);
}
const short tm = kU * q_sub;
const int qld = int(qq_strides[2]);
const int kld = int(kq_strides[2]);
#if PV_Q8
const int vld = int(vq_strides[2]);
const device int8_t* Qq = qq + head * qq_strides[1] + int64_t(q0 + tm) * qld;
const device int8_t* Kq = kq + kv_head * kq_strides[1];
const device int8_t* Vq = vq + kv_head * vq_strides[1];
#else
const int vld = int(v_strides[2]);
const device int8_t* Qq = qq + head * qq_strides[1] + int64_t(q0 + tm) * qld;
const device int8_t* Kq = kq + kv_head * kq_strides[1];
const device T* V = v + kv_head * v_strides[1];
#endif

const int NQ16 = (L + kU - 1) / kU;
const int NK = (S + BK - 1) / BK;
const int q_blk = min(q_tile * int(Q_SUB) + int(q_sub), NQ16 - 1);
#ifdef PER_ROW_Q
const bool per_row_q = (PER_ROW_Q != 0);
#else
// For all L >= 2, NQ16 = (L + 15) / 16 < L strictly; for L == 1 both modes index row 0 identically.
const bool per_row_q = (q_scale_ndim >= 2) || (int(q_scale_shape[0]) == HQ * L);
#endif
const int64_t ks_row = int64_t(kv_head) * NK;

otile_t Otile;
Otile.clear();
const short2 coord = otile_t::NAXFrag_t::get_coord();
const short sm = coord.y;
const short sn = coord.x;

int rows[kRowsPT];
float q_s[kRowsPT];
metal::vec<float, kRowsPT> max_score;
metal::vec<float, kRowsPT> sum_score;
OMLX_NAX_UNROLL
for (short i = 0; i < kRowsPT; ++i) {
  rows[i] = q0 + tm + sm + i * otile_t::kFragRowsJump;
  const bool ok = rows[i] < L;
  if (per_row_q) {
    q_s[i] = ok ? q_scale[int64_t(head) * L + rows[i]] : 0.0f;
  } else {
    q_s[i] = q_scale[int64_t(head) * NQ16 + q_blk];
  }
  max_score[i] = ok ? sinks[rows[i] * HQ + head] * LOG2E : 0.0f;
  sum_score[i] = 1.0f;
}

const int off = S - L;
const int first_diag = off + q0;
const int last_diag = off + min(q0 + BQ, L) - 1;
int first_key = WINDOW > 0 ? max(0, first_diag - WINDOW + 1) : 0;
first_key = max(first_key, start);
const int NK_aligned = S / BK;
const int kb_lo = first_key / BK;
const int kb_hi = min(NK, last_diag / BK + 1);
const int lim_rows_q = min(L - (q0 + tm), int(kU));
const int lim_rows_k = S - NK_aligned * BK;
const int srow_lo = q0 + tm;
const int srow_hi = min(q0 + tm + kU, L) - 1;
const float scale2 = scale * LOG2E;
Kq += int64_t(kb_lo) * BK * kld;
#if PV_Q8
Vq += int64_t(kb_lo) * BK * vld;
#else
V += int64_t(kb_lo) * BK * vld;
#endif

#if PV_Q8
#define ACCUM_PV(STILE, KB, IS_LAST_K) \
  do { \
    simdgroup_barrier(mem_flags::mem_none); \
    float p_scale[kRowsPT]; \
    float inv_p_scale[kRowsPT]; \
    OMLX_NAX_UNROLL \
    for (short ii = 0; ii < kRowsPT; ++ii) { \
      const short loc0 = ii * stile_t::kFragThrCols; \
      float m = 0.0f; \
      OMLX_NAX_UNROLL \
      for (short ik = 0; ik < TK; ++ik) { \
        const thread auto& st_fg = (STILE).frag_at(0, ik); \
        OMLX_NAX_UNROLL \
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) { \
          m = max(m, st_fg[loc0 + jj]); \
        } \
      } \
      m = max(m, simd_shuffle_xor(m, ushort(1))); \
      m = max(m, simd_shuffle_xor(m, ushort(8))); \
      p_scale[ii] = m > 0.0f ? precise::divide(m, 127.0f) : 0.0f; \
      inv_p_scale[ii] = m > 0.0f ? precise::divide(127.0f, m) : 0.0f; \
    } \
    omlx_nax::NAXTile<int8_t, 1, TK> Ptile_q8; \
    OMLX_NAX_UNROLL \
    for (short ik = 0; ik < TK; ++ik) { \
      const thread auto& st_fg = (STILE).frag_at(0, ik); \
      thread auto& pq_fg = Ptile_q8.frag_at(0, ik); \
      OMLX_NAX_UNROLL \
      for (short ii = 0; ii < kRowsPT; ++ii) { \
        const float inv_ps = inv_p_scale[ii]; \
        OMLX_NAX_UNROLL \
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) { \
          const short at = ii * stile_t::kFragThrCols + jj; \
          pq_fg[at] = int8_t(clamp(rint(st_fg[at] * inv_ps), 0.0f, 127.0f)); \
        } \
      } \
    } \
    const device float* vs_kb = v_scale + (ks_row + (KB)) * 8; \
    OMLX_NAX_UNROLL \
    for (short id = 0; id < TD; id += 2) { \
      if (!NO_PV_BAR && id == 4) { \
        threadgroup_barrier(mem_flags::mem_none); \
      } \
      sitile_t::frag_type Oi0(0); \
      sitile_t::frag_type Oi1(0); \
      OMLX_NAX_UNROLL \
      for (short ik = 0; ik < TK; ik++) { \
        omlx_nax::NAXTile<int8_t, 1, 2> Vtile; \
        const int off_v = ik * kU * vld + id * kU; \
        if (IS_LAST_K) { \
          Vtile.load_rows(Vq + off_v, vld, short(max(lim_rows_k - ik * kU, 0))); \
        } else { \
          Vtile.load(Vq + off_v, vld); \
        } \
        otile_t::NAXFrag_t::mma( \
            Oi0, Oi1, Ptile_q8.frag_at(0, ik), metal::false_type{}, \
            Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
      } \
      const float vs0 = vs_kb[id]; \
      const float vs1 = vs_kb[id + 1]; \
      thread auto& o0_fg = Otile.frag_at(0, id); \
      thread auto& o1_fg = Otile.frag_at(0, id + 1); \
      OMLX_NAX_UNROLL \
      for (short ii = 0; ii < kRowsPT; ++ii) { \
        const float s0 = p_scale[ii] * vs0; \
        const float s1 = p_scale[ii] * vs1; \
        OMLX_NAX_UNROLL \
        for (short jj = 0; jj < otile_t::kFragThrCols; ++jj) { \
          const short at = ii * otile_t::kFragThrCols + jj; \
          o0_fg[at] = fma(float(Oi0[at]), s0, o0_fg[at]); \
          o1_fg[at] = fma(float(Oi1[at]), s1, o1_fg[at]); \
        } \
      } \
    } \
    Vq += int64_t(BK) * vld; \
    Kq += int64_t(BK) * kld; \
  } while (0)
#elif PV_BF16
#if !NO_PV_BAR
#define PV_MID_BARRIER(id) \
  if ((id) == 4) { \
    threadgroup_barrier(mem_flags::mem_none); \
  }
#else
#define PV_MID_BARRIER(id)
#endif
#define ACCUM_PV(STILE, KB, IS_LAST_K) \
  do { \
    using pv_p_t = metal::conditional_t<metal::is_same_v<T, float>, bfloat, T>; \
    omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile; \
    OMLX_NAX_UNROLL \
    for (short ik = 0; ik < TK; ++ik) { \
      const thread auto& st_fg = (STILE).frag_at(0, ik); \
      thread auto& pt_fg = Ptile.frag_at(0, ik); \
      OMLX_NAX_UNROLL \
      for (short e = 0; e < stile_t::NAXFrag_t::kElemsPerFrag; ++e) { \
        pt_fg[e] = static_cast<pv_p_t>(st_fg[e]); \
      } \
    } \
    simdgroup_barrier(mem_flags::mem_none); \
    if constexpr (PV_IK_OUTER != 0) { \
      OMLX_NAX_UNROLL \
      for (short ik = 0; ik < TK; ik++) { \
        OMLX_NAX_UNROLL \
        for (short id = 0; id < TD; id += 2) { \
          PV_MID_BARRIER(id) \
          omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile; \
          const int off_v = ik * kU * vld + id * kU; \
          if (IS_LAST_K) { \
            Vtile.load_rows(V + off_v, vld, short(max(lim_rows_k - ik * kU, 0))); \
          } else { \
            Vtile.load(V + off_v, vld); \
          } \
          otile_t::NAXFrag_t::mma( \
              Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile.frag_at(0, ik), metal::false_type{}, \
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
        } \
      } \
    } else { \
      OMLX_NAX_UNROLL \
      for (short id = 0; id < TD; id += 2) { \
        PV_MID_BARRIER(id) \
        OMLX_NAX_UNROLL \
        for (short ik = 0; ik < TK; ik++) { \
          omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile; \
          const int off_v = ik * kU * vld + id * kU; \
          if (IS_LAST_K) { \
            Vtile.load_rows(V + off_v, vld, short(max(lim_rows_k - ik * kU, 0))); \
          } else { \
            Vtile.load(V + off_v, vld); \
          } \
          otile_t::NAXFrag_t::mma( \
              Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile.frag_at(0, ik), metal::false_type{}, \
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
        } \
      } \
    } \
    PV_END_BARRIER() \
    V += int64_t(BK) * vld; \
    Kq += int64_t(BK) * kld; \
  } while (0)
#else
#define ACCUM_PV(STILE, KB, IS_LAST_K) \
  do { \
    simdgroup_barrier(mem_flags::mem_none); \
    OMLX_NAX_UNROLL \
    for (short id = 0; id < TD; id += 2) { \
      if (!NO_PV_BAR && id == 4) { \
        threadgroup_barrier(mem_flags::mem_none); \
      } \
      OMLX_NAX_UNROLL \
      for (short ik = 0; ik < TK; ik++) { \
        omlx_nax::NAXTile<T, 1, 2> Vtile; \
        const int off_v = ik * kU * vld + id * kU; \
        if (IS_LAST_K) { \
          Vtile.load_rows(V + off_v, vld, short(max(lim_rows_k - ik * kU, 0))); \
        } else { \
          Vtile.load(V + off_v, vld); \
        } \
        otile_t::NAXFrag_t::mma( \
            Otile.frag_at(0, id), Otile.frag_at(0, id + 1), (STILE).frag_at(0, ik), metal::false_type{}, \
            Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
      } \
    } \
    V += int64_t(BK) * vld; \
    Kq += int64_t(BK) * kld; \
  } while (0)
#endif

constexpr short kFR = stile_t::kFragThrRows;
omlx_nax::NAXTile<int8_t, 1, TD> Qreg;
if constexpr (HOLD_Q != 0) {
  if (!ALIGN_Q && lim_rows_q < kU) {
    Qreg.load_rows(Qq, qld, short(max(lim_rows_q, 0)));
  } else {
    Qreg.load(Qq, qld);
  }
}

const bool q_full_tg = ALIGN_Q || (q0 + BQ <= L);
const int q_hi = min(q0 + BQ, L) - 1;
const int num_lo = (WINDOW > 0) ? max(0, off + q_hi - WINDOW + 1) : 0;
const int num_hi = off + q0 - R - (BK - 1);
int kb_plain_lo = max(kb_lo, max((start + BK - 1) / BK, (num_lo + BK - 1) / BK));
int kb_plain_hi = (num_hi >= 0) ? min(min(kb_hi, NK_aligned), num_hi / BK + 1) : kb_lo;
if (!q_full_tg || kb_plain_lo >= kb_plain_hi) {
  kb_plain_lo = kb_lo;
  kb_plain_hi = kb_lo;
}

// Phase 1+2: left-window / start boundary + pure plain interior (zero Rtile/Mup/bias regs;
// sharing one loop body avoids duplicating Q*K^T + Softmax + ACCUM_PV register/code pressure).
for (int kb = kb_lo; kb < kb_plain_hi; ) {
#if DT_PHASE2 && PV_BF16 && !PV_Q8
  if (kb >= kb_plain_lo && kb + 1 < kb_plain_hi) {
    using ext = metal::dextents<int32_t, 2>;
    using strides = metal::array<int32_t, 2>;
    using dtensor_i8 = metal::tensor<device int8_t, ext, metal::tensor_inline>;
    using dtensor_bf = metal::tensor<device T, ext, metal::tensor_inline>;
    constexpr auto dqk = mpp::tensor_ops::matmul2d_descriptor(
        16, 64, 128, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dpv = mpp::tensor_ops::matmul2d_descriptor(
        16, 128, 64, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<dqk, metal::execution_simdgroup> qk_op;
    mpp::tensor_ops::matmul2d<dpv, metal::execution_simdgroup> pv_op;
    dtensor_i8 tQ((device int8_t*)Qq, ext(128, 16), strides{1, qld});
    auto Qc = qk_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    Qc.load(tQ.template slice<128, 16>(0, 0));
    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(dtensor_i8((device int8_t*)nullptr, ext(128, 64)).template slice<128, 64>(0, 0));
    using vslice_t = decltype(dtensor_bf((device T*)nullptr, ext(128, 64)).template slice<128, 64>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    auto Oc = pv_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
    OMLX_NAX_UNROLL
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
      const auto oc_id = Oc.get_multidimensional_index(i);
      const short col = short(oc_id[0]);
      const short row = short(oc_id[1]);
      Oc[i] = Otile.frag_at(0, col >> 4)[(row >> 3) * 4 + (col & 3)];
    }
    while (kb + 1 < kb_plain_hi) {
      dtensor_i8 tK((device int8_t*)Kq, ext(128, 64), strides{1, kld});
      auto ks = tK.template slice<128, 64>(0, 0);
      auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, int>();
      OMLX_NAX_UNROLL
      for (uint16_t i = 0; i < Sc.get_capacity(); ++i) Sc[i] = 0;
      qk_op.run(Qc, ks, Sc);

      const float ks0 = k_scale[ks_row + kb] * scale2;
      const float ks1 = k_scale[ks_row + kb + 1] * scale2;
      const float qk_s0[2] = { q_s[0] * ks0, q_s[0] * ks1 };
      const float qk_s1[2] = { q_s[1] * ks0, q_s[1] * ks1 };
      float mx[2] = { max_score[0], max_score[1] };
      OMLX_NAX_UNROLL
      for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
        const auto sc_id = Sc.get_multidimensional_index(i);
        const short ii = short(sc_id[1]) >> 3;
        const short hi = short(sc_id[0]) >> 5;
        mx[ii] = metal::max(mx[ii], float(Sc[i]) * (ii == 0 ? qk_s0[hi] : qk_s1[hi]));
      }
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < 2; ++ii) {
        mx[ii] = metal::max(mx[ii], simd_shuffle_xor(mx[ii], ushort(1)));
        mx[ii] = metal::max(mx[ii], simd_shuffle_xor(mx[ii], ushort(8)));
      }
      if (simd_any(mx[0] > max_score[0] || mx[1] > max_score[1])) {
        float factor[2];
        OMLX_NAX_UNROLL
        for (short ii = 0; ii < 2; ++ii) {
          factor[ii] = fast::exp2(max_score[ii] - mx[ii]);
          max_score[ii] = mx[ii];
          sum_score[ii] *= factor[ii];
        }
        OMLX_NAX_UNROLL
        for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
          Oc[i] *= factor[short(Oc.get_multidimensional_index(i)[1]) >> 3];
        }
      }
      auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
      float sum_thr[2] = { 0.0f, 0.0f };
      OMLX_NAX_UNROLL
      for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
        const auto sc_id = Sc.get_multidimensional_index(i);
        const short ii = short(sc_id[1]) >> 3;
        const short hi = short(sc_id[0]) >> 5;
        const float p = fast::exp2(float(Sc[i]) * (ii == 0 ? qk_s0[hi] : qk_s1[hi]) - max_score[ii]);
        Ph[i] = T(p);
        sum_thr[ii] += p;
      }
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < 2; ++ii) {
        sum_thr[ii] += simd_shuffle_xor(sum_thr[ii], ushort(1));
        sum_thr[ii] += simd_shuffle_xor(sum_thr[ii], ushort(8));
        sum_score[ii] += sum_thr[ii];
      }
      auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
      dtensor_bf tV((device T*)V, ext(128, 64), strides{1, vld});
      auto vs = tV.template slice<128, 64>(0, 0);
      pv_op.run(Pc, vs, Oc);
      V += int64_t(2 * BK) * vld;
      Kq += int64_t(2 * BK) * kld;
      kb += 2;
    }
    OMLX_NAX_UNROLL
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
      const auto oc_id = Oc.get_multidimensional_index(i);
      const short col = short(oc_id[0]);
      const short row = short(oc_id[1]);
      Otile.frag_at(0, col >> 4)[(row >> 3) * 4 + (col & 3)] = Oc[i];
    }
    continue;
  }
#elif PAIR_K_OPT && PV_BF16
  if (kb >= kb_plain_lo && kb + 1 < kb_plain_hi) {
    sitile_t Si0;
    sitile_t Si1;
    Si0.clear();
    Si1.clear();

    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; id++) {
        omlx_nax::NAXTile<int8_t, 1, 1> Qtile;
        if constexpr (HOLD_Q != 0) {
          Qtile.frag_at(0, 0) = Qreg.frag_at(0, id);
        } else {
          Qtile.load(Qq + id * kU, qld);
        }
        const int off_k = ik * kU * kld + id * kU;
        {
          omlx_nax::NAXTile<int8_t, 2, 1> Ktile0;
          Ktile0.load(Kq + off_k, kld);
          sitile_t::NAXFrag_t::mma(
              Si0.frag_at(0, ik), Si0.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
              Ktile0.frag_at(0, 0), Ktile0.frag_at(1, 0), metal::true_type{});
        }
        {
          omlx_nax::NAXTile<int8_t, 2, 1> Ktile1;
          Ktile1.load(Kq + int64_t(BK) * kld + off_k, kld);
          sitile_t::NAXFrag_t::mma(
              Si1.frag_at(0, ik), Si1.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
              Ktile1.frag_at(0, 0), Ktile1.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    const float ks0 = k_scale[ks_row + kb] * scale2;
    const float ks1 = k_scale[ks_row + kb + 1] * scale2;
    const float qk_s00 = q_s[0] * ks0;
    const float qk_s01 = q_s[1] * ks0;
    const float qk_s10 = q_s[0] * ks1;
    const float qk_s11 = q_s[1] * ks1;

    // Reduce row max directly from int32 Si0/Si1 before casting to Ptile0/Ptile1 (zero Stile0/Stile1 VGPRs).
    metal::vec<float, kRowsPT> new_max;
#if PV_SKIP
    metal::vec<float, kRowsPT> m0_row;
    metal::vec<float, kRowsPT> m1_row;
#endif
    OMLX_NAX_UNROLL
    for (short ii = 0; ii < kRowsPT; ++ii) {
      const short loc0 = ii * stile_t::kFragThrCols;
      const float qk0 = (ii == 0) ? qk_s00 : qk_s01;
      const float qk1 = (ii == 0) ? qk_s10 : qk_s11;
      int mi0 = Si0.frag_at(0, 0)[loc0];
      int mi1 = Si1.frag_at(0, 0)[loc0];
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ++ik) {
        const thread auto& si0_fg = Si0.frag_at(0, ik);
        const thread auto& si1_fg = Si1.frag_at(0, ik);
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
          mi0 = max(mi0, si0_fg[loc0 + jj]);
          mi1 = max(mi1, si1_fg[loc0 + jj]);
        }
      }
#if PV_SKIP
      float m0 = float(mi0) * qk0;
      float m1 = float(mi1) * qk1;
      m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
      m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
      m0_row[ii] = m0;
      m1_row[ii] = m1;
      new_max[ii] = max(max_score[ii], max(m0, m1));
#else
      float m_thr = max(float(mi0) * qk0, float(mi1) * qk1);
      m_thr = max(m_thr, simd_shuffle_xor(m_thr, ushort(1)));
      m_thr = max(m_thr, simd_shuffle_xor(m_thr, ushort(8)));
      new_max[ii] = max(max_score[ii], m_thr);
#endif
    }

#if RESCALE_SKIP
    const bool do_rescale = simd_any(new_max[0] > max_score[0] || new_max[1] > max_score[1]);
    if (do_rescale) {
      metal::vec<float, kRowsPT> factor;
      OMLX_NAX_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
        sum_score[i] = sum_score[i] * factor[i];
      }
      PV_END_BARRIER()
      Otile.template row_bin_op<omlx_nax::MulOp>(factor);
      PV_END_BARRIER()
    }
#else
    {
      metal::vec<float, kRowsPT> factor;
      OMLX_NAX_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
        sum_score[i] = sum_score[i] * factor[i];
      }
      Otile.template row_bin_op<omlx_nax::MulOp>(factor);
    }
#endif

    // Cast Si0 -> Ptile0 before touching Si1 -> Ptile1 so Si0 dies early.
    using pv_p_t = metal::conditional_t<metal::is_same_v<T, float>, bfloat, T>;
#if defined(TRIM_PTILE) && TRIM_PTILE != 0
#define TRIM_ACCUM_PV(PTILE, VPTR) \
  do { \
    simdgroup_barrier(mem_flags::mem_none); \
    if constexpr (PV_IK_OUTER != 0) { \
      OMLX_NAX_UNROLL \
      for (short ik = 0; ik < TK; ik++) { \
        OMLX_NAX_UNROLL \
        for (short id = 0; id < TD; id += 2) { \
          PV_MID_BARRIER(id) \
          const int off_v = ik * kU * vld + id * kU; \
          omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile; \
          Vtile.load((VPTR) + off_v, vld); \
          otile_t::NAXFrag_t::mma( \
              Otile.frag_at(0, id), Otile.frag_at(0, id + 1), (PTILE).frag_at(0, ik), metal::false_type{}, \
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
        } \
      } \
    } else { \
      OMLX_NAX_UNROLL \
      for (short id = 0; id < TD; id += 2) { \
        PV_MID_BARRIER(id) \
        OMLX_NAX_UNROLL \
        for (short ik = 0; ik < TK; ik++) { \
          const int off_v = ik * kU * vld + id * kU; \
          omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile; \
          Vtile.load((VPTR) + off_v, vld); \
          otile_t::NAXFrag_t::mma( \
              Otile.frag_at(0, id), Otile.frag_at(0, id + 1), (PTILE).frag_at(0, ik), metal::false_type{}, \
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{}); \
        } \
      } \
    } \
  } while (0)
    metal::vec<float, kRowsPT> sum_thr(0.0f);
#if PV_SKIP
    constexpr float kPvSkipLog2 = -30.0f;
    const bool skip0 = simd_all((m0_row[0] - new_max[0]) < kPvSkipLog2 && (m0_row[1] - new_max[1]) < kPvSkipLog2);
    const bool skip1 = simd_all((m1_row[0] - new_max[0]) < kPvSkipLog2 && (m1_row[1] - new_max[1]) < kPvSkipLog2);
    if (!skip0)
#endif
    {
      omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile0;
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ++ik) {
        const thread auto& si0_fg = Si0.frag_at(0, ik);
        thread auto& pt0_fg = Ptile0.frag_at(0, ik);
        OMLX_NAX_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          const float qk0 = (ii == 0) ? qk_s00 : qk_s01;
          const float nm = new_max[ii];
          const short loc0 = ii * stile_t::kFragThrCols;
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
            const float pval = fast::exp2(fma(float(si0_fg[loc0 + jj]), qk0, -nm));
            sum_thr[ii] += pval;
            pt0_fg[loc0 + jj] = static_cast<pv_p_t>(pval);
          }
        }
      }
      TRIM_ACCUM_PV(Ptile0, V);
    }
#if PV_SKIP
    if (!skip1)
#endif
    {
      omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile1;
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ++ik) {
        const thread auto& si1_fg = Si1.frag_at(0, ik);
        thread auto& pt1_fg = Ptile1.frag_at(0, ik);
        OMLX_NAX_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          const float qk1 = (ii == 0) ? qk_s10 : qk_s11;
          const float nm = new_max[ii];
          const short loc0 = ii * stile_t::kFragThrCols;
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
            const float pval = fast::exp2(fma(float(si1_fg[loc0 + jj]), qk1, -nm));
            sum_thr[ii] += pval;
            pt1_fg[loc0 + jj] = static_cast<pv_p_t>(pval);
          }
        }
      }
      TRIM_ACCUM_PV(Ptile1, V + int64_t(BK) * vld);
    }
#if PV_SKIP
    if (!skip0 || !skip1)
#endif
    {
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        float s_thr = sum_thr[ii];
        s_thr += simd_shuffle_xor(s_thr, ushort(1));
        s_thr += simd_shuffle_xor(s_thr, ushort(8));
        sum_score[ii] += s_thr;
      }
    }
#undef TRIM_ACCUM_PV
#else
    omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile0;
    metal::vec<float, kRowsPT> sum_thr(0.0f);
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      const thread auto& si0_fg = Si0.frag_at(0, ik);
      thread auto& pt0_fg = Ptile0.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        const float qk0 = (ii == 0) ? qk_s00 : qk_s01;
        const float nm = new_max[ii];
        const short loc0 = ii * stile_t::kFragThrCols;
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
          const float pval = fast::exp2(fma(float(si0_fg[loc0 + jj]), qk0, -nm));
          sum_thr[ii] += pval;
          pt0_fg[loc0 + jj] = static_cast<pv_p_t>(pval);
        }
      }
    }

    omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile1;
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      const thread auto& si1_fg = Si1.frag_at(0, ik);
      thread auto& pt1_fg = Ptile1.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        const float qk1 = (ii == 0) ? qk_s10 : qk_s11;
        const float nm = new_max[ii];
        const short loc0 = ii * stile_t::kFragThrCols;
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
          const float pval = fast::exp2(fma(float(si1_fg[loc0 + jj]), qk1, -nm));
          sum_thr[ii] += pval;
          pt1_fg[loc0 + jj] = static_cast<pv_p_t>(pval);
        }
      }
    }

    OMLX_NAX_UNROLL
    for (short ii = 0; ii < kRowsPT; ++ii) {
      float s_thr = sum_thr[ii];
      s_thr += simd_shuffle_xor(s_thr, ushort(1));
      s_thr += simd_shuffle_xor(s_thr, ushort(8));
      sum_score[ii] += s_thr;
    }

    simdgroup_barrier(mem_flags::mem_none);
    if constexpr (PV_IK_OUTER != 0) {
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        OMLX_NAX_UNROLL
        for (short id = 0; id < TD; id += 2) {
#if !NO_PV_BAR
          if (id == 4) {
            threadgroup_barrier(mem_flags::mem_none);
          }
#endif
          const int off_v = ik * kU * vld + id * kU;
          {
            omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile0;
            Vtile0.load(V + off_v, vld);
            otile_t::NAXFrag_t::mma(
                Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile0.frag_at(0, ik), metal::false_type{},
                Vtile0.frag_at(0, 0), Vtile0.frag_at(0, 1), metal::false_type{});
          }
          {
            omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile1;
            Vtile1.load(V + int64_t(BK) * vld + off_v, vld);
            otile_t::NAXFrag_t::mma(
                Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile1.frag_at(0, ik), metal::false_type{},
                Vtile1.frag_at(0, 0), Vtile1.frag_at(0, 1), metal::false_type{});
          }
        }
      }
    } else {
      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id += 2) {
#if !NO_PV_BAR
        if (id == 4) {
          threadgroup_barrier(mem_flags::mem_none);
        }
#endif
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const int off_v = ik * kU * vld + id * kU;
          {
            omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile0;
            Vtile0.load(V + off_v, vld);
            otile_t::NAXFrag_t::mma(
                Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile0.frag_at(0, ik), metal::false_type{},
                Vtile0.frag_at(0, 0), Vtile0.frag_at(0, 1), metal::false_type{});
          }
          {
            omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile1;
            Vtile1.load(V + int64_t(BK) * vld + off_v, vld);
            otile_t::NAXFrag_t::mma(
                Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile1.frag_at(0, ik), metal::false_type{},
                Vtile1.frag_at(0, 0), Vtile1.frag_at(0, 1), metal::false_type{});
          }
        }
      }
    }
#endif
    PV_END_BARRIER()
    V += int64_t(2 * BK) * vld;
    Kq += int64_t(2 * BK) * kld;
    kb += 2;
    continue;
  }
#elif PAIR_K_OPT && PV_Q8
  if (kb >= kb_plain_lo && kb + 1 < kb_plain_hi) {
    sitile_t Si0;
    sitile_t Si1;
    Si0.clear();
    Si1.clear();

    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; id++) {
        omlx_nax::NAXTile<int8_t, 1, 1> Qtile;
        if constexpr (HOLD_Q != 0) {
          Qtile.frag_at(0, 0) = Qreg.frag_at(0, id);
        } else {
          Qtile.load(Qq + id * kU, qld);
        }
        const int off_k = ik * kU * kld + id * kU;
        {
          omlx_nax::NAXTile<int8_t, 2, 1> Ktile0;
          Ktile0.load(Kq + off_k, kld);
          sitile_t::NAXFrag_t::mma(
              Si0.frag_at(0, ik), Si0.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
              Ktile0.frag_at(0, 0), Ktile0.frag_at(1, 0), metal::true_type{});
        }
        {
          omlx_nax::NAXTile<int8_t, 2, 1> Ktile1;
          Ktile1.load(Kq + int64_t(BK) * kld + off_k, kld);
          sitile_t::NAXFrag_t::mma(
              Si1.frag_at(0, ik), Si1.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
              Ktile1.frag_at(0, 0), Ktile1.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    const float ks0 = k_scale[ks_row + kb] * scale2;
    const float ks1 = k_scale[ks_row + kb + 1] * scale2;
    const float qk_s00 = q_s[0] * ks0;
    const float qk_s01 = q_s[1] * ks0;
    const float qk_s10 = q_s[0] * ks1;
    const float qk_s11 = q_s[1] * ks1;

    metal::vec<float, kRowsPT> m0_row;
    metal::vec<float, kRowsPT> m1_row;
    metal::vec<float, kRowsPT> new_max;
    OMLX_NAX_UNROLL
    for (short ii = 0; ii < kRowsPT; ++ii) {
      const short loc0 = ii * stile_t::kFragThrCols;
      const float qk0 = (ii == 0) ? qk_s00 : qk_s01;
      const float qk1 = (ii == 0) ? qk_s10 : qk_s11;
      int mi0 = Si0.frag_at(0, 0)[loc0];
      int mi1 = Si1.frag_at(0, 0)[loc0];
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ++ik) {
        const thread auto& si0_fg = Si0.frag_at(0, ik);
        const thread auto& si1_fg = Si1.frag_at(0, ik);
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
          mi0 = max(mi0, si0_fg[loc0 + jj]);
          mi1 = max(mi1, si1_fg[loc0 + jj]);
        }
      }
      float m0 = float(mi0) * qk0;
      float m1 = float(mi1) * qk1;
      m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
      m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(1)));
      m1 = max(m1, simd_shuffle_xor(m1, ushort(8)));
      m0_row[ii] = m0;
      m1_row[ii] = m1;
      new_max[ii] = max(max_score[ii], max(m0, m1));
    }

#if RESCALE_SKIP
    const bool do_rescale = simd_any(new_max[0] > max_score[0] || new_max[1] > max_score[1]);
    if (do_rescale) {
      metal::vec<float, kRowsPT> factor;
      OMLX_NAX_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
        sum_score[i] = sum_score[i] * factor[i];
      }
      PV_END_BARRIER()
      Otile.template row_bin_op<omlx_nax::MulOp>(factor);
      PV_END_BARRIER()
    }
#else
    {
      metal::vec<float, kRowsPT> factor;
      OMLX_NAX_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        factor[i] = fast::exp2(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
        sum_score[i] = sum_score[i] * factor[i];
      }
      Otile.template row_bin_op<omlx_nax::MulOp>(factor);
    }
#endif

    constexpr float kLog2_127 = 6.98868468657f;
    constexpr float kInv127 = 1.0f / 127.0f;
    metal::vec<float, kRowsPT> sum_thr(0.0f);
#if PV_SKIP
    constexpr float kPvSkipLog2 = -30.0f;
    const bool skip0 = simd_all((m0_row[0] - new_max[0]) < kPvSkipLog2 && (m0_row[1] - new_max[1]) < kPvSkipLog2);
    const bool skip1 = simd_all((m1_row[0] - new_max[0]) < kPvSkipLog2 && (m1_row[1] - new_max[1]) < kPvSkipLog2);
    if (!skip0)
#endif
    {
      metal::vec<float, kRowsPT> p_scale0;
      omlx_nax::NAXTile<int8_t, 1, TK> Ptile0;
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        p_scale0[ii] = fast::exp2(m0_row[ii] - new_max[ii]) * kInv127;
      }
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        const float qk0 = (ii == 0) ? qk_s00 : qk_s01;
        const float shift0 = kLog2_127 - m0_row[ii];
        const short loc0 = ii * stile_t::kFragThrCols;
        float pq_sum = 0.0f;
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          const thread auto& si0_fg = Si0.frag_at(0, ik);
          thread auto& pt0_fg = Ptile0.frag_at(0, ik);
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
            const float pq_f = fast::exp2(float(si0_fg[loc0 + jj]) * qk0 + shift0);
            pq_sum += pq_f;
            pt0_fg[loc0 + jj] = int8_t(clamp(rint(pq_f), 0.0f, 127.0f));
          }
        }
        sum_thr[ii] += pq_sum * p_scale0[ii];
      }
      simdgroup_barrier(mem_flags::mem_none);
      const device float* vs_kb0 = v_scale + (ks_row + kb) * 8;
      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id += 2) {
#if !NO_PV_BAR
        if (id == 4) {
          threadgroup_barrier(mem_flags::mem_none);
        }
#endif
        sitile_t::frag_type Oi0(0);
        sitile_t::frag_type Oi1(0);
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          omlx_nax::NAXTile<int8_t, 1, 2> Vtile;
          const int off_v = ik * kU * vld + id * kU;
          Vtile.load(Vq + off_v, vld);
          otile_t::NAXFrag_t::mma(
              Oi0, Oi1, Ptile0.frag_at(0, ik), metal::false_type{},
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
        const float vs0 = vs_kb0[id];
        const float vs1 = vs_kb0[id + 1];
        thread auto& o0_fg = Otile.frag_at(0, id);
        thread auto& o1_fg = Otile.frag_at(0, id + 1);
        OMLX_NAX_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          const float s0 = p_scale0[ii] * vs0;
          const float s1 = p_scale0[ii] * vs1;
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < otile_t::kFragThrCols; ++jj) {
            const short at = ii * otile_t::kFragThrCols + jj;
            o0_fg[at] = fma(float(Oi0[at]), s0, o0_fg[at]);
            o1_fg[at] = fma(float(Oi1[at]), s1, o1_fg[at]);
          }
        }
      }
    }
#if PV_SKIP
    if (!skip1)
#endif
    {
      metal::vec<float, kRowsPT> p_scale1;
      omlx_nax::NAXTile<int8_t, 1, TK> Ptile1;
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        p_scale1[ii] = fast::exp2(m1_row[ii] - new_max[ii]) * kInv127;
      }
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        const float qk1 = (ii == 0) ? qk_s10 : qk_s11;
        const float shift1 = kLog2_127 - m1_row[ii];
        const short loc0 = ii * stile_t::kFragThrCols;
        float pq_sum = 0.0f;
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          const thread auto& si1_fg = Si1.frag_at(0, ik);
          thread auto& pt1_fg = Ptile1.frag_at(0, ik);
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
            const float pq_f = fast::exp2(float(si1_fg[loc0 + jj]) * qk1 + shift1);
            pq_sum += pq_f;
            pt1_fg[loc0 + jj] = int8_t(clamp(rint(pq_f), 0.0f, 127.0f));
          }
        }
        sum_thr[ii] += pq_sum * p_scale1[ii];
      }
      simdgroup_barrier(mem_flags::mem_none);
      const device int8_t* Vq1 = Vq + int64_t(BK) * vld;
      const device float* vs_kb1 = v_scale + (ks_row + kb + 1) * 8;
      OMLX_NAX_UNROLL
      for (short id = 0; id < TD; id += 2) {
#if !NO_PV_BAR
        if (id == 4) {
          threadgroup_barrier(mem_flags::mem_none);
        }
#endif
        sitile_t::frag_type Oi0(0);
        sitile_t::frag_type Oi1(0);
        OMLX_NAX_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          omlx_nax::NAXTile<int8_t, 1, 2> Vtile;
          const int off_v = ik * kU * vld + id * kU;
          Vtile.load(Vq1 + off_v, vld);
          otile_t::NAXFrag_t::mma(
              Oi0, Oi1, Ptile1.frag_at(0, ik), metal::false_type{},
              Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
        const float vs0 = vs_kb1[id];
        const float vs1 = vs_kb1[id + 1];
        thread auto& o0_fg = Otile.frag_at(0, id);
        thread auto& o1_fg = Otile.frag_at(0, id + 1);
        OMLX_NAX_UNROLL
        for (short ii = 0; ii < kRowsPT; ++ii) {
          const float s0 = p_scale1[ii] * vs0;
          const float s1 = p_scale1[ii] * vs1;
          OMLX_NAX_UNROLL
          for (short jj = 0; jj < otile_t::kFragThrCols; ++jj) {
            const short at = ii * otile_t::kFragThrCols + jj;
            o0_fg[at] = fma(float(Oi0[at]), s0, o0_fg[at]);
            o1_fg[at] = fma(float(Oi1[at]), s1, o1_fg[at]);
          }
        }
      }
    }
#if PV_SKIP
    if (!skip0 || !skip1)
#endif
    {
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kRowsPT; ++ii) {
        float s_thr = sum_thr[ii];
        s_thr += simd_shuffle_xor(s_thr, ushort(1));
        s_thr += simd_shuffle_xor(s_thr, ushort(8));
        sum_score[ii] += s_thr;
      }
    }
    PV_END_BARRIER()
    Vq += int64_t(2 * BK) * vld;
    Kq += int64_t(2 * BK) * kld;
    kb += 2;
    continue;
  }
#elif PAIR_K && PV_BF16
  if (kb >= kb_plain_lo && kb + 1 < kb_plain_hi) {
    sitile_t Si0;
    sitile_t Si1;
    Si0.clear();
    Si1.clear();

    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; id++) {
        omlx_nax::NAXTile<int8_t, 1, 1> Qtile;
        omlx_nax::NAXTile<int8_t, 2, 1> Ktile0;
        omlx_nax::NAXTile<int8_t, 2, 1> Ktile1;
        if constexpr (HOLD_Q != 0) {
          Qtile.frag_at(0, 0) = Qreg.frag_at(0, id);
        } else {
          Qtile.load(Qq + id * kU, qld);
        }
        const int off_k = ik * kU * kld + id * kU;
        Ktile0.load(Kq + off_k, kld);
        Ktile1.load(Kq + int64_t(BK) * kld + off_k, kld);
        sitile_t::NAXFrag_t::mma(
            Si0.frag_at(0, ik), Si0.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
            Ktile0.frag_at(0, 0), Ktile0.frag_at(1, 0), metal::true_type{});
        sitile_t::NAXFrag_t::mma(
            Si1.frag_at(0, ik), Si1.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
            Ktile1.frag_at(0, 0), Ktile1.frag_at(1, 0), metal::true_type{});
      }
    }

    const float ks0 = k_scale[ks_row + kb] * scale2;
    const float ks1 = k_scale[ks_row + kb + 1] * scale2;
    const float qk_s00 = q_s[0] * ks0;
    const float qk_s01 = q_s[1] * ks0;
    const float qk_s10 = q_s[0] * ks1;
    const float qk_s11 = q_s[1] * ks1;
    stile_t Stile0;
    stile_t Stile1;
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      const thread auto& si0_fg = Si0.frag_at(0, ik);
      const thread auto& si1_fg = Si1.frag_at(0, ik);
      thread auto& st0_fg = Stile0.frag_at(0, ik);
      thread auto& st1_fg = Stile1.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
        st0_fg[jj] = float(si0_fg[jj]) * qk_s00;
        st0_fg[stile_t::kFragThrCols + jj] = float(si0_fg[stile_t::kFragThrCols + jj]) * qk_s01;
        st1_fg[jj] = float(si1_fg[jj]) * qk_s10;
        st1_fg[stile_t::kFragThrCols + jj] = float(si1_fg[stile_t::kFragThrCols + jj]) * qk_s11;
      }
    }

    metal::vec<float, kRowsPT> new_max;
    metal::vec<float, kRowsPT> factor;
    OMLX_NAX_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      new_max[i] = max_score[i];
    }
    Stile0.template row_reduce<omlx_nax::MaxOp>(new_max);
    Stile1.template row_reduce<omlx_nax::MaxOp>(new_max);
    Stile0.template row_bin_op<omlx_nax::ExpSubOp>(new_max);
    Stile1.template row_bin_op<omlx_nax::ExpSubOp>(new_max);
    OMLX_NAX_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
      sum_score[i] = sum_score[i] * factor[i];
    }
    Stile0.template row_reduce<omlx_nax::SumOp>(sum_score);
    Stile1.template row_reduce<omlx_nax::SumOp>(sum_score);
    Otile.template row_bin_op<omlx_nax::MulOp>(factor);

    using pv_p_t = metal::conditional_t<metal::is_same_v<T, float>, bfloat, T>;
    omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile0;
    omlx_nax::NAXTile<pv_p_t, 1, TK> Ptile1;
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ++ik) {
      const thread auto& st0_fg = Stile0.frag_at(0, ik);
      const thread auto& st1_fg = Stile1.frag_at(0, ik);
      thread auto& pt0_fg = Ptile0.frag_at(0, ik);
      thread auto& pt1_fg = Ptile1.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short e = 0; e < stile_t::NAXFrag_t::kElemsPerFrag; ++e) {
        pt0_fg[e] = static_cast<pv_p_t>(st0_fg[e]);
        pt1_fg[e] = static_cast<pv_p_t>(st1_fg[e]);
      }
    }
    simdgroup_barrier(mem_flags::mem_none);
    OMLX_NAX_UNROLL
    for (short id = 0; id < TD; id += 2) {
#if !NO_PV_BAR
      if (id == 4) {
        threadgroup_barrier(mem_flags::mem_none);
      }
#endif
      OMLX_NAX_UNROLL
      for (short ik = 0; ik < TK; ik++) {
        omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile0;
        omlx_nax::NAXTile<pv_p_t, 1, 2> Vtile1;
        const int off_v = ik * kU * vld + id * kU;
        Vtile0.load(V + off_v, vld);
        Vtile1.load(V + int64_t(BK) * vld + off_v, vld);
        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile0.frag_at(0, ik), metal::false_type{},
            Vtile0.frag_at(0, 0), Vtile0.frag_at(0, 1), metal::false_type{});
        otile_t::NAXFrag_t::mma(
            Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Ptile1.frag_at(0, ik), metal::false_type{},
            Vtile1.frag_at(0, 0), Vtile1.frag_at(0, 1), metal::false_type{});
      }
    }
    V += int64_t(2 * BK) * vld;
    Kq += int64_t(2 * BK) * kld;
    kb += 2;
    continue;
  }
#endif
  sitile_t Si;
  Si.clear();

  OMLX_NAX_UNROLL
  for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
    for (short id = 0; id < TD; id++) {
      omlx_nax::NAXTile<int8_t, 1, 1> Qtile;
      omlx_nax::NAXTile<int8_t, 2, 1> Ktile;
      if constexpr (HOLD_Q != 0) {
        Qtile.frag_at(0, 0) = Qreg.frag_at(0, id);
      } else {
        Qtile.load(Qq + id * kU, qld);
      }
      const int off_k = ik * kU * kld + id * kU;
      Ktile.load(Kq + off_k, kld);
      sitile_t::NAXFrag_t::mma(
          Si.frag_at(0, ik), Si.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
          Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
    }
  }

  const float ks = k_scale[ks_row + kb] * scale2;
  const float qk_s0 = q_s[0] * ks;
  const float qk_s1 = q_s[1] * ks;
  stile_t Stile;
  OMLX_NAX_UNROLL
  for (short ik = 0; ik < TK; ++ik) {
    const thread auto& si_fg = Si.frag_at(0, ik);
    thread auto& st_fg = Stile.frag_at(0, ik);
    OMLX_NAX_UNROLL
    for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
      st_fg[jj] = float(si_fg[jj]) * qk_s0;
      st_fg[stile_t::kFragThrCols + jj] = float(si_fg[stile_t::kFragThrCols + jj]) * qk_s1;
    }
  }

  if (kb < kb_plain_lo) {
    const int c_lo = kb * BK;
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& fg = Stile.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
        const int r = rows[ii];
        const int c0 = c_lo + ik * kU + sn;
        const int d0 = off + r - c0;
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
          const int c = c0 + jj;
          const int d = d0 - jj;
          const bool visible = r < L && c < S && d >= 0 && c >= start && (WINDOW == 0 || d < WINDOW);
          const short at = ii * stile_t::kFragThrCols + jj;
          fg[at] = visible ? fg[at] : INK_MASKED;
        }
      }
    }
  }

  metal::vec<float, kRowsPT> new_max;
  metal::vec<float, kRowsPT> factor;
  OMLX_NAX_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    new_max[i] = max_score[i];
  }
  Stile.template row_reduce<omlx_nax::MaxOp>(new_max);
  Stile.template row_bin_op<omlx_nax::ExpSubOp>(new_max);
#if RESCALE_SKIP
  const bool do_rescale = simd_any(new_max[0] > max_score[0] || new_max[1] > max_score[1]);
  if (do_rescale) {
    OMLX_NAX_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    PV_END_BARRIER()
    Otile.template row_bin_op<omlx_nax::MulOp>(factor);
    PV_END_BARRIER()
  } else {
    OMLX_NAX_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = 1.0f;
    }
  }
  OMLX_NAX_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    sum_score[i] = sum_score[i] * factor[i];
  }
  Stile.template row_reduce<omlx_nax::SumOp>(sum_score);
#else
  OMLX_NAX_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    factor[i] = fast::exp2(max_score[i] - new_max[i]);
    max_score[i] = new_max[i];
    sum_score[i] = sum_score[i] * factor[i];
  }
  Stile.template row_reduce<omlx_nax::SumOp>(sum_score);
  Otile.template row_bin_op<omlx_nax::MulOp>(factor);
#endif

  ACCUM_PV(Stile, kb, false);
  kb += 1;
}

// Phase 3: causal / relative-bias / ragged-tail blocks (load Rtile and init Mup only if needed).
if (kb_plain_hi < kb_hi) {
  omlx_nax::NAXTile<T, 1, 1> Rtile;
  {
    const device T* rs = rel + (int64_t(q0 + tm) * HQ + head) * 16;
    if (!ALIGN_Q && lim_rows_q < kU) {
      Rtile.load_rows(rs, HQ * 16, short(max(lim_rows_q, 0)));
    } else {
      Rtile.load(rs, HQ * 16);
    }
#if INTERIOR_FAST
    OMLX_NAX_UNROLL
    for (short e = 0; e < omlx_nax::NAXTile<T, 1, 1>::NAXFrag_t::kElemsPerFrag; ++e) {
      Rtile.frag_at(0, 0)[e] = static_cast<T>(float(Rtile.frag_at(0, 0)[e]) * LOG2E);
    }
#endif
  }
  omlx_nax::NAXTile<float, 1, 1> Mup;
  Mup.clear();

#if RESCALE_SKIP
#define PHASE3_SOFTMAX(STILE) \
  do { \
    metal::vec<float, kRowsPT> new_max; \
    metal::vec<float, kRowsPT> factor; \
    OMLX_NAX_UNROLL \
    for (short i = 0; i < kRowsPT; ++i) { \
      new_max[i] = max_score[i]; \
    } \
    (STILE).template row_reduce<omlx_nax::MaxOp>(new_max); \
    (STILE).template row_bin_op<omlx_nax::ExpSubOp>(new_max); \
    const bool do_rescale = simd_any(new_max[0] > max_score[0] || new_max[1] > max_score[1]); \
    if (do_rescale) { \
      OMLX_NAX_UNROLL \
      for (short i = 0; i < kRowsPT; ++i) { \
        factor[i] = fast::exp2(max_score[i] - new_max[i]); \
        max_score[i] = new_max[i]; \
      } \
      PV_END_BARRIER() \
      Otile.template row_bin_op<omlx_nax::MulOp>(factor); \
      PV_END_BARRIER() \
    } else { \
      OMLX_NAX_UNROLL \
      for (short i = 0; i < kRowsPT; ++i) { \
        factor[i] = 1.0f; \
      } \
    } \
    OMLX_NAX_UNROLL \
    for (short i = 0; i < kRowsPT; ++i) { \
      sum_score[i] = sum_score[i] * factor[i]; \
    } \
    (STILE).template row_reduce<omlx_nax::SumOp>(sum_score); \
  } while (0)
#else
#define PHASE3_SOFTMAX(STILE) \
  do { \
    metal::vec<float, kRowsPT> new_max; \
    metal::vec<float, kRowsPT> factor; \
    OMLX_NAX_UNROLL \
    for (short i = 0; i < kRowsPT; ++i) { \
      new_max[i] = max_score[i]; \
    } \
    (STILE).template row_reduce<omlx_nax::MaxOp>(new_max); \
    (STILE).template row_bin_op<omlx_nax::ExpSubOp>(new_max); \
    OMLX_NAX_UNROLL \
    for (short i = 0; i < kRowsPT; ++i) { \
      factor[i] = fast::exp2(max_score[i] - new_max[i]); \
      max_score[i] = new_max[i]; \
      sum_score[i] = sum_score[i] * factor[i]; \
    } \
    (STILE).template row_reduce<omlx_nax::SumOp>(sum_score); \
    Otile.template row_bin_op<omlx_nax::MulOp>(factor); \
  } while (0)
#endif

#if INTERIOR_FAST
#define PHASE3_ADD_BIAS(DST_VAL, BIAS_VAL) ((DST_VAL) + (BIAS_VAL))
#else
#define PHASE3_ADD_BIAS(DST_VAL, BIAS_VAL) fma((BIAS_VAL), LOG2E, (DST_VAL))
#endif

#define PHASE3_GENERAL_BODY(KB) \
  do { \
    const bool last_k = !ALIGN_K && (KB) == NK_aligned; \
    sitile_t Si; \
    Si.clear(); \
    OMLX_NAX_UNROLL \
    for (short ik = 0; ik < TK; ik += 2) { \
_Pragma("clang loop unroll_count(4)") \
      for (short id = 0; id < TD; id++) { \
        omlx_nax::NAXTile<int8_t, 1, 1> Qtile; \
        omlx_nax::NAXTile<int8_t, 2, 1> Ktile; \
        if constexpr (HOLD_Q != 0) { \
          Qtile.frag_at(0, 0) = Qreg.frag_at(0, id); \
        } else { \
          if (!ALIGN_Q && lim_rows_q < kU) { \
            Qtile.load_rows(Qq + id * kU, qld, short(max(lim_rows_q, 0))); \
          } else { \
            Qtile.load(Qq + id * kU, qld); \
          } \
        } \
        const int off_k = ik * kU * kld + id * kU; \
        if (last_k) { \
          Ktile.load_rows(Kq + off_k, kld, short(max(lim_rows_k - ik * kU, 0))); \
        } else { \
          Ktile.load(Kq + off_k, kld); \
        } \
        sitile_t::NAXFrag_t::mma( \
            Si.frag_at(0, ik), Si.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{}, \
            Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{}); \
      } \
    } \
    const float ks = k_scale[ks_row + (KB)] * scale2; \
    const float qk_s0 = q_s[0] * ks; \
    const float qk_s1 = q_s[1] * ks; \
    stile_t Stile; \
    OMLX_NAX_UNROLL \
    for (short ik = 0; ik < TK; ++ik) { \
      const thread auto& si_fg = Si.frag_at(0, ik); \
      thread auto& st_fg = Stile.frag_at(0, ik); \
      OMLX_NAX_UNROLL \
      for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) { \
        st_fg[jj] = float(si_fg[jj]) * qk_s0; \
        st_fg[stile_t::kFragThrCols + jj] = float(si_fg[stile_t::kFragThrCols + jj]) * qk_s1; \
      } \
    } \
    const int c_lo = (KB) * BK; \
    const int c_hi = c_lo + BK - 1; \
    const bool all_visible = srow_lo + kU - 1 < L && c_lo >= start && c_hi < S \
        && off + srow_lo - c_hi >= 0 && (WINDOW == 0 || off + srow_hi - c_lo < WINDOW); \
    const bool plain = all_visible && (off + srow_lo - c_hi >= R); \
    if (!plain) { \
      const int dbase = off + srow_lo - c_lo - (BK - 1); \
      float bias[TK * kFR * 4]; \
      if (dbase < R) { \
        omlx_nax::NAXTile<float, 1, 2> M0; \
        M0.clear(); \
        omlx_nax::NAXTile<T, 1, 2> P0; \
        P0.load(relp + PADL + dbase, RP); \
        stile_t::NAXFrag_t::mma(M0.frag_at(0, 0), M0.frag_at(0, 1), Rtile.frag_at(0, 0), metal::false_type{}, \
            P0.frag_at(0, 0), P0.frag_at(0, 1), metal::false_type{}); \
        if ((KB) == kb_plain_hi || dbase + BK >= R) { \
          omlx_nax::NAXTile<float, 1, 2> M1; \
          M1.clear(); \
          omlx_nax::NAXTile<T, 1, 2> P1; \
          P1.load(relp + PADL + dbase + 32, RP); \
          stile_t::NAXFrag_t::mma(M1.frag_at(0, 0), M1.frag_at(0, 1), Rtile.frag_at(0, 0), metal::false_type{}, \
              P1.frag_at(0, 0), P1.frag_at(0, 1), metal::false_type{}); \
          Mup.frag_at(0, 0) = M1.frag_at(0, 0); \
        } \
        const short grp = sn >> 2; \
        const ushort row_lanes = ushort(((sm >> 2) << 4) | ((sm & 3) << 1)); \
        const short rot = (4 - (sm & 3)) & 3; \
        OMLX_NAX_UNROLL \
        for (short ik = 0; ik < TK; ik++) { \
          thread auto& m_lo = ik == 0 ? M0.frag_at(0, 1) : M0.frag_at(0, 0); \
          thread auto& m_hi = ik == 0 ? Mup.frag_at(0, 0) : M0.frag_at(0, 1); \
          OMLX_NAX_UNROLL \
          for (short ii = 0; ii < kFR; ii++) { \
            float4 got; \
            OMLX_NAX_UNROLL \
            for (short e = 0; e < 4; e++) { \
              const short jj = (sm + 3 - e) & 3; \
              const short qc = sm + ii * 8 + (BK - 1) - ik * kU - jj; \
              const short peer = ((qc >> 2) - grp) & 3; \
              const bool hi = qc - 4 * peer >= (2 - ik) * kU; \
              const float send = hi ? m_hi[ii * 4 + e] : m_lo[ii * 4 + e]; \
              got[e] = simd_shuffle(send, ushort(row_lanes | ((peer >> 1) << 3) | (peer & 1))); \
            } \
            float4 b = float4(got[3], got[2], got[1], got[0]); \
            b = (rot & 1) != 0 ? b.yzwx : b; \
            b = (rot & 2) != 0 ? b.zwxy : b; \
            OMLX_NAX_UNROLL \
            for (short jj = 0; jj < 4; jj++) { \
              bias[(ik * kFR + ii) * 4 + jj] = b[jj]; \
            } \
          } \
        } \
        Mup.frag_at(0, 0) = M0.frag_at(0, 0); \
      } else { \
        OMLX_NAX_UNROLL \
        for (short i = 0; i < TK * kFR * 4; i++) { \
          bias[i] = 0.0f; \
        } \
      } \
      if (all_visible) { \
        OMLX_NAX_UNROLL \
        for (short ik = 0; ik < TK; ik++) { \
          thread auto& fg = Stile.frag_at(0, ik); \
          OMLX_NAX_UNROLL \
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) { \
            OMLX_NAX_UNROLL \
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) { \
              const short at = ii * stile_t::kFragThrCols + jj; \
              fg[at] = PHASE3_ADD_BIAS(fg[at], bias[(ik * kFR + ii) * 4 + jj]); \
            } \
          } \
        } \
      } else { \
        OMLX_NAX_UNROLL \
        for (short ik = 0; ik < TK; ik++) { \
          thread auto& fg = Stile.frag_at(0, ik); \
          OMLX_NAX_UNROLL \
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) { \
            const int r = rows[ii]; \
            const int c0 = c_lo + ik * kU + sn; \
            const int d0 = off + r - c0; \
            OMLX_NAX_UNROLL \
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) { \
              const int c = c0 + jj; \
              const int d = d0 - jj; \
              const bool visible = r < L && c < S && d >= 0 && c >= start && (WINDOW == 0 || d < WINDOW); \
              const short at = ii * stile_t::kFragThrCols + jj; \
              fg[at] = visible ? PHASE3_ADD_BIAS(fg[at], bias[(ik * kFR + ii) * 4 + jj]) : INK_MASKED; \
            } \
          } \
        } \
      } \
    } \
    PHASE3_SOFTMAX(Stile); \
    ACCUM_PV(Stile, (KB), last_k); \
  } while (0)

#if INTERIOR_FAST
  int kb_int_lo = kb_plain_hi + 1;
  if (start > 0) {
    kb_int_lo = max(kb_int_lo, (start + BK - 1) / BK);
  }
  if (WINDOW > 0) {
    const int w_lo = off + srow_hi - WINDOW + 1;
    if (w_lo > 0) {
      kb_int_lo = max(kb_int_lo, (w_lo + BK - 1) / BK);
    }
  }
  {
    const int r_lo = off + srow_lo + 2 - R;
    if (r_lo > 0) {
      kb_int_lo = max(kb_int_lo, (r_lo + BK - 1) / BK);
    }
  }
  int kb_int_hi = min(kb_hi, NK_aligned);
  if (srow_lo + kU - 1 >= L || off + srow_lo < BK - 1) {
    kb_int_hi = kb_plain_hi;
  } else {
    kb_int_hi = min(kb_int_hi, (off + srow_lo - (BK - 1)) / BK + 1);
  }
  if (kb_int_lo >= kb_int_hi) {
    kb_int_lo = kb_hi;
    kb_int_hi = kb_hi;
  }

  for (int kb = kb_plain_hi; kb < kb_int_lo; kb++) {
    PHASE3_GENERAL_BODY(kb);
  }

  for (int kb = kb_int_lo; kb < kb_int_hi; kb++) {
    sitile_t Si;
    Si.clear();

    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; id++) {
        omlx_nax::NAXTile<int8_t, 1, 1> Qtile;
        omlx_nax::NAXTile<int8_t, 2, 1> Ktile;
        if constexpr (HOLD_Q != 0) {
          Qtile.frag_at(0, 0) = Qreg.frag_at(0, id);
        } else {
          Qtile.load(Qq + id * kU, qld);
        }
        const int off_k = ik * kU * kld + id * kU;
        Ktile.load(Kq + off_k, kld);
        sitile_t::NAXFrag_t::mma(
            Si.frag_at(0, ik), Si.frag_at(0, ik + 1), Qtile.frag_at(0, 0), metal::false_type{},
            Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
      }
    }

    const int c_lo = kb * BK;
    const int dbase = off + srow_lo - c_lo - (BK - 1);
    omlx_nax::NAXTile<float, 1, 2> M0;
    M0.clear();
    omlx_nax::NAXTile<T, 1, 2> P0;
    P0.load(relp + PADL + dbase, RP);
    stile_t::NAXFrag_t::mma(M0.frag_at(0, 0), M0.frag_at(0, 1), Rtile.frag_at(0, 0), metal::false_type{},
        P0.frag_at(0, 0), P0.frag_at(0, 1), metal::false_type{});

    const float ks = k_scale[ks_row + kb] * scale2;
    const float qk_s0 = q_s[0] * ks;
    const float qk_s1 = q_s[1] * ks;
    const short grp = sn >> 2;
    const ushort row_lanes = ushort(((sm >> 2) << 4) | ((sm & 3) << 1));
    const short rot = (4 - (sm & 3)) & 3;
    stile_t Stile;
    OMLX_NAX_UNROLL
    for (short ik = 0; ik < TK; ik++) {
      thread auto& m_lo = ik == 0 ? M0.frag_at(0, 1) : M0.frag_at(0, 0);
      thread auto& m_hi = ik == 0 ? Mup.frag_at(0, 0) : M0.frag_at(0, 1);
      const thread auto& si_fg = Si.frag_at(0, ik);
      thread auto& st_fg = Stile.frag_at(0, ik);
      OMLX_NAX_UNROLL
      for (short ii = 0; ii < kFR; ii++) {
        float4 got;
        OMLX_NAX_UNROLL
        for (short e = 0; e < 4; e++) {
          const short jj = (sm + 3 - e) & 3;
          const short qc = sm + ii * 8 + (BK - 1) - ik * kU - jj;
          const short peer = ((qc >> 2) - grp) & 3;
          const bool hi = qc - 4 * peer >= (2 - ik) * kU;
          const float send = hi ? m_hi[ii * 4 + e] : m_lo[ii * 4 + e];
          got[e] = simd_shuffle(send, ushort(row_lanes | ((peer >> 1) << 3) | (peer & 1)));
        }
        float4 b = float4(got[3], got[2], got[1], got[0]);
        b = (rot & 1) != 0 ? b.yzwx : b;
        b = (rot & 2) != 0 ? b.zwxy : b;
        const float qk_s = (ii == 0) ? qk_s0 : qk_s1;
        OMLX_NAX_UNROLL
        for (short jj = 0; jj < 4; jj++) {
          const short at = ii * stile_t::kFragThrCols + jj;
          st_fg[at] = fma(float(si_fg[at]), qk_s, b[jj]);
        }
      }
    }
    Mup.frag_at(0, 0) = M0.frag_at(0, 0);

    PHASE3_SOFTMAX(Stile);
    ACCUM_PV(Stile, kb, false);
  }

  for (int kb = kb_int_hi; kb < kb_hi; kb++) {
    PHASE3_GENERAL_BODY(kb);
  }
#else
  for (int kb = kb_plain_hi; kb < kb_hi; kb++) {
    PHASE3_GENERAL_BODY(kb);
  }
#endif

#undef PHASE3_GENERAL_BODY
#undef PHASE3_ADD_BIAS
#undef PHASE3_SOFTMAX
}

threadgroup_barrier(mem_flags::mem_none);
metal::vec<float, kRowsPT> rcp;
OMLX_NAX_UNROLL
for (short i = 0; i < kRowsPT; ++i) {
  rcp[i] = ink_inv_den(sum_score[i]);
}
Otile.template row_bin_op<omlx_nax::MulOp>(rcp);
#if V_ROT
{
  constexpr float kInvH = as_type<float>(0x3DB504F3u); // 1.0f / sqrt(128.0f)
  const ushort lane = thread_index_in_simdgroup;
  const bool neg4 = (lane & 1u) != 0u;
  const bool neg8 = (lane & 8u) != 0u;
  float sgn[TD][4];
  OMLX_NAX_UNROLL
  for (short id = 0; id < TD; ++id) {
    OMLX_NAX_UNROLL
    for (short jj = 0; jj < 4; ++jj) {
      const uint col = uint(id * 16 + sn + jj);
      ulong z = ulong(col) + 0x9E3779B97F4A7C15ul;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
      z = z ^ (z >> 31);
      sgn[id][jj] = ((z & 1ul) == 0ul ? 1.0f : -1.0f) * kInvH;
    }
  }
  OMLX_NAX_UNROLL
  for (short ii = 0; ii < kRowsPT; ++ii) {
    float x[TD][4];
    OMLX_NAX_UNROLL
    for (short id = 0; id < TD; ++id) {
      const thread auto& o_fg = Otile.frag_at(0, id);
      OMLX_NAX_UNROLL
      for (short jj = 0; jj < 4; ++jj) {
        x[id][jj] = o_fg[ii * 4 + jj];
      }
      {
        const float a0 = x[id][0], b0 = x[id][1], a1 = x[id][2], b1 = x[id][3];
        x[id][0] = a0 + b0;
        x[id][1] = a0 - b0;
        x[id][2] = a1 + b1;
        x[id][3] = a1 - b1;
      }
      {
        const float a0 = x[id][0], b0 = x[id][2], a1 = x[id][1], b1 = x[id][3];
        x[id][0] = a0 + b0;
        x[id][2] = a0 - b0;
        x[id][1] = a1 + b1;
        x[id][3] = a1 - b1;
      }
    }
    OMLX_NAX_UNROLL
    for (short id = 0; id < TD; ++id) {
      OMLX_NAX_UNROLL
      for (short jj = 0; jj < 4; ++jj) {
        float v = x[id][jj];
        const float p4 = simd_shuffle_xor(v, ushort(1));
        v = neg4 ? (p4 - v) : (v + p4);
        const float p8 = simd_shuffle_xor(v, ushort(8));
        x[id][jj] = neg8 ? (p8 - v) : (v + p8);
      }
    }
    OMLX_NAX_UNROLL
    for (short jj = 0; jj < 4; ++jj) {
#pragma clang loop unroll(full)
      for (short b = 0; b < 8; b += 2) {
        const float a = x[b][jj], c_val = x[b + 1][jj];
        x[b][jj] = a + c_val;
        x[b + 1][jj] = a - c_val;
      }
#pragma clang loop unroll(full)
      for (short b = 0; b < 8; b += 4) {
        const float a0 = x[b][jj], b0 = x[b + 2][jj];
        const float a1 = x[b + 1][jj], b1 = x[b + 3][jj];
        x[b][jj] = a0 + b0;
        x[b + 2][jj] = a0 - b0;
        x[b + 1][jj] = a1 + b1;
        x[b + 3][jj] = a1 - b1;
      }
      OMLX_NAX_UNROLL
      for (short b = 0; b < 4; ++b) {
        const float a = x[b][jj], c_val = x[b + 4][jj];
        x[b][jj] = a + c_val;
        x[b + 4][jj] = a - c_val;
      }
    }
    OMLX_NAX_UNROLL
    for (short id = 0; id < TD; ++id) {
      thread auto& o_fg = Otile.frag_at(0, id);
      OMLX_NAX_UNROLL
      for (short jj = 0; jj < 4; ++jj) {
        o_fg[ii * 4 + jj] = x[id][jj] * sgn[id][jj];
      }
    }
  }
}
#endif
device T* O = out + (int64_t(q0 + tm) * HQ + head) * D;
if (!ALIGN_Q && lim_rows_q < kU) {
  if (lim_rows_q > 0) {
    Otile.store_rows(O, HQ * D, lim_rows_q);
  }
} else {
  Otile.store(O, HQ * D);
}
