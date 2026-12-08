// Fused wide-coalesced tiled prompt pickSum + causal short conv + residual add + conv state update:
// Outputs HOUT [1, S, D] (T) and NST [1, KT - 1, SW] (f32) in a single pass without emitting XM DRAM traffic.
// First 9 inputs must be contiguous; KP, VP, OP may be strided slicing views (`.contiguous = false`).
// Template args: T (dtype), WT (dtype), K (int), KT (int), SCALED (0|1), S_TILE (int), UNSORT (0|1|2; 0=gather via INV, 1=sequential DN r_src*K+k with SC/WTS, 2=sequential DN with pre-folded SC/WTS).
// Optional #define NO_SMEM 1 (default 0): 0 B SMEM per-SG register-ring variant for 3-4x TG occupancy.
// Grid: ((D / 256) * 32, ((S + S_TILE - 1) / S_TILE) * 4, 1), Threadgroup: (32, 4, 1).

#ifndef NO_SMEM
#define NO_SMEM 0
#endif

constexpr uint C_TILE = 256u;
constexpr uint H_ROWS = uint(S_TILE) + uint(KT) - 1u;

const uint D = DN_shape[2];
const uint S = RES_shape[1];
const uint SW = ST_shape[2];
const uint OFF = SW - D;
const uint C = KP_shape[2];

const uint c_tile = threadgroup_position_in_grid.x;
const uint s_tile = threadgroup_position_in_grid.y * uint(S_TILE);
const uint lane = thread_position_in_threadgroup.x;
const uint sg = thread_position_in_threadgroup.y;
const uint col0 = c_tile * C_TILE + lane * 8u;

if (threadgroup_position_in_grid.y == 0u) {
  const uint tail_start = S - (uint(KT) - 1u);
  for (uint row_out = sg; row_out < uint(KT) - 1u; row_out += 4u) {
    const uint r = tail_start + row_out;
    const size_t nst_row = size_t(row_out) * SW;
    const size_t kp_row = size_t(r) * KP_strides[1];
    const size_t vp_row = size_t(r) * VP_strides[1];
    const size_t op_row = size_t(r) * OP_strides[1];
    #pragma clang loop unroll(full)
    for (uint ci = 0u; ci < 8u; ++ci) {
      const uint col = col0 + ci;
      NST[nst_row + 2u * C + col] = float(OP[op_row + col]);
      if (col < C) {
        NST[nst_row + col] = float(KP[kp_row + col]);
        NST[nst_row + C + col] = float(VP[vp_row + col]);
      }
    }
  }
}

#define SUM_NST_PICKSUM(R_SRC, Q0_OUT, Q1_OUT) \
  do { \
    const int _rs = (R_SRC); \
    float4 _ax0 = float4(0.0f); \
    float4 _ax1 = float4(0.0f); \
    if constexpr (K == 8) { \
      if constexpr (UNSORT == 2) { \
        _Pragma("clang loop unroll(full)") \
        for (uint k = 0u; k < 8u; ++k) { \
          const uint at = uint(_rs) * 8u + k; \
          if constexpr (sizeof(T) == 2) { \
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0); \
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y)); \
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w)); \
            _ax0 += float4(d0); \
            _ax1 += float4(d1); \
          } else { \
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0); \
            _ax0 += float4(dp[0]); \
            _ax1 += float4(dp[1]); \
          } \
        } \
      } else { \
        uint at_l = 0u; \
        float sc_l = 1.0f; \
        float wt_l = 0.0f; \
        if (lane < 8u) { \
          if constexpr (UNSORT == 1) { \
            const uint at_orig = uint(_rs) * 8u + lane; \
            sc_l = SCALED ? SC[IDX[at_orig]] : 1.0f; \
            wt_l = WTS[at_orig]; \
          } else { \
            at_l = uint(INV[size_t(_rs) * 8u + lane]); \
            sc_l = SCALED ? SC[IDX[at_l]] : 1.0f; \
            wt_l = WTS[size_t(_rs) * 8u + lane]; \
          } \
        } \
        _Pragma("clang loop unroll(full)") \
        for (ushort k = 0; k < 8; ++k) { \
          const uint at = (UNSORT == 1) ? (uint(_rs) * 8u + uint(k)) : simd_shuffle(at_l, k); \
          const float sc = simd_shuffle(sc_l, k); \
          const float wt = simd_shuffle(wt_l, k); \
          if constexpr (sizeof(T) == 2) { \
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0); \
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y)); \
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w)); \
            _ax0 += (float4(d0) * sc) * wt; \
            _ax1 += (float4(d1) * sc) * wt; \
          } else { \
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0); \
            _ax0 += (float4(dp[0]) * sc) * wt; \
            _ax1 += (float4(dp[1]) * sc) * wt; \
          } \
        } \
      } \
    } else { \
      for (uint k = 0u; k < uint(K); ++k) { \
        const uint at = (UNSORT != 0) ? (uint(_rs) * uint(K) + k) : uint(INV[size_t(_rs) * uint(K) + k]); \
        if constexpr (UNSORT == 2) { \
          if constexpr (sizeof(T) == 2) { \
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0); \
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y)); \
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w)); \
            _ax0 += float4(d0); \
            _ax1 += float4(d1); \
          } else { \
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0); \
            _ax0 += float4(dp[0]); \
            _ax1 += float4(dp[1]); \
          } \
        } else { \
          const float sc = SCALED ? SC[IDX[at]] : 1.0f; \
          const float wt = WTS[(UNSORT == 1) ? at : (size_t(_rs) * uint(K) + k)]; \
          if constexpr (sizeof(T) == 2) { \
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0); \
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y)); \
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w)); \
            _ax0 += (float4(d0) * sc) * wt; \
            _ax1 += (float4(d1) * sc) * wt; \
          } else { \
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0); \
            _ax0 += (float4(dp[0]) * sc) * wt; \
            _ax1 += (float4(dp[1]) * sc) * wt; \
          } \
        } \
      } \
    } \
    (Q0_OUT) = vec<T, 4>(_ax0); \
    (Q1_OUT) = vec<T, 4>(_ax1); \
  } while (0)

#define SUM_NST_LOAD_MW(MW0, MW1) \
  do { \
    if constexpr (KT == 4) { \
      const float4 c0 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 0u) * 4u)); \
      const float4 c1 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 1u) * 4u)); \
      const float4 c2 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 2u) * 4u)); \
      const float4 c3 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 3u) * 4u)); \
      const float4 c4 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 4u) * 4u)); \
      const float4 c5 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 5u) * 4u)); \
      const float4 c6 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 6u) * 4u)); \
      const float4 c7 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 7u) * 4u)); \
      _Pragma("clang loop unroll(full)") \
      for (uint j = 0u; j < 4u; ++j) { \
        (MW0)[j] = float4(c0[j], c1[j], c2[j], c3[j]); \
        (MW1)[j] = float4(c4[j], c5[j], c6[j], c7[j]); \
      } \
    } else { \
      _Pragma("clang loop unroll(full)") \
      for (uint j = 0u; j < uint(KT); ++j) { \
        (MW0)[j] = float4(float(MW[(col0 + 0u) * uint(KT) + j]), float(MW[(col0 + 1u) * uint(KT) + j]), \
                          float(MW[(col0 + 2u) * uint(KT) + j]), float(MW[(col0 + 3u) * uint(KT) + j])); \
        (MW1)[j] = float4(float(MW[(col0 + 4u) * uint(KT) + j]), float(MW[(col0 + 5u) * uint(KT) + j]), \
                          float(MW[(col0 + 6u) * uint(KT) + j]), float(MW[(col0 + 7u) * uint(KT) + j])); \
      } \
    } \
  } while (0)

#define SUM_NST_STORE_HOUT(S_IDX, Y0, Y1, CUR0, CUR1, PR_VAL) \
  do { \
    const float4 _yo0 = float4(vec<WT, 4>(Y0)); \
    const float4 _yo1 = float4(vec<WT, 4>(Y1)); \
    const size_t base = size_t(S_IDX) * D + col0; \
    const float4 res0 = *(const device float4*)(RES + base); \
    const float4 res1 = *(const device float4*)(RES + base + 4u); \
    const vec<T, 4> h0 = vec<T, 4>(res0 + float4(vec<T, 4>((_yo0 + (CUR0)) * (PR_VAL)))); \
    const vec<T, 4> h1 = vec<T, 4>(res1 + float4(vec<T, 4>((_yo1 + (CUR1)) * (PR_VAL)))); \
    if constexpr (sizeof(T) == 2) { \
      *(device uint4*)(HOUT + base) = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
    } else { \
      *(device vec<T, 4>*)(HOUT + base) = h0; \
      *(device vec<T, 4>*)(HOUT + base + 4u) = h1; \
    } \
  } while (0)

#if NO_SMEM == 0

threadgroup T smem[H_ROWS * C_TILE] __attribute__((aligned(16)));

for (uint slot_r = sg; slot_r < H_ROWS; slot_r += 4u) {
  const int r_src = int(s_tile) - (int(KT) - 1) + int(slot_r);
  if (r_src >= 0 && uint(r_src) < S) {
    vec<T, 4> q0, q1;
    SUM_NST_PICKSUM(r_src, q0, q1);
    if constexpr (sizeof(T) == 2) {
      *(threadgroup uint4*)(smem + slot_r * C_TILE + lane * 8u) = uint4(as_type<uint2>(q0), as_type<uint2>(q1));
    } else {
      threadgroup vec<T, 4>* dst_s = (threadgroup vec<T, 4>*)(smem + slot_r * C_TILE + lane * 8u);
      dst_s[0] = q0;
      dst_s[1] = q1;
    }
    if (slot_r >= uint(KT) - 1u) {
      const uint tail_start = S - (uint(KT) - 1u);
      if (uint(r_src) >= tail_start) {
        const uint xm_row = uint(r_src) - tail_start;
        const size_t nst_xm = size_t(xm_row) * SW + OFF + col0;
        *(device float4*)(NST + nst_xm) = float4(q0);
        *(device float4*)(NST + nst_xm + 4u) = float4(q1);
      }
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

float4 mw0[KT];
float4 mw1[KT];
SUM_NST_LOAD_MW(mw0, mw1);
const float pr = PR[0];

for (uint sr = sg; sr < uint(S_TILE); sr += 4u) {
  const uint s = s_tile + sr;
  if (s >= S) break;
  float4 y0 = float4(0.0f);
  float4 y1 = float4(0.0f);
  float4 cur0 = float4(0.0f);
  float4 cur1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < uint(KT); ++j) {
    const int r_src = int(s) + int(j) - (int(KT) - 1);
    float4 t0, t1;
    if (r_src < 0) {
      const uint st_row = uint(int(KT) - 1 + r_src);
      const device float4* sp = (const device float4*)(ST + st_row * SW + OFF + col0);
      t0 = sp[0];
      t1 = sp[1];
    } else {
      if constexpr (sizeof(T) == 2) {
        const uint4 sv = *(const threadgroup uint4*)(smem + (sr + j) * C_TILE + lane * 8u);
        t0 = float4(as_type<vec<T, 4>>(uint2(sv.x, sv.y)));
        t1 = float4(as_type<vec<T, 4>>(uint2(sv.z, sv.w)));
      } else {
        const threadgroup vec<T, 4>* tp = (const threadgroup vec<T, 4>*)(smem + (sr + j) * C_TILE + lane * 8u);
        t0 = float4(tp[0]);
        t1 = float4(tp[1]);
      }
    }
    if (j == uint(KT) - 1u) {
      cur0 = t0;
      cur1 = t1;
    }
    y0 += t0 * mw0[j];
    y1 += t1 * mw1[j];
  }
  SUM_NST_STORE_HOUT(s, y0, y1, cur0, cur1, pr);
}

#else

const uint n_active = (s_tile < S) ? min(uint(S_TILE), S - s_tile) : 0u;
const uint chunk = (n_active + 3u) / 4u;
const uint sr0 = sg * chunk;
const uint sr_end = min(sr0 + chunk, n_active);

if (sr0 < sr_end) {
  float4 mw0[KT];
  float4 mw1[KT];
  SUM_NST_LOAD_MW(mw0, mw1);
  const float pr = PR[0];
  const uint tail_start = S - (uint(KT) - 1u);

  vec<T, 4> ring0[KT];
  vec<T, 4> ring1[KT];
  #pragma clang loop unroll(full)
  for (uint p = 0u; p < uint(KT) - 1u; ++p) {
    const int r_pre = int(s_tile + sr0) - (int(KT) - 1) + int(p);
    if (r_pre >= 0) {
      vec<T, 4> q0, q1;
      SUM_NST_PICKSUM(r_pre, q0, q1);
      ring0[p + 1u] = q0;
      ring1[p + 1u] = q1;
    } else {
      ring0[p + 1u] = vec<T, 4>(0);
      ring1[p + 1u] = vec<T, 4>(0);
    }
  }

  for (uint sr = sr0; sr < sr_end; ++sr) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(KT) - 1u; ++j) {
      ring0[j] = ring0[j + 1u];
      ring1[j] = ring1[j + 1u];
    }
    const uint s = s_tile + sr;
    vec<T, 4> q0, q1;
    SUM_NST_PICKSUM(int(s), q0, q1);
    ring0[uint(KT) - 1u] = q0;
    ring1[uint(KT) - 1u] = q1;
    if (s >= tail_start) {
      const uint xm_row = s - tail_start;
      const size_t nst_xm = size_t(xm_row) * SW + OFF + col0;
      *(device float4*)(NST + nst_xm) = float4(q0);
      *(device float4*)(NST + nst_xm + 4u) = float4(q1);
    }

    float4 y0 = float4(0.0f);
    float4 y1 = float4(0.0f);
    float4 cur0 = float4(0.0f);
    float4 cur1 = float4(0.0f);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < uint(KT); ++j) {
      const int r_src_j = int(s) + int(j) - (int(KT) - 1);
      float4 t0, t1;
      if (r_src_j < 0) {
        const uint st_row = uint(int(KT) - 1 + r_src_j);
        const device float4* sp = (const device float4*)(ST + st_row * SW + OFF + col0);
        t0 = sp[0];
        t1 = sp[1];
      } else {
        t0 = float4(ring0[j]);
        t1 = float4(ring1[j]);
      }
      if (j == uint(KT) - 1u) {
        cur0 = t0;
        cur1 = t1;
      }
      y0 += t0 * mw0[j];
      y1 += t1 * mw1[j];
    }
    SUM_NST_STORE_HOUT(s, y0, y1, cur0, cur1, pr);
  }
}

#endif

#undef SUM_NST_STORE_HOUT
#undef SUM_NST_LOAD_MW
#undef SUM_NST_PICKSUM
