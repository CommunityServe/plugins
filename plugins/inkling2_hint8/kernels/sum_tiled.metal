// Single-pass wide-coalesced tiled prompt pickSum + causal short conv + residual add:
// 1 full 32-lane simdgroup per row (C_TILE=256 bf16 = 512B coalesced burst per DN gather, 0 warp divergence),
// 4 simdgroups per TG, H_ROWS = S_TILE + KT - 1 (16 or 32) evenly balanced across all 4 SGs.
// 0B extra DRAM, bit-exact 0.00e0 vs sum.metal (f32 ST halo read directly for r_src < 0).
// XM_TAIL: 0 = full XM [1, S, D], 1 = tail-only XM [1, KT - 1, D].
// Template args: T (dtype), WT (dtype), K (int), KT (int), SCALED (0|1), S_TILE (int), XM_TAIL (0|1), UNSORT (0|1|2; 0=gather via INV, 1=sequential DN r_src*K+k with SC/WTS, 2=sequential DN with pre-folded SC/WTS).
// Grid: ((D / 256) * 32, ((S + S_TILE - 1) / S_TILE) * 4, 1), Threadgroup: (32, 4, 1).

constexpr uint C_TILE = 256u;
constexpr uint H_ROWS = uint(S_TILE) + uint(KT) - 1u;

const uint D = DN_shape[2];
const uint S = RES_shape[1];
const uint SW = ST_shape[2];
const uint OFF = SW - D;

const uint c_tile = threadgroup_position_in_grid.x;
const uint s_tile = threadgroup_position_in_grid.y * uint(S_TILE);
const uint lane = thread_position_in_threadgroup.x;
const uint sg = thread_position_in_threadgroup.y;
const uint col0 = c_tile * C_TILE + lane * 8u;

threadgroup T smem[H_ROWS * C_TILE] __attribute__((aligned(16)));

for (uint slot_r = sg; slot_r < H_ROWS; slot_r += 4u) {
  const int r_src = int(s_tile) - (int(KT) - 1) + int(slot_r);
  if (r_src >= 0 && uint(r_src) < S) {
    float4 ax0 = float4(0.0f);
    float4 ax1 = float4(0.0f);
    if constexpr (K == 8) {
      if constexpr (UNSORT == 2) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
          const uint at = uint(r_src) * 8u + k;
          if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0);
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y));
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w));
            ax0 += float4(d0);
            ax1 += float4(d1);
          } else {
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0);
            ax0 += float4(dp[0]);
            ax1 += float4(dp[1]);
          }
        }
      } else {
        uint at_l = 0u;
        float sc_l = 1.0f;
        float wt_l = 0.0f;
        if (lane < 8u) {
          if constexpr (UNSORT == 1) {
            const uint at_orig = uint(r_src) * 8u + lane;
            sc_l = SCALED ? SC[IDX[at_orig]] : 1.0f;
            wt_l = WTS[at_orig];
          } else {
            at_l = uint(INV[size_t(r_src) * 8u + lane]);
            sc_l = SCALED ? SC[IDX[at_l]] : 1.0f;
            wt_l = WTS[size_t(r_src) * 8u + lane];
          }
        }
        #pragma clang loop unroll(full)
        for (ushort k = 0; k < 8; ++k) {
          const uint at = (UNSORT == 1) ? (uint(r_src) * 8u + uint(k)) : simd_shuffle(at_l, k);
          const float sc = simd_shuffle(sc_l, k);
          const float wt = simd_shuffle(wt_l, k);
          if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0);
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y));
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w));
            ax0 += (float4(d0) * sc) * wt;
            ax1 += (float4(d1) * sc) * wt;
          } else {
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0);
            ax0 += (float4(dp[0]) * sc) * wt;
            ax1 += (float4(dp[1]) * sc) * wt;
          }
        }
      }
    } else {
      for (uint k = 0u; k < uint(K); ++k) {
        const uint at = (UNSORT != 0) ? (uint(r_src) * uint(K) + k) : uint(INV[size_t(r_src) * uint(K) + k]);
        if constexpr (UNSORT == 2) {
          if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0);
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y));
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w));
            ax0 += float4(d0);
            ax1 += float4(d1);
          } else {
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0);
            ax0 += float4(dp[0]);
            ax1 += float4(dp[1]);
          }
        } else {
          const float sc = SCALED ? SC[IDX[at]] : 1.0f;
          const float wt = WTS[(UNSORT == 1) ? at : (size_t(r_src) * uint(K) + k)];
          if constexpr (sizeof(T) == 2) {
            const uint4 raw = *(const device uint4*)(DN + size_t(at) * D + col0);
            const vec<T, 4> d0 = as_type<vec<T, 4>>(uint2(raw.x, raw.y));
            const vec<T, 4> d1 = as_type<vec<T, 4>>(uint2(raw.z, raw.w));
            ax0 += (float4(d0) * sc) * wt;
            ax1 += (float4(d1) * sc) * wt;
          } else {
            const device vec<T, 4>* dp = (const device vec<T, 4>*)(DN + size_t(at) * D + col0);
            ax0 += (float4(dp[0]) * sc) * wt;
            ax1 += (float4(dp[1]) * sc) * wt;
          }
        }
      }
    }
    const vec<T, 4> q0 = vec<T, 4>(ax0);
    const vec<T, 4> q1 = vec<T, 4>(ax1);
    if constexpr (sizeof(T) == 2) {
      *(threadgroup uint4*)(smem + slot_r * C_TILE + lane * 8u) = uint4(as_type<uint2>(q0), as_type<uint2>(q1));
    } else {
      threadgroup vec<T, 4>* dst_s = (threadgroup vec<T, 4>*)(smem + slot_r * C_TILE + lane * 8u);
      dst_s[0] = q0;
      dst_s[1] = q1;
    }
    if (slot_r >= uint(KT) - 1u) {
      bool write_xm = true;
      uint xm_row = uint(r_src);
      if constexpr (XM_TAIL != 0) {
        const uint tail_start = S - (uint(KT) - 1u);
        write_xm = (uint(r_src) >= tail_start);
        xm_row = uint(r_src) - tail_start;
      }
      if (write_xm) {
        const size_t x_base = size_t(xm_row) * D + col0;
        if constexpr (sizeof(T) == 2) {
          *(device uint4*)(XM + x_base) = uint4(as_type<uint2>(q0), as_type<uint2>(q1));
        } else {
          *(device vec<T, 4>*)(XM + x_base) = q0;
          *(device vec<T, 4>*)(XM + x_base + 4u) = q1;
        }
      }
    }
  }
}

threadgroup_barrier(mem_flags::mem_threadgroup);

float4 mw0[KT];
float4 mw1[KT];
if constexpr (KT == 4) {
  const float4 c0 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 0u) * 4u));
  const float4 c1 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 1u) * 4u));
  const float4 c2 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 2u) * 4u));
  const float4 c3 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 3u) * 4u));
  const float4 c4 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 4u) * 4u));
  const float4 c5 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 5u) * 4u));
  const float4 c6 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 6u) * 4u));
  const float4 c7 = float4(*(const device vec<WT, 4>*)(MW + (col0 + 7u) * 4u));
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    mw0[j] = float4(c0[j], c1[j], c2[j], c3[j]);
    mw1[j] = float4(c4[j], c5[j], c6[j], c7[j]);
  }
} else {
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < uint(KT); ++j) {
    mw0[j] = float4(float(MW[(col0 + 0u) * uint(KT) + j]), float(MW[(col0 + 1u) * uint(KT) + j]),
                    float(MW[(col0 + 2u) * uint(KT) + j]), float(MW[(col0 + 3u) * uint(KT) + j]));
    mw1[j] = float4(float(MW[(col0 + 4u) * uint(KT) + j]), float(MW[(col0 + 5u) * uint(KT) + j]),
                    float(MW[(col0 + 6u) * uint(KT) + j]), float(MW[(col0 + 7u) * uint(KT) + j]));
  }
}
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
  y0 = float4(vec<WT, 4>(y0));
  y1 = float4(vec<WT, 4>(y1));
  const size_t base = size_t(s) * D + col0;
  const float4 res0 = *(const device float4*)(RES + base);
  const float4 res1 = *(const device float4*)(RES + base + 4u);
  const vec<T, 4> h0 = vec<T, 4>(res0 + float4(vec<T, 4>((y0 + cur0) * pr)));
  const vec<T, 4> h1 = vec<T, 4>(res1 + float4(vec<T, 4>((y1 + cur1) * pr)));
  if constexpr (sizeof(T) == 2) {
    *(device uint4*)(HOUT + base) = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
  } else {
    *(device vec<T, 4>*)(HOUT + base) = h0;
    *(device vec<T, 4>*)(HOUT + base + 4u) = h1;
  }
}
