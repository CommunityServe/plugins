// Zero-SMEM, zero-barrier, M5-aligned I8-H64-B64F -> I8-H64-RF converter (K == 1152).
// Inputs: YQ [N, K] int8, YS [N, K/64] f32; Outputs: YQ_RF [N, K] int8, YS_RF [N] f32.
// Template args: K (1152), NSG (4 -> TG=128, 16 rows/TG; 8 -> TG=256, 32 rows/TG).
// Optional #define HALF4_RESCALE 1 (default 0): half4 rescale arithmetic with f32 scale reduction and [-127, 127] clamp.
// Grid (((N + (NSG*4 - 1)) / (NSG*4)) * (NSG*32), 1, 1), Threadgroup (NSG*32, 1, 1).
#ifndef HALF4_RESCALE
#define HALF4_RESCALE 0
#endif
static_assert(K == 1152 && (NSG == 4 || NSG == 8), "moe_b64_to_rf_v3 requires K == 1152 and NSG 4|8");

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int n = YQ_shape[0];
const int sg_base = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * 4;
if (sg_base >= n) return;
const int sg_active = min(4, n - sg_base);
const size_t ys_s = size_t(YS_strides[0]);
const size_t yq_s = size_t(YQ_strides[0]);

float rr[4];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  if (r < sg_active) {
    const int row = sg_base + r;
    const float sv = (lane < 18u) ? YS[size_t(row) * ys_s + lane] : 0.0f;
    const float rmax = max(simd_max(sv), 1.0e-20f);
    if (lane == 0u) YS_RF[row] = rmax;
    rr[r] = sv * (1.0f / rmax);
  } else {
    rr[r] = 0.0f;
  }
}

#if HALF4_RESCALE != 0
#define B64_V3_RESCALE(V_IN, RATIO_IN, OUT_U) \
  do { \
    const uint4 _v = (V_IN); \
    const half _hr = half(RATIO_IN); \
    uint4 _out; \
    _Pragma("clang loop unroll(full)") \
    for (int _wi = 0; _wi < 4; ++_wi) { \
      const half4 qh = clamp(rint(half4(as_type<char4>(_v[_wi])) * _hr), half4(-127.0h), half4(127.0h)); \
      _out[_wi] = as_type<uint>(char4(short4(qh))); \
    } \
    (OUT_U) = _out; \
  } while (0)
#else
#define B64_V3_RESCALE(V_IN, RATIO_IN, OUT_U) \
  do { \
    const uint4 _v = (V_IN); \
    const float _r = (RATIO_IN); \
    uint4 _out; \
    _Pragma("clang loop unroll(full)") \
    for (int _wi = 0; _wi < 4; ++_wi) { \
      const float4 qf = max(rint(float4(as_type<char4>(_v[_wi])) * _r), float4(-127.0f)); \
      _out[_wi] = as_type<uint>(char4(int4(qf))); \
    } \
    (OUT_U) = _out; \
  } while (0)
#endif

if (sg_active == 4 && yq_s == size_t(K)) {
  const device uint4* s_sg = (const device uint4*)(YQ + size_t(sg_base) * 1152u);
  device uint4* d_sg = (device uint4*)(YQ_RF + size_t(sg_base) * 1152u);
  const float r_0 = simd_shuffle(rr[0], ushort(lane >> 2u));
  const float r_1 = simd_shuffle(rr[0], ushort(8u + (lane >> 2u)));
  const float r_2a = simd_shuffle(rr[0], ushort(16u + ((lane & 7u) >> 2u)));
  const float r_2b = simd_shuffle(rr[1], ushort((lane >= 8u ? (lane - 8u) : 0u) >> 2u));
  const float r_2 = (lane < 8u) ? r_2a : r_2b;
  const float r_3 = simd_shuffle(rr[1], ushort(6u + (lane >> 2u)));
  const float r_4a = simd_shuffle(rr[1], ushort(14u + ((lane & 15u) >> 2u)));
  const float r_4b = simd_shuffle(rr[2], ushort((lane >= 16u ? (lane - 16u) : 0u) >> 2u));
  const float r_4 = (lane < 16u) ? r_4a : r_4b;
  const float r_5 = simd_shuffle(rr[2], ushort(4u + (lane >> 2u)));
  const float r_6a = simd_shuffle(rr[2], ushort(12u + ((lane < 24u ? lane : 0u) >> 2u)));
  const float r_6b = simd_shuffle(rr[3], ushort((lane >= 24u ? (lane - 24u) : 0u) >> 2u));
  const float r_6 = (lane < 24u) ? r_6a : r_6b;
  const float r_7 = simd_shuffle(rr[3], ushort(2u + (lane >> 2u)));
  const float r_8 = simd_shuffle(rr[3], ushort(10u + (lane >> 2u)));
  const float ratios[9] = { r_0, r_1, r_2, r_3, r_4, r_5, r_6, r_7, r_8 };
#pragma clang loop unroll(full)
  for (uint b = 0u; b < 3u; ++b) {
    const uint base_it = b * 3u;
    const uint4 v0 = s_sg[(base_it + 0u) * 32u + lane];
    const uint4 v1 = s_sg[(base_it + 1u) * 32u + lane];
    const uint4 v2 = s_sg[(base_it + 2u) * 32u + lane];
    uint4 o0, o1, o2;
    B64_V3_RESCALE(v0, ratios[base_it + 0u], o0);
    B64_V3_RESCALE(v1, ratios[base_it + 1u], o1);
    B64_V3_RESCALE(v2, ratios[base_it + 2u], o2);
    d_sg[(base_it + 0u) * 32u + lane] = o0;
    d_sg[(base_it + 1u) * 32u + lane] = o1;
    d_sg[(base_it + 2u) * 32u + lane] = o2;
  }
} else {
  for (int r = 0; r < sg_active; ++r) {
    const int row = sg_base + r;
    const device uint4* s_row = (const device uint4*)(YQ + size_t(row) * yq_s);
    device uint4* d_row = (device uint4*)(YQ_RF + size_t(row) * 1152u);
    const float rr_cur = rr[r];
#pragma clang loop unroll(full)
    for (uint b = 0u; b < 3u; ++b) {
      const uint c = b * 32u + lane;
      const float ratio = simd_shuffle(rr_cur, ushort(min(c >> 2u, 17u)));
      if (c < 72u) {
        const uint4 v = s_row[c];
        uint4 out_u;
        B64_V3_RESCALE(v, ratio, out_u);
        d_row[c] = out_u;
      }
    }
  }
}

#undef B64_V3_RESCALE
