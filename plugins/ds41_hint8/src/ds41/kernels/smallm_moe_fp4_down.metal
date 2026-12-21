// @qs_write_inputs: none
// Small-M sorted MXFP4 (GS=32) routed down projection (`DS41_HINT8_BATCH_MOE_MODE=3`).
// BM=4 (zero tr=5..8 register bloat -> max AGX occupancy), NSG=8, 8-lane K reduction (`KG=72 / 8 = 9` exact iters,
// zero tail lane waste vs 72/32=2.25!), 4 sub-cols x COL2 = 8 cols/sg = 64 cols/TG (80 TGs/tile, 4x fewer TGs & empty tail TGs).
// Exact 128-byte cache-line coalesced reads (`8 x uint4`), deterministic 3-step XOR tree sum, zero SMEM, zero float atomics.

const uint tile = threadgroup_position_in_grid.y;
if (tile >= tcount[0]) return;
const uint4 desc = ((const device uint4*)tiles)[tile];
const uint row_start = desc.x;
const uint expert = desc.y;
const uint tile_rows = desc.z;
if (tile_rows == 0u) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint k_lane = lane & 7u;
const uint c_sub = lane >> 3;
const uint col0 = ((threadgroup_position_in_grid.x * uint(NSG) + sg) * 4u + c_sub) * 2u;
const uint col1 = col0 + 1u;
if (col0 >= uint(D)) return;

constexpr uint KW = uint(K) / 8u;
constexpr uint KG = uint(K) / 32u;
constexpr uint UPL = KG / 8u;
constexpr size_t S_C1 = size_t(KG);

const size_t base0 = size_t(expert) * size_t(D) + size_t(col0);
const device uint4* w_base = (const device uint4*)(w + base0 * KW);
const device uint8_t* s_base = scales + base0 * KG;

const uint tr = metal::min(tile_rows, 4u);

#define SM3_UNPACK_XF(XQ, XF) \
  const float XF[8] = {dec_up_bf(XQ.x, 0), dec_up_bf(XQ.x, 1), dec_up_bf(XQ.y, 0), dec_up_bf(XQ.y, 1), \
                       dec_up_bf(XQ.z, 0), dec_up_bf(XQ.z, 1), dec_up_bf(XQ.w, 0), dec_up_bf(XQ.w, 1)}

#define SM3_SUM8(V) { \
  (V) += simd_shuffle_xor((V), 4); \
  (V) += simd_shuffle_xor((V), 2); \
  (V) += simd_shuffle_xor((V), 1); }

#define SM3_STORE_DN(R_OFF, V0, V1) { \
  out[size_t(row_start + (R_OFF)) * size_t(D) + size_t(col0)] = T(V0); \
  out[size_t(row_start + (R_OFF)) * size_t(D) + size_t(col1)] = T(V1); }

if (tr == 1u) {
  const device uint4* xr0 = (const device uint4*)(x + size_t(row_start) * size_t(K));
  float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
  for (uint k = 0u; k < UPL; ++k) {
    const uint u = k * 8u + k_lane;
    const uint4 q0 = w_base[u];
    const uint4 q1 = w_base[S_C1 + u];
    const float sc0 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
    const float sc1 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 xq = xr0[u * 4u + uint(c)];
      SM3_UNPACK_XF(xq, xf);
      float wv0[8], wv1[8];
      dec_fp4_word(c == 0 ? q0.x : c == 1 ? q0.y : c == 2 ? q0.z : q0.w, wv0);
      dec_fp4_word(c == 0 ? q1.x : c == 1 ? q1.y : c == 2 ? q1.z : q1.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) { d0 = fma(xf[i], wv0[i], d0); d1 = fma(xf[i], wv1[i], d1); }
    }
    a0 = fma(sc0, d0 * 16384.0f, a0);
    a1 = fma(sc1, d1 * 16384.0f, a1);
  }
  SM3_SUM8(a0)
  SM3_SUM8(a1)
  if (k_lane == 0u) { SM3_STORE_DN(0u, a0, a1) }
  return;
}

if (tr == 2u) {
  const device uint4* xr0 = (const device uint4*)(x + size_t(row_start + 0u) * size_t(K));
  const device uint4* xr1 = (const device uint4*)(x + size_t(row_start + 1u) * size_t(K));
  float2 a0 = float2(0.0f), a1 = float2(0.0f);
#pragma unroll
  for (uint k = 0u; k < UPL; ++k) {
    const uint u = k * 8u + k_lane;
    const uint4 q0 = w_base[u];
    const uint4 q1 = w_base[S_C1 + u];
    const float sc0 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
    const float sc1 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
    float2 d0 = float2(0.0f), d1 = float2(0.0f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint idx4 = u * 4u + uint(c);
      const uint4 xq0 = xr0[idx4], xq1 = xr1[idx4];
      SM3_UNPACK_XF(xq0, xf0);
      SM3_UNPACK_XF(xq1, xf1);
      float wv0[8], wv1[8];
      dec_fp4_word(c == 0 ? q0.x : c == 1 ? q0.y : c == 2 ? q0.z : q0.w, wv0);
      dec_fp4_word(c == 0 ? q1.x : c == 1 ? q1.y : c == 2 ? q1.z : q1.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        d0.x = fma(xf0[i], wv0[i], d0.x); d1.x = fma(xf0[i], wv1[i], d1.x);
        d0.y = fma(xf1[i], wv0[i], d0.y); d1.y = fma(xf1[i], wv1[i], d1.y);
      }
    }
    a0 = fma(float2(sc0), d0 * 16384.0f, a0);
    a1 = fma(float2(sc1), d1 * 16384.0f, a1);
  }
  SM3_SUM8(a0.x) SM3_SUM8(a0.y)
  SM3_SUM8(a1.x) SM3_SUM8(a1.y)
  if (k_lane == 0u) {
    SM3_STORE_DN(0u, a0.x, a1.x)
    SM3_STORE_DN(1u, a0.y, a1.y)
  }
  return;
}

const device uint4* xr0 = (const device uint4*)(x + size_t(row_start + 0u) * size_t(K));
const device uint4* xr1 = (const device uint4*)(x + size_t(row_start + 1u) * size_t(K));
const device uint4* xr2 = (const device uint4*)(x + size_t(row_start + 2u) * size_t(K));
const device uint4* xr3 = (const device uint4*)(x + size_t(row_start + (tr > 3u ? 3u : 2u)) * size_t(K));
float4 a0 = float4(0.0f), a1 = float4(0.0f);
#pragma unroll
for (uint k = 0u; k < UPL; ++k) {
  const uint u = k * 8u + k_lane;
  const uint4 q0 = w_base[u];
  const uint4 q1 = w_base[S_C1 + u];
  const float sc0 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
  const float sc1 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
  float4 d0 = float4(0.0f), d1 = float4(0.0f);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint idx4 = u * 4u + uint(c);
    float wv0[8], wv1[8];
    dec_fp4_word(c == 0 ? q0.x : c == 1 ? q0.y : c == 2 ? q0.z : q0.w, wv0);
    dec_fp4_word(c == 0 ? q1.x : c == 1 ? q1.y : c == 2 ? q1.z : q1.w, wv1);
#define SM3_DN4_ROW(XR, COMP) { \
    const uint4 xq = XR[idx4]; SM3_UNPACK_XF(xq, xf); \
    _Pragma("unroll") for (int i = 0; i < 8; ++i) { d0.COMP = fma(xf[i], wv0[i], d0.COMP); d1.COMP = fma(xf[i], wv1[i], d1.COMP); } }
    SM3_DN4_ROW(xr0, x)
    SM3_DN4_ROW(xr1, y)
    SM3_DN4_ROW(xr2, z)
    if (tr > 3u) { SM3_DN4_ROW(xr3, w) }
#undef SM3_DN4_ROW
  }
  a0 = fma(float4(sc0), d0 * 16384.0f, a0);
  a1 = fma(float4(sc1), d1 * 16384.0f, a1);
}
SM3_SUM8(a0.x) SM3_SUM8(a0.y) SM3_SUM8(a0.z) SM3_SUM8(a0.w)
SM3_SUM8(a1.x) SM3_SUM8(a1.y) SM3_SUM8(a1.z) SM3_SUM8(a1.w)
if (k_lane == 0u) {
  SM3_STORE_DN(0u, a0.x, a1.x)
  SM3_STORE_DN(1u, a0.y, a1.y)
  SM3_STORE_DN(2u, a0.z, a1.z)
  if (tr > 3u) { SM3_STORE_DN(3u, a0.w, a1.w) }
}
#undef SM3_UNPACK_XF
#undef SM3_SUM8
#undef SM3_STORE_DN
