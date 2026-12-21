// @qs_write_inputs: none
// Small-M sorted fused MXFP4 (GS=32) routed gate+up + clamped SwiGLU + routing weight (`DS41_HINT8_BATCH_MOE_MODE=3`).
// BM=4 (eliminates ~164-reg tr=5..8 register cliff -> 2x-3x higher AGX occupancy across all tiles!), NSG=8, COL2=2 (16 cols/TG),
// single base pointers + reused wv0/wv1 + unrolled K-loop (`UPL = KG / 32`), zero SMEM, bit-exact `dec_fp4_word` + `dec_up_act`.

const uint tile = threadgroup_position_in_grid.y;
if (tile >= tcount[0]) return;
const uint4 desc = ((const device uint4*)tiles)[tile];
const uint row_start = desc.x;
const uint expert = desc.y;
const uint tile_rows = desc.z;
if (tile_rows == 0u) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint col0 = (threadgroup_position_in_grid.x * uint(NSG) + sg) * 2u;
const uint col1 = col0 + 1u;
if (col0 >= uint(N)) return;

constexpr uint KW = uint(K) / 8u;
constexpr uint KG = uint(K) / 32u;
constexpr uint UPL = KG / 32u;
constexpr size_t S_C1 = size_t(KG);
constexpr size_t S_UP0 = size_t(N) * size_t(KG);
constexpr size_t S_UP1 = size_t(N + 1) * size_t(KG);

const size_t base0 = size_t(expert) * size_t(2 * N) + size_t(col0);
const device uint4* w_base = (const device uint4*)(w + base0 * KW);
const device uint8_t* s_base = scales + base0 * KG;

const uint tr = metal::min(tile_rows, 4u);
const float lv = lim[0];
const float d_es = DSCALE != 0 ? float(dsc[expert]) : 1.0f;

#define SM3_UNPACK_XF(XQ, XF) \
  const float XF[8] = {dec_up_bf(XQ.x, 0), dec_up_bf(XQ.x, 1), dec_up_bf(XQ.y, 0), dec_up_bf(XQ.y, 1), \
                       dec_up_bf(XQ.z, 0), dec_up_bf(XQ.z, 1), dec_up_bf(XQ.w, 0), dec_up_bf(XQ.w, 1)}

#define SM3_STORE_PAIR(R_OFF, G0, U0, G1, U1) { \
  const float wt_r = rw[row_start + (R_OFF)] * d_es; \
  float p0[2] = {(G0), (U0)}; \
  dec_fp4_expert_scales<GSCALE, USCALE, T>(p0, gsc, usc, expert); \
  out[size_t(row_start + (R_OFF)) * size_t(N) + size_t(col0)] = dec_up_act<T>(p0[0], p0[1], lv, wt_r); \
  float p1[2] = {(G1), (U1)}; \
  dec_fp4_expert_scales<GSCALE, USCALE, T>(p1, gsc, usc, expert); \
  out[size_t(row_start + (R_OFF)) * size_t(N) + size_t(col1)] = dec_up_act<T>(p1[0], p1[1], lv, wt_r); }

#ifdef DSV41_SM3_NO_UNROLL
#define SM3_K_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define SM3_K_UNROLL _Pragma("unroll")
#endif

if (tr == 1u) {
  const device uint4* xr0 = (const device uint4*)(x + size_t(rmap[row_start]) * size_t(K));
  float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
SM3_K_UNROLL
  for (uint k = 0u; k < UPL; ++k) {
    const uint u = k * 32u + lane;
    const uint4 q00 = w_base[u];
    const uint4 q10 = w_base[S_UP0 + u];
    const uint4 q01 = w_base[S_C1 + u];
    const uint4 q11 = w_base[S_UP1 + u];
    const float sc00 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
    const float sc10 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP0 + u]));
    const float sc01 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
    const float sc11 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP1 + u]));
    float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 xq = xr0[u * 4u + uint(c)];
      SM3_UNPACK_XF(xq, xf);
      float wv0[8], wv1[8];
      dec_fp4_word(c == 0 ? q00.x : c == 1 ? q00.y : c == 2 ? q00.z : q00.w, wv0);
      dec_fp4_word(c == 0 ? q10.x : c == 1 ? q10.y : c == 2 ? q10.z : q10.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) { d00 = fma(xf[i], wv0[i], d00); d10 = fma(xf[i], wv1[i], d10); }
      dec_fp4_word(c == 0 ? q01.x : c == 1 ? q01.y : c == 2 ? q01.z : q01.w, wv0);
      dec_fp4_word(c == 0 ? q11.x : c == 1 ? q11.y : c == 2 ? q11.z : q11.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) { d01 = fma(xf[i], wv0[i], d01); d11 = fma(xf[i], wv1[i], d11); }
    }
    a00 = fma(sc00, d00 * 16384.0f, a00);
    a10 = fma(sc10, d10 * 16384.0f, a10);
    a01 = fma(sc01, d01 * 16384.0f, a01);
    a11 = fma(sc11, d11 * 16384.0f, a11);
  }
  const float sg0 = simd_sum(a00), su0 = simd_sum(a10), sg1 = simd_sum(a01), su1 = simd_sum(a11);
  if (lane == 0u) { SM3_STORE_PAIR(0u, sg0, su0, sg1, su1) }
  return;
}

if (tr == 2u) {
  const device uint4* xr0 = (const device uint4*)(x + size_t(rmap[row_start + 0u]) * size_t(K));
  const device uint4* xr1 = (const device uint4*)(x + size_t(rmap[row_start + 1u]) * size_t(K));
  float2 a00 = float2(0.0f), a10 = float2(0.0f), a01 = float2(0.0f), a11 = float2(0.0f);
SM3_K_UNROLL
  for (uint k = 0u; k < UPL; ++k) {
    const uint u = k * 32u + lane;
    const uint4 q00 = w_base[u];
    const uint4 q10 = w_base[S_UP0 + u];
    const uint4 q01 = w_base[S_C1 + u];
    const uint4 q11 = w_base[S_UP1 + u];
    const float sc00 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
    const float sc10 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP0 + u]));
    const float sc01 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
    const float sc11 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP1 + u]));
    float2 d00 = float2(0.0f), d10 = float2(0.0f), d01 = float2(0.0f), d11 = float2(0.0f);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint idx4 = u * 4u + uint(c);
      const uint4 xq0 = xr0[idx4], xq1 = xr1[idx4];
      SM3_UNPACK_XF(xq0, xf0);
      SM3_UNPACK_XF(xq1, xf1);
      float wv0[8], wv1[8];
      dec_fp4_word(c == 0 ? q00.x : c == 1 ? q00.y : c == 2 ? q00.z : q00.w, wv0);
      dec_fp4_word(c == 0 ? q10.x : c == 1 ? q10.y : c == 2 ? q10.z : q10.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        d00.x = fma(xf0[i], wv0[i], d00.x); d10.x = fma(xf0[i], wv1[i], d10.x);
        d00.y = fma(xf1[i], wv0[i], d00.y); d10.y = fma(xf1[i], wv1[i], d10.y);
      }
      dec_fp4_word(c == 0 ? q01.x : c == 1 ? q01.y : c == 2 ? q01.z : q01.w, wv0);
      dec_fp4_word(c == 0 ? q11.x : c == 1 ? q11.y : c == 2 ? q11.z : q11.w, wv1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        d01.x = fma(xf0[i], wv0[i], d01.x); d11.x = fma(xf0[i], wv1[i], d11.x);
        d01.y = fma(xf1[i], wv0[i], d01.y); d11.y = fma(xf1[i], wv1[i], d11.y);
      }
    }
    a00 = fma(float2(sc00), d00 * 16384.0f, a00);
    a10 = fma(float2(sc10), d10 * 16384.0f, a10);
    a01 = fma(float2(sc01), d01 * 16384.0f, a01);
    a11 = fma(float2(sc11), d11 * 16384.0f, a11);
  }
  const float2 sg0 = float2(simd_sum(a00.x), simd_sum(a00.y));
  const float2 su0 = float2(simd_sum(a10.x), simd_sum(a10.y));
  const float2 sg1 = float2(simd_sum(a01.x), simd_sum(a01.y));
  const float2 su1 = float2(simd_sum(a11.x), simd_sum(a11.y));
  if (lane == 0u) {
    SM3_STORE_PAIR(0u, sg0.x, su0.x, sg1.x, su1.x)
    SM3_STORE_PAIR(1u, sg0.y, su0.y, sg1.y, su1.y)
  }
  return;
}

// tr == 3 or 4: reuse wv0/wv1 across col0 and col1 to stay under ~80 registers.
const device uint4* xr0 = (const device uint4*)(x + size_t(rmap[row_start + 0u]) * size_t(K));
const device uint4* xr1 = (const device uint4*)(x + size_t(rmap[row_start + 1u]) * size_t(K));
const device uint4* xr2 = (const device uint4*)(x + size_t(rmap[row_start + 2u]) * size_t(K));
const device uint4* xr3 = (const device uint4*)(x + size_t(rmap[row_start + (tr > 3u ? 3u : 2u)]) * size_t(K));
float4 a00 = float4(0.0f), a10 = float4(0.0f), a01 = float4(0.0f), a11 = float4(0.0f);
SM3_K_UNROLL
for (uint k = 0u; k < UPL; ++k) {
  const uint u = k * 32u + lane;
  const uint4 q00 = w_base[u];
  const uint4 q10 = w_base[S_UP0 + u];
  const uint4 q01 = w_base[S_C1 + u];
  const uint4 q11 = w_base[S_UP1 + u];
  const float sc00 = mlxserve_fp4_scale_of<32>(uint(s_base[u]));
  const float sc10 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP0 + u]));
  const float sc01 = mlxserve_fp4_scale_of<32>(uint(s_base[S_C1 + u]));
  const float sc11 = mlxserve_fp4_scale_of<32>(uint(s_base[S_UP1 + u]));
  float4 d00 = float4(0.0f), d10 = float4(0.0f), d01 = float4(0.0f), d11 = float4(0.0f);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint idx4 = u * 4u + uint(c);
    if constexpr (OPT_MODE != 0) {
      float wv00[8], wv10[8], wv01[8], wv11[8];
      dec_fp4_word(c == 0 ? q00.x : c == 1 ? q00.y : c == 2 ? q00.z : q00.w, wv00);
      dec_fp4_word(c == 0 ? q10.x : c == 1 ? q10.y : c == 2 ? q10.z : q10.w, wv10);
      dec_fp4_word(c == 0 ? q01.x : c == 1 ? q01.y : c == 2 ? q01.z : q01.w, wv01);
      dec_fp4_word(c == 0 ? q11.x : c == 1 ? q11.y : c == 2 ? q11.z : q11.w, wv11);
#define SM3_UP4_ROW(XR, COMP) { \
      const uint4 xq = XR[idx4]; SM3_UNPACK_XF(xq, xf); \
      _Pragma("unroll") for (int i = 0; i < 8; ++i) { \
        d00.COMP = fma(xf[i], wv00[i], d00.COMP); d10.COMP = fma(xf[i], wv10[i], d10.COMP); \
        d01.COMP = fma(xf[i], wv01[i], d01.COMP); d11.COMP = fma(xf[i], wv11[i], d11.COMP); } }
      SM3_UP4_ROW(xr0, x)
      SM3_UP4_ROW(xr1, y)
      SM3_UP4_ROW(xr2, z)
      if (tr > 3u) { SM3_UP4_ROW(xr3, w) }
#undef SM3_UP4_ROW
    } else {
      float wv0[8], wv1[8];
      dec_fp4_word(c == 0 ? q00.x : c == 1 ? q00.y : c == 2 ? q00.z : q00.w, wv0);
      dec_fp4_word(c == 0 ? q10.x : c == 1 ? q10.y : c == 2 ? q10.z : q10.w, wv1);
#define SM3_UP4_COL(XR, D0, D1, COMP) { \
      const uint4 xq = XR[idx4]; SM3_UNPACK_XF(xq, xf); \
      _Pragma("unroll") for (int i = 0; i < 8; ++i) { \
        D0.COMP = fma(xf[i], wv0[i], D0.COMP); D1.COMP = fma(xf[i], wv1[i], D1.COMP); } }
      SM3_UP4_COL(xr0, d00, d10, x)
      SM3_UP4_COL(xr1, d00, d10, y)
      SM3_UP4_COL(xr2, d00, d10, z)
      if (tr > 3u) { SM3_UP4_COL(xr3, d00, d10, w) }
      dec_fp4_word(c == 0 ? q01.x : c == 1 ? q01.y : c == 2 ? q01.z : q01.w, wv0);
      dec_fp4_word(c == 0 ? q11.x : c == 1 ? q11.y : c == 2 ? q11.z : q11.w, wv1);
      SM3_UP4_COL(xr0, d01, d11, x)
      SM3_UP4_COL(xr1, d01, d11, y)
      SM3_UP4_COL(xr2, d01, d11, z)
      if (tr > 3u) { SM3_UP4_COL(xr3, d01, d11, w) }
#undef SM3_UP4_COL
    }
  }
  a00 = fma(float4(sc00), d00 * 16384.0f, a00);
  a10 = fma(float4(sc10), d10 * 16384.0f, a10);
  a01 = fma(float4(sc01), d01 * 16384.0f, a01);
  a11 = fma(float4(sc11), d11 * 16384.0f, a11);
}
const float4 sg0 = float4(simd_sum(a00.x), simd_sum(a00.y), simd_sum(a00.z), simd_sum(a00.w));
const float4 su0 = float4(simd_sum(a10.x), simd_sum(a10.y), simd_sum(a10.z), simd_sum(a10.w));
const float4 sg1 = float4(simd_sum(a01.x), simd_sum(a01.y), simd_sum(a01.z), simd_sum(a01.w));
const float4 su1 = float4(simd_sum(a11.x), simd_sum(a11.y), simd_sum(a11.z), simd_sum(a11.w));
if (lane == 0u) {
  SM3_STORE_PAIR(0u, sg0.x, su0.x, sg1.x, su1.x)
  SM3_STORE_PAIR(1u, sg0.y, su0.y, sg1.y, su1.y)
  SM3_STORE_PAIR(2u, sg0.z, su0.z, sg1.z, su1.z)
  if (tr > 3u) { SM3_STORE_PAIR(3u, sg0.w, su0.w, sg1.w, su1.w) }
}
#undef SM3_UNPACK_XF
#undef SM3_STORE_PAIR
