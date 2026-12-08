// Inkling 2, a few rows (8 lanes per quarter, 4 rows per SIMD group): the gate_up projection and soft-capped SwiGLU
// of picks grouped by expert for NVFP4 (FMT == 0, GS == 16, BITS == 4) and INT8 (FMT == 4), K % 128 == 0, I % 4 == 0.
// SWAP_GRID == 0: grid (32 * MAX_TILES, I / 4, 1), threadgroup (32, SGS, 1)
// SWAP_GRID == 1: grid (32 * ceil_div(I / 4, SGS), SGS * MAX_TILES, 1), threadgroup (32, SGS, 1)
// Each quarter of a SIMD group (8 lanes, 32 elements/lane/sweep => 256 elements/sweep) owns one intermediate row.
// Template constants: T, K, I, GS, FMT, BITS, S, SCALED, KSEL, BM, ROT_H, SWAP_GRID, SGS, SPLIT_W.

#ifndef OPT_H4_LUT
#define OPT_H4_LUT 0
#endif

(void)WB;
(void)ROT_H;
(void)BITS;
(void)FMT;
(void)GS;
(void)SGS;
(void)sizeof(S);
if constexpr (!((FMT == 0 && GS == 16 && BITS == 4) || FMT == 4) || (K % 128 != 0) || (I % 4 != 0)) return;

const uint lane = thread_index_in_simdgroup;
const uint sub = lane & 7u;
const uint qtr = lane >> 3;
const uint tile = SWAP_GRID ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint row_quad = SWAP_GRID ? (threadgroup_position_in_grid.x * uint(SGS) + thread_position_in_threadgroup.y) : thread_position_in_grid.y;
const uint row0 = row_quad * 4u + qtr;
if (row0 >= uint(I)) return;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];

const uint tbase = tile * uint(BM);
const uint p0 = TPICK[tbase + 0u];
const uint p1 = (cnt > 1u) ? TPICK[tbase + 1u] : p0;
const uint p2 = (cnt > 2u) ? TPICK[tbase + 2u] : p0;
const uint p3 = (cnt > 3u) ? TPICK[tbase + 3u] : p0;
const uint r0 = p0 / KSEL;
const uint r1 = p1 / KSEL;
const uint r2 = p2 / KSEL;
const uint r3 = p3 / KSEL;

constexpr uint WPR = K / 8;
constexpr uint SPR = (GS > 0) ? (uint(K) / uint(GS)) : 0u;
const size_t base = size_t(exp_id) * (2u * uint(I)) + 2u * size_t(row0);
const device uint* wrow_g = (const device uint*)WQ + base * WPR;
const device uint* wrow_u = wrow_g + WPR;
const device uchar* srow_g = (const device uchar*)WS + base * SPR;
const device uchar* srow_u = srow_g + SPR;
const device int8_t* i8g = (const device int8_t*)WQ + base * K;
const device int8_t* i8u = i8g + K;
const float sg_row = (FMT == 4) ? ((const device float*)WS)[base] : 1.0f;
const float su_row = (FMT == 4) ? ((const device float*)WS)[base + 1u] : 1.0f;

#define STORE_SWIGLU(RAW_G, RAW_U, PK) do { \
    const float raw_g_s = (FMT == 4) ? ((RAW_G) * sg_row) : ((RAW_G) * 4194304.0f); \
    const float raw_u_s = (FMT == 4) ? ((RAW_U) * su_row) : ((RAW_U) * 4194304.0f); \
    const float sc = SCALED ? SC[exp_id] : 1.0f; \
    const float g = float(T(raw_g_s)) * sc; \
    const float u = float(T(raw_u_s)) * sc; \
    const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]); \
    ACT[size_t(PK) * I + row0] = T(capped / (1.0f + precise::exp(-g))); \
} while (0)

#if OPT_H4_LUT != 0
#define STEP_16_SINGLE(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16(x0p + (K_OFF), x0, x1, x2, x3); \
    half4 h0, h1, h2, h3; \
    float s_v; \
    MSV_INK2_DECODE16_FP4_H4_LUT(QG2, SG_BYTE, h0, h1, h2, h3, s_v); \
    ag0 = fma(dot(x0, float4(h0)) + dot(x1, float4(h1)) + dot(x2, float4(h2)) + dot(x3, float4(h3)), s_v, ag0); \
    MSV_INK2_DECODE16_FP4_H4_LUT(QU2, SU_BYTE, h0, h1, h2, h3, s_v); \
    au0 = fma(dot(x0, float4(h0)) + dot(x1, float4(h1)) + dot(x2, float4(h2)) + dot(x3, float4(h3)), s_v, au0); \
} while (0)
#else
#define STEP_16_SINGLE(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16(x0p + (K_OFF), x0, x1, x2, x3); \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        float s_v; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, f0, f1, f2, f3, s_v); \
        ag0 += (dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3)) * s_v; \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, f0, f1, f2, f3, s_v); \
        au0 += (dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3)) * s_v; \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        float sg, su; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, fg0, fg1, fg2, fg3, sg); \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, fu0, fu1, fu2, fu3, su); \
        ag0 += (dot(x0, fg0) + dot(x1, fg1) + dot(x2, fg2) + dot(x3, fg3)) * sg; \
        au0 += (dot(x0, fu0) + dot(x1, fu1) + dot(x2, fu2) + dot(x3, fu3)) * su; \
    } \
} while (0)
#endif

#define STEP_16_SINGLE_I8(K_OFF) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16(x0p + (K_OFF), x0, x1, x2, x3); \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), f0, f1, f2, f3); \
        ag0 += dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), f0, f1, f2, f3); \
        au0 += dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), fg0, fg1, fg2, fg3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), fu0, fu1, fu2, fu3); \
        ag0 += dot(x0, fg0) + dot(x1, fg1) + dot(x2, fg2) + dot(x3, fg3); \
        au0 += dot(x0, fu0) + dot(x1, fu1) + dot(x2, fu2) + dot(x3, fu3); \
    } \
} while (0)

if (cnt == 1u) {
    float ag0 = 0.0f, au0 = 0.0f;
    const device T* x0p = X + size_t(r0) * K;
    uint k_base = 0u;
    for (; k_base + 256u <= uint(K); k_base += 256u) {
        const uint k = k_base + sub * 32u;
        if constexpr (FMT == 4) {
            STEP_16_SINGLE_I8(k);
            STEP_16_SINGLE_I8(k + 16u);
        } else {
            const uint c2 = k >> 5;
            const uint4 qg = ((const device uint4*)wrow_g)[c2];
            const uint4 qu = ((const device uint4*)wrow_u)[c2];
            const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
            const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
            STEP_16_SINGLE(uint2(qg.x, qg.y), sg2 & 0xFFu, uint2(qu.x, qu.y), su2 & 0xFFu, k);
            STEP_16_SINGLE(uint2(qg.z, qg.w), sg2 >> 8,    uint2(qu.z, qu.w), su2 >> 8,    k + 16u);
        }
    }
    if constexpr ((K % 256) != 0) {
        for (uint k = k_base + sub * 16u; k < uint(K); k += 128u) {
            if constexpr (FMT == 4) {
                STEP_16_SINGLE_I8(k);
            } else {
                const uint c = k >> 4;
                STEP_16_SINGLE(((const device uint2*)wrow_g)[c], srow_g[c], ((const device uint2*)wrow_u)[c], srow_u[c], k);
            }
        }
    }
    MSV_INK2_SUM8(ag0);
    MSV_INK2_SUM8(au0);
    if (sub == 0u) {
        STORE_SWIGLU(ag0, au0, p0);
    }
    return;
}

#define ACC_BOTH_PTR(XP, K_OFF, AG, AU) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16((XP) + (K_OFF), x0, x1, x2, x3); \
    const float dg = dot(x0, fg0) + dot(x1, fg1) + dot(x2, fg2) + dot(x3, fg3); \
    const float du = dot(x0, fu0) + dot(x1, fu1) + dot(x2, fu2) + dot(x3, fu3); \
    if constexpr (FMT == 4) { \
        (AG) += dg; \
        (AU) += du; \
    } else { \
        (AG) += dg * sg; \
        (AU) += du * su; \
    } \
} while (0)

#define ACC_BOTH_AT(R_IDX, K_OFF, AG, AU) ACC_BOTH_PTR(X + size_t(R_IDX) * K, K_OFF, AG, AU)

#define ACC_BOTH_4_PTR(K_OFF) do { \
    ACC_BOTH_PTR(x0p, K_OFF, ag0, au0); \
    if (cnt > 1u) ACC_BOTH_PTR(x1p, K_OFF, ag1, au1); \
    if (cnt > 2u) ACC_BOTH_PTR(x2p, K_OFF, ag2, au2); \
    if (cnt > 3u) ACC_BOTH_PTR(x3p, K_OFF, ag3, au3); \
} while (0)

#define ACC_BOTH_4(K_OFF) do { \
    ACC_BOTH_AT(r0, K_OFF, ag0, au0); \
    if (cnt > 1u) ACC_BOTH_AT(r1, K_OFF, ag1, au1); \
    if (cnt > 2u) ACC_BOTH_AT(r2, K_OFF, ag2, au2); \
    if (cnt > 3u) ACC_BOTH_AT(r3, K_OFF, ag3, au3); \
} while (0)

#define ACC_ONE_PTR(XP, K_OFF, ACC) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16((XP) + (K_OFF), x0, x1, x2, x3); \
    const float d = dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
    if constexpr (FMT == 4) { \
        (ACC) += d; \
    } else { \
        (ACC) += d * s_v; \
    } \
} while (0)

#define ACC_ONE_AT(R_IDX, K_OFF, ACC) ACC_ONE_PTR(X + size_t(R_IDX) * K, K_OFF, ACC)

#define ACC_ONE_4_PTR(K_OFF, A0, A1, A2, A3) do { \
    ACC_ONE_PTR(x0p, K_OFF, A0); \
    if (cnt > 1u) ACC_ONE_PTR(x1p, K_OFF, A1); \
    if (cnt > 2u) ACC_ONE_PTR(x2p, K_OFF, A2); \
    if (cnt > 3u) ACC_ONE_PTR(x3p, K_OFF, A3); \
} while (0)

#define ACC_ONE_4(K_OFF, A0, A1, A2, A3) do { \
    ACC_ONE_AT(r0, K_OFF, A0); \
    if (cnt > 1u) ACC_ONE_AT(r1, K_OFF, A1); \
    if (cnt > 2u) ACC_ONE_AT(r2, K_OFF, A2); \
    if (cnt > 3u) ACC_ONE_AT(r3, K_OFF, A3); \
} while (0)

#define ACC_ONE_8(K_OFF, A0, A1, A2, A3, A4, A5, A6, A7) do { \
    ACC_ONE_AT(r0, K_OFF, A0); \
    ACC_ONE_AT(r1, K_OFF, A1); \
    ACC_ONE_AT(r2, K_OFF, A2); \
    ACC_ONE_AT(r3, K_OFF, A3); \
    ACC_ONE_AT(r4, K_OFF, A4); \
    if (cnt > 5u) ACC_ONE_AT(r5, K_OFF, A5); \
    if (cnt > 6u) ACC_ONE_AT(r6, K_OFF, A6); \
    if (cnt > 7u) ACC_ONE_AT(r7, K_OFF, A7); \
} while (0)

#define STEP_16_4_PTR(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        float s_v; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, f0, f1, f2, f3, s_v); \
        ACC_ONE_4_PTR(K_OFF, ag0, ag1, ag2, ag3); \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, f0, f1, f2, f3, s_v); \
        ACC_ONE_4_PTR(K_OFF, au0, au1, au2, au3); \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        float sg, su; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, fg0, fg1, fg2, fg3, sg); \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, fu0, fu1, fu2, fu3, su); \
        ACC_BOTH_4_PTR(K_OFF); \
    } \
} while (0)

#define STEP_16_I8_4_PTR(K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        const float s_v = 1.0f; (void)s_v; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), f0, f1, f2, f3); \
        ACC_ONE_4_PTR(K_OFF, ag0, ag1, ag2, ag3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), f0, f1, f2, f3); \
        ACC_ONE_4_PTR(K_OFF, au0, au1, au2, au3); \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        const float sg = 1.0f, su = 1.0f; (void)sg; (void)su; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), fg0, fg1, fg2, fg3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), fu0, fu1, fu2, fu3); \
        ACC_BOTH_4_PTR(K_OFF); \
    } \
} while (0)

#define STEP_16_4(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        float s_v; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, f0, f1, f2, f3, s_v); \
        ACC_ONE_4(K_OFF, ag0, ag1, ag2, ag3); \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, f0, f1, f2, f3, s_v); \
        ACC_ONE_4(K_OFF, au0, au1, au2, au3); \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        float sg, su; \
        MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, fg0, fg1, fg2, fg3, sg); \
        MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, fu0, fu1, fu2, fu3, su); \
        ACC_BOTH_4(K_OFF); \
    } \
} while (0)

#define STEP_16_I8_4(K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        const float s_v = 1.0f; (void)s_v; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), f0, f1, f2, f3); \
        ACC_ONE_4(K_OFF, ag0, ag1, ag2, ag3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), f0, f1, f2, f3); \
        ACC_ONE_4(K_OFF, au0, au1, au2, au3); \
    } else { \
        float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3; \
        const float sg = 1.0f, su = 1.0f; (void)sg; (void)su; \
        msv_ink2_decode16_i8_f4(i8g, (K_OFF), fg0, fg1, fg2, fg3); \
        msv_ink2_decode16_i8_f4(i8u, (K_OFF), fu0, fu1, fu2, fu3); \
        ACC_BOTH_4(K_OFF); \
    } \
} while (0)

#define STEP_16_SEQ8(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    float4 f0, f1, f2, f3; \
    float s_v; \
    MSV_INK2_DECODE16_FP4_F32(QG2, SG_BYTE, f0, f1, f2, f3, s_v); \
    ACC_ONE_8(K_OFF, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7); \
    MSV_INK2_DECODE16_FP4_F32(QU2, SU_BYTE, f0, f1, f2, f3, s_v); \
    ACC_ONE_8(K_OFF, au0, au1, au2, au3, au4, au5, au6, au7); \
} while (0)

#define STEP_16_I8_SEQ8(K_OFF) do { \
    float4 f0, f1, f2, f3; \
    const float s_v = 1.0f; (void)s_v; \
    msv_ink2_decode16_i8_f4(i8g, (K_OFF), f0, f1, f2, f3); \
    ACC_ONE_8(K_OFF, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7); \
    msv_ink2_decode16_i8_f4(i8u, (K_OFF), f0, f1, f2, f3); \
    ACC_ONE_8(K_OFF, au0, au1, au2, au3, au4, au5, au6, au7); \
} while (0)

#define RUN_K_LOOP(STEP_FP4, STEP_I8) do { \
    uint k_base = 0u; \
    for (; k_base + 256u <= uint(K); k_base += 256u) { \
        const uint k = k_base + sub * 32u; \
        if constexpr (FMT == 4) { \
            STEP_I8(k); \
            STEP_I8(k + 16u); \
        } else { \
            const uint c2 = k >> 5; \
            const uint4 qg = ((const device uint4*)wrow_g)[c2]; \
            const uint4 qu = ((const device uint4*)wrow_u)[c2]; \
            const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u)); \
            const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u)); \
            STEP_FP4(uint2(qg.x, qg.y), sg2 & 0xFFu, uint2(qu.x, qu.y), su2 & 0xFFu, k); \
            STEP_FP4(uint2(qg.z, qg.w), sg2 >> 8,    uint2(qu.z, qu.w), su2 >> 8,    k + 16u); \
        } \
    } \
    if constexpr ((K % 256) != 0) { \
        for (uint k = k_base + sub * 16u; k < uint(K); k += 128u) { \
            if constexpr (FMT == 4) { \
                STEP_I8(k); \
            } else { \
                const uint c = k >> 4; \
                STEP_FP4(((const device uint2*)wrow_g)[c], srow_g[c], ((const device uint2*)wrow_u)[c], srow_u[c], k); \
            } \
        } \
    } \
} while (0)

#if OPT_H4_LUT != 0
#define STEP_16_C2_H4(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    float4 x00, x01, x02, x03, x10, x11, x12, x13; \
    MSV_INK2_LOAD_VEC16(x0p + (K_OFF), x00, x01, x02, x03); \
    MSV_INK2_LOAD_VEC16(x1p + (K_OFF), x10, x11, x12, x13); \
    half4 h0, h1, h2, h3; \
    float s_v; \
    MSV_INK2_DECODE16_FP4_H4_LUT(QG2, SG_BYTE, h0, h1, h2, h3, s_v); \
    const float4 wg0 = float4(h0), wg1 = float4(h1), wg2 = float4(h2), wg3 = float4(h3); \
    ag0 = fma(dot(x00, wg0) + dot(x01, wg1) + dot(x02, wg2) + dot(x03, wg3), s_v, ag0); \
    ag1 = fma(dot(x10, wg0) + dot(x11, wg1) + dot(x12, wg2) + dot(x13, wg3), s_v, ag1); \
    MSV_INK2_DECODE16_FP4_H4_LUT(QU2, SU_BYTE, h0, h1, h2, h3, s_v); \
    const float4 wu0 = float4(h0), wu1 = float4(h1), wu2 = float4(h2), wu3 = float4(h3); \
    au0 = fma(dot(x00, wu0) + dot(x01, wu1) + dot(x02, wu2) + dot(x03, wu3), s_v, au0); \
    au1 = fma(dot(x10, wu0) + dot(x11, wu1) + dot(x12, wu2) + dot(x13, wu3), s_v, au1); \
} while (0)

#define ACC_BOTH_H4_PTR(XP, K_OFF, AG, AU) do { \
    float4 x0, x1, x2, x3; \
    MSV_INK2_LOAD_VEC16((XP) + (K_OFF), x0, x1, x2, x3); \
    const float dg = dot(x0, float4(hg0)) + dot(x1, float4(hg1)) + dot(x2, float4(hg2)) + dot(x3, float4(hg3)); \
    const float du = dot(x0, float4(hu0)) + dot(x1, float4(hu1)) + dot(x2, float4(hu2)) + dot(x3, float4(hu3)); \
    (AG) = fma(dg, sg, (AG)); \
    (AU) = fma(du, su, (AU)); \
} while (0)

#define STEP_16_4_H4(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    half4 hg0, hg1, hg2, hg3, hu0, hu1, hu2, hu3; \
    float sg, su; \
    MSV_INK2_DECODE16_FP4_H4_LUT(QG2, SG_BYTE, hg0, hg1, hg2, hg3, sg); \
    MSV_INK2_DECODE16_FP4_H4_LUT(QU2, SU_BYTE, hu0, hu1, hu2, hu3, su); \
    ACC_BOTH_H4_PTR(x0p, K_OFF, ag0, au0); \
    ACC_BOTH_H4_PTR(x1p, K_OFF, ag1, au1); \
    if (cnt > 2u) ACC_BOTH_H4_PTR(x2p, K_OFF, ag2, au2); \
    if (cnt > 3u) ACC_BOTH_H4_PTR(x3p, K_OFF, ag3, au3); \
} while (0)

#define STEP_16_8_H4(QG2, SG_BYTE, QU2, SU_BYTE, K_OFF) do { \
    half4 hg0, hg1, hg2, hg3, hu0, hu1, hu2, hu3; \
    float sg, su; \
    MSV_INK2_DECODE16_FP4_H4_LUT(QG2, SG_BYTE, hg0, hg1, hg2, hg3, sg); \
    MSV_INK2_DECODE16_FP4_H4_LUT(QU2, SU_BYTE, hu0, hu1, hu2, hu3, su); \
    ACC_BOTH_H4_PTR(x0p, K_OFF, ag0, au0); \
    ACC_BOTH_H4_PTR(x1p, K_OFF, ag1, au1); \
    ACC_BOTH_H4_PTR(x2p, K_OFF, ag2, au2); \
    ACC_BOTH_H4_PTR(x3p, K_OFF, ag3, au3); \
    ACC_BOTH_H4_PTR(x4p, K_OFF, ag4, au4); \
    if (cnt > 5u) ACC_BOTH_H4_PTR(x5p, K_OFF, ag5, au5); \
    if (cnt > 6u) ACC_BOTH_H4_PTR(x6p, K_OFF, ag6, au6); \
    if (cnt > 7u) ACC_BOTH_H4_PTR(x7p, K_OFF, ag7, au7); \
} while (0)
#endif

if constexpr (BM > 4) {
#if OPT_H4_LUT != 0
    if (cnt == 2u && FMT == 0) {
        const device T* x0p = X + size_t(r0) * K;
        const device T* x1p = X + size_t(r1) * K;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        #define STEP_16_BM8_C2_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
        RUN_K_LOOP(STEP_16_C2_H4, STEP_16_BM8_C2_I8_NOOP);
        #undef STEP_16_BM8_C2_I8_NOOP
        MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
        MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1);
        if (sub < 2u) {
            const float raw_g = (sub == 0u) ? ag0 : ag1;
            const float raw_u = (sub == 0u) ? au0 : au1;
            const uint pk = (sub == 0u) ? p0 : p1;
            STORE_SWIGLU(raw_g, raw_u, pk);
        }
    } else
#endif
    if (cnt <= 4u) {
        const device T* x0p = X + size_t(r0) * K;
        const device T* x1p = X + size_t(r1) * K;
        const device T* x2p = X + size_t(r2) * K;
        const device T* x3p = X + size_t(r3) * K;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
#if OPT_H4_LUT != 0
        if constexpr (FMT == 0) {
            #define STEP_16_BM8_4_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
            RUN_K_LOOP(STEP_16_4_H4, STEP_16_BM8_4_I8_NOOP);
            #undef STEP_16_BM8_4_I8_NOOP
        } else {
            RUN_K_LOOP(STEP_16_4_PTR, STEP_16_I8_4_PTR);
        }
#else
        RUN_K_LOOP(STEP_16_4_PTR, STEP_16_I8_4_PTR);
#endif
        MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
        if (cnt > 1u) { MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1); }
        if (cnt > 2u) { MSV_INK2_SUM8(ag2); MSV_INK2_SUM8(au2); }
        if (cnt > 3u) { MSV_INK2_SUM8(ag3); MSV_INK2_SUM8(au3); }
        if (sub < cnt) {
            const float raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
            const float raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
            const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
            STORE_SWIGLU(raw_g, raw_u, pk);
        }
    } else {
        const uint p4 = TPICK[tbase + 4u];
        const uint p5 = (cnt > 5u) ? TPICK[tbase + 5u] : p0;
        const uint p6 = (cnt > 6u) ? TPICK[tbase + 6u] : p0;
        const uint p7 = (cnt > 7u) ? TPICK[tbase + 7u] : p0;
        const uint r4 = p4 / KSEL;
        const uint r5 = p5 / KSEL;
        const uint r6 = p6 / KSEL;
        const uint r7 = p7 / KSEL;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
#if OPT_H4_LUT != 0
        if constexpr (FMT == 0) {
            const device T* x0p = X + size_t(r0) * K;
            const device T* x1p = X + size_t(r1) * K;
            const device T* x2p = X + size_t(r2) * K;
            const device T* x3p = X + size_t(r3) * K;
            const device T* x4p = X + size_t(r4) * K;
            const device T* x5p = X + size_t(r5) * K;
            const device T* x6p = X + size_t(r6) * K;
            const device T* x7p = X + size_t(r7) * K;
            #define STEP_16_BM8_8_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
            RUN_K_LOOP(STEP_16_8_H4, STEP_16_BM8_8_I8_NOOP);
            #undef STEP_16_BM8_8_I8_NOOP
        } else {
            RUN_K_LOOP(STEP_16_SEQ8, STEP_16_I8_SEQ8);
        }
#else
        RUN_K_LOOP(STEP_16_SEQ8, STEP_16_I8_SEQ8);
#endif
        MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
        MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1);
        MSV_INK2_SUM8(ag2); MSV_INK2_SUM8(au2);
        MSV_INK2_SUM8(ag3); MSV_INK2_SUM8(au3);
        MSV_INK2_SUM8(ag4); MSV_INK2_SUM8(au4);
        if (cnt > 5u) { MSV_INK2_SUM8(ag5); MSV_INK2_SUM8(au5); }
        if (cnt > 6u) { MSV_INK2_SUM8(ag6); MSV_INK2_SUM8(au6); }
        if (cnt > 7u) { MSV_INK2_SUM8(ag7); MSV_INK2_SUM8(au7); }
        if (sub < cnt) {
            float raw_g, raw_u;
            uint pk;
            switch (sub) {
                case 0u: raw_g = ag0; raw_u = au0; pk = p0; break;
                case 1u: raw_g = ag1; raw_u = au1; pk = p1; break;
                case 2u: raw_g = ag2; raw_u = au2; pk = p2; break;
                case 3u: raw_g = ag3; raw_u = au3; pk = p3; break;
                case 4u: raw_g = ag4; raw_u = au4; pk = p4; break;
                case 5u: raw_g = ag5; raw_u = au5; pk = p5; break;
                case 6u: raw_g = ag6; raw_u = au6; pk = p6; break;
                default: raw_g = ag7; raw_u = au7; pk = p7; break;
            }
            STORE_SWIGLU(raw_g, raw_u, pk);
        }
    }
} else {
#if OPT_H4_LUT != 0
    if (cnt == 2u && FMT == 0) {
        const device T* x0p = X + size_t(r0) * K;
        const device T* x1p = X + size_t(r1) * K;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        #define STEP_16_C2_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
        RUN_K_LOOP(STEP_16_C2_H4, STEP_16_C2_I8_NOOP);
        #undef STEP_16_C2_I8_NOOP
        MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
        MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1);
        if (sub < 2u) {
            const float raw_g = (sub == 0u) ? ag0 : ag1;
            const float raw_u = (sub == 0u) ? au0 : au1;
            const uint pk = (sub == 0u) ? p0 : p1;
            STORE_SWIGLU(raw_g, raw_u, pk);
        }
    } else {
        const device T* x0p = X + size_t(r0) * K;
        const device T* x1p = X + size_t(r1) * K;
        const device T* x2p = X + size_t(r2) * K;
        const device T* x3p = X + size_t(r3) * K;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
        RUN_K_LOOP(STEP_16_4_H4, STEP_16_I8_4);
        MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
        if (cnt > 1u) { MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1); }
        if (cnt > 2u) { MSV_INK2_SUM8(ag2); MSV_INK2_SUM8(au2); }
        if (cnt > 3u) { MSV_INK2_SUM8(ag3); MSV_INK2_SUM8(au3); }
        if (sub < cnt) {
            const float raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
            const float raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
            const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
            STORE_SWIGLU(raw_g, raw_u, pk);
        }
    }
#else
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    RUN_K_LOOP(STEP_16_4, STEP_16_I8_4);
    MSV_INK2_SUM8(ag0); MSV_INK2_SUM8(au0);
    if (cnt > 1u) { MSV_INK2_SUM8(ag1); MSV_INK2_SUM8(au1); }
    if (cnt > 2u) { MSV_INK2_SUM8(ag2); MSV_INK2_SUM8(au2); }
    if (cnt > 3u) { MSV_INK2_SUM8(ag3); MSV_INK2_SUM8(au3); }
    if (sub < cnt) {
        const float raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
        const float raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
        const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        STORE_SWIGLU(raw_g, raw_u, pk);
    }
#endif
}

#if OPT_H4_LUT != 0
#undef STEP_16_8_H4
#undef STEP_16_4_H4
#undef ACC_BOTH_H4_PTR
#undef STEP_16_C2_H4
#endif

#undef RUN_K_LOOP
#undef STEP_16_I8_SEQ8
#undef STEP_16_SEQ8
#undef STEP_16_I8_4
#undef STEP_16_4
#undef STEP_16_I8_4_PTR
#undef STEP_16_4_PTR
#undef ACC_ONE_8
#undef ACC_ONE_4
#undef ACC_ONE_4_PTR
#undef ACC_ONE_AT
#undef ACC_ONE_PTR
#undef ACC_BOTH_4
#undef ACC_BOTH_4_PTR
#undef ACC_BOTH_AT
#undef ACC_BOTH_PTR
#undef STEP_16_SINGLE_I8
#undef STEP_16_SINGLE
#undef STORE_SWIGLU
