// Inkling 2, a few rows: the down projection of the picks grouped by expert (group.metal) on 8-lane quarter tiles
// (NVFP4 exact-F32 or INT8 RF banks). Each SIMD group quarter (8 lanes, 32 elements/lane/sweep = 256 elements/sweep)
// owns 2 output rows (8 rows per SG); a tile of up to BM (4 or 8) picks reads the expert's rows once.
// SWAP_GRID == 0: grid (32 * MAX_TILES, ceil(D / 8), 1), threadgroup (32, SGS, 1)
// SWAP_GRID == 1: grid (32 * ceil(D / (8 * SGS)), SGS * MAX_TILES, 1), threadgroup (32, SGS, 1)
// Inputs: ACT, WQ, WS, WB, TEXP, TCNT, TPICK
// Output: DN ([S * KSEL, 1, D] T, the layout of downs_grp.metal). Each pick's row is stored once, by the one lane that
// owns that pick and row pair, so the output does not depend on the GPU's scheduling. few_tail.metal (PRE_SUMMED 0)
// adds each token's KSEL rows in pick order k = 0..KSEL-1: the same sum, in the same order, as the downs_grp path.
// Template args: T, I, D, GS, FMT, BITS, S, BM, ROT_H, SWAP_GRID, SGS, SPLIT_W
#ifndef OPT_H4_LUT
#define OPT_H4_LUT 0
#endif
(void)WB; (void)ROT_H; (void)BITS; (void)FMT; (void)GS; (void)sizeof(S); (void)SGS;
if constexpr (!((FMT == 0 && GS == 16 && BITS == 4) || FMT == 4) || (I % 128 != 0) || (D % 8 != 0)) return;

const uint lane = thread_index_in_simdgroup;
const uint sub = lane & 7u;
const uint qtr = lane >> 3;
const uint tile = SWAP_GRID ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint row_oct = SWAP_GRID ? (threadgroup_position_in_grid.x * uint(SGS) + thread_position_in_threadgroup.y) : thread_position_in_grid.y;
const uint row0 = (row_oct * 4u + qtr) * 2u;
if (row0 >= uint(D)) return;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];
const uint tbase = tile * uint(BM);
const uint p0 = TPICK[tbase + 0u];
const uint p1 = (cnt > 1u) ? TPICK[tbase + 1u] : p0;
const uint p2 = (cnt > 2u) ? TPICK[tbase + 2u] : p0;
const uint p3 = (cnt > 3u) ? TPICK[tbase + 3u] : p0;

constexpr uint WPR = I / 8;
constexpr uint SPR = (GS > 0) ? (I / GS) : 1u;
const size_t base = size_t(exp_id) * D + row0;
const device uint* wrow0 = (const device uint*)WQ + base * WPR;
const device uint* wrow1 = wrow0 + WPR;
const device uchar* srow0 = (const device uchar*)WS + base * SPR;
const device uchar* srow1 = srow0 + SPR;
const device int8_t* i8r0 = (const device int8_t*)WQ + base * I;
const device int8_t* i8r1 = i8r0 + I;
const float s0_row = (FMT == 4) ? ((const device float*)WS)[base] : 1.0f;
const float s1_row = (FMT == 4) ? ((const device float*)WS)[base + 1u] : 1.0f;

#define LOAD_ACT16_PTR(XP, K_OFF, X0, X1, X2, X3) MSV_INK2_LOAD_VEC16((XP) + (K_OFF), X0, X1, X2, X3)
#define LOAD_ACT16(P_IDX, K_OFF, X0, X1, X2, X3) MSV_INK2_LOAD_VEC16(ACT + size_t(P_IDX) * I + (K_OFF), X0, X1, X2, X3)

#if OPT_H4_LUT != 0
#define STEP16_SINGLE(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16(p0, K_OFF, x0, x1, x2, x3); \
    half4 h0, h1, h2, h3; \
    float sc; \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q0_U2, SB0, h0, h1, h2, h3, sc); \
    a0 = fma(dot(x0, float4(h0)) + dot(x1, float4(h1)) + dot(x2, float4(h2)) + dot(x3, float4(h3)), sc, a0); \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q1_U2, SB1, h0, h1, h2, h3, sc); \
    a1 = fma(dot(x0, float4(h0)) + dot(x1, float4(h1)) + dot(x2, float4(h2)) + dot(x3, float4(h3)), sc, a1); \
} while (0)
#else
#define STEP16_SINGLE(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16(p0, K_OFF, x0, x1, x2, x3); \
    float4 f0, f1, f2, f3; \
    float sc; \
    MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f0, f1, f2, f3, sc); \
    a0 += (dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3)) * sc; \
    MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f0, f1, f2, f3, sc); \
    a1 += (dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3)) * sc; \
} while (0)
#endif

#define STEP16_SINGLE_I8(K_OFF) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16(p0, K_OFF, x0, x1, x2, x3); \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f0, f1, f2, f3); \
        a0 += dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f0, f1, f2, f3); \
        a1 += dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
    } else { \
        float4 f00, f01, f02, f03, f10, f11, f12, f13; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f00, f01, f02, f03); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f10, f11, f12, f13); \
        a0 += dot(x0, f00) + dot(x1, f01) + dot(x2, f02) + dot(x3, f03); \
        a1 += dot(x0, f10) + dot(x1, f11) + dot(x2, f12) + dot(x3, f13); \
    } \
} while (0)

#define STORE_DOWN(R0V, R1V, PK) do { \
    float _r0 = (R0V), _r1 = (R1V); \
    if constexpr (FMT == 4) { \
        _r0 *= s0_row; \
        _r1 *= s1_row; \
    } else { \
        _r0 *= 4194304.0f; \
        _r1 *= 4194304.0f; \
    } \
    DN[size_t(PK) * D + row0] = T(_r0); \
    DN[size_t(PK) * D + row0 + 1u] = T(_r1); \
} while (0)

#define ACC2_PTR(XP, K_OFF, A0, A1) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16_PTR(XP, K_OFF, x0, x1, x2, x3); \
    if constexpr (FMT == 4) { \
        (A0) += dot(x0, f00) + dot(x1, f01) + dot(x2, f02) + dot(x3, f03); \
        (A1) += dot(x0, f10) + dot(x1, f11) + dot(x2, f12) + dot(x3, f13); \
    } else { \
        (A0) += (dot(x0, f00) + dot(x1, f01) + dot(x2, f02) + dot(x3, f03)) * s0; \
        (A1) += (dot(x0, f10) + dot(x1, f11) + dot(x2, f12) + dot(x3, f13)) * s1; \
    } \
} while (0)

#define ACC2_AT(P_IDX, K_OFF, A0, A1) ACC2_PTR(ACT + size_t(P_IDX) * I, K_OFF, A0, A1)

#define ACC2_4_PTR(K_OFF) do { \
    ACC2_PTR(x0p, K_OFF, a00, a10); \
    if (cnt > 1u) ACC2_PTR(x1p, K_OFF, a01, a11); \
    if (cnt > 2u) ACC2_PTR(x2p, K_OFF, a02, a12); \
    if (cnt > 3u) ACC2_PTR(x3p, K_OFF, a03, a13); \
} while (0)

#define ACC2_4(K_OFF) do { \
    ACC2_AT(p0, K_OFF, a00, a10); \
    if (cnt > 1u) ACC2_AT(p1, K_OFF, a01, a11); \
    if (cnt > 2u) ACC2_AT(p2, K_OFF, a02, a12); \
    if (cnt > 3u) ACC2_AT(p3, K_OFF, a03, a13); \
} while (0)

#define ACC1_PTR(XP, K_OFF, A) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16_PTR(XP, K_OFF, x0, x1, x2, x3); \
    if constexpr (FMT == 4) { \
        (A) += dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3); \
    } else { \
        (A) += (dot(x0, f0) + dot(x1, f1) + dot(x2, f2) + dot(x3, f3)) * sc; \
    } \
} while (0)

#define ACC1_AT(P_IDX, K_OFF, A) ACC1_PTR(ACT + size_t(P_IDX) * I, K_OFF, A)

#define ACC1_4_PTR(K_OFF, A0, A1, A2, A3) do { \
    ACC1_PTR(x0p, K_OFF, A0); \
    if (cnt > 1u) ACC1_PTR(x1p, K_OFF, A1); \
    if (cnt > 2u) ACC1_PTR(x2p, K_OFF, A2); \
    if (cnt > 3u) ACC1_PTR(x3p, K_OFF, A3); \
} while (0)

#define ACC1_4(K_OFF, A0, A1, A2, A3) do { \
    ACC1_AT(p0, K_OFF, A0); \
    if (cnt > 1u) ACC1_AT(p1, K_OFF, A1); \
    if (cnt > 2u) ACC1_AT(p2, K_OFF, A2); \
    if (cnt > 3u) ACC1_AT(p3, K_OFF, A3); \
} while (0)

#define ACC1_8(K_OFF, A0, A1, A2, A3, A4, A5, A6, A7) do { \
    ACC1_AT(p0, K_OFF, A0); \
    ACC1_AT(p1, K_OFF, A1); \
    ACC1_AT(p2, K_OFF, A2); \
    ACC1_AT(p3, K_OFF, A3); \
    ACC1_AT(p4, K_OFF, A4); \
    if (cnt > 5u) ACC1_AT(p5, K_OFF, A5); \
    if (cnt > 6u) ACC1_AT(p6, K_OFF, A6); \
    if (cnt > 7u) ACC1_AT(p7, K_OFF, A7); \
} while (0)

#define STEP16_GRP_4_PTR(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        float sc; \
        MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f0, f1, f2, f3, sc); \
        ACC1_4_PTR(K_OFF, a00, a01, a02, a03); \
        MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f0, f1, f2, f3, sc); \
        ACC1_4_PTR(K_OFF, a10, a11, a12, a13); \
    } else { \
        float4 f00, f01, f02, f03, f10, f11, f12, f13; \
        float s0, s1; \
        MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f00, f01, f02, f03, s0); \
        MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f10, f11, f12, f13, s1); \
        ACC2_4_PTR(K_OFF); \
    } \
} while (0)

#define STEP16_GRP_I8_4_PTR(K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        const float sc = 1.0f; (void)sc; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f0, f1, f2, f3); \
        ACC1_4_PTR(K_OFF, a00, a01, a02, a03); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f0, f1, f2, f3); \
        ACC1_4_PTR(K_OFF, a10, a11, a12, a13); \
    } else { \
        float4 f00, f01, f02, f03, f10, f11, f12, f13; \
        const float s0 = 1.0f, s1 = 1.0f; (void)s0; (void)s1; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f00, f01, f02, f03); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f10, f11, f12, f13); \
        ACC2_4_PTR(K_OFF); \
    } \
} while (0)

#define STEP16_GRP_4(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        float sc; \
        MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f0, f1, f2, f3, sc); \
        ACC1_4(K_OFF, a00, a01, a02, a03); \
        MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f0, f1, f2, f3, sc); \
        ACC1_4(K_OFF, a10, a11, a12, a13); \
    } else { \
        float4 f00, f01, f02, f03, f10, f11, f12, f13; \
        float s0, s1; \
        MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f00, f01, f02, f03, s0); \
        MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f10, f11, f12, f13, s1); \
        ACC2_4(K_OFF); \
    } \
} while (0)

#define STEP16_GRP_I8_4(K_OFF) do { \
    if constexpr (SPLIT_W != 0) { \
        float4 f0, f1, f2, f3; \
        const float sc = 1.0f; (void)sc; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f0, f1, f2, f3); \
        ACC1_4(K_OFF, a00, a01, a02, a03); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f0, f1, f2, f3); \
        ACC1_4(K_OFF, a10, a11, a12, a13); \
    } else { \
        float4 f00, f01, f02, f03, f10, f11, f12, f13; \
        const float s0 = 1.0f, s1 = 1.0f; (void)s0; (void)s1; \
        msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f00, f01, f02, f03); \
        msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f10, f11, f12, f13); \
        ACC2_4(K_OFF); \
    } \
} while (0)

#define STEP16_GRP_SEQ8(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    float4 f0, f1, f2, f3; \
    float sc; \
    MSV_INK2_DECODE16_FP4_F32(Q0_U2, SB0, f0, f1, f2, f3, sc); \
    ACC1_8(K_OFF, a00, a01, a02, a03, a04, a05, a06, a07); \
    MSV_INK2_DECODE16_FP4_F32(Q1_U2, SB1, f0, f1, f2, f3, sc); \
    ACC1_8(K_OFF, a10, a11, a12, a13, a14, a15, a16, a17); \
} while (0)

#define STEP16_GRP_I8_SEQ8(K_OFF) do { \
    float4 f0, f1, f2, f3; \
    const float sc = 1.0f; (void)sc; \
    msv_ink2_decode16_i8_f4(i8r0, (K_OFF), f0, f1, f2, f3); \
    ACC1_8(K_OFF, a00, a01, a02, a03, a04, a05, a06, a07); \
    msv_ink2_decode16_i8_f4(i8r1, (K_OFF), f0, f1, f2, f3); \
    ACC1_8(K_OFF, a10, a11, a12, a13, a14, a15, a16, a17); \
} while (0)

#define RUN_K_LOOP(STEP_FP4, STEP_I8) do { \
    uint k_base = 0u; \
    for (; k_base + 256u <= uint(I); k_base += 256u) { \
        const uint k = k_base + sub * 32u; \
        if constexpr (FMT == 4) { \
            STEP_I8(k); \
            STEP_I8(k + 16u); \
        } else { \
            const uint c2 = k >> 5; \
            const uint4 q0 = ((const device uint4*)wrow0)[c2]; \
            const uint4 q1 = ((const device uint4*)wrow1)[c2]; \
            const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u)); \
            const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u)); \
            STEP_FP4(k, uint2(q0.x, q0.y), s0_2 & 0xFFu, uint2(q1.x, q1.y), s1_2 & 0xFFu); \
            STEP_FP4(k + 16u, uint2(q0.z, q0.w), s0_2 >> 8, uint2(q1.z, q1.w), s1_2 >> 8); \
        } \
    } \
    if constexpr ((I % 256u) != 0u) { \
        for (uint k = k_base + sub * 16u; k < uint(I); k += 128u) { \
            if constexpr (FMT == 4) { \
                STEP_I8(k); \
            } else { \
                const uint c = k >> 4; \
                const uint2 q0 = ((const device uint2*)wrow0)[c]; \
                const uint2 q1 = ((const device uint2*)wrow1)[c]; \
                STEP_FP4(k, q0, srow0[c], q1, srow1[c]); \
            } \
        } \
    } \
} while (0)

if (cnt == 1u) {
    float a0 = 0.0f, a1 = 0.0f;
    uint k_base = 0u;
    for (; k_base + 256u <= uint(I); k_base += 256u) {
        const uint k = k_base + sub * 32u;
        if constexpr (FMT == 4) {
            STEP16_SINGLE_I8(k);
            STEP16_SINGLE_I8(k + 16u);
        } else {
            const uint c2 = k >> 5;
            const uint4 q0 = ((const device uint4*)wrow0)[c2];
            const uint4 q1 = ((const device uint4*)wrow1)[c2];
            const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
            const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
            STEP16_SINGLE(k, uint2(q0.x, q0.y), s0_2 & 0xFFu, uint2(q1.x, q1.y), s1_2 & 0xFFu);
            STEP16_SINGLE(k + 16u, uint2(q0.z, q0.w), s0_2 >> 8, uint2(q1.z, q1.w), s1_2 >> 8);
        }
    }
    if constexpr ((I % 256u) != 0u) {
        for (uint k = k_base + sub * 16u; k < uint(I); k += 128u) {
            if constexpr (FMT == 4) {
                STEP16_SINGLE_I8(k);
            } else {
                const uint c = k >> 4;
                const uint2 q0 = ((const device uint2*)wrow0)[c];
                const uint2 q1 = ((const device uint2*)wrow1)[c];
                STEP16_SINGLE(k, q0, srow0[c], q1, srow1[c]);
            }
        }
    }
    MSV_INK2_SUM8(a0); MSV_INK2_SUM8(a1);
    if (sub == 0u) {
        STORE_DOWN(a0, a1, p0);
    }
    return;
}

#if OPT_H4_LUT != 0
#define STEP16_GRP_C2_H4(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    float4 x00, x01, x02, x03, x10, x11, x12, x13; \
    LOAD_ACT16_PTR(x0p, K_OFF, x00, x01, x02, x03); \
    LOAD_ACT16_PTR(x1p, K_OFF, x10, x11, x12, x13); \
    half4 h0, h1, h2, h3; \
    float sc; \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q0_U2, SB0, h0, h1, h2, h3, sc); \
    const float4 w00 = float4(h0), w01 = float4(h1), w02 = float4(h2), w03 = float4(h3); \
    a00 = fma(dot(x00, w00) + dot(x01, w01) + dot(x02, w02) + dot(x03, w03), sc, a00); \
    a01 = fma(dot(x10, w00) + dot(x11, w01) + dot(x12, w02) + dot(x13, w03), sc, a01); \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q1_U2, SB1, h0, h1, h2, h3, sc); \
    const float4 w10 = float4(h0), w11 = float4(h1), w12 = float4(h2), w13 = float4(h3); \
    a10 = fma(dot(x00, w10) + dot(x01, w11) + dot(x02, w12) + dot(x03, w13), sc, a10); \
    a11 = fma(dot(x10, w10) + dot(x11, w11) + dot(x12, w12) + dot(x13, w13), sc, a11); \
} while (0)

#define ACC2_H4_PTR(XP, K_OFF, A0, A1) do { \
    float4 x0, x1, x2, x3; \
    LOAD_ACT16_PTR(XP, K_OFF, x0, x1, x2, x3); \
    const float d0 = dot(x0, float4(h00)) + dot(x1, float4(h01)) + dot(x2, float4(h02)) + dot(x3, float4(h03)); \
    const float d1 = dot(x0, float4(h10)) + dot(x1, float4(h11)) + dot(x2, float4(h12)) + dot(x3, float4(h13)); \
    (A0) = fma(d0, s0, (A0)); \
    (A1) = fma(d1, s1, (A1)); \
} while (0)

#define STEP16_GRP_4_H4(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    half4 h00, h01, h02, h03, h10, h11, h12, h13; \
    float s0, s1; \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q0_U2, SB0, h00, h01, h02, h03, s0); \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q1_U2, SB1, h10, h11, h12, h13, s1); \
    ACC2_H4_PTR(x0p, K_OFF, a00, a10); \
    ACC2_H4_PTR(x1p, K_OFF, a01, a11); \
    if (cnt > 2u) ACC2_H4_PTR(x2p, K_OFF, a02, a12); \
    if (cnt > 3u) ACC2_H4_PTR(x3p, K_OFF, a03, a13); \
} while (0)

#define STEP16_GRP_8_H4(K_OFF, Q0_U2, SB0, Q1_U2, SB1) do { \
    half4 h00, h01, h02, h03, h10, h11, h12, h13; \
    float s0, s1; \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q0_U2, SB0, h00, h01, h02, h03, s0); \
    MSV_INK2_DECODE16_FP4_H4_LUT(Q1_U2, SB1, h10, h11, h12, h13, s1); \
    ACC2_H4_PTR(x0p, K_OFF, a00, a10); \
    ACC2_H4_PTR(x1p, K_OFF, a01, a11); \
    ACC2_H4_PTR(x2p, K_OFF, a02, a12); \
    ACC2_H4_PTR(x3p, K_OFF, a03, a13); \
    ACC2_H4_PTR(x4p, K_OFF, a04, a14); \
    if (cnt > 5u) ACC2_H4_PTR(x5p, K_OFF, a05, a15); \
    if (cnt > 6u) ACC2_H4_PTR(x6p, K_OFF, a06, a16); \
    if (cnt > 7u) ACC2_H4_PTR(x7p, K_OFF, a07, a17); \
} while (0)
#endif

if constexpr (BM > 4) {
#if OPT_H4_LUT != 0
    if (cnt == 2u && FMT == 0) {
        const device T* x0p = ACT + size_t(p0) * I;
        const device T* x1p = ACT + size_t(p1) * I;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        #define STEP16_GRP_BM8_C2_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
        RUN_K_LOOP(STEP16_GRP_C2_H4, STEP16_GRP_BM8_C2_I8_NOOP);
        #undef STEP16_GRP_BM8_C2_I8_NOOP
        MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
        MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11);
        if (sub < 2u) {
            const float r0v = (sub == 0u) ? a00 : a01;
            const float r1v = (sub == 0u) ? a10 : a11;
            const uint pk = (sub == 0u) ? p0 : p1;
            STORE_DOWN(r0v, r1v, pk);
        }
    } else
#endif
    if (cnt <= 4u) {
        const device T* x0p = ACT + size_t(p0) * I;
        const device T* x1p = ACT + size_t(p1) * I;
        const device T* x2p = ACT + size_t(p2) * I;
        const device T* x3p = ACT + size_t(p3) * I;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
#if OPT_H4_LUT != 0
        if constexpr (FMT == 0) {
            #define STEP16_GRP_BM8_4_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
            RUN_K_LOOP(STEP16_GRP_4_H4, STEP16_GRP_BM8_4_I8_NOOP);
            #undef STEP16_GRP_BM8_4_I8_NOOP
        } else {
            RUN_K_LOOP(STEP16_GRP_4_PTR, STEP16_GRP_I8_4_PTR);
        }
#else
        RUN_K_LOOP(STEP16_GRP_4_PTR, STEP16_GRP_I8_4_PTR);
#endif
        MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
        if (cnt > 1u) { MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11); }
        if (cnt > 2u) { MSV_INK2_SUM8(a02); MSV_INK2_SUM8(a12); }
        if (cnt > 3u) { MSV_INK2_SUM8(a03); MSV_INK2_SUM8(a13); }
        if (sub < cnt) {
            const float r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
            const float r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
            const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
            STORE_DOWN(r0v, r1v, pk);
        }
    } else {
        const uint p4 = TPICK[tbase + 4u];
        const uint p5 = (cnt > 5u) ? TPICK[tbase + 5u] : p0;
        const uint p6 = (cnt > 6u) ? TPICK[tbase + 6u] : p0;
        const uint p7 = (cnt > 7u) ? TPICK[tbase + 7u] : p0;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;
#if OPT_H4_LUT != 0
        if constexpr (FMT == 0) {
            const device T* x0p = ACT + size_t(p0) * I;
            const device T* x1p = ACT + size_t(p1) * I;
            const device T* x2p = ACT + size_t(p2) * I;
            const device T* x3p = ACT + size_t(p3) * I;
            const device T* x4p = ACT + size_t(p4) * I;
            const device T* x5p = ACT + size_t(p5) * I;
            const device T* x6p = ACT + size_t(p6) * I;
            const device T* x7p = ACT + size_t(p7) * I;
            #define STEP16_GRP_BM8_8_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
            RUN_K_LOOP(STEP16_GRP_8_H4, STEP16_GRP_BM8_8_I8_NOOP);
            #undef STEP16_GRP_BM8_8_I8_NOOP
        } else {
            RUN_K_LOOP(STEP16_GRP_SEQ8, STEP16_GRP_I8_SEQ8);
        }
#else
        RUN_K_LOOP(STEP16_GRP_SEQ8, STEP16_GRP_I8_SEQ8);
#endif
        MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
        MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11);
        MSV_INK2_SUM8(a02); MSV_INK2_SUM8(a12);
        MSV_INK2_SUM8(a03); MSV_INK2_SUM8(a13);
        MSV_INK2_SUM8(a04); MSV_INK2_SUM8(a14);
        if (cnt > 5u) { MSV_INK2_SUM8(a05); MSV_INK2_SUM8(a15); }
        if (cnt > 6u) { MSV_INK2_SUM8(a06); MSV_INK2_SUM8(a16); }
        if (cnt > 7u) { MSV_INK2_SUM8(a07); MSV_INK2_SUM8(a17); }
        if (sub < cnt) {
            float r0v, r1v;
            uint pk;
            switch (sub) {
                case 0u: r0v = a00; r1v = a10; pk = p0; break;
                case 1u: r0v = a01; r1v = a11; pk = p1; break;
                case 2u: r0v = a02; r1v = a12; pk = p2; break;
                case 3u: r0v = a03; r1v = a13; pk = p3; break;
                case 4u: r0v = a04; r1v = a14; pk = p4; break;
                case 5u: r0v = a05; r1v = a15; pk = p5; break;
                case 6u: r0v = a06; r1v = a16; pk = p6; break;
                default: r0v = a07; r1v = a17; pk = p7; break;
            }
            STORE_DOWN(r0v, r1v, pk);
        }
    }
} else {
#if OPT_H4_LUT != 0
    if (cnt == 2u && FMT == 0) {
        const device T* x0p = ACT + size_t(p0) * I;
        const device T* x1p = ACT + size_t(p1) * I;
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        #define STEP16_GRP_C2_I8_NOOP(K_OFF) do { (void)(K_OFF); } while (0)
        RUN_K_LOOP(STEP16_GRP_C2_H4, STEP16_GRP_C2_I8_NOOP);
        #undef STEP16_GRP_C2_I8_NOOP
        MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
        MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11);
        if (sub < 2u) {
            const float r0v = (sub == 0u) ? a00 : a01;
            const float r1v = (sub == 0u) ? a10 : a11;
            const uint pk = (sub == 0u) ? p0 : p1;
            STORE_DOWN(r0v, r1v, pk);
        }
    } else {
        const device T* x0p = ACT + size_t(p0) * I;
        const device T* x1p = ACT + size_t(p1) * I;
        const device T* x2p = ACT + size_t(p2) * I;
        const device T* x3p = ACT + size_t(p3) * I;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        RUN_K_LOOP(STEP16_GRP_4_H4, STEP16_GRP_I8_4);
        MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
        if (cnt > 1u) { MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11); }
        if (cnt > 2u) { MSV_INK2_SUM8(a02); MSV_INK2_SUM8(a12); }
        if (cnt > 3u) { MSV_INK2_SUM8(a03); MSV_INK2_SUM8(a13); }
        if (sub < cnt) {
            const float r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
            const float r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
            const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
            STORE_DOWN(r0v, r1v, pk);
        }
    }
#else
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    RUN_K_LOOP(STEP16_GRP_4, STEP16_GRP_I8_4);
    MSV_INK2_SUM8(a00); MSV_INK2_SUM8(a10);
    if (cnt > 1u) { MSV_INK2_SUM8(a01); MSV_INK2_SUM8(a11); }
    if (cnt > 2u) { MSV_INK2_SUM8(a02); MSV_INK2_SUM8(a12); }
    if (cnt > 3u) { MSV_INK2_SUM8(a03); MSV_INK2_SUM8(a13); }
    if (sub < cnt) {
        const float r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
        const float r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
        const uint pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        STORE_DOWN(r0v, r1v, pk);
    }
#endif
}

#if OPT_H4_LUT != 0
#undef STEP16_GRP_8_H4
#undef STEP16_GRP_4_H4
#undef ACC2_H4_PTR
#undef STEP16_GRP_C2_H4
#endif

#undef RUN_K_LOOP
#undef STEP16_GRP_I8_SEQ8
#undef STEP16_GRP_SEQ8
#undef STEP16_GRP_I8_4
#undef STEP16_GRP_4
#undef STEP16_GRP_I8_4_PTR
#undef STEP16_GRP_4_PTR
#undef ACC1_8
#undef ACC1_4
#undef ACC1_4_PTR
#undef ACC1_AT
#undef ACC1_PTR
#undef ACC2_4
#undef ACC2_4_PTR
#undef ACC2_AT
#undef ACC2_PTR
#undef STORE_DOWN
#undef STEP16_SINGLE_I8
#undef STEP16_SINGLE
#undef LOAD_ACT16
#undef LOAD_ACT16_PTR
