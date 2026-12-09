// Inkling 2, a few rows: the down projection of the picks grouped by expert (group.metal), a tile of up to BM (4 or 8) picks reading
// the expert's rows once.
// SWAP_GRID == 0: grid (32 * MAX_TILES, D / 4, 1), threadgroup (32, SGS, 1)
// SWAP_GRID == 1: grid (32 * (D / (4 * SGS)), SGS * MAX_TILES, 1), threadgroup (32, SGS, 1)
// Each half of a SIMD group (16 lanes) owns 2 output rows.
const uint lane = thread_index_in_simdgroup;
const uint sub = lane & 15u;
const uint half_sg = lane >> 4;
const uint tile = SWAP_GRID ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint row_pair = SWAP_GRID ? (threadgroup_position_in_grid.x * uint(SGS) + thread_position_in_threadgroup.y) : thread_position_in_grid.y;
const uint row0 = (row_pair * 2u + half_sg) * 2u;
const uint exp_id = TEXP[tile];
if (exp_id == 0xFFFFFFFFu) return;
const uint cnt = TCNT[tile];
const uint tbase = tile * uint(BM);
const uint p0 = TPICK[tbase + 0u];
const uint p1 = (cnt > 1u) ? TPICK[tbase + 1u] : p0;
const uint p2 = (cnt > 2u) ? TPICK[tbase + 2u] : p0;
const uint p3 = (cnt > 3u) ? TPICK[tbase + 3u] : p0;
uint p4 = p0, p5 = p0, p6 = p0, p7 = p0;
if constexpr (BM > 4) {
    p4 = (cnt > 4u) ? TPICK[tbase + 4u] : p0;
    p5 = (cnt > 5u) ? TPICK[tbase + 5u] : p0;
    p6 = (cnt > 6u) ? TPICK[tbase + 6u] : p0;
    p7 = (cnt > 7u) ? TPICK[tbase + 7u] : p0;
}

constexpr uint WPR = FMT == 2 ? I / 4 : I / 8;
constexpr uint WBR = I * BITS / 8;
constexpr uint SPR = I / GS;
const size_t base = size_t(exp_id) * D + row0;
const device uint* wrow0 = (const device uint*)WQ + base * WPR;
const device uint* wrow1 = wrow0 + WPR;
const device uchar* srow0 = (const device uchar*)WS + base * SPR;
const device uchar* srow1 = srow0 + SPR;
const device uchar* arow0 = (const device uchar*)WQ + base * WBR;
const device uchar* arow1 = arow0 + WBR;
const device S* sa0 = (const device S*)WS + base * SPR;
const device S* sa1 = sa0 + SPR;
const device S* ba0 = (const device S*)WB + base * SPR;
const device S* ba1 = ba0 + SPR;
const device int8_t* i8r0 = (const device int8_t*)WQ + base * I;
const device int8_t* i8r1 = i8r0 + I;
const float s0_row = (FMT == 4) ? ((const device float*)WS)[base] : 1.0f;
const float s1_row = (FMT == 4) ? ((const device float*)WS)[base + 1u] : 1.0f;

#define SUM16(v) do { \
    v += simd_shuffle_xor(v, 8); \
    v += simd_shuffle_xor(v, 4); \
    v += simd_shuffle_xor(v, 2); \
    v += simd_shuffle_xor(v, 1); \
} while (0)

if constexpr (FP4_FAST == 2 && FMT == 0 && (I % 32 == 0)) {
    if (cnt == 1u) {
        float a0 = 0.0f, a1 = 0.0f;
        const device T* act0 = ACT + size_t(p0) * I;
        uint k_base = 0u;
        for (; k_base + 512u <= I; k_base += 512u) {
            const uint k = k_base + sub * 32u;
            const uint c2 = k >> 5;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])), x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            const half4 x4 = half4(float4(xp[4])), x5 = half4(float4(xp[5])), x6 = half4(float4(xp[6])), x7 = half4(float4(xp[7]));
            const uint4 q0 = ((const device uint4*)wrow0)[c2];
            const uint4 q1 = ((const device uint4*)wrow1)[c2];
            const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
            const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.x, q0.y), s0_2 & 0xFFu, w0, w1, w2, w3, s_v);
                a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.z, q0.w), s0_2 >> 8, w0, w1, w2, w3, s_v);
                a0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.x, q1.y), s1_2 & 0xFFu, w0, w1, w2, w3, s_v);
                a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.z, q1.w), s1_2 >> 8, w0, w1, w2, w3, s_v);
                a1 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
        }
        for (; k_base + 256u <= I; k_base += 256u) {
            const uint k = k_base + sub * 16u;
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w0, w1, w2, w3, s_v);
            a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w0, w1, w2, w3, s_v);
            a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        const uint rem = I - k_base;
        if (rem > 0u && rem <= 128u) {
            const uint n_chunks = rem >> 4;
            if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
                const bool is_r1 = (sub >= 8u);
                const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
                const uint k = k_base + chunk_sub * 16u;
                const uint c = k >> 4;
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
                const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
                const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
                half4 wr0, wr1, wr2, wr3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)(is_r1 ? wrow1 : wrow0))[c], (is_r1 ? srow1 : srow0)[c], wr0, wr1, wr2, wr3, s_v);
                const float dv = float(dot(x0, wr0) + dot(x1, wr1) + dot(x2, wr2) + dot(x3, wr3)) * s_v;
                if (is_r1) a1 += dv; else a0 += dv;
            }
        } else if (rem > 128u && sub * 16u < rem) {
            const uint k = k_base + sub * 16u;
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w0, w1, w2, w3, s_v);
            a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w0, w1, w2, w3, s_v);
            a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        SUM16(a0); SUM16(a1);
        if (sub == 0u) {
            DN[size_t(p0) * D + row0] = T(a0);
            DN[size_t(p0) * D + row0 + 1u] = T(a1);
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    #define ACC_DN_H4_16(P_IDX, K_OFF, ACC, SC_V) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (ACC) += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * (SC_V); \
    } while (0)

    #define ACC_DN_H4_ALL(K_OFF, SC_V, F0, F1, F2, F3, F4, F5, F6, F7) do { \
        ACC_DN_H4_16(p0, K_OFF, F0, SC_V); \
        if (cnt > 1u) ACC_DN_H4_16(p1, K_OFF, F1, SC_V); \
        if (cnt > 2u) ACC_DN_H4_16(p2, K_OFF, F2, SC_V); \
        if (cnt > 3u) ACC_DN_H4_16(p3, K_OFF, F3, SC_V); \
        if constexpr (BM > 4) { \
            if (cnt > 4u) ACC_DN_H4_16(p4, K_OFF, F4, SC_V); \
            if (cnt > 5u) ACC_DN_H4_16(p5, K_OFF, F5, SC_V); \
            if (cnt > 6u) ACC_DN_H4_16(p6, K_OFF, F6, SC_V); \
            if (cnt > 7u) ACC_DN_H4_16(p7, K_OFF, F7, SC_V); \
        } \
    } while (0)

    uint k_base = 0u;
    for (; k_base + 512u <= I; k_base += 512u) {
        const uint k = k_base + sub * 32u;
        const uint c2 = k >> 5;
        const uint4 q0 = ((const device uint4*)wrow0)[c2];
        const uint4 q1 = ((const device uint4*)wrow1)[c2];
        const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
        const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
        half4 w0, w1, w2, w3;
        float s_v;
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.x, q0.y), s0_2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_DN_H4_ALL(k, s_v, a00, a01, a02, a03, a04, a05, a06, a07);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.z, q0.w), s0_2 >> 8, w0, w1, w2, w3, s_v);
        ACC_DN_H4_ALL(k + 16u, s_v, a00, a01, a02, a03, a04, a05, a06, a07);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.x, q1.y), s1_2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_DN_H4_ALL(k, s_v, a10, a11, a12, a13, a14, a15, a16, a17);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.z, q1.w), s1_2 >> 8, w0, w1, w2, w3, s_v);
        ACC_DN_H4_ALL(k + 16u, s_v, a10, a11, a12, a13, a14, a15, a16, a17);
    }

    #define ACC_DN_TAIL_AT(P_IDX, K_OFF, A0, A1) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (A0) += float(dot(x0, w00) + dot(x1, w01) + dot(x2, w02) + dot(x3, w03)) * s0_t; \
        (A1) += float(dot(x0, w10) + dot(x1, w11) + dot(x2, w12) + dot(x3, w13)) * s1_t; \
    } while (0)

    #define ACC_DN_TAIL_ALL(K_OFF) do { \
        ACC_DN_TAIL_AT(p0, K_OFF, a00, a10); \
        if (cnt > 1u) ACC_DN_TAIL_AT(p1, K_OFF, a01, a11); \
        if (cnt > 2u) ACC_DN_TAIL_AT(p2, K_OFF, a02, a12); \
        if (cnt > 3u) ACC_DN_TAIL_AT(p3, K_OFF, a03, a13); \
        if constexpr (BM > 4) { \
            if (cnt > 4u) ACC_DN_TAIL_AT(p4, K_OFF, a04, a14); \
            if (cnt > 5u) ACC_DN_TAIL_AT(p5, K_OFF, a05, a15); \
            if (cnt > 6u) ACC_DN_TAIL_AT(p6, K_OFF, a06, a16); \
            if (cnt > 7u) ACC_DN_TAIL_AT(p7, K_OFF, a07, a17); \
        } \
    } while (0)

    for (; k_base + 256u <= I; k_base += 256u) {
        const uint k = k_base + sub * 16u;
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        float s0_t, s1_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w00, w01, w02, w03, s0_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w10, w11, w12, w13, s1_t);
        ACC_DN_TAIL_ALL(k);
    }

    const uint rem = I - k_base;
    if (rem > 0u && rem <= 128u) {
        const uint n_chunks = rem >> 4;
        if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
            const bool is_r1 = (sub >= 8u);
            const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
            const uint k = k_base + chunk_sub * 16u;
            const uint c = k >> 4;
            half4 wr0, wr1, wr2, wr3; float sr_t;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)(is_r1 ? wrow1 : wrow0))[c], (is_r1 ? srow1 : srow0)[c], wr0, wr1, wr2, wr3, sr_t);
            #define ACC_DN_S_AT(P_IDX, K_OFF, A0, A1) do { \
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_OFF)); \
                const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
                const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
                const float contrib = float(dot(x0, wr0) + dot(x1, wr1) + dot(x2, wr2) + dot(x3, wr3)) * sr_t; \
                if (is_r1) { (A1) += contrib; } else { (A0) += contrib; } \
            } while (0)
            ACC_DN_S_AT(p0, k, a00, a10);
            if (cnt > 1u) ACC_DN_S_AT(p1, k, a01, a11);
            if (cnt > 2u) ACC_DN_S_AT(p2, k, a02, a12);
            if (cnt > 3u) ACC_DN_S_AT(p3, k, a03, a13);
            if constexpr (BM > 4) {
                if (cnt > 4u) ACC_DN_S_AT(p4, k, a04, a14);
                if (cnt > 5u) ACC_DN_S_AT(p5, k, a05, a15);
                if (cnt > 6u) ACC_DN_S_AT(p6, k, a06, a16);
                if (cnt > 7u) ACC_DN_S_AT(p7, k, a07, a17);
            }
            #undef ACC_DN_S_AT
        }
    } else if (rem > 128u && sub * 16u < rem) {
        const uint k = k_base + sub * 16u;
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        float s0_t, s1_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w00, w01, w02, w03, s0_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w10, w11, w12, w13, s1_t);
        ACC_DN_TAIL_ALL(k);
    }

    #undef ACC_DN_TAIL_ALL
    #undef ACC_DN_TAIL_AT
    #undef ACC_DN_H4_ALL
    #undef ACC_DN_H4_16

    SUM16(a00); SUM16(a10);
    if (cnt > 1u) { SUM16(a01); SUM16(a11); }
    if (cnt > 2u) { SUM16(a02); SUM16(a12); }
    if (cnt > 3u) { SUM16(a03); SUM16(a13); }
    if constexpr (BM > 4) {
        if (cnt > 4u) { SUM16(a04); SUM16(a14); }
        if (cnt > 5u) { SUM16(a05); SUM16(a15); }
        if (cnt > 6u) { SUM16(a06); SUM16(a16); }
        if (cnt > 7u) { SUM16(a07); SUM16(a17); }
    }

    if (sub < cnt) {
        float r0v, r1v;
        uint pk;
        if constexpr (BM > 4) {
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
        } else {
            r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
            r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
            pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        }
        DN[size_t(pk) * D + row0] = T(r0v);
        DN[size_t(pk) * D + row0 + 1u] = T(r1v);
    }
    return;
}

if constexpr (FP4_FAST == 1 && FMT == 0 && (I % 32 == 0)) {
    threadgroup half tg_x[BM][512] __attribute__((aligned(16)));
    const uint tid = thread_position_in_threadgroup.y * 32u + lane;
    constexpr uint NTHR = uint(SGS) * 32u;

    #define LOAD_ACT_ROW(M_IDX, P_IDX, K_BASE) do { \
        const device vec<T, 4>* xr_p = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_BASE)); \
        threadgroup half4* dst_p = (threadgroup half4*)(tg_x[(M_IDX)]); \
        for (uint v = tid; v < 128u; v += NTHR) dst_p[v] = half4(float4(xr_p[v])); \
    } while (0)

    if (cnt == 1u) {
        float a0 = 0.0f, a1 = 0.0f;
        uint k_base = 0u;
        for (; k_base + 512u <= I; k_base += 512u) {
            LOAD_ACT_ROW(0, p0, k_base);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup half4* tx0 = (const threadgroup half4*)(tg_x[0] + sub * 32u);
            const half4 x0 = tx0[0], x1 = tx0[1], x2 = tx0[2], x3 = tx0[3];
            const half4 x4 = tx0[4], x5 = tx0[5], x6 = tx0[6], x7 = tx0[7];
            const uint c2 = (k_base >> 5) + sub;
            const uint4 q0 = ((const device uint4*)wrow0)[c2];
            const uint4 q1 = ((const device uint4*)wrow1)[c2];
            const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
            const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.x, q0.y), s0_2 & 0xFFu, w0, w1, w2, w3, s_v);
                a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.z, q0.w), s0_2 >> 8, w0, w1, w2, w3, s_v);
                a0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.x, q1.y), s1_2 & 0xFFu, w0, w1, w2, w3, s_v);
                a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.z, q1.w), s1_2 >> 8, w0, w1, w2, w3, s_v);
                a1 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const device T* act0 = ACT + size_t(p0) * I;
        for (; k_base + 256u <= I; k_base += 256u) {
            const uint k = k_base + sub * 16u;
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w0, w1, w2, w3, s_v);
            a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w0, w1, w2, w3, s_v);
            a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        const uint rem = I - k_base;
        if (rem > 0u && rem <= 128u) {
            const uint n_chunks = rem >> 4;
            if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
                const bool is_r1 = (sub >= 8u);
                const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
                const uint k = k_base + chunk_sub * 16u;
                const uint c = k >> 4;
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
                const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
                const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
                half4 wr0, wr1, wr2, wr3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)(is_r1 ? wrow1 : wrow0))[c], (is_r1 ? srow1 : srow0)[c], wr0, wr1, wr2, wr3, s_v);
                const float dv = float(dot(x0, wr0) + dot(x1, wr1) + dot(x2, wr2) + dot(x3, wr3)) * s_v;
                if (is_r1) a1 += dv; else a0 += dv;
            }
        } else if (rem > 128u && sub * 16u < rem) {
            const uint k = k_base + sub * 16u;
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w0, w1, w2, w3, s_v);
            a0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w0, w1, w2, w3, s_v);
            a1 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        SUM16(a0); SUM16(a1);
        if (sub == 0u) {
            DN[size_t(p0) * D + row0] = T(a0);
            DN[size_t(p0) * D + row0 + 1u] = T(a1);
        }
        return;
    }

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

    #define ACC_TGX16(M_IDX, SLICE_OFF, ACC, SC_V) do { \
        const threadgroup half4* tx = (const threadgroup half4*)(tg_x[(M_IDX)] + sub * 32u + (SLICE_OFF)); \
        const half dt = dot(tx[0], w0) + dot(tx[1], w1) + dot(tx[2], w2) + dot(tx[3], w3); \
        (ACC) += float(dt) * (SC_V); \
    } while (0)

    #define ACC_TGX_ALL(SLICE_OFF, SC_V, F0, F1, F2, F3, F4, F5, F6, F7) do { \
        ACC_TGX16(0, SLICE_OFF, F0, SC_V); \
        if (cnt > 1u) ACC_TGX16(1, SLICE_OFF, F1, SC_V); \
        if (cnt > 2u) ACC_TGX16(2, SLICE_OFF, F2, SC_V); \
        if (cnt > 3u) ACC_TGX16(3, SLICE_OFF, F3, SC_V); \
        if constexpr (BM > 4) { \
            if (cnt > 4u) ACC_TGX16(4, SLICE_OFF, F4, SC_V); \
            if (cnt > 5u) ACC_TGX16(5, SLICE_OFF, F5, SC_V); \
            if (cnt > 6u) ACC_TGX16(6, SLICE_OFF, F6, SC_V); \
            if (cnt > 7u) ACC_TGX16(7, SLICE_OFF, F7, SC_V); \
        } \
    } while (0)

    uint k_base = 0u;
    for (; k_base + 512u <= I; k_base += 512u) {
        LOAD_ACT_ROW(0, p0, k_base);
        if (cnt > 1u) LOAD_ACT_ROW(1, p1, k_base);
        if (cnt > 2u) LOAD_ACT_ROW(2, p2, k_base);
        if (cnt > 3u) LOAD_ACT_ROW(3, p3, k_base);
        if constexpr (BM > 4) {
            if (cnt > 4u) LOAD_ACT_ROW(4, p4, k_base);
            if (cnt > 5u) LOAD_ACT_ROW(5, p5, k_base);
            if (cnt > 6u) LOAD_ACT_ROW(6, p6, k_base);
            if (cnt > 7u) LOAD_ACT_ROW(7, p7, k_base);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c2 = (k_base >> 5) + sub;
        const uint4 q0 = ((const device uint4*)wrow0)[c2];
        const uint4 q1 = ((const device uint4*)wrow1)[c2];
        const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
        const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
        half4 w0, w1, w2, w3;
        float s_v;
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.x, q0.y), s0_2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(0u, s_v, a00, a01, a02, a03, a04, a05, a06, a07);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q0.z, q0.w), s0_2 >> 8, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(16u, s_v, a00, a01, a02, a03, a04, a05, a06, a07);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.x, q1.y), s1_2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(0u, s_v, a10, a11, a12, a13, a14, a15, a16, a17);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(q1.z, q1.w), s1_2 >> 8, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(16u, s_v, a10, a11, a12, a13, a14, a15, a16, a17);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define ACC_DN_TAIL_AT(P_IDX, K_OFF, A0, A1) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (A0) += float(dot(x0, w00) + dot(x1, w01) + dot(x2, w02) + dot(x3, w03)) * s0_t; \
        (A1) += float(dot(x0, w10) + dot(x1, w11) + dot(x2, w12) + dot(x3, w13)) * s1_t; \
    } while (0)

    #define ACC_DN_TAIL_ALL(K_OFF) do { \
        ACC_DN_TAIL_AT(p0, K_OFF, a00, a10); \
        if (cnt > 1u) ACC_DN_TAIL_AT(p1, K_OFF, a01, a11); \
        if (cnt > 2u) ACC_DN_TAIL_AT(p2, K_OFF, a02, a12); \
        if (cnt > 3u) ACC_DN_TAIL_AT(p3, K_OFF, a03, a13); \
        if constexpr (BM > 4) { \
            if (cnt > 4u) ACC_DN_TAIL_AT(p4, K_OFF, a04, a14); \
            if (cnt > 5u) ACC_DN_TAIL_AT(p5, K_OFF, a05, a15); \
            if (cnt > 6u) ACC_DN_TAIL_AT(p6, K_OFF, a06, a16); \
            if (cnt > 7u) ACC_DN_TAIL_AT(p7, K_OFF, a07, a17); \
        } \
    } while (0)

    for (; k_base + 256u <= I; k_base += 256u) {
        const uint k = k_base + sub * 16u;
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        float s0_t, s1_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w00, w01, w02, w03, s0_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w10, w11, w12, w13, s1_t);
        ACC_DN_TAIL_ALL(k);
    }

    const uint rem = I - k_base;
    if (rem > 0u && rem <= 128u) {
        const uint n_chunks = rem >> 4;
        if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
            const bool is_r1 = (sub >= 8u);
            const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
            const uint k = k_base + chunk_sub * 16u;
            const uint c = k >> 4;
            half4 wr0, wr1, wr2, wr3; float sr_t;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)(is_r1 ? wrow1 : wrow0))[c], (is_r1 ? srow1 : srow0)[c], wr0, wr1, wr2, wr3, sr_t);
            #define ACC_DN_S_AT(P_IDX, K_OFF, A0, A1) do { \
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(P_IDX) * I + (K_OFF)); \
                const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
                const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
                const float contrib = float(dot(x0, wr0) + dot(x1, wr1) + dot(x2, wr2) + dot(x3, wr3)) * sr_t; \
                if (is_r1) { (A1) += contrib; } else { (A0) += contrib; } \
            } while (0)
            ACC_DN_S_AT(p0, k, a00, a10);
            if (cnt > 1u) ACC_DN_S_AT(p1, k, a01, a11);
            if (cnt > 2u) ACC_DN_S_AT(p2, k, a02, a12);
            if (cnt > 3u) ACC_DN_S_AT(p3, k, a03, a13);
            if constexpr (BM > 4) {
                if (cnt > 4u) ACC_DN_S_AT(p4, k, a04, a14);
                if (cnt > 5u) ACC_DN_S_AT(p5, k, a05, a15);
                if (cnt > 6u) ACC_DN_S_AT(p6, k, a06, a16);
                if (cnt > 7u) ACC_DN_S_AT(p7, k, a07, a17);
            }
            #undef ACC_DN_S_AT
        }
    } else if (rem > 128u && sub * 16u < rem) {
        const uint k = k_base + sub * 16u;
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        float s0_t, s1_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow0)[c], srow0[c], w00, w01, w02, w03, s0_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow1)[c], srow1[c], w10, w11, w12, w13, s1_t);
        ACC_DN_TAIL_ALL(k);
    }

    #undef ACC_DN_TAIL_ALL
    #undef ACC_DN_TAIL_AT
    #undef ACC_TGX_ALL
    #undef ACC_TGX16
    #undef LOAD_ACT_ROW

    SUM16(a00); SUM16(a10);
    if (cnt > 1u) { SUM16(a01); SUM16(a11); }
    if (cnt > 2u) { SUM16(a02); SUM16(a12); }
    if (cnt > 3u) { SUM16(a03); SUM16(a13); }
    if constexpr (BM > 4) {
        if (cnt > 4u) { SUM16(a04); SUM16(a14); }
        if (cnt > 5u) { SUM16(a05); SUM16(a15); }
        if (cnt > 6u) { SUM16(a06); SUM16(a16); }
        if (cnt > 7u) { SUM16(a07); SUM16(a17); }
    }

    if (sub < cnt) {
        float r0v, r1v;
        uint pk;
        if constexpr (BM > 4) {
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
        } else {
            r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
            r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
            pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        }
        DN[size_t(pk) * D + row0] = T(r0v);
        DN[size_t(pk) * D + row0 + 1u] = T(r1v);
    }
    return;
}

if (cnt == 1u) {
    float a0 = 0.0f, a1 = 0.0f;
    const device T* act0 = ACT + size_t(p0) * I;
    uint k_base = 0u;
    if constexpr ((FMT == 0 || FMT == 1) && (I % 32 == 0)) {
        for (; k_base + 512u <= I; k_base += 512u) {
            const uint k = k_base + sub * 32u;
            const uint c2 = k >> 5;
            const uint4 q0 = ((const device uint4*)wrow0)[c2];
            const uint4 q1 = ((const device uint4*)wrow1)[c2];
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            const float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
            const float4 v4 = float4(xp[4]), v5 = float4(xp[5]), v6 = float4(xp[6]), v7 = float4(xp[7]);
            float xr0[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            };
            float xr1[16] = {
                v4.x, v4.y, v4.z, v4.w, v5.x, v5.y, v5.z, v5.w,
                v6.x, v6.y, v6.z, v6.w, v7.x, v7.y, v7.z, v7.w,
            };
            if constexpr (FMT == 0) {
                const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
                const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
                a0 += mlxserve_fp4_dot16(uint2(q0.x, q0.y), xr0) * (mlxserve_fp4_e4m3_x2m8(uint(s0_2 & 0xFFu)) * 4194304.0f)
                    + mlxserve_fp4_dot16(uint2(q0.z, q0.w), xr1) * (mlxserve_fp4_e4m3_x2m8(uint(s0_2 >> 8)) * 4194304.0f);
                a1 += mlxserve_fp4_dot16(uint2(q1.x, q1.y), xr0) * (mlxserve_fp4_e4m3_x2m8(uint(s1_2 & 0xFFu)) * 4194304.0f)
                    + mlxserve_fp4_dot16(uint2(q1.z, q1.w), xr1) * (mlxserve_fp4_e4m3_x2m8(uint(s1_2 >> 8)) * 4194304.0f);
            } else {
                const uint b0_u = uint(srow0[c2]);
                const uint b1_u = uint(srow1[c2]);
                const float s0_v = as_type<float>(b0_u == 0u ? 0x400000u : (b0_u << 23)) * 0.00390625f * 4194304.0f;
                const float s1_v = as_type<float>(b1_u == 0u ? 0x400000u : (b1_u << 23)) * 0.00390625f * 4194304.0f;
                a0 += (mlxserve_fp4_dot16(uint2(q0.x, q0.y), xr0) + mlxserve_fp4_dot16(uint2(q0.z, q0.w), xr1)) * s0_v;
                a1 += (mlxserve_fp4_dot16(uint2(q1.x, q1.y), xr0) + mlxserve_fp4_dot16(uint2(q1.z, q1.w), xr1)) * s1_v;
            }
        }
    }
    for (; k_base + 256u <= I; k_base += 256u) {
        const uint k = k_base + sub * 16u;
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
        float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        if constexpr (FMT == 4) {
            constexpr int RH = (FMT == 4 && ROT_H > 0) ? ROT_H : 256;
            if constexpr (ROT_H > 0) msv_ink2_fwht16<RH>(v0, v1, v2, v3, k, sub);
            float4 f00, f01, f02, f03, f10, f11, f12, f13;
            msv_ink2_decode16_i8_f4(i8r0, k, f00, f01, f02, f03);
            msv_ink2_decode16_i8_f4(i8r1, k, f10, f11, f12, f13);
            a0 += dot(v0, f00) + dot(v1, f01) + dot(v2, f02) + dot(v3, f03);
            a1 += dot(v0, f10) + dot(v1, f11) + dot(v2, f12) + dot(v3, f13);
        } else {
            float xr[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            };
            const uint c = k >> 4;
            if constexpr (FMT == 3) {
                a0 += msv_ink2_affine_chunk<S, BITS, GS>(arow0, sa0, ba0, c, xr);
                a1 += msv_ink2_affine_chunk<S, BITS, GS>(arow1, sa1, ba1, c, xr);
            } else {
                a0 += msv_ink2_chunk(FMT, wrow0, srow0, c, xr);
                a1 += msv_ink2_chunk(FMT, wrow1, srow1, c, xr);
            }
        }
    }
    const uint rem = I - k_base;
    if (rem > 0u && rem <= 128u) {
        // Split the <= 128-element tail (e.g. I=1152's 5th sweep) across all 16 lanes: 0..7 -> row0, 8..15 -> row1.
        const uint n_chunks = rem >> 4;
        if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
            const bool is_r1 = (sub >= 8u);
            const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
            const uint k = k_base + chunk_sub * 16u;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
            float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
            float dv;
            if constexpr (FMT == 4) {
                constexpr int RH_TAIL = (FMT == 4 && ROT_H > 0 && ROT_H <= 128) ? ROT_H : 128;
                if constexpr (ROT_H > 0 && ROT_H <= 128) msv_ink2_fwht16<RH_TAIL>(v0, v1, v2, v3, k, chunk_sub);
                float4 fr0, fr1, fr2, fr3;
                msv_ink2_decode16_i8_f4(is_r1 ? i8r1 : i8r0, k, fr0, fr1, fr2, fr3);
                dv = dot(v0, fr0) + dot(v1, fr1) + dot(v2, fr2) + dot(v3, fr3);
            } else {
                float xr[16] = {
                    v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                    v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
                };
                const uint c = k >> 4;
                if constexpr (FMT == 3) {
                    dv = msv_ink2_affine_chunk<S, BITS, GS>(is_r1 ? arow1 : arow0, is_r1 ? sa1 : sa0, is_r1 ? ba1 : ba0, c, xr);
                } else {
                    dv = msv_ink2_chunk(FMT, is_r1 ? wrow1 : wrow0, is_r1 ? srow1 : srow0, c, xr);
                }
            }
            if (is_r1) a1 += dv; else a0 += dv;
        }
    } else if (rem > 128u && sub * 16u < rem) {
        const uint k = k_base + sub * 16u;
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(act0 + k);
        float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        if constexpr (FMT == 4) {
            constexpr int RH = (FMT == 4 && ROT_H > 0) ? ROT_H : 256;
            if constexpr (ROT_H > 0) msv_ink2_fwht16<RH>(v0, v1, v2, v3, k, sub);
            float4 f00, f01, f02, f03, f10, f11, f12, f13;
            msv_ink2_decode16_i8_f4(i8r0, k, f00, f01, f02, f03);
            msv_ink2_decode16_i8_f4(i8r1, k, f10, f11, f12, f13);
            a0 += dot(v0, f00) + dot(v1, f01) + dot(v2, f02) + dot(v3, f03);
            a1 += dot(v0, f10) + dot(v1, f11) + dot(v2, f12) + dot(v3, f13);
        } else {
            float xr[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            };
            const uint c = k >> 4;
            if constexpr (FMT == 3) {
                a0 += msv_ink2_affine_chunk<S, BITS, GS>(arow0, sa0, ba0, c, xr);
                a1 += msv_ink2_affine_chunk<S, BITS, GS>(arow1, sa1, ba1, c, xr);
            } else {
                a0 += msv_ink2_chunk(FMT, wrow0, srow0, c, xr);
                a1 += msv_ink2_chunk(FMT, wrow1, srow1, c, xr);
            }
        }
    }
    SUM16(a0); SUM16(a1);
    if (sub == 0u) {
        if constexpr (FMT == 4) {
            a0 *= s0_row;
            a1 *= s1_row;
        }
        DN[size_t(p0) * D + row0] = T(a0);
        DN[size_t(p0) * D + row0 + 1u] = T(a1);
    }
    return;
}

float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f, a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;

constexpr int RH_DN = (FMT == 4 && ROT_H > 0) ? ROT_H : 256;
constexpr int RH_DN_TAIL = (FMT == 4 && ROT_H > 0 && ROT_H <= 128) ? ROT_H : 128;

#define ACC_DN_AT(PICK_IDX, K_OFF, A0, A1) do { \
    const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(PICK_IDX) * I + (K_OFF)); \
    float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
    if constexpr (FMT == 4 && ROT_H > 0) msv_ink2_fwht16<RH_DN>(x0, x1, x2, x3, (K_OFF), sub); \
    const float d0 = dot(x0, f00) + dot(x1, f01) + dot(x2, f02) + dot(x3, f03); \
    const float d1 = dot(x0, f10) + dot(x1, f11) + dot(x2, f12) + dot(x3, f13); \
    if constexpr (FMT == 4) { \
        (A0) += d0; \
        (A1) += d1; \
    } else if constexpr (FMT == 3) { \
        const float sx = dot(x0 + x1 + x2 + x3, float4(1.0f)); \
        (A0) += d0 * s0 + b0 * sx; \
        (A1) += d1 * s1 + b1 * sx; \
    } else { \
        (A0) += d0 * s0; \
        (A1) += d1 * s1; \
    } \
} while (0)

#define ACC_DN_ALL(K_OFF) do { \
    ACC_DN_AT(p0, K_OFF, a00, a10); \
    if (cnt > 1u) ACC_DN_AT(p1, K_OFF, a01, a11); \
    if (cnt > 2u) ACC_DN_AT(p2, K_OFF, a02, a12); \
    if (cnt > 3u) ACC_DN_AT(p3, K_OFF, a03, a13); \
    if constexpr (BM > 4) { \
        if (cnt > 4u) ACC_DN_AT(p4, K_OFF, a04, a14); \
        if (cnt > 5u) ACC_DN_AT(p5, K_OFF, a05, a15); \
        if (cnt > 6u) ACC_DN_AT(p6, K_OFF, a06, a16); \
        if (cnt > 7u) ACC_DN_AT(p7, K_OFF, a07, a17); \
    } \
} while (0)

#define ACC_DN_SINGLE_AT(PICK_IDX, K_OFF, A0, A1) do { \
    const device vec<T, 4>* xp = (const device vec<T, 4>*)(ACT + size_t(PICK_IDX) * I + (K_OFF)); \
    float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
    if constexpr (FMT == 4 && ROT_H > 0 && ROT_H <= 128) msv_ink2_fwht16<RH_DN_TAIL>(x0, x1, x2, x3, (K_OFF), chunk_sub); \
    const float dr = dot(x0, fr0) + dot(x1, fr1) + dot(x2, fr2) + dot(x3, fr3); \
    float contrib; \
    if constexpr (FMT == 4) { \
        contrib = dr; \
    } else if constexpr (FMT == 3) { \
        const float sx = dot(x0 + x1 + x2 + x3, float4(1.0f)); \
        contrib = dr * sr + br * sx; \
    } else { \
        contrib = dr * sr; \
    } \
    if (is_r1) { (A1) += contrib; } else { (A0) += contrib; } \
} while (0)

#define ACC_DN_SINGLE_ALL(K_OFF) do { \
    ACC_DN_SINGLE_AT(p0, K_OFF, a00, a10); \
    if (cnt > 1u) ACC_DN_SINGLE_AT(p1, K_OFF, a01, a11); \
    if (cnt > 2u) ACC_DN_SINGLE_AT(p2, K_OFF, a02, a12); \
    if (cnt > 3u) ACC_DN_SINGLE_AT(p3, K_OFF, a03, a13); \
    if constexpr (BM > 4) { \
        if (cnt > 4u) ACC_DN_SINGLE_AT(p4, K_OFF, a04, a14); \
        if (cnt > 5u) ACC_DN_SINGLE_AT(p5, K_OFF, a05, a15); \
        if (cnt > 6u) ACC_DN_SINGLE_AT(p6, K_OFF, a06, a16); \
        if (cnt > 7u) ACC_DN_SINGLE_AT(p7, K_OFF, a07, a17); \
    } \
} while (0)

uint k_base = 0u;
if constexpr ((FMT == 0 || FMT == 1) && (I % 32 == 0)) {
    for (; k_base + 512u <= I; k_base += 512u) {
        const uint k = k_base + sub * 32u;
        const uint c2 = k >> 5;
        const uint4 q0 = ((const device uint4*)wrow0)[c2];
        const uint4 q1 = ((const device uint4*)wrow1)[c2];
        uint s0_lo, s0_hi, s1_lo, s1_hi;
        if constexpr (FMT == 0) {
            const ushort s0_2 = *((const device ushort*)(srow0 + c2 * 2u));
            const ushort s1_2 = *((const device ushort*)(srow1 + c2 * 2u));
            s0_lo = uint(s0_2 & 0xFFu); s0_hi = uint(s0_2 >> 8);
            s1_lo = uint(s1_2 & 0xFFu); s1_hi = uint(s1_2 >> 8);
        } else {
            s0_lo = uint(srow0[c2]); s0_hi = s0_lo;
            s1_lo = uint(srow1[c2]); s1_hi = s1_lo;
        }
        {
            half4 w00, w01, w02, w03, w10, w11, w12, w13;
            float s0 = 0.0f, s1 = 0.0f;
            const float b0 = 0.0f, b1 = 0.0f;
            MSV_INK2_DECODE16_FP4_U2(uint2(q0.x, q0.y), s0_lo, FMT, w00, w01, w02, w03, s0);
            MSV_INK2_DECODE16_FP4_U2(uint2(q1.x, q1.y), s1_lo, FMT, w10, w11, w12, w13, s1);
            const float4 f00 = float4(w00), f01 = float4(w01), f02 = float4(w02), f03 = float4(w03);
            const float4 f10 = float4(w10), f11 = float4(w11), f12 = float4(w12), f13 = float4(w13);
            (void)b0; (void)b1;
            ACC_DN_ALL(k);
        }
        {
            half4 w00, w01, w02, w03, w10, w11, w12, w13;
            float s0 = 0.0f, s1 = 0.0f;
            const float b0 = 0.0f, b1 = 0.0f;
            MSV_INK2_DECODE16_FP4_U2(uint2(q0.z, q0.w), s0_hi, FMT, w00, w01, w02, w03, s0);
            MSV_INK2_DECODE16_FP4_U2(uint2(q1.z, q1.w), s1_hi, FMT, w10, w11, w12, w13, s1);
            const float4 f00 = float4(w00), f01 = float4(w01), f02 = float4(w02), f03 = float4(w03);
            const float4 f10 = float4(w10), f11 = float4(w11), f12 = float4(w12), f13 = float4(w13);
            (void)b0; (void)b1;
            ACC_DN_ALL(k + 16u);
        }
    }
}

for (; k_base + 256u <= I; k_base += 256u) {
    const uint k = k_base + sub * 16u;
    float4 f00, f01, f02, f03, f10, f11, f12, f13;
    float s0 = 0.0f, s1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    if constexpr (FMT == 4) {
        msv_ink2_decode16_i8_f4(i8r0, k, f00, f01, f02, f03);
        msv_ink2_decode16_i8_f4(i8r1, k, f10, f11, f12, f13);
    } else {
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        if constexpr (FMT == 3) {
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow0, sa0, ba0, c, w00, w01, w02, w03, s0, b0);
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow1, sa1, ba1, c, w10, w11, w12, w13, s1, b1);
        } else {
            msv_ink2_decode16_v4(FMT, wrow0, srow0, c, w00, w01, w02, w03, s0);
            msv_ink2_decode16_v4(FMT, wrow1, srow1, c, w10, w11, w12, w13, s1);
        }
        f00 = float4(w00); f01 = float4(w01); f02 = float4(w02); f03 = float4(w03);
        f10 = float4(w10); f11 = float4(w11); f12 = float4(w12); f13 = float4(w13);
    }
    ACC_DN_ALL(k);
}

const uint rem = I - k_base;
if (rem > 0u && rem <= 128u) {
    // Split the <= 128-element tail (e.g. I=1152's final sweep) across all 16 lanes: 0..7 -> row0, 8..15 -> row1.
    const uint n_chunks = rem >> 4;
    if (sub < n_chunks || (sub >= 8u && sub < 8u + n_chunks)) {
        const bool is_r1 = (sub >= 8u);
        const uint chunk_sub = is_r1 ? (sub - 8u) : sub;
        const uint k = k_base + chunk_sub * 16u;
        float4 fr0, fr1, fr2, fr3;
        float sr = 0.0f, br = 0.0f;
        if constexpr (FMT == 4) {
            msv_ink2_decode16_i8_f4(is_r1 ? i8r1 : i8r0, k, fr0, fr1, fr2, fr3);
        } else {
            const uint c = k >> 4;
            half4 wr0, wr1, wr2, wr3;
            if constexpr (FMT == 3) {
                msv_ink2_decode16_affine_v4<S, BITS, GS>(is_r1 ? arow1 : arow0, is_r1 ? sa1 : sa0, is_r1 ? ba1 : ba0, c, wr0, wr1, wr2, wr3, sr, br);
            } else {
                msv_ink2_decode16_v4(FMT, is_r1 ? wrow1 : wrow0, is_r1 ? srow1 : srow0, c, wr0, wr1, wr2, wr3, sr);
            }
            fr0 = float4(wr0); fr1 = float4(wr1); fr2 = float4(wr2); fr3 = float4(wr3);
        }
        ACC_DN_SINGLE_ALL(k);
    }
} else if (rem > 128u && sub * 16u < rem) {
    const uint k = k_base + sub * 16u;
    float4 f00, f01, f02, f03, f10, f11, f12, f13;
    float s0 = 0.0f, s1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    if constexpr (FMT == 4) {
        msv_ink2_decode16_i8_f4(i8r0, k, f00, f01, f02, f03);
        msv_ink2_decode16_i8_f4(i8r1, k, f10, f11, f12, f13);
    } else {
        const uint c = k >> 4;
        half4 w00, w01, w02, w03, w10, w11, w12, w13;
        if constexpr (FMT == 3) {
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow0, sa0, ba0, c, w00, w01, w02, w03, s0, b0);
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow1, sa1, ba1, c, w10, w11, w12, w13, s1, b1);
        } else {
            msv_ink2_decode16_v4(FMT, wrow0, srow0, c, w00, w01, w02, w03, s0);
            msv_ink2_decode16_v4(FMT, wrow1, srow1, c, w10, w11, w12, w13, s1);
        }
        f00 = float4(w00); f01 = float4(w01); f02 = float4(w02); f03 = float4(w03);
        f10 = float4(w10); f11 = float4(w11); f12 = float4(w12); f13 = float4(w13);
    }
    ACC_DN_ALL(k);
}

#undef ACC_DN_SINGLE_ALL
#undef ACC_DN_SINGLE_AT
#undef ACC_DN_ALL
#undef ACC_DN_AT

SUM16(a00); SUM16(a10);
if (cnt > 1u) { SUM16(a01); SUM16(a11); }
if (cnt > 2u) { SUM16(a02); SUM16(a12); }
if (cnt > 3u) { SUM16(a03); SUM16(a13); }
if constexpr (BM > 4) {
    if (cnt > 4u) { SUM16(a04); SUM16(a14); }
    if (cnt > 5u) { SUM16(a05); SUM16(a15); }
    if (cnt > 6u) { SUM16(a06); SUM16(a16); }
    if (cnt > 7u) { SUM16(a07); SUM16(a17); }
}
#undef SUM16

if (sub < cnt) {
    float r0v, r1v;
    uint pk;
    if constexpr (BM > 4) {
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
    } else {
        r0v = (sub == 0u) ? a00 : ((sub == 1u) ? a01 : ((sub == 2u) ? a02 : a03));
        r1v = (sub == 0u) ? a10 : ((sub == 1u) ? a11 : ((sub == 2u) ? a12 : a13));
        pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
    }
    if constexpr (FMT == 4) {
        r0v *= s0_row;
        r1v *= s1_row;
    }
    DN[size_t(pk) * D + row0] = T(r0v);
    DN[size_t(pk) * D + row0 + 1u] = T(r1v);
}
