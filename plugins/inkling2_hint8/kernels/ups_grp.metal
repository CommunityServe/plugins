// Inkling 2, a few rows: the gate_up projection and soft-capped SwiGLU of the picks grouped by expert (group.metal): a tile of
// up to BM (4 or 8) picks of one expert reads that expert's rows once.
// SWAP_GRID == 0: grid (32 * MAX_TILES, I / 2, 1), threadgroup (32, SGS, 1)
// SWAP_GRID == 1: grid (32 * (I / (2 * SGS)), SGS * MAX_TILES, 1), threadgroup (32, SGS, 1)
// Each half of a SIMD group (16 lanes, 16 values of x a sweep) owns one intermediate row.
const uint lane = thread_index_in_simdgroup;
const uint sub = lane & 15u;
const uint half_sg = lane >> 4;
const uint tile = SWAP_GRID ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.x;
const uint row_pair = SWAP_GRID ? (threadgroup_position_in_grid.x * uint(SGS) + thread_position_in_threadgroup.y) : thread_position_in_grid.y;
const uint row0 = row_pair * 2u + half_sg;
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
const uint r0 = p0 / KSEL;
const uint r1 = p1 / KSEL;
const uint r2 = p2 / KSEL;
const uint r3 = p3 / KSEL;
uint r4 = r0, r5 = r0, r6 = r0, r7 = r0;
if constexpr (BM > 4) {
    r4 = p4 / KSEL;
    r5 = p5 / KSEL;
    r6 = p6 / KSEL;
    r7 = p7 / KSEL;
}

constexpr uint WPR = FMT == 2 ? K / 4 : K / 8;
constexpr uint WBR = K * BITS / 8;
constexpr uint SPR = K / GS;
const size_t base = size_t(exp_id) * (2 * I) + 2 * row0;
const device uint* wrow_g = (const device uint*)WQ + base * WPR;
const device uint* wrow_u = wrow_g + WPR;
const device uchar* srow_g = (const device uchar*)WS + base * SPR;
const device uchar* srow_u = srow_g + SPR;
const device uchar* arow_g = (const device uchar*)WQ + base * WBR;
const device uchar* arow_u = arow_g + WBR;
const device S* sa_g = (const device S*)WS + base * SPR;
const device S* sa_u = sa_g + SPR;
const device S* ba_g = (const device S*)WB + base * SPR;
const device S* ba_u = ba_g + SPR;
const device int8_t* i8g = (const device int8_t*)WQ + base * K;
const device int8_t* i8u = i8g + K;
const float sg_row = (FMT == 4) ? ((const device float*)WS)[base] : 1.0f;
const float su_row = (FMT == 4) ? ((const device float*)WS)[base + 1u] : 1.0f;

#define SUM16(v) do { \
    v += simd_shuffle_xor(v, 8); \
    v += simd_shuffle_xor(v, 4); \
    v += simd_shuffle_xor(v, 2); \
    v += simd_shuffle_xor(v, 1); \
} while (0)

if constexpr (FP4_FAST == 2 && FMT == 0 && (K % 32 == 0)) {
    if (cnt == 1u) {
        float ag0 = 0.0f, au0 = 0.0f;
        const device T* x0p = X + size_t(r0) * K;
        uint k_base = 0u;
        for (; k_base + 512u <= K; k_base += 512u) {
            const uint k = k_base + sub * 32u;
            const uint c2 = k >> 5;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])), x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            const half4 x4 = half4(float4(xp[4])), x5 = half4(float4(xp[5])), x6 = half4(float4(xp[6])), x7 = half4(float4(xp[7]));
            const uint4 qg = ((const device uint4*)wrow_g)[c2];
            const uint4 qu = ((const device uint4*)wrow_u)[c2];
            const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
            const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.x, qg.y), sg2 & 0xFFu, w0, w1, w2, w3, s_v);
                ag0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.z, qg.w), sg2 >> 8, w0, w1, w2, w3, s_v);
                ag0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.x, qu.y), su2 & 0xFFu, w0, w1, w2, w3, s_v);
                au0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.z, qu.w), su2 >> 8, w0, w1, w2, w3, s_v);
                au0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
        }
        for (uint k = k_base + sub * 16u; k < K; k += 256u) {
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_g)[c], srow_g[c], w0, w1, w2, w3, s_v);
            ag0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_u)[c], srow_u[c], w0, w1, w2, w3, s_v);
            au0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        SUM16(ag0); SUM16(au0);
        if (sub == 0u) {
            const float sc = SCALED ? SC[exp_id] : 1.0f;
            const float g = float(T(ag0)) * sc;
            const float u = float(T(au0)) * sc;
            const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
            ACT[size_t(p0) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
        }
        return;
    }

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

    #define ACC_H4_16(R_IDX, K_OFF, ACC, SC_V) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(X + size_t(R_IDX) * K + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (ACC) += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * (SC_V); \
    } while (0)

    #define ACC_H4_ALL(K_OFF, SC_V, F0, F1, F2, F3, F4, F5, F6, F7) do { \
        ACC_H4_16(r0, K_OFF, F0, SC_V); \
        if (cnt > 1u) ACC_H4_16(r1, K_OFF, F1, SC_V); \
        if (cnt > 2u) ACC_H4_16(r2, K_OFF, F2, SC_V); \
        if (cnt > 3u) ACC_H4_16(r3, K_OFF, F3, SC_V); \
        if constexpr (BM > 4) { \
            if (cnt > 4u) ACC_H4_16(r4, K_OFF, F4, SC_V); \
            if (cnt > 5u) ACC_H4_16(r5, K_OFF, F5, SC_V); \
            if (cnt > 6u) ACC_H4_16(r6, K_OFF, F6, SC_V); \
            if (cnt > 7u) ACC_H4_16(r7, K_OFF, F7, SC_V); \
        } \
    } while (0)

    uint k_base = 0u;
    for (; k_base + 512u <= K; k_base += 512u) {
        const uint k = k_base + sub * 32u;
        const uint c2 = k >> 5;
        const uint4 qg = ((const device uint4*)wrow_g)[c2];
        const uint4 qu = ((const device uint4*)wrow_u)[c2];
        const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
        const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
        half4 w0, w1, w2, w3;
        float s_v;
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.x, qg.y), sg2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_H4_ALL(k, s_v, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.z, qg.w), sg2 >> 8, w0, w1, w2, w3, s_v);
        ACC_H4_ALL(k + 16u, s_v, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.x, qu.y), su2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_H4_ALL(k, s_v, au0, au1, au2, au3, au4, au5, au6, au7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.z, qu.w), su2 >> 8, w0, w1, w2, w3, s_v);
        ACC_H4_ALL(k + 16u, s_v, au0, au1, au2, au3, au4, au5, au6, au7);
    }

    #define ACC_TAIL_AT(R_IDX, K_OFF, AG, AU) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(X + size_t(R_IDX) * K + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (AG) += float(dot(x0, wg0) + dot(x1, wg1) + dot(x2, wg2) + dot(x3, wg3)) * sg_t; \
        (AU) += float(dot(x0, wu0) + dot(x1, wu1) + dot(x2, wu2) + dot(x3, wu3)) * su_t; \
    } while (0)

    for (uint k = k_base + sub * 16u; k < K; k += 256u) {
        const uint c = k >> 4;
        half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        float sg_t, su_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_g)[c], srow_g[c], wg0, wg1, wg2, wg3, sg_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_u)[c], srow_u[c], wu0, wu1, wu2, wu3, su_t);
        ACC_TAIL_AT(r0, k, ag0, au0);
        if (cnt > 1u) ACC_TAIL_AT(r1, k, ag1, au1);
        if (cnt > 2u) ACC_TAIL_AT(r2, k, ag2, au2);
        if (cnt > 3u) ACC_TAIL_AT(r3, k, ag3, au3);
        if constexpr (BM > 4) {
            if (cnt > 4u) ACC_TAIL_AT(r4, k, ag4, au4);
            if (cnt > 5u) ACC_TAIL_AT(r5, k, ag5, au5);
            if (cnt > 6u) ACC_TAIL_AT(r6, k, ag6, au6);
            if (cnt > 7u) ACC_TAIL_AT(r7, k, ag7, au7);
        }
    }

    #undef ACC_TAIL_AT
    #undef ACC_H4_ALL
    #undef ACC_H4_16

    SUM16(ag0); SUM16(au0);
    if (cnt > 1u) { SUM16(ag1); SUM16(au1); }
    if (cnt > 2u) { SUM16(ag2); SUM16(au2); }
    if (cnt > 3u) { SUM16(ag3); SUM16(au3); }
    if constexpr (BM > 4) {
        if (cnt > 4u) { SUM16(ag4); SUM16(au4); }
        if (cnt > 5u) { SUM16(ag5); SUM16(au5); }
        if (cnt > 6u) { SUM16(ag6); SUM16(au6); }
        if (cnt > 7u) { SUM16(ag7); SUM16(au7); }
    }

    const float sc = SCALED ? SC[exp_id] : 1.0f;
    if (sub < cnt) {
        float raw_g, raw_u;
        uint pk;
        if constexpr (BM > 4) {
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
        } else {
            raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
            raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
            pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        }
        const float g = float(T(raw_g)) * sc;
        const float u = float(T(raw_u)) * sc;
        const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
        ACT[size_t(pk) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
    }
    return;
}

if constexpr (FP4_FAST == 1 && FMT == 0 && (K % 32 == 0)) {
    threadgroup half tg_x[BM][512] __attribute__((aligned(16)));
    const uint tid = thread_position_in_threadgroup.y * 32u + lane;
    constexpr uint NTHR = uint(SGS) * 32u;

    #define LOAD_TGX_ROW(M_IDX, R_IDX, K_BASE) do { \
        const device vec<T, 4>* xr_p = (const device vec<T, 4>*)(X + size_t(R_IDX) * K + (K_BASE)); \
        threadgroup half4* dst_p = (threadgroup half4*)(tg_x[(M_IDX)]); \
        for (uint v = tid; v < 128u; v += NTHR) dst_p[v] = half4(float4(xr_p[v])); \
    } while (0)

    if (cnt == 1u) {
        float ag0 = 0.0f, au0 = 0.0f;
        uint k_base = 0u;
        for (; k_base + 512u <= K; k_base += 512u) {
            LOAD_TGX_ROW(0, r0, k_base);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup half4* tx0 = (const threadgroup half4*)(tg_x[0] + sub * 32u);
            const half4 x0 = tx0[0], x1 = tx0[1], x2 = tx0[2], x3 = tx0[3];
            const half4 x4 = tx0[4], x5 = tx0[5], x6 = tx0[6], x7 = tx0[7];
            const uint c2 = (k_base >> 5) + sub;
            const uint4 qg = ((const device uint4*)wrow_g)[c2];
            const uint4 qu = ((const device uint4*)wrow_u)[c2];
            const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
            const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.x, qg.y), sg2 & 0xFFu, w0, w1, w2, w3, s_v);
                ag0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.z, qg.w), sg2 >> 8, w0, w1, w2, w3, s_v);
                ag0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            {
                half4 w0, w1, w2, w3; float s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.x, qu.y), su2 & 0xFFu, w0, w1, w2, w3, s_v);
                au0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
                MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.z, qu.w), su2 >> 8, w0, w1, w2, w3, s_v);
                au0 += float(dot(x4, w0) + dot(x5, w1) + dot(x6, w2) + dot(x7, w3)) * s_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const device T* x0p = X + size_t(r0) * K;
        for (uint k = k_base + sub * 16u; k < K; k += 256u) {
            const uint c = k >> 4;
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
            const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1]));
            const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3]));
            half4 w0, w1, w2, w3; float s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_g)[c], srow_g[c], w0, w1, w2, w3, s_v);
            ag0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
            MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_u)[c], srow_u[c], w0, w1, w2, w3, s_v);
            au0 += float(dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)) * s_v;
        }
        SUM16(ag0); SUM16(au0);
        if (sub == 0u) {
            const float sc = SCALED ? SC[exp_id] : 1.0f;
            const float g = float(T(ag0)) * sc;
            const float u = float(T(au0)) * sc;
            const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
            ACT[size_t(p0) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
        }
        return;
    }

    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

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
    for (; k_base + 512u <= K; k_base += 512u) {
        LOAD_TGX_ROW(0, r0, k_base);
        if (cnt > 1u) LOAD_TGX_ROW(1, r1, k_base);
        if (cnt > 2u) LOAD_TGX_ROW(2, r2, k_base);
        if (cnt > 3u) LOAD_TGX_ROW(3, r3, k_base);
        if constexpr (BM > 4) {
            if (cnt > 4u) LOAD_TGX_ROW(4, r4, k_base);
            if (cnt > 5u) LOAD_TGX_ROW(5, r5, k_base);
            if (cnt > 6u) LOAD_TGX_ROW(6, r6, k_base);
            if (cnt > 7u) LOAD_TGX_ROW(7, r7, k_base);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c2 = (k_base >> 5) + sub;
        const uint4 qg = ((const device uint4*)wrow_g)[c2];
        const uint4 qu = ((const device uint4*)wrow_u)[c2];
        const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
        const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
        half4 w0, w1, w2, w3;
        float s_v;
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.x, qg.y), sg2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(0u, s_v, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qg.z, qg.w), sg2 >> 8, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(16u, s_v, ag0, ag1, ag2, ag3, ag4, ag5, ag6, ag7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.x, qu.y), su2 & 0xFFu, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(0u, s_v, au0, au1, au2, au3, au4, au5, au6, au7);
        MSV_INK2_DECODE16_FP4_U2_H4(uint2(qu.z, qu.w), su2 >> 8, w0, w1, w2, w3, s_v);
        ACC_TGX_ALL(16u, s_v, au0, au1, au2, au3, au4, au5, au6, au7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define ACC_TAIL_AT(R_IDX, K_OFF, AG, AU) do { \
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(X + size_t(R_IDX) * K + (K_OFF)); \
        const half4 x0 = half4(float4(xp[0])), x1 = half4(float4(xp[1])); \
        const half4 x2 = half4(float4(xp[2])), x3 = half4(float4(xp[3])); \
        (AG) += float(dot(x0, wg0) + dot(x1, wg1) + dot(x2, wg2) + dot(x3, wg3)) * sg_t; \
        (AU) += float(dot(x0, wu0) + dot(x1, wu1) + dot(x2, wu2) + dot(x3, wu3)) * su_t; \
    } while (0)

    for (uint k = k_base + sub * 16u; k < K; k += 256u) {
        const uint c = k >> 4;
        half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        float sg_t, su_t;
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_g)[c], srow_g[c], wg0, wg1, wg2, wg3, sg_t);
        MSV_INK2_DECODE16_FP4_U2_H4(((const device uint2*)wrow_u)[c], srow_u[c], wu0, wu1, wu2, wu3, su_t);
        ACC_TAIL_AT(r0, k, ag0, au0);
        if (cnt > 1u) ACC_TAIL_AT(r1, k, ag1, au1);
        if (cnt > 2u) ACC_TAIL_AT(r2, k, ag2, au2);
        if (cnt > 3u) ACC_TAIL_AT(r3, k, ag3, au3);
        if constexpr (BM > 4) {
            if (cnt > 4u) ACC_TAIL_AT(r4, k, ag4, au4);
            if (cnt > 5u) ACC_TAIL_AT(r5, k, ag5, au5);
            if (cnt > 6u) ACC_TAIL_AT(r6, k, ag6, au6);
            if (cnt > 7u) ACC_TAIL_AT(r7, k, ag7, au7);
        }
    }

    #undef ACC_TAIL_AT
    #undef ACC_TGX_ALL
    #undef ACC_TGX16
    #undef LOAD_TGX_ROW

    SUM16(ag0); SUM16(au0);
    if (cnt > 1u) { SUM16(ag1); SUM16(au1); }
    if (cnt > 2u) { SUM16(ag2); SUM16(au2); }
    if (cnt > 3u) { SUM16(ag3); SUM16(au3); }
    if constexpr (BM > 4) {
        if (cnt > 4u) { SUM16(ag4); SUM16(au4); }
        if (cnt > 5u) { SUM16(ag5); SUM16(au5); }
        if (cnt > 6u) { SUM16(ag6); SUM16(au6); }
        if (cnt > 7u) { SUM16(ag7); SUM16(au7); }
    }

    const float sc = SCALED ? SC[exp_id] : 1.0f;
    if (sub < cnt) {
        float raw_g, raw_u;
        uint pk;
        if constexpr (BM > 4) {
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
        } else {
            raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
            raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
            pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
        }
        const float g = float(T(raw_g)) * sc;
        const float u = float(T(raw_u)) * sc;
        const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
        ACT[size_t(pk) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
    }
    return;
}

if (cnt == 1u) {
    float ag0 = 0.0f, au0 = 0.0f;
    const device T* x0p = X + size_t(r0) * K;
    uint k_base = 0u;
    if constexpr ((FMT == 0 || FMT == 1) && (K % 32 == 0)) {
        for (; k_base + 512u <= K; k_base += 512u) {
            const uint k = k_base + sub * 32u;
            const uint c2 = k >> 5;
            const uint4 qg = ((const device uint4*)wrow_g)[c2];
            const uint4 qu = ((const device uint4*)wrow_u)[c2];
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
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
                const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
                const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
                ag0 += mlxserve_fp4_dot16(uint2(qg.x, qg.y), xr0) * (mlxserve_fp4_e4m3_x2m8(uint(sg2 & 0xFFu)) * 4194304.0f)
                     + mlxserve_fp4_dot16(uint2(qg.z, qg.w), xr1) * (mlxserve_fp4_e4m3_x2m8(uint(sg2 >> 8)) * 4194304.0f);
                au0 += mlxserve_fp4_dot16(uint2(qu.x, qu.y), xr0) * (mlxserve_fp4_e4m3_x2m8(uint(su2 & 0xFFu)) * 4194304.0f)
                     + mlxserve_fp4_dot16(uint2(qu.z, qu.w), xr1) * (mlxserve_fp4_e4m3_x2m8(uint(su2 >> 8)) * 4194304.0f);
            } else {
                const uint bg = uint(srow_g[c2]);
                const uint bu = uint(srow_u[c2]);
                const float sg = as_type<float>(bg == 0u ? 0x400000u : (bg << 23)) * 0.00390625f * 4194304.0f;
                const float su = as_type<float>(bu == 0u ? 0x400000u : (bu << 23)) * 0.00390625f * 4194304.0f;
                ag0 += (mlxserve_fp4_dot16(uint2(qg.x, qg.y), xr0) + mlxserve_fp4_dot16(uint2(qg.z, qg.w), xr1)) * sg;
                au0 += (mlxserve_fp4_dot16(uint2(qu.x, qu.y), xr0) + mlxserve_fp4_dot16(uint2(qu.z, qu.w), xr1)) * su;
            }
        }
    }
    for (uint k = k_base + sub * 16u; k < K; k += 256u) {
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x0p + k);
        float4 v0 = float4(xp[0]), v1 = float4(xp[1]), v2 = float4(xp[2]), v3 = float4(xp[3]);
        if constexpr (FMT == 4) {
            constexpr int RH = (FMT == 4 && ROT_H > 0) ? ROT_H : 256;
            if constexpr (ROT_H > 0) msv_ink2_fwht16<RH>(v0, v1, v2, v3, k, sub);
            float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
            msv_ink2_decode16_i8_f4(i8g, k, fg0, fg1, fg2, fg3);
            msv_ink2_decode16_i8_f4(i8u, k, fu0, fu1, fu2, fu3);
            ag0 += dot(v0, fg0) + dot(v1, fg1) + dot(v2, fg2) + dot(v3, fg3);
            au0 += dot(v0, fu0) + dot(v1, fu1) + dot(v2, fu2) + dot(v3, fu3);
        } else {
            float xr[16] = {
                v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w,
            };
            const uint c = k >> 4;
            if constexpr (FMT == 3) {
                ag0 += msv_ink2_affine_chunk<S, BITS, GS>(arow_g, sa_g, ba_g, c, xr);
                au0 += msv_ink2_affine_chunk<S, BITS, GS>(arow_u, sa_u, ba_u, c, xr);
            } else {
                ag0 += msv_ink2_chunk(FMT, wrow_g, srow_g, c, xr);
                au0 += msv_ink2_chunk(FMT, wrow_u, srow_u, c, xr);
            }
        }
    }
    SUM16(ag0); SUM16(au0);
    if (sub == 0u) {
        if constexpr (FMT == 4) {
            ag0 *= sg_row;
            au0 *= su_row;
        }
        const float sc = SCALED ? SC[exp_id] : 1.0f;
        const float g = float(T(ag0)) * sc;
        const float u = float(T(au0)) * sc;
        const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
        ACT[size_t(p0) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
    }
    return;
}

float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;

constexpr int RH_GRP = (FMT == 4 && ROT_H > 0) ? ROT_H : 256;

#define ACC_UP_AT(ROW_IDX, K_OFF, AG, AU) do { \
    const device vec<T, 4>* xp = (const device vec<T, 4>*)(X + size_t(ROW_IDX) * K + (K_OFF)); \
    float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]); \
    if constexpr (FMT == 4 && ROT_H > 0) msv_ink2_fwht16<RH_GRP>(x0, x1, x2, x3, (K_OFF), sub); \
    const float dg = dot(x0, fg0) + dot(x1, fg1) + dot(x2, fg2) + dot(x3, fg3); \
    const float du = dot(x0, fu0) + dot(x1, fu1) + dot(x2, fu2) + dot(x3, fu3); \
    if constexpr (FMT == 4) { \
        (AG) += dg; \
        (AU) += du; \
    } else if constexpr (FMT == 3) { \
        const float sx = dot(x0 + x1 + x2 + x3, float4(1.0f)); \
        (AG) += dg * sg + bg * sx; \
        (AU) += du * su + bu * sx; \
    } else { \
        (AG) += dg * sg; \
        (AU) += du * su; \
    } \
} while (0)

#define ACC_UP_ALL(K_OFF) do { \
    ACC_UP_AT(r0, K_OFF, ag0, au0); \
    if (cnt > 1u) ACC_UP_AT(r1, K_OFF, ag1, au1); \
    if (cnt > 2u) ACC_UP_AT(r2, K_OFF, ag2, au2); \
    if (cnt > 3u) ACC_UP_AT(r3, K_OFF, ag3, au3); \
    if constexpr (BM > 4) { \
        if (cnt > 4u) ACC_UP_AT(r4, K_OFF, ag4, au4); \
        if (cnt > 5u) ACC_UP_AT(r5, K_OFF, ag5, au5); \
        if (cnt > 6u) ACC_UP_AT(r6, K_OFF, ag6, au6); \
        if (cnt > 7u) ACC_UP_AT(r7, K_OFF, ag7, au7); \
    } \
} while (0)

uint k_base = 0u;
if constexpr ((FMT == 0 || FMT == 1) && (K % 32 == 0)) {
    for (; k_base + 512u <= K; k_base += 512u) {
        const uint k = k_base + sub * 32u;
        const uint c2 = k >> 5;
        const uint4 qg = ((const device uint4*)wrow_g)[c2];
        const uint4 qu = ((const device uint4*)wrow_u)[c2];
        uint sg_lo, sg_hi, su_lo, su_hi;
        if constexpr (FMT == 0) {
            const ushort sg2 = *((const device ushort*)(srow_g + c2 * 2u));
            const ushort su2 = *((const device ushort*)(srow_u + c2 * 2u));
            sg_lo = uint(sg2 & 0xFFu); sg_hi = uint(sg2 >> 8);
            su_lo = uint(su2 & 0xFFu); su_hi = uint(su2 >> 8);
        } else {
            sg_lo = uint(srow_g[c2]); sg_hi = sg_lo;
            su_lo = uint(srow_u[c2]); su_hi = su_lo;
        }
        {
            half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
            float sg = 0.0f, su = 0.0f;
            const float bg = 0.0f, bu = 0.0f;
            MSV_INK2_DECODE16_FP4_U2(uint2(qg.x, qg.y), sg_lo, FMT, wg0, wg1, wg2, wg3, sg);
            MSV_INK2_DECODE16_FP4_U2(uint2(qu.x, qu.y), su_lo, FMT, wu0, wu1, wu2, wu3, su);
            const float4 fg0 = float4(wg0), fg1 = float4(wg1), fg2 = float4(wg2), fg3 = float4(wg3);
            const float4 fu0 = float4(wu0), fu1 = float4(wu1), fu2 = float4(wu2), fu3 = float4(wu3);
            (void)bg; (void)bu;
            ACC_UP_ALL(k);
        }
        {
            half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
            float sg = 0.0f, su = 0.0f;
            const float bg = 0.0f, bu = 0.0f;
            MSV_INK2_DECODE16_FP4_U2(uint2(qg.z, qg.w), sg_hi, FMT, wg0, wg1, wg2, wg3, sg);
            MSV_INK2_DECODE16_FP4_U2(uint2(qu.z, qu.w), su_hi, FMT, wu0, wu1, wu2, wu3, su);
            const float4 fg0 = float4(wg0), fg1 = float4(wg1), fg2 = float4(wg2), fg3 = float4(wg3);
            const float4 fu0 = float4(wu0), fu1 = float4(wu1), fu2 = float4(wu2), fu3 = float4(wu3);
            (void)bg; (void)bu;
            ACC_UP_ALL(k + 16u);
        }
    }
}

for (uint k = k_base + sub * 16u; k < K; k += 256u) {
    float4 fg0, fg1, fg2, fg3, fu0, fu1, fu2, fu3;
    float sg = 0.0f, su = 0.0f, bg = 0.0f, bu = 0.0f;
    if constexpr (FMT == 4) {
        msv_ink2_decode16_i8_f4(i8g, k, fg0, fg1, fg2, fg3);
        msv_ink2_decode16_i8_f4(i8u, k, fu0, fu1, fu2, fu3);
    } else {
        const uint c = k >> 4;
        half4 wg0, wg1, wg2, wg3, wu0, wu1, wu2, wu3;
        if constexpr (FMT == 3) {
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow_g, sa_g, ba_g, c, wg0, wg1, wg2, wg3, sg, bg);
            msv_ink2_decode16_affine_v4<S, BITS, GS>(arow_u, sa_u, ba_u, c, wu0, wu1, wu2, wu3, su, bu);
        } else {
            msv_ink2_decode16_v4(FMT, wrow_g, srow_g, c, wg0, wg1, wg2, wg3, sg);
            msv_ink2_decode16_v4(FMT, wrow_u, srow_u, c, wu0, wu1, wu2, wu3, su);
        }
        fg0 = float4(wg0); fg1 = float4(wg1); fg2 = float4(wg2); fg3 = float4(wg3);
        fu0 = float4(wu0); fu1 = float4(wu1); fu2 = float4(wu2); fu3 = float4(wu3);
    }
    ACC_UP_ALL(k);
}
#undef ACC_UP_ALL
#undef ACC_UP_AT

SUM16(ag0); SUM16(au0);
if (cnt > 1u) { SUM16(ag1); SUM16(au1); }
if (cnt > 2u) { SUM16(ag2); SUM16(au2); }
if (cnt > 3u) { SUM16(ag3); SUM16(au3); }
if constexpr (BM > 4) {
    if (cnt > 4u) { SUM16(ag4); SUM16(au4); }
    if (cnt > 5u) { SUM16(ag5); SUM16(au5); }
    if (cnt > 6u) { SUM16(ag6); SUM16(au6); }
    if (cnt > 7u) { SUM16(ag7); SUM16(au7); }
}
#undef SUM16

const float sc = SCALED ? SC[exp_id] : 1.0f;
if (sub < cnt) {
    float raw_g, raw_u;
    uint pk;
    if constexpr (BM > 4) {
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
    } else {
        raw_g = (sub == 0u) ? ag0 : ((sub == 1u) ? ag1 : ((sub == 2u) ? ag2 : ag3));
        raw_u = (sub == 0u) ? au0 : ((sub == 1u) ? au1 : ((sub == 2u) ? au2 : au3));
        pk = (sub == 0u) ? p0 : ((sub == 1u) ? p1 : ((sub == 2u) ? p2 : p3));
    }
    if constexpr (FMT == 4) {
        raw_g *= sg_row;
        raw_u *= su_row;
    }
    const float g = float(T(raw_g)) * sc;
    const float u = float(T(raw_u)) * sc;
    const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
    ACT[size_t(pk) * I + row0] = T(capped / (1.0f + precise::exp(-g)));
}
