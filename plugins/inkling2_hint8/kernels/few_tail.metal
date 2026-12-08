// Inkling 2, a few rows: reduce grouped DN [S * KSEL, 1, D] (T) into XM [1, S, D], run the MLP short conv + residual
// RES into HOUT [1, S, D] (T), and either write verify conv windows WIN [NSLOT, KT - 1 + RPS, SW] f32 (OPEN) or
// write the updated conv state WIN [NSLOT, KT - 1, SW] f32 directly (STATE): the S rows are NSLOT slots of RPS rows,
// each behind its own window ST [NSLOT, KT - 1, SW].
// Threadgroups of 256 (8 simdgroups x 32 lanes): first ceil(D / 32) TGs own 32 coalesced columns each, parallelizing
// across S rows (8x8 pick reduction or direct PRE_SUMMED XM_ACC read, KT=4 depthwise conv via TG SRAM, STATE XM/ST tail); remaining TGs shift WIN.
#ifndef STRIDED_KVO
#define STRIDED_KVO 0
#endif
#ifndef SUM_STRIPES
#define SUM_STRIPES 1
#endif
// USE_INV 1: DN holds the pairs sorted by expert; pick (s, k) reads row INV[s * KSEL + k] (with IDX the sorted experts),
// and the picks still add in pick order. FEW_MAX_S: the most rows S (a concurrent step's descriptors set 128).
#ifndef USE_INV
#define USE_INV 0
#endif
#ifndef FEW_MAX_S
#define FEW_MAX_S 64
#endif
(void)sizeof(PRE_SUMMED); (void)KSEL; (void)SCALED; (void)IDX; (void)SC; (void)WTS; (void)XM;
#if USE_INV != 0
(void)INV;
#endif
const uint tg_id = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint S = RES_shape[1];
const uint NSLOT = ST_shape[0];
const uint RPS = S / NSLOT;
const uint D = RES_shape[2];
const uint SW = ST_shape[2];
const uint OFF = SW - D;
const uint n_col_tgs = (D + 31u) / 32u;

threadgroup float xm_tg[FEW_MAX_S * 32];
threadgroup float mw_tg[32 * KT];

if (tg_id < n_col_tgs) {
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint c_base = tg_id * 32u;
    const uint c = c_base + lane;
    const bool valid_c = (c < D);

    for (uint idx = tid; idx < 32u * KT; idx += 256u) {
        const uint col_off = idx / KT;
        mw_tg[idx] = (c_base + col_off < D) ? float(MW[(c_base + col_off) * KT + (idx % KT)]) : 0.0f;
    }

    if (valid_c) {
        // Pass 1: sum KSEL picks in parallel across simdgroups (sg = row s) and lanes (col c),
        // or read pre-summed DN [1, S, D] directly when PRE_SUMMED != 0.
        for (uint s = sg; s < S; s += 8u) {
            float x;
            if constexpr (PRE_SUMMED == 2) {
                x = float(DN[size_t(s) * D + c]) + float(WTS[size_t(s) * D + c]);
            } else if constexpr (PRE_SUMMED != 0) {
                x = float(DN[size_t(s) * D + c]);
                if constexpr (SUM_STRIPES > 1) {
                    _Pragma("clang loop unroll(full)")
                    for (uint st_i = 1u; st_i < uint(SUM_STRIPES); ++st_i) {
                        x += float(DN[(size_t(st_i) * S + size_t(s)) * D + c]);
                    }
                }
            } else {
                x = 0.0f;
                for (uint k = 0; k < KSEL; ++k) {
#if USE_INV != 0
                    const uint orig = s * KSEL + k;
                    const uint at = uint(INV[orig]);
                    x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[orig];
#else
                    const uint at = s * KSEL + k;
                    x += float(DN[size_t(at) * D + c]) * (SCALED ? SC[IDX[at]] : 1.0f) * WTS[at];
#endif
                }
            }
            const T xm = T(x);
            if constexpr (OPEN == 0) XM[s * D + c] = xm;
            xm_tg[s * 32u + lane] = float(xm);
            if constexpr (OPEN == 1) {
                WIN[((s / RPS) * (KT - 1 + RPS) + KT - 1 + s % RPS) * SW + OFF + c] = float(xm);
            } else if constexpr (OPEN == 2) {
                WIN[size_t(s) * SW + OFF + c] = float(xm);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_c) {
        // Pass 2: MLP short conv reading xm_tg from threadgroup SRAM + residual -> HOUT.
        float mw[KT];
        for (uint j = 0; j < KT; ++j) mw[j] = mw_tg[lane * KT + j];
        for (uint s = sg; s < S; s += 8u) {
            const uint slot = s / RPS;
            const uint pos = s % RPS;
            float y = 0.0f;
            float last_x = 0.0f;
            for (uint j = 0; j < KT; ++j) {
                int p;
                if constexpr (TREE) {
                    p = int(pos);
                    for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + uint(p)] : (p - 1);
                } else {
                    p = int(pos) + int(j) - int(KT - 1);
                }
                float wv;
                if (p < 0) {
#if STRIDED_KVO != 0
                    wv = ST[size_t(slot) * ST_strides[0] + size_t(int(KT - 1) + p) * ST_strides[1] + OFF + c];
#else
                    wv = ST[(slot * (KT - 1) + uint(int(KT - 1) + p)) * SW + OFF + c];
#endif
                } else {
                    wv = xm_tg[(slot * RPS + uint(p)) * 32u + lane];
                }
                y += wv * mw[j];
                if (j + 1 == KT) last_x = wv;
            }
            y = float(WT(y));
#if STRIDED_KVO != 0
            HOUT[s * D + c] = T(RES[size_t(s) * RES_strides[1] + c] + float(T((y + last_x) * PR[0])));
#else
            HOUT[s * D + c] = T(RES[s * D + c] + float(T((y + last_x) * PR[0])));
#endif
        }
        if constexpr (STATE) {
            const uint total_w = NSLOT * (KT - 1);
            for (uint widx = sg; widx < total_w; widx += 8u) {
                const uint slot = widx / (KT - 1);
                const uint j = widx % (KT - 1);
                const uint at = RPS + j;
                float val;
#if STRIDED_KVO != 0
                if (at < KT - 1) val = ST[size_t(slot) * ST_strides[0] + size_t(at) * ST_strides[1] + OFF + c];
#else
                if (at < KT - 1) val = ST[(slot * (KT - 1) + at) * SW + OFF + c];
#endif
                else val = xm_tg[(slot * RPS + at - (KT - 1)) * 32u + lane];
                WIN[(slot * (KT - 1) + j) * SW + OFF + c] = val;
            }
        }
    }
    return;
}

const uint we = (tg_id - n_col_tgs) * 256u + tid;
const uint C = KP_shape[2];
const bool vec4_ok = ((C & 3u) == 0u) && ((D & 3u) == 0u) &&
    ((size_t(WIN) & 15ul) == 0ul) && ((size_t(ST) & 15ul) == 0ul) &&
    ((size_t(KP) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) &&
    ((size_t(VP) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) &&
    ((size_t(OP) & (sizeof(vec<T, 4>) - 1ul)) == 0ul)
#if STRIDED_KVO != 0
    && ((ST_strides[0] & 3) == 0) && ((ST_strides[1] & 3) == 0) &&
    ((KP_strides[1] & 3) == 0) && ((VP_strides[1] & 3) == 0) && ((OP_strides[1] & 3) == 0)
#endif
;
if (vec4_ok && ((we & 3u) != 0u)) return;

#if STRIDED_KVO != 0
#define LOAD_ST_SCALAR(SLOT, ROW_IDX, COL) ST[size_t(SLOT) * ST_strides[0] + size_t(ROW_IDX) * ST_strides[1] + (COL)]
#define LOAD_ST_VEC4(SLOT, ROW_IDX, COL) (*(const device float4*)(ST + size_t(SLOT) * ST_strides[0] + size_t(ROW_IDX) * ST_strides[1] + (COL)))
#define LOAD_KVO_SCALAR(R, COL) ( \
    ((COL) < C) ? float(KP[size_t(R) * KP_strides[1] + (COL)]) : \
    (((COL) < 2u * C) ? float(VP[size_t(R) * VP_strides[1] + (COL) - C]) : \
                        float(OP[size_t(R) * OP_strides[1] + (COL) - 2u * C])))
#define LOAD_KVO_VEC4(R, COL) ( \
    ((COL) < C) ? float4(*(const device vec<T, 4>*)(KP + size_t(R) * KP_strides[1] + (COL))) : \
    (((COL) < 2u * C) ? float4(*(const device vec<T, 4>*)(VP + size_t(R) * VP_strides[1] + (COL) - C)) : \
                        float4(*(const device vec<T, 4>*)(OP + size_t(R) * OP_strides[1] + (COL) - 2u * C))))
#else
#define LOAD_ST_SCALAR(SLOT, ROW_IDX, COL) ST[(size_t(SLOT) * (KT - 1u) + size_t(ROW_IDX)) * SW + (COL)]
#define LOAD_ST_VEC4(SLOT, ROW_IDX, COL) (*(const device float4*)(ST + (size_t(SLOT) * (KT - 1u) + size_t(ROW_IDX)) * SW + (COL)))
#define LOAD_KVO_SCALAR(R, COL) ( \
    ((COL) < C) ? float(KP[size_t(R) * C + (COL)]) : \
    (((COL) < 2u * C) ? float(VP[size_t(R) * C + (COL) - C]) : \
                        float(OP[size_t(R) * D + (COL) - 2u * C])))
#define LOAD_KVO_VEC4(R, COL) ( \
    ((COL) < C) ? float4(*(const device vec<T, 4>*)(KP + size_t(R) * C + (COL))) : \
    (((COL) < 2u * C) ? float4(*(const device vec<T, 4>*)(VP + size_t(R) * C + (COL) - C)) : \
                        float4(*(const device vec<T, 4>*)(OP + size_t(R) * D + (COL) - 2u * C))))
#endif

if constexpr (OPEN == 1) {
    const uint st_elems = NSLOT * (KT - 1) * SW;
    if (we < st_elems) {
        const uint slot = we / ((KT - 1) * SW);
        const uint dst_off = slot * (KT - 1 + RPS) * SW + we % ((KT - 1) * SW);
#if STRIDED_KVO != 0
        const uint st_r = (we / SW) % (KT - 1);
        const uint st_c = we % SW;
        if (vec4_ok) *(device float4*)(WIN + dst_off) = LOAD_ST_VEC4(slot, st_r, st_c);
        else WIN[dst_off] = LOAD_ST_SCALAR(slot, st_r, st_c);
#else
        if (vec4_ok) *(device float4*)(WIN + dst_off) = *(const device float4*)(ST + we);
        else WIN[dst_off] = ST[we];
#endif
        return;
    }
    const uint re = we - st_elems;
    if (re >= S * OFF) return;
    const uint r = re / OFF;
    const uint col = re % OFF;
    const uint dst_off = ((r / RPS) * (KT - 1 + RPS) + KT - 1 + r % RPS) * SW + col;
    if (vec4_ok) *(device float4*)(WIN + dst_off) = LOAD_KVO_VEC4(r, col);
    else WIN[dst_off] = LOAD_KVO_SCALAR(r, col);
} else if constexpr (OPEN == 2) {
    if (we >= S * OFF) return;
    const uint r = we / OFF;
    const uint col = we % OFF;
    const size_t dst_off = size_t(r) * SW + col;
    if (vec4_ok) *(device float4*)(WIN + dst_off) = LOAD_KVO_VEC4(r, col);
    else WIN[dst_off] = LOAD_KVO_SCALAR(r, col);
} else if constexpr (STATE) {
    if (we >= NSLOT * (KT - 1) * OFF) return;
    const uint col = we % OFF;
    const uint slot = we / ((KT - 1) * OFF);
    const uint j = (we / OFF) % (KT - 1);
    const uint at = RPS + j;
    const uint dst_off = (slot * (KT - 1) + j) * SW + col;
    if (vec4_ok) {
        *(device float4*)(WIN + dst_off) = (at < KT - 1)
            ? LOAD_ST_VEC4(slot, at, col)
            : LOAD_KVO_VEC4(slot * RPS + at - (KT - 1), col);
    } else {
        WIN[dst_off] = (at < KT - 1)
            ? LOAD_ST_SCALAR(slot, at, col)
            : LOAD_KVO_SCALAR(slot * RPS + at - (KT - 1), col);
    }
}

#undef LOAD_KVO_VEC4
#undef LOAD_KVO_SCALAR
#undef LOAD_ST_VEC4
#undef LOAD_ST_SCALAR
