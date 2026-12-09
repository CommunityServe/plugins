// Inkling 2: a visit's stream to its attention inputs for S rows. grid (D, S), threadgroup (TG, 1), TG a multiple of
// 32 that divides D: one thread per stream element of a row. A sum over a row's stream is redone by each of its
// threadgroups: each thread takes the elements TG apart, simd_sum folds a SIMD group, and thread r folds sum r over
// the groups once (in group order) for the rest to read, so no thread folds every sum.
// HIN [1, S, D] is the stream; BLK [1, S, NB, D] f32 the open depth blocks; QY [D, Q] f32 the layer's depth queries
// (Q 0 = the input is the stream itself); NW0..NW2 [D] the J input norms' weights. Input j of a row is the softmax
// of query min(j, Q - 1) over the row's blocks and its stream's unweighted norm, mixing them.
// MSG 0: X [J, S, D] T = each input under its weighted RMS norm (eps PR[0]).
// MSG 1 (a later loop pass): BANK [1, S, NBK, D] f32 and BPART [1, S, D] f32 are the pass before's blocks and normed
// output and MQ [D, 4] f32 the layer's message queries. A [3, S, D] f32 holds the inputs unnormed, MSGO [4, S, D] f32
// the q, k, v and mlp messages (each query's softmax mix of BANK and BPART), BOTH [3, S, 2 D] GT each gate's input:
// the input's and its message's unweighted norms, side by side.
// NORMED [1, S, D] f32 = the stream's unweighted norm.
#ifndef SKIP_NORMED
#define SKIP_NORMED 0
#endif
const uint t = thread_position_in_threadgroup.x;
const uint e = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const size_t S = size_t(HIN_shape[1]);
const size_t ro = size_t(row) * size_t(D);
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
constexpr uint NSG = TG / 32;
constexpr uint NS = NB + 1;
constexpr uint NM = NBK + 1;
constexpr uint QC = Q > 0 ? Q : 1;
constexpr uint R1 = 1 + Q * NS + MSG * 4 * NM;
constexpr uint R2 = QC + MSG * 4;
constexpr uint MB = 1 + Q * NS;
threadgroup float red1[NSG * R1];
threadgroup float red2[NSG * R2];
threadgroup float fold1[R1];
threadgroup float fold2[R2];
threadgroup float tg_w[QC * NS];
threadgroup float tg_wm[MSG ? (4 * NM) : 1];

// Pass 1a: stream norm squared and stream * QY[0..Q-1], keeping live registers <= 4 floats.
{
    float h2 = 0.0f;
    float hq[QC];
    for (uint j = 0; j < QC; j++) hq[j] = 0.0f;
    for (uint i = t; i < D; i += TG) {
        const float h = float(HIN[ro + i]);
        h2 += h * h;
        for (uint j = 0; j < Q; j++) hq[j] += h * float(QY[i * Q + j]);
    }
    h2 = simd_sum(h2);
    if (lane == 0) red1[sg * R1 + 0] = h2;
    for (uint j = 0; j < Q; j++) {
        const float s = simd_sum(hq[j]);
        if (lane == 0) red1[sg * R1 + 1 + j * NS + NB] = s;
    }
}

// Pass 1b: depth block dots BLK[0..NB-1] * QY[0..Q-1] (one block at a time -> <= 3 regs).
if constexpr (Q > 0) {
    for (uint n = 0; n < NB; n++) {
        float bq[QC];
        for (uint j = 0; j < Q; j++) bq[j] = 0.0f;
        const size_t blk_base = (size_t(row) * size_t(NB) + size_t(n)) * size_t(D);
        for (uint i = t; i < D; i += TG) {
            const float bv = float(BLK[blk_base + i]);
            for (uint j = 0; j < Q; j++) bq[j] += bv * float(QY[i * Q + j]);
        }
        for (uint j = 0; j < Q; j++) {
            const float s = simd_sum(bq[j]);
            if (lane == 0) red1[sg * R1 + 1 + j * NS + n] = s;
        }
    }
}

// Pass 1c: message dots BANK[0..NBK-1] and BPART with MQ[0..3] (4 regs at a time).
if constexpr (MSG != 0) {
    for (uint n = 0; n < NBK; n++) {
        float mq_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const size_t bank_base = (size_t(row) * size_t(NBK) + size_t(n)) * size_t(D);
        for (uint i = t; i < D; i += TG) {
            const float kv = float(BANK[bank_base + i]);
            const uint mq_base = i * 4;
            for (uint j = 0; j < 4; j++) mq_acc[j] += kv * float(MQ[mq_base + j]);
        }
        for (uint j = 0; j < 4; j++) {
            const float s = simd_sum(mq_acc[j]);
            if (lane == 0) red1[sg * R1 + MB + j * NM + n] = s;
        }
    }
    float bp_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = t; i < D; i += TG) {
        const float bp = float(BPART[ro + i]);
        const uint mq_base = i * 4;
        for (uint j = 0; j < 4; j++) bp_acc[j] += bp * float(MQ[mq_base + j]);
    }
    for (uint j = 0; j < 4; j++) {
        const float s = simd_sum(bp_acc[j]);
        if (lane == 0) red1[sg * R1 + MB + j * NM + NBK] = s;
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R1; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
    fold1[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float hs = metal::precise::rsqrt(fold1[0] / float(D) + 1e-6f);

// Softmax weights in threadgroup memory: computed once across TG instead of duplicated in every thread's registers.
for (uint j = t; j < Q; j += TG) {
    const uint base = 1 + j * NS;
    const float last = fold1[base + NB] * hs;
    float mx = (NB > 0) ? fold1[base] : last;
    for (uint n = 1; n < NB; n++) mx = max(mx, fold1[base + n]);
    mx = max(mx, last);
    float tot = 0.0f;
    for (uint n = 0; n < NB; n++) {
        const float wv = exp(fold1[base + n] - mx);
        tg_w[j * NS + n] = wv;
        tot += wv;
    }
    {
        const float wv = exp(last - mx);
        tg_w[j * NS + NB] = wv;
        tot += wv;
    }
    for (uint n = 0; n < NS; n++) tg_w[j * NS + n] /= tot;
}
if constexpr (MSG != 0) {
    for (uint j = t; j < 4; j += TG) {
        const uint base = MB + j * NM;
        float mx = fold1[base];
        for (uint n = 1; n < NM; n++) mx = max(mx, fold1[base + n]);
        float tot = 0.0f;
        for (uint n = 0; n < NM; n++) {
            const float wv = exp(fold1[base + n] - mx);
            tg_wm[j * NM + n] = wv;
            tot += wv;
        }
        for (uint n = 0; n < NM; n++) tg_wm[j * NM + n] /= tot;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr uint ELEMS = ONE_TG ? (D / TG) : 1;
constexpr uint KEEP_R2 = (ONE_TG && MSG != 0) ? 1 : R2;
float ss[KEEP_R2], mine[ELEMS * KEEP_R2];
if constexpr (ONE_TG && MSG != 0) {
    // Two register-light Pass 2 sub-phases (<= 16 live floats instead of 21+) so TG=768 runs zero register spill.
    // Loop `n` outside `i/k` so BLK (NB blocks) and BANK (NBK blocks) are read once instead of QC / 4 times per element.
    float ss_a[QC];
    float mine_a[ELEMS * QC];
    for (uint r = 0; r < QC; r++) ss_a[r] = 0.0f;
    if constexpr (Q > 0) {
        for (uint idx = 0; idx < ELEMS * QC; idx++) mine_a[idx] = 0.0f;
        for (uint n = 0; n < NB; n++) {
            float wn[QC];
            for (uint j = 0; j < QC; j++) wn[j] = tg_w[j * NS + n];
            for (uint i = t, k = 0; i < D; i += TG, k++) {
                const float bv = float(BLK[(size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(i)]);
                const uint dst = k * QC;
                for (uint j = 0; j < QC; j++) mine_a[dst + j] += wn[j] * bv;
            }
        }
        float w_last[QC];
        for (uint j = 0; j < QC; j++) w_last[j] = tg_w[j * NS + NB];
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const float hn = float(HIN[ro + i]) * hs;
#if !defined(SKIP_NORMED) || SKIP_NORMED == 0
            NORMED[ro + i] = hn;
#endif
            const uint dst = k * QC;
            for (uint j = 0; j < QC; j++) {
                const float a = mine_a[dst + j] + w_last[j] * hn;
                ss_a[j] += a * a;
                mine_a[dst + j] = a;
            }
        }
    } else {
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const float h = float(HIN[ro + i]);
#if !defined(SKIP_NORMED) || SKIP_NORMED == 0
            NORMED[ro + i] = h * hs;
#endif
            ss_a[0] += h * h;
            mine_a[k] = h;
        }
    }
    for (uint r = 0; r < QC; r++) {
        ss_a[r] = simd_sum(ss_a[r]);
        if (lane == 0) red2[sg * QC + r] = ss_a[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t; r < QC; r += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red2[g * QC + r];
        fold2[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < QC; r++) ss_a[r] = fold2[r] / float(D);
    for (uint i = t, k = 0; i < D; i += TG, k++) {
        const uint src = k * QC;
        for (uint j = 0; j < 3; j++) {
            const uint c = min(j, QC - 1);
            A[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)] = mine_a[src + c];
            BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(i)] = GT(mine_a[src + c] * metal::precise::rsqrt(ss_a[c] + 1e-6f));
        }
    }

    float ss_m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float mine_m[ELEMS * 4];
    for (uint idx = 0; idx < ELEMS * 4; idx++) mine_m[idx] = 0.0f;
    for (uint n = 0; n < NBK; n++) {
        const float w0 = tg_wm[0 * NM + n];
        const float w1 = tg_wm[1 * NM + n];
        const float w2 = tg_wm[2 * NM + n];
        const float w3 = tg_wm[3 * NM + n];
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const float kv = float(BANK[(size_t(row) * size_t(NBK) + size_t(n)) * size_t(D) + size_t(i)]);
            const uint dst = k * 4;
            mine_m[dst + 0] += w0 * kv;
            mine_m[dst + 1] += w1 * kv;
            mine_m[dst + 2] += w2 * kv;
            mine_m[dst + 3] += w3 * kv;
        }
    }
    {
        const float w0 = tg_wm[0 * NM + NBK];
        const float w1 = tg_wm[1 * NM + NBK];
        const float w2 = tg_wm[2 * NM + NBK];
        const float w3 = tg_wm[3 * NM + NBK];
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const float bp = float(BPART[ro + i]);
            const uint dst = k * 4;
            const float m0 = mine_m[dst + 0] + w0 * bp;
            const float m1 = mine_m[dst + 1] + w1 * bp;
            const float m2 = mine_m[dst + 2] + w2 * bp;
            const float m3 = mine_m[dst + 3] + w3 * bp;
            ss_m[0] += m0 * m0;
            ss_m[1] += m1 * m1;
            ss_m[2] += m2 * m2;
            ss_m[3] += m3 * m3;
            mine_m[dst + 0] = m0;
            mine_m[dst + 1] = m1;
            mine_m[dst + 2] = m2;
            mine_m[dst + 3] = m3;
        }
    }
    for (uint r = 0; r < 4; r++) {
        ss_m[r] = simd_sum(ss_m[r]);
        if (lane == 0) red2[sg * 4 + r] = ss_m[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t; r < 4; r += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red2[g * 4 + r];
        fold2[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 4; r++) ss_m[r] = fold2[r] / float(D);
    for (uint i = t, k = 0; i < D; i += TG, k++) {
        const uint src = k * 4;
        for (uint j = 0; j < 3; j++) {
            BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(D) + size_t(i)] = GT(mine_m[src + j] * metal::precise::rsqrt(ss_m[j] + 1e-6f));
        }
        for (uint j = 0; j < 4; j++) MSGO[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)] = mine_m[src + j];
    }
} else {
    for (uint r = 0; r < R2; r++) ss[r] = 0.0f;
    if constexpr (ONE_TG && MSG == 0) {
        if constexpr (Q > 0) {
            for (uint idx = 0; idx < ELEMS * R2; idx++) mine[idx] = 0.0f;
            for (uint n = 0; n < NB; n++) {
                float wn[QC];
                for (uint j = 0; j < QC; j++) wn[j] = tg_w[j * NS + n];
                for (uint i = t, k = 0; i < D; i += TG, k++) {
                    const float bv = float(BLK[(size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(i)]);
                    const uint dst = k * R2;
                    for (uint j = 0; j < QC; j++) mine[dst + j] += wn[j] * bv;
                }
            }
            float w_last[QC];
            for (uint j = 0; j < QC; j++) w_last[j] = tg_w[j * NS + NB];
            for (uint i = t, k = 0; i < D; i += TG, k++) {
                const float hn = float(HIN[ro + i]) * hs;
                const uint dst = k * R2;
                for (uint j = 0; j < QC; j++) {
                    const float a = mine[dst + j] + w_last[j] * hn;
                    ss[j] += a * a;
                    mine[dst + j] = a;
                }
            }
        } else {
            for (uint i = t, k = 0; i < D; i += TG, k++) {
                const float a = float(HIN[ro + i]);
                ss[0] += a * a;
                mine[k * R2] = a;
            }
        }
    } else {
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const float h = float(HIN[ro + i]);
            const uint dst = ONE_TG ? k * R2 : 0u;
            float a[QC];
            if constexpr (Q > 0) {
                for (uint j = 0; j < QC; j++) a[j] = 0.0f;
                for (uint n = 0; n < NB; n++) {
                    const float bv = float(BLK[(size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(i)]);
                    for (uint j = 0; j < QC; j++) a[j] += tg_w[j * NS + n] * bv;
                }
                for (uint j = 0; j < QC; j++) a[j] += tg_w[j * NS + NB] * (h * hs);
            } else {
                a[0] = h;
            }
            for (uint j = 0; j < QC; j++) {
                ss[j] += a[j] * a[j];
                if (ONE_TG || i == e) mine[dst + j] = a[j];
            }
            if (MSG) {
                float m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                for (uint n = 0; n < NBK; n++) {
                    const float kv = float(BANK[(size_t(row) * size_t(NBK) + size_t(n)) * size_t(D) + size_t(i)]);
                    for (uint j = 0; j < 4; j++) m[j] += tg_wm[j * NM + n] * kv;
                }
                const float bp = float(BPART[ro + i]);
                for (uint j = 0; j < 4; j++) {
                    m[j] += tg_wm[j * NM + NBK] * bp;
                    ss[QC + j] += m[j] * m[j];
                    if (ONE_TG || i == e) mine[dst + QC + j] = m[j];
                }
            }
        }
    }
    for (uint r = 0; r < R2; r++) {
        ss[r] = simd_sum(ss[r]);
        if (lane == 0) red2[sg * R2 + r] = ss[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t; r < R2; r += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red2[g * R2 + r];
        fold2[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < R2; r++) ss[r] = fold2[r] / float(D);
    if constexpr (ONE_TG) {
        for (uint i = t, k = 0; i < D; i += TG, k++) {
            const uint src = k * R2;
#if !defined(SKIP_NORMED) || SKIP_NORMED == 0
            NORMED[ro + i] = float(HIN[ro + i]) * hs;
#endif
            if (MSG) {
                for (uint j = 0; j < 3; j++) {
                    const uint c = min(j, QC - 1);
                    A[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)] = mine[src + c];
                    BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(i)] = GT(mine[src + c] * metal::precise::rsqrt(ss[c] + 1e-6f));
                    BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(D) + size_t(i)] = GT(mine[src + QC + j] * metal::precise::rsqrt(ss[QC + j] + 1e-6f));
                }
                for (uint j = 0; j < 4; j++) MSGO[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)] = mine[src + QC + j];
            } else {
                for (uint j = 0; j < J; j++) {
                    const uint c = min(j, QC - 1);
                    const float nw = float(j == 0 ? NW0[i] : (j == 1 ? NW1[i] : NW2[i]));
                    X[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)] = T(mine[src + c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
                }
            }
        }
    } else {
#if !defined(SKIP_NORMED) || SKIP_NORMED == 0
        NORMED[ro + e] = float(HIN[ro + e]) * hs;
#endif
        if (MSG) {
            for (uint j = 0; j < 3; j++) {
                const uint c = min(j, QC - 1);
                A[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(e)] = mine[c];
                BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(e)] = GT(mine[c] * metal::precise::rsqrt(ss[c] + 1e-6f));
                BOTH[(size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(D) + size_t(e)] = GT(mine[QC + j] * metal::precise::rsqrt(ss[QC + j] + 1e-6f));
            }
            for (uint j = 0; j < 4; j++) MSGO[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(e)] = mine[QC + j];
        } else {
            for (uint j = 0; j < J; j++) {
                const uint c = min(j, QC - 1);
                const float nw = float(j == 0 ? NW0[e] : (j == 1 ? NW1[e] : NW2[e]));
                X[(size_t(j) * S + size_t(row)) * size_t(D) + size_t(e)] = T(mine[c] * metal::precise::rsqrt(ss[c] + PR[0]) * nw);
            }
        }
    }
}
