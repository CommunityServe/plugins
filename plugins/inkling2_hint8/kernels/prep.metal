// Inkling 2: what the attention read needs from a visit's projections for S rows. grid (H * HD + 2 * HKV * HD + the
// tail, S), threadgroup (HD, 1): one thread per output element of a row, a head of q, k or v one threadgroup whose
// threads each square their own element into BUF for the group to sum, so no thread loops over a head's inputs.
// QP, GP [1, S, H * HD], RP [1, S, H * DREL], KP, VP [1, S, HKV * HD] are the q, gate, relative, k and v projections
// (T); the k and v convs run over the rows behind the windows before them (ST [NSLOT, KT - 1, >= 2 * HKV * HD] f32, k
// then v): RPS rows of ROWS make a slot, each slot behind its own window (RPS == ROWS: one sequence; 1: every row a sequence of
// its own). Static convs take KW, VW [C, KT, 1] (WT) and round their sum to WT as the conv op does; dynamic ones (DYN)
// take KW, VW [KT, C] (WT) plus each head's projected taps KDY, VDY [1, S, HKV * KT] (T), tap `lag` on the input
// `lag` rows back. QS [H, HD] and RS [H, DREL] (S) scale q and the relative states before their L2 clips.
// PR = { qk clip, rel clip, eps, tau, conv scale, KV }. QP, GP, RP, KP and VP are read by their row strides (unit
// last stride): a joined projection's parts arrive as views.
// Q [1, S, H, HD] T (clipped, times tau), GATE [S * H * HD] f32 (sigmoid), K, V [1, HKV, S, HD] T (conv, then the L2
// clip or the unweighted RMS norm). The tail is, WIDE: REL [1, S, H, DREL] T, the clipped relative states; else (one
// row): BIAS [1, H, 1, KV] T, the row's additive bias over its KV keys, the newest last (the clipped states through
// RJ [DREL, R] f32, distance 0 last, times tau; zero for a key past the extent R).
const uint i = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const size_t ROWS = size_t(QP_shape[1]);
const size_t RPS = ROWS / size_t(ST_shape[0]);
const uint pos = uint(size_t(row) % RPS);
const uint t = thread_position_in_threadgroup.x;
const uint QD = H * HD;
const uint C = HKV * HD;
const size_t R = size_t(RJ_shape[1]);
const size_t SW = size_t(ST_shape[2]);
const float qk_thr = PR[0], rel_thr = PR[1], eps = PR[2], tau = PR[3], cs = PR[4];
const size_t QRS = size_t(QP_strides[1]), GRS = size_t(GP_strides[1]), RRS = size_t(RP_strides[1]), KRS = size_t(KP_strides[1]), VRS = size_t(VP_strides[1]);
constexpr uint EPL = SIMD ? (HD / 32u) : 1u;
const uint q_threads = SIMD ? (H * 32u) : QD;
const uint kv_threads = SIMD ? (2u * HKV * 32u) : (2u * C);
threadgroup float buf[SIMD ? 1 : HD];
threadgroup float n2_sh;
if (i < q_threads) {
    if constexpr (SIMD) {
        const uint head = i >> 5;
        const uint lane = i & 31u;
        const uint c0 = head * HD + lane * EPL;
        const size_t qat0 = size_t(row) * size_t(QD) + size_t(c0);
        const size_t qp_off = size_t(row) * QRS + size_t(c0);
        const size_t gp_off = size_t(row) * GRS + size_t(c0);
        float mine[EPL];
        float s_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            const float m = float(QP[qp_off + e]) * float(QS[c0 + e]);
            mine[e] = m;
            s_sq += m * m;
        }
        const float n2 = simd_sum(s_sq);
        const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            T q = T(mine[e] * f);
            if (tau != 1.0f) q = T(float(q) * tau);
            Q[qat0 + e] = q;
            GATE[qat0 + e] = 1.0f / (1.0f + fast::exp(-float(GP[gp_off + e])));
        }
        return;
    }
    const size_t at = size_t(row) * size_t(QD) + size_t(i);
    const float mine = float(QP[size_t(row) * QRS + size_t(i)]) * float(QS[i]);
    float n2;
    if constexpr (HD >= 32 && (HD % 32) == 0) {
        const float s = simd_sum(mine * mine);
        if ((t & 31u) == 0u) buf[t >> 5] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HD) / 32u; ++j) n2 += buf[j];
    } else {
        buf[t] = mine * mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float s = 0.0f;
            for (uint j = 0; j < HD; j++) s += buf[j];
            n2_sh = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n2 = n2_sh;
    }
    const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
    T q = T(mine * f);
    if (tau != 1.0f) q = T(float(q) * tau);
    Q[at] = q;
    GATE[at] = 1.0f / (1.0f + fast::exp(-float(GP[size_t(row) * GRS + size_t(i)])));
    return;
}
uint r = i - q_threads;
if (r < kv_threads) {
    if constexpr (SIMD) {
        const uint kv_idx = r >> 5;
        const uint lane = r & 31u;
        const bool is_v = kv_idx >= HKV;
        const uint h = is_v ? (kv_idx - HKV) : kv_idx;
        const uint c0 = h * HD + lane * EPL;
        const uint off = is_v ? C : 0u;
        const size_t krs = is_v ? VRS : KRS;
        const size_t slot = size_t(row) / RPS;
        float x[EPL];
        float y[EPL];
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            x[e] = float(is_v ? VP[size_t(row) * VRS + size_t(c0 + e)] : KP[size_t(row) * KRS + size_t(c0 + e)]);
            y[e] = 0.0f;
        }
        for (uint j = 0; j < KT; ++j) {
            int p;
            if constexpr (TREE) {
                p = int(pos);
                for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + size_t(p)] : (p - 1);
            } else {
                p = int(pos) + int(j) - int(KT - 1);
            }
            const uint lag = KT - 1 - j;
            const size_t tap = (size_t(row) * size_t(HKV) + size_t(h)) * size_t(KT) + size_t(lag);
            const float dy = DYN ? float(is_v ? VDY[tap] : KDY[tap]) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint e = 0; e < EPL; ++e) {
                const uint c = c0 + e;
                float wv = x[e];
                if (p < 0) wv = ST[(slot * size_t(KT - 1) + size_t(int(KT - 1) + p)) * SW + size_t(off + c)];
                else if (j + 1 < KT) wv = float(is_v ? VP[(slot * RPS + size_t(p)) * krs + size_t(c)] : KP[(slot * RPS + size_t(p)) * krs + size_t(c)]);
                const float wt = DYN ? (float(is_v ? VW[lag * C + c] : KW[lag * C + c]) + dy) : float(is_v ? VW[c * KT + j] : KW[c * KT + j]);
                y[e] += wv * wt;
            }
        }
        float mine[EPL];
        float s_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            const float yv = DYN ? y[e] : float(WT(y[e]));
            const float m = float(T((yv + x[e]) * cs));
            mine[e] = m;
            s_sq += m * m;
        }
        const float n2 = simd_sum(s_sq);
        const float scale_v = is_v ? rsqrt(n2 / float(HD) + eps) : min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
        const size_t at0 = (size_t(h) * ROWS + size_t(row)) * size_t(HD) + size_t(lane * EPL);
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            if (is_v) V[at0 + e] = T(mine[e] * scale_v);
            else K[at0 + e] = T(mine[e] * scale_v);
        }
        return;
    }
    const bool is_v = r >= C;
    const uint c = is_v ? r - C : r;
    const uint h = c / HD;
    const uint off = is_v ? C : 0u;
    const float x = float(is_v ? VP[size_t(row) * VRS + size_t(c)] : KP[size_t(row) * KRS + size_t(c)]);
    const size_t slot = size_t(row) / RPS;
    float y = 0.0f;
    for (uint j = 0; j < KT; j++) {
        // Tap j reads row `pos + j` of [the slot's ST | its rows], or walks PARENT on a tree.
        int p;
        if constexpr (TREE) {
            p = int(pos);
            for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + size_t(p)] : (p - 1);
        } else {
            p = int(pos) + int(j) - int(KT - 1);
        }
        float wv = x;
        if (p < 0) wv = ST[(slot * size_t(KT - 1) + size_t(int(KT - 1) + p)) * SW + size_t(off + c)];
        else if (j + 1 < KT) wv = float(is_v ? VP[(slot * RPS + size_t(p)) * VRS + size_t(c)] : KP[(slot * RPS + size_t(p)) * KRS + size_t(c)]);
        float wt;
        if (DYN) {
            const uint lag = KT - 1 - j;
            const size_t tap = (size_t(row) * size_t(HKV) + size_t(h)) * size_t(KT) + size_t(lag);
            wt = float(is_v ? VW[lag * C + c] : KW[lag * C + c]) + float(is_v ? VDY[tap] : KDY[tap]);
        } else {
            wt = float(is_v ? VW[c * KT + j] : KW[c * KT + j]);
        }
        y += wv * wt;
    }
    if (!DYN) y = float(WT(y));
    const float mine = float(T((y + x) * cs));
    float n2;
    if constexpr (HD >= 32 && (HD % 32) == 0) {
        const float s = simd_sum(mine * mine);
        if ((t & 31u) == 0u) buf[t >> 5] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < uint(HD) / 32u; ++j) n2 += buf[j];
    } else {
        buf[t] = mine * mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float s = 0.0f;
            for (uint j = 0; j < HD; j++) s += buf[j];
            n2_sh = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n2 = n2_sh;
    }
    const size_t at = (size_t(h) * ROWS + size_t(row)) * size_t(HD) + size_t(c % HD);
    if (is_v) V[at] = T(mine * rsqrt(n2 / float(HD) + eps));
    else K[at] = T(mine * min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f));
    return;
}
r -= kv_threads;
// A head's relative states, clipped.
const size_t KV = WIDE ? 0ul : size_t(PR[5]);
const uint h = WIDE ? uint(size_t(r) / size_t(DREL)) : uint(size_t(r) / KV);
if (h >= H) return;
if (!WIDE) {
    const size_t col = size_t(r) % KV;
    // Key `col` sits R - KV + col columns into the logits; keys past R are zero.
    if (col + R < KV) {
        BIAS[size_t(r)] = T(0.0f);
        return;
    }
}
const size_t rp = size_t(row) * size_t(H) * size_t(DREL) + size_t(h) * size_t(DREL);
const size_t rin = size_t(row) * RRS + size_t(h) * size_t(DREL);
if constexpr (WIDE && DREL <= 32 && (DREL & (DREL - 1)) == 0 && (HD % DREL) == 0) {
    const uint j = r % uint(DREL);
    const float v = float(RP[rin + j]) * float(RS[h * uint(DREL) + j]);
    float n2 = v * v;
    if constexpr (DREL >= 2)  n2 += simd_shuffle_xor(n2, 1);
    if constexpr (DREL >= 4)  n2 += simd_shuffle_xor(n2, 2);
    if constexpr (DREL >= 8)  n2 += simd_shuffle_xor(n2, 4);
    if constexpr (DREL >= 16) n2 += simd_shuffle_xor(n2, 8);
    if constexpr (DREL == 32) n2 += simd_shuffle_xor(n2, 16);
    const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
    REL[rp + j] = T(v * f);
    return;
}
float n2 = 0.0f;
for (uint j = 0; j < DREL; j++) {
    const float v = float(RP[rin + j]) * float(RS[h * DREL + j]);
    n2 += v * v;
}
const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
if (WIDE) {
    const uint j = r % DREL;
    REL[rp + j] = T(float(RP[rin + j]) * float(RS[h * DREL + j]) * f);
    return;
}
const size_t col = size_t(r) % KV;
const size_t d = col + R - KV;
float acc = 0.0f;
for (uint j = 0; j < DREL; j++) acc += float(T(float(RP[rin + j]) * float(RS[h * DREL + j]) * f)) * RJ[size_t(j) * R + d];
BIAS[size_t(r)] = T(acc * tau);
