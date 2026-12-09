// Inkling 2: vectorized vec4 variant of `prep.metal` for Q, GATE, K, V, BIAS, REL.
// When `PREP_Q8_OUT != 0`, Q is emitted quantized + transposed as [1, H, ROWS, 128] int8 and
// BIAS holds per-row Q scales [H * ROWS] float32 (matching `relnax_q8_rotq.metal` with `NO_ROT=1`).
// Inputs: QP, GP, RP, KP, VP, KDY, VDY, ST, KW, VW, QS, RS, RJ, PR, PARENT.
// Outputs: Q, GATE, K, V, BIAS, REL.
// Template args: T, WT, S, H, HD, HKV, DREL, KT, DYN, WIDE, TREE, SIMD, GT.
#ifndef SKIP_GATE
#define SKIP_GATE 0
#endif
const uint i = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const size_t ROWS = size_t(QP_shape[1]);
if (size_t(row) >= ROWS) return;
const size_t RPS = ROWS / size_t(ST_shape[0]);
const uint pos = uint(size_t(row) % RPS);
const uint t = thread_position_in_threadgroup.x;
const uint QD = H * HD;
const uint C = HKV * HD;
const size_t R = size_t(RJ_shape[1]);
const size_t SW = size_t(ST_shape[2]);
const float qk_thr = PR[0], rel_thr = PR[1], eps = PR[2], tau = PR[3], cs = PR[4];
float row_tau = tau;
#if defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0 && defined(PREP_Q8_TAU) && PREP_Q8_TAU != 0
if (PR_shape[0] >= 9u && PR[8] != 0.0f) {
    const float eff_n = PR[6] + float(pos) + 1.0f;
    if (eff_n > PR[7]) row_tau = 1.0f + PR[8] * metal::log(eff_n / PR[7]);
}
#endif
const size_t QRS = size_t(QP_strides[1]),
#if !defined(SKIP_GATE) || SKIP_GATE == 0
    GRS = size_t(GP_strides[1]),
#endif
    RRS = size_t(RP_strides[1]), KRS = size_t(KP_strides[1]), VRS = size_t(VP_strides[1]);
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
#if !defined(SKIP_GATE) || SKIP_GATE == 0
        const size_t gp_off = size_t(row) * GRS + size_t(c0);
#endif
        if constexpr (HD == 128) {
            const bool aligned = ((QRS & 3ul) == 0ul) &&
#if !defined(SKIP_GATE) || SKIP_GATE == 0
                ((GRS & 3ul) == 0ul) &&
                ((size_t(GP) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) &&
                ((size_t(GATE) & (sizeof(vec<GT, 4>) - 1ul)) == 0ul) &&
#endif
                ((size_t(QP) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) &&
                ((size_t(QS) & (sizeof(vec<S, 4>) - 1ul)) == 0ul) &&
                ((size_t(Q) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);
            if (aligned) {
                const vec<T, 4> qp4 = *(const device vec<T, 4>*)(QP + qp_off);
                const vec<S, 4> qs4 = *(const device vec<S, 4>*)(QS + c0);
#if !defined(SKIP_GATE) || SKIP_GATE == 0
                const vec<T, 4> gp4 = *(const device vec<T, 4>*)(GP + gp_off);
#endif
                const float4 mine4 = float4(qp4) * float4(qs4);
                const float n2 = simd_sum(dot(mine4, mine4));
                const float f = min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
                vec<T, 4> q4 = vec<T, 4>(mine4 * f);
                if (row_tau != 1.0f) q4 = vec<T, 4>(float4(q4) * row_tau);
#if defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0
                {
                    const float4 rv = float4(q4);
                    const float4 av = fabs(rv);
                    const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
                    const float sc = max(precise::divide(amax, 127.0f), 1.0e-12f);
                    const float inv_sc = precise::divide(1.0f, sc);
                    const float4 qf = clamp(rint(rv * inv_sc), -127.0f, 127.0f);
                    *(device char4*)(Q + (size_t(head) * size_t(ROWS) + size_t(row)) * 128ul + size_t(lane) * 4ul) =
                        char4(int8_t(qf.x), int8_t(qf.y), int8_t(qf.z), int8_t(qf.w));
                    if (lane == 0u) BIAS[size_t(head) * size_t(ROWS) + size_t(row)] = sc;
                }
#else
                *(device vec<T, 4>*)(Q + qat0) = q4;
#endif
#if !defined(SKIP_GATE) || SKIP_GATE == 0
                const float4 g4 = 1.0f / (1.0f + fast::exp(-float4(gp4)));
                *(device vec<GT, 4>*)(GATE + qat0) = vec<GT, 4>(g4);
#endif
                return;
            }
        }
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
#if defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0
        if constexpr (EPL == 4u) {
            T q_arr[4];
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 4u; ++e) {
                T qv = T(mine[e] * f);
                if (row_tau != 1.0f) qv = T(float(qv) * row_tau);
                q_arr[e] = qv;
#if !defined(SKIP_GATE) || SKIP_GATE == 0
                GATE[qat0 + e] = GT(1.0f / (1.0f + fast::exp(-float(GP[gp_off + e]))));
#endif
            }
            const float4 rv = float4(float(q_arr[0]), float(q_arr[1]), float(q_arr[2]), float(q_arr[3]));
            const float4 av = fabs(rv);
            const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
            const float sc = max(precise::divide(amax, 127.0f), 1.0e-12f);
            const float inv_sc = precise::divide(1.0f, sc);
            const float4 qf = clamp(rint(rv * inv_sc), -127.0f, 127.0f);
            const size_t qdst = (size_t(head) * size_t(ROWS) + size_t(row)) * 128ul + size_t(lane) * 4ul;
            Q[qdst + 0ul] = int8_t(qf.x);
            Q[qdst + 1ul] = int8_t(qf.y);
            Q[qdst + 2ul] = int8_t(qf.z);
            Q[qdst + 3ul] = int8_t(qf.w);
            if (lane == 0u) BIAS[size_t(head) * size_t(ROWS) + size_t(row)] = sc;
        }
#else
        #pragma clang loop unroll(full)
        for (uint e = 0; e < EPL; ++e) {
            T q = T(mine[e] * f);
            if (tau != 1.0f) q = T(float(q) * tau);
            Q[qat0 + e] = q;
#if !defined(SKIP_GATE) || SKIP_GATE == 0
            GATE[qat0 + e] = GT(1.0f / (1.0f + fast::exp(-float(GP[gp_off + e]))));
#endif
        }
#endif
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
#if !(defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0)
    Q[at] = q;
#else
    (void)q;
#endif
#if !defined(SKIP_GATE) || SKIP_GATE == 0
    GATE[at] = GT(1.0f / (1.0f + fast::exp(-float(GP[size_t(row) * GRS + size_t(i)]))));
#endif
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
        if constexpr (HD == 128 && (DYN || KT == 4)) {
            const device T* kv_ptr = is_v ? VP : KP;
            const device WT* w_ptr = is_v ? VW : KW;
            device T* out_ptr = is_v ? V : K;
            const bool aligned = ((krs & 3ul) == 0ul) && ((SW & 3ul) == 0ul) &&
                ((size_t(kv_ptr) & (sizeof(vec<T, 4>) - 1ul)) == 0ul) &&
                ((size_t(ST) & 15ul) == 0ul) &&
                ((size_t(w_ptr) & (sizeof(vec<WT, 4>) - 1ul)) == 0ul) &&
                ((size_t(out_ptr) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);
            if (aligned) {
                const float4 x4 = float4(*(const device vec<T, 4>*)(kv_ptr + size_t(row) * krs + size_t(c0)));
                float4 y4 = float4(0.0f);
                vec<WT, 4> mw_ch[4];
                if constexpr (!DYN && KT == 4) {
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 4u; ++e) {
                        mw_ch[e] = *(const device vec<WT, 4>*)(w_ptr + (c0 + e) * 4u);
                    }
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
                    float4 wv4 = x4;
                    if (p < 0) {
                        wv4 = *(const device float4*)(ST + (slot * size_t(KT - 1) + size_t(int(KT - 1) + p)) * SW + size_t(off + c0));
                    } else if (j + 1 < KT) {
                        wv4 = float4(*(const device vec<T, 4>*)(kv_ptr + (slot * RPS + size_t(p)) * krs + size_t(c0)));
                    }
                    float4 wt4;
                    if constexpr (DYN) {
                        wt4 = float4(*(const device vec<WT, 4>*)(w_ptr + lag * C + c0)) + dy;
                    } else {
                        wt4 = float4(float(mw_ch[0][j]), float(mw_ch[1][j]), float(mw_ch[2][j]), float(mw_ch[3][j]));
                    }
                    y4 += wv4 * wt4;
                }
                const float4 yv4 = DYN ? y4 : float4(vec<WT, 4>(y4));
                const float4 m4 = float4(vec<T, 4>((yv4 + x4) * cs));
                const float n2 = simd_sum(dot(m4, m4));
                const float scale_v = is_v ? rsqrt(n2 / float(HD) + eps) : min(qk_thr / (sqrt(n2) + 1e-6f), 1.0f);
                const size_t at0 = (size_t(h) * ROWS + size_t(row)) * size_t(HD) + size_t(lane) * 4ul;
                *(device vec<T, 4>*)(out_ptr + at0) = vec<T, 4>(m4 * scale_v);
                return;
            }
        }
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
if ((WIDE && DREL == 0) || (!WIDE && KV == 0ul)) return;
const uint h = WIDE ? uint(size_t(r) / size_t(DREL)) : uint(size_t(r) / KV);
if (h >= H) return;
if (!WIDE) {
    const size_t col = size_t(r) % KV;
    // Key `col` sits R - KV + col columns into the logits; keys past R are zero.
    if (col + R < KV) {
#if !(defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0)
        BIAS[size_t(r)] = T(0.0f);
#endif
        return;
    }
}
const size_t rp = size_t(row) * size_t(H) * size_t(DREL) + size_t(h) * size_t(DREL);
const size_t rin = size_t(row) * RRS + size_t(h) * size_t(DREL);
if constexpr (WIDE && DREL > 0 && DREL <= 32 && (DREL & (DREL - 1)) == 0 && (SIMD || (HD % DREL) == 0)) {
    const uint j = r % uint(DREL);
    const float v = float(RP[rin + j]) * float(RS[h * uint(DREL) + j]);
    float n2 = v * v;
    if constexpr (DREL >= 2)  n2 += simd_shuffle_xor(n2, 1);
    if constexpr (DREL >= 4)  n2 += simd_shuffle_xor(n2, 2);
    if constexpr (DREL >= 8)  n2 += simd_shuffle_xor(n2, 4);
    if constexpr (DREL >= 16) n2 += simd_shuffle_xor(n2, 8);
    if constexpr (DREL == 32) n2 += simd_shuffle_xor(n2, 16);
    const float f = min(rel_thr / (sqrt(n2) + 1e-6f), 1.0f);
    T rv = T(v * f);
#if defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0
    if (row_tau != 1.0f) rv = T(float(rv) * row_tau);
#endif
    REL[rp + j] = rv;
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
    T rv = T(float(RP[rin + j]) * float(RS[h * DREL + j]) * f);
#if defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0
    if (row_tau != 1.0f) rv = T(float(rv) * row_tau);
#endif
    REL[rp + j] = rv;
    return;
}
const size_t col = size_t(r) % KV;
const size_t d = col + R - KV;
float acc = 0.0f;
for (uint j = 0; j < DREL; j++) acc += float(T(float(RP[rin + j]) * float(RS[h * DREL + j]) * f)) * RJ[size_t(j) * R + d];
#if !(defined(PREP_Q8_OUT) && PREP_Q8_OUT != 0)
BIAS[size_t(r)] = T(acc * tau);
#else
(void)acc;
#endif
