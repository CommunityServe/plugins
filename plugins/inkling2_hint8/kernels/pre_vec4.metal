// Vectorized float4 variant of Inkling 2 `pre.metal` (`ONE_TG == 1`, `(D % (4 * TG)) == 0`).
// Uses TG=288 (VEC=2 float4s/thread, 9 SGs) or TG=192 (VEC=3 float4s/thread, 6 SGs) for 3-4x higher
// TG occupancy and 128-bit coalesced loads/stores across HIN, BLK, BANK, BPART, NORMED, A, MSGO, BOTH, X.
// RQ 1 (MSG 0): the int8 tail. Each X value is stored as T and also staged in threadgroup memory (rq_x, J x D T),
// and rq_rows.metal, appended after this source, quantizes the staged rows with w8a8's quantize (TurboNAX's `rq.metal`):
// XQ [J, S, D] int8, XS [J, S] f32, SIGNS [D] T w8a8's +-1 vector. The tail adds no arithmetic before X: with RQ 0
// the source is main's, line for line. WRITE_X 0 (RQ 1 only) leaves X unwritten.
#ifndef RQ
#define RQ 0
#endif
#ifndef WRITE_X
#define WRITE_X 1
#endif
#ifndef WRITE_NORMED
#define WRITE_NORMED 1
#endif
const uint t = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const size_t S = size_t(HIN_shape[1]);
const size_t ro = size_t(row) * size_t(D);
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
static_assert(ONE_TG != 0 && (D % (4 * TG)) == 0, "pre_vec4 requires ONE_TG and 4*TG | D");
constexpr uint D4 = D / 4;
constexpr uint VEC = D4 / TG;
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
#if RQ
static_assert(MSG == 0, "the int8 copy is of a first pass's X");
constexpr uint RQ_J = J;
const size_t rq_s = S;
threadgroup T rq_x[J * D];
#endif

#define PV4_LOAD_T(OUT4, PTR) \
  do { \
    const vec<T, 4> _raw = *(const device vec<T, 4>*)(PTR); \
    (OUT4) = float4(float(_raw[0]), float(_raw[1]), float(_raw[2]), float(_raw[3])); \
  } while (0)

#define PV4_LOAD_VEC(OUT4, SRC_TY, PTR) \
  do { \
    const vec<SRC_TY, 4> _raw = *(const device vec<SRC_TY, 4>*)(PTR); \
    (OUT4) = float4(float(_raw[0]), float(_raw[1]), float(_raw[2]), float(_raw[3])); \
  } while (0)

#define PV4_STORE_VEC(DST_TY, PTR, VAL4) \
  do { \
    const float4 _vf = (VAL4); \
    vec<DST_TY, 4> _out; \
    _out[0] = DST_TY(_vf.x); \
    _out[1] = DST_TY(_vf.y); \
    _out[2] = DST_TY(_vf.z); \
    _out[3] = DST_TY(_vf.w); \
    *(device vec<DST_TY, 4>*)(PTR) = _out; \
  } while (0)

float4 h_reg[VEC];
float4 qy_reg[VEC * QC];
float4 bp_reg[MSG ? VEC : 1];
constexpr uint SMEM_NB = (D == 2304 && sizeof(T) == 2 && sizeof(BT_BLK) == 2 && NB > 0 && NB <= 3) ? uint(NB) : 0u;
constexpr uint SMEM_NBK = (MSG != 0 && D == 2304 && sizeof(T) == 2 && sizeof(BT_BK) == 2 && NBK > 0 && NBK <= 3) ? uint(NBK) : 0u;
constexpr uint SMEM_N = (SMEM_NB > SMEM_NBK) ? SMEM_NB : SMEM_NBK;
threadgroup vec<ushort, 4> tg_blk[SMEM_N > 0u ? (SMEM_N * D4) : 1u];
constexpr uint C_NB = (SMEM_NB == 0u && CACHE_NB > 0 && NB > 0) ? ((uint(NB) < uint(CACHE_NB)) ? uint(NB) : uint(CACHE_NB)) : 0u;
vec<BT_BLK, 4> blk_c[C_NB > 0 ? (C_NB * VEC) : 1];
constexpr uint C_NBK = (SMEM_NBK == 0u && CACHE_NB > 0 && MSG != 0 && NBK > 0) ? ((uint(NBK) < 4u) ? uint(NBK) : 4u) : 0u;
vec<BT_BK, 4> bk_c[C_NBK > 0 ? (C_NBK * VEC) : 1];

// Pass 1a: stream norm squared and stream * QY[0..Q-1] (keeping h4 and QY in registers).
{
    float h2 = 0.0f;
    float hq[QC];
    for (uint j = 0; j < QC; j++) hq[j] = 0.0f;
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        float4 h4;
        PV4_LOAD_T(h4, HIN + ro + i);
        h_reg[k] = h4;
        h2 += dot(h4, h4);
        if constexpr (Q > 0) {
            for (uint j = 0; j < Q; j++) {
                const float4 qv = float4(
                    float(QY[(i + 0) * Q + j]),
                    float(QY[(i + 1) * Q + j]),
                    float(QY[(i + 2) * Q + j]),
                    float(QY[(i + 3) * Q + j]));
                qy_reg[k * QC + j] = qv;
                hq[j] += dot(h4, qv);
            }
        }
    }
    h2 = simd_sum(h2);
    if (lane == 0) red1[sg * R1 + 0] = h2;
    if constexpr (Q > 0) {
        for (uint j = 0; j < Q; j++) {
            const float s = simd_sum(hq[j]);
            if (lane == 0) red1[sg * R1 + 1 + j * NS + NB] = s;
        }
    }
}

// Pass 1b: depth block dots BLK[0..NB-1] * QY[0..Q-1] using register-cached qy_reg.
if constexpr (Q > 0) {
    for (uint n = 0; n < NB; n++) {
        float bq[QC];
        for (uint j = 0; j < QC; j++) bq[j] = 0.0f;
        const size_t blk_base = (size_t(row) * size_t(NB) + size_t(n)) * size_t(D);
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint i = v * 4;
            const vec<BT_BLK, 4> raw_b = *(const device vec<BT_BLK, 4>*)(BLK + blk_base + i);
            if constexpr (SMEM_NB > 0u) {
                tg_blk[n * D4 + v] = as_type<vec<ushort, 4>>(raw_b);
            } else if constexpr (C_NB > 0) {
                if (n < C_NB) blk_c[n * VEC + k] = raw_b;
            }
            const float4 bv = float4(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]));
            for (uint j = 0; j < Q; j++) bq[j] += dot(bv, qy_reg[k * QC + j]);
        }
        for (uint j = 0; j < Q; j++) {
            const float s = simd_sum(bq[j]);
            if (lane == 0) red1[sg * R1 + 1 + j * NS + n] = s;
        }
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < MB; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
    fold1[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float hs = metal::precise::rsqrt(fold1[0] / float(D) + 1e-6f);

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
threadgroup_barrier(mem_flags::mem_threadgroup);

if constexpr (MSG != 0) {
    // Pass 2a: A mix (consumes tg_blk for BLK, freeing tg_blk for BANK in Pass 1c).
    float ss_a[QC];
    float4 mine_a[VEC * QC];
    for (uint r = 0; r < QC; r++) ss_a[r] = 0.0f;
    if constexpr (Q > 0) {
        for (uint idx = 0; idx < VEC * QC; idx++) mine_a[idx] = float4(0.0f);
        for (uint n = 0; n < NB; n++) {
            float wn[QC];
            for (uint j = 0; j < QC; j++) wn[j] = tg_w[j * NS + n];
            for (uint v = t, k = 0; v < D4; v += TG, k++) {
                vec<BT_BLK, 4> raw_b;
                if constexpr (SMEM_NB > 0u) {
                    raw_b = as_type<vec<BT_BLK, 4>>(tg_blk[n * D4 + v]);
                } else if constexpr (C_NB > 0) {
                    raw_b = (n < C_NB) ? blk_c[n * VEC + k] : *(const device vec<BT_BLK, 4>*)(BLK + (size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(v * 4));
                } else {
                    raw_b = *(const device vec<BT_BLK, 4>*)(BLK + (size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(v * 4));
                }
                const float4 bv = float4(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]));
                const uint dst = k * QC;
                for (uint j = 0; j < QC; j++) mine_a[dst + j] += wn[j] * bv;
            }
        }
        float w_last[QC];
        for (uint j = 0; j < QC; j++) w_last[j] = tg_w[j * NS + NB];
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint i = v * 4;
            const float4 hn = h_reg[k] * hs;
#if WRITE_NORMED
            PV4_STORE_VEC(NT, NORMED + ro + i, hn);
#endif
            const uint dst = k * QC;
            for (uint j = 0; j < QC; j++) {
                const float4 a = mine_a[dst + j] + w_last[j] * hn;
                ss_a[j] += dot(a, a);
                mine_a[dst + j] = a;
            }
        }
    } else {
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint i = v * 4;
            const float4 h4 = h_reg[k];
#if WRITE_NORMED
            PV4_STORE_VEC(NT, NORMED + ro + i, h4 * hs);
#endif
            ss_a[0] += dot(h4, h4);
            mine_a[k] = h4;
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
    float inv_a[QC];
    for (uint r = 0; r < QC; r++) inv_a[r] = metal::precise::rsqrt(fold2[r] / float(D) + 1e-6f);
    if constexpr (SKIP_BOTH != 0) {
        if (t == 0) {
            for (uint j = 0; j < 3; j++) {
                const uint c = min(j, QC - 1);
                BOTH[(size_t(j) * S + size_t(row)) * 2ul + 0ul] = GT(inv_a[c]);
            }
        }
    }
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        const uint src = k * QC;
        for (uint j = 0; j < 3; j++) {
            const uint c = min(j, QC - 1);
            const float4 av = mine_a[src + c];
            PV4_STORE_VEC(AT, A + (size_t(j) * S + size_t(row)) * size_t(D) + size_t(i), av);
            if constexpr (SKIP_BOTH == 0) {
                PV4_STORE_VEC(GT, BOTH + (size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(i), av * inv_a[c]);
            }
        }
    }

    // Pass 1c (reordered after Pass 2a): message dots BANK[0..NBK-1] and BPART, reusing tg_blk for BANK.
    {
        float4 mq_r0[VEC], mq_r1[VEC], mq_r2[VEC], mq_r3[VEC];
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint mq_base = v * 16u;
            mq_r0[k] = *(const device float4*)(MQ + mq_base + 0);
            mq_r1[k] = *(const device float4*)(MQ + mq_base + 4);
            mq_r2[k] = *(const device float4*)(MQ + mq_base + 8);
            mq_r3[k] = *(const device float4*)(MQ + mq_base + 12);
        }
        for (uint n = 0; n < NBK; n++) {
            float4 mq_acc = float4(0.0f);
            const size_t bank_base = (size_t(row) * size_t(NBK) + size_t(n)) * size_t(D);
            for (uint v = t, k = 0; v < D4; v += TG, k++) {
                const vec<BT_BK, 4> raw_bk = *(const device vec<BT_BK, 4>*)(BANK + bank_base + v * 4);
                if constexpr (SMEM_NBK > 0u) {
                    tg_blk[n * D4 + v] = as_type<vec<ushort, 4>>(raw_bk);
                } else if constexpr (C_NBK > 0) {
                    if (n < C_NBK) bk_c[n * VEC + k] = raw_bk;
                }
                const float4 kv = float4(float(raw_bk[0]), float(raw_bk[1]), float(raw_bk[2]), float(raw_bk[3]));
                mq_acc += kv.x * mq_r0[k] + kv.y * mq_r1[k] + kv.z * mq_r2[k] + kv.w * mq_r3[k];
            }
            for (uint j = 0; j < 4; j++) {
                const float s = simd_sum(mq_acc[j]);
                if (lane == 0) red1[sg * R1 + MB + j * NM + n] = s;
            }
        }
        float4 bp_acc = float4(0.0f);
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            float4 bp;
            PV4_LOAD_VEC(bp, BT_BK, BPART + ro + v * 4);
            bp_reg[k] = bp;
            bp_acc += bp.x * mq_r0[k] + bp.y * mq_r1[k] + bp.z * mq_r2[k] + bp.w * mq_r3[k];
        }
        for (uint j = 0; j < 4; j++) {
            const float s = simd_sum(bp_acc[j]);
            if (lane == 0) red1[sg * R1 + MB + j * NM + NBK] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = MB + t; r < R1; r += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
        fold1[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2b: MSGO mix (reads BANK from tg_blk when SMEM_NBK > 0).
    float ss_m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 mine_m[VEC * 4];
    for (uint idx = 0; idx < VEC * 4; idx++) mine_m[idx] = float4(0.0f);
    for (uint n = 0; n < NBK; n++) {
        const float w0 = tg_wm[0 * NM + n];
        const float w1 = tg_wm[1 * NM + n];
        const float w2 = tg_wm[2 * NM + n];
        const float w3 = tg_wm[3 * NM + n];
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            vec<BT_BK, 4> raw_bk;
            if constexpr (SMEM_NBK > 0u) {
                raw_bk = as_type<vec<BT_BK, 4>>(tg_blk[n * D4 + v]);
            } else if constexpr (C_NBK > 0) {
                raw_bk = (n < C_NBK) ? bk_c[n * VEC + k] : *(const device vec<BT_BK, 4>*)(BANK + (size_t(row) * size_t(NBK) + size_t(n)) * size_t(D) + size_t(v * 4));
            } else {
                raw_bk = *(const device vec<BT_BK, 4>*)(BANK + (size_t(row) * size_t(NBK) + size_t(n)) * size_t(D) + size_t(v * 4));
            }
            const float4 kv = float4(float(raw_bk[0]), float(raw_bk[1]), float(raw_bk[2]), float(raw_bk[3]));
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
        for (uint k = 0; k < VEC; k++) {
            const float4 bp = bp_reg[k];
            const uint dst = k * 4;
            const float4 m0 = mine_m[dst + 0] + w0 * bp;
            const float4 m1 = mine_m[dst + 1] + w1 * bp;
            const float4 m2 = mine_m[dst + 2] + w2 * bp;
            const float4 m3 = mine_m[dst + 3] + w3 * bp;
            ss_m[0] += dot(m0, m0);
            ss_m[1] += dot(m1, m1);
            ss_m[2] += dot(m2, m2);
            ss_m[3] += dot(m3, m3);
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
    float inv_m[4];
    for (uint r = 0; r < 4; r++) inv_m[r] = metal::precise::rsqrt(fold2[r] / float(D) + 1e-6f);
    if constexpr (SKIP_BOTH != 0) {
        if (t == 0) {
            for (uint j = 0; j < 3; j++) {
                BOTH[(size_t(j) * S + size_t(row)) * 2ul + 1ul] = GT(inv_m[j]);
            }
        }
    }
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        const uint src = k * 4;
        if constexpr (SKIP_BOTH == 0) {
            for (uint j = 0; j < 3; j++) {
                PV4_STORE_VEC(GT, BOTH + (size_t(j) * S + size_t(row)) * 2ul * size_t(D) + size_t(D) + size_t(i), mine_m[src + j] * inv_m[j]);
            }
        }
        for (uint j = 0; j < 4; j++) {
            PV4_STORE_VEC(AT, MSGO + (size_t(j) * S + size_t(row)) * size_t(D) + size_t(i), mine_m[src + j]);
        }
    }
} else {
    float ss[QC];
    float4 mine[VEC * QC];
    for (uint r = 0; r < QC; r++) ss[r] = 0.0f;
    if constexpr (Q > 0) {
        for (uint idx = 0; idx < VEC * QC; idx++) mine[idx] = float4(0.0f);
        for (uint n = 0; n < NB; n++) {
            float wn[QC];
            for (uint j = 0; j < QC; j++) wn[j] = tg_w[j * NS + n];
            for (uint v = t, k = 0; v < D4; v += TG, k++) {
                vec<BT_BLK, 4> raw_b;
                if constexpr (SMEM_NB > 0u) {
                    raw_b = as_type<vec<BT_BLK, 4>>(tg_blk[n * D4 + v]);
                } else if constexpr (C_NB > 0) {
                    raw_b = (n < C_NB) ? blk_c[n * VEC + k] : *(const device vec<BT_BLK, 4>*)(BLK + (size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(v * 4));
                } else {
                    raw_b = *(const device vec<BT_BLK, 4>*)(BLK + (size_t(row) * size_t(NB) + size_t(n)) * size_t(D) + size_t(v * 4));
                }
                const float4 bv = float4(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]));
                const uint dst = k * QC;
                for (uint j = 0; j < QC; j++) mine[dst + j] += wn[j] * bv;
            }
        }
        float w_last[QC];
        for (uint j = 0; j < QC; j++) w_last[j] = tg_w[j * NS + NB];
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint i = v * 4;
            const float4 hn = h_reg[k] * hs;
#if WRITE_NORMED
            PV4_STORE_VEC(NT, NORMED + ro + i, hn);
#endif
            const uint dst = k * QC;
            for (uint j = 0; j < QC; j++) {
                const float4 a = mine[dst + j] + w_last[j] * hn;
                ss[j] += dot(a, a);
                mine[dst + j] = a;
            }
        }
    } else {
        for (uint v = t, k = 0; v < D4; v += TG, k++) {
            const uint i = v * 4;
            const float4 a = h_reg[k];
#if WRITE_NORMED
            PV4_STORE_VEC(NT, NORMED + ro + i, a * hs);
#endif
            ss[0] += dot(a, a);
            mine[k] = a;
        }
    }
    for (uint r = 0; r < QC; r++) {
        ss[r] = simd_sum(ss[r]);
        if (lane == 0) red2[sg * QC + r] = ss[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t; r < QC; r += TG) {
        float s = 0.0f;
        for (uint g = 0; g < NSG; g++) s += red2[g * QC + r];
        fold2[r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_x[QC];
    for (uint r = 0; r < QC; r++) inv_x[r] = metal::precise::rsqrt(fold2[r] / float(D) + PR[0]);
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        const uint src = k * QC;
        for (uint j = 0; j < J; j++) {
            const uint c = min(j, QC - 1);
            const device T* nwp = (j == 0 ? NW0 : (j == 1 ? NW1 : NW2)) + i;
            float4 nw4;
            PV4_LOAD_T(nw4, nwp);
#if RQ
            const float4 xf = mine[src + c] * inv_x[c] * nw4;
            vec<T, 4> xt;
            for (int p = 0; p < 4; p++) xt[p] = T(xf[p]);
#if WRITE_X
            *(device vec<T, 4>*)(X + (size_t(j) * S + size_t(row)) * size_t(D) + size_t(i)) = xt;
#endif
            *(threadgroup vec<T, 4>*)(rq_x + j * D + i) = xt;
#else
            PV4_STORE_VEC(T, X + (size_t(j) * S + size_t(row)) * size_t(D) + size_t(i), mine[src + c] * inv_x[c] * nw4);
#endif
        }
    }
}

#undef PV4_STORE_VEC
#undef PV4_LOAD_VEC
#undef PV4_LOAD_T
