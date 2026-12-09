// Vectorized float4 variant of Inkling 2 `mid.metal` (`ONE_TG == 1`, `(D % (4 * TG)) == 0`, `(OFF % 4) == 0`).
// Uses TG=288 or TG=192 for 3-4x higher TG occupancy and 128-bit coalesced loads/stores across OP, ST, HIN, NORMED, BLK, MSG3, RES, X, X32, M, BOTH.
// RQ 1 (MSG 0): the int8 tail. X's values are stored as XT and also staged in threadgroup memory (rq_x, D XT), and
// rq_rows.metal, appended after this source, quantizes the staged row with w8a8's quantize (TurboNAX's `rq.metal`):
// XQ [S, D] int8, XS [S] f32, SIGNS [D] XT w8a8's +-1 vector. The tail adds no arithmetic before X: with RQ 0 the
// source is main's, line for line. WRITE_X32 0 (RQ 1 only) leaves X32 unwritten (the router reads X).
#ifndef RQ
#define RQ 0
#endif
#ifndef WRITE_X32
#define WRITE_X32 1
#endif
const uint t = thread_position_in_threadgroup.x;
const uint row = threadgroup_position_in_grid.y;
const uint ro = row * D;
const uint lane = thread_index_in_simdgroup;
const uint sg = t / 32;
static_assert(ONE_TG != 0 && (D % (4 * TG)) == 0 && (OFF % 4) == 0, "mid_vec4 requires ONE_TG, 4*TG | D, 4 | OFF");
constexpr uint D4 = D / 4;
constexpr uint VEC = D4 / TG;
constexpr uint NSG = TG / 32;
constexpr uint NS = NB + BOUND + 1;
constexpr uint R1 = 1 + NS + MSG;
const uint SW = ST_shape[2];
const uint RPS = OP_shape[1] / ST_shape[0];
const uint slot = row / RPS;
const uint pos = row % RPS;
threadgroup float red1[NSG * R1];
threadgroup float red2[NSG];
threadgroup float fold1[R1];
threadgroup float fold2[1];
threadgroup float tg_w[NS];
#if RQ
static_assert(MSG == 0, "the int8 copy is of a first pass's X");
#define RQ_T XT
constexpr uint RQ_J = 1;
const uint rq_s = 0;
threadgroup XT rq_x[D];
#endif

#define MV4_LOAD_VEC(OUT4, SRC_TY, PTR) \
  do { \
    const vec<SRC_TY, 4> _raw = *(const device vec<SRC_TY, 4>*)(PTR); \
    (OUT4) = float4(float(_raw[0]), float(_raw[1]), float(_raw[2]), float(_raw[3])); \
  } while (0)

#define MV4_ROUND_VEC(OUT4, DST_TY, VAL4) \
  do { \
    const float4 _vf = (VAL4); \
    (OUT4) = float4(float(DST_TY(_vf.x)), float(DST_TY(_vf.y)), float(DST_TY(_vf.z)), float(DST_TY(_vf.w))); \
  } while (0)

#define MV4_STORE_VEC(DST_TY, PTR, VAL4) \
  do { \
    const float4 _vf = (VAL4); \
    vec<DST_TY, 4> _out; \
    _out[0] = DST_TY(_vf.x); \
    _out[1] = DST_TY(_vf.y); \
    _out[2] = DST_TY(_vf.z); \
    _out[3] = DST_TY(_vf.w); \
    *(device vec<DST_TY, 4>*)(PTR) = _out; \
  } while (0)

float4 res[VEC];
float4 q_reg[VEC];
float4 normed_reg[BOUND ? VEC : 1];
float4 msg3_reg[MSG ? VEC : 1];
constexpr uint SMEM_NB = (D == 2304 && sizeof(T) == 2 && sizeof(BT) == 2 && NB > 0 && NB <= 3) ? uint(NB) : 0u;
threadgroup vec<ushort, 4> tg_blk[SMEM_NB > 0u ? (SMEM_NB * D4) : 1u];
constexpr uint C_NB = (SMEM_NB == 0u && CACHE_NB > 0 && NB > 0) ? ((uint(NB) < uint(CACHE_NB)) ? uint(NB) : uint(CACHE_NB)) : 0u;
vec<BT, 4> blk_c[C_NB > 0 ? (C_NB * VEC) : 1];
{
    float acc0 = 0.0f;
    float acc_bnd = 0.0f;
    float acc_rq = 0.0f;
    float acc_msg = 0.0f;
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        float4 x;
        MV4_LOAD_VEC(x, T, OP + ro + i);
        float4 y = float4(0.0f);
        for (uint j = 0; j < KT; j++) {
            int p;
            if constexpr (TREE) {
                p = int(pos);
                for (uint stp = 0; stp < KT - 1 - j; ++stp) p = (p >= 0) ? PARENT[slot * RPS + uint(p)] : (p - 1);
            } else {
                p = int(pos) + int(j) - int(KT - 1);
            }
            float4 wv;
            if (p < 0) {
                wv = *(const device float4*)(ST + (slot * (KT - 1) + uint(int(KT - 1) + p)) * SW + OFF + i);
            } else {
                MV4_LOAD_VEC(wv, T, OP + (slot * RPS + uint(p)) * D + i);
            }
            const float4 aw = float4(
                float(AW[(i + 0) * KT + j]),
                float(AW[(i + 1) * KT + j]),
                float(AW[(i + 2) * KT + j]),
                float(AW[(i + 3) * KT + j]));
            y += wv * aw;
        }
        MV4_ROUND_VEC(y, WT, y);
        float4 r;
        MV4_ROUND_VEC(r, T, (y + x) * PR[0]);
        if (!BOUND) {
            float4 h4;
            MV4_LOAD_VEC(h4, T, HIN + ro + i);
            r += h4;
        }
        res[k] = r;
        const float4 q = *(const device float4*)(QY + i);
        q_reg[k] = q;
        acc0 += dot(r, r);
        if constexpr (BOUND != 0) {
            float4 nr;
            MV4_LOAD_VEC(nr, NT, NORMED + ro + i);
            normed_reg[k] = nr;
            acc_bnd += dot(nr, q);
        }
        acc_rq += dot(r, q);
        if constexpr (MSG != 0) {
            float4 m3;
            MV4_LOAD_VEC(m3, MT, MSG3 + ro + i);
            msg3_reg[k] = m3;
            acc_msg += dot(m3, m3);
        }
    }
    acc0 = simd_sum(acc0);
    if (lane == 0) red1[sg * R1 + 0] = acc0;
    if (BOUND) {
        acc_bnd = simd_sum(acc_bnd);
        if (lane == 0) red1[sg * R1 + 1 + NB] = acc_bnd;
    }
    acc_rq = simd_sum(acc_rq);
    if (lane == 0) red1[sg * R1 + NS] = acc_rq;
    if (MSG) {
        acc_msg = simd_sum(acc_msg);
        if (lane == 0) red1[sg * R1 + 1 + NS] = acc_msg;
    }
}

for (uint n = 0; n < NB; n++) {
    float acc_b = 0.0f;
    const uint blk_base = (row * NB + n) * D;
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        const uint i = v * 4;
        const vec<BT, 4> raw_b = *(const device vec<BT, 4>*)(BLK + blk_base + i);
        if constexpr (SMEM_NB > 0u) {
            tg_blk[n * D4 + v] = as_type<vec<ushort, 4>>(raw_b);
        } else if constexpr (C_NB > 0) {
            if (n < C_NB) blk_c[n * VEC + k] = raw_b;
        }
        const float4 bv = float4(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]));
        acc_b += dot(bv, q_reg[k]);
    }
    acc_b = simd_sum(acc_b);
    if (lane == 0) red1[sg * R1 + 1 + n] = acc_b;
}

threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = t; r < R1; r += TG) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red1[g * R1 + r];
    fold1[r] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float rs = metal::precise::rsqrt(fold1[0] / float(D) + 1e-6f);
if (t == 0) {
    const float rq_scaled = fold1[NS] * rs;
    float mx = (NB + BOUND > 0) ? fold1[1] : rq_scaled;
    for (uint n = 1; n < NB + BOUND; n++) mx = max(mx, fold1[1 + n]);
    mx = max(mx, rq_scaled);
    float tot = 0.0f;
    for (uint n = 0; n < NB + BOUND; n++) {
        const float wv = exp(fold1[1 + n] - mx);
        tg_w[n] = wv;
        tot += wv;
    }
    {
        const float wv = exp(rq_scaled - mx);
        tg_w[NS - 1] = wv;
        tot += wv;
    }
    for (uint n = 0; n < NS; n++) tg_w[n] /= tot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float ss = 0.0f;
float4 mine[VEC];
for (uint k = 0; k < VEC; k++) mine[k] = float4(0.0f);
for (uint n = 0; n < NB; n++) {
    const float wn = tg_w[n];
    const uint blk_base = (row * NB + n) * D;
    for (uint v = t, k = 0; v < D4; v += TG, k++) {
        vec<BT, 4> raw_b;
        if constexpr (SMEM_NB > 0u) {
            raw_b = as_type<vec<BT, 4>>(tg_blk[n * D4 + v]);
        } else if constexpr (C_NB > 0) {
            raw_b = (n < C_NB) ? blk_c[n * VEC + k] : *(const device vec<BT, 4>*)(BLK + blk_base + v * 4);
        } else {
            raw_b = *(const device vec<BT, 4>*)(BLK + blk_base + v * 4);
        }
        const float4 bv = float4(float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]));
        mine[k] += wn * bv;
    }
}
{
    const float w_last = tg_w[NS - 1];
    const float w_bnd = BOUND ? tg_w[NB] : 0.0f;
    for (uint k = 0; k < VEC; k++) {
        float4 m = mine[k];
        if constexpr (BOUND != 0) m += w_bnd * normed_reg[k];
        m += w_last * (res[k] * rs);
        ss += dot(m, m);
        mine[k] = m;
    }
}
ss = simd_sum(ss);
if (lane == 0) red2[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t == 0) {
    float s = 0.0f;
    for (uint g = 0; g < NSG; g++) s += red2[g];
    fold2[0] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
ss = fold2[0] / float(D);
const float inv_m = metal::precise::rsqrt(ss + (MSG ? 1e-6f : PR[1]));
const float msg3_inv = MSG ? metal::precise::rsqrt(fold1[1 + NS] / float(D) + 1e-6f) : 0.0f;
if constexpr (MSG != 0 && SKIP_BOTH != 0) {
    if (t == 0) {
        BOTH[row * 2 + 0] = GT(inv_m);
        BOTH[row * 2 + 1] = GT(msg3_inv);
    }
}
for (uint v = t, k = 0; v < D4; v += TG, k++) {
    const uint i = v * 4;
    *(device float4*)(RES + ro + i) = res[k];
    if (MSG) {
        MV4_STORE_VEC(AT, M + ro + i, mine[k]);
        if constexpr (SKIP_BOTH == 0) {
            MV4_STORE_VEC(GT, BOTH + 2 * ro + i, mine[k] * inv_m);
            MV4_STORE_VEC(GT, BOTH + 2 * ro + D + i, msg3_reg[k] * msg3_inv);
        }
    } else {
        float4 pn;
        MV4_LOAD_VEC(pn, T, PN + i);
        vec<XT, 4> xv;
        const float4 xf = mine[k] * inv_m * pn;
        xv[0] = XT(xf.x);
        xv[1] = XT(xf.y);
        xv[2] = XT(xf.z);
        xv[3] = XT(xf.w);
        *(device vec<XT, 4>*)(X + ro + i) = xv;
#if RQ
        *(threadgroup vec<XT, 4>*)(rq_x + i) = xv;
#if WRITE_X32
        *(device float4*)(X32 + ro + i) = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
#endif
#else
        *(device float4*)(X32 + ro + i) = float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
#endif
    }
}

#undef MV4_STORE_VEC
#undef MV4_ROUND_VEC
#undef MV4_LOAD_VEC
