// Inkling 2 GQA-packed 2..8-row NAX attention over 5..8 lanes in one launch (`RELSPLIT_OPT=5`, `BITS == 0`).
// Packs all G = HQ / HKV heads of one KV head and L verify rows (GL = G * L <= 16 * NR, NR = 1|2)
// into 16-row NAX M-tiles per KV-split TG, eliminating 3x Q*K^T / P*V redundancy with ZERO cross-SG reduction:
// - NR == 1: 1 SIMD group (32 threads) per TG.
// - NR == 2: 2 SIMD groups (64 threads, M-split) cooperatively stage each BK=32 K/V tile ONCE in 16KB smem
//   and run the two 16-row query tiles in parallel with half the register pressure.
// The lane layout (explicit per-lane offsets in `sizes`) is prepended via relsplit_nax_gqa1_8l_defs.metal.

using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using dtensor = metal::tensor<device T, ext, metal::tensor_inline>;
using ttensor = metal::tensor<threadgroup T, ext, metal::tensor_inline>;
using fttensor = metal::tensor<threadgroup float, ext, metal::tensor_inline>;

static_assert(BITS == 0 && (BK == 32 || (BK == 64 && NR == 2)), "relsplit_nax_gqa1 requires BITS == 0 (BK == 32, or BK == 64 with NR == 2)");
static_assert(NR == 1 || NR == 2, "relsplit_nax_gqa1 requires NR == 1 or 2");
static_assert(LANES == 8, "relsplit_nax_gqa1 requires LANES == 8");
static_assert(D <= 128 && sizeof(T) == 2, "smem layout assumes D <= 128 and 16-bit T");

#define GQA1_M_SPLIT (NR > 1)

constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int W8 = D / 8;
constexpr int NSG_EFF = GQA1_M_SPLIT ? 2 : 1;
constexpr int NT = 32 * NSG_EFF;
// LANE_STRIDE and SZ_BASE are provided by relsplit_nax_gqa1_8l_defs.metal.

const int zl = int(threadgroup_position_in_grid.z);
const int L = sizes[zl * LANE_STRIDE];
if (L == 0) return;
const int S = sizes[zl * LANE_STRIDE + 1];
const int first = sizes[zl * LANE_STRIDE + 2];
const int SC_kv = sizes[zl * LANE_STRIDE + 3];
const int SC = SC_kv;
const int offset = sizes[zl * LANE_STRIDE + 4];
const int row_in = sizes[zl * LANE_STRIDE + 5];
const int row_out = sizes[zl * LANE_STRIDE + 6];
const int kps = sizes[SZ_BASE];
const int log_n_floor = sizes[SZ_BASE + 1];
const int LT = sizes[SZ_BASE + 2];
const int split = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const int tid = int(GQA1_M_SPLIT ? thread_position_in_threadgroup.x : thread_index_in_simdgroup);
const int sg_id = GQA1_M_SPLIT ? int(simdgroup_index_in_threadgroup) : 0;
const int sg_tid = int(thread_index_in_simdgroup);
const uint lane = thread_index_in_simdgroup;
const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const float sc = as_type<float>(sizes[SZ_BASE + 3]) * LOG2E;
const float log_alpha = as_type<float>(sizes[SZ_BASE + 4]);
const int GL = G * L;

threadgroup uchar smem[GQA1_M_SPLIT ? 16384 : 8192] __attribute__((aligned(16)));

threadgroup vec<T, 8>* Qs_v = (threadgroup vec<T, 8>*)smem;
for (int e = tid; e < NR * 16 * W8; e += NT) {
    const int idx = e / W8;
    const int c8 = e % W8;
    vec<T, 8> val = vec<T, 8>(T(0));
    if (idx < GL) {
        const int h_loc = idx / L;
        const int rq = idx % L;
        const int head = kvh * G + h_loc;
        val = *(const device vec<T, 8>*)((const device T*)q + size_t(row_in + rq) * HQ * D + head * D + c8 * 8);
    }
    Qs_v[e] = val;
}
if constexpr (GQA1_M_SPLIT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

constexpr auto dqk = matmul2d_descriptor(16, BK, D, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dpv = matmul2d_descriptor(16, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dqk, metal::execution_simdgroup> qk;
matmul2d<dpv, metal::execution_simdgroup> pv;

ttensor tQs((threadgroup T*)smem, ext(D, 16 * NR));
auto Qc0 = qk.template get_left_input_cooperative_tensor<T, T, float>();
Qc0.load(tQs.template slice<D, 16>(0, sg_id * 16));

using qct_t = metal::remove_addrspace_t<decltype(Qc0)>;
using kslice_t = decltype(ttensor((threadgroup T*)smem, ext(D, BK)).template slice<D, BK>(0, 0));
using pct_t = decltype(pv.template get_left_input_cooperative_tensor<T, T, float>(
    metal::declval<thread decltype(qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));

auto Oc0 = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, kslice_t, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc0.get_capacity(); i++) Oc0[i] = 0.0f;

float m[1][2];
float den[1][2];
bool ok[1][2];
int h_row[1][2];
int rq_row[1][2];
int dg_row[1][2];
int dtree_row[1][2];
uint mtree_row[1][2];
float tau_row[1][2];

{
    const int ia = sg_id * 16 + int(fm);
    const int ib = ia + 8;
    const int idx_pair[2] = {ia, ib};
    for (int sub = 0; sub < 2; ++sub) {
        const int idx = idx_pair[sub];
        const bool is_ok = idx < GL;
        ok[0][sub] = is_ok;
        const int hl = is_ok ? (idx / L) : 0;
        const int rq = is_ok ? (idx % L) : 0;
        const int head = kvh * G + hl;
        h_row[0][sub] = head;
        rq_row[0][sub] = rq;

        int dt_i = rq;
        uint mt_i = 0xFFFFFFFFu;
        if constexpr (TREE) {
            if (is_ok) {
                dt_i = TMETA[(row_in + rq) * 2];
                mt_i = uint(TMETA[(row_in + rq) * 2 + 1]);
            }
        }
        dtree_row[0][sub] = dt_i;
        mtree_row[0][sub] = mt_i;
        dg_row[0][sub] = S - L + dt_i;

        float tv = 1.0f;
        if constexpr (GLOBAL) {
            const int ta = offset + 1 + dt_i;
            if (is_ok && ta > log_n_floor) tv = 1.0f + log_alpha * metal::log(float(ta) / float(log_n_floor));
        }
        tau_row[0][sub] = tv;

        m[0][sub] = INK_MAX_FLOOR;
        den[0][sub] = 0.0f;
        if (split == 0 && is_ok) {
            m[0][sub] = GQA1_SINK_VAL() * LOG2E;
            den[0][sub] = 1.0f;
        }
    }
}

if constexpr (GQA1_M_SPLIT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
} else {
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

#define GQA1_LOAD_REL()

#define GQA1_REL_BIAS(P_IDX, SUB_IDX, DIST_V, B_OUT) do { \
    const device RPT* rp = rproj + size_t(DIST_V) * DREL; \
    const device T* rv = rel + (size_t(row_in + rq_row[P_IDX][SUB_IDX]) * HQ + h_row[P_IDX][SUB_IDX]) * DREL; \
    float b_sum = 0.0f; \
    if constexpr (DREL % 4 == 0) { \
        const device vec<T, 4>* rv4 = (const device vec<T, 4>*)rv; \
        const device vec<RPT, 4>* rp4 = (const device vec<RPT, 4>*)rp; \
        _Pragma("clang loop unroll(disable)") \
        for (int d_i = 0; d_i < DREL / 4; ++d_i) { \
            b_sum += metal::dot(float4(rv4[d_i]), float4(vec<T, 4>(rp4[d_i]))); \
        } \
    } else { \
        _Pragma("clang loop unroll(disable)") \
        for (int d_i = 0; d_i < DREL; ++d_i) { \
            b_sum += float(rv[d_i]) * float(T(rp[d_i])); \
        } \
    } \
    (B_OUT) = float(T(b_sum)) * LOG2E; \
} while (0)

#define GQA1_SOFTMAX_TAIL(P_IDX, OCV, Sc, PC_OUT) \
    _Pragma("clang loop unroll(full)") \
    for (int r = 0; r < 2; ++r) { \
        mx_##P_IDX[r] = metal::max(mx_##P_IDX[r], simd_shuffle_xor(mx_##P_IDX[r], 1)); \
        mx_##P_IDX[r] = metal::max(mx_##P_IDX[r], simd_shuffle_xor(mx_##P_IDX[r], 8)); \
        f_##P_IDX[r] = (den[P_IDX][r] > 0.0f) ? fast::exp2(m[P_IDX][r] - mx_##P_IDX[r]) : 0.0f; \
        m[P_IDX][r] = mx_##P_IDX[r]; \
    } \
    auto Ph_##P_IDX = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < BK / 2; ++i) { \
        const int h = (i / 4) % 2; \
        const float p = ok[P_IDX][h] ? fast::exp2((Sc)[i] - mx_##P_IDX[h]) : 0.0f; \
        Ph_##P_IDX[i] = T(p); \
        sum_##P_IDX[h] += p; \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int r = 0; r < 2; ++r) { \
        sum_##P_IDX[r] += simd_shuffle_xor(sum_##P_IDX[r], 1); \
        sum_##P_IDX[r] += simd_shuffle_xor(sum_##P_IDX[r], 8); \
        den[P_IDX][r] = den[P_IDX][r] * f_##P_IDX[r] + sum_##P_IDX[r]; \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < D / 2; ++i) { \
        (OCV)[i] *= f_##P_IDX[(i / 4) % 2]; \
    } \
    auto PC_OUT = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph_##P_IDX)

#define GQA1_SOFTMAX_PLAIN_PC(P_IDX, OCV, Sc, PC_OUT) \
    float mx_##P_IDX[2] = {m[P_IDX][0], m[P_IDX][1]}; \
    float f_##P_IDX[2] = {1.0f, 1.0f}; \
    float sum_##P_IDX[2] = {0.0f, 0.0f}; \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < BK / 2; ++i) { \
        const int h = (i / 4) % 2; \
        const float e = ok[P_IDX][h] ? ((Sc)[i] * sc * tau_row[P_IDX][h]) : INK_MASKED; \
        (Sc)[i] = e; \
        mx_##P_IDX[h] = metal::max(mx_##P_IDX[h], e); \
    } \
    GQA1_SOFTMAX_TAIL(P_IDX, OCV, Sc, PC_OUT)

#define GQA1_SOFTMAX_PC(P_IDX, OCV, Sc, SEG_END, ALLOW_PLAIN, IS_OWN, PC_OUT) \
    float mx_##P_IDX[2] = {m[P_IDX][0], m[P_IDX][1]}; \
    float f_##P_IDX[2] = {1.0f, 1.0f}; \
    float sum_##P_IDX[2] = {0.0f, 0.0f}; \
    const bool plain_##P_IDX = !(IS_OWN) && (ALLOW_PLAIN) && (WINDOW == 0 || ki > (S - 1) - WINDOW) && full && (ki + BK - 1 <= (S - L) - R); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < BK / 2; ++i) { \
        const int h = (i / 4) % 2; \
        const bool is_ok = ok[P_IDX][h]; \
        const int col = ki + (i / 8) * 16 + fn + (i % 4); \
        float e = INK_MASKED; \
        if (plain_##P_IDX) { \
            if (is_ok) e = (Sc)[i] * sc * tau_row[P_IDX][h]; \
        } else { \
            int dist; \
            bool anc = true; \
            if constexpr ((IS_OWN) && TREE) { \
                const int kc = col - SC; \
                const int kdepth = (kc >= 0 && kc < L) ? TMETA[(row_in + kc) * 2] : kc; \
                anc = (kc >= 0 && kc < L) && (((mtree_row[P_IDX][h] >> kc) & 1u) != 0u); \
                dist = dtree_row[P_IDX][h] - kdepth; \
            } else { \
                dist = dg_row[P_IDX][h] - col; \
            } \
            const bool valid = is_ok && col < (SEG_END) && anc && dist >= 0 && (WINDOW == 0 || dist < WINDOW); \
            if (valid) { \
                float b_val = 0.0f; \
                if (dist < R) GQA1_REL_BIAS(P_IDX, h, dist, b_val); \
                e = ((Sc)[i] * sc + b_val) * tau_row[P_IDX][h]; \
            } \
        } \
        (Sc)[i] = e; \
        mx_##P_IDX[h] = metal::max(mx_##P_IDX[h], e); \
    } \
    GQA1_SOFTMAX_TAIL(P_IDX, OCV, Sc, PC_OUT)

// Single-pass K/V staging in shared memory for NR == 2 (`NSG=2` M-split): 64 threads load each
// K/V tile from global memory ONCE into 16KB smem; SG 0 and SG 1 execute in parallel.
// At BK == 32, Ks_v and Vs_v occupy separate 8KB halves (2 barriers/tile); at BK == 64, K and V alias smem sequentially (4 barriers/tile).
#define GQA1_NR2_TILE_WITH(K_PTR, K_STRIDE, V_PTR, V_STRIDE, KI_REL, SEG_END, SM_MACRO) do { \
    const int tile_rows = metal::min(BK, (SEG_END) - ki); \
    const device T* k_tile_ptr = (K_PTR) + size_t(KI_REL) * size_t(K_STRIDE); \
    const device T* v_tile_ptr = (V_PTR) + size_t(KI_REL) * size_t(V_STRIDE); \
    if constexpr (BK == 32) { \
        threadgroup vec<T, 8>* Ks_v = (threadgroup vec<T, 8>*)smem; \
        threadgroup vec<T, 8>* Vs_v = (threadgroup vec<T, 8>*)(smem + 8192); \
        for (int e = tid; e < BK * W8; e += NT) { \
            const int r = e / W8; \
            const int c8 = e % W8; \
            Ks_v[e] = (r < tile_rows) ? *(const device vec<T, 8>*)(k_tile_ptr + size_t(r) * size_t(K_STRIDE) + c8 * 8) : vec<T, 8>(T(0)); \
            Vs_v[e] = (r < tile_rows) ? *(const device vec<T, 8>*)(v_tile_ptr + size_t(r) * size_t(V_STRIDE) + c8 * 8) : vec<T, 8>(T(0)); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        ttensor tKs((threadgroup T*)Ks_v, ext(D, BK)); \
        ttensor tVs((threadgroup T*)Vs_v, ext(D, BK)); \
        auto ks = tKs.template slice<D, BK>(0, 0); \
        auto vs = tVs.template slice<D, BK>(0, 0); \
        auto Sc0 = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < Sc0.get_capacity(); i++) Sc0[i] = 0.0f; \
        qk.run(Qc0, ks, Sc0); \
        SM_MACRO; \
        pv.run(Pc0, vs, Oc0); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } else { \
        threadgroup vec<T, 8>* Ks_v = (threadgroup vec<T, 8>*)smem; \
        threadgroup vec<T, 8>* Vs_v = (threadgroup vec<T, 8>*)smem; \
        for (int e = tid; e < BK * W8; e += NT) { \
            const int r = e / W8; \
            const int c8 = e % W8; \
            Ks_v[e] = (r < tile_rows) ? *(const device vec<T, 8>*)(k_tile_ptr + size_t(r) * size_t(K_STRIDE) + c8 * 8) : vec<T, 8>(T(0)); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        ttensor tKs((threadgroup T*)Ks_v, ext(D, BK)); \
        auto ks = tKs.template slice<D, BK>(0, 0); \
        auto Sc0 = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>(); \
        _Pragma("clang loop unroll(full)") \
        for (uint16_t i = 0; i < Sc0.get_capacity(); i++) Sc0[i] = 0.0f; \
        qk.run(Qc0, ks, Sc0); \
        SM_MACRO; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int e = tid; e < BK * W8; e += NT) { \
            const int r = e / W8; \
            const int c8 = e % W8; \
            Vs_v[e] = (r < tile_rows) ? *(const device vec<T, 8>*)(v_tile_ptr + size_t(r) * size_t(V_STRIDE) + c8 * 8) : vec<T, 8>(T(0)); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        ttensor tVs((threadgroup T*)Vs_v, ext(D, BK)); \
        auto vs = tVs.template slice<D, BK>(0, 0); \
        pv.run(Pc0, vs, Oc0); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
} while (0)
#define GQA1_NR2_TILE_PLAIN(K_PTR, K_STRIDE, V_PTR, V_STRIDE, KI_REL, SEG_END) \
    GQA1_NR2_TILE_WITH(K_PTR, K_STRIDE, V_PTR, V_STRIDE, KI_REL, SEG_END, GQA1_SOFTMAX_PLAIN_PC(0, Oc0, Sc0, Pc0))
#define GQA1_NR2_TILE(K_PTR, K_STRIDE, V_PTR, V_STRIDE, KI_REL, SEG_END, ALLOW_PLAIN, IS_OWN) \
    GQA1_NR2_TILE_WITH(K_PTR, K_STRIDE, V_PTR, V_STRIDE, KI_REL, SEG_END, GQA1_SOFTMAX_PC(0, Oc0, Sc0, SEG_END, ALLOW_PLAIN, IS_OWN, Pc0))

const int kbeg = first + split * kps;
const int kend = metal::min(S, kbeg + kps);

// 1. Cached keys [kbeg, min(kend, SC_kv))
const int c_end = metal::min(kend, SC_kv);
if (kbeg < c_end) {
    if constexpr (BITS == 0) {
        GQA1_KV_SETUP();
        GQA1_LOAD_REL();
        for (int ki = kbeg; ki < c_end; ki += BK) {
            const bool full = (ki + BK <= c_end);
            if constexpr (GQA1_M_SPLIT) {
                GQA1_NR2_TILE(k_base, k_row_s, v_base, k_row_s, ki, c_end, true, false);
            } else {
                auto Sc0 = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < Sc0.get_capacity(); i++) Sc0[i] = 0.0f;
                {
                    dtensor tK((device T*)(k_base + size_t(ki) * size_t(k_row_s)), ext(D, full ? BK : (c_end - ki)), strides{1, k_row_s});
                    if (full) { auto ks = tK.template slice<D, BK>(0, 0); qk.run(Qc0, ks, Sc0); }
                    else { auto ks = tK.slice(0, 0); qk.run(Qc0, ks, Sc0); }
                }
                GQA1_SOFTMAX_PC(0, Oc0, Sc0, c_end, true, false, Pc0);
                {
                    dtensor tV((device T*)(v_base + size_t(ki) * size_t(k_row_s)), ext(D, full ? BK : (c_end - ki)), strides{1, k_row_s});
                    if (full) { auto vs = tV.template slice<D, BK>(0, 0); pv.run(Pc0, vs, Oc0); }
                    else { auto vs = tV.slice(0, 0); pv.run(Pc0, vs, Oc0); }
                }
            }
        }
    }
}

// 2. Own verify keys [max(kbeg, SC), kend)
const int o_beg = metal::max(kbeg, SC);
if (o_beg < kend) {
    GQA1_LOAD_REL();
    const int n_own = S - SC;
    GQA1_OWN_KV(tKb, tVb, n_own);
    for (int ki = o_beg; ki < kend; ki += BK) {
        const bool full = false;
        const int off = ki - SC;
        if constexpr (GQA1_M_SPLIT) {
            GQA1_NR2_TILE(kb_own_base, kb_own_s, vb_own_base, vb_own_s, off, kend, false, true);
        } else {
            auto Sc0 = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc0.get_capacity(); i++) Sc0[i] = 0.0f;
            { auto ks = tKb.slice(0, off); qk.run(Qc0, ks, Sc0); }
            GQA1_SOFTMAX_PC(0, Oc0, Sc0, kend, false, true, Pc0);
            { auto vs = tVb.slice(0, off); pv.run(Pc0, vs, Oc0); }
        }
    }
}
#undef GQA1_NR2_TILE
#undef GQA1_NR2_TILE_PLAIN
#undef GQA1_NR2_TILE_WITH
#undef GQA1_SOFTMAX_PC
#undef GQA1_SOFTMAX_PLAIN_PC
#undef GQA1_SOFTMAX_TAIL
#undef GQA1_REL_BIAS
#undef GQA1_LOAD_REL

// Emit each SG's 16-row tile (`sg_id = 0`, and `sg_id = 1` when `NR > 1`) with 0 cross-SG overhead.
{
    const int base_idx = sg_id * 16;
    const int tile_rows = metal::min(16, GL - base_idx);
    if (tile_rows > 0) {
        if constexpr (DIRECT) {
            const float inv[2] = {ink_inv_den(den[0][0]), ink_inv_den(den[0][1])};
            auto Oh = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, kslice_t, T>();
#pragma clang loop unroll(full)
            for (int i = 0; i < D / 2; ++i) Oh[i] = T(Oc0[i] * inv[(i / 4) % 2]);
            threadgroup uchar* out_smem = GQA1_M_SPLIT ? (smem + sg_id * 4096) : smem;
            ttensor tOut((threadgroup T*)out_smem, ext(D, 16));
            auto os = tOut.template slice<D, 16>(0, 0);
            Oh.store(os);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            using GT_ptr = decltype(GATE + 0);
            using GT = metal::conditional_t<
                metal::is_same_v<GT_ptr, const device float*> || metal::is_same_v<GT_ptr, device float*>, float,
                metal::conditional_t<
                    metal::is_same_v<GT_ptr, const device half*> || metal::is_same_v<GT_ptr, device half*>, half,
                    bfloat>>;
            const threadgroup vec<T, 8>* Out_v = (const threadgroup vec<T, 8>*)out_smem;
            for (int e = sg_tid; e < tile_rows * W8; e += 32) {
                const int r = e / W8;
                const int c8 = e % W8;
                const int idx = base_idx + r;
                const int h_loc = idx / L;
                const int rq = idx % L;
                const int head = kvh * G + h_loc;
                const device GT* gptr = (const device GT*)GATE + (size_t(row_in + rq) * HQ + head) * D + c8 * 8;
                const vec<GT, 8> gv = *(const device vec<GT, 8>*)gptr;
                vec<T, 8> ov = Out_v[e];
                for (int k = 0; k < 8; ++k) ov[k] = T(float(ov[k]) * float(gv[k]));
                *(device vec<T, 8>*)((device T*)OUT + size_t(row_out + rq) * HQ * D + head * D + c8 * 8) = ov;
            }
        } else {
            threadgroup uchar* out_smem = GQA1_M_SPLIT ? (smem + sg_id * 8192) : smem;
            fttensor tOut((threadgroup float*)out_smem, ext(D, 16));
            auto os = tOut.template slice<D, 16>(0, 0);
            Oc0.store(os);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup vec<float, 4>* Out_f4 = (const threadgroup vec<float, 4>*)out_smem;
            const int W4 = D / 4;
            for (int e = sg_tid; e < tile_rows * W4; e += 32) {
                const int r = e / W4;
                const int c4 = e % W4;
                const int idx = base_idx + r;
                const int h_loc = idx / L;
                const int rq = idx % L;
                const int head = kvh * G + h_loc;
                *(device vec<float, 4>*)(PART + (size_t(split) * LT + row_out + rq) * HQ * D + head * D + c4 * 4) = Out_f4[e];
            }
            if (fn == 0) {
                for (int sub = 0; sub < 2; ++sub) {
                    if (ok[0][sub]) {
                        const size_t at = (size_t(split) * LT + row_out + rq_row[0][sub]) * HQ + h_row[0][sub];
                        ML[at * 2] = m[0][sub];
                        ML[at * 2 + 1] = den[0][sub];
                    }
                }
            }
        }
    }
}
