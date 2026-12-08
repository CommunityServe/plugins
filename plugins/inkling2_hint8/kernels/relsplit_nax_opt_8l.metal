// Inkling 2, 8-lane direct-dtensor NAX relative attention (`RELSPLIT_OPT=6`, `BITS == 0`, 0 KB SMEM, 0 barriers).
// Explicit sizes85 offsets avoid *_strides identifiers so MLX FastMetalKernel stays within Metal's 31-buffer limit
// (25 ins: q, k0..k7, v0..v7, kb, vb, rel, rproj, sinks, GATE, TMETA, sizes + 3 outs: PART, ML, OUT = 28 buffers).
// grid (splits * 32 * G, HKV, here), threadgroup (32 * G, 1, 1): NR = 1|2, BK = 32, DIRECT = 0|1, TREE = 0|1.
using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using dtensor = metal::tensor<device T, ext, metal::tensor_inline>;
static_assert(BITS == 0, "relsplit_nax_opt_8l requires BITS == 0");
static_assert(NR == 1 || NR == 2, "NR");
static_assert(BK == 32, "BK");
constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int LANE_STRIDE = 10;
constexpr int SZ_BASE = 80;
const int zl = int(threadgroup_position_in_grid.z);
const int L = sizes[zl * LANE_STRIDE];
if (L == 0) return;
const int S = sizes[zl * LANE_STRIDE + 1];
const int first = sizes[zl * LANE_STRIDE + 2];
const int SC = sizes[zl * LANE_STRIDE + 3];
const int offset = sizes[zl * LANE_STRIDE + 4];
const int row_in = sizes[zl * LANE_STRIDE + 5];
const int row_out = sizes[zl * LANE_STRIDE + 6];
const int64_t k_h_s = int64_t(sizes[zl * LANE_STRIDE + 7]);
const int k_row_s = sizes[zl * LANE_STRIDE + 8];
const int kps = sizes[SZ_BASE];
const int log_n_floor = sizes[SZ_BASE + 1];
const int LT = sizes[SZ_BASE + 2];
const int split = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int head = kvh * G + int(sg);
const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const float sc = as_type<float>(sizes[SZ_BASE + 3]) * LOG2E;
const float log_alpha = as_type<float>(sizes[SZ_BASE + 4]);

const int ra = fm, rb = (NR > 1) ? (fm + 8) : 0;
const bool oka = ra < L, okb = (NR > 1) && (rb < L);
int da = ra, db = rb;
uint ma = 0xFFFFFFFFu, mb = 0xFFFFFFFFu;
if constexpr (TREE) {
    if (oka) { da = TMETA[(row_in + ra) * 2]; ma = uint(TMETA[(row_in + ra) * 2 + 1]); }
    if constexpr (NR > 1) {
        if (okb) { db = TMETA[(row_in + rb) * 2]; mb = uint(TMETA[(row_in + rb) * 2 + 1]); }
    }
}
const int dga = S - L + da, dgb = S - L + db;

float tau[2] = {1.0f, 1.0f};
if constexpr (GLOBAL) {
    const int ta = offset + 1 + da;
    if (oka && ta > log_n_floor) tau[0] = 1.0f + log_alpha * metal::log(float(ta) / float(log_n_floor));
    if constexpr (NR > 1) {
        const int tb = offset + 1 + db;
        if (okb && tb > log_n_floor) tau[1] = 1.0f + log_alpha * metal::log(float(tb) / float(log_n_floor));
    }
}

dtensor tQ((device T*)q + size_t(row_in) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
constexpr auto dqk = matmul2d_descriptor(16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
constexpr auto dpv = matmul2d_descriptor(16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<dqk, metal::execution_simdgroup> qk;
matmul2d<dpv, metal::execution_simdgroup> pv;

auto Qc = qk.template get_left_input_cooperative_tensor<T, T, float>();
if (NR > 1 && L == 16) Qc.load(tQ.template slice<D, 16>(0, 0)); else Qc.load(tQ.slice(0, 0));
using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
using kslice_t = decltype(dtensor((device T*)nullptr, ext(D, BK)).template slice<D, BK>(0, 0));
using vslice_t = kslice_t;
using pct_t = decltype(pv.template get_left_input_cooperative_tensor<T, T, float>(
    metal::declval<thread decltype(qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
auto Oc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); i++) Oc[i] = 0;

float m[2] = {INK_MAX_FLOOR, INK_MAX_FLOOR};
float den[2] = {0.0f, 0.0f};
if (split == 0) {
    if (oka) {
        m[0] = float(sinks[(row_in + ra) * HQ + head]) * LOG2E;
        den[0] = 1.0f;
    }
    if constexpr (NR > 1) {
        if (okb) {
            m[1] = float(sinks[(row_in + rb) * HQ + head]) * LOG2E;
            den[1] = 1.0f;
        }
    }
}

#define MSV_LOAD_REL() \
const device T* rsa = rel + (size_t(row_in + (oka ? ra : 0)) * HQ + head) * DREL; \
const device T* rsb = (NR > 1) ? (rel + (size_t(row_in + (okb ? rb : 0)) * HQ + head) * DREL) : rsa;
#define MSV_REL_BIAS(H_FLAG, DIST_V, B_OUT) do { \
    const device RPT* rp = rproj + size_t(DIST_V) * DREL; \
    const device T* rv = (NR > 1 && (H_FLAG)) ? rsb : rsa; \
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
const int kbeg = first + split * kps;
const int kend = metal::min(S, kbeg + kps);

#define MSV_SOFTMAX_PH_OC() \
    _Pragma("clang loop unroll(full)") \
    for (int r = 0; r < NR; r++) { \
        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1)); \
        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8)); \
        f[r] = fast::exp2(m[r] - mx_[r]); \
        m[r] = mx_[r]; \
    } \
    auto Ph = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, T>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < BK / 2; ++i) { \
        const int h = (i / 4) % 2; \
        if (NR == 1 && h != 0) { \
            Ph[i] = T(0); \
            continue; \
        } \
        const float p = fast::exp2(Sc[i] - mx_[h]); \
        Ph[i] = T(p); \
        sum[h] += p; \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int r = 0; r < NR; r++) { \
        sum[r] += simd_shuffle_xor(sum[r], 1); \
        sum[r] += simd_shuffle_xor(sum[r], 8); \
        den[r] = den[r] * f[r] + sum[r]; \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < D / 2; ++i) { \
        const int h = (i / 4) % 2; \
        if (NR == 1 && h != 0) continue; \
        Oc[i] *= f[h]; \
    } \
    auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph)

#define MSV_CACHED_SOFTMAX(SEG_END, ALLOW_PLAIN) \
    const bool plain = (ALLOW_PLAIN) && (WINDOW == 0 || ki > (S - 1) - WINDOW) && full && (ki + BK - 1 <= (S - L) - R); \
    float mx_[2] = {m[0], m[1]}, f[2] = {1.0f, 1.0f}, sum[2] = {0.0f, 0.0f}; \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < BK / 2; ++i) { \
        const int h = (i / 4) % 2; \
        if (NR == 1 && h != 0) continue; \
        const bool okr = (NR > 1 && h) ? okb : oka; \
        const int dg = (NR > 1 && h) ? dgb : dga; \
        float e = INK_MASKED; \
        if (plain) { \
            if (okr) e = Sc[i] * sc * tau[h]; \
        } else { \
            const int col = ki + (i / 8) * 16 + fn + (i % 4); \
            const int dist = dg - col; \
            const bool ok = okr && col < (SEG_END) && dist >= 0 && (WINDOW == 0 || dist < WINDOW); \
            if (ok) { \
                float b_val = 0.0f; \
                if (dist < R) MSV_REL_BIAS(h, dist, b_val); \
                e = (Sc[i] * sc + b_val) * tau[h]; \
            } \
        } \
        Sc[i] = e; \
        mx_[h] = metal::max(mx_[h], e); \
    } \
    MSV_SOFTMAX_PH_OC()

// 1. Cached keys [kbeg, min(kend, SC))
const int c_end = metal::min(kend, SC);
if (kbeg < c_end) {
    MSV_LOAD_REL();
    const device T* kp[8] = {(const device T*)k0, (const device T*)k1, (const device T*)k2, (const device T*)k3, (const device T*)k4, (const device T*)k5, (const device T*)k6, (const device T*)k7};
    const device T* vp[8] = {(const device T*)v0, (const device T*)v1, (const device T*)v2, (const device T*)v3, (const device T*)v4, (const device T*)v5, (const device T*)v6, (const device T*)v7};
    const device T* k_base = kp[zl] + size_t(kvh) * size_t(k_h_s);
    const device T* v_base = vp[zl] + size_t(kvh) * size_t(k_h_s);
    for (int ki = kbeg; ki < c_end; ki += BK) {
        const bool full = (ki + BK <= c_end);
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        {
            dtensor tK((device T*)(k_base + size_t(ki) * size_t(k_row_s)), ext(D, full ? BK : (c_end - ki)), strides{1, k_row_s});
            if (full) { auto ks = tK.template slice<D, BK>(0, 0); qk.run(Qc, ks, Sc); }
            else { auto ks = tK.slice(0, 0); qk.run(Qc, ks, Sc); }
        }

        MSV_CACHED_SOFTMAX(c_end, true);

        {
            dtensor tV((device T*)(v_base + size_t(ki) * size_t(k_row_s)), ext(D, full ? BK : (c_end - ki)), strides{1, k_row_s});
            if (full) { auto vs = tV.template slice<D, BK>(0, 0); pv.run(Pc, vs, Oc); }
            else { auto vs = tV.slice(0, 0); pv.run(Pc, vs, Oc); }
        }
    }
}
#undef MSV_CACHED_SOFTMAX

// 2. Own verify keys [max(kbeg, SC), kend) (at most 16 keys: one NAX tile)
const int o_beg = metal::max(kbeg, SC);
if (o_beg < kend) {
    MSV_LOAD_REL();
    const int n_own = S - SC;
    const device T* kb_own_base = (const device T*)kb + size_t(kvh) * size_t(LT) * D + size_t(row_in) * D;
    const device T* vb_own_base = (const device T*)vb + size_t(kvh) * size_t(LT) * D + size_t(row_in) * D;
    dtensor tKb((device T*)kb_own_base, ext(D, n_own), strides{1, D});
    dtensor tVb((device T*)vb_own_base, ext(D, n_own), strides{1, D});
    for (int ki = o_beg; ki < kend; ki += BK) {
        const int off = ki - SC;
        auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
        { auto ks = tKb.slice(0, off); qk.run(Qc, ks, Sc); }

        float mx_[2] = {m[0], m[1]}, f[2] = {1.0f, 1.0f}, sum[2] = {0.0f, 0.0f};
#pragma clang loop unroll(full)
        for (int i = 0; i < BK / 2; ++i) {
            const int h = (i / 4) % 2;
            if (NR == 1 && h != 0) continue;
            const bool okr = (NR > 1 && h) ? okb : oka;
            const int dg = (NR > 1 && h) ? dgb : dga;
            const int dtree = (NR > 1 && h) ? db : da;
            const uint mtree = (NR > 1 && h) ? mb : ma;
            const int col = ki + (i / 8) * 16 + fn + (i % 4);
            int dist;
            bool anc = true;
            if constexpr (TREE) {
                const int kc = col - SC;
                const int kdepth = (kc >= 0 && kc < L) ? TMETA[(row_in + kc) * 2] : kc;
                anc = (kc >= 0 && kc < L) && (((mtree >> kc) & 1u) != 0u);
                dist = dtree - kdepth;
            } else {
                dist = dg - col;
            }
            const bool ok = okr && col < kend && anc && dist >= 0 && (WINDOW == 0 || dist < WINDOW);
            float e = INK_MASKED;
            if (ok) {
                float b_val = 0.0f;
                if (dist < R) MSV_REL_BIAS(h, dist, b_val);
                e = (Sc[i] * sc + b_val) * tau[h];
            }
            Sc[i] = e;
            mx_[h] = metal::max(mx_[h], e);
        }
        MSV_SOFTMAX_PH_OC();
        { auto vs = tVb.slice(0, off); pv.run(Pc, vs, Oc); }
    }
}
#undef MSV_SOFTMAX_PH_OC
#undef MSV_REL_BIAS
#undef MSV_LOAD_REL

if constexpr (DIRECT) {
    const float inv0 = ink_inv_den(den[0]);
    const float inv1 = ink_inv_den(den[1]);
    const float inv[2] = {inv0, inv1};
    using gtensor = metal::tensor<device float, ext, metal::tensor_inline>;
    gtensor tG((device float*)GATE + size_t(row_in) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    auto Gc = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, float>();
    if (NR > 1 && L == 16) Gc.load(tG.template slice<D, 16>(0, 0)); else Gc.load(tG.slice(0, 0));
    auto Oh = pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<pct_t>, vslice_t, T>();
#pragma clang loop unroll(full)
    for (int i = 0; i < D / 2; ++i) {
        const int h = (i / 4) % 2;
        if (NR == 1 && h != 0) {
            Oh[i] = T(0);
            continue;
        }
        Oh[i] = T(float(T(Oc[i] * inv[h])) * Gc[i]);
    }
    dtensor tO((device T*)OUT + size_t(row_out) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    if (NR > 1 && L == 16) { auto os = tO.template slice<D, 16>(0, 0); Oh.store(os); }
    else { auto os = tO.slice(0, 0); Oh.store(os); }
} else {
    using ptensor = metal::tensor<device float, ext, metal::tensor_inline>;
    ptensor tP(PART + (size_t(split) * LT + row_out) * HQ * D + head * D, ext(D, L), strides{1, HQ * D});
    if (NR > 1 && L == 16) { auto ps = tP.template slice<D, 16>(0, 0); Oc.store(ps); }
    else { auto ps = tP.slice(0, 0); Oc.store(ps); }
    if (fn == 0) {
        if (oka) {
            const size_t at = (size_t(split) * LT + row_out + ra) * HQ + head;
            ML[at * 2] = m[0];
            ML[at * 2 + 1] = den[0];
        }
        if constexpr (NR > 1) {
            if (okb) {
                const size_t at = (size_t(split) * LT + row_out + rb) * HQ + head;
                ML[at * 2] = m[1];
                ML[at * 2 + 1] = den[1];
            }
        }
    }
}
