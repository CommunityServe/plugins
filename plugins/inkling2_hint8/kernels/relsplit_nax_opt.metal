// Inkling 2, 2 to 16 rows on the NAX tensor unit: specialized variant of relsplit_nax.metal parameterized by
// NR (1 for L <= 8, 2 for 9 <= L <= 16), BK (32 or 64 when BITS == 0), and OV (0 or 1 for decode ring overlay).
#ifndef OV
#define OV 0
#endif
// BITS == 0: dense KV caches, up to 4 lanes a launch (k0..k3, v0..v3; q0..q3 unread).
// BITS == 4 or 8: affine-quantized KV caches (group GS = 32/64/128, scales/biases ST), up to 2 lanes a launch
//   (k0..k1 = kq, k2..k3 = ks, v0..v1 = vq, v2..v3 = kb, q0..q1 = vs, q2..q3 = vb; 30 buffers <= 31), dequantizing
//   BK-row tiles in threadgroup memory while own verify keys (kb, vb) stay dense.
// grid (splits * 32 * G, HKV, here), threadgroup (32 * G, 1, 1): a threadgroup's G = HQ / HKV SIMD groups walk the same
// K/V tiles of one KV head of lane z, the lane's rows L of the stacked projections.
// q [1, LI, HQ, D] (T), kb, vb [1, HKV, LI, D] (T, unread when SC == S), rel [1, LI, HQ, DREL] (T, clipped relative
// states), rproj [R, DREL] (RPT, contiguous transposed rel_proj), sinks [1, LI, HQ] (T), GATE [LI * HQ * D] f32 (sigmoid),
// sizes = { per lane (4): L (0 = no lane), S, first, SC, offset, row_in, row_out, 0; then kps, log_n_floor, LT, scale_bits, log_alpha_bits }.
// DIRECT == 0: PART [splits, LT, HQ, D] f32, ML [splits, LT, HQ, 2] f32: a split past a lane's keys joins at weight 0.
// DIRECT == 1 (splits == 1): OUT [1, LT, HQ * D] (T), normalised and gated in place.
using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using dtensor = metal::tensor<device T, ext, metal::tensor_inline>;
using ttensor = metal::tensor<threadgroup T, ext, metal::tensor_inline>;
static_assert(NR == 1 || NR == 2, "NR");
static_assert(BK == 32 || BK == 64, "BK");
constexpr float LOG2E = 1.4426950408889634f;
constexpr int G = HQ / HKV;
constexpr int W8 = D / 8;
constexpr int NT = 32 * G;
const int zl = int(threadgroup_position_in_grid.z);
const int L = sizes[zl * 8];
if (L == 0) return;
const int S = sizes[zl * 8 + 1];
const int first = sizes[zl * 8 + 2];
const int SC_kv = sizes[zl * 8 + 3];
const int ov_len = (OV != 0 && BITS == 0 && zl == 0) ? sizes[7] : 0;
const int ov_sub = (OV != 0 && BITS == 0 && zl == 0) ? sizes[15] : 0;
const int SC = SC_kv + ov_len;
const int offset = sizes[zl * 8 + 4];
const int row_in = sizes[zl * 8 + 5];
const int row_out = sizes[zl * 8 + 6];
const int kps = sizes[32];
const int log_n_floor = sizes[33];
const int LT = sizes[34];
const int split = int(threadgroup_position_in_grid.x);
const int kvh = int(threadgroup_position_in_grid.y);
const int tid = int(thread_position_in_threadgroup.x);
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int head = kvh * G + int(sg);
const short fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const short fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const float sc = as_type<float>(sizes[35]) * LOG2E;
const float log_alpha = as_type<float>(sizes[36]);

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
        m[0] = float(sinks[(row_in + ra) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E;
        den[0] = 1.0f;
    }
    if constexpr (NR > 1) {
        if (okb) {
            m[1] = float(sinks[(row_in + rb) * sinks_strides[1] + head * sinks_strides[2]]) * LOG2E;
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

// Separate K/V staging tiles (16 KB at D=128 when BITS > 0; eliminated when BITS == 0) keep barriers at 2 per tile.
threadgroup vec<T, 8> Ks_v[BITS > 0 ? BK * W8 : 1];
threadgroup vec<T, 8> Vs_v[BITS > 0 ? BK * W8 : 1];

#define MSV_DEQUANT_KV(DST, QH, SH, BH) \
    for (int e = tid; e < BK * W8; e += NT) { \
        const int r = e / W8; \
        const int c8 = e % W8; \
        const int row_idx = ki + r; \
        vec<T, 8> out = vec<T, 8>(T(0)); \
        if (row_idx < c_end) { \
            const int g = (c8 * 8) / GS; \
            const float sc_v = float((SH)[size_t(row_idx) * sstep + g]); \
            const float bi_v = float((BH)[size_t(row_idx) * sstep + g]); \
            if constexpr (BITS == 8) { \
                const size_t base = size_t(row_idx) * qstep + c8 * 2; \
                const uchar4 b0 = as_type<uchar4>((QH)[base]); \
                const uchar4 b1 = as_type<uchar4>((QH)[base + 1]); \
                out[0] = T(fma(float(b0.x), sc_v, bi_v)); \
                out[1] = T(fma(float(b0.y), sc_v, bi_v)); \
                out[2] = T(fma(float(b0.z), sc_v, bi_v)); \
                out[3] = T(fma(float(b0.w), sc_v, bi_v)); \
                out[4] = T(fma(float(b1.x), sc_v, bi_v)); \
                out[5] = T(fma(float(b1.y), sc_v, bi_v)); \
                out[6] = T(fma(float(b1.z), sc_v, bi_v)); \
                out[7] = T(fma(float(b1.w), sc_v, bi_v)); \
            } else { \
                const uint w = (QH)[size_t(row_idx) * qstep + c8]; \
                out[0] = T(fma(float((w      ) & 0xFu), sc_v, bi_v)); \
                out[1] = T(fma(float((w >>  4) & 0xFu), sc_v, bi_v)); \
                out[2] = T(fma(float((w >>  8) & 0xFu), sc_v, bi_v)); \
                out[3] = T(fma(float((w >> 12) & 0xFu), sc_v, bi_v)); \
                out[4] = T(fma(float((w >> 16) & 0xFu), sc_v, bi_v)); \
                out[5] = T(fma(float((w >> 20) & 0xFu), sc_v, bi_v)); \
                out[6] = T(fma(float((w >> 24) & 0xFu), sc_v, bi_v)); \
                out[7] = T(fma(float((w >> 28) & 0xFu), sc_v, bi_v)); \
            } \
        } \
        (DST)[e] = out; \
    }

#define MSV_SOFTMAX_PH_OC() \
    bool need_scale = false; \
    _Pragma("clang loop unroll(full)") \
    for (int r = 0; r < NR; r++) { \
        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 1)); \
        mx_[r] = metal::max(mx_[r], simd_shuffle_xor(mx_[r], 8)); \
        if (mx_[r] > m[r]) need_scale = true; \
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
    if (simd_any(need_scale)) { \
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < D / 2; ++i) { \
            const int h = (i / 4) % 2; \
            if (NR == 1 && h != 0) continue; \
            Oc[i] *= f[h]; \
        } \
    } \
    auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Ph)

#define MSV_CACHED_SOFTMAX(SEG_END, ALLOW_PLAIN) \
    const bool plain = (ALLOW_PLAIN) && WINDOW == 0 && full && (ki + BK - 1 <= (S - L) - R); \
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

// 1. Cached keys [kbeg, min(kend, SC_kv))
const int c_end = metal::min(kend, SC_kv);
if (kbeg < c_end) {
    MSV_LOAD_REL();
    if constexpr (BITS == 0) {
        const device T* kp[4] = {(const device T*)k0, (const device T*)k1, (const device T*)k2, (const device T*)k3};
        const device T* vp[4] = {(const device T*)v0, (const device T*)v1, (const device T*)v2, (const device T*)v3};
        const int64_t k_head[4] = {k0_strides[1], k1_strides[1], k2_strides[1], k3_strides[1]};
        const int64_t k_row[4] = {k0_strides[2], k1_strides[2], k2_strides[2], k3_strides[2]};
        const device T* k_base = kp[zl] + size_t(kvh) * size_t(k_head[zl]);
        const device T* v_base = vp[zl] + size_t(kvh) * size_t(k_head[zl]);
        const int k_row_s = int(k_row[zl]);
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
    } else {
        const device uint* kqp[2] = {(const device uint*)k0, (const device uint*)k1};
        const device ST* ksp[2] = {(const device ST*)k2, (const device ST*)k3};
        const device ST* kbp[2] = {(const device ST*)v2, (const device ST*)v3};
        const device uint* vqp[2] = {(const device uint*)v0, (const device uint*)v1};
        const device ST* vsp[2] = {(const device ST*)q0, (const device ST*)q1};
        const device ST* vbp[2] = {(const device ST*)q2, (const device ST*)q3};
        const int64_t kq_head[2] = {k0_strides[1], k1_strides[1]};
        const int64_t kq_row[2] = {k0_strides[2], k1_strides[2]};
        const int64_t ks_head[2] = {k2_strides[1], k3_strides[1]};
        const int64_t ks_row[2] = {k2_strides[2], k3_strides[2]};
        const device uint* kqh = kqp[zl] + size_t(kvh) * kq_head[zl];
        const device ST* ksh = ksp[zl] + size_t(kvh) * ks_head[zl];
        const device ST* kbh = kbp[zl] + size_t(kvh) * ks_head[zl];
        const device uint* vqh = vqp[zl] + size_t(kvh) * kq_head[zl];
        const device ST* vsh = vsp[zl] + size_t(kvh) * ks_head[zl];
        const device ST* vbh = vbp[zl] + size_t(kvh) * ks_head[zl];
        const int64_t qstep = kq_row[zl];
        const int64_t sstep = ks_row[zl];
        for (int ki = kbeg; ki < c_end; ki += BK) {
            const bool full = (ki + BK <= c_end);
            auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
            MSV_DEQUANT_KV(Ks_v, kqh, ksh, kbh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ttensor tKs((threadgroup T*)Ks_v, ext(D, BK));
            auto ks = tKs.template slice<D, BK>(0, 0);
            qk.run(Qc, ks, Sc);

            MSV_CACHED_SOFTMAX(c_end, true);

            MSV_DEQUANT_KV(Vs_v, vqh, vsh, vbh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ttensor tVs((threadgroup T*)Vs_v, ext(D, BK));
            auto vs = tVs.template slice<D, BK>(0, 0);
            pv.run(Pc, vs, Oc);
        }
    }
}
if constexpr (OV != 0 && BITS == 0) {
    const int ov_beg = metal::max(kbeg, SC_kv);
    const int ov_end = metal::min(kend, SC);
    if (ov_beg < ov_end) {
        MSV_LOAD_REL();
        const device T* ov_kb = (const device T*)k1 + size_t(ov_sub) * size_t(k1_strides[0]) + size_t(kvh) * size_t(k1_strides[1]);
        const device T* ov_vb = (const device T*)v1 + size_t(ov_sub) * size_t(v1_strides[0]) + size_t(kvh) * size_t(v1_strides[1]);
        const int k1_row_s = int(k1_strides[2]);
        const int v1_row_s = int(v1_strides[2]);
        for (int ki = ov_beg; ki < ov_end; ki += BK) {
            const bool full = (ki + BK <= ov_end);
            const int off = ki - SC_kv;
            auto Sc = qk.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); i++) Sc[i] = 0;
            {
                dtensor tK_ov((device T*)(ov_kb + size_t(off) * size_t(k1_row_s)), ext(D, full ? BK : (ov_end - ki)), strides{1, k1_row_s});
                if (full) { auto ks = tK_ov.template slice<D, BK>(0, 0); qk.run(Qc, ks, Sc); }
                else { auto ks = tK_ov.slice(0, 0); qk.run(Qc, ks, Sc); }
            }

            MSV_CACHED_SOFTMAX(ov_end, false);

            {
                dtensor tV_ov((device T*)(ov_vb + size_t(off) * size_t(v1_row_s)), ext(D, full ? BK : (ov_end - ki)), strides{1, v1_row_s});
                if (full) { auto vs = tV_ov.template slice<D, BK>(0, 0); pv.run(Pc, vs, Oc); }
                else { auto vs = tV_ov.slice(0, 0); pv.run(Pc, vs, Oc); }
            }
        }
    }
}
#undef MSV_CACHED_SOFTMAX
#undef MSV_DEQUANT_KV

// 2. Own verify keys [max(kbeg, SC), kend) (at most 16 keys: one NAX tile)
const int o_beg = metal::max(kbeg, SC);
if (o_beg < kend) {
    MSV_LOAD_REL();
    const int n_own = S - SC;
    dtensor tKb((device T*)kb + kvh * kb_strides[1] + size_t(row_in) * kb_strides[2], ext(D, n_own), strides{1, int(kb_strides[2])});
    dtensor tVb((device T*)vb + kvh * kb_strides[1] + size_t(row_in) * kb_strides[2], ext(D, n_own), strides{1, int(kb_strides[2])});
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
    const float inv[2] = {ink_inv_den(den[0]), (NR > 1) ? ink_inv_den(den[1]) : 0.0f};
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
