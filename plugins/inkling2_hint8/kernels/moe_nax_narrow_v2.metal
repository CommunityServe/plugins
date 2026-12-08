// Inkling 2, narrow NAX MoE v2 (BM=16, BN=64|128, BK=32|64, PP=0|1, NSG=4, OPT_H4_LUT, optional UNSORT):
// grid (max_tiles * 128, ceil(N / BN), 1), threadgroup (128, 1, 1): 4 SIMD groups (each 16 x (BN/4) x BK).
// Header stack: mpp_tensor_ops.metal + v3_header (e4m3_lut_header).
#ifndef UNSORT
#define UNSORT 0
#endif

constexpr int NSG = 4;
constexpr int NT = 32 * NSG;
constexpr int BN_SG = BN / 4;
constexpr int KCHUNKS = BK / 16;
constexpr int LDA = BK + PAD;
constexpr int LDB = BK + PAD;
constexpr int OUT_STRIDE = BN + 4;
constexpr int NBUF = (PP != 0) ? 2 : 1;
constexpr int A_ELEMS = BM * LDA;
constexpr int B_ELEMS = BN * LDB;
constexpr int STAGE_ELEMS = (A_ELEMS + B_ELEMS) * NBUF;
constexpr int STAGE_BYTES = STAGE_ELEMS * int(sizeof(T));
constexpr int OUT_BYTES = BM * OUT_STRIDE * 4;
constexpr int UNSORT_EXTRA = (UNSORT != 0) ? (BM * 4) : 0;
constexpr int EPILOGUE_BYTES = OUT_BYTES + UNSORT_EXTRA;
constexpr int SMEM_BYTES = (STAGE_BYTES > EPILOGUE_BYTES) ? STAGE_BYTES : EPILOGUE_BYTES;

static_assert(BM == 16, "moe_nax_narrow_v2 requires BM == 16");
static_assert(BN == 64 || BN == 128, "moe_nax_narrow_v2 requires BN == 64 or 128");
static_assert(BK == 32 || BK == 64, "moe_nax_narrow_v2 requires BK == 32 or 64");
static_assert(PAD == 4 || PAD == 8, "moe_nax_narrow_v2 requires PAD == 4 or 8");
static_assert((BN * KCHUNKS) % NT == 0, "moe_nax_narrow_v2 expects BN*KCHUNKS % NT == 0");
static_assert(K % BK == 0, "moe_nax_narrow_v2 requires K % BK == 0");
static_assert(SMEM_BYTES <= 32768, "moe_nax_narrow_v2 smem exceeds 32KB");
static_assert(UNSORT == 0 || SWIGLU == 0, "moe_nax_narrow_v2 UNSORT requires SWIGLU == 0");

using ext = metal::dextents<int32_t, 2>;
using strides = metal::array<int32_t, 2>;
using ttensor = metal::tensor<threadgroup T, ext, metal::tensor_inline>;

const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint t_idx = threadgroup_position_in_grid.x;
const uint n_blk = threadgroup_position_in_grid.y;
if (t_idx >= tile_count[0]) return;

const uint4 desc = *((const device uint4*)tiles + t_idx);
const uint row0 = desc.x;
const uint expert = desc.y;
const uint rows = desc.z;
const int n0 = int(n_blk) * BN;

threadgroup uchar smem[SMEM_BYTES] __attribute__((aligned(16)));
threadgroup float ws_tile[(FMT == 4) ? BN : 1];
if constexpr (FMT == 4) {
    if (tid < uint(BN)) {
        ws_tile[tid] = (n0 + int(tid) < N) ? ((const device float*)WS)[size_t(expert) * N + size_t(n0) + tid] : 0.0f;
    }
}

const uint SSTR = (GS > 0) ? (uint(K) / uint(GS)) : 0u;
const uint WSTR_U32 = (FMT == 2) ? (K / 4) : (K / 8);
const uint WSTR_B = K * BITS / 8;

constexpr uint TOTAL_A = uint(BM * KCHUNKS);
const bool a_active = (tid < TOTAL_A);
const uint a_row = tid / uint(KCHUNKS);
const uint a_kc = (tid % uint(KCHUNKS)) * 16u;
const bool a_valid = a_active && (a_row < rows);
#if UNSORT == 0
const uint a_src_r = a_valid ? (USE_RMAP ? RMAP[row0 + a_row] : (row0 + a_row)) : 0u;
#else
const uint a_src_r = a_valid ? (row0 + a_row) : 0u;
#endif
const device T* a_xrow = X + size_t(a_src_r) * K + a_kc;
const uint a_dst_off = a_row * LDA + a_kc;

constexpr bool FAST64_FP4 = (FMT == 0 && GS == 16 && BITS == 4 && BN == 64 && BK == 64);
const uint b64_row = tid >> 1;
const uint b64_kc = (tid & 1u) * 32u;
const bool b64_valid = FAST64_FP4 && (n0 + int(b64_row) < N);
const size_t b64_widx = b64_valid ? (size_t(expert) * N + size_t(n0) + size_t(b64_row)) : 0u;
const device uint* b64_wrow = (const device uint*)W + b64_widx * WSTR_U32;
const device uchar* b64_srow = (const device uchar*)WS + b64_widx * SSTR;
const uint b64_dst_off = b64_row * LDB + b64_kc;

constexpr uint B_ITERS = FAST64_FP4 ? 1u : (uint(BN * KCHUNKS) / uint(NT));
bool b_valid[B_ITERS];
uint b_dst_off[B_ITERS];
uint b_kc[B_ITERS];
const device uint* b_wrow[B_ITERS];
const device uchar* b_srow[B_ITERS];
const device uchar* b_arow[B_ITERS];
const device S* b_sarow[B_ITERS];
const device S* b_barow[B_ITERS];
const device int8_t* b_i8row[B_ITERS];
if constexpr (!FAST64_FP4) {
#pragma clang loop unroll(full)
    for (uint _bi = 0u; _bi < B_ITERS; ++_bi) {
        const uint _b_blk = tid + _bi * NT;
        const uint _brow = _b_blk / uint(KCHUNKS);
        const uint _kc = (_b_blk % uint(KCHUNKS)) * 16u;
        b_valid[_bi] = (n0 + int(_brow) < N);
        b_dst_off[_bi] = _brow * LDB + _kc;
        b_kc[_bi] = _kc;
        const size_t _w_idx = b_valid[_bi] ? (size_t(expert) * N + size_t(n0) + size_t(_brow)) : 0u;
        b_wrow[_bi] = (const device uint*)W + _w_idx * WSTR_U32;
        b_srow[_bi] = (const device uchar*)WS + _w_idx * SSTR;
        b_arow[_bi] = (const device uchar*)W + _w_idx * WSTR_B;
        b_sarow[_bi] = (const device S*)WS + _w_idx * SSTR;
        b_barow[_bi] = (const device S*)WB + _w_idx * SSTR;
        b_i8row[_bi] = (const device int8_t*)W + _w_idx * K;
    }
}

#define V2_STAGE_K(STAGE_IDX, K0_VAL) do { \
    threadgroup T* _As = (threadgroup T*)smem + size_t(STAGE_IDX) * size_t(A_ELEMS + B_ELEMS); \
    threadgroup T* _Bs = _As + A_ELEMS; \
    if (a_active) { \
        if constexpr (sizeof(T) == 2) { \
            threadgroup uint2* _adst2 = (threadgroup uint2*)(_As + a_dst_off); \
            if (a_valid) { \
                const device uint4* _xp = (const device uint4*)(a_xrow + (K0_VAL)); \
                const uint4 _x0 = _xp[0]; \
                const uint4 _x1 = _xp[1]; \
                _adst2[0] = _x0.xy; \
                _adst2[1] = _x0.zw; \
                _adst2[2] = _x1.xy; \
                _adst2[3] = _x1.zw; \
            } else { \
                _adst2[0] = uint2(0); \
                _adst2[1] = uint2(0); \
                _adst2[2] = uint2(0); \
                _adst2[3] = uint2(0); \
            } \
        } else { \
            threadgroup vec<T, 4>* _adst4 = (threadgroup vec<T, 4>*)(_As + a_dst_off); \
            if (a_valid) { \
                const device vec<T, 4>* _xp = (const device vec<T, 4>*)(a_xrow + (K0_VAL)); \
                _adst4[0] = _xp[0]; \
                _adst4[1] = _xp[1]; \
                _adst4[2] = _xp[2]; \
                _adst4[3] = _xp[3]; \
            } else { \
                _adst4[0] = vec<T, 4>(0); \
                _adst4[1] = vec<T, 4>(0); \
                _adst4[2] = vec<T, 4>(0); \
                _adst4[3] = vec<T, 4>(0); \
            } \
        } \
    } \
    if constexpr (FAST64_FP4) { \
        threadgroup vec<T, 4>* _bdst4 = (threadgroup vec<T, 4>*)(_Bs + b64_dst_off); \
        if (b64_valid) { \
            const uint _c32 = ((K0_VAL) + b64_kc) >> 5; \
            const uint4 _q4 = ((const device uint4*)b64_wrow)[_c32]; \
            const ushort _s2 = ((const device ushort*)b64_srow)[_c32]; \
            half4 _w0, _w1, _w2, _w3; \
            MSV_INK2_DECODE16_FP4_H4_RAW(_q4.xy, _w0, _w1, _w2, _w3); \
            const float _sc0 = E4M3_LUT[uint(_s2 & 0xFFu)] * 4194304.0f; \
            _bdst4[0] = vec<T, 4>(float4(_w0) * _sc0); \
            _bdst4[1] = vec<T, 4>(float4(_w1) * _sc0); \
            _bdst4[2] = vec<T, 4>(float4(_w2) * _sc0); \
            _bdst4[3] = vec<T, 4>(float4(_w3) * _sc0); \
            MSV_INK2_DECODE16_FP4_H4_RAW(_q4.zw, _w0, _w1, _w2, _w3); \
            const float _sc1 = E4M3_LUT[uint(_s2 >> 8)] * 4194304.0f; \
            _bdst4[4] = vec<T, 4>(float4(_w0) * _sc1); \
            _bdst4[5] = vec<T, 4>(float4(_w1) * _sc1); \
            _bdst4[6] = vec<T, 4>(float4(_w2) * _sc1); \
            _bdst4[7] = vec<T, 4>(float4(_w3) * _sc1); \
        } else { \
            _bdst4[0] = vec<T, 4>(0); \
            _bdst4[1] = vec<T, 4>(0); \
            _bdst4[2] = vec<T, 4>(0); \
            _bdst4[3] = vec<T, 4>(0); \
            _bdst4[4] = vec<T, 4>(0); \
            _bdst4[5] = vec<T, 4>(0); \
            _bdst4[6] = vec<T, 4>(0); \
            _bdst4[7] = vec<T, 4>(0); \
        } \
    } else { \
        _Pragma("clang loop unroll(full)") \
        for (uint _bi = 0u; _bi < B_ITERS; ++_bi) { \
            threadgroup vec<T, 4>* _bdst4 = (threadgroup vec<T, 4>*)(_Bs + b_dst_off[_bi]); \
            if (b_valid[_bi]) { \
                const uint _kcol = (K0_VAL) + b_kc[_bi]; \
                if constexpr (FMT == 4) { \
                    float4 _f0, _f1, _f2, _f3; \
                    msv_ink2_decode16_i8_f4(b_i8row[_bi], _kcol, _f0, _f1, _f2, _f3); \
                    _bdst4[0] = vec<T, 4>(_f0); \
                    _bdst4[1] = vec<T, 4>(_f1); \
                    _bdst4[2] = vec<T, 4>(_f2); \
                    _bdst4[3] = vec<T, 4>(_f3); \
                } else if constexpr (FMT == 0 && GS == 16 && BITS == 4) { \
                    const uint _c16 = _kcol >> 4; \
                    const uint2 _q2 = ((const device uint2*)b_wrow[_bi])[_c16]; \
                    half4 _w0, _w1, _w2, _w3; \
                    float _sc; \
                    MSV_INK2_DECODE16_FP4_H4_LUT(_q2, b_srow[_bi][_c16], _w0, _w1, _w2, _w3, _sc); \
                    _sc *= 4194304.0f; \
                    _bdst4[0] = vec<T, 4>(float4(_w0) * _sc); \
                    _bdst4[1] = vec<T, 4>(float4(_w1) * _sc); \
                    _bdst4[2] = vec<T, 4>(float4(_w2) * _sc); \
                    _bdst4[3] = vec<T, 4>(float4(_w3) * _sc); \
                } else { \
                    const uint _c16 = _kcol >> 4; \
                    half4 _w0, _w1, _w2, _w3; \
                    float _sc; \
                    if constexpr (FMT == 3) { \
                        float _bi_v; \
                        msv_ink2_decode16_affine_v4<S, BITS, GS>(b_arow[_bi], b_sarow[_bi], b_barow[_bi], _c16, _w0, _w1, _w2, _w3, _sc, _bi_v); \
                        _bdst4[0] = vec<T, 4>(float4(_w0) * _sc + _bi_v); \
                        _bdst4[1] = vec<T, 4>(float4(_w1) * _sc + _bi_v); \
                        _bdst4[2] = vec<T, 4>(float4(_w2) * _sc + _bi_v); \
                        _bdst4[3] = vec<T, 4>(float4(_w3) * _sc + _bi_v); \
                    } else { \
                        msv_ink2_decode16_v4(FMT, b_wrow[_bi], b_srow[_bi], _c16, _w0, _w1, _w2, _w3, _sc); \
                        _bdst4[0] = vec<T, 4>(float4(_w0) * _sc); \
                        _bdst4[1] = vec<T, 4>(float4(_w1) * _sc); \
                        _bdst4[2] = vec<T, 4>(float4(_w2) * _sc); \
                        _bdst4[3] = vec<T, 4>(float4(_w3) * _sc); \
                    } \
                } \
            } else { \
                _bdst4[0] = vec<T, 4>(0); \
                _bdst4[1] = vec<T, 4>(0); \
                _bdst4[2] = vec<T, 4>(0); \
                _bdst4[3] = vec<T, 4>(0); \
            } \
        } \
    } \
} while (0)

constexpr auto desc_mm = matmul2d_descriptor(16, BN_SG, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_mm, metal::execution_simdgroup> mm_op;

threadgroup T* As0 = (threadgroup T*)smem;
threadgroup T* Bs0 = As0 + A_ELEMS;
ttensor tA0(As0, ext(BK, BM), strides{1, LDA});
ttensor tB0(Bs0, ext(BK, BN), strides{1, LDB});
auto Oc = mm_op.template get_destination_cooperative_tensor<decltype(tA0.template slice<BK, 16>(0, 0)), decltype(tB0.template slice<BK, BN_SG>(0, 0)), float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); ++i) Oc[i] = 0.0f;

if constexpr (PP != 0) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    V2_STAGE_K(0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0u;
    for (uint k0 = 0u; k0 < uint(K); k0 += uint(BK), buf ^= 1u) {
        threadgroup T* As_c = (threadgroup T*)smem + size_t(buf) * size_t(A_ELEMS + B_ELEMS);
        threadgroup T* Bs_c = As_c + A_ELEMS;
        ttensor tAc(As_c, ext(BK, BM), strides{1, LDA});
        ttensor tBc(Bs_c, ext(BK, BN), strides{1, LDB});
        auto a_tile = tAc.template slice<BK, 16>(0, 0);
        auto b_tile = tBc.template slice<BK, BN_SG>(0, int(sg) * BN_SG);
        mm_op.run(a_tile, b_tile, Oc);
        const uint nk = k0 + uint(BK);
        if (nk < uint(K)) {
            V2_STAGE_K(buf ^ 1u, nk);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
} else {
    for (uint k0 = 0u; k0 < uint(K); k0 += uint(BK)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        V2_STAGE_K(0, k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a_tile = tA0.template slice<BK, 16>(0, 0);
        auto b_tile = tB0.template slice<BK, BN_SG>(0, int(sg) * BN_SG);
        mm_op.run(a_tile, b_tile, Oc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#undef V2_STAGE_K

threadgroup float* out_s = (threadgroup float*)smem;
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    const auto id = Oc.get_multidimensional_index(i);
    out_s[int(id[1]) * OUT_STRIDE + int(sg) * BN_SG + int(id[0])] = Oc[i];
}
#if UNSORT != 0
threadgroup uint* tg_orig = (threadgroup uint*)(smem + OUT_BYTES);
if (tid < rows) tg_orig[tid] = ORIG[row0 + tid];
#endif
threadgroup_barrier(mem_flags::mem_threadgroup);

const float esc = SCALED ? SC[expert] : 1.0f;
if constexpr (SWIGLU) {
    const uint n_pair2 = rows * uint(BN / 4);
    const bool n_full = (n0 + BN <= N);
    for (uint e = tid; e < n_pair2; e += NT) {
        const uint r = e / uint(BN / 4);
        const uint cp2 = e % uint(BN / 4);
        const int col0 = int(cp2 * 4u);
        if (!n_full && n0 + col0 >= N) continue;
        const size_t yrow = size_t(row0 + r);
        const size_t out_off = yrow * size_t(N / 2) + size_t((n0 + col0) / 2);
        if (n_full || n0 + col0 + 3 < N) {
            float g0 = out_s[r * OUT_STRIDE + uint(col0 + 0)];
            float u0 = out_s[r * OUT_STRIDE + uint(col0 + 1)];
            float g1 = out_s[r * OUT_STRIDE + uint(col0 + 2)];
            float u1 = out_s[r * OUT_STRIDE + uint(col0 + 3)];
            if constexpr (FMT == 4) {
                g0 *= ws_tile[col0 + 0];
                u0 *= ws_tile[col0 + 1];
                g1 *= ws_tile[col0 + 2];
                u1 *= ws_tile[col0 + 3];
            }
            const float gf0 = float(T(g0)) * esc;
            const float uf0 = float(T(u0)) * esc;
            const float gf1 = float(T(g1)) * esc;
            const float uf1 = float(T(u1)) * esc;
            const float c0 = (precise::tanh(gf0 * PR[0]) * PR[1]) * (precise::tanh(uf0 * PR[2]) * PR[3]);
            const float c1 = (precise::tanh(gf1 * PR[0]) * PR[1]) * (precise::tanh(uf1 * PR[2]) * PR[3]);
            const vec<T, 2> v2(T(c0 / (1.0f + precise::exp(-gf0))), T(c1 / (1.0f + precise::exp(-gf1))));
            *(device vec<T, 2>*)(Y + out_off) = v2;
        } else {
            float g0 = out_s[r * OUT_STRIDE + uint(col0 + 0)];
            float u0 = out_s[r * OUT_STRIDE + uint(col0 + 1)];
            if constexpr (FMT == 4) {
                g0 *= ws_tile[col0 + 0];
                u0 *= ws_tile[col0 + 1];
            }
            const float gf0 = float(T(g0)) * esc;
            const float uf0 = float(T(u0)) * esc;
            const float c0 = (precise::tanh(gf0 * PR[0]) * PR[1]) * (precise::tanh(uf0 * PR[2]) * PR[3]);
            Y[out_off] = T(c0 / (1.0f + precise::exp(-gf0)));
        }
    }
} else {
    const uint n_vec4 = rows * uint(BN / 4);
    const bool n_full = (n0 + BN <= N);
    for (uint e = tid; e < n_vec4; e += NT) {
        const uint r = e / uint(BN / 4);
        const uint cq = e % uint(BN / 4);
        const int col0 = int(cq * 4u);
        if (!n_full && n0 + col0 >= N) continue;
#if UNSORT != 0
        const size_t yrow = size_t(tg_orig[r]);
#else
        const size_t yrow = size_t(row0 + r);
#endif
        const size_t out_off = yrow * size_t(N) + size_t(n0 + col0);
        const threadgroup float* src_f = out_s + r * OUT_STRIDE + uint(col0);
        if (n_full || n0 + col0 + 3 < N) {
            float4 v4(src_f[0], src_f[1], src_f[2], src_f[3]);
            if constexpr (FMT == 4) {
                v4 *= float4(ws_tile[col0 + 0], ws_tile[col0 + 1], ws_tile[col0 + 2], ws_tile[col0 + 3]);
            }
            *(device vec<T, 4>*)(Y + out_off) = vec<T, 4>(v4);
        } else {
            for (int k = 0; k < 4; ++k) {
                if (n0 + col0 + k < N) {
                    float v = src_f[k];
                    if constexpr (FMT == 4) v *= ws_tile[col0 + k];
                    Y[out_off + size_t(k)] = T(v);
                }
            }
        }
    }
}
