// Inkling 2, narrow NAX MoE (BM=16, BN=64, BK=32, NSG=4): sorted-tile matrix multiply over
// routeSortWithTiles/tileScan's (row_start, expert, rows, 0) tiles using Metal 4 `mpp::tensor_ops::matmul2d`.
// Supports NVFP4 (FMT 0), MXFP4 (FMT 1), MXFP8 (FMT 2), affine (FMT 3), and HINT8 row-scaled int8 (FMT 4).
// grid (max_tiles * 128, ceil(N / 64), 1), threadgroup (128, 1, 1): 4 SIMD groups (WN=4, each 16x16x32).

constexpr int BN = 64;
constexpr int BK = 32;
constexpr int NSG = 4;
constexpr int NT = 32 * NSG;
constexpr int LDA = BK + 8;
constexpr int LDB = BK + 8;
constexpr int OUT_STRIDE = BN + 4;

static_assert(BM == 16, "moe_nax_narrow requires BM == 16");
static_assert(K % BK == 0, "moe_nax_narrow requires K % 32 == 0");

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

// 6400B holds As[16*40]*T (1280B) + Bs[64*40]*T (5120B) during K-loop, then out_s[16*68]*float (4352B) in epilogue.
threadgroup uchar smem[6400] __attribute__((aligned(16)));
threadgroup T* As = (threadgroup T*)smem;
threadgroup T* Bs = (threadgroup T*)(smem + BM * LDA * sizeof(T));
threadgroup float ws_tile[BN];

const uint r_load = tid >> 1;
const uint col_load = (tid & 1u) * 16u;
const uint src_r = (r_load < rows) ? (USE_RMAP ? RMAP[row0 + r_load] : (row0 + r_load)) : 0u;
const device T* x_row = X + size_t(src_r) * K;
const uint SSTR = (GS > 0) ? (uint(K) / uint(GS)) : 0u;
const size_t w_row_idx = size_t(expert) * N + size_t(n0) + size_t(r_load);
const uint WSTR_U32 = (FMT == 2) ? (K / 4) : (K / 8);
const uint WSTR_B = K * BITS / 8;
const device uint* w_row = (const device uint*)W + w_row_idx * WSTR_U32;
const device uchar* s_row = (const device uchar*)WS + w_row_idx * SSTR;
const device uchar* a_row = (const device uchar*)W + w_row_idx * WSTR_B;
const device int8_t* i8_row = (const device int8_t*)W + w_row_idx * K;
const device S* sa_row = (const device S*)WS + w_row_idx * SSTR;
const device S* ba_row = (const device S*)WB + w_row_idx * SSTR;

if constexpr (FMT == 4) {
    if (tid < uint(BN)) {
        ws_tile[tid] = (n0 + int(tid) < N) ? ((const device float*)WS)[size_t(expert) * N + size_t(n0) + tid] : 0.0f;
    }
}

constexpr auto desc_mm = matmul2d_descriptor(16, 16, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_mm, metal::execution_simdgroup> mm_op;
ttensor tA(As, ext(BK, BM), strides{1, LDA});
ttensor tB(Bs, ext(BK, BN), strides{1, LDB});
auto Oc = mm_op.template get_destination_cooperative_tensor<decltype(tA.template slice<BK, 16>(0, 0)), decltype(tB.template slice<BK, 16>(0, 0)), float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); ++i) Oc[i] = 0.0f;

for (uint k0 = 0; k0 < uint(K); k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_load < uint(BM)) {
        threadgroup vec<T, 4>* adst4 = (threadgroup vec<T, 4>*)(As + r_load * LDA + col_load);
        if (r_load < rows) {
            const device vec<T, 4>* xp = (const device vec<T, 4>*)(x_row + k0 + col_load);
            adst4[0] = xp[0];
            adst4[1] = xp[1];
            adst4[2] = xp[2];
            adst4[3] = xp[3];
        } else {
            adst4[0] = vec<T, 4>(0);
            adst4[1] = vec<T, 4>(0);
            adst4[2] = vec<T, 4>(0);
            adst4[3] = vec<T, 4>(0);
        }
    }
    {
        threadgroup vec<T, 4>* bdst4 = (threadgroup vec<T, 4>*)(Bs + r_load * LDB + col_load);
        if (n0 + int(r_load) < N) {
            if constexpr (FMT == 4) {
                float4 f0, f1, f2, f3;
                msv_ink2_decode16_i8_f4(i8_row, k0 + col_load, f0, f1, f2, f3);
                bdst4[0] = vec<T, 4>(f0);
                bdst4[1] = vec<T, 4>(f1);
                bdst4[2] = vec<T, 4>(f2);
                bdst4[3] = vec<T, 4>(f3);
            } else {
                const uint c16 = (k0 + col_load) >> 4;
                half4 w0, w1, w2, w3;
                float sc;
                if constexpr (FMT == 3) {
                    float bi;
                    msv_ink2_decode16_affine_v4<S, BITS, GS>(a_row, sa_row, ba_row, c16, w0, w1, w2, w3, sc, bi);
                    bdst4[0] = vec<T, 4>(float4(w0) * sc + bi);
                    bdst4[1] = vec<T, 4>(float4(w1) * sc + bi);
                    bdst4[2] = vec<T, 4>(float4(w2) * sc + bi);
                    bdst4[3] = vec<T, 4>(float4(w3) * sc + bi);
                } else {
                    msv_ink2_decode16_v4(FMT, w_row, s_row, c16, w0, w1, w2, w3, sc);
                    bdst4[0] = vec<T, 4>(float4(w0) * sc);
                    bdst4[1] = vec<T, 4>(float4(w1) * sc);
                    bdst4[2] = vec<T, 4>(float4(w2) * sc);
                    bdst4[3] = vec<T, 4>(float4(w3) * sc);
                }
            }
        } else {
            bdst4[0] = vec<T, 4>(0);
            bdst4[1] = vec<T, 4>(0);
            bdst4[2] = vec<T, 4>(0);
            bdst4[3] = vec<T, 4>(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_tile = tA.template slice<BK, 16>(0, 0);
    auto b_tile = tB.template slice<BK, 16>(0, int(sg) * 16);
    mm_op.run(a_tile, b_tile, Oc);
}

threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup float* out_s = (threadgroup float*)smem;
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    const auto id = Oc.get_multidimensional_index(i);
    out_s[int(id[1]) * OUT_STRIDE + int(sg) * 16 + int(id[0])] = Oc[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float esc = SCALED ? SC[expert] : 1.0f;
if constexpr (SWIGLU) {
    const uint n_pairs = rows * uint(BN / 2);
    for (uint e = tid; e < n_pairs; e += NT) {
        const uint r = e / uint(BN / 2);
        const uint cp = e % uint(BN / 2);
        const int col_g = int(cp * 2u);
        if (n0 + col_g >= N) continue;
        float gv = out_s[r * OUT_STRIDE + uint(col_g)];
        float uv = out_s[r * OUT_STRIDE + uint(col_g + 1)];
        if constexpr (FMT == 4) {
            gv *= ws_tile[col_g];
            uv *= ws_tile[col_g + 1];
        }
        const float g = float(T(gv)) * esc;
        const float u = float(T(uv)) * esc;
        const float capped = (precise::tanh(g * PR[0]) * PR[1]) * (precise::tanh(u * PR[2]) * PR[3]);
        const size_t yrow = size_t(row0 + r);
        Y[yrow * size_t(N / 2) + size_t((n0 + col_g) / 2)] = T(capped / (1.0f + precise::exp(-g)));
    }
} else {
    const uint n_elems = rows * uint(BN);
    for (uint e = tid; e < n_elems; e += NT) {
        const uint r = e / uint(BN);
        const uint c = e % uint(BN);
        if (n0 + int(c) >= N) continue;
        float v = out_s[r * OUT_STRIDE + c];
        if constexpr (FMT == 4) v *= ws_tile[c];
        const size_t yrow = size_t(row0 + r);
        Y[yrow * size_t(N) + size_t(n0 + int(c))] = T(v);
    }
}
