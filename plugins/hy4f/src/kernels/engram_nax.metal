// y = x @ w^T for the Engram's joined projection at 2 ..= 6 rows with TF32 on (`Opts.gemv`,
// src/engram/fused.zig): x f32 [M, K] (lda K), w bf16 [N, K] as stored (MLX's `linear` reads w^T: transpose_b, ldb K),
// y f32 [M, N] (ldd N). MLX's regular NAX GEMM (the served path's kernel for these shapes, matmul.cpp
// `steel_matmul_regular_axpby_nax`) with the weight read as stored: each bf16 widened to the f32 MLX's f32 copy holds,
// in the fragment load (engram_nax_header.metal `gemm_loop`'s TB), so every tensor op sees the values it sees under MLX.
// copied_from: MLX mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h@c69303b0 `gemm` (MIT). Edits:
// a custom kernel's body (A, B, D are x, w, y); the function constants and GEMMParams as template ints (no batch, no
// C source: MLX's `linear` adds its bias in a separate op); B bf16; FAULT (the tests' planted defect; 0 served).
// Template ints: M, N, K; BM, BN, BK, WM, WN (MLX's choice for the device, `fused.naxPlan`); SWZ (its swizzle_log);
// TILES_M, TILES_N; ALIGN_M, ALIGN_N, ALIGN_K; FAULT. Threadgroups (32, WN, WM), grid as MLX's dispatch.
using namespace mlx::steel;
constexpr int BMc = BM;
constexpr int BNc = BN;
constexpr int BKc = BK;
constexpr int WMc = WM;
constexpr int WNc = WN;
constexpr bool align_M = ALIGN_M != 0;
constexpr bool align_N = ALIGN_N != 0;
constexpr bool align_K = ALIGN_K != 0;
const uint3 tid = threadgroup_position_in_grid;
const uint simd_group_id = simdgroup_index_in_threadgroup;
// Find block
const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
const int tid_x = (tid.x) >> SWZ;
// Exit early if out of bounds
if (TILES_N <= tid_x || TILES_M <= tid_y) {
    return;
}
const device float* A = x;
const device bfloat16_t* B = w;
device float* D = y;
// Prepare threadgroup memory
threadgroup_barrier(mem_flags::mem_none);
// Find block in A, B, C
const int c_row = tid_y * BMc;
const int c_col = tid_x * BNc;
const size_t c_row_long = size_t(c_row);
const size_t c_col_long = size_t(c_col);
A += c_row_long * K;
B += c_col_long * K;
D += c_row_long * N + c_col_long;
constexpr short SM = BMc / WMc;
constexpr short SN = BNc / WNc;
constexpr short SK = 32;
constexpr short TM = SM / 16;
constexpr short TN = SN / 16;
const short tm = SM * (simd_group_id / WNc);
const short tn = SN * (simd_group_id % WNc);
const int sgp_sm_int = align_M ? int(SM) : min(int(SM), M - (c_row + tm));
const short sgp_sm = short(sgp_sm_int);
const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);
const int sgp_sn_int = align_N ? int(SN) : min(int(SN), N - (c_col + tn));
const short sgp_sn = short(sgp_sn_int);
const bool is_unaligned_sn = align_N ? false : (sgp_sn != SN);
A += tm * K;
B += tn * K;
D += tm * N + tn;
NAXTile<float, TM, TN> Dtile;
dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
        dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
            if (FAULT == 1) {
                // FAULT 1 (another K order): the two halves of K accumulated apart, then added
                constexpr int KH = K / 2;
                Dtile = gemm_loop<float, bfloat16_t, SM, SN, SK, BKc, false, true, kAlignedM.value, kAlignedN.value, (KH % BKc) == 0, float>(
                    A, B, K, K, KH, KH / BKc, sgp_sm, sgp_sn);
                NAXTile<float, TM, TN> D2 = gemm_loop<float, bfloat16_t, SM, SN, SK, BKc, false, true, kAlignedM.value, kAlignedN.value, ((K - KH) % BKc) == 0, float>(
                    A + KH, B + KH, K, K, K - KH, (K - KH) / BKc, sgp_sm, sgp_sn);
                const_for_loop<0, TM, 1>([&](auto mm) {
                    const_for_loop<0, TN, 1>([&](auto nn) {
                        thread auto& d1 = Dtile.template frag_at<mm, nn>();
                        thread auto& d2 = D2.template frag_at<mm, nn>();
                        STEEL_PRAGMA_UNROLL
                        for (short i = 0; i < NAXTile<float, TM, TN>::kElemsPerFrag; i++) d1[i] += d2[i];
                    });
                });
            } else {
                Dtile = gemm_loop<float, bfloat16_t, SM, SN, SK, BKc, false, true, kAlignedM.value, kAlignedN.value, kAlignedK.value, float>(
                    A, B, K, K, K, K / BKc, sgp_sm, sgp_sn);
            }
            if ((kAlignedM.value || sgp_sm > 0) && (kAlignedN.value || sgp_sn > 0)) {
                if constexpr (kAlignedM && kAlignedN) {
                    Dtile.store(D, int(N));
                } else {
                    Dtile.store_safe(D, int(N), short2(sgp_sn, sgp_sm));
                }
            }
        });
    });
});
