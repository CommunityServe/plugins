// The indexed core's gathered-row GEMMs at 2 ..= 8 verify rows (`Model.verify_gemm`, TF32 on: src/vattn.zig
// `gatherScores` and `gatherPv`): MLX's regular NAX GEMM (the served path's kernel for these batched shapes, matmul.cpp
// `steel_matmul_regular_axpby_nax`, has_batch false: the batch strides by tid.z) with B read from the gathered cache
// rows in place (gather_nax_header.metal `gemm_loop_gather`): batch b's B row r is keys[idx[b W + r]], the row MLX's
// path reads from its `take` copy. So every tensor op sees the values it sees under MLX.
// - Scores (TRANS_B 1): y[b] = a[b] (NM x NK, lda LDA, batch stride SA) times B[b]^T, B[b] the W gathered rows (NN = W,
//   NK = the key width), as model.gatherCore's `matmul(qn, rows^T)`.
// - PV (TRANS_B 0): y[b] = a[b] (NM x NK, NK = W) times B[b], B[b]'s rows the W gathered rows' first NN columns, as its
//   `matmul(probs, rows[.., :lat])`.
// copied_from: MLX mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h@c69303b0 `gemm` (MIT) by way of
// plugins/hy4f/src/kernels/engram_nax.metal and kvb_nax.metal (`Model.kvb_mix`). Edits: a custom kernel's body (a, keys, idx, y); the
// function constants and GEMMParams as template ints (no C source: use_out_source false); B gathered (above).
// Template ints: NM, NN, NK; LDA, SA (a's row and batch strides); BM, BN, BK, WM, WN (MLX's choice for the device,
// kvb_mix.zig `naxShape`), SWZ (its swizzle_log), TILES_M, TILES_N, ALIGN_M, ALIGN_N, ALIGN_K; TRANS_B; LDK (a key row's
// values); W (gathered rows a batch); FAULT (tests only: 1 K summed in two halves then added, an order change only; 2
// every gathered row index one lower, clamped at 0). Threadgroups (32, WN, WM), grid (TILES_N << SWZ, ceil(TILES_M / 2^SWZ), batch).
using namespace mlx::steel;
constexpr int BMc = BM;
constexpr int BNc = BN;
constexpr int BKc = BK;
constexpr int WMc = WM;
constexpr int WNc = WN;
constexpr bool align_M = ALIGN_M != 0;
constexpr bool align_N = ALIGN_N != 0;
constexpr bool align_K = ALIGN_K != 0;
constexpr bool trans_b = TRANS_B != 0;
const uint3 tid = threadgroup_position_in_grid;
const uint simd_group_id = simdgroup_index_in_threadgroup;
// Find block
const int tid_y = ((tid.y) << SWZ) + ((tid.x) & ((1 << SWZ) - 1));
const int tid_x = (tid.x) >> SWZ;
// Exit early if out of bounds
if (TILES_N <= tid_x || TILES_M <= tid_y) {
    return;
}
// Adjust for batch (has_batch false: the batch strides)
const device float* A = a + size_t(SA) * size_t(tid.z);
device float* D = y + size_t(NM) * size_t(NN) * size_t(tid.z);
const device int* R = idx + size_t(W) * size_t(tid.z);
constexpr int RS = FAULT == 2 ? 1 : 0;
// Prepare threadgroup memory
threadgroup_barrier(mem_flags::mem_none);
// Find block in A, B, C
const int c_row = tid_y * BMc;
const int c_col = tid_x * BNc;
const size_t c_row_long = size_t(c_row);
const size_t c_col_long = size_t(c_col);
A += c_row_long * LDA;
D += c_row_long * NN + c_col_long;
constexpr short SM = BMc / WMc;
constexpr short SN = BNc / WNc;
constexpr short SK = 32;
constexpr short TM = SM / 16;
constexpr short TN = SN / 16;
const short tm = SM * (simd_group_id / WNc);
const short tn = SN * (simd_group_id % WNc);
const int sgp_sm_int = align_M ? int(SM) : min(int(SM), NM - (c_row + tm));
const short sgp_sm = short(sgp_sm_int);
const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);
const int sgp_sn_int = align_N ? int(SN) : min(int(SN), NN - (c_col + tn));
const short sgp_sn = short(sgp_sn_int);
const bool is_unaligned_sn = align_N ? false : (sgp_sn != SN);
A += tm * LDA;
D += tm * NN + tn;
// B's position: MLX's `B += transpose_b ? c_col * ldb : c_col` and `B += transpose_b ? tn * ldb : tn`
const int brow0 = trans_b ? c_col + tn : 0;
const int bcol0 = trans_b ? 0 : c_col + tn;
NAXTile<float, TM, TN> Dtile;
dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
        dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
            if (FAULT == 1) {
                // FAULT 1 (another K order): the two halves of K accumulated apart, then added
                constexpr int KH = NK / 2;
                Dtile = gemm_loop_gather<SM, SN, SK, BKc, trans_b, kAlignedM.value, kAlignedN.value, (KH % BKc) == 0, LDK, RS, float>(
                    A, keys, R, brow0, bcol0, LDA, KH, KH / BKc, sgp_sm, sgp_sn);
                NAXTile<float, TM, TN> D2 = gemm_loop_gather<SM, SN, SK, BKc, trans_b, kAlignedM.value, kAlignedN.value, ((NK - KH) % BKc) == 0, LDK, RS, float>(
                    A + KH, keys, R, trans_b ? brow0 : brow0 + KH, trans_b ? bcol0 + KH : bcol0, LDA, NK - KH, (NK - KH) / BKc, sgp_sm, sgp_sn);
                const_for_loop<0, TM, 1>([&](auto mm) {
                    const_for_loop<0, TN, 1>([&](auto nn) {
                        thread auto& d1 = Dtile.template frag_at<mm, nn>();
                        thread auto& d2 = D2.template frag_at<mm, nn>();
                        STEEL_PRAGMA_UNROLL
                        for (short i = 0; i < NAXTile<float, TM, TN>::kElemsPerFrag; i++) d1[i] += d2[i];
                    });
                });
            } else {
                Dtile = gemm_loop_gather<SM, SN, SK, BKc, trans_b, kAlignedM.value, kAlignedN.value, kAlignedK.value, LDK, RS, float>(
                    A, keys, R, brow0, bcol0, LDA, NK, NK / BKc, sgp_sm, sgp_sn);
            }
            if ((kAlignedM.value || sgp_sm > 0) && (kAlignedN.value || sgp_sn > 0)) {
                if constexpr (kAlignedM && kAlignedN) {
                    Dtile.store(D, int(NN));
                } else {
                    Dtile.store_safe(D, int(NN), short2(sgp_sn, sgp_sm));
                }
            }
        });
    });
});
