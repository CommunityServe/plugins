// @qs_write_inputs: none
// SPDX-License-Identifier: Apache-2.0
// Shape-optimized INT8 NAX MXFP4 routed MoE grouped GEMM for Apple10 (M5 Ultra):
//   - BM=128, BN=64, BK=64, BKP=80, FB=256, NSG=8 (8x16 rows x 1x64 cols), 16x64x32 int8xint8->int32 NAX.
//   - SMEM = 10.5 KiB (2-3 TG/core occupancy), 40% fewer expert weight reads vs BM=64, register-only FP4 decode.
//   - PAIR=1: fused gate+up (32 gate + 32 up interleaved in 16-row bands) + clamped SwiGLU + routing weight.
//   - PAIR=0: down projection with token-order scatter (`scat_store`) writing disjoint [tok * KR + j] slots.

#if defined(I8_MXFP4_QUANT_BODY)
// Vectorized 16-lane-per-256-block symmetric int8 quantizer: 16 bf16 loads -> 1x 16-byte uint4 store.
// Threadgroup (16, 8, 1) = 128 threads = 8 rows x 16 lanes; 2 rows share each 32-lane simdgroup cleanly.
const int M = x_shape[0];
const int K = x_shape[1];
const int blk = int(threadgroup_position_in_grid.x);
const int lane16 = int(thread_position_in_threadgroup.x);
const int row = int(threadgroup_position_in_grid.y) * 8 + int(thread_position_in_threadgroup.y);
const int r_safe = min(row, M - 1);

const device bfloat16_t* xr = x + size_t(r_safe) * size_t(K) + size_t(blk) * 256 + size_t(lane16) * 16;
// Coalesced 16-byte uint4 loads (2x uint4 = 16 bf16) instead of 4x 8-byte loads.
const uint4 w01 = *(const device uint4*)(xr + 0);
const uint4 w23 = *(const device uint4*)(xr + 8);
const float4 f0 = float4(as_type<float>(w01.x << 16), as_type<float>(w01.x & 0xffff0000u),
                         as_type<float>(w01.y << 16), as_type<float>(w01.y & 0xffff0000u));
const float4 f1 = float4(as_type<float>(w01.z << 16), as_type<float>(w01.z & 0xffff0000u),
                         as_type<float>(w01.w << 16), as_type<float>(w01.w & 0xffff0000u));
const float4 f2 = float4(as_type<float>(w23.x << 16), as_type<float>(w23.x & 0xffff0000u),
                         as_type<float>(w23.y << 16), as_type<float>(w23.y & 0xffff0000u));
const float4 f3 = float4(as_type<float>(w23.z << 16), as_type<float>(w23.z & 0xffff0000u),
                         as_type<float>(w23.w << 16), as_type<float>(w23.w & 0xffff0000u));
const float4 a01 = metal::max(metal::abs(f0), metal::abs(f1));
const float4 a23 = metal::max(metal::abs(f2), metal::abs(f3));
const float4 am = metal::max(a01, a23);
float amax = metal::max(metal::max(am.x, am.y), metal::max(am.z, am.w));
amax = metal::max(amax, simd_shuffle_xor(amax, 8));
amax = metal::max(amax, simd_shuffle_xor(amax, 4));
amax = metal::max(amax, simd_shuffle_xor(amax, 2));
amax = metal::max(amax, simd_shuffle_xor(amax, 1));
if (row < M) {
  const float sc = metal::max(amax / 127.0f, 1e-20f);
  const float inv = 1.0f / sc;
  const char4 c0 = char4(int4(metal::clamp(metal::rint(f0 * inv), -127.0f, 127.0f)));
  const char4 c1 = char4(int4(metal::clamp(metal::rint(f1 * inv), -127.0f, 127.0f)));
  const char4 c2 = char4(int4(metal::clamp(metal::rint(f2 * inv), -127.0f, 127.0f)));
  const char4 c3 = char4(int4(metal::clamp(metal::rint(f3 * inv), -127.0f, 127.0f)));
  *(device uint4*)(xq + size_t(row) * size_t(K) + size_t(blk) * 256 + size_t(lane16) * 16) =
      uint4(as_type<uint>(c0), as_type<uint>(c1), as_type<uint>(c2), as_type<uint>(c3));
  if (lane16 == 0) {
    xs[size_t(blk) * size_t(M) + size_t(row)] = sc;
  }
}

#elif defined(I8_MXFP4_GATHER_BODY)
// Coalesced uint4 gather of quantized int8 activations + b256 scales into sorted routed order for TENSOR_A=2.
const uint dst_row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint src_row = rmap[dst_row];
const uint P = rmap_shape[0];
const uint M_x = xq_shape[0];
constexpr uint NQ4 = KD / 16;
const device uint4* src = (const device uint4*)(xq + size_t(src_row) * size_t(KD));
device uint4* dst = (device uint4*)(xq_s + size_t(dst_row) * size_t(KD));
for (uint i = tid; i < NQ4; i += 256u) {
  dst[i] = src[i];
}
constexpr uint NB = KD / 256;
if (tid < NB) {
  xs_s[size_t(tid) * size_t(P) + size_t(dst_row)] = xs[size_t(tid) * size_t(M_x) + size_t(src_row)];
}

#elif defined(I8_MXFP4_TENSOR_A_BODY)
// Cooperative execution_simdgroups<8> hardware matmul2d(128, 64, 128) with direct device tensor tA + SMEM tensor tB.
// Eliminates 16 scalar uint xq loads + ct_a packing + 4x 16x64x32 NAX calls per BK=128 (-16 regs, 1x hardware 128x64x128).
// Template ints: NW, KD, PAIR, ESC, KR, TILE_X.
constexpr int BM = 128, BN = 64, BK = 128, BKP = 144, FB = 256;
constexpr int KS = KD / BK;
constexpr int HALF_N = NW / 2;
static_assert(KD % FB == 0 && NW % BN == 0, "invalid TENSOR_A tile geometry");

constexpr int N_BLOCKS = NW / BN;
uint tile;
uint n_blk;
if constexpr (TILE_X == 2) {
  const uint gx = threadgroup_position_in_grid.x;
  const uint band = gx / (4u * uint(N_BLOCKS));
  const uint rem = gx - band * (4u * uint(N_BLOCKS));
  tile = band * 4u + (rem & 3u);
  n_blk = rem >> 2;
} else if constexpr (TILE_X == 1) {
  tile = threadgroup_position_in_grid.x;
  n_blk = threadgroup_position_in_grid.y;
} else {
  tile = threadgroup_position_in_grid.y;
  n_blk = threadgroup_position_in_grid.x;
}
if (tile >= tcount[0]) return;

const uint4 desc = ((const device uint4*)tiles)[tile];
const int row_start = int(desc.x);
const uint expert = desc.y;
const int tile_rows = int(desc.z);
if (tile_rows <= 0) return;
const int n0 = int(n_blk) * BN;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32u + lane;

threadgroup int8_t Ws[2 * BN * BKP] __attribute__((aligned(16)));
threadgroup float Ss[2 * BN] __attribute__((aligned(16)));
threadgroup float Sx[2][BM] __attribute__((aligned(16)));

// Weight loader: 64 weight rows x 4 quarters (32 int8 weights/thread per BK=128 via uint4).
// For PAIR=1, interleave adjacent (gate_c, up_c) pairs so MPP's 4-col thread runs hold 2 complete (gate, up) pairs.
const int w_r = int(tid >> 2);
const int w_q = int(tid & 3u);
const size_t bank_row = PAIR
    ? (size_t(expert) * size_t(NW) + size_t((w_r & 1) * HALF_N) + size_t(n0 / 2 + (w_r >> 1)))
    : (size_t(expert) * size_t(NW) + size_t(n0 + w_r));
const device uint4* w_row_u4 = (const device uint4*)(w + bank_row * size_t(KD / 8)) + size_t(w_q);
const device uint8_t* s_row_u8 = wscales + bank_row * size_t(KD / 32);
const int M_x = xq_shape[0];
const int sx_r = row_start + min(int(tid), tile_rows - 1);

// Prologue: load first weight tile, weight scales, and activation scales.
uint4 raw32 = w_row_u4[0];
uint8_t cur_me = 0, cur_eg0 = 0, cur_eg1 = 0;
float cur_ws = 0.0f;
i8_mxfp4_fetch_sb_bk128(s_row_u8, 0, w_q, cur_me, cur_ws, cur_eg0, cur_eg1);
i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, 0, raw32, cur_me, cur_eg0);
if (w_q == 0) Ss[w_r] = cur_ws;
if (tid < uint(BM)) Sx[0][tid] = float(xs[size_t(sx_r)]) * 0.0625f;
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
    BM, BN, BK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroups<8>> mm;
using a_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
using b_extents = extents<int, BK, BN>;
using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
a_tensor tA0((device int8_t*)xq + size_t(row_start) * size_t(KD), dextents<int32_t, 2>(BK, tile_rows), array<int32_t, 2>({1, KD}));
b_tensor tB0(Ws, b_extents(), array<int, 2>({1, BKP}));
auto ct_c = mm.template get_destination_cooperative_tensor<a_tensor, b_tensor, int32_t>();
constexpr short CAP = 32;
float acc[CAP];
#pragma clang loop unroll(full)
for (short i = 0; i < CAP; ++i) {
  if (ct_c.is_valid_element(i)) ct_c[i] = 0;
  acc[i] = 0.0f;
}

uint8_t next_me = cur_me, next_eg0 = cur_eg0, next_eg1 = cur_eg1;
float next_ws = cur_ws;
float next_sx = 0.0f;

for (int kb = 0; kb < KS; ++kb) {
  const int nkb = kb + 1;
  const bool more = nkb < KS;
  const bool new_fb = more && ((nkb & 1) == 0);
  if (more) {
    raw32 = w_row_u4[size_t(nkb) * 4u];
    if (new_fb) {
      i8_mxfp4_fetch_sb_bk128(s_row_u8, nkb >> 1, w_q, next_me, next_ws, next_eg0, next_eg1);
      if (tid < uint(BM)) next_sx = float(xs[size_t(nkb >> 1) * size_t(M_x) + size_t(sx_r)]) * 0.0625f;
    }
  }
  a_tensor tA((device int8_t*)xq + size_t(row_start) * size_t(KD) + size_t(kb) * BK, dextents<int32_t, 2>(BK, tile_rows), array<int32_t, 2>({1, KD}));
  b_tensor tB(Ws + (kb & 1) * (BN * BKP), b_extents(), array<int, 2>({1, BKP}));
  mm.run(tA, tB, ct_c);
  if ((kb & 1) == 1) {
    const int gi = (kb >> 1) & 1;
    const threadgroup float* sw = Ss + gi * BN;
    const threadgroup float* sx = Sx[gi];
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
      if (ct_c.is_valid_element(i)) {
        const auto ids = ct_c.get_multidimensional_index(i);
        acc[i] = metal::fma(float(ct_c[i]), sx[int(ids[1])] * sw[int(ids[0])], acc[i]);
        ct_c[i] = 0;
      }
    }
  }
  if (more) {
    if (new_fb) {
      cur_me = next_me;
      cur_ws = next_ws;
      cur_eg0 = next_eg0;
      cur_eg1 = next_eg1;
      const int nfb = (nkb >> 1) & 1;
      if (w_q == 0) Ss[nfb * BN + w_r] = cur_ws;
      if (tid < uint(BM)) Sx[nfb][tid] = next_sx;
    }
    i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, nkb & 1, raw32, cur_me, (nkb & 1) ? cur_eg1 : cur_eg0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if constexpr (PAIR != 0) {
  if (int(tid) < tile_rows) Sx[0][tid] = rw[row_start + int(tid)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float lim = lim_arr[0];
  bfloat16_t gs = bfloat16_t(1.0f);
  bfloat16_t us = bfloat16_t(1.0f);
  if constexpr ((ESC & 1) != 0) gs = gsc[expert];
  if constexpr ((ESC & 2) != 0) us = usc[expert];
  const int out_col_base = n0 / 2;
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i += 2) {
    if (ct_c.is_valid_element(i) && ct_c.is_valid_element(i + 1)) {
      const auto ids = ct_c.get_multidimensional_index(i);
      const int lc = int(ids[0]);
      const int lr = int(ids[1]);
      if (lr < tile_rows) {
        bfloat16_t g = bfloat16_t(acc[i]);
        bfloat16_t u = bfloat16_t(acc[i + 1]);
        if constexpr ((ESC & 1) != 0) g = bfloat16_t(g * gs);
        if constexpr ((ESC & 2) != 0) u = bfloat16_t(u * us);
        float gf = float(g);
        float uf = float(u);
        if (lim > 0.0f) {
          gf = metal::min(gf, lim);
          uf = metal::clamp(uf, -lim, lim);
        }
        const float h = metal::precise::exp(-0.5f * metal::abs(gf));
        const float q = h * h;
        const float uw = uf * Sx[0][lr];
        y[size_t(row_start + lr) * size_t(HALF_N) + size_t(out_col_base + (lc >> 1))] =
            bfloat16_t(gf < 0.0f ? (gf * h) * uw * h / (1.0f + q) : gf * uw / (1.0f + q));
      }
    }
  }
} else {
  threadgroup uint* dst_slot = (threadgroup uint*)Sx[0];
  if (int(tid) < tile_rows) {
    const uint tok = uint(rmap[row_start + int(tid)]);
    uint j = 0;
#pragma clang loop unroll(full)
    for (int k_i = 0; k_i < KR; k_i++) {
      if (ridx[tok * uint(KR) + uint(k_i)] == expert) j = uint(k_i);
    }
    dst_slot[tid] = tok * uint(KR) + j;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; ++i) {
    if (ct_c.is_valid_element(i)) {
      const auto ids = ct_c.get_multidimensional_index(i);
      const int lc = int(ids[0]);
      const int lr = int(ids[1]);
      if (lr < tile_rows) {
        y[size_t(dst_slot[lr]) * size_t(NW) + size_t(n0 + lc)] = bfloat16_t(acc[i]);
      }
    }
  }
}

#else
// Template ints: NW, KD, PAIR, ESC, KR, TILE_X, BK128, BM256, BN128, BKP136, OVERLAP_LUT.
constexpr int BM = BM256 ? 256 : 128, BN = BN128 ? 128 : 64, BK = BK128 ? 128 : 64, BKP = BK128 ? (BKP136 ? 136 : 144) : 80, FB = 256;
constexpr int KS = KD / BK;
constexpr int ST_PER_BK = BK / 32;
constexpr int FB_MASK = (FB / BK) - 1;
constexpr int FB_SHIFT = BK128 ? 1 : 2;
constexpr int HALF_N = NW / 2;
static_assert(KD % FB == 0 && NW % BN == 0 && !(BN128 && (BM256 || BK128)), "invalid tile geometry");

constexpr int N_BLOCKS = NW / BN;
uint tile;
uint n_blk;
if constexpr (TILE_X == 3) {
  // 8-tile 2D L2/SLC swizzle: 2x longer expert weight runs while xq (2.3-5 MB) stays L2/SLC-resident.
  const uint gx = threadgroup_position_in_grid.x;
  const uint band = gx / (8u * uint(N_BLOCKS));
  const uint rem = gx - band * (8u * uint(N_BLOCKS));
  tile = band * 8u + (rem & 7u);
  n_blk = rem >> 3;
} else if constexpr (TILE_X == 2) {
  // 2D L2-resident swizzle: 4 consecutive tiles (3 MB xq fits 100% in L2 across all N_BLOCKS)
  // while keeping all tiles of an expert back-to-back for weight reuse!
  const uint gx = threadgroup_position_in_grid.x;
  const uint band = gx / (4u * uint(N_BLOCKS));
  const uint rem = gx - band * (4u * uint(N_BLOCKS));
  tile = band * 4u + (rem & 3u);
  n_blk = rem >> 2;
} else if constexpr (TILE_X == 1) {
  tile = threadgroup_position_in_grid.x;
  n_blk = threadgroup_position_in_grid.y;
} else {
  tile = threadgroup_position_in_grid.y;
  n_blk = threadgroup_position_in_grid.x;
}
if (tile >= tcount[0]) return;

const uint4 desc = ((const device uint4*)tiles)[tile];
const int row_start = int(desc.x);
const uint expert = desc.y;
const int tile_rows = int(desc.z);
if (tile_rows <= 0) return;
const int n0 = int(n_blk) * BN;

const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;

threadgroup int8_t Ws[2 * BN * BKP] __attribute__((aligned(16)));
#if defined(I8_MXFP4_IN_FB32)
threadgroup float Ss[2 * ST_PER_BK * BN] __attribute__((aligned(16)));
#else
threadgroup float Ss[2 * BN] __attribute__((aligned(16)));
#endif

// Loader thread mapping:
//   BM=128 (256 threads): 64 weight rows x 4 quarters (16 weights/thread BK=64, 32 weights/thread BK=128).
//   BM=256 (512 threads): 64 weight rows x 8 eighths  (8 weights/thread BK=64, 16 weights/thread BK=128 -> 2x faster decode!).
const int w_r = BM256 ? int(tid >> 3) : int(tid >> 2);
const int w_q = BM256 ? int(tid & 7) : int(tid & 3);
const int w_h = w_q >> 1;
const uint lane_base8 = lane & ~7u;
const size_t bank_row = PAIR
    ? (size_t(expert) * size_t(NW) + size_t(((w_r >> 4) & 1) * HALF_N) + size_t(n0 / 2 + (((w_r >> 5) << 4) | (w_r & 15))))
    : (size_t(expert) * size_t(NW) + size_t(n0 + w_r));
const device uint32_t* w_row_u32 = w + bank_row * size_t(KD / 8) + size_t(w_q * 2);
const device uint32_t* w_row_u32_bm256 = w + bank_row * size_t(KD / 8) + size_t(w_q);
const device uint2* w_row_u2_bm256 = (const device uint2*)(w + bank_row * size_t(KD / 8)) + size_t(w_q);
const device uint4* w_row_u4 = (const device uint4*)(w + bank_row * size_t(KD / 8)) + size_t(w_q);
const device uint8_t* s_row_u8 = wscales + bank_row * size_t(KD / 32);

// Compute mapping:
//   BN=64:  8x16 (BM=128) or 16x16 (BM=256) rows by 1x64 cols.
//   BN=128: 8x16 rows by 2x64 cols (NSG=16, adjacent SG pairs share xq rows in L1/L2).
const int sg_m = BN128 ? int(sgid >> 1) : int(sgid);
const int sg_n = BN128 ? int(sgid & 1) : 0;
const int col_off = 64 * sg_n;
const int n0_sg = n0 + col_off;
const int rs = 16 * sg_m;
const bool live = rs < tile_rows;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);

const int xa_loc = min(rs + int(fm), tile_rows - 1);
const int xb_loc = min(rs + int(fm) + 8, tile_rows - 1);
const uint xa = PAIR ? uint(rmap[row_start + xa_loc]) : uint(row_start + xa_loc);
const uint xb = PAIR ? uint(rmap[row_start + xb_loc]) : uint(row_start + xb_loc);
const int M_x = xq_shape[0];
const device int8_t* pa = xq + size_t(xa) * size_t(KD) + fn;
const device int8_t* pb = xq + size_t(xb) * size_t(KD) + fn;

// Prologue: load first weight tile & scales.
uint raw8 = 0u;
uint2 raw16 = uint2(0u);
uint4 raw32 = uint4(0u);
#if defined(I8_MXFP4_IN_FB32)
uint8_t next_eg_f32 = 0u;
if constexpr (BM256 != 0) {
  if constexpr (BK128 != 0) {
    raw16 = w_row_u2_bm256[0];
    i8_mxfp4_stash_w16_bk128(Ws, w_r, w_q, 0, raw16, 0, 0);
    if ((w_q & 1) == 0) Ss[(w_q >> 1) * BN + w_r] = i8_mxfp4_e8m0_ws(s_row_u8[w_q >> 1]);
  } else {
    raw8 = w_row_u32_bm256[0];
    i8_mxfp4_stash_w8(Ws, w_r, w_q, 0, raw8, 0, 0);
    if ((w_q & 3) == 0) Ss[(w_q >> 2) * BN + w_r] = i8_mxfp4_e8m0_ws(s_row_u8[w_q >> 2]);
  }
} else if constexpr (BK128 != 0) {
  raw32 = w_row_u4[0];
  i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, 0, raw32, 0, 0);
  Ss[w_q * BN + w_r] = i8_mxfp4_e8m0_ws(s_row_u8[w_q]);
} else {
  raw16 = *(const device uint2*)(w_row_u32);
  i8_mxfp4_stash_w16<BN>(Ws, w_r, w_q, 0, raw16, 0, 0);
  if ((w_q & 1) == 0) Ss[(w_q >> 1) * BN + w_r] = i8_mxfp4_e8m0_ws(s_row_u8[w_q >> 1]);
}
#else
uint8_t cur_me;
float cur_ws;
uchar4 cur_esub = uchar4(0);
uint8_t cur_eg0 = 0, cur_eg1 = 0, cur_eg_own = 0;
if constexpr (BM256 != 0) {
  i8_mxfp4_fetch_sb_bm256(s_row_u8, 0, w_q, cur_me, cur_ws, cur_eg_own);
  if constexpr (BK128 != 0) {
    raw16 = w_row_u2_bm256[0];
    const uint8_t eg = uint8_t(simd_shuffle(uint(cur_eg_own), lane_base8 | uint(w_q >> 1)));
    i8_mxfp4_stash_w16_bk128(Ws, w_r, w_q, 0, raw16, cur_me, eg);
  } else {
    raw8 = w_row_u32_bm256[0];
    const uint8_t eg = uint8_t(simd_shuffle(uint(cur_eg_own), lane_base8 | uint(w_q >> 2)));
    i8_mxfp4_stash_w8(Ws, w_r, w_q, 0, raw8, cur_me, eg);
  }
} else if constexpr (BK128 != 0) {
  raw32 = w_row_u4[0];
  i8_mxfp4_fetch_sb_bk128(s_row_u8, 0, w_q, cur_me, cur_ws, cur_eg0, cur_eg1);
  i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, 0, raw32, cur_me, cur_eg0);
} else {
  raw16 = *(const device uint2*)(w_row_u32);
  i8_mxfp4_fetch_sb(s_row_u8, 0, w_h, cur_me, cur_ws, cur_esub);
  i8_mxfp4_stash_w16<BN>(Ws, w_r, w_q, 0, raw16, cur_me, cur_esub.x);
}
if (w_q == 0) Ss[w_r] = cur_ws;
#endif

uint a_lo[2] = {0u, 0u}, a_hi[2] = {0u, 0u};
if (live) {
  a_lo[0] = *(const device uint*)(pa);
  a_hi[0] = *(const device uint*)(pa + 16);
  a_lo[1] = *(const device uint*)(pb);
  a_hi[1] = *(const device uint*)(pb + 16);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#if defined(I8_MXFP4_IN_FB32)
constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
#else
constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
#endif
mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, 64>;
using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
#if !defined(I8_MXFP4_IN_FB32)
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) ct_c[i] = 0;
#endif
float acc[32];
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) acc[i] = 0.0f;

#if !defined(I8_MXFP4_IN_FB32)
uint8_t next_me = cur_me;
float next_ws = cur_ws;
uchar4 next_esub = cur_esub;
uint8_t next_eg0 = cur_eg0, next_eg1 = cur_eg1, next_eg_own = cur_eg_own;
#endif

for (int kb = 0; kb < KS; kb++) {
  const bool more = kb + 1 < KS;
  const int nkb = kb + 1;
#if defined(I8_MXFP4_IN_FB32)
  if (more) {
    if constexpr (BM256 != 0) {
      if constexpr (BK128 != 0) {
        raw16 = w_row_u2_bm256[size_t(nkb) * 8u];
        if ((w_q & 1) == 0) next_eg_f32 = s_row_u8[size_t(nkb) * 4u + size_t(w_q >> 1)];
      } else {
        raw8 = w_row_u32_bm256[size_t(nkb) * 8u];
        if ((w_q & 3) == 0) next_eg_f32 = s_row_u8[size_t(nkb) * 2u + size_t(w_q >> 2)];
      }
    } else if constexpr (BK128 != 0) {
      raw32 = w_row_u4[size_t(nkb) * 4u];
      next_eg_f32 = s_row_u8[size_t(nkb) * 4u + size_t(w_q)];
    } else {
      raw16 = *(const device uint2*)(w_row_u32 + size_t(nkb) * 8);
      if ((w_q & 1) == 0) next_eg_f32 = s_row_u8[size_t(nkb) * 2u + size_t(w_q >> 1)];
    }
  }
#else
  const bool new_fb = more && ((nkb & FB_MASK) == 0);
  if (more) {
    if constexpr (BM256 != 0) {
      if constexpr (BK128 != 0) {
        raw16 = w_row_u2_bm256[size_t(nkb) * 8u];
      } else {
        raw8 = w_row_u32_bm256[size_t(nkb) * 8u];
      }
      if (new_fb) {
        i8_mxfp4_fetch_sb_bm256(s_row_u8, nkb >> FB_SHIFT, w_q, next_me, next_ws, next_eg_own);
      }
    } else if constexpr (BK128 != 0) {
      raw32 = w_row_u4[size_t(nkb) * 4u];
      if (new_fb) {
        i8_mxfp4_fetch_sb_bk128(s_row_u8, nkb >> FB_SHIFT, w_q, next_me, next_ws, next_eg0, next_eg1);
      }
    } else {
      raw16 = *(const device uint2*)(w_row_u32 + size_t(nkb) * 8);
      if (new_fb) {
        i8_mxfp4_fetch_sb(s_row_u8, nkb >> FB_SHIFT, w_h, next_me, next_ws, next_esub);
      }
    }
  }
#endif
#if !defined(I8_MXFP4_IN_FB32)
  constexpr bool do_overlap = (OVERLAP_LUT != 0) && (BK128 != 0) && (BM256 == 0) && (BN128 == 0);
  uint8_t st_me = cur_me;
  uint8_t st_eg = (nkb & 1) ? cur_eg1 : cur_eg0;
  const constant ushort* st_lut = nullptr;
  threadgroup ushort4* st_d4 = nullptr;
  if constexpr (do_overlap) {
    if (more) {
      if (new_fb) {
        st_me = next_me;
        st_eg = next_eg0;
        if (w_q == 0) Ss[((nkb >> FB_SHIFT) & 1) * BN + w_r] = next_ws;
      }
      const int st_diff = min(int(st_me) - int(st_eg), 7);
      st_lut = I8_E2M1_BYTE_LUT[st_diff];
      st_d4 = (threadgroup ushort4*)(Ws + (nkb & 1) * (BN * BKP) + w_r * BKP + w_q * 32);
    }
  }
#endif
  if (live) {
    threadgroup int8_t* wt = Ws + (kb & 1) * (BN * BKP) + col_off * BKP;
#pragma clang loop unroll(full)
    for (short st = 0; st < ST_PER_BK; st++) {
      const int k = kb * BK + 32 * int(st);
      const int kn = (k + 32 < KD) ? (k + 32) : k;
      const uint n_lo[2] = {*(const device uint*)(pa + kn), *(const device uint*)(pb + kn)};
      const uint n_hi[2] = {*(const device uint*)(pa + kn + 16), *(const device uint*)(pb + kn + 16)};
      thread uint* cta_u = (thread uint*)&ct_a;
      cta_u[0] = a_lo[0];
      cta_u[1] = a_lo[1];
      cta_u[2] = a_hi[0];
      cta_u[3] = a_hi[1];
      b_tensor tB(wt + 32 * int(st), b_extents(), array<int, 2>{1, BKP});
      mm.run(ct_a, tB, ct_c);
#if !defined(I8_MXFP4_IN_FB32)
      if constexpr (do_overlap) {
        if (more) {
          const uint ww = (st == 0) ? raw32.x : (st == 1) ? raw32.y : (st == 2) ? raw32.z : raw32.w;
          st_d4[st] = ushort4(st_lut[ww & 255u], st_lut[(ww >> 8) & 255u], st_lut[(ww >> 16) & 255u], st_lut[ww >> 24]);
        }
      }
#endif
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; r++) {
        a_lo[r] = n_lo[r];
        a_hi[r] = n_hi[r];
      }
#if defined(I8_MXFP4_IN_FB32)
      {
        const int gi = kb * ST_PER_BK + int(st);
        const size_t ga = size_t(gi) * size_t(M_x);
        const float xg[2] = {float(xs[ga + xa]) * 0.0625f, float(xs[ga + xb]) * 0.0625f};
        const threadgroup float* sw = Ss + ((kb & 1) * ST_PER_BK + int(st)) * BN + col_off;
#pragma clang loop unroll(full)
        for (short n = 0; n < 4; n++) {
          const float4 w4 = *(const threadgroup float4*)(sw + 16 * n + fn);
#pragma clang loop unroll(full)
          for (short e = 0; e < 8; e++) {
            acc[8 * n + e] = metal::fma(float(ct_c[8 * n + e]), xg[e / 4] * w4[e % 4], acc[8 * n + e]);
          }
        }
      }
#else
      if (((kb & FB_MASK) == FB_MASK) && st == ST_PER_BK - 1) {
        const int gi = kb >> FB_SHIFT;
        const size_t ga = size_t(gi) * size_t(M_x);
        // Fold 1/16 (0.0625f) into activation scale so e8m0 weight scales in 1..4 never flush under FTZ.
        const float xg[2] = {float(xs[ga + xa]) * 0.0625f, float(xs[ga + xb]) * 0.0625f};
        const threadgroup float* sw = Ss + (gi & 1) * BN + col_off;
#pragma clang loop unroll(full)
        for (short n = 0; n < 4; n++) {
          const float4 w4 = *(const threadgroup float4*)(sw + 16 * n + fn);
#pragma clang loop unroll(full)
          for (short e = 0; e < 8; e++) {
            acc[8 * n + e] = metal::fma(float(ct_c[8 * n + e]), xg[e / 4] * w4[e % 4], acc[8 * n + e]);
            ct_c[8 * n + e] = 0;
          }
        }
      }
#endif
    }
  }
#if defined(I8_MXFP4_IN_FB32)
  if (more) {
    const int nbuf = nkb & 1;
    if constexpr (BM256 != 0) {
      if constexpr (BK128 != 0) {
        i8_mxfp4_stash_w16_bk128(Ws, w_r, w_q, nbuf, raw16, 0, 0);
        if ((w_q & 1) == 0) Ss[(nbuf * ST_PER_BK + (w_q >> 1)) * BN + w_r] = i8_mxfp4_e8m0_ws(next_eg_f32);
      } else {
        i8_mxfp4_stash_w8(Ws, w_r, w_q, nbuf, raw8, 0, 0);
        if ((w_q & 3) == 0) Ss[(nbuf * ST_PER_BK + (w_q >> 2)) * BN + w_r] = i8_mxfp4_e8m0_ws(next_eg_f32);
      }
    } else if constexpr (BK128 != 0) {
      i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, nbuf, raw32, 0, 0);
      Ss[(nbuf * ST_PER_BK + w_q) * BN + w_r] = i8_mxfp4_e8m0_ws(next_eg_f32);
    } else {
      i8_mxfp4_stash_w16<BN>(Ws, w_r, w_q, nbuf, raw16, 0, 0);
      if ((w_q & 1) == 0) Ss[(nbuf * ST_PER_BK + (w_q >> 1)) * BN + w_r] = i8_mxfp4_e8m0_ws(next_eg_f32);
    }
  }
#else
  if (more) {
    if constexpr (do_overlap) {
      if (!live) {
        i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, nkb & 1, raw32, st_me, st_eg);
      }
      if (new_fb) {
        cur_me = next_me;
        cur_ws = next_ws;
        cur_eg0 = next_eg0;
        cur_eg1 = next_eg1;
      }
    } else {
      if (new_fb) {
        cur_me = next_me;
        cur_ws = next_ws;
        cur_esub = next_esub;
        cur_eg0 = next_eg0;
        cur_eg1 = next_eg1;
        cur_eg_own = next_eg_own;
        if (w_q == 0) Ss[((nkb >> FB_SHIFT) & 1) * BN + w_r] = cur_ws;
      }
      if constexpr (BM256 != 0) {
        if constexpr (BK128 != 0) {
          const uint g_idx = uint(((nkb & 1) * 4) + (w_q >> 1));
          const uint8_t eg = uint8_t(simd_shuffle(uint(cur_eg_own), lane_base8 | g_idx));
          i8_mxfp4_stash_w16_bk128(Ws, w_r, w_q, nkb & 1, raw16, cur_me, eg);
        } else {
          const uint g_idx = uint(((nkb & 3) * 2) + (w_q >> 2));
          const uint8_t eg = uint8_t(simd_shuffle(uint(cur_eg_own), lane_base8 | g_idx));
          i8_mxfp4_stash_w8(Ws, w_r, w_q, nkb & 1, raw8, cur_me, eg);
        }
      } else if constexpr (BK128 != 0) {
        i8_mxfp4_stash_w32<BKP>(Ws, w_r, w_q, nkb & 1, raw32, cur_me, (nkb & 1) ? cur_eg1 : cur_eg0);
      } else {
        i8_mxfp4_stash_w16<BN>(Ws, w_r, w_q, nkb & 1, raw16, cur_me, cur_esub[nkb & 3]);
      }
    }
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (!live) return;

#if defined(I8_MXFP4_OUT_FB32)
{
  const float lim = lim_arr[0];
  bfloat16_t gs = bfloat16_t(1.0f);
  bfloat16_t us = bfloat16_t(1.0f);
  if constexpr ((ESC & 1) != 0) gs = gsc[expert];
  if constexpr ((ESC & 2) != 0) us = usc[expert];
  const int out_col_base = n0_sg / 2;
  const int fb_blk = n0_sg / 64;
  const int P_out = rmap_shape[0];
#pragma clang loop unroll(full)
  for (short r = 0; r < 2; r++) {
    const int lr = rs + int(fm) + 8 * int(r);
    const bool valid = lr < tile_rows;
    const float w_r_val = valid ? rw[row_start + lr] : 0.0f;
    float fv[2][4];
    float amax = 0.0f;
#pragma clang loop unroll(full)
    for (short p = 0; p < 2; p++) {
#pragma clang loop unroll(full)
      for (short c = 0; c < 4; c++) {
        bfloat16_t g = bfloat16_t(acc[8 * (2 * p) + 4 * r + c]);
        bfloat16_t u = bfloat16_t(acc[8 * (2 * p + 1) + 4 * r + c]);
        if constexpr ((ESC & 1) != 0) g = bfloat16_t(g * gs);
        if constexpr ((ESC & 2) != 0) u = bfloat16_t(u * us);
        float gf = float(g);
        float uf = float(u);
        if (lim > 0.0f) {
          gf = metal::min(gf, lim);
          uf = metal::clamp(uf, -lim, lim);
        }
        const float h = metal::precise::exp(-0.5f * metal::abs(gf));
        const float q = h * h;
        const float uw = uf * w_r_val;
        const float val = float(bfloat16_t(gf < 0.0f ? (gf * h) * uw * h / (1.0f + q) : gf * uw / (1.0f + q)));
        fv[p][c] = val;
        amax = metal::max(amax, metal::abs(val));
      }
    }
    // 4 lanes sharing row `fm` across `fn in {0,4,8,12}` are `lane ^ {0,1,8,9}` (zero SMEM, zero barriers!).
    amax = metal::max(amax, simd_shuffle_xor(amax, 1));
    amax = metal::max(amax, simd_shuffle_xor(amax, 8));
    if (valid) {
      const float sc = metal::max(amax / 127.0f, 1e-20f);
      const float inv = 1.0f / sc;
#pragma clang loop unroll(full)
      for (short p = 0; p < 2; p++) {
        const float4 v4 = float4(fv[p][0], fv[p][1], fv[p][2], fv[p][3]);
        const char4 c4 = char4(int4(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f)));
        *(device uint*)(act_xq + size_t(row_start + lr) * size_t(HALF_N) + size_t(out_col_base + 16 * int(p) + fn)) = as_type<uint>(c4);
      }
      if (fn == 0) {
        act_xs[size_t(fb_blk) * size_t(P_out) + size_t(row_start + lr)] = sc;
      }
    }
  }
}
#else
if constexpr (PAIR != 0) {
  const float lim = lim_arr[0];
  bfloat16_t gs = bfloat16_t(1.0f);
  bfloat16_t us = bfloat16_t(1.0f);
  if constexpr ((ESC & 1) != 0) gs = gsc[expert];
  if constexpr ((ESC & 2) != 0) us = usc[expert];
  const int out_col_base = n0_sg / 2;
#pragma clang loop unroll(full)
  for (short p = 0; p < 2; p++) {
#pragma clang loop unroll(full)
    for (short r = 0; r < 2; r++) {
      const int lr = rs + int(fm) + 8 * int(r);
      if (lr < tile_rows) {
        const float w_r_val = rw[row_start + lr];
        vec<bfloat16_t, 4> v;
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
          bfloat16_t g = bfloat16_t(acc[8 * (2 * p) + 4 * r + c]);
          bfloat16_t u = bfloat16_t(acc[8 * (2 * p + 1) + 4 * r + c]);
          if constexpr ((ESC & 1) != 0) g = bfloat16_t(g * gs);
          if constexpr ((ESC & 2) != 0) u = bfloat16_t(u * us);
          float gf = float(g);
          float uf = float(u);
          if (lim > 0.0f) {
            if ((as_type<uint>(gf) & 0x7fffffffu) <= 0x7f800000u) gf = metal::min(gf, lim);
            if ((as_type<uint>(uf) & 0x7fffffffu) <= 0x7f800000u) uf = metal::clamp(uf, -lim, lim);
          }
          const float h = metal::precise::exp(-0.5f * metal::abs(gf));
          const float q = h * h;
          const float uw = uf * w_r_val;
          v[c] = bfloat16_t(gf < 0.0f ? (gf * h) * uw * h / (1.0f + q) : gf * uw / (1.0f + q));
        }
        *(device vec<bfloat16_t, 4>*)(y + size_t(row_start + lr) * size_t(HALF_N) + size_t(out_col_base + 16 * int(p) + fn)) = v;
      }
    }
  }
} else {
#pragma clang loop unroll(full)
  for (short r = 0; r < 2; r++) {
    const int lr = rs + int(fm) + 8 * int(r);
    if (lr < tile_rows) {
      const uint tok = uint(rmap[row_start + lr]);
      uint j = 0;
#pragma clang loop unroll(full)
      for (int k_i = 0; k_i < KR; k_i++) {
        if (ridx[tok * uint(KR) + uint(k_i)] == expert) j = uint(k_i);
      }
      device bfloat16_t* yr = y + size_t(tok * uint(KR) + j) * size_t(NW) + size_t(n0_sg + fn);
#pragma clang loop unroll(full)
      for (short n = 0; n < 4; n++) {
        vec<bfloat16_t, 4> v;
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) v[c] = bfloat16_t(acc[8 * n + 4 * r + c]);
        *(device vec<bfloat16_t, 4>*)(yr + 16 * int(n)) = v;
      }
    }
  }
}
#endif
#endif
