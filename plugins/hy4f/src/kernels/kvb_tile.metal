// `Config.kvb_tile`'s form of `kvb_nax` at a prompt chunk's rows: kv_b's half `B` [H, K, N] fp16 or bf16 times the f32 rows `A`
// [1, H, M, K] (runtime strides), f32 out, on the tensor units, the words `kvb_nax` (MLX's NAX GEMM) gives.
// After MLX's steel NAX headers (kit `lane_qmm.prefillHeader`).
//
// One threadgroup takes BM rows of one head and all N columns: simdgroup (wm, wn) the rows 32 wm .. 32 wm + 32 and the
// columns SN wn .. SN wn + SN. The rows' A is staged once per KS-wide K slab in threadgroup memory (each A element is read
// from device memory once per threadgroup, not once per simdgroup), B is read as stored from device memory into f32
// fragments (exact), the accumulators stay in registers over the whole K.
//
// Words: every output fragment gets the same `BaseNAXFrag::mma` calls (matmul2d 16 x 32 x 16, relaxed precision,
// multiply-accumulate; the overload `tile_matmad_nax` calls when the tile has an even number of column fragments) on
// the same fragment values in the same order as in `kvb_nax`: the accumulators start at zero; K runs from 0 to K in
// 16-wide steps, ascending; an A fragment holds 16 rows from a multiple of 16 and 16 K values; a B pair holds 32
// columns from a multiple of 32; rows past M are zero in A (as `load_safe` gives them) and never stored. Only the
// tiling over M and N, where A comes from and the launch's shape differ, none of which enter a word. No split-K, no
// other descriptor.
//
// PE > 0 (the absorb, the attention's query): the output [1, H, M, N + PE], each row's product beside its PE roped
// values read from `pe` [1, H, M, PE] at its strides (no contiguous copy first; the copy is exact). PE = 0: the output
// [M, H, N] (row stride H x N, head offset N).
//
// Planted faults (the red checks): 1 the weight's head stride one row short; 2 the accumulators rounded to fp16 after
// every 32-wide K step; 3 a row's roped values taken from the next row; 4 the first two K slabs taken in swapped order
// (the same products, another order: the sums' words move); 5 the roped part's row stride one element short.
//
// OCC (`Config.kvb_occ`; 0 the base kernel, whose text is each `else` branch; 1 the un-absorb's served form): A's
// staged elements and B's fragments addressed by 32-bit element offsets from the head's bases in place of 64-bit
// strides. The same loads into the same fragments, the same `mma` calls in the same order: the base kernel's words
// (where an A offset could pass 2^32 elements, `a32` false, the base addressing). Planted fault 6 (OCC 1's red check):
// the staged A rows read one row over.
//
// HM (`Config.pf_kvb_half`, HY4F_PF_KVB_HALF; NOT EXACT, the lossy profile's; 0 the served kernel): A staged as fp16
// (each f32 activation rounded to fp16 once, in the stage) and B's fp16 weights fed as fp16, the same matmul2d calls on
// fp16 operands with f32 accumulators. TF32's operands keep 10 mantissa bits as fp16's do, so a product's operand
// rounding is the same size; fp16 also bounds the range (|a| < 65504).
//
// copied_from: kvb_nax.metal (this tree) for the GEMM's operands, fragments and stores; the loop and the tiling are new.

template <int HM>
using kvb_at = metal::conditional_t<HM != 0, half, float>;

template <int K, int N, int H, int BM, int SN, int KS, int PE, int FAULT, int OCC, int HM, typename WT>
METAL_FUNC void kvb_tile(
    const device float* A,
    const constant int* xshape,
    const constant int64_t* xs,
    const device WT* B,
    const device float* pe,
    const constant int64_t* ps,
    device float* D,
    threadgroup kvb_at<HM>* As,
    uint simd_group_id,
    uint simd_lane,
    uint3 tid,
    uint tix) {
  constexpr short SM = 32;
  constexpr int WN = N / SN;
  constexpr int WM = BM / SM;
  constexpr int NT = WM * WN * 32;
  constexpr int AS_LD = KS + 4;
  constexpr short TN = SN / 16;
  constexpr int NC = N + PE;
  constexpr int NS = K / KS;
  static_assert(N % SN == 0 && SN % 32 == 0, "SN: whole 32-column pairs, a whole number of them in N");
  static_assert(BM % SM == 0 && K % KS == 0 && KS % 32 == 0, "BM: whole 32-row simdgroups; KS: whole 32-wide K steps");
  static_assert(PE % 4 == 0, "PE: whole float4s");
  static_assert(OCC == 0 || OCC == 1, "OCC: 0 the base kernel, 1 the 32-bit offsets");
  (void)simd_lane;

  const int M = xshape[2];
  const int h = int(tid.z);
  const int c_row = int(tid.y) * BM;
  if (c_row >= M) {
    return;
  }
  const int nrow = min(BM, M - c_row);
  const int64_t lda = xs[2];
  const int64_t sk = xs[3];
  const device float* Ah = A + xs[1] * int64_t(h) + int64_t(c_row) * lda;
  // OCC 1: the block's staged A elements as 32-bit offsets from `Ah` only where every one fits (the bound BM x lda +
  // K x sk under 2^32, both strides non-negative; uniform over the launch), else the base addressing; B's from the
  // head's base always fit (K x N, checked at compile time).
  static_assert((OCC & 1) == 0 || int64_t(K) * int64_t(N) < (int64_t(1) << 32), "OCC 1: a head's B block past 2^32 elements");
  const bool a32 = (OCC & 1) != 0 && lda >= 0 && sk >= 0 && lda * BM + sk * K < (int64_t(1) << 32);
  (void)a32;
  const device WT* Bh = B + size_t(FAULT == 1 ? K - 1 : K) * size_t(N) * size_t(h);
  constexpr int ldd = PE > 0 ? NC : H * N;
  device float* Dh = D + (PE > 0 ? size_t(M) * NC * size_t(h) : size_t(N) * size_t(h)) + size_t(c_row) * ldd;

  if (PE > 0) {
    // the block's rows' roped values, at the roped part's strides
    const device float* src = pe + ps[1] * int64_t(h);
    const int64_t prs = FAULT == 5 ? ps[2] - 1 : ps[2];
    const int64_t pcs = ps[3];
    for (int i = int(tix); i < nrow * (PE / 4); i += NT) {
      const int r = i / (PE / 4);
      const int c = (i % (PE / 4)) * 4;
      const int rs = c_row + (FAULT == 3 ? min(r + 1, nrow - 1) : r);
      const device float* p = src + int64_t(rs) * prs + int64_t(c) * pcs;
      *(device float4*)(Dh + size_t(r) * NC + N + c) = float4(p[0], p[pcs], p[2 * pcs], p[3 * pcs]);
    }
  }

  const short wm = short(simd_group_id) / short(WN);
  const short wn = short(simd_group_id) % short(WN);
  const short tm = SM * wm;
  const short tn = short(SN) * wn;

  NAXTile<float, 2, TN> Dt;
  Dt.clear();

  for (int s = 0; s < NS; s++) {
    const int ks = (FAULT == 4 && NS > 1 && s < 2) ? 1 - s : s;
    const int k0 = ks * KS;
    // stage A[c_row .., k0 .. k0 + KS]: rows past M as zeros
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tix); i < BM * (KS / 4); i += NT) {
      const int r = i / (KS / 4);
      const int c = (i % (KS / 4)) * 4;
      float4 v = float4(0.0f);
      if (r < nrow) {
        if constexpr ((OCC & 1) != 0) {
          if (a32) {
            const uint ld32 = uint(lda);
            const uint sk32 = uint(sk);
            const uint ro = uint(FAULT == 6 ? min(r + 1, nrow - 1) : r) * ld32 + uint(k0 + c) * sk32;
            v = sk32 == 1u ? float4(Ah[ro], Ah[ro + 1u], Ah[ro + 2u], Ah[ro + 3u]) : float4(Ah[ro], Ah[ro + sk32], Ah[ro + 2u * sk32], Ah[ro + 3u * sk32]);
          } else {
            const device float* p = Ah + int64_t(r) * lda + int64_t(k0 + c) * sk;
            v = sk == 1 ? float4(p[0], p[1], p[2], p[3]) : float4(p[0], p[sk], p[2 * sk], p[3 * sk]);
          }
        } else {
          const device float* p = Ah + int64_t(r) * lda + int64_t(k0 + c) * sk;
          v = sk == 1 ? float4(p[0], p[1], p[2], p[3]) : float4(p[0], p[sk], p[2 * sk], p[3 * sk]);
        }
      }
      *(threadgroup vec<kvb_at<HM>, 4>*)(As + r * AS_LD + c) = vec<kvb_at<HM>, 4>(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device WT* Bk = Bh + size_t(k0) * N + tn;
    if constexpr (OCC == 0) {
    STEEL_PRAGMA_NO_UNROLL
    for (short kk1 = 0; kk1 < KS; kk1 += 32) {
      // A: rows tm .. tm + 32 (fragments mm = 0, 1), K kk1 .. kk1 + 32 (fragments kk = 0, 1)
      NAXTile<kvb_at<HM>, 2, 2> At;
      At.template load<kvb_at<HM>, AS_LD, 1>(As + tm * AS_LD + kk1);
      STEEL_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; nn += 2) {
        // B: K kk1 .. kk1 + 32 (fragments kk), columns tn + 16 nn .. + 32 (one pair)
        NAXTile<kvb_at<HM>, 2, 2> Bt;
        Bt.load(Bk + size_t(kk1) * N + nn * 16, N);
        STEEL_PRAGMA_UNROLL
        for (short mm = 0; mm < 2; ++mm) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; ++kk) {
            BaseNAXFrag::mma(
                Dt.frag_at(mm, nn),
                Dt.frag_at(mm, nn + 1),
                At.frag_at(mm, kk),
                metal::bool_constant<false>{},
                Bt.frag_at(kk, 0),
                Bt.frag_at(kk, 1),
                metal::bool_constant<false>{});
          }
        }
      }
      if (FAULT == 2) {
        thread float* e = Dt.elems();
        for (short i = 0; i < decltype(Dt)::kElemsPerTile; i++) e[i] = float(half(e[i]));
      }
    }
    } else {
    // OCC 1: the same K steps, fragments and mma calls in the same order
    auto kstep = [&](short kk1) {
      // A: rows tm .. tm + 32 (fragments mm = 0, 1), K kk1 .. kk1 + 32 (fragments kk = 0, 1)
      NAXTile<kvb_at<HM>, 2, 2> At;
      At.template load<kvb_at<HM>, AS_LD, 1>(As + tm * AS_LD + kk1);
      STEEL_PRAGMA_UNROLL
      for (short nn = 0; nn < TN; nn += 2) {
        // B: K kk1 .. kk1 + 32 (fragments kk), columns tn + 16 nn .. + 32 (one pair), by 32-bit offsets from `Bh`
        NAXTile<kvb_at<HM>, 2, 2> Bt;
        Bt.load(Bh + (uint(k0 + kk1) * uint(N) + uint(tn + nn * 16)), N);
        STEEL_PRAGMA_UNROLL
        for (short mm = 0; mm < 2; ++mm) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; ++kk) {
            BaseNAXFrag::mma(
                Dt.frag_at(mm, nn),
                Dt.frag_at(mm, nn + 1),
                At.frag_at(mm, kk),
                metal::bool_constant<false>{},
                Bt.frag_at(kk, 0),
                Bt.frag_at(kk, 1),
                metal::bool_constant<false>{});
          }
        }
      }
      if (FAULT == 2) {
        thread float* e = Dt.elems();
        for (short i = 0; i < decltype(Dt)::kElemsPerTile; i++) e[i] = float(half(e[i]));
      }
    };
    STEEL_PRAGMA_NO_UNROLL
    for (short kk1 = 0; kk1 < KS; kk1 += 32) kstep(kk1);
    }
  }

  const int rows_left = nrow - tm;
  if (rows_left <= 0) {
    return;
  }
  device float* Dp = Dh + size_t(tm) * ldd + tn;
  if (rows_left >= SM) {
    Dt.store(Dp, ldd);
  } else {
    Dt.store_safe(Dp, ldd, short2(short(SN), short(rows_left)));
  }
}
