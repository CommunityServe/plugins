// hy4f `Config.idx_poolf` (src/idx_sel.zig `poolKeys`, model.cachedGroupKeys): the kept group keys' re-pool in one
// launch. The served path (`model.groupKeysAt` then a concat with the kept state's prefix) runs 14 or so MLX ops on the
// fresh groups' token keys x [NF x RATIO, DK]: two matmuls with the key-value and key-gate projections (MLX's regular
// NAX GEMM with TF32 on over the NF x RATIO rows, DK = 128 below its BK: the guarded remainder loop, 32-wide K steps in
// order), the gates plus the intra-group ape, a softmax over each group's RATIO slots (a non-last axis: MLX's
// composed max, subtract, precise exp, sum and divide), the product with the values and its sum over the slots (both
// sums MLX's col_reduce_small: slot 0 onto 0, then each later slot onto the running total), MLX's fast rms_norm of each
// group's DK values (`rms_single_row`: 4 values a lane in order, simd_sum, precise rsqrt of mean + eps, w x (x x inv)),
// MLX's fast rope (traditional pairs, base 2^LOG2B, scale RATIO) of the last ROPE dims at the group's position, then
// the concat of the kept prefix [LO, DK] and the fresh keys. Here each threadgroup pools GPT groups from the same tile
// matmuls (both projections on the same A tiles) and the same ops in the same order (their outputs staged in
// threadgroup memory), and the threadgroups past the pool copy the prefix (16-byte loads and stores): one launch writes
// the new state [LO + NF, DK], the served path's words.
// copied_from: MLX c69303b0 (MIT) steel/gemm/gemm_nax.h `gemm_loop`'s remainder loop (by way of kernels/kvb_nax.metal),
// reduction/reduce_col.h `col_reduce_small`, rms_norm.metal `rms_single_row`, rope.metal `rope_impl` (by way of
// kernels/idx_qprep.metal). Edits: one kernel; the shapes template constants (DK, RATIO, ROPE, GPT); the state's
// prefix copy in the same grid. FAULT (tests only): 1 the softmax's slot sum in reverse order (an order change only);
// 2 the rope's position one group late; 3 each copied prefix row taken from the next row.
// Template ints: DK (128), RATIO (4), ROPE (64), GPT (groups a threadgroup, 2), LOG2B (as_type<int> of log2(theta)),
// FRESH (1: the fresh groups' keys alone [NF, DK], no prefix copy; `Config.idx_pooli`), FAULT. dims: [LO, NF, prefix-copy threadgroups' first index]; eps a float input. Threadgroups of 128 threads.

template <int DK, int RATIO, int ROPE, int GPT, int LOG2B, int FRESH, int FAULT>
METAL_FUNC void hy4f_idx_poolf(
    const device float* x,
    const device float* st,
    const device float* kv,
    const device float* kg,
    const device float* ape,
    const device float* kn,
    device float* out,
    threadgroup float* sv,
    threadgroup float* sg,
    threadgroup float* sp,
    const int LO,
    const int NF,
    const int pool_tgs,
    const float eps,
    uint sgid,
    uint lane,
    uint3 tid,
    uint tix) {
  using namespace mlx::steel;
  constexpr int NT = 128;
  constexpr int ROWS = GPT * RATIO;
  constexpr short SN = 32;
  constexpr short SK = 32;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;
  constexpr int NOPE = DK - ROPE;
  static_assert(DK == 4 * SN && ROWS <= 16 && DK == 4 * 32 && ROPE % 2 == 0, "four simdgroups of 32 columns; one 16-row tile; DK the rms launch's 32 lanes x 4");

  const int tg = int(tid.x);
  if (tg >= pool_tgs) {
    // the kept prefix [LO, DK]: four floats a thread a step
    const int i0 = (tg - pool_tgs) * NT + int(tix);
    const int n4 = LO * (DK / 4);
    for (int i = i0; i < n4; i += NT * 64) {
      const int r = i / (DK / 4);
      const int c = (i % (DK / 4)) * 4;
      const int rs = FAULT == 3 ? min(r + 1, LO - 1) : r;
      *(device float4*)(out + size_t(r) * DK + c) = *(const device float4*)(st + size_t(rs) * DK + c);
    }
    return;
  }
  const int g0 = tg * GPT;
  const int ng = min(GPT, NF - g0);
  const short vrows = short(ng * RATIO);
  const short tn = SN * short(sgid);

  // the two projections' tile matmuls on the same A tiles (MLX's remainder loop: guarded loads, B not transposed)
  NAXTile<float, 1, TN> Dv;
  NAXTile<float, 1, TN> Dg;
  Dv.clear();
  Dg.clear();
  const device float* A = x + size_t(g0) * RATIO * DK;
  STEEL_PRAGMA_NO_UNROLL
  for (short k = 0; k < short(DK); k += SK) {
    NAXTile<float, 1, TK> At;
    NAXTile<float, TK, TN> Bv;
    NAXTile<float, TK, TN> Bg;
    At.load_safe(A + k, DK, short2(SK, vrows));
    Bv.load_safe(kv + size_t(k) * DK + tn, DK, short2(SN, SK));
    Bg.load_safe(kg + size_t(k) * DK + tn, DK, short2(SN, SK));
    tile_matmad_nax(Dv, At, metal::bool_constant<false>{}, Bv, metal::bool_constant<false>{});
    tile_matmad_nax(Dg, At, metal::bool_constant<false>{}, Bg, metal::bool_constant<false>{});
  }
  const short2 sc = BaseNAXFrag::get_coord();
  const_for_loop<0, TN, 1>([&](auto ic) {
    thread auto& fv = Dv.template frag_at<0, ic.value>();
    thread auto& fg = Dg.template frag_at<0, ic.value>();
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
      const int r = sc.y + i * BaseNAXFrag::kElemRowsJump;
      const int c = int(tn) + int(ic.value * BaseNAXFrag::kFragCols) + sc.x;
      if (r < ROWS) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
          sv[r * DK + c + j] = fv[i * BaseNAXFrag::kElemCols + j];
          sg[r * DK + c + j] = fg[i * BaseNAXFrag::kElemCols + j];
        }
      }
    }
  });
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // each (group, column): the gates plus the ape, the softmax over the slots, the product with the values, its sum
  for (int o = int(tix); o < GPT * DK; o += NT) {
    const int gi = o / DK;
    const int c = o % DK;
    if (gi >= ng) continue;
    float gt[RATIO];
    float m = -INFINITY;
    for (int r = 0; r < RATIO; ++r) {
      gt[r] = sg[(gi * RATIO + r) * DK + c] + ape[r * DK + c];
      m = r == 0 ? gt[r] : (gt[r] > m ? gt[r] : m);
    }
    float ex[RATIO];
    for (int r = 0; r < RATIO; ++r) ex[r] = metal::precise::exp(gt[r] - m);
    float s = ex[FAULT == 1 ? RATIO - 1 : 0] + 0.0f;
    for (int j = 1; j < RATIO; ++j) s = ex[FAULT == 1 ? RATIO - 1 - j : j] + s;
    float p = 0.0f;
    for (int r = 0; r < RATIO; ++r) {
      const float pr = sv[(gi * RATIO + r) * DK + c] * (ex[r] / s);
      p = r == 0 ? pr + 0.0f : pr + p;
    }
    sp[gi * DK + c] = p;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // MLX's rms_single_row (one simdgroup a group: lane l its 4 values), then the rope of the last ROPE dims and the store
  if (int(sgid) < ng) {
    const int gi = int(sgid);
    float tx[4];
    float acc = 0;
    for (int i = 0; i < 4; i++) {
      tx[i] = sp[gi * DK + int(lane) * 4 + i];
      acc += tx[i] * tx[i];
    }
    acc = simd_sum(acc);
    acc = simd_sum(lane == 0 ? acc : 0.0f);
    const float inv = metal::precise::rsqrt(acc / uint(DK) + eps);
    for (int i = 0; i < 4; i++) sp[gi * DK + int(lane) * 4 + i] = kn[int(lane) * 4 + i] * static_cast<float>(tx[i] * inv);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int o = int(tix); o < GPT * DK; o += NT) {
    const int gi = o / DK;
    const int c = o % DK;
    if (gi >= ng) continue;
    // FRESH (`Config.idx_pooli`): the fresh groups alone, from row 0 (the caller writes them into its kept buffer)
    const int grow = (FRESH != 0 ? 0 : LO) + g0 + gi;
    if (c < NOPE) {
      out[size_t(grow) * DK + c] = sp[gi * DK + c];
      continue;
    }
    const int e = c - NOPE;
    const int ip = e >> 1;
    const float base = as_type<float>(int(LOG2B));
    float d = static_cast<float>(ip) / static_cast<float>(ROPE / 2);
    float inv_freq = metal::precise::exp2(-d * base);
    const float scale = float(RATIO);
    float L = scale * static_cast<float>(g0 + gi + LO + (FAULT == 2 ? 1 : 0));
    float theta = L * inv_freq;
    float costheta = metal::fast::cos(theta);
    float sintheta = metal::fast::sin(theta);
    const float x1 = sp[gi * DK + NOPE + 2 * ip];
    const float x2 = sp[gi * DK + NOPE + 2 * ip + 1];
    float rx1 = x1 * costheta - x2 * sintheta;
    float rx2 = x1 * sintheta + x2 * costheta;
    out[size_t(grow) * DK + c] = (e & 1) ? rx2 : rx1;
  }
}
