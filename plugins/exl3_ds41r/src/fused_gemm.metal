// Fused trellis GEMM for one expert segment: z[lo:hi, out] = xp[lo:hi, in] @ W_hat(trellis_e).
// The inner product of turboexl3's matmul path with the decode fused into the K loop: each
// 16-wide K block's W tile is decoded from the trellis stream into shared memory (per-element
// codeword windows, tail-biting circular stream), then FMA'd against the prepared activations.
// params (i64): [seg_rows, in_dim, out_dim, halfwords_per_tile, expert, lo_row]
const ulong idx_x = thread_position_in_grid.x;
const ulong idx_y = thread_position_in_grid.y;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint tid = tx + ty * 16u;
constexpr uint BM = 32u;
constexpr uint BN = 32u;
constexpr uint BK = 16u;
const ulong seg_rows = ulong(params[0]);
const ulong IN = ulong(params[1]);
const ulong OUT = ulong(params[2]);
const ulong NHW = ulong(params[3]);
const ulong EXP = ulong(params[4]);
const ulong LO = ulong(params[5]);
const ulong out_tiles = OUT / 16ul;
const ulong in_tiles = IN / 16ul;
const ulong words32 = NHW / 2ul;
const ulong total_bits = NHW * 16ul;
const ulong row0 = LO + idx_y * BM;
const ulong col0 = idx_x * BN;
threadgroup float Ws[BK][BN];
threadgroup half As[BM][BK];
float acc[2][2];
for (uint i = 0; i < 2u; i++) {
  for (uint j = 0; j < 2u; j++) acc[i][j] = 0.0f;
}
for (ulong kb = 0; kb < in_tiles; kb++) {
  for (uint rep = 0; rep < 2u; rep++) {
    const uint eidx = tid + rep * 256u;
    const uint kk = eidx / BN;
    const uint cc = eidx % BN;
    const ulong tn = col0 / 16ul + cc / 16u;
    const ulong tile_hw = ((EXP * in_tiles + kb) * out_tiles + tn) * NHW;
    const uint r = kk;
    const uint c = cc % 16u;
    const uint thread = ((r & 6u) >> 1u) + (c & 7u) * 4u;
    const uint slot = (r & 1u) | (((r >> 3u) & 1u) << 1u) | (((c >> 3u) & 1u) << 2u);
    const uint p = thread * 8u + slot;
    const ulong end = ulong(((ulong(p) + 1ul) * NHW) >> 4);
    const ulong pos0 = (end + total_bits - 16ul) % total_bits;
    const ulong w0i = pos0 / 32ul;
    const uint off = uint(pos0 % 32ul);
    const uint w0 = eng_word32(trellis, tile_hw + (w0i % words32) * 2ul);
    const uint w1 = eng_word32(trellis, tile_hw + ((w0i + 1ul) % words32) * 2ul);
    const ulong combined = (ulong(w0) << 32) | ulong(w1);
    const uint cw = uint((combined >> (48u - off)) & 0xFFFFu);
    Ws[kk][cc] = eng_mul1(cw);
  }
  for (uint rep = 0; rep < 2u; rep++) {
    const uint eidx = tid + rep * 256u;
    const uint rr = eidx / BK;
    const uint cc = eidx % BK;
    const ulong grow = row0 + rr;
    As[rr][cc] = (grow < LO + seg_rows) ? xp[grow * IN + kb * BK + cc] : half(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < 2u; i++) {
    for (uint j = 0; j < 2u; j++) {
      float a = 0.0f;
      const uint rr = ty * 2u + i;
      const uint cc = tx * 2u + j;
      for (uint kk = 0; kk < BK; kk++) a += float(As[rr][kk]) * Ws[kk][cc];
      acc[i][j] += a;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
for (uint i = 0; i < 2u; i++) {
  for (uint j = 0; j < 2u; j++) {
    const ulong grow = row0 + ty * 2u + i;
    const ulong gcol = col0 + tx * 2u + j;
    if (grow < LO + seg_rows && gcol < OUT) z[grow * OUT + gcol] = half(acc[i][j]);
  }
}
