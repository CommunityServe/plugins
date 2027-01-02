//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/markov_header.metal at 60ae12c3 (adapted to three-word gathers).
// MLX's argmax order on (value, index) pairs.
//
// MLX's ArgMax (backend/metal/kernels/arg_reduce.metal): a NaN beats every number, and among NaNs the lower index wins;
// among numbers the larger value wins, and among equal values (-0 equals +0) the lower index. On distinct indices that is
// a strict total order, so any reduction tree over the pairs ends at MLX's argmax.
inline bool dsv41_mk_better(float va, uint ia, float vb, uint ib) {
  const bool na = metal::isnan(va), nb = metal::isnan(vb);
  if (na != nb) return na;
  if (na) return ia < ib;
  if (va != vb) return va > vb;
  return ia < ib;
}

// An empty lane's or slot's index (its value -inf): every real pair beats it.
#define DSV41_MK_NONE 0xFFFFFFFFu

// The simdgroup's best pair, in lane 0.
inline void dsv41_mk_simd_best(thread float& v, thread uint& i) {
  for (ushort d = 16; d >= 1; d >>= 1) {
    const float ov = metal::simd_shuffle_down(v, d);
    const uint oi = metal::simd_shuffle_down(i, d);
    if (dsv41_mk_better(ov, oi, v, i)) {
      v = ov;
      i = oi;
    }
  }
}

// Rank zero owns the lower vocabulary range and wins a tie.
inline uint dsv41tp_winner(float s0, float s1) {
  return dsv41_mk_better(s1, 1u, s0, 0u) ? 1u : 0u;
}
