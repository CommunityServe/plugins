//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/markov_shard_step.metal at 60ae12c3 (adapted to three-word gathers).
// Compute this rank's local winners on the BF16 Flash shard. Carry the
// previous token in the last word so the confidence head can use its embedding.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
constexpr uint SGN = 8u;
constexpr uint NTC = uint(NT), KC = uint(K), VC = uint(V), RC = uint(R);
constexpr uint Q = VC / 4u;
constexpr uint NS = NTC * SGN;
constexpr uint NI = RC / 128u;
threadgroup float t_v[SGN];
threadgroup uint t_i[SGN];
const uint prev = KC == 0u ? uint(t1[0]) : uint(gin[3u * dsv41tp_winner(gin[0], gin[3]) + 1u]);
if (tg == 0u && tid == 0u) pout[2u * NTC] = prev;
// The GEMV's vector, as MLX reads it: markov_embed's row cast to the activation dtype, read as float.
const device bfloat16_t* er = emb + ulong(prev) * RC;
float vc[NI][4];
for (uint it = 0; it < NI; ++it)
  for (uint tn = 0; tn < 4u; ++tn) vc[it][tn] = static_cast<float>(static_cast<bfloat16_t>(er[it * 128u + lane * 4u + tn]));
// The rows as markov_step.metal sums them (MLX's gemv_<T>_bm8_bn1_sm1_sn32_tm4_tn4 over this rank's rows: a row's sum
// does not depend on how many rows the matrix has), plus the logits row in f32, and the threadgroup's best.
const uint gs = tg * SGN + sg;
float bv = -metal::numeric_limits<float>::infinity();
uint bi = DSV41_MK_NONE;
for (uint q = gs; q < Q; q += NS) {
  const uint r0 = 4u * (((KC & 1u) != 0u) ? (Q - 1u - q) : q);
  const device bfloat16_t* mr = mh + ulong(r0) * RC;
  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint it = 0; it < NI; ++it) {
    for (uint tm = 0; tm < 4u; ++tm) {
      bfloat16_t inter[4];
      for (uint tn = 0; tn < 4u; ++tn) inter[tn] = mr[tm * RC + it * 128u + lane * 4u + tn];
      for (uint tn = 0; tn < 4u; ++tn) result[tm] += inter[tn] * vc[it][tn];
    }
  }
  for (uint tm = 0; tm < 4u; ++tm)
    for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += metal::simd_shuffle_down(result[tm], sn);
  if (lane == 0) {
    for (uint tm = 0; tm < 4u; ++tm) {
      const float v = lg[KC * VC + r0 + tm] + static_cast<float>(static_cast<bfloat16_t>(result[tm]));
      if (dsv41_mk_better(v, r0 + tm, bv, bi)) {
        bv = v;
        bi = r0 + tm;
      }
    }
  }
}
if (lane == 0) {
  t_v[sg] = bv;
  t_i[sg] = bi;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0) {
  bv = lane < SGN ? t_v[lane] : -metal::numeric_limits<float>::infinity();
  bi = lane < SGN ? t_i[lane] : DSV41_MK_NONE;
  dsv41_mk_simd_best(bv, bi);
  if (lane == 0) {
    pout[2u * tg] = as_type<uint>(bv);
    pout[2u * tg + 1u] = bi;
  }
}
