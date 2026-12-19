// @qs_write_inputs: none
// Batched step K of the DSpark draft's Markov chain across N concurrent streams (`grid.y = lane b_idx`).
// 0-ULP identical to `markov_step.metal` per lane while avoiding 6× [N, V] f32 materialization and keeping `mh` SLC-hot.
//   lg   f32 [N, B_BLK, V]: draft head logits
//   emb  E [V_emb, R], mh T [V, R]: markov_embed and markov_head
//   t1   int32 [N]: token before step 0 per stream
//   pin  uint32 [N * K * NT * 2]: steps 0..K-1's pairs per stream (placeholder at K = 0)
//   pout uint32 [N * (K + 1) * NT * 2]: pin + this step's pairs per stream
//   row  f32 [N, V] with KEEP (else [1])
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup, tg = threadgroup_position_in_grid.x;
const uint b_idx = threadgroup_position_in_grid.y;
constexpr uint SGN = 8u;
constexpr uint NTC = uint(NT), KC = uint(K), VC = uint(V), RC = uint(R), BBC = uint(B_BLK);
constexpr uint Q = VC / 4u;
constexpr uint NS = NTC * SGN;
constexpr uint NI = RC / 128u;
threadgroup float t_v[SGN];
threadgroup uint t_i[SGN];
threadgroup uint t_tok;

const device float* lg_b = lg + ulong(b_idx) * ulong(BBC) * ulong(VC);
const device uint* pin_b = pin + ulong(b_idx) * ulong(KC) * ulong(NTC) * 2u;
device uint* pout_b = pout + ulong(b_idx) * ulong(KC + 1u) * ulong(NTC) * 2u;
device float* row_b = row + ulong(b_idx) * ulong(VC);

if (tid < 2u * KC) pout_b[2u * ((tid >> 1) * NTC + tg) + (tid & 1u)] = pin_b[2u * ((tid >> 1) * NTC + tg) + (tid & 1u)];
uint prev;
if (KC == 0u) {
  prev = uint(t1[b_idx]);
} else {
  prev = dsv41_mk_tg_best<SGN * 32u>(pin_b + 2u * (KC - 1u) * NTC, NTC, tid, lane, sg, t_v, t_i, &t_tok);
}
const device E* er = emb + ulong(prev) * RC;
float vc[NI][4];
for (uint it = 0; it < NI; ++it)
  for (uint tn = 0; tn < 4u; ++tn) vc[it][tn] = static_cast<float>(static_cast<T>(er[it * 128u + lane * 4u + tn]));

const uint gs = tg * SGN + sg;
float bv = -metal::numeric_limits<float>::infinity();
uint bi = DSV41_MK_NONE;
for (uint q = gs; q < Q; q += NS) {
  const uint r0 = 4u * ((ZZ != 0 && (KC & 1u) != 0u) ? (Q - 1u - q) : q);
  const device T* mr = mh + ulong(r0) * RC;
  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint it = 0; it < NI; ++it) {
    for (uint tm = 0; tm < 4u; ++tm) {
      T inter[4];
      for (uint tn = 0; tn < 4u; ++tn) inter[tn] = mr[tm * RC + it * 128u + lane * 4u + tn];
      for (uint tn = 0; tn < 4u; ++tn) result[tm] += inter[tn] * vc[it][tn];
    }
  }
  for (uint tm = 0; tm < 4u; ++tm)
    for (ushort sn = 16; sn >= 1; sn >>= 1) result[tm] += metal::simd_shuffle_down(result[tm], sn);
  if (lane == 0) {
    for (uint tm = 0; tm < 4u; ++tm) {
      const float v = lg_b[KC * VC + r0 + tm] + static_cast<float>(static_cast<T>(result[tm]));
      if (KEEP != 0) row_b[r0 + tm] = v;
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
    pout_b[2u * (KC * NTC + tg)] = as_type<uint>(bv);
    pout_b[2u * (KC * NTC + tg) + 1u] = bi;
  }
}
