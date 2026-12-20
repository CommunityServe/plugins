// @qs_write_inputs: none
// Batched final reduction + confidence head for DSpark Markov chain across N concurrent streams.
// Grid: (512, B, N), TG: (512, 1, 1). 0-ULP identical to `markov_final.metal` per stream.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup, k = threadgroup_position_in_grid.y;
const uint b_idx = threadgroup_position_in_grid.z;
constexpr uint NTC = uint(NT), DC = uint(D), RC = uint(R), BC = uint(B);
threadgroup float t_v[16];
threadgroup uint t_i[16];
threadgroup uint t_tok;
threadgroup float smem[16];

const device uint* parts_b = parts + ulong(b_idx) * ulong(BC) * ulong(NTC) * 2u;
const uint tok = dsv41_mk_tg_best<512u>(parts_b + 2u * k * NTC, NTC, tid, lane, sg, t_v, t_i, &t_tok);
if (tid == 0) toks[ulong(b_idx) * ulong(BC) + ulong(k)] = int(tok);
if (CONF != 0) {
  const uint prev = k == 0u ? uint(t1[b_idx]) : dsv41_mk_tg_best<512u>(parts_b + 2u * (k - 1u) * NTC, NTC, tid, lane, sg, t_v, t_i, &t_tok);
  const device H* hr = hout + (ulong(b_idx) * ulong(BC) + ulong(k)) * DC;
  const device E* er = emb + ulong(prev) * RC;
  constexpr int NN = int(DC + RC);
  const int start = int(sg) * 1024 + int(lane) * 4;
  float4 c = 0.0f;
  for (int i = 0; i < 32; i += 4) {
    const int idx = start + i * 32;
    if (idx + 4 <= NN) {
      float4 av;
      for (int j = 0; j < 4; ++j) av[j] = idx + j < int(DC) ? static_cast<float>(hr[idx + j]) : static_cast<float>(er[idx + j - int(DC)]);
      c += av * *reinterpret_cast<const device float4*>(cw + idx);
    } else {
      for (int j = 0; j < 4; ++j) {
        const int nidx = idx + j;
        if (nidx < NN) c[j & 3] += (nidx < int(DC) ? static_cast<float>(hr[nidx]) : static_cast<float>(er[nidx - int(DC)])) * cw[nidx];
      }
    }
  }
  float sum = c[0] + c[1] + c[2] + c[3];
  sum = metal::simd_sum(sum);
  if (lane == 0) smem[sg] = sum;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    sum = (lane < 16u) ? smem[lane] : 0.0f;
    sum = metal::simd_sum(sum);
    if (lane == 0u) conf[ulong(b_idx) * ulong(BC) + ulong(k)] = sum + 0.0f;
  }
}
