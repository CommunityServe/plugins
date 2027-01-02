//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/markov_shard_best.metal and markov_shard_final.metal at 60ae12c3 (adapted to three-word gathers).
// Reduce the rank's (score, id) pairs. The same 512 threads compute the
// confidence logit for the plugin's [score, id, confidence] gather.
const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
constexpr uint NTC = uint(NT);
threadgroup float t_v[16];
threadgroup uint t_i[16];
float bv = -metal::numeric_limits<float>::infinity();
uint bi = DSV41_MK_NONE;
for (uint j = tid; j < NTC; j += 512u) {
  const float v = as_type<float>(pin[2u * j]);
  const uint ix = pin[2u * j + 1u];
  if (dsv41_mk_better(v, ix, bv, bi)) {
    bv = v;
    bi = ix;
  }
}
dsv41_mk_simd_best(bv, bi);
if (lane == 0) {
  t_v[sg] = bv;
  t_i[sg] = bi;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0) {
  bv = lane < 16u ? t_v[lane] : -metal::numeric_limits<float>::infinity();
  bi = lane < 16u ? t_i[lane] : DSV41_MK_NONE;
  dsv41_mk_simd_best(bv, bi);
  if (lane == 0) {
    best[0] = metal::isnan(bv) ? NAN : bv;
    best[1] = static_cast<float>(bi) + static_cast<float>(LO);
  }
}

// MLX's dot-product order, with activation and embedding rows still separate.
threadgroup float smem[16];
constexpr uint DC = uint(D), RC = uint(R), k = uint(K);
const uint prev = pin[2u * NTC];
const device bfloat16_t* hr = hout + ulong(k) * DC;
const device bfloat16_t* er = emb + ulong(prev) * RC;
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
if (tid < 16u) {
  sum = smem[tid];
  sum = metal::simd_sum(sum);
  if (tid == 0) best[2] = sum + 0.0f;
}
