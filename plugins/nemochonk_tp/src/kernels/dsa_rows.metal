// A threadgroup is one head of one new row of one user. Each sum runs in the order of MLX's `sdpa_vector`, so a row's
// bits do not depend on what else the launch holds.
constexpr int HD = 256, SG = 32, EPT = HD / 32;
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
const int group = int(threadgroup_position_in_grid.x);
const int head = group % HEADS, row = group / HEADS % ROWS, slot = group / (HEADS * ROWS);
// Groups past the last user only fill the grid (`gdpDecodeGroups`).
if (slot >= meta[2 * SLOTS]) return;
const int seen = meta[slot] + row;
const bool sparse = meta[SLOTS + slot] != 0;
const int n = sparse ? TOPK : seen;
const device bfloat16_t* keys = PICK(keys);
const device bfloat16_t* values = PICK(values);
const device uint* picks = PICK(picks) + (sparse ? row * TOPK : 0);
const int at = (slot * ROWS + row) * HEADS + head;

float qv[EPT], o[EPT];
for (int i = 0; i < EPT; ++i) {
  qv[i] = as_type<float>(SCALE) * float(q[at * HD + lane * EPT + i]);
  o[i] = 0.0f;
}
float top = -FLT_MAX, total = 0.0f;
for (int i = sg; i < n; i += SG) {
  const int p = sparse ? int(picks[i]) : i;
  if (p >= seen) continue;
  const device bfloat16_t* k = keys + long(p) * KEY_COLS + lane * EPT;
  const device bfloat16_t* v = values + long(p) * HD + lane * EPT;
  float score = 0.0f;
  for (int j = 0; j < EPT; ++j) score += qv[j] * float(k[j]);
  score = simd_sum(score);
  const float peak = metal::max(top, score);
  const float keep = metal::fast::exp(top - peak);
  const float e = metal::fast::exp(score - peak);
  top = peak;
  total = total * keep + e;
  for (int j = 0; j < EPT; ++j) o[j] = o[j] * keep + e * float(v[j]);
}

threadgroup float part[SG * 32], tops[SG], totals[SG];
if (lane == 0) {
  tops[sg] = top;
  totals[sg] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float mine = tops[lane];
const float f = metal::fast::exp(mine - simd_max(mine));
const float all = simd_sum(totals[lane] * f);
for (int i = 0; i < EPT; ++i) {
  part[lane * 32 + sg] = o[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[i] = simd_sum(part[sg * 32 + lane] * f);
  o[i] = all == 0 ? o[i] : o[i] / all;
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (lane == 0) for (int i = 0; i < EPT; ++i) out[at * HD + sg * EPT + i] = bfloat16_t(o[i]);
