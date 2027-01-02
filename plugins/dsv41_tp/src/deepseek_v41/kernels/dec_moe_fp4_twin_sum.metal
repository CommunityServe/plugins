//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_moe_fp4_twin_sum.metal at 60ae12c3.
// dec_moe_fp4_twin_sum: `dec_moe_fp4_down`'s close over the twin's parts: a row's TOPK + 1 slot sums added in slot
// order and rounded to T, then the hc expand into the next stream, one thread a (row, column).
const uint d = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (d >= uint(N)) return;
float s = 0.0f;
for (int j = 0; j <= TOPK; ++j) s += parts[(r * (TOPK + 1) + j) * N + d];
const float y = float(T(s));
for (int h = 0; h < HC; ++h) {
  float a = 0.0f;
  for (int j = 0; j < HC; ++j) a = metal::fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d]), a);
  out[(r * HC + h) * N + d] = T(metal::fma(post[r * HC + h], y, a));
}
