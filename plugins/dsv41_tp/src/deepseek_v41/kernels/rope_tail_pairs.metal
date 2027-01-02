//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/rope_tail_pairs.metal at 60ae12c3 (imports rewired to the plugin kit).
// rope_tail_only.metal by rope pair: thread (p, row) ropes pair p of the row's every head. The angle depends on the row
// and the pair only, so its cos and sin are made once for the HH heads; each channel is rope_tail_only's statement on
// the same operands, so the same words, `out` [rows, HH, RD].
const int p = int(thread_position_in_grid.x), row = int(thread_position_in_grid.y);
const int D = x_shape[x_ndim - 1];
const int head = D - RD;
if (p >= RD / 2) return;
const float theta = scal[0] * float(row + off) * (1.0f / periods[p]);
const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
for (int h = 0; h < HH; ++h) {
  const size_t t = size_t(row) * HH + h;
  const size_t b = t * D + head + 2 * p;
  const float x1 = float(x[b]), x2 = float(x[b + 1]);
  #pragma clang loop unroll(full)
  for (int k = 0; k < 2; ++k) {
    const float r = float(T(k == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    out[t * RD + 2 * p + k] = OT(T(r));
  }
}
