// dec_wo_a_heads: the merge of dec_wo_a.metal in a launch of its own, for a product on the matrix units behind it. A threadgroup has one head of one
// row, a thread two neighbouring channels: the splits' sum over their total, the inverse rope, bf16, stored as half in wo_a's [group, row, K] order.
const int h = int(threadgroup_position_in_grid.x), m = int(threadgroup_position_in_grid.y), p = int(thread_index_in_threadgroup);
const uint base = (uint(m) * H + h) * S;
float mx = sink[h];
for (int j = 0; j < S; ++j) mx = metal::max(mx, pm[base + j]);
float total = metal::exp(sink[h] - mx);
float2 o = float2(0.0f);
for (int j = 0; j < S; ++j) {
  const float wj = pl[base + j] > 0.0f ? metal::exp(pm[base + j] - mx) : 0.0f;
  total += pl[base + j] * wj;
  o += ((const device float2*)(pacc + (base + j) * D))[p] * wj;
}
o *= 1.0f / total;
if (p >= (D - RD) / 2) {
  // EACH: a position a row; else the rows follow the first one's.
  const float t0 = float(EACH ? meta[m] : meta[0] + m) * (1.0f / periods[p - (D - RD) / 2]);
  const float c0 = metal::fast::cos(t0), n0 = metal::fast::sin(t0);
  o = float2(o.x * c0 - o.y * n0, o.x * n0 + o.y * c0);
}
device half* y = out + (size_t(h / HPG) * pacc_shape[0] + m) * (HPG * D) + (h % HPG) * D + 2 * p;
y[0] = half(float(bfloat(o.x)));
y[1] = half(float(bfloat(o.y)));
