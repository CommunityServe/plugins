// expert_sum: out[r] = [sum_j wts[r, j] parts[r, j], silu(shared gate) * shared up], N latent numbers and the NS of the shared expert:
// the input of the one product that ends the block. `sh` [R, 2 NS] is the shared expert's gate and then its up. `parts` lie by slot, or
// (SORTED) by expert, a slot's where `place` says.
const uint d = thread_position_in_grid.x * 4, r = thread_position_in_grid.y;
float4 y = 0.0f;
if (d < uint(N)) {
  for (uint j = 0; j < uint(TOPK); ++j) {
    const size_t slot = r * uint(TOPK) + j;
    y = fma(float4(wts[slot]), float4(*(const device vec<bfloat, 4>*)(parts + (SORTED ? size_t(place[slot]) : slot) * N + d)), y);
  }
} else {
  const device bfloat* g = sh + size_t(r) * (2 * NS) + (d - N);
  for (int i = 0; i < 4; ++i) {
    const float v = float(g[i]);
    y[i] = v / (1.0f + metal::precise::exp(-v)) * float(g[NS + i]);
  }
}
*(device vec<bfloat, 4>*)(out + size_t(r) * (N + NS) + d) = vec<bfloat, 4>(y);
