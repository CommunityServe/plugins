#pragma clang fp contract(off)
// The K experts of each token, read through `inverse` from expert order, widened, weighted and added in one launch.
// The rounding of the separate passes it stands for: no fused multiply-add, and MLX's order for a sum of under 32
// (eight lanes, then the lanes).
const size_t c = size_t(thread_position_in_grid.x) * 4;
const size_t n = size_t(thread_position_in_grid.y) * size_t(K);
float4 total = float4(0.0f);
for (int lane = 0; lane < min(K, 8); ++lane) {
  float4 part = float4(0.0f);
  for (int k = lane; k < K; k += 8) {
    const device T* row = rows + size_t(inverse[n + k]) * size_t(L) + c;
    part = part + float4(float(row[0]), float(row[1]), float(row[2]), float(row[3])) * weights[n + k];
  }
  total = total + part;
}
device float* o = out + size_t(thread_position_in_grid.y) * size_t(L) + c;
o[0] = total.x;
o[1] = total.y;
o[2] = total.z;
o[3] = total.w;
