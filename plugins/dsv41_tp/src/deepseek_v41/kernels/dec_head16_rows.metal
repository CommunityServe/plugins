// dec_head16_rows: y [R, N] f32 = x [R, K] w [N, K]^T, both BF16, for a few rows: the pack's own head. Every sum runs in f32 and leaves as it is, for a
// BF16 score of 16 to 32 has steps of an eighth. A simdgroup: C columns, H times 4 inputs a lane and turn; the rows share the weights' reads. C and H keep
// the live numbers under 80.
#pragma METAL fp contract(off)
constexpr int C = R > 4 ? 1 : R > 2 ? 2 : 4, H = R > 4 ? 1 : 2;
const int lane = int(thread_index_in_simdgroup);
const int n0 = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * C;
float4 acc[C][R];
#pragma unroll
for (int c = 0; c < C; ++c)
#pragma unroll
  for (int r = 0; r < R; ++r) acc[c][r] = float4(0.0f);
for (int k = lane * 4 * H; k < K; k += 128 * H) {
  float4 v[R][H];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int h = 0; h < H; ++h) v[r][h] = float4(((const device bfloat4*)(x + r * K + k))[h]);
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const device bfloat4* wp = (const device bfloat4*)(w + size_t(n0 + c) * K + k);
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float4 a = float4(wp[h]);
#pragma unroll
      for (int r = 0; r < R; ++r) acc[c][r] = metal::fma(a, v[r][h], acc[c][r]);
    }
  }
}
#pragma unroll
for (int c = 0; c < C; ++c)
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float s = simd_sum((acc[c][r].x + acc[c][r].y) + (acc[c][r].z + acc[c][r].w));
    if (lane == 0) y[size_t(r) * N + n0 + c] = s;
  }
