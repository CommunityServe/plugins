// copied_from: mlx-serve src/plugins/glm5_next/kernels/bf16_rows.metal at b41c29277.
// MLX GEMV order within each row. A dot or a subtotal changes the BF16 result.
const uint lane = thread_index_in_simdgroup;
constexpr uint outputs = R <= 4 ? 4 : (R <= 8 ? 2 : 1);
const uint first = outputs * (threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup);
const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(weight);
float sums[R][outputs] = {};
for (uint col = lane; col < K / 4; col += 32) {
    float4 v[R];
    for (uint r = 0; r < R; ++r)
        v[r] = float4(x4[r * (K / 4) + col]);
    for (uint j = 0; j < outputs; ++j) {
        const float4 w = float4(w4[(first + j) * (K / 4) + col]);
        for (uint r = 0; r < R; ++r)
            for (uint i = 0; i < 4; ++i)
                sums[r][j] += w[i] * v[r][i];
    }
}
for (uint r = 0; r < R; ++r) {
    for (uint j = 0; j < outputs; ++j) {
        float s = sums[r][j];
        for (ushort d = 16; d > 0; d >>= 1)
            s += simd_shuffle_down(s, d);
        if (lane == 0) out[r * N + first + j] = bfloat(s);
    }
}
