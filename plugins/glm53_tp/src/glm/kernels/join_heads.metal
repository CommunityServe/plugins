// copied_from: mlx-serve src/plugins/glm5_next/kernels/join_heads.metal at b41c29277.
// Each SIMD group reads one head's weight rows in MLX's one-vector order.
constexpr uint outputs = R <= 4 ? 4 : (R <= 8 ? 2 : 1);
const uint lane = thread_index_in_simdgroup;
const uint head = threadgroup_position_in_grid.y;
const uint first = (threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup) * outputs;
const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(weight + head * N * K);
float sums[R][outputs] = {};
for (uint c = lane; c < K / 4; c += 32) {
    float4 v[R];
    for (uint r = 0; r < R; ++r)
        v[r] = float4(x4[(r * 32 + head) * (K / 4) + c]);
    for (uint j = 0; j < outputs; ++j) {
        const float4 q = float4(w4[(first + j) * (K / 4) + c]);
        for (uint r = 0; r < R; ++r)
            for (uint i = 0; i < 4; ++i)
                sums[r][j] += q[i] * v[r][i];
    }
}
for (uint r = 0; r < R; ++r) {
    for (uint j = 0; j < outputs; ++j) {
        float s = sums[r][j];
        for (ushort d = 16; d > 0; d >>= 1)
            s += simd_shuffle_down(s, d);
        if (lane == 0) out[(r * 32 + head) * N + first + j] = bfloat(s);
    }
}
