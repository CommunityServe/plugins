// copied_from: mlx-serve src/plugins/glm5_next/kernels/combine.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
// MLX col_reduce_small folds up to eight rounded products in slot order.
const uint row = thread_position_in_grid.y;
const uint col = thread_position_in_grid.x;
const uint width = threads_per_grid.x;
float4 total = 0.0f;
#pragma unroll
for (uint j = 0; j < TOP; ++j) {
    const uint slot = row * TOP + j;
    const float4 product = ((const device float4*)down)[slot * width + col] * weights[slot];
    total = product + total;
}
const uint i = row * width + col;
((device metal::vec<T, 4>*)out)[i] = metal::vec<T, 4>(total + ((const device float4*)shared)[i]);
