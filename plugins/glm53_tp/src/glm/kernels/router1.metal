// copied_from: mlx-serve src/plugins/glm5_next/kernels/router1.metal at b41c29277.
const uint lane = thread_index_in_simdgroup;
const uint row = thread_position_in_grid.x / 32;
// Match MLX GEMV's four adjacent elements per lane and shuffle-down fold.
float a[ROWS] = {};
for (uint c = lane * 4; c < WIDTH; c += 128) {
    const float4 m = *(const device float4*)(w + row * WIDTH + c);
    for (uint r = 0; r < ROWS; ++r) {
        const float4 v = float4(*(const device metal::vec<T, 4>*)(x + r * WIDTH + c));
        for (uint j = 0; j < 4; ++j) a[r] += m[j] * v[j];
    }
}
for (uint r = 0; r < ROWS; ++r) {
    for (ushort n = 16; n >= 1; n >>= 1) a[r] += simd_shuffle_down(a[r], n);
    if (lane == 0) out[r * EXPERTS + row] = a[r];
}
