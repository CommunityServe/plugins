// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_sort.metal at b41c29277.
// Expand shared gate inputs once, copying both planes into expert order.
const uint i = thread_position_in_grid.x, j = thread_position_in_grid.y;
const uint row = order[j] / ROUTES;
const uint width = threads_per_grid.x, blocks = width / 8;
((device uint4*)y)[j * width + i] = ((const device uint4*)x)[row * width + i];
if (i < blocks) {
    y[(threads_per_grid.y * 32 + j) * blocks + i] = x[(x_shape[0] * 32 + row) * blocks + i];
}
#undef kernel
