// copied_from: mlx-serve src/plugins/glm5_next/kernels/hc_materialize.metal@c60de411 (unchanged; HVAL is Hy4's).
const int k = int(thread_position_in_grid.x);
const uint row = thread_position_in_grid.y;
h[row * HC * D + k] = T(HVAL(k));
