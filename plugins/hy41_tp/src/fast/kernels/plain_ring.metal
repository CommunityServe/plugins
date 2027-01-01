// As in the kit's rowqmv_ring. One thread per group puts every pair before ringing.
static_assert(R == 1, "only one row crosses");
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup != 0) return;
const uint first = threadgroup_position_in_grid.x * 2 * C;
for (int j = 0; j < 2 * C; j += 2) mlxserve_ring_put(y + first + j, block[j], block[j + 1]);
mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.x);
