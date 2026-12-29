threadgroup T made[32];
const float v = simd_sum(acc[0]);
if (lane == 0) made[n % 32] = T(v);
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (thread_index_in_threadgroup != 0) return;
const uint at = threadgroup_position_in_grid.y * 32;
for (uint j = 0; j < 32; j += 2) mlxserve_ring_put(y + at + j, made[j], made[j + 1]);
mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.y);
