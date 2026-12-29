threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi != 0 || lane != 0) return;
for (uint j = 0; j < uint(2 * NC); j += 2) mlxserve_ring_put(out + d0 + j, made[j], made[j + 1]);
mlxserve_ring(out_fence_ring, out_fence_ring_value, threadgroups_per_grid.x);
