// sum_wait: the beginning of a launch that waits itself for `y`, one row of the ranks' sum, BF16 [1, D]. Each threadgroup looks for the link's word,
// then takes the row past the caches into memory of its own, `landed`, once: nothing of the launch may read `y` in any other way.
if (thread_index_in_threadgroup == 0) mlxserve_wait(y_fence_wait, y_fence_wait_value, y_fence_wait_late);
threadgroup_barrier(metal::mem_flags::mem_device);
mlxserve_fence_system();
threadgroup bfloat4 landed4[D / 4];
for (uint i = thread_index_in_threadgroup; i < uint(D / 4); i += threads_per_threadgroup.x)
  landed4[i] = bfloat4(mlxserve_wait_get(y, 4 * i), mlxserve_wait_get(y, 4 * i + 1), mlxserve_wait_get(y, 4 * i + 2), mlxserve_wait_get(y, 4 * i + 3));
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const threadgroup bfloat* landed = (const threadgroup bfloat*)landed4;
