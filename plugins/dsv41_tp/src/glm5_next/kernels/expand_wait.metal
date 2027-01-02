if (thread_index_in_threadgroup == 0) mlxserve_wait(x_fence_wait, x_fence_wait_value, x_fence_wait_late);
threadgroup_barrier(metal::mem_flags::mem_device);
mlxserve_fence_system();
const float4 xv = float4(vec<T, 4>(mlxserve_wait_get(x, 4 * d4), mlxserve_wait_get(x, 4 * d4 + 1), mlxserve_wait_get(x, 4 * d4 + 2), mlxserve_wait_get(x, 4 * d4 + 3)));
