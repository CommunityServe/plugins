if (role > uint((2 + HC) * HC) && sg < uint(GE)) {
  // Asked for here, not behind the wait: volatile, and read again below.
  const volatile device uint4* early = (const volatile device uint4*)gw + ((role - uint((2 + HC) * HC) - 1u) * GE + sg) * (DD / 8) + lane;
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) { const uint4 asked = early[32 * j]; (void)asked; }
}
if (tid == 0) mlxserve_wait(y_fence_wait, y_fence_wait_value, y_fence_wait_late);
threadgroup_barrier(metal::mem_flags::mem_device);
mlxserve_fence_system();
