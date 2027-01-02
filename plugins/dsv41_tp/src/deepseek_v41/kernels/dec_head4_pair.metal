// What a rank's half of the head reads of the other's while it runs. Behind the header of the kernels that ring and wait themselves.
#pragma METAL internals : enable
inline void head4_put(device float* at, float v) {
  *(volatile coherent(system) device uint*)at = as_type<uint>(v);
}
inline float head4_word(const device float* at) {
  return as_type<float>(*(const volatile coherent(system) device uint*)at);
}
// One look at the fence of `both`, no wait. Value 0: it did not cross, MLX has ordered the launches, and it is there.
inline bool head4_there(const device uint* fence, uint value) {
  if (value == 0u) return true;
  mlxserve_fence_system();
  if (*(const volatile coherent(system) device uint*)fence < value) return false;
  mlxserve_fence_system();
  return true;
}
// The higher of the ranks' `bar[0]`. One whose bound does not hold, or that has no leader, names no score that a column has to reach.
inline float head4_floor(const device float* both) {
  float most = -INFINITY;
  for (int r = 0; r < 2; ++r) {
    const float at = head4_word(both + 4 * r);
    if (head4_word(both + 4 * r + 1) >= 0.0f && at > most) most = at;
  }
  return most;
}
#pragma METAL internals : disable
