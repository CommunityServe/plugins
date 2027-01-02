// y [R, N] = x [R, K] times the rows w [N, K], both BF16, summed in F32: the router of a wide round. A group: 32 rows against 32 columns, K in four
// parts, a simdgroup each, added at the end. The row tiles of a column block lie side by side, so they share its weights' reads. dsv41_tp's text.
constexpr uint SPLIT = 4;
const uint lane = thread_index_in_simdgroup, part = simdgroup_index_in_threadgroup;
const uint R = x_shape[0], tiles = (R + 31) / 32;
const uint gid = threadgroup_position_in_grid.x;
const uint r0 = gid % tiles * 32, n0 = gid / tiles * 32;
const uint live = min(32u, R - r0);
constexpr uint WORDS = uint(K) / 128;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const device bfloat* xp = x + size_t(r0) * K;
const device bfloat* wp = w + size_t(n0) * K;
threadgroup float side[SPLIT * 1024];
float acc[32] = {};
for (uint q = part * WORDS / SPLIT; q < (part + 1) * WORDS / SPLIT; ++q) {
#pragma unroll
  for (uint b = 0; b < 4; ++b) {
    float c[32] = {};
    const uint k0 = 128 * q + 32 * b;
    if (live > 16) router_dot<32>(xp + k0, wp + k0, K, live, c);
    else router_dot<16>(xp + k0, wp + k0, K, live, c);
#pragma unroll
    for (uint i = 0; i < 32; ++i) acc[i] += c[i];
  }
}
#pragma unroll
for (uint i = 0; i < 32; ++i) side[part * 1024 + lane * 32 + i] = acc[i];
threadgroup_barrier(mem_flags::mem_threadgroup);
if (part != 0) return;
#pragma unroll
for (uint i = 0; i < 32; ++i)
  for (uint p = 1; p < SPLIT; ++p) acc[i] += side[p * 1024 + lane * 32 + i];
#pragma unroll
for (uint i = 0; i < 32; ++i) {
  const uint r = fm + 8 * (i / 16 * 2 + (i % 8) / 4);
  if (r < live) y[size_t(r0 + r) * N + n0 + (i / 8) % 2 * 16 + fn + i % 4] = acc[i];
}
