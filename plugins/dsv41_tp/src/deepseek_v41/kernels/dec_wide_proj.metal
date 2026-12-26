// dec_wide_proj: y [G, R, N] = x [G, R, K] times the mxfp8 rows w [G, N, K], for the rows of a wide round. A group: 32 rows
// against 32 columns, K in SPLIT parts, a simdgroup each, added at the end. The row tiles of a column block lie side by
// side, so they share its weights' reads. A block's scale is a power of two and multiplies the block's sums, not its weights:
// the products are the ones of the decoded weights, only the order of the sum differs.
const uint lane = thread_index_in_simdgroup, part = simdgroup_index_in_threadgroup;
const uint R = x_shape[1], tiles = (R + 31) / 32;
const uint gid = threadgroup_position_in_grid.x;
const uint r0 = gid % tiles * 32, cols = gid / tiles, g = cols / (uint(N) / 32), n0 = cols % (uint(N) / 32) * 32;
const uint live = min(32u, R - r0);
constexpr uint WORDS = uint(K) / 128;  // four scales each
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3), fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const size_t first = size_t(g) * N + n0;
const device half* xp = x + (size_t(g) * R + r0) * K;
const device uchar* wp = (const device uchar*)w + first * K;
const device uchar4* sp[8];
#pragma unroll
for (uint j = 0; j < 8; ++j) sp[j] = (const device uchar4*)(scales + (first + j / 4 * 16 + fn + j % 4) * (K / 32));
threadgroup float side[SPLIT > 1 ? SPLIT * 1024 : 1];
float acc[32] = {};
for (uint q = part * WORDS / SPLIT; q < (part + 1) * WORDS / SPLIT; ++q) {
  uchar4 e[8];
#pragma unroll
  for (uint j = 0; j < 8; ++j) e[j] = sp[j][q];
#pragma unroll
  for (uint b = 0; b < 4; ++b) {
    float c[32] = {};
    const uint k0 = 128 * q + 32 * b;
    if (live > 16) dec_wide_dot<32>(xp + k0, wp + k0, K, live, c);
    else dec_wide_dot<16>(xp + k0, wp + k0, K, live, c);
    float s[8];
#pragma unroll
    for (uint j = 0; j < 8; ++j) s[j] = as_type<float>(e[j][b] == 0 ? 0x400000u : uint(e[j][b]) << 23);
#pragma unroll
    for (uint i = 0; i < 32; ++i) acc[i] += c[i] * s[(i / 8) % 2 * 4 + i % 4];
  }
}
if (SPLIT > 1) {
#pragma unroll
  for (uint i = 0; i < 32; ++i) side[part * 1024 + lane * 32 + i] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part != 0) return;
#pragma unroll
  for (uint i = 0; i < 32; ++i)
    for (uint p = 1; p < uint(SPLIT); ++p) acc[i] += side[p * 1024 + lane * 32 + i];
}
#pragma unroll
for (uint i = 0; i < 32; ++i) {
  const uint r = fm + 8 * (i / 16 * 2 + (i % 8) / 4);
  if (r < live) y[(size_t(g) * R + r0 + r) * N + n0 + (i / 8) % 2 * 16 + fn + i % 4] = T(acc[i]);
}
