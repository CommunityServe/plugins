// Gathers prompt activation rows XQ [S, K] i8 and XS [S] f32 into contiguous expert-sorted rows
// XQ_OUT [N, K] i8 and XS_OUT [N] f32 via RMAP [N] u32 so `gate_up_rf_kernel` runs with MAP=0 and 0 staging SMEM.
// 8 rows per 256-thread TG (1 simdgroup = 32 lanes per row) with 4x unrolled uint4 prefetch.
// Template args: K (multiple of 16). Grid (((N + 7) / 8) * 256, 1, 1), Threadgroup (256, 1, 1).
const int n = RMAP_shape[0];
const int row = int(threadgroup_position_in_grid.x) * 8 + int(simdgroup_index_in_threadgroup);
if (row >= n) return;
const uint lane = thread_index_in_simdgroup;
const uint src = RMAP[row];
const device uint4* s_ptr = (const device uint4*)(XQ + size_t(src) * size_t(K));
device uint4* d_ptr = (device uint4*)(XQ_OUT + size_t(row) * size_t(K));
constexpr uint N4 = uint(K / 16);
uint c = lane;
for (; c + 96u < N4; c += 128u) {
  const uint4 v0 = s_ptr[c];
  const uint4 v1 = s_ptr[c + 32u];
  const uint4 v2 = s_ptr[c + 64u];
  const uint4 v3 = s_ptr[c + 96u];
  d_ptr[c] = v0;
  d_ptr[c + 32u] = v1;
  d_ptr[c + 64u] = v2;
  d_ptr[c + 96u] = v3;
}
for (; c < N4; c += 32u) {
  d_ptr[c] = s_ptr[c];
}
if (lane == 0u) {
  XS_OUT[row] = XS[src];
}
