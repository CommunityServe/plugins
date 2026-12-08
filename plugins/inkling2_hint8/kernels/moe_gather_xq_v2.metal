// Gathers prompt activation rows XQ [S, K] i8 and XS [S] f32 into contiguous expert-sorted rows
// XQ_OUT [N, K] i8 and XS_OUT [N] f32 via RMAP [N] u32 so `gate_up_rf_kernel` runs with MAP=0 and 0 staging SMEM.
//   MODE=1: 288-thread TG (9 simdgroups), 8 rows/TG (4 rows/pass x 72 cols, 2 uint4s/row/lane).
//   MODE=2: 288-thread TG (9 simdgroups), 4 rows/TG (2 rows/pass x 144 cols, 1 uint4/row/lane).
//   MODE=3: 256-thread TG (8 simdgroups), 8 rows/TG (1 simdgroup = 32 lanes per row), 0 SMEM, 0 barriers,
//           lane-0 RMAP/XS load + simd_broadcast, straight-line unrolled uint4 prefetch (5 loads/lane).
// Template args: K (2304), MODE (1, 2, or 3).
// Grid: MODE 1|2 -> (((N + R_TG - 1) / R_TG) * 288, 1, 1), TG (288, 1, 1);
//       MODE 3   -> (((N + 7) / 8) * 256, 1, 1), TG (256, 1, 1).
static_assert(K == 2304 && (MODE == 1 || MODE == 2 || MODE == 3), "moe_gather_xq_v2 requires K == 2304 and MODE 1|2|3");

const int n = RMAP_shape[0];

if (MODE == 3) {
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const int row = int(threadgroup_position_in_grid.x) * 8 + int(sg);
  if (row >= n) return;
  const uint src_lane = (lane == 0u) ? RMAP[row] : 0u;
  const uint src = simd_broadcast(src_lane, ushort(0));
  const float xs_val = (lane == 0u) ? XS[src] : 0.0f;
  const device uint4* s_ptr = (const device uint4*)(XQ + size_t(src) * size_t(K));
  device uint4* d_ptr = (device uint4*)(XQ_OUT + size_t(row) * size_t(K));
  const uint4 v0 = s_ptr[lane];
  const uint4 v1 = s_ptr[lane + 32u];
  const uint4 v2 = s_ptr[lane + 64u];
  const uint4 v3 = s_ptr[lane + 96u];
  const bool has_tail = (lane < 16u);
  const uint4 v4 = has_tail ? s_ptr[lane + 128u] : uint4(0);
  d_ptr[lane] = v0;
  d_ptr[lane + 32u] = v1;
  d_ptr[lane + 64u] = v2;
  d_ptr[lane + 96u] = v3;
  if (has_tail) {
    d_ptr[lane + 128u] = v4;
  }
  if (lane == 0u) {
    XS_OUT[row] = xs_val;
  }
  return;
}

constexpr uint R_TG = (MODE == 2) ? 4u : 8u;
const uint tid = thread_index_in_threadgroup;
const int base_row = int(threadgroup_position_in_grid.x) * int(R_TG);
if (base_row >= n) return;
const uint active_rows = uint(min(int(R_TG), n - base_row));

threadgroup uint tg_src[8];
if (tid < active_rows) {
  const uint sr = RMAP[base_row + int(tid)];
  tg_src[tid] = sr;
  XS_OUT[base_row + int(tid)] = XS[sr];
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (MODE == 1) {
  const uint sub_r = tid / 72u;
  const uint col = tid - sub_r * 72u;
  if (active_rows == 8u) {
    const uint r0 = sub_r;
    const uint r1 = 4u + sub_r;
    const device uint4* s0 = (const device uint4*)(XQ + size_t(tg_src[r0]) * size_t(K));
    const device uint4* s1 = (const device uint4*)(XQ + size_t(tg_src[r1]) * size_t(K));
    device uint4* d0 = (device uint4*)(XQ_OUT + size_t(base_row + int(r0)) * size_t(K));
    device uint4* d1 = (device uint4*)(XQ_OUT + size_t(base_row + int(r1)) * size_t(K));
    const uint4 v0 = s0[col];
    const uint4 v1 = s0[col + 72u];
    const uint4 v2 = s1[col];
    const uint4 v3 = s1[col + 72u];
    d0[col] = v0;
    d0[col + 72u] = v1;
    d1[col] = v2;
    d1[col + 72u] = v3;
  } else {
    for (uint w = 0u; w < 2u; ++w) {
      const uint lr = w * 4u + sub_r;
      if (lr < active_rows) {
        const device uint4* s_ptr = (const device uint4*)(XQ + size_t(tg_src[lr]) * size_t(K));
        device uint4* d_ptr = (device uint4*)(XQ_OUT + size_t(base_row + int(lr)) * size_t(K));
        const uint4 v0 = s_ptr[col];
        const uint4 v1 = s_ptr[col + 72u];
        d_ptr[col] = v0;
        d_ptr[col + 72u] = v1;
      }
    }
  }
} else {
  const uint sub_r = tid / 144u;
  const uint col = tid - sub_r * 144u;
  if (active_rows == 4u) {
    const uint r0 = sub_r;
    const uint r1 = 2u + sub_r;
    const device uint4* s0 = (const device uint4*)(XQ + size_t(tg_src[r0]) * size_t(K));
    const device uint4* s1 = (const device uint4*)(XQ + size_t(tg_src[r1]) * size_t(K));
    device uint4* d0 = (device uint4*)(XQ_OUT + size_t(base_row + int(r0)) * size_t(K));
    device uint4* d1 = (device uint4*)(XQ_OUT + size_t(base_row + int(r1)) * size_t(K));
    const uint4 v0 = s0[col];
    const uint4 v1 = s1[col];
    d0[col] = v0;
    d1[col] = v1;
  } else {
    for (uint w = 0u; w < 2u; ++w) {
      const uint lr = w * 2u + sub_r;
      if (lr < active_rows) {
        const device uint4* s_ptr = (const device uint4*)(XQ + size_t(tg_src[lr]) * size_t(K));
        device uint4* d_ptr = (device uint4*)(XQ_OUT + size_t(base_row + int(lr)) * size_t(K));
        d_ptr[col] = s_ptr[col];
      }
    }
  }
}
