// Converts I8-H64-B64F intermediate activations YQ [N, K] int8 + YS [N, K/64] f32
// into row-scaled I8-H64-RF YQ_RF [N, K] int8 + YS_RF [N] f32 using 16B coalesced uint4 I/O.
// 32 rows per 256-thread TG (4 rows/simdgroup for scale reduce; 32 * (K/16) flat coalesced uint4 loop -> zero idle lanes at K=1152, zero loop div).
// Template args: K (multiple of 64, K/64 <= 32). Grid (((N + 31) / 32) * 256, 1, 1), Threadgroup (256, 1, 1).
constexpr uint NG = uint(K) / 64u;
constexpr uint C_PER_ROW = uint(K) / 16u;
static_assert(K % 64 == 0 && NG <= 32, "K must be multiple of 64 with <= 32 blocks");
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const int n = YQ_shape[0];
const int base_row = int(threadgroup_position_in_grid.x) * 32;
if (base_row >= n) return;
const int active_rows = min(32, n - base_row);

// Pad columns to avoid 32-way threadgroup memory bank conflicts on [lr][blk].
threadgroup float tg_ratio[32][33];

const size_t ys_s = size_t(YS_strides[0]);
#pragma clang loop unroll(full)
for (uint sub = 0u; sub < 4u; ++sub) {
  const int lr = int(sg * 4u + sub);
  if (lr < active_rows) {
    const int row = base_row + lr;
    const device float* ys_row = YS + size_t(row) * ys_s;
    const float sv = (lane < NG) ? ys_row[lane] : 0.0f;
    const float row_max = max(simd_max(sv), 1.0e-20f);
    if (lane == 0u) YS_RF[row] = row_max;
    const float inv_row = 1.0f / row_max;
    if (lane < NG) tg_ratio[lr][lane] = sv * inv_row;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const size_t yq_s = size_t(YQ_strides[0]);
const uint total_u4 = uint(active_rows) * C_PER_ROW;
constexpr uint STEP_R = 256u / C_PER_ROW;
constexpr uint STEP_C = 256u % C_PER_ROW;
uint lr = tid / C_PER_ROW;
uint c = tid - lr * C_PER_ROW;
if (yq_s == size_t(K)) {
  const device uint4* src_flat = (const device uint4*)(YQ + size_t(base_row) * size_t(K));
  device uint4* dst_flat = (device uint4*)(YQ_RF + size_t(base_row) * size_t(K));
  if (active_rows == 32 && K == 1152) {
    #pragma clang loop unroll(full)
    for (int it = 0; it < 9; ++it) {
      const uint idx = tid + uint(it) * 256u;
      const uint4 v = src_flat[idx];
      const float ratio = tg_ratio[lr][c >> 2u];
      uint4 out_u;
#pragma clang loop unroll(full)
      for (int wi = 0; wi < 4; ++wi) {
        const float4 qf = max(rint(float4(as_type<char4>(v[wi])) * ratio), float4(-127.0f));
        out_u[wi] = as_type<uint>(char4(int4(qf)));
      }
      dst_flat[idx] = out_u;
      lr += STEP_R;
      c += STEP_C;
      const uint wrap = uint(c >= C_PER_ROW);
      c -= wrap * C_PER_ROW;
      lr += wrap;
    }
  } else {
    for (uint idx = tid; idx < total_u4; idx += 256u) {
      const uint4 v = src_flat[idx];
      const float ratio = tg_ratio[lr][c >> 2u];
      uint4 out_u;
#pragma clang loop unroll(full)
      for (int wi = 0; wi < 4; ++wi) {
        const float4 qf = max(rint(float4(as_type<char4>(v[wi])) * ratio), float4(-127.0f));
        out_u[wi] = as_type<uint>(char4(int4(qf)));
      }
      dst_flat[idx] = out_u;
      lr += STEP_R;
      c += STEP_C;
      const uint wrap = uint(c >= C_PER_ROW);
      c -= wrap * C_PER_ROW;
      lr += wrap;
    }
  }
} else {
  for (uint idx = tid; idx < total_u4; idx += 256u) {
    const int row = base_row + int(lr);
    const device uint4* src_u4 = (const device uint4*)(YQ + size_t(row) * yq_s);
    device uint4* dst_u4 = (device uint4*)(YQ_RF + size_t(row) * size_t(K));
    const uint4 v = src_u4[c];
    const float ratio = tg_ratio[lr][c >> 2u];
    uint4 out_u;
#pragma clang loop unroll(full)
    for (int wi = 0; wi < 4; ++wi) {
      const float4 qf = max(rint(float4(as_type<char4>(v[wi])) * ratio), float4(-127.0f));
      out_u[wi] = as_type<uint>(char4(int4(qf)));
    }
    dst_u4[c] = out_u;
    lr += STEP_R;
    c += STEP_C;
    const uint wrap = uint(c >= C_PER_ROW);
    c -= wrap * C_PER_ROW;
    lr += wrap;
  }
}
