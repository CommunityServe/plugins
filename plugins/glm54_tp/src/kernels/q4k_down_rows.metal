// The kit's down_reduce over a Q4_K bank, for one to eight tokens: a simdgroup is one of a token's TOPK experts and does
// ROWS output rows, LPR lanes each; the experts' values meet in threadgroup memory and are summed by share, in order.
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.x;
const uint tok = threadgroup_position_in_grid.y;
threadgroup T vals[uint(TOPK) * uint(ROWS)];
const uint r = lane / uint(LPR);
const uint sub = lane % uint(LPR);
const size_t row = size_t(inds[size_t(tok) * TOPK + slot]) * H + tile * uint(ROWS) + r;
const device T* xr = act + (size_t(tok) * TOPK + slot) * I;
const device uint4* db = (const device uint4*)d_blocks;
float4 a = float4(0.0f);
// A lane reads every LPR-th word of its row, eight weights each.
for (int k = int(sub); k < I / 8; k += LPR) {
  const uint q = wd_q[row * (I / 8) + k];
  const float2 p = glm54_q4k(db, row * (I / 32) + k / 4);
  const device T* xk = xr + k * 8;
  a += float4(xk[0], xk[1], xk[2], xk[3]) * (float4((uint4(q) >> uint4(0, 4, 8, 12)) & 15u) * p.x + p.y);
  a += float4(xk[4], xk[5], xk[6], xk[7]) * (float4((uint4(q) >> uint4(16, 20, 24, 28)) & 15u) * p.x + p.y);
}
float acc = (a.x + a.y) + (a.z + a.w);
for (uint d = uint(LPR) / 2u; d >= 1u; d >>= 1u) acc += simd_shuffle_xor(acc, ushort(d));
if (sub == 0u) vals[slot * uint(ROWS) + r] = T(acc);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && lane < uint(ROWS)) {
  T total = T(0.0f);
  for (uint e = 0; e < uint(TOPK); ++e) {
    const T p = vals[e * uint(ROWS) + lane] * scores[size_t(tok) * TOPK + e];
    total = total + p;
  }
  y[size_t(tok) * H + tile * uint(ROWS) + lane] = total;
}
