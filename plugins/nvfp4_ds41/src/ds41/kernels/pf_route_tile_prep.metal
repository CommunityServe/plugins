// @qs_write_inputs: none
// Fused 1-launch Small-M MoE routing prep (`NVFP4_DS41_BATCH_ROUTE_FUSE=1`):
// Replaces 4 serial 1-TG launches (`prefill_route_hist` -> `pf_route_scan` -> `pf_route_scatter` -> `gather.scanTiles`)
// with a single deterministic 256-thread TG launch for `P <= 1024`, `E <= 512`.
// Zero atomics, 100% ascending-`i` stable scatter order (0-ULP bit-for-bit identical to the 4-launch chain).
// Template ints: E (<= 512), TOPK, BM.

const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint P = uint(flat_shape[0]);

threadgroup uint16_t p_e[1024];
threadgroup float p_w[1024];
threadgroup uint sg_sum[8];
threadgroup uint sg_off[8];
threadgroup uint half_tot;

for (uint i = tid; i < P; i += 256u) {
  const uint ev = flat[i];
  p_e[i] = uint16_t(ev < uint(E) ? ev : 0u);
  p_w[i] = wts[i];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const uint e0 = tid;
const uint e1 = tid + 256u;
const bool has0 = e0 < uint(E);
const bool has1 = e1 < uint(E);

// Step 1: Deterministic per-expert counts via hardware-broadcast SMEM scan (zero atomics).
uint c0 = 0u, c1 = 0u;
for (uint i = 0u; i < P; ++i) {
  const uint pe = uint(p_e[i]);
  c0 += uint(has0 && pe == e0);
  c1 += uint(has1 && pe == e1);
}

// Step 2: Exclusive prefix sum of pair counts `off0`, `off1` across 0..511.
uint off0 = 0u, off1 = 0u;
{
  const uint p0 = metal::simd_prefix_exclusive_sum(c0);
  if (lane == 31u) sg_sum[sg] = p0 + c0;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint s = (lane < 8u) ? sg_sum[lane] : 0u;
    const uint sp = metal::simd_prefix_exclusive_sum(s);
    if (lane < 8u) sg_off[lane] = sp;
    if (lane == 7u) half_tot = sp + s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  off0 = p0 + sg_off[sg];

  const uint p1 = metal::simd_prefix_exclusive_sum(c1);
  if (lane == 31u) sg_sum[sg] = p1 + c1;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint s = (lane < 8u) ? sg_sum[lane] : 0u;
    const uint sp = metal::simd_prefix_exclusive_sum(s);
    if (lane < 8u) sg_off[lane] = sp;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  off1 = half_tot + p1 + sg_off[sg];
}

// Step 3: Exclusive prefix sum of BM-tile counts `toff0`, `toff1` + emit `tiles` and `tcount`.
const uint nt0 = (c0 + uint(BM) - 1u) / uint(BM);
const uint nt1 = (c1 + uint(BM) - 1u) / uint(BM);
uint toff0 = 0u, toff1 = 0u;
{
  const uint p0 = metal::simd_prefix_exclusive_sum(nt0);
  if (lane == 31u) sg_sum[sg] = p0 + nt0;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint s = (lane < 8u) ? sg_sum[lane] : 0u;
    const uint sp = metal::simd_prefix_exclusive_sum(s);
    if (lane < 8u) sg_off[lane] = sp;
    if (lane == 7u) half_tot = sp + s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  toff0 = p0 + sg_off[sg];

  const uint p1 = metal::simd_prefix_exclusive_sum(nt1);
  if (lane == 31u) sg_sum[sg] = p1 + nt1;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint s = (lane < 8u) ? sg_sum[lane] : 0u;
    const uint sp = metal::simd_prefix_exclusive_sum(s);
    if (lane < 8u) sg_off[lane] = sp;
    if (lane == 7u) tcount[0] = half_tot + sp + s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  toff1 = half_tot + p1 + sg_off[sg];
}

for (uint k = 0u; k < nt0; ++k) {
  const uint ti = (toff0 + k) * 4u;
  tiles[ti + 0u] = off0 + k * uint(BM);
  tiles[ti + 1u] = e0;
  tiles[ti + 2u] = metal::min(uint(BM), c0 - k * uint(BM));
  tiles[ti + 3u] = 0u;
}
for (uint k = 0u; k < nt1; ++k) {
  const uint ti = (toff1 + k) * 4u;
  tiles[ti + 0u] = off1 + k * uint(BM);
  tiles[ti + 1u] = e1;
  tiles[ti + 2u] = metal::min(uint(BM), c1 - k * uint(BM));
  tiles[ti + 3u] = 0u;
}

// Step 4: Stable ascending-`i` scatter to `inv`, `sidx`, `rows`, `w_out`.
if (c0 > 0u || c1 > 0u) {
  uint r0 = 0u, r1 = 0u;
  for (uint i = 0u; i < P; ++i) {
    const uint pe = uint(p_e[i]);
    if (c0 > 0u && pe == e0) {
      const uint dst = off0 + r0++;
      inv[i] = dst;
      sidx[dst] = e0;
      rows[dst] = i / uint(TOPK);
      w_out[dst] = p_w[i];
    } else if (c1 > 0u && pe == e1) {
      const uint dst = off1 + r1++;
      inv[i] = dst;
      sidx[dst] = e1;
      rows[dst] = i / uint(TOPK);
      w_out[dst] = p_w[i];
    }
  }
}
