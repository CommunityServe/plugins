// Three-pass GPU counting sort for MoE routing (replaces 2x GPU argsort per visit when E <= MAXE).
// PARAMS: { N, E, TOPK, B }. B threadgroups (blocks) of pairs: 64, or PARAMS[3] when DYN_BLOCKS != 0 (ROUTE_SORT_BLOCKS).
// PASS 1: Histogram [B, E] of FLAT [N] u32 over B threadgroups. Grid (B * 256, 1, 1), TG (256, 1, 1).
// PASS 2: Exclusive prefix sum across blocks then experts -> BOFF [B, E] u32. Grid (128, 1, 1), TG (128, 1, 1).
// PASS 3: Scatter sorted SEL [N] u32, TOKEN [N] u32, and inverse permutation INV [N] u32 (plus ORIG [N] u32, each sorted
// pair's pick position, when EMIT_ORIG != 0; ORD [N] u32 and RWTS [N] f32 when EMIT_ORD_WTS != 0). Grid (B * 256, 1, 1), TG (256, 1, 1).

#ifndef MAXE
#define MAXE 128
#endif
#ifndef EMIT_TILES
#define EMIT_TILES 0
#endif
#ifndef EMIT_ORIG
#define EMIT_ORIG 0
#endif
#ifndef DYN_BLOCKS
#define DYN_BLOCKS 0
#endif
#if DYN_BLOCKS == 0
constexpr uint B = 64u;
#endif
#ifndef EMIT_ORD_WTS
#define EMIT_ORD_WTS 0
#endif

#if PASS == 1

const uint N = uint(PARAMS[0]);
const uint E = uint(PARAMS[1]);
#if DYN_BLOCKS != 0
const uint B = uint(PARAMS[3]);
#endif
const uint tg = threadgroup_position_in_grid.x;
const uint lid = thread_index_in_threadgroup;
const uint chunk = (N + B - 1u) / B;
const uint start = min(tg * chunk, N);
const uint end = min(start + chunk, N);

threadgroup atomic_uint h[MAXE];
if (lid < E) {
  atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint p = start + lid; p < end; p += 256u) {
  const uint e = FLAT[p];
  if (e < E) {
    atomic_fetch_add_explicit(&h[e], 1u, memory_order_relaxed);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (lid < E) {
  BHIST[tg * E + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);
}

#elif PASS == 2

const uint E = uint(PARAMS[1]);
#if DYN_BLOCKS != 0
const uint B = uint(PARAMS[3]);
#endif
const uint e = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;

uint running = 0u;
if (e < E) {
  for (uint b = 0u; b < B; ++b) {
    const uint c = BHIST[b * E + e];
    BOFF[b * E + e] = running;
    running += c;
  }
}

const uint local = simd_prefix_exclusive_sum(running);
const uint stot = simd_sum(running);
threadgroup uint sg_tot[4];
if (lane == 0u) {
  sg_tot[sg] = stot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint sg_pref = 0u;
for (uint s_i = 0u; s_i < sg; ++s_i) {
  sg_pref += sg_tot[s_i];
}
const uint exp_base = sg_pref + local;
if (e < E) {
  for (uint b = 0u; b < B; ++b) {
    BOFF[b * E + e] += exp_base;
  }
}

#if EMIT_TILES != 0
static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128, "moe_route_sort EMIT_TILES requires BM 16|32|64|128");
const uint nt = (running + uint(BM) - 1u) / uint(BM);
const uint t_local = simd_prefix_exclusive_sum(nt);
const uint t_stot = simd_sum(nt);
threadgroup uint sg_tiles[4];
if (lane == 0u) {
  sg_tiles[sg] = t_stot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint t_sg_pref = 0u;
for (uint s_i = 0u; s_i < sg; ++s_i) {
  t_sg_pref += sg_tiles[s_i];
}
const uint tile_base = t_sg_pref + t_local;
for (uint t = 0u; t < nt; ++t) {
  ((device uint4*)TILES)[tile_base + t] = uint4(exp_base + t * uint(BM), e, min(uint(BM), running - t * uint(BM)), 0u);
}
if (e == 127u) {
  TCOUNT[0] = tile_base + nt;
}
#endif

#elif PASS == 3

const uint N = uint(PARAMS[0]);
const uint E = uint(PARAMS[1]);
const uint TOPK = uint(PARAMS[2]);
#if DYN_BLOCKS != 0
const uint B = uint(PARAMS[3]);
#endif
const uint tg = threadgroup_position_in_grid.x;
const uint lid = thread_index_in_threadgroup;
const uint chunk = (N + B - 1u) / B;
const uint start = min(tg * chunk, N);
const uint end = min(start + chunk, N);

threadgroup atomic_uint cur[MAXE];
if (lid < E) {
  atomic_store_explicit(&cur[lid], BOFF[tg * E + lid], memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint p = start + lid; p < end; p += 256u) {
  const uint e = FLAT[p];
  if (e < E) {
    const uint dst = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
    SEL[dst] = e;
    TOKEN[dst] = p / TOPK;
    INV[p] = dst;
#if EMIT_ORIG != 0
    ORIG[dst] = p;
#endif
#if EMIT_ORD_WTS != 0
    ORD[dst] = p;
    RWTS[dst] = float(WTS[p]) * (SCALED ? float(DSC[e]) : 1.0f);
#endif
  }
}

#endif
