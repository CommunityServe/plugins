// Gate and up of a round's picked experts, each expert's weights read once for up to four of its tokens.
// grid (32, N, TOKENS x TOPK + SE), threadgroup (32, 2, 1): one depth for each expert of the list, the rest idle; the last
// SE are N rows each of the shared expert, for every token.
constexpr uint PICKS = uint(TOKENS) * uint(TOPK);
constexpr int SLOTS = TOPK + SE;
const uint lane = thread_index_in_simdgroup;
const int row0 = int(thread_position_in_grid.y);
const uint at = thread_position_in_grid.z;
if (at >= PICKS) {
  const Glm54Groups<T, K, SGS> p{sg_scales, sg_biases, su_scales, su_biases};
  glm54_gateup<T, Glm54Groups<T, K, SGS>, K, TOKENS, SBITS, 16, SLOTS>(x, 0x76543210u, (uint(TOPK) + (at - PICKS)) * 0x11111111u, sg_q, su_q, p, size_t(at - PICKS) * N + row0, N, row0, sigtab, y, lane);
  return;
}
if (at >= jobs[2u * PICKS]) return;
const uint id = jobs[2u * at];
const uint slots = jobs[2u * at + 1u];
uint toks = 0u;
uint count = 0u;
for (uint t = 0; t < uint(TOKENS); ++t) {
  if (((slots >> (4u * t)) & 15u) == 15u) continue;
  toks |= t << (4u * count);
  ++count;
}
const Glm54Blocks<K> p{(const device uint4*)g_blocks, (const device uint4*)u_blocks};
const size_t row = size_t(id) * N + row0;
// Up to four tokens a reading.
for (; count > 0u; count -= min(4u, count), toks >>= 16u) {
  switch (min(4u, count)) {
    case 1: glm54_gateup<T, Glm54Blocks<K>, K, 1, 4, 32, SLOTS>(x, toks, slots, wg_q, wu_q, p, row, N, row0, sigtab, y, lane); break;
    case 2: glm54_gateup<T, Glm54Blocks<K>, K, 2, 4, 32, SLOTS>(x, toks, slots, wg_q, wu_q, p, row, N, row0, sigtab, y, lane); break;
    case 3: glm54_gateup<T, Glm54Blocks<K>, K, 3, 4, 32, SLOTS>(x, toks, slots, wg_q, wu_q, p, row, N, row0, sigtab, y, lane); break;
    default: glm54_gateup<T, Glm54Blocks<K>, K, 4, 4, 32, SLOTS>(x, toks, slots, wg_q, wu_q, p, row, N, row0, sigtab, y, lane); break;
  }
}
