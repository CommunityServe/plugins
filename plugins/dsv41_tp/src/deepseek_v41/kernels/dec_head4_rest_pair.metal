// dec_head4_rest_pair: dec_head4_rest, and `both`, the two ranks' `bar`, which the link brings while this launch runs. It does not wait for them: it begins
// with this rank's own floor, looks every fourth round of a column, and once the pair's floor is there leaves out what cannot reach it, also a column
// half done. Such a column scores less than the other rank's leader, so the pair's best and the first of equal ones do not depend on when that is; this
// rank's `best` does, and holds minus infinity where nothing stayed open.
#pragma METAL fp contract(off)
const int lane = int(thread_index_in_simdgroup);
const device uint* const fence = both_fence_wait;
const uint due = both_fence_wait_value;
const uint from = thread_position_in_grid.x - uint(lane), n0 = from + uint(lane);
const float reach = metal::fma(far[n0], bar[1], near[n0]);
const bool every = bar[1] < 0.0f;
uint open = simd_sum((every || reach >= bar[0]) && !(MASKED && blocked[uint(LO) + n0] != 0) ? 1u << uint(lane) : 0u);
bool told = every;
float most = -INFINITY;
uint place = 0u, count = 0u;
#define HEAD4_LOOK                                                     \
  if (!told && ((k >> 8) & 3) == 0) {                                  \
    float most_of_both = 0.0f;                                         \
    uint there = 0u;                                                   \
    if (lane == 0 && head4_there(fence, due)) {                        \
      there = 1u;                                                      \
      most_of_both = head4_floor(both);                                \
    }                                                                  \
    told = simd_max(there) != 0u;                                      \
    if (told) {                                                        \
      most_of_both = simd_sum(most_of_both);                           \
      open &= simd_sum(reach >= most_of_both ? 1u << uint(lane) : 0u); \
      if ((open & bit) == 0u) break;                                   \
    }                                                                  \
  }
while (open != 0u) {
  const uint bit = open & (0u - open), n = from + metal::popcount(bit - 1u);
  HEAD4_SCORE_WITH(n, y, HEAD4_LOOK)
  if ((open & bit) == 0u) continue;
  open &= ~bit;
  if (y > most) {
    most = y;
    place = n;
  }
  ++count;
}
if (lane == 0) {
  const uint at = from / 32u * 3u;
  best[at] = most;
  best[at + 1u] = float(place);
  best[at + 2u] = float(count);
}
