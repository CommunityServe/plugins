// head4_rest: of a simdgroup's 32 columns those that are not blocked and can still win, scored in full:
// best = [score, column], the first column of equal scores.
#pragma METAL fp contract(off)
const int lane = int(thread_index_in_simdgroup);
const uint from = thread_position_in_grid.x - uint(lane), n0 = from + uint(lane);
const bool wins = bar[1] < 0.0f || metal::fma(far[n0], bar[1], near[n0]) >= bar[0];
uint open = simd_sum(wins && !blocked[n0] ? 1u << uint(lane) : 0u);
float most = -INFINITY;
uint place = 0u;
while (open != 0u) {
  const uint n = from + metal::popcount((open & (0u - open)) - 1u);
  open &= open - 1u;
  HEAD4_SCORE(n, y)
  if (y > most) {
    most = y;
    place = n;
  }
}
if (lane == 0) {
  const uint at = from / 32u * 2u;
  best[at] = most;
  best[at + 1u] = float(place);
}
