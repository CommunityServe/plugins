// The router's bias for its second pass, a thread an expert: one that no row has among its BEST strongest picks and at
// most ALONE rows picked goes behind all others. It stays in reach of a row with fewer than TOPK others.
const uint e = thread_position_in_grid.x;
uint rows = 0;
bool strong = false;
for (uint i = 0; i < uint(ids_shape[0]) * TOPK; ++i) {
  if (ids[i] == e) {
    ++rows;
    strong = strong || i % TOPK < BEST;
  }
}
voted[e] = bias[e] - (strong || rows > ALONE ? 0.0f : 10000.0f);
