// A prompt row's experts added up where the sorted products lie: `y[row] = sum over e of down[place[row * K + e]] * share`.
// In F32, in the order of the row's picks, and rounded once at the end.
const uint row = thread_position_in_grid.y;
const uint col = thread_position_in_grid.x;
const device vec<T, 4>* from = (const device vec<T, 4>*)down;
float4 total = float4(0);
for (uint e = 0; e < uint(K); ++e) {
  const uint at = row * uint(K) + e;
  total += float4(from[size_t(place[at]) * (H / 4) + col]) * share[at];
}
((device vec<T, 4>*)y)[size_t(row) * (H / 4) + col] = vec<T, 4>(total);
