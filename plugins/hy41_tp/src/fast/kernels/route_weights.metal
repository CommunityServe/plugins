// route_weights: the weights of route_row's 16 picks from their sigmoids: over their sum, times `scale`. A launch of its own: the experts' gate and up
// products need the picks alone, so this one runs beside them.
#pragma METAL fp contract(off)
constexpr int PICKS = 16;
const int lane = int(thread_index_in_simdgroup);
float share = lane < PICKS ? sigmoids[lane] : 0.0f;
float total = 0.0f;
for (int j = 0; j < PICKS; ++j) total = total + simd_shuffle(share, ushort(j));
share = share / (total + 1e-20f);
share = share * scale[0];
if (lane < PICKS) weights[lane] = share;
