// One SIMD group per 128 columns. The product has N rows on the
// first draw and N + M thereafter. Only M score rows need storing.
const uint index = thread_position_in_grid.x / 32, lane = thread_index_in_simdgroup;
constexpr uint chunks = V / 128;
const uint row = index / chunks, n = cfg[0], k = cfg[3];
if (row >= n + uint(cfg[1])) return;
const uint src = row < n ? row : uint(lanes[row - n]);
const uint bias_row = k == 0 ? src : row;
const uint start = (index % chunks) * 128 + lane * 4;
const float empty = -metal::numeric_limits<float>::infinity();
float high = empty, other = empty;
uint best = DSV41_MK_NONE;
for (uint i = 0; i < 4; ++i) {
    const uint col = start + i;
    const float v = lg[(src * uint(cfg[2]) + k) * V + col] + float(bias[bias_row * V + col]);
    if (row < n) {
        if (dsv41_mk_better(v, col, high, best)) {
            high = v;
            best = col;
        }
    } else {
        const uint p = (row - n) * V + col;
        const float y = cfg[5] && stops[p] ? empty : v;
        scores[p] = y;
        high = metal::max(high, v);
        other = metal::max(other, y);
    }
}
if (row < n) {
    dsv41_mk_simd_best(high, best);
    other = float(best);
} else {
    high = metal::simd_max(high);
    other = metal::simd_max(other);
}
if (!lane) {
    peaks[2 * index] = high;
    peaks[2 * index + 1] = other;
}
