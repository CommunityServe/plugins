// Read both packets once after the link. Propagate both ids, and build
// Store.picked directly in host order (N greedy rows then M sampled rows).
const uint i = thread_index_in_threadgroup;
const uint n = cfg[0], m = cfg[1], width = cfg[2], k = cfg[3];
const uint stride = 3 * n + 4 * m;
if (i < n) {
    const uint first = 3 * i, p = 2 * width * i;
    const uint winner = dsv41tp_winner(both[first], both[first + stride]);
    const float id = both[first + stride * winner + 1];
    ids[i] = int(id);
    for (uint j = 0; j < 2 * k; ++j) info[p + j] = history[p + j];
    info[p + 2 * k] = id;
    info[p + 2 * k + 1] = both[first + 2];
} else if (i < n + m) {
    const uint r = i - n, a = 3 * n + 4 * r, b = a + stride;
    const float top = metal::max(both[a], both[b]);
    const float l = metal::exp((both[a] - top) / temps[r]);
    const float h = metal::exp((both[b] - top) / temps[r]);
    const float left = l * both[a + 1], total = left + h * both[b + 1];
    const bool take = coins[2 * (r * width + k) + 1] * total < left;
    const uint src = take ? a : b;
    const float den = metal::max(total, 1.0f);
    const uint p = (2 * n + 3 * r) * width;
    ids[i] = int(both[src + 2]);
    for (uint j = 0; j < 3 * k; ++j) info[p + j] = history[p + j];
    info[p + 3 * k] = both[src + 2];
    info[p + 3 * k + 1] = both[src + 3] * ((take ? l : h) / den);
    info[p + 3 * k + 2] = (cfg[4] == 0 ? l : h) / den;
}
