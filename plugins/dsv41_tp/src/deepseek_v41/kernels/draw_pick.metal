// One group per sampled trajectory. A single [3*N + 4*M] packet.
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, r = threadgroup_position_in_grid.x;
constexpr uint blocks = (V + 255) / 256;
const uint n = cfg[0], k = cfg[3], width = cfg[2];
// The greedy triples of over 85 requests are more words than one group has threads: each of the M groups copies every M-th run of 256.
for (uint i = r * 256 + tid; i < 3 * n; i += uint(cfg[1]) * 256) packet[i] = triple[i];
threadgroup float totals[8];
threadgroup DrawPick picked;
const uint p = r * (blocks + 1);
const float w = tid < blocks ? sums[p + tid] : 0.0f;
const DrawPick block = draw_select(w, coins[2 * (r * width + k)], true, sg, lane, totals, &picked);
const uint start = block.index * 256;
const float x = start + tid < V ? mass[r * V + start + tid] : 0.0f;
const DrawPick word = draw_select(x, block.rest, false, sg, lane, totals, &picked);
if (!tid) {
    const uint j = 3 * n + 4 * r, col = start + word.index;
    packet[j] = sums[p + blocks];
    packet[j + 1] = block.total;
    packet[j + 2] = float(col + uint(cfg[4]));
    packet[j + 3] = mass[r * V + col];
}
