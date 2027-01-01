// Hy4.1 exchanges two triples per request, in [request,6] order.
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, r = threadgroup_position_in_grid.x;
constexpr uint blocks = (V + 255) / 256;
threadgroup float totals[8];
threadgroup DrawPick picked;
const uint p = r * (blocks + 1), k = cfg[1];
const float w = tid < blocks ? sums[p + tid] : 0.0f;
const DrawPick block = draw_select(w, coins[2 * (r * 7 + k)], true, sg, lane, totals, &picked);
const uint start = block.index * 256;
const float x = start + tid < V ? mass[r * V + start + tid] : 0.0f;
const DrawPick word = draw_select(x, block.rest, false, sg, lane, totals, &picked);
if (!tid) {
    packet[6 * r] = best[2 * r];
    packet[6 * r + 1] = best[2 * r + 1];
    packet[6 * r + 2] = says[r];
    packet[6 * r + 3] = sums[p + blocks];
    packet[6 * r + 4] = block.total;
    packet[6 * r + 5] = float(start + word.index + uint(cfg[2]));
}
