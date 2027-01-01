// One group per target row. map is depth * batch + original lane.
// The sentinel depth points at no q (copies, greedy rows and bonuses).
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, r = threadgroup_position_in_grid.x;
const uint n = cfg[0], lo = cfg[1], k = uint(mapping[r]) / n;
const uint row = uint(mapping[r]) % n;
const device float* p = target + r * V;
const device float* q = (k == 0 ? q0 : k == 1 ? q1 : k == 2 ? q2 :
                         k == 3 ? q3 : k == 4 ? q4 : k == 5 ? q5 : q6) + row * V;
const bool offered = k < uint(cfg[2]);
threadgroup float totals[8], blocks[256];
threadgroup DrawPick picked;
for (uint b = sg; b < 256; b += 8) {
    const uint col = b * 256 + lane * 8;
    float sum = 0.0f;
    if (col < V) {
        for (uint j = 0; j < 8; ++j) {
            const float d = p[col + j] - (offered ? q[col + j] : 0.0f);
            // Preserve a NaN. A zero total would instead keep the draft.
            sum += d < 0.0f ? 0.0f : d;
        }
    }
    sum = metal::simd_sum(sum);
    if (!lane) blocks[b] = sum;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const DrawPick block = draw_select(blocks[tid], params[4 * r + 2], true, sg, lane, totals, &picked);
const uint col = block.index * 256 + tid;
const float w = col < V ? metal::max(0.0f, p[col] - (offered ? q[col] : 0.0f)) : 0.0f;
const DrawPick word = draw_select(w, block.rest, false, sg, lane, totals, &picked);
if (!tid) {
    const uint local = uint(draft[r]) - lo;
    sent[3 * r] = block.total;
    sent[3 * r + 1] = float(lo + block.index * 256 + word.index);
    sent[3 * r + 2] = offered && local < V && p[local] > params[4 * r + 1] * q[local] ? 1.0f : 0.0f;
}
