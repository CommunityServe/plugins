// One group per verify. Solo GPU settlement selects the first refusal
// directly from target packets/scales and the five unjoined q arrays.
// For host settlement (width zero) the refused rows are already known.
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, r = threadgroup_position_in_grid.x;
const uint width = cfg[0], lo = cfg[1], rows = cfg[2];
threadgroup float totals[8], blocks[256];
threadgroup DrawPick picked;
threadgroup uint refusal;
if (!tid) {
    uint k = 0;
    for (; k < width; ++k) {
        const uint j = (r * width + k) * 6;
        const uint owner = uint(choices[j]);
        const float p = joined[owner * 12 + 11] * (scales[owner] / norms[owner % rows]);
        if (!(choices[j + 1] < p / choices[j + 2])) break;
    }
    refusal = k;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const uint k = width ? metal::min(refusal, width - 1) : 0;
const uint j = width ? (r * width + k) * 6 : r * 6;
const uint row = width ? r * (width + 1) + k : uint(choices[j]);
const float ps = width ? scales[(lo ? rows : 0) + row] / norms[row] : choices[j + 1];
const float qs = choices[j + 3];
const device float* p = target + row * V;
const device float* q = (k == 0 ? q0 : k == 1 ? q1 : k == 2 ? q2 : k == 3 ? q3 : q4) + r * V;
// Each SIMD group covers eight adjacent words per lane, 32 blocks in
// total. Recompute just the selected block with the very same expression.
for (uint b = sg; b < 256; b += 8) {
    const uint col = b * 256 + lane * 8;
    float sum = 0.0f;
    if (col < V) {
        for (uint i = 0; i < 8; ++i) {
            // Preserve a NaN in the exchanged sum. Zero keeps the ordinary pick.
            const float d = p[col + i] * ps - q[col + i] * qs;
            sum += d < 0.0f ? 0.0f : d;
        }
    }
    sum = metal::simd_sum(sum);
    if (!lane) blocks[b] = sum;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const DrawPick block = draw_select(blocks[tid], choices[j + 4], true, sg, lane, totals, &picked);
const uint col = block.index * 256 + tid;
const float d = col < V ? p[col] * ps - q[col] * qs : 0.0f;
const DrawPick word = draw_select(d < 0.0f ? 0.0f : d, block.rest, false, sg, lane, totals, &picked);
if (!tid) {
    sent[2 * r] = block.total;
    sent[2 * r + 1] = float(lo + block.index * 256 + word.index);
    decision[2 * r] = float(refusal);
    decision[2 * r + 1] = choices[j + 5];
}
