// One group per 256 words. Greedy sees every word. Draws cut at the
// unmasked maximum but rebase at the highest survivor (even at tiny T).
#pragma METAL fp contract(off)
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.x;
constexpr uint blocks = (V + 255) / 256;
const uint r = group / blocks, col = (group % blocks) * 256 + tid;
const uint k = cfg[1], j = r * V + col;
const float empty = -metal::numeric_limits<float>::infinity();
float g = empty, x = empty, y = empty;
if (col < V) {
    const float base = logits[(r * uint(cfg[0]) + k) * V + col];
    g = base + float(greedy[j]);
    x = !k || before[r] == previous[r] ? g : base + float(drawn[j]);
    y = cfg[3] && stops[j] ? empty : x;
    scores[j] = y;
}
threadgroup float best[8], high[8], allowed[8];
threadgroup uint place[8];
float v = metal::simd_max(g);
uint id = metal::simd_min(g == v ? col : uint(V));
x = metal::simd_max(x);
y = metal::simd_max(y);
if (!lane) {
    best[sg] = v;
    place[sg] = id;
    high[sg] = x;
    allowed[sg] = y;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!sg) {
    g = lane < 8 ? best[lane] : empty;
    v = metal::simd_max(g);
    id = metal::simd_min(lane < 8 && g == v ? place[lane] : uint(V));
    x = metal::simd_max(lane < 8 ? high[lane] : empty);
    y = metal::simd_max(lane < 8 ? allowed[lane] : empty);
    if (!lane) {
        peaks[4 * group] = v;
        peaks[4 * group + 1] = float(id);
        peaks[4 * group + 2] = x;
        peaks[4 * group + 3] = y;
    }
}
