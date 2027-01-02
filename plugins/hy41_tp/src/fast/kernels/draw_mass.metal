// One greedy reduction and one group per block of proposal weights.
// Write the very same f32 weights that feed the two-level reduction.
#pragma METAL fp contract(off)
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.x;
constexpr uint blocks = (V + 255) / 256;
const uint r = group / (blocks + 1), b = group % (blocks + 1);
const bool greedy = b == blocks;
const uint j = (r * blocks + tid) * 4 + (greedy ? 0 : 2);
const float empty = -metal::numeric_limits<float>::infinity();
threadgroup float hi[8], aux[8], partial[8];
float x = tid < blocks ? peaks[j] : empty;
float y = tid < blocks ? peaks[j + 1] : (greedy ? float(V) : empty);
float v = metal::simd_max(x);
float a = greedy ? metal::simd_min(x == v ? y : float(V)) : metal::simd_max(y);
if (!lane) {
    hi[sg] = v;
    aux[sg] = a;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
x = lane < 8 ? hi[lane] : empty;
y = lane < 8 ? aux[lane] : (greedy ? float(V) : empty);
v = metal::simd_max(x);
if (greedy) {
    a = metal::simd_min(x == v ? y : float(V));
    if (!tid) {
        best[2 * r] = v;
        best[2 * r + 1] = a + float(cfg[2]);
    }
} else {
    const float cut = v - 3.912023005428146f;
    const float allowed = metal::simd_max(y);
    const float base = allowed != empty && allowed >= cut ? allowed : -metal::numeric_limits<float>::max();
    const uint col = b * 256 + tid;
    float w = 0;
    if (col < V) {
        const float score = scores[r * V + col];
        if (score >= cut && score != empty) w = metal::exp((score - base) / temps[r]);
        mass[r * V + col] = w;
    }
    float sum = metal::simd_sum(w);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (!sg) {
        sum = metal::simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (!lane) {
            sums[r * (blocks + 1) + b] = sum;
            if (!b) sums[r * (blocks + 1) + blocks] = base;
        }
    }
}
