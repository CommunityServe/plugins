// Independent groups for the greedy triples and the draw's 256-word blocks.
// Reduce both maxima here so stops cannot move the cut, even at very low T.
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup, group = threadgroup_position_in_grid.x;
constexpr uint chunks = V / 128, blocks = (V + 255) / 256;
const uint n = cfg[0], k = cfg[3];
const bool greedy = group < n;
const uint row = greedy ? group : n + (group - n) / blocks;
const float empty = -metal::numeric_limits<float>::infinity();
threadgroup float hi[8], aux[8], partial[8];
float v = empty, a = empty;
uint ix = DSV41_MK_NONE;
for (uint i = tid; i < chunks; i += 256) {
    const uint j = 2 * (row * chunks + i);
    const float h = peaks[j], other = peaks[j + 1];
    if (greedy) {
        if (dsv41_mk_better(h, uint(other), v, ix)) {
            v = h;
            ix = uint(other);
        }
    } else {
        v = metal::max(v, h);
        a = metal::max(a, other);
    }
}
if (greedy) {
    dsv41_mk_simd_best(v, ix);
    a = ix == DSV41_MK_NONE ? float(V) : float(ix);
} else {
    v = metal::simd_max(v);
    a = metal::simd_max(a);
}
if (!lane) {
    hi[sg] = v;
    aux[sg] = a;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
v = lane < 8 ? hi[lane] : empty;
a = lane < 8 ? aux[lane] : empty;
if (greedy) {
    if (!sg) {
        ix = lane < 8 ? uint(a) : DSV41_MK_NONE;
        dsv41_mk_simd_best(v, ix);
        if (!lane) {
            triple[3 * row] = v;
            triple[3 * row + 1] = float(ix + uint(cfg[4]));
#ifdef DSV41_DRAW_SHARED
            triple[3 * row + 2] = conf[row];
#endif
        }
    }
#ifndef DSV41_DRAW_SHARED
    // Same 1024-element stripes, vector accumulators and SIMD tree as markov_best.
    const uint h = (row * uint(cfg[2]) + k) * 5120, e = uint(prev[row]) * 256;
    float4 acc = 0.0f;
    for (uint j = sg * 1024 + lane * 4; j < (sg + 1) * 1024 && j < 5376; j += 128) {
        const device bfloat16_t* src = j < 5120 ? hout + h + j : emb + e + (j - 5120);
        const float4 x = float4(*reinterpret_cast<const device bfloat4*>(src));
        acc = metal::fma(x, *reinterpret_cast<const device float4*>(cw + j), acc);
    }
    float sum = metal::simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (!lane) partial[sg] = sum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (!sg) {
        sum = metal::simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (!lane) triple[3 * row + 2] = sum + 0.0f;
    }
#endif
} else {
    const float cut = metal::simd_max(v) - 3.912023005428146f;
    const float allowed = metal::simd_max(a);
    const float base = allowed != empty && allowed >= cut ? allowed : -metal::numeric_limits<float>::max();
    const uint r = row - n, b = (group - n) % blocks, col = b * 256 + tid;
    float w = 0;
    if (col < V) {
        const float y = scores[r * V + col];
        if (y >= cut && y != empty) w = metal::exp((y - base) / temps[r]);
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
