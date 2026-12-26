// copied_from: mlx-serve src/plugins/glm5_next/kernels/dsa_select.metal at b41c29277.
// One group per query. Narrow the Kth largest ordered key by one byte per pass.
constexpr uint K = 512, NT = 256;
const uint tid = thread_position_in_threadgroup.x, sg = tid / 32, lane = tid % 32;
const uint P = uint(dims[0]);
const size_t row = threadgroup_position_in_grid.x;
const device float* s = scores + row * P;
threadgroup atomic_uint hist[256];
threadgroup uint st[3], pg[8], pe[8];
if (tid == 0) { st[0] = 0; st[1] = 0; st[2] = K; }
for (int pass = 0; pass < PASSES; ++pass) {
    const uint shift = 24 - 8 * pass;
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = st[0], mask = st[1];
    for (uint i = tid * 4; i < P; i += NT * 4) {
        for (uint c = 0; c < 4 && i + c < P; ++c) {
            const uint k = pool_key(s[i + c]);
            if ((k & mask) == prefix)
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint need = st[2];
        uint above = 0;
        for (int b = 7; b >= 0; --b) {
            const uint count = atomic_load_explicit(&hist[b * 32 + 31 - lane], memory_order_relaxed);
            const uint cum = above + simd_prefix_inclusive_sum(count);
            const bool hit = cum >= need;
            if (simd_any(hit)) {
                const uint first = simd_min(hit ? lane : 32u);
                const uint bin = b * 32 + 31 - first;
                above = simd_max(lane == first ? cum - count : 0u);
                if (lane == 0) {
                    st[0] = prefix | (bin << shift);
                    st[1] = mask | (255u << shift);
                    st[2] = need - above;
                }
                break;
            }
            above = simd_max(cum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Contiguous segments let the prefix counts give both the tie rank and the output offset.
const uint threshold = st[0], mask = st[1], need = st[2];
const uint seg = (P + NT - 1) / NT, a = tid * seg, b = metal::min(a + seg, P);
uint g = 0, e = 0;
for (uint i = a; i < b; ++i) {
    const uint k = pool_key(s[i]) & mask;
    g += k > threshold;
    e += k == threshold;
}
uint before = simd_prefix_exclusive_sum(g), er = simd_prefix_exclusive_sum(e);
if (lane == 31) { pg[sg] = before + g; pe[sg] = er + e; }
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint q = 0; q < sg; ++q) { before += pg[q]; er += pe[q]; }
uint pos = before + metal::min(er, need + uint(EXTRA_TIE));
for (uint i = a; i < b; ++i) {
    const uint k = pool_key(s[i]) & mask;
    bool take = k > threshold;
    if (k == threshold) {
        take = EXTRA_TIE ? er <= need : er < need;
        ++er;
    }
    if (take && pos < K) out[row * K + pos++] = int(i);
}
