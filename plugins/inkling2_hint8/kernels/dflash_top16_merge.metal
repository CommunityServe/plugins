// Inkling 2 DFlash2: merge SHARDS sorted top-K lists per row into exact top-K [R_TOTAL, K].
// When FULL_Z != 0, also reduces shard softcapped logsumexp stats into TAIL_LSE [R_TOTAL] f32.
// grid (32, R_TOTAL, 1), threadgroup (32, 1, 1). SHARDS <= 32.
const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
uint head = 0;
const size_t in_base = size_t(row) * SHARDS * K + size_t(lane) * K;
const size_t out_base = size_t(row) * K;
for (uint m = 0; m < K; ++m) {
    float cur_v = (lane < SHARDS && head < K) ? PVALS[in_base + head] : INK_MASKED;
    int cur_i = (lane < SHARDS && head < K) ? PIDS[in_base + head] : 0x7FFFFFFF;
    uint cur_l = lane;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(cur_v, off);
        const int oi = simd_shuffle_xor(cur_i, off);
        const uint ol = simd_shuffle_xor(cur_l, off);
        if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
            cur_v = ov;
            cur_i = oi;
            cur_l = ol;
        }
    }
    if (lane == 0u) {
        IDS[out_base + m] = cur_i;
        VALS[out_base + m] = cur_v;
    }
    const uint win = simd_broadcast(cur_l, 0);
    if (lane == win && head < K) ++head;
}
if constexpr (FULL_Z != 0) {
    if (lane == 0u) {
        float gmax = INK_MASKED;
        float gsum_exp = 0.0f;
        const size_t stat_row = size_t(row) * SHARDS * 2u;
        for (uint s = 0u; s < SHARDS; ++s) {
            const float smx = PSTAT[stat_row + s * 2u + 0u];
            const float ssm = PSTAT[stat_row + s * 2u + 1u];
            if (smx > INK_MASKED) {
                if (smx > gmax) {
                    if (gmax > INK_MASKED) gsum_exp *= precise::exp(gmax - smx);
                    gmax = smx;
                    gsum_exp += ssm;
                } else if (smx == gmax) {
                    gsum_exp += ssm;
                } else {
                    gsum_exp += ssm * precise::exp(smx - gmax);
                }
            }
        }
        const float cap = CAP[0];
        const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
        float topk_exp = 0.0f;
        if (gmax > INK_MASKED) {
            for (uint m = 0u; m < K; ++m) {
                const float v = VALS[out_base + m];
                if (v > INK_MASKED) {
                    const float sc = (cap > 0.0f) ? (cap * fast::tanh(v * inv_cap)) : v;
                    topk_exp += precise::exp(sc - gmax);
                }
            }
        }
        const float tail_exp = max(0.0f, gsum_exp - topk_exp);
        TAIL_LSE[row] = (tail_exp > 0.0f && gmax > INK_MASKED) ? (gmax + precise::log(tail_exp)) : INK_MASKED;
    }
}
