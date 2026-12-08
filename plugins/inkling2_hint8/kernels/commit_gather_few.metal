// Inkling 2, verify commit gather (1..8 lanes): combines take(K, ids, 2) + take(V, ids, 2) + takeAlong(WIN, conv_ids, 1)
// into one launch without changing any bit (CHAIN=0) or gathers sequential chain rows directly (CHAIN!=0).
// Inputs: K [1, HKV, N_SLOT * PER, HD], V [1, HKV, N_SLOT * PER, HD], WIN [N_SLOT, WIN_PER, SW], KV_IDS [TOTAL_KEPT] (i32), CONV_IDS [N_SLOT, N_CONV, 1] (i32).
// Outputs: KS [1, HKV, TOTAL_KEPT, HD], VS [1, HKV, TOTAL_KEPT, HD], CONV_ST [N_SLOT, N_CONV, SW].
// Template args: T (KV dtype), WT (window dtype), HKV (int), HD (int), SW (int), CHAIN (int), VEC4 (int).
#ifndef SPLIT_ST
#define SPLIT_ST 0
#endif
const uint tid = thread_position_in_grid.x;
const uint kept = KV_IDS_shape[0];
const uint per = K_shape[2];
const uint n_slot = CONV_IDS_shape[0];
const uint n_conv = CONV_IDS_shape[1];
const uint win_per = WIN_shape[1];
if (CHAIN != 0) {
    (void)KV_IDS;
    (void)CONV_IDS;
}
if constexpr (VEC4 != 0) {
    constexpr uint HD4 = uint(HD) / 4u;
    constexpr uint SW4 = uint(SW) / 4u;
    const uint kv_vecs = uint(HKV) * kept * HD4;
    const uint conv_vecs = n_slot * n_conv * SW4;
    if (tid < kv_vecs) {
        const uint d4 = tid % HD4;
        const uint hj = tid / HD4;
        const uint j = hj % kept;
        const uint h = hj / kept;
        const uint src_r = (CHAIN != 0) ? j : uint(KV_IDS[j]);
        const size_t src4 = (size_t(h) * size_t(per) + size_t(src_r)) * size_t(HD4) + size_t(d4);
        ((device vec<T, 4>*)KS)[tid] = ((const device vec<T, 4>*)K)[src4];
        ((device vec<T, 4>*)VS)[tid] = ((const device vec<T, 4>*)V)[src4];
    } else {
        const uint ctid = tid - kv_vecs;
        if (ctid < conv_vecs) {
            const uint col4 = ctid % SW4;
            const uint cr = ctid / SW4;
            const uint slot = (n_conv > 0u) ? (cr / n_conv) : 0u;
            const uint slot_cr = (n_conv > 0u) ? (cr % n_conv) : 0u;
            const uint src_r = (CHAIN != 0) ? (kept + slot_cr) : uint(CONV_IDS[cr]);
#if SPLIT_ST != 0
            const uint n_st = ST_shape[1];
            ((device vec<WT, 4>*)CONV_ST)[ctid] = (src_r < n_st)
                ? ((const device vec<WT, 4>*)ST)[(size_t(slot) * size_t(n_st) + size_t(src_r)) * size_t(SW4) + size_t(col4)]
                : ((const device vec<WT, 4>*)WIN)[(size_t(slot) * size_t(win_per) + size_t(src_r - n_st)) * size_t(SW4) + size_t(col4)];
#else
            ((device vec<WT, 4>*)CONV_ST)[ctid] = ((const device vec<WT, 4>*)WIN)[(size_t(slot) * size_t(win_per) + size_t(src_r)) * size_t(SW4) + size_t(col4)];
#endif
        }
    }
} else {
    const uint kv_elems = uint(HKV) * kept * uint(HD);
    const uint conv_elems = n_slot * n_conv * uint(SW);
    if (tid < kv_elems) {
        const uint d = tid % uint(HD);
        const uint hj = tid / uint(HD);
        const uint j = hj % kept;
        const uint h = hj / kept;
        const uint src_r = (CHAIN != 0) ? j : uint(KV_IDS[j]);
        const size_t src = (size_t(h) * size_t(per) + size_t(src_r)) * size_t(HD) + size_t(d);
        KS[tid] = K[src];
        VS[tid] = V[src];
    } else {
        const uint ctid = tid - kv_elems;
        if (ctid < conv_elems) {
            const uint col = ctid % uint(SW);
            const uint cr = ctid / uint(SW);
            const uint slot = (n_conv > 0u) ? (cr / n_conv) : 0u;
            const uint slot_cr = (n_conv > 0u) ? (cr % n_conv) : 0u;
            const uint src_r = (CHAIN != 0) ? (kept + slot_cr) : uint(CONV_IDS[cr]);
#if SPLIT_ST != 0
            const uint n_st = ST_shape[1];
            CONV_ST[ctid] = (src_r < n_st)
                ? ST[(size_t(slot) * size_t(n_st) + size_t(src_r)) * size_t(SW) + size_t(col)]
                : WIN[(size_t(slot) * size_t(win_per) + size_t(src_r - n_st)) * size_t(SW) + size_t(col)];
#else
            CONV_ST[ctid] = WIN[(size_t(slot) * size_t(win_per) + size_t(src_r)) * size_t(SW) + size_t(col)];
#endif
        }
    }
}
