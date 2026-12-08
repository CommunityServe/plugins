// Inkling 2, a few rows: fused topK router selection + expert tile grouping in one launch (bit-identical to
// topk.metal + group.metal). For E == 128, assigns 1 SIMD-group (32 lanes, 4 experts/lane) per token row with
// barrier-free SIMD-group collectives for topK selection. Otherwise ranks up to RPAR = TG / E rows in parallel.
// Then groups all N = S * KSEL picks into tiles of at most BM (4 or 8) picks of one expert.
// Outputs: IDX [1, S, KSEL] u32, WTS [1, S, KSEL] f32, TEXP [N] u32, TCNT [N] u32, TPICK [N * BM] u32.
#if (E == 128)
constexpr uint NSG = TG / 32;
constexpr uint KW = (KSEL + 31u) / 32u;
threadgroup uint idx_s[MAXN];
threadgroup uint sg_sums[4];
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid >> 5;
const uint lane = thread_index_in_simdgroup;
const uint S = SC_shape[0];
const uint N = S * KSEL;
const uint e0 = lane;
const uint e1 = lane + 32u;
const uint e2 = lane + 64u;
const uint e3 = lane + 96u;
const float rb0 = RB[e0];
const float rb1 = RB[e1];
const float rb2 = RB[e2];
const float rb3 = RB[e3];
const float pr0 = PR[0];
for (uint r = sg; r < S; r += NSG) {
    const uint row_base = r * E;
    const float sig0 = 1.0f / (1.0f + exp(-SC[row_base + e0]));
    const float sig1 = 1.0f / (1.0f + exp(-SC[row_base + e1]));
    const float sig2 = 1.0f / (1.0f + exp(-SC[row_base + e2]));
    const float sig3 = 1.0f / (1.0f + exp(-SC[row_base + e3]));
    const float key0 = sig0 + rb0;
    const float key1 = sig1 + rb1;
    const float key2 = sig2 + rb2;
    const float key3 = sig3 + rb3;
    bool alive0 = (key0 == key0);
    bool alive1 = (key1 == key1);
    bool alive2 = (key2 == key2);
    bool alive3 = (key3 == key3);
    uint my_ex[KW];
    float my_raw[KW];
    for (uint w = 0; w < KW; ++w) {
        my_ex[w] = w * 32u + lane;
        my_raw[w] = 0.0f;
    }
    float tot = 0.0f;
    for (uint k = 0; k < KSEL; ++k) {
        float lv = INK_MASKED;
        uint le = 0xFFFFFFFFu;
        if (alive0) { lv = key0; le = e0; }
        if (alive1 && (le == 0xFFFFFFFFu || key1 > lv)) { lv = key1; le = e1; }
        if (alive2 && (le == 0xFFFFFFFFu || key2 > lv)) { lv = key2; le = e2; }
        if (alive3 && (le == 0xFFFFFFFFu || key3 > lv)) { lv = key3; le = e3; }
        const float row_max = simd_max(lv);
        const uint cand_e = (le != 0xFFFFFFFFu && lv == row_max) ? le : 0xFFFFFFFFu;
        const uint win_e = simd_min(cand_e);
        if (win_e != 0xFFFFFFFFu) {
            const uint src_lane = win_e & 31u;
            float win_sig_local = 0.0f;
            if (lane == src_lane) {
                const uint wi = win_e >> 5;
                if (wi == 0u) { win_sig_local = sig0; alive0 = false; }
                else if (wi == 1u) { win_sig_local = sig1; alive1 = false; }
                else if (wi == 2u) { win_sig_local = sig2; alive2 = false; }
                else { win_sig_local = sig3; alive3 = false; }
            }
            const float win_sig = simd_shuffle(win_sig_local, ushort(src_lane));
            tot += win_sig;
            const uint w = k >> 5;
            if (lane == (k & 31u)) {
                my_ex[w] = win_e;
                my_raw[w] = win_sig;
            }
        }
    }
    const float denom = tot + 1e-20f;
    for (uint w = 0; w < KW; ++w) {
        const uint k = w * 32u + lane;
        if (k < KSEL) {
            idx_s[r * KSEL + k] = my_ex[w];
            IDX[r * KSEL + k] = my_ex[w];
            WTS[r * KSEL + k] = my_raw[w] / denom * pr0;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint cnt = 0;
if (tid < E) {
    for (uint p = 0; p < N; ++p) cnt += (idx_s[p] == tid) ? 1u : 0u;
}
const uint my_tiles = (cnt + uint(BM) - 1u) / uint(BM);
const uint sg_off = simd_prefix_exclusive_sum(my_tiles);
const uint sg_tot = simd_sum(my_tiles);
if (sg < 4u && lane == 0u) sg_sums[sg] = sg_tot;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint sg_base = 0u, tot = 0u;
for (uint s = 0; s < 4u; ++s) {
    if (s < sg) sg_base += sg_sums[s];
    tot += sg_sums[s];
}
if (tid < E && cnt > 0u) {
    const uint base = sg_base + sg_off;
    for (uint t = 0; t < my_tiles; ++t) {
        TEXP[base + t] = tid;
        TCNT[base + t] = min(uint(BM), cnt - t * uint(BM));
    }
    uint k = 0;
    for (uint p = 0; p < N; ++p) {
        if (idx_s[p] == tid) {
            TPICK[(base + (k / uint(BM))) * uint(BM) + (k % uint(BM))] = p;
            ++k;
        }
    }
}
for (uint t = tot + tid; t < N; t += TG) {
    TEXP[t] = 0xFFFFFFFFu;
    TCNT[t] = 0u;
}
#else
constexpr uint NSG = TG / 32;
constexpr uint RPAR = TG / E;
threadgroup float key[RPAR * E];
threadgroup float raw[RPAR * KSEL];
threadgroup uint sel_r[RPAR * KSEL];
threadgroup uint idx_s[MAXN];
threadgroup uint sg_sums[NSG];
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint S = SC_shape[0];
const uint N = S * KSEL;
const uint slot_r = tid / E;
const uint e = tid % E;
const float rb_e = RB[e];
for (uint r0 = 0; r0 < S; r0 += RPAR) {
    const uint r = r0 + slot_r;
    float sig = 0.0f;
    if (r < S) {
        sig = 1.0f / (1.0f + exp(-SC[r * E + e]));
        key[slot_r * E + e] = sig + rb_e;
        if (e < KSEL) { sel_r[slot_r * KSEL + e] = e; raw[slot_r * KSEL + e] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < S) {
        const float mine = key[slot_r * E + e];
        uint rank = 0;
        const uint kb = slot_r * E;
        for (uint f = 0; f < E; ++f) rank += (key[kb + f] > mine || (key[kb + f] == mine && f < e)) ? 1u : 0u;
        if (rank < KSEL && mine == mine) { sel_r[slot_r * KSEL + rank] = e; raw[slot_r * KSEL + rank] = sig; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < S && e < KSEL) {
        float tot = 0.0f;
        for (uint k = 0; k < KSEL; ++k) tot += raw[slot_r * KSEL + k];
        const uint ex = sel_r[slot_r * KSEL + e];
        idx_s[r * KSEL + e] = ex;
        IDX[r * KSEL + e] = ex;
        WTS[r * KSEL + e] = raw[slot_r * KSEL + e] / (tot + 1e-20f) * PR[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint cnt = 0;
if (tid < E) {
    for (uint p = 0; p < N; ++p) cnt += (idx_s[p] == tid) ? 1u : 0u;
}
const uint my_tiles = (cnt + uint(BM) - 1u) / uint(BM);
const uint sg_off = simd_prefix_exclusive_sum(my_tiles);
const uint sg_tot = simd_sum(my_tiles);
if (lane == 0) sg_sums[sg] = sg_tot;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint sg_base = 0, tot = 0;
for (uint s = 0; s < NSG; ++s) {
    if (s < sg) sg_base += sg_sums[s];
    tot += sg_sums[s];
}
if (tid < E && cnt > 0u) {
    const uint base = sg_base + sg_off;
    for (uint t = 0; t < my_tiles; ++t) {
        TEXP[base + t] = tid;
        TCNT[base + t] = min(uint(BM), cnt - t * uint(BM));
    }
    uint k = 0;
    for (uint p = 0; p < N; ++p) {
        if (idx_s[p] == tid) {
            TPICK[(base + (k / uint(BM))) * uint(BM) + (k % uint(BM))] = p;
            ++k;
        }
    }
}
for (uint t = tot + tid; t < N; t += TG) {
    TEXP[t] = 0xFFFFFFFFu;
    TCNT[t] = 0u;
}
#endif
