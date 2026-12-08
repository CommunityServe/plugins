// Inkling 2: fused topK router selection + deterministic O(1) TG-SRAM bitmap counting sort + tile descriptor emission.
// Eliminates separate topK + 3-pass moe_route_sort (4 launches -> 1 launch) for E == 128, MAXN <= 1024, BM in {16, 32}.
// Zero float atomics; deterministic ascending per-expert scatter order.
// Inputs: SC [S, E] f32, RB [E] f32, PR [1] f32.
// Outputs: IDX [1, S, KSEL] u32, WTS [1, S, KSEL] f32, SEL [N] u32, TOKEN [N] u32, INV [N] u32, ORIG [N] u32,
//          TILES [max_tiles * 4] u32, TCOUNT [1] u32.
static_assert(E == 128 && MAXN <= 1024, "topk_route_sort_tiles requires E == 128 and MAXN <= 1024");
static_assert(TG >= 128 && (TG % 32) == 0, "topk_route_sort_tiles requires TG >= 128 and TG % 32 == 0");
static_assert(BM == 16 || BM == 32, "topk_route_sort_tiles requires BM == 16 or 32");

constexpr uint NSG = TG / 32;
constexpr uint KW = (KSEL + 31u) / 32u;
constexpr uint NW = (MAXN + 31u) / 32u;
threadgroup atomic_uint mask_w[NW][128];
threadgroup uint sg_sums[4];
threadgroup uint sg_tsums[4];
const uint tid = thread_position_in_threadgroup.x;
const uint sg = tid >> 5;
const uint lane = thread_index_in_simdgroup;
const uint S = SC_shape[0];
if (tid < 128u) {
    for (uint w = 0u; w < NW; ++w) {
        atomic_store_explicit(&mask_w[w][tid], 0u, memory_order_relaxed);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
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
            const uint p = r * KSEL + k;
            const uint ex = my_ex[w];
            atomic_fetch_or_explicit(&mask_w[p >> 5][ex], 1u << (p & 31u), memory_order_relaxed);
            IDX[p] = ex;
            WTS[p] = my_raw[w] / denom * pr0;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

uint cnt = 0u;
uint my_tiles = 0u;
uint local = 0u;
uint t_local = 0u;
uint words[NW];
if (tid < 128u) {
    for (uint w = 0u; w < NW; ++w) {
        const uint m = atomic_load_explicit(&mask_w[w][tid], memory_order_relaxed);
        words[w] = m;
        cnt += uint(popcount(m));
    }
    my_tiles = (cnt + uint(BM) - 1u) / uint(BM);
    local = simd_prefix_exclusive_sum(cnt);
    const uint stot = simd_sum(cnt);
    t_local = simd_prefix_exclusive_sum(my_tiles);
    const uint t_stot = simd_sum(my_tiles);
    if (lane == 0u) {
        sg_sums[sg] = stot;
        sg_tsums[sg] = t_stot;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 128u) {
    uint sg_pref = 0u;
    uint t_sg_pref = 0u;
    for (uint s_i = 0u; s_i < sg; ++s_i) {
        sg_pref += sg_sums[s_i];
        t_sg_pref += sg_tsums[s_i];
    }
    const uint exp_base = sg_pref + local;
    const uint tile_base = t_sg_pref + t_local;
    if (tid == 127u) {
        TCOUNT[0] = tile_base + my_tiles;
    }
    for (uint t = 0u; t < my_tiles; ++t) {
        ((device uint4*)TILES)[tile_base + t] = uint4(exp_base + t * uint(BM), tid, min(uint(BM), cnt - t * uint(BM)), 0u);
    }
    uint dst = exp_base;
    for (uint w = 0u; w < NW; ++w) {
        uint m = words[w];
        const uint base_p = w * 32u;
        while (m != 0u) {
            const uint b = uint(ctz(m));
            m &= (m - 1u);
            const uint p = base_p + b;
            SEL[dst] = tid;
            TOKEN[dst] = p / uint(KSEL);
            INV[p] = dst;
            ORIG[dst] = p;
            dst += 1u;
        }
    }
}
