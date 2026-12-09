// Inkling 2 DFlash2: sharded exact top-K over [R_TOTAL, STRIDE] logits (first V columns), DFLASH_TOP16_FAST's kernel.
// grid (SHARDS * 256, R_TOTAL, 1), threadgroup (256, 1, 1). Inputs and outputs as dflash_top16_shard.metal's.
// Each thread keeps its best four candidates in registers and the best one it dropped (the overflow); each SIMD group
// then extracts its top-K from the registers, SIMD group 0 merges the eight lists, and when any thread's overflow
// would rank inside the merged K the shard rescans with an exact K-element top-K per thread. The candidates and their
// logits are the default kernel's (value descending, lowest id on ties); a shard's columns are 4-aligned chunks.
const uint row = threadgroup_position_in_grid.y;
const uint shard = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint raw_chunk = (uint(V) + uint(SHARDS) - 1u) / uint(SHARDS);
const uint chunk = (raw_chunk + 3u) & ~3u;
const uint lo = shard * chunk;
const uint hi = min(uint(V), lo + chunk);
const device T* src = LOGITS + size_t(row) * STRIDE;
const float cap = (FULL_Z != 0) ? CAP[0] : 0.0f;
const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
constexpr float LOG2E = 1.4426950408889634f;

float v0 = INK_MASKED, v1 = INK_MASKED, v2 = INK_MASKED, v3 = INK_MASKED;
int i0 = int(V), i1 = int(V), i2 = int(V), i3 = int(V);
float ov_v = INK_MASKED;
int ov_i = int(V);
float mx_sc = INK_MASKED;
float sum_exp = 0.0f;

auto better = [](float va, int ia, float vb, int ib) -> bool {
    return (va > vb) || (va == vb && ia < ib);
};

auto push4 = [&](float v, int col_i) {
    if (isnan(v)) return;
    if constexpr (FULL_Z != 0) {
        const float sc = (cap > 0.0f && v > INK_MASKED) ? (cap * fast::tanh(v * inv_cap)) : v;
        if (sc > INK_MASKED) {
            if (sc > mx_sc) {
                if (mx_sc > INK_MASKED) sum_exp *= fast::exp2((mx_sc - sc) * LOG2E);
                mx_sc = sc;
            }
            sum_exp += fast::exp2((sc - mx_sc) * LOG2E);
        }
    }
    if (better(v, col_i, v3, i3)) {
        if (better(v3, i3, ov_v, ov_i)) { ov_v = v3; ov_i = i3; }
        float cv = v; int ci = col_i;
        if (better(cv, ci, v0, i0)) { float tv = v0; int ti = i0; v0 = cv; i0 = ci; cv = tv; ci = ti; }
        if (better(cv, ci, v1, i1)) { float tv = v1; int ti = i1; v1 = cv; i1 = ci; cv = tv; ci = ti; }
        if (better(cv, ci, v2, i2)) { float tv = v2; int ti = i2; v2 = cv; i2 = ci; cv = tv; ci = ti; }
        v3 = cv; i3 = ci;
    } else if (better(v, col_i, ov_v, ov_i)) {
        ov_v = v; ov_i = col_i;
    }
};

const bool aligned4 = ((size_t(src + lo) & (sizeof(vec<T, 4>) - 1ul)) == 0ul);
if (lo < hi) {
    if (aligned4) {
        const uint vec_hi = lo + ((hi - lo) & ~3u);
        for (uint col = lo + tid * 4u; col < vec_hi; col += 256u * 4u) {
            const vec<T, 4> x4 = *(const device vec<T, 4>*)(src + col);
            const float x0 = float(x4[0]);
            const float x1 = float(x4[1]);
            const float x2 = float(x4[2]);
            const float x3 = float(x4[3]);
            if constexpr (FULL_Z != 0) {
                push4(x0, int(col + 0u));
                push4(x1, int(col + 1u));
                push4(x2, int(col + 2u));
                push4(x3, int(col + 3u));
            } else {
                const float mx4 = max(max(x0, x1), max(x2, x3));
                if (mx4 >= ov_v) {
                    push4(x0, int(col + 0u));
                    push4(x1, int(col + 1u));
                    push4(x2, int(col + 2u));
                    push4(x3, int(col + 3u));
                }
            }
        }
        for (uint col = vec_hi + tid; col < hi; col += 256u) {
            push4(float(src[col]), int(col));
        }
    } else {
        for (uint col = lo + tid; col < hi; col += 256u) {
            push4(float(src[col]), int(col));
        }
    }
}

threadgroup float sg_mx[8];
threadgroup float sg_sm[8];
if constexpr (FULL_Z != 0) {
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float omx = simd_shuffle_xor(mx_sc, off);
        const float osm = simd_shuffle_xor(sum_exp, off);
        if (omx > mx_sc) {
            if (mx_sc > INK_MASKED) sum_exp *= fast::exp2((mx_sc - omx) * LOG2E);
            mx_sc = omx;
            sum_exp += osm;
        } else if (omx == mx_sc) {
            if (mx_sc > INK_MASKED) sum_exp += osm;
        } else {
            if (omx > INK_MASKED) sum_exp += osm * fast::exp2((omx - mx_sc) * LOG2E);
        }
    }
    if (lane == 0u) {
        sg_mx[sg] = mx_sc;
        sg_sm[sg] = sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gmx = sg_mx[0];
        float gsm = sg_sm[0];
        for (uint s = 1u; s < 8u; ++s) {
            const float omx = sg_mx[s];
            const float osm = sg_sm[s];
            if (omx > gmx) {
                if (gmx > INK_MASKED) gsm *= fast::exp2((gmx - omx) * LOG2E);
                gmx = omx;
                gsm += osm;
            } else if (omx == gmx) {
                if (gmx > INK_MASKED) gsm += osm;
            } else {
                if (omx > INK_MASKED) gsm += osm * fast::exp2((omx - gmx) * LOG2E);
            }
        }
        const size_t stat_base = (size_t(row) * SHARDS + shard) * 2u;
        PSTAT[stat_base + 0u] = gmx;
        PSTAT[stat_base + 1u] = gsm;
    }
}

threadgroup float sg_top_v[8][32];
threadgroup int sg_top_i[8][32];
threadgroup float sg_v[8];
threadgroup int sg_i[8];
threadgroup uint sg_t[8];
threadgroup uint win_tid;
threadgroup float kth_v;
threadgroup int kth_i;
threadgroup bool need_fallback;

// Phase 1: each SIMD group extracts its own exact top-K from its threads' registers.
for (uint m = 0u; m < uint(K); ++m) {
    float cur_v = v0;
    int cur_i = i0;
    uint cur_l = lane;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(cur_v, off);
        const int oi = simd_shuffle_xor(cur_i, off);
        const uint ol = simd_shuffle_xor(cur_l, off);
        if (better(ov, oi, cur_v, cur_i)) {
            cur_v = ov;
            cur_i = oi;
            cur_l = ol;
        }
    }
    if (lane == 0u) {
        sg_top_v[sg][m] = cur_v;
        sg_top_i[sg][m] = cur_i;
    }
    const uint win_l = simd_broadcast(cur_l, 0);
    if (lane == win_l) {
        v0 = v1; i0 = i1;
        v1 = v2; i1 = i2;
        v2 = v3; i2 = i3;
        v3 = INK_MASKED; i3 = int(V);
    }
}
if (tid == 0u) need_fallback = false;
threadgroup_barrier(mem_flags::mem_threadgroup);

// Phase 2: SIMD group 0 merges the 8 sorted SIMD-group top-K lists.
const size_t out_base = (size_t(row) * SHARDS + shard) * K;
if (sg == 0u) {
    uint head_s = 0u;
    float kv = INK_MASKED;
    int ki = int(V);
    for (uint m = 0u; m < uint(K); ++m) {
        float cur_v = (lane < 8u && head_s < uint(K)) ? sg_top_v[lane][head_s] : INK_MASKED;
        int cur_i = (lane < 8u && head_s < uint(K)) ? sg_top_i[lane][head_s] : int(V);
        uint cur_s = lane;
        for (uint off = 4u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(cur_v, off);
            const int oi = simd_shuffle_xor(cur_i, off);
            const uint os = simd_shuffle_xor(cur_s, off);
            if (better(ov, oi, cur_v, cur_i)) {
                cur_v = ov;
                cur_i = oi;
                cur_s = os;
            }
        }
        if (lane == 0u) {
            PIDS[out_base + m] = cur_i;
            PVALS[out_base + m] = cur_v;
            kv = cur_v;
            ki = cur_i;
        }
        const uint win_s = simd_broadcast(cur_s, 0);
        if (lane == win_s && head_s < uint(K)) ++head_s;
    }
    if (lane == 0u) {
        kth_v = kv;
        kth_i = ki;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Exactness check: if any thread evicted a 5th-best element that beats the K-th merged element,
// re-scan with exact K-element register top-K.
if (better(ov_v, ov_i, kth_v, kth_i)) {
    need_fallback = true;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (need_fallback) {
    float bv[K];
    int bi[K];
    for (uint k = 0u; k < uint(K); ++k) { bv[k] = INK_MASKED; bi[k] = int(V); }
    for (uint col = lo + tid; col < hi; col += 256u) {
        const float v = float(src[col]);
        if (isnan(v)) continue;
        if (better(v, int(col), bv[K - 1], bi[K - 1])) {
            int pos = int(K) - 1;
            while (pos > 0 && better(v, int(col), bv[pos - 1], bi[pos - 1])) {
                bv[pos] = bv[pos - 1];
                bi[pos] = bi[pos - 1];
                --pos;
            }
            bv[pos] = v;
            bi[pos] = int(col);
        }
    }
    uint head = 0u;
    for (uint m = 0u; m < uint(K); ++m) {
        float cur_v = (head < uint(K)) ? bv[head] : INK_MASKED;
        int cur_i = (head < uint(K)) ? bi[head] : int(V);
        uint cur_t = tid;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(cur_v, off);
            const int oi = simd_shuffle_xor(cur_i, off);
            const uint ot = simd_shuffle_xor(cur_t, off);
            if (better(ov, oi, cur_v, cur_i)) { cur_v = ov; cur_i = oi; cur_t = ot; }
        }
        if (lane == 0u) { sg_v[sg] = cur_v; sg_i[sg] = cur_i; sg_t[sg] = cur_t; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float best_v = sg_v[0]; int best_i = sg_i[0]; uint best_t = sg_t[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (better(sg_v[s], sg_i[s], best_v, best_i)) { best_v = sg_v[s]; best_i = sg_i[s]; best_t = sg_t[s]; }
            }
            PIDS[out_base + m] = best_i;
            PVALS[out_base + m] = best_v;
            win_tid = best_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_tid && head < uint(K)) ++head;
    }
}
