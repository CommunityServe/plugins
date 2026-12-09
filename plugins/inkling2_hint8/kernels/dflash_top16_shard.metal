// Inkling 2 DFlash2: sharded exact top-K over [R_TOTAL, STRIDE] logits (first V columns), replacing full-vocab sort.
// grid (SHARDS * 256, R_TOTAL, 1), threadgroup (256, 1, 1).
// Inputs: LOGITS [R_TOTAL, STRIDE] T, CAP [1] f32 (softcap, 0 = none; unused when FULL_Z == 0).
// Outputs: PIDS [R_TOTAL, SHARDS, K] i32, PVALS [R_TOTAL, SHARDS, K] f32 (raw logits, descending, lowest id on ties),
//          PSTAT [R_TOTAL, SHARDS, 2] f32 ({ max_sc, sum_exp } over softcapped logits when FULL_Z != 0; unused when FULL_Z == 0).
const uint row = threadgroup_position_in_grid.y;
const uint shard = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const uint chunk = (V + SHARDS - 1u) / SHARDS;
const uint lo = shard * chunk;
const uint hi = min(uint(V), lo + chunk);
const device T* src = LOGITS + size_t(row) * STRIDE;
const float cap = (FULL_Z != 0) ? CAP[0] : 0.0f;
const float inv_cap = (cap > 0.0f) ? (1.0f / cap) : 0.0f;
constexpr float LOG2E = 1.4426950408889634f;

float bv[K];
int bi[K];
for (uint k = 0; k < K; ++k) { bv[k] = INK_MASKED; bi[k] = int(V); }
float mx_sc = INK_MASKED;
float sum_exp = 0.0f;

for (uint col = lo + tid; col < hi; col += 256u) {
    const float v = float(src[col]);
    if (isnan(v)) continue;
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
    if (v > bv[K - 1] || (v == bv[K - 1] && int(col) < bi[K - 1])) {
        int pos = int(K) - 1;
        while (pos > 0 && (v > bv[pos - 1] || (v == bv[pos - 1] && int(col) < bi[pos - 1]))) {
            bv[pos] = bv[pos - 1];
            bi[pos] = bi[pos - 1];
            --pos;
        }
        bv[pos] = v;
        bi[pos] = int(col);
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

threadgroup float sg_v[8];
threadgroup int sg_i[8];
threadgroup uint sg_t[8];
threadgroup uint win_tid;

uint head = 0;
const size_t out_base = (size_t(row) * SHARDS + shard) * K;
for (uint m = 0; m < K; ++m) {
    float cur_v = (head < K) ? bv[head] : INK_MASKED;
    int cur_i = (head < K) ? bi[head] : int(V);
    uint cur_t = tid;
    // Simd-level max reduction (value descending, token id ascending on ties).
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(cur_v, off);
        const int oi = simd_shuffle_xor(cur_i, off);
        const uint ot = simd_shuffle_xor(cur_t, off);
        if (ov > cur_v || (ov == cur_v && oi < cur_i)) {
            cur_v = ov;
            cur_i = oi;
            cur_t = ot;
        }
    }
    if (lane == 0u) {
        sg_v[sg] = cur_v;
        sg_i[sg] = cur_i;
        sg_t[sg] = cur_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float best_v = sg_v[0];
        int best_i = sg_i[0];
        uint best_t = sg_t[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > best_v || (sg_v[s] == best_v && sg_i[s] < best_i)) {
                best_v = sg_v[s];
                best_i = sg_i[s];
                best_t = sg_t[s];
            }
        }
        PIDS[out_base + m] = best_i;
        PVALS[out_base + m] = best_v;
        win_tid = best_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == win_tid && head < K) ++head;
}
