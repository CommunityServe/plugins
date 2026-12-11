// Qwen4 HINT8: exact GPU bonus / residual draw for one verify row.
// grid (256, 1, 1), threadgroup (256, 1, 1).
// Uses LPARAMS [1, 4], VROW [1, 4], SEEDS [3] u32 = { seed_lo, seed_hi, row_tag },
// plus CANDS [K] + CAND_Q [K] (MODE == 1) or FULL_Q [V] (MODE == 2).
// Output: SELECTED [1] int32.
#define QWEN4_MASKED (-INFINITY)

const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const float temp = LPARAMS[0];
const uint top_k = uint(LPARAMS[1]);
const float rmax = VROW[0];
const float cut_l = VROW[1];
const int cut_id = as_type<int>(VROW[2]);
const float kept_mass = VROW[3];

if (temp <= 0.0f || top_k == 1u) {
    if (tid == 0u) SELECTED[0] = (cut_id >= 0 && cut_id < int(V)) ? cut_id : 0;
    return;
}

const bool unit_t = (temp == 1.0f);
const device T* src = LOGITS;
const uint row_tag = SEEDS[2];

auto admitted_prob = [&](uint col) -> float {
    if (col >= uint(V)) return 0.0f;
    if constexpr (MASK != 0) if (SUPPRESS[col]) return 0.0f;
    const float raw = float(src[col]);
    if (isnan(raw) || raw == QWEN4_MASKED) return 0.0f;
    const float v = unit_t ? raw : (raw / temp);
    if (v > cut_l || (v == cut_l && int(col) <= cut_id)) return metal::exp(v - rmax) / kept_mass;
    return 0.0f;
};

auto mix64 = [](ulong v) -> ulong {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebul;
    return v ^ (v >> 31);
};
auto uniform01 = [&](ulong seed, uint tag) -> float {
    const ulong h = mix64(seed ^ (0x9e3779b97f4a7c15ul * ulong(row_tag * 8u + tag + 1u)));
    return (float(h >> 41) + 0.5f) * 0x1p-23f;
};

threadgroup int sh_done;
threadgroup float sh_target_mass;
threadgroup int sh_cands[K];
threadgroup uint sh_excl;
threadgroup uint sh_use_res2;
threadgroup uint sh_copy_residual;

if (tid == 0u) {
    sh_done = 0;
    sh_excl = 0u;
    sh_use_res2 = 0u;
    sh_copy_residual = 0u;
    const ulong seed = (ulong(SEEDS[1]) << 32) | ulong(SEEDS[0]);
    if constexpr (MODE == 0) {
        sh_target_mass = uniform01(seed, 5u) * kept_mass;
    } else if constexpr (MODE == 1) {
        sh_excl = 1u;
        if (K == 1 && CAND_Q[0] == 1.0f && CANDS[0] >= 0 && CANDS[0] < int(V)) {
            // Point-mass copy draft: exclude it and sum the remaining unnormalized mass below.
            // 1 - p(copy) can round to zero despite positive support elsewhere (e.g. 2^-30).
            sh_cands[0] = CANDS[0];
            sh_copy_residual = 1u;
            sh_target_mass = uniform01(seed, 5u); // fraction; scaled after the existing reduction
        } else {
            float p_res[K];
            float p_cand_sum = 0.0f;
            float cand_res = 0.0f;
            for (uint i = 0u; i < uint(K); ++i) {
                const int cid = CANDS[i];
                sh_cands[i] = cid;
                bool dup = false;
                if (cid >= 0) {
                    for (uint j = 0u; j < i; ++j) {
                        if (sh_cands[j] == cid) { dup = true; break; }
                    }
                }
                const float pc = (cid >= 0 && !dup) ? admitted_prob(uint(cid)) : 0.0f;
                const float qc = max(0.0f, CAND_Q[i]);
                p_cand_sum += pc;
                p_res[i] = max(0.0f, pc - qc);
                cand_res += p_res[i];
            }
            const float outside_mass = max(0.0f, 1.0f - p_cand_sum);
            const float z = cand_res + outside_mass;
            if (!(z > 0.0f) || !isfinite(z)) {
                // Only a zero/non-finite residual falls back to the original target distribution.
                sh_excl = 0u;
                sh_target_mass = uniform01(seed, 5u) * kept_mass;
            } else {
                const float u = uniform01(seed, 5u);
                const float u_scaled = u * z;
                if (u_scaled < cand_res || !(outside_mass > 0.0f)) {
                    float acc = 0.0f;
                    const float target = (u_scaled < cand_res) ? u_scaled : (u * cand_res);
                    int last_pos = (cut_id >= 0 && cut_id < int(V)) ? cut_id : 0;
                    int chosen = -1;
                    for (uint i = 0u; i < uint(K); ++i) {
                        const float pr = p_res[i];
                        if (pr > 0.0f) {
                            last_pos = sh_cands[i];
                            acc += pr;
                            if (acc >= target) { chosen = sh_cands[i]; break; }
                        }
                    }
                    if (chosen < 0) chosen = last_pos;
                    SELECTED[0] = chosen;
                    sh_done = 1;
                } else {
                    sh_target_mass = (u_scaled - cand_res) * kept_mass;
                }
            }
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sh_done != 0) return;

auto is_excluded = [&](uint col) -> bool {
    if constexpr (MODE != 1) return false;
    if (!sh_excl) return false;
    for (uint i = 0u; i < uint(K); ++i) if (int(col) == sh_cands[i]) return true;
    return false;
};

float res2_sum = 0.0f;
int res2_last = -1;
if constexpr (MODE == 2) {
    for (uint col = tid; col < uint(V); col += 256u) {
        const float pc = admitted_prob(col);
        if (pc > 0.0f) {
            const float qc = max(0.0f, FULL_Q[col]);
            const float d = max(0.0f, pc - qc);
            if (d > 0.0f) {
                res2_sum += d;
                res2_last = int(col);
            }
        }
    }
    const float sg_z = simd_sum(res2_sum);
    threadgroup float tg_z[8];
    if (lane == 0u) tg_z[sg] = sg_z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float z = 0.0f;
        for (uint s = 0u; s < 8u; ++s) z += tg_z[s];
        const ulong seed = (ulong(SEEDS[1]) << 32) | ulong(SEEDS[0]);
        const float u = uniform01(seed, 5u);
        if (!(z > 0.0f) || !isfinite(z)) {
            sh_use_res2 = 0u;
            sh_target_mass = u * kept_mass;
        } else {
            sh_use_res2 = 1u;
            sh_target_mass = u * z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

float my_sum = 0.0f;
int my_last = -1;
if constexpr (MODE == 2) {
    if (sh_use_res2 != 0u) {
        my_sum = res2_sum;
        my_last = res2_last;
    } else {
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (v > cut_l || (v == cut_l && int(col) <= cut_id)) {
                my_sum += metal::exp(v - rmax);
                my_last = int(col);
            }
        }
    }
} else {
    for (uint col = tid; col < uint(V); col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        if (v > cut_l || (v == cut_l && int(col) <= cut_id)) {
            if (is_excluded(col)) continue;
            my_sum += metal::exp(v - rmax);
            my_last = int(col);
        }
    }
}

// Exclusive prefix sum across 256 threads.
const float sg_inc = simd_prefix_inclusive_sum(my_sum);
const float sg_exc = sg_inc - my_sum;
const float sg_tot = simd_broadcast(sg_inc, 31);
threadgroup float sg_sums[8];
threadgroup int tg_last[256];
tg_last[tid] = my_last;
if (lane == 0u) sg_sums[sg] = sg_tot;
threadgroup_barrier(mem_flags::mem_threadgroup);

float sg_base = 0.0f;
for (uint s = 0u; s < sg; ++s) sg_base += sg_sums[s];
const float before = sg_base + sg_exc;
const float after = before + my_sum;
float target = sh_target_mass;
if constexpr (MODE == 1 && K == 1) {
    if (sh_copy_residual != 0u) {
        float outside_sum = 0.0f;
        for (uint s = 0u; s < 8u; ++s) outside_sum += sg_sums[s];
        if (!(outside_sum > 0.0f) || !isfinite(outside_sum)) {
            // No valid conditional residual remains; the point-mass target fallback is the copy token.
            if (tid == 0u) SELECTED[0] = sh_cands[0];
            return;
        }
        target *= outside_sum;
    }
}

threadgroup int tg_hit[256];
tg_hit[tid] = -1;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (my_sum > 0.0f && target >= before && target < after) {
    float acc = before;
    int hit = my_last;
    if constexpr (MODE == 2) {
        if (sh_use_res2 != 0u) {
            for (uint col = tid; col < uint(V); col += 256u) {
                const float pc = admitted_prob(col);
                if (pc > 0.0f) {
                    const float qc = max(0.0f, FULL_Q[col]);
                    const float d = max(0.0f, pc - qc);
                    if (d > 0.0f) {
                        acc += d;
                        if (acc >= target) { hit = int(col); break; }
                    }
                }
            }
        } else {
            for (uint col = tid; col < uint(V); col += 256u) {
                if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
                const float raw = float(src[col]);
                if (isnan(raw) || raw == QWEN4_MASKED) continue;
                const float v = unit_t ? raw : (raw / temp);
                if (v > cut_l || (v == cut_l && int(col) <= cut_id)) {
                    acc += metal::exp(v - rmax);
                    if (acc >= target) { hit = int(col); break; }
                }
            }
        }
    } else {
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (v > cut_l || (v == cut_l && int(col) <= cut_id)) {
                if (is_excluded(col)) continue;
                acc += metal::exp(v - rmax);
                if (acc >= target) { hit = int(col); break; }
            }
        }
    }
    tg_hit[tid] = hit;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    int tok = -1;
    for (uint t = 0u; t < 256u; ++t) {
        if (tg_hit[t] >= 0) { tok = tg_hit[t]; break; }
    }
    if (tok < 0) {
        for (int t = 255; t >= 0; --t) {
            if (tg_last[t] >= 0) { tok = tg_last[t]; break; }
        }
        if (tok < 0) tok = (cut_id >= 0 && cut_id < int(V)) ? cut_id : 0;
    }
    SELECTED[0] = tok;
}
