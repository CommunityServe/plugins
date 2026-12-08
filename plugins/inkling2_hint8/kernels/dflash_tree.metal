// Inkling 2 DFlash2: per-lane GPU best-first draft tree builder (up to W <= 16 verify rows per lane).
// Expands top-C candidates (greedy) or Gumbel-top-C without replacement (sampled) from the R x K x K lattice,
// calibrated via logit(p) = slope * logit(q) + intercept[pos], and merges any host lookup/copy chain into the tree.
// TREE_OPT bitmask (greedy `!sampled` only; `sampled` is always unchanged):
//   bit 0 (1): RAW_Q       - pass raw PROBS[p_off + picked] to est_prob and SCORES instead of mass-normalized r_next
//   bit 1 (2): WIDE_CH     - ch_lim = min(max_ch, uint(K)) instead of min(max_ch, 4u)
//   bit 2 (4): NO_CAP_LEFT - when !has_copy, use eff = est_prob(...) and bound = path_score * eff without sibling `left` clipping
//   bit 3 (8): SUBPROB     - use raw PROBS[p_off + picked] directly with calibrated sub-probability weighting:
//                            q_cal = q[picked]^gamma / (q_tail^gamma + sum_{i<K} q[i]^gamma),
//                            gamma = cal_slope, q_tail = max(0, 1 - sum_{i<K} q[i]), then sigmoid(logit(q_cal) + pos_inter);
//                            skips sibling `left` clipping when !has_copy
// grid (B, 1, 1), threadgroup (1, 1, 1) when SIMD_TREE == 0; grid (B * 32, 1, 1), threadgroup (32, 1, 1) when SIMD_TREE != 0.
// Outputs:
//   TOKENS [B, W] i32, PARENT [B, W] i32, TMETA [B * W, 2] i32 ({ depth, ancestors_mask }),
//   NEXT_Q [B, W, K] f32 (normalized q_T at each node over its next position's K candidates),
//   DRAWS  [B, W, 4] u8  (placed drawn candidate indices 0..K-1 in draw order, 255 past placed count),
//   SCORES [B, W] f32    (node's draft probability q at its position, -1 for root / pure copy).
#ifndef SIMD_TREE
#define SIMD_TREE 0
#endif
#if SIMD_TREE
#define TREE_STORAGE threadgroup
#else
#define TREE_STORAGE
#endif

const uint b = threadgroup_position_in_grid.x;
const uint B = T1_shape[0];
if (b >= B) return;
#if SIMD_TREE
const uint lane = thread_index_in_threadgroup;
#else
const uint lane = 0u;
#endif

// SplitMix64 helpers for Gumbel-top-k without replacement.
auto mix64 = [](ulong v) -> ulong {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ul;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebul;
    return v ^ (v >> 31);
};
auto node_key = [&](ulong parent_key, uint tok) -> ulong {
    return mix64(parent_key + 0x9e3779b97f4a7c15ul * (ulong(tok) + 1ul));
};
auto gumbel = [&](ulong key, uint tok) -> float {
    const ulong h = mix64(key ^ (0xd1b54a32d192ed03ul * (ulong(tok) + 1ul)));
    const float u = (float(h >> 41) + 0.5f) * 0x1p-23f;
    return -metal::log(-metal::log(u));
};
const size_t cal_base = size_t(b) * (1u + R);
const float cal_slope = CALIB[cal_base];
float cal_inter[R];
#pragma clang loop unroll(full)
for (uint p = 0; p < R; ++p) cal_inter[p] = CALIB[cal_base + 1u + p];

auto est_prob = [&](float q, float pos_inter) -> float {
    const float qc = clamp(q, 1e-6f, 1.0f - 1e-6f);
    const float lq = metal::log(qc / (1.0f - qc));
    const float z = cal_slope * lq + pos_inter;
    return 1.0f / (1.0f + metal::exp(-z));
};

const int root_tok = T1[b];
const float temp = TEMPS[b];
const bool sampled = temp > 0.0f;
const bool opt_raw_q = !sampled && ((TREE_OPT & 1) != 0);
const bool opt_wide_ch = !sampled && ((TREE_OPT & 2) != 0);
const bool opt_no_cap_left = !sampled && ((TREE_OPT & 4) != 0);
const bool opt_subprob = !sampled && ((TREE_OPT & 8) != 0);
const ulong seed0 = (ulong(SEEDS[b * 2u + 1u]) << 32) | ulong(SEEDS[b * 2u + 0u]);
const uint copy_n = uint(max(0, COPY_LEN[b]));
const float copy_r = COPY_RATE[b];
const uint n_stops = uint(PARAMS[0]);
const uint max_ch = uint(PARAMS[1]);
const uint want_w = (PARAMS[2] > 0) ? min(uint(W), uint(PARAMS[2])) : uint(W);

TREE_STORAGE int r_tok[W];
TREE_STORAGE int r_par[W];
TREE_STORAGE int r_dep[W];
TREE_STORAGE uint r_anc[W];
TREE_STORAGE bool r_on_copy[W];
TREE_STORAGE bool r_expanded[W];
TREE_STORAGE float r_q[W];
TREE_STORAGE ulong r_key[W];
TREE_STORAGE uchar r_draw[W][4];
TREE_STORAGE uchar r_placed[W];

// Per-node pending child queue for lazy sibling push (preserves exact prefix draw order without heap overflow).
TREE_STORAGE uchar c_idx[W][K];
TREE_STORAGE float c_score[W][K];
TREE_STORAGE float c_q[W][K];
TREE_STORAGE uchar c_len[W];
TREE_STORAGE uchar c_next[W];

// Max-heap over active frontier entries (at most one active child cursor + one copy node per placed node).
constexpr uint HCAP = 2u * W + 8u;
TREE_STORAGE float h_score[HCAP];
TREE_STORAGE uint h_parent[HCAP];
TREE_STORAGE uint h_pos[HCAP];
TREE_STORAGE uint h_idx[HCAP];   // candidate index in 0..K-1, or 255 for pure copy node
TREE_STORAGE uint h_order[HCAP]; // draw rank 0..c_len[par]-1 within parent (or 255 for copy)
TREE_STORAGE float h_q[HCAP];    // candidate probability used for est_prob / SCORES (-1 for copy)
TREE_STORAGE uint h_size;

#if SIMD_TREE
TREE_STORAGE int s_stops[16];
if (lane < n_stops) s_stops[lane] = STOPS[lane];
auto is_stop = [&](int tok) -> bool {
    for (uint i = 0; i < n_stops; ++i) if (s_stops[i] == tok) return true;
    return false;
};
#else
auto is_stop = [&](int tok) -> bool {
    for (uint i = 0; i < n_stops; ++i) if (STOPS[i] == tok) return true;
    return false;
};
#endif

for (uint i = lane; i < W; i += (SIMD_TREE ? 32u : 1u)) {
    r_tok[i] = root_tok;
    r_par[i] = -1;
    r_dep[i] = 0;
    r_anc[i] = 1u;
    r_on_copy[i] = false;
    r_expanded[i] = false;
    r_q[i] = -1.0f;
    r_key[i] = seed0;
    r_placed[i] = 0;
    c_len[i] = 0;
    c_next[i] = 0;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < 4u; ++c) r_draw[i][c] = 255u;
}

#define TREE_H_PUSH(sc_v, par_v, pos_v, idx_v, ord_v, pq_v) \
    do { \
        if (h_size < HCAP) { \
            uint cur = h_size++; \
            const float _sc = (sc_v); \
            while (cur > 0u) { \
                const uint p = (cur - 1u) >> 1; \
                if (h_score[p] >= _sc) break; \
                h_score[cur] = h_score[p]; \
                h_parent[cur] = h_parent[p]; \
                h_pos[cur] = h_pos[p]; \
                h_idx[cur] = h_idx[p]; \
                h_order[cur] = h_order[p]; \
                h_q[cur] = h_q[p]; \
                cur = p; \
            } \
            h_score[cur] = _sc; \
            h_parent[cur] = (par_v); \
            h_pos[cur] = (pos_v); \
            h_idx[cur] = (idx_v); \
            h_order[cur] = (ord_v); \
            h_q[cur] = (pq_v); \
        } \
    } while (false)

#define TREE_PUSH_NEXT(par_v) \
    do { \
        const uint _par = (par_v); \
        const uint _ord = uint(c_next[_par]); \
        if (_ord < uint(c_len[_par])) { \
            c_next[_par] = uchar(_ord + 1u); \
            TREE_H_PUSH(c_score[_par][_ord], _par, uint(r_dep[_par]), uint(c_idx[_par][_ord]), _ord, c_q[_par][_ord]); \
        } \
    } while (false)

#define TREE_RECORD_CAND(row_v, ch_v, picked_v, tok_v, q_raw_v, r_next_v, path_v) \
    do { \
        const int _tok = (tok_v); \
        /* Greedy never verifies a stop token (the trunk emits it as next_token); sampled keeps it for stopPending. */ \
        if (sampled || !is_stop(_tok)) { \
            const bool joins = has_copy && (_tok == copy_tok); \
            if (joins) copy_joined = true; \
            float q_prob; \
            float p_est; \
            if (sampled) { \
                q_prob = q_desc[(ch_v)]; \
                p_est = est_prob(q_prob, pos_inter); \
            } else if (opt_subprob) { \
                const float q_raw = (q_raw_v); \
                const float q_cal = (sub_denom > 0.0f && q_raw > 0.0f) ? (metal::pow(q_raw, cal_slope) / sub_denom) : 0.0f; \
                q_prob = q_cal; \
                if (q_cal > 0.0f) { \
                    const float qc = clamp(q_cal, 1e-6f, 1.0f - 1e-6f); \
                    p_est = 1.0f / (1.0f + metal::exp(-(metal::log(qc / (1.0f - qc)) + pos_inter))); \
                } else { \
                    p_est = 0.0f; \
                } \
            } else { \
                q_prob = opt_raw_q ? (q_raw_v) : (r_next_v); \
                p_est = est_prob(q_prob, pos_inter); \
            } \
            float eff; \
            if ((opt_no_cap_left || opt_subprob) && !has_copy) { \
                eff = p_est; \
                bound = (path_v) * eff; \
            } else { \
                const float cap = joins ? (left + reserved) : left; \
                const float own = min(p_est, max(cap, 0.0f)); \
                eff = joins ? max(own, reserved) : own; \
                left = joins ? max(0.0f, cap - eff) : max(0.0f, left - own); \
                if (joins) reserved = 0.0f; \
                bound = min(bound, (path_v) * eff); \
            } \
            c_idx[(row_v)][n_cand] = uchar(picked_v); \
            c_score[(row_v)][n_cand] = bound; \
            c_q[(row_v)][n_cand] = q_prob; \
            ++n_cand; \
        } \
    } while (false)

// Root = row 0 (t1).
if (lane == 0u) {
    h_size = 0u;
    r_tok[0] = root_tok;
    r_par[0] = -1;
    r_dep[0] = 0;
    r_anc[0] = 1u;
    r_on_copy[0] = (copy_n > 0u);
    r_q[0] = 1.0f;
    r_key[0] = seed0;
}
#if SIMD_TREE
simdgroup_barrier(mem_flags::mem_threadgroup);
#endif

uint made = 1u;
bool do_exp = (want_w > 1u);
uint exp_row = 0u;
uint exp_pos = 0u;
uint exp_idx = 0u;
float exp_sc = 1.0f;

while (true) {
    if (do_exp && exp_pos < R) {
        const uint row = exp_row;
        const uint pos = exp_pos;
        const uint pred_i = exp_idx;
        const float path_score = exp_sc;
        if (lane == 0u) r_expanded[row] = true;
        const size_t p_off = (((size_t(b) * R + pos) * K) + pred_i) * K;
        const size_t c_off = (size_t(b) * R + pos) * K;
        const float pos_inter = cal_inter[pos];
        const bool has_copy = !sampled && r_on_copy[row] && pos < copy_n;
        const int copy_tok = has_copy ? COPY_IDS[b * MAX_COPY + pos] : -1;
        const float c_rate = has_copy ? copy_r : 0.0f;
        const uint ch_lim = (sampled || !opt_wide_ch) ? min(max_ch, 4u) : min(max_ch, uint(K));
        const size_t nq_off = (size_t(b) * W + row) * K;
        uint taken = 0u;
        float bound = path_score;
        float left = 1.0f - c_rate;
        float reserved = c_rate;
        bool copy_joined = false;
        uint n_cand = 0u;
        float q_desc[4];
#if SIMD_TREE
        const float q_i = (lane < K) ? PROBS[p_off + lane] : 0.0f;
        const int cand_tok_i = (lane < K) ? CANDS[c_off + lane] : 0;
        const float top = simd_max((lane < K) ? max(0.0f, q_i) : 0.0f);
        const float log_top = (sampled && top > 0.0f) ? metal::log(top) : 0.0f;
        const float wt_i = (lane < K) ? ((!sampled || !(q_i > 0.0f)) ? q_i : metal::exp((metal::log(q_i) - log_top) / temp)) : 0.0f;
        float mass = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) mass += simd_shuffle(wt_i, ushort(i));
        const float r_next_i = (mass > 0.0f) ? (wt_i / mass) : wt_i;
        if (lane < K) NEXT_Q[nq_off + lane] = r_next_i;
        // Lane 0 reads a sampled child's q back from NEXT_Q (below): the lanes' device writes are ordered before it.
        simdgroup_barrier(mem_flags::mem_device);
        float gkey_i = INK_MASKED;
        if (sampled) {
            gkey_i = (lane < K && r_next_i > 0.0f) ? (metal::log(r_next_i) + gumbel(r_key[row], uint(cand_tok_i))) : INK_MASKED;
            uint qt = 0u;
            for (uint ch = 0u; ch < ch_lim; ++ch) {
                const bool q_act = (lane < K) && ((qt & (1u << lane)) == 0u) && (r_next_i > 0.0f);
                const float q_best = simd_max(q_act ? r_next_i : INK_MASKED);
                const uint qp = simd_min((q_act && r_next_i == q_best) ? lane : uint(K));
                if (qp == K) {
                    q_desc[ch] = 0.0f;
                } else {
                    qt |= (1u << qp);
                    q_desc[ch] = simd_shuffle(r_next_i, ushort(qp));
                }
            }
        }
        float sub_denom = 0.0f;
        if (opt_subprob) {
            float q_sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) q_sum += simd_shuffle(q_i, ushort(i));
            const float q_tail = max(0.0f, 1.0f - q_sum);
            const float pow_i = (lane < K && q_i > 0.0f) ? metal::pow(q_i, cal_slope) : 0.0f;
            sub_denom = (q_tail > 0.0f) ? metal::pow(q_tail, cal_slope) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) sub_denom += simd_shuffle(pow_i, ushort(i));
        }
        for (uint ch = 0; ch < ch_lim; ++ch) {
            const bool act = !sampled
                ? ((lane < K) && ((taken & (1u << lane)) == 0u) && (q_i > 0.0f))
                : ((lane < K) && ((taken & (1u << lane)) == 0u) && (gkey_i > INK_MASKED));
            const float val = !sampled ? (act ? q_i : INK_MASKED) : (act ? gkey_i : INK_MASKED);
            const float best_v = simd_max(val);
            const uint picked = simd_min((act && val == best_v) ? lane : uint(K));
            if (picked == K) break;
            taken |= (1u << picked);
            const int tok_p = simd_shuffle(cand_tok_i, ushort(picked));
            const float q_p = simd_shuffle(q_i, ushort(picked));
            const float rn_p = simd_shuffle(r_next_i, ushort(picked));
            if (lane == 0u) {
                TREE_RECORD_CAND(row, ch, picked, tok_p, q_p, rn_p, path_score);
            }
        }
#else
        float q[K];
        float r_next_row[K];
        float top = 0.0f;
        float q_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            q[i] = PROBS[p_off + i];
            top = max(top, q[i]);
            q_sum += q[i];
        }
        const float log_top = (sampled && top > 0.0f) ? metal::log(top) : 0.0f;
        float mass = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            const float wt = (!sampled || !(q[i] > 0.0f)) ? q[i] : metal::exp((metal::log(q[i]) - log_top) / temp);
            r_next_row[i] = wt;
            mass += wt;
        }
        if (mass > 0.0f) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) {
                r_next_row[i] /= mass;
                NEXT_Q[nq_off + i] = r_next_row[i];
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) NEXT_Q[nq_off + i] = r_next_row[i];
        }
        float gkey[K];
        if (sampled) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) {
                gkey[i] = (r_next_row[i] > 0.0f) ? (metal::log(r_next_row[i]) + gumbel(r_key[row], uint(CANDS[c_off + i]))) : INK_MASKED;
            }
            uint qt = 0u;
            for (uint ch = 0u; ch < ch_lim; ++ch) {
                uint qp = K;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < K; ++i) {
                    if ((qt & (1u << i)) == 0u && r_next_row[i] > 0.0f) {
                        if (qp == K || r_next_row[i] > r_next_row[qp]) qp = i;
                    }
                }
                if (qp == K) {
                    q_desc[ch] = 0.0f;
                } else {
                    qt |= (1u << qp);
                    q_desc[ch] = r_next_row[qp];
                }
            }
        }
        float sub_denom = 0.0f;
        if (opt_subprob) {
            const float q_tail = max(0.0f, 1.0f - q_sum);
            sub_denom = (q_tail > 0.0f) ? metal::pow(q_tail, cal_slope) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < K; ++i) {
                if (q[i] > 0.0f) sub_denom += metal::pow(q[i], cal_slope);
            }
        }
        for (uint ch = 0; ch < ch_lim; ++ch) {
            uint picked = K;
            if (!sampled) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < K; ++i) {
                    if ((taken & (1u << i)) == 0u && q[i] > 0.0f) {
                        if (picked == K || q[i] > q[picked]) picked = i;
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < K; ++i) {
                    if ((taken & (1u << i)) == 0u && gkey[i] > INK_MASKED) {
                        if (picked == K || gkey[i] > gkey[picked]) picked = i;
                    }
                }
            }
            if (picked == K) break;
            taken |= (1u << picked);
            const int tok = CANDS[c_off + picked];
            TREE_RECORD_CAND(row, ch, picked, tok, q[picked], r_next_row[picked], path_score);
        }
#endif
        if (lane == 0u) {
            c_len[row] = uchar(n_cand);
            c_next[row] = 0u;
            TREE_PUSH_NEXT(row);
            if (has_copy && !copy_joined && !is_stop(copy_tok)) {
                TREE_H_PUSH(path_score * c_rate, row, pos, 255u, 255u, -1.0f);
            }
        }
    }

    bool do_loop = false;
    do_exp = false;
    if (lane == 0u) {
        do_loop = (h_size > 0u && made < want_w);
        if (do_loop) {
            // Pop max.
            const float sc = h_score[0];
            const uint par = h_parent[0];
            const uint pos = h_pos[0];
            const uint idx = h_idx[0];
            const uint ord = h_order[0];
            const float pq = h_q[0];
            --h_size;
            if (h_size > 0u) {
                const float ls = h_score[h_size];
                const uint lp = h_parent[h_size];
                const uint lpos = h_pos[h_size];
                const uint li = h_idx[h_size];
                const uint lo = h_order[h_size];
                const float lq = h_q[h_size];
                uint cur = 0u;
                while (true) {
                    uint l = cur * 2u + 1u;
                    if (l >= h_size) break;
                    uint r = l + 1u;
                    uint best = (r < h_size && h_score[r] > h_score[l]) ? r : l;
                    if (ls >= h_score[best]) break;
                    h_score[cur] = h_score[best];
                    h_parent[cur] = h_parent[best];
                    h_pos[cur] = h_pos[best];
                    h_idx[cur] = h_idx[best];
                    h_order[cur] = h_order[best];
                    h_q[cur] = h_q[best];
                    cur = best;
                }
                h_score[cur] = ls;
                h_parent[cur] = lp;
                h_pos[cur] = lpos;
                h_idx[cur] = li;
                h_order[cur] = lo;
                h_q[cur] = lq;
            }
            if (ord != 255u) {
                TREE_PUSH_NEXT(par);
                const uint pl = uint(r_placed[par]);
                if (pl < 4u) r_draw[par][pl] = uchar(idx);
                r_placed[par] = uchar(pl + 1u);
            }
            const uint row = made++;
            const bool is_copy = (idx == 255u);
            const int tok = is_copy ? COPY_IDS[b * MAX_COPY + pos] : CANDS[(size_t(b) * R + pos) * K + idx];
            r_tok[row] = tok;
            r_par[row] = int(par);
            r_dep[row] = int(pos + 1u);
            r_anc[row] = r_anc[par] | (1u << row);
            r_on_copy[row] = r_on_copy[par] && (pos < copy_n) && (tok == COPY_IDS[b * MAX_COPY + pos]);
            r_q[row] = is_copy ? -1.0f : (sampled ? NEXT_Q[(size_t(b) * W + par) * K + idx] : pq);
            r_key[row] = node_key(r_key[par], uint(tok));

            if (!is_stop(tok)) {
                if (!is_copy && pos + 1u < R) {
                    do_exp = true;
                    exp_row = row;
                    exp_pos = pos + 1u;
                    exp_idx = idx;
                    exp_sc = sc;
                } else if (r_on_copy[row] && pos + 1u < copy_n && !sampled) {
                    const int ntok = COPY_IDS[b * MAX_COPY + pos + 1u];
                    if (!is_stop(ntok)) TREE_H_PUSH(sc * copy_r, row, pos + 1u, 255u, 255u, -1.0f);
                }
            }
        }
    }
#if SIMD_TREE
    if (!simd_any(do_loop)) break;
    if (simd_any(do_exp)) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        do_exp = true;
        exp_row = simd_shuffle(exp_row, ushort(0));
        exp_pos = simd_shuffle(exp_pos, ushort(0));
        exp_idx = simd_shuffle(exp_idx, ushort(0));
        exp_sc = simd_shuffle(exp_sc, ushort(0));
    }
#else
    if (!do_loop) break;
#endif
}

#undef TREE_RECORD_CAND
#undef TREE_PUSH_NEXT
#undef TREE_H_PUSH

#if SIMD_TREE
simdgroup_barrier(mem_flags::mem_threadgroup);
#endif

// Write outputs, clearing unplaced draw slots so sampled rejection tests ONLY the placed prefix 0..r_placed[row]-1.
for (uint row = lane; row < W; row += (SIMD_TREE ? 32u : 1u)) {
    const size_t at = size_t(b) * W + row;
    TOKENS[at] = r_tok[row];
    PARENT[at] = r_par[row];
    TMETA[at * 2u + 0u] = r_dep[row];
    TMETA[at * 2u + 1u] = int(r_anc[row]);
    SCORES[at] = r_q[row];
    const uint placed = uint(r_placed[row]);
    #pragma clang loop unroll(full)
    for (uint ch = 0u; ch < 4u; ++ch) DRAWS[at * 4u + ch] = (ch < placed) ? r_draw[row][ch] : 255u;
#if !SIMD_TREE
    if (!r_expanded[row]) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < K; ++k) NEXT_Q[at * K + k] = 0.0f;
    }
#endif
}
#if SIMD_TREE
for (uint idx = lane; idx < W * K; idx += 32u) {
    const uint row = idx / K;
    if (!r_expanded[row]) NEXT_Q[size_t(b) * W * K + idx] = 0.0f;
}
#endif
