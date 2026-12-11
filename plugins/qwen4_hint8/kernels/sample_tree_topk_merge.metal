// Qwen4 HINT8: 16-lane warp-shuffle K-way merge over per-shard top-K results (top_k <= 64).
// Also applies top_p / min_p truncation and computes TOPK_IDS, TOPK_PROBS, ACCEPT_P.
// grid (256, B * W, 1), threadgroup (256, 1, 1). Requires SHARDS <= 32.
// SHARD_VALS [B * W, SHARDS, K_CAP] f32, SHARD_IDS [B * W, SHARDS, K_CAP] i32.
// LPARAMS [B, 4] f32 = { temp, float(top_k), top_p, min_p }, DRAFT_TOKS [B * W] i32.
// TOPK_IDS [B * W, K_CAP] i32, TOPK_PROBS [B * W, K_CAP] f32, ACCEPT_P [B * W] f32.
#define QWEN4_MASKED (-INFINITY)

const uint row = threadgroup_position_in_grid.y;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

if (sg != 0u) return;

const uint b = row / uint(W);
const float temp = LPARAMS[b * 4u + 0u];
const uint top_k = uint(LPARAMS[b * 4u + 1u]);
const float top_p = LPARAMS[b * 4u + 2u];
const float min_p = LPARAMS[b * 4u + 3u];
const bool sampled = temp > 0.0f;
const uint k_lim = (!sampled || top_k == 1u) ? 1u : min(max(top_k, 1u), uint(K_CAP));

const size_t row_shard_base = size_t(row) * size_t(SHARDS) * size_t(K_CAP);
uint ptr = 0u;
float v_cur = QWEN4_MASKED;
int id_cur = 0x7FFFFFFF;
if (lane < uint(SHARDS)) {
    const size_t idx = row_shard_base + size_t(lane) * size_t(K_CAP);
    const int lid = SHARD_IDS[idx];
    const float lv = SHARD_VALS[idx];
    if (lid >= 0 && lv > QWEN4_MASKED) {
        v_cur = lv;
        id_cur = lid;
    }
}

threadgroup float top_v[K_CAP];
threadgroup int top_id[K_CAP];
uint k_cnt = 0u;

for (uint step = 0u; step < k_lim; ++step) {
    float bv = v_cur;
    int bi = id_cur;
    uint bl = lane;
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        const uint ol = simd_shuffle_xor(bl, off);
        if (ov > bv || (ov == bv && (oi < bi || (oi == bi && ol < bl)))) {
            bv = ov;
            bi = oi;
            bl = ol;
        }
    }
    if (bi == 0x7FFFFFFF || bv == QWEN4_MASKED) break;
    if (lane == 0u) {
        top_v[step] = bv;
        top_id[step] = bi;
    }
    k_cnt = step + 1u;
    if (lane == bl) {
        ++ptr;
        v_cur = QWEN4_MASKED;
        id_cur = 0x7FFFFFFF;
        if (ptr < k_lim) {
            const size_t idx = row_shard_base + size_t(lane) * size_t(K_CAP) + ptr;
            const int lid = SHARD_IDS[idx];
            const float lv = SHARD_VALS[idx];
            if (lid >= 0 && lv > QWEN4_MASKED) {
                v_cur = lv;
                id_cur = lid;
            }
        }
    }
}

const size_t out_base = size_t(row) * size_t(K_CAP);
if (lane == 0u) {
    if (k_cnt == 0u) {
        for (uint i = 0u; i < uint(K_CAP); ++i) {
            TOPK_IDS[out_base + i] = (i == 0u) ? 0 : -1;
            TOPK_PROBS[out_base + i] = (i == 0u) ? 1.0f : 0.0f;
        }
        ACCEPT_P[row] = 0.0f;
    } else if (!sampled || top_k == 1u) {
        const int best_tok = top_id[0];
        for (uint i = 0u; i < uint(K_CAP); ++i) {
            TOPK_IDS[out_base + i] = (i == 0u) ? best_tok : -1;
            TOPK_PROBS[out_base + i] = (i == 0u) ? 1.0f : 0.0f;
        }
        float ap = 0.0f;
        if constexpr (HAS_DRAFT != 0) {
            if (DRAFT_TOKS[row] == best_tok) ap = 1.0f;
        }
        ACCEPT_P[row] = ap;
    } else {
        const float rmax = top_v[0];
        const float min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : QWEN4_MASKED;
        float topk_mass = 0.0f;
        for (uint i = 0u; i < k_cnt; ++i) {
            topk_mass += metal::exp(top_v[i] - rmax);
        }
        const bool has_p = (top_p > 0.0f && top_p < 1.0f);
        const float p_lim = top_p * topk_mass;
        float cm = 0.0f;
        uint kept_n = 0u;
        for (uint i = 0u; i < k_cnt; ++i) {
            if (i > 0u && min_p > 0.0f && top_v[i] < min_p_cut) break;
            cm += metal::exp(top_v[i] - rmax);
            kept_n = i + 1u;
            if (has_p && cm >= p_lim) break;
        }
        const float denom = (cm > 0.0f) ? cm : 1.0f;
        for (uint i = 0u; i < uint(K_CAP); ++i) {
            if (i < kept_n) {
                TOPK_IDS[out_base + i] = top_id[i];
                TOPK_PROBS[out_base + i] = metal::exp(top_v[i] - rmax) / denom;
            } else {
                TOPK_IDS[out_base + i] = -1;
                TOPK_PROBS[out_base + i] = 0.0f;
            }
        }
        float ap = 0.0f;
        if constexpr (HAS_DRAFT != 0) {
            const int dtok = DRAFT_TOKS[row];
            if (dtok >= 0) {
                for (uint i = 0u; i < kept_n; ++i) {
                    if (top_id[i] == dtok) {
                        ap = metal::exp(top_v[i] - rmax) / denom;
                        break;
                    }
                }
            }
        }
        ACCEPT_P[row] = ap;
    }
}
