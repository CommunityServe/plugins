// Qwen4 HINT8: find exact top-k / top-p / min-p filter cutoff per verify row via 512-bin adaptive ord zoom + exact boundary scan.
// Also computes per-row draft acceptance probability ACCEPT_P[row] when HAS_DRAFT != 0.
// grid (256, B * W, 1), threadgroup (256, 1, 1).
// VROW [B * W, 4] f32 = { row_max, cut_logit, as_type<float>(cut_last_id), kept_mass }.
// A token col is admitted iff (v > cut_logit) || (v == cut_logit && int(col) <= cut_last_id), matching ranksDescending.
#define QWEN4_MASKED (-INFINITY)

const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint b = row / uint(W);
const float temp = LPARAMS[b * 4u + 0u];
const uint top_k = uint(LPARAMS[b * 4u + 1u]);
const float top_p = LPARAMS[b * 4u + 2u];
const float min_p = LPARAMS[b * 4u + 3u];
const bool sampled = temp > 0.0f;
const bool unit_t = (!sampled || temp == 1.0f);
const device T* src = LOGITS + size_t(row) * size_t(STRIDE);

auto emit_row = [&](float out_rmax, float out_cl, int out_cid, float out_km, bool degenerate) {
    const size_t o = size_t(row) * 4u;
    VROW[o + 0u] = out_rmax;
    VROW[o + 1u] = out_cl;
    VROW[o + 2u] = as_type<float>(out_cid);
    VROW[o + 3u] = out_km;
    if constexpr (HAS_DRAFT != 0) {
        float ap = 0.0f;
        const int dtok = DRAFT_TOKS[row];
        if (dtok >= 0 && uint(dtok) < uint(V)) {
            bool sup = false;
            if constexpr (MASK != 0) sup = SUPPRESS[uint(dtok)];
            if (!sup) {
                const float raw = float(src[uint(dtok)]);
                if (!isnan(raw) && raw != QWEN4_MASKED) {
                    const float v = unit_t ? raw : (raw / temp);
                    if (degenerate) {
                        ap = (dtok == out_cid) ? 1.0f : 0.0f;
                    } else if (v > out_cl || (v == out_cl && dtok <= out_cid)) {
                        ap = metal::exp(v - out_rmax) / out_km;
                    }
                }
            }
        }
        ACCEPT_P[row] = ap;
    } else {
        ACCEPT_P[row] = 0.0f;
    }
};

auto f32_to_ord = [](float x) -> uint {
    if (x == 0.0f) x = 0.0f;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
};

auto ord_to_f32 = [](uint o) -> float {
    uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
    return as_type<float>(u);
};

// Merge shards in thread 0.
threadgroup float sh_max;
threadgroup float sh_sum;
threadgroup uint sh_adm;
threadgroup int sh_argmax;
if (tid == 0u) {
    float gmx = QWEN4_MASKED;
    int gid = int(V);
    uint gadm = 0u;
    for (uint s = 0u; s < uint(SHARDS); ++s) {
        const size_t at = (size_t(row) * uint(SHARDS) + s) * 4u;
        const float sm = PMASS[at + 0u];
        const int si = as_type<int>(PMASS[at + 3u]);
        gadm += uint(PMASS[at + 2u]);
        if (sm > gmx || (sm == gmx && si < gid)) { gmx = sm; gid = si; }
    }
    if (gadm == 0u || gid >= int(V)) gid = 0;
    float gsum = 0.0f;
    if (sampled && gmx > QWEN4_MASKED) {
        for (uint s = 0u; s < uint(SHARDS); ++s) {
            const size_t at = (size_t(row) * uint(SHARDS) + s) * 4u;
            const float sm = PMASS[at + 0u];
            if (sm > QWEN4_MASKED) gsum += PMASS[at + 1u] * metal::exp(sm - gmx);
        }
    }
    sh_max = gmx;
    sh_sum = gsum;
    sh_adm = gadm;
    sh_argmax = gid;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float rmax = sh_max;
const float rsum = sh_sum;
const uint radm = sh_adm;
const int rargmax = sh_argmax;

// Fast exit: greedy, top_k == 1, or <= 1 admitted token.
if (!sampled || top_k == 1u || radm <= 1u || !(rsum > 0.0f)) {
    if (tid == 0u) {
        emit_row(rmax, rmax, rargmax, 1.0f, true);
    }
    return;
}

const float min_p_cut = (min_p > 0.0f) ? (rmax + metal::log(min_p)) : QWEN4_MASKED;
const bool has_k = (top_k > 0u && top_k < radm);
const bool has_p = (top_p > 0.0f && top_p < 1.0f);

// Fast exit: no top-k and no top-p (temperature + optional min-p only).
if (!has_k && !has_p) {
    float km = rsum;
    if (min_p > 0.0f) {
        float loc = 0.0f;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (v >= min_p_cut) loc += metal::exp(v - rmax);
        }
        loc = simd_sum(loc);
        threadgroup float ps[8];
        if (lane == 0u) ps[sg] = loc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            km = 0.0f;
            for (uint s = 0u; s < 8u; ++s) km += ps[s];
        }
    }
    if (tid == 0u) {
        emit_row(rmax, min_p_cut, int(V), (km > 0.0f) ? km : 1.0f, false);
    }
    return;
}

constexpr uint NBINS = 512;
constexpr uint BCAP = 512;
constexpr float SPAN = 20.0f;
constexpr float INV_STEP = float(NBINS - 2u) / SPAN;

threadgroup atomic_uint bin_cnt[NBINS];
threadgroup atomic_uint bin_mass[NBINS];
threadgroup float a_val[BCAP];
threadgroup int a_id[BCAP];
threadgroup atomic_uint a_n;
threadgroup float b_val[BCAP];
threadgroup int b_id[BCAP];
threadgroup atomic_uint b_n;

threadgroup uint sh_ord_hi;
threadgroup uint sh_ord_lo;
threadgroup uint sh_use_lin;
threadgroup uint sh_mode; // 0=zoom, 1=final_collect, 2=exact_tie
threadgroup uint sh_cb_first;
threadgroup uint sh_cb_last;
threadgroup uint sh_tie_ord;
threadgroup uint sh_ccb;
threadgroup uint sh_cprev;
threadgroup uint sh_above_cnt;
threadgroup float sh_above_mass;
threadgroup float sh_min_above;
threadgroup float sh_topk_mass;
threadgroup uint sh_need_minp;
threadgroup float sh_cl;
threadgroup int sh_cid;
threadgroup float sh_cm;
threadgroup uint sh_tie_need;
threadgroup uint sh_tie_an0;

threadgroup uint sg_cnt[8];
threadgroup float sg_mass[8];
threadgroup float sg_min_v[8];
threadgroup uint sg_hcnt[8];
threadgroup float sg_hmass[8];

auto sort_buf_desc = [](threadgroup float* vals, threadgroup int* ids, uint n) {
    for (uint i = 1u; i < n; ++i) {
        const float vv = vals[i];
        const int ii = ids[i];
        int j = int(i) - 1;
        while (j >= 0 && (vv > vals[j] || (vv == vals[j] && ii < ids[j]))) {
            vals[j + 1] = vals[j];
            ids[j + 1] = ids[j];
            --j;
        }
        vals[j + 1] = vv;
        ids[j + 1] = ii;
    }
};

auto sort_ids_asc = [](threadgroup int* ids, uint n) {
    for (uint i = 1u; i < n; ++i) {
        const int ii = ids[i];
        int j = int(i) - 1;
        while (j >= 0 && ids[j] > ii) {
            ids[j + 1] = ids[j];
            --j;
        }
        ids[j + 1] = ii;
    }
};

const uint ord_rmax = f32_to_ord(rmax);

// ─────────────────────────────────────────────────────────────────────────────
// Path A: has_k && top_k <= BCAP
// ─────────────────────────────────────────────────────────────────────────────
if (has_k && top_k <= BCAP) {
    if (tid == 0u) {
        sh_ord_hi = ord_rmax;
        sh_ord_lo = 0u;
        sh_use_lin = 1u;
        sh_mode = 0u;
        sh_cb_first = 0u;
        sh_tie_ord = ord_rmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint zoom = 0u; zoom < 8u; ++zoom) {
        for (uint i = tid; i < NBINS; i += 256u) {
            atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint o_hi = sh_ord_hi;
        const uint o_lo = sh_ord_lo;
        const bool use_lin = (sh_use_lin != 0u);
        const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
        const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));

        uint loc_above = 0u;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            if (vo > o_hi) {
                ++loc_above;
            } else if (vo >= o_lo) {
                uint bin;
                if (use_lin) {
                    const float diff = rmax - v;
                    if (diff <= 0.0f) bin = 0u;
                    else if (diff >= SPAN) bin = NBINS - 1u;
                    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
                } else {
                    bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                }
                atomic_fetch_add_explicit(&bin_cnt[bin], 1u, memory_order_relaxed);
            }
        }
        loc_above = simd_sum(loc_above);
        if (lane == 0u) sg_cnt[sg] = loc_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint above_c = 0u;
            for (uint s = 0u; s < 8u; ++s) above_c += sg_cnt[s];

            uint cc = above_c;
            uint cb = NBINS - 1u;
            uint cb_cnt = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= top_k) {
                    cb = i;
                    cb_cnt = bc;
                    break;
                }
                cc += bc;
            }

            if (cb_cnt <= BCAP) {
                sh_cb_first = cb;
                sh_mode = 1u;
            } else if (use_lin) {
                if (cb == 0u) {
                    sh_tie_ord = ord_rmax;
                    sh_mode = 2u;
                } else if (cb == NBINS - 1u) {
                    const uint o_sp = f32_to_ord(rmax - SPAN);
                    const uint nh = min(o_hi, (o_sp <= 0xFFFFFFFDu) ? (o_sp + 2u) : o_sp);
                    if (o_lo >= nh) {
                        sh_tie_ord = nh;
                        sh_mode = 2u;
                    } else {
                        sh_ord_hi = nh;
                        sh_use_lin = 0u;
                    }
                } else {
                    const float hi_f = rmax - float(cb - 1u) / INV_STEP;
                    const float lo_f = (cb == NBINS - 2u) ? (rmax - SPAN) : (rmax - float(cb) / INV_STEP);
                    const uint o_hi_f = f32_to_ord(hi_f);
                    const uint o_lo_f = f32_to_ord(lo_f);
                    const uint nh = min(o_hi, (o_hi_f <= 0xFFFFFFFDu) ? (o_hi_f + 2u) : o_hi_f);
                    const uint nl = max(o_lo, (o_lo_f > 2u) ? (o_lo_f - 2u) : 0u);
                    if (nl >= nh) {
                        sh_tie_ord = nh;
                        sh_mode = 2u;
                    } else {
                        sh_ord_hi = nh;
                        sh_ord_lo = nl;
                        sh_use_lin = 0u;
                    }
                }
            } else {
                const ulong nh = ulong(o_hi) - ulong(cb) * step_u;
                const ulong cand_lo = ulong(o_hi) + 1ul;
                const ulong sub_lo = ulong(cb + 1u) * step_u;
                const ulong nl = (cand_lo > sub_lo) ? max(ulong(o_lo), cand_lo - sub_lo) : ulong(o_lo);
                if (nl >= nh || step_u == 1ul || zoom == 7u) {
                    sh_tie_ord = uint(nh);
                    sh_mode = 2u;
                } else {
                    sh_ord_hi = uint(nh);
                    sh_ord_lo = uint(nl);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_mode != 0u) break;
    }

    if (sh_mode == 1u) {
        if (tid == 0u) {
            atomic_store_explicit(&a_n, 0u, memory_order_relaxed);
            atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint o_hi = sh_ord_hi;
        const uint o_lo = sh_ord_lo;
        const bool use_lin = (sh_use_lin != 0u);
        const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
        const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));
        const uint cb = sh_cb_first;

        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            bool in_a = false;
            bool in_b = false;
            if (vo > o_hi) {
                in_a = true;
            } else if (vo >= o_lo) {
                uint bin;
                if (use_lin) {
                    const float diff = rmax - v;
                    if (diff <= 0.0f) bin = 0u;
                    else if (diff >= SPAN) bin = NBINS - 1u;
                    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
                } else {
                    bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                }
                if (bin < cb) in_a = true;
                else if (bin == cb) in_b = true;
            }
            if (in_a) {
                const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
                if (apos < BCAP) { a_val[apos] = v; a_id[apos] = int(col); }
            } else if (in_b) {
                const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint an = min(atomic_load_explicit(&a_n, memory_order_relaxed), BCAP);
            const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
            sort_buf_desc(a_val, a_id, an);
            sort_buf_desc(b_val, b_id, bn);
            const uint need = (top_k > an) ? min(top_k - an, bn) : 0u;
            for (uint i = 0u; i < need; ++i) {
                a_val[an + i] = b_val[i];
                a_id[an + i] = b_id[i];
            }
        }
    } else {
        // EXACT_TIE on sh_tie_ord
        for (uint i = tid; i < NBINS; i += 256u) {
            atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
        }
        if (tid == 0u) atomic_store_explicit(&a_n, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tie_o = sh_tie_ord;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            if (vo > tie_o) {
                const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
                if (apos < BCAP) { a_val[apos] = v; a_id[apos] = int(col); }
            } else if (vo == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
                atomic_fetch_add_explicit(&bin_cnt[cbin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint an = min(atomic_load_explicit(&a_n, memory_order_relaxed), BCAP);
            sh_tie_an0 = an;
            const uint need = (top_k > an) ? (top_k - an) : 0u;
            uint cc = 0u;
            uint ccb = NBINS - 1u;
            uint cprev = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= need) {
                    ccb = i;
                    cprev = cc;
                    break;
                }
                cc += bc;
            }
            sh_ccb = ccb;
            sh_cprev = cprev;
            atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ccb = sh_ccb;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (f32_to_ord(v) == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
                if (cbin < ccb) {
                    const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
                    if (apos < BCAP) { a_val[apos] = v; a_id[apos] = int(col); }
                } else if (cbin == ccb) {
                    const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint an = min(atomic_load_explicit(&a_n, memory_order_relaxed), BCAP);
            const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
            sort_buf_desc(a_val, a_id, an);
            sort_ids_asc(b_id, bn);
            const float tie_v = ord_to_f32(tie_o);
            const uint need = (top_k > an) ? min(top_k - an, bn) : 0u;
            for (uint i = 0u; i < need; ++i) {
                a_val[an + i] = tie_v;
                a_id[an + i] = b_id[i];
            }
        }
    }

    if (tid == 0u) {
        float topk_mass = 0.0f;
        for (uint i = 0u; i < top_k; ++i) topk_mass += metal::exp(a_val[i] - rmax);
        const float p_lim_k = top_p * topk_mass;
        float cm = 0.0f;
        float cl = a_val[0];
        int cid = a_id[0];
        for (uint i = 0u; i < top_k; ++i) {
            if (i > 0u && min_p > 0.0f && a_val[i] < min_p_cut) break;
            cm += metal::exp(a_val[i] - rmax);
            cl = a_val[i];
            cid = a_id[i];
            if (has_p && cm >= p_lim_k) break;
        }
        emit_row(rmax, cl, cid, (cm > 0.0f) ? cm : 1.0f, false);
    }
    return;
}

// ─────────────────────────────────────────────────────────────────────────────
// Path B Phase 0 (when has_k && top_k > BCAP): exact top_k zoom for topk_mass
// ─────────────────────────────────────────────────────────────────────────────
if (has_k) {
    if (tid == 0u) {
        sh_ord_hi = ord_rmax;
        sh_ord_lo = 0u;
        sh_use_lin = 1u;
        sh_mode = 0u;
        sh_cb_first = 0u;
        sh_tie_ord = ord_rmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint zoom = 0u; zoom < 8u; ++zoom) {
        for (uint i = tid; i < NBINS; i += 256u) {
            atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint o_hi = sh_ord_hi;
        const uint o_lo = sh_ord_lo;
        const bool use_lin = (sh_use_lin != 0u);
        const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
        const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));

        uint loc_above = 0u;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            if (vo > o_hi) {
                ++loc_above;
            } else if (vo >= o_lo) {
                uint bin;
                if (use_lin) {
                    const float diff = rmax - v;
                    if (diff <= 0.0f) bin = 0u;
                    else if (diff >= SPAN) bin = NBINS - 1u;
                    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
                } else {
                    bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                }
                atomic_fetch_add_explicit(&bin_cnt[bin], 1u, memory_order_relaxed);
            }
        }
        loc_above = simd_sum(loc_above);
        if (lane == 0u) sg_cnt[sg] = loc_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint above_c = 0u;
            for (uint s = 0u; s < 8u; ++s) above_c += sg_cnt[s];

            uint cc = above_c;
            uint cb = NBINS - 1u;
            uint cb_cnt = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= top_k) {
                    cb = i;
                    cb_cnt = bc;
                    break;
                }
                cc += bc;
            }

            if (cb_cnt <= BCAP) {
                sh_cb_first = cb;
                sh_mode = 1u;
            } else if (use_lin) {
                if (cb == 0u) {
                    sh_tie_ord = ord_rmax;
                    sh_mode = 2u;
                } else if (cb == NBINS - 1u) {
                    const uint o_sp = f32_to_ord(rmax - SPAN);
                    const uint nh = min(o_hi, (o_sp <= 0xFFFFFFFDu) ? (o_sp + 2u) : o_sp);
                    if (o_lo >= nh) {
                        sh_tie_ord = nh;
                        sh_mode = 2u;
                    } else {
                        sh_ord_hi = nh;
                        sh_use_lin = 0u;
                    }
                } else {
                    const float hi_f = rmax - float(cb - 1u) / INV_STEP;
                    const float lo_f = (cb == NBINS - 2u) ? (rmax - SPAN) : (rmax - float(cb) / INV_STEP);
                    const uint o_hi_f = f32_to_ord(hi_f);
                    const uint o_lo_f = f32_to_ord(lo_f);
                    const uint nh = min(o_hi, (o_hi_f <= 0xFFFFFFFDu) ? (o_hi_f + 2u) : o_hi_f);
                    const uint nl = max(o_lo, (o_lo_f > 2u) ? (o_lo_f - 2u) : 0u);
                    if (nl >= nh) {
                        sh_tie_ord = nh;
                        sh_mode = 2u;
                    } else {
                        sh_ord_hi = nh;
                        sh_ord_lo = nl;
                        sh_use_lin = 0u;
                    }
                }
            } else {
                const ulong nh = ulong(o_hi) - ulong(cb) * step_u;
                const ulong cand_lo = ulong(o_hi) + 1ul;
                const ulong sub_lo = ulong(cb + 1u) * step_u;
                const ulong nl = (cand_lo > sub_lo) ? max(ulong(o_lo), cand_lo - sub_lo) : ulong(o_lo);
                if (nl >= nh || step_u == 1ul || zoom == 7u) {
                    sh_tie_ord = uint(nh);
                    sh_mode = 2u;
                } else {
                    sh_ord_hi = uint(nh);
                    sh_ord_lo = uint(nl);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_mode != 0u) break;
    }

    if (sh_mode == 1u) {
        if (tid == 0u) atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint o_hi = sh_ord_hi;
        const uint o_lo = sh_ord_lo;
        const bool use_lin = (sh_use_lin != 0u);
        const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
        const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));
        const uint cb = sh_cb_first;

        uint loc_above_c = 0u;
        float loc_above_m = 0.0f;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            if (vo > o_hi) {
                ++loc_above_c;
                loc_above_m += metal::exp(v - rmax);
            } else if (vo >= o_lo) {
                uint bin;
                if (use_lin) {
                    const float diff = rmax - v;
                    if (diff <= 0.0f) bin = 0u;
                    else if (diff >= SPAN) bin = NBINS - 1u;
                    else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
                } else {
                    bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
                }
                if (bin < cb) {
                    ++loc_above_c;
                    loc_above_m += metal::exp(v - rmax);
                } else if (bin == cb) {
                    const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
                }
            }
        }
        loc_above_c = simd_sum(loc_above_c);
        loc_above_m = simd_sum(loc_above_m);
        if (lane == 0u) { sg_cnt[sg] = loc_above_c; sg_mass[sg] = loc_above_m; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint ac = 0u;
            float am = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { ac += sg_cnt[s]; am += sg_mass[s]; }
            const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
            sort_buf_desc(b_val, b_id, bn);
            const uint need = (top_k > ac) ? min(top_k - ac, bn) : 0u;
            for (uint i = 0u; i < need; ++i) am += metal::exp(b_val[i] - rmax);
            sh_topk_mass = am;
            sh_cl = (need > 0u) ? b_val[need - 1u] : rmax;
            sh_cid = (need > 0u) ? b_id[need - 1u] : int(V);
            sh_cm = am;
        }
    } else {
        for (uint i = tid; i < NBINS; i += 256u) {
            atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tie_o = sh_tie_ord;
        uint loc_above_c = 0u;
        float loc_above_m = 0.0f;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            const uint vo = f32_to_ord(v);
            if (vo > tie_o) {
                ++loc_above_c;
                loc_above_m += metal::exp(v - rmax);
            } else if (vo == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
                atomic_fetch_add_explicit(&bin_cnt[cbin], 1u, memory_order_relaxed);
            }
        }
        loc_above_c = simd_sum(loc_above_c);
        loc_above_m = simd_sum(loc_above_m);
        if (lane == 0u) { sg_cnt[sg] = loc_above_c; sg_mass[sg] = loc_above_m; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint ac = 0u;
            float am = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { ac += sg_cnt[s]; am += sg_mass[s]; }
            sh_above_cnt = ac;
            sh_above_mass = am;
            const uint need = (top_k > ac) ? (top_k - ac) : 0u;
            uint cc = 0u;
            uint ccb = NBINS - 1u;
            uint cprev = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= need) { ccb = i; cprev = cc; break; }
                cc += bc;
            }
            sh_ccb = ccb;
            sh_cprev = cprev;
            atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ccb = sh_ccb;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (f32_to_ord(v) == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
                if (cbin == ccb) {
                    const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) b_id[bpos] = int(col);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
            sort_ids_asc(b_id, bn);
            const uint need = (top_k > sh_above_cnt) ? (top_k - sh_above_cnt) : 0u;
            const float tie_v = ord_to_f32(tie_o);
            const uint idx = (need > sh_cprev && (need - sh_cprev - 1u) < bn) ? (need - sh_cprev - 1u) : 0u;
            sh_cl = tie_v;
            sh_cid = (need > 0u && bn > 0u) ? b_id[idx] : int(V);
            sh_cm = sh_above_mass + float(need) * metal::exp(tie_v - rmax);
            sh_topk_mass = sh_cm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!has_p) {
        if (tid == 0u) {
            sh_need_minp = (min_p > 0.0f && sh_cl < min_p_cut) ? 1u : 0u;
            if (sh_need_minp == 0u) {
                emit_row(rmax, sh_cl, sh_cid, (sh_cm > 0.0f) ? sh_cm : 1.0f, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_need_minp != 0u) {
            float loc = 0.0f;
            for (uint col = tid; col < uint(V); col += 256u) {
                if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
                const float raw = float(src[col]);
                if (isnan(raw) || raw == QWEN4_MASKED) continue;
                const float v = unit_t ? raw : (raw / temp);
                if (v >= min_p_cut) loc += metal::exp(v - rmax);
            }
            loc = simd_sum(loc);
            if (lane == 0u) sg_mass[sg] = loc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float km = 0.0f;
                for (uint s = 0u; s < 8u; ++s) km += sg_mass[s];
                emit_row(rmax, min_p_cut, int(V), (km > 0.0f) ? km : 1.0f, false);
            }
        }
        return;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Path B Phase 1 (has_p, with optional has_k > BCAP): exact top_p + post-min_p
// ─────────────────────────────────────────────────────────────────────────────
const float p_lim_sum = has_k ? (top_p * sh_topk_mass) : (top_p * rsum);
const uint k_lim = has_k ? top_k : radm;
const float mscale = 536870912.0f / max(rsum, 1e-30f);

if (tid == 0u) {
    sh_ord_hi = ord_rmax;
    sh_ord_lo = 0u;
    sh_use_lin = 1u;
    sh_mode = 0u;
    sh_cb_first = 0u;
    sh_cb_last = 0u;
    sh_tie_ord = ord_rmax;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint zoom = 0u; zoom < 12u; ++zoom) {
    for (uint i = tid; i < NBINS; i += 256u) {
        atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_mass[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o_hi = sh_ord_hi;
    const uint o_lo = sh_ord_lo;
    const bool use_lin = (sh_use_lin != 0u);
    const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
    const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));
    const uint mid_ord = o_lo + uint((ulong(o_hi) - ulong(o_lo)) / 2ul);

    uint loc_above_c = 0u;
    float loc_above_m = 0.0f;
    uint loc_half_c = 0u;
    float loc_half_m = 0.0f;

    for (uint col = tid; col < uint(V); col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        const uint vo = f32_to_ord(v);
        if (vo > o_hi) {
            ++loc_above_c;
            loc_above_m += metal::exp(v - rmax);
        } else if (vo >= o_lo) {
            uint bin;
            if (use_lin) {
                const float diff = rmax - v;
                if (diff <= 0.0f) bin = 0u;
                else if (diff >= SPAN) bin = NBINS - 1u;
                else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
            } else {
                bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
            }
            const float w = metal::exp(v - rmax);
            atomic_fetch_add_explicit(&bin_cnt[bin], 1u, memory_order_relaxed);
            const uint mq = uint(w * mscale);
            if (mq > 0u) atomic_fetch_add_explicit(&bin_mass[bin], mq, memory_order_relaxed);
            if (!use_lin && vo >= mid_ord) {
                ++loc_half_c;
                loc_half_m += w;
            }
        }
    }

    loc_above_c = simd_sum(loc_above_c);
    loc_above_m = simd_sum(loc_above_m);
    loc_half_c = simd_sum(loc_half_c);
    loc_half_m = simd_sum(loc_half_m);
    if (lane == 0u) {
        sg_cnt[sg] = loc_above_c;
        sg_mass[sg] = loc_above_m;
        sg_hcnt[sg] = loc_half_c;
        sg_hmass[sg] = loc_half_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint above_c = 0u;
        float above_m = 0.0f;
        uint half_c = 0u;
        float half_m = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            above_c += sg_cnt[s];
            above_m += sg_mass[s];
            half_c += sg_hcnt[s];
            half_m += sg_hmass[s];
        }

        const float eps = 1e-6f * rsum;
        uint cc = above_c;
        float cm_lo = above_m;
        float cm_hi = above_m;
        uint cb_first = NBINS;
        uint cb_last = NBINS;
        uint last_ne = 0u;
        for (uint i = 0u; i < NBINS; ++i) {
            const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
            if (bc == 0u) continue;
            last_ne = i;
            const uint bm = atomic_load_explicit(&bin_mass[i], memory_order_relaxed);
            const float dm_lo = (float(bm) / 536870912.0f) * rsum;
            const float dm_hi = ((float(bm) + float(bc)) / 536870912.0f) * rsum;
            if (cb_first == NBINS && (cc + bc >= k_lim || cm_hi + dm_hi + eps >= p_lim_sum)) {
                cb_first = i;
            }
            if (cb_last == NBINS && (cc + bc >= k_lim || cm_lo + dm_lo - eps >= p_lim_sum)) {
                cb_last = i;
            }
            cc += bc;
            cm_lo += dm_lo;
            cm_hi += dm_hi;
        }
        if (cb_first == NBINS) { cb_first = last_ne; cb_last = last_ne; }
        if (cb_last == NBINS) cb_last = last_ne;
        if (cb_last < cb_first) cb_last = cb_first;

        uint span_cnt = 0u;
        for (uint i = cb_first; i <= cb_last; ++i) {
            span_cnt += atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
        }

        if (span_cnt <= BCAP) {
            sh_cb_first = cb_first;
            sh_cb_last = cb_last;
            sh_mode = 1u;
        } else if (use_lin) {
            if (cb_first == 0u && cb_last == 0u) {
                sh_tie_ord = ord_rmax;
                sh_mode = 2u;
            } else {
                uint nh = o_hi;
                if (cb_first == NBINS - 1u) {
                    const uint o_sp = f32_to_ord(rmax - SPAN);
                    nh = min(o_hi, (o_sp <= 0xFFFFFFFDu) ? (o_sp + 2u) : o_sp);
                } else if (cb_first > 0u) {
                    const uint o_hf = f32_to_ord(rmax - float(cb_first - 1u) / INV_STEP);
                    nh = min(o_hi, (o_hf <= 0xFFFFFFFDu) ? (o_hf + 2u) : o_hf);
                }
                uint nl = o_lo;
                if (cb_last < NBINS - 1u) {
                    const float lo_f = (cb_last == 0u) ? rmax : ((cb_last == NBINS - 2u) ? (rmax - SPAN) : (rmax - float(cb_last) / INV_STEP));
                    const uint o_lf = f32_to_ord(lo_f);
                    nl = max(o_lo, (o_lf > 2u) ? (o_lf - 2u) : 0u);
                }
                if (nl >= nh) {
                    sh_tie_ord = nh;
                    sh_mode = 2u;
                } else {
                    sh_ord_hi = nh;
                    sh_ord_lo = nl;
                    sh_use_lin = 0u;
                }
            }
        } else {
            const ulong nh_u = ulong(o_hi) - ulong(cb_first) * step_u;
            const ulong cand_lo = ulong(o_hi) + 1ul;
            const ulong sub_lo = ulong(cb_last + 1u) * step_u;
            const ulong nl_u = (cand_lo > sub_lo) ? max(ulong(o_lo), cand_lo - sub_lo) : ulong(o_lo);
            uint nh = uint(nh_u);
            uint nl = uint(nl_u);
            if (o_hi == o_lo || step_u == 1ul || zoom == 11u) {
                sh_tie_ord = nh;
                sh_mode = 2u;
            } else {
                if ((ulong(nh) - ulong(nl)) >= (ulong(o_hi) - ulong(o_lo))) {
                    if (above_c + half_c >= k_lim || above_m + half_m >= p_lim_sum) {
                        nl = mid_ord;
                        nh = o_hi;
                    } else {
                        nh = (mid_ord > o_lo) ? (mid_ord - 1u) : o_lo;
                        nl = o_lo;
                    }
                }
                if (nl >= nh) {
                    sh_tie_ord = nh;
                    sh_mode = 2u;
                } else {
                    sh_ord_hi = nh;
                    sh_ord_lo = nl;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sh_mode != 0u) break;
}

if (sh_mode == 1u) {
    if (tid == 0u) atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint o_hi = sh_ord_hi;
    const uint o_lo = sh_ord_lo;
    const bool use_lin = (sh_use_lin != 0u);
    const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
    const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));
    const uint cb0 = sh_cb_first;
    const uint cb1 = sh_cb_last;

    uint loc_above_c = 0u;
    float loc_above_m = 0.0f;
    float loc_min_above = INFINITY;

    for (uint col = tid; col < uint(V); col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        const uint vo = f32_to_ord(v);
        if (vo > o_hi) {
            ++loc_above_c;
            loc_above_m += metal::exp(v - rmax);
            loc_min_above = min(loc_min_above, v);
        } else if (vo >= o_lo) {
            uint bin;
            if (use_lin) {
                const float diff = rmax - v;
                if (diff <= 0.0f) bin = 0u;
                else if (diff >= SPAN) bin = NBINS - 1u;
                else bin = min(NBINS - 2u, 1u + uint(diff * INV_STEP));
            } else {
                bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
            }
            if (bin < cb0) {
                ++loc_above_c;
                loc_above_m += metal::exp(v - rmax);
                loc_min_above = min(loc_min_above, v);
            } else if (bin <= cb1) {
                const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
            }
        }
    }

    loc_above_c = simd_sum(loc_above_c);
    loc_above_m = simd_sum(loc_above_m);
    loc_min_above = simd_min(loc_min_above);
    if (lane == 0u) {
        sg_cnt[sg] = loc_above_c;
        sg_mass[sg] = loc_above_m;
        sg_min_v[sg] = loc_min_above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint ac = 0u;
        float am = 0.0f;
        float ma = INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            ac += sg_cnt[s];
            am += sg_mass[s];
            ma = min(ma, sg_min_v[s]);
        }
        const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
        if (bn == 0u || ac >= k_lim || (ac > 0u && am >= p_lim_sum)) {
            sh_cl = (ma < INFINITY) ? ma : rmax;
            sh_cid = int(V);
            sh_cm = am;
        } else {
            sort_buf_desc(b_val, b_id, bn);
            uint cc = ac;
            float cm = am;
            float cl = b_val[0];
            int cid = b_id[0];
            for (uint i = 0u; i < bn; ++i) {
                cm += metal::exp(b_val[i] - rmax);
                ++cc;
                cl = b_val[i];
                cid = b_id[i];
                if (cc >= k_lim || cm >= p_lim_sum) break;
            }
            sh_cl = cl;
            sh_cid = cid;
            sh_cm = cm;
        }
    }
} else {
    // EXACT_TIE on sh_tie_ord
    for (uint i = tid; i < NBINS; i += 256u) {
        atomic_store_explicit(&bin_cnt[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tie_o = sh_tie_ord;
    uint loc_above_c = 0u;
    float loc_above_m = 0.0f;
    float loc_min_above = INFINITY;
    uint loc_tie_c = 0u;
    for (uint col = tid; col < uint(V); col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        const uint vo = f32_to_ord(v);
        if (vo > tie_o) {
            ++loc_above_c;
            loc_above_m += metal::exp(v - rmax);
            loc_min_above = min(loc_min_above, v);
        } else if (vo == tie_o) {
            ++loc_tie_c;
            const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
            atomic_fetch_add_explicit(&bin_cnt[cbin], 1u, memory_order_relaxed);
        }
    }
    loc_above_c = simd_sum(loc_above_c);
    loc_above_m = simd_sum(loc_above_m);
    loc_min_above = simd_min(loc_min_above);
    loc_tie_c = simd_sum(loc_tie_c);
    if (lane == 0u) {
        sg_cnt[sg] = loc_above_c;
        sg_mass[sg] = loc_above_m;
        sg_min_v[sg] = loc_min_above;
        sg_hcnt[sg] = loc_tie_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint ac = 0u;
        float am = 0.0f;
        float ma = INFINITY;
        uint tc = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            ac += sg_cnt[s];
            am += sg_mass[s];
            ma = min(ma, sg_min_v[s]);
            tc += sg_hcnt[s];
        }
        sh_above_cnt = ac;
        sh_above_mass = am;
        sh_min_above = ma;

        const float tie_v = ord_to_f32(tie_o);
        const float w = metal::exp(tie_v - rmax);
        const uint need_k = (k_lim > ac) ? min(tc, k_lim - ac) : 0u;
        uint need_p = tc;
        if (am >= p_lim_sum && ac > 0u) {
            need_p = 0u;
        } else if (w > 0.0f && tc > 0u) {
            uint est = min(tc, max(1u, uint(max(0.0f, ceil((p_lim_sum - am) / w)))));
            while (est > 1u && (am + float(est - 1u) * w) >= p_lim_sum) --est;
            while (est < tc && (am + float(est) * w) < p_lim_sum) ++est;
            need_p = est;
        }
        const uint need = min(need_k, need_p);
        sh_tie_need = need;

        if (need > 0u) {
            uint cc = 0u;
            uint ccb = NBINS - 1u;
            uint cprev = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= need) { ccb = i; cprev = cc; break; }
                cc += bc;
            }
            sh_ccb = ccb;
            sh_cprev = cprev;
            atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh_tie_need > 0u) {
        const uint ccb = sh_ccb;
        for (uint col = tid; col < uint(V); col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (f32_to_ord(v) == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col) * ulong(NBINS)) / ulong(V)));
                if (cbin == ccb) {
                    const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) b_id[bpos] = int(col);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
            sort_ids_asc(b_id, bn);
            const float tie_v = ord_to_f32(tie_o);
            const uint idx = (sh_tie_need > sh_cprev && (sh_tie_need - sh_cprev - 1u) < bn) ? (sh_tie_need - sh_cprev - 1u) : 0u;
            sh_cl = tie_v;
            sh_cid = (bn > 0u) ? b_id[idx] : int(V);
            sh_cm = sh_above_mass + float(sh_tie_need) * metal::exp(tie_v - rmax);
        }
    } else if (tid == 0u) {
        sh_cl = (sh_min_above < INFINITY) ? sh_min_above : ord_to_f32(tie_o);
        sh_cid = int(V);
        sh_cm = sh_above_mass;
    }
}

threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    sh_need_minp = (min_p > 0.0f && sh_cl < min_p_cut) ? 1u : 0u;
    if (sh_need_minp == 0u) {
        emit_row(rmax, sh_cl, sh_cid, (sh_cm > 0.0f) ? sh_cm : 1.0f, false);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sh_need_minp != 0u) {
    float loc = 0.0f;
    for (uint col = tid; col < uint(V); col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        if (v >= min_p_cut) loc += metal::exp(v - rmax);
    }
    loc = simd_sum(loc);
    if (lane == 0u) sg_mass[sg] = loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float km = 0.0f;
        for (uint s = 0u; s < 8u; ++s) km += sg_mass[s];
        emit_row(rmax, min_p_cut, int(V), (km > 0.0f) ? km : 1.0f, false);
    }
}
