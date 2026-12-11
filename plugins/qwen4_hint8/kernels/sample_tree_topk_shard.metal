// Qwen4 HINT8: 80-core sharded top-K (top_k <= 64) selection per verify row over [B * W, STRIDE] logits.
// grid (SHARDS * 256, B * W, 1), threadgroup (256, 1, 1).
// LPARAMS [B, 4] f32 = { temp, float(top_k), top_p, min_p }.
// SHARD_VALS [B * W, SHARDS, K_CAP] f32, SHARD_IDS [B * W, SHARDS, K_CAP] i32.
#define QWEN4_MASKED (-INFINITY)

const uint row = threadgroup_position_in_grid.y;
const uint shard = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint b = row / uint(W);
const float temp = LPARAMS[b * 4u + 0u];
const uint top_k = uint(LPARAMS[b * 4u + 1u]);
const bool sampled = temp > 0.0f;
const bool unit_t = (!sampled || temp == 1.0f);
const uint k_lim = (!sampled || top_k == 1u) ? 1u : min(max(top_k, 1u), uint(K_CAP));

const uint chunk = (uint(V) + uint(SHARDS) - 1u) / uint(SHARDS);
const uint lo = shard * chunk;
const uint hi = min(uint(V), lo + chunk);
const device T* src = LOGITS + size_t(row) * size_t(STRIDE);
const size_t out_base = (size_t(row) * size_t(SHARDS) + size_t(shard)) * size_t(K_CAP);

// Pass 1: exact shard max, min, argmax, and valid count.
float mx = QWEN4_MASKED;
float mn = INFINITY;
int best_id = int(V);
uint adm = 0u;

for (uint col = lo + tid; col < hi; col += 256u) {
    if constexpr (MASK != 0) {
        if (SUPPRESS[col]) continue;
    }
    const float raw = float(src[col]);
    if (isnan(raw) || raw == QWEN4_MASKED) continue;
    const float v = unit_t ? raw : (raw / temp);
    if (isnan(v) || v == QWEN4_MASKED) continue;
    ++adm;
    if (v > mx || (v == mx && int(col) < best_id)) {
        mx = v;
        best_id = int(col);
    }
    if (v < mn) mn = v;
}

float lmx = mx;
int lbi = best_id;
for (uint off = 16u; off > 0u; off >>= 1) {
    const float om = simd_shuffle_xor(lmx, off);
    const int oi = simd_shuffle_xor(lbi, off);
    if (om > lmx || (om == lmx && oi < lbi)) { lmx = om; lbi = oi; }
}
const float lmn = simd_min(mn);
const uint ladm = simd_sum(adm);

threadgroup float tg_mx[8];
threadgroup float tg_mn[8];
threadgroup int tg_id[8];
threadgroup uint tg_adm[8];
if (lane == 0u) {
    tg_mx[sg] = lmx;
    tg_mn[sg] = lmn;
    tg_id[sg] = lbi;
    tg_adm[sg] = ladm;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float sh_mx;
threadgroup float sh_mn;
threadgroup int sh_id;
threadgroup uint sh_adm;
if (tid == 0u) {
    float gmx = QWEN4_MASKED;
    float gmn = INFINITY;
    int gid = int(V);
    uint gadm = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        gadm += tg_adm[s];
        if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
            gmx = tg_mx[s];
            gid = tg_id[s];
        }
        if (tg_mn[s] < gmn) gmn = tg_mn[s];
    }
    sh_mx = gmx;
    sh_mn = gmn;
    sh_id = gid;
    sh_adm = gadm;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float smx = sh_mx;
const float smin = sh_mn;
const int sbi = sh_id;
const uint sadm = sh_adm;

if (sadm == 0u || isnan(smx) || smx <= -1e30f) {
    for (uint i = tid; i < uint(K_CAP); i += 256u) {
        SHARD_VALS[out_base + i] = QWEN4_MASKED;
        SHARD_IDS[out_base + i] = -1;
    }
    return;
}

if (k_lim == 1u) {
    for (uint i = tid; i < uint(K_CAP); i += 256u) {
        SHARD_VALS[out_base + i] = (i == 0u) ? smx : QWEN4_MASKED;
        SHARD_IDS[out_base + i] = (i == 0u) ? sbi : -1;
    }
    return;
}

constexpr uint NBINS = 64u;
constexpr uint BCAP = 256u;
constexpr uint ACAP = 64u;
constexpr float SPAN = 20.0f;
constexpr float INV_STEP = float(NBINS - 1u) / SPAN;

threadgroup atomic_uint bin_cnt[NBINS];
threadgroup float a_val[ACAP];
threadgroup int a_id[ACAP];
threadgroup atomic_uint a_n;
threadgroup float b_val[BCAP];
threadgroup int b_id[BCAP];
threadgroup atomic_uint b_n;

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

// Fast path when shard has <= BCAP valid items: collect & sort directly.
if (sadm <= BCAP) {
    if (tid == 0u) atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = lo + tid; col < hi; col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        if (isnan(v) || v == QWEN4_MASKED) continue;
        const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
        if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
        sort_buf_desc(b_val, b_id, bn);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_n = min(k_lim, sadm);
    for (uint i = tid; i < uint(K_CAP); i += 256u) {
        SHARD_VALS[out_base + i] = (i < out_n) ? b_val[i] : QWEN4_MASKED;
        SHARD_IDS[out_base + i] = (i < out_n) ? b_id[i] : -1;
    }
    return;
}

auto f32_to_ord = [](float x) -> uint {
    if (x == 0.0f) x = 0.0f;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
};

auto ord_to_f32 = [](uint o) -> float {
    uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : (~o);
    return as_type<float>(u);
};

const uint ord_rmax = f32_to_ord(smx);
const uint ord_rmin = f32_to_ord(smin);

threadgroup uint sh_ord_hi;
threadgroup uint sh_ord_lo;
threadgroup uint sh_use_lin;
threadgroup uint sh_mode; // 0=zoom, 1=collect, 2=exact_tie
threadgroup uint sh_cb;
threadgroup uint sh_tie_ord;
threadgroup uint sh_ccb;
threadgroup uint sh_col_lo;
threadgroup uint sh_col_hi;
threadgroup uint sh_col_done;
threadgroup uint sh_out_cnt;
threadgroup uint sg_cnt[8];

if (tid == 0u) {
    sh_ord_hi = ord_rmax;
    sh_ord_lo = ord_rmin;
    sh_use_lin = 1u;
    sh_mode = (ord_rmin >= ord_rmax) ? 2u : 0u;
    sh_cb = 0u;
    sh_tie_ord = ord_rmax;
    sh_out_cnt = k_lim;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sh_mode == 0u) {
    for (uint zoom = 0u; zoom < 8u; ++zoom) {
        if (tid < NBINS) {
            atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint o_hi = sh_ord_hi;
        const uint o_lo = sh_ord_lo;
        const bool use_lin = (sh_use_lin != 0u);
        const ulong span_u = ulong(o_hi) - ulong(o_lo) + 1ul;
        const ulong step_u = use_lin ? 1ul : ((span_u + ulong(NBINS) - 1ul) / ulong(NBINS));

        uint loc_above = 0u;
        for (uint col = lo + tid; col < hi; col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (isnan(v) || v == QWEN4_MASKED) continue;
            const uint vo = f32_to_ord(v);
            if (vo > o_hi) {
                ++loc_above;
            } else if (vo >= o_lo) {
                uint bin;
                if (use_lin) {
                    const float diff = smx - v;
                    if (diff <= 0.0f) bin = 0u;
                    else if (diff >= SPAN) bin = NBINS - 1u;
                    else bin = min(NBINS - 2u, uint(diff * INV_STEP));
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

            if (above_c >= k_lim) {
                sh_tie_ord = o_hi;
                sh_mode = 2u;
            } else {
                uint cc = above_c;
                uint cb = NBINS - 1u;
                uint cb_cnt = 0u;
                for (uint i = 0u; i < NBINS; ++i) {
                    const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                    if (bc > 0u && cc + bc >= k_lim) {
                        cb = i;
                        cb_cnt = bc;
                        break;
                    }
                    cc += bc;
                }

                if (cb_cnt <= BCAP) {
                    sh_cb = cb;
                    sh_mode = 1u;
                } else if (use_lin) {
                    if (cb == 0u) {
                        const float lo_f = smx - 1.0f / INV_STEP;
                        const uint o_lf = f32_to_ord(lo_f);
                        const uint nl = max(o_lo, (o_lf > 16u) ? (o_lf - 16u) : 0u);
                        if (nl >= o_hi) {
                            sh_tie_ord = o_hi;
                            sh_mode = 2u;
                        } else {
                            sh_ord_hi = o_hi;
                            sh_ord_lo = nl;
                            sh_use_lin = 0u;
                        }
                    } else if (cb == NBINS - 1u) {
                        const uint o_sp = f32_to_ord(smx - SPAN);
                        const uint nh = min(o_hi, (o_sp <= 0xFFFFFFEFu) ? (o_sp + 16u) : o_sp);
                        if (o_lo >= nh) {
                            sh_tie_ord = nh;
                            sh_mode = 2u;
                        } else {
                            sh_ord_hi = nh;
                            sh_ord_lo = o_lo;
                            sh_use_lin = 0u;
                        }
                    } else {
                        const float hi_f = smx - float(cb) / INV_STEP;
                        const float lo_f = (cb == NBINS - 2u) ? (smx - SPAN) : (smx - float(cb + 1u) / INV_STEP);
                        const uint o_hi_f = f32_to_ord(hi_f);
                        const uint o_lo_f = f32_to_ord(lo_f);
                        const uint nh = min(o_hi, (o_hi_f <= 0xFFFFFFEFu) ? (o_hi_f + 16u) : o_hi_f);
                        const uint nl = max(o_lo, (o_lo_f > 16u) ? (o_lo_f - 16u) : 0u);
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_mode != 0u) break;
    }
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
    const uint cb = sh_cb;

    for (uint col = lo + tid; col < hi; col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        if (isnan(v) || v == QWEN4_MASKED) continue;
        const uint vo = f32_to_ord(v);
        bool in_a = false;
        bool in_b = false;
        if (vo > o_hi) {
            in_a = true;
        } else if (vo >= o_lo) {
            uint bin;
            if (use_lin) {
                const float diff = smx - v;
                if (diff <= 0.0f) bin = 0u;
                else if (diff >= SPAN) bin = NBINS - 1u;
                else bin = min(NBINS - 2u, uint(diff * INV_STEP));
            } else {
                bin = uint((ulong(o_hi) - ulong(vo)) / step_u);
            }
            if (bin < cb) in_a = true;
            else if (bin == cb) in_b = true;
        }
        if (in_a) {
            const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
            if (apos < ACAP) { a_val[apos] = v; a_id[apos] = int(col); }
        } else if (in_b) {
            const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
            if (bpos < BCAP) { b_val[bpos] = v; b_id[bpos] = int(col); }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint an = min(atomic_load_explicit(&a_n, memory_order_relaxed), ACAP);
        const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
        sort_buf_desc(a_val, a_id, an);
        sort_buf_desc(b_val, b_id, bn);
        const uint need = (k_lim > an) ? min(k_lim - an, bn) : 0u;
        for (uint i = 0u; i < need; ++i) {
            a_val[an + i] = b_val[i];
            a_id[an + i] = b_id[i];
        }
        sh_out_cnt = min(k_lim, an + need);
    }
} else {
    // Exact tie fallback: collect vo > tie_o, then pick smallest cols at vo == tie_o.
    if (tid == 0u) {
        atomic_store_explicit(&a_n, 0u, memory_order_relaxed);
        sh_col_lo = lo;
        sh_col_hi = hi;
        sh_col_done = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tie_o = sh_tie_ord;
    for (uint col = lo + tid; col < hi; col += 256u) {
        if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
        const float raw = float(src[col]);
        if (isnan(raw) || raw == QWEN4_MASKED) continue;
        const float v = unit_t ? raw : (raw / temp);
        if (isnan(v) || v == QWEN4_MASKED) continue;
        if (f32_to_ord(v) > tie_o) {
            const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
            if (apos < ACAP) { a_val[apos] = v; a_id[apos] = int(col); }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint cz = 0u; cz < 3u; ++cz) {
        if (tid < NBINS) {
            atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint clo = sh_col_lo;
        const uint chi = sh_col_hi;
        const uint cspan = max(1u, chi - clo);
        const uint an_cur = min(atomic_load_explicit(&a_n, memory_order_relaxed), ACAP);
        const uint need = (k_lim > an_cur) ? (k_lim - an_cur) : 0u;
        if (need == 0u) {
            if (tid == 0u) sh_col_done = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            break;
        }

        for (uint col = clo + tid; col < chi; col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (isnan(v) || v == QWEN4_MASKED) continue;
            if (f32_to_ord(v) == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col - clo) * ulong(NBINS)) / ulong(cspan)));
                atomic_fetch_add_explicit(&bin_cnt[cbin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint cc = 0u;
            uint ccb = NBINS - 1u;
            uint ccb_cnt = 0u;
            for (uint i = 0u; i < NBINS; ++i) {
                const uint bc = atomic_load_explicit(&bin_cnt[i], memory_order_relaxed);
                if (bc > 0u && cc + bc >= need) {
                    ccb = i;
                    ccb_cnt = bc;
                    break;
                }
                cc += bc;
            }
            sh_ccb = ccb;
            if (ccb_cnt <= BCAP || cspan <= NBINS || cz == 2u) {
                sh_col_done = 1u;
            } else {
                const uint nlo = clo + uint((ulong(ccb) * ulong(cspan)) / ulong(NBINS));
                const uint nhi = min(chi, clo + uint(((ulong(ccb + 1u) * ulong(cspan)) + ulong(NBINS - 1u)) / ulong(NBINS)));
                sh_col_lo = nlo;
                sh_col_hi = max(nlo + 1u, nhi);
            }
            atomic_store_explicit(&b_n, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint ccb = sh_ccb;
        const bool collect_b = (sh_col_done != 0u);
        for (uint col = clo + tid; col < chi; col += 256u) {
            if constexpr (MASK != 0) if (SUPPRESS[col]) continue;
            const float raw = float(src[col]);
            if (isnan(raw) || raw == QWEN4_MASKED) continue;
            const float v = unit_t ? raw : (raw / temp);
            if (isnan(v) || v == QWEN4_MASKED) continue;
            if (f32_to_ord(v) == tie_o) {
                const uint cbin = min(NBINS - 1u, uint((ulong(col - clo) * ulong(NBINS)) / ulong(cspan)));
                if (cbin < ccb) {
                    const uint apos = atomic_fetch_add_explicit(&a_n, 1u, memory_order_relaxed);
                    if (apos < ACAP) { a_val[apos] = v; a_id[apos] = int(col); }
                } else if (collect_b && cbin == ccb) {
                    const uint bpos = atomic_fetch_add_explicit(&b_n, 1u, memory_order_relaxed);
                    if (bpos < BCAP) b_id[bpos] = int(col);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (collect_b) break;
    }

    if (tid == 0u) {
        const uint an = min(atomic_load_explicit(&a_n, memory_order_relaxed), ACAP);
        const uint bn = min(atomic_load_explicit(&b_n, memory_order_relaxed), BCAP);
        sort_buf_desc(a_val, a_id, an);
        sort_ids_asc(b_id, bn);
        const float tie_v = ord_to_f32(tie_o);
        const uint need = (k_lim > an) ? min(k_lim - an, bn) : 0u;
        for (uint i = 0u; i < need; ++i) {
            a_val[an + i] = tie_v;
            a_id[an + i] = b_id[i];
        }
        sh_out_cnt = min(k_lim, an + need);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint out_n = sh_out_cnt;
for (uint i = tid; i < uint(K_CAP); i += 256u) {
    SHARD_VALS[out_base + i] = (i < out_n) ? a_val[i] : QWEN4_MASKED;
    SHARD_IDS[out_base + i] = (i < out_n) ? a_id[i] : -1;
}
