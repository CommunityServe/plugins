// copied_from: mlx-serve src/plugins/glm5_next/kernels/topk_expand.metal@c60de411 (MIT), with the DSA_VSEL edit of
// CommunityServe plugins/turboexl3_glm53f/src/dsa_verify.zig `topk_source` (the row from threadgroup y, its
// scores and tokens offset by it). Edits for Hy4's rule (exllamav3 `_indexer_groups`):
// - a row at q_pos selects among the complete groups before its own group (q_pos / KPOOL); the others, and the groups
//   past the scored `P`, rank as -inf (the option-off path's mask) and expand to -1;
// - the key is MLX's sort order (idx_topk_header.metal), so the SEL_K kept are those MLX's argpartition keeps (ties to
//   the lower group, -0.0 equal to 0.0);
// - the tail is the row's own group, KPOOL slots (its tokens up to q_pos, then -1), not GLM's KPOOL - 1 partial pool;
//   no padding columns (OUT_W = (SEL_K + 1) x KPOOL);
// - IDX_MASK: the same tokens also as a bool mask over the row's T keys;
// - IDX_CV (`Config.idx_s2`): each slot written as the served path's `maximum(idx, 0)` (an unused slot row 0) with its
//   flag `idx >= 0` in `valid`, the two launches after the top-k folded into its stores;
// - FAULT (tests only): 1 drops the own group, 2 lets every complete group (its own and later ones) be kept and read,
//   3 keeps -0.0 below 0.0, 4 takes the threshold's equals from the higher groups, 6 (IDX_CV) clamps an unused
//   slot to row 1.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid % 32;
const uint sg = tid / 32;
const uint vrow = threadgroup_position_in_grid.y;
const int q_pos = dims[0] + int(vrow);
const int P = dims[1];
const int T = dims[2];
// `auto`: MLX passes a small input (a few groups) in the constant address space
const auto scores_r = scores + size_t(vrow) * size_t(P);
device int* out_r = out + size_t(vrow) * size_t(OUT_W);
#ifdef IDX_CV
device bool* valid_r = valid + size_t(vrow) * size_t(OUT_W);
#define IDX_PUT(slot, v) { const int idx_put_v = (v); out_r[slot] = idx_put_v >= 0 ? idx_put_v : (FAULT == 6 ? 1 : 0); valid_r[slot] = idx_put_v >= 0; }
#else
#define IDX_PUT(slot, v) { out_r[slot] = (v); }
#endif
const int own = q_pos / KPOOL;
const int pv = FAULT == 2 ? P : metal::min(P, own);
const uint km = hy4f_idx_key<FAULT>(-INFINITY);
#ifdef IDX_MASK
device bool* mask_r = mask + size_t(vrow) * size_t(T);
for (int j = int(tid); j < T; j += 1024) mask_r[j] = false;
threadgroup_barrier(mem_flags::mem_device);
#endif
threadgroup atomic_uint hist[256];
threadgroup uint st[4];
threadgroup uint part_g[32];
threadgroup uint part_e[32];
if (tid == 0) { st[0] = 0u; st[1] = 0u; st[2] = uint(SEL_K); st[3] = 0u; }
for (int pass = 0; pass < 4; ++pass) {
    const uint shift = uint(24 - 8 * pass);
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = st[0];
    const uint pmask = st[1];
    for (int i = int(tid); i < pv; i += 1024) {
        const uint k = hy4f_idx_key<FAULT>(scores_r[i]);
        if ((k & pmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
    }
    // the groups the row cannot select, each -inf, at once
    if (tid == 0 && pv < P && (km & pmask) == prefix) atomic_fetch_add_explicit(&hist[(km >> shift) & 255u], uint(P - pv), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint need = st[2];
        uint cum = 0u;
        int bin = 255;
        for (; bin > 0; --bin) {
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (cum + c >= need) break;
            cum += c;
        }
        st[2] = need - cum;
        st[0] = prefix | (uint(bin) << shift);
        st[1] = pmask | (255u << shift);
        // after the last pass: how many keys equal the threshold
        st[3] = atomic_load_explicit(&hist[bin], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
const uint thr = st[0];
const uint need = st[2];
const uint eqn = st[3];
const int seg = (P + 1023) / 1024;
const int s0 = int(tid) * seg;
const int s1 = metal::min(s0 + seg, P);
uint g = 0u, e = 0u;
for (int i = s0; i < s1; ++i) {
    const uint k = i < pv ? hy4f_idx_key<FAULT>(scores_r[i]) : km;
    g += k > thr ? 1u : 0u;
    e += k == thr ? 1u : 0u;
}
const uint pg = simd_prefix_exclusive_sum(g);
const uint pe = simd_prefix_exclusive_sum(e);
if (lane == 31) { part_g[sg] = pg + g; part_e[sg] = pe + e; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const uint a = part_g[lane];
    const uint c = part_e[lane];
    part_g[lane] = simd_prefix_exclusive_sum(a);
    part_e[lane] = simd_prefix_exclusive_sum(c);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// the threshold's equals kept: the first `need` in group order (FAULT 4: the last `need`)
const uint skip = FAULT == 4 ? eqn - need : 0u;
uint er = part_e[sg] + pe;
uint pos = part_g[sg] + pg + (er > skip ? metal::min(er - skip, need) : 0u);
for (int i = s0; i < s1; ++i) {
    const uint k = i < pv ? hy4f_idx_key<FAULT>(scores_r[i]) : km;
    bool take = k > thr;
    if (k == thr) { take = er >= skip && er < skip + need; ++er; }
    if (take) {
        const bool valid = i < pv;
        for (int c = 0; c < KPOOL; ++c) {
            IDX_PUT(int(pos) * KPOOL + c, valid ? i * KPOOL + c : -1);
#ifdef IDX_MASK
            if (valid) mask_r[i * KPOOL + c] = true;
#endif
        }
        ++pos;
    }
}
// the row's own group: its tokens up to the row's position
if (tid < uint(KPOOL)) {
    const int tok = own * KPOOL + int(tid);
    const bool ok = FAULT != 1 && tok <= q_pos;
    IDX_PUT(SEL_K * KPOOL + int(tid), ok ? tok : -1);
#ifdef IDX_MASK
    if (ok) mask_r[tok] = true;
#endif
}
#undef IDX_PUT
