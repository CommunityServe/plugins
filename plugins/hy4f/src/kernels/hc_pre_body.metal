// One dispatch between two sublayers, R rows on the grid's y: NT threadgroups each take a K-slice of every mix and of
// the sum of squares; the last to arrive on its row's counter word reduces them, makes Hy4's gates, collapses the
// streams with pre and applies the sublayer's input RMSNorm (weight `nw`), writing `normed` in O. eps: [hc rms eps,
// norm eps, hc_eps, hc_magnitude]. A site (MIX = 2 HC) also writes post (the last HC mixes); HY4_HC_HEAD (hc_head,
// MIX = HC) writes none.
// copied_from: mlx-serve src/plugins/glm5_next/kernels/hc_pre_body.metal@c60de411; edits: MIX a template argument;
// Hy4's gates (no Sinkhorn comb, post = hc_magnitude * sigmoid + hc_eps, MLX's sigmoid) instead of `msv_hc_gates1`;
// the collapse kept in f32 and the norm weight read as f32, `normed` rounded once to O; the four eps from `eps`.
constexpr int K = HC * D;
constexpr int SL = K / NT;
const uint g = threadgroup_position_in_grid.x;
const uint row = threadgroup_position_in_grid.y;
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid % 32;
const uint sg = tid / 32;
float acc[MIX + 1];
for (int r = 0; r <= MIX; ++r) acc[r] = 0.0f;
for (int k = int(g) * SL + int(tid); k < int(g + 1) * SL; k += TPG) {
    const float hv = HVAL(k);
    STORE_H(k, hv);
    acc[MIX] = fma(hv, hv, acc[MIX]);
    for (int r = 0; r < MIX; ++r) acc[r] = fma(hv, fn[r * K + k], acc[r]);
}
constexpr int NSG = TPG / 32;
threadgroup float red[NSG][MIX + 1];
threadgroup float tot[MIX + 1];
threadgroup bool last;
for (int r = 0; r <= MIX; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) red[sg][r] = v;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// Partials cross threadgroups through L2: plain loads can hit another core's stale L1.
if (tid <= uint(MIX)) {
    float t = 0.0f;
    for (int q = 0; q < NSG; ++q) t += red[q][tid];
    atomic_store_explicit((device atomic_float*)parts + (row * NT + g) * (MIX + 1) + tid, t, memory_order_relaxed);
}
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup_barrier(mem_flags::mem_device);
if (tid == 0) {
    const uint old = atomic_fetch_add_explicit((device atomic_uint*)counter + row, 1u, memory_order_relaxed);
    last = ((old + 1u) % uint(NT)) == 0u;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!last) return;
atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
threadgroup float all[NT * (MIX + 1)];
for (uint q = tid; q < uint(NT * (MIX + 1)); q += TPG) all[q] = atomic_load_explicit((device atomic_float*)parts + row * NT * (MIX + 1) + q, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid <= uint(MIX)) {
    float t = 0.0f;
    for (int q = 0; q < NT; ++q) t += all[q * (MIX + 1) + tid];
    tot[tid] = t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(tot[MIX] / float(K) + eps[0]);
float p[HC];
for (int j = 0; j < HC; ++j) p[j] = hy4_sigmoid(tot[j] * inv * scale[0] + base[j]) + eps[2];
constexpr int D4 = D / 4;
constexpr int CPT = (D4 + TPG - 1) / TPG;
float4 cf[CPT];
float s2 = 0.0f;
for (int u = 0; u < CPT; ++u) {
    cf[u] = 0.0f;
    const int d4 = u * TPG + int(tid);
    if (d4 < D4) {
        const int d = 4 * d4;
        float4 xs[HC];
        for (int j = 0; j < HC; ++j) xs[j] = TAIL4(j * D + d);
        cf[u] = fma(float4(p[0]), xs[0], fma(float4(p[1]), xs[1], fma(float4(p[2]), xs[2], float4(p[3]) * xs[3])));
        s2 += dot(cf[u], cf[u]);
    }
}
s2 = simd_sum(s2);
threadgroup float red2[NSG];
if (lane == 0) red2[sg] = s2;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    const float t = simd_sum(lane < uint(NSG) ? red2[lane] : 0.0f);
    if (lane == 0) red2[0] = t;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv2 = metal::precise::rsqrt(red2[0] / float(D) + eps[1]);
for (int u = 0; u < CPT; ++u) {
    const int d4 = u * TPG + int(tid);
    if (d4 < D4) {
        const int d = 4 * d4;
        const float4 w = float4(float(nw[d]), float(nw[d + 1]), float(nw[d + 2]), float(nw[d + 3]));
        ((device vec<O, 4>*)(normed + row * D))[d4] = vec<O, 4>(w * (cf[u] * inv2));
    }
}
#ifndef HY4_HC_HEAD
if (tid < uint(HC)) {
    const int o = MIX - HC + int(tid);
    post[row * HC + tid] = eps[3] * hy4_sigmoid(tot[o] * inv * scale[1] + base[o]) + eps[2];
}
#endif
