// The one-pass hyper-connections (`Model.hc_onepass`): a site's whole hyper-connection in one dispatch, for a tile
// of up to 8 rows a threadgroup (`R` rows when R < 8: a verify or decode window, one threadgroup), SG simdgroups:
// 1. the stream: HY4_ONEPASS_DEFER rebuilds it from the previous sublayer's pending expand (`hy4_hc_hval`, expand.metal's
//    fma) and writes it (`h`, the next site's residual); else it is the input `x`. Its mixes and sum of squares as
//    mixes.metal makes them (the same simdgroup-matrix tiles, K-slices and reductions), the RMS scale applied;
// 2. per row: Hy4's gates as collapse.metal makes them (`post` written), the pre-weighted collapse in collapse.metal's
//    fma order, the sublayer's input RMSNorm in MLX's rms_single_row order (N_READS 4: lane l of virtual simdgroup v
//    holds the 4 columns at 4 (32 v + l), simd_sum, the simdgroups' sums simd_summed, precise rsqrt) and its
//    `w * (x * inv)`, rounded once to O.
// eps: [hc rms eps, norm eps, hc_eps, hc_magnitude]; params: the rows. The stream crosses phases through device memory
// this threadgroup wrote (a device barrier), from L2.
// copied_from: this plugin's kernels/mixes.metal, collapse.metal, expand.metal (hc_header.metal `hy4_hc_hval`) and
// MLX's rms_norm.metal `rms_single_row` (mlx@c69303b0); edits: one dispatch, the mixes kept in threadgroup memory, R
// rows a tile.
const uint tg = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;
constexpr int K = HC * D;
constexpr int KS = K / SG;
constexpr int D4 = D / 4;
constexpr int NV = (D4 + 31) / 32;
const int rows = params;
const short qid = short(lane / 4);
const short mr = (qid & 4) + short((lane / 2) % 4);
const short mc = (qid & 2) * 2 + short(lane % 2) * 2;
const int r = int(tg) * 8 + mr;
const bool rv = mr < R && r < rows;
const size_t rs = (size_t)(rv ? r : 0);
#ifdef HY4_ONEPASS_DEFER
const auto yrow = y + rs * D;
const auto prow = post_in + rs * HC;
const auto hrow = h_in + rs * K;
device float* orow = h + rs * K;
#else
const auto xrow = x + rs * K;
#endif
simdgroup_matrix<float, 8, 8> a, b;
simdgroup_matrix<float, 8, 8> c[MIX / 8];
for (int t = 0; t < MIX / 8; ++t) c[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float ss = 0.0f;
for (int k0 = int(sg) * KS; k0 < int(sg + 1) * KS; k0 += 8) {
    float2 av = float2(0.0f);
    if (rv) {
#ifdef HY4_ONEPASS_DEFER
        av = float2(hy4_hc_hval<float, HC, D, COMB>(k0 + mc, yrow, prow, hrow), hy4_hc_hval<float, HC, D, COMB>(k0 + mc + 1, yrow, prow, hrow));
        orow[k0 + mc] = av.x;
        orow[k0 + mc + 1] = av.y;
#else
        av = float2(float(xrow[k0 + mc]), float(xrow[k0 + mc + 1]));
#endif
    }
    ss = fma(av.x, av.x, fma(av.y, av.y, ss));
    reinterpret_cast<thread float2&>(a.thread_elements()) = av;
    const device float* wcol = fn + (size_t)mc * K + k0 + mr;
    for (int t = 0; t < MIX / 8; ++t) {
        reinterpret_cast<thread float2&>(b.thread_elements()) = float2(wcol[t * 8 * K], wcol[(t * 8 + 1) * K]);
        simdgroup_multiply_accumulate(c[t], a, b, c[t]);
    }
}
threadgroup float part[SG][8][MIX];
threadgroup float ssp[SG][32];
threadgroup float rowss[8];
threadgroup float tmix[8][MIX];
for (int t = 0; t < MIX / 8; ++t) {
    const float2 cv = reinterpret_cast<thread float2&>(c[t].thread_elements());
    part[sg][mr][t * 8 + mc] = cv.x;
    part[sg][mr][t * 8 + mc + 1] = cv.y;
}
ssp[sg][lane] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8) {
    float acc = 0.0f;
    for (uint g = 0; g < SG; ++g)
        for (uint l = 0; l < 32; ++l) {
            const short q = short(l / 4);
            if ((q & 4) + short((l / 2) % 4) == short(tid)) acc += ssp[g][l];
        }
    rowss[tid] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8 * MIX) {
    const int row = int(tid) / MIX;
    const int col = int(tid) % MIX;
    float acc = 0.0f;
    for (uint g = 0; g < SG; ++g) acc += part[g][row][col];
    tmix[row][col] = acc * metal::precise::rsqrt(rowss[row] / float(K) + eps[0]);
}
// the stream this threadgroup wrote, and the mixes, visible to every thread
threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

threadgroup float pre_shared[HC];
threadgroup float local_sums[32];
threadgroup float local_inv[1];
using O4 = vec<O, 4>;
for (int j = 0; j < R; ++j) {
    const int gr = int(tg) * 8 + j;
    if (gr >= rows) break;
    if (tid < uint(HC)) {
        const threadgroup float* mx = tmix[j];
        pre_shared[tid] = hy4_sigmoid(mx[tid] * scale[0] + base[tid]) + eps[2];
        const int o = MIX - HC + int(tid);
        post[gr * HC + tid] = eps[3] * hy4_sigmoid(mx[o] * scale[1] + base[o]) + eps[2];
    }
    if (tid < 32) local_sums[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float p0 = pre_shared[0];
    const float p1 = pre_shared[1];
    const float p2 = pre_shared[2];
    const float p3 = pre_shared[3];
#ifdef HY4_ONEPASS_DEFER
    const device float* srow = h + (size_t)gr * K;
#else
    const auto srow = x + (size_t)gr * K;
#endif
    float4 yv[(NV + SG - 1) / SG];
    for (int vi = 0; vi * SG + int(sg) < NV; ++vi) {
        const int v = (vi * SG + int(sg)) * 32 + int(lane);
        float acc = 0;
        float4 res = float4(0.0f);
        if (v < D4) {
            const float4 x0 = float4(*(const device float4*)(srow + 0 * D + 4 * v));
            const float4 x1 = float4(*(const device float4*)(srow + 1 * D + 4 * v));
            const float4 x2 = float4(*(const device float4*)(srow + 2 * D + 4 * v));
            const float4 x3 = float4(*(const device float4*)(srow + 3 * D + 4 * v));
            res = fma(float4(p0), x0, fma(float4(p1), x1, fma(float4(p2), x2, float4(p3) * x3)));
        }
        for (int i = 0; i < 4; i++) {
            acc += res[i] * res[i];
        }
        yv[vi] = res;
        acc = simd_sum(acc);
        if (lane == 0) local_sums[vi * SG + int(sg)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float acc = simd_sum(local_sums[lane]);
        if (lane == 0) local_inv[0] = metal::precise::rsqrt(acc / D + eps[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = local_inv[0];
    device O* orow_n = normed + (size_t)gr * D;
    for (int vi = 0; vi * SG + int(sg) < NV; ++vi) {
        const int v = (vi * SG + int(sg)) * 32 + int(lane);
        if (v < D4) {
            const float4 wv = *(const device float4*)(nw + 4 * v);
            float4 o;
            for (int i = 0; i < 4; i++) o[i] = wv[i] * static_cast<float>(yv[vi][i] * inv);
            *(device O4*)(orow_n + 4 * v) = O4(o);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
