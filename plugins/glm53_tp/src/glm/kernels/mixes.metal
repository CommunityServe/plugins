// copied_from: mlx-serve src/plugins/glm5_next/kernels/mixes.metal at b41c29277 (trimmed).
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;
constexpr int K = HC * D;
constexpr int MIX = (2 + HC) * HC;
constexpr int KS = K / SG;
const int rows = params;
const short qid = short(lane / 4);
const short mr = (qid & 4) + short((lane / 2) % 4);
const short mc = (qid & 2) * 2 + short(lane % 2) * 2;
threadgroup float part[SG][8][MIX];
threadgroup float ssp[SG][32];
threadgroup float rowss[8];
const uint tg = threadgroup_position_in_grid.x;
const int r = int(tg) * 8 + mr;
const bool rv = r < rows;
#ifdef GLM5_EXPAND
const size_t rr = rv ? r : 0;
const int stm = int(sg) * KS / D;
const device T* rrow = res + rr * K;
const device X* brow = x + rr * D;
const float pr = post[rr * HC + stm];
float cw[HC];
for (int j = 0; j < HC; ++j) cw[j] = comb[(rr * HC + j) * HC + stm];
#else
const device T* xrow = stream + (size_t)(rv ? r : 0) * K;
#endif
simdgroup_matrix<float, 8, 8> a, b;
simdgroup_matrix<float, 8, 8> c[MIX / 8];
for (int t = 0; t < MIX / 8; ++t) c[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float ss = 0.0f;
for (int k0 = int(sg) * KS; k0 < int(sg + 1) * KS; k0 += 8) {
#ifdef GLM5_EXPAND
    const int d = k0 - stm * D + mc;
    float2 e = 0.0f;
    #pragma unroll
    for (int j = 0; j < HC; ++j)
        e = fma(float2(cw[j]), float2(*(const device vec<T, 2>*)(rrow + j * D + d)), e);
    const float2 xv = float2(vec<T, 2>(*(const device vec<X, 2>*)(brow + d)));
    const float2 full = fma(float2(pr), xv, e);
    const vec<T, 2> rounded = vec<T, 2>(full);
    if (rv) *(device vec<T, 2>*)(stream + rr * K + k0 + mc) = rounded;
    const float2 av = rv ? (PLANT ? full : float2(rounded)) : float2(0.0f);
#else
    const float2 av = rv ? float2(float(xrow[k0 + mc]), float(xrow[k0 + mc + 1])) : float2(0.0f);
#endif
    ss = fma(av.x, av.x, fma(av.y, av.y, ss));
    reinterpret_cast<thread float2&>(a.thread_elements()) = av;
    const auto wcol = fn + (size_t)mc * K + k0 + mr;
    for (int t = 0; t < MIX / 8; ++t) {
        reinterpret_cast<thread float2&>(b.thread_elements()) = float2(float(wcol[t * 8 * K]), float(wcol[(t * 8 + 1) * K]));
        simdgroup_multiply_accumulate(c[t], a, b, c[t]);
    }
}
for (int t = 0; t < MIX / 8; ++t) {
    const float2 cv = reinterpret_cast<thread float2&>(c[t].thread_elements());
    part[sg][mr][t * 8 + mc] = cv.x;
    part[sg][mr][t * 8 + mc + 1] = cv.y;
}
ssp[sg][lane] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8) {
    float acc = 0.0f;
    // Four lanes per matrix row in ascending lane order.
    const uint l = ((tid & 4) << 2) + ((tid & 3) << 1);
    for (uint g = 0; g < SG; ++g) {
        acc += ssp[g][l];
        acc += ssp[g][l + 1];
        acc += ssp[g][l + 8];
        acc += ssp[g][l + 9];
    }
    rowss[tid] = metal::precise::rsqrt(acc / float(K) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 8 * MIX) {
    const int row = int(tid) / MIX;
    const int col = int(tid) % MIX;
    const int gr = int(tg) * 8 + row;
    if (gr < rows) {
        float acc = 0.0f;
        for (uint g = 0; g < SG; ++g) acc += part[g][row][col];
        mixes[(size_t)gr * MIX + col] = acc * rowss[row];
    }
}
