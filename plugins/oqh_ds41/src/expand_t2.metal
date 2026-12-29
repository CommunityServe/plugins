
    constexpr int BN = 128, BK = 64, BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup half Ws[BN * BKP];
    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int y_col = int(threadgroup_position_in_grid.y) * BN;
    const int k = int(threadgroup_position_in_grid.z) * BK;
    const int dtr = int(lid) >> 4, dtc = (int(lid) >> 2) & 3, dg = int(lid) & 3;
    const int R = y_col / 16 + dtr;
    const int C = k / 16 + dtc;
    const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
    const device uint4* tp = (const device uint4*)w + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
    const uint4 c = tp[dg * gw];
    const uint pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
    uint e[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
    group_store(pv, c, e, Ws + (16 * dtr + 4 * dg) * BKP + 16 * dtc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int n0 = y_col + 4 * int(lane);
    const float r4[4] = {rs[n0], rs[n0 + 1], rs[n0 + 2], rs[n0 + 3]};
    const uint sb = (osign[(y_col >> 5) + (lane >> 3)] >> ((4 * lane) & 31)) & 15u;
    float z[16][4];
    #pragma unroll
    for (int cc = 0; cc < 16; ++cc) {
        const int col = int(sg) * 16 + cc;
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[cc][q] = (float(Ws[(4 * int(lane) + q) * BKP + col]) - 382.35546875f) * r4[q];
        fwht128_simd(z[cc], lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[cc][q] = ((sb >> q) & 1u) ? -z[cc][q] : z[cc][q];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int cc = 0; cc < 16; ++cc)
        #pragma unroll
        for (int q = 0; q < 4; ++q) Ws[(4 * int(lane) + q) * BKP + int(sg) * 16 + cc] = half(z[cc][q]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup uint4* src = (const threadgroup uint4*)(Ws + int(lid) * BKP);
    device uint4* dst = (device uint4*)(y + size_t(y_col + int(lid)) * K + k);
    #pragma unroll
    for (int j = 0; j < BK / 8; ++j) dst[j] = src[j];
