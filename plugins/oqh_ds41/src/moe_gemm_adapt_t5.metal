
    constexpr int BN = 128, BK = 32;
    constexpr int BKP = BK + 8;
    constexpr int W4 = W / 4, NB = W4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float smem[32 * BN];
    threadgroup half* Ws = (threadgroup half*)smem;
    threadgroup half* As = Ws + BN * BKP;
    threadgroup float* Cs = smem;
    threadgroup float xsr_t[16];

    const uint lid = thread_position_in_threadgroup.x;
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    const int tile = int(threadgroup_position_in_grid.y);
    const uint4 tt = ((const device uint4*)tiles)[tile];
    const int len = int(tt.z);
    if (len == 0) return;
    const int ex = int(tt.x), start = int(tt.y);
    const bool sh = HAS_SH && ex == NE;
    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int dh = int(sgid) >> 1;
    const int item = (int(sgid) & 1) * 32 + int(slid);
    const int dtr = item >> 3, dtc = (item >> 2) & 1, dg = item & 3;
    const int R = y_col / 16 + dtr;
    const int tn = 32 * int(sgid);
    const device uint4* wb = sh ? (const device uint4*)wsh : (const device uint4*)w + size_t(ex) * (size_t(N / 16) * (K / 16) * W4);
    const device float* rsp = sh ? rssh : rs + size_t(ex) * N;
    const device uint* osp = sh ? ossh : os + size_t(ex) * (N / 32);

    const uint sb = (osp[(y_col >> 5) + (slid >> 3)] >> ((4 * slid) & 31)) & 15u;
    if (len > 8) {
            constexpr int BM = 16, RB = 2, APT = BM * BK / 128, ACT = BK / APT;
            const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;
            const int prow = start + min(ar, len - 1);
            const int xrow = DN ? prow : int(order[prow]) / TOPK1;
            const device half* xg = (const device half*)x + size_t(xrow) * K + ac;
        simdgroup_float8x8 Cf[RB][4];
        #pragma unroll
        for (int i = 0; i < RB; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint4 c;
        uint pv;
        uint e[8];
        uint4 av;
            {const int C = (0) / 16 + dtc;
            const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
            const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
            c = tp[dg * gw];
            pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
            if (APT == 8) av = *(const device uint4*)(xg + (0));
            else { const uint2 a2 = *(const device uint2*)(xg + (0)); av = uint4(a2.x, a2.y, 0u, 0u); }
            }
        for (int k = 0; k < K; k += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
            if (APT == 8) *(threadgroup uint4*)(As + ar * BKP + ac) = av;
            else *(threadgroup uint2*)(As + ar * BKP + ac) = uint2(av.x, av.y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k + BK < K) {
                const int C = (k + BK) / 16 + dtc;
                const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
                const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
                c = tp[dg * gw];
                pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
                if (APT == 8) av = *(const device uint4*)(xg + (k + BK));
                else { const uint2 a2 = *(const device uint2*)(xg + (k + BK)); av = uint4(a2.x, a2.y, 0u, 0u); }
        
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 Af[RB];
                simdgroup_half8x8 Bf[4];
                #pragma unroll
                for (int i = 0; i < RB; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < RB; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
            }
        }
        const float cen = cf[0];
        if (int(lid) < BM) {
            const int pr = start + min(int(lid), len - 1);
            float t = 0.0f;
            const auto xp = xsum + size_t(DN ? pr : int(order[pr]) / TOPK1) * (K / XG);
            for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
            xsr_t[lid] = t * cen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < RB; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int rr = 0; rr < BM / 4; ++rr) {
            const int row = int(sgid) * (BM / 4) + rr;
            if (row >= len) continue;
            const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
            const float xr = xsr_t[row];
            float z[4] = {(v.x - xr) * rsp[y_col + 4 * slid], (v.y - xr) * rsp[y_col + 4 * slid + 1],
                          (v.z - xr) * rsp[y_col + 4 * slid + 2], (v.w - xr) * rsp[y_col + 4 * slid + 3]};
            fwht128_simd(z, slid);
            const int p = start + row;
            float wgt = 1.0f;
            if (DN) {
                const int o = int(order[p]);
                const int t = o / TOPK1, j = o % TOPK1;
                wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
            device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    } else {
            constexpr int BM = 8, RB = 1, APT = BM * BK / 128, ACT = BK / APT;
            const int ar = int(lid) / ACT, ac = (int(lid) % ACT) * APT;
            const int prow = start + min(ar, len - 1);
            const int xrow = DN ? prow : int(order[prow]) / TOPK1;
            const device half* xg = (const device half*)x + size_t(xrow) * K + ac;
        simdgroup_float8x8 Cf[RB][4];
        #pragma unroll
        for (int i = 0; i < RB; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) Cf[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint4 c;
        uint pv;
        uint e[8];
        uint4 av;
            {const int C = (0) / 16 + dtc;
            const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
            const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
            c = tp[dg * gw];
            pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
            if (APT == 8) av = *(const device uint4*)(xg + (0));
            else { const uint2 a2 = *(const device uint2*)(xg + (0)); av = uint4(a2.x, a2.y, 0u, 0u); }
            }
        for (int k = 0; k < K; k += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            group_store(dh, pv, c, e, Ws + (16 * dtr + 4 * dg + 2 * dh) * BKP + 16 * dtc);
            if (APT == 8) *(threadgroup uint4*)(As + ar * BKP + ac) = av;
            else *(threadgroup uint2*)(As + ar * BKP + ac) = uint2(av.x, av.y);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k + BK < K) {
                const int C = (k + BK) / 16 + dtc;
                const int gw = (REM > 0 && (C >> 5) == K / 512) ? REM : 32;
                const device uint4* tp = wb + size_t(R) * (K / 16) * W4 + (C >> 5) * (W4 * 32) + (C & 31);
                c = tp[dg * gw];
                pv = NB > 0 ? BWORDG(tp, dg == 0 ? 4 * NB - 1 : NB * dg - 1, gw) : tp[((dg + 3) & 3) * gw].w;
                #pragma unroll
                for (int i = 0; i < 8; ++i) e[i] = i < NB ? BWORDG(tp, NB * dg + i, gw) : 0u;
                if (APT == 8) av = *(const device uint4*)(xg + (k + BK));
                else { const uint2 a2 = *(const device uint2*)(xg + (k + BK)); av = uint4(a2.x, a2.y, 0u, 0u); }
        
            }
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 8) {
                simdgroup_half8x8 Af[RB];
                simdgroup_half8x8 Bf[4];
                #pragma unroll
                for (int i = 0; i < RB; ++i) simdgroup_load(Af[i], As + (i * 8) * BKP + kk, BKP);
                #pragma unroll
                for (int j = 0; j < 4; ++j) simdgroup_load(Bf[j], Ws + (tn + j * 8) * BKP + kk, BKP, ulong2(0, 0), true);
                #pragma unroll
                for (int i = 0; i < RB; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(Cf[i][j], Af[i], Bf[j], Cf[i][j]);
            }
        }
        const float cen = cf[0];
        if (int(lid) < BM) {
            const int pr = start + min(int(lid), len - 1);
            float t = 0.0f;
            const auto xp = xsum + size_t(DN ? pr : int(order[pr]) / TOPK1) * (K / XG);
            for (int bb = 0; bb < K / XG; ++bb) t += xp[bb];
            xsr_t[lid] = t * cen;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int i = 0; i < RB; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) simdgroup_store(Cf[i][j], Cs + (i * 8) * BN + tn + j * 8, BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int rr = 0; rr < BM / 4; ++rr) {
            const int row = int(sgid) * (BM / 4) + rr;
            if (row >= len) continue;
            const float4 v = *(threadgroup float4*)(Cs + row * BN + 4 * slid);
            const float xr = xsr_t[row];
            float z[4] = {(v.x - xr) * rsp[y_col + 4 * slid], (v.y - xr) * rsp[y_col + 4 * slid + 1],
                          (v.z - xr) * rsp[y_col + 4 * slid + 2], (v.w - xr) * rsp[y_col + 4 * slid + 3]};
            fwht128_simd(z, slid);
            const int p = start + row;
            float wgt = 1.0f;
            if (DN) {
                const int o = int(order[p]);
                const int t = o / TOPK1, j = o % TOPK1;
                wgt = (HAS_SH && j == TOPK1 - 1) ? 1.0f / (1.0f + metal::precise::exp(-sgl[t])) : float(scores[t * (TOPK1 - HAS_SH) + j]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = (((sb >> q) & 1u) ? -z[q] : z[q]) * wgt;
            device uint* o = (device uint*)(y + size_t(p) * N + y_col + 4 * slid);
            o[0] = f2bf(z[0]) | (f2bf(z[1]) << 16);
            o[1] = f2bf(z[2]) | (f2bf(z[3]) << 16);
        }
    }
