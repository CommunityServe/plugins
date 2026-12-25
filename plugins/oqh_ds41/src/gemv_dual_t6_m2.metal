
    constexpr int T = 256;
    constexpr int TR = 8;
    constexpr int ROWS = 128;
    constexpr int NSPLIT = K / KR;
    constexpr int NBLK4 = (N / ROWS + 3) / 4 * 4;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int NB = W4 - 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    threadgroup float xs[KR];
    threadgroup half xh[MT * KR];
    threadgroup float zp[MT * ROWS];
    threadgroup float xsum_t[MT];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg0 = int(threadgroup_position_in_grid.x);
    const int pass = PASSES > 1 ? tg0 / (N / ROWS * NSPLIT) : 0;
    const int tg = PASSES > 1 ? tg0 % (N / ROWS * NSPLIT) : tg0;
    const int prow = pass * MT;
    device float* scratch = (device float*)(y + RT * N)
        + size_t(pass) * (NBLK4 + N / ROWS * NSPLIT * MT * ROWS);
    const int blk_all = tg / NSPLIT, split = tg % NSPLIT;
    const int nblk1 = N1 / ROWS;
    const bool which2 = blk_all >= nblk1;
    const int blk = which2 ? blk_all - nblk1 : blk_all;
    const device uint4* wp = which2 ? (const device uint4*)w2 : (const device uint4*)w;
    const device uint* sp = which2 ? signs2 : signs;
    const device float* rp = which2 ? rs2 : rs;
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = (const device uint4*)wp + size_t(R) * (K / 16) * W4 + (k0 >> 9) * (W4 * 32) + lane;

    const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
    const bool live0 = gw0 == 32 || int(lane) < REM;
    uint4 cn = live0 ? tbase[0] : uint4(0u);
    uint pn = live0 ? BWORDG(tbase, 4 * NB - 1, gw0) : 0u;
    uint en[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) en[i] = (live0 && i < NB) ? BWORDG(tbase, i, gw0) : 0u;


    for (int mt = 0; mt < MT; ++mt) {
        const device uint16_t* xm = (const device uint16_t*)x + size_t(PASSES > 1 ? min(prow + mt, RT - 1) : mt) * K;
        {
            float u[PPT];
            const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < NSB; ++sb) {
                const int j0 = rbase + sb * KR + jl;
                const uint sbits = sp[j0 >> 5] >> (j0 & 31);
                const uint nb = popcount(uint(kh & sb)) & 1u;
                const device uint* xp = (const device uint*)(xm + j0);
                #pragma unroll
                for (int r2 = 0; r2 < PPT / 2; ++r2) {
                    const uint p = xp[r2];
                    const float v0 = as_type<float>(p << 16), v1 = as_type<float>(p & 0xFFFF0000u);
                    u[2 * r2] += (((sbits >> (2 * r2)) & 1u) ^ nb) ? -v0 : v0;
                    u[2 * r2 + 1] += (((sbits >> (2 * r2 + 1)) & 1u) ^ nb) ? -v1 : v1;
                }
            }
            if (tid == 0) xsum_t[mt] = float(KR) * u[0];
            #pragma unroll
            for (int h = 1; h < PPT; h <<= 1) {
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    if ((r & h) == 0) {
                        const float a = u[r], b = u[r + h];
                        u[r] = a + b;
                        u[r + h] = a - b;
                    }
                }
            }
            #pragma unroll
            for (uint dl = 1; dl < 32u; dl <<= 1) {
                const bool up = (lane & dl) != 0u;
                #pragma unroll
                for (int r = 0; r < PPT; ++r) {
                    const float yv = simd_shuffle_xor(u[r], dl);
                    u[r] = up ? yv - u[r] : u[r] + yv;
                }
            }
            #pragma unroll
            for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                float o[8];
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[g] = xs[g * M8 + m];
                #pragma unroll
                for (int h = 1; h < 8; h <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & h) == 0) {
                            const float a = o[g], b = o[g + h];
                            o[g] = a + b;
                            o[g + h] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[mt * KR + g * M8 + m] = half(o[g] * (1.0f / 64.0f));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }


    float a4[MT * 4];
    #pragma unroll
    for (int i = 0; i < MT * 4; ++i) a4[i] = 0.0f;
    const bool g4 = (lane & 16u) != 0u, g3 = (lane & 8u) != 0u;
    for (int it = 0; it < 4 * MI; ++it) {
        const int g = it / MI, m = it % MI;

        const uint4 c = cn;
        const uint pv = pn;
        uint e[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) e[i] = en[i];
        if (it + 1 < 4 * MI) {
            const int g1 = (it + 1) / MI, m1 = (it + 1) % MI;
            const int gw = (REM > 0 && m1 == MI - 1) ? REM : 32;
            const bool live1 = gw == 32 || int(lane) < REM;
            const device uint4* tp = tbase + m1 * (W4 * 32);
            cn = live1 ? tp[g1 * gw] : uint4(0u);
            pn = !live1 ? 0u : NB > 0 ? BWORDG(tp, g1 == 0 ? 4 * NB - 1 : NB * g1 - 1, gw) : tp[((g1 + 3) & 3) * gw].w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) en[i] = (live1 && i < NB) ? BWORDG(tp, NB * g1 + i, gw) : 0u;
        }

        if (REM == 0 || m != MI - 1 || int(lane) < REM) {
            const int cc = 32 * m + int(lane);
            half xv[MT * 16];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const threadgroup uint4* xq = (const threadgroup uint4*)(xh + mt * KR + 16 * cc);
                const uint4 h0 = xq[0], h1 = xq[1];
                const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const half2 hv = as_type<half2>(hw[j]);
                    xv[mt * 16 + 2 * j] = hv.x;
                    xv[mt * 16 + 2 * j + 1] = hv.y;
                }
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {

                float r2[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sd = g4 ? a4[mt * 4 + i] : a4[mt * 4 + i + 2];
                    const float kp = g4 ? a4[mt * 4 + i + 2] : a4[mt * 4 + i];
                    r2[i] = kp + simd_shuffle_xor(sd, 16);
                }
                float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
                r1 += simd_shuffle_xor(r1, 4);
                r1 += simd_shuffle_xor(r1, 2);
                r1 += simd_shuffle_xor(r1, 1);
                if ((lane & 7u) == 0u) zp[mt * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
                a4[mt * 4] = 0.0f; a4[mt * 4 + 1] = 0.0f; a4[mt * 4 + 2] = 0.0f; a4[mt * 4 + 3] = 0.0f;

            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    float z[MT * 4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) z[mt * 4 + q] = 64.0f * zp[mt * ROWS + rb + q] * 16777216.0f - 112.5f * xsum_t[mt];
    }
    if (NSPLIT > 1) {
        device coherent(device) float4* slc =
            (device coherent(device) float4*)(scratch + NBLK4 + (size_t(blk_all) * NSPLIT) * (MT * ROWS) + rb);
        device atomic_uint* ct = (device atomic_uint*)scratch;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            slc[(size_t(split) * MT + mt) * 32] = float4(z[mt * 4], z[mt * 4 + 1], z[mt * 4 + 2], z[mt * 4 + 3]);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        simdgroup_barrier(mem_flags::mem_device);
        uint old = 0u;
        if (lane == 0u) old = atomic_fetch_add_explicit(ct + blk_all, 1u, memory_order_relaxed);
        old = simd_broadcast(old, 0);
        if (old != uint(NSPLIT - 1)) return;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float4 acc = float4(0.0f);
            for (int s2 = 0; s2 < NSPLIT; ++s2) acc += slc[(size_t(s2) * MT + mt) * 32];
            z[mt * 4] = acc.x; z[mt * 4 + 1] = acc.y; z[mt * 4 + 2] = acc.z; z[mt * 4 + 3] = acc.w;
        }
    }
    const int row0 = blk * ROWS + rb;
    const uint sbo = (sp[K / 32 + (row0 >> 5)] >> (row0 & 31)) & 15u;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float zz[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = z[mt * 4 + q] * rp[row0 + q];
        fwht128_simd(zz, lane);
        #pragma unroll
        for (int q = 0; q < 4; ++q) zz[q] = ((sbo >> q) & 1u) ? -zz[q] : zz[q];
        device uint* o = (device uint*)(y + size_t(prow + mt) * N + blk_all * ROWS + rb);
        if (PASSES == 1 || prow + mt < RT) {
            o[0] = f2bf(zz[0]) | (f2bf(zz[1]) << 16);
            o[1] = f2bf(zz[2]) | (f2bf(zz[3]) << 16);
        }
    }
