
    constexpr int TR = 8;
    constexpr int T = 256;
    constexpr int ROWS = 128;
    constexpr int NB = W / 4 - 4;
    #define BWORDG(tp, i, gw) (((const device uint*)((tp) + (4 + ((i) >> 2)) * (gw)))[(i) & 3])
    constexpr int NSPLIT = K / KR;
    constexpr int MI = (KR + 511) / 512;
    constexpr int W4 = W / 4;
    constexpr int W4S = WS / 4;
    constexpr int NBS = W4S - 4;
    constexpr int PPT = KR / 256;
    constexpr int NSB = ROT / KR;
    constexpr int M8 = KR / 8;
    constexpr int MPT = (M8 + T - 1) / T;
    constexpr int NBLK = N / ROWS;
    threadgroup float xs[KR];
    threadgroup half xh[KR];
    threadgroup float zp[ROWS];
    threadgroup float xsum_t;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    int tg = int(threadgroup_position_in_grid.x);
    const int M = int(mrows[0]);

    const int row = tg % M;
    const int rest0 = tg / M;
    const int split = rest0 % NSPLIT;
    const int rest = rest0 / NSPLIT;
    const int blk = rest % NBLK;
    const int s = rest / NBLK;
    const bool sh = HAS_SH && s == NSEL - 1;
    const uint e = sh ? 0u : idx[row * TOPK + s];
    const device uint4* wp = (const device uint4*)(sh ? wsh : w) + size_t(e) * (size_t(N / 16) * (K / 16) * W4);
    const uint ei = sh ? uint(NE) : e;
    const device float* rsp = rs + size_t(ei) * N;
    const device uint* osp = os + size_t(ei) * (N / 32);
    const device uint* isp = isx + size_t(ei) * (K / 32);
    const int k0 = split * KR;
    const int rbase = (k0 / ROT) * ROT;
    const int kh = (k0 - rbase) / KR;
    const int tr = int(sg);
    const int R = blk * TR + tr;
    const device uint4* tbase = wp + size_t(R) * (K / 16) * (sh ? W4S : W4) + (k0 >> 9) * ((sh ? W4S : W4) * 32) + lane;

    const int gw0 = (REM > 0 && MI == 1) ? REM : 32;
    const bool live0 = gw0 == 32 || int(lane) < REM;
    uint4 cn = live0 ? tbase[0] : uint4(0u);
    uint pn = live0 ? BWORDG(tbase, 4 * NB - 1, gw0) : 0u;
    uint en[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) en[i] = (live0 && i < NB) ? BWORDG(tbase, i, gw0) : 0u;

    {
        float u[PPT];
        const int jl = (int(tid) >> 5) * M8 + int(lane) * PPT;
        const device float* hp = h + (size_t(row) * NSEL + s) * NSPG * (2 * K);
        #pragma unroll
        for (int r = 0; r < PPT; ++r) u[r] = 0.0f;
        #pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int j0 = rbase + sb * KR + jl;
            const uint sbits = isp[j0 >> 5] >> (j0 & 31);
            const uint nb = popcount(uint(kh & sb)) & 1u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                float g = 0.0f, uu = 0.0f;
                for (int sp = 0; sp < NSPG; ++sp) {
                    g += hp[sp * (2 * K) + j0 + r];
                    uu += hp[sp * (2 * K) + K + j0 + r];
                }
                const float hv = act(g, uu);
                u[r] += (((sbits >> r) & 1u) ^ nb) ? -hv : hv;
            }
        }
        if (tid == 0) xsum_t = float(KR) * u[0];

        #pragma unroll
        for (int hh = 1; hh < PPT; hh <<= 1) {
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                if ((r & hh) == 0) {
                    const float a = u[r], b = u[r + hh];
                    u[r] = a + b;
                    u[r + hh] = a - b;
                }
            }
        }
        #pragma unroll
        for (uint dl = 1; dl < 32u; dl <<= 1) {
            const bool up = (lane & dl) != 0u;
            #pragma unroll
            for (int r = 0; r < PPT; ++r) {
                const float y2 = simd_shuffle_xor(u[r], dl);
                u[r] = up ? y2 - u[r] : u[r] + y2;
            }
        }
        #pragma unroll
        for (int r = 0; r < PPT; ++r) xs[jl + r] = u[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float o[MPT][8];
        #pragma unroll
        for (int mi = 0; mi < MPT; ++mi) {
            const int m = int(tid) + mi * T;
            if (m < M8) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) o[mi][g] = xs[g * M8 + m];
                #pragma unroll
                for (int hh = 1; hh < 8; hh <<= 1) {
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        if ((g & hh) == 0) {
                            const float a = o[mi][g], b = o[mi][g + hh];
                            o[mi][g] = a + b;
                            o[mi][g + hh] = a - b;
                        }
                    }
                }
                #pragma unroll
                for (int g = 0; g < 8; ++g) xh[g * M8 + m] = half(o[mi][g] * (1.0f / 64.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
            const threadgroup uint4* xq = (const threadgroup uint4*)(xh + 16 * (32 * m + int(lane)));
            const uint4 h0 = xq[0], h1 = xq[1];
            const uint hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            float xv[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half2 hv = as_type<half2>(hw[j]);
                xv[2 * j] = float(hv.x);
                xv[2 * j + 1] = float(hv.y);
            }
            group_fma(pv, c, e, xv, a4);
        }
        if (m == MI - 1) {

                float r2[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float sd = g4 ? a4[0 + i] : a4[0 + i + 2];
                    const float kp = g4 ? a4[0 + i + 2] : a4[0 + i];
                    r2[i] = kp + simd_shuffle_xor(sd, 16);
                }
                float r1 = (g3 ? r2[1] : r2[0]) + simd_shuffle_xor(g3 ? r2[0] : r2[1], 8);
                r1 += simd_shuffle_xor(r1, 4);
                r1 += simd_shuffle_xor(r1, 2);
                r1 += simd_shuffle_xor(r1, 1);
                if ((lane & 7u) == 0u) zp[0 * ROWS + tr * 16 + 4 * g + int((lane >> 3) & 3u)] = r1;
                a4[0] = 0.0f; a4[0 + 1] = 0.0f; a4[0 + 2] = 0.0f; a4[0 + 3] = 0.0f;

        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float centre = sh ? 126.35546875f : 126.35546875f;
    if (sg != 0u) return;
    const int rb = 4 * int(lane);
    const int row0 = blk * ROWS + rb;
    float z[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (64.0f * zp[rb + q] * 16777216.0f - centre * xsum_t) * rsp[row0 + q];
    fwht128_simd(z, lane);
    const uint sbb = (osp[row0 >> 5] >> (row0 & 31)) & 15u;

    float wgt;
    if (sh) {
        const float gl = h[size_t(M) * NSEL * NSPG * (2 * K) + row];
        wgt = 1.0f / (1.0f + metal::precise::exp(-gl));
    } else {
        wgt = float(scores[row * TOPK + s]);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = (((sbb >> q) & 1u) ? -z[q] : z[q]) * wgt;
    float4 v = float4(z[0], z[1], z[2], z[3]);
    if (NSPLIT == 1) v = float4(bfloat4(v));
    device float* scratch = (device float*)(y + size_t(M) * N);
    device coherent(device) float4* parts = (device coherent(device) float4*)(scratch + ((M * NBLK + 3) & ~3));
    const size_t prow = size_t(row) * NSEL * NSPLIT;
    parts[((prow + s * NSPLIT + split) * N + row0) / 4] = v;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    simdgroup_barrier(mem_flags::mem_device);
    uint old = 0u;
    if (lane == 0u) old = atomic_fetch_add_explicit((device atomic_uint*)scratch + row * NBLK + blk, 1u, memory_order_relaxed);
    old = simd_broadcast(old, 0);
    if (old != uint(NSEL * NSPLIT - 1)) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const size_t o = size_t(row) * N + row0;
    float4 a = HAS_RES ? float4(float(res[o]), float(res[o + 1]), float(res[o + 2]), float(res[o + 3])) : float4(0.0f);
    for (int j = 0; j < NSEL * NSPLIT; ++j) a += parts[((prow + j) * N + row0) / 4];
    y[o] = OT(a.x);
    y[o + 1] = OT(a.y);
    y[o + 2] = OT(a.z);
    y[o + 3] = OT(a.w);
