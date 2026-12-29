
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    threadgroup float csum[T / 32][G];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const device uint16_t* xm = (const device uint16_t*)x + size_t(m) * K + rb;
    device half* om = (device half*)y + size_t(m) * K + rb;
    float v[16];
    const device uint4* xp = (const device uint4*)(xm + tid * 16);
    const uint4 p0 = xp[0], p1 = xp[1];
    const uint pw[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[2 * j] = as_type<float>((pw[j] & 0xFFFFu) << 16);
        v[2 * j + 1] = as_type<float>(pw[j] & 0xFFFF0000u);
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = ((sbits >> j) & 1u) ? -v[j] : v[j];
    fwht16(v);
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) xs[tid * 16 + j] = v[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(float(ROT));
    float gs[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) gs[g] = 0.0f;
    for (int p = int(tid); p < 512; p += T) {
        float o[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) o[g] = xs[g * 512 + p];
        #pragma unroll
        for (int h = 1; h < G; h <<= 1) {
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                if ((g & h) == 0) {
                    const float a = o[g], c = o[g + h];
                    o[g] = a + c;
                    o[g + h] = a - c;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const half hv = half(o[g] * sc);
            om[g * 512 + p] = hv;
            gs[g] += float(hv);
        }
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float t = simd_sum(gs[g]);
        if (lane == 0) csum[sg][g] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < G) {
        float t = 0.0f;
        for (int q = 0; q < T / 32; ++q) t += csum[q][tid];
        xsumo[m * (K / 512) + b * G + int(tid)] = t;
    }
