
    constexpr int T = ROT / 16;
    constexpr int G = ROT / 512;
    threadgroup float xs[ROT];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const int n = int(threadgroup_position_in_grid.x);
    const int rb = int(threadgroup_position_in_grid.y) * ROT;
    const device half4* xp = (const device half4*)(x + size_t(n) * K + rb + tid * 16);
    float v[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const half4 hv = xp[j];
        v[4 * j] = hv.x;
        v[4 * j + 1] = hv.y;
        v[4 * j + 2] = hv.z;
        v[4 * j + 3] = hv.w;
    }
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
    device bfloat* om = y + size_t(n) * K + rb;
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
            const int col = rb + g * 512 + p;
            om[g * 512 + p] = bfloat(((isign[col >> 5] >> (col & 31)) & 1u) ? -o[g] * sc : o[g] * sc);
        }
    }
