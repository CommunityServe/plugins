
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_threadgroup.x;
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
    for (uint dl = 1; dl < uint(T); dl <<= 1) {
        const bool up = (tid & dl) != 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float t = simd_shuffle_xor(v[j], dl);
            v[j] = up ? t - v[j] : v[j] + t;
        }
    }
    const float sc = rsqrt(float(ROT));
    const uint sbits = (isign[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    device bfloat* om = y + size_t(n) * K + rb + tid * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) om[j] = bfloat(((sbits >> j) & 1u) ? -v[j] * sc : v[j] * sc);
