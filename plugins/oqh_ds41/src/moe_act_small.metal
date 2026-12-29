
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_threadgroup.x;
    const int m = int(threadgroup_position_in_grid.x);
    const int b = int(threadgroup_position_in_grid.y);
    const int rb = b * ROT;
    const int ex = int(flat[order[m]]);
    const device uint* isp = isx + size_t(ex) * (K / 32);
    const device bfloat* gp = gu + size_t(m) * (2 * K) + rb + int(tid) * 16;
    device half* om = (device half*)y + size_t(m) * K + rb;
    const uint sbits = (isp[(rb + int(tid) * 16) >> 5] >> ((tid & 1u) * 16u)) & 0xFFFFu;
    float v[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float hv = act(float(gp[j]), float(gp[K + j]));
        v[j] = ((sbits >> j) & 1u) ? -hv : hv;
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
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const half hv = half(v[j] * sc);
        om[tid * 16 + j] = hv;
        s += float(hv);
    }
    #pragma unroll
    for (uint dl = 1; dl < uint(T); dl <<= 1) s += simd_shuffle_xor(s, dl);
    if (tid == 0) xsumo[m * (K / ROT) + b] = s;
