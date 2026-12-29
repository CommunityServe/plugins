
    constexpr int T = ROT / 16;
    const uint tid = thread_position_in_threadgroup.x;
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
