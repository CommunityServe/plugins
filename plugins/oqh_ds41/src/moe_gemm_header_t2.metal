
inline void fwht16(thread float* v) {
    #pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i + h];
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
    }
}

inline uint f2bf(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u >> 16) | 0x40u;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

inline void fwht128_simd(thread float* z, uint lane) {
    float a, b;
    a = z[0]; b = z[1]; z[0] = a + b; z[1] = a - b;
    a = z[2]; b = z[3]; z[2] = a + b; z[3] = a - b;
    a = z[0]; b = z[2]; z[0] = a + b; z[2] = a - b;
    a = z[1]; b = z[3]; z[1] = a + b; z[3] = a - b;
    #pragma unroll
    for (uint dl = 1; dl < 32u; dl <<= 1) {
        const bool up = (lane & dl) != 0u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float y = simd_shuffle_xor(z[q], dl);
            z[q] = up ? y - z[q] : z[q] + y;
        }
    }
}
__attribute__((always_inline)) inline void group_store(int h, uint pv, uint4 c, thread const uint* e, threadgroup half* o) {
  if (h == 0) {
    { const uint r1 = ((pv << 8u) | (c.x >> 24u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 0) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((pv << 16u) | (c.x >> 16u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 4) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((pv << 24u) | (c.x >> 8u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 8) = half4(as_type<uchar4>(d)); }
    { const uint r1 = c.x * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 12) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.x << 8u) | (c.y >> 24u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 0) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.x << 16u) | (c.y >> 16u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 4) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.x << 24u) | (c.y >> 8u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 8) = half4(as_type<uchar4>(d)); }
    { const uint r1 = c.y * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 12) = half4(as_type<uchar4>(d)); }
  } else {
    { const uint r1 = ((c.y << 8u) | (c.z >> 24u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 0) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.y << 16u) | (c.z >> 16u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 4) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.y << 24u) | (c.z >> 8u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 8) = half4(as_type<uchar4>(d)); }
    { const uint r1 = c.z * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 0 * 40 + 12) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.z << 8u) | (c.w >> 24u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 0) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.z << 16u) | (c.w >> 16u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 4) = half4(as_type<uchar4>(d)); }
    { const uint r1 = ((c.z << 24u) | (c.w >> 8u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 8) = half4(as_type<uchar4>(d)); }
    { const uint r1 = c.w * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; *(threadgroup half4*)(o + 1 * 40 + 12) = half4(as_type<uchar4>(d)); }
  }
}