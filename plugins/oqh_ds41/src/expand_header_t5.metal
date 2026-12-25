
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
__attribute__((always_inline)) inline void group_store(uint pv, uint4 c, thread const uint* e, threadgroup half* o) {
  { const uint xw = ((pv << 8u) | (e[2] >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (c.x & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 0 * 72 + 0) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((pv << 16u) | (e[2] >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((c.x >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 0 * 72 + 4) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((pv << 24u) | (e[2] >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (c.y & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 0 * 72 + 8) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = e[2]; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((c.y >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 0 * 72 + 12) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[2] << 8u) | (e[3] >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (c.z & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 1 * 72 + 0) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[2] << 16u) | (e[3] >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((c.z >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 1 * 72 + 4) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[2] << 24u) | (e[3] >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (((c.x >> 6u) & 0x03030303u) | ((c.y >> 4u) & 0x04040404u)) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 1 * 72 + 8) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = e[3]; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (((c.y >> 7u) & 0x01010101u) | ((c.z >> 5u) & 0x06060606u)) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 1 * 72 + 12) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[3] << 8u) | (e[4] >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (c.w & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 2 * 72 + 0) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[3] << 16u) | (e[4] >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((c.w >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 2 * 72 + 4) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[3] << 24u) | (e[4] >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (e[0] & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 2 * 72 + 8) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = e[4]; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((e[0] >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 2 * 72 + 12) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[4] << 8u) | (e[5] >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (e[1] & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 3 * 72 + 0) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[4] << 16u) | (e[5] >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((e[1] >> 3u) & 0x07070707u) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 3 * 72 + 4) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = ((e[4] << 24u) | (e[5] >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (((c.w >> 6u) & 0x03030303u) | ((e[0] >> 4u) & 0x04040404u)) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 3 * 72 + 8) = half4(l.x, h.x, l.y, h.y); }
  { const uint xw = e[5]; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (((e[0] >> 7u) & 0x01010101u) | ((e[1] >> 5u) & 0x06060606u)) * 7u; const half2 l = as_type<half2>(((d << 2u) & 0x03FC03FCu) | 0x5C005C00u); const half2 h = as_type<half2>(((d >> 6u) & 0x03FC03FCu) | 0x5C005C00u); *(threadgroup half4*)(o + 3 * 72 + 12) = half4(l.x, h.x, l.y, h.y); }
}