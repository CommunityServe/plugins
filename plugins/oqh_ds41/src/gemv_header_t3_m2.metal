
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
__attribute__((always_inline)) inline void group_fma(uint pv, uint4 c, thread const uint* e, thread const half* xv, thread float* a) {
  { const uint r1 = ((pv << 12u) | (c.x >> 20u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[0] = fma(float(xv[0]), float(lo.x), a[0]); a[0] = fma(float(xv[1]), float(hi.x), a[0]); a[0] = fma(float(xv[2]), float(lo.y), a[0]); a[0] = fma(float(xv[3]), float(hi.y), a[0]); a[4] = fma(float(xv[16]), float(lo.x), a[4]); a[4] = fma(float(xv[17]), float(hi.x), a[4]); a[4] = fma(float(xv[18]), float(lo.y), a[4]); a[4] = fma(float(xv[19]), float(hi.y), a[4]); }
  { const uint r1 = ((pv << 24u) | (c.x >> 8u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[0] = fma(float(xv[4]), float(lo.x), a[0]); a[0] = fma(float(xv[5]), float(hi.x), a[0]); a[0] = fma(float(xv[6]), float(lo.y), a[0]); a[0] = fma(float(xv[7]), float(hi.y), a[0]); a[4] = fma(float(xv[20]), float(lo.x), a[4]); a[4] = fma(float(xv[21]), float(hi.x), a[4]); a[4] = fma(float(xv[22]), float(lo.y), a[4]); a[4] = fma(float(xv[23]), float(hi.y), a[4]); }
  { const uint r1 = ((c.x << 4u) | (c.y >> 28u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[0] = fma(float(xv[8]), float(lo.x), a[0]); a[0] = fma(float(xv[9]), float(hi.x), a[0]); a[0] = fma(float(xv[10]), float(lo.y), a[0]); a[0] = fma(float(xv[11]), float(hi.y), a[0]); a[4] = fma(float(xv[24]), float(lo.x), a[4]); a[4] = fma(float(xv[25]), float(hi.x), a[4]); a[4] = fma(float(xv[26]), float(lo.y), a[4]); a[4] = fma(float(xv[27]), float(hi.y), a[4]); }
  { const uint r1 = ((c.x << 16u) | (c.y >> 16u)) * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[0] = fma(float(xv[12]), float(lo.x), a[0]); a[0] = fma(float(xv[13]), float(hi.x), a[0]); a[0] = fma(float(xv[14]), float(lo.y), a[0]); a[0] = fma(float(xv[15]), float(hi.y), a[0]); a[4] = fma(float(xv[28]), float(lo.x), a[4]); a[4] = fma(float(xv[29]), float(hi.x), a[4]); a[4] = fma(float(xv[30]), float(lo.y), a[4]); a[4] = fma(float(xv[31]), float(hi.y), a[4]); }
  { const uint r1 = ((c.x << 28u) | (c.y >> 4u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[1] = fma(float(xv[0]), float(lo.x), a[1]); a[1] = fma(float(xv[1]), float(hi.x), a[1]); a[1] = fma(float(xv[2]), float(lo.y), a[1]); a[1] = fma(float(xv[3]), float(hi.y), a[1]); a[5] = fma(float(xv[16]), float(lo.x), a[5]); a[5] = fma(float(xv[17]), float(hi.x), a[5]); a[5] = fma(float(xv[18]), float(lo.y), a[5]); a[5] = fma(float(xv[19]), float(hi.y), a[5]); }
  { const uint r1 = ((c.y << 8u) | (c.z >> 24u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[1] = fma(float(xv[4]), float(lo.x), a[1]); a[1] = fma(float(xv[5]), float(hi.x), a[1]); a[1] = fma(float(xv[6]), float(lo.y), a[1]); a[1] = fma(float(xv[7]), float(hi.y), a[1]); a[5] = fma(float(xv[20]), float(lo.x), a[5]); a[5] = fma(float(xv[21]), float(hi.x), a[5]); a[5] = fma(float(xv[22]), float(lo.y), a[5]); a[5] = fma(float(xv[23]), float(hi.y), a[5]); }
  { const uint r1 = ((c.y << 20u) | (c.z >> 12u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[1] = fma(float(xv[8]), float(lo.x), a[1]); a[1] = fma(float(xv[9]), float(hi.x), a[1]); a[1] = fma(float(xv[10]), float(lo.y), a[1]); a[1] = fma(float(xv[11]), float(hi.y), a[1]); a[5] = fma(float(xv[24]), float(lo.x), a[5]); a[5] = fma(float(xv[25]), float(hi.x), a[5]); a[5] = fma(float(xv[26]), float(lo.y), a[5]); a[5] = fma(float(xv[27]), float(hi.y), a[5]); }
  { const uint r1 = c.z * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[1] = fma(float(xv[12]), float(lo.x), a[1]); a[1] = fma(float(xv[13]), float(hi.x), a[1]); a[1] = fma(float(xv[14]), float(lo.y), a[1]); a[1] = fma(float(xv[15]), float(hi.y), a[1]); a[5] = fma(float(xv[28]), float(lo.x), a[5]); a[5] = fma(float(xv[29]), float(hi.x), a[5]); a[5] = fma(float(xv[30]), float(lo.y), a[5]); a[5] = fma(float(xv[31]), float(hi.y), a[5]); }
  { const uint r1 = ((c.z << 12u) | (c.w >> 20u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[2] = fma(float(xv[0]), float(lo.x), a[2]); a[2] = fma(float(xv[1]), float(hi.x), a[2]); a[2] = fma(float(xv[2]), float(lo.y), a[2]); a[2] = fma(float(xv[3]), float(hi.y), a[2]); a[6] = fma(float(xv[16]), float(lo.x), a[6]); a[6] = fma(float(xv[17]), float(hi.x), a[6]); a[6] = fma(float(xv[18]), float(lo.y), a[6]); a[6] = fma(float(xv[19]), float(hi.y), a[6]); }
  { const uint r1 = ((c.z << 24u) | (c.w >> 8u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[2] = fma(float(xv[4]), float(lo.x), a[2]); a[2] = fma(float(xv[5]), float(hi.x), a[2]); a[2] = fma(float(xv[6]), float(lo.y), a[2]); a[2] = fma(float(xv[7]), float(hi.y), a[2]); a[6] = fma(float(xv[20]), float(lo.x), a[6]); a[6] = fma(float(xv[21]), float(hi.x), a[6]); a[6] = fma(float(xv[22]), float(lo.y), a[6]); a[6] = fma(float(xv[23]), float(hi.y), a[6]); }
  { const uint r1 = ((c.w << 4u) | (e[0] >> 28u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[2] = fma(float(xv[8]), float(lo.x), a[2]); a[2] = fma(float(xv[9]), float(hi.x), a[2]); a[2] = fma(float(xv[10]), float(lo.y), a[2]); a[2] = fma(float(xv[11]), float(hi.y), a[2]); a[6] = fma(float(xv[24]), float(lo.x), a[6]); a[6] = fma(float(xv[25]), float(hi.x), a[6]); a[6] = fma(float(xv[26]), float(lo.y), a[6]); a[6] = fma(float(xv[27]), float(hi.y), a[6]); }
  { const uint r1 = ((c.w << 16u) | (e[0] >> 16u)) * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[2] = fma(float(xv[12]), float(lo.x), a[2]); a[2] = fma(float(xv[13]), float(hi.x), a[2]); a[2] = fma(float(xv[14]), float(lo.y), a[2]); a[2] = fma(float(xv[15]), float(hi.y), a[2]); a[6] = fma(float(xv[28]), float(lo.x), a[6]); a[6] = fma(float(xv[29]), float(hi.x), a[6]); a[6] = fma(float(xv[30]), float(lo.y), a[6]); a[6] = fma(float(xv[31]), float(hi.y), a[6]); }
  { const uint r1 = ((c.w << 28u) | (e[0] >> 4u)) * 0x229C08B7u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[3] = fma(float(xv[0]), float(lo.x), a[3]); a[3] = fma(float(xv[1]), float(hi.x), a[3]); a[3] = fma(float(xv[2]), float(lo.y), a[3]); a[3] = fma(float(xv[3]), float(hi.y), a[3]); a[7] = fma(float(xv[16]), float(lo.x), a[7]); a[7] = fma(float(xv[17]), float(hi.x), a[7]); a[7] = fma(float(xv[18]), float(lo.y), a[7]); a[7] = fma(float(xv[19]), float(hi.y), a[7]); }
  { const uint r1 = ((e[0] << 8u) | (e[1] >> 24u)) * 0x1721C301u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[3] = fma(float(xv[4]), float(lo.x), a[3]); a[3] = fma(float(xv[5]), float(hi.x), a[3]); a[3] = fma(float(xv[6]), float(lo.y), a[3]); a[3] = fma(float(xv[7]), float(hi.y), a[3]); a[7] = fma(float(xv[20]), float(lo.x), a[7]); a[7] = fma(float(xv[21]), float(hi.x), a[7]); a[7] = fma(float(xv[22]), float(lo.y), a[7]); a[7] = fma(float(xv[23]), float(hi.y), a[7]); }
  { const uint r1 = ((e[0] << 20u) | (e[1] >> 12u)) * 0x1CBE79B1u; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[3] = fma(float(xv[8]), float(lo.x), a[3]); a[3] = fma(float(xv[9]), float(hi.x), a[3]); a[3] = fma(float(xv[10]), float(lo.y), a[3]); a[3] = fma(float(xv[11]), float(hi.y), a[3]); a[7] = fma(float(xv[24]), float(lo.x), a[7]); a[7] = fma(float(xv[25]), float(hi.x), a[7]); a[7] = fma(float(xv[26]), float(lo.y), a[7]); a[7] = fma(float(xv[27]), float(hi.y), a[7]); }
  { const uint r1 = e[1] * 0xEF93FDEDu; const uint d = (r1 & 0x87878787u) * 0x11u + r1; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); a[3] = fma(float(xv[12]), float(lo.x), a[3]); a[3] = fma(float(xv[13]), float(hi.x), a[3]); a[3] = fma(float(xv[14]), float(lo.y), a[3]); a[3] = fma(float(xv[15]), float(hi.y), a[3]); a[7] = fma(float(xv[28]), float(lo.x), a[7]); a[7] = fma(float(xv[29]), float(hi.x), a[7]); a[7] = fma(float(xv[30]), float(lo.y), a[7]); a[7] = fma(float(xv[31]), float(hi.y), a[7]); }
}