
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
  uint w0 = pv;
  uint w1 = e[4];
  uint w2 = e[5];
  uint w3 = e[6];
  uint w4 = e[7];
  uint f0 = c.x;
  uint f1 = c.y;
  uint f2 = c.z;
  uint f3 = c.w;
  uint f4 = e[0];
  uint f5 = e[1];
  uint f6 = e[2];
  uint f7 = e[3];
  float q0_0 = a[0];
  float q0_1 = a[1];
  float q0_2 = a[2];
  float q0_3 = a[3];
  float q1_0 = a[4];
  float q1_1 = a[5];
  float q1_2 = a[6];
  float q1_3 = a[7];
  float q2_0 = a[8];
  float q2_1 = a[9];
  float q2_2 = a[10];
  float q2_3 = a[11];
  float q3_0 = a[12];
  float q3_1 = a[13];
  float q3_2 = a[14];
  float q3_3 = a[15];
  { const uint xw = ((w0 << 8u) | (w1 >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f0 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[0]), float(lo.x), q0_0); q0_0 = fma(float(xv[1]), float(hi.x), q0_0); q0_0 = fma(float(xv[2]), float(lo.y), q0_0); q0_0 = fma(float(xv[3]), float(hi.y), q0_0); q1_0 = fma(float(xv[16]), float(lo.x), q1_0); q1_0 = fma(float(xv[17]), float(hi.x), q1_0); q1_0 = fma(float(xv[18]), float(lo.y), q1_0); q1_0 = fma(float(xv[19]), float(hi.y), q1_0); q2_0 = fma(float(xv[32]), float(lo.x), q2_0); q2_0 = fma(float(xv[33]), float(hi.x), q2_0); q2_0 = fma(float(xv[34]), float(lo.y), q2_0); q2_0 = fma(float(xv[35]), float(hi.y), q2_0); q3_0 = fma(float(xv[48]), float(lo.x), q3_0); q3_0 = fma(float(xv[49]), float(hi.x), q3_0); q3_0 = fma(float(xv[50]), float(lo.y), q3_0); q3_0 = fma(float(xv[51]), float(hi.y), q3_0); }
  { const uint xw = ((w0 << 16u) | (w1 >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f0 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[4]), float(lo.x), q0_0); q0_0 = fma(float(xv[5]), float(hi.x), q0_0); q0_0 = fma(float(xv[6]), float(lo.y), q0_0); q0_0 = fma(float(xv[7]), float(hi.y), q0_0); q1_0 = fma(float(xv[20]), float(lo.x), q1_0); q1_0 = fma(float(xv[21]), float(hi.x), q1_0); q1_0 = fma(float(xv[22]), float(lo.y), q1_0); q1_0 = fma(float(xv[23]), float(hi.y), q1_0); q2_0 = fma(float(xv[36]), float(lo.x), q2_0); q2_0 = fma(float(xv[37]), float(hi.x), q2_0); q2_0 = fma(float(xv[38]), float(lo.y), q2_0); q2_0 = fma(float(xv[39]), float(hi.y), q2_0); q3_0 = fma(float(xv[52]), float(lo.x), q3_0); q3_0 = fma(float(xv[53]), float(hi.x), q3_0); q3_0 = fma(float(xv[54]), float(lo.y), q3_0); q3_0 = fma(float(xv[55]), float(hi.y), q3_0); }
  { const uint xw = ((w0 << 24u) | (w1 >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f1 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[8]), float(lo.x), q0_0); q0_0 = fma(float(xv[9]), float(hi.x), q0_0); q0_0 = fma(float(xv[10]), float(lo.y), q0_0); q0_0 = fma(float(xv[11]), float(hi.y), q0_0); q1_0 = fma(float(xv[24]), float(lo.x), q1_0); q1_0 = fma(float(xv[25]), float(hi.x), q1_0); q1_0 = fma(float(xv[26]), float(lo.y), q1_0); q1_0 = fma(float(xv[27]), float(hi.y), q1_0); q2_0 = fma(float(xv[40]), float(lo.x), q2_0); q2_0 = fma(float(xv[41]), float(hi.x), q2_0); q2_0 = fma(float(xv[42]), float(lo.y), q2_0); q2_0 = fma(float(xv[43]), float(hi.y), q2_0); q3_0 = fma(float(xv[56]), float(lo.x), q3_0); q3_0 = fma(float(xv[57]), float(hi.x), q3_0); q3_0 = fma(float(xv[58]), float(lo.y), q3_0); q3_0 = fma(float(xv[59]), float(hi.y), q3_0); }
  { const uint xw = w1; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f1 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[12]), float(lo.x), q0_0); q0_0 = fma(float(xv[13]), float(hi.x), q0_0); q0_0 = fma(float(xv[14]), float(lo.y), q0_0); q0_0 = fma(float(xv[15]), float(hi.y), q0_0); q1_0 = fma(float(xv[28]), float(lo.x), q1_0); q1_0 = fma(float(xv[29]), float(hi.x), q1_0); q1_0 = fma(float(xv[30]), float(lo.y), q1_0); q1_0 = fma(float(xv[31]), float(hi.y), q1_0); q2_0 = fma(float(xv[44]), float(lo.x), q2_0); q2_0 = fma(float(xv[45]), float(hi.x), q2_0); q2_0 = fma(float(xv[46]), float(lo.y), q2_0); q2_0 = fma(float(xv[47]), float(hi.y), q2_0); q3_0 = fma(float(xv[60]), float(lo.x), q3_0); q3_0 = fma(float(xv[61]), float(hi.x), q3_0); q3_0 = fma(float(xv[62]), float(lo.y), q3_0); q3_0 = fma(float(xv[63]), float(hi.y), q3_0); }
  { const uint xw = ((w1 << 8u) | (w2 >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f2 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_1 = fma(float(xv[0]), float(lo.x), q0_1); q0_1 = fma(float(xv[1]), float(hi.x), q0_1); q0_1 = fma(float(xv[2]), float(lo.y), q0_1); q0_1 = fma(float(xv[3]), float(hi.y), q0_1); q1_1 = fma(float(xv[16]), float(lo.x), q1_1); q1_1 = fma(float(xv[17]), float(hi.x), q1_1); q1_1 = fma(float(xv[18]), float(lo.y), q1_1); q1_1 = fma(float(xv[19]), float(hi.y), q1_1); q2_1 = fma(float(xv[32]), float(lo.x), q2_1); q2_1 = fma(float(xv[33]), float(hi.x), q2_1); q2_1 = fma(float(xv[34]), float(lo.y), q2_1); q2_1 = fma(float(xv[35]), float(hi.y), q2_1); q3_1 = fma(float(xv[48]), float(lo.x), q3_1); q3_1 = fma(float(xv[49]), float(hi.x), q3_1); q3_1 = fma(float(xv[50]), float(lo.y), q3_1); q3_1 = fma(float(xv[51]), float(hi.y), q3_1); }
  { const uint xw = ((w1 << 16u) | (w2 >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f2 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_1 = fma(float(xv[4]), float(lo.x), q0_1); q0_1 = fma(float(xv[5]), float(hi.x), q0_1); q0_1 = fma(float(xv[6]), float(lo.y), q0_1); q0_1 = fma(float(xv[7]), float(hi.y), q0_1); q1_1 = fma(float(xv[20]), float(lo.x), q1_1); q1_1 = fma(float(xv[21]), float(hi.x), q1_1); q1_1 = fma(float(xv[22]), float(lo.y), q1_1); q1_1 = fma(float(xv[23]), float(hi.y), q1_1); q2_1 = fma(float(xv[36]), float(lo.x), q2_1); q2_1 = fma(float(xv[37]), float(hi.x), q2_1); q2_1 = fma(float(xv[38]), float(lo.y), q2_1); q2_1 = fma(float(xv[39]), float(hi.y), q2_1); q3_1 = fma(float(xv[52]), float(lo.x), q3_1); q3_1 = fma(float(xv[53]), float(hi.x), q3_1); q3_1 = fma(float(xv[54]), float(lo.y), q3_1); q3_1 = fma(float(xv[55]), float(hi.y), q3_1); }
  { const uint xw = ((w1 << 24u) | (w2 >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f3 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_1 = fma(float(xv[8]), float(lo.x), q0_1); q0_1 = fma(float(xv[9]), float(hi.x), q0_1); q0_1 = fma(float(xv[10]), float(lo.y), q0_1); q0_1 = fma(float(xv[11]), float(hi.y), q0_1); q1_1 = fma(float(xv[24]), float(lo.x), q1_1); q1_1 = fma(float(xv[25]), float(hi.x), q1_1); q1_1 = fma(float(xv[26]), float(lo.y), q1_1); q1_1 = fma(float(xv[27]), float(hi.y), q1_1); q2_1 = fma(float(xv[40]), float(lo.x), q2_1); q2_1 = fma(float(xv[41]), float(hi.x), q2_1); q2_1 = fma(float(xv[42]), float(lo.y), q2_1); q2_1 = fma(float(xv[43]), float(hi.y), q2_1); q3_1 = fma(float(xv[56]), float(lo.x), q3_1); q3_1 = fma(float(xv[57]), float(hi.x), q3_1); q3_1 = fma(float(xv[58]), float(lo.y), q3_1); q3_1 = fma(float(xv[59]), float(hi.y), q3_1); }
  { const uint xw = w2; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f3 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_1 = fma(float(xv[12]), float(lo.x), q0_1); q0_1 = fma(float(xv[13]), float(hi.x), q0_1); q0_1 = fma(float(xv[14]), float(lo.y), q0_1); q0_1 = fma(float(xv[15]), float(hi.y), q0_1); q1_1 = fma(float(xv[28]), float(lo.x), q1_1); q1_1 = fma(float(xv[29]), float(hi.x), q1_1); q1_1 = fma(float(xv[30]), float(lo.y), q1_1); q1_1 = fma(float(xv[31]), float(hi.y), q1_1); q2_1 = fma(float(xv[44]), float(lo.x), q2_1); q2_1 = fma(float(xv[45]), float(hi.x), q2_1); q2_1 = fma(float(xv[46]), float(lo.y), q2_1); q2_1 = fma(float(xv[47]), float(hi.y), q2_1); q3_1 = fma(float(xv[60]), float(lo.x), q3_1); q3_1 = fma(float(xv[61]), float(hi.x), q3_1); q3_1 = fma(float(xv[62]), float(lo.y), q3_1); q3_1 = fma(float(xv[63]), float(hi.y), q3_1); }
  { const uint xw = ((w2 << 8u) | (w3 >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f4 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_2 = fma(float(xv[0]), float(lo.x), q0_2); q0_2 = fma(float(xv[1]), float(hi.x), q0_2); q0_2 = fma(float(xv[2]), float(lo.y), q0_2); q0_2 = fma(float(xv[3]), float(hi.y), q0_2); q1_2 = fma(float(xv[16]), float(lo.x), q1_2); q1_2 = fma(float(xv[17]), float(hi.x), q1_2); q1_2 = fma(float(xv[18]), float(lo.y), q1_2); q1_2 = fma(float(xv[19]), float(hi.y), q1_2); q2_2 = fma(float(xv[32]), float(lo.x), q2_2); q2_2 = fma(float(xv[33]), float(hi.x), q2_2); q2_2 = fma(float(xv[34]), float(lo.y), q2_2); q2_2 = fma(float(xv[35]), float(hi.y), q2_2); q3_2 = fma(float(xv[48]), float(lo.x), q3_2); q3_2 = fma(float(xv[49]), float(hi.x), q3_2); q3_2 = fma(float(xv[50]), float(lo.y), q3_2); q3_2 = fma(float(xv[51]), float(hi.y), q3_2); }
  { const uint xw = ((w2 << 16u) | (w3 >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f4 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_2 = fma(float(xv[4]), float(lo.x), q0_2); q0_2 = fma(float(xv[5]), float(hi.x), q0_2); q0_2 = fma(float(xv[6]), float(lo.y), q0_2); q0_2 = fma(float(xv[7]), float(hi.y), q0_2); q1_2 = fma(float(xv[20]), float(lo.x), q1_2); q1_2 = fma(float(xv[21]), float(hi.x), q1_2); q1_2 = fma(float(xv[22]), float(lo.y), q1_2); q1_2 = fma(float(xv[23]), float(hi.y), q1_2); q2_2 = fma(float(xv[36]), float(lo.x), q2_2); q2_2 = fma(float(xv[37]), float(hi.x), q2_2); q2_2 = fma(float(xv[38]), float(lo.y), q2_2); q2_2 = fma(float(xv[39]), float(hi.y), q2_2); q3_2 = fma(float(xv[52]), float(lo.x), q3_2); q3_2 = fma(float(xv[53]), float(hi.x), q3_2); q3_2 = fma(float(xv[54]), float(lo.y), q3_2); q3_2 = fma(float(xv[55]), float(hi.y), q3_2); }
  { const uint xw = ((w2 << 24u) | (w3 >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f5 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_2 = fma(float(xv[8]), float(lo.x), q0_2); q0_2 = fma(float(xv[9]), float(hi.x), q0_2); q0_2 = fma(float(xv[10]), float(lo.y), q0_2); q0_2 = fma(float(xv[11]), float(hi.y), q0_2); q1_2 = fma(float(xv[24]), float(lo.x), q1_2); q1_2 = fma(float(xv[25]), float(hi.x), q1_2); q1_2 = fma(float(xv[26]), float(lo.y), q1_2); q1_2 = fma(float(xv[27]), float(hi.y), q1_2); q2_2 = fma(float(xv[40]), float(lo.x), q2_2); q2_2 = fma(float(xv[41]), float(hi.x), q2_2); q2_2 = fma(float(xv[42]), float(lo.y), q2_2); q2_2 = fma(float(xv[43]), float(hi.y), q2_2); q3_2 = fma(float(xv[56]), float(lo.x), q3_2); q3_2 = fma(float(xv[57]), float(hi.x), q3_2); q3_2 = fma(float(xv[58]), float(lo.y), q3_2); q3_2 = fma(float(xv[59]), float(hi.y), q3_2); }
  { const uint xw = w3; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f5 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_2 = fma(float(xv[12]), float(lo.x), q0_2); q0_2 = fma(float(xv[13]), float(hi.x), q0_2); q0_2 = fma(float(xv[14]), float(lo.y), q0_2); q0_2 = fma(float(xv[15]), float(hi.y), q0_2); q1_2 = fma(float(xv[28]), float(lo.x), q1_2); q1_2 = fma(float(xv[29]), float(hi.x), q1_2); q1_2 = fma(float(xv[30]), float(lo.y), q1_2); q1_2 = fma(float(xv[31]), float(hi.y), q1_2); q2_2 = fma(float(xv[44]), float(lo.x), q2_2); q2_2 = fma(float(xv[45]), float(hi.x), q2_2); q2_2 = fma(float(xv[46]), float(lo.y), q2_2); q2_2 = fma(float(xv[47]), float(hi.y), q2_2); q3_2 = fma(float(xv[60]), float(lo.x), q3_2); q3_2 = fma(float(xv[61]), float(hi.x), q3_2); q3_2 = fma(float(xv[62]), float(lo.y), q3_2); q3_2 = fma(float(xv[63]), float(hi.y), q3_2); }
  { const uint xw = ((w3 << 8u) | (w4 >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f6 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_3 = fma(float(xv[0]), float(lo.x), q0_3); q0_3 = fma(float(xv[1]), float(hi.x), q0_3); q0_3 = fma(float(xv[2]), float(lo.y), q0_3); q0_3 = fma(float(xv[3]), float(hi.y), q0_3); q1_3 = fma(float(xv[16]), float(lo.x), q1_3); q1_3 = fma(float(xv[17]), float(hi.x), q1_3); q1_3 = fma(float(xv[18]), float(lo.y), q1_3); q1_3 = fma(float(xv[19]), float(hi.y), q1_3); q2_3 = fma(float(xv[32]), float(lo.x), q2_3); q2_3 = fma(float(xv[33]), float(hi.x), q2_3); q2_3 = fma(float(xv[34]), float(lo.y), q2_3); q2_3 = fma(float(xv[35]), float(hi.y), q2_3); q3_3 = fma(float(xv[48]), float(lo.x), q3_3); q3_3 = fma(float(xv[49]), float(hi.x), q3_3); q3_3 = fma(float(xv[50]), float(lo.y), q3_3); q3_3 = fma(float(xv[51]), float(hi.y), q3_3); }
  { const uint xw = ((w3 << 16u) | (w4 >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f6 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_3 = fma(float(xv[4]), float(lo.x), q0_3); q0_3 = fma(float(xv[5]), float(hi.x), q0_3); q0_3 = fma(float(xv[6]), float(lo.y), q0_3); q0_3 = fma(float(xv[7]), float(hi.y), q0_3); q1_3 = fma(float(xv[20]), float(lo.x), q1_3); q1_3 = fma(float(xv[21]), float(hi.x), q1_3); q1_3 = fma(float(xv[22]), float(lo.y), q1_3); q1_3 = fma(float(xv[23]), float(hi.y), q1_3); q2_3 = fma(float(xv[36]), float(lo.x), q2_3); q2_3 = fma(float(xv[37]), float(hi.x), q2_3); q2_3 = fma(float(xv[38]), float(lo.y), q2_3); q2_3 = fma(float(xv[39]), float(hi.y), q2_3); q3_3 = fma(float(xv[52]), float(lo.x), q3_3); q3_3 = fma(float(xv[53]), float(hi.x), q3_3); q3_3 = fma(float(xv[54]), float(lo.y), q3_3); q3_3 = fma(float(xv[55]), float(hi.y), q3_3); }
  { const uint xw = ((w3 << 24u) | (w4 >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f7 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_3 = fma(float(xv[8]), float(lo.x), q0_3); q0_3 = fma(float(xv[9]), float(hi.x), q0_3); q0_3 = fma(float(xv[10]), float(lo.y), q0_3); q0_3 = fma(float(xv[11]), float(hi.y), q0_3); q1_3 = fma(float(xv[24]), float(lo.x), q1_3); q1_3 = fma(float(xv[25]), float(hi.x), q1_3); q1_3 = fma(float(xv[26]), float(lo.y), q1_3); q1_3 = fma(float(xv[27]), float(hi.y), q1_3); q2_3 = fma(float(xv[40]), float(lo.x), q2_3); q2_3 = fma(float(xv[41]), float(hi.x), q2_3); q2_3 = fma(float(xv[42]), float(lo.y), q2_3); q2_3 = fma(float(xv[43]), float(hi.y), q2_3); q3_3 = fma(float(xv[56]), float(lo.x), q3_3); q3_3 = fma(float(xv[57]), float(hi.x), q3_3); q3_3 = fma(float(xv[58]), float(lo.y), q3_3); q3_3 = fma(float(xv[59]), float(hi.y), q3_3); }
  { const uint xw = w4; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f7 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_3 = fma(float(xv[12]), float(lo.x), q0_3); q0_3 = fma(float(xv[13]), float(hi.x), q0_3); q0_3 = fma(float(xv[14]), float(lo.y), q0_3); q0_3 = fma(float(xv[15]), float(hi.y), q0_3); q1_3 = fma(float(xv[28]), float(lo.x), q1_3); q1_3 = fma(float(xv[29]), float(hi.x), q1_3); q1_3 = fma(float(xv[30]), float(lo.y), q1_3); q1_3 = fma(float(xv[31]), float(hi.y), q1_3); q2_3 = fma(float(xv[44]), float(lo.x), q2_3); q2_3 = fma(float(xv[45]), float(hi.x), q2_3); q2_3 = fma(float(xv[46]), float(lo.y), q2_3); q2_3 = fma(float(xv[47]), float(hi.y), q2_3); q3_3 = fma(float(xv[60]), float(lo.x), q3_3); q3_3 = fma(float(xv[61]), float(hi.x), q3_3); q3_3 = fma(float(xv[62]), float(lo.y), q3_3); q3_3 = fma(float(xv[63]), float(hi.y), q3_3); }
  a[0] = q0_0;
  a[1] = q0_1;
  a[2] = q0_2;
  a[3] = q0_3;
  a[4] = q1_0;
  a[5] = q1_1;
  a[6] = q1_2;
  a[7] = q1_3;
  a[8] = q2_0;
  a[9] = q2_1;
  a[10] = q2_2;
  a[11] = q2_3;
  a[12] = q3_0;
  a[13] = q3_1;
  a[14] = q3_2;
  a[15] = q3_3;
}