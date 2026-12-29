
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
  float q4_0 = a[16];
  float q4_1 = a[17];
  float q4_2 = a[18];
  float q4_3 = a[19];
  float q5_0 = a[20];
  float q5_1 = a[21];
  float q5_2 = a[22];
  float q5_3 = a[23];
  float q6_0 = a[24];
  float q6_1 = a[25];
  float q6_2 = a[26];
  float q6_3 = a[27];
  float q7_0 = a[28];
  float q7_1 = a[29];
  float q7_2 = a[30];
  float q7_3 = a[31];
  float q8_0 = a[32];
  float q8_1 = a[33];
  float q8_2 = a[34];
  float q8_3 = a[35];
  float q9_0 = a[36];
  float q9_1 = a[37];
  float q9_2 = a[38];
  float q9_3 = a[39];
  float q10_0 = a[40];
  float q10_1 = a[41];
  float q10_2 = a[42];
  float q10_3 = a[43];
  float q11_0 = a[44];
  float q11_1 = a[45];
  float q11_2 = a[46];
  float q11_3 = a[47];
  float q12_0 = a[48];
  float q12_1 = a[49];
  float q12_2 = a[50];
  float q12_3 = a[51];
  float q13_0 = a[52];
  float q13_1 = a[53];
  float q13_2 = a[54];
  float q13_3 = a[55];
  float q14_0 = a[56];
  float q14_1 = a[57];
  float q14_2 = a[58];
  float q14_3 = a[59];
  float q15_0 = a[60];
  float q15_1 = a[61];
  float q15_2 = a[62];
  float q15_3 = a[63];
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 4; ++j) {
    { const uint xw = ((w0 << 8u) | (w1 >> 24u)); const uint ak = xw * 0xA4B0A0D3u; const uint bk = xw * 0xCA260199u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f0 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[0]), float(lo.x), q0_0); q0_0 = fma(float(xv[1]), float(hi.x), q0_0); q0_0 = fma(float(xv[2]), float(lo.y), q0_0); q0_0 = fma(float(xv[3]), float(hi.y), q0_0); q1_0 = fma(float(xv[16]), float(lo.x), q1_0); q1_0 = fma(float(xv[17]), float(hi.x), q1_0); q1_0 = fma(float(xv[18]), float(lo.y), q1_0); q1_0 = fma(float(xv[19]), float(hi.y), q1_0); q2_0 = fma(float(xv[32]), float(lo.x), q2_0); q2_0 = fma(float(xv[33]), float(hi.x), q2_0); q2_0 = fma(float(xv[34]), float(lo.y), q2_0); q2_0 = fma(float(xv[35]), float(hi.y), q2_0); q3_0 = fma(float(xv[48]), float(lo.x), q3_0); q3_0 = fma(float(xv[49]), float(hi.x), q3_0); q3_0 = fma(float(xv[50]), float(lo.y), q3_0); q3_0 = fma(float(xv[51]), float(hi.y), q3_0); q4_0 = fma(float(xv[64]), float(lo.x), q4_0); q4_0 = fma(float(xv[65]), float(hi.x), q4_0); q4_0 = fma(float(xv[66]), float(lo.y), q4_0); q4_0 = fma(float(xv[67]), float(hi.y), q4_0); q5_0 = fma(float(xv[80]), float(lo.x), q5_0); q5_0 = fma(float(xv[81]), float(hi.x), q5_0); q5_0 = fma(float(xv[82]), float(lo.y), q5_0); q5_0 = fma(float(xv[83]), float(hi.y), q5_0); q6_0 = fma(float(xv[96]), float(lo.x), q6_0); q6_0 = fma(float(xv[97]), float(hi.x), q6_0); q6_0 = fma(float(xv[98]), float(lo.y), q6_0); q6_0 = fma(float(xv[99]), float(hi.y), q6_0); q7_0 = fma(float(xv[112]), float(lo.x), q7_0); q7_0 = fma(float(xv[113]), float(hi.x), q7_0); q7_0 = fma(float(xv[114]), float(lo.y), q7_0); q7_0 = fma(float(xv[115]), float(hi.y), q7_0); q8_0 = fma(float(xv[128]), float(lo.x), q8_0); q8_0 = fma(float(xv[129]), float(hi.x), q8_0); q8_0 = fma(float(xv[130]), float(lo.y), q8_0); q8_0 = fma(float(xv[131]), float(hi.y), q8_0); q9_0 = fma(float(xv[144]), float(lo.x), q9_0); q9_0 = fma(float(xv[145]), float(hi.x), q9_0); q9_0 = fma(float(xv[146]), float(lo.y), q9_0); q9_0 = fma(float(xv[147]), float(hi.y), q9_0); q10_0 = fma(float(xv[160]), float(lo.x), q10_0); q10_0 = fma(float(xv[161]), float(hi.x), q10_0); q10_0 = fma(float(xv[162]), float(lo.y), q10_0); q10_0 = fma(float(xv[163]), float(hi.y), q10_0); q11_0 = fma(float(xv[176]), float(lo.x), q11_0); q11_0 = fma(float(xv[177]), float(hi.x), q11_0); q11_0 = fma(float(xv[178]), float(lo.y), q11_0); q11_0 = fma(float(xv[179]), float(hi.y), q11_0); q12_0 = fma(float(xv[192]), float(lo.x), q12_0); q12_0 = fma(float(xv[193]), float(hi.x), q12_0); q12_0 = fma(float(xv[194]), float(lo.y), q12_0); q12_0 = fma(float(xv[195]), float(hi.y), q12_0); q13_0 = fma(float(xv[208]), float(lo.x), q13_0); q13_0 = fma(float(xv[209]), float(hi.x), q13_0); q13_0 = fma(float(xv[210]), float(lo.y), q13_0); q13_0 = fma(float(xv[211]), float(hi.y), q13_0); q14_0 = fma(float(xv[224]), float(lo.x), q14_0); q14_0 = fma(float(xv[225]), float(hi.x), q14_0); q14_0 = fma(float(xv[226]), float(lo.y), q14_0); q14_0 = fma(float(xv[227]), float(hi.y), q14_0); q15_0 = fma(float(xv[240]), float(lo.x), q15_0); q15_0 = fma(float(xv[241]), float(hi.x), q15_0); q15_0 = fma(float(xv[242]), float(lo.y), q15_0); q15_0 = fma(float(xv[243]), float(hi.y), q15_0); }
    { const uint xw = ((w0 << 16u) | (w1 >> 16u)); const uint ak = xw * 0x56A38BFBu; const uint bk = xw * 0xE0A3BAE7u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f0 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[4]), float(lo.x), q0_0); q0_0 = fma(float(xv[5]), float(hi.x), q0_0); q0_0 = fma(float(xv[6]), float(lo.y), q0_0); q0_0 = fma(float(xv[7]), float(hi.y), q0_0); q1_0 = fma(float(xv[20]), float(lo.x), q1_0); q1_0 = fma(float(xv[21]), float(hi.x), q1_0); q1_0 = fma(float(xv[22]), float(lo.y), q1_0); q1_0 = fma(float(xv[23]), float(hi.y), q1_0); q2_0 = fma(float(xv[36]), float(lo.x), q2_0); q2_0 = fma(float(xv[37]), float(hi.x), q2_0); q2_0 = fma(float(xv[38]), float(lo.y), q2_0); q2_0 = fma(float(xv[39]), float(hi.y), q2_0); q3_0 = fma(float(xv[52]), float(lo.x), q3_0); q3_0 = fma(float(xv[53]), float(hi.x), q3_0); q3_0 = fma(float(xv[54]), float(lo.y), q3_0); q3_0 = fma(float(xv[55]), float(hi.y), q3_0); q4_0 = fma(float(xv[68]), float(lo.x), q4_0); q4_0 = fma(float(xv[69]), float(hi.x), q4_0); q4_0 = fma(float(xv[70]), float(lo.y), q4_0); q4_0 = fma(float(xv[71]), float(hi.y), q4_0); q5_0 = fma(float(xv[84]), float(lo.x), q5_0); q5_0 = fma(float(xv[85]), float(hi.x), q5_0); q5_0 = fma(float(xv[86]), float(lo.y), q5_0); q5_0 = fma(float(xv[87]), float(hi.y), q5_0); q6_0 = fma(float(xv[100]), float(lo.x), q6_0); q6_0 = fma(float(xv[101]), float(hi.x), q6_0); q6_0 = fma(float(xv[102]), float(lo.y), q6_0); q6_0 = fma(float(xv[103]), float(hi.y), q6_0); q7_0 = fma(float(xv[116]), float(lo.x), q7_0); q7_0 = fma(float(xv[117]), float(hi.x), q7_0); q7_0 = fma(float(xv[118]), float(lo.y), q7_0); q7_0 = fma(float(xv[119]), float(hi.y), q7_0); q8_0 = fma(float(xv[132]), float(lo.x), q8_0); q8_0 = fma(float(xv[133]), float(hi.x), q8_0); q8_0 = fma(float(xv[134]), float(lo.y), q8_0); q8_0 = fma(float(xv[135]), float(hi.y), q8_0); q9_0 = fma(float(xv[148]), float(lo.x), q9_0); q9_0 = fma(float(xv[149]), float(hi.x), q9_0); q9_0 = fma(float(xv[150]), float(lo.y), q9_0); q9_0 = fma(float(xv[151]), float(hi.y), q9_0); q10_0 = fma(float(xv[164]), float(lo.x), q10_0); q10_0 = fma(float(xv[165]), float(hi.x), q10_0); q10_0 = fma(float(xv[166]), float(lo.y), q10_0); q10_0 = fma(float(xv[167]), float(hi.y), q10_0); q11_0 = fma(float(xv[180]), float(lo.x), q11_0); q11_0 = fma(float(xv[181]), float(hi.x), q11_0); q11_0 = fma(float(xv[182]), float(lo.y), q11_0); q11_0 = fma(float(xv[183]), float(hi.y), q11_0); q12_0 = fma(float(xv[196]), float(lo.x), q12_0); q12_0 = fma(float(xv[197]), float(hi.x), q12_0); q12_0 = fma(float(xv[198]), float(lo.y), q12_0); q12_0 = fma(float(xv[199]), float(hi.y), q12_0); q13_0 = fma(float(xv[212]), float(lo.x), q13_0); q13_0 = fma(float(xv[213]), float(hi.x), q13_0); q13_0 = fma(float(xv[214]), float(lo.y), q13_0); q13_0 = fma(float(xv[215]), float(hi.y), q13_0); q14_0 = fma(float(xv[228]), float(lo.x), q14_0); q14_0 = fma(float(xv[229]), float(hi.x), q14_0); q14_0 = fma(float(xv[230]), float(lo.y), q14_0); q14_0 = fma(float(xv[231]), float(hi.y), q14_0); q15_0 = fma(float(xv[244]), float(lo.x), q15_0); q15_0 = fma(float(xv[245]), float(hi.x), q15_0); q15_0 = fma(float(xv[246]), float(lo.y), q15_0); q15_0 = fma(float(xv[247]), float(hi.y), q15_0); }
    { const uint xw = ((w0 << 24u) | (w1 >> 8u)); const uint ak = xw * 0x67BC822Du; const uint bk = xw * 0x30541CA5u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + (f1 & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[8]), float(lo.x), q0_0); q0_0 = fma(float(xv[9]), float(hi.x), q0_0); q0_0 = fma(float(xv[10]), float(lo.y), q0_0); q0_0 = fma(float(xv[11]), float(hi.y), q0_0); q1_0 = fma(float(xv[24]), float(lo.x), q1_0); q1_0 = fma(float(xv[25]), float(hi.x), q1_0); q1_0 = fma(float(xv[26]), float(lo.y), q1_0); q1_0 = fma(float(xv[27]), float(hi.y), q1_0); q2_0 = fma(float(xv[40]), float(lo.x), q2_0); q2_0 = fma(float(xv[41]), float(hi.x), q2_0); q2_0 = fma(float(xv[42]), float(lo.y), q2_0); q2_0 = fma(float(xv[43]), float(hi.y), q2_0); q3_0 = fma(float(xv[56]), float(lo.x), q3_0); q3_0 = fma(float(xv[57]), float(hi.x), q3_0); q3_0 = fma(float(xv[58]), float(lo.y), q3_0); q3_0 = fma(float(xv[59]), float(hi.y), q3_0); q4_0 = fma(float(xv[72]), float(lo.x), q4_0); q4_0 = fma(float(xv[73]), float(hi.x), q4_0); q4_0 = fma(float(xv[74]), float(lo.y), q4_0); q4_0 = fma(float(xv[75]), float(hi.y), q4_0); q5_0 = fma(float(xv[88]), float(lo.x), q5_0); q5_0 = fma(float(xv[89]), float(hi.x), q5_0); q5_0 = fma(float(xv[90]), float(lo.y), q5_0); q5_0 = fma(float(xv[91]), float(hi.y), q5_0); q6_0 = fma(float(xv[104]), float(lo.x), q6_0); q6_0 = fma(float(xv[105]), float(hi.x), q6_0); q6_0 = fma(float(xv[106]), float(lo.y), q6_0); q6_0 = fma(float(xv[107]), float(hi.y), q6_0); q7_0 = fma(float(xv[120]), float(lo.x), q7_0); q7_0 = fma(float(xv[121]), float(hi.x), q7_0); q7_0 = fma(float(xv[122]), float(lo.y), q7_0); q7_0 = fma(float(xv[123]), float(hi.y), q7_0); q8_0 = fma(float(xv[136]), float(lo.x), q8_0); q8_0 = fma(float(xv[137]), float(hi.x), q8_0); q8_0 = fma(float(xv[138]), float(lo.y), q8_0); q8_0 = fma(float(xv[139]), float(hi.y), q8_0); q9_0 = fma(float(xv[152]), float(lo.x), q9_0); q9_0 = fma(float(xv[153]), float(hi.x), q9_0); q9_0 = fma(float(xv[154]), float(lo.y), q9_0); q9_0 = fma(float(xv[155]), float(hi.y), q9_0); q10_0 = fma(float(xv[168]), float(lo.x), q10_0); q10_0 = fma(float(xv[169]), float(hi.x), q10_0); q10_0 = fma(float(xv[170]), float(lo.y), q10_0); q10_0 = fma(float(xv[171]), float(hi.y), q10_0); q11_0 = fma(float(xv[184]), float(lo.x), q11_0); q11_0 = fma(float(xv[185]), float(hi.x), q11_0); q11_0 = fma(float(xv[186]), float(lo.y), q11_0); q11_0 = fma(float(xv[187]), float(hi.y), q11_0); q12_0 = fma(float(xv[200]), float(lo.x), q12_0); q12_0 = fma(float(xv[201]), float(hi.x), q12_0); q12_0 = fma(float(xv[202]), float(lo.y), q12_0); q12_0 = fma(float(xv[203]), float(hi.y), q12_0); q13_0 = fma(float(xv[216]), float(lo.x), q13_0); q13_0 = fma(float(xv[217]), float(hi.x), q13_0); q13_0 = fma(float(xv[218]), float(lo.y), q13_0); q13_0 = fma(float(xv[219]), float(hi.y), q13_0); q14_0 = fma(float(xv[232]), float(lo.x), q14_0); q14_0 = fma(float(xv[233]), float(hi.x), q14_0); q14_0 = fma(float(xv[234]), float(lo.y), q14_0); q14_0 = fma(float(xv[235]), float(hi.y), q14_0); q15_0 = fma(float(xv[248]), float(lo.x), q15_0); q15_0 = fma(float(xv[249]), float(hi.x), q15_0); q15_0 = fma(float(xv[250]), float(lo.y), q15_0); q15_0 = fma(float(xv[251]), float(hi.y), q15_0); }
    { const uint xw = w1; const uint ak = xw * 0xED744423u; const uint bk = xw * 0x6764AA37u; const uint d = ((ak - 15u * ((ak >> 4u) & 0x0F0F0F0Fu) + (bk & 0x0F0F0F0Fu)) * 4u) + ((f1 >> 4u) & 0x0F0F0F0Fu) * 3u; const half2 lo = as_type<half2>(d & 0x00FF00FFu); const half2 hi = as_type<half2>((d >> 8u) & 0x00FF00FFu); q0_0 = fma(float(xv[12]), float(lo.x), q0_0); q0_0 = fma(float(xv[13]), float(hi.x), q0_0); q0_0 = fma(float(xv[14]), float(lo.y), q0_0); q0_0 = fma(float(xv[15]), float(hi.y), q0_0); q1_0 = fma(float(xv[28]), float(lo.x), q1_0); q1_0 = fma(float(xv[29]), float(hi.x), q1_0); q1_0 = fma(float(xv[30]), float(lo.y), q1_0); q1_0 = fma(float(xv[31]), float(hi.y), q1_0); q2_0 = fma(float(xv[44]), float(lo.x), q2_0); q2_0 = fma(float(xv[45]), float(hi.x), q2_0); q2_0 = fma(float(xv[46]), float(lo.y), q2_0); q2_0 = fma(float(xv[47]), float(hi.y), q2_0); q3_0 = fma(float(xv[60]), float(lo.x), q3_0); q3_0 = fma(float(xv[61]), float(hi.x), q3_0); q3_0 = fma(float(xv[62]), float(lo.y), q3_0); q3_0 = fma(float(xv[63]), float(hi.y), q3_0); q4_0 = fma(float(xv[76]), float(lo.x), q4_0); q4_0 = fma(float(xv[77]), float(hi.x), q4_0); q4_0 = fma(float(xv[78]), float(lo.y), q4_0); q4_0 = fma(float(xv[79]), float(hi.y), q4_0); q5_0 = fma(float(xv[92]), float(lo.x), q5_0); q5_0 = fma(float(xv[93]), float(hi.x), q5_0); q5_0 = fma(float(xv[94]), float(lo.y), q5_0); q5_0 = fma(float(xv[95]), float(hi.y), q5_0); q6_0 = fma(float(xv[108]), float(lo.x), q6_0); q6_0 = fma(float(xv[109]), float(hi.x), q6_0); q6_0 = fma(float(xv[110]), float(lo.y), q6_0); q6_0 = fma(float(xv[111]), float(hi.y), q6_0); q7_0 = fma(float(xv[124]), float(lo.x), q7_0); q7_0 = fma(float(xv[125]), float(hi.x), q7_0); q7_0 = fma(float(xv[126]), float(lo.y), q7_0); q7_0 = fma(float(xv[127]), float(hi.y), q7_0); q8_0 = fma(float(xv[140]), float(lo.x), q8_0); q8_0 = fma(float(xv[141]), float(hi.x), q8_0); q8_0 = fma(float(xv[142]), float(lo.y), q8_0); q8_0 = fma(float(xv[143]), float(hi.y), q8_0); q9_0 = fma(float(xv[156]), float(lo.x), q9_0); q9_0 = fma(float(xv[157]), float(hi.x), q9_0); q9_0 = fma(float(xv[158]), float(lo.y), q9_0); q9_0 = fma(float(xv[159]), float(hi.y), q9_0); q10_0 = fma(float(xv[172]), float(lo.x), q10_0); q10_0 = fma(float(xv[173]), float(hi.x), q10_0); q10_0 = fma(float(xv[174]), float(lo.y), q10_0); q10_0 = fma(float(xv[175]), float(hi.y), q10_0); q11_0 = fma(float(xv[188]), float(lo.x), q11_0); q11_0 = fma(float(xv[189]), float(hi.x), q11_0); q11_0 = fma(float(xv[190]), float(lo.y), q11_0); q11_0 = fma(float(xv[191]), float(hi.y), q11_0); q12_0 = fma(float(xv[204]), float(lo.x), q12_0); q12_0 = fma(float(xv[205]), float(hi.x), q12_0); q12_0 = fma(float(xv[206]), float(lo.y), q12_0); q12_0 = fma(float(xv[207]), float(hi.y), q12_0); q13_0 = fma(float(xv[220]), float(lo.x), q13_0); q13_0 = fma(float(xv[221]), float(hi.x), q13_0); q13_0 = fma(float(xv[222]), float(lo.y), q13_0); q13_0 = fma(float(xv[223]), float(hi.y), q13_0); q14_0 = fma(float(xv[236]), float(lo.x), q14_0); q14_0 = fma(float(xv[237]), float(hi.x), q14_0); q14_0 = fma(float(xv[238]), float(lo.y), q14_0); q14_0 = fma(float(xv[239]), float(hi.y), q14_0); q15_0 = fma(float(xv[252]), float(lo.x), q15_0); q15_0 = fma(float(xv[253]), float(hi.x), q15_0); q15_0 = fma(float(xv[254]), float(lo.y), q15_0); q15_0 = fma(float(xv[255]), float(hi.y), q15_0); }
    w0 = w1; w1 = w2; w2 = w3; w3 = w4; f0 = f2; f1 = f3; f2 = f4; f3 = f5; f4 = f6; f5 = f7; const float r0 = q0_0; q0_0 = q0_1; q0_1 = q0_2; q0_2 = q0_3; q0_3 = r0; const float r1 = q1_0; q1_0 = q1_1; q1_1 = q1_2; q1_2 = q1_3; q1_3 = r1; const float r2 = q2_0; q2_0 = q2_1; q2_1 = q2_2; q2_2 = q2_3; q2_3 = r2; const float r3 = q3_0; q3_0 = q3_1; q3_1 = q3_2; q3_2 = q3_3; q3_3 = r3; const float r4 = q4_0; q4_0 = q4_1; q4_1 = q4_2; q4_2 = q4_3; q4_3 = r4; const float r5 = q5_0; q5_0 = q5_1; q5_1 = q5_2; q5_2 = q5_3; q5_3 = r5; const float r6 = q6_0; q6_0 = q6_1; q6_1 = q6_2; q6_2 = q6_3; q6_3 = r6; const float r7 = q7_0; q7_0 = q7_1; q7_1 = q7_2; q7_2 = q7_3; q7_3 = r7; const float r8 = q8_0; q8_0 = q8_1; q8_1 = q8_2; q8_2 = q8_3; q8_3 = r8; const float r9 = q9_0; q9_0 = q9_1; q9_1 = q9_2; q9_2 = q9_3; q9_3 = r9; const float r10 = q10_0; q10_0 = q10_1; q10_1 = q10_2; q10_2 = q10_3; q10_3 = r10; const float r11 = q11_0; q11_0 = q11_1; q11_1 = q11_2; q11_2 = q11_3; q11_3 = r11; const float r12 = q12_0; q12_0 = q12_1; q12_1 = q12_2; q12_2 = q12_3; q12_3 = r12; const float r13 = q13_0; q13_0 = q13_1; q13_1 = q13_2; q13_2 = q13_3; q13_3 = r13; const float r14 = q14_0; q14_0 = q14_1; q14_1 = q14_2; q14_2 = q14_3; q14_3 = r14; const float r15 = q15_0; q15_0 = q15_1; q15_1 = q15_2; q15_2 = q15_3; q15_3 = r15;
  }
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
  a[16] = q4_0;
  a[17] = q4_1;
  a[18] = q4_2;
  a[19] = q4_3;
  a[20] = q5_0;
  a[21] = q5_1;
  a[22] = q5_2;
  a[23] = q5_3;
  a[24] = q6_0;
  a[25] = q6_1;
  a[26] = q6_2;
  a[27] = q6_3;
  a[28] = q7_0;
  a[29] = q7_1;
  a[30] = q7_2;
  a[31] = q7_3;
  a[32] = q8_0;
  a[33] = q8_1;
  a[34] = q8_2;
  a[35] = q8_3;
  a[36] = q9_0;
  a[37] = q9_1;
  a[38] = q9_2;
  a[39] = q9_3;
  a[40] = q10_0;
  a[41] = q10_1;
  a[42] = q10_2;
  a[43] = q10_3;
  a[44] = q11_0;
  a[45] = q11_1;
  a[46] = q11_2;
  a[47] = q11_3;
  a[48] = q12_0;
  a[49] = q12_1;
  a[50] = q12_2;
  a[51] = q12_3;
  a[52] = q13_0;
  a[53] = q13_1;
  a[54] = q13_2;
  a[55] = q13_3;
  a[56] = q14_0;
  a[57] = q14_1;
  a[58] = q14_2;
  a[59] = q14_3;
  a[60] = q15_0;
  a[61] = q15_1;
  a[62] = q15_2;
  a[63] = q15_3;
}