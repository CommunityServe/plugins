// absorb for 1 to 4 rows on the vector units: out[r, h] = [q[r, h, 0:192] @ W_k[h], rope(q[r, h, 192:])]. A threadgroup is one head and
// 512 / PC of its columns; a lane takes 4 columns, the 192 inputs are split over IP parts that are added in order. Each row has its own
// chain, so its words do not depend on the rows beside it.
#pragma METAL fp contract(off)
constexpr int KEY = 192, HEAD = 256, PER_HEAD = 448, LAT = 512, ROT = 64, OUT = LAT + ROT;
constexpr int CG = LAT / PC, CW = CG / 4, IP = 256 / CW, IL = KEY / IP;
const int HQ = q_shape[1];
const int part = int(threadgroup_position_in_grid.x), h = int(threadgroup_position_in_grid.y), tid = int(thread_index_in_threadgroup);
const int cw = tid % CW, ip = tid / CW, i0 = ip * IL, gr = (part * CG + cw * 4) / 64;
threadgroup float4 sums[ROWS * 256];
#ifdef HY_BF16
const device bfloat4* wp = (const device bfloat4*)w + (size_t(h) * PER_HEAD + i0) * (LAT / 4) + part * CW + (cw);
#else
const device uint* cp = (const device uint*)w + (size_t(h) * PER_HEAD + i0) * (LAT / 4) + part * CW + cw;
const size_t s0 = (size_t(h) * PER_HEAD + i0) * (LAT / 64) + gr;
#endif
float4 acc[ROWS][2];
float shift[ROWS];
for (int r = 0; r < ROWS; ++r) { acc[r][0] = float4(0.0f); acc[r][1] = float4(0.0f); shift[r] = 0.0f; }
_Pragma("clang loop unroll(full)")
for (int i = 0; i < IL; ++i) {
#ifdef HY_BF16
  const float4 v = float4(wp[i * (LAT / 4)]);
  constexpr float sc = 1.0f, bi = 0.0f;
#else
  const uint c = cp[i * (LAT / 4)];
  const float4 v = float4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24));
  const float sc = float(s[s0 + i * (LAT / 64)]), bi = float(b[s0 + i * (LAT / 64)]);
#endif
  for (int r = 0; r < ROWS; ++r) {
    const float x = float(q[size_t(r) * HQ + h * HEAD + i0 + i]);
    acc[r][i & 1] = metal::fma(float4(x * sc), v, acc[r][i & 1]);
#ifndef HY_BF16
    shift[r] = metal::fma(x, bi, shift[r]);
#endif
  }
}
for (int r = 0; r < ROWS; ++r) sums[r * 256 + tid] = (acc[r][0] + acc[r][1]) + float4(shift[r]);
threadgroup_barrier(mem_flags::mem_threadgroup);
const size_t stride = size_t(HQ / HEAD) * OUT;
if (tid < CW) {
  for (int r = 0; r < ROWS; ++r) {
    float4 y = sums[r * 256 + tid];
    for (int p = 1; p < IP; ++p) y = y + sums[r * 256 + p * CW + tid];
    device bfloat* o = out + size_t(r) * stride + h * OUT + part * CG + tid * 4;
    for (int k = 0; k < 4; ++k) o[k] = bfloat(y[k]);
  }
}
if (part == 0) {
  for (int e = tid; e < ROWS * (ROT / 2); e += 256) {
    const int m = e / (ROT / 2), p = e % (ROT / 2);
    const device bfloat* x = q + (size_t(m) * HQ + h * HEAD + KEY + 2 * p);
    const float cs = rot[m * ROT + p], sn = rot[m * ROT + ROT / 2 + p];
    const float x0 = float(x[0]), x1 = float(x[1]);
    device bfloat* y = out + (size_t(m) * stride + h * OUT + LAT + 2 * p);
    y[0] = bfloat(metal::fma(x0, cs, -(x1 * sn)));
    y[1] = bfloat(metal::fma(x1, cs, x0 * sn));
  }
}
