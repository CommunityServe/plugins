// Inkling 2, one row: the attention read ATT [H * HD] (T) times its output gate GATE [H * HD] f32, rounded to T as
// `gated` leaves it, then the output projection Y [1, 1, N] (T): an affine weight (FMT 3: BITS-bit rows of WQ in MLX's
// packing, group GS scales WS and biases WB of S) or a dense [N, K] weight of T (FMT 4). grid (32, N, 1), threadgroup
// (32, SGS, 1): a SIMD group owns one output row, a lane 16 inputs a sweep.
const uint lane = thread_index_in_simdgroup;
const uint n = thread_position_in_grid.y;
if constexpr (FMT == 5) {
  const device int8_t* i8row = (const device int8_t*)WQ + size_t(n) * K;
  float acc = 0.0f;
  for (uint kb = 0; kb < K; kb += 256u) {
    const uint k0 = kb + lane * 8u;
    const device vec<T, 4>* ap = (const device vec<T, 4>*)(ATT + k0);
    const device float4* gp = (const device float4*)(GATE + k0);
    const vec<T, 4> a0 = ap[0], a1 = ap[1];
    const float4 g0 = gp[0], g1 = gp[1];
    float v[8];
    v[0] = float(T(float(a0[0]) * g0.x)) * msv_ink2_splitmix_sign(k0 + 0u);
    v[1] = float(T(float(a0[1]) * g0.y)) * msv_ink2_splitmix_sign(k0 + 1u);
    v[2] = float(T(float(a0[2]) * g0.z)) * msv_ink2_splitmix_sign(k0 + 2u);
    v[3] = float(T(float(a0[3]) * g0.w)) * msv_ink2_splitmix_sign(k0 + 3u);
    v[4] = float(T(float(a1[0]) * g1.x)) * msv_ink2_splitmix_sign(k0 + 4u);
    v[5] = float(T(float(a1[1]) * g1.y)) * msv_ink2_splitmix_sign(k0 + 5u);
    v[6] = float(T(float(a1[2]) * g1.z)) * msv_ink2_splitmix_sign(k0 + 6u);
    v[7] = float(T(float(a1[3]) * g1.w)) * msv_ink2_splitmix_sign(k0 + 7u);
    msv_ink2_fwht32<256>(v, lane);
    const uint2 w2 = *(const device uint2*)(i8row + k0);
    const char4 c0 = as_type<char4>(w2.x);
    const char4 c1 = as_type<char4>(w2.y);
    acc += v[0] * float(c0.x) + v[1] * float(c0.y) + v[2] * float(c0.z) + v[3] * float(c0.w)
         + v[4] * float(c1.x) + v[5] * float(c1.y) + v[6] * float(c1.z) + v[7] * float(c1.w);
  }
  const float val = simd_sum(acc) * ((const device float*)WS)[n];
  if (lane == 0u) Y[n] = T(val);
  return;
}
constexpr uint WBR = K * BITS / 8;
constexpr uint SPR = K / GS;
const device uchar* arow = (const device uchar*)WQ + size_t(n) * WBR;
const device S* sa = (const device S*)WS + size_t(n) * SPR;
const device S* ba = (const device S*)WB + size_t(n) * SPR;
const device T* drow = (const device T*)WQ + size_t(n) * K;
float acc = 0.0f;
for (uint c = lane; c < K / 16; c += 32) {
  float xr[16];
  const device vec<T, 4>* ap = (const device vec<T, 4>*)(ATT + c * 16);
  const device float4* gp = (const device float4*)(GATE + c * 16);
  for (uint b = 0; b < 4; b++) {
    const vec<T, 4> a = ap[b];
    const float4 g = gp[b];
    const uint base = b * 4;
    xr[base + 0] = float(T(float(a[0]) * g.x));
    xr[base + 1] = float(T(float(a[1]) * g.y));
    xr[base + 2] = float(T(float(a[2]) * g.z));
    xr[base + 3] = float(T(float(a[3]) * g.w));
  }
  if (FMT == 3) {
    acc += msv_ink2_affine_chunk<S, BITS, GS>(arow, sa, ba, c, xr);
  } else {
    const device vec<T, 4>* dp = (const device vec<T, 4>*)(drow + c * 16);
    float d = 0.0f;
    for (uint b = 0; b < 4; b++) {
      const vec<T, 4> w = dp[b];
      const uint base = b * 4;
      d += float(w[0]) * xr[base + 0];
      d += float(w[1]) * xr[base + 1];
      d += float(w[2]) * xr[base + 2];
      d += float(w[3]) * xr[base + 3];
    }
    acc += d;
  }
}
const float v = simd_sum(acc);
if (lane == 0) Y[n] = T(v);
