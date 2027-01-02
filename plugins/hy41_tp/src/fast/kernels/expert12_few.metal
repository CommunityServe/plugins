// expert12_few: the experts' products of 1 to 8 rows from a pack without loss, 12 bits a number. The dealing is expert_few_gu.metal's: a SIMD
// group an output row of a slot, lane p the inputs 256 i + 8 p .. + 7; a row of a block of 32 rows by 64 inputs is 64 bytes of sign and
// mantissa and 32 bytes of codes. A code is the BF16 exponent less BASE; 15 marks an outlier, whose number stands in the row's list.
// The loop decodes a 15 as it stands, exponent BASE + 15 under the true sign and mantissa, and the lines behind it take that value out
// and put the number in. So a row without outliers pays two loads, and the sum of a row with some differs from the plain BF16 row's only
// in F32 rounding. GATED: the bank's rows are an expert's N gate rows, then its N up rows; clamp and SiLU as expert_few_gu.metal has them.
typedef bfloat T;
const uint lane = thread_index_in_simdgroup;
const uint n = thread_position_in_grid.y;
const uint slot = thread_position_in_grid.z;
const uint eid = inds[slot];
constexpr uint K = INNER, N = OUTER, KG = K / 64, IT = K / 256, TILES = GATED ? 2 : 1;
const device T* xr = x + size_t(GATED ? slot / TOPK : slot) * K;
// Every lane's bytes are asked for up front, and the tiles' chains run side by side, as the 4-bit text has it.
size_t side[TILES];
uint2 sm[TILES * IT];
uint codes[TILES * IT];
float4 acc[TILES];
#pragma clang loop unroll(full)
for (uint t = 0; t < TILES; ++t) {
  const uint r = t * N + n;
  // Block (r / 32, k / 64), in it row r % 32: the same lane returns four blocks later.
  side[t] = size_t(eid) * (TILES * N * KG) + (r / 32) * (32 * KG) + (lane / 8) * 32 + r % 32;
  #pragma clang loop unroll(full)
  for (uint i = 0; i < IT; ++i) {
    sm[t * IT + i] = *(const device uint2*)(sign_mant + (side[t] + i * 128) * 64 + (lane % 8) * 8);
    codes[t * IT + i] = *(const device uint*)(exps + (side[t] + i * 128) * 32 + (lane % 8) * 4);
  }
  acc[t] = float4(0.0f);
}
#pragma clang loop unroll(full)
for (uint i = 0; i < IT; ++i) {
  const device T* xp = xr + i * 256 + lane * 8;
  const float4 x0 = float4(*(const device vec<T, 4>*)xp), x1 = float4(*(const device vec<T, 4>*)(xp + 4));
  #pragma clang loop unroll(full)
  for (uint t = 0; t < TILES; ++t) {
    const uint2 s = sm[t * IT + i];
    const uint c = codes[t * IT + i];
    const uint4 s0 = uint4(as_type<uchar4>(s.x)), s1 = uint4(as_type<uchar4>(s.y));
    const uint4 e0 = uint4(c, c >> 4, c >> 8, c >> 12) & 15u, e1 = uint4(c >> 16, c >> 20, c >> 24, c >> 28) & 15u;
    const float4 w0 = as_type<float4>((s0 & 0x80u) << 24 | ((e0 << 23) + (uint(BASE) << 23)) | (s0 & 0x7fu) << 16);
    const float4 w1 = as_type<float4>((s1 & 0x80u) << 24 | ((e1 << 23) + (uint(BASE) << 23)) | (s1 & 0x7fu) << 16);
    acc[t] = fma(x1, w1, fma(x0, w0, acc[t]));
  }
}
#pragma clang loop unroll(full)
for (uint t = 0; t < TILES; ++t) {
  const uint row = eid * (TILES * N) + t * N + n;
  const uint end = offsets[row + 1];
  for (uint j = offsets[row] + lane; j < end; j += 32) {
    const uint v = uint(as_type<ushort>(escapes[j]));
    const float xv = float(xr[cols[j]]);
    acc[t].x = fma(xv, as_type<float>(v << 16), fma(-xv, as_type<float>((v & 0x807fu) << 16 | uint(BASE + 15) << 23), acc[t].x));
  }
}
const float first = simd_sum((acc[0].x + acc[0].y) + (acc[0].z + acc[0].w));
if constexpr (GATED) {
  const float second = simd_sum((acc[TILES - 1].x + acc[TILES - 1].y) + (acc[TILES - 1].z + acc[TILES - 1].w));
  if (lane == 0) {
    // The kit's BF16 rounds before clamping and before the product, as in expert_few_gu.metal.
    T gt = T(first);
    T ut = T(second);
    if constexpr (LIMIT > 0) {
      const T lim = T(LIMIT);
      const T nlim = T(-LIMIT);
      gt = gt > lim ? lim : gt;
      ut = ut < nlim ? nlim : ut;
      ut = ut > lim ? lim : ut;
    }
    const T sig = sigtab[as_type<ushort>(gt)];
    y[slot * N + n] = (gt * sig) * ut;
  }
} else if (lane == 0) {
  y[slot * N + n] = T(first);
}
