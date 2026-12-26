#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
// dec_moe_nax: a rank's experts on the matrix units, expert by expert. A simdgroup contracts up to 16 slots of one expert
// against 32 weight rows (16 gate rows and their up rows, or 32 down rows) over the whole of K. Each lane decodes its own part
// of the weight tile into registers, so there is no threadgroup memory and no barrier.
// K is summed in another order than `dec_moe_fp4_up` and `_down` sum it: rounding differs, the products do not.
//
// Of a chunk of 128 inputs a lane takes the 32 from 32 fx on (one load of codes and one scale), four a call. The
// activations follow the same split, so every product pairs the inputs it should. FETCH chunks' codes are loaded at once:
// two of mxfp4, one of mxfp8, are a weight row's whole cache line.

// Codes i and i + 4 of the e2m1 word `v` for the two i of call t (2 t, 2 t + 1), times their scale, exact in bf16: `f`
// carries the 2^14 the half placement leaves out.
inline void dec_nax_fp4(uint v, uint t, float f, thread bfloat* b) {
  const float2 p0 = float2(as_type<half2>(t == 0 ? (((v << 9) & 0x0E000E00u) | ((v << 12) & 0x80008000u)) : (((v << 1) & 0x0E000E00u) | ((v << 4) & 0x80008000u)))) * f;
  const float2 p1 = float2(as_type<half2>(t == 0 ? (((v << 5) & 0x0E000E00u) | ((v << 8) & 0x80008000u)) : (((v >> 3) & 0x0E000E00u) | (v & 0x80008000u)))) * f;
  b[0] = bfloat(p0.x);
  b[1] = bfloat(p0.y);
  b[2] = bfloat(p1.x);
  b[3] = bfloat(p1.y);
}

// e8m0 `e` as 2^(e - 127), times `lift`, the power of two the codes' placement leaves out.
inline float dec_nax_scale(uchar e, float lift) {
  return as_type<float>(e == 0 ? 0x400000u : (uint(e) << 23)) * lift;
}

// The sums of weight rows `row` + 0..15 (acc[0..7]) and `row` + HALF + 0..15 (acc[8..15]): elements 4 h + j of either half
// are the tile's slot fy + 8 h, weight row 4 fx + j. `xr`: the rows of x this lane's two slots read; a slot not `live` reads zeros.
template <bool SHARED, int K, int HALF, typename T>
inline void dec_nax_tile(const device uint32_t* w, const device uint8_t* sc, size_t row, const device T* x, thread const uint* xr, thread const bool* live, uint fx, uint fy, thread float* acc) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
  constexpr uint KQ = SHARED ? K / 16 : K / 32;  // uint4 a weight row
  constexpr int FETCH = SHARED ? 1 : 2;
  constexpr int Q = SHARED ? 2 : 1;              // uint4 a lane's 32 inputs
  // Weight row j of the lane: fy, fy + 8 and the same of the second half, all off one pointer.
  const device uint4* wp = (const device uint4*)w + (row + fy) * KQ + Q * fx;
  const device uint8_t* sp = sc + (row + fy) * (K / 32) + fx;
  constexpr uint JR[4] = {0, 8, uint(HALF), uint(HALF) + 8};
  const device uint4* xp[2] = {(const device uint4*)(x + size_t(xr[0]) * K) + 4 * fx, (const device uint4*)(x + size_t(xr[1]) * K) + 4 * fx};
#pragma unroll
  for (short e = 0; e < 16; ++e) c[e] = 0.0f;
  for (uint k0 = 0; k0 < uint(K) / 128; k0 += FETCH) {
    uint4 qs[FETCH][4][Q];
    uchar es[FETCH][4];
#pragma unroll
    for (uint g = 0; g < uint(FETCH); ++g) {
      if (K / 128 % FETCH != 0 && k0 + g >= uint(K) / 128) break;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int i = 0; i < Q; ++i) qs[g][r][i] = wp[JR[r] * KQ + 4 * Q * (k0 + g) + i];
        es[g][r] = sp[JR[r] * (K / 32) + 4 * (k0 + g)];
      }
    }
#pragma unroll
    for (uint g = 0; g < uint(FETCH); ++g) {
    if (K / 128 % FETCH != 0 && k0 + g >= uint(K) / 128) break;
    thread const uint4 (&q)[4][Q] = qs[g];
#pragma unroll
    for (int p = 0; p < 4; ++p) {  // eight inputs a load of x, two calls
      uint4 xv[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) xv[h] = live[h] ? xp[h][16 * (k0 + g) + p] : uint4(0);
#pragma unroll
      for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          // Inputs in the order the decode gives them: 0 4 1 5, then 2 6 3 7 (the shared expert's as they lie).
          const uint2 xw = SHARED ? (t == 0 ? xv[h].xy : xv[h].zw) : (t == 0 ? xv[h].xz : xv[h].yw);
          a[4 * h + 0] = as_type<T>(ushort(xw.x & 0xFFFFu));
          a[4 * h + (SHARED ? 1 : 2)] = as_type<T>(ushort(xw.x >> 16));
          a[4 * h + (SHARED ? 2 : 1)] = as_type<T>(ushort(xw.y & 0xFFFFu));
          a[4 * h + 3] = as_type<T>(ushort(xw.y >> 16));
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          T v[4];
          if constexpr (SHARED) {
            const float4 u = dec_up_e4m3x4(q[r][p >> 1][2 * (p & 1) + t]) * dec_nax_scale(es[g][r], 256.0f);
            v[0] = T(u.x);
            v[1] = T(u.y);
            v[2] = T(u.z);
            v[3] = T(u.w);
          } else {
            dec_nax_fp4(q[r][0][p], t, dec_nax_scale(es[g][r], 16384.0f), v);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) b[4 * r + e] = v[e];
        }
        op.run(a, b, c);
      }
    }
    }
  }
#pragma unroll
  for (short e = 0; e < 16; ++e) acc[e] = c[e];
}
