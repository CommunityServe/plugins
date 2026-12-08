// Chunk `c` (16 values) of one packed expert row against x, as a float. FMT 0 = NVFP4 (e2m1 nibbles, an e4m3 scale
// per 16), 1 = MXFP4 (an e8m0 scale per 32), 2 = MXFP8 (e4m3 bytes, an e8m0 scale per 32). `row` is the row's
// words, `srow` its scales.
inline float msv_ink2_chunk(int fmt, const device uint* row, const device uchar* srow, uint c, thread const float* x) {
  if (fmt == 2) {
    const uint4 q = ((const device uint4*)row)[c];
    const uint words[4] = {q.x, q.y, q.z, q.w};
    float d = 0.0f;
    for (int i = 0; i < 4; ++i) {
      const float2 lo = mlxserve_e4m3x2(words[i]);
      const float2 hi = mlxserve_e4m3x2(words[i] >> 8);
      d += x[4 * i] * lo.x + x[4 * i + 1] * hi.x + x[4 * i + 2] * lo.y + x[4 * i + 3] * hi.y;
    }
    const uint e = uint(srow[c / 2]);
    // The byte decode leaves 2^8 out.
    return d * as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
  }
  const float d = mlxserve_fp4_dot16(((const device uint2*)row)[c], x);
  const uint b = uint(srow[fmt == 0 ? c : c / 2]);
  const float s = fmt == 0 ? mlxserve_fp4_e4m3_x2m8(b) : as_type<float>(b == 0u ? 0x400000u : (b << 23)) * 0.00390625f;
  // The nibble and scale decodes leave 2^14 and 2^8 out.
  return d * s * 4194304.0f;
}

// Chunk `c` (16 values) of one affine row against x: scale * sum(q x) + bias * sum(x) over the chunk's group. The row's
// BITS-bit values are one little-endian bit stream (MLX's packing at every width), so a chunk is BITS ushorts; `srow`
// and `brow` hold its group scales and biases (S).
template <typename S, int BITS, int GS>
inline float msv_ink2_affine_chunk(const device uchar* row, const device S* srow, const device S* brow, uint c, thread const float* x) {
  float qx = 0.0f, sx = 0.0f;
  if constexpr (BITS == 8) {
    const device uchar4* p4 = (const device uchar4*)(row + c * 16);
    for (int b = 0; b < 4; ++b) {
      const uchar4 q = p4[b];
      const int base = b * 4;
      qx += float(q.x) * x[base + 0]; sx += x[base + 0];
      qx += float(q.y) * x[base + 1]; sx += x[base + 1];
      qx += float(q.z) * x[base + 2]; sx += x[base + 2];
      qx += float(q.w) * x[base + 3]; sx += x[base + 3];
    }
  } else if constexpr (BITS == 4) {
    const uint2 q = *(const device uint2*)(row + c * 8u);
    const uint words[2] = {q.x, q.y};
    for (int j = 0; j < 2; ++j) {
      uint w = words[j];
      const int b = j * 8;
      for (int i = 0; i < 8; ++i) {
        qx += float(w & 0xfu) * x[b + i];
        sx += x[b + i];
        w >>= 4;
      }
    }
  } else {
    const device ushort* p = (const device ushort*)(row + c * 2 * BITS);
    ulong lo = 0, hi = 0;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(p[i]);
      if (16 * i < 64) lo |= v << (16 * i); else hi |= v << (16 * i - 64);
    }
    for (int i = 0; i < 16; ++i) {
      const int off = i * BITS;
      const ulong w = off + BITS <= 64 ? lo >> off : (off >= 64 ? hi >> (off - 64) : ((lo >> off) | (hi << (64 - off))));
      qx += float(w & ((1ul << BITS) - 1ul)) * x[i];
      sx += x[i];
    }
  }
  const uint g = (c * 16) / GS;
  return float(srow[g]) * qx + float(brow[g]) * sx;
}

// Chunk `c` (16 values) decoded into four half4 vectors and the float scale (and bias, affine): the grouped kernels'
// form of `msv_ink2_chunk`, with no thread arrays.
inline void msv_ink2_decode16_v4(int fmt, const device uint* row, const device uchar* srow, uint c,
                                 thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3,
                                 thread float& scale) {
  if (fmt == 2) {
    const uint4 q = ((const device uint4*)row)[c];
    const float2 a0 = mlxserve_e4m3x2(q.x), b0 = mlxserve_e4m3x2(q.x >> 8);
    const float2 a1 = mlxserve_e4m3x2(q.y), b1 = mlxserve_e4m3x2(q.y >> 8);
    const float2 a2 = mlxserve_e4m3x2(q.z), b2 = mlxserve_e4m3x2(q.z >> 8);
    const float2 a3 = mlxserve_e4m3x2(q.w), b3 = mlxserve_e4m3x2(q.w >> 8);
    w0 = half4(half(a0.x), half(b0.x), half(a0.y), half(b0.y));
    w1 = half4(half(a1.x), half(b1.x), half(a1.y), half(b1.y));
    w2 = half4(half(a2.x), half(b2.x), half(a2.y), half(b2.y));
    w3 = half4(half(a3.x), half(b3.x), half(a3.y), half(b3.y));
    const uint e = uint(srow[c / 2]);
    scale = as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f;
    return;
  }
  const uint2 q = ((const device uint2*)row)[c];
  const uint vx0 = q.x, vx1 = q.x >> 4, vx2 = q.x >> 8, vx3 = q.x >> 12;
  const half2 px0 = as_type<half2>(((vx0 & 0x70007u) << 9) | ((vx0 & 0x80008u) << 12));
  const half2 px1 = as_type<half2>(((vx1 & 0x70007u) << 9) | ((vx1 & 0x80008u) << 12));
  const half2 px2 = as_type<half2>(((vx2 & 0x70007u) << 9) | ((vx2 & 0x80008u) << 12));
  const half2 px3 = as_type<half2>(((vx3 & 0x70007u) << 9) | ((vx3 & 0x80008u) << 12));
  w0 = half4(px0.x, px1.x, px2.x, px3.x);
  w1 = half4(px0.y, px1.y, px2.y, px3.y);
  const uint vy0 = q.y, vy1 = q.y >> 4, vy2 = q.y >> 8, vy3 = q.y >> 12;
  const half2 py0 = as_type<half2>(((vy0 & 0x70007u) << 9) | ((vy0 & 0x80008u) << 12));
  const half2 py1 = as_type<half2>(((vy1 & 0x70007u) << 9) | ((vy1 & 0x80008u) << 12));
  const half2 py2 = as_type<half2>(((vy2 & 0x70007u) << 9) | ((vy2 & 0x80008u) << 12));
  const half2 py3 = as_type<half2>(((vy3 & 0x70007u) << 9) | ((vy3 & 0x80008u) << 12));
  w2 = half4(py0.x, py1.x, py2.x, py3.x);
  w3 = half4(py0.y, py1.y, py2.y, py3.y);
  const uint b = uint(srow[fmt == 0 ? c : c / 2]);
  const float s = fmt == 0 ? mlxserve_fp4_e4m3_x2m8(b) : as_type<float>(b == 0u ? 0x400000u : (b << 23)) * 0.00390625f;
  scale = s * 4194304.0f;
}

template <typename S, int BITS, int GS>
inline void msv_ink2_decode16_affine_v4(const device uchar* row, const device S* srow, const device S* brow, uint c,
                                        thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3,
                                        thread float& scale, thread float& bias) {
  if constexpr (BITS == 8) {
    const device uchar4* p4 = (const device uchar4*)(row + c * 16);
    w0 = half4(p4[0]);
    w1 = half4(p4[1]);
    w2 = half4(p4[2]);
    w3 = half4(p4[3]);
  } else if constexpr (BITS == 4) {
    const uint2 q = *(const device uint2*)(row + c * 8u);
    w0 = half4(half(q.x & 0xfu), half((q.x >> 4) & 0xfu), half((q.x >> 8) & 0xfu), half((q.x >> 12) & 0xfu));
    w1 = half4(half((q.x >> 16) & 0xfu), half((q.x >> 20) & 0xfu), half((q.x >> 24) & 0xfu), half(q.x >> 28));
    w2 = half4(half(q.y & 0xfu), half((q.y >> 4) & 0xfu), half((q.y >> 8) & 0xfu), half((q.y >> 12) & 0xfu));
    w3 = half4(half((q.y >> 16) & 0xfu), half((q.y >> 20) & 0xfu), half((q.y >> 24) & 0xfu), half(q.y >> 28));
  } else {
    const device ushort* p = (const device ushort*)(row + c * 2 * BITS);
    ulong lo = 0, hi = 0;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(p[i]);
      if (16 * i < 64) lo |= v << (16 * i); else hi |= v << (16 * i - 64);
    }
    const ulong mask = (1ul << BITS) - 1ul;
    auto grab = [&](int i) -> half {
      const int off = i * BITS;
      const ulong q = off + BITS <= 64 ? lo >> off : (off >= 64 ? hi >> (off - 64) : ((lo >> off) | (hi << (64 - off))));
      return half(uint(q & mask));
    };
    w0 = half4(grab(0), grab(1), grab(2), grab(3));
    w1 = half4(grab(4), grab(5), grab(6), grab(7));
    w2 = half4(grab(8), grab(9), grab(10), grab(11));
    w3 = half4(grab(12), grab(13), grab(14), grab(15));
  }
  const uint g = (c * 16) / GS;
  scale = float(srow[g]);
  bias = float(brow[g]);
}

// Chunk at element `k` (16 signed int8 values) unpacked into four float4 vectors via a coalesced 128-bit load.
inline void msv_ink2_decode16_i8_f4(const device int8_t* row, uint k,
                                    thread float4& f0, thread float4& f1, thread float4& f2, thread float4& f3) {
  const uint4 q = *(const device uint4*)(row + k);
  const char4 c0 = as_type<char4>(q.x);
  const char4 c1 = as_type<char4>(q.y);
  const char4 c2 = as_type<char4>(q.z);
  const char4 c3 = as_type<char4>(q.w);
  f0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
  f1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
  f2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
  f3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
}

// Exact bit-for-bit splitmix64 sign matching turbonax w8a8_block_f64 / hint8_gemv.
inline float msv_ink2_splitmix_sign(uint k_idx) {
  ulong z = ulong(k_idx) + 0x9E3779B97F4A7C15ul;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
  z = z ^ (z >> 31);
  return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}

// In-register radix-2 FWHT across 32 lanes (H/32 elements per lane, 0 TG SRAM, 0 barriers).
template <int H>
inline void msv_ink2_fwht32(thread float* v, uint lane) {
  static_assert(H == 64 || H == 128 || H == 256, "H");
  constexpr int RR = H / 32;
#pragma clang loop unroll(full)
  for (int bit = 1; bit < H; bit <<= 1) {
    if (bit < RR) {
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        if ((r & bit) == 0) {
          const float p = v[r];
          const float q2 = v[r + bit];
          v[r] = p + q2;
          v[r + bit] = p - q2;
        }
      }
    } else {
      const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
      for (int r = 0; r < RR; ++r) {
        const float o = simd_shuffle_xor(v[r], lb);
        v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
      }
    }
  }
  const uint inv_bits = (H == 64) ? 0x3E000000u : ((H == 128) ? 0x3DB504F3u : 0x3D800000u);
  const float inv = as_type<float>(inv_bits);
#pragma clang loop unroll(full)
  for (int r = 0; r < RR; ++r) v[r] *= inv;
}

// In-register splitmix64 signs + radix-2 FWHT over 16 elements/lane across H/16 lanes in a sub-warp.
template <int H>
inline void msv_ink2_fwht16(thread float4& x0, thread float4& x1, thread float4& x2, thread float4& x3,
                            uint k0, uint sub) {
  static_assert(H == 64 || H == 128 || H == 256, "H");
  float v[16] = {
    x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
    x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w,
  };
#pragma clang loop unroll(full)
  for (int r = 0; r < 16; ++r) v[r] *= msv_ink2_splitmix_sign(k0 + uint(r));
#pragma clang loop unroll(full)
  for (int bit = 1; bit < 16; bit <<= 1) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 16; ++r) {
      if ((r & bit) == 0) {
        const float p = v[r];
        const float q2 = v[r + bit];
        v[r] = p + q2;
        v[r + bit] = p - q2;
      }
    }
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < 16; ++r) {
    const float o = simd_shuffle_xor(v[r], ushort(1));
    v[r] = (sub & 1u) != 0u ? o - v[r] : v[r] + o;
  }
#pragma clang loop unroll(full)
  for (int r = 0; r < 16; ++r) {
    const float o = simd_shuffle_xor(v[r], ushort(2));
    v[r] = (sub & 2u) != 0u ? o - v[r] : v[r] + o;
  }
  if constexpr (H >= 128) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 16; ++r) {
      const float o = simd_shuffle_xor(v[r], ushort(4));
      v[r] = (sub & 4u) != 0u ? o - v[r] : v[r] + o;
    }
  }
  if constexpr (H == 256) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 16; ++r) {
      const float o = simd_shuffle_xor(v[r], ushort(8));
      v[r] = (sub & 8u) != 0u ? o - v[r] : v[r] + o;
    }
  }
  const uint inv_bits = (H == 64) ? 0x3E000000u : ((H == 128) ? 0x3DB504F3u : 0x3D800000u);
  const float inv = as_type<float>(inv_bits);
  x0 = float4(v[0], v[1], v[2], v[3]) * inv;
  x1 = float4(v[4], v[5], v[6], v[7]) * inv;
  x2 = float4(v[8], v[9], v[10], v[11]) * inv;
  x3 = float4(v[12], v[13], v[14], v[15]) * inv;
}

#define MSV_INK2_SUM8(v) do { \
    (v) += simd_shuffle_xor((v), 4); \
    (v) += simd_shuffle_xor((v), 2); \
    (v) += simd_shuffle_xor((v), 1); \
} while (0)

#define MSV_INK2_LOAD_VEC16(PTR, X0, X1, X2, X3) do { \
    if constexpr (sizeof(T) == 2) { \
        const device uint4* _lv_xu = (const device uint4*)(PTR); \
        const uint4 _lv_u0 = _lv_xu[0]; \
        const uint4 _lv_u1 = _lv_xu[1]; \
        (X0) = float4(as_type<vec<T, 4>>(_lv_u0.xy)); \
        (X1) = float4(as_type<vec<T, 4>>(_lv_u0.zw)); \
        (X2) = float4(as_type<vec<T, 4>>(_lv_u1.xy)); \
        (X3) = float4(as_type<vec<T, 4>>(_lv_u1.zw)); \
    } else { \
        const device vec<T, 4>* _lv_xp = (const device vec<T, 4>*)(PTR); \
        (X0) = float4(_lv_xp[0]); \
        (X1) = float4(_lv_xp[1]); \
        (X2) = float4(_lv_xp[2]); \
        (X3) = float4(_lv_xp[3]); \
    } \
} while (0)

// Raw NVFP4 nibble bit-twiddle into four half4 vectors scaled by 2^-14.
#define MSV_INK2_DECODE16_FP4_H4_RAW(Q2, H0, H1, H2, H3) do { \
    const uint2 _dq2 = (Q2); \
    const uint _dvx0 = _dq2.x, _dvx1 = _dq2.x >> 4, _dvx2 = _dq2.x >> 8, _dvx3 = _dq2.x >> 12; \
    const half2 _dpx0 = as_type<half2>(((_dvx0 & 0x70007u) << 9) | ((_dvx0 & 0x80008u) << 12)); \
    const half2 _dpx1 = as_type<half2>(((_dvx1 & 0x70007u) << 9) | ((_dvx1 & 0x80008u) << 12)); \
    const half2 _dpx2 = as_type<half2>(((_dvx2 & 0x70007u) << 9) | ((_dvx2 & 0x80008u) << 12)); \
    const half2 _dpx3 = as_type<half2>(((_dvx3 & 0x70007u) << 9) | ((_dvx3 & 0x80008u) << 12)); \
    (H0) = half4(_dpx0.x, _dpx1.x, _dpx2.x, _dpx3.x); \
    (H1) = half4(_dpx0.y, _dpx1.y, _dpx2.y, _dpx3.y); \
    const uint _dvy0 = _dq2.y, _dvy1 = _dq2.y >> 4, _dvy2 = _dq2.y >> 8, _dvy3 = _dq2.y >> 12; \
    const half2 _dpy0 = as_type<half2>(((_dvy0 & 0x70007u) << 9) | ((_dvy0 & 0x80008u) << 12)); \
    const half2 _dpy1 = as_type<half2>(((_dvy1 & 0x70007u) << 9) | ((_dvy1 & 0x80008u) << 12)); \
    const half2 _dpy2 = as_type<half2>(((_dvy2 & 0x70007u) << 9) | ((_dvy2 & 0x80008u) << 12)); \
    const half2 _dpy3 = as_type<half2>(((_dvy3 & 0x70007u) << 9) | ((_dvy3 & 0x80008u) << 12)); \
    (H2) = half4(_dpy0.x, _dpy1.x, _dpy2.x, _dpy3.x); \
    (H3) = half4(_dpy0.y, _dpy1.y, _dpy2.y, _dpy3.y); \
} while (0)

// Exact-F32 NVFP4 decode leaving 2^-14 (nibbles) and 2^-8 (E4M3 scale) out; 2^22 is hoisted to epilogue.
#define MSV_INK2_DECODE16_FP4_F32(Q2, SB, F0, F1, F2, F3, SC_OUT) do { \
    half4 _df_h0, _df_h1, _df_h2, _df_h3; \
    MSV_INK2_DECODE16_FP4_H4_RAW(Q2, _df_h0, _df_h1, _df_h2, _df_h3); \
    (F0) = float4(_df_h0); (F1) = float4(_df_h1); (F2) = float4(_df_h2); (F3) = float4(_df_h3); \
    (SC_OUT) = mlxserve_fp4_e4m3_x2m8(uint(SB)); \
} while (0)

// Exact-FP16-nibble NVFP4 decode (2^14 folded into nibbles) leaving 2^8 = 256.0f hoisted to epilogue.
#define MSV_INK2_DECODE16_FP4_H4_SC16384(Q2, SB, H0, H1, H2, H3, SC_OUT) do { \
    half4 _ds_h0, _ds_h1, _ds_h2, _ds_h3; \
    MSV_INK2_DECODE16_FP4_H4_RAW(Q2, _ds_h0, _ds_h1, _ds_h2, _ds_h3); \
    (H0) = _ds_h0 * half(16384.0h); \
    (H1) = _ds_h1 * half(16384.0h); \
    (H2) = _ds_h2 * half(16384.0h); \
    (H3) = _ds_h3 * half(16384.0h); \
    (SC_OUT) = mlxserve_fp4_e4m3_x2m8(uint(SB)); \
} while (0)

// NVFP4 / MXFP4 decode into 2^-14 half4 weights with full 2^22 folded into SC_OUT.
#define MSV_INK2_DECODE16_FP4_U2(Q2, SB, FMT_V, W0, W1, W2, W3, SC_OUT) do { \
    MSV_INK2_DECODE16_FP4_H4_RAW(Q2, W0, W1, W2, W3); \
    const uint _du_sb = uint(SB); \
    const float _du_s = ((FMT_V) == 0) ? mlxserve_fp4_e4m3_x2m8(_du_sb) : as_type<float>(_du_sb == 0u ? 0x400000u : (_du_sb << 23)) * 0.00390625f; \
    (SC_OUT) = _du_s * 4194304.0f; \
} while (0)

// NVFP4 half4 decode with both 2^14 (nibbles) and 2^8 (scale) folded directly.
#define MSV_INK2_DECODE16_FP4_U2_H4(Q2, SB, W0, W1, W2, W3, SC_OUT) do { \
    MSV_INK2_DECODE16_FP4_H4_SC16384(Q2, SB, W0, W1, W2, W3, SC_OUT); \
    (SC_OUT) *= 256.0f; \
} while (0)
