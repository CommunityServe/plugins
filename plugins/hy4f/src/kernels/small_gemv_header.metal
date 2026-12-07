// The helpers of the small-M GEMV (small_gemv.metal, src/small_gemv.zig). EB is the element's bytes: 2 (bf16 or fp16);
// a 16-byte chunk holds E = 16 / EB elements.
#define SGEMV_UNROLL _Pragma("clang loop unroll(full)")

// The 16 bytes of a row from element E * c. A row whose length N is a multiple of E starts 16-byte aligned, so this is
// one 128-bit load; otherwise E guarded element loads, zero past the row's end (a zero adds nothing).
template <uint EB, uint N>
inline uint4 sgemv_load16(const device uchar* row, uint c) {
    constexpr uint E = 16u / EB;
    if (N % E == 0u) return reinterpret_cast<const device uint4*>(row)[c];
    const device ushort* r = reinterpret_cast<const device ushort*>(row);
    uint e[8];
    SGEMV_UNROLL for (uint j = 0; j < 8u; ++j) {
        const uint k = c * 8u + j;
        e[j] = k < N ? uint(r[k]) : 0u;
    }
    return uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16), e[4] | (e[5] << 16), e[6] | (e[7] << 16));
}

// The E f32 of a 16-byte chunk of bf16 (F16 0) or fp16 (F16 1), in element order (exact: a bf16 is the high half of its
// f32; an fp16 widens to f32 exactly, its subnormals f32 normals).
template <int F16>
inline void sgemv_unpack(uint4 q, thread float* f) {
    const uint u[4] = {q.x, q.y, q.z, q.w};
    SGEMV_UNROLL for (uint i = 0; i < 4u; ++i) {
        if (F16 == 1) {
            const float2 h = float2(as_type<half2>(u[i]));
            f[2 * i] = h.x;
            f[2 * i + 1] = h.y;
        } else {
            f[2 * i] = as_type<float>(u[i] << 16);
            f[2 * i + 1] = as_type<float>(u[i] & 0xffff0000u);
        }
    }
}

// v rounded to bf16 (to nearest, ties to even, as MLX's f32 -> bf16 cast; a NaN stays a quiet NaN) and widened back.
inline float sgemv_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return as_type<float>((u | 0x00400000u) & 0xffff0000u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xffff0000u);
}

// v rounded to fp16 (to nearest, ties to even, as MLX's f32 -> fp16 cast: Metal's float -> half conversion; past fp16's
// range an infinity, a NaN a NaN) and widened back.
inline float sgemv_f16(float v) {
    return float(half(v));
}
