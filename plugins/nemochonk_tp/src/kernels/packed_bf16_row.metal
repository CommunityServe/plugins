// Dense dot products over packed BF16 weights: lossless at BITS 3 and 4, rounded to a byte at 8. The sum order is the F32 head's, whatever M is.
// A wave holds 256 weights: lane l owns w[4l..4l+3] and w[128+4l..128+4l+3], the two steps the unpacked kernels give it.
const uint lane = thread_index_in_simdgroup;
const uint row = ROWS * (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup);
constexpr uint WAVES = K / 256;
constexpr uint ESC = (1u << BITS) - 1; // unused at 8
const uint base = uint(e_base) << 23;
float acc[ROWS * M] = {};
for (uint wv = 0; wv < WAVES; ++wv) {
    float4 a[2 * M];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const device XT* xw = x + size_t(m) * K + wv * 256 + lane * 4;
        a[2 * m] = float4(float(xw[0]), float(xw[1]), float(xw[2]), float(xw[3]));
        a[2 * m + 1] = float4(float(xw[128]), float(xw[129]), float(xw[130]), float(xw[131]));
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < ROWS; ++r) {
        const size_t wave = size_t(row + r) * WAVES + wv;
        const uint2 sm = reinterpret_cast<const device uint2*>(sign_mant)[wave * 32 + lane];
        float4 v[2];
        if (BITS == 8) {
            // A signed byte a value; `exps` holds a BF16 scale for each 64 values of the row.
            const device ushort* scale = reinterpret_cast<const device ushort*>(exps) + wave * 4 + lane / 16;
            v[0] = float4(as_type<char4>(sm.x)) * as_type<float>(uint(scale[0]) << 16);
            v[1] = float4(as_type<char4>(sm.y)) * as_type<float>(uint(scale[2]) << 16);
        } else {
            uint codes;
            if (BITS == 4) {
                codes = reinterpret_cast<const device uint*>(exps)[wave * 32 + lane];
            } else {
                const device uchar* p = exps + (wave * 32 + lane) * 3;
                codes = uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16;
            }
            const uint4 s0 = uint4(as_type<uchar4>(sm.x));
            const uint4 s1 = uint4(as_type<uchar4>(sm.y));
            const uint4 e0 = uint4(codes, codes >> BITS, codes >> (2 * BITS), codes >> (3 * BITS)) & ESC;
            const uint hi = codes >> (4 * BITS);
            const uint4 e1 = uint4(hi, hi >> BITS, hi >> (2 * BITS), hi >> (3 * BITS)) & ESC;
            v[0] = as_type<float4>((s0 & 0x80) << 24 | ((e0 << 23) + base) | (s0 & 0x7f) << 16);
            v[1] = as_type<float4>((s1 & 0x80) << 24 | ((e1 << 23) + base) | (s1 & 0x7f) << 16);
            const uint4 x0 = select(uint4(0), uint4(1), e0 == ESC);
            const uint4 x1 = select(uint4(0), uint4(1), e1 == ESC);
            const uint n = x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w;
            if (simd_any(n != 0)) {
                uint at = offsets[wave] + simd_prefix_exclusive_sum(n);
                if (n != 0) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) if (x0[i]) v[0][i] = as_type<float>(uint(escapes[at++]) << 16);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) if (x1[i]) v[1][i] = as_type<float>(uint(escapes[at++]) << 16);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                const float4 b = a[2 * m + h];
                const float4 q = v[h];
                acc[r * M + m] = fma(b.x, q.x, fma(b.y, q.y, fma(b.z, q.z, fma(b.w, q.w, acc[r * M + m]))));
            }
        }
    }
}
#pragma clang loop unroll(full)
for (uint r = 0; r < ROWS; ++r) {
    #pragma clang loop unroll(full)
    for (uint m = 0; m < M; ++m) {
        const float t = simd_sum(acc[r * M + m]);
        if (lane == 0) out[size_t(m) * N + row + r] = OT(t);
    }
}
#undef kernel
