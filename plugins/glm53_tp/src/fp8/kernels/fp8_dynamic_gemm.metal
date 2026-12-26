// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_gemm.metal at 467a3883e.
#pragma clang fp contract(off) reassociate(off)
// One SIMD group computes 16 rows by 32 outputs (16 gate + 16 up when fused).
// Runs are padded independently on the GPU. Scatter only live slots to their original rows.
const uint lane = thread_index_in_simdgroup;
const uint tile = thread_position_in_grid.z;
const uint base = thread_position_in_grid.y * (LIMIT ? 16 : 32);
const uint blocks = x_shape[1];
const uint n = w_shape[ROUTES ? 1 : 0];
uint expert = 0, start = tile * 16, end = x_shape[0];
if constexpr (ROUTES != 0) {
    uint hi = w_shape[0];
    if (tile >= uint(tiles[hi])) return;
    while (expert + 1 < hi) {
        const uint mid = (expert + hi) / 2;
        if (uint(tiles[mid]) <= tile) expert = mid;
        else hi = mid;
    }
    start = offs[expert] + (tile - tiles[expert]) * 16;
    end = offs[expert + 1];
}
const size_t first = size_t(expert) * n + base;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = ((lane >> 2) & 2) | (lane & 1);
uint slot[2], act[2];
#pragma unroll
for (uint h = 0; h < 2; ++h) {
    const uint j = min(start + fm + 8 * h, end - 1);
    slot[h] = ROUTES ? order[j] : j;
    act[h] = slot[h] / (ROUTES && LIMIT ? ROUTES : 1);
}
float acc[2][8] = {};
for (uint b = 0; b < blocks; ++b) {
    uint xb[2];
    #pragma unroll
    for (uint h = 0; h < 2; ++h) xb[h] = (act[h] * blocks + b) * 33;
    const size_t si = first / 128 * blocks + b;
    // The two fragments share a scale row. Scale only the completed 128-wide F32 dots.
#ifdef FP8_NAX
    hcn_acc part[2] = { hcn_acc(0), hcn_acc(0) };
    #pragma unroll
    for (uint k = 0; k < 32; k += 4) {
        metal::vec<bfloat16_t, 8> a, wt[2];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const uint q = x[xb[h] + k + fn];
            bfloat16_t codes[4];
            fp8r_bf4(q, codes);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) a[4*h+j] = codes[j];
            #pragma unroll
            for (uint v = 0; v < 2; ++v) {
                const size_t row = first + fm + 8 * h + (LIMIT ? 0 : v * 16);
                const size_t wi = (row * blocks + b) * 32 + k + fn;
                const uint word = (LIMIT && v) ? ((const device uint*)up)[wi] : ((const device uint*)w)[wi];
                fp8r_bf4(word, codes);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) wt[v][4*h+j] = codes[j];
            }
        }
        hcn_mma<bfloat16_t>(part[0], part[1], a, wt[0], wt[1]);
    }
#else
    simdgroup_float8x8 dot[2][4];
    #pragma unroll
    for (uint h = 0; h < 2; ++h) {
        #pragma unroll
        for (uint v = 0; v < 4; ++v) dot[h][v] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_half8x8 a[2];
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const uint word = x[xb[h] + k / 4 + fn / 2] >> ((fn & 1) * 16);
            a[h].thread_elements()[0] = half(mlxserve_fp4_e4m3(word));
            a[h].thread_elements()[1] = half(mlxserve_fp4_e4m3(word >> 8));
        }
        #pragma unroll
        for (uint v = 0; v < 4; ++v) {
            simdgroup_half8x8 wt;
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                const size_t row = first + (LIMIT ? v % 2 : v) * 8 + fn * 2 + j;
                const size_t wi = (row * blocks + b) * 128 + k + fm;
                wt.thread_elements()[j] = half(mlxserve_fp4_e4m3(LIMIT && v >= 2 ? up[wi] : w[wi]));
            }
            #pragma unroll
            for (uint h = 0; h < 2; ++h) simdgroup_multiply_accumulate(dot[h][v], a[h], wt, dot[h][v]);
        }
    }
#endif
    #pragma unroll
    for (uint h = 0; h < 2; ++h) {
        const float sx = as_type<float>(x[xb[h] + 32]);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
#ifdef FP8_NAX
            const float d = part[j / 4][4 * h + j % 4] * 65536.0f;
#else
            const float d = dot[h][j / 2].thread_elements()[j % 2];
#endif
            const float sw = LIMIT && j >= 4 ? us[si] : sc[si];
            acc[h][j] += (d * sx) * sw;
        }
    }
}
#pragma unroll
for (uint h = 0; h < 2; ++h) {
    if (start + fm + 8 * h >= end) continue;
    #pragma unroll
    for (uint j = 0; j < (LIMIT ? 4 : 8); ++j) {
#ifdef FP8_NAX
        const uint col = base + j / 4 * 16 + fn * 4 + j % 4;
#else
        const uint col = base + j / 2 * 8 + fn * 2 + j % 2;
#endif
        float v = acc[h][j];
        if constexpr (LIMIT != 0) {
            const float u = acc[h][j + 4];
            const float gate = min(float(bfloat16_t(v)), float(LIMIT));
            const float val = clamp(float(bfloat16_t(u)), -float(LIMIT), float(LIMIT));
            const float silu = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate))));
            const bool bad = ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) ||
                             ((as_type<uint>(u) & 0x7fffffffu) > 0x7f800000u);
            v = bad ? as_type<float>(0x7fc00000u) : silu * val;
        }
        y[slot[h] * n + col] = T(v);
    }
}
#undef kernel
