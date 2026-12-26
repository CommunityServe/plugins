// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_split.metal at b41c29277 (trimmed).
#pragma clang fp contract(off) reassociate(off)
// A group owns 32 columns of one expert. Its two SIMD groups compute gate and up for the same rows.
const uint lane = thread_index_in_simdgroup, bank = simdgroup_index_in_threadgroup;
const uint tile = threadgroup_position_in_grid.z, base = threadgroup_position_in_grid.y * 32;
const uint blocks = x_shape[1] / 33, K = blocks * 128, n = TILED ? w_shape[1] * 32 : w_shape[ROUTES ? 1 : 0];
uint expert = 0, start = tile * 32, end = x_shape[0];
if constexpr (ROUTES != 0) {
    uint hi = w_shape[0];
    if (tile >= uint(tiles[hi])) return;
    while (expert + 1 < hi) {
        const uint mid = (expert + hi) / 2;
        if (uint(tiles[mid]) <= tile) expert = mid;
        else hi = mid;
    }
    start = offs[expert] + (tile - tiles[expert]) * 32;
    end = offs[expert + 1];
}
if (start >= end) return;
const uint live = min(32u, end - start);
const size_t first = size_t(expert) * n + base;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
const device uint* scales = x + size_t(x_shape[0]) * blocks * 32;
uint row[4];
#pragma unroll
for (uint h = 0; h < 4; ++h) row[h] = min(start + fm + 8 * h, end - 1);
threadgroup float ups[32 * 32];
float acc[32] = {};
for (uint b = 0; b < blocks; ++b) {
    const size_t wi = first * K + size_t(b) * (TILED ? 4096 : 128);
    float sx[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h) sx[h] = as_type<float>(scales[row[h] * blocks + b]);
    const device uchar* xp = (const device uchar*)x + size_t(start) * K + b * 128;
    const device uchar* wp = (bank ? up : w) + wi;
    float c[32] = {};
    if (live > 16) fp8_block<32>(xp, wp, K, TILED ? 128 : K, live, c);
    else fp8_block<16>(xp, wp, K, TILED ? 128 : K, live, c);
    const size_t si = first / 128 * blocks + b;
    const float sw = bank ? us[si] : sc[si];
    #pragma unroll
    for (uint i = 0; i < 32; ++i) {
        const float s = sx[i / 16 * 2 + (i % 8) / 4];
        acc[i] += PLANT ? (c[i] * sw) * s : (c[i] * s) * sw;
    }
}
if (bank) {
    #pragma unroll
    for (uint i = 0; i < 32; ++i) ups[lane * 32 + i] = acc[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (bank) return;
#pragma unroll
for (uint i = 0; i < 32; ++i) {
    const uint h = i / 16 * 2 + (i % 8) / 4;
    if (fm + 8 * h >= live) continue;
    y[size_t(row[h]) * n + base + (i / 8) % 2 * 16 + fn + i % 4] = T(fp8_swiglu(acc[i], ups[lane * 32 + i], LIMIT));
}
#undef kernel
