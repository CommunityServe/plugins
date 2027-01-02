// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_quant.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
// One SIMD group per 128 BF16s. Dense tiles put the block's rows together and the scales in one plane.
const uint lane = thread_index_in_simdgroup;
const uint b = thread_position_in_grid.y;
// TILE == 0 writes independent packed blocks, including routed slots.
const uint blocks = threads_per_grid.y / (TILE ? TILE : 1);
const uint row = b / blocks;
const uint base = (b % blocks) * TILE;
constexpr bool FULL = (TILE & (TILE - 1)) == 0;
const uint dst = (base + (FULL ? row ^ (lane * TILE / 32) : row)) * 32 + lane;
const uint packed_idx = b * (PLANES ? 32 : 33) + lane;
const uint scale = PLANES ? threads_per_grid.y * 32 + b : TILE == 0 ? b * 33 + 32 : threads_per_grid.y * 64 + base + row;
const uint2 raw = *(const device uint2*)(x + b * 128 + lane * 4);
const float4 v(fp8r_bf_lo(raw.x), fp8r_bf_hi(raw.x), fp8r_bf_lo(raw.y), fp8r_bf_hi(raw.y));
if (simd_any(any((as_type<uint4>(v) & 0x7f800000u) == 0x7f800000u))) {
    if constexpr (TILE == 0) y[packed_idx] = 0u;
    else ((device uint2*)y)[dst] = uint2(0);
    if (lane == 0) y[scale] = 0x7fc00000u;
    return;
}
const float2 p = max(abs(v.xy), abs(v.zw));
const float a = max(simd_max(max(p.x, p.y)), 1e-10f);
// Correct reciprocal-multiply division before the E4M3 tie decision.
const float s0 = a * (1.0f / 448.0f);
const float s = fma(fma(-s0, 448.0f, a), 1.0f / 448.0f, s0);
const float inv = 1.0f / s;
uint word = 0;
for (uint j = 0; j < 4; ++j) {
    const float z = abs(v[j]);
    const float q = z * inv;
    const float m = min(448.0f, fma(fma(-q, s, z), inv, q));
    const uint bits = as_type<uint>(m);
    const uint normal = ((bits + 0x7ffffu + ((bits >> 20) & 1u)) >> 20) - (120u << 3);
    const uint code = m < 0x1p-6f ? uint(rint(m * 512.0f)) : normal;
    word |= (code | ((as_type<uint>(v[j]) >> 24) & 128u)) << (8 * j);
}
if constexpr (TILE == 0) {
    y[packed_idx] = word;
} else {
    half2 lo, hi;
    fp8r_halves(word, lo, hi);
    ((device half4*)y)[dst] = half4(lo.x, hi.x, lo.y, hi.y);
}
if (lane == 0) y[scale] = as_type<uint>(s);
#undef kernel
