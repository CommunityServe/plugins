// copied_from: mlx-serve src/plugins/glm5_next/kernels/route_table.metal at b41c29277 (trimmed).
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint rows = mask_shape[1], blocks = (rows + 31) / 32, e = sg * 32 + lane;
threadgroup uint counts[288];
uint count = 0;
for (uint b = 0; b < blocks; ++b) {
    const uint row = b * 32 + lane;
    uint v = row < rows ? mask[sg * rows + row] : 0;
    // Transpose 32 rows of expert bits into one row mask per expert.
    uint m = 0x0000ffffu;
    #pragma unroll
    for (uint s = 16; s; s >>= 1, m ^= m << s) {
        const uint o = simd_shuffle_xor(v, ushort(s));
        v = (lane & s) ? ((v & ~m) | ((o & ~m) >> s)) : ((v & m) | ((o & m) << s));
    }
    bits[e * blocks + b] = v;
    before[e * blocks + b] = count;
    count += popcount(v);
}
counts[e] = count;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
    int off = 0, tile = 0;
    for (uint g = 0; g < 9; ++g) {
        const uint i = g * 32 + lane;
        const int n = counts[i], t = (n + TILE - 1) / TILE;
        offs[i] = off + simd_prefix_exclusive_sum(n);
        tiles[i] = tile + simd_prefix_exclusive_sum(t);
        off += simd_sum(n);
        tile += simd_sum(t);
    }
    if (lane == 0) { offs[288] = off; tiles[288] = tile; }
}
