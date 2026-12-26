// copied_from: mlx-serve src/plugins/glm5_next/kernels/join_narrow.metal at b41c29277.
// MLX splits K eight ways for each of the three narrow projections.
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint o = threadgroup_position_in_grid.x * 4;
const device bfloat* w = o < 128 ? wz + o * 4096 :
                         o < 256 ? wa + (o - 128) * 4096 : wb + (o - 256) * 4096;
const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w);
const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
threadgroup float part[8][R][4];
float sums[R][4] = {};
for (uint c = sg * 32 + lane; c < 1024; c += 256) {
    float4 v[R];
    for (uint r = 0; r < R; ++r) v[r] = float4(x4[r * 1024 + c]);
    for (uint j = 0; j < 4; ++j) {
        const float4 q = float4(w4[j * 1024 + c]);
        for (uint r = 0; r < R; ++r)
            for (uint i = 0; i < 4; ++i)
                sums[r][j] += q[i] * v[r][i];
    }
}
for (uint r = 0; r < R; ++r) {
    for (uint j = 0; j < 4; ++j) {
        float s = sums[r][j];
        for (ushort d = 16; d > 0; d >>= 1)
            s += simd_shuffle_down(s, d);
        if (lane == 0) part[sg][r][j] = s;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0 && lane < 4) {
    for (uint r = 0; r < R; ++r) {
        float s = part[0][r][lane];
        for (uint n = 1; n < 8; ++n) s += part[n][r][lane];
        const uint width = o < 256 ? 128 : 32;
        out[(o / 128) * 128 * R + r * width + o % 128 + lane] = bfloat(s);
    }
}
