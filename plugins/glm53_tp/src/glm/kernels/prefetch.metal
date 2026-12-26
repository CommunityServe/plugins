// copied_from: mlx-serve src/plugins/glm5_next/kernels/prefetch.metal at b41c29277.
const uint tid = thread_position_in_threadgroup.x;
const uint group = threadgroup_position_in_grid.x;
const device uint4* words = reinterpret_cast<const device uint4*>(weight);
uint4 v = 0;
for (uint i = 0; i < 16; ++i)
    v += words[group * 4096 + i * 256 + tid];

threadgroup uint partial[8];
uint part = simd_sum(v.x + v.y + v.z + v.w);
if ((tid & 31) == 0) partial[tid / 32] = part;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    uint total = 0;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    checksum[group] = total;
}
