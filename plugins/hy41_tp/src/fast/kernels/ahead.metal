// Group `at` adds up its 64 KiB of three matrices laid end to end; the second begins at group A, the third at B. Only the loads are wanted: the
// sums keep the compiler from dropping them.
uint at = threadgroup_position_in_grid.x;
const uint tid = thread_position_in_threadgroup.x;
const device uint4* words;
if (at < uint(A)) {
    words = reinterpret_cast<const device uint4*>(first);
} else if (at < uint(B)) {
    words = reinterpret_cast<const device uint4*>(second);
    at -= A;
} else {
    words = reinterpret_cast<const device uint4*>(third);
    at -= B;
}
words += at * 4096 + tid;
uint4 v = 0;
for (uint i = 0; i < 16; ++i) v += words[i * 256];

threadgroup uint part[8];
const uint sum = simd_sum(v[0] + v[1] + v[2] + v[3]);
if (tid % 32 == 0) part[tid / 32] = sum;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0) {
    uint all = 0;
    for (uint i = 0; i < 8; ++i) all += part[i];
    sums[threadgroup_position_in_grid.x] = all;
}
