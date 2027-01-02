// A link of a timed chain that reads: each of its BUSY groups adds up LOADS * 4 KiB of `words`, the groups past them return at once. Only the
// loads are wanted: the sums keep the compiler from dropping them.
const uint at = threadgroup_position_in_grid.x;
if (at >= uint(BUSY)) return;
const uint tid = thread_position_in_threadgroup.x;
const device uint4* mine = reinterpret_cast<const device uint4*>(words) + at * (LOADS * 256) + tid;
uint4 v = 0;
for (uint i = 0; i < uint(LOADS); ++i) v += mine[i * 256];
const uint sum = simd_sum(v[0] + v[1] + v[2] + v[3]);
if (tid % 32 == 0) out[at * 8 + tid / 32] = float(sum);
