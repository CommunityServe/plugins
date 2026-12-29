// five_wide: x joined from its five pieces, as five_join does, and the sums of its norm, for the text of q_norm_b behind it: x, all, lane and row. By 256
// threads, 8 simdgroups of 4 outputs each: a thread keeps its own four numbers of x, so a simdgroup makes one of the norm's 8 sums, not all of them, and
// a quarter of the threadgroups read the pieces.
static_assert(N == 1024, "a thread holds four numbers");
const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup), tid = int(thread_index_in_threadgroup);
const int row = (int(threadgroup_position_in_grid.x) * 8 + sg) * 4;
threadgroup float4 joined[N / 4];
threadgroup float sums[N / 128];
float4 five[5];
#pragma clang loop unroll(full)
for (int i = 0; i < 5; ++i) five[i] = ((const device float4*)pieces)[i * (N / 4) + tid];
float4 mine = float4(0.0f);
#pragma clang loop unroll(full)
for (int i = 0; i < 5; ++i) mine = metal::fma(float4(coeff[i]), five[i], mine);
mine = mine * coeff[5];
joined[tid] = mine;
float part = 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) part = metal::fma(mine[i], mine[i], part);
part = simd_sum(part);
if (lane == 0) sums[sg] = part;
threadgroup_barrier(mem_flags::mem_threadgroup);
const threadgroup float* x = (const threadgroup float*)joined;
const float all = simd_sum(lane < N / 128 ? sums[lane] : 0.0f);
