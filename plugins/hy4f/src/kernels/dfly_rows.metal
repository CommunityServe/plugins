// The drafter's one-launch row selection (`config.Dfly.rows`, src/dfly_rows.zig): one source-row selection `sel` [P] bool (P = dims[0]) in MLX's stable sort order
// of -int(sel), the true positions ascending, then the false ones ascending; its first W = dims[1] as `idx` [W] uint32
// and whether each is selected as `valid` [W] bool. One threadgroup of 1024 threads, each a run of ceil(P / 1024)
// positions: the run's trues counted, the counts' exclusive scan (in the simdgroup, then over the 32 simdgroups), then
// each position written at its rank when the rank is below W (a true's rank is the trues before it; a false's is every
// true, then the falses before it). The ranks are a permutation of 0 .. P - 1 and W <= P, so every output word is
// written once.
// FAULT (tests only): 1 writes the trues in descending order.
const uint tid = thread_position_in_threadgroup.x;
const uint lane = tid % 32u;
const uint sg = tid / 32u;
const int P = dims[0];
const uint W = uint(dims[1]);
threadgroup uint part[32];
threadgroup uint total[1];
const int seg = (P + 1023) / 1024;
const int s0 = metal::min(int(tid) * seg, P);
const int s1 = metal::min(s0 + seg, P);
uint c = 0u;
for (int i = s0; i < s1; ++i) c += sel[i] ? 1u : 0u;
const uint pc = simd_prefix_exclusive_sum(c);
if (lane == 31u) part[sg] = pc + c;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    const uint a = part[lane];
    const uint ex = simd_prefix_exclusive_sum(a);
    part[lane] = ex;
    if (lane == 31u) total[0] = ex + a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint nt = total[0];
uint tb = part[sg] + pc;
for (int i = s0; i < s1; ++i) {
    const bool b = sel[i];
    uint r;
    if (b) {
        r = FAULT == 1 ? nt - 1u - tb : tb;
        ++tb;
    } else {
        r = nt + uint(i) - tb;
    }
    if (r < W) {
        idx[r] = uint(i);
        valid[r] = b;
    }
}
