// The experts a round picks, each once: an expert's number, then for each token four bits, which of its picks it is (15:
// not picked). The last word is how many. One threadgroup of TOKENS x TOPK threads, a thread for each pick.
constexpr uint PICKS = uint(TOKENS) * uint(TOPK);
threadgroup uint firsts[PICKS];
const uint p = thread_position_in_grid.x;
const uint id = inds[p];
uint slots = ~0u;
uint first = 1u;
for (uint q = 0; q < PICKS; ++q) {
  if (inds[q] != id) continue;
  const uint at = 4u * (q / uint(TOPK));
  slots = (slots & ~(15u << at)) | ((q % uint(TOPK)) << at);
  if (q < p) first = 0u;
}
firsts[p] = first;
threadgroup_barrier(mem_flags::mem_threadgroup);
uint job = 0u;
for (uint q = 0; q < p; ++q) job += firsts[q];
if (first != 0u) {
  y[2u * job] = id;
  y[2u * job + 1u] = slots;
}
if (p == PICKS - 1u) y[2u * PICKS] = job + first;
