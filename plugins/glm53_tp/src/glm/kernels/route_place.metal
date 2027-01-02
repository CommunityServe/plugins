// copied_from: mlx-serve src/plugins/glm5_next/kernels/route_place.metal at b41c29277.
const uint slot = thread_position_in_grid.x;
const uint e = ids[slot], row = slot / 8;
const uint i = e * bits_shape[1] + row / 32;
// Each row selects an expert at most once, so row rank is also stable slot rank.
order[uint(offs[e]) + before[i] + popcount(bits[i] & ((1u << (row & 31)) - 1))] = slot;
