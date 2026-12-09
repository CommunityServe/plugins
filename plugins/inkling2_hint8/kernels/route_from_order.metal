// Derives { SEL, TOKEN, INV } in one O(N) pass from MLX argsort permutation ORDER [N].
// Eliminates the second argsort(order), floor_divide, take, and uint32 cast.
// Template args: TOPK (int). Grid (((N + 255) / 256) * 256, 1, 1), Threadgroup (256, 1, 1).
const uint n = uint(ORDER_shape[0]);
const uint i = thread_position_in_grid.x;
if (i >= n) return;
const uint ord = uint(ORDER[i]);
SEL[i] = uint(FLAT[ord]);
TOKEN[i] = ord / uint(TOPK);
INV[ord] = i;
