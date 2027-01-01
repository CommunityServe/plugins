#pragma METAL fp contract(off)
const uint r = thread_position_in_grid.x;
if (r >= uint(cfg[3])) return;
const uint a = 3 * r, b = a + 3 * uint(cfg[3]);
const float total = both[a] + both[b];
const bool left = params[4 * r + 3] * total < both[a];
const bool kept = both[a + 2] > 0 || both[b + 2] > 0 || total == 0;
words[r] = kept ? float(draft[r]) : total > 0 ? both[(left ? a : b) + 1] : -1.0f;
