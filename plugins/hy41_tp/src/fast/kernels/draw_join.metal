// Both ranks see the same packets and coins. Keep rank zero's confidence.
// A dead draw stops the block but the next embedding still needs a safe id.
#pragma METAL fp contract(off)
const uint i = thread_position_in_grid.x, r = i / V;
if (r >= uint(cfg[4])) return;
const uint a = 6 * r, b = a + 6 * uint(cfg[4]);
const float peak = metal::max(both[a + 3], both[b + 3]);
const float l = metal::exp((both[a + 3] - peak) / temps[r]);
const float h = metal::exp((both[b + 3] - peak) / temps[r]);
const float left = l * both[a + 4], total = left + h * both[b + 4];
q[i] = mass[i] * ((cfg[2] ? h : l) / metal::max(total, 1.0f));
if (i % V == 0) {
    ids[r] = int(both[(both[a] < both[b] ? b : a) + 1]);
    sure[r] = both[a + 2];
    const bool take = coins[2 * (r * 7 + uint(cfg[1])) + 1] * total < left;
    const int id = total > 0 ? int(both[(take ? a : b) + 5]) : -1;
    words[r] = id;
    next_id[r] = metal::max(id, 0);
}
