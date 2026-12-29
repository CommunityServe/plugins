// hash_row: a token's rows of all Engram tables, as the bytes the ranks exchange: out[t, h] = the W codes of the row that hash head h reads of
// table t, then the 2 bytes of its scale. The row is mix % size + start in 64-bit integers, none of them below zero; mix joins what the token and
// the one before it (the first HALF heads) or the two before it (the others) count as. A simdgroup is a head of a table, this rank's from FIRST on.
// laws[t] = the factors of the token, the one before it and the one before that, then each head's size and start.
const int at = int(threadgroup_position_in_grid.x), t = at / HEADS, h = at % HEADS;
const device int* names = t == 0 ? names0 : t == 1 ? names1 : t == 2 ? names2 : names3;
const device uchar* codes = t == 0 ? codes0 : t == 1 ? codes1 : t == 2 ? codes2 : codes3;
const device bfloat* scales = t == 0 ? scales0 : t == 1 ? scales1 : t == 2 ? scales2 : scales3;
const device int64_t* law = laws + t * (3 + 2 * HEADS);
// An id past the map counts as its last entry.
int64_t mix = int64_t(names[metal::min(id[0], NAMES - 1)]) * law[0];
mix ^= int64_t(names[metal::min(past[1], NAMES - 1)]) * law[1];
if (FIRST + h >= HALF) mix ^= int64_t(names[metal::min(past[0], NAMES - 1)]) * law[2];
const size_t row = size_t(mix % law[3 + 2 * h] + law[4 + 2 * h]);
const ushort scale = as_type<ushort>(scales[row]);
for (int i = int(thread_index_in_simdgroup); i < W + 2; i += 32) {
  out[at * (W + 2) + i] = i < W ? codes[row * W + i] : i == W ? uchar(scale & 0xFF) : uchar(scale >> 8);
}
