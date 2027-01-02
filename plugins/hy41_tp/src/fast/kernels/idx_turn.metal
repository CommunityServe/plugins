// idx_turn: the queries `q` [R, 16 * 128] with the last 64 numbers of each head rotated by `rot`, in idx_score's own words, for idx_wide.
// It takes rows in twos: where R is odd `turned` has one row more, which nothing writes and no score comes from.
constexpr int HEADS = 16, DIM = 128, ROT = 64;
const int row = int(thread_position_in_grid.y), h = int(thread_position_in_grid.x) / (DIM / 2), pair = int(thread_position_in_grid.x) % (DIM / 2), d = 2 * pair;
const device bfloat* x = q + (size_t(row) * HEADS + h) * DIM + d;
float x0 = float(x[0]), x1 = float(x[1]);
if (d >= DIM - ROT) {
  const int p = (d - (DIM - ROT)) / 2;
  const float cs = rot[row * ROT + p], sn = rot[row * ROT + ROT / 2 + p], y0 = x0 * cs - x1 * sn;
  x1 = x1 * cs + x0 * sn;
  x0 = y0;
}
turned[(size_t(row) * HEADS + h) * DIM + d] = bfloat(x0);
turned[(size_t(row) * HEADS + h) * DIM + d + 1] = bfloat(x1);
