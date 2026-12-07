// hy4f (`Model.pf_host`): the indexer's logits from its score matmul in one pass: `s` f32 [NH, rows, P] (the matmul of
// the roped queries and the group keys, as `model.indexerLogits` makes it) and `w` f32 [NH, rows] (its head weights
// times their scale, transposed, as it makes them) give `out` f32 [rows, P] = sum over the heads of max(s, 0) * w.
// Each op is MLX's, in MLX's order, so the words are the composed ops' (`maximum`, `multiply`, `sum` over axis 0):
// - Maximum (binary_ops.h): a NaN stays, else x > 0 ? x : 0;
// - Multiply: one rounded product (an fma with -0.0, so the compiler cannot fuse it into the sum);
// - Sum over axis 0 (reduce_col.h `col_reduce_small`, which MLX runs for a column of NH < 32 rows): Y = min(8, NH)
//   partials, partial y the heads y, y + Y, ... added in order onto 0, then the partials added in order onto the first.
// Four consecutive columns of the flat [rows x P] a thread (a simdgroup reads 512 contiguous bytes a head); the head
// loop's bound NH and Y are template ints.
const uint gid = thread_position_in_grid.x;
const int total = dims[0];
const int P = dims[1];
const int col0 = int(gid) * 4;
if (col0 >= total) return;
const bool whole = col0 + 4 <= total;
float t[Y][4];
for (int y = 0; y < Y; ++y) {
    for (int i = 0; i < 4; ++i) t[y][i] = 0.0f;
}
const int r0 = col0 / P;
const int rows = total / P;
for (int h = 0; h < NH; ++h) {
    // `auto`: MLX passes an input of fewer than 8 values (a fixture's decode row) in the constant address space
    const auto sr = s + size_t(h) * size_t(total) + size_t(col0);
    float v[4];
    for (int i = 0; i < 4; ++i) v[i] = (whole || col0 + i < total) ? sr[i] : 0.0f;
    const int y = h % Y;
    for (int i = 0; i < 4; ++i) {
        // the row of column col0 + i (the four may cross a row's end)
        int r = r0;
        if (col0 + i >= (r0 + 1) * P) r = (col0 + i) / P;
        const float x = v[i];
        const float m = metal::isnan(x) ? x : (x > 0.0f ? x : 0.0f);
        const float p = metal::fma(m, w[size_t(h) * size_t(rows) + size_t(r)], -0.0f);
        t[y][i] = p + t[y][i];
    }
}
for (int i = 0; i < 4; ++i) {
    if (col0 + i >= total) break;
    float acc = t[0][i];
    for (int y = 1; y < Y; ++y) acc = t[y][i] + acc;
    out[col0 + i] = acc;
}
