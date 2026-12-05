// `res_i + post_i * x` per stream i in f32, one thread per 4 columns of a row (all HC streams): Hy4's residual with the
// identity comb; COMB = 1 (a planted fault for the tests) takes the uniform comb instead.
// copied_from: mlx-serve src/plugins/glm5_next/kernels/expand.metal@c60de411; edits: the comb input out (identity),
// `x` read as f32.
const uint d4 = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
if (d4 >= uint(D / 4)) return;
const auto pr = post + row * HC;
const float4 xv = *(const device float4*)(x + (size_t)row * D + 4 * d4);
float4 sv[HC];
for (int j = 0; j < HC; ++j)
    sv[j] = float4(*(const device vec<T, 4>*)(res + ((size_t)row * HC + j) * D + 4 * d4));
for (int i = 0; i < HC; ++i) {
    float4 acc = sv[i];
    if (COMB) {
        acc = 0.0f;
        for (int j = 0; j < HC; ++j) acc += sv[j];
        acc *= 1.0f / float(HC);
    }
    *(device vec<T, 4>*)(out + ((size_t)row * HC + i) * D + 4 * d4) = vec<T, 4>(fma(float4(pr[i]), xv, acc));
}
