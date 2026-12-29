// found_row: what each Engram table found for one token as the products read it: out[t, h] = bfloat(rms_norm(e[t, h]) * norm_t[h]), W numbers a
// hash head. The norm is MLX's rms_single_row for a short row: 4 numbers a lane. A simdgroup is a hash head of a table.
#pragma METAL fp contract(off)
const int at = int(threadgroup_position_in_grid.x), t = at / HEADS, h = at % HEADS, d = int(thread_index_in_simdgroup) * 4;
const device float* row = e + size_t(at) * W;
const device bfloat* norm = (t == 0 ? norm0 : t == 1 ? norm1 : t == 2 ? norm2 : norm3) + h * W;
float acc = 0.0f;
if (d < W) for (int i = d; i < d + 4; ++i) acc = metal::fma(row[i], row[i], acc);
acc = simd_sum(acc);
const float inv = metal::precise::rsqrt(acc / float(W) + eps[0]);
if (d < W) for (int i = d; i < d + 4; ++i) {
  const float v = row[i] * inv;
  out[size_t(at) * W + i] = bfloat(v * float(norm[i]));
}
