// kv_row: the rows the KV keeps, from kv_a's output: out[r] = [w * rms_norm(x[r, 0:512]), rope(x[r, 512:576])]. One
// simdgroup a row. `rot` holds a row's 32 cosines, then its 32 sines.
constexpr int LAT = 512, ROT = 64, D = LAT + ROT;
const int r = int(threadgroup_position_in_grid.x), lane = int(thread_index_in_simdgroup);
const device bfloat* xr = x + size_t(r) * D;
device bfloat* yr = out + size_t(r) * D;
float ss = 0.0f;
for (int d = lane; d < LAT; d += 32) ss = fma(float(xr[d]), float(xr[d]), ss);
const float inv = metal::precise::rsqrt(simd_sum(ss) / float(LAT) + eps[0]);
for (int d = lane; d < LAT; d += 32) yr[d] = bfloat(float(w[d]) * (float(xr[d]) * inv));
const float x0 = float(xr[LAT + 2 * lane]), x1 = float(xr[LAT + 2 * lane + 1]);
const float cs = rot[r * ROT + lane], sn = rot[r * ROT + ROT / 2 + lane];
yr[LAT + 2 * lane] = bfloat(x0 * cs - x1 * sn);
yr[LAT + 2 * lane + 1] = bfloat(x1 * cs + x0 * sn);
