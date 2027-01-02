// idx_row: the index rows of new tokens as the cache keeps them, for up to 16 users: a token's own normed key, but at the last token of a
// group the group's key, pooled from its tokens' keys: sum_t value(k_t) softmax_t(gate(k_t) + place_t), normed, its last 64 numbers
// rotated by `rot` [R, 64], the angles (32 cosines, 32 sines) of the group's first token. F32 but for the keys, which are rounded as
// the cache rounds them, so the pooled row is the same whichever tokens came in one call.
// meta, 8 ints a row: {user, position, rows of the user right before this one in the call, ..}. `x` [R, 128] the tokens' keys before their
// norm. A threadgroup is a row; its simdgroup s takes the token 3 - s before it.
constexpr int DIM = 128, ROT = 64, GROUP = 4;
const int row = int(threadgroup_position_in_grid.x), tid = int(thread_index_in_threadgroup);
const int lane = int(thread_index_in_simdgroup), sg = int(simdgroup_index_in_threadgroup);
const int user = meta[8 * row], pos = meta[8 * row + 1], before = meta[8 * row + 2];
const bool closes = pos % GROUP == GROUP - 1;
const device bfloat* kv = user == 0 ? kv0 : user == 1 ? kv1 : user == 2 ? kv2 : user == 3 ? kv3
                        : user == 4 ? kv4 : user == 5 ? kv5 : user == 6 ? kv6 : user == 7 ? kv7
                        : user == 8 ? kv8 : user == 9 ? kv9 : user == 10 ? kv10 : user == 11 ? kv11
                        : user == 12 ? kv12 : user == 13 ? kv13 : user == 14 ? kv14 : kv15;
threadgroup float keys[GROUP * DIM];
const int back = GROUP - 1 - sg;
if (closes || back == 0) {
  const bool fresh = back <= before;
  const device bfloat* src = (fresh ? x + size_t(row - back) * DIM : kv + size_t(pos - back) * DIM) + 4 * lane;
  float4 v = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
  if (fresh) {
    const float inv = metal::precise::rsqrt(simd_sum(dot(v, v)) / float(DIM) + eps[0]);
    for (int j = 0; j < 4; ++j) v[j] = float(bfloat(key_norm[4 * lane + j] * (v[j] * inv)));
  }
  for (int j = 0; j < 4; ++j) keys[sg * DIM + 4 * lane + j] = v[j];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (!closes) {
  out[size_t(row) * DIM + tid] = bfloat(keys[(GROUP - 1) * DIM + tid]);
  return;
}
float v[GROUP], w[GROUP], top = -INFINITY;
for (int t = 0; t < GROUP; ++t) {
  v[t] = 0.0f;
  w[t] = place[t * DIM + tid];
  for (int k = 0; k < DIM; k += 4) {
    const float4 y = float4(*(const threadgroup packed_float4*)(keys + t * DIM + k));
    v[t] += dot(float4(*(const device packed_float4*)(value + tid * DIM + k)), y);
    w[t] += dot(float4(*(const device packed_float4*)(gate + tid * DIM + k)), y);
  }
  top = metal::max(top, w[t]);
}
float y = 0.0f, sum = 0.0f;
for (int t = 0; t < GROUP; ++t) {
  const float e = metal::precise::exp(w[t] - top);
  y = fma(v[t], e, y);
  sum += e;
}
y /= sum;
threadgroup float squares[4];
const float part = simd_sum(y * y);
if (lane == 0) squares[sg] = part;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float inv = metal::precise::rsqrt(((squares[0] + squares[1]) + (squares[2] + squares[3])) / float(DIM) + eps[0]);
y = float(bfloat(group_norm[tid] * (y * inv)));
if (tid >= DIM - ROT) {
  const int p = (tid - (DIM - ROT)) / 2;
  const float cs = rot[row * ROT + p], sn = rot[row * ROT + ROT / 2 + p], other = simd_shuffle_xor(y, ushort(1));
  y = (tid & 1) ? fma(y, cs, other * sn) : fma(y, cs, -(other * sn));
}
out[size_t(row) * DIM + tid] = bfloat(y);
