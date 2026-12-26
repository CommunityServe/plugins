// hc_mix: the first of two launches that do hc_row.metal's work for any number of rows: the streams with `y` added, and the parts of their
// mixes. Eight rows are NT threadgroups, each with a slice of the streams of all eight, for which it reads the mixes' weights once. The mixes
// are products of 8 x 8 simdgroup matrices.
// parts [tile NT + slice, 8 rows, 9]: a row's MIX sums and, last, its squares. hc_close.metal does the rest.
// copied_from: the hy4f community plugin's hc_onepass.metal, after mlx-serve's glm5_next; edits: the output norm of `y`, one stream form, the
// head by MIX alone, two launches.
constexpr int HC = 4, K = HC * D, SG = 8, KS = K / (NT * SG);
static_assert(KS % 8 == 0 && KS * NT * SG == K, "whole 8 x 8 matrices a simdgroup");
const int rows = y_shape[0], tile = int(threadgroup_position_in_grid.y), r0 = tile * 8;
if (r0 >= rows) return;
const int slice = int(threadgroup_position_in_grid.x);
const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup), tid = sg * 32 + lane;
// This lane's row and first two columns of an 8 x 8 matrix.
const int qid = lane >> 2, mr = (qid & 4) | ((lane >> 1) & 3), mc = ((qid & 2) | (lane & 1)) * 2;

threadgroup float yinv[8];
{
  float ss = 0.0f;
  if (r0 + sg < rows) for (int d = lane; d < D; d += 32) {
    const float v = float(y[size_t(r0 + sg) * D + d]);
    ss = fma(v, v, ss);
  }
  ss = simd_sum(ss);
  if (lane == 0) yinv[sg] = metal::precise::rsqrt(ss / float(D) + eps[0]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const bool live = r0 + mr < rows;
const size_t r = live ? r0 + mr : 0;
simdgroup_matrix<float, 8, 8> a, b, c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
float ss = 0.0f;
const int first = (slice * SG + sg) * KS;
for (int k0 = first; k0 < first + KS; k0 += 8) {
  float2 v = float2(0.0f), w = float2(0.0f);
  if (live) for (int j = 0; j < 2; ++j) {
    const int k = k0 + mc + j, d = k % D;
    v[j] = fma(gates_in[r * 8 + HC + k / D], y_norm[d] * (float(y[r * D + d]) * yinv[mr]), stream_in[r * K + k]);
    stream[r * K + k] = v[j];
  }
  // The weights transposed: a column a mix.
  for (int j = 0; j < 2; ++j) if (mc + j < MIX) w[j] = fn[size_t(mc + j) * K + k0 + mr];
  ss = fma(v[0], v[0], fma(v[1], v[1], ss));
  reinterpret_cast<thread float2&>(a.thread_elements()) = v;
  reinterpret_cast<thread float2&>(b.thread_elements()) = w;
  simdgroup_multiply_accumulate(c, a, b, c);
}
// A row's squares lie in the four lanes that share its mr.
ss += simd_shuffle_xor(ss, ushort(1));
ss += simd_shuffle_xor(ss, ushort(8));
threadgroup float part[SG][8][9];
const float2 cv = reinterpret_cast<thread float2&>(c.thread_elements());
part[sg][mr][mc] = cv[0];
part[sg][mr][mc + 1] = cv[1];
if (mc == 0) part[sg][mr][8] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < 72) {
  float t = 0.0f;
  for (int q = 0; q < SG; ++q) t += part[q][tid / 9][tid % 9];
  parts[size_t(tile * NT + slice) * 72 + tid] = t;
}
