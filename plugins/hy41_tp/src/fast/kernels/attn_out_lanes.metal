// attn_out_lanes: attn_out for SPLITS splits, a constant: a lane works out each split's weight, and the sums of 64 load four values at once. Every
// sum runs in attn_out's order, so the words are the same.
// attn_out: attn_read's splits joined, each head's latent sum turned into its 256 values and gated, in one launch.
// z = sum_s pacc_s e^(pm_s - M) / (sum_s pl_s e^(pm_s - M) + e^(sink - M)), M the largest of the sink and the pm_s: the sink takes
// its share of the softmax and adds no value. out[r, h] = (W_v[h] z) * sigmoid(gate[r, h]), W_v[h] the last 256 of the
// head's 448 rows of kv_b, packed 8-bit in groups of 64.
// A threadgroup is 16 rows of one head and NSG simdgroups of 32 outputs each; every threadgroup of a head joins the splits
// for itself. Rows past the call's read as zero.
constexpr int KEY = 192, VAL = 256, PER_HEAD = 448, LAT = 512, KG = LAT / 64, TG = NSG * 32;
const int R = pm_shape[0], H = pm_shape[1];
constexpr int S = SPLITS;
static_assert(S <= 32 && NSG == 8, "a lane for each split, two rows a simdgroup");
const int h = int(threadgroup_position_in_grid.y), r0 = int(threadgroup_position_in_grid.z) * 16;
const int sg = int(simdgroup_index_in_threadgroup), tid = int(thread_index_in_threadgroup);
threadgroup float share[16 * MAX_SPLITS];
threadgroup bfloat z[16 * LAT];
threadgroup float zsum[16 * KG];

const int lane = int(thread_index_in_simdgroup);
for (int m = sg; m < 16; m += NSG) {
  if (r0 + m >= R) break;
  const size_t at = (size_t(r0 + m) * H + h) * S;
  const float peak = lane < S ? pm[at + lane] : -INFINITY;
  const float mass = lane < S ? pl[at + lane] : 0.0f;
  const float M = metal::max(sink[h], simd_max(peak));
  const float e = mass > 0.0f ? metal::precise::exp(peak - M) : 0.0f;
  float total = metal::precise::exp(sink[h] - M);
  #pragma clang loop unroll(full)
  for (int j = 0; j < S; ++j) total = fma(simd_shuffle(mass, ushort(j)), simd_shuffle(e, ushort(j)), total);
  if (lane < S) share[m * MAX_SPLITS + lane] = e / total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int u = tid; u < 16 * LAT / 4; u += TG) {
  const int m = u / (LAT / 4), d = (u % (LAT / 4)) * 4;
  float4 acc = 0.0f;
  if (r0 + m < R) {
    const size_t at = (size_t(r0 + m) * H + h) * S;
    for (int j = 0; j < S; ++j) {
      const auto y = pacc + (at + j) * LAT + d;
      acc = fma(float4(share[m * MAX_SPLITS + j]), float4(y[0], y[1], y[2], y[3]), acc);
    }
  }
  *(threadgroup vec<bfloat, 4>*)(z + m * LAT + d) = vec<bfloat, 4>(acc);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
#ifndef HY_BF16
for (int u = tid; u < 16 * KG; u += TG) {
  float acc = 0.0f;
  const threadgroup vec<bfloat, 4>* four = (const threadgroup vec<bfloat, 4>*)(z + u * 64);
  #pragma clang loop unroll(full)
  for (int d = 0; d < 16; ++d) {
    const vec<bfloat, 4> v = four[d];
    acc += float(v[0]);
    acc += float(v[1]);
    acc += float(v[2]);
    acc += float(v[3]);
  }
  zsum[u] = acc;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

#endif
constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> zt(z, dextents<int32_t, 2>(LAT, 16));
const size_t w0 = size_t(h) * PER_HEAD + KEY;
#ifdef HY_BF16
tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> codes((device bfloat*)w + w0 * LAT, dextents<int32_t, 2>(LAT, VAL));
#else
tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> codes((device uint8_t*)w + w0 * LAT, dextents<int32_t, 2>(LAT, VAL));
#endif
const int v0 = (int(threadgroup_position_in_grid.x) * NSG + sg) * 32;
auto a0 = zt.slice(0, 0);
auto b0 = codes.slice(0, v0);
auto P = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
short col[16], row[16];
float C[16];
for (int e = 0; e < 16; ++e) {
  auto ids = P.get_multidimensional_index(e);
  col[e] = short(ids[0]);
  row[e] = short(ids[1]);
  C[e] = 0.0f;
}
for (int k = 0; k < KG; ++k) {
  auto a = zt.slice(k * 64, 0);
  auto bk = codes.slice(k * 64, v0);
  op.run(a, bk, P);
  for (int e = 0; e < 16; ++e) {
#ifdef HY_BF16
    C[e] += P[e];
#else
    const size_t at = (w0 + v0 + col[e]) * KG + k;
    C[e] = fma(float(s[at]), P[e], fma(float(b[at]), zsum[row[e] * KG + k], C[e]));
#endif
  }
}
for (int e = 0; e < 16; ++e) {
  if (r0 + row[e] >= R) continue;
  const size_t at = (size_t(r0 + row[e]) * H + h) * VAL + v0 + col[e];
  // MLX's sigmoid, two-sided.
  const float l = float(gate[at]), y = 1.0f / (1.0f + metal::precise::exp(metal::abs(l)));
  out[at] = bfloat(C[e] * (l < 0.0f ? y : 1.0f - y));
}
