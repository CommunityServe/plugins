// expert_unpacked: expert.metal's products, items and results, with every weight unpacked to BF16 in threadgroup memory before the matrix
// unit reads it, s c + b rounded. Only the timing program and a test launch it, beside the form that
// hands over the codes.
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32, TILES = GATED ? 2 : 1;
constexpr int WPG = GS * BITS / 32;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint S = ids_shape[0] * TOPK, V = plan[0];
threadgroup bfloat rows_all[2 * 16 * GS];
threadgroup bfloat wide_all[2 * TILES * 32 * GS];
threadgroup bfloat* rows = rows_all + sg * (16 * GS);
threadgroup bfloat* wide = wide_all + sg * (TILES * 32 * GS);
constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 16));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> b0(wide, dextents<int32_t, 2>(GS, 32));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> b1(wide + (TILES - 1) * 32 * GS, dextents<int32_t, 2>(GS, 32));
auto c0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
auto c1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b1), float>();

const uint sgs = threadgroups_per_grid.x * simdgroups_per_threadgroup;
for (uint item = threadgroup_position_in_grid.x * simdgroups_per_threadgroup + sg; item < V * BLOCKS; item += sgs) {
  const uint v = item / BLOCKS, n0 = (item % BLOCKS) * 32;
  const uint s0 = plan[1 + v], held = plan[2 + v] - s0;
  const device uint* slots = plan + 2 + S + s0;
  const uint m = lane >> 1, half_at = (lane & 1) * (GS / 2);
  const bool live = m < held;
  const uint slot = slots[live ? m : 0];
  const device bfloat* xrow = x + size_t(GATED ? slot / TOPK : slot) * K + half_at;
  for (int e = 0; e < 16; ++e) {
    c0[e] = 0.0f;
    if constexpr (GATED) c1[e] = 0.0f;
  }
  for (int k = 0; k < KG; ++k) {
    for (int i = 0; i < GS / 8; ++i)
      *(threadgroup vec<bfloat, 4>*)(rows + m * GS + half_at + 4 * i) = live ? *(const device vec<bfloat, 4>*)(xrow + k * GS + 4 * i) : vec<bfloat, 4>(bfloat(0.0f));
    // Lane l unpacks weight row l. A group is one little-endian bit stream; four values lie in at most two words.
    for (int t = 0; t < TILES; ++t) {
      const size_t row = size_t(ids[slots[0]]) * (TILES * N) + t * N + n0 + lane;
      const device uint* packed = (const device uint*)w + row * (KG * WPG) + k * WPG;
      const float sv = float(s[row * KG + k]), bv = float(b[row * KG + k]);
      for (int c = 0; c < GS / 4; ++c) {
        const int bit = 4 * BITS * c, i = bit >> 5, sh = bit & 31;
        uint word = packed[i] >> sh;
        if (sh + 4 * BITS > 32) word |= packed[i + 1] << (32 - sh);
        constexpr uint MASK = (1u << BITS) - 1u;
        const float4 codes = float4(float(word & MASK), float((word >> BITS) & MASK), float((word >> (2 * BITS)) & MASK), float((word >> (3 * BITS)) & MASK));
        *(threadgroup vec<bfloat, 4>*)(wide + (t * 32 + lane) * GS + 4 * c) = vec<bfloat, 4>(fma(codes, float4(sv), float4(bv)));
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    op.run(a, b0, c0);
    if constexpr (GATED) op.run(a, b1, c1);
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read both
  }
  for (int r = 0; r < 2; ++r) {
    const uint h = fm + 8 * r;
    if (h >= held) continue;
    device bfloat* y = out + size_t(slots[h]) * N + n0 + fn;
    for (int f = 0; f < 2; ++f)
      for (int j = 0; j < 4; ++j) {
        const int e = 8 * f + 4 * r + j;
        float o = c0[e];
        if constexpr (GATED) {
          const float l = lim[0], g = metal::min(o, l);
          o = g / (1.0f + metal::precise::exp(-g)) * metal::clamp(float(c1[e]), -l, l);
        }
        y[16 * f + j] = bfloat(o);
      }
  }
}
