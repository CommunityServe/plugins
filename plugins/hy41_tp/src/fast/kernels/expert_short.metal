// A sorted tile of 16 slots. Keep expert.metal's uint4 products, groups of 64,
// F32 gate and order of partials. Rounding unpacked weights and both inputs of
// the gate to BF16 here would change the routed result. The primary bank is
// already in blocks of 32 x 64. No unpacked bank and no other layout.
// copied_from: expert.metal and expert12_tile.metal, with scanTiles' sorted slots.
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32, TILES = GATED ? 2 : 1;
const uint item = threadgroup_position_in_grid.x;
if (item >= tile_count[0] * BLOCKS) return;
const uint4 tile = ((const device uint4*)tiles)[item / BLOCKS];
const uint n0 = (item % BLOCKS) * 32;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
threadgroup bfloat rows_all[PARTS * 16 * GS];
threadgroup float sums[(PARTS > 1 ? PARTS - 1 : 1) * TILES * 16 * 32];
threadgroup bfloat* rows = rows_all + sg * (16 * GS);
constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 16));

const uint m = lane >> 2, from = (lane & 3) * (GS / 4);
size_t start[2];
for (int h = 0; h < 2; ++h) {
  const uint slot = tile.x + (m + h * 8 < tile.z ? m + h * 8 : 0);
  start[h] = size_t(GATED ? rmap[slot] : slot) * K + from;
}
float C[TILES][16];
for (int t = 0; t < TILES; ++t) for (int e = 0; e < 16; ++e) C[t][e] = 0.0f;
for (int k = sg * KG / PARTS; k < (sg + 1) * KG / PARTS; ++k) {
  float xs[2];
  for (int h = 0; h < 2; ++h) {
    float sum = 0.0f;
    for (int i = 0; i < GS / 16; ++i) {
      const auto y = *(const device vec<bfloat, 4>*)(x + start[h] + k * GS + 4 * i);
      *(threadgroup vec<bfloat, 4>*)(rows + (m + h * 8) * GS + from + 4 * i) = y;
      sum += (float(y[0]) + float(y[1])) + (float(y[2]) + float(y[3]));
    }
    sum += simd_shuffle_xor(sum, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    xs[h] = simd_shuffle(sum, ushort(4 * fm));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int t = 0; t < TILES; ++t) {
    const size_t w0 = size_t(tile.y) * (TILES * N) + t * N + n0;
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> codes((device uchar*)w + w0 * (K / 2) + k * 1024, dextents<int32_t, 2>(GS, 32));
    auto bk = codes.slice(0, 0);
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
    op.run(a, bk, P);
    for (int e = 0; e < 16; ++e) {
      const size_t at = w0 * KG + k * 32 + fn + (e & 3) + 2 * (e & 8);
      C[t][e] = fma(float(s[at]), P[e], fma(float(b[at]), xs[(e >> 2) & 1], C[t][e]));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
if (PARTS > 1) {
  if (sg > 0) for (int t = 0; t < TILES; ++t) for (int e = 0; e < 16; ++e) sums[(((sg - 1) * TILES + t) * 16 + e) * 32 + lane] = C[t][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) for (int p = 0; p + 1 < PARTS; ++p) for (int t = 0; t < TILES; ++t) for (int e = 0; e < 16; ++e) C[t][e] += sums[((p * TILES + t) * 16 + e) * 32 + lane];
}
if (sg == 0) for (int e = 0; e < 16; ++e) {
  const uint j = fm + 8 * ((e >> 2) & 1);
  if (j >= tile.z) continue;
  float o = C[0][e];
  if constexpr (GATED) {
    const float l = lim[0], g = metal::min(o, l);
    o = g / (1.0f + metal::precise::exp(-g)) * metal::clamp(C[1][e], -l, l);
  }
  out[size_t(tile.x + j) * N + n0 + fn + (e & 3) + 2 * (e & 8)] = bfloat(o);
}
