// expert: one of the two products of the routed experts, over a plan (expert_plan.metal). A threadgroup's item is a pass, up to 8 slots of
// one expert, and 32 of the expert's outputs: its weights are read once for all of the pass. Each of the PARTS simdgroups multiplies its part
// of the inputs, and the parts are added in order. PARTS hangs on the weights' shape alone, so a slot has the same words in any pass.
// GATED: x [R, K] is the rows' latent input, `w` [E, 2 N, K] an expert's gate rows and then its up rows, and slot (r, j) of
// `out` [S, N] holds silu(min(gate, l)) * clamp(up, -l, l). Else: x [S, K] holds a row a slot, `w` is [E, N, K].
// Weights are packed at BITS (4, 5, 6, 8) in groups of 64 with a scale and a bias: sum_k x_k (s c_k + b) = s (x . c) + b sum_k x_k. Codes of 4
// and 8 bits go into the matrix unit from the buffer, 5 and 6 are widened to bytes on the way.
// BLOCKED, 4 bits: the bank is `inBlocks`'s: 32 rows of 64 inputs lie together, 1 KB, and their 32 scales, so a tile's step reads one run and not 32.
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32, TILES = GATED ? 2 : 1;
constexpr bool WIDEN = BITS != 4 && BITS != 8;
constexpr int WPG = GS * BITS / 32;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
// The matrix unit lays a tile of 8 slots out as the upper half of one of 16: numbers 0 to 3 and 8 to 11 of a lane are slot fm's.
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
const uint S = ids_shape[0] * TOPK, V = plan[0];
threadgroup bfloat rows_all[PARTS * 8 * GS];
threadgroup uint wide_all[WIDEN ? PARTS * 32 * (GS / 4) : 1];
threadgroup float sums[(PARTS > 1 ? PARTS - 1 : 1) * TILES * 8 * 32];
threadgroup bfloat* rows = rows_all + sg * (8 * GS);
threadgroup uint* wide = wide_all + (WIDEN ? sg * 32 * (GS / 4) : 0);
constexpr auto desc = matmul2d_descriptor(8, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 8));

const uint item = threadgroup_position_in_grid.x;
if (item >= V * BLOCKS) return;  // the grid holds the most items the picks can make
const uint v = item / BLOCKS, n0 = (item % BLOCKS) * 32;
const uint s0 = plan[1 + v], held = plan[2 + v] - s0;
const device uint* slots = plan + 2 + S + s0;
size_t w0[TILES];
for (int t = 0; t < TILES; ++t) w0[t] = size_t(ids[slots[0]]) * (TILES * N) + t * N + n0;

// This lane's quarter of a staged row.
const uint m = lane >> 2, from = (lane & 3) * (GS / 4);
const bool live = m < held;
const uint slot = slots[live ? m : 0];
const device bfloat* xrow = x + size_t(GATED ? slot / TOPK : slot) * K + from;
float C[TILES][8];
for (int t = 0; t < TILES; ++t) for (int e = 0; e < 8; ++e) C[t][e] = 0.0f;
for (int k = sg * KG / PARTS; k < (sg + 1) * KG / PARTS; ++k) {
  float sum = 0.0f;
  for (int i = 0; i < GS / 16; ++i) {
    const vec<bfloat, 4> y = live ? *(const device vec<bfloat, 4>*)(xrow + k * GS + 4 * i) : vec<bfloat, 4>(bfloat(0.0f));
    *(threadgroup vec<bfloat, 4>*)(rows + m * GS + from + 4 * i) = y;
    sum += (float(y[0]) + float(y[1])) + (float(y[2]) + float(y[3]));
  }
  // Each lane adds the same pairs, so all four of a slot hold the same words.
  sum += simd_shuffle_xor(sum, ushort(1));
  sum += simd_shuffle_xor(sum, ushort(2));
  const float xs = simd_shuffle(sum, ushort(4 * fm));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int t = 0; t < TILES; ++t) {
    float prod[8];
    if constexpr (BITS == 4) {
      tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> codes((device uchar*)w + w0[t] * (K / 2) + (BLOCKED ? k * 1024 : 0), dextents<int32_t, 2>(BLOCKED ? GS : K, 32));
      auto bk = codes.slice(BLOCKED ? 0 : k * GS, 0);
      auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
      op.run(a, bk, P);
      for (int e = 0; e < 8; ++e) prod[e] = P[e + (e & 4)];
    } else if constexpr (BITS == 8) {
      tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> codes((device uint8_t*)w + w0[t] * K, dextents<int32_t, 2>(K, 32));
      auto bk = codes.slice(k * GS, 0);
      auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
      op.run(a, bk, P);
      for (int e = 0; e < 8; ++e) prod[e] = P[e + (e & 4)];
    } else {
      // Lane l widens weight row l. A group is one little-endian bit stream; a word takes 4 values.
      const device uint* packed = (const device uint*)w + (w0[t] + lane) * (KG * WPG) + k * WPG;
      uint bits[WPG + 1];
      for (int i = 0; i < WPG; ++i) bits[i] = packed[i];
      bits[WPG] = 0;
      for (int c = 0; c < GS / 4; ++c) {
        const int bit = 4 * BITS * c, i = bit >> 5, sh = bit & 31;
        uint word = bits[i] >> sh;
        if (sh + 4 * BITS > 32) word |= bits[i + 1] << (32 - sh);
        word = (word & ((1u << (2 * BITS)) - 1u)) | (((word >> (2 * BITS)) & ((1u << (2 * BITS)) - 1u)) << 16);
        wide[lane * (GS / 4) + c] = (word & ((0x10001u << BITS) - 0x10001u)) | (((word >> BITS) & ((0x10001u << BITS) - 0x10001u)) << 8);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> bk((threadgroup uint8_t*)wide, dextents<int32_t, 2>(GS, 32));
      auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(bk), float>();
      op.run(a, bk, P);
      simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read the codes
      for (int e = 0; e < 8; ++e) prod[e] = P[e + (e & 4)];
    }
    // Output e: weight row fn + e, from the fifth on 16 further.
    for (int e = 0; e < 8; ++e) {
      const size_t at = BLOCKED ? w0[t] * KG + k * 32 + fn + e + 3 * (e & 4) : (w0[t] + fn + e + 3 * (e & 4)) * KG + k;
      C[t][e] = fma(float(s[at]), prod[e], fma(float(b[at]), xs, C[t][e]));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read the rows
}
if (PARTS > 1) {
  if (sg > 0) for (int t = 0; t < TILES; ++t) for (int e = 0; e < 8; ++e) sums[(((sg - 1) * TILES + t) * 8 + e) * 32 + lane] = C[t][e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) for (int p = 0; p + 1 < PARTS; ++p) for (int t = 0; t < TILES; ++t) for (int e = 0; e < 8; ++e) C[t][e] += sums[((p * TILES + t) * 8 + e) * 32 + lane];
}
if (sg == 0 && uint(fm) < held) {
  device bfloat* y = out + size_t(slots[fm]) * N + n0 + fn;
  for (int e = 0; e < 8; ++e) {
    float o = C[0][e];
    if constexpr (GATED) {
      const float l = lim[0], g = metal::min(o, l);
      o = g / (1.0f + metal::precise::exp(-g)) * metal::clamp(C[1][e], -l, l);
    }
    y[e + 3 * (e & 4)] = bfloat(o);
  }
}
