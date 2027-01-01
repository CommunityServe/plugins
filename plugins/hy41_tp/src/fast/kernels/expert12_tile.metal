// expert12_tile: the experts' products of many rows from a pack without loss, 12 bits a number. The frame is expert_unpacked.metal's: a pass of
// one expert, 32 outputs an item, every weight unpacked to BF16 in threadgroup memory before the matrix unit reads it. Here the unpacking is
// exact: lane l builds the 16-bit patterns of weight row l from its 64 bytes of sign and mantissa and its 32 bytes of codes (the BF16
// exponent less BASE), a row of a block of 32 rows by 64 inputs. A code 15 marks an outlier: the row's list holds its column and its
// number, and a cursor a row writes them over the tile, so a row without outliers compares two registers a step. The unit then multiplies
// the pack's very numbers: its words are those of the same launch over plain BF16 rows.
// A threadgroup is SGS SIMD groups that share the tile: each unpacks a part of every row and multiplies 16 rows of the pass. A pass has up
// to 16 SGS slots: a round's plan with SGS 1 (its gate and up run in expert12_split.metal), a prompt's sorted tiles with SGS 4
// (expert12.zig swaps the two marked places).
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32, TILES = GATED ? 2 : 1, PART = GS / 4 / SGS;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
threadgroup bfloat rows_all[SGS * 16 * GS];
threadgroup bfloat wide[TILES * 32 * GS];
threadgroup bfloat* rows = rows_all + sg * (16 * GS);
constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 16));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> b0(wide, dextents<int32_t, 2>(GS, 32));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> b1(wide + (TILES - 1) * 32 * GS, dextents<int32_t, 2>(GS, 32));
auto c0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();
auto c1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b1), float>();

const uint S = ids_shape[0] * TOPK, passes = plan[0];  // PASSES
for (uint item = threadgroup_position_in_grid.x; item < passes * BLOCKS; item += threadgroups_per_grid.x) {
  const uint v = item / BLOCKS, n0 = (item % BLOCKS) * 32;
  // PASS: its expert, its slots, and the row of `x` a slot reads.
  const uint s0 = plan[1 + v], all = plan[2 + v] - s0;
  const device uint* slots = plan + 2 + S + s0;
  const uint eid = ids[slots[0]];
  const auto slot_of = [&](uint j) { return slots[j]; };
  const auto row_of = [&](uint slot) { return GATED ? slot / TOPK : slot; };
  // END
  const int held = metal::clamp(int(all) - int(sg) * 16, 0, 16);
  const uint m = lane >> 1, half_at = (lane & 1) * (GS / 2);
  const bool live = int(m) < held;
  const device bfloat* xrow = x + size_t(row_of(slot_of(live ? sg * 16 + m : 0))) * K + half_at;
  for (int e = 0; e < 16; ++e) {
    c0[e] = 0.0f;
    if constexpr (GATED) c1[e] = 0.0f;
  }
  // Weight row `lane` of each tile: where its blocks begin, and its part of the list.
  size_t first[TILES];
  uint at[TILES], end[TILES];
  #pragma clang loop unroll(full)
  for (int t = 0; t < TILES; ++t) {
    const uint r = t * N + n0 + lane;
    first[t] = size_t(eid) * (TILES * N * KG) + (r / 32) * (32 * KG) + lane;
    at[t] = offsets[eid * (TILES * N) + r];
    end[t] = offsets[eid * (TILES * N) + r + 1];
  }
  for (int k = 0; k < KG; ++k) {
    for (int i = 0; i < GS / 8; ++i)
      *(threadgroup vec<bfloat, 4>*)(rows + m * GS + half_at + 4 * i) = live ? *(const device vec<bfloat, 4>*)(xrow + k * GS + 4 * i) : vec<bfloat, 4>(bfloat(0.0f));
    #pragma clang loop unroll(full)
    for (int t = 0; t < TILES; ++t) {
      const size_t brow = first[t] + k * 32;
      threadgroup bfloat* to = wide + (t * 32 + lane) * GS;
      for (int c = int(sg) * PART; c < (int(sg) + 1) * PART; ++c) {
        const uint s = *(const device uint*)(sign_mant + brow * 64 + 4 * c);
        const uint cd = uint(*(const device ushort*)(exps + brow * 32 + 2 * c));
        // The patterns in 16 bits: through F32 patterns the same tile took 8 to 14 % longer for gate and up (M5 Ultra, 30 Dec).
        const ushort4 sb = ushort4(as_type<uchar4>(s));
        const ushort4 ex = ushort4(ushort(cd & 15u), ushort((cd >> 4) & 15u), ushort((cd >> 8) & 15u), ushort((cd >> 12) & 15u));
        *(threadgroup vec<bfloat, 4>*)(to + 4 * c) = as_type<vec<bfloat, 4>>(ushort4((sb & ushort(0x80)) << ushort(8) | (ex + ushort(BASE)) << ushort(7) | (sb & ushort(0x7f))));
      }
      // Every SIMD group walks the row's list; the one that unpacked the column writes.
      while (at[t] < end[t] && cols[at[t]] < uint(k + 1) * GS) {
        const int col = int(cols[at[t]]) - k * GS;
        if (col / 4 / PART == int(sg)) to[col] = escapes[at[t]];
        ++at[t];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (held > 0) {
      op.run(a, b0, c0);
      if constexpr (GATED) op.run(a, b1, c1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the ops have read rows and tile
  }
  for (int r = 0; r < 2; ++r) {
    const int h = fm + 8 * r;
    if (h >= held) continue;
    device bfloat* y = out + size_t(slot_of(sg * 16 + h)) * N + n0 + fn;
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
