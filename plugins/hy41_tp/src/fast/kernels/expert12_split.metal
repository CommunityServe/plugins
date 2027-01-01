// expert12_split: gate and up of a round's rows from a pack without loss, 12 bits a number. The pass, the tile and the unpacking are
// expert12_tile.metal's; here the gate rows and the up rows of a pass's 32 outputs have a SIMD group each. A threadgroup is the two:
// group 0 unpacks and multiplies the gate tile, group 1 the up tile, each with its own copy of the pass's rows, each waiting only for
// itself. The up sums cross once an item and group 0 writes. Every sum is the unit's over the same tile and rows as there: the same words.
// copied_from: expert12_tile.metal; edits: one tile a SIMD group in place of two, SIMD-group barriers in the loop, the crossing at the end.
constexpr int GS = 64, KG = K / GS, BLOCKS = N / 32;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const short qid = lane >> 2;
const short fm = (qid & 4) | ((lane >> 1) & 3);
const short fn = ((qid & 2) | (lane & 1)) * 4;
threadgroup bfloat rows_all[2 * 16 * GS];
threadgroup bfloat wide_all[2 * 32 * GS];
threadgroup float side[32 * 16];
threadgroup bfloat* rows = rows_all + sg * (16 * GS);
threadgroup bfloat* wide = wide_all + sg * (32 * GS);
constexpr auto desc = matmul2d_descriptor(16, 32, GS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroup> op;
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(rows, dextents<int32_t, 2>(GS, 16));
tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> b0(wide, dextents<int32_t, 2>(GS, 32));
auto c0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b0), float>();

const uint S = ids_shape[0] * TOPK, passes = plan[0];
for (uint item = threadgroup_position_in_grid.x; item < passes * BLOCKS; item += threadgroups_per_grid.x) {
  const uint v = item / BLOCKS, n0 = (item % BLOCKS) * 32;
  const uint s0 = plan[1 + v], all = plan[2 + v] - s0;
  const device uint* slots = plan + 2 + S + s0;
  const uint eid = ids[slots[0]];
  const int held = metal::clamp(int(all), 0, 16);
  const uint m = lane >> 1, half_at = (lane & 1) * (GS / 2);
  const bool live = int(m) < held;
  const device bfloat* xrow = x + size_t(slots[live ? m : 0] / TOPK) * K + half_at;
  for (int e = 0; e < 16; ++e) c0[e] = 0.0f;
  // Weight row `lane` of this group's tile: where its blocks begin, and its part of the list.
  const uint wrow = sg * N + n0 + lane;
  const size_t first = size_t(eid) * (2 * N * KG) + (wrow / 32) * (32 * KG) + lane;
  uint at = offsets[eid * (2 * N) + wrow];
  const uint end = offsets[eid * (2 * N) + wrow + 1];
  for (int k = 0; k < KG; ++k) {
    for (int i = 0; i < GS / 8; ++i)
      *(threadgroup vec<bfloat, 4>*)(rows + m * GS + half_at + 4 * i) = live ? *(const device vec<bfloat, 4>*)(xrow + k * GS + 4 * i) : vec<bfloat, 4>(bfloat(0.0f));
    const size_t brow = first + k * 32;
    threadgroup bfloat* to = wide + lane * GS;
    for (int c = 0; c < GS / 4; ++c) {
      const uint s = *(const device uint*)(sign_mant + brow * 64 + 4 * c);
      const uint cd = uint(*(const device ushort*)(exps + brow * 32 + 2 * c));
      const ushort4 sb = ushort4(as_type<uchar4>(s));
      const ushort4 ex = ushort4(ushort(cd & 15u), ushort((cd >> 4) & 15u), ushort((cd >> 8) & 15u), ushort((cd >> 12) & 15u));
      *(threadgroup vec<bfloat, 4>*)(to + 4 * c) = as_type<vec<bfloat, 4>>(ushort4((sb & ushort(0x80)) << ushort(8) | (ex + ushort(BASE)) << ushort(7) | (sb & ushort(0x7f))));
    }
    while (at < end && cols[at] < uint(k + 1) * GS) {
      to[cols[at] - uint(k) * GS] = escapes[at];
      ++at;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (held > 0) op.run(a, b0, c0);
    simdgroup_barrier(mem_flags::mem_threadgroup);  // the op has read rows and tile
  }
  // The up sums go to group 0. The second barrier keeps group 1's next item from writing while group 0 still reads.
  if (sg == 1) for (int e = 0; e < 16; ++e) side[lane * 16 + e] = float(c0[e]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ups[16];
  for (int e = 0; e < 16; ++e) ups[e] = side[lane * 16 + e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) for (int r = 0; r < 2; ++r) {
    const int h = fm + 8 * r;
    if (h >= held) continue;
    device bfloat* y = out + size_t(slots[h]) * N + n0 + fn;
    for (int f = 0; f < 2; ++f)
      for (int j = 0; j < 4; ++j) {
        const int e = 8 * f + 4 * r + j;
        const float l = lim[0], g = metal::min(float(c0[e]), l);
        y[16 * f + j] = bfloat(g / (1.0f + metal::precise::exp(-g)) * metal::clamp(ups[e], -l, l));
      }
  }
}
