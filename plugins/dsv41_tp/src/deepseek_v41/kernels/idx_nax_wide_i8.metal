//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/idx_nax_wide_i8.metal at 60ae12c3 (trimmed).
#ifdef IDX_KEYS_DIRECT
constexpr int R_PER_SG = 2;
#else
constexpr int R_PER_SG = 3;
#endif
constexpr int KN = 32, KSTR = 128, RB = 8 * R_PER_SG;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0];
const int it_n = meta[2];
#ifdef IDX_KEYS_DIRECT
const int l0 = int(threadgroup_position_in_grid.x) * RB;
const int tile0 = int(threadgroup_position_in_grid.y) * (it_n * KN);
#else
// A threadgroup takes 24 slots of its block of six threadgroups (144 rows), and the block's refused rows take the
// block's first slots: coded and refused rows stand apart, so a threadgroup runs one matrix unit and stages one kind
// of key tile. A row's scores go to the row's own place.
constexpr int OB = 6;
const int ty = int(threadgroup_position_in_grid.y);
const int l0 = ty * RB;
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
#endif
const int s_max = metal::min(l0 + RB - 1, L - 1);
// The threadgroup's rows are any of its block's, so the bound is what the launch's last row sees.
const int max_seen = (meta[0] + L) / meta[1];
// Past the bound every threadgroup of these tiles only fills, so each fills the rows at its own place.
if (tile0 >= max_seen) {
  const int end = metal::min(nb, tile0 + it_n * KN);
  for (int s = l0; s <= s_max; ++s)
    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(s) * nb + n] = -INFINITY;
  return;
}

#ifndef IDX_KEYS_DIRECT
// The block's order, the same in each of its threadgroups. Lane i of simdgroup g looks at row b0 + 32 g + i, coded
// when none of its 32 exponents is -128. The row's slot is its count among the rows of its kind before it, the
// refused rows first.
const int b0 = (ty / OB) * (OB * RB);
const int bn = metal::min(OB * RB, L - b0);
const int at_row = int(sg) * 32 + int(lane);
threadgroup uchar tg_row[OB * RB];
threadgroup uint tg_kind[8][2];
{
  uint refused = 0u, coded = 0u;
  if (at_row < bn) {
    const device uint4* e4 = (const device uint4*)(qe + size_t(b0 + at_row) * 32);
    // A byte is 0x80 where the word with that bit flipped has a zero byte.
    const uint4 a = e4[0] ^ uint4(0x80808080u), b = e4[1] ^ uint4(0x80808080u);
    const uint4 z = ((a - uint4(0x01010101u)) & ~a & uint4(0x80808080u)) |
                    ((b - uint4(0x01010101u)) & ~b & uint4(0x80808080u));
    refused = uint(metal::any(z != uint4(0u)));
    coded = 1u - refused;
  }
  const uint at_refused = metal::simd_prefix_exclusive_sum(refused);
  const uint at_coded = metal::simd_prefix_exclusive_sum(coded);
  const uint n_refused = metal::simd_sum(refused), n_coded = metal::simd_sum(coded);
  if (lane == 0) {
    tg_kind[sg][0] = n_refused;
    tg_kind[sg][1] = n_coded;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  uint refused_before = 0u, coded_before = 0u, refused_all = 0u;
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 8u; ++g) {
    refused_all += tg_kind[g][0];
    if (g < sg) {
      refused_before += tg_kind[g][0];
      coded_before += tg_kind[g][1];
    }
  }
  if (refused != 0u) tg_row[refused_before + at_refused] = uchar(at_row);
  if (coded != 0u) tg_row[refused_all + coded_before + at_coded] = uchar(at_row);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

#endif
const ushort qid = lane >> 2;
const short fm = short((qid & 4u) | ((lane >> 1) & 3u));
const short fn = short(((qid & 2u) | (lane & 1u)) * 4u);
// After the head sum's halvings (lane bit 1, then 2, then 4) a lane holds one key of the tile: u = bit 1,
// j = 2 * bit 2 + bit 4.
const bool hb1 = (lane & 2u) != 0u, hb2 = (lane & 4u) != 0u, hb4 = (lane & 16u) != 0u;
const int key_lane = (hb1 ? 16 : 0) + int(fn) + (hb2 ? 2 : 0) + (hb4 ? 1 : 0);
const float sc = wsc[0];
auto pow2 = [](int e) { return as_type<float>(uint(e + 127) << 23); };
int lr[R_PER_SG], seen[R_PER_SG];
float w0[R_PER_SG], w1[R_PER_SG], w2[R_PER_SG], w3[R_PER_SG];
// sq holds four query units, or four unit-scaled weights in the factored build.
bool r8[R_PER_SG];
float sq[R_PER_SG][4];
uint mix = 0u;
#pragma clang loop unroll(full)
for (int rr = 0; rr < R_PER_SG; ++rr) {
#ifdef IDX_KEYS_DIRECT
  lr[rr] = l0 + int(sg) + rr * 8;
#else
  const int slot = l0 - b0 + int(sg) + rr * 8;
  lr[rr] = L;
  if (slot < bn) lr[rr] = b0 + int(tg_row[slot]);
#endif
  r8[rr] = false;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) sq[rr][h] = 0.0f;
  if (lr[rr] < L) {
    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1];
    const size_t wb = size_t(lr[rr]) * 32;
    w0[rr] = float(w[wb + fm]) * sc;
    w1[rr] = float(w[wb + fm + 8]) * sc;
    w2[rr] = float(w[wb + fm + 16]) * sc;
    w3[rr] = float(w[wb + fm + 24]) * sc;
    int e[4];
    uint coded = 1u;
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      e[h] = int(qe[wb + fm + 8 * h]);
      coded &= uint(e[h] != -128);
    }
    const float weights[4] = {w0[rr], w1[rr], w2[rr], w3[rr]};
    #pragma clang loop unroll(full)
    for (int h = 0; h < 4; ++h) {
      const uint mag = as_type<uint>(weights[h]) & 0x7fffffffu;
      const int ex = int(mag >> 23) - 127 + e[h];
      coded &= uint(mag == 0u || (ex >= -IDX_UNIT_WEIGHT_EXP && ex <= IDX_UNIT_WEIGHT_EXP));
    }
    r8[rr] = metal::simd_min(coded) != 0u;
    if (r8[rr]) {
      #pragma clang loop unroll(full)
      for (int h = 0; h < 4; ++h) sq[rr][h] = weights[h] * pow2(e[h]);
    }
    mix |= r8[rr] ? 1u : 2u;
  } else {
    seen[rr] = 0;
    w0[rr] = 0.0f;
    w1[rr] = 0.0f;
    w2[rr] = 0.0f;
    w3[rr] = 0.0f;
  }
}
#ifndef IDX_KEYS_DIRECT
// Whether any of the threadgroup's rows runs int8 (bit 0) or bf16 (bit 1): which key tiles it stages.
threadgroup uint tg_mix[8];
if (lane == 0) tg_mix[sg] = mix;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint all_mix = 0u;
#pragma clang loop unroll(full)
for (int g = 0; g < 8; ++g) all_mix |= tg_mix[g];
const bool rows8 = (all_mix & 1u) != 0u, rows16 = (all_mix & 2u) != 0u;

#endif
using ext_t = metal::dextents<int, 2>;
using str_t = metal::array<int, 2>;
constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    32, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk8_op;

#ifndef IDX_KEYS_DIRECT
alignas(16) threadgroup bfloat kt[2][KN * KSTR];
alignas(16) threadgroup int8_t kt8[2][KN * KSTR];
const int k_local = int(tid) >> 3;
const int c_sub = int(tid) & 7;
auto load_raw = [&](int n0, thread uint4& v0, thread uint4& v1) {
  const int kn = n0 + k_local;
  if (kn < nb) {
    const device uint4* kp = (const device uint4*)(keys + size_t(kn) * KSTR + c_sub * 16);
    v0 = kp[0];
    v1 = kp[1];
  } else {
    v0 = uint4(0u);
    v1 = uint4(0u);
  }
};
auto store_kt = [&](int buf, uint4 v0, uint4 v1) {
  threadgroup uint4* dst = (threadgroup uint4*)(kt[buf] + k_local * KSTR + c_sub * 16);
  dst[0] = v0;
  dst[1] = v1;
};
auto load8 = [&](int n0, thread uint4& v) {
  const int kn = n0 + k_local;
  if (kn < nb) v = *(const device uint4*)(k8 + size_t(kn) * KSTR + c_sub * 16);
  else v = uint4(0u);
};
auto store8 = [&](int buf, uint4 v) {
  *(threadgroup uint4*)(kt8[buf] + k_local * KSTR + c_sub * 16) = v;
};
#endif
int output_exp[2];
bool t8[2] = {false, false};
auto tile_units = [&](int n0, int buf, thread uint& coded) {
  // After the head sum each lane owns one key. All 32 lanes vote on the tile.
  const int n = n0 + key_lane;
  output_exp[buf] = n < nb ? int(ke[n]) : 0;
  coded = uint(output_exp[buf] != -128);
};

#ifndef IDX_KEYS_DIRECT
uint4 nv0 = uint4(0u), nv1 = uint4(0u), n8 = uint4(0u);
#endif
#ifndef IDX_KEYS_DIRECT
uint tile_coded = 0u;
if (tile0 < nb) {
  tile_units(tile0, 0, tile_coded);
  t8[0] = metal::simd_min(tile_coded) != 0u;
#ifndef IDX_KEYS_DIRECT
  if (t8[0] && rows8) {
    load8(tile0, n8);
    store8(0, n8);
  }
  if (!t8[0] || rows16) {
    load_raw(tile0, nv0, nv1);
    store_kt(0, nv0, nv1);
  }
#endif
}
#ifndef IDX_KEYS_DIRECT
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#endif

#endif
for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= nb) break;
  if (n0 >= max_seen) {
    const int end = metal::min(nb, tile0 + it_n * KN);
    for (int s = l0; s <= s_max; ++s)
      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(s) * nb + n] = -INFINITY;
    break;
  }
#ifdef IDX_KEYS_DIRECT
  const int buf = 0;
  uint vote = 0u;
  tile_units(n0, buf, vote);
  const bool tile8 = metal::simd_min(vote) != 0u;
#else
  const int buf = it & 1;
  const bool has_next = (it + 1 < it_n) && (n0 + KN < nb) && (n0 + KN < max_seen);
  bool next8 = false, next16 = false;
  if (has_next) {
    tile_units(n0 + KN, buf ^ 1, tile_coded);
    t8[buf ^ 1] = metal::simd_min(tile_coded) != 0u;
    next8 = t8[buf ^ 1] && rows8;
    next16 = !t8[buf ^ 1] || rows16;
#ifndef IDX_KEYS_DIRECT
    if (next8) load8(n0 + KN, n8);
    if (next16) load_raw(n0 + KN, nv0, nv1);
#endif
  }
  const bool tile8 = t8[buf];
#endif
  // Read only by the int8 arm, which runs only where every key of the tile is coded.
  const float output_unit = pow2(tile8 ? output_exp[buf] : 0);
#ifdef IDX_KEYS_DIRECT
  // The tile read where it lies: the launch's key count is a multiple of 32 (the wrapper's rule), so every tile is
  // whole, and the codes and bf16 keys are the rows the staged tile copies.
  const int kd0 = n0;
  tensor<device bfloat, ext_t, metal::tensor_inline> kt_t((device bfloat*)(keys + size_t(kd0) * KSTR), ext_t(128, 32), str_t{1, KSTR});
  tensor<device int8_t, ext_t, metal::tensor_inline> kt8_t((device int8_t*)(k8 + size_t(kd0) * KSTR), ext_t(128, 32), str_t{1, KSTR});
#else
  tensor<threadgroup bfloat, ext_t, metal::tensor_inline> kt_t(kt[buf], ext_t(128, 32), str_t{1, KSTR});
  tensor<threadgroup int8_t, ext_t, metal::tensor_inline> kt8_t(kt8[buf], ext_t(128, 32), str_t{1, KSTR});
#endif
  auto k0 = kt_t.template slice<128, 32>(0, 0);
  auto k80 = kt8_t.template slice<128, 32>(0, 0);
  #pragma clang loop unroll(full)
  for (int rr = 0; rr < R_PER_SG; ++rr) {
    const int l = lr[rr];
    if (l < L) {
      if (n0 >= seen[rr]) {
        const int n = n0 + int(lane);
        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
      } else {
        // The 32 dots of the lane: head fm + 8 * (bit 2 | bit 4 << 1) of element i, key (bit 3) * 16 + fn + (i & 3).
        float d[32];
        if (tile8 && r8[rr]) {
          tensor<device int8_t, ext_t, metal::tensor_inline> q8_t(
              (device int8_t*)(q8 + size_t(l) * 32 * 128), ext_t(128, 32), str_t{1, 128});
          auto q80 = q8_t.template slice<128, 32>(0, 0);
          auto ci = qk8_op.template get_destination_cooperative_tensor<decltype(q80), decltype(k80), int32_t>();
          qk8_op.run(q80, k80, ci);
          // The sum is a whole number under 2^21, so the conversion and both scales are exact.
          #pragma clang loop unroll(full)
          for (int i = 0; i < 32; ++i) d[i] = float(ci[i]);
        } else {
          tensor<device bfloat, ext_t, metal::tensor_inline> qt_t(
              (device bfloat*)(q + size_t(l) * 32 * 128), ext_t(128, 32), str_t{1, 128});
          auto q0 = qt_t.template slice<128, 32>(0, 0);
          auto c = qk_op.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
          qk_op.run(q0, k0, c);
          #pragma clang loop unroll(full)
          for (int i = 0; i < 32; ++i) d[i] = c[i];
        }
        // The lane's eight products (the wide scorer's relu, weight and in-lane sum), then the sum over its fm group by
        // halves: each step adds the two values the wide scorer's butterfly adds (lane bit 1, then 2, then 4), keeping
        // the keys whose bit is the lane's. The same additions in the same tree, so the same word; a lane stores one.
#define IDX_WEIGHT(h) ((tile8 && r8[rr]) ? sq[rr][h] : w##h[rr])
        float a[2][4];
        #pragma clang loop unroll(full)
        for (int u = 0; u < 2; ++u) {
          #pragma clang loop unroll(full)
          for (int j = 0; j < 4; ++j) {
            const float d0 = d[u * 8 + j];
            const float d1 = d[u * 8 + 4 + j];
            const float d2 = d[16 + u * 8 + j];
            const float d3 = d[16 + u * 8 + 4 + j];
            a[u][j] = ((d0 < 0.0f) ? 0.0f : d0) * IDX_WEIGHT(0)
                    + ((d1 < 0.0f) ? 0.0f : d1) * IDX_WEIGHT(1)
                    + ((d2 < 0.0f) ? 0.0f : d2) * IDX_WEIGHT(2)
                    + ((d3 < 0.0f) ? 0.0f : d3) * IDX_WEIGHT(3);
          }
        }
#undef IDX_WEIGHT
        float s1[4], s2[2];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
          const float keep = hb1 ? a[1][j] : a[0][j], give = hb1 ? a[0][j] : a[1][j];
          s1[j] = keep + metal::simd_shuffle_xor(give, ushort(2));
        }
        #pragma clang loop unroll(full)
        for (int t = 0; t < 2; ++t) {
          const float keep = hb2 ? s1[2 + t] : s1[t], give = hb2 ? s1[t] : s1[2 + t];
          s2[t] = keep + metal::simd_shuffle_xor(give, ushort(4));
        }
        const float keep = hb4 ? s2[1] : s2[0], give = hb4 ? s2[0] : s2[1];
        // Every nonzero partial stays normal with or without the key unit. Each rounding commutes with the shift.
        const float sum = keep + metal::simd_shuffle_xor(give, ushort(16));
        const float sv = (tile8 && r8[rr]) ? sum * output_unit : sum;
        const int n = n0 + key_lane;
        if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? sv : -INFINITY;
      }
    }
  }
#ifndef IDX_KEYS_DIRECT
  if (has_next) {
    if (next8) store8(buf ^ 1, n8);
    if (next16) store_kt(buf ^ 1, nv0, nv1);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#endif
}
