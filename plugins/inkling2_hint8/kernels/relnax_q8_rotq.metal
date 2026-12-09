// SPDX-License-Identifier: Apache-2.0
// In-register Hadamard H_128 (splitmix64 signs + radix-2 FWHT over 32 lanes x 4 elems/lane)
// + symmetric INT8 quantization for `relative_attention_nax_q8.metal`.
//
// Template args:
//   T    : input element type (bfloat16, half, float)
//   IS_K : 0 = Q [1, HQ, L, 128] -> qq [1, HQ, L, 128] i8, q_scale [HQ * L] f32 (per-row)
//          1 = K [1, HKV, S, 128] -> kq [1, HKV, S, 128] i8, k_scale [HKV * ceil(S / 32)] f32 (per-32-key block)
//          2 = V [1, HKV, S, 128] -> vq [1, HKV, S, 128] i8, v_scale [HKV * ceil(S / 32) * 8] f32
//              (per-(32-key, 16-col) symmetric INT8 without H_128 rotation)
//          3 = V [1, HKV, S, 128] -> vq [1, HKV, S, 128] i8, v_scale [HKV * ceil(S / 32) * 8] f32
//              (H_128-rotated per-(32-key, 16-col) symmetric INT8; caller applies H_128^T to O)
//   NSG  : simdgroups per threadgroup (IS_K == 1 requires NSG dividing 32; IS_K == 2 or 3 requires NSG == 4)
//   NO_ROT : 0 = apply H_128 rotation (default), non-zero = skip H_128 rotation for IS_K in {0, 1, 3}
//
// Grid / Threadgroup:
//   IS_K == 0: grid = (ceil(L / NSG) * 32 * NSG, HQ, 1),   tg = (32 * NSG, 1, 1)
//   IS_K == 1: grid = (ceil(S / 32) * 32 * NSG, HKV, 1),  tg = (32 * NSG, 1, 1)
//   IS_K == 2: grid = (ceil(S / 32) * 128, HKV, 1),       tg = (128, 1, 1)
//   IS_K == 3: grid = (ceil(S / 32) * 128, HKV, 1),       tg = (128, 1, 1)

constexpr int D = 128;
static_assert(IS_K == 0 || IS_K == 1 || IS_K == 2 || IS_K == 3, "relnax_q8_rotq: IS_K must be 0, 1, 2, or 3");
static_assert(IS_K != 1 || (NSG >= 1 && NSG <= 8 && (32 % NSG) == 0),
              "relnax_q8_rotq: IS_K == 1 requires NSG dividing 32");
static_assert((IS_K != 2 && IS_K != 3) || NSG == 4,
              "relnax_q8_rotq: IS_K == 2 or 3 requires NSG == 4");

const int LEN = x_shape[2];
const int64_t hs = x_strides[1];
const int64_t rs = x_strides[2];
const int64_t cs = x_strides[3];

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint3 tid = threadgroup_position_in_grid;
const uint col0 = lane * 4u;

constexpr float kInvH = as_type<float>(0x3DB504F3u); // 1.0f / sqrt(128.0f)
constexpr float kEps = 1.0e-12f;

if constexpr (IS_K == 2) {
  const int kb = int(tid.x);
  const int kv_head = int(tid.y);
  const int NK = (LEN + 31) / 32;
  const int k0 = kb * 32;
  const int nr = min(LEN - k0, 32);
  const uint lid = sg * 32u + lane;

  const device T* src_base = x + int64_t(kv_head) * hs + int64_t(k0) * rs + int64_t(lid) * cs;
  float vals[32];
  float col_amax = 0.0f;
  for (int t = 0; t < nr; ++t) {
    const float v = float(src_base[int64_t(t) * rs]);
    vals[t] = v;
    col_amax = max(col_amax, fabs(v));
  }

  // Each 16-column group occupies one half-simdgroup (lanes 0..15 or 16..31).
  float amax16 = col_amax;
  amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(8)));
  amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(4)));
  amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(2)));
  amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(1)));

  const float sc = amax16 > 0.0f ? precise::divide(amax16, 127.0f) : 0.0f;
  const float inv_sc = sc > 0.0f ? precise::divide(1.0f, sc) : 0.0f;
  if ((lid & 15u) == 0u) {
    scales[(int64_t(kv_head) * NK + kb) * 8 + int64_t(lid >> 4)] = sc;
  }

  device int8_t* dst_base = q + (int64_t(kv_head) * LEN + int64_t(k0)) * D + int64_t(lid);
  for (int t = 0; t < nr; ++t) {
    dst_base[int64_t(t) * D] = int8_t(clamp(rint(vals[t] * inv_sc), -127.0f, 127.0f));
  }
} else {
  // Precompute per-lane splitmix64 signs for columns col0..col0+3 when H_128 rotation is active.
  float sgn[4];
  if constexpr (NO_ROT == 0) {
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
      ulong z = ulong(col0 + i) + 0x9E3779B97F4A7C15ul;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
      z = z ^ (z >> 31);
      sgn[i] = (z & 1ul) == 0ul ? 1.0f : -1.0f;
    }
  }

  auto load_rot128 = [&](const device T* row_ptr) -> float4 {
    float4 xv;
    if (cs == 1) {
      xv = float4(*(const device vec<T, 4>*)(row_ptr + col0));
    } else {
      xv = float4(
          float(row_ptr[int64_t(col0) * cs]),
          float(row_ptr[int64_t(col0 + 1u) * cs]),
          float(row_ptr[int64_t(col0 + 2u) * cs]),
          float(row_ptr[int64_t(col0 + 3u) * cs]));
    }
    if constexpr (NO_ROT != 0) {
      return xv;
    } else {
      float v0 = xv.x * sgn[0];
      float v1 = xv.y * sgn[1];
      float v2 = xv.z * sgn[2];
      float v3 = xv.w * sgn[3];

      // Radix-2 FWHT over 128 elements: 2 register-local steps (stride 1, 2) + 5 simd_shuffle_xor steps.
      {
        const float a0 = v0, b0 = v1, a1 = v2, b1 = v3;
        v0 = a0 + b0;
        v1 = a0 - b0;
        v2 = a1 + b1;
        v3 = a1 - b1;
      }
      {
        const float a0 = v0, b0 = v2, a1 = v1, b1 = v3;
        v0 = a0 + b0;
        v2 = a0 - b0;
        v1 = a1 + b1;
        v3 = a1 - b1;
      }
#pragma clang loop unroll(full)
      for (uint lb = 1u; lb <= 16u; lb <<= 1u) {
        const bool neg = (lane & lb) != 0u;
        const float o0 = simd_shuffle_xor(v0, ushort(lb));
        const float o1 = simd_shuffle_xor(v1, ushort(lb));
        const float o2 = simd_shuffle_xor(v2, ushort(lb));
        const float o3 = simd_shuffle_xor(v3, ushort(lb));
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
      }
      return float4(v0, v1, v2, v3) * kInvH;
    }
  };

  auto store_q8 = [&](device int8_t* dst_row, float4 rv, float inv_sc) {
    const float4 qf = clamp(rint(rv * inv_sc), -127.0f, 127.0f);
    *(device char4*)(dst_row + col0) = char4(char(qf.x), char(qf.y), char(qf.z), char(qf.w));
  };

  if constexpr (IS_K == 0) {
    const int r = int(tid.x) * NSG + int(sg);
    if (r >= LEN) return;
    const int head = int(tid.y);
    const float4 rv = load_rot128(x + int64_t(head) * hs + int64_t(r) * rs);
    const float4 av = fabs(rv);
    const float amax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    const float sc = max(precise::divide(amax, 127.0f), kEps);
    const float inv_sc = precise::divide(1.0f, sc);
    store_q8(q + (int64_t(head) * LEN + int64_t(r)) * D, rv, inv_sc);
    if (lane == 0u) {
      scales[int64_t(head) * LEN + int64_t(r)] = sc;
    }
  } else if constexpr (IS_K == 3) {
    const int kb = int(tid.x);
    const int kv_head = int(tid.y);
    const int NK = (LEN + 31) / 32;
    const int k0 = kb * 32;
    const int nr = min(LEN - k0, 32);
    constexpr int K_PER_SG = 8;

    float4 rot[K_PER_SG];
    float lane_amax = 0.0f;
    const device T* src_base = x + int64_t(kv_head) * hs + int64_t(k0) * rs;
#pragma clang loop unroll(full)
    for (int i = 0; i < K_PER_SG; ++i) {
      const int t = int(sg) * K_PER_SG + i;
      if (t < nr) {
        const float4 rv = load_rot128(src_base + int64_t(t) * rs);
        rot[i] = rv;
        const float4 av = fabs(rv);
        lane_amax = max(lane_amax, max(max(av.x, av.y), max(av.z, av.w)));
      }
    }

    // 4 consecutive lanes (16 columns) share one V scale per 32-key block.
    float amax16 = lane_amax;
    amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(2)));
    amax16 = max(amax16, simd_shuffle_xor(amax16, ushort(1)));
    const uint grp = lane >> 2;
    threadgroup float tg_amax[4][8];
    if ((lane & 3u) == 0u) {
      tg_amax[sg][grp] = amax16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float blk_amax = max(max(tg_amax[0][grp], tg_amax[1][grp]), max(tg_amax[2][grp], tg_amax[3][grp]));
    const float sc = blk_amax > 0.0f ? precise::divide(blk_amax, 127.0f) : 0.0f;
    const float inv_sc = sc > 0.0f ? precise::divide(1.0f, sc) : 0.0f;

    device int8_t* dst_base = q + (int64_t(kv_head) * LEN + int64_t(k0)) * D;
#pragma clang loop unroll(full)
    for (int i = 0; i < K_PER_SG; ++i) {
      const int t = int(sg) * K_PER_SG + i;
      if (t < nr) {
        store_q8(dst_base + int64_t(t) * D, rot[i], inv_sc);
      }
    }
    if (sg == 0u && (lane & 3u) == 0u) {
      scales[(int64_t(kv_head) * NK + kb) * 8 + int64_t(grp)] = sc;
    }
  } else {
    const int kb = int(tid.x);
    const int kv_head = int(tid.y);
    const int NK = (LEN + 31) / 32;
    const int k0 = kb * 32;
    const int nr = min(LEN - k0, 32);
    constexpr int K_PER_SG = 32 / NSG;

    using rot_t = metal::conditional_t<
        (NO_ROT != 0 && metal::is_same_v<T, bfloat>),
        metal::vec<bfloat, 4>,
        metal::conditional_t<(NO_ROT != 0 && metal::is_same_v<T, half>), half4, float4>>;
    auto to_rot_t = [](float4 v) -> rot_t {
      if constexpr (metal::is_same_v<rot_t, metal::vec<bfloat, 4>>) {
        return metal::vec<bfloat, 4>(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
      } else {
        return rot_t(v);
      }
    };
    auto from_rot_t = [](rot_t v) -> float4 {
      if constexpr (metal::is_same_v<rot_t, metal::vec<bfloat, 4>>) {
        return float4(float(v.x), float(v.y), float(v.z), float(v.w));
      } else {
        return float4(v);
      }
    };
    rot_t rot[K_PER_SG];
    float sg_amax = 0.0f;
    const device T* src_base = x + int64_t(kv_head) * hs + int64_t(k0) * rs;
#pragma clang loop unroll(full)
    for (int i = 0; i < K_PER_SG; ++i) {
      const int t = int(sg) * K_PER_SG + i;
      if (t < nr) {
        const float4 rv = load_rot128(src_base + int64_t(t) * rs);
        rot[i] = to_rot_t(rv);
        const float4 av = fabs(rv);
        sg_amax = max(sg_amax, max(max(av.x, av.y), max(av.z, av.w)));
      }
    }

    sg_amax = simd_max(sg_amax);
    float block_amax = sg_amax;
    if constexpr (NSG > 1) {
      threadgroup float tg_amax[NSG];
      if (lane == 0u) {
        tg_amax[sg] = sg_amax;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      block_amax = tg_amax[0];
#pragma clang loop unroll(full)
      for (int s = 1; s < NSG; ++s) {
        block_amax = max(block_amax, tg_amax[s]);
      }
    }

    const float sc = max(precise::divide(block_amax, 127.0f), kEps);
    const float inv_sc = precise::divide(1.0f, sc);
    device int8_t* dst_base = q + (int64_t(kv_head) * LEN + int64_t(k0)) * D;
#pragma clang loop unroll(full)
    for (int i = 0; i < K_PER_SG; ++i) {
      const int t = int(sg) * K_PER_SG + i;
      if (t < nr) {
        store_q8(dst_base + int64_t(t) * D, from_rot_t(rot[i]), inv_sc);
      }
    }
    if (sg == 0u && lane == 0u) {
      scales[int64_t(kv_head) * NK + kb] = sc;
    }
  }
}
