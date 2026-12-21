// INT8 NAX Indexer scorer (`DS41_HINT8_PF_IDX_I8`) for DeepSeek-V4.1 wide prompt spans (Apple10 Metal 4 MPP).
// Two entry points selected by `#ifdef IDX_I8_QUANT_BODY`:
//   1. `dsv41_idx_quant_i8`: zero-SMEM, zero-barrier coalesced BF16->INT8 quantizer for D=128
//      (4 threads/row, 32 elems/thread, 8 rows/simdgroup -> ~800 GB/s).
//   2. `dsv41_pf_idx_score_i8`: 16x32x32 INT8xINT8->INT32 NAX (4 steps over 128 channels vs 8 in bf16,
//      half the register pressure for ct_b0..ct_b3, half the key DRAM bandwidth, 2x NAX TOPS).
// Exact algebraic factoring for positive scales s_q >= 0, s_k >= 0:
//   sum_h w_h * relu(s_{q,h} * s_{k,n} * dot(q_i8_h, k_i8_n))
//     = s_{k,n} * sum_h (w_h * wsc * s_{q,h}) * relu(dot(q_i8_h, k_i8_n)).
// @qs_write_inputs: none

#ifdef IDX_I8_QUANT_BODY

const int M = x_shape[0];
const int row = int(thread_position_in_grid.y);
if (row >= M) return;
const uint sub = thread_position_in_threadgroup.x; // 0..3, each lane owns 32 contiguous dims of 128

float v[32];
float am = 0.0f;
if constexpr (IS_F32 != 0) {
  const device float4* s4 = (const device float4*)(x + size_t(row) * 128 + size_t(sub) * 32);
#pragma clang loop unroll(full)
  for (short w = 0; w < 8; ++w) {
    const float4 q = s4[w];
    const float f0 = float(bfloat(q.x));
    const float f1 = float(bfloat(q.y));
    const float f2 = float(bfloat(q.z));
    const float f3 = float(bfloat(q.w));
    v[w * 4 + 0] = f0;
    v[w * 4 + 1] = f1;
    v[w * 4 + 2] = f2;
    v[w * 4 + 3] = f3;
    am = metal::max(am, metal::max(metal::max(metal::fabs(f0), metal::fabs(f1)), metal::max(metal::fabs(f2), metal::fabs(f3))));
  }
} else {
  const device uint4* s4 = (const device uint4*)(x + size_t(row) * 128 + size_t(sub) * 32);
  const uint4 rs[4] = {s4[0], s4[1], s4[2], s4[3]};
#pragma clang loop unroll(full)
  for (short w = 0; w < 4; ++w) {
    const uint words[4] = {rs[w].x, rs[w].y, rs[w].z, rs[w].w};
#pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
      const bfloat2 bp = as_type<bfloat2>(words[j]);
      const float f0 = float(bp.x);
      const float f1 = float(bp.y);
      v[w * 8 + j * 2 + 0] = f0;
      v[w * 8 + j * 2 + 1] = f1;
      am = metal::max(am, metal::max(metal::fabs(f0), metal::fabs(f1)));
    }
  }
}
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(1)));
am = metal::max(am, metal::simd_shuffle_xor(am, ushort(2)));
if (sub == 0u) xs[size_t(row)] = am * (1.0f / 127.0f);

const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
uint packed[8];
#pragma clang loop unroll(full)
for (short w = 0; w < 8; ++w) {
  const char4 c = char4(
      int8_t(metal::clamp(metal::rint(v[w * 4 + 0] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 1] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 2] * inv), -127.0f, 127.0f)),
      int8_t(metal::clamp(metal::rint(v[w * 4 + 3] * inv), -127.0f, 127.0f)));
  packed[w] = as_type<uint>(c);
}
device uint4* d4 = (device uint4*)(xq + size_t(row) * 128 + size_t(sub) * 32);
d4[0] = uint4(packed[0], packed[1], packed[2], packed[3]);
d4[1] = uint4(packed[4], packed[5], packed[6], packed[7]);

#else

constexpr auto desc = matmul2d_descriptor(
    16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, metal::execution_simdgroup> op;
const uint lane = thread_index_in_simdgroup;
const int L = w_shape[0];
const int nkeys = keys_q_shape[0];
const int ratio = meta[1];
const int row = int(threadgroup_position_in_grid.y) * NSG + int(simdgroup_index_in_threadgroup);
if (row >= L) return;
const int ntiles = (nkeys + 15) / 16;
const int nranges = int(threadgroups_per_grid.x);
const int per = (ntiles + nranges - 1) / nranges;
const int t0 = int(threadgroup_position_in_grid.x) * per;
const int t1 = min(ntiles, t0 + per);
if (t0 >= t1) return;
const ushort qid = lane >> 2;
const ushort fm = (qid & 4) | ((lane >> 1) & 3);
const ushort f4 = (qid & 2) | (lane & 1);
const ushort fn = f4 * 4;

// Only 4 right operands ct_b0..ct_b3 (K=32 x 4 = 128 channels) vs 8 in bf16!
auto ct_a = op.get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_b0 = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_b1 = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_b2 = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_b3 = op.get_right_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = op.get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b0)>, int>();

  thread uint* cta_u = (thread uint*)&ct_a;
  thread uint* ctb_u = (thread uint*)&ct_b0;
  (void)ctb_u;
#define LOAD_B(KS, CT) {                                                                                    \
  const int d0_ = (KS) * 32 + int(fn);                                                                      \
  thread uint* bu_ = (thread uint*)&(CT);                                                                   \
  _Pragma("unroll") for (ushort tn = 0; tn < 2; ++tn)                                                       \
    _Pragma("unroll") for (ushort i = 0; i < 2; ++i) {                                                      \
      const device int8_t* qp_ = q_q + (size_t(row) * 32 + tn * 16 + fm + i * 8) * 128 + d0_;               \
      bu_[tn * 2 + i] = *(const device uint*)(qp_);                                                         \
      bu_[4 + tn * 2 + i] = *(const device uint*)(qp_ + 16);                                                \
    }                                                                                                       \
}
LOAD_B(0, ct_b0)
LOAD_B(1, ct_b1)
LOAD_B(2, ct_b2)
LOAD_B(3, ct_b3)
#undef LOAD_B

// Fold wsc[0] and per-head q_s[row, h] right into wv[h] (zero extra ops in inner loop!)
float wv[8];
const float ws_g = wsc[0];
#pragma clang loop unroll(full)
for (ushort tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
  for (ushort j = 0; j < 4; ++j) {
    const int h_idx = int(tn) * 16 + int(fn) + int(j);
    wv[tn * 4 + j] = float(w[size_t(row) * 32 + h_idx]) * ws_g * q_s[size_t(row) * 32 + h_idx];
  }

const int seen = min((meta[0] + row + 1) / ratio, nkeys);
const int live_end = min(t1, (seen + 15) / 16);
device float* out_row = scores + size_t(row) * nkeys;

// Software-pipelined 16-key tile loads: each lane loads 2 keys x 4 steps x (char4 lo, char4 hi) = 32 B/key (half of bf16!).
uint a0_lo[4], a0_hi[4], a1_lo[4], a1_hi[4];
float ks0_cur = 0.0f, ks1_cur = 0.0f;
#define LOAD_KEYS(TILE, LO0, HI0, LO1, HI1, KS0, KS1) {                                                     \
  const int n0_ = min((TILE) * 16 + int(fm), nkeys - 1);                                                    \
  const int n1_ = min((TILE) * 16 + int(fm) + 8, nkeys - 1);                                                \
  const device int8_t* k0_ = keys_q + size_t(n0_) * 128 + int(fn);                                          \
  const device int8_t* k1_ = keys_q + size_t(n1_) * 128 + int(fn);                                          \
  KS0 = keys_s[size_t(n0_)];                                                                                \
  KS1 = keys_s[size_t(n1_)];                                                                                \
  _Pragma("unroll") for (ushort c = 0; c < 4; ++c) {                                                        \
    LO0[c] = *(const device uint*)(k0_ + c * 32);                                                           \
    HI0[c] = *(const device uint*)(k0_ + c * 32 + 16);                                                      \
    LO1[c] = *(const device uint*)(k1_ + c * 32);                                                           \
    HI1[c] = *(const device uint*)(k1_ + c * 32 + 16);                                                      \
  }                                                                                                         \
}
if (t0 < live_end) LOAD_KEYS(t0, a0_lo, a0_hi, a1_lo, a1_hi, ks0_cur, ks1_cur)
for (int tile = t0; tile < live_end; ++tile) {
  uint b0_lo[4], b0_hi[4], b1_lo[4], b1_hi[4];
  float ks0_nxt = 0.0f, ks1_nxt = 0.0f;
  if (tile + 1 < live_end) LOAD_KEYS(tile + 1, b0_lo, b0_hi, b1_lo, b1_hi, ks0_nxt, ks1_nxt)
#pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) ct_c[e] = 0;
#define STEP(KS, CT_B) {                                                                                    \
  cta_u[0] = a0_lo[KS];                                                                                     \
  cta_u[1] = a1_lo[KS];                                                                                     \
  cta_u[2] = a0_hi[KS];                                                                                     \
  cta_u[3] = a1_hi[KS];                                                                                     \
  op.run(ct_a, CT_B, ct_c);                                                                                 \
}
  STEP(0, ct_b0)
  STEP(1, ct_b1)
  STEP(2, ct_b2)
  STEP(3, ct_b3)
#undef STEP
  float s0 = 0.0f, s1 = 0.0f;
#pragma clang loop unroll(full)
  for (ushort tn = 0; tn < 2; ++tn)
#pragma clang loop unroll(full)
    for (ushort j = 0; j < 4; ++j) {
      const int d0 = ct_c[tn * 8 + j];
      const int d1 = ct_c[tn * 8 + 4 + j];
      if (d0 > 0) s0 = metal::fma(float(d0), wv[tn * 4 + j], s0);
      if (d1 > 0) s1 = metal::fma(float(d1), wv[tn * 4 + j], s1);
    }
  s0 += simd_shuffle_xor(s0, ushort(1));
  s0 += simd_shuffle_xor(s0, ushort(8));
  s1 += simd_shuffle_xor(s1, ushort(1));
  s1 += simd_shuffle_xor(s1, ushort(8));
  if (f4 == 0) {
    const int n0 = tile * 16 + int(fm), n1 = n0 + 8;
    if (n0 < nkeys) out_row[n0] = n0 < seen ? (s0 * ks0_cur) : -INFINITY;
    if (n1 < nkeys) out_row[n1] = n1 < seen ? (s1 * ks1_cur) : -INFINITY;
  }
#pragma clang loop unroll(full)
  for (ushort c = 0; c < 4; ++c) {
    a0_lo[c] = b0_lo[c];
    a0_hi[c] = b0_hi[c];
    a1_lo[c] = b1_lo[c];
    a1_hi[c] = b1_hi[c];
  }
  ks0_cur = ks0_nxt;
  ks1_cur = ks1_nxt;
}
#undef LOAD_KEYS
for (int n = max(t0, live_end) * 16 + int(lane); n < t1 * 16 && n < nkeys; n += 32)
  out_row[n] = -INFINITY;

#endif
