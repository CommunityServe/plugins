//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/attn_qk_frag.metal at 60ae12c3 (imports rewired to the plugin kit).
// attn_qk_t.metal for a rank of 32 heads with nothing staged. One threadgroup: query row l against 128 of its keys
// (tile x), four simdgroups, each all 32 heads against 32 of the tile's keys. A lane loads its place of the tensor
// op's right operand straight from the keys' rows (the window's or the picked compressed rows; absent keys load
// zeros): of four keys 8 apart, four channels from c0 and four from c0 + 16, of each 32-deep step. The unit reads
// the queries itself: `q` for every step but the last two, `qt` (the roped last 64 channels) for those. Each score
// is the same contraction over the same channels in the same order into one f32 accumulator as attn_qk_t's, so the
// same word.
constexpr int KT = 128;
constexpr int HS = 32;
const int l = int(threadgroup_position_in_grid.y);
const int kt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
#ifdef DSV41_FRAG4
constexpr int H = 32, D = 512;
#else
const int H = q_shape[1];
const int D = q_shape[2];
#endif
const int NK = W + K;
const int n0 = int(simdgroup_index_in_threadgroup) * 32;
const ushort lane = ushort(thread_index_in_simdgroup);
const int c0 = 4 * int((lane & 1) | (((lane >> 3) & 1) << 1));
const int r8 = int(((lane >> 1) & 3) | (((lane >> 4) & 1) << 2));
const device T* krow[4];
bool live[4];
#pragma clang loop unroll(full)
for (int kq = 0; kq < 4; ++kq) {
  const int c = kt * KT + n0 + r8 + 8 * kq;
  if (c < W) {
    const int r = wp + l - (W - 1) + c;
    live[kq] = r >= 0 && r < Wk;
    krow[kq] = kw + size_t(max(r, 0)) * D;
  } else {
    const int r = picks[size_t(l) * K + (c - W)];
    live[kq] = r >= 0;
    krow[kq] = comp + size_t(max(r, 0)) * D;
  }
}
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    HS, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device T, dextents<int, 2>, tensor_inline> Q((device T*)(q + size_t(l) * H * D), dextents<int, 2>(D, H));
tensor<device T, dextents<int, 2>, tensor_inline> Qt((device T*)(qt + size_t(l) * H * 64), dextents<int, 2>(64, H));
auto q0 = Q.template slice<32, HS>(0, 0);
auto kb = op.template get_right_input_cooperative_tensor<T, T, float>();
auto cT = op.template get_destination_cooperative_tensor<decltype(q0), metal::remove_addrspace_t<decltype(kb)>, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
#ifdef DSV41_FRAG4
#pragma clang loop unroll_count(4)
#endif
for (int d = 0; d < D; d += 32) {
#pragma clang loop unroll(full)
  for (int kq = 0; kq < 4; ++kq) {
#pragma clang loop unroll(full)
    for (int hf = 0; hf < 2; ++hf) {
      const vec<T, 4> v = live[kq] ? *(const device vec<T, 4>*)(krow[kq] + d + hf * 16 + c0) : vec<T, 4>(T(0));
      const int b = hf * 16 + kq * 4;
      kb[b] = v[0]; kb[b + 1] = v[1]; kb[b + 2] = v[2]; kb[b + 3] = v[3];
    }
  }
  if (d < D - 64) {
    auto qa = Q.template slice<32, HS>(d, 0);
    op.run(qa, kb, cT);
  } else {
    auto qa = Qt.template slice<32, HS>(d - (D - 64), 0);
    op.run(qa, kb, cT);
  }
}
tensor<device float, dextents<int, 2>, tensor_inline> S((device float*)(s + size_t(l) * H * NK), dextents<int, 2>(NK, H));
auto so = S.template slice<32, HS>(kt * KT + n0, 0);
cT.store(so);
