//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/attn_pv_frag.metal at 60ae12c3 (imports rewired to the plugin kit).
// attn_pv.metal for a rank of 32 heads with nothing staged. One threadgroup: query row l, output columns
// [128 x, 128 x + 128), four simdgroups, each all 32 heads by 32 of the columns. Per step of 32 keys (the window's
// rows, then the picks in their order) a lane loads its place of the tensor op's right operand straight from the
// keys' rows (absent keys load zeros): of four of the step's keys 8 apart, four columns from c0 and four from
// c0 + 16. The unit reads the probabilities `p` itself. Each output is the same contraction over the same keys in
// the same 32-key steps into one f32 accumulator as attn_pv's, then attn_pv's own epilogue, so the same word.
// GROUPED: the last RD channels leave inverse-roped at position meta[6] + l and the heads land as `attnOut`'s
// grouped projection reads them, [G, L, H / G * D]; else [L, H, D] as summed.
constexpr int DT = 128;
constexpr int HS = 32;
constexpr int NP = 4;
const int l = int(threadgroup_position_in_grid.y);
const int dt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
#ifdef DSV41_FRAG4
constexpr int H = 32, D = 512;
#else
const int H = meta[4];
const int D = meta[5];
#endif
const int NK = W + K;
const int h0 = 0;
const int n0 = int(simdgroup_index_in_threadgroup) * (DT / NP);
const ushort lane = ushort(thread_index_in_simdgroup);
const int c0 = 4 * int((lane & 1) | (((lane >> 3) & 1) << 1));
const int r8 = int(((lane >> 1) & 3) | (((lane >> 4) & 1) << 2));
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    HS, DT / NP, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device PT, dextents<int, 2>, tensor_inline> P((device PT*)(p + size_t(l) * H * NK), dextents<int, 2>(NK, H));
auto p0 = P.template slice<32, HS>(0, h0);
auto kb = op.template get_right_input_cooperative_tensor<PT, T, float>();
auto cT = op.template get_destination_cooperative_tensor<decltype(p0), metal::remove_addrspace_t<decltype(kb)>, float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
const int col = dt * DT + n0 + c0;
for (int ks = 0; ks < NK / 32; ++ks) {
#pragma clang loop unroll(full)
  for (int kq = 0; kq < 4; ++kq) {
    const int c = ks * 32 + r8 + 8 * kq;
    const device T* vrow;
    bool live;
    if (c < W) {
      const int r = wp + l - (W - 1) + c;
      live = r >= 0 && r < Wk;
      vrow = kw + size_t(max(r, 0)) * D;
    } else {
      const int r = picks[size_t(l) * K + (c - W)];
      live = r >= 0;
      vrow = comp + size_t(max(r, 0)) * D;
    }
#pragma clang loop unroll(full)
    for (int ch = 0; ch < 2; ++ch) {
      const vec<T, 4> v = live ? *(const device vec<T, 4>*)(vrow + col + ch * 16) : vec<T, 4>(T(0));
      const int b = (kq / 2) * 16 + ch * 8 + (kq % 2) * 4;
      kb[b] = v[0]; kb[b + 1] = v[1]; kb[b + 2] = v[2]; kb[b + 3] = v[3];
    }
  }
  auto pa = P.template slice<32, HS>(ks * 32, h0);
  op.run(pa, kb, cT);
}
if (GROUPED) {
  const int L = meta[7];
#ifdef DSV41_FRAG4
  // Each group of four registers holds consecutive columns of the same head.
  constexpr int G = 4, pack = 4;
#else
  const int G = meta[8];
  constexpr int pack = 2;
#endif
  const int hg = H / G;
  const float pos = float(meta[6] + l);
  const int head = D - RD;
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); i += pack) {
    const auto ix = cT.get_multidimensional_index(i);
    const int d = dt * DT + n0 + int(ix[0]);
    const int h = h0 + int(ix[1]);
    vec<OT, pack> values;
#pragma clang loop unroll(full)
    for (int j = 0; j < pack; j += 2) {
      float a = cT[i + j], b = cT[i + j + 1];
      if (d >= head) {
        const float theta = pos * (1.0f / periods[(d + j - head) / 2]);
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
        const float ra = a * cs - b * sn;
        b = a * sn + b * cs;
        a = ra;
      }
      values[j] = OT(a);
      values[j + 1] = OT(b);
    }
    device OT* dst = o + (size_t(h / hg) * L + l) * size_t(hg * D) + size_t(h % hg) * D + d;
    *(device vec<OT, pack>*)dst = values;
  }
} else {
  auto oT = op.template get_destination_cooperative_tensor<decltype(p0), metal::remove_addrspace_t<decltype(kb)>, OT>();
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i) oT[i] = OT(cT[i]);
  tensor<device OT, dextents<int, 2>, tensor_inline> O((device OT*)(o + size_t(l) * H * D), dextents<int, 2>(D, H));
  auto oo = O.template slice<DT / NP, HS>(dt * DT + n0, h0);
  oT.store(oo);
}
