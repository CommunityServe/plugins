// mlx-serve's idx_nax_wide.metal for DeepSeek-V4.1 (MIT, see NOTICE), a tile of keys a threadgroup. A simdgroup takes a
// row's 32 heads to 32 keys in one product, so the sum over the heads needs no other store, and up to 3 rows take turns
// over keys that come from memory once.
constexpr int KEYS = 32, D = 128, TURNS = 3, ROWS = 8 * TURNS;
const int S = q_shape[0], P = k_shape[0];
const int before = params[0];
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const ushort lane = thread_index_in_simdgroup;
const ushort qid = lane >> 2;
const ushort fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
const int s0 = int(threadgroup_position_in_grid.y) * ROWS, n0 = int(threadgroup_position_in_grid.x) * KEYS;

threadgroup T kt[KEYS * D];
// 256 threads: 8 a key, 16 numbers each.
{
  const int n = n0 + int(tid >> 3), c = int(tid & 7) * 16;
  // By number: a view of the keys may start anywhere.
  #pragma clang loop unroll(full)
  for (int j = 0; j < 16; ++j) kt[(tid >> 3) * D + c + j] = k[size_t(metal::min(n, P - 1)) * D + c + j];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

using ext = metal::dextents<int, 2>;
constexpr auto desc = matmul2d_descriptor(32, KEYS, D, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, metal::execution_simdgroup> op;
tensor<threadgroup T, ext, metal::tensor_inline> keys(kt, ext(D, KEYS), metal::array<int, 2>{1, D});
auto b = keys.template slice<D, KEYS>(0, 0);
#pragma clang loop unroll(full)
for (int turn = 0; turn < TURNS; ++turn) {
  const int s = s0 + int(sg) + turn * 8;
  if (s >= S) break;
  const int seen = metal::min(before + s + 1, P);
  if (n0 >= seen) {
    if (n0 + int(lane) < P) out[size_t(s) * P + n0 + lane] = -1e30f;
    continue;
  }
  const device float* weights = w + size_t(s) * 32 + fm;
  tensor<device T, ext, metal::tensor_inline> heads((device T*)(q + size_t(s) * 32 * D), ext(D, 32), metal::array<int, 2>{1, D});
  auto a = heads.template slice<D, 32>(0, 0);
  auto c = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
  op.run(a, b, c);
  #pragma clang loop unroll(full)
  for (int tn = 0; tn < 2; ++tn) {
    float4 x = 0.0f;
    // Heads fm, fm + 8, fm + 16, fm + 24, then the lanes that hold the others: the order of `scores_few.metal`.
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const int e = (i >> 1) * 16 + tn * 8 + (i & 1) * 4;
      x += metal::max(float4(c[e], c[e + 1], c[e + 2], c[e + 3]), 0.0f) * weights[i * 8];
    }
    x += metal::simd_shuffle_xor(x, ushort(2));
    x += metal::simd_shuffle_xor(x, ushort(4));
    x += metal::simd_shuffle_xor(x, ushort(16));
    if (fm == 0) {
      #pragma clang loop unroll(full)
      for (int j = 0; j < 4; ++j) {
        const int n = n0 + tn * 16 + fn + j;
        if (n < P) out[size_t(s) * P + n] = n < seen ? x[j] : -1e30f;
      }
    }
  }
}
