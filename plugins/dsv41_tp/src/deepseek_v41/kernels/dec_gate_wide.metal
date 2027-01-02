// A lane's products in gate.metal's order: strip by strip, eight neighbours of each.
constexpr int E = GE * NGT;
const int e0 = (int(role) - MIX - 1) * GE + int(sg);
if (int(sg) < GE) {
  float acc = 0.0f;
  const threadgroup uint4* row8 = (const threadgroup uint4*)t_h + lane;
  const device uint4* gate8 = (const device uint4*)gw + e0 * (DD / 8) + lane;
  #pragma clang loop unroll(disable)
  for (int block = 0; block < DD / 8; block += 4 * 32) {
    uint4 xs[4], ws[4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
      ws[j] = gate8[block + 32 * j];
      xs[j] = row8[block + 32 * j];
    }
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j)
      #pragma clang loop unroll(full)
      for (int p = 0; p < 4; ++p) {
        const bfloat2 a = as_type<bfloat2>(xs[j][p]);
        const bfloat2 b = as_type<bfloat2>(ws[j][p]);
        acc += float(a.x) * float(b.x);
        acc += float(a.y) * float(b.y);
      }
  }
  const float v0 = metal::simd_sum(acc);
  if (lane == 0) metal::atomic_store_explicit((device metal::atomic_float*)logits + e0, v0, metal::memory_order_relaxed);
}
