typedef bfloat T;
uint lane = thread_index_in_simdgroup;
uint sg = thread_position_in_grid.y;
uint slot = thread_position_in_grid.z;
uint eid = inds[slot];
constexpr uint K = INNER;
constexpr uint N = OUTER;
constexpr uint K_by_gs = K / 64;
uint n = sg * FOLD + lane % FOLD;
uint p = lane / FOLD * FOLD;
// 32 rows per block, eight words per row. The same lane returns four blocks later.
uint base = eid * (N * K_by_gs) + (n / 32) * (32 * K_by_gs) + (p / 8) * 32;
uint side = base + n % 32;
uint word = side * 8 + p % 8;
uint xbase = slot * K + p * 8;

constexpr int IT = INNER / 256;
uint wa[IT * FOLD];
#pragma clang loop unroll(full)
for (int i = 0; i < IT; ++i) {
  #pragma clang loop unroll(full)
  for (int j = 0; j < FOLD; ++j) wa[i * FOLD + j] = w_q[word + i * 1024 + j];
}
float av[4];
#pragma clang loop unroll(full)
for (int j = 0; j < FOLD; ++j) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < IT; ++i) {
    float sa = float(scales[side + i * 128]);
    float ba = float(biases[side + i * 128]);
    for (int h = 0; h < 8; h += 4) {
      uint xi = xbase + i * 256 + j * 8 + h;
      float x0 = float(x[xi + 0]);
      float x1 = float(x[xi + 1]);
      float x2 = float(x[xi + 2]);
      float x3 = float(x[xi + 3]);
      uint qa = wa[i * FOLD + j] >> (h * 4);
      a0 += x0 * (float((qa >> 0) & 15u) * sa + ba);
      a1 += x1 * (float((qa >> 4) & 15u) * sa + ba);
      a2 += x2 * (float((qa >> 8) & 15u) * sa + ba);
      a3 += x3 * (float((qa >> 12) & 15u) * sa + ba);
    }
  }
  av[j] = (a0 + a1) + (a2 + a3);
}
// Four consecutive leaves of the M5 adjacent-pair tree fit in the lane.
// The low two lane bits select the output, so the first shuffle is by four.
float acc;
if constexpr (FOLD == 1) {
  acc = simd_sum(av[0]);
} else {
  acc = (av[0] + av[1]) + (av[2] + av[3]);
  acc += simd_shuffle_xor(acc, 4);
  acc += simd_shuffle_xor(acc, 8);
  acc += simd_shuffle_xor(acc, 16);
}
if (lane < FOLD) {
  y[slot * N + n] = T(acc);
}
