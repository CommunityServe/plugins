// Four of a row's weights as stored: chunk `c` of sixteen, quarter `h` of it.
template <int BITS>
inline float4 glm54_four(const device uint* w, size_t c, int h) {
  if (BITS == 4) return float4((uint4(w[c * 2 + h / 2]) >> (uint4(0, 4, 8, 12) + 16u * uint(h & 1))) & 15u);
  return float4((uint4(w[c * 4 + h]) >> uint4(0, 8, 16, 24)) & 255u);
}

template <typename T>
inline float4 glm54_load4(const device T* x) { return float4(float(x[0]), float(x[1]), float(x[2]), float(x[3])); }

// silu(gate) * up of an output row for M tokens that share the expert, whose weights are read once. `toks` has four bits
// for each of them, its number; `slots` four bits for each token of the round, where its result goes. A lane reads WIDTH
// neighbours, which share a scale.
template <typename T, typename P, int K, int M, int BITS, int WIDTH, int SLOTS>
inline void glm54_gateup(const device T* x, uint toks, uint slots, const device uint* gw,
    const device uint* uw, P scales, size_t row, int n, int out, const device T* sigtab, device T* y, uint lane) {
  float ag[M] = {0.0f};
  float au[M] = {0.0f};
  for (int kk = int(lane) * WIDTH; kk < K; kk += 32 * WIDTH) {
    const size_t c = row * (K / 16) + kk / 16;
    const float4 p = scales(row, kk);
    if (M == 1) {
      // One token: its products with the stored integers, then the scale and the offset.
      const device T* xt = x + size_t(toks & 15u) * K + kk;
      float dg = 0.0f, du = 0.0f;
      float4 xs = float4(0.0f);
      _Pragma("clang loop unroll(full)") for (int h = 0; h < WIDTH / 4; ++h) {
        const float4 v = glm54_load4(xt + 4 * h);
        dg += dot(v, glm54_four<BITS>(gw, c + h / 4, h & 3));
        du += dot(v, glm54_four<BITS>(uw, c + h / 4, h & 3));
        xs += v;
      }
      const float sum = (xs.x + xs.y) + (xs.z + xs.w);
      ag[0] += p.x * dg + p.y * sum;
      au[0] += p.z * du + p.w * sum;
    } else {
      _Pragma("clang loop unroll(full)") for (int h = 0; h < WIDTH / 4; ++h) {
        const float4 g = glm54_four<BITS>(gw, c + h / 4, h & 3) * p.x + p.y;
        const float4 u = glm54_four<BITS>(uw, c + h / 4, h & 3) * p.z + p.w;
        _Pragma("clang loop unroll(full)") for (int m = 0; m < M; ++m) {
          const float4 v = glm54_load4(x + size_t((toks >> (4 * m)) & 15u) * K + kk + 4 * h);
          ag[m] += dot(v, g);
          au[m] += dot(v, u);
        }
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (int m = 0; m < M; ++m) {
    const float g = simd_sum(ag[m]);
    const float u = simd_sum(au[m]);
    if (lane == 0) {
      const T gt = T(g);
      const uint t = (toks >> (4 * m)) & 15u;
      y[size_t(t * SLOTS + ((slots >> (4u * t)) & 15u)) * n + out] = (gt * sigtab[as_type<ushort>(gt)]) * T(u);
    }
  }
}

// Scale and offset of the gate's and the up's weights at an input, from Q4_K blocks and from affine groups.
template <int K>
struct Glm54Blocks {
  const device uint4* g;
  const device uint4* u;
  float4 operator()(size_t row, int kk) const {
    const size_t i = row * (K / 32) + kk / 32;
    return float4(glm54_q4k(g, i), glm54_q4k(u, i));
  }
};
template <typename T, int K, int SGS>
struct Glm54Groups {
  const device T* gs;
  const device T* gb;
  const device T* us;
  const device T* ub;
  float4 operator()(size_t row, int kk) const {
    const size_t i = row * (K / SGS) + kk / SGS;
    return float4(float(gs[i]), float(gb[i]), float(us[i]), float(ub[i]));
  }
};
