namespace omlx_gqmm {
// The kit's AffineQ for Q4_K blocks: w = scale * q + offset in fp32, rounded once to T.
template <typename T>
struct GlmQ4K {
  using WT = T;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = 32;
  const device uint4* blocks;
  size_t at;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC void advance(const size_t n) thread {
    at += n;
  }
  METAL_FUNC P params(const int g) const thread {
    const float2 p = glm54_q4k(blocks, at + size_t(g));
    return P{p.x, p.y};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};
} // namespace omlx_gqmm
