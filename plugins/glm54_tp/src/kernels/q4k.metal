// The scale (x) and offset (y) of the 32 weights of group `g`. A block is llama.cpp's Q4_K head as four words: scale and
// offset of the block in half precision, then six bits of each for its eight groups.
inline float2 glm54_q4k(const device uint4* blocks, size_t g) {
  const uint4 b = blocks[g >> 3];
  const uint i = uint(g) & 7u;
  const uint at = 8u * (i & 3u);
  const uint low = b.w >> at;
  const uint s = i < 4u ? (b.y >> at) & 63u : (low & 15u) | ((b.y >> (at + 2u)) & 48u);
  const uint m = i < 4u ? (b.z >> at) & 63u : ((low >> 4u) & 15u) | ((b.z >> (at + 2u)) & 48u);
  const half2 d = as_type<half2>(b.x);
  return float2(float(d.x) * float(s), -float(d.y) * float(m));
}
