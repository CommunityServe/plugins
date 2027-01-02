  // The splits' rows, two numbers a thread, and the scores, a lane a split: asked for in front of the first weights.
  static_assert(R == 1 && S <= 32 && D / 2 == NSG * 32 && H % HPG == 0, "one row, a lane a split, two numbers a thread");
  const uint base = uint(h) * S;
  const device float2* rows2 = (const device float2*)(pacc + base * D) + tid;
  float2 ask[S];
  #pragma clang loop unroll(full)
  for (int j = 0; j < S; ++j) ask[j] = rows2[j * (D / 2)];
  const float peak = lane < uint(S) ? pm[base + lane] : -INFINITY;
  const float mass = lane < uint(S) ? pl[base + lane] : 0.0f;
