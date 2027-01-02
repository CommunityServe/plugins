/// Four scores' order as unsigned integers. Bit tests, since fast math may drop a float NaN test.
METAL_FUNC uint4 nc_ranks(const device float* x, int j, int n) {
  uint4 u = uint4(0xffffffffu);
  if (j + 4 <= n) u = as_type<uint4>(float4(*(const device packed_float4*)(x + j)));
  else for (int i = 0; j + i < n; ++i) u[i] = as_type<uint>(x[j + i]);
  const uint4 size = u & 0x7fffffffu;
  const uint4 r = select(u ^ 0x80000000u, ~u, u > 0x7fffffffu);
  return select(select(r, uint4(0x80000000u), size == 0u), uint4(0), size > 0x7f800000u);
}
