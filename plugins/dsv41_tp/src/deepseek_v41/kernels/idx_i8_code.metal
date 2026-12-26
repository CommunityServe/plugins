//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/idx_i8_code.metal at 60ae12c3 (imports rewired to the plugin kit).
const uint i = thread_position_in_grid.x;
const uint v = i >> 5;
const uint lane = i & 31u;
const size_t at = size_t(v) * 128 + lane * 4;
// Move one power of two between operands only in the integer representation.
// The fallback and the query copy both use the original bf16 values.
int shift[4];
float f[4];
// Exponents biased by 2048, so the reductions are unsigned.
uint lo = 0xFFFFu, hi = 0u, nz = 0u, bad = 0u;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  // The value as bf16, which is what the scorer's bf16 arm reads.
  f[j] = float(bfloat(x[at + j]));
  const uint c = lane * 4 + j;
  const bool selected = BALANCE == 1 ? (c < 64 || c >= 118) : (BALANCE == 2 && c >= 96 && c < 114);
  shift[j] = selected ? (QUERY ? -1 : 1) : 0;
  const uint mag = as_type<uint>(f[j]) & 0x7FFFFFFFu;
  if (mag != 0u) {
    const int ex = int(mag >> 23);
    nz += 1u;
    bad |= uint(ex == 0 || ex == 255);
    lo = metal::min(lo, uint(ex + 1898 + shift[j]) + metal::ctz(mag | 0x800000u));
    hi = metal::max(hi, uint(ex + 1921 + shift[j]));
  }
}
const int unit = int(metal::simd_min(lo)) - 2048;
const int top = int(metal::simd_max(hi)) - 2048;
nz = metal::simd_sum(nz);
bad = metal::simd_max(bad);
const bool ok = bad == 0u && nz > uint(NZ) && top - unit <= SPAN && unit >= -EMAX && unit <= EMAX;
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) {
  const float s = as_type<float>(uint(127 + shift[j] - (ok ? unit : 0)) << 23);
  codes[at + j] = ok ? int8_t(int(f[j] * s)) : int8_t(0);
}
if (lane == 0u) exps[v] = ok ? int8_t(unit) : int8_t(-128);
