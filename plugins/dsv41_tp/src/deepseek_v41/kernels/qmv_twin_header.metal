//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/qmv_twin_header.metal at 60ae12c3 (imports rewired to the plugin kit).
// fp8.h's fp8_e4m3 as a float (MLX 266a9bd0, `operator float16_t` then `operator float`): the code's bits placed in a
// half that holds the value over 2^8, scaled back in half and widened.
inline float dsv41_qmv_e4m3(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  half scaled = converted * 256.0;
  return static_cast<float>(scaled);
}

// fp8.h's fp8_e8m0 as a float (`operator float`): 2^(bits - 127).
inline float dsv41_qmv_e8m0(uint8_t bits) {
  uint32_t out = (bits == 0)
      ? 0x400000
      : (bits == 0xFF ? 0x7FC00000 : (static_cast<uint16_t>(bits) << 23));
  return as_type<float>(out);
}
