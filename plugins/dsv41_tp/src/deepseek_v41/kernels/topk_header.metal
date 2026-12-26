//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/topk_header.metal at 60ae12c3 (imports rewired to the plugin kit).
inline uint dsv41_key(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}