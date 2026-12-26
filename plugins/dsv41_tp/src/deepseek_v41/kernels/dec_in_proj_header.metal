//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/dec_in_proj_header.metal at 60ae12c3 (imports rewired to the plugin kit).
inline float2 dsv41_bf2(uint w) { return float2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u)); }
