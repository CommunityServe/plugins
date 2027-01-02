// copied_from: mlx-serve src/plugins/glm5_next/kernels/dsa_select_header.metal at b41c29277.
// Integer comparisons preserve NaNs and signed zeros under fast math.
inline uint pool_key(float score) {
    const uint bits = as_type<uint>(score), mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    if (mag == 0u) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}
