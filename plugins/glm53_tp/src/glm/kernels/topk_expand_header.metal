// copied_from: mlx-serve src/plugins/glm5_next/kernels/topk_expand_header.metal at 70727897.
inline uint msv_score_key(float x) {
    const uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}