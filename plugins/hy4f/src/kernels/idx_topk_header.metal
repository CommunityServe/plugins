// copied_from: CommunityServe/plugins plugins/glm53f/src/kernels/dsa_prompt_index_header.metal
// (mlx-serve src/plugins/glm5_next/kernels/topk_expand_header.metal@c60de411 with MLX's sort
// order). Edits: the name; FAULT 3 (a planted fault, tests only) keeps -0.0 below 0.0.
// The order MLX's GPU sort (sort.h LessThan) puts the negated scores in, as an unsigned key that grows with the score:
// -0.0 equals 0.0, and a NaN, which sorts after every number among the negated scores, is below every score here.
template <int FAULT>
inline uint hy4f_idx_key(float x) {
    if (isnan(x)) return 0u;
    const uint u = as_type<uint>((FAULT != 3 && x == 0.0f) ? 0.0f : x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
