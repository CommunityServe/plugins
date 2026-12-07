// hy4f (`Model.verify_idx`): the indexer's query side between its two projections and its score matmul in one launch,
// for decode and verify rows (`model.indexerQuery` and `model.headSumLogits`' head weights):
// - `qm` f32 [NQ, NH HD]: the query projection's output (`q_resid @ query_projection`); `q` f32 [NH, NQ, HD] = its
//   heads moved first (the composed path's reshape and transpose), the first HD - ROPE dims as they are, the last
//   ROPE roped at position off[0] + row by MLX's fast::rope (traditional pairs, base 2^as_float(LOG2B), scale 1) as
//   the composed path's rope of the strided slice and its concat write them;
// - `hwm` f32 [NQ, NH]: the head-weight projection's output; `w` f32 [NH, NQ] = hwm transposed times `sc[0]` (one
//   rounded product, MLX's `multiply`: an fma with -0.0), as the composed path's multiply and transpose copy.
// One thread a value of q: grid (HD, NQ, NH).
// copied_from: MLX c69303b0 mlx/backend/metal/kernels/rope.metal `rope_single` / `rope_impl` (MIT; forward,
// traditional, T float: the statements in their order) by way of turboexl3 a5b5a7b
// src/models/hy4f/kernels/qrope/qrope_rot.metal (0 of 229.7M words differ from MLX's fast::rope); edits: the pair's
// two values read from `qm`, the head-first layout, the head weights.
// FAULT (tests only): 1 MLX's non-traditional (NeoX) pairs; 2 the position one row late.
constexpr uint NOPE = uint(HD) - uint(ROPE);
constexpr uint RH = uint(ROPE) / 2u;
static_assert(uint(ROPE) % 2u == 0u && uint(ROPE) <= uint(HD) && NOPE % 2u == 0u, "hy4f idx qprep: even rope dims, pairs on even dims");
const uint c = thread_position_in_grid.x;
const uint row = thread_position_in_grid.y;
const uint h = thread_position_in_grid.z;
if (c >= uint(HD) || row >= uint(NQ) || h >= uint(NH)) return;
const ulong src = ulong(row) * ulong(NH) * ulong(HD) + ulong(h) * ulong(HD);
const ulong dst = (ulong(h) * ulong(NQ) + ulong(row)) * ulong(HD) + ulong(c);
if (c == 0u) w[ulong(h) * ulong(NQ) + ulong(row)] = metal::fma(hwm[ulong(row) * ulong(NH) + ulong(h)], sc[0], -0.0f);
if (c < NOPE) {
    q[dst] = qm[src + c];
    return;
}
const uint e = c - NOPE;
// the pair: MLX's traditional (dims 2 i and 2 i + 1 of the rope part); FAULT 1 the NeoX pair (i and i + ROPE / 2)
const uint ip = FAULT == 1 ? (e % RH) : (e >> 1u);
const bool second = FAULT == 1 ? (e >= RH) : ((e & 1u) != 0u);
const uint ea = FAULT == 1 ? ip : 2u * ip;
const uint eb = FAULT == 1 ? ip + RH : 2u * ip + 1u;
const float base = as_type<float>(int(LOG2B));
const int pos0 = off[0] + (FAULT == 2 ? 1 : 0);
float d = static_cast<float>(ip) / static_cast<float>(RH);
float inv_freq = metal::precise::exp2(-d * base);
const float scale = 1.0f;
float Lp = scale * static_cast<float>(row + uint(pos0));
float theta = Lp * inv_freq;
float costheta = metal::fast::cos(theta);
float sintheta = metal::fast::sin(theta);
const float x1 = qm[src + NOPE + ea];
const float x2 = qm[src + NOPE + eb];
float rx1 = x1 * costheta - x2 * sintheta;
float rx2 = x1 * sintheta + x2 * costheta;
q[dst] = second ? rx2 : rx1;
