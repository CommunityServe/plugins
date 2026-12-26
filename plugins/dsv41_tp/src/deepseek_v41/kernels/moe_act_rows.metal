//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/moe_act_rows.metal at 60ae12c3 (trimmed).
// moe_act_rows (draft_act.zig): a decode-width MoE activation as its op chain makes it, one thread an
// output: gate and up widened to f32, MLX's minimum (gate, limit) and clip (up, -limit, limit), each keeping a NaN first
// operand, the sigmoid of the clamped gate read from `sig` (MLX's own f32 sigmoid of every bf16 value; the clamped gate
// is one, so its top 16 bits index it), the chain's two products in its order, the routing weight's product where W,
// then the cast to T.
const uint c = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
if (c >= uint(N)) return;
const float l = lim[0];
const device T* yr = y + size_t(r) * (2 * N);
const float g = float(yr[c]);
const float u = float(yr[N + c]);
const float gm = metal::isnan(g) ? g : (g < l ? g : l);
const float lo = -l;
const float ux = metal::isnan(u) ? u : (u > lo ? u : lo);
const float uc = metal::isnan(ux) ? ux : (ux < l ? ux : l);
const float s = sig[as_type<uint>(gm) >> 16];
const float a = gm * s;
float o = a * uc;
if (W) {
  o = o * wts[r];
}
out[size_t(r) * N + c] = static_cast<T>(o);
