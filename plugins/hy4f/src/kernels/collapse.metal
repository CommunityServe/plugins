// One row per threadgroup: the row's gates from its MIX mixes, then the pre-weighted collapse of its HC streams.
// eps: [hc rms eps, norm eps, hc_eps, hc_magnitude]. pre_i = sigmoid(mix_i * scale[0] + base_i) + hc_eps; a site's
// post_i = hc_magnitude * sigmoid(mix_o * scale[1] + base_o) + hc_eps at o = MIX - HC + i (the last HC mixes; Hy4's
// 8 mixes are 4 pre then 4 post). HY4_HC_HEAD (hc_head: MIX = HC, pre only) writes no post.
// copied_from: mlx-serve src/plugins/glm5_next/kernels/collapse.metal@c60de411; edits: Hy4's gates (no Sinkhorn
// comb, post scaled by hc_magnitude plus hc_eps, the eps from the `eps` input) on the first HC threads instead of
// `msv_hc_gates` on simdgroup 0; MIX a template argument.
uint tid  = thread_position_in_threadgroup.x;
uint row  = threadgroup_position_in_grid.x;
threadgroup float pre_shared[HC];
if (tid < uint(HC)) {
    const auto mx = mixes + row * MIX;
    pre_shared[tid] = hy4_sigmoid(mx[tid] * scale[0] + base[tid]) + eps[2];
#ifndef HY4_HC_HEAD
    const int o = MIX - HC + int(tid);
    post[row * HC + tid] = eps[3] * hy4_sigmoid(mx[o] * scale[1] + base[o]) + eps[2];
#endif
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float p0 = pre_shared[0];
const float p1 = pre_shared[1];
const float p2 = pre_shared[2];
const float p3 = pre_shared[3];
const device T* x_row  = (const device T*)x_in + row * (HC * D);
device U*       out_row = (device U*)collapsed + row * D;
using T4 = vec<T, 4>;
using U4 = vec<U, 4>;
const device T4* x_row0 = (const device T4*)(x_row + 0*D);
const device T4* x_row1 = (const device T4*)(x_row + 1*D);
const device T4* x_row2 = (const device T4*)(x_row + 2*D);
const device T4* x_row3 = (const device T4*)(x_row + 3*D);
device U4*       out4   = (device U4*)out_row;
constexpr uint D4 = (uint)D / 4;
for (uint d4 = tid; d4 < D4; d4 += 256) {
    float4 x0 = float4(x_row0[d4]);
    float4 x1 = float4(x_row1[d4]);
    float4 x2 = float4(x_row2[d4]);
    float4 x3 = float4(x_row3[d4]);
    float4 result = fma(float4(p0), x0, fma(float4(p1), x1, fma(float4(p2), x2, float4(p3) * x3)));
    out4[d4] = U4(result);
}
