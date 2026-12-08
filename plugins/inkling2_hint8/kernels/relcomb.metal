// Inkling 2: relsplit's splits combined and times the output gate.
// grid (128, L * HQ, 1), threadgroup (128, 1, 1): 4 SIMD groups per (row, head) share split weights and stream float4.
// PART [NS, L * HQ, D] f32, ML [NS, L * HQ, 2] f32, GATE [L * HQ * D] f32 (sigmoid). OUT [1, L, HQ * D] (T).
const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint lh = threadgroup_position_in_grid.y;
const uint NS = PART_shape[0];
const uint LH = PART_shape[1];

threadgroup float sg_m[4];
threadgroup float sg_d[4];
threadgroup float sw[128];
threadgroup float4 sg_num[4][32];

float m_loc = ML[lh * 2u];
for (uint s = tid; s < NS; s += 128u) m_loc = metal::max(m_loc, ML[(size_t(s) * LH + lh) * 2u]);
m_loc = simd_max(m_loc);
if (lane == 0u) sg_m[sg] = m_loc;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float m = metal::max(metal::max(sg_m[0], sg_m[1]), metal::max(sg_m[2], sg_m[3]));

float den_loc = 0.0f;
for (uint s = tid; s < NS; s += 128u) {
    const size_t ml_idx = (size_t(s) * LH + lh) * 2u;
    const float ds = ML[ml_idx + 1u];
    const float w = (ds > 0.0f) ? precise::exp2(ML[ml_idx] - m) : 0.0f;
    den_loc += w * ds;
}
den_loc = simd_sum(den_loc);
if (lane == 0u) sg_d[sg] = den_loc;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float den_sum = (sg_d[0] + sg_d[1]) + (sg_d[2] + sg_d[3]);
const float inv_den = ink_inv_den(den_sum);

const uint D4 = D / 4u;
const uint niters = (D4 + 31u) / 32u;
for (uint it = 0u; it < niters; it++) {
    const uint d4 = it * 32u + lane;
    const bool valid_col = d4 < D4;
    const uint col = d4 * 4u;
    float4 acc_sg = float4(0.0f);
    for (uint base_s = 0u; base_s < NS; base_s += 128u) {
        if (it == 0u || NS > 128u) {
            const uint s = base_s + tid;
            if (s < NS) {
                const size_t ml_idx = (size_t(s) * LH + lh) * 2u;
                const float ds = ML[ml_idx + 1u];
                sw[tid] = (ds > 0.0f) ? precise::exp2(ML[ml_idx] - m) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint chunk_len = metal::min(128u, NS - base_s);
        const uint sub = (chunk_len + 3u) / 4u;
        const uint sb = sg * sub;
        const uint se = metal::min(chunk_len, sb + sub);
        if (valid_col) {
            for (uint k = sb; k < se; k++) {
                const float ws = sw[k];
                if (ws == 0.0f) continue;
                acc_sg += ws * (*((const device float4*)(PART + (size_t(base_s + k) * LH + lh) * D + col)));
            }
        }
        if (NS > 128u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    sg_num[sg][lane] = acc_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && valid_col) {
        const float4 num = (sg_num[0][lane] + sg_num[1][lane]) + (sg_num[2][lane] + sg_num[3][lane]);
        const float4 g = *((const device float4*)(GATE + size_t(lh) * D + col));
        const vec<T, 4> q = vec<T, 4>(num * inv_den);
        *((device vec<T, 4>*)(OUT + size_t(lh) * D + col)) = vec<T, 4>(float4(q) * g);
    }
    if (it + 1u < niters) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
