// copied_from: mlx-serve src/plugins/glm5_next/kernels/route.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
const uint tg = threadgroup_position_in_grid.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint rows = x_shape[0], base = tg * 16;
const int live = min(16u, rows - base);
threadgroup float logits[16][288];
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
using ext = metal::dextents<int, 2>;
using operand = tensor<device bfloat, ext, tensor_inline>;
const metal::array<int, 2> strides{1, 4096};
device bfloat* xr = (device bfloat*)x + base * 4096;
device bfloat* wr = (device bfloat*)w + sg * 32 * 4096;
operand a(xr, ext(4096, live), strides), b(wr, ext(4096, 32), strides);
auto ak = a.template slice<128, 16>(0, 0);
auto bk = b.template slice<128, 32>(0, 0);
auto d = op.template get_destination_cooperative_tensor<decltype(ak), decltype(bk), float>();
// MLX's NAX matmul splits K at 2048 when K >= 3 * max(rows, 288).
const int span = 3 * rows <= 4096 ? 2048 : 4096;
float total_dot[16] = {};
for (int start = 0; start < 4096; start += span) {
    #pragma unroll
    for (short i = 0; i < 16; ++i) d[i] = 0.0f;
    for (int k = start; k < start + span; k += 128) {
        auto lhs = a.template slice<128, 16>(k, 0);
        auto rhs = b.template slice<128, 32>(k, 0);
        op.run(lhs, rhs, d);
    }
    #pragma unroll
    for (short i = 0; i < 16; ++i) total_dot[i] += d[i];
}
#pragma unroll
for (short i = 0; i < 16; ++i) {
    auto ix = d.get_multidimensional_index(i);
    logits[ix[1]][sg * 32 + ix[0]] = total_dot[i];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r = sg; r < uint(live); r += 9) {
    const uint row = base + r;
    float scores[9], pick[8];
    uint keys[9], id[8];
    #pragma unroll
    for (uint j = 0; j < 9; ++j) {
        const uint e = j * 32 + lane;
        const float v = logits[r][e];
        const float y = 1 / (1 + metal::precise::exp(metal::abs(v)));
        scores[j] = v < 0 ? y : 1 - y;
        const float key = scores[j] + bias[e];
        // MLX sorts NaNs last, even after -inf. Zero marks an already selected expert.
        const uint bits = as_type<uint>(key == 0 ? 0.0f : key);
        keys[j] = isnan(key) ? 1u : (bits & 0x80000000u ? ~bits : bits ^ 0x80000000u);
    }
    float total = 0;
    for (uint t = 0; t < 8; ++t) {
        uint best = 0, index = 0;
        #pragma unroll
        for (uint j = 0; j < 9; ++j) {
            if (keys[j] > best) { best = keys[j]; index = j; }
        }
        const uint m = simd_max(best);
        const uint candidate = index * 32 + lane;
        const uint e = WRONG_TIE ? simd_max(best == m ? candidate : 0u)
                                 : simd_min(best == m ? candidate : 0xffffffffu);
        id[t] = e;
        pick[t] = simd_shuffle(scores[index], ushort(e & 31));
        total = pick[t] + total;
        if ((e & 31) == lane) keys[index] = 0;
    }
    if (lane < 8) {
        ids[row * 8 + lane] = id[lane];
        weights[row * 8 + lane] = (pick[lane] / (total + params[1])) * params[0];
    }
    if (lane < 9) {
        uint bits = 0;
        for (uint t = 0; t < 8; ++t) if (id[t] / 32 == lane) bits |= 1u << (id[t] & 31);
        mask[lane * rows + row] = bits;
    }
}
