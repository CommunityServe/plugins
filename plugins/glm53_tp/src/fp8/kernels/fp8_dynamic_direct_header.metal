// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_direct_header.metal at b41c29277 (trimmed).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <int M>
inline void fp8_block(const device uchar* xp, const device uchar* wp, int K, int stride, int live, thread float* c) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        M, 32, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    using ext = metal::dextents<int, 2>;
    using operand = tensor<device metal::metal_fp8_e4m3_format, ext, tensor_inline>;
    // Bound the slice at the last live row, even when the run ends at the scale plane.
    operand a((device uchar*)xp, ext(128, live), metal::array<int, 2>{1, K});
    operand b((device uchar*)wp, ext(128, 32), metal::array<int, 2>{1, stride});
    auto ak = a.template slice<128, M>(0, 0);
    auto bk = b.template slice<128, 32>(0, 0);
    auto d = op.template get_destination_cooperative_tensor<decltype(ak), decltype(bk), float>();
    #pragma unroll
    for (short i = 0; i < M; ++i) d[i] = 0.0f;
    op.run(ak, bk, d);
    #pragma unroll
    for (short i = 0; i < M; ++i) c[i] = d[i];
}

inline float fp8_swiglu(float v, float u, int limit) {
    const float gate = min(float(bfloat16_t(v)), float(limit));
    const float val = clamp(float(bfloat16_t(u)), -float(limit), float(limit));
    const float silu = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate))));
    const bool bad = ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) ||
                     ((as_type<uint>(u) & 0x7fffffffu) > 0x7f800000u);
    return bad ? as_type<float>(0x7fc00000u) : silu * val;
}
#define kernel kernel, max_total_threads_per_threadgroup(128)
