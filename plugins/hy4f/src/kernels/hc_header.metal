// Hy4's iHC pieces the hyper-connection kernels share. Hy4 has no Sinkhorn: its comb is the identity, so a stream's
// residual is the stream itself.
// copied_from: mlx-serve src/plugins/glm5_next/kernels/gates_header.metal@c60de411 (`msv_hc_load4`, `msv_hc_hval`);
// edits: the Sinkhorn gates (`msv_hc_gates`, `msv_hc_gates1`) out; `hy4_sigmoid` added; f32 streams (one element per
// 32-bit word); the residual is h_i (COMB = 1, a planted fault for the tests, takes the uniform comb instead).

// MLX's sigmoid (mlx/backend/metal/kernels/unary_ops.h `Sigmoid`).
inline float hy4_sigmoid(float z) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
    return (z < 0.0f) ? y : 1.0f - y;
}

// Four f32 stream elements another threadgroup wrote, read through L2.
inline float4 hy4_hc_load4(device float* h, int k) {
    device atomic_uint* w = (device atomic_uint*)(h + k);
    return float4(as_type<float>(atomic_load_explicit(w, memory_order_relaxed)),
                  as_type<float>(atomic_load_explicit(w + 1, memory_order_relaxed)),
                  as_type<float>(atomic_load_explicit(w + 2, memory_order_relaxed)),
                  as_type<float>(atomic_load_explicit(w + 3, memory_order_relaxed)));
}

// Stream element k of the deferred expand `h + post * y`, rounded to the stream's dtype.
template <typename T, int HC, int D, int COMB, typename Y, typename P, typename H>
inline float hy4_hc_hval(int k, Y y, P post, H h) {
    const int i = k / D;
    const int d = k - i * D;
    float acc = float(h[i * D + d]);
    if (COMB) {
        acc = 0.0f;
        for (int j = 0; j < HC; ++j) acc += float(h[j * D + d]);
        acc *= 1.0f / float(HC);
    }
    return float(T(fma(post[i], float(y[d]), acc)));
}
