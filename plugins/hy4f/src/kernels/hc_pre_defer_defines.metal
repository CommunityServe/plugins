// copied_from: mlx-serve src/plugins/glm5_next/kernels/hc_pre_defer_defines.metal@c60de411; edits: f32 streams, one
// element per 32-bit atomic (GLM packs two bf16 elements per word), so no lane shuffle.
static_assert(sizeof(T) == 4, "hy4f: the deferred hcPre takes f32 streams");
#define STORE_H(k, v) atomic_store_explicit((device atomic_uint*)(h + row * K + (k)), as_type<uint>(float(v)), memory_order_relaxed);
#define TAIL4(k) hy4_hc_load4(h + row * K, (k))
