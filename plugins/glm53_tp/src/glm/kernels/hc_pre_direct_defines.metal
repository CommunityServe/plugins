// copied_from: mlx-serve src/plugins/glm5_next/kernels/hc_pre_direct_defines.metal at 70727897.
#define HVAL(k) float(x[row * K + (k)])
#define STORE_H(k, v)
#define TAIL4(k) float4(*(const device vec<T, 4>*)(x + row * K + (k)))
