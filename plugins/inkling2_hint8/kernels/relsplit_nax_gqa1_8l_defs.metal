// 8-lane buffer offset macros for relsplit_nax_gqa1.metal (explicit sizes offsets instead of stride arrays so MLX
// FastMetalKernel stays within Metal's 31-buffer argument limit: 25 ins + 3 outs = 28 buffers).
#define LANES 8
#define LANE_STRIDE 10
#define SZ_BASE 80
#define GQA1_SINK_VAL() float(sinks[(row_in + rq) * HQ + head])
#define GQA1_KV_SETUP() \
    const device T* kp[8] = {(const device T*)k0, (const device T*)k1, (const device T*)k2, (const device T*)k3, (const device T*)k4, (const device T*)k5, (const device T*)k6, (const device T*)k7}; \
    const device T* vp[8] = {(const device T*)v0, (const device T*)v1, (const device T*)v2, (const device T*)v3, (const device T*)v4, (const device T*)v5, (const device T*)v6, (const device T*)v7}; \
    const int64_t k_h_s = int64_t(sizes[zl * LANE_STRIDE + 7]); \
    const int k_row_s = sizes[zl * LANE_STRIDE + 8]; \
    const device T* k_base = kp[zl] + int64_t(kvh) * k_h_s; \
    const device T* v_base = vp[zl] + int64_t(kvh) * k_h_s
#define GQA1_OWN_KV(tKb, tVb, n_own) \
    const device T* kb_own_base = (const device T*)kb + size_t(kvh) * size_t(LT) * D + size_t(row_in) * D; \
    const device T* vb_own_base = (const device T*)vb + size_t(kvh) * size_t(LT) * D + size_t(row_in) * D; \
    const int kb_own_s = D; \
    const int vb_own_s = D; \
    dtensor tKb((device T*)kb_own_base, ext(D, n_own), strides{1, D}); \
    dtensor tVb((device T*)vb_own_base, ext(D, n_own), strides{1, D})
