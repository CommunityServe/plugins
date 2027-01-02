// copied_from: mlx-serve src/kernels/linear/fp8_dynamic_gemv.metal at b41c29277.
#pragma clang fp contract(off) reassociate(off)
// One SIMD group per column tile, or four sharing K. All outputs share the activation reads.
constexpr uint KS = SPLIT ? 4 : 1;
constexpr uint OUT = LIMIT ? 2 * COLS : COLS;
constexpr bool PACKED = TILE == 1 && (ROUTES != 0 || SPLIT == 0);
constexpr uint WIDTH = TILE <= 1 ? 1 : TILE <= 2 ? 2 : TILE <= 4 ? 4 : TILE <= 8 ? 8 : 16;
constexpr uint LANES = 32 / WIDTH;
constexpr bool PAIR = TILE == WIDTH && TILE > 1;
constexpr uint LIVE = PAIR ? WIDTH / 2 : WIDTH;
threadgroup float part[SPLIT ? SPLIT * TILE * OUT : 1];
const uint lane = thread_index_in_simdgroup;
const uint col = (thread_position_in_grid.y / KS) * COLS;
const uint ks = thread_position_in_grid.y % KS;
const uint job = thread_position_in_grid.z;
const uint slot = ROUTES && ids_shape[0] > ROUTES ? order[job] : job;
const uint expert = ROUTES ? ids[slot] : 0;
const uint first = LIMIT ? slot / (ROUTES ? ROUTES : 1) : slot;
const uint n = TILED ? w_shape[1] * 32 : w_shape[ROUTES ? 1 : 0];
const uint blocks = SPLIT ? SPLIT : x_shape[1];
if (ROUTES && expert >= uint(w_shape[0])) {
    if (!ks && lane < COLS) y[slot * n + col + lane] = T(as_type<float>(0x7fc00000u));
    return;
}
const size_t row = size_t(expert) * n + col;
const uint owner = lane / LANES;
float acc[OUT] = {};
for (uint b = ks; b < blocks; b += KS) {
    const size_t wi = TILED ? row / 32 * 32 * blocks * 32 + size_t(b) * 1024 + row % 32 * 32 + lane : (row * blocks + b) * 32 + lane;
    const size_t si = (row / 128) * blocks + b;
    float f[OUT][4];
    #pragma unroll
    for (uint c = 0; c < COLS; ++c) {
        const size_t at = wi + c * (TILED ? 32 : blocks * 32);
        fp8r_dq4(((const device uint*)w)[at], 1.0f, f[c]);
        if constexpr (LIMIT != 0) fp8r_dq4(((const device uint*)up)[at], 1.0f, f[COLS + c]);
    }

    // Both factors are exact E4M3 values divided by 256. Restore 2^16 before either scale.
    float dots[OUT][LIVE] = {};
    #pragma unroll
    for (uint j = 0; j < TILE; ++j) {
        float a[4];
        if constexpr (PACKED) {
            fp8r_dq4(x[(first * blocks + b) * 33 + lane], 1.0f, a);
        } else {
            // Read XOR-16 partners consecutively so only half the dots stay live.
            const uint r = PAIR ? (j / 2) + (j % 2) * LIVE : j;
            const half4 q = ((const device half4*)x)[(b * TILE + r) * 32 + lane];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) a[i] = float(q[i]);
        }
        #pragma unroll
        for (uint v = 0; v < OUT; ++v) {
            float dot = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) dot = fma(a[i], f[v][i], dot);
            if constexpr (PAIR) {
                if (j % 2 == 0) dots[v][j / 2] = dot;
                else dots[v][j / 2] += simd_shuffle_xor(dot, ushort(16));
            } else dots[v][j] = dot;
        }
    }

    // Full tiles store row j ^ owner at j. The partner's j + h is already our j, with no selects.
    const uint si_x = PACKED ? (first * blocks + b) * 33 + 32 :
        blocks * TILE * 64 + b * TILE + min(owner, uint(TILE - 1));
    const float sx = as_type<float>(x[si_x]);
    #pragma unroll
    for (uint v = 0; v < OUT; ++v) {
        #pragma unroll
        for (ushort d = PAIR ? 8 : 16; d >= LANES; d >>= 1) {
            const uint h = d / LANES;
            #pragma unroll
            for (uint j = 0; j < h; ++j) {
                const float lo = dots[v][j], hi = dots[v][j + h];
                if constexpr (WIDTH == TILE) dots[v][j] = lo + simd_shuffle_xor(hi, d);
                else dots[v][j] = ((lane & d) ? hi : lo) + simd_shuffle_xor((lane & d) ? lo : hi, d);
            }
        }
        float dot = dots[v][0];
        #pragma unroll
        for (ushort d = LANES / 2; d; d >>= 1) dot += simd_shuffle_xor(dot, d);
        const float sw = LIMIT && v >= COLS ? us[si] : sc[si];
        const float term = ((dot * 65536.0f) * sx) * sw;
        if constexpr (SPLIT != 0) {
            if (lane % LANES == 0 && owner < TILE) part[(b * OUT + v) * TILE + owner] = term;
        } else {
            acc[v] += term;
        }
    }
}

// In a split 8 x 4 tile, one lane can fold each output column and row. Gate and up stay together.
constexpr uint FOLD_COLS = SPLIT && OUT == 4 ? COLS : 1;
constexpr uint STORE = COLS / FOLD_COLS;
static_assert(TILE * FOLD_COLS <= 32, "one SIMD group folds the tile");
uint j = owner;
uint base = col;
if constexpr (SPLIT != 0) {
    // Fold individual scaled blocks in K order. Summing four partials would change the F32 result.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks || lane >= TILE * FOLD_COLS) return;
    j = lane;
    if constexpr (FOLD_COLS > 1) {
        j %= TILE;
        base += lane / TILE;
    }
    #pragma unroll 4
    for (uint b = 0; b < SPLIT; ++b) {
        #pragma unroll
        for (uint v = 0; v < OUT / FOLD_COLS; ++v) acc[v] += part[(b * OUT + v * FOLD_COLS) * TILE + lane];
    }
} else if (lane % LANES || j >= TILE) return;

const uint dst = (slot + j) * n + base;
if constexpr (LIMIT != 0) {
    // Preserve the projection, SiLU and product BF16 boundaries. Invalid blocks propagate through the clamp.
    #pragma unroll
    for (uint c = 0; c < STORE; ++c) {
        const float gate = min(float(bfloat16_t(acc[c])), float(LIMIT));
        const float val = clamp(float(bfloat16_t(acc[STORE + c])), -float(LIMIT), float(LIMIT));
        const float silu = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate))));
        const bool bad = ((as_type<uint>(acc[c]) & 0x7fffffffu) > 0x7f800000u) ||
                         ((as_type<uint>(acc[STORE + c]) & 0x7fffffffu) > 0x7f800000u);
        y[dst + c] = T(bad ? as_type<float>(0x7fc00000u) : silu * val);
    }
} else {
    for (uint v = 0; v < STORE; ++v) y[dst + v] = T(acc[v]);
}
#undef kernel
