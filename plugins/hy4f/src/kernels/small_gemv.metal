// y[m, o] = sum_k x[m, k] * w[o, k] in f32, for x [M, IN] and w [OUT, IN] as stored, both of dtype T (bfloat16, or
// half with F16 1): MLX's `x @ w^T`, the sum reordered, rounded to T as MLX's T output and widened to f32 (the drafter's
// `lin` casts MLX's output so). F32_OUT keeps the unrounded accumulator for the vocabulary head. Template: T;
// ints F16 (T is half), M rows (1..8), IN, OUT, R output rows a threadgroup takes, SG simdgroups splitting IN,
// FAULT (the tests' planted defects; 0 served).
// Threadgroup: R rows of w over all of IN. Its SG * 32 threads take IN's 16-byte chunks (E = 8 elements) round
// robin (chunk c by thread c mod SG * 32), each lane loading one chunk (128-bit, coalesced along IN) of each of its R w
// rows and of each of the M x rows, every w element applied to all M rows in f32 registers (acc[R][M]). Then simd_sum
// per (row, x row), and the SG simdgroups' partials summed in simdgroup order in threadgroup memory: one dispatch, no
// atomics.
constexpr uint EB = uint(sizeof(T));
constexpr uint E = 16u / EB;
constexpr uint MC = uint(M);
constexpr uint INC = uint(IN);
constexpr uint OUTC = uint(OUT);
constexpr uint RC = uint(R);
constexpr uint SGC = uint(SG);
constexpr uint TPG = SGC * 32u;
constexpr uint CH = (INC + E - 1u) / E;
constexpr ulong ROW = ulong(INC) * EB;
// FAULT 1 (a wrong K split): the chunks dealt over one simdgroup fewer than the threadgroup has, so some are summed twice.
// FAULT 3 (F16 only, a wrong output class): the sum rounded to bf16, not fp16.
constexpr uint STRIDE = (FAULT == 1) ? TPG - 32u : TPG;
const uint o0 = threadgroup_position_in_grid.x * RC;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const device uchar* xs = reinterpret_cast<const device uchar*>(x);
const device uchar* ws = reinterpret_cast<const device uchar*>(w);
// A threadgroup's rows past OUT (OUT not a multiple of R) reread the last row; their sums are never written.
const device uchar* wrow[RC];
SGEMV_UNROLL for (uint r = 0; r < RC; ++r) wrow[r] = ws + ulong(min(o0 + r, OUTC - 1u)) * ROW;
float acc[RC][MC];
SGEMV_UNROLL for (uint r = 0; r < RC; ++r) {
    SGEMV_UNROLL for (uint m = 0; m < MC; ++m) acc[r][m] = 0.0f;
}
for (uint c = tid; c < CH; c += STRIDE) {
    uint4 wq[RC];
    SGEMV_UNROLL for (uint r = 0; r < RC; ++r) wq[r] = sgemv_load16<EB, INC>(wrow[r], c);
    float xf[MC][E];
    SGEMV_UNROLL for (uint m = 0; m < MC; ++m) sgemv_unpack<F16>(sgemv_load16<EB, INC>(xs + ulong(m) * ROW, c), xf[m]);
    SGEMV_UNROLL for (uint r = 0; r < RC; ++r) {
        float wf[E];
        sgemv_unpack<F16>(wq[r], wf);
        SGEMV_UNROLL for (uint m = 0; m < MC; ++m) {
            // FAULT 2 (a dropped row): the last x row never accumulates
            if (FAULT == 2 && m == MC - 1u) continue;
            float a = acc[r][m];
            SGEMV_UNROLL for (uint j = 0; j < E; ++j) a = fma(xf[m][j], wf[j], a);
            acc[r][m] = a;
        }
    }
}
threadgroup float red[SGC][RC * MC];
SGEMV_UNROLL for (uint r = 0; r < RC; ++r) {
    SGEMV_UNROLL for (uint m = 0; m < MC; ++m) {
        const float s = simd_sum(acc[r][m]);
        if (lane == 0u) red[sg][r * MC + m] = s;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid < RC * MC) {
    const uint r = tid / MC;
    const uint m = tid - r * MC;
    float s = red[0][tid];
    for (uint g = 1u; g < SGC; ++g) s += red[g][tid];
    if (o0 + r < OUTC) y[ulong(m) * OUTC + o0 + r] = F32_OUT ? s : ((F16 == 1 && FAULT != 3) ? sgemv_f16(s) : sgemv_bf16(s));
}
