// hy4f (`Model.verify_attn`): the absorbed core's ops between its two matmuls in one launch, for decode and verify
// rows (1 to 8): the scale, the mask, the sink column and the softmax. One threadgroup a score row (grid y).
// Template ints: NH heads, NQ query rows, NK keys, NA = NK + 1 (the softmax axis), WIN the window, FAULT.
// - Input `scores` f32 [rows, NK]: the score matmul's output before its scale, as `model.foldedCore` (rows head-major,
//   h x NQ + i: `scores` [1, NH NQ, NK]) or `model.gatherCore` (VSM_SEL: rows query-major, i x NH + h:
//   [NQ, NH, NK]) computes it. `sinks` f32 [NH], `scale` f32 [1].
// - Window (`foldedCore` on the sliding band): key j reads where kpos <= qpos and qpos - kpos < WIN, kpos = dims[1] + j,
//   qpos = dims[0] + i, in int32 (the composed mask's arange, less_equal, sub, less and logical_and).
// - VSM_SEL (`gatherCore`): key j of query i reads where valid[i, j].
// - Value j < NK: the score times `scale` (one rounded product, MLX's `multiply`: an fma with -0.0, so the compiler
//   cannot contract it into the max subtraction), or -1e30 where masked (MLX's `where` with the f32 scalar); value NK:
//   the head's sink (the composed path's concat).
// - Then MLX's softmax as it runs on that [rows, NA] f32 array: softmax.h `softmax_single_row` with T = AccT =
//   float, N_READS 4 (defines.h SOFTMAX_N_READS), threads 32 x ceil(ceil(NA / 4) / 32) (softmax.cpp), the same loads,
//   max, fast::exp, per-thread partial sums, simd_sum and threadgroup combine, 1 / normalizer and the products.
// - Output `out` f32 [rows, NA]: MLX's softmax output, whose first NK columns the PV matmul reads as before.
// - FAULT (tests only): 1 the next head's sink; 2 the mask one key off (the window without the query's own key, or
//   the next slot's valid flag); 3 each thread's partial sum in reverse order (a summation-order change only).
// copied_from: MLX c69303b0 mlx/backend/metal/kernels/softmax.h `softmax_single_row` (MIT); edits: the row's values
// computed from the scores, mask and sink instead of loaded; the row index from grid y; template ints for the shape.
const uint r = threadgroup_position_in_grid.y;
const int lid = int(thread_position_in_threadgroup.x);
const uint simd_lane_id = thread_index_in_simdgroup;
const uint simd_group_id = simdgroup_index_in_threadgroup;
#ifdef VSM_SEL
const int qi = int(r) / NH;
const int hh = int(r) % NH;
#else
const int hh = int(r) / NQ;
const int qi = int(r) % NQ;
#endif
const size_t row0 = size_t(r) * size_t(NK);
const float sc = scale[0];
const int sh = FAULT == 1 ? (hh + 1) % NH : hh;

threadgroup float local_max[32];
threadgroup float local_normalizer[32];

float ld[4];
for (int k = 0; k < 4; k++) {
    const int j = lid * 4 + k;
    float v = -metal::numeric_limits<float>::infinity();  // MLX's Limits<float>::min past the row
    if (j < NK) {
#ifdef VSM_SEL
        const int jv = FAULT == 2 ? metal::min(j + 1, NK - 1) : j;
        const bool ok = valid[size_t(qi) * size_t(NK) + size_t(jv)];
#else
        const int kpos = dims[1] + j;
        const int qpos = dims[0] + qi;
        const bool ok = (FAULT == 2 ? kpos < qpos : kpos <= qpos) && (qpos - kpos) < WIN;
#endif
        const float s = metal::fma(scores[row0 + size_t(j)], sc, -0.0f);
        v = ok ? s : -1e30f;
    } else if (j == NK) {
        v = sinks[sh];
    }
    ld[k] = v;
}
if (simd_group_id == 0) {
    local_max[simd_lane_id] = -metal::numeric_limits<float>::infinity();
    local_normalizer[simd_lane_id] = 0;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Get the max
float maxval = -metal::numeric_limits<float>::max();  // Limits<float>::finite_min
for (int k = 0; k < 4; k++) {
    maxval = (maxval < ld[k]) ? ld[k] : maxval;
}
maxval = metal::simd_max(maxval);
if (simd_lane_id == 0) {
    local_max[simd_group_id] = maxval;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group_id == 0) {
    maxval = metal::simd_max(local_max[simd_lane_id]);
    if (simd_lane_id == 0) {
        local_max[0] = maxval;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
maxval = local_max[0];

// Compute exp(x_i - maxval) and store the partial sums in local_normalizer
float normalizer = 0;
for (int k = 0; k < 4; k++) {
    const float exp_x = metal::fast::exp(ld[k] - maxval);
    ld[k] = exp_x;
}
for (int k = 0; k < 4; k++) {
    normalizer += ld[FAULT == 3 ? 3 - k : k];
}
normalizer = metal::simd_sum(normalizer);
if (simd_lane_id == 0) {
    local_normalizer[simd_group_id] = normalizer;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (simd_group_id == 0) {
    normalizer = metal::simd_sum(local_normalizer[simd_lane_id]);
    if (simd_lane_id == 0) {
        local_normalizer[0] = normalizer;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
normalizer = 1 / local_normalizer[0];

// Normalize and write to the output
const size_t o0 = size_t(r) * size_t(NA) + size_t(lid) * 4;
for (int k = 0; k < 4; k++) {
    if (lid * 4 + k < NA) {
        out[o0 + size_t(k)] = ld[k] * normalizer;
    }
}
