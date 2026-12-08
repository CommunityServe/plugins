// inkling2_hint8: the one definition of a masked score and of an empty row, for the plugin's own kernels (the header
// of every plugin-origin kernel that masks a score or divides by a softmax denominator; kernels.zig `mask_header`).
// The builtin's kernels (`.origin = .main`) keep their own text, byte for byte.
//
// Every plugin kernel compiles in safe math (kernels.zig `math_mode`: MLX's default). In safe math, -INFINITY, NaN,
// isnan and compares against -INFINITY are well defined, and exp and exp2 of -INFINITY are 0. The GPU test
// "gpu-h8: math mode: ..." fails when a kernel the plugin builds is not in safe math.
#ifndef INK_MASK_METAL
#define INK_MASK_METAL

// A masked score: a key the row may not see, an empty top-k slot, or the maximum of no scores. It loses every maximum
// and every compare, and exp(INK_MASKED - x) == 0 for every finite x, so it adds nothing to a sum.
#define INK_MASKED (-INFINITY)

// An online softmax's running maximum before its first live key. It is finite, so the rescale exp2(m_old - m_new)
// of a row with no live key is exp2(0), never inf - inf. Such a row (or split) keeps den == 0, and the empty-row rule
// below gives it 0; a combine gives it weight 0.
#define INK_MAX_FLOOR (-1e30f)

// The empty-row rule: a row (or split) whose softmax denominator is 0 has no live key, and its output is 0.
// For den > 0 the result is 1 / den, bit for bit.
inline float ink_inv_den(float den) { return den > 0.0f ? 1.0f / den : 0.0f; }

#endif
