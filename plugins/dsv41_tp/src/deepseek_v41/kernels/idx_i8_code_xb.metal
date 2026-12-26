//! copied_from: mlx-serve src/plugins/deepseek_v41/kernels/idx_i8_code_xb.metal at 60ae12c3 (imports rewired to the plugin kit).
// After `idx_i8_code.metal`: the vectors themselves as bf16.
#pragma clang loop unroll(full)
for (int j = 0; j < 4; ++j) xb[at + j] = bfloat(f[j]);
