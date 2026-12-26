//! Map independent output-column bands of the grouped prompt GEMM onto MLX's batch axes.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/woa_bands.zig at 60ae12c3 (trimmed).
const std = @import("std");

pub fn count(groups: usize, rows: usize, cols: usize, k: usize) usize {
    return if ((groups == 4 or groups == 8) and rows == 256 and cols == 1024 and k == 4096) 4 else 1;
}
