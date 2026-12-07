//! Cut from mlx-serve src/sdk/blocks/qmm/mxfp8_qmv.zig by scripts/sync_ds41.py: only what the runner names.

const kernelSource = @import("../kernel_text.zig").source;

/// Bytes 0 and 2 of `w` as a half2 (value x 2^-8), the e4m3 fields shifted into half's.
/// The e4m3 pair read over the shared fp4 scale header (MLX's e8m0 / e4m3 reads; guarded, so a kernel that also
/// prepends the scale header compiles once).
pub const HEADER = @import("fp4.zig").SCALE_HEADER ++ kernelSource("kernels/qmm/mxfp8_qmv_header.metal");

