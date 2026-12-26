//! A wide prompt layer's hyper-connection stages with fewer passes over the stream `[L, hc, D]`.
//!
//! The attention side's 24 mixes a row (hc_mix) and its norm (hc_norm: the collapse of the stream with the previous mix,
//! rms-normed) are one launch, `kernels/hc_mix_norm.metal`: each row group's norm threadgroup runs beside the mix
//! threadgroups that read the same rows. The FFN side's expand and norm are one launch, `kernels/hc_expand_norm.metal`,
//! a threadgroup a row; hc_mix then reads the new stream. Both sides take the split from the mixes after (hc_split). The
//! reductions are the separate kernels': the same threads (`hc_tg`), simd sums and order of partials. A GPU that runs a
//! fused kernel at fewer threads than `hc_tg` is refused by name at load.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/hc_fuse.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;

/// The attention side's launch (hc_mix's threadgroups, then each row group's hc_norm threadgroup).
pub const mix_norm_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_norm.metal");
/// The FFN side's launch.
pub const expand_norm_source = kernelSource("plugins/deepseek_v41/kernels/hc_expand_norm.metal");
