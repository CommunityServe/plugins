//! A wide prompt layer's query heads are not copied whole to rope their last channels.
//!
//! The rope kernel copies the unroped channels of every head as they are and ropes the last 64. The wide layer instead
//! keeps `wq_b`'s output as the unroped heads and ropes only the last 64 channels of each head into `qt` [L, 64, 64]
//! (kernels/rope_tail_only.metal: rope_tail.metal's arithmetic on the same pairs). The gather's score kernel
//! (kernels/attn_qk_t.metal) reads the unroped heads for its first seven 64-deep steps and `qt` for the last: the same
//! operands in the same steps on the same tensor op. A span the gather declines gets the whole roped heads.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/q_tail.zig at 60ae12c3 (trimmed).
const kernelSource = @import("../../kernel_text.zig").source;

/// The kernels' text (the model builds them at load).
pub const rope_tail_only_source = kernelSource("plugins/deepseek_v41/kernels/rope_tail_only.metal");
/// `rope_tail_only` by rope pair, its angle made once for every head of a row.
pub const rope_tail_pairs_source = kernelSource("plugins/deepseek_v41/kernels/rope_tail_pairs.metal");
pub const attn_qk_t_source = kernelSource("plugins/deepseek_v41/kernels/attn_qk_t.metal");
