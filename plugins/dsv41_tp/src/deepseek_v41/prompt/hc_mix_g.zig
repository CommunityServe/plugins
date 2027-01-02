//! A wide layer's 24 HC mixes by the stock launch's simdgroups (`hcMixByG`). The stock kernel (hc_mix.metal) reads a
//! row's stream once for every block of mixes and the mixes' weights once for every few rows. Here a threadgroup is one
//! stock simdgroup g (its 32 threads' columns) over a run of rows, its columns of the weights in registers. Each chain,
//! simd sum and the sum over g are the stock kernel's statements in the stock order (`hc_mix_part.metal`,
//! `hc_mix_sum.metal`), so the mixes are the stock words.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/hc_mix_g.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const dz = @import("../deepseek_v41.zig");

pub const part_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_part.metal");
pub const sum_source = kernelSource("plugins/deepseek_v41/kernels/hc_mix_sum.metal");

const mixes = 24;
/// The mixes of a simdgroup and the rows of a threadgroup of the first launch.
pub const group_mixes = 4;
pub const group_rows = 64;
/// The threads of its threadgroup. The norm's threadgroups run the stock threads in stripes of that many (a last stripe
/// past the stock count sits out whole simdgroups).
pub const threads = mixes / group_mixes * 32;

/// Columns a stock thread adds (N = TG x NI): the release stream, 4 x 5120 at 1024 threads.
pub const ni: usize = 20;

pub fn serves(tg: usize, rows: usize, hc: usize, d: usize, mix: usize, dtype: mlx.mlx_dtype) bool {
    return tg == 1024 and hc * d == tg * ni and mix == mixes and rows >= 256 and dtype == .bfloat16;
}

var part_kernel: ?mlx.mlx_fast_metal_kernel = null;
var part_norm_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sum_split_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The sums by g (`norm`: with the attention side's norm threadgroups).
pub fn partKernel(norm: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (norm) &part_norm_kernel else &part_kernel;
    if (slot.* == null) slot.* = if (norm)
        try dz.buildKernel("dsv41tp_hc_mix_part_norm", &.{ "x", "fn", "eps", "cpre", "w" }, &.{ "part", "pss", "h_out" }, part_source, "#define HC_NORM 1\n")
    else
        try dz.buildKernel("dsv41tp_hc_mix_part", &.{ "x", "fn" }, &.{ "part", "pss" }, part_source, "");
    return slot.*.?;
}

/// The sum over g; `split`: with hc_split's statements after it (pre, post, comb).
pub fn sumKernel(split: bool) !mlx.mlx_fast_metal_kernel {
    const slot = if (split) &sum_split_kernel else &sum_kernel;
    const ins = [_][*:0]const u8{ "part", "pss", "scale", "base", "eps" };
    if (slot.* == null) slot.* = if (split)
        try dz.buildKernel("dsv41tp_hc_mix_sum_split", &ins, &.{ "z", "pre", "post", "comb" }, sum_source, "#define HC_SPLIT 1\n")
    else
        try dz.buildKernel("dsv41tp_hc_mix_sum", &ins, &.{"z"}, sum_source, "");
    return slot.*.?;
}

// ── tests ──

test "hc_mix_g serves the release stream at the stock 1024 threads only" {
    try std.testing.expect(serves(1024, 8192, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(512, 8192, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 128, 4, 5120, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 8192, 4, 6144, 24, .bfloat16));
    try std.testing.expect(!serves(1024, 8192, 4, 5120, 24, .float32));
}
