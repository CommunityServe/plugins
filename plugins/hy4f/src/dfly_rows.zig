//! `config.Dfly.rows` (exact): the drafter's selected history rows (`dfly.selectedRows`) in one launch
//! (kernels/dfly_rows.metal) instead of `dfly.sortedRows`' ArgPartition, which MLX c69303b sends to its full GPU merge
//! sort (mlx/backend/metal/sort.cpp:344-354): at Hy4's 17.5K positions 9 blocks of 2,048, so a block sort, four
//! partition + merge passes and a copy, 10 dispatches on one row a draft layer. That sort is stable (sort.h:75 swaps
//! only on strict less; merge_partition and merge_step take the right side only on `op(b, a)`: sort.h:116, 142, 503),
//! so `argpartition(-int(sel), w - 1)[:w]` is the true positions ascending, then the false ones ascending. The kernel's
//! ordered compaction writes those words: the same positions (uint32, as MLX's argsort gives them) and the same
//! `valid` (src/dfly_rows_test.zig holds them word for word against MLX and a host oracle).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const idx_sel = @import("idx_sel.zig");

const Array = ops.Array;
const Graph = ops.Graph;

const SOURCE = @embedFile("kernels/dfly_rows.metal");
/// The launch's one threadgroup (its scan is written for 32 simdgroups of 32).
const tg: c_int = 1024;

/// The selected rows: positions `[w]` and whether each is selected `[w]` bool.
pub const Rows = struct { idx: Array, valid: Array };

/// A planted defect for the red check (tests only; the kernel's code).
pub const Fault = enum(c_int) {
    none = 0,
    /// The trues written in descending order.
    reversed = 1,
};

var kernel: ?mlx.mlx_fast_metal_kernel = null;
/// Launches since the process started (tests read them).
pub var runs: u64 = 0;
var said = false;

/// The first `w` (1 ..= P) positions of `flat` `[P]` bool in MLX's stable sort order of `-int(flat)` as uint32, and
/// `flat` at them, in one launch. Off the GPU or another shape: error.
pub fn compact(g: *Graph, flat: Array, w: c_int, fault: Fault) !Rows {
    if (!mlx.streamIsGpu(g.s)) return error.Hy4fDflyRowsNeedGpu;
    const sh = ops.shape(flat);
    if (sh.len != 1 or ops.dtype(flat) != .bool_ or w < 1 or w > sh[0]) return error.Hy4fDflyRowsShape;
    const kern = try idx_sel.kernelFor(&kernel, "hy4f_dfly_rows", &.{ "sel", "dims" }, &.{ "idx", "valid" }, SOURCE, "");
    const dims = [2]i32{ sh[0], w };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{w}, 1, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{w}, 1, .bool_));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FAULT", @intFromEnum(fault)));
    var outs: [2]Array = undefined;
    try idx_sel.apply(g, kern, cfg, &.{ flat, try g.fromSlice(i32, &dims, &.{2}) }, &outs);
    runs += 1;
    if (!said) {
        said = true;
        kit.log.info("hy4f: the drafter's selected rows in one launch engaged ({d} of {d} positions)\n", .{ w, sh[0] });
    }
    return .{ .idx = outs[0], .valid = outs[1] };
}
