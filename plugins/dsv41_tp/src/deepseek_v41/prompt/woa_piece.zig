//! A split layer's full piece (`seq_split.Pieces.full`) runs its grouped `wo_a` as one launch of MLX's fused NAX GEMM
//! body, stored as the rows its `wo_b` reads.
//!
//! Span by span, each 256-row span ran `wo_a` alone (`attnOutGrouped`: 4 groups x [256, 1024] over K 4096, 128
//! threadgroups, the whole weight read again) and the piece then joined its spans' outputs into `wo_b`'s rows with a
//! copy (`regroupRows`). Here one launch reads the piece's spans' grouped heads where they are (`[og, rows, in]`, one
//! input a span) and the kept dense weight `[og, n, in]`, and writes `[spans x rows, og x n]`: at the release's four
//! spans 512 threadgroups, the weight read once a piece, no copy.
//! Exact: every output keeps MLX's statements (gate_gemm_loop.metal: one f32 accumulator, 16 x 32 x 16 MMAs from k = 0
//! in SK 32 steps, one bf16 store), which MLX's regular kernel runs at each NAX device's tile (32 x 32 a simdgroup);
//! only the tile, the grid and where an output lands change.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/woa_piece.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;
const ggemm = @import("gate_gemm.zig");

const A = mlx.mlx_array;
pub const Tile = ggemm.Tile;

/// The most spans one launch reads (woa_piece.metal's inputs): a piece of up to four spans a rank; a longer piece keeps
/// a matmul a span.
pub const max_parts = 8;

/// MLX's own pick at a piece's 1,024 rows by 1,024 columns (`steel_matmul_regular_axpby_nax`).
pub const tile: Tile = .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 2 };

/// Exact by construction: MLX's 32 x 32 simdgroup tile and BK whole SK 32 steps.
pub fn exact(t: Tile) bool {
    return ggemm.admitted(t) and t.bm / t.wm == 32 and t.bn / t.wn == 32;
}

comptime {
    if (!exact(tile)) @compileError("invalid wo_a piece tile");
}

/// The kernel text, its eight part inputs, the weight and `meta` (`[1]` uint32: the parts read). The count is an
/// input, never a template constant: a piece of two spans (a ragged half) and one of four share one pipeline, so a
/// prompt's first ragged tail compiles nothing.
pub const body: [:0]const u8 = ggemm.sentinel(kernelSource("plugins/deepseek_v41/kernels/woa_piece.metal") ++ "\n#undef kernel\n");
pub const inputs = [_][*:0]const u8{ "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "w", "meta" };
pub const header = ggemm.dense_header;

var cached: ?mlx.mlx_fast_metal_kernel = null;
/// Whether the first launch's line is in the log.
var noted = false;

fn kernel() !mlx.mlx_fast_metal_kernel {
    if (cached) |k| return k;
    const outs = [_][*:0]const u8{"y"};
    const iv = mlx.mlx_vector_string_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new("dsv41tp_woa_piece", iv, ov, body.ptr, header.ptr, true, false);
    if (k.ctx == null) return error.WoaPieceKernel;
    cached = k;
    return k;
}

/// Whether one launch serves heads of `rows` rows a span by `w` (`[og, n, in]` bf16) at `t`: rows, n and in whole
/// tiles.
pub fn serves(w: A, rows: usize, t: Tile) bool {
    const ws = mlx.getShape(w);
    if (!exact(t) or ws.len != 3 or mlx.mlx_array_dtype(w) != .bfloat16) return false;
    return rows > 0 and rows % t.bm == 0 and ws[1] > 0 and @rem(ws[1], t.bn) == 0 and ws[2] > 0 and @rem(ws[2], t.bk) == 0;
}

/// `serves`, and `parts` (at most `max_parts`) are grouped heads `[og, rows, in]` alike in bf16.
pub fn fits(parts: []const A, w: A, t: Tile) bool {
    if (parts.len == 0 or parts.len > max_parts) return false;
    const ws = mlx.getShape(w);
    const xs = mlx.getShape(parts[0]);
    if (xs.len != 3 or xs[1] <= 0 or !serves(w, @intCast(xs[1]), t)) return false;
    for (parts) |x| if (mlx.mlx_array_dtype(x) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(x), &.{ ws[0], xs[1], ws[2] })) return false;
    return true;
}

/// The grid: tiles as MLX lays them out (`swz`), the group the slow part of threadgroup y, so a group's tiles run
/// together (woa_piece.metal).
pub fn grid(t: Tile, rows: usize, n: usize, groups: usize) [3]c_int {
    const swz: usize = @as(usize, 1) << @intCast(t.swz);
    const tiles_m = rows / t.bm;
    const tiles_n = n / t.bn;
    const rows_y = (tiles_m + swz - 1) / swz;
    return .{ @intCast(tiles_n * swz * 32), @intCast(rows_y * groups * t.wn), @intCast(t.wm) };
}

/// `parts`' grouped `wo_a` by `w` (`fits`): `[parts x rows, og x n]` bf16, lazy, the caller owns it.
pub fn launch(s: mlx.mlx_stream, parts: []const A, w: A, t: Tile) !A {
    if (!fits(parts, w, t)) return error.WoaPieceShape;
    const ws = mlx.getShape(w);
    const groups: usize = @intCast(ws[0]);
    const n: usize = @intCast(ws[1]);
    const rows = parts.len * @as(usize, @intCast(mlx.getShape(parts[0])[1]));
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const ys = [_]c_int{ @intCast(rows), @intCast(groups * n) };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ys, ys.len, .bfloat16));
    const g = grid(t, rows, n, groups);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, g[0], g[1], g[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, @intCast(t.wn), @intCast(t.wm)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
    const ints = [_]struct { [*:0]const u8, u32 }{ .{ "BM", t.bm }, .{ "BN", t.bn }, .{ "BK", t.bk }, .{ "WM", t.wm }, .{ "WN", t.wn }, .{ "SWZ", t.swz } };
    for (ints) |p| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, p[0], @intCast(p[1])));
    // The inputs past the piece's parts are bound to its last one and never read.
    const meta = mlx.mlx_array_new_data(&[_]u32{@intCast(parts.len)}, &[_]c_int{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(meta);
    var ins: [max_parts + 2]A = undefined;
    for (ins[0..max_parts], 0..) |*x, i| x.* = parts[@min(i, parts.len - 1)];
    ins[max_parts] = w;
    ins[max_parts + 1] = meta;
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, try kernel(), iv, cfg, s));
    var y = mlx.mlx_array_new();
    mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
        _ = mlx.mlx_array_free(y);
        return e;
    };
    if (!noted) {
        noted = true;
        @import("mlx_serve").log.info("[dsv41] woa piece engaged: {d} spans of {d} rows, {d} groups of {d} by {d}\n", .{ parts.len, rows / parts.len, groups, n, ws[2] });
    }
    return y;
}

// ── tests ──

test "dsv41 woa piece tiles: the tile keeps 32 x 32 simdgroup tiles; a 64-wide one is refused" {
    try std.testing.expect(exact(tile));
    try std.testing.expect(!exact(.{ .bm = 64, .bn = 256, .bk = 512, .wm = 2, .wn = 4, .swz = 2 }));
    try std.testing.expect(!exact(.{ .bm = 128, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .swz = 2 }));
    // A release piece (4 spans of 256 rows, 4 groups of 1,024 by 4,096): 16 row tiles by 8 column tiles a group.
    const g = grid(tile, 1024, 1024, 4);
    try std.testing.expectEqual([3]c_int{ 8 * 4 * 32, 4 * 4 * 4, 2 }, g);
}
