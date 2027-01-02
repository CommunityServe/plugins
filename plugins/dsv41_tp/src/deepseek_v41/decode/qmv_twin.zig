//! A batched twin of MLX's one-row quantized matmul for an mxfp8 linear's decode rows: y [L, N] = x [L, K] w [N, K]^T
//! (8-bit e4m3 codes, an e8m0 scale per 32 columns), each row's words the words MLX's quantized_matmul gives that row
//! alone, the weight read and dequantized once a chunk of rows.
//!
//! MLX runs x [1, K] on `fp_qmv_fast` where K is a multiple of 256 (quantized.cpp `qmv`, kernels/fp_quantized.h
//! `fp_qmv_fast_impl`), and two or more rows on kernels whose K reduction differs. kernels/qmv_twin.metal is
//! `fp_qmv_fast_impl`'s body over up to `chunk_rows` rows of x a threadgroup: a lane dequantizes its 8 weights and
//! their scale of each output row once a step and multiplies them into every row's own accumulators, so a row's
//! loads, products, sums and roundings are MLX's one-row call's on that row, in its order.
//!
//! An e4m3 weight (4 significant bits) times a bf16 value (8) is exact in f32 and a scale is a power of two, so a
//! fused multiply-add and a rounded multiply then add give the same sum: no contraction choice of either compiler
//! moves a bit. The rows a threadgroup takes move no word: lane l reads the K offsets 8 l + 256 i whatever rows of x
//! share its threadgroup.
//! copied_from: mlx-serve src/plugins/deepseek_v41/decode/qmv_twin.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kernelSource = @import("../../kernel_text.zig").source;
const mlx = @import("mlx_serve").mlx;

const A = mlx.mlx_array;

/// The most rows a call takes: sixteen slots with a full verify window each.
pub const max_rows: usize = 256;

/// The rows of x a threadgroup takes, a kernel each. A call's rows past them take another chunk, which reads the weight
/// again.
const chunk_rows = [_]usize{ 4, 8 };
/// Output rows a simdgroup, as MLX's own.
const output_rows = 4;

/// The kernel of `chunk_rows` a call of `rows` rows takes.
fn served(rows: usize) usize {
    return if (rows <= chunk_rows[0]) 0 else 1;
}

fn chunksOf(rows: usize, per: usize) usize {
    return (rows + per - 1) / per;
}

const source = kernelSource("plugins/deepseek_v41/kernels/qmv_twin.metal");
pub const helpers = kernelSource("plugins/deepseek_v41/kernels/qmv_twin_header.metal");
const ins: []const [*:0]const u8 = &.{ "w", "scales", "x" };
const outs: []const [*:0]const u8 = &.{"y"};

/// The header of the kernel for `rows` rows a threadgroup: the element type and the two row counts as the kernel's
/// constants (MLX's MLX_MTL_CONST spelling), then the fp8 readers.
fn header(comptime rows: usize) [:0]const u8 {
    return std.fmt.comptimePrint("typedef bfloat16_t T;\n" ++
        "static constant constexpr const int NR = {d};\nstatic constant constexpr const int RPS = {d};\n", .{ rows, output_rows }) ++ helpers;
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

/// The kernel for `nr` rows a threadgroup. MLX compiles it at its first evaluated launch.
const Kernel = struct {
    nr: usize,
    kern: mlx.mlx_fast_metal_kernel,

    fn build(comptime nr: usize) !Kernel {
        const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kern = mlx.mlx_fast_metal_kernel_new(std.fmt.comptimePrint("dsv41tp_qmv_twin_r{d}", .{nr}), iv, ov, source, header(nr), true, false);
        if (kern.ctx == null) return error.MetalKernelCompileFailed;
        return .{ .nr = nr, .kern = kern };
    }

    fn deinit(k: *Kernel) void {
        _ = mlx.mlx_fast_metal_kernel_free(k.kern);
    }

    /// Whether the kernel takes `rows` bf16 rows of `k` columns against `w` (uint32 `[n, k / 4]`) and `scales` (uint8
    /// `[n, k / 32]`), both loaded and row-major (the kernel would copy a view whole at every call).
    fn takes(x: A, w: A, scales: A) bool {
        const xs = mlx.getShape(x);
        const ws = mlx.getShape(w);
        const ss = mlx.getShape(scales);
        if (xs.len != 2 or ws.len != 2 or ss.len != 2) return false;
        if (xs[0] < 1 or xs[0] > max_rows or xs[1] < 256 or @mod(xs[1], 256) != 0) return false;
        if (ws[1] * 4 != xs[1] or ss[1] * 32 != xs[1] or ss[0] != ws[0] or ws[0] < 1) return false;
        if (@mod(ws[0], 2 * output_rows) != 0) return false;
        if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(scales) != .uint8) return false;
        const wst = mlx.arrayStridesIfAvailable(w) orelse return false;
        const sst = mlx.arrayStridesIfAvailable(scales) orelse return false;
        return wst[1] == 1 and wst[0] == @as(usize, @intCast(ws[1])) and sst[1] == 1 and sst[0] == @as(usize, @intCast(ss[1]));
    }

    /// x `[L, K]` times the mxfp8 weight, L of 1..`max_rows`: y `[L, N]` bf16, each row MLX's one-row words, a new
    /// array the caller owns. Null (nothing launched) where it declines: not the GPU, a shape, layout or dtype
    /// outside `takes`.
    fn linear(self: *const Kernel, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        if (!mlx.streamIsGpu(s) or !takes(x, w, scales)) return null;
        const rows: usize = @intCast(mlx.getShape(x)[0]);
        const n: usize = @intCast(mlx.getShape(w)[0]);
        const chunks = chunksOf(rows, self.nr);
        const tiles = n / (2 * output_rows);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(n) }, 2, .bfloat16));
        // MLX's threadgroup (32 lanes, two simdgroups); a tile's chunks of rows side by side along x.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(32 * tiles * chunks), 2, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 1));
        const iv = mlx.mlx_vector_array_new_data(&[_]A{ w, scales, x }, 3);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, self.kern, iv, cfg, s));
        var y = mlx.mlx_array_new();
        mlx.check(mlx.mlx_vector_array_get(&y, ov, 0)) catch |e| {
            _ = mlx.mlx_array_free(y);
            return e;
        };
        return y;
    }
};

/// A kernel each of `chunk_rows`.
pub const Twin = struct {
    kerns: [chunk_rows.len]Kernel,

    pub fn build() !Twin {
        var small = try Kernel.build(chunk_rows[0]);
        errdefer small.deinit();
        return .{ .kerns = .{ small, try Kernel.build(chunk_rows[1]) } };
    }

    pub fn deinit(t: *Twin) void {
        for (&t.kerns) |*k| k.deinit();
    }

    /// `Kernel.linear` on the kernel `served` names for x's rows.
    pub fn linear(t: *const Twin, s: mlx.mlx_stream, x: A, w: A, scales: A) !?A {
        const xs = mlx.getShape(x);
        if (xs.len != 2 or xs[0] < 1 or xs[0] > max_rows) return null;
        return t.kerns[served(@intCast(xs[0]))].linear(s, x, w, scales);
    }
};

test "qmv_twin: the row counts and the element type are the kernel's constants, ahead of the fp8 readers" {
    const head = "typedef bfloat16_t T;\nstatic constant constexpr const int NR = 8;\nstatic constant constexpr const int RPS = 4;\n";
    try std.testing.expectEqualStrings(head ++ helpers, header(8));
}

test "qmv_twin: grid covers each full and partial row tile in one launch" {
    const t = std.testing;
    try t.expectEqual(256, max_rows);
    for (1..max_rows + 1) |rows| {
        const per = chunk_rows[served(rows)];
        try t.expectEqual(@as(usize, if (rows <= 4) 4 else 8), per);
        try t.expectEqual(@as(usize, (rows + 7) / 8), chunksOf(rows, per));
    }
}
