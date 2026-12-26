//! The threadgroup schedule of a wide prompt layer's `wq_b` product, and MLX's rule for its own NAX GEMM kernels.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/dense_tiles.zig at 60ae12c3 (trimmed).

pub const Tile = struct { bm: u16, bn: u16, bk: u16, wm: u8, wn: u8, swz: u8 };

pub const wq_b: Tile = .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .swz = 0 };

/// Whether `wq_b` runs on its own schedule at m x n x k: the pair's width. Short, thin and split-K products are MLX's.
pub fn servesWqB(m: usize, n: usize, k: usize) bool {
    return m >= 1024 and n == 16384 and k == 1280 and mlxRegular(@intCast(m), @intCast(n), @intCast(k));
}

/// MLX's regular NAX kernel vs its large-K split, for a single matrix.
pub fn mlxRegular(m: u32, n: u32, k: u32) bool {
    const mx = @max(m, n);
    return !(k >= 3 * mx or (mx <= 1024 and k > 2 * mx));
}
