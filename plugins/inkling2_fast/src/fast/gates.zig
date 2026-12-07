//! The `gates` site: a looped layer's message gates over a prompt chunk's rows as one tiled kernel (`gate_mm.metal`,
//! in TurboNAX): F st and G st on the matrix units in f32 and the mix in the epilogue, 64-row tiles of eight SIMD groups.
//! Order class against mlx-serve's exact path (two MLX f32 matmuls, TF32 on NAX, then the gate kernel): precision up.
//! Ported from mlx-serve's inkling2 `gateAt` (kernels.zig at d163e053f).

const kit = @import("mlx_serve");
const nax = @import("turbonax").inkling2;
const launch = @import("launch.zig");

const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const Graph = ops.Graph;
const Array = ops.Array;

pub var kernel: launch.Kernel = .{ .name = "msv_inkling2_gate_mm", .ins = &.{ "A", "MS", "ST", "F", "G" }, .outs = &.{"Y"}, .source = nax.gate_mm, .header = nax.gate_mm_header };

/// Whether the tiles take `a`: forget and message projections `[n, D, rank]` with D and rank multiples of 32.
pub fn takes(a: *const abi.Gates) bool {
    if (a.a.ctx == null or a.ms.ctx == null or a.st.ctx == null or a.forget.ctx == null or a.message.ctx == null) return false;
    const sh = ops.shape(launch.arr(a.forget));
    return sh.len == 3 and @rem(sh[1], 32) == 0 and @rem(sh[2], 32) == 0;
}

/// `a`'s gates `[n, S, D]` f32, owned by `g`.
pub fn gates(g: *Graph, a: *const abi.Gates) !Array {
    const sh = ops.shape(launch.arr(a.forget));
    const s = a.rows;
    const n = a.n;
    const bm: c_int = nax.gate_mm_rows;
    const nt = @divExact(bm, 16) * 2 * 32;
    const o = try launch.launchGrid(g, &kernel, &.{ launch.arr(a.a), launch.arr(a.ms), launch.arr(a.st), launch.arr(a.forget), launch.arr(a.message) }, 1, .{.{ .shape = &.{ n, s, sh[1] }, .dtype = .float32 }}, .{ nt * @divExact(sh[1], 32), @divTrunc(s + bm - 1, bm), n }, .{ nt, 1, 1 }, &.{
        .{ "D", .{ .int = sh[1] } }, .{ "RANK", .{ .int = sh[2] } }, .{ "BM", .{ .int = bm } },
    });
    return o[0];
}
