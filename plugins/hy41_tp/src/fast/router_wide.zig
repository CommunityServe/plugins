//! The router's product of a round of many rows on the matrix units, from its BF16 numbers: MLX's takes them in F32, twice the bytes. Only the order
//! of the sums differs.

const l = @import("launch.zig");
const kit = @import("mlx_serve");
const experts = @import("experts.zig");
const forms = @import("../forms.zig");

/// From 22 through 32 for any group. Beyond that only for larger groups.
pub const least = experts.route_limit + 1;
pub const most = 2 * experts.decode_rows;
/// Parts of K, a simdgroup each: `SPLIT` in the text.
const split = 4;

/// `small_wide` makes its text of them.
pub const kernel_body = @embedFile("kernels/router_wide.metal");
pub const kernel_header = @embedFile("kernels/router_wide_header.metal");

pub var kernel: l.Kernel = .{
    .name = "hy41tp_router_wide",
    .inputs = &.{ "x", "w" },
    .outputs = &.{"y"},
    .body = kernel_body,
    .header = kernel_header,
};

pub fn takes(rows: usize, large: bool) bool {
    return rows >= least and rows <= (if (large) @as(usize, most) else 32) and forms.enabled(.wide);
}

/// Prefetch the BF16 matrix only when the product can use it.
pub fn serves(g: *const l.Graph, router: l.Array, x: l.Array) bool {
    const w = kit.mlx_ops.shape(router);
    const r = kit.mlx_ops.shape(x)[0];
    if (!takes(@intCast(r), true) or w.len != 2 or @rem(w[0], 32) != 0 or @rem(w[1], 128 * split) != 0) return false;
    return l.is(router, .bfloat16, w) and l.is(x, .bfloat16, &.{ r, w[1] }) and l.ready(g.s);
}

/// F32 `x @ router.T`, both BF16. Null where it does not serve the call.
pub fn affinities(g: *l.Graph, router: l.Array, x: l.Array) !?l.Array {
    if (!serves(g, router, x)) return null;
    const w = kit.mlx_ops.shape(router);
    const r = kit.mlx_ops.shape(x)[0];
    const threads = 32 * split;
    const groups = @divExact(w[0], 32) * @divTrunc(r + 31, 32);
    const out = try l.launch(g, &kernel, &.{ x, router }, .{ .grid = .{ groups * threads, 1, 1 }, .group = threads }, &.{ .{ "K", w[1] }, .{ "N", w[0] } }, 1, .{.{ &.{ r, w[0] }, .float32 }});
    forms.launched(.wide);
    return out[0];
}
