//! Per-forward barriers for the prefill and decode tests. Each interval includes graph construction and the drain.
//! copied_from: mlx-serve src/plugins/nemochonk/profile.zig at 18091d328, imports rewired to the plugin kit, tests left out.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Stopwatch = @import("mlx_serve").util.io_util.Stopwatch;

pub const Hook = if (@import("builtin").is_test) ?*@This() else @TypeOf(null);

pub const Stage = enum {
    wide,
    gdp_input,
    gdp_conv,
    gdp_householder,
    gdp_gated_norm,
    /// The three above as one launch (`kernels.gdpDecode`).
    gdp_decode,
    gdp_wo,
    dsa_input,
    dsa_index,
    dsa_attention,
    dsa_wo,
    dense_w1,
    dense_activation,
    dense_w2,
    moe_router,
    moe_down,
    moe_w1,
    moe_activation,
    moe_w2,
    moe_up,
    moe_shared,
    head,
};
pub const count = std.enums.values(Stage).len;
pub const Kernels = struct {
    gdp_hh_decode: usize = 0,
    gdp_hh_blocked: usize = 0,
    gdp_hh_ops: usize = 0,
    gdp_decode: usize = 0,
    dsa_scores_metal: usize = 0,
    dsa_scores_ops: usize = 0,
    head: enum { none, matmul, quantized, bf16_f32_small, bf16_f32_wide, bf16_f32_chunked, bf16_f32_tiles, f32_fallback, cuda } = .none,
    fused_routers: usize = 0,
    route_packs: usize = 0,
    expert_picks: usize = 0,
    expert_runs: usize = 0,
    gather_expert_mm_w1: usize = 0,
    gather_expert_mm_w2: usize = 0,
    mapped_nax_w1: usize = 0,
    tiled_nax_w2: usize = 0,
    sparse_mqa: usize = 0,
    sparse_decode: usize = 0,
    fused_256: usize = 0,
    stock_sdpa: usize = 0,
};

clock: Stopwatch,
last: u64 = 0,
ns: [count]u64 = @splat(0),
calls: [count]usize = @splat(0),
kernels: Kernels = .{},
// Keep the strided top-k views until after timing so the byte count uses each layer's actual routes.
routes: [@import("../config.zig").max_blocks]mlx.mlx_array = undefined,
n_routes: usize = 0,

pub fn deinit(p: *@This()) void {
    for (p.routes[0..p.n_routes]) |ids| _ = mlx.mlx_array_free(ids);
}

pub fn end(p: *@This(), stage: Stage, outputs: anytype) !void {
    try mlx.evalFields(outputs);
    const now = p.clock.read();
    p.ns[@backingInt(stage)] += now - p.last;
    p.calls[@backingInt(stage)] += 1;
    p.last = now;
}
