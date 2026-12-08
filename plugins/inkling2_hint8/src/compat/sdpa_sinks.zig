const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Array = ops.Array;
const Graph = ops.Graph;

pub fn sdpaSinks(g: *Graph, q: Array, k: Array, v: Array, scale: f32, mode: [*:0]const u8, mask: Array, sinks: Array, force: bool) !Array {
    return g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, k, v, scale, mode, mask, sinks, force });
}

pub fn sdpaRaw(g: *Graph, q: Array, k: Array, v: Array, scale: f32, mode: [*:0]const u8, mask: Array, force: bool) !Array {
    return sdpaSinks(g, q, k, v, scale, mode, mask, .{}, force);
}
