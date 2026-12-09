//! Semantic check of the MLX forward files without linking MLX: `zig build-obj` only.
const c = @import("mlx_c");
const ops = @import("ops.zig");
const hc = @import("hc.zig");
const rope = @import("rope.zig");
const weights = @import("weights.zig");
const attn = @import("attn.zig");
const dsa = @import("dsa.zig");
const moe = @import("moe.zig");
const model = @import("model.zig");
const state = @import("state.zig");

export fn typecheck() void {
    var g = ops.Graph.init(undefined);
    defer g.deinit();
    const x: c.mlx_array = undefined;
    const p = hc.HyperConnection.pre(undefined, &g, x) catch return;
    _ = p;
    _ = hc.HyperConnection.expand(undefined, &g, x, x, x, x) catch {};
    _ = hc.Head.call(&g, undefined, x) catch {};
    var r = rope.Rope.init(10000, 8, 16, true, null, 1, undefined) catch return;
    defer r.deinit();
    _ = rope.Rope.apply(&g, &r, x, 0, false) catch {};
    _ = weights.Linear.call(undefined, &g, x) catch {};
    _ = weights.MultiLinear.call(undefined, &g, x) catch {};
    _ = attn.Hca.forward(undefined, &g, x, 0, null, null) catch {};
    _ = dsa.Dsa.forward(undefined, &g, x, 0, null, null) catch {};
    _ = moe.LatentMoe.forward(undefined, &g, x) catch {};
    _ = moe.DenseMlp.call(undefined, &g, x) catch {};
    _ = moe.Experts.call(undefined, &g, x, x) catch {};
    const DummySrc = struct {
        pub fn tensor(_: @This(), _: []const u8) c.mlx_array {
            return undefined;
        }
    };
    _ = model.load(undefined, DummySrc{}, undefined) catch {};
    _ = model.Model.forward(undefined, &g, x, 0) catch {};
    _ = model.Model.run(undefined, &g, x, 0, null, null, true, null, null) catch {};
    var st = state.State{ .layers = &.{} };
    st.clear();
    st.evalAll(&.{});
}
