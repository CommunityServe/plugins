const ops = @import("mlx_serve").mlx_ops;
const block = @import("block.zig");
const Linear = @import("linear.zig").Linear;
const row_exact = @import("row_exact.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

pub fn project(g: *Graph, w: *const Linear, x: Array) !Array {
    if (w.s.ctx != null) return w.forward(g, x);
    var t = g.scope();
    defer t.deinit();
    const sh = ops.shape(w.w);
    var perm: [8]c_int = undefined;
    for (0..sh.len) |i| perm[i] = @intCast(i);
    perm[sh.len - 2] = @intCast(sh.len - 1);
    perm[sh.len - 1] = @intCast(sh.len - 2);
    return g.keep(try t.matmul(x, try t.transpose(w.w, perm[0..sh.len])));
}

pub const LmHead = struct {
    pub const kind: block.Kind = .head;
    pub const supports_batched_rows = true;
    pub const Weights = Linear;

    pub fn forward(w: *const Weights, c: *Ctx, x: Array) !Array {
        if (w.s.ctx != null) return row_exact.linear(c.row_exact, c.g, w, x);
        return project(c.g, w, x);
    }
};
