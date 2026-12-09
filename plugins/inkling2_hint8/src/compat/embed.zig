const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const block = @import("block.zig");
const Linear = @import("linear.zig").Linear;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

pub fn gatherRows(parent: *Graph, table: *const Linear, ids: Array, dt: mlx.mlx_dtype) !Array {
    var c = parent.scope();
    defer c.deinit();
    const g = &c;
    const taken = try g.take(table.w, ids, 0);
    if (table.s.ctx == null) return parent.keep(try g.astype(taken, dt));
    const ts = try g.take(table.s, ids, 0);
    const tb = if (table.b.ctx != null) try g.take(table.b, ids, 0) else Array{};
    return parent.keep(try g.call(mlx.mlx_dequantize, .{
        taken,
        ts,
        tb,
        mlx.mlx_optional_int.some(@intCast(table.group_size)),
        mlx.mlx_optional_int.some(@intCast(table.bits)),
        table.mode.cstr(),
        Array{},
        mlx.mlx_optional_dtype{ .value = dt, .has_value = true },
    }));
}

pub const TableEmbed = struct {
    pub const kind: block.Kind = .embed;
    pub const supports_batched_rows = true;
    pub const Weights = struct {
        table: Linear,
        hidden: c_int,
        act: mlx.mlx_dtype = .bfloat16,
        scale: Array = .{},
    };

    pub fn forward(w: *const Weights, c: *Ctx, ids: Array) !Array {
        const g = c.g;
        const sh = ops.shape(ids);
        const flat = try g.reshape(ids, &.{sh[0] * sh[1]});
        const rows = if (w.table.s.ctx == null)
            try gatherRows(g, &w.table, flat, .bfloat16)
        else
            try gatherRows(g, &w.table, flat, w.act);
        const emb = try g.reshape(rows, &.{ sh[0], sh[1], w.hidden });
        return if (w.scale.ctx != null) g.mul(emb, w.scale) else emb;
    }
};
