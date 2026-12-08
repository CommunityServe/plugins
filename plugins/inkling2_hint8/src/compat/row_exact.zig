const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const rowqmv = kit.blocks.qmm.rowqmv;
const lane_qmm = kit.blocks.qmm.lane_qmm;
const simd_qmm = kit.blocks.qmm.simd_qmm;
const sdpa = kit.blocks.attention.sdpa;
const row_attn = kit.blocks.attention.row_attn;
const lane_attn = kit.blocks.attention.lane_attn;
const FUSED_ROWS_MAX_M = kit.blocks.linear.fused_rows.FUSED_ROWS_MAX_M;
const naxAvailable = kit.mlx_device.naxAvailable;
const Linear = @import("linear.zig").Linear;

const Array = ops.Array;
const Graph = ops.Graph;

pub const Lane = enum(u8) { off, rows, mma };
pub const MAX_ROWS = rowqmv.MAX_ROWS;

pub fn fits(l: *const Linear) bool {
    if (l.s.ctx == null) return true;
    return l.mode == .affine and rowqmv.fits(l.w, l.s, l.b, l.bits, l.group_size);
}

pub fn groupServes(lane: Lane, rows: c_int) bool {
    const exact_max: c_int = if (naxAvailable()) lane_qmm.MAX_ROWS else simd_qmm.MAX_ROWS;
    return rows <= FUSED_ROWS_MAX_M or (lane != .off and rows <= exact_max);
}

pub fn linear(lane: Lane, g: *Graph, l: *const Linear, x: Array) !Array {
    if (lane != .off and l.mode == .affine and l.bias.ctx == null) {
        if (try qmm(lane, x, l, g.s)) |y| return g.adopt(y);
    }
    return l.forward(g, x);
}

fn qmm(lane: Lane, x: Array, l: *const Linear, s: ops.Stream) !?mlx.mlx_array {
    if (lane == .mma) {
        if (naxAvailable()) if (try lane_qmm.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, s)) |y| return y;
        if (try simd_qmm.qmm(x, l.w, l.s, l.b, l.bits, l.group_size, s)) |y| return y;
    }
    return rowqmv.qmv(x, l.w, l.s, l.b, l.bits, l.group_size, s);
}

pub fn attendFixed(lane: Lane, g: *Graph, q: Array, k: Array, v: Array, scale: f32, rows: c_int, tree: ?row_attn.Tree) !?Array {
    if ((lane == .off and tree == null) or rows > row_attn.MAX_ROWS) return null;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if ((naxAvailable() and try lane_attn.sdpa(&out, q, k, v, scale, tree, g.s)) or try row_attn.sdpa(&out, q, k, v, scale, tree, g.s))
        return try g.adopt(out);
    _ = mlx.mlx_array_free(out);
    return null;
}

pub fn attend(lane: Lane, g: *Graph, q: Array, k: Array, v: Array, scale: f32, rows: c_int) !?Array {
    if (lane == .off or rows <= 1 or rows > MAX_ROWS) return null;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try sdpa.rowByRowSdpa(&out, q, k, v, scale, rows, g.s);
    return try g.adopt(out);
}
