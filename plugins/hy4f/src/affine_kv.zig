//! MLX-Serve owns the cache. A KvView describes the actual request, including
//! overrides. Slice the packed triples first to keep a sparse read sparse.
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const ops = kit.mlx_ops;
const mlx = kit.mlx;
const Graph = ops.Graph;
const Array = ops.Array;

pub const Affine = struct {
    bits: u8,
    group: u32,
    k: [3]Array,
    v: [3]Array,

    fn valid(triple: [3]Array, dense: Array, bits: u8, group: u32) bool {
        if (dense.ctx == null or ops.shape(dense).len != 4) return false;
        const sh = ops.shape(dense);
        if (sh[0] != 1 or sh[1] != 1 or sh[3] <= 0) return false;
        const d: u32 = @intCast(sh[3]);
        if (d % group != 0) return false;
        for (triple, 0..) |x, i| {
            if (x.ctx == null) return false;
            const size = ops.shape(x);
            if (size.len != 4 or !std.mem.eql(c_int, size[0..3], sh[0..3])) return false;
            const width = if (i == 0) d / (32 / @as(u32, bits)) else d / group;
            if (size[3] != width or ops.dtype(x) != (if (i == 0) .uint32 else ops.dtype(dense))) return false;
        }
        return true;
    }

    pub fn from(view: *const abi.KvView) !?Affine {
        if (view.bits == 0) return null;
        if ((view.bits != 4 and view.bits != 8) or view.group_size != 64) return error.Hy4fUnsupportedKvLayout;
        const a: Affine = .{
            .bits = view.bits,
            .group = view.group_size,
            .k = .{ .{ .ctx = view.k_q.ctx }, .{ .ctx = view.k_scales.ctx }, .{ .ctx = view.k_biases.ctx } },
            .v = .{ .{ .ctx = view.v_q.ctx }, .{ .ctx = view.v_scales.ctx }, .{ .ctx = view.v_biases.ctx } },
        };
        if (!valid(a.k, .{ .ctx = view.k.ctx }, a.bits, a.group) or !valid(a.v, .{ .ctx = view.v.ctx }, a.bits, a.group)) return error.Hy4fBadKvTriple;
        return a;
    }

    fn expand(a: Affine, g: *Graph, p: [3]Array) !Array {
        return g.call(mlx.mlx_dequantize, .{
            p[0],     p[1],    p[2],                                                                  mlx.mlx_optional_int.some(@intCast(a.group)), mlx.mlx_optional_int.some(@intCast(a.bits)),
            "affine", Array{}, mlx.mlx_optional_dtype{ .value = ops.dtype(p[1]), .has_value = true },
        });
    }

    /// The target, verifier and drafter use the same selected latent rows.
    pub fn selected(a: Affine, g: *Graph, idx: Array) !Array {
        var p: [3]Array = undefined;
        const flat = try g.reshape(idx, &.{-1});
        for (&p, a.k) |*out, x| out.* = try g.take(x, flat, 2);
        return a.expand(g, p);
    }

    /// Re-pool just the completed groups, including any invalidated by rollback.
    pub fn indexRows(a: Affine, g: *Graph, lo: c_int, hi: c_int) !Array {
        var p: [3]Array = undefined;
        for (&p, a.v) |*out, x| out.* = try g.sliceAxis(x, 2, lo, hi);
        return g.reshape(try a.expand(g, p), &.{ hi - lo, -1 });
    }
};
