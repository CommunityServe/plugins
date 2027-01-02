//! The four residual streams, F32 whatever the pack's type. A layer part reads one row, the streams added up with weights that depend on them,
//! and its result goes back to each stream with a weight of its own. That addition waits in `Streams` until the next `enter`, as the kernels do it.

const kit = @import("mlx_serve");
const hc = @import("fast/fast.zig").hc;
const declined = @import("declined.zig");
const Reader = @import("weights.zig").Reader;
const Config = @import("../config.zig").Config;

const A = kit.mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const shape = kit.mlx_ops.shape;

pub const Streams = hc.Streams;
pub const Site = hc.Site;

/// The weights at `at` and the norm `norm` of the row they make.
pub fn read(r: *const Reader, comptime at: []const u8, comptime norm: []const u8, args: anytype) !Site {
    return .{ .mixes = try r.get(at ++ "fn", args), .scale = try r.get(at ++ "scale", args), .base = try r.get(at ++ "base", args), .norm = try r.get(norm, args) };
}

pub fn epsOf(c: *const Config) hc.Eps {
    return .{ .norm = c.rms_norm_eps, .hc = c.hc_eps, .magnitude = c.hc_magnitude };
}

/// The streams `h` `[rows, streams, hidden]` with nothing left to add; `dt` is the type of the rows between them.
pub fn settled(g: *Graph, h: A, dt: kit.mlx_ops.Dtype) !Streams {
    const sh = shape(h);
    return .{ .h = h, .gates = try g.zeros(&.{ sh[0], 2 * sh[1] }, .float32), .y = try g.zeros(&.{ sh[0], sh[2] }, dt), .norm = try g.zeros(&.{sh[2]}, .float32) };
}

/// The normed row the next layer part or the head reads, and the streams its result goes to.
pub fn enter(g: *Graph, x: Streams, site: *const Site, eps: hc.Eps) !hc.Entered {
    if (try hc.enter(g, x, site, eps)) |e| return e;
    declined.note(.streams, hc.refusal(g.s, x, site));
    const h = try sum(g, x, eps);
    const sh = shape(h);
    const flat = try g.reshape(h, &.{ sh[0], -1 });
    const size = try g.rsqrt(try g.addScalar(try g.mean(try g.square(flat), 1, true), eps.norm));
    const mixes = try g.mul(try g.matmul(flat, try g.transpose(site.mixes, &.{ 1, 0 })), size);
    const each = try g.reshape(try g.repeat(site.scale, sh[1], 0), &.{ 1, -1 });
    const gates = try g.sigmoid(try g.add(try g.mul(mixes, each), site.base));
    const pre = try g.addScalar(try g.sliceAxis(gates, 1, 0, sh[1]), eps.hc);
    const row = try g.sum(try g.mul(try g.expandDims(pre, 2), h), 1, false);
    const post = if (shape(gates)[1] == sh[1]) pre else try g.addScalar(try g.mulScalar(try g.sliceAxis(gates, 1, sh[1], 2 * sh[1]), eps.magnitude), eps.hc);
    return .{ .x = try g.astype(try g.rmsNorm(row, site.norm, eps.norm), kit.mlx_ops.dtype(x.y)), .h = h, .gates = try g.concat(&.{ pre, post }, 1) };
}

/// The streams with what waited added.
pub fn settle(g: *Graph, x: Streams, eps: hc.Eps) !A {
    return (try hc.settle(g, x, eps)) orelse sum(g, x, eps);
}

fn sum(g: *Graph, x: Streams, eps: hc.Eps) !A {
    const n = shape(x.h)[1];
    const row = try g.rmsNorm(try g.astype(x.y, .float32), x.norm, eps.norm);
    return g.add(x.h, try g.mul(try g.expandDims(try g.sliceAxis(x.gates, 1, n, 2 * n), 2), try g.expandDims(row, 1)));
}
