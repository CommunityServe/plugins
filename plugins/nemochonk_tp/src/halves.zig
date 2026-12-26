//! One prompt chunk as two halves in flight on a tensor rank: a half's sums cross the link while the other half
//! computes. The second half reads the cache rows and states the first one leaves, so the pair equals two smaller chunks.
//! copied_from: mlx-serve src/plugins/nemochonk/halves.zig at 18091d328, imports rewired to the plugin kit, tests left out.

const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const Array = mlx.mlx_array;
const dsa = @import("dsa.zig");
const gdp = @import("gdp.zig");
const moe = @import("moe.zig");
const wide = @import("wide_residual.zig");
const plugin = @import("../plugin.zig");
const Model = plugin.Model;
const Rank = @import("tp.zig").Rank;
const submit = @import("tp.zig").submit;

/// Rows of the first half: a multiple of the kernels' row blocks, or 0 where a chunk is too short to cut.
pub fn firstRows(rows: usize) usize {
    return rows / 2 / 64 * 64;
}

/// Every sum below is submitted as it is made, and what reads it is only built: nothing waits for a sum before the
/// next submit that needs it, which is the other half's turn later.
const Half = struct {
    streams: wide.Streams,
    position: u32,
    topk: [1]?Array = .{null},
    shortcut: Array = .{},
    routed: ?moe.Routed = null,

    fn mix(self: *Half, sc: *Scope, m: *const Model, bi: usize, ops: *const abi.CacheOps, cache: abi.Handle, rank: Rank) !void {
        const cfg = &m.cfg;
        const blk = &m.w.blocks[bi];
        const li: u32 = @intCast(bi);
        const x = try self.streams.read(sc, plugin.readsBefore(m, bi), 0, cfg.rms_norm_eps);
        if (blk.ffn == .moe) self.shortcut = try self.streams.read(sc, plugin.readsBefore(m, bi), 1, cfg.rms_norm_eps);
        var parts: [1]Array = undefined;
        const y = switch (blk.mixer) {
            .gdp => |*w| try gdp.forward(sc, cfg, w, x, ops, &.{cache}, li, false, &parts, rank, null),
            .dsa => |*w| try dsa.forward(sc, cfg, cfg.blocks[bi], w, x, ops, &.{cache}, li, &.{self.position}, &self.topk, &parts, rank, null),
        };
        try self.streams.add(sc, y, &blk.attn_conn);
    }

    fn experts(self: *Half, sc: *Scope, m: *const Model, bi: usize, rank: Rank) !void {
        const blk = &m.w.blocks[bi];
        self.routed = if (blk.ffn == .moe) try moe.routedUnderSum(sc, &m.cfg, &blk.ffn.moe, self.shortcut, rank) else null;
    }

    fn feed(self: *Half, sc: *Scope, m: *const Model, bi: usize, rank: Rank) !void {
        const cfg = &m.cfg;
        const blk = &m.w.blocks[bi];
        if (blk.ffn == .none) return;
        const x = try self.streams.read(sc, plugin.readsWithin(m, bi), 0, cfg.rms_norm_eps);
        const y = switch (blk.ffn) {
            .none => unreachable,
            .dense => |*w| try moe.forwardDense(sc, w, x, cfg.activation_tanh_clamp_scale, rank, null),
            .moe => |*w| try moe.forwardMoeRank(sc, cfg, w, self.shortcut, x, rank, self.routed, null),
        };
        try self.streams.add(sc, y, &blk.ffn_conn);
    }

    fn deinit(self: *Half) void {
        if (self.topk[0]) |x| _ = mlx.mlx_array_free(x);
    }
};

/// The trunk over `emb` `[1, T, H]`: the normed hidden rows of both halves.
pub fn forward(sc: *Scope, m: *const Model, emb: Array, ops: *const abi.CacheOps, cache: abi.Handle, position: u32, eval_every: u32) !Array {
    const cfg = &m.cfg;
    const rows = mlx.getShape(emb)[1];
    const cut: c_int = @intCast(firstRows(@intCast(rows)));
    var rank = m.rank;
    rank.eager = true;

    var halves: [2]Half = undefined;
    for (&halves, [_]c_int{ 0, cut }, [_]c_int{ cut, rows }) |*h, start, end| h.* = .{
        .streams = .{ .r = try wide.initStreams(sc, try sc.slice(emb, 1, start, end), cfg.num_residual_streams, cfg.residual_in_fp32) },
        .position = position + @as(u32, @intCast(start)),
    };
    defer for (&halves) |*h| h.deinit();
    const a, const b = .{ &halves[0], &halves[1] };

    // The first half runs one feed-forward ahead, so another half's work follows each sum before its reader.
    for (0..m.w.blocks.len) |bi| {
        try a.mix(sc, m, bi, ops, cache, rank);
        if (bi > 0) try b.feed(sc, m, bi - 1, rank);
        try a.experts(sc, m, bi, rank);
        try a.feed(sc, m, bi, rank);
        try b.mix(sc, m, bi, ops, cache, rank);
        try b.experts(sc, m, bi, rank);
        // The graph keeps what is still to run; the scope's own handles would pin every block's activations.
        if (eval_every > 0 and (bi + 1) % eval_every == 0) {
            const r = b.routed orelse moe.Routed{ .part = .{}, .weights = .{} };
            sc.releaseExcept(&.{ a.streams.r, b.streams.r, b.shortcut, r.part, r.weights });
        }
    }
    try b.feed(sc, m, m.w.blocks.len - 1, rank);
    // The caller owns these after the forward, so none may stay lazy.
    for (m.w.blocks, 0..) |*blk, bi| if (blk.mixer == .gdp) for ([_]abi.StateSlot{ .conv, .ssm }) |slot| {
        try submit(&.{.{ .ctx = ops.state(cache, @intCast(bi), slot).ctx }});
    };

    var hidden: [2]Array = undefined;
    for (&halves, &hidden) |*h, *y| y.* = try h.streams.read(sc, plugin.readsBefore(m, m.w.blocks.len), 0, cfg.rms_norm_eps);
    return sc.concat(&hidden, 1);
}
