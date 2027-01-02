//! Local draw, join and verification on the two halves of the head.
//! The caller owns the gathers. Both forms use the same packets on the wire.
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const Graph = l.Graph;
const A = l.Array;
const shape = kit.mlx_ops.shape;

const select = "#pragma METAL fp contract(off)\n" ++ @embedFile("kernels/draw_select.metal");
var scores: l.Kernel = .{
    .name = "hy41tp_draw_scores",
    .inputs = &.{ "logits", "greedy", "drawn", "before", "previous", "stops", "cfg" },
    .outputs = &.{ "scores", "peaks" },
    .body = @embedFile("kernels/draw_scores.metal"),
};
var mass: l.Kernel = .{
    .name = "hy41tp_draw_mass",
    .inputs = &.{ "scores", "peaks", "temps", "cfg" },
    .outputs = &.{ "best", "mass", "sums" },
    .body = @embedFile("kernels/draw_mass.metal"),
};
var pick: l.Kernel = .{
    .name = "hy41tp_draw_pick",
    .inputs = &.{ "best", "mass", "sums", "says", "coins", "cfg" },
    .outputs = &.{"packet"},
    .header = select,
    .body = @embedFile("kernels/draw_pick.metal"),
};
var join_kernel: l.Kernel = .{
    .name = "hy41tp_draw_join",
    .inputs = &.{ "both", "mass", "temps", "coins", "cfg" },
    .outputs = &.{ "ids", "sure", "words", "next_id", "q" },
    .body = @embedFile("kernels/draw_join.metal"),
};
var residual: l.Kernel = .{
    .name = "hy41tp_draw_residual",
    .inputs = &.{ "target", "q0", "q1", "q2", "q3", "q4", "q5", "q6", "mapping", "draft", "params", "cfg" },
    .outputs = &.{"sent"},
    .header = select,
    .body = @embedFile("kernels/draw_residual.metal"),
};
var settle_kernel: l.Kernel = .{
    .name = "hy41tp_draw_settle",
    .inputs = &.{ "both", "draft", "params", "cfg" },
    .outputs = &.{"words"},
    .body = @embedFile("kernels/draw_settle.metal"),
};

fn grid(groups: c_int) l.Grid {
    return .{ .grid = .{ groups * 256, 1, 1 }, .group = 256 };
}

pub const Offer = struct { packet: A, weights: A, cfg: A };
pub const Pick = struct { ids: A, sure: A, words: A, previous: A, q: A };

/// logits [n,width,V], greedy and drawn corrections [n,V]. First depth
/// passes the same correction twice. Coins have a fixed stride of 14.
pub fn propose(g: *Graph, logits: A, greedy: A, drawn: A, before: A, previous: A, says: A, stops: ?A, temp: A, coins: A, k: c_int, rank: u32) !Offer {
    const n, const width, const v = shape(logits)[0..3].*;
    const blocks = @divTrunc(v + 255, 256);
    const cfg = try g.fromSlice(i32, &.{ width, k, v * @as(i32, @intCast(rank)), @intFromBool(stops != null), n }, &.{5});
    const mask = stops orelse try g.fromSlice(bool, &.{false}, &.{1});
    const local = try l.launch(g, &scores, &.{ logits, greedy, drawn, before, previous, mask, cfg }, grid(n * blocks), &.{.{ "V", v }}, 2, .{
        .{ &.{ n, v }, .float32 }, .{ &.{ n, blocks, 4 }, .float32 },
    });
    const cut = try l.launch(g, &mass, &.{ local[0], local[1], temp, cfg }, grid(n * (blocks + 1)), &.{.{ "V", v }}, 3, .{
        .{ &.{ n, 2 }, .float32 }, .{ &.{ n, v }, .float32 }, .{ &.{ n, blocks + 1 }, .float32 },
    });
    const out = try l.launch(g, &pick, &.{ cut[0], cut[1], cut[2], says, coins, cfg }, grid(n), &.{.{ "V", v }}, 1, .{.{ &.{ n, 6 }, .float32 }});
    return .{ .packet = out[0], .weights = cut[1], .cfg = cfg };
}

pub fn join(g: *Graph, both: A, own: Offer, temp: A, coins: A) !Pick {
    const n, const v = shape(own.weights)[0..2].*;
    const out = try l.launch(g, &join_kernel, &.{ both, own.weights, temp, coins, own.cfg }, grid(@divTrunc(n * v + 255, 256)), &.{.{ "V", v }}, 5, .{
        .{ &.{n}, .int32 }, .{ &.{ n, 1 }, .float32 }, .{ &.{ n, 1 }, .int32 }, .{ &.{n}, .int32 }, .{ &.{ n, v }, .float32 },
    });
    return .{ .ids = out[0], .sure = out[1], .words = out[2], .previous = out[3], .q = out[4] };
}

pub const Remainder = struct { packet: A, cfg: A };

pub fn check(g: *Graph, rank: u32, target: A, qs: []const A, mapping: A, draft: A, params: A) !Remainder {
    const rows, const v = shape(target)[0..2].*;
    const cfg = try g.fromSlice(i32, &.{ shape(qs[0])[0], v * @as(i32, @intCast(rank)), @intCast(qs.len), rows }, &.{4});
    var args: [12]A = undefined;
    args[0] = target;
    @memset(args[1..8], qs[0]);
    @memcpy(args[1..][0..qs.len], qs);
    args[8..].* = .{ mapping, draft, params, cfg };
    const out = try l.launch(g, &residual, &args, grid(rows), &.{.{ "V", v }}, 1, .{.{ &.{ rows, 3 }, .float32 }});
    return .{ .packet = out[0], .cfg = cfg };
}

pub fn settle(g: *Graph, both: A, draft: A, params: A, cfg: A) !A {
    const rows = shape(draft)[0];
    const out = try l.launch(g, &settle_kernel, &.{ both, draft, params, cfg }, .{ .grid = .{ @divTrunc(rows + 31, 32) * 32, 1, 1 }, .group = 32 }, &.{}, 1, .{.{ &.{ rows, 1 }, .float32 }});
    return out[0];
}
