//! Small jobs of a one-row step in one launch each, which MLX does in a chain of them. Same words. Null where a call does not fit.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const attn = @import("attn.zig");

const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;

fn gpu(g: *const Graph) bool {
    return kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(g.s);
}

pub var pick_kernel: l.Kernel = .{ .name = "hy41tp_pick_row", .inputs = &.{ "logits", "from" }, .outputs = &.{"out"}, .body = @embedFile("kernels/pick_row.metal") };

/// One row's largest logit and its place behind `from`, F32 `[1, 4]`, for `pickOfTwo`. `logits` F32 `[1, N]`.
pub fn pickRow(g: *Graph, logits: Array, from: f32) !?Array {
    const sh = shape(logits);
    if (sh.len != 2 or sh[0] != 1 or !l.is(logits, .float32, sh) or !gpu(g)) return null;
    const out = try l.launch(g, &pick_kernel, &.{ logits, try g.fromSlice(f32, &.{from}, &.{1}) }, .{ .grid = .{ 1024, 1, 1 }, .group = 1024 }, &.{.{ "N", sh[1] }}, 1, .{.{ &.{ 1, 4 }, .float32 }});
    return out[0];
}

var two_kernel: l.Kernel = .{ .name = "hy41tp_pick_two", .inputs = &.{"both"}, .outputs = &.{"out"}, .body = @embedFile("kernels/pick_two.metal") };

/// The token of the better of two ranks' `pickRow`, `both` F32 `[2, 4]`: i32 `[1]`.
pub fn pickOfTwo(g: *Graph, both: Array) !Array {
    const out = try l.launch(g, &two_kernel, &.{both}, .{ .grid = .{ 32, 1, 1 }, .group = 32 }, &.{}, 1, .{.{ &.{1}, .int32 }});
    return out[0];
}

/// `normedProduct` of row `id[0]` of an embedding.
const token_spec = l.Kernel{
    .name = "hy41tp_pick_token",
    .inputs = &.{ "x", "id", "norm", "w", "s", "b", "eps" },
    .outputs = &.{"out"},
    .body = body: {
        var text: [:0]const u8 = @embedFile("kernels/q_norm_b.metal");
        for ([_][2][]const u8{
            .{ "const int lane = int(thread_index_in_simdgroup);", "const int lane = int(thread_index_in_simdgroup);\nconst size_t own = size_t(id[0]) * K;" },
            .{ "float(x[g * 128", "float(x[own + g * 128" },
            .{ "float(x[k + i])", "float(x[own + k + i])" },
        }) |e| text = l.edited(text, e[0], e[1]);
        break :body text;
    },
};
pub var token_kernel = token_spec;
var token_bf = l.Projection.init(token_spec, 3);

const low_spec = l.Kernel{
    .name = "hy41tp_pick_low",
    .inputs = &.{ "row", "token", "w", "s", "b", "scale", "slot" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/pick_low.metal"),
};
pub var low_kernel = low_spec;
var low_bf = l.Projection.init(low_spec, 2);

/// `pick_row` of the sum of two rows, with a number that goes over the link beside its two.
pub var chain_kernel: l.Kernel = .{
    .name = "hy41tp_pick_chain",
    .inputs = &.{ "logits", "more", "says", "from", "slot" },
    .outputs = &.{"out"},
    .body = body: {
        var text: [:0]const u8 = @embedFile("kernels/pick_row.metal");
        for ([_][2][]const u8{
            .{ "const float v = logits[i];", "const float v = logits[size_t(slot[0]) * N + i] + float(more[i]);" },
            .{ "+ from[0] : 0.0f", "+ from[0] : lane == 2 ? says[0] : 0.0f" },
        }) |e| text = l.edited(text, e[0], e[1]);
        break :body text;
    },
};

/// What corrects the logits of a block's drafts by the token before each (`drafter.Correction`), for one block on two ranks. `row` BF16 `[1, drafts, 2 K]`,
/// `logits` F32 `[1, drafts, N]`.
pub const Chain = struct { embed: Array, norm: Array, token: l.Packed, row: Array, down: l.Packed, scale: Array, out: l.Packed, logits: Array, eps: f32 };

/// Whether the launches below serve `c`.
pub fn chains(g: *const Graph, c: *const Chain) bool {
    const k = attn.normedWidth(c.norm, c.token) orelse return false;
    const e = shape(c.embed);
    const r = shape(c.row);
    const o = shape(c.logits);
    if (e.len != 2 or e[1] != k or r.len != 3 or o.len != 3 or r[0] != 1 or o[0] != 1 or shape(c.token.w)[0] != r[2] or @rem(r[2], 2) != 0) return false;
    const in = @divExact(r[2], 2);
    const low = shape(c.down.w)[0];
    // As in `normedWidth`: MLX multiplies other shapes by another kernel.
    if (in > 4096 or @rem(in, 512) != 0 or @rem(low, 8) != 0) return false;
    return l.is(c.embed, .bfloat16, e) and l.is(c.row, .bfloat16, r) and l.is(c.logits, .float32, o) and c.down.supports(low, in) and c.out.supports(o[2], low) and
        shape(c.scale).len == 1 and shape(c.scale)[0] >= r[1] and l.is(c.scale, .bfloat16, shape(c.scale)) and l.ready(g.s);
}

/// The low vector of draft `at` behind token `id` i32 `[1]`, BF16 `[1, low]`.
pub fn chainLow(g: *Graph, c: *const Chain, id: Array, at: c_int) !Array {
    const k = shape(c.norm)[0];
    const both = shape(c.row)[2];
    const token = try token_bf.run(g, &token_kernel, &.{ c.embed, id, c.norm, c.token.w, c.token.scales, c.token.biases, try g.fromSlice(f32, &.{c.eps}, &.{1}) }, .{ .grid = .{ both * 8, 1, 1 }, .group = 64 }, &.{.{ "K", k }}, 1, .{.{ &.{ 1, both }, .bfloat16 }});
    const n = shape(c.down.w)[0];
    const out = try low_bf.run(g, &low_kernel, &.{ c.row, token[0], c.down.w, c.down.scales, c.down.biases, c.scale, try g.fromSlice(i32, &.{at}, &.{1}) }, .{ .grid = .{ n * 8, 1, 1 }, .group = 64 }, &.{.{ "K", @divExact(both, 2) }}, 1, .{.{ &.{ 1, n }, .bfloat16 }});
    return out[0];
}

/// The largest of draft `at`'s logits corrected by `low`, its place behind `from`, and `says` F32 of one number, F32 `[1, 4]`, for `pickOfTwo`.
pub fn chainPick(g: *Graph, c: *const Chain, low: Array, says: Array, from: f32, at: c_int) !Array {
    const n = shape(c.logits)[2];
    const more = try c.out.times(g, low, if (c.out.scales.ctx == null) 0 else 8);
    const out = try l.launch(g, &chain_kernel, &.{ c.logits, more, says, try g.fromSlice(f32, &.{from}, &.{1}), try g.fromSlice(i32, &.{at}, &.{1}) }, .{ .grid = .{ 1024, 1, 1 }, .group = 1024 }, &.{.{ "N", n }}, 1, .{.{ &.{ 1, 4 }, .float32 }});
    return out[0];
}
