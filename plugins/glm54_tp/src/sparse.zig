//! Sparse attention over a long text on the GPU's matrix units: every token's score for a row, the best of them, and the
//! attention over those, which reads their rows where the cache has them. The kernels are mlx-serve's for GLM-5-Next,
//! DeepSeek-V4.1 and Qwen4 (see NOTICE), with a second store of rows for the loop's window and a form of the scores for a few rows.
//!
//! MLX's own products write 32 numbers a token and row (38 MB a row at 300,000 tokens) to read them once, and its
//! partition sorts all of them.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const Kernel = @import("launch.zig").Kernel;
const launch = @import("launch.zig").launch;
const launchAs = @import("launch.zig").launchAs;
const Int = @import("launch.zig").Int;

const Array = mlx.mlx_array;
const shapeOf = mlx.getShape;

const units = @embedFile("kernels/nax_header.metal");
var scores_kernel: Kernel = .{
    .name = "glm54_scores",
    .ins = &.{ "q", "k", "w", "params" },
    .source = @embedFile("kernels/scores.metal"),
    .header = units ++ "\n",
    .out = "out",
};
var few_kernel: Kernel = .{
    .name = "glm54_scores_few",
    .ins = &.{ "q", "k", "w", "params" },
    .source = @embedFile("kernels/scores_few.metal"),
    .header = units ++ "\n",
};
// Every row's bound from a sample of it, then one reading (`top_once.metal`), and `top.metal` where that fails.
var top_kernel: Kernel = .{
    .name = "glm54_top",
    .ins = &.{ "scores", "bounds" },
    .source = @embedFile("kernels/top_once.metal") ++ @embedFile("kernels/top.metal"),
    .header = @embedFile("kernels/top_header.metal"),
    .out = "ids",
    .dtype = "Score",
    .spare = .{ "spare", 2 * 8192 },
};
// Rows kept with their rope keys come as one input: Metal does not let two of a kernel's buffers overlap.
fn attendKernel(comptime name: [*:0]const u8, comptime joined: bool, comptime end: [:0]const u8) Kernel {
    return .{
        .name = name,
        .ins = if (joined) &.{ "q", "qpe", "kv", "kv2", "pe2", "idx", "params", "scale" } else &.{ "q", "qpe", "kv", "pe", "kv2", "pe2", "idx", "params", "scale" },
        .source = (if (joined) "const device T* pe = kv;\n" else "") ++ @embedFile("kernels/attend.metal") ++ end,
        .header = units ++ "\n",
        .out = "out",
    };
}
var attend_kernels = [2]Kernel{
    attendKernel("glm54_attend", false, @embedFile("kernels/attend_whole.metal")),
    attendKernel("glm54_attend_joined", true, @embedFile("kernels/attend_whole.metal")),
};
// The same over some of a row's keys, and what joins a row's parts.
var part_kernels = [2]Kernel{
    attendKernel("glm54_attend_part", false, @embedFile("kernels/attend_part.metal")),
    attendKernel("glm54_attend_part_joined", true, @embedFile("kernels/attend_part.metal")),
};
var join_kernel: Kernel = .{
    .name = "glm54_attend_join",
    .ins = &.{"parts"},
    .source = @embedFile("kernels/attend_join.metal"),
    .header = "",
    .out = "out",
};

/// From this many rows on, a tile of rows serves a head at a time; fewer would leave most of it empty.
const wide_rows = 24;

fn ints(g: *Graph, v: []const c_int) !Array {
    return g.adopt(mlx.mlx_array_new_data(v.ptr, &[_]c_int{@intCast(v.len)}, 1, .int32));
}

/// `[rows, tokens]`: a row's score of a token is the sum of its 32 heads' products over zero, each times its weight. `q`
/// `[rows, 32, 128]`, `w` `[rows, 32]` in F32, `keys` `[tokens, 128]`. Row `i` may read up to token `before + i`.
/// Null where the kernels do not take it.
pub fn scores(g: *Graph, q: Array, w: Array, keys: Array, before: c_int) !?Array {
    const qs = shapeOf(q);
    const ks = shapeOf(keys);
    if (!kit.mlx_device.naxAvailable() or kit.mlx_ops.dtype(q) != .bfloat16 or kit.mlx_ops.dtype(keys) != .bfloat16) return null;
    if (qs[1] != 32 or qs[2] != 128 or ks[1] != 128 or ks[0] < 8 or kit.mlx_ops.dtype(w) != .float32) return null;
    const n = qs[0];
    const held = ks[0];
    if (n < wide_rows) {
        const groups = @divTrunc(held + 127, 128);
        return try launchAs(g, &few_kernel, &.{ q, keys, w, try ints(g, &.{ n, held, before }) }, &.{ n, held }, .float32, .bfloat16, .{ groups * 128, 1, 1 }, .{ 128, 1, 1 }, &.{});
    }
    return try launchAs(g, &scores_kernel, &.{ q, keys, w, try ints(g, &.{before}) }, &.{ n, held }, .float32, .bfloat16, .{ @divTrunc(held + 31, 32) * 256, @divTrunc(n + 23, 24), 1 }, .{ 256, 1, 1 }, &.{});
}

/// Past a row's last pick.
pub const none = std.math.maxInt(i32);

/// The `k` best-scored of each row's first `counts[row]` tokens, `[rows, k]`, by token; `none` after them where the row
/// has fewer. Of equal scores the earlier token is taken, so every rank picks the same.
pub fn top(g: *Graph, y: Array, counts: Array, k: c_int) !Array {
    const n = shapeOf(y)[0];
    const team: c_int = if (n >= 256) 256 else if (n >= 64) 512 else 1024;
    return launchAs(g, &top_kernel, &.{ try g.reshape(y, &.{ 1, n, shapeOf(y)[1] }), counts }, &.{ n, k }, .int32, .float32, .{ team, n, 1 }, .{ team, 1, 1 }, &.{
        .{ "TGS", team }, .{ "K", k }, .{ "DIGITS", if (n <= 8) 8 else 11 }, .{ "COMPACT", 0 },
    });
}

/// Compressed rows and their rope keys: `[tokens, 512]` and `[tokens, 64]`, or both in one `[tokens, 576]`.
pub const Store = struct {
    latent: Array,
    rot: ?Array,

    fn tokens(s: Store) c_int {
        return shapeOf(s.latent)[0];
    }
};

/// Up to this many rows, a row's keys are shared among threadgroups: one a row would leave most of the GPU's cores idle.
pub var split_rows: c_int = 64;
/// How many tiles of 128 keys a threadgroup then takes; none, what was fastest for that many rows on an M5 Ultra.
pub var split_span: c_int = 0;
/// And how many heads.
pub var split_heads: c_int = 32;

fn spanOf(rows: c_int, tiles: c_int) c_int {
    if (rows > split_rows) return tiles;
    const fastest: c_int = if (rows <= 8) 1 else if (rows <= 16) 2 else 4;
    return @min(if (split_span > 0) split_span else fastest, tiles);
}

/// The most bytes the parts of up to `rows` rows' attention over `reads` keys take beside its inputs.
pub fn partBytes(heads: u64, rows: u64, reads: u64) u64 {
    const tiles: c_int = @intCast((reads + 127) / 128);
    var most: u64 = 0;
    for ([_]c_int{ 8, 16, split_rows }) |r| {
        const n: c_int = @intCast(@min(rows, @as(u64, @intCast(r))));
        if (n > 0) most = @max(most, heads * @as(u64, @intCast(n * @divTrunc(tiles + spanOf(n, tiles) - 1, spanOf(n, tiles)))) * 516 * 4);
    }
    return most;
}

/// Whether `attend` takes a query `[heads, rows, 576]`.
pub fn serves(q: Array) bool {
    const qs = shapeOf(q);
    return kit.mlx_device.naxAvailable() and kit.mlx_ops.dtype(q) == .bfloat16 and qs[2] == 576 and @rem(qs[0], 32) == 0;
}

/// Each row's attention over its own tokens, `[heads, rows, 512]`: `ids` `[rows, reads]` names them in `keys`, and past
/// its end in `last`; below zero, none.
pub fn attend(g: *Graph, q: Array, keys: Store, last: ?Store, ids: Array, scale: f32) !Array {
    const qs = shapeOf(q);
    const h = qs[0];
    const n = qs[1];
    const tiles = @divTrunc(shapeOf(ids)[1] + 127, 128);
    const span = spanOf(n, tiles);
    const params = try ints(g, &.{ n, keys.tokens(), shapeOf(ids)[1], if (last) |l| l.tokens() else 0, span });
    const by = try g.adopt(mlx.mlx_array_new_data(&scale, &[_]c_int{1}, 1, .float32));
    const joined = keys.rot == null;
    std.debug.assert(last == null or last.?.rot != null);
    // Without a second store its places hold two arrays of their own, which nothing reads.
    const empty: [8]u16 = @splat(0);
    var other: [2]Array = undefined;
    for (&other, 0..) |*x, i| x.* = if (last) |l| (if (i == 0) l.latent else l.rot.?) else try g.adopt(mlx.mlx_array_new_data(&empty, &[_]c_int{ 1, 8 }, 2, .bfloat16));
    const all = [_]Array{ try g.sliceAxis(q, 2, 0, 512), try g.sliceAxis(q, 2, 512, 576), keys.latent, keys.rot orelse keys.latent, other[0], other[1], ids, params, by };
    const fewer = [_]Array{ all[0], all[1], all[2], all[4], all[5], all[6], all[7], all[8] };
    const ins: []const Array = if (joined) &fewer else &all;
    const kinds = [_]Int{ .{ "KS", if (joined) 576 else 512 }, .{ "PS", if (joined) 576 else 64 }, .{ "PO", if (joined) 512 else 0 } };
    if (span == tiles) return launch(g, &attend_kernels[@intFromBool(joined)], ins, &.{ h, n, 512 }, .bfloat16, .{ n * 256, @divExact(h, 32), 1 }, .{ 256, 1, 1 }, &(kinds ++ .{Int{ "TEAM", 256 }}));
    const team = 8 * split_heads;
    const parts = @divTrunc(tiles + span - 1, span);
    const each = try launchAs(g, &part_kernels[@intFromBool(joined)], ins, &.{ h, n, parts, 516 }, .float32, .bfloat16, .{ n * team, @divExact(h, split_heads), parts }, .{ team, 1, 1 }, &(kinds ++ .{Int{ "TEAM", team }}));
    return launch(g, &join_kernel, &.{each}, &.{ h, n, 512 }, .bfloat16, .{ n * 128, h, 1 }, .{ 128, 1, 1 }, &.{.{ "P", parts }});
}
