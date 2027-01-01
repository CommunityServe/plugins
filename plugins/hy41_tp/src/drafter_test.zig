//! The drafter against the reference implementation's numbers, on the target's rows as the reference computed them.
//! `drafter.safetensors`: two blocks, one behind so few tokens that the target's layers read them all and one behind more.

const std = @import("std");
const kit = @import("mlx_serve");
const config = @import("../config.zig");
const plugin = @import("../plugin.zig");
const reference = @import("reference_test.zig");
const drafter = @import("drafter.zig");

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const testing = std.testing;
const A = mlx.mlx_array;

const near = 1e-3;
/// The most drafts of a block.
const depth = 7;

/// The drafter of the tiny pack and what it reads of the target, whole or as one rank.
const Bench = struct {
    b: reference.Bench,
    ref: kit.weights.load.Weights,
    d: *const drafter.Drafter,
    t: *const drafter.Target,

    fn open(b: *Bench, dist: ?*const abi.DistOps) !void {
        try b.b.open(.{ .drafts = true }, dist, null);
        errdefer b.b.close();
        try b.b.tmp.dir.writeFile(testing.io, .{ .sub_path = "drafter", .data = @embedFile("drafter.safetensors") });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        b.ref = try kit.weights.load.loadWeightsSingleFile(testing.allocator, path[0..try b.b.tmp.dir.realPathFile(testing.io, "drafter", &path)]);
        errdefer b.ref.deinit();
        // The tests read some of it on the host.
        var it = b.ref.map.valueIterator();
        while (it.next()) |x| try ops.eval(x.*);
        const m: *plugin.Model = @ptrCast(@alignCast(b.b.t.model));
        b.d = &m.rounds.?.d;
        b.t = &m.rounds.?.t;
    }

    fn close(b: *Bench) void {
        b.ref.deinit();
        b.b.close();
    }

    /// The reference's block `which`; the caches go on behind it with rows it may not read.
    fn source(b: *Bench, g: *ops.Graph, a: std.mem.Allocator, which: usize) !drafter.Source {
        const k: c_int = @intCast(which);
        const past: u32 = @intCast((mlx.mlx_array_data_int32(b.ref.get("past").?) orelse return error.NoData)[which]);
        const history = try a.alloc(A, b.d.layers.len);
        const best = b.t.cfg.index_topk / config.pool - 1;
        const seen = (mlx.mlx_array_data_uint8(b.ref.get("picked").?) orelse return error.NoData);
        const own = (past - 1) / config.pool;
        for (history, 0..) |*h, i| {
            const l: c_int = @intCast(i);
            const cached = try g.reshape(try g.sliceAxis(b.ref.get("latents").?, 0, l, l + 1), &.{ 98, 72 });
            if (own <= best) {
                h.* = try drafter.history(g, cached, null, past);
                continue;
            }
            const ids = try a.alloc(i32, best);
            var n: usize = 0;
            for (0..own) |at| if (seen[(i * 2 + which) * 98 + at * config.pool] != 0) {
                ids[n] = @intCast(at);
                n += 1;
            };
            try testing.expectEqual(best, n);
            h.* = try drafter.history(g, cached, try g.fromSlice(i32, ids, &.{ 1, @intCast(best) }), past);
        }
        return .{ .past = past, .hidden = try g.sliceAxis(b.ref.get("final").?, 0, k, k + 1), .history = history };
    }

    /// The blocks `which` as one pass of `drafts` drafts, held to the reference.
    fn expectNear(b: *Bench, which: []const usize, drafts: usize) !void {
        var g = b.b.g.scope();
        defer g.deinit();
        const a = b.b.arena.allocator();
        const from = try a.alloc(drafter.Source, which.len);
        const order = try a.alloc(i32, which.len);
        for (from, order, which) |*f, *o, w| {
            f.* = try b.source(&g, a, w);
            o.* = @intCast(w);
        }
        const rows = try g.fromSlice(i32, order, &.{@intCast(which.len)});
        const first = try g.take(b.ref.get("ids").?, try g.take(b.ref.get("past").?, rows, 0), 0);
        const n: c_int = @intCast(drafts);
        const h = try drafter.block(b.d, b.t, &g, from, first, drafts);
        try expectClose(&g, try g.reshape(h, &.{ @intCast(which.len), n, 64 }), try g.sliceAxis(try g.take(b.ref.get("hidden").?, rows, 0), 1, 0, n));
        const got = try drafter.draft(b.d, b.t, &g, from, first, drafts);
        try expectClose(&g, got.sure, try g.sliceAxis(try g.take(b.ref.get("confidence").?, rows, 0), 1, 0, n));
        const want = try g.sliceAxis(try g.take(b.ref.get("tokens").?, rows, 0), 1, 0, n);
        try expectClose(&g, try g.astype(got.ids, .float32), try g.astype(want, .float32));
    }
};

fn expectClose(g: *ops.Graph, got: A, want: A) !void {
    try testing.expectEqualSlices(c_int, ops.shape(want), ops.shape(got));
    const far = try g.max(try g.reshape(try g.abs(try g.sub(got, want)), &.{-1}), 0, false);
    try ops.eval(far);
    var d: f32 = undefined;
    try mlx.check(mlx.mlx_array_item_float32(&d, far));
    if (!(d < near)) return error.FarFromReference;
}

test "hy41_tp: the drafter gives the reference's rows, tokens and confidences, for one block and for several at any depth" {
    var b: Bench = undefined;
    try b.open(null);
    defer b.close();
    try b.expectNear(&.{0}, 7);
    try b.expectNear(&.{1}, 7);
    try b.expectNear(&.{1}, 1);
    const sixteen = [_]usize{ 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0 };
    try b.expectNear(&sixteen, 5);
    // More than the kernels read the caches of in one call.
    try b.expectNear(&(sixteen ++ .{1}), 7);
    try b.expectNear(&(sixteen ++ .{0} ++ sixteen[1..].*), 4);
}

test "hy41_tp places: the host's are the rows that the GPU's launches take" {
    var g: ops.Graph = .init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const best = 7;
    const tokens = 100;
    const cached = try g.reshape(try g.arange(0, tokens, 1, .int32), &.{ tokens, 1 });
    var rnd = std.Random.DefaultPrng.init(7);
    for (1..tokens + 1) |past| {
        // As the indexer leaves them: ascending groups before the token's own, -1 behind them where there are fewer.
        const own = (past - 1) / config.pool;
        var groups: [tokens / config.pool]i32 = undefined;
        for (&groups, 0..) |*o, i| o.* = @intCast(i);
        rnd.random().shuffle(i32, groups[0..own]);
        var picks: [best]i32 = @splat(-1);
        const n = @min(best, own);
        @memcpy(picks[0..n], groups[0..n]);
        std.mem.sort(i32, picks[0..n], {}, std.sort.asc(i32));
        const want = try drafter.history(&g, cached, try g.fromSlice(i32, &picks, &.{ 1, best }), @intCast(past));
        try ops.eval(want);
        var out: [(best + 1) * config.pool]i32 = undefined;
        const got = out[0..drafter.tokensRead(&out, &picks, @intCast(past))];
        try testing.expectEqualSlices(i32, (mlx.mlx_array_data_int32(want) orelse return error.NoData)[0..mlx.mlx_array_size(want)], got);
    }
}

/// The link between two ranks that run in turns, over and over. What a rank hands in for a draft hangs on the drafts before it alone, so
/// each run is given one more true part of the other rank, and the last one all of them.
const Link = struct {
    ranks: [2]Bench = undefined,
    parts: [2][depth]A = @splat(@splat(.{})),
    running: usize = 0,
    gathers: usize = 0,

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        if (ops.dtype(.{ .ctx = x.ctx }) == .int32) return @import("pair_test.zig").Later(true).exchange(ctx, x, out);
        const l: *Link = @ptrCast(@alignCast(ctx.?));
        const y = l.join(.{ .ctx = x.ctx }) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn sum(_: ?*anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) abi.Verdict {
        return .refuse(.failed, "the drafter sums nothing over the ranks");
    }

    fn join(l: *Link, x: A) !A {
        try ops.eval(x);
        const mine = &l.parts[l.running][l.gathers];
        const other = l.parts[l.running ^ 1][l.gathers];
        l.gathers += 1;
        const g = &l.ranks[l.running].b.g;
        mine.* = try g.keep(x);
        const theirs = if (other.ctx == null) x else other;
        const y = try g.concat(if (l.running == 0) &.{ x, theirs } else &.{ theirs, x }, 0);
        try ops.eval(y);
        return g.escape(y);
    }
};

test "hy41_tp: two ranks, each with half of the vocabulary, draft the reference's tokens with one gather a draft and no sum" {
    var l: Link = .{};
    for (&l.ranks, 0..) |*b, rank| {
        errdefer if (rank == 1) l.ranks[0].close();
        try b.open(&.{ .ctx = &l, .rank = @intCast(rank), .world_size = 2, .all_sum = &Link.sum, .all_gather = &Link.gather });
    }
    defer for (&l.ranks) |*b| b.close();
    for (0..depth + 1) |run| for (&l.ranks, 0..) |*b, rank| {
        l.running = rank;
        l.gathers = 0;
        const near_it = b.expectNear(&.{ 0, 1 }, depth);
        if (run == depth) try near_it else near_it catch |e| if (e != error.FarFromReference) return e;
        try testing.expectEqual(depth, l.gathers);
    };
}
