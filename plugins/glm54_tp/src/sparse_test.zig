//! The sparse launches against MLX's own products, on rows drawn at random.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const sparse = @import("sparse.zig");
const testing = std.testing;

const Array = mlx.mlx_array;

fn drawn(g: *Graph, shape: []const c_int) !Array {
    return g.astype(try g.call(mlx.mlx_random_normal, .{ shape.ptr, shape.len, .float32, 0, 1, Array{} }), .bfloat16);
}

/// The largest difference of `a` from `b`, as a part of the largest value of `b`.
fn off(g: *Graph, a: Array, b: Array) !f32 {
    const x = try g.astype(b, .float32);
    const d = try g.call(mlx.mlx_abs, .{try g.sub(try g.astype(a, .float32), x)});
    const most = try g.call(mlx.mlx_max, .{ d, false });
    const size = try g.call(mlx.mlx_max, .{ try g.call(mlx.mlx_abs, .{x}), false });
    var y: [2]f32 = undefined;
    for ([_]Array{ most, size }, &y) |v, *f| {
        try mlx.check(mlx.mlx_array_eval(v));
        try mlx.check(mlx.mlx_array_item_float32(f, v));
    }
    // `@max` would drop a NaN.
    try testing.expect(std.math.isFinite(y[0]) and std.math.isFinite(y[1]));
    return y[0] / y[1];
}

fn int(g: *Graph, x: c_int) !Array {
    return g.adopt(mlx.mlx_array_new_int(x));
}

/// `picked` names the best of `scores` by a full sort, of equal scores the earlier one, in order, then `none`.
fn expectBest(scores: []const f32, picked: []const i32) !void {
    const order = try testing.allocator.alloc(i32, scores.len);
    defer testing.allocator.free(order);
    for (order, 0..) |*o, j| o.* = @intCast(j);
    std.mem.sort(i32, order, scores, struct {
        fn less(v: []const f32, a: i32, b: i32) bool {
            const x = v[@intCast(a)];
            const y = v[@intCast(b)];
            return if (x == y) a < b else x > y;
        }
    }.less);
    const few = @min(scores.len, picked.len);
    std.mem.sort(i32, order[0..few], {}, std.sort.asc(i32));
    try testing.expectEqualSlices(i32, order[0..few], picked[0..few]);
    for (picked[few..]) |x| try testing.expectEqual(sparse.none, x);
}

test "glm54_tp sparse: the best tokens of a long text, also where a sample of its scores misleads" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var rng = std.Random.DefaultPrng.init(7);
    const Form = enum { drawn, few_values, equal, rising, falling, sampled_high, sampled_low, late, signs };
    {
        // Fewer than 8 numbers reach a kernel in another address space.
        const y = [_]f32{ 3, 1, 4, 1, 5, 9, 2 };
        var g = Graph.init(a, s);
        defer g.deinit();
        const best = try g.contiguous(try sparse.top(&g, try g.adopt(mlx.mlx_array_new_data(&y, &[_]c_int{ 1, y.len }, 2, .float32)), try g.adopt(mlx.mlx_array_new_data(&@as(c_int, y.len), &[_]c_int{1}, 1, .int32)), 3));
        try mlx.check(mlx.mlx_array_eval(best));
        try expectBest(&y, mlx.mlx_array_data_int32(best).?[0..3]);
    }
    // Rows for each size of threadgroup, tokens held on both sides of what is written down (8,192), and odd lengths.
    for ([_][2]usize{ .{ 1, 8191 }, .{ 3, 8193 }, .{ 9, 8200 }, .{ 2, 50003 }, .{ 9, 50003 }, .{ 65, 12289 }, .{ 257, 9001 }, .{ 1, 300001 } }) |size| {
        const n, const held = size;
        const y = try a.alloc(f32, n * held);
        defer a.free(y);
        for (0..n) |i| {
            const count = held - n + 1 + i;
            const form: Form = @fromBackingInt(@intCast((i + held) % std.enums.values(Form).len));
            const apart = count / 4096 * 4;
            for (y[i * held ..][0..held], 0..) |*x, j| {
                const r = rng.random().floatNorm(f32);
                const in_sample = j % apart < 4 and j / apart < 1024;
                x.* = switch (form) {
                    .drawn => r,
                    .few_values => @round(r * 2),
                    .equal => 0.25,
                    .rising => @floatFromInt(j),
                    .falling => -@as(f32, @floatFromInt(j)),
                    .sampled_high => if (in_sample) 100 + r else r,
                    .sampled_low => if (in_sample) r - 100 else r,
                    .late => if (j + 3000 > count) 50 + r else r,
                    .signs => if (r > 0) 0 else -0.0,
                };
                // What a row may not read is never picked, however good.
                if (j >= count) x.* = 1e9;
            }
        }
        var g = Graph.init(a, s);
        defer g.deinit();
        const scores = try g.adopt(mlx.mlx_array_new_data(y.ptr, &[_]c_int{ @intCast(n), @intCast(held) }, 2, .float32));
        const counts = try g.arange(@floatFromInt(held - n + 1), @floatFromInt(held + 1), 1, .int32);
        // GLM-5.4's 2,048 picks, and numbers that would ask for none of the sample or more than all of it.
        for ([_]usize{ 2048, 1, 5000 }) |k| {
            if (k != 2048 and n > 9) continue;
            const best = try g.contiguous(try sparse.top(&g, scores, counts, @intCast(k)));
            try mlx.check(mlx.mlx_array_eval(best));
            const ids = mlx.mlx_array_data_int32(best).?;
            for (0..n) |i| try expectBest(y[i * held ..][0 .. held - n + 1 + i], ids[i * k ..][0..k]);
        }
    }
}

test "glm54_tp sparse: a row's scores, its best tokens and their attention are those of the plain products" {
    if (!kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var worst: [2]f32 = @splat(0);
    // Rows, tokens held and heads. In the last two the first rows have fewer tokens than picks.
    for ([_][3]c_int{ .{ 1, 9000, 32 }, .{ 2, 9, 32 }, .{ 3, 700, 32 }, .{ 8, 5001, 64 }, .{ 23, 4100, 32 }, .{ 24, 4100, 32 }, .{ 70, 6007, 64 }, .{ 300, 5000, 32 }, .{ 2, 20011, 32 }, .{ 49, 20011, 32 }, .{ 7, 2050, 32 }, .{ 300, 2350, 32 } }) |size| {
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const n, const held, const heads = size;
        const k = if (held < 2400 and held > 2048) 2048 else @min(@divTrunc(held, 2), 2048);
        const before = held - n;
        const q = try drawn(&g, &.{ n, 32, 128 });
        const w = try g.astype(try drawn(&g, &.{ n, 32 }), .float32);
        const keys = try drawn(&g, &.{ held, 128 });

        const wide = try g.matmul(try g.astype(try g.reshape(q, &.{ -1, 128 }), .float32), try g.transpose(try g.astype(keys, .float32), &.{ 1, 0 }));
        const over = try g.maximum(try g.reshape(wide, &.{ n, 32, held }), try g.scalar(0, .float32));
        const plain = try g.reshape(try g.matmul(try g.expandDims(w, 1), over), &.{ n, held });
        const row = try g.expandDims(try g.arange(@floatFromInt(before), @floatFromInt(held), 1, .int32), 1);
        const token = try g.expandDims(try g.arange(0, @floatFromInt(held), 1, .int32), 0);
        const reads = try g.call(mlx.mlx_greater_equal, .{ row, token });
        const zero = try g.scalar(0, .float32);
        const got = (try sparse.scores(&g, q, w, keys, before)).?;
        worst[0] = @max(worst[0], try off(&g, try g.where(reads, got, zero), try g.where(reads, plain, zero)));

        // The kernels for a few rows and for many give the same bits, or a round and a prompt could choose other tokens.
        if (n < 24) {
            const again = (try sparse.scores(&g, try g.concat(&@as([24]Array, @splat(q)), 0), try g.concat(&@as([24]Array, @splat(w)), 0), keys, held)).?;
            const same = try g.call(mlx.mlx_array_equal, .{ try g.contiguous(try g.where(reads, try g.sliceAxis(again, 0, 0, n), zero)), try g.contiguous(try g.where(reads, got, zero)), false });
            var y = false;
            try mlx.check(mlx.mlx_array_eval(same));
            try mlx.check(mlx.mlx_array_item_bool(&y, same));
            try testing.expect(y);
        }

        // The best tokens are exactly those of a full sort, of equal scores the earlier one, and come in order.
        const counts = try g.arange(@floatFromInt(before + 1), @floatFromInt(held + 1), 1, .int32);
        const some = try g.call(mlx.mlx_round, .{ got, 1 });
        const best = try g.contiguous(try sparse.top(&g, some, counts, k));
        const values = try g.contiguous(some);
        for ([_]Array{ best, values }) |x| try mlx.check(mlx.mlx_array_eval(x));
        const ids = mlx.mlx_array_data_int32(best).?;
        const all = mlx.mlx_array_data_float32(values).?;
        for (0..@intCast(n)) |i| {
            const count: usize = @intCast(before + 1 + @as(c_int, @intCast(i)));
            try expectBest(all[i * @as(usize, @intCast(held)) ..][0..count], ids[i * @as(usize, @intCast(k)) ..][0..@intCast(k)]);
        }

        const usual = [3]c_int{ sparse.split_rows, sparse.split_span, sparse.split_heads };
        defer sparse.split_rows, sparse.split_span, sparse.split_heads = usual;
        // Attention over the picks, then over the picks and rows of a second store.
        const query = try drawn(&g, &.{ heads, n, 576 });
        const rows = try drawn(&g, &.{ held, 576 });
        const more = try drawn(&g, &.{ 40, 576 });
        const apart = [2]Array{ try g.contiguous(try g.sliceAxis(rows, 1, 0, 512)), try g.contiguous(try g.sliceAxis(rows, 1, 512, 576)) };
        const second: sparse.Store = .{ .latent = try g.contiguous(try g.sliceAxis(more, 1, 0, 512)), .rot = try g.contiguous(try g.sliceAxis(more, 1, 512, 576)) };
        const known = try g.where(try g.less(best, try int(&g, held)), best, try int(&g, -1));
        const near = try g.add(try g.expandDims(try g.arange(@floatFromInt(held - 1), @floatFromInt(held + 40), 1, .int32), 0), try g.zeros(&.{ n, 1 }, .int32));
        const joined = try g.concat(&.{ known, try g.where(try g.call(mlx.mlx_equal, .{ near, try int(&g, held + 7) }), try int(&g, -1), near) }, 1);
        for ([_]bool{ false, true }) |two| {
            const names = if (two) joined else known;
            const store = if (two) try g.concat(&.{ rows, more }, 0) else rows;
            const x = try g.astype(try g.take(store, try g.maximum(names, try int(&g, 0)), 0), .float32);
            const y = try g.mulScalar(try g.matmul(try g.astype(try g.transpose(query, &.{ 1, 0, 2 }), .float32), try g.transpose(x, &.{ 0, 2, 1 })), 0.05);
            const read = try g.expandDims(try g.call(mlx.mlx_greater_equal, .{ names, try int(&g, 0) }), 1);
            const share = try g.softmax(try g.where(read, y, try g.scalar(-std.math.inf(f32), .float32)), 2, true);
            const want = try g.transpose(try g.matmul(share, try g.sliceAxis(x, 2, 0, 512)), &.{ 1, 0, 2 });
            for ([_]sparse.Store{ .{ .latent = rows, .rot = null }, .{ .latent = apart[0], .rot = apart[1] } }) |form| {
                // A row's keys whole, a tile a threadgroup, and three.
                for ([_][2]c_int{ .{ 0, 1 }, .{ n, 0 }, .{ n, 1 }, .{ n, 3 } }) |how| {
                    sparse.split_rows, sparse.split_span = how;
                    sparse.split_heads = if (@rem(n, 2) == 0) 16 else 32;
                    worst[1] = @max(worst[1], try off(&g, try sparse.attend(&g, query, form, if (two) second else null, names, 0.05), want));
                }
            }
        }
    }
    std.debug.print("scores off by {d:.5}, attention by {d:.5} of the largest\n", .{ worst[0], worst[1] });
    try testing.expect(worst[0] < 1e-3);
    try testing.expect(worst[1] < 1e-2);
}

// A kernel whose threads read what others have yet to write is right in most runs, so one comparison would pass it.
test "glm54_tp sparse: attention gives the same bits every time, however a row's keys are shared out" {
    if (!kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const usual = [3]c_int{ sparse.split_rows, sparse.split_span, sparse.split_heads };
    defer sparse.split_rows, sparse.split_span, sparse.split_heads = usual;
    for ([_][2]c_int{ .{ 3, 350 }, .{ 8, 2176 }, .{ 2, 100 } }) |size| {
        const n, const k = size;
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const q = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 32, n, 576 }, 3, .float32, 0, 1, Array{} }), .bfloat16);
        const rows = try g.astype(try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 2 * k, 576 }, 2, .float32, 0, 1, Array{} }), .bfloat16);
        const ids = try g.contiguous(try g.add(try g.expandDims(try g.mulScalar(try g.arange(0, @floatFromInt(k), 1, .int32), 2), 0), try g.zeros(&.{ n, 1 }, .int32)));
        for ([_]Array{ q, rows, ids }) |x| try mlx.check(mlx.mlx_array_eval(x));
        const apart: sparse.Store = .{ .latent = try g.contiguous(try g.sliceAxis(rows, 1, 0, 512)), .rot = try g.contiguous(try g.sliceAxis(rows, 1, 512, 576)) };
        for ([_]sparse.Store{ .{ .latent = rows, .rot = null }, apart }) |form| {
            for ([_][2]c_int{ .{ 0, 1 }, .{ n, 1 }, .{ n, 2 }, .{ n, 4 } }) |how| for ([_]c_int{ 16, 32 }) |heads| {
                sparse.split_rows, sparse.split_span = how;
                sparse.split_heads = heads;
                const first = try sparse.attend(&g, q, form, null, ids, 0.05);
                try mlx.check(mlx.mlx_array_eval(first));
                for (0..10) |_| {
                    var h = Graph.init(testing.allocator, s);
                    defer h.deinit();
                    var same = try h.adopt(mlx.mlx_array_new_bool(true));
                    for (0..40) |_| same = try h.call(mlx.mlx_logical_and, .{ same, try h.call(mlx.mlx_array_equal, .{ try sparse.attend(&h, q, form, null, ids, 0.05), first, false }) });
                    var y = false;
                    try mlx.check(mlx.mlx_array_eval(same));
                    try mlx.check(mlx.mlx_array_item_bool(&y, same));
                    try testing.expect(y);
                }
            };
        }
    }
}
