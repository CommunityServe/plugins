//! The small one-row launches against MLX's chains, word for word.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const small = @import("small.zig");
const tk = @import("testkit.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const t = std.testing;

fn floats(g: *l.Graph, x: l.Array) ![]const f32 {
    const c = try g.contiguous(x);
    try ops.eval(c);
    return (mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..mlx.mlx_array_size(c)];
}

fn token(x: l.Array) !i32 {
    try ops.eval(x);
    return (mlx.mlx_array_data_int32(x) orelse return error.NoData)[0];
}

test "hy41_tp gpu pick: one launch finds a row's largest logit, the first of equal ones, and one the better rank's" {
    try tk.needNax();
    var h = tk.Host.init(74);
    defer h.deinit();
    const n = 60416;
    const random = h.prng.random();
    for (0..12) |round| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var both: [2]l.Array = undefined;
        var best: [2]f32 = undefined;
        var place: [2]usize = undefined;
        for (&both, 0..) |*o, rank| {
            const x = try h.normal(n, 3);
            // Ties of the largest, at any two places, at both ends, and all numbers alike; ranks that tie.
            if (round % 4 == 1) for (0..5) |_| {
                x[random.uintLessThan(usize, n)] = 50;
            };
            if (round % 4 == 2) {
                x[0] = 50;
                x[n - 1] = 50;
            }
            if (round == 3) @memset(x, -std.math.inf(f32));
            if (round == 7) @memset(x[0 .. n - 1], -std.math.inf(f32));
            const logits = try g.fromSlice(f32, x, &.{ 1, n });
            const at = try g.astype(try g.argmax(logits, 1, true), .int32);
            place[rank] = @intCast(try token(at));
            best[rank] = x[place[rank]];
            const from: f32 = @floatFromInt(rank * n);
            o.* = (try small.pickRow(&g, logits, from)) orelse return error.Declined;
            errdefer std.debug.print("round {d}, rank {d}\n", .{ round, rank });
            try t.expectEqualSlices(f32, &.{ best[rank], from + @as(f32, @floatFromInt(place[rank])), 0, 0 }, try floats(&g, o.*));
        }
        const second = best[0] < best[1];
        const want: i32 = @intCast(if (second) n + place[1] else place[0]);
        try t.expectEqual(want, try token(try small.pickOfTwo(&g, try g.concat(&both, 0))));
    }
}

test "hy41_tp gpu pick: the last of equal logits is seen as a fault" {
    try tk.needNax();
    var h = tk.Host.init(75);
    defer h.deinit();
    const x = try h.normal(60416, 1);
    x[7] = 50;
    x[60000] = 50;
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const logits = try g.fromSlice(f32, x, &.{ 1, 60416 });
    try t.expectEqual(7, (try floats(&g, (try small.pickRow(&g, logits, 0)) orelse return error.Declined))[1]);
    const held = small.pick_kernel;
    small.pick_kernel = try h.faulty(&held, "at = places[lane];", "at = 0xFFFFFFFFu - places[lane];");
    defer small.pick_kernel = held;
    try t.expect((try floats(&g, (try small.pickRow(&g, logits, 0)) orelse return error.Declined))[1] != 7);
}

test "hy41_tp gpu pick: a lone block's drafts are picked with the words of MLX's chain, and planted faults are seen" {
    try tk.needNax();
    var h = tk.Host.init(76);
    defer h.deinit();
    const k = 3072;
    const low = 128;
    const n = 60416;
    const slots = 7;
    const eps = 1e-5;
    const token_w = try h.matrix(2 * k, k, 8, 0.02);
    const down = try h.matrix(low, k, 8, 0.02);
    const out = try h.matrix(n, low, 8, 0.05);
    var seen: [6]usize = @splat(0);
    for (0..slots) |i| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const at: c_int = @intCast(i);
        const from: f32 = if (i % 2 == 0) 0 else n;
        const id = try g.fromSlice(i32, &.{@as(i32, @intCast(9 * i))}, &.{1});
        const about = try h.normal(k, 0.2);
        for (about) |*v| v.* = tk.bf16(1 + v.*);
        const bias = try h.normal(2, 1);
        const logits = try h.alloc(f32, slots * n);
        for (logits) |*v| v.* = 3 * h.prng.random().floatNorm(f32);
        const c: small.Chain = .{
            .embed = try tk.bf16Array(&g, try h.normal(64 * k, 0.05), &.{ 64, k }),
            .norm = try tk.bf16Array(&g, about, &.{k}),
            .token = try token_w.arrays(&g, &.{2 * k}),
            .row = try tk.bf16Array(&g, try h.normal(slots * 2 * k, 2), &.{ 1, slots, 2 * k }),
            .down = try down.arrays(&g, &.{low}),
            .scale = try tk.bf16Array(&g, try h.normal(slots, 1), &.{slots}),
            .out = try out.arrays(&g, &.{n}),
            .logits = try g.fromSlice(f32, logits, &.{ 1, slots, n }),
            .eps = eps,
        };
        try t.expect(small.chains(&g, &c));
        const says = try g.fromSlice(f32, bias[0..1], &.{ 1, 1 });
        // `drafter.pick`, one draft.
        const y = try c.token.times(&g, try g.rmsNorm(try g.take(c.embed, id, 0), c.norm, eps), 8);
        const both = try g.add(try g.reshape(try g.sliceAxis(c.row, 1, at, at + 1), &.{ 1, 2 * k }), y);
        const gated = try g.mul(try g.silu(try g.sliceAxis(both, 1, 0, k)), try g.sliceAxis(both, 1, k, 2 * k));
        const want_low = try g.mul(try c.down.times(&g, gated, 8), try g.sliceAxis(c.scale, 0, at, at + 1));
        const sums = try g.add(try g.reshape(try g.sliceAxis(c.logits, 1, at, at + 1), &.{ 1, n }), try c.out.times(&g, want_low, 8));
        const place = try token32(&g, sums);
        const want = [4]f32{ (try floats(&g, sums))[place], from + @as(f32, @floatFromInt(place)), bias[0], 0 };
        errdefer std.debug.print("slot {d}\n", .{i});
        const got_low = try small.chainLow(&g, &c, id, at);
        try t.expectEqualSlices(u16, try tk.words(&g, want_low), try tk.words(&g, got_low));
        try t.expectEqualSlices(f32, &want, try floats(&g, try small.chainPick(&g, &c, got_low, says, from, at)));
        // The faults: the token before's row, one rounding left out, up in place of gate, the first slot's scale; the first slot's logits, no correction.
        for ([_]struct { *l.Kernel, []const u8, []const u8 }{
            .{ &small.token_kernel, "size_t(id[0])", "size_t(id[0] ^ 1)" },
            .{ &small.low_kernel, "const bfloat x = silu * u;", "const float x = float(silu) * float(u);" },
            .{ &small.low_kernel, "(g < 0) ? y : 1 - y", "(u < 0) ? y : 1 - y" },
            .{ &small.low_kernel, "scale[slot[0]]", "scale[slot[0] ^ 1]" },
            .{ &small.chain_kernel, "size_t(slot[0]) * N", "size_t(slot[0] ^ 1) * N" },
            .{ &small.chain_kernel, "+ float(more[i])", "+ 0.0f * float(more[i])" },
        }, &seen, 0..) |f, *m, which| {
            // Slot 6 has no neighbour above it.
            if (i == 6) continue;
            const held = f[0].*;
            f[0].* = try h.faulty(&held, f[1], f[2]);
            defer f[0].* = held;
            const bad = try small.chainLow(&g, &c, id, at);
            const differs = if (which < 4) !std.mem.eql(u16, try tk.words(&g, want_low), try tk.words(&g, bad)) else !std.mem.eql(f32, &want, try floats(&g, try small.chainPick(&g, &c, bad, says, from, at)));
            m.* += @intFromBool(differs);
        }
    }
    errdefer std.debug.print("faults seen {any} of 6\n", .{seen});
    for (seen) |m| try t.expect(m >= 5);
}

fn token32(g: *l.Graph, x: l.Array) !usize {
    return @intCast(try token(try g.astype(try g.argmax(x, 1, true), .int32)));
}
