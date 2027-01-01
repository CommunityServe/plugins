//! The Q4_K banks against the F32 values their blocks stand for.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const load = @import("load.zig");
const forward = @import("forward.zig");
const q4k = @import("q4k.zig");
const testing = std.testing;

const Array = mlx.mlx_array;

/// A block's head, packed as llama.cpp packs it.
fn head(d: f16, m: f16, s6: [8]u8, m6: [8]u8) [4]u32 {
    var b: [16]u8 = undefined;
    std.mem.writeInt(u16, b[0..2], @bitCast(d), .little);
    std.mem.writeInt(u16, b[2..4], @bitCast(m), .little);
    for (0..4) |i| {
        b[4 + i] = s6[i] | ((s6[4 + i] >> 4) << 6);
        b[8 + i] = m6[i] | ((m6[4 + i] >> 4) << 6);
        b[12 + i] = (s6[4 + i] & 15) | ((m6[4 + i] & 15) << 4);
    }
    return @bitCast(b);
}

test "glm54_tp: a Q4_K block's scales are the ones packed into it" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var rng = std.Random.DefaultPrng.init(4);
    const n = 64;
    var words: [n][4]u32 = undefined;
    var want: [2][n * 8]f32 = undefined;
    for (&words, 0..) |*w, i| {
        const d: f16 = @floatCast(rng.random().float(f32) * 0.01);
        const m: f16 = @floatCast(rng.random().float(f32) * 0.01);
        var s6: [8]u8 = undefined;
        var m6: [8]u8 = undefined;
        for (&s6, &m6, 0..) |*a, *b, j| {
            a.* = rng.random().uintLessThan(u8, 64);
            b.* = rng.random().uintLessThan(u8, 64);
            want[0][i * 8 + j] = @as(f32, d) * @as(f32, @floatFromInt(a.*));
            want[1][i * 8 + j] = -@as(f32, m) * @as(f32, @floatFromInt(b.*));
        }
        w.* = head(d, m, s6, m6);
    }
    const h = try g.adopt(mlx.mlx_array_new_data(&words, &[_]c_int{ 4, n }, 2, .uint32));
    for (try q4k.expand(&g, h, .float32), want) |x, y| {
        const flat = try g.contiguous(x);
        try mlx.check(mlx.mlx_array_eval(flat));
        try testing.expectEqualSlices(f32, &y, mlx.mlx_array_data_float32(flat).?[0 .. n * 8]);
    }
}

const experts = 8;
const hidden = 768;
const wide = 256;
const picked = 4;

fn bank(g: *Graph, rng: std.Random, out: usize, in: usize) !load.Linear {
    const a = testing.allocator;
    const w = try a.alloc(u32, experts * out * in / 8);
    defer a.free(w);
    for (w) |*x| x.* = rng.int(u32);
    const h = try a.alloc([4]u32, experts * out * in / 256);
    defer a.free(h);
    for (h) |*x| {
        var s6: [8]u8 = undefined;
        var m6: [8]u8 = undefined;
        for (&s6, &m6) |*p, *q| {
            p.* = rng.intRangeAtMost(u8, 8, 63);
            q.* = rng.intRangeAtMost(u8, 8, 63);
        }
        const d = 0.00005 + 0.0001 * rng.float(f32);
        x.* = head(@floatCast(d), @floatCast(d * 7.5), s6, m6);
    }
    var l: load.Linear = .{ .bits = 4, .group = 32 };
    l.w = try g.adopt(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ experts, @intCast(out), @intCast(in / 8) }, 3, .uint32));
    l.h = try g.adopt(mlx.mlx_array_new_data(h.ptr, &[_]c_int{ experts, @intCast(out), @intCast(in / 64) }, 3, .uint32));
    return l;
}

/// The same bank as plain F32 values.
fn plain(g: *Graph, l: load.Linear) !load.Linear {
    const s, const b = try q4k.expand(g, l.h, .float32);
    const f32s: mlx.mlx_optional_dtype = .{ .value = .float32, .has_value = true };
    return .{ .w = try g.call(mlx.mlx_dequantize, .{ l.w, s, b, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "affine", Array{}, f32s }) };
}

/// `|x - y| / |y|` of the row that is furthest off, rows being the last axis.
fn off(g: *Graph, x: Array, y: Array, width: c_int) !f32 {
    const p = try g.astype(try g.reshape(x, &.{ -1, width }), .float32);
    const q = try g.reshape(y, &.{ -1, width });
    const d = try g.sub(p, q);
    const r = try g.sqrt(try g.div(try g.sum(try g.mul(d, d), 1, false), try g.sum(try g.mul(q, q), 1, false)));
    const worst = try g.contiguous(try g.reshape(try g.max(r, 0, false), &.{1}));
    try mlx.check(mlx.mlx_array_eval(worst));
    return mlx.mlx_array_data_float32(worst).?[0];
}

test "glm54_tp: experts with Q4_K scales give what their values give, a token, a round and a prompt" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var rng = std.Random.DefaultPrng.init(54);
    const r = rng.random();
    const e: load.Mlp = .{ .gate = try bank(&g, r, wide, hidden), .up = try bank(&g, r, wide, hidden), .down = try bank(&g, r, hidden, wide) };
    const truth: load.Mlp = .{ .gate = try plain(&g, e.gate), .up = try plain(&g, e.up), .down = try plain(&g, e.down) };
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const f16s = struct {
        fn spelled(gg: *Graph, l: load.Linear) !load.Linear {
            const sc, const b = try q4k.expand(gg, l.h, .bfloat16);
            return .{ .w = l.w, .s = sc, .b = b, .bits = 4, .group = 32 };
        }
    }.spelled;
    const affine: load.Mlp = .{ .gate = try f16s(&g, e.gate), .up = try f16s(&g, e.up), .down = try f16s(&g, e.down) };
    // How far each way is off, and MLX's affine form on the way beside it.
    var worst: [4]f32 = @splat(0);
    var bar: [2]f32 = @splat(0);
    // The last two put few and many rows on an expert, which the kit computes in tiles of other sizes.
    for ([_]c_int{ 1, 2, 3, 5, 8, 24, 100, 600 }) |n| {
        const values = try testing.allocator.alloc(f32, @intCast(n * hidden));
        defer testing.allocator.free(values);
        for (values) |*v| v.* = r.floatNorm(f32);
        const ids = try testing.allocator.alloc(u32, @intCast(n * picked));
        defer testing.allocator.free(ids);
        // Expert 6 is never picked.
        for (ids, 0..) |*v, i| v.* = ([_]u32{ 0, 1, 2, 3, 4, 5, 7 })[(i * 5 + i / 7 + r.uintLessThan(u32, 2)) % 7];
        const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(values.ptr, &[_]c_int{ 1, n, hidden }, 3, .float32)), .bfloat16);
        const picks = try g.adopt(mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, n, picked }, 3, .uint32));
        const want = try forward.unsorted(&g, &truth, try g.astype(x, .float32), picks);
        worst[0] = @max(worst[0], try off(&g, try forward.unsorted(&g, &e, x, picks), want, hidden));
        bar[0] = @max(bar[0], try off(&g, try forward.unsorted(&g, &affine, x, picks), want, hidden));
        for ([_]bool{ false, true }, worst[1..3]) |one_launch, *o| {
            forward.paired = one_launch;
            o.* = @max(o.*, try off(&g, try forward.sorted(&g, &e, x, picks), want, hidden));
        }
        bar[1] = @max(bar[1], try off(&g, try forward.sorted(&g, &affine, x, picks), want, hidden));
        if (n > 8) continue;
        const share = try g.astype(try g.fromSlice(f32, @ptrCast(&@as([8][picked]f32, @splat(.{ 0.9, 0.7, 0.5, 0.4 }))), &.{ 8, picked }), .bfloat16);
        const part = try g.contiguous(try g.sliceAxis(share, 0, 0, n));
        const wanted = try g.sum(try g.mul(want, try g.astype(try g.reshape(part, &.{ 1, n, picked, 1 }), .float32)), 2, false);
        if (n > 1) continue;
        // The shared expert, 8 bits in affine groups, joins a lone token's sum. Here it is the first expert again.
        var sh: [3]kit.blocks.moe.moe_affine4.Bank = undefined;
        var own: load.Mlp = .{};
        inline for (.{ "gate", "up", "down" }, &sh) |f, *b| {
            const first = try g.reshape(try g.sliceAxis(@field(truth, f).w, 0, 0, 1), mlx.getShape(@field(truth, f).w)[1..]);
            var q = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(q);
            try mlx.check(mlx.mlx_quantize(&q, try g.astype(first, .bfloat16), mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{}, s));
            var z: [3]Array = undefined;
            for (&z, 0..) |*y, i| {
                y.* = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_vector_array_get(y, q, i));
                y.* = try g.adopt(y.*);
            }
            b.* = .{ .w = z[0], .s = z[1], .b = z[2] };
            @field(own, f) = .{ .w = z[0], .s = z[1], .b = z[2], .bits = 8, .group = 32 };
        }
        const both = try g.add(wanted, try g.astype(try forward.swiglu(&g, &own, try g.astype(x, .float32)), .float32));
        const one = try q4k.decode(&g, try g.reshape(x, &.{hidden}), e.gate.blocks(), e.up.blocks(), e.down.blocks(), .{ .gate = sh[0], .up = sh[1], .down = sh[2], .out = wide, .bits = 8, .group = 32 }, try g.reshape(picks, &.{picked}), try g.reshape(part, &.{picked}), table);
        worst[3] = @max(worst[3], try off(&g, one.?, both, hidden));
    }
    std.debug.print("Q4_K experts, off at worst: {any}; with affine scales: {any}\n", .{ worst, bar });
    for (worst) |x| try testing.expect(x < 0.02);
}

/// `l` in 8-bit affine groups of 32, `[out, in]`: a shared expert as packs store it.
fn eight(g: *Graph, l: load.Linear) !load.Linear {
    const first = try g.reshape(try g.sliceAxis(l.w, 0, 0, 2), &.{ -1, mlx.getShape(l.w)[2] });
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, try g.astype(first, .bfloat16), mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "affine", .{}, g.s));
    var z: [3]Array = undefined;
    for (&z, 0..) |*y, i| {
        y.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(y, q, i));
        y.* = try g.adopt(y.*);
    }
    return .{ .w = z[0], .s = z[1], .b = z[2], .bits = 8, .group = 32 };
}

test "glm54_tp: experts read once for a round give what their values give, however many tokens share one" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var rng = std.Random.DefaultPrng.init(55);
    const r = rng.random();
    const e: load.Mlp = .{ .gate = try bank(&g, r, wide, hidden), .up = try bank(&g, r, wide, hidden), .down = try bank(&g, r, hidden, wide) };
    const truth: load.Mlp = .{ .gate = try plain(&g, e.gate), .up = try plain(&g, e.up), .down = try plain(&g, e.down) };
    const table = try kit.blocks.mlp.fused_activations.swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    // The shared expert is as wide as two experts: gate and up of 512 outputs, down of 512 inputs.
    var sh: load.Mlp = .{ .gate = try eight(&g, truth.gate), .up = try eight(&g, truth.up) };
    const deep = try g.transpose(try g.reshape(try g.transpose(try g.sliceAxis(truth.down.w, 0, 0, 2), &.{ 0, 2, 1 }), &.{ 2 * wide, hidden }), &.{ 1, 0 });
    sh.down = try eight(&g, .{ .w = try g.reshape(try g.contiguous(deep), &.{ 2, hidden / 2, 2 * wide }) });
    const shared: q4k.Shared = .{ .gate = .{ .w = sh.gate.w, .s = sh.gate.s, .b = sh.gate.b }, .up = .{ .w = sh.up.w, .s = sh.up.s, .b = sh.up.b }, .down = .{ .w = sh.down.w, .s = sh.down.s, .b = sh.down.b }, .out = 2 * wide, .bits = 8, .group = 32 };
    var worst: [2]f32 = @splat(0);
    // Every token the same experts, none in common where there are enough, and drawn.
    for ([_]enum { same, apart, drawn }{ .same, .apart, .drawn }) |how| for (1..9) |rows| {
        const n: c_int = @intCast(rows);
        var values: [8 * hidden]f32 = undefined;
        for (&values) |*v| v.* = r.floatNorm(f32);
        var ids: [8 * picked]u32 = undefined;
        var shares: [8 * picked]f32 = undefined;
        for (&shares) |*v| v.* = 0.1 + r.float(f32);
        for (0..rows) |t| {
            var order: [experts]u32 = undefined;
            for (&order, 0..) |*v, i| v.* = @intCast(i);
            switch (how) {
                .same => std.mem.rotate(u32, order[0..picked], t % picked),
                .apart => std.mem.rotate(u32, &order, picked * t % experts),
                .drawn => r.shuffle(u32, &order),
            }
            @memcpy(ids[t * picked ..][0..picked], order[0..picked]);
        }
        const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(&values, &[_]c_int{ n, hidden }, 2, .float32)), .bfloat16);
        const picks = try g.adopt(mlx.mlx_array_new_data(&ids, &[_]c_int{ n, picked }, 2, .uint32));
        const share = try g.astype(try g.adopt(mlx.mlx_array_new_data(&shares, &[_]c_int{ n, picked }, 2, .float32)), .bfloat16);
        const wide_x = try g.astype(try g.reshape(x, &.{ 1, n, hidden }), .float32);
        const each = try forward.unsorted(&g, &truth, wide_x, try g.reshape(picks, &.{ 1, n, picked }));
        const routed = try g.sum(try g.mul(each, try g.astype(try g.reshape(share, &.{ 1, n, picked, 1 }), .float32)), 2, false);
        const both = try g.add(routed, try g.astype(try forward.swiglu(&g, &sh, wide_x), .float32));
        for ([_]?q4k.Shared{ null, shared }, [_]Array{ routed, both }, &worst) |own, want, *o| {
            const got = try q4k.once(&g, x, e.gate.blocks(), e.up.blocks(), e.down.blocks(), own, picks, share, table);
            o.* = @max(o.*, try off(&g, got.?, want, hidden));
        }
    };
    std.debug.print("experts read once, off at worst: {any} without and with the shared one\n", .{worst});
    for (worst) |x| try testing.expect(x < 0.02);
}
