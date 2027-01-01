//! Exact BF16 products and the fused readers of plain weights. Signed powers of two keep every partial sum exact.
const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const t = std.testing;
const tk = @import("testkit.zig");
const l = @import("launch.zig");
const dense = @import("projections.zig");
const attn = @import("attn.zig");
const five = @import("five.zig");
const hc = @import("hc.zig");
const small = @import("small.zig");
const Matrix = @import("../weights.zig").Matrix;

fn floats(g: *l.Graph, a: l.Array) ![]const f32 {
    const x = try g.contiguous(a);
    try ops.eval(x);
    return (kit.mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..kit.mlx.mlx_array_size(x)];
}

fn pack(w: l.Array) l.Packed {
    return (Matrix{ .w = w }).codes();
}

fn selection(g: *l.Graph, h: *tk.Host, n: usize, k: usize) !l.Array {
    const w = try h.alloc(f32, n * k);
    @memset(w, 0);
    for (0..n) |i| w[i * k + i % k] = 1;
    return tk.bf16Array(g, w, &.{ @intCast(n), @intCast(k) });
}

test "hy41_tp BF16 projections: two plain axes, both arrays in BF16, missing affine scales alone never qualify" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try g.zeros(&.{ 1, 512 }, .bfloat16);
    const p = pack(try g.zeros(&.{ 64, 512 }, .bfloat16));
    try t.expect(p.supports(64, 512) and p.plain(64, 512) and !p.has(&.{64}, 512, 8));
    try t.expectEqual(512, attn.normedWidth(try g.zeros(&.{512}, .bfloat16), p).?);
    try t.expect(!p.supports(64, 256) and !p.supports(32, 512));
    var bad = p;
    bad.biases = try g.zeros(&.{ 64, 8 }, .bfloat16);
    try t.expect(!bad.supports(64, 512));
    bad = try tk.blank(&g, &.{64}, 512, 8);
    bad.scales = .{};
    try t.expect(!bad.supports(64, 512));
    bad = pack(try g.astype(p.w, .float32));
    try t.expect(!bad.supports(64, 512));
    try t.expect(try dense.product(&g, x, bad, .ordinary) == null);
    try t.expect(try dense.product(&g, try g.astype(x, .float32), p, .ordinary) == null);
    try t.expect(try dense.product(&g, try g.reshape(x, &.{ 1, 1, 512 }), p, .ordinary) == null);
    try t.expect(try dense.product(&g, try g.zeros(&.{ 2, 512 }, .bfloat16), p, .ring) == null);
    const m: Matrix = .{ .w = bad.w };
    try t.expect(l.is(try m.times(&g, try g.astype(x, .float32)), .float32, &.{ 1, 64 }));
    try t.expect(l.is(try m.logits(&g, x), .float32, &.{ 1, 64 }));
}

test "hy41_tp gpu BF16 projections: all vector widths, tiles, ring and a changed weight" {
    try tk.needNax();
    var h = tk.Host.init(457);
    defer h.deinit();
    const n = 1024;
    const k = 1024;
    const w = try h.alloc(f32, n * k);
    for (w) |*v| v.* = if (h.prng.random().boolean()) 1 else -1;
    for ([_]c_int{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 33, 65, 116, 129, 384 }) |r| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const in = try h.alloc(f32, @as(usize, @intCast(r)) * k);
        for (in) |*v| v.* = if (h.prng.random().boolean()) 0.5 else -0.5;
        const x = try tk.bf16Array(&g, in, &.{ r, k });
        const m: Matrix = .{ .w = try tk.bf16Array(&g, w, &.{ n, k }) };
        const truth = try m.each(&g, try g.astype(x, .float32));
        const words = try tk.words(&g, try g.astype(truth, .bfloat16));
        try t.expectEqualSlices(u16, words, try tk.words(&g, try m.times(&g, x)));
        if (r == 1 or r == 4 or r == 116) {
            const y = try dense.product(&g, x, m.codes(), .ordinary) orelse return error.Declined;
            try t.expectEqualSlices(u16, words, try tk.words(&g, y));
        }
        if (r == 1) if (try m.codes().ringing(&g, x)) |y| try t.expectEqualSlices(u16, words, try tk.words(&g, y));
        w[0] += 1024;
        const bad: Matrix = .{ .w = try tk.bf16Array(&g, w, &.{ n, k }) };
        w[0] -= 1024;
        const got = try tk.words(&g, try bad.times(&g, x));
        for (0..@intCast(r)) |i| try t.expect(got[i * n] != words[i * n]);
    }
}

test "hy41_tp gpu BF16 projections: both kv_b products, one cache row and the tail of a tile" {
    try tk.needNax();
    var h = tk.Host.init(459);
    defer h.deinit();
    const heads = 16;
    const per = attn.key + attn.value;
    const w = try h.alloc(f32, heads * per * attn.latent);
    @memset(w, 0);
    for (0..heads) |i| {
        const at = i * per * attn.latent;
        for (0..attn.key) |j| w[at + j * attn.latent + j] = @floatFromInt(i + 1);
        for (0..attn.value) |j| w[at + (attn.key + j) * attn.latent + j] = @floatFromInt(i + 1);
    }
    const row: attn.Row = .{ .user = 0, .first = 0, .count = 1, .cap = 1 };
    const meta: [17]attn.Row = @splat(row);
    for ([_]usize{ 1, 8, 17 }) |r| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const sh = [_]c_int{ @intCast(r), heads * attn.value };
        const q = try h.alloc(f32, r * heads * attn.value);
        for (q, 0..) |*v, j| v.* = if ((j % 7) < 3) 1 else -1;
        const kept = [_]l.Array{try tk.bf16Array(&g, &@as([attn.row_width]f32, @splat(1)), &.{ 1, attn.row_width })};
        var c: attn.Call = .{
            .q = try tk.bf16Array(&g, q, &sh),
            .angles = try g.zeros(&.{ @intCast(r), attn.rotary }, .float32),
            .kv_b = pack(try tk.bf16Array(&g, w, &.{ heads * per, attn.latent })),
            .kv = &kept,
            .rows = meta[0..r],
            .sinks = try g.zeros(&.{heads}, .float32),
            .gate = try g.zeros(&sh, .bfloat16),
            .alone = r == 1,
        };
        try t.expectEqual(null, attn.refusal(g.s, &c));
        const got = try tk.words(&g, try attn.absorb(&g, &c, @intCast(r), heads));
        for (0..r * heads) |i| {
            const gain: f32 = @floatFromInt(i % heads + 1);
            for (0..attn.latent) |j| try t.expectEqual(if (j < attn.key) gain * q[i * attn.value + j] else 0, tk.fromBf16(got[i * attn.row_width + j]));
        }
        // Zero scores, one sink with no value and a gate at zero give exactly one quarter of W_v times the cache.
        c.q = c.gate;
        const out = try tk.words(&g, (try attn.attend(&g, &c)) orelse return error.Declined);
        for (out, 0..) |v, j| try t.expectEqual(@as(f32, @floatFromInt(j / attn.value % heads + 1)) * 0.25, tk.fromBf16(v));
        c.kv_b.biases = c.q;
        try t.expectEqual(.formats, attn.refusal(g.s, &c));
    }
}

test "hy41_tp gpu BF16 projections: five input streams, query and KV row, with the wait when available" {
    try tk.needNax();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var h = tk.Host.init(462);
    defer h.deinit();
    const d = 3072;
    const k = 1024;
    const n = 4096;
    const ones: [d]f32 = @splat(1);
    const site: hc.Site = .{
        .mixes = try g.zeros(&.{ 8, 4 * d }, .float32),
        .scale = try g.zeros(&.{2}, .float32),
        .base = try g.zeros(&.{8}, .float32),
        .norm = try g.fromSlice(f32, &ones, &.{d}),
    };
    const x = try h.alloc(f32, 5 * d);
    for (x) |*v| v.* = if (h.prng.random().boolean()) 1 else -1;
    var c: five.Call = .{
        .x = .{
            .h = try g.fromSlice(f32, x[0 .. 4 * d], &.{ 1, 4, d }),
            .y = try tk.bf16Array(&g, x[4 * d ..], &.{ 1, d }),
            .norm = site.norm,
            .gates = try g.zeros(&.{ 1, 8 }, .float32),
        },
        .site = &site,
        .q_a = pack(try selection(&g, &h, k, d)),
        .kv_a = pack(try selection(&g, &h, attn.row_width, d)),
        .q_b = pack(try selection(&g, &h, n, k)),
        .q_norm = try tk.bf16Array(&g, ones[0..k], &.{k}),
        .kv_norm = try g.fromSlice(f32, ones[0..attn.latent], &.{attn.latent}),
        .angles = try g.zeros(&.{ 1, attn.rotary }, .float32),
        .eps = .{ .norm = 1e-6, .hc = 1e-6, .magnitude = 1.7 },
    };
    try t.expectEqual(1, try five.makeRow(&g, c.q_norm, c.q_b));
    for ([_]bool{ false, true }) |wait| {
        if (wait and @import("waits.zig").counts() == null) continue;
        c.x.waits = wait;
        var first = try five.kernels.enter(&g, &c) orelse return error.Declined;
        for ([_]l.Array{ first.q, first.kv }, [_]usize{ k, attn.row_width }) |pieces, span| {
            const values = try floats(&g, pieces);
            for (0..5) |i| try t.expectEqualSlices(f32, x[i * d ..][0..span], values[i * span ..][0..span]);
        }
        // Select the fifth row only. Its RMS is one and q_b repeats it four times.
        first.coeff = try g.fromSlice(f32, &.{ 0, 0, 0, 0, 1, 1, 0, 0 }, &.{8});
        for ([_]bool{ false, true }) |wide| {
            const saved = five.query_wide_ready;
            defer five.query_wide_ready = saved;
            five.query_wide_ready = wide;
            const y = try tk.words(&g, try five.kernels.query(&g, &c, &first));
            for (y, 0..) |v, j| try t.expectEqual(x[4 * d + j % k], tk.fromBf16(v));
        }
        const cache = try tk.words(&g, try five.kernels.cacheRow(&g, &c, &first));
        for (cache[0..attn.latent], 0..) |v, j| try t.expectEqual(x[4 * d + j], tk.fromBf16(v));
    }
    c.x.waits = true;
    c.kv_a = try tk.blank(&g, &.{attn.row_width}, d, 8);
    try t.expectEqual(.formats, five.refusal(g.s, &c));
}

test "hy41_tp gpu BF16 projections: drafter token, gate, low vector and correction at width 128" {
    try tk.needNax();
    var h = tk.Host.init(464);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const k = 512;
    const low = 128;
    const n = 256;
    const ones: [2 * k]f32 = @splat(1);
    const row = try h.alloc(f32, 2 * k);
    @memset(row[0..k], 99);
    @memset(row[k..], 0);
    const weights = try h.alloc(f32, n * low);
    @memset(weights, 0);
    weights[87 * low + 127] = 1;
    const c: small.Chain = .{
        .embed = try tk.bf16Array(&g, &ones, &.{ 2, k }),
        .norm = try tk.bf16Array(&g, ones[0..k], &.{k}),
        .token = pack(try selection(&g, &h, 2 * k, k)),
        .row = try tk.bf16Array(&g, row, &.{ 1, 1, 2 * k }),
        .down = pack(try selection(&g, &h, low, k)),
        .scale = try tk.bf16Array(&g, &.{0.5}, &.{1}),
        .out = pack(try tk.bf16Array(&g, weights, &.{ n, low })),
        .logits = try g.zeros(&.{ 1, 1, n }, .float32),
        .eps = 1e-6,
    };
    try t.expect(small.chains(&g, &c));
    const id = try g.fromSlice(i32, &.{1}, &.{1});
    const v = try small.chainLow(&g, &c, id, 0);
    for (try tk.words(&g, v)) |x| try t.expectEqual(50, tk.fromBf16(x));
    const says = try g.fromSlice(f32, &.{3}, &.{ 1, 1 });
    const got = try small.chainPick(&g, &c, v, says, 1000, 0);
    try t.expectEqualSlices(f32, &.{ 50, 1087, 3, 0 }, try floats(&g, got));
}
