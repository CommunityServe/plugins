//! `small_wide` at the release's shapes against float64, and which calls it serves.

const std = @import("std");
const kit = @import("mlx_serve");
const small = @import("small_wide.zig");
const Matrix = @import("../weights.zig").Matrix;
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const t = std.testing;
const toBf16 = kit.testing.kernel_contract.spec.toBf16;

test "hy41_tp small_wide: a block holds the numbers of 32 rows and 32 columns, each the one its code, scale and bias give" {
    var h = tk.Host.init(12);
    defer h.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const n, const k = .{ 96, 1024 };
    const m = try h.matrix(n, k, 8, 0.05);
    const got = try tk.words(&g, (try small.blocks(&g, try m.arrays(&g, &.{n}))).?);
    for (0..n) |i| for (0..k) |j| {
        const at = (i / 32 * (k / 32) + j / 32) * 1024 + i % 32 * 32 + j % 32;
        const group = (i * k + j) / 64;
        const product = m.scales[group] * @as(f32, @floatFromInt(m.codes[i * k + j]));
        try t.expectEqual(toBf16(product + m.biases[group]), got[at]);
    };
    // 48 rows are no whole blocks, 576 columns no whole parts, 4 bits no bytes.
    for ([_]struct { c_int, c_int, u4 }{ .{ 48, 1024, 8 }, .{ 64, 576, 8 }, .{ 64, 1024, 4 } }) |c|
        try t.expectEqual(null, try small.blocks(&g, try tk.blank(&g, &.{c[0]}, c[1], c[2])));
}

test "hy41_tp small_wide: 65 to 128 rows read blocks of every shape" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const m: Matrix = .{ .w = try g.zeros(&.{1}, .uint32), .bits = 8, .wide = try g.zeros(&.{2}, .bfloat16) };
    const plain: Matrix = .{ .w = m.w, .bits = 8 };
    for ([_]usize{ 1, 28, 64, 65, 96, 128, 129, 2048 }) |rows| {
        const wide = rows > 64 and rows < 129;
        try t.expectEqual(wide, small.takes(rows));
        try t.expectEqual((if (wide) m.wide.? else m.w).ctx, m.read(rows).ctx);
        try t.expectEqual(m.w.ctx, plain.read(rows).ctx);
    }
    try t.expectEqual(m.wide.?.ctx, m.codes().wide.?.ctx);
}

test "hy41_tp gpu small_wide: 41 to 128 rows against float64 and the kit, with planted faults" {
    try tk.needNax();
    var h = tk.Host.init(144);
    defer h.deinit();
    const most = 129;
    const k = 3072;
    const x = try h.normal(most * k, 1);
    for ([_]usize{ 576, 1024, 1536 }) |n| {
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const m = try h.matrix(n, k, 8, 0.05);
        var p = try m.arrays(&g, &.{@intCast(n)});
        const want = try h.alloc(f64, most * n);
        const row = try h.alloc(f64, k);
        for (0..most) |r| {
            for (row, x[r * k ..][0..k]) |*o, v| o.* = v;
            for (want[r * n ..][0..n], 0..) |*o, i| o.* = m.dot(i, row);
        }
        const wide = (try small.blocks(&g, p)).?;
        for ([_]usize{ 40, 41, 64, 65, 80, 81, 96, 97, 128, 129 }) |rows| {
            errdefer std.debug.print("{d} outputs, {d} rows\n", .{ n, rows });
            const in = try tk.bf16Array(&g, x[0 .. rows * k], &.{ @intCast(rows), k });
            p.wide = wide;
            const ran = small.ran;
            const got = try tk.words(&g, try p.times(&g, in, 8));
            const active = rows >= 41 and rows <= 128;
            try t.expectEqual(ran + @intFromBool(active), small.ran);
            if (!active) {
                try t.expect(tk.distance(got, want[0 .. rows * n]) < 0.006);
                continue;
            }
            p.wide = null;
            const kits = try tk.words(&g, try p.times(&g, in, 8));
            try t.expectEqual(ran + 1, small.ran);
            const near = tk.distance(kits, want[0 .. rows * n]);
            const far = tk.distance(got, want[0 .. rows * n]);
            errdefer std.debug.print("{e} from float64, the kit's {e}\n", .{ far, near });
            try t.expect(far < 3 * near);
            for ([_][2][]const u8{
                // Every tile multiplies the first one's rows. A row left out would not do: a reused buffer can hold its right numbers.
                .{ "x + size_t(r0) * K", "x" },
                .{ "p < SPLIT; ++p", "p < SPLIT - 1; ++p" },
                // Every block of outputs multiplies the first one's weights.
                .{ "w + size_t(n0) * K", "w" },
            }) |fault| {
                const held = small.kernel;
                small.kernel = try h.faulty(&held, fault[0], fault[1]);
                defer small.kernel = held;
                try t.expect(tk.distance(try tk.words(&g, (try small.product(&g, wide, in)).?), want[0 .. rows * n]) > 10 * far);
            }
        }
    }
}

test "hy41_tp small_wide: only the measured matrices start at 41 rows, including prefetch" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    for ([_][2]c_int{ .{ 576, 3072 }, .{ 1024, 3072 }, .{ 1536, 3072 }, .{ 1536, 1024 }, .{ 2048, 3072 } }, 0..) |sh, i| {
        const m: Matrix = .{ .w = try g.zeros(&.{1}, .uint32), .bits = 8, .wide = try g.zeros(&sh, .bfloat16) };
        for (1..385) |r| {
            const wide = (r >= 65 and r <= 128) or (i < 3 and r >= 41 and r <= 64);
            try t.expectEqual(wide, small.reads(r, m.wide.?));
            try t.expectEqual((if (wide) m.wide.? else m.w).ctx, m.read(r).ctx);
        }
    }
}
