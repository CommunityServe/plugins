//! The products that ring for the CPU themselves (`Packed.ringing`) as they stand before the pair's sums, at the
//! release's widths: attn_out, a sum on the CPU, `hc.enter`, the experts' last product, a sum, `hc.enter`, and on. Every array against the same
//! chain on MLX's product.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const hc = @import("hc.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");
const fence_inside = kit.blocks.fence_inside;
const rowqmv = kit.blocks.qmm.rowqmv;

const t = std.testing;
const Array = l.Array;
const width = 3072;
const inner = [2]c_int{ 8192, 4096 };
const eps: hc.Eps = .{ .norm = 1e-5, .hc = 1e-3, .magnitude = 1.7 };
/// Of a chain, two sums each.
const hops = 20;
/// Arrays a sum leaves behind it: itself, and `enter`'s three.
const each = 4;
/// Chains with inputs of their own, taken in turn: a buffer used again never holds the values it is about to get.
const sets = 4;

/// A pair serves with it. MLX keeps its first look at it, at its first fence, so a test that sets it comes too late: the test program has to
/// start with it. Without it nothing rings inside a kernel.
pub fn needFastFences() !void {
    const v = std.c.getenv("MLX_METAL_FAST_SYNCH");
    if (v != null and std.mem.eql(u8, std.mem.span(v.?), "1")) return;
    std.debug.print("rings: MLX's fast fences are off: start the test program with MLX_METAL_FAST_SYNCH=1\n", .{});
    return error.FastFencesOff;
}

const Rig = struct {
    host: tk.Host,
    g: l.Graph,
    cpu: mlx.mlx_stream,
    w: [2]l.Packed,
    site: hc.Site,
    norm: Array,
    part: Array,
    first: [sets]Array,
    rest: [sets][2]Array,
    h: [sets]Array,
    gates: Array,
    want: [sets][2 * hops * each]Array,
    turn: usize = 0,

    fn open(r: *Rig, plain: bool) !void {
        try tk.needNax();
        try needFastFences();
        const before = fence_inside.counts() orelse return error.MlxWithoutThePatch;
        r.turn = 0;
        r.host = .init(1227);
        errdefer r.host.deinit();
        r.g = l.Graph.init(t.allocator, tk.stream());
        errdefer r.g.deinit();
        const n = &r.host;
        for (&r.w, inner) |*w, k| {
            const scale = 1 / @sqrt(@as(f32, @floatFromInt(k)));
            w.* = if (plain)
                .{ .w = try tk.bf16Array(&r.g, try n.normal(@intCast(width * k), scale), &.{ width, k }), .scales = .{}, .biases = .{} }
            else
                try (try n.matrix(width, @intCast(k), 8, scale)).arrays(&r.g, &.{width});
        }
        r.site = .{
            .mixes = try r.g.fromSlice(f32, try n.normal(8 * 4 * width, 0.02), &.{ 8, 4 * width }),
            .scale = try r.g.fromSlice(f32, try n.normal(2, 1), &.{2}),
            .base = try r.g.fromSlice(f32, try n.normal(8, 0.5), &.{8}),
            .norm = try r.g.fromSlice(f32, try n.normal(width, 1), &.{width}),
        };
        r.norm = try r.g.fromSlice(f32, try n.normal(width, 1), &.{width});
        r.part = try tk.bf16Array(&r.g, try n.normal(width, 1), &.{ 1, width });
        r.gates = try r.g.fromSlice(f32, try n.normal(8, 0.5), &.{ 1, 8 });
        r.cpu = mlx.mlx_default_cpu_stream_new();
        errdefer _ = mlx.mlx_stream_free(r.cpu);
        for (&r.first, &r.rest, &r.h) |*x, *rest, *h| {
            x.* = try tk.bf16Array(&r.g, try n.normal(width, 1), &.{ 1, width });
            for (rest, inner) |*o, k| o.* = try tk.bf16Array(&r.g, try n.normal(@intCast(k - width), 1), &.{ 1, k - width });
            h.* = try r.g.fromSlice(f32, try n.normal(4 * width, 2), &.{ 1, 4, width });
        }
        for (&r.want, 0..) |*want, i| {
            try r.chain(&r.g, i, false, want);
            try evalAll(want);
        }
        try t.expectEqual(before, fence_inside.counts().?);
    }

    fn close(r: *Rig) void {
        _ = mlx.mlx_stream_free(r.cpu);
        r.g.deinit();
        r.host.deinit();
    }

    fn chain(r: *Rig, g: *l.Graph, i: usize, rings: bool, out: *[2 * hops * each]Array) !void {
        var x = r.first[i];
        for (0..2 * hops) |k| {
            const in = try g.concat(&.{ x, r.rest[i][k % 2] }, 1);
            const w = r.w[k % 2];
            var y = if (rings) (try w.ringing(g, in)) orelse return error.Declined else try w.times(g, in, if (w.scales.ctx == null) 0 else 8);
            // The sum on the CPU's stream, straight from the product; more than one makes the link slower.
            for (0..k % 4 + 1) |_| {
                var o = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&o, y, r.part, r.cpu));
                y = try g.adopt(o);
            }
            const e = (try hc.enter(g, .{ .h = r.h[i], .gates = r.gates, .y = y, .norm = r.norm }, &r.site, eps)) orelse return error.Declined;
            out[k * each ..][0..each].* = .{ y, e.x, e.h, e.gates };
            x = e.x;
        }
    }

    /// The next chain with the products that ring: the first array with other words.
    fn next(r: *Rig) !?usize {
        const i = r.turn % sets;
        r.turn += 1;
        var g = r.g.scope();
        defer g.deinit();
        var got: [2 * hops * each]Array = undefined;
        const before = fence_inside.counts().?;
        try r.chain(&g, i, true, &got);
        try evalAll(&got);
        const now = fence_inside.counts().?;
        try t.expectEqual(2 * hops, now[1] - before[1]);
        try t.expectEqual(before[0], now[0]);
        for (&r.want[i], &got, 0..) |a, b, k| if (!std.mem.eql(u8, try bytes(a), try bytes(b))) return k;
        return null;
    }
};

fn evalAll(xs: []const Array) !void {
    const v = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    try mlx.check(mlx.mlx_eval(v));
}

fn bytes(x: Array) ![]const u8 {
    return (mlx.mlx_array_data_uint8(x) orelse return error.NoData)[0 .. mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x)];
}

fn tell(at: usize) void {
    std.debug.print("rings: other words in {s} behind sum {d}\n", .{ ([each][]const u8{ "the sum", "the input", "the streams", "the gates" })[at % each], at / each });
}

test "hy41_tp gpu one row: the products that ring themselves give MLX's words across the CPU" {
    var r: Rig = undefined;
    try r.open(false);
    defer r.close();
    for (0..8 * sets) |_| if (try r.next()) |at| {
        tell(at);
        return error.OtherWords;
    };
}

test "hy41_tp gpu BF16 projections: every group writes its pairs before ringing across the CPU" {
    var r: Rig = undefined;
    try r.open(true);
    defer r.close();
    for (0..2 * sets) |_| if (try r.next()) |at| {
        tell(at);
        return error.OtherWords;
    };
}

const ring = "mlxserve_ring(y_fence_ring, y_fence_ring_value, threadgroups_per_grid.y);";
/// The last group to begin, not to end, writes the value.
const rung_first = "if (thread_index_in_threadgroup == 0) " ++ ring ++ "\n" ++ l.edited(rowqmv.RING_SOURCE, ring, "");
/// The values stay in the GPU's caches.
const cached = l.edited(fence_inside.HEADER, "*(volatile coherent(system) device uint*)y = ", "*(volatile device uint*)y = ");

fn fault(name: [:0]const u8, body: [:0]const u8, header: [:0]const u8) !void {
    var r: Rig = undefined;
    try r.open(false);
    defer r.close();
    // The kit's kernel is built at its first launch.
    try t.expectEqual(null, try r.next());
    const ins = [_][*:0]const u8{ "x", "w", "scales", "biases" };
    const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(&[_][*:0]const u8{"y"}, 1);
    defer _ = mlx.mlx_vector_string_free(ov);
    const bad = mlx.mlx_fast_metal_kernel_new(name, iv, ov, body, header, true, false);
    if (bad.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(bad);
    const most = 200;
    {
        const good = rowqmv.ring_kernel;
        rowqmv.ring_kernel = bad;
        defer rowqmv.ring_kernel = good;
        const n = for (0..most) |n| {
            if (try r.next() != null) break n + 1;
        } else return error.FaultNotSeen;
        std.debug.print("rings: {s} seen in chain {d}\n", .{ name, n });
    }
    for (0..sets) |_| if (try r.next()) |at| {
        tell(at);
        return error.OtherWords;
    };
}

test "hy41_tp gpu one row: a value rung before it is written shows" {
    try fault("hy41tp_ring_first", rung_first, fence_inside.HEADER ++ rowqmv.HEADER);
}

test "hy41_tp gpu one row: values that go out through the caches show" {
    try fault("hy41tp_ring_cached", rowqmv.RING_SOURCE, cached ++ rowqmv.HEADER);
}

/// The kit's product without a ring, for `rowqmv.ring_kernel`: MLX's launches run behind it.
pub fn withoutRing() !mlx.mlx_fast_metal_kernel {
    return rowqmv.newKernel("hy41tp_no_ring", &.{ "x", "w", "scales", "biases" }, &.{"y"}, rowqmv.QMV_SOURCE);
}

fn seconds() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @intCast(ts.sec);
}

test "hy41_tp gpu one row, inside: soak, off unless HY41TP_SOAK_S names its seconds, an hour at most" {
    const time = try soakSeconds() orelse return;
    var r: Rig = undefined;
    try r.open(false);
    defer r.close();
    try soak(&r, time, 2 * hops, tell);
}

pub fn soakSeconds() !?i64 {
    const text = std.c.getenv("HY41TP_SOAK_S") orelse return null;
    return @min(std.fmt.parseInt(i64, std.mem.span(text), 10) catch return error.BadSoakSeconds, 3600);
}

/// `r`'s chains of `sums` sums for `time` seconds, a try each; `tells` prints where one has other words.
pub fn soak(r: anytype, time: i64, sums: usize, tells: *const fn (usize) void) !void {
    const start = seconds();
    var ran: usize = 0;
    var wrong: usize = 0;
    while (seconds() - start < time) : (ran += 1) if (try r.next()) |at| {
        wrong += 1;
        if (wrong <= 10) tells(at);
    };
    std.debug.print("SOAK {d} s: {d} sums crossed inside the kernels, {d} chains of {d} wrong\n", .{ seconds() - start, ran * sums, wrong, ran });
    if (wrong > 0) return error.OtherWords;
    if (ran == 0) return error.NothingRan;
}
