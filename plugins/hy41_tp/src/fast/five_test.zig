//! `five.zig`: the errors of the query and of the cache's row against a float64 result, beside those of the launches it takes the place of.
//! `operations` are its steps without the kernels, for tests of whole steps on any machine.

const std = @import("std");
const kit = @import("mlx_serve");
const attn = @import("attn.zig");
const five = @import("five.zig");
const hc = @import("hc.zig");
const l = @import("launch.zig");
const streams = @import("../streams.zig");
const tk = @import("testkit.zig");
const attention = @import("../attention.zig");

const Array = l.Array;
const Graph = l.Graph;
const ops = kit.mlx_ops;
const t = std.testing;

/// `five.kernels` in MLX's operations, for matrices of any type.
pub const operations: five.Steps = .{ .enter = &Ops.enter, .query = &Ops.query, .cacheRow = &Ops.cacheRow };
/// The layers that began with `operations`.
pub var entered: usize = 0;

/// In place of `five.Steps.enter`: every layer makes its products behind its input, as those of more rows do.
pub fn declines(_: *Graph, _: *const five.Call) !?five.First {
    return null;
}

const Ops = struct {
    fn times(g: *Graph, w: l.Packed, x: Array) !Array {
        if (w.scales.ctx == null) return g.matmul(x, try g.transpose(w.w, &.{ 1, 0 }));
        const inputs = l.Packed.group * ops.shape(w.scales)[1];
        return g.qmm(x, w.w, w.scales, w.biases, l.Packed.group, @divExact(32 * ops.shape(w.w)[1], inputs));
    }

    fn inverse(g: *Graph, x: Array, least: f32) !Array {
        return g.rsqrt(try g.addScalar(try g.mean(try g.square(x), 1, true), least));
    }

    fn enter(g: *Graph, c: *const five.Call) !?five.First {
        entered += 1;
        const d = ops.shape(c.x.h)[2];
        const a = try streams.enter(g, c.x, c.site, c.eps);
        const h = try g.reshape(c.x.h, &.{ hc.mult, d });
        const y = try g.astype(c.x.y, .float32);
        const last = try g.mul(try g.mul(y, c.x.norm), c.site.norm);
        const rows = try g.concat(&.{ try g.mul(h, c.site.norm), last }, 0);
        const p = try g.sliceAxis(a.gates, 1, 0, hc.mult);
        const by = try g.sliceAxis(c.x.gates, 1, hc.mult, 2 * hc.mult);
        const yinv = try inverse(g, y, c.eps.norm);
        const xinv = try inverse(g, try g.matmul(p, try g.reshape(a.h, &.{ hc.mult, d })), c.eps.norm);
        const share = try g.mul(yinv, try g.sum(try g.mul(p, by), 1, true));
        return .{ .a = a, .q = try times(g, c.q_a, rows), .kv = try times(g, c.kv_a, rows), .coeff = try g.reshape(try g.concat(&.{ p, share, xinv, yinv, try g.zeros(&.{ 1, 1 }, .float32) }, 1), &.{8}) };
    }

    fn joined(g: *Graph, f: *const five.First, pieces: Array) !Array {
        const by = try g.reshape(try g.sliceAxis(f.coeff, 0, 0, 5), &.{ 1, 5 });
        return g.mul(try g.matmul(by, pieces), try g.sliceAxis(f.coeff, 0, 5, 6));
    }

    fn query(g: *Graph, c: *const five.Call, f: *const five.First) !Array {
        const low = try g.rmsNorm(try joined(g, f, f.q), try g.astype(c.q_norm, .float32), c.eps.norm);
        return g.astype(try times(g, c.q_b, low), ops.dtype(c.x.y));
    }

    fn cacheRow(g: *Graph, c: *const five.Call, f: *const five.First) !Array {
        return attention.rowsOf(g, try g.astype(try joined(g, f, f.kv), ops.dtype(c.x.y)), c.kv_norm, c.angles, c.eps.norm, false);
    }
};

const width = 3072;
const rank = 1024;
const eps: hc.Eps = .{ .norm = 1e-5, .hc = 1e-6, .magnitude = 1.7 };

test "hy41_tp five: a layer it does not serve is declined by name" {
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const site: hc.Site = .{ .mixes = try g.zeros(&.{ 8, 4 * width }, .float32), .scale = try g.zeros(&.{2}, .float32), .base = try g.zeros(&.{8}, .float32), .norm = try g.zeros(&.{width}, .float32) };
    const good: five.Call = .{
        .x = try hc.settled(&g, try g.zeros(&.{ 1, 4, width }, .float32)),
        .site = &site,
        .q_a = try tk.blank(&g, &.{rank}, width, 8),
        .q_norm = try g.zeros(&.{rank}, .bfloat16),
        .q_b = try tk.blank(&g, &.{4096}, rank, 8),
        .kv_a = try tk.blank(&g, &.{attn.row_width}, width, 8),
        .kv_norm = try g.zeros(&.{attn.latent}, .float32),
        .angles = try g.zeros(&.{ 1, attn.rotary }, .float32),
        .eps = eps,
    };
    const why = five.refusal(g.s, &good);
    try t.expect(why == null or why == .no_gpu or why == .no_matrix_unit);
    if (why != null) try t.expect(try five.kernels.enter(&g, &good) == null);
    var c = good;
    c.x = try hc.settled(&g, try g.zeros(&.{ 2, 4, width }, .float32));
    try t.expectEqual(.rows, five.refusal(g.s, &c));
    c = good;
    c.x.y = try g.astype(good.x.y, .float32);
    try t.expectEqual(.streams, five.refusal(g.s, &c));
    // The model's head has no sublayer behind it, a pack of floats no codes.
    c = good;
    const head: hc.Site = .{ .mixes = try g.zeros(&.{ 4, 4 * width }, .float32), .scale = try g.zeros(&.{1}, .float32), .base = try g.zeros(&.{4}, .float32), .norm = site.norm };
    c.site = &head;
    try t.expectEqual(.formats, five.refusal(g.s, &c));
    inline for (.{ "q_a", "q_b", "kv_a" }) |name| {
        c = good;
        @field(c, name).scales = .{};
        try t.expectEqual(.formats, five.refusal(g.s, &c));
    }
    c = good;
    c.q_norm = try g.astype(good.q_norm, .float32);
    try t.expectEqual(.formats, five.refusal(g.s, &c));
    c = good;
    c.angles = try g.zeros(&.{ 2, attn.rotary }, .float32);
    try t.expectEqual(.formats, five.refusal(g.s, &c));
}

/// One layer's beginning in numbers of the host.
pub const Case = struct {
    host: tk.Host,
    h: []f32,
    gates: []f32,
    y: []f32,
    y_norm: []f32,
    x_norm: []f32,
    mixes: []f32,
    scale: []f32,
    base: []f32,
    q_a: tk.Matrix,
    q_norm: []f32,
    q_b: tk.Matrix,
    kv_a: tk.Matrix,
    kv_norm: []f32,
    angles: []f32,

    pub fn init(seed: u64, heads: usize) !Case {
        var c: Case = undefined;
        c.host = .init(seed);
        const r = &c.host;
        c.mixes = try r.normal(8 * 4 * width, 0.003);
        c.y_norm = try around(r, width);
        c.x_norm = try around(r, width);
        c.q_a = try r.matrix(rank, width, 8, 0.02);
        c.q_norm = try around(r, rank);
        c.q_b = try r.matrix(heads * attn.value, rank, 8, 0.02);
        c.kv_a = try r.matrix(attn.row_width, width, 8, 0.02);
        c.kv_norm = try around(r, attn.latent);
        return c;
    }

    /// Numbers near 1, as a norm's weights are.
    fn around(r: *tk.Host, n: usize) ![]f32 {
        const x = try r.normal(n, 0.2);
        for (x) |*v| v.* = tk.bf16(1 + v.*);
        return x;
    }

    /// A row. `cancels`: the streams with `y` added are 100 times as large as their gated sum, in pairs that undo each other.
    pub fn row(c: *Case, cancels: bool) !void {
        const r = &c.host;
        c.scale = try r.normal(2, 1);
        c.base = try r.normal(8, 0.5);
        c.h = try r.normal(4 * width, 1);
        c.y = try r.normal(width, 1.5);
        c.gates = try r.normal(8, 0.3);
        for (c.gates, 0..) |*v, i| v.* += if (i < 4) 4 else 1;
        c.angles = try r.angles(1);
        if (!cancels) return;
        // Equal gates, so that the pairs meet in the sum.
        c.scale[0] = 0;
        @memset(c.base[0..4], c.base[0]);
        var sum: f64 = 0;
        for (c.y) |v| sum += @as(f64, v) * v;
        const inv = 1 / @sqrt(sum / width + eps.norm);
        const small = try r.normal(4 * width, 1.4);
        for (0..4) |i| for (0..width) |d| {
            const large = 100 * @as(f64, c.h[(i & 2) * width + d]);
            const whole = if (i & 1 == 0) large else small[i * width + d] - large;
            small[i * width + d] = @floatCast(whole - @as(f64, c.gates[4 + i]) * c.y_norm[d] * c.y[d] * inv);
        };
        c.h = small;
    }

    pub fn call(c: *const Case, g: *Graph, site: *hc.Site) !five.Call {
        site.* = .{ .mixes = try g.fromSlice(f32, c.mixes, &.{ 8, 4 * width }), .scale = try g.fromSlice(f32, c.scale, &.{2}), .base = try g.fromSlice(f32, c.base, &.{8}), .norm = try g.fromSlice(f32, c.x_norm, &.{width}) };
        return .{
            .x = .{ .h = try g.fromSlice(f32, c.h, &.{ 1, 4, width }), .gates = try g.fromSlice(f32, c.gates, &.{ 1, 8 }), .y = try tk.bf16Array(g, c.y, &.{ 1, width }), .norm = try g.fromSlice(f32, c.y_norm, &.{width}) },
            .site = site,
            .q_a = try c.q_a.arrays(g, &.{rank}),
            .q_norm = try tk.bf16Array(g, c.q_norm, &.{rank}),
            .q_b = try c.q_b.arrays(g, &.{@intCast(c.q_b.n)}),
            .kv_a = try c.kv_a.arrays(g, &.{attn.row_width}),
            .kv_norm = try g.fromSlice(f32, c.kv_norm, &.{attn.latent}),
            .angles = try g.fromSlice(f32, c.angles, &.{ 1, attn.rotary }),
            .eps = eps,
        };
    }

    const Want = struct { q: []f64, kv: [attn.row_width]f64 };

    fn inverse(v: []const f64) f64 {
        var sum: f64 = 0;
        for (v) |x| sum += x * x;
        return 1 / @sqrt(sum / @as(f64, @floatFromInt(v.len)) + eps.norm);
    }

    fn want(c: *Case) !Want {
        const y = try c.host.alloc(f64, width);
        for (y, c.y) |*o, v| o.* = v;
        const yinv = inverse(y);
        const h = try c.host.alloc(f64, 4 * width);
        for (h, c.h, 0..) |*o, v, i| o.* = v + @as(f64, c.gates[4 + i / width]) * c.y_norm[i % width] * y[i % width] * yinv;
        const all = inverse(h);
        const x = try c.host.alloc(f64, width);
        @memset(x, 0);
        for (0..4) |i| {
            var sum: f64 = 0;
            for (h, c.mixes[4 * width * i ..][0 .. 4 * width]) |a, b| sum += a * b;
            const p = 1 / (1 + @exp(-(sum * all * c.scale[0] + c.base[i]))) + eps.hc;
            for (x, h[i * width ..][0..width]) |*o, v| o.* += p * v;
        }
        const xinv = inverse(x);
        for (x, c.x_norm) |*o, w| o.* *= w * xinv;
        var out: Want = .{ .q = try c.host.alloc(f64, c.q_b.n), .kv = undefined };
        const q_low = try c.host.alloc(f64, rank);
        for (q_low, 0..) |*o, i| o.* = c.q_a.dot(i, x);
        const qinv = inverse(q_low);
        for (q_low, c.q_norm) |*o, w| o.* *= w * qinv;
        for (out.q, 0..) |*o, i| o.* = c.q_b.dot(i, q_low);
        var kv: [attn.row_width]f64 = undefined;
        for (&kv, 0..) |*o, i| o.* = c.kv_a.dot(i, x);
        const kinv = inverse(kv[0..attn.latent]);
        for (out.kv[0..attn.latent], kv[0..attn.latent], c.kv_norm) |*o, v, w| o.* = v * w * kinv;
        for (0..attn.rotary / 2) |p| {
            const a, const b = kv[attn.latent + 2 * p ..][0..2].*;
            const cos: f64, const sin: f64 = .{ c.angles[p], c.angles[attn.rotary / 2 + p] };
            out.kv[attn.latent + 2 * p] = a * cos - b * sin;
            out.kv[attn.latent + 2 * p + 1] = b * cos + a * sin;
        }
        return out;
    }
};

/// The words of a query and a cache row, and how far they are from float64's.
const Got = struct {
    q: []const u16,
    kv: []const u16,

    fn ofSum(g: *Graph, c: *const five.Call) !Got {
        const x = ((try hc.enter(g, c.x, c.site, c.eps)) orelse return error.Declined).x;
        return .{
            .q = try tk.words(g, (try attn.normedProduct(g, try c.q_a.times(g, x, 8), c.q_norm, c.q_b, c.eps.norm)) orelse return error.Declined),
            .kv = try tk.words(g, (try attn.kvRows(g, try c.kv_a.times(g, x, 8), c.kv_norm, c.angles, c.eps.norm, false)) orelse return error.Declined),
        };
    }

    fn by(g: *Graph, steps: five.Steps, c: *const five.Call) !Got {
        const first = (try steps.enter(g, c)) orelse return error.Declined;
        return of(g, steps, c, &first);
    }

    fn of(g: *Graph, steps: five.Steps, c: *const five.Call, first: *const five.First) !Got {
        return .{ .q = try tk.words(g, try steps.query(g, c, first)), .kv = try tk.words(g, try steps.cacheRow(g, c, first)) };
    }

    fn far(x: Got, w: *const Case.Want) [2]f64 {
        return .{ tk.distance(x.q, w.q), tk.distance(x.kv, &w.kv) };
    }
};

test "hy41_tp five: in MLX's operations the five rows are as near to float64 as a product of their sum" {
    var c = try Case.init(3, 16);
    defer c.host.deinit();
    for ([_]bool{ false, true }) |cancels| {
        try c.row(cancels);
        const w = try c.want();
        // On the CPU everywhere: no kernel of the plugin takes part.
        kit.mlx.installErrorHandler();
        var g = Graph.init(t.allocator, kit.mlx.mlx_default_cpu_stream_new());
        defer g.deinit();
        var site: hc.Site = undefined;
        const call = try c.call(&g, &site);
        const got = (try Got.by(&g, operations, &call)).far(&w);
        errdefer std.debug.print("cancels {}: {any}\n", .{ cancels, got });
        for (got) |e| try t.expect(e < 0.003);
        // The faults: one scalar wrong; the row of `y` missing; the streams that already hold `y`.
        const first = (try operations.enter(&g, &call)).?;
        var bad = first;
        bad.coeff = try g.mul(first.coeff, try g.fromSlice(f32, &.{ 1, 1.1, 1, 1, 1, 1, 1, 1 }, &.{8}));
        for ((try Got.of(&g, operations, &call, &bad)).far(&w)) |e| try t.expect(e > 0.02);
        bad.coeff = try g.mul(first.coeff, try g.fromSlice(f32, &.{ 1, 1, 1, 1, 0, 1, 1, 1 }, &.{8}));
        for ((try Got.of(&g, operations, &call, &bad)).far(&w)) |e| try t.expect(e > 0.02);
        var old = call;
        old.x.h = first.a.h;
        const twice = (try operations.enter(&g, &old)).?;
        bad = first;
        bad.q = twice.q;
        bad.kv = twice.kv;
        for ((try Got.of(&g, operations, &call, &bad)).far(&w)) |e| try t.expect(e > 0.02);
    }
}

test "hy41_tp gpu five: the query and the cache row from five rows are no further from float64 than from their sum, and planted faults are" {
    try tk.needNax();
    for ([_]usize{ 16, 32 }) |heads| {
        var c = try Case.init(40 + heads, heads);
        defer c.host.deinit();
        for (0..6) |round| {
            const cancels = round % 2 == 1;
            try c.row(cancels);
            const w = try c.want();
            var g = Graph.init(t.allocator, tk.stream());
            defer g.deinit();
            var site: hc.Site = undefined;
            const call = try c.call(&g, &site);
            const sum = (try Got.ofSum(&g, &call)).far(&w);
            const first = (try five.kernels.enter(&g, &call)) orelse return error.Declined;
            const words = try Got.of(&g, five.kernels, &call, &first);
            const new = words.far(&w);
            // The query by 256 threads a group against the text of 64: the same words, and others with one of the norm's sums or a piece left out.
            const held_wide = five.query_wide_kernel;
            inline for (.{ .{ "lane < N / 128 ? sums", "lane < N / 128 - 1 ? sums" }, .{ "i < 5; ++i) mine", "i < 4; ++i) mine" } }) |f| {
                five.query_wide_kernel = try c.host.faulty(&held_wide, f[0], f[1]);
                defer five.query_wide_kernel = held_wide;
                try t.expect(!std.mem.eql(u16, words.q, (try Got.of(&g, five.kernels, &call, &first)).q));
            }
            five.query_wide_kernel.handle = null;
            try t.expectEqual(1, try five.makeRow(&g, call.q_norm, call.q_b));
            try t.expect(five.query_wide_kernel.handle != null);
            // From here on the text of 64, into which the faults below go.
            five.query_wide_ready = false;
            defer five.query_wide_ready = true;
            try t.expectEqualSlices(u16, words.q, (try Got.of(&g, five.kernels, &call, &first)).q);
            errdefer std.debug.print("{d} heads, round {d}: sum {any}, five rows {any}\n", .{ heads, round, sum, new });
            for (sum, new) |a, b| try t.expect(b <= a);
            // The faults: a wrong scalar, another made of the wrong gates, no row of `y`.
            inline for (.{ .{ "hc", "coeff[4] = gy * yinv", "coeff[4] = gy" }, .{ "hc", "p[i], gates_in[row * 8 + HC + i], gy)", "p[i], gates_in[row * 8 + i], gy)" }, .{ "join", "i < 5", "i < 4" } }) |f| {
                const kernels = if (comptime std.mem.eql(u8, f[0], "hc")) .{&hc.row_five_kernel} else .{ &five.query_kernel, &five.cache_kernel };
                var held: [kernels.len]l.Kernel = undefined;
                inline for (kernels, &held) |k, *o| {
                    o.* = k.*;
                    k.* = try c.host.faulty(o, f[1], f[2]);
                }
                defer inline for (kernels, held) |k, o| {
                    k.* = o;
                };
                const bad = (try Got.by(&g, five.kernels, &call)).far(&w);
                errdefer std.debug.print("the fault {s}: {any}\n", .{ f[2], bad });
                for (sum, bad) |a, b| try t.expect(b > 3 * a);
            }
            // An old stream's fault the other way round: the products read the streams that already hold `y`.
            var late = call.x;
            late.h = first.a.h;
            var bad = first;
            bad.q = try five.product(&g, late, site.norm, call.q_a, five.cut);
            bad.kv = try five.product(&g, late, site.norm, call.kv_a, five.cut);
            for (sum, (try Got.of(&g, five.kernels, &call, &bad)).far(&w)) |a, b| try t.expect(b > 3 * a);
        }
    }
}

fn floats(g: *Graph, x: Array) ![]const u32 {
    const c = try g.contiguous(x);
    try ops.eval(c);
    return @ptrCast((kit.mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..kit.mlx.mlx_array_size(c)]);
}

test "hy41_tp gpu five: the launch that also gives the numbers makes the same input, gates and streams" {
    try tk.needNax();
    var c = try Case.init(9, 16);
    defer c.host.deinit();
    for ([_]bool{ false, true }) |cancels| {
        try c.row(cancels);
        var g = Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var site: hc.Site = undefined;
        const call = try c.call(&g, &site);
        const a = (try hc.enter(&g, call.x, &site, eps)) orelse return error.Declined;
        const b, const coeff = try hc.enterFive(&g, call.x, &site, eps);
        try t.expectEqualSlices(u16, try tk.words(&g, a.x), try tk.words(&g, b.x));
        try t.expectEqualSlices(u32, try floats(&g, a.gates), try floats(&g, b.gates));
        try t.expectEqualSlices(u32, try floats(&g, a.h), try floats(&g, b.h));
        try t.expectEqualSlices(u32, (try floats(&g, a.gates))[0..4], (try floats(&g, coeff))[0..4]);
    }
}

test "hy41_tp gpu five: the products of the five rows have the same words however they are cut" {
    try tk.needNax();
    var c = try Case.init(21, 16);
    defer c.host.deinit();
    try c.row(false);
    var g = Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var site: hc.Site = undefined;
    const call = try c.call(&g, &site);
    for ([_]l.Packed{ call.q_a, call.kv_a }) |w| {
        const want = try floats(&g, try five.product(&g, call.x, site.norm, w, five.cut));
        for ([_]c_int{ 1, 2, 4, 8 }) |outputs| for ([_]c_int{ 1, 2, 4, 8 }) |simdgroups| {
            errdefer std.debug.print("{d} outputs, {d} simdgroups\n", .{ outputs, simdgroups });
            try t.expectEqualSlices(u32, want, try floats(&g, try five.product(&g, call.x, site.norm, w, .{ .outputs = outputs, .simdgroups = simdgroups })));
        };
    }
}
