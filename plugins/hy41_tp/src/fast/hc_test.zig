//! `enter` and `settle` at the release's width against a float64 result from the same numbers.

const std = @import("std");
const kit = @import("mlx_serve");
const hc = @import("hc.zig");
const forms = @import("../forms.zig");
const l = @import("launch.zig");
const tk = @import("testkit.zig");

const t = std.testing;
const width = 3072;
const all = hc.mult * width;
const eps: hc.Eps = .{ .norm = 1e-5, .hc = 1e-3, .magnitude = 1.7 };

test "hy41_tp streams: a call it does not serve is declined by name" {
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const good = try hc.settled(&g, try g.zeros(&.{ 5, 4, width }, .float32));
    const site: hc.Site = .{ .mixes = try g.zeros(&.{ 8, all }, .float32), .scale = try g.zeros(&.{2}, .float32), .base = try g.zeros(&.{8}, .float32), .norm = try g.zeros(&.{width}, .float32) };
    const head: hc.Site = .{ .mixes = try g.zeros(&.{ 4, all }, .float32), .scale = try g.zeros(&.{1}, .float32), .base = try g.zeros(&.{4}, .float32), .norm = site.norm };
    for ([_]*const hc.Site{ &site, &head }) |s| {
        const reason = hc.refusal(g.s, good, s);
        try t.expect(reason == null or reason == .no_gpu);
    }
    var x = good;
    x.y = try g.astype(good.y, .float32);
    try t.expectEqual(.formats, hc.refusal(g.s, x, &site));
    x = good;
    x.gates = try g.zeros(&.{ 5, 4 }, .float32);
    try t.expectEqual(.formats, hc.refusal(g.s, x, &site));
    var other = site;
    other.scale = head.scale;
    try t.expectEqual(.formats, hc.refusal(g.s, good, &other));
    try t.expectEqual(.width, hc.refusal(g.s, try hc.settled(&g, try g.zeros(&.{ 5, 4, 1536 }, .float32)), &site));
}

fn sigmoid(v: f64) f64 {
    return 1 / (1 + @exp(-v));
}

const Case = struct {
    host: tk.Host,
    rows: usize,
    mix: usize,
    h: []f32,
    gates: []f32,
    y: []f32,
    y_norm: []f32,
    mixes: []f32,
    scale: []f32,
    base: []f32,
    x_norm: []f32,

    fn init(rows: usize, mix: usize) !Case {
        var c: Case = undefined;
        c.host = .init(rows * 10 + mix);
        c.rows = rows;
        c.mix = mix;
        c.h = try c.host.normal(rows * all, 2);
        c.gates = try c.host.normal(rows * 8, 0.5);
        c.y = try c.host.normal(rows * width, 3);
        c.y_norm = try c.host.normal(width, 1);
        c.mixes = try c.host.normal(mix * all, 0.02);
        c.scale = try c.host.normal(mix / 4, 1);
        c.base = try c.host.normal(mix, 0.5);
        c.x_norm = try c.host.normal(width, 1);
        return c;
    }

    fn streams(c: *const Case, g: *l.Graph) !hc.Streams {
        const r: c_int = @intCast(c.rows);
        return .{ .h = try g.fromSlice(f32, c.h, &.{ r, 4, width }), .gates = try g.fromSlice(f32, c.gates, &.{ r, 8 }), .y = try tk.bf16Array(g, c.y, &.{ r, width }), .norm = try g.fromSlice(f32, c.y_norm, &.{width}) };
    }

    fn site(c: *const Case, g: *l.Graph) !hc.Site {
        const m: c_int = @intCast(c.mix);
        return .{ .mixes = try g.fromSlice(f32, c.mixes, &.{ m, all }), .scale = try g.fromSlice(f32, c.scale, &.{@divExact(m, 4)}), .base = try g.fromSlice(f32, c.base, &.{m}), .norm = try g.fromSlice(f32, c.x_norm, &.{width}) };
    }

    const Want = struct { h: [all]f64, gates: [8]f64, x: [width]f64 };

    fn inverse(v: []const f64) f64 {
        var sum: f64 = 0;
        for (v) |x| sum += x * x;
        return 1 / @sqrt(sum / @as(f64, @floatFromInt(v.len)) + eps.norm);
    }

    fn want(c: *const Case, r: usize, out: *Want) void {
        for (&out.x, c.y[r * width ..][0..width]) |*o, v| o.* = v;
        const y = inverse(&out.x);
        for (&out.h, 0..) |*o, i| o.* = c.h[r * all + i] + c.gates[r * 8 + 4 + i / width] * @as(f64, c.y_norm[i % width]) * c.y[r * width + i % width] * y;
        const scale = inverse(&out.h);
        out.gates = @splat(0);
        for (out.gates[0..c.mix], 0..) |*o, m| {
            var sum: f64 = 0;
            for (out.h, c.mixes[m * all ..][0..all]) |a, b| sum += a * b;
            o.* = sigmoid(sum * scale * c.scale[m / 4] + c.base[m]) * @as(f64, if (m < 4) 1 else eps.magnitude) + eps.hc;
        }
        for (&out.x, 0..) |*o, d| {
            o.* = 0;
            for (0..4) |i| o.* += out.gates[i] * out.h[i * width + d];
        }
        const x = inverse(&out.x);
        for (&out.x, c.x_norm) |*o, w| o.* *= x * w;
    }
};

fn floats(g: *l.Graph, x: l.Array) ![]const f32 {
    const c = try g.contiguous(x);
    try kit.mlx_ops.eval(c);
    return (kit.mlx.mlx_array_data_float32(c) orelse return error.NoData)[0..kit.mlx.mlx_array_size(c)];
}

/// The first, the middle and the last row of what `enter` made, against `want`.
fn check(c: *const Case, g: *l.Graph, got: hc.Entered) !void {
    const words = try tk.words(g, got.x);
    const gates = try floats(g, got.gates);
    const h = try floats(g, got.h);
    for ([_]usize{ 0, c.rows / 2, c.rows - 1 }) |r| {
        var w: Case.Want = undefined;
        c.want(r, &w);
        try t.expect(tk.distance(words[r * width ..][0..width], &w.x) < 0.003);
        for (gates[r * 8 ..][0..8], w.gates) |a, b| try t.expectApproxEqAbs(b, a, 1e-5);
        for (h[r * all ..][0..all], w.h) |a, v| try t.expectApproxEqAbs(v, a, 1e-5);
    }
}

test "hy41_tp gpu streams: mixes and sums in two launches, in 4, 8 and 16 slices and at the head" {
    try tk.needNax();
    for ([_]struct { usize, usize, c_int }{ .{ 1, 8, 8 }, .{ 17, 8, 4 }, .{ 17, 8, 16 }, .{ 128, 8, 8 }, .{ 20, 4, 8 } }) |s| {
        var c = try Case.init(s[0], s[1]);
        defer c.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        try check(&c, &g, try hc.enterBy(&g, try c.streams(&g), &(try c.site(&g)), eps, .{ .eight = s[2] }));
    }
}

test "hy41_tp gpu streams: enter norms, adds, mixes and norms again, at 1 to a prompt's 200 rows and at the head" {
    try tk.needNax();
    for ([_][2]usize{ .{ 1, 8 }, .{ 2, 8 }, .{ 16, 8 }, .{ 17, 8 }, .{ 128, 8 }, .{ 200, 8 }, .{ 1, 4 }, .{ 20, 4 } }) |s| {
        var c = try Case.init(s[0], s[1]);
        defer c.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const x = try c.streams(&g);
        const got = (try hc.enter(&g, x, &(try c.site(&g)), eps)) orelse return error.Declined;
        try check(&c, &g, got);
        const alone = try floats(&g, (try hc.settle(&g, x, eps)) orelse return error.Declined);
        for (try floats(&g, got.h), alone) |a, b| try t.expectApproxEqAbs(a, b, 1e-5);
    }
}

fn rowsOf(g: *l.Graph, x: hc.Streams, from: usize, to: usize) !hc.Streams {
    const a: c_int = @intCast(from);
    const b: c_int = @intCast(to);
    return .{ .h = try g.sliceAxis(x.h, 0, a, b), .gates = try g.sliceAxis(x.gates, 0, a, b), .y = try g.sliceAxis(x.y, 0, a, b), .norm = x.norm };
}

test "hy41_tp gpu streams: a row has the same words at every count up to 16, and at every count from 17 to 128" {
    try tk.needNax();
    for ([_][2]usize{ .{ 1, 16 }, .{ 17, 128 } }) |side| {
        const most = side[1];
        var c = try Case.init(most, 8);
        defer c.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const x = try c.streams(&g);
        const site = try c.site(&g);
        const whole = (try hc.enter(&g, x, &site, eps)) orelse return error.Declined;
        const words = try tk.words(&g, whole.x);
        const gates = try floats(&g, whole.gates);
        for (side[0]..most) |n| {
            var few = g.scope();
            defer few.deinit();
            // Beginning elsewhere each time, so a row moves through all places of its eight.
            const from = 5 * n % (most - n + 1);
            const got = (try hc.enter(&few, try rowsOf(&few, x, from, from + n), &site, eps)) orelse return error.Declined;
            errdefer std.debug.print("{d} rows from row {d}\n", .{ n, from });
            try t.expectEqualSlices(u16, words[from * width ..][0 .. n * width], try tk.words(&few, got.x));
            try t.expectEqualSlices(f32, gates[from * 8 ..][0 .. n * 8], try floats(&few, got.gates));
        }
    }
}

test "hy41_tp gpu streams: the unrolled mix gives the same words" {
    try tk.needNax();
    var c = try Case.init(256, 8);
    defer c.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try c.streams(&g);
    const site = try c.site(&g);
    for ([_]usize{ 17, 23, 28, 45, 64, 96, 97, 121, 128, 129, 144, 187, 256 }) |n| {
        var few = g.scope();
        defer few.deinit();
        var rows = try rowsOf(&few, x, 256 - n, 256);
        rows.large = true;
        var words: [2][]const u16 = undefined;
        var sums: [2][2][]const f32 = undefined;
        for (0..2) |k| {
            rows.large = k == 1;
            const got = (try hc.enter(&few, rows, &site, eps)) orelse return error.Declined;
            words[k] = try tk.words(&few, got.x);
            sums[k][0] = try floats(&few, got.gates);
            sums[k][1] = try floats(&few, got.h);
        }
        errdefer std.debug.print("{d} rows\n", .{n});
        try t.expectEqualSlices(u16, words[0], words[1]);
        for (0..2) |i| try t.expectEqualSlices(f32, sums[0][i], sums[1][i]);
    }
}

test "hy41_tp gpu streams: the unrolled mix gives a prompt the same words" {
    try tk.needNax();
    const most = 905;
    var c = try Case.init(most, 8);
    defer c.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try c.streams(&g);
    const site = try c.site(&g);
    for ([_]usize{ 384, 385, 500, most }) |n| {
        errdefer std.debug.print("{d} rows\n", .{n});
        var few = g.scope();
        defer few.deinit();
        const rows = try rowsOf(&few, x, most - n, most);
        const got = (try hc.enter(&few, rows, &site, eps)) orelse return error.Declined;
        const words = try tk.words(&few, got.x);
        const gates = try floats(&few, got.gates);
        const state = try floats(&few, got.h);
        // A shorter call with the prompt's four slices uses the ordinary mix.
        var at: usize = 0;
        while (at < n) : (at += 384) {
            const end = @min(n, at + 384);
            const want = try hc.enterBy(&few, try rowsOf(&few, rows, at, end), &site, eps, .{ .eight = 4 });
            try t.expectEqualSlices(u16, try tk.words(&few, want.x), words[at * width .. end * width]);
            try t.expectEqualSlices(f32, try floats(&few, want.gates), gates[at * 8 .. end * 8]);
            try t.expectEqualSlices(f32, try floats(&few, want.h), state[at * 4 * width .. end * 4 * width]);
        }
    }
}

test "hy41_tp gpu streams: a prompt's streams written over the old ones have the words of new ones, and only those that a launch made" {
    try tk.needNax();
    defer hc.in_place = true;
    const most = 1201;
    var c = try Case.init(most, 8);
    defer c.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try c.streams(&g);
    const site = try c.site(&g);
    for ([_]usize{ 384, 385, 905, most }) |n| {
        errdefer std.debug.print("{d} rows\n", .{n});
        var few = g.scope();
        defer few.deinit();
        const rows = try rowsOf(&few, x, most - n, most);
        const before = try floats(&few, rows.h);
        hc.in_place = false;
        const want = try chain(&few, rows, &site);
        hc.in_place = true;
        for (0..4) |_| {
            var one = few.scope();
            defer one.deinit();
            const was = hc.placed;
            const got = try chain(&one, rows, &site);
            for (&want, &got) |*a, *b| try t.expect(a.same(b));
            // The first one's streams are the caller's.
            try t.expectEqual(was + @as(usize, if (n > 384) 3 else 0), hc.placed);
        }
        try t.expectEqualSlices(f32, before, try floats(&few, rows.h));
    }
}

test "hy41_tp streams: written in place, the gates stand for the launch, as the streams are an older launch's array" {
    defer hc.in_place = true;
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    var e: hc.Entered = .{ .x = try g.zeros(&.{1}, .float32), .h = try g.zeros(&.{2}, .float32), .gates = try g.zeros(&.{3}, .float32) };
    for ([_][2]bool{ .{ false, false }, .{ false, true }, .{ true, false }, .{ true, true } }) |c| {
        hc.in_place = c[0];
        e.own = c[1];
        try t.expectEqual(if (c[0] and c[1]) e.gates.ctx else e.h.ctx, e.made().ctx);
    }
}

test "hy41_tp gpu streams: a row has the same words alone and among 16, over many launches" {
    try tk.needNax();
    var c = try Case.init(16, 8);
    defer c.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const x = try c.streams(&g);
    const site = try c.site(&g);
    const first = try tk.words(&g, ((try hc.enter(&g, x, &site, eps)) orelse return error.Declined).x);
    for (0..100) |i| {
        const alone = try tk.words(&g, ((try hc.enter(&g, try rowsOf(&g, x, i % 16, i % 16 + 1), &site, eps)) orelse return error.Declined).x);
        try t.expectEqualSlices(u16, alone, first[i % 16 * width ..][0..width]);
        const again = try tk.words(&g, ((try hc.enter(&g, x, &site, eps)) orelse return error.Declined).x);
        try t.expectEqualSlices(u16, first, again);
    }
}

/// Four launches of a prompt, each with the streams, the gates and, as its sublayer's output, the input of the one before: the words of the third and the
/// last, all handed over at once.
fn chain(g: *l.Graph, x: hc.Streams, site: *const hc.Site) ![2]Made {
    var now = x;
    var third: hc.Entered = undefined;
    for (0..4) |i| {
        const e = (try hc.enter(g, now, site, eps)) orelse return error.Declined;
        now = .{ .h = e.h, .gates = e.gates, .y = e.x, .norm = x.norm, .own = e.own };
        if (i == 2) third = e;
    }
    const last: hc.Entered = .{ .x = now.y, .gates = now.gates, .h = now.h };
    try kit.mlx_ops.asyncMany(&.{last.x});
    // The last launch may have written over the third's streams.
    return .{ .{ .x = try tk.words(g, third.x), .gates = @ptrCast(try floats(g, third.gates)), .h = &.{} }, try .of(g, last) };
}

/// The words of all that `enter` made of one row: the input, the gates, the streams.
const Made = struct {
    x: []const u16,
    gates: []const u32,
    h: []const u32,

    fn of(g: *l.Graph, e: hc.Entered) !Made {
        return .{ .x = try tk.words(g, e.x), .gates = @ptrCast(try floats(g, e.gates)), .h = @ptrCast(try floats(g, e.h)) };
    }

    fn same(a: *const Made, b: *const Made) bool {
        return std.mem.eql(u16, a.x, b.x) and std.mem.eql(u32, a.gates, b.gates) and std.mem.eql(u32, a.h, b.h);
    }
};

test "hy41_tp gpu streams: a row alone, whose streams are made twice, has the words of the text that reads them back, also at the head" {
    try tk.needNax();
    for ([_]usize{ 8, 4 }) |mix| {
        var c = try Case.init(1, mix);
        defer c.host.deinit();
        for (0..12) |round| {
            var g = l.Graph.init(t.allocator, tk.stream());
            defer g.deinit();
            c.h = try c.host.normal(all, ([_]f32{ 2, 0.01, 200 })[round % 3]);
            c.y = try c.host.normal(width, 3);
            // Streams with nothing left to add, as a forward begins them.
            const x = if (round == 11) try hc.settled(&g, try g.fromSlice(f32, c.h, &.{ 1, 4, width })) else try c.streams(&g);
            const site = try c.site(&g);
            errdefer std.debug.print("{d} mixes, round {d}\n", .{ mix, round });
            const back = back: {
                const held = hc.row_one_kernel;
                hc.row_one_kernel = hc.row_kernel;
                defer hc.row_one_kernel = held;
                break :back try Made.of(&g, (try hc.enter(&g, x, &site, eps)) orelse return error.Declined);
            };
            const made = try Made.of(&g, (try hc.enter(&g, x, &site, eps)) orelse return error.Declined);
            try t.expect(back.same(&made));
            // The faults: the old streams are gone when the last group reads them, as if both had one buffer; the last sublayer's row is not added.
            for ([_][2][]const u8{ .{ "(const device float4*)(stream_in + row * K)", "(const device float4*)(stream + row * K)" }, .{ "HC + i]), ny, prior", "HC + i]), 0.0f * ny, prior" } }) |f| {
                const held = hc.row_one_kernel;
                hc.row_one_kernel = try c.host.faulty(&held, f[0], f[1]);
                defer hc.row_one_kernel = held;
                const other = try Made.of(&g, (try hc.enter(&g, x, &site, eps)) orelse return error.Declined);
                try t.expectEqual(round == 11, back.same(&other));
            }
        }
    }
}

test "hy41_tp gpu streams: the new streams never lie in the old ones' buffer, though nothing else holds that" {
    try tk.needNax();
    var c = try Case.init(1, 8);
    defer c.host.deinit();
    var g = l.Graph.init(t.allocator, tk.stream());
    defer g.deinit();
    const site = try c.site(&g);
    const want = try Made.of(&g, (try hc.enter(&g, try c.streams(&g), &site, eps)) orelse return error.Declined);
    for (0..8) |round| {
        var old: ?[*]const f32 = null;
        const got: hc.Entered = made: {
            var own = g.scope();
            defer own.deinit();
            var x = try c.streams(&own);
            // A buffer that MLX's own kernels could take over: made by the GPU, and held by the launch alone once `own` is gone.
            x.h = try own.addScalar(x.h, 0);
            try kit.mlx_ops.eval(x.h);
            old = kit.mlx.mlx_array_data_float32(x.h);
            const e = (try hc.enter(&own, x, &site, eps)) orelse return error.Declined;
            break :made .{ .x = try g.keep(e.x), .h = try g.keep(e.h), .gates = try g.keep(e.gates) };
        };
        try kit.mlx_ops.eval(got.h);
        errdefer std.debug.print("round {d}\n", .{round});
        try t.expect(old != null and old != kit.mlx.mlx_array_data_float32(got.h));
        try t.expect(want.same(&(try Made.of(&g, got))));
    }
}

test "hy41_tp streams: small groups use pairs only for 17 through 40 rows" {
    for (1..385) |r| for (1..33) |u| {
        const on = u >= 2 and u <= 4 and r >= 17 and r <= 40;
        try t.expectEqual(on, hc.smallPairs(u, r));
        if (on) try t.expectEqualDeep(hc.Form{ .eight = 16 }, hc.Form.of(@intCast(r)));
    };
}

test "hy41_tp gpu streams: small groups keep every word of the eight-gate mix in pairs" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    for ([_]usize{ 16, 17, 20, 24, 27, 32, 40, 41 }) |rows| {
        var c = try Case.init(rows, 8);
        defer c.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        var x = try c.streams(&g);
        const site = try c.site(&g);
        forms.probe = .{};
        const original = (try hc.enter(&g, x, &site, eps)) orelse return error.Declined;
        try t.expectEqual(0, forms.probe.pairs);
        x.large = hc.smallPairs(4, rows);
        const got = (try hc.enter(&g, x, &site, eps)) orelse return error.Declined;
        try t.expectEqual(@as(usize, @intFromBool(rows >= 17 and rows <= 40)), forms.probe.pairs);
        try check(&c, &g, got);
        try t.expectEqualSlices(u16, try tk.words(&g, original.x), try tk.words(&g, got.x));
        for ([_][2]l.Array{ .{ original.gates, got.gates }, .{ original.h, got.h } }) |both| {
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(try floats(&g, both[0])), std.mem.sliceAsBytes(try floats(&g, both[1])));
        }
    }
}

test "hy41_tp reading: short prompt pairs use the existing sixteen and four slices" {
    for (1..2049) |r| {
        try t.expectEqual(r >= 128 and r <= 384, hc.promptPairs(r));
        if (hc.promptPairs(r)) try t.expectEqualDeep(hc.Form{ .eight = if (r == 128) 16 else 4 }, hc.Form.of(@intCast(r)));
    }
}

test "hy41_tp gpu reading: only eight gates at 128 to 384 use short pairs, on the same slices" {
    try tk.needNax();
    const saved = forms.probe;
    defer forms.probe = saved;
    for ([_]usize{ 4, 8 }) |mix| {
        var c = try Case.init(385, mix);
        defer c.host.deinit();
        var g = l.Graph.init(t.allocator, tk.stream());
        defer g.deinit();
        const x = try c.streams(&g);
        const site = try c.site(&g);
        for ([_]usize{ 127, 128, 129, 384, 385 }) |n| {
            var few = g.scope();
            defer few.deinit();
            var rows = try rowsOf(&few, x, 0, n);
            rows.large = hc.promptPairs(n);
            forms.probe = .{};
            const got = (try hc.enter(&few, rows, &site, eps)).?;
            const paired = mix == 8 and n >= 128 and n <= 384;
            try t.expectEqual(@as(usize, @intFromBool(paired)), forms.probe.pairs);
            c.rows = n;
            try check(&c, &few, got);
            if (!paired) continue;
            // A small group at the same width uses the ordinary mix.
            rows.large = false;
            const want = (try hc.enter(&few, rows, &site, eps)).?;
            try t.expectEqual(1, forms.probe.pairs);
            try t.expectEqualSlices(u16, try tk.words(&few, want.x), try tk.words(&few, got.x));
            try t.expectEqualSlices(f32, try floats(&few, want.gates), try floats(&few, got.gates));
            try t.expectEqualSlices(f32, try floats(&few, want.h), try floats(&few, got.h));
        }
    }
}
