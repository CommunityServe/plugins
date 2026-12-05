//! `hc.zig`'s kernels at Hy4's width (hidden 3072, 4 f32 streams) on the Metal device against the float64 reference's
//! hyper-connection (`reference.hcMix`, `hcApply`, `hcHead`, `rmsNorm`), and against the runner's composed MLX ops
//! (`model.hcMix`, `hcApply`, `hcHead`) for the exactness class: prompt rows (the op-chain mixes at 40 rows, the mixes
//! kernel at 600), one-launch rows 1..16 (direct, deferred, the head, `materialize`), normed outputs in f32 and bf16.
//! Each planted fault (`hc.Fault`: a wrong mix count, no hc_eps, a comb other than the identity) must move its output
//! past ten times the bar. Gaps are relative: max |got - want| / max |want|.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const reference = @import("reference.zig");
const model = @import("model.zig");
const hc = @import("hc.zig");
const gpu_tests = @import("gpu_tests.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const D: usize = 3072;
const H4: usize = config.hc_streams;
const K: usize = H4 * D;

/// f32 kernels against float64 (a 12288-term dot per mix): the kernels reach at most 1.1e-6 on an Apple M5 Max,
/// 128 GB; MLX's composed ops 3.2e-7.
const bar: f64 = 5e-6;
/// A bf16 normed output against float64: about one bf16 rounding of the largest element.
const bar_bf16: f64 = 5e-3;

const Weights = struct {
    ref: reference.Hc,
    gpu: model.Hc,
};

/// Seeded inputs for `rows` rows: the streams `[rows, 4, D]` (every third row 30x, to exercise the RMS scale), a
/// sublayer output `y` `[rows, D]`, pending post gates `p0` `[rows, 4]`, a site's and the head's weights, the input and
/// final norm weights. `small`: every gate's base near -9, so hc_eps is about 1% of pre and 0.4% of post.
const Fx = struct {
    rows: usize,
    streams: []f32,
    y: []f32,
    p0: []f32,
    site: Weights,
    head: Weights,
    nw: []f32,
    fnorm: []f32,
    g_streams: ops.Array,
    g_y: ops.Array,
    g_p0: ops.Array,
    g_nw: ops.Array,
    g_fnorm: ops.Array,

    fn init(a: std.mem.Allocator, g: *ops.Graph, rows: usize, small: bool, seed: u64) !Fx {
        var rng = std.Random.DefaultPrng.init(seed);
        const r = rng.random();
        const U = struct {
            fn fill(rr: std.Random, al: std.mem.Allocator, n: usize, center: f32, spread: f32) ![]f32 {
                const v = try al.alloc(f32, n);
                for (v) |*x| x.* = center + spread * (rr.float(f32) * 2 - 1);
                return v;
            }
            fn w(rr: std.Random, al: std.mem.Allocator, gg: *ops.Graph, mixes: usize, scales: usize, small_gates: bool) !Weights {
                const fn_ = try fill(rr, al, mixes * K, 0, 1.5 / @sqrt(@as(f32, @floatFromInt(K))));
                const base = try fill(rr, al, mixes, if (small_gates) -9 else 0, 0.5);
                const scale = try fill(rr, al, scales, 1, 0.3);
                const rows_a = try gg.fromSlice(f32, fn_, &.{ @intCast(mixes), @intCast(K) });
                return .{
                    .ref = .{ .fn_ = try widen(al, fn_), .base = try widen(al, base), .scale = try widen(al, scale) },
                    .gpu = .{
                        .fn_t = try gg.contiguous(try gg.transpose(rows_a, &.{ 1, 0 })),
                        .fn_rows = rows_a,
                        .base = try gg.fromSlice(f32, base, &.{@intCast(mixes)}),
                        .scale = try gg.fromSlice(f32, scale, &.{@intCast(scales)}),
                    },
                };
            }
        };
        const streams = try U.fill(r, a, rows * K, 0.2, 1);
        for (0..rows) |row| if (row % 3 == 0) for (streams[row * K ..][0..K]) |*x| {
            x.* *= 30;
        };
        const y = try U.fill(r, a, rows * D, 0, 1);
        const p0 = try U.fill(r, a, rows * H4, 1, 0.9);
        const site = try U.w(r, a, g, 2 * H4, 2, small);
        const head = try U.w(r, a, g, H4, 1, small);
        const nw = try U.fill(r, a, D, 1, 0.2);
        const fnorm = try U.fill(r, a, D, 1, 0.2);
        const ri: c_int = @intCast(rows);
        return .{
            .rows = rows,
            .streams = streams,
            .y = y,
            .p0 = p0,
            .site = site,
            .head = head,
            .nw = nw,
            .fnorm = fnorm,
            .g_streams = try g.fromSlice(f32, streams, &.{ 1, ri, H4, D }),
            .g_y = try g.fromSlice(f32, y, &.{ 1, ri, D }),
            .g_p0 = try g.fromSlice(f32, p0, &.{ 1, ri, H4 }),
            .g_nw = try g.fromSlice(f32, nw, &.{D}),
            .g_fnorm = try g.fromSlice(f32, fnorm, &.{D}),
        };
    }

    fn deferred(fx: *const Fx) hc.Deferred {
        return .{ .y = fx.g_y, .post = fx.g_p0, .h = fx.g_streams };
    }
};

fn widen(a: std.mem.Allocator, x: []const f32) ![]f64 {
    const o = try a.alloc(f64, x.len);
    for (o, x) |*d, v| d.* = v;
    return o;
}

/// The float64 hyper-connection of every row: the site's collapse `y` and gates, the stream after `expand` with the
/// fixture's `y`, the normed input; the pending expand `h = streams + p0 * y` and the site's and the head's normed
/// outputs on it.
const Want = struct {
    y: []f64,
    post: []f64,
    out: []f64,
    normed: []f64,
    head_y: []f64,
    h: []f64,
    normed2: []f64,
    post2: []f64,
    head_normed2: []f64,

    fn of(a: std.mem.Allocator, fx: *const Fx) !Want {
        var c = reference.proofConfig();
        c.hidden_size = D;
        const n = fx.rows;
        var w: Want = undefined;
        inline for (.{ "y", "normed", "head_y", "normed2", "head_normed2" }) |f| @field(w, f) = try a.alloc(f64, n * D);
        inline for (.{ "out", "h" }) |f| @field(w, f) = try a.alloc(f64, n * K);
        inline for (.{ "post", "post2" }) |f| @field(w, f) = try a.alloc(f64, n * H4);
        const nw = try widen(a, fx.nw);
        const fnorm = try widen(a, fx.fnorm);
        for (0..n) |r| {
            const s = try widen(a, fx.streams[r * K ..][0..K]);
            const y = try widen(a, fx.y[r * D ..][0..D]);
            const m = try reference.hcMix(a, &c, &fx.site.ref, s);
            @memcpy(w.y[r * D ..][0..D], m.y);
            @memcpy(w.post[r * H4 ..][0..H4], &m.post);
            @memcpy(w.normed[r * D ..][0..D], try reference.rmsNorm(a, m.y, nw, c.rms_norm_eps));
            @memcpy(w.head_y[r * D ..][0..D], try reference.hcHead(a, &c, &fx.head.ref, s));
            const out = try a.dupe(f64, s);
            reference.hcApply(out, m.post, y);
            @memcpy(w.out[r * K ..][0..K], out);
            var p0: [4]f64 = undefined;
            for (&p0, fx.p0[r * H4 ..][0..H4]) |*d, v| d.* = v;
            const h = try a.dupe(f64, s);
            reference.hcApply(h, p0, y);
            @memcpy(w.h[r * K ..][0..K], h);
            const m2 = try reference.hcMix(a, &c, &fx.site.ref, h);
            @memcpy(w.normed2[r * D ..][0..D], try reference.rmsNorm(a, m2.y, nw, c.rms_norm_eps));
            @memcpy(w.post2[r * H4 ..][0..H4], &m2.post);
            @memcpy(w.head_normed2[r * D ..][0..D], try reference.rmsNorm(a, try reference.hcHead(a, &c, &fx.head.ref, h), fnorm, c.rms_norm_eps));
        }
        return w;
    }
};

fn host(a: std.mem.Allocator, g: *ops.Graph, x: ops.Array) ![]f32 {
    const f = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(f);
    const d = mlx.mlx_array_data_float32(f) orelse return error.NoData;
    return a.dupe(f32, d[0..mlx.mlx_array_size(f)]);
}

fn gap(got: []const f32, want: []const f64) f64 {
    std.debug.assert(got.len == want.len);
    var m: f64 = 0;
    var top: f64 = 0;
    for (got, want) |u, v| {
        m = @max(m, @abs(@as(f64, u) - v));
        top = @max(top, @abs(v));
    }
    return m / top;
}

/// Fused against composed: the largest absolute difference relative to the largest value, and how many elements'
/// bits differ.
const Cmp = struct { rel: f64, differ: usize, n: usize };

fn cmp(x: []const f32, y: []const f32) Cmp {
    var m: f64 = 0;
    var top: f64 = 0;
    var n: usize = 0;
    for (x, y) |u, v| {
        m = @max(m, @abs(@as(f64, u) - v));
        top = @max(top, @abs(@as(f64, v)));
        n += @intFromBool(@as(u32, @bitCast(u)) != @as(u32, @bitCast(v)));
    }
    return .{ .rel = m / top, .differ = n, .n = x.len };
}

fn eps(c: *const config.Config) hc.Eps {
    return .{ .hc_rms = c.rms_norm_eps, .norm = c.rms_norm_eps, .hc = c.hc_eps, .magnitude = c.hc_magnitude };
}

fn cfg() config.Config {
    var c = reference.proofConfig();
    c.hidden_size = D;
    return c;
}

fn check(what: []const u8, g: f64, b: f64) !void {
    std.debug.print("hy4f gpu: hc {s}: {e} (bar {e})\n", .{ what, g, b });
    try testing.expect(g <= b);
}

/// A planted fault must move the output past ten times the bar.
fn red(what: []const u8, g: f64, b: f64) !void {
    std.debug.print("hy4f gpu: hc red {s}: {e} = {d:.0}x the bar\n", .{ what, g, g / b });
    try testing.expect(g > 10 * b);
}

fn report(what: []const u8, c: Cmp) void {
    std.debug.print("hy4f gpu: hc fused vs composed {s}: max |diff| / max {e}, {d} of {d} elements differ\n", .{ what, c.rel, c.differ, c.n });
}

const Prompt = struct { y: []f32, post: []f32, out: []f32, head_y: []f32 };

fn promptFused(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !Prompt {
    const e = eps(c);
    const cl = try hc.collapse(g, fx.g_streams, try hc.mixes(g, fx.g_streams, &fx.site.gpu, e, false), &fx.site.gpu, e, false);
    const out = try hc.expand(g, fx.g_streams, cl.post, fx.g_y);
    const hd = try hc.collapse(g, fx.g_streams, try hc.mixes(g, fx.g_streams, &fx.head.gpu, e, true), &fx.head.gpu, e, true);
    return .{ .y = try host(a, g, cl.y), .post = try host(a, g, cl.post), .out = try host(a, g, out), .head_y = try host(a, g, hd.y) };
}

fn promptComposed(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !Prompt {
    const m = try model.hcMix(c, g, &fx.site.gpu, fx.g_streams);
    const out = try model.hcApply(g, fx.g_streams, m.post, fx.g_y);
    const hd = try model.hcHead(c, g, &fx.head.gpu, fx.g_streams);
    return .{ .y = try host(a, g, m.y), .post = try host(a, g, m.post), .out = try host(a, g, out), .head_y = try host(a, g, hd) };
}

fn promptCase(rows: usize, min_rows: c_int, what: []const u8) !void {
    try gpu_tests.tf32Default("hc case");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const keep_min = hc.mixes_min_rows;
    hc.mixes_min_rows = min_rows;
    defer hc.mixes_min_rows = keep_min;
    defer hc.fault = .none;
    const c = cfg();
    const fx = try Fx.init(a, &g, rows, false, 11 + rows);
    const w = try Want.of(a, &fx);
    const f = try promptFused(a, &g, &fx, &c);
    const p = try promptComposed(a, &g, &fx, &c);
    var nb: [96]u8 = undefined;
    inline for (.{ .{ "collapse y", "y", "y" }, .{ "post", "post", "post" }, .{ "expanded stream", "out", "out" }, .{ "head collapse", "head_y", "head_y" } }) |q| {
        try check(try std.fmt.bufPrint(&nb, "{s} {s} vs float64", .{ what, q[0] }), gap(@field(f, q[1]), @field(w, q[2])), bar);
        std.debug.print("hy4f gpu: hc composed {s} {s} vs float64: {e}\n", .{ what, q[0], gap(@field(p, q[1]), @field(w, q[2])) });
        report(try std.fmt.bufPrint(&nb, "{s} {s}", .{ what, q[0] }), cmp(@field(f, q[1]), @field(p, q[1])));
    }
    // the planted faults
    hc.fault = .mix_count;
    try red(try std.fmt.bufPrint(&nb, "{s} mix count 6: post", .{what}), gap((try promptFused(a, &g, &fx, &c)).post, w.post), bar);
    hc.fault = .comb;
    try red(try std.fmt.bufPrint(&nb, "{s} uniform comb: expanded stream", .{what}), gap((try promptFused(a, &g, &fx, &c)).out, w.out), bar);
    hc.fault = .none;
    const fs = try Fx.init(a, &g, rows, true, 29 + rows);
    const ws = try Want.of(a, &fs);
    const fsg = try promptFused(a, &g, &fs, &c);
    try check(try std.fmt.bufPrint(&nb, "{s} small gates collapse y vs float64", .{what}), gap(fsg.y, ws.y), bar);
    try check(try std.fmt.bufPrint(&nb, "{s} small gates post vs float64", .{what}), gap(fsg.post, ws.post), bar);
    hc.fault = .no_eps;
    const fe = try promptFused(a, &g, &fs, &c);
    try red(try std.fmt.bufPrint(&nb, "{s} no hc_eps: collapse y", .{what}), gap(fe.y, ws.y), bar);
    try red(try std.fmt.bufPrint(&nb, "{s} no hc_eps: post", .{what}), gap(fe.post, ws.post), bar);
}

test "hy4f gpu: hc prompt rows (op-chain mixes at 40 rows, the mixes kernel at 600 and at 40) match float64" {
    if (gpu_tests.skip()) return error.SkipZigTest;
    try promptCase(40, 512, "40 rows, op-chain mixes:");
    try promptCase(40, 0, "40 rows, mixes kernel:");
    try promptCase(600, 512, "600 rows, mixes kernel:");
}

const One = struct { normed: []f32, post: []f32, normed16: []f32, h: []f32, normed2: []f32, post2: []f32, mat: []f32, head2: []f32 };

fn oneFused(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !One {
    const e = eps(c);
    const p = try hc.pre(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .float32, e, false);
    const p16 = try hc.pre(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .bfloat16, e, false);
    const pd = try hc.pre(g, null, fx.deferred(), &fx.site.gpu, fx.g_nw, .float32, e, false);
    const ph = try hc.pre(g, null, fx.deferred(), &fx.head.gpu, fx.g_fnorm, .float32, e, true);
    return .{
        .normed = try host(a, g, p.normed),
        .post = try host(a, g, p.post),
        .normed16 = try host(a, g, p16.normed),
        .h = try host(a, g, pd.h),
        .normed2 = try host(a, g, pd.normed),
        .post2 = try host(a, g, pd.post),
        .mat = try host(a, g, try hc.materialize(g, fx.deferred())),
        .head2 = try host(a, g, ph.normed),
    };
}

/// The runner's composed ops on the same inputs (`layer` and `slot`'s order: collapse, norm; the pending expand as
/// `hcApply`).
fn oneComposed(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !One {
    const m = try model.hcMix(c, g, &fx.site.gpu, fx.g_streams);
    const normed = try g.rmsNorm(m.y, fx.g_nw, c.rms_norm_eps);
    const h = try model.hcApply(g, fx.g_streams, fx.g_p0, fx.g_y);
    const m2 = try model.hcMix(c, g, &fx.site.gpu, h);
    const r: c_int = @intCast(fx.rows);
    const hd = try g.rmsNorm(try g.reshape(try model.hcHead(c, g, &fx.head.gpu, h), &.{ r, D }), fx.g_fnorm, c.rms_norm_eps);
    return .{
        .normed = try host(a, g, normed),
        .post = try host(a, g, m.post),
        .normed16 = try host(a, g, try g.astype(normed, .bfloat16)),
        .h = try host(a, g, h),
        .normed2 = try host(a, g, try g.rmsNorm(m2.y, fx.g_nw, c.rms_norm_eps)),
        .post2 = try host(a, g, m2.post),
        .mat = try host(a, g, h),
        .head2 = try host(a, g, hd),
    };
}

/// The one-launch outputs checked: (name, `One` field, `Want` field, bar).
const OneCheck = struct { []const u8, []const u8, []const u8, f64 };
const one_checks = [_]OneCheck{
    .{ "normed", "normed", "normed", bar },             .{ "post", "post", "post", bar },
    .{ "normed bf16", "normed16", "normed", bar_bf16 }, .{ "deferred stream", "h", "h", bar },
    .{ "deferred normed", "normed2", "normed2", bar },  .{ "deferred post", "post2", "post2", bar },
    .{ "materialize", "mat", "h", bar },                .{ "head normed", "head2", "head_normed2", bar },
};

test "hy4f gpu: hc one launch at 1..16 rows (direct, deferred, head, materialize; f32 and bf16 normed) matches float64" {
    if (gpu_tests.skip()) return error.SkipZigTest;
    try gpu_tests.tf32Default("hc case");
    defer hc.fault = .none;
    const c = cfg();
    const qs = one_checks;
    var worst: [qs.len]f64 = @splat(0);
    var worst_c: [qs.len]f64 = @splat(0);
    var diff: [qs.len]Cmp = @splat(.{ .rel = 0, .differ = 0, .n = 0 });
    for (1..@as(usize, hc.pre_max_rows) + 1) |rows| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const fx = try Fx.init(a, &g, rows, false, 101 + rows);
        const w = try Want.of(a, &fx);
        const f = try oneFused(a, &g, &fx, &c);
        const p = try oneComposed(a, &g, &fx, &c);
        inline for (qs, 0..) |q, i| {
            const gf = gap(@field(f, q[1]), @field(w, q[2]));
            if (gf > q[3]) std.debug.print("hy4f gpu: hc {d} rows {s}: {e} over the bar {e}\n", .{ rows, q[0], gf, q[3] });
            try testing.expect(gf <= q[3]);
            worst[i] = @max(worst[i], gf);
            worst_c[i] = @max(worst_c[i], gap(@field(p, q[1]), @field(w, q[2])));
            const d = cmp(@field(f, q[1]), @field(p, q[1]));
            diff[i] = .{ .rel = @max(diff[i].rel, d.rel), .differ = diff[i].differ + d.differ, .n = diff[i].n + d.n };
        }
        if (rows == 3 or rows == 16) {
            hc.fault = .mix_count;
            const fm = try oneFused(a, &g, &fx, &c);
            try red("one launch mix count 6: post", gap(fm.post, w.post), bar);
            try red("one launch mix count 6: deferred post", gap(fm.post2, w.post2), bar);
            hc.fault = .comb;
            const fc = try oneFused(a, &g, &fx, &c);
            try red("one launch uniform comb: deferred stream", gap(fc.h, w.h), bar);
            try red("one launch uniform comb: materialize", gap(fc.mat, w.h), bar);
            hc.fault = .none;
            const fs = try Fx.init(a, &g, rows, true, 131 + rows);
            const ws = try Want.of(a, &fs);
            const fsg = try oneFused(a, &g, &fs, &c);
            try check("one launch small gates normed vs float64", gap(fsg.normed, ws.normed), bar);
            try check("one launch small gates post vs float64", gap(fsg.post, ws.post), bar);
            try check("one launch small gates head normed vs float64", gap(fsg.head2, ws.head_normed2), bar);
            hc.fault = .no_eps;
            const fe = try oneFused(a, &g, &fs, &c);
            try red("one launch no hc_eps: normed", gap(fe.normed, ws.normed), bar);
            try red("one launch no hc_eps: post", gap(fe.post, ws.post), bar);
            try red("one launch no hc_eps: head normed", gap(fe.head2, ws.head_normed2), bar);
            hc.fault = .none;
        }
    }
    inline for (qs, 0..) |q, i| {
        std.debug.print("hy4f gpu: hc one launch 1..16 rows {s}: fused vs float64 {e} (bar {e}), composed vs float64 {e}\n", .{ q[0], worst[i], q[3], worst_c[i] });
        report("one launch " ++ q[0], diff[i]);
    }
}

/// `hc.onepass`' outputs on a fixture (direct: normed f32 and bf16, post; deferred: the rebuilt stream, normed, post).
const Onep = struct { normed: []f32, normed16: []f32, post: []f32, h: []f32, normed2: []f32, post2: []f32 };

fn onepFused(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !Onep {
    const e = eps(c);
    const p = try hc.onepass(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .float32, e);
    const p16 = try hc.onepass(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .bfloat16, e);
    const pd = try hc.onepass(g, null, fx.deferred(), &fx.site.gpu, fx.g_nw, .float32, e);
    return .{ .normed = try host(a, g, p.normed), .normed16 = try host(a, g, p16.normed), .post = try host(a, g, p.post), .h = try host(a, g, pd.h), .normed2 = try host(a, g, pd.normed), .post2 = try host(a, g, pd.post) };
}

/// What the fused path (`Model.hc_fused`) runs without the one dispatch on the same inputs: prompt rows the expand
/// (`materialize`, expand.metal's words), `mixes`, `collapse`, MLX's RMSNorm and the cast; windows `hc.pre`.
fn onepSeparate(a: std.mem.Allocator, g: *ops.Graph, fx: *const Fx, c: *const config.Config) !Onep {
    const e = eps(c);
    if (fx.rows <= @as(usize, hc.pre_max_rows)) {
        const p = try hc.pre(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .float32, e, false);
        const p16 = try hc.pre(g, fx.g_streams, null, &fx.site.gpu, fx.g_nw, .bfloat16, e, false);
        const pd = try hc.pre(g, null, fx.deferred(), &fx.site.gpu, fx.g_nw, .float32, e, false);
        return .{ .normed = try host(a, g, p.normed), .normed16 = try host(a, g, p16.normed), .post = try host(a, g, p.post), .h = try host(a, g, pd.h), .normed2 = try host(a, g, pd.normed), .post2 = try host(a, g, pd.post) };
    }
    const cl = try hc.collapse(g, fx.g_streams, try hc.mixes(g, fx.g_streams, &fx.site.gpu, e, false), &fx.site.gpu, e, false);
    const n = try g.rmsNorm(cl.y, fx.g_nw, c.rms_norm_eps);
    const h = try hc.materialize(g, fx.deferred());
    const cl2 = try hc.collapse(g, h, try hc.mixes(g, h, &fx.site.gpu, e, false), &fx.site.gpu, e, false);
    return .{ .normed = try host(a, g, n), .normed16 = try host(a, g, try g.astype(n, .bfloat16)), .post = try host(a, g, cl.post), .h = try host(a, g, h), .normed2 = try host(a, g, try g.rmsNorm(cl2.y, fx.g_nw, c.rms_norm_eps)), .post2 = try host(a, g, cl2.post) };
}

const onep_checks = [_]OneCheck{
    .{ "normed", "normed", "normed", bar },             .{ "normed bf16", "normed16", "normed", bar_bf16 },
    .{ "post", "post", "post", bar },                   .{ "deferred stream", "h", "h", bar },
    .{ "deferred normed", "normed2", "normed2", bar },  .{ "deferred post", "post2", "post2", bar },
};

// Bar (`Model.hc_onepass`): at Hy4's width, windows of 1..6 rows (one threadgroup) and prompt rows of 17, 40 and 600 (8-row
// tiles, a partial last one), direct and deferred, normed in f32 and bf16: every output within float64's bar; on prompt
// rows the stream, post and normed outputs equal the separate fused kernels' (the mixes kernel, as from 512 rows) bit for
// bit; windows against `hc.pre` printed (max |diff| / max, count). Red checks: the uniform comb moves the deferred
// stream, no hc_eps moves normed and post, each past ten times the bar.
test "hy4f gpu: hc onepass: one dispatch a site at windows of 1..6 rows and prompt rows matches float64, and the separate fused kernels bit for bit on prompt rows" {
    if (gpu_tests.skip()) return error.SkipZigTest;
    try gpu_tests.tf32Default("hc case");
    defer hc.fault = .none;
    const keep_min = hc.mixes_min_rows;
    hc.mixes_min_rows = 0;
    defer hc.mixes_min_rows = keep_min;
    const c = cfg();
    const qs = onep_checks;
    const cases = [_]usize{ 1, 2, 3, 4, 5, 6, 17, 40, 600 };
    var worst: [qs.len]f64 = @splat(0);
    var win: [qs.len]Cmp = @splat(.{ .rel = 0, .differ = 0, .n = 0 });
    var prompt: [qs.len]Cmp = @splat(.{ .rel = 0, .differ = 0, .n = 0 });
    const r0 = hc.onepass_runs;
    for (cases) |rows| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var g = ops.Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const fx = try Fx.init(a, &g, rows, false, 401 + rows);
        const w = try Want.of(a, &fx);
        const f = try onepFused(a, &g, &fx, &c);
        const sep = try onepSeparate(a, &g, &fx, &c);
        inline for (qs, 0..) |q, i| {
            const gf = gap(@field(f, q[1]), @field(w, q[2]));
            if (gf > q[3]) std.debug.print("hy4f gpu: hc onepass {d} rows {s}: {e} over the bar {e}\n", .{ rows, q[0], gf, q[3] });
            try testing.expect(gf <= q[3]);
            worst[i] = @max(worst[i], gf);
            const d = cmp(@field(f, q[1]), @field(sep, q[1]));
            const acc = if (rows <= 6) &win[i] else &prompt[i];
            acc.* = .{ .rel = @max(acc.rel, d.rel), .differ = acc.differ + d.differ, .n = acc.n + d.n };
        }
        if (rows == 3 or rows == 40) {
            hc.fault = .comb;
            try red("onepass uniform comb: deferred stream", gap((try onepFused(a, &g, &fx, &c)).h, w.h), bar);
            hc.fault = .none;
            const fs = try Fx.init(a, &g, rows, true, 431 + rows);
            const ws = try Want.of(a, &fs);
            const fsg = try onepFused(a, &g, &fs, &c);
            try check("onepass small gates normed vs float64", gap(fsg.normed, ws.normed), bar);
            hc.fault = .no_eps;
            const fe = try onepFused(a, &g, &fs, &c);
            hc.fault = .none;
            try red("onepass no hc_eps: normed", gap(fe.normed, ws.normed), bar);
            try red("onepass no hc_eps: post", gap(fe.post, ws.post), bar);
        }
    }
    inline for (qs, 0..) |q, i| {
        std.debug.print("hy4f gpu: hc onepass {s}: vs float64 {e} (bar {e}); vs hc.pre at windows 1..6: max |diff| / max {e}, {d} of {d} differ; vs the fused kernels at prompt rows: {e}, {d} of {d} differ\n", .{ q[0], worst[i], q[3], win[i].rel, win[i].differ, win[i].n, prompt[i].rel, prompt[i].differ, prompt[i].n });
        try testing.expectEqual(@as(usize, 0), prompt[i].differ);
    }
    try testing.expect(hc.onepass_runs - r0 >= 3 * cases.len);
}
