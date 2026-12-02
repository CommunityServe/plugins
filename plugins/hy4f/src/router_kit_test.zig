//! `Switches.router_kit` (`model.routeKit`, the kit's fused `moeRouterTopK` at `.sigmoid_bias`) against the runner's
//! composed f32 router (`model.route`) on the Metal device:
//! 1. at Hy4's geometry (512 experts, top-16, x 3.998, f32 bias), 1 row and 300 rows of seeded logits: the chosen
//!    experts in slot order and each slot's weight bit for bit, both within float64's error of the composed router's;
//!    the raw sigmoid alone (no normalization, x 1) bit for bit. Why they match: MLX's GPU argpartition is its merge
//!    sort (mlx backend/metal/sort.cpp `ArgPartition::eval_gpu`), so the composed top-k comes in descending order of
//!    the choice with ties to the lower index, the kernel's order; the kernel sums the weights in that order, as
//!    MLX's sum over the 16 does;
//! 2. through the plugin's forward on the six-layer proof pack (top-2): the logits bit for bit against the switch
//!    off, and within the float64 reference's bar.
//! Red checks: the kernel given a zero bias must pick other sets (the set check sees a selection fault); the kernel
//! without its normalization must move the weights; one weight of the pack one ulp up must move the logits (2).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const model = @import("model.zig");
const gt = @import("gpu_tests.zig");
const pf = @import("pf_test.zig");
const router_kernel = kit.blocks.moe.router_kernel;

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;

pub const E = 512;
pub const K = 16;
pub const D = 3072;
pub const scale: f32 = 3.998;

pub fn host(comptime T: type, x: Array) ![]T {
    var g = ops.Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const c = try g.contiguous(x);
    try ops.eval(c);
    const n = mlx.mlx_array_size(c);
    const d = switch (T) {
        f32 => mlx.mlx_array_data_float32(c),
        u32 => mlx.mlx_array_data_uint32(c),
        else => @compileError("f32 or u32"),
    } orelse return error.NoData;
    return gpa.dupe(T, d[0..n]);
}

/// bf16 round to nearest even of `x` (MLX's astype), as its f32 bits.
fn bf16Bits(x: f32) u32 {
    const b: u32 = @bitCast(x);
    const r = b +% (0x7fff + ((b >> 16) & 1));
    return r & 0xffff0000;
}

fn ulps(a: f32, b: f32) u32 {
    const x: i64 = @as(i32, @bitCast(a));
    const y: i64 = @as(i32, @bitCast(b));
    return @intCast(@abs(x - y));
}

/// Per-row counts of one comparison of two routers' outputs (ids and weights `[rows, K]`).
pub const Cmp = struct {
    rows: usize = 0,
    set_differs: usize = 0,
    order_same: usize = 0,
    weights: usize = 0,
    w_differ: usize = 0,
    w_max_ulps: u32 = 0,
    bf16_differ: usize = 0,
};

/// The two routers' rows compared expert by expert (each row's pairs sorted by expert id).
pub fn compare(ia: []const u32, wa: []const f32, ib: []const u32, wb: []const f32) Cmp {
    var c: Cmp = .{ .rows = ia.len / K };
    for (0..c.rows) |r| {
        var pa: [K][2]u32 = undefined;
        var pb: [K][2]u32 = undefined;
        var same_order = true;
        for (0..K) |j| {
            pa[j] = .{ ia[r * K + j], @bitCast(wa[r * K + j]) };
            pb[j] = .{ ib[r * K + j], @bitCast(wb[r * K + j]) };
            same_order = same_order and pa[j][0] == pb[j][0];
        }
        c.order_same += @intFromBool(same_order);
        const lt = struct {
            fn f(_: void, x: [2]u32, y: [2]u32) bool {
                return x[0] < y[0];
            }
        }.f;
        std.mem.sort([2]u32, &pa, {}, lt);
        std.mem.sort([2]u32, &pb, {}, lt);
        var set_same = true;
        for (pa, pb) |x, y| set_same = set_same and x[0] == y[0];
        if (!set_same) {
            c.set_differs += 1;
            continue;
        }
        for (pa, pb) |x, y| {
            c.weights += 1;
            const fx: f32 = @bitCast(x[1]);
            const fy: f32 = @bitCast(y[1]);
            if (x[1] != y[1]) c.w_differ += 1;
            c.w_max_ulps = @max(c.w_max_ulps, ulps(fx, fy));
            if (bf16Bits(fx) != bf16Bits(fy)) c.bf16_differ += 1;
        }
    }
    return c;
}

/// The float64 router over the f32 `logits` row: the top-K by sigmoid + bias (lowest index on a tie), weights the
/// unbiased sigmoids over their sum + 1e-20, x scale. The largest |weight - float64| of `ids`/`w` over the row.
fn refErr(logits: []const f32, bias: []const f32, ids: []const u32, w: []const f32) !f64 {
    var sig: [E]f64 = undefined;
    var key: [E]f64 = undefined;
    for (0..E) |e| {
        sig[e] = 1.0 / (1.0 + @exp(-@as(f64, logits[e])));
        key[e] = sig[e] + bias[e];
    }
    var taken: [E]bool = @splat(false);
    var den: f64 = 1e-20;
    for (0..K) |_| {
        var best: usize = E;
        for (0..E) |e| if (!taken[e] and (best == E or key[e] > key[best])) {
            best = e;
        };
        taken[best] = true;
        den += sig[best];
    }
    var m: f64 = 0;
    for (ids, w) |id, got| {
        if (!taken[id]) return error.NotTheReferenceSet;
        m = @max(m, @abs(sig[id] / den * scale - @as(f64, got)));
    }
    return m;
}

pub fn fill(v: []f32, seed: u64, amp: f32) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*x| x.* = amp * (r.random().float(f32) * 2 - 1);
}

test "hy4f gpu: router kit: at Hy4's geometry (512 experts, top-16, x 3.998) the kit's fused router gives the composed router's experts, slot order and weights bit for bit, and the raw sigmoid" {
    if (gt.skip()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const xs = try gpa.alloc(f32, 300 * D);
    defer gpa.free(xs);
    const ws = try gpa.alloc(f32, D * E);
    defer gpa.free(ws);
    var bs: [E]f32 = undefined;
    fill(xs, 11, 1.0);
    // logits about +-3 (the weights' scale 1/sqrt(D) x sqrt(3)), a bias of +-0.05 that reorders near ties
    fill(ws, 12, 3.0 / @sqrt(@as(f32, D)));
    fill(&bs, 13, 0.05);
    for ([_]c_int{ 1, 300 }) |rows| {
        var g = ops.Graph.init(gpa, s);
        defer g.deinit();
        const x = try g.fromSlice(f32, xs[0..@intCast(rows * D)], &.{ rows, D });
        const w = try g.fromSlice(f32, ws, &.{ D, E });
        const bias = try g.fromSlice(f32, &bs, &.{E});
        const a = try model.route(&g, x, w, bias, K, scale);
        const b = (try model.routeKit(&g, x, w, bias, K, scale)) orelse return error.KitRouterDeclined;
        try testing.expectEqual(ops.dtype(a.inds), ops.dtype(b.inds));
        try testing.expectEqual(ops.dtype(a.scores), ops.dtype(b.scores));
        const ia = try host(u32, a.inds);
        defer gpa.free(ia);
        const wa = try host(f32, a.scores);
        defer gpa.free(wa);
        const ib = try host(u32, b.inds);
        defer gpa.free(ib);
        const wb = try host(f32, b.scores);
        defer gpa.free(wb);
        const c = compare(ia, wa, ib, wb);
        // the float64 router over the same f32 logits
        const logits = try host(f32, try g.matmul(x, w));
        defer gpa.free(logits);
        var err_chain: f64 = 0;
        var err_kit: f64 = 0;
        for (0..c.rows) |r| {
            const l = logits[r * E ..][0..E];
            err_chain = @max(err_chain, try refErr(l, &bs, ia[r * K ..][0..K], wa[r * K ..][0..K]));
            err_kit = @max(err_kit, try refErr(l, &bs, ib[r * K ..][0..K], wb[r * K ..][0..K]));
        }
        std.debug.print("hy4f gpu: router kit, {d} rows: sets differ in {d} rows; slot order the same in {d} rows; weights differing {d} of {d} (max {d} ulp), after the bf16 cast {d}; max |w - float64| composed {e}, kit {e}\n", .{ c.rows, c.set_differs, c.order_same, c.w_differ, c.weights, c.w_max_ulps, c.bf16_differ, err_chain, err_kit });
        try testing.expectEqual(@as(usize, 0), c.set_differs);
        try testing.expectEqual(c.rows, c.order_same);
        try testing.expectEqual(@as(usize, 0), c.w_differ);
        try testing.expectEqual(err_chain, err_kit);

        // the raw sigmoid: no normalization, x 1, against MLX's sigmoid taken at the kernel's ids
        const raw = (try router_kernel.moeRouterTopK(s, try g.matmul(x, w), bias, K, .sigmoid_bias, false, 1.0, .float32, 0, 0, null)) orelse return error.KitRouterDeclined;
        const ri = try g.adopt(raw.inds);
        const rw = try g.adopt(raw.norm_scores);
        const want = try g.takeAlong(try g.sigmoid(try g.matmul(x, w)), try g.astype(ri, .int32), 1);
        const hw = try host(f32, rw);
        defer gpa.free(hw);
        const hwant = try host(f32, want);
        defer gpa.free(hwant);
        const sd = try pf.bitDiff(hw, hwant);
        std.debug.print("hy4f gpu: router kit, {d} rows: raw sigmoid at the chosen experts: {d} of {d} differ from MLX's sigmoid\n", .{ c.rows, sd, hw.len });
        try testing.expectEqual(@as(usize, 0), sd);

        // the red checks on the 300 rows (a single row may keep its set without the bias)
        if (rows == 1) continue;
        // red check 1: the kernel on a zero bias picks other sets
        const zb = try g.zeros(&.{E}, .float32);
        const z = (try router_kernel.moeRouterTopK(s, try g.matmul(x, w), zb, K, .sigmoid_bias, true, scale, .float32, 0, 0, null)) orelse return error.KitRouterDeclined;
        const zi = try host(u32, try g.adopt(z.inds));
        defer gpa.free(zi);
        const zw = try host(f32, try g.adopt(z.norm_scores));
        defer gpa.free(zw);
        const zc = compare(ia, wa, zi, zw);
        std.debug.print("hy4f gpu: red check, router kit on a zero bias, {d} rows: sets differ in {d} rows\n", .{ c.rows, zc.set_differs });
        try testing.expect(zc.set_differs > 0);
        // red check 2: without its normalization the weights fail the bar
        const u = (try router_kernel.moeRouterTopK(s, try g.matmul(x, w), bias, K, .sigmoid_bias, false, scale, .float32, 0, 0, null)) orelse return error.KitRouterDeclined;
        const ui = try host(u32, try g.adopt(u.inds));
        defer gpa.free(ui);
        const uw = try host(f32, try g.adopt(u.norm_scores));
        defer gpa.free(uw);
        const uc = compare(ia, wa, ui, uw);
        std.debug.print("hy4f gpu: red check, router kit unnormalized, {d} rows: {d} of {d} weights differ (max {d} ulp)\n", .{ c.rows, uc.w_differ, uc.weights, uc.w_max_ulps });
        try testing.expect(uc.w_differ > 0);
    }
}

test "hy4f gpu: router kit: the kit router through the forward on the six-layer proof pack (top-2): the logits against the switch off and the float64 reference" {
    if (gt.skip()) return error.SkipZigTest;
    const p = try gt.Proof.initWith(pf.six_json);
    defer p.deinit();
    const m = &gt.loaded(p).m;
    try testing.expect(!m.cfg.sw.router_kit);
    const base = try pf.schedule(p);
    defer gpa.free(base);
    m.cfg.sw.router_kit = true;
    defer m.cfg.sw.router_kit = false;
    const got = try pf.schedule(p);
    defer gpa.free(got);
    try pf.expectReference(p, got, "router kit on");
    const d = try pf.bitDiff(base, got);
    std.debug.print("hy4f gpu: router kit on, six-layer pack, top-2: {d} of {d} logits differ from the composed router's\n", .{ d, base.len });
    try testing.expectEqual(@as(usize, 0), d);
    try pf.expectUlpMoves(p, base);
}
