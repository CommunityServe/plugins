//! `Config.router_nax`'s proofs on the Metal device (`gpu-test` runs them with TF32 off, `gpu-test-tf32` with it on,
//! as the engine serves):
//! 1. At Hy4's router (`[512, 3072]` fp16 as stored, top-16, x 3.998) and the proof packs' (`[8, 32]` and `[6, 32]`,
//!    top-2), rows 1 ..= 6: the logits with the switch (`router_nax.loadWeight`'s fp16 `[hidden, E]`,
//!    `model.routerLogits`) against the switch off (the load's f32 copy `load.f32TOf`, MLX's matmul) differ in 0 words,
//!    and `route`'s and `routeKit`'s experts, slot order and weights are the same bit for bit; the launches are MLX's
//!    route (`router_nax.route`: one row none, MLX's gemv on the f32 view; 2 ..= 6 rows the split-K GEMM and its sum
//!    with TF32 on and none with it off).
//!    Red checks, where each fault's code runs (TF32 on): the partition boundary one K step late and each partition's
//!    first K step skipped (all shapes), the lean loop's B tile one step late (Hy4's shape, where the lean loop runs).
//!    The partitions summed last to first is printed: with two partitions it is the same sum (IEEE addition commutes),
//!    so it cannot move a word.
//! 2. The load's resident bytes at Hy4's router shape: the f32 copy (`load.f32TOf`, the store evaluated whole as
//!    `load.evalStore` evaluates it) against the switch's fp16 transpose, per layer and for the pack's 41 MoE layers.
//! 3. The forward on the six-layer proof pack with 8 experts, its routers rounded to fp16 and stored fp16 (a pack's
//!    dtype), loaded with the switch on and off: the logits differ in 0 words over the prompt in chunks cycling 1 ..= 6
//!    rows, token-by-token decode and `pf_test.schedule`, switches off, the sparse switches (`sparseSwitches`: the kit
//!    router among them) and those with `kvb_mix` and `kvb_pf` on fp16 kv_b; within the float64 bar with TF32 off; no
//!    launch at one row. Red (TF32 on, where the kernel runs): the skipped K step moves the logits; the late partition
//!    boundary is printed (at the proof's K of 32 it moves logits by an ulp, which the sigmoid absorbs). Fallbacks, 0
//!    launches and the switch-off logits bit for bit: an f32 pack's routers, and every copy seen as misaligned
//!    (`Fault.misaligned`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const quant_abi = kit.abi.quant;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const config = @import("../config.zig");
const plugin = @import("../plugin.zig");
const reference = @import("reference.zig");
const gt = @import("gpu_tests.zig");
const pf = @import("pf_test.zig");
const pf_reuse = @import("pf_reuse.zig");
const model = @import("model.zig");
const load = @import("load.zig");
const rn = @import("router_nax.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;
const Graph = ops.Graph;

/// TF32 as this process runs it (`gt.tf32Run`): off unless the run set it; asserted against MLX's own matmul.
fn tf32() !bool {
    try gt.tf32Default("routernax");
    return gt.tf32Run();
}

fn fill(v: []f32, seed: u64, amp: f32) void {
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*x| x.* = amp * (r.random().float(f32) * 2 - 1);
}

fn host(comptime T: type, x: Array) ![]T {
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    const c = try g.contiguous(if (T == u32 and ops.dtype(x) != .uint32) try g.astype(x, .uint32) else x);
    try ops.eval(c);
    const n = mlx.mlx_array_size(c);
    const d = switch (T) {
        f32 => mlx.mlx_array_data_float32(c),
        u32 => mlx.mlx_array_data_uint32(c),
        else => @compileError("f32 or u32"),
    } orelse return error.NoData;
    return gpa.dupe(T, d[0..n]);
}

/// Words of `a` and `b` (f32 arrays of one shape) whose bits differ, and their count.
fn words(a: Array, b: Array) !struct { differ: usize, n: usize } {
    const x = try host(f32, a);
    defer gpa.free(x);
    const y = try host(f32, b);
    defer gpa.free(y);
    return .{ .differ = try pf.bitDiff(x, y), .n = x.len };
}

/// Rows whose chosen experts (ids `[rows, k]`, slot order) or weights differ bit for bit.
fn routeDiff(a: model.Routes, b: model.Routes) !struct { ids: usize, weights: usize } {
    const ia = try host(u32, a.inds);
    defer gpa.free(ia);
    const ib = try host(u32, b.inds);
    defer gpa.free(ib);
    const wa = try host(f32, a.scores);
    defer gpa.free(wa);
    const wb = try host(f32, b.scores);
    defer gpa.free(wb);
    if (ia.len != ib.len or wa.len != wb.len) return error.LengthMismatch;
    var ids: usize = 0;
    for (ia, ib) |x, y| ids += @intFromBool(x != y);
    return .{ .ids = ids, .weights = try pf.bitDiff(wa, wb) };
}

/// An fp16 `[e, d]` stored router (the pack's layout) from f32 values, rounded to nearest.
fn storedF16(g: *Graph, vals: []const f32, e: c_int, d: c_int) !Array {
    const h = try gpa.alloc(f16, vals.len);
    defer gpa.free(h);
    for (h, vals) |*o, v| o.* = @floatCast(v);
    const a = try g.adopt(mlx.mlx_array_new_data(h.ptr, &[_]c_int{ e, d }, 2, .float16));
    try ops.eval(a);
    return a;
}

const Counts = struct {
    gemm: u64,
    accum: u64,
    mlx_: u64,
    fn now() Counts {
        return .{ .gemm = rn.gemm_runs, .accum = rn.accum_runs, .mlx_ = rn.mlx_runs };
    }
    fn since(c: Counts) Counts {
        return .{ .gemm = rn.gemm_runs - c.gemm, .accum = rn.accum_runs - c.accum, .mlx_ = rn.mlx_runs - c.mlx_ };
    }
};

const Shape = struct { e: c_int, d: c_int, k: c_int, scale: f32, name: []const u8 };
const shapes = [_]Shape{
    .{ .e = 512, .d = 3072, .k = 16, .scale = 3.998, .name = "Hy4 [3072 -> 512]" },
    .{ .e = 8, .d = 32, .k = 2, .scale = 2.5, .name = "proof [32 -> 8]" },
    .{ .e = 6, .d = 32, .k = 2, .scale = 2.5, .name = "proof [32 -> 6]" },
};

/// The logits with `f` planted against the switch-off logits `want`: differing words.
fn redWords(g: *Graph, x: Array, w: Array, want: Array, f: rn.Fault) !struct { differ: usize, n: usize } {
    rn.fault = f;
    defer rn.fault = .none;
    const got = try model.routerLogits(g, x, w);
    try ops.eval(got);
    const r = try words(want, got);
    return .{ .differ = r.differ, .n = r.n };
}

// Bar: the module's doc, 1.
test "hy4f gpu: routernax: the router's logits with the fp16 router at Hy4's [512, 3072] and the proof's shapes, rows 1 ..= 6: 0 differing words, route and routeKit the same, launches per MLX's route; red checks" {
    if (gt.skip()) return error.SkipZigTest;
    const tf = try tf32();
    // the process's TF32 is the one the switch's route reads
    try testing.expectEqual(tf, kit.mlx_device.tf32Matmul());
    for (shapes, 0..) |sh, si| {
        const n_w: usize = @intCast(sh.e * sh.d);
        const ws = try gpa.alloc(f32, n_w);
        defer gpa.free(ws);
        fill(ws, 31 + si, 3.0 / @sqrt(@as(f32, @floatFromInt(sh.d))));
        const bs = try gpa.alloc(f32, @intCast(sh.e));
        defer gpa.free(bs);
        fill(bs, 41 + si, 0.05);
        const xs = try gpa.alloc(f32, @intCast(6 * sh.d));
        defer gpa.free(xs);
        fill(xs, 51 + si, 1.0);
        var g = Graph.init(gpa, mlx.gpuStream());
        defer g.deinit();
        const stored = try storedF16(&g, ws, sh.e, sh.d);
        // the switch off: the load's f32 copy; on: the fp16 transpose
        const off = try load.f32TOf(&g, stored);
        const on = (try rn.loadWeight(&g, stored)) orelse return error.RouterNaxDeclined;
        try ops.eval(off);
        try testing.expectEqual(ops.Dtype.float16, ops.dtype(on));
        try testing.expectEqualSlices(c_int, ops.shape(off), ops.shape(on));
        const bias = try g.fromSlice(f32, bs, &.{sh.e});
        for (1..7) |mu| {
            const m: c_int = @intCast(mu);
            const x = try g.fromSlice(f32, xs[0 .. mu * @as(usize, @intCast(sh.d))], &.{ m, sh.d });
            const want = try g.matmul(x, off);
            try ops.eval(want);
            const k0 = Counts.now();
            const got = try model.routerLogits(&g, x, on);
            try ops.eval(got);
            const dc = k0.since();
            const r = rn.route(m, sh.e, sh.d, tf);
            const wd = try words(want, got);
            std.debug.print("hy4f gpu: routernax (TF32 {s}) {s} {d} rows: {d} of {d} words differ; route {s} (gemm {d}, accum {d}, mlx {d})\n", .{ if (tf) "on" else "off", sh.name, m, wd.differ, wd.n, @tagName(r), dc.gemm, dc.accum, dc.mlx_ });
            try testing.expectEqual(@as(usize, 0), wd.differ);
            try testing.expectEqual(Counts{ .gemm = @intFromBool(r == .splitk), .accum = @intFromBool(r == .splitk), .mlx_ = @intFromBool(r == .mlx) }, dc);
            // one row: MLX's gemv on the f32 view, no launch; with TF32 off MLX runs no NAX: the copy declines at
            // 2 ..= 6 rows (0 launches)
            if (m == 1 or !tf) try testing.expectEqual(@as(u64, 0), dc.gemm + dc.accum);
            // route and routeKit: the same experts in the same slots, the same weights
            const x3 = try g.reshape(x, &.{ 1, m, sh.d });
            const ro = try model.route(&g, x3, off, bias, sh.k, sh.scale);
            const rw = try model.route(&g, x3, on, bias, sh.k, sh.scale);
            const ko = (try model.routeKit(&g, x3, off, bias, sh.k, sh.scale)) orelse return error.KitRouterDeclined;
            const kw = (try model.routeKit(&g, x3, on, bias, sh.k, sh.scale)) orelse return error.KitRouterDeclined;
            const dr = try routeDiff(ro, rw);
            const dk = try routeDiff(ko, kw);
            std.debug.print("hy4f gpu: routernax (TF32 {s}) {s} {d} rows: route ids differ {d}, weights {d}; routeKit ids {d}, weights {d}\n", .{ if (tf) "on" else "off", sh.name, m, dr.ids, dr.weights, dk.ids, dk.weights });
            try testing.expectEqual(@as(usize, 0), dr.ids + dr.weights + dk.ids + dk.weights);

            // red checks where each fault's code runs
            if (r == .splitk) {
                const hy4 = si == 0;
                for ([_]rn.Fault{ .split, .skip, .late, .accum_order }) |f| {
                    // the late fault lives in the lean loop, which runs at Hy4's shape (N whole tiles)
                    if (!hy4 and f == .late) continue;
                    const rr = try redWords(&g, x, on, want, f);
                    std.debug.print("hy4f gpu: routernax red (TF32 on) {s} {d} rows, {s}: {d} of {d} words differ\n", .{ sh.name, m, @tagName(f), rr.differ, rr.n });
                    if (f != .accum_order) try testing.expect(rr.differ > 0);
                }
            }
        }
    }
}

// Bar: the module's doc, 2: the fp16 transpose holds half the f32 copy's bytes or less; both counts printed.
test "hy4f gpu: routernax: the load's resident bytes for one Hy4 router [512, 3072], the f32 copy against the fp16 transpose, and over the pack's 41 MoE layers" {
    if (gt.skip()) return error.SkipZigTest;
    const e: c_int = 512;
    const d: c_int = 3072;
    const ws = try gpa.alloc(f32, @intCast(e * d));
    defer gpa.free(ws);
    fill(ws, 61, 0.05);
    var keep = Graph.init(gpa, mlx.gpuStream());
    defer keep.deinit();
    const stored = try storedF16(&keep, ws, e, d);
    // each arm's bytes: MLX's active memory with the arm's arrays held, less after they are freed (what they hold)
    var bytes: [2]usize = undefined;
    for (0..2) |arm| {
        var g = Graph.init(gpa, mlx.gpuStream());
        if (arm == 0) {
            _ = try load.f32TOf(&g, stored);
        } else {
            _ = (try rn.loadWeight(&g, stored)) orelse return error.RouterNaxDeclined;
        }
        try load.evalStore(&g);
        try mlx.check(mlx.mlx_synchronize(mlx.gpuStream()));
        var held: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&held));
        g.deinit();
        var freed: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&freed));
        bytes[arm] = held -| freed;
    }
    const layers: usize = 41;
    std.debug.print("hy4f gpu: routernax resident: one router f32 copy {d} B (the [512, 3072] f32 is {d} B), fp16 transpose {d} B; freed {d} B a layer, {d:.1} MB over {d} MoE layers\n", .{ bytes[0], e * d * 4, bytes[1], bytes[0] -| bytes[1], @as(f64, @floatFromInt((bytes[0] -| bytes[1]) * layers)) / 1e6, layers });
    try testing.expectEqual(@as(usize, @intCast(e * d * 2)), bytes[1]);
    try testing.expect(bytes[0] >= 2 * bytes[1]);
}

// The alignment guard: a view whose data is not 16-byte aligned is refused; the misaligned fault refuses every copy
// and frees what it made; a stored router that is not fp16 is not taken.
test "hy4f gpu: routernax: the load takes only an fp16 router whose copy starts 16-byte aligned, else keeps the f32 copy" {
    if (gt.skip()) return error.SkipZigTest;
    var g = Graph.init(gpa, mlx.gpuStream());
    defer g.deinit();
    var vals: [8 * 32 + 8]f32 = undefined;
    fill(&vals, 71, 0.2);
    const whole = try storedF16(&g, &vals, 1, vals.len);
    const view = try g.reshape(try g.sliceAxis(try g.reshape(whole, &.{vals.len}), 0, 1, 8 * 32 + 1), &.{ 1, 8 * 32 });
    try ops.eval(view);
    try testing.expect(!rn.aligned16(view));
    const stored = try storedF16(&g, vals[0 .. 8 * 32], 8, 32);
    const n_before = g.owned.n + g.owned.heap.items.len;
    rn.fault = .misaligned;
    const refused = try rn.loadWeight(&g, stored);
    rn.fault = .none;
    try testing.expect(refused == null);
    try testing.expectEqual(n_before, g.owned.n + g.owned.heap.items.len);
    try testing.expect((try rn.loadWeight(&g, try g.astype(stored, .float32))) == null);
    try testing.expect((try rn.loadWeight(&g, try g.astype(stored, .bfloat16))) == null);
    const taken = (try rn.loadWeight(&g, stored)) orelse return error.RouterNaxDeclined;
    try testing.expect(rn.aligned16(taken));
}

// ── the forward on the six-layer pack with 8 experts, routers fp16 ──

const moe_layers = pf.six_layers - 1;

fn eightExperts(a: std.mem.Allocator) ![]const u8 {
    return gt.swapJson(a, pf.six_json, &.{.{ "\"n_routed_experts\":6", "\"n_routed_experts\":8" }});
}

fn configOf(json: []const u8) !config.Config {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, true, &p).isOk()) return error.ParseRefused;
    defer config.freeParsed(&p);
    return config.of(&p).*;
}

/// `gt.Proof.open(json, true)` with the routers rounded to fp16 in the reference's weights and stored fp16 in the pack
/// (`half`; else f32 as the fixture stores them), loaded with `Options.router_nax` set to `on`.
/// copied_from: src/kvb_mix_test.zig `openF16`; edits: the fp16 router in place of kv_b, the switch.
fn openRouter(json: []const u8, half: bool, on: bool) !*gt.Proof {
    try gt.tf32Default("routernax openRouter");
    const saved = config.options;
    defer config.options = saved;
    config.options.hc_fused = true;
    config.options.router_nax = on;
    const p = try gpa.create(gt.Proof);
    p.* = .{ .arena = std.heap.ArenaAllocator.init(gpa), .model = undefined, .want = undefined };
    const a = p.arena.allocator();
    const c = try configOf(json);
    const w = try reference.randomWeights(a, &c, 7);
    if (half) for (w.layers) |*ly| for (ly.router) |*v| {
        v.* = @floatCast(@as(f16, @floatCast(v.*)));
    };
    p.want = try reference.run(a, &c, &w, &reference.proof_tokens, .none);
    for (try reference.packTensors(a, &c, &w)) |t| {
        var shape: [4]c_int = undefined;
        for (t.shape, 0..) |dd, i| shape[i] = @intCast(dd);
        var arr = mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32);
        if (half and std.mem.endsWith(u8, t.name, "mlp.gate.weight")) {
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h, arr, .float16, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(h));
            _ = mlx.mlx_array_free(arr);
            arr = h;
        }
        try p.arrays.put(a, t.name, arr);
    }
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p.parsed).isOk()) return error.ParseRefused;
    const src: quant_abi.Source = .{ .ctx = &p.arrays, .get = gt.sourceGet };
    const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of("/nonexistent"), .dir = &dir, .parsed = &p.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
    var v: abi.Verdict = .ok;
    p.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
    return p;
}

/// The prompt in chunks cycling 1 ..= 6 rows, then token-by-token decode on a fresh cache: every logit in order, and
/// the largest gap to the float64 reference.
fn run(p: *gt.Proof) !struct { logits: []f32, gap: f64 } {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    var gap: f64 = 0;
    const toks = &reference.proof_tokens;
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var at: usize = 0;
        var w: usize = 1;
        while (at < toks.len) : (w = w % 6 + 1) {
            const n = @min(w, toks.len - at);
            const got = try p.forward(&cache, toks[at..][0..n], @intCast(at));
            gap = @max(gap, p.gap(got, at));
            try out.appendSlice(gpa, got);
            at += n;
        }
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        for (toks, 0..) |t, i| {
            const got = try p.forward(&cache, &.{t}, @intCast(i));
            gap = @max(gap, p.gap(got, i));
            try out.appendSlice(gpa, got);
        }
    }
    return .{ .logits = try out.toOwnedSlice(gpa), .gap = gap };
}

/// `run`'s chunks of one row (with its decode steps) and of 2 ..= 6 rows.
fn chunkCounts(n: usize) struct { one: usize, multi: usize } {
    var left = n;
    var w: usize = 1;
    var one: usize = n; // the decode steps
    var multi: usize = 0;
    while (left > 0) : (w = w % 6 + 1) {
        const take = @min(w, left);
        left -= take;
        if (take == 1) one += 1 else multi += 1;
    }
    return .{ .one = one, .multi = multi };
}

/// The sparse switches on a loaded proof pack (the fused HC is the load's): `idx_cache` (the fixture's few groups keep
/// some, as the idxcache proofs do), the prompt pass's reuse level 3 with the kit router at cadence 1, `idx_kernels`,
/// `attn_sparse`.
fn sparseSwitches(p: *gt.Proof) void {
    const m = &gt.loaded(p).m;
    m.cfg.idx_cache = true;
    m.idx_pool_groups = 1;
    m.cfg.sw = .{ .reuse = 3, .router_kit = true, .cadence = 1 };
    m.idx_kernels = true;
    m.attn_sparse = true;
}

/// Every router of `p` in `dt`.
fn expectRouters(p: *gt.Proof, dt: ops.Dtype) !void {
    for (gt.loaded(p).m.layers) |*ly| switch (ly.mlp) {
        .moe => |*e| try testing.expectEqual(dt, ops.dtype(e.router)),
        else => {},
    };
}

// Bar: the module's doc, 3.
test "hy4f gpu: routernax: the forward with router_nax on the six-layer pack (8 experts, fp16 routers) equals it off bit for bit in chunks of 1 ..= 6 rows, decode and the schedule, switches off, the sparse switches and those with kvb_mix and kvb_pf; fallbacks bit for bit with no launch; red checks" {
    if (gt.skip()) return error.SkipZigTest;
    pf_reuse.min_rows = 1;
    defer pf_reuse.min_rows = 2048;
    defer rn.fault = .none;
    const tf = try tf32();
    // the process's TF32 is the one the switch's route reads
    try testing.expectEqual(tf, kit.mlx_device.tf32Matmul());
    var ja = std.heap.ArenaAllocator.init(gpa);
    defer ja.deinit();
    const json = try eightExperts(ja.allocator());
    var hg = Graph.init(gpa, mlx.gpuStream());
    defer hg.deinit();
    const off = try openRouter(json, true, false);
    defer off.deinit();
    const on = try openRouter(json, true, true);
    defer on.deinit();
    try testing.expect(gt.loaded(on).m.cfg.router_nax and !gt.loaded(off).m.cfg.router_nax);
    try expectRouters(off, .float32);
    try expectRouters(on, .float16);
    const cc = chunkCounts(reference.proof_tokens.len);
    const Arm = enum { switches_off, sparse, sparse_kvb };
    for ([_]Arm{ .switches_off, .sparse, .sparse_kvb }) |arm| {
        for ([_]*gt.Proof{ off, on }) |p| {
            const m = &gt.loaded(p).m;
            if (arm == .switches_off) {
                m.cfg.sw = .{};
                m.cfg.idx_cache = false;
                m.idx_kernels = false;
                m.attn_sparse = false;
            } else {
                sparseSwitches(p);
            }
            if (arm == .sparse_kvb) {
                // `kvb_mix` and `kvb_pf` on kv_b in fp16 (a pack's dtype)
                for (m.layers) |*ly| {
                    if (ops.dtype(ly.attn.wk) != .float16) {
                        ly.attn.wk = try hg.contiguous(try hg.astype(ly.attn.wk, .float16));
                        ly.attn.wv_t = try hg.contiguous(try hg.astype(ly.attn.wv_t, .float16));
                        try ops.evalMany(&.{ ly.attn.wk, ly.attn.wv_t });
                    }
                }
                m.kvb_mix = true;
                m.kvb_pf = true;
            }
        }
        const ro = try run(off);
        defer gpa.free(ro.logits);
        const k0 = Counts.now();
        const rw = try run(on);
        defer gpa.free(rw.logits);
        const dc = k0.since();
        const so = try pf.schedule(off);
        defer gpa.free(so);
        const k1 = Counts.now();
        const sn = try pf.schedule(on);
        defer gpa.free(sn);
        const ds = k1.since();
        const d = try pf.bitDiff(ro.logits, rw.logits);
        const dsch = try pf.bitDiff(so, sn);
        std.debug.print("hy4f gpu: routernax forward (TF32 {s}, {s}): chunks 1..6 + decode {d} of {d} logits differ (gemm {d}, accum {d}, mlx {d}); schedule {d} of {d} differ (gemm {d}); max |logit - float64| off {e} on {e} (bar {e})\n", .{ if (tf) "on" else "off", @tagName(arm), d, ro.logits.len, dc.gemm, dc.accum, dc.mlx_, dsch, so.len, ds.gemm, ro.gap, rw.gap, gt.tol });
        try testing.expectEqual(@as(usize, 0), d);
        try testing.expectEqual(@as(usize, 0), dsch);
        // one row and decode: MLX's gemv on the f32 view, no launch of ours
        try testing.expectEqual(@as(u64, if (tf) moe_layers * cc.multi else 0), dc.gemm);
        try testing.expectEqual(dc.gemm, dc.accum);
        try testing.expectEqual(@as(u64, moe_layers * cc.one + (if (tf) 0 else moe_layers * cc.multi)), dc.mlx_);
        // the schedule's prompts (9 rows and more) take MLX's matmul on the f32 view
        try testing.expectEqual(@as(u64, 0), ds.gemm);
        // the fp16 kv_b arm: the float64 reference does not model fp16 kv_b: its gap is printed, the same both arms
        if (!tf and arm != .sparse_kvb) try testing.expect(rw.gap <= gt.tol);

        if (arm == .switches_off) {
            // red where the kernel runs (TF32 on: 2 ..= 6 rows); with TF32 off no kernel of ours runs in the forward
            if (!tf) std.debug.print("hy4f gpu: routernax forward red (TF32 off): no kernel runs (one row and 2 ..= 6 rows are MLX's), none planted\n", .{});
            if (tf) {
                for ([_]rn.Fault{ .split, .skip }) |f| {
                    rn.fault = f;
                    const r2 = try run(on);
                    rn.fault = .none;
                    defer gpa.free(r2.logits);
                    const d2 = try pf.bitDiff(ro.logits, r2.logits);
                    std.debug.print("hy4f gpu: routernax forward red (TF32 on) {s}: {d} of {d} logits differ\n", .{ @tagName(f), d2, ro.logits.len });
                    if (f == .skip) try testing.expect(d2 > 0);
                }
            }
        }
    }
    for ([_]*gt.Proof{ off, on }) |p| {
        gt.loaded(p).m.kvb_mix = false;
        gt.loaded(p).m.kvb_pf = false;
    }

    // fallbacks: an f32 pack's routers, and every copy seen as misaligned: the f32 copy, no launch, bit for bit
    for ([_]bool{ false, true }) |misaligned| {
        const base = try openRouter(json, misaligned, false);
        defer base.deinit();
        if (misaligned) rn.fault = .misaligned;
        const fallback = try openRouter(json, misaligned, true);
        rn.fault = .none;
        defer fallback.deinit();
        try expectRouters(fallback, .float32);
        for ([_]*gt.Proof{ base, fallback }) |p| {
            const m = &gt.loaded(p).m;
            m.cfg.sw = .{};
            m.cfg.idx_cache = false;
            m.idx_kernels = false;
            m.attn_sparse = false;
        }
        const rb = try run(base);
        defer gpa.free(rb.logits);
        const k0 = Counts.now();
        const rk = try run(fallback);
        defer gpa.free(rk.logits);
        const dc = k0.since();
        const d = try pf.bitDiff(rb.logits, rk.logits);
        std.debug.print("hy4f gpu: routernax fallback ({s}): {d} of {d} logits differ, launches {d}\n", .{ if (misaligned) "every copy misaligned" else "f32 pack", d, rb.logits.len, dc.gemm + dc.accum + dc.mlx_ });
        try testing.expectEqual(@as(usize, 0), d);
        try testing.expectEqual(Counts{ .gemm = 0, .accum = 0, .mlx_ = 0 }, dc);
    }
}
