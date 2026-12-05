//! The load's f32T copies (`load.f32TOf`: the router, the indexer's q, hw, tk, kv and kg, every hyper-connection's
//! mix) held once, on the Metal device. Dtype and layout only: no matmul reads TF32 here, so each process's TF32 state
//! is printed (`gt.tf32Default`'s state line), not branched on.
//! 1. At each 2.08bpw pack site's shape and stored dtype (its safetensors headers): `f32TOf` leaves one array in its graph,
//!    f32 `[in, out]`, its values those of the composed form (the widening, its transpose and the copy, all held in
//!    the store) bit for bit; MLX's active memory with the copy held is the shape's f32 bytes, where the composed form
//!    holds twice that for an fp16/bf16 site (the red check: the measurement sees the widening). The bytes freed a
//!    site and over the pack are printed.
//! 2. The proof pack loaded with the f32T sources stored as the 2.08bpw pack stores them (router fp16; indexer q, hw, tk
//!    bf16; kv, kg and every hc fn f32) and with every f32T source bf16: each of the load's 22 f32T copies is f32
//!    `[in, out]`, held by the store once, and the composed form of it bit for bit; the bytes the load holds (MLX's
//!    active memory with it loaded, less after its unload) are those of the all-f32 pack, whose f32T copies widen
//!    nothing.
//! 3. The forward on both forms' loads (the prompt in chunks cycling 1 ..= 6 rows, then token-by-token decode) on the
//!    load's copies against the same model on the composed form of each (its widenings held beside them, evaluated as
//!    the store was): 0 differing logits. Red: hc_head's mix doubled moves the logits, so the forward reads the copies.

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
const model = @import("model.zig");
const load = @import("load.zig");

const testing = std.testing;
const gpa = std.heap.c_allocator;
const Array = ops.Array;
const Graph = ops.Graph;

extern "c" fn usleep(us: c_uint) c_int;

/// MLX's active memory once the GPU is idle and its finished command buffers have let go of the buffers they kept
/// (MLX frees an op's inputs when its command buffer completes): synchronized, then read until two reads 2 ms apart
/// agree (at most 0.5 s).
fn settled() !usize {
    try mlx.check(mlx.mlx_synchronize(mlx.gpuStream()));
    var last: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&last));
    for (0..250) |_| {
        _ = usleep(2000);
        var now: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&now));
        if (now == last) return now;
        last = now;
    }
    return error.ActiveMemoryUnsettled;
}

/// An evaluated row-contiguous f32 array's values.
fn hostOf(x: Array) ![]f32 {
    try ops.eval(x);
    const d = mlx.mlx_array_data_float32(x) orelse return error.NoData;
    return gpa.dupe(f32, d[0..mlx.mlx_array_size(x)]);
}

/// The composed form of the stored `[out, in]` `t` in `g`: the f32 widening (or a reference on an f32
/// tensor), its transpose and the contiguous copy, all owned by `g`.
fn composedOf(g: *Graph, t: Array) !Array {
    return g.contiguous(try g.transpose(try load.f32Copy(g, t), &.{ 1, 0 }));
}

fn ownedCount(g: *const Graph) usize {
    return g.owned.n + g.owned.heap.items.len;
}

/// How many times `g` owns a handle on `x`'s array.
fn owns(g: *const Graph, x: Array) usize {
    var n: usize = 0;
    for (g.owned.buf[0..g.owned.n]) |y| n += @intFromBool(y.ctx == x.ctx);
    for (g.owned.heap.items) |y| n += @intFromBool(y.ctx == x.ctx);
    return n;
}

// ── 1: one site at the 2.08bpw pack's shapes ──

/// An f32T site at the 2.08bpw pack's shape and stored dtype (its safetensors headers), and how many the pack has.
const PackSite = struct { what: []const u8, n: usize, out: c_int, in: c_int, dt: ops.Dtype };
const pack_sites = [_]PackSite{
    .{ .what = "router", .n = 41, .out = 512, .in = 3072, .dt = .float16 },
    .{ .what = "indexer q", .n = 12, .out = 2048, .in = 1024, .dt = .bfloat16 },
    .{ .what = "indexer hw", .n = 12, .out = 16, .in = 3072, .dt = .bfloat16 },
    .{ .what = "indexer tk", .n = 12, .out = 128, .in = 3072, .dt = .bfloat16 },
    .{ .what = "indexer kv", .n = 12, .out = 128, .in = 128, .dt = .float32 },
    .{ .what = "indexer kg", .n = 12, .out = 128, .in = 128, .dt = .float32 },
    .{ .what = "hc site fn", .n = 84, .out = 8, .in = 12288, .dt = .float32 },
    .{ .what = "hc head fn", .n = 1, .out = 4, .in = 12288, .dt = .float32 },
};

/// A seeded `[out, in]` tensor stored as `dt`, evaluated in `g`.
fn storedOf(g: *Graph, seed: u64, out: c_int, in: c_int, dt: ops.Dtype) !Array {
    const v = try gpa.alloc(f32, @intCast(out * in));
    defer gpa.free(v);
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*x| x.* = r.random().float(f32) * 2 - 1;
    const f = try g.fromSlice(f32, v, &.{ out, in });
    const t = if (dt == .float32) f else try g.astype(f, dt);
    try ops.eval(t);
    return t;
}

/// One form's copy of `t`: the arrays its graph owns, its values, and the bytes it holds once evaluated (MLX's active
/// memory with the graph held, less after the graph is freed; the cache emptied first, so each buffer is its own
/// size).
const Arm = struct { owned: usize, vals: []f32, bytes: usize };

fn armOf(t: Array, fixed: bool) !Arm {
    _ = mlx.mlx_clear_cache();
    var g = Graph.init(gpa, mlx.gpuStream());
    var live = true;
    defer if (live) g.deinit();
    const x = if (fixed) try load.f32TOf(&g, t) else try composedOf(&g, t);
    const owned = ownedCount(&g);
    try load.evalStore(&g);
    const sh = ops.shape(t);
    if (ops.dtype(x) != .float32 or !std.mem.eql(c_int, ops.shape(x), &[_]c_int{ sh[1], sh[0] })) return error.F32TShape;
    const vals = try hostOf(x);
    errdefer gpa.free(vals);
    const held = try settled();
    g.deinit();
    live = false;
    return .{ .owned = owned, .vals = vals, .bytes = held -| try settled() };
}

// Bar: the module's doc, 1.
test "hy4f gpu: f32t: f32TOf at each 2.08bpw pack site's shape and stored dtype keeps one f32 [in, out] array, the composed form's values bit for bit, holding the shape's bytes where the composed form held the fp16/bf16 widening beside it" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("f32t f32TOf");
    var keep = Graph.init(gpa, mlx.gpuStream());
    defer keep.deinit();
    var held_pack: usize = 0;
    var freed_pack: usize = 0;
    for (pack_sites, 0..) |s, si| {
        const t = try storedOf(&keep, 3600 + si, s.out, s.in, s.dt);
        const bytes: usize = @intCast(s.out * s.in * 4);
        const narrow = s.dt != .float32;
        const composed = try armOf(t, false);
        defer gpa.free(composed.vals);
        const fixed = try armOf(t, true);
        defer gpa.free(fixed.vals);
        const differ = try pf.bitDiff(composed.vals, fixed.vals);
        const freed = composed.bytes -| fixed.bytes;
        std.debug.print("hy4f gpu: f32t {s} [{d}, {d}] {s}: {d} of {d} words differ; the composed form {d} arrays {d} B, f32TOf {d} array {d} B (the f32 [in, out] is {d} B); freed {d} B a tensor, {d} B over the pack's {d}\n", .{ s.what, s.out, s.in, @tagName(s.dt), differ, fixed.vals.len, composed.owned, composed.bytes, fixed.owned, fixed.bytes, bytes, freed, freed * s.n, s.n });
        try testing.expectEqual(@as(usize, 0), differ);
        try testing.expectEqual(@as(usize, 1), fixed.owned);
        try testing.expectEqual(bytes, fixed.bytes);
        try testing.expectEqual(if (narrow) 2 * bytes else bytes, composed.bytes);
        held_pack += s.n * fixed.bytes;
        freed_pack += s.n * freed;
    }
    std.debug.print("hy4f gpu: f32t the 2.08bpw pack's f32T copies: {d} B held ({d:.1} MiB); {d} B freed ({d:.1} MiB) of the composed form's {d} B\n", .{ held_pack, @as(f64, @floatFromInt(held_pack)) / 1048576.0, freed_pack, @as(f64, @floatFromInt(freed_pack)) / 1048576.0, held_pack + freed_pack });
    try testing.expectEqual(@as(usize, 414_646_272), held_pack);
    try testing.expectEqual(@as(usize, 379_846_656), freed_pack);
}

// ── 2 and 3: the load and the forward on the proof pack ──

/// How the proof pack stores its f32T sources (every other tensor f32, as the fixture stores it).
const Form = enum {
    /// every tensor f32: no f32T copy widens
    f32_pack,
    /// the 2.08bpw pack's: the router fp16, the indexer's q, hw and tk bf16, its kv and kg and every hc fn f32
    pack208,
    /// every f32T source bf16: every site's widening runs
    all_bf16,
};

/// An f32T source by its name's end, and its stored dtype in the 2.08bpw pack (null: f32).
const ProofSite = struct { suffix: []const u8, pack208: ?ops.Dtype };
const proof_sites = [_]ProofSite{
    .{ .suffix = ".mlp.gate.weight", .pack208 = .float16 },
    .{ .suffix = ".compressed_indexer.query_projection.weight", .pack208 = .bfloat16 },
    .{ .suffix = ".compressed_indexer.head_weight_projection.weight", .pack208 = .bfloat16 },
    .{ .suffix = ".compressed_indexer.token_key_projection.weight", .pack208 = .bfloat16 },
    .{ .suffix = ".compressed_indexer.key_value_projection.weight", .pack208 = null },
    .{ .suffix = ".compressed_indexer.key_gate_projection.weight", .pack208 = null },
    .{ .suffix = ".hc_pre.hc_fn", .pack208 = null },
    .{ .suffix = ".hc_head_fn", .pack208 = null },
};

/// The dtype `form` stores the tensor `name` in, where not f32.
fn storedAs(form: Form, name: []const u8) ?ops.Dtype {
    for (proof_sites) |s| if (std.mem.endsWith(u8, name, s.suffix)) return switch (form) {
        .f32_pack => null,
        .pack208 => s.pack208,
        .all_bf16 => .bfloat16,
    };
    return null;
}

/// The proof pack (`reference.proof_config_json`, the seeded weights) with its f32T sources stored as `form` stores
/// them, loaded through the plugin's own table with `Options.hc_fused` off (a site's fn read by its f32T copy alone),
/// the cache f32; no reference logits (`form`'s rounded weights are not the reference's).
/// copied_from: src/gpu_tests.zig `Proof.make`; edits: the stored dtypes, no reference.
fn open(form: Form) !*gt.Proof {
    gt.startPass();
    const saved = config.options;
    defer config.options = saved;
    config.options.hc_fused = false;
    const p = try gpa.create(gt.Proof);
    p.* = .{ .arena = std.heap.ArenaAllocator.init(gpa), .model = undefined, .want = &.{} };
    errdefer close(p, false);
    const a = p.arena.allocator();
    const json = reference.proof_config_json;
    const c = reference.configOf(json);
    const w = try reference.randomWeights(a, &c, 7);
    for (try reference.packTensors(a, &c, &w)) |t| {
        var shape: [4]c_int = undefined;
        for (t.shape, 0..) |d, i| shape[i] = @intCast(d);
        const f = mlx.mlx_array_new_data(t.data.ptr, &shape, @intCast(t.shape.len), .float32);
        const arr = if (storedAs(form, t.name)) |dt| narrow: {
            defer _ = mlx.mlx_array_free(f);
            var h = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h);
            try mlx.check(mlx.mlx_astype(&h, f, dt, mlx.gpuStream()));
            try mlx.check(mlx.mlx_array_eval(h));
            break :narrow h;
        } else f;
        p.arrays.put(a, t.name, arr) catch |e| {
            _ = mlx.mlx_array_free(arr);
            return e;
        };
    }
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = json }} };
    const dir = mem.packDir();
    if (!config.parse(&dir, abi.Str.of(json), .{}, null, false, &p.parsed).isOk()) return error.ParseRefused;
    const src: quant_abi.Source = .{ .ctx = &p.arrays, .get = gt.sourceGet };
    const ctx: abi.LoadCtx = .{ .model_dir = abi.Str.of("/nonexistent"), .dir = &dir, .parsed = &p.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx }, .weights = &src };
    var v: abi.Verdict = .ok;
    // the f32 values the narrowed tensors were rounded from went to MLX's cache: emptied, so the load's buffers are
    // fresh at their own sizes (a cached buffer up to twice a request's size would be counted whole)
    _ = mlx.mlx_clear_cache();
    p.model = plugin.table.load(&ctx, &v) orelse return error.LoadRefused;
    return p;
}

/// `gt.Proof.deinit`, the model unloaded only where `loaded` (a load that failed, or one already unloaded, has none).
fn close(p: *gt.Proof, loaded: bool) void {
    if (loaded) plugin.table.unload(p.model);
    var it = p.arrays.valueIterator();
    while (it.next()) |x| _ = mlx.mlx_array_free(x.*);
    config.freeParsed(&p.parsed);
    p.arena.deinit();
    gpa.destroy(p);
}

/// An f32T copy of the load and the name of the pack tensor it was made from.
const Out = struct { name: []const u8, arr: *Array };

/// Every f32T copy the load made, in the loader's order: hc_head's mix, then per layer its two sites' mixes, its
/// indexer's projections, its router.
fn outputsOf(a: std.mem.Allocator, m: *model.Model) ![]Out {
    var out: std.ArrayList(Out) = .empty;
    try out.append(a, .{ .name = "model.hc_head.hc_head_fn", .arr = &m.hc_head.fn_t });
    for (m.layers, 0..) |*ly, i| {
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "model.layers.{d}.hc_attn_layer.hc_pre.hc_fn", .{i}), .arr = &ly.attn_hc.fn_t });
        try out.append(a, .{ .name = try std.fmt.allocPrint(a, "model.layers.{d}.hc_mlp_layer.hc_pre.hc_fn", .{i}), .arr = &ly.mlp_hc.fn_t });
        if (ly.attn.indexer) |*ix| {
            inline for (.{ .{ "q", "query_projection" }, .{ "hw", "head_weight_projection" }, .{ "tk", "token_key_projection" }, .{ "kv", "key_value_projection" }, .{ "kg", "key_gate_projection" } }) |f| {
                try out.append(a, .{ .name = try std.fmt.allocPrint(a, "model.layers.{d}.self_attn.compressed_indexer." ++ f[1] ++ ".weight", .{i}), .arr = &@field(ix, f[0]) });
            }
        }
        switch (ly.mlp) {
            .moe => |*e| try out.append(a, .{ .name = try std.fmt.allocPrint(a, "model.layers.{d}.mlp.gate.weight", .{i}), .arr = &e.router }),
            .dense => {},
        }
    }
    return out.toOwnedSlice(a);
}

/// The proof geometry's f32T copies: hc_head's, two hc sites in each of 4 layers, 5 indexer projections in each of the
/// 2 indexed layers, a router in each of the 3 MoE layers.
const proof_copies: usize = 1 + 2 * 4 + 5 * 2 + 3;

/// The bytes the load of `form` holds: MLX's active memory with it loaded, less after its unload (what the unload
/// frees). MLX's cache limit is 0 throughout, so a freed buffer is released, never reused: each buffer the load holds
/// is its own size (a buffer taken from the cache may be up to twice the request, as the widenings freed once the
/// store is evaluated would be for the load's later requests).
fn residentOf(form: Form) !usize {
    _ = mlx.mlx_clear_cache();
    var limit: usize = 0;
    try mlx.check(mlx.mlx_set_cache_limit(&limit, 0));
    defer {
        var zero: usize = 0;
        _ = mlx.mlx_set_cache_limit(&zero, limit);
    }
    const p = try open(form);
    var loaded = true;
    defer close(p, loaded);
    const held = try settled();
    plugin.table.unload(p.model);
    loaded = false;
    return held -| try settled();
}

// Bar: the module's doc, 2.
test "hy4f gpu: f32t: the load with the 2.08bpw pack's stored dtypes and with every f32T source bf16: its 22 f32T copies f32 [in, out], held by the store once, the composed form bit for bit; its resident bytes the all-f32 pack's" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("f32t load");
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    for ([_]Form{ .pack208, .all_bf16 }) |form| {
        const p = try open(form);
        defer p.deinit();
        const ld = gt.loaded(p);
        const outs = try outputsOf(ar.allocator(), &ld.m);
        try testing.expectEqual(proof_copies, outs.len);
        var tg = Graph.init(gpa, mlx.gpuStream());
        defer tg.deinit();
        var differ: usize = 0;
        var words: usize = 0;
        var widened: usize = 0;
        for (outs) |o| {
            const t = p.arrays.get(o.name) orelse return error.MissingWeight;
            const sh = ops.shape(t);
            try testing.expect(ops.dtype(o.arr.*) == .float32);
            try testing.expectEqualSlices(c_int, &[_]c_int{ sh[1], sh[0] }, ops.shape(o.arr.*));
            try testing.expectEqual(@as(usize, 1), owns(&ld.store, o.arr.*));
            try testing.expectEqual(storedAs(form, o.name) orelse .float32, ops.dtype(t));
            const want = try hostOf(try composedOf(&tg, t));
            defer gpa.free(want);
            const got = try hostOf(o.arr.*);
            defer gpa.free(got);
            differ += try pf.bitDiff(want, got);
            words += got.len;
            if (ops.dtype(t) != .float32) widened += got.len * 4;
        }
        std.debug.print("hy4f gpu: f32t load ({s}): {d} f32T copies, {d} of {d} words differ from the composed form; the composed form held {d} B of widenings beside them\n", .{ @tagName(form), outs.len, differ, words, widened });
        try testing.expectEqual(@as(usize, 0), differ);
        try testing.expect(widened > 0);
    }
    const r32 = try residentOf(.f32_pack);
    const r208 = try residentOf(.pack208);
    const rbf = try residentOf(.all_bf16);
    std.debug.print("hy4f gpu: f32t load resident: all-f32 pack {d} B, 2.08 dtypes {d} B, every f32T source bf16 {d} B\n", .{ r32, r208, rbf });
    try testing.expectEqual(r32, r208);
    try testing.expectEqual(r32, rbf);
}

/// The prompt in chunks cycling 1 ..= 6 rows, then token-by-token decode on a fresh cache: every logit, in order.
/// copied_from: src/router_nax_test.zig `run`; edits: no reference gap.
fn logitsOf(p: *gt.Proof) ![]f32 {
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(gpa);
    const toks = &reference.proof_tokens;
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        var at: usize = 0;
        var w: usize = 1;
        while (at < toks.len) : (w = w % 6 + 1) {
            const n = @min(w, toks.len - at);
            try out.appendSlice(gpa, try p.forward(&cache, toks[at..][0..n], @intCast(at)));
            at += n;
        }
    }
    {
        var cache: gt.Dense = .{};
        defer cache.deinit();
        for (toks, 0..) |t, i| try out.appendSlice(gpa, try p.forward(&cache, &.{t}, @intCast(i)));
    }
    return out.toOwnedSlice(gpa);
}

// Bar: the module's doc, 3.
test "hy4f gpu: f32t: the forward on the load's f32T copies equals it on the composed form (the widenings held beside them) in 0 logits, chunks of 1 ..= 6 rows and decode, both stored-dtype forms; hc_head's mix doubled moves them" {
    if (gt.skip()) return error.SkipZigTest;
    try gt.tf32Default("f32t forward");
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    for ([_]Form{ .pack208, .all_bf16 }) |form| {
        const p = try open(form);
        defer p.deinit();
        const m = &gt.loaded(p).m;
        const outs = try outputsOf(ar.allocator(), m);
        const own = try ar.allocator().alloc(Array, outs.len);
        for (outs, own) |o, *k| k.* = o.arr.*;
        // the store's copies back in the model before the unload, however the test ends
        defer {
            for (outs, own) |o, k| o.arr.* = k;
        }
        const fixed = try logitsOf(p);
        defer gpa.free(fixed);
        var tg = Graph.init(gpa, mlx.gpuStream());
        defer tg.deinit();
        for (outs) |o| o.arr.* = try composedOf(&tg, p.arrays.get(o.name) orelse return error.MissingWeight);
        try load.evalStore(&tg);
        const composed = try logitsOf(p);
        defer gpa.free(composed);
        const d = try pf.bitDiff(fixed, composed);
        // red: hc_head's mix doubled (outs[0])
        outs[0].arr.* = try tg.add(own[0], own[0]);
        const red = try logitsOf(p);
        defer gpa.free(red);
        const dr = try pf.bitDiff(fixed, red);
        std.debug.print("hy4f gpu: f32t forward ({s}): {d} of {d} logits differ from the composed form; red (hc_head's mix doubled) {d} differ\n", .{ @tagName(form), d, fixed.len, dr });
        try testing.expectEqual(@as(usize, 0), d);
        try testing.expect(dr > 0);
    }
}
