//! Kernels behind `levers.zig`: the GDP recurrence eight tokens at a time, the experts' weighted sum in one launch, and
//! sparse attention's scores and picks.
//! copied_from: mlx-serve src/plugins/nemochonk/prompt_kernels.zig at 18091d328, imports rewired to the plugin kit.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const kernels = @import("kernels.zig");
const wide = @import("wide_residual.zig");
const Array = mlx.mlx_array;
const KernelCfgCache = @import("mlx_serve").mlx_kernel_cache.KernelCfgCache;
const source = @import("kernel_text.zig").source;
const Vote = @import("levers.zig").Vote;
const verify_kernels = @import("mlx_serve").blocks.moe.verify_kernels;
const gather_qmm_nax = @import("sdk/gather_qmm_nax.zig");

const TB = 8;
const threads = 128;
const GdpKey = struct { t: c_int, h: c_int, dv: c_int };
var gram_cfgs = KernelCfgCache(GdpKey, 1, 16){};
var block_cfgs = KernelCfgCache(GdpKey, 1, 16){};
var gram_kernel: ?mlx.mlx_fast_metal_kernel = null;
var block_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `kernels.gdpHouseholderPrefill`; null where the shape is not the shipped one.
/// Same recurrence, other rounding: within a few F32 units of it.
pub fn gdpBlock(sc: *Scope, q_hat: Array, k_hat: Array, v_act: Array, g_decay: Array, beta: Array, state_in: Array) !?kernels.GdpResult {
    const ksh = mlx.getShape(k_hat); // [1, T, H, Khh, Dk]
    const t, const h, const khh, const dk = .{ ksh[1], ksh[2], ksh[3], ksh[4] };
    const dv = mlx.getShape(v_act)[4];
    if (!kernels.useMetal(sc.s) or t < 16 or khh != 3 or dk != 128 or @rem(dv, 8) != 0) return null;
    const n = TB * khh;
    const blocks = @divTrunc(t + TB - 1, TB);
    if (gram_kernel == null) gram_kernel = try kernels.compileKernelEx("nemochonk_gdp_gram", &.{ "q_hat", "k_hat", "g_decay", "beta" }, &.{"gram"}, source("plugins/nemochonk/kernels/gdp_gram.metal"), "", false);
    if (block_kernel == null) block_kernel = try kernels.compileKernelEx("nemochonk_gdp_block", &.{ "q_hat", "k_hat", "v_act", "gram", "state_in" }, &.{ "y", "state_out" }, source("plugins/nemochonk/kernels/gdp_block.metal"), "", false);
    const key: GdpKey = .{ .t = t, .h = h, .dv = dv };
    const shape = [_]kernels.Int{ .{ .name = "TB", .v = TB }, .{ .name = "Khh", .v = khh }, .{ .name = "Dk", .v = dk }, .{ .name = "H", .v = h } };
    const gram_cfg = gram_cfgs.get(key) orelse blk: {
        const c = try kernels.newCfg(&(shape ++ [_]kernels.Int{.{ .name = "NT", .v = threads }}), &.{.{ .shape = &.{ blocks, h, (n + TB) * n + TB + n }, .dt = .float32 }}, .{ threads, h, blocks }, .{ threads, 1, 1 }, null);
        gram_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    const block_cfg = block_cfgs.get(key) orelse blk: {
        const c = try kernels.newCfg(&(shape ++ [_]kernels.Int{.{ .name = "Dv", .v = dv }}), &.{ .{ .shape = &.{ 1, t, h, dv }, .dt = .float32 }, .{ .shape = &.{ 1, h, dv, dk }, .dt = .float32 } }, .{ threads, @divExact(dv, 8), h }, .{ threads, 1, 1 }, null);
        block_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var gram: [1]Array = undefined;
    try kernels.run(sc, gram_kernel.?, gram_cfg[0], &.{ q_hat, k_hat, g_decay, beta }, &gram);
    var out: [2]Array = undefined;
    try kernels.run(sc, block_kernel.?, block_cfg[0], &.{ q_hat, k_hat, v_act, gram[0], state_in }, &out);
    return .{ .y = out[0], .state = out[1] };
}

const WeighKey = struct { n: c_int, k: c_int, l: c_int, dt: mlx.mlx_dtype };
var weigh_cfgs = KernelCfgCache(WeighKey, 1, 16){};
var weigh_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `rows` `[N * K, L]` in expert order, `inverse` `[N * K]` the row of each token's k-th expert, `weights` `[N, K, 1]`
/// F32: the `[N, L]` F32 sums, with the bits of a gather, a cast, a multiply and a sum. Null where the kernel cannot run.
pub fn weighExperts(sc: *Scope, rows: Array, inverse: Array, weights: Array) !?Array {
    const l = mlx.getShape(rows)[1];
    const wsh = mlx.getShape(weights);
    const dt = mlx.mlx_array_dtype(rows);
    if (!kernels.useMetal(sc.s) or @rem(l, 4) != 0 or wsh[1] >= 32 or dt != .bfloat16 or mlx.mlx_array_dtype(weights) != .float32) return null;
    switch (mlx.mlx_array_dtype(inverse)) {
        .int32, .uint32 => {},
        else => return null,
    }
    if (weigh_kernel == null) weigh_kernel = try kernels.compileKernelEx("nemochonk_expert_weigh", &.{ "rows", "inverse", "weights" }, &.{"out"}, source("plugins/nemochonk/kernels/expert_weigh.metal"), "", true);
    const key: WeighKey = .{ .n = wsh[0], .k = wsh[1], .l = l, .dt = dt };
    const cfg = weigh_cfgs.get(key) orelse blk: {
        const c = try kernels.newCfg(&.{ .{ .name = "K", .v = wsh[1] }, .{ .name = "L", .v = l } }, &.{.{ .shape = &.{ wsh[0], l }, .dt = .float32 }}, .{ @divExact(l, 4), wsh[0], 1 }, .{ @min(64, @divExact(l, 4)), @min(4, wsh[0]), 1 }, null);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", dt));
        weigh_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    try kernels.run(sc, weigh_kernel.?, cfg[0], &.{ rows, inverse, weights }, &out);
    return out[0];
}

const RouteKey = struct { n: c_int, k: c_int };
var route_cfgs = KernelCfgCache(RouteKey, 1, 32){};
var route_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Each pick's sorted row, the experts in that order, and each sorted row's token; all the scope's to free, as are `runs`.
pub const Routed = struct { inverse: Array, sorted: Array, lhs: Array, runs: gather_qmm_nax.Tiles };

/// A narrow step's picks `[N * K]` in expert order, and its runs of up to `kernels.EXPERT_RUN_ROWS` rows. Null where the
/// kernel cannot run.
pub fn expertRoute(sc: *Scope, ids: Array, k: c_int, experts: c_int) !?Routed {
    const n = mlx.getShape(ids)[0];
    if (!kernels.useMetal(sc.s) or mlx.mlx_array_dtype(ids) != .uint32 or experts != 512 or n < 8 or n > 320) return null;
    if (route_kernel == null) route_kernel = try kernels.compileKernelEx("nemochonk_expert_route", &.{"ids"}, &.{ "inverse", "sorted", "lhs", "tiles", "tile_count" }, source("plugins/nemochonk/kernels/expert_route.metal"), "", true);
    const key: RouteKey = .{ .n = n, .k = k };
    const cfg = route_cfgs.get(key) orelse blk: {
        const row: kernels.Out = .{ .shape = &.{n}, .dt = .uint32 };
        const c = try kernels.newCfg(&.{ .{ .name = "GROUPS", .v = @divTrunc(n + 31, 32) }, .{ .name = "BM", .v = kernels.EXPERT_RUN_ROWS }, .{ .name = "TOPK", .v = k } }, &.{ row, row, row, .{ .shape = &.{4 * n}, .dt = .uint32 }, .{ .shape = &.{1}, .dt = .uint32 } }, .{ 512, 1, 1 }, .{ 512, 1, 1 }, null);
        route_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [5]Array = undefined;
    try kernels.run(sc, route_kernel.?, cfg[0], &.{ids}, &out);
    return .{ .inverse = out[0], .sorted = out[1], .lhs = out[2], .runs = .{ .tiles = out[3], .count = out[4], .max_tiles = n } };
}

const VoteKey = struct { experts: c_int, n: c_int, k: c_int, vote: Vote };
var vote_cfgs = KernelCfgCache(VoteKey, 1, 32){};
var vote_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// `bias` `[E]` for routing again after the picks `ids` `[N, K]`, strongest first: the experts `vote` drops come last.
/// Null where the kernel cannot run.
pub fn expertVote(sc: *Scope, ids: Array, bias: Array, vote: Vote) !?Array {
    const sh = mlx.getShape(ids);
    const experts: c_int = @intCast(mlx.mlx_array_size(bias));
    if (!kernels.useMetal(sc.s) or mlx.mlx_array_dtype(ids) != .uint32 or mlx.mlx_array_dtype(bias) != .float32 or experts < 8 or mlx.mlx_array_size(ids) < 8) return null;
    if (vote_kernel == null) vote_kernel = try kernels.compileKernelEx("nemochonk_expert_vote", &.{ "ids", "bias" }, &.{"voted"}, source("plugins/nemochonk/kernels/expert_vote.metal"), "", true);
    const key: VoteKey = .{ .experts = experts, .n = sh[0], .k = sh[1], .vote = vote };
    const cfg = vote_cfgs.get(key) orelse blk: {
        const c = try kernels.newCfg(&.{ .{ .name = "TOPK", .v = sh[1] }, .{ .name = "BEST", .v = vote.best }, .{ .name = "ALONE", .v = vote.alone } }, &.{.{ .shape = &.{experts}, .dt = .float32 }}, .{ experts, 1, 1 }, .{ @min(experts, 256), 1, 1 }, null);
        vote_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    try kernels.run(sc, vote_kernel.?, cfg[0], &.{ ids, bias }, &out);
    return out[0];
}

const PickKey = struct { rows: c_int, cols: c_int, k: c_int };
var pick_cfgs = KernelCfgCache(PickKey, 1, 64){};
var pick_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// The first `k` columns of a stable argsort of `-scores` `[R, N]` F32, as `[R, k]` uint32. Null where it cannot run.
pub fn pickTop(sc: *Scope, scores: Array, k: c_int) !?Array {
    const sh = mlx.getShape(scores);
    // MLX binds an input of fewer than 8 values in `constant`, where the kernel reads `device`.
    if (!kernels.useMetal(sc.s) or mlx.mlx_array_size(scores) < 8 or mlx.mlx_array_dtype(scores) != .float32 or k < 1 or k > 2048 or !std.math.isPowerOfTwo(k) or sh[1] < k) return null;
    if (pick_kernel == null) pick_kernel = try kernels.compileKernelEx("nemochonk_dsa_pick", &.{"scores"}, &.{"out"}, source("plugins/nemochonk/kernels/dsa_pick.metal"), source("plugins/nemochonk/kernels/dsa_pick_header.metal"), true);
    const key: PickKey = .{ .rows = sh[0], .cols = sh[1], .k = k };
    const cfg = pick_cfgs.get(key) orelse blk: {
        const c = try kernels.newCfg(&.{.{ .name = "TOPK", .v = k }}, &.{.{ .shape = &.{ sh[0], k }, .dt = .uint32 }}, .{ 256, sh[0], 1 }, .{ 256, 1, 1 }, null);
        pick_cfgs.put(key, .{c});
        break :blk [1]mlx.mlx_fast_metal_kernel_config{c};
    };
    var out: [1]Array = undefined;
    try kernels.run(sc, pick_kernel.?, cfg[0], &.{scores}, &out);
    return out[0];
}

/// `kernels.dsaIndexerScores` on the tensor units: other rounding, and -1e30 where a row may not look. Null where it cannot run.
pub fn scoreNax(sc: *Scope, q: Array, keys: Array, col: c_int, weights: Array, scale: f32, offset: c_int) !?Array {
    const qsh = mlx.getShape(q); // [T, heads, 128]
    const ksh = mlx.getShape(keys); // [1, 1, N, columns]
    if (ksh.len != 4 or !@import("mlx_serve").blocks.linear.verify_qmm_nax.verifyQmmNaxAvailable()) return null;
    const index = try sc.reshape(try sc.slice(keys, 3, col, col + qsh[2]), &.{ 1, ksh[2], qsh[2] });
    const w = try sc.reshape(try sc.mulS(try sc.astype(weights, .float32), scale), &.{ 1, qsh[0], qsh[1] });
    const scores = (try @import("sdk/dsa_nax.zig").indexerScores(sc.s, try sc.reshape(q, &.{ 1, qsh[0], qsh[1], qsh[2] }), w, index, offset, 1)) orelse return null;
    return try sc.reshape(try sc.keep(scores), &.{ qsh[0], ksh[2] });
}

const testing = std.testing;
const parity = @import("mlx_serve").testing.parity;

/// Uniform values; with `norm`, each row of the last axis scaled to that length.
fn uniform(sc: *Scope, rng: std.Random, shape: []const c_int, lo: f32, hi: f32, norm: ?f32) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const host = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(host);
    for (host) |*v| v.* = lo + (hi - lo) * rng.float(f32);
    if (norm) |len| {
        var rows = std.mem.window(f32, host, @intCast(shape[shape.len - 1]), @intCast(shape[shape.len - 1]));
        while (rows.next()) |row| {
            var sum: f32 = 0;
            for (row) |v| sum += v * v;
            for (@constCast(row)) |*v| v.* *= len / @sqrt(sum);
        }
    }
    return sc.keep(mlx.mlx_array_new_data(host.ptr, shape.ptr, @intCast(shape.len), .float32));
}

/// Root of the summed squared difference over that of `want`.
fn relativeError(got: Array, want: Array) !f64 {
    const g = try parity.hostF32(got);
    const w = try parity.hostF32(want);
    try testing.expectEqual(w.len, g.len);
    var err: f64 = 0;
    var norm: f64 = 0;
    for (g, w) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        err += d * d;
        norm += @as(f64, b) * @as(f64, b);
    }
    return @sqrt(err / norm);
}

test "nemochonk levers: the GDP recurrence in blocks stays within F32 rounding of the per-token kernel" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(97);
    const rng = prng.random();
    const h = 20;
    for ([_]c_int{ 16, 37, 1024 }) |t| {
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const q = try uniform(&sc, rng, &.{ 1, t, h, 128 }, -1, 1, 1.0 / @sqrt(128.0));
        const k = try uniform(&sc, rng, &.{ 1, t, h, 3, 128 }, -0.6, 1, 1);
        const v = try uniform(&sc, rng, &.{ 1, t, h, 3, 64 }, -2, 2, null);
        const g = try uniform(&sc, rng, &.{ 1, t, h }, 0.9, 1, null);
        const beta = try uniform(&sc, rng, &.{ 1, t, h, 3 }, 0, 1, null);
        const state = try uniform(&sc, rng, &.{ 1, h, 64, 128 }, -0.3, 0.3, null);
        const want = try kernels.gdpHouseholderPrefill(&sc, q, k, v, g, beta, state);
        const got = (try gdpBlock(&sc, q, k, v, g, beta, state)) orelse return error.NotDispatched;
        errdefer std.debug.print("T={d}\n", .{t});
        try testing.expect(try relativeError(got.y, want.y) < 2e-6);
        try testing.expect(try relativeError(got.state, want.state) < 2e-6);
    }
}

test "nemochonk levers: one launch gives the weighted expert sum's bits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(31);
    const rng = prng.random();
    for ([_][3]c_int{ .{ 64, 10, 1536 }, .{ 3, 2, 32 } }) |d| {
        const n, const k, const l = d;
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const rows = try sc.keep(try parity.testRandWeightBf16(rng, &.{ n * k, l }, s));
        const weights = try uniform(&sc, rng, &.{ n, k, 1 }, 0, 1, null);
        const order = try testing.allocator.alloc(u32, @intCast(n * k));
        defer testing.allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        rng.shuffle(u32, order);
        const inverse = try sc.keep(mlx.mlx_array_new_data(order.ptr, &.{n * k}, 1, .uint32));
        var g = mlx.mlx_array_new();
        const in_order = try sc.reshape(try sc.res(mlx.mlx_take_axis(&g, rows, inverse, 0, s), &g), &.{ n, k, l });
        var y = mlx.mlx_array_new();
        const want = try sc.res(mlx.mlx_sum_axis(&y, try sc.mul(try sc.astype(in_order, .float32), weights), 1, false, s), &y);
        const got = (try weighExperts(&sc, rows, inverse, weights)) orelse return error.NotDispatched;
        try @import("mlx_serve").mlx_ops.expectBitEqual(got, want);
    }
}

test "nemochonk levers: picking by counting gives the sort's picks in the sort's order" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(53);
    const rng = prng.random();
    const rows = 5;
    for ([_][2]c_int{ .{ 2048, 2048 }, .{ 2049, 2048 }, .{ 9001, 2048 }, .{ 40000, 2048 }, .{ 700, 64 }, .{ 2, 1 } }) |d| {
        const n, const k = d;
        const cols: usize = @intCast(n);
        const host = try testing.allocator.alloc(f32, rows * cols);
        defer testing.allocator.free(host);
        // Smooth, tied at the cut, coarse, then zeros of both signs with NaN; each row ends in masked positions.
        for (host, 0..) |*v, i| {
            const u = rng.float(f32);
            v.* = if (cols > 9 * rows and i % cols + i / cols * 9 >= cols) -std.math.inf(f32) else switch (i / cols) {
                0 => u * 3,
                1 => if (u > 0.02) 0 else u,
                2 => @round(u * 9) / 7,
                3 => if (u < 0.001) std.math.nan(f32) else if (u < 0.1) -0.0 else if (u < 0.2) 0 else u - 0.5,
                else => -u,
            };
        }
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const scores = try sc.keep(mlx.mlx_array_new_data(host.ptr, &.{ rows, n }, 2, .float32));
        var part = mlx.mlx_array_new();
        const sorted = try sc.res(mlx.mlx_argpartition_axis(&part, try sc.neg(scores), k - 1, -1, s), &part);
        errdefer std.debug.print("N={d} k={d}\n", .{ n, k });
        try @import("mlx_serve").mlx_ops.expectBitEqual((try pickTop(&sc, scores, k)) orelse return error.NotDispatched, try sc.slice(sorted, 1, 0, k));
        try testing.expect((try pickTop(&sc, try sc.slice(try sc.slice(scores, 0, 0, 1), 1, 0, 2), 1)) == null);
    }
}

test "nemochonk levers: scores from the tensor units stay within F32 rounding and hide the same positions" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(61);
    const rng = prng.random();
    for ([_][2]c_int{ .{ 512, 3000 }, .{ 37, 90 }, .{ 1, 5 } }) |d| {
        const t, const n = d;
        var sc = Scope.init(testing.allocator, s);
        defer sc.deinit();
        const q = try sc.astype(try uniform(&sc, rng, &.{ t, 8, 128 }, -1, 1, null), .bfloat16);
        const keys = try sc.astype(try uniform(&sc, rng, &.{ 1, 1, n, 384 }, -1, 1, null), .bfloat16);
        const weights = try sc.astype(try uniform(&sc, rng, &.{ 1, t, 8 }, -1, 1, null), .bfloat16);
        const got = try parity.hostF32((try scoreNax(&sc, q, keys, 256, weights, 0.03, n - t)) orelse return error.NotDispatched);
        const want = try parity.hostF32(try kernels.dsaIndexerScores(&sc, q, keys, 256, weights, 0.03, n - t));
        errdefer std.debug.print("T={d} N={d}\n", .{ t, n });
        try testing.expectEqual(want.len, got.len);
        for (got, want) |a, b| if (std.math.isInf(b)) try testing.expect(a < -1e29) else try testing.expectApproxEqAbs(b, a, 2e-6);
    }
}

test "nemochonk expert route: one launch gives the counting sort and the run scan" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const same = @import("mlx_serve").mlx_ops.expectBitEqual;
    var prng = std.Random.DefaultPrng.init(11);
    for ([_]c_int{ 9, 15, 16, 24, 32 }) |rows| for ([_]u32{ 512, 12, 1 }) |spread| {
        const n = rows * 10;
        var ids: [320]u32 = undefined;
        for (ids[0..@intCast(n)]) |*id| id.* = 511 - prng.random().uintLessThan(u32, spread);
        const flat = try sc.keep(mlx.mlx_array_new_data(&ids, &.{n}, 1, .uint32));
        const got = (try expertRoute(&sc, flat, 10, 512)) orelse return error.KernelDeclined;
        var want = (try verify_kernels.moeBatchedRoutePack(sc.s, flat, 10, 512)) orelse return error.SkipZigTest;
        defer want.deinit();
        try same(got.inverse, want.inverse);
        try same(got.sorted, want.sorted);
        try same(got.lhs, want.lhs);
        const runs = try gather_qmm_nax.scanTiles(want.sorted, n, 512, kernels.EXPERT_RUN_ROWS, sc.s);
        defer runs.deinit();
        try same(got.runs.count, runs.count);
        try mlx.check(mlx.mlx_array_eval(runs.count));
        const used: c_int = @intCast((mlx.mlx_array_data_uint32(runs.count) orelse return error.NullArrayData)[0]);
        try same(try sc.slice(got.runs.tiles, 0, 0, 4 * used), try sc.slice(runs.tiles, 0, 0, 4 * used));
    };
}

test "nemochonk experts: a kernel that stores through the activation gives the separate activation's bits" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var sc = Scope.init(testing.allocator, mlx.gpuStream());
    defer sc.deinit();
    const same = @import("mlx_serve").mlx_ops.expectBitEqual;
    var prng = std.Random.DefaultPrng.init(12);
    const rng = prng.random();
    const experts = 512;
    const n = 32;
    const k = 256;
    const words = try testing.allocator.alloc(u32, experts * n * k / 8);
    defer testing.allocator.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try testing.allocator.alloc(u8, experts * n * k / 32);
    defer testing.allocator.free(scales);
    for (scales) |*s| s.* = rng.intRangeAtMost(u8, 118, 126);
    const rows = 12;
    var xs: [rows * k]f32 = undefined;
    for (&xs) |*x| x.* = rng.floatNorm(f32);
    var ids: [rows * 10]u32 = undefined;
    for (&ids) |*id| id.* = rng.uintLessThan(u32, 60);
    const bank: @import("weights.zig").ExpertBank = .{
        .w = try sc.keep(mlx.mlx_array_new_data(words.ptr, &.{ experts, n, k / 8 }, 3, .uint32)),
        .s = try sc.keep(mlx.mlx_array_new_data(scales.ptr, &.{ experts, n, k / 32 }, 3, .uint8)),
        .b = .{ .ctx = null },
        .bits = 4,
        .group_size = 32,
        .mode = .mxfp4,
    };
    const x = try sc.astype(try sc.keep(mlx.mlx_array_new_data(&xs, &.{ rows, k }, 2, .float32)), .bfloat16);
    const table = try kernels.relu2Table(&sc);
    const picks = try sc.keep(mlx.mlx_array_new_data(&ids, &.{ rows, 10 }, 2, .uint32));
    const x4 = try sc.reshape(x, &.{ rows, 1, 1, k });
    const plain = (try kernels.mxExpertPicks(&sc, x4, &bank, picks, null)) orelse return error.KernelDeclined;
    try same((try kernels.mxExpertPicks(&sc, x4, &bank, picks, table)) orelse return error.KernelDeclined, try kernels.clampedRelu2(&sc, plain, kernels.RELU2_CLAMP, .bfloat16));
    const routed = (try expertRoute(&sc, try sc.reshape(picks, &.{rows * 10}), 10, experts)) orelse return error.KernelDeclined;
    const sorted = (try kernels.mxExpertRuns(&sc, x, &bank, routed.lhs, true, routed.runs, null)) orelse return error.KernelDeclined;
    try same((try kernels.mxExpertRuns(&sc, x, &bank, routed.lhs, true, routed.runs, table)) orelse return error.KernelDeclined, try kernels.clampedRelu2(&sc, sorted, kernels.RELU2_CLAMP, .bfloat16));
}
