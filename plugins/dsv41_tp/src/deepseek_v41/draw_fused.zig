//! Flash pair only. Use the already checked Markov geometry and BF16 weights.
//! One gather per depth, same packet and Store as drawn.Chain. Reducing the
//! categorical in another tree can change seeded words. Never reconstruct q.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const model = @import("deepseek_v41.zig");
const drawn = @import("drawn.zig");
const round = @import("round.zig");
const A = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;
const Scope = model.Scope;
const Gather = *const fn (A) anyerror!A;
const duplicate = @import("dspark.zig").localGather;

const vocab = 64640;
const chunks = vocab / 128;
const blocks = (vocab + 255) / 256;
const math = "#pragma METAL fp contract(off)\n";
const header = math ++ @embedFile("kernels/markov_header.metal");
const select = math ++ @embedFile("kernels/draw_select.metal");
// Cold five-draw chains on M5 Ultra: one product for all rows beats the tiled
// form from two requests on, and loses for one. Count all greedy lanes,
// including mixed groups.
const shared_from = 2;
/// Lanes of the join a threadgroup takes: every greedy and drawn one of 32 requests.
const join_lanes = 64;

fn ci(x: usize) c_int {
    return @intCast(x);
}

const Output = struct { []const c_int, mlx.mlx_dtype };

fn launch(sc: *Scope, kernel: Kernel, inputs: []const A, comptime n: usize, outputs: [n]Output, groups: usize, threads: usize, tile: usize) ![n]A {
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    for (outputs) |o| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, o[0].ptr, o[0].len, o[1]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(groups * threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(threads), 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "V", vocab));
    if (tile != 0) try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TILE", ci(tile)));
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
    var result: [n]A = undefined;
    for (&result, 0..) |*out, i| {
        var a = mlx.mlx_array_new();
        out.* = try sc.res(mlx.mlx_vector_array_get(&a, ov, i), &a);
    }
    return result;
}

pub const Kernels = struct {
    scores: Kernel,
    mass: Kernel,
    pick: Kernel,
    join: Kernel,
    residual: Kernel,
    settle: Kernel,
    pack: Kernel,
    shared: Kernel,
    shared_mass: Kernel,

    fn init() !Kernels {
        const scores = try model.buildKernel("dsv41tp_draw_scores", &.{ "lg", "emb", "mh", "prev", "lanes", "stops", "cfg" }, &.{ "scores", "peaks" }, @embedFile("kernels/draw_scores.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(scores);
        const mass = try model.buildKernel("dsv41tp_draw_mass", &.{ "scores", "peaks", "hout", "prev", "emb", "cw", "temps", "cfg" }, &.{ "triple", "mass", "sums" }, @embedFile("kernels/draw_mass.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(mass);
        const pick = try model.buildKernel("dsv41tp_draw_pick", &.{ "triple", "mass", "sums", "coins", "cfg" }, &.{"packet"}, @embedFile("kernels/draw_pick.metal"), select);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pick);
        const join = try model.buildKernel("dsv41tp_draw_join", &.{ "both", "temps", "coins", "history", "cfg" }, &.{ "ids", "info" }, @embedFile("kernels/draw_join.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(join);
        const residual = try model.buildKernel("dsv41tp_draw_residual", &.{ "target", "q0", "q1", "q2", "q3", "q4", "choices", "joined", "scales", "norms", "cfg" }, &.{ "sent", "decision" }, @embedFile("kernels/draw_residual.metal"), select);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(residual);
        const settle = try model.buildKernel("dsv41tp_draw_settle", &.{ "both", "decision", "drafts", "ordinary", "norms", "cfg" }, &.{"words"}, @embedFile("kernels/draw_settle.metal"), math);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(settle);
        const pack = try model.buildKernel("dsv41tp_draw_pack", &.{ "emb", "hout", "prev", "cfg" }, &.{ "rows", "features" }, @embedFile("kernels/draw_pack.metal"), math);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(pack);
        const shared = try model.buildKernel("dsv41tp_draw_shared", &.{ "lg", "bias", "lanes", "stops", "cfg" }, &.{ "scores", "peaks" }, @embedFile("kernels/draw_shared.metal"), header);
        errdefer _ = mlx.mlx_fast_metal_kernel_free(shared);
        const shared_mass = try model.buildKernel("dsv41tp_draw_shared_mass", &.{ "scores", "peaks", "conf", "temps", "cfg" }, &.{ "triple", "mass", "sums" }, @embedFile("kernels/draw_mass.metal"), header ++ "\n#define DSV41_DRAW_SHARED 1\n");
        return .{ .scores = scores, .mass = mass, .pick = pick, .join = join, .residual = residual, .settle = settle, .pack = pack, .shared = shared, .shared_mass = shared_mass };
    }

    pub fn deinit(k: *Kernels) void {
        for ([_]Kernel{ k.scores, k.mass, k.pick, k.join, k.residual, k.settle, k.pack, k.shared, k.shared_mass }) |v| _ = mlx.mlx_fast_metal_kernel_free(v);
    }

    pub fn probe(gpa: std.mem.Allocator, mdl: *const model.Dsv41Model) ?Kernels {
        if (mlx.errorPending()) return null;
        return checked(gpa, mdl) catch |err| {
            var buf: [1024]u8 = undefined;
            @import("mlx_serve").log.info("[dsv41_tp] using MLX for drawn drafts, fused probe failed with {s}\n", .{mlx.takeError(&buf) orelse @errorName(err)});
            return null;
        };
    }

    /// MLX compiles at evaluation, specializing inputs shorter than eight
    /// elements as constant pointers. Exercise both forms and every signature
    /// locally before either rank advertises success. Reuse the loaded weights.
    fn checked(gpa: std.mem.Allocator, mdl: *const model.Dsv41Model) !Kernels {
        var k = try init();
        errdefer k.deinit();
        var sc = Scope.init(gpa, mdl.s);
        defer sc.deinit();
        const col = try sc.arange(0, vocab);
        const last = try sc.op2(mlx.mlx_equal, col, try sc.i(vocab - 1));
        const logits = try sc.where(last, try sc.f(0), try sc.f(-std.math.inf(f32)));
        const part = &mdl.head_part;
        const id: u32 = @intCast(part.hi - 1);
        // (lanes, drawing, depth) crosses eight for previous ids, greedy
        // triples, coins, history, lane indices, confidences and temperatures.
        // Keep both forms covered when tuning shared_from. Only the last
        // column has support.
        const small = [_][3]usize{ .{ 1, 1, 1 }, .{ 2, 2, 2 }, .{ 3, 1, 2 }, .{ 4, 4, 2 } };
        const extra = if (shared_from > 8) [_][3]usize{.{ 8, 8, 1 }} else [_][3]usize{};
        const large = @max(8, shared_from);
        const wide = [_][3]usize{ .{ shared_from, 1, 2 }, .{ large, 4, 1 }, .{ large, 8, 2 } };
        for (small ++ extra ++ wide) |shape| {
            const n, const m, const w = shape;
            var store: drawn.Store = .{};
            defer store.clear();
            var plan: drawn.Plan = .{ .store = &store };
            for (0..m) |i| plan.add(i, .{ .key = .{ .seed = i, .start = 1 }, .temperature = 1, .stops = &.{} });
            const c = try drawn.Chain.init(&sc, &plan, part);
            const lg = try sc.broadcast(logits, &.{ ci(n * w), vocab });
            const h = try sc.zeros(&.{ ci(n * w), 5120 }, .bfloat16);
            const got = try k.chain(&sc, mdl, &c, lg, h, try sc.zeros(&.{ci(n)}, .int32), n, w, duplicate);
            try model.evalAll(&.{got});
            const p = mlx.mlx_array_data_float32(got) orelse return error.NoData;
            const word: f32 = @floatFromInt(id);
            for (0..n * w) |i| if (p[2 * i] != word or !std.math.isFinite(p[2 * i + 1])) return error.BadDrawChain;
            for (0..m * w) |i| {
                const j = store.offset + 3 * i;
                if (p[j] != word or p[j + 1] != 0.5 or p[j + 2] != 0.5) return error.BadDrawChain;
            }
            if (n == 1) try k.checkPicks(&sc, part.lo, store.mass[0], col);
        }
        if (mlx.errorPending()) return error.MlxError;
        return k;
    }

    // The target either agrees with q or puts all its mass on column 17.
    // Check the kept prefix and bonus, the replacement and the host packet.
    fn checkPicks(k: *const Kernels, sc: *Scope, lo: usize, q: A, col: A) !void {
        const other = try sc.astype(try sc.op2(mlx.mlx_equal, col, try sc.i(17)), .float32);
        const ids: [4]u32 = @splat(@intCast(lo + vocab - 1));
        const masses: [3]A = @splat(q);
        var choices: [3]Choice = undefined;
        for (&choices, 0..) |*c, i| c.* = .{ @floatFromInt(i), 0.5, 0.5, 0.5, 0.5, 0.5 };
        for (1..4) |w| {
            const rows = ci(w + 1);
            const scales = try sc.ones(&.{ 2 * rows, 1 }, .float32);
            const norms = try sc.broadcast(try sc.f(2), &.{ rows, 1 });
            const ordinary = try sc.zeros(&.{rows}, .int32);
            for ([_]bool{ true, false }) |keep| {
                const target = try sc.broadcast(if (keep) q else other, &.{ rows, vocab });
                const joined = try sc.broadcast(try sc.f(if (keep) 1 else 0), &.{ 2 * rows, 12 });
                const got = try k.settleGpu(sc, lo, target, masses[0..w], choices[0..w], joined, scales, norms, ordinary, ids[0 .. w + 1], duplicate);
                try model.evalAll(&.{got});
                const words = mlx.mlx_array_data_int32(got) orelse return error.NoData;
                for (0..w + 1) |i| {
                    const want = if (keep and i < w) ids[i] else if (!keep and i == 0) lo + 17 else 0;
                    if (words[i] != want) return error.BadDrawPick;
                }
            }
        }
        for (1..3) |n| {
            const shape = [_]c_int{ ci(n), vocab };
            const packet = try k.hostPacket(sc, lo, try sc.broadcast(other, &shape), try sc.broadcast(q, &shape), choices[0..n]);
            try model.evalAll(&.{packet});
            const data = mlx.mlx_array_data_float32(packet) orelse return error.NoData;
            for (0..n) |i| if (data[2 * i] != 0.5 or data[2 * i + 1] != @as(f32, @floatFromInt(lo + 17))) return error.BadDrawPacket;
        }
    }

    /// Blocks drawn here. Only tests read it.
    pub var chains: u32 = 0;

    pub fn chain(k: *const Kernels, sc: *Scope, mdl: *const model.Dsv41Model, c: *const drawn.Chain, logits: A, h: A, first: A, n: usize, width: usize, gather: Gather) !A {
        const s = c.s;
        const m = s.n;
        std.debug.assert(m > 0 and m <= n and n <= round.max_slots and width > 0 and width <= 5);
        chains +%= 1;
        const hd = &mdl.dspark.?.heads;
        // Give the unused mask the same Metal address space as a real mask.
        const mask = if (c.mask.ctx != null) c.mask else try sc.keep(mlx.mlx_array_new_data(&@as([8]bool, @splat(false)), &.{8}, 1, .bool_));
        const coins = if (c.next.ctx != null) c.next else blk: {
            var data: [round.max_slots * 5 * 2]f32 = undefined;
            for (s.keys[0..m], 0..) |key, r| for (0..width) |j| {
                data[2 * (r * width + j)] = key.unit(j, .proposal);
                data[2 * (r * width + j) + 1] = key.unit(j, .shard);
            };
            break :blk try sc.keep(mlx.mlx_array_new_data(&data, &.{ ci(m), ci(2 * width) }, 2, .float32));
        };
        var prev = first;
        var history = coins; // no prefix at depth zero
        const tile = 2; // the one request's greedy and drawn row
        for (0..width) |j| {
            const cfg = try sc.ints(&.{ ci(n), ci(m), ci(width), ci(j), ci(c.part.lo), @intFromBool(c.mask.ctx != null) }, &.{6});
            const score_outputs = [2]Output{
                .{ &.{ ci(m), vocab }, .float32 }, .{ &.{ ci(n + m), chunks, 2 }, .float32 },
            };
            const mass_outputs = [3]Output{
                .{ &.{ ci(n), 3 }, .float32 }, .{ &.{ ci(m), vocab }, .float32 }, .{ &.{ ci(m), blocks + 1 }, .float32 },
            };
            const half = if (n >= shared_from) wide: {
                // Match pickWith's product shapes even at depth zero. The
                // confidence GEMV depends only on the greedy inputs and can
                // run beside the head. Its reduction differs from a solo dot.
                const count = if (j == 0) n else n + m;
                const inputs = try launch(sc, k.pack, &.{ hd.embed, h, prev, cfg }, 2, .{
                    .{ &.{ ci(count), 256 }, .bfloat16 }, .{ &.{ ci(n), 5376 }, .float32 },
                }, count, 256, 0);
                const bias = try sc.matmul(inputs[0], try sc.t2(hd.head));
                const conf = try sc.matmul(inputs[1], try sc.t2(hd.conf));
                const rows = try launch(sc, k.shared, &.{ logits, bias, c.lanes, mask, cfg }, 2, score_outputs, ((n + m) * chunks + 7) / 8, 256, 0);
                break :wide try launch(sc, k.shared_mass, &.{ rows[0], rows[1], conf, c.temp, cfg }, 3, mass_outputs, n + m * blocks, 256, 0);
            } else narrow: {
                const rows = try launch(sc, k.scores, &.{ logits, hd.embed, hd.head, prev, c.lanes, mask, cfg }, 2, score_outputs, chunks * ((n + m + tile - 1) / tile), 256, tile);
                break :narrow try launch(sc, k.mass, &.{ rows[0], rows[1], h, prev, hd.embed, hd.conf, c.temp, cfg }, 3, mass_outputs, n + m * blocks, 256, 0);
            };
            model.hold(&s.mass[j], half[1]);
            const packet = (try launch(sc, k.pick, &.{ half[0], half[1], half[2], coins, cfg }, 1, .{
                .{ &.{ 1, ci(3 * n + 4 * m) }, .float32 },
            }, m, 256, 0))[0];
            const both = try sc.keep(try gather(packet));
            const joined = try launch(sc, k.join, &.{ both, c.temp, coins, history, cfg }, 2, .{
                .{ &.{ci(n + m)}, .int32 }, .{ &.{ci((2 * n + 3 * m) * width)}, .float32 },
            }, (n + m + join_lanes - 1) / join_lanes, join_lanes, 0);
            prev = joined[0];
            history = joined[1];
        }
        s.offset = 2 * n * width;
        s.width = width;
        model.hold(&s.picked, history);
        return history;
    }

    // One row per proposal: owning packet index, keep coin, q(id),
    // rank-local q scale, residual coin, residual shard coin.
    pub const Choice = [6]f32;

    pub fn settleGpu(k: *const Kernels, sc: *Scope, lo: usize, target: A, masses: []const A, choices: []const Choice, joined: A, scales: A, norms: A, ordinary: A, ids: []const u32, gather: Gather) !A {
        const width = masses.len;
        std.debug.assert(width > 0 and width <= 5 and choices.len == width and ids.len == width + 1);
        var q: [5]A = @splat(masses[0]);
        @memcpy(q[0..width], masses);
        const cfg = try sc.ints(&.{ ci(width), ci(lo), ci(ids.len) }, &.{3});
        const data = try sc.keep(mlx.mlx_array_new_data(choices.ptr, &.{ ci(width), 6 }, 2, .float32));
        const drafts = try sc.ints(@ptrCast(ids), &.{ci(ids.len)});
        const packet = try k.remainder(sc, target, q, data, joined, scales, norms, cfg, 1);
        const both = try sc.keep(try gather(packet[0]));
        return (try launch(sc, k.settle, &.{ both, packet[1], drafts, ordinary, norms, cfg }, 1, .{
            .{ &.{ci(ids.len)}, .int32 },
        }, 1, 32, 0))[0];
    }

    pub fn hostPacket(k: *const Kernels, sc: *Scope, lo: usize, target: A, q: A, choices: []const Choice) !A {
        const cfg = try sc.ints(&.{ 0, ci(lo), 0 }, &.{3});
        const data = try sc.keep(mlx.mlx_array_new_data(choices.ptr, &.{ ci(choices.len), 6 }, 2, .float32));
        // Width zero takes the row and both factors directly from choices.
        return (try k.remainder(sc, target, @splat(q), data, data, data, data, cfg, choices.len))[0];
    }

    fn remainder(k: *const Kernels, sc: *Scope, target: A, q: [5]A, data: A, joined: A, scales: A, norms: A, cfg: A, n: usize) ![2]A {
        return launch(sc, k.residual, &.{ target, q[0], q[1], q[2], q[3], q[4], data, joined, scales, norms, cfg }, 2, .{
            .{ &.{ ci(n), 2 }, .float32 }, .{ &.{ ci(n), 2 }, .float32 },
        }, n, 256, 0);
    }
};

test "dsv41_tp drawn fused: real Flash half, compact lanes, q, GPU and host residual packets" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var mdl: model.Dsv41Model = undefined;
    mdl.s = s;
    mdl.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 5, .heads = .{
        .main_proj = undefined,
        .main_norm = undefined,
        .norm = undefined,
        .head = try sc.zeros(&.{ vocab, 256 }, .bfloat16),
        .embed = try sc.zeros(&.{ 2 * vocab, 256 }, .bfloat16),
        .conf = try sc.zeros(&.{ 1, 5376 }, .float32),
    } };
    mdl.head_part = .{ .lo = 0, .hi = vocab, .rows = vocab, .size = 2, .lin = undefined };
    mdl.batch = .{ .draw_fused = try Kernels.checked(std.testing.allocator, &mdl) };
    defer mdl.batch.draw_fused.?.deinit();
    const kernels = mdl.batch.fusedDraw(1).?;
    var store: drawn.Store = .{};
    defer store.clear();
    var plan: drawn.Plan = .{ .store = &store };
    plan.add(1, .{ .key = .{ .seed = 32, .start = 11 }, .temperature = 1, .stops = &.{17} });
    const c = try drawn.Chain.init(&sc, &plan, &mdl.head_part);
    const got = try kernels.chain(&sc, &mdl, &c, try sc.zeros(&.{ 10, vocab }, .float32), try sc.zeros(&.{ 10, 5120 }, .bfloat16), try sc.ints(&.{ 1, 2 }, &.{2}), 2, 5, duplicate);
    try model.evalAll(&.{got});
    const result = mlx.mlx_array_data_float32(got) orelse return error.NoData;
    try std.testing.expectEqual(@as(usize, 20), store.offset);
    const factor = @as(f32, 1) / (2 * (vocab - 1));
    for (0..5) |j| {
        const mass = mlx.mlx_array_data_float32(store.mass[j]) orelse return error.NoData;
        const id: usize = @intFromFloat(result[20 + j * 3]);
        try std.testing.expect(id < vocab and id != 17 and mass[17] == 0 and mass[id] == 1 and mass[vocab - 1] == 1);
        try std.testing.expectApproxEqRel(factor, result[21 + j * 3], 1e-6);
        try std.testing.expectApproxEqRel(factor, result[22 + j * 3], 1e-6);
    }
    // Give p the exact support of q up to each possible refusal, then
    // leave only word 17. Check the actual host and GPU paths, bonus too.
    const sampled = @import("sampled.zig");
    const col = try sc.op2(mlx.mlx_equal, try sc.arange(0, vocab), try sc.i(17));
    const at = try sc.expand(try sc.arange(0, 6), 1);
    const logits = try sc.zeros(&.{ 6, vocab }, .float32);
    for (0..6) |kept| {
        var v: drawn.Verify = .{ .fused = kernels };
        defer v.clear();
        var law: sampled.Law = .{ .temperature = 1 };
        var ids: [5]u32 = undefined;
        try std.testing.expectEqual(5, try v.offer(.{ .store = &store, .i = 0 }, 0, &ids, &law));
        var d: sampled.Draws = .{};
        d.add(law, 6);
        const mask = try sc.op2(mlx.mlx_equal, col, try sc.op2(mlx.mlx_less, at, try sc.i(ci(kept))));
        const part = &mdl.head_part;
        const half = try sampled.Half.init(&sc, part, logits, mask, &d);
        const all = try v.exchange(&sc, part, half, 6, duplicate);
        const draw = try sampled.Drawn.init(&sc, part, all, &d);
        const ordinary = try draw.words(&sc, &d, .{ .ctx = null });
        const host = try v.finish(&sc, part, &draw, ordinary, 6, duplicate);
        v.gpu = true;
        const gpu = try v.finish(&sc, part, &draw, ordinary, 6, duplicate);
        try model.evalAll(&.{ host, gpu });
        var words = mlx.mlx_array_data_int32(host).?[0..6].*;
        try std.testing.expectEqual(@intFromBool(kept < 5), try v.settle(&sc, part, &words, duplicate));
        try std.testing.expectEqual(kept, round.kept(&words, &ids));
        if (kept < 5) try std.testing.expectEqual(17, words[kept]);
        try std.testing.expectEqualSlices(i32, &words, mlx.mlx_array_data_int32(gpu).?[0..6]);
        if (kept == 0) {
            // Leave the normalizers intact to test the residual sum itself.
            model.hold(&v.mass, try sc.broadcast(try sc.f(std.math.nan(f32)), &.{ 6, vocab }));
            const bad = try v.finish(&sc, part, &draw, ordinary, 6, duplicate);
            try model.evalAll(&.{bad});
            try std.testing.expectEqual(sampled.invalid, mlx.mlx_array_data_int32(bad).?[0]);
            try std.testing.expectError(error.EmptyResidual, v.settle(&sc, part, &words, duplicate));
        }
    }
}

fn testRows(sc: *Scope, n: usize, cols: usize) !A {
    const ix = try sc.astype(try sc.arange(0, n * cols), .float32);
    return sc.reshape(try sc.astype(try sc.op1(mlx.mlx_sin, ix), .bfloat16), &.{ ci(n), ci(cols) });
}

test "dsv41_tp drawn fused: shared head keeps the graph's greedy bits and the selected q mass" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(std.testing.allocator, s);
    defer sc.deinit();
    var mdl: model.Dsv41Model = undefined;
    mdl.s = s;
    mdl.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 5, .heads = .{
        .main_proj = undefined,
        .main_norm = undefined,
        .norm = undefined,
        .head = try testRows(&sc, vocab, 256),
        .embed = try testRows(&sc, 2 * vocab, 256),
        .conf = try sc.astype(try testRows(&sc, 1, 5376), .float32),
    } };
    mdl.head_part = .{ .lo = vocab, .hi = 2 * vocab, .rows = vocab, .size = 2, .lin = undefined };
    var kernels = try Kernels.init();
    defer kernels.deinit();
    const pick = @import("dspark.zig").pickScores;
    for ([_][3]usize{ .{ shared_from, 1, 5 }, .{ @max(9, shared_from), 7, 3 }, .{ 32, 32, 5 } }) |shape| {
        const n, const m, const width = shape;
        var inner = Scope.init(std.testing.allocator, s);
        defer inner.deinit();
        const first = try inner.arange(3, 3 + n);
        const h = try testRows(&inner, n * width, 5120);
        const lg = try inner.astype(try testRows(&inner, n * width, vocab), .float32);
        var store: drawn.Store = .{};
        defer store.clear();
        var plan: drawn.Plan = .{ .store = &store };
        for (0..m) |i| plan.add(n - m + i, .{ .key = .{ .seed = i, .start = 7 }, .temperature = 0.9, .stops = &.{vocab + 17} });
        mdl.batch = .{};
        const ref = try pick(&inner, &mdl, lg, h, first, duplicate, null, &plan);
        mdl.batch.draw_fused = kernels;
        const got = try pick(&inner, &mdl, lg, h, first, duplicate, null, &plan);
        try model.evalAll(&.{ ref, got });
        const bytes = 2 * n * width * @sizeOf(f32);
        try std.testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(ref).?[0..bytes], mlx.mlx_array_data_uint8(got).?[0..bytes]);
        const data = mlx.mlx_array_data_float32(got).?;
        for (0..width) |j| {
            const mass = mlx.mlx_array_data_float32(store.mass[j]).?;
            for (0..m) |r| {
                const p = store.offset + 3 * (r * width + j);
                const id: usize = @intFromFloat(data[p]);
                try std.testing.expect(id >= vocab and id < 2 * vocab and id != vocab + 17);
                const weight = mass[r * vocab + id - vocab];
                try std.testing.expect(weight > 0);
                // The duplicated peer gives both halves the same scale.
                try std.testing.expectEqual(weight * data[p + 2], data[p + 1]);
            }
        }
    }
}

/// Two ranks whose peaks, masses and factors differ: each says its part of everything.
fn uneven(comptime own: f32, comptime other: f32) Gather {
    return struct {
        fn gather(x: A) !A {
            const s = mlx.gpuStream();
            defer _ = mlx.mlx_stream_free(s);
            var sc = Scope.init(std.heap.c_allocator, s);
            defer sc.deinit();
            return sc.out(try sc.concat(&.{ try sc.mul(x, try sc.f(own)), try sc.mul(x, try sc.f(other)) }, 0));
        }
    }.gather;
}

// About 24 words a row can be drawn, so another order of the sums does not move a draw to the next word.
test "dsv41_tp drawn fused: one request and groups draw the graph's words from its q, and refusals use their own rows" {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !@import("mlx_serve").mlx_device.naxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(t.allocator, s);
    defer sc.deinit();
    var mdl: model.Dsv41Model = undefined;
    mdl.s = s;
    mdl.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 5, .heads = .{
        .main_proj = undefined,
        .main_norm = undefined,
        .norm = undefined,
        .head = try sc.astype(try sc.mul(try testRows(&sc, vocab, 256), try sc.f(1.0 / 32.0)), .bfloat16),
        .embed = try testRows(&sc, 2 * vocab, 256),
        .conf = try sc.astype(try testRows(&sc, 1, 5376), .float32),
    } };
    mdl.head_part = .{ .lo = vocab, .hi = 2 * vocab, .rows = vocab, .size = 2, .lin = undefined };
    var kernels = try Kernels.init();
    defer kernels.deinit();
    const pick = @import("dspark.zig").pickScores;
    var stops: [vocab / 3]u32 = undefined;
    for (&stops, 0..) |*x, i| x.* = @intCast(vocab + 3 * i + 2);
    const every = vocab / 24 | 1;
    // One request runs the tiled form, all others the shared one. From 86 requests on the greedy triples take more than one group of the pick, also where
    // fewer draw.
    for ([_][3]usize{ .{ 1, 1, 5 }, .{ 2, 1, 5 }, .{ 3, 2, 5 }, .{ 4, 4, 5 }, .{ 9, 7, 3 }, .{ 32, 32, 5 }, .{ 33, 32, 5 }, .{ 48, 7, 5 }, .{ 64, 64, 5 }, .{ 86, 1, 2 }, .{ round.max_slots, 2, 2 }, .{ round.max_slots, round.max_slots, 2 } }) |shape| for ([_]Gather{ duplicate, uneven(1, 0.5), uneven(0.5, 1) }, [_][]const u8{ "alike", "1 : 0.5", "0.5 : 1" }) |gather, ranks| {
        const n, const m, const width = shape;
        errdefer std.debug.print("drawn fused: red at n={d} requests, m={d} drawn, width={d}, ranks {s}; greedy index i is request i/{d}, drawn index i is lane i/{d}\n", .{ n, m, width, ranks, 2 * width, 3 * width });
        var inner = Scope.init(t.allocator, s);
        defer inner.deinit();
        const rows = ci(n * width);
        const cell = try inner.arange(0, n * width * vocab);
        const spike = try inner.reshape(try inner.op2(mlx.mlx_equal, try inner.op2(mlx.mlx_remainder, cell, try inner.i(every)), try inner.i(5)), &.{ rows, vocab });
        const lg = try inner.where(spike, try inner.astype(try testRows(&inner, n * width, vocab), .float32), try inner.f(-1000));
        const h = try testRows(&inner, n * width, 5120);
        const first = try inner.arange(3, 3 + n);
        var store: drawn.Store = .{};
        defer store.clear();
        var plan: drawn.Plan = .{ .store = &store };
        for (0..m) |i| plan.add(n - m + i, .{ .key = .{ .seed = i, .start = 7 }, .temperature = 0.9 + 0.2 * @as(f32, @floatFromInt(i % 3)), .stops = &stops });
        mdl.batch = .{};
        const ref = try pick(&inner, &mdl, lg, h, first, gather, null, &plan);
        var q: [5]A = undefined;
        for (q[0..width], store.mass[0..width]) |*x, y| x.* = try inner.sub(y, try inner.f(0));
        try model.evalAll(q[0..width]);
        mdl.batch.draw_fused = kernels;
        const before = Kernels.chains;
        const got = try pick(&inner, &mdl, lg, h, first, gather, null, &plan);
        try t.expectEqual(before + 1, Kernels.chains);
        try model.evalAll(&.{ ref, got });
        const all = 2 * n * width + 3 * m * width;
        const a = mlx.mlx_array_data_float32(ref).?[0..all];
        const b = mlx.mlx_array_data_float32(got).?[0..all];
        // Greedy words and confidences, then the drawn words, their q and this rank's factor.
        try t.expectEqualSlices(f32, a[0..store.offset], b[0..store.offset]);
        for (a[store.offset..], b[store.offset..], 0..) |x, y, i| if (i % 3 == 0) try t.expectEqual(x, y) else try t.expectApproxEqRel(x, y, 1e-4);
        // Refusals of all lanes at once, their target rows out of order.
        var at: [round.max_slots]i32 = undefined;
        var coins: [round.max_slots]f32 = undefined;
        var choices: [round.max_slots]Kernels.Choice = undefined;
        for (0..m) |r| {
            at[r] = ci(m - 1 - r);
            coins[r] = (@as(f32, @floatFromInt(r)) + 0.37) / @as(f32, @floatFromInt(m));
            choices[r] = .{ @floatFromInt(at[r]), 0.75, 0, 0.5, coins[r], 0 };
        }
        const target = q[width - 1];
        const p = try inner.mul(try inner.take(target, try inner.ints(at[0..m], &.{ci(m)}), 0), try inner.f(0.75));
        const u = try inner.keep(mlx.mlx_array_new_data(&coins, &.{ ci(m), 1 }, 2, .float32));
        const want = try drawn.residual(&inner, &mdl.head_part, p, try inner.mul(store.mass[0], try inner.f(0.5)), u);
        const sent = try kernels.hostPacket(&inner, vocab, target, store.mass[0], choices[0..m]);
        try model.evalAll(&.{ want, sent });
        for (mlx.mlx_array_data_float32(want).?[0 .. 2 * m], mlx.mlx_array_data_float32(sent).?[0 .. 2 * m], 0..) |x, y, i|
            if (i % 2 == 1) try t.expectEqual(x, y) else try t.expectApproxEqRel(x, y, 1e-4);
    };
}
