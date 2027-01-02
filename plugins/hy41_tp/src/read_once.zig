//! For two halves of one prompt, sort slots and run the routed products once.
//! Route and project each half at its original width. Only the middle sees all rows.
const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const A = kit.mlx.mlx_array;
const Graph = ops.Graph;
const bank = @import("fast/experts.zig");
const launch = @import("fast/launch.zig");
const expert12 = @import("fast/expert12.zig");
const ff = @import("experts.zig");
const Config = @import("../config.zig").Config;

/// The most rows of a pass whose halves read the experts in one launch. Above, that launch lost 15.5 ms a prompt with one copy of the experts
/// (30 December, both Macs), and 11 / 30 / 53 ms at 4,200 / 6,200 / 16,000 new tokens
/// with a sum launch for each half, in passes of 8,192 rows (31 December, one user behind 33,200 kept; 8 / 12 / 24 ms in passes of 4,096).
const most_rows = 2560;
/// The longest pass there is, which `expert12.streams` takes too: the most for a pack without loss, whose experts are 2.7 times the bytes. At 4,000
/// rows it saved 2.0 ms of 8.8 a layer on one Mac, without the link (30 December).
const longest = bank.max_rows - 1;
/// The ranks follow the same order of sums even where a kernel declines: this hangs on the kind of the pack alone, which they share.
pub fn takes(rows: c_int, lossless: bool) bool {
    return rows <= widest(lossless);
}

fn widest(lossless: bool) c_int {
    return if (lossless) longest else most_rows;
}

/// The most rows of such a pass over the experts of `m`, 0 where they have no joint launch: each half then reads them itself.
pub fn most(cfg: *const Config, m: *const ff.Experts) c_int {
    const has = if (m.lossless != null) expert12.usable else m.gate_up.bits == 4;
    return if (has and cfg.num_experts_per_tok == bank.topk) widest(m.lossless != null) else 0;
}

test "hy41_tp read once: a pass of up to 2,560 rows, whatever the sorted tile, and without loss up to the stream's last" {
    const t = std.testing;
    for ([_]c_int{ 960, 2048, 2560, 2561, 3071, 3072, 3840, 4096, 4127, 4128, 4200, 4528, 4607, 8703, 8704 }) |rows| {
        try t.expectEqual(rows <= 2560, takes(rows, false));
        // The release's widths: the joint call takes both products by the stream, as each half's own would.
        try t.expectEqual(takes(rows, true), expert12.streams(rows * bank.topk, 512, 1536, 768, 10) and expert12.streams(rows * bank.topk, 512, 768, 1536, 10));
        try t.expectEqual(rows <= 8703, takes(rows, true));
    }
}

/// Passes of a pack without loss whose halves read a layer's experts together. `expert12.launched` counts the launches of every call.
pub var joined12: usize = 0;

/// A layer's experts in the format of their pack.
const Layer = union(enum) {
    codes: bank.Weights,
    lossless: struct { banks: *const expert12.Banks, close: @import("weights.zig").Matrix, limit: f32 },

    /// Null where this rank has no joint launch for them. The order of the sums, on which the ranks agreed, stays as it is.
    fn of(g: *const Graph, cfg: *const Config, m: *const ff.Experts) ?Layer {
        const metal = launch.ready(g.s) and most(cfg, m) > 0;
        if (m.lossless) |*banks| {
            // On the CPU MLX multiplies, however many picks a row has, and it too makes the BF16 numbers once for both halves.
            if (!metal and kit.mlx.streamIsGpu(g.s)) return null;
            return .{ .lossless = .{ .banks = banks, .close = m.close, .limit = cfg.swiglu_limit } };
        }
        return if (metal) .{ .codes = m.codes(cfg.swiglu_limit) } else null;
    }

    fn joined(w: *const Layer, g: *Graph, in: bank.Front) !?A {
        switch (w.*) {
            .codes => |*c| return bank.joined(g, c, in.low, in.beside, in.to, false),
            .lossless => |*c| {
                if (!kit.mlx.streamIsGpu(g.s)) return try ff.unpackedSum(g, c.banks, &in, c.limit);
                return expert12.joined(g, c.banks, in.low, in.beside, in.to, .{ .limit = c.limit });
            },
        }
    }

    /// `joined` of both halves' rows `low`, with a sum launch for each half.
    fn each(w: *const Layer, g: *Graph, low: A, shared: [2]A, to: bank.Route) !?[2]A {
        return switch (w.*) {
            .codes => |*c| bank.joinedEach(2, g, c, low, shared, to),
            .lossless => |*c| expert12.joinedEach(2, g, c.banks, low, shared, to, .{ .limit = c.limit }),
        };
    }

    fn close(w: *const Layer, g: *Graph, sum: A) !A {
        return switch (w.*) {
            .codes => |*c| c.close.times(g, sum, 8),
            .lossless => |*c| c.close.times(g, sum),
        };
    }
};

const Front = struct {
    low: A,
    shared: A,
    route: bank.Route,

    fn project(g: *Graph, w: *const bank.Weights, x: A, route: bank.Route) !Front {
        return .{ .low = try w.latent.times(g, x, 8), .shared = try w.shared.times(g, x, 8), .route = route };
    }

    fn from(g: *Graph, cfg: *const Config, m: *const ff.Experts, w: *const Layer, x: A) !?Front {
        const to = try ff.route(g, cfg, m, x, false);
        switch (w.*) {
            .codes => |*c| return if (bank.refusal(g.s, c, x, to.ids, to.weights) == null) try project(g, c, x, to) else null,
            .lossless => return .{ .low = try m.latent.times(g, x), .shared = try m.shared.times(g, x), .route = to },
        }
    }
};

/// Whether each half has a sum launch of its own behind the joint products. The first half's sum then waits for nothing of the second's, whose
/// shared product and sum run while the first one's crosses the link: the GPU had only the second close to do in that time. Same words. Only a
/// test turns it off.
pub var behind_send = true;
/// Calls that did.
pub var sent_first: usize = 0;

/// The rows returned to the close products stay in their original order. Sorting
/// and the inverse use the same numbering because all arrays are the parts in turn.
fn together(g: *Graph, w: *const Layer, parts: [2]Front) !?[2]A {
    var low: [2]A = undefined;
    var shared: [2]A = undefined;
    var ids: [2]A = undefined;
    var weights: [2]A = undefined;
    for (parts, 0..) |p, i| {
        low[i] = p.low;
        shared[i] = p.shared;
        ids[i] = p.route.ids;
        weights[i] = p.route.weights;
    }
    const to: bank.Route = .{ .ids = try g.concat(&ids, 0), .weights = try g.concat(&weights, 0) };
    const rows = try g.concat(&low, 0);
    var out: [2]A = undefined;
    if (if (behind_send) try w.each(g, rows, shared, to) else null) |middles| {
        for (middles, &out) |x, *o| o.* = try w.close(g, x);
        sent_first +%= 1;
    } else {
        const middle = (try w.joined(g, .{ .low = rows, .beside = try g.concat(&shared, 0), .to = to })) orelse return null;
        var at: c_int = 0;
        for (parts, &out) |p, *o| {
            const end = at + ops.shape(p.low)[0];
            o.* = try w.close(g, try g.sliceAxis(middle, 0, at, end));
            at = end;
        }
    }
    if (w.* == .lossless) {
        if (joined12 == 0) kit.log.info("hy41_tp: experts at 12 bits: first read once for two halves, {d} rows\n", .{ops.shape(rows)[0]});
        joined12 += 1;
    }
    return out;
}

/// Null asks the caller to keep the separate expert paths. No collective here:
/// a rank that declines a kernel still meets the peer at exactly the same sums.
pub fn products(g: *Graph, cfg: *const Config, m: *const ff.Experts, x: A, y: A) !?[2]A {
    if (!takesHalves(ops.shape(x)[0], ops.shape(y)[0])) return null;
    const w = Layer.of(g, cfg, m) orelse return null;
    const a = (try Front.from(g, cfg, m, &w, x)) orelse return null;
    // Hand A over before a reader of B's sum can make the GPU wait for it.
    try ops.asyncMany(&.{ a.low, a.shared, a.route.ids, a.route.weights });
    const b = (try Front.from(g, cfg, m, &w, y)) orelse return null;
    const pair = (try together(g, &w, .{ a, b })) orelse return null;
    if (ff.watch) |watch| {
        try watch(a.route.ids);
        try watch(b.route.ids);
    }
    return pair;
}

pub fn takesHalves(a: c_int, b: c_int) bool {
    return a > bank.planned and b > bank.planned;
}

test "hy41_tp read once: halves of a pass from 960 rows on are both past the round's plan" {
    for ([_][2]c_int{ .{ 512, 448 }, .{ 512, 488 }, .{ 768, 732 }, .{ 1024, 976 }, .{ 1280, 1220 }, .{ 2048, 1952 } }) |cut| {
        try std.testing.expect(takesHalves(cut[0], cut[1]) and takesHalves(cut[1], cut[0]));
    }
    try std.testing.expect(!takesHalves(bank.planned, 512) and !takesHalves(512, bank.planned));
}

test "hy41_tp gpu read once: combined sorted products keep every BF16 word of both closes" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    const single = @import("fast/expert_blocks.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, kit.mlx.gpuStream());
    defer root.deinit();
    const w = try timing.expertsOf(&root, 4);
    // The wider joins must read the blocks. A silent fallback would multiply by zeros.
    var blocked = w;
    blocked.blocks = .{ .gate_up = try bank.inBlocks(&root, w.gate_up), .down = try bank.inBlocks(&root, w.down) };
    blocked.gate_up = try tk.blank(&root, &.{ 512, 2, 768 }, 1536, 4);
    blocked.down = try tk.blank(&root, &.{ 512, 1536 }, 768, 4);
    var prng = std.Random.DefaultPrng.init(42);
    // Include both changes of tile (3,072 gate/up, 3,840 down), odd cuts and a merged tail.
    for ([_][2]c_int{
        .{ 768, 768 },   .{ 1024, 1024 }, .{ 1021, 1027 }, .{ 1151, 1150 }, .{ 1280, 1280 },
        .{ 1533, 1539 }, .{ 1853, 1860 }, .{ 1920, 1920 }, .{ 2048, 2048 }, .{ 2112, 2088 },
        .{ 3069, 3075 }, .{ 4096, 4096 }, .{ 4349, 4354 }, .{ 4352, 4352 },
    }) |sizes| {
        var g = root.scope();
        defer g.deinit();
        const rows = sizes[0] + sizes[1];
        // At 4200 compare against two streamed halves.
        // Elsewhere keep the native kit reference, including at the last merged tail.
        const apart = if (rows == 4200) blocked else w;
        const calls = single.streamed_calls;
        var front: [2]Front = undefined;
        var want: [2]A = undefined;
        for (sizes, &front, &want) |n, *f, *ref| {
            const ids = try g.a.alloc([bank.topk]u32, @intCast(n));
            defer g.a.free(ids);
            _ = timing.picks(prng.random(), ids, @intCast(n));
            const to: bank.Route = .{
                .ids = try g.fromSlice(u32, @as([*]const u32, @ptrCast(ids.ptr))[0 .. ids.len * bank.topk], &.{ n, bank.topk }),
                .weights = try timing.normal(&g, &.{ n, bank.topk }, .float32, 0.2),
            };
            const x = try timing.normal(&g, &.{ n, 3072 }, .bfloat16, 0.03);
            ref.* = (try bank.half(&g, &apart, x, to, false)) orelse return error.Declined;
            try ops.eval(ref.*);
            f.* = try Front.project(&g, &w, x, to);
        }
        if (rows == 4200) try std.testing.expectEqual(calls + 4, single.streamed_calls);
        const source = if (rows > most_rows) &blocked else &w;
        defer behind_send = true;
        for ([_]bool{ false, true }) |each| {
            behind_send = each;
            const before = sent_first;
            const streams = single.streamed_calls;
            const got = (try together(&g, &.{ .codes = source.* }, front)) orelse return error.Declined;
            if (rows > most_rows) try std.testing.expectEqual(streams + @as(usize, if (rows <= 8703) 2 else 0), single.streamed_calls);
            try std.testing.expectEqual(before + @intFromBool(each), sent_first);
            // B's first: A must not lean on having been made before it.
            for ([_]usize{ 1, 0 }) |i| try std.testing.expectEqualSlices(u16, try tk.words(&g, want[i]), try tk.words(&g, got[i]));
        }
    }
}

/// A rank's bank, with random signs and mantissas and one outlier (zero at input 0) in every row.
fn testBank12(g: *Graph, comptime rows: c_int, comptime k: c_int) !expert12.Bank {
    const blocks = [_]c_int{ 512, @divExact(rows, 32), @divExact(k, 64) };
    const shape = blocks ++ [_]c_int{2048};
    const count = 512 * rows;
    var codes: [blocks[2] * 1024]u32 = @splat(0);
    for (0..32) |i| codes[32 * i] = 15;
    const exps = try g.astype(try g.fromSlice(u32, &codes, &.{ blocks[2], 1024 }), .uint8);
    const b: expert12.Bank = .{
        .sign_mant = try g.call(kit.mlx.mlx_random_bits, .{ &shape, shape.len, @as(c_int, 1), A{} }),
        .exps = try g.contiguous(try g.broadcast(exps, &(blocks ++ [_]c_int{1024}))),
        .offsets = try g.arange(0, @floatFromInt(count + 1), 1, .uint32),
        .cols = try g.concat(&.{ try g.zeros(&.{count}, .uint32), try g.fromSlice(u32, &.{k}, &.{1}) }, 0),
        .escapes = try g.zeros(&.{count + 1}, .bfloat16),
        .base = 121,
    };
    try ops.evalMany(&.{ b.sign_mant, b.exps, b.offsets, b.cols, b.escapes });
    return b;
}

test "hy41_tp gpu read once: one 12-bit stream launch keeps every BF16 word of both closes" {
    const tk = @import("fast/testkit.zig");
    const timing = @import("fast/timing.zig");
    const order = @import("rows.zig");
    try tk.needNax();
    var root = Graph.init(std.testing.allocator, kit.mlx.gpuStream());
    defer root.deinit();
    var cfg: Config = undefined;
    cfg.num_experts_per_tok = bank.topk;
    cfg.routed_scaling_factor = 3.998;
    cfg.swiglu_limit = 10;
    const k = 1536;
    const n = 768;
    const hidden = 3072;
    const narrow = try timing.normal(&root, &.{ 512, hidden }, .bfloat16, 0.02);
    const m: ff.Experts = .{
        .router = try root.astype(narrow, .float32),
        .narrow = narrow,
        .bias = try timing.normal(&root, &.{512}, .float32, 0.05),
        .latent = .{ .w = try timing.normal(&root, &.{ k, hidden }, .bfloat16, 0.02) },
        .shared = .{ .w = try timing.normal(&root, &.{ 2 * n, hidden }, .bfloat16, 0.02) },
        .close = .{ .w = try timing.normal(&root, &.{ hidden, k + n }, .bfloat16, 0.02) },
        .gate_up = .{ .w = .{} },
        .down = .{ .w = .{} },
        .blocks = null,
        .lossless = .{ .gate_up = try testBank12(&root, 2 * n, k), .down = try testBank12(&root, k, n) },
    };
    // Smallest pass, both sides of the loader change, odd cuts, the 4-bit pack's last, past 128 slots an expert and the longest merged pass.
    const tokens: [4352]order.Token = undefined;
    for ([_][2]c_int{ .{ 512, 448 }, .{ 767, 769 }, .{ 1021, 1027 }, .{ 1280, 1280 }, .{ 2048, 2079 }, .{ 2112, 2088 }, .{ 4352, 4351 } }) |sizes| {
        errdefer std.debug.print("12-bit halves {d} + {d}\n", .{ sizes[0], sizes[1] });
        var g = root.scope();
        defer g.deinit();
        const calls = expert12.launched.stream;
        const joins = joined12;
        var inputs: [2]A = undefined;
        var want: [2]A = undefined;
        for (sizes, &inputs, &want) |r, *x, *y| {
            x.* = try timing.normal(&g, &.{ r, hidden }, .bfloat16, 1);
            var batch: order.Rows = undefined;
            batch.tokens = tokens[0..@intCast(r)];
            batch.users = 1;
            batch.large = false;
            y.* = try ff.experts(&g, &cfg, &m, x.*, &batch);
            try ops.eval(y.*);
        }
        try std.testing.expectEqual(calls + 2, expert12.launched.stream);
        try std.testing.expectEqual(joins, joined12);
        defer behind_send = true;
        for ([_]bool{ false, true }, 1..) |each, times| {
            behind_send = each;
            const before = sent_first;
            const pair = (try products(&g, &cfg, &m, inputs[0], inputs[1])) orelse return error.Declined;
            // B's first: A must not lean on having been made before it.
            for ([_]usize{ 1, 0 }) |i| try std.testing.expectEqualSlices(u16, try tk.words(&g, want[i]), try tk.words(&g, pair[i]));
            try std.testing.expectEqual(before + @intFromBool(each), sent_first);
            try std.testing.expectEqual(calls + 2 + times, expert12.launched.stream);
            try std.testing.expectEqual(joins + times, joined12);
        }
    }
}
