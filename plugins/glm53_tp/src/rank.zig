//! One tensor rank's half of a sublayer, and the sums and gather that join the halves. A rank holds half of every
//! head, dense layer, expert and vocabulary; hyper-connections, norms, the router and the indexer are whole on each,
//! so both ranks expand the same stream and make the same choices from the same joined values.
//! copied_from: mlx-serve src/plugins/glm5_next/pair.zig and src/plugins/glm5_next/moe_fused.zig at b41c29277 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const fp8 = @import("fp8/fp8_dynamic.zig");
const router = @import("glm/router.zig");
const combine = @import("glm/combine.zig");
const glm5 = @import("glm/glm5_next.zig");
const kda = @import("glm/kda.zig");
const one_row = @import("glm/one_row.zig");
const block = @import("glm/rows.zig");
const prefetch = @import("glm/prefetch.zig");
const Draft = @import("glm/draft.zig").Draft;
const budget = @import("budget.zig");

const Array = mlx.mlx_array;

/// The trunk at this rank's widths (`trunk.c`) and the group it sums with.
pub const Rank = struct {
    trunk: *trunk.Model,
    dist: abi.DistOps,
    /// Each routed layer's router as stored, `[experts, H]`; a dense layer's slot is null.
    routers: []const Array,
    /// Null where the kit's own prompt recurrence serves.
    kda_plan: ?kda.Plan = null,
    /// Whether a decoded KDA token takes `kda_tail`.
    kda_tail: bool = false,
    /// Null where the pack carries no draft layer.
    draft: ?Draft = null,

    pub fn s(r: *const Rank) mlx.mlx_stream {
        return r.trunk.s;
    }
};

/// The widest call each of whose rows gets the words it has alone, a token's or a verified block's: what a block commits
/// is then what plain decode says.
pub const few_rows = glm5.HC_PRE_MAX_ROWS;

/// The most slots of a call.
pub const max_slots = budget.max_requests;

fn collective(r: *const Rank, g: *Graph, x: Array, comptime which: enum { sum, gather }) !Array {
    var out: abi.Array = .{};
    const f = if (which == .sum) r.dist.all_sum else r.dist.all_gather;
    const v = f(r.dist.ctx, .{ .ctx = x.ctx }, &out);
    if (!v.isOk() or out.ctx == null) {
        std.log.err("glm53_tp: the tensor {t} failed: {s}", .{ which, v.why.slice() });
        return error.Glm53TpCollective;
    }
    return g.adopt(.{ .ctx = out.ctx });
}

/// What a call of `rows` sends: a few rows' parts travel in F32 and are rounded once, so the split adds no rounding of
/// its own; a prompt's travel in BF16, half the bytes.
fn wire(rows: c_int) mlx.mlx_dtype {
    return if (rows <= few_rows) .float32 else .bfloat16;
}

/// The ranks' parts added, in BF16.
fn sum(r: *const Rank, g: *Graph, part: Array, rows: c_int) !Array {
    const full = try collective(r, g, try g.astype(part, wire(rows)), .sum);
    // The sum alone: a batch that also holds its GPU reader would keep the next span waiting for the wire.
    if (rows > few_rows) try kit.mlx_ops.asyncMany(&.{full});
    return g.astype(full, .bfloat16);
}

fn weight(l: anytype) fp8.Weight {
    return .{ .codes = l.w, .grid = l.s };
}

/// `x` `[1, S, K]` through a projection every rank holds whole, or whose rows this rank holds.
pub fn project(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    if (l.s.ctx == null) return if (r.trunk.serial_rows) block.dense(r.s(), x, l.w) else r.trunk.mm(l, x);
    if (mlx.getShape(x)[1] > few_rows) return fp8.linear(x, l.w, l.s, r.s());
    return block.tiled(r.s(), x, fp8_rows, Linear{ .r = r, .l = l });
}

/// The rows MLX's matrix kernel for few rows takes. It adds a wider product in another order, so a row's words change.
const thin_rows = 64;

/// Where the piece of a round's `rows` that starts at `from` ends. MLX adds a product of one row, of up to 5, 10 and 15 each
/// in an order of its own, so no piece has fewer rows than the narrowest round that comes here.
fn pieceEnd(from: c_int, rows: c_int) c_int {
    const left = rows - from;
    if (left <= thin_rows) return rows;
    return from + @as(c_int, if (left <= thin_rows + few_rows) thin_rows / 2 else thin_rows);
}

/// `x` `[1, S, K]` through a BF16 projection, a group's round: every row has the words it has in one of up to
/// `thin_rows`, whatever the others read. More rows than a round has are a prompt's, in one product.
pub fn thin(s: mlx.mlx_stream, x: Array, call: anytype) !Array {
    const rows = mlx.getShape(x)[1];
    if (rows <= thin_rows or rows > budget.max_rows) return call.run(x);
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    var parts: [@divExact(budget.max_rows, thin_rows)]Array = undefined;
    var n: usize = 0;
    var from: c_int = 0;
    while (from < rows) : (n += 1) {
        const end = pieceEnd(from, rows);
        parts[n] = try g.adopt(try call.run(try g.sliceAxis(x, 1, from, end)));
        from = end;
    }
    return g.escape(try g.concat(parts[0..n], 1));
}

/// `project` and the trunk's plain product as calls of `thin`.
pub const Project = struct {
    r: *const Rank,
    l: *const trunk.Linear,

    pub fn run(c: Project, x: Array) !Array {
        return project(c.r, c.l, x);
    }
};

pub const Product = struct {
    m: *const trunk.Model,
    l: *const trunk.Linear,

    pub fn run(c: Product, x: Array) !Array {
        return c.m.mm(c.l, x);
    }
};

const Head = struct {
    m: *const trunk.Model,

    pub fn run(c: Head, x: Array) !Array {
        return c.m.lmHead(x);
    }
};

const Linear = struct {
    r: *const Rank,
    l: *const trunk.Linear,

    pub fn run(c: Linear, x: Array) !Array {
        return fp8.linear(x, c.l.w, c.l.s, c.r.s());
    }
};

/// The widest block one FP8 launch decodes a weight for.
const fp8_rows = 8;

/// One dense FP8 product, or with `down` a whole clamped SwiGLU, over a few rows `[S, K]`: this rank's part of it.
const Dense = struct {
    r: *const Rank,
    w: fp8.Weight,
    up: ?fp8.Weight = null,
    down: ?fp8.Weight = null,

    pub fn run(c: Dense, x: Array) !Array {
        var g = Graph.init(std.heap.c_allocator, c.r.s());
        defer g.deinit();
        const dt = wire(mlx.getShape(x)[0]);
        const q = try g.adopt(try fp8.quantize(x, null, g.s));
        const down = c.down orelse return fp8.project(q, c.w, null, null, 0, dt, g.s);
        const mid = try g.adopt(try fp8.project(q, c.w, c.up, null, @intFromFloat(c.r.trunk.c.swiglu_limit), .bfloat16, g.s));
        return fp8.project(try g.adopt(try fp8.quantize(mid, null, g.s)), down, null, null, 0, dt, g.s);
    }

    fn part(c: Dense, g: *Graph, x: Array) !Array {
        return g.adopt(if (mlx.getShape(x)[0] > few_rows) try c.run(x) else try block.tiled(g.s, x, fp8_rows, c));
    }
};

/// `Dense` of a feed-forward's three weights.
fn mlp(r: *const Rank, w: anytype) Dense {
    return .{ .r = r, .w = weight(w.gate), .up = weight(w.up), .down = weight(w.down) };
}

/// The sparse attention's output projection over this rank's heads: its part of the sum, as it travels.
pub fn attentionOut(r: *const Rank, l: *const trunk.Linear, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const part = try (Dense{ .r = r, .w = weight(l) }).part(&g, try g.reshape(x, &.{ rows, -1 }));
    return g.escape(try g.reshape(part, &.{ 1, rows, -1 }));
}

/// A mixer's output from each rank's part of it.
pub fn join(r: *const Rank, part: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    return g.escape(try sum(r, &g, part, mlx.getShape(part)[1]));
}

/// This rank's part of a clamped SwiGLU over the packed rows `q`, dense or routed: unweighted, one row a routed slot, in
/// `dt`.
fn swiglu(r: *const Rank, g: *Graph, q: Array, routes: ?fp8.Routes, w: anytype, dt: mlx.mlx_dtype) !Array {
    const mid = try g.adopt(try fp8.project(q, weight(w.gate), weight(w.up), routes, @intFromFloat(r.trunk.c.swiglu_limit), .bfloat16, g.s));
    const qm = try g.adopt(try fp8.quantize(mid, routes, g.s));
    return g.adopt(try fp8.project(qm, weight(w.down), null, routes, 0, dt, g.s));
}

/// The dense layer or the routed experts with the shared one, over `x` `[1, S, H]`.
pub fn feedForward(r: *const Rank, lw: *const trunk.Layer, li: u32, x: Array) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(x)[1];
    const row = try g.reshape(x, &.{ rows, -1 });
    const y = switch (lw.mlp) {
        .dense => |*w| try sum(r, &g, try mlp(r, w).part(&g, row), rows),
        .moe => |*w| blk: {
            const route = w.route.sigmoid_bias;
            const k: c_int = @intCast(w.top_k);
            if (rows <= few_rows) break :blk try expertRows(r, &g, w, li, row);
            const packed_rows = try g.adopt(try fp8.quantize(row, null, g.s));
            const raw = r.routers[li];
            const picked = if (router.eligible(row, raw, k) and router.available(g.s))
                try router.fused(&g, row, raw, route.expert_bias, route.scale, fp8.promptPath(), false)
            else
                try router.stock(&g, row, w.router.w, route.expert_bias, k, route.scale);
            const routes = picked.routes orelse try fp8.Routes.initForBank(picked.ids, @intCast(w.experts), g.s);
            defer if (picked.routes == null) routes.deinit();
            // Past one GEMV launch's rows the routed and the dense layout are the same words.
            const routed = try swiglu(r, &g, packed_rows, routes, w, .float32);
            const shared = try swiglu(r, &g, packed_rows, null, &(w.shared orelse return error.MissingWeight), .float32);
            // A prompt sends one vector a token: its slots are weighed here, before the sum.
            break :blk try sum(r, &g, try g.adopt(try combine.launch(g.s, routed, picked.weights, shared, wire(rows))), rows);
        },
    };
    return g.escape(try g.reshape(y, mlx.getShape(x)));
}

/// The experts of a few rows, `[S, H]`. Every slot goes over the wire in F32 and is rounded before it is weighed, as the
/// whole model does; the next layer's input projection is read meanwhile.
fn expertRows(r: *const Rank, g: *Graph, w: anytype, li: u32, x: Array) !Array {
    const route = w.route.sigmoid_bias;
    const rows = mlx.getShape(x)[0];
    const k: c_int = @intCast(w.top_k);
    const scores = try one_row.logits(g, x, w.router.w);
    var ids: [few_rows]Array = undefined;
    var weights: [few_rows]Array = undefined;
    var out: [few_rows]Array = undefined;
    const n: usize = @intCast(rows);
    for (ids[0..n], weights[0..n], 0..) |*id, *share, i| {
        const picked = try one_row.choose(g, try g.sliceAxis(scores, 0, @intCast(i), @intCast(i + 1)), route.expert_bias, k, route.scale);
        id.* = picked.ids;
        share.* = picked.weights;
    }
    const routes = try fp8.Routes.initForBank(if (n == 1) ids[0] else try g.concat(ids[0..n], 0), @intCast(w.experts), g.s);
    defer routes.deinit();
    const routed = try swiglu(r, g, try g.adopt(try fp8.quantize(x, routes, g.s)), routes, w, .float32);
    const shared = try mlp(r, &(w.shared orelse return error.MissingWeight)).part(g, x);
    // Each row's slots, then its shared expert.
    const each = try g.concat(&.{ try g.reshape(routed, &.{ rows, k, -1 }), try g.expandDims(shared, 1) }, 1);
    const part = try g.reshape(each, &.{ rows * (k + 1), -1 });
    const full = try readAhead(r, g, li, part, try collective(r, g, part, .sum));
    for (out[0..n], weights[0..n], 0..) |*y, share, i| {
        const from = @as(c_int, @intCast(i)) * (k + 1);
        y.* = try one_row.combine(g, try g.sliceAxis(full, 0, from, from + k + 1), share);
    }
    return if (n == 1) out[0] else g.concat(out[0..n], 0);
}

/// `full`, the sum of the ranks' `part`s, held until the start of layer `li + 1`'s input projection was read.
fn readAhead(r: *const Rank, g: *Graph, li: u32, part: Array, full: Array) !Array {
    if (li + 1 >= r.trunk.layers.len or r.trunk.layers[li + 1].mixer != .kda or !mlx.streamIsGpu(g.s)) return full;
    const w = r.trunk.layers[li + 1].mixer.kda.qkv.w;
    const n = prefetch.groups(mlx.mlx_array_size(w) * 2);
    if (n == 0) return full;
    return g.adopt(try glm5.withDependency(full, &.{try g.adopt(try prefetch.read(g.s, w, part, n))}));
}

/// The rows a head reads for the last one's logits: enough that they are the words it has among every row's.
pub const tail_rows = kit.bases.kda_hybrid.host.head_tail_rows;

/// The logits `[S, V]` of a round's rows `h` `[1, S, H]`, or of a prompt's last row alone.
pub fn logits(r: *const Rank, h: Array, last: bool) !Array {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    const rows = mlx.getShape(h)[1];
    if (rows <= few_rows) {
        const read = if (last) try g.sliceAxis(h, 1, rows - 1, rows) else h;
        return g.escape(try vocabulary(r, &g, try g.adopt(try block.dense(g.s, read, try g.transpose(r.trunk.head.w, &.{ 1, 0 })))));
    }
    const read = if (last and rows > tail_rows) try g.sliceAxis(h, 1, rows - tail_rows, rows) else h;
    const head: Head = .{ .m = r.trunk };
    const part = try g.adopt(if (last) try head.run(read) else try thin(g.s, read, head));
    const held = mlx.getShape(read)[1];
    return g.escape(try vocabulary(r, &g, if (last) try g.sliceAxis(part, 1, held - 1, held) else part));
}

/// Whole rows `[S, V]` from this rank's part of the vocabulary `[1, S, V / 2]`, gathered in rank order.
pub fn vocabulary(r: *const Rank, g: *Graph, part: Array) !Array {
    const parts = try collective(r, g, part, .gather);
    return g.reshape(try g.transpose(parts, &.{ 1, 0, 2 }), &.{ mlx.getShape(part)[1], -1 });
}

test "glm53_tp: a round's rows go in products of up to 64, more rows than a round has in one" {
    const s = if (mlx.metalKernelsAvailable() and !mlx.virtualGpu()) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const Count = struct {
        n: *usize,

        pub fn run(c: @This(), x: Array) !Array {
            c.n.* += 1;
            var y = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&y, x));
            return y;
        }
    };
    for ([_][2]usize{ .{ 1, 1 }, .{ 64, 1 }, .{ 65, 2 }, .{ budget.max_rows, 4 }, .{ budget.max_rows + 1, 1 }, .{ 9000, 1 } }) |c| {
        var products: usize = 0;
        const shape = [_]c_int{ 1, @intCast(c[0]), 2 };
        const y = try g.adopt(try thin(s, try g.zeros(&shape, .bfloat16), Count{ .n = &products }));
        try std.testing.expectEqualSlices(c_int, &shape, mlx.getShape(y));
        try std.testing.expectEqual(c[1], products);
    }
}

test "glm53_tp: a round's pieces cover it in order, and none is narrower than a round that is not cut" {
    for (few_rows + 1..budget.max_rows + 1) |n| {
        const rows: c_int = @intCast(n);
        var from: c_int = 0;
        var pieces: usize = 0;
        while (from < rows) : (pieces += 1) {
            const end = pieceEnd(from, rows);
            errdefer std.debug.print("{d} rows, {d} to {d}\n", .{ rows, from, end });
            try std.testing.expect(end - from > few_rows and end - from <= thin_rows and end <= rows);
            from = end;
        }
        try std.testing.expectEqual((n + thin_rows - 1) / thin_rows, pieces);
    }
}

test "glm53_tp: a row of a round has the bits it has among 64, whatever the round's width" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(std.testing.allocator, s);
    defer g.deinit();
    const Matmul = struct {
        s: mlx.mlx_stream,
        w: Array,

        pub fn run(c: @This(), x: Array) !Array {
            var y = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_matmul(&y, x, c.w, c.s));
            return y;
        }
    };
    const key = try g.call(mlx.mlx_random_key, .{11});
    const x = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ 1, budget.max_rows, 4096 }, 3, mlx.mlx_dtype.bfloat16, 0, 1, key });
    // The narrow gates and a wide projection, in the loader's transposed view.
    for ([_]c_int{ 32, 128, 4096 }) |out| {
        const w = try g.call(mlx.mlx_random_normal, .{ &[_]c_int{ out, 4096 }, 2, mlx.mlx_dtype.bfloat16, 0, 0.0156, key });
        const call: Matmul = .{ .s = s, .w = try g.transpose(w, &.{ 1, 0 }) };
        var among: [budget.max_rows / thin_rows]Array = undefined;
        for (&among, 0..) |*y, i| y.* = try g.adopt(try call.run(try g.sliceAxis(x, 1, @intCast(i * thin_rows), @intCast((i + 1) * thin_rows))));
        const want = try g.concat(&among, 1);
        for ([_]c_int{ 17, 33, 63, 65, 66, 70, 75, 79, 80, 97, 129, 143, 160, 193, 213, 256 }) |rows| {
            errdefer std.debug.print("{d} rows to {d}\n", .{ rows, out });
            const got = try g.adopt(try thin(s, try g.sliceAxis(x, 1, 0, rows), call));
            try kit.mlx_ops.expectBitEqual(got, try g.sliceAxis(want, 1, 0, rows));
        }
    }
}
