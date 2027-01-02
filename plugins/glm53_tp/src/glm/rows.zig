//! The projections and attention of a verified block: all its rows in one launch, each row with the words of its own
//! one-row call.
//! copied_from: mlx-serve src/plugins/glm5_next/{verify_rows,bf16_rows,joined_rows,sparse_rows}.zig at b41c29277
//! (trimmed).
const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const trunk = kit.bases.kda_hybrid.trunk;
const block = @import("../fp8/block.zig");
const glm5 = @import("glm5_next.zig");
const Array = mlx.mlx_array;
const Kernel = mlx.mlx_fast_metal_kernel;

pub const max_rows = glm5.HC_PRE_MAX_ROWS;
pub const dense_source = @embedFile("kernels/bf16_rows.metal");
pub const heads_source = @embedFile("kernels/join_heads.metal");
pub const narrow_source = @embedFile("kernels/join_narrow.metal");
pub const inputs: []const [*:0]const u8 = &.{ "x", "weight" };
pub const narrow_inputs: []const [*:0]const u8 = &.{ "x", "wz", "wa", "wb" };
var dense_kernel: ?Kernel = null;
var heads_kernel: ?Kernel = null;
var narrow_kernel: ?Kernel = null;

/// `call.run` over the rows of `x` `[.., S, K]` in one or two widths of a power of two up to `limit`, zero rows added:
/// the kernels are compiled for a width each. The rows are cut before `run`, which may interleave them.
pub fn tiled(s: mlx.mlx_stream, x: Array, limit: c_int, call: anytype) !Array {
    const sh = mlx.getShape(x);
    const axis = sh.len - 2;
    const rows = sh[axis];
    std.debug.assert(rows >= 1 and rows <= max_rows and (limit == 8 or limit == 16));
    if (rows <= limit and std.math.isPowerOfTwo(@as(u32, @intCast(rows)))) return call.run(x);
    var g = Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    var parts: [2]Array = undefined;
    var start: c_int = 0;
    for (&parts) |*part| {
        const live = @min(limit, rows - start);
        const width = std.math.ceilPowerOfTwoAssert(u32, @intCast(live));
        const pad = @as(c_int, @intCast(width)) - live;
        const span = if (live == rows) x else try g.sliceAxis(x, axis, start, start + live);
        const input = if (pad == 0) span else try g.padAxis(span, @intCast(axis), 0, pad);
        const y = try g.adopt(try call.run(input));
        part.* = if (pad == 0) y else try g.sliceAxis(y, axis, 0, live);
        if (live == rows) return g.escape(part.*);
        start += live;
    }
    return g.escape(try g.concat(&parts, @intCast(axis)));
}

fn config(grid: [3]c_int, group: c_int, shape: []const c_int, ints: []const struct { [*:0]const u8, c_int }) !mlx.mlx_fast_metal_kernel_config {
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, grid[0], grid[1], grid[2]));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, group, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, .bfloat16));
    for (ints) |arg| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, arg[0], arg[1]));
    return c;
}

pub fn threadsPerOutput(rows: usize) c_int {
    return if (rows <= 4) 8 else if (rows <= 8) 16 else 32;
}

/// MLX changes the order of a row's sum for a short K and splits K for few outputs.
pub fn denseServes(k: usize, n: usize) bool {
    return n >= 4096 and n % 32 == 0 and k >= 128 and k % 128 == 0 and k < 16 * n and k <= std.math.maxInt(u32) / n;
}

pub const Dense = struct {
    s: mlx.mlx_stream,
    wt: Array,

    pub fn run(c: Dense, x: Array) !Array {
        const sh = mlx.getShape(x);
        const r = sh[sh.len - 2];
        const w = mlx.getShape(c.wt);
        const shape = [_]c_int{ 1, r, w[1] };
        const cfg = try config(.{ w[1] * threadsPerOutput(@intCast(r)), 1, 1 }, 256, shape[3 - sh.len ..], &.{ .{ "R", r }, .{ "K", w[0] }, .{ "N", w[1] } });
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        // Undo the loader's transpose view: MLX copies an input that is not contiguous.
        var g = Graph.init(std.heap.c_allocator, c.s);
        defer g.deinit();
        const k = try block.kernel(&dense_kernel, "glm53tp_bf16_rows", inputs, "out", dense_source, "");
        return block.applyKernel(k, cfg, &.{ x, try g.transpose(c.wt, &.{ 1, 0 }) }, c.s);
    }

    fn one(c: Dense, x: Array) anyerror!Array {
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_matmul(&y, x, c.wt, c.s));
        return y;
    }

    fn serves(c: Dense, x: Array) bool {
        const sh = mlx.getShape(x);
        const w = mlx.getShape(c.wt);
        return mlx.streamIsGpu(c.s) and sh[sh.len - 2] > 1 and (sh.len == 2 or (sh.len == 3 and sh[0] == 1)) and
            mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(c.wt) == .bfloat16 and denseServes(@intCast(w[0]), @intCast(w[1]));
    }
};

/// Up to 16 rows `x` `[.., S, K]` times the transposed weight `wt` `[K, N]`.
pub fn dense(s: mlx.mlx_stream, x: Array, wt: Array) !Array {
    const c: Dense = .{ .s = s, .wt = wt };
    return if (c.serves(x)) tiled(s, x, max_rows, c) else kit.bases.blocks.linear.eachRows(x, 1, s, c, Dense.one);
}

fn isDense(l: *const trunk.Linear, shape: []const c_int) bool {
    return l.s.ctx == null and mlx.mlx_array_dtype(l.w) == .bfloat16 and std.mem.eql(c_int, mlx.getShape(l.w), shape);
}

/// A KDA layer's three narrow gate projections `z`, `a` and `b` of the rows `x` `[1, S, H]`; null at other widths than
/// the kernel's.
pub fn gates(g: *Graph, x: Array, la: *const trunk.Kda) !?[3]Array {
    if (!mlx.streamIsGpu(g.s) or mlx.mlx_array_dtype(x) != .bfloat16 or !isDense(&la.z, &.{ 4096, 128 }) or !isDense(&la.a, &.{ 4096, 128 }) or !isDense(&la.b, &.{ 4096, 32 })) return null;
    var w: [3]Array = undefined;
    for (&w, [_]Array{ la.z.w, la.a.w, la.b.w }) |*to, from| to.* = try g.transpose(from, &.{ 1, 0 });
    const rows = mlx.getShape(x)[1];
    const k = try block.kernel(&narrow_kernel, "glm53tp_join_narrow", narrow_inputs, "out", narrow_source, "");
    var parts: [2][3]Array = undefined;
    for (&parts, 0..) |*part, i| {
        const start: c_int = @intCast(8 * i);
        const size = @min(8, rows - start);
        const cfg = try config(.{ 72 * 256, 1, 1 }, 256, &.{size * 288}, &.{.{ "R", size }});
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const input = if (size == rows) x else try g.sliceAxis(x, 1, start, start + size);
        part.* = try splitGates(g, try g.adopt(try block.applyKernel(k, cfg, &.{ input, w[0], w[1], w[2] }, g.s)), size);
        if (size == rows) return part.*;
    }
    var out: [3]Array = undefined;
    for (&out, parts[0], parts[1]) |*y, first, rest| y.* = try g.concat(&.{ first, rest }, 1);
    return out;
}

/// The kernel writes one projection after the other, so each is a contiguous view.
fn splitGates(g: *Graph, out: Array, rows: c_int) ![3]Array {
    var parts: [3]Array = undefined;
    var start: c_int = 0;
    for (&parts, [_]c_int{ 128, 128, 32 }) |*part, width| {
        const end = start + rows * width;
        part.* = try g.reshape(try g.sliceAxis(out, 0, start, end), &.{ 1, rows, width });
        start = end;
    }
    return parts;
}

/// Every head's rows `x` `[S, h, K]` times that head's own weight `w` `[h, N, K]`: `[S, h, N]`.
pub fn heads(g: *Graph, x: Array, w: Array) anyerror!Array {
    const ws = mlx.getShape(w);
    const h, const n, const k = ws[0..3].*;
    const rows = mlx.getShape(x)[0];
    if (rows > max_rows) return g.concat(&.{ try heads(g, try g.sliceAxis(x, 0, 0, max_rows), w), try heads(g, try g.sliceAxis(x, 0, max_rows, rows), w) }, 0);
    const fits = h == 32 and ((k == 256 and n == 512) or (k == 512 and n == 256));
    if (rows > 1 and fits and mlx.streamIsGpu(g.s) and mlx.mlx_array_dtype(x) == .bfloat16 and mlx.mlx_array_dtype(w) == .bfloat16) {
        const kernel = try block.kernel(&heads_kernel, "glm53tp_join_heads", inputs, "out", heads_source, "");
        const cfg = try config(.{ n * threadsPerOutput(@intCast(rows)), 32, 1 }, 128, &.{ rows, 32, n }, &.{ .{ "R", rows }, .{ "K", k }, .{ "N", n } });
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        return g.adopt(try block.applyKernel(kernel, cfg, &.{ x, w }, g.s));
    }
    const wt = try g.transpose(w, &.{ 0, 2, 1 });
    var parts: [max_rows]Array = undefined;
    const each = parts[0..@intCast(rows)];
    for (each, 0..) |*part, i| {
        const r: c_int = @intCast(i);
        part.* = try g.reshape(try g.matmul(try g.reshape(try g.sliceAxis(x, 0, r, r + 1), &.{ h, 1, k }), wt), &.{ 1, h, n });
    }
    return if (rows == 1) each[0] else g.concat(each, 0);
}

/// Whether MLX's product of one query's weights with 512-wide keys takes the same path for each of `rows` queries from
/// `pos` on, and for all at once: on NAX it splits K at 1025 keys and otherwise at 2049, for up to 512 outputs, 16 rows.
pub fn samePath(pos: c_int, rows: c_int) bool {
    const end = pos + rows;
    return rows <= max_rows and (end <= 1024 or (pos >= 1024 and end <= 2048));
}

/// The queries `q` `[S, h, r]` of the last S rows of `keys` `[1, T, r]`, each over the rows up to its own: `[S, h, r]`.
pub fn attend(g: *Graph, q: Array, keys: Array, scale: f32) !Array {
    const rows, const h, const r = mlx.getShape(q)[0..3].*;
    const end = mlx.getShape(keys)[1];
    const together = rows > 1 and h == 32 and r == 512 and mlx.mlx_array_dtype(keys) == .bfloat16 and samePath(end - rows, rows) and
        mlx.streamIsGpu(g.s) and kit.mlx_device.naxAvailable();
    if (together) {
        const all = try g.reshape(keys, &.{ end, r });
        const weights = try causalWeights(g, q, all, scale);
        return g.reshape(try g.matmul(try g.reshape(weights, &.{ rows * h, end }), all), &.{ rows, h, r });
    }
    var parts: [max_rows]Array = undefined;
    const each = parts[0..@intCast(rows)];
    for (each, 0..) |*part, index| {
        const i: c_int = @intCast(index);
        const query = try g.reshape(try g.sliceAxis(q, 0, i, i + 1), &.{ 1, h, 1, r });
        part.* = try g.adopt(try glm5.latentAttendFolded(g.s, query, try g.sliceAxis(keys, 1, 0, end - rows + i + 1), null, scale));
    }
    return g.reshape(if (rows == 1) each[0] else try g.concat(each, 0), &.{ rows, h, r });
}

/// The rows a score product takes at once: for up to 64 outputs MLX's NAX kernel computes each 32 of them on their own,
/// so a row's 32 heads get the words they have alone.
const score_rows = 2;

/// The weights `[S, h, T]` of the queries `q` `[S, h, r]` of the last S rows of `keys` `[T, r]`, zeros behind a query's
/// own row. A later key's score is the lowest there is: it adds nothing to the softmax, as the end of a short row does.
fn causalWeights(g: *Graph, q: Array, keys: Array, scale: f32) !Array {
    const rows, const h, const r = mlx.getShape(q)[0..3].*;
    const end = mlx.getShape(keys)[0];
    const turned = try g.transpose(keys, &.{ 1, 0 });
    const scaled = try g.mulScalar(q, scale);
    var parts: [max_rows / score_rows]Array = undefined;
    var n: usize = 0;
    var from: c_int = 0;
    while (from < rows) : (from += score_rows) {
        const to = @min(rows, from + score_rows);
        parts[n] = try g.matmul(try g.reshape(try g.sliceAxis(scaled, 0, from, to), &.{ (to - from) * h, r }), turned);
        n += 1;
    }
    const scores = try g.reshape(try g.concat(parts[0..n], 0), &.{ rows, h, end });
    const last = try g.reshape(try g.arange(@floatFromInt(end - rows), @floatFromInt(end), 1, .int32), &.{ rows, 1, 1 });
    const later = try g.greater(try g.reshape(try g.arange(0, @floatFromInt(end), 1, .int32), &.{ 1, 1, end }), last);
    return masked(g, scores, later);
}

/// The softmax of `scores` `[S, h, W]` without the keys that `out` `[S, 1, W]` names.
fn masked(g: *Graph, scores: Array, out: Array) !Array {
    return g.softmax(try g.where(out, try g.scalarLike(scores, -std.math.inf(f32)), scores), -1, true);
}

/// The keys one row picks: 512 pools of four and an unfinished pool's rows.
const picks = 2051;

/// The queries `q` `[S, h, r]`, each over the rows of `latent` `[1, 1, T, r]` its `ids` `[1, S, W]` name (-1: none):
/// `[S, h, r]`.
pub fn attendPicked(g: *Graph, q: Array, latent: Array, ids: Array, scale: f32) !Array {
    const rows, const h, const r = mlx.getShape(q)[0..3].*;
    const wide = mlx.getShape(ids)[2];
    if (rows > 1 and h == 32 and r == 512 and wide == picks and mlx.mlx_array_dtype(latent) == .bfloat16 and mlx.streamIsGpu(g.s) and kit.mlx_device.naxAvailable()) {
        const a = try operands(g, q, latent, ids, scale);
        return sumParts(g, try splitParts(g, a.weights, a.keys));
    }
    var parts: [max_rows]Array = undefined;
    const each = parts[0..@intCast(rows)];
    for (each, 0..) |*part, index| {
        const i: c_int = @intCast(index);
        const query = try g.reshape(try g.sliceAxis(q, 0, i, i + 1), &.{ 1, h, 1, r });
        const y = try g.adopt(try glm5.sparseLatentAttention(g.s, query, latent, try g.sliceAxis(ids, 1, i, i + 1), scale, 1));
        part.* = try g.reshape(y, &.{ 1, h, r });
    }
    return if (rows == 1) each[0] else g.concat(each, 0);
}

/// One gather for every row; each product sees one query, as it does alone.
fn operands(g: *Graph, q: Array, latent: Array, ids: Array, scale: f32) !struct { weights: Array, keys: Array } {
    const rows = mlx.getShape(q)[0];
    const r = mlx.getShape(q)[2];
    const wide = mlx.getShape(ids)[2];
    const each = try g.reshape(ids, &.{ rows, wide });
    const safe = try g.maximum(each, try g.adopt(mlx.mlx_array_new_int(0)));
    const none = try g.reshape(try g.less(each, try g.adopt(mlx.mlx_array_new_int(0))), &.{ rows, 1, wide });
    const keys = try g.take(try g.reshape(latent, &.{ -1, r }), safe, 0);
    const turned = try g.transpose(keys, &.{ 0, 2, 1 });
    const scaled = try g.mulScalar(q, scale);
    var parts: [max_rows]Array = undefined;
    const scores = parts[0..@intCast(rows)];
    for (scores, 0..) |*part, index| {
        const i: c_int = @intCast(index);
        part.* = try g.matmul(try g.sliceAxis(scaled, 0, i, i + 1), try g.sliceAxis(turned, 0, i, i + 1));
    }
    return .{ .weights = try masked(g, try g.concat(scores, 0), none), .keys = keys };
}

pub const split_source = @embedFile("kernels/sparse_split.metal");
pub const sum_source = @embedFile("kernels/sparse_sum.metal");
pub const split_inputs: []const [*:0]const u8 = &.{ "weights", "keys" };
pub const sum_inputs: []const [*:0]const u8 = &.{ "partials", "parts" };
var split_kernel: ?Kernel = null;
var sum_kernel: ?Kernel = null;
var split_header: ?[:0]const u8 = null;

/// MLX's NAX tiles, then its product loop over them.
pub fn splitHeader() ![:0]const u8 {
    const h = split_header orelse try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &.{ try kit.blocks.qmm.lane_qmm.prefillHeader(), @embedFile("kernels/sparse_split_header.metal") }, 0);
    split_header = h;
    return h;
}

/// Each row's weights times its keys in MLX's two K partitions, F32.
pub fn splitParts(g: *Graph, weights: Array, keys: Array) !Array {
    const rows = mlx.getShape(weights)[0];
    const k = try block.kernel(&split_kernel, "glm53tp_sparse_split", split_inputs, "out", split_source, (try splitHeader()).ptr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * 32, 2, 2 * rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 2, 2));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, 2, 32, 512 }, 4, .float32));
    return g.adopt(try block.applyKernel(k, cfg, &.{ weights, keys }, g.s));
}

pub fn sumParts(g: *Graph, partials: Array) !Array {
    const rows = mlx.getShape(partials)[0];
    const k = try block.kernel(&sum_kernel, "glm53tp_sparse_sum", sum_inputs, "out", sum_source, "");
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 512, 32, rows));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, 32, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ rows, 32, 512 }, 3, .bfloat16));
    return g.adopt(try block.applyKernel(k, cfg, &.{ partials, try g.fromSlice(i32, &.{2}, &.{1}) }, g.s));
}

const t = std.testing;
const fp8 = @import("../fp8/fp8_dynamic.zig");

test "glm53_tp: verify tiles cover the input once and discard only zero padding" {
    const Recorder = struct {
        widths: [2]c_int = .{ 0, 0 },
        count: usize = 0,
        remaining: usize,
        s: mlx.mlx_stream,
        fn run(c: *@This(), x: Array) !Array {
            const sh = mlx.getShape(x);
            c.widths[c.count] = sh[sh.len - 2];
            c.count += 1;
            try mlx.check(mlx.mlx_array_eval(x));
            const values = mlx.mlx_array_data_float32(x).?[0..mlx.mlx_array_size(x)];
            const live = @min(values.len, c.remaining);
            try t.expect(std.mem.allEqual(f32, values[live..], 0));
            c.remaining -= live;
            var g = Graph.init(t.allocator, c.s);
            defer g.deinit();
            return g.escape(x);
        }
    };
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    var data: [32]f32 = undefined;
    for (&data, 1..) |*x, i| x.* = @floatFromInt(i);
    for (1..17) |r| {
        const n: c_int = @intCast(r);
        const x = try g.fromSlice(f32, data[0 .. r * 2], &.{ 1, n, 2 });
        for ([_]c_int{ 8, 16 }) |limit| {
            var c: Recorder = .{ .s = s, .remaining = r * 2 };
            const y = try g.adopt(try tiled(s, x, limit, &c));
            try t.expectEqual(0, c.remaining);
            const w = [_]c_int{ 0, 1, 2, 4, 4, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16 };
            try t.expectEqual([2]c_int{ @min(w[r], limit), w[r -| @as(usize, @intCast(limit))] }, c.widths);
            try t.expectEqualSlices(c_int, mlx.getShape(x), mlx.getShape(y));
            try mlx.check(mlx.mlx_array_eval(y));
            try t.expectEqualSlices(f32, data[0 .. r * 2], mlx.mlx_array_data_float32(y).?[0 .. r * 2]);
        }
    }
}

fn words(x: Array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(x));
    try kit.testing.kernel_contract.metal.latched();
    const n = mlx.mlx_array_size(x);
    return switch (mlx.mlx_array_dtype(x)) {
        .bfloat16 => std.mem.sliceAsBytes(mlx.mlx_array_data_bfloat16(x).?[0..n]),
        .float32 => std.mem.sliceAsBytes(mlx.mlx_array_data_float32(x).?[0..n]),
        else => error.InvalidFp8Projection,
    };
}

fn randomWeight(g: *Graph, rng: std.Random, k: c_int, n: c_int) !fp8.Weight {
    const codes = try t.allocator.alloc(u8, @intCast(k * n));
    defer t.allocator.free(codes);
    rng.bytes(codes);
    for (codes) |*v| if (v.* & 127 == 127) {
        v.* ^= 1;
    };
    const scales = try t.allocator.alloc(f32, codes.len / (128 * 128));
    defer t.allocator.free(scales);
    for (scales) |*v| v.* = 0.0001 + 0.001 * rng.float(f32);
    return .{
        .codes = try g.adopt(mlx.mlx_array_new_data(codes.ptr, &.{ n, k }, 2, .uint8)),
        .grid = try g.fromSlice(f32, scales, &.{ @divExact(n, 128), @divExact(k, 128) }),
    };
}

const Product = struct {
    s: mlx.mlx_stream,
    w: fp8.Weight,
    up: ?fp8.Weight,
    dtype: mlx.mlx_dtype,

    fn run(c: Product, x: Array) !Array {
        const q = try fp8.quantize(x, null, c.s);
        defer _ = mlx.mlx_array_free(q);
        return fp8.project(q, c.w, c.up, null, if (c.up != null) 10 else 0, c.dtype, c.s);
    }
};

test "glm53_tp: verify FP8 tiles match one call and serial words at all eight rank shapes" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var prng = std.Random.DefaultPrng.init(5116);
    const rng = prng.random();
    const Shape = struct { c_int, c_int, mlx.mlx_dtype, bool };
    for ([_]Shape{
        .{ 4096, 1024, .bfloat16, true },  .{ 1024, 4096, .float32, false },
        .{ 4096, 6144, .bfloat16, true },  .{ 6144, 4096, .float32, false },
        .{ 4096, 1536, .bfloat16, false }, .{ 4096, 512, .bfloat16, false },
        .{ 1536, 8192, .bfloat16, false }, .{ 8192, 4096, .float32, false },
    }) |shape| {
        const k, const n, const dtype, const gate = shape;
        var g = Graph.init(t.allocator, s);
        defer g.deinit();
        const c: Product = .{ .s = s, .w = try randomWeight(&g, rng, k, n), .up = if (gate) try randomWeight(&g, rng, k, n) else null, .dtype = dtype };
        const data = try t.allocator.alloc(f32, @intCast(16 * k));
        defer t.allocator.free(data);
        for (data) |*v| v.* = rng.floatNorm(f32);
        const x = try g.astype(try g.fromSlice(f32, data, &.{ 16, k }), .bfloat16);
        var parts: [16]Array = undefined;
        for (&parts, 0..) |*part, i| {
            const r: c_int = @intCast(i);
            part.* = try g.adopt(try c.run(try g.sliceAxis(x, 0, r, r + 1)));
        }
        const ref = try words(try g.concat(&parts, 0));
        for (2..17) |width| {
            var step = g.scope();
            defer step.deinit();
            const input = try step.sliceAxis(x, 0, 0, @intCast(width));
            const whole = try step.adopt(try c.run(input));
            const split = try step.adopt(try tiled(s, input, 8, c));
            const want = ref[0 .. width * (ref.len / 16)];
            try t.expectEqualSlices(u8, want, try words(whole));
            try t.expectEqualSlices(u8, want, try words(split));
        }
        const shifted = try g.adopt(try tiled(s, try g.sliceAxis(x, 0, 1, 14), 8, c));
        try t.expect(!std.mem.eql(u8, ref[0 .. 13 * (ref.len / 16)], try words(shifted)));
    }
}

test "glm53_tp: joined attention stays on one MLX path" {
    for (1..17) |width| {
        for ([_]usize{ 1024, 2048 }) |limit| {
            for (limit - 16..limit + 17) |pos| {
                const end = pos + width;
                const same = end <= 1024 or (pos >= 1024 and end <= 2048);
                try t.expectEqual(same, samePath(@intCast(pos), @intCast(width)));
            }
        }
    }
}

fn halves(x: Array) ![]const u16 {
    return @alignCast(std.mem.bytesAsSlice(u16, try words(x)));
}

test "glm53_tp: joined attention matches causal MLX rows and rejects a future key" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var root = Graph.init(t.allocator, s);
    defer root.deinit();
    const data = try t.allocator.alloc(f32, 2064 * 512);
    defer t.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(5378);
    for (data) |*v| v.* = rng.random().floatNorm(f32);
    const cache = try root.astype(try root.fromSlice(f32, data, &.{ 1, 2064, 512 }), .bfloat16);
    const queries = data[0 .. 16 * 32 * 512];
    for (queries) |*v| v.* = rng.random().floatNorm(f32);
    const q = try root.astype(try root.fromSlice(f32, queries, &.{ 16, 32, 512 }), .bfloat16);
    for (1..17) |width| {
        const rows: c_int = @intCast(width);
        for ([_]c_int{ 600, 1024 - rows, 1023, 1024, 1700, 2048 - rows, 2047, 2048 }) |pos| {
            var g = root.scope();
            defer g.deinit();
            var parts: [16]Array = undefined;
            for (parts[0..width], 0..) |*part, i| {
                const r: c_int = @intCast(i);
                const keys = try g.sliceAxis(cache, 1, 0, pos + r + 1);
                part.* = try g.adopt(try glm5.latentAttendFolded(s, try g.reshape(try g.sliceAxis(q, 0, r, r + 1), &.{ 1, 32, 1, 512 }), keys, null, 0.0625));
            }
            const ref = try halves(try g.concat(parts[0..width], 0));
            const input = try g.sliceAxis(q, 0, 0, rows);
            const keys = try g.sliceAxis(cache, 1, 0, pos + rows);
            const got = try attend(&g, input, keys, 0.0625);
            try t.expectEqualSlices(u16, ref, try halves(got));
            if (width == 7 and pos == 1700) {
                const future = try g.sliceAxis(keys, 1, 0, pos + 2);
                const bad = try halves(try g.adopt(try glm5.latentAttendFolded(s, try g.reshape(try g.sliceAxis(input, 0, 0, 1), &.{ 1, 32, 1, 512 }), future, null, 0.0625)));
                try t.expect(!std.mem.eql(u16, ref[0 .. 32 * 512], bad[0 .. 32 * 512]));
            }
        }
    }
}

test "glm53_tp: rows that pick their keys give the words each has alone" {
    if (comptime !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var root = Graph.init(t.allocator, s);
    defer root.deinit();
    const held = 2600;
    const data = try t.allocator.alloc(f32, held * 512);
    defer t.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(2051);
    for (data) |*v| v.* = rng.random().floatNorm(f32);
    const latent = try root.astype(try root.fromSlice(f32, data, &.{ 1, 1, held, 512 }), .bfloat16);
    const q = try root.astype(try root.fromSlice(f32, data[0 .. max_rows * 32 * 512], &.{ max_rows, 32, 512 }), .bfloat16);
    // Other keys for every row, and an unfinished pool of 0 to 3.
    var ids: [max_rows * picks]i32 = undefined;
    for (0..max_rows) |i| for (0..picks) |k| {
        ids[i * picks + k] = if (k < 2048 + i % 4) @intCast((k + 31 * i) % held) else -1;
    };
    const named = try root.fromSlice(i32, &ids, &.{ 1, max_rows, picks });
    for ([_]c_int{ 2, 5, max_rows }) |rows| {
        var g = root.scope();
        defer g.deinit();
        const got = try halves(try attendPicked(&g, try g.sliceAxis(q, 0, 0, rows), latent, try g.sliceAxis(named, 1, 0, rows), 0.0625));
        for (0..@intCast(rows)) |i| {
            const r: c_int = @intCast(i);
            const alone = try halves(try attendPicked(&g, try g.sliceAxis(q, 0, r, r + 1), latent, try g.sliceAxis(named, 1, r, r + 1), 0.0625));
            try t.expectEqualSlices(u16, alone, got[i * 32 * 512 ..][0 .. 32 * 512]);
        }
    }
}

test "glm53_tp: the joined weights are each query's own over the keys up to its row, and nothing behind it" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var root = Graph.init(t.allocator, s);
    defer root.deinit();
    const end = 21;
    // Small whole numbers: every order of a sum gives the same words.
    var data: [end * 8]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @floatFromInt(@as(i32, @intCast(i * 7 % 5)) - 2);
    const keys = try root.astype(try root.fromSlice(f32, &data, &.{ end, 8 }), .bfloat16);
    for (1..max_rows + 1) |width| {
        var g = root.scope();
        defer g.deinit();
        const rows: c_int = @intCast(width);
        const q = try g.reshape(try g.sliceAxis(try g.reshape(keys, &.{-1}), 0, 3, 3 + rows * 8), &.{ rows, 2, 4 });
        const own = try g.sliceAxis(keys, 1, 0, 4);
        const got = try g.astype(try causalWeights(&g, q, own, 0.5), .float32);
        try kit.mlx_ops.evalMany(&.{got});
        for (0..width) |i| {
            const len: c_int = end - rows + @as(c_int, @intCast(i)) + 1;
            const at: c_int = @intCast(i);
            const query = try g.reshape(try g.sliceAxis(q, 0, at, at + 1), &.{ 1, 2, 1, 4 });
            const alone = try g.adopt(try glm5.latentWeights(s, query, try g.reshape(try g.sliceAxis(own, 0, 0, len), &.{ 1, len, 4 }), null, 0.5));
            const want = try g.contiguous(try g.astype(try g.padAxis(alone, 2, 0, end - len), .float32));
            try kit.mlx_ops.evalMany(&.{want});
            const n = 2 * end;
            try t.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..n], mlx.mlx_array_data_float32(got).?[i * n ..][0..n]);
        }
    }
}

test "glm53_tp: joined attention pads after each prefix softmax" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const q = try g.zeros(&.{ 3, 32, 512 }, .bfloat16);
    var values: [4 * 512]f32 = undefined;
    for (&values, 0..) |*x, i| x.* = @floatFromInt(i / 512 + 1);
    const keys = try g.astype(try g.fromSlice(f32, &values, &.{ 1, 4, 512 }), .bfloat16);
    const out = try g.astype(try attend(&g, q, keys, 0.0625), .float32);
    try mlx.check(mlx.mlx_array_eval(out));
    const data = mlx.mlx_array_data_float32(out).?;
    for ([_]f32{ 1.5, 2, 2.5 }, 0..) |mean, r| {
        try t.expect(std.mem.allEqual(f32, data[r * 32 * 512 ..][0 .. 32 * 512], mean));
    }
}

test "glm53_tp: joined KDA outputs are contiguous views for the tail" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const rows = 5;
    var data: [rows * 288]f32 = undefined;
    for (&data, 0..) |*x, i| x.* = @floatFromInt(i);
    const out = try g.fromSlice(f32, &data, &.{data.len});
    const projections = try splitGates(&g, out, rows);
    for (projections, [_]usize{ 128, 128, 32 }, 0..) |p, width, i| {
        try mlx.check(mlx.mlx_array_eval(p));
        try t.expectEqualSlices(c_int, &.{ 1, rows, @intCast(width) }, mlx.getShape(p));
        if (mlx.arrayStridesIfAvailable(p)) |st| try t.expectEqual(width, st[1]);
        try t.expectEqualSlices(f32, data[rows * 128 * i ..][0 .. rows * width], mlx.mlx_array_data_float32(p).?[0 .. rows * width]);
    }
}

test "glm53_tp: sparse gather preserves each query's masked slots and key order" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(t.allocator, s);
    defer g.deinit();
    const ids = try g.fromSlice(i32, &.{ 0, 3, -1, 2, -1, -1, 1, 2, 0 }, &.{ 1, 3, 3 });
    const data = try g.fromSlice(f32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, &.{ 1, 1, 4, 2 });
    const q = try g.zeros(&.{ 3, 1, 2 }, .float32);
    const a = try operands(&g, q, data, ids, 0.0625);
    try mlx.check(mlx.mlx_array_eval(a.keys));
    try mlx.check(mlx.mlx_array_eval(a.weights));
    try t.expectEqualSlices(f32, &.{ 1, 2, 7, 8, 1, 2, 5, 6, 1, 2, 1, 2, 3, 4, 5, 6, 1, 2 }, mlx.mlx_array_data_float32(a.keys).?[0..18]);
    try t.expectEqualSlices(f32, &.{ 0.5, 0.5, 0, 1, 0, 0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 }, mlx.mlx_array_data_float32(a.weights).?[0..9]);
}
