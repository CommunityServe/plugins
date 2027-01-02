//! One token's Engram in three launches: the rows its hashes read of all tables, what the products of all tables read of them, and what a table
//! makes of its products. Same words as `engram.bytesOf`, `rowOf` and `addedTo` by MLX's kernels. Null where a call does not fit: those serve it
//! then, and `hashRefusal` and `gateRefusal` name why.

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const hc = @import("hc.zig");
const waits = @import("waits.zig");

const Array = l.Array;
const Graph = l.Graph;
const shape = kit.mlx_ops.shape;

/// Tables a launch of `rows` or of `hashed` takes.
pub const most_tables = 4;

/// For tests: off, each call takes the launches that serve the ones nothing here fits. Same words.
pub var at_once = true;

/// `streams`: `hc.zig` does not serve what waits in them.
pub const Refusal = enum { no_gpu, tables, streams, rows, width, formats };

pub var found_kernel: l.Kernel = .{
    .name = "hy41tp_found_row",
    .inputs = &.{ "e", "norm0", "norm1", "norm2", "norm3", "eps" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/found_row.metal"),
};

/// What the products of every table read, BF16 `[tables, heads * width]`, from what the tables found for one token, F32 `[tables, 1, heads, width]`.
/// `norms`: each table's, BF16 `[heads, width]`.
pub fn rows(g: *Graph, found: Array, norms: []const Array, eps: f32) !?Array {
    const sh = shape(found);
    if (norms.len < 1 or norms.len > most_tables or sh.len != 4 or sh[0] != norms.len or sh[1] != 1) return null;
    const heads, const width = sh[2..4].*;
    // MLX norms so short a row in one simdgroup.
    if (width > 128 or @rem(width, 4) != 0 or !l.is(found, .float32, sh) or !kit.mlx.metalKernelsAvailable() or !kit.mlx.streamIsGpu(g.s)) return null;
    var args: [2 + most_tables]Array = undefined;
    args[0] = found;
    for (args[1..][0..most_tables], 0..) |*a, t| {
        a.* = norms[if (t < norms.len) t else 0];
        if (!l.is(a.*, .bfloat16, &.{ heads, width })) return null;
    }
    args[1 + most_tables] = try g.fromSlice(f32, &.{eps}, &.{1});
    const out = try l.launch(g, &found_kernel, &args, .{ .grid = .{ sh[0] * heads * 32, 1, 1 }, .group = 32 }, &.{ .{ "HEADS", heads }, .{ "W", width } }, 1, .{.{ &.{ sh[0], heads * width }, .bfloat16 }});
    return out[0];
}

pub var hash_kernel: l.Kernel = .{
    .name = "hy41tp_hash_row",
    .inputs = &.{ "id", "past", "laws", "names0", "names1", "names2", "names3", "codes0", "codes1", "codes2", "codes3", "scales0", "scales1", "scales2", "scales3" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/hash_row.metal"),
};

/// What `hashed` reads of a table: what each token counts as, i32 `[names]`; the rows, uint8 `[held, width]`; their scales, BF16 `[held, 1]`.
pub const Hashed = struct { names: Array, codes: Array, scales: Array };

/// Why `hashed` does not serve these arrays.
pub fn hashRefusal(s: kit.mlx_ops.Stream, tables: []const Hashed, laws: Array, heads: [2]u32, id: Array, past: Array) ?Refusal {
    if (tables.len < 1 or tables.len > most_tables) return .tables;
    const n: c_int = @intCast(heads[1] - heads[0]);
    const count: c_int = @intCast(tables.len);
    if (!l.is(id, .int32, &.{1}) or !l.is(past, .int32, &.{2}) or !l.is(laws, .int64, &.{count * (3 + 2 * n)})) return .formats;
    const first = &tables[0];
    if (shape(first.names).len != 1 or shape(first.codes).len != 2) return .formats;
    for (tables) |*x| {
        const held = shape(x.codes)[0];
        if (!l.is(x.names, .int32, shape(first.names)) or !l.is(x.codes, .uint8, &.{ held, shape(first.codes)[1] }) or !l.is(x.scales, .bfloat16, &.{ held, 1 })) return .formats;
    }
    return if (kit.mlx.metalKernelsAvailable() and kit.mlx.streamIsGpu(s)) null else .no_gpu;
}

/// The rows of `tables` that the hash heads `[from, to)` read for the token `id` `[1]` behind the two of `past` `[2]`, both i32, as bytes,
/// uint8 `[tables, 1, heads, width + 2]`. `laws`: as the kernel says, i64. `half`: the heads that look one token back, the first ones.
/// Null where `hashRefusal` names a reason.
pub fn hashed(g: *Graph, tables: []const Hashed, laws: Array, heads: [2]u32, half: u32, id: Array, past: Array) !?Array {
    if (hashRefusal(g.s, tables, laws, heads, id, past) != null) return null;
    const n: c_int = @intCast(heads[1] - heads[0]);
    const count: c_int = @intCast(tables.len);
    const names, const width = .{ shape(tables[0].names)[0], shape(tables[0].codes)[1] };
    var args: [3 + 3 * most_tables]Array = undefined;
    args[0..3].* = .{ id, past, laws };
    for (0..most_tables) |i| {
        const x = &tables[if (i < tables.len) i else 0];
        args[3 + i] = x.names;
        args[3 + most_tables + i] = x.codes;
        args[3 + 2 * most_tables + i] = x.scales;
    }
    const ints = [_]l.Int{ .{ "HEADS", n }, .{ "W", width }, .{ "NAMES", names }, .{ "FIRST", @intCast(heads[0]) }, .{ "HALF", @intCast(half) } };
    const out = try l.launch(g, &hash_kernel, &args, .{ .grid = .{ count * n * 32, 1, 1 }, .group = 32 }, &ints, 1, .{.{ &.{ count, 1, n, width + 2 }, .uint8 }});
    return out[0];
}

/// A table's vectors beside its products, BF16.
pub const Vectors = struct {
    /// The value's bias, then each key's: `[5, D]`.
    bias: Array,
    /// Of each stream, `[4, D]`: the norms of its key and of its query, and what is added to its gate.
    key_norm: Array,
    query_norm: Array,
    scale: Array,
    /// `[D]`.
    gamma: Array,
};

const plain_gate: l.Kernel = .{
    .name = "hy41tp_engram_gate",
    .inputs = &.{ "y", "y_norm", "gates_in", "stream_in", "eps", "value", "key0", "key1", "key2", "key3", "bias", "key_norm", "query_norm", "gamma", "scale", "silent" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/engram_gate.metal"),
};

pub const gate_wait_text = waits.waiting(@embedFile("kernels/engram_gate.metal"), "threadgroup float y_sums[ADDER_SGS]", &.{.{ "float(y[from + d])", "float(landed[from + d])", 3 }});
pub var gate_kernel = plain_gate;
/// The same that waits for `y` itself.
pub var gate_wait_kernel: l.Kernel = blk: {
    var k = plain_gate;
    k.name = "hy41tp_engram_gate_wait";
    k.body = gate_wait_text;
    k.header = waits.header;
    break :blk k;
};

/// Why `added` does not serve these arrays.
pub fn gateRefusal(s: kit.mlx_ops.Stream, x: hc.Streams, v: *const Vectors, products: *const [1 + hc.mult]Array, silent: Array) ?Refusal {
    const why = hc.streamsRefusal(s, x);
    if (why != null and why != .no_gpu) return .streams;
    const d = shape(x.h)[2];
    const r = shape(x.h)[0];
    // The text that waits for `y` is one row's.
    if (r != 1 and x.waits) return .rows;
    // MLX norms a row of up to 4096 numbers in one threadgroup, four numbers a thread.
    if (d > 4096) return .width;
    for ([_]Array{ v.key_norm, v.query_norm, v.scale }) |y| if (!l.is(y, .bfloat16, &.{ hc.mult, d })) return .formats;
    for (products) |p| if (!l.is(p, .bfloat16, &.{ r, d })) return .formats;
    if (!l.is(v.bias, .bfloat16, &.{ 1 + hc.mult, d }) or !l.is(v.gamma, .bfloat16, &.{d}) or !l.is(silent, .bool_, &.{r})) return .formats;
    return if (why != null) .no_gpu else null;
}

/// The streams of the rows with the last sublayer's output and the table's part in them, F32 `[rows, 4, D]`. `products`: the value's and each key's
/// before their biases, BF16 `[rows, D]`; `silent` `[rows]`: whether the table adds nothing. `norm` is the epsilon of `x`'s own norm, `eps` that of
/// the others.
/// Null where `gateRefusal` names a reason.
pub fn added(g: *Graph, x: hc.Streams, v: *const Vectors, products: *const [1 + hc.mult]Array, silent: Array, norm: f32, eps: f32) !?Array {
    if (gateRefusal(g.s, x, v, products, silent) != null) return null;
    const r, const d = .{ shape(x.h)[0], shape(x.h)[2] };
    const by = try g.fromSlice(f32, &.{ norm, eps, 1 / @sqrt(@as(f32, @floatFromInt(d))) }, &.{3});
    const threads = @divExact(d, 4);
    const args = [_]Array{ x.y, x.norm, x.gates, x.h, by } ++ products.* ++ [_]Array{ v.bias, v.key_norm, v.query_norm, v.gamma, v.scale, silent };
    const out = try l.launch(g, if (x.waits) &gate_wait_kernel else &gate_kernel, &args, .{ .grid = .{ r * hc.mult * threads, 1, 1 }, .group = threads }, &.{ .{ "D", d }, .{ "MANY", @intFromBool(r != 1) } }, 1, .{.{ &.{ r, hc.mult, d }, .float32 }});
    return out[0];
}
