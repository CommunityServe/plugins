//! The experts of a pack without loss: BF16 numbers in 12 bits. Sign and mantissa stay whole in a byte, the exponent is a code of 4 bits above the
//! tensor's `base`, and the few numbers whose exponent has no code are kept whole in a list.
//! The codec is that of `nemochonk_tp/src/packed_row.zig` (`Packed` at 4 bits), under its names. Here the numbers lie in blocks of 32 rows and 64
//! inputs, as the experts' 4-bit codes do (`experts.inBlocks`), and the list has an offset for each row and not for each wave of 256 inputs.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const A = mlx.mlx_array;
const Graph = ops.Graph;
const shape = ops.shape;

pub const block_rows = 32;
pub const block_inputs = 64;
/// The code of a number that stands in the list.
pub const outlier = 15;
/// Code 15 too stands for a finite number then, which a kernel may take out again.
const most_base = 239;

/// A bank as the pack has it, `[experts, rows, inputs]` in plain order (`tools/cut.py`). The field names are the tensors' last words.
pub const Stored = struct {
    /// I32 `[1]`: the exponent of code 0. First, because a pack that is not cut for this rank stops here, before the large ones are read.
    base: A,
    /// U8: bit 7 the sign, bits 0 to 6 the mantissa.
    sign_mant: A,
    /// U8 `[experts, rows, inputs / 2]`: two codes a byte, the first in the low half.
    exps: A,
    /// U32 `[n + 1]`: where the outliers stand, ascending, and behind them the count of all numbers.
    places: A,
    /// BF16 `[n + 1]`: the outliers, and a zero.
    escapes: A,
};

/// A bank as the kernels read it. Block `(e, r / 32, k / 64)` holds the numbers `(r % 32, k % 64)`, row after row; the list is in plain order.
pub const Bank = struct {
    /// U8 `[experts, rows / 32, inputs / 64, 2048]`.
    sign_mant: A,
    /// U8 `[experts, rows / 32, inputs / 64, 1024]`.
    exps: A,
    /// U32 `[experts * rows + 1]`: where each row's outliers begin in `cols` and `escapes`.
    offsets: A,
    /// U32 `[n + 1]`: the input each outlier belongs to, ascending in a row; behind them `inputs`, which none has.
    cols: A,
    /// BF16 `[n + 1]`: the outliers, and a zero.
    escapes: A,
    base: c_int,

    pub fn experts(b: *const Bank) c_int {
        return shape(b.sign_mant)[0];
    }

    /// The numbers in BF16 `[experts, rows, inputs]`, of all experts or of `picks` (U32, any order, also twice the same). In MLX's operations: right,
    /// and slow beside a kernel.
    pub fn numbers(b: *const Bank, g: *Graph, picks: ?A) !A {
        if (picks) |ids| return b.some(g, ids);
        // A few experts at a time: the places in the list alone take twice the numbers' bytes.
        const n = b.experts();
        const step = @divTrunc(n + parts - 1, parts);
        var made: [parts]A = undefined;
        var count: usize = 0;
        var from: c_int = 0;
        while (from < n) : (from += step) {
            var tmp = g.scope();
            defer tmp.deinit();
            const x = try b.some(&tmp, try tmp.arange(@floatFromInt(from), @floatFromInt(@min(n, from + step)), 1, .uint32));
            try ops.eval(x);
            made[count] = try g.keep(x);
            count += 1;
        }
        return g.concat(made[0..count], 0);
    }
    const parts = 16;

    fn some(b: *const Bank, g: *Graph, picks: A) !A {
        const sh = shape(b.sign_mant);
        const rows = sh[1] * block_rows;
        const signs = try g.astype(try plain(g, try g.take(b.sign_mant, picks, 0)), .uint16);
        const two = try plain(g, try g.take(b.exps, picks, 0));
        const low = try g.call(mlx.mlx_bitwise_and, .{ two, try g.scalar(15, .uint8) });
        const high = try g.call(mlx.mlx_right_shift, .{ two, try g.scalar(4, .uint8) });
        const codes = try g.reshape(try g.concat(&.{ try g.expandDims(low, 3), try g.expandDims(high, 3) }, 3), shape(signs));

        // An outlier's place in the list: its row's first, and one more for each before it in the row.
        const listed = try g.equal(codes, try g.scalar(outlier, .uint8));
        const before = try g.call(mlx.mlx_cumsum_axis, .{ try g.astype(listed, .uint32), 2, false, false, mlx.mlx_optional_dtype.none() });
        const first = try g.reshape(try g.sliceAxis(b.offsets, 0, 0, sh[0] * rows), &.{ sh[0], rows, 1 });
        const whole = try g.take(b.escapes, try g.add(try g.take(first, picks, 0), before), 0);

        const exponent = try g.add(try g.astype(codes, .uint16), try g.scalar(@floatFromInt(b.base), .uint16));
        const sign = try g.call(mlx.mlx_left_shift, .{ try g.call(mlx.mlx_bitwise_and, .{ signs, try g.scalar(0x80, .uint16) }), try g.scalar(8, .uint16) });
        const mantissa = try g.call(mlx.mlx_bitwise_and, .{ signs, try g.scalar(0x7f, .uint16) });
        const bits = try g.add(try g.add(sign, try g.call(mlx.mlx_left_shift, .{ exponent, try g.scalar(7, .uint16) })), mantissa);
        return g.contiguous(try g.where(listed, whole, try g.call(mlx.mlx_view, .{ bits, .bfloat16 })));
    }
};

/// Blocks `[experts, rows / 32, inputs / 64, bytes]` as rows `[experts, rows, bytes of a row]`.
fn plain(g: *Graph, x: A) !A {
    const sh = shape(x);
    const seen = try g.reshape(x, &.{ sh[0], sh[1], sh[2], block_rows, @divExact(sh[3], block_rows) });
    return g.contiguous(try g.reshape(try g.transpose(seen, &.{ 0, 1, 3, 2, 4 }), &.{ sh[0], sh[1] * block_rows, @divExact(sh[2] * sh[3], block_rows) }));
}

pub const Banks = struct { gate_up: Bank, down: Bank };

/// `s` in blocks. Its list is read now, the two large arrays stay a graph.
pub fn inBlocks(g: *Graph, s: *const Stored) !Bank {
    const sh = shape(s.sign_mant);
    if (sh.len != 3 or @rem(sh[1], block_rows) != 0 or @rem(sh[2], block_inputs) != 0 or shape(s.base).len != 1 or shape(s.base)[0] != 1) return error.WeightLayout;
    const n = shape(s.places)[0];
    const right = [_]bool{
        is(s.sign_mant, .uint8, sh),  is(s.exps, .uint8, &.{ sh[0], sh[1], @divExact(sh[2], 2) }), is(s.base, .int32, &.{1}),
        is(s.places, .uint32, &.{n}), is(s.escapes, .bfloat16, &.{n}),                             n > 0,
    };
    for (right) |ok| if (!ok) return error.WeightLayout;
    try ops.evalMany(&.{ s.places, s.base });
    const base = (mlx.mlx_array_data_int32(s.base) orelse return error.NoData)[0];
    if (base < 0 or base > most_base) return error.WeightLayout;
    const rows: u64 = @intCast(sh[0] * sh[1]);
    const list = try byRows(g.a, rows, @intCast(sh[2]), (mlx.mlx_array_data_uint32(s.places) orelse return error.NoData)[0..@intCast(n)]);
    defer list.deinit(g.a);
    return .{
        .sign_mant = try blocked(g, s.sign_mant, block_inputs),
        .exps = try blocked(g, s.exps, block_inputs / 2),
        .offsets = try g.fromSlice(u32, list.offsets, &.{@intCast(list.offsets.len)}),
        .cols = try g.fromSlice(u32, list.cols, &.{n}),
        .escapes = s.escapes,
        .base = base,
    };
}

fn is(x: A, dtype: mlx.mlx_dtype, want: []const c_int) bool {
    return ops.dtype(x) == dtype and std.mem.eql(c_int, shape(x), want);
}

/// `each`: the bytes of one row in a block.
fn blocked(g: *Graph, x: A, each: c_int) !A {
    const sh = shape(x);
    const across = @divExact(sh[2], each);
    const seen = try g.reshape(x, &.{ sh[0], @divExact(sh[1], block_rows), block_rows, across, each });
    return g.reshape(try g.transpose(seen, &.{ 0, 1, 3, 2, 4 }), &.{ sh[0], @divExact(sh[1], block_rows), across, block_rows * each });
}

const List = struct {
    offsets: []u32,
    cols: []u32,

    fn deinit(l: *const List, a: std.mem.Allocator) void {
        a.free(l.offsets);
        a.free(l.cols);
    }
};

/// Where each of `rows` rows of `inputs` numbers has its outliers.
fn byRows(a: std.mem.Allocator, rows: u64, inputs: u64, places: []const u32) !List {
    const n = places.len - 1;
    if (places[n] != rows * inputs) return error.WeightLayout;
    for (places[0..n], places[1..]) |p, next| if (p >= next) return error.WeightLayout;
    const offsets = try a.alloc(u32, @intCast(rows + 1));
    errdefer a.free(offsets);
    const cols = try a.alloc(u32, n + 1);
    @memset(offsets, 0);
    for (places[0..n], cols[0..n]) |p, *c| {
        offsets[@intCast(p / inputs + 1)] += 1;
        c.* = @intCast(p % inputs);
    }
    cols[n] = @intCast(inputs);
    for (offsets[1..], 0..) |*o, i| o.* += offsets[i];
    return .{ .offsets = offsets, .cols = cols };
}

/// The bytes a load holds of the stored tensor `name`, `bytes` long in the pack with `last` numbers in a row: there is an offset for each row more.
pub fn heldBytes(name: []const u8, bytes: u64, last: u64) u64 {
    if (std.mem.endsWith(u8, name, ".base")) return 0;
    return if (std.mem.endsWith(u8, name, ".sign_mant")) bytes + 4 * (bytes / last + 1) else bytes;
}

// ── tests ──

const testing = std.testing;
const encode = @import("../fixture.zig").encode;

test "hy41_tp lossless: a bank in blocks gives back every number, all at once and by experts, wherever its outliers stand" {
    const stream = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(stream);
    var g: Graph = .init(testing.allocator, stream);
    defer g.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const size = [3]usize{ 5, 96, 128 };
    const x = try a.alloc(u16, size[0] * size[1] * size[2]);
    var r: std.Random.SplitMix64 = .init(7);
    // Exponents 109 to 123, any sign and mantissa.
    for (x) |*v| {
        const bits = r.next();
        v.* = @intCast((bits & 0x807f) | (109 + (bits >> 32) % 15) << 7);
    }
    const each = size[1] * size[2];
    // Zeros, the smallest number, an infinity, NaN; a block's first and last number, a row of a block, the bank's ends. Expert 2 has none.
    const strange = [_]u16{ 0, 0x8000, 1, 0x7f80, 0x7fc1, 0xff80, 108 << 7, 124 << 7 | 0x8055 };
    for ([_]usize{ 0, 1, 63, 64, 31 * 128 + 63, 32 * 128, each - 1, each, 2 * each - 1, 3 * each + 5, 4 * each + 40 * 128 + 70, 5 * each - 1 }, 0..) |p, i| x[p] = strange[i % strange.len];
    for (0..64) |k| x[3 * each + 33 * 128 + 64 + k] = strange[k % strange.len];

    const code = try encode(a, x, 109);
    try testing.expectEqual(12 + 64, code.places.len - 1);
    const sh = [3]c_int{ size[0], size[1], size[2] };
    const n: c_int = @intCast(code.places.len);
    const s: Stored = .{
        .base = try g.fromSlice(i32, &.{109}, &.{1}),
        .sign_mant = try g.adopt(mlx.mlx_array_new_data(code.sign_mant.ptr, &sh, 3, .uint8)),
        .exps = try g.adopt(mlx.mlx_array_new_data(code.exps.ptr, &[3]c_int{ sh[0], sh[1], sh[2] / 2 }, 3, .uint8)),
        .places = try g.fromSlice(u32, code.places, &.{n}),
        .escapes = try g.adopt(mlx.mlx_array_new_data(code.escapes.ptr, &[1]c_int{n}, 1, .bfloat16)),
    };
    const b = try inBlocks(&g, &s);
    try ops.evalMany(&.{ b.sign_mant, b.exps, b.offsets, b.cols, b.escapes });
    var held: u64 = 0;
    for ([_]A{ b.sign_mant, b.exps, b.offsets, b.cols, b.escapes }) |y| held += mlx.mlx_array_size(y) * mlx.mlx_array_itemsize(y);
    var billed: u64 = 0;
    inline for (comptime std.meta.fieldNames(Stored)) |name| billed += heldBytes("x." ++ name, mlx.mlx_array_size(@field(s, name)) * mlx.mlx_array_itemsize(@field(s, name)), size[2]);
    try testing.expectEqual(held, billed);

    try expectSame(try b.numbers(&g, null), x);
    const picks = [_]u32{ 3, 0, 4, 3, 2 };
    const want = try a.alloc(u16, picks.len * each);
    for (picks, 0..) |e, i| @memcpy(want[i * each ..][0..each], x[e * each ..][0..each]);
    try expectSame(try b.numbers(&g, try g.fromSlice(u32, &picks, &.{picks.len})), want);

    // A list that is not in order, or not the bank's, would write past its rows. Neither may a base whose code 15 is no finite number.
    for ([_][2]usize{ .{ 0, 1 }, .{ code.places.len - 2, code.places.len - 1 } }) |k| {
        const bad = try a.dupe(u32, code.places);
        std.mem.swap(u32, &bad[k[0]], &bad[k[1]]);
        var t = s;
        t.places = try g.fromSlice(u32, bad, &.{n});
        try testing.expectError(error.WeightLayout, inBlocks(&g, &t));
    }
    var t = s;
    t.base = try g.fromSlice(i32, &.{240}, &.{1});
    try testing.expectError(error.WeightLayout, inBlocks(&g, &t));
}

fn expectSame(got: A, want: []const u16) !void {
    try ops.eval(got);
    try testing.expectEqualSlices(u16, want, mlx.mlx_array_data_bfloat16(got).?[0..want.len]);
    try testing.expectEqual(want.len, mlx.mlx_array_size(got));
}
