//! How the plugin reads its pack: each tensor by the release's name, cut to this rank's part, in a buffer of its own.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const fast = @import("fast/fast.zig");
const forms = @import("forms.zig");
const trial = @import("trial.zig");
const bf16_head = @import("fast/plain.zig");
const config = @import("../config.zig");

const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const shape = kit.mlx_ops.shape;
const some = mlx.mlx_optional_int.some;
pub const Tp = @FieldType(kit.bases.block.Ctx, "tp");
pub const Pack = kit.weights.resident.Weights;

/// A matrix `[out, in]`, or several of one shape: affine codes with their scales and biases, or floats with neither.
pub const Matrix = struct {
    w: A,
    s: A = .{},
    b: A = .{},
    bits: c_int = 0,
    /// Its numbers for wide rounds too, where `Reader.numbered` made them.
    wide: ?A = null,
    /// Vocabulary only, ordinary [out, in] rows, distinct from `wide`'s tiled layout.
    head_bf16: ?A = null,

    /// The reader has already cut the rows to this rank. Widen the affine operands before
    /// dequantizing so scale * code + bias rounds to BF16 only once, after the addition.
    pub fn expandHead(m: *Matrix, g: *Graph) !void {
        if (m.bits != 8 or m.head_bf16 != null) return error.WeightLayout;
        var tmp = g.scope();
        defer tmp.deinit();
        const floats = try tmp.call(mlx.mlx_dequantize, .{
            m.w,                try tmp.astype(m.s, .float32), try tmp.astype(m.b, .float32),
            some(config.group), some(8),                       "affine",
            A{},                mlx.mlx_optional_dtype.none(),
        });
        const w = try tmp.astype(floats, .bfloat16);
        try kit.mlx_ops.eval(w);
        m.head_bf16 = try g.keep(w);
    }

    /// The comparison starts with codes, so warm the other path explicitly during loading.
    pub fn warmHead(m: Matrix, g: *Graph) !void {
        const w = m.head_bf16 orelse if (m.bits == 0) m.w else return;
        const x = try g.zeros(&.{ 2, shape(w)[1] }, .bfloat16);
        if (try bf16_head.logits(g, x, w)) |y| try kit.mlx_ops.eval(y);
    }

    /// `x @ W^T`, for `x` `[rows, in]`.
    pub fn times(m: Matrix, g: *Graph, x: A) !A {
        if (m.bits == 0 and shape(m.w).len != 2) return m.each(g, x);
        return m.codes().times(g, x, m.bits);
    }

    /// `x @ W^T` in F32, for `x` `[rows, in]`: the head's logits.
    pub fn logits(m: Matrix, g: *Graph, x: A) !A {
        if (m.bits != 0) {
            if (m.head_bf16) |w| {
                if (trial.bf16Head() and shape(x).len == 2 and shape(x)[0] >= 2) {
                    if (try bf16_head.logits(g, x, w)) |y| {
                        forms.heads.expanded += 1;
                        return y;
                    }
                }
            }
            const y = try fast.head.times(g, m.codes(), x, m.bits);
            forms.heads.codes += 1;
            return y;
        }
        if (try bf16_head.logits(g, x, m.w)) |y| {
            forms.heads.pack += 1;
            return y;
        }
        const y = try m.each(g, try g.astype(x, .float32));
        forms.heads.mlx += 1;
        return y;
    }

    /// `x @ W^T`, for `x` `[matrices, rows, in]`.
    pub fn each(m: Matrix, g: *Graph, x: A) !A {
        return if (m.bits == 0) g.matmul(x, try m.turned(g)) else g.qmm(x, m.w, m.s, m.b, config.group, m.bits);
    }

    /// `x @ W`, for `x` `[matrices, rows, out]`.
    pub fn back(m: Matrix, g: *Graph, x: A) !A {
        if (m.bits == 0) return g.matmul(x, m.w);
        return g.call(mlx.mlx_quantized_matmul, .{ x, m.w, m.s, m.b, false, some(config.group), some(m.bits), "affine" });
    }

    /// `x @ W[i]^T` for each of the matrices `i` `[rows, picks]`; `x` is `[rows, picks or 1, 1, in]`.
    pub fn picked(m: Matrix, g: *Graph, x: A, i: A) !A {
        if (m.bits == 0) {
            const w = try m.turned(g);
            if (mlx.streamIsGpu(g.s)) return g.call(mlx.mlx_gather_mm, .{ x, w, A{}, i, false });
            // MLX's CPU has this product in F32 only.
            return g.astype(try g.call(mlx.mlx_gather_mm, .{ try g.astype(x, .float32), try g.astype(w, .float32), A{}, i, false }), kit.mlx_ops.dtype(x));
        }
        return g.call(mlx.mlx_gather_qmm, .{ x, m.w, m.s, m.b, A{}, i, true, some(config.group), some(m.bits), "affine", A{}, false });
    }

    /// Rows `from` to `to` of each of the matrices.
    pub fn rows(m: Matrix, g: *Graph, from: c_int, to: c_int) !Matrix {
        const w = try g.sliceAxis(m.w, 1, from, to);
        if (m.bits == 0) return .{ .w = w };
        return .{ .w = w, .s = try g.sliceAxis(m.s, 1, from, to), .b = try g.sliceAxis(m.b, 1, from, to), .bits = m.bits };
    }

    /// The same rows as `[lead.., in]`.
    pub fn as(m: Matrix, g: *Graph, lead: []const c_int) !Matrix {
        var out = m;
        for ([_]*A{ &out.w, &out.s, &out.b }) |x| if (x.ctx != null) {
            var sh: [4]c_int = undefined;
            @memcpy(sh[0..lead.len], lead);
            sh[lead.len] = shape(x.*)[shape(x.*).len - 1];
            x.* = try g.reshape(x.*, sh[0 .. lead.len + 1]);
        };
        return out;
    }

    /// As the kernels take it. BF16 weights have neither scales nor biases.
    pub fn codes(m: Matrix) fast.Packed {
        return .{ .w = m.w, .scales = m.s, .biases = m.b, .wide = m.wide };
    }

    /// What a pass of `n` rows reads of it.
    pub fn read(m: Matrix, n: usize) A {
        if (m.wide) |w| if (fast.small_wide.reads(n, w)) return w;
        return m.w;
    }

    fn turned(m: Matrix, g: *Graph) !A {
        return g.transpose(m.w, if (shape(m.w).len == 2) &.{ 1, 0 } else &.{ 0, 2, 1 });
    }
};

pub const Reader = struct {
    /// Holds what is read for as long as it lives.
    g: *Graph,
    src: *Pack,
    cfg: *const config.Config,
    tp: Tp,
    /// Whether the experts are held a second time in blocks (`bill.zig` says when).
    blocks: bool = false,
    blocks_only: bool = false,
    /// Whether the experts are BF16 numbers in 12 bits.
    lossless: bool = false,

    /// This rank's part of the pack's tensor `name`, held by `g` and still unread. The map lets go of it.
    fn take(r: *const Reader, g: *Graph, name: []const u8) !A {
        const x = try g.keep(r.src.get(name) orelse {
            kit.log.err("hy41_tp: the pack has no {s}\n", .{name});
            return error.MissingWeight;
        });
        const stored = r.src.tensor_parts.get(name);
        r.src.remove(name);
        if (stored) |p| {
            if (config.cutOf(name) != null and p.rank == r.tp.rank and p.size == r.tp.world_size) return x;
            kit.log.err("hy41_tp: the pack holds part {d}/{d} of {s}, which rank {d}/{d} cannot use\n", .{ p.rank, p.size, name, r.tp.rank, r.tp.world_size });
            return error.WeightLayout;
        }
        if (r.tp.world_size == 1) return x;
        var whole: [8]u64 = undefined;
        const n = shape(x).len;
        for (whole[0..n], shape(x)) |*w, s| w.* = @intCast(s);
        const p = try config.partOf(r.cfg, name, whole[0..n], r.tp.rank) orelse return x;
        const seen = try g.reshape(x, &.{ @intCast(p.outer), @intCast(p.len), @intCast(p.inner) });
        var own_shape: [3]c_int = undefined;
        for (own_shape[0..n], p.shape[0..n]) |*o, s| o.* = @intCast(s);
        return g.reshape(try g.sliceAxis(seen, 1, @intCast(p.from), @intCast(p.to)), own_shape[0..n]);
    }

    /// `x` read now, into a buffer of its own: a half does not hold the whole, and no forward waits for a file.
    pub fn own(r: *const Reader, x: A) !A {
        return owned(r.g, x);
    }

    /// The arrays `xs`, of one shape and type, one behind the other on a new first axis in a buffer of their own. `xs` then show their parts of it.
    pub fn shown(r: *const Reader, xs: []A) !A {
        var g = r.g.scope();
        defer g.deinit();
        const first = xs[0];
        const each = try g.a.alloc(A, xs.len);
        defer g.a.free(each);
        for (each, xs) |*y, x| {
            if (!std.mem.eql(c_int, shape(x), shape(first)) or kit.mlx_ops.dtype(x) != kit.mlx_ops.dtype(first)) return error.WeightLayout;
            y.* = try g.expandDims(x, 0);
        }
        const all = try r.own(try g.concat(each, 0));
        for (xs, 0..) |*x, i| x.* = try r.shownPart(try g.reshape(try g.sliceAxis(all, 0, @intCast(i), @intCast(i + 1)), shape(first)));
        return all;
    }

    /// `x`, a part of an array that `r` holds, made now: no copy, and no forward cuts it again.
    fn shownPart(r: *const Reader, x: A) !A {
        const y = try r.g.keep(x);
        try kit.mlx_ops.eval(y);
        return y;
    }

    // A native bank must not escape this scope on a blocks-only load. In particular get() adopts
    // into the reader's graph, so a scope just around the transpose would still keep the native copy.
    pub fn expertBank(r: *const Reader, comptime stem: []const u8, layer: usize, lead: []const c_int) !Matrix {
        if (!r.blocks_only) return (try r.matrices(stem, stem, .{layer})).as(r.g, lead);
        var tmp = r.g.scope();
        defer tmp.deinit();
        var local = r.*;
        local.g = &tmp;
        const rows = try (try local.matrices(stem, stem, .{layer})).as(&tmp, lead);
        const b = try r.blocked(rows);
        return .{ .w = b.w, .s = b.scales, .b = b.biases, .bits = 4 };
    }

    /// An expert bank `[experts, rows, inputs]` of a pack without loss, in blocks in buffers of its own.
    pub fn lossless12(r: *const Reader, comptime stem: []const u8, layer: usize, size: [3]c_int) !fast.packed12.Bank {
        var g = r.g.scope();
        defer g.deinit();
        var local = r.*;
        local.g = &g;
        var stored: fast.packed12.Stored = undefined;
        inline for (comptime std.meta.fieldNames(fast.packed12.Stored)) |name| @field(stored, name) = try local.get(stem ++ "." ++ name, .{layer});
        if (!std.mem.eql(c_int, shape(stored.sign_mant), &size)) {
            kit.log.err("hy41_tp: " ++ stem ++ " is {any} in the pack, not {any}\n", .{ layer, shape(stored.sign_mant), size });
            return error.WeightLayout;
        }
        var b = try fast.packed12.inBlocks(&g, &stored);
        for ([_]*A{ &b.sign_mant, &b.exps, &b.offsets, &b.cols, &b.escapes }) |x| x.* = try r.own(x.*);
        return b;
    }

    /// `m` in blocks, in buffers of its own.
    pub fn blocked(r: *const Reader, m: Matrix) !fast.Packed {
        if (m.bits != 4) return error.WeightLayout;
        var g = r.g.scope();
        defer g.deinit();
        const p = if (r.blocks_only) try fast.experts.onlyBlocks(&g, m.codes()) else try fast.experts.inBlocks(&g, m.codes());
        return .{ .w = try r.own(p.w), .scales = try r.own(p.scales), .biases = try r.own(p.biases) };
    }

    pub fn get(r: *const Reader, comptime fmt: []const u8, args: anytype) !A {
        var buf: [160]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, fmt, args);
        var g = r.g.scope();
        defer g.deinit();
        const x = try r.take(&g, name);
        return r.own(if (config.wide(name)) try g.astype(x, .float32) else x);
    }

    /// A tensor that the forward needs in F32, and the BF16 numbers it was made from, if the pack has those.
    pub fn both(r: *const Reader, comptime fmt: []const u8, args: anytype) !struct { A, ?A } {
        var buf: [160]u8 = undefined;
        var g = r.g.scope();
        defer g.deinit();
        const x = try r.take(&g, try std.fmt.bufPrint(&buf, fmt, args));
        const narrow = if (kit.mlx_ops.dtype(x) == .bfloat16) try r.own(x) else null;
        return .{ try r.own(try g.astype(x, .float32)), narrow };
    }

    /// The matrix or matrices `stem`: affine codes with their scales and biases, or floats, which the release calls `plain`.
    pub fn matrices(r: *const Reader, comptime stem: []const u8, comptime plain: []const u8, args: anytype) !Matrix {
        var buf: [160]u8 = undefined;
        if (r.src.get(try std.fmt.bufPrint(&buf, stem ++ ".scales", args)) == null) return .{ .w = try r.get(plain, args) };
        const w = try r.get(stem ++ ".weight", args);
        const s = try r.get(stem ++ ".scales", args);
        const b = try r.get(stem ++ ".biases", args);
        const last = shape(w).len - 1;
        const words = shape(w)[last] * 32;
        const numbers = shape(s)[last] * config.group;
        for ([_]c_int{ 4, 5, 6, 8 }) |bits| if (words == bits * numbers and kit.mlx_ops.dtype(w) == .uint32) return .{ .w = w, .s = s, .b = b, .bits = bits };
        kit.log.err("hy41_tp: " ++ stem ++ " is not packed with 4, 5, 6 or 8 bits in groups of 64\n", args);
        return error.WeightLayout;
    }

    pub fn matrix(r: *const Reader, comptime stem: []const u8, args: anytype) !Matrix {
        return r.matrices(stem, stem ++ ".weight", args);
    }

    /// Whether the load keeps what only the matrix units read, as the bill counts it.
    fn unit(r: *const Reader) bool {
        return @import("bill.zig").matrix_unit orelse fast.ready(r.g.s);
    }

    /// `m`, and the numbers that wide rounds multiply by in a buffer of their own.
    pub fn numbered(r: *const Reader, m: Matrix) !Matrix {
        if (m.bits != 8 or !r.unit()) return m;
        var g = r.g.scope();
        defer g.deinit();
        var out = m;
        out.wide = try r.own(try fast.small_wide.blocks(&g, m.codes()) orelse return m);
        fast.small_wide.held += 1;
        return out;
    }

    /// `fast.keys.rowsOf` the `kv_b` `m` in a buffer of their own.
    pub fn keyed(r: *const Reader, m: Matrix) !?A {
        if (m.bits != 8 or !r.unit()) return null;
        var g = r.g.scope();
        defer g.deinit();
        const rows = try r.own(try fast.keys.rowsOf(&g, m.codes()) orelse return null);
        fast.keys.held += 1;
        return rows;
    }

    /// Two matrices as one: the second's rows behind the first's on axis 0, or its columns beside them on axis 1.
    pub fn joined(r: *const Reader, comptime first: []const u8, comptime second: []const u8, args: anytype, axis: c_int) !Matrix {
        var g = r.g.scope();
        defer g.deinit();
        var parts = r.*;
        parts.g = &g;
        const a = try parts.matrix(first, args);
        const b = try parts.matrix(second, args);
        if (a.bits != b.bits) {
            kit.log.err("hy41_tp: " ++ first ++ " and " ++ second ++ " are not packed alike\n", args ++ args);
            return error.WeightLayout;
        }
        const w = try r.own(try g.concat(&.{ a.w, b.w }, axis));
        if (a.bits == 0) return .{ .w = w };
        return .{ .w = w, .s = try r.own(try g.concat(&.{ a.s, b.s }, axis)), .b = try r.own(try g.concat(&.{ a.b, b.b }, axis)), .bits = a.bits };
    }
};

/// `x` made now, in a buffer of its own that `g` holds.
pub fn owned(g: *Graph, x: A) !A {
    const y = try g.adopt(try kit.mlx_array.materializedOwnedCopy(g.s, x));
    try kit.mlx_ops.eval(y);
    return y;
}

/// Every rank's `x`, one behind the other on `axis`.
pub fn gathered(g: *Graph, tp: Tp, x: A, axis: usize) !A {
    return if (tp.active()) joined(g, try exchanged(g, tp, x), axis) else x;
}

/// Both ranks' `x` as they come off the link, one behind the other on the first axis.
pub fn exchanged(g: *Graph, tp: Tp, x: A) !A {
    const d = tp.ops.?;
    var out: kit.abi.plugin.Array = .{};
    if (!d.all_gather(d.ctx, .{ .ctx = x.ctx }, &out).isOk()) return error.DistCollectiveFailed;
    return g.adopt(.{ .ctx = out.ctx });
}

/// The bits that both ranks' `word` has.
pub fn common(g: *Graph, tp: Tp, word: i32) !i32 {
    var tmp = g.scope();
    defer tmp.deinit();
    const all = try exchanged(&tmp, tp, try tmp.fromSlice(i32, &.{word}, &.{1}));
    try kit.mlx_ops.eval(all);
    var both = word;
    for ((mlx.mlx_array_data_int32(all) orelse return error.NoData)[0..mlx.mlx_array_size(all)]) |w| both &= w;
    return both;
}

/// `gathered`, from what `exchanged` gave.
pub fn joined(g: *Graph, all: A, axis: usize) !A {
    const n = @divExact(shape(all)[0], 2);
    return g.concat(&.{ try g.sliceAxis(all, 0, 0, n), try g.sliceAxis(all, 0, n, 2 * n) }, @intCast(axis));
}

test {
    _ = bf16_head;
}
