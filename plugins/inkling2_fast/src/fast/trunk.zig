//! PF_INT8's trunk (levels 1 and 2, lossy): each trunk projection's int8 copy, built at attach from the weight
//! inkling2 lends, and the `project` site: a prompt chunk's rows rotated and quantized once (w8a8's `quantize`, the
//! codes the old fused producers wrote, bit for bit), then w8a8's int8 GEMM per slot. Ported from mlx-serve's
//! inkling2 `pf_int8.zig` (`weightOf`, `padRows`, `trunkLoad`, `quantized`, `applyAs`, `projections` at d163e053f).

const std = @import("std");
const kit = @import("mlx_serve");
const config = @import("options.zig");
const launch = @import("launch.zig");

const mlx = kit.mlx;
const ops = kit.mlx_ops;
const abi = @import("../vendor/accel_abi.zig");
const w8a8 = kit.blocks.dit.w8a8;
const Graph = ops.Graph;
const Array = ops.Array;
const gpa = std.heap.c_allocator;

/// Rows a prompt chunk passes before its projections take the int8 path (inkling2's `packed_rows`).
pub const packed_rows: usize = 64;

/// A projection's int8 copy, its rows padded with zeros to the GEMM's 64-wide tile, and the rows it has.
pub const Trunk8 = struct { w: w8a8.Weight, n: c_int };

/// Every layer's copies, by slot (`config.Slot` 0-6).
pub const Copies = struct {
    layers: []?Trunk8 = &.{},
    bytes: u64 = 0,
    count: u32 = 0,

    pub const slots = 7;

    pub fn get(c: *const Copies, layer: u32, slot: u32) ?*const Trunk8 {
        const i = @as(usize, layer) * slots + slot;
        if (slot >= slots or i >= c.layers.len) return null;
        if (c.layers[i]) |*t| return t;
        return null;
    }

    pub fn deinit(c: *Copies) void {
        for (c.layers) |*t| if (t.*) |*x| x.w.deinit();
        if (c.layers.len > 0) gpa.free(c.layers);
        c.* = .{};
    }
};

fn modeName(m: abi.Mode) ?[*:0]const u8 {
    return switch (m) {
        .affine => "affine",
        .mxfp4 => "mxfp4",
        .nvfp4 => "nvfp4",
        .mxfp8 => "mxfp8",
        else => null,
    };
}

/// The int8 copy of `l` for shape `want` (n, k): from a dense weight, an affine one, or another quantized layout's
/// dequantized values, its rows padded with zeros to 64. Null for a projection off the bill's shape.
pub fn weightOf(st: mlx.mlx_stream, l: abi.Weight, want: abi.Shape) !?Trunk8 {
    const w = launch.arr(l.w);
    const sh = ops.shape(w);
    if (sh.len != 2) return null;
    const n = sh[0];
    const dense = l.scales.ctx == null;
    const k: c_int = if (dense) sh[1] else ops.shape(launch.arr(l.scales))[1] * @as(c_int, @intCast(l.group_size));
    if (config.pad64(@intCast(n)) != config.pad64(want.n) or @as(u32, @intCast(k)) != want.k or @rem(k, w8a8.BLOCK) != 0) return null;
    var q = if (dense)
        try w8a8.Weight.fromDense(w, st)
    else if (l.mode == .affine and l.biases.ctx != null)
        try w8a8.Weight.fromAffine(w, launch.arr(l.scales), launch.arr(l.biases), l.bits, l.group_size, st)
    else blk: {
        const mode = modeName(l.mode) orelse return null;
        var g = Graph.init(gpa, st);
        defer g.deinit();
        const dq = try g.call(mlx.mlx_dequantize, .{ w, launch.arr(l.scales), launch.arr(l.biases), mlx.mlx_optional_int.some(@intCast(l.group_size)), mlx.mlx_optional_int.some(@intCast(l.bits)), mode, Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = true } });
        break :blk try w8a8.Weight.fromDense(dq, st);
    };
    errdefer q.deinit();
    if (@rem(n, 64) != 0) try padRows(&q, st);
    return .{ .w = q, .n = n };
}

/// `w`'s rows padded with zero rows (and zero scales) to a multiple of 64.
fn padRows(w: *w8a8.Weight, st: mlx.mlx_stream) !void {
    var g = Graph.init(gpa, st);
    defer g.deinit();
    const extra: c_int = @intCast(config.pad64(@intCast(w.n)) - @as(u64, @intCast(w.n)));
    const q = try g.contiguous(try g.concat(&.{ w.wq, try g.zeros(&.{ extra, w.k }, .int8) }, 0));
    const s = try g.concat(&.{ w.ws, try g.zeros(&.{extra}, .float32) }, 0);
    try ops.evalMany(&.{ q, s });
    const out: w8a8.Weight = .{ .wq = g.escape(q), .ws = g.escape(s), .n = w.n + extra, .k = w.k };
    w.deinit();
    w.* = out;
}

/// At attach: the copy of every trunk slot of `shapes` that `lend` gives, into `c`. Fails where it built more than
/// the bill holds.
pub fn build(c: *Copies, st: mlx.mlx_stream, shapes: []const abi.Shape, ctx: *abi.LoadCtx) !void {
    const lend = ctx.lend orelse return error.Inkling2Int8NoLender;
    var top: u32 = 0;
    for (shapes) |s| top = @max(top, s.layer + 1);
    c.layers = try gpa.alloc(?Trunk8, @as(usize, top) * Copies.slots);
    @memset(c.layers, null);
    var billed: u64 = 0;
    for (shapes) |s| {
        if (s.slot >= Copies.slots or s.experts != 0) continue;
        billed += config.trunkBytes(s.n, s.k);
        var l: abi.Weight = .{};
        if (!lend(ctx.lend_ctx, s.layer, s.slot, &l).isOk()) continue;
        const t = (try weightOf(st, l, s)) orelse continue;
        c.layers[@as(usize, s.layer) * Copies.slots + s.slot] = t;
        c.count += 1;
        c.bytes += @as(u64, @intCast(t.w.n)) * (@as(u64, @intCast(t.w.k)) + 4);
    }
    if (c.bytes > billed) return error.Inkling2Int8OverBill;
}

/// Whether `x` is a prompt chunk's rows the int8 path takes: bf16 or f16, past `packed_rows`.
fn takesRows(x: Array) bool {
    const sh = ops.shape(x);
    if (sh.len == 0) return false;
    const dt = ops.dtype(x);
    if (dt != .bfloat16 and dt != .float16) return false;
    return mlx.mlx_array_size(x) / @as(usize, @intCast(sh[sh.len - 1])) > packed_rows;
}

/// `act` times `t`: `[lead..., n]` in `dt`, owned by `g`.
fn applyAs(g: *Graph, act: w8a8.Act, t: *const Trunk8, dt: ops.Dtype, lead: []const c_int) !Array {
    const y = try g.adopt(try w8a8.gemm(act, &t.w, dt, false, g.s));
    var osh: [8]c_int = undefined;
    @memcpy(osh[0..lead.len], lead);
    osh[lead.len] = t.w.n;
    const yr = try g.reshape(y, osh[0 .. lead.len + 1]);
    return if (t.n == t.w.n) yr else g.sliceAxis(yr, lead.len, 0, t.n);
}

/// The site: `p.x` through slots `p.slots[0..p.n]` of `p.layer`, all or none (null: declined).
pub fn project(g: *Graph, c: *const Copies, p: *abi.Project) !?[4]Array {
    const x = launch.arr(p.x);
    if (x.ctx == null or p.n == 0 or p.n > 4 or !takesRows(x)) return null;
    const sh = ops.shape(x);
    if (sh.len > 8) return null;
    const k = sh[sh.len - 1];
    var ts: [4]*const Trunk8 = undefined;
    for (p.slots[0..p.n], ts[0..p.n]) |s, *t| {
        t.* = c.get(p.layer, s) orelse return null;
        if (t.*.w.k != k) return null;
    }
    const m: c_int = @intCast(mlx.mlx_array_size(x) / @as(usize, @intCast(k)));
    var act = try w8a8.quantize(try g.reshape(x, &.{ m, k }), g.s);
    defer act.deinit();
    var out: [4]Array = @splat(.{ .ctx = null });
    for (ts[0..p.n], out[0..p.n]) |t, *o| o.* = try applyAs(g, act, t, ops.dtype(x), sh[0 .. sh.len - 1]);
    return out;
}
