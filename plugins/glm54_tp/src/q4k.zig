//! Expert banks whose scales stay as llama.cpp's Q4_K stores them: 16 bytes a block of 256 weights, where MLX's affine
//! form takes 32. The integers are MLX's. The kernels are the kit's own for affine banks with another way to find a
//! group's scale and offset, so what they cost and how they round is the same.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const moe = kit.blocks.moe;
const nax = moe.gather_qmm_nax;
const kitText = kit.mlx_kernels.source;
const Kernel = @import("launch.zig").Kernel;
const launch = @import("launch.zig").launch;
const launchAs = @import("launch.zig").launchAs;
const Int = @import("launch.zig").Int;

const Array = mlx.mlx_array;
const shapeOf = mlx.getShape;

/// Weights that share a scale, and groups that share a block.
pub const group = 32;
pub const block = 256;

/// `w` `[experts, out, in / 8]` and `h` `[experts, out, in / 64]`, both words.
pub const Bank = struct {
    w: Array,
    h: Array,

    fn out(b: Bank) c_int {
        return shapeOf(b.w)[1];
    }

    fn in(b: Bank) c_int {
        return shapeOf(b.w)[2] * 8;
    }
};

/// The affine scales and offsets `[..., in / 32]` that blocks `[..., in / 64]` stand for.
pub fn expand(g: *Graph, h: Array, dt: mlx.mlx_dtype) ![2]Array {
    const sh = shapeOf(h);
    const n = sh.len;
    var dims: [4]c_int = undefined;
    @memcpy(dims[0..n], sh);
    dims[n - 1] = @divExact(sh[n - 1], 4);
    dims[n] = 4;
    const b = try g.reshape(h, dims[0 .. n + 1]);
    const d = try g.astype(try g.call(mlx.mlx_view, .{ try g.contiguous(try g.sliceAxis(b, n, 0, 1)), .float16 }), .float32);
    const bytes = try g.call(mlx.mlx_view, .{ try g.contiguous(try g.sliceAxis(b, n, 1, 4)), .uint8 });
    const low = try g.sliceAxis(bytes, n, 8, 12);
    const Bits = struct {
        fn at(gg: *Graph, x: Array, shift: u8, mask: u8) !Array {
            const by = try gg.adopt(mlx.mlx_array_new_data(&shift, &[_]c_int{}, 0, .uint8));
            const with = try gg.adopt(mlx.mlx_array_new_data(&mask, &[_]c_int{}, 0, .uint8));
            return gg.call(mlx.mlx_bitwise_and, .{ try gg.call(mlx.mlx_right_shift, .{ x, by }), with });
        }
    };
    dims[n - 1] = sh[n - 1] * 2;
    var y: [2]Array = undefined;
    for (&y, 0..) |*p, i| {
        const at: c_int = @intCast(i);
        const high = try g.sliceAxis(bytes, n, 4 * at, 4 * at + 4);
        const first = try Bits.at(g, high, 0, 63);
        const second = try g.add(try Bits.at(g, low, if (i == 0) 0 else 4, 15), try Bits.at(g, high, 2, 48));
        const steps = try g.astype(try g.concat(&.{ first, second }, @intCast(n)), .float32);
        const unit = try g.sliceAxis(d, n, at, at + 1);
        const v = try g.mul(steps, if (i == 0) unit else try g.neg(unit));
        p.* = try g.astype(try g.reshape(v, dims[0..n]), dt);
    }
    return y;
}

const text = @embedFile("kernels/q4k.metal");
const few_header = moe.moe_affine4.DOT16 ++ "\n" ++ text;
var gateup_kernel: Kernel = .{
    .name = "glm54_q4k_gateup",
    .ins = &.{ "x", "wg_q", "g_blocks", "wu_q", "u_blocks", "inds", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" },
    .source = @embedFile("kernels/q4k_gateup.metal"),
    .header = few_header,
};
var down_kernel: Kernel = .{
    .name = "glm54_q4k_down",
    .ins = &.{ "act", "wd_q", "d_blocks", "inds", "scores", "sd_q", "sd_scales", "sd_biases" },
    .source = @embedFile("kernels/q4k_down.metal"),
    .header = few_header,
};
const once_header = text ++ @embedFile("kernels/q4k_once_header.metal");
var jobs_kernel: Kernel = .{
    .name = "glm54_q4k_jobs",
    .ins = &.{"inds"},
    .source = @embedFile("kernels/q4k_jobs.metal"),
    .header = "",
};
var gateup_once_kernel: Kernel = .{
    .name = "glm54_q4k_gateup_once",
    .ins = &.{ "x", "wg_q", "g_blocks", "wu_q", "u_blocks", "jobs", "sigtab", "sg_q", "sg_scales", "sg_biases", "su_q", "su_scales", "su_biases" },
    .source = @embedFile("kernels/q4k_gateup_once.metal"),
    .header = once_header,
};
var down_once_kernel: Kernel = .{
    .name = "glm54_q4k_down_once",
    .ins = &.{ "act", "wd_q", "d_blocks", "jobs", "scores", "sd_q", "sd_scales", "sd_biases" },
    .source = @embedFile("kernels/q4k_down_once.metal"),
    .header = once_header,
};
var sorted_kernel: Kernel = .{
    .name = "glm54_q4k_sorted",
    .ins = &.{ "x", "w", "blocks", "up_w", "up_blocks", "tiles", "tile_count", "params", "sigtab", "rmap" },
    .source = @embedFile("kernels/q4k_sorted.metal"),
    .header = nax.NAX_HEADER ++ "\n" ++ kitText("kernels/moe/gather_qmm_nax_mapped_header.metal") ++ "\n" ++ text ++ @embedFile("kernels/q4k_sorted_header.metal"),
};

fn half(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16;
}

/// The shared expert as stored, `[out, in]` in affine groups, and its size.
pub const Shared = struct { gate: moe.moe_affine4.Bank, up: moe.moe_affine4.Bank, down: moe.moe_affine4.Bank, out: c_int, bits: c_int, group: c_int };

/// One token's routed layer: `x` `[hidden]`, `picks` and `share` `[k]`. Null where the kernels do not take it.
pub fn decode(g: *Graph, x: Array, gate: Bank, up: Bank, down: Bank, sh: Shared, picks: Array, share: Array, table: Array) !?Array {
    const dt = kit.mlx_ops.dtype(x);
    const hidden = gate.in();
    const wide = gate.out();
    const k = shapeOf(picks)[0];
    if (!half(dt) or kit.mlx_ops.dtype(sh.gate.s) != dt or @rem(sh.out, wide) != 0 or @rem(wide, block) != 0 or @rem(hidden, block) != 0) return null;
    if (!moe.moe_affine4.servesBits(sh.bits) or sh.group < 16 or @rem(sh.group, 16) != 0 or @rem(sh.out, sh.group) != 0 or @rem(hidden, sh.group) != 0) return null;
    const se = @divExact(sh.out, wide);
    const act = try launch(g, &gateup_kernel, &.{ x, gate.w, gate.h, up.w, up.h, picks, table, sh.gate.w, sh.gate.s, sh.gate.b, sh.up.w, sh.up.s, sh.up.b }, &.{ k + se, wide }, dt, .{ 32, wide, k + se }, .{ 32, 2, 1 }, &.{ .{ "K", hidden }, .{ "N", wide }, .{ "TOPK", k }, .{ "SE", se }, .{ "SBITS", sh.bits }, .{ "SGS", sh.group } });
    return try launch(g, &down_kernel, &.{ act, down.w, down.h, picks, share, sh.down.w, sh.down.s, sh.down.b }, &.{hidden}, dt, .{ 32, hidden, 1 }, .{ 32, 2, 1 }, &.{ .{ "I", wide }, .{ "H", hidden }, .{ "TOPK", k }, .{ "SI", sh.out }, .{ "SBITS", sh.bits }, .{ "SGS", sh.group } });
}

/// The routed experts of one to eight tokens, `x` `[tokens, hidden]`, `picks` and `share` `[tokens, k]`: each expert is
/// read once for all the tokens that picked it (gate and up once for up to four). Adds the shared expert `sh` where given.
/// A token's picks differ, as the best few of a row do. Null where the kernels do not take it.
pub fn once(g: *Graph, x: Array, gate: Bank, up: Bank, down: Bank, sh: ?Shared, picks: Array, share: Array, table: Array) !?Array {
    const dt = kit.mlx_ops.dtype(x);
    const n = shapeOf(x)[0];
    const hidden = gate.in();
    const wide = gate.out();
    const k = shapeOf(picks)[1];
    if (!half(dt) or kit.mlx_ops.dtype(share) != dt or kit.mlx_ops.dtype(picks) != .uint32 or n < 1 or n > 8 or k < 1 or n * k > 64) return null;
    if (@rem(wide, block) != 0 or @rem(hidden, block) != 0) return null;
    if (up.in() != hidden or up.out() != wide or down.in() != wide or down.out() != hidden or shapeOf(x)[1] != hidden or !std.mem.eql(c_int, shapeOf(share), shapeOf(picks))) return null;
    if (sh) |y| {
        if (kit.mlx_ops.dtype(y.gate.s) != dt or (y.bits != 4 and y.bits != 8) or @rem(y.out, wide) != 0) return null;
        for ([_]moe.moe_affine4.Bank{ y.gate, y.up, y.down }) |b| if (kit.mlx_ops.dtype(b.s) != dt or kit.mlx_ops.dtype(b.b) != dt) return null;
        if (y.group < 16 or @rem(y.group, 16) != 0 or @rem(y.out, y.group) != 0 or @rem(hidden, y.group) != 0) return null;
    }
    const se = if (sh) |y| @divExact(y.out, wide) else 0;
    // Four bits say which of a token's results an expert's is, and 15 that there is none.
    if (k + se > 15) return null;
    const none: moe.moe_affine4.Bank = .{ .w = gate.w, .s = x, .b = x };
    const sg, const su, const sd = if (sh) |y| .{ y.gate, y.up, y.down } else .{ none, none, none };
    const bits = if (sh) |y| y.bits else 4;
    const sgs = if (sh) |y| y.group else group;
    const sizes = [_]Int{ .{ "TOKENS", n }, .{ "TOPK", k }, .{ "SE", se }, .{ "SBITS", bits }, .{ "SGS", sgs } };
    const jobs = try launchAs(g, &jobs_kernel, &.{picks}, &.{2 * n * k + 1}, .uint32, .uint32, .{ n * k, 1, 1 }, .{ n * k, 1, 1 }, &.{ .{ "TOKENS", n }, .{ "TOPK", k } });
    const act = try launch(g, &gateup_once_kernel, &.{ x, gate.w, gate.h, up.w, up.h, jobs, table, sg.w, sg.s, sg.b, su.w, su.s, su.b }, &.{ n, k + se, wide }, dt, .{ 32, wide, n * k + se }, .{ 32, 2, 1 }, &(sizes ++ [_]Int{ .{ "K", hidden }, .{ "N", wide } }));
    return try launch(g, &down_once_kernel, &.{ act, down.w, down.h, jobs, share, sd.w, sd.s, sd.b }, &.{ n, hidden }, dt, .{ 32, hidden, 1 }, .{ 32, 2, 1 }, &(sizes ++ [_]Int{ .{ "I", wide }, .{ "H", hidden } }));
}

/// Row `map[i]` (or `i`) of `x` `[rows, 1, in]` through matrix `ids[i]`, `ids` in order: `[picks, 1, out]`. With `up`,
/// `silu(gate) * up` of the two banks in one launch. Null without the GPU's matrix units.
pub fn sorted(g: *Graph, x: Array, map: ?Array, b: Bank, up: ?struct { Bank, Array }, ids: Array) !?Array {
    const m = shapeOf(ids)[0];
    const n = b.out();
    const k = b.in();
    if (!kit.mlx_device.naxAvailable() or kit.mlx_ops.dtype(x) != .bfloat16 or kit.mlx_ops.dtype(ids) != .uint32 or m < 16) return null;
    if (@rem(n, 32) != 0 or @rem(k, block) != 0 or shapeOf(b.w)[0] > 2048 or @as(i64, shapeOf(x)[0]) * k >= std.math.maxInt(u32)) return null;
    const wide = if (up != null) 2 * n else n;
    const p = nax.plan(m, shapeOf(b.w)[0], k, n, up != null);
    const tiles = try nax.scanTiles(ids, m, shapeOf(b.w)[0], p.bm, g.s);
    defer tiles.deinit();
    const params = try g.adopt(mlx.mlx_array_new_data(&[_]c_int{ wide, k }, &[_]c_int{2}, 1, .int32));
    const cols = @divTrunc(wide + 63, 64);
    const across = if (p.gx > 0) p.gx else cols;
    const downward = if (p.gx > 0) @divTrunc(tiles.max_tiles + p.gx - 1, p.gx) * cols else tiles.max_tiles;
    const deep = @divExact(p.bm, 32);
    const second = if (up) |u| u[0] else b;
    return try launch(g, &sorted_kernel, &.{ x, b.w, b.h, second.w, second.h, tiles.tiles, tiles.count, params, if (up) |u| u[1] else x, map orelse ids }, &.{ m, 1, n }, .bfloat16, .{ across * 32, downward * 2, deep }, .{ 32, 2, deep }, &.{
        .{ "SCHED", @intFromBool(p.sched == .db) }, .{ "BM", p.bm },                                   .{ "BK", p.bk },                                  .{ "GX", p.gx }, .{ "PAD", p.pad }, .{ "EPI", @intFromBool(up != null) },
        .{ "MAP", @intFromBool(map != null) },      .{ "ALIGN_N", @intFromBool(@rem(wide, 64) == 0) }, .{ "ALIGN_K", @intFromBool(@rem(k, p.bk) == 0) },
    });
}
