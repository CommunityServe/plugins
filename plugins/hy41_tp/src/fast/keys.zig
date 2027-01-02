//! `absorb` from BF16 numbers. The pack's 8-bit codes need the query in two BF16 pieces, scaled for each 64 columns, and so two products of the
//! matrix unit where these take one. Kept are the rows of `kv_b` that make a head's keys, 192 of its 448: 226 MB a Mac for the target's 42
//! layers, 15 to 31 for the drafter's. Cold on one M5 Ultra, 32 heads, against the codes: 38.0 -> 21.1 us at 116 rows, 114 -> 58 at 500, 192 -> 90 at 905,
//! 413 -> 183 at 2,048, in tiles of 16 rows. Those read the weights as fast as the caches give them, so tiles of 32 rows, which read half: another
//! 14 to 21 % less (20.9 -> 17.7, 58 -> 46, 92 -> 73, 187 -> 151), the same words. They need groups of four simdgroups: with two they are 14 to 37 %
//! slower than 16 rows. Against the codes another rounding: the unit's products of rounded weights, as far from float64 (1.73e-3 for 1.66e-3).

const std = @import("std");
const kit = @import("mlx_serve");
const l = @import("launch.zig");
const small_wide = @import("small_wide.zig");
const Array = l.Array;
const shape = kit.mlx_ops.shape;

/// A head's rows of `kv_b`, those that make keys in front, and what they are multiplied into.
const key = 192;
const per_head = 448;
const latent = 512;

/// Tests force the old code path, or include 9 to 16 rows for the rounding checks.
pub var test_from: ?c_int = null;

fn takes(rows: c_int) bool {
    if (@import("builtin").is_test) if (test_from) |from| return rows >= from;
    return (rows >= 2 and rows <= 8) or rows >= 17;
}

/// The launches made, and the layers whose rows are held.
pub var ran: usize = 0;
pub var held: usize = 0;

/// The bytes that a load keeps beside the `codes` bytes of the pack's tensor `name`, 8-bit codes with `k` a row: of the matrices that `rowsOf` takes.
pub fn billed(name: []const u8, codes: u64, k: u64) u64 {
    if (k != latent or codes % (per_head * latent) != 0 or !std.mem.endsWith(u8, name, ".self_attn.kv_b_proj.weight")) return 0;
    return 2 * codes / per_head * key;
}

/// The key rows of the 8-bit `kv_b` `[H * 448, 512]` in BF16, `[H * 192, 512]`. Null for another matrix.
pub fn rowsOf(g: *l.Graph, kv_b: l.Packed) !?Array {
    const n = shape(kv_b.w)[0];
    if (@rem(n, per_head) != 0 or !kv_b.has(&.{n}, latent, 8)) return null;
    const heads = @divExact(n, per_head);
    const all = try g.reshape(try small_wide.numbers(g, kv_b), &.{ heads, per_head, latent });
    return try g.contiguous(try g.reshape(try g.sliceAxis(all, 1, 0, key), &.{ heads * key, latent }));
}

pub var kernel: l.Kernel = .{
    .name = "hy41tp_absorb_keys",
    .inputs = &.{ "q", "w", "rot" },
    .outputs = &.{"out"},
    .body = @embedFile("kernels/absorb_keys.metal"),
    .header = kit.blocks.qmm.lane_qmm.HEADER,
};

/// `attn.absorb` of the queries `q` `[R, H * 256]` with the rows `w`: the 192 of each head, or the whole BF16 `kv_b` of a pack without loss, where
/// they lie 448 apart. Null where it does not serve the call.
pub fn absorb(g: *l.Graph, w: Array, q: Array, angles: Array, h: c_int) !?Array {
    const r = shape(q)[0];
    if (!takes(r)) return null;
    const apart: c_int = for ([_]c_int{ key, per_head }) |n| {
        if (l.is(w, .bfloat16, &.{ h * n, latent })) break n;
    } else return null;
    // Tiles of 32 rows were timed from 116 on. Fewer rows would leave much of one empty.
    const rows: c_int = if (r > 96) 32 else 16;
    const nsg = @divExact(rows, 8);
    const at: l.Grid = .{ .grid = .{ latent, h, @divTrunc(r + rows - 1, rows) }, .group = 32 * nsg };
    const out = try l.launch(g, &kernel, &.{ q, w, angles }, at, &.{ .{ "ROWS", rows }, .{ "NSG", nsg }, .{ "APART", apart } }, 1, .{.{ &.{ r, h, latent + 64 }, .bfloat16 }});
    ran += 1;
    return out[0];
}

test "hy41_tp key rows: a single row and 9 to 16 rows keep the codes" {
    for (1..385) |r| try std.testing.expectEqual(r != 1 and (r < 9 or r > 16), takes(@intCast(r)));
}
