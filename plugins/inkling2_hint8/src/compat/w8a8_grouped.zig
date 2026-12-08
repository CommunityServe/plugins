//! The declarations of mlx-serve's W8A8 grouped expert GEMM (`src/sdk/blocks/dit/w8a8_grouped.zig`) that this plugin
//! reads: the int8 bank type, the GEMM's input names and tile limits, the refusal, and the host references its tests
//! use. Newer plugin kits no longer ship that file; the plugin's own kernel (`kernels/h8_rf_gqmm.metal`) is the GEMM,
//! so only these declarations are kept here, unchanged in meaning.
const std = @import("std");
const kit = @import("mlx_serve");
const ops = kit.mlx_ops;
const MoeBank = kit.bases.blocks.moe.Bank;

const Array = ops.Array;
const Dtype = ops.Dtype;

/// An expert bank as int8: `q` `[E, N, K]` and `s` `[E, N, K / group]` f32 (an RF bank: `[E, N]`).
pub const Bank = struct { q: Array = .{}, s: Array = .{} };

/// A threadgroup's tile: rows of one expert by output columns; K steps of `step_k`.
pub const tile_m: c_int = 64;
pub const tile_n: c_int = 128;
pub const step_k: c_int = 64;

/// The grouped GEMM's input names, in order.
pub const INPUTS = [_][*:0]const u8{ "XQ", "XS", "W", "WS", "TILES", "TCOUNT", "RMAP", "AUX" };

/// Whether the tiles take a bank of `n` rows over `k` inputs with scales in groups of `group`.
pub fn takes(k: u32, n: u32, group: u32) bool {
    return group > 0 and group % @as(u32, @intCast(step_k)) == 0 and k % group == 0 and n % @as(u32, @intCast(tile_n)) == 0;
}

/// The copy's resident bytes: a byte a weight and an f32 scale a row and group.
pub fn bankBytes(experts: u64, n: u64, k: u64, group: u64) u64 {
    return experts * n * (k + 4 * (k / group));
}

/// Why `bank` gets no int8 copy, or null: a quantized bank in u32 words (NVFP4, MXFP4, MXFP8, affine) or a dense float
/// bank converts; a GGUF bank's raw blocks are refused by name.
pub fn refusal(bank: *const MoeBank) ?[]const u8 {
    if (bank.qp.mode == .gguf) return "a GGUF expert bank";
    const wt: Dtype = ops.dtype(bank.w);
    if (bank.s.ctx == null) return if (wt == .bfloat16 or wt == .float16 or wt == .float32) null else "a dense bank of a non-float dtype";
    return if (wt == .uint32) null else "a quantized bank not in u32 words";
}

pub const reference = struct {
    /// Sorted picks over `experts` with a heavy expert (0), an empty one (5) and the rest even: tiles full, partial
    /// and absent.
    pub fn routing(ids: []u32, experts: usize) void {
        const weight = struct {
            fn of(e: usize) usize {
                return if (e == 5) 0 else if (e == 0) 8 else 1;
            }
        };
        var total: usize = 0;
        for (0..experts) |e| total += weight.of(e);
        var pos: usize = 0;
        for (0..experts) |e| {
            for (0..@min(ids.len * weight.of(e) / total, ids.len - pos)) |_| {
                ids[pos] = @intCast(e);
                pos += 1;
            }
        }
        while (pos < ids.len) : (pos += 1) ids[pos] = @intCast(experts - 1);
    }

    /// Pairs a host reference checks: the first and last of each expert's run, and every 127th.
    pub fn samples(a: std.mem.Allocator, ids: []const u32) ![]usize {
        var out: std.ArrayList(usize) = .empty;
        for (ids, 0..) |e, i| {
            const first = i == 0 or ids[i - 1] != e;
            const last = i + 1 == ids.len or ids[i + 1] != e;
            if (first or last or i % 127 == 0) try out.append(a, i);
        }
        return out.toOwnedSlice(a);
    }
};

test "mlx-free: w8a8_grouped: the tile limits and the routing reference keep their meaning" {
    try std.testing.expect(takes(2304, 2304, 64) and !takes(2304, 2300, 64) and !takes(2304, 2304, 48));
    var ids: [64]u32 = undefined;
    reference.routing(&ids, 8);
    for (ids[1..], ids[0 .. ids.len - 1]) |b, a| try std.testing.expect(b >= a);
    for (ids) |e| try std.testing.expect(e != 5);
}
