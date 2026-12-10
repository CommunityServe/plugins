//! Vendored from mlx-serve `sdk/bases/blocks/slot_reads.zig` (MIT, see NOTICE):
//! a batched forward's attention reads over its slots' KV views. Imports
//! remapped to the kit; the raw sdpa call is inlined (the in-tree original
//! routes through decoder_attention's sdpaRaw, which is one fast_sdpa call).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const band = @import("band.zig");
const DenseKVView = kit.blocks.attention.kv_view.DenseKVView;

const Array = ops.Array;
const Graph = ops.Graph;

/// Slots a batched forward takes (the engine's `MAX_BATCH_ROWS`).
pub const MAX_SLOTS = 32;

/// Each slot's query rows attend its own view, one sdpa per slot (packed_reads
/// unused: our views are dense). The kit's batched.zig predates the fused
/// per-slot kernel, so this loops like looped_qwen38's batchedRead. Causal
/// masking for multi-row slots; sliding views are already window-trimmed by
/// the append keep, so no band mask is needed here.
pub fn perSlot(parent: *Graph, q: Array, views: []const DenseKVView, packed_reads: []const bool, seq: c_int, scale: f32) !Array {
    _ = packed_reads;
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const none = Array{ .ctx = null };
    var parts: [MAX_SLOTS]Array = undefined;
    for (views, 0..) |dv, i| {
        const qs = try g.sliceAxis(q, 0, @intCast(i), @intCast(i + 1));
        const kv_len = ops.shape(dv.k)[2];
        if (seq > 1) {
            const mask = try band.causalMask(g, seq, kv_len);
            parts[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qs, dv.k, dv.v, scale, "causal", mask, none, false });
        } else {
            parts[i] = try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ qs, dv.k, dv.v, scale, "", none, none, false });
        }
    }
    return parent.keep(try g.concat(parts[0..views.len], 0));
}

/// Every slot's view padded to the longest and stacked, one array-masked read (`stackedBatchedAttn`).
pub fn stacked(parent: *Graph, q: Array, views: []const DenseKVView, seq: c_int, scale: f32) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    var lens: [MAX_SLOTS]i32 = undefined;
    var kv_max: c_int = 0;
    for (views, 0..) |dv, i| {
        lens[i] = ops.shape(dv.k)[2];
        kv_max = @max(kv_max, lens[i]);
    }
    const k = try padStack(g, views, true, kv_max);
    const v = try padStack(g, views, false, kv_max);
    const mask = try decodeMask(g, lens[0..views.len], kv_max, seq, ops.dtype(q));
    const none = Array{ .ctx = null };
    return parent.keep(try g.call(mlx.mlx_fast_scaled_dot_product_attention, .{ q, k, v, scale, "array", mask, none, false }));
}

fn padStack(parent: *Graph, views: []const DenseKVView, keys: bool, kv_max: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const zero = try g.scalar(0, .bfloat16);
    var padded: [MAX_SLOTS]Array = undefined;
    for (views, 0..) |dv, i| {
        const x = if (keys) dv.k else dv.v;
        const hi = [_]c_int{kv_max - ops.shape(x)[2]};
        padded[i] = try g.call(mlx.mlx_pad, .{ x, &[_]c_int{2}, @as(usize, 1), &[_]c_int{0}, @as(usize, 1), &hi, @as(usize, 1), zero, "constant" });
    }
    return parent.keep(try g.concat(padded[0..views.len], 0));
}

/// Additive `[N, 1, S, kv_max]` mask: row j of slot n sees positions below `len_n - S + 1 + j`.
fn decodeMask(parent: *Graph, lens: []const i32, kv_max: c_int, seq: c_int, dt: mlx.mlx_dtype) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const n: c_int = @intCast(lens.len);
    const pos = try g.reshape(try g.arange(0, @floatFromInt(kv_max), 1, .int32), &.{ 1, 1, 1, kv_max });
    var lim: [MAX_SLOTS * 16]i32 = undefined;
    const rows: usize = @intCast(seq);
    if (lens.len * rows > lim.len) return error.BatchedMaskTooWide;
    for (lens, 0..) |l, i| for (0..rows) |j| {
        lim[i * rows + j] = l - seq + 1 + @as(i32, @intCast(j));
    };
    const limits = try g.fromSlice(i32, lim[0 .. lens.len * rows], &.{ n, 1, seq, 1 });
    const valid = try g.less(pos, limits);
    return parent.keep(try g.where(valid, try g.scalar(0, dt), try g.scalar(-std.math.inf(f32), dt)));
}
