//! Vendored from mlx-serve `sdk/bases/blocks/sliding.zig` (MIT, see NOTICE):
//! the causal+band additive masks a sliding layer's prefill applies.
//! Imports remapped to the kit; the per-forward memo rides the Ctx.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = @typeInfo(@TypeOf(kit.bases.run.Run.ctx)).@"fn".return_type.?;
const Memo = @typeInfo(@typeInfo(@FieldType(Ctx, "memo")).optional.child).pointer.child;

fn negInf(g: *Graph) !Array {
    return g.scalar(-std.math.inf(f32), .bfloat16);
}

/// `[1, 1, q_len, kv_len]` bf16: 0 where key j is at or before query i (the queries are the last `q_len`), -inf after.
pub fn causalMask(parent: *Graph, q_len: c_int, kv_len: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const ones = try g.full(&.{ q_len, kv_len }, try g.scalar(1, .bfloat16), .bfloat16);
    const upper = try g.astype(try g.call(mlx.mlx_triu, .{ ones, kv_len - q_len + 1 }), .bool_);
    const mask = try g.where(upper, try negInf(g), try g.scalar(0, .bfloat16));
    return parent.keep(try g.reshape(mask, &.{ 1, 1, q_len, kv_len }));
}

/// The causal mask plus the band: query i sees keys within `window` behind it.
pub fn bandMask(parent: *Graph, q_len: c_int, kv_len: c_int, window: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const causal = try causalMask(g, q_len, kv_len);
    const off = kv_len - q_len;
    const rows = try g.reshape(try g.arange(@floatFromInt(off), @floatFromInt(off + q_len), 1, .int32), &.{ q_len, 1 });
    const cols = try g.reshape(try g.arange(0, @floatFromInt(kv_len), 1, .int32), &.{ 1, kv_len });
    const too_far = try g.call(mlx.mlx_greater_equal, .{ try g.sub(rows, cols), try g.adopt(mlx.mlx_array_new_int(window)) });
    const band = try g.where(too_far, try negInf(g), try g.scalar(0, .bfloat16));
    return parent.keep(try g.add(causal, try g.reshape(band, &.{ 1, 1, q_len, kv_len })));
}

/// `bandMask`, built once per forward.
pub fn bandOnce(c: *const Ctx, q_len: c_int, kv_len: c_int, window: c_int) !Array {
    const key: Memo.Key = .{ .what = .band, .n = .{ q_len, kv_len, window, 0, 0, 0, 0 } };
    if (c.recall(key)) |m| return m;
    return c.remember(key, try bandMask(c.g, q_len, kv_len, window));
}
