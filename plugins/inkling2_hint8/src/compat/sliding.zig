const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const attn256 = kit.blocks.attention.attn256;
const Ctx = @import("block.zig").Ctx;

const Array = ops.Array;
const Graph = ops.Graph;

pub const View = struct {
    span: u32,
    kv_len: c_int,
    band_in_kernel: bool,
};

pub const SLIDING_TRIM_UNBOUNDED: usize = std.math.maxInt(usize);

pub fn slidingTailSpan(window: u32, q_len: usize, max_width: usize) u32 {
    if (window == 0 or q_len == 0 or q_len > max_width) return 0;
    return window + @as(u32, @intCast(q_len)) - 1;
}

pub fn view(window: u32, head_dim: c_int, total_kv: c_int, q_len: c_int) View {
    const band = attn256.fused256Enabled() and head_dim == 256 and q_len >= attn256.FUSED256_MIN_Q_LEN;
    const width: usize = if (band) 1 else SLIDING_TRIM_UNBOUNDED;
    const span = slidingTailSpan(window, @intCast(q_len), width);
    const kv_len: c_int = if (span > 0) @min(total_kv, @as(c_int, @intCast(span))) else total_kv;
    return .{ .span = span, .kv_len = kv_len, .band_in_kernel = band };
}

fn negInf(g: *Graph) !Array {
    return g.scalar(-std.math.inf(f32), .bfloat16);
}

pub fn causalMask(parent: *Graph, q_len: c_int, kv_len: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const ones = try g.full(&.{ q_len, kv_len }, try g.scalar(1, .bfloat16), .bfloat16);
    const upper = try g.astype(try g.call(mlx.mlx_triu, .{ ones, kv_len - q_len + 1 }), .bool_);
    const mask = try g.where(upper, try negInf(g), try g.scalar(0, .bfloat16));
    return parent.keep(try g.reshape(mask, &.{ 1, 1, q_len, kv_len }));
}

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

pub fn bandOnce(c: *const Ctx, q_len: c_int, kv_len: c_int, window: c_int) !Array {
    const key: @import("block.zig").Memo.Key = .{ .what = .band, .n = .{ q_len, kv_len, window, 0, 0, 0, 0 } };
    if (c.recall(key)) |m| return m;
    return c.remember(key, try bandMask(c.g, q_len, kv_len, window));
}

pub fn decodeOnce(c: *const Ctx, kv_len: c_int, window: c_int) !Array {
    const key: @import("block.zig").Memo.Key = .{ .what = .decode_mask, .n = .{ kv_len, window, 0, 0, 0, 0, 0 } };
    if (c.recall(key)) |m| return m;
    return c.remember(key, try decodeMask(c.g, kv_len, window));
}

pub fn decodeMask(parent: *Graph, kv_len: c_int, window: c_int) !Array {
    var t = parent.scope();
    defer t.deinit();
    const g = &t;
    const pos = try g.arange(0, @floatFromInt(kv_len), 1, .int32);
    const too_old = try g.less(pos, try g.adopt(mlx.mlx_array_new_int(kv_len - window)));
    const mask = try g.where(too_old, try negInf(g), try g.scalar(0, .bfloat16));
    return parent.keep(try g.reshape(mask, &.{ 1, 1, 1, kv_len }));
}
