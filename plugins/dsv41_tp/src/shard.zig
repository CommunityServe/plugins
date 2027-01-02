//! The cut of each tensor-parallel rank's half of the weights, as the server makes it for its in-tree V4.1.
//! copied_from: mlx-serve src/sdk/config/model.zig at 60ae12c3 (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const log = kit.log;
const Weights = kit.weights.resident.Weights;
const Shard = kit.weights.shard.Shard;

/// Keeps this rank's slice of every tensor `Shard.axisOf` cuts (still lazy, so a tensor is read once and only its part
/// survives the batch eval). A tensor the pack holds cut already (`Weights.tensor_parts`) must be this rank's part.
pub fn shardExperts(weights: *Weights, sh: Shard) !void {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var it = weights.map.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        const cut = sh.axisOf(name);
        if (weights.tensor_parts.get(name)) |part| {
            if (cut == null or part.rank != sh.rank or part.size != sh.size) {
                log.err("[dist] {s} holds tensor part {d}/{d}, incompatible with load {d}/{d}\n", .{ name, part.rank, part.size, sh.rank, sh.size });
                return error.DistTensorPartMismatch;
            }
            continue;
        }
        const axis = cut orelse continue;
        const shape = mlx.getShape(kv.value_ptr.*);
        const ax = axis.of(shape.len);
        if (@rem(shape[ax], @as(c_int, @intCast(sh.size))) != 0) {
            log.err("[dist] {d} ranks cannot split {s} ({d} wide) evenly\n", .{ sh.size, name, shape[ax] });
            return error.DistShardUneven;
        }
        const part: c_int = @divExact(shape[ax], @as(c_int, @intCast(sh.size)));
        var start: [4]c_int = @splat(0);
        var stop: [4]c_int = undefined;
        const strides: [4]c_int = @splat(1);
        @memcpy(stop[0..shape.len], shape);
        start[ax] = part * @as(c_int, @intCast(sh.rank));
        stop[ax] = start[ax] + part;
        var view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_slice(&view, kv.value_ptr.*, &start, shape.len, &stop, shape.len, &strides, shape.len, s));
        const owned = try kit.mlx_array.materializedOwnedCopy(s, view);
        _ = mlx.mlx_array_free(kv.value_ptr.*);
        kv.value_ptr.* = owned;
    }
    weights.tensor_parts.clearAndFree(weights.allocator);
}
