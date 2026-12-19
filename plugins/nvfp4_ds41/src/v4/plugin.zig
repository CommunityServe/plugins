//! Cut from mlx-serve src/plugins/deepseek_v4/plugin.zig by scripts/sync_ds41.py: only what the runner names.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const gpa = std.heap.c_allocator;

/// A device token id as an int32 array of `shape` (lazy: nothing is evaluated).
pub fn deviceToken(dev: mlx.mlx_array, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_reshape(&r, dev, shape.ptr, shape.len, s));
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_astype(&o, r, .int32, s));
    return o;
}

/// A forward's token ids: one decode row's device token stays on the GPU (`dev`, the pipelined decode's still-lazy
/// sample); any other device ids are read back to the host, as the legacy seam reads them.
pub const Ids = struct {
    host: []const u32,
    dev: mlx.mlx_array = .{ .ctx = null },
    owned: bool = false,
    dev_owned: bool = false,

    pub fn of(f: *const abi.Forward) !Ids {
        if (f.ids.ctx == null) return if (f.tokens.len == f.rows) .{ .host = f.tokens.slice() } else error.RowsMismatch;
        const dev: mlx.mlx_array = if (kit.zeroMlxEnabled())
            try kit.hostArrayToNative(.{ .ctx = f.ids.ctx })
        else
            .{ .ctx = f.ids.ctx };
        const dev_owned = kit.zeroMlxEnabled();
        errdefer if (dev_owned and dev.ctx != null) {
            _ = mlx.mlx_array_free(dev);
        };
        if (f.rows == 1 and f.logits != .all_rows) return .{ .host = &.{}, .dev = dev, .dev_owned = dev_owned };
        defer if (dev_owned and dev.ctx != null) {
            _ = mlx.mlx_array_free(dev);
        };
        var i32s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(i32s);
        try mlx.check(mlx.mlx_astype(&i32s, dev, .int32, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(i32s));
        const n = mlx.mlx_array_size(i32s);
        if (n != f.rows) return error.RowsMismatch;
        const data = mlx.mlx_array_data_int32(i32s) orelse return error.NoData;
        const host = try gpa.alloc(u32, n);
        for (host, data[0..n]) |*o, id| o.* = @intCast(id);
        return .{ .host = host, .owned = true };
    }

    pub fn deinit(in: Ids) void {
        if (in.owned) gpa.free(in.host);
        if (in.dev_owned and in.dev.ctx != null) _ = mlx.mlx_array_free(in.dev);
    }
};

/// A device token id read back to the host (an eval: the arms that need it on the host).
pub fn hostToken(dev: mlx.mlx_array) !u32 {
    var v: i32 = 0;
    try mlx.check(mlx.mlx_array_eval(dev));
    try mlx.check(mlx.mlx_array_item_int32(&v, dev));
    return @intCast(v);
}

