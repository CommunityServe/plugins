//! An array whose bytes a callback makes while the graph runs, on a thread of MLX's own. The stream it is made on waits for it there.
//! It is MLX's `Load` with a reader of ours in place of a file, and nothing is read from a drive by it. The head in front of the bytes is that
//! of a .npy file, the shortest that MLX takes a reader for.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const mlx_c = @import("mlx_c");

/// Makes the array's `out`, whole. `fill` runs once if the array is ever evaluated. `free` runs once in any case, on whichever thread drops the
/// array last.
pub const Source = struct {
    ctx: *anyopaque,
    fill: *const fn (ctx: *anyopaque, out: []u8) void,
    free: *const fn (ctx: *anyopaque) void,
};

const gpa = std.heap.c_allocator;

const Reader = struct {
    from: Source,
    size: usize,
    at: usize = 0,
    len: usize = 0,
    text: [96]u8 = undefined,

    fn of(ctx: ?*anyopaque) *Reader {
        return @ptrCast(@alignCast(ctx.?));
    }
    fn yes(_: ?*anyopaque) callconv(.c) bool {
        return true;
    }
    fn tell(ctx: ?*anyopaque) callconv(.c) usize {
        return of(ctx).at;
    }
    fn seek(ctx: ?*anyopaque, off: i64, whence: c_int) callconv(.c) c_int {
        const r = of(ctx);
        const base: i64 = switch (whence) {
            0 => 0,
            1 => @intCast(r.at),
            else => @intCast(r.len + r.size),
        };
        r.at = @intCast(base + off);
        return 0;
    }
    fn read(ctx: ?*anyopaque, data: [*]u8, n: usize) callconv(.c) usize {
        const r = of(ctx);
        @memcpy(data[0..n], r.text[r.at..][0..n]);
        r.at += n;
        return n;
    }
    fn readAt(ctx: ?*anyopaque, data: [*]u8, n: usize, off: usize) callconv(.c) usize {
        const r = of(ctx);
        std.debug.assert(off == r.len and n == r.size);
        r.from.fill(r.from.ctx, data[0..n]);
        return n;
    }
    fn write(_: ?*anyopaque, _: [*]const u8, _: usize) callconv(.c) usize {
        return 0;
    }
    fn label(_: ?*anyopaque) callconv(.c) [*:0]const u8 {
        return "a late array";
    }
    fn free(ctx: ?*anyopaque) callconv(.c) void {
        const r = of(ctx);
        r.from.free(r.from.ctx);
        gpa.destroy(r);
    }
    const vtable: mlx.mlx_io_vtable = .{ .is_open = yes, .good = yes, .tell = tell, .seek = seek, .read = read, .read_at_offset = readAt, .write = write, .label = label, .free = free };
};

/// `size` bytes, made on the CPU's stream `s`. The caller's to free. Takes `from` over, also when it fails.
pub fn bytes(from: Source, size: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const r = gpa.create(Reader) catch |e| {
        from.free(from.ctx);
        return e;
    };
    r.* = .{ .from = from, .size = size };
    var w = std.Io.Writer.fixed(&r.text);
    w.writeAll("\x93NUMPY\x01\x00\x00\x00{'descr': '|u1', 'fortran_order': False, 'shape': (") catch unreachable;
    w.print("{d},), }}\n", .{size}) catch unreachable;
    r.len = w.end;
    std.mem.writeInt(u16, r.text[8..10], @intCast(r.len - 10), .little);
    const reader = mlx.mlx_io_reader_new(r, Reader.vtable);
    defer _ = mlx.mlx_io_reader_free(reader);
    var out: mlx_c.mlx_array = mlx_c.mlx_array_new();
    errdefer _ = mlx_c.mlx_array_free(out);
    try mlx.check(mlx_c.mlx_load_reader(&out, .{ .ctx = reader.ctx }, .{ .ctx = s.ctx }));
    return .{ .ctx = out.ctx };
}

const testing = std.testing;

test "dsv41_tp late array: the bytes come whole at every size, and its maker is let go once, evaluated or not" {
    const Maker = struct {
        filled: std.atomic.Value(u32) = .init(0),
        freed: std.atomic.Value(u32) = .init(0),

        fn fill(ctx: *anyopaque, out: []u8) void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            for (out, 0..) |*o, i| o.* = @truncate(i *% 31 +% 7);
            _ = m.filled.fetchAdd(1, .monotonic);
        }
        fn free(ctx: *anyopaque) void {
            const m: *@This() = @ptrCast(@alignCast(ctx));
            _ = m.freed.fetchAdd(1, .release);
        }
    };
    const s = mlx.mlx_stream_new_device(mlx.mlx_device_new_type(.cpu, 0));
    defer _ = mlx.mlx_stream_free(s);
    for ([_]usize{ 1, 9, 10, 99, 100, 4097, 1 << 20 }) |size| for ([_]bool{ true, false }) |runs| {
        var m: Maker = .{};
        const x = try bytes(.{ .ctx = &m, .fill = &Maker.fill, .free = &Maker.free }, size, s);
        try testing.expectEqualSlices(c_int, &.{@intCast(size)}, mlx.getShape(x));
        try testing.expectEqual(.uint8, mlx.mlx_array_dtype(x));
        if (runs) {
            try mlx.check(mlx.mlx_array_eval(x));
            for (mlx.mlx_array_data_uint8(x).?[0..size], 0..) |got, i| try testing.expectEqual(@as(u8, @truncate(i *% 31 +% 7)), got);
        }
        _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_synchronize(s);
        // MLX's thread lets the reader go behind the read, maybe after the stream has gone on.
        for (0..1000) |_| if (m.freed.load(.acquire) == 0) {
            _ = std.c.nanosleep(&.{ .sec = 0, .nsec = std.time.ns_per_ms }, null);
        };
        try testing.expectEqual(1, m.freed.load(.acquire));
        try testing.expectEqual(@intFromBool(runs), m.filled.load(.monotonic));
    };
}
