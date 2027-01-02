//! File access for the first prompt grid's sorted Engram rows.
//! copied_from: mlx-serve src/plugins/deepseek_v41/prompt/engram_read.zig at 60ae12c3 (trimmed).
const std = @import("std");
const builtin = @import("builtin");

pub const Mapping = struct {
    bytes: []align(std.heap.page_size_min) const u8,

    pub fn open(fd: c_int, size: usize) ?Mapping {
        if (comptime builtin.os.tag == .windows) return null;
        if (size == 0) return null;
        const ptr = std.c.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return null;
        const base: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(ptr));
        _ = std.c.madvise(base, size, std.c.MADV.RANDOM);
        return .{ .bytes = base[0..size] };
    }

    pub fn close(m: Mapping) void {
        if (comptime builtin.os.tag != .windows) _ = std.c.munmap(@constCast(m.bytes.ptr), m.bytes.len);
    }

    pub fn row(m: Mapping, off: u64, len: usize) ?[]const u8 {
        if (off > m.bytes.len or len > m.bytes.len - off) return null;
        return m.bytes[@intCast(off)..][0..len];
    }
};
