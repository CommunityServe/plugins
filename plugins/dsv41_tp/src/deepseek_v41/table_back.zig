//! When a reader finds too many missing pages in the first Engram table, the thread that loaded it
//! reads back the missing pages. Readers take priority. Each rank checks its own available memory.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;

/// Leave space for the first table in the page cache. The server may have raised the pool to 16 GiB
/// for a tensor group. Respect an explicit host setting and never raise a smaller limit.
pub const Pool = struct {
    previous: ?usize = null,
    const cap = 8 << 30;

    pub fn limit() Pool {
        if (comptime !@import("builtin").os.tag.isDarwin()) return .{};
        return lower(std.c.getenv("MLX_SERVE_CACHE_LIMIT") != null, mlx.mlx_set_cache_limit);
    }

    fn lower(explicit: bool, comptime setLimit: anytype) Pool {
        if (explicit) return .{};
        var before: usize = 0;
        if (setLimit(&before, cap) != 0) return .{};
        if (before > cap) return .{ .previous = before };
        if (before < cap) {
            var ignored: usize = 0;
            _ = setLimit(&ignored, before);
        }
        return .{};
    }

    pub fn restore(self: Pool) void {
        self.finish(mlx.mlx_set_cache_limit);
    }

    fn finish(self: Pool, comptime setLimit: anytype) void {
        const previous = self.previous orelse return;
        var current: usize = 0;
        if (setLimit(&current, previous) != 0 or current == cap) return;
        // A later owner changed the limit while this model was loaded.
        var ignored: usize = 0;
        _ = setLimit(&ignored, current);
    }
};

test "dsv41_tp table back: the tensor pool is capped at eight GiB for the load unless the host chose its size" {
    const t = std.testing;
    const Fake = struct {
        var current: usize = 0;
        var calls: usize = 0;
        fn swap(old: *usize, next: usize) c_int {
            calls += 1;
            old.* = current;
            current = next;
            return 0;
        }
    };
    for ([_]usize{ 0, 4 << 30, 8 << 30, 16 << 30 }) |bytes| for ([_]bool{ true, false }) |explicit| {
        Fake.current = bytes;
        Fake.calls = 0;
        const pool = Pool.lower(explicit, Fake.swap);
        try t.expectEqual(if (explicit) bytes else @min(bytes, 8 << 30), Fake.current);
        pool.finish(Fake.swap);
        try t.expectEqual(bytes, Fake.current);
        if (explicit) try t.expectEqual(0, Fake.calls);
    };
    Fake.current = 16 << 30;
    const pool = Pool.lower(false, Fake.swap);
    Fake.current = 4 << 30;
    pool.finish(Fake.swap);
    try t.expectEqual(4 << 30, Fake.current);
}

/// Readers of table rows at work.
var readers: std.atomic.Value(u32) = .init(0);
/// Readers that found more rows gone than the mapping is worth, since the thread last looked.
var gone: std.atomic.Value(u32) = .init(0);

pub fn enter() void {
    _ = readers.fetchAdd(1, .acquire);
}

pub fn leave() void {
    _ = readers.fetchSub(1, .release);
}

pub fn reading() bool {
    return readers.load(.acquire) != 0;
}

/// A reader found rows gone. On the reader's thread, so no more than a count.
pub fn note() void {
    _ = gone.fetchAdd(1, .monotonic);
}

/// Whether a reader found rows gone since the last call.
pub fn asked() bool {
    return gone.swap(0, .monotonic) != 0;
}

/// Whether the whole table and a sixty-fourth of RAM fit beside the `used` bytes no file holds. With less the pages read again would push out others of
/// the same table.
pub fn fits(table: u64, used: u64, total: u64) bool {
    return used != 0 and total -| used >= table +| total / 64;
}

pub const least_ms: i64 = 30_000;
pub const most_ms: i64 = 480_000;

/// The pause before the next look: twice as long each time rows were gone again soon after the look before, the least one after a quiet time.
pub fn pause(last: i64, since: i64) i64 {
    return if (since > 4 * last) least_ms else @min(2 * last, most_ms);
}

test "dsv41_tp table back: leave room beside the memory in use and back off while pages keep disappearing" {
    const gb = 1_000_000_000;
    try std.testing.expect(fits(49 * gb, 220 * gb, 275 * gb));
    try std.testing.expect(!fits(49 * gb, 223 * gb, 275 * gb));
    try std.testing.expect(!fits(49 * gb, 300 * gb, 275 * gb));
    // No figure for the memory in use: nothing is read.
    try std.testing.expect(!fits(49 * gb, 0, 275 * gb));
    var p = least_ms;
    for ([_]i64{ 60_000, 120_000, 240_000, 480_000, 480_000 }) |want| {
        p = pause(p, p);
        try std.testing.expectEqual(want, p);
    }
    try std.testing.expectEqual(least_ms, pause(p, 4 * p + 1));
}

test "dsv41_tp table back: reports coalesce and the last reader releases the worker" {
    const t = std.testing;
    note();
    note();
    try t.expect(asked() and !asked());
    enter();
    enter();
    leave();
    try t.expect(reading());
    leave();
    try t.expect(!reading());
}
