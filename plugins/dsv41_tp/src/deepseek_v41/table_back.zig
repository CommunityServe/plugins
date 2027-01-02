//! When a reader finds too many missing pages in the first Engram table, the thread that loaded it
//! reads back the missing pages. Readers take priority. Each rank checks its own available memory.
const std = @import("std");
const Mapping = @import("prompt/engram_read.zig").Mapping;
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

/// Only the residency scan waits for the entire prompt. The read-back rule still
/// yields to table readers and has its own request and backoff.
var prompts: std.atomic.Value(u32) = .init(0);
var wanted: std.atomic.Value(u8) = .init(0);

pub fn promptEnter() void {
    _ = prompts.fetchAdd(1, .acquire);
}

pub fn promptLeave() void {
    _ = prompts.fetchSub(1, .release);
}

/// A request for a periodic scan, or a stale sample asking for one at the next idle time.
pub fn request(stale: bool) void {
    _ = wanted.fetchMax(if (stale) 2 else 1, .monotonic);
}

pub fn resetRequest() void {
    wanted.store(0, .monotonic);
}

pub fn scanDue(last: ?i64, now: i64, started: bool) bool {
    if (reading() or prompts.load(.acquire) != 0) return false;
    if (started) return true;
    const w = wanted.load(.monotonic);
    if (w == 0 or (w == 1 and last != null and now - last.? < 30_000)) return false;
    return wanted.swap(0, .monotonic) != 0;
}

/// One bit per physical file page covering this rank's codes. Only the watcher writes.
/// Publish the geometry after the first complete pass and keep it until the readers
/// and watcher join. Later passes can replace a word while a new reader starts.
/// A stale bit can cost a fault or a pread, never different bytes.
pub const Pages = struct {
    const Word = std.atomic.Value(u64);
    const piece = 2048;

    ready: std.atomic.Value(bool) = .init(false),
    fd: c_int = -1,
    origin: ?[*]const u8 = null,
    base: usize = 0,
    end: usize = 0,
    shift: std.math.Log2Int(usize) = 0,
    words: []Word = &.{},
    // Watcher only, in pages. Zero between passes.
    at: usize = 0,

    pub fn deinit(p: *Pages) void {
        std.heap.page_allocator.free(p.words);
        p.* = .{};
    }

    pub fn matches(p: *const Pages, fd: c_int, codes: Mapping) bool {
        return p.ready.load(.acquire) and p.fd == fd and p.origin == codes.bytes.ptr;
    }

    /// After matches. A non-aligned codes tensor can put a row across a page boundary.
    pub fn has(p: *const Pages, off: u64, len: usize) bool {
        if (off < p.base or off >= p.end or len == 0 or len > p.end - off) return false;
        const rel: usize = @intCast(off - p.base);
        const last = (rel + len - 1) >> p.shift;
        var i = rel >> p.shift;
        while (i <= last) : (i += 1) {
            if (p.words[i / 64].load(.monotonic) & (@as(u64, 1) << @intCast(i % 64)) == 0) return false;
        }
        return true;
    }

    /// One mincore call, at most 32 MiB at 16 KiB a page. True at the end of a pass.
    pub fn step(p: *Pages, fd: c_int, codes: Mapping, start: u64, end: u64) !bool {
        if (comptime @import("builtin").os.tag == .windows) return error.NoPages;
        const page = std.heap.pageSize();
        if (p.words.len == 0) {
            if (end <= start or end > codes.bytes.len) return error.NoPages;
            p.base = @intCast(start / page * page);
            p.end = @intCast(end);
            p.shift = @intCast(@ctz(page));
            p.fd = fd;
            p.origin = codes.bytes.ptr;
            const pages = 1 + ((p.end - p.base - 1) >> p.shift);
            p.words = try std.heap.page_allocator.alloc(Word, (pages + 63) / 64);
        } else if (p.fd != fd or p.origin != codes.bytes.ptr or p.end != end or p.base != start / page * page) {
            // A map belongs to this descriptor and view for their shared lifetime.
            p.at = 0;
            return error.NoPages;
        }
        const offset = p.base + p.at * page;
        const from: [*]align(std.heap.page_size_min) u8 = @alignCast(@constCast(codes.bytes.ptr + offset));
        const len = @min(p.end - offset, piece * page);
        const n = (len + page - 1) / page;
        var bits: [piece]u8 = undefined;
        if (std.c.mincore(from, len, &bits) != 0) {
            p.at = 0;
            p.ready.store(false, .release);
            return error.NoPages;
        }
        var i: usize = 0;
        while (i < n) : (i += 64) {
            var word: u64 = 0;
            for (bits[i..@min(i + 64, n)], 0..) |b, j| word |= @as(u64, b & 1) << @intCast(j);
            p.words[(p.at + i) / 64].store(word, .monotonic);
        }
        if (offset + len < p.end) {
            p.at += n;
            return false;
        }
        p.at = 0;
        p.ready.store(true, .release);
        return true;
    }
};

/// What the prompts' readers did since the last prompt's line, for each of the first two tables: the nanoseconds of their reads, the rows that came out of
/// memory (the kept mapping, the row LRU) and the rows read from the file. A chunk read ahead counts for the line that comes next.
pub const Reads = struct { ns: u64 = 0, held: u64 = 0, filed: u64 = 0 };
var reads: [2][3]std.atomic.Value(u64) = @splat(@splat(std.atomic.Value(u64).init(0)));

pub fn count(table: usize, ns: u64, held: u64, filed: u64) void {
    if (table >= reads.len) return;
    for (&reads[table], [_]u64{ ns, held, filed }) |*c, v| _ = c.fetchAdd(v, .monotonic);
}

pub fn taken(table: usize) Reads {
    const r = &reads[table];
    return .{ .ns = r[0].swap(0, .monotonic), .held = r[1].swap(0, .monotonic), .filed = r[2].swap(0, .monotonic) };
}

test "dsv41_tp table back: a prompt's reads are counted for each table and handed out once" {
    // Other tests' prompts have read tables in this process.
    _ = taken(1);
    count(1, 5, 7, 9);
    count(1, 1, 1, 1);
    count(2, 1, 1, 1);
    try std.testing.expectEqual(Reads{ .ns = 6, .held = 8, .filed = 10 }, taken(1));
    try std.testing.expectEqual(Reads{}, taken(1));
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

test "dsv41_tp table rows: the watcher scans only between prompts and reads, after demand or a stale sample" {
    const t = std.testing;
    resetRequest();
    defer resetRequest();
    try t.expect(!scanDue(null, 0, false));
    request(false);
    promptEnter();
    const in_prompt = scanDue(null, 0, false);
    promptLeave();
    try t.expect(!in_prompt and scanDue(null, 0, false));
    enter();
    const beside_reader = scanDue(null, 1, true);
    leave();
    try t.expect(!beside_reader and scanDue(null, 1, true));
    try t.expect(!scanDue(10, 40_010, false));
    request(false);
    try t.expect(!scanDue(10, 30_009, false));
    try t.expect(scanDue(10, 30_010, false));
    request(true);
    request(false);
    try t.expect(scanDue(30_010, 30_011, false));
    try t.expect(!scanDue(30_010, 30_012, false));
}

test "dsv41_tp table rows: an edge row needs every page, even across bitset words" {
    const t = std.testing;
    const page = 16 * 1024;
    var words = [_]Pages.Word{ .init(@as(u64, 1) << 63), .init(0) };
    const p: Pages = .{ .base = page, .shift = 14, .end = 67 * page, .words = &words };
    const edge = 65 * page;
    try t.expect(p.has(edge - 256, 256));
    try t.expect(!p.has(edge - 1, 256));
    words[1].store(1, .monotonic);
    try t.expect(p.has(edge - 1, 256));
    try t.expect(!p.has(edge - 1, page + 2));
    words[0].store(0, .monotonic);
    try t.expect(!p.has(edge - 1, 256));
    try t.expect(!p.has(page - 1, 256) and !p.has(p.end - 1, 256));
}
