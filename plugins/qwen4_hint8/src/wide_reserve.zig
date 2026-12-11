//! Dynamic MLX Metal wide-buffer reserve (`mlx_metal_wide_reserve`) integration for qwen4_hint8.
//!
//! Avoids fresh Metal buffer allocations (~15 ms/GB host stall + page-zero overhead) on large
//! prompt-prefill intermediates across requests when enabled via `MLX_SERVE_QWEN4_WIDE_RESERVE=1`.

const std = @import("std");
const builtin = @import("builtin");
const kit = @import("mlx_serve");
const log = kit.log;

const ArmFn = *const fn (usize, ?[*]const usize, usize) callconv(.c) c_int;
const ReadFn = *const fn ([*]usize, usize) callconv(.c) void;

pub const Stats = struct {
    floor: usize = 0,
    buffers: usize = 0,
    bytes: usize = 0,
    idle: usize = 0,
    hits: usize = 0,
    misses: usize = 0,
    miss_bytes: usize = 0,
};

pub const max_slabs: usize = 64;
pub const default_floor_mb: usize = 300;
pub const min_floor_mb: usize = 4;
pub const max_floor_mb: usize = 512;
const mib: usize = 1024 * 1024;

pub const default_slabs_bytes = [_]usize{
    433 * mib, 435 * mib,
    351 * mib, 353 * mib, 355 * mib, 357 * mib,
    359 * mib, 361 * mib, 363 * mib, 365 * mib,
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_refs: usize = 0;
var g_armed: std.atomic.Value(bool) = .init(false);
var g_looked_up: bool = false;
var g_arm_fn: ?ArmFn = null;
var g_read_fn: ?ReadFn = null;

fn envBoolTrue(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true");
}

pub fn parseMode(raw_opt: ?[]const u8) u8 {
    const raw = raw_opt orelse return 0;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "true")) return 1;
    if (std.mem.eql(u8, trimmed, "2")) return 2;
    if (std.mem.eql(u8, trimmed, "3")) return 3;
    if (std.mem.eql(u8, trimmed, "4")) return 4;
    return 0;
}

pub fn mode() u8 {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_WIDE_RESERVE") orelse return 0;
    return parseMode(std.mem.span(raw));
}

pub fn isEnabled() bool {
    return mode() != 0;
}

pub fn keepPoolEnabled() bool {
    return envBoolTrue("MLX_SERVE_QWEN4_WIDE_KEEP_POOL");
}

pub fn statsEnabled() bool {
    return envBoolTrue("MLX_SERVE_QWEN4_WIDE_STATS");
}

pub fn floorMb() usize {
    const raw = std.c.getenv("MLX_SERVE_QWEN4_WIDE_RESERVE_FLOOR_MB") orelse return default_floor_mb;
    const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (trimmed.len == 0) return default_floor_mb;
    const parsed = std.fmt.parseInt(usize, trimmed, 10) catch return default_floor_mb;
    return std.math.clamp(parsed, min_floor_mb, max_floor_mb);
}

/// Parses a comma-separated list of slab sizes in MiB into byte counts (max `max_slabs`).
/// Ignores whitespace, empty tokens, non-numeric tokens, and values `< 1` MiB.
pub fn parseSlabsMb(raw: []const u8, out: *[max_slabs]usize) usize {
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok| {
        if (count >= out.len) break;
        const trimmed = std.mem.trim(u8, tok, " \t\r\n");
        if (trimmed.len == 0) continue;
        const mb = std.fmt.parseInt(usize, trimmed, 10) catch continue;
        if (mb < 1) continue;
        const nbytes = std.math.mul(usize, mb, mib) catch continue;
        out[count] = nbytes;
        count += 1;
    }
    return count;
}

fn lookupMacSym(name: [*:0]const u8) ?*anyopaque {
    if (comptime builtin.os.tag != .macos) return null;
    if (std.c.dlopen(null, .{ .LAZY = true })) |h| {
        if (std.c.dlsym(h, name)) |sym| return sym;
    }
    if (std.c.dlopen("libmlx.dylib", .{ .LAZY = true, .NOLOAD = true })) |h| {
        defer _ = std.c.dlclose(h);
        if (std.c.dlsym(h, name)) |sym| return sym;
    }
    return null;
}

fn ensureSymbolsLocked() bool {
    if (!g_looked_up) {
        g_looked_up = true;
        if (lookupMacSym("mlx_metal_wide_reserve")) |p| {
            g_arm_fn = @ptrCast(@alignCast(p));
        }
        if (lookupMacSym("mlx_metal_wide_reserve_stats")) |p| {
            g_read_fn = @ptrCast(@alignCast(p));
        }
    }
    return g_arm_fn != null and g_read_fn != null;
}

fn readStatsWith(read_fn: ReadFn) Stats {
    var raw: [7]usize = @splat(0);
    read_fn(&raw, raw.len);
    return .{
        .floor = raw[0],
        .buffers = raw[1],
        .bytes = raw[2],
        .idle = raw[3],
        .hits = raw[4],
        .misses = raw[5],
        .miss_bytes = raw[6],
    };
}

fn armLocked() void {
    if (g_armed.load(.acquire)) return;
    if (!ensureSymbolsLocked()) {
        log.info("[qwen4_hint8] wide_reserve unavailable in libmlx\n", .{});
        return;
    }
    const arm_fn = g_arm_fn orelse return;
    const read_fn = g_read_fn orelse return;

    const floor_mb = floorMb();
    const floor_bytes = floor_mb * mib;

    var custom_slabs: [max_slabs]usize = undefined;
    var slabs_slice: []const usize = &default_slabs_bytes;
    if (std.c.getenv("MLX_SERVE_QWEN4_WIDE_RESERVE_MB")) |raw| {
        const trimmed = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (trimmed.len > 0) {
            const n_custom = parseSlabsMb(trimmed, &custom_slabs);
            if (n_custom > 0) {
                slabs_slice = custom_slabs[0..n_custom];
            }
        }
    }

    const rc = arm_fn(floor_bytes, slabs_slice.ptr, slabs_slice.len);
    const ws = readStatsWith(read_fn);
    g_armed.store(rc == 0 or ws.buffers > 0, .release);
    log.info(
        "[qwen4_hint8] wide_reserve armed: floor={d}MB buffers={d} bytes={d}MB (rc={d})\n",
        .{ floor_mb, ws.buffers, ws.bytes >> 20, rc },
    );
}

fn disarmLocked() void {
    if (!g_armed.load(.acquire)) return;
    if (g_read_fn) |read_fn| {
        const ws = readStatsWith(read_fn);
        log.info(
            "[qwen4_hint8] wide_reserve release: buffers={d} bytes={d}MB idle={d}MB hits={d} misses={d} miss_mb={d}\n",
            .{ ws.buffers, ws.bytes >> 20, ws.idle >> 20, ws.hits, ws.misses, ws.miss_bytes >> 20 },
        );
    }
    if (g_arm_fn) |arm_fn| {
        _ = arm_fn(0, null, 0);
    }
    g_armed.store(false, .release);
}

pub fn acquireAndArmIfEnabled() void {
    const m = mode();
    if (m == 0) return;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);

    g_refs += 1;
    if (g_refs != 1) return;

    if (m == 1 or m == 4) {
        armLocked();
    } else {
        _ = ensureSymbolsLocked();
    }
}

pub fn armIfLazyForPrefill(seq_len: c_int) void {
    if (seq_len < 4096) return;
    const m = mode();
    if (m < 2 or g_armed.load(.acquire)) return;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_refs > 0 and !g_armed.load(.acquire)) {
        armLocked();
    }
}

pub fn disarmIfBatchedDecode(batch: c_int) void {
    if (batch < 2 or !g_armed.load(.acquire)) return;
    const m = mode();
    if (m != 3 and m != 4) return;
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (g_armed.load(.acquire)) {
        disarmLocked();
    }
}

pub fn releaseAndDisarmIfLast() void {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);

    if (g_refs == 0) return;
    g_refs -= 1;
    if (g_refs == 0 and g_armed.load(.acquire)) {
        disarmLocked();
    }
}

pub fn isArmed() bool {
    return g_armed.load(.acquire);
}

pub fn stats() ?Stats {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (!g_armed.load(.acquire)) return null;
    const read_fn = g_read_fn orelse return null;
    return readStatsWith(read_fn);
}

test "qwen4_hint8: wide_reserve parseSlabsMb parses MiB values and skips zero or empty tokens" {
    var out: [max_slabs]usize = @splat(0);
    const n = parseSlabsMb("432, 352,288,0, 48", &out);
    try std.testing.expectEqual(@as(usize, 4), n);
    try std.testing.expectEqualSlices(usize, &[_]usize{
        432 * mib,
        352 * mib,
        288 * mib,
        48 * mib,
    }, out[0..n]);

    const n_empty = parseSlabsMb(" , , 0 , ", &out);
    try std.testing.expectEqual(@as(usize, 0), n_empty);
}

test "qwen4_hint8: wide_reserve default slab profile has 10 buffers totaling 3732 MiB" {
    try std.testing.expectEqual(@as(usize, 10), default_slabs_bytes.len);
    try std.testing.expectEqual(@as(usize, 300), default_floor_mb);
    var total_bytes: usize = 0;
    for (default_slabs_bytes) |sz| {
        total_bytes += sz;
    }
    try std.testing.expectEqual(@as(usize, 3732 * mib), total_bytes);
}

test "qwen4_hint8: wide_reserve parseMode parses 0/1/true/2/3 and invalid values" {
    try std.testing.expectEqual(@as(u8, 0), parseMode(null));
    try std.testing.expectEqual(@as(u8, 0), parseMode(""));
    try std.testing.expectEqual(@as(u8, 0), parseMode("0"));
    try std.testing.expectEqual(@as(u8, 1), parseMode("1"));
    try std.testing.expectEqual(@as(u8, 1), parseMode("true"));
    try std.testing.expectEqual(@as(u8, 1), parseMode("TRUE"));
    try std.testing.expectEqual(@as(u8, 2), parseMode("2"));
    try std.testing.expectEqual(@as(u8, 2), parseMode(" 2 "));
    try std.testing.expectEqual(@as(u8, 3), parseMode("3"));
    try std.testing.expectEqual(@as(u8, 4), parseMode("4"));
    try std.testing.expectEqual(@as(u8, 0), parseMode("5"));
    try std.testing.expectEqual(@as(u8, 0), parseMode("foo"));
}
