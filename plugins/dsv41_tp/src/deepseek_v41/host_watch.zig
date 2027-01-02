//! For tests: where the host stands while something waits for it. A host that MLX or we hold sleeps; one on a slow or busy machine runs or waits
//! for its turn on a core. A clock alone cannot tell the two apart.

const std = @import("std");
const builtin = @import("builtin");
const round_gaps = @import("round_gaps.zig");

/// What the host is doing. In a submission MLX may hold it by a brake of its own: with more than ten tasks on their way `wait_for_capacity` waits
/// until one ends. In an evaluation we wait for a result.
pub const Place = enum(u8) { building, submitting, evaluating };
var place: std.atomic.Value(Place) = .init(.building);

/// Marks the host's place until `leave`. Nothing outside of tests.
pub inline fn enter(p: Place) void {
    if (builtin.is_test) place.store(p, .release);
}
pub inline fn leave() void {
    if (builtin.is_test) place.store(.building, .release);
}

/// How the waits for the host ended.
pub const Ends = struct {
    /// It got there.
    came: u32 = 0,
    /// It slept, by the place where it did.
    held: [std.enums.values(Place).len]u32 = @splat(0),
    /// Neither: it was at work to the end of the time.
    slow: u32 = 0,

    pub fn at(e: *const Ends, p: Place) u32 {
        return e.held[@backingInt(p)];
    }
};

const Thread = if (builtin.os.tag.isDarwin()) std.c.thread_act_t else std.Thread.Id;
extern "c" fn pthread_mach_thread_np(thread: std.c.pthread_t) std.c.thread_act_t;

/// The calling thread, for `until` on another one.
pub fn self() Thread {
    return if (comptime builtin.os.tag.isDarwin()) pthread_mach_thread_np(std.c.pthread_self()) else std.Thread.getCurrentId();
}

/// Whether a thread sleeps, and the time it has run on a core. Null: the system does not say.
const Look = struct { sleeps: bool, ran: u64 };

fn look(t: Thread) ?Look {
    if (comptime builtin.os.tag.isDarwin()) {
        var info: std.c.thread_basic_info = undefined;
        var n = std.c.THREAD.BASIC.INFO_COUNT;
        if (std.c.thread_info(t, std.c.THREAD.BASIC.INFO, @ptrCast(&info), &n) != 0) return null;
        const us = struct {
            fn f(v: std.c.time_value_t) u64 {
                return @as(u64, @intCast(v.seconds)) * std.time.us_per_s + @as(u64, @intCast(v.microseconds));
            }
        }.f;
        // TH_STATE_WAITING. A thread that waits for a core is TH_STATE_RUNNING.
        return .{ .sleeps = info.run_state == 3, .ran = us(info.user_time) + us(info.system_time) };
    }
    var path: [64]u8 = undefined;
    var text: [512]u8 = undefined;
    const stat = file(std.fmt.bufPrintSentinel(&path, "/proc/self/task/{d}/stat", .{t}, 0) catch return null, &text) orelse return null;
    // The name before it may hold anything but ends with the last bracket.
    const end = std.mem.lastIndexOfScalar(u8, stat, ')') orelse return null;
    if (end + 2 >= stat.len) return null;
    const sleeps = stat[end + 2] == 'S';
    const times = file(std.fmt.bufPrintSentinel(&path, "/proc/self/task/{d}/schedstat", .{t}, 0) catch return null, &text) orelse return null;
    const first = std.mem.sliceTo(times, ' ');
    return .{ .sleeps = sleeps, .ran = std.fmt.parseInt(u64, first, 10) catch return null };
}

fn file(path: [:0]const u8, out: []u8) ?[]const u8 {
    const f = std.c.fopen(path, "r") orelse return null;
    defer _ = std.c.fclose(f);
    const n = std.c.fread(out.ptr, 1, out.len, f);
    return if (n == 0) null else out[0..n];
}

/// So long a host sleeps without a moment on a core before it counts as held. Its own short sleeps, for a lock, are far below.
const held_ns = 50 * std.time.ns_per_ms;

/// Waits until `flag` is set by `host`, but not for one that is held, and at most `most_ns`.
pub fn until(flag: *const std.atomic.Value(bool), host: Thread, most_ns: i64, ends: *Ends) void {
    const t0 = round_gaps.now();
    var since = t0;
    var ran: ?u64 = null;
    while (!flag.load(.acquire)) {
        const now = round_gaps.now();
        const l = look(host);
        if (l == null or !l.?.sleeps or ran == null or ran.? != l.?.ran) {
            since = now;
            ran = if (l) |x| x.ran else null;
        }
        if (now - since > held_ns) {
            ends.held[@backingInt(place.load(.acquire))] += 1;
            return;
        }
        if (now - t0 > most_ns) {
            ends.slow += 1;
            return;
        }
        _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 200 * std.time.ns_per_us }, null);
    }
    ends.came += 1;
}

test "dsv41_tp ahead: a host that is held is told from a slow one, and by its place, for a lone row" {
    const t = std.testing;
    const Host = struct {
        flag: std.atomic.Value(bool) = .init(false),
        ends: Ends = .{},
        seen: std.atomic.Value(bool) = .init(false),

        fn watch(h: *@This(), host: Thread, most_ns: i64) void {
            until(&h.flag, host, most_ns, &h.ends);
            h.seen.store(true, .release);
        }

        /// The host sleeps, or works, until the other thread has made up its mind.
        fn stand(h: *@This(), sleeps: bool) void {
            while (!h.seen.load(.acquire)) if (sleeps) {
                _ = std.c.nanosleep(&.{ .sec = 1, .nsec = 0 }, null);
            } else std.atomic.spinLoopHint();
        }
    };
    for ([_]Place{ .submitting, .evaluating, .building }) |p| {
        var h: Host = .{};
        enter(p);
        defer leave();
        const other = try std.Thread.spawn(.{}, Host.watch, .{ &h, self(), 10 * std.time.ns_per_s });
        h.stand(true);
        other.join();
        for (std.enums.values(Place)) |q| try t.expectEqual(@intFromBool(p == q), h.ends.at(q));
        try t.expectEqual(0, h.ends.slow + h.ends.came);
    }
    var busy: Host = .{};
    const other = try std.Thread.spawn(.{}, Host.watch, .{ &busy, self(), 200 * std.time.ns_per_ms });
    busy.stand(false);
    other.join();
    try t.expectEqualDeep(Ends{ .slow = 1 }, busy.ends);
    var there: Host = .{ .flag = .init(true) };
    there.watch(self(), 0);
    try t.expectEqualDeep(Ends{ .came = 1 }, there.ends);
}
