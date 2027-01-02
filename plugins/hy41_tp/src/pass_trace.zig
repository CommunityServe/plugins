//! Optional rank-zero observations. The host owns the four boot-clock stamps
//! (hashes, first table, first layer, final handoff), in microseconds.
const std = @import("std");
const kit = @import("mlx_serve");

pub const Marks = [4]i64;
pub const Point = enum(usize) { hashes, table, layer, handed };

pub fn from(ops: anytype) ?*Marks {
    const Ops = @TypeOf(ops.*);
    if (comptime @hasField(Ops, "pass_marks")) {
        if (ops.size >= @offsetOf(Ops, "pass_marks") + @sizeOf(?*Marks)) return ops.pass_marks;
    }
    return null;
}

pub fn mark(marks: *Marks, comptime point: Point) void {
    const at = &marks[@backingInt(point)];
    if (point == .handed or at.* == 0) at.* = now();
}

pub fn wanted() bool {
    const raw = std.c.getenv("MLX_SERVE_DIAG") orelse return false;
    var names = std.mem.tokenizeAny(u8, std.mem.span(raw), ", ");
    while (names.next()) |name| if (std.mem.eql(u8, name, "prefill-trace")) return true;
    return false;
}

fn now() i64 {
    return kit.util.io_util.nowUsMonotonic(std.Io.Threaded.global_single_threaded.io());
}

/// A new server collects the marks across forwards. With the release kit print
/// one local line for a prompt forward, including its first eight handoffs.
pub const Head = struct {
    data: Marks = @splat(0),
    host: ?*Marks = null,
    entered: i64 = 0,
    before: i64 = 0,
    after: i64 = 0,
    sent: [8]i64 = @splat(0),

    pub fn begin(h: *Head, local: bool, host: ?*Marks) ?*Head {
        if (host) |v| {
            h.* = .{ .host = v, .data = v.* };
        } else if (local) {
            h.* = .{ .entered = now() };
        } else return null;
        return h;
    }

    pub fn point(h: *Head, field: *i64) void {
        if (h.host == null and field.* == 0) field.* = now();
    }

    pub fn layer(h: *Head, i: usize) void {
        if (i == 0) mark(&h.data, .layer);
        if (i < h.sent.len and h.host == null and h.sent[i] == 0)
            h.sent[i] = if (i == 0) h.data[2] else now();
    }

    fn ms(h: *const Head, us: i64) f64 {
        return if (us == 0) -1 else @as(f64, @floatFromInt(us - h.entered)) / 1000;
    }

    pub fn finish(h: *Head, rows: u32, at: u32) void {
        if (h.host) |to| {
            to.* = h.data;
            return;
        }
        const end = now();
        if (h.data[3] == 0) h.data[3] = end;
        kit.log.info("[pass-head-plugin] rows={d} pos={d} enter_us={d} ms hash={d:.3} table={d:.3} layer={d:.3} handed={d:.3} inside={d:.3} before={d:.3} after={d:.3} sent2-8={d:.3},{d:.3},{d:.3},{d:.3},{d:.3},{d:.3},{d:.3}\n", .{
            rows,            at,              h.entered,       h.ms(h.data[0]), h.ms(h.data[1]), h.ms(h.data[2]), h.ms(h.data[3]),
            h.ms(end),       h.ms(h.before),  h.ms(h.after),   h.ms(h.sent[1]), h.ms(h.sent[2]), h.ms(h.sent[3]), h.ms(h.sent[4]),
            h.ms(h.sent[5]), h.ms(h.sent[6]), h.ms(h.sent[7]),
        });
    }
};

test "pass head: rank zero can observe without a new kit, host marks suppress the local line" {
    const t = std.testing;
    var h: Head = undefined;
    try t.expect(h.begin(false, null) == null);
    try t.expect(h.begin(true, null) == &h);
    try t.expect(h.entered > 0);
    h.point(&h.before);
    h.layer(0);
    h.layer(1);
    h.layer(9);
    try t.expect(h.before >= h.entered and h.sent[0] == h.data[2] and h.sent[1] >= h.sent[0]);
    try t.expectEqual(@as(f64, -1), h.ms(h.after));
    h.finish(900, 33200);
    try t.expect(h.data[3] >= h.sent[1]);
    var host: Marks = .{ 10, 20, 0, 0 };
    try t.expect(h.begin(true, &host) == &h);
    h.layer(0);
    h.finish(900, 33200);
    try t.expect(h.entered == 0 and host[0] == 10 and host[1] == 20 and host[2] > 0 and host[3] == 0);
}

test "pass head: a host without marks stays silent and later chunks keep the first layer" {
    const Ops = extern struct { size: u32, pass_marks: ?*Marks = null };
    var ops: Ops = .{ .size = @sizeOf(Ops) };
    try std.testing.expect(from(&ops) == null);
    var times: Marks = .{ 0, 0, 100, 0 };
    ops.pass_marks = &times;
    mark(from(&ops).?, .layer);
    try std.testing.expectEqual(@as(i64, 100), times[2]);
    mark(&times, .handed);
    try std.testing.expect(times[3] > 0);
    ops.size = @offsetOf(Ops, "pass_marks");
    try std.testing.expect(from(&ops) == null);
    try std.testing.expect(from(&struct { size: u32 = 0 }{}) == null);
}

const A = kit.mlx.mlx_array;

/// Borrowed handles owned by the trunk graph. Check between submissions, without
/// submitting anything just to time it. Each observation is an upper bound.
pub const Watch = struct {
    marks: *Marks,
    hashes: []A,

    pub fn poll(w: Watch, found: A) void {
        if (w.marks[0] == 0 and w.hashes.len != 0) {
            for (w.hashes) |hash| {
                if (hash.ctx == null or !kit.mlx.arrayIsAvailable(hash)) break;
            } else mark(w.marks, .hashes);
        }
        if (w.marks[1] == 0 and found.ctx != null and kit.mlx.arrayIsAvailable(found)) mark(w.marks, .table);
    }
};

test "hy41_tp pass head: polling waits for all hash results and never evaluates a lazy table" {
    const s = kit.mlx.mlx_default_cpu_stream_new();
    defer _ = kit.mlx.mlx_stream_free(s);
    var g: kit.mlx_ops.Graph = .init(std.testing.allocator, s);
    defer g.deinit();
    var hashes = [_]A{ try g.square(try g.ones(&.{2}, .float32)), try g.square(try g.ones(&.{3}, .float32)) };
    const found = try g.square(hashes[1]);
    var times: Marks = @splat(0);
    const watch: Watch = .{ .marks = &times, .hashes = &hashes };
    try kit.mlx_ops.eval(hashes[0]);
    watch.poll(found);
    try std.testing.expectEqual(@as(i64, 0), times[0]);
    try std.testing.expect(!kit.mlx.arrayIsAvailable(hashes[1]));
    try kit.mlx_ops.eval(hashes[1]);
    watch.poll(found);
    try std.testing.expect(times[0] > 0 and times[1] == 0);
    try std.testing.expect(!kit.mlx.arrayIsAvailable(found));
    try kit.mlx_ops.eval(found);
    watch.poll(found);
    try std.testing.expect(times[1] >= times[0]);
}
