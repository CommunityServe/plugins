//! The Engram tables' rows of a token the host does not know yet. A plain step begun ahead (`beginStep`) puts layers on the GPU
//! whose table row hangs on the token still being picked: the row is an input that comes late. So is the second table's row in
//! the step that takes those layers: the host queues it and builds on, where it would wait for the link.
//!
//! A row enters the graph as an array that MLX asks us for when it runs the graph (`late_array.zig`): this rank's part of the rows, and where
//! each row lies in both ranks' parts. MLX asks on a thread of its own. The first table's waits for the pick, looks all
//! tables' rows up and starts their read, so nothing here waits for the host: MLX may hold the host in any submission until work
//! ends that waits for this row (`scheduler::wait_for_capacity`). The link's stream waits behind the read, so each table's gather
//! keeps its place in the order of calls: the first behind layer 0's sums, the second where `sendEngram` puts it in other steps.
//!
//! The GPU stands still while it waits for a row, on both ranks, so the wait has an end (`Late.most_ns`). A row that is not there by
//! then, or could not be read, comes as zeros with a status word that both ranks see (`said`). The step it was for is then run again
//! from the state before it, with reads the host waits for, as long as the drive takes.
//!
//! A step of several requests has one read for the rows of all their tokens.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");
const engram = @import("engram.zig");
const late_array = @import("late_array.zig");
const round_gaps = @import("round_gaps.zig");
const host_watch = @import("host_watch.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const is_test = @import("builtin").is_test;

/// Planted in tests. `slow`: a row comes 20 ms late. `host_first`: the later tables' rows only come once the host has submitted the
/// whole step, or stands still before; `hosts` says which. `unread`: the later tables' late read fails. `stuck`: no row is there in time
/// on the ranks of `stuck_on`. `exchanged`: each table's row is the other's. `old`: the later tables' rows are those of the token before.
pub var planted: enum { none, slow, host_first, unread, stuck, exchanged, old } = .none;
pub var stuck_on: [2]bool = @splat(true);
pub var hosts: host_watch.Ends = .{};

/// A rank's status word.
pub const Status = enum(u8) {
    there,
    /// The read failed, or never began.
    failed,
    /// Not there in time.
    slow,
    _,
};

/// A rank's part: a status word, then the codes, scales and biases of up to `nc` rows. The size does not depend on the token,
/// which the ranks do not know when they build the gather.
pub const Shape = struct {
    nc: usize,
    wlen: usize,
    slen: usize,
    affine: bool,

    /// Null where the codes are no whole words.
    pub fn of(t: *const engram.Table, nc: usize) ?Shape {
        if (nc == 0 or t.split == null or t.wlen == 0 or t.wlen % 4 != 0) return null;
        return .{ .nc = nc, .wlen = t.wlen, .slen = t.slen, .affine = t.mode == .affine };
    }

    fn scales(z: Shape) usize {
        return if (z.affine) 2 * z.slen else z.slen;
    }

    pub fn part(z: Shape) usize {
        return 4 + std.mem.alignForward(usize, z.nc * (z.wlen + z.scales()), 4);
    }

    /// The places of the rows: words for the codes, bytes for the rest.
    pub fn places(z: Shape) usize {
        return z.nc * (z.wlen / 4 + z.scales());
    }

    /// The bytes of a table's array: the part, then the places.
    pub fn size(z: Shape) usize {
        return z.part() + 4 * z.places();
    }

    /// `x`, a table's read, as this rank's part. A failed read says so in the status word, for both ranks.
    pub fn fillPart(z: Shape, x: *const engram.Prefetch.Transfer, out: []u8) void {
        @memset(out, 0);
        const rec = z.wlen + z.scales();
        if (x.bytes.len < 4 or x.bytes[0] != 0) {
            out[0] = @backingInt(Status.failed);
            return;
        }
        for (0..@min(z.nc, (x.bytes.len - 4) / rec)) |k| {
            const row = x.bytes[4 + k * rec ..][0..rec];
            @memcpy(out[4 + k * z.wlen ..][0..z.wlen], row[0..z.wlen]);
            @memcpy(out[4 + z.nc * z.wlen + k * z.slen ..][0..z.slen], row[z.wlen..][0..z.slen]);
            if (z.affine) @memcpy(out[4 + z.nc * (z.wlen + z.slen) + k * z.slen ..][0..z.slen], row[z.wlen + z.slen ..][0..z.slen]);
        }
    }

    pub fn fillPlaces(z: Shape, x: *const engram.Prefetch.Transfer, out: []i32) void {
        const words = z.wlen / 4;
        for (x.slots, 0..) |sl, j| {
            const from = sl.owner * z.part() + 4;
            for (out[j * words ..][0..words], 0..) |*o, c| o.* = @intCast(from / 4 + sl.index * words + c);
            for (0..if (z.affine) 2 else 1) |b| {
                const base = from + z.nc * (z.wlen + b * z.slen) + sl.index * z.slen;
                for (out[z.nc * (words + b * z.slen) + j * z.slen ..][0..z.slen], 0..) |*o, c| o.* = @intCast(base + c);
            }
        }
    }
};

/// How a pick becomes its rows: `start` begins their read. It runs on the host's thread or on MLX's, whichever sees the pick first.
pub const Source = struct {
    ctx: *anyopaque,
    /// `ids`: a token of each request, in the order of `keep`.
    start: *const fn (s: *const Source, ids: []const u32) anyerror!*engram.Prefetch,
    /// The place of the read's rows: the token's own for one request, 0 for several.
    at: usize,
    /// The requests, and the compressed tokens before each one's that its hashes read.
    n: usize = 0,
    before: [most_users][engram.MAX_NGRAM]u32 = undefined,
    len: [most_users]usize = undefined,
    rank: u32 = 0,

    /// One more request: keeps the end of its `tokens`.
    pub fn keep(s: *Source, tokens: []const u32) void {
        const to = &s.before[s.n];
        const len = @min(tokens.len, to.len);
        @memcpy(to[0..len], tokens[tokens.len - len ..]);
        s.len[s.n] = len;
        s.n += 1;
    }

    pub fn hist(s: *const Source, k: usize) []const u32 {
        return s.before[k][0..s.len[k]];
    }
};

/// The most requests whose rows come as one read.
pub const most_users = 32;

pub const most = engram.MAX_LAYERS;

pub const Late = struct {
    const State = enum(u8) { waiting, starting, given, failed, refused };
    /// All tables' rows may keep the GPU waiting this long from the start of their read. A plain step is about 10 ms, and running it
    /// again costs about that, so a longer wait gains nothing: it only holds the GPU from everyone else. The other rank's launches
    /// stand as long, and those that wait for the link themselves give up after 1.6 s at the least (`mlx-metal-fence-inside`).
    pub const most_ns: i64 = 250 * std.time.ns_per_ms;

    a: std.mem.Allocator,
    /// The host's hold and each table's array's.
    refs: std.atomic.Value(u32) = .init(1),
    state: std.atomic.Value(State) = .init(.waiting),
    /// The read of every table's row, once it is `given`, and when it began.
    pf: ?*engram.Prefetch = null,
    began: i64 = 0,
    /// A step runs on these rows (`dsv41.stepPick`). Closed without one, no read is waited for: the link's next call stands behind it.
    taken: bool = false,
    unwanted: std.atomic.Value(bool) = .init(false),
    source: Source,
    /// The token of each request (int32), being picked. MLX's threads look at it, so no other array may stand for this one, and only one of them at a
    /// time (`looking`): the first look at a finished array drops its event, without a lock.
    pick: A,
    looking: std.atomic.Value(bool) = .init(false),
    /// The host's word that it built and submitted the step, for tests.
    closed: std.atomic.Value(bool) = .init(false),
    host: if (is_test) @TypeOf(host_watch.self()) else void = if (is_test) 0 else {},
    rows: [engram.MAX_LAYERS]Row = @splat(.{}),
    /// The tables: all come late.
    n: usize,

    /// A table's rows: codes, scales and biases, and both ranks' parts. None before `send`.
    pub const Row = struct {
        shape: Shape = undefined,
        /// Whose rows these are, and which table's: for MLX's thread.
        l: *Late = undefined,
        ek: usize = 0,
        read: A = none,
        w: A = none,
        s: A = none,
        b: A = none,
        told: A = none,
    };

    /// The caller's until `close`. Takes `pick` over: submitted, int32, and no one else's array. Nothing runs yet.
    pub fn open(a: std.mem.Allocator, shapes: []const Shape, source: Source, pick: A) !*Late {
        engram.Prefetch.reap();
        const l = a.create(Late) catch |e| {
            _ = mlx.mlx_array_free(pick);
            return e;
        };
        l.* = .{ .a = a, .source = source, .pick = pick, .n = shapes.len };
        if (is_test) l.host = host_watch.self();
        errdefer l.close();
        // The link's own stream: what it runs waits its turn there.
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        for (shapes, l.rows[0..l.n], 0..) |z, *r, ek| {
            r.shape = z;
            r.l = l;
            r.ek = ek;
            _ = l.refs.fetchAdd(1, .monotonic);
            r.read = try late_array.bytes(.{ .ctx = r, .fill = &fillRow, .free = &dropRow }, z.size(), cpu);
        }
        return l;
    }

    /// Queues table `ek`'s read and its `gather` on the link's stream, behind all that was submitted before, and makes the arrays
    /// its layer takes. Waits for nothing. They go alone: the server's MLX lets no graph go to the GPU behind a read of the same
    /// graph before that read has ended.
    pub fn send(l: *Late, ek: usize, gather: *const fn (A) anyerror!A) !void {
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        var sc = dsv41.Scope.init(l.a, cpu);
        defer sc.deinit();
        const r = &l.rows[ek];
        const z = r.shape;
        const n = z.part();
        dsv41.hold(&r.told, try sc.keep(try gather(try sc.slice(r.read, 0, 0, n))));
        try dsv41.asyncEvalAll(&.{r.told});
        const places = try sc.view(try sc.slice(r.read, 0, n, z.size()), .int32);
        const words = z.nc * (z.wlen / 4);
        const w_at = try sc.reshape(try sc.slice(places, 0, 0, words), &.{ @intCast(z.nc), @intCast(z.wlen / 4) });
        dsv41.hold(&r.w, try sc.take(try sc.view(r.told, .uint32), w_at, 0));
        for ([_]*A{ &r.s, &r.b }, 0..) |to, k| {
            if (k == 1 and !z.affine) break;
            const lo = words + k * z.nc * z.slen;
            const at = try sc.reshape(try sc.slice(places, 0, lo, lo + z.nc * z.slen), &.{ @intCast(z.nc), @intCast(z.slen) });
            const x = try sc.take(r.told, at, 0);
            dsv41.hold(to, if (z.affine) try sc.view(x, .bfloat16) else x);
        }
    }

    /// Begins the read for the tokens `ids`, unless someone has.
    fn begin(l: *Late, ids: []const u32) void {
        if (l.state.cmpxchgStrong(.waiting, .starting, .acq_rel, .acquire) != null) return;
        l.began = round_gaps.now();
        l.pf = l.source.start(&l.source, ids) catch null;
        l.state.store(if (l.pf != null) .given else .failed, .release);
    }

    /// The host knows the tokens too. A read that cannot begin is told like one that fails: one rank alone must not end the step.
    pub fn settle(l: *Late, ids: []const u32) void {
        l.begin(ids);
        _ = l.begun();
    }

    fn begun(l: *const Late) State {
        while (true) {
            const s = l.state.load(.acquire);
            if (s != .starting) return s;
            std.Thread.yield() catch {};
        }
    }

    /// The host is done with the rows. Before anyone saw the pick, MLX's read ends now, and the status word tells both ranks.
    /// No read begins any more when it returns. It does not wait for one under way: the other rank's launches may stand waiting for
    /// this host (`Prefetch.quiet` waits, before the tables close).
    pub fn close(l: *Late) void {
        if (!l.taken) l.unwanted.store(true, .release);
        _ = l.state.cmpxchgStrong(.waiting, .refused, .acq_rel, .acquire);
        _ = l.begun();
        for (l.rows[0..l.n]) |*r| for ([_]*A{ &r.w, &r.s, &r.b, &r.told, &r.read }) |x| dsv41.hold(x, none);
        l.closed.store(true, .release);
        l.drop();
    }

    fn drop(l: *Late) void {
        if (l.refs.fetchSub(1, .acq_rel) != 1) return;
        if (l.pf) |pf| pf.leave();
        _ = mlx.mlx_array_free(l.pick);
        l.a.destroy(l);
    }

    fn fillRow(ctx: *anyopaque, out: []u8) void {
        const row: *Row = @ptrCast(@alignCast(ctx));
        row.l.fill(row.ek, @alignCast(out));
    }

    fn dropRow(ctx: *anyopaque) void {
        const row: *Row = @ptrCast(@alignCast(ctx));
        row.l.drop();
    }

    /// Each rank's word on its rows of all tables: `told`, a table's parts each (none: skipped), once a step that used them has ended.
    /// Alike on both ranks.
    pub fn said(told: []const A) ![2]Status {
        var worst: [2]Status = @splat(.there);
        for (told) |x| {
            if (x.ctx == null) continue;
            try mlx.check(mlx.mlx_array_eval(x));
            const n = mlx.mlx_array_size(x);
            const bytes = mlx.mlx_array_data_uint8(x) orelse return error.NoData;
            for (&worst, [_]usize{ 0, n / 2 }) |*w, i| w.* = @fromBackingInt(@intCast(@max(@backingInt(w.*), bytes[i])));
        }
        return worst;
    }

    /// Fills table `ek`'s array on MLX's thread, once the pick is there and its read has ended.
    fn fill(l: *Late, ek: usize, data: []align(4) u8) void {
        while (l.state.load(.acquire) == .waiting) {
            if (l.looking.swap(true, .acquire)) {
                std.Thread.yield() catch {};
                continue;
            }
            defer l.looking.store(false, .release);
            var there = false;
            if (mlx._mlx_array_is_available(&there, l.pick) == 0 and there) {
                if (mlx.mlx_array_data_int32(l.pick)) |ids| l.begin(@ptrCast(ids[0..@max(l.source.n, 1)]));
            } else std.Thread.yield() catch {};
        }
        const z = l.rows[ek].shape;
        @memset(data, 0);
        data[0] = @backingInt(Status.failed);
        if (l.begun() != .given or !l.plant(ek)) return;
        const x = l.rowsOf(if (planted == .exchanged) l.n - 1 - ek else ek) catch |e| {
            if (e == error.TooLate) data[0] = @backingInt(Status.slow);
            return;
        };
        z.fillPart(x, data[0..z.part()]);
        z.fillPlaces(x, @ptrCast(@as([]align(4) u8, @alignCast(data[z.part()..]))));
    }

    fn rowsOf(l: *const Late, ek: usize) !*const engram.Prefetch.Transfer {
        if (planted == .stuck and stuck_on[l.source.rank]) return error.TooLate;
        return l.pf.?.by(l.source.at, ek, l.began + most_ns, &l.unwanted);
    }

    /// `planted` before table `ek`'s rows are taken. False: they are not to be read.
    fn plant(l: *const Late, ek: usize) bool {
        const t0 = round_gaps.now();
        switch (planted) {
            .slow => while (round_gaps.now() - t0 < 20 * std.time.ns_per_ms) std.Thread.yield() catch {},
            .host_first => if (is_test and ek > 0) host_watch.until(&l.closed, l.host, std.time.ns_per_s, &hosts),
            .unread => return ek == 0,
            else => {},
        }
        return true;
    }
};
