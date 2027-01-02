//! The plugin's table against the reference implementation's numbers, driven as the server drives it over its own KV cache.
//! `reference.safetensors`: 98 ids, and at `rows` of them the logits and the four streams after each layer, for the pack of `fixture.zig`.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const driver = kit.bases.trunk;
const fixture = @import("fixture.zig");
const attn = @import("fast/attn.zig");
const hc = @import("fast/hc.zig");
const five = @import("fast/five.zig");
const rows_at_once = @import("fast/engram.zig");
const fast_launch = @import("fast/launch.zig");
const five_test = @import("fast/five_test.zig");
const ff = @import("experts.zig");
const plugin = @import("../plugin.zig");
const table = plugin.table;
const declined = @import("declined.zig");
const config = @import("../config.zig");
const bill = @import("bill.zig");
const trunk = @import("trunk.zig");
const attention = @import("attention.zig");
const indexer = @import("indexer.zig");
const drafter = @import("drafter.zig");

const abi = kit.abi.plugin;
const testing = std.testing;
const A = mlx.mlx_array;

/// Float32 rounding stays under this; a token group, an expert or a table row chosen wrongly lands far above it.
const near = 1e-3;

/// The reference's tokens.
const ids_len: c_int = 98;

/// Not the testing allocator: it walks the stack at each call, and the stack `pair_test.zig` gives the second rank has no end it can find.
const gpa = std.heap.c_allocator;

/// More than two calls of the kernels that read the caches.
const users = 38;

/// The host's caches, but a forward may look at what they hold only before its first append, and at a growing cache only where no window keeps
/// the same rows: MLX would copy the cache whole.
pub const Host = struct {
    /// The driver's own.
    pub var real: ?*const abi.CacheOps = &kit.testing.cache_ops.For(kit.testing.cache_ops.Entry).ops;
    var guarded: abi.CacheOps = undefined;
    var cfg: *const config.Config = undefined;
    var appended: bool = false;

    fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        appended = true;
        return real.?.append(cache, layer, k, v, keep, s, out);
    }

    fn view(cache: abi.Handle, layer: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (cfg.indexed(layer) and cfg.keeper(layer) != layer) return .named(.failed, "a growing cache read before its append");
        if (appended) return .named(.failed, "a cache read after the forward's first append");
        return real.?.view(cache, layer, s, out);
    }

    fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
        const m: *plugin.Model = @ptrCast(@alignCast(mp));
        cfg = m.base.weights.cfg;
        real = f.cache_ops.?;
        guarded = real.?.*;
        guarded.view = &view;
        guarded.append = &append;
        appended = false;
        var own = f.*;
        own.cache_ops = &guarded;
        const v = table.forward(mp, &own, out);
        if (!v.isOk()) std.debug.print("the forward failed: {s}\n", .{v.why.slice()});
        return v;
    }

    pub const served: abi.ModelTable = blk: {
        var t = table;
        t.forward = &forward;
        break :blk t;
    };
};

/// At the reference's rows, the streams after each layer `[layers, rows, streams, hidden]` and the logits `[rows, vocabulary]`.
pub const Numbers = struct { streams: A, logits: A };

/// Why the last load that gave `error.LoadFailed` failed.
pub var refused: abi.Str = .{};

/// A model over the tiny pack, whole or as one rank, and the reference's numbers.
pub const Bench = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    g: ops.Graph,
    ref: kit.weights.load.Weights,
    /// The numbers to be near: the reference's, or those of another bench over the same weights.
    want: Numbers,
    /// Of every logit `expectNear` read.
    seen: std.hash.Wyhash,
    /// Where set, `together` reads this in place of the reference's ids: a text of its own for every user.
    text: ?u64,
    t: driver.Trunk,

    pub fn open(b: *Bench, format: fixture.Format, dist: ?*const abi.DistOps, part: ?kit.weights.shard.Shard) !void {
        return b.openOn(mlx.mlx_default_cpu_stream_new(), format, dist, part);
    }

    pub fn openOn(b: *Bench, s: mlx.mlx_stream, format: fixture.Format, dist: ?*const abi.DistOps, part: ?kit.weights.shard.Shard) !void {
        const a = testing.allocator;
        b.tmp = testing.tmpDir(.{});
        errdefer b.tmp.cleanup();
        b.arena = .init(a);
        errdefer b.arena.deinit();
        b.g = .init(gpa, s);
        errdefer b.g.deinit();
        const mem: kit.sdk.fixture.MemDir = .{ .files = try fixture.files(b.arena.allocator(), format, part) };
        for (mem.files) |f| try b.tmp.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        // Not `.safetensors`: the pack's loader reads every such file of its folder.
        try b.tmp.dir.writeFile(testing.io, .{ .sub_path = "reference", .data = @embedFile("reference.safetensors") });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path[0..try b.tmp.dir.realPath(testing.io, &path)];
        b.ref = try kit.weights.load.loadWeightsSingleFile(a, try std.fmt.allocPrint(b.arena.allocator(), "{s}/reference", .{dir}));
        errdefer b.ref.deinit();
        b.want = .{ .streams = b.ref.get("streams").?, .logits = b.ref.get("logits").? };
        b.seen = .init(0);
        b.text = null;
        b.t = try .parse(testing.io, a, dir, &.{&Host.served}, "{}");
        errdefer b.t.close(false);
        // Whatever the kit's host would ask for.
        b.t.parsed.spec.native_stages = 0;
        if (format.drafts) try testing.expect(config.draftOn(&b.t.parsed));
        b.t.s = b.g.s;
        var why: abi.Verdict = .{};
        b.t.model = table.load(&.{ .model_dir = .of(dir), .dir = &mem.packDir(), .parsed = &b.t.parsed, .stream = .{ .ctx = b.g.s.ctx }, .dist = dist }, &why) orelse {
            if (std.mem.eql(u8, why.why.slice(), "WeightLayout")) return error.WeightLayout;
            if (std.mem.eql(u8, why.why.slice(), "HY41TP_PluginBuild_Mismatch")) return error.HY41TP_PluginBuild_Mismatch;
            if (std.mem.eql(u8, why.why.slice(), "HY41TP_ONE_EXPERTS_Mismatch")) return error.HY41TP_ONE_EXPERTS_Mismatch;
            refused = why.why;
            return error.LoadFailed;
        };
    }

    pub fn close(b: *Bench) void {
        b.t.close(true);
        b.ref.deinit();
        b.g.deinit();
        b.arena.deinit();
        b.tmp.cleanup();
    }

    /// Reads the next `n` ids into `cache`: the streams after each layer and the logits of all of them, owned by `g`.
    fn step(b: *Bench, g: *ops.Graph, cache: *driver.Cache, at: c_int, n: c_int) !struct { streams: [fixture.layers]A, logits: A } {
        const ids = try g.reshape(try g.sliceAxis(b.ref.get("ids").?, 0, at, at + n), &.{ 1, n });
        var layers: [fixture.layers]u32 = undefined;
        for (&layers, 0..) |*v, i| v.* = @intCast(i);
        var streams: [fixture.layers]A = @splat(.{});
        const logits = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false, .capture_layers = &layers, .captured = &streams }));
        for (&streams) |*x| x.* = try g.adopt(x.*);
        return .{ .streams = streams, .logits = logits };
    }

    /// What this model says at the reference's rows, for as long as it is open.
    pub fn numbers(b: *Bench) !Numbers {
        var cache = try newCache();
        defer cache.deinit();
        const out = try b.step(&b.g, &cache, 0, ids_len);
        const rows = b.ref.get("rows").?;
        const got: Numbers = .{ .streams = try b.g.take(try b.g.concat(&out.streams, 0), rows, 1), .logits = try b.g.reshape(try b.g.take(out.logits, rows, 1), ops.shape(b.want.logits)) };
        try ops.evalMany(&.{ got.streams, got.logits });
        return got;
    }

    /// Reads the ids from `from` on in `parts` into `cache`; every reference row's streams after each layer and logits must be near `want`.
    pub fn expectNear(b: *Bench, cache: *driver.Cache, from: c_int, parts: []const c_int) !void {
        const rows = b.ref.get("rows").?;
        try ops.eval(rows);
        const row = mlx.mlx_array_data_int32(rows).?[0..mlx.mlx_array_size(rows)];
        var at = from;
        for (parts) |n| {
            var g = b.g.scope();
            defer g.deinit();
            const out = try b.step(&g, cache, at, n);
            try ops.eval(out.logits);
            // A cached row left out of the forward's graph would hold what it is made of until some later one reads it.
            for (cache.kv.entries) |e| for ([_]A{ e.keys, e.values }) |x| try testing.expect(mlx.arrayIsAvailable(x));
            b.seen.update(std.mem.sliceAsBytes(mlx.mlx_array_data_float32(out.logits).?[0..mlx.mlx_array_size(out.logits)]));
            for (row, 0..) |r, i| if (r >= at and r < at + n) {
                const k: c_int = @intCast(i);
                for (out.streams, 0..) |x, v| {
                    const want = try g.sliceAxis(try g.sliceAxis(b.want.streams, 0, @intCast(v), @intCast(v + 1)), 1, k, k + 1);
                    try expectRow(&g, try g.sliceAxis(x, 1, r - at, r - at + 1), want, "layer", v, r);
                }
                const want = try g.reshape(try g.sliceAxis(b.want.logits, 0, k, k + 1), &.{ 1, 1, -1 });
                try expectRow(&g, try g.sliceAxis(out.logits, 1, r - at, r - at + 1), want, "logits after layer", fixture.layers - 1, r);
            };
            at += n;
        }
        try testing.expectEqual(ids_len, at);
    }

    /// The ids of `user` behind the first `at`, the reference's from the first again behind the last.
    fn idsFrom(b: *Bench, user: usize, at: usize, out: []u32) !void {
        if (b.text) |text| {
            for (out, at..) |*t, k| {
                var r: std.Random.SplitMix64 = .init((text * users + user) * 100_000 + k);
                t.* = @intCast(r.next() % 240);
            }
            return;
        }
        const ids = b.ref.get("ids").?;
        try ops.eval(ids);
        const id = mlx.mlx_array_data_int32(ids).?[0..ids_len];
        for (out, at..) |*t, k| t.* = @intCast(id[k % id.len]);
    }

    /// The next `n` ids behind what `cache` holds, as a server reads a prompt: the last row's logits `[1, vocabulary]` alone.
    pub fn prompt(b: *Bench, g: *ops.Graph, cache: *driver.Cache, n: c_int) !A {
        const at = cache.pos;
        const tokens = try g.a.alloc(u32, @intCast(n));
        defer g.a.free(tokens);
        try b.idsFrom(0, at, tokens);
        cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
        cache.pos += tokens.len;
        var out: abi.ForwardOut = .{};
        if (!Host.served.forward(b.t.model, &.{
            .mode = if (n == 1) .decode else .prefill,
            .rows = @intCast(n),
            .tokens = .of(tokens),
            .slots = .of(&.{0}),
            .positions = .of(&.{@intCast(at)}),
            .caches = .of(&.{cache.slot.handle()}),
            .cache_ops = Host.real,
        }, &out).isOk()) return error.ForwardFailed;
        return g.adopt(.{ .ctx = out.logits.ctx });
    }

    /// One forward of `n` rows for each of `who`: the ids behind what its cache holds, from the first again behind the last. The logits `[who * n, vocabulary]`, owned by `g`.
    /// One user goes alone, as a server has it. `counts`: the rows of each of several, at most `n`, as a draft round has them; empty = `n`.
    pub fn together(b: *Bench, g: *ops.Graph, caches: []driver.Cache, who: []const usize, n: u32, counts: []const u32) !A {
        const tokens = try g.a.alloc(u32, who.len * n);
        defer g.a.free(tokens);
        var slots: [users]u32 = undefined;
        var positions: [users]u32 = undefined;
        var handles: [users]abi.Handle = undefined;
        for (who, 0..) |u, i| try b.idsFrom(u, caches[u].pos, tokens[i * n ..][0..n]);
        if (who.len == 1) {
            const row = try g.reshape(try g.fromSlice(u32, tokens, &.{@intCast(n)}), &.{ 1, -1 });
            return g.reshape(try g.adopt(try b.t.forward(&caches[who[0]], row, .{ .hidden = false })), &.{ @intCast(n), -1 });
        }
        for (who, 0..) |u, i| {
            const c = &caches[u];
            c.slot = .{ .kv = &c.kv, .ssm = c.entries };
            slots[i] = @intCast(u);
            positions[i] = @intCast(c.pos);
            handles[i] = c.slot.handle();
            c.pos += if (counts.len > 0) counts[i] else n;
        }
        var side: drafter.Side = .{ .counts = counts, .layers = &.{}, .picks = &.{} };
        defer side.clear();
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        m.base.weights.side = &side;
        defer m.base.weights.side = null;
        var out: abi.ForwardOut = .{};
        if (!Host.served.forward(b.t.model, &.{
            .mode = .batched_rows,
            .logits = .all_rows,
            .rows = n,
            .tokens = .of(tokens),
            .slots = .of(slots[0..who.len]),
            .positions = .of(positions[0..who.len]),
            .caches = .of(handles[0..who.len]),
            .cache_ops = Host.real,
        }, &out).isOk()) return error.ForwardFailed;
        return g.adopt(.{ .ctx = out.logits.ctx });
    }

    /// Users with prompts of unlike length, then forwards for changing groups of them: each row's logits must be near those the ids give when
    /// one prompt holds them all. The number of forwards it took.
    pub fn expectUsers(b: *Bench) !usize {
        var whole = try newCache();
        defer whole.deinit();
        const want = (try b.step(&b.g, &whole, 0, ids_len)).logits;
        try ops.eval(want);
        var caches: [users]driver.Cache = undefined;
        for (&caches) |*c| c.* = try newCache();
        defer for (&caches) |*c| c.deinit();
        for (&caches, 0..) |*c, u| {
            var g = b.g.scope();
            defer g.deinit();
            // Those of the last call read all they have, beside others who pick.
            const n: c_int = @intCast(4 + 5 * (u % 16));
            const got = try b.prompt(&g, c, n);
            try expectRow(&g, got, try g.reshape(try g.sliceAxis(want, 1, n - 1, n), &.{ 1, -1 }), "logits of user", u, n - 1);
        }
        const groups = [_]struct { first: usize, count: usize, rows: u32, unlike: bool = false }{
            .{ .first = 0, .count = users, .rows = 1 },
            .{ .first = 9, .count = 11, .rows = 1 },
            .{ .first = 0, .count = 16, .rows = 8 },
            .{ .first = 14, .count = 3, .rows = 5 },
            .{ .first = 5, .count = 1, .rows = 1 },
            .{ .first = 3, .count = users, .rows = 3, .unlike = true },
            .{ .first = 0, .count = 5, .rows = 8, .unlike = true },
        };
        for (groups) |group| {
            var g = b.g.scope();
            defer g.deinit();
            var who: [users]usize = undefined;
            for (who[0..group.count], 0..) |*u, i| u.* = (group.first + i) % users;
            var counts: [users]u32 = @splat(group.rows);
            if (group.unlike) for (&counts, 0..) |*n, i| {
                n.* = @intCast(1 + (3 * i + 7) % group.rows);
            };
            const got = try b.together(&g, &caches, who[0..group.count], group.rows, if (group.unlike) counts[0..group.count] else &.{});
            try ops.eval(got);
            b.seen.update(std.mem.sliceAsBytes(mlx.mlx_array_data_float32(got).?[0..mlx.mlx_array_size(got)]));
            var from: c_int = 0;
            for (who[0..group.count], counts[0..group.count]) |u, count| {
                const at: c_int = @intCast(caches[u].pos);
                const n: c_int = @intCast(count);
                const of = try g.reshape(try g.sliceAxis(want, 1, at - n, at), &.{ n, -1 });
                try expectRow(&g, try g.sliceAxis(got, 0, from, from + n), of, "logits of user", u, at - n);
                from += n;
            }
        }
        return 1 + users + groups.len;
    }

    /// A prompt longer than a window's ring is kept while its own cache moves on, then two others go on from it, as requests with a shared
    /// start do: their logits must be near those of one pass over all of it. The number of forwards it took.
    pub fn expectRestored(b: *Bench) !usize {
        var caches: [4]driver.Cache = undefined;
        for (&caches) |*c| c.* = try newCache();
        defer for (&caches) |*c| c.deinit();
        // The second fills a ring, the third makes it drop rows and ends inside a token group.
        const parts = [_]u32{ 1000, 1111, 500 };
        const want = try b.together(&b.g, &caches, &.{0}, 2611 + 9, &.{});
        try ops.eval(want);
        for (parts) |n| {
            var g = b.g.scope();
            defer g.deinit();
            try ops.eval(try b.together(&g, &caches, &.{1}, n, &.{}));
        }
        try testing.expect(caches[1].kv.entries[config.of(&b.t.parsed).firstWindow().?].base > 0);
        var kept = try caches[1].snapshot();
        defer kept.deinit();
        try b.stray(&caches[1], 5);
        for (caches[2..]) |*c| try c.restore(&kept);
        const groups = [_]struct { who: []const usize, rows: u32 }{ .{ .who = &.{ 2, 3 }, .rows = 1 }, .{ .who = &.{ 3, 2 }, .rows = 5 }, .{ .who = &.{2}, .rows = 3 } };
        for (groups) |group| {
            var g = b.g.scope();
            defer g.deinit();
            const n: c_int = @intCast(group.rows);
            const got = try b.together(&g, &caches, group.who, group.rows, &.{});
            try ops.eval(got);
            b.seen.update(std.mem.sliceAsBytes(mlx.mlx_array_data_float32(got).?[0..mlx.mlx_array_size(got)]));
            for (group.who, 0..) |u, i| {
                const at: c_int = @intCast(caches[u].pos);
                const k: c_int = @intCast(i);
                try expectRow(&g, try g.sliceAxis(got, 0, k * n, (k + 1) * n), try g.sliceAxis(want, 0, at - n, at), "logits of cache", u, at - n);
            }
        }
        return 1 + parts.len + 1 + groups.len;
    }

    /// Builds a forward of `n` tokens behind what `cache` holds, and does not compute it.
    fn unread(b: *Bench, cache: *driver.Cache, n: u32) !void {
        var g = b.g.scope();
        defer g.deinit();
        _ = try g.adopt(try b.t.forward(cache, try g.zeros(&.{ 1, @intCast(n) }, .int32), .{ .hidden = false }));
    }

    /// Reads `n` tokens that do not follow into `cache`.
    fn stray(b: *Bench, cache: *driver.Cache, n: c_int) !void {
        var g = b.g.scope();
        defer g.deinit();
        var ids: [2100]i32 = undefined;
        for (ids[0..@intCast(n)], 0..) |*id, i| id.* = @intCast((100 + i) % 240);
        const logits = try g.adopt(try b.t.forward(cache, try g.fromSlice(i32, ids[0..@intCast(n)], &.{ 1, n }), .{ .hidden = false }));
        try ops.eval(logits);
    }
};

pub fn newCache() !driver.Cache {
    return .init(gpa, fixture.layers);
}

/// Gives `to` the rows that `from` holds of the first `layers`, in `dt` or as they are: numbers of its own, for no cache may write into another's.
pub fn copyRows(g: *ops.Graph, to: *driver.Cache, from: *const driver.Cache, layers: usize, dt: ?ops.Dtype) !void {
    for (to.kv.entries[0..layers], from.kv.entries[0..layers]) |*o, *e| {
        try testing.expectEqual(e.base, o.base);
        for ([_]*A{ &o.keys, &o.values }, [_]A{ e.keys, e.values }) |own, v| {
            try testing.expectEqualSlices(c_int, ops.shape(v), ops.shape(own.*));
            const copy = try g.contiguous(try g.astype(try g.addScalar(try g.astype(v, .float32), 0), dt orelse ops.dtype(v)));
            try ops.eval(copy);
            try mlx.check(mlx.mlx_array_set(own, copy));
        }
    }
}

pub fn expectRow(g: *ops.Graph, got: A, want: A, what: []const u8, layer: usize, row: i32) !void {
    try testing.expectEqualSlices(c_int, ops.shape(want), ops.shape(got));
    const far = try g.max(try g.reshape(try g.abs(try g.sub(got, want)), &.{-1}), 0, false);
    try ops.eval(far);
    var d: f32 = undefined;
    try mlx.check(mlx.mlx_array_item_float32(&d, far));
    if (d < near) return;
    std.debug.print("{s} {d}, row {d}: {e} from the reference\n", .{ what, layer, row, d });
    return error.FarFromReference;
}

test "hy41_tp: a prompt gives the reference's streams after every layer and its logits" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    try b.expectNear(&cache, 0, &.{98});
}

test "hy41_tp: a prompt in parts and single steps behind it give them too" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    // The parts end inside a token group, one of them in the window's first fill.
    for ([_][]const c_int{ &.{ 90, 1, 1, 1, 1, 1, 1, 1, 1 }, &.{ 1, 1, 9, 26, 30, 23, 1, 1, 1, 1, 1, 1, 1, 1 } }) |parts| {
        var cache = try newCache();
        defer cache.deinit();
        try b.expectNear(&cache, 0, parts);
    }
}

test "hy41_tp: up to 38 users of unlike length decode 1 to 8 rows each in one forward, also unlike numbers of them, and each row says what it does alone" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    _ = try b.expectUsers();
}

test "hy41_tp: a kept prompt goes on in other caches past a window's ring, whatever its own cache did since" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    _ = try b.expectRestored();
}

test "hy41_tp: a forward hands its layers over before the host asks for its result, a row alone the first and every fourth" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    for ([_]c_int{ 12, 1 }) |n| {
        const logits = try b.g.adopt(try b.t.forward(&cache, try b.g.zeros(&.{ 1, n }, .int32), .{ .hidden = false }));
        try mlx.check(mlx.mlx_synchronize(b.g.s));
        // Of the six layers a row alone leaves the last, behind 0 and 4, to the host's question.
        for (cache.kv.entries, 0..) |e, i| for ([_]A{ e.keys, e.values }) |x| try testing.expectEqual(n > 1 or i < 5, mlx.arrayIsAvailable(x));
        try testing.expect(!mlx.arrayIsAvailable(logits));
    }
}

test "hy41_tp: MLX's limit for a command buffer is lifted for steps, not for prompts, and put back by the unload" {
    const Limits = struct {
        var mb: i32 = undefined;
        fn move(_: ?*anyopaque, _: i32, to: i32, ops_before: *i32, mb_before: *i32) callconv(.c) abi.Verdict {
            ops_before.* = 50;
            mb_before.* = mb;
            if (to > 0) mb = to;
            return .ok;
        }
    };
    Limits.mb = 50;
    kit.host.BufferSplit.resetForTest();
    defer kit.host.BufferSplit.resetForTest();
    var gpu: kit.abi.host.HostGpu = undefined;
    gpu.ctx = null;
    gpu.command_buffer_limits = &Limits.move;
    {
        var b: Bench = undefined;
        try b.open(.{}, null, null);
        defer b.close();
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        m.split = .{ .gpu = &gpu, .target_mb = plugin.buffer_mb };
        var cache = try newCache();
        defer cache.deinit();
        for ([_]c_int{ 200, 1, 8, 193, 192 }) |n| {
            _ = try b.g.adopt(try b.t.forward(&cache, try b.g.zeros(&.{ 1, n }, .int32), .{ .hidden = false }));
            errdefer std.debug.print("{d} rows\n", .{n});
            try testing.expectEqual(@as(i32, if (n > 192) 50 else plugin.buffer_mb), Limits.mb);
        }
        // Blocks as unlike as in a draft round, which is a step however many rows it reads.
        var two = [_]driver.Cache{ try newCache(), try newCache() };
        defer for (&two) |*c| c.deinit();
        for ([_][2]u32{ .{ 100, 93 }, .{ 100, 92 } }) |counts| {
            _ = try b.together(&b.g, &two, &.{ 0, 1 }, 100, &counts);
            try testing.expectEqual(plugin.buffer_mb, Limits.mb);
        }
    }
    try testing.expectEqual(50, Limits.mb);
}

test "hy41_tp: rows cut back at any place of a token group leave nothing behind" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    for ([_]c_int{ 86, 87, 88, 89 }) |keep| {
        var cache = try newCache();
        defer cache.deinit();
        try b.stray(&cache, 3);
        try cache.kv.truncate(0, b.g.s);
        cache.pos = 0;
        const ids = try b.g.reshape(try b.g.sliceAxis(b.ref.get("ids").?, 0, 0, keep), &.{ 1, keep });
        const logits = try b.g.adopt(try b.t.forward(&cache, ids, .{ .hidden = false }));
        try ops.eval(logits);
        try b.stray(&cache, 7);
        try cache.kv.truncate(@intCast(keep), b.g.s);
        cache.pos = @intCast(keep);
        try b.expectNear(&cache, keep, &.{ 1, 4, 98 - 5 - keep });
    }
}

test "hy41_tp: packed matrices give the numbers their codes stand for, with 4, 5, 6 and 8 bits in the experts" {
    for ([_]u5{ 4, 5, 6, 8 }) |bits| {
        var plain: Bench = undefined;
        try plain.open(.{ .bits = bits, .decoded = true }, null, null);
        defer plain.close();
        var b: Bench = undefined;
        try b.open(.{ .bits = bits }, null, null);
        defer b.close();
        b.want = try plain.numbers();
        var cache = try newCache();
        defer cache.deinit();
        try b.expectNear(&cache, 0, &.{ 90, 1, 7 });
    }
}

test "hy41_tp lossless: experts in 12 bits say what the release's BF16 numbers say, word for word, for few rows and for many" {
    var benches: [2]Bench = undefined;
    var opened: usize = 0;
    defer for (benches[0..opened]) |*b| b.close();
    for (&benches, [_]bool{ false, true }) |*b, lossless| {
        try b.open(.{ .released = true, .rounded = true, .lossless = lossless }, null, null);
        opened += 1;
        try testing.expectEqual(if (lossless) config.Kind.lossless else .affine, config.kind(&b.t.parsed));
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        for (m.base.weights.layers) |*layer| if (layer.mlp == .experts) {
            const e = &layer.mlp.experts;
            try testing.expectEqual(lossless, e.lossless != null);
            // The window leaves some of a bank's numbers out: the list is read.
            if (e.lossless) |x| for ([_]A{ x.gate_up.escapes, x.down.escapes }) |list| try testing.expect(mlx.mlx_array_size(list) > 20);
        };
    }
    var caches: [2][2]driver.Cache = undefined;
    for (&caches) |*cs| for (cs) |*c| {
        c.* = try newCache();
    };
    defer for (&caches) |*cs| for (cs) |*c| c.deinit();
    // Three picks of eight experts: up to two rows read the picked ones alone.
    for ([_]struct { []const usize, u32 }{ .{ &.{0}, 60 }, .{ &.{1}, 1 }, .{ &.{0}, 1 }, .{ &.{ 0, 1 }, 1 }, .{ &.{1}, 2 }, .{ &.{ 1, 0 }, 8 }, .{ &.{0}, 1 } }) |call| {
        errdefer std.debug.print("{d} rows of {d} users\n", .{ call[1], call[0].len });
        var g = benches[0].g.scope();
        defer g.deinit();
        const want = try benches[0].together(&g, &caches[0], call[0], call[1], &.{});
        const got = try benches[1].together(&g, &caches[1], call[0], call[1], &.{});
        const same = try g.call(mlx.mlx_array_equal, .{ want, got, false });
        try ops.eval(same);
        var yes: bool = undefined;
        try mlx.check(mlx.mlx_array_item_bool(&yes, same));
        try testing.expect(yes);
    }
}

test "hy41_tp lossless: at the release's widths a pack without loss loads and builds every kind of pass" {
    var b: Bench = undefined;
    try b.open(.{ .released = true, .rounded = true, .lossless = true, .wide = true, .many = true }, null, null);
    defer b.close();
    var caches: [3]driver.Cache = undefined;
    for (&caches) |*c| c.* = try newCache();
    defer for (&caches) |*c| c.deinit();
    // Below 32 rows nothing is computed.
    for ([_]u32{ 31, 1, 8 }) |n| for (&caches) |*c| try b.unread(c, n);
    var g = b.g.scope();
    defer g.deinit();
    for ([_]u32{ 1, 8 }, [_][]const u32{ &.{}, &.{ 3, 8, 1 } }) |n, counts| _ = try b.together(&g, &caches, &.{ 2, 0, 1 }, n, counts);
}

test "hy41_tp lossless: a load begins with the experts' kernels usable and none launched, whatever the load before it found" {
    const ll = @import("fast/expert12.zig");
    defer ll.load();
    ll.usable = false;
    ll.launched = .{ .few = 1, .plan = 2, .stream = 3, .sorted = 4 };
    var b: Bench = undefined;
    try b.open(.{ .released = true, .rounded = true, .lossless = true }, null, null);
    defer b.close();
    try testing.expect(ll.usable);
    try testing.expectEqual(@TypeOf(ll.launched){}, ll.launched);
}

test "hy41_tp lossless: with 512 experts the experts of a pack without loss miss only the GPU, in a prompt, single rows, a draft's rows and several users" {
    var b: Bench = undefined;
    try b.open(.{ .released = true, .rounded = true, .lossless = true, .wide = true, .many = true }, null, null);
    defer b.close();
    forgetDeclined();
    trunk.submits = false;
    defer trunk.submits = true;
    const before = @import("fast/expert12.zig").launched;
    var caches: [3]driver.Cache = undefined;
    for (&caches) |*c| c.* = try newCache();
    defer for (&caches) |*c| c.deinit();
    // Below 32 rows nothing is computed.
    for ([_]u32{ 31, 1, 8 }) |n| for (&caches) |*c| try b.unread(c, n);
    var g = b.g.scope();
    defer g.deinit();
    for ([_]u32{ 1, 8 }, [_][]const u32{ &.{}, &.{ 3, 8, 1 } }) |n, counts| _ = try b.together(&g, &caches, &.{ 2, 0, 1 }, n, counts);
    try testing.expect(declined.seen(.experts).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(!declined.seen(.experts).kit);
    try testing.expectEqual(before, @import("fast/expert12.zig").launched);
}

test "hy41_tp gpu lossless: the model with the 12-bit experts' kernels says what it says with MLX's BF16 numbers, and every width takes its own launch" {
    try @import("fast/testkit.zig").needNax();
    const ll = @import("fast/expert12.zig");
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .released = true, .rounded = true, .lossless = true, .wide = true }, null, null);
    defer b.close();
    defer ll.usable = true;
    try testing.expect(ll.usable);
    var with: [18]driver.Cache = undefined;
    var without: [18]driver.Cache = undefined;
    for ([_]*[18]driver.Cache{ &with, &without }) |cs| for (cs) |*c| {
        c.* = try newCache();
    };
    defer for ([_]*[18]driver.Cache{ &with, &without }) |cs| for (cs) |*c| c.deinit();
    const every = [_]usize{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2 };
    // The launch that at least one layer of the call must take: by its rows, and whether each row is another request's.
    const calls = [_]struct { who: []const usize, rows: u32, counts: []const u32 = &.{}, way: ll.Way }{
        .{ .who = &.{0}, .rows = 2100, .way = .sorted },
        .{ .who = &.{1}, .rows = 900, .way = .sorted },
        .{ .who = &.{2}, .rows = 31, .way = .plan },
        .{ .who = &.{0}, .rows = 1, .way = .few },
        .{ .who = &.{0}, .rows = 4, .way = .few },
        .{ .who = &.{0}, .rows = 8, .way = .plan },
        .{ .who = &.{ 2, 0, 1 }, .rows = 1, .way = .few },
        .{ .who = &.{ 1, 0, 2 }, .rows = 8, .way = .plan },
        .{ .who = &.{ 2, 0, 1 }, .rows = 8, .counts = &.{ 3, 8, 1 }, .way = .plan },
        .{ .who = &every, .rows = 1, .way = .plan },
        .{ .who = &every, .rows = 16, .counts = &(@as([12]u32, @splat(16)) ++ [_]u32{ 1, 2, 3, 4, 5, 1 }), .way = .plan },
        .{ .who = &every, .rows = 16, .counts = &@as([18]u32, @splat(16)), .way = .plan },
        .{ .who = &.{1}, .rows = 1, .way = .few },
    };
    const countOf = struct {
        fn of(x: @TypeOf(ll.launched), way: ll.Way) usize {
            return switch (way) {
                .few => x.few,
                .plan => x.plan,
                .stream => x.stream,
                .sorted => x.sorted,
            };
        }
    }.of;
    for (calls, 0..) |call, i| {
        var g = b.g.scope();
        defer g.deinit();
        forgetDeclined();
        const before = ll.launched;
        const got = try b.together(&g, &with, call.who, call.rows, call.counts);
        try ops.eval(got);
        const ran = ll.launched;
        errdefer std.debug.print("call {d}: {d} rows of {d} users; launches few {d}, plan {d}, sorted {d}\n", .{ i, call.rows, call.who.len, ran.few - before.few, ran.plan - before.plan, ran.sorted - before.sorted });
        if (declined.seen(.experts).kit or !declined.seen(.experts).why.eql(.empty)) return error.KernelDeclined;
        try testing.expect(countOf(ran, call.way) > countOf(before, call.way));
        // The same pack with the kernels off: MLX makes the picked experts' BF16 numbers and multiplies them.
        ll.usable = false;
        const want = try b.together(&g, &without, call.who, call.rows, call.counts);
        try ops.eval(want);
        ll.usable = true;
        try testing.expectEqual(ran, ll.launched);
        const far = try g.sqrt(try g.div(try g.sum(try g.reshape(try g.square(try g.sub(got, want)), &.{-1}), 0, false), try g.sum(try g.reshape(try g.square(want), &.{-1}), 0, false)));
        try ops.eval(far);
        var d: f32 = undefined;
        try mlx.check(mlx.mlx_array_item_float32(&d, far));
        std.debug.print("lossless call {d}: {d} rows of {d} users, {t}: {e} from MLX's BF16 numbers\n", .{ i, call.rows, call.who.len, call.way, d });
        try testing.expect(d < 0.3);
    }
}

test "hy41_tp: a pack in the release's types caches in BF16, and its streams and logits are F32" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true }, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    for ([_][2]c_int{ .{ 0, 90 }, .{ 90, 1 } }) |k| {
        var g = b.g.scope();
        defer g.deinit();
        const out = try b.step(&g, &cache, k[0], k[1]);
        for (out.streams) |x| try testing.expectEqual(.float32, ops.dtype(x));
        try testing.expectEqual(.float32, ops.dtype(out.logits));
        try ops.eval(out.logits);
    }
    for (cache.kv.entries) |e| for ([_]A{ e.keys, e.values }) |x| try testing.expectEqual(.bfloat16, ops.dtype(x));
}

test "hy41_tp: at the release's widths the kernels of attention, index, experts, streams and Engram tables miss only the GPU" {
    // The way back from blocks computes at once; from ordinary rows it stays a graph.
    const readers = @import("fast/experts.zig");
    readers.test_one = false;
    defer readers.test_one = null;
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    forgetDeclined();
    trunk.submits = false;
    defer trunk.submits = true;
    var caches: [20]driver.Cache = undefined;
    for (&caches) |*c| c.* = try newCache();
    defer for (&caches) |*c| c.deinit();
    // Nothing is computed: the calls depend on shapes and places only.
    var at: u32 = 0;
    while (at < 2100) : (at += 31) try b.unread(&caches[0], 31);
    for ([_]u32{ 1, 1, 1, 1, 8 }) |n| try b.unread(&caches[0], n);
    try b.unread(&caches[1], 5);
    try b.unread(&caches[2], 31);
    for ([_]u32{ 1, 8, 1, 8 }, [_][]const u32{ &.{}, &.{}, &.{}, &.{ 3, 8, 1 } }) |n, counts| {
        var g = b.g.scope();
        defer g.deinit();
        _ = try b.together(&g, &caches, &.{ 2, 0, 1 }, n, counts);
    }
    for (caches[3..]) |*c| try b.unread(c, 3);
    var who: [caches.len]usize = undefined;
    for (&who, 0..) |*u, i| u.* = i;
    var g = b.g.scope();
    defer g.deinit();
    _ = try b.together(&g, &caches, &who, 1, &.{});
    try testing.expect(declined.seen(.attention).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.seen(.picks).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.seen(.index_rows).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.seen(.experts).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.seen(.streams).why.eql(.initOne(.no_gpu)));
    try testing.expect(declined.seen(.engram_gate).why.eql(.initOne(.no_gpu)));
    try testing.expect(declined.seen(.engram_hash).why.eql(.initOne(.no_gpu)));
    try testing.expect(declined.seen(.kv_rows).why.eql(.initOne(.no_gpu)));
    try testing.expect(declined.seen(.route).why.eql(.initOne(.no_gpu)));
}

test "hy41_tp: at the release's widths and types the drafter's kernels miss only the GPU" {
    var b: Bench = undefined;
    try b.open(.{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
    defer b.close();
    forgetDeclined();
    trunk.submits = false;
    defer trunk.submits = true;
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    const own = &m.rounds.?;
    // As a target's indexed layer caches them, after 5 tokens and after about as many as it reads.
    var from: [2]drafter.Source = undefined;
    var rows: [2]A = undefined;
    for (&from, &rows, [_]c_int{ 5, 2041 }) |*f, *x, n| {
        x.* = try b.g.zeros(&.{ n, 512 + 64 }, .bfloat16);
        f.* = .{ .past = @intCast(n), .hidden = try b.g.zeros(&.{ 1, 3072 }, .float32), .history = x[0..1] };
    }
    // Nothing is computed.
    _ = try drafter.draft(&own.d, &own.t, &b.g, &from, try b.g.zeros(&.{2}, .int32), 7);
    try testing.expect(declined.seen(.attention).why.eql(.initOne(.no_matrix_unit)));
    try testing.expect(declined.seen(.kv_rows).why.eql(.initOne(.no_gpu)));
}

fn forgetDeclined() void {
    inline for (comptime std.enums.values(declined.Kernel)) |k| declined.seen(k).* = .{};
}

test "hy41_tp gpu forward: the kernels together give what the plain path does, for prompts, single rows, a draft's rows and several users" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    const forms = @import("forms.zig");
    const saved = forms.probe;
    defer forms.probe = saved;
    // Every kernel declines F32.
    var plain: Bench = undefined;
    try plain.openOn(mlx.gpuStream(), .{ .bits = 4, .wide = true }, null, null);
    defer plain.close();
    var fast: [18]driver.Cache = undefined;
    var slow: [18]driver.Cache = undefined;
    for ([_]*[18]driver.Cache{ &fast, &slow }) |cs| for (cs) |*c| {
        c.* = try newCache();
    };
    defer for ([_]*[18]driver.Cache{ &fast, &slow }) |cs| for (cs) |*c| c.deinit();
    // More users than a call of the kernels takes.
    const every = [_]usize{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2 };
    const calls = [_]struct { who: []const usize, rows: u32, counts: []const u32 = &.{} }{
        .{ .who = &.{0}, .rows = 2100 },
        .{ .who = &.{1}, .rows = 5 },
        .{ .who = &.{2}, .rows = 31 },
        .{ .who = &.{0}, .rows = 1 },
        .{ .who = &.{0}, .rows = 8 },
        .{ .who = &.{ 2, 0, 1 }, .rows = 1 },
        .{ .who = &.{ 1, 0, 2 }, .rows = 8 },
        .{ .who = &.{ 0, 2 }, .rows = 1 },
        .{ .who = &.{0}, .rows = 9 },
        .{ .who = &.{ 2, 0, 1 }, .rows = 8, .counts = &.{ 3, 8, 1 } },
        .{ .who = &.{ 0, 2 }, .rows = 8 },
        .{ .who = &.{ 0, 2, 1 }, .rows = 1 },
        .{ .who = &every, .rows = 1 },
        // Rounds past the decode kernels' rows: 208 unlike blocks' and 288.
        .{ .who = &every, .rows = 16, .counts = &(@as([12]u32, @splat(16)) ++ [_]u32{ 1, 2, 3, 4, 5, 1 }) },
        .{ .who = &every, .rows = 16, .counts = &@as([18]u32, @splat(16)) },
        .{ .who = &every, .rows = 1 },
    };
    for (calls, 0..) |call, i| {
        var g = b.g.scope();
        defer g.deinit();
        forgetDeclined();
        forms.probe = .{};
        const got = try b.together(&g, &fast, call.who, call.rows, call.counts);
        const rows = ops.shape(got)[0];
        if (rows >= 9 and rows <= 16) try testing.expect(forms.probe.product > 0);
        inline for (comptime std.enums.values(declined.Kernel)) |k| if (declined.seen(k).kit or !declined.seen(k).why.eql(.empty)) {
            std.debug.print("call {d}: {t} took the plain path\n", .{ i, k });
            return error.KernelDeclined;
        };
        const want = try plain.together(&g, &slow, call.who, call.rows, call.counts);
        const far = try g.sqrt(try g.div(try g.sum(try g.reshape(try g.square(try g.sub(got, want)), &.{-1}), 0, false), try g.sum(try g.reshape(try g.square(want), &.{-1}), 0, false)));
        try ops.eval(far);
        var d: f32 = undefined;
        try mlx.check(mlx.mlx_array_item_float32(&d, far));
        errdefer std.debug.print("call {d}: {e} from the plain path\n", .{ i, d });
        // Rounding to BF16 alone moves them by up to 8 % on the CPU.
        try testing.expect(d < 0.3);
    }
}

test "hy41_tp gpu forward: a load without room for the experts' blocks says the same words as one with them" {
    try @import("fast/testkit.zig").needNax();
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    const readers = @import("fast/experts.zig");
    defer readers.test_one = null;
    var benches: [3]Bench = undefined;
    var opened: usize = 0;
    defer for (benches[0..opened]) |*b| b.close();
    for (&benches, [_]u64{ 1 << 40, 1 << 30, 1 << 40 }, [_]bool{ true, false, false }) |*b, bytes, on| {
        readers.test_one = opened == 2;
        machine.device_working_set = bytes;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
        opened += 1;
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        for (m.base.weights.layers) |*layer| if (layer.mlp == .experts) {
            try testing.expectEqual(on, layer.mlp.experts.blocks != null);
            try testing.expectEqual(opened == 3, layer.mlp.experts.blocks_only);
        };
    }
    var caches: [3][3]driver.Cache = undefined;
    for (&caches) |*cs| for (cs) |*c| {
        c.* = try newCache();
    };
    defer for (&caches) |*cs| for (cs) |*c| c.deinit();
    for ([_]struct { []const usize, u32 }{ .{ &.{0}, 600 }, .{ &.{1}, 40 }, .{ &.{2}, 9 }, .{ &.{0}, 1 }, .{ &.{ 0, 1, 2 }, 1 }, .{ &.{ 1, 0, 2 }, 8 } }) |call| {
        var g = benches[0].g.scope();
        defer g.deinit();
        const with = try benches[0].together(&g, &caches[0], call[0], call[1], &.{});
        for (benches[1..], caches[1..]) |*b, *cs| {
            const without = try b.together(&g, cs, call[0], call[1], &.{});
            const same = try g.call(mlx.mlx_array_equal, .{ with, without, false });
            try ops.eval(same);
            var yes: bool = undefined;
            try mlx.check(mlx.mlx_array_item_bool(&yes, same));
            errdefer std.debug.print("{d} rows of {d} users\n", .{ call[1], call[0].len });
            try testing.expect(yes);
        }
    }
}

test "hy41_tp gpu forward: a prompt whose streams are written over the old ones has every word of one with new streams, also behind captured layers" {
    try @import("fast/testkit.zig").needNax();
    defer hc.in_place = true;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    const layers = config.of(&b.t.parsed).num_hidden_layers;
    const all = [_]u32{ 0, 1, 2 };
    var most: usize = 0;
    for ([_][]const u32{ &.{}, &all }) |which| {
        var g = b.g.scope();
        defer g.deinit();
        var tokens: [905]i32 = undefined;
        for (&tokens, 0..) |*o, i| o.* = @intCast((i * i + 7 * i) % 251);
        const ids = try g.fromSlice(i32, &tokens, &.{ 1, tokens.len });
        var caches: [2]driver.Cache = undefined;
        for (&caches) |*c| c.* = try newCache();
        defer for (&caches) |*c| c.deinit();
        var said: [2][1 + all.len + 2 * fixture.layers]A = undefined;
        const n = 1 + which.len + 2 * layers;
        for (&caches, &said, 0..) |*cache, *got, k| {
            hc.in_place = k == 1;
            const before = hc.placed;
            var streams: [all.len]A = @splat(.{});
            got[0] = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false, .capture_layers = which, .captured = streams[0..which.len] }));
            for (streams[0..which.len], got[1..][0..which.len]) |x, *o| o.* = try g.adopt(x);
            for (cache.kv.entries[0..layers], 0..) |*e, i| got[1 + which.len + 2 * i ..][0..2].* = .{ try g.sliceAxis(e.keys, 2, 0, @min(ops.shape(e.keys)[2], tokens.len)), try g.sliceAxis(e.values, 2, 0, @min(ops.shape(e.values)[2], tokens.len)) };
            try ops.asyncMany(got[0..n]);
            const placed = hc.placed - before;
            errdefer std.debug.print("{d} layers captured, {d} launches wrote in place\n", .{ which.len, placed });
            if (k == 0) try testing.expectEqual(@as(usize, 0), placed) else if (which.len == 0) {
                // Not the first launch, nor one behind a table, nor the last row's alone.
                try testing.expect(placed >= layers and placed < 2 * layers);
                most = placed;
            } else try testing.expect(placed > 0 and placed < most);
        }
        for (said[0][0..n], said[1][0..n], 0..) |x, y, i| {
            const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
            try ops.eval(same);
            var yes: bool = undefined;
            try mlx.check(mlx.mlx_array_item_bool(&yes, same));
            errdefer std.debug.print("array {d} of {d}, {d} layers captured\n", .{ i, n, which.len });
            try testing.expect(yes);
        }
    }
}

/// The most memory that a pass over `ids` takes beside what is there before it.
fn taken(b: *Bench, cache: *driver.Cache, ids: A) !u64 {
    var before: usize = undefined;
    var most: usize = undefined;
    try mlx.check(mlx.mlx_get_active_memory(&before));
    try mlx.check(mlx.mlx_reset_peak_memory());
    const logits = try b.t.forward(cache, ids, .{ .hidden = false });
    defer _ = mlx.mlx_array_free(logits);
    try ops.eval(logits);
    try mlx.check(mlx.mlx_get_peak_memory(&most));
    cache.kv.evalState();
    return most - before;
}

test "hy41_tp: the prompt bill holds what a pass allocates, and less than three times that" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    const ids = try b.g.zeros(&.{ 1, 512 }, .int32);
    for (0..2) |i| {
        const got = try taken(&b, &cache, ids);
        const c = config.of(&b.t.parsed);
        const seq = 512 * (i + 1);
        // The tiny pack's streams are F32, so its caches are too: twice the bytes the bill counts.
        const billed = bill.passBytes(c, seq, 512, false) + 2 * bill.cached(c, seq, seq);
        errdefer std.debug.print("pass {d}: {d} bytes allocated, {d} billed\n", .{ i, got, billed });
        try testing.expect(got <= billed and billed < 3 * got);
    }
}

test "hy41_tp gpu forward: the prompt bill holds what the kernels allocate" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    const ids = try b.g.zeros(&.{ 1, 2048 }, .int32);
    // What the first pass of a load makes and keeps is not a pass's.
    for (0..2) |i| {
        var cache = try newCache();
        defer cache.deinit();
        for (1..3) |n| {
            const got = try taken(&b, &cache, ids);
            const c = config.of(&b.t.parsed);
            const billed = bill.passBytes(c, 2048 * n, 2048, true) + bill.cached(c, 2048 * n, 2048 + 512);
            errdefer std.debug.print("{d} tokens: {d} bytes allocated, {d} billed\n", .{ 2048 * n, got, billed });
            if (i > 0) try testing.expect(got <= billed);
        }
    }
}

/// Prints how many numbers of `x` and `y` differ, and the first place that does.
fn printPlace(g: *ops.Graph, x: A, y: A) !void {
    const same = try g.astype(try g.reshape(try g.equal(x, y), &.{-1}), .int32);
    const other = try g.sub(try g.scalar(1, .int32), same);
    const count = try g.sum(other, 0, false);
    const first = try g.call(mlx.mlx_argmax_axis, .{ other, 0, false });
    const place = try g.astype(first, .int32);
    var n: [2]i32 = undefined;
    for ([_]A{ count, place }, &n) |a, *o| {
        try ops.eval(a);
        try mlx.check(mlx.mlx_array_item_int32(o, a));
    }
    var v: [2]f32 = undefined;
    for ([_]A{ x, y }, &v) |a, *o| {
        const one = try g.astype(try g.sliceAxis(try g.reshape(a, &.{-1}), 0, n[1], n[1] + 1), .float32);
        try ops.eval(one);
        try mlx.check(mlx.mlx_array_item_float32(o, one));
    }
    std.debug.print("  {d} numbers differ, the first at {d} of the flat array: {e}, {e}\n", .{ n[0], n[1], v[0], v[1] });
}

/// Single steps behind a prompt of `behind` tokens give the same words with a row's own texts of attn_out and of the streams and an Engram layer's
/// own launches as with the longer ones, after every layer, in the logits and in the caches.
fn expectSameWords(b: *Bench, behind: c_int) !void {
    const layers = config.of(&b.t.parsed).num_hidden_layers;
    const own = [_]*@TypeOf(attn.out_vec_kernel){ &attn.out_vec_kernel, &hc.row_one_kernel };
    var longer = [_]@TypeOf(attn.out_vec_kernel){ @import("fast/attn_test.zig").plain_out_vec, hc.row_kernel };
    // A text runs once its kernel is there.
    for (own) |k| k.handle = null;
    for (&longer) |*k| k.handle = null;
    defer rows_at_once.at_once = true;
    var caches: [2]driver.Cache = undefined;
    for (&caches) |*c| c.* = try newCache();
    defer for (&caches) |*c| c.deinit();
    for (&caches) |*c| try b.stray(c, behind);
    for (0..5) |n| {
        var g = b.g.scope();
        defer g.deinit();
        const ids = try g.fromSlice(i32, &.{@as(i32, @intCast(100 + 7 * n))}, &.{ 1, 1 });
        var which: [fixture.layers]u32 = undefined;
        for (&which, 0..) |*v, i| v.* = @intCast(i);
        var said: [2][1 + 3 * fixture.layers]A = undefined;
        for (&caches, &said, 0..) |*cache, *got, k| {
            if (k == 0) for (own, &longer) |x, *y| std.mem.swap(@TypeOf(y.*), x, y);
            defer if (k == 0) for (own, &longer) |x, *y| std.mem.swap(@TypeOf(y.*), x, y);
            rows_at_once.at_once = k == 1;
            attention.ties = k == 1;
            defer attention.ties = true;
            var streams: [fixture.layers]A = @splat(.{});
            got[0] = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false, .capture_layers = which[0..layers], .captured = streams[0..layers] }));
            for (streams[0..layers], cache.kv.entries[0..layers], 0..) |x, *e, i| {
                got[1 + 3 * i] = try g.adopt(x);
                for ([_]A{ e.keys, e.values }, 2..) |y, at| got[3 * i + at] = try g.sliceAxis(y, 2, 0, @min(ops.shape(y)[2], behind + 1 + @as(c_int, @intCast(n))));
            }
        }
        for (said[0][0 .. 1 + 3 * layers], said[1][0 .. 1 + 3 * layers], 0..) |x, y, i| {
            const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
            try ops.eval(same);
            var yes: bool = undefined;
            try mlx.check(mlx.mlx_array_item_bool(&yes, same));
            if (yes) continue;
            const what = if (i == 0) "logits" else ([_][]const u8{ "streams", "keys", "values" })[(i - 1) % 3];
            std.debug.print("OTHER WORDS: {d} tokens cached, step {d}, layer {d}, {s} {any}\n", .{ behind, n, if (i == 0) layers else (i - 1) / 3, what, ops.shape(x) });
            try printPlace(&g, x, y);
            return error.OtherWords;
        }
    }
    for ([_]bool{ own[0].handle != null, longer[0].handle != null }) |ran| try testing.expect(ran);
    try testing.expect(own[1].handle != null and longer[1].handle != null);
    try testing.expect(rows_at_once.gate_kernel.handle != null and rows_at_once.hash_kernel.handle != null);
}

test "hy41_tp five: single steps from the five rows give the reference's streams after every layer and its logits" {
    defer five.steps = five.kernels;
    five.steps = five_test.operations;
    // Floats, then codes.
    for ([_]fixture.Format{ .{}, .{ .bits = 4 } }) |format| {
        var b: Bench = undefined;
        try b.open(format, null, null);
        defer b.close();
        if (format.bits != null) b.want = try b.numbers();
        var cache = try newCache();
        defer cache.deinit();
        five_test.entered = 0;
        // One by one from the first token: an indexed layer begins so until it picks groups.
        try b.expectNear(&cache, 0, &(@as([40]c_int, @splat(1)) ++ [_]c_int{ 47, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }));
        try testing.expect(five_test.entered > 0);
    }
}

test "hy41_tp: a step alone makes the second table's five products and one of the first's early, more rows none" {
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    // The tables stand before layers 1 and 4.
    for ([_]struct { c_int, usize }{ .{ 3, 0 }, .{ 1, 6 } }) |x| {
        trunk.products_early = 0;
        try b.stray(&cache, x[0]);
        errdefer std.debug.print("{d} rows\n", .{x[0]});
        try testing.expectEqual(x[1], trunk.products_early);
    }
}

test "hy41_tp: a step alone ties the index rows of the layers that pick groups, and with and without that it gives the reference's streams" {
    defer attention.ties = true;
    for ([_]bool{ true, false }) |ties| {
        attention.ties = ties;
        var b: Bench = undefined;
        try b.open(.{}, null, null);
        defer b.close();
        var cache = try newCache();
        defer cache.deinit();
        attention.tied = 0;
        // More rows than one, one behind too few tokens to pick from, more again, and eleven that pick. Layers 0, 1 and 5 have an index.
        try b.expectNear(&cache, 0, &([_]c_int{ 3, 1, 83 } ++ @as([11]c_int, @splat(1))));
        try testing.expectEqual(@as(usize, if (ties) 11 * 3 else 0), attention.tied);
    }
}

/// Groups of requests whose texts of `behind` tokens make the indexed layers pick, on one rank of a pair over a link that runs when MLX evaluates
/// the round: with each of the three orders and with all the logits and the caches must be those of neither, to the last bit.
fn expectSameOrders(b: *Bench, comptime behind: u32) !void {
    const cfg = config.of(&b.t.parsed);
    const layers = cfg.num_hidden_layers;
    var indexed: usize = 0;
    for (0..layers) |i| indexed += @intFromBool(cfg.indexed(i));
    defer {
        attention.round_order = true;
        attention.behind_picks = true;
        attention.gate_beside = true;
        attention.gate_rows = attention.gate_least;
        indexer.round_least = indexer.least_scores;
    }
    indexer.round_least = 1;
    // Between the rounds of two requests and the others.
    attention.gate_rows = 5;
    b.text = 3;
    const arms = [_][3]bool{ .{ false, false, false }, .{ true, false, false }, .{ false, true, false }, .{ false, false, true }, .{ true, true, true } };
    // More than a launch reads the caches of.
    const most = attn.max_users + 2;
    var caches: [arms.len][most]driver.Cache = undefined;
    for (&caches) |*of| for (of) |*c| {
        c.* = try newCache();
    };
    defer for (&caches) |*of| for (of) |*c| c.deinit();
    for (&caches) |*of| for (of, 0..) |*c, u| {
        var g = b.g.scope();
        defer g.deinit();
        var ids: [behind]u32 = undefined;
        try b.idsFrom(u, 0, &ids);
        try ops.eval(try g.adopt(try b.t.forward(c, try g.fromSlice(u32, &ids, &.{ 1, behind }), .{ .hidden = false })));
    };
    // The link gives this rank's picks for the other's rows too, so all texts are as long.
    for ([_]struct { users: usize, rows: u32, unlike: bool }{
        .{ .users = most, .rows = 1, .unlike = false },
        .{ .users = most, .rows = 4, .unlike = true },
        .{ .users = 5, .rows = 4, .unlike = true },
        .{ .users = 2, .rows = 1, .unlike = false },
    }) |x| {
        var g = b.g.scope();
        defer g.deinit();
        var who: [most]usize = undefined;
        var counts: [most]u32 = undefined;
        for (&who, &counts, 0..) |*u, *n, i| {
            u.* = i;
            n.* = @intCast(1 + (3 * i + 2) % x.rows);
        }
        var said: [arms.len]A = undefined;
        for (arms, &caches, &said) |arm, *of, *logits| {
            attention.round_order, attention.behind_picks, attention.gate_beside = arm;
            attention.ordered = 0;
            attention.filled = 0;
            attention.gated = 0;
            logits.* = try b.together(&g, of, who[0..x.users], x.rows, if (x.unlike) counts[0..x.users] else &.{});
            try ops.eval(logits.*);
            try testing.expectEqual(@as(usize, if (arm[0]) layers else 0), attention.ordered);
            try testing.expectEqual(@as(usize, if (arm[1]) indexed else 0), attention.filled);
            try testing.expectEqual(@as(usize, if (arm[2] and x.users > 2) layers else 0), attention.gated);
        }
        for (arms[1..], caches[1..], said[1..]) |arm, *of, logits| {
            errdefer std.debug.print("OTHER WORDS: {any}, order {}, behind the picks {}, gate {}\n", .{ x, arm[0], arm[1], arm[2] });
            try testing.expect(try equal(&g, said[0], logits));
            for (caches[0][0..x.users], of[0..x.users]) |*c, *d| for (c.kv.entries[0..layers], d.kv.entries[0..layers]) |*e, *f| {
                try testing.expectEqual(c.pos, d.pos);
                for ([_]A{ e.keys, e.values }, [_]A{ f.keys, f.values }) |y, z| {
                    const n = @min(ops.shape(y)[2], @as(c_int, @intCast(c.pos)));
                    try testing.expect(try equal(&g, try g.sliceAxis(y, 2, 0, n), try g.sliceAxis(z, 2, 0, n)));
                }
            };
        }
    }
}

fn equal(g: *ops.Graph, x: A, y: A) !bool {
    const same = try g.call(mlx.mlx_array_equal, .{ x, y, false });
    try ops.eval(same);
    var yes: bool = undefined;
    try mlx.check(mlx.mlx_array_item_bool(&yes, same));
    return yes;
}

test "hy41_tp round order: launches side by side and work in front of the wait for picks change no word, on either rank" {
    const Later = @import("pair_test.zig").Later;
    for (0..2) |rank| {
        errdefer std.debug.print("rank {d}\n", .{rank});
        var b: Bench = undefined;
        try b.open(.{}, &.{ .rank = @intCast(rank), .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
        defer b.close();
        try expectSameOrders(&b, 44);
    }
}

test "hy41_tp gpu round order: nor do they at the release's widths, behind 2,100 tokens a request" {
    try @import("fast/testkit.zig").needNax();
    const Later = @import("pair_test.zig").Later;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .many = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    try expectSameOrders(&b, 2100);
}

test "hy41_tp gpu one row: its own texts give single steps the words of the longer ones, after every layer, in the logits and the caches" {
    try @import("fast/testkit.zig").needNax();
    defer five.steps = five.kernels;
    // attn_out's texts take up to 32 heads: every layer of half a model, of a whole one the indexed layers alone, and reads of 449 tokens or
    // more. Behind 2,100 tokens the indexed layers pick groups.
    for ([_]struct { half: bool, behind: c_int }{
        .{ .half = false, .behind = 41 },
        .{ .half = false, .behind = 460 },
        .{ .half = true, .behind = 460 },
        .{ .half = true, .behind = 1000 },
        .{ .half = true, .behind = 2100 },
    }) |x| {
        errdefer std.debug.print("{s} the heads, {d} tokens cached\n", .{ if (x.half) "half" else "all", x.behind });
        var b: Bench = undefined;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .half = x.half }, null, null);
        defer b.close();
        // The attention's streams have a text of their own where a layer begins with the five rows.
        for ([_]bool{ false, true }) |with| {
            five.steps = five.kernels;
            if (!with) five.steps.enter = &five_test.declines;
            try expectSameWords(&b, x.behind);
        }
    }
}

test "hy41_tp gpu one row: a chat's first tokens, one a step, find the same Engram rows in one launch, with none, one and more before them" {
    try @import("fast/testkit.zig").needNax();
    defer rows_at_once.at_once = true;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    var caches: [2]driver.Cache = undefined;
    for (&caches) |*c| c.* = try newCache();
    defer for (&caches) |*c| c.deinit();
    // A text runs once its kernel is there.
    rows_at_once.hash_kernel.handle = null;
    for (0..6) |n| {
        var g = b.g.scope();
        defer g.deinit();
        const ids = try g.fromSlice(i32, &.{@as(i32, @intCast(90 + 11 * n))}, &.{ 1, 1 });
        var logits: [2]A = undefined;
        for (&logits, &caches, [_]bool{ false, true }) |*x, *cache, one| {
            rows_at_once.at_once = one;
            x.* = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false }));
            try testing.expectEqual(one or n > 0, rows_at_once.hash_kernel.handle != null);
        }
        const same = try g.call(mlx.mlx_array_equal, .{ logits[0], logits[1], false });
        try ops.eval(same);
        var yes: bool = undefined;
        try mlx.check(mlx.mlx_array_item_bool(&yes, same));
        errdefer std.debug.print("{d} tokens before it\n", .{n});
        try testing.expect(yes);
    }
}

test "hy41_tp gpu one row: steps whose sums cross to the CPU have the same words with the launches that ring and wait themselves" {
    if (!fast_launch.rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    const ring = @import("fast/ring_test.zig");
    try ring.needFastFences();
    const Later = @import("pair_test.zig").Later;
    const counts = kit.blocks.fence_inside.counts;
    const kernel = &kit.blocks.qmm.rowqmv.ring_kernel;
    const waits = &@import("fast/waits.zig").forced;
    defer waits.* = null;
    trunk.submits = false;
    defer trunk.submits = true;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .half = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    const plain = try ring.withoutRing();
    defer _ = mlx.mlx_fast_metal_kernel_free(plain);
    const steps = 5;
    // Behind 2,100 tokens the last layer picks groups, and enters by itself.
    for ([_]c_int{ 41, 1000, 2100 }) |behind| {
        errdefer std.debug.print("{d} tokens cached\n", .{behind});
        var caches: [2]driver.Cache = undefined;
        for (&caches) |*c| c.* = try newCache();
        defer for (&caches) |*c| c.deinit();
        for (&caches) |*c| try b.stray(c, behind);
        for (0..steps) |k| {
            var g = b.g.scope();
            defer g.deinit();
            const ids = try g.fromSlice(i32, &.{@as(i32, @intCast(90 + 11 * k))}, &.{ 1, 1 });
            var logits: [2]A = undefined;
            for (&logits, &caches, [_]bool{ false, true }) |*x, *cache, inside| {
                const own = kernel.*;
                if (!inside) kernel.* = plain;
                waits.* = if (inside) null else false;
                defer if (!inside) {
                    kernel.* = own;
                };
                const before = counts() orelse return error.MlxWithoutThePatch;
                x.* = try g.adopt(try b.t.forward(cache, ids, .{ .hidden = false }));
                try ops.eval(x.*);
                const now = counts().?;
                // Two sums a layer, each with one launch that reads it. The dense layer's own part does not ring.
                const sums = 2 * config.of(&b.t.parsed).num_hidden_layers;
                const want: [2]u64 = if (inside) .{ sums, sums - 1 } else .{ 0, 0 };
                try testing.expectEqual(want, [2]u64{ now[0] - before[0], now[1] - before[1] });
            }
            const same = try g.call(mlx.mlx_array_equal, .{ logits[0], logits[1], false });
            try ops.eval(same);
            var yes: bool = undefined;
            try mlx.check(mlx.mlx_array_item_bool(&yes, same));
            try testing.expect(yes);
        }
    }
}

/// The experts a step picked, its expert halves one after the other.
const Picks = struct {
    var ids: [fixture.layers]A = undefined;
    var n: usize = 0;

    fn see(x: A) !void {
        ids[n] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&ids[n], x));
        n += 1;
    }

    fn clear() void {
        for (ids[0..n]) |x| _ = mlx.mlx_array_free(x);
        n = 0;
    }
};

/// What `Nearer` looks at behind each layer of a step: the row its cache took, and the streams.
const Seen = struct {
    row: [fixture.layers]A = @splat(.{}),
    streams: [fixture.layers]A = @splat(.{}),
    /// The set of experts each expert half picked, a bit for each.
    picks: [fixture.layers]u64 = @splat(0),
};

/// Whether the five rows (`fast/five.zig`) bring a step further from the same step in F32 than the products of their sum, which more rows take: single
/// steps of one text, each from the same caches for all, those of the sum's steps.
const Nearer = struct {
    /// The release's types and F32, the same numbers.
    b: [2]Bench,
    /// The sum's, the five rows', F32's.
    caches: [3]driver.Cache,
    layers: usize,

    const whats = [_][]const u8{ "cache row", "streams" };
    /// The logarithms of the distances of the five rows over the sum's, by layer and by `whats`.
    const Sums = struct { n: f64 = 0, sum: f64 = 0, squares: f64 = 0, one: f64 = 0, five: f64 = 0, most: f64 = 0 };
    const Table = [fixture.layers][whats.len]Sums;

    /// The five rows' steps.
    var ours: five.Steps = undefined;

    fn open(x: *Nearer, s: mlx.mlx_stream, format: fixture.Format) !void {
        var f = format;
        f.rounded = true;
        f.released = false;
        try x.b[1].openOn(s, f, null, null);
        errdefer x.b[1].close();
        f.released = true;
        try x.b[0].openOn(s, f, null, null);
        x.layers = config.of(&x.b[0].t.parsed).num_hidden_layers;
    }

    fn close(x: *Nearer) void {
        for (&x.b) |*b| b.close();
    }

    /// `n` steps behind a prompt of `behind` tokens, into `sums`; `other` counts what other experts left out.
    fn run(x: *Nearer, behind: c_int, n: usize, sums: *Table, other: *usize) !void {
        five.steps.enter = &five_test.declines;
        for (&x.caches) |*c| c.* = try newCache();
        defer for (&x.caches) |*c| c.deinit();
        for (&x.caches, [_]usize{ 0, 0, 1 }) |*c, which| try x.b[which].stray(c, behind);
        try x.level();
        try x.add(n, 100 + behind, sums, other);
    }

    /// The five rows' distance over the sum's, the mean of the steps' logarithms, and the most it may be: twice what chance leaves in a mean of so many
    /// steps with their spread, and never over 15 %. One step proves nothing: there either way of rounding is up to 3 times as near as the other.
    fn verdict(o: *const Sums) struct { got: f64, most: f64 } {
        const mean = o.sum / o.n;
        const spread = @sqrt(@max(0, o.squares / o.n - mean * mean));
        return .{ .got = mean, .most = @min(2 * spread / @sqrt(o.n), @log(1.15)) };
    }

    /// The layers and `whats` where the five rows are further away than they may be.
    fn further(sums: *const Table, layers: usize) usize {
        var n: usize = 0;
        for (sums[0..layers]) |*of| for (of) |*o| if (o.n > 0) {
            const v = verdict(o);
            // No number at all is further too.
            n += @intFromBool(!(v.got <= v.most));
        };
        return n;
    }

    fn check(x: *Nearer, how: five.Steps, lengths: []const c_int, n: usize) !void {
        defer five.steps = five.kernels;
        five.steps = how;
        ours = how;
        var sums: Table = @splat(@splat(.{}));
        var other: usize = 0;
        for (lengths) |behind| {
            const before = sums[0][0].squares;
            try x.run(behind, n, &sums, &other);
            // Had they declined at this length, both distances would be the same.
            try testing.expect(sums[0][0].squares > before);
        }
        print(&sums, x.layers, other);
        // In the first layer nothing is picked before both comparisons, and behind the others most are left.
        try testing.expectEqual(@as(f64, @floatFromInt(n * lengths.len)), sums[0][1].n);
        try testing.expect(4 * other <= n * lengths.len * x.layers * whats.len);
        try testing.expectEqual(0, further(&sums, x.layers));
        // The faults: the numbers of the first launch with yinv left out, or with one stream's gate at zero. Where `y` is zero, as in the
        // first layer, the first of them cannot show: the cache row of any layer will do.
        base = how;
        for ([_]*const @TypeOf(noInverse){ &noInverse, &noStream }) |bad| {
            ours.enter = bad;
            var wrong: Table = @splat(@splat(.{}));
            try x.run(lengths[0], 4, &wrong, &other);
            errdefer print(&wrong, x.layers, other);
            var worst: f64 = 0;
            for (wrong[0..x.layers]) |*of| if (of[0].n > 0) {
                worst = @max(worst, verdict(&of[0]).got);
            };
            try testing.expect(further(&wrong, x.layers) > 0 and worst > @log(3.0));
        }
    }

    var base: five.Steps = undefined;

    fn noInverse(g: *ops.Graph, c: *const five.Call) !?five.First {
        var f = try base.enter(g, c) orelse return null;
        const yinv = try g.sliceAxis(f.coeff, 0, 6, 7);
        const one = try g.ones(&.{1}, .float32);
        f.coeff = try g.call(mlx.mlx_divide, .{ f.coeff, try g.concat(&.{ one, one, one, one, yinv, one, one, one }, 0) });
        return f;
    }

    fn noStream(g: *ops.Graph, c: *const five.Call) !?five.First {
        var f = try base.enter(g, c) orelse return null;
        f.coeff = try g.mul(f.coeff, try g.fromSlice(f32, &.{ 1, 0, 1, 1, 1, 1, 1, 1 }, &.{8}));
        return f;
    }

    /// Gives all caches what the sum's hold.
    fn level(x: *Nearer) !void {
        var g = x.b[0].g.scope();
        defer g.deinit();
        for (x.caches[1..], [_]ops.Dtype{ .bfloat16, .float32 }) |*c, dt| try copyRows(&g, c, &x.caches[0], x.layers, dt);
    }

    fn step(x: *Nearer, g: *ops.Graph, which: usize, id: i32) !Seen {
        five.steps.enter = if (which == 1) ours.enter else &five_test.declines;
        const b = &x.b[@intFromBool(which == 2)];
        const cache = &x.caches[which];
        var layers: [fixture.layers]u32 = undefined;
        for (&layers, 0..) |*v, i| v.* = @intCast(i);
        var out: Seen = .{};
        defer Picks.clear();
        const at = cache.kv.step;
        const logits = try g.adopt(try b.t.forward(cache, try g.fromSlice(i32, &.{id}, &.{ 1, 1 }), .{ .hidden = false, .capture_layers = layers[0..x.layers], .captured = out.streams[0..x.layers] }));
        try ops.eval(logits);
        for (out.streams[0..x.layers], out.row[0..x.layers], cache.kv.entries[0..x.layers]) |*s, *r, *e| {
            s.* = try g.astype(try g.adopt(s.*), .float32);
            const row: c_int = @intCast(at - e.base);
            r.* = try g.contiguous(try g.astype(try g.sliceAxis(e.keys, 2, row, row + 1), .float32));
            try ops.evalMany(&.{ s.*, r.* });
        }
        for (Picks.ids[0..Picks.n], out.picks[0..Picks.n]) |ids, *set| {
            const flat = try g.contiguous(try g.astype(ids, .int32));
            try ops.eval(flat);
            for (mlx.mlx_array_data_int32(flat).?[0..mlx.mlx_array_size(flat)]) |k| set.* |= @as(u64, 1) << @intCast(k);
        }
        return out;
    }

    fn far(g: *ops.Graph, got: A, want: A) !f64 {
        const size = mlx.mlx_array_size(want);
        try testing.expectEqual(size, mlx.mlx_array_size(got));
        const flat = [_]A{ try g.contiguous(got), try g.contiguous(want) };
        try ops.evalMany(&flat);
        var d: f64 = 0;
        var s: f64 = 0;
        for (mlx.mlx_array_data_float32(flat[0]).?[0..size], mlx.mlx_array_data_float32(flat[1]).?[0..size]) |a, b| {
            d += (@as(f64, a) - b) * (@as(f64, a) - b);
            s += @as(f64, b) * b;
        }
        return @sqrt(d / s);
    }

    /// Adds `n` steps to `sums`. A layer behind other picks than F32's, of the sum's step or the five rows', is left out and counted in `other`.
    fn add(x: *Nearer, n: usize, first: i32, sums: *Table, other: *usize) !void {
        ff.watch = &Picks.see;
        defer ff.watch = null;
        for (0..n) |k| {
            var g = x.b[0].g.scope();
            defer g.deinit();
            const id = @mod(first + 37 * @as(i32, @intCast(k)), 240);
            var s: [3]Seen = undefined;
            for (&s, 0..) |*o, which| o.* = try x.step(&g, which, id);
            var same = true;
            for (0..x.layers) |i| {
                // The first layer's second half has no experts.
                const early = [_]bool{ same, same and (i == 0 or (s[0].picks[i - 1] == s[2].picks[i - 1] and s[1].picks[i - 1] == s[2].picks[i - 1])) };
                same = early[1];
                for (&sums[i], early, 0..) |*o, fits, what| {
                    if (!fits) {
                        other.* += 1;
                        continue;
                    }
                    const pick = struct {
                        fn of(v: *const Seen, layer: usize, w: usize) A {
                            return if (w == 0) v.row[layer] else v.streams[layer];
                        }
                    }.of;
                    const one = try far(&g, pick(&s[0], i, what), pick(&s[2], i, what));
                    const five_ = try far(&g, pick(&s[1], i, what), pick(&s[2], i, what));
                    const l = @log(five_ / one);
                    o.* = .{ .n = o.n + 1, .sum = o.sum + l, .squares = o.squares + l * l, .one = o.one + one, .five = o.five + five_, .most = @max(o.most, l) };
                }
            }
            try x.level();
        }
    }

    fn print(sums: *const Table, layers: usize, other: usize) void {
        for (sums[0..layers], 0..) |*of, i| for (of, whats) |*o, what| {
            if (o.n == 0) continue;
            const v = verdict(o);
            std.debug.print("[five] layer {d}, {s}: {d} steps, from F32 their sum {e:.3}, five rows {e:.3}; ratio {d:.3}, may be {d:.3}; one step up to {d:.2}\n", .{ i, what, o.n, o.one / o.n, o.five / o.n, @exp(v.got), @exp(v.most), @exp(o.most) });
        };
        std.debug.print("[five] {d} comparisons left out behind other experts\n", .{other});
    }
};

test "hy41_tp five: beside F32 the five rows in MLX's operations bring a step no further away than their sum, and planted faults do" {
    var x: Nearer = undefined;
    try x.open(mlx.mlx_default_cpu_stream_new(), .{ .bits = 4 });
    defer x.close();
    // Short of 32 tokens, where the indexed layers begin to pick groups and make them one by one.
    try x.check(five_test.operations, &.{ 3, 10, 17 }, 12);
}

test "hy41_tp gpu five: beside F32 the five rows bring a step no further away than their sum, and planted faults do" {
    try @import("fast/testkit.zig").needNax();
    for ([_]bool{ false, true }) |half| {
        errdefer std.debug.print("{s} the heads\n", .{if (half) "half" else "all"});
        var x: Nearer = undefined;
        try x.open(mlx.gpuStream(), .{ .bits = 4, .wide = true, .half = half });
        defer x.close();
        try x.check(five.kernels, &.{ 41, 460, 1000 }, 12);
    }
}

/// Where the keys and the values of each layer lie. MLX says so once a forward is handed over, before it has run.
const Places = struct {
    at: [fixture.layers][2]?[*]const f32 = @splat(@splat(null)),

    fn of(cache: *const driver.Cache, layers: usize) Places {
        var p: Places = .{};
        for (p.at[0..layers], cache.kv.entries[0..layers]) |*o, *e| o.* = .{ mlx.mlx_array_data_float32(e.keys), mlx.mlx_array_data_float32(e.values) };
        return p;
    }
};

/// Sixteen single steps behind what `cache` holds, each over before the next is built. A step that copies a cache whole leaves it at another
/// place. One such step may be chance, but a read that the forward holds is there at every step of its kind: so each layer must stay at least
/// once for each place in a token group. The values of the layer `but` may move.
fn expectInPlace(b: *Bench, cache: *driver.Cache, but: ?usize) !void {
    const layers = config.of(&b.t.parsed).num_hidden_layers;
    var moved: [fixture.layers][2][4]u32 = @splat(@splat(@splat(0)));
    for (0..16) |n| {
        var g = b.g.scope();
        defer g.deinit();
        const before: Places = .of(cache, layers);
        const logits = try g.adopt(try b.t.forward(cache, try g.zeros(&.{ 1, 1 }, .int32), .{ .hidden = false }));
        try ops.asyncMany(&.{logits});
        for (cache.kv.entries[0..layers]) |*e| try ops.asyncMany(&.{ e.keys, e.values });
        try ops.eval(logits);
        const after: Places = .of(cache, layers);
        for (moved[0..layers], before.at[0..layers], after.at[0..layers]) |*m, x, y| for (m, x, y) |*k, p, q| {
            k[n % 4] += @intFromBool(p != q);
        };
    }
    errdefer std.debug.print("copies of each layer's keys and values, of 4 steps at each place in a group: {any}\n", .{moved[0..layers]});
    for (moved[0..layers], 0..) |m, i| for (m, 0..) |k, which| for (k) |times| try testing.expect(times < 4 or (which == 1 and i == but));
}

test "hy41_tp: a step writes every layer's cache in place, whatever its place in the group" {
    // MLX's pool may hand out a buffer that is a page too long, and an array in such a one is copied at every write.
    var pool: usize = undefined;
    try mlx.check(mlx.mlx_set_cache_limit(&pool, 0));
    defer _ = mlx.mlx_set_cache_limit(&pool, pool);
    try mlx.check(mlx.mlx_clear_cache());
    var b: Bench = undefined;
    try b.open(.{}, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    // Of a cache of up to 16 KB MLX shares the rows that the forward asks to have copied.
    for ([_]c_int{ 128, 128, 41 }) |rows| try b.stray(&cache, rows);
    try expectInPlace(&b, &cache, null);
}

test "hy41_tp gpu forward: with 256K tokens cached a step writes every cache in place that grows with them" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true }, null, null);
    defer b.close();
    var cache = try newCache();
    defer cache.deinit();
    // A buffer grows by copying.
    cache.kv.reserve(262144 + 64);
    for (0..128) |_| _ = try taken(&b, &cache, try b.g.zeros(&.{ 1, 2048 }, .int32));
    // The n-grams read the first window's ids in the step that appends to them: it may copy its values, which are few whatever the context.
    const cfg = config.of(&b.t.parsed);
    const first = cfg.firstWindow().?;
    try expectInPlace(&b, &cache, first);
    try testing.expect(ops.shape(cache.kv.entries[first].values)[2] < 3 * kit.config.sliding_ring.rows(cfg.sliding_window));
}
