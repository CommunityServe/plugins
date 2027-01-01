//! The forward against the official implementation's answers (`tools/make_tiny.py`), whole and shared by two ranks. Both
//! ranks run in this process and meet at every collective without a wire (the kit's `MockGroup`).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const driver = kit.bases.trunk;
const Graph = kit.mlx_ops.Graph;
const root = @import("../plugin.zig");
const load = @import("load.zig");
const forward = @import("forward.zig");
const config = @import("../config.zig");
const testing = std.testing;

const Array = mlx.mlx_array;
pub const vocab = 320;
pub const prompt = 40;
pub const total = 48;
const visits = 10;

/// F32 arithmetic in another order moves the official model's own logits by 2e-5; their spread is 2.3.
pub const bound = 3e-4;

pub const Answers = struct {
    w: kit.weights.resident.Weights,
    ids: []const u32,
    logits: []const f32,

    pub fn open(dir: []const u8) !Answers {
        const w = try kit.weights.resident.loadWeightsFile(testing.allocator, dir, "answers.safetensors");
        const ids = w.get("ids").?;
        const y = w.get("logits").?;
        for ([_]Array{ ids, y }) |x| try mlx.check(mlx.mlx_array_eval(x));
        return .{ .w = w, .ids = mlx.mlx_array_data_uint32(ids).?[0..total], .logits = mlx.mlx_array_data_float32(y).?[0 .. total * vocab] };
    }
};

/// The tiny pack on disk, and the answers beside it in a folder of their own.
pub const Files = struct {
    tmp: testing.TmpDir,
    buf: [2][std.fs.max_path_bytes]u8 = undefined,
    pack: []const u8 = "",
    answers: Answers = undefined,

    pub fn open(f: *Files) !void {
        f.* = .{ .tmp = testing.tmpDir(.{}) };
        errdefer f.tmp.cleanup();
        const io = testing.io;
        for ([_][]const u8{ "pack", "answers" }) |d| try f.tmp.dir.createDir(io, d, .default_dir);
        try f.tmp.dir.writeFile(io, .{ .sub_path = "pack/config.json", .data = config.tiny_json });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "pack/model.safetensors", .data = @embedFile("fixtures/tiny.safetensors") });
        try f.tmp.dir.writeFile(io, .{ .sub_path = "answers/answers.safetensors", .data = @embedFile("fixtures/answers.safetensors") });
        f.pack = f.buf[0][0..try f.tmp.dir.realPathFile(io, "pack", &f.buf[0])];
        f.answers = try .open(f.buf[1][0..try f.tmp.dir.realPathFile(io, "answers", &f.buf[1])]);
    }

    pub fn close(f: *Files) void {
        f.answers.w.deinit();
        f.tmp.cleanup();
    }
};

pub const Rank = struct {
    trunk: driver.Trunk,
    cache: driver.Cache,

    pub fn open(dir: []const u8, d: ?abi.DistOps, s: mlx.mlx_stream) !Rank {
        const mem: kit.sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = config.tiny_json }} };
        return openAs(config.tiny_json, &mem.packDir(), dir, d, s);
    }

    /// The pack in `dir` under another config.json, `pd` being the folder its parse sees.
    pub fn openAs(json: []const u8, pd: *const abi.PackDir, dir: []const u8, d: ?abi.DistOps, s: mlx.mlx_stream) !Rank {
        var t: driver.Trunk = .{ .table = &root.table, .s = s };
        try testing.expect(root.table.parse(pd, .of(json), .{}, null, false, &t.parsed).isOk());
        errdefer t.close(false);
        t.model = try root.loadModel(&.{ .model_dir = .of(dir), .dir = pd, .parsed = &t.parsed }, s, d);
        errdefer t.table.unload(t.model);
        // The tiny model never holds the tokens from which a prompt's rows fetch their keys.
        @as(*root.Model, @ptrCast(@alignCast(t.model))).m.limits.fetch = 0;
        return .{ .trunk = t, .cache = try .init(testing.allocator, t.parsed.shell.num_hidden_layers) };
    }

    pub fn close(r: *Rank) void {
        r.cache.deinit();
        r.trunk.close(true);
    }

    pub fn clear(r: *Rank) !void {
        r.cache.deinit();
        r.cache = try .init(testing.allocator, r.trunk.parsed.shell.num_hidden_layers);
    }

    pub fn model(r: *Rank) *root.Model {
        return @ptrCast(@alignCast(r.trunk.model));
    }

    /// The logits `[1, rows, vocab]` of `ids` after what the cache holds, evaluated.
    pub fn step(r: *Rank, ids: Array) !Array {
        const y = try r.trunk.forward(&r.cache, ids, .{ .hidden = false });
        errdefer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }
};

/// Two ranks, a thread each; the group lets one of them call MLX at a time. An MLX stream belongs to the thread that
/// opened it, so a rank opens its own for every call and leaves nothing in its cache still to be computed on it.
pub const Pair = struct {
    group: kit.testing.tensor_group.MockGroup = undefined,
    ranks: [2]Rank = undefined,

    fn open(p: *Pair, dir: []const u8, s: mlx.mlx_stream) !void {
        return p.openEach(.{ dir, dir }, s);
    }

    /// Each rank with a pack folder of its own.
    fn openEach(p: *Pair, dirs: [2][]const u8, s: mlx.mlx_stream) !void {
        p.group.init(2, s);
        errdefer p.group.deinit();
        p.ranks[0] = try .open(dirs[0], p.ops(0), s);
        errdefer p.ranks[0].close();
        p.ranks[1] = try .open(dirs[1], p.ops(1), s);
    }

    pub fn ops(p: *Pair, rank: u32) abi.DistOps {
        var d = p.group.distOps(rank);
        d.all_gather = &gather;
        return d;
    }

    /// The server's gather joins the ranks on axis 0 (`abi.DistOps.all_gather`); `MockGroup`'s joins them on the last.
    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        const member: *kit.testing.tensor_group.MockGroup.RankCtx = @ptrCast(@alignCast(ctx.?));
        const s = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(s);
        var g = Graph.init(testing.allocator, s);
        defer g.deinit();
        const turned = g.transpose(.{ .ctx = x.ctx }, &.{ 1, 0 }) catch |e| return .named(.failed, @errorName(e));
        const real = member.group.distOps(member.rank);
        var joined: abi.Array = .{};
        const v = real.all_gather(real.ctx, .{ .ctx = turned.ctx }, &joined);
        if (!v.isOk()) return v;
        const y = turnBack(&g, .{ .ctx = joined.ctx }) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    /// Evaluated: the caller's thread is not the one whose stream made it.
    fn turnBack(g: *Graph, x: Array) !Array {
        const y = try g.contiguous(try g.transpose(try g.adopt(x), &.{ 1, 0 }));
        try mlx.check(mlx.mlx_array_eval(y));
        return g.escape(y);
    }

    pub fn close(p: *Pair) void {
        for (&p.ranks) |*r| r.close();
        p.group.deinit();
    }

    pub fn clear(p: *Pair) !void {
        for (&p.ranks) |*r| try r.clear();
    }

    fn runRank(p: *Pair, comptime T: type, i: u32, ask: anytype, comptime do: anytype, out: *anyerror!T) void {
        if (!p.group.enter(i)) return;
        const r = &p.ranks[i];
        const s = mlx.gpuStream();
        const was = r.trunk.s;
        r.trunk.s = s;
        r.model().m.s = s;
        defer {
            r.trunk.s = was;
            r.model().m.s = was;
            _ = mlx.mlx_stream_free(s);
        }
        out.* = do(r, ask);
        r.cache.kv.evalState();
        if (out.*) |_| p.group.leave(i) else |_| p.group.abort();
    }

    /// What `do(rank, ask)` says on each rank.
    pub fn both(p: *Pair, comptime T: type, ask: anytype, comptime do: anytype) ![2]anyerror!T {
        p.group.resetStep();
        var said: [2]anyerror!T = @splat(error.NotRun);
        const Other = struct {
            fn run(q: *Pair, a: @TypeOf(ask), out: *anyerror!T) void {
                q.runRank(T, 1, a, do, out);
            }
        };
        const other = try std.Thread.spawn(.{}, Other.run, .{ p, ask, &said[1] });
        p.runRank(T, 0, ask, do, &said[0]);
        other.join();
        return said;
    }

    /// What both ranks say of `ids`; it must be the same, bit for bit.
    pub fn step(p: *Pair, ids: Array) !Array {
        const said = try p.both(Array, ids, Rank.step);
        defer if (said[1]) |b| {
            _ = mlx.mlx_array_free(b);
        } else |_| {};
        const a = try said[0];
        errdefer _ = mlx.mlx_array_free(a);
        try kit.mlx_ops.expectBitEqual(a, try said[1]);
        return a;
    }
};

/// The largest difference from the official logits over every row, with the tokens given in calls of `calls` rows.
fn distance(who: anytype, want: *const Answers, calls: []const usize) !f32 {
    try who.clear();
    var at: usize = 0;
    var worst: f32 = 0;
    for (calls) |n| {
        const ids = mlx.mlx_array_new_data(want.ids[at..].ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        const y = try who.step(ids);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y));
        const got = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0 .. n * vocab];
        for (got, want.logits[at * vocab ..][0..got.len]) |x, z| {
            if (!std.math.isFinite(x)) return error.NotFinite;
            worst = @max(worst, @abs(x - z));
        }
        at += n;
    }
    try testing.expectEqual(want.ids.len, at);
    return worst;
}

/// The prompt at once, or in parts of which one ends inside the loop's window, then a token at a time.
const at_once = [_]usize{prompt} ++ @as([total - prompt]usize, @splat(1));
const in_parts = [_]usize{ 2, 5, 1, 19, 13 } ++ @as([total - prompt]usize, @splat(1));
const by_token: [total]usize = @splat(1);

test "glm54_tp: the whole model gives the official implementation's logits, however the prompt is cut" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    for ([_]c_int{ 0, total + 1 }) |fetch| for ([_][]const usize{ &at_once, &in_parts, &by_token }) |calls| {
        r.model().m.limits.fetch = fetch;
        r.model().m.limits.few = if (fetch == 0) 8 else 0;
        const d = try distance(&r, &f.answers, calls);
        std.debug.print("whole, {d} calls, keys {s}: off by {e:.2}\n", .{ calls.len, if (fetch == 0) "fetched" else "masked", d });
        try testing.expect(d < bound);
    };
    // A long prompt's rows go to the GPU a few at a time: here three, and one.
    for ([_]usize{ 3, 1 }) |rows| {
        r.model().m.limits = .{ .attention = rows * 4 * (total + 3), .index = rows * 16 * total, .picked = rows * 12 * 80, .fetch = 0 };
        const d = try distance(&r, &f.answers, &at_once);
        std.debug.print("whole, {d} rows a launch: off by {e:.2}\n", .{ rows, d });
        try testing.expect(d < bound);
    }
}

test "glm54_tp: two ranks give the official implementation's logits, and the same bits as each other" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var p: Pair = undefined;
    try p.open(f.pack, s);
    defer p.close();
    for ([_][]const usize{ &at_once, &in_parts, &by_token }) |calls| {
        p.group.collectives.store(0, .release);
        const d = try distance(&p, &f.answers, calls);
        std.debug.print("pair, {d} calls: off by {e:.2}\n", .{ calls.len, d });
        try testing.expect(d < bound);
        // Two sums a visit and the logits' gather.
        try testing.expectEqual(calls.len * (2 * visits + 1), p.group.collectives.load(.acquire));
    }
}

/// The host's `prefill_halves` without its overlap: each half's part, then its sum, in row order.
fn inHalves(d: *const abi.DistOps, _: abi.Stream, rows: u32, ctx: *anyopaque, produce: abi.DistOps.Producer, out: [*]abi.Array) callconv(.c) abi.Verdict {
    for ([_][2]u32{ .{ 0, rows / 2 }, .{ rows / 2, rows } }, 0..) |span, i| {
        var part: abi.Array = .{};
        const made = produce(ctx, span[0], span[1], &part);
        if (!made.isOk()) return made;
        const v = d.all_sum(d.ctx, part, &out[i]);
        if (!v.isOk()) return v;
    }
    return .ok;
}

test "glm54_tp: sums in halves and a shared selection give the official logits, and both ranks the same bits" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var p: Pair = undefined;
    try p.open(f.pack, s);
    defer p.close();
    const c = p.ranks[0].model().m.c;
    var selecting: usize = 0;
    for (0..c.visits()) |i| selecting += @intFromBool(c.picks(c.visit(@intCast(i))));
    // Calls of an odd number of rows too, one of which starts with fewer tokens held than a row picks.
    for ([_][2]bool{ .{ true, false }, .{ false, true }, .{ true, true } }) |on| {
        for (&p.ranks) |*r| {
            const m = &r.model().m;
            m.dist.?.prefill_halves = if (on[0]) &inHalves else null;
            m.limits.halves = 2;
            m.limits.share = if (on[1]) 0 else std.math.maxInt(c_int);
            m.limits.share_rows = 2;
        }
        for ([_][]const usize{ &at_once, &in_parts }) |calls| {
            p.group.collectives.store(0, .release);
            const d = try distance(&p, &f.answers, calls);
            std.debug.print("pair, halves {}, shared selection {}, {d} calls: off by {e:.2}\n", .{ on[0], on[1], calls.len, d });
            try testing.expect(d < bound);
            var want: usize = 0;
            var held: usize = 0;
            for (calls) |n| {
                held += n;
                want += 2 * visits * @as(usize, if (on[0] and n > 1) 2 else 1) + 1;
                if (on[1] and n > 1 and held > c.index_topk) want += selecting;
            }
            try testing.expectEqual(want, p.group.collectives.load(.acquire));
        }
    }
}

/// Writes rank `rank`'s part of the pack in `whole` to `dir`, marked as `mlx-serve dist-cut` marks one.
fn writePart(whole: []const u8, dir: []const u8, c: *const config.Config, rank: u32) !void {
    const a = testing.allocator;
    var w = try load.rankWeights(testing.io, a, whole, c, .{ .rank = rank, .size = 2 });
    defer w.deinit();
    const tensors = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(tensors);
    const marks = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(marks);
    var names: std.ArrayList(u8) = .empty;
    defer names.deinit(a);
    var it = w.map.iterator();
    while (it.next()) |kv| {
        const name = try a.dupeSentinel(u8, kv.key_ptr.*, 0);
        defer a.free(name);
        try mlx.check(mlx.mlx_map_string_to_array_insert(tensors, name.ptr, kv.value_ptr.*));
        if (load.cutOf(name) == null) continue;
        if (names.items.len > 0) try names.append(a, ',');
        try names.appendSlice(a, name);
    }
    try names.append(a, 0);
    const Cut = kit.weights.shard.TensorCut;
    try mlx.check(mlx.mlx_map_string_to_string_insert(marks, Cut.part_key, if (rank == 0) "0/2" else "1/2"));
    try mlx.check(mlx.mlx_map_string_to_string_insert(marks, Cut.cut_key, @ptrCast(names.items.ptr)));
    const file = try std.fmt.allocPrintSentinel(a, "{s}/model.safetensors", .{dir}, 0);
    defer a.free(file);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, tensors, marks));
}

test "glm54_tp: two ranks read packs already cut for them, and refuse each other's" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var bufs: [2][std.fs.max_path_bytes]u8 = undefined;
    var dirs: [2][]const u8 = undefined;
    var c: config.Config = undefined;
    {
        var r = try Rank.open(f.pack, null, s);
        defer r.close();
        c = r.model().cfg;
    }
    const all = try load.residentBytes(testing.io, testing.allocator, f.pack, &c, 2);
    for ([_][]const u8{ "part0", "part1" }, 0..) |name, i| {
        try f.tmp.dir.createDir(testing.io, name, .default_dir);
        dirs[i] = bufs[i][0..try f.tmp.dir.realPathFile(testing.io, name, &bufs[i])];
        try writePart(f.pack, dirs[i], &c, @intCast(i));
        try testing.expectEqual(all, try load.residentBytes(testing.io, testing.allocator, dirs[i], &c, 2));
    }
    {
        var p: Pair = undefined;
        try p.openEach(dirs, s);
        defer p.close();
        const d = try distance(&p, &f.answers, &in_parts);
        std.debug.print("ready-made parts: off by {e:.2}\n", .{d});
        try testing.expect(d < bound);
    }
    try testing.expectError(error.DistTensorPartMismatch, load.rankWeights(testing.io, testing.allocator, dirs[0], &c, .{ .rank = 1, .size = 2 }));
    try testing.expectError(error.DistTensorPartMismatch, load.rankWeights(testing.io, testing.allocator, dirs[0], &c, .{}));
}

test "glm54_tp: the answers notice each part of the loop, the selection and the split read wrongly" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    const c = &r.model().cfg;
    const right = c.*;
    const Case = struct { name: []const u8, change: *const fn (*config.Config) void };
    for ([_]Case{
        .{ .name = "window", .change = struct {
            fn go(x: *config.Config) void {
                x.window += 1;
            }
        }.go },
        .{ .name = "picked tokens", .change = struct {
            fn go(x: *config.Config) void {
                x.index_topk += 1;
            }
        }.go },
        .{ .name = "one selecting layer", .change = struct {
            fn go(x: *config.Config) void {
                x.selects[6] = false;
            }
        }.go },
        .{ .name = "rope base", .change = struct {
            fn go(x: *config.Config) void {
                x.theta *= 1.01;
            }
        }.go },
        .{ .name = "expert scale", .change = struct {
            fn go(x: *config.Config) void {
                x.routed_scale *= 1.01;
            }
        }.go },
    }) |x| {
        x.change(c);
        defer c.* = right;
        const d = try distance(&r, &f.answers, &at_once);
        std.debug.print("wrong {s}: off by {e:.2}\n", .{ x.name, d });
        try testing.expect(d > 10 * bound);
    }
    const gates = &r.model().m.w.gates;
    std.mem.swap(load.Gate, &gates[0], &gates[1]);
    const d = try distance(&r, &f.answers, &at_once);
    std.mem.swap(load.Gate, &gates[0], &gates[1]);
    std.debug.print("wrong loop gates: off by {e:.2}\n", .{d});
    try testing.expect(d > 10 * bound);
    try testing.expect(try distance(&r, &f.answers, &at_once) < bound);
}

test "glm54_tp: tokens of several slots in one call read as they do alone" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    var other = try driver.Cache.init(testing.allocator, visits);
    defer other.deinit();
    // Two slots at different positions of the same text.
    const starts = [2]usize{ prompt, 21 };
    const caches = [2]*driver.Cache{ &r.cache, &other };
    for (starts, caches) |n, cache| {
        const ids = mlx.mlx_array_new_data(f.answers.ids.ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        _ = mlx.mlx_array_free(try r.trunk.forward(cache, ids, .{ .hidden = false }));
    }
    var out: abi.ForwardOut = .{};
    try testing.expect(root.table.forward(r.trunk.model, &.{
        .mode = .batched_rows,
        .rows = 1,
        .tokens = .of(&.{ f.answers.ids[starts[0]], f.answers.ids[starts[1]] }),
        .slots = .of(&.{ 1, 2 }),
        .positions = .of(&.{ starts[0], starts[1] }),
        .caches = .of(&.{ caches[0].slot.handle(), caches[1].slot.handle() }),
        .cache_ops = &kit.testing.cache_ops.For(kit.testing.cache_ops.Entry).ops,
    }, &out).isOk());
    const y: Array = .{ .ctx = out.logits.ctx };
    defer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_eval(y));
    try testing.expectEqualSlices(c_int, &.{ 2, vocab }, mlx.getShape(y));
    const got = mlx.mlx_array_data_float32(y).?;
    for (starts, 0..) |n, i| for (got[i * vocab ..][0..vocab], f.answers.logits[n * vocab ..][0..vocab]) |a, b| try testing.expect(@abs(a - b) < bound);
}

/// Every F32 array of a bound model as BF16, which is how the released packs store them.
fn narrow(x: anytype, g: *Graph) !void {
    const T = @typeInfo(@TypeOf(x)).pointer.child;
    if (T == Array) {
        if (x.ctx == null or mlx.mlx_array_dtype(x.*) != .float32) return;
        const y = g.escape(try g.astype(x.*, .bfloat16));
        try mlx.check(mlx.mlx_array_eval(y));
        _ = mlx.mlx_array_free(x.*);
        x.* = y;
    } else switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |f| try narrow(&@field(x, f), g),
        else => {},
    }
}

/// Rows a selection leaves nothing out of. Past them the tiny model's random scores lie so close that rounding changes
/// what is picked: over 40 random sequences the official model's own BF16 logits end up 0.6 of their size away.
const unselected = 8;

test "glm54_tp: in BF16, as the released packs are stored, the logits stay near the F32 answers" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const w = &r.model().m.w;
    try narrow(&w.embed, &g);
    try narrow(&w.norm, &g);
    try narrow(&w.head, &g);
    // The gates' biases stay in F32, as some packs keep them.
    for (&w.gates) |*x| try narrow(&x.w, &g);
    for (w.layers) |*l| try narrow(l, &g);
    const ids = mlx.mlx_array_new_data(f.answers.ids.ptr, &[_]c_int{ 1, total }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const y = try r.step(ids);
    defer _ = mlx.mlx_array_free(y);
    // Nothing on the way widened the rows to F32 and left them so.
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    const wide = try g.contiguous(try g.astype(y, .float32));
    try mlx.check(mlx.mlx_array_eval(wide));
    var worst: f64 = 0;
    for (0..unselected) |i| {
        var off: f64 = 0;
        var size: f64 = 0;
        for (mlx.mlx_array_data_float32(wide).?[i * vocab ..][0..vocab], f.answers.logits[i * vocab ..][0..vocab]) |a, b| {
            off += (@as(f64, a) - b) * (@as(f64, a) - b);
            size += @as(f64, b) * b;
        }
        worst = @max(worst, @sqrt(off / size));
    }
    std.debug.print("BF16: off by {d:.3} of the logits' size at worst\n", .{worst});
    try testing.expect(worst < 0.08);
}

test "glm54_tp: experts computed in their own order give each row what it gets alone" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const e = &r.model().m.w.layers[1].experts;
    try narrow(e, &g);
    const n = 200;
    const k = 3;
    const experts = mlx.getShape(e.gate.w)[0];
    var rng = std.Random.DefaultPrng.init(54);
    var picks: [n * k]u32 = undefined;
    for (&picks) |*p| p.* = rng.random().uintLessThan(u32, @intCast(experts));
    const hidden = 128;
    const rows = try testing.allocator.alloc(f32, n * hidden);
    defer testing.allocator.free(rows);
    for (rows) |*v| v.* = rng.random().floatNorm(f32);
    const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(rows.ptr, &[_]c_int{ 1, n, hidden }, 3, .float32)), .bfloat16);
    const ids = try g.adopt(mlx.mlx_array_new_data(&picks, &[_]c_int{ 1, n, k }, 3, .uint32));
    var out: [2]Array = undefined;
    for (&out, [_]Array{ try forward.sorted(&g, e, x, ids), try forward.unsorted(&g, e, x, ids) }) |*o, y| {
        o.* = try g.contiguous(try g.astype(y, .float32));
        try mlx.check(mlx.mlx_array_eval(o.*));
    }
    var off: f64 = 0;
    var size: f64 = 0;
    for (mlx.mlx_array_data_float32(out[0]).?[0 .. n * k * hidden], mlx.mlx_array_data_float32(out[1]).?[0 .. n * k * hidden]) |a, b| {
        off += (@as(f64, a) - b) * (@as(f64, a) - b);
        size += @as(f64, b) * b;
    }
    std.debug.print("experts in order: off by {d:.5} of their size\n", .{@sqrt(off / size)});
    try testing.expect(@sqrt(off / size) < 0.01);
}

test "glm54_tp: a prompt's experts added up where they lie give what MLX's steps give" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const e = &r.model().m.w.layers[1].experts;
    try narrow(e, &g);
    const hidden = 128;
    var rng = std.Random.DefaultPrng.init(55);
    for ([_][2]c_int{ .{ 200, 3 }, .{ 9, 8 }, .{ 513, 8 } }) |shape| {
        const n, const k = shape;
        const count: usize = @intCast(n * k);
        const picks = try testing.allocator.alloc(u32, count);
        defer testing.allocator.free(picks);
        const shares = try testing.allocator.alloc(f32, count);
        defer testing.allocator.free(shares);
        for (picks, shares) |*i, *w| {
            i.* = rng.random().uintLessThan(u32, @intCast(mlx.getShape(e.gate.w)[0]));
            w.* = rng.random().float(f32);
        }
        const rows = try testing.allocator.alloc(f32, @intCast(n * hidden));
        defer testing.allocator.free(rows);
        for (rows) |*v| v.* = rng.random().floatNorm(f32);
        const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(rows.ptr, &[_]c_int{ 1, n, hidden }, 3, .float32)), .bfloat16);
        const ids = try g.adopt(mlx.mlx_array_new_data(picks.ptr, &[_]c_int{ 1, n, k }, 3, .uint32));
        const share = try g.adopt(mlx.mlx_array_new_data(shares.ptr, &[_]c_int{ 1, n, k, 1 }, 4, .float32));
        const steps = try g.sum(try g.mul(try g.astype(try forward.sorted(&g, e, x, ids), .float32), share), 2, false);
        var out: [2]Array = undefined;
        for (&out, [_]Array{ try forward.weighed(&g, e, x, ids, share), try g.astype(steps, .bfloat16) }) |*o, y| {
            try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
            o.* = try g.contiguous(try g.astype(y, .float32));
            try mlx.check(mlx.mlx_array_eval(o.*));
        }
        var off: f64 = 0;
        var size: f64 = 0;
        var other: usize = 0;
        for (mlx.mlx_array_data_float32(out[0]).?[0..rows.len], mlx.mlx_array_data_float32(out[1]).?[0..rows.len]) |a, b| {
            off += (@as(f64, a) - b) * (@as(f64, a) - b);
            size += @as(f64, b) * b;
            other += @intFromBool(a != b);
        }
        std.debug.print("experts added in place, {d} rows of {d}: off by {e:.2} of their size, {d} of {d} values differ\n", .{ n, k, @sqrt(off / size), other, rows.len });
        try testing.expect(size > 0 and @sqrt(off / size) < 1e-4);
    }
}

test "glm54_tp: the routed layer of a few rows in combined launches gives what the plain steps give" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    var twin = try Rank.open(f.pack, null, s);
    defer twin.close();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const m = &r.model().m;
    // As our pack is stored: 4-bit banks, an 8-bit shared expert, BF16 scales, an F32 router.
    var count: u32 = 0;
    var rng = std.Random.DefaultPrng.init(54);
    var worst: f64 = 0;
    for (m.w.layers, twin.model().m.w.layers) |*l, *other| {
        if (l.router.w.ctx == null) continue;
        try compress(&l.experts, &other.experts, &g, &count);
        try compress(&l.mlp, &other.mlp, &g, &count);
        try narrow(&l.experts, &g);
        try narrow(&l.mlp, &g);
        for (0..24) |i| {
            const n = i % 8 + 1;
            var row: [8 * 128]f32 = undefined;
            for (&row) |*v| v.* = rng.random().floatNorm(f32);
            const x = try g.astype(try g.adopt(mlx.mlx_array_new_data(&row, &[_]c_int{ 1, @intCast(n), 128 }, 3, .float32)), .bfloat16);
            try testing.expect(try forward.combined(&g, m, l, x) != null);
            var out: [2]Array = undefined;
            for (&out, [_]bool{ true, false }) |*o, quick| {
                m.limits.combined = quick;
                o.* = try g.contiguous(try g.astype(try forward.mlp(&g, m, l, x), .float32));
                try mlx.check(mlx.mlx_array_eval(o.*));
            }
            var off: f64 = 0;
            var size: f64 = 0;
            for (mlx.mlx_array_data_float32(out[0]).?[0 .. n * 128], mlx.mlx_array_data_float32(out[1]).?[0 .. n * 128]) |a, b| {
                off += (@as(f64, a) - b) * (@as(f64, a) - b);
                size += @as(f64, b) * b;
            }
            m.limits.combined = true;
            worst = @max(worst, @sqrt(off / size));
        }
    }
    std.debug.print("a few rows, combined: off by {d:.5} of its size at worst\n", .{worst});
    try testing.expect(worst < 0.01);
    // The shared expert left out of the sum is noticed.
    const l = &m.w.layers[m.w.layers.len - 1];
    const x = try g.astype(try g.ones(&.{ 1, 1, 128 }, .float32), .bfloat16);
    const all = try g.astype(try forward.mlp(&g, m, l, x), .float32);
    const part = try g.sub(all, try g.astype(try forward.swiglu(&g, &l.mlp, x), .float32));
    const gap = try g.contiguous(try g.concat(&.{ try g.sum(try g.mul(try g.sub(all, part), try g.sub(all, part)), 2, false), try g.sum(try g.mul(all, all), 2, false) }, 1));
    try mlx.check(mlx.mlx_array_eval(gap));
    const v = mlx.mlx_array_data_float32(gap).?;
    try testing.expect(@sqrt(v[0] / v[1]) > 0.05);
}

fn unpack(l: *const load.Linear, g: *Graph) !Array {
    return g.call(mlx.mlx_dequantize, .{ l.w, l.s, l.b, mlx.mlx_optional_int.some(l.group), mlx.mlx_optional_int.some(l.bits), "affine", Array{}, mlx.mlx_optional_dtype{ .value = .float32, .has_value = false } });
}

/// Quantizes every projection in `x` again, in groups of 32 as a pack made from a GGUF holds them:
/// banks of experts at 4 bits, the rest at 8. `twin`, the same part of another model, gets the values those stand for.
fn compress(x: anytype, twin: @TypeOf(x), g: *Graph, count: *u32) !void {
    const T = @typeInfo(@TypeOf(x)).pointer.child;
    if (T == load.Linear) {
        const group = 32;
        if (x.s.ctx == null) return;
        const first = try unpack(x, g);
        const sh = mlx.getShape(first);
        const bits: c_int = if (sh.len == 3) 4 else 8;
        var parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        try mlx.check(mlx.mlx_quantize(&parts, first, mlx.mlx_optional_int.some(group), mlx.mlx_optional_int.some(bits), "affine", .{}, g.s));
        var l: load.Linear = .{ .bits = bits, .group = group };
        inline for (.{ "w", "s", "b" }, 0..) |name, i| {
            try mlx.check(mlx.mlx_vector_array_get(&@field(l, name), parts, i));
            try mlx.check(mlx.mlx_array_eval(@field(l, name)));
        }
        const plain = g.escape(try unpack(&l, g));
        try mlx.check(mlx.mlx_array_eval(plain));
        for ([_]Array{ x.w, x.s, x.b, twin.w, twin.s, twin.b }) |old| _ = mlx.mlx_array_free(old);
        x.* = l;
        twin.* = .{ .w = plain };
        count.* += 1;
    } else switch (@typeInfo(T)) {
        .@"struct" => |s| inline for (s.field_names) |f| try compress(&@field(x, f), &@field(twin, f), g, count),
        else => {},
    }
}

test "glm54_tp: quantized projections and experts read as the values they stand for" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r: [2]Rank = undefined;
    r[0] = try Rank.open(f.pack, null, s);
    defer r[0].close();
    r[1] = try Rank.open(f.pack, null, s);
    defer r[1].close();
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    var count: u32 = 0;
    const w = [2]*load.Bound{ &r[0].model().m.w, &r[1].model().m.w };
    try compress(&w[0].head, &w[1].head, &g, &count);
    for (w[0].layers, w[1].layers) |*a, *b| try compress(a, b, &g, &count);
    // One token takes other GPU code than a prompt does.
    const ids = mlx.mlx_array_new_data(f.answers.ids.ptr, &[_]c_int{ 1, prompt }, 2, .uint32);
    defer _ = mlx.mlx_array_free(ids);
    const next = mlx.mlx_array_new_data(f.answers.ids[prompt..].ptr, &[_]c_int{ 1, 1 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(next);
    var worst: f32 = 0;
    for ([_]Array{ ids, next }) |x| {
        const a = try r[0].step(x);
        defer _ = mlx.mlx_array_free(a);
        const b = try r[1].step(x);
        defer _ = mlx.mlx_array_free(b);
        const n = mlx.mlx_array_size(a);
        for (mlx.mlx_array_data_float32(a).?[0..n], mlx.mlx_array_data_float32(b).?[0..n]) |y, z| worst = @max(worst, @abs(y - z));
    }
    std.debug.print("quantized, {d} projections: off by {e:.2}\n", .{ count, worst });
    try testing.expect(count > 20 and worst < bound);
}

test "glm54_tp: the loop's window reads the same after its cache entry has dropped rows, and after a rollback" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    // Every token is read, so that no close call between two tokens' scores decides the result.
    r.model().cfg.index_topk = 1 << 20;
    const long = 3160;
    const tail = 60;
    var ids: [long]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast((i * i * 7 + i * 31) % 256);
    const all = mlx.mlx_array_new_data(&ids, &[_]c_int{ 1, long }, 2, .uint32);
    defer _ = mlx.mlx_array_free(all);
    const want = try r.step(all);
    defer _ = mlx.mlx_array_free(want);
    try r.clear();
    var at: usize = 0;
    var worst: f32 = 0;
    for ([_]usize{ 1000, 1100, 1000 } ++ @as([tail]usize, @splat(1))) |n| {
        const part = mlx.mlx_array_new_data(ids[at..].ptr, &[_]c_int{ 1, @intCast(n) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(part);
        const y = try r.step(part);
        defer _ = mlx.mlx_array_free(y);
        for (mlx.mlx_array_data_float32(y).?[0 .. n * vocab], mlx.mlx_array_data_float32(want).?[at * vocab ..][0 .. n * vocab]) |a, b| worst = @max(worst, @abs(a - b));
        at += n;
        if (at != long - tail / 2) continue;
        // The second pass's entries start past the text's first row by now; drafts are refused here.
        for (r.cache.kv.entries, 0..) |*e, i| try testing.expectEqual(r.model().cfg.visit(@intCast(i)).cycle > 0, e.base > 0);
        var kept = try r.cache.snapshot();
        defer kept.deinit();
        const wrong = mlx.mlx_array_new_data(&[_]u32{ 7, 9, 11, 13, 15 }, &[_]c_int{ 1, 5 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(wrong);
        _ = mlx.mlx_array_free(try r.step(wrong));
        try r.cache.restore(&kept);
    }
    std.debug.print("{d} tokens in parts: off by {e:.2}\n", .{ long, worst });
    try testing.expect(worst < bound);
}

test "glm54_tp: rows taken back leave no trace, in the loop's window either" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    const first = mlx.mlx_array_new_data(f.answers.ids.ptr, &[_]c_int{ 1, prompt }, 2, .uint32);
    defer _ = mlx.mlx_array_free(first);
    _ = mlx.mlx_array_free(try r.step(first));
    // Five drafts are checked and refused, more than the window holds; then the text goes on.
    var kept = try r.cache.snapshot();
    defer kept.deinit();
    const wrong = mlx.mlx_array_new_data(&[_]u32{ 7, 9, 11, 13, 15 }, &[_]c_int{ 1, 5 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(wrong);
    _ = mlx.mlx_array_free(try r.step(wrong));
    try r.cache.restore(&kept);
    const rest = mlx.mlx_array_new_data(f.answers.ids[prompt..].ptr, &[_]c_int{ 1, total - prompt }, 2, .uint32);
    defer _ = mlx.mlx_array_free(rest);
    const y = try r.step(rest);
    defer _ = mlx.mlx_array_free(y);
    for (mlx.mlx_array_data_float32(y).?[0 .. (total - prompt) * vocab], f.answers.logits[prompt * vocab ..]) |a, b| try testing.expect(@abs(a - b) < bound);
}

test "glm54_tp: a token's stored rows are all computed with its logits" {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var f: Files = undefined;
    try f.open();
    defer f.close();
    var r = try Rank.open(f.pack, null, s);
    defer r.close();
    for (0..total) |i| {
        const ids = mlx.mlx_array_new_data(f.answers.ids[i..].ptr, &[_]c_int{ 1, 1 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(ids);
        _ = mlx.mlx_array_free(try r.step(ids));
        for (r.cache.kv.entries) |*e| for ([_]Array{ e.keys, e.values }) |x| {
            var ready = false;
            try mlx.check(mlx._mlx_array_is_available(&ready, x));
            try testing.expect(ready);
        };
    }
}

test "glm54_tp: a quantized KV cache is refused at the load" {
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    const pd = mem.packDir();
    var parsed: abi.Parsed = .{};
    try testing.expect(root.table.parse(&pd, .of(config.tiny_json), .{}, null, true, &parsed).isOk());
    defer root.table.free_parsed(&parsed);
    for ([_][]const u8{ "{\"kv_quant\":\"sym8gs16\"}", "{\"kv_quant\":\"8\"}" }) |settings| {
        var v: abi.Verdict = .ok;
        try testing.expect(root.table.load(&.{ .model_dir = .of("/nowhere"), .dir = &pd, .parsed = &parsed, .settings_json = .of(settings) }, &v) == null);
        try testing.expect(std.mem.indexOf(u8, v.why.slice(), "quantized KV") != null);
    }
}

test "glm54_tp: the host takes this plugin's manifest" {
    const m = kit.dylib.Manifest(root, "pin").value;
    try testing.expect(kit.abi.dylib.negotiate(&m, "pin").isOk());
}
