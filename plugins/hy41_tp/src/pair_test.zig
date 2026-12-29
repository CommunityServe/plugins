//! Two ranks of the tiny pack on one thread against the reference's numbers.

const std = @import("std");
const kit = @import("mlx_serve");
const reference = @import("reference_test.zig");
const fixture = @import("fixture.zig");
const plugin = @import("../plugin.zig");
const table = plugin.table;
const bill = @import("bill.zig");
const config = @import("../config.zig");
const trunk = @import("trunk.zig");
const fast = @import("fast/fast.zig");
const five_test = @import("fast/five_test.zig");

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const driver = kit.bases.trunk;
const fiber = std.Io.fiber;
const testing = std.testing;
const Bench = reference.Bench;
const A = mlx.mlx_array;

/// The link between them. Rank 0 hands in its part and lets rank 1 run up to the same collective; rank 1 joins the two and lets rank 0
/// go on with the result.
pub const Pair = struct {
    ranks: [2]Bench = undefined,
    contexts: [2]fiber.Context = undefined,
    at: usize = 0,
    part: ?struct { x: A, gathers: bool } = null,
    joined: ?A = null,
    sums: usize = 0,
    gathers: usize = 0,
    /// The rows of each sum, in the order the ranks meet in.
    widths: [6 * fixture.layers]c_int = undefined,
    /// The parts the ids are read in; without any, 16 users read them, and two go on from a kept prompt.
    parts: ?[]const c_int = null,
    forwards: usize = 0,
    /// What each rank does in place of reading the reference's ids.
    job: ?*const fn (*Bench) anyerror!void = null,
    second: anyerror!void = {},
    done: bool = false,

    var current: *Pair = undefined;

    /// Both from the whole pack, or each from a pack with the part of rank `parts[rank]`.
    pub fn open(p: *Pair, format: fixture.Format, parts: ?[2]u32) !void {
        for (&p.ranks, 0..) |*b, rank| {
            errdefer if (rank == 1) p.ranks[0].close();
            try b.open(format, &.{ .ctx = p, .rank = @intCast(rank), .world_size = 2, .all_sum = &sum, .all_gather = &gather }, if (parts) |r| .{ .rank = r[rank], .size = 2 } else null);
        }
    }

    pub fn close(p: *Pair) void {
        for (&p.ranks) |*b| b.close();
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, false);
    }

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, true);
    }

    fn meet(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array, gathers: bool) abi.Verdict {
        const p: *Pair = @ptrCast(@alignCast(ctx.?));
        const y = p.join(.{ .ctx = x.ctx }, gathers) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn join(p: *Pair, x: A, gathers: bool) !A {
        try ops.eval(x);
        if (p.at == 0) {
            if (!gathers and p.sums < p.widths.len) p.widths[p.sums] = ops.shape(x)[0];
            (if (gathers) &p.gathers else &p.sums).* += 1;
            p.part = .{ .x = x, .gathers = gathers };
            p.yield();
            defer p.joined = null;
            return p.joined orelse error.RanksOutOfStep;
        }
        const first = p.part orelse return error.RanksOutOfStep;
        p.part = null;
        if (gathers != first.gathers or !std.mem.eql(c_int, ops.shape(first.x), ops.shape(x)) or ops.dtype(first.x) != ops.dtype(x)) return error.RanksOutOfStep;
        var g = p.ranks[1].g.scope();
        defer g.deinit();
        const y = if (gathers) try g.concat(&.{ first.x, x }, 0) else try g.add(first.x, x);
        try ops.eval(y);
        p.joined = g.escape(y);
        const mine = g.escape(y);
        p.yield();
        return mine;
    }

    /// A call of its own: inlined, optimised code keeps values across the switch in registers it does not restore.
    noinline fn yield(p: *Pair) callconv(.c) void {
        const from = p.at;
        p.at ^= 1;
        _ = fiber.contextSwitch(&.{ .old = &p.contexts[from], .new = &p.contexts[p.at] });
    }

    fn secondRank() callconv(.c) noreturn {
        const p = current;
        p.second = p.read(1);
        p.done = true;
        p.yield();
        unreachable;
    }

    fn read(p: *Pair, rank: usize) !void {
        if (p.job) |job| return job(&p.ranks[rank]);
        const parts = p.parts orelse {
            p.forwards = try p.ranks[rank].expectUsers() + try p.ranks[rank].expectRestored();
            return;
        };
        var cache = try reference.newCache();
        defer cache.deinit();
        try p.ranks[rank].expectNear(&cache, 0, parts);
        p.forwards = parts.len;
    }

    /// Both ranks at once.
    pub fn both(p: *Pair) !void {
        const stack = try testing.allocator.alignedAlloc(u8, .@"16", 16 << 20);
        defer testing.allocator.free(stack);
        current = p;
        p.done = false;
        p.sums = 0;
        p.gathers = 0;
        const top = @intFromPtr(stack.ptr) + stack.len;
        p.contexts[1] = switch (@import("builtin").cpu.arch) {
            .aarch64 => .{ .sp = top, .fp = 0, .pc = @intFromPtr(&secondRank) },
            .x86_64 => .{ .rsp = top - 8, .rbp = 0, .rip = @intFromPtr(&secondRank) },
            else => return error.SkipZigTest,
        };
        const first = p.read(0);
        if (!p.done) p.yield();
        try p.second;
        try first;
        try testing.expect(p.done);
    }

    /// Both ranks read the reference's ids in `parts`, or as several users, each held to its numbers, and say the same to the last bit.
    fn expectNear(p: *Pair, parts: ?[]const c_int) !void {
        p.parts = parts;
        try p.both();
        try testing.expectEqual(p.ranks[0].seen.final(), p.ranks[1].seen.final());
        try testing.expectEqual(2 * fixture.layers * p.forwards, p.sums);
        // The Engram rows and the logits.
        try testing.expectEqual(2 * p.forwards, p.gathers);
    }
};

test "hy41_tp: two ranks give the reference's streams and logits, with two sums a layer and two gathers" {
    var p: Pair = .{};
    try p.open(.{}, null);
    defer p.close();
    try p.expectNear(&.{98});
    try p.expectNear(&.{ 37, 53, 1, 1, 1, 1, 1, 1, 1, 1 });
    try p.expectNear(null);
}

test "hy41_tp five: two ranks give the reference's streams and logits from the five rows" {
    defer fast.five.steps = fast.five.kernels;
    fast.five.steps = five_test.operations;
    five_test.entered = 0;
    var p: Pair = .{};
    try p.open(.{}, null);
    defer p.close();
    try p.expectNear(&.{ 37, 53, 1, 1, 1, 1, 1, 1, 1, 1 });
    try testing.expect(five_test.entered > 0);
}

/// The reference's ids `at` to `at + n` into `cache`, as a server reads a prompt's part: the last row's logits.
fn readPart(b: *Bench, g: *ops.Graph, cache: *kit.bases.trunk.Cache, at: c_int, n: c_int) !A {
    const ids = try g.sliceAxis(b.ref.get("ids").?, 0, at, at + n);
    cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
    var out: abi.ForwardOut = .{};
    try testing.expect(reference.Host.served.forward(b.t.model, &.{
        .mode = if (n == 1) .decode else .prefill,
        .rows = @intCast(n),
        .tokens = .{},
        .ids = .{ .ctx = ids.ctx },
        .slots = .of(&.{0}),
        .positions = .of(&.{@intCast(at)}),
        .caches = .of(&.{cache.slot.handle()}),
        .cache_ops = reference.Host.real,
    }, &out).isOk());
    const logits = try g.adopt(.{ .ctx = out.logits.ctx });
    try ops.eval(logits);
    return logits;
}

/// From a kept start of `from` tokens a pass in two halves, cut behind `cut` rows, says to the last bit what two passes say, and so do the
/// steps behind it, which read what it cached.
fn Halved(comptime from: c_int, comptime n: c_int, comptime cut: c_int) type {
    return struct {
        fn job(b: *Bench) !void {
            var g = b.g.scope();
            defer g.deinit();
            var caches = [_]kit.bases.trunk.Cache{ try reference.newCache(), try reference.newCache() };
            defer for (&caches) |*c| c.deinit();
            // The driver's forward tells the host's cache calls.
            _ = try b.numbers();
            if (from > 0) for (&caches) |*c| {
                _ = try readPart(b, &g, c, 0, from);
            };
            _ = try readPart(b, &g, &caches[0], from, cut);
            var want = try readPart(b, &g, &caches[0], from + cut, n - cut);
            var got = try readPart(b, &g, &caches[1], from, n);
            var at: c_int = from + n;
            while (true) : (at += 1) {
                const size = mlx.mlx_array_size(want);
                try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(want).?[0..size], mlx.mlx_array_data_float32(got).?[0..size]);
                if (at == from + n + 6) return;
                want = try readPart(b, &g, &caches[0], at, 1);
                got = try readPart(b, &g, &caches[1], at, 1);
            }
        }

        /// The halved pass alone.
        fn alone(b: *Bench) !void {
            var g = b.g.scope();
            defer g.deinit();
            var cache = try reference.newCache();
            defer cache.deinit();
            _ = try b.numbers();
            _ = try b.prompt(&g, &cache, n);
        }
    };
}

test "hy41_tp: a pair's prompt pass in two halves says what two passes say" {
    var p: Pair = .{};
    try p.open(.{ .bits = 4, .drafts = true }, null);
    defer p.close();
    // Not within a rank's job, which the other's interrupts.
    const own = trunk.halves;
    defer trunk.halves = own;
    trunk.halves = .{ .from = 64, .tile = 4 };
    // From the start, behind whole token groups, and with a group open; past the window's 24 rows each time.
    inline for (.{ .{ 0, 90, 48 }, .{ 20, 64, 32 }, .{ 23, 66, 33 } }) |x| {
        p.job = &Halved(x[0], x[1], x[2]).job;
        try p.both();
        // The start is whole, and so are both passes and the six steps behind either.
        const wholes = 1 + 2 * @as(usize, @intFromBool(x[0] > 0)) + 2 + 2 * 6;
        try testing.expectEqual(2 * fixture.layers * wholes + 4 * fixture.layers - 2, p.sums);
    }
}

test "hy41_tp: while one half's sum is on the link the GPU has the other half's work, and a narrow pass stays whole" {
    var p: Pair = .{};
    try p.open(.{ .bits = 4 }, null);
    defer p.close();
    p.job = &Halved(0, 90, 0).alone;
    try p.both();
    try testing.expectEqual(2 * 2 * fixture.layers, p.sums);
    const own = trunk.halves;
    defer trunk.halves = own;
    trunk.halves = .{ .from = 64, .tile = 4 };
    try p.both();
    // The first half has nothing to sum in the last layer.
    const a, const b = .{ 48, 42 };
    var want: std.ArrayList(c_int) = .empty;
    defer want.deinit(testing.allocator);
    try want.appendSlice(testing.allocator, &.{ a, a, b });
    for (1..fixture.layers - 1) |_| try want.appendSlice(testing.allocator, &.{ a, b, a, b });
    // The last layer: the second half's rest of the one before, then its last row alone.
    try want.appendSlice(testing.allocator, &.{ b, 1, 1 });
    try testing.expectEqualSlices(c_int, want.items, p.widths[2 * fixture.layers .. p.sums]);
}

/// A link to a rank like this one that, as a server's, only adds its exchange to the graph.
pub fn Later(comptime gathers: bool) type {
    return struct {
        pub fn exchange(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
            const s = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(s);
            const part: A = .{ .ctx = x.ctx };
            var y = mlx.mlx_array_new();
            const both = mlx.mlx_vector_array_new_data(&[_]A{ part, part }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            const rc = if (gathers) mlx.mlx_concatenate_axis(&y, both, 0, s) else mlx.mlx_add(&y, part, part, s);
            mlx.check(rc) catch |e| return .named(.failed, @errorName(e));
            out.* = .{ .ctx = y.ctx };
            return .ok;
        }
    };
}

test "hy41_tp: a pair's decode step is built before its ids are known, and says what it says of the same ids from the host" {
    trunk.submits = false;
    defer trunk.submits = true;
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    const tokens = [_]u32{ 7, 90, 201 };
    for ([_]usize{ 1, tokens.len }) |n| {
        var said: [2]A = undefined;
        var g = b.g.scope();
        defer g.deinit();
        for (&said, [_]bool{ false, true }) |*logits, later| {
            var caches: [tokens.len]kit.bases.trunk.Cache = undefined;
            for (caches[0..n]) |*c| c.* = try reference.newCache();
            defer for (caches[0..n]) |*c| c.deinit();
            var handles: [tokens.len]abi.Handle = undefined;
            var positions: [tokens.len]u32 = undefined;
            for (caches[0..n], handles[0..n], positions[0..n], 0..) |*c, *h, *at, u| {
                try ops.eval(try b.prompt(&g, c, @intCast(20 + 9 * u)));
                h.* = c.slot.handle();
                at.* = @intCast(c.kv.step);
            }
            // Drawn within the graph, as a server's sampler draws them.
            const ids = try g.astype(try g.fromSlice(u32, tokens[0..n], &.{ @intCast(n), 1 }), .int32);
            var out: abi.ForwardOut = .{};
            try testing.expect(reference.Host.served.forward(b.t.model, &.{
                .mode = if (n == 1) .decode else .batched_rows,
                .rows = 1,
                .tokens = if (later) .{} else .of(tokens[0..n]),
                .ids = if (later) .{ .ctx = ids.ctx } else .{},
                .slots = .of(([_]u32{ 1, 2, 3 })[0..n]),
                .positions = .of(positions[0..n]),
                .caches = .of(handles[0..n]),
                .cache_ops = reference.Host.real,
            }, &out).isOk());
            logits.* = try g.adopt(.{ .ctx = out.logits.ctx });
            try testing.expect(!mlx.arrayIsAvailable(ids) and !mlx.arrayIsAvailable(logits.*));
            try ops.eval(logits.*);
        }
        const size = mlx.mlx_array_size(said[0]);
        try testing.expectEqualSlices(f32, mlx.mlx_array_data_float32(said[0]).?[0..size], mlx.mlx_array_data_float32(said[1]).?[0..size]);
    }
}

/// `Later`'s link, which keeps what goes into each exchange and what comes out.
const Order = struct {
    var in: [4 * fixture.layers]A = undefined;
    var got: [4 * fixture.layers]A = undefined;
    var gathers: [4 * fixture.layers]bool = undefined;
    var n: usize = 0;
    var keeps = false;

    fn Link(comptime gather: bool) type {
        return struct {
            fn exchange(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
                const v = Later(gather).exchange(ctx, x, out);
                if (!keeps or !v.isOk()) return v;
                for ([_]*A{ &in[n], &got[n] }, [_]?*anyopaque{ x.ctx, out.ctx }) |o, from| {
                    o.* = mlx.mlx_array_new();
                    mlx.check(mlx.mlx_array_set(o, .{ .ctx = from })) catch |e| return .named(.failed, @errorName(e));
                }
                gathers[n] = gather;
                n += 1;
                return v;
            }
        };
    }

    fn clear() void {
        for (in[0..n], got[0..n]) |x, y| {
            _ = mlx.mlx_array_free(x);
            _ = mlx.mlx_array_free(y);
        }
        n = 0;
    }
};

test "hy41_tp: a step's exchanges cross the link in one order, each behind the one before it, also with the five rows" {
    trunk.submits = false;
    defer trunk.submits = true;
    defer fast.five.steps = fast.five.kernels;
    var b: Bench = undefined;
    try b.open(.{}, &.{ .rank = 0, .world_size = 2, .all_sum = &Order.Link(false).exchange, .all_gather = &Order.Link(true).exchange }, null);
    defer b.close();
    // The first forward tells the test's host the server's cache functions.
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    var plain: usize = 0;
    var kinds: @TypeOf(Order.gathers) = undefined;
    // Without a GPU the kernels decline.
    for ([_]fast.five.Steps{ fast.five.kernels, five_test.operations }, 0..) |by, k| {
        fast.five.steps = by;
        five_test.entered = 0;
        var g = b.g.scope();
        defer g.deinit();
        var cache = try reference.newCache();
        defer cache.deinit();
        try ops.eval(try b.prompt(&g, &cache, 20));
        Order.keeps = true;
        defer Order.keeps = false;
        defer Order.clear();
        const logits = try g.adopt(try b.t.forward(&cache, try g.fromSlice(i32, &.{7}, &.{ 1, 1 }), .{ .hidden = false }));
        try testing.expectEqual(k == 1, five_test.entered > 0);
        if (k == 0) {
            plain = Order.n;
            kinds = Order.gathers;
            try testing.expect(plain >= 2 * fixture.layers);
        }
        try testing.expectEqual(plain, Order.n);
        try testing.expectEqualSlices(bool, kinds[0..plain], Order.gathers[0..plain]);
        // What an exchange sends is made of all that came before it, and of nothing that comes later: no walk of the graph can change the order.
        for (0..plain) |i| {
            errdefer std.debug.print("exchange {d} of {d}\n", .{ i, plain });
            try ops.eval(Order.in[i]);
            // The logits' own exchange, if there is one, ends the step.
            for (Order.got[0..plain], 0..) |x, j| try testing.expectEqual(j < i, mlx.arrayIsAvailable(x));
        }
        try ops.eval(logits);
    }
}

test "hy41_tp: packs cut for the two ranks give what the whole pack does, and a rank refuses the other's" {
    const format: fixture.Format = .{ .bits = 4 };
    var whole: Bench = undefined;
    try whole.open(format, null, null);
    defer whole.close();
    const want = try whole.numbers();
    var p: Pair = .{};
    try testing.expectError(error.WeightLayout, p.open(format, .{ 1, 0 }));
    for ([_]?[2]u32{ null, .{ 0, 1 } }) |parts| {
        try p.open(format, parts);
        defer p.close();
        for (&p.ranks) |*b| b.want = want;
        try p.expectNear(&.{ 90, 1, 7 });
    }
}

test "hy41_tp: a rank is billed what its load holds, every number once, from the whole pack and from its own" {
    var p: Pair = .{};
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    defer bill.matrix_unit = null;
    bill.matrix_unit = true;
    // With room for the second copies, and without. Only the release's widths have a head to copy.
    for ([_]?[2]u32{ null, .{ 0, 1 }, null, .{ 0, 1 }, .{ 0, 1 }, .{ 0, 1 } }, [_]bool{ true, true, false, false, true, false }, 0..) |parts, room, i| {
        const wide = i > 3;
        machine.device_working_set = if (room) 1 << 40 else 1 << 30;
        try p.open(.{ .bits = 4, .released = true, .wide = wide, .drafts = true }, parts);
        defer p.close();
        for (&p.ranks, 0..) |*b, rank| {
            var path: [std.fs.max_path_bytes]u8 = undefined;
            const dir = path[0..try b.tmp.dir.realPath(testing.io, &path)];
            var billed: u64 = 0;
            const hook = table.dist.?.rankBytes().?;
            const v = if (comptime @TypeOf(hook) == *const @TypeOf(plugin.rankBytes)) hook(&b.t.parsed, .of(dir), .of("{}"), @intCast(rank), 2, &billed) else hook(&b.t.parsed, .of(dir), @intCast(rank), 2, &billed);
            try testing.expect(v.isOk());
            const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
            // The pack has no rotary frequencies, no head sizes, starts and multipliers of the Engram hashes, and no pad entry behind the map.
            const c = config.of(&b.t.parsed);
            const made = c.engram_layer_ids.len * (8 * (2 * c.hashHeads() + 3) + 4) + 3 * 4 * c.qk_rope_head_dim / 2;
            try testing.expectEqual(try heldBytes(&m.weights), billed + made);
            try testing.expectEqual(room and wide, m.rounds.?.t.upper != null);
            for (m.base.weights.layers) |*layer| if (layer.mlp == .experts) try testing.expectEqual(room, layer.mlp.experts.blocks != null);
        }
    }
}

test "hy41_tp: a head with F32 scales loads without the second copy, with and without room for one, and is billed none" {
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    defer bill.matrix_unit = null;
    bill.matrix_unit = true;
    for ([_]bool{ true, false }) |long| for ([_]u64{ 1 << 40, 1 << 30 }) |room| {
        errdefer std.debug.print("F32: {}, {d} GiB\n", .{ long, room >> 30 });
        machine.device_working_set = room;
        var p: Pair = .{};
        try p.open(.{ .bits = 4, .released = true, .wide = true, .drafts = true, .long_scales = long }, null);
        defer p.close();
        for (&p.ranks) |*r| {
            const m: *plugin.Model = @ptrCast(@alignCast(r.t.model));
            // BF16 scales are the control: with room there is a copy.
            try testing.expectEqual(!long and room == 1 << 40, m.rounds.?.t.upper != null);
        }
    };
}

/// The bytes of all numbers `g` owns an array of, each once however many arrays show it.
fn heldBytes(g: *const ops.Graph) !u64 {
    var parts: std.ArrayList([2]usize) = .empty;
    defer parts.deinit(testing.allocator);
    for ([_][]const A{ g.owned.buf[0..g.owned.n], g.owned.heap.items }) |xs| for (xs) |x| {
        try ops.eval(x);
        const from = @intFromPtr(mlx.mlx_array_data_uint8(x));
        try parts.append(testing.allocator, .{ from, from + mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x) });
    };
    std.mem.sort([2]usize, parts.items, {}, struct {
        fn before(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.before);
    var sum: u64 = 0;
    var end: usize = 0;
    for (parts.items) |p| {
        sum += p[1] -| @max(p[0], end);
        end = @max(end, p[1]);
    }
    return sum;
}

/// Prompts whose last token is read in the pass before it, as the host folds it in, against the same prompts with a pass of its own for it.
fn folds(b: *Bench) !void {
    var caches: [4]driver.Cache = undefined;
    for (caches[0..2]) |*c| c.* = try reference.newCache();
    defer for (caches[0..2]) |*c| c.deinit();
    var g = b.g.scope();
    defer g.deinit();
    // Two requests decode meanwhile, and the prompts join them.
    for (caches[0..2], [_]c_int{ 17, 50 }) |*c, n| try ops.eval(try b.prompt(&g, c, n));
    // `kept`: the tokens a kept prompt gives them; two of them fill a window's ring.
    for ([_]struct { kept: c_int = 0, n: c_int }{ .{ .n = 2 }, .{ .n = 30 }, .{ .n = 128 }, .{ .n = 129 }, .{ .n = 2049 }, .{ .kept = 300, .n = 40 }, .{ .kept = 2060, .n = 131 } }) |x| {
        for (caches[2..]) |*c| c.* = try reference.newCache();
        defer for (caches[2..]) |*c| c.deinit();
        if (x.kept > 0) {
            var first = try reference.newCache();
            defer first.deinit();
            try ops.eval(try b.prompt(&g, &first, x.kept));
            var kept = try first.snapshot();
            defer kept.deinit();
            for (caches[2..]) |*c| try c.restore(&kept);
        }
        try ops.eval(try b.prompt(&g, &caches[2], x.n - 1));
        const apart = try b.prompt(&g, &caches[2], 1);
        const folded = try b.prompt(&g, &caches[3], x.n);
        try reference.expectRow(&g, folded, apart, "logits of a prompt of", @intCast(x.n), x.n - 1);
        try testing.expectEqual(try likeliest(&g, apart), try likeliest(&g, folded));
        for (caches[2].kv.entries, caches[3].kv.entries, 0..) |*p, *q, i| for ([_]A{ p.keys, p.values }, [_]A{ q.keys, q.values }) |k, l| {
            try testing.expectEqual(p.base, q.base);
            const rows: c_int = @intCast(caches[2].pos - p.base);
            try reference.expectRow(&g, try g.sliceAxis(l, 2, 0, rows), try g.sliceAxis(k, 2, 0, rows), "the cache of layer", i, x.n - 1);
        };
        for (0..2) |_| {
            const rows = try b.together(&g, &caches, &.{ 0, 2, 1, 3 }, 1, &.{});
            try reference.expectRow(&g, try g.sliceAxis(rows, 0, 3, 4), try g.sliceAxis(rows, 0, 1, 2), "a step in a group behind a prompt of", @intCast(x.n), 0);
        }
    }
}

fn likeliest(g: *ops.Graph, logits: A) !u32 {
    const id = try g.astype(try g.argmax(logits, 1, false), .uint32);
    try ops.eval(id);
    return mlx.mlx_array_data_uint32(id).?[0];
}

test "hy41_tp: two ranks read a prompt's last token in the pass before it as in one of its own" {
    var p: Pair = .{ .job = &folds };
    try p.open(.{ .bits = 4 }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: only two ranks share the model" {
    const d = table.dist.?;
    const mem: kit.sdk.fixture.MemDir = .{ .files = &.{} };
    var parsed: abi.Parsed = .{};
    try testing.expect(table.parse(&mem.packDir(), .of(fixture.config_json), .{}, null, true, &parsed).isOk());
    defer table.free_parsed(&parsed);
    try testing.expect(d.supportsTensor(&parsed, 2) and !d.supportsTensor(&parsed, 4) and !d.supportsPipeline(&parsed, 2));
}

test "hy41_tp: a launch that another is put behind is computed with it" {
    var g = ops.Graph.init(testing.allocator, @import("fast/testkit.zig").stream());
    defer g.deinit();
    inline for (.{ fast.attn.gateBehind, fast.experts.behindShared, @import("rows.zig").beside }) |tie| {
        const x = try g.square(try g.full(&.{ 1, 8 }, try g.scalar(3, .float32), .float32));
        const first = try g.square(try g.ones(&.{ 1, 8 }, .float32));
        const y = try tie(&g, x, first);
        try ops.eval(y);
        try testing.expect(mlx.arrayIsAvailable(first));
        try testing.expectEqual(9, mlx.mlx_array_data_float32(y).?[0]);
    }
    // More rows than one wait for nothing.
    const first = try g.square(try g.ones(&.{ 2, 8 }, .float32));
    try ops.eval(try fast.experts.behindShared(&g, try g.square(try g.ones(&.{ 2, 8 }, .float32)), first));
    try testing.expect(!mlx.arrayIsAvailable(first));
}
