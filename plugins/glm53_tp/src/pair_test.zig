//! The pair in one process: both ranks' models over the tiny pack, each on its own stack, meeting at every collective
//! without a wire. One rank of one runs the same load and the same forward over the whole pack: the reference.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const driver = kit.bases.trunk;
const cache_ops = kit.testing.cache_ops;
const root = @import("../plugin.zig");
const fixture = @import("fixture.zig");
const plan = @import("fp8/plan.zig");
const logitsOf = @import("rank.zig").logits;
const few_rows = @import("rank.zig").few_rows;
const testing = std.testing;
const fiber = std.Io.fiber;

const A = mlx.mlx_array;

fn skipsHere() bool {
    return !mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu();
}

/// A draft round after the token `t1`.
const Ask = struct {
    slot: usize = 0,
    t1: u32,
    cap: u32,
    copy: []const u32 = &.{},
    stops: []const u32 = &.{},
    /// Null: a greedy round. Else the host's two halves, which keep at most this many of the block's guesses. In a group
    /// always two halves; null keeps those the trunk says itself.
    keep: ?u32 = null,
    temperature: f32 = 0,
    /// What a round costs by its guesses; empty: not timed.
    ms: []const f32 = &.{},

    fn forward(ask: *const Ask, t1: *const [1]u32, request: *const [1]u32, at: *const [1]u32, cache: *const [1]abi.Handle) abi.Forward {
        return .{
            .mode = if (ask.keep == null) .decode else .verify,
            .rows = 1,
            .tokens = .of(t1),
            .slots = .of(request),
            .positions = .of(at),
            .caches = .of(cache),
            .cache_ops = &unread,
            .accept_cap = ask.cap,
            .draft_ids = .of(ask.copy),
            .stop_ids = .of(ask.stops),
            .draft_temperature = ask.temperature,
            .draft_seed = 7,
            .round_ms = .of(ask.ms),
            .settles_round = true,
        };
    }
};

const Job = union(enum) {
    read: A,
    /// A prompt's rows, the first of which leave a state for the next turn (`Rank.filed`).
    pass: struct { A, usize },
    draft: Ask,
    /// A new request's prompt, for a slot beside the rank's own.
    join: struct { usize, A },
    /// The rest of a prompt that `join` began.
    more: struct { usize, A },
    /// A token for the rank's own slot and each of the next.
    together: []const u32,
    /// A round for each of these slots, verified and finished as one group.
    group: []const Ask,
    /// The same, but nobody finishes it.
    leave: []const Ask,
};

/// The slots beside a rank's own: with it, one more than two launches take, and than a group has.
const neighbours: usize = @import("budget.zig").max_requests;

/// The host's caches for a call of a few rows, which never looks at the KV rows before it appends: MLX would copy them
/// whole.
const unread = blk: {
    var ops = cache_ops.For(cache_ops.Entry).ops;
    ops.view = struct {
        fn refused(_: abi.Handle, _: u32, _: abi.Stream, _: *abi.KvView) callconv(.c) abi.Verdict {
            return .named(.failed, "KV rows read before the append");
        }
    }.refused;
    break :blk ops;
};

/// What one job gave: a call's or a verified block's logits, the law its guesses were drawn from, the round.
const Said = struct {
    logits: A = .{},
    law: A = .{},
    round: abi.Round = .{},
    /// A group's, in the order it was asked.
    rounds: [1 + neighbours]abi.Round = @splat(.{}),

    fn deinit(o: Said) void {
        for ([_]A{ o.logits, o.law }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
    }
};

/// One rank's model and cache, driven as the host drives a slot, and the caches of the slots beside it.
const Rank = struct {
    trunk: driver.Trunk,
    cache: driver.Cache,
    others: [neighbours]driver.Cache,
    /// The host's id of the request in each slot.
    requests: [1 + neighbours]u32 = undefined,
    last_request: u32 = 1 + neighbours,
    /// What a group's rounds cost by this rank's own clock.
    clock: []const f32 = &.{},
    /// Where the handle of the next round alone points: rank 0's moves from round to round, as the host's does.
    places: [2]@FieldType(driver.Cache, "slot") = undefined,
    place: usize = 0,
    moves: bool = false,
    /// The states the last `pass` filed, by layer: conv, ssm.
    filed: [fixture.layers][2]A = @splat(@splat(.{})),

    fn open(dir: []const u8, pd: *const abi.PackDir, d: abi.DistOps, s: mlx.mlx_stream) !Rank {
        var t: driver.Trunk = .{ .table = &root.table, .s = s, .kv_step = false };
        try testing.expect(root.table.parse(pd, .of(fixture.config_json), .{}, null, false, &t.parsed).isOk());
        errdefer t.close(false);
        t.model = try root.loadModel(&.{ .model_dir = .of(dir), .dir = pd, .parsed = &t.parsed }, s, d);
        errdefer t.table.unload(t.model);
        var r: Rank = .{ .trunk = t, .cache = try .init(testing.allocator, fixture.layers), .others = undefined };
        for (&r.others) |*c| c.* = try .init(testing.allocator, fixture.layers);
        for (&r.requests, 1..) |*id, i| id.* = @intCast(i);
        return r;
    }

    fn close(r: *Rank) void {
        r.dropFiled();
        r.cache.deinit();
        for (&r.others) |*c| c.deinit();
        r.trunk.close(true);
    }

    /// An empty cache, for the next prompt.
    fn clear(r: *Rank) !void {
        try empty(&r.cache);
    }

    fn empty(cache: *driver.Cache) !void {
        cache.deinit();
        cache.* = try .init(testing.allocator, fixture.layers);
    }

    /// The logits `[1, rows, V]` of `ids` after what the cache holds, evaluated.
    fn step(r: *Rank, ids: A) !A {
        return r.stepOn(&r.cache, ids);
    }

    fn stepOn(r: *Rank, cache: *driver.Cache, ids: A) !A {
        const y = try r.trunk.forward(cache, ids, .{ .hidden = false });
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }

    fn dropFiled(r: *Rank) void {
        for (&r.filed) |*both| for (both) |*x| {
            if (x.ctx != null) _ = mlx.mlx_array_free(x.*);
            x.* = .{};
        };
    }

    fn file(ctx: *anyopaque, _: u64, states: []const abi.LayerState) anyerror!void {
        const r: *Rank = @ptrCast(@alignCast(ctx));
        r.dropFiled();
        for (states) |st| for (&r.filed[st.layer], [_]abi.Array{ st.conv, st.ssm }) |*x, from| if (from.ctx != null) {
            x.* = try kit.mlx_array.materializedOwnedCopy(r.trunk.s, .{ .ctx = from.ctx });
            try mlx.check(mlx.mlx_array_eval(x.*));
        };
    }

    /// The logits of `ids` after what the cache holds, with the states after the first `at` positions filed.
    fn pass(r: *Rank, ids: A, at: usize) !A {
        const c = &r.cache;
        c.slot = .{ .kv = &c.kv, .ssm = c.entries, .checkpoints = &.{ .ctx = r, .file = &file } };
        var out: abi.ForwardOut = .{};
        const rows: u32 = @intCast(mlx.getShape(ids)[1]);
        if (!root.table.forward(r.trunk.model, &.{
            .mode = .prefill,
            .rows = rows,
            .tokens = .{},
            .ids = .{ .ctx = ids.ctx },
            .slots = .of(&.{0}),
            .positions = .of(&.{@intCast(c.pos)}),
            .caches = .of(&.{c.slot.handle()}),
            .cache_ops = &cache_ops.For(cache_ops.Entry).ops,
            .ssm_checkpoints = .of(&.{at}),
        }, &out).isOk()) return error.ForwardFailed;
        c.pos += rows;
        const y: A = .{ .ctx = out.logits.ctx };
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }

    /// The next turn's cache: the KV rows and the filed states, both cut at `at`.
    fn resumeAt(r: *Rank, at: usize) !void {
        for (r.cache.entries, r.filed) |*e, both| for ([_]*A{ &e.conv_state, &e.ssm_state }, both) |to, from| {
            if (to.ctx != null) _ = mlx.mlx_array_free(to.*);
            to.* = .{};
            if (from.ctx == null) continue;
            to.* = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(to, from);
        };
        try r.cache.kv.truncate(at, r.trunk.s);
        r.cache.pos = at;
    }

    fn slots(r: *Rank) [1 + neighbours]*driver.Cache {
        var all: [1 + neighbours]*driver.Cache = undefined;
        all[0] = &r.cache;
        for (all[1..], &r.others) |*c, *other| c.* = other;
        return all;
    }

    /// The logits `[slots, V]` of a token for each slot, evaluated.
    fn together(r: *Rank, tokens: []const u32) !A {
        var ids: [1 + neighbours]u32 = undefined;
        var handles: [1 + neighbours]abi.Handle = undefined;
        var positions: [1 + neighbours]u32 = undefined;
        for (r.slots()[0..tokens.len], 0..) |c, i| {
            c.slot = .{ .kv = &c.kv, .ssm = c.entries };
            ids[i] = @intCast(i);
            handles[i] = c.slot.handle();
            positions[i] = @intCast(c.pos);
            c.pos += 1;
        }
        var out: abi.ForwardOut = .{};
        if (!root.table.forward(r.trunk.model, &.{
            .mode = .batched_rows,
            .rows = 1,
            .tokens = .of(tokens),
            .slots = .of(ids[0..tokens.len]),
            .positions = .of(positions[0..tokens.len]),
            .caches = .of(handles[0..tokens.len]),
            .cache_ops = &unread,
        }, &out).isOk()) return error.ForwardFailed;
        const y: A = .{ .ctx = out.logits.ctx };
        try mlx.check(mlx.mlx_array_eval(y));
        return y;
    }

    fn do(r: *Rank, job: Job) !Said {
        return switch (job) {
            .read => |ids| .{ .logits = try r.step(ids) },
            .pass => |x| .{ .logits = try r.pass(x[0], x[1]) },
            .draft => |ask| r.draft(ask),
            .join => |x| blk: {
                r.release(1 + x[0]);
                r.last_request += 1;
                r.requests[1 + x[0]] = r.last_request;
                try empty(&r.others[x[0]]);
                break :blk .{ .logits = try r.stepOn(&r.others[x[0]], x[1]) };
            },
            .more => |x| .{ .logits = try r.stepOn(&r.others[x[0]], x[1]) },
            .together => |tokens| .{ .logits = try r.together(tokens) },
            .group => |asks| r.group(asks, true),
            .leave => |asks| r.group(asks, false),
        };
    }

    /// The request in `slot` has ended.
    fn release(r: *Rank, slot: usize) void {
        root.table.release_slot.?(r.trunk.model, r.requests[slot]);
    }

    /// The round, then the cut of the KV rows it did not keep, which is the host's.
    fn draft(r: *Rank, ask: Ask) !Said {
        const hooks = root.table.spec.?.native_drafter.?;
        if (r.moves) r.place ^= 1;
        const place = &r.places[r.place];
        place.* = .{ .kv = &r.cache.kv, .ssm = r.cache.entries };
        const f = ask.forward(&.{ask.t1}, r.requests[0..1], &.{@intCast(r.cache.pos)}, &.{place.handle()});
        var out: abi.ForwardOut = .{};
        const m = r.trunk.model;
        if (!(if (ask.keep == null) hooks.step(m, &f, &out) else hooks.verify.?(m, &f, &out)).isOk()) return error.DraftFailed;
        const said: Said = .{ .logits = .{ .ctx = out.logits.ctx }, .law = .{ .ctx = out.draft_probs.ctx }, .round = out.round };
        errdefer said.deinit();
        for ([_]A{ said.logits, said.law }) |x| if (x.ctx != null) try mlx.check(mlx.mlx_array_eval(x));
        if (ask.keep) |n| if (!hooks.finish.?(m, n, &out).isOk()) return error.DraftFailed;
        try settle(&r.cache, 1 + (ask.keep orelse out.round.accepted), &out, r.trunk.s);
        return said;
    }

    fn settle(cache: *driver.Cache, kept: usize, out: *const abi.ForwardOut, s: mlx.mlx_stream) !void {
        const position: usize = @intCast(out.round.position);
        try testing.expectEqual(cache.pos + kept, position);
        try cache.kv.truncate(position, s);
        cache.pos = position;
    }

    /// `draft` for several slots at once: the logits of all their rows, the one law asked for, and the rounds with what
    /// each kept. One that nobody `finishes` says nothing, and refuses the finish of another.
    fn group(r: *Rank, asks: []const Ask, finishes: bool) !Said {
        const hooks = root.table.spec.?.native_drafter.?;
        const m = r.trunk.model;
        const n = asks.len;
        const most = 1 + neighbours;
        var requests: [most]u32 = undefined;
        var at: [most][1]u32 = undefined;
        var handles: [most][1]abi.Handle = undefined;
        var fs: [most]abi.Forward = undefined;
        var outs: [most]abi.ForwardOut = @splat(.{});
        var keep: [most]u32 = @splat(0);
        for (asks, 0..) |*ask, i| {
            const cache = r.slots()[ask.slot];
            cache.slot = .{ .kv = &cache.kv, .ssm = cache.entries };
            requests[i] = r.requests[ask.slot];
            at[i] = .{@intCast(cache.pos)};
            handles[i] = .{cache.slot.handle()};
            fs[i] = ask.forward((&ask.t1)[0..1], requests[i..][0..1], &at[i], &handles[i]);
            if (r.clock.len > 0) fs[i].round_ms = .of(r.clock);
        }
        if (!hooks.verify_group.?(m, &fs, &outs, @intCast(n)).isOk()) return error.DraftFailed;
        var g = kit.mlx_ops.Graph.init(testing.allocator, r.trunk.s);
        defer g.deinit();
        var rows: [most]A = undefined;
        var law: A = .{};
        for (outs[0..n], rows[0..n]) |*out, *x| {
            x.* = try g.adopt(.{ .ctx = out.logits.ctx });
            if (out.draft_probs.ctx != null) law = try g.adopt(.{ .ctx = out.draft_probs.ctx });
        }
        const all = try g.concat(rows[0..n], 0);
        const picks = try g.astype(try g.argmax(all, -1, false), .uint32);
        try kit.mlx_ops.evalMany(&.{ all, picks });
        if (!finishes) {
            try testing.expect(!hooks.finish_group.?(m, &requests, &keep, &outs, @intCast(n - 1)).isOk());
            std.mem.swap(u32, &requests[0], &requests[1]);
            try testing.expect(!hooks.finish_group.?(m, &requests, &keep, &outs, @intCast(n)).isOk());
            return .{};
        }
        var own = (mlx.mlx_array_data_uint32(picks) orelse return error.NoData)[0..mlx.mlx_array_size(picks)];
        var said: Said = .{};
        for (asks, outs[0..n], keep[0..n], said.rounds[0..n]) |*ask, *out, *kept, *round| {
            round.* = out.round;
            var same: u32 = 0;
            while (same + 1 < round.n and own[same] == round.tokens[same + 1]) same += 1;
            kept.* = @min(ask.keep orelse same, round.n - 1);
            round.accepted = kept.*;
            round.next_token = own[kept.*];
            own = own[round.n..];
        }
        if (!hooks.finish_group.?(m, &requests, &keep, &outs, @intCast(n)).isOk()) return error.DraftFailed;
        for (asks, keep[0..n], outs[0..n]) |*ask, kept, *out| try settle(r.slots()[ask.slot], 1 + kept, out, r.trunk.s);
        if (law.ctx != null) {
            try mlx.check(mlx.mlx_array_eval(law));
            said.law = g.escape(law);
        }
        said.logits = g.escape(all);
        return said;
    }
};

/// The group of one: every collective is its own part. With `parted` its sums are rounded as a pair's are.
fn alone(parted: *bool) abi.DistOps {
    return .{ .ctx = parted, .all_sum = &itselfOrParted, .all_gather = &itself };
}

fn itselfOrParted(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
    if (!@as(*const bool, @ptrCast(ctx.?)).*) return itself(ctx, x, out);
    const y = inParts(.{ .ctx = x.ctx }) catch |e| return .named(.failed, @errorName(e));
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

/// `x` as the sum of a third and two thirds of it, each rounded to BF16.
fn inParts(x: A) !A {
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var g = kit.mlx_ops.Graph.init(std.heap.c_allocator, s);
    defer g.deinit();
    const wide = try g.astype(x, .float32);
    var parts: [2]A = undefined;
    for (&parts, [_]f32{ 1.0 / 3.0, 2.0 / 3.0 }) |*part, share|
        part.* = try g.astype(try g.astype(try g.mulScalar(wide, share), .bfloat16), .float32);
    return g.escape(try g.astype(try g.add(parts[0], parts[1]), mlx.mlx_array_dtype(x)));
}

fn itself(_: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
    var y = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&y, .{ .ctx = x.ctx });
    out.* = .{ .ctx = y.ctx };
    return .ok;
}

/// Two ranks on one thread. Rank 0 hands in its part and yields; rank 1 runs up to the same collective, joins the two
/// and yields back, so each forward runs once.
const Pair = struct {
    ranks: [2]Rank = undefined,
    stack: []align(16) u8,
    contexts: [2]fiber.Context = undefined,
    at: usize = 0,
    part: ?A = null,
    gathers: bool = false,
    joined: A = .{},
    /// How often the ranks met.
    meetings: usize = 0,
    /// Each rank's last result.
    last: [2]A = @splat(.{}),
    job: Job = undefined,
    second: anyerror!Said = error.NotRun,
    done: bool = false,

    var current: *Pair = undefined;

    fn ops(p: *Pair, rank: u32) abi.DistOps {
        return .{ .ctx = p, .rank = rank, .world_size = 2, .all_sum = &sum, .all_gather = &gather };
    }

    fn sum(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, false);
    }

    fn gather(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array) callconv(.c) abi.Verdict {
        return meet(ctx, x, out, true);
    }

    fn meet(ctx: ?*anyopaque, x: abi.Array, out: *abi.Array, gathers: bool) abi.Verdict {
        const p: *Pair = @ptrCast(@alignCast(ctx.?));
        const y = p.arrive(.{ .ctx = x.ctx }, gathers) catch |e| return .named(.failed, @errorName(e));
        out.* = .{ .ctx = y.ctx };
        return .ok;
    }

    fn arrive(p: *Pair, x: A, gathers: bool) !A {
        try mlx.check(mlx.mlx_array_eval(x));
        try p.follows();
        if (p.at == 0) {
            p.meetings += 1;
            p.part = x;
            p.gathers = gathers;
            p.yield();
            if (p.done or p.part != null) return error.RanksOutOfStep;
            defer _ = mlx.mlx_array_free(p.joined);
            return p.result(p.joined);
        }
        const other = p.part orelse return error.RanksOutOfStep;
        if (gathers != p.gathers or !std.mem.eql(c_int, mlx.getShape(other), mlx.getShape(x)) or mlx.mlx_array_dtype(other) != mlx.mlx_array_dtype(x)) return error.RanksOutOfStep;
        const s = p.ranks[1].trunk.s;
        var y = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(y);
        if (gathers) {
            const both = mlx.mlx_vector_array_new_data(&[_]A{ other, x }, 2);
            defer _ = mlx.mlx_vector_array_free(both);
            try mlx.check(mlx.mlx_concatenate_axis(&y, both, 0, s));
        } else try mlx.check(mlx.mlx_add(&y, other, x, s));
        try mlx.check(mlx.mlx_array_eval(y));
        const own = try p.result(y);
        p.joined = y;
        p.part = null;
        p.yield();
        return own;
    }

    /// The link runs a rank's collectives in the order MLX reaches them. A part that is ready while the collective built
    /// before it still waits is one that MLX may send first.
    fn follows(p: *Pair) !void {
        if (p.last[p.at].ctx == null) return;
        try mlx.check(mlx.mlx_synchronize(p.ranks[p.at].trunk.s));
        if (!mlx.arrayIsAvailable(p.last[p.at])) return error.CollectivesUnordered;
    }

    /// `y` for the rank that runs, not evaluated yet, as the link returns it.
    fn result(p: *Pair, y: A) !A {
        var own = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(own);
        try mlx.check(mlx.mlx_copy(&own, y, p.ranks[p.at].trunk.s));
        _ = mlx.mlx_array_set(&p.last[p.at], own);
        return own;
    }

    /// A call of its own: inlined, optimised code keeps values across the switch in registers it does not restore.
    noinline fn yield(p: *Pair) callconv(.c) void {
        const from = p.at;
        p.at ^= 1;
        _ = fiber.contextSwitch(&.{ .old = &p.contexts[from], .new = &p.contexts[p.at] });
    }

    fn secondRank() callconv(.c) noreturn {
        const p = current;
        p.second = p.ranks[1].do(p.job);
        p.done = true;
        p.yield();
        unreachable;
    }

    fn step(p: *Pair, ids: A) !A {
        return (try p.do(.{ .read = ids })).logits;
    }

    /// What both ranks say of one job; it must be the same.
    fn do(p: *Pair, job: Job) !Said {
        current = p;
        p.job = job;
        p.done = false;
        p.part = null;
        const top = @intFromPtr(p.stack.ptr) + p.stack.len;
        p.contexts[1] = switch (@import("builtin").cpu.arch) {
            .aarch64 => .{ .sp = top, .fp = 0, .pc = @intFromPtr(&secondRank) },
            .x86_64 => .{ .rsp = top - 8, .rbp = 0, .rip = @intFromPtr(&secondRank) },
            else => return error.SkipZigTest,
        };
        const first = p.ranks[0].do(job);
        if (!p.done) p.yield();
        const b = p.second catch |e| {
            if (first) |a| a.deinit() else |_| {}
            return e;
        };
        defer b.deinit();
        const a = try first;
        errdefer a.deinit();
        try testing.expect(p.done);
        for ([_]A{ a.logits, a.law }, [_]A{ b.logits, b.law }) |x, y| {
            if (x.ctx != null) try kit.mlx_ops.expectBitEqual(x, y) else try testing.expect(y.ctx == null);
        }
        try testing.expectEqualDeep(a.round, b.round);
        try testing.expectEqualDeep(a.rounds, b.rounds);
        return a;
    }
};

fn words(a: A) ![]const u16 {
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(a));
    return (mlx.mlx_array_data_bfloat16(a) orelse return error.NoData)[0..mlx.mlx_array_size(a)];
}

/// `rows` ids from `from` on.
fn idsOf(buf: []i32, from: usize) A {
    for (buf, from..) |*v, i| v.* = @intCast((i * 37 + i / 7 + 11) % fixture.vocab);
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, @intCast(buf.len) }, 2, .int32);
}

/// |got - want| / |want| over the logits of the calls added to it, and of their worst row.
const Distance = struct {
    off: f64 = 0,
    size: f64 = 0,
    row: f64 = 0,

    fn add(d: *Distance, got: []const u16, want: []const u16) void {
        var at: usize = 0;
        while (at < want.len) : (at += fixture.vocab) {
            var off: f64 = 0;
            var size: f64 = 0;
            for (got[at..][0..fixture.vocab], want[at..][0..fixture.vocab]) |x, y| {
                const v: f64 = plan.bf16ToF32(y);
                const e = plan.bf16ToF32(x) - v;
                off += e * e;
                size += v * v;
            }
            d.row = @max(d.row, off / size);
            d.off += off;
            d.size += size;
        }
    }

    /// How far a split forward may lie from the whole one: twice as far as the whole one moves when only its sums are
    /// rounded in parts (`inParts`). Past one projection, which `src/fp8/split_test.zig` bounds, no arithmetic says what
    /// a rounding grows to: at the next E4M3 rounding a value goes a whole step or none. Independent halves of a sum
    /// round by sqrt(9/5) of what thirds do; the rest is room for the draw. A row lost or out of place is wrong by about
    /// its own size. A late layer's halves read for the wrong ranks may stay below: the load test holds each rank to its
    /// own.
    fn expectNear(d: Distance, parted: Distance, rows: usize) !void {
        const got = [_]f64{ @sqrt(d.off / d.size), @sqrt(d.row) };
        const moved = [_]f64{ @sqrt(parted.off / parted.size), @sqrt(parted.row) };
        if (got[0] <= 2 * moved[0] and got[1] <= 2 * moved[1]) return;
        std.debug.print("{d} rows: the pair is off by {d:.4}, its worst row by {d:.4}; rounding alone moves them by {d:.4} and {d:.4}\n", .{ rows, got[0], got[1], moved[0], moved[1] });
        return error.TestUnexpectedResult;
    }
};

/// How far a row the draft layer keeps may lie from the same one read another way, over prompts of a few rows.
const pair_bound = 1.0 / 4.0;

/// The whole model on one rank and the pair, over the tiny pack.
const Setup = struct {
    arena: std.heap.ArenaAllocator,
    s: mlx.mlx_stream,
    whole: Rank,
    /// Rounds the whole model's sums in parts.
    parted: bool,
    pair: Pair,

    fn open(t: *Setup) !void {
        t.arena = .init(testing.allocator);
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        const files = try fixture.files(a);
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        for (files) |f| try td.dir.writeFile(testing.io, .{ .sub_path = f.name, .data = f.bytes });
        var path: [std.fs.max_path_bytes]u8 = undefined;
        const dir = path[0..try td.dir.realPath(testing.io, &path)];
        const mem: kit.sdk.fixture.MemDir = .{ .files = files };
        const pd = mem.packDir();
        t.s = if (skipsHere()) mlx.mlx_default_cpu_stream_new() else mlx.gpuStream();
        errdefer _ = mlx.mlx_stream_free(t.s);
        t.parted = false;
        t.whole = try Rank.open(dir, &pd, alone(&t.parted), t.s);
        errdefer t.whole.close();
        t.pair = .{ .stack = try a.alignedAlloc(u8, .@"16", 16 << 20) };
        t.pair.ranks[0] = try Rank.open(dir, &pd, t.pair.ops(0), t.s);
        errdefer t.pair.ranks[0].close();
        t.pair.ranks[0].moves = true;
        t.pair.ranks[1] = try Rank.open(dir, &pd, t.pair.ops(1), t.s);
    }

    fn close(t: *Setup) void {
        for (t.pair.last) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        for (&t.pair.ranks) |*r| r.close();
        t.whole.close();
        _ = mlx.mlx_stream_free(t.s);
        t.arena.deinit();
    }
};

test "glm53_tp: both ranks of a pair end prompts of 1 to 9000 rows on the same logits, near the whole model's" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 9000);
    var single: [2]Distance = @splat(.{});
    // Narrow, one span, two spans of like and unlike widths, and more than one launch takes.
    for ([_]usize{ 1, 16, 17, 35, 2047, 2048, 2049, 9000 }) |rows| {
        for ([_]*Rank{ &t.whole, &pair.ranks[0], &pair.ranks[1] }) |r| try r.clear();
        try Rank.empty(&t.whole.others[0]);
        // The prompt, then two tokens on the state it left.
        for ([_]usize{ rows, 1, 1 }, [_]usize{ 0, rows, rows + 1 }) |n, from| {
            const ids = idsOf(buf[0..n], from);
            defer _ = mlx.mlx_array_free(ids);
            const want = try t.whole.step(ids);
            defer _ = mlx.mlx_array_free(want);
            t.parted = true;
            const parted = try t.whole.stepOn(&t.whole.others[0], ids);
            defer _ = mlx.mlx_array_free(parted);
            t.parted = false;
            const got = try pair.step(ids);
            defer _ = mlx.mlx_array_free(got);
            try testing.expectEqualSlices(c_int, &.{ 1, @intCast(n), fixture.vocab }, mlx.getShape(got));
            // One row says little alone: the one-row calls are judged together.
            var prompt: [2]Distance = @splat(.{});
            const ds = if (n == 1) &single else &prompt;
            for (ds, [_]A{ got, parted }) |*d, x| d.add(try words(x), try words(want));
            if (n > 1) try prompt[0].expectNear(prompt[1], n);
        }
    }
    try single[0].expectNear(single[1], 1);
}

test "glm53_tp: a call asked for its last row's logits alone gives the words that row has among all" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const m: *const root.Model = @ptrCast(@alignCast(t.whole.trunk.model));
    var buf: [500]i32 = undefined;
    for ([_]usize{ 1, 31, 32, 33, 500 }) |rows| {
        try t.whole.clear();
        const ids = idsOf(buf[0..rows], 0);
        defer _ = mlx.mlx_array_free(ids);
        const h = try t.whole.trunk.forward(&t.whole.cache, ids, .{});
        defer _ = mlx.mlx_array_free(h);
        var got: [2]A = undefined;
        for (&got, [_]bool{ false, true }) |*x, last| {
            x.* = try logitsOf(&m.rank, h, last);
            try mlx.check(mlx.mlx_array_eval(x.*));
        }
        defer for (got) |x| {
            _ = mlx.mlx_array_free(x);
        };
        const all = try words(got[0]);
        try testing.expectEqualSlices(u16, all[all.len - fixture.vocab ..], try words(got[1]));
    }
}

// Runs without a GPU too: the pack, both ranks' loads and the products behind the trunk need none.
test "glm53_tp: every row of a round and of a longer prompt gets the logits of its own product" {
    if (mlx.virtualGpu()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const m: *const root.Model = @ptrCast(@alignCast(t.whole.trunk.model));
    var g = kit.mlx_ops.Graph.init(testing.allocator, t.s);
    defer g.deinit();
    const key = try g.call(mlx.mlx_random_key, .{3});
    for ([_]c_int{ 17, 64, 65, 256, 257, 700 }) |rows| {
        const shape = [_]c_int{ 1, rows, fixture.hidden };
        const h = try g.call(mlx.mlx_random_normal, .{ &shape, shape.len, .bfloat16, 0, 1, key });
        const got = try g.astype(try g.adopt(try logitsOf(&m.rank, h, false)), .float32);
        const want = try g.astype(try g.reshape(try g.adopt(try m.rank.trunk.lmHead(h)), &.{ rows, fixture.vocab }), .float32);
        try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
        // Another order of adding moves the last bits, a row in another's place far more.
        const most = try g.max(try g.reshape(try g.abs(try g.sub(got, want)), &.{-1}), 0, false);
        try mlx.check(mlx.mlx_array_eval(most));
        try testing.expect((mlx.mlx_array_data_float32(most) orelse return error.NoData)[0] < 0.05);
    }
}

test "glm53_tp: a turn that resumes a kept prompt on both ranks answers with the words of one read in full" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 2100);
    const read = struct {
        fn of(p: *Pair, space: []i32, n: usize, from: usize) !A {
            const ids = idsOf(space[0..n], from);
            defer _ = mlx.mlx_array_free(ids);
            return p.step(ids);
        }
    }.of;
    // Each stops inside a pool of the sparse attention's index, before and after the layer turns sparse.
    for ([_]usize{ 21, 2069 }) |kept| for ([_]usize{ 1, 7, 40 }) |rest| {
        // The first turn, held as the host holds it: the recurrent states where the kept rows end, the KV rows once the
        // turn is over and longer.
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try read(pair, buf, kept, 0));
        var held: [2]driver.Cache.Snapshot = undefined;
        for (&held, &pair.ranks) |*h, *r| h.* = try r.cache.snapshot();
        defer for (&held) |*h| h.deinit();
        for ([_]usize{ 31, 1, 1 }, [_]usize{ kept, kept + 31, kept + 32 }) |n, from| _ = mlx.mlx_array_free(try read(pair, buf, n, from));
        for (&held, &pair.ranks) |*h, *r| {
            h.kv.deinit();
            h.kv = try r.cache.kv.snapshot();
        }
        // The next turn goes on from there with other tokens.
        const other = 5000;
        for (&held, &pair.ranks) |*h, *r| {
            try r.clear();
            try r.cache.restore(h);
            try r.cache.kv.truncate(kept, t.s);
        }
        const got = try read(pair, buf, rest, other);
        defer _ = mlx.mlx_array_free(got);
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try read(pair, buf, kept, 0));
        const want = try read(pair, buf, rest, other);
        defer _ = mlx.mlx_array_free(want);
        try testing.expectEqualSlices(u16, try words(want), try words(got));
    };
}

test "glm53_tp: a prompt read past the state the next turn starts from leaves both ranks the one its rows leave on their own" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 4200);
    var apart: [2]Distance = @splat(.{});
    // Behind a few rows, inside one span, where the index turns sparse, inside the second of two spans and behind a kept
    // turn.
    for ([_][2]usize{ .{ 0, 5 }, .{ 0, 21 }, .{ 0, 2069 }, .{ 0, 4100 }, .{ 20, 87 } }) |turn| {
        const kept, const at = turn;
        const read = struct {
            fn of(p: *Pair, space: []i32, from: usize, end: usize) !void {
                if (from == end) return;
                const ids = idsOf(space[0 .. end - from], from);
                defer _ = mlx.mlx_array_free(ids);
                _ = mlx.mlx_array_free(try p.step(ids));
            }
        }.of;
        for (&pair.ranks) |*r| try r.clear();
        try read(pair, buf, 0, kept);
        const ids = idsOf(buf[0 .. at + 31 - kept], kept);
        defer _ = mlx.mlx_array_free(ids);
        (try pair.do(.{ .pass = .{ ids, at } })).deinit();
        for (&pair.ranks) |*r| {
            try r.resumeAt(at);
            std.mem.swap(driver.Cache, &r.cache, &r.others[0]);
        }
        // The same rows in calls that end there, and in others.
        for ([_]usize{ kept, kept + (at - kept) / 2 }, 1..) |cut, k| {
            for (&pair.ranks) |*r| try r.clear();
            try read(pair, buf, 0, kept);
            try read(pair, buf, kept, cut);
            try read(pair, buf, cut, at);
            for (&pair.ranks) |*r| std.mem.swap(driver.Cache, &r.cache, &r.others[k]);
        }
        for (&pair.ranks) |*r| {
            try addState(&apart[0], &r.others[0], &r.others[1], t.s);
            try addState(&apart[1], &r.others[2], &r.others[1], t.s);
            if (at < 48) try (try Pairs.of(&r.others[0])).expectNear(&(try Pairs.of(&r.others[1])));
        }
    }
    try apart[0].expectNear(apart[1], 5);
}

/// `ids` as one call.
fn call(ids: []const u32) A {
    return mlx.mlx_array_new_data(ids.ptr, &[_]c_int{ 1, @intCast(ids.len) }, 2, .int32);
}

/// The likeliest token of the last row.
fn best(logits: []const u16) u32 {
    const row = logits[logits.len - fixture.vocab ..];
    var at: usize = 0;
    for (row, 0..) |v, i| if (plan.bf16ToF32(v) > plan.bf16ToF32(row[at])) {
        at = i;
    };
    return @intCast(at);
}

/// A prompt and the plain greedy decode after it: every token and the words of the row that said it.
const Plain = struct {
    const length = 40;
    tokens: [length + 1]u32,
    rows: [length + 1][fixture.vocab]u16,

    fn read(p: *Pair, prompt: A) !Plain {
        var o: Plain = undefined;
        for (&o.tokens, &o.rows, 0..) |*token, *row, i| {
            const one = if (i > 0) call(o.tokens[i - 1 .. i]) else prompt;
            defer if (i > 0) {
                _ = mlx.mlx_array_free(one);
            };
            const y = try p.step(one);
            defer _ = mlx.mlx_array_free(y);
            const all = try words(y);
            row.* = all[all.len - fixture.vocab ..][0..fixture.vocab].*;
            token.* = best(all);
        }
        return o;
    }
};

test "glm53_tp: draft rounds of every width commit the tokens and leave the words of plain decode" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const buf = try t.arena.allocator().alloc(i32, 1020);
    // The second crosses from the attention that reads every row to the indexed one inside its rounds.
    for ([_]usize{ 30, 1020 }) |rows| {
        for (&pair.ranks) |*r| try r.clear();
        const prompt = idsOf(buf[0..rows], 0);
        defer _ = mlx.mlx_array_free(prompt);
        const plain = try Plain.read(pair, prompt);
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try pair.step(prompt));
        // How many ids the host copied and how many of them are right; none copied: the layer guesses.
        var at: usize = 0;
        for ([_][2]usize{ .{ 3, 3 }, .{ 0, 0 }, .{ 15, 9 }, .{ 1, 0 }, .{ 7, 7 }, .{ 0, 0 }, .{ 2, 1 } }, 0..) |round, i_round| {
            var copy: [15]u32 = undefined;
            for (copy[0..round[0]], 0..) |*id, i| id.* = if (i < round[1]) plain.tokens[at + 1 + i] else (plain.tokens[at + 1 + i] + 1) % fixture.vocab;
            const said = try pair.do(.{ .draft = .{ .t1 = plain.tokens[at], .cap = if (round[0] > 0) @intCast(round[0]) else 3, .copy = copy[0..round[0]] } });
            if (round[0] > 0) try testing.expectEqual(round[1], said.round.accepted);
            try testing.expectEqualSlices(u32, plain.tokens[at..][0..said.round.n], said.round.tokens[0..said.round.n]);
            at += said.round.n;
            try testing.expectEqual(plain.tokens[at], said.round.next_token);
            // The host's next step may be a round or a plain one.
            if (i_round % 2 == 0) continue;
            const one = call(plain.tokens[at .. at + 1]);
            defer _ = mlx.mlx_array_free(one);
            const y = try pair.step(one);
            defer _ = mlx.mlx_array_free(y);
            at += 1;
            try testing.expectEqualSlices(u16, &plain.rows[at], try words(y));
        }
    }
}

test "glm53_tp: both ranks verify the guesses that are worth their cost, and fewer where none is kept" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    var buf: [30]i32 = undefined;
    const prompt = idsOf(&buf, 0);
    defer _ = mlx.mlx_array_free(prompt);
    const plain = try Plain.read(pair, prompt);
    // The costs of a round, the most guesses the host takes, and the rows of each round, whatever the guesses' leads.
    // The last costs are worth one guess until some were refused, so its rounds go on until one makes none.
    for ([_]struct { [4]f32, u32, ?u32 }{
        .{ .{ 1, 0.9, 0.8, 0.7 }, 3, 4 },
        .{ .{ 1, 0.9, 0.8, 0.7 }, 1, 2 },
        .{ .{ 1, 9, 9, 9 }, 3, 1 },
        .{ .{ 1, 1.3, 9, 9 }, 3, null },
    }) |c| {
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try pair.step(prompt));
        var at: usize = 0;
        for (0..9) |i| {
            const said = try pair.do(.{ .draft = .{ .t1 = plain.tokens[at], .cap = c[1], .ms = &c[0] } });
            if (c[2] orelse if (i == 0) @as(u32, 2) else null) |rows| try testing.expectEqual(rows, said.round.rows);
            try testing.expectEqualSlices(u32, plain.tokens[at..][0..said.round.n], said.round.tokens[0..said.round.n]);
            at += said.round.n;
            try testing.expectEqual(plain.tokens[at], said.round.next_token);
            if (c[2] == null and said.round.rows == 1) break;
        } else if (c[2] == null) return error.RefusedGuessesStillMade;
        const one = call(plain.tokens[at .. at + 1]);
        defer _ = mlx.mlx_array_free(one);
        const y = try pair.step(one);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqualSlices(u16, &plain.rows[at + 1], try words(y));
    }
}

test "glm53_tp: a verified block gives each row's plain logits, and keeps what the host accepts" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    var buf: [21]i32 = undefined;
    const prompt = idsOf(&buf, 0);
    defer _ = mlx.mlx_array_free(prompt);
    const plain = try Plain.read(pair, prompt);
    for ([_]u32{ 0, 2, 5 }) |keep| {
        for (&pair.ranks) |*r| try r.clear();
        _ = mlx.mlx_array_free(try pair.step(prompt));
        const said = try pair.do(.{ .draft = .{ .t1 = plain.tokens[0], .cap = 5, .copy = plain.tokens[1..6], .keep = keep } });
        defer said.deinit();
        const got = (mlx.mlx_array_data_float32(said.logits) orelse return error.NoData)[0 .. 6 * fixture.vocab];
        for (got, 0..) |v, i| try testing.expectEqual(plan.bf16ToF32(plain.rows[1 + i / fixture.vocab][i % fixture.vocab]), v);
        const one = call(plain.tokens[keep + 1 .. keep + 2]);
        defer _ = mlx.mlx_array_free(one);
        const y = try pair.step(one);
        defer _ = mlx.mlx_array_free(y);
        try testing.expectEqualSlices(u16, &plain.rows[keep + 2], try words(y));
    }
    // Guesses the layer drew come with the law they were drawn from.
    const drawn = try pair.do(.{ .draft = .{ .t1 = 3, .cap = 3, .keep = 0, .temperature = 1 } });
    defer drawn.deinit();
    try testing.expectEqualSlices(c_int, &.{ 3, fixture.vocab }, mlx.getShape(drawn.law));
    const law = (mlx.mlx_array_data_float32(drawn.law) orelse return error.NoData)[0 .. 3 * fixture.vocab];
    for (0..3) |i| {
        var total: f64 = 0;
        for (law[i * fixture.vocab ..][0..fixture.vocab]) |v| total += v;
        try testing.expectApproxEqAbs(1, total, 1e-3);
    }
}

test "glm53_tp: the draft layer has read the same pairs after rounds, plain steps and a resumed prompt as after one prompt" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    var ids: [48]i32 = undefined;
    _ = mlx.mlx_array_free(idsOf(&ids, 0));
    const text: [48]u32 = @bitCast(ids);
    const read = struct {
        fn of(p: *Pair, part: []const u32) !void {
            const x = call(part);
            defer _ = mlx.mlx_array_free(x);
            _ = mlx.mlx_array_free(try p.step(x));
        }
    }.of;
    try read(pair, text[0..40]);
    const want = try Pairs.of(&pair.ranks[0].cache);

    for (&pair.ranks) |*r| try r.clear();
    try read(pair, text[0..20]);
    var held: [2]driver.Cache.Snapshot = undefined;
    for (&held, &pair.ranks) |*h, *r| h.* = try r.cache.snapshot();
    defer for (&held) |*h| h.deinit();
    try read(pair, text[30..48]);
    for (&held, &pair.ranks) |*h, *r| try r.cache.restore(h);
    // A copy kept in part, guesses all turned down, a plain step and a short prompt.
    (try pair.do(.{ .draft = .{ .t1 = text[20], .cap = 5, .copy = text[21..26], .keep = 3 } })).deinit();
    (try pair.do(.{ .draft = .{ .t1 = text[24], .cap = 3, .keep = 0 } })).deinit();
    try read(pair, text[25..26]);
    try read(pair, text[26..40]);
    for (&pair.ranks) |*r| try (try Pairs.of(&r.cache)).expectNear(&want);

    // Greedy rounds one after the other, each begun from the guess the last one made.
    for (&pair.ranks) |*r| try r.clear();
    const prompt = call(text[0..20]);
    defer _ = mlx.mlx_array_free(prompt);
    const plain = try Plain.read(pair, prompt);
    var said: [60]u32 = text[0..20].* ++ plain.tokens[0..40].*;
    for (&pair.ranks) |*r| try r.clear();
    try read(pair, said[0..20]);
    const model: *root.Model = @ptrCast(@alignCast(pair.ranks[0].trunk.model));
    var at: usize = 20;
    for ([_]usize{ 5, 0, 9, 0, 1 }, 0..) |right, i| {
        try testing.expectEqual(i > 0, model.ahead != null);
        if (model.ahead) |a| try testing.expect(a.next.at == at and a.next.token == said[at]);
        // One copied id past the right ones is wrong.
        var copy: [10]u32 = said[at + 1 ..][0..10].*;
        copy[right] = (copy[right] + 1) % fixture.vocab;
        at += (try pair.do(.{ .draft = .{ .t1 = said[at], .cap = @intCast(if (right > 0) right + 1 else 3), .copy = copy[0..if (right > 0) right + 1 else 0] } })).round.n;
    }
    const id = model.ahead.?.id;
    try mlx.check(mlx.mlx_array_eval(id));
    const guessed: u32 = @intCast((mlx.mlx_array_data_int32(id) orelse return error.NoData)[0]);
    var got: [2]Pairs = undefined;
    for (&got, &pair.ranks) |*x, *r| x.* = try Pairs.of(&r.cache);
    // The same guess, made anew.
    const anew = try pair.do(.{ .draft = .{ .t1 = said[at], .cap = 3, .keep = 0 } });
    defer anew.deinit();
    try testing.expectEqual(guessed, anew.round.tokens[1]);
    for (&pair.ranks) |*r| try r.clear();
    try read(pair, said[0..at]);
    const once = try Pairs.of(&pair.ranks[0].cache);
    for (&got) |*x| try x.expectNear(&once);
}

/// The rows `[S, V]` of a round of every slot hold the plain words of each: at most `alike[k]` of slot k's rows are its
/// next plain tokens. Moves `at` behind what each kept.
fn expectPlain(said: *const Said, plain: []const Plain, at: []usize, alike: []const usize) !void {
    const got = (mlx.mlx_array_data_float32(said.logits) orelse return error.NoData)[0..mlx.mlx_array_size(said.logits)];
    var from: usize = 0;
    for (plain, at, said.rounds[0..plain.len], alike) |*p, *first, *round, same| {
        for (0..@min(same, round.rows)) |i| for (p.rows[first.* + 1 + i], got[(from + i) * fixture.vocab ..][0..fixture.vocab]) |want, v| try testing.expectEqual(plan.bf16ToF32(want), v);
        from += round.rows;
        first.* += 1 + round.accepted;
    }
    try testing.expectEqual(from * fixture.vocab, got.len);
}

test "glm53_tp: slots past one launch's are read after the others and say the same" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    var tokens: [1 + neighbours]u32 = undefined;
    for (&tokens, 0..) |*id, i| id.* = @intCast(3 + i % neighbours);
    const y = (try t.pair.do(.{ .together = &tokens })).logits;
    defer _ = mlx.mlx_array_free(y);
    const all = try words(y);
    const vocab = all.len / tokens.len;
    try testing.expectEqualSlices(u16, all[0..vocab], all[neighbours * vocab ..]);
}

/// The sums and the gather of one forward of the trunk with its logits.
const one_forward = 2 * fixture.layers + 1;

test "glm53_tp: several slots read together, a token or a draft round each, give the words each has alone, and leave what the draft layer reads" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const a = t.arena.allocator();
    // The second slot goes from the attention that reads every row to the indexed one beside slots that do not.
    var prompts: [3]A = undefined;
    for (&prompts, [_]usize{ 30, 1020, 5 }, [_]usize{ 0, 0, 77 }) |*p, rows, from| p.* = idsOf(try a.alloc(i32, rows), from);
    defer for (prompts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const plain = try a.alloc(Plain, prompts.len);
    for (plain, prompts) |*p, prompt| {
        for (&pair.ranks) |*r| try r.clear();
        p.* = try Plain.read(pair, prompt);
    }
    // What the layer guesses for the last slot alone.
    for (&pair.ranks) |*r| try r.clear();
    _ = mlx.mlx_array_free(try pair.step(prompts[2]));
    const alone_guess = try pair.do(.{ .draft = .{ .t1 = plain[2].tokens[0], .cap = 3, .keep = 0 } });
    defer alone_guess.deinit();
    for (&pair.ranks) |*r| try r.clear();
    _ = mlx.mlx_array_free(try pair.step(prompts[0]));
    for (prompts[1..], 0..) |prompt, i| (try pair.do(.{ .join = .{ i, prompt } })).deinit();
    // The tokens each slot has committed.
    var at: [3]usize = @splat(0);
    {
        // A copy, guesses drawn from the layer's law and its likeliest ones.
        const said = try pair.do(.{ .group = &.{
            .{ .t1 = plain[0].tokens[0], .cap = 3, .copy = plain[0].tokens[1..4], .keep = 3 },
            .{ .slot = 1, .t1 = plain[1].tokens[0], .cap = 3, .keep = 0, .temperature = 1 },
            .{ .slot = 2, .t1 = plain[2].tokens[0], .cap = 3, .keep = 0 },
        } });
        defer said.deinit();
        try expectPlain(&said, plain, &at, &.{ 4, 1, 1 });
        try testing.expect(said.rounds[1].rows > 1);
        try testing.expectEqualSlices(c_int, &.{ @intCast(said.rounds[1].rows - 1), fixture.vocab }, mlx.getShape(said.law));
        try testing.expectEqualSlices(u32, alone_guess.round.tokens[0..4], said.rounds[2].tokens[0..4]);
    }
    for (0..12) |i| {
        if (i == 6) {
            // Blocks of three lengths, in one forward. One of the second slot's copies is right.
            const copy = [_]u32{ plain[1].tokens[at[1] + 1], (plain[1].tokens[at[1] + 2] + 1) % fixture.vocab };
            const before = pair.meetings;
            const said = try pair.do(.{ .group = &.{
                .{ .t1 = plain[0].tokens[at[0]], .cap = 5, .copy = plain[0].tokens[at[0] + 1 ..][0..5], .keep = 5 },
                .{ .slot = 1, .t1 = plain[1].tokens[at[1]], .cap = 2, .copy = &copy, .keep = 1 },
                .{ .slot = 2, .t1 = plain[2].tokens[at[2]], .cap = 0, .keep = 0 },
            } });
            defer said.deinit();
            try testing.expectEqual(one_forward, pair.meetings - before);
            try expectPlain(&said, plain, &at, &.{ 6, 2, 1 });
            try testing.expect(said.rounds[0].rows > said.rounds[1].rows and said.rounds[1].rows > 1);
        }
        const said = try pair.do(.{ .together = &.{ plain[0].tokens[at[0]], plain[1].tokens[at[1]], plain[2].tokens[at[2]] } });
        defer said.deinit();
        const got = try words(said.logits);
        for (plain, &at, 0..) |*p, *x, slot| {
            x.* += 1;
            try testing.expectEqualSlices(u16, &p.rows[x.*], got[slot * fixture.vocab ..][0..fixture.vocab]);
        }
    }
    // Alone again, the slot drafts from there.
    const round = (try pair.do(.{ .draft = .{ .t1 = plain[0].tokens[at[0]], .cap = 3, .copy = plain[0].tokens[at[0] + 1 ..][0..3] } })).round;
    try testing.expectEqual(3, round.accepted);
    const own = [2]Pairs{ try .of(&pair.ranks[0].cache), try .of(&pair.ranks[1].cache) };
    const beside = [2]Pairs{ try .of(&pair.ranks[0].others[1]), try .of(&pair.ranks[1].others[1]) };
    for ([_]*const [2]Pairs{ &own, &beside }, [_]usize{ 0, 2 }, [_]usize{ at[0] + 4, at[2] }) |got, slot, said| {
        const rows = mlx.mlx_array_size(prompts[slot]);
        const text = try a.alloc(u32, rows + said);
        for (text[0..rows], (mlx.mlx_array_data_int32(prompts[slot]) orelse return error.NoData)[0..rows]) |*x, id| x.* = @intCast(id);
        @memcpy(text[rows..], plain[slot].tokens[0..said]);
        for (&pair.ranks) |*r| try r.clear();
        const once = call(text);
        defer _ = mlx.mlx_array_free(once);
        _ = mlx.mlx_array_free(try pair.step(once));
        const want: Pairs = try .of(&pair.ranks[0].cache);
        for (got) |*x| try x.expectNear(&want);
    }
}

/// A request of a full group: its prompt, and what it is asked in every round, with ids of no meaning.
const Guest = struct {
    prompt: []i32,
    /// The ids the host copied, more for some requests than for others.
    copies: usize,

    fn of(a: std.mem.Allocator, i: usize) !Guest {
        const prompt = try a.alloc(i32, if (i == 1) 1020 else 20 + 3 * i);
        _ = mlx.mlx_array_free(idsOf(prompt, 91 * i));
        return .{ .prompt = prompt, .copies = if (i % 4 == 0) 15 else i % 4 };
    }

    /// The `n`th id of round `turn`, the committed one first.
    fn token(i: usize, turn: usize, n: usize) u32 {
        return @intCast((i * 53 + turn * 101 + n * 29 + 5) % fixture.vocab);
    }
};

fn bf16(a: std.mem.Allocator, x: A, s: mlx.mlx_stream) ![]const u16 {
    var g = kit.mlx_ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const y = try g.astype(x, .bfloat16);
    try mlx.check(mlx.mlx_array_eval(y));
    return a.dupe(u16, try words(y));
}

test "glm53_tp: sixteen requests read their blocks in one forward, each row as near to its own words as a prompt's is, and keep no more memory for it" {
    try blocksOf(16);
}

test "glm53_tp: thirty-two requests read their blocks in one forward as sixteen do" {
    try blocksOf(32);
}

fn blocksOf(comptime size: usize) !void {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const a = t.arena.allocator();
    const turns = 3;
    var guests: [size]Guest = undefined;
    for (&guests, 0..) |*x, i| {
        x.* = try .of(a, i);
        const prompt = call(@ptrCast(x.prompt));
        defer _ = mlx.mlx_array_free(prompt);
        (if (i == 0) try pair.do(.{ .read = prompt }) else try pair.do(.{ .join = .{ i - 1, prompt } })).deinit();
    }
    var rounds: [turns][size]abi.Round = undefined;
    var got: [turns][]const u16 = undefined;
    var held: [turns]usize = undefined;
    for (&rounds, &got, &held, 0..) |*said_rounds, *said_words, *bytes, turn| {
        var asks: [size]Ask = undefined;
        for (&asks, &guests, 0..) |*ask, *x, i| {
            const copy = try a.alloc(u32, x.copies);
            for (copy, 1..) |*id, n| id.* = Guest.token(i, turn, n);
            // The last round reads a token each.
            const cap: u32 = if (turn + 1 < turns) @intCast(x.copies) else 0;
            ask.* = .{ .slot = i, .t1 = Guest.token(i, turn, 0), .cap = cap, .copy = copy, .keep = @intCast((i + turn) % 4) };
        }
        const before = pair.meetings;
        const said = try pair.do(.{ .group = &asks });
        defer said.deinit();
        try testing.expectEqual(one_forward, pair.meetings - before);
        said_rounds.* = said.rounds[0..size].*;
        said_words.* = try bf16(a, said.logits, t.s);
        bytes.* = kit.testing.parity.mlxSettledActiveBytes(t.s);
        var rows: u32 = 0;
        for (said_rounds) |x| rows += x.rows;
        // The first one is wider than the rows MLX's kernel for few rows takes.
        try testing.expect(if (turn == 0) rows > 64 else if (turn == 1) rows > size else rows == size);
    }
    // A verified row's states are 64 KB a KDA layer and rank.
    try testing.expect(held[0] -| held[2] < 4 << 20);

    var apart: [2]Distance = @splat(.{});
    var from: [turns]usize = @splat(0);
    for (&guests, 0..) |*x, i| {
        var text: std.ArrayList(u32) = .empty;
        try text.appendSlice(a, @ptrCast(x.prompt));
        for (&pair.ranks) |*r| try r.clear();
        const prompt = call(text.items);
        defer _ = mlx.mlx_array_free(prompt);
        _ = mlx.mlx_array_free(try pair.step(prompt));
        for (&rounds, &got, &from, 0..) |*said_rounds, said_words, *first, turn| {
            const round = &said_rounds[i];
            const block = round.tokens[0..round.n];
            for (block, 0..) |id, n| try testing.expectEqual(Guest.token(i, turn, n), id);
            const said = try pair.do(.{ .draft = .{ .t1 = block[0], .cap = round.n - 1, .copy = block[1..], .keep = round.accepted } });
            defer said.deinit();
            const want = try bf16(a, said.logits, t.s);
            apart[0].add(said_words[first.*..][0..want.len], want);
            first.* += want.len;
            // The same rows as the end of a prompt.
            try Rank.empty(&t.whole.others[0]);
            const whole = call(try std.mem.concat(a, u32, &.{ text.items, block }));
            defer _ = mlx.mlx_array_free(whole);
            for (&pair.ranks) |*r| try Rank.empty(&r.others[0]);
            const read = try pair.do(.{ .join = .{ 0, whole } });
            defer read.deinit();
            const all = try words(read.logits);
            apart[1].add(all[all.len - want.len ..], want);
            try text.appendSlice(a, block[0 .. 1 + round.accepted]);
        }
    }
    try apart[0].expectNear(apart[1], got[0].len / fixture.vocab);
}

/// Adds how far the trunk's state in `got` lies from the one in `want`, after the same tokens, an array at a time.
fn addState(d: *Distance, got: *const driver.Cache, want: *const driver.Cache, s: mlx.mlx_stream) !void {
    try testing.expectEqual(want.pos, got.pos);
    var g = kit.mlx_ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    for (got.entries, want.entries, got.kv.entries, want.kv.entries, 0..) |x, y, kv_x, kv_y, li| {
        const sparse = li % 4 == 3;
        // A sparse attention layer's other entry is the draft layer's (`Pairs`).
        const pairs = if (sparse) [_][2]A{ .{ x.conv_state, y.conv_state }, .{ kv_x.keys, kv_y.keys }, .{ kv_x.values, kv_y.values } } else [_][2]A{ .{ x.conv_state, y.conv_state }, .{ x.ssm_state, y.ssm_state }, .{ .{}, .{} } };
        for (pairs, 0..) |both, k| {
            if (both[0].ctx == null) continue;
            var f: [2]A = undefined;
            for (&f, both) |*o, v| o.* = try g.astype(if (sparse and k > 0) try g.sliceAxis(v, 2, 0, @intCast(got.pos)) else v, .float32);
            try testing.expectEqualSlices(c_int, mlx.getShape(f[1]), mlx.getShape(f[0]));
            const e = try g.sub(f[0], f[1]);
            var sums: [2]f64 = undefined;
            for (&sums, [_]A{ e, f[1] }) |*sum, v| {
                const flat = try g.reshape(v, &.{-1});
                const y2 = try g.sum(try g.mul(flat, flat), 0, false);
                try mlx.check(mlx.mlx_array_eval(y2));
                sum.* = (mlx.mlx_array_data_float32(y2) orelse return error.NoData)[0];
            }
            d.row = @max(d.row, sums[0] / sums[1]);
            d.off += sums[0];
            d.size += sums[1];
        }
    }
}

test "glm53_tp: a reply that moves between rounds of few rows and of many has the state its tokens leave on one path" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const a = t.arena.allocator();
    var guests: [4]Guest = undefined;
    for (&guests, 0..) |*x, i| {
        x.* = try .of(a, i);
        const prompt = call(@ptrCast(x.prompt));
        defer _ = mlx.mlx_array_free(prompt);
        (try pair.do(.{ .join = .{ i, prompt } })).deinit();
    }
    var rounds: [5][2]abi.Round = undefined;
    for (&rounds, 0..) |*said_rounds, turn| {
        // The last two requests take part in every other round.
        const n: usize = if (turn % 2 == 0) 4 else 2;
        var asks: [4]Ask = undefined;
        for (asks[0..n], 0..) |*ask, i| {
            const copy = try a.alloc(u32, 7);
            for (copy, 1..) |*id, k| id.* = Guest.token(i, turn, k);
            ask.* = .{ .slot = 1 + i, .t1 = Guest.token(i, turn, 0), .cap = 7, .copy = copy, .keep = @intCast(6 + turn % 2) };
        }
        const said = try pair.do(.{ .group = asks[0..n] });
        defer said.deinit();
        var rows: u32 = 0;
        for (said.rounds[0..n]) |x| rows += x.rows;
        try testing.expectEqual(n == 4, rows > few_rows);
        said_rounds.* = said.rounds[0..2].*;
    }
    var apart: [2]Distance = @splat(.{});
    for (0..2) |i| {
        var text: std.ArrayList(u32) = .empty;
        try text.appendSlice(a, @ptrCast(guests[i].prompt));
        for (&pair.ranks) |*r| try r.clear();
        const prompt = call(text.items);
        defer _ = mlx.mlx_array_free(prompt);
        _ = mlx.mlx_array_free(try pair.step(prompt));
        for (&rounds) |*said_rounds| {
            const round = &said_rounds[i];
            const block = round.tokens[0..round.n];
            (try pair.do(.{ .draft = .{ .t1 = block[0], .cap = round.n - 1, .copy = block[1..], .keep = round.accepted } })).deinit();
            try text.appendSlice(a, block[0 .. 1 + round.accepted]);
        }
        // The same tokens as one prompt.
        const whole = call(text.items);
        defer _ = mlx.mlx_array_free(whole);
        (try pair.do(.{ .join = .{ 8, whole } })).deinit();
        for (&pair.ranks) |*r| {
            try addState(&apart[0], &r.others[i], &r.cache, t.s);
            try addState(&apart[1], &r.others[8], &r.cache, t.s);
            if (i == 0) {
                const want: Pairs = try .of(&r.cache);
                const got: Pairs = try .of(&r.others[i]);
                try got.expectNear(&want);
            }
        }
    }
    try apart[0].expectNear(apart[1], rounds.len);
}

test "glm53_tp: requests that draft together say what each says alone, while others end, join, have their prompt read or are lost with their round" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    const a = t.arena.allocator();
    var prompts: [6]A = undefined;
    for (&prompts, [_]usize{ 30, 1010, 5, 18, 47, 26 }, 0..) |*p, rows, i| p.* = idsOf(try a.alloc(i32, rows), 77 * i);
    defer for (prompts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const plain = try a.alloc(Plain, prompts.len);
    // The last one's prompt comes in two passes.
    const first_pass = idsOf(try a.alloc(i32, 600), 13);
    defer _ = mlx.mlx_array_free(first_pass);
    for (plain, prompts, 0..) |*p, prompt, i| {
        for (&pair.ranks) |*r| try r.clear();
        if (i == 5) _ = mlx.mlx_array_free(try pair.step(first_pass));
        p.* = try Plain.read(pair, prompt);
    }
    for (&pair.ranks) |*r| try r.clear();
    _ = mlx.mlx_array_free(try pair.step(prompts[0]));
    for (prompts[1..5], 0..) |prompt, i| (try pair.do(.{ .join = .{ i, prompt } })).deinit();
    // Which text each slot says, and how much of it; a slot without one is out of the group.
    var text = [_]?usize{ 0, 1, 2, 3, 4 };
    var at: [5]usize = @splat(0);
    for (0..9) |turn| {
        var asks: [5]Ask = undefined;
        var n: usize = 0;
        for (text, at, 0..) |which, said, slot| if (which) |k| {
            const tokens = plain[k].tokens[said..];
            asks[n] = .{ .slot = slot, .t1 = tokens[0], .cap = 3 };
            // Every third block is the host's copy, whose last id is wrong.
            if ((turn + slot) % 3 == 0) asks[n].copy = try a.dupe(u32, &.{ tokens[1], tokens[2], (tokens[3] + 1) % fixture.vocab });
            n += 1;
        };
        if (turn == 3) {
            // The last two were a round of their own, which nobody finishes. Their requests are gone.
            n = 3;
            std.mem.swap(Ask, &asks[2], &asks[3]);
            (try pair.do(.{ .leave = asks[n..5] })).deinit();
            for (&pair.ranks) |*r| for (asks[n..5]) |*ask| r.release(ask.slot);
            text[2] = null;
            text[4] = null;
        }
        const said = try pair.do(.{ .group = asks[0..n] });
        defer said.deinit();
        for (asks[0..n], said.rounds[0..n]) |*ask, *round| {
            const p = &plain[text[ask.slot].?];
            const kept = 1 + round.accepted;
            try testing.expectEqualSlices(u32, p.tokens[at[ask.slot]..][0..kept], round.tokens[0..kept]);
            at[ask.slot] += kept;
            try testing.expectEqual(p.tokens[at[ask.slot]], round.next_token);
        }
        if (turn == 3) (try pair.do(.{ .join = .{ 1, first_pass } })).deinit();
        if (turn == 4) {
            (try pair.do(.{ .more = .{ 1, prompts[5] } })).deinit();
            text[2] = 5;
            at[2] = 0;
        }
        if (turn == 6) text[3] = null;
    }
}

test "glm53_tp: a group reads fewer guesses for the request whose guesses do not stay, whatever each rank's clock says" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    pair.ranks[0].clock = &.{ 20, 25, 30, 34 };
    pair.ranks[1].clock = &.{ 20, 200, 400, 800 };
    var buf: [21]i32 = undefined;
    for (0..4) |i| {
        const prompt = idsOf(&buf, 31 * i);
        defer _ = mlx.mlx_array_free(prompt);
        (if (i == 0) try pair.do(.{ .read = prompt }) else try pair.do(.{ .join = .{ i - 1, prompt } })).deinit();
    }
    var rows: [4]u32 = undefined;
    var asks: [4]Ask = undefined;
    for (0..12) |turn| {
        for (&asks, 0..) |*ask, i| ask.* = .{ .slot = i, .t1 = @intCast(3 + i + turn), .cap = 3, .keep = if (i == 1) 0 else 3 };
        const said = try pair.do(.{ .group = &asks });
        defer said.deinit();
        for (&rows, said.rounds[0..4]) |*n, *round| n.* = round.rows;
        if (turn == 0) try testing.expectEqual([4]u32{ 4, 4, 4, 4 }, rows);
    }
    try testing.expectEqual([4]u32{ 4, 1, 4, 4 }, rows);
    // That one ends, and its id names another request, whose third guess is not worth a row beside those that keep all.
    for (&pair.ranks) |*r| r.release(1);
    const said = try pair.do(.{ .group = &asks });
    defer said.deinit();
    try testing.expectEqual(3, said.rounds[1].rows);
    asks[3].slot = 0;
    try testing.expectError(error.DraftFailed, pair.do(.{ .group = &asks }));
}

test "glm53_tp: a group weighs a sampled request's first guesses alike, whether or not a copy was read before" {
    if (skipsHere()) return error.SkipZigTest;
    var t: Setup = undefined;
    try t.open();
    defer t.close();
    const pair = &t.pair;
    var buf: [21]i32 = undefined;
    var rows: [3]u32 = @splat(0);
    for (&rows, [_]struct { bool, f32 }{ .{ false, 0.8 }, .{ true, 0.8 }, .{ true, 0 } }) |*sum, x| {
        var asks: [3]Ask = undefined;
        for (&asks, 0..) |*ask, i| {
            const prompt = idsOf(&buf, 31 * i);
            defer _ = mlx.mlx_array_free(prompt);
            (try pair.do(.{ .join = .{ i, prompt } })).deinit();
            ask.* = .{ .slot = 1 + i, .t1 = @intCast(3 + i), .cap = 1, .copy = &.{5}, .keep = 1 };
        }
        if (x[0]) (try pair.do(.{ .group = &asks })).deinit();
        for (&asks) |*ask| {
            ask.copy = &.{};
            ask.cap = 3;
            ask.temperature = x[1];
        }
        const said = try pair.do(.{ .group = &asks });
        defer said.deinit();
        for (said.rounds[0..3]) |*round| sum.* += round.rows;
    }
    try testing.expectEqual(rows[0], rows[1]);
    try testing.expect(rows[2] > rows[0]);
}

/// What the draft layer keeps after a call: each pair's latent and index key, and the trunk's last output.
const Pairs = struct {
    count: usize,
    rows: [3][59 * 128]u16,

    /// `tail` holds the last three of the first `rows` rows of `kept` `[1, 1, .., W]`.
    fn expectTail(tail: A, kept: A, rows: usize) !void {
        for ([_]A{ tail, kept }) |x| try mlx.check(mlx.mlx_array_eval(x));
        const width: usize = @intCast(mlx.getShape(kept)[3]);
        const all = mlx.mlx_array_data_bfloat16(kept) orelse return error.NoData;
        try testing.expectEqualSlices(u16, all[(rows - 3) * width .. rows * width], (mlx.mlx_array_data_bfloat16(tail) orelse return error.NoData)[0 .. 3 * width]);
    }

    fn of(cache: *const driver.Cache) !Pairs {
        const e = cache.entries;
        var o: Pairs = .{ .count = cache.pos - 1, .rows = undefined };
        for ([_]usize{ 3, 7, 11, 15 }) |li| try expectTail(e[li].conv_state, cache.kv.entries[li].values, cache.pos);
        try expectTail(e[11].ssm_state, e[7].ssm_state, o.count);
        for ([_]A{ e[3].ssm_state, e[7].ssm_state, e[15].ssm_state }, &o.rows, o.widths()) |x, *rows, n| {
            try mlx.check(mlx.mlx_array_eval(x));
            @memcpy(rows[0..n], (mlx.mlx_array_data_bfloat16(x) orelse return error.NoData)[0..n]);
        }
        return o;
    }

    fn widths(o: *const Pairs) [3]usize {
        return .{ o.count * 128, o.count * 128, fixture.hidden };
    }

    fn expectNear(got: *const Pairs, want: *const Pairs) !void {
        try testing.expectEqual(want.count, got.count);
        for (&got.rows, &want.rows, want.widths()) |*xs, *ys, n| {
            var at: usize = 0;
            while (at < n) : (at += 128) {
                var off: f64 = 0;
                var size: f64 = 0;
                for (xs[at..][0..128], ys[at..][0..128]) |x, y| {
                    const v: f64 = plan.bf16ToF32(y);
                    off += (plan.bf16ToF32(x) - v) * (plan.bf16ToF32(x) - v);
                    size += v * v;
                }
                try testing.expect(@sqrt(off / size) <= pair_bound);
            }
        }
    }
};
