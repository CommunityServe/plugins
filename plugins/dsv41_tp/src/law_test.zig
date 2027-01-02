//! Many sampled replies through the registered `step_group`, both ranks at once on two threads that meet at each gather. The words are
//! counted against the model's own probabilities, given one and two words before. 15 words, no trunk layers: the scores follow from the last
//! word alone, so the law of every reply is known.
const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const sampled = @import("deepseek_v41/sampled.zig");
const drawn = @import("deepseek_v41/drawn.zig");
const gap = @import("deepseek_v41/gap.zig");
const Scope = dsv41.Scope;
const testing = std.testing;
const A = mlx.mlx_array;
const gpa = std.heap.c_allocator;

const V = 15;
const H = 8;
const R = 8; // a rank's rows of the head; the last rank has 7 and a padded one
/// As many write in the usual group and in a wide one.
const usual = 24;
const round = @import("deepseek_v41/round.zig");
const wide = round.max_slots;
const Part = struct { rows: usize, rounds: usize };
/// Rounds without and with a mask, at a wide and a narrow row limit: 1,500 in all. What a fault adds to the count grows with the rounds of one
/// law, so most of them are of one kind. That is enough for each fault that was planted in the draws: one random number used twice, a
/// replacement from the wrong law, a wrong share of a rank, a width that looks at the drawn word.
const parts = [2][2]Part{
    .{ .{ .rows = 384, .rounds = 1000 }, .{ .rows = 64, .rounds = 125 } },
    .{ .{ .rows = 384, .rounds = 250 }, .{ .rows = 64, .rounds = 125 } },
};

const most_rows = @import("deepseek_v41/decode/moe_nax.zig").max_rows;
/// A wide group draws as many words in fewer rounds, and its rows fit no narrower limit.
const wide_parts = [2][1]Part{
    .{.{ .rows = most_rows, .rounds = 1000 * usual / wide }},
    .{.{ .rows = most_rows, .rounds = 500 * usual / wide }},
};

const Live = struct {
    threadlocal var rank: usize = 0;
    threadlocal var stream: mlx.mlx_stream = undefined;
    var bytes: [2][]const u8 = undefined;
    var turn: [2]std.atomic.Value(u64) = @splat(.init(0));
    var dead: std.atomic.Value(bool) = .init(false);

    /// Whose turn it is: one rank runs at a time, as plugin globals are one process's.
    var holder: std.atomic.Value(usize) = .init(0);

    fn wait() !void {
        while (holder.load(.acquire) != rank) {
            if (dead.load(.acquire)) return error.OtherRankDied;
            std.Thread.yield() catch {};
        }
    }

    fn meet() !void {
        const mine = turn[rank].load(.acquire) + 1;
        turn[rank].store(mine, .release);
        holder.store(1 - rank, .release);
        try wait();
        if (turn[1 - rank].load(.acquire) < mine) return error.RanksPart;
    }

    fn gather(x: A) !A {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_contiguous(&flat, x, false, stream));
        try mlx.check(mlx.mlx_array_eval(flat));
        const n = mlx.mlx_array_size(flat) * mlx.mlx_array_itemsize(flat);
        bytes[rank] = (mlx.mlx_array_data_uint8(flat) orelse return error.NoData)[0..n];
        try meet();
        if (bytes[0].len != bytes[1].len) {
            std.debug.print("RANKS PART: {d} and {d} bytes\n", .{ bytes[0].len, bytes[1].len });
            return error.RanksPart;
        }
        const both = try gpa.alloc(u8, 2 * n);
        defer gpa.free(both);
        @memcpy(both[0..n], bytes[0]);
        @memcpy(both[n..], bytes[1]);
        try meet();
        var shape: [4]c_int = undefined;
        const sh = mlx.getShape(x);
        @memcpy(shape[0..sh.len], sh);
        shape[0] *= 2;
        return mlx.mlx_array_new_data(both.ptr, &shape, @intCast(sh.len), mlx.mlx_array_dtype(x));
    }
};

/// How a request draws. `kind` 5 is greedy.
fn lawOf(kind: usize, solo: bool) sampled.Law {
    return switch (kind) {
        1 => .{ .temperature = if (solo) 3 else 1 },
        3 => .{ .temperature = 0.6 },
        4 => .{ .temperature = 1.6 },
        5 => .{},
        6 => .{ .temperature = 1, .top_p = 0.8 },
        else => .{ .temperature = 1 },
    };
}

const kinds = 8;
const Counts = struct {
    one: [kinds][V][V]u32 = @splat(@splat(@splat(0))),
    two: [kinds][V][V][V]u32 = @splat(@splat(@splat(@splat(0)))),
};

const Req = struct { slot: u32, kind: usize, pos: u32, token: u32, prev: ?u32, rng: std.Random.DefaultPrng };

fn Program(comptime P: type, comptime writers: usize) type {
    return struct {
        const Self = @This();
        models: *[2]P.Model,
        blocked: ?*const [V]bool,
        rows: usize,
        rounds: usize,
        seed: u64,
        counts: *Counts,
        logits: *[V][V]f32,
        trace: [2]std.ArrayList(abi.Round) = @splat(.empty),
        failed: [2]?anyerror = @splat(null),
        drafts: [2]u64 = @splat(0),
        kept: [2]u64 = @splat(0),
        /// Rounds with as many rows as one may have, drawn drafts among them.
        full: [2]usize = @splat(0),
        solo: bool = false,
        starts: [2][6]usize = @splat(@splat(0)),

        fn play(p: *Self) !void {
            Live.turn = @splat(.init(0));
            Live.holder.store(0, .release);
            Live.dead.store(false, .release);
            var threads: [2]std.Thread = undefined;
            for (&threads, 0..) |*t, r| t.* = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, Self.thread, .{ p, r });
            for (threads) |t| t.join();
            for (p.failed, 0..) |e, r| if (e) |x| if (x != error.OtherRankDied) {
                std.debug.print("rank {d} failed with {t}\n", .{ r, x });
                return x;
            };
            for (p.failed) |e| if (e) |x| return x;
            try testing.expectEqualDeep(p.trace[0].items, p.trace[1].items);
            try testing.expectEqualDeep(p.starts[0], p.starts[1]);
        }

        fn thread(p: *Self, r: usize) void {
            Live.rank = r;
            Live.wait() catch return;
            const dev = mlx.mlx_device_new_type(.cpu, 0);
            defer _ = mlx.mlx_device_free(dev);
            Live.stream = mlx.mlx_stream_new_device(dev);
            p.models[r].s = Live.stream;
            p.models[r].mdl.s = Live.stream;
            p.run(r) catch |e| {
                p.failed[r] = e;
                Live.dead.store(true, .release);
            };
            Live.holder.store(1 - r, .release);
        }

        fn open(m: *P.Model, q: *Req) !void {
            const st = try P.start(m, q.slot);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
        }

        fn run(p: *Self, r: usize) !void {
            const m = &p.models[r];
            const nd = P.table.spec.?.native_drafter.?;
            m.mdl.batch.group_slots = @max(32, writers);
            m.mdl.batch.round_rows = p.rows;
            const mask: A = if (p.blocked) |b| mlx.mlx_array_new_data(b, &.{V}, 1, .bool_) else .{ .ctx = null };
            defer if (mask.ctx != null) {
                _ = mlx.mlx_array_free(mask);
            };
            // The model's own scores behind each word.
            {
                var fs: [V]abi.Forward = undefined;
                var outs: [V]abi.ForwardOut = @splat(.{});
                var reqs: [V]Req = undefined;
                var slots: [V]u32 = undefined;
                for (&fs, &reqs, 0..) |*f, *q, i| {
                    q.* = .{ .slot = @intCast(9000 + i), .kind = 0, .pos = 1, .token = @intCast(i), .prev = null, .rng = .init(0) };
                    slots[i] = q.slot;
                    try open(m, q);
                    f.* = .{ .mode = .verify, .rows = 1, .settles_round = true, .slots = .of((&q.slot)[0..1]), .positions = .of((&q.pos)[0..1]), .tokens = .of((&q.token)[0..1]), .accept_cap = 0 };
                }
                try testing.expect(nd.verify_group.?(m, &fs, &outs, V).isOk());
                for (&outs, 0..) |*o, i| {
                    const y: A = .{ .ctx = o.logits.ctx };
                    defer _ = mlx.mlx_array_free(y);
                    var f32s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(f32s);
                    try mlx.check(mlx.mlx_contiguous(&f32s, y, false, Live.stream));
                    try mlx.check(mlx.mlx_array_eval(f32s));
                    if (r == 0) @memcpy(&p.logits[i], mlx.mlx_array_data_float32(f32s).?[0..V]);
                }
                const none: [V]u32 = @splat(0);
                try testing.expect(nd.finish_group.?(m, &slots, &none, &outs, V).isOk());
                for (slots) |s| P.table.release_slot.?(m, s);
            }
            var rng: std.Random.DefaultPrng = .init(p.seed);
            const rand = rng.random();
            var next_slot: u32 = 1;
            var reqs: [writers]Req = undefined;
            for (&reqs, 0..) |*q, i| {
                q.* = .{ .slot = next_slot, .kind = i % kinds, .pos = 1, .token = rand.uintLessThan(u32, V), .prev = null, .rng = .init(rand.int(u64)) };
                next_slot += 1;
                try open(m, q);
            }
            const ms = [_]f32{ 10, 13.5, 16, 18, 20, 22 };
            for (0..p.rounds) |turn| {
                // Requests end and others come, also into the same slot and at the same place.
                for (&reqs) |*q| if (rand.uintLessThan(u32, 40) == 0) {
                    P.table.release_slot.?(m, q.slot);
                    const again = rand.boolean();
                    q.* = .{ .slot = if (again) q.slot else next_slot, .kind = q.kind, .pos = 1, .token = rand.uintLessThan(u32, V), .prev = null, .rng = .init(rand.int(u64)) };
                    if (!again) next_slot += 1;
                    try open(m, q);
                };
                // By the rule's chances no round of this drafter is full. In three rounds of four every draft is sure, whatever was drawn.
                if (writers > usual and rand.uintLessThan(u32, 4) != 0) for (&reqs) |*q| @import("wide_test.zig").sure(m.slots.get(q.slot).?);
                var order: [writers]usize = undefined;
                for (&order, 0..) |*o, i| o.* = i;
                rand.shuffle(usize, &order);
                const n: usize = if (p.solo) blk: {
                    // Long runs on one slot, interrupted by another joining
                    // and leaving, at several temperatures and both row rules.
                    order[0] = turn / 48 % 5;
                    order[1] = 7;
                    break :blk if (turn % 48 == 0) 2 else 1;
                } else switch (rand.uintLessThan(u32, 8)) {
                    0 => 2,
                    1 => 5,
                    2 => 17,
                    else => writers,
                };
                var fs: [writers]abi.Forward = undefined;
                var outs: [writers]abi.ForwardOut = @splat(.{});
                var copies: [writers][3]u32 = undefined;
                for (fs[0..n], order[0..n], copies[0..n]) |*f, i, *copy| {
                    const q = &reqs[i];
                    for (copy) |*c| c.* = rand.uintLessThan(u32, V);
                    const l = lawOf(q.kind, p.solo);
                    f.* = .{
                        .mode = .verify,
                        .rows = 1,
                        .settles_round = true,
                        .slots = .of((&q.slot)[0..1]),
                        .positions = .of((&q.pos)[0..1]),
                        .tokens = .of((&q.token)[0..1]),
                        .accept_cap = if (p.solo and turn % 13 != 2) 12 else if (rand.uintLessThan(u32, 4) == 0) rand.uintLessThan(u32, 5) else 5,
                        .draft_ids = if (q.kind == 7 and rand.boolean()) .of(copy) else .{},
                        .draft_temperature = l.temperature,
                        .draft_seed = if (l.temperature > 0) q.rng.random().int(u64) else 0,
                        .top_p = l.top_p,
                        .stop_ids = if (q.kind == 4) .of(&.{ 4, 11 }) else .{},
                        .suppress_mask = .{ .ctx = mask.ctx },
                        .round_ms = if (q.kind % 2 == 0 and (!p.solo or turn % 4 == 0)) .of(&ms) else .{},
                    };
                    if (f.accept_cap < f.draft_ids.len) f.draft_ids = .{};
                }
                const v = nd.step_group.?(m, &fs, &outs, @intCast(n));
                if (!v.isOk()) {
                    std.debug.print("rank {d}: {s}\n", .{ r, v.why.slice() });
                    return error.RoundFailed;
                }
                var rows: usize = 0;
                var drawn_rows: usize = 0;
                for (outs[0..n], m.open[0..n]) |*o, *open_round| {
                    rows += o.round.rows;
                    if (open_round.drawing) drawn_rows += o.round.rows - 1;
                }
                if (rows > p.rows) return error.RoundTooWide;
                p.full[r] += @intFromBool(rows == p.rows and drawn_rows > n / 2);
                for (outs[0..n], order[0..n], 0..) |*o, i, j| {
                    const q = &reqs[i];
                    if (p.solo and m.ahead.sent) {
                        try testing.expect(n == 1 and (!m.open[j].drawing or turn % 48 > 1));
                        if (!try m.ahead.free.is(o.round.next_token, @intCast(o.round.position))) return error.WrongGpuStart;
                        p.starts[r][o.round.accepted] += 1;
                    }
                    try p.trace[r].append(gpa, o.round);
                    if (m.open[j].drawing) {
                        p.drafts[r] += o.round.rows - 1;
                        p.kept[r] += o.round.accepted;
                    }
                    for (0..o.round.n) |k| {
                        const word = if (k + 1 < o.round.n) o.round.tokens[k + 1] else o.round.next_token;
                        if (r == 0 and (!p.solo or n == 1)) {
                            p.counts.one[q.kind][q.token][word] += 1;
                            if (q.prev) |b| p.counts.two[q.kind][b][q.token][word] += 1;
                        }
                        q.prev = q.token;
                        q.token = word;
                    }
                    q.pos = @intCast(o.round.position);
                }
            }
            for (&reqs) |*q| P.table.release_slot.?(m, q.slot);
            m.ahead.clear();
            if (p.solo) for (1..3) |n| try p.badTarget(r, mask, n);
        }

        // Poison only one shard, after the next block has been prepared.
        // The second call must fail on both ranks, even if a third has begun.
        fn badTarget(p: *Self, r: usize, mask: A, n: usize) !void {
            const m = &p.models[r];
            const step = P.table.spec.?.native_drafter.?.step_group.?;
            var fs: [2]abi.Forward = undefined;
            var outs: [2]abi.ForwardOut = @splat(.{});
            var qs: [2]Req = undefined;
            for (fs[0..n], qs[0..n], 0..) |*f, *q, i| {
                q.* = .{ .slot = @intCast(i + 1), .kind = 0, .pos = 1, .token = 2, .prev = null, .rng = .init(0) };
                try open(m, q);
                f.* = .{ .mode = .verify, .rows = 1, .settles_round = true, .slots = .of((&q.slot)[0..1]), .positions = .of((&q.pos)[0..1]), .tokens = .of((&q.token)[0..1]), .accept_cap = 5, .draft_temperature = 1, .suppress_mask = .{ .ctx = mask.ctx } };
            }
            try testing.expect(step(m, &fs, &outs, @intCast(n)).isOk());
            try testing.expectEqual(n, m.ahead.proposals.n);
            for (qs[0..n], outs[0..n]) |*q, o| {
                q.pos = @intCast(o.round.position);
                q.token = o.round.next_token;
            }
            var sc = Scope.init(gpa, Live.stream);
            defer sc.deinit();
            const part = &m.mdl.head_part;
            const w = if (part.own) |*o| &o.w else &part.lin.w;
            const saved = w.*;
            defer w.* = saved;
            if (r == @intFromBool(p.blocked != null)) w.* = try sc.broadcast(try sc.f(std.math.nan(f32)), mlx.getShape(saved));
            const before = gap.counts().drafts;
            const v = step(m, &fs, &outs, @intCast(n));
            try testing.expectEqual(.failed, v.code);
            try testing.expectEqualStrings("EmptyResidual", v.why.slice());
            if (n == 1 and gap.on().freed) {
                const after = gap.counts().drafts;
                try testing.expect(after.begun > before.begun and after.thrown > before.thrown);
            }
            try testing.expect(!m.ahead.sent and m.ahead.n == 0 and m.ahead.proposals.n == 0 and m.slots.count() == 0);
            try testing.expect(m.ahead.free.id.ctx == null and m.ahead.free.pos.ctx == null and m.ahead.picked.ctx == null);
            try testing.expect(m.mdl.batch.draws.rows.ctx == null);
        }
    };
}

pub const Group = enum { solo, usual, wide };

pub fn replies(comptime P: type, comptime group: Group) !void {
    const solo = group == .solo;
    const writers = if (group == .wide) wide else usual;
    var rng: std.Random.DefaultPrng = .init(99);
    const rand = rng.random();
    var embed: [V][H]f32 = undefined;
    var head: [2 * R][H]f32 = undefined;
    var markov: [2 * R][H]f32 = undefined;
    var conf: [2 * H]f32 = undefined;
    for (&embed) |*row| for (row) |*x| {
        x.* = rand.floatNorm(f32);
    };
    for (&head) |*row| for (row) |*x| {
        x.* = rand.floatNorm(f32) * 0.45;
    };
    for (&markov) |*row| for (row) |*x| {
        x.* = rand.floatNorm(f32) * 0.45;
    };
    for (&conf) |*x| x.* = rand.floatNorm(f32) * 1.2;
    var ones: [H]f32 = @splat(1);
    var map: [V]u32 = undefined;
    for (&map, 0..) |*x, i| x.* = @intCast(i);

    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    dsv41.clusterHooks().tp_gather = &Live.gather;
    defer dsv41.clusterHooks().* = .{};

    var models: [2]P.Model = undefined;
    var trunks: [2]dsv41.Dsv41Model = undefined;
    for (&models, &trunks, 0..) |*m, *mdl, r| {
        const lo = R * r;
        const rows: c_int = @intCast(@min(V, lo + R) - lo);
        const e = try sc.keep(mlx.mlx_array_new_data(&embed, &.{ V, H }, 2, .float32));
        const norm = try sc.keep(mlx.mlx_array_new_data(&ones, &.{H}, 1, .float32));
        mdl.s = s;
        mdl.cfg = .{ .vocab_size = V, .hidden_size = H, .dsv4_hc_mult = 4 };
        mdl.act = .float32;
        mdl.vocab = V;
        mdl.tp = .{ .rank = @intCast(r), .size = 2 };
        mdl.n_layers = 0;
        mdl.span = dsv41.SPAN;
        mdl.ced_split = null;
        mdl.chunk = null;
        mdl.rider = null;
        mdl.batch = .{};
        mdl.engrams = &.{};
        mdl.hash = .{ .n_layers = 0, .max_ngram = 2, .heads = 1, .pad = 0 };
        mdl.token_map = &map;
        mdl.embed = .{ .w = e };
        mdl.norm = norm;
        mdl.head_part = .{ .lin = .{ .w = try sc.keep(mlx.mlx_array_new_data(head[lo..].ptr, &.{ rows, H }, 2, .float32)) }, .lo = lo, .hi = @min(V, lo + R), .rows = R, .size = 2 };
        mdl.dspark = .{ .stages = &.{}, .targets = &.{}, .block = 5, .heads = .{
            .main_proj = undefined,
            .main_norm = undefined,
            .norm = norm,
            .embed = e,
            .head = try sc.keep(mlx.mlx_array_new_data(markov[lo..].ptr, &.{ rows, H }, 2, .float32)),
            .conf = try sc.keep(mlx.mlx_array_new_data(&conf, &.{ 1, 2 * H }, 2, .float32)),
        } };
        m.* = .{ .cfg = mdl.cfg, .weights = undefined, .mdl = mdl, .s = s };
    }
    defer for (&models) |*m| m.slots.deinit(gpa);
    drawn.set(true);
    defer drawn.set(true);

    var blocked: [V]bool = @splat(false);
    for (if (group == .wide) wide_parts else parts, [_]bool{ false, true }) |limits, masked| {
        for ([_]usize{ 2, 9 }) |id| blocked[id] = masked;
        const counts = try gpa.create(Counts);
        defer gpa.destroy(counts);
        counts.* = .{};
        var logits: [V][V]f32 = undefined;
        if (solo) {
            defer gap.set(gap.shipped);
            var control: []abi.Round = &.{};
            defer gpa.free(control);
            for ([_]bool{ false, true }) |gpu| {
                gap.set(.{ .freed = gpu });
                // The two runs share a seed. Count each word only once.
                counts.* = .{};
                var p: Program(P, writers) = .{ .models = &models, .blocked = if (masked) &blocked else null, .rows = 384, .rounds = if (gpu) 3072 else 768, .seed = 456 + @as(u64, @intFromBool(masked)), .counts = counts, .logits = &logits, .solo = true };
                defer for (&p.trace) |*t| t.deinit(gpa);
                try p.play();
                if (!gpu) {
                    try testing.expectEqual(0, gap.counts().drafts.begun);
                    control = try p.trace[0].toOwnedSlice(gpa);
                } else {
                    try testing.expectEqualDeep(control, p.trace[0].items[0..control.len]);
                    try testing.expectEqual(0, gap.counts().drafts.wrong);
                    std.debug.print("drawn GPU masked={} rounds={d} starts by accepted={any}\n", .{ masked, p.rounds, p.starts[0] });
                    for (p.starts[0]) |n| try testing.expect(n > 0);
                }
            }
        } else for (limits) |part| {
            var p: Program(P, writers) = .{ .models = &models, .blocked = if (masked) &blocked else null, .rows = part.rows, .rounds = part.rounds, .seed = 31 + part.rows + @intFromBool(masked), .counts = counts, .logits = &logits };
            defer for (&p.trace) |*t| t.deinit(gpa);
            try p.play();
            // Drafts were drawn, some held and some did not.
            try testing.expect(p.kept[0] > part.rounds and p.drafts[0] > p.kept[0] + part.rounds);
            if (group == .wide) {
                std.debug.print("WIDE LAW masked={}: {d} of {d} rounds were full, with drawn drafts\n", .{ masked, p.full[0], part.rounds });
                try testing.expect(3 * p.full[0] > part.rounds);
            }
        }
        // How far each kind of request is off, in standard deviations, given one word before and given two.
        var off: [kinds][2]f64 = @splat(@splat(0));
        var worst: f64 = 0;
        var words: usize = 0;
        var excess: f64 = 0;
        var variance: f64 = 0;
        for (&off, 0..) |*sums, kind| {
            const l = lawOf(kind, solo);
            for (0..V) |a| {
                var q: [V]f64 = @splat(0);
                if (l.temperature == 0) {
                    var best: usize = V;
                    for (logits[a], blocked, 0..) |x, b, i| if (!b and (best == V or x > logits[a][best])) {
                        best = i;
                    };
                    q[best] = 1;
                } else sampled.lawOver(&logits[a], &blocked, l, &q);
                sums[0] += try sampled.excess(&counts.one[kind][a], &q);
                for (0..V) |b| sums[1] += try sampled.excess(&counts.two[kind][b][a], &q);
                if (solo) {
                    // Pool sparse rows. A biased keep coin favors or disfavors
                    // words the Markov head boosts. Under p the mean is known.
                    var boost: [V]f64 = @splat(0);
                    var mean: f64 = 0;
                    for (&boost, q, 0..) |*x, prob, i| {
                        for (embed[a], markov[i]) |u, v| x.* += u * v;
                        mean += prob * x.*;
                    }
                    var n: usize = 0;
                    for (counts.one[kind][a], boost) |count, x| {
                        n += count;
                        excess += @as(f64, @floatFromInt(count)) * (x - mean);
                    }
                    words += n;
                    for (q, boost) |prob, x| variance += @as(f64, @floatFromInt(n)) * prob * (x - mean) * (x - mean);
                }
            }
            sums[0] /= @sqrt(@as(f64, V));
            sums[1] /= V;
            worst = @max(worst, sums[0], sums[1]);
        }
        if (solo) {
            const z = excess / @sqrt(variance);
            std.debug.print("solo law masked={} words={d} worst={d:.2} Markov z={d:.2}\n", .{ masked, words, worst, z });
            try testing.expect(words > 3000 and @abs(z) < 5);
        }
        if (worst >= 5) {
            for (off, 0..) |x, kind| std.debug.print("masked {}, kind {d}: {d:.1} deviations given the word before, {d:.1} given two\n", .{ masked, kind, x[0], x[1] });
            return error.WrongLaw;
        }
    }
}
