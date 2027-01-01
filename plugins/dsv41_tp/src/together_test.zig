//! Several users' plain steps as one round of the host's (`start.together`): the tokens and states of batched forwards and the
//! host's own picks.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const device = kit.mlx_device;
const dsv41 = @import("deepseek_v41/deepseek_v41.zig");
const late_rows = @import("deepseek_v41/late_rows.zig");
const pair_test = @import("pair_test.zig");
const ahead_test = @import("ahead_test.zig");
const draft_test = @import("draft_test.zig");
const narrow = @import("deepseek_v41/narrow.zig");
const group_index = @import("deepseek_v41/group_index.zig");
const wide_buffers = @import("deepseek_v41/tables.zig");
const Faulty = @import("rows_test.zig").Faulty;
const Group = pair_test.Group;
const testing = std.testing;

const A = mlx.mlx_array;
const most_users = 32;

/// Each row's best word.
fn best(sc: *dsv41.Scope, x: A) !A {
    var id = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_argmax_axis(&id, x, -1, false, sc.s));
    return sc.keep(id);
}

/// A sampler like the server's for a group: a temperature and a key of its own for each user's every draw. On rank 1 it only gives the
/// least likely words, which must not count.
const Dice = struct {
    users: []const usize,
    step: usize,
    mask: A,
    s: mlx.mlx_stream,
    rank: usize,
    calls: usize = 0,
    /// The kernels from here on. The step's trunk is built, the next one's layers are not.
    then: ?struct { of: *dsv41.Dec, to: dsv41.Dec } = null,

    fn throw(d: *const Dice, logits: A) !A {
        var sc = dsv41.Scope.init(testing.allocator, d.s);
        defer sc.deinit();
        if (d.rank != 0) return sc.out(try best(&sc, try sc.mul(logits, try sc.f(-1))));
        const kept = if (d.mask.ctx == null) logits else try sc.where(d.mask, try sc.f(-std.math.inf(f32)), logits);
        var rows: [most_users]A = undefined;
        for (rows[0..d.users.len], d.users, 0..) |*row, user, k| {
            var key = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_key(&key, 7 + 1000 * user + d.step));
            const own = try sc.slice(kept, 0, @intCast(k), @intCast(k + 1));
            const heat: f32 = if (user % 3 == 0) 4 else 1.5;
            var id = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_random_categorical(&id, try sc.mul(own, try sc.f(1 / heat)), -1, try sc.keep(key), d.s));
            row.* = try sc.keep(id);
        }
        return sc.out(try sc.concat(rows[0..d.users.len], 0));
    }

    fn pick(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
        const d: *Dice = @ptrCast(@alignCast(ctx));
        const x: A = .{ .ctx = logits.ctx };
        if (mlx.arrayIsAvailable(x)) return .refuse(.failed, "the step waited for its logits");
        d.calls += 1;
        if (d.then) |t| t.of.* = t.to;
        id.* = .{ .ctx = (d.throw(x) catch |e| return .named(.failed, @errorName(e))).ctx };
        return .ok;
    }
};

/// `n` users' steps. Behind step 2 one ends and another joins, at 5 the order changes, at 7 a token is not the pick, at 8 a stop token shows
/// whose user goes on, and in front of 9 and 10 somebody else drafts.
fn Steps(comptime P: type) type {
    return struct {
        const count = 12;
        const leaves = 2;
        /// It takes the layers that step 5 began.
        pub const struck = 6;
        n: usize,
        /// Batched forwards and the host's own picks behind them: how it runs today.
        today: bool = false,
        drawn: bool = false,
        mask: A = .{ .ctx = null },
        /// The words the pack knows.
        vocab: u32,
        /// Prompts come as forwards; else each state just stands at its place.
        reads: bool = true,
        /// The pause behind layers thrown away stays as the plugin sets it. Without it every step begins, so each event meets begun layers.
        pauses: bool = false,
        /// What two users' begun layers moved is exchanged.
        exchanged: bool = false,
        /// A kernel with a fault, for all of step `struck` but the layers begun before it, or for those alone.
        fault: ?struct { kernels: *const Faulty, which: Faulty.Which, begun: bool } = null,
        ids: [2][count][most_users]u32 = @splat(@splat(@splat(0))),
        left: [2][count]u64 = @splat(@splat(0)),
        beside: [2][2]abi.Round = @splat(@splat(.{})),
        /// The small groups' round of drafts behind the steps, and the states it leaves.
        behind: [2][4]abi.Round = @splat(@splat(.{})),
        kept: [2]u64 = @splat(0),
        tally: [2]P.early.Tally = undefined,

        fn length(user: usize) u32 {
            return @intCast(33 + 3 * (user % 4));
        }

        pub fn run(o: *@This(), r: usize, m: *P.Model) !void {
            P.early.set(true);
            defer P.early.set(true);
            P.early.setTogether(!o.today);
            defer P.early.setTogether(true);
            const was = m.mdl.batch;
            defer {
                m.mdl.batch.group_slots = was.group_slots;
                m.mdl.batch.round_rows = was.round_rows;
            }
            m.mdl.batch.group_slots = @max(was.group_slots, o.n);
            m.ahead.clear();
            defer m.ahead.clear();
            m.together = .{};
            // One more joins, and another drafts.
            const drafter = o.n + 1;
            var next: [most_users + 2]u32 = undefined;
            for (0..o.n + 2) |user| {
                next[user] = @intCast((5 + 3 * user) % @min(o.vocab, 96));
                const slot = slotOf(user);
                if (o.reads) {
                    var prompt: [64]u32 = undefined;
                    for (prompt[0..length(user)], 0..) |*t, i| t.* = @intCast((i * 37 + 11 + 5 * user) % 96);
                    _ = mlx.mlx_array_free(try P.forward(m, slot, prompt[0..length(user)], 0, .last_row, null));
                } else {
                    const st = try P.start(m, slot);
                    st.n = length(user);
                    try st.hist.appendNTimes(st.gpa, 7, st.n);
                }
            }
            defer for (0..o.n + 2) |user| if (m.slots.contains(slotOf(user))) P.table.release_slot.?(m, slotOf(user));
            var users: [most_users]usize = undefined;
            for (users[0..o.n], 0..) |*u, i| u.* = i;
            for (0..count) |t| {
                if (t == leaves + 1) {
                    P.table.release_slot.?(m, slotOf(1));
                    std.mem.copyForwards(usize, users[1 .. o.n - 1], users[2..o.n]);
                    users[o.n - 1] = o.n;
                }
                if (t == 5) std.mem.swap(usize, &users[0], &users[1]);
                if (t == 7) next[users[0]] = (next[users[0]] + 1) % @min(o.vocab, 96);
                if (t == 9 or t == 10) {
                    const st = m.slots.get(slotOf(drafter)).?;
                    const f: abi.Forward = .{ .mode = .decode, .rows = 1, .tokens = .of(next[drafter..][0..1]), .slots = .of(&.{slotOf(drafter)}), .positions = .of(&.{@as(u32, @intCast(st.n))}), .accept_cap = 3, .suppress_mask = .{ .ctx = o.mask.ctx } };
                    var out: abi.ForwardOut = .{};
                    try testing.expect(P.drafter.step(m, &f, &out).isOk());
                    o.beside[r][t - 9] = out.round;
                    next[drafter] = out.round.next_token;
                }
                if (!o.pauses) {
                    m.together.lost = 0;
                    m.together.rest = 0;
                }
                try o.step(r, m, t, users[0..o.n], &next);
            }
            o.tally[r] = m.slots.get(slotOf(0)).?.tally;
            if (o.n <= o.behind[r].len) try o.draft(r, m, users[0..o.n], &next);
        }

        /// All users go on in one round, the first without a draft: the drafter still has the rows of the steps it rested in.
        fn draft(o: *@This(), r: usize, m: *P.Model, users: []const usize, next: []const u32) !void {
            var slots: [4]u32 = undefined;
            var pos: [4]u32 = undefined;
            var fs: [4]abi.Forward = undefined;
            var outs: [4]abi.ForwardOut = @splat(.{});
            for (users, 0..) |user, k| {
                slots[k] = slotOf(user);
                pos[k] = @intCast(m.slots.get(slots[k]).?.n);
                fs[k] = .{ .mode = .verify, .rows = 1, .tokens = .of(next[user..][0..1]), .slots = .of(slots[k..][0..1]), .positions = .of(pos[k..][0..1]), .accept_cap = if (k == 0) 0 else 3, .settles_round = true, .suppress_mask = .{ .ctx = o.mask.ctx }, .draft_temperature = if (o.drawn) 1.5 else 0, .draft_seed = if (o.drawn) 40 + user else 0 };
            }
            const v = P.drafter.step_group.?(m, &fs, &outs, @intCast(users.len));
            errdefer std.debug.print("together: the round of drafts behind the steps: {s}\n", .{v.why.slice()});
            try testing.expect(v.isOk());
            var sum = std.hash.Wyhash.init(0);
            for (o.behind[r][0..users.len], outs[0..users.len], slots[0..users.len]) |*to, out, slot| {
                to.* = out.round;
                sum.update(std.mem.asBytes(&try draft_test.digest(m.mdl, m.slots.get(slot).?)));
            }
            o.kept[r] = sum.final();
            try testing.expectEqual(1, o.behind[r][0].rows);
        }

        fn slotOf(user: usize) u32 {
            return @intCast(500 + user);
        }

        fn step(o: *@This(), r: usize, m: *P.Model, t: usize, users: []const usize, next: []u32) !void {
            const n = users.len;
            var slots: [most_users]u32 = undefined;
            var ids: [most_users]u32 = undefined;
            var pos: [most_users]u32 = undefined;
            for (users, 0..) |user, k| {
                slots[k] = slotOf(user);
                ids[k] = next[user];
                pos[k] = @intCast(m.slots.get(slots[k]).?.n);
            }
            var dice: Dice = .{ .users = users, .step = t, .mask = o.mask, .s = m.s, .rank = if (o.today) 0 else r };
            if (o.today) {
                const logits = try P.together(m, slots[0..n], ids[0..n], .last_row);
                defer _ = mlx.mlx_array_free(logits);
                var sc = dsv41.Scope.init(testing.allocator, m.s);
                defer sc.deinit();
                const rows = try sc.reshape(logits, &.{ @intCast(n), -1 });
                const got = try sc.astype(if (o.drawn) try sc.keep(try dice.throw(rows)) else try best(&sc, if (o.mask.ctx == null) rows else try sc.where(o.mask, try sc.f(-std.math.inf(f32)), rows)), .int32);
                try mlx.check(mlx.mlx_array_eval(got));
                for (users, (mlx.mlx_array_data_int32(got) orelse return error.NoData)[0..n]) |user, id| next[user] = @intCast(id);
            } else {
                const right = m.mdl.dec;
                defer m.mdl.dec = right;
                if (o.fault) |f| {
                    var bad = right;
                    f.kernels.plant(&bad, f.which);
                    if (f.begun and t == struck - 1) dice.then = .{ .of = &m.mdl.dec, .to = bad };
                    if (!f.begun and t == struck) {
                        m.mdl.dec = bad;
                        dice.then = .{ .of = &m.mdl.dec, .to = right };
                    }
                }
                const sampler: P.early.Sampler = .{ .ctx = &dice, .pick = &Dice.pick };
                var stops: [4096]u32 = undefined;
                for (stops[0..o.vocab], 0..) |*s, i| s.* = @intCast(i);
                var fs: [most_users]abi.Forward = undefined;
                var outs: [most_users]abi.ForwardOut = @splat(.{});
                for (fs[0..n], 0..) |*f, k| {
                    f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(ids[k..][0..1]), .slots = .of(slots[k..][0..1]), .positions = .of(pos[k..][0..1]), .accept_cap = 0, .suppress_mask = .{ .ctx = o.mask.ctx }, .settles_round = true };
                    if (t == 8 and k == 0) f.stop_ids = .of(stops[0..o.vocab]);
                    if (comptime P.early.groups) {
                        if (o.drawn) f.sampler = &sampler;
                        f.last = t == leaves and k == 1;
                    }
                }
                try testing.expect(P.drafter.step_group.?(m, &fs, &outs, @intCast(n)).isOk());
                if (o.drawn) try testing.expect(dice.calls > 0);
                for (users, outs[0..n], pos[0..n], ids[0..n]) |user, out, p, id| {
                    try testing.expect(out.round.position == p + 1 and out.round.n == 1 and out.round.rows == 1 and out.round.tokens[0] == id);
                    next[user] = out.round.next_token;
                }
                if (t == 8) try testing.expect(!m.together.there);
                if (o.exchanged and m.together.there) std.mem.swap(@TypeOf(m.together.begun.moved[0]), &m.together.begun.moved[0], &m.together.begun.moved[1]);
            }
            var sum = std.hash.Wyhash.init(t);
            for (users, slots[0..n], o.ids[r][t][0..n]) |user, slot, *id| {
                id.* = next[user];
                sum.update(std.mem.asBytes(&try draft_test.digest(m.mdl, m.slots.get(slot).?)));
            }
            o.left[r][t] = sum.final();
        }

        /// `rank`'s tokens, states and the drafter's rounds beside them are those of `want`.
        fn same(o: *const @This(), want: *const @This(), rank: usize) !void {
            try testing.expectEqualDeep(want.ids[rank], o.ids[rank]);
            try testing.expectEqualDeep(want.left[rank], o.left[rank]);
            try testing.expectEqualDeep(want.beside[rank], o.beside[rank]);
            try testing.expectEqualDeep(want.behind[rank], o.behind[rank]);
            try testing.expectEqual(want.kept[rank], o.kept[rank]);
        }

        /// `same`, and the counts: every step begins, and those behind the start, the join, the new order, the other token, the stop and the
        /// second round of drafts take nothing. `begins`: the pack has layers to begin. With the pause, nothing begins for two steps behind the second
        /// throw and for six behind the third. Two users throw nothing at the join, for nothing was begun behind the step in front of it.
        fn expect(o: *const @This(), want: *const @This(), rank: usize, begins: bool) !void {
            try o.same(want, rank);
            const got = o.tally[rank];
            const two = @intFromBool(o.n == 2);
            const begun: u32 = if (o.pauses) 8 - @as(u32, two) else count - @as(u32, two);
            try testing.expectEqualDeep(P.early.Tally.Count{ .ran = count, .begun = if (begins) begun else 0, .taken = if (!begins) 0 else if (o.pauses) 4 else 6 }, got.group);
            try testing.expectEqual(0, got.again);
        }

        /// Each step on begun layers ran again, and leaves nothing begun to the next one.
        fn again(o: *const @This(), rank: usize) !void {
            try testing.expectEqualDeep(.{ 5, 5 }, .{ o.tally[rank].again, o.tally[rank].group.taken });
        }

        /// The words are not all one.
        fn lively(o: *const @This()) !void {
            var other: usize = 0;
            for (o.ids[0][1..], o.ids[0][0 .. count - 1]) |a, b| other += @intFromBool(!std.mem.eql(u32, a[0..o.n], b[0..o.n]));
            try testing.expect(other > count / 2);
        }
    };
}

/// The ranks of `cpuGroups`, without layers: the picks, who comes and goes, and rounds of drafts beside them.
pub fn cpu(comptime P: type, pair: *pair_test.Pair(P), mask: A) !void {
    if (comptime !P.early.groups) return;
    const blocked = [_]bool{ false, false, false, false, false, true, false, false };
    const own = mlx.mlx_array_new_data(&blocked, &.{8}, 1, .bool_);
    defer _ = mlx.mlx_array_free(own);
    for ([_]usize{ 2, 4, 8, 16, 32 }) |n| for ([_]bool{ false, true }) |drawn| {
        errdefer std.debug.print("together: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .mask = if (drawn) own else .{ .ctx = null }, .vocab = 8, .reads = false };
        try pair.settle(&want);
        if (drawn) try want.lively();
        var got = want;
        got.today = false;
        try pair.settle(&got);
        for (0..2) |r| try got.expect(&want, r, false);
        try testing.expectEqualDeep(got.ids[0], got.ids[1]);
        try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
    };
    try refused(P, pair, mask);
}

/// Drafters with a temperature, no draft left and no sampler of the host's draw by their own law, in a round. The reference host runs a round per request.
fn refused(comptime P: type, pair: *pair_test.Pair(P), mask: A) !void {
    const m = pair.ranks[0];
    P.early.set(true);
    defer P.early.set(true);
    defer P.early.setTogether(true);
    const slots = [_]u32{ 500, 501 };
    for ([_]bool{ true, true, false }, [_]f32{ 0, 0.7, 0 }) |on, heat| {
        P.early.setTogether(on);
        var fs: [2]abi.Forward = undefined;
        var outs: [2]abi.ForwardOut = @splat(.{});
        for (&fs, &slots) |*f, *slot| {
            const st = try P.start(m, slot.*);
            st.n = 1;
            try st.hist.append(st.gpa, 7);
            f.* = .{ .mode = .verify, .rows = 1, .tokens = .of(&.{2}), .slots = .of(slot[0..1]), .positions = .of(&.{1}), .accept_cap = 0, .suppress_mask = .{ .ctx = mask.ctx }, .draft_temperature = heat };
        }
        Group.begin(0);
        try testing.expect(P.drafter.step_group.?(m, &fs, &outs, 2).isOk());
        try testing.expectEqual(@as(u32, @intFromBool(on and heat == 0)), m.slots.get(500).?.tally.group.ran);
        for (slots) |slot| P.table.release_slot.?(m, slot);
    }
}

/// Two ranks, whose link needs a pass for each new call behind the first, so only small groups.
pub fn settled(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer late_rows.planted = .none;
    try testing.expectEqual(most, dsv41.aheadLayers(pair.ranks[0].mdl));
    for ([_]usize{ 2, 3 }, [_]bool{ false, true }) |n, drawn| {
        errdefer std.debug.print("together, a pair: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .vocab = pair.ranks[0].cfg.vocab_size };
        try pair.settle(&want);
        for ([_]bool{ false, true }) |stuck| {
            late_rows.planted = if (stuck) .stuck else .none;
            var got = want;
            got.today = false;
            try pair.settle(&got);
            for (0..2) |r| if (stuck) {
                try got.same(&want, r);
                try got.again(r);
            } else try got.expect(&want, r, true);
            try testing.expectEqualStrings(Group.calls[0].items, Group.calls[1].items);
        }
    }
}

/// One rank and a link that runs with the GPU (`ahead_test.Echo`), so the begun layers wait behind the step's own. Then the faults.
pub fn lazy(comptime P: type, comptime pack: anytype, most: usize) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    defer P.early.host_waits = false;
    defer late_rows.planted = .none;
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = ahead_test.Echo.call(false), .all_gather = ahead_test.Echo.call(true) };
    const m = pair.ranks[0];
    try testing.expectEqual(most, dsv41.aheadLayers(m.mdl));
    const tables = m.mdl.engrams.len > 1;
    for ([_]usize{ 2, 4, 8, 16, 32 }) |n| for ([_]bool{ false, true }) |drawn| {
        errdefer std.debug.print("together, a link with the GPU: {d} users, drawn {}\n", .{ n, drawn });
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = drawn, .vocab = m.cfg.vocab_size };
        try want.run(0, m);
        for ([_]bool{ false, true, false }, [_]bool{ false, false, true }) |held, pauses| {
            errdefer std.debug.print("together: the host waits {}, pauses {}\n", .{ held, pauses });
            P.early.host_waits = held;
            defer P.early.host_waits = false;
            var got = want;
            got.today = false;
            got.pauses = pauses;
            try got.run(0, m);
            try got.expect(&want, 0, true);
        }
        if (n > 4) continue;
        var bad = want;
        bad.today = false;
        bad.exchanged = true;
        try bad.run(0, m);
        if (std.meta.eql(bad.left[0], want.left[0])) return error.FaultNotSeen;
        if (!tables) continue;
        for ([_]@TypeOf(late_rows.planted){ .slow, .stuck, .exchanged, .old }) |plant| {
            late_rows.planted = plant;
            defer late_rows.planted = .none;
            errdefer std.debug.print("together, late rows: plant '{t}'\n", .{plant});
            var got = want;
            got.today = false;
            try got.run(0, m);
            switch (plant) {
                .slow => try got.expect(&want, 0, true),
                .stuck => {
                    try got.same(&want, 0);
                    try got.again(0);
                },
                else => if (std.meta.eql(got.left[0], want.left[0])) return error.FaultNotSeen,
            }
        }
    };
}

/// Small groups on the launches of few rows (narrow.zig): each step says and leaves what a batched forward does, which has them too. A fault in one of
/// the launches shows in the step it is planted for, in its own layers and in those begun for it, where the launches serve that many users.
pub fn forms(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = ahead_test.Echo.call(false), .all_gather = ahead_test.Echo.call(true) };
    defer narrow.set(true);
    narrow.set(true);
    const m = pair.ranks[0];
    const faulty: Faulty = try .build();
    defer faulty.deinit();
    for ([_]usize{ 2, 3, 4, 8 }) |n| {
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = true, .vocab = m.cfg.vocab_size };
        try want.run(0, m);
        var good = want;
        good.today = false;
        try good.run(0, m);
        try good.expect(&want, 0, true);
        for (std.enums.values(Faulty.Which)) |which| for ([_]bool{ false, true }) |begun| {
            errdefer std.debug.print("together: {d} users, a fault in the {t}, in the begun layers {}\n", .{ n, which, begun });
            var bad = good;
            bad.fault = .{ .kernels = &faulty, .which = which, .begun = begun };
            try bad.run(0, m);
            const at = Steps(P).struck;
            try testing.expectEqualSlices(u64, want.left[0][0..at], bad.left[0][0..at]);
            try testing.expectEqual(Faulty.serves(which, n, n), want.left[0][at] != bad.left[0][at]);
            try testing.expectEqual(6, bad.tally[0].group.taken);
        };
    }
}

/// A group's rounds raise MLX's limit of a command buffer (tables.zig) and leave it as it was.
pub fn bufferLimit(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    const Limits = struct {
        var mb: i32 = 50;
        var most: i32 = 50;
        fn move(_: ?*anyopaque, ops: i32, to: i32, was_ops: *i32, was_mb: *i32) callconv(.c) kit.abi.plugin.Verdict {
            _ = ops;
            was_ops.* = 50;
            was_mb.* = mb;
            if (to > 0) mb = to;
            most = @max(most, mb);
            return .ok;
        }
    };
    kit.host.BufferSplit.resetForTest();
    defer kit.host.BufferSplit.resetForTest();
    var gpu: kit.abi.host.HostGpu = undefined;
    gpu.ctx = null;
    gpu.command_buffer_limits = &Limits.move;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = ahead_test.Echo.call(false), .all_gather = ahead_test.Echo.call(true) };
    const m = pair.ranks[0];
    m.split = .{ .gpu = &gpu, .target_mb = wide_buffers.mb };
    defer m.split = .{};
    wide_buffers.asked = 0;
    Limits.most = 50;
    var run: Steps(P) = .{ .n = 9, .today = false, .drawn = true, .vocab = m.cfg.vocab_size };
    try run.run(0, m);
    try testing.expect(wide_buffers.asked > 0);
    try testing.expectEqual(@as(i32, wide_buffers.mb), Limits.most);
    try testing.expectEqual(50, Limits.mb);
}

/// Many users with their index work by kind (group_index.zig): what user by user leaves. The layers begun early run it too.
pub fn byKind(comptime P: type, comptime pack: anytype) !void {
    if (comptime !P.early.groups) return error.SkipZigTest;
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !device.naxAvailable()) return error.SkipZigTest;
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    P.early.eager_link = false;
    P.dist.* = .{ .rank = 0, .world_size = 2, .all_sum = ahead_test.Echo.call(false), .all_gather = ahead_test.Echo.call(true) };
    defer group_index.set(true);
    const m = pair.ranks[0];
    // One of 9 users leaves for a step: every step has 8 and more.
    for ([_]usize{ 9, 32 }) |n| {
        errdefer std.debug.print("together: {d} users, index work by kind\n", .{n});
        group_index.set(false);
        var want: Steps(P) = .{ .n = n, .today = true, .drawn = true, .vocab = m.cfg.vocab_size };
        try want.run(0, m);
        try testing.expectEqual(0, group_index.ran);
        group_index.set(true);
        var plain = want;
        try plain.run(0, m);
        try plain.same(&want, 0);
        const steps = group_index.ran;
        group_index.set(true);
        var good = want;
        good.today = false;
        try good.run(0, m);
        try good.expect(&want, 0, true);
        // Every layer of a step once, and those begun in vain on top.
        const count = good.tally[0].group;
        const vain = count.begun - count.taken;
        errdefer std.debug.print("layers by kind: {d} without early work, {d} with it, {d} begun in vain\n", .{ steps, group_index.ran, vain });
        try testing.expect(steps > 0 and vain > 0 and group_index.ran > steps);
        try testing.expectEqual(0, (group_index.ran - steps) % vain);
    }
}
