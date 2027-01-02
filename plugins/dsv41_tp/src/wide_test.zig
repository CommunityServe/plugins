//! Requests in one group of more than 32 (`DSV41TP_GROUP`) against the same requests in groups of 32 and alone: the same words on both ranks of a pair with
//! trunk layers, a drafter and Engram tables. Chats of different lengths; some draft with the stages, some bring copies, some none; some draw their words;
//! one leaves, one joins.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const round = @import("deepseek_v41/round.zig");
const pair_test = @import("pair_test.zig");
const batch = @import("deepseek_v41/batch.zig");
const moe_nax = @import("deepseek_v41/decode/moe_nax.zig");
const Arithmetic = pair_test.Arithmetic;
const testing = std.testing;
const gpa = std.testing.allocator;

const turns = 4;
const people = round.max_slots + 1;

/// What request `i` is.
const Kind = enum {
    stages,
    copies,
    plain,
    /// Every other copy matches once at the most.
    wrong_copies,
    drawn_stages,
    drawn_copies,
    drawn_plain,

    const all = std.enums.values(Kind);

    fn of(i: usize) Kind {
        return all[i % all.len];
    }

    fn draws(k: Kind) bool {
        return @backingInt(k) >= @backingInt(Kind.drawn_stages);
    }

    /// A drawn word goes by the drafts of its round, and a wide group has fewer of them: the law is the same, the words are not.
    fn sameWords(k: Kind) bool {
        return k != .drawn_stages and k != .drawn_copies;
    }
};
/// A plain step for each: the prompts.
const longest = 3;

/// What each request wrote, from its first word on.
const Words = struct {
    const most = turns * (1 + 3);
    n: [people]u32 = @splat(0),
    ids: [people][most]u32 = undefined,

    fn of(w: *const Words, i: usize) []const u32 {
        return w.ids[i][0..w.n[i]];
    }

    fn add(w: *Words, i: usize, id: u32) void {
        w.ids[i][w.n[i]] = id;
        w.n[i] += 1;
    }

    /// Of the first `n` requests whose words must be the same (`every`: of all kinds): how many are, as far as both go, and how many there are.
    fn alike(a: *const Words, b: *const Words, n: usize, every: bool) [2]usize {
        var same: [2]usize = @splat(0);
        for (0..n) |i| {
            if (!every and !Kind.of(i).sameWords()) continue;
            const k = @min(a.n[i], b.n[i]);
            same[0] += @intFromBool(std.mem.eql(u32, a.of(i)[0..k], b.of(i)[0..k]));
            same[1] += 1;
        }
        return same;
    }
};

/// The requests `lo..hi` of part `i` of `n` in parts of at most `most`.
fn cut(n: usize, most: usize, i: usize) ?[2]usize {
    const parts = (n + most - 1) / most;
    return if (i < parts) .{ i * n / parts, (i + 1) * n / parts } else null;
}

/// From here on `st`'s next round keeps every draft it has a row for: each is sure. By the rule's own chances a round of 192 requests stays under 384
/// rows here, as this drafter is right about as often as chance.
pub fn sure(st: anytype) void {
    const many = 1e6;
    for ([_]*@TypeOf(st.calib){ &st.calib, &st.draw_calib }) |c| c.* = .{ .hit = @splat(many), .seen = @splat(many), .head = true };
    st.copies = .{ .hit = @splat(many), .tries = @splat(many) };
}

/// What the rounds of a run had.
const Seen = struct {
    rows: usize = 0,
    kept: usize = 0,
    /// The most rows of a round.
    most: usize = 0,
    /// Rounds as full as the experts' launch takes, and the drawn drafts checked in them.
    full: usize = 0,
    drawn: usize = 0,
};

fn Program(comptime P: type) type {
    return struct {
        const Self = @This();
        n: usize,
        /// The most requests of a round.
        size: usize,
        how: Arithmetic,
        /// Words an earlier run wrote, for copies that match.
        known: ?*const Words = null,
        /// Every draft is kept (`sure`).
        all: bool = false,
        words: [2]Words = undefined,
        seen: [2]Seen = undefined,

        fn slotOf(i: usize) u32 {
            return @intCast(1000 + i);
        }

        fn lengthOf(i: usize) u32 {
            return @intCast(1 + i * 7 % longest);
        }

        fn token(i: usize, at: usize) u32 {
            return @intCast((i * 31 + at * 17 + 5) % 96);
        }

        pub fn run(p: *Self, rank: usize, m: *P.Model) !void {
            defer {
                m.ahead.clear();
                m.first.clear();
                m.together.clear();
            }
            const b = &m.mdl.batch;
            const was = .{ b.group_slots, b.round_rows };
            defer {
                b.group_slots = was[0];
                b.round_rows = was[1];
            }
            b.group_slots = p.size;
            b.round_rows = moe_nax.max_rows;
            p.how.form(0);
            p.words[rank] = .{};
            p.seen[rank] = .{};
            defer for (0..p.n + 1) |i| m.drop(slotOf(i));
            for (0..p.n) |i| _ = try P.start(m, slotOf(i));
            for (0..longest) |t| {
                var slots: [people]u32 = undefined;
                var ids: [people]u32 = undefined;
                var k: usize = 0;
                for (0..p.n) |i| if (t < lengthOf(i)) {
                    slots[k] = slotOf(i);
                    ids[k] = token(i, t);
                    k += 1;
                };
                const at: [people]u32 = @splat(@intCast(t));
                const f: abi.Forward = .{ .mode = .batched_rows, .rows = 1, .tokens = .of(ids[0..k]), .slots = .of(slots[0..k]), .positions = .of(at[0..k]) };
                var out: abi.ForwardOut = .{};
                const v = P.table.forward(m, &f, &out);
                errdefer std.debug.print("wide group: {s}\n", .{v.why.slice()});
                try testing.expect(v.isOk());
                _ = mlx.mlx_array_free(.{ .ctx = out.logits.ctx });
            }
            var live: [people]usize = undefined;
            for (live[0..p.n], 0..) |*to, i| to.* = i;
            var count = p.n;
            for (0..turns) |t| {
                if (t == 1) {
                    m.drop(slotOf(live[1]));
                    std.mem.copyForwards(usize, live[1 .. count - 1], live[2..count]);
                    count -= 1;
                }
                if (t == 2) {
                    var ids: [longest]u32 = undefined;
                    for (&ids, 0..) |*id, at| id.* = token(p.n, at);
                    _ = mlx.mlx_array_free(try P.forward(m, slotOf(p.n), ids[0..lengthOf(p.n)], 0, .last_row, null));
                    live[count] = p.n;
                    count += 1;
                }
                if (t == 3) std.mem.swap(usize, &live[0], &live[count - 1]);
                var i: usize = 0;
                while (cut(count, p.size, i)) |r| : (i += 1) try p.together(rank, m, live[r[0]..r[1]]);
            }
        }

        fn together(p: *Self, rank: usize, m: *P.Model, who: []const usize) !void {
            // Its clock would choose the widths.
            m.mdl.batch.price = .{};
            const w = &p.words[rank];
            var fs: [round.max_slots]abi.Forward = undefined;
            var outs: [round.max_slots]abi.ForwardOut = @splat(.{});
            var slots: [round.max_slots]u32 = undefined;
            var ids: [round.max_slots]u32 = undefined;
            var at: [round.max_slots]u32 = undefined;
            var copies: [round.max_slots][3]u32 = undefined;
            for (who, fs[0..who.len], 0..) |i, *f, k| {
                slots[k] = slotOf(i);
                at[k] = @intCast(m.slots.get(slots[k]).?.n);
                if (p.all) sure(m.slots.get(slots[k]).?);
                ids[k] = if (w.n[i] == 0) token(i, lengthOf(i)) else w.ids[i][w.n[i] - 1];
                const kind: Kind = .of(i);
                const copied = switch (kind) {
                    .copies, .wrong_copies, .drawn_copies => true,
                    else => false,
                };
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .slots = .of(slots[k..][0..1]),
                    .tokens = .of(ids[k..][0..1]),
                    .positions = .of(at[k..][0..1]),
                    .accept_cap = if (kind == .plain or kind == .drawn_plain) 0 else 3,
                    .settles_round = true,
                };
                if (kind.draws()) {
                    f.draft_temperature = if (i % 2 == 0) 1 else 0.7;
                    f.draft_seed = std.hash.int(@as(u64, i) << 32 | at[k]);
                }
                if (!copied) continue;
                for (&copies[k], 0..) |*id, j| {
                    const place = w.n[i] + j;
                    id.* = if (p.known) |old| if (place < old.n[i]) old.ids[i][place] else 7 else 7;
                }
                if (kind == .wrong_copies) copies[k][1] = (copies[k][1] + 1) % 96;
                f.draft_ids = .of(&copies[k]);
            }
            // The server asks for a greedy request alone by another door.
            const v = if (who.len == 1 and !Kind.of(who[0]).draws()) P.drafter.step(m, &fs[0], &outs[0]) else P.drafter.step_group.?(m, &fs, &outs, @intCast(who.len));
            errdefer std.debug.print("wide group: {s}\n", .{v.why.slice()});
            try testing.expect(v.isOk());
            const seen = &p.seen[rank];
            var rows: usize = 0;
            var drawn: usize = 0;
            for (who, outs[0..who.len], ids[0..who.len]) |i, o, id| {
                try testing.expectEqual(id, o.round.tokens[0]);
                for (o.round.tokens[1..o.round.n]) |x| w.add(i, x);
                w.add(i, o.round.next_token);
                rows += o.round.rows;
                if (Kind.of(i).draws()) drawn += o.round.rows - 1;
                seen.kept += o.round.accepted;
            }
            seen.rows += rows;
            seen.most = @max(seen.most, rows);
            if (rows == moe_nax.max_rows) {
                seen.full += 1;
                seen.drawn += drawn;
            }
        }
    };
}

const Case = struct {
    n: usize,
    size: usize,
    /// `Program.all`.
    all: bool = false,

    /// The stages draft fewer tokens for over 76 requests, and a drawn draft goes by those beside it.
    fn every(c: Case) bool {
        return c.all and round.draftWidth(5, c.size, moe_nax.max_rows, 64) == 5;
    }
};

fn words(comptime P: type, comptime pack: anytype, how: Arithmetic) !void {
    how.begin();
    defer Arithmetic.end();
    var pair: pair_test.Pair(P) = undefined;
    try pair.open(pack, true);
    defer pair.close();
    how.begin();
    const p = try gpa.create(Program(P));
    defer gpa.destroy(p);
    // What all of them write in groups of today's size: by the rule's chances, and with every draft kept. A request writes the same whoever writes beside it,
    // so these are the reference of every width, and the first is the copies of the runs below.
    const today = try gpa.create([2]Words);
    defer gpa.destroy(today);
    // The second time with the first one's words as copies, so that it writes more.
    for (0..2) |k| {
        p.* = .{ .n = round.max_slots, .size = round.usual_slots, .how = how, .known = if (k > 0) &today[0] else null };
        try ran(&pair, p);
        today[0] = p.words[0];
    }
    p.* = .{ .n = round.max_slots, .size = round.usual_slots, .how = how, .known = &today[0], .all = true };
    try ran(&pair, p);
    today[1] = p.words[0];
    // On a chip the sums of other groups round apart, and a near tie of two words may go either way: as often as between two sizes of today.
    var apart: f32 = 0;
    for ([_]Case{
        .{ .n = round.usual_slots, .size = round.usual_slots / 2 },
        .{ .n = 33, .size = 1 },
        .{ .n = 33, .size = 33 },
        .{ .n = 48, .size = 48 },
        .{ .n = 64, .size = 64 },
        .{ .n = 65, .size = 65 },
        .{ .n = 96, .size = 96 },
        .{ .n = 128, .size = 128 },
        .{ .n = 192, .size = 192 },
        .{ .n = round.usual_slots, .size = round.usual_slots / 2, .all = true },
        .{ .n = 76, .size = 76, .all = true },
        // More sure drafts than a round has rows for.
        .{ .n = 153, .size = 153, .all = true },
        .{ .n = 192, .size = 192, .all = true },
    }) |c| {
        errdefer std.debug.print("wide group: {any}\n", .{c});
        const before = batch.joined_merges;
        p.* = .{ .n = c.n, .size = c.size, .how = how, .known = &today[0], .all = c.all };
        try ran(&pair, p);
        const same, const all = today[@intFromBool(c.all)].alike(&p.words[0], c.n + 1, c.every());
        const seen = p.seen[0];
        const merges = batch.joined_merges - before;
        std.debug.print("WIDE GROUP {d}{s}: {d} of {d} requests write in groups of {d} what they write in groups of {d}; {d} rows, at most {d} a round, {d} drafts kept, {d} full rounds with {d} drawn drafts, {d} joined merges\n", .{
            c.n, if (c.all) ", all drafts" else "", same, all, c.size, round.usual_slots, seen.rows, seen.most, seen.kept, seen.full, seen.drawn, merges,
        });
        try testing.expect(seen.kept > c.n / 2);
        // Never more than the experts take in one launch, and as many where that many are sure.
        try testing.expect(seen.most <= moe_nax.max_rows);
        if (c.all and c.size > 2 * 64) try testing.expect(seen.full > 1 and seen.drawn > c.n / 4);
        // The launch that only such groups take.
        if (how == .metal) try testing.expectEqual(c.size > round.usual_slots, merges > 0);
        const differ = @as(f32, @floatFromInt(all - same)) / @as(f32, @floatFromInt(all));
        if (how == .exact) try testing.expectEqual(all, same);
        if (c.size < c.n) apart = @max(apart, differ) else try testing.expect(differ <= apart + 0.125 and differ < 0.5);
    }
}

fn ran(pair: anytype, p: anytype) !void {
    defer if (comptime @hasDecl(pair_test.answers, "forget")) pair_test.answers.forget();
    try pair.live(p, if (p.how == .metal) .gpu else .cpu);
    try testing.expectEqualDeep(p.words[0], p.words[1]);
    try testing.expectEqual(p.seen[0], p.seen[1]);
}

pub fn exact(comptime P: type, comptime pack: anytype) !void {
    if (comptime !pair_test.answered) return error.SkipZigTest;
    try words(P, pack, .exact);
    try testing.expectEqual(0, pair_test.answers.strangers);
}

pub fn chip(comptime P: type, comptime pack: anytype) !void {
    if (!mlx.metalKernelsAvailable() or mlx.virtualGpu() or !kit.mlx_device.naxAvailable()) return error.SkipZigTest;
    try words(P, pack, .metal);
}
