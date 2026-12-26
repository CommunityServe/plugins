//! Draft rounds of the tiny model with the tiny drafter, called as the server calls them, against the same model decoding a token at a time.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin = @import("../plugin.zig");
const reference = @import("reference_test.zig");
const fixture = @import("fixture.zig");
const drafter = @import("drafter.zig");
const Pair = @import("pair_test.zig").Pair;

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const testing = std.testing;
const Bench = reference.Bench;
const Host = reference.Host;
const A = mlx.mlx_array;

const gpa = std.heap.c_allocator;
const hooks = plugin.table.spec.?.native_drafter.?;
const words = 256;
const depth = 7;

/// The only tokens with a logit other than zero, so that a drafter of random weights is right now and then. The host lets the model not say
/// the last; the one before it has the same place in the other rank's half of the vocabulary.
const spoken = [_]u8{ 40, banned + words / 2, banned };
const banned = 77;

/// Users with prompts as long; the second begins to pick groups within its answer, the third reads picks from the start. All but the first
/// three have calls only together, and all but the first four shorter answers.
const prompts = [_]usize{ 5, 27, 41, 1, 2, 3, 4, 6, 7, 8, 9, 13, 17, 23, 30, 38 } ++ [_]usize{ 25, 10, 11, 12, 31, 14, 15, 16, 18, 19, 20, 35, 22, 24, 1, 28 };
const answers = @as([4]usize, @splat(160)) ++ @as([28]usize, @splat(60));
const longest = 41 + 160;

/// What a user's text is when it is decoded a token at a time, and what the drafter guesses behind each of its tokens.
const Text = struct {
    ids: [longest]u32 = undefined,
    n: usize = 0,
    guesses: [longest][depth]u32 = undefined,
};

const Run = struct {
    b: *Bench,
    m: *plugin.Model,
    mask: A,
    /// How many of the users there are.
    users: usize,
    texts: [prompts.len]Text = @splat(.{}),
    caches: [prompts.len]kit.bases.trunk.Cache = undefined,
    next_slot: u32 = 0,
    slots: [prompts.len]u32 = @splat(0),
    /// The tokens each user's cache should hold.
    at: [prompts.len]usize = undefined,
    kept: usize = 0,
    refused: usize = 0,
    unlike: usize = 0,
    /// The rows of all blocks of the last call.
    rows: usize = 0,

    /// Gives user `u` a slot and an empty cache.
    fn enter(r: *Run, u: usize) !void {
        r.caches[u] = try reference.newCache();
        const c = &r.caches[u];
        c.slot = .{ .kv = &c.kv, .ssm = c.entries };
        r.next_slot += 1;
        r.slots[u] = r.next_slot;
        r.at[u] = prompts[u];
    }

    fn leave(r: *Run, u: usize) void {
        plugin.table.release_slot.?(r.m, r.slots[u]);
        r.caches[u].deinit();
    }

    fn end(r: *Run) void {
        for (0..r.users) |u| r.leave(u);
    }

    /// The rounds a group of all users still rests.
    fn rest(r: *Run) u32 {
        var most: u32 = 0;
        for (r.slots[0..r.users]) |slot| if (r.m.rounds.?.records.get(slot)) |x| {
            most = @max(most, x.rest);
        };
        return most;
    }

    /// Reads user `u`'s prompt, whose next token is known.
    fn prompt(r: *Run, u: usize) !void {
        const t = &r.texts[u];
        try testing.expectEqual(t.ids[prompts[u]], try r.say(u, t.ids[0..prompts[u]]));
    }

    /// The token user `u` says behind `ids`.
    fn say(r: *Run, u: usize, ids: []const u32) !u32 {
        const c = &r.caches[u];
        var g = r.b.g.scope();
        defer g.deinit();
        var out: abi.ForwardOut = .{};
        if (!Host.served.forward(r.m, &.{
            .mode = if (ids.len == 1) .decode else .prefill,
            .rows = @intCast(ids.len),
            .tokens = .of(ids),
            .slots = .of(r.slots[u..][0..1]),
            .positions = .of(&.{@intCast(c.kv.step)}),
            .caches = .of(&.{c.slot.handle()}),
            .cache_ops = Host.real,
        }, &out).isOk()) return error.ForwardFailed;
        return @intCast((try r.best(&g, try g.adopt(.{ .ctx = out.logits.ctx })))[0]);
    }

    /// The likeliest token the host allows of each row, good as long as `g`.
    fn best(r: *Run, g: *ops.Graph, logits: A) ![]const i32 {
        const ids = try g.astype(try g.argmax(try g.where(r.mask, try g.scalar(-std.math.inf(f32), .float32), logits), 1, false), .int32);
        try ops.eval(ids);
        return (mlx.mlx_array_data_int32(ids) orelse return error.NoData)[0..mlx.mlx_array_size(ids)];
    }

    /// Decodes all the texts a token at a time, `most` of each at most. The drafter is asked behind each, from what a forward of one row leaves.
    fn plain(r: *Run, most: usize) !void {
        for (r.texts[0..r.users], prompts[0..r.users], answers[0..r.users], 0..) |*t, from, answer, u| {
            try r.enter(u);
            defer r.leave(u);
            t.n = from + @min(answer, most);
            // Some text of the pack's words.
            for (t.ids[0..from], 0..) |*id, k| id.* = @intCast((k * 37 + from * 11) % 240);
            t.ids[from] = try r.say(u, t.ids[0..from]);
            for (from..t.n) |at| {
                try r.guess(u, at);
                if (at + 1 < t.n) t.ids[at + 1] = try r.say(u, t.ids[at..][0..1]);
            }
        }
    }

    /// How many drafts are begun ahead for user `u`.
    fn ahead(r: *Run, u: usize) c_int {
        const t = r.m.rounds.?.trails.get(r.slots[u]) orelse return 0;
        return if (t.begun) |x| ops.shape(x.made.ids)[1] else 0;
    }

    /// How many of the users `who` have drafts begun ahead.
    fn begun(r: *Run, who: []const usize) usize {
        var n: usize = 0;
        for (who) |u| n += @intFromBool(r.ahead(u) > 0);
        return n;
    }

    /// Puts what the users `who` will say in place of their drafts begun ahead, or what none can say, as many as there were, user `u` as
    /// sure of all as `sure[u % sure.len]`.
    fn tell(r: *Run, who: []const usize, sure: []const f32, wrong: bool) !void {
        for (who) |u| {
            const trail = r.m.rounds.?.trails.getPtr(r.slots[u]) orelse return error.NothingBegun;
            const x = if (trail.begun) |*x| x else return error.NothingBegun;
            const n = r.ahead(u);
            var ids: [depth]i32 = @splat(banned);
            if (!wrong) for (&ids, r.texts[u].ids[r.at[u] + 1 ..][0..depth]) |*o, id| {
                o.* = @intCast(id);
            };
            const says: [depth]f32 = @splat(sure[u % sure.len]);
            var g = r.b.g.scope();
            defer g.deinit();
            for ([_]A{ x.made.ids, x.made.sure }) |y| _ = mlx.mlx_array_free(y);
            x.row = 0;
            x.made = .{ .ids = g.escape(try g.fromSlice(i32, ids[0..@intCast(n)], &.{ 1, n })), .sure = g.escape(try g.fromSlice(f32, says[0..@intCast(n)], &.{ 1, n })) };
        }
    }

    /// User `u` decodes a token without drafts.
    fn stepPlain(r: *Run, u: usize) !void {
        const t = &r.texts[u];
        try testing.expectEqual(t.ids[r.at[u] + 1], try r.say(u, t.ids[r.at[u]..][0..1]));
        r.at[u] += 1;
    }

    /// Every request has so much good in its past that no group rests.
    fn trust(r: *Run) !void {
        const own = &r.m.rounds.?;
        for (r.slots[0..r.users]) |slot| try own.records.put(own.a, slot, .{ .gain = .{ .read = 4e6, .kept = 3e6, .rounds = 1e6 } });
    }

    /// One call of the host, checked and committed; false where the plugin refused it.
    fn play(r: *Run, c: Call) !bool {
        const n = c.who.len;
        var tokens: [prompts.len][1]u32 = undefined;
        var positions: [prompts.len][1]u32 = undefined;
        var handles: [prompts.len][1]abi.Handle = undefined;
        var fs: [prompts.len]abi.Forward = undefined;
        var outs: [prompts.len]abi.ForwardOut = @splat(.{});
        var slots: [prompts.len]u32 = undefined;
        var copies: [prompts.len][16]u32 = undefined;
        const stops: []const u32 = if (c.stop) |*s| s[0..1] else &.{};
        for (c.who, fs[0..n], 0..) |u, *f, i| {
            tokens[i] = .{r.texts[u].ids[r.at[u]]};
            positions[i] = .{@intCast(r.at[u])};
            handles[i] = .{r.caches[u].slot.handle()};
            slots[i] = r.slots[u];
            f.* = .{
                .mode = .verify,
                .rows = 1,
                .tokens = .of(&tokens[i]),
                .slots = .of(slots[i..][0..1]),
                .positions = .of(&positions[i]),
                .caches = .of(&handles[i]),
                .cache_ops = Host.real,
                .accept_cap = c.cap,
                .suppress_mask = .{ .ctx = r.mask.ctx },
                .stop_ids = .of(stops),
                .round_ms = .of(c.ms),
                .draft_temperature = if (c.split) 1 else 0,
                .settles_round = true,
            };
        }
        if (c.copied > 0) for (c.who[0..c.copying], fs[0..c.copying], copies[0..c.copying]) |u, *f, *copy| {
            f.accept_cap = 31;
            @memcpy(copy[0..c.copied], r.texts[u].ids[r.at[u] + 1 ..][0..c.copied]);
            if (c.copied > 4) copy[4] ^= 1;
            f.draft_ids = .of(copy[0..c.copied]);
        };
        if (c.mute) fs[0].accept_cap = 0;
        if (c.told.len > 0) for (c.who) |u| if (u != c.joins) try r.tell(&.{u}, &.{c.told[u % c.told.len]}, c.wrong);
        const v = if (c.split) hooks.verify_group.?(r.m, &fs, &outs, @intCast(n)) else if (n == 1) hooks.step(r.m, &fs[0], &outs[0]) else hooks.step_group.?(r.m, &fs, &outs, @intCast(n));
        if (!v.isOk()) {
            try testing.expect(v.code == .failed);
            return false;
        }

        var agreed: [prompts.len]u32 = undefined;
        r.rows = 0;
        for (c.who, fs[0..n], outs[0..n], agreed[0..n]) |u, *f, *out, *k| {
            const text = r.texts[u].ids[r.at[u]..r.texts[u].n];
            const own = (c.told.len == 0 and !c.wrong) or u == c.joins;
            const guessed: []const u32 = if (f.draft_ids.len > 0) f.draft_ids.slice() else if (own) r.texts[u].guesses[r.at[u]][0..@min(depth, f.accept_cap)] else if (c.wrong) &@as([depth]u32, @splat(banned)) else text[1..][0..@min(depth, f.accept_cap)];
            const most = for (guessed, 0..) |id, i| {
                if (std.mem.indexOfScalar(u32, stops, id) != null) break i;
            } else guessed.len;
            const usable = out.round.rows - 1;
            r.rows += out.round.rows;
            try testing.expect(usable <= most);
            // Of one request all are read, unless the host has timed what they cost.
            if (n == 1 and c.ms.len == 0) try testing.expectEqual(most, usable);
            if (c.reads) |want| try testing.expectEqual(want, usable);
            r.unlike += @intFromBool(out.round.rows != outs[0].round.rows);
            k.* = 0;
            while (k.* < usable and guessed[k.*] == text[1 + k.*]) k.* += 1;
            if (f.draft_ids.len == 0) {
                r.kept += k.*;
                r.refused += usable - k.*;
            }
            if (c.split) {
                var g = r.b.g.scope();
                defer g.deinit();
                try testing.expectEqual(1 + usable, out.round.n);
                try testing.expectEqualSlices(u32, guessed[0..usable], out.round.tokens[1..out.round.n]);
                const said = try r.best(&g, try g.adopt(.{ .ctx = out.logits.ctx }));
                try testing.expectEqual(out.round.n, said.len);
                for (said[0 .. k.* + 1], text[1..][0 .. k.* + 1]) |id, want| try testing.expectEqual(want, @as(u32, @intCast(id)));
            } else {
                try testing.expectEqual(k.*, out.round.accepted);
                try testing.expectEqual(k.* + 1, out.round.n);
                try testing.expectEqual(text[k.* + 1], out.round.next_token);
            }
            try testing.expectEqualSlices(u32, text[0 .. k.* + 1], out.round.tokens[0 .. k.* + 1]);
        }
        if (c.split) try testing.expect(hooks.finish_group.?(r.m, &slots, &agreed, &outs, @intCast(n)).isOk());
        for (c.who, outs[0..n], agreed[0..n]) |u, *out, k| {
            r.at[u] += 1 + k;
            try testing.expectEqual(r.at[u], out.round.position);
            for (r.caches[u].kv.entries) |*e| try testing.expect(e.offset >= r.at[u]);
            try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
        }
        return true;
    }

    /// The drafts behind the first `at` tokens, which the cache holds.
    fn guess(r: *Run, u: usize, at: usize) !void {
        var g = r.b.g.scope();
        defer g.deinit();
        const own = &r.m.rounds.?;
        const trail = own.trails.get(r.slots[u]).?;
        var history: [2]A = undefined;
        for (&history, own.d.facts.targets, trail.picks) |*h, layer, p| {
            const kv = r.caches[u].kv.entries[layer].key_view;
            const sh = ops.shape(kv);
            const picks = if (p) |x| try g.sliceAxis(x, 0, ops.shape(x)[0] - 1, ops.shape(x)[0]) else null;
            h.* = try drafter.history(&g, try g.reshape(kv, &.{ sh[2], sh[3] }), picks, @intCast(at));
        }
        const rows = ops.shape(trail.hidden)[0];
        const got = try drafter.draft(&own.d, &own.t, &g, &.{.{
            .past = @intCast(at),
            .hidden = try g.sliceAxis(trail.hidden, 0, rows - 1, rows),
            .history = &history,
        }}, try g.fromSlice(i32, &.{@intCast(r.texts[u].ids[at])}, &.{1}), depth);
        try ops.eval(got.ids);
        for (&r.texts[u].guesses[at], (mlx.mlx_array_data_int32(got.ids) orelse return error.NoData)[0..depth]) |*o, id| o.* = @intCast(id);
    }
};

/// One call of the host: rounds for the users `who`.
const Call = struct {
    who: []const usize,
    cap: u32 = depth,
    /// The host copies this many tokens for each of the first `copying` users, all but the fifth right.
    copied: usize = 0,
    copying: usize = 1,
    /// The host lets the first user have no drafts.
    mute: bool = false,
    /// This user has no drafts begun ahead, so nothing is told for it: it reads the drafter's own.
    joins: ?usize = null,
    stop: ?u32 = null,
    /// The host accepts the drafts itself.
    split: bool = false,
    /// The drafts begun behind the round before are changed for what the model will say, and the drafter is as sure of them: this round
    /// reads those.
    told: []const f32 = &.{},
    /// They are changed for a token that nobody says.
    wrong: bool = false,
    /// What the host has timed.
    ms: []const f32 = &.{},
    /// The drafts the round must read of each user, where the test can say.
    reads: ?u32 = null,
};

const everyone = blk: {
    var out: [prompts.len]usize = undefined;
    for (&out, 0..) |*u, i| u.* = i;
    break :blk out;
};
const all = everyone[0..16];

const calls = [_]Call{
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{0} },
    .{ .who = &.{ 2, 1 }, .cap = 3 },
    .{ .who = &.{1} },
    .{ .who = &.{1} },
    .{ .who = &.{ 1, 0, 2 }, .copied = 9 },
    .{ .who = &.{ 1, 0, 2 }, .split = true },
    .{ .who = &.{ 0, 2 }, .stop = spoken[0] },
    .{ .who = &.{ 0, 2 }, .stop = spoken[1], .split = true },
    .{ .who = &.{2}, .copied = 12 },
    .{ .who = &.{2}, .cap = 0 },
    .{ .who = &.{2} },
    .{ .who = &.{ 0, 1, 2 }, .split = true, .copied = 3 },
    .{ .who = &.{0}, .split = true },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 2, 0 }, .told = &.{1} },
    .{ .who = &.{ 0, 2 }, .told = &.{1}, .split = true },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 2, 1, 0 }, .told = &.{1}, .stop = spoken[0] },
    .{ .who = &.{ 0, 1, 2 } },
    .{ .who = &.{ 0, 1, 2 }, .told = &.{1}, .stop = spoken[1], .split = true },
    // One request goes by what the host has timed, if it has.
    .{ .who = &.{0} },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 11, 12, 13, 14, 15, 16, 17 }, .reads = depth },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 30, 50, 70, 90, 110, 130, 150 }, .reads = 0 },
    .{ .who = &.{0}, .told = &.{1}, .ms = &.{ 10, 11, 12, 100, 110, 120, 130, 140 }, .reads = 2 },
    // The most rows a round reads, then unlike ones.
    .{ .who = all },
    .{ .who = all, .told = &.{1}, .reads = depth },
    .{ .who = all, .split = true },
    .{ .who = all },
    .{ .who = all, .told = &.{ 0.99, 0.03, 0.6 } },
    .{ .who = all, .copied = 14 },
    .{ .who = &.{ 1, 0, 2 } },
    .{ .who = &.{ 1, 0, 2 }, .told = &.{ 0.99, 0.03, 0.6 }, .split = true },
};

/// The tiny model with the rigged head and drafter, the texts of the first `users` decoded, `most` tokens of each at most, and their prompts
/// read. `r` stays where it is: its caches' handles point into it.
fn open(r: *Run, b: *Bench, users: usize, most: usize) !void {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    const w = &m.base.weights;
    const tp = m.base.tp;
    const rows = @divExact(words, @as(usize, tp.world_size));
    const head = try gpa.alloc(f32, words * 64);
    defer gpa.free(head);
    @memset(head, 0);
    var heard: [words]f32 = @splat(0);
    for (spoken) |id| {
        fixture.fill(&.{id}, head[@as(usize, id) * 64 ..][0..64]);
        heard[id] = 1;
    }
    // Seldom the likeliest: a guess of it is always wrong.
    for (head[banned * 64 ..][0..64]) |*x| x.* /= 4;
    heard[banned] = 0;
    w.head.w = try b.g.fromSlice(f32, head[tp.rank * rows * 64 ..][0 .. rows * 64], &.{ @intCast(rows), 64 });
    // The driver shows its cache calls in a forward of its own.
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    m.rounds.?.t.head = w.head;
    const d = &m.rounds.?.d;
    d.correction.out.w = try b.g.mul(d.correction.out.w, try b.g.fromSlice(f32, heard[tp.rank * rows ..][0..rows], &.{ @intCast(rows), 1 }));
    // Rank 1 is less sure of the same drafts: how many rows a round reads must be rank 0's to say.
    if (tp.rank == 1) d.sure[0] = try b.g.mulScalar(d.sure[0], 0.2);

    var mask: [words]bool = @splat(false);
    mask[banned] = true;
    r.* = .{ .b = b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}), .users = users };
    try r.plain(most);
    for (0..users) |u| try r.enter(u);
    for (0..users) |u| try r.prompt(u);
}

fn rounds(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, all.len, 120);
    defer r.end();
    // Every call reads drafts.
    try r.trust();
    for (calls) |c| try testing.expect(try r.play(c));
    try testing.expect(r.kept > 0 and r.refused > 0 and r.unlike > 0);
    // Behind a plain step the first round begins no drafts, the next one does.
    try r.stepPlain(1);
    for (0..2) |begun| {
        try testing.expect(try r.play(.{ .who = &.{1} }));
        try testing.expectEqual(begun, r.begun(&.{1}));
    }
}

/// More requests than a kernel reads the caches of in one call, while they come and go.
fn crowd(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, everyone.len, 50);
    defer r.end();
    try r.trust();
    // The more there are, the fewer drafts each has; sure ones fill the round.
    for ([_]usize{ 17, 24, 32 }) |n| {
        const who = everyone[0..n];
        for ([_]bool{ true, false }) |split| try testing.expect(try r.play(.{ .who = who, .split = split }));
        for (who) |u| try testing.expectEqual(@min(depth, 128 / n), r.ahead(u));
        try testing.expect(try r.play(.{ .who = who, .told = &.{1} }));
        try testing.expectEqual(n + n * @min(depth, 128 / n), r.rows);
    }
    // Copies are longer than the drafter's blocks: with them a round reads as many rows as it may.
    try testing.expect(try r.play(.{ .who = &everyone, .told = &.{1}, .copied = 15, .copying = 12 }));
    try testing.expect(r.rows >= 192);
    // Twelve leave: the short blocks begun for all are read by the others. Then they are back, with drafts from two rounds.
    try r.tell(everyone[12..], &.{1}, true);
    try testing.expect(try r.play(.{ .who = everyone[12..], .wrong = true, .reads = 4 }));
    try testing.expectEqual(everyone.len, r.begun(&everyone));
    try testing.expect(try r.play(.{ .who = &everyone }));
    // One without drafts among 31 others, and beside them.
    try testing.expect(try r.play(.{ .who = &everyone, .mute = true }));
    try testing.expect(try r.play(.{ .who = &everyone, .mute = true, .split = true }));
    try testing.expect(try r.play(.{ .who = everyone[1..] }));
    try r.stepPlain(0);
    try testing.expectEqual(31, r.begun(everyone[1..]));
    try testing.expect(try r.play(.{ .who = everyone[1..], .told = &.{1}, .wrong = true }));
    try testing.expectEqual(31 + 31 * 4, r.rows);
    try testing.expect(try r.play(.{ .who = &everyone, .copied = 9 }));
    try testing.expect(r.kept > 0 and r.refused > 0 and r.unlike > 0);
}

/// Two groups that take turns beside one request that decodes plain: each reads the drafts begun for it.
fn keeps(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 5, 120);
    defer r.end();
    try r.trust();
    const groups = [_][]const usize{ &.{ 0, 1 }, &.{ 3, 2 } };
    for (groups) |who| try testing.expect(try r.play(.{ .who = who }));
    // Wrong drafts are read as they are, so none were made anew; then the drafter's own must be what it guesses for one alone.
    for ([_]bool{ true, false, true, false }) |wrong| {
        if (wrong) for (groups) |who| try r.tell(who, &.{1}, true);
        try r.stepPlain(4);
        for (groups) |who| {
            try testing.expectEqual(2, r.begun(who));
            try testing.expect(try r.play(.{ .who = who, .wrong = wrong, .reads = if (wrong) depth else null, .split = !wrong }));
            if (!wrong) try testing.expect(try r.play(.{ .who = who }));
        }
    }
    // One of each group: their drafts lie in unlike arrays.
    try r.tell(&.{ 1, 2 }, &.{1}, true);
    try testing.expect(try r.play(.{ .who = &.{ 1, 2 }, .wrong = true, .reads = depth }));
    // A copy that stays whole goes on, so no drafts are begun for it; the next round drafts for that request alone. Behind a refused token some are.
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 3 }));
    try testing.expectEqual(0, r.begun(&.{0}));
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .told = &.{1}, .wrong = true, .joins = 0 }));
    try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 9 }));
    try testing.expectEqual(2, r.begun(&.{ 0, 1 }));
    // One that decoded plain joins, and the others keep their drafts.
    try testing.expect(try r.play(.{ .who = &.{ 0, 4, 1 }, .told = &.{1}, .wrong = true, .joins = 4, .split = true }));
    try testing.expectEqual(0, r.begun(&.{ 0, 4, 1 }));
    // One leaves behind drafts begun for it, and the next request in its slot finds none.
    try testing.expectEqual(1, r.begun(&.{3}));
    const slot = r.slots[3];
    r.leave(3);
    try testing.expectEqual(0, r.begun(&.{3}));
    try r.enter(3);
    r.slots[3] = slot;
    try r.prompt(3);
    try testing.expectEqual(0, r.begun(&.{3}));
    try testing.expect(try r.play(.{ .who = &.{ 2, 3 }, .split = true }));
}

/// Drafts that are always wrong, then always right, behind a group's first round, which reads the drafter's own.
fn rests(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 4, 160);
    defer r.end();
    const own = &r.m.rounds.?;
    try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 } }));
    // Who comes or goes at the switch changes nothing for the others: the trial is for one more.
    for ([_][]const usize{ &.{ 0, 1, 2 }, &.{ 2, 0, 3, 1 } }, [_][]const usize{ &.{ 0, 2, 1 }, &.{ 3, 0, 1, 2 } }) |drafting, resting| {
        var tries: usize = 0;
        while (r.rest() == 0) : (tries += 1) {
            const begun = r.begun(drafting);
            try testing.expect(begun > 0 and tries < 8);
            try testing.expect(try r.play(.{ .who = drafting, .told = if (begun == drafting.len) &.{0.9} else &.{}, .wrong = begun == drafting.len }));
        }
        while (r.rest() > 0) {
            try testing.expectEqual(0, r.begun(resting));
            // Sampled rounds rest and count too. Only a greedy one begins drafts for the round behind it.
            try testing.expect(try r.play(.{ .who = resting, .reads = 0, .split = r.rest() % 2 == 0 }));
            if (own.records.get(r.slots[0]).?.rest != 16) continue;
            // One alone reads drafts all the same, and a group the host's copies.
            try testing.expect(try r.play(.{ .who = &.{1}, .reads = depth }));
            const at = r.at[0];
            try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .copied = 3 }));
            try testing.expectEqual(at + 4, r.at[0]);
            try testing.expectEqual(15, own.records.get(r.slots[0]).?.rest);
        }
    }
    for (0..4) |_| try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 }, .told = &.{1}, .reads = depth }));
    try testing.expectEqual(0, own.records.get(r.slots[0]).?.rest);
}

/// The plugin's forward, which fails once it has written its caches.
fn breaksOff(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const v = Host.served.forward(m, f, out);
    if (!v.isOk()) return v;
    for ([_]*abi.Array{ &out.hidden, &out.logits }) |x| {
        if (x.ctx != null) _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
        x.* = .{};
    }
    return .refuse(.failed, "broken off by the test");
}

fn broken(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 3, 120);
    defer r.end();
    const own = &r.m.rounds.?;
    for ([_]bool{ false, true }) |split| {
        try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 } }));
        const held = own.forward;
        own.forward = &breaksOff;
        try testing.expect(!try r.play(.{ .who = &.{ 0, 1 }, .split = split }));
        own.forward = held;
        // Rows no text has are in their caches: no round follows for them, in whatever company, and none that a rank could wait in.
        try testing.expect(r.caches[0].kv.entries[0].offset > r.at[0]);
        try testing.expect(!try r.play(.{ .who = &.{0} }));
        try testing.expect(!try r.play(.{ .who = &.{ 2, 1 } }));
        try testing.expect(!try r.play(.{ .who = &.{ 0, 1 }, .split = true }));
        // Who was not in it goes on.
        try testing.expect(try r.play(.{ .who = &.{2} }));
        // So does who begins again.
        for (0..2) |u| {
            r.leave(u);
            try r.enter(u);
            try r.prompt(u);
        }
        try r.trust();
        try testing.expect(try r.play(.{ .who = &.{ 2, 0, 1 } }));
        try testing.expect(try r.play(.{ .who = &.{ 0, 1, 2 }, .told = &.{1} }));
    }
}

test "hy41_tp: draft rounds of one request and of several commit what the model says a token at a time" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try rounds(&b);
}

test "hy41_tp: two ranks run the same draft rounds" {
    var p: Pair = .{ .job = &rounds };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: two ranks run the same draft rounds of 17, 24 and 32 requests that come and go" {
    var p: Pair = .{ .job = &crowd };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: a group whose drafts are always wrong goes on without the drafter, tries again and stays with drafts that are right" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try rests(&b);
}

test "hy41_tp: drafts begun ahead stay good while other requests take their steps" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try keeps(&b);
}

test "hy41_tp: two ranks keep the same drafts begun ahead while other requests take their steps" {
    var p: Pair = .{ .job = &keeps };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: two ranks rest from the drafter and come back in the same rounds" {
    var p: Pair = .{ .job = &rests };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: after a draft round that broke off, its requests are refused and the others go on" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try broken(&b);
}

test "hy41_tp: two ranks refuse alike after a draft round that broke off" {
    var p: Pair = .{ .job = &broken };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp: of two groups that take turns, only the one whose drafts do not pay rests" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    try open(&r, &b, 4, 120);
    defer r.end();
    const own = &r.m.rounds.?;
    for (r.slots[0..4], 0..) |slot, u| try own.records.put(own.a, slot, .{ .gain = .{ .read = 4e6, .kept = if (u < 2) 0 else 3e6, .rounds = 1e6 } });
    for (0..4) |k| {
        try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .reads = if (k > 0) 0 else null }));
        try testing.expectEqual(0, r.begun(&.{ 0, 1 }));
        try testing.expect(try r.play(.{ .who = &.{ 2, 3 } }));
        try testing.expectEqual(2, r.begun(&.{ 2, 3 }));
    }
}
