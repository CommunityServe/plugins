//! Draft rounds of the tiny model with the tiny drafter, called as the server calls them, against the same model decoding a token at a time.

const std = @import("std");
const kit = @import("mlx_serve");
const plugin = @import("../plugin.zig");
const reference = @import("reference_test.zig");
const fixture = @import("fixture.zig");
const drafter = @import("drafter.zig");
const gap = @import("gap.zig");
const forms = @import("forms.zig");
const start = @import("start.zig");
const fast = @import("fast/fast.zig");
const launch = @import("fast/launch.zig");
const five_test = @import("fast/five_test.zig");
const trunk = @import("trunk.zig");
const Pair = @import("pair_test.zig").Pair;
const indexer = @import("indexer.zig");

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
        var g = r.b.g.scope();
        defer g.deinit();
        return @intCast((try r.best(&g, try r.row(&g, u, ids)))[0]);
    }

    /// The last logits of a forward of `ids` as the server's serial path runs it, good as long as `g`.
    fn row(r: *Run, g: *ops.Graph, u: usize, ids: []const u32) !A {
        const c = &r.caches[u];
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
        return g.adopt(.{ .ctx = out.logits.ctx });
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

    /// Of the drafts begun ahead for user `u`, all from number `right` on become `id`.
    fn spoil(r: *Run, u: usize, right: usize, id: u32) !void {
        const x = &r.m.rounds.?.trails.getPtr(r.slots[u]).?.begun.?;
        var ids: [depth]i32 = undefined;
        for (&ids, 0..) |*o, k| o.* = @intCast(if (k < right) r.texts[u].ids[r.at[u] + 1 + k] else id);
        const n = r.ahead(u);
        _ = mlx.mlx_array_free(x.made.ids);
        x.made.ids = r.b.g.escape(try r.b.g.fromSlice(i32, ids[0..@intCast(n)], &.{ 1, n }));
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
        for (r.slots[0..r.users]) |slot| {
            const x = try own.records.getOrPutValue(own.a, slot, .{});
            x.value_ptr.* = .{ .gain = .{ .read = 4e6, .kept = 3e6, .rounds = 1e6 } };
            for (&x.value_ptr.others.values) |*o| o.gain = x.value_ptr.gain;
        }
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
        if (c.right) |x| try r.spoil(c.who[0], x[0], x[1]);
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
            const likely: []const u32 = if (f.draft_ids.len > 0) f.draft_ids.slice() else if (own) r.texts[u].guesses[r.at[u]][0..@min(depth, f.accept_cap)] else if (c.wrong) &@as([depth]u32, @splat(banned)) else text[1..][0..@min(depth, f.accept_cap)];
            var changed: [depth]u32 = @splat(0);
            if (c.right) |x| for (&changed, text[1..][0..depth], 0..) |*o, id, i| {
                o.* = if (i < x[0]) id else x[1];
            };
            const guessed = if (c.right != null) changed[0..@min(depth, f.accept_cap)] else likely;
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
            const later = trail.back - @as(c_int, @intCast(trail.rows));
            const picks = if (p) |x| try g.sliceAxis(x, 0, ops.shape(x)[0] - later - 1, ops.shape(x)[0] - later) else null;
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
    /// With `told`, of one user: so many of the drafts are what the model will say, the others this token.
    right: ?struct { usize, u32 } = null,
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
    // At 17 requests the last eight guesses alone would open another tile. Even a confidence of one can miss.
    for ([_]usize{ 17, 24, 32 }) |n| {
        const who = everyone[0..n];
        for ([_]bool{ true, false }) |split| try testing.expect(try r.play(.{ .who = who, .split = split }));
        for (who) |u| try testing.expectEqual(@min(depth, 128 / n), r.ahead(u));
        try testing.expect(try r.play(.{ .who = who, .told = &.{1} }));
        const want = if (n == 17) 128 else n + n * @min(depth, 128 / n);
        try testing.expectEqual(want, r.rows);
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

/// Which layers of one cache were appended to, in order.
const Appends = struct {
    var inner: *const abi.CacheOps = undefined;
    /// Not a local: the other rank may still hold it when this one goes on.
    var table: abi.CacheOps = undefined;
    var watched: abi.Handle = undefined;
    var layers: [32]u32 = undefined;
    var n: usize = 0;

    fn note(cache: abi.Handle, layer: u32) void {
        if (cache != watched or n == layers.len) return;
        layers[n] = layer;
        n += 1;
    }

    fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        note(cache, layer);
        return inner.append(cache, layer, k, v, keep, s, out);
    }

    fn appendRing(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, window: u32, ring: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        note(cache, layer);
        return inner.append_ring(cache, layer, k, v, keep, window, ring, s, out);
    }
};

/// What `steps` leaves of each rank: the users' caches, and the first user's count of its plain steps at the end of each part.
const Left = struct {
    var caches: [2]u64 = undefined;
    var tallies: [2][7]start.Tally = undefined;
    /// What the drafter would have read behind the plain steps before its first drafts: the target's row and its layers' picks.
    var trails: [2]u64 = undefined;

    fn trail(r: *Run, h: *std.hash.Wyhash) !void {
        const t = r.m.rounds.?.trails.get(r.slots[0]) orelse return error.NoTrail;
        var g = r.b.g.scope();
        defer g.deinit();
        for ([_]?A{ t.hidden, t.picks[0], t.picks[1] }) |x| {
            h.update(&.{@intFromBool(x != null)});
            const rows = try g.contiguous(x orelse continue);
            try ops.eval(rows);
            h.update((mlx.mlx_array_data_uint8(rows) orelse return error.NoData)[0 .. mlx.mlx_array_size(rows) * mlx.mlx_array_itemsize(rows)]);
        }
    }

    /// How many layers the steps began early.
    var layers: [2]u32 = undefined;

    fn hash(r: *Run) !u64 {
        var h: std.hash.Wyhash = .init(0);
        var g = r.b.g.scope();
        defer g.deinit();
        for (r.caches[0..r.users]) |*c| for (c.kv.entries) |*e| for ([_]A{ e.keys, e.values }) |x| {
            // The drafter's layers have none before its first pass.
            h.update(&.{@intFromBool(x.ctx != null)});
            if (x.ctx == null) continue;
            const sh = ops.shape(x);
            const rows = try g.contiguous(try g.slice(x, &.{ 0, 0, 0, 0 }, &.{ sh[0], sh[1], @intCast(e.offset - e.base), sh[3] }));
            try ops.eval(rows);
            h.update(std.mem.asBytes(&e.offset));
            h.update((mlx.mlx_array_data_uint8(rows) orelse return error.NoData)[0 .. mlx.mlx_array_size(rows) * mlx.mlx_array_itemsize(rows)]);
        };
        return h.final();
    }
};

/// The counts of user `u`'s plain steps alone.
fn counts(r: *Run, u: usize) start.Tally {
    const t = (r.m.rounds.?.records.get(r.slots[u]) orelse return .{}).tally;
    return .{ .steps = t.steps, .begun = t.begun, .taken = t.taken };
}

fn layersOf(r: *Run, u: usize) u32 {
    return if (r.m.rounds.?.records.get(r.slots[u])) |x| x.tally.layers else 0;
}

/// The token behind `id` at user `u`'s end, by a step of the plugin's or by a plain forward. The cache is cut back.
fn behind(r: *Run, u: usize, id: u32, steps_it: bool) !u32 {
    const said = if (steps_it) try stepped(r, u, id) else try r.say(u, &.{id});
    try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
    return said;
}

/// `behind` a step of the plugin's, and user `u` goes on from there.
fn next(r: *Run, u: usize, id: u32) !u32 {
    return nextOf(r, u, id, null);
}

fn nextOf(r: *Run, u: usize, id: u32, dice: ?*Dice) !u32 {
    const said = try steppedOf(r, u, id, dice);
    r.at[u] += 1;
    try r.caches[u].kv.truncate(r.at[u], r.b.g.s);
    return said;
}

fn stepped(r: *Run, u: usize, id: u32) !u32 {
    return steppedOf(r, u, id, null);
}

fn steppedOf(r: *Run, u: usize, id: u32, dice: ?*Dice) !u32 {
    var out: abi.ForwardOut = .{};
    var f: abi.Forward = .{
        .mode = .decode,
        .rows = 1,
        .tokens = .of(&.{id}),
        .slots = .of(r.slots[u..][0..1]),
        .positions = .of(&.{@intCast(r.at[u])}),
        .caches = .of(&.{r.caches[u].slot.handle()}),
        .cache_ops = Host.real,
        .suppress_mask = .{ .ctx = r.mask.ctx },
        .settles_round = true,
    };
    if (comptime start.samples) if (dice) |d| {
        f.sampler = &.{ .ctx = d, .pick = &Dice.pick };
        try testing.expect(hooks.step(r.m, &f, &out).isOk());
        return out.round.next_token;
    };
    try testing.expect(hooks.step(r.m, &f, &out).isOk());
    return out.round.next_token;
}

/// A sampler like the server's: its mask, a temperature, a key of its own for each draw. As the server's on rank 1 it only names the least
/// likely token.
const Dice = struct {
    mask: A,
    s: mlx.mlx_stream,
    rank: u32,
    draws: u64 = 0,

    /// The draw from `logits`, by whoever asks.
    fn throw(d: *Dice, g: *ops.Graph, logits: A) !A {
        const row = try g.where(d.mask, try g.scalar(-std.math.inf(f32), .float32), try g.reshape(logits, &.{ 1, -1 }));
        var key = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_key(&key, 7 + d.draws));
        d.draws += 1;
        var id = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_random_categorical(&id, try g.mulScalar(row, 1.0 / 0.7), -1, try g.adopt(key), d.s));
        return g.adopt(id);
    }

    /// The serial path's token: `throw`, waited for.
    fn read(d: *Dice, g: *ops.Graph, logits: A) !u32 {
        const x = try g.astype(try d.throw(g, logits), .int32);
        try ops.eval(x);
        return @intCast((mlx.mlx_array_data_int32(x) orelse return error.NoData)[0]);
    }

    fn pick(ctx: *anyopaque, logits: abi.Array, id: *abi.Array) callconv(.c) abi.Verdict {
        const d: *Dice = @ptrCast(@alignCast(ctx));
        const x: A = .{ .ctx = logits.ctx };
        if (mlx.arrayIsAvailable(x)) return .refuse(.failed, "the step waited for its logits");
        var g: ops.Graph = .init(gpa, d.s);
        defer g.deinit();
        const got = (if (d.rank == 0) d.throw(&g, x) else g.argmax(g.mulScalar(x, -1) catch return .refuse(.failed, "rank 1"), -1, false)) catch |e| return .named(.failed, @errorName(e));
        id.* = .{ .ctx = g.escape(got).ctx };
        return .ok;
    }
};

/// What a job of `Drawn` runs, and what each rank saw.
const Drawn = struct {
    const n = 40;
    var sampled: bool = true;
    var tallies: [2]start.Tally = undefined;

    /// One request token by token as the server's serial path runs it, then again by the plugin's steps: the same words and caches.
    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 2, 40);
        defer r.end();
        const rank = r.m.base.tp.rank;
        var want: [n]u32 = undefined;
        var caches: u64 = undefined;
        for (0..2) |k| {
            if (k == 1) {
                r.leave(0);
                try r.enter(0);
                try r.prompt(0);
            }
            // The serial path draws on rank 0 alone too, but here nobody sends rank 1 the token.
            var dice: Dice = .{ .mask = r.mask, .s = b.g.s, .rank = if (k == 0) 0 else rank };
            var id = r.texts[0].ids[prompts[0]];
            for (&want) |*w| {
                if (k == 1) {
                    id = try nextOf(&r, 0, id, if (sampled) &dice else null);
                    try testing.expectEqual(w.*, id);
                    continue;
                }
                var g = r.b.g.scope();
                defer g.deinit();
                const row = try r.row(&g, 0, &.{id});
                id = if (sampled) try dice.read(&g, row) else @intCast((try r.best(&g, row))[0]);
                r.at[0] += 1;
                w.* = id;
            }
            if (k == 0) caches = try Left.hash(&r) else try testing.expectEqual(caches, try Left.hash(&r));
        }
        tallies[rank] = counts(&r, 0);
        var unlikes: usize = 0;
        for (want[1..], want[0 .. n - 1]) |x, y| unlikes += @intFromBool(x != y);
        if (sampled) try testing.expect(unlikes > n / 2);
    }
};

/// Plain steps that the plugin runs itself, and all that can come in place of the one it has begun. Each token is checked by `play`.
fn steps(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 3, 160);
    defer r.end();
    const own = &r.m.rounds.?;
    const rank = r.m.base.tp.rank;
    const left = &Left.tallies[rank];
    const tally = struct {
        fn of(x: *Run) start.Tally {
            return counts(x, 0);
        }
    }.of;
    const alone: Call = .{ .who = &.{0}, .cap = 0 };
    // Past the window's rows, and past where the indexed layers begin to pick groups.
    var read: std.hash.Wyhash = .init(0);
    for (0..48) |_| {
        try testing.expect(try r.play(alone));
        try Left.trail(&r, &read);
    }
    // The last of them picked groups in both layers.
    for (own.trails.get(r.slots[0]).?.picks) |x| try testing.expect(x != null);
    left[0] = tally(&r);
    Left.layers[rank] = layersOf(&r, 0);
    // What the step in the middle of them appends to, in order.
    if (rank == 0) {
        const real = Host.real.?;
        Appends.table = real.*;
        Appends.table.append = &Appends.append;
        Appends.table.append_ring = &Appends.appendRing;
        Appends.inner = real;
        Appends.watched = r.caches[0].slot.handle();
        Appends.n = 0;
        Host.real = &Appends.table;
        defer Host.real = real;
        try testing.expect(try r.play(alone));
    } else try testing.expect(try r.play(alone));
    // A second user's step, then a step of both together.
    try testing.expect(try r.play(.{ .who = &.{1}, .cap = 0 }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    try testing.expect(try r.play(.{ .who = &.{ 1, 0 }, .cap = 0 }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[1] = tally(&r);
    // A plain forward, as a server without the hook runs it.
    try r.stepPlain(0);
    for (0..2) |_| try testing.expect(try r.play(alone));
    try Left.trail(&r, &read);
    Left.trails[rank] = read.final();
    left[2] = tally(&r);
    // The request drafts from here on, its first drafts from what a plain step left; then it rests again.
    for (0..3) |_| try testing.expect(try r.play(.{ .who = &.{0} }));
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[3] = tally(&r);
    // A stop: nothing is held for a step that does not come. A host that goes on all the same gets its token.
    try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0, .stop = r.texts[0].ids[r.at[0] + 1] }));
    try testing.expect(own.begun == null);
    for (0..2) |_| try testing.expect(try r.play(alone));
    left[4] = tally(&r);
    // Other tokens than the one that was picked.
    for ([_]u32{ 3, 90, 200 }) |id| {
        if (id == r.texts[0].ids[r.at[0]]) continue;
        try testing.expect(try r.play(alone));
        const got = try behind(&r, 0, id, true);
        try testing.expectEqual(try behind(&r, 0, id, false), got);
    }
    left[5] = tally(&r);
    // Cancelled with a step begun, and the slot's next request.
    try testing.expect(try r.play(alone));
    r.leave(0);
    try testing.expect(own.begun == null);
    try r.enter(0);
    try r.prompt(0);
    for (0..5) |_| try testing.expect(try r.play(alone));
    left[6] = tally(&r);
    Left.caches[rank] = try Left.hash(&r);
}

/// A long text whose plain steps let the windows' ring caches drop rows.
const Wraps = struct {
    const n_steps = 24;
    var said: [2][n_steps]u32 = undefined;
    var caches: [2]u64 = undefined;
    var ran: [2]start.Tally = undefined;
    var layers: [2]u32 = undefined;

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 1, 2);
        defer r.end();
        r.leave(0);
        try r.enter(0);
        const c = &r.caches[0];
        const entry = &c.kv.entries[2];
        const rank = r.m.base.tp.rank;
        var ids: [1024]u32 = undefined;
        for (&ids, 0..) |*id, k| id.* = @intCast((k * 37 + 11) % 240);
        var id: u32 = undefined;
        for ([_]usize{ 1024, 1024, 100 }) |n| id = try r.say(0, ids[0..n]);
        // Up to ten rows before the buffer is full.
        const free = @as(usize, @intCast(ops.shape(entry.keys)[2])) - (entry.offset - entry.base);
        if (free > 10) id = try r.say(0, ids[0..@min(free - 10, ids.len)]);
        r.at[0] = c.kv.step;
        const before = entry.base;
        for (&said[rank]) |*o| {
            id = try next(&r, 0, id);
            o.* = id;
        }
        try testing.expect(entry.base > before);
        Wraps.caches[rank] = try Left.hash(&r);
        ran[rank] = counts(&r, 0);
        Wraps.layers[rank] = layersOf(&r, 0);
    }
};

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

test "hy41_tp lossless: two ranks draft with a pack cut for them without loss, the drafter's matrices in BF16" {
    var p: Pair = .{ .job = &rounds };
    try p.open(.{ .released = true, .rounded = true, .drafts = true, .lossless = true }, .{ 0, 1 });
    defer p.close();
    // This fixture gives just 40 and 205 nonzero corrections. Separate their draft scores:
    // on the Mac CPU, rounding a BF16 block alone or in a batch could reverse their order.
    // Only the drafter on the second rank changes. The target and all exact checks stay the same.
    const b = &p.ranks[1];
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    const out = &m.rounds.?.d.correction.out;
    out.w = try b.g.mulScalar(out.w, 1.0625);
    try p.both();
}

test "hy41_tp: plain steps begun behind the one before say the same, whatever comes in place of the next" {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    defer trunk.submits = true;
    var caches: [2]u64 = undefined;
    // First with nothing handed over before the host asks, then with every fourth layer.
    for ([_]bool{ false, false, true }, 0..) |early, i| {
        setLayers(if (early) start.most_layers else 0);
        trunk.submits = i > 0;
        var p: Pair = .{ .job = &steps };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        if (!early) {
            if (i == 0) caches = Left.caches else try testing.expectEqualDeep(caches, Left.caches);
            for (Left.tallies) |x| for (x, [_]u32{ 48, 53, 55, 57, 60, 66, 5 }) |t, n| try testing.expectEqualDeep(start.Tally{ .steps = n }, t);
            continue;
        }
        try testing.expectEqualDeep(caches, Left.caches);
        for (Left.layers) |n| try testing.expectEqual(start.most_layers, n);
        for (Left.tallies) |x| for (x, [_]start.Tally{
            .{ .steps = 48, .begun = 48, .taken = 47 },
            // One goes to the watched step, one to each second step behind another call.
            .{ .steps = 53, .begun = 53, .taken = 50 },
            .{ .steps = 55, .begun = 55, .taken = 51 },
            .{ .steps = 57, .begun = 57, .taken = 52 },
            .{ .steps = 60, .begun = 60, .taken = 54 },
            .{ .steps = 66, .begun = 66, .taken = 55 },
            .{ .steps = 5, .begun = 5, .taken = 4 },
        }) |got, want| try testing.expectEqualDeep(want, got);
        try expectAppends(start.most_layers);
    }
}

/// How many layers a test's plain steps begin; null: none early.
fn setLayers(n: ?u32) void {
    start.layers = n orelse 0;
}

fn unsetLayers() void {
    start.layers = start.most_layers;
}

/// What the watched step of `steps` appends to: its own layers, the rows of the `n` begun ones for good, then the `n` of the next step. No
/// hand-over comes between the middle of six layers and the last one: the late rows go with the last row.
fn expectAppends(n: usize) !void {
    var want: [4 * fixture.layers]u32 = undefined;
    var len: usize = 0;
    for ([_][2]usize{ .{ n, fixture.layers }, .{ 0, n }, .{ 0, n } }) |of| for (of[0]..of[1]) |i| {
        want[len] = @intCast(i);
        len += 1;
    };
    try testing.expectEqualSlices(u32, want[0..len], Appends.layers[0..Appends.n]);
}

/// `layers` begun ahead against a run that begins nothing early. `rows`: from the five rows in MLX's operations. They are the step's own, or
/// a begun step would say something else.
fn aheadSame(layers: u32, rows: bool) !void {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    defer fast.five.steps = fast.five.kernels;
    if (rows) fast.five.steps = five_test.operations;
    var caches: @TypeOf(Left.caches) = undefined;
    var trails: @TypeOf(Left.trails) = undefined;
    for ([_]?u32{ null, layers }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        five_test.entered = 0;
        var p: Pair = .{ .job = &steps };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        try testing.expectEqual(rows, five_test.entered > 0);
        if (n == null) {
            caches = Left.caches;
            trails = Left.trails;
            continue;
        }
        try testing.expectEqualDeep(caches, Left.caches);
        try testing.expectEqualDeep(trails, Left.trails);
        for (Left.tallies, Left.layers) |x, got| {
            try testing.expectEqual(layers, got);
            for (x, [_][2]u32{ .{ 48, 47 }, .{ 53, 50 }, .{ 55, 51 }, .{ 57, 52 }, .{ 60, 54 }, .{ 66, 55 }, .{ 5, 4 } }) |t, want| {
                try testing.expectEqualDeep(start.Tally{ .steps = want[0], .begun = want[0], .taken = want[1] }, t);
            }
        }
        try expectAppends(layers);
    }
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 1 layer" {
    try aheadSame(1, false);
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 2 layers" {
    try aheadSame(2, false);
}

test "hy41_tp ahead: with 1 to 4 layers begun two ranks say the same and leave the same caches, whatever comes in place of the next step: 4 layers" {
    try aheadSame(4, false);
}

test "hy41_tp ahead: from the five rows too two ranks say what they say without a lead, and leave the same caches: 1 layer" {
    try aheadSame(1, true);
}

test "hy41_tp ahead: from the five rows too two ranks say what they say without a lead, and leave the same caches: 4 layers" {
    try aheadSame(4, true);
}

test "hy41_tp ahead: one machine alone begins 1 to 4 layers and says the same" {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    var caches: u64 = undefined;
    for ([_]?u32{ null, 1, 2, 4 }) |n| {
        setLayers(n);
        var b: Bench = undefined;
        try b.open(.{ .drafts = true }, null, null);
        defer b.close();
        try steps(&b);
        if (n == null) caches = Left.caches[0] else try testing.expectEqual(caches, Left.caches[0]);
        try testing.expectEqual(n orelse 0, Left.layers[0]);
        try testing.expectEqual(@as(u32, if (n == null) 0 else 47), Left.tallies[0][0].taken);
    }
}

/// Each of `layers` begun ahead past the windows' ends against a run that begins nothing early.
fn ringsSame(layers: []const u32) !void {
    if (!start.hooked) return error.SkipZigTest;
    defer unsetLayers();
    var said: @TypeOf(Wraps.said) = undefined;
    var caches: [2]u64 = undefined;
    for (0..layers.len + 1) |i| {
        const n: ?u32 = if (i == 0) null else layers[i - 1];
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var p: Pair = .{ .job = &Wraps.job };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        if (n) |x| {
            try testing.expectEqualDeep(said, Wraps.said);
            try testing.expectEqualDeep(caches, Wraps.caches);
            for (Wraps.ran, Wraps.layers) |t, got| {
                try testing.expectEqualDeep(start.Tally{ .steps = Wraps.n_steps, .begun = Wraps.n_steps, .taken = Wraps.n_steps - 1 }, t);
                try testing.expectEqual(x, got);
            }
        } else {
            said = Wraps.said;
            caches = Wraps.caches;
        }
    }
}

test "hy41_tp ahead: the windows' rings drop rows inside begun layers, and the words and caches stay the same: up to 2 layers" {
    try ringsSame(&.{ 1, 2 });
}

test "hy41_tp ahead: the windows' rings drop rows inside begun layers, and the words and caches stay the same: 4 layers" {
    try ringsSame(&.{4});
}

/// Plain rounds of groups that begin the next one (`Rounds.goesOnPlain`), and all that can come in place of it.
const Led = struct {
    var caches: [2]u64 = undefined;
    var counted: [2]gap.Count = undefined;
    var seen: [2]u64 = undefined;
    const groups = [_][]const usize{ &.{ 0, 1 }, &.{ 0, 1, 2 }, &.{ 2, 0, 3, 1 }, everyone[0..8] };

    /// Greedy: each word is checked by `play`.
    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 9, 150);
        defer r.end();
        const own = &r.m.rounds.?;
        for (groups) |who| {
            const plain: Call = .{ .who = who, .cap = 0 };
            for (0..9) |_| try testing.expect(try r.play(plain));
            // One of them alone, then somebody else.
            try testing.expect(try r.play(.{ .who = who[1..2], .cap = 0 }));
            for (0..2) |_| try testing.expect(try r.play(plain));
            try testing.expect(try r.play(.{ .who = &.{8}, .cap = 0 }));
            for (0..2) |_| try testing.expect(try r.play(plain));
            // The host's copies.
            try testing.expect(try r.play(.{ .who = who, .cap = 0, .copied = 3 }));
            try testing.expect(try r.play(plain));
            // A prompt between two rounds.
            r.leave(8);
            try r.enter(8);
            try r.prompt(8);
            for (0..2) |_| try testing.expect(try r.play(plain));
            // One stops, and the others go on without it; then it is back.
            try testing.expect(try r.play(.{ .who = who, .cap = 0, .stop = r.texts[who[0]].ids[r.at[who[0]] + 1] }));
            try testing.expect(try r.play(.{ .who = who[1..], .cap = 0 }));
            try testing.expect(try r.play(plain));
            // All rest from the drafter: as many rounds without drafts, and the one behind them reads some again.
            for (who) |u| own.records.getPtr(r.slots[u]).?.rest = 5;
            while (r.rest() > 0) try testing.expect(try r.play(.{ .who = who, .reads = 0 }));
            try testing.expect(own.begun == null);
            try testing.expect(try r.play(.{ .who = who }));
            for (0..2) |_| try testing.expect(try r.play(plain));
        }
        // One leaves with a round begun, and the next request in its slot.
        r.leave(0);
        try testing.expect(own.begun == null);
        try r.enter(0);
        try r.prompt(0);
        for (0..3) |_| try testing.expect(try r.play(.{ .who = groups[1], .cap = 0 }));
        caches[r.m.base.tp.rank] = try Left.hash(&r);
        counted[r.m.base.tp.rank] = own.counts.all;
    }

    /// Drawn: the coins hang on the seed and the place alone, so the words are those of a run that begins nothing early.
    fn drawn(b: *Bench) !void {
        const temps = [_]f32{ 0.7, 1, 0, 0.35, 0.5, 1 };
        var r: Run = undefined;
        try open(&r, b, temps.len, 1);
        defer r.end();
        const own = &r.m.rounds.?;
        var h: std.hash.Wyhash = .init(0);
        for ([_]usize{ 2, 4, 6 }) |n| for (0..14) |turn| {
            // The last of them rest; before that nobody may draft.
            const rests_now = turn >= 7;
            if (turn == 7) for (r.slots[0..n]) |slot| {
                (try own.records.getOrPutValue(own.a, slot, .{})).value_ptr.rest = 7;
            };
            var fs: [temps.len]abi.Forward = undefined;
            var outs: [temps.len]abi.ForwardOut = @splat(.{});
            var handles: [temps.len]abi.Handle = undefined;
            var pos: [temps.len]u32 = undefined;
            for (fs[0..n], 0..) |*f, u| {
                handles[u] = r.caches[u].slot.handle();
                pos[u] = @intCast(r.at[u]);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .settles_round = true,
                    .cache_ops = Host.real,
                    .slots = .of(r.slots[u..][0..1]),
                    .caches = .of(handles[u..][0..1]),
                    .tokens = .of(r.texts[u].ids[r.at[u]..][0..1]),
                    .positions = .of(pos[u..][0..1]),
                    .accept_cap = if (rests_now) depth else 0,
                    .draft_temperature = temps[u],
                    .draft_seed = std.hash.Wyhash.hash(turn, std.mem.asBytes(&u)),
                    .suppress_mask = .{ .ctx = r.mask.ctx },
                };
            }
            try testing.expect(hooks.step_group.?(r.m, &fs, &outs, @intCast(n)).isOk());
            for (outs[0..n], 0..) |*out, u| {
                try testing.expectEqual(1, out.round.rows);
                h.update(std.mem.asBytes(&out.round.next_token));
                r.at[u] += 1;
                r.texts[u].ids[r.at[u]] = out.round.next_token;
                try r.caches[u].kv.truncate(r.at[u], b.g.s);
            }
        };
        caches[r.m.base.tp.rank] = try Left.hash(&r);
        counted[r.m.base.tp.rank] = own.counts.all;
        seen[r.m.base.tp.rank] = h.final();
    }

    fn same(what: *const fn (*Bench) anyerror!void, pair: bool, plain: u64, led: u64) !void {
        defer unsetLayers();
        const ranks: usize = if (pair) 2 else 1;
        var want: [2]u64 = undefined;
        var words_of: [2]u64 = undefined;
        for ([_]?u32{ null, 1, start.most_layers }) |layers| {
            errdefer std.debug.print("{?d} layers, counted {any}\n", .{ layers, counted[0..ranks] });
            setLayers(layers);
            forms.agreed = true;
            seen = @splat(0);
            if (pair) {
                var p: Pair = .{ .job = what };
                try p.open(.{ .drafts = true }, null);
                defer p.close();
                forms.agreed = true;
                try p.both();
                try testing.expectEqualDeep(counted[0], counted[1]);
                try testing.expectEqual(seen[0], seen[1]);
            } else {
                var b: Bench = undefined;
                try b.open(.{ .drafts = true }, null, null);
                defer b.close();
                try what(&b);
            }
            if (layers == null) {
                want = caches;
                words_of = seen;
                try testing.expectEqual([2]u64{ 0, 0 }, .{ counted[0].plain, counted[0].led });
                continue;
            }
            try testing.expectEqual([2]u64{ plain, led }, .{ counted[0].plain, counted[0].led });
            try testing.expectEqualSlices(u64, want[0..ranks], caches[0..ranks]);
            try testing.expectEqualSlices(u64, words_of[0..ranks], seen[0..ranks]);
        }
    }
};

// A group begins 25 rounds in `job`, that of two 24 (one of them alone is no group), and takes 18: what came between let the others go. Then 3 and 2.
test "hy41_tp led: plain rounds of 2 to 8 requests begun behind the one before say the same and leave the same caches on two ranks, whatever comes between" {
    try Led.same(&Led.job, true, 102, 74);
}

test "hy41_tp led: so do those of one machine alone" {
    try Led.same(&Led.job, false, 102, 74);
}

test "hy41_tp led: drawn rounds without drafts draw the same words behind layers begun early" {
    try Led.same(&Led.drawn, true, 39, 39);
}

/// Plain rounds of 2, then of 4 requests over a link that runs when MLX evaluates it, beside a rank that hands in what this one does: what they say
/// and leave with nothing begun, against 1 and 2 layers begun. On the GPU at the release's widths.
fn ledLinked(gpu: bool, rank: u32) !void {
    const Later = @import("pair_test.zig").Later;
    defer unsetLayers();
    const users = 4;
    const turns = 12;
    const link: kit.abi.plugin.DistOps = .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
    const pack: fixture.Format = .{ .bits = 4, .released = true, .wide = gpu, .drafts = true };
    var said: [2][2 * turns][users]u32 = @splat(@splat(@splat(0)));
    var want: u64 = undefined;
    for ([_]?u32{ null, 1, 2 }) |layers| {
        errdefer std.debug.print("rank {d}, {?d} layers\n", .{ rank, layers });
        setLayers(layers);
        var b: Bench = undefined;
        if (gpu) try b.openOn(mlx.gpuStream(), pack, &link, null) else try b.open(pack, &link, null);
        defer b.close();
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        var first = try reference.newCache();
        defer first.deinit();
        _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
        var mask: [words]bool = @splat(false);
        mask[banned] = true;
        var r: Run = .{ .b = &b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}), .users = users };
        var here: usize = 0;
        defer for (0..here) |u| r.leave(u);
        var ids: [512]u32 = undefined;
        var word: [users]u32 = undefined;
        for (&word, 0..) |*o, u| {
            try r.enter(u);
            here += 1;
            if (gpu) r.caches[u].kv.reserve(2560 + 256);
            for (&ids, 0..) |*id, k| id.* = @intCast((k * (37 + 2 * u) + 11) % 240);
            for (0..if (gpu) 5 else 1) |_| o.* = try r.say(u, ids[0 .. (if (gpu) ids.len else 96) - 7 * u]);
            r.at[u] = r.caches[u].kv.step;
        }
        const before = m.rounds.?.counts.all;
        const now = &said[@intFromBool(layers != null)];
        const declined = @import("declined.zig").seen(.engram_gate);
        declined.* = .{};
        const gate = &@import("fast/engram.zig").gate_kernel;
        gate.handle = null;
        for (now, 0..) |*by, i| {
            const n: usize = if (i < turns) 2 else users;
            // The host may go on with another token than the one picked.
            if (i % turns == 7) word[1] = (word[1] + 1) % banned;
            var at: [users]u32 = undefined;
            var handles: [users]abi.Handle = undefined;
            var fs: [users]abi.Forward = undefined;
            var outs: [users]abi.ForwardOut = @splat(.{});
            for (fs[0..n], 0..) |*f, u| {
                at[u] = @intCast(r.at[u]);
                handles[u] = r.caches[u].slot.handle();
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(word[u..][0..1]),
                    .slots = .of(r.slots[u..][0..1]),
                    .positions = .of(at[u..][0..1]),
                    .caches = .of(handles[u..][0..1]),
                    .cache_ops = Host.real,
                    .accept_cap = 0,
                    .suppress_mask = .{ .ctx = r.mask.ctx },
                    .settles_round = true,
                };
            }
            try testing.expect(hooks.step_group.?(m, &fs, &outs, @intCast(n)).isOk());
            for (outs[0..n], 0..) |*out, u| {
                try testing.expectEqual(1, out.round.rows);
                word[u] = out.round.next_token;
                by[u] = word[u];
                r.at[u] += 1;
                try r.caches[u].kv.truncate(r.at[u], b.g.s);
            }
        }
        const left = try Left.hash(&r);
        // The Engram tables of a round ask for their one launch, which declines without a GPU.
        if (gpu) try testing.expect(gate.handle != null) else try testing.expect(declined.why.count() > 0);
        const after = m.rounds.?.counts.all;
        // All begin one. The first of each size finds none for its requests, and the one with another token lets its own go.
        try testing.expectEqual([2]u64{ if (layers == null) 0 else 2 * turns, if (layers == null) 0 else 2 * (turns - 2) }, .{ after.plain - before.plain, after.led - before.led });
        if (layers == null) {
            want = left;
            continue;
        }
        try testing.expectEqualDeep(said[0], said[1]);
        try testing.expectEqual(want, left);
    }
}

test "hy41_tp led: over a link that runs late groups say the same and leave the same caches with 1 and 2 layers begun, on either rank" {
    for (0..2) |rank| try ledLinked(false, @intCast(rank));
}

test "hy41_tp led: gpu, so they do at the release's widths" {
    try @import("fast/testkit.zig").needNax();
    for (0..2) |rank| try ledLinked(true, @intCast(rank));
}

/// Plain steps behind `past` tokens at the release's widths, on the GPU: the words, then the caches. Step `wrong` reads another token than the one
/// picked. `crossed`: of the steps' sums.
fn wideSteps(b: *Bench, past: usize, said: []u32, wrong: ?usize, crossed: ?*Crossed) !u64 {
    return wideStepsOf(b, past, said, wrong, crossed, .greedy);
}

/// `how`: the plugin's greedy steps, its steps with the host's sampler, or forwards with that sampler behind each.
fn wideStepsOf(b: *Bench, past: usize, said: []u32, wrong: ?usize, crossed: ?*Crossed, how: enum { greedy, sampled, serial }) !u64 {
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    var mask: [words]bool = @splat(false);
    mask[banned] = true;
    var r: Run = .{ .b = b, .m = m, .mask = try b.g.fromSlice(bool, &mask, &.{words}), .users = 1 };
    try r.enter(0);
    defer r.leave(0);
    const c = &r.caches[0];
    c.kv.reserve(past + 64);
    var ids: [512]u32 = undefined;
    for (&ids, 0..) |*id, k| id.* = @intCast((k * 37 + 11) % 240);
    var id: u32 = undefined;
    for (0..past / ids.len) |_| id = try r.say(0, &ids);
    r.at[0] = c.kv.step;
    const before: Crossed = .now();
    var dice: Dice = .{ .mask = r.mask, .s = b.g.s, .rank = 0 };
    for (said, 0..) |*o, i| {
        const from = if (wrong == i) (id + 1) % banned else id;
        if (how == .serial) {
            var g = b.g.scope();
            defer g.deinit();
            id = try dice.read(&g, try r.row(&g, 0, &.{from}));
        } else id = try nextOf(&r, 0, from, if (how == .sampled) &dice else null);
        o.* = id;
    }
    if (crossed) |n| n.* = Crossed.now().since(before);
    return Left.hash(&r);
}

test "hy41_tp gpu one row: at the release's widths the kernels say the same words and leave the same caches with 1 and 2 layers begun" {
    if (!start.hooked) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    defer unsetLayers();
    var said: [2][40]u32 = undefined;
    var caches: u64 = undefined;
    for ([_]?u32{ null, 1, 2 }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var b: Bench = undefined;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
        defer b.close();
        const got = try wideSteps(&b, 3584, &said[1], null, null);
        if (n == null) {
            said[0] = said[1];
            caches = got;
            continue;
        }
        try testing.expectEqualSlices(u32, &said[0], &said[1]);
        try testing.expectEqual(caches, got);
    }
}

test "hy41_tp sampled gpu one row: at the release's widths a sampled request's own steps say what forwards and the sampler say" {
    if (!start.samples) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    defer unsetLayers();
    var said: [2][40]u32 = undefined;
    var caches: u64 = undefined;
    for ([_]?u32{ null, 0, 2, 4 }) |n| {
        errdefer std.debug.print("{?d} layers\n", .{n});
        setLayers(n);
        var b: Bench = undefined;
        try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
        defer b.close();
        const got = try wideStepsOf(&b, 3584, &said[1], null, null, if (n == null) .serial else .sampled);
        if (n == null) {
            said[0] = said[1];
            caches = got;
            continue;
        }
        try testing.expectEqualSlices(u32, &said[0], &said[1]);
        try testing.expectEqual(caches, got);
    }
}

test "hy41_tp sampled: two ranks go on from rank 0's draw and say what the serial path says, for one gather more a step" {
    if (!start.samples) return error.SkipZigTest;
    defer unsetLayers();
    defer Drawn.sampled = true;
    for ([_]u32{ 0, 1, 4 }) |n| {
        setLayers(n);
        var gathers: [2]usize = undefined;
        for ([_]bool{ false, true }, &gathers) |sampled, *k| {
            errdefer std.debug.print("{d} layers, sampled {}\n", .{ n, sampled });
            Drawn.sampled = sampled;
            var p: Pair = .{ .job = &Drawn.job };
            try p.open(.{ .drafts = true }, null);
            defer p.close();
            try p.both();
            k.* = p.gathers;
            const early: u32 = if (n > 0) Drawn.n else 0;
            for (Drawn.tallies) |t| try testing.expectEqualDeep(start.Tally{ .steps = Drawn.n, .begun = early, .taken = early -| 1 }, t);
        }
        try testing.expectEqual(gathers[0] + Drawn.n, gathers[1]);
    }
}

test "hy41_tp sampled: one machine alone begins the next step" {
    if (!start.samples) return error.SkipZigTest;
    defer unsetLayers();
    setLayers(2);
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try Drawn.job(&b);
    try testing.expectEqual(Drawn.n - 1, Drawn.tallies[0].taken);
}

test "hy41_tp sampled: the host can request plain sampled steps with a drafter" {
    if (!start.samples) return error.SkipZigTest;
    for ([_]bool{ false, true }) |drafts| {
        var b: Bench = undefined;
        try b.open(.{ .drafts = drafts }, null, null);
        defer b.close();
        try testing.expectEqual(drafts, hooks.plain_sampled.?(b.t.model));
    }
}

/// Which sums of the plain steps cross inside the launches.
const Crossed = struct {
    /// By MLX's count.
    waited: u64,
    rung: u64,
    /// By the trunk's: the sums left to their readers, and of these the ones handed over before.
    sums: u64,
    handed: u64,

    fn now() Crossed {
        const n = fast.waits.counts() orelse .{ 0, 0 };
        return .{ .waited = n[0], .rung = n[1], .sums = fast.waits.used.sums, .handed = fast.waits.used.handed };
    }

    fn since(a: Crossed, b: Crossed) Crossed {
        return .{ .waited = a.waited - b.waited, .rung = a.rung - b.rung, .sums = a.sums - b.sums, .handed = a.handed - b.handed };
    }
};

/// Plain steps with 2 layers begun, beside a rank that hands in what this one does, over a link that runs when MLX evaluates the step: with the
/// launches that ring and wait themselves against MLX's way. Without a GPU the small pack, where the trunk leaves the sums to their readers all the
/// same and MLX waits for each.
fn insideSame(gpu: bool, rank: u32) !void {
    if (!start.hooked) return error.SkipZigTest;
    const Later = @import("pair_test.zig").Later;
    defer fast.waits.forced = null;
    defer fast.five.steps = fast.five.kernels;
    if (!gpu) fast.five.steps = five_test.operations;
    defer unsetLayers();
    setLayers(2);
    const layers: u64 = if (gpu) 3 else fixture.layers;
    // Room for the second copies on any machine.
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    machine.device_working_set = 1 << 40;
    var said: [2][12]u32 = undefined;
    var caches: [2]u64 = undefined;
    for (&said, &caches, [_]bool{ false, true }) |*words_of, *left, inside| {
        errdefer std.debug.print("rank {d}, inside: {}\n", .{ rank, inside });
        fast.waits.forced = if (!inside) false else if (gpu) null else true;
        const rings = if (launch.rings) &kit.blocks.qmm.rowqmv.ring_kernel else {};
        const own = if (launch.rings) rings.* else {};
        if (launch.rings and gpu and !inside) rings.* = try @import("fast/ring_test.zig").withoutRing();
        defer if (launch.rings and gpu and !inside) {
            _ = mlx.mlx_fast_metal_kernel_free(rings.*.?);
            rings.* = own;
        };
        const link: kit.abi.plugin.DistOps = .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
        // All heads of the release: the link halves them, and a rank has the 16 and 32 that the kernels of one row serve.
        const pack: fixture.Format = .{ .bits = 4, .released = true, .wide = gpu, .drafts = true };
        var b: Bench = undefined;
        if (gpu) try b.openOn(mlx.gpuStream(), pack, &link, null) else try b.open(pack, &link, null);
        defer b.close();
        if (gpu) {
            // The words of the whole head, then of its second copy, with the banned word's mask.
            const upper = &@as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).rounds.?.t.upper;
            if (upper.* == null) return error.NoSecondCopyOfTheHead;
            if (!inside) upper.* = null;
            fast.head4.kernels.last.handle = null;
            fast.indexer.late_kernel.handle = null;
        }
        var n: Crossed = undefined;
        left.* = try wideSteps(&b, 512, words_of, 5, &n);
        if (gpu) {
            try testing.expectEqual(inside, fast.head4.kernels.last.handle != null);
            // No context here is long enough to pick groups: the index rows wait for the query.
            if (fast.indexer.late_kernel.handle == null) return error.IndexRowsDidNotWait;
        }
        // Two sums a layer: of 12 steps, and of the 2 begun layers that nothing took at the other token and at the end. The dense layer's do not ring.
        const sums = 2 * (12 * layers + 2 * 2);
        // MLX waits for the last sum of both begun layers, and for one a step: the first layer's if nothing was begun for it, else the last one's.
        const handed = 12 * 2 + 12;
        var want: Crossed = .{ .waited = 0, .rung = 0, .sums = 0, .handed = 0 };
        if (inside) want = .{ .waited = if (gpu) sums - handed else 0, .rung = if (gpu) sums - (12 + 2) else 0, .sums = sums, .handed = handed };
        try testing.expectEqualDeep(want, n);
    }
    try testing.expectEqualSlices(u32, &said[0], &said[1]);
    try testing.expectEqual(caches[0], caches[1]);
}

test "hy41_tp gpu one row, inside: over a link steps with 2 layers begun say the same words and every sum crosses as it should, on either rank" {
    if (!launch.rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    try @import("fast/ring_test.zig").needFastFences();
    if (fast.waits.counts() == null) return error.MlxWithoutThePatch;
    for (0..2) |rank| try insideSame(true, @intCast(rank));
}

test "hy41_tp one row, inside: without a GPU too each sum is left to its reader or handed over, and the words are the same: rank 0" {
    try insideSame(false, 0);
}

test "hy41_tp one row, inside: without a GPU too each sum is left to its reader or handed over, and the words are the same: rank 1" {
    try insideSame(false, 1);
}

/// What one request's plain steps leave with the setting a load has by itself.
fn asLoaded(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 1, 40);
    defer r.end();
    for (0..6) |_| try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
    const got = r.m.rounds.?.records.get(r.slots[0]).?.tally;
    const want: start.Tally = if (start.hooked) .{ .steps = 6, .begun = 6, .taken = 5, .layers = start.most_layers, .crossed = .{ .from = got.crossed.from, .owed = 2 * fixture.layers } } else .{ .steps = 6, .crossed = got.crossed };
    try testing.expectEqualDeep(want, got);
}

test "hy41_tp: plain steps begin early by themselves on a server with the hook, and never on one without" {
    var p: Pair = .{ .job = &asLoaded };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
    const asks = @hasField(abi.NativeDrafter, "plain_rounds") and hooks.plain_rounds != null;
    try testing.expectEqual(start.hooked, asks);
}

test "hy41_tp: plain steps of one machine alone begin early too" {
    if (!start.hooked) return error.SkipZigTest;
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try steps(&b);
    try testing.expectEqual(47, Left.tallies[0][0].taken);
}

fn stepPrices(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 9, 48);
    defer r.end();
    try r.trust();
    const warm = &r.m.rounds.?.stays[1];
    const prior = warm.of(0.85);
    const nine = everyone[0..9];
    const eight = nine[0..8];
    for ([_]Call{
        .{ .who = nine },
        .{ .who = eight, .told = &.{0.85}, .reads = 6 },
        .{ .who = nine, .told = &.{0.85}, .split = true, .reads = 2 },
        .{ .who = nine, .copied = 4 },
        .{ .who = eight },
    }) |call| {
        try testing.expect(try r.play(call));
        if (call.split) try testing.expect(warm.of(0.85) > prior);
        const rounds_of = &r.m.rounds.?;
        for (call.who) |u| {
            const rec = rounds_of.records.get(r.slots[u]).?;
            try testing.expectEqual(call.who.len == 9, rec.rule == .steps);
            b.seen.update(std.mem.asBytes(&rec.gain.read));
        }
        b.seen.update(std.mem.asBytes(&r.rows));
        b.seen.update(std.mem.asBytes(&rounds_of.stays));
    }
}

test "hy41_tp step prices: both ranks cross between eight and nine requests" {
    {
        var pair: Pair = .{ .job = &stepPrices };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        try pair.both();
        try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
    }
}

test "hy41_tp: two ranks run the same draft rounds of 17, 24 and 32 requests that come and go" {
    var p: Pair = .{ .job = &crowd };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp index share: so do they with each round's picks shared by the ranks" {
    defer indexer.round_least = indexer.least_scores;
    indexer.round_least = 1;
    const was = indexer.round_shares;
    var p: Pair = .{ .job = &crowd };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
    errdefer std.debug.print("\nerror: SHARES: {d} index layers of rounds\n", .{indexer.round_shares - was});
    // Eleven rounds of several requests on each rank, with at least one indexed layer.
    try testing.expect(indexer.round_shares >= was + 2 * 11);
}

/// Rounds of 5, 17 and 32 requests, texts with picks among them. What is begun behind each must be what the drafter guesses for one alone.
fn placing(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, everyone.len, 40);
    defer r.end();
    try r.trust();
    for ([_]usize{ 5, 5, 17, 32, 32 }) |n| {
        const was = forms.count.host_places;
        try testing.expect(try r.play(.{ .who = everyone[0..n] }));
        try testing.expect(forms.count.host_places > was);
        for (everyone[0..n]) |u| {
            const x = r.m.rounds.?.trails.get(r.slots[u]).?.begun.?;
            const each: usize = @intCast(ops.shape(x.made.ids)[1]);
            try ops.eval(x.made.ids);
            const ids = (mlx.mlx_array_data_int32(x.made.ids) orelse return error.NoData)[x.row * each ..][0..each];
            for (ids, r.texts[u].guesses[r.at[u]][0..each]) |id, want| try testing.expectEqual(want, @as(u32, @intCast(id)));
        }
    }
}

/// Rounds of few, of many and of an odd number: each request's drafts are those that the drafter makes for it alone.
fn halving(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, everyone.len, 40);
    defer r.end();
    try r.trust();
    for ([_]usize{ 5, 12, 13, 17, 29, 32 }) |n| {
        // The small groups are the last requests, so that no text ends.
        const who = if (n < 17) everyone[everyone.len - n ..] else everyone[0..n];
        const was = forms.count.halved;
        try testing.expect(try r.play(.{ .who = who }));
        try testing.expectEqual(n >= drafter.many, forms.count.halved > was);
        for (who) |u| {
            const x = r.m.rounds.?.trails.get(r.slots[u]).?.begun.?;
            const each: usize = @intCast(ops.shape(x.made.ids)[1]);
            try ops.eval(x.made.ids);
            try ops.eval(x.made.sure);
            const ids = (mlx.mlx_array_data_int32(x.made.ids) orelse return error.NoData)[x.row * each ..][0..each];
            const sure = (mlx.mlx_array_data_float32(x.made.sure) orelse return error.NoData)[x.row * each ..][0..each];
            b.seen.update(std.mem.sliceAsBytes(ids));
            b.seen.update(std.mem.sliceAsBytes(sure));
            for (ids, r.texts[u].guesses[r.at[u]][0..each]) |id, want| try testing.expectEqual(want, @as(u32, @intCast(id)));
        }
    }
}

test "hy41_tp draft halves: from twelve requests on each rank reads half of the blocks, and all drafts are those of a block alone" {
    var p: Pair = .{ .job = &halving };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    const was = forms.count.halved;
    try p.both();
    const n = forms.count.halved - was;
    // Five rounds on each rank.
    try testing.expect(n >= 10 and n % 2 == 0);
    try testing.expectEqual(p.ranks[0].seen.final(), p.ranks[1].seen.final());
}

test "hy41_tp places: a group using host positions matches the drafter for each request alone" {
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try placing(&b);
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
    for (r.slots[0..4], 0..) |slot, u| try own.records.put(own.a, slot, .{ .rule = .few, .gain = .{ .read = 4e6, .kept = if (u < 2) 0 else 3e6, .rounds = 1e6 } });
    for (0..4) |k| {
        try testing.expect(try r.play(.{ .who = &.{ 0, 1 }, .reads = if (k > 0) 0 else null }));
        try testing.expectEqual(0, r.begun(&.{ 0, 1 }));
        try testing.expect(try r.play(.{ .who = &.{ 2, 3 } }));
        try testing.expectEqual(2, r.begun(&.{ 2, 3 }));
    }
}

/// Two plain steps of the first request, with the second one's prompt between them or not; whether the second step took what was begun.
const Joined = struct {
    var joins: bool = false;
    var taken: [2]u32 = undefined;

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 2, 40);
        defer r.end();
        try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
        try testing.expect(r.m.rounds.?.begun != null);
        if (joins) {
            r.leave(1);
            try r.enter(1);
            try r.prompt(1);
            try testing.expect(r.m.rounds.?.begun == null);
        }
        try testing.expect(try r.play(.{ .who = &.{0}, .cap = 0 }));
        taken[r.m.base.tp.rank] = counts(&r, 0).taken;
    }
};

test "hy41_tp: another request's prompt between two plain steps lets the begun layers go on both ranks, and the words stay" {
    if (!start.hooked) return error.SkipZigTest;
    for ([_]bool{ false, true }) |x| {
        Joined.joins = x;
        var p: Pair = .{ .job = &Joined.job };
        try p.open(.{ .drafts = true }, null);
        defer p.close();
        try p.both();
        try testing.expectEqual(@as([2]u32, @splat(@intFromBool(!x))), Joined.taken);
    }
}

/// The plugin's forward, which fails for the layers begun ahead of a step once it has written their caches.
fn breaksOffAhead(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
    const own: *plugin.Model = @ptrCast(@alignCast(m));
    const v = Host.served.forward(m, f, out);
    return if (v.isOk() and own.rounds.?.side.make != null) .refuse(.failed, "broken off by the test") else v;
}

/// Plain steps whose next one cannot begin: one machine goes on, two ranks refuse the request from there on, both alike.
fn noLead(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 2, 40);
    defer r.end();
    const own = &r.m.rounds.?;
    const pair = r.m.base.tp.active();
    const alone: Call = .{ .who = &.{0}, .cap = 0 };
    for (0..2) |_| try testing.expect(try r.play(alone));
    const held = own.forward;
    own.forward = &breaksOffAhead;
    for (0..3) |_| try testing.expectEqual(!pair, try r.play(alone));
    try testing.expect(own.begun == null);
    own.forward = held;
    for (0..3) |_| try testing.expectEqual(!pair, try r.play(alone));
    try testing.expect(try r.play(.{ .who = &.{1}, .cap = 0 }));
    // Of the eight steps the third took what the second had begun, and the last two what the ones before them had.
    if (!pair) try testing.expectEqualDeep(start.Tally{ .steps = 8, .begun = 5, .taken = 4 }, counts(&r, 0));
}

test "hy41_tp: a plain step keeps its token where the next one cannot begin: one machine goes on" {
    if (!start.hooked) return error.SkipZigTest;
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    try noLead(&b);
}

test "hy41_tp: where the next plain step cannot begin two ranks refuse the request alike" {
    if (!start.hooked) return error.SkipZigTest;
    var p: Pair = .{ .job = &noLead };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp gpu one row: a load of a rank makes the pick's kernels, with the head's second copy and without" {
    try @import("fast/testkit.zig").needNax();
    const Later = @import("pair_test.zig").Later;
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    machine.device_working_set = 1 << 40;
    fast.head4.kernels.last.handle = null;
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    try testing.expect(fast.head4.kernels.last.handle != null);
    const own = &@as(*plugin.Model, @ptrCast(@alignCast(b.t.model))).rounds.?;
    var g = b.g.scope();
    defer g.deinit();
    try testing.expectEqual(5, try own.makePick(&g));
    {
        // A head of BF16 numbers has kernels of its own for two of them.
        const held = own.t;
        defer own.t = held;
        var numbers = held.head;
        try numbers.expandHead(&g);
        own.t.head = .{ .w = numbers.head_bf16.? };
        own.t.upper = try .of(&g, own.t.head.codes());
        try testing.expectEqual(5, try own.makePick(&g));
        try testing.expect(fast.head4.kernels.rest_bf16.handle != null);
    }
    own.t.upper = null;
    fast.small.pick_kernel.handle = null;
    try testing.expectEqual(2, try own.makePick(&g));
    try testing.expect(fast.small.pick_kernel.handle != null);
}

/// Cache calls that fail at layer 3 for the layers begun ahead of a step.
const BreaksOff = struct {
    var inner: *const abi.CacheOps = undefined;
    var table: abi.CacheOps = undefined;
    var own: *@import("rounds.zig").Rounds = undefined;
    var failed: usize = 0;

    fn fails(layer: u32) bool {
        const x = layer == 3 and own.side.make != null;
        failed += @intFromBool(x);
        return x;
    }

    fn append(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (fails(layer)) return .refuse(.failed, "failed by the test");
        return inner.append(cache, layer, k, v, keep, s, out);
    }

    fn appendRing(cache: abi.Handle, layer: u32, k: abi.Array, v: abi.Array, keep: u32, window: u32, ring: u32, s: abi.Stream, out: *abi.KvView) callconv(.c) abi.Verdict {
        if (fails(layer)) return .refuse(.failed, "failed by the test");
        return inner.append_ring(cache, layer, k, v, keep, window, ring, s, out);
    }
};

test "hy41_tp: one machine whose next plain step breaks off inside its layers leaves nothing of it to another request" {
    if (!start.hooked) return error.SkipZigTest;
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    // User 2 reads picks from the start, user 0 none.
    try open(&r, &b, 3, 40);
    defer r.end();
    const own = &r.m.rounds.?;
    try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    {
        const real = Host.real.?;
        BreaksOff.inner = real;
        BreaksOff.table = real.*;
        BreaksOff.table.append = &BreaksOff.append;
        BreaksOff.table.append_ring = &BreaksOff.appendRing;
        BreaksOff.own = own;
        Host.real = &BreaksOff.table;
        defer Host.real = real;
        try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    }
    try testing.expectEqual(1, BreaksOff.failed);
    var left: usize = 0;
    for (own.side.picks) |p| left += @intFromBool(p != null);
    for (0..4) |_| {
        try testing.expect(try r.play(.{ .who = &.{0} }));
    }
    try testing.expectEqual(0, left);
}

test "hy41_tp: the server's own steps of one row count as not asked for, prompts and rounds do not, and its question ends the count" {
    if (!start.hooked) return error.SkipZigTest;
    var b: Bench = undefined;
    try b.open(.{ .drafts = true }, null, null);
    defer b.close();
    var r: Run = undefined;
    try open(&r, &b, 3, 40);
    defer r.end();
    const own = &r.m.rounds.?.unasked;
    own.* = .{};
    try r.stepPlain(1);
    try r.stepPlain(1);
    try testing.expectEqual(2, own.steps);
    // A round with drafts, one without, and the prompt of another request.
    try testing.expect(try r.play(.{ .who = &.{2} }));
    try testing.expect(try r.play(.{ .who = &.{2}, .cap = 0 }));
    r.leave(0);
    try r.enter(0);
    try r.prompt(0);
    try testing.expectEqual(2, own.steps);
    try testing.expect(hooks.plain_rounds.?(r.m));
    try testing.expect(own.asked and hooks.plain_rounds.?(r.m));
    try r.stepPlain(1);
    try testing.expectEqual(2, own.steps);
}

/// Rounds of one to four requests with `gap.zig`'s forms, and all that can come between them.
const Gapped = struct {
    var caches: [2]u64 = undefined;
    var serial = false;
    var synchronous_drafts = false;
    var counted: [2]gap.Count = undefined;

    /// A round of users who all read the drafter's guesses. Those begun behind it must be the drafter's own at the host's place.
    fn round(r: *Run, c: Call) !void {
        const all_counts = &r.m.rounds.?.counts.all;
        const was = all_counts.*;
        if (!try r.play(c)) return error.Refused;
        const starts: u64 = @intFromBool(!serial);
        if (all_counts.begun != was.begun + starts or all_counts.taken != was.taken + starts) return error.NotBegun;
        if (!serial and !synchronous_drafts and !c.split and all_counts.drafted + all_counts.left == was.drafted + was.left) return error.NotDrafted;
        if (!c.split) for (c.who) |u| try drafts(r, u);
    }

    fn drafts(r: *Run, u: usize) !void {
        const x = (r.m.rounds.?.trails.get(r.slots[u]) orelse return).begun orelse return;
        if (x.at != r.at[u] or x.first != r.texts[u].ids[r.at[u]]) return error.OtherPlace;
        try ops.eval(x.made.ids);
        const n: usize = @intCast(ops.shape(x.made.ids)[1]);
        for ((mlx.mlx_array_data_int32(x.made.ids) orelse return error.NoData)[x.row * n ..][0..n], r.texts[u].guesses[r.at[u]][0..n]) |got, want| {
            if (got != want) return error.OtherDrafts;
        }
    }

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 4, 160);
        defer r.end();
        try r.trust();
        const rank = r.m.base.tp.rank;
        // The drafter's own guesses.
        for (0..3) |u| for (0..5) |_| try round(&r, .{ .who = &.{u} });
        // Each number of rows, by the host's times: all but `n` drafts cost too much.
        for (0..depth + 1) |n| {
            var ms: [depth + 1]f32 = undefined;
            for (&ms, 0..) |*x, i| x.* = if (i <= n) 10 + 0.1 * @as(f32, @floatFromInt(i)) else 1000 * @as(f32, @floatFromInt(i));
            try round(&r, .{ .who = &.{n % 2}, .told = &.{1}, .ms = &ms, .reads = @intCast(n) });
        }
        // A stop word at each place.
        for (0..depth + 1) |n| try round(&r, .{ .who = &.{0}, .told = &.{1}, .right = .{ n, 99 }, .stop = 99, .reads = @intCast(n) });
        // A smaller cap, none at all, and back.
        try round(&r, .{ .who = &.{1}, .cap = 2 });
        try testing.expect(try r.play(.{ .who = &.{1}, .cap = 0 }));
        for (0..2) |_| try testing.expect(try r.play(.{ .who = &.{1} }));
        try round(&r, .{ .who = &.{1} });
        // The host's copy in place of the drafts, and what follows it.
        try testing.expect(try r.play(.{ .who = &.{1}, .copied = 3 }));
        for (0..2) |_| try round(&r, .{ .who = &.{1} });
        try testing.expect(try r.play(.{ .who = &.{1}, .copied = 9 }));
        for (0..2) |_| try round(&r, .{ .who = &.{1} });
        // A second request joins, with unlike rows, and goes; sampled rounds between.
        for (0..3) |_| try round(&r, .{ .who = &.{ 1, 3 } });
        try round(&r, .{ .who = &.{ 3, 1 }, .told = &.{ 0.99, 0.03 } });
        try round(&r, .{ .who = &.{ 1, 3 }, .split = true });
        for (0..2) |_| try round(&r, .{ .who = &.{ 1, 3 } });
        try testing.expect(try r.play(.{ .who = &.{ 1, 3 }, .copied = 9 }));
        // Three and four, with unlike rows, and sampled.
        // The drafter goes behind the trunk only where a text has more groups than an indexed layer picks, so the shortest one grows first.
        while (r.at[3] < 32) try round(&r, .{ .who = &.{3} });
        for (0..2) |_| try round(&r, .{ .who = &.{ 0, 1, 3 } });
        try round(&r, .{ .who = &.{ 1, 0, 3 }, .told = &.{ 0.99, 0.03, 0.6 } });
        for (0..2) |_| try round(&r, .{ .who = &.{ 0, 1, 2, 3 } });
        try round(&r, .{ .who = &.{ 3, 1, 0, 2 }, .told = &.{ 0.03, 0.99, 0.5, 0.9 } });
        try round(&r, .{ .who = &.{ 0, 1, 2, 3 }, .split = true });
        try round(&r, .{ .who = &.{ 0, 1, 2, 3 } });
        try round(&r, .{ .who = &.{3} });
        try round(&r, .{ .who = &.{3}, .split = true });
        try round(&r, .{ .who = &.{3} });
        // A stop is what the model says: nothing stays for a round that does not come. The host goes on all the same.
        try round(&r, .{ .who = &.{3}, .told = &.{1}, .right = .{ 0, banned }, .stop = r.texts[3].ids[r.at[3] + 1] });
        try testing.expectEqual(0, r.begun(&.{3}));
        try testing.expect(try r.play(.{ .who = &.{3} }));
        // Cancelled, and the slot's next request.
        const slot = r.slots[3];
        r.leave(3);
        try r.enter(3);
        r.slots[3] = slot;
        try r.prompt(3);
        for (0..12) |_| try round(&r, .{ .who = &.{3} });
        caches[rank] = try Left.hash(&r);
        counted[rank] = r.m.rounds.?.counts.all;
    }
};

/// Each number of rows read and each number of drafts kept, from each place in a token group.
fn grid(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 4, 160);
    defer r.end();
    for (0..4) |place| for (0..2) |keeping| for (0..depth + 1) |n| {
        if (r.at[place] % 4 != place) try Gapped.round(&r, .{ .who = &.{place}, .told = if (r.begun(&.{place}) > 0) &.{1} else &.{}, .right = if (r.begun(&.{place}) > 0) .{ (place + 3 - r.at[place] % 4) % 4, banned } else null });
        // The first round of a request reads the drafter's own guesses.
        while (r.at[place] % 4 != place or r.begun(&.{place}) == 0) try Gapped.round(&r, .{ .who = &.{place}, .cap = 1 });
        const from = r.at[place];
        if (keeping == 1) {
            try Gapped.round(&r, .{ .who = &.{place}, .told = &.{1}, .right = .{ n, banned }, .reads = depth });
            try testing.expectEqual(from + 1 + n, r.at[place]);
            continue;
        }
        var ms: [depth + 1]f32 = undefined;
        for (&ms, 0..) |*x, i| x.* = if (i <= n) 10 + 0.1 * @as(f32, @floatFromInt(i)) else 1000 * @as(f32, @floatFromInt(i));
        try Gapped.round(&r, .{ .who = &.{place}, .told = &.{1}, .right = .{ n / 2, banned }, .ms = &ms, .reads = @intCast(n) });
    };
    Gapped.caches[r.m.base.tp.rank] = try Left.hash(&r);
    Gapped.counted[r.m.base.tp.rank] = r.m.rounds.?.counts.all;
}

fn gapped(job: *const fn (*Bench) anyerror!void, pair: bool) !gap.Count {
    if (!pair) {
        var b: Bench = undefined;
        try b.open(.{ .drafts = true }, null, null);
        defer b.close();
        try job(&b);
        return Gapped.counted[0];
    }
    var p: Pair = .{ .job = job };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
    try testing.expectEqualDeep(Gapped.counted[0], Gapped.counted[1]);
    return Gapped.counted[0];
}

/// Check the exact submission counts against serial execution. For equal layer-0
/// shapes the caches also agree bit for bit with drafts made after the pick.
fn gappedAs(job: *const fn (*Bench) anyerror!void, pair: bool, want: gap.Count) !void {
    defer gap.fault = .none;
    defer Gapped.serial = false;
    Gapped.serial = true;
    gap.fault = .never;
    try testing.expectEqualDeep(gap.Count{ .rounds = want.rounds }, try gapped(job, pair));
    Gapped.serial = false;
    gap.fault = .no_drafts;
    defer Gapped.synchronous_drafts = false;
    Gapped.synchronous_drafts = true;
    var plain = try gapped(job, pair);
    try testing.expect(plain.ahead <= plain.begun);
    plain.ahead = 0;
    try testing.expectEqualDeep(gap.Count{ .rounds = want.rounds, .begun = want.begun, .taken = want.taken, .cut = want.cut, .rows = want.rows }, plain);
    const caches = Gapped.caches;
    Gapped.synchronous_drafts = false;
    gap.fault = .none;
    var got = try gapped(job, pair);
    try testing.expect(got.ahead <= got.begun);
    got.ahead = 0;
    try testing.expectEqualDeep(want, got);
    for (0..if (pair) 2 else 1) |rank| try testing.expectEqual(caches[rank], Gapped.caches[rank]);
}

const mixed_both: gap.Count = .{ .rounds = 97, .begun = 94, .taken = 94, .cut = 29, .rows = 288, .drafted = 98, .read = 89, .thrown = 5, .left = 14 };
const grid_both: gap.Count = .{ .rounds = 121, .begun = 121, .taken = 121, .cut = 28, .rows = 112, .drafted = 117, .read = 113, .thrown = 0, .left = 4 };

test "hy41_tp gap: one machine says the same, whatever comes between rounds: both" {
    try gappedAs(&Gapped.job, false, mixed_both);
}

test "hy41_tp gap: two ranks say the same, whatever comes between rounds: both" {
    try gappedAs(&Gapped.job, true, mixed_both);
}

test "hy41_tp gap: each number of rows and of drafts kept from each place in a token group, two ranks: both" {
    try gappedAs(&grid, true, grid_both);
}

fn othersSame(job: *const fn (*Bench) anyerror!void) !void {
    var p: Pair = .{ .job = job };
    try p.open(.{ .drafts = true }, null);
    defer p.close();
    try p.both();
}

test "hy41_tp gap: all other rounds of two ranks say the same with early drafts and trunk: mixed" {
    try othersSame(&rounds);
}

test "hy41_tp gap: all other rounds of two ranks say the same with early drafts and trunk: kept drafts" {
    try othersSame(&keeps);
}

test "hy41_tp gap: all other rounds of two ranks say the same with early drafts and trunk: rests" {
    try othersSame(&rests);
}

test "hy41_tp gap: all other rounds of two ranks say the same with early drafts and trunk: broken off" {
    try othersSame(&broken);
}

test "hy41_tp gap: a draft too many counted on the GPU is found, and so are layers never begun" {
    defer gap.fault = .none;
    gap.fault = .count;
    try testing.expectError(error.OtherDrafts, gapped(&Gapped.job, false));
    gap.fault = .never;
    try testing.expectError(error.NotBegun, gapped(&Gapped.job, false));
    gap.fault = .no_drafts;
    try testing.expectError(error.NotDrafted, gapped(&Gapped.job, false));
}

/// Rounds of 8 rows at the release's widths, behind a text long enough that the indexed layers pick groups: what each says and the drafts behind it.
const Wide = struct {
    const n = 24;
    out: [n]abi.Round = undefined,
    drafts: [n][depth]i32 = undefined,
    caches: u64 = 0,
    count: gap.Count = .{},

    /// `truth`: what rounds of 8 rows say that keep no draft, of which round i is told i % 8 tokens; without it those rounds, whose words go to
    /// `words_out`. Plain steps would not do: one row rounds unlike eight, and this model's words hang on last places.
    fn run(w: *Wide, b: *Bench, m: *plugin.Model, mask: A, truth: ?[]const u32, words_out: []u32) !void {
        var r: Run = .{ .b = b, .m = m, .mask = mask, .users = 1, .next_slot = @intCast(m.rounds.?.counts.all.rounds + 1000) };
        try r.enter(0);
        defer r.leave(0);
        const c = &r.caches[0];
        c.kv.reserve(2560 + 256);
        var ids: [512]u32 = undefined;
        for (&ids, 0..) |*id, k| id.* = @intCast((k * 37 + 11) % 240);
        var id: u32 = undefined;
        for (0..5) |_| id = try r.say(0, &ids);
        r.at[0] = c.kv.step;
        const before = m.rounds.?.counts.all;
        var at: usize = 0;
        for (0..if (truth == null) words_out.len else n) |i| {
            if (truth == null) words_out[i] = id;
            var out: abi.ForwardOut = .{};
            const v = hooks.step(m, &.{
                .mode = .verify,
                .rows = 1,
                .tokens = .of(&.{id}),
                .slots = .of(r.slots[0..1]),
                .positions = .of(&.{@intCast(r.at[0])}),
                .caches = .of(&.{c.slot.handle()}),
                .cache_ops = Host.real,
                .accept_cap = depth,
                .suppress_mask = .{ .ctx = mask.ctx },
                .settles_round = true,
            }, &out);
            try testing.expect(v.isOk());
            for (out.round.tokens[out.round.n..]) |*x| x.* = 0;
            if (truth != null) w.out[i] = out.round else try testing.expectEqual(1, out.round.n);
            r.at[0] = out.round.position;
            at += out.round.n;
            id = out.round.next_token;
            try c.kv.truncate(r.at[0], b.g.s);
            const x = &m.rounds.?.trails.getPtr(r.slots[0]).?.begun.?;
            try ops.eval(x.made.ids);
            var next_ids: [depth]i32 = @splat(banned);
            if (truth) |told| {
                @memcpy(&w.drafts[i], (mlx.mlx_array_data_int32(x.made.ids) orelse return error.NoData)[0..depth]);
                for (next_ids[0 .. i % 8], told[at + 1 ..][0 .. i % 8]) |*o, word| o.* = @intCast(word);
            }
            _ = mlx.mlx_array_free(x.made.ids);
            x.made.ids = b.g.escape(try b.g.fromSlice(i32, &next_ids, &.{ 1, depth }));
        }
        w.caches = try Left.hash(&r);
        w.count = .{ .begun = m.rounds.?.counts.all.begun - before.begun, .taken = m.rounds.?.counts.all.taken - before.taken, .drafted = m.rounds.?.counts.all.drafted - before.drafted };
    }
};

test "hy41_tp gap: gpu, at the release's widths rounds of 8 rows say the same words, draft the same and leave the same caches against serial drafting" {
    try @import("fast/testkit.zig").needNax();
    var b: Bench = undefined;
    try b.openOn(mlx.gpuStream(), .{ .bits = 4, .released = true, .wide = true, .drafts = true }, null, null);
    defer b.close();
    defer gap.fault = .none;
    gap.fault = .never;
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    var first = try reference.newCache();
    defer first.deinit();
    _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
    var off: [words]bool = @splat(false);
    off[banned] = true;
    const mask = try b.g.fromSlice(bool, &off, &.{words});
    var truth: [Wide.n * 8 + 16]u32 = undefined;
    var want: Wide = .{};
    try want.run(&b, m, mask, null, &truth);
    try want.run(&b, m, mask, &truth, &.{});
    var most: u32 = 0;
    for (want.out) |x| most = @max(most, x.accepted);
    // Rounds that keep drafts are what this is for.
    try testing.expect(most >= 5);
    try testing.expectEqual(gap.Count{}, want.count);
    {
        gap.fault = .none;
        var got: Wide = .{};
        try got.run(&b, m, mask, &truth, &.{});
        const starts: u64 = Wide.n;
        // The first round of a request finds no drafts begun for it, and those behind it are begun as always or behind the trunk.
        const drafts: u64 = Wide.n;
        try testing.expectEqual(gap.Count{ .begun = starts, .taken = starts, .drafted = drafts }, got.count);
        for (want.out, got.out, want.drafts, got.drafts) |x, y, dx, dy| {
            try testing.expectEqualSlices(u32, x.tokens[0..x.n], y.tokens[0..y.n]);
            try testing.expectEqual(x.next_token, y.next_token);
            try testing.expectEqualSlices(i32, &dx, &dy);
        }
        try testing.expectEqual(want.caches, got.caches);
    }
}

/// The same draft rounds of 2 to 8 rows against serial drafting: what each says, the drafts behind it, the caches, and in every round what ran.
/// One rank of a pair, over a link that runs when MLX evaluates it.
const Stacked = struct {
    const n = 6;
    const most_users = 4;
    const Shape = struct { users: usize, cap: u32, drawn: bool };
    const shapes = blk: {
        var out: [10]Shape = undefined;
        for ([_]struct { usize, u32 }{ .{ 1, 7 }, .{ 1, 4 }, .{ 2, 3 }, .{ 3, 1 }, .{ 4, 1 } }, 0..) |x, i| for ([_]bool{ false, true }, 0..) |drawn, k| {
            out[2 * i + k] = .{ .users = x[0], .cap = x[1], .drawn = drawn };
        };
        break :blk out;
    };
    /// Each user's words a round, up to 8, and its drafts behind it.
    const Said = struct {
        words: [n][most_users][8]u32 = @splat(@splat(@splat(0))),
        kept: [n][most_users]u32 = @splat(@splat(0)),
        drafts: [n][most_users][depth]i32 = @splat(@splat(@splat(0))),
        caches: u64 = 0,
    };

    /// What one round launched.
    const Ran = struct { forms: forms.Count, gap: gap.Count, left: u64 };

    fn counted(m: *const plugin.Model) Ran {
        return .{ .forms = forms.count, .gap = m.rounds.?.counts.all, .left = fast.waits.used.sums - fast.waits.used.handed };
    }

    /// Whether form `f` ran in the round between `a` and `b`. Null: it cannot in such a round.
    const Launch = enum { route, fourth, many, near, chain, inside, again, start, behind };
    fn did(f: Launch, x: Shape, gpu: bool, a: Ran, b: Ran) ?bool {
        const by = b.forms.since(a.forms);
        return switch (f) {
            .route => if (gpu) by.routed == by.layers - 1 else null,
            // One layer of the wide pack's three goes over, and that is the one behind the begun layer 0; without a GPU the pack has six.
            .fourth => by.handed < by.layers - 1,
            .many => if (gpu) by.many > 0 else null,
            .near => if (gpu and x.users == 1 and x.cap == 4) by.nears > 0 else null,
            .chain => if (gpu and x.users == 1) by.chained == by.drafts and by.drafts > 0 else null,
            .inside => if (gpu) by.waited > 0 else b.left > a.left,
            .again => if (gpu) by.twice > 0 else null,
            .start => b.gap.taken == a.gap.taken + 1,
            // The host draws the tokens of a sampled round, so nothing can stand behind them.
            .behind => if (x.drawn) null else b.gap.drafted == a.gap.drafted + x.users,
        };
    }

    /// `told`: words to put in place of the drafts, round i `i % (cap + 1)` right ones; without them none is right. `ran`: whether to ask what ran.
    fn run(b: *Bench, mask: A, x: Shape, gpu: bool, told: ?*const [most_users][8 * n]u32, ran: bool) !Said {
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        const own = &m.rounds.?;
        const S = struct {
            var slot: u32 = 5000;
        };
        S.slot += 100;
        // What the run before taught the model would change how many drafts this one's first round reads.
        own.stays = @splat(.{});
        var r: Run = .{ .b = b, .m = m, .mask = mask, .users = x.users, .next_slot = S.slot };
        var ids: [512]u32 = undefined;
        var word: [most_users]u32 = undefined;
        var at: [most_users]usize = @splat(0);
        var here: usize = 0;
        defer for (0..here) |u| r.leave(u);
        for (0..x.users) |u| {
            try r.enter(u);
            here += 1;
            if (gpu) r.caches[u].kv.reserve(2560 + 256);
            for (&ids, 0..) |*id, k| id.* = @intCast((k * (37 + 2 * u) + 11) % 240);
            for (0..if (gpu) 5 else 1) |_| word[u] = try r.say(u, ids[0 .. (if (gpu) ids.len else 96) - 7 * u]);
            r.at[u] = r.caches[u].kv.step;
        }
        var said: Said = .{};
        for (0..n) |i| {
            try r.trust();
            var tokens: [most_users][1]u32 = undefined;
            var positions: [most_users][1]u32 = undefined;
            var handles: [most_users][1]abi.Handle = undefined;
            var fs: [most_users]abi.Forward = undefined;
            var outs: [most_users]abi.ForwardOut = @splat(.{});
            for (fs[0..x.users], 0..) |*f, u| {
                tokens[u] = .{word[u]};
                positions[u] = .{@intCast(r.at[u])};
                handles[u] = .{r.caches[u].slot.handle()};
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .tokens = .of(&tokens[u]),
                    .slots = .of(r.slots[u..][0..1]),
                    .positions = .of(&positions[u]),
                    .caches = .of(&handles[u]),
                    .cache_ops = Host.real,
                    .accept_cap = x.cap,
                    .suppress_mask = .{ .ctx = mask.ctx },
                    .draft_temperature = if (x.drawn) 1 else 0,
                    .settles_round = true,
                };
            }
            const before = counted(m);
            const users: u32 = @intCast(x.users);
            const v = if (x.drawn) hooks.verify_group.?(m, &fs, &outs, users) else if (users == 1) hooks.step(m, &fs[0], &outs[0]) else hooks.step_group.?(m, &fs, &outs, users);
            try testing.expect(v.isOk());
            var agreed: [most_users]u32 = @splat(0);
            if (x.drawn) for (outs[0..x.users], agreed[0..x.users], 0..) |*out, *k, u| {
                var g = b.g.scope();
                defer g.deinit();
                const best = try r.best(&g, try g.adopt(.{ .ctx = out.logits.ctx }));
                // Which drafts stay is the host's to say. No next token is known here, so none are begun: the round began with the drafter's own.
                k.* = @intCast(@min((i + u) % (x.cap + 1), out.round.n - 1));
                word[u] = @intCast(best[k.*]);
                for (said.words[i][u][0..best.len], best) |*o, id| o.* = @intCast(id);
                for (said.drafts[i][u][0 .. out.round.n - 1], out.round.tokens[1..out.round.n]) |*o, id| o.* = @intCast(id);
            };
            if (x.drawn) try testing.expect(hooks.finish_group.?(m, &r.slots, &agreed, &outs, users).isOk());
            for (outs[0..x.users], 0..) |*out, u| {
                const k = if (x.drawn) agreed[u] else out.round.accepted;
                if (!x.drawn) word[u] = out.round.next_token;
                said.kept[i][u] = k;
                if (!x.drawn) {
                    @memcpy(said.words[i][u][0..k], out.round.tokens[1..][0..k]);
                    said.words[i][u][k] = word[u];
                }
                r.at[u] += 1 + k;
                at[u] += 1 + k;
                try testing.expectEqual(r.at[u], out.round.position);
                try r.caches[u].kv.truncate(r.at[u], b.g.s);
                if (x.drawn) continue;
                const y = &(own.trails.getPtr(r.slots[u]).?.begun orelse return error.NothingBegun);
                try ops.eval(y.made.ids);
                const each: usize = @intCast(ops.shape(y.made.ids)[1]);
                @memcpy(said.drafts[i][u][0..each], (mlx.mlx_array_data_int32(y.made.ids) orelse return error.NoData)[y.row * each ..][0..each]);
            }
            // The first round of a request finds no drafts to begin with.
            if (ran and i > 0) for (std.enums.values(Launch)) |f| {
                if (did(f, x, gpu, before, counted(m)) orelse true) continue;
                std.debug.print("\nerror: STACK: round {d}: {s} did not run: {any} {any}\n", .{ i, @tagName(f), forms.count.since(before.forms), own.counts.all });
                return error.DidNotRun;
            };
            if (!x.drawn) for (0..x.users) |u| {
                const y = &own.trails.getPtr(r.slots[u]).?.begun.?;
                const each = ops.shape(y.made.ids)[1];
                var planted: [depth]i32 = @splat(banned);
                if (told) |truth| for (planted[0 .. (i + 1 + u) % (x.cap + 1)], truth[u][at[u] + 1 ..][0 .. (i + 1 + u) % (x.cap + 1)]) |*o, w| {
                    o.* = @intCast(w);
                };
                const sure: [depth]f32 = @splat(1);
                for ([_]A{ y.made.ids, y.made.sure }) |z| _ = mlx.mlx_array_free(z);
                y.row = 0;
                y.made = .{ .ids = b.g.escape(try b.g.fromSlice(i32, planted[0..@intCast(each)], &.{ 1, each })), .sure = b.g.escape(try b.g.fromSlice(f32, sure[0..@intCast(each)], &.{ 1, each })) };
            };
        }
        said.caches = try Left.hash(&r);
        return said;
    }

    fn same(gpu: bool, rank: u32) !void {
        const Later = @import("pair_test.zig").Later;
        defer fast.waits.forced = null;
        if (!gpu) fast.waits.forced = true;
        const link: kit.abi.plugin.DistOps = .{ .rank = rank, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange };
        const pack: fixture.Format = .{ .bits = 4, .released = true, .wide = gpu, .many = gpu, .drafts = true };
        var b: Bench = undefined;
        if (gpu) try b.openOn(mlx.gpuStream(), pack, &link, null) else try b.open(pack, &link, null);
        defer b.close();
        var first = try reference.newCache();
        defer first.deinit();
        _ = try b.g.adopt(try b.t.forward(&first, try b.g.zeros(&.{ 1, 1 }, .int32), .{}));
        var off: [words]bool = @splat(false);
        off[banned] = true;
        const mask = try b.g.fromSlice(bool, &off, &.{words});
        for (shapes) |x| {
            errdefer std.debug.print("rank {d}, {any}\n", .{ rank, x });
            defer gap.fault = .none;
            gap.fault = .never;
            // Rounds that keep nothing say what comes, a word each: near enough to what longer rounds say.
            var truth: [most_users][8 * n]u32 = @splat(@splat(banned));
            const alone = try run(&b, mask, x, gpu, null, false);
            for (alone.words, 0..) |by, i| for (by, 0..) |w, u| {
                truth[u][i + 1] = w[0];
            };
            const want = try run(&b, mask, x, gpu, &truth, false);
            var kept: u32 = 0;
            for (want.kept) |by| for (by) |k| {
                kept += k;
            };
            try testing.expect(kept > 0);
            // With `start` layer 0 has the rows too that the round then leaves out. The Mac's CPU rounds a product by how many rows it has, so there
            // compare caches against synchronous drafting with the same layer-0 shape. The GPU gives a row the same words beside any others.
            var begun = want;
            if (!gpu) {
                gap.fault = .no_drafts;
                begun.caches = (try run(&b, mask, x, gpu, &truth, false)).caches;
            }
            gap.fault = .none;
            try testing.expectEqualDeep(begun, try run(&b, mask, x, gpu, &truth, true));
        }
    }
};

test "hy41_tp forms stack: a pair runs each launch for 1 to 4 requests and matches serial drafting, greedy and drawn by the host: rank 0" {
    try Stacked.same(false, 0);
}

test "hy41_tp forms stack: a pair runs each launch for 1 to 4 requests and matches serial drafting, greedy and drawn by the host: rank 1" {
    try Stacked.same(false, 1);
}

test "hy41_tp forms stack: gpu, at the release's widths all launches together agree with serial drafting, on either rank" {
    if (!launch.rings) return error.SkipZigTest;
    try @import("fast/testkit.zig").needNax();
    try @import("fast/ring_test.zig").needFastFences();
    if (fast.waits.counts() == null) return error.MlxWithoutThePatch;
    for (0..2) |rank| try Stacked.same(true, @intCast(rank));
}

const drawing = @import("drawn.zig");

fn drawnPair(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 5, 1);
    defer r.end();
    try r.trust();
    const m = r.m;
    const d = &m.rounds.?.d;
    d.sure_bias = try b.g.scalar(50, .float32);
    // Only 17 can come from p. It is also a stop, so q can never offer it.
    var mask: [words]bool = @splat(true);
    mask[17] = false;
    const only = try b.g.fromSlice(bool, &mask, &.{words});
    const groups = [_][]const usize{ &.{ 0, 1, 2, 3 }, &.{ 2, 0, 3 }, &.{ 4, 3, 0, 2 } };
    for (groups, 0..) |who, turn| {
        if (turn == 1) {
            r.leave(1);
            try r.enter(1);
        }
        var fs: [4]abi.Forward = undefined;
        var outs: [4]abi.ForwardOut = @splat(.{});
        var handles: [4]abi.Handle = undefined;
        var pos: [4]u32 = undefined;
        const n: u32 = @intCast(who.len);
        for (who, 0..) |u, i| {
            handles[i] = r.caches[u].slot.handle();
            pos[i] = @intCast(r.at[u]);
            fs[i] = .{
                .mode = .verify,
                .rows = 1,
                .settles_round = true,
                .cache_ops = Host.real,
                .slots = .of(r.slots[u..][0..1]),
                .caches = .of(handles[i..][0..1]),
                .tokens = .of(r.texts[u].ids[r.at[u]..][0..1]),
                .positions = .of(pos[i..][0..1]),
                .accept_cap = if (i == 0) 1 else if (i == 1) 0 else 7,
                .draft_temperature = if (turn == 2 and u == 0) 0 else if (u == 2) 0.6 else 1,
                .draft_seed = u,
                .suppress_mask = .{ .ctx = if (turn == 0) only.ctx else r.mask.ctx },
                .stop_ids = .of(&.{17}),
            };
        }
        fs[n - 1].draft_ids = .of(&.{ 17, 40 });
        if (turn == 0) {
            forms.agreed = false;
            try testing.expect(hooks.step_group.?(m, &fs, &outs, n).code == .unsupported);
            try testing.expect(hooks.step_group.?(m, &fs, &outs, 1).code == .unsupported);
            forms.agreed = true;
            fs[2].top_p = 0.9;
            try testing.expect(hooks.step_group.?(m, &fs, &outs, n).code == .unsupported);
            fs[2].top_p = 1;
            fs[2].suppress_mask.ctx = null;
            try testing.expect(hooks.step_group.?(m, &fs, &outs, n).code == .unsupported);
            fs[2].suppress_mask.ctx = only.ctx;
        }
        try testing.expect(hooks.step_group.?(m, &fs, &outs, n).isOk());
        for (who, fs[0..n], outs[0..n], 0..) |u, *f, *out, i| {
            const a = &out.round;
            try testing.expect(a.rows <= 1 + f.accept_cap and a.accepted < a.rows);
            try testing.expectEqual(a.n, 1 + a.accepted);
            if (i == n - 1) try testing.expectEqual(1, a.rows);
            if (turn == 0) {
                try testing.expectEqual(17, a.next_token);
                try testing.expectEqual(0, a.accepted);
                if (i == 0 or i == 2) try testing.expectEqual(1 + f.accept_cap, a.rows);
            }
            for (a.tokens[1..a.n]) |id| try testing.expect(id != 17 and id != banned);
            try testing.expect(a.next_token != banned);
            b.seen.update(std.mem.sliceAsBytes(a.tokens[0..a.n]));
            b.seen.update(std.mem.asBytes(&a.next_token));
            b.seen.update(std.mem.asBytes(&a.rows));
            r.at[u] += a.n;
            try testing.expectEqual(r.at[u], a.position);
            r.texts[u].ids[r.at[u]] = a.next_token;
            try r.caches[u].kv.truncate(r.at[u], b.g.s);
        }
    }
}

test "hy41_tp drawn: step_group shared mask, stops, cap, copy, reorder, release and arrival" {
    var first: ?u64 = null;
    for (0..2) |_| {
        var pair: Pair = .{ .job = &drawnPair };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        try pair.both();
        const hash = pair.ranks[0].seen.final();
        try testing.expectEqual(hash, pair.ranks[1].seen.final());
        if (first) |h| try testing.expectEqual(h, hash);
        first = hash;
    }
}

fn drawnLifetime(b: *Bench) !void {
    var r: Run = undefined;
    try open(&r, b, 9, 1);
    try r.trust();
    const engine = &r.m.rounds.?;
    // A server that does not name a request's last step gives it no room for drafts.
    const names_last = comptime @hasField(abi.Forward, "last");
    engine.d.sure_bias = try b.g.scalar(50, .float32);
    var mask: [words]bool = @splat(true);
    mask[17] = false;
    const only = try b.g.fromSlice(bool, &mask, &.{words});

    for ([_]usize{ 0, 3 }) |first| {
        var fs: [8]abi.Forward = undefined;
        var outs: [8]abi.ForwardOut = @splat(.{});
        var handles: [8]abi.Handle = undefined;
        var pos: [8]u32 = undefined;
        for (first..8) |u| {
            handles[u] = r.caches[u].slot.handle();
            pos[u] = @intCast(r.at[u]);
            fs[u] = .{
                .mode = .verify,
                .rows = 1,
                .settles_round = true,
                .cache_ops = Host.real,
                .slots = .of(r.slots[u..][0..1]),
                .caches = .of(handles[u..][0..1]),
                .tokens = .of(r.texts[u].ids[r.at[u]..][0..1]),
                .positions = .of(pos[u..][0..1]),
                .accept_cap = if (u == 1 or (u == 2 and !names_last)) 0 else 3,
                .draft_temperature = 1,
                .draft_seed = u + first,
                .suppress_mask = .{ .ctx = only.ctx },
                .stop_ids = if (u == 0) .of(&.{17}) else .{},
            };
            if (names_last) fs[u].last = u == 2;
        }
        try testing.expect(hooks.step_group.?(r.m, fs[first..].ptr, outs[first..].ptr, @intCast(8 - first)).isOk());
        for (first..8) |u| {
            const a = &outs[u].round;
            try testing.expectEqual(17, a.next_token);
            r.at[u] += a.n;
            r.texts[u].ids[r.at[u]] = a.next_token;
            try r.caches[u].kv.truncate(r.at[u], b.g.s);
            const trail = engine.trails.getPtr(r.slots[u]).?;
            try testing.expectEqual(u >= 3, trail.proposal != null);
            try testing.expectEqual(u >= 3, trail.begun != null);
        }
        try testing.expect(engine.batch != null);
        if (first == 0) {
            // A stop, a zero budget and a final step. Cancel another after its drafts were submitted.
            for (0..4) |u| r.leave(u);
            const slot = r.slots[3];
            try testing.expect(!engine.trails.contains(slot) and !engine.records.contains(slot));
            try testing.expectEqual(4, engine.batch.?.left);
            // Even the same slot, position and first token must not recover a cancelled request's drafts.
            const at = r.at[3];
            r.next_slot = slot - 1;
            try r.enter(3);
            r.at[3] = at;
            _ = try r.say(3, r.texts[3].ids[0..at]);
            try testing.expect(engine.trails.getPtr(slot).?.proposal == null);
            try testing.expect(mlx.arrayIsAvailable(engine.batch.?.saved.words));
        } else {
            try testing.expectEqual(@as(u64, 4), engine.counts.all.read);
            try testing.expectEqual(1, outs[3].round.rows);
            // The host can discover the limit only after the round. An unrelated request still has a record.
            const held = try b.g.keep(engine.batch.?.saved.words);
            for (3..8) |u| r.leave(u);
            try testing.expect(engine.batch == null and engine.records.contains(r.slots[8]));
            try testing.expect(mlx.arrayIsAvailable(held));
            r.leave(8);
        }
    }
}

const PreparedPair = struct {
    const trial = @import("trial.zig");
    const turns = 5;
    /// Bits 0, 1 and 4: the three orders of a round's launches. 2 and 3: the index rows and the Engram ids behind the drafts.
    var mask: u32 = 0;
    var counters: [2][turns]trial.Prepared = undefined;
    var caches: [2]u64 = undefined;

    fn set(to: u32) void {
        const attention = @import("attention.zig");
        const engine = @import("rounds.zig");
        mask = to;
        attention.round_order = to & 1 != 0;
        attention.behind_picks = to & 2 != 0;
        engine.open_ahead = to & 4 != 0;
        engine.histories_ahead = to & 8 != 0;
        attention.gate_beside = to & 16 != 0;
    }

    fn job(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 8, 1);
        defer r.end();
        try r.trust();
        const engine = &r.m.rounds.?;
        engine.d.sure_bias = try b.g.scalar(50, .float32);
        const rank = r.m.base.tp.rank;
        var layers: usize = 0;
        for (0..engine.t.cfg.num_hidden_layers) |i| layers += @intFromBool(engine.t.cfg.indexed(i));
        var refused: usize = 0;
        var used: usize = 0;
        var dropped: usize = 0;
        for (0..turns) |turn| {
            if (turn == 2) {
                // Cancel a request after its drafts went out. The remaining requests change order.
                r.users -= 1;
                try testing.expect(engine.trails.get(r.slots[r.users]).?.proposal != null);
                r.leave(r.users);
            }
            var fs: [8]abi.Forward = undefined;
            var outs: [8]abi.ForwardOut = @splat(.{});
            var handles: [8]abi.Handle = undefined;
            var pos: [8]u32 = undefined;
            var who: [8]usize = undefined;
            const n = r.users;
            for (fs[0..n], 0..) |*f, i| {
                const u = (i + turn) % n;
                who[i] = u;
                pos[i] = @intCast(r.at[u]);
                handles[i] = r.caches[u].slot.handle();
                f.* = .{
                    .mode = .verify,
                    .settles_round = true,
                    .rows = 1,
                    .cache_ops = Host.real,
                    .slots = .of(r.slots[u..][0..1]),
                    .caches = .of(handles[i..][0..1]),
                    .positions = .of(pos[i..][0..1]),
                    .tokens = .of(r.texts[u].ids[r.at[u]..][0..1]),
                    .accept_cap = if (u == 1) 1 else 3,
                    .draft_seed = turn * 8 + u,
                    .draft_temperature = 1,
                    .suppress_mask = .{ .ctx = r.mask.ctx },
                };
                // At position two this copy could finish a group, but its first word is a stop.
                if (u == 3) {
                    f.draft_ids = .of(&.{ 17, 40, 17 });
                    f.stop_ids = .of(&.{17});
                }
            }
            const was = engine.counts.all.read;
            try testing.expect(hooks.step_group.?(r.m, &fs, &outs, @intCast(n)).isOk());
            try testing.expectEqual(turn > 0, engine.counts.all.read > was);
            try testing.expect(engine.side.open_rows == null and engine.side.histories == null);
            var need: usize = 0;
            for (who[0..n], pos[0..n], outs[0..n]) |u, at, *out| {
                const a = &out.round;
                if (indexer.finishes(at, a.rows)) need += layers;
                if (turn > 0 and u != 3 and a.n < a.rows) refused += 1;
                b.seen.update(std.mem.sliceAsBytes(a.tokens[0..a.n]));
                b.seen.update(std.mem.asBytes(&a.next_token));
                b.seen.update(std.mem.asBytes(&a.rows));
                b.seen.update(std.mem.asBytes(&a.accepted));
                r.at[u] += a.n;
                r.texts[u].ids[r.at[u]] = a.next_token;
                try r.caches[u].kv.truncate(r.at[u], b.g.s);
            }
            const c = engine.prepared;
            counters[rank][turn] = c;
            if (turn == 0 or mask & 4 == 0) try testing.expectEqual(0, c.open_made);
            try testing.expectEqual(if (turn > 0 and mask & 4 != 0) need else 0, c.open_used);
            try testing.expectEqual(if (turn > 0 and mask & 8 != 0) n else 0, c.history_made);
            try testing.expectEqual(c.history_made, c.history_used);
            used += c.open_used;
            dropped += c.open_made - c.open_used;
        }
        try testing.expect(refused > 0);
        if (mask & 4 != 0) try testing.expect(used > 0 and dropped > 0);
        caches[rank] = try Left.hash(&r);
    }
};

test "hy41_tp prepared: both ranks keep the words and caches through refusals and cancellation with either or both prepared, and with a round's order beside them" {
    const attention = @import("attention.zig");
    defer PreparedPair.set(0x1f);
    defer attention.gate_rows = attention.gate_least;
    attention.gate_rows = 2;
    var first: ?u64 = null;
    var caches: [2]u64 = undefined;
    for ([_]u32{ 0, 4, 8, 12, 0x13, 0x1f }) |mask| {
        PreparedPair.set(mask);
        var pair: Pair = .{ .job = &PreparedPair.job };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        // The load ends in the first forward and starts the count at none, too.
        attention.ordered = 0;
        attention.gated = 0;
        try pair.both();
        try testing.expectEqual(mask & 1 != 0, attention.ordered > 0);
        try testing.expectEqual(mask & 16 != 0, attention.gated > 0);
        try testing.expectEqualDeep(PreparedPair.counters[0], PreparedPair.counters[1]);
        const hash = pair.ranks[0].seen.final();
        try testing.expectEqual(hash, pair.ranks[1].seen.final());
        if (first) |h| {
            try testing.expectEqual(h, hash);
            try testing.expectEqual(caches, PreparedPair.caches);
        } else {
            first = hash;
            caches = PreparedPair.caches;
        }
    }
}

test "hy41_tp drawn: stop, limit, cancellation, prompt and reuse of a slot between rounds on both ranks" {
    {
        var pair: Pair = .{ .job = &drawnLifetime };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        forms.agreed = true;
        try pair.both();
    }
}

const Law = struct {
    const vocab = 32;
    const cols = vocab / 2;
    const temp = 0.8;
    const Row = [vocab]u32;
    const Lane = struct {
        draw_row: ?usize = null,
        n: u32,
        ids: [3]u32 = .{ 0, 0, 0 },
    };

    fn score(i: usize, prev: usize) f32 {
        const j = (i + 7 * prev) % vocab;
        return if (j == 4) 1.8 else if (j == 20) 1.2 else @as(f32, @floatFromInt(j % 4)) / 5;
    }

    fn proposal(i: usize, prev: usize) f32 {
        const j = (i + 5 * prev) % vocab;
        return if (j == 3) 2.4 else if (j == 21) 2 else if (j % 4 == 0) -3 else 0;
    }

    fn excess(count: Row, prev: usize, mask: [vocab]bool) !f64 {
        var weights: [vocab]f64 = undefined;
        var total: f64 = 0;
        var sum: f64 = 0;
        for (&weights, 0..) |*w, i| {
            w.* = if (mask[i]) 0 else @exp(@as(f64, score(i, prev)) / temp);
            total += w.*;
            sum += @floatFromInt(count[i]);
        }
        var chi: f64 = 0;
        var df: f64 = -1;
        for (weights, count) |w, c| {
            if (w == 0) {
                if (c != 0) return error.MaskedWord;
                continue;
            }
            const expected = w * sum / total;
            try testing.expect(expected >= 5);
            const diff = @as(f64, @floatFromInt(c)) - expected;
            chi += diff * diff / expected;
            df += 1;
        }
        return (chi - df) / @sqrt(2 * df);
    }

    // Batch independent rounds through the real proposal and target exchanges.
    // The second row is reached only if the first word was kept. Half the
    // blocks stop there with a bonus, the others offer a conditional draft.
    fn law(b: *Bench, masked: bool, comptime solo: bool, comptime fused: bool) !void {
        const stream = if (fused) mlx.gpuStream() else b.g.s;
        defer if (fused) {
            _ = mlx.mlx_stream_free(stream);
        };
        const n = if (solo) 1 else 1024;
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        const tp = m.base.tp;
        const lo = tp.rank * cols;
        var mask: [vocab]bool = @splat(false);
        if (masked) for ([_]usize{ 3, 4, 17, 26 }) |i| {
            mask[i] = true;
        };
        const blocked = if (masked) try b.g.fromSlice(bool, &mask, &.{vocab}) else A{};
        var first: Row = @splat(0);
        var second: [vocab]Row = @splat(@splat(0));
        var bonus: [vocab]Row = @splat(@splat(0));
        for (0..200704 / n) |batch| {
            var g = ops.Graph.init(b.g.a, stream);
            defer g.deinit();
            const kept: u32 = @intCast(batch % 8);
            const base: u32 = @intCast(31 + batch * 9);
            const position = if (solo) base + 1 + kept else 31;
            var fs: [n]abi.Forward = undefined;
            var requests: [n]*const abi.Forward = undefined;
            var lanes: [n]Lane = undefined;
            var asked: [n]*Lane = undefined;
            for (&fs, &lanes, 0..) |*f, *l, i| {
                f.* = .{
                    .mode = .verify,
                    .tokens = .{},
                    .rows = 1,
                    .positions = .of(&.{position}),
                    .draft_temperature = temp,
                    .draft_seed = batch * n + i,
                    .stop_ids = .of(&.{ 2, 24 }),
                    .suppress_mask = .{ .ctx = blocked.ctx },
                };
                requests[i] = f;
                l.* = .{ .n = if ((batch * n + i) % 4 < 2) 1 else 2 };
                asked[i] = l;
            }
            var chain = try drawing.Chain.init(&g, &requests, tp.rank, cols);
            if (solo) {
                // Actually run with one row per exchange and a different
                // seed at settlement. The previous prefix selects its coins.
                const origin = fs[0];
                fs[0].positions = .of(&.{base});
                fs[0].draft_seed = 1_000_000 + batch;
                const count = try g.fromSlice(i32, &.{@intCast(kept)}, &.{1});
                try chain.ahead(&g, &[_]struct { n: A, most: u32 }{.{ .n = count, .most = @as(u32, 7) }});
                fs[0] = origin;
            }
            const greedy = try g.zeros(&.{ n, 3 }, .float32);
            for (0..2) |k| {
                var scores: [n * cols]f32 = undefined;
                const prev = if (k == 0) null else blk: {
                    try ops.eval(chain.previous);
                    break :blk mlx.mlx_array_data_int32(chain.previous) orelse return error.NoData;
                };
                for (0..n) |i| for (0..cols) |j| {
                    scores[i * cols + j] = proposal(lo + j, if (prev) |x| @intCast(x[i]) else (batch * n + i) % 2);
                };
                const local = try g.fromSlice(f32, &scores, &.{ n, cols });
                if (fused) {
                    // Batch independent experiments and use a small vocabulary
                    // to cover 200k rounds. Bypass only the production size gate.
                    const logits = try g.reshape(try g.concat(&.{ local, local }, 1), &.{ n, 2, cols });
                    const zero = try g.zeros(&.{ n, cols }, .bfloat16);
                    const before = try g.zeros(&.{n}, .int32);
                    _ = try chain.fusedPick(&g, tp, logits, zero, zero, before, try g.zeros(&.{ n, 1 }, .float32));
                } else {
                    try chain.propose(&g, tp, local);
                    _ = try chain.exchange(&g, tp, greedy);
                }
            }
            try chain.submit(&g);
            try chain.replace(&asked);
            var targets: [3 * n * cols]f32 = undefined;
            var rows: usize = 0;
            for (&lanes) |*l| {
                for (l.ids[1..][0..l.n]) |id| try testing.expect(id != 2 and id != 24);
                for (l.ids[0 .. l.n + 1]) |prev| {
                    for (0..cols) |j| targets[rows * cols + j] = score(lo + j, prev);
                    rows += 1;
                }
            }
            const logits = try g.fromSlice(f32, targets[0 .. rows * cols], &.{ @intCast(rows), cols });
            const picks = try drawing.verify(&g, tp, &chain, &fs, &lanes, logits);
            try ops.eval(picks);
            const ids = (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0..rows];
            b.seen.update(std.mem.sliceAsBytes(ids));
            var at: usize = 0;
            for (&lanes) |*l| {
                const x: u32 = @intCast(ids[at]);
                first[x] += 1;
                if (x == l.ids[1]) {
                    const y: u32 = @intCast(ids[at + 1]);
                    if (mask[y]) return error.MaskedWord;
                    if (l.n == 1) bonus[x][y] += 1 else second[x][y] += 1;
                }
                at += 1 + l.n;
            }
        }
        const z = try excess(first, 0, mask);
        var worst: f64 = 0;
        var sum: f64 = 0;
        var extra: f64 = 0;
        var used: f64 = 0;
        for (second, 0..) |row, i| {
            if (std.mem.max(u32, &row) == 0) continue;
            const v = try excess(row, i, mask);
            const z_bonus = try excess(bonus[i], i, mask);
            extra += z_bonus;
            worst = @max(worst, @abs(v), @abs(z_bonus));
            sum += v;
            used += 1;
        }
        const pooled = sum / @sqrt(used);
        extra /= @sqrt(used);
        if (tp.rank == 0) std.debug.print("drawn solo={} mask={} first={d:.3} conditional={d:.3} worst={d:.3} bonus={d:.3}\n", .{ solo, masked, z, pooled, worst, extra });
        try testing.expect(@abs(z) < 5 and @abs(pooled) < 5 and worst < 6 and @abs(extra) < 5);
    }

    fn run(b: *Bench) !void {
        try law(b, false, false, false);
        try law(b, true, false, false);
    }

    fn metal(b: *Bench) !void {
        try law(b, true, false, true);
    }

    fn one(b: *Bench) !void {
        try law(b, true, true, false);
    }
};

test "hy41_tp drawn: law over 200704 rounds each with and without suppression" {
    var pair: Pair = .{ .job = &Law.run };
    try pair.open(.{}, null);
    defer pair.close();
    try pair.both();
    try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
}

test "hy41_tp drawn: solo law over 200704 rounds on two ranks" {
    var pair: Pair = .{ .job = &Law.one };
    try pair.open(.{}, null);
    defer pair.close();
    try pair.both();
    try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
}

test "hy41_tp drawn: fused Metal law over 200704 rounds on two ranks" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var pair: Pair = .{ .job = &Law.metal };
    try pair.open(.{}, null);
    defer pair.close();
    forms.draw_ready = true;
    defer forms.draw_ready = false;
    const was = forms.count;
    try pair.both();
    const ran = forms.count.since(was);
    try testing.expectEqual(2 * 196 * 2, ran.draw_picks);
    try testing.expectEqual(2 * 196, ran.draw_checks);
    try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
}

/// A batch that some have left since it was drawn (`Rounds.held`): the others get the words that a batch of them alone gives, for the same coins.
const Shrunk = struct {
    const cols = 128;
    const deep = 3;
    const drawn = 6;
    /// Who is still there, by the rows they were drawn in, and how many drafts the round reads of each. Behind them one who has none.
    const rows = [_]usize{ 5, 2, 0, 3 };
    const reads = [_]u32{ 3, 1, 2, 0, 0 };
    const total = 3 + 1 + 2 + reads.len;
    const Lane = struct { draw_row: ?usize = null, n: u32, ids: [8]u32 = @splat(0) };
    const turns = 40;

    var metal = false;

    fn said(g: *ops.Graph, tp: anytype, c: *const drawing.Chain, fs: []const abi.Forward, words_of: *const [drawn][deep]i32, logits: A) ![total]i32 {
        var lanes: [reads.len]Lane = undefined;
        var asked: [rows.len]*Lane = undefined;
        for (&lanes, reads) |*l, n| l.* = .{ .n = n };
        for (&asked, lanes[0..rows.len]) |*o, *l| o.* = l;
        try c.replace(&asked);
        for (asked, rows) |l, row| for (l.ids[1..][0..l.n], words_of[row][0..l.n]) |id, want| try testing.expectEqual(want, @as(i32, @intCast(id)));
        const picks = try drawing.verify(g, tp, c, fs, &lanes, logits);
        try ops.eval(picks);
        return (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0..total].*;
    }

    fn job(b: *Bench) !void {
        const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
        const tp = m.base.tp;
        const lo = tp.rank * cols;
        const stream = if (metal) mlx.gpuStream() else b.g.s;
        defer if (metal) {
            _ = mlx.mlx_stream_free(stream);
        };
        // The same numbers on both ranks.
        var prng: std.Random.DefaultPrng = .init(45);
        const random = prng.random();
        var stayed: usize = 0;
        var refused: usize = 0;
        var wrong: usize = 0;
        for (0..turns) |turn| {
            var g = ops.Graph.init(b.g.a, stream);
            defer g.deinit();
            var law: [deep][drawn][2 * cols]f32 = undefined;
            var words_of: [drawn][deep]i32 = undefined;
            var q: [deep]A = undefined;
            for (&law, &q, 0..) |*each, *x, k| {
                var own: [drawn][cols]f32 = undefined;
                for (each, &own, 0..) |*w, *o, row| {
                    var sum: f32 = 0;
                    for (w) |*v| {
                        v.* = @exp(2 * random.floatNorm(f32));
                        sum += v.*;
                    }
                    for (w) |*v| v.* /= sum;
                    var u = random.float(f32);
                    words_of[row][k] = for (w, 0..) |v, id| {
                        u -= v;
                        if (u < 0) break @intCast(id);
                    } else 2 * cols - 1;
                    o.* = w[lo..][0..cols].*;
                }
                x.* = try g.fromSlice(f32, @ptrCast(&own), &.{ drawn, cols });
            }
            // Near the law of the drafts, so that some stay.
            var scores: [total][cols]f32 = undefined;
            var at: usize = 0;
            for (reads, 0..) |n, i| for (0..n + 1) |k| {
                for (0..2 * cols) |id| {
                    const x = random.floatNorm(f32) + if (k < n) @log(law[k][rows[i]][id]) else 0.0;
                    if (id >= lo and id < lo + cols) scores[at][id - lo] = x;
                }
                at += 1;
            };
            const logits = try g.fromSlice(f32, @ptrCast(&scores), &.{ total, cols });
            var fs: [reads.len]abi.Forward = undefined;
            var places: [reads.len]u32 = undefined;
            var requests: [rows.len]*const abi.Forward = undefined;
            for (&fs, &places, 0..) |*f, *place, i| {
                place.* = @intCast(31 + turn * 9 + i);
                f.* = .{ .mode = .verify, .tokens = .{}, .rows = 1, .positions = .of(place[0..1]), .draft_temperature = 1, .draft_seed = turn * reads.len + i };
            }
            for (&requests, fs[0..rows.len]) |*o, *f| o.* = f;
            var batch: drawing.Chain = .{ .fs = &requests, .depth = deep, .fused = metal, .rows = &rows, .batch = drawn };
            batch.words = try g.fromSlice(i32, @ptrCast(&words_of), &.{ drawn, deep });
            @memcpy(batch.q[0..deep], &q);
            var alone: drawing.Chain = .{ .fs = &requests, .depth = deep, .fused = metal };
            const left = try g.fromSlice(i32, &.{ 5, 2, 0, 3 }, &.{rows.len});
            alone.words = try g.contiguous(try g.take(batch.words, left, 0));
            for (alone.q[0..deep], q) |*o, x| o.* = try g.take(x, left, 0);
            const got = try said(&g, tp, &batch, &fs, &words_of, logits);
            try testing.expectEqualSlices(i32, &(try said(&g, tp, &alone, &fs, &words_of, logits)), &got);
            // The planted fault: the laws are looked up as if those who left had never been in the batch.
            batch.batch = rows.len;
            wrong += @intFromBool(!std.mem.eql(i32, &got, &(try said(&g, tp, &batch, &fs, &words_of, logits))));
            b.seen.update(std.mem.sliceAsBytes(&got));
            at = 0;
            for (reads, 0..) |n, i| {
                for (0..n) |k| if (got[at + k] == words_of[rows[i]][k]) {
                    stayed += 1;
                } else {
                    refused += 1;
                };
                at += n + 1;
            }
        }
        errdefer std.debug.print("stayed {d}, refused {d}, the fault seen in {d} of {d} turns\n", .{ stayed, refused, wrong, turns });
        try testing.expect(stayed > turns / 2 and refused > turns / 2);
        try testing.expect(wrong > turns / 2);
    }

    fn both(on_metal: bool) !void {
        metal = on_metal;
        var pair: Pair = .{ .job = &job };
        try pair.open(.{}, null);
        defer pair.close();
        forms.draw_ready = on_metal;
        defer forms.draw_ready = false;
        const was = forms.count;
        try pair.both();
        try testing.expectEqual(@as(u64, if (on_metal) 2 * 3 * turns else 0), forms.count.since(was).draw_checks);
        try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
    }
};

test "hy41_tp drawn: those left of a batch get the words of a batch of them alone, and a planted fault shows" {
    try Shrunk.both(false);
}

test "hy41_tp drawn: gpu, those left of a batch get the words of a batch of them alone, and a planted fault shows" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try Shrunk.both(true);
}

const DrawnReplay = struct {
    fn run(b: *Bench) !void {
        var r: Run = undefined;
        try open(&r, b, 4, 1);
        defer r.end();
        try r.trust();
        forms.agreed = true;
        const engine = &r.m.rounds.?;
        engine.d.sure_bias = try b.g.scalar(50, .float32);
        var tokens: [4]u32 = undefined;
        // Give every lane enough history for the indexed drafter to start.
        for (&tokens, 0..) |*x, u| {
            x.* = r.texts[u].ids[r.at[u]];
            if (r.at[u] >= 40) continue;
            const pad: [40]u32 = @splat(17);
            x.* = try r.say(u, pad[0 .. 40 - r.at[u]]);
            r.at[u] = 40;
        }
        // Reorder at the same width, grow, shrink, and resume solo. Within
        // each group the cap changes, including in the middle of a prefix.
        var stops: [words]u32 = undefined;
        for (&stops, 0..) |*id, i| id.* = @intCast(i);
        const groups = [_][]const usize{ &.{2}, &.{ 0, 2 }, &.{ 2, 0 }, &.{ 0, 1, 2 }, &.{ 3, 2, 1, 0 }, &.{2} };
        for (groups, 0..) |who, group| {
            const initial = engine.counts.all;
            for (0..9) |turn| {
                var fs: [4]abi.Forward = undefined;
                var outs: [4]abi.ForwardOut = @splat(.{});
                var handles: [4]abi.Handle = undefined;
                var pos: [4]u32 = undefined;
                const n: u32 = @intCast(who.len);
                const before = engine.counts.all;
                for (who, 0..) |u, i| {
                    pos[i] = @intCast(r.at[u]);
                    handles[i] = r.caches[u].slot.handle();
                    fs[i] = .{
                        .mode = .verify,
                        .settles_round = true,
                        .rows = 1,
                        .cache_ops = Host.real,
                        .slots = .of(r.slots[u..][0..1]),
                        .caches = .of(handles[i..][0..1]),
                        .tokens = .of(tokens[u..][0..1]),
                        .positions = .of(pos[i..][0..1]),
                        .draft_seed = 1000 + group * 64 + turn * 4 + u,
                        .draft_temperature = if (u == 1) 0.75 else 1,
                        .accept_cap = if (turn == 7) 0 else if (turn == 2) 1 else 7,
                        .stop_ids = if (turn == 8) .of(&stops) else if (turn == 4) .of(&.{13}) else .{},
                        .suppress_mask = .{ .ctx = r.mask.ctx },
                    };
                }
                if (turn == 0 and group == 0) {
                    const f = &fs[0];
                    f.top_k = 3;
                    try testing.expect(hooks.step_group.?(r.m, &fs, &outs, 1).code == .unsupported);
                    f.top_k = 0;
                    f.min_p = 0.2;
                    try testing.expect(hooks.step_group.?(r.m, &fs, &outs, 1).code == .unsupported);
                    f.min_p = 0;
                    f.draft_temperature = 0;
                    try testing.expect(hooks.step_group.?(r.m, &fs, &outs, 1).code == .unsupported);
                    f.draft_temperature = 1;
                }
                // A begun block at the right position, but behind the
                // wrong token. Burn it, even if the old word was valid.
                if (turn == 3) tokens[who[0]] = (tokens[who[0]] + 1) % words;
                if (turn == 6) fs[0].draft_ids = .of(&.{ 11, 12 });
                try testing.expect(hooks.step_group.?(r.m, &fs, &outs, n).isOk());
                const after = engine.counts.all;
                const started = (turn < 6 or turn == 8) and gap.fault != .never;
                try testing.expectEqual(before.taken + @as(u64, @intFromBool(started)), after.taken);
                if (turn == 3 or turn == 4 or turn == 5) try testing.expectEqual(before.read, after.read);
                for (who, fs[0..n], outs[0..n]) |u, *f, *out| {
                    const a = &out.round;
                    try testing.expect(a.n == 1 + a.accepted and a.n <= a.rows and a.rows <= f.accept_cap + 1);
                    try testing.expectEqual(tokens[u], a.tokens[0]);
                    try testing.expectEqual(r.at[u] + a.n, a.position);
                    if (turn == 2) try testing.expectEqual(2, a.rows);
                    if (turn == 8) {
                        // Empty q is cut before verify. The target's own stop
                        // survives as the next token, with nothing behind it.
                        try testing.expectEqual(1, a.rows);
                        try testing.expectEqual(0, r.ahead(u));
                        try testing.expect(engine.trails.get(r.slots[u]).?.proposal == null);
                    }
                    for (a.tokens[1..a.n]) |word| try testing.expect(word != banned);
                    try testing.expect(a.next_token != banned);
                    b.seen.update(std.mem.sliceAsBytes(a.tokens[0..a.n]));
                    b.seen.update(std.mem.asBytes(&a.next_token));
                    b.seen.update(std.mem.asBytes(&a.rows));
                    tokens[u] = a.next_token;
                    r.at[u] = @intCast(a.position);
                    try r.caches[u].kv.truncate(r.at[u], b.g.s);
                }
            }
            const x = engine.counts.all;
            if (gap.fault != .never) {
                try testing.expect(x.drafted > initial.drafted and x.read > initial.read and x.thrown > initial.thrown);
            } else try testing.expectEqual(0, x.drafted);
        }
    }

    fn digest() !u64 {
        var pair: Pair = .{ .job = &run };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        try pair.both();
        const h = pair.ranks[0].seen.final();
        try testing.expectEqual(h, pair.ranks[1].seen.final());
        return h;
    }
};

test "hy41_tp drawn: replay solo and two to four users on both ranks against serial rounds" {
    defer gap.fault = .none;
    gap.fault = .never;
    const want = try DrawnReplay.digest();
    gap.fault = .none;
    try testing.expectEqual(want, try DrawnReplay.digest());
}

/// Whole sampled rounds through `step_group`: each word they commit against what a plain step says behind the same text.
const StepLaw = struct {
    const most = 14;
    const classes = 4;
    const Sum = struct { seen: f64 = 0, want: f64 = 0, spread: f64 = 0 };

    fn class(id: usize) usize {
        return if (id == spoken[0]) 0 else if (id == spoken[1]) 1 else if (id < words / 2) 2 else 3;
    }

    fn begin(r: *Run, u: usize) !void {
        try r.enter(u);
        try r.prompt(u);
        try r.enter(most + u);
        _ = try r.say(most + u, r.texts[u].ids[0..prompts[u]]);
    }

    fn job(b: *Bench) !void {
        try play(b, &.{ 0, 0.12, 0.2, 0.35, 0.7 }, 230);
    }

    /// All with a temperature, so that `Rounds.drawAhead` begins their drafts, and at times one of them is not in the round.
    fn ahead(b: *Bench) !void {
        try play(b, &.{ 0.7, 0.12, 0.2, 0.35, 1, 0.5 }, 200);
    }

    fn halves(b: *Bench) !void {
        try play(b, &.{ 0.7, 0.12, 0.2, 0.35, 1, 0.5, 0.7, 0.12, 0.2, 0.35, 1, 0.5, 0.7, 0.2 }, 200);
    }

    var width: usize = 1;

    fn small(b: *Bench) !void {
        const temps = [_]f32{ 0.7, 0.2, 0.35, 1 };
        try play(b, temps[0..width], 20);
    }

    fn play(b: *Bench, temps: []const f32, turns: usize) !void {
        const users = temps.len;
        const early = users <= gap.most_users;
        var r: Run = undefined;
        try open(&r, b, users, 1);
        for (0..users) |u| r.leave(u);
        for (0..users) |u| try begin(&r, u);
        defer for (0..users) |u| {
            r.leave(u);
            r.leave(most + u);
        };
        r.m.rounds.?.d.sure_bias = try b.g.scalar(50, .float32);
        // By request, by the word's place in its round (first, second, later) and by the class of the word.
        var sums: [most][3][classes]Sum = @splat(@splat(@splat(.{})));
        var read: [most]usize = @splat(0);
        var kept: [most]usize = @splat(0);
        var copied: [2]usize = @splat(0);
        var unlikely: usize = 0;
        // How unlikely the words were, against what the law expects of that.
        var nll: [most][2]Sum = @splat(@splat(.{}));
        var used: usize = 0;
        const engine = &r.m.rounds.?;
        for (0..turns) |turn| {
            for (0..users) |u| if (r.at[u] > 170) {
                r.leave(u);
                r.leave(most + u);
                try begin(&r, u);
            };
            try r.trust();
            var fs: [most]abi.Forward = undefined;
            var outs: [most]abi.ForwardOut = @splat(.{});
            var handles: [most]abi.Handle = undefined;
            var pos: [most]u32 = undefined;
            var who: [most]usize = undefined;
            // Keep the order long enough to reuse a batch. Then one request leaves for three rounds.
            const fewer = if (early) users > 1 and turn >= 12 and turn < 15 else users > 5 and turn % 16 >= 12;
            const n = if (fewer) users - 1 else users;
            const cap: u32 = if (turn == 7) 0 else if (turn % 11 == 5) 2 else depth;
            for (who[0..n], fs[0..n], 0..) |*w, *f, i| {
                const u = (i + if (early) turn / 16 else turn) % users;
                w.* = u;
                handles[i] = r.caches[u].slot.handle();
                pos[i] = @intCast(r.at[u]);
                f.* = .{
                    .mode = .verify,
                    .rows = 1,
                    .settles_round = true,
                    .cache_ops = Host.real,
                    .slots = .of(r.slots[u..][0..1]),
                    .caches = .of(handles[i..][0..1]),
                    .tokens = .of(r.texts[u].ids[r.at[u]..][0..1]),
                    .positions = .of(pos[i..][0..1]),
                    .accept_cap = if (early) cap else if (u == 1 and turn % 4 == 0) 0 else 3,
                    .draft_temperature = temps[u],
                    .draft_seed = std.hash.Wyhash.hash(turn, std.mem.asBytes(&u)),
                    .suppress_mask = .{ .ctx = r.mask.ctx },
                    .stop_ids = if (u == 2 or users == 1) .of(&.{spoken[1]}) else .of(&.{}),
                };
                const copy = if (early) i + 1 == n and turn % 13 == 3 else u == 3 and turn % 3 == 0;
                if (copy) f.draft_ids = .of(&.{ spoken[0], spoken[1], spoken[0] });
            }
            const was = engine.counts.all.read;
            try testing.expect(hooks.step_group.?(r.m, &fs, &outs, @intCast(n)).isOk());
            const reused = engine.counts.all.read > was;
            used += @intFromBool(reused);
            for (who[0..n], fs[0..n], outs[0..n]) |u, *f, *out| {
                const a = &out.round;
                try testing.expect(a.n == a.accepted + 1 and a.n <= a.rows and a.rows <= f.accept_cap + 1);
                b.seen.update(std.mem.sliceAsBytes(a.tokens[0..a.n]));
                b.seen.update(std.mem.asBytes(&a.next_token));
                b.seen.update(std.mem.asBytes(&a.rows));
                if (f.draft_ids.len > 0) {
                    copied[0] += a.rows - 1;
                    copied[1] += a.accepted;
                } else {
                    read[u] += a.rows - 1;
                    kept[u] += a.accepted;
                }
                for (0..a.n) |k| {
                    const word = if (k + 1 < a.n) a.tokens[k + 1] else a.next_token;
                    var g = b.g.scope();
                    defer g.deinit();
                    const row = try g.contiguous(try g.astype(try g.reshape(try r.row(&g, most + u, a.tokens[k..][0..1]), &.{-1}), .float32));
                    if (early) {
                        // The trunk must have read the drawn prefix, even when layer zero started early.
                        const hidden = engine.trails.get(r.slots[u]).?.hidden;
                        const plain = engine.trails.get(r.slots[most + u]).?.hidden;
                        try reference.expectRow(&g, try g.sliceAxis(hidden, 0, @intCast(k), @intCast(k + 1)), plain, "drawn", u, @intCast(k));
                    }
                    try ops.eval(row);
                    const logits = (mlx.mlx_array_data_float32(row) orelse return error.NoData)[0..words];
                    var top: f32 = -std.math.inf(f32);
                    for (logits, 0..) |x, id| if (id != banned) {
                        top = @max(top, x);
                    };
                    if (word == banned) return error.MaskedWord;
                    if (temps[u] == 0) {
                        unlikely += @intFromBool(logits[word] < top - 1e-3);
                        continue;
                    }
                    var p: [classes]f64 = @splat(0);
                    var total: f64 = 0;
                    for (logits, 0..) |x, id| if (id != banned) {
                        const w = @exp((@as(f64, x) - top) / temps[u]);
                        p[class(id)] += w;
                        total += w;
                    };
                    const loss = &nll[u][@intFromBool(reused)];
                    var mean: f64 = 0;
                    var square: f64 = 0;
                    for (logits, 0..) |x, id| if (id != banned) {
                        const w = @exp((@as(f64, x) - top) / temps[u]) / total;
                        const v = -@log(@max(w, 1e-300));
                        mean += w * v;
                        square += w * v * v;
                        if (id == word) loss.seen += v;
                    };
                    loss.want += mean;
                    loss.spread += square - mean * mean;
                    for (&sums[u][@min(k, 2)], p, 0..) |*s, w, c| {
                        const q = w / total;
                        s.want += q;
                        s.spread += q * (1 - q);
                        s.seen += @floatFromInt(@intFromBool(class(word) == c));
                    }
                }
                r.at[u] += a.n;
                r.texts[u].ids[r.at[u]] = a.next_token;
                try r.caches[u].kv.truncate(r.at[u], b.g.s);
            }
        }
        var worst: f64 = 0;
        for (0..users) |u| {
            for (0..3) |k| {
                var z: [classes]f64 = undefined;
                for (&z, &sums[u][k]) |*o, *s| {
                    o.* = (s.seen - s.want) / @sqrt(@max(s.spread, 1e-9));
                    if (s.spread > 5) worst = @max(worst, @abs(o.*));
                }
            }
            for (nll[u]) |loss| if (loss.spread > 5) {
                worst = @max(worst, @abs((loss.seen - loss.want) / @sqrt(loss.spread)));
            };
        }
        try testing.expectEqual(0, unlikely);
        errdefer std.debug.print("worst z {d:.2}; read {any}, kept {any}, copied {any}\n", .{ worst, read, kept, copied });
        // Every kind of request took part.
        if (early) try testing.expect(used >= turns / 4);
        // Whoever comes, leaves, copies or has no drafts, and in whatever order: the others read theirs.
        if (!early) try testing.expect(if (std.mem.indexOfScalar(f32, temps, 0) == null) used >= turns * 9 / 10 else used == 0);
        const first: usize = if (early) 0 else 2;
        for (read[first..users], kept[first..users]) |a, b2| try testing.expect(a > 0 and b2 > 0);
        try testing.expect(copied[0] > 0);
        try testing.expect(worst < 5);
    }
};

test "hy41_tp drawn: every word a sampled group commits has the plain step's chances, through step_group" {
    var pair: Pair = .{ .job = &StepLaw.job };
    forms.agreed = true;
    try pair.open(.{ .drafts = true }, null);
    defer pair.close();
    forms.agreed = true;
    try pair.both();
}

fn aheadLaw(halves: bool) !void {
    var pair: Pair = .{ .job = if (halves) &StepLaw.halves else &StepLaw.ahead };
    try pair.open(.{ .drafts = true }, null);
    defer pair.close();
    forms.agreed = true;
    const was = forms.count.halved;
    try pair.both();
    try testing.expectEqual(halves, forms.count.halved > was);
    try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
}

test "hy41_tp drawn: every word of a larger group whose drafts were begun at the end of the round before has the plain step's chances, and the ranks agree" {
    try aheadLaw(false);
}

test "hy41_tp drawn: so has every word where each rank drafts for half of the group" {
    try aheadLaw(true);
}

test "hy41_tp drawn: every word of one, two and four requests through step_group, including begun drafts" {
    for ([_]usize{ 1, 2, 4 }) |n| {
        StepLaw.width = n;
        var pair: Pair = .{ .job = &StepLaw.small };
        try pair.open(.{ .drafts = true }, null);
        defer pair.close();
        forms.agreed = true;
        try pair.both();
        try testing.expectEqual(pair.ranks[0].seen.final(), pair.ranks[1].seen.final());
    }
}
