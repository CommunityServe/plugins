//! A draft round on one tensor rank: guesses from the draft layer or a copy of the context the host found, read by the
//! trunk as one block behind the committed token. Both ranks run the round on the same ids and join every sum, so both
//! keep the same rows; the host compares what they committed.
//! copied_from: mlx-serve src/plugins/glm5_next/mtp_live.zig and src/sdk/bases/kda_hybrid/pair_state.zig at b41c29277
//! (trimmed).

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const host = kit.bases.kda_hybrid.host;
const rounds = kit.spec.rounds;
const Slots = kit.bases.kda_hybrid.slots.Slots;
const max_drafts = @import("../config.zig").max_drafts;
const ranks = @import("rank.zig");
const layers = @import("glm/forward.zig");
const draft = @import("glm/draft.zig");
const budget = @import("budget.zig");

const Array = mlx.mlx_array;
const Rank = ranks.Rank;

/// The most requests that draft as one group.
pub const max_group = budget.max_requests;

comptime {
    // The host's round holds a block, and the trunk takes back a block's rows and keeps the bits of an exact round's.
    std.debug.assert(1 + budget.max_drafts <= @min(ranks.few_rows, abi.max_round_tokens) and rounds.MAX_ROWS == ranks.few_rows);
}

/// A round the trunk has read, a block a request, until its caller says how many rows of each stay.
pub const Open = struct {
    ops: *const abi.CacheOps,
    n: usize,
    /// The host's ids of the requests.
    requests: [max_group]u32 = undefined,
    caches: [max_group]abi.Handle = undefined,
    at: [max_group]u32 = undefined,
    /// The rows of each block: the committed token and the drafts after it.
    counts: [max_group]c_int = undefined,
    /// Where each request's record learns what stayed, and of which drafts.
    records: [max_group]?*budget.Record = undefined,
    kinds: [max_group]budget.Record.Kind = undefined,
    /// The blocks one after the other `[1, S]`, and the trunk's output for them `[1, S, H]`.
    ids: Array = .{},
    output: Array = .{},

    fn slots(o: *const Open) Slots {
        return .{ .ops = o.ops, .caches = o.caches[0..o.n], .positions = o.at[0..o.n] };
    }

    /// Keeps the committed token and the first `accepted[i]` drafts of block i. The host cuts the KV rows itself.
    pub fn close(o: *const Open, r: *const Rank, accepted: []const u32) !void {
        var g = Graph.init(std.heap.c_allocator, r.s());
        defer g.deinit();
        var keep: [max_group]c_int = undefined;
        for (keep[0..o.n], accepted) |*rows, n| rows.* = @intCast(n + 1);
        const output = try o.kept(r, &g, keep[0..o.n]);
        try draft.remember(r, o.slots(), keep[0..o.n], try o.leading(&g, o.ids, keep[0..o.n]), output);
        for (o.records[0..o.n], o.kinds[0..o.n], o.counts[0..o.n], accepted) |record, kind, rows, n| if (record) |x| x.learn(kind, @intCast(rows - 1), n);
    }

    /// Rewinds the trunk to the first `keep[i]` rows of block i, whose output this is.
    fn kept(o: *const Open, r: *const Rank, g: *Graph, keep: []const c_int) !Array {
        for (keep, o.counts[0..o.n]) |n, rows| if (n < 1 or n > rows) return error.DraftRows;
        try layers.rewind(r.trunk, o.slots(), o.counts[0..o.n], keep);
        return o.leading(g, o.output, keep);
    }

    /// The first `keep[i]` rows of each block of `x` `[1, S, ..]`.
    fn leading(o: *const Open, g: *Graph, x: Array, keep: []const c_int) !Array {
        var parts: [max_group]Array = undefined;
        var from: c_int = 0;
        for (parts[0..o.n], keep, o.counts[0..o.n]) |*part, n, rows| {
            part.* = try g.sliceAxis(x, 1, from, from + n);
            from += rows;
        }
        return g.concat(parts[0..o.n], 1);
    }

    pub fn deinit(o: *const Open) void {
        _ = mlx.mlx_array_free(o.ids);
        _ = mlx.mlx_array_free(o.output);
    }
};

/// Where a request's next greedy round starts, in the numbers the host sends to every rank. Not its cache: a handle is
/// an address of this process that holds for one call, and the ranks would part.
pub const Next = struct {
    request: u32,
    at: u32,
    token: u32,

    fn of(f: *const abi.Forward) Next {
        return .{ .request = f.slots.slice()[0], .at = f.positions.slice()[0], .token = f.tokens.slice()[0] };
    }
};

/// The first guess after a greedy round, made while the host settles that round. It serves the next call only, and
/// only where that is `next`: both ranks see the same calls, so both use it or neither does.
pub const Ahead = struct {
    next: Next,
    /// `[1, 1]`, and the draft layer's output `[1, 1, H]` that gave it.
    id: Array,
    output: Array,
    /// Its lead is this row's of `leads`.
    leads: Array,
    row: usize,
    /// The layer's index rows before the next pair it reads.
    tail: Array,
    /// What the request's rounds so far kept, by the leads of their guesses.
    calib: Calibration,

    pub fn deinit(a: *const Ahead) void {
        for ([_]Array{ a.id, a.output, a.leads, a.tail }) |x| _ = mlx.mlx_array_free(x);
    }

    fn serves(a: *const Ahead, f: *const abi.Forward) bool {
        return std.meta.eql(a.next, Next.of(f));
    }
};

const Calibration = rounds.Calibration;

/// The chance taken for a guess the layer has not made yet, or whose lead nobody waits for.
const unread = 0.6;

/// How many of `most` guesses to verify, for the most expected tokens a ms by `round_ms`, a round's cost by its guesses.
/// `sure`: the layer's confidence in the first ones.
fn worth(calib: *const Calibration, sure: []const f32, most: usize, round_ms: []const f32) usize {
    var p: [max_drafts]f32 = @splat(unread);
    for (p[0..sure.len], sure) |*o, c| o.* = calib.probability(c);
    var costs: rounds.Costs = @splat(std.math.inf(f32));
    @memcpy(costs[1 .. most + 2], round_ms[0 .. most + 1]);
    return rounds.chooseRows(p[0..most], &costs).rows - 1;
}

/// How far the likeliest id of each row of `logits` `[S, V]`, `ids` `[S]`, leads the next one. Both ranks hold the same
/// logits, and a difference of two is the same number on every GPU, as a softmax need not be: they choose alike.
fn leads(g: *Graph, logits: Array, ids: Array) !Array {
    const at = try g.reshape(ids, &.{ -1, 1 });
    const others = try g.call(mlx.mlx_put_along_axis, .{ logits, at, try g.scalarLike(logits, -std.math.inf(f32)), -1 });
    const lead = try g.sub(try g.takeAlong(logits, at, -1), try g.max(others, -1, true));
    return g.astype(try g.reshape(lead, &.{-1}), .float32);
}

/// One request of a round.
const Lane = struct {
    f: *const abi.Forward,
    cache: [1]abi.Handle,
    at: [1]u32,
    /// Behind the committed token's pair once the layer has read it.
    h: draft.History,
    kind: budget.Record.Kind,
    record: ?*budget.Record = null,
    /// How many drafts its block holds: the host's copy, or as many guesses.
    drafts: usize,
    /// The block, `[1, S]`.
    ids: Array = .{},
    law: ?Array = null,
    /// Set for a request alone whose rounds are timed: the block holds the guesses that are worth their rows.
    calib: ?*const Calibration = null,
    /// The layer's confidence in its first guesses, those a further one was weighed after.
    sure: [max_drafts]f32 = undefined,
    known: usize = 0,

    fn init(l: *Lane, r: *const Rank, g: *Graph, f: *const abi.Forward) !void {
        if (f.tokens.len != 1 or f.slots.len != 1 or f.caches.len != 1 or f.positions.len != 1) return error.DraftRound;
        const ops = f.cache_ops orelse return error.DraftRound;
        l.* = .{
            .f = f,
            .cache = .{f.caches.slice()[0]},
            .at = .{f.positions.slice()[0]},
            .h = undefined,
            .kind = if (f.draft_ids.len > 0) .copy else .guess,
            .drafts = if (f.draft_ids.len > 0) copied(f) else @min(f.accept_cap, max_drafts),
        };
        l.h = .at(g, r.trunk.c, .{ .ops = ops, .caches = &l.cache, .positions = &l.at }, l.at[0]);
    }

    /// The ids of the host's copy a round may read: none past a stop, which the trunk says itself.
    fn copied(f: *const abi.Forward) usize {
        const most = f.draft_ids.slice()[0..@min(f.draft_ids.len, f.accept_cap, budget.max_drafts)];
        return for (most, 0..) |id, n| {
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) break n;
        } else most.len;
    }

    fn guesses(l: *const Lane) usize {
        return if (l.kind == .guess) l.drafts else 0;
    }

    /// How many guesses the round is worth, now that the last one made has the lead in `row` of `x`. Waits for it.
    fn weigh(l: *Lane, x: Array, row: usize) !usize {
        try kit.mlx_ops.evalMany(&.{x});
        const lead = (mlx.mlx_array_data_float32(x) orelse return error.NoData)[row];
        l.sure[l.known] = 1 / (1 + @exp(-lead));
        l.known += 1;
        return worth(l.calib.?, l.sure[0..l.known], l.guesses(), l.f.round_ms.slice());
    }

    /// The committed token and the host's copy after it.
    fn told(l: *const Lane, g: *Graph) !Array {
        var tokens: [1 + budget.max_drafts]u32 = undefined;
        tokens[0] = l.f.tokens.slice()[0];
        const n = if (l.kind == .copy) l.drafts else 0;
        @memcpy(tokens[1..][0..n], l.f.draft_ids.slice()[0..n]);
        return g.adopt(try host.hostIds(tokens[0 .. 1 + n]));
    }
};

/// Reads the round of `lanes` into the trunk in one forward, a request's copy where it carries one, else the draft
/// layer's guesses. The logits `[S, V]` are the graph's, the round the caller's.
fn read(r: *const Rank, g: *Graph, lanes: []Lane, ready: ?*const Ahead) !struct { open: Open, logits: Array } {
    for (lanes) |*l| if (l.guesses() == 0) {
        l.ids = try l.told(g);
    };
    try guess(r, g, lanes, ready);
    var o: Open = .{ .ops = lanes[0].f.cache_ops.?, .n = lanes.len };
    var ids: [max_group]Array = undefined;
    for (lanes, 0..) |*l, i| {
        o.requests[i] = l.f.slots.slice()[0];
        o.caches[i] = l.cache[0];
        o.at[i] = l.at[0];
        o.counts[i] = mlx.getShape(l.ids)[1];
        o.records[i] = l.record;
        o.kinds[i] = l.kind;
        ids[i] = l.ids;
    }
    const all = try g.concat(ids[0..lanes.len], 1);
    const output = try g.adopt((try layers.hidden(r, &.{ .slots = o.slots(), .counts = o.counts[0..o.n], .verify = true }, all, .all_rows)).?);
    const logits = try g.adopt(try ranks.logits(r, output, false));
    o.ids = g.escape(all);
    o.output = g.escape(output);
    return .{ .open = o, .logits = logits };
}

/// The blocks `[1, 1 + n]` of the lanes that guess: `t1`, then the draft layer's likeliest tokens, or drawn from its own
/// law at the round's temperature. Each lane guesses as deep as the deepest and keeps its own share. One that weighs
/// its guesses waits for each before the next, but not for the last it may make.
fn guess(r: *const Rank, g: *Graph, all: []Lane, ready: ?*const Ahead) !void {
    var asked: [max_group]*Lane = undefined;
    var hs: [max_group]draft.History = undefined;
    var firsts: [max_group]Array = undefined;
    var lasts: [max_group]Array = undefined;
    var laws: [max_group][max_drafts]Array = undefined;
    var count: usize = 0;
    var deepest: usize = 0;
    for (all) |*l| if (l.guesses() > 0) {
        asked[count] = l;
        hs[count] = l.h;
        firsts[count] = try g.adopt(try host.hostIds(l.f.tokens.slice()));
        lasts[count] = if (ready) |a| a.output else try hs[count].last();
        count += 1;
        deepest = @max(deepest, l.guesses());
    };
    if (count == 0) return;
    const lanes = asked[0..count];
    // A column a token, a row a lane.
    var ids: [1 + max_drafts]Array = undefined;
    ids[0] = try g.concat(firsts[0..count], 1);
    var before = try g.concat(lasts[0..count], 1);
    // The guesses to weigh: all but the last of these.
    const most = if (lanes[0].calib != null) deepest else 0;
    var made: usize = 0;
    if (ready) |a| {
        ids[1] = a.id;
        made = 1;
        if (made < most) deepest = try lanes[0].weigh(a.leads, a.row);
    }
    while (made < deepest) {
        const i = made;
        before = try draft.next(r, g, hs[0..count], ids[i], before);
        if (i == 0) for (lanes, hs[0..count]) |l, h| {
            l.h = h;
        };
        const logits = try draft.logits(r, g, before);
        var picks: [max_group]Array = undefined;
        var lead: ?Array = null;
        for (lanes, picks[0..count], laws[0..count], 0..) |l, *pick, *law, k| {
            const own = try allowed(g, try g.sliceAxis(logits, 0, @intCast(k), @intCast(k + 1)), l.f);
            const id = if (l.f.draft_temperature > 0) blk: {
                const cool = try g.mulScalar(try g.astype(own, .float32), 1 / l.f.draft_temperature);
                law[i] = try g.softmax(cool, -1, true);
                var key = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(key);
                try mlx.check(mlx.mlx_random_key(&key, l.f.draft_seed +% i));
                break :blk try g.call(mlx.mlx_random_categorical, .{ cool, -1, key });
            } else try g.argmax(own, -1, false);
            pick.* = try g.astype(try g.reshape(id, &.{ 1, 1 }), .int32);
            if (i + 1 < most) lead = try leads(g, own, id);
        }
        ids[i + 1] = try g.concat(picks[0..count], 1);
        made += 1;
        try kit.mlx_ops.asyncMany(if (lead) |x| &.{ ids[made], x } else &.{ids[made]});
        if (lead) |x| deepest = try lanes[0].weigh(x, 0);
    }
    for (lanes, laws[0..count], 0..) |l, *law, k| {
        const n = @min(l.guesses(), deepest);
        var own: [1 + max_drafts]Array = undefined;
        for (own[0 .. n + 1], ids[0 .. n + 1]) |*x, column| x.* = try g.sliceAxis(column, 1, @intCast(k), @intCast(k + 1));
        l.ids = try g.concat(own[0 .. n + 1], 1);
        if (l.f.draft_temperature > 0) l.law = try g.concat(law[0..n], 0);
    }
}

/// `logits` without the ids this request may not say.
fn allowed(g: *Graph, logits: Array, f: *const abi.Forward) !Array {
    if (f.suppress_mask.ctx == null) return logits;
    return g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalarLike(logits, -std.math.inf(f32)), logits);
}

/// The rows of a block to keep: `t1`, then each guess that is the trunk's own `picks` after the row before it, up to a
/// stop, which the trunk says itself.
fn accept(ids: []const u32, picks: []const u32, stops: []const u32) abi.Round {
    var out: abi.Round = .{ .n = 1, .rows = @intCast(ids.len) };
    while (out.n < ids.len and picks[out.n - 1] == ids[out.n] and std.mem.indexOfScalar(u32, stops, ids[out.n]) == null) out.n += 1;
    out.accepted = out.n - 1;
    out.next_token = picks[out.accepted];
    @memcpy(out.tokens[0..out.n], ids[0..out.n]);
    return out;
}

/// `ids` `[1, S]` in the host's type.
fn hostTokens(g: *Graph, ids: Array) !Array {
    return g.astype(try g.reshape(ids, &.{-1}), .uint32);
}

/// A greedy round, whole: reads the block, keeps the guesses the trunk agrees with and rewinds the slot to them.
/// `ahead` is the last round's guess, and then this one's.
pub fn step(r: *const Rank, ahead: *?Ahead, f: *const abi.Forward) !abi.Round {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var lanes: [1]Lane = undefined;
    const lane = &lanes[0];
    try lane.init(r, &g, f);
    const ready = if (ahead.*) |*a| (if (a.serves(f)) a else null) else null;
    if (ready) |a| {
        lane.h.rows += 1;
        lane.h.window = try g.keep(a.tail);
    } else if (lane.guesses() == 0) {
        // The layer reads the committed token's pair on its way to a guess.
        try draft.read(r, &g, (&lane.h)[0..1], &.{1}, try g.adopt(try host.hostIds(f.tokens.slice())), try lane.h.last());
    }
    var calib: Calibration = if (ready) |a| a.calib else .{ .head = true };
    if (f.round_ms.len > lane.guesses()) lane.calib = &calib;
    const block = try read(r, &g, &lanes, ready);
    const o = &block.open;
    defer o.deinit();
    drop(ahead);
    const picks = try g.argmax(try allowed(&g, block.logits, f), -1, false);
    const ids = try hostTokens(&g, o.ids);
    try kit.mlx_ops.asyncMany(&.{ picks, ids });
    // The next round begins with one of the picks: the layer reads them all and guesses on before the first is known.
    const h = &lane.h;
    const n = mlx.mlx_array_size(ids);
    const output = try draft.next(r, &g, h[0..1], try g.astype(try g.reshape(picks, &.{ 1, -1 }), .int32), o.output);
    const logits = try allowed(&g, try draft.logits(r, &g, output), f);
    const guesses = try g.astype(try g.argmax(logits, -1, false), .int32);
    const lead_of = try leads(&g, logits, guesses);
    try kit.mlx_ops.asyncMany(&.{ guesses, lead_of, output, h.window.? });
    try kit.mlx_ops.evalMany(&.{ picks, ids });
    var out = accept((mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint32(picks) orelse return error.NoData)[0..n], f.stop_ids.slice());
    for (lane.sure[0..@min(lane.known, n - 1, out.n)], 0..) |c, i| calib.observe(c, i < out.accepted);
    const row: c_int = @intCast(out.accepted);
    const turned: c_int = @intCast(n - out.n);
    try h.settle(turned + 1, try o.kept(r, &g, &.{@intCast(out.n)}));
    try draft.History.submit(h[0..1]);
    out.position = o.at[0] + out.n;
    ahead.* = .{
        .next = .{ .request = o.requests[0], .at = o.at[0] + out.n, .token = out.next_token },
        .id = g.escape(try g.reshape(try g.sliceAxis(guesses, 0, row, row + 1), &.{ 1, 1 })),
        .output = g.escape(try g.sliceAxis(output, 1, row, row + 1)),
        .leads = g.escape(lead_of),
        .row = out.accepted,
        .tail = g.escape(try h.before(turned)),
        .calib = calib,
    };
    return out;
}

pub fn drop(ahead: *?Ahead) void {
    if (ahead.*) |*a| a.deinit();
    ahead.* = null;
}

/// The first half of the rounds `fs`, which the host accepts itself: the blocks' logits and their guesses' laws go to
/// `outs`. `book` holds what the requests' rounds have kept, which sets the rows of each.
pub fn verify(r: *const Rank, book: *budget.Book, fs: []const abi.Forward, outs: []abi.ForwardOut) !Open {
    var g = Graph.init(std.heap.c_allocator, r.s());
    defer g.deinit();
    var all: [max_group]Lane = undefined;
    var offers: [max_group]budget.Offer = undefined;
    const lanes = all[0..fs.len];
    const round = book.next(fs.len);
    for (lanes, offers[0..fs.len], fs) |*l, *offer, *f| {
        try l.init(r, &g, f);
        const record = book.of(f.slots.slice()[0]);
        l.record = record;
        offer.* = record.offer(l.kind, l.drafts, f.draft_temperature > 0, round);
    }
    // The host has weighed the drafts of a request alone.
    if (lanes.len > 1) {
        budget.share(offers[0..lanes.len]);
        for (lanes, offers[0..lanes.len]) |*l, o| l.drafts = o.take;
    }
    const block = try read(r, &g, lanes, null);
    const open = block.open;
    errdefer open.deinit();
    const wide = try g.astype(block.logits, .float32);
    const ids = try hostTokens(&g, open.ids);
    try kit.mlx_ops.asyncMany(&.{wide});
    try kit.mlx_ops.evalMany(&.{ids});
    const tokens = (mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..mlx.mlx_array_size(ids)];
    var from: usize = 0;
    for (outs, lanes, open.counts[0..open.n]) |*out, *l, rows| {
        const n: usize = @intCast(rows);
        out.round = .{ .n = @intCast(n), .rows = @intCast(n) };
        @memcpy(out.round.tokens[0..n], tokens[from..][0..n]);
        out.logits = .{ .ctx = g.escape(try g.sliceAxis(wide, 0, @intCast(from), @intCast(from + n))).ctx };
        if (l.law) |law| out.draft_probs = .{ .ctx = g.escape(law).ctx };
        from += n;
    }
    return open;
}

const testing = std.testing;

test "glm53_tp: a round keeps the guesses the trunk says itself, and never a stop" {
    for ([_]struct { [4]u32, []const u32, u32, u32 }{
        .{ .{ 5, 6, 7, 8 }, &.{}, 4, 8 },
        .{ .{ 5, 9, 7, 8 }, &.{}, 2, 9 },
        .{ .{ 9, 6, 7, 8 }, &.{}, 1, 9 },
        .{ .{ 5, 6, 7, 8 }, &.{6}, 2, 6 },
    }) |c| {
        const got = accept(&.{ 4, 5, 6, 7 }, &c[0], c[1]);
        try testing.expectEqual(c[2], got.n);
        try testing.expectEqual(c[2] - 1, got.accepted);
        try testing.expectEqual(c[3], got.next_token);
        try testing.expectEqual(4, got.rows);
        try testing.expectEqualSlices(u32, ([_]u32{ 4, 5, 6, 7 })[0..c[2]], got.tokens[0..c[2]]);
    }
}

test "glm53_tp: a kept guess is known by its request, position and token, wherever a rank holds the cache" {
    var places: [2]u8 = undefined;
    const round = struct {
        fn round(request: *const [1]u32, at: *const [1]u32, token: *const [1]u32, cache: *const [1]abi.Handle) abi.Forward {
            return .{ .mode = .decode, .rows = 1, .slots = .of(request), .positions = .of(at), .tokens = .of(token), .caches = .of(cache) };
        }
    }.round;
    var ahead: Ahead = undefined;
    ahead.next = .of(&round(&.{17}, &.{40}, &.{9}, &.{@ptrCast(&places[0])}));
    // Rank 0 runs a request alone from several places of its scheduler, and its handle moves with the stack.
    for (&places) |*place| try testing.expect(ahead.serves(&round(&.{17}, &.{40}, &.{9}, &.{@ptrCast(place)})));
    // A worker holds every request that runs alone in one place.
    for ([_][3]u32{ .{ 18, 40, 9 }, .{ 17, 41, 9 }, .{ 17, 40, 8 } }) |x| {
        try testing.expect(!ahead.serves(&round(x[0..1], x[1..2], x[2..3], &.{@ptrCast(&places[0])})));
    }
}

test "glm53_tp: a round verifies the guesses that are worth their rows, and learns from what was kept" {
    const ms = [_]f32{ 20, 25, 30, 34 };
    var calib: Calibration = .{ .head = true };
    try testing.expectEqual(3, worth(&calib, &.{ 0.98, 0.95 }, 3, &ms));
    try testing.expectEqual(1, worth(&calib, &.{ 0.95, 0.3 }, 3, &ms));
    try testing.expectEqual(0, worth(&calib, &.{0.2}, 3, &ms));
    // The budget's last tokens leave no room for more.
    try testing.expectEqual(1, worth(&calib, &.{0.98}, 1, &ms));
    for (0..20) |_| calib.observe(0.95, false);
    try testing.expectEqual(0, worth(&calib, &.{0.95}, 3, &ms));
}

test "glm53_tp: a guess leads by its distance to the next likeliest id" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = Graph.init(testing.allocator, s);
    defer g.deinit();
    const logits = try g.astype(try g.fromSlice(f32, &.{ 1, 4, 2.5, -1, 3, 0, 3, 2 }, &.{ 2, 4 }), .bfloat16);
    const x = try leads(&g, logits, try g.argmax(logits, -1, false));
    try kit.mlx_ops.evalMany(&.{x});
    try testing.expectEqualSlices(f32, &.{ 1.5, 0 }, (mlx.mlx_array_data_float32(x) orelse return error.NoData)[0..2]);
}
