//! Draft rounds on one rank: guesses from the draft layer or the block drafter, or a copy of the context the host found, read by the trunk
//! as one block behind the committed token. The ranks run a round on the same ids and join every sum, so they keep the
//! same rows; the host compares what they committed.
//! How a round is laid out and weighed follows thoro's glm53_tp add-on (MIT), itself after mlx-serve's glm5_next.

const std = @import("std");
const kit = @import("mlx_serve");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const host = kit.bases.kda_hybrid.host;
const rounds = kit.spec.rounds;
const max_drafts = @import("../config.zig").max_drafts;
const fwd = @import("forward.zig");
const draft = @import("draft.zig");
const block_drafter = @import("block.zig");

const Array = mlx.mlx_array;
const Model = fwd.Model;
const Step = fwd.Step;
const Calibration = rounds.Calibration;

/// What the rounds keep between calls.
pub const State = struct {
    /// The guess after the last call, where that was a greedy round.
    ahead: ?Ahead = null,
    /// A block between `verify` and `finish`.
    open: ?Open = null,
    /// How often guesses of each confidence were kept, since the last prompt.
    calib: Calibration = .{ .head = true },
    pace: Pace = .{},

    /// Before any call but `finish`: a block nobody finished belongs to a request that is gone.
    pub fn close(t: *State) void {
        if (t.open) |*o| if (o.pairs) |x| freeAll(&x);
        t.open = null;
    }

    pub fn deinit(t: *State) void {
        t.close();
        t.drop();
    }

    /// The guess made ahead for the round `f` asks for, if there is one. A drawn guess needs the law it was drawn from,
    /// which the guess after a greedy round is made without.
    pub fn ready(t: *const State, f: *const abi.Forward) ?*const Ahead {
        const a = if (t.ahead) |*x| x else return null;
        const same = a.slot == f.slots.slice()[0] and a.at == f.positions.slice()[0] and a.token == f.tokens.slice()[0];
        return if (same and f.draft_temperature <= 0) a else null;
    }

    pub fn drop(t: *State) void {
        if (t.ahead) |*a| {
            freeAll(&.{ a.id, a.output, a.leads, a.k, a.v });
            if (a.picks) |x| freeAll(&.{x});
        }
        t.ahead = null;
    }
};

/// What a round of the block drafter costs by the rows it checks, from the rounds this rank ran. The server times rounds
/// too, but once, with one id in every row: those rows share their experts, where a real text's rows each read others.
const Pace = struct {
    /// Milliseconds, first those of two M5 Ultras on real texts. Only their ratios count.
    ms: [1 + max_drafts]f32 = .{ 49, 63, 73, 84, 92, 100, 109, 118 },
    began: f64 = 0,

    fn start(p: *Pace) void {
        p.began = now();
    }

    /// The round of `rows` rows is over. The others' costs move along a little: a longer text slows every round.
    fn stop(p: *Pace, rows: usize) void {
        p.took(rows, @floatCast(now() - p.began));
    }

    fn took(p: *Pace, rows: usize, ms: f32) void {
        if (rows == 0 or rows > p.ms.len or !(ms > 0)) return;
        // A stall says nothing about the next round.
        const off = std.math.clamp(ms / p.ms[rows - 1], 0.7, 1.4);
        for (&p.ms, 1..) |*x, n| x.* *= 1 + (off - 1) * @as(f32, if (n == rows) 0.1 else 0.03);
        // No round is cheaper than one of fewer rows.
        for (p.ms[1..], p.ms[0 .. p.ms.len - 1]) |*x, less| x.* = @max(x.*, less);
    }

    fn now() f64 {
        var base: std.c.mach_timebase_info_data = undefined;
        _ = std.c.mach_timebase_info(&base);
        return @as(f64, @floatFromInt(std.c.mach_absolute_time())) * @as(f64, @floatFromInt(base.numer)) / @as(f64, @floatFromInt(base.denom)) / 1e6;
    }
};

fn freeAll(xs: []const Array) void {
    for (xs) |x| _ = mlx.mlx_array_free(x);
}

/// The first guess after a greedy round, made while the host settles that round. It serves the next call only, and only
/// the same slot at `at` with `token`: the ranks see the same calls, so all use it or none does.
const Ahead = struct {
    /// The request, by the host's number for it, which means the same request on every rank. Its cache handle does not
    /// do: it is an address on the host's stack, and where one rank found it again and the other did not, only one
    /// would enter the layer's exchanges.
    slot: u32,
    at: u32,
    token: u32,
    /// `[1, 1]`, and the layer's output `[1, 1, hidden]` that gave it.
    id: Array,
    output: Array,
    /// Its lead is this row's of `leads`.
    leads: Array,
    row: usize,
    /// The layer's row for `token`, which the host cut from the cache with the rows after the round.
    k: Array,
    v: Array,
    /// The tokens it read `[1, topk]`, for the guesses after it; null where it read all.
    picks: ?Array,
};

const Open = struct {
    st: Step,
    rows: u32,
    /// For the draft layer: the committed token and the guesses after it `[1, rows]`, and the trunk's output for them
    /// `[1, rows, hidden]`.
    pairs: ?[2]Array,
    sure: [max_drafts]f32,
    known: usize,
};

/// A call's round: one slot, one committed token.
fn stepOf(f: *const abi.Forward) !Step {
    if (f.tokens.len != 1 or f.slots.len != 1 or f.caches.len != 1 or f.positions.len != 1) return error.DraftRound;
    return .{ .ops = f.cache_ops orelse return error.DraftRound, .cache = f.caches.slice()[0], .at = f.positions.slice()[0], .rows = 1 };
}

fn moved(st: Step, by: u32, rows: u32) Step {
    var y = st;
    y.at += by;
    y.rows = rows;
    return y;
}

/// `logits` without the ids this request may not say.
fn allowed(g: *Graph, logits: Array, f: *const abi.Forward) !Array {
    if (f.suppress_mask.ctx == null) return logits;
    return g.where(.{ .ctx = f.suppress_mask.ctx }, try g.scalarLike(logits, -std.math.inf(f32)), logits);
}

/// How far the likeliest id of each row of `logits` `[rows, vocab]`, `ids` `[rows]`, leads the next one. The ranks hold
/// the same logits, and a difference of two is the same number on every GPU, as a softmax need not be: they choose
/// alike.
fn leadsOf(g: *Graph, logits: Array, ids: Array) !Array {
    const at = try g.reshape(ids, &.{ -1, 1 });
    const others = try g.call(mlx.mlx_put_along_axis, .{ logits, at, try g.scalarLike(logits, -std.math.inf(f32)), -1 });
    const lead = try g.sub(try g.takeAlong(logits, at, -1), try g.max(others, -1, true));
    return g.astype(try g.reshape(lead, &.{-1}), .float32);
}

/// Whether the block is worth one more guess, of which the layer is `sure[n - 1]` confident, by the most expected
/// tokens a ms. `round_ms`: a round's cost by its guesses.
///
/// This may not look at the guess itself. The host's rule for a drawn guess gives the trunk's own law only if what is
/// checked was settled without it: `sure` comes from the layer's law, before the draw counts.
fn worthOneMore(calib: *const Calibration, sure: []const f32, round_ms: []const f32) bool {
    const n = sure.len;
    if (round_ms.len < n + 1) return true;
    var p: [max_drafts]f32 = undefined;
    for (p[0..n], sure) |*o, c| o.* = calib.probability(c);
    var costs: rounds.Costs = @splat(std.math.inf(f32));
    @memcpy(costs[1 .. n + 2], round_ms[0 .. n + 1]);
    var tokens: f32 = 1;
    var alive: f32 = 1;
    for (p[0 .. n - 1]) |x| {
        alive *= x;
        tokens += alive;
    }
    return (tokens + alive * p[n - 1]) / costs[n + 1] > tokens / costs[n];
}

/// How many of a block's guesses to check, by the same count of expected tokens a ms.
///
/// The drafter tells how sure it is of each guess after the ones before it were drawn. So guesses that were drawn are
/// weighed one after another, and the first that is not worth its row ends the block: were a later one to bring it back,
/// its own draw would have a say in whether it is checked. The likeliest ids have no law to keep, so all are weighed.
fn worthOf(calib: *const Calibration, sure: []const f32, round_ms: []const f32, drawn: bool) usize {
    if (round_ms.len < sure.len + 1) return sure.len;
    if (drawn) {
        for (1..sure.len + 1) |n| if (!worthOneMore(calib, sure[0..n], round_ms)) return n - 1;
        return sure.len;
    }
    var most: usize = 0;
    var tokens: f32 = 1;
    var alive: f32 = 1;
    var top = tokens / round_ms[0];
    for (sure, 1..) |c, n| {
        alive *= calib.probability(c);
        tokens += alive;
        if (tokens / round_ms[n] > top) {
            top = tokens / round_ms[n];
            most = n;
        }
    }
    return most;
}

const Block = struct {
    /// `[1, rows]`: the committed token, then the guesses.
    ids: Array,
    /// The law `[rows - 1, vocab]` its guesses were drawn from; null when none was drawn.
    law: ?Array = null,
    /// The layer's confidence in the first guesses, those that were weighed.
    sure: [max_drafts]f32 = undefined,
    known: usize = 0,
};

/// The committed token and the host's copy after it.
fn copied(g: *Graph, m: *const Model, f: *const abi.Forward) !Block {
    var ids: [1 + max_drafts]u32 = undefined;
    ids[0] = f.tokens.slice()[0];
    var n: usize = 1;
    const copy = f.draft_ids.slice();
    for (copy[0..@min(copy.len, f.accept_cap, m.c.guesses())]) |id| {
        // The trunk says a stop itself, so none is read past.
        if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) break;
        ids[n] = id;
        n += 1;
    }
    return .{ .ids = try g.adopt(try host.hostIds(ids[0..n])) };
}

/// The block to verify, guessed by the block drafter.
fn blockGuesses(g: *Graph, m: *const Model, t: *State, f: *const abi.Forward, st: Step) !Block {
    t.pace.start();
    const most: usize = if (f.draft_ids.len > 0 or st.at == 0) 0 else @min(f.accept_cap, m.c.guesses());
    if (most == 0) return copied(g, m, f);
    const n: c_int = @intCast(most);
    const token = f.tokens.slice()[0];
    const output = try g.sliceAxis(try block_drafter.guess(g, m, &st, token), 1, 0, n);
    const from = try block_drafter.likely(g, m, output, if (f.suppress_mask.ctx == null) null else .{ .ctx = f.suppress_mask.ctx });
    const y = try block_drafter.choose(g, m, output, from, token, @max(f.draft_temperature, 0), f.draft_seed, &t.pace.ms);
    try kit.mlx_ops.evalMany(&.{y.told});
    const told = (mlx.mlx_array_data_float32(y.told) orelse return error.NoData)[0 .. 2 * most + t.pace.ms.len];
    // The first rank's: ranks that weighed the guesses by costs of their own would check different numbers of them.
    @memcpy(&t.pace.ms, told[2 * most ..]);
    const ms = if (f.round_ms.len > 0) f.round_ms.slice() else &t.pace.ms;
    var out: Block = .{ .ids = undefined };
    var ids: [1 + max_drafts]u32 = undefined;
    ids[0] = token;
    for (told[0..most], told[most..][0..most], ids[1..][0..most], out.sure[0..most]) |id, sure, *a, *b| {
        // Outside the vocabulary, a rank went wrong.
        if (!(id >= 0 and id < @as(f32, @floatFromInt(m.c.vocab)))) return error.DraftRound;
        a.* = @intFromFloat(id);
        b.* = sure;
    }
    const drawn = f.draft_temperature > 0;
    // Nothing after a stop is checked. A greedy round leaves the stop out too, since the trunk says it itself.
    const whole = for (ids[1..][0..most], 0..) |id, i| {
        if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) break if (drawn) i + 1 else i;
    } else most;
    out.known = @min(whole, worthOf(&t.calib, out.sure[0..most], ms, drawn));
    out.ids = try g.adopt(try host.hostIds(ids[0 .. 1 + out.known]));
    if (drawn and out.known > 0) out.law = try y.law(g, @intCast(out.known), m.c.vocab);
    return out;
}

/// The block to verify. The layer reads the committed token's pair on the way, whether it guesses or not.
fn guesses(g: *Graph, m: *const Model, t: *State, f: *const abi.Forward, st: Step) !Block {
    if (m.c.block != null) return blockGuesses(g, m, t, f, st);
    const token = try g.adopt(try host.hostIds(f.tokens.slice()));
    const most = if (f.draft_ids.len > 0) 0 else @min(f.accept_cap, m.c.guesses());
    const cool = f.draft_temperature > 0;
    const ready = t.ready(f);

    if (ready) |a| {
        try kit.mlx_ops.asyncMany(&try draft.put(g, m, st, a.k, a.v));
    } else if (most == 0) {
        try kit.mlx_ops.asyncMany(&try draft.add(g, m, st, token, try draft.lastOutput(g, &st, m.c.outputEntry())));
    }
    if (most == 0) return copied(g, m, f);

    var y: Block = .{ .ids = undefined };
    var ids: [1 + max_drafts]Array = undefined;
    var laws: [max_drafts]Array = undefined;
    ids[0] = token;
    var aside: fwd.Aside = .{};
    // Until the first guess has more tokens than it picks, all are read; a round's other rows may have had more.
    const chosen = st.held() - 1 > m.c.index_topk;
    var output: Array = .{};
    var made: usize = 0;
    const weighs = f.round_ms.len > most;
    while (made < most) {
        const i = made;
        var lead: Array = undefined;
        var row: usize = 0;
        if (i == 0 and ready != null) {
            const a = ready.?;
            ids[1], output, lead, row = .{ a.id, a.output, a.leads, a.row };
            if (chosen) aside.picks = a.picks orelse return error.DraftRound;
        } else {
            const before = if (i == 0) try draft.lastOutput(g, &st, m.c.outputEntry()) else output;
            const said = try draft.guess(g, m, moved(st, @intCast(i), 1), ids[i], before, if (i == 0) null else &aside);
            output = said.output;
            if (i == 0 and chosen) aside.picks = said.picks orelse return error.DraftRound;
            if (said.unread) |x| output = try g.adopt(try fwd.after(output, &.{x}));
            const logits = try allowed(g, try (draft.Guess{ .output = output, .fresh = null, .unread = null, .picks = null }).logits(g, m), f);
            const top = try g.argmax(logits, -1, false);
            lead = try leadsOf(g, logits, top);
            var id = top;
            if (cool) {
                const law = try g.mulScalar(try g.astype(logits, .float32), 1 / f.draft_temperature);
                laws[i] = try g.softmax(law, -1, true);
                var key = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(key);
                try mlx.check(mlx.mlx_random_key(&key, f.draft_seed +% i));
                id = try g.call(mlx.mlx_random_categorical, .{ law, -1, key });
            }
            ids[i + 1] = try g.astype(try g.reshape(id, &.{ 1, 1 }), .int32);
            try kit.mlx_ops.asyncMany(&.{ ids[i + 1], lead });
        }
        made += 1;
        if (!weighs) continue;
        try kit.mlx_ops.evalMany(&.{lead});
        const by = (mlx.mlx_array_data_float32(lead) orelse return error.NoData)[row];
        y.sure[i] = 1 / (1 + @exp(-if (cool) by / f.draft_temperature else by));
        if (!worthOneMore(&t.calib, y.sure[0..made], f.round_ms.slice())) {
            made -= 1;
            break;
        }
        y.known = made;
    }
    y.ids = try g.concat(ids[0 .. made + 1], 1);
    if (cool and made > 0) y.law = try g.concat(laws[0..made], 0);
    return y;
}

/// The rows of a block to keep: the committed token, then each guess that is the trunk's own pick after the row before
/// it, up to a stop, which the trunk says itself.
fn accept(ids: []const u32, picks: []const u32, stops: []const u32) abi.Round {
    var out: abi.Round = .{ .n = 1, .rows = @intCast(ids.len) };
    while (out.n < ids.len and picks[out.n - 1] == ids[out.n] and std.mem.indexOfScalar(u32, stops, ids[out.n]) == null) out.n += 1;
    out.accepted = out.n - 1;
    out.next_token = picks[out.accepted];
    @memcpy(out.tokens[0..out.n], ids[0..out.n]);
    return out;
}

/// The trunk's rows for a block. The draft layer adds the pairs of the rows a round keeps later.
fn read(m: *const Model, st: Step, ids: Array) !Array {
    return if (m.c.block != null) block_drafter.trunk(m, st, ids) else draft.trunk(m, st, ids, false);
}

/// `ids` `[1, rows]` in the host's type.
fn hostTokens(g: *Graph, ids: Array) !Array {
    return g.astype(try g.reshape(ids, &.{-1}), .uint32);
}

/// A greedy round, whole: reads the block and keeps the guesses the trunk agrees with. The host cuts the other rows.
pub fn step(m: *const Model, t: *State, f: *const abi.Forward) !abi.Round {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    t.close();
    const st = try stepOf(f);
    const block = try guesses(&g, m, t, f, st);
    const n: u32 = @intCast(mlx.mlx_array_size(block.ids));
    const output = try g.adopt(try read(m, moved(st, 0, n), block.ids));
    const picks = try g.argmax(try allowed(&g, try g.adopt(try fwd.logits(m, output)), f), -1, false);
    const ids = try hostTokens(&g, block.ids);
    try kit.mlx_ops.asyncMany(&.{ picks, ids });
    t.drop();
    if (m.c.block != null) return settled(t, f, st, &block, picks, ids);
    // The next round begins with one of the picks: the layer reads them all and guesses on before the first is known.
    const said = try draft.guess(&g, m, moved(st, 1, n), try g.astype(try g.reshape(picks, &.{ 1, -1 }), .int32), output, null);
    const logits = try allowed(&g, try said.logits(&g, m), f);
    const next = try g.argmax(logits, -1, false);
    const leads = try leadsOf(&g, logits, next);
    const fresh = said.fresh.?;
    try kit.mlx_ops.asyncMany(&.{ next, leads, said.output, fresh[0], fresh[1] });
    if (said.unread orelse said.picks) |x| try kit.mlx_ops.asyncMany(&.{x});
    const out = try settled(t, f, st, &block, picks, ids);
    const row: c_int = @intCast(out.accepted);
    // Slices would hold on to nothing longer than a round's few rows.
    t.ahead = .{
        .slot = f.slots.slice()[0],
        .at = st.at + out.n,
        .token = out.next_token,
        .id = g.escape(try g.astype(try g.reshape(try g.sliceAxis(next, 0, row, row + 1), &.{ 1, 1 }), .int32)),
        .output = g.escape(try g.sliceAxis(said.output, 1, row, row + 1)),
        .leads = g.escape(try g.keep(leads)),
        .row = out.accepted,
        .k = g.escape(try g.sliceAxis(fresh[0], 2, row, row + 1)),
        .v = g.escape(try g.sliceAxis(fresh[1], 2, row, row + 1)),
        .picks = if (said.picks) |x| g.escape(try g.sliceAxis(x, 0, row, row + 1)) else null,
    };
    return out;
}

/// Reads what the trunk picked `[rows]` after each of the block's `ids` `[rows]`, and keeps the guesses it agrees with.
fn settled(t: *State, f: *const abi.Forward, st: Step, block: *const Block, picks: Array, ids: Array) !abi.Round {
    try kit.mlx_ops.evalMany(&.{ picks, ids });
    const n = mlx.mlx_array_size(ids);
    var out = accept((mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n], (mlx.mlx_array_data_uint32(picks) orelse return error.NoData)[0..n], f.stop_ids.slice());
    learn(t, block.sure[0..block.known], out.accepted);
    t.pace.stop(n);
    out.position = st.at + out.n;
    return out;
}

fn learn(t: *State, sure: []const f32, accepted: u32) void {
    // A guess after a refused one was never judged.
    for (sure[0..@min(sure.len, accepted + 1)], 0..) |c, i| t.calib.observe(c, i < accepted);
}

/// The first half of a round the host accepts itself: the block's logits and its guesses' law go to `out`.
pub fn verify(m: *const Model, t: *State, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    t.close();
    const st = try stepOf(f);
    const block = try guesses(&g, m, t, f, st);
    t.drop();
    const n: u32 = @intCast(mlx.mlx_array_size(block.ids));
    const output = try g.adopt(try read(m, moved(st, 0, n), block.ids));
    const logits = try g.astype(try g.adopt(try fwd.logits(m, output)), .float32);
    const ids = try hostTokens(&g, block.ids);
    try kit.mlx_ops.asyncMany(&.{logits});
    try kit.mlx_ops.evalMany(&.{ids});
    out.round = .{ .n = n, .rows = n };
    @memcpy(out.round.tokens[0..n], (mlx.mlx_array_data_uint32(ids) orelse return error.NoData)[0..n]);
    out.logits = .{ .ctx = g.escape(logits).ctx };
    if (block.law) |law| out.draft_probs = .{ .ctx = g.escape(law).ctx };
    const pairs: ?[2]Array = if (m.c.block != null) null else .{ g.escape(block.ids), g.escape(output) };
    t.open = .{ .st = st, .rows = n, .pairs = pairs, .sure = block.sure, .known = block.known };
}

/// The second half: the committed token and the first `accepted` guesses stay. For the draft layer, their pairs join the layer's entry with
/// the trunk's outputs; the committed token's is there. Returns the position after them.
pub fn finish(m: *const Model, t: *State, accepted: u32) !u64 {
    const o = t.open orelse return error.DraftRound;
    defer t.close();
    if (accepted >= o.rows) return error.DraftRound;
    learn(t, o.sure[0..o.known], accepted);
    t.pace.stop(o.rows);
    if (o.pairs) |pairs| if (accepted > 0) {
        var g = Graph.init(std.heap.c_allocator, m.s);
        defer g.deinit();
        const n: c_int = @intCast(accepted);
        try kit.mlx_ops.asyncMany(&try draft.add(&g, m, moved(o.st, 1, accepted), try g.sliceAxis(pairs[0], 1, 1, 1 + n), try g.sliceAxis(pairs[1], 1, 0, n)));
    };
    return @as(u64, o.st.at) + 1 + accepted;
}

const testing = std.testing;

test "glm54_tp: a round keeps the guesses the trunk says itself, and never a stop" {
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
        try testing.expectEqualSlices(u32, ([_]u32{ 4, 5, 6, 7 })[0..c[2]], got.tokens[0..c[2]]);
    }
}

test "glm54_tp: a guess is checked where it is worth its row, and the rounds teach how often it is kept" {
    const ms = [_]f32{ 48, 58, 66, 74, 82, 90 };
    var t: State = .{};
    try testing.expect(worthOneMore(&t.calib, &.{0.9}, &ms));
    try testing.expect(worthOneMore(&t.calib, &.{ 0.9, 0.8 }, &ms));
    try testing.expect(!worthOneMore(&t.calib, &.{0.1}, &ms));
    try testing.expect(!worthOneMore(&t.calib, &.{ 0.9, 0.05 }, &ms));
    // Nothing timed: every guess is checked.
    try testing.expect(worthOneMore(&t.calib, &.{0.1}, &.{}));
    // Only the first refused guess was judged.
    for (0..30) |_| learn(&t, &.{ 0.9, 0.5 }, 0);
    try testing.expect(!worthOneMore(&t.calib, &.{0.9}, &ms));
    try testing.expectEqual(@as(f32, 0.5), t.calib.probability(0.5));
}

test "glm54_tp: the rounds teach what rows cost, and a stall does not" {
    var p: Pace = .{};
    const first = p;
    p.took(4, 5000);
    for (p.ms, first.ms) |x, y| try testing.expect(x >= y and x < 1.05 * y);
    // Rows that cost nothing more are worth the least of guesses.
    for (0..200) |_| for (1..9) |n| p.took(n, 60);
    for (p.ms) |x| try testing.expectApproxEqAbs(@as(f32, 60), x, 6);
    // Rounds of one size alone keep the others above and below them.
    for (0..200) |_| p.took(5, 120);
    try testing.expectApproxEqAbs(@as(f32, 120), p.ms[4], 2);
    for (p.ms[1..], p.ms[0..7]) |x, less| try testing.expect(x >= less);
}

test "glm54_tp: of a block, the guesses worth their rows are checked" {
    const ms = [_]f32{ 43, 56, 63, 71, 77, 83, 82, 82 };
    const calib: Calibration = .{ .head = true };
    const all = [_]f32{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
    try testing.expectEqual(@as(usize, 7), worthOf(&calib, &all, &ms, false));
    try testing.expectEqual(@as(usize, 7), worthOf(&calib, &all, &ms, true));
    try testing.expectEqual(@as(usize, 0), worthOf(&calib, &@as([7]f32, @splat(0.1)), &ms, false));
    // The first guess is not worth its row alone, but with the ones after it.
    const later = [_]f32{ 0.29, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 };
    try testing.expectEqual(@as(usize, 7), worthOf(&calib, &later, &ms, false));
    try testing.expectEqual(@as(usize, 0), worthOf(&calib, &later, &ms, true));
    try testing.expectEqual(@as(usize, 2), worthOf(&calib, &.{ 0.9, 0.9, 0.05, 0.9, 0.9, 0.9, 0.9 }, &ms, true));
    // Nothing timed: every guess is checked.
    try testing.expectEqual(@as(usize, 7), worthOf(&calib, &@as([7]f32, @splat(0.1)), &.{}, true));
}
