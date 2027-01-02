//! Draft rounds, as the server asks for them (`NativeDrafter`): each request's committed token and the tokens guessed behind it, by the
//! drafter or copied by the host from the context, are read by the target in one forward of all requests, and the guesses it agrees with
//! stay. Both ranks of a pair run every round on the same ids and see the same picks. The host cuts the rejected rows off its caches.

const std = @import("std");
const kit = @import("mlx_serve");
const budget = @import("budget.zig");
const chances = @import("chances.zig");
const config = @import("../config.zig");
const drafter = @import("drafter.zig");
const drawing = @import("drawn.zig");
const forms = @import("forms.zig");
const fast = @import("fast/fast.zig");
const gap = @import("gap.zig");
const indexer = @import("indexer.zig");
const engram = @import("engram.zig");
const start = @import("start.zig");
const trial = @import("trial.zig");
const weights = @import("weights.zig");

const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const A = mlx.mlx_array;
const Graph = ops.Graph;
const Verdict = abi.Verdict;
const learned = kit.spec.rounds;
const shape = ops.shape;

/// Requests a round takes: the caches of two launches, which one pass makes beside each other.
const max_users = 2 * fast.attn.max_users;
/// Rows a round reads for all its requests. The experts go through a plan up to `fast.experts.round_plan_rows`; MLX makes the 8-bit products past
/// 128, so those rows have other last bits.
pub const max_rows = 384;
/// Rows the drafter reads in a pass.
const draft_rows = fast.attn.decode_rows;

/// The newest rows a slot's latest forward read: a round goes on behind one of them.
const Trail = struct {
    /// Tokens before the first of them.
    at: u32,
    rows: u32,
    /// `[rows, hidden]`, behind the target's final norm.
    hidden: A,
    /// Of each target layer all the forward's, `[any, best]`; the trail's own begin `back` rows before their end. A prompt has more of them than of `hidden`.
    picks: []?A,
    back: c_int,
    /// Drafts behind one of the rows, begun while the host settles the round before. They are good as long as the rows are: until the slot's
    /// next forward or its end, whatever other slots do. The ranks see the same calls, so both use them or neither does.
    begun: ?Begun = null,
    /// Also set when the next sampled draft waits for the host. A changed
    /// batch discards the reservation and draws from the new call's seed.
    proposal: ?Proposal = null,

    fn deinit(t: *const Trail, a: std.mem.Allocator) void {
        _ = mlx.mlx_array_free(t.hidden);
        if (t.begun) |*x| x.deinit();
        for (t.picks) |p| if (p) |x| {
            _ = mlx.mlx_array_free(x);
        };
        a.free(t.picks);
    }

    /// Whether the drafts begun here go on where the block of `l` begins.
    fn fits(t: *const Trail, l: *const Lane) bool {
        if (t.proposal != null) return false;
        return if (t.begun) |x| x.at == l.at and x.first == l.ids[0] else false;
    }

    /// The row of the last of `past` tokens, if it is here.
    fn row(t: *const Trail, past: u32) ?c_int {
        return if (past > t.at and past - t.at <= t.rows) @intCast(past - t.at - 1) else null;
    }
};

const Proposal = struct {
    /// Of `Rounds.batch`.
    group: bool = false,
    round: u64,
    users: usize,
    row: usize,
    at: u32,
    first: u32,
    seed: u64,
    temperature: f32,
    stops: u64,

    fn stopKey(f: *const abi.Forward) u64 {
        return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(f.stop_ids.slice()));
    }

    fn matches(p: Proposal, f: *const abi.Forward, l: *const Lane, users: usize, row: usize) bool {
        return p.users == users and p.row == row and p.at == l.at and p.first == l.ids[0] and
            p.temperature == f.draft_temperature and p.stops == stopKey(f);
    }
};

/// One request's row of the drafts `made` for several, behind `at` tokens and the token `first`.
const Begun = struct {
    at: u32,
    first: u32,
    row: usize,
    made: drafter.Drafts,
    /// Begun behind the trunk (`gap.behind`) or for a group at a round's end (`Rounds.drawAhead`), and not yet read by a round.
    behind: bool = false,
    /// Row zero owns the whole batch. A partial batch is redrawn.
    saved: ?drawing.Saved = null,

    fn deinit(x: *const Begun) void {
        if (x.saved) |*s| s.deinit();
        for ([_]A{ x.made.ids, x.made.sure }) |y| _ = mlx.mlx_array_free(y);
    }
};

/// A request in a round. Its block is `ids[0]`, the committed token, and `n` guesses.
const Lane = struct {
    slot: u32,
    /// Tokens before the block.
    at: u32,
    ids: [abi.max_round_tokens]u32 = undefined,
    n: u32 = 0,
    /// Whose guesses they are. The drafter is `sure` of each of its own.
    from: enum { nobody, drafter, host } = .nobody,
    sure: [budget.max_drafts]f32 = undefined,
    draw_row: ?usize = null,
    warm: bool = false,
    ahead: bool = false,
    /// Of a round that went on behind begun layers: the token before its first one.
    before: ?u32 = null,

    fn block(l: *const Lane) []const u32 {
        return l.ids[0 .. 1 + l.n];
    }
};

/// What is kept of a request until the host releases its slot.
const Record = struct {
    /// How many of the host's copied tokens have stayed: they come without a confidence.
    copies: learned.CopyStats = .{},
    gain: Gain = .{},
    /// The group rounds it still goes without the drafter, and how many the next time.
    rest: u32 = 0,
    wait: u32 = rest_rounds,
    /// Tokens before a round right behind the last one, 0 before the first.
    next: u32 = 0,
    /// The host took plain steps between the last two rounds, as it does while drafts lose.
    gap: bool = false,
    /// A round broke off with some of its caches moved on: no other may follow.
    broken: bool = false,
    tally: start.Tally = .{},
    rule: Prices = .classic,
    /// What the other rules go on with.
    others: std.EnumArray(Prices, struct { gain: Gain = .{}, rest: u32 = 0, wait: u32 = rest_rounds }) = .initFill(.{}),

    /// A request can cross the boundary in either direction. Only its draft history depends on the price table.
    fn turn(r: *Record, to: Prices) void {
        if (to == r.rule) return;
        r.others.set(r.rule, .{ .gain = r.gain, .rest = r.rest, .wait = r.wait });
        const x = r.others.get(to);
        r.gain, r.rest, r.wait = .{ x.gain, x.rest, x.wait };
        r.rule = to;
    }

    fn offer(r: *const Record, l: *const Lane) budget.Offer {
        var each: [budget.max_drafts]f32 = undefined;
        for (each[0..l.n], l.sure[0..l.n]) |*p, c| p.* = if (l.from == .drafter) c else r.copies.probability(learned.CopyStats.STRONG);
        return .init(each[0..l.n]);
    }

    /// The round of `l` kept `accepted` of its guesses.
    fn learn(r: *Record, l: *const Lane, accepted: u32) void {
        r.gap = r.next != 0 and r.next != l.at;
        r.next = l.at + 1 + accepted;
        switch (l.from) {
            .nobody => {},
            .drafter => r.gain.observe(l.n, accepted),
            .host => if (l.n > 0) r.copies.observe(learned.CopyStats.STRONG, l.n, accepted),
        }
    }
};

/// What the drafter brought a request in its last 20 rounds or so. It begins with half a good round, so every request is drafted for at first.
const Gain = struct {
    read: f32 = 2,
    kept: f32 = 1.5,
    rounds: f32 = 0.5,

    fn observe(x: *Gain, read: u32, kept: u32) void {
        const keep = 0.95;
        x.read = x.read * keep + @as(f32, @floatFromInt(read));
        x.kept = x.kept * keep + @as(f32, @floatFromInt(kept));
        x.rounds = x.rounds * keep + 1;
    }
};

/// The rounds a group goes without the drafter once its drafts cost more than they bring. Then it tries again, and rests twice as long each
/// time that fails at once: a trial costs about a round.
const rest_rounds = 32;
const most_rest = 4 * rest_rounds;

/// A group round's ms by its rows, without the drafter's, on two M5 Ultra; only the ratios matter. Other kernels need other numbers:
/// `zig build timing -- steps` prints a guess, a server's own rounds are better. One request's rounds go by what the host has timed. The last
/// three are computed from kernels timed alone, and no server has shown them yet.
const trunk_ms = line(
    &.{ 1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 320, 384 },
    &.{ 13.1, 15.3, 18.6, 26.8, 34.1, 47.3, 70, 96, 110.9, 131.2, 140.5, 157.6 },
);

/// At tile boundaries the next row costs more than its neighbours. These prices exclude the drafter and chat history.
const step_ms = line(
    &.{ 1, 2, 4, 8, 16, 32, 33, 48, 64, 65, 80, 81, 96, 97, 128, 129, 144, 145, 160, 176, 192, 256, 320, 384 },
    &.{ 13.1, 14.5, 16, 26, 31, 42.5, 45, 48, 52.5, 56, 60.5, 62.5, 68, 69.5, 74, 77.5, 80, 82, 83, 86, 89, 109, 118, 135 },
);

/// A round of two to four requests, in ms without the drafter: fitted to this build's kernels on the pair (31 December, log types-083442, chats of 1
/// to 10 thousand tokens). `trunk_ms` asks 8 to 12 % more of their drafts than the rounds do; at eight requests and 24 rows it asks as much. Behind
/// 64 rows, which only copies reach, `step_ms` times 0.85.
const few_ms = line(
    &.{ 1, 2, 4, 6, 8, 12, 16, 17, 20, 24, 28, 32, 40, 48, 56, 64, 65, 80, 96, 128, 160, 192, 256, 320, 384 },
    &.{ 11, 12.4, 15.1, 17.9, 20.6, 23.2, 25.6, 28.3, 29.6, 32.2, 34.6, 36.2, 37.6, 39.5, 42.3, 43.5, 47.6, 51.4, 57.8, 62.9, 70.5, 75.6, 92.6, 100, 115 },
);
/// The drafter beside them, by the requests it drafts for.
const few_drafter = [_]f32{ 0, 2, 2.3, 2.95, 3.6 };
const most_few = few_drafter.len - 1;
/// What a plain round of theirs saves where the one before began it (`start.zig`): 0.64 ms at two requests, 0.73 at four (1 January, log types-164634).
const few_led = 0.7;

fn line(comptime at: []const f32, comptime ms: []const f32) [max_rows + 1]f32 {
    @setEvalBranchQuota(10_000);
    var out: [max_rows + 1]f32 = undefined;
    out[0] = 0;
    var k: usize = 0;
    for (out[1..], 1..) |*o, r| {
        if (r > at[k + 1]) k += 1;
        o.* = ms[k] + (ms[k + 1] - ms[k]) * (r - at[k]) / (at[k + 1] - at[k]);
    }
    return out;
}

fn prices(users: usize) Prices {
    if (users > 8) return .steps;
    return if (users >= 2 and users <= most_few) .few else .classic;
}

const Prices = enum {
    classic,
    few,
    steps,

    /// Whether a draft's chance is how often the drafter's words stayed at its confidence, and not the confidence.
    fn counted(p: Prices) bool {
        return p != .classic;
    }

    fn table(p: Prices) *const [max_rows + 1]f32 {
        return switch (p) {
            .classic => &trunk_ms,
            .few => &few_ms,
            .steps => &step_ms,
        };
    }

    /// A round of one row for each of `requests`, which reads no drafts.
    fn plainMs(p: Prices, requests: f32) f32 {
        return p.trunkMs(requests) - if (p == .few) @as(f32, few_led) else 0;
    }

    fn trunkMs(p: Prices, rows: f32) f32 {
        return p.table()[@min(max_rows, @as(usize, @intFromFloat(@round(rows))))];
    }

    fn drafterMs(p: Prices, requests: usize) f32 {
        if (requests == 0) return 0;
        if (p == .steps) return 3;
        if (p == .few) return few_drafter[requests];
        return 4 + 0.4 * @as(f32, @floatFromInt(@min(requests, draft_rows / 7) - 1));
    }

    /// The same history is read at every candidate width, even without drafts.
    fn chatsMs(p: Prices, lanes: []const Lane) f32 {
        if (p != .steps) return 0;
        var tokens: f32 = 0;
        for (lanes) |*l| tokens += @floatFromInt(l.at);
        return 12.5e-6 * tokens;
    }

    fn share(p: Prices, lanes: []const Lane, offers: []budget.Offer, drafting: usize, most: usize) void {
        var ms = p.table().*;
        const all = p.drafterMs(drafting) + p.chatsMs(lanes);
        for (ms[1..]) |*x| x.* += all;
        budget.share(offers, ms[0 .. most + 1]);
    }
};

/// The drafts of each of `requests` blocks of up to `most`: the drafter reads all blocks in one pass.
fn draftsEach(requests: usize, most: u32) u32 {
    return @min(most, @as(u32, @intCast(draft_rows / requests)));
}

/// Behind a round's drafts the next round's cached index rows and Engram ids go to the GPU before the drafts are read (`Rounds.prepare`). Only
/// tests turn them off.
pub var open_ahead = true;
pub var histories_ahead = true;

pub const Rounds = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
    shared: *const kit.bases.block.Shared,
    prepared: trial.Prepared = .{},
    d: drafter.Drafter,
    t: drafter.Target,
    /// The model and its table's forward, which calls `remember`.
    model: *anyopaque,
    forward: *const fn (*anyopaque, *const abi.Forward, *abi.ForwardOut) callconv(.c) Verdict,
    side: drafter.Side,
    /// The most rows of a round: fewer than `max_rows` where the experts' weights have no kernels for so many.
    most: usize = max_rows,
    trails: std.AutoHashMapUnmanaged(u32, Trail) = .empty,
    records: std.AutoHashMapUnmanaged(u32, Record) = .empty,
    /// The requests of a `verify` the host has not finished.
    open: [max_users]Lane = undefined,
    n_open: usize = 0,
    /// The plain step submitted behind the last one (`start.zig`).
    begun: ?start.Begun = null,
    /// What `drawAhead` began for a larger group at the end of round `round`. It hangs on no request: one may leave.
    batch: ?struct { round: u64, left: usize, saved: drawing.Saved } = null,
    unasked: start.Unasked = .{},
    counts: gap.Counts = .{},
    trace: gap.Trace = .{},
    /// Sampled drafts and greedy drafts with the same confidence can have different acceptance rates.
    stays: [2]chances.Counts = @splat(.{}),

    pub fn deinit(r: *Rounds) void {
        r.drop();
        r.side.clear();
        var it = r.trails.valueIterator();
        while (it.next()) |t| r.end(t);
        r.burn();
        r.counts.load();
        r.trails.deinit(r.a);
        r.records.deinit(r.a);
    }

    /// Slot `slot` holds no request any more.
    pub fn release(r: *Rounds, slot: u32) void {
        r.forget(slot);
        if (r.begun) |*b| if (b.holds(slot)) {
            // The others of a group go on: their next appends must not meet these reads.
            if (b.users > 1) ops.eval(b.x.y) catch {};
            r.drop();
        };
        if (r.records.fetchRemove(slot)) |x| {
            x.value.tally.end(slot);
            r.counts.request(slot);
        }
    }

    fn burn(r: *Rounds) void {
        if (r.batch) |*b| b.saved.deinit();
        r.batch = null;
    }

    fn forget(r: *Rounds, slot: u32) void {
        if (r.trails.fetchRemove(slot)) |t| r.end(&t.value);
    }

    fn end(r: *Rounds, t: *const Trail) void {
        if (r.batch) |*b| if (t.proposal) |p| if (p.group and p.round == b.round) {
            b.left -= 1;
            if (b.left == 0) {
                // With no next reader, finish both ranks' already submitted work before dropping its last owner.
                const made = t.begun.?.made;
                ops.evalMany(&.{ b.saved.words, made.ids, made.sure }) catch {};
                r.burn();
            }
        };
        if (t.begun) |x| r.counts.all.thrown += @intFromBool(x.behind);
        t.deinit(r.a);
    }

    fn drop(r: *Rounds) void {
        if (r.begun) |*b| b.deinit(r.a);
        r.begun = null;
    }

    /// A forward of `slots` that takes no begun step comes. If it is the same request's, its first layers append where the begun ones still read.
    ///
    /// Another request's lets go too, though it touches none of this one's caches: the next step of this one then begins at layer 0. To keep them
    /// was not shown to be safe. What is begun waits for the link inside its launches, in the GPU's queue in front of that forward's, and the wait
    /// has a limit. Letting go here frees the arrays and calls nothing back.
    pub fn let(r: *Rounds, slots: []const u32) void {
        const b = if (r.begun) |*b| b else return;
        // An error shows in the forward, which needs the same link.
        for (slots) |slot| if (b.holds(slot)) {
            ops.eval(b.x.y) catch {};
            break;
        };
        r.drop();
    }

    /// One request's step without drafts. It picks as a round does, or by the host's sampler, and begins up to `most` layers of the next step before
    /// the host has read the pick.
    fn plainStep(r: *Rounds, f: *const abi.Forward, out: *abi.ForwardOut, most: u32) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var l: Lane = .{ .slot = f.slots.slice()[0], .at = f.positions.slice()[0] };
        l.ids[0] = f.tokens.slice()[0];
        const tally = &r.records.getPtr(l.slot).?.tally;
        if (tally.steps == 0) tally.crossed.begin(2 * r.t.cfg.num_hidden_layers);
        const hidden = try r.readOn(&g, f[0..1], (&l)[0..1], false);
        tally.steps += 1;
        tally.taken += @intFromBool(l.before != null);
        const picks = if (samplerOf(f) != null) try r.drawn(&g, f, hidden) else try r.picked(&g, f, hidden);
        try ops.asyncMany(&.{picks});
        // One layer at least is left for the step itself.
        const n = @min(most, r.t.cfg.num_hidden_layers - 1);
        if (n > 0) {
            if (r.beginPlain(f[0..1], (&l)[0..1], n, picks)) {
                tally.begun += 1;
                tally.layers = n;
            } else |e| {
                // This step's token is on its way all the same. But of two ranks the other may have begun, and its link calls would meet the next
                // ones of any request: the round fails, and the server ends the link.
                if (r.t.tp.active()) return e;
                kit.log.warn("[hy41_tp] the next plain step begins without a lead: {t}\n", .{e});
            }
        }
        try ops.eval(picks);
        const next: u32 = @intCast((mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0]);
        if (r.begun) |*b| {
            b.seats[0].id = next;
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), next) != null) r.drop();
        }
        out.round = .{ .n = 1, .rows = 1, .next_token = next, .position = l.at + 1 };
        out.round.tokens[0] = l.ids[0];
    }

    /// `read` of the blocks `lanes`, without the layers that were begun for them, if they were: each lane then knows the token `before`.
    fn readOn(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []Lane, logits: bool) !A {
        const fits = if (r.begun) |*b| !logits and r.side.open_rows == null and r.side.histories == null and b.fits(lanes) else false;
        if (fits) {
            const b = &r.begun.?;
            r.side.take = b;
            for (lanes, b.who()) |*l, *s| l.before = s.before;
        }
        defer if (fits) {
            r.side.take = null;
            r.drop();
        };
        return r.read(g, fs, lanes, logits, null);
    }

    /// Submits the first `layers` layers of the plain step behind that of `lanes`, whose tokens are `ids` (i32 `[lanes]`, on their way).
    fn beginPlain(r: *Rounds, fs: []const abi.Forward, lanes: []const Lane, layers: u32, ids: A) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var b: start.Begun = .{ .users = lanes.len, .layers = layers };
        errdefer b.deinit(r.a);
        var slots: [start.most_users]u32 = undefined;
        var at: [start.most_users]u32 = undefined;
        var caches: [start.most_users]abi.Handle = undefined;
        var histories: [start.most_users]A = undefined;
        var known = true;
        for (fs, lanes, 0..) |*f, *l, u| {
            slots[u] = l.slot;
            at[u] = l.at + 1;
            caches[u] = f.caches.slice()[0];
            b.seats[u] = .{ .slot = l.slot, .at = at[u], .before = l.ids[0], .past = if (l.before) |x| .{ x, l.ids[0] } else null };
            known = known and l.before != null;
        }
        // The picks of the layers that ran would stay for the next request: `remember` takes nothing of a begun step.
        errdefer r.side.clear();
        r.side.make = &b;
        defer r.side.make = null;
        // A group's has the shape of its round, as the layers behind it will have.
        const group = lanes.len > 1;
        const ones: [start.most_users]u32 = @splat(1);
        if (group) {
            r.side.counts = ones[0..lanes.len];
            if (known) {
                for (histories[0..lanes.len], b.who()) |*h, *s| h.* = try g.fromSlice(i32, &.{ @intCast(s.past.?[0]), @intCast(s.past.?[1]) }, &.{ 1, 2 });
                r.side.histories = histories[0..lanes.len];
            }
        }
        defer if (group) {
            r.side.counts = &.{};
            r.side.histories = null;
        };
        const tokens = if (group) try g.reshape(ids, &.{ @intCast(lanes.len), 1 }) else ids;
        var out: abi.ForwardOut = .{};
        const v = r.forward(r.model, &.{
            .mode = if (group) .batched_rows else .decode,
            .logits = .none,
            .rows = 1,
            .tokens = .{},
            .ids = .{ .ctx = tokens.ctx },
            .slots = .of(slots[0..lanes.len]),
            .positions = .of(at[0..lanes.len]),
            .caches = .of(caches[0..lanes.len]),
            .cache_ops = fs[0].cache_ops,
        }, &out);
        if (!v.isOk()) {
            kit.log.err("[hy41_tp] a plain step could not begin: {s}\n", .{v.why.slice()});
            return error.DraftForward;
        }
        r.begun = b;
    }

    /// Whether a group's round read no drafts, and the next one will read none as far as both ranks know it alike before this one's words are there:
    /// one of the group rests longer than this round, or none of them may draft. The host's copies can still come: then what was begun is let go.
    fn goesOnPlain(r: *Rounds, fs: []const abi.Forward, lanes: []const Lane) bool {
        if (fs.len < 2 or fs.len > start.most_users or start.layers == 0) return false;
        for (lanes) |*l| if (l.n != 0) return false;
        for (lanes) |*l| if (r.records.getPtr(l.slot).?.rest > 1) return true;
        for (fs) |*f| if (f.accept_cap != 0) return false;
        return true;
    }

    /// Begins the group's next plain round behind the words `picks` of this one.
    fn leadOn(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, picks: A) !void {
        try ops.asyncMany(&.{picks});
        // An empty distribution is reported in `commit`. Never embed its -1.
        const ids = try g.maximum(picks, try g.zeros(&.{1}, .int32));
        try r.beginPlain(fs, lanes, @min(start.layers, r.t.cfg.num_hidden_layers - 1), ids);
        r.counts.all.plain += 1;
    }

    /// The host has read the words that the layers begun for a group read. One that stops leaves the group: `let` or `release` then lets them go,
    /// once the others' caches are at rest.
    fn seated(r: *Rounds, outs: []const abi.ForwardOut) void {
        const b = if (r.begun) |*b| b else return;
        for (b.seats[0..b.users], outs) |*s, *out| s.id = out.round.next_token;
    }

    /// A forward `f` of the server's own comes, not a round's. The log says once if plain steps come this way and none was asked for.
    pub fn sent(r: *Rounds, f: *const abi.Forward) void {
        // A prompt can intervene before the next round. The words depend on the last exchange of both ranks.
        if (f.mode == .prefill) if (r.batch) |b| ops.eval(b.saved.words) catch {};
        if (start.hooked and r.unasked.step(f, if (r.t.tp.active()) r.t.tp.rank else 0))
            kit.log.warn("[hy41_tp] {d} steps of one row came as forwards, and this server has not asked for plain_rounds yet: if it does not know it, no plain step begins early\n", .{start.Unasked.enough});
    }

    /// After every forward `f` of the target, one that failed included: takes what it left.
    pub fn remember(r: *Rounds, f: *const abi.Forward, ok: bool) !void {
        defer r.side.clear();
        const slots = f.slots.slice();
        for (slots) |slot| r.forget(slot);
        // Nobody asks for the rows of a prompt's part but the last.
        if (!ok or slots.len == 0 or (f.logits == .none and !f.want_hidden)) return;
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        try r.trails.ensureUnusedCapacity(r.a, @intCast(slots.len));
        var behind: u32 = 0;
        var u = slots.len;
        while (u > 0) {
            u -= 1;
            const own = if (r.side.counts.len > 0) r.side.counts[u] else f.rows;
            const n = @min(own, abi.max_round_tokens, @as(u32, @intCast(shape(r.side.hidden)[0])));
            const hidden = try newest(&g, r.side.hidden, behind, n);
            const picks = try r.a.alloc(?A, r.side.picks.len);
            for (picks, r.side.picks) |*k, p| k.* = if (p) |x| g.escape(x) else null;
            r.trails.putAssumeCapacity(slots[u], .{ .at = f.positions.slice()[u] + own - n, .rows = n, .hidden = g.escape(hidden), .picks = picks, .back = @intCast(behind + n) });
            behind += own;
        }
    }

    /// The rows of a round, `[rows, hidden]` or logits, behind the guesses it reads, which fill `lanes`: the drafter's only if it `drafts`.
    fn round(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []Lane, drafts: bool, logits: bool) !A {
        var asked: Asked = .{};
        r.plan(fs, lanes, drafts, &asked);
        r.counts.all.rounds += 1;
        try r.drafted(g, &asked);
        if (asked.n < lanes.len or !gap.on(lanes.len)) {
            try r.settle(fs, lanes, &asked);
            return if (lanes.len > 1) r.readGroup(g, fs, lanes, logits) else r.read(g, fs, lanes, logits, null);
        }
        // All of them have the drafter's guesses. Its work is on its way, so the trunk begins behind it.
        for (lanes) |*l| l.n = @min(l.n, @as(u32, @intCast(shape(r.trails.getPtr(l.slot).?.begun.?.made.ids)[1])));
        var later: Later = .{ .r = r, .fs = fs, .lanes = lanes, .asked = &asked };
        const x = try r.read(g, fs, lanes, logits, &later);
        r.counts.all.taken += 1;
        return x;
    }

    /// `readOn` for a group, counted.
    fn readGroup(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []Lane, logits: bool) !A {
        const x = try r.readOn(g, fs, lanes, logits);
        r.counts.all.led += @intFromBool(lanes[0].before != null);
        return x;
    }

    /// Cut layer 0 to the chosen rows. With gap.start the host chooses
    /// them during that layer, otherwise it has already done so.
    const Later = struct {
        r: *Rounds,
        fs: []const abi.Forward,
        lanes: []Lane,
        asked: *const Asked,
        counts: []u32 = &.{},
        draws: ?*const drawing.Chain = null,
        early: bool = true,

        fn choose(ctx: *anyopaque) anyerror!void {
            const x: *Later = @ptrCast(@alignCast(ctx));
            const n = &x.r.counts.all;
            if (x.early) {
                n.begun += 1;
                for (x.lanes) |*l| {
                    if (!mlx.arrayIsAvailable(x.r.trails.getPtr(l.slot).?.begun.?.made.sure)) {
                        n.ahead += 1;
                        break;
                    }
                }
                try x.r.settle(x.fs, x.lanes, x.asked);
                if (x.draws) |c| try c.replace(x.asked.lanes[0..x.asked.n]);
            }
            var out: u32 = 0;
            for (x.lanes, x.counts) |*l, *c| {
                out += c.* - (1 + l.n);
                c.* = 1 + l.n;
            }
            if (x.early) {
                n.cut += @intFromBool(out > 0);
                n.rows += out;
            }
        }
    };

    /// The requests of a round that read the drafter's guesses.
    const Asked = struct {
        lanes: [max_users]*Lane = undefined,
        fs: [max_users]*const abi.Forward = undefined,
        n: usize = 0,
    };

    /// Fills `lanes` with whose guesses the round reads and how many at most, and with the host's. `asked` is then the drafter's.
    fn plan(r: *Rounds, fs: []const abi.Forward, lanes: []Lane, drafts: bool, asked: *Asked) void {
        for (fs, lanes) |*f, *l| {
            const copy = f.draft_ids.slice();
            const most = @min(f.accept_cap, budget.max_drafts);
            l.* = .{ .slot = f.slots.slice()[0], .at = f.positions.slice()[0], .warm = f.draft_temperature > 0 };
            l.ids[0] = f.tokens.slice()[0];
            if (copy.len > 0) {
                l.from = .host;
                l.n = @min(copy.len, most);
                @memcpy(l.ids[1..][0..l.n], copy[0..l.n]);
            } else if (r.trails.getPtr(l.slot)) |t| if (drafts and most > 0 and t.row(l.at) != null) {
                l.from = .drafter;
                l.n = @min(r.d.facts.block - 1, most);
                asked.lanes[asked.n] = l;
                asked.fs[asked.n] = f;
                asked.n += 1;
            };
        }
    }

    /// Fills in the drafter's guesses, and leaves of all as many as the round reads.
    fn settle(r: *Rounds, fs: []const abi.Forward, lanes: []Lane, asked: *const Asked) !void {
        if (asked.n > 0) try r.guess(asked);
        r.allocate(fs, lanes, asked.n);
    }

    fn allocate(r: *Rounds, fs: []const abi.Forward, lanes: []Lane, drafting: usize) void {
        const rule = prices(lanes.len);
        var offers: [max_users]budget.Offer = undefined;
        for (fs, lanes, offers[0..lanes.len]) |*f, *l, *o| {
            // The target says a stop itself, so none is read, nor what follows it.
            for (l.ids[1..][0..l.n], 0..) |id, k| if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) {
                l.n = @intCast(k);
                break;
            };
            if (l.from == .drafter and rule.counted()) {
                var each: [budget.max_drafts]f32 = undefined;
                for (each[0..l.n], l.sure[0..l.n]) |*p, s| p.* = r.stays[@intFromBool(l.warm)].of(s);
                o.* = .init(each[0..l.n]);
            } else o.* = r.records.getPtr(l.slot).?.offer(l);
        }
        // Two ranks may never choose by their own clocks: they would read unlike rows. `round_ms` is rank 0's on both.
        if (lanes.len > 1) {
            rule.share(lanes, offers[0..lanes.len], drafting, r.most);
        } else {
            // The host has weighed its copy, and times rounds whole before it knows what a row costs.
            const timed = fs[0].round_ms.slice();
            if (lanes[0].from != .drafter or timed.len <= lanes[0].n) return;
            var ms: [abi.max_round_tokens + 1]f32 = undefined;
            @memcpy(ms[1..][0 .. 1 + lanes[0].n], timed[0 .. 1 + lanes[0].n]);
            budget.share(offers[0..1], ms[0 .. 2 + lanes[0].n]);
        }
        for (lanes, offers[0..lanes.len]) |*l, o| l.n = @intCast(o.take);
    }

    /// Begins the drafts of those `asked` that have none.
    fn drafted(r: *Rounds, g: *Graph, asked: *const Asked) !void {
        var new: Asked = .{};
        for (asked.fs[0..asked.n], asked.lanes[0..asked.n]) |f, l| if (!r.trails.getPtr(l.slot).?.fits(l)) {
            new.lanes[new.n] = l;
            new.fs[new.n] = f;
            new.n += 1;
        };
        if (new.n > 0) _ = try r.draft(g, new.fs[0..new.n], new.lanes[0..new.n], null, null);
    }

    /// Fills the lanes `asked` with the drafts begun for them. Waits for them: whether they are ready is each
    /// rank's own clock, and how many rows the round reads hangs on them.
    fn guess(r: *Rounds, asked: *const Asked) !void {
        for (asked.lanes[0..asked.n]) |l| {
            const own = &r.trails.getPtr(l.slot).?.begun.?;
            r.counts.all.read += @intFromBool(own.behind);
            own.behind = false;
            try ops.evalMany(&.{ own.made.ids, own.made.sure });
            const each: u32 = @intCast(shape(own.made.ids)[1]);
            const at = own.row * each;
            l.n = @min(l.n, each);
            const ids = mlx.mlx_array_data_int32(own.made.ids) orelse return error.NoData;
            const sure = mlx.mlx_array_data_float32(own.made.sure) orelse return error.NoData;
            for (l.ids[1..][0..l.n], ids[at..][0..l.n]) |*o, id| o.* = @intCast(id);
            @memcpy(l.sure[0..l.n], sure[at..][0..l.n]);
        }
    }

    /// What the GPU knows of a lane's next one: the tokens kept beside its first, i32 `[1]`, of `most` drafts, and the token behind them.
    const Kept = struct { n: A, most: u32, next: A };

    /// Of one request's layer in the table of `places`.
    const Span = struct { from: c_int, to: c_int };

    /// The rows that drafts behind `lanes` read of every layer that picked some, i32 in one table, and where each layer's are. Null where no layer
    /// did, or where the GPU still works on the picks: then it works out the places, too. That is each rank's own clock, but both find the same rows,
    /// and the link has no part in it.
    fn places(r: *Rounds, g: *Graph, lanes: []const *Lane, spans: []Span) !?A {
        const layers = r.d.layers.len;
        var room: usize = 0;
        for (lanes) |l| for (r.trails.getPtr(l.slot).?.picks) |pick| if (pick) |x| {
            if (!mlx.arrayIsAvailable(x)) return null;
            const st = mlx.mlx_array_strides(x);
            if (st[1] != 1 or st[0] != @as(usize, @intCast(shape(x)[1]))) return null;
            room += @as(usize, @intCast(shape(x)[1] + 1)) * config.pool;
        };
        if (room == 0) return null;
        const ids = try g.a.alloc(i32, room);
        defer g.a.free(ids);
        var n: usize = 0;
        for (lanes, 0..) |l, k| {
            const t = r.trails.getPtr(l.slot).?;
            for (t.picks, spans[k * layers ..][0..layers]) |pick, *span| if (pick) |x| {
                const best: usize = @intCast(shape(x)[1]);
                const all = mlx.mlx_array_data_int32(x) orelse return error.NoData;
                const row: usize = @intCast(shape(x)[0] - t.back + t.row(l.at).?);
                const some = drafter.tokensRead(ids[n..], all[row * best ..][0..best], l.at);
                span.* = .{ .from = @intCast(n), .to = @intCast(n + some) };
                n += some;
                forms.count.host_places += 1;
            };
        }
        return try g.fromSlice(i32, ids[0..n], &.{@intCast(n)});
    }

    /// Begins `draftsEach` drafts behind each of `lanes` on the GPU, for their trails to hold. With `kept` a lane stands behind its block's first token,
    /// and the GPU goes on from there; false if it cannot, and nothing has begun.
    fn draft(r: *Rounds, g: *Graph, fs: []const *const abi.Forward, lanes: []const *Lane, kept: ?[]const Kept, draws: ?*drawing.Chain) !bool {
        const layers = r.d.layers.len;
        // With `kept` a lane's own picks can say that nothing begins, which the other rank would not know of lanes that it leaves out.
        const share = if (kept == null) drafter.Share.of(r.t.tp, lanes.len) else null;
        forms.count.halved += @intFromBool(share != null);
        const own_lanes = if (share) |s| lanes[s.from..s.to] else lanes;
        const own_fs = if (share) |s| fs[s.from..s.to] else fs;
        const from = try g.a.alloc(drafter.Source, own_lanes.len);
        defer g.a.free(from);
        const histories = try g.a.alloc(A, own_lanes.len * layers);
        defer g.a.free(histories);
        const first = try g.a.alloc(i32, lanes.len);
        defer g.a.free(first);
        for (first, lanes) |*id, l| id.* = @intCast(l.ids[0]);
        const less = try g.a.alloc(A, own_lanes.len * layers);
        defer g.a.free(less);
        const spans = try g.a.alloc(Span, own_lanes.len * layers);
        defer g.a.free(spans);
        const table = if (kept == null) try r.places(g, own_lanes, spans) else null;
        for (own_lanes, own_fs, from, 0..) |l, f, *source, k| {
            const t = r.trails.getPtr(l.slot).?;
            const row = t.row(l.at).?;
            const own = histories[k * layers ..][0..layers];
            const place = if (kept) |x| try g.add(x[k].n, try g.fromSlice(i32, &.{row}, &.{1})) else null;
            for (own, r.d.facts.targets, t.picks, less[k * layers ..][0..layers], 0..) |*h, layer, p, *short, i| {
                var vg = g.scope();
                defer vg.deinit();
                var view: abi.KvView = .{};
                const o = f.cache_ops.?;
                if (!o.view(f.caches.slice()[0], layer, .{ .ctx = r.s.ctx }, &view).isOk()) return error.DraftCache;
                defer o.release(&view);
                const cached: A = .{ .ctx = view.k.ctx };
                const sh = shape(cached);
                const rows = try vg.reshape(cached, &.{ sh[2], sh[3] });
                const trail = if (p) |x| shape(x)[0] - t.back else 0;
                if (kept) |x| {
                    const mine = if (p) |y| try vg.take(try vg.sliceAxis(y, 0, trail, trail + @as(c_int, @intCast(t.rows))), place.?, 0) else null;
                    const long = try drafter.longest(&vg, rows, mine, l.at, x[k].n, x[k].most) orelse return false;
                    h.* = try g.keep(long.rows);
                    short.* = try g.keep(long.less);
                } else if (table != null and p != null) {
                    const span = spans[k * layers + i];
                    h.* = try g.keep(try vg.take(rows, try vg.sliceAxis(table.?, 0, span.from, span.to), 0));
                } else h.* = try g.keep(try drafter.history(&vg, rows, if (p) |x| try vg.sliceAxis(x, 0, trail + row, trail + row + 1) else null, l.at));
            }
            source.* = .{ .past = l.at, .hidden = if (place) |x| try g.take(t.hidden, x, 0) else try g.sliceAxis(t.hidden, 0, row, row + 1), .history = own };
            if (kept) |x| {
                source.kept = x[k].n;
                source.less = less[k * layers ..][0..layers];
            }
        }
        // Before all else: MLX copies a cache whole when the next forward appends to it while a draft still holds it.
        try ops.asyncMany(histories);
        const next = if (kept) |xs| next: {
            const ids = try g.a.alloc(A, xs.len);
            defer g.a.free(ids);
            for (ids, xs) |*id, x| id.* = x.next;
            break :next try g.concat(ids, 0);
        } else try g.fromSlice(i32, first, &.{@intCast(lanes.len)});
        const out = try drafter.draftWith(&r.d, &r.t, g, from, next, draftsEach(lanes.len, r.d.facts.block - 1), share, draws);
        if (draws) |x| try x.submit(g);
        // Read by the host as they lie.
        const made: drafter.Drafts = .{ .ids = try g.contiguous(out.ids), .sure = try g.contiguous(out.sure) };
        try ops.asyncMany(&.{ made.ids, made.sure });
        for (lanes, 0..) |l, row| {
            const t = r.trails.getPtr(l.slot).?;
            if (t.begun) |*x| {
                r.counts.all.thrown += @intFromBool(x.behind);
                x.deinit();
            }
            t.begun = .{ .at = l.at, .first = l.ids[0], .row = row, .made = .{ .ids = g.escape(made.ids), .sure = g.escape(made.sure) }, .behind = kept != null };
        }
        return true;
    }

    /// Begins the next round's drafts from the target's `picks`, i32 `[rows]`, which are on their way: the GPU counts the drafts that stay. False where
    /// `draftAhead` must do it. What decides is alike on both ranks.
    fn draftBehind(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, picks: A, draws: ?*drawing.Chain) !bool {
        if (!gap.drafts(lanes.len)) return false;
        for (lanes) |*l| {
            const own = r.records.getPtr(l.slot).?;
            if (l.from == .host or (lanes.len == 1 and own.next != 0 and own.next != l.at)) return false;
        }
        var next: [gap.most_users]Lane = undefined;
        var kept: [gap.most_users]Kept = undefined;
        var asked: Asked = .{ .n = lanes.len };
        var from: c_int = 0;
        for (fs, lanes, 0..) |*f, *l, u| {
            const n: c_int = @intCast(l.n);
            const own = try g.sliceAxis(picks, 0, from, from + 1 + n);
            var ids: [budget.max_drafts]i32 = undefined;
            for (ids[0..l.n], l.ids[1..][0..l.n]) |*o, id| o.* = @intCast(id);
            const count = if (n == 0) try g.fromSlice(i32, &.{0}, &.{1}) else count: {
                const same = try g.equal(try g.sliceAxis(own, 0, 0, n), try g.fromSlice(i32, ids[0..l.n], &.{n}));
                // The first draft that is not the target's pick, or behind the last one.
                const all = try g.concat(&.{ try g.astype(same, .int32), try g.zeros(&.{1}, .int32) }, 0);
                const first = try g.astype(try g.argmax(try g.sub(try g.ones(&.{1}, .int32), all), 0, true), .int32);
                break :count if (gap.fault == .count) try g.minimum(try g.add(first, try g.fromSlice(i32, &.{1}, &.{1})), try g.fromSlice(i32, &.{n}, &.{1})) else first;
            };
            const word = try g.take(own, count, 0);
            // A failed distribution is reported in commit. Never embed -1.
            kept[u] = .{ .n = count, .most = l.n, .next = if (draws != null) try g.maximum(word, try g.zeros(&.{1}, .int32)) else word };
            next[u] = .{ .slot = l.slot, .at = l.at + 1 };
            next[u].ids[0] = 0;
            asked.lanes[u] = &next[u];
            asked.fs[u] = f;
            from += 1 + n;
        }
        if (draws) |c| try c.ahead(g, kept[0..lanes.len]);
        const done = try r.draft(g, asked.fs[0..asked.n], asked.lanes[0..asked.n], kept[0..lanes.len], draws);
        if (done) r.counts.all.drafted += lanes.len;
        return done;
    }

    /// The host has read the picks: where the drafts begun behind them stand. Those behind a stop go, and all of a group that now `rests`.
    fn placed(r: *Rounds, fs: []const abi.Forward, lanes: []const Lane, outs: []const abi.ForwardOut, rests: bool) void {
        for (fs, lanes, outs) |*f, *l, *out| {
            const t = r.trails.getPtr(l.slot).?;
            const x = &t.begun.?;
            x.at = @intCast(out.round.position);
            x.first = out.round.next_token;
            if (!rests and std.mem.indexOfScalar(u32, f.stop_ids.slice(), x.first) == null) continue;
            r.counts.all.thrown += 1;
            x.deinit();
            t.begun = null;
        }
    }

    /// The target's forward over the blocks of `lanes`, one behind the other: its rows `[rows, hidden]` behind the final norm, or their
    /// logits. With `later` the drafts come from the GPU, and it says behind layer 0 how many of them the round reads.
    fn read(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, logits: bool, later: ?*Later) !A {
        var slots: [max_users]u32 = undefined;
        var at: [max_users]u32 = undefined;
        var counts: [max_users]u32 = undefined;
        var caches: [max_users]abi.Handle = undefined;
        for (fs, lanes, 0..) |*f, *l, u| {
            slots[u] = l.slot;
            at[u] = l.at;
            counts[u] = 1 + l.n;
            caches[u] = f.caches.slice()[0];
        }
        // The table's call has as many rows for all; the forward leaves out what lies behind a shorter block.
        const each = std.mem.max(u32, counts[0..lanes.len]);
        const tokens = try g.a.alloc(u32, lanes.len * each);
        defer g.a.free(tokens);
        @memset(tokens, 0);
        const ids: ?A = if (later) |x| ids: {
            x.counts = counts[0..lanes.len];
            r.side.choose = .{ .ctx = x, .call = &Later.choose };
            break :ids try r.idsOf(g, lanes, each, x.draws);
        } else null;
        defer r.side.choose = null;
        if (later == null) for (lanes, 0..) |*l, u| @memcpy(tokens[u * each ..][0 .. 1 + l.n], l.block());
        r.side.counts = counts[0..lanes.len];
        defer r.side.counts = &.{};
        var out: abi.ForwardOut = .{};
        const v = r.forward(r.model, &.{
            .mode = if (lanes.len == 1) .verify else .batched_rows,
            .logits = if (logits) .all_rows else .none,
            .want_hidden = !logits,
            .rows = each,
            .tokens = if (ids == null) .of(tokens) else .{},
            .ids = if (ids) |x| .{ .ctx = x.ctx } else .{},
            .slots = .of(slots[0..lanes.len]),
            .positions = .of(at[0..lanes.len]),
            .caches = .of(caches[0..lanes.len]),
            .cache_ops = fs[0].cache_ops,
        }, &out);
        if (!v.isOk()) {
            kit.log.err("[hy41_tp] a draft round's forward failed: {s}\n", .{v.why.slice()});
            return error.DraftForward;
        }
        const x = try g.adopt(.{ .ctx = if (logits) out.logits.ctx else out.hidden.ctx });
        const sh = shape(x);
        return g.reshape(x, &.{ -1, sh[sh.len - 1] });
    }

    /// The blocks of `lanes` with the drafts begun for them, which nobody has read yet, i32 `[lanes, each]`. Behind a shorter one stands anything.
    fn idsOf(r: *Rounds, g: *Graph, lanes: []const Lane, each: u32, draws: ?*const drawing.Chain) !A {
        const blocks = try g.a.alloc(A, lanes.len);
        defer g.a.free(blocks);
        // An empty proposal (-1) and everything behind it will be cut.
        const safe = if (draws) |c| try g.maximum(c.words, try g.zeros(&.{1}, .int32)) else null;
        for (blocks, lanes) |*b, *l| {
            const own = &r.trails.getPtr(l.slot).?.begun.?;
            const row: c_int = @intCast(own.row);
            const ids = if (draws != null and draws.?.fs[own.row].draft_temperature > 0) safe.? else own.made.ids;
            const made = try g.sliceAxis(try g.sliceAxis(ids, 0, row, row + 1), 1, 0, @intCast(l.n));
            const first = try g.fromSlice(i32, &.{@intCast(l.ids[0])}, &.{ 1, 1 });
            const rest: c_int = @intCast(each - 1 - l.n);
            b.* = try g.concat(if (rest > 0) &.{ first, made, try g.zeros(&.{ 1, rest }, .int32) } else &.{ first, made }, 1);
        }
        return g.concat(blocks, 0);
    }

    /// The likeliest token `f`'s mask allows behind each row `hidden`, i32 `[rows]`.
    fn picked(r: *const Rounds, g: *Graph, f: *const abi.Forward, hidden: A) !A {
        const mask: A = .{ .ctx = f.suppress_mask.ctx };
        const n = shape(r.t.head.w)[0];
        const from = n * @as(c_int, @intCast(r.t.tp.rank));
        const blocked: ?A = if (mask.ctx != null) try g.sliceAxis(mask, 0, from, from + n) else null;
        if (r.t.upper) |upper| if (try fast.head4.pick(g, r.t.head.codes(), upper, hidden, blocked, @floatFromInt(from))) |own| {
            if (r.t.head.bits == 0) forms.heads.pack += 1 else forms.heads.codes += 1;
            return fast.small.pickOfTwo(g, try weights.exchanged(g, r.t.tp, own));
        };
        var logits = try r.t.head.logits(g, hidden);
        if (blocked) |b| logits = try g.where(b, try g.scalarLike(logits, -std.math.inf(f32)), logits);
        if (try drafter.bestRow(g, r.t.tp, logits)) |id| return id;
        return (try drafter.best(g, r.t.tp, logits, null)).ids;
    }

    /// The draw of the host's sampler from the row behind `hidden`, i32 `[1]`: rank 0's on both ranks, for two GPUs need not sample one row alike.
    /// It needs every logit, so the head runs whole, without the bounds of `fast.head4`.
    fn drawn(r: *const Rounds, g: *Graph, f: *const abi.Forward, hidden: A) !A {
        if (comptime !start.samples) return error.NoSampler;
        const sampler = f.samplerOf().?;
        const row = try weights.gathered(g, r.t.tp, try r.t.head.logits(g, hidden), 1);
        var out: abi.Array = .{};
        const v = sampler.pick(sampler.ctx, .{ .ctx = row.ctx }, &out);
        if (!v.isOk()) {
            kit.log.err("[hy41_tp] the server's sampler refused a row: {s}\n", .{v.why.slice()});
            return error.NoDraw;
        }
        const own = try g.astype(try g.reshape(try g.adopt(.{ .ctx = out.ctx }), &.{1}), .int32);
        return if (r.t.tp.active()) g.sliceAxis(try weights.exchanged(g, r.t.tp, own), 0, 0, 1) else own;
    }

    fn samplerOf(f: *const abi.Forward) if (start.samples) ?*const abi.Sampler else ?*const anyopaque {
        return if (comptime start.samples) f.samplerOf() else null;
    }

    /// Has Metal compile the texts of the chained draft picks, on the drafter's own matrices and without the link. How many.
    pub fn makeChain(r: *const Rounds, g: *Graph) !usize {
        const c = &r.d.correction;
        const both = shape(c.token.w)[0];
        const n = shape(c.out.w)[0];
        const chain: fast.small.Chain = .{ .embed = r.t.embed, .norm = c.token_norm, .token = c.token.codes(), .row = try g.zeros(&.{ 1, 1, both }, .bfloat16), .down = c.down.codes(), .scale = try g.astype(c.scale, .bfloat16), .out = c.out.codes(), .logits = try g.zeros(&.{ 1, 1, n }, .float32), .eps = r.t.cfg.rms_norm_eps };
        if (!fast.small.chains(g, &chain)) return 0;
        const low = try fast.small.chainLow(g, &chain, try g.zeros(&.{1}, .int32), 0);
        const own = try fast.small.chainPick(g, &chain, low, try g.zeros(&.{ 1, 1 }, .float32), 0, 0);
        try ops.eval(try fast.small.pickOfTwo(g, try g.concat(&.{ own, own }, 0)));
        return 4;
    }

    /// Has Metal compile what picks a greedy row's token on two ranks (`picked`), on a row of zeros and without the link. How many texts it made.
    pub fn makePick(r: *const Rounds, g: *Graph) !usize {
        if (!r.t.tp.active()) return 0;
        const hidden = try g.zeros(&.{ 1, @intCast(r.t.cfg.hidden_size) }, .bfloat16);
        if (r.t.upper) |upper| if (try fast.head4.pick(g, r.t.head.codes(), upper, hidden, null, 0)) |own| {
            try ops.eval(try fast.small.pickOfTwo(g, try g.concat(&.{ own, own }, 0)));
            return 5;
        };
        const own = (try fast.small.pickRow(g, try r.t.head.logits(g, hidden), 0)) orelse return 0;
        try ops.eval(try fast.small.pickOfTwo(g, try g.concat(&.{ own, own }, 0)));
        return 2;
    }

    /// Reuse only an intact, ordered batch. A skipped slot, different first
    /// token or changed law burns the whole batch, including its coins.
    fn reserved(r: *Rounds, asked: *const Asked, seeds: []u64) bool {
        var batch: u64 = 0;
        for (asked.fs[0..asked.n], asked.lanes[0..asked.n], 0..) |f, l, row| {
            const p = r.trails.getPtr(l.slot).?.proposal orelse return false;
            if (p.group or !p.matches(f, l, asked.n, row) or (row > 0 and p.round != batch)) return false;
            seeds[row] = p.seed;
            batch = p.round;
        }
        return true;
    }

    fn proposals(r: *Rounds, g: *Graph, asked: *const Asked, small: bool) !drawing.Chain {
        if (asked.n == 0) return .{};
        const requests = asked.fs[0..asked.n];
        var seeds: [gap.most_users]u64 = undefined;
        const same = small and r.reserved(asked, &seeds);
        if (same) {
            const t = r.trails.getPtr(asked.lanes[0].slot).?;
            if (t.begun) |*x| return x.saved.?.restore(g, requests);
        }
        var c = try drawing.Chain.init(g, requests, r.t.tp.rank, shape(r.t.head.w)[0]);
        if (same) try c.delayed(g, seeds[0..asked.n]);
        _ = try r.draft(g, requests, asked.lanes[0..asked.n], null, &c);
        return c;
    }

    /// The drafts that `drawAhead` began, for those `asked` whom they fit: each row has coins of its own, so it serves its request whoever has left or
    /// copies now. Who came since goes this round without drafts. Null where they fit less than half: then all are drawn anew. Only the host's own
    /// facts decide, and nobody has read the words by then.
    fn held(r: *Rounds, g: *Graph, asked: *Asked, rows: *[max_users]usize) !?drawing.Chain {
        const b = r.batch orelse return null;
        defer r.burn();
        var fits: [max_users]?Proposal = @splat(null);
        var n: usize = 0;
        for (asked.fs[0..asked.n], asked.lanes[0..asked.n], fits[0..asked.n]) |f, l, *fit| {
            const t = r.trails.getPtr(l.slot).?;
            const p = t.proposal orelse continue;
            if (!p.group or p.round != b.round or t.begun == null or !p.matches(f, l, p.users, p.row)) continue;
            fit.* = p;
            n += 1;
        }
        if (n == 0 or 2 * n < asked.n) return null;
        const all = asked.n;
        asked.n = 0;
        var users: usize = 0;
        for (asked.fs[0..all], asked.lanes[0..all], fits[0..all]) |f, l, fit| {
            const p = fit orelse {
                l.from = .nobody;
                l.n = 0;
                continue;
            };
            l.ahead = true;
            users = p.users;
            rows[asked.n] = p.row;
            asked.fs[asked.n] = f;
            asked.lanes[asked.n] = l;
            asked.n += 1;
        }
        var c = try b.saved.restore(g, asked.fs[0..asked.n]);
        c.rows = rows[0..asked.n];
        c.batch = users;
        return c;
    }

    /// Draws the next round's drafts of a larger group behind this one's words, as `draftAhead` begins greedy ones: the GPU has them while the server
    /// hands the words out. The coins are those of a small group's begun drafts.
    fn drawAhead(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, outs: []const abi.ForwardOut) !void {
        if (r.resting(fs)) return;
        for (fs) |*f| if (f.draft_temperature == 0) return;
        var next: [max_users]Lane = undefined;
        var asked: Asked = .{};
        for (fs, lanes, outs) |*f, *l, *out| {
            if (f.accept_cap == 0 or start.endsHere(f)) continue;
            if (l.from == .host and out.round.accepted == l.n) continue;
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), out.round.next_token) != null) continue;
            const own = &next[asked.n];
            own.* = .{ .slot = l.slot, .at = @intCast(out.round.position) };
            own.ids[0] = out.round.next_token;
            asked.lanes[asked.n] = own;
            asked.fs[asked.n] = f;
            asked.n += 1;
        }
        if (asked.n == 0) return;
        const some = asked.fs[0..asked.n];
        var at: [max_users]u32 = undefined;
        for (asked.lanes[0..asked.n], at[0..asked.n]) |l, *place| place.* = l.at;
        var c = try drawing.Chain.init(g, some, r.t.tp.rank, shape(r.t.head.w)[0]);
        try c.follow(g, at[0..asked.n]);
        _ = try r.draft(g, some, asked.lanes[0..asked.n], null, &c);
        r.counts.all.drafted += asked.n;
        for (some, asked.lanes[0..asked.n], 0..) |f, l, row| {
            const t = r.trails.getPtr(l.slot).?;
            t.begun.?.behind = true;
            t.proposal = .{
                .group = true,
                .round = r.counts.all.rounds,
                .users = asked.n,
                .row = row,
                .at = l.at,
                .first = l.ids[0],
                .seed = f.draft_seed,
                .temperature = f.draft_temperature,
                .stops = Proposal.stopKey(f),
            };
        }
        r.burn();
        r.batch = .{ .round = r.counts.all.rounds, .left = asked.n, .saved = c.save(g) };
    }

    /// The last round already submitted the drafts. These cache reads need only the new call's
    /// slots and positions. The drafter's depth, stops and prices can only shorten each block.
    fn prepare(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, depth: usize, starts: []u32) !void {
        var caches: [max_users]abi.Handle = undefined;
        var at: [max_users]u32 = undefined;
        starts[0] = 0;
        var widest: u32 = 0;
        for (fs, lanes, 0..) |*f, *l, u| {
            caches[u] = f.caches.slice()[0];
            at[u] = l.at;
            const n = 1 + if (l.ahead) @min(l.n, @as(u32, @intCast(depth))) else l.n;
            starts[u + 1] = starts[u] + n;
            widest = @max(widest, n);
        }
        const c: kit.bases.block.Ctx = .{
            .g = g,
            .mode = .batched_rows,
            .slots = @intCast(fs.len),
            .rows = @intCast(widest),
            .caches = caches[0..fs.len],
            .positions = at[0..fs.len],
            .cache_ops = fs[0].cache_ops,
            .shared = r.shared,
            .tp = r.t.tp,
        };
        if (open_ahead) {
            const xs = try indexer.openRows(r.t.cfg, &c, starts);
            r.side.open_rows = xs;
            try @import("rows.zig").handOver(g, xs, .{});
            for (xs) |x| r.prepared.open_made += @intFromBool(x.ctx != null);
        }
        if (histories_ahead and r.t.cfg.engram_layer_ids.len > 0) {
            const xs = try g.a.alloc(A, fs.len);
            r.side.histories = xs;
            for (xs, 0..) |*x, u| x.* = try engram.history(g, r.t.cfg, &c, u, null);
            try ops.asyncMany(xs);
            r.prepared.history_made = xs.len;
        }
    }

    /// Release surplus rows before the first append. A contiguous slice can still share its cache.
    fn trim(g: anytype, xs: []A, lanes: []const Lane, starts: []const u32) usize {
        var dropped: usize = 0;
        for (lanes, 0..) |*l, u| {
            // A longer settled block could finish a group whose open rows we never prepared.
            std.debug.assert(1 + l.n <= starts[u + 1] - starts[u]);
            if (indexer.finishes(l.at, 1 + l.n)) continue;
            var i = u;
            while (i < xs.len) : (i += lanes.len) {
                if (xs[i].ctx == null) continue;
                g.drop(xs[i]);
                xs[i] = .{};
                dropped += 1;
            }
        }
        return dropped;
    }

    /// The greedy chain alone prices the width. Layer zero already reads
    /// the drawn words. Even with the start disabled keep its shape fixed:
    /// running it narrower can round the same row differently.
    fn sample(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var all: [max_users]Lane = undefined;
        const lanes = all[0..fs.len];
        r.prepared = .{};
        defer trial.ended(r.t.tp.rank, lanes, outs, r.prepared);
        const began = r.trace.begin(fs.len);
        var asked: Asked = .{};
        r.plan(fs, lanes, fs.len == 1 or !r.resting(fs), &asked);
        r.counts.all.rounds += 1;
        const small = fs.len <= gap.most_users and asked.n == fs.len;
        var rows: [max_users]usize = undefined;
        const before = if (fs.len > gap.most_users) try r.held(&g, &asked, &rows) else null;
        const draws = before orelse try r.proposals(&g, &asked, small);
        const early = gap.on(fs.len) and small;
        const hidden = blk: {
            var cache = g.scope();
            defer cache.deinit();
            defer {
                if (r.side.open_rows) |xs| cache.a.free(xs);
                if (r.side.histories) |xs| cache.a.free(xs);
                r.side.open_rows = null;
                r.side.histories = null;
            }
            var starts: [max_users + 1]u32 = undefined;
            if (before != null and @import("trunk.zig").submits and (open_ahead or histories_ahead))
                try r.prepare(&cache, fs, lanes, draws.depth, starts[0 .. fs.len + 1]);
            var wide: [gap.most_users]Lane = undefined;
            if (!early) {
                if (small) @memcpy(wide[0..fs.len], lanes);
                try r.settle(fs, lanes, &asked);
                try draws.replace(asked.lanes[0..asked.n]);
            }
            if (!small) {
                const dropped = if (r.side.open_rows) |xs| trim(&cache, xs, lanes, starts[0 .. fs.len + 1]) else 0;
                const x = try r.readGroup(&g, fs, lanes, false);
                r.prepared.open_used = r.prepared.open_made - dropped;
                r.prepared.history_used = r.prepared.history_made;
                break :blk x;
            }
            var later: Later = .{ .r = r, .fs = fs, .lanes = lanes, .asked = &asked, .draws = &draws, .early = early };
            const x = try r.read(&g, fs, if (early) lanes else wide[0..fs.len], false, &later);
            r.counts.all.taken += @intFromBool(early);
            break :blk x;
        };
        const picks = try drawing.verify(&g, r.t.tp, &draws, fs, lanes, try r.t.head.logits(&g, hidden));
        const reserve = small and for (fs) |*f| {
            if (f.draft_temperature == 0) break false;
        } else true;
        var behind = false;
        var next: drawing.Chain = .{};
        if (reserve and gap.drafts(fs.len)) {
            try ops.asyncMany(&.{picks});
            next = try .init(&g, asked.fs[0..asked.n], r.t.tp.rank, shape(r.t.head.w)[0]);
            behind = try r.draftBehind(&g, fs, lanes, picks, &next);
            if (!behind) r.counts.all.left += 1;
        }
        const plain = r.goesOnPlain(fs, lanes);
        if (plain) try r.leadOn(&g, fs, lanes, picks);
        try r.commit(lanes, outs, picks);
        if (plain) r.seated(outs);
        defer if (began) |at| r.trace.ended(at, r.t.tp.rank, lanes, outs);
        if (fs.len > gap.most_users) return r.drawAhead(&g, fs, lanes, outs);
        if (!reserve) return;
        const rests = fs.len > 1 and r.resting(fs);
        if (behind) r.placed(fs, lanes, outs, rests);
        if (rests) return;
        for (fs, lanes, outs, 0..) |*f, *l, *out, row| {
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), out.round.next_token) != null) continue;
            const t = r.trails.getPtr(l.slot).?;
            t.proposal = .{
                .round = r.counts.all.rounds,
                .users = fs.len,
                .row = row,
                .at = @intCast(out.round.position),
                .first = out.round.next_token,
                .seed = f.draft_seed,
                .temperature = f.draft_temperature,
                .stops = Proposal.stopKey(f),
            };
            if (behind and row == 0) t.begun.?.saved = next.save(&g);
        }
    }

    /// Whole rounds of greedy requests. The ranks exchange their best tokens, not their logits.
    fn step(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        if (fs.len == 1 and fs[0].accept_cap == 0 and fs[0].draft_ids.len == 0) {
            return r.plainStep(&fs[0], &outs[0], if (start.hooked) start.layers else 0);
        }
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var all: [max_users]Lane = undefined;
        const lanes = all[0..fs.len];
        const group = lanes.len > 1;
        const drafts = !group or !r.resting(fs);
        const hidden = try r.round(&g, fs, lanes, drafts, false);
        const picks = try r.picked(&g, &fs[0], hidden);
        var behind = false;
        if (drafts and gap.drafts(lanes.len)) {
            try ops.asyncMany(&.{picks});
            behind = try r.draftBehind(&g, fs, lanes, picks, null);
            if (!behind) r.counts.all.left += 1;
        }
        const plain = r.goesOnPlain(fs, lanes);
        if (plain) try r.leadOn(&g, fs, lanes, picks);
        try r.commit(lanes, outs, picks);
        if (plain) r.seated(outs);
        if (behind) return r.placed(fs, lanes, outs, group and r.resting(fs));
        if (!group or !r.resting(fs)) try r.draftAhead(&g, fs, lanes, outs);
    }

    fn commit(r: *Rounds, lanes: []const Lane, outs: []abi.ForwardOut, picks: A) !void {
        try ops.eval(picks);
        const ids = (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0..mlx.mlx_array_size(picks)];
        var from: usize = 0;
        for (outs, lanes) |*out, *l| {
            if (std.mem.indexOfScalar(i32, ids[from..][0 .. 1 + l.n], -1) != null) return error.EmptyDistribution;
            out.round = accept(l.block(), ids[from..][0 .. 1 + l.n]);
            out.round.position = l.at + out.round.n;
            r.observe(r.records.getPtr(l.slot).?, l, out.round.accepted);
            from += 1 + l.n;
        }
        if (lanes.len > 1) r.weigh(lanes);
    }

    fn observe(r: *Rounds, own: *Record, l: *const Lane, accepted: u32) void {
        own.learn(l, accepted);
        if (l.from == .drafter and own.rule.counted()) r.stays[@intFromBool(l.warm)].learn(l.sure[0..l.n], accepted);
    }

    /// Whether one of a group's requests still rests: then all do, so that they try again together.
    fn resting(r: *Rounds, fs: []const abi.Forward) bool {
        for (fs) |*f| if (r.records.getPtr(f.slots.slice()[0]).?.rest > 0) return true;
        return false;
    }

    /// After a group's round: whether the next ones go without the drafter. It rests if the requests it drafted for would get less than 99 %
    /// of the tokens a ms, in a round of their own, that they get without drafts. The host's copies stay out of it: beside a neighbour's 15
    /// tokens a round no draft looks worth its row, but they end sooner than a rest. No clock is read: the ranks would part.
    fn weigh(r: *Rounds, lanes: []const Lane) void {
        r.weighBy(lanes, prices(lanes.len));
    }

    fn weighBy(r: *Rounds, lanes: []const Lane, rule: Prices) void {
        var rested = false;
        for (lanes) |*l| {
            // The host may have released one between the halves of a round.
            const x = r.records.getPtr(l.slot) orelse return;
            rested = rested or x.rest > 0;
            x.rest -|= 1;
        }
        if (rested) return;
        var drafting: usize = 0;
        var rows: f32 = 0;
        var tokens: f32 = 0;
        for (lanes) |*l| if (l.from == .drafter) {
            const x = &r.records.getPtr(l.slot).?.gain;
            rows += 1 + x.read / x.rounds;
            tokens += 1 + x.kept / x.rounds;
            drafting += 1;
        };
        const plain: f32 = @floatFromInt(drafting);
        const long = rule.chatsMs(lanes);
        if (drafting == 0 or tokens / (rule.trunkMs(rows) + rule.drafterMs(drafting) + long) >= 0.99 * plain / (rule.plainMs(plain) + long)) return;
        for (lanes) |*l| {
            const x = r.records.getPtr(l.slot).?;
            // Drafts that paid for some 16 rounds first: the text has changed.
            if (x.gain.rounds > 11) x.wait = rest_rounds;
            x.gain = .{};
            x.rest = x.wait;
            x.wait = @min(2 * x.wait, most_rest);
        }
    }

    /// Begins the drafts of the next round for every request that goes on, but one whose copy has stayed whole: the host copies on for it, while
    /// behind a refused token it has to find a passage anew. Behind a round that followed plain steps more of them are likely, and they would
    /// wait for the drafts.
    fn draftAhead(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, outs: []const abi.ForwardOut) !void {
        var next: [max_users]Lane = undefined;
        var n: usize = 0;
        var asked: [max_users]*Lane = undefined;
        var askers: [max_users]*const abi.Forward = undefined;
        if (lanes.len == 1 and r.records.getPtr(lanes[0].slot).?.gap) return;
        for (fs, lanes, outs) |*f, *l, *out| {
            if (l.from == .host and out.round.accepted == l.n) continue;
            if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), out.round.next_token) != null) continue;
            next[n] = .{ .slot = l.slot, .at = @intCast(out.round.position) };
            next[n].ids[0] = out.round.next_token;
            asked[n] = &next[n];
            askers[n] = f;
            n += 1;
        }
        if (n > 0) _ = try r.draft(g, askers[0..n], asked[0..n], null, null);
    }

    /// The first half of rounds the host accepts itself: the blocks' ids and logits. A draft is the drafter's likeliest token, so the host
    /// needs no law of it.
    fn begin(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        const lanes = r.open[0..fs.len];
        // The host leaves out a request whose drafts do not pay, but goes by what a round of one request costs.
        const logits = try r.round(&g, fs, lanes, fs.len == 1 or !r.resting(fs), true);
        try ops.asyncMany(&.{logits});
        var from: c_int = 0;
        for (outs, lanes) |*out, *l| {
            const n = 1 + l.n;
            out.round = .{ .n = n, .rows = n };
            @memcpy(out.round.tokens[0..n], l.block());
            out.logits = .{ .ctx = g.escape(try g.sliceAxis(logits, 0, from, from + @as(c_int, @intCast(n)))).ctx };
            from += @intCast(n);
        }
        r.n_open = fs.len;
    }

    /// Whether these rounds can run, before a rank starts a collective: both see the same, so both refuse alike.
    fn served(r: *Rounds, fs: []const abi.Forward) Verdict {
        const no = struct {
            fn no(comptime why: []const u8) Verdict {
                return .refuse(.failed, "hy41_tp: " ++ why);
            }
        }.no;
        if (fs.len == 0 or fs.len > max_users) return .refuse(.unsupported, "hy41_tp: a draft round takes 1 to 32 requests");
        for (fs, 0..) |*f, i| {
            if (!f.settles_round) return no("the host does not cut rejected drafts off its caches");
            if (f.cache_ops == null or f.rows != 1 or f.tokens.len != 1 or f.slots.len != 1 or f.positions.len != 1 or f.caches.len != 1) return no("a draft round starts from one token of one request");
            for ([_][]const u32{ f.tokens.slice(), f.draft_ids.slice() }) |ids| for (ids) |id| if (id >= r.t.cfg.vocab_size) return no("a token id past the vocabulary");
            if (f.suppress_mask.ctx != fs[0].suppress_mask.ctx) return no("the requests of a draft round share one mask");
            for (fs[0..i]) |*o| if (o.slots.slice()[0] == f.slots.slice()[0]) return no("a request twice in one draft round");
            const own = r.records.getOrPutValue(r.a, f.slots.slice()[0], .{}) catch return no("out of memory");
            if (own.value_ptr.broken) return no("a draft round of this request broke off");
        }
        // Only a valid round advances the trial mask.
        trial.round(fs);
        const rule = prices(fs.len);
        for (fs) |*f| r.records.getPtr(f.slots.slice()[0]).?.turn(rule);
        return .ok;
    }

    /// A round broke off. The ranks refuse its requests from now on; the host ends them.
    fn lost(r: *Rounds, fs: []const abi.Forward, e: anyerror) Verdict {
        r.n_open = 0;
        r.drop();
        r.burn();
        for (fs) |*f| {
            r.forget(f.slots.slice()[0]);
            r.records.getPtr(f.slots.slice()[0]).?.broken = true;
        }
        kit.log.err("[hy41_tp] a draft round failed: {t}\n", .{e});
        return .named(.failed, @errorName(e));
    }
};

/// The `n` rows of `x` before its last `behind`.
fn newest(g: *Graph, x: A, behind: u32, n: u32) !A {
    const end = shape(x)[0] - @as(c_int, @intCast(behind));
    return g.sliceAxis(x, 0, end - @as(c_int, @intCast(n)), end);
}

/// What stays of a block: its first token, then each guess that is the target's own pick behind the token before it.
fn accept(block: []const u32, picks: []const i32) abi.Round {
    var out: abi.Round = .{ .n = 1, .rows = @intCast(block.len) };
    while (out.n < block.len and picks[out.n - 1] == block[out.n]) out.n += 1;
    out.accepted = out.n - 1;
    out.next_token = @intCast(picks[out.accepted]);
    @memcpy(out.tokens[0..out.n], block[0..out.n]);
    return out;
}

/// The host's calls; `of` finds the rounds of a loaded model, null where it has no drafter.
pub fn Hooks(comptime of: fn (*anyopaque) ?*Rounds) type {
    return struct {
        pub const table: abi.NativeDrafter = blk: {
            var t: abi.NativeDrafter = .{
                .step = &step,
                .verify = &verify,
                .finish = &finish,
                .active = &active,
                .verify_group = &verifyGroup,
                .finish_group = &finishGroup,
                .group_width = &groupWidth,
                .step_group = &stepGroup,
            };
            // A server without the field runs its plain steps through `forward`.
            if (start.hooked) t.plain_rounds = &plainRounds;
            if (start.samples) t.plain_sampled = &plainSampled;
            break :blk t;
        };

        fn plainRounds(m: *anyopaque) callconv(.c) bool {
            const r = of(m) orelse return false;
            r.unasked.asked = true;
            return true;
        }

        fn plainSampled(m: *anyopaque) callconv(.c) bool {
            return of(m) != null;
        }

        const none: Verdict = .refuse(.unsupported, "hy41_tp: this load has no drafter");

        fn active(m: *anyopaque) callconv(.c) bool {
            return of(m) != null;
        }

        fn groupWidth(_: *anyopaque) callconv(.c) u32 {
            return max_users;
        }

        fn step(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
            return greedy(m, @ptrCast(f), @ptrCast(out));
        }

        fn stepGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            for (fs[0..n]) |*f| if (f.draft_temperature > 0) {
                const split = Verdict.refuse(.unsupported, "hy41_tp: a sampled round is split");
                if (!forms.agreed or !drawing.serves(fs[0..n])) return split;
                const r = of(m) orelse return none;
                if (!r.t.tp.active()) return split;
                const ok = r.served(fs[0..n]);
                if (!ok.isOk()) return ok;
                r.sample(fs[0..n], outs[0..n]) catch |e| return r.lost(fs[0..n], e);
                return .ok;
            };
            // A greedy lone request uses step, a sampled one uses nativeRound's fused ask.
            if (n == 1) return .refuse(.unsupported, "hy41_tp: one greedy request uses step");
            return greedy(m, fs[0..n], outs[0..n]);
        }

        fn greedy(m: *anyopaque, fs: []const abi.Forward, outs: []abi.ForwardOut) Verdict {
            const r = of(m) orelse return none;
            const ok = r.served(fs);
            if (!ok.isOk()) return ok;
            r.step(fs, outs) catch |e| return r.lost(fs, e);
            return .ok;
        }

        fn verify(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
            return verifyGroup(m, @ptrCast(f), @ptrCast(out), 1);
        }

        fn verifyGroup(m: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            const ok = r.served(fs[0..n]);
            if (!ok.isOk()) return ok;
            r.n_open = 0;
            r.begin(fs[0..n], outs[0..n]) catch |e| return r.lost(fs[0..n], e);
            return .ok;
        }

        fn finish(m: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            return finishGroup(m, &.{r.open[0].slot}, &.{accepted}, @ptrCast(out), 1);
        }

        fn finishGroup(m: *anyopaque, slots: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
            const r = of(m) orelse return none;
            if (n != r.n_open) return .refuse(.failed, "hy41_tp: not the draft rounds that are open");
            for (r.open[0..n], slots[0..n], accepted[0..n]) |*l, slot, k| if (slot != l.slot or k > l.n) return .refuse(.failed, "hy41_tp: another request or more drafts than were read");
            for (r.open[0..n], accepted[0..n], outs[0..n]) |*l, k, *out| {
                out.round.position = l.at + 1 + k;
                out.round.accepted = k;
                if (r.records.getPtr(l.slot)) |own| r.observe(own, l, k);
            }
            if (n > 1) r.weigh(r.open[0..n]);
            r.n_open = 0;
            return .ok;
        }
    };
}

test "hy41_tp prepared: every planned and settled width keeps exactly the required index rows" {
    var graph = struct {
        drops: usize = 0,
        fn drop(self: *@This(), _: A) void {
            self.drops += 1;
        }
    }{};
    var cases: usize = 0;
    for (0..config.pool) |p| {
        const at: u32 = @intCast(p);
        for (1..abi.max_round_tokens + 1) |planned| {
            const made = indexer.finishes(at, @intCast(planned));
            for (1..planned + 1) |actual| {
                var xs = [_]A{if (made) .{ .ctx = &graph } else .{}};
                const lane: Lane = .{ .slot = 0, .at = at, .n = @intCast(actual - 1) };
                const dropped = Rounds.trim(&graph, &xs, &.{lane}, &.{ 0, @intCast(planned) });
                const want = p != 0 and p + actual >= config.pool;
                try std.testing.expectEqual(want, xs[0].ctx != null);
                try std.testing.expectEqual(@as(usize, @intFromBool(made and !want)), dropped);
                cases += 1;
            }
        }
    }
    try std.testing.expectEqual(2112, cases);
    try std.testing.expectEqual(91, graph.drops);
}

test "hy41_tp: a draft counts as its confidences say, a copied token as often as such have stayed" {
    const testing = std.testing;
    var l: Lane = .{ .slot = 1, .at = 0, .n = 3, .from = .drafter };
    l.sure[0..3].* = .{ 0.95, 0.8, 0.5 };
    var r: Record = .{};
    for (0..12) |_| r.learn(&l, 0);
    try testing.expectEqual(0.95 * 0.8, r.offer(&l).chance[1]);
    l.from = .host;
    const fresh = r.offer(&l).chance[0];
    for (0..12) |_| r.learn(&l, 0);
    try testing.expect(r.offer(&l).chance[0] < fresh / 2);
}

test "hy41_tp: a round of 32 requests reads more than 128 rows for drafts that likely stay, not for doubtful ones" {
    var ms = trunk_ms;
    for (ms[1..]) |*x| x.* += Prices.classic.drafterMs(max_users);
    for ([_]struct { f32, usize, usize }{ .{ 0.6, 64, 128 }, .{ 0.8, 160, 256 }, .{ 0.9, 192, 256 } }) |c| {
        var offers: [max_users]budget.Offer = @splat(.init(&@as([7]f32, @splat(c[0]))));
        budget.share(&offers, &ms);
        var rows: usize = offers.len;
        for (offers) |o| rows += o.take;
        try std.testing.expect(rows >= c[1] and rows <= c[2]);
    }
}

/// A group whose request k reads `each[k][0]` of the drafter's guesses in a round and keeps `each[k][1]`; its last `copying` keep 13 of 15
/// tokens the host copies.
const Trial = struct {
    r: Rounds,
    lanes: [max_users]Lane,
    users: usize,
    copying: usize = 0,
    table: ?Prices = null,

    fn init(users: usize) !Trial {
        var t: Trial = .{ .r = undefined, .lanes = undefined, .users = users };
        t.r.a = std.testing.allocator;
        t.r.records = .empty;
        t.r.stays = @splat(.{});
        t.r.most = max_rows;
        errdefer t.deinit();
        for (t.lanes[0..users], 0..) |*l, k| {
            l.* = .{ .slot = @intCast(k), .at = 0 };
            try t.r.records.put(t.r.a, l.slot, .{});
        }
        return t;
    }

    fn deinit(t: *Trial) void {
        t.r.records.deinit(t.r.a);
    }

    fn first(t: *Trial) *Record {
        return t.r.records.getPtr(0).?;
    }

    fn turn(t: *Trial, users: usize) void {
        t.users = users;
        for (t.lanes[0..users]) |*l| t.r.records.getPtr(l.slot).?.turn(t.table orelse prices(users));
    }

    fn round(t: *Trial, each: []const [2]u32) void {
        t.turn(each.len);
        const drafts = t.first().rest == 0;
        for (each, t.lanes[0..t.users], 0..) |e, *l, k| {
            l.from = if (k + t.copying >= t.users) .host else if (drafts) .drafter else .nobody;
            l.n, const kept: u32 = switch (l.from) {
                .host => .{ 15, 13 },
                .drafter => .{ e[0], e[1] },
                .nobody => .{ 0, 0 },
            };
            t.r.records.getPtr(l.slot).?.learn(l, kept);
        }
        t.r.weighBy(t.lanes[0..t.users], t.table orelse prices(t.users));
    }

    /// How many rounds it takes until the group rests from the drafter, null if it does not in 200.
    fn untilRest(t: *Trial, each: []const [2]u32) ?u32 {
        for (1..201) |n| {
            t.round(each);
            if (t.first().rest > 0) return @intCast(n);
        }
        return null;
    }
};

fn untilRest(each: []const [2]u32) !?u32 {
    var t: Trial = try .init(each.len);
    defer t.deinit();
    return t.untilRest(each);
}

// Exercise the small-group table independently of the size that selects it.
fn classicRest(each: []const [2]u32) !?u32 {
    var t: Trial = try .init(each.len);
    defer t.deinit();
    t.table = .classic;
    return t.untilRest(each);
}

test "hy41_tp few prices: groups of two to four weigh their drafts by today's rounds, and drafts that pay by those do not rest" {
    const t = std.testing;
    for (1..10) |n| try t.expectEqual(switch (n) {
        2...4 => Prices.few,
        1, 5...8 => .classic,
        else => .steps,
    }, prices(n));
    // 4 tokens of 8 rows. 22.9 ms against 11.7 ask for 3.9, the prices of five and more, 31.2 against 15.3, for 4.1.
    const each: [2][2]u32 = @splat(.{ 3, 1 });
    try t.expectEqual(null, try untilRest(&each));
    try t.expect(try classicRest(&each) != null);
    // Nothing kept rests all the same.
    try t.expect(try untilRest(&@as([4][2]u32, @splat(.{ 3, 0 }))) != null);
    // A plain round that was begun early is cheaper.
    try t.expectApproxEqAbs(11.7, Prices.few.plainMs(2), 1e-4);
    try t.expectApproxEqAbs(14.4, Prices.few.plainMs(4), 1e-4);
    for ([_]Prices{ .classic, .steps }) |rule| for ([_]f32{ 2, 4, 16 }) |n| try t.expectEqual(rule.trunkMs(n), rule.plainMs(n));
    for (few_ms[1..max_rows], few_ms[2..]) |x, y| try t.expect(y > x);
}

test "hy41_tp few prices: two to four requests weigh a draft by how often the drafter was right at its confidence, five to eight by the confidence" {
    const t = std.testing;
    const fs: [5]abi.Forward = @splat(.{ .mode = .verify, .tokens = .{}, .rows = 1 });
    for ([_]usize{ 2, 4, 5 }) |users| {
        var takes: [2]u32 = @splat(0);
        for (&takes, [_]u32{ 0, 7 }) |*take, kept| {
            var group: Trial = try .init(users);
            defer group.deinit();
            const sure: [7]f32 = @splat(0.86);
            for (&group.r.stays) |*s| for (0..400) |_| s.learn(&sure, kept);
            group.turn(users);
            for (group.lanes[0..users]) |*l| {
                l.from = .drafter;
                l.n = 7;
                l.sure[0..7].* = sure;
            }
            group.r.allocate(fs[0..users], group.lanes[0..users], @intCast(users));
            for (group.lanes[0..users]) |*l| take.* += l.n;
        }
        errdefer std.debug.print("{d} requests take {any}\n", .{ users, takes });
        if (users <= most_few) try t.expect(takes[0] == 0 and takes[1] > 0) else try t.expectEqual(takes[0], takes[1]);
    }
}

test "hy41_tp few prices: each rule rests for itself, whichever came between" {
    var group: Trial = try .init(4);
    defer group.deinit();
    const x = group.first();
    for ([_]Prices{ .classic, .few, .steps }, 1..) |rule, n| {
        x.turn(rule);
        x.rest = @intCast(n);
    }
    for ([_]Prices{ .few, .steps, .classic }, [_]u32{ 2, 3, 1 }) |rule, rest| {
        x.turn(rule);
        try std.testing.expectEqual(rest, x.rest);
    }
}

test "hy41_tp step prices: exact takes on random offers with each group size, counting requests even when some copy" {
    var t: Trial = try .init(max_users);
    defer t.deinit();
    var prng: std.Random.DefaultPrng = .init(41);
    const random = prng.random();
    const fs: [max_users]abi.Forward = @splat(.{ .mode = .verify, .tokens = .{}, .rows = 1 });
    var different: usize = 0;
    for (2..max_users + 1) |users| for (0..256) |case| {
        const lanes = t.lanes[0..users];
        var old: [max_users]budget.Offer = undefined;
        var counted: [max_users]budget.Offer = undefined;
        var drafting: usize = 0;
        var history: f32 = 0;
        for (lanes, 0..) |*l, k| {
            l.ids = @splat(1);
            l.at = random.int(u16);
            history += @floatFromInt(l.at);
            l.n = random.uintLessThan(u32, 8);
            l.warm = case % 2 == 0;
            l.from = if (k == users - 1 or random.uintLessThan(u32, 5) == 0) .host else .drafter;
            for (l.sure[0..l.n]) |*s| s.* = random.float(f32);
            old[k] = t.r.records.getPtr(l.slot).?.offer(l);
            if (l.from == .drafter) {
                drafting += 1;
                var each: [7]f32 = undefined;
                for (each[0..l.n], l.sure[0..l.n]) |*x, s| x.* = t.r.stays[@intFromBool(l.warm)].of(s);
                counted[k] = .init(each[0..l.n]);
            } else counted[k] = old[k];
        }
        t.r.most = if (case % 3 == 0) 128 else max_rows;
        var ms = trunk_ms;
        const extra: f32 = if (drafting == 0) 0 else 4 + 0.4 * @as(f32, @floatFromInt(@min(drafting, draft_rows / 7) - 1));
        for (ms[1..]) |*x| x.* += extra;
        budget.share(old[0..users], ms[0 .. t.r.most + 1]);
        ms = if (users <= 4) few_ms else step_ms;
        const fixed: f32 = if (drafting == 0) 0 else if (users <= 4) few_drafter[drafting] else 3;
        for (ms[1..]) |*x| x.* += fixed + if (users <= 4) 0 else 12.5e-6 * history;
        budget.share(counted[0..users], ms[0 .. t.r.most + 1]);
        {
            var actual = t.lanes;
            t.r.allocate(fs[0..users], actual[0..users], drafting);
            for (actual[0..users], 0..) |*l, k| {
                const want = if (users >= 5 and users <= 8) old[k].take else counted[k].take;
                try std.testing.expectEqual(want, l.n);
                if (users == 9 and l.n != old[k].take) different += 1;
            }
        }
    };
    try std.testing.expect(different > 0);
}

test "hy41_tp step prices: 28 requests keeping one of three drafts keep drafting by default" {
    const each: [28][2]u32 = @splat(.{ 3, 1 });
    try std.testing.expectEqual(null, try untilRest(&each));
}

test "hy41_tp step prices: rest counts all requests for the table and both widths pay for the chats" {
    const each: [28][2]u32 = @splat(.{ 4, 1 });
    try std.testing.expect(try untilRest(each[0..8]) != null);
    var nine: Trial = try .init(9);
    defer nine.deinit();
    nine.copying = 1;
    try std.testing.expectEqual(null, nine.untilRest(each[0..9]));
    try std.testing.expect(try untilRest(&each) != null);
    var long: Trial = try .init(each.len);
    defer long.deinit();
    for (long.lanes[0..long.users]) |*l| l.at = 48_000;
    try std.testing.expectEqual(null, long.untilRest(&each));
}

test "hy41_tp: prices in steps fill a round of 28 up to a tile edge, and longer chats read more drafts" {
    const rows = struct {
        fn rows(at: u32, chance: f32) usize {
            var offers: [28]budget.Offer = undefined;
            for (&offers, 0..) |*o, k| {
                var each: [7]f32 = undefined;
                for (&each, 0..) |*c, n| c.* = std.math.pow(f32, chance, @floatFromInt(n + 1)) - 0.001 * @as(f32, @floatFromInt(k));
                o.* = .init(&each);
            }
            const lanes: [28]Lane = @splat(.{ .slot = 0, .at = at });
            prices(lanes.len).share(&lanes, &offers, lanes.len, max_rows);
            var n: usize = offers.len;
            for (offers) |o| n += o.take;
            return n;
        }
    }.rows;
    for ([_]struct { f32, usize, usize }{ .{ 0.5, 56, 56 }, .{ 0.6, 56, 64 }, .{ 0.7, 64, 64 }, .{ 0.85, 128, 128 } }) |case| {
        try std.testing.expectEqual(case[1], rows(500, case[0]));
        try std.testing.expectEqual(case[2], rows(48_000, case[0]));
    }
}

test "hy41_tp step prices: 28 requests rest by each table and keep separate histories across 8 and 9" {
    const testing = std.testing;
    const pays: [28][2]u32 = @splat(.{ 2, 1 });
    const wrong: [28][2]u32 = @splat(.{ 3, 0 });
    try testing.expect(try classicRest(&(pays[0..14].* ++ @as([14][2]u32, @splat(.{ 2, 0 })))) != null);
    var t: Trial = try .init(28);
    defer t.deinit();
    t.table = .classic;
    try testing.expect(t.untilRest(&wrong) != null);
    t.table = null;
    const rest = t.first().rest;
    try testing.expectEqual(null, try untilRest(&pays));
    try testing.expect(try untilRest(&wrong) != null);
    t.turn(28);
    try testing.expectEqual(0, t.first().rest);
    try testing.expectEqual(rest_rounds, t.first().wait);
    t.round(&pays);
    const gain = t.first().gain;
    t.turn(8);
    try testing.expectEqual(Gain{}, t.first().gain);
    try testing.expectEqual(rest, t.first().rest);
    try testing.expectEqual(2 * rest_rounds, t.first().wait);
    t.round(wrong[0..8]);
    t.turn(9);
    try testing.expectEqual(gain, t.first().gain);
    try testing.expectEqual(0, t.first().rest);
    try testing.expect(t.untilRest(&wrong) != null);
    t.turn(8);
    try testing.expectEqual(rest - 1, t.first().rest);
}

test "hy41_tp: a group rests from the drafter when all its drafts together do not pay, whatever one of them does" {
    const testing = std.testing;
    const good: [2]u32 = .{ 5, 4 };
    const none: [2]u32 = .{ 0, 0 };
    const wrong: [2]u32 = .{ 3, 0 };
    for ([_]usize{ 2, 3, 8, 16, 17, 32 }) |users| {
        for ([_][2]u32{ none, wrong }) |e| {
            try testing.expect((try classicRest((&@as([max_users][2]u32, @splat(e)))[0..users])).? <= 5);
        }
        try testing.expectEqual(null, try classicRest((&@as([max_users][2]u32, @splat(good)))[0..users]));
    }
    // One request that drafts well does not pay for the drafter's work for 15 others, three do for 13.
    try testing.expect(try classicRest(&([_][2]u32{good} ++ @as([15][2]u32, @splat(none)))) != null);
    try testing.expectEqual(null, try classicRest(&(@as([3][2]u32, @splat(good)) ++ @as([13][2]u32, @splat(none)))));
    // Nine drafts in eight rounds do not pay for a round as wide as there is, while a small group's rows are cheap.
    try testing.expect(try classicRest(&(@as([4][2]u32, @splat(.{ 3, 2 })) ++ @as([28][2]u32, @splat(.{ 3, 1 })))) != null);
    try testing.expectEqual(null, try classicRest(&.{ .{ 5, 2 }, .{ 5, 1 }, .{ 5, 2 }, .{ 5, 1 } }));
}

test "hy41_tp: a group rests longer each time a trial fails at once, and starts over behind drafts that paid" {
    const testing = std.testing;
    const wrong: [16][2]u32 = @splat(.{ 3, 0 });
    var t: Trial = try .init(wrong.len);
    defer t.deinit();
    for ([_]u32{ 32, 64, 128, 128 }) |wait| {
        try testing.expect(t.untilRest(&wrong).? <= 5);
        try testing.expectEqual(Gain{}, t.first().gain);
        for (0..wait) |k| {
            try testing.expectEqual(wait - k, t.first().rest);
            t.round(&wrong);
        }
        try testing.expectEqual(0, t.first().rest);
    }
    for (0..20) |_| t.round(&@as([wrong.len][2]u32, @splat(.{ 5, 4 })));
    try testing.expect(t.untilRest(&wrong) != null);
    try testing.expectEqual(rest_rounds, t.first().rest);
}

test "hy41_tp: what the host copies for others does not send the drafter to rest, nor keep it at work" {
    const testing = std.testing;
    for ([_]usize{ 2, 4, 8, 16, 32 }) |users| for ([_][2]u32{ .{ 7, 4 }, .{ 3, 0 } }) |e| {
        var t: Trial = try .init(users);
        defer t.deinit();
        t.copying = users - 1;
        const rests = t.untilRest((&@as([max_users][2]u32, @splat(e)))[0..users]);
        try testing.expectEqual(e[1] == 0, rests != null);
    };
}

test "hy41_tp BF16 head: a real pick and draft share the switch, a lone step keeps the codes" {
    const tk = @import("fast/testkit.zig");
    const bill = @import("bill.zig");
    const Later = @import("pair_test.zig").Later;
    const plugin = @import("../plugin.zig");
    const machine = kit.system.memoryOverrides();
    const was = machine.*;
    defer machine.* = was;
    machine.device_working_set = 1 << 40;
    bill.matrix_unit = true;
    defer bill.matrix_unit = null;
    trial.test_wanted = true;
    defer trial.test_wanted = null;
    var b: @import("reference_test.zig").Bench = undefined;
    try b.openOn(tk.stream(), .{ .bits = 4, .wide = true, .drafts = true, .released = true }, &.{ .rank = 0, .world_size = 2, .all_sum = &Later(false).exchange, .all_gather = &Later(true).exchange }, null);
    defer b.close();
    const m: *plugin.Model = @ptrCast(@alignCast(b.t.model));
    const r = &m.rounds.?;
    try std.testing.expect(r.t.upper != null and r.t.head.head_bf16 != null);
    trial.load(true);
    defer trial.load(false);
    var g = b.g.scope();
    defer g.deinit();
    const f = std.mem.zeroes(abi.Forward);
    const one = try g.zeros(&.{ 1, 3072 }, .bfloat16);
    const two = try g.zeros(&.{ 2, 3072 }, .bfloat16);
    const kv = try g.zeros(&.{ 1, 576 }, .bfloat16);
    const first = try g.fromSlice(i32, &.{7}, &.{1});
    for ([_]u32{ 0, 1 << 15, 1 << 6, 0 }) |mask| {
        try std.testing.expect(trial.pass(&.{ 1, trial.magic[0], trial.magic[1], 1, 0, 1, mask }, 0, 7));
        const before = forms.heads;
        try ops.eval(try r.picked(&g, &f, one));
        try std.testing.expectEqual(before.codes + 1, forms.heads.codes);
        try ops.eval(try r.picked(&g, &f, two));
        const d = try drafter.draft(&r.d, &r.t, &g, &.{.{ .past = 1, .hidden = one, .history = &.{kv} }}, first, 3);
        try ops.eval(d.ids);
        const use = mask == 1 << 6 and fast.ready(g.s);
        try std.testing.expectEqual(before.codes + @as(u64, if (use) 1 else 3), forms.heads.codes);
        try std.testing.expectEqual(before.expanded + @as(u64, if (use) 2 else 0), forms.heads.expanded);
    }
}
