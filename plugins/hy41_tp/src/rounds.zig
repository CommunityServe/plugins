//! Draft rounds, as the server asks for them (`NativeDrafter`): each request's committed token and the tokens guessed behind it, by the
//! drafter or copied by the host from the context, are read by the target in one forward of all requests, and the guesses it agrees with
//! stay. Both ranks of a pair run every round on the same ids and see the same picks. The host cuts the rejected rows off its caches.

const std = @import("std");
const kit = @import("mlx_serve");
const budget = @import("budget.zig");
const drafter = @import("drafter.zig");
const fast = @import("fast/fast.zig");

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
    /// Of each target layer `[rows, best]`.
    picks: []?A,
    /// Drafts behind one of the rows, begun while the host settles the round before. They are good as long as the rows are: until the slot's
    /// next forward or its end, whatever other slots do. The ranks see the same calls, so both use them or neither does.
    begun: ?Begun = null,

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
        return if (t.begun) |x| x.at == l.at and x.first == l.ids[0] else false;
    }

    /// The row of the last of `past` tokens, if it is here.
    fn row(t: *const Trail, past: u32) ?c_int {
        return if (past > t.at and past - t.at <= t.rows) @intCast(past - t.at - 1) else null;
    }
};

/// One request's row of the drafts `made` for several, behind `at` tokens and the token `first`.
const Begun = struct {
    at: u32,
    first: u32,
    row: usize,
    made: drafter.Drafts,

    fn deinit(x: *const Begun) void {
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
const trunk_ms: [max_rows + 1]f32 = blk: {
    const at = [_]f32{ 1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 320, 384 };
    const ms = [_]f32{ 13.1, 15.3, 18.6, 26.8, 34.1, 47.3, 70, 96, 110.9, 131.2, 140.5, 157.6 };
    var out: [max_rows + 1]f32 = undefined;
    out[0] = 0;
    var k: usize = 0;
    for (out[1..], 1..) |*o, r| {
        if (r > at[k + 1]) k += 1;
        o.* = ms[k] + (ms[k + 1] - ms[k]) * (r - at[k]) / (at[k + 1] - at[k]);
    }
    break :blk out;
};

fn trunkMs(rows: f32) f32 {
    return trunk_ms[@min(max_rows, @as(usize, @intFromFloat(@round(rows))))];
}

/// What the drafter adds, by the requests it drafts for. The blocks of more are shorter, and its pass is no longer.
fn drafterMs(requests: usize) f32 {
    return if (requests == 0) 0 else 4 + 0.4 * @as(f32, @floatFromInt(@min(requests, draft_rows / 7) - 1));
}

/// The drafts of each of `requests` blocks of up to `most`: the drafter reads all blocks in one pass.
fn draftsEach(requests: usize, most: u32) u32 {
    return @min(most, @as(u32, @intCast(draft_rows / requests)));
}

pub const Rounds = struct {
    a: std.mem.Allocator,
    s: mlx.mlx_stream,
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

    pub fn deinit(r: *Rounds) void {
        r.side.clear();
        var it = r.trails.valueIterator();
        while (it.next()) |t| t.deinit(r.a);
        r.trails.deinit(r.a);
        r.records.deinit(r.a);
    }

    /// Slot `slot` holds no request any more.
    pub fn release(r: *Rounds, slot: u32) void {
        r.forget(slot);
        _ = r.records.remove(slot);
    }

    fn forget(r: *Rounds, slot: u32) void {
        if (r.trails.fetchRemove(slot)) |t| t.value.deinit(r.a);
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
            errdefer r.a.free(picks);
            for (picks, r.side.picks) |*k, p| k.* = if (p) |x| try newest(&g, x, behind, n) else null;
            for (picks) |*k| if (k.*) |x| {
                k.* = g.escape(x);
            };
            r.trails.putAssumeCapacity(slots[u], .{ .at = f.positions.slice()[u] + own - n, .rows = n, .hidden = g.escape(hidden), .picks = picks });
            behind += own;
        }
    }

    /// Fills `lanes` with the guesses the round reads, the drafter's only if it `drafts`.
    fn plan(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []Lane, drafts: bool) !void {
        var asked: [max_users]*Lane = undefined;
        var askers: [max_users]*const abi.Forward = undefined;
        var n: usize = 0;
        for (fs, lanes) |*f, *l| {
            const copy = f.draft_ids.slice();
            const most = @min(f.accept_cap, budget.max_drafts);
            l.* = .{ .slot = f.slots.slice()[0], .at = f.positions.slice()[0] };
            l.ids[0] = f.tokens.slice()[0];
            if (copy.len > 0) {
                l.from = .host;
                l.n = @min(copy.len, most);
                @memcpy(l.ids[1..][0..l.n], copy[0..l.n]);
            } else if (r.trails.getPtr(l.slot)) |t| if (drafts and most > 0 and t.row(l.at) != null) {
                l.from = .drafter;
                l.n = @min(r.d.facts.block - 1, most);
                asked[n] = l;
                askers[n] = f;
                n += 1;
            };
        }
        if (n > 0) try r.guess(g, askers[0..n], asked[0..n]);
        var offers: [max_users]budget.Offer = undefined;
        for (fs, lanes, offers[0..lanes.len]) |*f, *l, *o| {
            // The target says a stop itself, so none is read, nor what follows it.
            for (l.ids[1..][0..l.n], 0..) |id, k| if (std.mem.indexOfScalar(u32, f.stop_ids.slice(), id) != null) {
                l.n = @intCast(k);
                break;
            };
            o.* = r.records.getPtr(l.slot).?.offer(l);
        }
        // Two ranks may never choose by their own clocks: they would read unlike rows. `round_ms` is rank 0's on both.
        if (lanes.len > 1) {
            var ms = trunk_ms;
            for (ms[1..]) |*x| x.* += drafterMs(n);
            budget.share(offers[0..lanes.len], ms[0 .. r.most + 1]);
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

    /// Fills `lanes`, asked for by `fs`, with the drafts begun for them, those it has to begin now included. Waits for them: whether they are
    /// ready is each rank's own clock, and how many rows the round reads hangs on them.
    fn guess(r: *Rounds, g: *Graph, fs: []const *const abi.Forward, lanes: []const *Lane) !void {
        var asked: [max_users]*Lane = undefined;
        var askers: [max_users]*const abi.Forward = undefined;
        var n: usize = 0;
        for (fs, lanes) |f, l| if (!r.trails.getPtr(l.slot).?.fits(l)) {
            asked[n] = l;
            askers[n] = f;
            n += 1;
        };
        if (n > 0) try r.draft(g, askers[0..n], asked[0..n]);
        for (lanes) |l| {
            const own = r.trails.getPtr(l.slot).?.begun.?;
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

    /// Begins `draftsEach` drafts behind each of `lanes` on the GPU, for their trails to hold.
    fn draft(r: *Rounds, g: *Graph, fs: []const *const abi.Forward, lanes: []const *Lane) !void {
        const layers = r.d.layers.len;
        const from = try g.a.alloc(drafter.Source, lanes.len);
        defer g.a.free(from);
        const histories = try g.a.alloc(A, lanes.len * layers);
        defer g.a.free(histories);
        const first = try g.a.alloc(i32, lanes.len);
        defer g.a.free(first);
        for (lanes, fs, from, first, 0..) |l, f, *source, *id, k| {
            const t = r.trails.getPtr(l.slot).?;
            const row = t.row(l.at).?;
            const own = histories[k * layers ..][0..layers];
            for (own, r.d.facts.targets, t.picks) |*h, layer, p| {
                var vg = g.scope();
                defer vg.deinit();
                var view: abi.KvView = .{};
                const o = f.cache_ops.?;
                if (!o.view(f.caches.slice()[0], layer, .{ .ctx = r.s.ctx }, &view).isOk()) return error.DraftCache;
                defer o.release(&view);
                const cached: A = .{ .ctx = view.k.ctx };
                const sh = shape(cached);
                h.* = try g.keep(try drafter.history(&vg, try vg.reshape(cached, &.{ sh[2], sh[3] }), if (p) |x| try vg.sliceAxis(x, 0, row, row + 1) else null, l.at));
            }
            source.* = .{ .past = l.at, .hidden = try g.sliceAxis(t.hidden, 0, row, row + 1), .history = own };
            id.* = @intCast(l.ids[0]);
        }
        // Before all else: MLX copies a cache whole when the next forward appends to it while a draft still holds it.
        try ops.asyncMany(histories);
        const out = try drafter.draft(&r.d, &r.t, g, from, try g.fromSlice(i32, first, &.{@intCast(lanes.len)}), draftsEach(lanes.len, r.d.facts.block - 1));
        // Read by the host as they lie.
        const made: drafter.Drafts = .{ .ids = try g.contiguous(out.ids), .sure = try g.contiguous(out.sure) };
        try ops.asyncMany(&.{ made.ids, made.sure });
        for (lanes, 0..) |l, row| {
            const t = r.trails.getPtr(l.slot).?;
            if (t.begun) |*x| x.deinit();
            t.begun = .{ .at = l.at, .first = l.ids[0], .row = row, .made = .{ .ids = g.escape(made.ids), .sure = g.escape(made.sure) } };
        }
    }

    /// The target's forward over the blocks of `lanes`, one behind the other: its rows `[rows, hidden]` behind the final norm, or their
    /// logits.
    fn read(r: *Rounds, g: *Graph, fs: []const abi.Forward, lanes: []const Lane, logits: bool) !A {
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
        for (lanes, 0..) |*l, u| @memcpy(tokens[u * each ..][0 .. 1 + l.n], l.block());
        r.side.counts = counts[0..lanes.len];
        defer r.side.counts = &.{};
        var out: abi.ForwardOut = .{};
        const v = r.forward(r.model, &.{
            .mode = if (lanes.len == 1) .verify else .batched_rows,
            .logits = if (logits) .all_rows else .none,
            .want_hidden = !logits,
            .rows = each,
            .tokens = .of(tokens),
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

    /// Whole rounds of greedy requests. The ranks exchange their best tokens, not their logits.
    fn step(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        var all: [max_users]Lane = undefined;
        const lanes = all[0..fs.len];
        const group = lanes.len > 1;
        try r.plan(&g, fs, lanes, !group or !r.resting(fs));
        const hidden = try r.read(&g, fs, lanes, false);
        var logits = try r.t.head.logits(&g, hidden);
        const mask: A = .{ .ctx = fs[0].suppress_mask.ctx };
        if (mask.ctx != null) {
            const n = shape(logits)[1];
            const from = n * @as(c_int, @intCast(r.t.tp.rank));
            logits = try g.where(try g.sliceAxis(mask, 0, from, from + n), try g.scalarLike(logits, -std.math.inf(f32)), logits);
        }
        const picks = (try drafter.best(&g, r.t.tp, logits, null)).ids;
        try ops.eval(picks);
        const said = (mlx.mlx_array_data_int32(picks) orelse return error.NoData)[0..mlx.mlx_array_size(picks)];
        var from: usize = 0;
        for (outs, lanes) |*out, *l| {
            out.round = accept(l.block(), said[from..][0 .. 1 + l.n]);
            out.round.position = l.at + out.round.n;
            r.records.getPtr(l.slot).?.learn(l, out.round.accepted);
            from += 1 + l.n;
        }
        if (group) r.weigh(lanes);
        if (!group or !r.resting(fs)) try r.draftAhead(&g, fs, lanes, outs);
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
        if (drafting == 0 or tokens / (trunkMs(rows) + drafterMs(drafting)) >= 0.99 * plain / trunkMs(plain)) return;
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
        if (n > 0) try r.draft(g, askers[0..n], asked[0..n]);
    }

    /// The first half of rounds the host accepts itself: the blocks' ids and logits. A draft is the drafter's likeliest token, so the host
    /// needs no law of it.
    fn begin(r: *Rounds, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
        var g: Graph = .init(r.a, r.s);
        defer g.deinit();
        const lanes = r.open[0..fs.len];
        // The host leaves out a request whose drafts do not pay, but goes by what a round of one request costs.
        try r.plan(&g, fs, lanes, fs.len == 1 or !r.resting(fs));
        const logits = try r.read(&g, fs, lanes, true);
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
        return .ok;
    }

    /// A round broke off. The ranks refuse its requests from now on; the host ends them.
    fn lost(r: *Rounds, fs: []const abi.Forward, e: anyerror) Verdict {
        r.n_open = 0;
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
        pub const table: abi.NativeDrafter = .{
            .step = &step,
            .verify = &verify,
            .finish = &finish,
            .active = &active,
            .verify_group = &verifyGroup,
            .finish_group = &finishGroup,
            .group_width = &groupWidth,
            .step_group = &stepGroup,
        };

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
            // Of one request alone the host plans the drafts for `step`, not for this call.
            if (n == 1) return .refuse(.unsupported, "hy41_tp: one request is no group");
            // The host accepts a sampled request's drafts itself.
            for (fs[0..n]) |*f| if (f.draft_temperature > 0) return .refuse(.unsupported, "hy41_tp: a sampled round is split");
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
                if (r.records.getPtr(l.slot)) |own| own.learn(l, k);
            }
            if (n > 1) r.weigh(r.open[0..n]);
            r.n_open = 0;
            return .ok;
        }
    };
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
    for (ms[1..]) |*x| x.* += drafterMs(max_users);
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

    fn init(users: usize) !Trial {
        var t: Trial = .{ .r = undefined, .lanes = undefined, .users = users };
        t.r.a = std.testing.allocator;
        t.r.records = .empty;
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

    fn round(t: *Trial, each: []const [2]u32) void {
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
        t.r.weigh(t.lanes[0..t.users]);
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

test "hy41_tp: a group rests from the drafter when all its drafts together do not pay, whatever one of them does" {
    const testing = std.testing;
    const good: [2]u32 = .{ 5, 4 };
    const none: [2]u32 = .{ 0, 0 };
    const wrong: [2]u32 = .{ 3, 0 };
    for ([_]usize{ 2, 3, 8, 16, 17, 32 }) |users| {
        for ([_][2]u32{ none, wrong }) |e| {
            try testing.expect((try untilRest((&@as([max_users][2]u32, @splat(e)))[0..users])).? <= 5);
        }
        try testing.expectEqual(null, try untilRest((&@as([max_users][2]u32, @splat(good)))[0..users]));
    }
    // One request that drafts well does not pay for the drafter's work for 15 others, three do for 13.
    try testing.expect(try untilRest(&([_][2]u32{good} ++ @as([15][2]u32, @splat(none)))) != null);
    try testing.expectEqual(null, try untilRest(&(@as([3][2]u32, @splat(good)) ++ @as([13][2]u32, @splat(none)))));
    // Nine drafts in eight rounds do not pay for a round as wide as there is, while a small group's rows are cheap.
    try testing.expect(try untilRest(&(@as([4][2]u32, @splat(.{ 3, 2 })) ++ @as([28][2]u32, @splat(.{ 3, 1 })))) != null);
    try testing.expectEqual(null, try untilRest(&.{ .{ 5, 2 }, .{ 5, 1 }, .{ 5, 2 }, .{ 5, 1 } }));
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
