//! Hy4.1-flash's text forward. A rank of a pair holds half the heads, inner widths, table rows and vocabulary (`config.cutOf`). The ranks meet
//! in one exchange of Engram rows, two sums a layer, each needing the one before it, and a gather of the logits. Between those both have the
//! same streams, so they choose the same tokens and experts. A long prompt index split also exchanges the picked groups.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const start = @import("start.zig");
const forms = @import("forms.zig");
const streams = @import("streams.zig");
const attn = @import("attention.zig");
const indexer = @import("indexer.zig");
const ff = @import("experts.zig");
const latent_sum = @import("latent_sum.zig");
const read_trial = @import("read_once.zig");
const engram = @import("engram.zig");
const trace = @import("pass_trace.zig");
const drafter = @import("drafter.zig");
const config = @import("../config.zig");
const Config = config.Config;

const fast = @import("fast/fast.zig");

const mlx = kit.mlx;
const run = kit.bases.run;
const block = kit.bases.block;
const shape = kit.mlx_ops.shape;
const dtype = kit.mlx_ops.dtype;
const A = mlx.mlx_array;
const Graph = kit.mlx_ops.Graph;
const Ctx = block.Ctx;

const Layer = struct {
    attn_site: streams.Site,
    attention: attn.Attention,
    attn_out: A,
    mlp_site: streams.Site,
    mlp: union(enum) { dense: ff.SwiGlu, experts: ff.Experts },
    mlp_out: A,
};

/// The layers of a prompt that the GPU has before it at most: enough that it does not wait for the next to be built, and their memory is bounded.
const ahead = 2;

/// Off, a forward computes nothing before its result is asked for: a test that looks at the calls alone, or a timing to compare with.
pub var submits = true;

pub const Trunk = struct {
    pub const batches_decode = true;
    pub const prompt_last_row = true;

    pub const Weights = struct {
        cfg: *const Config,
        /// Tokens the tables add nothing at.
        silent: [3]u32,
        /// The experts are in 12 bits, on both ranks (`config.Kind.lossless`).
        lossless: bool,
        turns: A,
        embed: A,
        layers: []const Layer,
        /// For each layer, where the pair holds them (`latent_sum.hold`).
        wholes: []const ?latent_sum.Whole = &.{},
        tables: []const engram.Table,
        head_site: streams.Site,
        head: weights.Matrix,
        /// What a forward and the drafter tell each other, if there is one.
        side: ?*drafter.Side = null,
        pass_head: ?*trace.Head = null,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = streams.epsOf(cfg);
        var c = r.ctx(g, shared);
        const counts = if (w.side) |side| side.counts else &.{};
        const make: ?*start.Begun = if (w.side) |side| side.make else null;
        const begun: ?*const start.Begun = if (w.side) |side| side.take else null;
        var rows: facts.Rows = try .init(g, w.turns, &c, counts);
        rows.prompt = facts.Prompt.of(c.mode, rows.users, counts, rows.tokens.len, c.tp.rank);
        defer rows.deinit(g);
        // A draft round is a step however many rows it reads.
        const prompt = counts.len == 0 and rows.tokens.len > fast.experts.decode_rows;
        // The ranks' sum of up to 8 rows is over before a layer's matrices are read, so the reading would hold the step up.
        const reads = rows.tokens.len > 8 and !prompt;
        const n: c_int = @intCast(rows.tokens.len);
        if (w.side == null or w.side.?.choose == null) forms.pass(rows.tokens.len);
        var row = try r.input(g, try g.take(w.embed, ids, 0), ids);
        const dt = dtype(row);
        const every = try g.astype(try g.reshape(ids, &.{ r.slots, r.rows }), .int32);
        var flat = try g.reshape(every, &.{-1});
        const taken: ?A = if (n < shape(flat)[0]) try rows.within(g, r.rows) else null;
        if (taken) |h| {
            flat = try g.take(flat, h, 0);
            row = try g.take(try g.reshape(row, &.{ -1, @intCast(cfg.hidden_size) }), h, 0);
        }
        row = try g.reshape(row, &.{ n, 1, @intCast(cfg.hidden_size) });
        const prepared = if (w.side) |side| side.open_rows else null;
        const histories = if (w.side) |side| side.histories else null;
        const open = prepared orelse if (begun) |b| try g.a.dupe(A, b.open) else try indexer.openRows(cfg, &c, rows.starts);
        defer if (prepared == null) g.a.free(open);
        const marks = if (w.pass_head) |h| &h.data else null;
        const watch: ?trace.Watch = if (marks) |times| .{
            .marks = times,
            .hashes = if (times[0] == 0 and begun == null and n > 1) g.a.alloc(A, w.tables.len) catch &.{} else &.{},
        } else null;
        defer if (watch) |v| g.a.free(v.hashes);
        const early = submits and c.tp.active() and w.tables.len > 0 and make != null;
        if (submits and !early and begun == null and prepared == null) try facts.handOver(g, open, .{});
        if (w.pass_head) |h| h.point(&h.before);
        const found: A = if (begun) |b| b.found else if (w.tables.len > 0) try engram.lookup(g, cfg, &c, w.tables, every, taken, if (make) |b| b.seats[0].past else null, if (early) open else null, histories, if (watch) |v| v.hashes else &.{}) else .{};
        if (w.pass_head) |h| h.point(&h.after);
        if (watch) |v| v.poll(found);
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum. Handed over, they are ahead.
        if (c.tp.active() and w.tables.len > 0 and !early and begun == null) row = try facts.after(g, row, &.{found});
        const all: Input = .{ .flat = flat, .row = row, .found = found, .dt = dt };
        const last_row = r.logits == .last_row and !r.want_hidden and r.slots == 1;
        var x: streams.Streams = undefined;
        const once = read_trial.takes(n, w.lossless) and (!@import("builtin").is_test or n <= halves.through);
        if (cutOf(&r, &c, counts.len > 0)) |cut| {
            const second = [_]u32{c.positions[0] + @as(u32, @intCast(cut))};
            var ctx_a = c;
            var ctx_b = c;
            ctx_a.rows = cut;
            ctx_b.rows = n - cut;
            ctx_b.positions = &second;
            var rows_a: facts.Rows = try .init(g, w.turns, &ctx_a, &.{});
            rows_a.prompt = rows.prompt;
            defer rows_a.deinit(g);
            var rows_b: facts.Rows = try .init(g, w.turns, &ctx_b, &.{});
            rows_b.prompt = rows.prompt;
            defer rows_b.deinit(g);
            // The first half ends a token group, so the second finds none open.
            const none = try g.a.alloc(A, w.layers.len);
            defer g.a.free(none);
            @memset(none, .{});
            var a: Flow = try .init(g, w, &r, &ctx_a, rows_a, open, try all.part(g, 0, cut), .hops);
            defer a.deinit();
            var b: Flow = try .init(g, w, &r, &ctx_b, rows_b, none, try all.part(g, cut, n), .hops);
            defer b.deinit();
            var sent: Sent = .{};
            // One half's sum crosses the link while the GPU has a part of the other half's work.
            for (0..w.layers.len) |i| {
                const last = i + 1 == w.layers.len;
                defer if (watch) |v| v.poll(found);
                // Of the last layer the second half reads only what the first one caches.
                if (last) try a.cachesOnly(i) else try a.attention(i, false);
                if (once) {
                    try b.attention(i, last and last_row);
                    if (!last) {
                        try a.feedTogether(&b, i);
                        if (w.pass_head) |h| h.layer(i);
                        try sent.wait(g, i, b.x.y);
                    }
                    continue;
                }
                if (i > 0) {
                    try b.feedForward(i - 1);
                    if (w.pass_head) |h| h.layer(i - 1);
                    try sent.wait(g, i - 1, b.x.y);
                }
                if (!last) try a.feedForward(i);
                try b.attention(i, last and last_row);
            }
            try b.feedForward(w.layers.len - 1);
            x = b.x;
        } else {
            var f: Flow = try .init(g, w, &r, &c, rows, open, all, if (reads) .reads else .waits);
            defer f.deinit();
            if (make) |b| {
                try f.begin(b);
                return .{};
            }
            const first = if (begun) |b| b.layers else 0;
            if (begun) |b| try f.goOn(b);
            var late = begun;
            var sent: Sent = .{};
            // Those that go on, once `side.choose` has said so.
            var fewer: ?facts.Rows = null;
            defer if (fewer) |*some| some.deinit(g);
            var wide = rows.tokens.len;
            for (first..w.layers.len) |i| {
                {
                    var lg = g.scope();
                    defer lg.deinit();
                    // Nothing after the last caches reads the other rows.
                    try f.attentionIn(&lg, i, i + 1 == w.layers.len and last_row and std.mem.indexOfScalar(u32, r.capture_layers, @intCast(i)) == null);
                    try f.feedForwardIn(&lg, i);
                }
                if (i == 0) if (w.side) |side| if (side.choose) |choose| {
                    try f.land();
                    if (submits) try kit.mlx_ops.asyncMany(&.{f.x.y});
                    try choose.call(choose.ctx);
                    fewer = try f.leading(side.counts);
                    if (fewer) |some| wide = some.tokens.len;
                    forms.pass(wide);
                    continue;
                };
                if (!submits or !handsOver(wide, i - first)) continue;
                forms.ran(.handed, wide);
                // A sum handed over by itself is waited for as MLX does. So the launch that reads it goes too, which the next layer builds first. Not
                // the first one of a step that nothing was begun for: the GPU has nothing else to do.
                if (f.x.waits and i + 1 < w.layers.len and (i > first or begun != null)) {
                    f.due = .{};
                    if (late) |b| if (i >= (first + w.layers.len) / 2) {
                        f.due.?.late = b;
                        late = null;
                    };
                    continue;
                }
                try f.land();
                // The GPU begins with this layer while the next is built. Not before the layer's scope ends: what that holds MLX can neither free
                // nor write over.
                if (late) |b| if (i >= (first + w.layers.len) / 2) {
                    try f.write(b, .{ .now = &.{f.x.y} });
                    late = null;
                    continue;
                };
                try kit.mlx_ops.asyncMany(&.{f.x.y});
                if (w.pass_head) |h| h.layer(i);
                if (prompt) try sent.wait(g, i, f.x.y);
                if (watch) |v| v.poll(found);
            }
            if (late) |b| {
                try f.land();
                try f.write(b, .last);
            }
            x = f.x;
        }
        c.g = g;
        const last = try streams.enter(g, x, &w.head_site, eps);
        if (w.side) |side| side.hidden = g.escape(last.x);
        return r.finish(g, &c, try g.reshape(last.x, &.{ if (counts.len > 0) 1 else r.slots, -1, @intCast(cfg.hidden_size) }), Head, &w.head);
    }
};

/// Whether the GPU gets what is built once `before` layers of this forward and one more are. The result takes what is left. Handing over
/// every layer of a row alone made its step 0.2 ms longer on two M5 Ultra, and of a few rows a round 0.07 ms.
fn handsOver(rows: usize, before: usize) bool {
    return rows > forms.most_rows or before % 4 == 0;
}

test "hy41_tp: one to eight rows hand over their first layer and every fourth behind it, more rows each layer" {
    for (0..42) |i| {
        for ([_]usize{ 1, 2, 8 }) |rows| try std.testing.expectEqual(i % 4 == 0, handsOver(rows, i));
        for ([_]usize{ 9, 200 }) |rows| try std.testing.expect(handsOver(rows, i));
    }
}

/// Cut from 960 rows and share the index behind 32,768 kept tokens. Tests scale
/// these widths and the maximum joint launch down to the fixture's size.
pub var halves: struct { from: c_int = 960, through: c_int = fast.experts.max_rows, tile: c_int = 64, index_from: u32 = 32768 } = .{};

test "hy41_tp read once: production cut and shared index threshold" {
    try std.testing.expectEqual(960, halves.from);
    try std.testing.expectEqual(32768, halves.index_from);
}

/// Where a prompt pass is cut in two, or null: at the end of a token group and of a tile, counted from the group its rows begin in.
fn cutOf(r: *const run.Run, c: *const Ctx, uneven: bool) ?c_int {
    if (!c.tp.active() or r.slots != 1 or uneven or !submits or r.rows < halves.from) return null;
    if (r.logits == .all_rows or r.want_hidden or r.capture_layers.len > 0) return null;
    const tile = halves.tile;
    const before: c_int = @intCast(c.positions[0] % config.pool);
    const cut = @divFloor(@divFloor(r.rows, 2) + tile - 1, tile) * tile - before;
    return if (cut > 0 and cut < r.rows) cut else null;
}

test "hy41_tp read once: both ranks take one 12-bit stream through the longest merged tail" {
    const t = std.testing;
    const bank = fast.experts;
    // The host may add a tail shorter than TAIL_MERGE_MAX. Exercise every starting group offset.
    for (1..bank.max_rows) |length| {
        const n: c_int = @intCast(length);
        for (0..config.pool) |offset| {
            const pos = [_]u32{@intCast(offset)};
            const r: run.Run = .{ .mode = .prefill, .rows = n, .positions = &pos };
            var first: ?c_int = null;
            for ([_]u32{ 0, 1 }) |rank| {
                var c: Ctx = undefined;
                c.positions = r.positions;
                c.tp = .{ .rank = rank, .world_size = 2, .ops = .{ .rank = rank, .world_size = 2, .all_sum = undefined, .all_gather = undefined } };
                const cut = cutOf(&r, &c, false);
                if (rank == 0) first = cut else try t.expectEqual(first, cut);
                try t.expectEqual(n >= 960, cut != null);
                if (cut) |a| {
                    try t.expect(read_trial.takes(n, true));
                    try t.expect(read_trial.takesHalves(a, n - a));
                    // Both halves apart and the join must use the same activation and reduction.
                    for ([_]c_int{ a, n - a, n }) |rows| {
                        try t.expect(bank.pastPlan(rows, 512));
                        try t.expect(fast.expert12.streams(rows * bank.topk, 512, 1536, 768, 10));
                        try t.expect(fast.expert12.streams(rows * bank.topk, 512, 768, 1536, 10));
                    }
                }
            }
        }
    }
}

/// The rows of a pass before its first layer, `[rows, ..]`, but `found` `[tables, rows, ..]`.
const Input = struct {
    flat: A,
    row: A,
    found: A,
    dt: kit.mlx_ops.Dtype,

    fn part(p: *const Input, g: *Graph, from: c_int, to: c_int) !Input {
        return .{
            .flat = try g.sliceAxis(p.flat, 0, from, to),
            .row = try g.sliceAxis(p.row, 0, from, to),
            .found = if (p.found.ctx != null) try g.sliceAxis(p.found, 1, from, to) else .{},
            .dt = p.dt,
        };
    }
};

/// The layers of a prompt that the GPU has, of which the host waits for the oldest.
const Sent = struct {
    ys: [ahead]A = @splat(.{}),

    fn wait(s: *Sent, g: *Graph, i: usize, y: A) !void {
        const before = &s.ys[i % ahead];
        if (before.ctx != null) {
            try kit.mlx_ops.eval(before.*);
            g.drop(before.*);
        }
        before.* = try g.keep(y);
    }
};

/// For tests: how many products an Engram layer found made.
pub var products_early: usize = 0;

/// What a layer's first launches make that a hand-over behind them names.
const most_first = 6;

/// Rows on their way through the layers.
const Flow = struct {
    g: *Graph,
    w: *const Trunk.Weights,
    r: *const run.Run,
    c: *Ctx,
    rows: facts.Rows,
    open: []A,
    beside: attn.Beside,
    found: A,
    /// `engram.rowsAtOnce` of it, once a layer has asked.
    ready: ?A = null,
    /// Products of the next table, made beside earlier launches (`withProduct`).
    made_early: [engram.most_early]A = @splat(.{}),
    silent: A,
    dt: kit.mlx_ops.Dtype,
    /// What becomes of the GPU's time while a sum is on the link: it waits, it reads what it needs next, or it has other rows' work.
    link: enum { waits, reads, hops },
    x: streams.Streams,
    /// Takes what each layer's cache takes.
    made: ?*start.Begun = null,
    /// The next layer hands over what is built once it has the launch that reads the last sum; `late`, whose rows are written then.
    due: ?struct { late: ?*const start.Begun = null } = null,

    fn init(g: *Graph, w: *const Trunk.Weights, r: *const run.Run, c: *Ctx, rows: facts.Rows, open: []A, in: Input, link: @FieldType(Flow, "link")) !Flow {
        const cfg = w.cfg;
        const each = [_]c_int{ @intCast(rows.tokens.len), @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) };
        const x = try streams.settled(g, try g.broadcast(try g.astype(in.row, .float32), &each), in.dt);
        const ids = try engram.digits(g, in.flat, in.dt);
        const silent = try engram.silentRows(g, in.flat, &w.silent);
        return .{ .g = g, .w = w, .r = r, .c = c, .rows = rows, .open = open, .beside = .{ .ids = ids, .index = try g.a.alloc(A, w.layers.len) }, .found = in.found, .silent = silent, .dt = in.dt, .link = link, .x = x };
    }

    fn deinit(f: *const Flow) void {
        f.g.a.free(f.beside.index);
    }

    /// Runs the first `b.layers` layers for a later forward to `take`. The GPU gets layer 0 at once, with what the ranks exchange for all
    /// layers, and the others as `handsOver` says, the last at the end.
    fn begin(f: *Flow, b: *start.Begun) !void {
        const g = f.g;
        f.made = b;
        defer f.made = null;
        if (f.found.ctx != null) b.found = g.escape(f.found);
        b.open = try g.a.dupe(A, f.open);
        for (b.open) |*o| if (o.ctx != null) {
            o.* = g.escape(o.*);
        };
        for (0..b.layers) |i| {
            {
                var lg = g.scope();
                defer lg.deinit();
                try f.attentionIn(&lg, i, false);
                try f.feedForwardIn(&lg, i);
            }
            if (f.w.layers[i].attention.index != null) b.index[i] = g.escape(f.beside.index[i]);
            if (i > 0 and i + 1 < b.layers and !handsOver(f.rows.tokens.len, i)) continue;
            try f.land();
            // The tables' vectors last: the GPU would wait there for the other rank.
            var all: [7]A = undefined;
            var n: usize = 0;
            for ([_]A{ f.x.y, f.x.h, f.x.gates, b.index[i], b.row[i][0], b.row[i][1], if (i == 0) b.found else .{} }) |x| if (x.ctx != null) {
                all[n] = x;
                n += 1;
            };
            try kit.mlx_ops.asyncMany(all[0..n]);
        }
        b.x = .{ .h = g.escape(f.x.h), .gates = g.escape(f.x.gates), .y = g.escape(f.x.y), .norm = f.x.norm };
        const side = f.w.side.?;
        // This forward's; the next one's own must not find them there.
        b.picks = try g.a.dupe(?A, side.picks);
        @memset(side.picks, null);
    }

    /// Behind layer 0, goes on with the first `counts[u]` rows of each user. The rows then, whose slices are the caller's to free; null if that is all.
    fn leading(f: *Flow, counts: []const u32) !?facts.Rows {
        const g = f.g;
        const was = f.rows;
        var n: usize = 0;
        for (counts) |x| n += x;
        if (n == was.tokens.len) return null;
        const now = try was.leading(g, counts);
        errdefer now.deinit(g);
        try f.pass(.{ .h = try was.leadingOf(g, f.x.h, 0, counts), .gates = try was.leadingOf(g, f.x.gates, 0, counts), .y = try was.leadingOf(g, f.x.y, 0, counts), .norm = f.x.norm });
        f.beside.ids = try was.leadingOf(g, f.beside.ids, 0, counts);
        if (f.w.layers[0].attention.index != null) f.beside.index[0] = try was.leadingOf(g, f.beside.index[0], 0, counts);
        f.silent = try was.leadingOf(g, f.silent, 0, counts);
        if (f.found.ctx != null) f.found = try was.leadingOf(g, f.found, 1, counts);
        for (f.w.side.?.picks) |*p| if (p.*) |x| {
            p.* = g.escape(try was.leadingOf(g, x, 0, counts));
            _ = mlx.mlx_array_free(x);
        };
        // Fewer rows may leave a group open that all would have finished: its first rows are then not asked for.
        for (counts, f.c.positions[0..now.users], 0..) |x, at, u| if (!indexer.finishes(at, x)) {
            for (0..f.w.layers.len) |i| f.open[i * now.users + u] = .{};
        };
        f.rows = now;
        if (n <= 8 and f.link == .reads) f.link = .waits;
        return now;
    }

    /// Goes on behind the layers of `b`.
    fn goOn(f: *Flow, b: *const start.Begun) !void {
        @memcpy(f.beside.index[0..b.layers], b.index[0..b.layers]);
        for (f.w.side.?.picks, b.picks) |*o, p| if (p) |x| {
            if (o.*) |old| _ = mlx.mlx_array_free(old);
            o.* = f.g.escape(x);
        };
        try f.pass(b.x);
    }

    /// Writes the rows that `b`'s layers read into their caches for good: with `now`, of the layers built so far, in one hand-over, or with
    /// this forward's last row.
    fn write(f: *Flow, b: *const start.Begun, when: union(enum) { now: []const A, last }) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        f.c.g = &lg;
        var views: [start.most_layers * start.most_users]kit.abi.plugin.KvView = @splat(.{});
        defer for (&views) |*v| kit.bases.kv.release(f.c, v);
        var all: [most_first + 2 * start.most_layers * start.most_users]A = undefined;
        var n = if (when == .now) when.now.len else 0;
        const at = n;
        for (b.row[0..b.layers], 0..) |row, i| {
            f.c.layer = @intCast(i);
            for (views[i * f.rows.users ..][0..f.rows.users], f.c.caches[0..f.rows.users], f.c.positions[0..f.rows.users], 0..) |*v, cache, from, u| {
                v.* = try attn.put(f.w.cfg, &f.w.layers[i].attention, f.c, cache, from, try f.rows.of(&lg, row[0], u), try f.rows.of(&lg, row[1], u));
                all[n..][0..2].* = .{ .{ .ctx = v.k.ctx }, .{ .ctx = v.v.ctx } };
                n += 2;
            }
        }
        switch (when) {
            .now => |xs| {
                @memcpy(all[0..at], xs);
                try kit.mlx_ops.asyncMany(all[0..n]);
            },
            .last => try f.pass(.{ .h = f.x.h, .gates = f.x.gates, .y = try facts.after(&lg, f.x.y, all[0..n]), .norm = f.x.norm }),
        }
    }

    /// Sublayer `half` (0 attention, 1 feed-forward) of layer `i` reads `x`. Where a table comes within the next sublayers, as many as it has
    /// products, one of those goes beside the launch that made `x`: few cores work there, and it reads almost nothing. Not in front of the
    /// first sum: the GPU would wait there for the ranks to exchange the tables' rows.
    fn withProduct(f: *Flow, lg: *Graph, i: usize, half: usize, x: A) !A {
        if (f.rows.tokens.len != 1) return x;
        const at = 2 * i + half;
        const layers = if (f.made) |b| b.layers else f.w.layers.len;
        for (f.w.tables, 0..) |*t, k| {
            const n = t.products();
            // A step begun ahead that ends before the table would make them for nothing.
            if (n > engram.most_early or at == 0 or at >= 2 * t.at or at + n < 2 * t.at or t.at >= layers) continue;
            const j = at + n - 2 * t.at;
            const y = try t.matrix(j).times(lg, try f.tableRow(lg, t, k));
            f.made_early[j] = try f.g.keep(y);
            return facts.beside(lg, x, y);
        }
        return x;
    }

    /// What table `k`'s products read, `[rows, ..]`. One row's of all tables are made in one launch, with the first table's.
    fn tableRow(f: *Flow, lg: *Graph, t: *const engram.Table, k: usize) !A {
        const n: c_int = @intCast(k);
        if (f.ready == null and f.rows.tokens.len == 1 and f.dt == .bfloat16) if (try engram.rowsAtOnce(lg, f.w.tables, f.found)) |all| {
            f.ready = try f.g.keep(all);
        };
        if (f.ready) |all| return lg.sliceAxis(all, 0, n, n + 1);
        return engram.rowOf(lg, t, try lg.reshape(try lg.sliceAxis(f.found, 0, n, n + 1), shape(f.found)[1..]), f.dt);
    }

    fn pairMix(f: *const Flow) bool {
        const rows = f.rows.tokens.len;
        return f.rows.large or (f.rows.prompt != null and fast.hc.promptPairs(rows)) or
            (f.c.mode == .batched_rows and fast.hc.smallPairs(f.rows.users, rows));
    }

    /// The streams in front of layer `i`'s attention, with its Engram table's row where it has one.
    fn attentionState(f: *Flow, lg: *Graph, i: usize) !streams.Streams {
        const eps = streams.epsOf(f.w.cfg);
        // A table's launch waits itself for one row's sum, not for more.
        if (f.rows.tokens.len != 1) for (f.w.tables) |*t| if (t.at == i) try f.land();
        var h = f.x;
        for (f.w.tables, 0..) |*t, k| if (t.at == i) {
            const row = try f.tableRow(lg, t, k);
            h = try streams.settled(lg, try engram.settledWith(lg, t, h, row, &f.made_early, f.silent, eps, f.c.mode == .prefill), f.dt);
            for (&f.made_early) |*y| if (y.ctx != null) {
                products_early += 1;
                f.g.drop(y.*);
                y.* = .{};
            };
        };
        h.large = f.pairMix();
        return h;
    }

    /// The row layer `i`'s attention reads, with what the layer keeps of all rows in the caches.
    fn append(f: *Flow, lg: *Graph, i: usize) !struct { a: fast.hc.Entered, held: attn.Held } {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const eps = streams.epsOf(cfg);
        f.c.g = lg;
        f.c.layer = @intCast(i);
        const h = try f.attentionState(lg, i);
        var early = try attn.begin(cfg, &l.attention, lg, &f.rows, h, &l.attn_site, eps);
        var a = if (early) |*e| e.first.a else try streams.enter(lg, h, &l.attn_site, eps);
        if (f.due) |due| {
            f.due = null;
            var all: [most_first]A = undefined;
            var n: usize = 0;
            const five: [3]A = if (early) |*e| .{ e.first.coeff, e.first.q, e.first.kv } else @splat(.{});
            for ([_]A{ a.x, a.h, a.gates } ++ five) |x| if (x.ctx != null) {
                all[n] = x;
                n += 1;
            };
            if (due.late) |b| {
                try f.write(b, .{ .now = all[0..n] });
                f.c.g = lg;
                f.c.layer = @intCast(i);
            } else try kit.mlx_ops.asyncMany(all[0..n]);
        }
        // The first readers of that launch: they wait for its numbers, or for `x`.
        const read = if (early) |*e| &e.first.coeff else &a.x;
        read.* = try f.withProduct(lg, i, 0, read.*);
        const begun = if (early) |*e| e else null;
        const q = try attn.firstQuery(cfg, &l.attention, lg, &f.rows, a.x, begun);
        const long = try attn.Long.of(cfg, &l.attention, lg, &f.rows, a.x);
        var abreast = try attn.Abreast.of(cfg, &l.attention, lg, &f.rows, a.x);
        var absorbed: ?A = null;
        if (l.attention.index) |*index| {
            var raw = if (abreast) |*s| s.raw else try index.key.times(lg, a.x);
            if (long) |*s| raw = try facts.after(lg, raw, &s.raw);
            if (q) |x| absorbed = try attn.absorbed(&l.attention, lg, &f.rows, x, raw);
            var row = try indexer.indexRows(cfg, index, f.c, &f.rows, f.open[i * f.rows.users ..][0..f.rows.users], raw, absorbed, if (abreast) |*s| s.besideRows() else &.{});
            if (long) |*s| row = try facts.after(lg, row, &.{ s.low, s.own });
            f.beside.index[i] = try f.g.keep(row);
        }
        var held = try attn.append(cfg, &l.attention, f.c, &f.rows, &f.beside, a.x, begun, q, if (long) |*s| s else null, if (abreast) |*s| s else null);
        held.absorbed = absorbed;
        if (f.made) |b| for (&b.row[i], held.row) |*o, x| {
            o.* = lg.escape(x);
        };
        return .{ .a = a, .held = held };
    }

    /// Layer `i`'s attention; `f.x` is then what its feed-forward part begins with. `tail`: for the last row alone.
    fn attentionIn(f: *Flow, lg: *Graph, i: usize, tail: bool) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const in = try f.append(lg, i);
        defer in.held.deinit();
        var a = in.a;
        if (!tail) forms.ran(.layers, f.rows.tokens.len);
        if (tail) {
            f.rows = try f.rows.last(f.g);
            a = .{ .x = try facts.lastOf(lg, a.x), .h = try facts.lastOf(lg, a.h), .gates = try facts.lastOf(lg, a.gates) };
        }
        var picked: ?A = null;
        // Use the start of the entire pass for both halves. A tail reads only the last token.
        const share = !tail and if (f.link == .hops) f.r.positions[0] >= halves.index_from else f.c.tp.active() and indexer.sharesRound(&f.rows);
        const read = try f.sum(lg, try attn.attention(cfg, &l.attention, lg, &f.rows, &in.held, a.x, &picked, share), a.made(), switch (l.mlp) {
            .dense => null,
            .experts => |*e| e.next(lg, a.x, &f.rows),
        });
        if (f.w.side) |side| if (picked) |p| if (std.mem.indexOfScalar(u32, side.layers, f.c.layer)) |k| {
            const to = side.picks;
            if (to[k]) |old| _ = mlx.mlx_array_free(old);
            to[k] = lg.escape(p);
        };
        try f.pass(.{ .h = a.h, .gates = a.gates, .y = read, .norm = l.attn_out, .waits = f.waits(), .own = a.own });
    }

    fn feedForwardIn(f: *Flow, lg: *Graph, i: usize) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const eps = streams.epsOf(cfg);
        f.x.large = f.pairMix();
        var m = try streams.enter(lg, f.x, &l.mlp_site, eps);
        m.x = try f.withProduct(lg, i, 1, m.x);
        const next = if (i + 1 == f.w.layers.len) null else f.w.layers[i + 1].attention.next(f.rows.tokens.len);
        const y = switch (l.mlp) {
            .dense => |*d| try f.sum(lg, try ff.dense(lg, d, m.x), m.made(), next),
            .experts => |*e| if (f.wholeOf(i)) |whole| both: {
                const own = try ff.latent(lg, cfg, e, whole, m.x, &f.rows);
                break :both try f.latentSum(lg, whole, own.part, own.inner, m.made(), next);
            } else try f.sum(lg, try ff.experts(lg, cfg, e, m.x, &f.rows), m.made(), next),
        };
        const captured = std.mem.indexOfScalar(u32, f.r.capture_layers, @intCast(i)) != null;
        try f.pass(.{ .h = m.h, .gates = m.gates, .y = y, .norm = l.mlp_out, .waits = f.waits(), .own = m.own and !captured });
        if (captured) {
            try f.r.capture(f.g, @intCast(i), try lg.reshape(try streams.settle(lg, f.x, streams.epsOf(cfg)), &.{ f.r.slots, f.r.rows, @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) }));
        }
    }

    fn attention(f: *Flow, i: usize, tail: bool) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        try f.attentionIn(&lg, i, tail);
    }

    fn feedForward(f: *Flow, i: usize) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        try f.feedForwardIn(&lg, i);
    }

    /// Two attention sums followed by two feed-forward sums. Keep this order even
    /// when a local fast path declines. cutOf excluded captures and mixed requests.
    fn feedTogether(a: *Flow, b: *Flow, i: usize) !void {
        const layer = &a.w.layers[i];
        const experts = switch (layer.mlp) {
            .dense => {
                try a.feedForward(i);
                return b.feedForward(i);
            },
            .experts => |*e| e,
        };
        var g = a.g.scope();
        defer g.deinit();
        const cfg = a.w.cfg;
        const eps = streams.epsOf(cfg);
        const first = try streams.enter(&g, a.x, &layer.mlp_site, eps);
        const second = try streams.enter(&g, b.x, &layer.mlp_site, eps);
        const own = try read_trial.products(&g, cfg, experts, first.x, second.x) orelse [2]A{
            try ff.experts(&g, cfg, experts, first.x, &a.rows),
            try ff.experts(&g, cfg, experts, second.x, &b.rows),
        };
        for ([_]*Flow{ a, b }, [_]fast.hc.Entered{ first, second }, own) |flow, m, part| {
            const y = try flow.sum(&g, part, m.h, null);
            try flow.pass(.{ .h = m.h, .gates = m.gates, .y = y, .norm = layer.mlp_out, .own = m.own });
        }
    }

    /// Layer `i` as far as its caches. The rows go no further.
    fn cachesOnly(f: *Flow, i: usize) !void {
        var lg = f.g.scope();
        defer lg.deinit();
        const in = try f.append(&lg, i);
        in.held.deinit();
    }

    /// `x` becomes the rows' state, and nothing holds the state before.
    fn pass(f: *Flow, x: streams.Streams) !void {
        const old = f.x;
        f.x = .{ .h = try f.g.keep(x.h), .gates = try f.g.keep(x.gates), .y = try f.g.keep(x.y), .norm = x.norm, .waits = x.waits, .own = x.own };
        for ([_]A{ old.h, old.gates, old.y }) |o| f.g.drop(o);
    }

    /// Whether the launch that reads the next sum waits for it itself: then nothing may stand between the two.
    fn waits(f: *const Flow) bool {
        return f.c.tp.active() and (f.rows.tokens.len == 1 or forms.few(f.rows.tokens.len)) and f.link == .waits and f.dt == .bfloat16 and fast.waits.on();
    }

    /// Makes `x.y` an array of the GPU's, if it is a sum that its reader was to wait for: MLX waits for it.
    fn land(f: *Flow) !void {
        if (!f.x.waits) return;
        const y = try facts.landed(f.g, f.x.y, f.x.h, f.x.h);
        f.g.drop(f.x.y);
        f.x.y = y;
        f.x.waits = false;
        fast.waits.used.handed += 1;
    }

    /// The ranks' sum of `part`, for the GPU, which makes `own`. `next` are the matrices it needs behind the sum.
    fn sum(f: *const Flow, g: *Graph, part: A, own: A, next: ?[3]A) !A {
        if (!f.c.tp.active()) return part;
        const full = try f.c.tp.allSum(g, part);
        if (f.link == .hops) return facts.hop(g, full);
        if (f.waits()) {
            fast.waits.used.sums += 1;
            return full;
        }
        return facts.landed(g, full, own, try f.readAhead(g, part, next) orelse own);
    }

    /// Reads `next` while the sum of `part` is on the link, if this pass does that.
    fn readAhead(f: *const Flow, g: *Graph, part: A, next: ?[3]A) !?A {
        return if (f.link == .reads) if (next) |n| fast.ahead.read(g, &n, part) else null else null;
    }

    /// What expert layer `i` has for a pass whose ranks add the latent rows. Null: they add the finished ones.
    fn wholeOf(f: *const Flow, i: usize) ?*const latent_sum.Whole {
        if (f.w.wholes.len == 0 or f.rows.tokens.len < latent_sum.least or f.link == .hops) return null;
        return if (f.w.wholes[i]) |*whole| whole else null;
    }

    /// The finished rows from the ranks' sum of the latent `part`. The shared expert's own come from its `inner` numbers while that sum is on the link.
    fn latentSum(f: *const Flow, g: *Graph, whole: *const latent_sum.Whole, part: A, inner: A, own: A, next: ?[3]A) !A {
        const beside = try whole.down.times(g, inner);
        const full = try f.c.tp.allSum(g, part);
        const first = if (try f.readAhead(g, part, next)) |read| try facts.after(g, beside, &.{read}) else beside;
        latent_sum.ran += 1;
        return g.add(try whole.up.times(g, try facts.landed(g, full, own, first)), beside);
    }
};

const Head = struct {
    pub const Weights = weights.Matrix;
    /// In F32, as the model has it: BF16 logits tie.
    pub fn forward(w: *const Weights, c: *Ctx, x: A) !A {
        const sh = shape(x);
        const own = try w.logits(c.g, try c.g.reshape(x, &.{ -1, sh[2] }));
        return weights.gathered(c.g, c.tp, try c.g.reshape(own, &.{ sh[0], sh[1], -1 }), 2);
    }
};

/// The target's weights; the slices are `a`'s.
pub fn load(a: std.mem.Allocator, r: *const weights.Reader, silent: [3]u32) !Trunk.Weights {
    const cfg = r.cfg;
    const at = "model.layers.{d}.";
    const layers = try a.alloc(Layer, cfg.num_hidden_layers);
    for (layers, 0..) |*l, i| {
        const dense = cfg.mlp_layer_types[i] == .dense;
        l.* = .{
            .attn_site = try streams.read(r, at ++ "hc_attn_layer.hc_pre.hc_", at ++ "input_layernorm.weight", .{i}),
            .attention = try .read(r, i),
            .attn_out = try r.get(at ++ "self_attn.post_proj_norm.weight", .{i}),
            .mlp_site = try streams.read(r, at ++ "hc_mlp_layer.hc_pre.hc_", at ++ "post_attention_layernorm.weight", .{i}),
            .mlp = if (dense) .{ .dense = try .read(r, i) } else .{ .experts = try .read(r, i) },
            .mlp_out = if (dense) try r.get(at ++ "mlp.post_fc2_norm.weight", .{i}) else try r.get(at ++ "mlp.combine_output_norm.weight", .{i}),
        };
    }
    const tables = try a.alloc(engram.Table, cfg.engram_layer_ids.len);
    for (tables, cfg.engram_layer_ids) |*t, id| t.* = try .read(a, r, id);
    return .{
        .cfg = cfg,
        .silent = silent,
        .lossless = r.lossless,
        .turns = try facts.turns(r.g, cfg),
        .embed = try r.get("model.embed_tokens.weight", .{}),
        .layers = layers,
        .tables = tables,
        .head_site = try streams.read(r, "model.hc_head.hc_head_", "model.norm.weight", .{}),
        .head = try r.matrix("lm_head", .{}),
    };
}
