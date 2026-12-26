//! Hy4.1-flash's text forward. A rank of a pair holds half the heads, inner widths, table rows and vocabulary (`config.cutOf`). The ranks meet
//! in one exchange of Engram rows, two sums a layer, each needing the one before it, and a gather of the logits. Between those both have the
//! same streams, so they choose the same tokens and experts.

const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const facts = @import("rows.zig");
const streams = @import("streams.zig");
const attn = @import("attention.zig");
const indexer = @import("indexer.zig");
const ff = @import("experts.zig");
const engram = @import("engram.zig");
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
        turns: A,
        embed: A,
        layers: []const Layer,
        tables: []const engram.Table,
        head_site: streams.Site,
        head: weights.Matrix,
        /// What a forward and the drafter tell each other, if there is one.
        side: ?*drafter.Side = null,
    };

    pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: A, r: run.Run) !run.Out {
        const cfg = w.cfg;
        const eps = streams.epsOf(cfg);
        var c = r.ctx(g, shared);
        const counts = if (w.side) |side| side.counts else &.{};
        const rows: facts.Rows = try .init(g, w.turns, &c, counts);
        defer rows.deinit(g);
        // A draft round is a step however many rows it reads.
        const prompt = counts.len == 0 and rows.tokens.len > fast.experts.decode_rows;
        // The ranks' sum of up to 8 rows is over before a layer's matrices are read, so the reading would hold the step up.
        const reads = rows.tokens.len > 8 and !prompt;
        const n: c_int = @intCast(rows.tokens.len);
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
        const open = try indexer.openRows(cfg, &c, &rows);
        defer g.a.free(open);
        if (submits) try handOver(g, open);
        const found: A = if (w.tables.len > 0) try engram.lookup(g, cfg, &c, w.tables, every, taken) else .{};
        // Nothing before the first table reads its vectors, and the ranks must exchange them ahead of the first sum.
        if (c.tp.active() and w.tables.len > 0) row = try facts.after(g, row, &.{found});
        const all: Input = .{ .flat = flat, .row = row, .found = found, .dt = dt };
        const last_row = r.logits == .last_row and !r.want_hidden and r.slots == 1;
        var x: streams.Streams = undefined;
        if (cutOf(&r, &c, counts.len > 0)) |cut| {
            const second = [_]u32{c.positions[0] + @as(u32, @intCast(cut))};
            var ctx_a = c;
            var ctx_b = c;
            ctx_a.rows = cut;
            ctx_b.rows = n - cut;
            ctx_b.positions = &second;
            const rows_a: facts.Rows = try .init(g, w.turns, &ctx_a, &.{});
            defer rows_a.deinit(g);
            const rows_b: facts.Rows = try .init(g, w.turns, &ctx_b, &.{});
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
                // Of the last layer the second half reads only what the first one caches.
                if (last) try a.cachesOnly(i) else try a.attention(i, false);
                if (i > 0) {
                    try b.feedForward(i - 1);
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
            var sent: Sent = .{};
            for (0..w.layers.len) |i| {
                {
                    var lg = g.scope();
                    defer lg.deinit();
                    // Nothing after the last caches reads the other rows.
                    try f.attentionIn(&lg, i, i + 1 == w.layers.len and last_row and std.mem.indexOfScalar(u32, r.capture_layers, @intCast(i)) == null);
                    try f.feedForwardIn(&lg, i);
                }
                if (!submits) continue;
                // The GPU begins with this layer while the next is built. Not before the layer's scope ends: what that holds MLX can neither free
                // nor write over.
                try kit.mlx_ops.asyncMany(&.{f.x.y});
                if (prompt) try sent.wait(g, i, f.x.y);
            }
            x = f.x;
        }
        c.g = g;
        const last = try streams.enter(g, x, &w.head_site, eps);
        if (w.side) |side| side.hidden = g.escape(last.x);
        return r.finish(g, &c, try g.reshape(last.x, &.{ if (counts.len > 0) 1 else r.slots, -1, @intCast(cfg.hidden_size) }), Head, &w.head);
    }
};

/// From how many rows on a pair reads one user's prompt pass in two halves, the second one layer part behind the first, and the experts' tile
/// a cut keeps whole. The words are those of two passes. A narrower pass loses more by reading its experts twice than it waits for the link:
/// on two M5 Ultra halves cost 10 ms at 1,200 rows and saved 23 at 2,000 and 63 at 3,500; between the first two the line crosses at 1,450.
pub var halves: struct { from: c_int = 1536, tile: c_int = 64 } = .{};

/// Where a prompt pass is cut in two, or null: at the end of a token group and of a tile, counted from the group its rows begin in.
fn cutOf(r: *const run.Run, c: *const Ctx, uneven: bool) ?c_int {
    if (!c.tp.active() or r.slots != 1 or uneven or !submits or r.rows < halves.from) return null;
    if (r.logits == .all_rows or r.want_hidden or r.capture_layers.len > 0) return null;
    const tile = halves.tile;
    const before: c_int = @intCast(c.positions[0] % config.pool);
    const cut = @divFloor(@divFloor(r.rows, 2) + tile - 1, tile) * tile - before;
    return if (cut > 0 and cut < r.rows) cut else null;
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

/// Rows on their way through the layers.
const Flow = struct {
    g: *Graph,
    w: *const Trunk.Weights,
    r: *const run.Run,
    c: *Ctx,
    rows: facts.Rows,
    open: []const A,
    beside: attn.Beside,
    found: A,
    silent: A,
    dt: kit.mlx_ops.Dtype,
    /// What becomes of the GPU's time while a sum is on the link: it waits, it reads what it needs next, or it has other rows' work.
    link: enum { waits, reads, hops },
    x: streams.Streams,

    fn init(g: *Graph, w: *const Trunk.Weights, r: *const run.Run, c: *Ctx, rows: facts.Rows, open: []const A, in: Input, link: @FieldType(Flow, "link")) !Flow {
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

    /// The row layer `i`'s attention reads, with what the layer keeps of all rows in the caches.
    fn append(f: *Flow, lg: *Graph, i: usize) !struct { a: fast.hc.Entered, held: attn.Held } {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const eps = streams.epsOf(cfg);
        f.c.g = lg;
        f.c.layer = @intCast(i);
        var h = f.x;
        for (f.w.tables, 0..) |*t, k| if (t.at == i) {
            const e = try lg.reshape(try lg.sliceAxis(f.found, 0, @intCast(k), @intCast(k + 1)), shape(f.found)[1..]);
            h = try streams.settled(lg, try engram.addedTo(lg, t, try streams.settle(lg, h, eps), e, f.silent, f.dt), f.dt);
        };
        const a = try streams.enter(lg, h, &l.attn_site, eps);
        if (l.attention.index) |*index| f.beside.index[i] = try f.g.keep(try indexer.indexRows(cfg, index, f.c, &f.rows, f.open[i * f.rows.users ..][0..f.rows.users], a.x));
        return .{ .a = a, .held = try attn.append(cfg, &l.attention, f.c, &f.rows, &f.beside, a.x) };
    }

    /// Layer `i`'s attention; `f.x` is then what its feed-forward part begins with. `tail`: for the last row alone.
    fn attentionIn(f: *Flow, lg: *Graph, i: usize, tail: bool) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const in = try f.append(lg, i);
        defer in.held.deinit();
        var a = in.a;
        if (tail) {
            f.rows = try f.rows.last(f.g);
            a = .{ .x = try facts.lastOf(lg, a.x), .h = try facts.lastOf(lg, a.h), .gates = try facts.lastOf(lg, a.gates) };
        }
        var picked: ?A = null;
        const read = try f.sum(lg, try attn.attention(cfg, &l.attention, lg, &f.rows, &in.held, a.x, &picked), a.h, switch (l.mlp) {
            .dense => null,
            .experts => |*e| e.next(),
        });
        if (f.w.side) |side| if (picked) |p| if (std.mem.indexOfScalar(u32, side.layers, f.c.layer)) |k| {
            if (side.picks[k]) |old| _ = mlx.mlx_array_free(old);
            side.picks[k] = lg.escape(p);
        };
        try f.pass(.{ .h = a.h, .gates = a.gates, .y = read, .norm = l.attn_out });
    }

    fn feedForwardIn(f: *Flow, lg: *Graph, i: usize) !void {
        const cfg = f.w.cfg;
        const l = &f.w.layers[i];
        const eps = streams.epsOf(cfg);
        const m = try streams.enter(lg, f.x, &l.mlp_site, eps);
        const own = switch (l.mlp) {
            .dense => |*d| try ff.dense(lg, d, m.x),
            .experts => |*e| try ff.experts(lg, cfg, e, m.x, f.rows.users == f.rows.tokens.len),
        };
        const y = try f.sum(lg, own, m.h, if (i + 1 == f.w.layers.len) null else f.w.layers[i + 1].attention.next());
        try f.pass(.{ .h = m.h, .gates = m.gates, .y = y, .norm = l.mlp_out });
        if (std.mem.indexOfScalar(u32, f.r.capture_layers, @intCast(i)) != null) {
            try f.r.capture(f.g, @intCast(i), try lg.reshape(try streams.settle(lg, f.x, eps), &.{ f.r.slots, f.r.rows, @intCast(cfg.hc_mult), @intCast(cfg.hidden_size) }));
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
        f.x = .{ .h = try f.g.keep(x.h), .gates = try f.g.keep(x.gates), .y = try f.g.keep(x.y), .norm = x.norm };
        for ([_]A{ old.h, old.gates, old.y }) |o| f.g.drop(o);
    }

    /// The ranks' sum of `part`, for the GPU, which makes `own`. `next` are the matrices it needs behind the sum.
    fn sum(f: *const Flow, g: *Graph, part: A, own: A, next: ?[3]A) !A {
        if (!f.c.tp.active()) return part;
        const full = try f.c.tp.allSum(g, part);
        if (f.link == .hops) return facts.hop(g, full);
        const read = if (f.link == .reads) if (next) |n| try fast.ahead.read(g, &n, part) else null else null;
        return facts.landed(g, full, own, read orelse own);
    }
};

/// Gives the GPU those of `xs` that are there.
fn handOver(g: *Graph, xs: []const A) !void {
    const there = try g.a.alloc(A, xs.len);
    defer g.a.free(there);
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null) {
        there[n] = x;
        n += 1;
    };
    if (n > 0) try kit.mlx_ops.asyncMany(there[0..n]);
}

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
        .turns = try facts.turns(r.g, cfg),
        .embed = try r.get("model.embed_tokens.weight", .{}),
        .layers = layers,
        .tables = tables,
        .head_site = try streams.read(r, "model.hc_head.hc_head_", "model.norm.weight", .{}),
        .head = try r.matrix("lm_head", .{}),
    };
}
