//! A DFlash 2 drafter on one rank: a few layers that guess a block of tokens at once. The block is the committed token
//! and a blank for each guess; every row of it reads the others, and what the trunk had to say about the tokens before
//! it. That is the trunk's rows after a few of its last visits, side by side, projected to one row; each layer keeps its
//! keys and values of those rows in a cache entry of its own, which grows with the trunk's, a row a token, so the host
//! cuts, keeps and restores them like the others. The embedding table and the head are the trunk's.
//!
//! The head gives a few likely ids for each guess. A small table then weighs how well each follows the guess before it.
//!
//! Written from the published code of the drafter's own project (z-lab/dflash, MIT) in vllm-project/speculators
//! (Apache-2.0), which the tests compare it with (`tools/make_tiny.py`).
//!
//! Every rank runs it whole: at 4 bits it is a gigabyte, and sharing it would cost two exchanges a layer.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const Graph = kit.mlx_ops.Graph;
const fwd = @import("forward.zig");
const load = @import("load.zig");
const config = @import("../config.zig");

const Array = mlx.mlx_array;
const Model = fwd.Model;
const Step = fwd.Step;
const Block = config.Block;

/// Rows of a prompt whose input is joined at once: joined, a row is `tap_count` rows of the trunk.
const joined_rows = 512;

/// A drawn guess comes from the drafter's law at this share of the request's temperature. For a request at temperature 1,
/// GLM-5.4's own law over 11 recorded answers keeps 4.30 tokens a block on average of guesses drawn at 0.6 or 0.8, 4.26
/// at 1 and 4.18 of the likeliest ones.
const cooler: f32 = 0.7;

fn dim(x: Array, axis: usize) c_int {
    return mlx.getShape(x)[axis];
}

/// The trunk's rows for `ids`, with their keys and values added to the drafter's entries. A round's rows that are not
/// kept go with the trunk's own. A new reference.
pub fn trunk(m: *const Model, st: Step, ids: Array) !Array {
    const b = &m.c.block.?;
    var taps: fwd.Taps = .{ .want = b.taps[0..b.tap_count] };
    defer taps.deinit();
    const h = try fwd.hidden(m, st, ids, &taps);
    defer _ = mlx.mlx_array_free(h);
    var g = Graph.init(std.heap.c_allocator, m.s);
    defer g.deinit();
    var kept: [2 * Block.max_layers]Array = undefined;
    return fwd.after(h, try add(&g, m, &st, taps.got[0..taps.len], &kept));
}

/// Adds the keys and values of the trunk's rows `taps` to the drafter's entries. Returns what those hold then.
pub fn add(g: *Graph, m: *const Model, st: *const Step, taps: []const Array, held: *[2 * Block.max_layers]Array) ![]Array {
    const b = &m.c.block.?;
    const x = try context(g, m, taps);
    const flat = [_]c_int{ 1, 1, dim(x, 1), @intCast(b.rowWidth()) };
    for (m.w.block.layers[0..b.layers], 0..) |*l, i| {
        var rows = try keysOf(g, b, l, x, st.at);
        for (&rows) |*y| y.* = try g.reshape(try g.transpose(y.*, &.{ 0, 2, 1, 3 }), &flat);
        held[2 * i], held[2 * i + 1] = try fwd.file(g, st, m.c.blockEntry(i), b.window, rows[0], rows[1]);
    }
    return held[0 .. 2 * b.layers];
}

/// The drafter's input `[1, rows, hidden]` for the trunk's rows `taps`.
fn context(g: *Graph, m: *const Model, taps: []const Array) !Array {
    const w = &m.w.block;
    const n = dim(taps[0], 1);
    var done: std.ArrayList(Array) = .empty;
    defer done.deinit(g.a);
    var at: c_int = 0;
    while (at < n) : (at += joined_rows) {
        var parts: [Block.max_taps]Array = undefined;
        for (taps, parts[0..taps.len]) |x, *y| y.* = try g.sliceAxis(x, 1, at, @min(n, at + joined_rows));
        try done.append(g.a, try w.context.forward(g, try g.concat(parts[0..taps.len], 2)));
    }
    return g.rmsNorm(if (done.items.len == 1) done.items[0] else try g.concat(done.items, 1), w.context_norm, m.c.block.?.eps);
}

/// `x` `[1, rows, heads * head]` as `[1, heads, rows, head]`.
fn split(g: *Graph, b: *const Block, x: Array) !Array {
    return g.transpose(try g.reshape(x, &.{ 1, dim(x, 1), -1, @intCast(b.head) }), &.{ 0, 2, 1, 3 });
}

fn rope(g: *Graph, b: *const Block, x: Array, at: u32) !Array {
    return g.rope(x, @intCast(b.head), b.theta, @intCast(at));
}

/// The keys and values `[1, kv_heads, rows, head]` of `x` `[1, rows, hidden]`, whose first row is token `at`.
fn keysOf(g: *Graph, b: *const Block, l: *const load.BlockLayer, x: Array, at: u32) ![2]Array {
    const k = try g.rmsNorm(try split(g, b, try l.k.forward(g, x)), l.k_norm, b.eps);
    return .{ try rope(g, b, k, at), try split(g, b, try l.v.forward(g, x)) };
}

/// A convolution's kernels for the rows it was opened on: `[1, rows, 2, 2, groups]`.
fn own(g: *Graph, b: *const Block, c: *const load.Conv, x: Array) !Array {
    return g.reshape(try c.own.forward(g, x), &.{ 1, dim(x, 1), 2, 2, @divExact(dim(x, 2), @as(c_int, @intCast(b.group))) });
}

/// Each row of `x` `[1, rows, hidden]` and the one before it, weighed by the kernels of `side`: 0 before the sublayer, 1
/// after it. The block's first row has none before it.
fn conv(g: *Graph, b: *const Block, c: *const load.Conv, kernels: Array, side: c_int, x: Array) !Array {
    const n = dim(x, 1);
    const groups = dim(kernels, 4);
    const each: c_int = @intCast(b.group);
    const rows = try g.reshape(x, &.{ 1, n, groups, each });
    const before = try g.padAxis(try g.sliceAxis(rows, 1, 0, n - 1), 1, 1, 0);
    const base = try g.reshape(try g.sliceAxis(c.base, 0, side, side + 1), &.{ 2, groups, each });
    const mine = try g.sliceAxis(kernels, 2, side, side + 1);
    var y: [2]Array = undefined;
    for ([_]Array{ rows, before }, &y, 0..) |r, *o, i| {
        const t: c_int = @intCast(i);
        const more = try g.reshape(try g.sliceAxis(mine, 3, t, t + 1), &.{ 1, n, groups, 1 });
        o.* = try g.mul(r, try g.add(try g.sliceAxis(base, 0, t, t + 1), more));
    }
    return g.reshape(try g.add(y[0], y[1]), &.{ 1, n, -1 });
}

/// The drafter's normed output for each guess after `token`, `[1, rows - 1, hidden]`. `token` is at `st.at`, not in the
/// cache yet.
pub fn guess(g: *Graph, m: *const Model, st: *const Step, token: u32) !Array {
    const b = &m.c.block.?;
    const w = &m.w.block;
    const n: c_int = @intCast(b.rows);
    var ids: [1 + config.max_drafts]u32 = @splat(b.blank);
    ids[0] = token;
    var x = try fwd.embedded(g, &m.w.embed, try g.fromSlice(u32, ids[0..b.rows], &.{ 1, n }));
    var mask: ?Array = null;
    for (w.layers[0..b.layers], 0..) |*l, i| {
        const all: [2]Array = try fwd.stored(g, st, m.c.blockEntry(i));
        const held = dim(all[0], 0);
        const reads = @min(held, @as(c_int, @intCast(b.window)) - 1);
        // The later rows of the block no longer read the oldest tokens the first one does.
        if (i == 0 and reads + n > @as(c_int, @intCast(b.window))) mask = try windowOf(g, b, reads);

        var h = try g.rmsNorm(x, l.norm, b.eps);
        const around = try own(g, b, &l.conv, h);
        h = try conv(g, b, &l.conv, around, 0, h);
        const q = try rope(g, b, try g.rmsNorm(try split(g, b, try l.q.forward(g, h)), l.q_norm, b.eps), st.at);
        var kv = try keysOf(g, b, l, h, st.at);
        for (&kv, all) |*y, rows| {
            const old = try split(g, b, try g.expandDims(try g.sliceAxis(rows, 0, held - reads, held), 0));
            y.* = try g.concat(&.{ old, y.* }, 2);
        }
        const seen = try g.sdpa(q, kv[0], kv[1], 1 / @sqrt(@as(f32, @floatFromInt(b.head))), if (mask) |a| .{ .array = a } else .none);
        const y = try l.o.forward(g, try g.reshape(try g.transpose(seen, &.{ 0, 2, 1, 3 }), &.{ 1, n, -1 }));
        x = try g.add(x, try conv(g, b, &l.conv, around, 1, y));

        h = try g.rmsNorm(x, l.mlp_norm, b.eps);
        const about = try own(g, b, &l.mlp_conv, h);
        h = try fwd.swiglu(g, &l.mlp, try conv(g, b, &l.mlp_conv, about, 0, h));
        x = try g.add(x, try conv(g, b, &l.mlp_conv, about, 1, h));
    }
    return g.rmsNorm(try g.sliceAxis(x, 1, 1, n), w.norm, b.eps);
}

/// Which of the `reads` tokens before the block each of its rows reads, and that it reads the whole block.
fn windowOf(g: *Graph, b: *const Block, reads: c_int) !Array {
    const n: c_int = @intCast(b.rows);
    const row = try g.expandDims(try g.arange(0, @floatFromInt(n), 1, .int32), 1);
    const token = try g.expandDims(try g.arange(@floatFromInt(-reads), @floatFromInt(n), 1, .int32), 0);
    return g.less(try g.sub(row, token), try g.adopt(mlx.mlx_array_new_int(@intCast(b.window))));
}

pub const Choice = struct {
    /// F32, the same on every rank: the ids, how sure the drafter is of each before it is drawn, then the `extra` numbers.
    told: Array,
    /// The ids weighed for each guess and the share each had, `[guesses, top]`.
    ids: Array,
    shares: Array,

    /// The law `[n, vocab]` of the first `n` guesses.
    pub fn law(y: *const Choice, g: *Graph, n: c_int, vocab: u32) !Array {
        const none = try g.zeros(&.{ n, @intCast(vocab) }, .float32);
        return g.call(mlx.mlx_put_along_axis, .{ none, try g.sliceAxis(y.ids, 0, 0, n), try g.sliceAxis(y.shares, 0, 0, n), -1 });
    }
};

/// The ids the head finds likeliest for each guess, of those the request may say, and their logits: `[guesses, top]`
/// each. A rank picks from the ids it holds, so only a few numbers cross the wire for each guess, not the vocabulary's.
pub fn likely(g: *Graph, m: *const Model, h: Array, suppressed: ?Array) ![2]Array {
    const top: c_int = @intCast(m.c.block.?.top);
    var mine = try m.w.head.forward(g, try g.reshape(h, &.{ -1, dim(h, 2) }));
    const n = dim(mine, 0);
    const held = dim(mine, 1);
    const first = @as(c_int, @intCast(m.shard.rank)) * held;
    if (suppressed) |x| {
        const part = try g.sliceAxis(try g.reshape(x, &.{ 1, -1 }), 1, first, first + held);
        mine = try g.where(part, try g.scalarLike(mine, -std.math.inf(f32)), mine);
    }
    const ids = try fwd.best(g, mine, top);
    const said = try g.astype(try g.takeAlong(mine, ids, -1), .float32);
    if (m.dist == null) return .{ ids, said };
    // F32 holds every id exactly.
    const named = try g.add(try g.astype(ids, .float32), try g.scalar(@floatFromInt(first), .float32));
    const both = try g.contiguous(try g.transpose(try g.concat(&.{ named, said }, 0), &.{ 1, 0 }));
    const all = try g.contiguous(try g.transpose(try m.collective(g, both, .gather), &.{ 1, 0 }));
    const theirs = try g.sliceAxis(all, 0, n, 2 * n);
    const place = try fwd.best(g, theirs, top);
    return .{ try g.astype(try g.takeAlong(try g.sliceAxis(all, 0, 0, n), place, -1), .int32), try g.takeAlong(theirs, place, -1) };
}

/// One id for each guess, of the `likely` ones for the drafter's output `h` `[1, guesses, hidden]`: the likeliest after
/// the one before it, or with a `temperature` one drawn. The first follows `token`. `extra` numbers go along with what
/// is told: the first rank's reach the others.
pub fn choose(g: *Graph, m: *const Model, h: Array, from: [2]Array, token: u32, temperature: f32, seed: u64, extra: []const f32) !Choice {
    const w = &m.w.block;
    const ids, const alone = from;
    const n = dim(ids, 0);
    const top = dim(ids, 1);
    const rows = try g.astype(try g.reshape(try w.row.forward(g, h), &.{ n, -1 }), .float32);
    const after = try g.astype(try g.take(w.after, ids, 0), .float32);
    var last = try g.fromSlice(u32, &.{token}, &.{1});
    var told: [2 * config.max_drafts + 1]Array = undefined;
    var shares: [config.max_drafts]Array = undefined;
    for (0..@intCast(n)) |i| {
        const at: c_int = @intCast(i);
        const before = try g.mul(try g.astype(try g.take(w.before, last, 0), .float32), try g.sliceAxis(rows, 0, at, at + 1));
        const follows = try g.matmul(before, try g.transpose(try g.reshape(try g.sliceAxis(after, 0, at, at + 1), &.{ top, -1 }), &.{ 1, 0 }));
        var score = try g.add(try g.sliceAxis(alone, 0, at, at + 1), follows);
        // How sure it is: the chance that two draws at the request's own temperature agree. On recorded answers that was
        // close to how often GLM kept the guess, drawn or not; the largest share promised twice as much.
        if (temperature > 0) score = try g.mulScalar(score, 1 / temperature);
        const plain = try g.softmax(score, -1, true);
        told[@as(usize, @intCast(n)) + i] = try g.sum(try g.mul(plain, plain), -1, false);
        if (temperature > 0) score = try g.mulScalar(score, 1 / cooler);
        shares[i] = try g.softmax(score, -1, true);
        const place = if (temperature > 0) y: {
            var key = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(key);
            try mlx.check(mlx.mlx_random_key(&key, seed +% i));
            break :y try g.call(mlx.mlx_random_categorical, .{ score, -1, key });
        } else try g.argmax(score, -1, false);
        last = try g.reshape(try g.takeAlong(try g.sliceAxis(ids, 0, at, at + 1), try g.reshape(place, &.{ 1, 1 }), -1), &.{1});
        told[i] = try g.astype(last, .float32);
    }
    // The ranks reach the same numbers by the same steps. The first one's count all the same: a round in which they
    // chose differently would never end. Each still computes its own, whose head's rows the other waits for.
    var parts: usize = @intCast(2 * n);
    if (extra.len > 0) {
        told[parts] = try g.fromSlice(f32, extra, &.{@intCast(extra.len)});
        parts += 1;
    }
    const mine = try g.concat(told[0..parts], 0);
    const said = if (m.dist == null) mine else try m.collective(g, try g.mulScalar(mine, if (m.shard.rank == 0) 1 else 0), .sum);
    return .{ .told = said, .ids = ids, .shares = try g.concat(shares[0..@intCast(n)], 0) };
}
