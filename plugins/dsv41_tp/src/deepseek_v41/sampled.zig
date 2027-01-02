//! A sampled request's round, whole, on the tensor pair. Every verify row draws one word from its
//! filtered law. A point-mass draft stays if it matches its row's word. For proposals sampled from q, drawn.zig
//! uses the same target masses for p/q acceptance, replaces the first refusal and keeps the ordinary bonus.
//!
//! No full row crosses the link and nothing is sorted. Each rank draws `tries` words from its half of the vocabulary by
//! mass and sends them with the half's mass; the masses choose the half. A word outside the request's top-p, top-k or
//! min-p is refused by the mass or the count of the words ranked above it, which takes a second exchange. The first word
//! that stays is the row's. A row with none, one in 160,000 at top-p 0.95, is drawn on the CPU from the whole row.

const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const dsv41 = @import("deepseek_v41.zig");
const dspark = @import("dspark.zig");

const A = mlx.mlx_array;
const Scope = dsv41.Scope;
const none: A = .{ .ctx = null };
const inf = std.math.inf(f32);

pub const tries = 4;
/// Also emitted by draw_settle.metal. Only -1 requests a host draw.
pub const invalid = -2;
/// Columns a block. A draw finds its block by the blocks' masses and its column inside it.
const block_cols = 256;

fn ci(x: usize) c_int {
    return @intCast(x);
}

/// How one request draws, as the host's filter reads it (`filterTopKTopP`, then `applyMinP`). Temperature 0: the argmax.
pub const Law = struct {
    temperature: f32 = 0,
    top_p: f32 = 1,
    top_k: u32 = 0,
    min_p: f32 = 0,
    seed: u64 = 0,

    pub fn filtered(l: Law) bool {
        return l.temperature > 0 and (l.top_p < 1 or l.top_k > 0 or l.min_p > 0);
    }

    /// Top-p inside a top-k takes the shortlist's own mass, which a rank does not have.
    pub fn serves(l: Law) bool {
        return l.temperature >= 0 and std.math.isFinite(l.temperature) and l.top_p >= 0 and l.min_p >= 0 and !(l.top_k > 0 and l.top_p < 1);
    }
};

/// One round's rows and their random numbers, the same on every rank.
pub const Draws = struct {
    n: usize = 0,
    laws: [max]Law = undefined,
    /// A word in the half and the half, a try; the last pair is the CPU's.
    u: [max][tries + 1][2]f32 = undefined,
    sampled: bool = false,
    filtered: bool = false,
    /// This rank's rows, held until every row has its word.
    rows: A = none,
    mask: A = none,

    const max: usize = @import("batch.zig").max_rows;

    pub fn begin(d: *Draws) void {
        d.drop();
        d.n = 0;
        d.sampled = false;
        d.filtered = false;
    }

    pub fn add(d: *Draws, law: Law, rows: usize) void {
        var rng: std.Random.DefaultPrng = .init(law.seed);
        for (d.laws[d.n..][0..rows], d.u[d.n..][0..rows]) |*l, *u| {
            l.* = law;
            u.* = @splat(@splat(0));
            if (law.temperature > 0) for (u) |*pair| for (pair) |*x| {
                x.* = unit(rng.random().int(u32));
            };
        }
        d.n += rows;
        d.sampled = d.sampled or law.temperature > 0;
        d.filtered = d.filtered or law.filtered();
    }

    pub fn drop(d: *Draws) void {
        dsv41.hold(&d.rows, none);
        d.mask = none;
    }

    /// `[n]` words of this rank's `[n, rows]` scores, -1 where no try stayed.
    pub fn pick(d: *Draws, sc: *Scope, m: *const dsv41.Dsv41Model, logits: A, mask: A) !A {
        const gather = dsv41.clusterHooks().tp_gather orelse return error.DsvTpNotJoined;
        dsv41.hold(&d.rows, logits);
        d.mask = mask;
        const half: Half = try .init(sc, &m.head_part, logits, mask, d);
        const all = if (m.batch.proposals) |v| try v.exchange(sc, &m.head_part, half, d.n, gather) else try sc.keep(try gather(half.sent));
        const drawn: Drawn = try .init(sc, &m.head_part, all, d);
        const above = if (d.filtered) try sc.keep(try gather(try half.above(sc, &m.head_part, &drawn))) else none;
        const best = try drawn.words(sc, d, above);
        const words = if (m.batch.proposals) |v| blk: {
            const ids = try v.finish(sc, &m.head_part, &drawn, best, d.n, gather);
            if (v.gpu and v.fused != null) return ids; // draw_settle checks the same totals
            break :blk ids;
        } else best;
        const total = try sc.reshape(drawn.total, &.{ci(d.n)});
        return sc.where(try sc.op2(mlx.mlx_greater_equal, total, try sc.f(0)), words, try sc.i(invalid));
    }

    /// The words of the rows no try settled. Every rank reads the same joined rows with the same random numbers.
    pub fn settle(d: *Draws, gpa: std.mem.Allocator, m: *const dsv41.Dsv41Model, words: []i32) !void {
        defer d.drop();
        std.debug.assert(words.len == d.n);
        var open: [max]i32 = undefined;
        var n: usize = 0;
        for (words, 0..) |w, i| if (w < 0) {
            if (w == invalid) return error.EmptyResidual;
            open[n] = @intCast(i);
            n += 1;
        };
        if (n == 0) return;
        var sc = Scope.init(gpa, m.s);
        defer sc.deinit();
        const mine = try sc.take(d.rows, try sc.ints(open[0..n], &.{ci(n)}), 0);
        const all = try sc.astype(try dsv41.headJoin(&sc, m, mine), .float32);
        const mask = if (d.mask.ctx != null and mlx.getShape(d.mask).len == 2)
            try sc.take(d.mask, try sc.ints(open[0..n], &.{ci(n)}), 0)
        else
            d.mask;
        const kept = if (mask.ctx == null) all else try sc.where(mask, try sc.f(-inf), all);
        const flat = try sc.reshape(kept, &.{ci(n * m.vocab)});
        try dsv41.evalAll(&.{flat});
        const data = (mlx.mlx_array_data_float32(flat) orelse return error.NoData)[0 .. n * m.vocab];
        for (open[0..n], 0..) |i, k| {
            const row: usize = @intCast(i);
            words[row] = @intCast(try exact(gpa, data[k * m.vocab ..][0..m.vocab], d.laws[row], d.u[row][tries][0]));
        }
    }

    /// `[n, 1]` of one value a row.
    fn column(d: *const Draws, sc: *Scope, comptime of: fn (Law) f32) !A {
        var v: [max]f32 = undefined;
        for (v[0..d.n], d.laws[0..d.n]) |*x, l| x.* = of(l);
        return sc.keep(mlx.mlx_array_new_data(&v, &[_]c_int{ ci(d.n), 1 }, 2, .float32));
    }

    fn uniforms(d: *const Draws, sc: *Scope, which: usize) !A {
        var v: [max * tries]f32 = undefined;
        for (d.u[0..d.n], 0..) |*u, i| for (u[0..tries], 0..) |pair, k| {
            v[i * tries + k] = pair[which];
        };
        return sc.keep(mlx.mlx_array_new_data(&v, &[_]c_int{ ci(d.n), tries }, 2, .float32));
    }
};

/// 23 bits below 1, so that `unit * mass` is below the mass after rounding too.
fn unit(bits: u32) f32 {
    return @as(f32, @floatFromInt(bits >> 9)) * 0x1p-23;
}

fn temperature(l: Law) f32 {
    return if (l.temperature > 0) l.temperature else 1;
}

/// The first column along `axis` whose running mass is past `target`.
fn firstPast(sc: *Scope, upto: A, target: A, axis: c_int) !A {
    return sc.astype(try sc.reduce(mlx.mlx_argmax_axis, try sc.op2(mlx.mlx_greater, upto, target), axis, true), .int32);
}

fn running(sc: *Scope, x: A, axis: c_int) !A {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_cumsum_axis(&o, x, axis, false, true, .none(), sc.s), &o);
}

/// Sample one or several columns from nonnegative, unnormalized rows. An empty row
/// returns column zero and zero weight, so the other rank always wins it.
pub fn byMass(sc: *Scope, mass: A, uniforms: A, comptime count: usize) !struct { total: A, col: A } {
    const n: usize = @intCast(mlx.getShape(mass)[0]);
    const cols: usize = @intCast(mlx.getShape(mass)[1]);
    const blocks = std.math.divCeil(usize, cols, block_cols) catch unreachable;
    const spare = blocks * block_cols - cols;
    const full = if (spare == 0) mass else try sc.concat(&.{ mass, try sc.zeros(&.{ ci(n), ci(spare) }, .float32) }, 1);
    const sums = try sc.sum(try sc.reshape(full, &.{ ci(n), ci(blocks), block_cols }), 2, false);
    const upto = try running(sc, sums, 1);
    const total = try sc.slice(upto, 1, blocks - 1, blocks);
    const target = try sc.mul(uniforms, total);
    const block = try sc.reshape(try firstPast(sc, try sc.expand(upto, 1), try sc.expand(target, 2), 2), &.{ ci(n), count });
    const before = try sc.concat(&.{ try sc.zeros(&.{ ci(n), 1 }, .float32), upto }, 1);
    const rest = try sc.sub(target, try sc.takeAlong(before, block, 1));

    var starts: [Draws.max]i32 = undefined;
    for (starts[0..n], 0..) |*x, i| x.* = @intCast(i * blocks);
    const flat = try sc.reshape(try sc.add(block, try sc.ints(starts[0..n], &.{ ci(n), 1 })), &.{ci(n * count)});
    const inside = try running(sc, try sc.take(try sc.reshape(full, &.{ ci(n * blocks), block_cols }), flat, 0), 1);
    // The block's mass by its running sum can round below the reduction's: keep the target under it.
    const end = try sc.mul(try sc.slice(inside, 1, block_cols - 1, block_cols), try sc.f(1 - 0x1p-23));
    const goal = try sc.op2(mlx.mlx_minimum, try sc.reshape(rest, &.{ ci(n * count), 1 }), end);
    const col = try sc.add(try sc.mul(block, try sc.i(block_cols)), try sc.reshape(try firstPast(sc, inside, goal, 1), &.{ ci(n), count }));
    return .{ .total = total, .col = col };
}

/// This rank's part of the rows' draw.
pub const Half = struct {
    /// `[n, cols]`, the reserved words at -inf.
    scores: A,
    /// Each word's mass against the half's best: exp((score - top) / T).
    mass: A,
    /// `[n, 3 + 2 * tries]`: the best score and its column, the half's mass, then a column a try and its score.
    sent: A,

    pub fn init(sc: *Scope, part: *const dsv41.HeadPart, logits: A, mask: A, d: *const Draws) !Half {
        const cols = part.hi - part.lo;
        const real = try sc.astype(if (cols == part.rows) logits else try sc.slice(logits, 1, 0, cols), .float32);
        const scores = if (mask.ctx == null) real else try sc.where(try sc.slice(mask, -1, part.lo, part.hi), try sc.f(-inf), real);
        const best = try sc.astype(try sc.reduce(mlx.mlx_argmax_axis, scores, 1, true), .int32);
        const top = try sc.takeAlong(scores, best, 1);
        // A half with every word reserved weighs nothing: its best is -inf, and -inf less itself is no number.
        const base = try sc.op2(mlx.mlx_maximum, top, try sc.f(-std.math.floatMax(f32)));
        const mass = try sc.op1(mlx.mlx_exp, try sc.div(try sc.sub(scores, base), try d.column(sc, temperature)));

        const local = try byMass(sc, mass, try d.uniforms(sc, 0), tries);
        const total = local.total;
        const col = local.col;
        return .{
            .scores = scores,
            .mass = mass,
            .sent = try sc.concat(&.{ top, try sc.astype(best, .float32), total, try sc.astype(col, .float32), try sc.takeAlong(scores, col, 1) }, 1),
        };
    }

    /// `[n, 2 * tries]`: for each drawn word this half's mass and count of the words ranked above it, by score and then
    /// the lower id.
    fn above(h: *const Half, sc: *Scope, part: *const dsv41.HeadPart, w: *const Drawn) !A {
        const cols = part.hi - part.lo;
        const scores = try sc.expand(h.scores, 1);
        const score = try sc.expand(w.score, 2);
        var o = mlx.mlx_array_new();
        const ids = try sc.res(mlx.mlx_arange(&o, @floatFromInt(part.lo), @floatFromInt(part.lo + cols), 1, .int32, sc.s), &o);
        const tied = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_equal, scores, score), try sc.op2(mlx.mlx_less, ids, try sc.expand(w.id, 2)));
        const higher = try sc.op2(mlx.mlx_logical_or, try sc.op2(mlx.mlx_greater, scores, score), tied);
        const mass = try sc.sum(try sc.where(higher, try sc.expand(h.mass, 1), try sc.f(0)), 2, false);
        return sc.concat(&.{ mass, try sc.astype(try sc.sum(try sc.astype(higher, .int32), 2, false), .float32) }, 1);
    }
};

/// The rows' draws after the first exchange, the same on every rank.
pub const Drawn = struct {
    ranks: c_int,
    /// `[n, tries]` words of the whole vocabulary and their scores.
    id: A,
    score: A,
    /// `[n, 1]`: the argmax and its score.
    best: A,
    top: A,
    /// `[ranks, n, 1]`: a rank's mass unit in the best word's.
    scale: A,
    /// `[n, 1]`, in the best word's mass.
    total: A,

    pub fn init(sc: *Scope, part: *const dsv41.HeadPart, gathered: A, d: *const Draws) !Drawn {
        const n = ci(d.n);
        const R = ci(part.size);
        const x = try sc.reshape(gathered, &.{ R, n, 3 + 2 * tries });
        const tops = try sc.slice(x, 2, 0, 1);
        const rank = try sc.astype(try sc.reduce(mlx.mlx_argmax_axis, tops, 0, true), .int32);
        const top = try sc.takeAlong(tops, rank, 0);
        const scale = try sc.op1(mlx.mlx_exp, try sc.div(try sc.sub(tops, top), try d.column(sc, temperature)));
        const upto = try running(sc, try sc.mul(try sc.slice(x, 2, 2, 3), scale), 0);
        const total = try sc.slice(upto, 0, @intCast(R - 1), @intCast(R));
        const from = try firstPast(sc, upto, try sc.mul(try d.uniforms(sc, 1), total), 0);
        const col = try sc.astype(try sc.takeAlong(try sc.slice(x, 2, 3, 3 + tries), from, 0), .int32);
        const best = try sc.astype(try sc.takeAlong(try sc.slice(x, 2, 1, 2), rank, 0), .int32);
        const rows = try sc.i(ci(part.rows));
        return .{
            .ranks = R,
            .id = try sc.reshape(try sc.add(col, try sc.mul(from, rows)), &.{ n, tries }),
            .score = try sc.reshape(try sc.takeAlong(try sc.slice(x, 2, 3 + tries, 3 + 2 * tries), from, 0), &.{ n, tries }),
            .best = try sc.reshape(try sc.add(best, try sc.mul(rank, rows)), &.{ n, 1 }),
            .top = try sc.reshape(top, &.{ n, 1 }),
            .scale = scale,
            .total = try sc.reshape(total, &.{ n, 1 }),
        };
    }

    /// The first word a row's filter keeps, by what the ranks hold above each (`Half.above`; none: no row filters).
    pub fn words(w: *const Drawn, sc: *Scope, d: *const Draws, gathered: A) !A {
        const n = ci(d.n);
        const drawn = if (gathered.ctx == null) try sc.slice(w.id, 1, 0, 1) else blk: {
            const x = try sc.reshape(gathered, &.{ w.ranks, n, 2 * tries });
            const mass = try sc.sum(try sc.mul(try sc.slice(x, 2, 0, tries), w.scale), 0, false);
            const count = try sc.sum(try sc.slice(x, 2, tries, 2 * tries), 0, false);
            const in_p = try sc.op2(mlx.mlx_less, mass, try sc.mul(w.total, try d.column(sc, struct {
                fn of(l: Law) f32 {
                    return if (l.top_p < 1) @max(l.top_p, std.math.floatMin(f32)) else inf;
                }
            }.of)));
            const in_k = try sc.op2(mlx.mlx_less, count, try d.column(sc, struct {
                fn of(l: Law) f32 {
                    return if (l.top_k > 0) @floatFromInt(l.top_k) else inf;
                }
            }.of));
            const T = try d.column(sc, temperature);
            const floor = try sc.add(try sc.div(w.top, T), try d.column(sc, struct {
                fn of(l: Law) f32 {
                    return if (l.min_p > 0) @log(l.min_p) else -inf;
                }
            }.of));
            const in_min = try sc.op2(mlx.mlx_greater_equal, try sc.div(w.score, T), floor);
            const stays = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_logical_and, in_p, in_k), in_min);
            const first = try sc.astype(try sc.reduce(mlx.mlx_argmax_axis, stays, 1, true), .int32);
            break :blk try sc.where(try sc.takeAlong(stays, first, 1), try sc.takeAlong(w.id, first, 1), try sc.i(-1));
        };
        const greedy = try sc.op2(mlx.mlx_equal, try d.column(sc, struct {
            fn of(l: Law) f32 {
                return l.temperature;
            }
        }.of), try sc.f(0));
        return sc.astype(try sc.reshape(try sc.where(greedy, w.best, drawn), &.{n}), .int32);
    }
};

/// One word of the law over a whole row, by the host's own order: the ranking decides top-p and top-k, then min-p.
fn exact(gpa: std.mem.Allocator, scores: []const f32, law: Law, u: f32) !u32 {
    const top = std.mem.max(f32, scores);
    const T = temperature(law);
    var total: f64 = 0;
    for (scores) |s| total += @exp((s - top) / T);
    const limit = @as(f64, @max(law.top_p, std.math.floatMin(f32))) * total;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    // Words far below the best are ranked only where the filter reaches that deep.
    for ([_]f32{ 8, inf }) |depth| {
        ids.clearRetainingCapacity();
        var mass: f64 = 0;
        for (scores, 0..) |s, i| if ((top - s) / T <= depth and s > -inf) {
            try ids.append(gpa, @intCast(i));
            mass += @exp((s - top) / T);
        };
        if ((law.top_p < 1 and mass >= limit) or (law.top_k > 0 and ids.items.len >= law.top_k) or (law.min_p > 0 and -@log(law.min_p) <= depth)) break;
    }
    std.mem.sort(u32, ids.items, scores, struct {
        fn before(s: []const f32, a: u32, b: u32) bool {
            return if (s[a] != s[b]) s[a] > s[b] else a < b;
        }
    }.before);
    var kept: usize = 0;
    var above: f64 = 0;
    for (ids.items) |i| {
        if ((law.top_p < 1 and above >= limit) or (law.top_k > 0 and kept >= law.top_k)) break;
        if (law.min_p > 0 and scores[i] / T < top / T + @log(law.min_p)) break;
        above += @exp((scores[i] - top) / T);
        kept += 1;
    }
    var left = @as(f64, u) * above;
    for (ids.items[0..kept]) |i| {
        left -= @exp((scores[i] - top) / T);
        if (left < 0) return i;
    }
    return ids.items[kept - 1];
}

const testing = std.testing;

/// The law's probabilities by the definition: rank the words, cut, normalize.
pub fn lawOver(scores: []const f32, blocked: []const bool, law: Law, p: []f64) void {
    var ids: [2048]u32 = undefined;
    for (ids[0..scores.len], 0..) |*i, k| i.* = @intCast(k);
    const T: f64 = law.temperature;
    var total: f64 = 0;
    var top: f64 = -inf;
    for (scores, blocked, p) |s, b, *x| {
        x.* = if (b) 0 else @exp(@as(f64, s) / T);
        total += x.*;
        if (!b) top = @max(top, s);
    }
    std.mem.sort(u32, ids[0..scores.len], p, struct {
        fn before(q: []f64, a: u32, b: u32) bool {
            return if (q[a] != q[b]) q[a] > q[b] else a < b;
        }
    }.before);
    var above: f64 = 0;
    var sum: f64 = 0;
    for (ids[0..scores.len], 0..) |i, rank| {
        const x = p[i];
        if (above >= law.top_p * total or (law.top_k > 0 and rank >= law.top_k) or (law.min_p > 0 and x < law.min_p * @exp(top / T))) p[i] = 0;
        above += x;
        sum += p[i];
    }
    for (p) |*x| x.* /= sum;
}

/// Pearson's statistic against `p`, words expected fewer than 8 times taken together, as standard deviations over its mean.
pub fn excess(counts: []const u32, p: []const f64) !f64 {
    var n: f64 = 0;
    for (counts) |c| n += @floatFromInt(c);
    var stat: f64 = 0;
    var cells: f64 = 0;
    var rare: [2]f64 = @splat(0);
    for (counts, p) |c, x| {
        const seen: f64 = @floatFromInt(c);
        if (x == 0 and c > 0) return error.WordOutsideTheLaw;
        if (x * n < 8) {
            rare[0] += seen;
            rare[1] += x * n;
        } else {
            stat += (seen - x * n) * (seen - x * n) / (x * n);
            cells += 1;
        }
    }
    if (rare[1] >= 8) {
        stat += (rare[0] - rare[1]) * (rare[0] - rare[1]) / rare[1];
        cells += 1;
    }
    if (cells < 2) return 0;
    return (stat - (cells - 1)) / @sqrt(2 * (cells - 1));
}

/// Words of `rows` equal rows from two ranks' halves, `-1` where every try was refused.
fn twoRanks(sc: *Scope, parts: [2]dsv41.HeadPart, scores: []const f32, mask: A, d: *const Draws, out: []i32) !void {
    var halves: [2]Half = undefined;
    var sent: [2]A = undefined;
    for (parts, &halves, &sent) |part, *h, *x| {
        var row: [2048]f32 = @splat(9); // the last rank's spare columns
        @memcpy(row[0 .. part.hi - part.lo], scores[part.lo..part.hi]);
        const one = try sc.keep(mlx.mlx_array_new_data(&row, &[_]c_int{ 1, ci(part.rows) }, 2, .float32));
        h.* = try .init(sc, &part, try sc.broadcast(one, &.{ ci(d.n), ci(part.rows) }), mask, d);
        x.* = h.sent;
    }
    const w: Drawn = try .init(sc, &parts[0], try sc.concat(&sent, 0), d);
    for (parts, &halves, &sent) |part, *h, *x| x.* = try h.above(sc, &part, &w);
    const words = try w.words(sc, d, if (d.filtered) try sc.concat(&sent, 0) else none);
    try dsv41.evalAll(&.{words});
    @memcpy(out, mlx.mlx_array_data_int32(words).?[0..d.n]);
}

test "dsv41_tp sampled: two ranks' draws follow the filtered law over the whole vocabulary, and so do the CPU's" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const V = 599; // two blocks a rank, the second short, and one spare column
    const parts = [_]dsv41.HeadPart{ .{ .lin = undefined, .lo = 0, .hi = 300, .rows = 300, .size = 2 }, .{ .lin = undefined, .lo = 300, .hi = V, .rows = 300, .size = 2 } };
    var rng: std.Random.DefaultPrng = .init(7);
    var scores: [V]f32 = undefined;
    // Quarter steps tie often, within a rank and across the two.
    for (&scores) |*x| x.* = @round(rng.random().floatNorm(f32) * 8) / 4;
    var blocked: [V]bool = @splat(false);
    for ([_]usize{ 3, 400, 598 }) |i| {
        blocked[i] = true;
        scores[i] = 12;
    }
    scores[80] = 6;
    scores[500] = 6;
    const laws = [_]Law{
        .{ .temperature = 1 },
        .{ .temperature = 0.6 },
        .{ .temperature = 1, .top_p = 0.9 },
        .{ .temperature = 0.7, .top_p = 0.35 },
        .{ .temperature = 1, .top_k = 40 },
        .{ .temperature = 1, .min_p = 0.05 },
        .{ .temperature = 1.3, .top_p = 0.8, .min_p = 0.02 },
    };
    for (laws) |base| {
        var counts: [2][V]u32 = @splat(@splat(0));
        var open: usize = 0;
        for (0..100) |k| {
            var sc = Scope.init(testing.allocator, s);
            defer sc.deinit();
            const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &[_]c_int{V}, 1, .bool_));
            var d: Draws = .{};
            var law = base;
            law.seed = 1000 + k;
            d.add(law, 128);
            var words: [128]i32 = undefined;
            try twoRanks(&sc, parts, &scores, mask, &d, &words);
            var masked = scores;
            for (&masked, blocked) |*x, b| if (b) {
                x.* = -inf;
            };
            for (words, d.u[0..128], 0..) |w, u, i| {
                if (w < 0) open += 1 else counts[0][@intCast(w)] += 1;
                if (w >= 0 and i % 4 != 0) continue;
                const cpu = try exact(testing.allocator, &masked, law, u[tries][0]);
                counts[1][cpu] += 1;
                if (w < 0) counts[0][cpu] += 1;
            }
        }
        var p: [V]f64 = undefined;
        lawOver(&scores, &blocked, base, &p);
        for (counts) |c| {
            const e = try excess(&c, &p);
            if (e > 4) {
                std.debug.print("SAMPLED T={d} top_p={d} top_k={d} min_p={d}: {d:.1} deviations\n", .{ base.temperature, base.top_p, base.top_k, base.min_p, e });
                return error.WrongLaw;
            }
        }
        try testing.expect(base.filtered() or open == 0);
        // The rows left to the CPU are those with every try outside the filter.
        var inside: f64 = 0;
        var total: f64 = 0;
        for (scores, blocked, p) |x, b, q| if (!b) {
            const mass = @exp(@as(f64, x) / base.temperature);
            total += mass;
            if (q > 0) inside += mass;
        };
        const left = std.math.pow(f64, 1 - inside / total, tries);
        try testing.expect(try excess(&.{ @intCast(open), @intCast(12800 - open) }, &.{ left, 1 - left }) < 4);
    }
}

test "dsv41_tp sampled: a mixed group keeps the argmax of its greedy rows, ties to the lowest word, and equal seeds draw equal words" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var sc = Scope.init(testing.allocator, s);
    defer sc.deinit();
    const parts = [_]dsv41.HeadPart{ .{ .lin = undefined, .lo = 0, .hi = 4, .rows = 4, .size = 2 }, .{ .lin = undefined, .lo = 4, .hi = 7, .rows = 4, .size = 2 } };
    const scores = [_]f32{ 0, 1, 2, 1, 0, 2, 1 };
    var d: Draws = .{};
    d.add(.{}, 2);
    d.add(.{ .temperature = 1, .top_p = 0.9, .seed = 5 }, 30);
    d.add(.{}, 1);
    d.add(.{ .temperature = 1, .top_p = 0.9, .seed = 5 }, 30);
    try testing.expect(d.sampled and d.filtered);
    var words: [63]i32 = undefined;
    try twoRanks(&sc, parts, &scores, none, &d, &words);
    for ([_]usize{ 0, 1, 32 }) |i| try testing.expectEqual(2, words[i]);
    try testing.expectEqualSlices(i32, words[2..32], words[33..]);
    try testing.expect(std.mem.indexOfNone(i32, words[2..32], &.{2}) != null);
    var greedy: Draws = .{};
    greedy.add(.{}, 8);
    try testing.expect(!greedy.sampled and !greedy.filtered);
    // Every word of the first half reserved.
    const blocked = [_]bool{ true, true, true, true, false, false, true };
    const mask = try sc.keep(mlx.mlx_array_new_data(&blocked, &[_]c_int{7}, 1, .bool_));
    try twoRanks(&sc, parts, &scores, mask, &d, &words);
    for ([_]usize{ 0, 1, 32 }) |i| try testing.expectEqual(5, words[i]);
    for (words) |w| try testing.expect(w == 4 or w == 5);
    try testing.expect(std.mem.indexOfScalar(i32, &words, 4) != null);
}

test "dsv41_tp sampled: a top-p inside a top-k and malformed numbers go to the split round" {
    try testing.expect((Law{ .temperature = 1, .top_p = 0.9, .min_p = 0.1 }).serves());
    try testing.expect((Law{ .temperature = 1, .top_k = 20 }).serves());
    try testing.expect(!(Law{ .temperature = 1, .top_k = 20, .top_p = 0.9 }).serves());
    const nan = std.math.nan(f32);
    for ([_]Law{ .{ .temperature = nan }, .{ .temperature = inf }, .{ .temperature = 1, .top_p = nan }, .{ .temperature = 1, .min_p = nan } }) |l| try testing.expect(!l.serves());
    try testing.expect(unit(std.math.maxInt(u32)) * 3 < 3);
}
