//! Drawn DFly blocks. Only the proposed ids and q survive a round. Small
//! summaries cross the link, in rank order, including for an empty half.
//! Based on dsv41_tp's drawn.zig and sampled.zig, using the kit's Graph.
const std = @import("std");
const kit = @import("mlx_serve");
const weights = @import("weights.zig");
const forms = @import("forms.zig");
const fast = @import("fast/draw.zig");
const abi = kit.abi.plugin;
const mlx = kit.mlx;
const ops = kit.mlx_ops;
const A = mlx.mlx_array;
const Graph = ops.Graph;
const shape = ops.shape;
const inf = std.math.inf(f32);

pub fn serves(fs: []const abi.Forward) bool {
    for (fs) |*f| {
        if (f.size < @offsetOf(abi.Forward, "min_p") + @sizeOf(f32) or f.suppress_mask.ctx != fs[0].suppress_mask.ctx) return false;
        if (!std.math.isFinite(f.draft_temperature) or f.draft_temperature < 0) return false;
        if (f.draft_temperature > 0 and (f.top_k != 0 or f.top_p != 1 or f.min_p != 0)) return false;
    }
    return fs.len > 0;
}

fn ci(i: usize) c_int {
    return @intCast(i);
}

fn col(g: *Graph, x: A, i: c_int) !A {
    return g.sliceAxis(x, 1, i, i + 1);
}

// The server supplies a seed per request and round. No slot or group index.
const Purpose = enum { proposal, half, keep, residual, side, next_proposal, next_half };

fn unit(f: *const abi.Forward, k: usize, purpose: Purpose) f32 {
    return coin(f.draft_seed, f.positions.slice()[0], k, purpose);
}

fn coin(seed: u64, at: u64, k: usize, purpose: Purpose) f32 {
    const tag = [3]u64{ at, k, @backingInt(purpose) };
    const bits = std.hash.Wyhash.hash(seed, std.mem.asBytes(&tag));
    return @as(f32, @floatFromInt(bits >> 41)) * 0x1p-23;
}

const depth_limit = 7;
const half_vocab = 60416;
/// The widest winning batch of seven drafts. Greedy requests in the
/// drafter's batch cost a lane too. Shorter blocks use its row budget.
pub const max_fused_draws = 18;
const draft_rows = @import("fast/attn.zig").decode_rows;

/// MLX passes fewer than eight elements in constant memory. The pick's
/// best pair changes at four requests, ids and temperatures at eight.
/// For settlement the two packets and four parameters change at two
/// rows, the mapping and draft at eight. Only scores sees the stop mask.
pub fn warm(g: *Graph, cols: c_int, block: u32) !bool {
    if (!mlx.streamIsGpu(g.s) or cols != half_vocab or block != depth_limit + 1) return false;
    for ([_]c_int{ 1, 4, 8 }) |n| {
        if (!try probe(g, n, true)) return false;
        if (n != 4 and !try probe(g, n, false)) return false;
    }
    return true;
}

/// One row per request. Word one is either blocked or below the cut.
/// Only the last word survives. A disjoint target forces its replacement
/// by word zero. Both simulated halves have weight 1/2.
fn probe(parent: *Graph, n: c_int, stop: bool) !bool {
    var g = parent.scope();
    defer g.deinit();
    const logits = try g.a.alloc(f32, half_vocab);
    defer g.a.free(logits);
    @memset(logits, -8);
    if (stop) logits[1] = 1;
    logits[half_vocab - 1] = 0;
    const base = try g.broadcast(try g.fromSlice(f32, logits, &.{half_vocab}), &.{ n, 1, half_vocab });
    const stops = if (stop) mask: {
        const blocked = try g.a.alloc(bool, half_vocab);
        defer g.a.free(blocked);
        @memset(blocked, false);
        blocked[1] = true;
        break :mask try g.broadcast(try g.fromSlice(bool, blocked, &.{half_vocab}), &.{ n, half_vocab });
    } else null;
    const extra = try g.zeros(&.{ n, half_vocab }, .bfloat16);
    const id = try g.arange(0, @floatFromInt(n), 1, .int32);
    const temp = try g.ones(&.{ n, 1 }, .float32);
    const coins = try g.zeros(&.{ n, 2 * depth_limit }, .float32);
    const own = try fast.propose(&g, base, extra, extra, id, id, temp, stops, temp, coins, 0, 0);
    const pick = try fast.join(&g, try g.concat(&.{ own.packet, own.packet }, 0), own, temp, coins);
    @memset(logits, 0);
    logits[0] = 0.5;
    const target = try g.broadcast(try g.fromSlice(f32, logits, &.{half_vocab}), &.{ n, half_vocab });
    const params = try g.broadcast(try g.fromSlice(f32, &.{ 1, 0.5, 0.5, 0.5 }, &.{4}), &.{ n, 4 });
    const rest = try fast.check(&g, 0, target, &.{pick.q}, id, pick.words, params);
    const result = try fast.settle(&g, try g.concat(&.{ rest.packet, rest.packet }, 0), pick.words, params, rest.cfg);
    try ops.evalMany(&.{ pick.ids, pick.words, pick.q, result });
    const ids = mlx.mlx_array_data_int32(pick.ids) orelse return error.NoData;
    const words = mlx.mlx_array_data_int32(pick.words) orelse return error.NoData;
    const q = mlx.mlx_array_data_float32(pick.q) orelse return error.NoData;
    const out = mlx.mlx_array_data_float32(result) orelse return error.NoData;
    const best: i32 = if (stop) 1 else half_vocab - 1;
    for (0..@intCast(n)) |i| {
        if (ids[i] != best or words[i] != half_vocab - 1 or
            q[(i + 1) * half_vocab - 1] != 0.5 or out[i] != 0) return false;
    }
    return true;
}

fn fits(fs: []const *const abi.Forward, cols: c_int, depth: c_int) bool {
    if (cols != half_vocab or depth < 1 or depth > depth_limit) return false;
    const limit: usize = if (depth == depth_limit) max_fused_draws else draft_rows / @as(usize, @intCast(depth));
    if (fs.len > limit) return false;
    for (fs) |f| if (f.draft_temperature > 0) return true;
    return false;
}

const Coins = [2 * depth_limit]f32;

/// The first proposal follows the committed token at 'at'. Even when this
/// seed also paid for a fresh block, these two purposes are disjoint.
fn nextCoins(seed: u64, at: u64) Coins {
    var out: Coins = undefined;
    for (0..depth_limit) |k| {
        out[2 * k] = coin(seed, at + 1 + k, k, .next_proposal);
        out[2 * k + 1] = coin(seed, at + 1 + k, k, .next_half);
    }
    return out;
}

/// One reference per batch. Never save the caller's Forward pointers.
pub const Saved = struct {
    words: A,
    q: [depth_limit]A = undefined,
    depth: usize,
    fused: bool,

    pub fn deinit(s: *const Saved) void {
        _ = mlx.mlx_array_free(s.words);
        for (s.q[0..s.depth]) |x| _ = mlx.mlx_array_free(x);
    }

    /// The forward releases its trails before verify reads q.
    pub fn restore(s: *const Saved, g: *Graph, fs: []const *const abi.Forward) !Chain {
        var c: Chain = .{ .fs = fs, .depth = s.depth, .fused = s.fused, .words = try g.keep(s.words) };
        for (s.q[0..s.depth], 0..) |x, i| c.q[i] = try g.keep(x);
        return c;
    }
};

fn running(g: *Graph, a: A) !A {
    return g.call(mlx.mlx_cumsum_axis, .{ a, 1, false, true, mlx.mlx_optional_dtype.none() });
}

fn past(g: *Graph, sums: A, goal: A) !A {
    return g.astype(try g.argmax(try g.greater(sums, goal), 1, true), .int32);
}

const Pick = struct { total: A, id: A };

/// One prefix sum over blocks, another inside just the block we hit.
fn byMass(g: *Graph, mass: A, u: A, rank: u32) !Pick {
    const n = shape(mass)[0];
    const cols = shape(mass)[1];
    const width = @min(cols, 256);
    const blocks = @divTrunc(cols + width - 1, width);
    const full = if (blocks * width == cols) mass else try g.padAxis(mass, 1, 0, blocks * width - cols);
    const rows = try g.reshape(full, &.{ n, blocks, width });
    const sums = try running(g, try g.sum(rows, 2, false));
    const total = try col(g, sums, blocks - 1);
    const goal = try g.mul(total, u);
    const block = try past(g, sums, goal);
    const prior = try g.takeAlong(try g.padAxis(sums, 1, 1, 0), block, 1);
    const one = try g.takeAlong(rows, try g.expandDims(block, 2), 1);
    const inside = try running(g, try g.reshape(one, &.{ n, width }));
    // Prefix sums and a reduction may disagree by a few ulps.
    const end = try g.mulScalar(try col(g, inside, width - 1), 1 - 0x1p-23);
    const offset = try past(g, inside, try g.minimum(try g.sub(goal, prior), end));
    const start = try g.mul(block, try g.fromSlice(i32, &.{width}, &.{1}));
    const local = try g.astype(try g.add(start, offset), .float32);
    return .{ .total = total, .id = try g.addScalar(local, @floatFromInt(ci(rank) * cols)) };
}

const Half = struct { scores: A, peak: A, mass: A };

fn half(g: *Graph, scores: A, temp: A, blocked: ?A, cut: bool) !Half {
    var x = scores;
    const minus_inf = try g.scalar(-inf, .float32);
    if (cut) {
        const floor = try g.addScalar(try g.max(x, 1, true), -@log(50.0));
        x = try g.where(try g.less(x, floor), minus_inf, x);
    }
    if (blocked) |b| x = try g.where(b, minus_inf, x);
    const peak = try g.maximum(try g.max(x, 1, true), try g.scalar(-std.math.floatMax(f32), .float32));
    return .{ .scores = x, .peak = peak, .mass = try g.exp(try g.div(try g.sub(x, peak), temp)) };
}

const Whole = struct { mass: A, left: A, right: A };

/// The first two columns of either packet are the peak and the sum relative to it.
fn whole(g: *Graph, both: A, local: A, temp: A, rank: u32) !Whole {
    const stride = @divExact(shape(both)[1], 2);
    const top = try g.maximum(try col(g, both, 0), try col(g, both, stride));
    var scale: [2]A = undefined;
    var weight: [2]A = undefined;
    for ([_]c_int{ 0, stride }, &scale, &weight) |i, *s, *w| {
        s.* = try g.exp(try g.div(try g.sub(try col(g, both, i), top), temp));
        w.* = try g.mul(s.*, try col(g, both, i + 1));
    }
    const denom = try g.maximum(try g.add(weight[0], weight[1]), try g.scalar(1, .float32));
    return .{ .mass = try g.mul(local, try g.div(scale[rank], denom)), .left = weight[0], .right = weight[1] };
}

/// -1 ends the chain if the cut left only stop words.
fn select(g: *Graph, left: A, right: A, a: A, b: A, u: A) !A {
    const sum = try g.add(left, right);
    const word = try g.where(try g.less(try g.mul(u, sum), left), a, b);
    return g.where(try g.greater(sum, try g.scalar(0, .float32)), word, try g.scalar(-1, .float32));
}

pub const Chain = struct {
    fs: []const *const abi.Forward = &.{},
    temp: A = .{},
    stops: ?A = null,
    previous: A = .{},
    packet: A = .{},
    depth: usize = 0,
    fused: bool = false,
    ids: [depth_limit]A = undefined,
    q: [depth_limit]A = undefined,
    words: A = .{},
    reserved: ?A = null,
    /// Of a batch that some have left: the row each of `fs` has, and how many rows it was drawn with. Empty: a row for each of `fs`.
    rows: []const usize = &.{},
    batch: usize = 0,

    fn width(c: *const Chain) usize {
        return if (c.rows.len > 0) c.batch else c.fs.len;
    }

    pub fn save(c: *const Chain, g: *Graph) Saved {
        var s: Saved = .{ .words = g.escape(c.words), .depth = c.depth, .fused = c.fused };
        for (c.q[0..c.depth], 0..) |x, i| s.q[i] = g.escape(x);
        return s;
    }

    /// GPU selects one row per request, indexed by its own kept prefix.
    pub fn ahead(c: *Chain, g: *Graph, kept: anytype) !void {
        var rows: std.ArrayList(Coins) = .empty;
        defer rows.deinit(g.a);
        const indices = try g.a.alloc(A, c.fs.len);
        defer g.a.free(indices);
        for (c.fs, kept, indices) |f, x, *index| {
            index.* = try g.add(x.n, try g.fromSlice(i32, &.{ci(rows.items.len)}, &.{1}));
            const base = @as(u64, f.positions.slice()[0]) + 1;
            for (0..x.most + 1) |n| try rows.append(g.a, nextCoins(f.draft_seed, base + n));
        }
        const table = try g.fromSlice(f32, @ptrCast(rows.items), &.{ ci(rows.items.len), 2 * depth_limit });
        c.reserved = try g.take(table, try g.concat(indices, 0), 0);
    }

    /// Same addresses when the host already knows where the block stands.
    pub fn delayed(c: *Chain, g: *Graph, seeds: []const u64) !void {
        const rows = try g.a.alloc(Coins, seeds.len);
        defer g.a.free(rows);
        for (rows, seeds, c.fs) |*row, seed, f| row.* = nextCoins(seed, f.positions.slice()[0]);
        c.reserved = try g.fromSlice(f32, @ptrCast(rows), &.{ ci(rows.len), 2 * depth_limit });
    }

    /// The same at the end of the round before, whose requests `fs` are: their next blocks stand at `at`.
    pub fn follow(c: *Chain, g: *Graph, at: []const u32) !void {
        const rows = try g.a.alloc(Coins, at.len);
        defer g.a.free(rows);
        for (rows, at, c.fs) |*row, place, f| row.* = nextCoins(f.draft_seed, place);
        c.reserved = try g.fromSlice(f32, @ptrCast(rows), &.{ ci(rows.len), 2 * depth_limit });
    }

    pub fn init(g: *Graph, fs: []const *const abi.Forward, rank: u32, cols: c_int) !Chain {
        var c: Chain = .{ .fs = fs };
        const n = ci(fs.len);
        const temps = try g.a.alloc(f32, fs.len);
        defer g.a.free(temps);
        var stop: std.ArrayList(i32) = .empty;
        defer stop.deinit(g.a);
        const lo = rank * @as(u32, @intCast(cols));
        for (fs, temps, 0..) |f, *t, i| {
            t.* = if (f.draft_temperature > 0) f.draft_temperature else 1;
            for (f.stop_ids.slice()) |id| if (id >= lo and id - lo < cols) {
                try stop.append(g.a, ci(i) * cols + ci(id - lo));
            };
        }
        c.temp = try g.fromSlice(f32, temps, &.{ n, 1 });
        if (stop.items.len > 0) {
            const sh = &[_]c_int{ci(stop.items.len)};
            const base = try g.zeros(&.{n * cols}, .bool_);
            const indices = try g.fromSlice(i32, stop.items, sh);
            const mask = try g.call(mlx.mlx_put_along_axis, .{ base, indices, try g.ones(sh, .bool_), 0 });
            c.stops = try g.reshape(mask, &.{ n, cols });
        }
        return c;
    }

    fn coins(c: *const Chain, g: *Graph, purpose: Purpose) !A {
        if (c.reserved) |x| return col(g, x, ci(2 * c.depth + @as(usize, @intFromBool(purpose == .half))));
        const values = try g.a.alloc(f32, c.fs.len);
        defer g.a.free(values);
        for (c.fs, values) |f, *v| v.* = unit(f, c.depth, purpose);
        return g.fromSlice(f32, values, &.{ ci(values.len), 1 });
    }

    pub fn canFuse(c: *const Chain, g: *const Graph, logits: A) bool {
        const sh = shape(logits);
        return forms.draw_ready and mlx.streamIsGpu(g.s) and
            sh.len == 3 and sh[0] == c.fs.len and ops.dtype(logits) == .float32 and fits(c.fs, sh[2], sh[1]);
    }

    /// Keep a single contiguous coin table, just as ahead and delayed do.
    /// Taking a column per launch would copy a strided view for each kernel.
    pub fn fusedPick(c: *Chain, g: *Graph, tp: weights.Tp, logits: A, greedy: A, drawn: A, before: A, says: A) !fast.Pick {
        if (c.reserved == null) {
            const rows = try g.a.alloc(Coins, c.fs.len);
            defer g.a.free(rows);
            for (rows, c.fs) |*row, f| for (0..depth_limit) |k| {
                row[2 * k] = unit(f, k, .proposal);
                row[2 * k + 1] = unit(f, k, .half);
            };
            c.reserved = try g.fromSlice(f32, @ptrCast(rows), &.{ ci(rows.len), 2 * depth_limit });
        }
        const k = c.depth;
        const own = try fast.propose(g, logits, greedy, drawn, before, if (k == 0) before else c.previous, says, c.stops, c.temp, c.reserved.?, ci(k), tp.rank);
        const picked = try fast.join(g, try weights.exchanged(g, tp, own.packet), own, c.temp, c.reserved.?);
        c.ids[k] = picked.words;
        c.previous = picked.previous;
        c.q[k] = picked.q;
        c.depth += 1;
        c.fused = true;
        forms.count.draw_picks += 1;
        return picked;
    }

    pub fn propose(c: *Chain, g: *Graph, tp: weights.Tp, scores: A) !void {
        const own = try half(g, scores, c.temp, c.stops, true);
        const pick = try byMass(g, own.mass, try c.coins(g, .proposal), tp.rank);
        c.q[c.depth] = own.mass;
        c.packet = try g.concat(&.{ own.peak, pick.total, pick.id }, 1);
    }

    pub fn exchange(c: *Chain, g: *Graph, tp: weights.Tp, greedy: A) !A {
        const all = try weights.gathered(g, tp, try g.concat(&.{ greedy, c.packet }, 1), 1);
        const both = try g.concat(&.{ try g.sliceAxis(all, 1, 3, 6), try g.sliceAxis(all, 1, 9, 12) }, 1);
        const k = c.depth;
        const law = try whole(g, both, c.q[k], c.temp, tp.rank);
        c.q[k] = law.mass;
        const word = try select(g, law.left, law.right, try col(g, both, 2), try col(g, both, 5), try c.coins(g, .half));
        c.ids[k] = try g.astype(word, .int32);
        c.previous = try g.reshape(try g.maximum(c.ids[k], try g.zeros(&.{1}, .int32)), &.{-1});
        c.depth += 1;
        return g.concat(&.{ try g.sliceAxis(all, 1, 0, 3), try g.sliceAxis(all, 1, 6, 9) }, 1);
    }

    pub fn submit(c: *Chain, g: *Graph) !void {
        c.words = try g.contiguous(try g.concat(c.ids[0..c.depth], 1));
        var ready: [8]A = undefined;
        @memcpy(ready[0..c.depth], c.q[0..c.depth]);
        ready[c.depth] = c.words;
        try ops.asyncMany(ready[0 .. c.depth + 1]);
    }

    /// The caller has already fixed every width using the greedy chain alone.
    pub fn replace(c: *const Chain, lanes: anytype) !void {
        if (c.depth == 0) return;
        try ops.eval(c.words);
        const ids = mlx.mlx_array_data_int32(c.words) orelse return error.NoData;
        for (lanes, c.fs, 0..) |l, f, i| {
            if (f.draft_temperature == 0) continue;
            const row = if (c.rows.len > 0) c.rows[i] else i;
            l.draw_row = row;
            for (l.ids[1..][0..l.n], 0..) |*id, k| {
                const x = ids[row * c.depth + k];
                if (x < 0) {
                    l.n = @intCast(k);
                    break;
                }
                id.* = @intCast(x);
            }
        }
    }
};

/// Only the owner of the proposal can keep it. A copy (or the bonus row)
/// has no q row here and takes an ordinary p draw, as in point-mass matching.
/// Draw the residual in parallel for all rows to avoid a host round trip.
fn check(g: *Graph, rank: u32, p: A, q: ?A, draft: A, keep: A, residual: A) !A {
    const cols = shape(p)[1];
    const start = ci(rank) * cols;
    var mass = p;
    var kept = try g.zeros(&.{ shape(p)[0], 1 }, .float32);
    if (q) |law| {
        const index = try g.sub(draft, try g.fromSlice(i32, &.{start}, &.{1}));
        const local = try g.minimum(try g.maximum(index, try g.zeros(&.{1}, .int32)), try g.fromSlice(i32, &.{cols - 1}, &.{1}));
        const prob = try g.takeAlong(p, local, 1);
        const offered = try g.takeAlong(law, local, 1);
        const yes = try g.greater(prob, try g.mul(keep, offered));
        const owner = try g.equal(index, local);
        kept = try g.astype(try g.where(owner, yes, try g.zeros(&.{1}, .bool_)), .float32);
        mass = try g.maximum(try g.sub(p, law), try g.scalar(0, .float32));
    }
    const pick = try byMass(g, mass, residual, rank);
    return g.concat(&.{ pick.total, pick.id, kept }, 1);
}

fn settle(g: *Graph, both: A, draft: A, side: A) !A {
    const replacement = try select(g, try col(g, both, 0), try col(g, both, 3), try col(g, both, 1), try col(g, both, 4), side);
    const kept = try g.maximum(try col(g, both, 2), try col(g, both, 5));
    // p = q but for rounding: a refusal with nothing left over keeps its draft. Without a draft that is -1, an error. A NaN stays one too.
    const nothing = try g.equal(try g.add(try col(g, both, 0), try col(g, both, 3)), try g.scalar(0, .float32));
    const keeps = try g.maximum(kept, try g.astype(nothing, .float32));
    return g.where(try g.greater(keeps, try g.scalar(0, .float32)), try g.astype(draft, .float32), replacement);
}

/// Each q row is addressed by its original block and depth, even when
/// neighbours copied or the width budget shortened a block.
pub fn verify(g: *Graph, tp: weights.Tp, c: *const Chain, fs: []const abi.Forward, lanes: anytype, logits: A) !A {
    const rows = shape(logits)[0];
    const cols = shape(logits)[1];
    const n: usize = @intCast(rows);
    const map = try g.a.alloc(i32, n);
    defer g.a.free(map);
    const ids = try g.a.alloc(i32, n);
    defer g.a.free(ids);
    const params = try g.a.alloc(f32, n * 4);
    defer g.a.free(params);
    var at: usize = 0;
    var mixed = false;
    for (fs, lanes) |*f, *l| {
        mixed = mixed or f.draft_temperature == 0;
        for (0..l.n + 1) |k| {
            const proposed = l.draw_row != null and k < l.n;
            ids[at] = if (proposed) @intCast(l.ids[k + 1]) else -1;
            map[at] = if (proposed) ci(k * c.width() + l.draw_row.?) else ci(c.depth * c.width());
            params[at * 4 ..][0..4].* = .{ f.draft_temperature, unit(f, k, .keep), unit(f, k, .residual), unit(f, k, .side) };
            at += 1;
        }
    }
    std.debug.assert(at == n);
    const args = try g.fromSlice(f32, params, &.{ rows, 4 });
    const temp = try col(g, args, 0);
    const zero = try g.scalar(0, .float32);
    const sampled = try g.greater(temp, zero);
    const safe = if (mixed) try g.where(sampled, temp, try g.scalar(1, .float32)) else temp;
    const mask: A = .{ .ctx = fs[0].suppress_mask.ctx };
    const lo = ci(tp.rank) * cols;
    const blocked = if (mask.ctx != null) try g.sliceAxis(mask, 0, lo, lo + cols) else null;
    const own = try half(g, logits, safe, blocked, false);
    const sum = try g.sum(own.mass, 1, true);
    const peak = try g.concat(&.{ own.peak, sum }, 1);
    const summary = if (!mixed) peak else try g.concat(&.{ peak, try g.addScalar(try g.astype(try g.argmax(own.scores, 1, true), .float32), @floatFromInt(lo)) }, 1);
    const both = try weights.gathered(g, tp, summary, 1);
    const p = try whole(g, both, own.mass, safe, tp.rank);
    const draft = try g.fromSlice(i32, ids, &.{ rows, 1 });
    const mapping = try g.fromSlice(i32, map, &.{rows});
    var picks = if (c.fused and forms.draw_ready and cols == shape(c.q[0])[1]) blk: {
        const own_check = try fast.check(g, tp.rank, p.mass, c.q[0..c.depth], mapping, draft, args);
        const all = try weights.exchanged(g, tp, own_check.packet);
        forms.count.draw_checks += 1;
        break :blk try fast.settle(g, all, draft, args, own_check.cfg);
    } else blk: {
        const q = if (c.depth == 0) null else try g.take(try g.padAxis(try g.concat(c.q[0..c.depth], 0), 0, 0, 1), mapping, 0);
        const packet = try check(g, tp.rank, p.mass, q, draft, try col(g, args, 1), try col(g, args, 2));
        break :blk try settle(g, try weights.gathered(g, tp, packet, 1), draft, try col(g, args, 3));
    };
    if (mixed) {
        const right = try g.less(try col(g, both, 0), try col(g, both, 3));
        const best = try g.where(right, try col(g, both, 5), try col(g, both, 2));
        picks = try g.where(sampled, picks, best);
    }
    return g.contiguous(try g.astype(try g.reshape(picks, &.{rows}), .int32));
}

test "hy41_tp drawn: full and uneven half heads and empty mass" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g: Graph = .init(std.testing.allocator, s);
    defer g.deinit();
    for ([_]usize{ 60416, 519 }) |cols| {
        const mass = try std.testing.allocator.alloc(f32, cols * 3);
        defer std.testing.allocator.free(mass);
        @memset(mass, 0);
        mass[cols - 1] = 1;
        mass[cols + 257] = 0.1;
        mass[cols + 2] = 0.1;
        const u = try g.fromSlice(f32, &.{ 0, 0.9, 0.2 }, &.{ 3, 1 });
        const pick = try byMass(&g, try g.fromSlice(f32, mass, &.{ 3, ci(cols) }), u, 1);
        const zero = try g.zeros(&.{ 3, 1 }, .float32);
        const ids = try select(&g, zero, pick.total, zero, pick.id, u);
        try ops.eval(ids);
        try std.testing.expectEqualSlices(f32, &.{ @floatFromInt(2 * cols - 1), @floatFromInt(cols + 257), -1 }, (mlx.mlx_array_data_float32(ids) orelse return error.NoData)[0..3]);
    }
}

test "hy41_tp drawn: a refusal with nothing left over keeps its draft, a row without one and a NaN fail" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g: Graph = .init(std.testing.allocator, s);
    defer g.deinit();
    const nan = std.math.nan(f32);
    // Each half's mass, word and kept: nothing left, some left, nothing and no draft, no number.
    const both = try g.fromSlice(f32, &.{
        0,   7, 0, 0, 9, 0,
        0,   7, 0, 1, 9, 0,
        0,   7, 0, 0, 9, 0,
        nan, 7, 0, 0, 9, 0,
    }, &.{ 4, 6 });
    const ids = try settle(&g, both, try g.fromSlice(i32, &.{ 5, 5, -1, 5 }, &.{ 4, 1 }), try g.fromSlice(f32, &.{ 0.5, 0.5, 0.5, 0.5 }, &.{ 4, 1 }));
    try ops.eval(ids);
    try std.testing.expectEqualSlices(f32, &.{ 5, 9, -1, -1 }, (mlx.mlx_array_data_float32(ids) orelse return error.NoData)[0..4]);
}

test "hy41_tp drawn: GPU prefix selects the exact delayed coins, distinct also on a redraw" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var seen = std.AutoHashMap(u32, void).init(std.testing.allocator);
    defer seen.deinit();
    const record = struct {
        fn add(map: *@TypeOf(seen), x: f32) !void {
            // Fixed sample small enough to check even the 23-bit values.
            if ((try map.getOrPut(@bitCast(x))).found_existing) return error.RepeatedCoin;
        }
    }.add;
    for (0..8) |n| {
        var g: Graph = .init(std.testing.allocator, s);
        defer g.deinit();
        const pos = [_]u32{ 97, 5101 };
        const counts = [_]u32{ @intCast(n), @intCast(7 - n) };
        const seeds = [_]u64{ 31 + 4 * n, 32 + 4 * n };
        var fs: [2]abi.Forward = undefined;
        var kept: [2]struct { n: A, most: u32 } = undefined;
        for (&fs, &kept, 0..) |*f, *k, i| {
            f.* = .{ .mode = .verify, .tokens = .{}, .rows = 1, .draft_seed = seeds[i], .positions = .of(pos[i..][0..1]) };
            k.* = .{ .n = try g.fromSlice(i32, &.{ci(counts[i])}, &.{1}), .most = 7 };
        }
        var c: Chain = .{ .fs = &.{ &fs[0], &fs[1] } };
        try c.ahead(&g, &kept);
        const here = [_]u32{ pos[0] + 1 + counts[0], pos[1] + 1 + counts[1] };
        for (&fs, 0..) |*f, i| {
            f.positions = .of(here[i..][0..1]);
            f.draft_seed += 2;
        }
        var late: Chain = .{ .fs = c.fs };
        try late.delayed(&g, &seeds);
        var redraw: Chain = .{ .fs = c.fs };
        for (0..depth_limit) |k| {
            c.depth = k;
            late.depth = k;
            redraw.depth = k;
            for ([_]Purpose{ .proposal, .half }, [_]Purpose{ .next_proposal, .next_half }) |p, next| {
                const xs = [_]A{ try g.contiguous(try c.coins(&g, p)), try g.contiguous(try late.coins(&g, p)), try redraw.coins(&g, p) };
                try ops.evalMany(&xs);
                for (&fs, 0..) |*f, i| {
                    const x = mlx.mlx_array_data_float32(xs[0]).?[i];
                    try std.testing.expectEqual(coin(seeds[i], here[i] + 1 + k, k, next), x);
                    try std.testing.expectEqual(x, mlx.mlx_array_data_float32(xs[1]).?[i]);
                    try record(&seen, x);
                    const y = mlx.mlx_array_data_float32(xs[2]).?[i];
                    try std.testing.expectEqual(unit(f, k, p), y);
                    try record(&seen, y);
                }
            }
        }
        for (&fs) |*f| for (0..depth_limit + 1) |k| {
            for ([_]Purpose{ .keep, .residual, .side }) |p| try record(&seen, unit(f, k, p));
        };
    }
}

test "hy41_tp drawn: fused threshold counts the whole drafting batch and allows shorter blocks" {
    const f: abi.Forward = .{ .mode = .verify, .tokens = .{}, .rows = 1, .draft_temperature = 1 };
    var zero = f;
    zero.draft_temperature = 0;
    var fs: [32]*const abi.Forward = @splat(&zero);
    try std.testing.expect(!fits(fs[0..2], half_vocab, depth_limit));
    fs[0] = &f;
    for (1..max_fused_draws + 1) |n| try std.testing.expect(fits(fs[0..n], half_vocab, depth_limit));
    try std.testing.expect(!fits(fs[0 .. max_fused_draws + 1], half_vocab, depth_limit));
    try std.testing.expect(!fits(fs[0..2], 128, depth_limit));
    try std.testing.expect(!fits(fs[0..2], half_vocab, 0));
    try std.testing.expect(!fits(fs[0..2], half_vocab, depth_limit + 1));
    @memset(&fs, &f);
    try std.testing.expect(fits(fs[0..19], half_vocab, 6));
    try std.testing.expect(fits(fs[0..28], half_vocab, 4));
    try std.testing.expect(!fits(fs[0..28], half_vocab, 5));
    try std.testing.expect(fits(&fs, half_vocab, 4));
}

test "hy41_tp drawn: fused load probe exercises the full half or declines without Metal" {
    const s = @import("fast/testkit.zig").stream();
    defer _ = mlx.mlx_stream_free(s);
    var g: Graph = .init(std.testing.allocator, s);
    defer g.deinit();
    try std.testing.expect(!try warm(&g, 128, 8));
    try std.testing.expect(!try warm(&g, half_vocab, 7));
    try std.testing.expectEqual(mlx.streamIsGpu(s), try warm(&g, half_vocab, 8));
}
