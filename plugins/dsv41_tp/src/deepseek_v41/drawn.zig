//! Speculative sampling on a tensor pair. The greedy chain alone prices and
//! sizes the round. The parallel chain supplies q and the actual proposals.
//! At each reach min(p,q) comes from acceptance and (p-q)+ from rejection.
const std = @import("std");
const mlx = @import("mlx_serve").mlx;
const model = @import("deepseek_v41.zig");
const round = @import("round.zig");
const sampled = @import("sampled.zig");
const Fused = @import("draw_fused.zig").Kernels;

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Scope = model.Scope;
const max_rows = @import("batch.zig").max_rows;
const slots = round.max_slots;
const inf = std.math.inf(f32);

fn ci(n: usize) c_int {
    return @intCast(n);
}

fn column(sc: *Scope, data: []const f32) !A {
    return sc.keep(mlx.mlx_array_new_data(data.ptr, &.{ ci(data.len), 1 }, 2, .float32));
}

/// Tests compare sampled proposals with the greedy reference on the same pack.
const Reference = if (@import("builtin").is_test) struct {
    var greedy = false;
} else void;

pub fn set(to: bool) void {
    Reference.greedy = !to;
}

pub fn on() bool {
    return !@import("builtin").is_test or !Reference.greedy;
}

const Purpose = enum { proposal, shard, keep, residual, residual_shard, bonus };

/// The first sampled round's seed belongs to this live request. The absolute
/// position after commit already names the next round at ahead submission.
pub const Key = struct {
    seed: u64,
    start: u64,

    pub fn stream(key: Key, k: usize, purpose: Purpose) u64 {
        const tag = [3]u64{ key.start, k, @backingInt(purpose) };
        return std.hash.Wyhash.hash(key.seed, std.mem.asBytes(&tag));
    }

    pub fn unit(key: Key, k: usize, purpose: Purpose) f32 {
        return @as(f32, @floatFromInt(key.stream(k, purpose) >> 41)) * 0x1p-23;
    }
};

pub const Request = struct {
    key: Key,
    temperature: f32,
    stops: []const u32,

    pub fn init(st: *model.State, law: sampled.Law, stops: []const u32) ?Request {
        if (law.temperature <= 0 or law.filtered()) return null;
        if (st.draw_seed == null) st.draw_seed = law.seed;
        return .{ .key = .{ .seed = st.draw_seed.?, .start = st.n }, .temperature = law.temperature, .stops = stops };
    }
};

/// Per-position rank-local unnormalized masses. Only three more numbers
/// per position come back to the host, in the same read as the greedy ids.
pub const Store = struct {
    n: usize = 0,
    lanes: [slots]i32 = undefined,
    keys: [slots]Key = undefined,
    temps: [slots]f32 = undefined,
    stops: [slots]u64 = undefined,
    mass: [round.max_drafts]A = @splat(none),
    picked: A = none,
    offset: usize = 0,
    width: usize = 0,

    pub fn clear(s: *Store) void {
        if (s.n == 0) return;
        for (&s.mass) |*x| model.hold(x, none);
        model.hold(&s.picked, none);
        s.n = 0;
    }

    pub fn find(s: *const Store, lane: usize, r: Request) ?Source {
        for (s.lanes[0..s.n], 0..) |l, i| {
            if (l == lane and std.meta.eql(s.keys[i], r.key) and s.temps[i] == r.temperature and
                s.stops[i] == std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(r.stops)))
                return .{ .store = s, .i = i };
        }
        return null;
    }
};

pub const Source = struct {
    store: *const Store,
    i: usize,

    fn data(src: Source, k: usize) ![3]f32 {
        const s = src.store;
        const p = mlx.mlx_array_data_float32(s.picked) orelse return error.NoData;
        return p[s.offset + 3 * (src.i * s.width + k) ..][0..3].*;
    }
};

/// Only sampled lanes are added to the Markov products. Exclude stops from
/// q, but leave the model's suppress mask to p. Thus an ahead proposal
/// never borrows a mask or depends on which one the next group uses.
pub const Plan = struct {
    store: *Store,
    stops: [slots][]const u32 = undefined,
    next: A = none,

    /// One lane whose next start is still on the GPU. Build the ordinary
    /// coins for every possible start and select one row for the whole chain.
    pub fn fromFree(plan: *Plan, sc: *Scope, pos: A, rows: usize, width: usize) !void {
        const key = plan.store.keys[0];
        var table: [(round.max_drafts + 1) * 2 * round.max_drafts]f32 = undefined;
        for (0..rows) |i| {
            const at: Key = .{ .seed = key.seed, .start = key.start + i };
            for (0..width) |k| {
                table[2 * (i * width + k)] = at.unit(k, .proposal);
                table[2 * (i * width + k) + 1] = at.unit(k, .shard);
            }
        }
        const coins = try sc.keep(mlx.mlx_array_new_data(&table, &.{ ci(rows), ci(2 * width) }, 2, .float32));
        const index = try sc.sub(pos, try sc.i(ci(key.start)));
        plan.next = try sc.take(coins, try sc.reshape(index, &.{1}), 0);
    }

    pub fn add(plan: *Plan, lane: usize, r: Request) void {
        const s = plan.store;
        const i = s.n;
        s.lanes[i] = ci(lane);
        s.keys[i] = r.key;
        s.temps[i] = r.temperature;
        s.stops[i] = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(r.stops));
        plan.stops[i] = r.stops;
        s.n += 1;
    }

    pub fn active(plan: *const Plan) ?*const Plan {
        return if (plan.store.n > 0) plan else null;
    }

    fn mask(plan: *const Plan, sc: *Scope, part: *const model.HeadPart) !A {
        var ids: std.ArrayList(i32) = .empty;
        defer ids.deinit(sc.a);
        const cols = part.hi - part.lo;
        for (plan.stops[0..plan.store.n], 0..) |stops, i| for (stops) |id| {
            if (id >= part.lo and id < part.hi) try ids.append(sc.a, ci(i * cols + id - part.lo));
        };
        if (ids.items.len == 0) return none;
        const base = try sc.zeros(&.{ci(plan.store.n * cols)}, .bool_);
        const indices = try sc.ints(ids.items, &.{ci(ids.items.len)});
        const values = try sc.ones(&.{ci(ids.items.len)}, .bool_);
        var o = mlx.mlx_array_new();
        return sc.reshape(try sc.res(mlx.mlx_put_along_axis(&o, base, indices, values, 0, sc.s), &o), &.{ ci(plan.store.n), ci(cols) });
    }
};

/// The cut is local and precedes removal of stops. Rebase afterwards so
/// the best surviving word has weight one, even at low temperature.
pub fn local(sc: *Scope, part: *const model.HeadPart, scores: A, mask: A, temp: A, u: A) !struct { mass: A, sent: A } {
    const cols = part.hi - part.lo;
    const real = if (cols == part.rows) scores else try sc.slice(scores, 1, 0, cols);
    const floor = try sc.sub(try sc.max(real, 1, true), try sc.f(@log(50.0)));
    var row = try sc.where(try sc.op2(mlx.mlx_greater_equal, real, floor), real, try sc.f(-inf));
    if (mask.ctx != null) row = try sc.where(mask, try sc.f(-inf), row);
    const top = try sc.max(row, 1, true);
    const base = try sc.op2(mlx.mlx_maximum, top, try sc.f(-std.math.floatMax(f32)));
    const mass = try sc.op1(mlx.mlx_exp, try sc.div(try sc.sub(row, base), temp));
    const pick = try sampled.byMass(sc, mass, u, 1);
    const id = try sc.astype(try sc.add(pick.col, try sc.i(ci(part.lo))), .float32);
    return .{ .mass = mass, .sent = try sc.concat(&.{ base, pick.total, id, try sc.takeAlong(mass, pick.col, 1) }, 1) };
}

/// Both ranks rescale against the same peak. Keep the multiplier for
/// this rank's whole row so a refusal needs no further normalization.
pub fn join(sc: *Scope, left: A, right: A, temp: A, u: A, rank: usize) !A {
    const top = try sc.op2(mlx.mlx_maximum, try sc.slice(left, 1, 0, 1), try sc.slice(right, 1, 0, 1));
    var scale: [2]A = undefined;
    var weight: [2]A = undefined;
    for ([_]A{ left, right }, &scale, &weight) |a, *f, *w| {
        f.* = try sc.op1(mlx.mlx_exp, try sc.div(try sc.sub(try sc.slice(a, 1, 0, 1), top), temp));
        w.* = try sc.mul(try sc.slice(a, 1, 1, 2), f.*);
    }
    const total = try sc.add(weight[0], weight[1]);
    const take0 = try sc.op2(mlx.mlx_less, try sc.mul(u, total), weight[0]);
    const winner = try sc.where(take0, try sc.slice(left, 1, 2, 4), try sc.slice(right, 1, 2, 4));
    const denom = try sc.op2(mlx.mlx_maximum, total, try sc.f(1));
    const q = try sc.mul(try sc.slice(winner, 1, 1, 2), try sc.div(try sc.where(take0, scale[0], scale[1]), denom));
    return sc.concat(&.{ try sc.slice(winner, 1, 0, 1), q, try sc.div(scale[rank], denom) }, 1);
}

pub const Chain = struct {
    s: *Store,
    part: *const model.HeadPart,
    lanes: A,
    temp: A,
    mask: A,
    next: A,
    prev: A = none,
    meta: [round.max_drafts]A = undefined,

    pub fn init(sc: *Scope, plan: *const Plan, part: *const model.HeadPart) !Chain {
        const s = plan.store;
        return .{ .s = s, .part = part, .lanes = try sc.ints(s.lanes[0..s.n], &.{ci(s.n)}), .temp = try column(sc, s.temps[0..s.n]), .mask = try plan.mask(sc, part), .next = plan.next };
    }

    fn coins(c: *const Chain, sc: *Scope, k: usize, purpose: Purpose) !A {
        if (c.next.ctx != null) {
            const j = 2 * k + @as(usize, @intFromBool(purpose == .shard));
            return sc.slice(c.next, 1, j, j + 1);
        }
        var values: [slots]f32 = undefined;
        for (c.s.keys[0..c.s.n], 0..) |key, i| values[i] = key.unit(k, purpose);
        return column(sc, values[0..c.s.n]);
    }

    /// The greedy triple is still the first part of the only gather at k.
    pub fn exchange(c: *Chain, sc: *Scope, k: usize, g: A, row: A, base: A, bias: A, gather: *const fn (A) anyerror!A) !A {
        const n: usize = @intCast(mlx.getShape(g)[0]);
        const m = c.s.n;
        const scores = if (k == 0) try sc.take(row, c.lanes, 0) else try sc.add(try sc.take(base, c.lanes, 0), try sc.slice(bias, 0, n, n + m));
        const half = try local(sc, c.part, scores, c.mask, c.temp, try c.coins(sc, k, .proposal));
        model.hold(&c.s.mass[k], half.mass);
        const packet = try sc.concat(&.{ try sc.reshape(g, &.{ 1, -1 }), try sc.reshape(half.sent, &.{ 1, -1 }) }, 1);
        // Cross from the link stream once before G and D read different
        // slices. Two direct consumers can each induce an MLX fence wait.
        const all = (try sc.beside(packet, try sc.keep(try gather(packet))))[1];
        const both = try sc.reshape(try sc.slice(all, 1, 3 * n, 3 * n + 4 * m), &.{ ci(2 * m), 4 });
        c.meta[k] = try join(sc, try sc.slice(both, 0, 0, m), try sc.slice(both, 0, m, 2 * m), c.temp, try c.coins(sc, k, .shard), c.part.lo / c.part.rows);
        c.prev = try sc.astype(try sc.reshape(try sc.slice(c.meta[k], 1, 0, 1), &.{ci(m)}), .int32);
        return sc.slice(all, 1, 0, 3 * n);
    }

    pub fn finish(c: *Chain, sc: *Scope, greedy: A, width: usize) !A {
        const info = try sc.concat(c.meta[0..width], 1);
        const result = try sc.concat(&.{ try sc.reshape(greedy, &.{-1}), try sc.reshape(info, &.{-1}) }, 0);
        c.s.offset = mlx.mlx_array_size(greedy);
        c.s.width = width;
        model.hold(&c.s.picked, result);
        return result;
    }
};

pub const Work = struct {
    early: Store = .{},
    late: Store = .{},
    verify: Verify = .{},
    mask: A = none,

    /// Only for different masks in one group. A shared mask broadcasts directly.
    pub fn masks(w: *Work, sc: *Scope, fs: anytype, blocks: []const @import("batch.zig").Block, vocab: usize) !A {
        var rows: [slots]A = undefined;
        const empty = try sc.zeros(&.{ci(vocab)}, .bool_);
        for (fs, blocks, 0..) |*f, b, j| {
            const a: A = .{ .ctx = f.suppress_mask.ctx };
            rows[j] = try sc.broadcast(if (a.ctx == null) empty else a, &.{ ci(b.ids.len), ci(vocab) });
        }
        model.hold(&w.mask, try sc.concat(rows[0..fs.len], 0));
        return w.mask;
    }

    pub fn clear(w: *Work) void {
        w.early.clear();
        w.late.clear();
        w.verify.clear();
        model.hold(&w.mask, none);
    }
};

const header = 3 + 2 * sampled.tries;
pub const stride = header + 1;

/// One entry per drawn block, in verify order. All other rows are still
/// settled by sampled.zig. This also leaves its filtered fallback intact.
pub const Verify = struct {
    const Block = struct { src: Source, at: usize, n: usize };
    blocks: [slots]Block = undefined,
    count: usize = 0,
    ids: [max_rows]u32 = @splat(0),
    mass: A = none,
    joined: A = none,
    /// Unchanged single lane, no late rows, cap or stop cut.
    gpu: bool = false,
    fused: ?*const Fused = null,
    odds: A = none,

    pub fn clear(v: *Verify) void {
        model.hold(&v.mass, none);
        model.hold(&v.joined, none);
        model.hold(&v.odds, none);
    }

    /// Called only after *all* decisions on greedy confidence and row
    /// budgets are final. Empty support at k ends the chain there.
    pub fn offer(v: *Verify, src: Source, at: usize, drafts: []u32, law: *sampled.Law) !u32 {
        var n: usize = 0;
        for (drafts, 0..) |*id, k| {
            const info = try src.data(k);
            if (info[1] == 0) break;
            id.* = @intFromFloat(info[0]);
            v.ids[at + k] = id.*;
            n += 1;
        }
        law.seed = src.store.keys[src.i].stream(n, .bonus);
        if (n == 0 or n != drafts.len) v.gpu = false;
        if (n != 0) {
            v.blocks[v.count] = .{ .src = src, .at = at, .n = n };
            v.count += 1;
        }
        return @intCast(n);
    }

    /// One extra number on each row of the first target gather, the
    /// draft's local weight. Only its owning rank's value is read. Half.mass
    /// already excludes suppressed ids, including on an entirely empty half.
    pub fn packet(v: *Verify, sc: *Scope, part: *const model.HeadPart, half: sampled.Half, n: usize) !A {
        var ids: [max_rows]i32 = undefined;
        for (v.ids[0..n], 0..) |id, i| ids[i] = if (id >= part.lo and id < part.hi) ci(id - part.lo) else 0;
        const picked = try sc.takeAlong(half.mass, try sc.ints(ids[0..n], &.{ ci(n), 1 }), 1);
        return sc.concat(&.{ half.sent, picked }, 1);
    }

    pub fn exchange(v: *Verify, sc: *Scope, part: *const model.HeadPart, half: sampled.Half, n: usize, gather: *const fn (A) anyerror!A) !A {
        const sent = try v.packet(sc, part, half, n);
        const both = try sc.keep(try gather(sent));
        const all = if (v.lone(n)) (try sc.beside(sent, both))[1] else both;
        model.hold(&v.mass, half.mass);
        model.hold(&v.joined, all);
        return sc.slice(all, 1, 0, header);
    }

    // Even a group with one drawing request has at least one more row.
    fn lone(v: *const Verify, rows: usize) bool {
        return v.blocks[0].n + 1 == rows;
    }

    /// The two ways of settling a lone request use the target draw's
    /// scales. Repeating exp on the CPU can change the last bit of p.
    /// Groups keep their original arithmetic and residual packets.
    pub fn finish(v: *Verify, sc: *Scope, part: *const model.HeadPart, draw: *const sampled.Drawn, best: A, rows: usize, gather: *const fn (A) anyerror!A) !A {
        if (!v.lone(rows)) return best;
        if (v.gpu and v.fused != null) return v.settleFused(sc, part, draw, best, gather);
        const b = v.blocks[0];
        std.debug.assert(v.count == 1 and b.n + 1 == rows);
        var owner: [round.max_drafts]i32 = undefined;
        var q: [round.max_drafts]f32 = undefined;
        for (0..b.n) |k| {
            owner[k] = ci(v.ids[k] / part.rows * rows + k);
            q[k] = (try b.src.data(k))[1];
        }
        const ix = try sc.ints(owner[0..b.n], &.{ci(b.n)});
        const factors = try sc.reshape(try sc.div(draw.scale, draw.total), &.{ ci(2 * rows), 1 });
        const mine = part.lo / part.rows * rows;
        const weight = try sc.take(try sc.slice(v.joined, 1, header, stride), ix, 0);
        const p = try sc.mul(weight, try sc.take(factors, ix, 0));
        const ratio = try sc.div(p, try column(sc, q[0..b.n]));
        model.hold(&v.odds, try sc.concat(&.{ ratio, try sc.slice(factors, 0, mine, mine + b.n) }, 1));
        if (v.gpu) return v.settleGpu(sc, part, best, gather);
        return sc.after(best, v.odds);
    }

    // The residual gather depends on target normalization and acceptance
    // only. The ordinary draw is first needed by the reader of that gather.
    fn settleFused(v: *const Verify, sc: *Scope, part: *const model.HeadPart, draw: *const sampled.Drawn, best: A, gather: *const fn (A) anyerror!A) !A {
        const b = v.blocks[0];
        const s = b.src.store;
        std.debug.assert(v.gpu and v.count == 1 and s.n == 1 and b.at == 0 and b.n <= 5 and stride == 12);
        const key = s.keys[0];
        var table: [5]Fused.Choice = undefined;
        for (0..b.n) |k| {
            const meta = try b.src.data(k);
            const owner = v.ids[k] / part.rows * (b.n + 1) + k;
            table[k] = .{ @floatFromInt(owner), key.unit(k, .keep), meta[1], meta[2], key.unit(k, .residual), key.unit(k, .residual_shard) };
        }
        return v.fused.?.settleGpu(sc, part.lo, v.mass, s.mass[0..b.n], table[0..b.n], v.joined, draw.scale, draw.total, best, v.ids[0 .. b.n + 1], gather);
    }

    /// A solo block from a single ahead lane. The first refusal selects
    /// BOTH halves' residual rows. Even a bonus sends the same small packet,
    /// using a safe dummy row. Nothing on the link depends on a host read.
    fn settleGpu(v: *const Verify, sc: *Scope, part: *const model.HeadPart, best: A, gather: *const fn (A) anyerror!A) !A {
        const b = v.blocks[0];
        const s = b.src.store;
        std.debug.assert(s.n == 1 and b.at == 0 and b.n > 0 and v.odds.ctx != null);
        const key = s.keys[0];
        var keep: [round.max_drafts]f32 = undefined;
        var choices: [round.max_drafts][3]f32 = undefined;
        for (0..b.n) |k| {
            keep[k] = key.unit(k, .keep);
            choices[k] = .{ (try b.src.data(k))[2], key.unit(k, .residual), key.unit(k, .residual_shard) };
        }
        const stays = try sc.op2(mlx.mlx_less, try column(sc, keep[0..b.n]), try sc.slice(v.odds, 1, 0, 1));
        const flags = try sc.concat(&.{ try sc.op1(mlx.mlx_logical_not, stays), try sc.ones(&.{ 1, 1 }, .bool_) }, 0);
        const first = try sc.astype(try sc.reduce(mlx.mlx_argmax_axis, flags, 0, false), .int32);
        const ix = try sc.op2(mlx.mlx_minimum, first, try sc.i(ci(b.n - 1)));
        const table = try sc.keep(mlx.mlx_array_new_data(&choices, &.{ ci(b.n), 3 }, 2, .float32));
        const choice = try sc.take(table, ix, 0);
        const ps = try sc.take(try sc.slice(v.odds, 1, 1, 2), ix, 0);
        const p = try sc.mul(try sc.take(v.mass, ix, 0), ps);
        const q = try sc.mul(try sc.take(try sc.concat(s.mass[0..b.n], 0), ix, 0), try sc.slice(choice, 1, 0, 1));
        const sent = try residual(sc, part, p, q, try sc.slice(choice, 1, 1, 2));
        const all = (try sc.beside(sent, try sc.keep(try gather(sent))))[1];
        const left = try sc.slice(all, 0, 0, 1);
        const right = try sc.slice(all, 0, 1, 2);
        const a = try sc.slice(left, 1, 0, 1);
        const total = try sc.add(a, try sc.slice(right, 1, 0, 1));
        const u = try sc.slice(choice, 1, 2, 3);
        const from = try sc.where(try sc.op2(mlx.mlx_less, try sc.mul(u, total), a), left, right);
        const id = try sc.astype(try sc.slice(from, 1, 1, 2), .int32);
        // Keep ordinary picks past the refusal, on an empty residual and at
        // the bonus. freeAfter and the host both run kept on these words.
        const at = try sc.arange(0, b.n + 1);
        const nonempty = try sc.op2(mlx.mlx_greater, total, try sc.f(0));
        const use = try sc.op2(mlx.mlx_logical_and, try sc.op2(mlx.mlx_equal, at, ix), try sc.reshape(nonempty, &.{1}));
        const rest = try sc.where(use, try sc.reshape(id, &.{1}), best);
        const words = try sc.where(try sc.op2(mlx.mlx_less, at, first), try sc.ints(@ptrCast(v.ids[0 .. b.n + 1]), &.{ci(b.n + 1)}), rest);
        return sc.where(try sc.op2(mlx.mlx_greater_equal, try sc.reshape(total, &.{1}), try sc.f(0)), words, try sc.i(sampled.invalid));
    }

    /// Called behind the ordinary read of all target picks. Accepted
    /// drafts replace those picks. A fully accepted block keeps its bonus.
    pub fn settle(v: *Verify, sc: *Scope, part: *const model.HeadPart, words: []i32, gather: *const fn (A) anyerror!A) !usize {
        const data = mlx.mlx_array_data_float32(if (v.odds.ctx != null) v.odds else v.joined) orelse return error.NoData;
        var rejected: Refused = .{};
        for (v.blocks[0..v.count]) |b| {
            const s = b.src.store;
            const i = b.src.i;
            for (0..b.n) |k| {
                const at = b.at + k;
                const q = try b.src.data(k);
                const odds = if (v.odds.ctx != null) data[2 * k ..][0..2].* else blk: {
                    const target = probability(data[at * stride ..][0..stride], data[(at + words.len) * stride ..][0..stride], s.temps[i], v.ids[at] / part.rows, part.lo / part.rows);
                    break :blk [2]f32{ target.p / q[1], target.factor };
                };
                if (accept(s.keys[i], k, odds[0])) {
                    words[at] = @intCast(v.ids[at]);
                } else {
                    try rejected.add(sc, at, s.mass[k], i, odds[1], q[2], s.keys[i], k);
                    break;
                }
            }
        }
        if (rejected.n == 0) return 0;
        const all = try sc.keep(try gather(try rejected.packet(sc, part, v.mass, v.fused)));
        try model.evalAll(&.{all});
        try rejected.apply(all, words);
        return rejected.n;
    }
};

pub fn probability(a: *const [stride]f32, b: *const [stride]f32, temp: f32, owner: usize, rank: usize) struct { p: f32, factor: f32 } {
    const top = @max(a[0], b[0]);
    const scale = [2]f32{ @exp((a[0] - top) / temp), @exp((b[0] - top) / temp) };
    const total = a[2] * scale[0] + b[2] * scale[1];
    const weight = if (owner == 0) a[header] else b[header];
    return .{ .p = weight * (scale[owner] / total), .factor = scale[rank] / total };
}

pub fn accept(key: Key, k: usize, ratio: f32) bool {
    return key.unit(k, .keep) < ratio;
}

/// Only the first refusal of each slot enters this conditional collective.
const Refused = struct {
    n: usize = 0,
    rows: [slots]i32 = undefined,
    q: [slots]A = undefined,
    ps: [slots]f32 = undefined,
    qs: [slots]f32 = undefined,
    u: [slots]f32 = undefined,
    shard: [slots]f32 = undefined,

    pub fn add(r: *Refused, sc: *Scope, at: usize, mass: A, lane: usize, ps: f32, qs: f32, key: Key, k: usize) !void {
        const j = r.n;
        r.rows[j] = ci(at);
        r.q[j] = try sc.slice(mass, 0, lane, lane + 1);
        r.ps[j] = ps;
        r.qs[j] = qs;
        r.u[j] = key.unit(k, .residual);
        r.shard[j] = key.unit(k, .residual_shard);
        r.n += 1;
    }

    pub fn packet(r: *const Refused, sc: *Scope, part: *const model.HeadPart, mass: A, fused: ?*const Fused) !A {
        const n = r.n;
        const q = try sc.concat(r.q[0..n], 0);
        if (fused) |f| {
            var data: [slots]Fused.Choice = undefined;
            for (0..n) |i| data[i] = .{ @floatFromInt(r.rows[i]), r.ps[i], 0, r.qs[i], r.u[i], r.shard[i] };
            return f.hostPacket(sc, part.lo, mass, q, data[0..n]);
        }
        const p = try sc.take(mass, try sc.ints(r.rows[0..n], &.{ci(n)}), 0);
        return residual(sc, part, try sc.mul(p, try column(sc, r.ps[0..n])), try sc.mul(q, try column(sc, r.qs[0..n])), try column(sc, r.u[0..n]));
    }

    pub fn apply(r: *const Refused, all: A, words: []i32) !void {
        const p = mlx.mlx_array_data_float32(all) orelse return error.NoData;
        for (0..r.n) |j| {
            const a = p[2 * j ..][0..2].*;
            const b = p[2 * (r.n + j) ..][0..2].*;
            // p = q but for rounding: nothing is left over, and the row keeps the model's own pick.
            if (a[0] + b[0] == 0) continue;
            words[@intCast(r.rows[j])] = try replacement(a, b, r.shard[j]);
        }
    }
};

pub fn residual(sc: *Scope, part: *const model.HeadPart, p: A, q: A, u: A) !A {
    const more = try sc.op2(mlx.mlx_maximum, try sc.sub(p, q), try sc.f(0));
    const pick = try sampled.byMass(sc, more, u, 1);
    const id = try sc.astype(try sc.add(pick.col, try sc.i(ci(part.lo))), .float32);
    return sc.concat(&.{ pick.total, id }, 1);
}

pub fn replacement(a: [2]f32, b: [2]f32, u: f32) !i32 {
    const total = a[0] + b[0];
    if (!(total > 0)) return error.EmptyResidual;
    return @intFromFloat(if (u * total < a[0]) a[1] else b[1]);
}

test "dsv41_tp drawn: a refusal with nothing left over keeps the model's own pick, a number that is none fails" {
    var r: Refused = .{ .n = 2 };
    r.rows[0..2].* = .{ 1, 3 };
    r.shard[0..2].* = .{ 0.5, 0.5 };
    var words = [_]i32{ 10, 11, 12, 13 };
    // rank 0's (mass, word) of both rows, then rank 1's
    var both = [_]f32{ 0, 7, 0.25, 8, 0, 9, 0, 9 };
    const shape = [_]c_int{ 4, 2 };
    const all = mlx.mlx_array_new_data(&both, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(all);
    try r.apply(all, &words);
    try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, 8 }, &words);
    both[0] = std.math.nan(f32);
    const bad = mlx.mlx_array_new_data(&both, &shape, 2, .float32);
    defer _ = mlx.mlx_array_free(bad);
    try std.testing.expectError(error.EmptyResidual, r.apply(bad, &words));
}
