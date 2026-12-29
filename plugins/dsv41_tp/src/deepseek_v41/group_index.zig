//! The index work of many users' step, a kind of launch at a time: all pool steps, all key appends, all scores, then all picks. The same launches one
//! user after the other leave the GPU waiting at each user's chain of four. Same words. Plain steps and rounds with drafts of `least` users and more, and the layers of their next step begun early.

const std = @import("std");
const kit = @import("mlx_serve");
const mlx = kit.mlx;
const dsv41 = @import("deepseek_v41.zig");
const batch = @import("batch.zig");
const dkern = @import("decode/decode.zig");

const A = mlx.mlx_array;
const none: A = .{ .ctx = null };
const Scope = dsv41.Scope;
const Model = dsv41.Dsv41Model;
const State = dsv41.State;
const attn = dkern.attn;
const idx = dkern.idx_score;
const topk = dkern.topk;

/// The fewest users: 8, 16 and 32 were measured, fewer were not.
pub const least = 8;
const most_rows: usize = batch.max_rows;

var setting = false;
/// For tests: the layers whose index work went this way.
pub var ran: u32 = 0;

/// The load turns it on.
pub fn set(to: bool) void {
    setting = to;
    ran = 0;
}

pub fn serves(slots: usize) bool {
    return setting and slots >= least;
}

fn dim(x: A, axis: usize) usize {
    return @intCast(mlx.getShape(x)[axis]);
}

/// The readers of any of `xs` wait for the launches that make all of them. Arrays that are not there stay so.
fn behind(sc: *Scope, xs: []const *A) !void {
    var there: [2 * most_rows]A = undefined;
    var n: usize = 0;
    for (xs) |x| if (x.ctx != null) {
        there[n] = x.*;
        n += 1;
    };
    if (n < 2) return;
    const iv = mlx.mlx_vector_array_new_data(&there, n);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_depends(&ov, iv, iv));
    n = 0;
    for (xs) |x| if (x.ctx != null) {
        var o = mlx.mlx_array_new();
        x.* = try sc.res(mlx.mlx_vector_array_get(&o, ov, n), &o);
        n += 1;
    };
}

/// `behind` for the states' own handles.
fn cachesBehind(sc: *Scope, xs: []const *A) !void {
    var now: [2 * most_rows]A = undefined;
    var at: [2 * most_rows]*A = undefined;
    for (xs, now[0..xs.len], at[0..xs.len]) |x, *y, *p| {
        y.* = x.*;
        p.* = y;
    }
    try behind(sc, at[0..xs.len]);
    for (xs, now[0..xs.len]) |x, y| dsv41.hold(x, y);
}

/// A user's rows in a step: rows lo..lo + n, at positions p0..
const User = struct { lo: usize, n: usize, p0: usize };

const Layer = struct {
    sc: *Scope,
    m: *Model,
    b: *batch.Step,
    li: usize,
    all: *const dsv41.FusedRows,
    users: []const User,
    g: topk.Geom,
    ratio: usize,

    fn state(l: *const Layer, u: User) *State {
        return l.b.states[u.lo];
    }

    fn cache(l: *const Layer, u: User) *dsv41.LState {
        return &l.state(u).layers[l.li];
    }

    /// The keys this layer reads: its own, or those of the latest layer that has some.
    fn keysOf(l: *const Layer, u: User) *dsv41.Rows {
        return &l.state(u).layers[l.m.latest(l.li, Model.isOwner)].idx_k.?;
    }

    fn seen(l: *const Layer, p: usize) usize {
        return (p + 1) / l.ratio;
    }

    /// Whether the index kernels take every row of this layer, none of them long enough for candidate blocks: decided before any state moves.
    fn indexServes(l: *const Layer) bool {
        const q = l.all.iq orelse return false;
        const w = l.all.iw orelse return false;
        for (l.users) |u| if (l.seen(u.p0 + u.n - 1) > @min(l.g.kb * l.g.bs, topk.registers(&l.m.dec.topk)) or l.keysOf(u).dtype != .bfloat16) return false;
        for (l.b.cands[0..l.b.states.len]) |c| if (c.ctx != null) return false;
        const qt = mlx.mlx_array_dtype(q);
        return (qt == .float32 or qt == .bfloat16) and mlx.mlx_array_dtype(w) == .bfloat16 and mlx.getShape(q).len == 3 and dim(q, 1) == idx.heads and dim(q, 2) == idx.channels and l.g.k <= 1024;
    }

    /// A pool step for each user. False, with nothing moved: the kernel declines.
    fn pools(l: *const Layer, out: []idx.Pooled) !bool {
        const comp = l.all.comp orelse return false;
        for (l.users, out) |u, *p| {
            const ls = l.cache(u);
            p.* = try idx.pool(l.sc, l.m, &l.m.dec.idx_score, l.li, try l.sc.slice(comp, 0, u.lo, u.lo + u.n), ls.pend_kv, ls.pend_gate, u.p0) orelse return false;
        }
        return true;
    }

    /// The states take what `pools` made. A verify first notes what a rewind needs.
    fn takePooled(l: *const Layer, made: []idx.Pooled) !void {
        for (l.users, made) |u, *p| {
            const ls = l.cache(u);
            if (l.state(u).verify) |*v| {
                v.mark(l.li, 0, ls);
                if (l.ratio == 2 and u.n > 1) try v.markPooled(l.sc, l.li, try l.sc.slice(l.all.comp.?, 0, u.lo, u.lo + u.n));
            }
            if (l.ratio == 1) continue;
            dsv41.hold(&ls.pend_kv, p.pend_kv);
            dsv41.hold(&ls.pend_gate, p.pend_gate);
        }
        var at: [2 * most_rows]*A = undefined;
        for (made, 0..) |*p, i| at[2 * i ..][0..2].* = .{ &p.comp, &p.idx_k };
        try behind(l.sc, at[0 .. 2 * made.len]);
        for (l.users, made, 0..) |u, p, i| {
            const ls = l.cache(u);
            if (p.idx_k.ctx != null) try ls.idx_k.?.append(p.idx_k, l.sc.s);
            if (p.comp.ctx != null) try ls.comp.?.append(p.comp, l.sc.s);
            at[2 * i ..][0..2].* = .{ &ls.comp.?.buf, &ls.idx_k.?.buf };
        }
        try cachesBehind(l.sc, at[0 .. 2 * made.len]);
    }

    /// The picks of the `n` rows from `k` on are `x`.
    fn keep(l: *const Layer, k: usize, n: usize, x: A) !void {
        const b = l.b;
        for (k..k + n, 0..) |r, i| {
            dsv41.hold(&b.topks[r], if (n == 1 or x.ctx == null) x else try l.sc.slice(x, 0, i, i + 1));
            dsv41.hold(&b.lists[r], none);
        }
        dsv41.hold(&b.lists[k], x);
    }

    fn picks(l: *const Layer) !void {
        const Run = struct { lo: usize, n: usize, p0: usize, x: A };
        var runs: [most_rows]Run = undefined;
        var n: usize = 0;
        const sc = l.sc;
        for (l.users) |u| {
            var i: usize = 0;
            while (i < u.n) {
                const p0 = u.p0 + i;
                const rows = dsv41.picksRun(l.g, l.ratio, p0, u.n - i);
                const lo = u.lo + i;
                i += rows;
                const nb = (p0 + rows) / l.ratio;
                if (nb == 0) {
                    try l.keep(lo, rows, none);
                    continue;
                }
                if (try topk.reachPicks(sc, l.g, &l.m.dec.topk, rows, nb, p0, l.ratio)) |x| {
                    try l.keep(lo, rows, x);
                    continue;
                }
                const keys = try sc.keep(try l.keysOf(u).view(nb, sc.s));
                const x = try idx.scores(sc, &l.m.dec.idx_score, try sc.slice(l.all.iq.?, 0, lo, lo + rows), try sc.slice(l.all.iw.?, 0, lo, lo + rows), keys, p0, l.ratio, null) orelse return error.Dsv41TpGroupIndex;
                runs[n] = .{ .lo = lo, .n = rows, .p0 = p0, .x = x };
                n += 1;
            }
        }
        var at: [most_rows]*A = undefined;
        for (runs[0..n], at[0..n]) |*r, *x| x.* = &r.x;
        try behind(sc, at[0..n]);
        for (runs[0..n]) |*r| {
            const out = try topk.select(sc, l.m, &l.m.dec.topk, .{ .scores = r.x, .p0 = r.p0, .ratio = l.ratio }) orelse return error.Dsv41TpGroupIndex;
            r.x = out.picks;
        }
        try behind(sc, at[0..n]);
        for (runs[0..n]) |r| try l.keep(r.lo, r.n, r.x);
    }
};

/// What the step's rows read in layer `li`: its pool steps, index picks and window writes, `all` their projections. False, with nothing moved: the
/// step's own loop does it.
pub fn reads(sc: *Scope, m: *Model, b: *batch.Step, li: usize, all: *const dsv41.FusedRows, out: []dsv41.FusedReads) !bool {
    if (!serves(b.slots) or !mlx.streamIsGpu(sc.s) or !kit.mlx_device.naxAvailable()) return false;
    var buf: [most_rows]User = undefined;
    const users = usersOf(b, &buf);
    const ly = &m.layers[li];
    const l: Layer = .{ .sc = sc, .m = m, .b = b, .li = li, .all = all, .users = users, .g = .of(m), .ratio = @max(ly.ratio, 1) };
    // A layer that pools without an index is one the pool kernel declines.
    if (ly.comp != null and ly.idx == null) return false;
    if (ly.idx != null and !l.indexServes()) return false;
    var made: [most_rows]idx.Pooled = undefined;
    if (ly.comp != null and !try l.pools(made[0..users.len])) return false;

    // From here on states move.
    if (ly.comp != null) try l.takePooled(made[0..users.len]);
    if (ly.idx != null) {
        try l.picks();
        ran +%= 1;
    }
    const latents = if (ly.ratio > 0) m.latest(li, Model.isKvSource) else 0;
    for (users) |u| {
        for (0..u.n) |r| {
            const rd = &out[u.lo + r];
            rd.* = .{ .fresh = null };
            if (ly.ratio == 0) continue;
            rd.topk = b.topks[u.lo + r];
            const n = l.seen(u.p0 + r);
            if (n > 0 and rd.topk.ctx != null) rd.comp = try sc.keep(try l.state(u).layers[latents].comp.?.view(n, sc.s));
        }
        const list = b.lists[u.lo];
        if (ly.ratio > 0 and list.ctx != null and dim(list, 0) == u.n) out[u.lo].list = list;
        try l.cache(u).win.write(try sc.slice(all.kv, 0, u.lo, u.lo + u.n), u.p0, sc.s);
    }
    return true;
}

fn usersOf(b: *const batch.Step, buf: []User) []const User {
    var n: usize = 0;
    var k: usize = 0;
    while (k < b.states.len) : (n += 1) {
        const rows = if (b.states[k].verify) |v| v.rows else 1;
        buf[n] = .{ .lo = k, .n = rows, .p0 = b.at[k] };
        k += rows;
    }
    return buf[0..n];
}

test "dsv41_tp group index: 8 users and more, and none with the setting off" {
    defer set(false);
    for ([_]bool{ false, true }) |x| {
        set(x);
        for (1..batch.max_states + 1) |n| try std.testing.expectEqual(x and n >= 8, serves(n));
    }
}
