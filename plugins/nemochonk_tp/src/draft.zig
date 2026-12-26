//! Draft rounds of the MTP head (`abi.NativeDrafter`) for one request or several, on one Mac or a tensor pair. A round
//! drafts, reads the drafts through the trunk and keeps those the trunk agrees with, in one graph and one evaluation.
//! Every rank runs the same round: the picks come from gathered words, the draft count from what the host sent both. A
//! sampled draft is drawn on every rank from the same seed and scores, so the ranks need the same GPU.
const std = @import("std");
const abi = @import("mlx_serve").abi.plugin;
const mlx = @import("mlx_serve").mlx;
const log = @import("mlx_serve").log;
const Scope = @import("mlx_serve").mlx_scope.Scope;
const qmatmulBits = @import("mlx_serve").blocks.linear.qmatmul.qmatmulBits;
const rounds = @import("mlx_serve").spec.rounds;
const plugin = @import("../plugin.zig");
const dsa = @import("dsa.zig");
const head_cache = @import("head_cache.zig");
const mtp = @import("mtp.zig");
const prompt_kernels = @import("prompt_kernels.zig");
const weights = @import("weights.zig");
const submit = @import("tp.zig").submit;

const Array = mlx.mlx_array;
const Model = plugin.Model;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

/// Requests one round takes.
pub const MAX_LANES = 16;
/// Rows a round of several requests reads: past them a step leaves the narrow kernels.
const GROUP_ROWS = 32;
const MAX_ROWS = abi.max_round_tokens;
const MAX_DEPTH = 8;
/// Tokens of a rank's vocabulary that the coarse output layer hands to the exact one.
const SHORTLIST = 16;
/// Entries a request may owe the head before they are fed without a draft.
const MAX_OWED = 32;
/// A forward of more rows feeds the head at once: its hidden rows would otherwise stay in memory.
const KEEP_ROWS = 32;

/// Hidden rows `[N, H]` of one forward, held while a request still owes some of them to the head.
const Base = struct {
    a: Array,
    refs: u32 = 1,

    /// Takes `a`'s handle.
    fn make(a: Array) !*Base {
        const b = gpa.create(Base) catch |e| {
            _ = mlx.mlx_array_free(a);
            return e;
        };
        b.* = .{ .a = a };
        return b;
    }

    fn drop(b: *Base) void {
        b.refs -= 1;
        if (b.refs != 0) return;
        _ = mlx.mlx_array_free(b.a);
        gpa.destroy(b);
    }
};

const Rows = struct {
    base: *Base,
    lo: u32,
    n: u32,

    fn hold(r: Rows) Rows {
        r.base.refs += 1;
        return r;
    }
};

const Ids = union(enum) {
    known: [MAX_ROWS]u32,
    /// `[n]`, possibly not evaluated yet.
    lazy: Array,

    fn of(words: []const u32) Ids {
        var out: Ids = .{ .known = undefined };
        @memcpy(out.known[0..words.len], words);
        return out;
    }
};

/// Rows of the head's history that it has not read yet: a token beside the trunk's hidden row before it.
const Owed = struct {
    h: Rows,
    ids: Ids,

    fn drop(o: Owed) void {
        o.h.base.drop();
        if (o.ids == .lazy) _ = mlx.mlx_array_free(o.ids.lazy);
    }
};

/// How often the draft at each depth is kept, given the ones before it were.
pub const Odds = struct {
    const PRIOR = [MAX_DEPTH]f32{ 0.78, 0.74, 0.7, 0.66, 0.62, 0.58, 0.54, 0.5 };
    const WEIGHT = 4;
    const KEEP = 0.94;
    /// A depth no round reached drifts back to the prior, so it is tried again.
    const DRIFT = 0.99;

    hit: [MAX_DEPTH]f32 = @splat(0),
    seen: [MAX_DEPTH]f32 = @splat(0),

    pub fn at(self: *const Odds, k: usize) f32 {
        return (self.hit[k] + WEIGHT * PRIOR[k]) / (self.seen[k] + WEIGHT);
    }

    pub fn note(self: *Odds, drafted: u32, kept: u32) void {
        for (&self.hit, &self.seen, 0..) |*h, *s, k| {
            const reached = k < drafted and k <= kept;
            const f: f32 = if (reached) KEEP else DRIFT;
            h.* = h.* * f + @as(f32, if (reached and k < kept) 1 else 0);
            s.* = s.* * f + @as(f32, if (reached) 1 else 0);
        }
    }
};

/// One request's side of the head. Head row `i` reads the token at `i + 1` beside the trunk's hidden row at `i`, so with the
/// trunk at `pos` the head's history ends one row short of it and `last` waits for the next token.
const Slot = struct {
    id: u32,
    pos: u64 = 0,
    cache: head_cache.Cache = .{},
    last: ?Rows = null,
    owed: [MAX_OWED]Owed = undefined,
    n_owed: u32 = 0,
    odds: Odds = .{},
    /// Whether its host asks for rounds. `none`: plain steps alone filled `owed`, so the head stops reading along.
    rounds: enum { unknown, some, none } = .unknown,

    fn clearOwed(self: *Slot) void {
        for (self.owed[0..self.n_owed]) |o| o.drop();
        self.n_owed = 0;
    }

    fn setLast(self: *Slot, r: ?Rows) void {
        const old = self.last;
        self.last = if (r) |x| x.hold() else null;
        if (old) |x| x.base.drop();
    }

    /// Forgets the history: the trunk's rows before `pos` were not seen here (a restored prompt), or are gone.
    fn restart(self: *Slot, pos: u64) void {
        self.clearOwed();
        self.setLast(null);
        self.cache.len = 0;
        self.pos = pos;
    }

    fn deinit(self: *Slot) void {
        self.restart(0);
        self.cache.deinit();
    }

    /// Takes `ids`, holds the rows.
    fn owe(self: *Slot, h: Rows, ids: Ids) void {
        std.debug.assert(self.n_owed < MAX_OWED);
        self.owed[self.n_owed] = .{ .h = h.hold(), .ids = ids };
        self.n_owed += 1;
    }
};

/// The LM head's rows of this rank in 3 bits: a draft reads this copy for its shortlist and the stored rows only for that.
const Coarse = struct {
    const BITS = 3;
    const GROUP = 64;
    parts: [3]Array,

    fn build(head: *const weights.Linear, s: mlx.mlx_stream) !?Coarse {
        if (head.w.ctx == null or head.s.ctx != null or mlx.mlx_array_dtype(head.w) != .bfloat16 or !mlx.streamIsGpu(s)) return null;
        const sh = mlx.getShape(head.w); // [V, H]
        if (sh[0] < 2 * SHORTLIST or @mod(sh[1], GROUP) != 0) return null;
        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_quantize(&vec, head.w, .some(GROUP), .some(BITS), "affine", .{}, s));
        var out: Coarse = .{ .parts = @splat(.{}) };
        errdefer out.deinit();
        for (&out.parts, 0..) |*p, i| {
            p.* = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(p, vec, i));
        }
        try mlx.check(mlx.mlx_eval(vec));
        return out;
    }

    fn deinit(self: *Coarse) void {
        for (self.parts) |p| if (p.ctx != null) {
            _ = mlx.mlx_array_free(p);
        };
    }
};

/// Bytes of the 3-bit copy of `rows` rows, for the memory bill.
pub fn coarseBytes(rows: u64, hidden: u64) u64 {
    return rows * (hidden * Coarse.BITS / 8 + 2 * 2 * hidden / Coarse.GROUP);
}

const Lane = struct {
    slot: *Slot,
    cache: abi.Handle,
    p0: u32,
    /// Its drafts come from the head, not from a copy of the context.
    head: bool,
    /// Drafts this request may keep of the round's.
    n: u32,
};

const Round = struct {
    n: u32 = 0,
    /// Rows a request has in the check, its token first.
    rows: u32 = 0,
    ops: *const abi.CacheOps,
    lanes: [MAX_LANES]Lane = undefined,
    ids: [MAX_LANES * MAX_ROWS]u32 = undefined,
    hidden: *Base,

    fn drop(r: *Round) void {
        r.hidden.drop();
    }
};

pub const Drafter = struct {
    slots: std.ArrayList(*Slot) = .empty,
    coarse: ?Coarse = null,
    open: ?Round = null,

    pub fn create(m: *const Model) !*Drafter {
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{ .coarse = try Coarse.build(&m.w.lm_head, m.s) };
        log.info("[nemochonk_tp] drafts: {d} a round, output layer {s}\n", .{ depth(m), if (d.coarse != null) "3-bit" else "as stored" });
        return d;
    }

    pub fn destroy(d: *Drafter) void {
        d.discard();
        for (d.slots.items) |s| {
            s.deinit();
            gpa.destroy(s);
        }
        d.slots.deinit(gpa);
        if (d.coarse) |*c| c.deinit();
        gpa.destroy(d);
    }

    fn find(d: *Drafter, id: u32) ?usize {
        for (d.slots.items, 0..) |s, i| if (s.id == id) return i;
        return null;
    }

    /// The request's side, with a history that ends where its caches do.
    fn at(d: *Drafter, id: u32, pos: u64) !*Slot {
        const s = if (d.find(id)) |i| d.slots.items[i] else blk: {
            const fresh = try gpa.create(Slot);
            errdefer gpa.destroy(fresh);
            fresh.* = .{ .id = id };
            try d.slots.append(gpa, fresh);
            break :blk fresh;
        };
        if (s.pos != pos) s.restart(pos);
        return s;
    }

    /// An open check dies with its requests' histories: their caches hold rows nobody accepted.
    fn discard(d: *Drafter) void {
        if (d.open) |*r| {
            for (r.lanes[0..r.n]) |l| l.slot.restart(0);
            r.drop();
        }
        d.open = null;
    }

    pub fn release(d: *Drafter, id: u32) void {
        const i = d.find(id) orelse return;
        const s = d.slots.items[i];
        if (d.open) |*r| for (r.lanes[0..r.n]) |l| if (l.slot == s) {
            d.discard();
            break;
        };
        _ = d.slots.swapRemove(i);
        s.deinit();
        gpa.destroy(s);
    }

    /// Files what a plain forward ran: `ids` `[slots, rows]` and its normed `hidden` `[slots, rows, H]`.
    pub fn follow(d: *Drafter, sc: *Scope, m: *const Model, f: *const abi.Forward, ids: Array, hidden: Array) !void {
        const n = f.caches.len;
        if (f.slots.len != n) return;
        const sh = mlx.getShape(hidden);
        const rows: u32 = @intCast(sh[1]);
        const flat = try sc.reshape(hidden, &.{ sh[0] * sh[1], sh[2] });
        const words = try sc.reshape(if (mlx.mlx_array_dtype(ids) == .uint32) ids else try sc.astype(ids, .uint32), &.{sh[0] * sh[1]});
        const base = try Base.make(sc.out(flat));
        defer base.drop();
        var late: [MAX_LANES]*Slot = undefined;
        var n_late: usize = 0;
        for (f.slots.slice(), f.positions.slice(), 0..) |id, pos, i| {
            const s = try d.at(id, pos);
            if (s.rounds == .none) {
                s.pos = @as(u64, pos) + rows;
                continue;
            }
            const lo: u32 = @intCast(i * rows);
            if (s.last) |last| s.owe(last, .{ .lazy = sc.out(try sc.slice(words, 0, @intCast(lo), @intCast(lo + 1))) });
            if (rows > 1) s.owe(.{ .base = base, .lo = lo, .n = rows - 1 }, .{ .lazy = sc.out(try sc.slice(words, 0, @intCast(lo + 1), @intCast(lo + rows))) });
            if (rows > KEEP_ROWS) {
                // A copy: a slice would hold the whole chunk's rows.
                const row = try sc.slice(flat, 0, @intCast(lo + rows - 1), @intCast(lo + rows));
                const own = try Base.make(try @import("mlx_serve").mlx_array.materializedOwnedCopy(sc.s, row));
                defer own.drop();
                s.setLast(.{ .base = own, .lo = 0, .n = 1 });
            } else s.setLast(.{ .base = base, .lo = lo + rows - 1, .n = 1 });
            s.pos = @as(u64, pos) + rows;
            if (rows <= KEEP_ROWS) {
                if (s.n_owed + 3 <= MAX_OWED) continue;
                if (s.rounds == .unknown) {
                    s.restart(s.pos);
                    s.cache.deinit();
                    s.rounds = .none;
                    continue;
                }
            }
            if (n_late == late.len) {
                try catchUp(sc, m, late[0..n_late]);
                n_late = 0;
            }
            late[n_late] = s;
            n_late += 1;
        }
        try catchUp(sc, m, late[0..n_late]);
    }
};

fn depth(m: *const Model) u32 {
    return @min(m.mtp.?.mcfg.depth, MAX_DEPTH);
}

/// Feeds the head what the requests owe it and starts the work, so no forward's rows stay behind a graph nobody evaluates.
fn catchUp(sc: *Scope, m: *const Model, slots: []const *Slot) !void {
    if (slots.len == 0) return;
    _ = try feed(sc, m, slots, null);
    var buffers: [2 * MAX_LANES]Array = undefined;
    var n: usize = 0;
    for (slots) |s| for ([_]?Array{ s.cache.k, s.cache.v, if (s.last) |l| l.base.a else null }) |x| if (x) |a| if (a.ctx != null) {
        if (n == buffers.len) {
            try submit(buffers[0..n]);
            n = 0;
        }
        buffers[n] = a;
        n += 1;
    };
    if (n > 0) try submit(buffers[0..n]);
}

/// The head over all rows the requests owe it. With `next`, each one's next token runs too, and its output `[slots, 1, H]`
/// comes back.
fn feed(sc: *Scope, m: *const Model, slots: []const *Slot, next: ?[]const u32) !Array {
    var spans: [MAX_LANES * (MAX_OWED + 1)]Rows = undefined;
    var n_spans: usize = 0;
    var tails: [MAX_LANES]dsa.Tail = undefined;
    var words: std.ArrayList(u32) = .empty;
    defer words.deinit(sc.a);
    var parts: std.ArrayList(Array) = .empty;
    defer parts.deinit(sc.a);
    var total: u32 = 0;
    var n_tails: usize = 0;
    for (slots, 0..) |s, i| {
        const first = total;
        for (s.owed[0..s.n_owed]) |*o| {
            spans[n_spans] = o.h;
            n_spans += 1;
            total += o.h.n;
            switch (o.ids) {
                .known => |*w| try words.appendSlice(sc.a, w[0..o.h.n]),
                .lazy => |x| {
                    try flushWords(sc, &words, &parts);
                    try parts.append(sc.a, x);
                },
            }
        }
        if (next) |t| {
            spans[n_spans] = s.last orelse return error.NoHiddenRow;
            n_spans += 1;
            total += 1;
            try words.append(sc.a, t[i]);
        }
        if (total == first) continue;
        tails[n_tails] = .{ .cache = s.cache.handle(), .first = first, .rows = total - first };
        n_tails += 1;
    }
    if (total == 0) return .{};
    try flushWords(sc, &words, &parts);
    const ids = if (parts.items.len == 1) parts.items[0] else try sc.concat(parts.items, 0);
    const y = try mtp.forwardTails(sc, m, &m.mtp.?, ids, try stack(sc, spans[0..n_spans]), &head_cache.ops, tails[0..n_tails], next != null);
    for (slots) |s| {
        s.clearOwed();
        if (next != null) s.setLast(null);
    }
    return y;
}

fn flushWords(sc: *Scope, words: *std.ArrayList(u32), parts: *std.ArrayList(Array)) !void {
    if (words.items.len == 0) return;
    try parts.append(sc.a, try fromU32(sc, words.items, &.{@intCast(words.items.len)}));
    words.clearRetainingCapacity();
}

fn fromU32(sc: *Scope, words: []const u32, shape: []const c_int) !Array {
    return sc.keep(mlx.mlx_array_new_data(words.ptr, shape.ptr, @intCast(shape.len), .uint32));
}

/// The rows as one `[R, H]`: a view where they lie side by side, one gather where they share a base.
fn stack(sc: *Scope, spans: []Rows) !Array {
    var n: usize = 1;
    var shared = true;
    for (spans[1..]) |r| {
        const prev = &spans[n - 1];
        shared = shared and r.base == spans[0].base;
        if (r.base == prev.base and r.lo == prev.lo + prev.n) prev.n += r.n else {
            spans[n] = r;
            n += 1;
        }
    }
    if (n > 1 and shared) {
        var index: std.ArrayList(i32) = .empty;
        defer index.deinit(sc.a);
        for (spans[0..n]) |r| for (0..r.n) |k| try index.append(sc.a, @intCast(r.lo + k));
        return sc.take(spans[0].base.a, try sc.fromI32(index.items, &.{@intCast(index.items.len)}));
    }
    const parts = try sc.a.alloc(Array, n);
    defer sc.a.free(parts);
    for (spans[0..n], parts) |r, *p| p.* = try sc.slice(r.base.a, 0, @intCast(r.lo), @intCast(r.lo + r.n));
    return if (n == 1) parts[0] else sc.concat(parts, 0);
}

// ── Picks ──

/// Scores `[n, c]` f32 and the vocabulary ids `[n, c]` uint32 they belong to.
const Ranked = struct { scores: Array, ids: Array };

/// This rank's rows of the vocabulary.
fn vocabRows(m: *const Model) c_int {
    return if (m.lm_head_t.ctx != null) mlx.getShape(m.lm_head_t)[1] else mlx.getShape(m.w.lm_head.w)[0];
}

/// This rank's part of the tokens that may never be picked.
fn suppressed(sc: *Scope, m: *const Model, mask: Array) !?Array {
    if (mask.ctx == null) return null;
    const v = vocabRows(m);
    const lo = v * @as(c_int, @intCast(m.rank.group.rank));
    return try sc.slice(mask, 0, lo, lo + v);
}

fn lowest(sc: *Scope, x: Array, where: ?Array) !Array {
    const w = where orelse return x;
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_where(&o, w, try sc.scalarLike(x, -std.math.inf(f32)), x, sc.s), &o);
}

fn argmax(sc: *Scope, x: Array) !Array {
    var o = mlx.mlx_array_new();
    return sc.res(mlx.mlx_argmax_axis(&o, x, 1, true, sc.s), &o);
}

/// Each row's best token of this rank, `[n, 1]`.
fn localBest(sc: *Scope, r: Ranked) !Ranked {
    const best = try argmax(sc, r.scores);
    return .{ .scores = try sc.takeAlong(r.scores, best, 1), .ids = if (r.ids.ctx == null) best else try sc.takeAlong(r.ids, best, 1) };
}

/// Every rank's candidates beside each other, rank 0's first, in one small message. Ids of a vocabulary under 2^24 are exact
/// in f32.
fn exchange(sc: *Scope, m: *const Model, r: Ranked) !Ranked {
    if (!m.rank.active()) return r;
    const sh = mlx.getShape(r.scores);
    const n, const c = .{ sh[0], sh[1] };
    const size: c_int = @intCast(m.rank.group.world_size);
    const offset: f32 = @floatFromInt(vocabRows(m) * @as(c_int, @intCast(m.rank.group.rank)));
    const ids = try sc.addS(try sc.astype(r.ids, .float32), offset);
    const all = try m.rank.gatherRows(sc, try sc.concat(&.{ r.scores, ids }, 1)); // [size * n, 2c]
    const wide = try sc.reshape(try sc.transpose(try sc.reshape(all, &.{ size, n, 2, c }), &.{ 1, 2, 0, 3 }), &.{ n, 2, size * c });
    const half = struct {
        fn of(s: *Scope, x: Array, i: c_int, rows: c_int) !Array {
            return s.reshape(try s.slice(x, 1, i, i + 1), &.{ rows, -1 });
        }
    }.of;
    return .{ .scores = try half(sc, wide, 0, n), .ids = try sc.astype(try half(sc, wide, 1, n), .uint32) };
}

/// The winning token of each row, `[n]` uint32. Equal scores go to the lower id, as an argmax over the whole row does.
fn winner(sc: *Scope, m: *const Model, local: Ranked) !Array {
    const all = try exchange(sc, m, try localBest(sc, local));
    const best = if (m.rank.active()) try sc.takeAlong(all.ids, try argmax(sc, all.scores), 1) else all.ids;
    return sc.reshape(if (mlx.mlx_array_dtype(best) == .uint32) best else try sc.astype(best, .uint32), &.{-1});
}

/// The best tokens of this rank for `rows` `[n, H]`: found on the 3-bit copy, scored on the stored output layer.
fn shortlist(sc: *Scope, m: *const Model, rows: Array, mask: ?Array) !Ranked {
    const n = mlx.getShape(rows)[0];
    const coarse = if (m.drafter.?.coarse) |*c| c else {
        const full = try lowest(sc, try sc.astype(try plugin.projectLmHead(sc, m, rows), .float32), mask);
        const ids = try best16(sc, full);
        return .{ .scores = try sc.takeAlong(full, ids, 1), .ids = ids };
    };
    const w = coarse.parts;
    const rough = try sc.keep(try qmatmulBits(rows, w[0], w[1], w[2], Coarse.BITS, Coarse.GROUP, .affine, sc.s));
    const ids = try best16(sc, try lowest(sc, try sc.astype(rough, .float32), mask));
    const c = mlx.getShape(ids)[1];
    const head = try sc.astype(try sc.take(m.w.lm_head.w, ids), .float32); // [n, c, H]
    const exact = try sc.reshape(try sc.matmul(head, try sc.reshape(try sc.astype(rows, .float32), &.{ n, -1, 1 })), &.{ n, c });
    return .{ .scores = try lowest(sc, exact, if (mask) |x| try sc.take(x, ids) else null), .ids = ids };
}

fn best16(sc: *Scope, scores: Array) !Array {
    const c: c_int = @min(SHORTLIST, mlx.getShape(scores)[1]);
    if (try prompt_kernels.pickTop(sc, scores, c)) |ids| return ids;
    if (c == mlx.getShape(scores)[1]) {
        const all = try sc.reshape(try sc.astype(try sc.arange(0, c, 1), .uint32), &.{ 1, c });
        return sc.broadcast(all, &.{ mlx.getShape(scores)[0], c });
    }
    return sc.slice(try sc.argpartition(try sc.neg(scores), c - 1, 1), 1, 0, c);
}

/// How a request's drafts are drawn: temperature 0 takes the best.
const Law = struct { temperature: f32 = 0, seed: u64 = 0 };

/// One draft of each request, `[n]`, and for sampled requests the law it was drawn from.
const Drawn = struct { ids: Array, law: ?Ranked = null };

fn draw(sc: *Scope, m: *const Model, y: Array, mask: ?Array, laws: []const Law, j: usize) !Drawn {
    const sh = mlx.getShape(y);
    const local = try shortlist(sc, m, try sc.reshape(y, &.{ sh[0], sh[2] }), mask);
    var sampled = false;
    for (laws) |l| sampled = sampled or l.temperature > 0;
    if (!sampled) return .{ .ids = try winner(sc, m, local) };

    const all = try exchange(sc, m, local);
    var picks: [MAX_LANES]Array = undefined;
    var probs: [MAX_LANES]Array = undefined;
    for (laws, 0..) |l, i| {
        const row = try sc.slice(all.scores, 0, @intCast(i), @intCast(i + 1));
        const cold = l.temperature <= 0;
        const logits = if (cold) row else try sc.mulS(row, 1 / l.temperature);
        picks[i] = if (cold) try argmax(sc, row) else blk: {
            var key = mlx.mlx_array_new();
            // The host's seed is one a round: a step of its own for each depth.
            const k = try sc.res(mlx.mlx_random_key(&key, l.seed +% j *% 0x9e3779b97f4a7c15), &key);
            var o = mlx.mlx_array_new();
            break :blk try sc.reshape(try sc.res(mlx.mlx_random_categorical(&o, logits, 1, k, sc.s), &o), &.{ 1, 1 });
        };
        probs[i] = try sc.softmax(logits, 1);
    }
    const n = laws.len;
    const at = if (n == 1) picks[0] else try sc.concat(picks[0..n], 0);
    const ids = if (mlx.mlx_array_dtype(all.ids) == .uint32) all.ids else try sc.astype(all.ids, .uint32);
    return .{
        .ids = try sc.reshape(try sc.takeAlong(ids, at, 1), &.{-1}),
        .law = .{ .scores = if (n == 1) probs[0] else try sc.concat(probs[0..n], 0), .ids = ids },
    };
}

// ── Rounds ──

/// What a request brings to a round, read off its `Forward`.
const Ask = struct {
    t1: u32,
    cap: u32,
    copy: []const u32,
    stops: []const u32,
    law: Law,
    round_ms: []const f32,

    fn of(f: *const abi.Forward) Ask {
        return .{
            .t1 = f.tokens.slice()[0],
            .cap = @min(f.accept_cap, MAX_ROWS - 1),
            .copy = f.draft_ids.slice(),
            .stops = f.stop_ids.slice(),
            .law = .{ .temperature = f.draft_temperature, .seed = f.draft_seed },
            .round_ms = f.round_ms.slice(),
        };
    }
};

/// What a round leaves to read: the tokens it checked `[n, T]`, and the trunk's picks `[n * T]` or its logits.
const Checked = struct {
    round: Round,
    ids: Array,
    read: Array,
    laws: [MAX_DEPTH]?Ranked = @splat(null),
};

/// A copy of the context that agreed far enough back to be offered is mostly kept.
const COPY_ODDS = 0.9;

/// The drafts a round checks for every request: the count with the best expected tokens per ms at the load's own timings,
/// or all it can where none were taken.
pub fn draftCount(asks: []const Ask, odds: []const ?*const Odds, deep: u32) u32 {
    const n: u32 = @intCast(asks.len);
    var reach: [MAX_LANES]u32 = undefined;
    var most: u32 = 0;
    for (asks, odds, reach[0..n]) |a, o, *r| {
        r.* = @min(a.cap, if (a.copy.len > 0) @as(u32, @intCast(@min(a.copy.len, MAX_ROWS - 1))) else if (o != null) deep else 0);
        most = @max(most, r.*);
    }
    if (n > 1) most = @min(most, GROUP_ROWS / n - 1);
    const ms = asks[0].round_ms;
    // The host sized a lone copy and a sampled block itself.
    if (most == 0 or ms.len < 2 or (n == 1 and (asks[0].copy.len > 0 or asks[0].law.temperature > 0))) return most;
    most = @min(most, rounds.MAX_DRAFTS);
    var keep: [rounds.MAX_DRAFTS]f32 = undefined;
    var alive: [MAX_LANES]f32 = @splat(1);
    var before: f32 = @floatFromInt(n);
    for (keep[0..most], 0..) |*p, k| {
        var sum: f32 = 0;
        for (asks, odds, reach[0..n], alive[0..n]) |a, o, r, *x| {
            x.* *= if (k >= r) 0 else if (a.copy.len > 0) COPY_ODDS else o.?.at(k);
            sum += x.*;
        }
        p.* = sum / before;
        before = @max(sum, 1e-6);
    }
    var costs: rounds.Costs = @splat(0);
    const slope = @max(ms[ms.len - 1] - ms[ms.len - 2], 0);
    for (costs[1..], 0..) |*c, k| c.* = if (k < ms.len) ms[k] else ms[ms.len - 1] + slope * @as(f32, @floatFromInt(k + 1 - ms.len));
    return rounds.chooseRows(keep[0..most], &costs).rows - 1;
}

/// Drafts for every request and reads them through the trunk. Nothing is evaluated yet.
fn check(sc: *Scope, m: *const Model, fs: []const abi.Forward, greedy: bool) !Checked {
    const d = m.drafter.?;
    const n: u32 = @intCast(fs.len);
    var asks: [MAX_LANES]Ask = undefined;
    var odds: [MAX_LANES]?*const Odds = undefined;
    var slots: [MAX_LANES]*Slot = undefined;
    for (fs, 0..) |*f, i| {
        asks[i] = .of(f);
        slots[i] = try d.at(f.slots.slice()[0], f.positions.slice()[0]);
        slots[i].rounds = .some;
        odds[i] = if (slots[i].last != null) &slots[i].odds else null;
    }
    const k = draftCount(asks[0..n], odds[0..n], depth(m));
    const rows = 1 + k;
    // The host's mask is the model's own, the same for every request.
    const mask = try suppressed(sc, m, .{ .ctx = fs[0].suppress_mask.ctx });

    var out: Checked = .{ .round = .{ .n = n, .rows = rows, .ops = fs[0].cache_ops.?, .hidden = undefined }, .ids = undefined, .read = undefined };
    const r = &out.round;
    var words: [MAX_LANES * MAX_ROWS]u32 = undefined;
    var drafting: [MAX_LANES]*Slot = undefined;
    var firsts: [MAX_LANES]u32 = undefined;
    var laws: [MAX_LANES]Law = undefined;
    var caches: [MAX_LANES]abi.Handle = undefined;
    var positions: [MAX_LANES]u32 = undefined;
    var n_draft: u32 = 0;
    for (asks[0..n], 0..) |a, i| {
        const row = words[i * rows ..][0..rows];
        // A row past the request's own drafts only fills the forward's shape.
        @memset(row, a.t1);
        const copied: u32 = @intCast(@min(a.copy.len, k));
        @memcpy(row[1..][0..copied], a.copy[0..copied]);
        const head = copied == 0 and k > 0 and a.cap > 0 and odds[i] != null;
        caches[i] = fs[i].caches.slice()[0];
        positions[i] = fs[i].positions.slice()[0];
        r.lanes[i] = .{ .slot = slots[i], .cache = caches[i], .p0 = positions[i], .head = head, .n = @min(a.cap, if (head) @min(k, depth(m)) else copied) };
        if (!head) continue;
        drafting[n_draft] = slots[i];
        firsts[n_draft] = a.t1;
        laws[n_draft] = a.law;
        n_draft += 1;
    }

    out.ids = try fromU32(sc, words[0 .. n * rows], &.{ @intCast(n), @intCast(rows) });
    if (n_draft > 0) {
        const deep = @min(k, depth(m));
        const drafts = try draft(sc, m, drafting[0..n_draft], firsts[0..n_draft], laws[0..n_draft], deep, mask, &out.laws);
        out.ids = try place(sc, out.ids, drafts, r.lanes[0..n], n_draft);
        try submit(&.{out.ids});
    }
    const hidden = try plugin.forwardRows(sc, m, out.ids, r.ops, caches[0..n], positions[0..n], 0, .{}, 0, rows > 1, null, null);
    const flat = try sc.reshape(hidden, &.{ @intCast(n * rows), -1 });
    const logits = try plugin.projectLmHead(sc, m, flat);
    out.read = if (greedy)
        try winner(sc, m, .{ .scores = try lowest(sc, logits, mask), .ids = .{} })
    else
        try m.rank.gather(sc, logits);
    r.hidden = try Base.make(sc.out(flat));
    return out;
}

/// `deep` drafts of each request, `[n, deep]`. The rows they add to the head's history leave it again: the kept ones come
/// back with the trunk's own hidden rows.
fn draft(sc: *Scope, m: *const Model, slots: []const *Slot, firsts: []const u32, laws: []const Law, deep: u32, mask: ?Array, law: *[MAX_DEPTH]?Ranked) !Array {
    const n: c_int = @intCast(slots.len);
    var y = try feed(sc, m, slots, firsts);
    var held: [MAX_LANES]u32 = undefined;
    var tails: [MAX_LANES]dsa.Tail = undefined;
    for (slots, 0..) |s, i| {
        held[i] = s.cache.len;
        tails[i] = .{ .cache = s.cache.handle(), .first = @intCast(i), .rows = 1 };
    }
    defer for (slots, held[0..slots.len]) |s, len| {
        s.cache.len = len;
    };
    var cols: [MAX_DEPTH]Array = undefined;
    for (0..deep) |j| {
        const got = try draw(sc, m, y, mask, laws, j);
        cols[j] = try sc.reshape(got.ids, &.{ n, 1 });
        law[j] = got.law;
        if (j + 1 == deep) break;
        y = try mtp.forwardTails(sc, m, &m.mtp.?, got.ids, try sc.reshape(y, &.{ n, -1 }), &head_cache.ops, tails[0..slots.len], true);
    }
    return if (deep == 1) cols[0] else sc.concat(cols[0..deep], 1);
}

/// `ids` `[n, T]` with the head's `drafts` in the rows of the requests that drafted.
fn place(sc: *Scope, ids: Array, drafts: Array, lanes: []const Lane, n_draft: u32) !Array {
    const t = mlx.getShape(ids)[1];
    const deep = mlx.getShape(drafts)[1];
    if (n_draft == lanes.len) return joinRow(sc, ids, drafts, deep, t);
    var parts: [MAX_LANES]Array = undefined;
    var at: c_int = 0;
    for (lanes, 0..) |l, i| {
        const row = try sc.slice(ids, 0, @intCast(i), @intCast(i + 1));
        parts[i] = row;
        if (!l.head) continue;
        parts[i] = try joinRow(sc, row, try sc.slice(drafts, 0, at, at + 1), deep, t);
        at += 1;
    }
    return sc.concat(parts[0..lanes.len], 0);
}

fn joinRow(sc: *Scope, ids: Array, drafts: Array, deep: c_int, t: c_int) !Array {
    const first = try sc.slice(ids, 1, 0, 1);
    if (1 + deep == t) return sc.concat(&.{ first, drafts }, 1);
    return sc.concat(&.{ first, drafts, try sc.slice(ids, 1, 1 + deep, t) }, 1);
}

fn evalAll(xs: []const Array) !void {
    const vec = mlx.mlx_vector_array_new_data(xs.ptr, xs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
}

fn readWords(x: Array, into: []u32) !void {
    const p = mlx.mlx_array_data_uint32(x) orelse return error.NoData;
    @memcpy(into, p[0..into.len]);
}

/// Moves request `i` to its token and the first `kept` drafts.
fn settle(sc: *Scope, m: *const Model, r: *const Round, i: usize, kept: u32) !void {
    const l = &r.lanes[i];
    const s = l.slot;
    if (kept > l.n) return error.KeptPastDrafts;
    if (r.rows > 1) try rewind(sc, m, r.ops, l.cache, 1 + kept, r.rows);
    const lo: u32 = @intCast(i * r.rows);
    const ids = r.ids[lo..][0 .. 1 + kept];
    if (!l.head) if (s.last) |last| s.owe(last, .of(ids[0..1]));
    if (kept > 0) s.owe(.{ .base = r.hidden, .lo = lo, .n = kept }, .of(ids[1..]));
    s.setLast(.{ .base = r.hidden, .lo = lo + kept, .n = 1 });
    s.pos = @as(u64, l.p0) + 1 + kept;
    if (l.head) s.odds.note(l.n, kept);
    if (s.n_owed + 3 > MAX_OWED) try catchUp(sc, m, &.{s});
}

/// The recurrent layers back at the check's first `kept` rows of `rows`.
fn rewind(sc: *Scope, m: *const Model, ops: *const abi.CacheOps, cache: abi.Handle, kept: u32, rows: u32) !void {
    const cfg = &m.cfg;
    const r: c_int = @intCast(kept);
    const window: c_int = @intCast(cfg.gdp_conv_kernel - 1);
    for (m.w.blocks, 0..) |*b, bi| if (b.mixer == .gdp) {
        const li: u32 = @intCast(bi);
        if (kept < rows) {
            const ran: Array = .{ .ctx = ops.state(cache, li, .conv_input).ctx };
            const states: Array = .{ .ctx = ops.state(cache, li, .state_seq).ctx };
            if (ran.ctx == null or states.ctx == null) return error.MissingCapture;
            const conv = try sc.slice(ran, 1, r, r + window);
            const ssm = try sc.reshape(try sc.slice(states, 0, r - 1, r), &.{ 1, @intCast(cfg.gdp_num_heads), @intCast(cfg.gdp_v_head_dim), @intCast(cfg.gdp_qk_head_dim) });
            if (!ops.set_state(cache, li, .conv, .{ .ctx = conv.ctx }).isOk() or !ops.set_state(cache, li, .ssm, .{ .ctx = ssm.ctx }).isOk()) return error.CacheOpFailed;
        }
        for ([_]abi.StateSlot{ .conv_input, .state_seq }) |which| if (!ops.set_state(cache, li, which, .{}).isOk()) return error.CacheOpFailed;
    };
}

/// The drafts of request `i` the trunk agrees with. A stop token is never kept: it comes back as the next token.
fn agreed(r: *const Round, i: usize, picks: []const u32, stops: []const u32) u32 {
    const lo = i * r.rows;
    var a: u32 = 0;
    while (a < r.lanes[i].n) : (a += 1) {
        const id = r.ids[lo + a + 1];
        if (picks[lo + a] != id or std.mem.indexOfScalar(u32, stops, id) != null) break;
    }
    return a;
}

fn stepRounds(m: *const Model, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var c = try check(&sc, m, fs, true);
    defer c.round.drop();
    const r = &c.round;
    try evalAll(&.{ c.ids, c.read });
    const total = r.n * r.rows;
    var picks: [MAX_LANES * MAX_ROWS]u32 = undefined;
    try readWords(c.ids, r.ids[0..total]);
    try readWords(c.read, picks[0..total]);
    for (fs, outs, 0..) |*f, *out, i| {
        const kept = agreed(r, i, picks[0..total], f.stop_ids.slice());
        try settle(&sc, m, r, i, kept);
        const lo = i * r.rows;
        out.round = .{ .n = 1 + kept, .accepted = kept, .next_token = picks[lo + kept], .rows = 1 + r.lanes[i].n, .position = r.lanes[i].slot.pos };
        @memcpy(out.round.tokens[0 .. 1 + kept], r.ids[lo..][0 .. 1 + kept]);
    }
}

/// Checks each request's drafts and leaves the round open: the host accepts under the request's own sampling.
fn openRounds(m: *const Model, fs: []const abi.Forward, outs: []abi.ForwardOut) !void {
    const d = m.drafter.?;
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    var c = try check(&sc, m, fs, false);
    errdefer c.round.drop();
    const r = &c.round;
    var logits: [MAX_LANES]Array = undefined;
    var laws: [MAX_LANES]Array = @splat(.{});
    var drafted: c_int = 0;
    for (r.lanes[0..r.n], fs, 0..) |*l, *f, i| {
        const lo: c_int = @intCast(i * r.rows);
        logits[i] = try sc.slice(c.read, 0, lo, lo + 1 + @as(c_int, @intCast(l.n)));
        if (!l.head) continue;
        if (f.draft_temperature > 0) laws[i] = try spread(&sc, m, c.laws[0..l.n], drafted);
        drafted += 1;
    }
    try submit(&.{ c.ids, c.read });
    try evalAll(&.{c.ids});
    try readWords(c.ids, r.ids[0 .. r.n * r.rows]);
    for (r.lanes[0..r.n], outs, 0..) |*l, *out, i| {
        const rows = 1 + l.n;
        out.logits = .{ .ctx = sc.out(logits[i]).ctx };
        if (laws[i].ctx != null) out.draft_probs = .{ .ctx = sc.out(laws[i]).ctx };
        out.round = .{ .n = rows, .rows = rows, .position = l.p0 };
        @memcpy(out.round.tokens[0..rows], r.ids[i * r.rows ..][0..rows]);
    }
    d.open = c.round;
}

/// The law of a request's drafts over the whole vocabulary, `[drafts, vocab]`: zero outside the shortlists.
fn spread(sc: *Scope, m: *const Model, laws: []const ?Ranked, row: c_int) !Array {
    var rows: [MAX_DEPTH]Array = undefined;
    for (laws, rows[0..laws.len]) |law, *out| {
        const zero = try sc.zeros(&.{ 1, @intCast(m.cfg.vocab_size) }, .float32);
        var o = mlx.mlx_array_new();
        out.* = try sc.res(mlx.mlx_put_along_axis(&o, zero, try sc.slice(law.?.ids, 0, row, row + 1), try sc.slice(law.?.scores, 0, row, row + 1), 1, sc.s), &o);
    }
    return if (laws.len == 1) rows[0] else sc.concat(rows[0..laws.len], 0);
}

// ── The host's side ──

fn model(mp: *anyopaque) *Model {
    return @ptrCast(@alignCast(mp));
}

/// Before either rank starts a collective: both see the same inputs, so both refuse alike.
fn served(m: *const Model, fs: []const abi.Forward) Verdict {
    if (m.drafter == null) return Verdict.refuse(.unsupported, "nemochonk_tp: this load has no draft head");
    if (fs.len == 0 or fs.len > MAX_LANES) return Verdict.refuse(.unsupported, "nemochonk_tp: a round takes 1 to 16 requests");
    for (fs, 0..) |*f, i| {
        if (f.size < @offsetOf(abi.Forward, "settles_round") + @sizeOf(bool) or !f.settles_round) return Verdict.refuse(.unsupported, "nemochonk_tp: the host does not settle draft rounds");
        if (f.cache_ops == null or f.rows != 1 or f.tokens.len != 1 or f.slots.len != 1 or f.caches.len != 1 or f.positions.len != 1)
            return Verdict.refuse(.failed, "nemochonk_tp: a round starts from one token of one request");
        if (f.ablation != null) return Verdict.refuse(.unsupported, "nemochonk_tp: no ablation");
        if (f.tokens.slice()[0] >= m.cfg.vocab_size) return Verdict.refuse(.failed, "nemochonk_tp: token id past vocabulary");
        for (f.draft_ids.slice()) |id| if (id >= m.cfg.vocab_size) return Verdict.refuse(.failed, "nemochonk_tp: draft id past vocabulary");
        for (fs[0..i]) |*prev| if (prev.slots.slice()[0] == f.slots.slice()[0]) return Verdict.refuse(.failed, "nemochonk_tp: a request twice in one round");
    }
    return .ok;
}

/// A round broke off with some caches moved on: nothing of its requests' histories holds.
fn lost(m: *const Model, fs: []const abi.Forward, e: anyerror) Verdict {
    const d = m.drafter.?;
    d.discard();
    for (fs) |*f| d.release(f.slots.slice()[0]);
    log.err("[nemochonk_tp] a draft round failed: {t}\n", .{e});
    return Verdict.named(.failed, @errorName(e));
}

fn step(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return stepGreedy(model(mp), @ptrCast(f), @ptrCast(out), 1);
}

fn stepGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    // The host accepts a sampled request's drafts itself.
    for (fs[0..n]) |*f| if (f.draft_temperature > 0) return Verdict.refuse(.unsupported, "nemochonk_tp: sampled rounds are split");
    return stepGreedy(model(mp), fs, outs, n);
}

fn stepGreedy(m: *Model, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) Verdict {
    const ok = served(m, fs[0..n]);
    if (!ok.isOk()) return ok;
    if (m.drafter.?.open != null) return Verdict.refuse(.failed, "nemochonk_tp: a check is still open");
    stepRounds(m, fs[0..n], outs[0..n]) catch |e| return lost(m, fs[0..n], e);
    return .ok;
}

fn verify(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    return verifyGroup(mp, @ptrCast(f), @ptrCast(out), 1);
}

fn verifyGroup(mp: *anyopaque, fs: [*]const abi.Forward, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m = model(mp);
    const ok = served(m, fs[0..n]);
    if (!ok.isOk()) return ok;
    m.drafter.?.discard();
    openRounds(m, fs[0..n], outs[0..n]) catch |e| {
        for (outs[0..n]) |*out| inline for (.{ &out.logits, &out.draft_probs }) |x| if (x.ctx != null) {
            _ = mlx.mlx_array_free(.{ .ctx = x.ctx });
            x.* = .{};
        };
        return lost(m, fs[0..n], e);
    };
    return .ok;
}

fn finish(mp: *anyopaque, accepted: u32, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m = model(mp);
    const open = if (m.drafter) |d| d.open else null;
    const r = open orelse return Verdict.refuse(.failed, "nemochonk_tp: no check is open");
    if (r.n != 1) return Verdict.refuse(.failed, "nemochonk_tp: the open check is a group's");
    return finishGroup(mp, &.{r.lanes[0].slot.id}, &.{accepted}, @ptrCast(out), 1);
}

fn finishGroup(mp: *anyopaque, ids: [*]const u32, accepted: [*]const u32, outs: [*]abi.ForwardOut, n: u32) callconv(.c) Verdict {
    const m = model(mp);
    const d = m.drafter orelse return Verdict.refuse(.unsupported, "nemochonk_tp: this load has no draft head");
    const r = if (d.open) |*x| x else return Verdict.refuse(.failed, "nemochonk_tp: no check is open");
    if (r.n != n) return Verdict.refuse(.failed, "nemochonk_tp: another number of requests than was checked");
    for (r.lanes[0..n], ids[0..n], accepted[0..n]) |l, id, a| if (l.slot.id != id or a > l.n) return Verdict.refuse(.failed, "nemochonk_tp: another request or more drafts than were checked");
    var sc = Scope.init(gpa, m.s);
    defer sc.deinit();
    for (outs[0..n], accepted[0..n], 0..) |*out, a, i| {
        settle(&sc, m, r, i, a) catch |e| {
            d.discard();
            log.err("[nemochonk_tp] a draft round failed: {t}\n", .{e});
            return Verdict.named(.failed, @errorName(e));
        };
        out.round.position = r.lanes[i].slot.pos;
    }
    r.drop();
    d.open = null;
    return .ok;
}

fn active(mp: *anyopaque) callconv(.c) bool {
    return model(mp).drafter != null;
}

fn groupWidth(_: *anyopaque) callconv(.c) u32 {
    return MAX_LANES;
}

pub fn releaseSlot(mp: *anyopaque, id: u32) callconv(.c) void {
    if (model(mp).drafter) |d| d.release(id);
}

pub const hooks: abi.NativeDrafter = .{
    .step = &step,
    .verify = &verify,
    .finish = &finish,
    .active = &active,
    .verify_group = &verifyGroup,
    .finish_group = &finishGroup,
    .group_width = &groupWidth,
    .step_group = &stepGroup,
};

test "nemochonk drafts: the count follows what the drafts keep and what a row costs" {
    const testing = std.testing;
    const ms = [_]f32{ 20, 22, 24, 26 };
    var good: Odds = .{};
    for (0..40) |_| good.note(3, 3);
    var bad: Odds = .{};
    for (0..40) |_| bad.note(3, 0);
    const ask: Ask = .{ .t1 = 1, .cap = 31, .copy = &.{}, .stops = &.{}, .law = .{}, .round_ms = &ms };
    try testing.expectEqual(3, draftCount(&.{ask}, &.{&good}, 3));
    try testing.expectEqual(1, draftCount(&.{ask}, &.{&bad}, 3));
    var dear = ask;
    dear.round_ms = &.{ 20, 30, 40, 50 };
    try testing.expectEqual(0, draftCount(&.{dear}, &.{&bad}, 3));
    // No hidden row to start from, or a budget of one token: nothing to draft.
    try testing.expectEqual(0, draftCount(&.{ask}, &.{null}, 3));
    var last = ask;
    last.cap = 0;
    try testing.expectEqual(0, draftCount(&.{last}, &.{&good}, 3));
    // Untimed, and for a sampled request, the host's cap decides.
    var untimed = ask;
    untimed.round_ms = &.{};
    try testing.expectEqual(3, draftCount(&.{untimed}, &.{&bad}, 3));
    var warm = ask;
    warm.law.temperature = 1;
    warm.cap = 2;
    try testing.expectEqual(2, draftCount(&.{warm}, &.{&bad}, 3));
    // A lone copy runs whole; a group stays inside 32 rows.
    var copy = ask;
    copy.copy = &@as([12]u32, @splat(7));
    try testing.expectEqual(12, draftCount(&.{copy}, &.{&good}, 3));
    try testing.expectEqual(3, draftCount(&@as([8]Ask, @splat(copy)), &@as([8]?*const Odds, @splat(&good)), 3));
    try testing.expectEqual(1, draftCount(&@as([16]Ask, @splat(ask)), &@as([16]?*const Odds, @splat(&good)), 3));
}

test "nemochonk drafts: a depth no round reaches drifts back to its prior" {
    var o: Odds = .{};
    for (0..40) |_| o.note(3, 0);
    const low = o.at(0);
    try std.testing.expect(low < 0.25);
    for (0..400) |_| o.note(0, 0);
    try std.testing.expect(o.at(0) > low + 0.3);
}
